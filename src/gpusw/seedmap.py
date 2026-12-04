"""GPU-native short/long read mapping: minimizer seeding, diagonal voting and banded scoring, all on
the GPU (CuPy kernels + :mod:`gpusw.warp`). The CPU only reads and parses the input.

Pipeline per batch of reads (mates or single reads), for each index part:

1. **Minimizers** of the reads: canonical 2-bit k-mer codes hashed with minimap2's invertible
   ``hash64``; robust-winnowing window minimum over ``w`` k-mers. k-mers that contain N or cross a read
   boundary (separator code 5) are invalid.
2. **Seed lookup**: ``searchsorted`` of the read minimizers in the part's sorted minimizer hashes;
   minimizers occurring more than ``max_occ`` times in the part are dropped (repeats).
3. **Hit expansion**: count, prefix-sum, then one thread per hit writes (mate, strand, diagonal).
4. **Voting**: hits keyed by (mate, strand, diagonal bin) are sorted and run-length counted; a bin's
   vote is its count plus its two neighbours (one indel shifts the diagonal); local maxima with at
   least ``min_seeds`` votes become candidates, at most ``max_cand`` per mate.
5. **Windows**: each candidate's reference window (read span + ``pad`` each side) is clipped to its
   contig; the read (or its reverse complement) is scored against it by the warp kernel, banded
   around the voted diagonal. Output per candidate: contig, window, strand, score, matches,
   gap-compressed columns, identity.

Index (:func:`build_index`): the reference is split into parts of <= ``part_bp`` bases (by contig,
separator-padded); each part stores its 2-bit-ready codes, sorted minimizer hashes and positions, and
its contig table, so a part can be streamed to a small GPU (8 GB) and scanned by every batch.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .warp import _LUT, _module as _warp_module, _scheme_params

__all__ = ["build_index", "build_index_from_fasta", "SeedIndex", "map_batch", "parse_fastq_chunk",
           "FastqReader", "iter_batches", "best_per_read_genome", "paf_lines", "prefetch", "map_stream",
           "raw_records"]

SEP = 5
_COMP_SEP = np.array([3, 2, 1, 0, 4, SEP], dtype=np.uint8)

_KSRC = r"""
#define K {k}
#define W {w}
typedef unsigned long long u64;
__device__ __forceinline__ u64 hash64(u64 key, u64 mask) {{
    key = (~key + (key << 21)) & mask; key = key ^ key >> 24;
    key = ((key + (key << 3)) + (key << 8)) & mask; key = key ^ key >> 14;
    key = ((key + (key << 2)) + (key << 4)) & mask; key = key ^ key >> 28;
    key = (key + (key << 31)) & mask; return key;
}}
/* per position: canonical k-mer hash (or ~0 if invalid) and strand (1 if reverse is canonical) */
extern "C" __global__ void kmer_hash(const unsigned char* __restrict__ s, const long long n,
                                     u64* __restrict__ h, unsigned char* __restrict__ st) {{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64 mask = (1ULL << (2 * K)) - 1;
    if (i + K > n) {{ h[i] = ~0ULL; st[i] = 0; return; }}
    u64 f = 0, r = 0;
    for (int j = 0; j < K; ++j) {{
        unsigned c = s[i + j];
        if (c > 3) {{ h[i] = ~0ULL; st[i] = 0; return; }}
        f = (f << 2) | c;
        r |= (u64)(3 - c) << (2 * j);
    }}
    if (f == r) {{ h[i] = ~0ULL; st[i] = 0; return; }}      /* palindromic k-mer: skip */
    const int z = r < f;
    h[i] = hash64(z ? r : f, mask);
    st[i] = (unsigned char)z;
}}
/* mark the leftmost minimum of every window of W consecutive k-mers */
extern "C" __global__ void win_min(const u64* __restrict__ h, const long long n,
                                   unsigned char* __restrict__ mark) {{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i + W > n) return;
    u64 m = ~0ULL; long long a = -1;
    for (int j = 0; j < W; ++j) {{ u64 x = h[i + j]; if (x < m) {{ m = x; a = i + j; }} }}
    if (a >= 0) mark[a] = 1;
}}
/* expand seed hits: one thread per query minimizer, writing its occurrences */
extern "C" __global__ void expand(const long long* __restrict__ lo, const long long* __restrict__ cnt,
                                  const long long* __restrict__ off, const long long nq,
                                  const unsigned* __restrict__ rpos, const unsigned char* __restrict__ rst,
                                  const int* __restrict__ qmate, const int* __restrict__ qpos,
                                  const unsigned char* __restrict__ qst, const int* __restrict__ mlen,
                                  unsigned long long* __restrict__ key) {{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nq) return;
    const long long c = cnt[t]; if (c == 0) return;
    const long long o = off[t], l = lo[t];
    const int m = qmate[t], qp = qpos[t], L = mlen[m];
    const unsigned char qs = qst[t];
    for (long long u = 0; u < c; ++u) {{
        const long long rp = rpos[l + u];
        const int strand = (qs ^ rst[l + u]) & 1;
        const long long qq = strand ? (long long)(L - qp - K) : (long long)qp;
        const long long diag = rp - qq + (1LL << 22);                /* >= 0 */
        const unsigned long long bin = (unsigned long long)(diag >> 3);  /* 8-bp diagonal bins */
        key[o + u] = ((unsigned long long)m << 30) | ((unsigned long long)strand << 29) | (bin & ((1ULL << 29) - 1));
    }}
}}
"""
_KMODS: dict = {}
PROFILE = {}          # stage -> seconds, filled when GPUSW_PROFILE=1


def _tick(name, t0):
    """Stage timer (GPU-synchronizing) active only with GPUSW_PROFILE=1."""
    import time  # noqa: PLC0415
    if not os.environ.get("GPUSW_PROFILE"):
        return t0
    import cupy as cp  # noqa: PLC0415
    cp.cuda.Device().synchronize()
    t = time.time()
    if t0 is not None:
        PROFILE[name] = PROFILE.get(name, 0.0) + t - t0
    return t


def _kernels(k, w):
    import cupy as cp  # noqa: PLC0415
    key = (k, w, cp.cuda.runtime.getDevice())
    if key not in _KMODS:
        mod = cp.RawModule(code=_KSRC.format(k=k, w=w), options=("--std=c++14",))
        _KMODS[key] = tuple(mod.get_function(f) for f in ("kmer_hash", "win_min", "expand"))
    return _KMODS[key]


def _minimizers(codes_dev, k, w):
    """codes (cupy uint8, separators=5) -> (positions int64, hashes uint64, strands uint8) of minimizers."""
    import cupy as cp  # noqa: PLC0415
    n = int(codes_dev.size)
    kh, wm, _ = _kernels(k, w)
    h = cp.empty(n, dtype=cp.uint64)
    st = cp.empty(n, dtype=cp.uint8)
    thr = 256
    kh(((n + thr - 1) // thr,), (thr,), (codes_dev, np.int64(n), h, st))
    mark = cp.zeros(n, dtype=cp.uint8)
    wm(((n + thr - 1) // thr,), (thr,), (h, np.int64(n), mark))
    pos = cp.nonzero(mark)[0]
    hv = h[pos]
    ok = hv != np.uint64(0xFFFFFFFFFFFFFFFF)
    pos = pos[ok]
    return pos, hv[ok], st[pos]


# ------------------------------------------------------------------------------------------ index
def build_index(codes, contigs, out_dir, *, k=19, w=10, part_bp=400_000_000, chunk_bp=None,
                genome_of=None, log=print):
    """codes: uint8 array (A0 C1 G2 T3 other 4) of all contigs concatenated (e.g. mag_read_lca's
    db.codes.npy, memory-mappable); contigs: list of (name, offset, length) into ``codes``.
    Writes ``out_dir/part_<i>.npz`` (codes with separators, sorted minimizer hashes, positions,
    strands, contig table) and ``out_dir/index.json``."""
    import cupy as cp  # noqa: PLC0415
    os.makedirs(out_dir, exist_ok=True)
    if chunk_bp is None:                        # ~12 B of device memory per base while hashing
        chunk_bp = int(max(2e6, min(5e7, 0.3 * avail_bytes() / 12)))
    parts, cur, cur_bp = [], [], 0
    for c in contigs:
        if cur and cur_bp + c[2] + 1 > part_bp:
            parts.append(cur)
            cur, cur_bp = [], 0
        cur.append(c)
        cur_bp += c[2] + 1
    if cur:
        parts.append(cur)
    meta = dict(k=k, w=w, part_bp=part_bp, parts=[], n_contigs=len(contigs))
    for pi, plist in enumerate(parts):
        total = sum(c[2] + 1 for c in plist)
        pcodes = np.empty(total, dtype=np.uint8)
        starts = np.empty(len(plist), dtype=np.int64)
        o = 0
        for j, (name, off, ln) in enumerate(plist):
            starts[j] = o
            pcodes[o:o + ln] = codes[off:off + ln]
            pcodes[o + ln] = SEP
            o += ln + 1
        # minimizers chunk by chunk (overlap k + w - 1 so no window is lost)
        P, H, S = [], [], []
        ov = k + w - 1
        for c0 in range(0, total, chunk_bp):
            c1 = min(total, c0 + chunk_bp + ov)
            d = cp.asarray(pcodes[c0:c1])
            pos, hv, st = _minimizers(d, k, w)
            keep = pos < chunk_bp if c1 < total else cp.ones(pos.size, dtype=bool)
            P.append(cp.asnumpy(pos[keep] + c0).astype(np.uint32))
            H.append(cp.asnumpy(hv[keep]))
            S.append(cp.asnumpy(st[keep]))
            del d, pos, hv, st
        P, H, S = np.concatenate(P), np.concatenate(H), np.concatenate(S)
        hd = cp.asarray(H)
        order = cp.asnumpy(cp.argsort(hd))
        del hd
        H, P, S = H[order], P[order], S[order]
        names = np.array([c[0] for c in plist])
        lens = np.array([c[2] for c in plist], dtype=np.int64)
        gen = np.array([(genome_of(c[0]) if genome_of else c[0].split("::", 1)[0]) for c in plist])
        fn = os.path.join(out_dir, f"part_{pi}.npz")
        np.savez(fn, codes=pcodes, hash=H, pos=P, strand=S, contig=names, start=starts, length=lens, genome=gen)
        meta["parts"].append(dict(file=os.path.basename(fn), bases=int(total), contigs=len(plist),
                                  minimizers=int(H.size)))
        log(f"index part {pi}: {total:,} bp, {len(plist)} contigs, {H.size:,} minimizers")
    json.dump(meta, open(os.path.join(out_dir, "index.json"), "w"), indent=1)
    return meta


def load_npz(path):
    """``dict(np.load(path))``, fast. np.load reads each npz member through zipfile in 256 KiB Python-level chunks: 11 MB/s on a
    busy poplar, 119 s for a 1.36 GB index part that a plain read gets through in 0.2 s (2026-12-03). np.savez stores members
    uncompressed, so each is a whole .npy file at a fixed offset, which np.lib.format.read_array reads with np.fromfile. The zip
    CRC is not checked. Anything else (a compressed or non-.npy member, an unexpected header) falls back to np.load."""
    import struct  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    from numpy.lib import format as npformat  # noqa: PLC0415
    out = {}
    with zipfile.ZipFile(path) as z, open(path, "rb") as f:
        for zi in z.infolist():
            if zi.compress_type != zipfile.ZIP_STORED or not zi.filename.endswith(".npy"):
                return dict(np.load(path))
            f.seek(zi.header_offset)
            h = struct.unpack("<IHHHHHIIIHH", f.read(30))  # local file header; [9], [10] = name and extra field lengths
            if h[0] != 0x04034B50:
                return dict(np.load(path))
            f.seek(zi.header_offset + 30 + h[9] + h[10])
            out[zi.filename[:-4]] = npformat.read_array(f, allow_pickle=False)
    return out


class SeedIndex:
    """Loaded index parts; each part is moved to the GPU when mapped (one at a time)."""

    def __init__(self, idx_dir, keep_on_gpu=False, lazy=None, lazy_frac=0.15):
        """lazy=None: memory-map the parts (page cache, reclaimable by other jobs) when the index exceeds
        lazy_frac of host RAM, else load and pin them (fastest uploads)."""
        self.dir = idx_dir
        self.meta = json.load(open(os.path.join(idx_dir, "index.json")))
        self.k, self.w = self.meta["k"], self.meta["w"]
        tot = sum(os.path.getsize(os.path.join(idx_dir, p["file"])) for p in self.meta["parts"])
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        self.lazy = (tot > lazy_frac * ram) if lazy is None else lazy
        self.parts = [self._load_part(p["file"]) for p in self.meta["parts"]]
        self.genomes = np.unique(np.concatenate([np.asarray(p["genome"]) for p in self.parts]))
        for p in self.parts:
            p["gid"] = np.searchsorted(self.genomes, np.asarray(p["genome"])).astype(np.int32)
        self.keep = keep_on_gpu
        self._dev = {}
        if not self.lazy:
            self._pin()

    def _load_part(self, fname):
        path = os.path.join(self.dir, fname)
        if not self.lazy:
            return load_npz(path)
        d = path[:-4] + ".npy.d"                    # one-time extraction of the npz into mmap-able .npy files
        if not os.path.exists(os.path.join(d, "DONE")):
            os.makedirs(d, exist_ok=True)
            with np.load(path) as z:
                for key in z.files:
                    np.save(os.path.join(d, key + ".npy"), z[key])
            open(os.path.join(d, "DONE"), "w").close()
        return {f[:-4]: (np.load(os.path.join(d, f), mmap_mode="r") if f[:-4] in ("codes", "hash", "pos", "strand")
                         else np.load(os.path.join(d, f), allow_pickle=False))
                for f in os.listdir(d) if f.endswith(".npy")}

    def _pin(self, max_frac=0.3):
        """Move the parts' arrays into page-locked host memory (much faster host->device copies)
        when the whole index fits in max_frac of host RAM. Each buffer is one cudaHostAlloc of exactly its size: cupyx.empty_pinned
        draws from CuPy's pinned pool, which rounds every allocation up to a power of two, so a 65 GB index held 110 GB of pinned
        host RAM (2026-12-03). Copies to the GPU from either run at ~57 GB/s on poplar's H100s (pageable memory: 8-11 GB/s)."""
        try:
            import cupy  # noqa: PLC0415
            tot = sum(v.nbytes for p in self.parts for v in p.values() if isinstance(v, np.ndarray))
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            if tot > max_frac * ram:
                return
            for p in self.parts:
                for key in ("codes", "hash", "pos", "strand", "start", "length"):
                    a = p[key]
                    if a.nbytes == 0:
                        continue
                    mem = cupy.cuda.PinnedMemoryPointer(cupy.cuda.PinnedMemory(a.nbytes), 0)
                    b = np.ndarray(a.shape, dtype=a.dtype, buffer=mem)
                    b[...] = a
                    p[key] = b
            self.pinned = True
        except Exception:  # noqa: BLE001
            self.pinned = False

    def release(self):
        """Drop device copies of the parts and return the pool's free blocks to the driver."""
        import cupy as cp  # noqa: PLC0415
        self._dev.clear()
        cp.get_default_memory_pool().free_all_blocks()

    def dev(self, i):
        import cupy as cp  # noqa: PLC0415
        if i in self._dev:
            return self._dev[i]
        p = self.parts[i]
        d = dict(codes=cp.asarray(p["codes"]), hash=cp.asarray(p["hash"]), pos=cp.asarray(p["pos"]),
                 strand=cp.asarray(p["strand"]), start=cp.asarray(p["start"]), length=cp.asarray(p["length"]))
        if self.keep:
            self._dev[i] = d
        return d


# ------------------------------------------------------------------------------------------ reads
def parse_fastq_chunk(buf, limit=None, want_err=False):
    """Bulk-parse whole FASTQ records from ``buf`` with numpy (no per-base Python).
    Returns (ids, codes uint8 concatenated, offsets int64, lengths int32, mean error prob float32 or
    None, consumed bytes)."""
    a = np.frombuffer(buf, dtype=np.uint8)
    nl = np.flatnonzero(a == 10)
    nrec = nl.size // 4
    if limit is not None:
        nrec = min(nrec, int(limit))
    if nrec == 0:
        return [], np.zeros(0, np.uint8), np.zeros(0, np.int64), np.zeros(0, np.int32), None, 0, None
    nl = nl[:nrec * 4]
    h0 = np.empty(nrec, np.int64)
    h0[0] = 0
    h0[1:] = nl[3:-1:4] + 1
    h1, s1, q1 = nl[0::4], nl[1::4], nl[3::4]
    s0 = h1 + 1
    lens = (s1 - s0).astype(np.int32)
    total = int(lens.sum())
    # sequence bytes: mark [s0, s1) intervals with a +1/-1 difference array, take the masked bytes
    d = np.zeros(int(nl[-1]) + 2, np.int8)
    d[s0] = 1
    d[s1] = -1
    mask = np.cumsum(d, dtype=np.int8)[:-1].view(bool)
    codes = _LUT[a[:mask.size][mask]]
    assert codes.size == total
    offs = np.zeros(nrec, np.int64)
    np.cumsum(lens[:-1], out=offs[1:])
    raw = bytes(buf[:int(nl[-1]) + 1]) if not isinstance(buf, bytes) else buf
    ids = [raw[x + 1:y].split(None, 1)[0].decode() for x, y in zip(h0.tolist(), h1.tolist())]
    err = None
    if want_err:
        q0 = nl[2::4] + 1
        dq = np.zeros(int(nl[-1]) + 2, np.int8)
        dq[q0] = 1
        dq[q1] = -1
        qm = np.cumsum(dq, dtype=np.int8)[:-1].view(bool)
        e = _PHRED_ERR[a[:qm.size][qm]]
        qo = np.zeros(nrec, np.int64)
        np.cumsum((q1 - q0)[:-1], out=qo[1:])
        err = (np.add.reduceat(e, qo) / np.maximum(q1 - q0, 1)).astype(np.float32)
    spans = np.stack([h0, q1 + 1], axis=1)
    return ids, codes, offs, lens, err, int(nl[-1] + 1), spans


_PHRED_ERR = (10.0 ** (-(np.arange(256) - 33).clip(0, 93) / 10.0)).astype(np.float32)


def _pack_with_sep(codes, offs, lens):
    """Insert a separator after each read: returns (buffer, new offsets)."""
    n = lens.size
    newoff = offs + np.arange(n, dtype=np.int64)
    buf = np.full(int(lens.sum()) + n, SEP, dtype=np.uint8)
    idx = np.repeat(newoff - np.concatenate([[0], np.cumsum(lens[:-1])]), lens) + np.arange(int(lens.sum()))
    buf[idx] = codes
    return buf, newoff


def _revcomp_buffer(buf, offs, lens):
    """Per-read reverse complement at the same offsets (separators stay)."""
    rc = np.full_like(buf, SEP)
    tot = int(lens.sum())
    within = np.arange(tot) - np.repeat(np.concatenate([[0], np.cumsum(lens[:-1])]), lens)
    src = np.repeat(offs, lens) + within
    dst = np.repeat(offs + lens - 1, lens) - within
    rc[dst] = _COMP_SEP[buf[src]]
    return rc


def _open_fastq(path):
    if path.endswith(".gz"):
        try:
            from isal import igzip  # noqa: PLC0415
            return igzip.open(path, "rb")
        except ImportError:
            import gzip  # noqa: PLC0415
            return gzip.open(path, "rb")
    return open(path, "rb")


class _ChainedFiles:
    """Read several FASTQ files (e.g. the runs of one sample, same mate) as one stream, in order.
    A file that does not end in a newline gets one, so records never fuse across files."""

    def __init__(self, paths):
        self.paths, self.i, self.f, self.last = list(paths), 0, None, b"\n"

    def read(self, n):
        while self.i < len(self.paths):
            if self.f is None:
                self.f = _open_fastq(self.paths[self.i])
            out = self.f.read(n)
            if out:
                self.last = out[-1:]
                return out
            self.f.close()
            self.f, self.i = None, self.i + 1
            if self.last != b"\n":
                self.last = b"\n"
                return b"\n"
        return b""

    def close(self):
        if self.f is not None:
            self.f.close()


class FastqReader:
    """Block reader for FASTQ (.gz through isal when available, else gzip); yields parsed records in
    bulk. ``take(n)`` returns up to n records (fewer at EOF) as parse_fastq_chunk tuples. ``path``
    may be a comma-separated list (or a list) of files read one after another, e.g. a sample's runs."""

    def __init__(self, path, block=32 << 20):
        paths = path.split(",") if isinstance(path, str) else list(path)
        self.f = _open_fastq(paths[0]) if len(paths) == 1 else _ChainedFiles(paths)
        self.block, self.buf, self.eof = block, b"", False

    def take(self, n, want_err=False):
        """Up to n records; reads blocks until the buffer holds 4n newlines (counted in C), then
        parses once."""
        while not self.eof and self.buf.count(b"\n") < 4 * n:
            more = self.f.read(max(self.block, (4 * n - self.buf.count(b"\n")) * 90))
            if not more:
                self.eof = True
                if self.buf and not self.buf.endswith(b"\n"):
                    self.buf += b"\n"
                break
            self.buf += more
        parsed = parse_fastq_chunk(self.buf, limit=n, want_err=want_err)
        raw = self.buf
        self.buf = self.buf[parsed[5]:]
        return parsed + (raw,)

    def close(self):
        self.f.close()


def _strip_mate(ids):
    return [x[:-2] if len(x) > 2 and x[-2] == "/" and x[-1] in "12" else x for x in ids]


def iter_batches(r1, r2=None, batch=500_000, want_err=False):
    """Yield batches: dict(ids, codes, offs, lens, err, n, paired, raw=[(bytes, spans) per mate file])."""
    """Yield batches: dict(ids, codes, offs, lens, err, n) where reads 0..n-1 are mate 1 (or single
    reads) and n..2n-1 mate 2 (paired)."""
    a, b = FastqReader(r1), (FastqReader(r2) if r2 else None)
    try:
        while True:
            i1, c1, o1, l1, e1, _, sp1, raw1 = a.take(batch, want_err)
            n = len(i1)
            if n == 0:
                return
            if b is None:
                yield dict(ids=_strip_mate(i1), codes=c1, offs=o1, lens=l1, err=e1, n=n, paired=False,
                           raw=[(raw1, sp1)])
                continue
            i2, c2, o2, l2, e2, _, sp2, raw2 = b.take(n)
            if len(i2) != n:
                raise ValueError(f"mate files differ in length near read {i1[len(i2)] if len(i2) < n else '?'}")
            ids = _strip_mate(i1)
            if ids != _strip_mate(i2):
                bad = next(k for k, (x, y) in enumerate(zip(ids, _strip_mate(i2))) if x != y)
                raise ValueError(f"mate files out of step: {i1[bad]} vs {i2[bad]}")
            yield dict(ids=ids, codes=np.concatenate([c1, c2]), offs=np.concatenate([o1, o2 + c1.size]),
                       lens=np.concatenate([l1, l2]), err=e1, n=n, paired=True, raw=[(raw1, sp1), (raw2, sp2)])
    finally:
        a.close()
        if b:
            b.close()


def raw_records(batch, units):
    """Original FASTQ text of the given read units: one bytes object per mate file."""
    out = []
    for raw, sp in batch["raw"]:
        out.append(b"".join(raw[int(sp[u, 0]):int(sp[u, 1])] for u in units))
    return out


def prefetch(iterable, depth=2):
    """Run an iterator in a background thread (I/O and numpy release the GIL), depth items ahead."""
    import queue  # noqa: PLC0415
    import threading  # noqa: PLC0415
    q, END = queue.Queue(depth), object()

    def work():
        try:
            for x in iterable:
                q.put(x)
        except BaseException as e:  # noqa: BLE001
            q.put(e)
        q.put(END)
    threading.Thread(target=work, daemon=True).start()
    while True:
        x = q.get()
        if x is END:
            return
        if isinstance(x, BaseException):
            raise x
        yield x


def share_gpu(n_workers):
    """Cap this process's CuPy memory pool at ~90% of the card / n_workers, so several workers can
    share one GPU (the pool otherwise keeps freed blocks and starves the others)."""
    import cupy as cp  # noqa: PLC0415
    total = cp.cuda.Device().mem_info[1]
    cp.get_default_memory_pool().set_limit(size=int(0.9 * total / max(1, n_workers)))


def avail_bytes():
    """Memory this process can still allocate: the device's free memory, or what is left under the
    pool limit if one is set (share_gpu)."""
    import cupy as cp  # noqa: PLC0415
    pool = cp.get_default_memory_pool()
    free = cp.cuda.Device().mem_info[0] + pool.free_bytes()
    lim = pool.get_limit()
    return min(free, lim - pool.used_bytes()) if lim else free


def auto_batch(paired, read_len=150, frac=0.2, bytes_per_base=9):
    """Read units per batch that fit ``frac`` of the card's free memory (~40 B of transient device
    memory per read base: hashes, minimizer marks, packing, both strands)."""
    import cupy as cp  # noqa: PLC0415
    free = avail_bytes()
    per_unit = (2 if paired else 1) * read_len * bytes_per_base
    return int(max(10_000, min(4_000_000, frac * free / per_unit)))


def _subset(codes, offs, lens, sel):
    """Reads ``sel`` (in order) of a batch as a new (codes, offs, lens)."""
    l2 = lens[sel]
    o2 = np.zeros(sel.size, np.int64)
    if sel.size > 1:
        np.cumsum(l2[:-1], out=o2[1:])
    idx = np.repeat(offs[sel] - o2, l2) + np.arange(int(l2.sum()))
    return codes[idx], o2, l2


def map_reads_safe(index, codes, offs, lens, scheme=None, _depth=0, **kw):
    """map_batch that splits the batch in half and retries when the card runs out of memory. The retry
    happens OUTSIDE the except block, so the failed attempt's device arrays (held by the traceback) are
    released before the pool is flushed."""
    import cupy as cp  # noqa: PLC0415
    oom = False
    try:
        return map_batch(index, codes, offs, lens, scheme, **kw)
    except MemoryError:  # cp.cuda.memory.OutOfMemoryError subclasses MemoryError; thrust (argsort in cp.unique)
        oom = True       # reports a full pool as a plain MemoryError: std::bad_alloc (2026-12-03 fix)
    if oom:
        index._dev.clear() if not index.keep else None
        cp.get_default_memory_pool().free_all_blocks()
        if lens.size < 2 or _depth > 10:
            raise cp.cuda.memory.OutOfMemoryError(0, 0, 0)
        h = lens.size // 2
        parts = []
        kw2 = {k_: v for k_, v in kw.items() if k_ != "collapse"}
        for sel in (np.arange(0, h), np.arange(h, lens.size)):
            r = map_reads_safe(index, *_subset(codes, offs, lens, sel), scheme, _depth=_depth + 1, **kw2)
            r.pop("best", None)
            if r["read"].size:
                r["read"] = sel[r["read"].astype(np.int64)]
            parts.append(r)
        res = {k_: np.concatenate([p[k_] for p in parts]) for k_ in parts[0]}
        if "collapse" in kw:
            res["best"] = best_per_read_genome(res, *kw["collapse"])
        return res


def map_stream(index, r1, r2=None, scheme=None, *, batch=None, want_err=False, **map_kw):
    """Stream reads (pairs) through the GPU mapper. Yields (batch, res, best) per batch; best is
    best_per_read_genome(res) (one row per read unit and genome). batch=None sizes batches from the
    card's free memory; an out-of-memory batch is split and retried."""
    if not batch:
        batch = auto_batch(r2 is not None)
    import cupy as cp  # noqa: PLC0415
    for b in prefetch(iter_batches(r1, r2, batch=batch, want_err=want_err)):
        cp.get_default_memory_pool().free_all_blocks()
        res = map_reads_safe(index, b["codes"], b["offs"], b["lens"], scheme, collapse=(b["n"], b["paired"]), **map_kw)
        best = res.pop("best", None)
        if best is None:
            best = best_per_read_genome(res, b["n"], b["paired"])
        if "unit" not in best:
            best["unit"] = (best["read"] % b["n"]) if b["paired"] else best["read"].astype(np.int64)
        yield b, res, best


def build_index_from_fasta(paths, out_dir, *, genome_of_path=None, min_len=0, **kw):
    """FASTA files (plain/.gz; one genome per file, or any) -> index. Contig names become
    '<genome>::<contig>' with genome = file stem unless genome_of_path(path) says otherwise."""
    import gzip  # noqa: PLC0415
    chunks, contigs, off = [], [], 0
    for p in paths:
        g = genome_of_path(p) if genome_of_path else os.path.basename(p).split(".")[0]
        op = gzip.open if p.endswith(".gz") else open
        name, buf = None, []
        with op(p, "rt") as fh:
            for line in list(fh) + [">"]:
                if line.startswith(">"):
                    if name is not None and sum(len(x) for x in buf) >= min_len:
                        c = _LUT[np.frombuffer("".join(buf).encode(), dtype=np.uint8)]
                        chunks.append(c)
                        contigs.append((f"{g}::{name}", off, c.size))
                        off += c.size
                    name, buf = line[1:].split()[0] if len(line) > 1 else None, []
                else:
                    buf.append(line.strip())
    return build_index(np.concatenate(chunks), contigs, out_dir, **kw)


def best_per_read_genome(res, nreads_unit, paired):
    """Collapse candidates to the best alignment per (read unit, genome): mates of a pair fold into
    the pair (read index r -> r % n), keeping the highest (score, matches). Returns arrays sorted by
    unit then descending score."""
    if res["read"].size == 0:
        return {k: v[:0] for k, v in res.items()} | {"unit": np.zeros(0, np.int64)}
    unit = res["read"] % nreads_unit if paired else res["read"].astype(np.int64)
    gid = res["gid"].astype(np.int64)
    o = np.lexsort((-res["matches"], -res["score"], gid, unit))
    u, g = unit[o], gid[o]
    first = np.ones(o.size, dtype=bool)
    first[1:] = (u[1:] != u[:-1]) | (g[1:] != g[:-1])
    o = o[first]
    out = {k: v[o] for k, v in res.items()}
    out["unit"] = unit[o]
    o2 = np.lexsort((-out["score"], out["unit"]))
    return {k: v[o2] for k, v in out.items()}


def paf_lines(best, ids, index, lens_unit):
    """Slim PAF-like records (one per kept candidate) for archiving; coordinates are window-based:
    target start = window start + end_ref - columns (approximate), AS = score, de = 1 - identity."""
    out = []
    for i in range(best["unit"].size):
        u = int(best["unit"][i])
        pi, ci = int(best["part"][i]), int(best["contig"][i])
        part = index.parts[pi]
        cname, clen = str(part["contig"][ci]), int(part["length"][ci])
        col, er, eq = int(best["columns"][i]), int(best["end_ref"][i]), int(best["end_query"][i])
        te = int(best["wstart"][i]) + er
        ql = int(lens_unit[u])
        out.append(f"{ids[u]}\t{ql}\t{max(0, eq - col)}\t{eq}\t{'-' if best['strand'][i] else '+'}\t{cname}\t{clen}\t"
                   f"{max(0, te - col)}\t{te}\t{int(best['matches'][i])}\t{col}\t255\ttp:A:P\t"
                   f"de:f:{1.0 - float(best['identity'][i]):.6f}\tAS:i:{int(best['score'][i])}\n")
    return out


# ------------------------------------------------------------------------------------------ map
def _prepare_reads(codes, offs, lens, k, w, chunk_bases):
    """Device buffers for a batch: qall (forward | reverse complement, separator after each read),
    the padded read offsets, and the read minimizers (hash, strand, read index, position in read).
    The per-base transient arrays (k-mer hashes, marks, packing indices) exist only for one
    sub-chunk of ~chunk_bases at a time."""
    import cupy as cp  # noqa: PLC0415
    nreads = lens.size
    roffs = offs + np.arange(nreads, dtype=np.int64)          # one separator after each read
    buf_size = int(codes.size) + nreads
    dq = cp.full(buf_size, SEP, dtype=cp.uint8)
    drc = cp.full(buf_size, SEP, dtype=cp.uint8)
    comp = cp.asarray(_COMP_SEP)
    QH, QS, QM, QP = [], [], [], []
    cum = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
    r0 = 0
    while r0 < nreads:
        r1 = int(np.searchsorted(cum, cum[r0] + chunk_bases, side="right")) - 1
        r1 = max(r1, r0 + 1)
        r1 = min(r1, nreads)
        b0, b1 = int(cum[r0]), int(cum[r1])
        sub = cp.asarray(codes[b0:b1])
        sl = cp.asarray(lens[r0:r1])
        sro = cp.asarray(roffs[r0:r1])
        it = cp.int32 if buf_size < 2 ** 31 else cp.int64
        pos = cp.arange(b0, b1, dtype=it)                       # global base index of this chunk
        pos += cp.repeat((sro - cp.asarray(offs[r0:r1])).astype(it), sl)
        dq[pos] = sub
        pos *= -1
        pos += cp.repeat((2 * sro + sl.astype(cp.int64) - 1).astype(it), sl)
        drc[pos] = comp[sub]
        del pos, sub
        # minimizers over this chunk's span of the padded forward buffer
        s0, s1 = int(roffs[r0]), int(roffs[r1 - 1] + lens[r1 - 1] + 1)
        mp, mh, ms = _minimizers(dq[s0:s1], k, w)
        mp = mp + s0
        mate = (cp.searchsorted(sro, mp, side="right") - 1).astype(cp.int32)
        QP.append((mp - sro[mate]).astype(cp.int32))
        QM.append(mate + r0)
        QH.append(mh)
        QS.append(ms)
        del mp, sl, sro
        r0 = r1
    qh = cp.concatenate(QH) if QH else cp.zeros(0, cp.uint64)
    qs = cp.concatenate(QS) if QS else cp.zeros(0, cp.uint8)
    qmate = cp.concatenate(QM) if QM else cp.zeros(0, cp.int32)
    qpos = cp.concatenate(QP) if QP else cp.zeros(0, cp.int32)
    qall = cp.concatenate([dq, drc])
    del dq, drc
    return qall, cp.asarray(roffs), buf_size, qh, qs, qmate, qpos


def map_batch(index: SeedIndex, codes, offs, lens, scheme=None, *, max_occ=200, min_seeds=1, max_cand=8,
              pad=24, band=None, K=4, min_keep_score=30, chunk_bases=None, collapse=None):
    """Map a batch of reads (codes/offs/lens from :func:`parse_fastq_chunk`) against every part.
    Returns a dict of numpy arrays, one entry per scored candidate with score >= min_keep_score:
    read (index in batch), part, contig (index in part), gid, genome, strand (0/1), wstart/wlen
    (window in contig coordinates), score, matches, columns, identity, end_ref, end_query, seeds.
    With collapse=(n_units, paired) it also returns res["best"]: the best candidate per (read unit,
    genome), computed on the GPU (see best_per_read_genome)."""
    import cupy as cp  # noqa: PLC0415
    k, w = index.k, index.w
    params = _scheme_params(scheme)
    fn_warp = _warp_module(params, K)
    _, _, fn_exp = _kernels(k, w)
    if chunk_bases is None:
        chunk_bases = int(max(5e6, min(1.5e8, 0.15 * avail_bytes() / 40)))
    t_ = _tick(None, None)
    qall, dro, buf_size, qh, qs, qmate, qpos = _prepare_reads(codes, offs, lens, k, w, chunk_bases)
    t_ = _tick("prepare", t_)
    dlens = cp.asarray(lens)
    out = {k_: [] for k_ in ("read", "part", "contig", "gid", "strand", "wstart", "wlen", "score",
                              "matches", "columns", "end_ref", "end_query", "seeds")}
    for pi in range(len(index.parts)):
        P = index.dev(pi)
        t_ = _tick("upload", t_)
        lo = cp.searchsorted(P["hash"], qh, side="left")
        cnt = cp.searchsorted(P["hash"], qh, side="right")
        cnt -= lo
        cnt[cnt > max_occ] = 0
        tot = int(cnt.sum())
        if tot == 0:
            continue
        off = cp.cumsum(cnt)
        off -= cnt
        keys = cp.empty(tot, dtype=cp.uint64)
        nq = int(qh.size)
        fn_exp(((nq + 255) // 256,), (256,), (lo.astype(cp.int64), cnt.astype(cp.int64), off.astype(cp.int64),
                                              np.int64(nq), P["pos"], P["strand"], qmate, qpos, qs, dlens, keys))
        del lo, cnt, off
        t_ = _tick("lookup_expand", t_)
        keys = cp.sort(keys)
        uk, idx0 = cp.unique(keys, return_index=True)
        cnts = cp.diff(cp.concatenate([idx0, cp.asarray([keys.size])])).astype(cp.int32)
        del keys, idx0
        # neighbour-smoothed votes (same mate/strand, bin +-1)
        nb = cnts.copy()
        for dlt in (-1, 1):
            kk = (uk.astype(cp.int64) + dlt).astype(cp.uint64)
            j = cp.searchsorted(uk, kk)
            j = cp.minimum(j, uk.size - 1)
            same = uk[j] == kk
            nb += cp.where(same, cnts[j], 0)
        # local maxima: strictly greater than the left neighbour's vote, >= the right's
        jl = cp.searchsorted(uk, (uk.astype(cp.int64) - 1).astype(cp.uint64))
        jl = cp.minimum(jl, uk.size - 1)
        left_same = uk[jl] == (uk - np.uint64(1))
        keep = (nb >= min_seeds) & ~(left_same & (cnts[jl] >= cnts))
        cand = cp.nonzero(keep)[0]
        if cand.size == 0:
            continue
        ck, cv = uk[cand], nb[cand]
        del uk, cnts, nb, jl, left_same, keep, cand
        t_ = _tick("vote", t_)
        mate = (ck >> np.uint64(30)).astype(cp.int64)
        strand = ((ck >> np.uint64(29)) & np.uint64(1)).astype(cp.int32)
        binv = (ck & np.uint64((1 << 29) - 1)).astype(cp.int64)
        # top max_cand per mate by votes
        o = cp.lexsort(cp.stack([-cv.astype(cp.int64), mate]))
        mate, strand, binv, cv = mate[o], strand[o], binv[o], cv[o]
        first = cp.searchsorted(mate, mate, side="left")
        rank = cp.arange(mate.size) - first
        sel = rank < max_cand
        mate, strand, binv, cv = mate[sel], strand[sel], binv[sel], cv[sel]
        # windows: diagonal start -> reference interval, clipped to the contig
        L = dlens[mate].astype(cp.int64)
        diag = (binv << 3) - (1 << 22) + 4
        ws = diag - pad
        ci = (cp.searchsorted(P["start"], diag + L // 2, side="right") - 1).astype(cp.int64)
        ci = cp.clip(ci, 0, P["start"].size - 1)
        cs, cl = P["start"][ci], P["length"][ci]
        ws = cp.maximum(ws, cs)
        we = cp.minimum(diag + L + pad, cs + cl)
        good = we - ws >= cp.minimum(L, 30)
        mate, strand, ws, we, ci, cv, L, diag = (x[good] for x in (mate, strand, ws, we, ci, cv, L, diag))
        if mate.size == 0:
            continue
        qo = dro[mate] + strand.astype(cp.int64) * int(buf_size)
        ql = L.astype(cp.int32)
        rl = (we - ws).astype(cp.int32)
        dg = (diag - ws).astype(cp.int32)
        bwv = cp.full(mate.size, band if band else 16, dtype=cp.int32)
        n = int(mate.size)
        t_ = _tick("windows", t_)
        order = cp.argsort(-(ql.astype(cp.int64) * cp.minimum(rl, 2 * bwv + 32 * K))).astype(cp.int32)
        res = {k_: cp.zeros(n, dtype=cp.int32) for k_ in ("score", "matches", "columns", "end_ref", "end_query")}
        sms = cp.cuda.Device().attributes["MultiProcessorCount"]
        nwarps = max(4, min(n, sms * 32))
        nwarps -= nwarps % 4
        nwarps = max(nwarps, 4)
        maxr = int(rl.max())
        multi = int(ql.max()) > 32 * K
        bstride = (maxr + 1) * 6 if multi else 6
        bnd = cp.zeros(nwarps * bstride, dtype=cp.int32)
        counter = cp.zeros(1, dtype=cp.int32)
        fn_warp((nwarps // 4,), (128,), (qall, qo.astype(cp.int64), ql, P["codes"], ws.astype(cp.int64), rl, order,
                                         np.int32(n), counter, dg, bwv, bnd, np.int64(bstride), res["score"],
                                         res["matches"], res["columns"], res["end_ref"], res["end_query"]))
        del bnd, order, qo
        t_ = _tick("score", t_)
        kept = res["score"] >= min_keep_score               # drop noise candidates on the device
        gid = cp.asarray(index.parts[pi]["gid"])[ci]
        out["read"].append(mate[kept])
        out["part"].append(cp.full(int(kept.sum()), pi, cp.int16))
        out["contig"].append(ci[kept])
        out["gid"].append(gid[kept])
        out["strand"].append(strand[kept].astype(cp.int8))
        out["wstart"].append((ws - P["start"][ci])[kept])
        out["wlen"].append(rl[kept])
        for k_ in ("score", "matches", "columns", "end_ref", "end_query"):
            out[k_].append(res[k_][kept])
        out["seeds"].append(cv[kept])
        del res, kept
        t_ = _tick("keep", t_)
    del qall, qh, qs, qmate, qpos
    dres = {k_: (cp.concatenate(v) if v else cp.zeros(0, cp.int64)) for k_, v in out.items()}
    best = None
    if collapse is not None and dres["read"].size:
        nu, paired = collapse
        unit = dres["read"] % nu if paired else dres["read"]
        o = cp.lexsort(cp.stack([-dres["matches"].astype(cp.int64), -dres["score"].astype(cp.int64),
                                 dres["gid"].astype(cp.int64), unit.astype(cp.int64)]))
        u, g = unit[o], dres["gid"][o]
        first = cp.ones(o.size, dtype=bool)
        first[1:] = (u[1:] != u[:-1]) | (g[1:] != g[:-1])
        o = o[first]
        o2 = o[cp.lexsort(cp.stack([-dres["score"][o].astype(cp.int64), unit[o].astype(cp.int64)]))]
        best = {k_: cp.asnumpy(v[o2]) for k_, v in dres.items()}
        best["unit"] = cp.asnumpy(unit[o2]).astype(np.int64)
    t_ = _tick("collapse", t_)
    out = {k_: cp.asnumpy(v) for k_, v in dres.items()}
    del dres
    t_ = _tick("to_host", t_)
    res = out

    def _finish(r):
        # genome names are NOT materialized per row (index.genomes[r["gid"]] when needed)
        c = r["columns"].astype(np.float64) if r["columns"].size else np.zeros(0)
        r["identity"] = np.divide(r["matches"], c, out=np.zeros(c.size), where=c > 0)
        return r
    res = _finish(res)
    if best is not None:
        res["best"] = _finish(best)
    return res
