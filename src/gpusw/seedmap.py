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
           "FastqReader", "iter_batches", "best_per_read_genome", "paf_lines"]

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
def build_index(codes, contigs, out_dir, *, k=19, w=10, part_bp=400_000_000, chunk_bp=50_000_000,
                genome_of=None, log=print):
    """codes: uint8 array (A0 C1 G2 T3 other 4) of all contigs concatenated (e.g. mag_read_lca's
    db.codes.npy, memory-mappable); contigs: list of (name, offset, length) into ``codes``.
    Writes ``out_dir/part_<i>.npz`` (codes with separators, sorted minimizer hashes, positions,
    strands, contig table) and ``out_dir/index.json``."""
    import cupy as cp  # noqa: PLC0415
    os.makedirs(out_dir, exist_ok=True)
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


class SeedIndex:
    """Loaded index parts; each part is moved to the GPU when mapped (one at a time)."""

    def __init__(self, idx_dir, keep_on_gpu=False):
        self.dir = idx_dir
        self.meta = json.load(open(os.path.join(idx_dir, "index.json")))
        self.k, self.w = self.meta["k"], self.meta["w"]
        self.parts = [dict(np.load(os.path.join(idx_dir, p["file"]))) for p in self.meta["parts"]]
        self.keep = keep_on_gpu
        self._dev = {}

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
        return [], np.zeros(0, np.uint8), np.zeros(0, np.int64), np.zeros(0, np.int32), None, 0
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
    return ids, codes, offs, lens, err, int(nl[-1] + 1)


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


class FastqReader:
    """Block reader for FASTQ (.gz through isal when available, else gzip); yields parsed records in
    bulk. ``take(n)`` returns up to n records (fewer at EOF) as parse_fastq_chunk tuples."""

    def __init__(self, path, block=32 << 20):
        if path.endswith(".gz"):
            try:
                from isal import igzip  # noqa: PLC0415
                self.f = igzip.open(path, "rb")
            except ImportError:
                import gzip  # noqa: PLC0415
                self.f = gzip.open(path, "rb")
        else:
            self.f = open(path, "rb")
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
        self.buf = self.buf[parsed[5]:]
        return parsed

    def close(self):
        self.f.close()


def _strip_mate(ids):
    return [x[:-2] if len(x) > 2 and x[-2] == "/" and x[-1] in "12" else x for x in ids]


def iter_batches(r1, r2=None, batch=500_000, want_err=False):
    """Yield batches: dict(ids, codes, offs, lens, err, n) where reads 0..n-1 are mate 1 (or single
    reads) and n..2n-1 mate 2 (paired)."""
    a, b = FastqReader(r1), (FastqReader(r2) if r2 else None)
    try:
        while True:
            i1, c1, o1, l1, e1, _ = a.take(batch, want_err)
            n = len(i1)
            if n == 0:
                return
            if b is None:
                yield dict(ids=_strip_mate(i1), codes=c1, offs=o1, lens=l1, err=e1, n=n, paired=False)
                continue
            i2, c2, o2, l2, e2, _ = b.take(n)
            if len(i2) != n:
                raise ValueError(f"mate files differ in length near read {i1[len(i2)] if len(i2) < n else '?'}")
            ids = _strip_mate(i1)
            if ids != _strip_mate(i2):
                bad = next(k for k, (x, y) in enumerate(zip(ids, _strip_mate(i2))) if x != y)
                raise ValueError(f"mate files out of step: {i1[bad]} vs {i2[bad]}")
            yield dict(ids=ids, codes=np.concatenate([c1, c2]), offs=np.concatenate([o1, o2 + c1.size]),
                       lens=np.concatenate([l1, l2]), err=e1, n=n, paired=True)
    finally:
        a.close()
        if b:
            b.close()


def build_index_from_fasta(paths, out_dir, *, genome_of_path=None, **kw):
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
                    if name is not None:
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
    gid = np.unique(res["genome"], return_inverse=True)[1]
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
def map_batch(index: SeedIndex, codes, offs, lens, scheme=None, *, max_occ=200, min_seeds=1, max_cand=16,
              pad=24, band=None, K=4):
    """Map a batch of reads (codes/offs/lens from :func:`parse_fastq_chunk`) against every part.
    Returns a dict of numpy arrays, one entry per scored candidate: read (index in batch), part,
    contig (index in part), genome (str), strand (0/1), wstart/wlen (window in contig coordinates),
    score, matches, columns, identity, end_ref, end_query, seeds (votes)."""
    import cupy as cp  # noqa: PLC0415
    k, w = index.k, index.w
    params = _scheme_params(scheme)
    fn_warp = _warp_module(params, K)
    _, _, fn_exp = _kernels(k, w)
    buf, roffs = _pack_with_sep(codes, offs, lens)
    rcbuf = _revcomp_buffer(buf, roffs, lens)
    nreads = lens.size
    dq = cp.asarray(buf)
    qpos_g, qh, qs = _minimizers(dq, k, w)
    droffs = cp.asarray(roffs)
    qmate = (cp.searchsorted(droffs, qpos_g, side="right") - 1).astype(cp.int32)
    qpos = (qpos_g - droffs[qmate]).astype(cp.int32)
    dlens = cp.asarray(lens)
    qall = cp.asarray(np.concatenate([buf, rcbuf]))
    out = {k_: [] for k_ in ("read", "part", "contig", "genome", "strand", "wstart", "wlen", "score",
                              "matches", "columns", "end_ref", "end_query", "seeds")}
    for pi in range(len(index.parts)):
        P = index.dev(pi)
        lo = cp.searchsorted(P["hash"], qh, side="left")
        hi = cp.searchsorted(P["hash"], qh, side="right")
        cnt = hi - lo
        cnt = cp.where(cnt > max_occ, 0, cnt).astype(cp.int64)
        tot = int(cnt.sum())
        if tot == 0:
            continue
        off = (cp.cumsum(cnt) - cnt).astype(cp.int64)
        keys = cp.empty(tot, dtype=cp.uint64)
        nq = int(qh.size)
        fn_exp(((nq + 255) // 256,), (256,), (lo.astype(cp.int64), cnt, off, np.int64(nq), P["pos"],
                                              P["strand"], qmate, qpos, qs, dlens, keys))
        keys = cp.sort(keys)
        uk, idx0 = cp.unique(keys, return_index=True)
        cnts = cp.diff(cp.concatenate([idx0, cp.asarray([keys.size])])).astype(cp.int32)
        del keys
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
        qo = cp.asarray(roffs)[mate] + strand.astype(cp.int64) * int(buf.size)
        ql = L.astype(cp.int32)
        rl = (we - ws).astype(cp.int32)
        dg = (diag - ws).astype(cp.int32)
        bwv = cp.full(mate.size, band if band else 16, dtype=cp.int32)
        n = int(mate.size)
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
        gen = index.parts[pi]["genome"]
        cih = cp.asnumpy(ci)
        out["read"].append(cp.asnumpy(mate))
        out["part"].append(np.full(n, pi, np.int16))
        out["contig"].append(cih)
        out["genome"].append(gen[cih])
        out["strand"].append(cp.asnumpy(strand).astype(np.int8))
        out["wstart"].append(cp.asnumpy(ws - cs[good] if False else ws - P["start"][ci]))
        out["wlen"].append(cp.asnumpy(rl))
        for k_ in ("score", "matches", "columns", "end_ref", "end_query"):
            out[k_].append(cp.asnumpy(res[k_]))
        out["seeds"].append(cp.asnumpy(cv))
    res = {k_: (np.concatenate(v) if v else np.zeros(0)) for k_, v in out.items()}
    c = res["columns"].astype(np.float64) if res["columns"].size else np.zeros(0)
    res["identity"] = np.divide(res["matches"], c, out=np.zeros(c.size), where=c > 0)
    return res
