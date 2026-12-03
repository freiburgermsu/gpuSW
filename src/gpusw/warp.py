"""Warp-cooperative local alignment for LONG sequences (reads vs genome windows).

The default ``gpusw`` kernel scores one (query, reference) pair per CUDA thread and keeps two
query-length DP rows in that thread's local memory. That suits many short pairs (16S
amplicons). For long pairs (nanopore reads, kilobases) it fails three ways: every DP cell is a
local-memory round trip (the rows do not fit on chip), a warp waits for its longest pair, and
queries above ~6 kb exceed the per-thread budget.

This module spreads ONE pair over a whole warp instead (intra-task parallelism):

* the 32 lanes split the query into a strip of ``32*K`` columns, ``K`` per lane, held in
  registers;
* reference rows stream through as an anti-diagonal wavefront: at step ``t`` lane ``l``
  computes row ``t - l``; the left-neighbour cell (H, E) arrives by ``__shfl_up_sync``;
* queries longer than one strip are processed strip by strip; the last lane hands its column
  to the next strip through a per-warp boundary buffer in global memory (only multi-strip
  pairs touch it);
* warps are persistent and pull pairs from an atomic counter, longest first, so no warp idles
  behind a long pair and no length cap exists.

Besides the optimal local score, the kernel carries along the optimal path the number of
**matches** ``M`` and **gap-compressed columns** ``C`` (matches + mismatches + gap openings),
so ``M / C`` is the gap-compressed identity minimap2 reports as ``1 - de``. Tie rules are
fixed and reproduced by :func:`cpu_reference_counts`: H prefers the diagonal, then E, then F
(strictly greater replaces); a gap prefers opening over extending on ties; a cell with
H <= 0 restarts (score and counts 0); the best cell is the first maximum in row-major order.
Scores are bit-exact with :func:`gpusw.cpu_reference_score` for the same local scheme.

Alphabet: DNA codes A=0 C=1 G=2 T=3, anything else 4 (never matches, like the ``mismatch``
unknown policy). Local mode only.
"""
from __future__ import annotations

import numpy as np

__all__ = ["encode_dna", "revcomp_codes", "score_pairs", "cpu_reference_counts", "warp_available"]

_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i
_COMP = np.array([3, 2, 1, 0, 4], dtype=np.uint8)

_SRC = r"""
#define K {K}
#define MATCH ({match})
#define MISM ({mismatch})
#define GOPEN ({gap_open})
#define GEXT ({gap_extend})
#define NEG (-536870912)
#define FULL 0xffffffffu

extern "C" __global__ void sw_warp(
    const unsigned char* __restrict__ qb, const long long* __restrict__ qo, const int* __restrict__ ql,
    const unsigned char* __restrict__ rb, const long long* __restrict__ ro, const int* __restrict__ rl,
    const int* __restrict__ order, const int npairs, int* __restrict__ counter,
    const int* __restrict__ dg, const int* __restrict__ bw,
    int* __restrict__ bnd, const long long bstride,
    int* __restrict__ o_score, int* __restrict__ o_m, int* __restrict__ o_c,
    int* __restrict__ o_i, int* __restrict__ o_j)
{{
    const int lane = threadIdx.x & 31;
    const long long wslot = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int* B = bnd + wslot * bstride;
    const int W = 32 * K;
    while (true) {{
        int idx = 0;
        if (lane == 0) idx = atomicAdd(counter, 1);
        idx = __shfl_sync(FULL, idx, 0);
        if (idx >= npairs) return;
        const int p = order[idx];
        const unsigned char* q = qb + qo[p];
        const int Lq = ql[p];
        const unsigned char* r = rb + ro[p];
        const int Lr = rl[p];
        int best = 0, bm = 0, bc = 0, bi = 0x7fffffff, bj = 0x7fffffff;
        const int nstrip = (Lq + W - 1) / W;
        const int band = bw[p], off = dg[p];
        int prev_i1 = 0;
        for (int s = 0; s < nstrip; ++s) {{
            /* rows of this strip: all, or the band around row = column + off */
            int i0 = 1, i1 = Lr;
            if (band > 0) {{
                const int c0 = s * W + 1, c1 = min((s + 1) * W, Lq);
                i0 = max(1, c0 + off - band); i1 = min(Lr, c1 + off + band);
            }}
            const int jb = s * W + lane * K;          /* 0-based first column of this lane */
            int Hp[K], Hpm[K], Hpc[K], Fp[K], Fpm[K], Fpc[K];
            unsigned char qc[K];
            #pragma unroll
            for (int k = 0; k < K; ++k) {{
                Hp[k] = 0; Hpm[k] = 0; Hpc[k] = 0; Fp[k] = NEG; Fpm[k] = 0; Fpc[k] = 0;
                const int j = jb + k;
                qc[k] = (j < Lq) ? q[j] : (unsigned char)255;
            }}
            int dH = 0, dHm = 0, dHc = 0;               /* H(i-1, jb-1) */
            int oH = 0, oHm = 0, oHc = 0, oE = NEG, oEm = 0, oEc = 0;
            const int nsteps = (i1 >= i0) ? (i1 - i0 + 1) + 31 : 0;
            for (int t = 0; t < nsteps; ++t) {{
                const int i = i0 + t - lane;            /* 1-based reference row */
                const int uH = __shfl_up_sync(FULL, oH, 1), uHm = __shfl_up_sync(FULL, oHm, 1),
                          uHc = __shfl_up_sync(FULL, oHc, 1), uE = __shfl_up_sync(FULL, oE, 1),
                          uEm = __shfl_up_sync(FULL, oEm, 1), uEc = __shfl_up_sync(FULL, oEc, 1);
                if (i >= i0 && i <= i1) {{
                    int inH, inHm, inHc, inE, inEm, inEc;
                    if (lane == 0) {{
                        if (s == 0 || i > prev_i1) {{ inH = 0; inHm = 0; inHc = 0; inE = NEG; inEm = 0; inEc = 0; }}
                        else {{
                            const int* b = B + (long long)i * 6;
                            inH = b[0]; inHm = b[1]; inHc = b[2]; inE = b[3]; inEm = b[4]; inEc = b[5];
                        }}
                    }} else {{ inH = uH; inHm = uHm; inHc = uHc; inE = uE; inEm = uEm; inEc = uEc; }}
                    const unsigned char a = r[i - 1];
                    int lH = inH, lHm = inHm, lHc = inHc, lE = inE, lEm = inEm, lEc = inEc;
                    int gH = dH, gHm = dHm, gHc = dHc;
                    #pragma unroll
                    for (int k = 0; k < K; ++k) {{
                        int Ev = lH + GOPEN, Em = lHm, Ec = lHc + 1;
                        const int ex = lE + GEXT;
                        if (ex > Ev) {{ Ev = ex; Em = lEm; Ec = lEc; }}
                        int Fv = Hp[k] + GOPEN, Fm = Hpm[k], Fc = Hpc[k] + 1;
                        const int fx = Fp[k] + GEXT;
                        if (fx > Fv) {{ Fv = fx; Fm = Fpm[k]; Fc = Fpc[k]; }}
                        const unsigned char b = qc[k];
                        const int eq = (a == b) && (a < 4);
                        int Hv = gH + (eq ? MATCH : MISM), Hm = gHm + eq, Hc = gHc + 1;
                        if (Ev > Hv) {{ Hv = Ev; Hm = Em; Hc = Ec; }}
                        if (Fv > Hv) {{ Hv = Fv; Hm = Fm; Hc = Fc; }}
                        if (Hv <= 0) {{ Hv = 0; Hm = 0; Hc = 0; }}
                        if (b != 255 && Hv > 0) {{
                            const int j = jb + k + 1;
                            if (Hv > best || (Hv == best && (i < bi || (i == bi && j < bj)))) {{
                                best = Hv; bm = Hm; bc = Hc; bi = i; bj = j;
                            }}
                        }}
                        gH = Hp[k]; gHm = Hpm[k]; gHc = Hpc[k];
                        Hp[k] = Hv; Hpm[k] = Hm; Hpc[k] = Hc;
                        Fp[k] = Fv; Fpm[k] = Fm; Fpc[k] = Fc;
                        lH = Hv; lHm = Hm; lHc = Hc; lE = Ev; lEm = Em; lEc = Ec;
                    }}
                    oH = lH; oHm = lHm; oHc = lHc; oE = lE; oEm = lEm; oEc = lEc;
                    dH = inH; dHm = inHm; dHc = inHc;
                    if (lane == 31 && s + 1 < nstrip) {{
                        int* b = B + (long long)i * 6;
                        b[0] = oH; b[1] = oHm; b[2] = oHc; b[3] = oE; b[4] = oEm; b[5] = oEc;
                    }}
                }}
            }}
            prev_i1 = i1;
            __syncwarp();
        }}
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {{
            const int ob = __shfl_down_sync(FULL, best, off), om = __shfl_down_sync(FULL, bm, off),
                      oc = __shfl_down_sync(FULL, bc, off), oi = __shfl_down_sync(FULL, bi, off),
                      oj = __shfl_down_sync(FULL, bj, off);
            if (ob > best || (ob == best && (oi < bi || (oi == bi && oj < bj)))) {{
                best = ob; bm = om; bc = oc; bi = oi; bj = oj;
            }}
        }}
        if (lane == 0) {{
            o_score[p] = best; o_m[p] = bm; o_c[p] = bc;
            o_i[p] = best > 0 ? bi : 0; o_j[p] = best > 0 ? bj : 0;
        }}
        __syncwarp();
    }}
}}
"""

_MODULES: dict = {}


def warp_available() -> bool:
    try:
        import cupy as cp  # noqa: PLC0415
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


def encode_dna(seq) -> np.ndarray:
    """str/bytes -> uint8 codes (A0 C1 G2 T3, other 4)."""
    b = seq.encode() if isinstance(seq, str) else bytes(seq)
    return _LUT[np.frombuffer(b, dtype=np.uint8)]


def revcomp_codes(codes: np.ndarray) -> np.ndarray:
    return _COMP[codes[::-1]]


def _scheme_params(scheme):
    if scheme is None:
        return dict(match=2, mismatch=-4, gap_open=-6, gap_extend=-2)
    if isinstance(scheme, dict):
        return dict(scheme)
    if getattr(scheme, "mode", "local") != "local" or getattr(scheme, "matrix", None) is not None:
        raise ValueError("warp kernel: local mode with match/mismatch scoring only")
    return dict(match=scheme.match, mismatch=scheme.mismatch, gap_open=scheme.gap_open,
                gap_extend=scheme.gap_extend)


def _module(params, K):
    import cupy as cp  # noqa: PLC0415
    key = (tuple(sorted(params.items())), K, cp.cuda.runtime.getDevice())
    if key not in _MODULES:
        src = _SRC.format(K=K, **params)
        _MODULES[key] = cp.RawModule(code=src, options=("--std=c++14",)).get_function("sw_warp")
    return _MODULES[key]


def _pack(seqs):
    arrs = [s if isinstance(s, np.ndarray) else encode_dna(s) for s in seqs]
    lens = np.fromiter((len(a) for a in arrs), dtype=np.int64, count=len(arrs))
    offs = np.zeros(len(arrs), dtype=np.int64)
    if len(arrs) > 1:
        offs[1:] = np.cumsum(lens[:-1])
    buf = np.concatenate(arrs) if arrs else np.zeros(0, np.uint8)
    return buf.astype(np.uint8, copy=False), offs, lens.astype(np.int32)


def score_pairs(queries, refs, scheme=None, *, K: int = 8, threads: int = 128,
                max_warps: int | None = None, boundary_budget: float = 3e9,
                diag=None, band=None):
    """Score 1:1 (query, reference) pairs with the warp kernel.

    queries, refs : equal-length sequences of str/bytes or uint8 code arrays (see encode_dna);
                    orient reads (revcomp_codes) before calling.
    scheme        : gpusw.Scheme (local, match/mismatch) or dict(match, mismatch, gap_open,
                    gap_extend); default minimap2-like 2 / -4 / -6 / -2.
    diag, band    : optional banding. ``diag[p]`` is the reference row expected to align with
                    query column 1 minus 1 (row = column + diag), e.g. from a minimap2 chain;
                    ``band`` is an int or per-pair array of half-widths (0 = full matrix).
                    Only rows within the band of each 32*K-column strip are computed, so the
                    result is the best local alignment inside the band.
    Returns dict of numpy arrays: score, matches, columns (gap-compressed), identity
    (matches/columns, 0 where no alignment), end_ref, end_query (1-based end of the best cell).
    """
    import cupy as cp  # noqa: PLC0415
    n = len(queries)
    if n != len(refs):
        raise ValueError("queries and refs must pair 1:1")
    out = {k: np.zeros(n, np.int32) for k in ("score", "matches", "columns", "end_ref", "end_query")}
    if n == 0:
        out["identity"] = np.zeros(0)
        return out
    params = _scheme_params(scheme)
    qb, qo, ql = _pack(queries)
    rb, ro, rl = _pack(refs)
    work = ql.astype(np.int64) * rl.astype(np.int64)
    order = np.argsort(-work, kind="stable").astype(np.int32)
    fn = _module(params, K)
    dev = cp.cuda.Device()
    sms = dev.attributes["MultiProcessorCount"]
    maxr = int(rl.max())
    # the boundary buffer is only read by multi-strip pairs; size the persistent warp pool so it fits
    per_warp = (maxr + 1) * 6 * 4 if int(ql.max()) > 32 * K else 24
    wpb = threads // 32
    nwarps = max_warps or sms * 32
    nwarps = int(max(wpb, min(nwarps, n, boundary_budget // per_warp)))
    nwarps -= nwarps % wpb or 0
    nwarps = max(nwarps, wpb)
    dg = np.zeros(n, np.int32) if diag is None else np.asarray(diag, dtype=np.int32)
    bwa = np.zeros(n, np.int32) if band is None else (np.full(n, int(band), np.int32)
                                                        if np.isscalar(band) else np.asarray(band, np.int32))
    if band is not None:
        work = ql.astype(np.int64) * np.minimum(rl, 2 * bwa + 32 * K).astype(np.int64)
        order = np.argsort(-work, kind="stable").astype(np.int32)
    d = {k: cp.asarray(v) for k, v in dict(qb=qb, qo=qo, ql=ql, rb=rb, ro=ro, rl=rl, order=order,
                                           dg=dg, bw=bwa).items()}
    counter = cp.zeros(1, dtype=cp.int32)
    bstride = (maxr + 1) * 6 if per_warp > 24 else 6
    bnd = cp.zeros(nwarps * bstride, dtype=cp.int32)
    res = {k: cp.zeros(n, dtype=cp.int32) for k in ("score", "matches", "columns", "end_ref", "end_query")}
    blocks = nwarps // wpb
    fn((blocks,), (threads,), (d["qb"], d["qo"], d["ql"], d["rb"], d["ro"], d["rl"], d["order"],
                              np.int32(n), counter, d["dg"], d["bw"], bnd, np.int64(bstride), res["score"],
                              res["matches"], res["columns"], res["end_ref"], res["end_query"]))
    cp.cuda.Device().synchronize()
    out = {k: cp.asnumpy(v) for k, v in res.items()}
    c = out["columns"].astype(np.float64)
    out["identity"] = np.divide(out["matches"], c, out=np.zeros(n), where=c > 0)
    out["cells"] = int(work.sum())
    return out


def cpu_reference_counts(query, ref, scheme=None):
    """Pure-Python oracle of the warp kernel (score, matches, columns, end_ref, end_query), with
    the same recurrences and tie rules. O(len(query) * len(ref)); for tests."""
    p = _scheme_params(scheme)
    q = query if isinstance(query, np.ndarray) else encode_dna(query)
    r = ref if isinstance(ref, np.ndarray) else encode_dna(ref)
    NEG = -536870912
    Lq = len(q)
    Hp = [(0, 0, 0)] * (Lq + 1)
    Fp = [(NEG, 0, 0)] * (Lq + 1)
    best = (0, 0, 0, 0, 0)
    for i in range(1, len(r) + 1):
        a = int(r[i - 1])
        Hc = [(0, 0, 0)] * (Lq + 1)
        Fc = [(NEG, 0, 0)] * (Lq + 1)
        E = (NEG, 0, 0)
        for j in range(1, Lq + 1):
            b = int(q[j - 1])
            lH = Hc[j - 1]
            Ev = (lH[0] + p["gap_open"], lH[1], lH[2] + 1)
            if E[0] + p["gap_extend"] > Ev[0]:
                Ev = (E[0] + p["gap_extend"], E[1], E[2])
            up = Hp[j]
            Fv = (up[0] + p["gap_open"], up[1], up[2] + 1)
            if Fp[j][0] + p["gap_extend"] > Fv[0]:
                Fv = (Fp[j][0] + p["gap_extend"], Fp[j][1], Fp[j][2])
            eq = int(a == b and a < 4)
            g = Hp[j - 1]
            Hv = (g[0] + (p["match"] if eq else p["mismatch"]), g[1] + eq, g[2] + 1)
            if Ev[0] > Hv[0]:
                Hv = Ev
            if Fv[0] > Hv[0]:
                Hv = Fv
            if Hv[0] <= 0:
                Hv = (0, 0, 0)
            if Hv[0] > best[0]:
                best = (Hv[0], Hv[1], Hv[2], i, j)
            Hc[j], Fc[j], E = Hv, Fv, Ev
        Hp, Fp = Hc, Fc
    return best
