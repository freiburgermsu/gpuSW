"""Warp-cooperative kernel (gpusw.warp): scores bit-exact with gpusw.cpu_reference_score, and
(score, matches, columns, end cell) bit-exact with warp.cpu_reference_counts, across strip
widths K (K=1 forces multi-strip handoff on short test sequences)."""
import random

import pytest

from gpusw import Scheme, cpu_reference_score, warp

pytestmark = pytest.mark.skipif(not warp.warp_available(), reason="needs a CUDA GPU")
SCH = Scheme(mode="local", match=2, mismatch=-4, gap_open=-6, gap_extend=-2)


def _mut(rng, s, rate):
    out = []
    for c in s:
        x = rng.random()
        if x < rate / 3:
            continue
        if x < 2 * rate / 3:
            out += [rng.choice("ACGT"), c]
        elif x < rate:
            out.append(rng.choice("ACGT".replace(c, "")))
        else:
            out.append(c)
    return "".join(out)


def _cases(n=120, seed=3):
    rng = random.Random(seed)
    Q, R = [], []
    for _ in range(n):
        lq = rng.choice([1, 31, 32, 33, 64, 65, 200, 257, 300])
        q = "".join(rng.choice("ACGTN" if rng.random() < 0.05 else "ACGT") for _ in range(lq))
        r = _mut(rng, q, rng.choice([0, 0.02, 0.1, 0.3])) or "A"
        r = "".join(rng.choice("ACGT") for _ in range(rng.randint(0, 30))) + r
        Q.append(q)
        R.append(r)
    return Q, R


@pytest.mark.parametrize("K", [1, 4, 8])
def test_bitexact(K):
    Q, R = _cases()
    out = warp.score_pairs(Q, R, SCH, K=K)
    for i, (q, r) in enumerate(zip(Q, R)):
        exp = warp.cpu_reference_counts(q, r, SCH)
        assert exp[0] == cpu_reference_score(q, r, SCH)
        got = (out["score"][i], out["matches"][i], out["columns"][i], out["end_ref"][i], out["end_query"][i])
        assert tuple(int(x) for x in got) == exp
