"""gpusw.seedmap: bulk FASTQ parsing equals a plain parser; paired batches stay in step; the GPU
mapper puts reads at their true genome, strand and position and gives random reads nothing."""
import gzip
import random

import numpy as np
import pytest

from gpusw import seedmap, warp

pytestmark = pytest.mark.skipif(not warp.warp_available(), reason="needs a CUDA GPU")
RC = np.array([3, 2, 1, 0, 4], np.uint8)


def _fastq(path, reads, names, gz=True):
    op = gzip.open if gz else open
    with op(path, "wt") as fh:
        for n, s in zip(names, reads):
            fh.write(f"@{n} extra words\n{s}\n+\n{'I' * len(s)}\n")


def test_parser_matches_plain(tmp_path):
    rng = random.Random(1)
    reads = ["".join(rng.choice("ACGTN") for _ in range(rng.randint(1, 300))) for _ in range(5000)]
    names = [f"r{i}/1" for i in range(5000)]
    p = str(tmp_path / "a.fq.gz")
    _fastq(p, reads, names)
    rdr = seedmap.FastqReader(p, block=1 << 14)        # small blocks: records straddle block edges
    got_ids, got = [], []
    while True:
        ids, codes, offs, lens = rdr.take(777)[:4]
        if not ids:
            break
        got_ids += ids
        got += [codes[o:o + l] for o, l in zip(offs, lens)]
    assert got_ids == names
    for s, c in zip(reads, got):
        assert np.array_equal(c, warp.encode_dna(s))


def test_pairs_in_step(tmp_path):
    rng = random.Random(2)
    r1 = ["".join(rng.choice("ACGT") for _ in range(150)) for _ in range(3000)]
    r2 = ["".join(rng.choice("ACGT") for _ in range(149)) for _ in range(3000)]
    _fastq(str(tmp_path / "1.fq.gz"), r1, [f"p{i}/1" for i in range(3000)])
    _fastq(str(tmp_path / "2.fq.gz"), r2, [f"p{i}/2" for i in range(3000)])
    seen = 0
    for b in seedmap.iter_batches(str(tmp_path / "1.fq.gz"), str(tmp_path / "2.fq.gz"), batch=1000):
        assert b["paired"] and b["lens"].size == 2 * b["n"]
        assert b["ids"][0] == f"p{seen}"
        assert (b["lens"][:b["n"]] == 150).all() and (b["lens"][b["n"]:] == 149).all()
        seen += b["n"]
    assert seen == 3000


def test_mapper_truth(tmp_path):
    rng = np.random.default_rng(0)
    G, L = 6, 200_000
    genomes = [rng.integers(0, 4, L).astype(np.uint8) for _ in range(G)]
    seedmap.build_index(np.concatenate(genomes), [(f"g{i}::c0", i * L, L) for i in range(G)], str(tmp_path / "idx"),
                        part_bp=500_000, log=lambda *a: None)
    idx = seedmap.SeedIndex(str(tmp_path / "idx"))
    meta_minimizers = sum(p["hash"].size for p in idx.parts)
    assert all((np.diff(p["hash"].astype(np.float64)) >= 0).all() for p in idx.parts)   # sorted
    assert 0.12 * G * L < meta_minimizers < 0.25 * G * L                               # ~2/(w+1) density
    reads, truth = [], []
    for _ in range(4000):
        g, p, st = int(rng.integers(0, G)), int(rng.integers(0, L - 200)), int(rng.integers(0, 2))
        s = genomes[g][p:p + 150].copy()
        m = rng.random(150) < 0.02
        s[m] = (s[m] + rng.integers(1, 4, m.sum())) % 4
        reads.append(RC[s[::-1]] if st else s)
        truth.append((g, p, st))
    rand = [rng.integers(0, 4, 150).astype(np.uint8) for _ in range(500)]
    allr = reads + rand
    lens = np.array([len(r) for r in allr], np.int32)
    offs = np.concatenate([[0], np.cumsum(lens[:-1])]).astype(np.int64)
    res = seedmap.map_batch(idx, np.concatenate(allr), offs, lens, dict(match=2, mismatch=-4, gap_open=-6, gap_extend=-2))
    best = {}
    for r, gn, sc, ws, st in zip(res["read"], idx.genomes[res["gid"].astype(np.int64)], res["score"], res["wstart"], res["strand"]):
        if r not in best or sc > best[r][1]:
            best[r] = (gn, sc, ws, st)
    ok = sum(1 for i, (g, p, st) in enumerate(truth)
             if i in best and best[i][0] == f"g{g}" and abs(best[i][2] - p) <= 60 and best[i][3] == st)
    assert ok / 4000 >= 0.995
    assert sum(1 for i in range(4000, 4500) if i in best and best[i][1] >= 60) == 0


def test_chunked_preparation_equals_single_chunk(tmp_path):
    """Reads prepared in many small sub-chunks must give exactly the single-chunk result."""
    rng = np.random.default_rng(5)
    G, L = 4, 100_000
    genomes = [rng.integers(0, 4, L).astype(np.uint8) for _ in range(G)]
    seedmap.build_index(np.concatenate(genomes), [(f"g{i}::c0", i * L, L) for i in range(G)], str(tmp_path / "idx"),
                        part_bp=150_000, log=lambda *a: None)
    idx = seedmap.SeedIndex(str(tmp_path / "idx"))
    reads = []
    for _ in range(3000):
        g, p = int(rng.integers(0, G)), int(rng.integers(0, L - 200))
        s = genomes[g][p:p + int(rng.integers(60, 151))].copy()
        reads.append(RC[s[::-1]] if rng.random() < 0.5 else s)
    lens = np.array([len(r) for r in reads], np.int32)
    offs = np.concatenate([[0], np.cumsum(lens[:-1])]).astype(np.int64)
    codes = np.concatenate(reads)
    sch = dict(match=2, mismatch=-4, gap_open=-6, gap_extend=-2)
    one = seedmap.map_batch(idx, codes, offs, lens, sch, chunk_bases=10**9, collapse=(3000, False))
    many = seedmap.map_batch(idx, codes, offs, lens, sch, chunk_bases=5_000, collapse=(3000, False))
    for k in ("read", "gid", "score", "matches", "columns", "strand", "wstart"):
        assert np.array_equal(np.sort(one[k]), np.sort(many[k])), k
    assert np.array_equal(one["best"]["unit"], many["best"]["unit"])
    assert np.array_equal(one["best"]["score"], many["best"]["score"])


def test_fastq_reader_chains_files(tmp_path):
    """A comma-separated path list reads as one stream (a sample's runs), gz or plain, and a file
    without a final newline does not fuse its last record with the next file's first."""
    import gzip
    from gpusw.seedmap import FastqReader
    recs = [(f"r{i}", "ACGT" * (5 + i), "I" * (20 + 4 * i)) for i in range(5)]
    txt = ["@%s\n%s\n+\n%s\n" % r for r in recs]
    a, b, c = tmp_path / "a.fq.gz", tmp_path / "b.fq", tmp_path / "c.fq"
    with gzip.open(a, "wt") as fh:
        fh.write("".join(txt[:2]))
    b.write_text("".join(txt[2:4]).rstrip("\n"))
    c.write_text(txt[4])
    r = FastqReader(f"{a},{b},{c}")
    out = r.take(100)
    r.close()
    assert list(out[0]) == [x[0] for x in recs]
    assert list(out[3]) == [len(x[1]) for x in recs]
