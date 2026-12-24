import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from search import SoundIndex  # noqa: E402


def brute(vectors, q, k):
    ok = ~np.isnan(vectors).any(1)
    s = np.full(len(vectors), -np.inf)
    v = vectors[ok]
    s[ok] = (v @ q) / (np.linalg.norm(v, axis=1) * np.linalg.norm(q))
    return list(np.argsort(-s)[:k])


def test_matches_brute_force_and_skips_failed_rows():
    rng = np.random.default_rng(3)
    pool = rng.standard_normal((500, 64)).astype(np.float32)
    pool[[5, 50, 499]] = np.nan
    idx = SoundIndex(pool)
    assert len(idx) == 497
    for _ in range(5):
        q = rng.standard_normal(64).astype(np.float32)
        got = [m.row for m in idx.search(q, 10)]
        assert got == brute(pool, q, 10)
        assert not {5, 50, 499} & set(got)


def test_exact_copy_scores_one():
    rng = np.random.default_rng(4)
    pool = rng.standard_normal((100, 32)).astype(np.float32)
    top = SoundIndex(pool).search(pool[42] * 3, 1)[0]   # scale doesn't matter
    assert top.row == 42 and abs(top.score - 1) < 1e-5


def test_filters_and_one_per_artist():
    pool = np.eye(6, dtype=np.float32)
    pool[1] = pool[0] * 0.99 + pool[1] * 0.01             # rows 0 and 1 nearly identical
    fans = [10, 20, 5_000_000, 30, 40, 50]
    artists = ["a", "a", "b", "c", "d", "e"]
    idx = SoundIndex(pool, fans=fans, artist_ids=artists)
    q = pool[0]
    assert [m.row for m in idx.search(q, 2)] == [0, 1]
    assert [m.row for m in idx.search(q, 2, one_per_artist=True)][0] == 0
    assert 1 not in [m.row for m in idx.search(q, 2, one_per_artist=True)]
    assert 0 not in [m.row for m in idx.search(q, 3, skip_artists=["a"])]
    big = SoundIndex(np.tile(pool[0], (3, 1)), fans=[1, 9_000_000, 2])
    assert 1 not in [m.row for m in big.search(pool[0], 3, max_fans=1_000_000)]


def test_search_many_agrees_with_search():
    rng = np.random.default_rng(5)
    pool = rng.standard_normal((300, 16)).astype(np.float32)
    idx = SoundIndex(pool)
    Q = rng.standard_normal((4, 16)).astype(np.float32)
    many = idx.search_many(Q, 5)
    for q, row in zip(Q, many):
        assert list(row) == [m.row for m in idx.search(q, 5)]
