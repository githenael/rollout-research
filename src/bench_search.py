"""Benchmark: SoundIndex vs. a straightforward search, on a synthetic pool.

    python src/bench_search.py

The straightforward version is what a first draft looks like: for each pool row,
compute the cosine similarity (with both norms) in Python, then sort every score.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from search import SoundIndex  # noqa: E402


def naive(vectors, q, k):
    scores = []
    for i, v in enumerate(vectors):
        if np.isnan(v[0]):
            continue
        scores.append((float(v @ q / (np.linalg.norm(v) * np.linalg.norm(q))), i))
    scores.sort(reverse=True)
    return [i for _, i in scores[:k]]


def vectorized_full_sort(vectors, q, k):
    ok = ~np.isnan(vectors[:, 0])
    v = vectors[ok]
    s = (v @ q) / (np.linalg.norm(v, axis=1) * np.linalg.norm(q))
    return np.flatnonzero(ok)[np.argsort(-s)[:k]].tolist()


def clock(fn, reps):
    t = time.perf_counter()
    for _ in range(reps):
        out = fn()
    return (time.perf_counter() - t) / reps * 1000, out


def main():
    rng = np.random.default_rng(0)
    d, k = 512, 20
    print(f"{'pool':>8} {'naive loop':>12} {'numpy + full sort':>18} {'SoundIndex':>11}  same top-{k}")
    for n in (2_000, 20_000, 200_000):
        pool = rng.standard_normal((n, d)).astype(np.float32)
        pool[rng.choice(n, n // 50, replace=False)] = np.nan       # 2% failed embeddings
        q = rng.standard_normal(d).astype(np.float32)
        index = SoundIndex(pool)
        reps = 3 if n >= 200_000 else 10
        t_naive, a = clock(lambda: naive(pool, q, k), 1 if n >= 20_000 else 3)
        t_full, b = clock(lambda: vectorized_full_sort(pool, q, k), reps)
        t_idx, c = clock(lambda: [m.row for m in index.search(q, k)], reps * 10)
        same = a == b == c
        print(f"{n:>8,} {t_naive:>10.1f}ms {t_full:>16.2f}ms {t_idx:>9.2f}ms  {same}")


if __name__ == "__main__":
    main()
