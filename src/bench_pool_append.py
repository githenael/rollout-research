"""Benchmark: growing the pool table one track at a time.

    python src/bench_pool_append.py

Before: pd.concat for every new track, which copies the whole table each time,
so building n rows costs O(n^2). After: collect rows in a list and concat once
per checkpoint (every 25 artists), which is O(n).
"""
import time

import pandas as pd

ROW = dict(lane="soul", track_id=1, title="t", artist="a", artist_id=1, fans=1000,
           hop=1, via="seed", rank=1, tempo=120.0, link="https://x")


def per_row(n):
    meta = pd.DataFrame()
    for i in range(n):
        meta = pd.concat([meta, pd.DataFrame([{**ROW, "track_id": i}])], ignore_index=True)
    return meta


def batched(n, every=50):
    meta, pending = pd.DataFrame(), []
    for i in range(n):
        pending.append({**ROW, "track_id": i})
        if len(pending) == every:
            meta = pd.concat([meta, pd.DataFrame(pending)], ignore_index=True)
            pending.clear()
    if pending:
        meta = pd.concat([meta, pd.DataFrame(pending)], ignore_index=True)
    return meta


for n in (500, 2_000, 5_000):
    t = time.perf_counter(); a = per_row(n); t1 = time.perf_counter() - t
    t = time.perf_counter(); b = batched(n); t2 = time.perf_counter() - t
    assert a.equals(b)
    print(f"{n:>6,} tracks: per-row concat {t1:6.2f}s   batched {t2:6.3f}s   ({t1 / t2:.0f}x)")
