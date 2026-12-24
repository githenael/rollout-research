"""Find the pool tracks that sound most like a query track.

The pool is a matrix of audio embeddings, one row per track (data/pool_msclap.npy,
NaN rows where embedding failed) plus pool.csv metadata, row for row.

SoundIndex does the expensive work once, at build time:
  * drops the NaN rows,
  * scales every row to unit length, so cosine similarity is a plain dot product,
  * keeps the matrix float32 and C-contiguous for fast BLAS.

A query is then one matrix-vector product (n x d) and np.argpartition, which finds
the top k in O(n) instead of sorting all n scores (O(n log n)); only those k get
sorted. Filters (audience size, artists to skip) are a boolean mask applied before
the partition, so they cost O(n) too.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np


@dataclass
class Match:
    row: int          # row in the original pool (pool.csv)
    score: float      # cosine similarity, -1..1


class SoundIndex:
    def __init__(self, vectors: np.ndarray, fans: Optional[Sequence[float]] = None,
                 artist_ids: Optional[Sequence] = None):
        vectors = np.asarray(vectors, dtype=np.float32)
        ok = ~np.isnan(vectors).any(axis=1)
        self.rows = np.flatnonzero(ok)                       # index -> pool row
        v = vectors[ok]
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        self.unit = np.ascontiguousarray(v / np.maximum(norms, 1e-9), dtype=np.float32)
        self.fans = None if fans is None else np.asarray(fans, dtype=np.float64)[ok]
        self.artists = None if artist_ids is None else np.asarray(artist_ids)[ok]

    def __len__(self) -> int:
        return len(self.rows)

    def _mask(self, max_fans, skip_artists):
        mask = np.ones(len(self), bool)
        if max_fans is not None and self.fans is not None:
            mask &= self.fans <= max_fans
        if skip_artists and self.artists is not None:
            mask &= ~np.isin(self.artists, list(skip_artists))
        return mask

    def search(self, query: np.ndarray, k: int = 10, max_fans: Optional[float] = None,
               skip_artists: Iterable = (), one_per_artist: bool = False) -> List[Match]:
        """Top-k most similar pool tracks to `query`, best first."""
        q = np.asarray(query, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-9)
        scores = self.unit @ q                                # one BLAS gemv: O(n * d)
        mask = self._mask(max_fans, set(skip_artists))
        scores = np.where(mask, scores, -np.inf)
        allowed = int(mask.sum())
        if not allowed:
            return []
        # With one_per_artist, fetch extra candidates so duplicates can be dropped.
        want = min(allowed, k * 4 if one_per_artist and self.artists is not None else k)
        top = np.argpartition(-scores, want - 1)[:want]       # O(n) selection, unordered
        top = top[np.argsort(-scores[top])]                   # sort only those: O(k log k)
        out, seen = [], set()
        for i in top:
            if one_per_artist and self.artists is not None:
                if self.artists[i] in seen:
                    continue
                seen.add(self.artists[i])
            out.append(Match(int(self.rows[i]), float(scores[i])))
            if len(out) == k:
                break
        return out

    def search_many(self, queries: np.ndarray, k: int = 10) -> np.ndarray:
        """Top-k pool rows for each query at once: one matrix-matrix product."""
        Q = np.asarray(queries, dtype=np.float32)
        Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
        S = Q @ self.unit.T                                   # (queries, n)
        k = min(k, S.shape[1])
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(S, top, 1).argsort(1)[:, ::-1]
        return self.rows[np.take_along_axis(top, order, 1)]
