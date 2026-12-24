# rollout-research

Tools for finding emerging artists who sound like a given track, as a starting
point for studying how they released and marketed their music.

![Terminal demo: search benchmark (200k tracks in 28 ms), pool-building benchmark, and tests](docs/search-demo.gif)

## How it works

1. **Fingerprint tracks:** tempo, key, loudness and spectral features (`src/analyze.py`).
2. **Build a pool:** start from seed artists in each genre, expand through Deezer's
   related artists, and fingerprint 30-second previews (`src/build_pool.py`).
3. **Embed the audio:** CLAP models turn each preview into a vector for similarity
   search (`src/embed_pool_v2.py`, `src/embed_pool_v3.py`).
4. **Check the model:** a known-answer test on four very different songs, to confirm
   it can tell genres apart before trusting it (`src/known_answer_test.py`).
5. **Find emerging artists:** filter matches by audience size and first release year
   (`src/sample.py`).

## Run it

```
pip install -r requirements.txt
cp src/seeds.example.json src/seeds.json    # then add your own genres and artists
python src/build_pool.py --max-artists 60
```

The embedding steps also need `requirements-ml.txt`.

The research data, notes and matching scripts for my own songs are kept private.

## Searching the pool fast (`src/search.py`)

`SoundIndex` holds the pool's audio embeddings and answers "which tracks sound most like this one?"

- **At build time:** drop rows whose embedding failed (NaN), scale every row to unit length so cosine similarity becomes a plain dot product, and keep one contiguous float32 matrix.
- **Per query:** one matrix-vector product, then `np.argpartition` to pick the top k in O(n) without sorting all n scores. Only those k get sorted. Filters (max audience size, artists to skip, one track per artist) are a boolean mask applied before the partition.
- `search_many` answers a batch of queries with one matrix-matrix product.

`python src/bench_search.py` (512-dim embeddings, top 20, 2% failed rows; all three return the same top 20):

| pool size | Python loop | numpy + full sort | SoundIndex |
|---|---|---|---|
| 2,000 | 6.3 ms | 1.2 ms | 0.19 ms |
| 20,000 | 72 ms | 20 ms | 1.6 ms |
| 200,000 | 677 ms | 247 ms | 26 ms |

**Building the pool:** `build_pool.py` used to `pd.concat` one row at a time, copying the whole table for every track. It now collects rows in a list and concatenates once per checkpoint. `python src/bench_pool_append.py`: 5,000 tracks go from 1.61 s to 0.04 s (43×). In a real run, downloading previews still takes most of the time.

Tests: `python -m pytest tests`
