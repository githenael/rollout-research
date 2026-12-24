# rollout-research

Tools for finding emerging artists who sound like a given track, as a starting
point for studying how they released and marketed their music.

![Terminal demo: search benchmark (200k tracks in 28 ms), pool-building benchmark, and tests](docs/search-demo.gif)

## Quick start

Give it a song and a few artists in the same world. It builds a pool of related
artists from Deezer (free, no key), then lists the smaller ones who sound closest.

```
pip install -r requirements.txt
python src/soundalike.py my_song.wav --seeds "Curtis Mayfield, Al Green"
```

The first run fingerprints about 120 previews, so it takes a few minutes. After
that, leave off `--seeds` to search the pool you already have, or add more seeds to
grow it. Matches are printed and saved with Deezer links to `data/similar_my_song.csv`.

| option | what it does |
|---|---|
| `--track "artist title"` | search with a released song's preview instead of a file |
| `--max-fans 50000` | only artists with this many Deezer fans or fewer (default 200,000) |
| `--min-year 2020` | only artists whose first release is this year or later (default 2015) |
| `--everyone` | ignore audience size and first release |
| `--same-tempo` | only tracks near the song's tempo, counting half and double time |
| `--check` | test how well the matching separates your groups of seeds |

## In your browser

```
python src/app.py
```

Drop in a song, or name one that's already out, then pick a match to see:

- **Why it sounds similar:** both songs on the same scales for tempo, low end,
  brightness, attack and loudness, with a plain summary of what they share.
- **How it was rolled out:** your own research if you have it, plus a timeline of what
  the artist released in the year before and after.
- **Links:** the song on streaming apps, and the artist's own Instagram, TikTok and
  YouTube where MusicBrainz lists them. Searches are marked as searches.

- **Your ear:** mark each match "Sounds right" or "Doesn't fit". Kept matches get their own
  list, and you can see how often you agree with the search.

It runs on your computer and your song is never uploaded. It uses the pool built above,
and the music model described below if that's installed.

**Research this rollout** searches the web and drafts what happened, in order, for you to
check, edit and save. Code rejects any step whose source isn't a page the search really
returned.

Then **every claim is checked against its source**. The app opens each page, a second model
looks for the words that back the claim, and code confirms that quote is really there and
that the date appears. You see the quote next to each step, and what needs your eye: claims
the page only partly backs, contradicts or doesn't mention, and pages that wouldn't open
(common for Spotify, TikTok and YouTube). "Confirmed" means the page says it, not that the
page is right.

This uses your Anthropic API key, with up to 6 searches a run. Set the key before starting the app, and
never put it in a file here:

```
read -s "ANTHROPIC_API_KEY?Key: " && export ANTHROPIC_API_KEY   # zsh
python src/app.py
```

Only the artist, song title and release dates are sent, never your audio. Without a key you
can still write the research yourself. Both are saved in `data/rollouts.json`.

To show your own research, save it as `data/rollout_coding.csv` with one row per artist.
Only `artist` is required. Useful columns: `breakout_y_n`, `breakout_release` (use `->`
between steps), `release_date`, `teaser_shortform_y_n`, `teaser_platform`, `teaser_weeks_before`,
`features_y_n`, `press_y_n`, `label_status`, `notes`, `sources`.

Measure your own songs (tempo, key, loudness, low end) with
`python src/analyze.py path/to/songs/`.

## How it works

1. **Build a pool** (`src/build_pool.py`): start from seed artists, expand through
   Deezer's related artists, and fingerprint 30-second previews: timbre, harmony,
   rhythm, brightness and low end (`src/features.py`).
2. **Match** (`src/soundalike.py`): put every feature on the same scale, then rank
   the pool by cosine similarity to your song, one track per artist.
3. **Keep the emerging ones:** filter by audience size and first release year.

**How good is it?** With a soul group and an indie rock group of 80 tracks each,
74% of a track's nearest matches by other artists came from its own group. Random
picks would give 49%. So it's a way to find artists worth a listen, not a verdict.
Run `--check` on your own pool to see how it does there.

For a stronger match, a music model (Microsoft CLAP) can replace the fingerprints:
`pip install -r requirements-ml.txt`, `python src/embed_pool_v3.py`, then add
`--model msclap`. `src/known_answer_test.py` checks that a model can tell genres
apart before you trust it.

To build several groups at once, copy `src/seeds.example.json` to `src/seeds.json`,
add your own, and run `python src/build_pool.py`.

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

Tests: `python -m pytest tests`. They need no network. A separate check in CI builds a small pool from the real Deezer.
