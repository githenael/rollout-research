# rollout-research

Tools for finding emerging artists who sound like a given track, as a starting
point for studying how they released and marketed their music.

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
