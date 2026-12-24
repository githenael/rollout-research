"""Give it a song, get back smaller artists who sound like it.

  python src/soundalike.py song.wav --seeds "Curtis Mayfield, Al Green"
      Builds a pool of artists around the seeds, then searches it with your song.

  python src/soundalike.py song.wav
      Searches the pool you already have.

  python src/soundalike.py --track "Al Green Let's Stay Together"
      Searches with a released song's 30-second preview instead of a file.

  python src/soundalike.py --check
      Tests how well the pool's sound matching tells your lanes apart.

Matches are saved to data/similar_<song>.csv.
"""
from __future__ import annotations

import argparse, importlib.util, os, re, sys

import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_pool import DATA, build_lane, fingerprint_url, get, load_pool
from features import fingerprint, load_clip, tempo_match
from sample import release_years
from search import SoundIndex


WEAK = 0.3   # below this, a match is a loose resemblance at best


class Scaler:
    """Puts every feature on the same scale, measured over the pool.

    Raw features have wildly different units (brightness is in the thousands of
    Hz, low-end share is below 1), so unscaled cosine similarity would compare
    little more than brightness.
    """
    def __init__(self, vectors):
        v = np.asarray(vectors, dtype=np.float32)
        self.mean = np.nanmean(v, axis=0)
        self.std = np.maximum(np.nanstd(v, axis=0), 1e-6)

    def __call__(self, v):
        # Cap outliers so one odd feature can't decide the match.
        return np.clip((np.asarray(v, dtype=np.float32) - self.mean) / self.std, -4, 4)


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "song"


def find_matches(meta, vectors, query, k=15, max_fans=None, min_year=None, tempo=None,
                 skip_artists=(), years=release_years):
    """The k best matches as a table, one track per artist, best first."""
    index = SoundIndex(vectors, fans=meta.fans, artist_ids=meta.artist_id)
    ranked = index.search(query, k=len(index), max_fans=max_fans, skip_artists=skip_artists,
                          one_per_artist=tempo is None)
    rows, seen = [], set()
    for m in ranked:
        if m.score <= 0:      # from here on, tracks are less alike than two random ones
            break
        t = meta.iloc[m.row]
        if t.artist_id in seen or (tempo and not tempo_match(t.tempo, tempo)):
            continue
        seen.add(t.artist_id)
        # Release dates need a request per artist, so look them up only as needed.
        first = None
        if min_year:
            first = years(int(t.artist_id))[0]
            if first is None or first < min_year:
                continue
        rows.append(dict(artist=t.artist, title=t.title, similarity=round(m.score, 3), fans=int(t.fans),
                         first_release=first, tempo=t.tempo, lane=t.lane, link=t.link, row=int(m.row)))
        if len(rows) == k:
            break
    return pd.DataFrame(rows)


def check(meta, vectors, k=5):
    """How often a track's nearest neighbors come from its own lane.

    Returns (share found, share expected from random picks). Other tracks by the
    same artist are left out, since matching an artist to themselves is easy.
    """
    unit = np.asarray(vectors, dtype=np.float32)
    ok = ~np.isnan(unit).any(axis=1)
    unit = unit[ok] / np.maximum(np.linalg.norm(unit[ok], axis=1, keepdims=True), 1e-9)
    lane, artist = meta.lane.to_numpy()[ok], meta.artist_id.to_numpy()[ok]
    hits, chance = [], []
    for i in range(len(unit)):
        others = np.flatnonzero(artist != artist[i])
        if len(others) < k:
            continue
        top = others[np.argsort(-(unit[others] @ unit[i]))[:k]]
        hits.append((lane[top] == lane[i]).mean())
        chance.append((lane[others] == lane[i]).mean())
    return (float(np.mean(hits)), float(np.mean(chance))) if hits else (float("nan"), float("nan"))


def load_vectors(model, meta, fingerprints, data=DATA):
    """The pool's vectors for one model, and the function that prepares a query."""
    if model == "fingerprint":
        scale = Scaler(fingerprints)
        return scale(fingerprints), scale
    path = os.path.join(data, "pool_msclap.npy")
    if not os.path.exists(path) or len(np.load(path, mmap_mode="r")) != len(meta):
        raise SystemExit("The msclap vectors are missing or out of date. Run: python src/embed_pool_v3.py")
    # CLAP vectors all point roughly the same way, so unrelated songs score close to
    # 1 as they come. Taking away the pool's average leaves what sets each one apart.
    vectors = np.load(path)
    mean = np.nanmean(vectors, axis=0)
    return vectors - mean, lambda v: v - mean


def best_model(meta, data=DATA):
    """msclap when it is installed and its vectors are up to date, else fingerprint."""
    path = os.path.join(data, "pool_msclap.npy")
    ready = os.path.exists(path) and len(np.load(path, mmap_mode="r")) == len(meta)
    return "msclap" if ready and importlib.util.find_spec("msclap") else "fingerprint"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", nargs="?", help="an audio file (wav, mp3, flac)")
    ap.add_argument("--track", help="search Deezer for a released song and use its preview")
    ap.add_argument("--seeds", help="artists to build a pool around, separated by commas")
    ap.add_argument("--lane", help="a name for this group of seeds (default: made from the names)")
    ap.add_argument("--max-artists", type=int, default=60, help="how many artists --seeds adds (default 60)")
    ap.add_argument("--max-fans", type=int, default=200_000, help="largest Deezer audience (default 200000)")
    ap.add_argument("--min-year", type=int, default=2015, help="earliest first release (default 2015)")
    ap.add_argument("--everyone", action="store_true", help="ignore audience size and first release")
    ap.add_argument("--same-tempo", action="store_true", help="only tracks near the song's tempo")
    ap.add_argument("--count", type=int, default=15, help="how many artists to list (default 15)")
    ap.add_argument("--model", choices=["fingerprint", "msclap"], default="fingerprint",
                    help="msclap is slower to set up; see the README")
    ap.add_argument("--check", action="store_true", help="test the matching instead of searching")
    a = ap.parse_args(argv)

    if a.song and a.track:
        ap.error("give a file or --track, not both")
    if not (a.song or a.track or a.seeds or a.check):
        ap.error("give an audio file, or --track, --seeds or --check")
    if a.song and not os.path.isfile(a.song):
        ap.error(f"no such file: {a.song}")

    if a.seeds:
        names = [n.strip() for n in a.seeds.split(",") if n.strip()]
        build_lane(a.lane or slug(" ".join(names)), names, a.max_artists)

    meta, fingerprints = load_pool()
    if meta.empty:
        ap.error('there is no pool to search yet. Add --seeds "Artist One, Artist Two"')
    vectors, prepare = load_vectors(a.model, meta, fingerprints)

    if a.check:
        if meta.lane.nunique() < 2:
            ap.error("--check compares lanes, so the pool needs at least two")
        found, chance = check(meta, vectors)
        print(f"{found:.0%} of nearest matches come from the same lane. Random picks would give {chance:.0%}.")
    if not (a.song or a.track):
        return

    skip = ()
    if a.track:
        hits = [t for t in get("/search", q=a.track, limit=5).get("data", []) if t.get("preview")]
        if not hits:
            raise SystemExit(f"Deezer has no preview for: {a.track}")
        t = hits[0]
        name, skip = f"{t['artist']['name']} {t['title']}", (t["artist"]["id"],)
        print(f"Using {t['title']} by {t['artist']['name']}")
        if a.model == "msclap":
            raise SystemExit("--track works with the fingerprint model only. Give msclap a file.")
        vec, tempo = fingerprint_url(t["preview"])
    else:
        name = os.path.splitext(os.path.basename(a.song))[0]
        print("Listening to the song...", flush=True)
        vec, tempo = fingerprint(load_clip(a.song))
        if a.model == "msclap":
            from msclap_backend import embed_as_previews
            vec = embed_as_previews(a.song)

    if not a.everyone and a.min_year:
        print("Checking when the closest artists started (up to a minute)...", flush=True)
    found = find_matches(meta, vectors, prepare(vec), k=a.count,
                         max_fans=None if a.everyone else a.max_fans,
                         min_year=None if a.everyone else a.min_year,
                         tempo=tempo if a.same_tempo else None, skip_artists=skip)
    if found.empty:
        print("Nothing in the pool fits those limits. Try --everyone, or add artists with --seeds.")
        return
    out = os.path.join(DATA, f"similar_{slug(name)}.csv")
    found.drop(columns="row").to_csv(out, index=False)
    print(f"\nClosest to {name} ({tempo:.0f} BPM), from {len(meta)} tracks:\n")
    hidden = ["link", "lane", "row"] + (["first_release"] if a.everyone else [])
    print(found.drop(columns=hidden).to_string(index=False))
    if found.similarity.iloc[0] < WEAK:
        print("\nThese are weak matches. A pool with more artists near this sound would help: add --seeds.")
    print(f"\nSaved with links to {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
