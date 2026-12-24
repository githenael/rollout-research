"""Build a sound-alike pool per lane from Deezer (free API, no key).

For each lane: seed artists -> related artists (2 hops) -> top tracks with
30s previews -> download -> fingerprint -> delete the mp3 (keeps disk use small).
Output: data/pool.csv (metadata) + data/pool_vectors.npy (fingerprints).
Re-runnable: skips tracks already fingerprinted.

Run:  python3 src/build_pool.py            (all lanes)
      python3 src/build_pool.py --lane soul --max-artists 60   (quick test)
"""
import argparse, json, os, sys, time, tempfile
import numpy as np, pandas as pd, requests
sys.path.insert(0, os.path.dirname(__file__))
from features import load_clip, fingerprint

API = "https://api.deezer.com"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
_last = [0.0]
problem = [None]      # why the most recent request failed, or None if it worked

def get(path, **params):
    # Deezer allows ~50 requests / 5 s; stay well under it
    wait = 0.12 - (time.time() - _last[0])
    if wait > 0: time.sleep(wait)
    for attempt in range(4):
        try:
            r = requests.get(f"{API}{path}", params=params, timeout=15)
            _last[0] = time.time()
            j = r.json()
            problem[0] = None
            if isinstance(j, dict) and j.get("error"):
                problem[0] = f"Deezer said: {j['error'].get('message', j['error'])}"
                if j["error"].get("code") == 4:   # quota: back off
                    time.sleep(5); continue
                return {}
            return j
        except Exception as e:
            problem[0] = f"Couldn't reach Deezer ({type(e).__name__})"
            time.sleep(2 * (attempt + 1))
    return {}

def find_artist(name):
    hits = get("/search/artist", q=name, limit=5).get("data", [])
    exact = [h for h in hits if h["name"].lower() == name.lower()]
    return (exact or hits or [None])[0]

def expand(seed_names, max_artists, per_hop2=8):
    """Seeds + their related artists + a slice of related-of-related."""
    artists, order = {}, []
    def add(a, hop, via):
        if a and a["id"] not in artists:
            artists[a["id"]] = dict(artist_id=a["id"], artist=a["name"], fans=a.get("nb_fan", 0), hop=hop, via=via)
            order.append(a["id"])
    seeds = [find_artist(n) for n in seed_names]
    for s in seeds: add(s, 0, "seed")
    hop1 = []
    for s in seeds:
        if not s: continue
        for r in get(f"/artist/{s['id']}/related", limit=25).get("data", []):
            add(r, 1, s["name"]); hop1.append(r)
    # hop 2: favour smaller artists, which is where emerging acts live
    for r in hop1:
        if len(order) >= max_artists: break
        rel = get(f"/artist/{r['id']}/related", limit=25).get("data", [])
        rel.sort(key=lambda a: a.get("nb_fan", 0))
        for r2 in rel[:per_hop2]:
            add(r2, 2, r["name"])
    return [artists[i] for i in order[:max_artists]]

def flush(meta, pending):
    """Append the pending rows to the table in one concat, and clear them."""
    if not pending:
        return meta
    meta = pd.concat([meta, pd.DataFrame(pending)], ignore_index=True)
    pending.clear()
    return meta

def load_pool(data=DATA):
    """The pool's track table and its fingerprints, row for row."""
    meta_p, vec_p = os.path.join(data, "pool.csv"), os.path.join(data, "pool_vectors.npy")
    meta = pd.read_csv(meta_p) if os.path.exists(meta_p) else pd.DataFrame()
    vecs = list(np.load(vec_p)) if os.path.exists(vec_p) else []
    if len(meta) != len(vecs):
        raise SystemExit(f"{data}: pool.csv has {len(meta)} tracks but pool_vectors.npy has {len(vecs)}. "
                         "Restore a matching pair, or delete both and rebuild.")
    return meta, vecs

def save_pool(meta, vecs, data=DATA):
    os.makedirs(data, exist_ok=True)
    meta.to_csv(os.path.join(data, "pool.csv"), index=False)
    np.save(os.path.join(data, "pool_vectors.npy"), np.array(vecs))

def fingerprint_url(url):
    """Download a 30s preview, fingerprint it, delete it. Returns (vector, tempo)."""
    with tempfile.TemporaryDirectory() as tmp:
        mp3 = os.path.join(tmp, "preview.mp3")
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        with open(mp3, "wb") as f: f.write(r.content)
        return fingerprint(load_clip(mp3, middle=False))

def build_lane(lane, seed_names, max_artists=250, tracks_per_artist=2, data=DATA):
    """Add one lane's tracks to the pool. Tracks already in it are skipped."""
    meta, vecs = load_pool(data)
    done = set(zip(meta.get("lane", []), meta.get("track_id", [])))
    pending = []                      # rows fingerprinted since the last checkpoint
    print(f"\n== {lane}: expanding from {len(seed_names)} seeds", flush=True)
    artists = expand(seed_names, max_artists)
    if not artists:
        raise SystemExit(f"{problem[0]}. Try again in a few minutes." if problem[0]
                         else "Deezer found none of those artists. Check the spelling.")
    print(f"   {len(artists)} artists; fetching previews", flush=True)
    n_new = 0
    for i, art in enumerate(artists, 1):
        top = get(f"/artist/{art['artist_id']}/top", limit=tracks_per_artist * 2).get("data", [])
        top = [t for t in top if t.get("preview")][:tracks_per_artist]
        for t in top:
            if (lane, t["id"]) in done: continue
            try:
                vec, tempo = fingerprint_url(t["preview"])
            except Exception as e:
                print(f"   skip {t.get('title')}: {e}"); continue
            row = dict(lane=lane, track_id=t["id"], title=t["title"], artist=art["artist"],
                       artist_id=art["artist_id"], fans=art["fans"], hop=art["hop"], via=art["via"],
                       rank=t.get("rank", 0), tempo=round(tempo, 1), link=t.get("link", ""))
            # Collect rows in a list and build the DataFrame at checkpoints:
            # pd.concat per row copies the whole table every time (O(n^2) overall).
            pending.append(row); vecs.append(vec)
            done.add((lane, t["id"])); n_new += 1
        if i % 25 == 0:   # checkpoint so a crash loses little
            meta = flush(meta, pending)
            save_pool(meta, vecs, data)
            print(f"   {i}/{len(artists)} artists, {n_new} new tracks", flush=True)
    meta = flush(meta, pending)
    save_pool(meta, vecs, data)
    print(f"   done: {n_new} new tracks (pool total {len(meta)})", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane"); ap.add_argument("--max-artists", type=int, default=250)
    ap.add_argument("--tracks-per-artist", type=int, default=2)
    a = ap.parse_args()
    with open(os.path.join(os.path.dirname(__file__), "seeds.json")) as f: seeds = json.load(f)
    for lane in ([a.lane] if a.lane else list(seeds)):
        build_lane(lane, seeds[lane]["seed_artists"], a.max_artists, a.tracks_per_artist)

if __name__ == "__main__":
    main()
