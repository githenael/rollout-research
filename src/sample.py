"""Step 5: turn match results into a candidate sample of EMERGING artists.

For each single's matches (data/matches_*.csv) plus any artists I add by hand
(data/manual_artists.csv: lane,artist), look up each artist's release history on
Deezer and keep artists whose catalog starts recently (default 2015+) and whose
audience is still small-to-mid. Output: data/candidates.csv, ranked per single.

Run:  python3 src/sample.py --min-year 2015 --max-fans 200000
"""
import argparse, glob, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from build_pool import get, find_artist, DATA

def release_years(artist_id):
    albums = get(f"/artist/{artist_id}/albums", limit=100).get("data", [])
    yrs = sorted(int(a["release_date"][:4]) for a in albums if a.get("release_date", "")[:4].isdigit())
    return (yrs[0], yrs[-1], len(albums)) if yrs else (None, None, len(albums))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-year", type=int, default=2015)
    ap.add_argument("--max-fans", type=int, default=200000)
    a = ap.parse_args()
    rows = []
    files = [f for f in sorted(glob.glob(os.path.join(DATA, "matches_v3_*.csv"))) if "bylane" not in f] or sorted(glob.glob(os.path.join(DATA, "matches_v2_*.csv")))   # prefer newest matches
    if not files:
        files = [f for f in sorted(glob.glob(os.path.join(DATA, "matches_*.csv"))) if "_v2_" not in f and "_v3_" not in f]
    for f in files:
        single = os.path.basename(f)[:-4].replace("matches_v3_", "").replace("matches_v2_", "").replace("matches_", "").replace("_", " ")
        m = pd.read_csv(f); m["single"] = single; m["match_rank"] = range(1, len(m) + 1)
        rows.append(m[["single", "match_rank", "artist", "artist_id", "fans", "lane", "title", "similarity", "tempo_ok"]])
    cand = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    man_p = os.path.join(DATA, "manual_artists.csv")
    if os.path.exists(man_p):   # artists I know broke out, from scene knowledge
        man = pd.read_csv(man_p)
        for _, r in man.iterrows():
            art = find_artist(r["artist"])
            if art:
                cand = pd.concat([cand, pd.DataFrame([dict(single=r.get("single", ""), match_rank=None, artist=art["name"],
                       artist_id=art["id"], fans=art.get("nb_fan", 0), lane=r["lane"], title="", similarity=None,
                       tempo_ok=None, source="manual")])], ignore_index=True)
    cand["source"] = cand.get("source", pd.Series(dtype=str)).fillna("match")
    info = {}
    for aid in cand.artist_id.unique():
        info[aid] = release_years(int(aid))
    cand["first_release"] = cand.artist_id.map(lambda i: info[i][0])
    cand["latest_release"] = cand.artist_id.map(lambda i: info[i][1])
    cand["n_releases"] = cand.artist_id.map(lambda i: info[i][2])
    cand["emerging"] = (cand.first_release >= a.min_year) & (cand.fans <= a.max_fans)
    cand.to_csv(os.path.join(DATA, "candidates_all.csv"), index=False)
    keep = cand[cand.emerging | (cand.source == "manual")]
    keep.to_csv(os.path.join(DATA, "candidates.csv"), index=False)
    print(f"{len(cand)} matched artists -> {len(keep)} emerging candidates")
    for s, g in keep.groupby("single"):
        print(f"\n== {s}"); print(g.head(15)[["artist", "fans", "first_release", "latest_release", "similarity", "source"]].to_string(index=False))

if __name__ == "__main__":
    main()
