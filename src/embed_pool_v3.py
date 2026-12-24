"""Step 4 v3: re-fetch each pool track's 30s preview and embed it with Microsoft CLAP.
Writes data/pool_msclap.npy aligned row-for-row with data/pool.csv (NaN rows = failed).
Resumable: re-run and it continues where it stopped.

Run (in the ML venv):  python src/embed_pool_v3.py
"""
import os, sys, tempfile, time
import numpy as np, pandas as pd, requests
sys.path.insert(0, os.path.dirname(__file__))
from build_pool import get, DATA
from msclap_backend import embed_file

def main():
    meta = pd.read_csv(os.path.join(DATA, "pool.csv"))
    out_p = os.path.join(DATA, "pool_msclap.npy")
    E = np.load(out_p) if os.path.exists(out_p) else np.full((len(meta), 512), np.nan, np.float32)
    if len(E) < len(meta):
        E = np.vstack([E, np.full((len(meta) - len(E), E.shape[1]), np.nan, np.float32)])
    tmp = tempfile.mkdtemp(); t0 = time.time()
    todo = [i for i in range(len(meta)) if np.isnan(E[i, 0])]
    print(f"{len(todo)} of {len(meta)} tracks to embed", flush=True)
    for n, i in enumerate(todo, 1):
        tr = get(f"/track/{int(meta.track_id[i])}")
        url = tr.get("preview")
        if url:
            mp3 = os.path.join(tmp, "p.mp3")
            try:
                with open(mp3, "wb") as f: f.write(requests.get(url, timeout=20).content)
                e = embed_file(mp3, n_chunks=4)
                if E.shape[1] != len(e):   # first real embedding sets the width
                    E = np.full((len(meta), len(e)), np.nan, np.float32)
                E[i] = e
            except Exception as ex:
                print(f"  skip {meta.title[i]}: {ex}")
        if n % 50 == 0 or n == len(todo):
            np.save(out_p, E)
            rate = n / (time.time() - t0)
            print(f"  {n}/{len(todo)}  (~{(len(todo)-n)/rate/60:.0f} min left)", flush=True)
    np.save(out_p, E)

if __name__ == "__main__":
    main()
