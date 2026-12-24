"""Known-answer test for the music model: 4 obviously different songs should
(a) separate from each other and (b) get sensible genre tags.
Also compares Apple GPU (mps) vs CPU, since some models misbehave on mps.

Run:  python src/known_answer_test.py
"""
import os, sys, tempfile
import numpy as np, requests, torch
sys.path.insert(0, os.path.dirname(__file__))
from build_pool import get
import clap

TESTS = [("Curtis Mayfield", "Move On Up", "70s soul"),
         ("Migos", "Bad and Boujee", "Atlanta trap"),
         ("Headie One", "Know Better", "UK drill"),
         ("Arctic Monkeys", "Do I Wanna Know?", "indie rock")]
LABELS = ["70s soul", "Atlanta trap", "UK drill", "indie rock", "funk", "gospel", "pop", "house music"]

def fetch(artist, title):
    hits = get("/search", q=f'artist:"{artist}" track:"{title}"').get("data", [])
    hits = [h for h in hits if h.get("preview")] or [h for h in get("/search", q=f"{artist} {title}").get("data", []) if h.get("preview")]
    if not hits: return None
    p = os.path.join(tempfile.mkdtemp(), "t.mp3")
    open(p, "wb").write(requests.get(hits[0]["preview"], timeout=20).content)
    return p

def run(device):
    clap._dev = device; clap._model = clap._proc = None
    m, proc = clap._load()
    paths = [fetch(a, t) for a, t, _ in TESTS]
    # inspect what the model actually returns once
    import librosa
    y, _ = librosa.load(next(p for p in paths if p), sr=clap.SR, mono=True)
    inp = clap._proc_audio(proc, clap.split(y, 1))
    print(f"\n[{device}] processor keys:", {k: tuple(v.shape) for k, v in inp.items()})
    raw = m.get_audio_features(**{k: v.to(device) for k, v in inp.items()})
    po = getattr(raw, "pooler_output", None)
    print(f"[{device}] get_audio_features returns:", type(raw).__name__, "pooler_output", None if po is None else tuple(po.shape),
          "| has audio_projection:", hasattr(m, "audio_projection"))
    paths_ok = [(t, p) for t, p in zip(TESTS, paths) if p]
    print(f"[{device}] fetched {len(paths_ok)}/{len(TESTS)} previews:", [t[2] for t, _ in paths_ok])
    tests = [t for t, _ in paths_ok]; paths = [p for _, p in paths_ok]
    for mode in ("api", "explicit"):
        clap.MODE = mode
        report(device, mode, tests, paths)

def report(device, mode, TESTS, paths):
    E = np.stack([clap.embed_file(p, n_chunks=3) for p in paths])
    print(f"\n[{device} | {mode}]")
    print(f"[{device}] audio-audio cosine (should be clearly < 1 off the diagonal):")
    print("               " + "".join(f"{g[:11]:>12}" for _, _, g in TESTS))
    for (a, t, g), row in zip(TESTS, E @ E.T):
        print(f"  {g[:12]:13}" + "".join(f"{v:12.3f}" for v in row))
    T = clap.embed_text([f"a {l} song" for l in LABELS])
    print(f"[{device}] top genre tag per song (should match the label on the left):")
    for (a, t, g), e in zip(TESTS, E):
        s = T @ e; top = [LABELS[i] for i in np.argsort(-s)[:3]]
        print(f"  {g:13} -> {top}")

if __name__ == "__main__":
    run("cpu")
    if "--mps" in sys.argv and torch.backends.mps.is_available():
        run("mps")
