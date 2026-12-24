"""v3 music model: Microsoft CLAP (2023). Passed the known-answer test that LAION CLAP failed.

Audio is cut into the model's native window (args.duration seconds) and the
chunk embeddings are averaged, so results are deterministic (msclap's own loader
picks a random crop).
"""
import numpy as np, torch, librosa
from msclap import CLAP

_m = None

def model():
    global _m
    if _m is None:
        print("loading Microsoft CLAP 2023...", flush=True)
        _m = CLAP(version="2023", use_cuda=False)
    return _m

def _chunks(y, sr, dur, n_max=None, spread=False):
    L = int(dur * sr)
    starts = list(range(0, max(1, len(y) - L + 1), L)) or [0]
    if spread and n_max and len(starts) > n_max:
        idx = np.linspace(1, len(starts) - 2, n_max).round().astype(int)
        starts = [starts[i] for i in idx]
    elif n_max:
        starts = starts[:n_max]
    out = []
    for s in starts:
        c = y[s:s + L]
        if len(c) < L: c = np.pad(c, (0, L - len(c)), mode="wrap" if len(c) > 0 else "constant")
        out.append(c)
    return torch.tensor(np.stack(out), dtype=torch.float32).unsqueeze(1)   # (N, 1, samples), what msclap expects

@torch.no_grad()
def embed_file(path, n_chunks=4, spread=False):
    m = model(); sr, dur = m.args.sampling_rate, m.args.duration
    y, _ = librosa.load(path, sr=sr, mono=True)
    e = m._get_audio_embeddings(_chunks(y, sr, dur, n_chunks, spread))
    e = e.detach().cpu().numpy() if torch.is_tensor(e) else np.asarray(e)
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    v = e.mean(0)
    return v / (np.linalg.norm(v) + 1e-9)

@torch.no_grad()
def embed_text(labels):
    t = model().get_text_embeddings(labels)
    t = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    return t / np.linalg.norm(t, axis=1, keepdims=True)
