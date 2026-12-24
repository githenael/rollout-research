"""v3 music model: Microsoft CLAP (2023). Passed the known-answer test that LAION CLAP failed.

Audio is cut into the model's native window (args.duration seconds) and the
chunk embeddings are averaged, so results are deterministic (msclap's own loader
picks a random crop).
"""
import os, tempfile

import numpy as np, torch, librosa, soundfile as sf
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

def embed_as_previews(path, positions=(0.3, 0.5, 0.7), seconds=30):
    """Embed a full song the way the pool was: as 30s MP3 clips, averaged.

    A lossless file and an MP3 clip of the same song embed quite differently, so
    comparing a WAV straight to the pool would measure the format, not the music."""
    y, sr = librosa.load(path, sr=44100, mono=False)
    n, clips = y.shape[-1], []
    with tempfile.TemporaryDirectory() as tmp:
        for pos in positions:
            a = int(max(0, min(n - seconds * sr, pos * n - seconds * sr / 2)))
            mp3 = os.path.join(tmp, "clip.mp3")
            sf.write(mp3, y[..., a:a + seconds * sr].T, sr, format="MP3", compression_level=0.5)
            clips.append(embed_file(mp3, n_chunks=4))
    v = np.mean(clips, 0)
    return v / np.linalg.norm(v)

@torch.no_grad()
def embed_text(labels):
    t = model().get_text_embeddings(labels)
    t = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    return t / np.linalg.norm(t, axis=1, keepdims=True)
