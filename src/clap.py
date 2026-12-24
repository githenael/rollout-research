"""Pretrained music model (LAION CLAP, music checkpoint) for v2 fingerprints.

CLAP was trained on audio paired with text, so its embeddings capture genre,
instrumentation and style rather than just how loud/bright a mix is. It can also
score audio against text ("70s soul ballad"), which we use as a sanity check.
"""
import numpy as np, torch, librosa
from transformers import ClapModel, ClapProcessor

MODEL_ID = "laion/larger_clap_music"
SR = 48000
CHUNK = 10  # seconds; CLAP's native window
_dev = "mps" if torch.backends.mps.is_available() else "cpu"
_model = _proc = None

def _load():
    global _model, _proc
    if _model is None:
        print(f"loading {MODEL_ID} on {_dev} (first run downloads ~800MB)...", flush=True)
        _model = ClapModel.from_pretrained(MODEL_ID).to(_dev).eval()
        _proc = ClapProcessor.from_pretrained(MODEL_ID)
    return _model, _proc

def _as_tensor(out):
    return out if torch.is_tensor(out) else getattr(out, "pooler_output", out[0])

def _proc_audio(proc, chunks):
    # older transformers call the argument `audios`, newer ones `audio`
    import inspect
    kw = "audios" if "audios" in inspect.signature(proc.__call__).parameters else "audio"
    return proc(**{kw: chunks}, sampling_rate=SR, return_tensors="pt")

MODE = "explicit"   # "explicit": audio_model -> audio_projection (classic CLAP path); "api": get_audio_features

@torch.no_grad()
def embed_chunks(chunks):
    model, proc = _load()
    inp = {k: v.to(_dev) for k, v in _proc_audio(proc, chunks).items()}
    if MODE == "explicit" and hasattr(model, "audio_projection"):
        pooled = model.audio_model(**inp).pooler_output
        e = model.audio_projection(pooled)
    else:
        e = _as_tensor(model.get_audio_features(**inp))
    e = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
    return e

def split(y, n_max=None, spread=False):
    """10s chunks. spread=True picks n_max chunks spaced across the whole song."""
    L = CHUNK * SR
    starts = list(range(0, max(1, len(y) - L + 1), L)) or [0]
    if spread and n_max and len(starts) > n_max:
        idx = np.linspace(1, len(starts) - 2, n_max).round().astype(int)  # skip intro/outro chunk
        starts = [starts[i] for i in idx]
    elif n_max:
        starts = starts[:n_max]
    out = []
    for s in starts:
        c = y[s:s + L]
        if len(c) < L: c = np.pad(c, (0, L - len(c)))
        out.append(c.astype(np.float32))
    return out

def embed_file(path, n_chunks=3, spread=False):
    y, _ = librosa.load(path, sr=SR, mono=True)
    e = embed_chunks(split(y, n_chunks, spread)).mean(0)
    return e / (np.linalg.norm(e) + 1e-9)

@torch.no_grad()
def embed_text(labels):
    model, proc = _load()
    inp = {k: v.to(_dev) for k, v in proc(text=labels, return_tensors="pt", padding=True).items()}
    if MODE == "explicit" and hasattr(model, "text_projection"):
        e = model.text_projection(model.text_model(**inp).pooler_output)
    else:
        e = _as_tensor(model.get_text_features(**inp))
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
