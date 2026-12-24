"""Shared audio fingerprint: the same features for my WAVs and for 30s previews."""
import contextlib, os

import numpy as np, librosa

SR = 22050

@contextlib.contextmanager
def quiet_decoder():
    """Hide the mp3 decoder's warnings. It is a C library that writes straight to
    stderr, and Deezer's previews set off a harmless one for nearly every track."""
    saved = os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved); os.close(null)

def load_clip(path, seconds=30, middle=True):
    """Load mono audio at SR. For full tracks, take a 30s window from the middle
    so my songs are compared like-for-like with 30s store previews."""
    with quiet_decoder():
        dur = librosa.get_duration(path=path)
        offset = max(0.0, dur / 2 - seconds / 2) if (middle and dur > seconds + 5) else 0.0
        y, _ = librosa.load(path, sr=SR, mono=True, offset=offset, duration=seconds)
    return y

def fingerprint(y):
    """~60-dim vector: timbre (MFCC mean/std), brightness, contrast, low end,
    rhythm density, harmony (chroma), tempo. Returns (vector, tempo)."""
    S = np.abs(librosa.stft(y)) ** 2
    freqs = librosa.fft_frequencies(sr=SR)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13)
    contrast = librosa.feature.spectral_contrast(S=S, sr=SR)
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR)
    tempo, _ = librosa.beat.beat_track(y=y, sr=SR)
    tempo = float(np.atleast_1d(tempo)[0])
    onset = librosa.onset.onset_strength(y=y, sr=SR)
    vec = np.concatenate([
        mfcc.mean(1), mfcc.std(1),
        contrast.mean(1),
        np.sort(chroma.mean(1))[::-1],          # key-invariant harmony profile
        [librosa.feature.spectral_centroid(S=S, sr=SR).mean(),
         librosa.feature.spectral_rolloff(S=S, sr=SR).mean(),
         librosa.feature.zero_crossing_rate(y).mean(),
         S[freqs < 150].sum() / (S.sum() + 1e-12),   # low-end share
         onset.mean(), onset.std(),
         librosa.feature.rms(y=y).mean()],
    ])
    return vec.astype(np.float32), tempo

def tempo_match(a, b, tol=0.08):
    """True if tempos match within tol, allowing half/double-time."""
    for m in (0.5, 1.0, 2.0):
        if abs(a * m - b) / b <= tol:
            return True
    return False
