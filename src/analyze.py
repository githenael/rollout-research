"""Measure songs: tempo, key, loudness, brightness, low end and dynamics.

Run:  python src/analyze.py song.wav            (one file)
      python src/analyze.py path/to/songs/      (every wav, flac and mp3 in a folder)

Prints a table and saves it to features.csv in the current folder.
"""
import argparse, glob, os

import librosa, numpy as np, pandas as pd, pyloudnorm as pyln, soundfile as sf

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles: how strongly each note belongs to a key.
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
SR = 22050


def key(chroma):
    """Best-fitting key and how well it fits (correlation, up to 1)."""
    c = chroma.mean(1)
    fit, name = max((float(np.corrcoef(c, np.roll(profile, i))[0, 1]), f"{KEYS[i]} {mode}")
                    for i in range(12) for mode, profile in (("maj", MAJOR), ("min", MINOR)))
    return name, round(fit, 2)


def analyze(path):
    data, sr = sf.read(path)
    mono = data.mean(1) if data.ndim > 1 else data
    lufs = pyln.Meter(sr).integrated_loudness(data)
    peak = 20 * np.log10(np.max(np.abs(data)) + 1e-9)
    y = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=SR)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=SR)[0])[0])
    name, conf = key(librosa.feature.chroma_cqt(y=y, sr=SR))
    S = np.abs(librosa.stft(y)) ** 2
    low = S[librosa.fft_frequencies(sr=SR) < 150].sum() / (S.sum() + 1e-12)
    rms = librosa.feature.rms(y=y)[0]
    dynamics = 20 * np.log10((np.percentile(rms, 95) + 1e-9) / (np.percentile(rms, 10) + 1e-9))
    return dict(track=os.path.basename(path), dur_s=round(len(mono) / sr), bpm=round(tempo, 1),
                key=name, key_conf=conf, lufs=round(lufs, 1), peak_dbfs=round(float(peak), 1),
                centroid_hz=round(float(librosa.feature.spectral_centroid(y=y, sr=SR).mean())),
                low_end_pct=round(100 * float(low), 1), dyn_range_db=round(float(dynamics), 1),
                onset=round(float(librosa.onset.onset_strength(y=y, sr=SR).mean()), 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="an audio file, or a folder of them")
    a = ap.parse_args(argv)
    files = [a.path] if os.path.isfile(a.path) else sorted(
        f for ext in ("wav", "flac", "mp3") for f in glob.glob(os.path.join(glob.escape(a.path), f"*.{ext}")))
    if not files:
        ap.error(f"no wav, flac or mp3 files at {a.path}")
    df = pd.DataFrame([analyze(f) for f in files])
    print(df.to_string(index=False))
    df.to_csv("features.csv", index=False)


if __name__ == "__main__":
    main()
