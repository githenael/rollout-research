"""Known-answer test #2 with a different model: Microsoft CLAP (msclap, 2023 weights).
If THIS separates Migos from Arctic Monkeys, LAION CLAP was the problem; switch backends.

Run:  uv pip install msclap && python src/msclap_test.py
"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from known_answer_test import TESTS, LABELS, fetch
from msclap import CLAP

def main():
    paths = [(g, fetch(a, t)) for a, t, g in TESTS]
    paths = [(g, p) for g, p in paths if p]
    model = CLAP(version="2023", use_cuda=False)
    # msclap loads audio with torchaudio, which now needs an extra package (torchcodec).
    # Swap in librosa, which we already have.
    import librosa, torch, types
    def read_audio(self, audio_path, resample=True):
        sr = self.args.sampling_rate
        y, _ = librosa.load(audio_path, sr=sr, mono=True)
        return torch.tensor(y, dtype=torch.float32).reshape(1, -1), sr
    model.read_audio = types.MethodType(read_audio, model)
    A = model.get_audio_embeddings([p for _, p in paths]).detach().numpy()
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    T = model.get_text_embeddings([f"a {l} song" for l in LABELS]).detach().numpy()
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    names = [g for g, _ in paths]
    print("audio-audio cosine:")
    print("               " + "".join(f"{g[:11]:>12}" for g in names))
    for g, row in zip(names, A @ A.T):
        print(f"  {g[:12]:13}" + "".join(f"{v:12.3f}" for v in row))
    print("top genre tags:")
    for g, e in zip(names, A):
        print(f"  {g:13} -> {[LABELS[i] for i in np.argsort(-(T @ e))[:3]]}")

if __name__ == "__main__":
    main()

# also verify the deterministic chunked embedding used by the v3 pipeline
if __name__ == "__main__" and "--backend" in sys.argv:
    from msclap_backend import embed_file
    paths = [(g, fetch(a, t)) for a, t, g in TESTS]
    E = np.stack([embed_file(p) for _, p in paths if p])
    print("\nv3 backend (chunked, averaged) cosine:")
    print(np.round(E @ E.T, 3))
