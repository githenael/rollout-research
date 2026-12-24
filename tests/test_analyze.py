import os
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import analyze  # noqa: E402


def test_measures_a_file_with_a_known_key_and_level(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    t = np.arange(44100 * 6) / 44100
    chord = sum(np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.0)) / 6   # C major
    sf.write("chord.wav", np.stack([chord, chord], 1), 44100)
    row = analyze.analyze("chord.wav")
    assert row["key"] == "C maj" and row["dur_s"] == 6
    assert abs(row["peak_dbfs"] - 20 * np.log10(np.abs(chord).max())) < 0.2
    analyze.main([str(tmp_path)])
    assert (tmp_path / "features.csv").exists()


def test_an_empty_folder_is_explained(tmp_path, capsys):
    with pytest.raises(SystemExit):
        analyze.main([str(tmp_path)])
    assert "no wav, flac or mp3" in capsys.readouterr().err
