"""The sound-alike command, end to end, with Deezer faked and synthetic audio."""
import os
import sys

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import build_pool  # noqa: E402
import soundalike  # noqa: E402
from features import SR  # noqa: E402

YEARS = {1: 2019, 2: 1998, 3: 2021, 4: 2020}


def tone(bright, seed, seconds=6):
    """A dull hum with a slow beat, or bright noise with a fast one."""
    rng = np.random.default_rng(seed)
    t = np.arange(SR * seconds) / SR
    if bright:
        return (0.3 * rng.standard_normal(len(t)) * (np.sin(2 * np.pi * 4 * t) > 0)).astype(np.float32)
    note = 80 + 5 * seed
    return (0.5 * np.sin(2 * np.pi * note * t) * (np.sin(2 * np.pi * 1.5 * t) > 0)
            + 0.005 * rng.standard_normal(len(t))).astype(np.float32)


@pytest.fixture
def deezer(monkeypatch, tmp_path):
    """Four artists: 1 and 2 are dull, 3 and 4 are bright. 2 is an older act."""
    names = {1: "Low One", 2: "Low Two", 3: "Bright One", 4: "Bright Two"}
    related = {1: [2], 3: [4]}
    artist = lambda i: {"id": i, "name": names[i], "nb_fan": 1000 * i}

    def get(path, **params):
        parts = path.strip("/").split("/")
        if path == "/search/artist":
            return {"data": [artist(i) for i in names if names[i].lower() == params["q"].lower()]}
        if path == "/search":
            return {"data": [{"title": "Song", "artist": artist(1), "preview": "1-0"}]}
        i = int(parts[1])
        if parts[2] == "related":
            return {"data": [artist(r) for r in related.get(i, [])]}
        if parts[2] == "albums":
            return {"data": [{"release_date": f"{YEARS[i]}-01-01"}]}
        return {"data": [{"id": i * 10 + n, "title": f"Song {i}.{n}", "preview": f"{i}-{n}", "link": f"L{i}{n}"}
                         for n in range(2)]}

    def fetch(url):
        i, n = map(int, url.split("-"))
        return build_pool.fingerprint(tone(i > 2, i * 10 + n))

    data = str(tmp_path / "data")
    import sample
    for module in (build_pool, sample):
        monkeypatch.setattr(module, "get", get)
    monkeypatch.setattr(soundalike, "get", get)
    monkeypatch.setattr(build_pool, "fingerprint_url", fetch)
    monkeypatch.setattr(soundalike, "fingerprint_url", fetch)
    monkeypatch.setattr(soundalike, "DATA", data)
    monkeypatch.setattr(soundalike, "load_pool", lambda: build_pool.load_pool(data))
    monkeypatch.setattr(soundalike, "build_lane", lambda *a: build_pool.build_lane(*a, data=data))
    return data


def test_a_song_finds_artists_who_sound_like_it(deezer, tmp_path, capsys):
    song = tmp_path / "my song.wav"
    sf.write(song, tone(False, 3), SR)
    soundalike.main([str(song), "--seeds", "Low One", "--lane", "low"])
    soundalike.main([str(song), "--seeds", "Bright One", "--lane", "bright", "--everyone"])
    found = pd.read_csv(os.path.join(deezer, "similar_my_song.csv"))
    assert list(found.artist[:2]) == ["Low One", "Low Two"] or list(found.artist[:2]) == ["Low Two", "Low One"]
    assert found.artist.is_unique and not {"Bright One", "Bright Two"} & set(found.artist)
    assert found.link.notna().all()

    # By default, acts who started before 2015 are left out.
    soundalike.main([str(song)])
    found = pd.read_csv(os.path.join(deezer, "similar_my_song.csv"))
    assert "Low Two" not in set(found.artist) and found.first_release.min() >= 2015
    assert "Low One" in capsys.readouterr().out


def test_rebuilding_a_lane_adds_nothing_twice(deezer):
    for _ in range(2):
        soundalike.main(["--seeds", "Low One", "--lane", "low"])
    meta, vectors = build_pool.load_pool(deezer)
    assert len(meta) == len(vectors) == 4 and meta.track_id.is_unique


def test_a_released_track_does_not_match_its_own_artist(deezer):
    soundalike.main(["--seeds", "Low One, Bright One", "--lane", "all"])
    soundalike.main(["--track", "low one song", "--everyone"])
    found = pd.read_csv(os.path.join(deezer, "similar_low_one_song.csv"))
    assert found.artist[0] == "Low Two" and "Low One" not in set(found.artist)


def test_check_reports_better_than_chance(deezer, capsys):
    soundalike.main(["--seeds", "Low One", "--lane", "low"])
    soundalike.main(["--seeds", "Bright One", "--lane", "bright"])
    meta, vectors = build_pool.load_pool(deezer)
    found, chance = soundalike.check(meta, soundalike.Scaler(vectors)(vectors), k=2)
    assert found == 1 and chance < 0.5
    soundalike.main(["--check"])
    assert "Random picks would give" in capsys.readouterr().out


def test_scaling_stops_one_loud_feature_deciding():
    pool = np.array([[5000, 0.1], [5010, 0.9], [1000, 0.9], [990, 0.1]], np.float32)
    scaled = soundalike.Scaler(pool)(pool)
    assert np.allclose(scaled.std(0), 1, atol=1e-3)


def test_tempo_filter_allows_half_time():
    meta = pd.DataFrame(dict(artist=list("abc"), title=list("xyz"), artist_id=[1, 2, 3], fans=[1, 1, 1],
                             tempo=[60.0, 120.0, 95.0], lane="l", link="u"))
    got = soundalike.find_matches(meta, np.eye(3, dtype=np.float32), np.ones(3), tempo=120.0)
    assert set(got.artist) == {"a", "b"}


@pytest.mark.parametrize("args", [[], ["missing.wav"], ["--check"], ["--track", "low one"]])
def test_unusable_requests_explain_themselves(deezer, args, capsys):
    with pytest.raises(SystemExit):
        soundalike.main(args)
    assert "error:" in capsys.readouterr().err


def test_mismatched_pool_files_are_refused(tmp_path):
    build_pool.save_pool(pd.DataFrame({"track_id": [1, 2]}), [np.ones(3)], str(tmp_path))
    with pytest.raises(SystemExit, match="2 tracks"):
        build_pool.load_pool(str(tmp_path))


def test_tracks_that_do_not_match_are_left_out():
    meta = pd.DataFrame(dict(artist=list("abc"), title=list("xyz"), artist_id=[1, 2, 3], fans=[1, 1, 1],
                             tempo=100.0, lane="l", link="u"))
    pool = np.array([[1, 0], [-1, 0.1], [0.5, 1]], np.float32)
    assert list(soundalike.find_matches(meta, pool, np.array([1, 0])).artist) == ["a", "c"]


def test_an_outage_is_not_blamed_on_spelling(monkeypatch, tmp_path):
    def down(*a, **k):
        raise build_pool.requests.ConnectionError
    monkeypatch.setattr(build_pool.requests, "get", down)
    monkeypatch.setattr(build_pool.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit, match="Couldn't reach Deezer"):
        build_pool.build_lane("x", ["Al Green"], data=str(tmp_path))
    monkeypatch.setattr(build_pool, "get", lambda *a, **k: {})
    build_pool.problem[0] = None
    with pytest.raises(SystemExit, match="spelling"):
        build_pool.build_lane("x", ["Al Gren"], data=str(tmp_path))


def test_msclap_vectors_are_compared_without_their_shared_direction(tmp_path):
    rng = np.random.default_rng(0)
    raw = rng.standard_normal((50, 16)).astype(np.float32) * 0.1 + 5     # everything looks alike
    raw[7] = np.nan
    np.save(tmp_path / "pool_msclap.npy", raw)
    vectors, prepare = soundalike.load_vectors("msclap", pd.DataFrame({"t": range(50)}), None, str(tmp_path))
    a, b = vectors[0], vectors[1]
    assert abs(a @ b / np.linalg.norm(a) / np.linalg.norm(b)) < 0.9
    assert np.allclose(prepare(raw[3]), vectors[3]) and np.isnan(vectors[7]).all()
