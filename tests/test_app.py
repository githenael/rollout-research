"""The browser app: explanations, rollout details, and the local server. No network."""
import csv
import datetime as dt
import http.client
import json
import os
import sys
import threading
import time

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import app  # noqa: E402
import build_pool  # noqa: E402
import explain  # noqa: E402
import rollout  # noqa: E402
from features import SR, fingerprint  # noqa: E402
from test_soundalike import tone  # noqa: E402

TODAY = dt.date(2026, 6, 1)


# ---- why two songs sound alike

def test_explanation_names_what_is_shared_and_what_is_not():
    rng = np.random.default_rng(0)
    pool = rng.normal(0, 1, (200, 52))
    pool[:, 48] = np.linspace(0, 1, 200)      # low end
    pool[:, 45] = np.linspace(100, 5000, 200)  # brightness
    tempos = np.linspace(70, 170, 200)
    song = pool[190].copy()                    # heavy and bright
    pool[7] = song; pool[7, 45] = 120; tempos[7] = 80.0
    got = explain.explain(song, 160.0, pool, tempos, 7)
    by = {s["name"]: s for s in got["scales"]}
    assert "a heavy low end" in got["summary"] and "darker" in got["summary"]
    assert by["Tempo"]["close"] > 95 and "Half or double" in by["Tempo"]["note"]
    assert by["Brightness"]["close"] < 10 and by["Brightness"]["yours"] > by["Brightness"]["theirs"]
    assert all(0 <= s[k] <= 100 for s in got["scales"] for k in ("yours", "theirs", "close"))


def test_tags_must_fit_both_songs():
    rng = np.random.default_rng(1)
    pool = rng.normal(0, 0.1, (100, 3)); tags = np.eye(3)
    pool[5] = [1, 1, -1]
    assert explain.shared_tags([1, -1, 1], pool, 5, tags, names=["trap", "jazz", "folk"]) == ["trap"]


# ---- rollout details

@pytest.fixture
def notes(tmp_path):
    path = tmp_path / "rollout_coding.csv"
    row = dict(artist="Bright One", breakout_y_n="y (2025)", breakout_release="snippet -> single -> remix", release_type="single",
               teaser_shortform_y_n="y", teaser_platform="tiktok", teaser_weeks_before="~8", press_y_n="n", sync_y_n="?",
               live_session_y_n="? (maybe)", features_y_n="y?", tiktok_top_sound="none found", cm_best_4mo_jump_x="4.2",
               sources="https://example.com/a ; javascript:alert(1) not a link")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, row); w.writeheader(); w.writerow(row)
    return str(path)


def test_research_reads_as_plain_words(notes):
    r = rollout.research("bright one", notes)
    assert r["outcome"]["answer"] is True and r["outcome"]["detail"] == "2025" and r["outcome"]["jump"] == 4.2
    assert [s["text"] for s in r["steps"]] == ["Snippet", "Single", "Remix"] and r["mine"]
    assert dict(label="Teased", value="About 8 weeks before release") in r["facts"]
    did = {d["label"]: d["detail"] for d in r["did"]}
    assert did == {"Teased it on short video": "TikTok", "Features": "Not sure"}
    assert r["didnt"] == ["Press"]              # unknowns are left out, not reported as "no"
    assert r["sources"] == ["https://example.com/a"]
    assert rollout.research("Someone Else", notes) is None
    assert rollout.research("Bright One", notes + ".missing") is None


def rel(title, date, kind="single"):
    return dict(title=title, release_date=date, record_type=kind)


def test_release_history_in_sentences():
    h = rollout.history([rel("Old", "2020-01-01"), rel("One", "2025-01-01"), rel("One", "2025-01-01"), rel("Two", "2025-03-05"),
                         rel("Hit", "2025-05-07"), rel("Hit (Remix)", "2025-06-18"), rel("Debut", "2025-10-01", "album"),
                         rel("No date", "0000-00-00")], "Hit (feat. X)", dt.date(2025, 5, 7), TODAY)
    assert [i["title"] for i in h["items"]] == ["One", "Two", "Hit", "Hit (Remix)", "Debut"]
    assert " ".join(h["said"]) == ("Two releases in the year before, about every 9 weeks. One more version of the song followed, "
                                   "the first 6 weeks later. An album, Debut, came 5 months after it.")
    quiet = rollout.history([rel("Hit", "2026-05-01")], "Hit", dt.date(2026, 5, 1), TODAY)
    assert quiet["said"] == ["Nothing else out in the year before.", "It's under a year old, so this may not be the full story."]


def link(url, **extra):
    return dict(url=dict(resource=url), **extra)


def test_links_are_the_artists_own_or_marked_as_searches(monkeypatch):
    picked = rollout.pick_links([link("https://www.instagram.com/one/"), link("https://instagram.com/old/", ended=True),
                                 link("https://notinstagram.com/x"), link("javascript:alert(1)"),
                                 link("https://one.example", type="official homepage"), link("https://one.bandcamp.com/")])
    assert [(l["site"], l["url"]) for l in picked] == [
        ("Instagram", "https://www.instagram.com/one/"), ("Bandcamp", "https://one.bandcamp.com/"), ("Website", "https://one.example")]

    def busy(*a, **k): raise LookupError("busy")
    monkeypatch.setattr(rollout, "_artist_links", {})
    monkeypatch.setattr(rollout, "_mb", busy)
    assert all(not l["exact"] for l in rollout.artist_links(1, "A & B"))
    # A miss while the service is busy isn't remembered.
    monkeypatch.setattr(rollout, "_mb", lambda path, **k: dict(relations=[dict(artist=dict(id="m"))]) if path == "url"
                        else dict(relations=[link("https://www.instagram.com/one/")]))
    assert rollout.artist_links(1, "A & B")[0] == dict(site="Instagram", url="https://www.instagram.com/one/", exact=True)


# ---- the server

@pytest.fixture
def server(tmp_path, monkeypatch, notes):
    rows, vecs = [], []
    for i, name in enumerate(["Low One", "Low Two", "Bright One", "Bright Two"]):
        vec, tempo = fingerprint(tone(i > 1, i + 1))
        rows.append(dict(lane="test_lane", track_id=i, title=f"Song {i}", artist=name, artist_id=i, fans=100, tempo=tempo, link="L")); vecs.append(vec)
    build_pool.save_pool(pd.DataFrame(rows), vecs, str(tmp_path))
    monkeypatch.setattr(app, "release_years", lambda artist: (2019, 2020, 3))
    s = app.serve(app.Finder(data=str(tmp_path)), 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    port = s.server_address[1]

    def ask(method, path, body=None, host=f"localhost:{port}", **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request(method, path, body, {"Host": host, **headers})
        r = c.getresponse(); raw = r.read(); c.close()
        return r.status, json.loads(raw) if r.getheader("Content-Type") == "application/json" else raw

    def finish(reply):
        status, job = reply
        assert status == 200, job
        for _ in range(300):
            state = ask("GET", "/api/job?id=" + job["job"])[1]
            if state["done"]: return state
            time.sleep(0.1)
        raise AssertionError("took too long")

    ask.finish = finish
    yield ask
    s.shutdown(); s.server_close()


ME = {"X-Soundalike": "1"}


def test_from_file_to_explanation(server, tmp_path):
    path = tmp_path / "x.wav"
    sf.write(path, tone(True, 9), SR)
    song = server.finish(server("POST", "/api/songs?name=My%20Song.wav", path.read_bytes(), **ME))["result"]["song"]
    assert song == "my_song"
    found = server.finish(server("GET", f"/api/matches?song={song}&max_fans=1000&min_year=2015"))["result"]
    assert [m["artist"] for m in found["matches"]] and {m["artist"] for m in found["matches"]} <= {"Bright One", "Bright Two"}
    assert {m["artist"]: m["studied"] for m in found["matches"]}["Bright One"] is True
    row = next(m["row"] for m in found["matches"] if m["artist"] == "Bright One")
    status, why = server("GET", f"/api/why?song={song}&row={row}")
    assert status == 200 and why["summary"] and why["research"]["steps"] and why["song_links"]
    assert server("GET", f"/api/heard?song={song}&row={row}")[1] == {"tags": []}
    assert server("GET", "/api/start")[1]["recent"][0]["name"] == "My Song"


def test_files_that_are_not_songs_are_explained(server):
    assert "WAV, MP3 or FLAC" in server("POST", "/api/songs?name=notes.pdf", b"x", **ME)[1]["error"]
    assert "read that file" in server.finish(server("POST", "/api/songs?name=x.wav", b"not audio", **ME))["error"]


def test_other_websites_cannot_use_the_server(server):
    assert server("GET", "/api/start", host="evil.example")[0] == 403      # a domain pointed at this computer
    assert server("POST", "/api/songs?find=x", b"")[0] == 403              # a form on another page


def test_paths_stay_inside_the_app(server):
    assert server("GET", "/../src/app.py")[0] == 404
    assert server("GET", "/api/why?song=../../secret&row=0")[0] == 404
    assert server("GET", "/api/why?song=x&row=99")[0] == 404
    status, page = server("GET", "/")
    assert status == 200 and b"Who sounds like your song?" in page


def test_an_empty_pool_still_opens(tmp_path):
    finder = app.Finder(data=str(tmp_path))
    assert finder.meta.empty


def post(server, path, **body):
    return server("POST", path, json.dumps(body), **ME)


@pytest.fixture
def song(server, tmp_path):
    path = tmp_path / "x.wav"
    sf.write(path, tone(True, 9), SR)
    return server.finish(server("POST", "/api/songs?name=Mine.wav", path.read_bytes(), **ME))["result"]["song"]


def test_marks_are_kept_for_each_song(server, song):
    assert post(server, "/api/mark", song=song, row=3, mark="yes", similarity=0.5)[1] == dict(yes=1, judged=1)
    assert post(server, "/api/mark", song=song, row=2, mark="no", similarity=0.4)[1] == dict(yes=1, judged=2)
    kept = server("GET", f"/api/kept?song={song}")[1]
    assert [(m["artist"], m["mark"]) for m in kept["matches"]] == [("Bright Two", "yes")]
    found = server.finish(server("GET", f"/api/matches?song={song}"))["result"]
    assert {m["artist"]: m["mark"] for m in found["matches"]} == {"Bright One": "no", "Bright Two": "yes"}
    assert post(server, "/api/mark", song=song, row=3, mark="", similarity=0.5)[1] == dict(yes=0, judged=1)
    assert post(server, "/api/mark", song=song, row=3, mark="great", similarity=0.5)[0] == 404


def test_research_from_button_to_saved(server, song, monkeypatch):
    why = lambda row=3: server("GET", f"/api/why?song={song}&row={row}")[1]
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert why()["can_search"] is False and "API key" in post(server, "/api/research", row=3)[1]["error"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(rollout, "release", lambda *a: dict(date="2025-01-01", on="Single", label="", history=None))
    draft = dict(rollout.tidy(dict(steps=[dict(text="Teased it", date="2025", source="https://example.com")])), used=dict(searches=2, tokens=9))
    monkeypatch.setattr(app.researcher, "research", lambda *a: draft)
    monkeypatch.setattr(app.verify, "read_page", lambda url: ""); monkeypatch.setattr(app.verify, "fetch_page", lambda url: ("", 0))
    server.finish(post(server, "/api/research", row=3))
    assert why()["entry"]["steps"][0]["check"]["verdict"] == "unread"        # checked as part of the run
    assert "done" in server.finish(post(server, "/api/research/check", row=3))
    assert why()["entry"]["status"] == "draft" and why()["research"] is None
    assert post(server, "/api/research/save", row=3, form=dict(steps=[], notes=""))[0] == 404
    assert post(server, "/api/research/save", row=3, form=draft)[0] == 200
    assert why()["research"]["steps"][0]["text"] == "Teased it" and why()["entry"]["used"]["searches"] == 2
    assert why()["entry"]["steps"][0]["check"]["verdict"] == "unread"        # saving keeps the check
    assert "already have" in post(server, "/api/research", row=2)[1]["error"]      # it's in the spreadsheet
    assert post(server, "/api/research/remove", row=3)[0] == 200 and why()["entry"] is None


def test_saving_needs_the_pages_header(server):
    assert server("POST", "/api/mark", json.dumps(dict(song="x", row=0, mark="yes", similarity=1)))[0] == 403
    assert server("POST", "/api/mark", "not json", **ME)[0] == 400
