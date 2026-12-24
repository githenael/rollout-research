"""Checking drafts against their sources, with a scripted model. No network."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import researcher  # noqa: E402
import rollout  # noqa: E402
import verify  # noqa: E402

PAGE = "https://example.com/interview"
TEXT = ("Some Artist talks about Hit\nPublished June 6, 2025\nThe singer teased the hook on TikTok for weeks before it came out.\n"
        "“Hit” was released on 7 March 2025 & quickly found an audience.\n" + "More about the tour and the band. " * 8)
RELEASE = dict(date="2025-03-07", on="Single", album="Hit", label="", by="", credits=["Some Artist"], tracks=["Hit", "Other Song"], history=dict(items=[dict(title="Early", type="single", date="2024-11-01")]))


def entry(*steps, **tactics):
    return dict(rollout.tidy(dict(steps=[dict(text=t, date=d, source=s) for t, d, s in steps], tactics=tactics)), status="draft", song="Hit")


@pytest.fixture
def model(monkeypatch):
    """Answer each page with these claims, and count the calls."""
    calls = []
    def play(*claims):
        def call(messages, **k):
            calls.append(messages)
            return dict(stop_reason="tool_use", usage=dict(input_tokens=50, output_tokens=5), content=[dict(
                type="tool_use", id="t", name="report", input=dict(claims=[dict(id=i, verdict=v, quote=q, why=w) for i, (v, q, w) in enumerate(claims, 1)]))])
        monkeypatch.setattr(researcher, "call", call)
        return calls
    monkeypatch.setattr(verify, "read_page", lambda url: TEXT)
    monkeypatch.setattr(verify, "fetch_page", lambda url: ("", 0))
    monkeypatch.setattr(verify, "get", lambda path, **k: {})
    return play


def results(e):
    got, tokens = verify.check(lambda s: None, e, "Some Artist", "Hit", RELEASE)
    shown = verify.annotate(got)
    return got, [s["check"] and s["check"]["verdict"] for s in shown["steps"]], shown


def test_only_real_quotes_confirm_a_claim(model):
    model(("supported", "teased the hook on TikTok for weeks", ""),
          ("supported", "teased the hook on Instagram for months", ""),       # invented
          ("supported", "", ""),
          ("contradicted", "released on 7 March 2025", "The page says March."))
    _, verdicts, shown = results(entry(("Teased on TikTok", "", PAGE), ("Teased on Instagram", "", PAGE), ("Charted", "", PAGE), ("Out in May", "", PAGE)))
    assert verdicts == ["supported", "not_there", "not_there", "contradicted"]
    assert shown["steps"][1]["check"]["quote"] == "" and shown["steps"][3]["check"]["why"] == "The page says March."
    assert shown["tally"] == dict(supported=1, not_there=2, contradicted=1) and shown["unchecked"] == 0


def test_a_date_missing_from_the_page_is_flagged(model):
    model(("supported", "released on 7 March 2025", ""), ("supported", "teased the hook on TikTok", ""))
    _, verdicts, shown = results(entry(("Released", "2025-03-07", PAGE), ("Teased", "2025-01-15", PAGE)))
    assert verdicts == ["supported", "undated"] and "doesn't show the date" in shown["steps"][1]["check"]["why"]


def test_pages_that_cannot_be_read_are_left_for_a_person(model, monkeypatch):
    calls = model(("supported", "anything at all here", ""))
    for text in ("", "Please turn on JavaScript to continue. " * 20):
        monkeypatch.setattr(verify, "read_page", lambda url: text)
        assert results(entry(("Teased", "", PAGE)))[1] == ["unread"]
    assert calls == []          # nothing was spent on them


def test_editing_a_step_retires_its_check_and_rechecking_skips_the_rest(model):
    calls = model(("supported", "teased the hook on TikTok", ""))
    e, _, _ = results(entry(("Teased", "", PAGE)))
    edited = dict(e, steps=[*e["steps"], dict(text="New step", date="", source=PAGE)])
    assert [bool(s["check"]) for s in verify.annotate(edited)["steps"]] == [True, False]
    _, verdicts, _ = results(edited)
    assert verdicts == ["supported", "supported"] and len(calls) == 2 and "New step" in calls[1][0]["content"] and "1. Teased" not in calls[1][0]["content"]
    assert results(entry(("From memory", "", "")))[1] == ["no_source"]


def test_deezer_claims_and_tactics_are_checked_too(model, monkeypatch):
    monkeypatch.setattr(verify, "read_page", lambda url: pytest.fail("Deezer's own dates shouldn't need a page"))
    model(("supported", "Early, single, 2024-11-01", ""), ("supported", "credited on the song, complete list: Some Artist", ""))
    e = entry(("Released Early first", "2024-11-01", "https://www.deezer.com/track/9"),
              features_y_n=dict(answer="no", detail="Solo", source="https://www.deezer.com/track/9"), press_y_n=dict(answer="none_found"))
    _, verdicts, shown = results(e)
    assert verdicts == ["supported"] and shown["tactics"]["features_y_n"]["check"]["verdict"] == "supported"
    assert shown["tactics"]["press_y_n"]["check"] is None


@pytest.mark.parametrize("date, text, there", [
    ("2025-03-07", "out March 7th, 2025", True), ("2025-03-07", "Fri 7 Mar 2025", True), ("2025-03-07", "07/03/2025", True),
    ("2025-03-07", "2025-03-07T10:00:00Z", True), ("2025-03-07", "March 7. Copyright 2025", True), ("2025-03-07", "March 17, 2025", False),
    ("2025-03", "in March 2025", True), ("2025-03", "March 9, 2025", True), ("2025-03", "April 2025", False),
    ("2025", "©2025", True), ("2025", "in 2024", False), ("", "anything", True), ("2025-02-31", "31 Feb 2025", False)])
def test_dates_in_the_ways_people_write_them(date, text, there):
    assert verify.has_date(date, text) is there


def test_page_text_skips_code_and_keeps_the_summary():
    text = verify.page_text('<head><title>T</title><meta property="og:description" content="Summary &amp; more"><script>var x="secret"</script></head>'
                            '<body><p>One</p><p>Two <b>bold</b></p><time datetime="2025-03-07">Friday</time></body>')
    assert text.split("\n")[:4] == ["T", "Summary & more", "One", "Two bold"] and "secret" not in text and "2025-03-07" in text


def test_links_cannot_reach_your_own_network():
    for url in ("http://127.0.0.1/", "http://localhost/", "http://192.168.1.1/", "http://169.254.169.254/x", "http://[::1]/", "file:///etc/passwd", "http://1.1.1.1:8080/"):
        assert not verify.public(url), url


def test_a_long_page_keeps_the_lines_that_matter():
    long = "\n".join(["Title"] + ["Filler sentence about nothing much."] * 2000 + ["The remix with Guest arrived in February."] + ["More filler here."] * 2000)
    cut = verify.relevant(long, ["Remix with Guest"])
    assert "remix with Guest" in cut and len(cut) <= verify.MAX_TEXT + 50 and cut.startswith("Title")


def test_a_blocked_page_gets_a_second_try(model, monkeypatch):
    model(("supported", "teased the hook on TikTok", ""))
    tried = []
    monkeypatch.setattr(verify, "read_page", lambda url: "")
    monkeypatch.setattr(verify, "fetch_page", lambda url: tried.append(url) or (TEXT, 100))
    got, tokens = verify.check(lambda s: None, entry(("Teased the hook on TikTok", "", PAGE)), "Some Artist", "Hit", RELEASE)
    assert [v["verdict"] for v in got["verified"].values()] == ["supported"] and tried == [PAGE] and tokens == 155


@pytest.mark.parametrize("content, text", [
    (dict(type="web_fetch_result", content=dict(type="document", title="T", source=dict(type="text", data="Body"))), "T\nBody"),
    (dict(type="web_fetch_tool_result_error", error_code="url_not_accessible"), ""),
    (dict(type="web_fetch_result", content=dict(type="document", source=dict(type="base64", data="AAAA"))), "")])
def test_reading_the_page_readers_answers(monkeypatch, content, text):
    monkeypatch.setattr(verify, "public", lambda url: True)
    monkeypatch.setattr(researcher, "call", lambda *a, **k: dict(stop_reason="end_turn", usage=dict(input_tokens=9, output_tokens=1),
                        content=[dict(type="web_fetch_tool_result", content=content), dict(type="text", text="done")]))
    assert verify.fetch_page(PAGE) == (text, 10)


def test_a_page_counts_if_it_covers_the_claim_even_without_the_artist():
    game = "The football game launched worldwide on 27 September 2024 with a licensed soundtrack. " * 5
    assert verify.useful(game, [dict(text="The game launched worldwide with the soundtrack")])
    assert not verify.useful(game, [dict(text="Remix topped charts")])
    assert not verify.useful("Just a moment... checking the game soundtrack worldwide launched. " * 5, [dict(text="The game launched worldwide with the soundtrack")])


def test_older_checks_are_done_again(model):
    model(("supported", "teased the hook on TikTok", ""))
    e, _, _ = results(entry(("Teased the hook", "", PAGE)))
    old = dict(e, verified={k: {**v, "rules": 1, "verdict": "partly"} for k, v in e["verified"].items()})
    assert verify.annotate(old)["unchecked"] == 1 and results(old)[1] == ["supported"]


def test_deezer_text_lists_tracks_and_credits():
    text = verify.deezer_text(RELEASE, "Some Artist", "Hit")
    assert "complete list: Some Artist." in text and "complete list: Hit; Other Song." in text and "Early, single, 2024-11-01" in text


def test_a_link_that_opens_the_wrong_page_is_left_for_a_person(model, monkeypatch):
    calls = model(("not_there", "", "The page is about another song."), ("supported", "official music video for another tune", ""))
    monkeypatch.setattr(verify, "read_page", lambda url: "Shop the official music video for another tune by Somebody Else, plus more singles. " * 5)
    _, verdicts, shown = results(entry(("The official music video came out", "", PAGE), ("Another music video tune", "", PAGE)))
    assert verdicts == ["unread", "supported"] and "doesn't mention Some Artist" in shown["steps"][0]["check"]["why"]
    assert f"Page address: {PAGE}" in calls[0][0]["content"]


def test_a_deezer_link_is_read_as_the_release_it_points_to(monkeypatch):
    data = {"/album/5": dict(title="First Version", record_type="single", release_date="2024-03-12", label="Own Label",
                             contributors=[dict(name="Some Artist")], tracks=dict(data=[dict(title="Hit", duration=126)])),
            "/track/7": dict(title="Another Song", album=dict(id=5)), "/track/9": dict(title="Hit", album=dict(id=1))}
    monkeypatch.setattr(verify, "get", lambda path, **k: data.get(path, {}))
    read = lambda path: verify.deezer_page("https://www.deezer.com" + path, RELEASE, "Some Artist", "Hit")
    assert "released 2024-03-12, label Own Label" in read("/en/album/5") and "Hit (2:06)" in read("/album/5")
    assert "2024-03-12" in read("/track/7")
    same = verify.deezer_text(RELEASE, "Some Artist", "Hit")
    assert read("/us/track/9") == read("/us/artist/3") == same
    assert read("/album/404") == ""
