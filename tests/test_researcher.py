"""The rollout research loop, with a scripted model. No network and no API key."""
import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import researcher  # noqa: E402
import rollout  # noqa: E402

PAGE = "https://example.com/interview"
RELEASE = dict(date="2025-03-07", on="Single", label="Small Label", history=dict(items=[dict(title="Hit", type="single", date="2025-03-07")]))


def form(**changes):
    tactics = {c: dict(answer="unknown", detail="", source="") for _, c in researcher.CHECKS}
    tactics["press_y_n"] = dict(answer="yes", detail="Example", source=PAGE)
    tactics["sync_y_n"] = dict(answer="none_found", detail="ignored", source="")
    return dict(dict(steps=[dict(text="Teased the hook", date="2025-01", source=PAGE), dict(text="Released it", date="2025-03-07", source="deezer")],
                     format="single", label_status="indie label", label_name="Small Label", tactics=tactics, notes="Thin evidence."), **changes)


def reply(*content, stop="tool_use"):
    return dict(content=list(content), stop_reason=stop, usage=dict(input_tokens=100, output_tokens=10))


def found(*urls): return dict(type="web_search_tool_result", content=[dict(url=u) for u in urls])
def submit(f, name="submit"): return dict(type="tool_use", id="t1", name=name, input=f)


@pytest.fixture
def script(monkeypatch):
    """Play these replies in order and record what the model was sent."""
    def play(*replies):
        sent, left = [], list(replies)
        monkeypatch.setattr(researcher, "call", lambda messages: sent.append(copy.deepcopy(messages)) or left.pop(0))
        return sent
    return play


def run(): return researcher.research(lambda text: None, "Some Artist", "Hit", RELEASE, "https://www.deezer.com/track/9")


def test_a_draft_keeps_only_sourced_claims(script):
    sent = script(reply(found(PAGE), stop="pause_turn"), reply(submit(form())))
    got = run()
    assert [s["source"] for s in got["steps"]] == [PAGE, "https://www.deezer.com/track/9"]
    assert got["tactics"]["press_y_n"]["source"] == PAGE
    assert got["tactics"]["sync_y_n"] == dict(answer="none_found", detail="", source="")
    assert got["breakout"] == "" and got["used"]["searches"] == 1 and got["used"]["tokens"] == 220
    assert "2025-03-07" in sent[0][0]["content"]


def test_made_up_sources_go_back_to_be_fixed(script):
    bad = form(steps=[dict(text="Went viral", date="last spring", source="https://made.up/page")])
    sent = script(reply(found(PAGE), submit(bad)), reply(submit(form())))
    assert len(run()["steps"]) == 2
    problem = sent[1][-1]["content"][0]
    assert problem["is_error"] and "step 1: source is not a page" in problem["content"] and "date must be" in problem["content"]


def test_missing_fields_and_wrong_tools_are_reported_back(script):
    incomplete = form(); del incomplete["tactics"]
    sent = script(reply(found(PAGE), submit(incomplete)), reply(submit({}, "browse")), reply(submit(form())))
    run()
    assert "missing 'tactics'" in sent[1][-1]["content"][0]["content"]
    assert "no tool called browse" in sent[2][-1]["content"][0]["content"]


def test_the_loop_ends(script):
    script(*[reply(dict(type="text", text="hm"), stop="end_turn")] * researcher.MAX_STEPS)
    with pytest.raises(LookupError, match="ran out of steps"): run()


@pytest.mark.parametrize("status, body, says", [
    (401, {}, "didn't accept your API key"), (400, {"error": {"message": "Your credit balance is too low"}}, "credit balance is too low")])
def test_api_problems_are_explained_without_the_key(monkeypatch, status, body, says):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    answer = type("R", (), dict(ok=False, status_code=status, json=lambda self: body))()
    monkeypatch.setattr(researcher.requests, "post", lambda *a, **k: answer)
    with pytest.raises(LookupError, match=says) as e: researcher.call([])
    assert "sk-secret" not in str(e.value)


def test_saved_research_reads_like_the_spreadsheet(tmp_path):
    path, book = str(tmp_path / "rollout_coding.csv"), rollout.Notebook(str(tmp_path))
    entry = dict(rollout.tidy(form(breakout="y")), song="Hit")
    book.put("Some Artist", dict(entry, status="draft"))
    assert rollout.research("Some Artist", path) is None        # a draft doesn't count until it's approved
    book.put("Some Artist", dict(entry, status="saved"))
    r = rollout.research("some artist", path)
    assert [s["text"] for s in r["steps"]] == ["Teased the hook", "Released it"] and r["steps"][0]["source"] == PAGE
    assert r["outcome"]["answer"] is True and not r["mine"]
    assert r["nosign"] == ["TV, film or game placement"] and r["didnt"] == []
    assert r["did"] == [dict(label="Press", detail="Example")]
    (tmp_path / "rollout_coding.csv").write_text("artist,notes\nSome Artist,mine\n")
    assert rollout.research("Some Artist", path)["notes"] == "mine"      # your own sheet wins
    book.put("Some Artist", None)
    assert book.read() == {}


def test_a_form_from_the_page_is_cleaned():
    got = rollout.tidy(dict(steps=[dict(text="  ok ", date="2025", source="javascript:alert(1)"), dict(text=" ")],
                            tactics=dict(press_y_n=dict(answer="maybe")), breakout="x", extra=1))
    assert got["steps"] == [dict(text="ok", date="2025", source="")]
    assert got["tactics"]["press_y_n"]["answer"] == "unknown" and got["breakout"] == "" and "extra" not in got
