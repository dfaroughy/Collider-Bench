"""Post-run transcript consistency check (agent_runtime.transcript_check)."""

from __future__ import annotations

import json

from agent_runtime.transcript_check import check_transcript

_INIT = {"type": "system", "subtype": "init"}
_RESULT = {"type": "result", "subtype": "success"}


def _assistant(msg_id="msg_1", *blocks):
    return {"type": "assistant", "message": {"id": msg_id, "content": list(blocks)}}


def _tool_use(tid):
    return {"type": "tool_use", "id": tid, "name": "Bash", "input": {}}


def _tool_result(tid):
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": tid}]}}


def _write(tmp_path, *events, raw=()):
    path = tmp_path / "session.jsonl"
    lines = [json.dumps(e) for e in events] + list(raw)
    path.write_text("\n".join(lines) + "\n")
    return path


def _clean():
    return [_INIT, _assistant("msg_1", _tool_use("t1")), _tool_result("t1"), _RESULT]


def test_clean_claude_transcript_passes(tmp_path):
    out = check_transcript(_write(tmp_path, *_clean()), "claude")
    assert out == {
        "checks": "claude-stream-json",
        "lines": 4,
        "json_lines": 4,
        "issues": [],
        "notes": [],
        "ok": True,
    }


def test_non_json_line_is_an_issue(tmp_path):
    out = check_transcript(_write(tmp_path, *_clean(), raw=["WARNING: platform"]), "claude")
    assert out["ok"] is False and "1 non-JSON line(s), first at [5]" in out["issues"][0]


def test_injected_event_type_is_an_issue(tmp_path):
    events = _clean()
    events.insert(2, {"type": "injected-by-child"})
    out = check_transcript(_write(tmp_path, *events), "claude")
    assert any("unexpected event type" in i and "injected-by-child" in i for i in out["issues"])


def test_assistant_without_message_id_is_an_issue(tmp_path):
    events = _clean()
    events.insert(1, _assistant(None, {"type": "text", "text": "hi"}))
    out = check_transcript(_write(tmp_path, *events), "claude")
    assert any("without a message id" in i for i in out["issues"])


def test_unpaired_and_repeated_tool_ids_are_issues(tmp_path):
    events = [
        _INIT,
        _assistant("msg_1", _tool_use("t1"), _tool_use("t2")),
        _tool_result("t1"),
        _tool_result("t1"),
        _tool_result("t9"),
        _RESULT,
    ]
    issues = check_transcript(_write(tmp_path, *events), "claude")["issues"]
    assert "1 tool call(s) without a result" in issues
    assert "1 tool result(s) without a matching call" in issues
    assert "1 tool id(s) used more than once" in issues


def test_missing_or_duplicate_result_is_an_issue(tmp_path):
    out = check_transcript(_write(tmp_path, *_clean()[:-1]), "claude")
    assert "no final result event (stream ended early)" in out["issues"]
    out = check_transcript(_write(tmp_path, *_clean(), _RESULT), "claude")
    assert "2 result events, expected one" in out["issues"]


def test_events_after_result_system_notices_are_notes_others_issues(tmp_path):
    notice = {"type": "system", "subtype": "task_notification"}
    out = check_transcript(_write(tmp_path, *_clean(), notice, notice), "claude")
    assert out["ok"] is True
    assert out["notes"] == ["2 system notice(s) after the final result (background tasks)"]
    late = _assistant("msg_2", {"type": "text", "text": "late"})
    out = check_transcript(_write(tmp_path, *_clean(), late), "claude")
    assert "non-system events after the final result event" in out["issues"]


def test_other_runners_get_only_the_generic_check(tmp_path):
    out = check_transcript(_write(tmp_path, {"type": "thread.started"}, raw=["oops"]), "codex")
    assert out["checks"] == "generic"
    assert out["issues"] == ["1 non-JSON line(s), first at [2]"]
