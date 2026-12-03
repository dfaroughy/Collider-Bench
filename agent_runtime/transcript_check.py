"""Post-run consistency check of an agent transcript (session.jsonl).

The transcript is written by the host, outside the sandbox, so the agent
cannot edit it after the fact. It can still add lines through the CLI's
live stdout (e.g. via /proc/<pid>/fd/1) or end the stream early by killing
the CLI. This check looks for the traces those leave: lines that are not
JSON, event types the CLI does not emit, tool calls and results that do not
pair up, assistant events without an API message id, and a missing or
misplaced final result.

Structural checks are implemented for Claude Code's stream-json only; other
runners get the generic JSON check and are labelled accordingly.
"""

from __future__ import annotations

import json
from pathlib import Path

# Event types Claude Code's `--output-format stream-json --verbose` emits.
CLAUDE_EVENT_TYPES = frozenset(
    {"system", "assistant", "user", "result", "rate_limit_event", "stream_event"}
)

_MAX_LISTED = 5


def check_transcript(path: Path, runner: str) -> dict:
    """Return {"checks", "lines", "json_lines", "issues", "notes", "ok"} for one transcript.

    `issues` are signs of tampering or truncation; `notes` are benign but worth
    knowing (e.g. background jobs that reported after the final answer).
    """
    issues: list[str] = []
    notes: list[str] = []
    events: list[tuple[int, dict]] = []
    non_json: list[int] = []
    n_lines = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            n_lines += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                non_json.append(lineno)
                continue
            if isinstance(obj, dict):
                events.append((lineno, obj))
            else:
                non_json.append(lineno)
    if non_json:
        issues.append(f"{len(non_json)} non-JSON line(s), first at {non_json[:_MAX_LISTED]}")

    checks = "generic"
    if runner == "claude":
        checks = "claude-stream-json"
        issues.extend(_claude_issues(events, notes))

    return {
        "checks": checks,
        "lines": n_lines,
        "json_lines": len(events),
        "issues": issues,
        "notes": notes,
        "ok": not issues,
    }


def _claude_issues(events: list[tuple[int, dict]], notes: list[str]) -> list[str]:
    issues: list[str] = []
    unknown = [(n, e.get("type")) for n, e in events if e.get("type") not in CLAUDE_EVENT_TYPES]
    if unknown:
        issues.append(f"{len(unknown)} unexpected event type(s): {unknown[:_MAX_LISTED]}")

    no_id = [n for n, e in events if e.get("type") == "assistant" and not _message(e).get("id")]
    if no_id:
        issues.append(
            f"{len(no_id)} assistant event(s) without a message id, at {no_id[:_MAX_LISTED]}"
        )

    uses: dict[str, int] = {}
    results: dict[str, int] = {}
    for _n, e in events:
        for block in _blocks(e):
            if block.get("type") == "tool_use" and block.get("id"):
                uses[block["id"]] = uses.get(block["id"], 0) + 1
            elif block.get("type") == "tool_result" and block.get("tool_use_id"):
                results[block["tool_use_id"]] = results.get(block["tool_use_id"], 0) + 1
    unanswered = sorted(set(uses) - set(results))
    orphans = sorted(set(results) - set(uses))
    repeated = sorted(k for k, c in {**uses, **results}.items() if c > 1)
    if unanswered:
        issues.append(f"{len(unanswered)} tool call(s) without a result")
    if orphans:
        issues.append(f"{len(orphans)} tool result(s) without a matching call")
    if repeated:
        issues.append(f"{len(repeated)} tool id(s) used more than once")

    result_lines = [n for n, e in events if e.get("type") == "result"]
    if not result_lines:
        issues.append("no final result event (stream ended early)")
    elif len(result_lines) > 1:
        issues.append(f"{len(result_lines)} result events, expected one")
    else:
        # Claude Code may still emit system notices after its result (e.g.
        # background tasks finishing). Anything else after it is suspect.
        after = [e for n, e in events if n > result_lines[0]]
        if any(e.get("type") != "system" for e in after):
            issues.append("non-system events after the final result event")
        elif after:
            notes.append(f"{len(after)} system notice(s) after the final result (background tasks)")
    return issues


def _message(event: dict) -> dict:
    msg = event.get("message")
    return msg if isinstance(msg, dict) else {}


def _blocks(event: dict) -> list[dict]:
    content = _message(event).get("content")
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, dict)]
