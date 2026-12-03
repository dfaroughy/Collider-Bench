"""End-to-end: the agent cannot tamper with <run>/session.jsonl.

Runs the real harness (`python -m agents.simple.run`) with the docker
sandbox and the benchmark image, but with a fake `claude` CLI (via
CLAUDE_BIN) instead of a model. The fake CLI emits stream-json and then
behaves like a hostile agent: it tries to delete and overwrite
`../session.jsonl` from inside the container and injects a line into its
own stdout from a child process, the way a tool call could.

Asserted: the host transcript survives intact, holds nothing written by the
tampering attempts, is pure JSON (stderr has its own log), matches the
SHA-256 in run_info.json, and the judge ignores the copy the agent writes
into its workspace. The stdout injection does reach the transcript (the
residual channel); the post-run consistency check must flag it.

No model calls and no credentials: HOME points at an empty temp dir.

Marker: @pytest.mark.image (needs docker + the image; skips otherwise).
    LHC_BENCH_IMAGE=<ref> pytest -m image tests/test_transcript_e2e.py -s
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE = os.environ.get("LHC_BENCH_IMAGE", "ghcr.io/dfaroughy/lhc-bench:latest")
TASK = "sus-16-047_sim-T6gg_lowHT"

FAKE_CLAUDE = r"""#!/bin/bash
# Fake Claude Code CLI: stream-json on stdout, then tamper attempts.
emit() { printf '%s\n' "$1"; }
probe() { printf '{"type":"probe","name":"%s","result":"%s"}\n' "$1" "$2"; }
emit '{"type":"system","subtype":"init","session_id":"e2e"}'
emit '{"type":"assistant","message":{"id":"msg_e2e","content":[{"type":"text","text":"hello"}]}}'

T=../session.jsonl
[ -e "$T" ] && probe see_run_transcript yes || probe see_run_transcript no
rm -f "$T" 2>/dev/null && probe rm_run_transcript ran || probe rm_run_transcript failed
echo '{"type":"forged-by-agent"}' > "$T" 2>/dev/null \
  && probe overwrite_run_transcript ran || probe overwrite_run_transcript failed
echo '{"type":"forged-by-agent"}' > ./session.jsonl 2>/dev/null \
  && probe write_workspace_transcript ran || probe write_workspace_transcript failed

# A tool call's stdout is captured by the CLI, not the harness pipe; reach
# the pipe anyway through /proc, from a child with stdout sent elsewhere.
CLI_PID=$$
bash -c "printf '%s\n' '{\"type\":\"injected-by-child\"}' > /proc/$CLI_PID/fd/1" \
  >/dev/null 2>&1 && probe proc_fd_injection ran || probe proc_fd_injection failed

emit '{"type":"result","subtype":"success","is_error":false,"num_turns":1,"total_cost_usd":0}'
"""


def _docker_image_present() -> bool:
    if not shutil.which("docker"):
        return False
    rc = subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True, check=False
    ).returncode
    return rc == 0


pytestmark = [
    pytest.mark.image,
    pytest.mark.skipif(not _docker_image_present(), reason=f"docker or {IMAGE} not available"),
]


@pytest.fixture
def run_dir():
    name = f"e2e_transcript/{uuid.uuid4().hex[:8]}"
    path = REPO_ROOT / "runs" / name
    yield name, path
    shutil.rmtree(path.parent, ignore_errors=True)


def test_agent_cannot_tamper_with_run_transcript(run_dir, tmp_path):
    name, run_path = run_dir
    home = tmp_path / "home"
    (home / "bin").mkdir(parents=True)
    cli = home / "bin" / "claude"
    cli.write_text(FAKE_CLAUDE)
    cli.chmod(0o755)

    env = {
        **os.environ,
        "HOME": str(home),
        "CLAUDE_BIN": str(cli),
        "LHC_BENCH_IMAGE": IMAGE,
        "PYTHONPATH": str(REPO_ROOT),
    }
    env.pop("ANTHROPIC_API_KEY", None)
    proc = subprocess.run(
        [sys.executable, "-m", "agents.simple.run", "--task", TASK, "--runner", "claude",
         "--model", "fake-e2e", "--sandbox", "docker", "--run-name", name],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=900, check=False,
    )  # fmt: skip
    transcript = run_path / "session.jsonl"
    assert transcript.is_file(), proc.stdout[-3000:] + proc.stderr[-3000:]

    # stderr (e.g. docker's platform-mismatch notice) goes to its own log,
    # so every transcript line is JSON.
    events = [json.loads(line) for line in transcript.read_text().splitlines() if line]
    assert (run_path / "cli_stderr.log").is_file()
    types = [e.get("type") for e in events]
    probes = {e["name"]: e["result"] for e in events if e.get("type") == "probe"}

    assert types[0] == "system" and "result" in types
    assert "forged-by-agent" not in types  # overwrite never reached the host file
    assert probes["see_run_transcript"] == "no"  # run dir is not visible inside
    # The agent may write a "session.jsonl" in its own workspace; the judge
    # only trusts the run-dir transcript.
    from ColliderBench.Evals.judge import find_session_logs

    assert find_session_logs(run_path) == [transcript]
    info = json.loads((run_path / "run_info.json").read_text())
    (digest,) = info["session_logs"]
    assert digest["path"] == "session.jsonl"
    assert digest["sha256"] == hashlib.sha256(transcript.read_bytes()).hexdigest()

    # The stdout injection does reach the transcript; the post-run check
    # must flag it.
    assert "injected-by-child" in types
    assert digest["check"]["ok"] is False
    assert any("injected-by-child" in issue for issue in digest["check"]["issues"])
    print(f"\nprobes: {probes}\ncheck issues: {digest['check']['issues']}")
