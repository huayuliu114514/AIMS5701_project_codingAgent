"""Local CLI integration tests: real Git and Bash, no model service or Docker."""
import json
import subprocess
import sys
from pathlib import Path
from threading import Event

import pytest

from sweagent import run
from sweagent.live import display, live_trajectory
from sweagent.model import ContextLimitError, ResponsesModel


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    repo = tmp_path / "sample repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "demo.py").write_text("def value():\n    return 1\n")
    git(repo, "add", "demo.py")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "start")
    (repo / "untracked").write_text("leave this alone")
    Path("issue.txt").write_text("Return two instead of one.\n")
    Path("config.json").write_text(json.dumps({
        "model": "scripted", "base_url": "http://example.invalid/v1", "api_key": "dummy-test-key",
    }))
    args = ["--repo", str(repo), "--issue", "issue.txt", "--config", "config.json", "--allow-local"]
    return repo, args


def scripted(monkeypatch, actions):
    seen = []

    def complete(self, history, tools):
        seen.append((history[0]["content"][0]["text"], [t["name"] for t in tools]))
        action = actions[len(seen) - 1]
        if isinstance(action, BaseException):
            raise action
        output = [{"type": "reasoning", "summary": "not for the terminal"}]
        for i, (name, args) in enumerate(action):
            output.append({"type": "function_call", "name": name, "call_id": f"{len(seen)}-{i}",
                           "arguments": json.dumps(args)})
        return {"output": output, "usage": {"input_tokens": 50, "output_tokens": 10}}

    monkeypatch.setattr(ResponsesModel, "complete", complete)
    return seen


@pytest.mark.parametrize("scaffold", ["c0", "c1", "c2", "c2_2"])
def test_local_run(example, monkeypatch, capsys, scaffold):
    repo, args = example
    before = git(repo, "rev-parse", "HEAD")
    structured = scaffold in ("c1", "c2")
    aware = scaffold in ("c1", "c2_2")
    finish = ("finish", {})
    check = ("bash", {"command": "test ! -e untracked && test -z \"$(git remote)\" && echo pristine"})
    actions = [[check, finish], [check]]
    if structured:
        patch = "diff --git a/demo.py b/demo.py\n--- a/demo.py\n+++ b/demo.py\n@@\n-    return 1\n+    return 2"
        actions.extend([[("plan", {"steps": ["Change the value", "Check it"]})],
                        [("apply_patch", {"patch": patch})], [finish],
                        [("test", {"command": "grep 'return 2' demo.py"})]])
    else:
        actions.append([("bash", {"command": "sed -i 's/return 1/return 2/' demo.py"})])
    seen = scripted(monkeypatch, actions + [[finish]])
    assert run.main(args + ["--scaffold", scaffold, "--output-dir", "results"]) == 0
    log = Path("results")
    prompt, tools = seen[0]
    assert "Return two instead of one." in prompt
    assert ("search_symbols" in tools) == aware
    assert ("plan" in tools) == structured
    assert (log / "repo_map.txt").exists() == aware
    assert (log / "plan.json").exists() == structured
    assert json.loads((log / "run.json").read_text())["start_commit"] == before
    assert json.loads((log / "agent_usage.json").read_text())["stop_reason"] == "finish"
    patch = log / "solution.patch"
    assert "+    return 2" in patch.read_text()
    git(repo, "apply", "--check", str(patch.resolve()))
    assert git(repo, "rev-parse", "HEAD") == before
    assert git(repo, "status", "--porcelain") == "?? untracked"
    assert (repo / "untracked").read_text() == "leave this alone"
    terminal = capsys.readouterr().out
    assert "Rejected bash" in terminal and "exit 0  pristine" in terminal and "Stop: finish" in terminal
    assert "Run: results" in terminal and "not for the terminal" not in terminal
    if structured:
        assert "Change the value" in terminal and "Rejected finish" in terminal
        assert "Patch applied" in terminal
    assert "dummy-test-key" not in terminal
    assert all("dummy-test-key" not in file.read_text() for file in log.iterdir())


@pytest.mark.parametrize("stop,code", [(KeyboardInterrupt(), 130), (ContextLimitError("limit", {}), 1),
                                       (RuntimeError("unavailable"), 1)])
def test_partial_patch_on_abnormal_stop(example, monkeypatch, stop, code):
    repo, args = example
    scripted(monkeypatch, [[("bash", {"command": "echo partial > new.txt"})], stop])
    assert run.main(args + ["--scaffold", "c0"]) == code
    output, = Path("runs/local").iterdir()
    assert "+partial" in (output / "solution.patch").read_text()
    assert not (repo / "new.txt").exists()


def test_refuse_unsafe_or_invalid_inputs(example, monkeypatch):
    repo, args = example
    seen = scripted(monkeypatch, [])
    with pytest.raises(SystemExit, match="2"):
        run.main(args[:-1] + ["--scaffold", "c1"])
    args += ["--scaffold", "c1", "--output-dir", "out"]
    Path("out").mkdir()
    with pytest.raises(SystemExit, match="2"):
        run.main(args)
    assert not list(Path("out").iterdir())
    assert run.main(args[:-1] + [str(repo / "inside")]) == 1
    assert not (repo / "inside").exists()
    (repo / "demo.py").write_text("preserve unsaved edits")
    assert run.main(args[:-1] + ["new"]) == 1
    assert (repo / "demo.py").read_text() == "preserve unsaved edits"
    assert not Path("new").exists() and not seen


def test_empty_issue_and_missing_repo(example, monkeypatch):
    _, args = example
    seen = scripted(monkeypatch, [])
    args += ["--scaffold", "c0"]
    assert run.main(args + ["--repo", "missing"]) == 1
    Path("issue.txt").write_text("  \n")
    assert run.main(args) == 1
    assert not Path("runs").exists() and not seen


@pytest.mark.parametrize("config", ["bad JSON", "[]", "{}", '{"base_url":"bad","model":"m"}',
                                    '{"base_url":"http://x","model":"m","command_timeout":0}'])
def test_reject_invalid_config(example, config):
    _, args = example
    Path("config.json").write_text(config)
    assert run.main(args + ["--scaffold", "c1"]) == 1
    assert not Path("runs").exists()


def test_viewer_updates_before_exit_and_drains_final_event(tmp_path, monkeypatch):
    arrived = Event()
    output = []

    class Terminal:
        def write(self, value):
            output.append(value)
            if "001" in value:
                arrived.set()

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", Terminal())
    with live_trajectory(tmp_path):
        with (tmp_path / "trajectory.jsonl").open("a") as f:
            f.write('{"type":"request","turn":1}\n')
            f.flush()
            assert arrived.wait(3)
            f.write('{"type":"request","turn":2}\n')
    assert "002" in "".join(output)
    assert display("a\n\x1b[31m\tb") == "a [31m b"
