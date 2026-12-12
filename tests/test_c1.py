"""C1 planning, retrieval, patch, and verification behavior."""
from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
from dataclasses import dataclass

import pytest

from sweagent import sweep
from sweagent.agents import c1_agent
from sweagent.dataset import Task


@dataclass
class Result:
    output: str
    returncode: int
    timed_out: bool = False


class FakeEnvironment:
    workdir = "/workspace/repo"
    command_timeout = 60.0

    def __init__(self, results):
        self.results = list(results)
        self.commands = []

    def execute(self, command):
        self.commands.append(command)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


@pytest.fixture
def scripted(monkeypatch):
    holder = {"script": []}

    class FakeResponsesModel:
        def __init__(self, config):
            self.config = config
            self.calls = []
            holder["model"] = self

        def complete(self, history, tools):
            self.calls.append((
                json.loads(json.dumps(history)),
                json.loads(json.dumps(tools)),
            ))
            return holder["script"].pop(0)

    monkeypatch.setattr(c1_agent, "ResponsesModel", FakeResponsesModel)
    return holder


def response(*output):
    return {
        "output": list(output),
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def call_item(name, arguments, call_id):
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(arguments),
    }


def finish_item(call_id="finish"):
    return call_item("finish", {}, call_id)


def run_agent(tmp_path, scripted, environment):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    usage = c1_agent.run_agent(
        "Fix the parser issue.",
        environment,
        {"model": "test-model"},
        log_dir,
    )
    return usage, log_dir


def events(log_dir):
    return [
        json.loads(line)
        for line in (log_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_repository_map_plan_symbol_retrieval_and_bash(tmp_path, scripted):
    scripted["script"].extend([
        response(call_item("plan", {"steps": ["Find parser", "Run tests"]}, "plan")),
        response(call_item("search_symbols", {"query": "unit parser"}, "search")),
        response(call_item("bash", {"command": "git status --short"}, "bash")),
        response(finish_item()),
    ])
    env = FakeEnvironment([
        Result("src/parser.py\nsrc/tests/test_parser.py\n", 0),
        Result("src/parser.py:10: parse_unit (relevance 2)", 0),
        Result("working tree clean\n", 0),
    ])

    usage, log_dir = run_agent(tmp_path, scripted, env)

    assert usage["stop_reason"] == "finish"
    assert usage["model_requests"] == 4
    assert usage["symbol_searches"] == 1
    assert usage["bash_calls"] == 1
    assert env.commands[0] == "git ls-files"
    assert "src/parser.py" in (log_dir / "repo_map.txt").read_text(encoding="utf-8")
    assert json.loads((log_dir / "plan.json").read_text(encoding="utf-8")) == {
        "steps": ["Find parser", "Run tests"]
    }
    assert "Repository map:" in scripted["model"].calls[0][0][0]["content"][0]["text"]
    assert [tool["name"] for tool in scripted["model"].calls[0][1]] == [
        "plan", "search_symbols", "bash", "apply_patch", "test", "finish",
    ]
    assert "<c1-symbol-search>" in env.commands[1]
    search_event = next(event for event in events(log_dir) if event.get("query") == "unit parser")
    assert "parse_unit" in search_event["observation"]


def test_incremental_patches_require_test_after_latest_patch(tmp_path, scripted):
    patch = (
        "diff --git a/parser.py b/parser.py\n"
        "--- a/parser.py\n"
        "+++ b/parser.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
    scripted["script"].extend([
        response(call_item("plan", {"steps": ["Inspect", "Patch", "Test"]}, "plan")),
        response(call_item("apply_patch", {"patch": patch}, "patch-1")),
        response(finish_item("early-finish")),
        response(call_item("test", {"command": "pytest -q tests/test_parser.py"}, "test-1")),
        response(finish_item("finish-after-failure")),
        response(call_item("apply_patch", {"patch": patch}, "patch-2")),
        response(call_item("test", {"command": "pytest -q tests/test_parser.py"}, "test-2")),
        response(finish_item("finish")),
    ])
    env = FakeEnvironment([
        Result("parser.py\n", 0),
        Result("", 0),
        Result("1 failed\n", 1),
        Result("", 0),
        Result("1 passed\n", 0),
    ])

    usage, log_dir = run_agent(tmp_path, scripted, env)

    assert usage["stop_reason"] == "finish"
    assert usage["model_requests"] == 8
    assert usage["patch_attempts"] == 2
    assert usage["test_runs"] == 2
    assert usage["test_failures"] == 1
    assert len(env.commands) == 5
    assert "git apply --check" in env.commands[1]
    assert "pytest -q tests/test_parser.py" in env.commands[2]
    history = scripted["model"].calls[3][0]
    assert "tests are still required" in history[-1]["output"]
    assert "exit_code: 1" in scripted["model"].calls[4][0][-1]["output"]
    assert "tests are still required" in scripted["model"].calls[5][0][-1]["output"]
    test_events = [
        event for event in events(log_dir)
        if event.get("name") == "test"
    ]
    assert ["1 failed", "1 passed"] == [
        "1 failed" if "1 failed" in event["observation"] else "1 passed"
        for event in test_events
    ]


@pytest.mark.parametrize(("name", "arguments"), [
    ("plan", {"steps": []}),
    ("search_symbols", {"query": "  "}),
    ("apply_patch", {"patch": "not a diff"}),
    ("test", {"command": ""}),
    ("finish", {"extra": True}),
])
def test_invalid_tool_arguments_are_rejected(name, arguments):
    action, error = c1_agent._tool_action(call_item(name, arguments, "bad"))

    assert action is None
    assert error.startswith("error:")


def test_patch_requires_a_plan_before_touching_repository(tmp_path, scripted):
    patch = "diff --git a/x b/x\n"
    scripted["script"].extend([
        response(call_item("apply_patch", {"patch": patch}, "patch")),
        response(finish_item("early-finish")),
        response(call_item("plan", {"steps": ["Inspect", "Verify"]}, "plan")),
        response(finish_item()),
    ])
    env = FakeEnvironment([Result("x\n", 0)])

    usage, _ = run_agent(tmp_path, scripted, env)

    assert usage["stop_reason"] == "finish"
    assert usage["model_requests"] == 4
    assert usage["patch_attempts"] == 0
    assert env.commands == ["git ls-files"]
    patch_result = scripted["model"].calls[1][0][-1]["output"]
    assert "record a plan" in patch_result
    finish_result = scripted["model"].calls[2][0][-1]["output"]
    assert "record a plan" in finish_result


def test_symbol_search_script_finds_python_definitions(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True)
    source = repo / "parser.py"
    source.write_text(
        'class UnitParser:\n    """Parse unit strings."""\n'
        '    def parse_unit(self, value):\n        return value\n',
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "parser.py"], cwd=repo, check=True)

    encoded_query = base64.b64encode(b"unit parser").decode("ascii")
    completed = subprocess.run(
        [sys.executable, "-c", c1_agent.SYMBOL_SEARCH_SCRIPT, encoded_query],
        cwd=repo,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "parser.py:1: UnitParser" in completed.stdout
    assert "parser.py:3: parse_unit" in completed.stdout


def test_patch_payload_is_base64_encoded_verbatim_and_valid_git_diff(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True)
    source = repo / "parser.py"
    source.write_text("value = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "parser.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "commit", "--quiet", "-m", "initial"],
        cwd=repo,
        check=True,
    )
    patch = (
        "diff --git a/parser.py b/parser.py\n"
        "--- a/parser.py\n"
        "+++ b/parser.py\n"
        "@@ -1 +1 @@\n"
        "-value = 1\n"
        "+value = 2\n"
    )
    command = c1_agent._patch_command(patch)
    encoded = re.search(r"base64\.b64decode\('([A-Za-z0-9+/=]+)'\)", command)
    assert encoded is not None
    assert base64.b64decode(encoded.group(1)).decode("utf-8") == patch

    subprocess.run(["git", "apply", "--check", "-"], cwd=repo, input=patch, text=True, check=True)
    subprocess.run(["git", "apply", "-"], cwd=repo, input=patch, text=True, check=True)
    assert source.read_text(encoding="utf-8") == "value = 2\n"


def test_sweep_cli_can_select_c1_without_changing_c0_default(tmp_path, monkeypatch):
    task = Task("owner__repo-1", "owner/repo", "base", "image", "issue")
    config_path = tmp_path / "config.json"
    config_path.write_text('{"model": "test-model"}', encoding="utf-8")
    selected = []
    monkeypatch.setattr(sweep, "load", lambda _path: [task])
    monkeypatch.setattr(sweep, "run", lambda *args: selected.append(args))

    sweep.main([
        "run",
        "--config", str(config_path),
        "--run-id", "c1-cli",
        "--output-dir", str(tmp_path / "run"),
        "--agent", "sweagent.agents.c1_agent:run_agent",
        "--scaffold", "c1",
    ])

    assert selected[0][0] == [task]
    assert selected[0][1] is c1_agent.run_agent
    assert selected[0][5:7] == ("c1", "sweagent.agents.c1_agent:run_agent")
