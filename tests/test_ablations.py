"""Compare the built-ins through the CLI, with real Git and scripted model calls."""
import json
import re
import subprocess
from types import SimpleNamespace

import pytest

from sweagent import sweep
from sweagent.agents import c0_agent, c1_agent, c2_agent, c2_2_agent, repository_tools
from sweagent.dataset import Task, save
from sweagent.envs.local_env import LocalEnv
from sweagent.model import ResponsesModel


ISSUE = Task("sample__demo-1", "sample/demo", "base", "image", "Fix the result.", ["not-for-agent.py"])
PATCH = "diff --git a/demo.py b/demo.py\n--- a/demo.py\n+++ b/demo.py\n@@\n-    return 1\n+    return 2"
PLAN = ("plan", {"steps": ["Change the result", "Verify"]})
SEARCH = ("search_symbols", {"query": "calculate"})
FINISH = ("finish", {})


@pytest.fixture
def run_variant(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    repo = root / ISSUE.instance_id
    repo.mkdir(parents=True)
    (repo / "demo.py").write_text("def calculate():\n    return 1\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    env = LocalEnv(repo)
    env.git("add", "demo.py")
    env.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-qm", "initial")
    tasks = tmp_path / "tasks.jsonl"
    save([ISSUE], tasks)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": "scripted", "api_key": "private-value",
                                  "base_url": "http://unused.invalid/v1"}))

    def run(name, steps, *, by_agent=False):
        calls = []
        commands = []
        execute = LocalEnv.execute

        def record(self, command):
            commands.append(command)
            return execute(self, command)

        def complete(self, history, tools):
            tool, arguments = steps[len(calls)]
            calls.append((history[0]["content"][0]["text"], tools))
            return {"output": [{"type": "function_call", "name": tool, "call_id": str(len(calls)),
                                "arguments": json.dumps(arguments)}],
                    "usage": {"input_tokens": 12, "output_tokens": 3}}

        directory = tmp_path / name
        agent = f"sweagent.agents.{name}_agent:run_agent"
        select = ["--agent", agent] if by_agent else ["--scaffold", name]
        with monkeypatch.context() as mp:
            mp.setattr(ResponsesModel, "complete", complete)
            mp.setattr(LocalEnv, "execute", record)
            sweep.main(["run", *select, "--config", str(config), "--tasks", str(tasks),
                        "--run-id", name, "--environment", "local", "--workspace-root", str(root),
                        "--output-dir", str(directory)])
        info = json.loads((directory / "run.json").read_text())
        assert (info["scaffold"], info["agent"]) == (name, agent)
        logs = directory / ISSUE.instance_id
        events = [json.loads(s) for s in (logs / "trajectory.jsonl").read_text().splitlines()]
        assert events[0]["scaffold"] == name
        assert all(call == calls[0] for call in calls) and len(calls) == len(steps)
        assert "not-for-agent" not in calls[0][0]
        assert "private-value" not in json.dumps([info, events])
        usage = json.loads((logs / "agent_usage.json").read_text())
        assert usage["stop_reason"] == "finish"
        diff = json.loads((directory / "predictions.jsonl").read_text())["model_patch"]
        return logs, events, usage, diff, calls[0], commands

    return run


@pytest.mark.parametrize("name", ["c0", "c1", "c2", "c2_2"])
def test_tool_exposure_and_dispatch(run_variant, name):
    aware = name in ("c1", "c2_2")
    structured = name in ("c1", "c2")
    steps = [SEARCH, PLAN, FINISH]
    logs, events, usage, _, (prompt, tools), commands = run_variant(name, steps)
    expected = {"bash", "finish"}
    if aware:
        expected.add("search_symbols")
        assert repository_tools.SEARCH_TOOL in tools
        assert (logs / "repo_map.txt").read_text().strip() in prompt
        assert usage["symbol_searches"] == 1
        assert "demo.py:1: calculate" in next(e["observation"] for e in events if e.get("query"))
    else:
        assert "search_symbols" not in prompt and "Repository map:" not in prompt
        assert not (logs / "repo_map.txt").exists()
        assert not any("ls-files" in cmd or "symbol-search" in cmd for cmd in commands)
    if structured:
        expected.update({"plan", "apply_patch", "test"})
        assert prompt.index(ISSUE.problem_statement) < prompt.index("Inspect relevant code and tests.") < prompt.index("Tools:")
        assert "Use bash to inspect" not in prompt
        assert prompt.rstrip().endswith("after verifying the latest patch.")
    assert {t["name"] for t in tools} == expected
    signatures = re.findall(r"^- (\w+)\((\w*)\):", prompt, re.MULTILINE)
    assert signatures == [(t["name"], ", ".join(t["parameters"]["required"])) for t in tools]
    assert [e["executed"] for e in events if e["type"] == "tool_result"] == [aware, structured]
    assert (logs / "plan.json").exists() == structured
    assert any(e["type"] == "write_guard" for e in events) == structured


@pytest.mark.parametrize("structured", [False, True])
def test_prompt_pair_differs_only_by_awareness(structured):
    env = SimpleNamespace(workdir="/testbed", command_timeout=60)
    args = ("Fix the result.\nKeep the API.", env, 20000)
    overview = "Tracked files: 1\nPython: 1"
    if structured:
        aware = c1_agent._initial_prompt(*args, overview, "abc123")
        plain = c2_agent._initial_prompt(*args, None, "abc123")
    else:
        aware = c2_2_agent._initial_prompt(*args, overview)
        plain = c0_agent._initial_prompt(*args)
    assert "You may use search_symbols to locate Python definitions." in aware
    assert "search_symbols" not in plain
    without_map = aware.replace(repository_tools.map_prompt(overview), "", 1)
    assert re.sub(r"^- search_symbols\(query\): .*\n", "", without_map, count=1, flags=re.MULTILINE) == plain


@pytest.mark.parametrize("name", ["c1", "c2"])
def test_structured_workflow_without_search(run_variant, name):
    edit = ("apply_patch", {"patch": PATCH})
    steps = [edit, PLAN, edit, ("bash", {"command": "echo invalid > demo.py"}),
             ("test", {"command": "false | tail -1"}), FINISH,
             ("test", {"command": "grep -q 'return 2' demo.py"}), FINISH]
    _, events, usage, diff, _, _ = run_variant(name, steps, by_agent=True)
    assert usage["write_violations"] == usage["patches_applied"] == usage["test_failures"] == 1
    assert usage["symbol_searches"] == 0
    assert [e["turn"] for e in events if e.get("executed") is False] == [1, 6]
    assert "+    return 2" in diff and "invalid" not in diff


@pytest.mark.parametrize("name", ["c0", "c2_2"])
def test_autonomous_edits_and_finish_after_failure(run_variant, name):
    steps = [("bash", {"command": "sed -i 's/return 1/return 2/' demo.py; false"}), FINISH]
    _, events, usage, diff, _, commands = run_variant(name, steps, by_agent=True)
    assert usage["bash_calls"] == 1 and usage.get("symbol_searches", 0) == 0
    assert "+    return 2" in diff
    assert next(e for e in events if e["type"] == "tool_result")["exit_code"] == 1
    assert not any("git status" in cmd or "git commit" in cmd for cmd in commands)


def test_cli_rejects_mislabeled_builtin(tmp_path):
    with pytest.raises(SystemExit) as error:
        sweep.main(["run", "--config", "unused", "--run-id", "bad", "--scaffold", "c2",
                    "--agent", sweep.BUILTINS["c2_2"], "--output-dir", str(tmp_path / "bad")])
    assert error.value.code == 2 and not (tmp_path / "bad").exists()
