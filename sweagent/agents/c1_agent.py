"""C1: repository-aware coding agent with planning and test-driven patching."""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path

from sweagent.model import ContextLimitError, ResponsesModel, logged_config

CONTINUE = (
    "Prefer search_symbols over grep to locate definitions. "
    "Continue the investigation, or call finish when the change is verified."
)
DEFAULT_MAX_OBSERVATION_CHARS = 20000
DEFAULT_MAX_REPO_MAP_CHARS = 12000

SYMBOL_SEARCH_SCRIPT = r"""
import ast
import base64
import pathlib
import re
import subprocess
import sys

query = base64.b64decode(sys.argv[1]).decode("utf-8").casefold()
terms = [term for term in re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*", query) if len(term) > 1]
if not terms:
    terms = [query.strip()]
paths = subprocess.run(
    ["git", "ls-files", "*.py"], check=True, text=True, capture_output=True
).stdout.splitlines()
matches = []
for name in paths:
    path = pathlib.Path(name)
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        continue
    try:
        tree = ast.parse(source)
    except SyntaxError:
        continue
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node) or ""
            searchable = f"{node.name} {path} {doc}".casefold()
            score = sum(term in searchable for term in terms)
            if score:
                first_line = doc.splitlines()[0] if doc else ""
                matches.append((score, str(path), node.lineno, node.name, first_line))
matches.sort(key=lambda item: (-item[0], item[1], item[2]))
if not matches:
    print(f"No Python definitions matched {query!r}. Try a related symbol or concept.")
else:
    for score, path, line, name, doc in matches[:60]:
        suffix = f" - {doc}" if doc else ""
        print(f"{path}:{line}: {name} (relevance {score}){suffix}")
"""

TOOLS = [
    {
        "type": "function",
        "name": "plan",
        "description": "Record a short, ordered plan before making code changes.",
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "A concise sequence of investigation, change, and verification steps.",
                }
            },
            "required": ["steps"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "search_symbols",
        "description": (
            "One-step repository symbol index: returns matching Python class and "
            "function definitions with file:line across all tracked files. Faster "
            "and more precise than grep. Use this first to locate where a symbol "
            "or concept is defined, before reading or editing files."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A symbol name or code concept."}
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "bash",
        "description": (
            "Run a read-only Bash command in the repository for quick checks: "
            "reading files, git status, running scripts. Edits made through bash "
            "are discarded; change files with apply_patch. To locate class or "
            "function definitions, use search_symbols instead of grep."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command to run."}
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "apply_patch",
        "description": "Apply one incremental unified Git diff to the working tree.",
        "parameters": {
            "type": "object",
            "properties": {
                "patch": {"type": "string", "description": "A unified diff beginning with a diff --git header."}
            },
            "required": ["patch"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "test",
        "description": (
            "Run a focused test or verification command after the latest patch. "
            "The working tree is reset after the command, so tests must not rely "
            "on files they create."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The test or verification command."}
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "finish",
        "description": "Submit the current working tree after verifying the latest patch.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


def _repository_map(environment, limit: int) -> str:
    result = environment.execute("git ls-files")
    if result.returncode != 0:
        raise RuntimeError(
            f"could not build repository map (exit {result.returncode}):\n{result.output}"
        )

    paths = sorted(path for path in result.output.splitlines() if path)
    directories: dict[str, int] = {}
    for path in paths:
        top_level = path.split("/", 1)[0] if "/" in path else "<root>"
        directories[top_level] = directories.get(top_level, 0) + 1
    summary = [
        f"Tracked files: {len(paths)}",
        "Top-level entries: "
        + ", ".join(f"{name} ({count})" for name, count in sorted(directories.items())[:30]),
        "Tracked paths:",
    ]
    output = "\n".join(summary)
    included = 0
    for path in paths:
        line = f"\n{path}"
        if len(output) + len(line) > limit:
            break
        output += line
        included += 1
    if included < len(paths):
        output += f"\n... {len(paths) - included} paths omitted (map limit: {limit} characters)"
    return output


def _initial_prompt(
    problem_statement: str, environment, limit: int, repo_map: str, write_guard: bool
) -> str:
    guard_note = (
        ""
        if write_guard
        else (
            "\nNote: write-protection is disabled in this workspace; bash edits are "
            "recorded but not reverted."
        )
    )
    return f"""You are fixing a software issue in the repository at {environment.workdir}.

1. Locate relevant definitions: call search_symbols before reading or editing
files; do not grep for definitions yourself.
2. Record a concise plan with the plan tool.
3. Apply small, incremental patches with apply_patch instead of editing files
through shell commands.
After each applied patch, run focused regression tests and the relevant existing
test module, including negative/invalid-input cases. Do not remove, weaken, or
rewrite existing tests just to make them pass. If a test fails, inspect the
failure, fix the cause, and rerun the failing test as well as the relevant
regression suite. A failing test remains unresolved until a subsequent test
command exits with code 0. Never finish while a test failure is unresolved or
the latest applied patch has not passed a test.

Each command starts a fresh Bash shell in the repository; no shell state persists
between calls. bash and test must not modify repository files: any modification
they make is discarded, so edit files only through apply_patch. Commands time out
after {environment.command_timeout:g} seconds.
Command output longer than {limit} characters is truncated in the middle; the full
output stays in the runner log. The exit code and timeout status are always reported.
Make exactly one tool invocation per turn.

Tools:
- plan(steps): record the investigation, implementation, and verification plan.
- search_symbols(query): one-step repository symbol index; use it first to locate definitions instead of grep.
- bash(command): run READ-ONLY shell checks or read files; edits through bash are discarded. For locating definitions use search_symbols.
- apply_patch(patch): apply one incremental Git diff.
- test(command): run a focused test; use this after each patch. Files the test creates are removed afterwards.
- finish(): submit the current working tree after testing the latest patch.

Repository map:
{repo_map}

Issue:
{problem_statement}
{guard_note}"""


def _observation(result, limit: int) -> str:
    output = result.output
    if len(output) > limit:
        head = limit // 2
        tail = limit - head
        omitted = len(output) - limit
        output = (
            f"{output[:head]}\n[... {omitted} characters omitted ...]\n"
            f"{output[len(output) - tail:]}"
        )
    timed_out = "true" if result.timed_out else "false"
    return f"exit_code: {result.returncode}\ntimed_out: {timed_out}\noutput:\n{output}"


def _tool_action(call: dict):
    name = call.get("name")
    try:
        arguments = json.loads(call.get("arguments", ""))
    except (json.JSONDecodeError, TypeError):
        return None, "error: invalid JSON arguments"
    if not isinstance(arguments, dict):
        return None, "error: arguments must be a JSON object"
    if name == "plan":
        steps = arguments.get("steps")
        if not isinstance(steps, list) or not steps or any(
            not isinstance(step, str) or not step.strip() for step in steps
        ):
            return None, "error: plan requires a non-empty list of non-empty strings"
        return ("plan", steps), None
    if name == "search_symbols":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return None, "error: search_symbols requires a non-empty string 'query'"
        return ("search_symbols", query), None
    if name in {"bash", "test"}:
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return None, f"error: {name} requires a non-empty string 'command'"
        return (name, command), None
    if name == "apply_patch":
        patch = arguments.get("patch")
        if not isinstance(patch, str) or not patch.strip():
            return None, "error: apply_patch requires a non-empty string 'patch'"
        if not patch.lstrip().startswith("diff --git "):
            return None, "error: patch must begin with a 'diff --git' header"
        return ("apply_patch", patch), None
    if name == "finish":
        if arguments:
            return None, "error: finish requires an empty arguments object"
        return ("finish", None), None
    return None, f"error: unknown tool {name!r}"


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _search_command(query: str) -> str:
    script = base64.b64encode(SYMBOL_SEARCH_SCRIPT.encode("utf-8")).decode("ascii")
    encoded_query = base64.b64encode(query.encode("utf-8")).decode("ascii")
    return (
        "python -c \"import base64; "
        f"exec(compile(base64.b64decode('{script}'), '<c1-symbol-search>', 'exec'))\" "
        f"{encoded_query}"
    )


def _patch_command(patch: str) -> str:
    encoded = base64.b64encode(patch.encode("utf-8")).decode("ascii")
    path = "/tmp/c1-agent.patch"
    return (
        "python -c \"import base64,pathlib; "
        f"pathlib.Path('{path}').write_bytes(base64.b64decode('{encoded}'))\" "
        f"&& git apply --check {path} && git apply {path}"
    )


def run_agent(problem_statement: str, environment, config: dict, log_dir: Path) -> dict:
    started = time.monotonic()
    log_dir = Path(log_dir)
    model = ResponsesModel(config)
    limit = config.get("max_observation_chars", DEFAULT_MAX_OBSERVATION_CHARS)
    map_limit = config.get("max_repo_map_chars", DEFAULT_MAX_REPO_MAP_CHARS)
    usage = {
        "model_requests": 0,
        "bash_calls": 0,
        "symbol_searches": 0,
        "patch_attempts": 0,
        "test_runs": 0,
        "test_failures": 0,
        "write_violations": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "model_seconds": 0.0,
        "command_seconds": 0.0,
        "total_seconds": 0.0,
        "stop_reason": "error",
    }
    def run_command(command: str):
        """Run one environment command, charging its time to command_seconds."""
        started = time.monotonic()
        try:
            return environment.execute(command)
        finally:
            usage["command_seconds"] += time.monotonic() - started

    history = []
    plan: list[str] = []
    symbols_searched = False
    patch_needs_test = False
    verification_failed = False

    with (log_dir / "trajectory.jsonl").open("a", encoding="utf-8") as trajectory:
        def log(event: dict) -> None:
            trajectory.write(json.dumps(event, ensure_ascii=False) + "\n")
            trajectory.flush()

        def record_result(turn: int, call: dict, observation: str, **fields) -> None:
            history.append({
                "type": "function_call_output",
                "call_id": call["call_id"],
                "output": observation,
            })
            log({
                "type": "tool_result",
                "turn": turn,
                "call_id": call.get("call_id"),
                "name": call.get("name"),
                "arguments": call.get("arguments"),
                "observation": observation,
                **fields,
            })

        log({
            "type": "start",
            "scaffold": "c1",
            "model": config["model"],
            "config": logged_config(config),
            "tools": TOOLS,
            "workdir": environment.workdir,
            "command_timeout": environment.command_timeout,
            "max_observation_chars": limit,
            "max_repo_map_chars": map_limit,
        })

        phase = "repository_map"
        try:
            map_started = time.monotonic()
            try:
                repo_map = _repository_map(environment, map_limit)
            finally:
                usage["command_seconds"] += time.monotonic() - map_started
            (log_dir / "repo_map.txt").write_text(repo_map + "\n", encoding="utf-8")
            start_status = run_command("git status --porcelain")
            write_guard = (
                start_status.returncode == 0 and not start_status.output.strip()
            )
            log({
                "type": "write_guard",
                "strict": write_guard,
                "status": start_status.output if start_status.returncode == 0 else None,
                "exit_code": start_status.returncode,
            })
            prompt = _initial_prompt(
                problem_statement, environment, limit, repo_map, write_guard
            )
            history = [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}]
            log({"type": "repository_map", "map": repo_map})
            log({"type": "prompt", "prompt": prompt})

            while True:
                phase = "model"
                usage["model_requests"] += 1
                turn = usage["model_requests"]
                log({"type": "request", "turn": turn})
                print(f"[c1] turn {turn}: request", flush=True)
                request_started = time.monotonic()
                try:
                    response = model.complete(history, TOOLS)
                finally:
                    usage["model_seconds"] += time.monotonic() - request_started

                phase = "response"
                log({"type": "response", "turn": turn, "response": response})
                reported = response["usage"]
                usage["input_tokens"] += reported["input_tokens"]
                usage["output_tokens"] += reported["output_tokens"]
                output = response["output"]
                history.extend(output)
                calls = [item for item in output if item["type"] == "function_call"]

                if len(calls) > 1:
                    observation = "error: more than one tool call in one response; no calls were executed"
                    for call in calls:
                        record_result(turn, call, observation, executed=False)
                    print(f"[c1] turn {turn}: protocol error", flush=True)
                    continue

                if not calls:
                    history.append({
                        "role": "user",
                        "content": [{"type": "input_text", "text": CONTINUE}],
                    })
                    log({"type": "continuation", "turn": turn, "text": CONTINUE})
                    continue

                call = calls[0]
                action, error = _tool_action(call)
                if error is not None:
                    record_result(turn, call, error, executed=False)
                    continue

                kind, argument = action
                if kind == "plan":
                    plan = argument
                    _write_json(log_dir / "plan.json", {"steps": plan})
                    observation = "Plan recorded. Investigate the relevant code, patch incrementally, then test."
                    record_result(turn, call, observation, executed=True, steps=plan)
                    log({"type": "plan", "turn": turn, "steps": plan})
                    continue

                if kind == "search_symbols":
                    usage["symbol_searches"] += 1
                    command = _search_command(argument)
                    phase = "symbol_search"
                elif kind == "apply_patch":
                    if not plan:
                        record_result(
                            turn, call,
                            "error: record a plan with the plan tool before applying patches",
                            executed=False,
                        )
                        continue
                    if not symbols_searched:
                        record_result(
                            turn, call,
                            "error: run search_symbols to locate the relevant code "
                            "before applying patches",
                            executed=False,
                        )
                        continue
                    usage["patch_attempts"] += 1
                    command = _patch_command(argument)
                    phase = "apply_patch"
                elif kind == "finish":
                    if not plan:
                        record_result(
                            turn, call,
                            "error: record a plan with the plan tool before finishing",
                            executed=False,
                        )
                        continue
                    if patch_needs_test or verification_failed:
                        record_result(
                            turn, call,
                            "error: tests are still required or failing; fix any failure, "
                            "rerun the failing regression and relevant test module, then finish",
                            executed=False,
                        )
                        continue
                    log({"type": "finish", "turn": turn, "call_id": call["call_id"]})
                    usage["stop_reason"] = "finish"
                    break
                else:
                    command = argument
                    phase = kind

                result = run_command(command)
                observation = _observation(result, limit)
                if kind == "apply_patch" and result.returncode == 0:
                    patch_needs_test = True
                    observation = f"Patch applied.\n{observation}"
                    if write_guard:
                        commit = run_command(
                            "git add -A && git -c user.name=c1-agent "
                            "-c user.email=c1-agent@local commit --allow-empty "
                            "--quiet -m c1-authorized"
                        )
                        if commit.returncode != 0:
                            run_command("git reset --hard HEAD && git clean -fd")
                            log({
                                "type": "write_guard_error",
                                "turn": turn,
                                "error": "authorized commit failed; patch reverted",
                                "output": commit.output,
                            })
                            patch_needs_test = False
                            observation = (
                                "error: could not record the applied patch; it was "
                                "reverted. Retry apply_patch.\n" + observation
                            )
                elif kind == "test":
                    usage["test_runs"] += 1
                    if result.returncode == 0:
                        patch_needs_test = False
                        verification_failed = False
                    else:
                        patch_needs_test = True
                        verification_failed = True
                        usage["test_failures"] += 1
                elif kind == "search_symbols" and result.returncode == 0:
                    symbols_searched = True
                    observation = f"Symbol search complete.\n{observation}"
                elif kind == "bash":
                    usage["bash_calls"] += 1
                if kind in {"bash", "test"}:
                    status = run_command("git status --porcelain")
                    dirty = status.returncode == 0 and bool(status.output.strip())
                    if dirty:
                        tracked = any(
                            line and not line.startswith("??")
                            for line in status.output.splitlines()
                        )
                        reverted = write_guard
                        rollback_exit = None
                        if reverted:
                            rollback = run_command(
                                "git reset --hard HEAD && git clean -fd"
                            )
                            rollback_exit = rollback.returncode
                        usage["write_violations"] += 1
                        log({
                            "type": "bash_write_violation",
                            "turn": turn,
                            "kind": kind,
                            "call_id": call["call_id"],
                            "discarded": status.output,
                            "reverted": reverted,
                            "rollback_exit": rollback_exit,
                        })
                        if reverted and (kind == "bash" or tracked):
                            observation += (
                                "\nerror: this command must not modify repository "
                                "files; the changes were discarded. Use apply_patch "
                                "for edits."
                            )
                fields = {
                    "executed": True,
                    "command": command,
                    "exit_code": result.returncode,
                    "timed_out": result.timed_out,
                    "full_output": result.output,
                }
                if kind == "search_symbols":
                    fields["query"] = argument
                record_result(turn, call, observation, **fields)
                print(f"[c1] turn {turn}: {kind} exit={result.returncode} "
                      f"timed_out={result.timed_out}", flush=True)
        except ContextLimitError as error:
            log({"type": "model_error", "turn": usage["model_requests"],
                 "error": "context_length_exceeded", "body": error.body})
            usage["stop_reason"] = "context_limit"
            print("[c1] context limit", flush=True)
        except KeyboardInterrupt:
            log({"type": "interrupted", "turn": usage["model_requests"], "phase": phase})
            usage["stop_reason"] = "interrupted"
            print("[c1] interrupted", flush=True)
        finally:
            usage["total_seconds"] = time.monotonic() - started
            log({"type": "stop", "stop_reason": usage["stop_reason"], "usage": usage})
            _write_json(log_dir / "history.json", history)
            _write_json(log_dir / "agent_usage.json", usage)
    return usage
