"""C1: repository-aware coding agent with planning and test-driven patching."""
from __future__ import annotations

import base64
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from sweagent.model import ContextLimitError, ResponsesModel, logged_config

CONTINUE = "Continue working on the issue, or call finish when verified."
DEFAULT_MAX_OBSERVATION_CHARS = 20000
DEFAULT_MAX_REPO_MAP_CHARS = 5000

FILE_TYPES = {
    suffix: name
    for name, extensions in {
        "Python": "py pyx pyi", "C": "c h", "C++": "cc cpp cxx hpp hh hxx C H",
        "Java": "java", "Shell": "sh", "Batch": "bat", "PowerShell": "ps1", "CMD": "cmd",
    }.items()
    for suffix in extensions.split()
}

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
        "description": "Rank Python definitions by symbol or concept and return file:line locations.",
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
        "description": "Inspect files, repository state or runtime behavior without editing files.",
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
        "description": (
            "Apply a Git diff. Use @@ alone instead of line numbers for one file with "
            "unique exact context. Standard numbered hunks also work; counts are recalculated."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "patch": {
                    "type": "string",
                    "description": "Example: diff --git a/x b/x\n--- a/x\n+++ b/x\n@@\n context\n-old\n+new\n more context",
                }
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
            "Run regression checks. Use commands that exit nonzero on failure. "
            "Inspect output for exceptions even on exit 0. Bash pipefail is enabled."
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
    result = environment.execute("git ls-files -z")
    if result.returncode != 0:
        raise RuntimeError(
            f"could not build repository map (exit {result.returncode}):\n{result.output}"
        )

    paths = [PurePosixPath(p) for p in result.output.split("\0") if p]
    totals = Counter()
    groups = defaultdict(Counter)
    metadata = []
    for path in paths:
        if len(path.parts) == 1 and path.name.lower().startswith((
            "readme", "pyproject.", "setup.", "tox.", "pytest.", "requirements",
            "conftest.", "makefile", "cmakelists.", "pom.xml", "build.gradle",
        )):
            metadata.append(path.name)
        suffix = path.suffix[1:]
        kind = FILE_TYPES.get(suffix) or FILE_TYPES.get(suffix.lower())
        if not kind:
            continue
        folders = path.parts[:-1]
        group = "/".join(folders[:2]) or "."
        totals[kind] += 1
        groups[group][kind] += 1
        if any(part.lower() in {"test", "tests"} for part in folders):
            groups[group]["in test directories"] += 1

    def describe(counts):
        return ", ".join(f"{name}: {counts[name]}" for name in sorted(counts))

    header = f"Tracked files: {len(paths)}"
    if totals:
        header += "\nCode: " + describe(totals)
    if metadata:
        header += "\nRoot metadata: " + ", ".join(sorted(metadata))[:300]
    if not groups:
        return header[:max(limit, 0)]
    header += "\nCode grouped by directory (up to two levels):"
    def render(rows):
        return "\n".join([header] + [f"{name}/  {describe(rows[name])}" for name in sorted(rows)])

    text = render(groups)
    if len(text) > limit:
        parents = defaultdict(Counter)
        for name, counts in groups.items():
            parents[name.split("/")[0]].update(counts)
        text = render(parents)
    if len(text) > limit:
        marker = "\n... directory detail omitted"
        text = text[:max(0, limit - len(marker))].rsplit("\n", 1)[0] + marker
    return text[:max(0, limit)]


def _initial_prompt(
    problem_statement: str, environment, limit: int, repo_map: str, start_commit: str
) -> str:
    return f"""Fix the issue in {environment.workdir} with a small, maintainable change.
Make exactly one tool invocation per turn.

Use the map, search_symbols and bash to inspect relevant code and tests.
Record a brief plan and run search_symbols before your first patch.
Edit only with apply_patch. If a patch fails, re-read the source and adjust
the diff rather than repeating it. Never weaken tests to make them pass.
After a coherent change, use test to run focused checks and relevant existing
tests. Inspect failures and exceptions, fix the cause and rerun failing checks.
Review the cumulative diff with git diff {start_commit} before finish.

Patches are committed automatically. Repository edits by bash or test are
rolled back. Each command has a fresh shell and a {environment.command_timeout:g}s
timeout. Output is truncated automatically at {limit} characters; avoid piping
tests through tail. Verify the latest changes before submitting.

Repository map:
{repo_map}

Issue:
{problem_statement}
"""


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


def _locate_hunks(patch: str, environment) -> str:
    """Expand bare @@ markers in a single-file diff using unique, exact old lines."""
    header, *hunks = patch.split("\n@@\n")
    if not hunks:
        return patch
    if "\ndiff --git " in patch or "\n@@ " in patch:
        raise ValueError("use bare @@ for all hunks of one file, or use numbered diffs")
    old_path = next((line[4:] for line in header.splitlines() if line.startswith("--- ")), "")
    if old_path == "/dev/null":
        if len(hunks) != 1 or not all(line.startswith("+") for line in hunks[0].splitlines()):
            raise ValueError("use a single additions-only hunk for a new file")
        return patch.replace("\n@@\n", "\n@@ -0,0 +1 @@\n", 1)
    if not old_path.startswith("a/"):
        raise ValueError("include --- a/path and +++ b/path before @@")
    try:
        source = environment.git("show", ":" + old_path[2:]).splitlines()
    except (subprocess.CalledProcessError, UnicodeError) as exc:
        raise ValueError("cannot read the tracked file; check its path") from exc

    parts = [header]
    delta = 0
    for hunk in hunks:
        lines = hunk.splitlines()
        old = [line[1:] for line in lines if line.startswith((" ", "-"))]
        if not old:
            raise ValueError("include unchanged context around the insertion")
        hits = [i for i, line in enumerate(source)
                if line == old[0] and source[i:i + len(old)] == old]
        if len(hits) != 1:
            raise ValueError(f"old lines match {len(hits)} locations; re-read and add unique context")
        start = hits[0] + 1
        new_count = sum(line.startswith((" ", "+")) for line in lines)
        parts.extend([f"@@ -{start},{len(old)} +{start + delta},{new_count} @@", hunk])
        delta += new_count - len(old)
    return "\n".join(parts)


def _patch_command(patch: str, *, located: bool = False) -> str:
    if not patch.endswith("\n"):
        patch += "\n"
    encoded = base64.b64encode(patch.encode("utf-8")).decode("ascii")
    # Git validates the entire patch before writing. Context-free replacements
    # are only allowed after the old text has been located unambiguously.
    flags = "--unidiff-zero " if located else ""
    return f"printf %s {encoded} | base64 -d | git apply --recount {flags}-"


def _commit_id(value: str) -> str:
    if len(value) not in (40, 64) or any(c not in "0123456789abcdef" for c in value):
        raise RuntimeError("cannot identify C1 checkpoint")
    return value


def _workspace_state(run_command):
    result = run_command("git rev-parse HEAD && git status --porcelain")
    if result.returncode != 0 or not result.output.strip():
        raise RuntimeError(f"cannot inspect C1 workspace: {result.output}")
    head, _, status = result.output.partition("\n")
    return _commit_id(head), status


def _restore(run_command, checkpoint):
    result = run_command(f"git reset --hard {checkpoint} && git clean -fd")
    if result.returncode != 0:
        raise RuntimeError(f"cannot restore C1 checkpoint: {result.output}")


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
        "patches_applied": 0,
        "test_runs": 0,
        "test_failures": 0,
        "write_violations": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "peak_context_tokens": 0,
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
            start_commit, status = _workspace_state(run_command)
            if status:
                raise RuntimeError("C1 requires a clean, disposable checkout; existing changes left intact")
            checkpoint = start_commit
            log({"type": "write_guard", "strict": True, "start_commit": start_commit})
            prompt = _initial_prompt(problem_statement, environment, limit, repo_map, start_commit)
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
                usage["peak_context_tokens"] = max(
                    usage["peak_context_tokens"], reported["input_tokens"] + reported["output_tokens"]
                )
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
                    phase = "apply_patch"
                    locate_started = time.monotonic()
                    try:
                        patch = _locate_hunks(argument, environment)
                    except ValueError as exc:
                        record_result(turn, call, f"Patch not applied: {exc}", executed=False)
                        continue
                    finally:
                        usage["command_seconds"] += time.monotonic() - locate_started
                    command = _patch_command(patch, located=patch != argument)
                elif kind == "finish":
                    if not plan:
                        record_result(
                            turn, call,
                            "error: record a plan with the plan tool before finishing",
                            executed=False,
                        )
                        continue
                    if patch_needs_test:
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
                    command = "set -o pipefail\n" + argument if kind == "test" else argument
                    phase = kind

                result = run_command(command)
                observation = _observation(result, limit)
                if kind == "apply_patch":
                    if result.returncode != 0:
                        observation += "\nPatch not applied. Re-read the source and try a smaller diff."
                    else:
                        commit = run_command(
                            "git add -A && git -c user.name=c1-agent "
                            "-c user.email=c1-agent@local commit --quiet -m c1-authorized "
                            "&& git rev-parse HEAD"
                        )
                        if commit.returncode != 0:
                            _restore(run_command, checkpoint)
                            log({
                                "type": "write_guard_error",
                                "turn": turn,
                                "error": "authorized commit failed; patch reverted",
                                "output": commit.output,
                            })
                            observation = "Patch reverted: could not checkpoint changes.\n" + commit.output[:500]
                        else:
                            checkpoint = _commit_id(commit.output.strip().split("\n")[-1])
                            usage["patches_applied"] += 1
                            patch_needs_test = True
                            observation = f"Patch applied at {checkpoint[:12]}.\n{observation}"
                elif kind == "search_symbols" and result.returncode == 0:
                    symbols_searched = True
                    observation = f"Symbol search complete.\n{observation}"
                elif kind == "bash":
                    usage["bash_calls"] += 1
                if kind in {"bash", "test"}:
                    head, status = _workspace_state(run_command)
                    tracked = head != checkpoint or any(
                        not line.startswith("??") for line in status.splitlines()
                    )
                    if tracked or status:
                        _restore(run_command, checkpoint)
                        usage["write_violations"] += 1
                        log({
                            "type": "bash_write_violation",
                            "turn": turn,
                            "kind": kind,
                            "call_id": call["call_id"],
                            "discarded": status,
                            "observed_head": head,
                            "checkpoint": checkpoint,
                            "reverted": True,
                            "rollback_exit": 0,
                        })
                        if kind == "bash" or tracked:
                            observation += (
                                "\nerror: this command must not modify repository "
                                "files; the changes were discarded. Use apply_patch "
                                "for edits."
                            )
                    if kind == "test":
                        usage["test_runs"] += 1
                        patch_needs_test = result.returncode != 0 or result.timed_out or tracked
                        if patch_needs_test:
                            usage["test_failures"] += 1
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
