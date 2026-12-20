"""C2: structured execution without automatic maps or symbol retrieval."""
from pathlib import Path

from sweagent.agents.c1_agent import run_structured


def _initial_prompt(
    problem_statement: str, environment, limit: int, repo_map: str | None, start_commit: str
) -> str:
    return f"""Fix the issue in {environment.workdir} with a small, maintainable change.

Issue:
{problem_statement}

Inspect relevant code and tests. Record a brief plan before your first patch. Edit only with apply_patch. If a patch fails, re-read the source and adjust the diff rather than repeating it. Never weaken tests to make them pass. After a coherent change, use test to run focused checks and relevant existing tests. Inspect failures and exceptions, fix the cause and rerun failing checks. Review the cumulative diff with git diff {start_commit} before submitting.

Patches are committed automatically. Repository edits by bash or test are rolled back. Each command has a fresh shell and a {environment.command_timeout:g}s timeout. Output is truncated automatically at {limit} characters; avoid piping tests through tail. Verify the latest changes before submitting.

Make exactly one tool invocation per turn.

Tools:
- plan(steps): record a short, ordered plan before making code changes.
- bash(command): inspect files, repository state or runtime behavior without editing files.
- apply_patch(patch): apply a Git diff and checkpoint the change.
- test(command): run regression checks and inspect the output for failures.
- finish(): submit the current working tree after verifying the latest patch.
"""


def run_agent(problem_statement: str, environment, config: dict, log_dir: Path) -> dict:
    return run_structured(problem_statement, environment, config, log_dir, awareness=False, prompt_builder=_initial_prompt)
