"""C2_2: exploratory minimal execution with repository awareness."""
from pathlib import Path

from sweagent.agents import repository_tools as repo
from sweagent.agents.c0_agent import run_minimal


def _initial_prompt(problem_statement: str, environment, limit: int, overview: str | None) -> str:
    return f"""You are fixing a software issue in the repository at {environment.workdir}.

Resolve the issue by modifying the repository. Choose your own approach and any verification you find useful. The repository is prepared: its dependencies are installed and its environment is active. Each bash call starts a fresh Bash shell in that directory; no shell state (working directory, variables, aliases, history) persists between calls. Commands time out after {environment.command_timeout:g} seconds. Command output longer than {limit} characters is truncated in the middle; the full output stays in the runner log. The exit code and timeout status are always reported.

Make exactly one tool invocation per turn.

Tools:
- search_symbols(query): rank Python definitions by symbol or concept and return file:line locations.
- bash(command): run a Bash command in the repository.
- finish(): submit the current working tree and end the task. Call it when you are done, whether or not tests pass.

{repo.map_prompt(overview)}Issue:
{problem_statement}
"""


def run_agent(problem_statement: str, environment, config: dict, log_dir: Path) -> dict:
    return run_minimal(problem_statement, environment, config, log_dir, awareness=True, prompt_builder=_initial_prompt)
