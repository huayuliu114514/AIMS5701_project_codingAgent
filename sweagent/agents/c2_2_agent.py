"""C2_2: exploratory minimal execution with repository awareness."""
from pathlib import Path

from sweagent.agents.c0_agent import run_minimal


def run_agent(problem_statement: str, environment, config: dict, log_dir: Path) -> dict:
    return run_minimal(problem_statement, environment, config, log_dir, awareness=True)
