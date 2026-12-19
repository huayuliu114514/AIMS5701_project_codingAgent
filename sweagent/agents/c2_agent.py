"""C2: structured execution without automatic maps or symbol retrieval."""
from pathlib import Path

from sweagent.agents.c1_agent import run_structured


def run_agent(problem_statement: str, environment, config: dict, log_dir: Path) -> dict:
    return run_structured(problem_statement, environment, config, log_dir, awareness=False)
