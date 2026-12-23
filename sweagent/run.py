"""Run one built-in scaffold on a temporary copy of a local Git repository."""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests

from sweagent.envs import capture_patch
from sweagent.envs.local_env import LocalEnv
from sweagent.live import display, live_trajectory
from sweagent.sweep import BUILTINS, write_json


def read_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    for key in ("base_url", "model"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"config requires a nonempty {key}")
    url = urlsplit(config["base_url"])
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise ValueError("use an HTTP(S) base_url without credentials or query parameters")
    if config.get("api_format", "responses") != "responses":
        raise ValueError("only the Responses API is supported")
    timeout = config.setdefault("command_timeout", 60)
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("command_timeout must be a positive number")
    for key in ("max_observation_chars", "max_repo_map_chars"):
        if key in config and (type(config[key]) is not int or config[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    return config


def source_head(repo: Path) -> str:
    if not (repo / ".git").exists():
        raise ValueError("--repo must point to the root of a local Git checkout")
    if any(k in os.environ for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")):
        raise ValueError("unset Git working-tree and index overrides before running")

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=repo, text=True, stderr=subprocess.PIPE,
        ).strip()

    try:
        head = git("rev-parse", "--verify", "HEAD")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise ValueError("tracked changes in --repo; commit them or choose a clean checkout")
        return head
    except subprocess.CalledProcessError as exc:
        raise ValueError("cannot read --repo; check Git access and that HEAD has a commit") from exc


def run_one(scaffold: str, repo: Path, issue: str, config: dict, output: Path) -> int:
    head = source_head(repo)
    if output.resolve().is_relative_to(repo):
        raise ValueError("choose an --output-dir outside the target repository")
    module, name = BUILTINS[scaffold].split(":")
    agent = getattr(importlib.import_module(module), name)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(f"{scaffold.upper()}  /  {display(repo.name)} @ {head[:12]}  /  {display(config['model'])}")
    print(f"Issue: {display(issue, 220)}")
    print(f"Run: {display(str(output), 500)}", flush=True)
    write_json(output / "run.json", {
        "scaffold": scaffold, "model": config["model"], "start_commit": head,
        "environment": "local", "network_disabled": None,
    })

    with tempfile.TemporaryDirectory(prefix="sweagent-") as tmp:
        work = Path(tmp) / "repo"
        # No shared objects, remote, or ignored files from the original checkout.
        subprocess.run(["git", "clone", "--quiet", "--no-local", "--depth=1", "--no-tags", "--origin", "origin",
                        "--", str(repo), str(work)], check=True)
        env = LocalEnv(work, config["command_timeout"])
        try:
            env.git("remote", "remove", "origin")
            if env.git("rev-parse", "HEAD").strip() != head:
                raise RuntimeError("source HEAD changed during preparation; stopping")
            try:
                with live_trajectory(output):
                    usage = agent(issue, env, config, output)
            finally:
                # Include checkpoint commits and untracked edits even on a partial run.
                patch = capture_patch(env, head).encode("utf-8")
                (output / "solution.patch").write_bytes(patch)
                print(f"Patch: solution.patch ({len(patch)} bytes, not applied to source)")
        finally:
            env.close()

    reason = usage["stop_reason"]
    print(f"Stop: {reason}  /  {usage['model_requests']} requests  /  {usage['total_seconds']:.1f}s")
    if reason == "interrupted":
        return 130
    return 0 if reason == "finish" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scaffold", choices=BUILTINS, required=True)
    parser.add_argument("--repo", type=Path, required=True, help="local Git root; only committed HEAD is copied")
    parser.add_argument("--issue", type=Path, required=True, help="UTF-8 issue description file")
    parser.add_argument("--config", type=Path, required=True, help="Responses API JSON configuration")
    parser.add_argument("--output-dir", type=Path,
                        help="new directory outside --repo (default: runs/local/<scaffold>-<timestamp>)")
    parser.add_argument("--allow-local", action="store_true",
                        help="allow unsandboxed agent commands with your filesystem and network access")
    args = parser.parse_args(argv)
    if not sys.platform.startswith("linux"):
        parser.error("local execution requires Linux or WSL")
    if not args.allow_local:
        parser.error("--allow-local required: the temporary clone is NOT a sandbox. "
                     "Commands can access your files and network. Use only trusted inputs.")
    try:
        issue = args.issue.read_text(encoding="utf-8-sig").strip()
        if not issue:
            raise ValueError("--issue must contain a description")
        config = read_config(args.config)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = args.output_dir or Path("runs/local") / f"{args.scaffold}-{timestamp}"
        print("LOCAL: model commands run as your user, without filesystem or network isolation.", flush=True)
        return run_one(args.scaffold, args.repo.resolve(), issue, config, output)
    except KeyboardInterrupt:
        return 130
    except requests.RequestException as exc:
        print(f"Model request failed ({type(exc).__name__}); check the endpoint and configuration.", file=sys.stderr)
    except FileExistsError:
        parser.error("output directory already exists; choose a fresh --output-dir")
    except (ValueError, OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"Run failed: {display(str(exc))}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
