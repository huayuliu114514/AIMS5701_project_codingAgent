"""Show tool activity from a growing trajectory, without printing model reasoning."""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from threading import Event, Thread


def display(value: str, limit: int = 110) -> str:
    """Keep untrusted text to one terminal-safe line."""
    line = " ".join("".join(c if c.isprintable() else " " for c in value).split())
    return line if len(line) <= limit else line[:limit - 3] + "..."


def describe(event: dict) -> str:
    kind = event["type"]
    if kind == "repository_map":
        return f"Map   {display(event['map'])}"
    turn = event.get("turn", 0)
    if kind == "request":
        return f"\n{turn:03}  Requesting model response"
    if kind == "response":
        actions = []
        for call in event["response"]["output"]:
            if call.get("type") != "function_call":
                continue
            try:
                args = json.loads(call.get("arguments", ""))
            except (ValueError, TypeError):
                args = None
            detail = ""
            if isinstance(args, dict):
                detail = args.get("command") or args.get("query") or args.get("patch") or ""
            actions.append(f"     {display(str(call.get('name')))}  {display(str(detail))}".rstrip())
        return "\n".join(actions)
    if kind == "tool_result":
        if not event["executed"]:
            return f"     Rejected {display(str(event['name']))}: {display(event['observation'])}"
        if event["name"] == "plan":
            return "\n".join(f"       {i}. {display(step)}" for i, step in enumerate(event["steps"], 1))
        status = "timeout" if event["timed_out"] else f"exit {event['exit_code']}"
        if event["name"] == "apply_patch":
            return f"     {display(event['observation'].splitlines()[0])}"
        # Keep the test summary rather than the start of a long progress line.
        tail = event["full_output"].rstrip().splitlines()[-1:]
        return f"     {status}  {display(''.join(tail))}".rstrip()
    if kind == "bash_write_violation":
        return "     Unexpected writes rolled back"
    if kind == "continuation":
        return "     No tool call; continuing"
    return ""


@contextmanager
def live_trajectory(output: Path):
    """Follow flushed JSONL records; drain the last events before printing the summary."""
    terminal = sys.stdout
    done = Event()
    path = output / "trajectory.jsonl"
    path.touch(exist_ok=False)

    def follow():
        with path.open("rb") as stream:
            pending = b""
            while True:
                finished = done.is_set()
                line = stream.readline()
                if not line:
                    if finished:
                        return
                    done.wait(0.05)
                    continue
                pending += line
                if not pending.endswith(b"\n"):
                    continue
                try:
                    message = describe(json.loads(pending))
                except (ValueError, KeyError, TypeError, AttributeError, IndexError):
                    message = "     Unrecognized trajectory event"
                pending = b""
                if message:
                    print(message, file=terminal, flush=True)

    thread = Thread(target=follow, name="trajectory-viewer")
    with (output / "console.log").open("x", encoding="utf-8") as log, redirect_stdout(log):
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()
