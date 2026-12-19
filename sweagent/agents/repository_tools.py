"""Identical, optional repository context and retrieval for C1 and C2_2."""
from __future__ import annotations

import base64
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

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

SEARCH_TOOL = {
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
}


def map_prompt(overview: str | None) -> str:
    if overview is None:
        return ""
    return ("You may use search_symbols to locate Python definitions.\n\n"
            f"Repository map:\n{overview}\n\n")


def prepare_map(environment, config: dict, log_dir: Path, usage: dict) -> str:
    started = time.monotonic()
    try:
        overview = repository_map(environment, config.get("max_repo_map_chars", DEFAULT_MAX_REPO_MAP_CHARS))
    finally:
        usage["command_seconds"] += time.monotonic() - started
    (log_dir / "repo_map.txt").write_text(overview + "\n", encoding="utf-8")
    return overview


def search_action(arguments: dict):
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return None, "error: search_symbols requires a non-empty string 'query'"
    return ("search_symbols", query), None


def repository_map(environment, limit: int) -> str:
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


def search_command(query: str) -> str:
    script = base64.b64encode(SYMBOL_SEARCH_SCRIPT.encode("utf-8")).decode("ascii")
    encoded_query = base64.b64encode(query.encode("utf-8")).decode("ascii")
    return (
        "python -c \"import base64; "
        f"exec(compile(base64.b64decode('{script}'), '<symbol-search>', 'exec'))\" "
        f"{encoded_query}"
    )
