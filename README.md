# Repository Maintenance Agent for Small Coding Models

Give a coding model a Python repository and an issue description. The agent
investigates the code, edits a working copy and produces a Git patch. Four
scaffolds combine two execution styles with or without repository assistance.

| Config | Scaffold | What it adds |
|--------|----------|--------------|
| **C0** | baseline | minimal, bash-only, linear history |
| **C1** | full agent | repo map, symbol retrieval, planning, incremental patching, test-driven recovery |
| **C2** | no-map | C1 minus automatic repository maps and symbol rankings |
| **C2_2** | awareness only | C0 plus the same map and optional symbol retrieval as C1 |

Choose the entry point for your task:

- **`python -m sweagent.run`** — one issue in a local Git repository, with a live
  tool trace and a patch for review. Added after the study; no Docker or
  benchmark data required at runtime.
- **`python -m sweagent.sweep`** — the benchmark runner and official grading
  integration used in the study. The two commands share the same agent loops.

## Setup

Use Linux or an Ubuntu terminal in WSL, with Git, Bash and Python 3.11.
From the project root, activate a Python environment and install the package:

```bash
python3.11 -m venv env
source env/bin/activate
python -m pip install -e '.[dev]'
cp -n configs/c0.example.json configs/paired.local.json
```

Edit the private copy with the base URL of an OpenAI Responses-compatible
service (typically ending in `/v1`), model ID, reasoning effort and optional
`api_key`. Use a reachable endpoint you trust with the issue, code and tool
outputs. All four scaffolds use the same configuration format. Do not commit
private configuration or run artifacts.

## Run one local issue

**Local mode is not a sandbox.** `--allow-local` authorizes model-generated
Bash commands with your user permissions, network access and inherited
environment. A temporary clone keeps routine edits off the source checkout;
it cannot prevent access to other files or the original repository. Only use
trusted inputs in a disposable, low-privilege environment without unrelated
secrets. In WSL this includes considering access to mounted Windows drives.

Prepare a local Git checkout with a commit, a UTF-8 text file describing the
issue and an environment with the target project's required tools already
available. Use the repository **root**, not its `.git` directory. For example,
with a sibling repository and issue file:

```bash
python -m sweagent.run --scaffold c1 \
  --repo ../mini-ledger --issue ../issue.txt \
  --config configs/paired.local.json --allow-local \
  --output-dir runs/local/example-01
```

Replace `c1` with `c0`, `c2` or `c2_2` to change scaffold. Use a new output
directory outside the target on every invocation, or omit `--output-dir` for
`runs/local/<scaffold>-<UTC timestamp>` under the current directory.

1. The runner checks for staged or unstaged tracked changes and refuses a dirty
   checkout. It makes a fresh, shallow clone of committed `HEAD`, without a
   remote. Untracked files, ignored files, submodule contents and local virtual
   environments are not copied. No dependencies are installed automatically.
2. The terminal shows live requests, tool calls, plan steps, abbreviated output
   and refusals. The agent's normal console messages go to `console.log`.
3. The runner saves the cumulative diff as `solution.patch` and removes the
   temporary clone. It does not apply the patch to your original checkout.
   Review the diff, including any test changes, before applying it yourself:

   ```bash
   git -C ../mini-ledger apply --check "$PWD/runs/local/example-01/solution.patch"
   ```

The check above tests **applicability**, not correctness. `finish` (exit 0)
means the agent stopped normally, not that a patch is nonempty or solves the
issue. A context limit or runtime error returns a nonzero status; Ctrl+C
returns 130. The runner attempts to save partial work on these stops. No
official grading takes place. The command timeout is not a task deadline.

`run.json` records the scaffold, model and starting commit. `trajectory.jsonl`,
`history.json` and `agent_usage.json` contain the detailed execution record;
`repo_map.txt` and `plan.json` appear when applicable. Logs may include source
code, command output and model responses. Treat them as private.

## Completed evaluation

The study compared official resolution, overlap, observed tool behavior and
cost on **20 matched SWE-bench Verified issues from seven Python repositories**.
The original proposal named C0, C1 and C2. After seeing those cohorts and
before collecting C2_2, we expanded the primary comparison to all four cells.

| Execution | Without repository assistance | With map and optional search |
|---|---:|---:|
| Minimal | C0: 7/20 (35%) | C2_2: 5/20 (25%) |
| Structured | C2: 6/20 (30%) | C1: 7/20 (35%) |

All four evaluations and official grading are complete. Of 80 retained
attempts, one C0 attempt had no submission and one C1 submission was empty.
Both remain in the denominator. C0 and C1 shared five successes. C1 used
23.5% less total agent time than C0 despite generating 2.5% more tokens.
All seven symbol search requests accompanied Bash calls and were rejected
under the one-call rule; no retrieved definitions reached the model.

These are descriptive results, not full-benchmark scores: one quantized
Qwen4-35B-A3B model, high reasoning effort, 131,072-token context, fixed order,
one retained attempt per issue and scaffold. Some issues had prior development
or canceled-run exposure. C0 was retained across a prompt refactor after input
and tool equivalence checks; earlier structured prompt runs were excluded.
The local single-issue CLI did not produce these results.

## Benchmark runs and grading

For the benchmark, Docker must be running: the evaluator pulls
`swebench/sweb.eval.x86_64.*` images (~2–3 GB each) and runs the hidden tests
inside them. Agents can use these prepared containers or local Linux checkouts.

**Docker agent commands run offline.** All scaffolds use fresh task containers
with only loopback networking. The runner verifies isolation before calling the
agent and records `network_disabled: true` in each task's `environment.json`.
Docker can still pull missing images, and the host can contact the model server.
The separate official `grade` command retains its own dataset and image access.
Dependencies and test data needed by agent commands must already be available
in the image. `--environment local` does not enforce isolation (recorded as
`null`); use Docker for offline comparisons.

Use a fresh run ID for each attempt. For example, to run the two ablations
separately on the same issue:

```bash
python -m sweagent.sweep run --scaffold c2 --run-id c2-smoke \
  --config configs/paired.local.json --instance-ids astropy__astropy-14369

python -m sweagent.sweep run --scaffold c2_2 --run-id c2_2-smoke \
  --config configs/paired.local.json --instance-ids astropy__astropy-14369

python -m sweagent.sweep grade --run-id grade-c2-smoke \
  --predictions runs/c2-smoke/predictions.jsonl --instance-ids astropy__astropy-14369
```

`--scaffold` selects the implementation as well as the label: `c0` (default),
`c1`, `c2` or `c2_2`. Explicit `--agent module:function` remains supported.
If both are supplied for a built-in agent, the names must agree. Omitting
`--instance-ids` selects the full frozen dataset. Grade each run separately.

## Pipeline

```
HuggingFace (SWE-bench Verified, 500 instances)
      │  load_verified()
      ▼
list[Task] (500)          all instances, each with its source-file list
      │  select()           size filter → stratification → per-repo cap
      ▼
list[Task] (20)           the frozen experiment set
      │  save()
      ▼
data/tasks.jsonl          committed: the record of what a result was measured on
      │
      ▼
   [agent]  ──→  predictions.jsonl  ──→  swebench.harness.run_evaluation
```

## Layout

```
sweagent/
  run.py               one local issue in a disposable Linux checkout
  live.py              terminal view of flushed tool events
  dataset.py           task selection and the files/repos filter
  sweep.py             agent runner and official grading integration
  model.py             shared Responses-compatible model client
  agents/c0_agent.py   model-directed baseline with bash and finish tools
  agents/c1_agent.py   repository map, symbol retrieval, planning, and test-driven patches
  agents/c2_agent.py   C1 execution loop without repository awareness
  agents/c2_2_agent.py C0 execution loop with repository awareness
  agents/repository_tools.py   shared map and Python symbol search
  envs/                local Linux and prepared-container execution
tests/
  test_run.py          local CLI, disposable clones, live activity and partial patches
  test_dataset.py      the selection rules, checked on diffs rather than the network
  test_sweep.py        runner, patch capture, and grading integration
  test_c0.py           baseline conversation and tool behavior
  test_c1.py           repository map, planning, patch, and recovery behavior
  test_ablations.py    tool availability, enforcement, patch capture, and run labels
data/
  tasks.jsonl          the 20 evaluation instances
```

## Design notes

**Patches are diffed against the workspace's starting HEAD.** For a single
local issue this is the user's chosen commit. For benchmark images it can
differ from the upstream `base_commit` because of environment adaptations.
Capturing the starting commit includes agent checkpoints in the final diff.

**All four scaffolds use one Responses API client.** Use the same configuration
and server settings for each scaffold when comparing runs.

**Benchmark selection is stratified by source-file count.** The frozen set
contains six two-file, ten three-file and four four-file reference fixes.
These counts describe the reference fixes, not the agents' edits.

**C1 and C2_2 share the same automatic overview and optional search.** The overview counts tracked
Python, C (`.c`, `.h`), C++, Java, Shell (`.sh`), Batch (`.bat`), PowerShell
(`.ps1`) and CMD (`.cmd`) files, omitting absent types. It groups paths up to
two levels deep and marks files in test directories. Symbol lookup remains
Python-specific. Unlike the earlier C1 pilot, neither aware variant requires
the model to invoke search. Measure actual use from `symbol_searches` and the
trajectory. C0 and C2 neither compute the map nor expose the search tool.
All variants can inspect the repository with Bash.

**C1 and C2 require a plan before patching.** Both accept ordinary Git diffs
or a single-file shorthand. In the latter,
write `@@` instead of a numbered hunk header. The old lines (context and
removals) must match exactly once. Include more context if ambiguous. Git
recounts hunk lengths and validates the patch in both formats.

```diff
diff --git a/example.py b/example.py
--- a/example.py
+++ b/example.py
@@
 def increment(n):
-    return n
+    return n + 1
```

**Use clean, disposable workspaces.** C1 and C2 refuse a dirty starting tree and
commit each accepted patch as a checkpoint. After `bash` or `test`, they check
HEAD and Git status and roll back unexpected changes with `git reset --hard`
and `git clean -fd`. This is workflow enforcement, not a sandbox. Review all
changes with `git diff <starting-commit>`. C0 and C2_2 allow edits and tests
through Bash, with no checkpointing, planning or verification gate. Their
`finish()` submits unconditionally, including after a failed command.

**Measure resource use without an overall budget.** All variants log requests,
token usage, command results and elapsed time without a task-level token, turn
or time limit. C1 and C2 record applied patches and require a successful test
after the latest change. Their `test` tool uses Bash `pipefail` to propagate
pipeline failures. Exit status alone cannot detect a test runner that reports
errors but exits successfully. Only the official grader determines resolution.

**`Task` deliberately omits the gold patch and the FAIL_TO_PASS / PASS_TO_PASS
lists.** They are the answer. The official harness loads them itself at grading
time, keyed by `instance_id`.

## Running the tests

```bash
python -m pytest tests/ -q
```

Tests use scripted model responses and temporary repositories. Docker
integration checks are opt-in with `RUN_DOCKER_TESTS=1` and require a
working Docker service and the prepared task image.

## License

MIT — see [LICENSE](LICENSE).
