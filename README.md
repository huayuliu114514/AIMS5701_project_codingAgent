# Agent Scaffolding Study

The proposed study compares C0, C1 and C2 on repository maintenance tasks
using one model and shared execution settings. C2_2 is a separate exploratory
comparison, not a replacement for the proposed no-map C2.

| Config | Scaffold | What it adds |
|--------|----------|--------------|
| **C0** | baseline | minimal, bash-only, linear history |
| **C1** | full agent | repo map, symbol retrieval, planning, incremental patching, test-driven recovery |
| **C2** | no-map | C1 minus automatic repository maps and symbol rankings |
| **C2_2** | awareness only (exploratory) | C0 plus the same map and optional symbol retrieval as C1 |

**RQ1** — under the same model and resource limits, how does model performance
vary across differently designed scaffolds?
**RQ2** — how does scaffolding affect resolution, reasoning, and inference cost?

Measurement is taken from the official SWE-bench harness rather than
reimplemented, so resolution numbers stay comparable with published results.

## Status

The runner, official grading integration and scaffold implementations are available.

- [x] Task selection with the proposal's filter (2–4 non-test source files, ≥3 repos)
- [x] Sequential runner and prediction recording
- [x] Verify official grading on one instance (gold patch resolves)
- [x] C0 baseline scaffold (benchmark evaluation pending)
- [x] Repository mapping + symbol retrieval (C1)
- [x] Planning, incremental patching, test-driven recovery (C1)
- [x] C2 without automatic repository maps and symbol rankings
- [x] C2_2 for the complementary exploratory comparison
- [ ] Full 20-task run across C0 / C1 / C2

## Setup

```bash
conda create -y -p ./env python=3.11
./env/bin/pip install -e ".[dev]"
```

`swebench` needs Python ≥3.10. Docker must be running: the evaluator pulls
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

All variants use the same OpenAI Responses-compatible client. Copy
`configs/c0.example.json` to `configs/paired.local.json` (Git-ignored), then
set the base URL, model, supported reasoning effort and API key if required.
Use a fresh run ID for each attempt. For example, to run the two ablations
separately on the same issue:

```bash
python -m sweagent.sweep run --scaffold c2 --run-id c2-smoke \
  --config configs/paired.local.json --instance-ids astropy__astropy-14369

python -m sweagent.sweep run --scaffold c2_2 --run-id c2_2-smoke \
  --config configs/paired.local.json --instance-ids astropy__astropy-14369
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
  test_dataset.py      the selection rules, checked on diffs rather than the network
  test_sweep.py        runner, patch capture, and grading integration
  test_c0.py           baseline conversation and tool behavior
  test_c1.py           repository map, planning, patch, and recovery behavior
  test_ablations.py    tool availability, enforcement, patch capture, and run labels
data/
  tasks.jsonl          the 20 evaluation instances
```

## Design notes

**Patches are diffed against the workspace's starting HEAD.** Local checkouts
start at the instance's `base_commit`. Image-based workspaces can include
additional environment adaptations, so their marker HEAD is the correct base.
The runner records the starting commit before invoking the agent, ensuring
that any commits the agent makes are also included in the submitted patch.

**The model layer is a boundary the scaffolds call through**, configured in one
place, so RQ1 (same model, different scaffold) holds by construction rather than
by discipline.

**Task selection is stratified by source-file count.** Sorting by size alone
returns almost exclusively two-file tasks, which clusters everything at the easy
end and compresses the differences between scaffolds — the exact quantity the
study exists to measure.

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
HEAD and Git status and rolls back unexpected changes with `git reset --hard`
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
./env/bin/python -m pytest tests/ -q
```

## License

MIT — see [LICENSE](LICENSE).
