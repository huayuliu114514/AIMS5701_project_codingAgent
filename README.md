# Agent Scaffolding Study

Comparing agent scaffoldings for small coding models on repository maintenance
tasks — three scaffolds, one model, shared execution settings.

| Config | Scaffold | What it adds |
|--------|----------|--------------|
| **C0** | baseline | minimal, bash-only, linear history |
| **C1** | full agent | repo map, symbol retrieval, planning, incremental patching, test-driven recovery |
| **C2** | no-map | C1 minus automatic repository maps and symbol rankings |

**RQ1** — under the same model and resource limits, how does model performance
vary across differently designed scaffolds?
**RQ2** — how does scaffolding affect resolution, reasoning, and inference cost?

Measurement is taken from the official SWE-bench harness rather than
reimplemented, so resolution numbers stay comparable with published results.

## Status

Early. The runner, official grading integration, C0 baseline, and C1 scaffold
are implemented; C2 is not yet built.

- [x] Task selection with the proposal's filter (2–4 non-test source files, ≥3 repos)
- [x] Sequential runner and prediction recording
- [x] Verify official grading on one instance (gold patch resolves)
- [x] C0 baseline scaffold (benchmark evaluation pending)
- [x] Repository mapping + symbol retrieval (C1)
- [x] Planning, incremental patching, test-driven recovery (C1)
- [ ] C2 without automatic repository maps and symbol rankings
- [ ] Full 20-task run across C0 / C1 / C2

## Setup

```bash
conda create -y -p ./env python=3.11
./env/bin/pip install -e ".[dev]"
```

`swebench` needs Python ≥3.10. Docker must be running: the evaluator pulls
`swebench/sweb.eval.x86_64.*` images (~2–3 GB each) and runs the hidden tests
inside them. Agents can use these prepared containers or local Linux checkouts.
C0 calls an OpenAI Responses-compatible endpoint by default; start from
`configs/c0.example.json` and use `python -m sweagent.sweep run --help` for options.
For the official DeepSeek Chat Completions API, set `api_format` to
`chat_completions`; the client converts C0's Responses-style history and tools.
Use a private config file rather than committing an API key:

```json
{
  "base_url": "https://api.deepseek.com",
  "model": "deepseek-flash",
  "api_key": "your-deepseek-api-key",
  "api_format": "responses",
  "reasoning_effort": "none"
}
```

Save it as `configs/c0.deepseek.local.json` (ignored by Git), then run one
prepared task as a smoke test:

```bash
python -m sweagent.sweep run --run-id deepseek-smoke \
  --config configs/c0.deepseek.local.json \
  --instance-ids astropy__astropy-14369 --environment docker
```

Docker must be running; the first run may download the task image. Use a model
ID enabled for your DeepSeek account.

Run C1 with the same model configuration and selected task to compare scaffolds:

```bash
python -m sweagent.sweep run --run-id c1-smoke \
  --agent sweagent.agents.c1_agent:run_agent --scaffold c1 \
  --config configs/c0.deepseek.local.json \
  --instance-ids astropy__astropy-14369 --environment docker
```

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
  envs/                local Linux and prepared-container execution
tests/
  test_dataset.py      the selection rules, checked on diffs rather than the network
  test_sweep.py        runner, patch capture, and grading integration
  test_c0.py           baseline conversation and tool behavior
  test_c1.py           repository map, planning, patch, and recovery behavior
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

**C1 maps directories before searching symbols.** Its overview counts tracked
Python, C (`.c`, `.h`), C++, Java, Shell (`.sh`), Batch (`.bat`), PowerShell
(`.ps1`) and CMD (`.cmd`) files, omitting absent types. It groups paths up to
two levels deep and marks files in test directories. Symbol lookup remains
Python-specific. A plan and a completed search are required before patching.

**C1 accepts ordinary Git diffs or a single-file shorthand.** In the latter,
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

**Use clean, disposable workspaces.** C1 refuses a dirty starting tree and
commits each accepted patch as a checkpoint. After `bash` or `test`, it checks
HEAD and Git status and rolls back unexpected changes with `git reset --hard`
and `git clean -fd`. This is workflow enforcement, not a sandbox. Review all
changes with `git diff <starting-commit>`. C0 remains Bash-only.

**Measure resource use without an overall budget.** Both agents log requests,
token usage, command results and elapsed time without a task-level token, turn
or time limit. C1 also records applied patches and peak reported tokens in a
single response (input plus output). `test` uses Bash `pipefail` to propagate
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
