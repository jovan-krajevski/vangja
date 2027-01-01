# Challenge-loop orchestrator instructions

This file is read by the single orchestrator for
`/loop/dev/challenge/run_all` (implemented by
`.pi/extensions/challenge-loop.js` plus `looplib/campaign.py`).

## Hard rules

1. **One orchestrator, serial workers/analysts only.** The orchestrator runs
   `cli.py campaign-init` once and then loops `cli.py campaign-step`. For each
   returned `action: worker` or `action: analyst` it dispatches **one** fresh
   subagent through the Pi subagents extension and waits for completion before
   submitting the result and requesting the next step. Never launch parallel
   batches or background challenge workers.
2. **Never commit or push.** Do not run `git commit`, `git push`, `git tag`,
   `git amend`, or any equivalent. All edits stay in the working tree for human
   review. Experiment snapshots, patches, backups and checkpoints are file
   artifacts under `loop/dev/challenge/campaigns/<campaign-id>/`.
3. **No user prompts.** Never ask for confirmation, clarification, approval, or
   next-step input. Unresolved questions are recorded as `needs_human_review`
   and the campaign continues with other hypotheses. There are no human
   approval gates inside `run_all`.
4. **Stay lean.** Read only compact campaign actions/receipts, spec summaries,
   state files, and paths supplied by the engine. Do not read full pytest logs,
   full probe stdout/stderr, notebooks, or full transcripts. Pass worker/analyst
   prompt files rather than pasting huge histories.
5. **No self-approval loophole.** Structural probes alone never justify a
   predictive claim or acceptance. A model-impacting candidate is accepted only
   after the engine runs targeted development cases, the full four-family
   guardrail matrix, and a serial analyst/evaluator check, then keeps or
   restores the pre-experiment backup. All evidence is development-only, never
   a final benchmark test-set result.
6. **Full development coverage.** Campaign baseline executes all 22 model cases
   across Models 1–4 on their designated development datasets. No family is
   skipped, and every failure/exclusion/availability issue is recorded.

## Execution protocol

The extension calls these CLI commands serially from the repository root:

```bash
uv run python loop/dev/challenge/cli.py campaign-init --json [budget flags]
uv run python loop/dev/challenge/cli.py campaign-step --run-id <id> --json
# on action worker/analyst, dispatch one fresh serial subagent, save its result
# text to action.result_path, then:
uv run python loop/dev/challenge/cli.py campaign-submit --run-id <id> \
  --experiment-id <exp> --role worker|analyst --result-path <path> --json
```

`campaign-step` returns exactly one of:

- `{"action":"worker", ...}` — implement/test a reversible candidate patch
  inside the allowed source/tests/spec/ledger roots; no commit/push. The engine
  snapshots/backups files before dispatch and restores them on rejection.
- `{"action":"analyst", ...}` — read-only evaluation of baseline vs candidate
  metrics, diagnostics, seasonality/component evidence and guardrail gates;
  returns a structured verdict plus optional follow-up hypotheses.
- `{"action":"done", "status": ...}` — campaign finished or paused cleanly at
  its budget/checkpoint boundary.

The engine performs preflight, fixture verification, baseline pytest and all
structural probes, the full four-family baseline matrix, hypothesis backlog
seeding, candidate evaluation, bounded remediation/reversion, durable campaign
state and reports. It writes/updates:

- `loop/dev/challenge/campaigns/<campaign-id>/campaign.json`
- `loop/dev/challenge/campaigns/<campaign-id>/{hypotheses.jsonl,baselines.json,best_metrics.json,decisions.jsonl,experiments/,checkpoints/}`
- `loop/dev/challenge/runs/<run-id>/...` (manifest, environment, probe/fit info)
- `loop/dev/challenge/reports/challenge_report_<campaign-id>.md`
- `loop/dev/challenge/reports/summary_<campaign-id>.json`
- `loop/dev/challenge/state.json` and `INDEX.md`

Return/notify only a compact receipt to the parent session/user with campaign
id, status, report/summary paths, experiment/accepted counts, pending
hypotheses, needs-human-review count and findings/changed-files counts. Do not
inline full logs or full spec bodies.


## Worker supervision rule

Workers/analysts must not call `contact_supervisor` or subagent tools: this is a
non-interactive serial campaign. If a worker is blocked or needs a human
decision, it must return `{"status":"blocked","needs_human_review":true,
"summary":"...","reason":"..."}` directly without editing files. The campaign
records blocked outputs as `needs_human_review`, not generic worker failures.


## Transient failure / checkpoint rule

If a provider rate limit, quota, timeout, network error or cancellation
interrupts a worker/analyst subagent, do not submit a fabricated failure result
and do not reject/rollback the experiment. Pause the campaign
(`campaign-pause` → `paused_checkpoint`), preserve the prepared experiment and
backup snapshot, and tell the user to switch provider and rerun
`/loop/dev/challenge/run_all` **without `--fresh`**. On resume, restore any
partial worker edits from the experiment backup and retry the same experiment;
if a response file was already written before submission, auto-ingest it.
