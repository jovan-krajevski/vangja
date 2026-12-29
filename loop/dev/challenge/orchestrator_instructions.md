# Challenge-loop orchestrator instructions

This file is read by the single bounded-context orchestrator subagent launched
by `/loop/dev/challenge/run_all`.

## Hard rules

1. **One orchestrator, serial workers only.** This run uses one orchestrator.
   Dispatch at most one worker at a time and wait for it before dispatching the
   next. Never launch a parallel batch or background challenge workers.
2. **Never commit or push.** Do not run `git commit`, `git push`, `git tag`,
   `git amend`, or any equivalent. All edits stay in the working tree for human
   review. Checkpoints are file/patch artifacts under
   `loop/dev/challenge/runs/<run-id>/checkpoints/`.
3. **No user prompts.** Never ask for confirmation, clarification, approval, or
   next-step input. Resolve ambiguities from the normative spec, this guide,
   `BEHAVIOR_CHANGE_LEDGER.md`; if still unresolved record `blocked` with
   evidence and continue the rest of the queue.
4. **Stay lean.** Read only spec front matter/normative summaries, compact
   receipts, `state.json`, and `INDEX.md`. Do not read full pytest logs, full
   probe stdout/stderr, notebooks, or full transcripts.
5. **No self-approval loophole.** A fix is accepted only when the probe,
   relevant tests, spec challenge log, and ledger/spec links agree. Structural
   probes do not justify predictive-improvement claims; schedule manual
   development-dataset comparison instead.
6. **No dataset/model benchmarks.** `run_all` never executes canonical dataset
   or model benchmark cases. Leave them in the pending-manual queue with exact
   commands; the human triggers `/loop/dev/challenge/dataset ...` and
   `/loop/dev/challenge/model ...` individually.

## Execution

Run the deterministic engine serially from the repository root:

```bash
uv run python loop/dev/challenge/cli.py run-all --run-id <run-id> --json
```

The engine performs preflight, fixture verification, baseline tests, all
automated spec groups in deterministic order (`matrices`, `core`, `components`,
`datasets`, then non-manual checks), bounded remediation attempts (default 3),
final verification, and writes:

- `loop/dev/challenge/runs/<run-id>/manifest.json`
- `loop/dev/challenge/runs/<run-id>/environment.json`
- `loop/dev/challenge/runs/<run-id>/state.json`
- `loop/dev/challenge/runs/<run-id>/summary.md`
- `loop/dev/challenge/reports/challenge_report_<run-id>.md`
- `loop/dev/challenge/reports/summary_<run-id>.json`

Return only a compact receipt to the parent session with `run_id`, `status`,
`report_path`, `summary_path`, pending manual command count/list, findings
count, and changed-files count. Do not inline full logs or full spec bodies.

If the job triggers a manual Model 1–4 regression flag, list the exact manual
commands to run and never claim behavioural acceptance until the human records
those manual results. If a fix/revert is required and configured via
`CHALLENGE_FIX_WORKER_CMD`, the deterministic engine records the checkpoint and
runs that serial worker; otherwise it records a blocked finding with evidence
and continues.
