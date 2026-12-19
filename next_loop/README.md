# next_loop — autonomous multi-dataset Vangja benchmark loop

This is the lightweight, task-based, no-human-gate loop defined by `NEW_LOOP.MD` and the scientific design in `paired_time_series.md`. It is intentionally separate from the finished old loop under `.pi/state` and the old `fixed_case_studies/*` studies; do not use the old ledger, gates, waivers, audit reseals, or worktree machinery for it.

## Quick start

Prerequisites: `uv sync --extra test --extra datasets --extra reproducibility` (statsmodels/matplotlib/etc. for the baselines) and a working authenticated `pi` CLI using the repository/default model settings. Run from the repository root.

```bash
# Inspect the queue/status without running any agent
uv run python -m next_loop.tasks list
uv run python -m next_loop.status show
uv run python -m next_loop.run_loop --dry-run

# Run the whole loop autonomously until every task is done/rejected/blocked
uv run python -m next_loop.run_loop
```

The driver can run in the foreground (recommended inside tmux/screen) or detached:

```bash
mkdir -p next_loop/logs
nohup uv run python -m next_loop.run_loop >> next_loop/logs/driver.out 2>&1 &
```

To see the live status bar, open/restart `pi` in the repository (or run `/reload` in an existing pi session) so `.pi/extensions/dataset-status/index.ts` is auto-discovered; it polls `next_loop/STATUS.json` every 5 s. Start the driver in another terminal/tmux pane.

Useful flags:

- `--max-steps N` — run at most N task attempts this invocation, then exit (checkpoint is on disk).
- `--retry-blocked` — requeue tasks previously marked `blocked` and try them again.
- `--attempt-timeout-minutes M` — optional per-worker wall timeout (default 0 = unbounded; useful as a safety watchdog).
- `--model`, `--thinking` — optional pi model/thinking override (otherwise the project/pi defaults are used).
- `--dry-run` — show the next task without contacting pi.

The driver holds `next_loop/.driver.lock`; never run two drivers against the same checkout. It runs one fresh `pi --print` worker per task, sequentially, with `--approve --no-extensions --no-mcp` so the old loop's guards/ledger/orchestrator are not loaded. Workers inherit this repository and `NEW_LOOP.MD`; each gets its task brief and must terminalize it using the task CLI below. Transient failures are retried up to each task's `max_attempts`; exhausted tasks become `blocked` (visible as `left`), and the driver continues with the queue/final paper task.

## Mandatory pre-fit design approval (NO EXPERIMENTS)

Before any dataset experiment or fit, the queue runs `D01_design_proposals` (after `T00_protocol_freeze`). It writes one domain-reasoned model/prior proposal per dataset to `next_loop/design/<slug>_DESIGN.md` plus `next_loop/design/DESIGN_SUMMARY.md` and then stops. **The human must inspect and approve the exact design files before any evaluation task can run**:

```bash
uv run python -m next_loop.design status
uv run python -m next_loop.design approve --note "Reviewed and approved the model/prior designs"
# optional: revoke approval (also automatic if a design file changes)
uv run python -m next_loop.design revoke
```

The driver refuses to claim any `requires_design_approval` task (all T01–T08 evaluation tasks) until `next_loop/design/APPROVAL.json` exists and its SHA-256 hashes match the current design documents. Editing a design file invalidates the approval. This is the only human gate; after approval the loop runs autonomously. The prior-first-run OPSD/Melbourne results were discarded and the workspace restored to a clean slate (see `DECISIONS.md`).

## Task queue and helper commands

- `next_loop/tasks.json` is the single queue: `T00_protocol_freeze`, eight Tier A dataset tasks (`T01_opsd_load` … `T08_camels_streamflow`), and `T09_finalize_papers`.
- `next_loop/tasks/<task_id>.md` contains the self-contained brief assigned to each worker.
- Dataset tasks depend on `T00_protocol_freeze`; `T09_finalize_papers` depends on every dataset task reaching a terminal state (`done/rejected/blocked`).

Worker/operator commands:

```bash
uv run python -m next_loop.tasks list
uv run python -m next_loop.tasks next
uv run python -m next_loop.tasks complete T01_opsd_load --summary "..." --win yes   # --win no for tie/loss
uv run python -m next_loop.tasks reject T03_epa_ozone --reason "..."
uv run python -m next_loop.tasks block T04_eurostat_mortality --reason "..."      # genuine blocker only
uv run python -m next_loop.tasks reset-active                                        # recover interrupted active task
uv run python -m next_loop.tasks retry-blocked
uv run python -m next_loop.tasks add-dataset --id T10_... --dataset-id B1_... --slug ... --title "..." --brief next_loop/tasks/T10_....md
```

`complete` validates the task's `required_outputs` before marking it done. A dataset only counts as `done` after its accepted study folder, loader/tests, Bayesian workflow, summary, and report exist. `reject` records the reason in `next_loop/rejections.csv` and `next_loop/rejections/<task_id>.json`, with no Vangja fit required for a fit-free rejection. The suitability gate helper is:

```bash
uv run python -m next_loop.gate check next_loop/results/<slug>/screening.json
```

See `next_loop/protocol/PROTOCOL.md` (created by T00) for the frozen gate/thresholds/configs. Every accepted dataset must be reported in the paper at the same standard as smart-home/stocks; paper edits stay local-only (`paper/**` is gitignored). The paper **AI-use statement must state that AI/LLM tools were used only to run the experiments (the methodology), while the key ideas behind Vangja and transfer learning in the Bayesian setting are human-made**.

## Status bar

`next_loop.tasks` always syncs `next_loop/STATUS.json`. The pi extension `.pi/extensions/dataset-status/index.ts` displays the line:

```
DATASETS done=<done>/<total> · wins=<vangja_wins> · rejected=<rejected> · left=<left>
```

where `done` = accepted datasets evaluated/reported, `rejected` = permanently rejected/deferred datasets, `left = total - done - rejected` (queued/active/blocked), and `vangja_wins` = done datasets where the pre-registered headline Vangja transfer arm's dataset-level median Relative MAE is strictly lower than the strongest baseline on identical eligible units/origins. `next_loop/STATUS.json` can always be inspected with `uv run python -m next_loop.status show --json`.

## Principal files

- `next_loop/tasks.json`, `next_loop/tasks/` — task queue and briefs (one dataset per task; sequential).
- `next_loop/protocol/` — frozen protocol/config/dataset list written by T00 before any target fit.
- `next_loop/DECISIONS.md`, `PROGRESS.md`, `availability.csv`, `rejections.csv`, `results/`, `reports/` — durable decisions/progress/evidence.
- `next_loop/gate.py`, `tasks.py`, `status.py`, `run_loop.py` — deterministic gate, queue CLI, status sync, and autonomous driver.
- `.pi/extensions/dataset-status/` — pi status-bar extension (new, standalone; does not modify old loop state).
- `next_loop/design/` — per-dataset model/prior proposals and human `APPROVAL.json` (no experiments before approval).
- `NEW_LOOP.MD`, `paired_time_series.md` — operating contract and scientific report.
- Accepted dataset studies will be created under `fixed_case_studies/<slug>/` with loader/downloader code in `src/vangja/datasets/<slug>.py` and offline tests in `tests/test_<slug>_dataset.py`; raw data stays in gitignored caches with SHA-256 manifests.

## Resume/stop behavior

State is entirely on disk: tasks/attempts in `tasks.json`, STATUS.json, briefs/decisions/results/logs, and `.prompt.md`/`.log` files in `next_loop/logs/`. If a driver or worker is killed, rerun the same command; stale `active` tasks are recovered/requeued automatically. There are no human merge/review gates and no pause for plan approval: the loop only stops when the queue has no runnable tasks (normally after `T09_finalize_papers`), or a protocol prerequisite (T00) fails, leaving waiting tasks visibly queued/blocked.
