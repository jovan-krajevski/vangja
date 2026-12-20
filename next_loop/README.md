# next_loop — human-driven dataset-by-dataset Vangja benchmark loop

This is the redesigned, **human-triggered command-driven** loop described by
`next_loop/LOOP_SPEC_NOTES.md` and the scientific plan in
`paired_time_series.md`.  It replaces the earlier autonomous task-driver
workflow: datasets are handled **one at a time**, only when the human invokes an
explicit pi command; the loop never advances to another dataset on its own.

The old `.pi/state` ledgers, gates, worktrees, audits and old frozen studies are
read-only and untouched.  The old autonomous task driver files remain in the
tree as historical reference only and are **not** the new entry point.  The
legacy pi footer widgets (`understand_loop`, `DATASETS`, old `LOOP` status
widget) are disabled so the footer/info area stays clean.

## Pi menu commands

Commands are registered in pi by `.pi/extensions/next-loop/index.ts` in the
nested slash form (the command name is the complete token after `/`):

```text
/loop/dataset/list
/loop/dataset/{ID}/explain
/loop/dataset/{ID}/train_eval
/loop/dataset/{ID}/bayesian_workflow
/loop/dataset/{ID}/approve_design
/loop/dataset/{ID}/run
/loop/dataset/{ID}/methodology
/loop/dataset/{ID}/paper
```

Dataset IDs:

| ID | slug | dataset |
|---|---|---|
| `A2_opsd` | `opsd_load` | OPSD country electricity load |
| `A7_pedestrian` | `melbourne_pedestrian` | Melbourne pedestrian counts |
| `A5_ozone` | `epa_ozone` | EPA AQS daily ozone (MDA8) |
| `A4_mortality` | `eurostat_mortality` | Eurostat NUTS3 weekly mortality |
| `A3_solar` | `monash_solar` | Monash solar PV stations |
| `A1_buildingsbench` | `buildingsbench` | BuildingsBench 200-building subset |
| `A8_bikeshare` | `bike_share` | Bike-share daily rides |
| `A6_camels` | `camels_streamflow` | CAMELS daily streamflow |

The same actions work directly from the shell for debugging:

```bash
uv run python -m next_loop.cli list
uv run python -m next_loop.cli explain A2_opsd
uv run python -m next_loop.cli train_eval A2_opsd
uv run python -m next_loop.cli bayesian_workflow A2_opsd
uv run python -m next_loop.cli approve_design A2_opsd --note "..."
uv run python -m next_loop.cli run A2_opsd
uv run python -m next_loop.cli methodology A2_opsd
uv run python -m next_loop.cli paper A2_opsd
```

## What each command does

- **`list`** — shows all datasets with current status and, once `/run` has
  completed, dataset-level median Relative MAE vs persistence on both planned
  horizons for Vangja + partial pooling + transfer, the TimeSeers-like model
  (partial pooling, no transfer), the Prophet-like target-only model, and the
  best mandatory baseline.  Pending datasets show `pending`.
- **`explain`** — read-only plain-language explanation of the dataset,
  context/target sizes, frequency, horizons, origins, units, exact partial-
  pooling regime (shared-context vs local-context pair), **data scaling and
  justification**, transfer regularization, and the current working model from
  `next_loop/design/<slug>_DESIGN.md`.  No fits, downloads or test outcomes;
  design files remain living working documents for human-requested edits.
- **`train_eval`** — **training-only** inspection.  Fits the current design's
  context and short target model on training windows strictly ending at
  `origin-1`, writes three-panel context/target plots for representative short
  series, in-sample fit and seasonality-transfer plots, and **no-test-truth**
  future prediction plots for both planned horizons.  It never loads, plots,
  evaluates or compares test-horizon truths.
- **`bayesian_workflow`** — context-only Bayesian workflow for the current
  design: prior predictive checks, prior-scale sensitivity, NUTS convergence
  diagnostics, held-out context posterior predictive check, and transfer-prior
  sanity/moments.  All results, draws/arrays, summaries and plots are persisted
  in `next_loop/work/<ID>/bayesian_workflow/`; plots are rendered from saved
  data and can be regenerated without refitting
  (`uv run python -m next_loop.cli replot_workflow <ID>`).
- **`approve_design`** — **human-only** approval of the exact current design
  hashes (dataset design MD + common/summary design files).  Writes
  `next_loop/work/<ID>/approval.json`.  Any later edit to a design file makes
  approval stale and blocks `/run` until explicit re-approval.
- **`run`** — only after valid approval: full multi-origin experiment over the
  planned horizons with all context/target fits, Vangja arms (headline transfer,
  TimeSeers-like no-transfer, Prophet-like target-only, oracle, context-group
  control where wired; unavailable arms are recorded explicitly) and mandatory
  baseline suite on identical eligible unit×origin cells.  Persists per-origin
  checkpoints, context traces, target MAP/fit metadata, metrics, failures,
  availability, forecasts and a manifest so later analysis never needs to refit.
- **`methodology`** — **non-pause**: runs to completion automatically over saved
  `/run` and `/bayesian_workflow` artifacts only.  Computes descriptive paired
  contrasts and two-way block-bootstrap intervals, negative-transfer summaries,
  arm/availability inventory, comparison plots, Bayesian-workflow compilation,
  Section-11-style retention inventory, and an explicit `gaps.csv`/`REPORT.md`
  for analyses not precomputed by `/run` (point-only calibration, covariance,
  sensitivity, repeated seeds, multistart, mechanism).  **No model refit.**
- **`paper`** — backs up local-only `paper/`, generates the dataset appendix
  from persisted methodology/workflow artifacts with one claims sidecar entry
  per printed decimal, inserts the appendix input in the main manuscript,
  updates both AI-use statements to the required human-made-method policy,
  refreshes the JSS example registry, and rebuilds/checks the manuscripts.  The
  command records a global honesty-review reminder and claims traceability.

## State, approval and artifacts

State and artifacts live under gitignored `next_loop/work/<dataset_id>/`:

```text
next_loop/work/<ID>/
  state.json                 # stage history + cached approval status
  approval.json              # human approval hashes/evidence (written by approve_design)
  train_eval/                # training-only plots, metrics, fit artifacts, manifest
  bayesian_workflow/         # persisted workflow data, traces, summaries, plots, manifest
  run/                       # checkpoints, cells, metrics, forecasts, summary, manifest
  methodology/               # non-pause analysis tables, plots, REPORT.md, gaps, manifest
  paper/                     # claims sidecar, backups, update summary/manifest
```

Raw downloads live under gitignored `next_loop/cache/` (OPSD adapter in
`next_loop/adapters/opsd.py`).  New Vangja components preserve the earlier
scientific guardrails: no CV/model selection on test folds, no test truth before
`/run`, scaling fit only on training/context windows, explicit failures and
fallbacks, and per-dataset human approval gate.

## Implementation status of dataset adapters

- **OPSD (`A2_opsd`)**: data adapter, training-only path, Bayesian workflow,
  approved multi-origin runner, methodology and paper commands are implemented
  (not executed automatically; no fit/run is performed until a human invokes
  the commands).
- **Other seven queues**: `/list`, `/explain` and `/approve_design` work from
  the current design proposals; data/fitting commands raise a clear
  "adapter not implemented yet" error until that dataset's loader/study
  implementation is added, so no silent placeholder data or test truth is ever
  used.

## Legacy autonomous files

`next_loop/run_loop.py`, `next_loop/tasks.py`, `next_loop/tasks.json`,
`next_loop/STATUS.json` and the old `dataset-status` status widget belong to
the superseded autonomous workflow and are retained only for historical
reference/tests.  Do not use them to advance datasets; use the pi commands or
`next_loop.cli` above.
