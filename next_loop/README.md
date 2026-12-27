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
/loop/paper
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
| `dev/smart_home` | `smart_home` | Smart-home development showcase (development-only) |
| `stocks` | `stocks` | Stocks intentional negative result (new 2015-2016 origins) |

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
uv run python -m next_loop.cli paper_checks
uv run python -m next_loop.cli paper_checks --only abstract --check-only
```

## What each command does

- **`list`** — shows all datasets with current status and, once `/run` has
  completed, dataset-level median Relative MAE vs persistence on both planned
  horizons for the five Vangja comparators (transfer with hierarchical
  context--target pooling; transfer only; hierarchical pooling without
  transfer; target-only without transfer; full-history reference) and the best
  mandatory baseline.  Pending datasets show `pending`.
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
  planned horizons with all context/target fits, the five Vangja comparators
  (transfer + hierarchical; transfer only; hierarchical without transfer;
  target-only without transfer; full-history reference) and mandatory baseline
  suite on identical eligible unit×origin cells.  The two hierarchical Vangja
  comparators include the long context series as a group in the partial-pooling
  model; the transfer-only and target-only comparators do not.  Persists per-origin
  checkpoints, context traces, target MAP/fit metadata, metrics, failures,
  availability, forecasts and a manifest.  Checkpoints are fingerprinted
  (design hashes, seed, origin/unit, context window, input-data hashes):
  completion is recorded after each origin, after each unit's context fit,
  after each target arm fit, and after each unit's evaluation (`run/checkpoints/`).
  A rerun resumes completed stages, retries only missing/invalid entries, and
  ignores corrupt or stale checkpoints; trace and CSV artifacts are written
  atomically.  JAX/glibc caches are released after target fits, and the CLI
  re-execs from checkpoints when RSS reaches `NEXT_LOOP_MEMORY_RESTART_MB`
  (default 6000; set `0` to disable).  It then runs the resumable
  **supplemental audit suite** under `run/audit/`: descriptors, parametric
  transfer, covariance summaries, seasonal cap-off and diagnostics, repeated
  MAP seeds, MAP multi-start, scaling sensitivity, context arms X/P/A/N/S,
  target NUTS calibration on a pre-registered representative panel, and a
  synthetic mechanism probe.  Re-running `/run` resumes the core checkpoints
  and generates only missing audit artifacts.
- **`methodology`** — **non-pause**: runs to completion automatically over saved
  `/run`, `/run/audit` and `/bayesian_workflow` artifacts only.  It implements
  the full 16-item checklist: core comparison, paired contrasts/log ratios,
  oracle-gap closure, negative transfer and descriptor breakdowns, context
  arms, workflow compilation, target NUTS calibration, covariance, parametric
  and scaling sensitivity, repeated seeds, seasonal diagnostics/cap ablation,
  MAP multi-start, mechanism, Section-11 retention inventory, provenance/QA,
  and the audit-flags checklist.  Missing artifacts remain explicit gaps.
  **No model refit.**
- **`paper`** — backs up local-only `paper/`, rewrites the **whole main story**
  (abstract, introduction evidence note, new-benchmark methodology, new main
  Results section with a cross-dataset table, limitations and conclusion),
  moves the old stocks/smart-home Results body to a legacy appendix, generates
  the dataset appendix from persisted methodology/workflow/audit artifacts with
  one claims sidecar entry per printed decimal, updates both AI-use statements
  to the required human-made-method policy, refreshes the JSS example registry,
  and rebuilds/checks the manuscripts.  It also applies a deterministic,
  idempotent layout pass: all appendices (including dataset appendices) precede
  the bibliography, float barriers prevent drift, old `\resizebox` table
  shrinking is removed, wide tables move to landscape `sidewaystable` with
  readable fonts, and representative workflow diagnostic plots are copied into
  the dataset appendix.

- **`/loop/paper`** — whole-paper LLM review and improvement. It runs the
  registered checks in `next_loop/paper_checks.py` (`abstract`,
  `methodology`, `results`, `appendices`, `terminology`, `visual`); each text
  check makes one read-only LLM review call and then one LLM improvement call.
  The `visual` check compiles/finds the manuscript PDFs (main and JSS), renders
  every page separately to one PNG, and launches parallel one-page-per-subagent
  visual inspections for table/figure overflow, clipped or overflowing
  paragraphs and long `\texttt{}` paths, missing/garbled glyphs and
  sub/superscripts, awkward float placement/page breaks, and journal layout
  norms; its findings feed a final LLM improvement call. Improvements are
  applied deterministically to `paper/main/paper.tex` and
  `paper/main/dataset_appendix_*.tex` (exact unique edits or full replacement
  of the abstract/methodology/results block); the command verifies the result
  with paper-build/claims checks and LaTeX compilation, rolls back on failure,
  writes missing-analysis items to `paper/MISSING_ANALYSES.md`, and saves the
  full report under `next_loop/work/paper_checks/report.json`. Adding a check
  later is a one-place addition to `PAPER_CHECKS` in
  `next_loop/paper_checks.py`; `--only`, `--check-only`, `--list-checks`,
  `--no-verify` and `--no-compile` are available for targeted runs.

## State, approval and artifacts

State and artifacts live under the gitignored per-dataset workspace
`datasets/<dataset_id>/` (top-level symlink to `next_loop/work/` for
backward compatibility with existing manifests/claims):

```text
datasets/<ID>/  (== next_loop/work/<ID>/)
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


## Unified appendices, placeholders and visual table QA (2026-12-20 update)
- `/paper` now maintains ten uniform dataset appendices (one per dataset):
  OPSD, seven benchmark placeholders, smart-home development showcase and
  stocks negative result (the old legacy appendix is split in two).  Every
  appendix has the same section skeleton; completed datasets fill it from
  persisted methodology/audit/workflow artifacts, while pending datasets keep
  explicit placeholders.  Main story claims are regenerated globally under
  `next_loop/work/paper_story/paper/claims.json`, so each new dataset updates
  abstract, results table, conclusion and claims without duplicate IDs.
- The non-OPSD adapters are now implemented as cache-backed adapters
  (`next_loop/adapters/generic.py` and `src/vangja/datasets/<slug>.py`) with
  local-pair, shared-context panel and weekly-frequency support.  The cache
  format and source hints are in `next_loop/cache/README.md`.
- `/paper` renders every PDF page containing a table to one PNG and runs one
  fresh pi subagent per PNG (`next_loop/visual_qa.py`); the command fails if
  any table page is reported unreadable, clipped, overlapping or tiny.
