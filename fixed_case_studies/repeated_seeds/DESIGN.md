# Repeated-seed robustness for the frozen finalists (T-030 / PLAN P1-10)

- **Task:** T-030 (P1-10), plan item `Vangja-project/REVIEW/PLAN.md:303-306`
  ("Seed-variability summaries exist for all finalists"; "Run finalists across
  multiple seeds; report forecast variability") and `PROTOCOL.md` §10
  (:266-274: "For finalists, run multiple seeds and report forecast variability
  across seeds").
- **Design status:** pre-registered **before any real fit** in this task. This
  file's sha256 is committed as `fixed_case_studies/repeated_seeds/DESIGN.sha256`;
  `--plan`, `--run`, `--collect` and `--check` verify the sidecar and refuse a
  mismatch. After the run no tolerance, endpoint, seed, subset or definition
  changes.
- **No protocol amendment.** PROTOCOL §10 already mandates repeated seeds for
  finalists; the repeated-seed list `common.FINALIST_SEEDS = (42, 20240816, 7)`
  (`fixed_case_studies/common.py:51`), the four stocks finalists
  `run_pipeline.CONFIRMATION_CONFIGS` (`run_pipeline.py:97-102`), the stocks
  frozen registry, origins, horizon, metric, exclusion rule and the smart-home
  finalist pair `smart_home/config.py:196` are all read-only and unchanged.
  No configuration is selected, ranked or re-scored.

## 1. Question and scope

P1-10 asks for seed-variability summaries for every finalist. Both studies
currently lack them:

- **Stocks.** The frozen 96-cell confirmation panel drew one deterministic
  seed per `(origin, config)` cell (`runner.seed_for(oi, ci) = 42 + 100*oi + ci`,
  `runner.py:487-489`) on the four frozen `CONFIRMATION_CONFIGS`
  (`seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only`);
  its numbers are sealed in `fixed_case_studies/confirmation/` and are not
  re-scored here. This task runs the same four frozen finalists across the
  frozen `FINALIST_SEEDS` on the same 24 frozen confirmation origins with the
  24 cached `^GSPC` NUTS sources reused read-only: **288 new target MAP cells**
  = 4 configs x 24 origins x 3 seeds. The stage label is `seed_robustness`,
  never `confirmation`.
- **Smart home.** `smart_home/03_run_main.py:74-79` already ran the frozen
  finalist pair `main`/`no_transfer` across `FINALIST_SEEDS` on all three split
  labels; the T-022 results tree holds the 33 cells including the **18 finalist
  cells** (2 configs x 3 splits x 3 seeds). `smart_home/05_report.py:42-56`
  mean-collapses the seeds and emits no variability summary. This task reuses
  those 18 existing cells read-only (no smart-home refit; `05_report.py` is not
  edited) and emits the seed-variability table explicitly.

This is a **descriptive seed-variability panel**, not a new confirmation scoring
run. The stocks `seed_robustness` cells are a **separate descriptive panel**;
they are never pooled with, substituted for, or compared as if they were the
frozen confirmation `seed_for` cells. The frozen confirmation numbers remain
those in `confirmation/` (`MANIFEST.json` sha256
`8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5`).

## 2. Frozen inputs and read-only copies

All inputs are machine-local and frozen in the base checkout/worktrees; this
task copies/reads them read-only and never fetches or regenerates them.

- **Stocks data tree** (copied read-only from the T-021 worktree into this
  worktree; never written): 614 files, 565,242,193 bytes, digest
  `177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5`
  (recipe: `sha256` over sorted `'<relpath> <sha256>'` lines relative to the
  stocks data root, no trailing newline; recorded in
  `section11/MANIFEST.json:inputs.data`), matching its `data_sha256.json`
  sidecar. All 24 frozen confirmation universe files must be present.
- **Stocks registry:** `fixed_case_studies/stocks/config.py` sha256
  `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52`.
- **Frozen origins:** `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv`
  sha256 `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0`
  (matches its `.sha256` sidecar), 24 origins 2023-01-01..2024-12-01, monthly.
- **Horizon and windows (frozen, no override):** `HORIZON_DAYS = 365`,
  `TARGET_WINDOW_DAYS = 91`, `CONTEXT_WINDOW_DAYS = 1460`,
  `MIN_TRAIN_OBS = 50` (`stocks/config.py:24-38`), trading days only
  (`load_stock_data(..., interpolate=False)`), context `^GSPC`. No
  `--max-stocks` and no `--horizon-days` option exists in this stage.
- **Cached `^GSPC` NUTS sources:** the 24 frozen triples
  (`source__<origin>__nuts__seed<seed>.pkl`, `.json`, `.fit_info.json` = 72
  files) are copied read-only into the single stage results directory
  `fixed_case_studies/stocks/results/repeated_seeds/source_cache/`. Preflight
  verifies all 24 are present, every recorded `fit_info_sha256` equals
  `confirmation/MANIFEST.json:source_fits.origins[*].fit_info_sha256`, the
  source seed equals `runner.source_seed_for(origin)`, and **no extra or stray
  file** exists in the cache. Preflight writes the 24-triple digest snapshot to
  `.pi/artifacts/tasks/T-030/preflight.json`.
- **Smart-home inputs (read-only, T-022 results tree, never written):** 33
  `units_*.csv` + 33 `manifest_*.json` in
  `.pi/state/worktrees/T-022/fixed_case_studies/smart_home/results/main/`.
  Preflight verifies all 33 unit file sha256 equal both
  `baseline_units_sha256` and `run_units_sha256` in
  `fixed_case_studies/section11_smart_home/reproduction.csv` (33/33); only the
  18 finalist cells feed P1-10. No smart-home refit.
- **Sealed bundles** (read-only, `sha256sum -c SHA256SUMS` green before
  branching and at the PR head): `confirmation/`, `section11/`,
  `section11_smart_home/`, `map_multistart/`, `historical_provenance/`,
  `negative_control/`, and `reaudit/` (46/46 from the repo root; the re-audit
  reseal is the only allowed change there, via the disclosed
  D-038/D-039/D-040/D-043 procedure; the 27-row status/disposition column stays
  byte-identical and `MANIFEST.logs` count stays 44).

## 3. Cells, tags and seed rule (frozen)

- **Stocks cells (288):** the four frozen `CONFIRMATION_CONFIGS` in frozen
  order (`seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only`) x
  the 24 origins in ascending frozen-file order x `FINALIST_SEEDS` in frozen
  order `(42, 20240816, 7)`. For every `(config, origin, seed)`:
  - **Target seed** = the `FINALIST_SEEDS` value **verbatim** (`42`, `20240816`
    or `7`), passed as `runner.run_cell(..., seed=seed,
    stage="seed_robustness", save_uncertainty=False)` and recorded in the cell
    manifest. This is deliberately **not** `seed_for(oi, ci)`.
  - **Source seed** = `runner.source_seed_for(origin)`, shared by all configs
    and seeds of an origin; the cached source, not a refit, is loaded.
  - **Deterministic tag** = `common.uncertainty_tag(config=..., origin=...,
    seed=...)` = `<config>__<origin>__seed<seed>` (with `/` replaced by `_`);
    tags are unique across all 288 cells. Per-cell outputs under the single
    stage out_dir are `manifest_<tag>.json`, `units_<tag>.csv`,
    `forecasts_<tag>.csv`.
  - **Targets** = the origin's frozen universe CSV
    (`fixed_case_studies/stocks/data/universe/universe_<origin>.csv`), as in
    the frozen confirmation run; context series are excluded. Availability
    outcomes (universe members missing from train/test at an origin, expected
    37 missing tickers as in the frozen confirmation panel) are recorded by
    `runner.run_cell` in each manifest's `extra.availability`
    (`n_requested`, `n_available_train_and_test`, `missing_from_train_or_test`,
    ...), and reported in the bundle; missing tickers are never silently
    dropped or replaced.
- **Smart-home cells (18 inputs):** configs `main`, `no_transfer` x split labels
  `primary`, `origin_apr`, `origin_jul` x `FINALIST_SEEDS`
  `(42, 20240816, 7)`; existing files
  `units_<config>__<split>__seed<seed>.csv` in the T-022 tree, read-only.
- **Pilot/smoke selection:** `--origins/--configs/--seeds` may select a subset
  of the planned cells for the measured pilot and the SIGTERM+resume smoke
  test. They can never change targets, horizon, configs, seeds, metric or
  exclusion; the queued job runs all 288 planned cells.
- **Output location:** `fixed_case_studies/stocks/results/repeated_seeds/`
  (gitignored), one single `out_dir` with one `source_cache/` containing
  exactly the 24 read-only `^GSPC` triples. Nothing is written to the T-021 or
  T-022 worktrees, the sealed bundles, the frozen data tree or `paper/**`.

## 4. Source-cache gate and isolation proof (hard pre-run gate)

`runner.load_or_fit_source` caches by
`source__<origin>__nuts__seed<seed>` and its cache tag omits the context
ticker (`runner.py:531-566`). A missing or mismatched triple would therefore
trigger a NUTS source **refit**. To make that impossible:

1. Before the first fit, `--run` (and `--preflight`) validates the design
   sidecar, frozen registry/origins/data, smart-home input digests, sealed
   bundles, disk space, and the source cache: exactly the 24 expected triples
   and no other file; every `fit_info` sha256 equal to
   `confirmation/MANIFEST.json`; seeds equal to `source_seed_for(origin)`.
   Missing, mismatched or stray files abort with a named error before any fit.
2. The cache files are copied read-only (mode 0444). Pre-run and post-run
   snapshots of all 72 file sha256 values are compared; any change or any new
   source file fails the run and the bundle check.
3. Every one of the 288 cell manifests must record `stage == "seed_robustness"`,
   `extra.context == "^GSPC"`, `extra.source_method == "nuts"`, the exact target
   seed, and the identity `(config, origin)`. `--collect`/`--check` reject and
   name any cell whose manifest violates these.

## 5. Endpoints (pre-registered; no post-hoc change)

The metric is the frozen primary metric: Relative MAE against persistence per
target x origin unit, computed in the fitted scaled space, with the frozen
denominator exclusion rule `REL_MAE_EPSILON = 1e-3` (`common.py:46`): a unit
whose scaled persistence MAE is `< 1e-3` is excluded from the relative-MAE
aggregate, counted in `n_excluded`, and never clipped or silently dropped.
The aggregate is the **median** across units (`common.aggregate_rel_mae`,
`common.py:546`). Context series never enter any target aggregate.

### Stocks (288 cells)

- **S1 per-cell per-seed median:** `median_rel_mae` = `aggregate_rel_mae(units)["median"]`
  for each `(config, origin, seed)` cell, with `n_units`, `n_excluded`,
  `n_failures`, `units_sha256`, `manifest_sha256` in `cells.csv` (288 rows).
- **S2 across-seed per-unit range:** for each `(config, origin, series)` unit
  scored (non-excluded) in all three seeds, `unit_range = max_{seed in
  FINALIST_SEEDS} rel_mae - min_{seed in FINALIST_SEEDS} rel_mae`. Units
  excluded in any seed are reported via `n_units_excluded_any_seed` and not
  included in the range (the exclusion rule is expected to be seed-invariant
  because the data scaling and source are fixed per origin; any difference is
  reported, never hidden).
- **S3 across-seed range of per-cell medians:** for each `(config, origin)`,
  `cell_median_range = max_seed median_rel_mae - min_seed median_rel_mae`
  across the 3 seeds. Per-origin rows (96 = 4 configs x 24 origins) in
  `per_origin_summary.csv` report the three per-seed medians, min, max, range
  and per-origin unit-range summary (median/max); `summary_by_config.csv` (12
  rows = 4 configs x 3 seeds) reports per-(config, seed) aggregates
  (median/mean/q1/q3/prop_below_1, n_units, n_excluded, n_failures) and, per
  config, across-seed variability summaries: config-level median range across
  the 3 per-seed aggregate medians, number of multi-seed units, per-unit range
  mean/median/q1/q3/max, number of cells complete, cell-median range
  median/max.
- **S4 failures/availability:** failed cells are recorded in `failures.csv`
  (`common.record_failure`: study, stage, origin, config, seed, error,
  message, traceback, at), counted per config/cell, and reported; never
  repaired or dropped. A planned cell with neither complete artifacts nor a
  failure row is a hard `--collect`/`--check` error naming the cell. The
  per-origin availability records from the manifests are recorded in the
  bundle MANIFEST and README (missing tickers recorded, not dropped).

### Smart home (18 existing finalist cells)

- **H1 per-cell metrics:** for each of the 18 cells, `common.aggregate_rel_mae`
  on its 4 appliance units (median, mean, q1, q3, prop_below_1, n_units,
  n_excluded) plus `units_sha256`/`manifest_sha256`.
- **H2 across-seed per-series variability:** for each `(config, split, series)`
  (24 series-config-split rows), the three seed `rel_mae` values, their min,
  max and range.
- **H3 per-config/per-split summaries:** cell-median min/max/range across the
  three seeds aggregated by `(config, split)` (6 rows), by `config` (2 rows)
  and by `split` (3 rows).
- `smart_home_seed_variability.csv` carries all H1–H3 rows with a `row_type`
  column (`cell`, `series_seed`, `series_range`, `config_split`, `config`,
  `split`). The existing §3.11 documentation that the smart-home repeated
  seeds are a reproducibility device with seed-invariant numeric results is
  expected to show zero ranges; the table reports the observed numbers and no
  refit is performed.

### Summary tables and bundle

The thin committed bundle `fixed_case_studies/repeated_seeds/` contains only
`README.md`, `DESIGN.md`, `DESIGN.sha256`, `cells.csv`,
`summary_by_config.csv`, `per_origin_summary.csv`,
`smart_home_seed_variability.csv`, `failures.csv`, `MANIFEST.json` and
`SHA256SUMS` (no raw units/forecasts/pickles). MANIFEST records the code head,
exact command and environment, seeds/seed policy including that the stocks
panel is separate from the confirmation `seed_for` cells, input digests
(stocks data, origins, 24 source-cache triples, smart-home reproduction and 18
finalist unit digests), payload digests (per-cell units/manifest digests),
counts, availability/failure accounting, labels, non-claims, and the fixed
point. `--check` verifies hashes/counts/labels/fixed point and, when the
machine-local results trees are present, recomputes every table from the
per-cell units and smart-home units and rejects a tampered committed summary,
unit digest, seed/tag or manifest by naming the affected row/cell.

## 6. Non-claims

- No configuration is selected, ranked or re-scored; `SELECTED_CONFIG` remains
  `seasonal_reg_on`; no frozen confirmation number is changed or re-scored.
- The stocks `seed_robustness` cells are a separate descriptive panel, not the
  frozen confirmation cells; their target seed rule (`FINALIST_SEEDS` verbatim)
  differs from the confirmation `seed_for(oi, ci)` rule and the two panels are
  never pooled.
- No new confirmation claim of any kind.
- No posterior-predictive, calibration, coverage, PIT, CRPS, sharpness,
  covariance-preservation or PROTOCOL §11 uncertainty claim: MAP target cells
  are point estimates, `save_uncertainty=False`, no §11 set is saved.
- No convergence, prior-uncertainty or posterior-stability claim about the
  inherited cached `^GSPC` NUTS sources (they are under-mixed under the frozen
  2x500 settings); no source is refit or selected on diagnostics.
- The smart-home table is retrospective/illustrative (the study has no
  independent confirmation data); several split labels share a training window.
- Only the three deterministic frozen seeds `(42, 20240816, 7)` are run; **no
  seed-distribution, variance-component, replication-rate or inferential
  seed claim** is made. Forecasts across seeds are compared descriptively only.
- No data fetch, network, GPU or HPC; no smart-home refit; no `paper/**` or
  `CLAIMS.json` edit; no edit to `runner.py`, `common.py`, `config.py`,
  `run_pipeline.py`, `05_report.py` or any sealed bundle.

## 7. Compute, preflight and provenance

- One local detached CPU job (1 core, `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`,
  `JAX_PLATFORMS=cpu`, `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false
  intra_op_parallelism_threads=1"`), `wallClockHours=8`,
  `noProgressMinutes=60`, `--run --resume` with per-cell checkpointing
  (`manifest` + `units` skip, `common.progress_tick`, `progress.json`) and
  SIGUSR1 flush/exit 99; `SIGTERM` leaves completed cells intact. A measured
  one-cell pilot and a SIGTERM+resume smoke test are archived before queueing.
- Sizing from the frozen confirmation panel (96 cells, elapsed total 5,295.3 s,
  mean 55.2 s/cell): 288 cells ~ 4.4 h, leaving ~1.8x margin under 8 h; the
  pilot measurement replaces the estimate in the experiment record.
- `--plan` (no fit) writes a deterministic `plan.json` +
  `plan_manifest.json` enumerating exactly 288 stocks cells and the 18
  smart-home input cells with tags, seeds, expected source-cache stems/digests
  and per-cell output paths. Preflight evidence lives under
  `.pi/artifacts/tasks/T-030/` (gitignored). The queued experiment record pins
  the commit SHA, exact command/env, seeds, expected outputs, checkpoint dir,
  `--resume` command, idempotency key and resources.
- Only the D-038/D-039/D-040/D-043 re-audit reseal (adding this stage's `.py`
  path to the WS-I-011 citation set and refreshing the cited README) is allowed
  outside the new stage/bundle/README/tests; if any finding row status would
  flip, the task stops BLOCKED naming the rows.

## 8. Limits and residual uncertainty

- Three deterministic seeds only; results say nothing about the distribution
  of forecasts over seeds, and a zero range for one study does not establish
  general seed-insensitivity.
- The stocks `seed_robustness` panel differs from the confirmation panel in its
  target seed rule and is not a re-run of the confirmation numbers.
- MAP target point estimates; no uncertainty/calibration statement; inherited
  under-mixed NUTS sources; overlapping 365-day horizons across monthly origins
  (descriptive only, no independence or significance claim).
- Availability gaps (expected 37 missing tickers) match the frozen confirmation
  panel; no substitution or imputation.
- Smart-home retrospective cells reuse the existing T-022 units; the
  temperature-context loader metadata egress disclosed in
  `section11_smart_home/README.md` is not re-run here (no smart-home code runs
  for data loading).
