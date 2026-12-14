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
  `MIN_TRAIN_OBS = 50` (`stocks/config.py:24-46`), trading days only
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
- **Smart-home inputs (read-only, T-022 results tree, never written):** the
  exact 33 `units_*.csv` + 33 `manifest_*.json` in
  `.pi/state/worktrees/T-022/fixed_case_studies/smart_home/results/main/`, of
  which the **exact 18 finalist unit+manifest triples**
  (`units_<config>__<split>__seed<seed>.csv` and matching manifests for
  `main`/`no_transfer` x `primary`/`origin_apr`/`origin_jul` x
  `FINALIST_SEEDS`) are the P1-10 inputs. Preflight verifies:
  - all 33 unit file sha256 equal both `baseline_units_sha256` and
    `run_units_sha256` in `fixed_case_studies/section11_smart_home/reproduction.csv`
    (33/33), `reproduction.csv` has 33 rows with `units_match == True` and
    `run_n_failures == 0` for every row, and no non-empty
    `results/main/failures.csv` exists;
  - the 18 finalist unit files and their 18 manifests are exactly the expected
    files (no missing, no extra finalist-named file), snapshots the sha256 of
    all 18 units and all 18 manifests, and pins them in `plan.json`/`preflight`
    and the bundle MANIFEST (H1's `manifest_sha256` is therefore frozen, not
    merely reported).
  No smart-home refit, no write into the T-022 tree, and no data-loader code is
  run for smart home.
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
    manifest.
  - **Seed-rule separation and the one coincident cell.** The target seed rule
    is `FINALIST_SEEDS` verbatim, not `seed_for(oi, ci)`. The two rules do
    coincide for exactly one planned cell: `FINALIST_SEEDS[0] = 42` equals
    `runner.seed_for(0, 0) = 42` for `(seasonal_reg_on, 2023-01-01)`
    (`common.py:51`, `runner.py:487-489`). That coincidence is stated, not
    hidden: the cell may reproduce the frozen single-seed fit, but it is not a
    new confirmation result. Non-pooling is enforced by the separate stage
    label (`seed_robustness` vs `confirmation`), separate out_dir
    (`fixed_case_studies/stocks/results/repeated_seeds/` vs
    `results/confirmation/`) and manifest checks — **never** by assuming
    disjoint seed values. Joining or comparing the two panels cell-by-cell is
    forbidden and no confirmation number is recomputed or changed here.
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
    outcomes (universe members missing from train/test at an origin) are
    recorded by `runner.run_cell` in each manifest's `extra.availability`
    (`n_requested`, `n_available_train_and_test`, `missing_from_train_or_test`,
    ...), and reported in the bundle; missing tickers are never silently
    dropped or replaced and a missing unit is never counted as excluded. The
    frozen confirmation panel had **37 distinct missing tickers across the 24
    origins** (22 missing at all 24 origins, 24-32 missing per origin;
    `n_requested` 503/504, `n_available_train_and_test` 471-479;
    `confirmation/MANIFEST.json:availability`). This is **not** "37 per
    origin": `--collect`/`--check` compare every origin's availability against
    the frozen confirmation records (when the confirmation MANIFEST is
    present): `n_requested == per_origin.n_requested`,
    `n_available_train_and_test == per_origin.n_available_train_and_test`, and
    `len(missing_from_train_or_test) == per_origin.n_missing`; the union of
    `missing_from_train_or_test` across the 24 origins equals
    `availability.missing_tickers.list` (37 distinct tickers). Any mismatch is
    reported naming the origin and stops collect/check.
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
`aggregate_rel_mae` returns `n_units` = number of scored (non-excluded, finite)
units and `n_excluded` = number of excluded unit rows; the number of unit rows
is `n_units + n_excluded`.

**Scope of "forecast variability".** P1-10's "forecast variability" is
operationalized here as **across-seed Relative-MAE variability only** (per-cell
medians, per-unit ranges and their pre-registered summaries). No forecast-path
range, interval, CRPS or posterior-predictive endpoint is defined or claimed.
These descriptive per-seed tables do **not** replace the frozen README §3.2
seed-averaging rule (which belongs to the frozen protocol and is unchanged) and
create no new cross-seed primary metric, ranking or selection input.

### Stocks (288 cells)

- **Cell status and failure/retry accounting.** Every planned cell has exactly
  one `status` in `cells.csv`: `complete` if `manifest_<tag>.json`,
  `units_<tag>.csv` and `forecasts_<tag>.csv` all exist and validate against
  the planned identity/seed/stage/context; otherwise `failed` if at least one
  failure row exists for that cell in the results `failures.csv` (written by
  `common.record_failure`); a planned cell with neither is a hard error in
  `--collect`/`--check` naming the cell tag. `cells.csv` columns (288 rows,
  frozen config/origin/seed order): `origin, config, seed, source_seed,
  context, status, n_units, n_excluded, n_failures, median_rel_mae,
  units_sha256, manifest_sha256`. For `complete` cells `n_failures = 0` and the
  digests/median are populated; for `failed` cells `n_units = 0`,
  `n_excluded = 0`, `n_failures = 1`, `median_rel_mae` blank and digests
  empty. A failed cell may be retried by a resumed run (`run_cell` has no
  complete artifacts to skip); if a retry completes, `status = complete`,
  `n_failures = 0`, and the earlier raw failure log rows remain in
  `failures.csv` with `superseded = True` (bundle columns:
  `study, stage, origin, config, seed, error, message, traceback, at` from
  `common.record_failure` plus `superseded`; header-only if zero rows). MANIFEST
  reports `failures_rows_raw`, `cells_failed` and `superseded_failure_rows`;
  `n_failures` in `cells.csv` never double-counts superseded retries.
- **S1 per-cell per-seed median:** `median_rel_mae` =
  `aggregate_rel_mae(units)["median"]` for each `(config, origin, seed)` cell,
  with `n_units`, `n_excluded`, `n_failures`, `units_sha256`,
  `manifest_sha256` in `cells.csv`.
- **S2 across-seed per-unit range (intermediate, not committed row-wise):** for
  each `(config, origin, series)` unit where all three seed cells are
  `complete` and the unit is present and non-excluded in all three seeds,
  `unit_range = max_{seed in FINALIST_SEEDS} rel_mae - min_{seed in
  FINALIST_SEEDS} rel_mae`. Over complete three-seed origins, every unit key in
  the union of the three units files is classified exactly once:
  `scored_all_three` (in range set), `excluded_any_seed` (excluded in >=1 seed,
  not in range, counted `n_units_excluded_any_seed`), or `missing_any_seed`
  (present in some but absent in >=1 seed and not excluded, not in range,
  counted `n_units_missing_any_seed`; a missing unit is never counted as
  excluded). Origins with any failed/incomplete seed cell contribute **no**
  S2 range (blank, not zero) and are counted separately as
  `n_origins_incomplete`; their distinct `(origin, series)` slots from the
  union of complete seeds' units files (or the plan target list when no seed is
  complete) are counted `n_units_failed_any_seed`. Per-unit ranges are
  summarized (never committed as ~45k rows) in `summary_by_config.csv`
  (`unit_range_mean`, `unit_range_median`, `unit_range_q1`, `unit_range_q3`,
  `unit_range_max`, plus `n_units_multi_seed`, `n_units_excluded_any_seed`,
  `n_units_missing_any_seed`, `n_units_failed_any_seed`) and
  `per_origin_summary.csv` (`n_units_multi_seed`, `unit_range_median`,
  `unit_range_max`, plus the three classification counts).
- **S3 across-seed range of per-cell medians:** for each `(config, origin)`,
  `cell_median_range = max_seed median_rel_mae - min_seed median_rel_mae`
  across the 3 complete seed cells (blank if `n_seeds_complete < 3`).
  - `per_origin_summary.csv` has exactly **96 rows** (4 configs x 24 origins,
    frozen order), including config-origin pairs with failed seeds (failed
    seeds' per-seed medians are blank while complete seeds' medians are
    populated, and `n_failures` = number of failed seed cells).
    Columns: `config, origin, n_seeds_planned, n_seeds_complete,
    median_rel_mae_seed_42, median_rel_mae_seed_20240816,
    median_rel_mae_seed_7, median_rel_mae_min, median_rel_mae_max,
    median_rel_mae_range, n_units_multi_seed, n_units_excluded_any_seed,
    n_units_missing_any_seed, n_units_failed_any_seed, unit_range_median,
    unit_range_max, n_failures`. When `n_seeds_complete < 3`,
    `median_rel_mae_min/max/range`, `unit_range_median` and `unit_range_max`
    are blank (not zero), the three complete-origin classification counts
    (`n_units_multi_seed`, `n_units_excluded_any_seed`,
    `n_units_missing_any_seed`) are 0, and `n_units_failed_any_seed` carries
    the failed-origin unit-slot count defined in S2; min/max/range and range
    summaries are populated only when `n_seeds_complete == 3`.
  - `summary_by_config.csv` has exactly **12 rows** (4 configs x 3 seeds, frozen
    order). Per-(config, seed) aggregate columns are
    `common.aggregate_rel_mae` over the **pooled non-excluded units of all
    complete cells for that config and seed across the 24 origins** (NOT the
    median of the 24 cell medians): `n_cells_complete, n_cells_failed,
    n_units, n_excluded, median_rel_mae, mean_rel_mae, q1_rel_mae, q3_rel_mae,
    prop_below_1`. The config-level columns (identical on the 3 seed rows of a
    config) are: `config_n_origins_all_seeds_complete,
    config_n_origins_incomplete, config_n_units_multi_seed,
    config_n_units_excluded_any_seed, config_n_units_missing_any_seed,
    config_n_units_failed_any_seed, config_median_rel_mae_min,
    config_median_rel_mae_max, config_median_rel_mae_range` (min/max/range of
    the three pooled per-(config,seed) `median_rel_mae` values; blank if any
    seed has zero complete cells), `config_unit_range_mean,
    config_unit_range_median, config_unit_range_q1, config_unit_range_q3,
    config_unit_range_max` (pool = all S2 in-range multi-seed units of the
    config), `config_cell_median_range_median,
    config_cell_median_range_max` (pool = the 24 per-origin
    `median_rel_mae_range` values where `n_seeds_complete == 3`; blank if
    none).
- **S4 availability:** per-origin availability from the cell manifests
  (`n_requested`, `n_available_train_and_test`, `missing_from_train_or_test`)
  is recorded in the bundle MANIFEST and README; missing tickers are recorded,
  never dropped or replaced. If `confirmation/MANIFEST.json` is present,
  `--collect`/`--check` assert per-origin `n_requested ==
  per_origin.n_requested`, `n_available_train_and_test ==
  per_origin.n_available_train_and_test`, and
  `len(missing_from_train_or_test) == per_origin.n_missing`; the union of
  `missing_from_train_or_test` across the 24 origins must equal
  `availability.missing_tickers.list` (37 distinct tickers). Any mismatch
  raises an error naming the origin (and the differing field).

### Smart home (18 existing finalist cells)

H1–H3 are computed **directly from the 18 per-seed `units_*.csv` files**
(never through `smart_home/05_report.collect_units`, `05_report.py:42-55`); no
averaging across seeds, no refit and no reconciliation. If any across-seed
range is nonzero, the table reports it verbatim as a contradiction of the
frozen README §3.11 expectation that smart-home repeated seeds are numerically
invariant; zero ranges are a **prediction, not a pass gate**. Excluded/NaN
units are excluded from ranges and counted (`excluded_any`), consistent with
S2.

`smart_home_seed_variability.csv` has exactly **125 rows** in this deterministic
order, with columns `row_type, config, split, series, seed, excluded,
excluded_any, n_seeds, n_units, n_excluded, median_rel_mae, mean_rel_mae,
q1_rel_mae, q3_rel_mae, prop_below_1, rel_mae, min_rel_mae, max_rel_mae,
range_rel_mae, cells_n, cell_median_min, cell_median_max, cell_median_range,
units_sha256, manifest_sha256`:

- `row_type="cell"` — **18 rows** (config order `main`, `no_transfer`; split
  order `primary`, `origin_apr`, `origin_jul`; seed order `FINALIST_SEEDS`):
  `config, split, seed, n_units, n_excluded, median_rel_mae, mean_rel_mae,
  q1_rel_mae, q3_rel_mae, prop_below_1, units_sha256, manifest_sha256`; other
  columns blank. (H1)
- `row_type="series_seed"` — **72 rows** = 24 `(config, split, series)` x 3
  seeds, series sorted lexicographically: `config, split, series, seed,
  excluded, rel_mae`; `rel_mae` blank when excluded. (H2 per-seed values)
- `row_type="series_range"` — **24 rows** = one per `(config, split, series)`:
  `config, split, series, excluded_any, n_seeds, min_rel_mae, max_rel_mae,
  range_rel_mae`; `n_seeds` = number of seeds with a present non-excluded unit
  (3 expected); `min/max/range` computed over those non-excluded seed values
  and blank if `excluded_any` is true or `n_seeds < 3` (never counted as
  zero). (H2 range)
- `row_type="config_split"` — **6 rows** (2 configs x 3 splits): `config, split,
  cells_n=3, cell_median_min, cell_median_max, cell_median_range` aggregating
  the 3 per-seed cell medians of that config/split (denominator `cells_n`).
- `row_type="config"` — **2 rows** (one per config): `config, cells_n=9,
  cell_median_min, cell_median_max, cell_median_range` aggregating the 9 cell
  medians (3 splits x 3 seeds) of that config.
- `row_type="split"` — **3 rows** (one per split): `split, cells_n=6,
  cell_median_min, cell_median_max, cell_median_range` aggregating the 6 cell
  medians (2 configs x 3 seeds) of that split. (H3)

### Summary tables and bundle

The thin committed bundle `fixed_case_studies/repeated_seeds/` contains only
`README.md`, `DESIGN.md`, `DESIGN.sha256`, `cells.csv`,
`summary_by_config.csv`, `per_origin_summary.csv`,
`smart_home_seed_variability.csv`, `failures.csv`, `MANIFEST.json` and
`SHA256SUMS` (no raw units/forecasts/pickles and no per-unit range dump).
MANIFEST records the code head, exact command and environment, seeds/seed
policy including that the stocks panel is separate from the confirmation
`seed_for` cells, input digests (stocks data, origins, 24 source-cache triples,
smart-home reproduction and 18 finalist unit+manifest digests), payload digests
(per-cell units/manifest/forecast digests), counts, availability/failure
accounting, labels, non-claims, and the fixed point. `--check` verifies
hashes/counts/labels/fixed point and, when the machine-local results trees are
present, recomputes every table from the per-cell units and smart-home units
and rejects a tampered committed summary, unit digest, seed/tag or manifest by
naming the affected row/cell.

## 6. Non-claims

- No configuration is selected, ranked or re-scored; `SELECTED_CONFIG` remains
  `seasonal_reg_on`; no frozen confirmation number is changed or re-scored.
- The stocks `seed_robustness` cells are a separate descriptive panel, not the
  frozen confirmation cells; their target seed rule (`FINALIST_SEEDS` verbatim)
  coincides with `seed_for(0, 0)` only at `(seasonal_reg_on, 2023-01-01)` and
  the two panels are never pooled, joined or compared cell-by-cell.
- No new confirmation claim of any kind.
- No posterior-predictive, calibration, coverage, PIT, CRPS, sharpness,
  covariance-preservation or PROTOCOL §11 uncertainty claim: MAP target cells
  are point estimates, `save_uncertainty=False`, no §11 set is saved.
- No convergence, optimality, prior-uncertainty or posterior-stability claim
  about the cached `^GSPC` NUTS sources (under-mixed under the frozen 2x500
  settings) or about the new target MAP fits. The frozen MAP optimizer
  behaviour is disclosed: the default initial point is seed-dependent, 27/96
  frozen confirmation cells were not optimizer-converged (all 24 `no_transfer`
  cells plus 3 `seasonal_reg_on` cells), `no_transfer` hit the
  10,000-evaluation cap in 119 of its 120 multi-start runs, and in 78/96
  frozen cells a perturbed start reached a lower final training objective
  (a lower objective at a distinct solution is not established for all 78;
  `README.md` §3.10;
  `map_multistart/MULTISTART.md`). Across-seed ranges therefore measure
  seed-dependent initialization / optimizer-path variability, **not** model
  uncertainty and not a seed distribution; no convergence or optimality claim
  is made about the new target fits. No source is refit or selected on
  diagnostics.
- The smart-home table is retrospective/illustrative (the study has no
  independent confirmation data); several split labels share a training window.
- Only the three deterministic frozen seeds `(42, 20240816, 7)` are run; **no
  seed-distribution, variance-component, replication-rate or inferential
  seed claim** is made, and no stability/instability hypothesis is
  pre-registered (no magnitude threshold). Forecasts across seeds are compared
  descriptively only.
- No data fetch, network, GPU or HPC; no smart-home refit; no `paper/**` or
  `CLAIMS.json` edit; no edit to `runner.py`, `common.py`, `config.py`,
  `run_pipeline.py`, `05_report.py` or any sealed bundle. The standalone stage
  script `fixed_case_studies/stocks/09_repeated_seeds.py` is a targeted
  analysis like `05_run_ablations.py` (T-029) and `08_map_multistart.py`
  (T-024); `run_pipeline.py` remains the single study entry point and is not
  edited.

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
  target seed rule (coinciding only at one cell as stated) and is not a re-run
  of the confirmation numbers.
- Target MAP fits are point estimates with seed-dependent default initial
  points; the frozen optimizer's non-convergence and evaluation-cap behaviour
  is inherited (disclosed in §6); inherited under-mixed NUTS sources; overlapping
  365-day horizons across monthly origins (descriptive only, no independence or
  significance claim).
- Availability gaps match the frozen confirmation panel (37 distinct missing
  tickers across 24 origins; 22 at all origins; 24-32 per origin; 471-479
  available of 503/504 requested); no substitution or imputation.
- Smart-home retrospective cells reuse the existing T-022 units; any nonzero
  across-seed range contradicts the frozen §3.11 invariance note and is
  reported verbatim; the temperature-context loader metadata egress disclosed
  in `section11_smart_home/README.md` is not re-run here (no smart-home code
  runs for data loading).
