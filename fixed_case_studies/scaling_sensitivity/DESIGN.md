# Scaling-transform sensitivity (T-039 / PLAN P2-4) — pre-registered design

- **Task:** T-039, `T-039` brief / `Vangja-project/REVIEW/PLAN.md:350-355`
  (P2-4 "Broader sensitivities").
- **Base sha:** `a50a358ff25a886e2e7d96f4ec90de1365b620df` (T-038 / PR-067
  merge); branch `work/T-039-p24-scaling-sensitivity`.
- **Status:** pre-registered **before any sensitivity fit**. The sha256 of this
  file is committed as `fixed_case_studies/scaling_sensitivity/DESIGN.sha256`;
  `--preflight`, `--plan`, `--run`/`--resume`, `--collect` and `--check` verify
  the sidecar and refuse a mismatch. This design commit precedes the one-cell
  pilot, the experiment record, the queued run and every reported sensitivity
  number. Any pre-run correction is made before any fit, with a new DESIGN sha
  and a disclosure; never after results.
- **Scope:** one **post-hoc descriptive** sensitivity arm on the already-frozen
  stocks confirmation panel. Confirmation outcomes were observed at T-012;
  this is not a new confirmation study. No `src/`, `fixed_case_studies/stocks/`
  (`config.py`, `runner.py`, `run_pipeline.py`, `common.py`, existing stages),
  `fixed_case_studies/protocol/`, sealed bundle, `paper/**`, `AGENTS.md`,
  `.pi/state/**` or frozen results-tree edit; no protocol/config/seed/origin/
  split/metric/exclusion change; no source or target NUTS fit; no data fetch,
  network, GPU or HPC; no selection, ranking or re-scoring.
- **Methodologist gate:** the methodologist is dispatched on this file at the
  committed design sha **before any real fit** (including the one-cell pilot)
  and must confirm that the design is sound and that it requires **no protocol
  amendment**. If the methodologist requires a protocol amendment, a frozen
  edit, a source refit or a design the author cannot pre-register here, T-039
  stops `BLOCKED` naming the smallest decision instead of proceeding.

## 1. P2-4 scope decisions (all three sub-items recorded, nothing silent)

PLAN P2-4 (`Vangja-project/REVIEW/PLAN.md:350-355`) lists three sub-items:
"Scaling transform; optional returns-based subset; leave-one-stock-out indices
only if reliable historical weights/constituents are available." This design
records all three in `scope_decisions.csv`:

1. **Scaling transform — `run`.** This is the core deliverable: one
   pre-registered alternative scaling transform on the frozen 24-origin x
   4-config stocks confirmation panel (§2-§5). Citation:
   `Vangja-project/REVIEW/PLAN.md:350-355`.
2. **Returns-based subset — `deferred`.** PLAN says "**optional**
   returns-based subset" (`Vangja-project/REVIEW/PLAN.md:350-355`) and
   PROTOCOL §2.3 (`Vangja-project/REVIEW/PROTOCOL.md:55-66`, quote at
   `:56-57`) states that retaining price levels is the frozen target and
   "Switching fully to returns is a different study and is not required." No
   bounded returns run is added:
   the pre-registered scaling-transform arm already occupies the single local
   experiment budget, and a returns study would change the target variable
   (a different study, not a sensitivity of the frozen one). Deferred, not
   silently dropped.
3. **Leave-one-stock-out indices — `infeasible`.** PROTOCOL §2.4
   (`Vangja-project/REVIEW/PROTOCOL.md:68-75`) requires constructing such
   indices "only if reliable historical weights and constituent data are
   available". The repository has frozen membership/availability only
   (`fixed_case_studies/stocks/provenance/availability_48.csv`, per-origin
   universe files) plus an explicitly approximate, not point-in-time 12-stock
   high-weight proxy (`fixed_case_studies/README.md:191-245` §3.6;
   `fixed_case_studies/stocks/config.py:41-45` `HIGH_WEIGHT_STOCKS`); it has
   no point-in-time weights/constituents dataset. No weights or indices are
   fabricated; the sub-item is recorded infeasible with these citations.

The author's reading is that **no protocol amendment is required**: P2-4
explicitly asks for the scaling-transform sensitivity, and the sensitivity arm
lives only in the new stage and its separate gitignored results tree; the
frozen protocol files, frozen confirmation cells, frozen config seeds/origins
and all sealed bundles remain byte-identical. The methodologist is asked to
confirm or reject this reading.

## 2. Frozen scaling chain (unchanged in the comparator arm)

The frozen stocks chain has two sequential stages, both training-only:

1. **Target -> S&P range alignment** — `fixed_case_studies/stocks/runner.py:110-138`
   (`rescale_dataset`). Let `S` be the context training `y` values of the
   origin's `^GSPC` window (`smp_train`), with training minimum
   `A = min(S)`, maximum `B = max(S)` (`runner.py:121`). For each target stock
   series `i`, training min/max `s_min, s_max` are computed
   (`runner.py:124-127`); if `s_max <= s_min` the series is left unchanged
   (`runner.py:128-129`). Otherwise both training and test values are mapped
   affinely:
   `y' = (y - s_min)/(s_max - s_min) * (B - A) + A`
   (`runner.py:130-137`). Test values use the **training** map only.
2. **Joint complete maxabs scaling** — `fixed_case_studies/stocks/runner.py:271-298`
   (`fit_target`, called by `run_cell` at `runner.py:373-376`). The target
   model uses `scaler="maxabs"`, `scale_mode="complete"`,
   `sigma_pool_type="individual"` (`runner.py:283-288`), receiving the source
   model's `t_scale_params` (`runner.py:288`) and, for transfer configs,
   `idata=source_model.trace` (`runner.py:292-293`). In `TimeSeriesModel.fit`
   the complete maxabs parameters are `y_min = 0` and
   `y_max = max |y'|` over the fitted target training frame
   (`src/vangja/time_series.py:502-522,581-589`). In the frozen arm, every
   non-flat target's training maximum is `B` and all S&P prices are positive
   (`A > 0`), so provided no flat series left unchanged exceeds `B`, the
   fitted target frame has `max|y'| = B` and hence
   `y_scale_params = {"scaler": "maxabs", "y_min": 0, "y_max": B}`.
3. **Source model** — `fixed_case_studies/stocks/runner.py:191-234`
   (`fit_source`) fits `^GSPC` with the same `scaler="maxabs"`,
   `scale_mode="complete"` (NUTS for confirmation, seeds
   `runner.source_seed_for`, `runner.py:479-485`). Its own maxabs parameters
   are also `y_min = 0, y_max = max|S| = B` (positive prices), so the source
   posterior draws used by `prior_from_idata` live in raw-context units
   divided by `B` (the same scaled space as the frozen transformed targets).
4. Scored space — `common.unit_metrics`
   (`fixed_case_studies/common.py:383-450`) computes each unit's Relative MAE
   in the fitted model's scaled space using `per_series_scale_params`
   (`common.py:336-354`) and excludes units whose scaled persistence MAE is
   `< REL_MAE_EPSILON = 1e-3` (`common.py:46`).

The comparator arm for every cell is the **frozen confirmation artifact
itself** (96 `units_*.csv` in
`.pi/state/worktrees/T-021/fixed_case_studies/stocks/results/confirmation/`),
verified cell-by-cell sha256 against committed
`fixed_case_studies/confirmation/cells.csv` and the sealed confirmation
manifest; no frozen cell is refitted or re-scored.

## 3. ONE pre-registered alternative scaling transform

We pre-register **exactly one** alternative arm,
**`moment_maxabs_aligned`** (transform version `1`). Only stage 1 of the chain
is replaced; stage 2 (`scaler="maxabs"`, `scale_mode="complete"`), the frozen
loader (`runner.load_origin_data`), origins, horizon 365, window 91,
`MIN_TRAIN_OBS = 50`, the four frozen `CONFIRMATION_CONFIGS` and their
`StockConfig` fields, model construction (`runner.build_target_model`),
target inference (`method="mapx"` via `runner.fit_target`), target seeds,
cached `^GSPC` NUTS source triples, data, metric and exclusions are identical.

### 3.1 Exact transform (training-only, deterministic)

For each origin, let `S` be `smp_train["y"]` (context training window) and
define training statistics (NumPy, `ddof=0`):
`M_S = mean(S)`, `D_S = std(S, ddof=0)`, `B_S = max |S|`.
For every target series `i` present in `stocks_train` with training values
`y_i`:
`mu_i = mean(y_i)`, `sigma_i = std(y_i, ddof=0)`.
- If `sigma_i` is finite and `> 0`:
  `u_i(t) = M_S + D_S * (y_i(t) - mu_i) / sigma_i` for every training and
  test timestamp `t` (training `mu_i, sigma_i`, applied to test unchanged).
- Flat-series fallback (matching the frozen transform's skip guard): if
  `sigma_i` is non-finite or `<= 0`, set `u_i(t) = y_i(t)` unchanged.
Define the single per-origin normalization constant
`K = max_j max_{t in train_j} |u_j(t)|` (finite, `> 0`; there is no extra
multiplier and no `c` factor), and define the transformed values
**`y'_i(t) = u_i(t)`** for both training and test. The alternative transform
is therefore the affine per-series moment map
`y' = M_S + D_S * (y - mu_i) / sigma_i` (training statistics), with flat
series left unchanged.

Only training data of the origin (and the context training window) enter
`M_S, D_S, B_S, mu_i, sigma_i, K`. No test value, future origin, alternative
arm or prior result is used. The function is a pure function of
`(smp_train, stocks_train, stocks_test)`.

**Preflight degenerate-input gate.** `--preflight` and `--plan` load all 24
planned origins through the frozen loader and check the transform on every
origin before any fit: all target `sigma_i` must be finite and `> 0` (no flat
series in the frozen panel), `D_S`, `B_S` and the denominator
`K = max_j max_t |u_j(t)|` must be finite and `> 0`, and every transformed
value must be finite. Preflight/plan record the per-origin triple
`(B_S, K, B_S/K)` and the per-series transform parameters in the plan and
manifest. If any origin fails, preflight/plan STOP BLOCKED naming the origin
and series; the flat-series fallback above is never silently used on the
frozen panel and would require a STOP and a new pre-registered design rather
than proceeding.

### 3.2 `y_scale_params` and the transferred prior's scaled units

The target fit is the frozen `runner.fit_target(cfg, stocks_train, source_model,
smp_train, seed=seed, method="mapx")` call. It applies `scaler="maxabs",
scale_mode="complete"` to the transformed target training frame. The complete
maxabs rule (`src/vangja/time_series.py:502-522,581-589`) sets
`y_scale_params = {"scaler": "maxabs", "y_min": 0, "y_max": max |y'|}`
and stores the **normalized** training values `y'/max|y'|`. Under §3.1 this is
`y_scale_params = {"scaler": "maxabs", "y_min": 0, "y_max": K}` and
normalized target values `u_i(t) / K`; the source model (fit with the same
maxabs complete rule on `S`) has `y_scale_params = {"scaler": "maxabs",
"y_min": 0, "y_max": B_S}` and normalized source values `S / B_S`. Both
models use the same frozen source `t_scale_params`.

**There is an expected per-origin prior-unit misalignment `B_S / K`.** The
transferred `prior_from_idata` draws (end-of-history slope and yearly Fourier
coefficients) are expressed in source normalized units `S / B_S` per
normalized-time unit, while the alternative target model's normalized values
are `u_i / K = (B_S / K) * (u_i / B_S)`. Whenever `K != B_S`, the transferred
slope/coefficient prior is applied in a target normalized space whose scale
differs from the source by the factor `B_S / K` (equivalently, the prior
coefficients are off by `K / B_S` in target normalized units). There is no
multiplicative `c` that removes this: `c` cancels in `maxabs` normalization
(`c u / max|c u| = u / max|u| = u / K`), so any common rescaling of `y'`
would only change `y_scale_params` and raw output presentation, never the
normalized model or the prior alignment. We therefore omit such a factor and
expose `B_S`, `K` and `B_S / K` per origin in the plan, manifests and README.

**Why the sensitivity is still meaningful.** The pre-registered question is
whether the frozen conclusions are an artifact of the incidental scaling chain,
not whether the source prior is exactly scale-invariant. This arm is an
alternative *pipeline*: it replaces the frozen range-alignment map with a
training-moment alignment map and then runs the unchanged frozen model,
priors, regularizers, initvals and metric. The resulting paired Relative-MAE
contrast is a descriptive summary of the full alternative pipeline (moment
alignment plus whatever prior-scale mismatch `B_S/K` it induces), with
`B_S/K` recorded so the mismatch is visible and never claimed away. It cannot
be interpreted as a pure "transform-only" effect isolated from prior units;
if the paired differences are negligible the frozen descriptive conclusion is
insensitive to this alternative scaling pipeline, and if they are not, the
contrast quantifies how much this incident choice matters under the frozen
model. Per-unit Relative MAE is a ratio of MAEs computed by the unchanged
`common.unit_metrics` formula in each arm's fitted normalized space (the
frozen arm's own `y_scale_params` is applied there); the metric is invariant
to a common positive affine rescaling of `y`,
prediction and persistence, so paired differences measure how the changed
training values alter the fitted MAP target (initvals, regularisation
distances, prior scores and the prior-scale mismatch above), not a change of
metric units.

### 3.3 What is deliberately not changed

Frozen configs (`seasonal_reg_on`, `no_transfer`, `transfer_only`,
`target_only` and all their fields), `CONFIRMATION_CONFIGS` order, origins,
seeds (`seed_for(oi, ci) = 42 + 100*oi + ci`; source seed
`source_seed_for(origin)`), horizon 365, window 91, `MIN_TRAIN_OBS = 50`,
`load_origin_data(..., max_stocks=None, horizon_days=None)`,
`runner.build_target_model`, `runner.fit_target` kwargs
(`scaler="maxabs"`, `method="mapx"`, `scale_mode="complete"`,
`sigma_pool_type="individual"`, `t_scale_params=source_model.t_scale_params`,
`random_seed=seed`, `idata=source_model.trace` when `tune_method` is set),
`predict(horizon=365)`, `common.unit_metrics`, the 24 cached `^GSPC` NUTS
source triples (byte-identical, read-only, never refit), and
`save_uncertainty=False`. No `--max-stocks`, `--horizon-days`, selection,
ranking, re-scoring or confirmation-stage option exists.

## 4. Panel, seeds, tags, sources and expected outputs

- **Panel:** the 24 frozen confirmation origins in
  `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` order
  (`2023-01-01` … `2023-12-01`, `2024-01-01` … `2024-12-01`) x the 4 frozen
  `run_pipeline.CONFIRMATION_CONFIGS` in their contract order
  (`seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only`)
  = **96 cells** for the single alternative arm. No origin/config subset is
  run in the experiment (origin subsets are allowed only for artifact-side
  pilot/smoke runs).
- **Seeds:** per-cell target seed `seed_for(oi, ci) = 42 + 100*oi + ci`
  (`runner.py:487-489`), identical to the frozen confirmation cells and with
  no seed averaging; source seed `source_seed_for(origin)` (`runner.py:479-485`),
  one per origin and constant across its four configs. The plan asserts all 96
  `(config, origin, seed)` tuples equal the frozen confirmation
  `cells.csv`.
- **Tags:** `tag = f"{config}__{origin}__seed{seed}__scaling_moment"`
  (`TAG_SUFFIX = "__scaling_moment"`, via `common.uncertainty_tag`), distinct
  from the frozen confirmation and sealed section11 tags. Aliases/stale tags
  or transform labels are rejected in plan/run/collect/check naming the cell.
- **Source cache:** the 24 cached `^GSPC` NUTS source triples (72 files:
  `.pkl`, `.json`, `.fit_info.json`) are copied read-only into the stage's
  separate results tree before the first fit, gated against the sealed
  section11 manifest (all 72 sha256 entries) and confirmation
  `source_fits.origins[*].fit_info_sha256` (24/24), and snapshot-compared
  before/after the run (byte-identical entries and digest; a missing,
  mismatched or stray triple refuses to run; no new source file is created;
  the stage never calls `fit_source`).
- **Alternative result artifacts (gitignored results tree):** for each cell,
  `fixed_case_studies/stocks/results/scaling_sensitivity/` contains
  `manifest_<tag>.json`, `units_<tag>.csv`, `forecasts_<tag>.csv` (written
  through `common.record_artifact` with `stage="scaling_sensitivity"`,
  `save_uncertainty=False` and extra provenance recording transform name,
  transform version/parameters digest, source triple digests, frozen
  comparator units digest and `transform_params_sha256`), plus
  `source_cache/` (72 files), `source_cache_snapshot_pre.json`,
  `source_cache_snapshot_post.json`, `run_context.json`, `progress.json`,
  and `failures.csv` only if a fit fails. Per-cell checkpoints are
  manifest+units (a cell is complete only when manifest, units and forecasts
  all exist and validate); `--resume` skips complete cells, validates them
  and writes no duplicate rows/files.
- **Frozen comparator:** 96 `units_*.csv` from the T-021 results tree are read
  read-only and verified cell-by-cell sha256 against
  `fixed_case_studies/confirmation/cells.csv` `units_sha256` (96/96); a
  mismatch refuses collect/check naming the cell.
- **Committed thin bundle** `fixed_case_studies/scaling_sensitivity/`:
  `DESIGN.md`, `DESIGN.sha256`, `README.md`, `cells.csv` (96 rows, one per
  alternative cell: `origin, config, seed, source_seed, transform, tag,
  n_units, n_excluded, n_failures, median_rel_mae, units_sha256,
  manifest_sha256, forecasts_sha256, comparator_units_sha256, fit_run_commit`),
  `arm_summary.csv` (one row per arm x scope: `scope` in `{pooled}` plus the
  four config names, `config` = `all` for `pooled` or the config name;
  columns `arm, transform, scope, config, n_cells, n_units, n_excluded,
  n_failures, median, mean, q1, q3, prop_below_1`, each on that arm's own
  retained units; 10 rows total for the two arms),
  `paired_summary.csv` + `paired_summary.json`,
  `per_origin_summary.csv`, `scope_decisions.csv`, `accounting.csv`,
  `failures.csv` (header-only if zero), `MANIFEST.json` and `SHA256SUMS`.
  No raw units/forecasts/predictive/source pickles or other raw payloads are
  committed.

The stage `--plan` enumerates the exact 96 cells with `seed`, `source_seed`,
source stem and triple digests, transform declaration, expected artifacts and
expected counts, and writes byte-identical `plan.json`/`plan_manifest.json` on
repeated runs.

## 5. Primary endpoint, paired summary and dependence stance

- **Unit:** one `(series x origin x config)` row — the frozen `common.unit_metrics`
  output. `Relative MAE` is computed by `common.unit_metrics` in each arm's own
  fitted scaled space with the frozen `REL_MAE_EPSILON = 1e-3` exclusion rule
  (`common.py:46,383-450`); no metric, epsilon or exclusion definition changes.
- **Per-arm summaries:** `common.aggregate_rel_mae`
  (`common.py:546-569`) gives `n_units`, `n_excluded`, median, mean, Q1, Q3
  and `prop_below_1` for the frozen comparator and for `moment_maxabs_aligned`
  on each arm's own retained units (overall `scope=pooled, config=all` across
  all 96 cells and per config `scope=<config>, config=<config>`), in
  `arm_summary.csv`. Columns: `arm, transform, scope, config, n_cells, n_units,
  n_excluded, n_failures, median, mean, q1, q3, prop_below_1` (10 rows: 2 arms
  x (pooled + 4 configs)).
- **Paired difference:** `diff = rel_mae(alternative) - rel_mae(frozen)` on
  units that are present in both arms and have finite, non-excluded
  `rel_mae` in both. Positive means the alternative transform has higher
  Relative MAE (worse) than the frozen transform on that unit. Units present
  in only one arm, or excluded in either arm, are counted in
  `accounting.csv`/`paired_summary.csv` (`n_unpaired_*`,
  `n_excluded_*`) and never silently dropped.
- **Paired summary fields** (`paired_summary.csv`, one row per config plus
  one `pooled` row): `scope, config, n_paired_units, n_excluded_frozen,
  n_excluded_alternative, n_unpaired_frozen, n_unpaired_alternative,
  frozen_median, frozen_mean, frozen_q1, frozen_q3, frozen_prop_below_1,
  alt_median, alt_mean, alt_q1, alt_q3, alt_prop_below_1,
  median_paired_diff, mean_paired_diff, q1_paired_diff, q3_paired_diff,
  prop_paired_diff_lt_0, sign_agreement`. The frozen/alternative
  median/mean/Q1/Q3/`prop_below_1` fields inside `paired_summary` are computed
  on the **paired (retained in both arms) unit set only**, so they and
  `sign_agreement` are directly comparable; `arm_summary.csv` separately
  reports each arm's own retained set (which may differ once exclusions
  differ). `sign_agreement` is `True` iff
  `sign(median_paired_diff) == sign(alt_median - frozen_median)`; zero signs
  agree. The `pooled` paired row is the **primary descriptive summary**;
  per-config and per-origin rows are secondary, with no selection among rows.
  `paired_summary.json` records the same rows plus the transform/unit/
  definition metadata and the dependence caveat.
- **Per-origin summary:** 24 rows (one per frozen origin, pooled over the four
  configs, on the paired set) with `origin, n_paired_units, frozen_median,
  alt_median, median_paired_diff, mean_paired_diff, prop_paired_diff_lt_0,
  sign_agreement`; secondary, no origin-level inference.
- **Dependence / descriptive stance:** the 96 cells and ~45,684 units are
  strongly dependent (the same ~472 target series repeated over 24 origins
  whose 365-day horizons overlap in monthly steps and share market shocks, and
  four configs sharing the same cached source per origin). The four configs
  are pre-registered comparisons, not independent replicates. All summaries
  are **descriptive only**: per PROTOCOL §9 (`Vangja-project/REVIEW/PROTOCOL.md
  §9`) no pooled significance test is appropriate and no block bootstrap or
  other resampling/inference is performed because no inferential claim is
  made. No confidence interval, p-value, multiplicity adjustment, standard
  error, causal claim, selection, ranking or re-scoring is computed or
  claimed. The primary summary is the `pooled` paired median difference and
  sign agreement (with the full distribution fields); the arm
  medians/means/IQR/prop_below_1 are reported so a difference of medians and a
  median of paired differences can be compared and any sign disagreement is
  visible.

**Estimand clarification.** Per-unit Relative MAE is invariant to a common
positive affine rescaling of `y`, prediction and persistence, but the two
arms apply different per-series affine maps while the transferred priors,
regularisation targets and MAP initvals stay fixed in scaled units and the
moment-aligned arm carries the per-origin prior-scale factor `B_S/K` (§3.2).
The estimand is therefore the full alternative scaling pipeline (moment
alignment x fixed-prior/regulariser/initval interaction and any `B_S/K`
prior-scale mismatch), not a prior-free "pure scaling" effect.

## 6. Availability, exclusions, failures and accounting (no silent drops)

- The frozen loader `runner.load_origin_data(..., max_stocks=None,
  horizon_days=None)` is used unchanged; the frozen 37 missing tickers
  (`confirmation/MANIFEST.json` `availability.missing_tickers`, 22 absent at
  all 24 origins) remain recorded as availability outcomes, never dropped,
  imputed or refetched. Each alternative cell manifest carries its
  `extra.availability` from that loader.
- Exclusion rule: a unit is excluded in an arm when its scaled persistence MAE
  is `< 1e-3` (`common.unit_metrics`); excluded counts are reported per arm
  and per paired row, and paired units require finite non-excluded relative
  MAE in both arms. Because the two arms use different scaled spaces, their
  exclusion counts may differ; both are reported, never reconciled silently.
- Failures: a failed target fit is recorded through `common.record_failure`
  in `failures.csv` (study, stage, origin, config, seed, error, message,
  traceback, at) and the run stops on the failed cell (the pre-registered
  behavior: zero hidden failures, never repaired or silently skipped; the
  committed `failures.csv` is header-only iff zero). The planned outcome is
  96/96 cells with manifest+units+forecasts and zero failures; if any failure
  occurs it is reported in `failures.csv` and README.
- `accounting.csv` schema: `item, count, expected, status, detail` recording
  planned/observed cells (96), per-config observed cells (24 each), total
  units per arm, excluded units per arm, paired units, unpaired units
  decomposed into `excluded_frozen`, `excluded_alternative` and `absent` (the
  last must be 0), failures (0), hidden failures (0), source-cache pre/post
  digest match, frozen comparator units verified (96/96), and availability
  missing tickers count (37). `n_unpaired_*` in `paired_summary.csv` counts
  units present in one arm but not paired for any reason, and is reconciled
  against the explicit exclusion/failure/absent accounting; `--check` fails
  only on unpaired units not explained by that accounting. `--collect` and
  `--check` refuse any partial result with `observed_cells < 96` or any failed
  cell (the committed bundle is all-or-nothing, never success-only).

## 7. Thin-bundle / fixed-point / `--check` contract

- The committed bundle is the thin bundle listed in §4 plus `MANIFEST.json`
  and `SHA256SUMS`. `MANIFEST.json` records `schema`, `task_id`,
  `base_sha`, `code_head_sha`, `fit_run_commit`, exact preflight/plan/run/
  collect/check commands and run env/argv, seeds, `DESIGN.md` sha, input
  digests (stocks config, origins+sidecar, confirmation manifest/cells/
  SHA256SUMS, all sealed bundles, T-021 data tree digest and universe
  cross-check, T-021 source-cache digest/files and fit_info matches, frozen
  comparator units verified, `(B_S, K, B_S/K)` per origin, machine-local
  paths/recipe), payload digests
  per cell (units/manifest/forecasts plus transform params digest), counts,
  transform declarations, scope decisions (`scope_decisions.csv` schema:
  `item, status, citations, reason, evidence`; one row each for
  `scaling_transform`, `returns_based_subset`, `leave_one_stock_out_indices`),
  non-claims and the fixed-point statement.
- **Clean-clone / machine-local limitation.** The raw alternative units,
  forecasts, manifests, source cache and frozen comparator units live in
  gitignored machine-local trees (`.pi/state/worktrees/T-021/...` and this
  task's gitignored results tree); a clean clone has only the committed thin
  bundle and cannot re-hash those payloads or rerun table recomputation from
  them. In that case `--check` still verifies the committed inputs, tables,
  accounting, `DESIGN`/`MANIFEST`/`SHA256SUMS` fixed point, and reports
  `machine_local_inputs_present=false` / `tables_recomputed_from_results=false`
  (never silently claiming recomputation). In this workspace the
  machine-local trees are present and are verified/recomputed.
- **Fixed point:** `MANIFEST.json` + `SHA256SUMS` are the only self-excluded
  files. Every other bundle file (including `README.md`, `DESIGN.md`,
  `DESIGN.sha256`, all CSV/JSON tables) is listed in `SHA256SUMS`;
  `MANIFEST.tables` records the CSV/JSON table digests and `README.md` is
  regenerated deterministically from `MANIFEST.json` + tables. A coordinated
  rewrite of tables+MANIFEST+README+SHA256SUMS shares the disclosed
  fixed-point ceiling of the other frozen bundles.
- `--check` verifies: `DESIGN.md` sha against `DESIGN.sha256` and the frozen
  design constant; SHA256SUMS file set and every file digest; MANIFEST schema/
  identity; recorded table digests; input hashes (including sealed-bundle
  SHA256SUMS green, data/source/frozen-units trees when present machine-locally;
  in a clone without gitignored trees it records
  `machine_local_inputs_present=false` and still verifies all committed inputs
  and the fixed point); committed table row/column/label/transform/seed/tag
  semantics and accounting; deterministic byte-identical recomputation of all
  tables+paired JSON from the machine-local results tree when present (naming
  the first missing/extra/tampered row or cell); deterministic README
  regeneration; and rejection of forbidden selection/ranking/re-scoring/
  confirmation-write flags or labels. It exits non-zero naming the row/cell on
  any tamper/mismatch and **never writes the results tree**. `--collect` is
  deterministic (two runs byte-identical) and `--check` is green on the
  committed bundle. Red-before probes (missing cell/input naming it; tampered
  committed table/digest naming the row; stale/forbidden transform/label/seed/
  tag mismatch naming the cell) are archived under
  `.pi/artifacts/tasks/T-039/`, then the clean state is restored and shown.

## 8. Explicit non-claims and inherited limitations

This sensitivity makes **no** claim of confirmation, new confirmation result,
accuracy improvement/degradation, best-configuration selection, ranking,
re-scoring, statistical significance, confidence interval or multiplicity,
causal effect, generalisation to a population, calibration, coverage,
interval validity, CRPS, PIT, sharpness, covariance/joint-transfer,
seed-distribution/uncertainty, §11 posterior predictive, seasonal-potential
validity/smoothing, negative-transfer regime, negative-control, parametric-
sensitivity/moment-matching validation, returns/subset performance, or
leave-one-stock-out index result, and no `paper/**` or `CLAIMS.json` edit.
Frozen confirmation numbers are unchanged (only read and digest-verified);
the frozen-confirmation conclusion is neither re-scored nor replaced by this
post-hoc descriptive sensitivity.

Inherited limitations, stated explicitly: the 24 cached `^GSPC` NUTS sources
are under-mixed per the sealed confirmation manifest `source_fits` block
(`diagnostics_note`: "every source fit is under-mixed ... what is measured is
the accuracy achieved with those priors, not the transfer strength or its
uncertainty"; `max_r_hat_range` up to `1.459462`, `min_ess_bulk_range` down to
`4.354640`). They are reused **identically** in both arms, so the sensitivity
contrast conditions on fixed under-mixed priors and makes no
source-posterior, posterior-validity, transfer-strength or covariance claim.
The moment-aligned arm additionally carries the per-origin prior-scale factor
`B_S/K` disclosed in §3.2; it is reported, not corrected. The stocks targets
inherit S&P mechanical overlap (PROTOCOL §2.4) and
survivorship/missing-data limitations; the frozen 37 missing tickers are
recorded availability outcomes (22 absent at all 24 origins), and the B-07
missing-ticker cause (provider-rate-limit vs delisting) is unresolved, not
established as pure delisting. The high-weight list is an approximate, not
point-in-time proxy, and no weights/indices are fabricated. P2-4's scope is
reported exactly as pre-registered here (scaling transform run descriptively;
returns subset deferred; leave-one-stock-out infeasible), never overstated;
P2-3/B-05/B-06 remain incomplete until PAPER.

## 9. Compute plan, single active job, and stop conditions

- **One local detached experiment (CPU, 1 core)** runs the full 96-cell arm
  via `fixed_case_studies/stocks/17_scaling_sensitivity.py --run --resume
  --progress-file fixed_case_studies/stocks/results/scaling_sensitivity/progress.json`
  with thread env `OMP/OPENBLAS/MKL/NUMEXPR=1`, `JAX_PLATFORMS=cpu`,
  `PYTHONUNBUFFERED=1` and the prior-stage XLA single-thread flag. Resources
  requested: `{kind: local, device: cpu, cores: 1, wallClockHours: 6,
  noProgressMinutes: 30}`. Exactly one job; if any experiment is active at
  work start, stop and report the wait. No network, GPU or HPC. The job
  command has no selection/ranking/re-scoring/confirmation/override flags.
- **Sizing gate before queueing:** a measured one-cell pilot (origin
  `2023-01-01`, config `seasonal_reg_on`, seed 42) in an artifact-side results
  directory records its elapsed time and projects total wall time by
  `96 x cell_seconds`; if the projection exceeds 6 h, STOP BLOCKED with the
  measured cost and smallest decision instead of queueing. A SIGTERM + resume
  smoke test (2-cell control flow: one completed cell skipped on resume, the
  next completes, no duplicate rows) is archived before queueing.
- **Stop conditions:** frozen-bundle/input/registry/design sha red;
  missing/mismatched data tree, universe files, source cache/fit_info, frozen
  units or sealed bundle; active experiment at start; methodologist requires
  a protocol amendment/frozen edit/source refit or rejects the design; pilot
  or resume smoke fails; projected wall time > 6 h; tamper red-before or
  `--check` fails; any re-audit row status would flip -> STOP BLOCKED with the
  smallest decision/evidence. Never weaken a criterion to pass.
