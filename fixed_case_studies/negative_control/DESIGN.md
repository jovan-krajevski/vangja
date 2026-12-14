# Negative-control sensitivity: gold (GC=F) vs S&P 500 (^GSPC) transfer on the frozen high-weight subset

- **Task:** T-029 (P1-9), plan item `Vangja-project/REVIEW/PLAN.md:296-301`.
- **Design status:** pre-registered **before any real fit** in this task. This
  file's sha256 is committed as `fixed_case_studies/negative_control/DESIGN.sha256`;
  the plan and every run check the sidecar and refuse a mismatch.
- **This is not a protocol amendment and not a new confirmation scoring run.**
  It is the targeted sensitivity already named in `fixed_case_studies/README.md`
  §3.4 and §3.6 and frozen in `fixed_case_studies/stocks/config.py`.

## 1. Question and scope

The S&P 500 mechanically contains many of the stocks it is used to forecast:
transfer from `^GSPC` to a constituent is not transfer from a non-constituent
series. P1-9 asks whether the S&P-transfer result is sensitive to that overlap
by comparing transfer from a weakly-related, non-constituent context series,
gold futures (`GC=F`), with S&P-transfer on the same target subset and the same
origins. `GC=F` is a weakly-related/non-constituent context, not proven
"unrelated".

This design is a **descriptive negative-control sensitivity**. It does not
select, rank or re-score a configuration, does not change the frozen
confirmation panel or its reported numbers, and does not make a new
confirmation, significance, calibration, covariance or uncertainty claim.
Both arms are `main`-style configurations (`fs_loss_factor=0.0`), not the
selected `seasonal_reg_on` configuration (`fs_loss_factor=1.0`); the result
characterises only this frozen matched context-swap pair and cannot be cited
as evidence about the `seasonal_reg_on` confirmation headline.

## 2. Arms and context substitution (frozen registry, read-only)

Exactly two arms, both already frozen in
`fixed_case_studies/stocks/config.py:216-246` and never edited:

| Order | Arm (`config`) | `StockConfig` | Context series | Difference |
|---|---|---|---|---|
| 0 | `transfer_gold` | `CONFIGS["transfer_gold"]` (`negative_control=True`, `high_weight_subset=True`) | `GC=F` (`NEGATIVE_CONTROL_TICKER`) | negative-control context |
| 1 | `transfer_gold_smp` | `CONFIGS["transfer_gold_smp"]` (`high_weight_subset=True`) | `^GSPC` (`CONTEXT_TICKER`) | matched comparator |

The two configs have identical model settings: `tune_method="prior_from_idata"`,
`lt_loss_factor=1.0`, `fs_loss_factor=0.0`, `lt_pool="partial"`,
`fs_pool="partial"`, `lt_shrinkage=100`, `fs_shrinkage=100`,
`include_context_group=False`, `n_changepoints=25`. Both arms are MAP targets
(`method="mapx"`) with NUTS context/source fits.

**What differs is the frozen pipeline with the context substituted, not only a
source prior.** `runner.run_cell` calls `rescale_dataset(smp_train, ...)`
(`runner.py:112-142`, called at `runner.py:362`), mapping every target into the
context training window's min/max, and `fit_target` passes the source
`t_scale_params` (`runner.py:288`). Swapping the context therefore also
changes the target's numerical scaling, the time axis, and the effective
prior/shrinkage strength, and the target MAP cell seed differs by arm
(`seed_for(oi, 0)` vs `seed_for(oi, 1)`; source seeds are shared). The estimand
is the contrast between the frozen pipeline using `GC=F` as context (GC=F
source + GC=F-range target rescale) and the frozen pipeline using `^GSPC`
(^GSPC source + ^GSPC-range target rescale). The coupling is inherited from the
frozen `runner.py` and cannot be removed without editing it (prohibited). To
make the coupling auditable, `availability.csv` records each origin/arm context
training-window min/max (`context_train_min_*` / `context_train_max_*`).

The stage label is `negative_control` everywhere (`common.unit_metrics`,
`record_artifact`, `record_failure`), never `confirmation`. `SELECTED_CONFIG`
remains `seasonal_reg_on`; `MAIN_MATRIX`, `CONFIRMATION_CONFIGS`,
`FINALIST_PAIRS`, `TARGETED`, `stocks/config.py` and
`fixed_case_studies/run_pipeline.py` are not changed.
`transfer_gold`/`transfer_gold_smp` are not added to any selection matrix.

## 3. Origins, horizon and target rule

- **Origins:** exactly the 24 frozen confirmation origins in
  `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` (2023-01-01 ..
  2024-12-01, monthly; sha256
  `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0`,
  checked against its `.sha256` sidecar on every preflight/plan/run/check).
  No development origin is used. The origins are already-scored confirmation
  origins; this task adds a targeted sensitivity analysis on them, not a new
  confirmation evaluation.
- **Horizon and windows:** frozen `HORIZON_DAYS = 365`, target window
  `TARGET_WINDOW_DAYS = 91`, context window `CONTEXT_WINDOW_DAYS = 1460`,
  `MIN_TRAIN_OBS = 50`, trading days only (`interpolate=False`), all inherited
  from `config.py`/`runner.py`. No `--horizon-days`, `--max-stocks` or other
  target/horizon override is implemented for this stage. The only
  pilot/smoke selector is a plan-cell subset (`--origins`/`--configs` naming
  planned cells); it can never subsample tickers or shorten the horizon.
- **Targets:** the frozen `HIGH_WEIGHT_STOCKS` list of 12 tickers
  (`stocks/config.py:41-44`: `AAPL`, `MSFT`, `AMZN`, `NVDA`, `GOOGL`, `META`,
  `BRK-B`, `TSLA`, `AVGO`, `LLY`, `JPM`, `XOM`) intersected with each origin's
  frozen universe CSV `fixed_case_studies/stocks/data/universe/universe_<origin>.csv`.
  Targets are sorted lexicographically for deterministic plan/run order.
  The expected intersection is 12/12 at every origin; any ticker absent from
  an origin's universe or absent from that origin's train/test data is
  recorded in `availability.csv` (`missing_from_universe`,
  `missing_from_train_or_test`), never silently dropped and never replaced.
  The high-weight list is a frozen approximation of index importance
  reflecting full-period mega-cap knowledge, not a point-in-time weight table;
  its level, and any population overlap effect, are not interpretable — only
  the paired contrast within this subset is. This limitation is disclosed in
  the bundle README.

## 4. Seeds, sources and cache isolation

- **Seed policy (frozen):**
  - `BASE_SEED = 42` (`common.py:50`).
  - Origins are ordered ascending as in the frozen origins file; origin index
    `oi = 0..23`. Arms are ordered `transfer_gold` (`arm_index=0`),
    `transfer_gold_smp` (`arm_index=1`).
  - **Cell seed** = `runner.seed_for(oi, arm_index) = 42 + 100*oi + arm_index`.
    This is passed to `runner.run_cell(..., seed=cell_seed)` -> target MAP
    `random_seed`. It is recorded per cell in `plan.json` and `cells.csv`.
  - **Source seed** = `runner.source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1)`.
    The same source seed is used at an origin in both arms; the target MAP
    cell seed differs by arm per the rule above, and context substitution also
    changes the target rescaling/time scaling (section 2), so the contrast is
    the frozen pipeline with the context substituted, not a pure source-prior
    intervention (the posterior draws are likewise different fits of
    different context data).
- **Source method:** `source_method="nuts"` through `runner.run_cell` ->
  `runner.load_or_fit_source` -> `fit_source`: 2 chains, 500 tune + 500 draws,
  `nuts_sampler="nutpie"`, `target_accept=0.9` (frozen runner defaults; no
  change to `runner.py`).
- **Inherited source under-mixing (disclosed, not repaired):** the frozen
  `confirmation/MANIFEST.json:source_fits` records that all 24 `^GSPC` NUTS
  source fits are under-mixed (max R-hat 1.074-1.459, min ESS-bulk 4.35-37.7,
  974-992/1000 max-tree-depth hits, 0 divergences). The new `GC=F` sources use
  the same frozen 2 x 500 settings and are likewise not convergence-gated.
  Source diagnostics for both arms are reported in the bundle
  (`source_diagnostics.csv`), MANIFEST and README. No convergence,
  prior-uncertainty or posterior-stability claim is made, and no source is
  refit or selected on the basis of its diagnostics (in particular no `^GSPC`
  refit).
- **`^GSPC` source cache reuse:** the 24 frozen cached NUTS triples
  (`source__<origin>__nuts__seed<seed>.pkl`, `.json`, `.fit_info.json`) are
  copied read-only into the comparison arm's cache directory
  `fixed_case_studies/stocks/results/negative_control/transfer_gold_smp/source_cache/`.
  Preflight verifies all 24 triples are present and that every recorded
  `fit_info_sha256` equals `confirmation/MANIFEST.json:source_fits.origins[*].fit_info_sha256`.
  No `^GSPC` source is refitted, and no cache file is added or rewritten.
- **`GC=F` source fits:** the negative-control arm's cache directory
  `fixed_case_studies/stocks/results/negative_control/transfer_gold/source_cache/`
  starts empty; running the 24 `transfer_gold` cells fits 24 new NUTS sources
  on `GC=F` (same frozen `fit_source` configuration and source seed rule).
- **Cache isolation (critical, hard pre-run gate):** `runner.load_or_fit_source`
  caches by `source__<origin>__<method>__seed<seed>` and does **not** include
  the context ticker. Each arm therefore has its own `out_dir` and
  `source_cache`:
  - `fixed_case_studies/stocks/results/negative_control/transfer_gold/` and
    `.../transfer_gold/source_cache/` (GC=F arm);
  - `fixed_case_studies/stocks/results/negative_control/transfer_gold_smp/` and
    `.../transfer_gold_smp/source_cache/` (^GSPC arm).
  The two arms never share an output or cache directory. `--run` refuses to
  start any cell unless the DESIGN sidecar matches and preflight verifies all
  24 `^GSPC` cache triples are present and digest-matched to
  `confirmation/MANIFEST.json` (and the `GC=F` cache is empty before the first
  `GC=F` fit); without this gate a missing `^GSPC` triple would trigger a
  `^GSPC` refit/overwrite under the context-blind cache tag.
- **Isolation proof (required before collecting):** the sha256 of all 24
  `^GSPC` cache triples is identical before and after the run; the 24 new
  `GC=F` triples exist and their digests are disjoint from the `^GSPC` cache
  digests; every one of the 48 cell manifests records
  `extra.context == "GC=F"` for `transfer_gold` and `extra.context == "^GSPC"`
  for `transfer_gold_smp`. `--collect`/`--check` reject a manifest whose
  context does not match its arm and name the cell.

## 5. Primary endpoint and primary contrast (pre-specified)

- **Unit:** target stock × forecast origin.
- **Metric:** Relative MAE against persistence (`MAE(model)/MAE(persistence)`)
  computed in the same scaled space used for fitting, with the frozen
  denominator exclusion rule: a unit whose scaled persistence MAE is
  `< REL_MAE_EPSILON = 1e-3` is excluded from the relative-MAE aggregate,
  counted in `n_excluded`, and never clipped or silently dropped.
  Per-unit metrics come from `common.unit_metrics` via `runner.run_cell`;
  persistence is the last training value carried forward. Because the target
  scaling is context-dependent (section 2), the epsilon rule is evaluated in
  each arm's scaled space and exclusions need not be arm-invariant. Context
  series never enter any target aggregate: `common.CONTEXT_SERIES` only lists
  `{"source", "^GSPC"}`, not `GC=F`, so `--plan/--run/--collect/--check`
  explicitly assert that the target set excludes both `GC=F` and `^GSPC`, and
  reject/flag any units row containing either context series (covered by a
  test).
- **Primary endpoint (per arm):** median Relative MAE across all target ×
  origin units of that arm, computed by `common.aggregate_rel_mae` together
  with mean, q1, q3 (IQR), `prop_below_1`, `n_units`, `n_excluded`, and the
  arm's failure count in `summary_by_arm.csv`.
- **Primary contrast:** the paired per-unit difference
  **`diff_rel_mae = transfer_gold - transfer_gold_smp`** (gold-context arm
  minus S&P-context arm; negative means the gold-context arm has lower
  Relative MAE, positive means it has higher Relative MAE), on the
  inner-joined set of units present and non-excluded in both arms, using
  `stage_filter="negative_control"`. It is computed by
  `common.paired_transfer_comparison(units, "transfer_gold", "transfer_gold_smp", stage_filter="negative_control", n_iter=2000, seed=0)`:
  - paired rows in `paired_gold_vs_smp.csv` with
    `transfer_rel_mae` = `transfer_gold` and `no_transfer_rel_mae` =
    `transfer_gold_smp` (the shared helper's column names; the JSON records
    the concrete arm mapping and the direction);
  - **paired-unit accounting (pre-specified because the helper inner-joins and
    `dropna()`s):** `paired_gold_vs_smp.json` reports per-arm `n_units`,
    `n_excluded`, `n_failures` (overall and paired-subset arm medians
    alongside the arm-level medians), `n_paired_units` (expected 288 = 12
    stocks × 24 origins if complete and no exclusions) and
    `n_dropped_unpaired` (units present/non-excluded in only one arm), so
    dropped/unpaired units are counted, never silent;
  - **two-way block bootstrap** over stocks and origin blocks: resample the
    unique series (stocks) with replacement and the unique half-year origin
    blocks (`common.add_origin_block(block_by="half_year")`: 2023-H1,
    2023-H2, 2024-H1, 2024-H2; **4 blocks** in this panel) with replacement,
    2000 iterations, seed 0; each iteration recomputes the median paired
    difference; report the percentile 2.5% and 97.5% interval (`ci_2p5`,
    `ci_97p5`), the bootstrap median (`median_diff`), `n_iter`,
    `prop_diff_lt_0`;
  - **exact helper semantics:** `common.two_way_block_bootstrap` draws
    series/blocks with replacement and then subsets via `.isin`, so duplicate
    multiplicities collapse (~63% unique subsample) and the interval
    understates spread; the 365-day horizons overlap across adjacent blocks.
    `ci_2p5`/`ci_97p5` are therefore labelled **descriptive intervals**, not
    95% confidence intervals, and `prop_diff_lt_0` is a replicate fraction,
    not a p-value. `negative_transfer_rate` is the share of paired units with
    `diff_rel_mae > 0` (gold-context arm has higher Relative MAE than the
    S&P-context arm); `prop_units_transfer_better` is the share with
    `diff_rel_mae < 0`;
  - **Labelling:** descriptive only. With only four half-year origin blocks,
    the block bootstrap has coarse resolution; no p-value, no formal
    significance claim, no confidence-level claim that a difference is
    non-zero, and no configuration selection or ranking is made. The JSON
    records `"label": "descriptive_only"`,
    `"formal_significance_claim": false`, the exact bootstrap parameters and
    the paired-unit accounting.
  - **Pre-registered falsifier/reading:** if `median_paired_diff` is
    approximately 0 with `prop_units_transfer_better` approximately 0.5 and no
    systematic block direction, the reading that S&P-transfer accuracy is
    driven by mechanical S&P overlap is **not supported** by this sensitivity;
    a large positive median paired diff with `negative_transfer_rate` near 1
    is **consistent with** overlap contributing. Neither outcome proves or
    disproves the overlap effect (descriptive only).

## 6. Secondary descriptive cuts (pre-specified, secondary only)

All secondary cuts use the same units, the same frozen ε rule and the same
paired difference direction; they are descriptive and carry no multiplicity
adjustment or significance claim:

- **Per origin block** (`per_origin_block_summary.csv`): the four half-year
  blocks; `n_origins`, `n_paired_units`, arm medians, median paired diff,
  share diff < 0, negative-transfer rate.
- **Per stock** (`per_stock_summary.csv`): each of the 12 target tickers;
  `n_origins`, `n_paired_units`, arm medians, median paired diff, share
  diff < 0, negative-transfer rate.
- **Per origin** (`per_origin_summary.csv`): each of the 24 origins; arm
  medians, `n_units` per arm, `n_paired_units`, median paired diff, share
  diff < 0, negative-transfer rate.
- **Overall negative-transfer rate** is reported in
  `paired_gold_vs_smp.json` and `summary_by_arm.csv`-adjacent prose.

## 7. Availability and failure accounting

- **Availability** (`availability.csv`, one row per origin): `universe_size`,
  `n_high_weight_frozen` (= 12), `n_in_universe`, `n_requested`,
  `n_used`, `n_missing`, the missing ticker lists
  (`missing_from_universe`, `missing_from_train_or_test`) and the
  context training-window min/max per arm
  (`context_train_min_transfer_gold`, `context_train_max_transfer_gold`,
  `context_train_min_transfer_gold_smp`, `context_train_max_transfer_gold_smp`)
  so the context-dependent rescaling coupling is auditable. Missing tickers
  are recorded and reported; they are never silently dropped and never
  replaced. Target availability is recorded from the cell manifests' frozen
  `availability` block (the runner's `n_available_train_and_test`,
  `missing_from_train_or_test`), and is expected to be identical across the
  two arms because the target rule is identical.
- **Failures:** every failed fit is recorded by the runner's
  `common.record_failure` in that arm's results directory and copied
  verbatim into the bundle's `failures.csv` (header-only when zero). Failure
  rows are never repaired, dropped or hidden. `cells.csv` has one row for each
  of the 48 planned cells with `n_failures`; a cell with a complete
  `manifest_<tag>.json` + `units_<tag>.csv` + `forecasts_<tag>.csv` is a
  completed cell, and a cell with a failure row but no complete artifact is
  reported with its failure count and blank metrics. `--collect`/`--check`
  refuse a plan cell that has neither a complete artifact nor a recorded
  failure (naming the missing cell).
- **Binary outcome:** success means 48/48 cells have manifest + units +
  forecasts with zero hidden failures; if not, the failures are reported in
  `failures.csv` and in the bundle README and are not "repaired" by
  post-hoc tolerance or exclusion changes.

## 8. Stage, plan, checkpoint and bundle contract

- **Stage script:** `fixed_case_studies/stocks/05_run_ablations.py`.
- **`--plan`:** enumerates exactly 48 cells = 24 origins × 2 arms, with
  deterministic tags, contexts, cell/source seeds, target lists and per-arm
  output/source-cache paths, and writes a deterministic `plan.json` plus a
  gate-shaped `plan_manifest.json` (design sha256, config/stage/runner hashes,
  data/origins digests, counts). It fits nothing, loads no data, and cannot
  select/rank/re-score a configuration.
- **`--run`:** executes the plan cells through `runner.run_cell` (no source
  refit for `transfer_gold_smp`, no `save_uncertainty`, no
  `horizon_days`/`max_stocks` override, stage `negative_control`), with the
  existing per-cell checkpoint rule (`manifest_<tag>.json` + `units_<tag>.csv`
  present -> cell skipped/reused). `--resume` is the default resume path.
  Writes only under `fixed_case_studies/stocks/results/negative_control/`
  (gitignored results tree). Plan-cell subset flags (`--origins`/`--configs`)
  exist only for the pre-queue pilot and resume smoke test; they select whole
  planned cells (never target or horizon subsampling), cannot change seeds,
  paths or metrics, and the bundle requires all 48 cells.
- **`--collect` / `--check`:** builds the thin committed bundle under
  `fixed_case_studies/negative_control/` (`README.md`, `DESIGN.md`,
  `DESIGN.sha256`, `cells.csv`, `availability.csv`, `summary_by_arm.csv`,
  `paired_gold_vs_smp.csv`, `paired_gold_vs_smp.json`,
  `per_origin_summary.csv`, `per_origin_block_summary.csv`,
  `per_stock_summary.csv`, `source_diagnostics.csv`, `failures.csv`,
  `MANIFEST.json`, `SHA256SUMS`). `source_diagnostics.csv` reports the
  recorded `fit_info.mcmc_diagnostics` for the 24 `^GSPC` and 24 `GC=F` source
  fits (per arm and origin), with the inherited under-mixing disclosed, never
  used to refit/select. No raw per-cell payload, units file, forecast file or
  source pickle is committed. `--check` verifies file digests, counts, DESIGN sidecar, context
  and cache isolation, and — when the results tree is present — recomputes the
  tables from the per-cell units via `common.aggregate_rel_mae` and
  `common.paired_transfer_comparison`, exiting non-zero and naming the row on
  any mismatch. `MANIFEST.json` records the code head, exact command and
  environment, seeds, input digests (data, origins, config, `^GSPC` and
  `GC=F` cache digests), payload digests, counts, labels, non-claims and the
  fixed point; `SHA256SUMS` is the flat checksum list including
  `MANIFEST.json`.

## 9. Non-claims and immutability

**Non-claims.** This analysis makes no claim of: configuration selection,
ranking or improved accuracy; a new confirmation result or a change to the
frozen confirmation numbers; evidence about the `seasonal_reg_on`
confirmation headline or any other configuration; that the S&P-overlap effect
is proved or disproved beyond this 12-stock subset; generality to the full
S&P 500 panel or to other weakly-related/non-constituent contexts; the level
of the frozen 12-name subset (not point-in-time weights) or a population
overlap effect; formal statistical significance or a calibrated confidence
level (descriptive bootstrap intervals only, four collapsed-resampling origin
blocks); convergence, prior-uncertainty or posterior-stability of the NUTS
source fits (inherited and new sources are under-mixed and not
convergence-gated); posterior-predictive, calibration, coverage, PIT, CRPS,
sharpness, covariance-preservation or uncertainty claims (the targets are MAP
point fits, and no PROTOCOL §11 uncertainty set is saved for these cells);
seed stability or a variance estimate; or any result on development origins.
It does not edit `paper/**`, `CLAIMS.json`, `AGENTS.md`, any frozen config,
protocol, sealed bundle or `runner.py`/`common.py`/`config.py`, and it does
not fetch data, use the network, GPU or HPC.

**Immutability.** The arms, target-subset rule, origins, 365-day horizon,
seed rule, source method, cache isolation, primary endpoint, paired contrast,
bootstrap procedure (2000 iterations, series and half-year origin blocks,
seed 0), secondary cuts, availability/failure accounting and non-claims above
are frozen in this file and its `.sha256` sidecar before any real fit. After
the run begins, no tolerance, endpoint, metric, seed, subset, contrast or
block definition may be changed; any necessary correction would be a new
recorded amendment, not a silent edit.
