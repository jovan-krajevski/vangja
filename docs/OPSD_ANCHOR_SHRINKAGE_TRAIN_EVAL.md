# OPSD (A2_opsd) training-only calibration — FlatTrend target, anchor/shrinkage/bounds train_eval sweep

**Status: training-only calibration / development selection evidence, NOT confirmation evidence and NOT an approved design.** No target-horizon truth was loaded, inspected, or scored, and no `/run`, `/methodology`, or `/paper` command was run for this calibration. All commands in this task used `TMPDIR=/home/jovan/tmp/vangja-run-tmp`, were run strictly serially (one active process at a time), and touched only `A2_opsd` / OPSD design, docs, and experiment paths. Nothing was committed or pushed. The design remains unapproved (`next_loop/work/A2_opsd/approval.json` does not exist; `next_loop/design/APPROVAL.json` does not exist).

- Design after calibration: `next_loop/design/opsd_load_DESIGN.md`, SHA-256
  `248933ae4b7cf48874551098277390ec251ba42af3f683acf03335a0e3ef396f` (status PENDING/unapproved).
- Previous OPSD design archived before edits: `next_loop/work/A2_opsd/experiments/pre_flat_trend_anchor_sweep/opsd_load_DESIGN.md`, SHA-256 `5ed2f94224c29a37c5f28f8bd1106abc13d05469a51c6473a312ea63f62fa9c0`; archived old `state.json` SHA-256 `641938444ba46fa779a75d6cb3f8061717c231855e395c529e13a84ffc39c5a3`.
- Old training-only evidence preserved before overwrite under
  `next_loop/work/A2_opsd/experiments/pre_flat_trend_anchor_sweep/{train_eval,bayesian_workflow,state.json,opsd_load_DESIGN.md}`.
  Old `next_loop/work/A2_opsd/{run,methodology,paper}` were not deleted or rerun and still carry the old design hash `5ed2f942…` in `state.json`; they were not inspected for selecting settings.
- Experiment archive root: `next_loop/work/A2_opsd/experiments/anchor_shrinkage_train_eval/`.

---

## 1. Training-only design and protocol guardrails

- **Dataset / scope:** only `A2_opsd` (`opsd_load`). No other dataset was edited or run.
- **Data cutoff:** origin `2016-01-01`; target training rows strictly `ds <= 2015-12-31` (actual dates `2015-10-02..2015-12-31`); context rows strictly ending `2015-12-31` (5-year window `2011-01-01..2015-12-31`, n=1,826).
- **Strict training-only loader:** `OPSDAdapter.load_training_targets` reads a timestamp-only prefix up to the cutoff and then reads target y with `nrows=prefix_count`, so target test-horizon rows are never parsed into memory. `OPSDAdapter.load_context` asserts `ds <= origin-1`. Both the diagnostic and `train_eval` scripts assert the cutoff.
- **Representative units:** `DE, FR, ES, SE`. Verified eligible at origin 2016-01-01: DE 91, FR 91, ES 91, SE 87 valid training days (all ≥73; `unit_eligibility` returned all four eligible, zero excluded). SE has 87 rather than 91 days due to missing local-day coverage; this is reported, not silently padded.
- **Commands used:** serial `uv run python -m next_loop.cli train_eval A2_opsd --origin 2016-01-01 --units DE FR ES SE` for each of 23 candidate configurations (9 anchor-sweep + 12 shrinkage-grid + 2 bounds-check), plus one context-only `uv run python -m next_loop.cli bayesian_workflow A2_opsd --origin 2016-01-01 --units DE FR`, plus read-only `explain A2_opsd`. All used `TMPDIR=/home/jovan/tmp/vangja-run-tmp`. No `/run`, `/methodology`, `/paper`, or test-horizon forecast/metric calculation was run.
- **Target model fitted by `train_eval`:** local pair with two groups (country target + local temperature `source`), `FlatTrend(intercept=individual)`, anchored partial `UniformConstant *` annual Fourier (transferred `prior_from_idata`, `loss_factor_for_tune=1.0`), target-only weekly Fourier; MAP (`mapx`, L-BFGS-B, one start, seed 42). Context model fitted with NUTS/nutpie (2 chains, 1000 samples/1000 tune, seed 42) and checked against convergence gates. All 23 candidates had all context fits pass convergence gates and 0 MAP failures (all 92 candidate-unit target MAP fits: `success=1.0`, `status=0.0`).
- **Not used:** no target-horizon metric, forecast accuracy, test artifact, or existing OPSD `/run` test result informed any selection. `train_eval` writes only training-only diagnostics and no-truth prediction grids.

---

## 2. FlatTrend target change and removal of target LinearTrend

Per human instruction, the OPSD design was updated before the sweep:

- Context remains:
  `FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete") + FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.3, pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)` (no context time-varying trend).
- Target trend is now:
  `FlatTrend(intercept_mean=0.5, intercept_sd=0.25, pool_type="individual")`.
  Country intercepts are local and **not shared with temperature**; there are no target slope/changepoint/delta parameters and no trend-transfer potential. All old target `LinearTrend`/slope/delta/slope-transfer text was removed from `opsd_load_DESIGN.md`; the transfer-regularization note now states the trend potential is inactive/not applicable because both sides are `FlatTrend`.
- Target seasonality remains raw `UniformConstant * annual Fourier` (not `**`) plus weekly Fourier:
  - annual Fourier order 3, partial, `tune_method="prior_from_idata"`, `loss_factor_for_tune=1.0`, `shift_for_tune=False`;
  - weekly Fourier period 7 order 2, partial, `tune_method=None`, `loss_factor_for_tune=0.0`;
  - `UniformConstant` uses `pool_type="partial"` with the new anchored option (`shared_anchor`), centered signed group offsets, and clipping bounds.
- Rationale for the change: a 91-day target window cannot reliably identify a local time trend or changepoints, and a fitted trend risks poor 365-day extrapolation; the human instruction also explicitly required both models to use `FlatTrend`. The seasonal cap remains active (`period=365.25 > 2·91=182` days). No package code was changed in this task.

---

## 3. Training-only anchor diagnostic (before the grid)

**Script/artifacts:** `next_loop/work/A2_opsd/experiments/anchor_shrinkage_train_eval/anchor_diagnostic.py`; results `anchor_diagnostic_results.json`, `anchor_diagnostic.csv`, `anchor_diagnostic.log`; per-country context fits/traces `anchor_diagnostic_context/{DE,FR,ES,SE}/`.

**Method (clearly labelled diagnostic, not a model fit or outcome metric):**

1. Fit the context `FlatTrend + order-3 annual Fourier` model on each country's trailing 5-year training context ending `2015-12-31` (NUTS/nutpie; all four converged, `context_convergence_ok=true`).
2. Evaluate the context posterior mean annual Fourier curve on the target training dates (`2015-10-02..2015-12-31`) in context-`maxabs`-scaled units.
3. Scale target training load by its individual `maxabs` on the same 91-day (SE: 87) window; regress on `intercept + m · context_annual_curve + weekly Fourier (period 7, order 2)` with no trend.
4. Report `m` as the target-vs-context normalized annual multiplier; for the two-group centered-anchor model with source multiplier ≈1, `implied_anchor = (1 + m) / 2`. Uncertainty is the distribution of `m`/anchor over all 2,000 context posterior draws (chain × draw). All numbers below are training-only diagnostic estimates.

| unit | n train | target maxabs (MW) | context annual amp (°C) | m | m sd | m 90% CI | implied anchor | anchor 90% CI | sign | OLS R² |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---:|
| DE | 91 | 65471.0 | 11.08 | 0.0397 | 0.0127 | [0.0195, 0.0614] | 0.5199 | [0.5098, 0.5307] | positive (in-phase, weak) | 0.508 |
| FR | 91 | 71089.4 | 9.59 | -0.4005 | 0.0148 | [-0.4257, -0.3772] | 0.2998 | [0.2872, 0.3114] | negative (anti-phase) | 0.455 |
| ES | 91 | 31484.2 | 13.58 | -0.1487 | 0.0036 | [-0.1545, -0.1430] | 0.4257 | [0.4228, 0.4285] | negative (anti-phase) | 0.558 |
| SE | 87 | 20406.6 | 11.68 | -0.3227 | 0.0100 | [-0.3398, -0.3064] | 0.3386 | [0.3301, 0.3468] | negative (anti-phase) | 0.602 |

**Heterogeneity reported:** 3 of 4 countries are anti-phase (FR, ES, SE) with `m` from `-0.4005` to `-0.1487`; DE is weakly positive (`m=+0.0397`) on this training window. Implied anchors span `0.2998..0.5199` (a ~0.22 range), and country load scales span ~20.4 GW..71.1 GW; context annual amplitudes span 9.59..13.58 °C. The diagnostic therefore predicts that one global scalar anchor cannot be optimal for all four countries; the grid below tests that directly.

---

## 4. `train_eval` candidate grid and exact results

**Archive layout and paths:**

- Grid orchestration: `run_grid.py` (serial subprocess runner), `anchor_plan.json`, `shrinkage_plan.json`, `bounds_plan.json`, `rerun_05199_plan.json`, `runner_records.json`, `base_design_template.md`, `logs/<candidate_id>.log`.
- Per-candidate archive: `candidates/<candidate_id>/design.md` (full candidate design snapshot), `candidate.json`, `train_eval/` (archived copy of all `train_eval` artifacts: `summary.json`, `manifest.json`, `train_metrics.csv`, `context_metrics.csv`, `fit_artifacts/<unit>/{context_fit.json,context_trace_posterior.npz,target_fit.json}`, `seasonality_summary.json`, `no_truth_forecast_summary.json`, `plots/`).
- Analysis tables/payload: `analyze_candidates.py`, `grid_results.csv` (92 candidate×unit rows), `grid_candidate_summary.csv` (23 candidate rows), `grid_results.json`. Per-unit fields in `grid_results.csv` include `train_r2`, `train_mae`, `train_rmse`, context R²/convergence, `map_success`/`map_status`/`map_message`/`map_nit`, `c_shared`/`c_target`/`c_source`/`c_raw_target`/`c_raw_source`/`c_sigma`/`c_offset`, `clipping_count`/`at_bound_count`, annual/weekly beta norms and amplitudes, `annual_amplitude_nonzero_target`, transfer-prior sanity fields, and artifact paths.
- Initial smoke check of the parseable candidate preserved under `initial_smoke_test/`.
- Final design run (hash-consistent with final design `248933ae…`): `final_design/design.md`, `final_design/train_eval/`, `final_design/train_eval.log`.
- Context-only workflow run: `final_design/bayesian_workflow/`, `final_design/bayesian_workflow.log`.

**Total grid:** 23 candidate configurations × 4 units = 92 candidate-unit target fits and 92 context-model fits (4 context fits per candidate run). All 23 candidates: 0 MAP failures, all context NUTS convergence gates passed (`context_convergence_ok=true`), all `c_shared` deterministic values equal the configured anchor, all annual beta norms and effective target annual seasonal amplitudes were nonzero, and all transfer priors were present with mapping `fs_0 - beta -> prior_fs_0 - beta` (no dropped variables). Transfer-prior sanity across all 23 candidates: `prior_fs_0 - beta` matched the context posterior mean beta with max absolute difference `0.006862` and max relative L2 difference `0.02394` (small MAP movement of the MVN prior variable; target group betas tracked the prior closely). `c_shared` is deterministic as designed; the centered raw offsets sum to zero before clipping (checked; after clipping the identity can break, as flagged for the one clipped FR fit).

### 4.1 Anchor sweep — bounds `[-2,2]`, shrinkage `(UniformConstant, annual, weekly)=(1,10,1)`

All 9 anchor values run at bounds `[-2,2]` and shrinkage `(1,10,1)`: required anchors `0.18, 0.25, 0.5, 0.75, 1.0`, plus the four diagnostic-implied anchors `0.2998` (FR), `0.3386` (SE), `0.4257` (ES), `0.5199` (DE).

Aggregate per candidate (exact values from `grid_candidate_summary.csv`; `c_target`/`c_source` are means over the four units; amplitude is mean target annual contribution in MW):

| anchor | mean train R² | min unit R² | mean train MAE (MW) | mean c_target | mean c_source | mean c_sigma | clipping count (2 groups × 4 units, max 8) | MAP failures | mean annual amp (MW) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1800 | 0.208 | -0.042 | 2777.3 | -0.628 | 0.988 | 1.077 | 0 | 0 | 20466 |
| 0.2500 | 0.371 | 0.252 | 2523.6 | -0.490 | 0.990 | 1.024 | 0 | 0 | 15940 |
| 0.2998 | 0.447 | 0.336 | 2409.2 | -0.393 | 0.993 | 0.988 | 0 | 0 | 12783 |
| 0.3386 | 0.482 | 0.391 | 2370.3 | -0.319 | 0.996 | 0.970 | 0 | 0 | 10345 |
| 0.4257 | 0.486 | 0.377 | 2391.4 | -0.154 | 1.005 | 0.900 | 0 | 0 | 4946 |
| 0.5000 | 0.407 | 0.254 | 2595.8 | -0.013 | 1.013 | 0.880 | 0 | 0 | 399 |
| 0.5199 | 0.373 | 0.210 | 2675.3 | 0.026 | 1.014 | 0.823 | 0 | 0 | 874 |
| 0.7500 | -0.429 | -1.013 | 4087.0 | 0.479 | 1.021 | 0.645 | 0 | 0 | 15378 |
| 1.0000 | -2.123 | -3.566 | 5873.3 | 0.979 | 1.021 | 0.138 | 0 | 0 | 31395 |

Per-unit detail (column format `train R² / c_target / train MAE MW`; units in column order DE, ES, FR, SE):

| anchor | DE | ES | FR | SE |
|---:|---|---|---|---|
| 0.1800 | 0.102 / -0.629 / 4447 | -0.042 / -0.628 / 1723 | 0.387 / -0.630 / 3955 | 0.384 / -0.627 / 984 |
| 0.2500 | 0.252 / -0.487 / 4008 | 0.254 / -0.487 / 1414 | 0.445 / -0.494 / 3855 | 0.535 / -0.490 / 817 |
| 0.2998 | 0.336 / -0.389 / 3733 | 0.404 / -0.389 / 1239 | 0.457 / -0.400 / 3916 | 0.589 / -0.395 / 748 |
| 0.3386 | 0.391 / -0.312 / 3581 | 0.485 / -0.313 / 1151 | 0.449 / -0.327 / 3995 | 0.602 / -0.323 / 753 |
| 0.4257 | 0.476 / -0.142 / 3369 | 0.558 / -0.149 / 1088 | 0.377 / -0.163 / 4231 | 0.535 / -0.162 / 877 |
| 0.5000 | 0.506 / 0.001 / 3444 | 0.505 / -0.010 / 1295 | 0.254 / -0.022 / 4557 | 0.363 / -0.021 / 1086 |
| 0.5199 | 0.508 / 0.039 / 3496 | 0.474 / 0.027 / 1372 | 0.210 / 0.018 / 4683 | 0.299 / 0.018 / 1151 |
| 0.7500 | 0.336 / 0.483 / 4843 | -0.481 / 0.482 / 2558 | -0.558 / 0.471 / 6893 | -1.013 / 0.480 / 2054 |
| 1.0000 | -0.222 / 0.977 / 6561 | -2.748 / 0.985 / 4081 | -1.957 / 0.971 / 9738 | -3.566 / 0.982 / 3114 |

**Key observation:** for every anchor, `c_target` is nearly identical across all four countries (e.g. at 0.3386, DE/ES/FR/SE = -0.312/-0.313/-0.327/-0.323) and approximately `2·anchor - 1` (source pinned near 1). The model cannot give DE its weak positive multiplier while giving FR/ES/SE their negative multipliers under one scalar anchor. Anchors ≥0.5 give near-zero target annual amplitude (0.4–0.9 GW mean) and lose the anti-phase seasonal fit; anchors ≤0.25 force all countries too negative (DE R² 0.10–0.25). The best training-only compromise is near `0.3386` (highest min R² 0.391, near-best mean 0.482) vs `0.4257` (highest mean 0.486, min 0.377).

### 4.2 Shrinkage grid — at plausible anchors `0.3386` and `0.4257`, bounds `[-2,2]`

Required combos `(UniformConstant, annual Fourier, weekly Fourier)` = `(1,1,1), (1,10,1), (1,100,1), (10,10,10), (10,100,1), (100,100,1), (1,100,100)` were run at both anchors; `(1,10,1)` rows reuse the anchor-sweep candidate for that anchor (`A_anchor…`), all other combos are `S_…` candidates. Target `FlatTrend` is individual and has no shrinkage.

| anchor | shrinkage (U,A,W) | mean train R² | min unit R² | mean MAE (MW) | mean c_target | mean c_source | mean c_sigma | clipping | mean annual amp (MW) | mean weekly amp (MW) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3386 | (1,1,1) | 0.4822 | 0.3920 | 2369.4 | -0.319 | 0.996 | 0.964 | 0 | 10339 | 7177 |
| 0.3386 | (1,10,1) | 0.4820 | 0.3914 | 2370.3 | -0.319 | 0.996 | 0.970 | 0 | 10345 | 7180 |
| 0.3386 | (1,100,1) | 0.4822 | 0.3920 | 2370.2 | -0.319 | 0.996 | 0.957 | 0 | 10335 | 7174 |
| 0.3386 | (10,10,10) | 0.4802 | 0.3888 | 2395.3 | -0.317 | 0.994 | 0.305 | 0 | 10283 | 6564 |
| 0.3386 | (10,100,1) | 0.4824 | 0.3930 | 2370.5 | -0.316 | 0.993 | 0.306 | 0 | 10255 | 7180 |
| 0.3386 | (100,100,1) | 0.4874 | 0.4102 | 2366.8 | -0.290 | 0.967 | 0.094 | 0 | 9448 | 7160 |
| 0.3386 | (1,100,100) | 0.2567 | -0.0506 | 3247.0 | -0.321 | 0.999 | 0.992 | 0 | 10420 | 1320 |
| 0.4257 | (1,1,1) | 0.4866 | 0.3772 | 2390.9 | -0.154 | 1.006 | 0.912 | 0 | 4960 | 7235 |
| 0.4257 | (1,10,1) | 0.4864 | 0.3765 | 2391.4 | -0.154 | 1.005 | 0.900 | 0 | 4946 | 7221 |
| 0.4257 | (1,100,1) | 0.4864 | 0.3765 | 2391.5 | -0.154 | 1.005 | 0.890 | 0 | 4943 | 7230 |
| 0.4257 | (10,10,10) | 0.4837 | 0.3723 | 2400.2 | -0.151 | 1.002 | 0.284 | 0 | 4854 | 6669 |
| 0.4257 | (10,100,1) | 0.4856 | 0.3743 | 2393.3 | -0.151 | 1.002 | 0.287 | 0 | 4852 | 7230 |
| 0.4257 | (100,100,1) | 0.4764 | 0.3481 | 2421.4 | -0.125 | 0.976 | 0.088 | 0 | 3965 | 7239 |
| 0.4257 | (1,100,100) | 0.2653 | 0.0335 | 3202.4 | -0.154 | 1.006 | 0.895 | 0 | 4969 | 1432 |

**Shrinkage findings:**

- **Weekly Fourier shrinkage must stay weak (`1`):** shrinkage `100` collapses the target weekly amplitude from ~7.2 GW to ~1.3–1.4 GW and drops mean training R² to ~0.26–0.27 (share of weekly signal pulled toward the source/shared weekly shape which has no weekly temperature cycle).
- **Annual Fourier shrinkage** `1/10/100` changes training R² by less than `0.0005` at both anchors; annual group deviations are tiny. Keep `10` as the candidate/smart-home-inspired value; any of `1/10/100` is effectively equivalent on this training-only subset.
- **UniformConstant shrinkage** `1` is robust. `10` halves `c_sigma` (~0.31) with negligible change. `100` shrinks `c_sigma` to ~0.09, moving both group multipliers toward the anchor: it slightly improves aggregate training R² only at `0.3386` (mean 0.4874 vs 0.4820; min 0.4102 vs 0.3914) by compromising the source group (c_source 0.967 vs 0.996) and reducing target annual amplitude ~9%, but worsens at `0.4257` (mean 0.4764 vs 0.4864; min 0.3481 vs 0.3765). It does not solve the cross-country sign problem and is anchor-dependent; keep uniform shrinkage `1` as provisional.
- **All candidates:** 0 clipping at `[-2,2]`, 0 MAP failures, all context fits converged, all prior checks passed.

### 4.3 Bounds check — anchor `0.3386`, shrinkage `(1,10,1)`

| bounds | mean train R² | min unit R² | clipping count | notes |
|---|---:|---:|---:|---|
| `[-1,1]` | 0.4839 | 0.3921 | 1 (FR source) | FR source raw c = 1.0662 clipped to `1.0`; centered mean identity (`c_target + c_source = 2a`) breaks after clipping; target c moves to -0.389, annual amp 15.0→17.3 GW |
| `[-1.5,1.5]` | 0.4820 | 0.3917 | 0 | numerically equivalent to `[-2,2]`; no clipping |
| `[-2,2]` | 0.4820 | 0.3914 | 0 | baseline anchor-sweep candidate; no clipping |

Per-unit bounds detail (`[-1,1]`): DE R² 0.3921, MAE 3581.2, c_target -0.3116, c_source 0.9888; ES 0.4845, 1152.1, -0.3136, 0.9888→0.9908; FR R² 0.4564, MAE 3927.9, c_target -0.3890, c_source clipped 1.0000 (raw 1.0662), clipping=1; SE 0.6025, 753.3, -0.3226, 0.9998. `[-1,1]` slightly raises FR training R² only because clipping happens to push its multiplier more negative toward its diagnostic -0.40, while it clips the long source group and breaks the anchor identity; do not select it on that artifact. `[-1.5,1.5]` is safe but `[-2,2]` gives margin and matches the anchored guide/smart-home default; recommend `[-2,2]`.

### 4.4 Final design run (hash-consistent)

Final `next_loop/design/opsd_load_DESIGN.md` (SHA-256 `248933ae…`) was re-run through `train_eval` at origin `2016-01-01` with units DE/FR/ES/SE; results match the selected candidate `anchor=0.3386`, bounds `[-2,2]`, shrinkage `(1,10,1)`:

| unit | n train | train R² | train MAE (MW) | train RMSE (MW) |
|---|---:|---:|---:|---:|
| DE | 91 | 0.3914 | 3581.2 | 5312.8 |
| FR | 91 | 0.4492 | 3995.3 | 4726.7 |
| ES | 91 | 0.4850 | 1151.3 | 1725.4 |
| SE | 87 | 0.6024 | 753.4 | 1036.6 |

Context diagnostics for all four: convergence `True`, all gates pass, 1000 samples, context training R² DE 0.810, FR 0.770, ES 0.884, SE 0.856. Artifacts: `final_design/train_eval/` (summary, `train_metrics.csv`, `context_metrics.csv`, `fit_artifacts/`, plots).

---

## 5. Findings, recommendation and scalar-anchor limitation

1. **Two-group centered anchor cannot represent heterogeneous OPSD signs/scales with one global scalar.** The model imposes `c_target + c_source = 2·shared_anchor`; the long source temperature series (~1,826 observations) pins `c_source ≈ 1`, so `c_target ≈ 2·shared_anchor − 1` almost identically for every country (observed mean c_target by anchor: 0.18→-0.628, 0.25→-0.490, 0.2998→-0.393, 0.3386→-0.319, 0.4257→-0.154, 0.5→-0.013, 0.5199→+0.026, 0.75→+0.479, 1.0→+0.979). The training-only diagnostic has DE weakly positive (`m=+0.0397`, anchor 0.5199) while FR/ES/SE are negative (`m=-0.4005/-0.1487/-0.3227`, anchors 0.2998/0.4257/0.3386). No single anchor fits all four: the best compromise `0.3386` still forces DE's c_target to `-0.31` (DE R² 0.391 vs 0.508 when its own anchor 0.5199 is used), while `0.4257`/`0.5199` suppress FR/ES/SE seasonal amplitude and lower their R². This is a structural two-group mean constraint, not a numerical failure; the sweep does not force a false single-anchor result.
2. **Provisional scalar-anchor recommendation (if the current parameterization is kept):** `shared_anchor=0.3386`, bounds `[-2,2]`, shrinkage `(UniformConstant, annual Fourier, weekly Fourier)=(1,10,1)`. It gives the best per-unit minimum training R² (`0.391`) and near-best mean (`0.482`) among anchors, matches the SE diagnostic anchor and is close to the 3 anti-phase countries' range; weekly shrinkage must be 1, annual shrinkage is insensitive, uniform shrinkage 1 is robust; `[-2,2]` avoids the FR source clipping seen at `[-1,1]`. This is **provisional** and not approved.
3. **Recommended alternative for human decision (not implemented, no package edits): a source-anchored / per-unit multiplier design.** Because the source group is the stable long-series reference, fix the **source** group multiplier at `1` (deterministic) and let each country's **target** multiplier be free and signed (partial/individual deviation anchored at the source rather than centering both groups on a shared scalar), or allow a per-unit training-only anchor (e.g. anchor_i from the diagnostic, pre-registered before any `/run`). That removes the `c_target ≈ 2a−1` constraint and would let DE be near 0/positive while FR/ES/SE are negative with country-specific amplitudes. Implementing it needs a package/parameterization change (the current `shared_anchor` supports only `pool_type="partial"` with symmetric centering across all groups) and a design amendment; no package code was changed here.
4. **Bounds:** `[-2,2]` no clipping and safe; `[-1.5,1.5]` numerically equivalent; `[-1,1]` clips FR source and breaks the centered-anchor identity, so do not use `[-1,1]` without addressing source anchoring.
5. **Design status:** `next_loop/design/opsd_load_DESIGN.md` updated with FlatTrend/anchored candidate and the documented limitation/alternative; it remains PENDING/unapproved (`approval.json` absent). The `explain A2_opsd` parser shows context FlatTrend(complete) + Fourier(complete), target FlatTrend(individual) + UniformConstant(partial, anchored, `shared_anchor=0.3386`, bounds `[-2,2]`) + annual Fourier(partial, prior_from_idata, loss 1.0) + weekly Fourier(partial, no transfer). No package code changed; validation checks are noted below.

---

## 6. Context-only Bayesian workflow on the final candidate

Command (serial, `TMPDIR=/home/jovan/tmp/vangja-run-tmp`, no target truth):
`uv run python -m next_loop.cli bayesian_workflow A2_opsd --origin 2016-01-01 --units DE FR`.
Design hash in workflow summary and `state.json`: `248933ae4b7cf48874551098277390ec251ba42af3f683acf03335a0e3ef396f` (consistent with final design; `target_truth_used=false`). Artifacts: `final_design/bayesian_workflow/` (`summary.json`, `manifest.json`, `data/`, `plots/`).

- **DE:** context convergence ok (max R-hat `1.00548`, min ESS bulk `3282.4`, min ESS tail `1351.2`, divergences `0`, min BFMI `1.0640`, `0` max tree-depth hits); prior predictive 1000 draws coverage within observed range `0.672`; prior-scale sensitivity posterior annual amplitudes `0.5×=21.100`, `1×=21.104`, `2×=21.108`; held-out context PPC (`2015-10-02..2015-12-31`, 91 days) `coverage95=0.868`, median MAE `3.43 °C`, RMSE `4.23 °C`, diagnostics ok; transfer sanity `ok=true`, mapping `fs_0 - beta -> prior_fs_0 - beta`, dropped `[]`.
- **FR:** context convergence ok (max R-hat `1.00767`, min ESS bulk `3306.1`, min ESS tail `1201.5`, divergences `0`, min BFMI `1.0974`, `0` max tree-depth hits); prior predictive 1000 draws coverage within observed range `0.617`; prior-scale sensitivity posterior annual amplitudes `0.5×=16.430`, `1×=16.437`, `2×=16.431`; held-out context PPC (91 days) `coverage95=0.912`, median MAE `3.01 °C`, RMSE `3.61 °C`, diagnostics ok; transfer sanity `ok=true`, mapping `fs_0 - beta -> prior_fs_0 - beta`, dropped `[]`.
- Both context fits converged on the first attempt; posteriordiagnostics and PPC are context-only and do not evaluate target-horizon outcomes.

---

## 6.1 Validation checks (no package code changes)

- `uv run python -m next_loop.cli explain A2_opsd` parsed the final design and displayed context `FlatTrend` + `FourierSeasonality` and target `FlatTrend(individual)` + `UniformConstant(lower=-2.0, upper=2.0, pool=partial, shrinkage=1, shared_anchor=0.3386)` + annual `FourierSeasonality(prior_from_idata, loss_factor_for_tune=1.0)` + weekly `FourierSeasonality(tune=None, loss=0.0)`.
- Direct `parse_design_models` check: context leaves `['FlatTrend', 'FourierSeasonality']`, target leaves `['FlatTrend', 'UniformConstant', 'FourierSeasonality', 'FourierSeasonality']`; target `FlatTrend` `pool_type='individual'`, `intercept_mean=0.5`, `intercept_sd=0.25`; `UniformConstant` `lower=-2.0, upper=2.0, pool_type='partial', shared_anchor=0.3386, shrinkage_strength=1`.
- `uv run pytest tests/test_uniform_constant_anchor.py -q` (with `TMPDIR=/home/jovan/tmp/vangja-run-tmp`) passed `10 passed`; this is an existing package anchor regression suite, not a new test (no package code changed).
- `uv run python -m next_loop.design status` reports design approval `PENDING`; `next_loop/work/A2_opsd/approval.json` absent.

## 7. Limitations

- **Training-only diagnostics and in-sample metrics:** all R²/MAE numbers are on the 91-day (SE 87-day) training windows at one origin; they are not forecast/Relative-MAE performance and cannot establish test-horizon calibration or win rates.
- **Representative subset:** only DE, FR, ES, SE at origin `2016-01-01`; other countries/origins and the full eligibility panel were not run in this calibration phase.
- **Single origin, one MAP start:** no multi-origin or MAP-multistart robustness check was performed; context posterior draws from one NUTS run (seed 42) were used for the diagnostic uncertainty.
- **Development selection, not confirmation:** choosing anchor/shrinkage/bounds from these training-only results is development selection; it is not a pre-registered confirmation result. No target test horizon, run metrics, or target truth was loaded or inspected for selecting settings.
- **Scalar-anchor structural limitation:** the two-group centered parameterization forces `c_target ≈ 2a−1`; the provisional scalar anchor is a compromise and cannot represent opposite signs (DE vs FR/ES/SE) and different amplitudes simultaneously. A source-anchored/per-unit redesign would require a future package/design amendment.
- **Context-only workflow:** context convergence/PPC/transfer-prior sanity do not validate target-horizon calibration or target NUTS convergence; target fits here are MAP only.

---

## 8. Exact artifact index (this task)

Root: `next_loop/work/A2_opsd/experiments/anchor_shrinkage_train_eval/`.

- Scripts/plans: `anchor_diagnostic.py`, `anchor_plan.json`, `shrinkage_plan.json`, `bounds_plan.json`, `rerun_05199_plan.json`, `run_grid.py`, `analyze_candidates.py`, `base_design_template.md`.
- Diagnostic results: `anchor_diagnostic_results.json`, `anchor_diagnostic.csv`, `anchor_diagnostic.log`, `anchor_diagnostic_context/<unit>/{context_fit.json,context_trace_posterior.npz}`.
- Grid results: `grid_results.csv`, `grid_candidate_summary.csv`, `grid_results.json`, `runner_records.json`, `logs/<candidate_id>.log`.
- Candidate snapshots/artifacts: `candidates/<candidate_id>/{design.md,candidate.json,train_eval/}` for all 23 candidates (IDs: 9 `A_anchor…` anchor-sweep, 12 `S_a…` shrinkage-grid, 2 `B_a0.3386_b-…` bounds-check).
- Final design run: `final_design/{design.md,train_eval/,train_eval.log,bayesian_workflow/,bayesian_workflow.log}`.
- Initial smoke check preserved: `initial_smoke_test/`.
- Old evidence archive: `next_loop/work/A2_opsd/experiments/pre_flat_trend_anchor_sweep/{train_eval,bayesian_workflow,opsd_load_DESIGN.md,state.json}`.
- Current working design: `next_loop/design/opsd_load_DESIGN.md` (SHA-256 `248933ae4b7cf48874551098277390ec251ba42af3f683acf03335a0e3ef396f`, pending approval).
- This document: `docs/OPSD_ANCHOR_SHRINKAGE_TRAIN_EVAL.md`.
