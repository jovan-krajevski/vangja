---
spec_id: core/prediction-inverse-scaling-uncertainty
title: Prediction, inverse scaling and uncertainty
status: verified
revision: 7
last_updated: "2026-12-30T14:00:47+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel._make_future_df"
  - "src/vangja/time_series.py:TimeSeriesModel.predict"
  - "src/vangja/time_series.py:TimeSeriesModel.predict_uncertainty"
related_specs:
  - matrices/composition-matrix
  - matrices/reproducibility-matrix
related_tests:
  - tests/test_time_series.py
  - tests/test_core_audit_fixes.py
ledger_ids:
  - CORE-6
  - CORE-7
  - CORE-12
  - CORE-19
  - CORE-20
manual: false
probes:
  - probes/core/prediction-inverse-scaling-uncertainty/probe_prediction_inverse_scaling_uncertainty.py
---

## 1. Purpose and scope

Specify future grid, recursive prediction, inverse scaling and MAP/MCMC uncertainty formulas and schemas.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Future dates: historical observed dates + pandas offset future grid from stored ds_max; horizon integer >=0 validated; invalid freq raises. t=(ds-ds_min)/(ds_max-ds_min) using stored t_scale_params. yhat inverse scaling: maxabs yhat = y_scaled * maxabs; y_min=0. minmax yhat = y_min + y_scaled*(y_max-y_min); complete uses shared scaler, individual per group code.

## 3. Mathematical specification

predict returns ds + yhat_<group> columns; component columns yhat_* remain scaled and total applies inverse scaling once. For MAP/MAPX fits, future point forecasts (dates strictly after that group's last training date) include an attenuated AR(1) residual-persistence correction in scaled space: residual e = y_train - mu_map in chronological training order per group; rho = lag-1 autocorrelation of mean-centered residuals clamped to (0, 0.95] (non-positive/constant/short sequences skip); for future step h = max(round((ds - group_max_days)/median_training_spacing_days), 1), correction = rho**(h + 1) * e_last_centered = rho**2 * rho**(h - 1) * e_last_centered, i.e. step 1 carries the endpoint variance-share attenuation rho**2 and each further step decays at the AR(1) rate rho, applied only for h <= 3 steps (residual autocorrelation is empirically negligible/non-positive beyond that short horizon) and zero for h > 3; there is no rho activation threshold. Historical rows, horizon=0, complete-pooled multi-series fits, and MCMC/VI point forecasts are unchanged. predict_uncertainty MCMC/VI: sample posterior draws, forward model per draw, add observation noise mu_s + sigma_s*epsilon, take quantiles with seed; MAP: corrected yhat ± t_{nu,1-alpha/2} * max(sigma_fit,g,sigma_resid,g) * scale_g * sqrt(1 + h_g/n_g), nu=max(n_g-2,1), failure warning/fallback. Interval monotonicity required.

## 4. Assumptions, identifiability, and justification

MAP interval is heuristic residual-calibrated, not posterior predictive; coverage claims limited. The MAP/MAPX AR(1) point correction is a residual-correlation calibration, not a change to priors or likelihood; it assumes the training-end residual persists with attenuated AR(1) decay (endpoint attenuation rho**2 at step 1, then AR(1) decay rho per step, bounded to h <= 3) and uses no future data. Rolling-origin diagnostics on D-AIR/D-PEYTON support the bounded attenuated AR(1) form over the former hard half-life gate: residual ACF decays to negligible/non-positive values by lag 3-4 and longer geometric extrapolation degrades rolling error. Missing/empty cases return schema-consistent frames or explicit errors. No double-counting y_min.

## 5. Code-to-spec mapping

`_make_future_df`, `predict`, `_predict`, `_predict_map`, `_predict_mcmc`, `predict_uncertainty`, `_ar1_residual_persistence`, `_training_step_days`, `_apply_map_residual_persistence_correction`, `_MAP_AR1_MAX_PERSISTENCE_STEPS = 3`, `_apply_inverse_scaling` helpers; tests.

## 6. Contracts and invariants

Future grid determinism; invalid horizon/freq errors; group prediction columns; component columns scaled; inverse scaling once; deterministic uncertainty seed; monotonic quantiles; n_g=1/zero residual/missing sigma edge handling; MAP/MAPX AR(1) correction zero on historical/horizon=0 rows, zero for non-positive/constant/short residual sequences, continuous and nonzero for positive-rho future rows through h=3 (no rho activation gate) with coefficient rho**(h+1) * e_last_centered, zero for h > 3, and absent for MCMC/VI rows.

## 7. Challenge hypotheses and probes

P-PRED-001: probe checks future grid, date offset, invalid args, inverse scaling contract and MAP uncertainty monotonicity on tiny fit; related tests cover MCMC branch. Expected deterministic grids and monotonic intervals.

Probe script: `probes/core/prediction-inverse-scaling-uncertainty/probe_prediction_inverse_scaling_uncertainty.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual plus candidate E-0010 (CORE-19) and E-0029 (CORE-20) evidence (development only, seed 42). E-0010 introduced the thresholded correction: M1-AIR-ADD MAPE 0.068423 -> 0.067319 (-1.62%) and MAE 34.930 -> 34.469 (-1.32%) with MSE 2067.02 -> 2058.78 (-0.40%); M1-AIR-MULT MAE 21.039 -> 20.549 (-2.33%), MAPE 0.04207 -> 0.04090 (-2.79%), MSE 641.60 -> 636.68 (-0.77%), RMSE 25.33 -> 25.23; M2-PARTIAL horizon=0 metrics unchanged.

E-0029 rolling-origin validation (D-AIR ADD/MULT 6 prior origins each with 12-month windows; D-PEYTON 5 prior origins with 365-day windows; mapx seed 42) showed the CORE-19 `w**h >= 0.5` half-life gate activated only at `rho >= 0.7071` (mostly the official origin 132, never on D-PEYTON), while the bounded attenuated-AR(1) candidate `rho**(h+1)` for `h <= 3` improved rolling error: D-AIR ADD mean MAE `-3.31%`, mean MSE `-5.16%`, 4/6 origins improved >0.5% and none worsened; D-AIR MULT mean MAE `-1.76%`, mean MSE `-2.34%`, 4/6 improved and 1 worsened >0.5% (max `+0.84%` MAE); D-PEYTON neutral (mean MAE `+0.04%`, all `|change| <= 0.25%`). On the official target splits (relative to the CORE-19 baseline): M1-AIR-ADD MSE `2058.781 -> 2022.369` (-1.77%), RMSE `45.374 -> 44.971` (-0.89%), MAE `34.469 -> 33.873` (-1.73%), MAPE `0.067317 -> 0.065835` (-2.20%), status passed; M1-AIR-MULT MSE `636.681 -> 653.556` (+2.65%), RMSE `25.233 -> 25.565` (+1.32%), MAE `20.549 -> 20.455` (-0.46%), MAPE `0.040895 -> 0.040609` (-0.70%), status passed (MAPE remains above the two-sided reference lower bound `0.0405365`); M1-PEYTON essentially unchanged and passed; M2-PARTIAL bit-identical (horizon=0). D-TIMESEERS out-of-sample diagnostics (M2-PARTIAL/M2-INDIVIDUAL, cutoffs 2019-01-01 and 2019-07-01) show residual lag-1 autocorrelation mostly non-positive or `<= 0.09`, so correction effects are `<0.01%`. Guardrail subset M1-CAVEAT, M1-MULTI-SEQ, M1-MULTI-SIM, M2-RADTKE-HIER all passed with no regressions (M1-CAVEAT air simultaneous MAE -1.02%, MAPE -1.35% improved). Artifacts: campaign `challenge-20261230T004647Z-97667/experiments/E-0029-h-follow-029/worker_artifacts/` (`rolling_origin_validation.json`, `m2_oos_diag.json`, `candidate_targeted_validation.json`, `candidate_guardrail_subset.json`). Coverage claims still require empirical evaluation.

## 9. Update and reversal instructions

Revert CORE-6/7/12 by ledger snippets; keep future-grid and scaling changes paired with tests. Never revert just column inverse scaling without composition contract update. Revert CORE-20 (attenuated bounded-horizon decay) by restoring the squared-weight contract (`return rho * rho`), the `w**h * e_last` half-life gate (`weight, last_residual = params`, `persistence = np.power(weight, steps)`, `active = future_mask & (persistence >= 0.5)`), deleting `_MAP_AR1_MAX_PERSISTENCE_STEPS`, restoring the thresholded tests in `tests/test_core_audit_fixes.py::TestMapResidualPersistenceCorrection`, and removing the CORE-20 spec/ledger text as detailed in `loop/BEHAVIOR_CHANGE_LEDGER.md`. To revert the whole feature to pre-CORE-19, follow the CORE-19 reversal: delete the three helper methods and their two call sites in `src/vangja/time_series.py`, remove `tests/test_core_audit_fixes.py::TestMapResidualPersistenceCorrection`, and remove the CORE-19/CORE-20 spec/ledger entries.

Every reversal must leave the package importable and the test suite runnable,
must update this spec's normative sections and challenge log in the same human
change, and must link the corresponding `loop/BEHAVIOR_CHANGE_LEDGER.md` entry when
one exists. Never create a git commit or push from the loop.

## 10. Challenge log

### 2026-12-29T18:30:00+00:00 — bootstrap

- **actor/tool:** challenge-loop bootstrap from `loop/02-challenge-loop-guide.md`
- **working-tree hash:** `bootstrap-unrecorded`
- **environment:** `bootstrap-unrecorded`
- **hypothesis/probe:** initial normative specification and probe registration
- **observed:** spec created; no empirical run yet
- **decision:** defer (awaiting `/loop/dev/challenge/run` or manual model steps)
- **files/tests changed:** spec and probe registration only
- **open risks / follow-up:** see Section 8 and the related manual commands
### 2026-12-29T17:46:49+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-PREDICTION_INVERSE_SCALING_UNCERTAINTY
- **observed:** P-PREDICTION_INVERSE_SCALING_UNCERTAINTY: core/prediction-inverse-scaling-uncertainty contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:20+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-PREDICTION_INVERSE_SCALING_UNCERTAINTY
- **observed:** P-PREDICTION_INVERSE_SCALING_UNCERTAINTY: core/prediction-inverse-scaling-uncertainty contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T23:00:26+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `e9670e1c9f6ad68075d7d8d60eeee54098c98fd1a3d31b10e0b3fc4a63c8df99`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-008-prediction-scaling-uncertainty: Challenge inverse scaling, component columns and MAP uncertainty behavior
- **observed:** {"improvements": 0, "regressions": 24}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/observation-noise-sigma.md`, modified `loop/dev/challenge/specs/core/prediction-inverse-scaling-uncertainty.md`, modified `src/vangja/time_series.py`, modified `tests/test_core_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts

### 2026-12-30T04:42:18+00:00 — E-0010-h-008-prediction-scaling-uncertainty

- **actor/tool:** worker/challenge-loop candidate E-0010-h-008-prediction-scaling-uncertainty (CORE-19)
- **working-tree hash:** `uncommitted-working-tree` (no commit/push)
- **environment:** PyMC 6.5.1 / PyTensor 3.4.1 / ArviZ 1.4.0 / pandas 3.1.2
- **hypothesis/probe:** H-008-prediction-scaling-uncertainty: challenge inverse scaling, component columns and MAP uncertainty behavior
- **observed:** MAP/MAPX damped AR(1) residual-persistence point correction improves M1-AIR-ADD MAE 34.9301 -> 34.4689 (-1.32%), MAPE 0.068423 -> 0.067319 (-1.62%); M1-AIR-MULT MSE 641.600 -> 636.681 (-0.77%), MAE 21.0392 -> 20.5492 (-2.33%), MAPE 0.042070 -> 0.040902 (-2.79%); M2-PARTIAL unchanged; M1-AIR-INFER map/mapx arms improve, ADVI/NUTS unchanged; guardrail subset max worsen +0.10% with no status changes.
- **decision:** pending engine targeted/guardrail validation (development only)
- **files/tests changed:** `src/vangja/time_series.py` (CORE-19 helpers and predict/predict_uncertainty wiring), `tests/test_core_audit_fixes.py::TestMapResidualPersistenceCorrection`, `loop/BEHAVIOR_CHANGE_LEDGER.md` CORE-19, this spec.
- **open risks / follow-up:** residual-persistence correction is a calibrated heuristic (assumes damped AR(1) decay w=rho**2 truncated at half-life, measured in median training cadence; positive rho only); guardrail subset not the full 22-case matrix, engine must run it and revert CORE-19 if any case regresses.
### 2026-12-30T04:58:30+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `77293ebcad5f2e3d278612eb6d5f0ef85ca2f977da997ca613fad97147701bcf`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-008-prediction-scaling-uncertainty: Challenge inverse scaling, component columns and MAP uncertainty behavior
- **observed:** The candidate (CORE-19) is a single, self-contained and reversible calibration in src/vangja/time_series.py:1436-1554 plus two call sites (predict:1418, predict_uncertainty MAP branch:1714). It computes in-sample scaled-space MAP residuals y - mu_map per group, estimates lag-1 autocorrelation rho of mean-centered residuals, clamps rho to (0,0.95], damps the persistence weight to w=rho^2, and adds w**h*e_last (h = rint(delta_days/median_training_spacing), min 1) only to dates strictly after each group's own last training date while w**h >= 0.5. The mechanism matches the hypothesis focus (prediction/inverse-scaling/MAP point calibration) and is coherent with the code paths: it is a strictly post-hoc prediction step (no prior/likelihood/graph change, no test data used), so fit diagnostics are unchanged, ADVI/NUTS/VI arms are bit-identical, horizon=0 predictions (M2-PARTIAL, predictions_rows=730 = observed span) and complete-pooled multi-series fits are untouched, and component columns are collected before the correction so they remain scaled diagnostic contributions. Scaled-space residual propagation is affine-consistent under minmax/maxabs inverse scaling (positive scale). Improvements on M1-AIR-ADD/MULT move metrics toward the external reference values (e.g. M1-AIR-ADD MAE 34.930->34.469 vs ref 34.349; MAPE 0.06842->0.06732 vs ref 0.06757), and M1-AIR-INFER map/mapx arms improve in the same direction (-2.35%/-2.82%). Unit tests cover rho/clamp/spacing/future-only/non-MAP skip (tests/test_core_audit_fixes.py TestMapResidualPersistenceCorrection; 124 tests pass), and spec/ledger revision 5 plus exact reversal steps are present. Caveats are non-blocking: the effective activation is a hard discontinuity at rho->0.7071 (w=rho^2 must be >=0.5 at h=1, so 0.5<rho<0.707 gives zero correction and rho just above 0.707 gives ~0.5*e_last), no rho/e_last/h diagnostics were saved in worker_artifacts, and target evidence is effectively one D-AIR split (12 test months, only the first
- **decision:** accept candidate improvement
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/prediction-inverse-scaling-uncertainty.md`, modified `src/vangja/time_series.py`, modified `tests/test_core_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T10:41:20+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `4932e1660ef23bc8e9c50302340bd52fdda22375e6d3e54aeb04dda9e30657dc`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-028: Smooth the residual-persistence damping and remove the hard half-life activation step
- **observed:** worker failed/blocked
- **decision:** reject candidate
- **files/tests changed:** none (rollback/rejection)
- **open risks / follow-up:** see campaign report and experiment artifacts

### 2026-12-30T10:55:45+00:00 — E-0029-h-follow-029

- **actor/tool:** worker/challenge-loop candidate E-0029-h-follow-029 (CORE-20)
- **working-tree hash:** `uncommitted-working-tree` (no commit/push)
- **environment:** PyMC 6.5.1 / PyTensor 3.4.1 / ArviZ 1.4.0 / pandas 3.1.2
- **hypothesis/probe:** H-FOLLOW-029: Rolling-origin validation of AR(1) residual-persistence correction across multiple forecast origins
- **observed:** Rolling origins show the CORE-19 half-life gate is effectively a high-rho single-origin switch; replacing `w**h` (w=rho**2) with `rho**(h+1)` over a bounded `h<=3` horizon improves D-AIR ADD/MULT rolling origins (ADD mean MAE -3.31%, MSE -5.16%, 0 worsened; MULT mean MAE -1.76%, MSE -2.34%, 1/6 worsened max +0.84%) while keeping D-PEYTON neutral. Official targets relative to CORE-19: M1-AIR-ADD MSE 2058.78->2022.37 (-1.77%), MAE 34.469->33.873 (-1.73%), MAPE 0.067317->0.065835 (-2.20%); M1-AIR-MULT MAE 20.549->20.455 (-0.46%), MAPE 0.040895->0.040609 (-0.70%) with MSE +2.65% (all statuses passed, MAPE still within +/-5% reference lower bound); M1-PEYTON unchanged/passed; M2-PARTIAL bit-identical; D-TIMESEERS out-of-sample diagnostics show near-zero residual autocorrelation so correction effect <0.01%. Guardrail subset (M1-CAVEAT, M1-MULTI-SEQ, M1-MULTI-SIM, M2-RADTKE-HIER) passed with no regressions.
- **decision:** pending engine targeted/guardrail validation (development only)
- **files/tests changed:** `src/vangja/time_series.py` (CORE-20 attenuation/horizon formula and `_ar1_residual_persistence` returning rho), `tests/test_core_audit_fixes.py::TestMapResidualPersistenceCorrection`, `loop/BEHAVIOR_CHANGE_LEDGER.md` CORE-20, both specs.
- **open risks / follow-up:** D-AIR MULT candidate MSE is +2.65% above baseline and its MAPE sits 0.18% above the two-sided reference lower bound, so engine validation must confirm 22-case guardrail has no >5% regression or status flip; the 3-step horizon was validated on monthly D-AIR and daily D-PEYTON rolling origins and should be rechecked if residual memory differs on other datasets.
### 2026-12-30T11:10:03+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `bf119de26b26b35a7678dcf05a70b34c2aeadb524e48f744dde52ed8b1d7f5e9`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-030: Calibrate MAP/MAPX uncertainty intervals after the point-forecast residual correction
- **observed:** worker failed/blocked
- **decision:** reject candidate
- **files/tests changed:** none (rollback/rejection)
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T11:20:19+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `ae6824393ccdc6c5936968f22bc0a68001fa1d344c37e104b32adebdf72275e4`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-031: Persist the full 12-rule residual-persistence sweep and test whether the plain AR(1) conditional mean rho**h is statistically indistinguishable from the rho**(h+1) shrink
- **observed:** {"improvements": 3, "regressions": 1}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/prediction-inverse-scaling-uncertainty.md`, modified `loop/dev/challenge/specs/models/model-1-prophet-like.md`, modified `src/vangja/time_series.py`, modified `tests/test_core_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
