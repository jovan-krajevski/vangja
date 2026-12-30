---
spec_id: core/prediction-inverse-scaling-uncertainty
title: Prediction, inverse scaling and uncertainty
status: verified
revision: 4
last_updated: "2026-12-29T23:00:26+00:00"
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
manual: false
probes:
  - probes/core/prediction-inverse-scaling-uncertainty/probe_prediction_inverse_scaling_uncertainty.py
---

## 1. Purpose and scope

Specify future grid, recursive prediction, inverse scaling and MAP/MCMC uncertainty formulas and schemas.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Future dates: historical observed dates + pandas offset future grid from stored ds_max; horizon integer >=0 validated; invalid freq raises. t=(ds-ds_min)/(ds_max-ds_min) using stored t_scale_params. yhat inverse scaling: maxabs yhat = y_scaled * maxabs; y_min=0. minmax yhat = y_min + y_scaled*(y_max-y_min); complete uses shared scaler, individual per group code.

## 3. Mathematical specification

predict returns ds + yhat_<group> columns; component columns yhat_* remain scaled and total applies inverse scaling once. predict_uncertainty MCMC/VI: sample posterior draws, forward model per draw, add observation noise mu_s + sigma_s*epsilon, take quantiles with seed; MAP: yhat ± t_{nu,1-alpha/2} * max(sigma_fit,g,sigma_resid,g) * scale_g * sqrt(1 + h_g/n_g), nu=max(n_g-2,1), failure warning/fallback. Interval monotonicity required.

## 4. Assumptions, identifiability, and justification

MAP interval is heuristic residual-calibrated, not posterior predictive; coverage claims limited. Missing/empty cases return schema-consistent frames or explicit errors. No double-counting y_min.

## 5. Code-to-spec mapping

`_make_future_df`, `predict`, `_predict`, `_predict_map`, `_predict_mcmc`, `predict_uncertainty`, `_apply_inverse_scaling` helpers; tests.

## 6. Contracts and invariants

Future grid determinism; invalid horizon/freq errors; group prediction columns; component columns scaled; inverse scaling once; deterministic uncertainty seed; monotonic quantiles; n_g=1/zero residual/missing sigma edge handling.

## 7. Challenge hypotheses and probes

P-PRED-001: probe checks future grid, date offset, invalid args, inverse scaling contract and MAP uncertainty monotonicity on tiny fit; related tests cover MCMC branch. Expected deterministic grids and monotonic intervals.

Probe script: `probes/core/prediction-inverse-scaling-uncertainty/probe_prediction_inverse_scaling_uncertainty.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; coverage claims require empirical evaluation.

## 9. Update and reversal instructions

Revert CORE-6/7/12 by ledger snippets; keep future-grid and scaling changes paired with tests. Never revert just column inverse scaling without composition contract update.

Every reversal must leave the package importable and the test suite runnable,
must update this spec's normative sections and challenge log in the same human
change, and must link the corresponding `BEHAVIOR_CHANGE_LEDGER.md` entry when
one exists. Never create a git commit or push from the loop.

## 10. Challenge log

### 2026-12-29T18:30:00+00:00 — bootstrap

- **actor/tool:** challenge-loop bootstrap from `02-challenge-loop-guide.md`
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
- **files/tests changed:** modified `BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/observation-noise-sigma.md`, modified `loop/dev/challenge/specs/core/prediction-inverse-scaling-uncertainty.md`, modified `src/vangja/time_series.py`, modified `tests/test_core_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
