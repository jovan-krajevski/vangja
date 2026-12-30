---
spec_id: components/linear-trend
title: LinearTrend component contract
status: verified
revision: 3
last_updated: "2026-12-29T18:10:48+00:00"
current_code_refs:
  - "src/vangja/components/linear_trend.py:LinearTrend"
related_specs:
  - core/pooling-hierarchy
  - core/transfer-learning-provenance
  - core/transfer-regularization-potentials
  - components/linear-trend-partial-parametric-delta-prior
related_tests:
  - tests/test_time_series.py
  - tests/test_regularization.py
  - tests/test_components_audit_fixes.py
ledger_ids:
  - A1
  - A2
  - A3
  - A6
  - A11
  - CORE-9
  - CORE-17
manual: false
probes:
  - probes/components/linear-trend/probe_linear_trend.py
---

## 1. Purpose and scope

Specify piecewise-linear trend equations, changepoint grids, pooling and transfer dispatch, prediction and initval shapes.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

slope_eff(t)=k+Σ_j A_j(t)δ_j; intercept_eff(t)=m+Σ_j A_j(t)(-s_j δ_j); trend=slope_eff*t+intercept_eff. For delta_side="left", A_j(t)=1[t>s_j] with end slope k+Σδ; for "right", A_j(t)=1[t≤s_j] and base slope represents right-side end. Changepoints use normalized t grid from representative series.

## 3. Mathematical specification

Priors: k~Normal(slope_mean,slope_sd); m~Normal(intercept_mean,intercept_sd); δ_j~Normal(delta_mean,delta_sd) or partial hierarchy; shrinkage scales scale/shrinkage_strength. Grid: n_changepoints points in (0, changepoint_range) on representative series; n_changepoints=0 valid; integral floats coerced, fractional rejected. Transfer slope/individual delta branches parametric and prior_from_idata; delta dispatch reads delta_tune_method, not tune_method. Trend potential = -loss Σ_g(end_slope_g-transferred_slope)^2.

## 4. Assumptions, identifiability, and justification

Delta_side semantics must match source/target transfer; do not mix sides implicitly. Left-side end slope is k+sum(delta); right-side base slope is end slope. Partial delta_shared prior family is open (see dedicated spec).

## 5. Code-to-spec mapping

`LinearTrend.__init__`, `_definition`, complete/partial/individual branches, changepoint grid helper, `_get_params_from_idata`, `_get_delta_params_from_idata`, `_predict_map`, `_predict_mcmc`.

## 6. Contracts and invariants

Validation: finite/nondecreasing bounds, valid delta_side, integer changepoints, non-empty grid when n>0; strict per-group shapes; transfer potentials and regularization gate.

## 7. Challenge hypotheses and probes

P-COMP-LT-001: probe validates equations/grid/errors and transfer dispatch on tiny data; related pytest covers gradients and branches. Expected: formulas and shapes exact; invalid inputs reject.

Probe script: `probes/components/linear-trend/probe_linear_trend.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; A1/A4/A6 empirical decisions pending development dataset.

## 9. Update and reversal instructions

Revert entries A1/A2/A3/A6/A11 with exact old snippets from ledger and restore corresponding tests; never revert only part of paired dependency/lock changes without updating spec.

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
### 2026-12-29T17:47:18+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-LINEAR_TREND
- **observed:** P-LINEAR_TREND: components/linear-trend contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:48+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-LINEAR_TREND
- **observed:** P-LINEAR_TREND: components/linear-trend contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
