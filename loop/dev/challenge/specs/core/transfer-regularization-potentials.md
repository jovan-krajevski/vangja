---
spec_id: core/transfer-regularization-potentials
title: Transfer regularization potentials
status: verified
revision: 4
last_updated: "2026-12-29T22:39:10+00:00"
current_code_refs:
  - "src/vangja/components/linear_trend.py:LinearTrend._definition"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._definition"
related_specs:
  - matrices/math-sign-gradient-matrix
  - components/fourier-shift-for-tune
related_tests:
  - tests/test_regularization.py
ledger_ids:
  - A4
  - CORE-9
  - DOC-1
manual: false
probes:
  - probes/core/transfer-regularization-potentials/probe_transfer_regularization_potentials.py
---

## 1. Purpose and scope

Specify signs, gates, normalization and group sums for trend and seasonal transfer potentials; distinguish potential from prior.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Trend: V_trend = -loss * Σ_g (end_slope_g - slope_transferred_mean)^2 in all pooling modes, where left side end_slope = slope + Σδ and right side uses slope. Seasonality: V_season = loss * Σ_g λ_g * min(0, ||f_old||_g^2 - ||f_new,g||^2), f_old from transferred source beta mean, λ_g=1/n_t if period > 2*n_obs,g else 0; n_t grid resolution. V<=0, growth beyond source energy penalized.

## 3. Mathematical specification

Potential value adds directly to log-posterior (subtractive penalty). Verify numeric sign, gradient, group sum, exact n_obs gate and shift_for_tune phase invariance. Loss factor multiplies potential; loss=0 disables.

## 4. Assumptions, identifiability, and justification

These are not normalized priors and do not add normalization constants. One-sided Fourier cap prevents amplitude growth but not arbitrary shape redistribution at equal/lower energy. Rapidly varying gradient at boundaries; use full-period grid.

## 5. Code-to-spec mapping

`LinearTrend._definition` trend potential, `FourierSeasonality._definition` seasonal potential; docs corrected in architecture/failure-modes; tests compile pytensor expressions.

## 6. Contracts and invariants

Trend zero at equality; Fourier cap one-sided; exact gate period > 2*n_obs; group sums; finite-difference gradient matches symbolic; no gate for missing transferred source (skip potential).

## 7. Challenge hypotheses and probes

P-MATH-001 covers potential signs/symmetry/gradients; P-REG-001 checks period gate and shift invariance. Expected probes pass; related tests full contract.

Probe script: `probes/core/transfer-regularization-potentials/probe_transfer_regularization_potentials.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; A4 shift empirical field remains open.

## 9. Update and reversal instructions

Reverse code to old trend/seasonal potential snippets in ledger A4/CORE-9; DOC-1 is docs-only. Coordinate with tests/test_regularization.py; never flip sign without empirical/contract revision.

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
### 2026-12-29T17:47:00+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-TRANSFER_REGULARIZATION_POTENTIALS
- **observed:** P-TRANSFER_REGULARIZATION_POTENTIALS: core/transfer-regularization-potentials contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:31+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-TRANSFER_REGULARIZATION_POTENTIALS
- **observed:** P-TRANSFER_REGULARIZATION_POTENTIALS: core/transfer-regularization-potentials contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T22:39:10+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `1a84b2caa60bcaea2ac7bbd240c3d1de766ad7a599bceb351a9f1acf46ca6b57`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-007-transfer-regularization: Challenge trend/seasonality transfer regularization gates and scales
- **observed:** [{"case_id": "M2-INDIVIDUAL", "metric": "all_year.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mape", "reason": "candidate metric missing"}]
- **decision:** reject candidate
- **files/tests changed:** modified `BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
