---
spec_id: components/fourier-shift-for-tune
title: FourierSeasonality shift_for_tune
status: verified
revision: 4
last_updated: "2026-12-29T21:38:40+00:00"
current_code_refs:
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._definition"
related_specs:
  - components/fourier-seasonality
  - core/transfer-regularization-potentials
related_tests:
  - tests/test_components_audit_fixes.py
  - tests/test_regularization.py
ledger_ids:
  - A4
manual: false
probes:
  - probes/components/fourier-shift-for-tune/probe_fourier_shift_for_tune.py
---

## 1. Purpose and scope

Version the experimental shift_for_tune branch: shift RV prior Normal(0, period/4), scalar complete vs per-group vector, prediction and phase-invariant energy.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Shift Δ ~ Normal(0, period/4) days; basis uses t_days+Δ. Complete pooling scalar shift; partial/individual per-group vector shift_g; prediction selects scalar or group-specific shift. Energy grid spans one full period; shifting a full-period Fourier grid preserves total energy.

## 3. Mathematical specification

t_shifted = t_days + shift; θ=2πh t_shifted/period; potential uses full-period grid with old/new Fourier energies. Phase invariance: Σ_t ||f(t+Δ)||² independent of Δ for full period grid; do not change λ normalization accidentally.

## 4. Assumptions, identifiability, and justification

Shift introduces an extra free phase parameter and can trade off with trend/intercept or other seasonal terms; treat as experimental until empirical comparison on development data. Complete pooling uses scalar to match single shape; non-complete retains per-group dim.

## 5. Code-to-spec mapping

`FourierSeasonality._definition` shift branch; `_fourier_series(shift=...)`; shift prediction helper; ledger A4.

## 6. Contracts and invariants

Shape rules for scalar/vector shift; finite MAP/MCMC predictions; prior Normal(0,period/4); energy invariance test within tolerance; gate still uses transferred old coefficients means.

## 7. Challenge hypotheses and probes

P-SHIFT-001: probe checks shift branch RV prior/scale/shape and full-period energy invariance via basis computation; P-SHIFT-002 (manual) compares shift=False/True forecast metrics. Expected structural pass; empirical deferred.

Probe script: `probes/components/fourier-shift-for-tune/probe_fourier_shift_for_tune.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; A4 remains empirical decision needed for predictive benefit.

## 9. Update and reversal instructions

Reverse to old no-op shift branch using ledger A4 snippet (remove shift RV and use original basis) or revert to previous scalar handling; update tests that expect shift keys; never leave hidden RV in names.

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
### 2026-12-29T17:47:15+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-FOURIER_SHIFT_FOR_TUNE
- **observed:** P-FOURIER_SHIFT_FOR_TUNE: components/fourier-shift-for-tune contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:45+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-FOURIER_SHIFT_FOR_TUNE
- **observed:** P-FOURIER_SHIFT_FOR_TUNE: components/fourier-shift-for-tune contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T21:38:40+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `6880fcbcc5ad49e399754ab3028730b9189d1b60702e58c2b5b83eaeca787492`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-004-fourier-shift-for-tune: Challenge FourierSeasonality shift_for_tune transfer behavior
- **observed:** [{"case_id": "M2-INDIVIDUAL", "metric": "all_year.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mape", "reason": "candidate metric missing"}]
- **decision:** reject candidate
- **files/tests changed:** modified `BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_components_audit_fixes.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
