---
spec_id: core/observation-noise-sigma
title: Observation noise sigma contract
status: verified
revision: 5
last_updated: "2026-12-30T21:41:14+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel.fit"
related_specs:
  - core/inference-optimization-samplers
  - core/prediction-inverse-scaling-uncertainty
related_tests:
  - tests/test_time_series.py
  - tests/test_core_audit_fixes.py
ledger_ids:
  - CORE-11
  - CORE-21
manual: false
probes:
  - probes/core/observation-noise-sigma/probe_observation_noise_sigma.py
---

## 1. Purpose and scope

Specify likelihood y_i ~ Normal(mu_i, sigma_{g(i)}), sigma priors and pooling.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

mu_i scaled linear predictor; sigma_sd HalfNormal prior scale; complete scalar sigma, individual sigma_g per group, partial sigma_sigma/sigma_offset hierarchy with shrinkage. Prediction uncertainty uses posterior sigma draws or MAP residual fallback.

## 3. Mathematical specification

Prior sigma ~ HalfNormal(sigma_sd). Partial hierarchy scale sigma_sd/sigma_shrinkage_strength; offsets standardized Normal(0,1). MAP uncertainty uses max(fit sigma, residual sigma) * s_g * scale * sqrt(1+h_g/n_g) heuristic with per-group h_g,n_g, residual dof nu_g=max(n_g-p_g,1), residual-standard-error factor s_g=sqrt(n_g/nu_g), and p_g allocated from free mean-parameter scalars excluding observation-noise sigma* variables; graph-unavailable fallback keeps nu_g=max(n_g-2,1), s_g=1 (CORE-21).

## 4. Assumptions, identifiability, and justification

Residual noise couples with fit; MAP residual intervals are heuristic not posterior predictive. sigma cannot absorb deterministic misfit without residual diagnostics.

## 5. Code-to-spec mapping

`TimeSeriesModel.fit` likelihood/priors, `predict_uncertainty` sigma/posterior draw branch, fit_info diagnostics.

## 6. Contracts and invariants

Non-negative sigma; deterministic per-group indexing; no transformed sigma_log leakage in MAP summary; residual failure warning/fallback explicit.

## 7. Challenge hypotheses and probes

P-SIGMA-001: probe checks posterior/initval shape per pooling and MAP uncertainty monotonic interval/fallback behavior; related tests cover likelihood. Expected finite positive sigma and proper shape.

Probe script: `probes/core/observation-noise-sigma/probe_observation_noise_sigma.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; calibration heuristic explicitly labelled. CORE-21 finite-sample residual-dof calibration (development only, seed 42): M1-AIR-ADD interval coverage error `0.1318 -> 0.0409`, interval score `311.09 -> 211.70`; M1-AIR-MULT interval score `194.53 -> 114.75`; details in `core/prediction-inverse-scaling-uncertainty.md` and `loop/BEHAVIOR_CHANGE_LEDGER.md` CORE-21.

## 9. Update and reversal instructions

If sigma pooling formula changes, pair with ledger CORE-11 and prediction uncertainty tests; revert old sigma branch and tests together. Revert CORE-21 MAP interval calibration by following the CORE-21 reversal in `core/prediction-inverse-scaling-uncertainty.md` and `loop/BEHAVIOR_CHANGE_LEDGER.md` (restore df=n-2 and unit scale).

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
### 2026-12-29T17:46:39+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-OBSERVATION_NOISE_SIGMA
- **observed:** P-OBSERVATION_NOISE_SIGMA: core/observation-noise-sigma contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:10+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-OBSERVATION_NOISE_SIGMA
- **observed:** P-OBSERVATION_NOISE_SIGMA: core/observation-noise-sigma contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-30T11:57:00+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `69a3c06726fa80202db4cf82f7185f49989cedb9a5733838ea1c0543640281e9`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-032: Model residual autocorrelation in the likelihood (AR(1) error term) instead of a MAP/MAPX-only post-hoc point adjustment
- **observed:** {"improvements": 18, "regressions": 11}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/observation-noise-sigma.md`, modified `loop/dev/challenge/specs/core/prediction-inverse-scaling-uncertainty.md`, modified `loop/dev/challenge/specs/models/model-1-prophet-like.md`, modified `src/vangja/time_series.py`, modified `tests/test_core_audit_fixes.py`, modified `tests/test_time_series.py`, modified `tests/test_uniform_constant_anchor.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T21:41:14+00:00 — E-0008-h-008-prediction-scaling-uncertainty

- **actor/tool:** worker/challenge-loop candidate E-0008-h-008-prediction-scaling-uncertainty (CORE-21)
- **working-tree hash:** `uncommitted-working-tree` (no commit/push)
- **environment:** PyMC 6.5.1 / PyTensor 3.4.1 / ArviZ 1.4.0 / pandas 3.1.2
- **hypothesis/probe:** H-008-prediction-scaling-uncertainty: Challenge inverse scaling, component columns and MAP uncertainty behavior
- **observed:** MAP uncertainty noise estimate is calibrated to residual degrees of freedom (`nu_g = n_g - p_g`) and residual-standard-error scale (`sqrt(n_g/nu_g)`), leaving sigma fit/likelihood untouched and M2-PARTIAL bit-identical; M1-AIR-ADD/MULT interval coverage and interval-score diagnostics improve as recorded in `core/prediction-inverse-scaling-uncertainty.md`.
- **decision:** pending engine targeted/guardrail validation (development only)
- **files/tests changed:** `src/vangja/time_series.py` (`_map_mean_parameter_count`, `_map_residual_dof_scale`), `tests/test_core_audit_fixes.py::TestUncertaintyFixes`, `loop/BEHAVIOR_CHANGE_LEDGER.md` CORE-21, this spec.
- **open risks / follow-up:** interval-calibration heuristic still not a posterior predictive; engine must run full guardrail matrix and revert CORE-21 on any regression.
