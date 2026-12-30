---
spec_id: matrices/shape-pooling-matrix
title: Shape and pooling matrix
status: verified
revision: 3
last_updated: "2026-12-29T18:09:48+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel._process_data"
  - "src/vangja/components/linear_trend.py:LinearTrend"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality"
  - "src/vangja/components/flat_trend.py:FlatTrend"
  - "src/vangja/components/uniform_constant.py:UniformConstant"
  - "src/vangja/components/normal_constant.py:NormalConstant"
  - "src/vangja/components/beta_constant.py:BetaConstant"
related_specs:
  - core/pooling-hierarchy
  - core/model-state-naming-init-serialization
related_tests:
  - tests/test_time_series.py
  - tests/test_components_audit_fixes.py
ledger_ids:
  - CORE-8
  - A12
manual: false
probes:
  - probes/matrices/shape-pooling-matrix/probe_shape_pooling_matrix.py
---

## 1. Purpose and scope

Cover every component × pooling mode × n_groups ∈ {1, >1} for MAP/MCMC/VI prediction and initvals, ensuring non-complete pooling always has a per-group dimension.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Groups are sorted unique series names mapped to integer codes; complete pooling collapses to scalar parameters; partial/individual keep shape (n_groups, ...) even when n_groups=1. Prediction columns are yhat_<code> and inverse-scaled with group-specific or shared y_scale_params.

## 3. Mathematical specification

For each component C and pool P: build C(P) on tiny 1-series and 2-series frames, compile MAP model, verify every free RV shape, initval keys (name-keyed), prediction 1-D columns, group indexing [group_code], and finite output. Add small complete/partial/individual manual posterior fits where feasible; never infer covariance from mean-field ADVI.

## 4. Assumptions, identifiability, and justification

Singleton groups are a common squeeze bug: scipy/numpy scalar arrays must not erase group dimension when pool_type != complete. Pools must be explicit enums and invalid values rejected.

## 5. Code-to-spec mapping

`TimeSeriesModel._process_data`, `get_group_definition`, component `_definition` branches, `_predict_map`, `_predict_mcmc`, `_get_initval`; guard tests in components audit suite.

## 6. Contracts and invariants

Map strict numeric seeds; shape rules; no NaN/Inf prediction; invalid pool_type raises; default `series` accepted for single group; group ordering deterministic.

## 7. Challenge hypotheses and probes

P-SHAPE-001: probe builds components under complete/partial/individual and singleton/multi-group, verifies shapes and prediction columns. P-SHAPE-002: compare MAP predictions for repeated seeds. Fixtures are in-memory synthetic. Expected: no squeeze crash, finite output.

Probe script: `probes/matrices/shape-pooling-matrix/probe_shape_pooling_matrix.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only for matrix coverage; no predictive superiority claim. Full pytest baseline covers existing regressions.

## 9. Update and reversal instructions

Old/new component pooling branches are recorded per component ledger entry (CORE-8, A12); revert component code and its unit tests together. Re-run probe and relevant component tests after any switch.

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
### 2026-12-29T17:46:16+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-SHAPE_POOLING_MATRIX
- **observed:** P-SHAPE_POOLING_MATRIX: matrices/shape-pooling-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:48+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-SHAPE_POOLING_MATRIX
- **observed:** P-SHAPE_POOLING_MATRIX: matrices/shape-pooling-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
