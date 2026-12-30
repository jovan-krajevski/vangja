---
spec_id: matrices/composition-matrix
title: Composition operator matrix
status: verified
revision: 3
last_updated: "2026-12-29T18:09:24+00:00"
current_code_refs:
  - "src/vangja/time_series.py:AdditiveTimeSeries"
  - "src/vangja/time_series.py:MultiplicativeTimeSeries"
  - "src/vangja/time_series.py:SimpleMultiplicativeTimeSeries"
related_specs:
  - core/composition-operators
  - core/prediction-inverse-scaling-uncertainty
related_tests:
  - tests/test_time_series.py
  - tests/test_utils.py
ledger_ids:
  - CORE-6
  - CORE-7
  - CORE-8
manual: false
probes:
  - probes/matrices/composition-matrix/probe_composition_matrix.py
---

## 1. Purpose and scope

Challenge {+, *, **} × {complete, partial, individual} × multi-group × MAP/MCMC × component-column/yhat units.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

For any model tree T = L op R: + gives f+g; ** gives f*(1+g) (centered multiplicative); * gives f*g (raw product). Component columns yhat_* correspond to leaf contributions in scaled space; total prediction columns are inverse-scaled once, avoiding y_min double-counting.

## 3. Mathematical specification

Recursive prediction: _predict calls _predict_map or _predict_mcmc per leaf and folds via operator semantics. Component columns remain scaled; only total yhat_<group> is inverse-scaled using scaler and y_scale_params. Verify mixed pooling and group-code remapping across composition.

## 4. Assumptions, identifiability, and justification

Raw product f*g has zero-gradient saddle at g=0 and sign/scale symmetry with free f; centered ** avoids g=0 collapse via c*(1+f). Tree order and component indices must be deterministic for naming and serialization.

## 5. Code-to-spec mapping

`TimeSeriesModel.__add__/__mul__/__pow__`, CombinedTimeSeries subclasses, `_predict`, `_predict_map`, `_predict_mcmc`, `_get_leaf_components`, `_assign_model_idx`, `_predict_columns`.

## 6. Contracts and invariants

Prediction finite; column contract enforced; no double inverse scaling; component indices stable; mixed pooling model group mapping works; shape and dtype invariants for n_groups=1.

## 7. Challenge hypotheses and probes

P-COMPOSE-001: probe asserts operator classes, deterministic string/leaf indices, and constant/component prediction folding on tiny models; related tests cover full prediction paths. Expected: additive/multiplicative/raw formulas exact within float tolerance.

Probe script: `probes/matrices/composition-matrix/probe_composition_matrix.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only for operator semantics; notebook reference metrics are gated in Model 1/2 manual specs.

## 9. Update and reversal instructions

Every operator semantics change must record old/new tree-folding and column contract in the ledger. To revert, restore the previous fold formula and column inverse-scaling point in `time_series.py` and update tests; re-run composition probe and Model 1 manual gate.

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
### 2026-12-29T17:45:52+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-COMPOSITION_MATRIX
- **observed:** P-COMPOSITION_MATRIX: matrices/composition-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:24+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-COMPOSITION_MATRIX
- **observed:** P-COMPOSITION_MATRIX: matrices/composition-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
