---
spec_id: components/constants-operator-conventions
title: Constant × Fourier operator conventions and constant rationale
status: verified
revision: 4
last_updated: "2026-12-29T21:04:05+00:00"
current_code_refs:
  - "src/vangja/time_series.py:SimpleMultiplicativeTimeSeries"
  - "src/vangja/time_series.py:MultiplicativeTimeSeries"
  - "src/vangja/components/uniform_constant.py:UniformConstant"
  - "src/vangja/components/normal_constant.py:NormalConstant"
  - "src/vangja/components/beta_constant.py:BetaConstant"
related_specs:
  - components/uniform-constant-shared-anchor
  - models/model-2-timeseers-like
related_tests:
  - tests/test_components_audit_fixes.py
  - tests/test_time_series.py
ledger_ids:
  - A7
  - A9
  - A10
  - CORE-7
manual: false
probes:
  - probes/components/constants-operator-conventions/probe_constants_operator_conventions.py
---

## 1. Purpose and scope

Investigate notebook inconsistency between UniformConstant ** FourierSeasonality (centered c*(1+f)) and * (raw c*f) for Uniform/Normal/Beta constants.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Operator ** = centered multiplicative c*(1+f) adds deterministic c to trend/level; * = raw product c*f scales only seasonal term and has zero-product saddle at c=0 or f=0. For each constant family, evaluate matched models on same dataset/split/config.

## 3. Mathematical specification

Matched variants: for c in {UniformConstant(-1,1), NormalConstant(0,1), BetaConstant(-1,1,1,1)} compare M_no_const, M_star_star, M_star, crossing pooling/anchor where defined. Record notebook cells: notebook 06 uses **; smart-home notebook 01 code uses * despite prose; preserve reference comparison with the operator that produced it.

## 4. Assumptions, identifiability, and justification

No convention may be assumed silently. ** alters intercept/scale identifiability; * suffers saddle/sign symmetry. Canonical vangja convention selection must be supported by spec and empirical comparison.

## 5. Code-to-spec mapping

Operator classes in `time_series.py`; model builders in `looplib.models`; notebook cells under `docs/source/notebooks`; ledger CORE-7/A7/A9/A10.

## 6. Contracts and invariants

Both operators construct and predict; metrics recorded separately; no mixing of reference numbers; if docs correction needed, update notebook/doc and related tests.

## 7. Challenge hypotheses and probes

P-CONV-001: probe verifies both operator tree types and formula difference on simple components; manual model commands compare metrics. Expected structural pass; canonical selection deferred.

Probe script: `probes/components/constants-operator-conventions/probe_constants_operator_conventions.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

EMPIRICAL DECISION NEEDED. Structural only until M2/M3/M4 manual comparisons are recorded.

## 9. Update and reversal instructions

Switch canonical convention by updating model spec + notebook/docs + tests + ledger; reverting is choosing the other operator in model builders (no package-core change unless operator semantics change).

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
### 2026-12-29T17:47:06+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-CONSTANTS_OPERATOR_CONVENTIONS
- **observed:** P-CONSTANTS_OPERATOR_CONVENTIONS: components/constants-operator-conventions contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:36+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-CONSTANTS_OPERATOR_CONVENTIONS
- **observed:** P-CONSTANTS_OPERATOR_CONVENTIONS: components/constants-operator-conventions contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T21:04:05+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `dcbbfb33ac8038a68b5030d85420d45fee0abe027953de3686bc60bdccfa739d`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-002-constant-operator-vs-anchor: Compare Uniform/Normal/BetaConstant ** versus * and anchor semantics
- **observed:** [{"case_id": "M2-INDIVIDUAL", "metric": "all_year.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mape", "reason": "candidate metric missing"}]
- **decision:** reject candidate
- **files/tests changed:** modified `BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/beta-constant.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/components/normal-constant.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `src/vangja/components/beta_constant.py`, modified `src/vangja/components/normal_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
