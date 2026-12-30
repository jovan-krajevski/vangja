---
spec_id: core/preprocessing-scaling-validation
title: Data preprocessing, scaling and validation
status: verified
revision: 3
last_updated: "2026-12-29T18:10:22+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel._process_data"
  - "src/vangja/time_series.py:TimeSeriesModel._process_scale"
  - "src/vangja/time_series.py:TimeSeriesModel._validate_y_scale"
related_specs:
  - matrices/data-validity-matrix
  - core/pooling-hierarchy
related_tests:
  - tests/test_core_audit_fixes.py
  - tests/test_time_series.py
ledger_ids:
  - CORE-4
  - CORE-6
  - CORE-7
  - CORE-8
manual: false
probes:
  - probes/core/preprocessing-scaling-validation/probe_preprocessing_scaling_validation.py
---

## 1. Purpose and scope

Define input schema, datetime/time scaling, value scaling, group mapping and degenerate validation.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Required columns ds,y; optional series default for single series. t=(ds-ds_min)/(ds_max-ds_min), t_scale_params override shared across series. Scalers: maxabs y_scaled=y/max(abs(y)), y_min=0; minmax y_scaled=(y-y_min)/(y_max-y_min). scale_mode complete shares scaler; individual per group. Scales computed on fit rows only. Group code mapping sorted unique series via factorize; groups_ dict code->name.

## 3. Mathematical specification

Validation: empty/all-NaN raises; nonnumeric y raises; zero maxabs denominator raises; constant minmax denominator raises; single timestamp raises; invalid scaler/scale_mode/pool enums raise; non-finite scales raise; reserved "source" series name rejected in include_source_in_target; missing rows dropped from required cols with accounting/result metadata; sorting deterministic.

## 4. Assumptions, identifiability, and justification

Scaling is affine within group so additive trend/seasonality coefficients operate in scaled units; do not compare raw metrics across scale modes. Duplicate dates must be rejected/resolved explicitly; pipeline never peeks at test rows.

## 5. Code-to-spec mapping

`_process_data`, `_process_scale`, `_validate_y_scale`, `_get_scale_params`, include_source_in_target path, `get_group_definition`.

## 6. Contracts and invariants

Explicit errors per validation table; finite scale params; deterministic sorting; scale computed only on training rows; group mapping available in groups_; source cutoff/leakage responsibility on loop.

## 7. Challenge hypotheses and probes

P-DATA-001 verifies error/success contract and P-POOL-001 group ordering/no mutation; related tests cover all validation cases. Expected exact explicit errors.

Probe script: `probes/core/preprocessing-scaling-validation/probe_preprocessing_scaling_validation.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only.

## 9. Update and reversal instructions

Revert CORE-4/CORE-6/CORE-7/CORE-8 snippets/tests from ledger; do not weaken validation to silence a failure. Any behavior change updates this spec + challenge log.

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
### 2026-12-29T17:46:52+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-PREPROCESSING_SCALING_VALIDATION
- **observed:** P-PREPROCESSING_SCALING_VALIDATION: core/preprocessing-scaling-validation contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:22+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-PREPROCESSING_SCALING_VALIDATION
- **observed:** P-PREPROCESSING_SCALING_VALIDATION: core/preprocessing-scaling-validation contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
