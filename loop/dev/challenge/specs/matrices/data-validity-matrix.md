---
spec_id: matrices/data-validity-matrix
title: Data validity matrix
status: verified
revision: 3
last_updated: "2026-12-29T18:09:26+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel._process_data"
  - "src/vangja/time_series.py:TimeSeriesModel._process_scale"
  - "src/vangja/time_series.py:TimeSeriesModel._make_future_df"
related_specs:
  - core/preprocessing-scaling-validation
related_tests:
  - tests/test_core_audit_fixes.py
  - tests/test_datasets_audit_fixes.py
ledger_ids:
  - CORE-4
  - CORE-6
  - CORE-7
  - UTIL-4
manual: false
probes:
  - probes/matrices/data-validity-matrix/probe_data_validity_matrix.py
---

## 1. Purpose and scope

Challenge valid/degenerate input data (empty, all-NaN, zero maxabs, constant minmax, single timestamp, extra NaN columns, unsorted/duplicate dates, non-daily frequencies) × scalers × scale modes.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Input schema: ds datetime parseable, y numeric, optional series. Scaling: maxabs y_scaled=y/max(abs(y)) with y_min=0; minmax y_scaled=(y-y_min)/(y_max-y_min); scales computed only on fitting rows. Time t normalized from ds_min/ds_max; t_scale_params override must be shared across series.

## 3. Mathematical specification

Valid degenerate cases either succeed with documented values or raise explicit ValueErrors/TypeErrors. Invalid enums raise. Non-daily frequency uses pandas offset grid and must reject invalid frequency aliases. Missing dates are dropped only with accounting and warnings where documented.

## 4. Assumptions, identifiability, and justification

Do not silently coerce empty/all-NaN/zero scale/degenerate minmax into NaN models. Single-timestamp data is rejected; duplicate timestamps are rejected or resolved explicitly (never silent). NaN in y is dropped and reported.

## 5. Code-to-spec mapping

`_process_data`, `_process_scale`, `_make_future_df`, `_validate_y_scale`, `_validate_enums`; dataset loader validation in `src/vangja/datasets`.

## 6. Contracts and invariants

Explicit errors for empty/all-NaN/zero maxabs/constant minmax/single timestamp; non-numeric y rejected; unsorted dates sorted deterministically; duplicate dates handled per contract; scales use fit rows only.

## 7. Challenge hypotheses and probes

P-DATA-001: probe feeds degenerate and valid frames to a tiny model and asserts error/success contract; also checks future date grid for valid frequencies. Expected: explicit errors, no silent NaN, deterministic date generation.

Probe script: `probes/matrices/data-validity-matrix/probe_data_validity_matrix.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; no forecast accuracy claim.

## 9. Update and reversal instructions

Reverting a validation change requires restoring old permissive behavior and old tests; record in ledger CORE-4/CORE-6/CORE-7/UTIL-4. Keep future-grid and scaling changes paired with their tests.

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
### 2026-12-29T17:45:55+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-DATA_VALIDITY_MATRIX
- **observed:** P-DATA_VALIDITY_MATRIX: matrices/data-validity-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:26+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-DATA_VALIDITY_MATRIX
- **observed:** P-DATA_VALIDITY_MATRIX: matrices/data-validity-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
