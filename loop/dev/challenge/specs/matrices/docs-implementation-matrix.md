---
spec_id: matrices/docs-implementation-matrix
title: Docs and implementation consistency matrix
status: verified
revision: 3
last_updated: "2026-12-29T18:09:28+00:00"
current_code_refs:
  - README.md
  - docs/source/api.rst
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality"
  - "src/vangja/components/uniform_constant.py:UniformConstant"
  - "src/vangja/datasets/loaders.py:load_kaggle_temperature"
related_specs:
  - core/docs-public-api-contract
related_tests:
  - tests/test_types.py
  - tests/test_components_audit_fixes.py
ledger_ids:
  - DOC-1
  - DOC-2
  - DOC-3
  - CORE-16
manual: false
probes:
  - probes/matrices/docs-implementation-matrix/probe_docs_implementation_matrix.py
---

## 1. Purpose and scope

Check every documented formula, signature, unit and default against implementation, especially Fourier regularization sign, Kelvin/Celsius units, transfer t_scale_params, constructors and public exports.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Documentation is normative for users but code is normative for math; discrepancies are recorded as `known-deviation` or fixed together. Frequencies use valid pandas 3 aliases; temperature loader docs state actual output units; API reference includes all public exports.

## 3. Mathematical specification

Verify signatures/defaults via inspect, exported symbols via vangja.__all__, Fourier doc formula contains `+loss * min(0, old-new)` one-sided cap, NYC temperature docs state Kelvin while Kaggle loader documents Celsius conversion, README signatures match constructors, no stale removed-loop paths in package docs.

## 4. Assumptions, identifiability, and justification

Docs tests may check prose substrings but must not replace real behavioral tests. Generated docs warnings that reflect duplicate inherited attributes are reviewed separately from genuine defects.

## 5. Code-to-spec mapping

`README.md`, `docs/source/api.rst`, `src/vangja/types.py`, component docstrings and `docs/source/notebooks` references.

## 6. Contracts and invariants

Docs build/API imports pass; signatures match; formula signs consistent; no invalid FreqStr aliases; public exports stable; stale paths corrected with tests updated if behavior changes.

## 7. Challenge hypotheses and probes

P-DOCS-001: probe inspects public exports, signatures, docstrings, pandas frequency aliases, and README contract statements. Expected: all checks pass; discrepancies require spec update or code fix.

Probe script: `probes/matrices/docs-implementation-matrix/probe_docs_implementation_matrix.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/documentation only; notebooks are deliverable smoke artifacts, not full benchmark gates unless ran manually.

## 9. Update and reversal instructions

Docs-only correction reversal is textual (restore prior wording); never revert a code formula solely to match wrong docs. Link DOC-1/2/3/CORE-16 and update tests/spec together.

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
### 2026-12-29T17:45:57+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-DOCS_IMPLEMENTATION_MATRIX
- **observed:** P-DOCS_IMPLEMENTATION_MATRIX: matrices/docs-implementation-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:28+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-DOCS_IMPLEMENTATION_MATRIX
- **observed:** P-DOCS_IMPLEMENTATION_MATRIX: matrices/docs-implementation-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
