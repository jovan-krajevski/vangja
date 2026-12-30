---
spec_id: core/docs-public-api-contract
title: Docs, public API and contract drift
status: verified
revision: 3
last_updated: "2026-12-29T18:09:57+00:00"
current_code_refs:
  - README.md
  - docs/source/api.rst
  - src/vangja/__init__.py
  - src/vangja/types.py
related_specs:
  - matrices/docs-implementation-matrix
  - core/reproducibility-environment-packaging
related_tests:
  - tests/test_types.py
  - tests/test_components_audit_fixes.py
ledger_ids:
  - CORE-16
  - DOC-1
  - DOC-2
  - DOC-3
manual: false
probes:
  - probes/core/docs-public-api-contract/probe_docs_public_api_contract.py
---

## 1. Purpose and scope

Keep README signatures/defaults, API reference exports, type aliases, docstrings and notebook paths synchronized with code.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Public exports include TimeSeriesModel, CombinedTimeSeries, AdditiveTimeSeries, MultiplicativeTimeSeries, SimpleMultiplicativeTimeSeries, types; FreqStr aliases valid in pandas 3; __version__ matches pyproject; component constructor signatures/docstrings accurate; no stale removed-loop paths in package docs.

## 3. Mathematical specification

Docs checks compare inspect.signature defaults to documented signatures, public __all__, valid pandas frequency aliases, Fourier sign equation +loss*min(0,old-new), temperature units (NYC Kelvin; Kaggle Celsius conversion), transfer t_scale_params requirement, notebook filename typo fixed.

## 4. Assumptions, identifiability, and justification

Generated docs warnings from duplicate inherited attributes are reviewed; genuine broken links/typos are defects. Docs consistency does not replace behavioral regression tests.

## 5. Code-to-spec mapping

README.md, docs/source/{api.rst,conf.py,uncertainty.md,notebooks}, src/vangja/{__init__,types}.py, component docstrings; tests types/plot/component audit.

## 6. Contracts and invariants

API imports/exports pass; signatures match; type aliases accepted by pandas; doc formulas/signs/units match; docs build exit 0; no stale paths.

## 7. Challenge hypotheses and probes

P-DOCS-001 checks exports/signatures/aliases/doc strings; P-DOCS-002 potential docs build smoke if configured. Expected passes; discrepancies recorded/fixed.

Probe script: `probes/core/docs-public-api-contract/probe_docs_public_api_contract.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/documentation only.

## 9. Update and reversal instructions

Docs corrections are reversible textually; never alter formula code to match stale docs. Revert DOC-1/2/3/CORE-16 with ledger snippets and tests/types updates together; record in spec log.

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
### 2026-12-29T17:46:26+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-DOCS_PUBLIC_API_CONTRACT
- **observed:** P-DOCS_PUBLIC_API_CONTRACT: core/docs-public-api-contract contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:57+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-DOCS_PUBLIC_API_CONTRACT
- **observed:** P-DOCS_PUBLIC_API_CONTRACT: core/docs-public-api-contract contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
