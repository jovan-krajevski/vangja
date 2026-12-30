---
spec_id: matrices/provenance-metadata-matrix
title: Provenance and metadata matrix
status: verified
revision: 3
last_updated: "2026-12-29T18:09:37+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel.fit"
  - "src/vangja/time_series.py:TimeSeriesModel.marginal_transfer_prior"
  - "src/vangja/datasets/stocks.py:load_stock_data"
related_specs:
  - core/reproducibility-environment-packaging
  - core/transfer-learning-provenance
  - datasets/canonical-fixtures
related_tests:
  - tests/test_core_audit_fixes.py
  - tests/test_datasets_audit_fixes.py
  - tests/test_stocks.py
ledger_ids:
  - CORE-9
  - CORE-15
  - DATA-3
manual: false
probes:
  - probes/matrices/provenance-metadata-matrix/probe_provenance_metadata_matrix.py
---

## 1. Purpose and scope

Challenge fit_info, transfer summaries/digests, training-only cutoff behavior, data hash/cache behavior and missing-variable reporting.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

fit_info records method, scaler, scale_mode, seed, timestamp, versions, diagnostics and no deceptive transformed variables. Transfer reports record source digest variables, source_draws SHA-256, per-variable/joint moments, fallback status. Fixture manifests record file SHA-256, row/date/shape metadata and seed 42.

## 3. Mathematical specification

Hash inputs deterministically (JSON sorted keys; CSV stable line endings); compute digest over variables actually read; verify SHA-256 before model use and fail closed on mismatch. Training-only preprocessing must never use future/test rows; split-first interpolation is within split only.

## 4. Assumptions, identifiability, and justification

Every reported number must trace to artifact path + fixture SHA; silent drops (tickers, missing source variables, failed fits) are findings and must be listed. Metadata is JSON-serialisable and stable.

## 5. Code-to-spec mapping

`fit_info` construction, `_get_marginal_digest_source_vars`, `marginal_transfer_prior`, dataset `attrs["dropped_series"]`, fixture manifest helpers in `looplib.fixtures`.

## 6. Contracts and invariants

No missing seed/version/hash in run manifest; hash mismatch blocks model; missing source variables produce explicit report; dropped tickers listed; no future leakage in split-first interpolation.

## 7. Challenge hypotheses and probes

P-PROV-001: probe builds tiny fit_info and synthetic transfer digest, verifies deterministic hash/digest and missing-variable report; fixture verification checked by P-FIXTURE contract. Expected: stable hash, explicit missing report.

Probe script: `probes/matrices/provenance-metadata-matrix/probe_provenance_metadata_matrix.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only.

## 9. Update and reversal instructions

Provenance changes pair with manifest schema and tests; revert old minimal fit_info only with ledger CORE-9/CORE-15 and restore manifest fields. Never revert by deleting hashes.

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
### 2026-12-29T17:46:06+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-PROVENANCE_METADATA_MATRIX
- **observed:** P-PROVENANCE_METADATA_MATRIX: matrices/provenance-metadata-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:37+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-PROVENANCE_METADATA_MATRIX
- **observed:** P-PROVENANCE_METADATA_MATRIX: matrices/provenance-metadata-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
