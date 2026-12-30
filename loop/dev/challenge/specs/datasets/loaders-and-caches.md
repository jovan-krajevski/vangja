---
spec_id: datasets/loaders-and-caches
title: Dataset loaders, caches and validation contracts
status: verified
revision: 3
last_updated: "2026-12-29T18:11:02+00:00"
current_code_refs:
  - src/vangja/datasets/loaders.py
  - src/vangja/datasets/generic_cache.py
  - src/vangja/datasets/melbourne_pedestrian.py
  - src/vangja/datasets/opsd_load.py
  - src/vangja/datasets/stocks.py
related_specs:
  - datasets/canonical-fixtures
  - datasets/synthetic-generators
related_tests:
  - tests/test_datasets.py
  - tests/test_datasets_audit_fixes.py
  - tests/test_stocks.py
  - tests/test_kaggle_loaders.py
  - tests/test_opsd_load.py
ledger_ids:
  - DATA-2
  - DATA-3
  - DATA-4
  - DATA-5
  - DATA-6
  - CORE-4
manual: false
probes:
  - probes/datasets/loaders-and-caches/probe_loaders_and_caches.py
---

## 1. Purpose and scope

Specify every loader output schema, date-bound semantics, missing/dropped reporting, cache cutoff behavior and unit contracts.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Loaders return ds datetime, y float, optional series; Kaggle date-only end bound normalized to end of day; empty data typed empty frames; smart-home timestamp parsing accepts numeric seconds or datetime strings and repairs the Kaggle HomeC sequential-second-per-row encoding into the intended 1-minute grid from the first timestamp, invalid rows dropped with warning; NYC temperature remains Kelvin, Kaggle temperature converts Kelvin->Celsius; load_stock_data returns train/test split at raw dates, interpolate=False default, interpolate=True applies within-split only and never across boundary; dropped tickers in attrs["dropped_series"] sorted + warning; generic_cache rejects empty/malformed, filters future rows strictly; OPSD standalone no next_loop imports; provenance refreshes SHA on mtime/size change; Melbourne transforms log1p/comfort actually applied and start bound respected.

## 3. Mathematical specification

Split-first calendar interpolation uses only same-split observations within each series observed range; no synthetic rows outside observed range. Date bounds inclusive semantics. Cache filename collisions prevented/safe ticker names. Stock point-in-time universe frozen Wikipedia revision handled in stocks spec; negative controls supported.

## 4. Assumptions, identifiability, and justification

Data loaders are the only access layer; loops/models never inline downloads. Availability/dropped series are surfaced in manifests, not hidden. Units documented and shape-invariant tests cover units where needed.

## 5. Code-to-spec mapping

Loader modules under src/vangja/datasets; tests datasets/stocks/kaggle/opsd; looplib fixture builders.

## 6. Contracts and invariants

Date bounds/empty schemas; unit contracts; within-split interpolation only; sorted dropped list + warning; generic_cache EmptyCacheError/validation; OPSD standalone importable; Melbourne transforms applied; nonnumeric/malformed rows logged/dropped explicitly.

## 7. Challenge hypotheses and probes

P-LOADER-001: probe exercises offline loader helpers (date bounds, interpolation split-only, empty frames, stock attrs, generic cache validation) without network; related tests run full loader unit suite. Expected offline pass.

Probe script: `probes/datasets/loaders-and-caches/probe_loaders_and_caches.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; real downloads are manual dataset steps and commit no data dumps (only manifest/hash).

## 9. Update and reversal instructions

Revert DATA-2..DATA-6 by ledger snippets/tests together; never reintroduce next_loop dependency without packaging update; keep old and new availability reporting if reverting schema.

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
### 2026-12-29T17:47:33+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-LOADERS_AND_CACHES
- **observed:** P-LOADERS_AND_CACHES: datasets/loaders-and-caches contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:11:02+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-LOADERS_AND_CACHES
- **observed:** P-LOADERS_AND_CACHES: datasets/loaders-and-caches contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
