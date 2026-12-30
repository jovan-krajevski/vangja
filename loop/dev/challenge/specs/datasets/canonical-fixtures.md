---
spec_id: datasets/canonical-fixtures
title: Canonical challenge datasets and frozen fixtures
status: verified
revision: 3
last_updated: "2026-12-29T18:11:00+00:00"
current_code_refs:
  - loop/dev/challenge/looplib/fixtures.py
  - loop/dev/challenge/looplib/models.py
related_specs:
  - datasets/loaders-and-caches
  - datasets/synthetic-generators
  - models/model-1-prophet-like
related_tests:
  - tests/test_challenge_loop.py
  - tests/test_datasets_audit_fixes.py
ledger_ids:
  - DATA-1
  - UTIL-3
manual: false
probes:
  - probes/datasets/canonical-fixtures/probe_canonical_fixtures.py
---

## 1. Purpose and scope

Define canonical datasets D-AIR, D-PEYTON, D-MULTISTORE, D-TIMESEERS, D-RADTKE, D-SMARTHOME, D-STOCKS, exact fixtures, splits, roles and manifest/hash verification.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Each fixture lives at fixtures/<DATASET_ID>/ with CSV files and fixture_manifest.json (schema challenge-fixture-1) recording recipe, source, row counts/date range/columns/series, seeds [42], file SHA-256. D-AIR 144 rows train132/test12; D-PEYTON 2905 train2540/test365; D-MULTISTORE legacy 5×1826 train1461/test365; D-TIMESEERS legacy gapped counts all_year730 summer_1 292 summer_2 146 summer_3 146 winter_1 146 winter_2 292 plus clean snapshot and origin 2019-01-01; D-RADTKE temp/sales 822 rows train sales106/test716; D-SMARTHOME temp train821/appliance 4×351 train91/test260; D-STOCKS context/targets with fixed STOCKS_CHALLENGE_TICKERS and trading-day default.

## 3. Mathematical specification

Fixture builders use real vangja.datasets loaders for real/synthetic data except legacy notebook-era generator functions copied verbatim into looplib.fixtures for D-MULTISTORE/D-TIMESEERS and legacy greedy remove_random_gaps. Verification recomputes SHA-256 and fails closed on mismatch; D-SMARTHOME fixture shape is checked against 4×351 appliance rows spanning 2016-01-01..2016-12-16 with 91/260 day train/test split per series. Settlement/availability: D-SMARTHOME/D-STOCKS record loader availability errors/dropped tickers, never silently drop.

## 4. Assumptions, identifiability, and justification

Synthetic drift from current generator is intentional and tested separately in datasets/synthetic-generators; never compare metrics across fixture hashes. Fast policy: one split/origin, stocks subset only, seed 42, no full 466-ticker universe model runs.

## 5. Code-to-spec mapping

`looplib.fixtures.DATASET_METADATA`, builders `_prepare_*`, `prepare_fixture`, `verify_fixture`, `fixture_splits`; model case dataset mapping in `looplib.models`; `/dataset` command.

## 6. Contracts and invariants

Manifest schema fields complete; SHA-256 verifies; split shapes/dates match guide; legacy counts exact; missing/unavailable fixture produces failed dataset step with availability record and never blocks unrelated automated specs; fixture check never modifies data silently.

## 7. Challenge hypotheses and probes

P-FIXTURE-001: probe validates metadata registry, canonical counts for legacy fixtures, manifest schema and split date invariants; manual `/dataset` builds/verifies real fixtures. Expected deterministic hashes and counts.

Probe script: `probes/datasets/canonical-fixtures/probe_canonical_fixtures.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural contract enforced by probe; actual fixture manifests created by manual dataset steps; no model performance claim here.

## 9. Update and reversal instructions

If a fixture recipe/seed changes, bump manifest schema/version and spec, record why in challenge log; old/new fixtures never silently overwrite without force. Reverting DATA-1/UTIL-3 generator behavior is separate; do not edit frozen fixture CSVs.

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
### 2026-12-29T17:47:31+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-CANONICAL_FIXTURES
- **observed:** P-CANONICAL_FIXTURES: datasets/canonical-fixtures contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:11:00+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-CANONICAL_FIXTURES
- **observed:** P-CANONICAL_FIXTURES: datasets/canonical-fixtures contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
