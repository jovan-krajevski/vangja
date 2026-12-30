---
spec_id: datasets/synthetic-generators
title: Synthetic generator determinism and calendar periods
status: verified
revision: 3
last_updated: "2026-12-29T18:11:04+00:00"
current_code_refs:
  - "src/vangja/datasets/synthetic.py:generate_multi_store_data"
  - "src/vangja/datasets/synthetic.py:generate_hierarchical_products"
  - "src/vangja/utils.py:remove_random_gaps"
related_specs:
  - datasets/canonical-fixtures
related_tests:
  - tests/test_datasets.py
  - tests/test_datasets_audit_fixes.py
  - tests/test_utils_extended.py
  - tests/test_utils_audit_fixes.py
ledger_ids:
  - DATA-1
  - UTIL-3
manual: false
probes:
  - probes/datasets/synthetic-generators/probe_synthetic_generators.py
---

## 1. Purpose and scope

Specify current synthetic generators local RNG/no global mutation, calendar-day seasonal periods, calendar dates/shapes, and current exact remove_random_gaps placement.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Current generate_multi_store_data(seed=42): 5 stores × dates 2015-01-01..2019-12-31 daily = 9130 rows; local np.random.default_rng(seed); trend/seasonality use t_days calendar offsets and periods 365.25/7 days. generate_hierarchical_products(seed=42, include_all_year=True): 6 series × 730 daily dates 2018-01-01..2019-12-31; piecewise trend normalized t with changepoints; local RNG. remove_random_gaps(n_gaps=4, gap_fraction=0.2): exact stars-and-bars non-overlapping placement when possible, gap_size=int(n*f) >=1 else ValueError, optional random_state int/Generator, no global RNG mutation when supplied.

## 3. Mathematical specification

Legacy notebook golden fixtures for D-MULTISTORE/D-TIMESEERS use copied old global-np.random row-index generators + old greedy remove_random_gaps; current generators are tested separately and not compared numerically to legacy fixtures. Determinism check: same seed twice identical arrays; global np.random state unchanged; periods correct for non-daily frequency (e.g. hourly dates).

## 4. Assumptions, identifiability, and justification

Changing generator algorithm changes all synthetic values (ledger DATA-1); treat fixture freeze as immutable. remove_random_gaps old greedy could under-place gaps; new exact output differs (UTIL-3). Validate gap_fraction bounds and n_gaps positive.

## 5. Code-to-spec mapping

src/vangja/datasets/synthetic.py, src/vangja/utils.py remove_random_gaps, looplib legacy copies, tests datasets_audit/utils_audit.

## 6. Contracts and invariants

Same-seed exact DataFrame equality; no global RNG mutation; calendar-day periods independent of freq; gap count exact where mathematically possible; invalid fractions raise; shapes/date ranges exact.

## 7. Challenge hypotheses and probes

P-SYNTH-001: probe checks current generator determinism/no global RNG mutation, calendar shape counts, gap exactness/errors and legacy fixture counts; related tests cover edge cases. Expected deterministic pass.

Probe script: `probes/datasets/synthetic-generators/probe_synthetic_generators.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; values differ from legacy fixtures intentionally documented in DATA-1.

## 9. Update and reversal instructions

Revert DATA-1/UTIL-3 via ledger snippets and restore tests; do not silently change frozen legacy fixtures or compare current generator metrics across eras.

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
### 2026-12-29T17:47:34+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-SYNTHETIC_GENERATORS
- **observed:** P-SYNTHETIC_GENERATORS: datasets/synthetic-generators contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:11:04+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-SYNTHETIC_GENERATORS
- **observed:** P-SYNTHETIC_GENERATORS: datasets/synthetic-generators contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
