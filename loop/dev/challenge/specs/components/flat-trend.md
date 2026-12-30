---
spec_id: components/flat-trend
title: FlatTrend component contract
status: verified
revision: 3
last_updated: "2026-12-29T18:10:39+00:00"
current_code_refs:
  - "src/vangja/components/flat_trend.py:FlatTrend"
related_specs:
  - core/pooling-hierarchy
  - matrices/transfer-matrix
related_tests:
  - tests/test_time_series.py
  - tests/test_components_audit_fixes.py
ledger_ids:
  - CORE-8
  - A2
  - A12
manual: false
probes:
  - probes/components/flat-trend/probe_flat_trend.py
---

## 1. Purpose and scope

Specify FlatTrend intercept prior, complete/partial/individual pooling, tune_method branches and shape behavior including singleton groups.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Intercept = m scalar for complete, m_shared + offset_g * sigma_g for partial, independent m_g for individual. Data-derived intercept initval; strings accepted for named initvals.

## 3. Mathematical specification

Complete: m ~ Normal(intercept_mean, intercept_sd). Partial: m_shared ~ Normal(intercept_mean, intercept_sd); sigma_m ~ HalfNormal(intercept_sd/shrinkage_strength); offset_g ~ Normal(0,1); m_g=m_shared+sigma_m*offset_g. Individual: m_g ~ Normal(intercept_mean, intercept_sd). parametric replaces prior moments from idata key ft_<idx> - intercept; prior_from_idata uses posterior draws/fallback when idata is None.

## 4. Assumptions, identifiability, and justification

Higher shrinkage_strength shrinks per-group deviations toward shared mean. n_groups==1 partial still has per-group dim (shape (1,)). FlatTrend has no trend slope, so it suits temperature/constant-level transfer.

## 5. Code-to-spec mapping

`FlatTrend.__init__`, `_definition` pool branches, `_complete_definition`, `_partial_definition`, `_individual_definition`, `_get_params_from_idata`, `_predict_map`, `_predict_mcmc`.

## 6. Contracts and invariants

Non-complete pooling always per-group vector even singleton; string-keyed initvals accepted; predictions squeeze-safe; no silent mean-only collapse in partial/individual.

## 7. Challenge hypotheses and probes

P-COMP-FLAT-001: probe checks prior branch shapes, parametric idata branch and singleton prediction; related tests cover full fit. Expected: finite prediction shape (horizon,), correct group indexing.

Probe script: `probes/components/flat-trend/probe_flat_trend.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; empirical prior suitability tested in Model 2/3/4 manual cases.

## 9. Update and reversal instructions

Revert A2/A12 by restoring old deterministic singleton or squeeze code and its tests; keep pool shapes per ledger. Update spec revision and log on switch.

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
### 2026-12-29T17:47:09+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-FLAT_TREND
- **observed:** P-FLAT_TREND: components/flat-trend contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:39+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-FLAT_TREND
- **observed:** P-FLAT_TREND: components/flat-trend contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
