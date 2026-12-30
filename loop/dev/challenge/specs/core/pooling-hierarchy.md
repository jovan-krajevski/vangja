---
spec_id: core/pooling-hierarchy
title: Pooling and hierarchical parameterization contract
status: verified
revision: 5
last_updated: "2026-12-30T14:19:11+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel"
  - "src/vangja/utils.py:get_group_definition"
related_specs:
  - matrices/shape-pooling-matrix
  - core/model-state-naming-init-serialization
related_tests:
  - tests/test_time_series.py
  - tests/test_components_audit_fixes.py
ledger_ids:
  - A20
  - CORE-8
  - UTIL-4
manual: false
probes:
  - probes/core/pooling-hierarchy/probe_pooling_hierarchy.py
---

## 1. Purpose and scope

Define complete/partial/individual pooling, group mapping, shrinkage direction and non-complete shape invariants across all parameters.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

A20: FourierSeasonality partial transfer co-learning (explicit include_source_in_target/source_data path, reserved likelihood group source) with loss_factor_for_tune == 0 uses source posterior sd as beta_sigma scale (or source_sd / min(shrinkage_strength, 1) for user widening <1) instead of source_sd / shrinkage_strength; amplitude-capped co-learning and transfer-only fits keep source_sd / shrinkage_strength.

Group codes from sorted unique series names (factorize) -> groups_ mapping. Complete shares one scalar parameter across groups; individual independent per group; partial: theta_g = theta_shared + scale_theta * offset_g with offset_g ~ Normal(0,1) and scale_theta ~ HalfNormal(source_or_prior_scale / shrinkage_strength).

## 3. Mathematical specification

Higher shrinkage_strength => smaller scale_theta => stronger contraction to shared mean. Non-complete pooling always has per-group dimension even n_groups=1. Delta pooling is independent from slope pooling and reads delta_pool_type/delta_tune_method. Anchoring/clipping rules per component.

## 4. Assumptions, identifiability, and justification

Singleton and single-series complete behavior must not silently change parameterization. Group ordering deterministic to keep names/indices stable. Non-centered hierarchy improves sampling geometry.

## 5. Code-to-spec mapping

`get_group_definition`, `_process_data`, component pool branches, `_assign_model_idx`, prediction group indexing, initvals.

## 6. Contracts and invariants

Invalid pool_type raises; no mutation of caller frame; non-complete arrays shape (n_groups,...); known group_mapping stable; delta slope pools independent.

## 7. Challenge hypotheses and probes

P-POOL-001: probe verifies group ordering/no mutation/singleton shapes across components; related test suite checks parameter shapes and initvals. Expected exact group codes and shapes.

Probe script: `probes/core/pooling-hierarchy/probe_pooling_hierarchy.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only.

## 9. Update and reversal instructions

Reversing pooling parameterization requires component-level old/new snippets and ledger IDs; update shape tests and spec together; never weaken singleton shape expectations.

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
### 2026-12-29T17:46:46+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-POOLING_HIERARCHY
- **observed:** P-POOLING_HIERARCHY: core/pooling-hierarchy contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:17+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-POOLING_HIERARCHY
- **observed:** P-POOLING_HIERARCHY: core/pooling-hierarchy contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
