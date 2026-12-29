---
spec_id: models/constant-operator-shared-anchor-investigation
title: Mandatory constant-operator and shared_anchor investigation
status: change-proposed
revision: 1
last_updated: 2026-12-29T18:30:00+00:00
current_code_refs:
  - loop/dev/challenge/looplib/models.py
  - src/vangja/components/uniform_constant.py:UniformConstant
related_specs:
  - components/constants-operator-conventions
  - components/uniform-constant-shared-anchor
  - components/normal-constant
  - components/beta-constant
related_tests:
  - A7
  - A9
  - A10
ledger_ids:
  - M2-UNIFORM
  - M2-NORMAL
  - M2-BETA
  - M3-SMARTHOME
  - M4-SMARTHOME
manual: false
probes:
  - probes/models/constant-operator-shared-anchor-investigation/probe_constant_operator_shared_anchor_investigation.py
---
## 1. Purpose and scope

Ensure mandatory investigation §0.1.7.1 runs in manual dataset/model steps or probes: operator convention, shared_anchor debugging, Normal/Beta anchor analogue.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

For Uniform/Normal/Beta constants run matched ** vs * on same dataset/split/config; record notebook cell/version using each, extra additive level term of **, resulting intercept/scale/sign identifiability, fitted constants/seasonal amplitudes and metric differences. Debug Uniform shared_anchor anchored partial within bounds vs unanchored complete/partial/individual under both operators: mathematical meaning, centered offsets n_groups>1, singleton behavior, clipping, initvals, whether anchor breaks gauge or moves into intercept under **, fit quality/convergence/identifiability. Challenge Normal/Beta equivalently: unbounded Normal anchor meaningful? Beta anchor in [l,u]/Beta-space useful? Do not add new shared_anchor API without spec/tests/ledger; "not needed" is valid documented outcome.

## 3. Mathematical specification

Canonical convention for vangja must be chosen and documented; reference notebook metrics compared using same operator that produced notebook run; ** parity remains required challenge variant where notebook likely used *. Findings/decisions recorded in relevant component/model specs. Mandatory run_all campaign investigations executed on development datasets with both `**` and `*`, anchored/unanchored and Normal/Uniform/Beta variants; results record improvement/regression and are development-only.

## 4. Assumptions, identifiability, and justification

Existing anchor partial implementation is deterministic reference, not learned; check clipping/boundary saturation and identifiability caveats. Any code modification requires dedicated spec update, regression tests, mathematical justification and ledger reversal instructions.

## 5. Code-to-spec mapping

`UniformConstant` anchored branch; model variants in `_run_model2`, `_run_smarthome_transfer`; spec sections; notebook 06/01 cells.

## 6. Contracts and invariants

Both operators and all anchor studies recorded; no hidden default operator assumption; no new API without spec/tests/ledger; artifact paths+seed for metrics; no commits/pushes.

## 7. Challenge hypotheses and probes

P-ANCHOR-001 (structural) plus manual model variants provide empirical evidence; P-CONV-001 verifies operator formulas. Expected: structural checks pass; manual investigation decision recorded.

Probe script: `probes/models/constant-operator-shared-anchor-investigation/probe_constant_operator_shared_anchor_investigation.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

EMPIRICAL DECISION NEEDED. Structural-only until manual dataset/model comparisons produce metrics/identifiability evidence.

## 9. Update and reversal instructions

If anchor/convention changes, update component/model specs, docs/notebooks, tests, ledger reversal and rerun matched variants; if reverting prior package change follow A7/A9/A10/CORE-7 exact snippets.

Every reversal must leave the package importable and the test suite runnable,
must update this spec's normative sections and challenge log in the same human
change, and must link the corresponding `BEHAVIOR_CHANGE_LEDGER.md` entry when
one exists. Never create a git commit or push from the loop.

## 10. Challenge log

### 2026-12-29T18:30:00+00:00 — bootstrap

- **actor/tool:** challenge-loop bootstrap from `02-challenge-loop-guide.md`
- **working-tree hash:** `bootstrap-unrecorded`
- **environment:** `bootstrap-unrecorded`
- **hypothesis/probe:** initial normative specification and probe registration
- **observed:** spec created; no empirical run yet
- **decision:** defer (awaiting `/loop/dev/challenge/run` or manual model steps)
- **files/tests changed:** spec and probe registration only
- **open risks / follow-up:** see Section 8 and the related manual commands
