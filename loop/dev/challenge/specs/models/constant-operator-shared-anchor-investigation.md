---
spec_id: models/constant-operator-shared-anchor-investigation
title: Mandatory constant-operator and shared_anchor investigation
status: verified
revision: 5
last_updated: "2026-12-30T14:00:47+00:00"
current_code_refs:
  - loop/dev/challenge/looplib/models.py
  - "src/vangja/components/uniform_constant.py:UniformConstant"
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
  - A17
  - A18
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
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

For Uniform/Normal/Beta constants run matched ** vs * on same dataset/split/config; record notebook cell/version using each, extra additive level term of **, resulting intercept/scale/sign identifiability, fitted constants/seasonal amplitudes and metric differences. Debug Uniform shared_anchor anchored partial within bounds vs unanchored complete/partial/individual under both operators: mathematical meaning, centered offsets n_groups>1, singleton behavior, clipping, initvals, whether anchor breaks gauge or moves into intercept under **, fit quality/convergence/identifiability. Challenge Normal/Beta equivalently: unbounded Normal anchor meaningful? Beta anchor in [l,u]/Beta-space useful? Do not add new shared_anchor API without spec/tests/ledger; "not needed" is valid documented outcome.

## 3. Mathematical specification

Canonical convention for vangja must be chosen and documented; reference notebook metrics compared using same operator that produced notebook run; ** parity remains required challenge variant where notebook likely used *. Findings/decisions recorded in relevant component/model specs. Mandatory run_all campaign investigations executed on development datasets with both `**` and `*`, anchored/unanchored and Normal/Uniform/Beta variants; results record improvement/regression and are development-only. A17 selects the operator formulas unchanged (`**` centered `c*(1+f)`, `*` raw `c*f`) and fixes only the raw `*` zero-product saddle for native Normal/Beta constants through raw-product-only interior initialization; centered `**` and transfer location branches stay default. A18 adds a NormalConstant partial-pooling hierarchy fix (mean-centered group offsets for n_groups>1 and extreme-shrinkage `c_sigma` scale start) independent of the operator convention; BetaConstant remains unchanged after diagnostics.

## 4. Assumptions, identifiability, and justification

Existing anchor partial implementation is deterministic reference, not learned; check clipping/boundary saturation and identifiability caveats. Any code modification requires dedicated spec update, regression tests, mathematical justification and ledger reversal instructions. Normal/Beta `shared_anchor` APIs are not added (ledger A17/A18): the raw `*` defect is an initialization saddle at `(c=0, f=0)`, and the Normal partial defect is offset location gauge plus extreme-shrinkage scale-start truncation; neither is a missing deterministic anchor. BetaConstant's bounded support already constrains multiplier scale, and E-0008 found no >1% target gain from Beta centering/scale-init/clipping changes, so no Beta anchor is justified; Uniform anchor semantics remain as in `components/uniform-constant-shared-anchor`.

## 5. Code-to-spec mapping

`UniformConstant` anchored branch; `NormalConstant`/`BetaConstant` `_get_raw_product_initval`; `TimeSeriesModel`/`CombinedTimeSeries`/`SimpleMultiplicativeTimeSeries` initval routing; model variants in `_run_model2`, `_run_smarthome_transfer`; spec sections; notebook 06/01 cells.

## 6. Contracts and invariants

Both operators and all anchor studies recorded; no hidden default operator assumption; no new API without spec/tests/ledger; artifact paths+seed for metrics; no commits/pushes. A17 invariant: raw `*` Normal/Beta native starts are nonzero interior values, while centered `**` and transferred branches keep their default/source starts; operator formulas and all `UniformConstant` semantics are unchanged.

## 7. Challenge hypotheses and probes

P-ANCHOR-001 (structural) plus manual model variants provide empirical evidence; P-CONV-001 verifies operator formulas. Expected: structural checks pass; manual investigation decision recorded.

Probe script: `probes/models/constant-operator-shared-anchor-investigation/probe_constant_operator_shared_anchor_investigation.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

A17 candidate applied. Development evidence (D-TIMESEERS, fast `mapx`, seed 42, `scaler=maxabs`, `scale_mode=individual`, `sigma_pool_type=individual`; campaign baseline comparison):
- M2-NORMAL: 23 metrics improved >1% (all `raw_product_star`), 0 regressions; all_year MAE 90.1146→80.1052.
- M2-BETA: 22 metrics improved >1% (all `raw_product_star`), 0 regressions; all_year MAE 90.1173→80.5297.
- M2-UNIFORM: all 96 metrics unchanged.
- M4-SMARTHOME: baseline metrics populated; `constants_variants.normal`/`beta` (centered `**`) unchanged (0.0% deltas); smart-home Uniform `**`/`*` variants unchanged because A17 does not alter UniformConstant or centered Normal/Beta starts. Raw `*` already beats centered `**` in the smart-home Uniform variants at baseline.
Full artifacts: `experiments/E-0004-h-002-constant-operator-vs-anchor/worker_artifacts/signed_constant_m2_comparison.json` and `signed_constant_smarthome_comparison.json`. Structural probes pass; empirical decision pending campaign evaluation.

E-0008 (H-006) empirical status: NormalConstant partial `c_offset` centering + `c_sigma` scale start floor (A18) improved M2-NORMAL `partial_constant_star_star` all 24 metrics >1% with 0 regressions (`all_year` MAE 82.5314→79.3423, -3.86%; MSE 10690.88→9982.55, -6.63%; `winter_2` MSE -25.26%); M2-BETA/M2-UNIFORM and M3/M4-SMARTHOME individual Normal/Beta constants were unchanged. BetaConstant diagnostics (M2-BETA `positive_interval_probe` scale-start sweep; M3-SMARTHOME `constants_variants.beta`) showed bounded support controls scale and no >1% improvement, so no Beta change and no Normal/Beta `shared_anchor` API. Artifacts: `experiments/E-0008-h-006-normal-beta-constants/worker_artifacts/normal_partial_candidate_comparison.json`, `beta_hierarchy_diagnostics.json`, and `diag_smarthome_constants.json`.

## 9. Update and reversal instructions

If anchor/convention changes, update component/model specs, docs/notebooks, tests, ledger reversal and rerun matched variants; if reverting prior package change follow A7/A9/A10/CORE-7 exact snippets. Revert A17 per ledger A17 / `components/constants-operator-conventions` section 9 (delete `_get_raw_product_initval` hook from `time_series.py` and Normal/Beta constants, delete `TestSignedConstantInteriorInitval`, restore sections 2/4/8 here). Revert A18 per ledger A18 / `components/normal-constant` section 9 (remove Normal partial centering, scale-init floor and `TestNormalConstantPartialHierarchy`, restore sections 2/4/8 here and component spec).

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

### 2026-12-30T02:24:00+00:00 — E-0004-h-002-constant-operator-vs-anchor

- **actor/tool:** worker candidate for H-002-constant-operator-vs-anchor
- **working-tree hash:** `uncommitted candidate (A17, raw-product-only Normal/Beta interior starts)`
- **environment:** PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5
- **hypothesis/probe:** `**` vs `*` with anchors/transfer and Normal/Beta start semantics
- **observed:** raw `*` saddle fixed for native Normal/Beta: M2-NORMAL 23 and M2-BETA 22 metrics improved >1%, 0 regressions; M2-UNIFORM unchanged; M4-SMARTHOME constants variants unchanged; no Normal/Beta shared_anchor API added
- **decision:** candidate pending targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/time_series.py`, `normal_constant.py`, `beta_constant.py`, tests, component/model/core specs, ledger A17
- **open risks / follow-up:** centered `**` default starts retained by design (seeding centered Beta regressed M4-SMARTHOME); transfer branches untouched.

### 2026-12-30T03:43:08+00:00 — E-0008-h-006-normal-beta-constants

- **actor/tool:** worker candidate for H-006-normal-beta-constants
- **working-tree hash:** `uncommitted candidate (A18)`
- **environment:** PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5
- **hypothesis/probe:** Normal/Beta anchor analogue, moments, support clipping and partial hierarchy
- **observed:** Normal partial hierarchy centering + scale-start floor improves M2-NORMAL partial variant 24 metrics >1%, 0 regressions; Beta bounded support needs no anchor/change; no shared_anchor API added
- **decision:** candidate pending targeted/guardrail evaluation
- **files/tests changed:** NormalConstant component, tests, component/model specs, ledger A18
- **open risks / follow-up:** full guardrail matrix run by campaign engine.
### 2026-12-30T07:01:40+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `3a7f7620ebe0b236bf558bb61b0a2c62d8ba901a5189d931630120bc2a074b1c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-016: Normal/Beta anchor semantics versus operator convention on identifiability and transfer
- **observed:** {}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/beta-constant.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `loop/dev/challenge/specs/models/model-2-timeseers-like.md`, modified `src/vangja/components/beta_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
