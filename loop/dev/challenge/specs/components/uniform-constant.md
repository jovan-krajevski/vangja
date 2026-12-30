---
spec_id: components/uniform-constant
title: UniformConstant component contract
status: verified
revision: 6
last_updated: "2026-12-30T03:28:42+00:00"
current_code_refs:
  - "src/vangja/components/uniform_constant.py:UniformConstant"
related_specs:
  - core/pooling-hierarchy
  - components/uniform-constant-shared-anchor
  - matrices/transfer-matrix
related_tests:
  - tests/test_time_series.py
  - tests/test_components_audit_fixes.py
  - tests/test_transfer_learning.py
ledger_ids:
  - A7
  - A9
  - A10
  - A12
  - A16
manual: false
probes:
  - probes/components/uniform-constant/probe_uniform_constant.py
---

## 1. Purpose and scope

Specify UniformConstant bounds, pooling formulas, anchoring, initvals and transfer branches.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

c ~ Uniform(lower,upper) on finite increasing bounds. Complete scalar c. Partial unanchored: c_shared~Uniform(l,u), c_sigma~HalfNormal((u-l)/4 / shrinkage_strength), c_offset~Normal(0,1), c=clip(c_shared+c_sigma*c_offset,l,u). Anchored: c_shared=shared_anchor deterministic; c_sigma~HalfNormal(max((u-l)/4 / shrinkage_strength, (u-l)/10)); centered deviations for n_groups>1; singleton uncentered deviation. Individual independent Uniforms.

## 3. Mathematical specification

Bounds finite and lower<upper; shared_anchor finite nonzero within bounds and only with partial, tune_method=None. Transfer: parametric truncated Normal from posterior moments (source scale used in c_sigma); prior_from_idata deterministic joint MVN from source or independent marginal truncated Normal for individual; clip support; fallback when moments missing. Initval rule: interior nonzero, half farther-from-zero bound or midpoint; skip deterministic/transferred branches. Anchored partial pooling floors c_sigma at one tenth of the range so large shrinkage_strength cannot collapse signed group deviations to the deterministic anchor.

## 4. Assumptions, identifiability, and justification

Bounded support gives hard sign/scale constraints; clipping can saturate and produce zero gradient. Anchoring is not equivalent to observed data and may move gauge into intercept under centered product.

## 5. Code-to-spec mapping

`UniformConstant.__init__`, complete/partial/individual/anchored definitions (including anchored c_sigma floor), transfer branches, `_predict_map`, `_predict_mcmc`, initval helper; ledger A7/A9/A10/A12/A16.

## 6. Contracts and invariants

Finite increasing bounds; anchor validation; exact interior initvals; singleton squeeze-safe; anchored c_sigma floor=max((u-l)/4/shrinkage_strength,(u-l)/10); support clipping; transfer report and fallback; no orphan tau variable.

## 7. Challenge hypotheses and probes

P-COMP-UC-001: probe checks validation errors, anchored/unanchored shapes and clipping/initvals; P-ANCHOR-001 checks `**` vs `*` semantics. Expected: validations and deterministic initvals pass.

Probe script: `probes/components/uniform-constant/probe_uniform_constant.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only for A7/A9/A10/A12; empirical shared_anchor and constant-operator investigation is required in manual model cases. A16 anchored c_sigma floor was tested on M2-UNIFORM fast mapx seed 42: 8 anchored metrics improved >1%, worst non-improved delta +2.23%, no regressions; M4-SMARTHOME remains blocked by the engine's DataTree JSON serialization failure.

## 9. Update and reversal instructions

Revert A7/A9/A10/A12/A16 via exact ledger snippets and tests (e.g., restore source-moment scale or old prediction squeeze only if reproducing bug; for A16 remove the anchored `range_size / 10` floor in `_partial_definition`). Keep bounds validation unless spec explicitly reverts.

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
### 2026-12-29T17:47:27+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-UNIFORM_CONSTANT
- **observed:** P-UNIFORM_CONSTANT: components/uniform-constant contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:57+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-UNIFORM_CONSTANT
- **observed:** P-UNIFORM_CONSTANT: components/uniform-constant contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T19:24:12+00:00 — E-0001-h-001-uniform-shared-anchor

- **actor/tool:** worker candidate for H-001-uniform-shared-anchor
- **working-tree hash:** `pre-experiment backup df3a1273a02296bae5f25412fef93ee0997801311de53e71e290762a42aefdcd` (candidate uncommitted)
- **environment:** PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5
- **hypothesis/probe:** A16 anchored c_sigma floor; P-UNIFORM_CONSTANT probe plus targeted M2-UNIFORM
- **observed:** M2-UNIFORM anchored_partial_star_star improved 8 metrics >1% (summer_2/winter_1), worst non-improved delta +2.23%, 0 regressions; unanchored variants unchanged.
- **decision:** candidate pending targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/components/uniform_constant.py`, `tests/test_components_audit_fixes.py`, `loop/dev/challenge/specs/components/uniform-constant-shared-anchor.md`, this spec, `loop/BEHAVIOR_CHANGE_LEDGER.md`
- **open risks / follow-up:** floor is an empirical minimum-spread guard; M4-SMARTHOME comparison blocked by engine serialization bug.
### 2026-12-29T21:49:56+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `057b5ee705e286d27476fa505a9c5850df51ceade4490fc743dcaff1aa794140`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-005-uniform-transfer-anchor: Challenge UniformConstant parametric/prior_from_idata transfer and clipping
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/uniform-constant.md`, modified `src/vangja/components/uniform_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T03:28:42+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `08f142dc8830ac47a5a0b69ad5329ca73ea730ec9572738211351b62db4d17a9`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-005-uniform-transfer-anchor: Challenge UniformConstant parametric/prior_from_idata transfer and clipping
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/uniform-constant.md`, modified `src/vangja/components/uniform_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
