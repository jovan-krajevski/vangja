---
spec_id: components/uniform-constant-shared-anchor
title: UniformConstant shared_anchor investigation
status: verified
revision: 3
last_updated: "2026-12-29T18:11:00+00:00"
current_code_refs:
  - "src/vangja/components/uniform_constant.py:UniformConstant"
related_specs:
  - components/uniform-constant
  - components/constants-operator-conventions
  - models/constant-operator-shared-anchor-investigation
related_tests:
  - tests/test_components_audit_fixes.py
ledger_ids:
  - A7
  - A9
manual: false
probes:
  - probes/components/uniform-constant-shared-anchor/probe_uniform_constant_shared_anchor.py
---

## 1. Purpose and scope

Debug and challenge shared_anchor for partial UniformConstant under ** and *, including n_groups=1 and >1.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

For partial anchored: c_shared=anchor fixed; c_sigma~HalfNormal((u-l)/4 / shrinkage_strength); offsets centered (sum offset=0) for n_groups>1; singleton keeps one free offset; c_g=clip(anchor + offset_g*c_sigma,l,u). Under ** product c_g*(1+f(t)) additively shifts level by c_g; under * c_g*f(t) scales only seasonal term.

## 3. Mathematical specification

Gauge between free multiplier and seasonal amplitude: raw product c*f is invariant under c→a c, f→f/a (up to sign); centered product c*(1+f) adds deterministic c to intercept/trend, so anchor moves gauge partly into intercept. Anchor can break exact scale symmetry but cannot remove all non-identifiability.

## 4. Assumptions, identifiability, and justification

Anchor is a hard prior specification, not learned; only valid for partial pooling and no tune_method; empirical value may differ under ** vs * and with n_groups=1.

## 5. Code-to-spec mapping

`UniformConstant.__init__` validation, `_partial_definition` anchored branch, centering/singleton logic, initval skip; ledger A7/A9.

## 6. Contracts and invariants

Anchor validation messages; centered offsets sum≈0 for multi-group; singleton offset free; clip support; finite fits under both operators; report explicit whether anchor improves metrics/identifiability.

## 7. Challenge hypotheses and probes

P-ANCHOR-001: probe checks anchored partial shapes and centering/singleton semantics + operator formulas; manual Model 2/3/4 commands compare anchored vs unanchored metrics. Expected structural pass; empirical decision deferred.

Probe script: `probes/components/uniform-constant-shared-anchor/probe_uniform_constant_shared_anchor.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

EMPIRICAL DECISION NEEDED. Structural only; not yet validated on development data.

## 9. Update and reversal instructions

If anchor behavior changes, update this spec and ledger A7/A9; reverting means restoring prior partial branch and tests. Do not add shared_anchor to other constants without separate spec/tests/ledger.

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
### 2026-12-29T17:47:30+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-UNIFORM_CONSTANT_SHARED_ANCHOR
- **observed:** P-UNIFORM_CONSTANT_SHARED_ANCHOR: components/uniform-constant-shared-anchor contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:11:00+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-UNIFORM_CONSTANT_SHARED_ANCHOR
- **observed:** P-UNIFORM_CONSTANT_SHARED_ANCHOR: components/uniform-constant-shared-anchor contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
