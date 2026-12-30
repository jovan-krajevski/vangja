---
spec_id: core/composition-operators
title: Model composition and operator semantics
status: verified
revision: 5
last_updated: "2026-12-30T07:07:08+00:00"
current_code_refs:
  - "src/vangja/time_series.py:AdditiveTimeSeries"
  - "src/vangja/time_series.py:MultiplicativeTimeSeries"
  - "src/vangja/time_series.py:SimpleMultiplicativeTimeSeries"
  - "src/vangja/time_series.py:CombinedTimeSeries"
related_specs:
  - matrices/composition-matrix
  - core/prediction-inverse-scaling-uncertainty
related_tests:
  - tests/test_time_series.py
  - tests/test_utils.py
ledger_ids:
  - A17
  - CORE-7
  - CORE-8
manual: false
probes:
  - probes/core/composition-operators/probe_composition_operators.py
---

## 1. Purpose and scope

Define tree construction and exact evaluation semantics for +, *, **, component indices, recursive prediction and plotting.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Operator semantics: Additive=f+g; centered Multiplicative (**)=f*(1+g); SimpleMultiplicative (*)=f*g. Tree leaves assigned component indices per type ft,lt,fs,uc,nc,bc avoiding collisions; deterministic string repr. Mixed-pooling allowed if group mappings align or are mapped per leaf.

## 3. Mathematical specification

Recursive prediction calls each child `_predict_map`/`_predict_mcmc` with same future df and group context, combines per draw/group using operator formula, then inverse-scales total output once. Component columns remain scaled. `_get_initval` aggregates leaf model graph initialization; `_plot`/`_predict_columns` use same leaf ordering. A17: `SimpleMultiplicativeTimeSeries._get_initval` additionally merges `_get_raw_product_initval` from its operands so raw `*` compositions receive nonzero saddle-breaking starts for native Normal/Beta constants; centered `MultiplicativeTimeSeries` and `AdditiveTimeSeries` do not call that hook.

## 4. Assumptions, identifiability, and justification

Raw * products can have zero-gradient saddle and scale/sign symmetry; centered ** avoids zero collapse. A17 breaks the raw `*` `(c=0, f=0)` saddle at initialization only, leaving operator formulas and probabilities unchanged. Unit contract: inverse scaling must not double-count y_min; additive composition of scaled components is valid because scaling is affine within group.

## 5. Code-to-spec mapping

`__add__`, `__mul__`, `__pow__`, CombinedTimeSeries subclasses, `_predict`, `_predict_map`, `_predict_mcmc`, `_get_initval`, `_get_raw_product_initval`, `_get_leaf_components`, `_assign_model_idx`, `_get_prior_var_names`, `_prior_source_overrides`, `_plot`.

## 6. Contracts and invariants

Exact fold formulas; component indices unique/deterministic; total yhat inverse-scaled once; mixed pools work with mapping; invalid op tree rejected; chart/plot wrapper consistent; A17 raw-product initvals merge recursively through compositional operands while centered/additive trees keep child `_get_initval` only.

## 7. Challenge hypotheses and probes

P-COMPOSE-001: probe checks semantic identities and column units on tiny models; related tests cover operator behavior. Expected exact formula match.

Probe script: `probes/core/composition-operators/probe_composition_operators.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual plus A17 development evidence: raw `*` Normal/Beta variants on M2-NORMAL/M2-BETA improved 23/22 metrics >1% with 0 regressions; M2-UNIFORM and all centered `**` variants unchanged (see `components/constants-operator-conventions` section 8).

## 9. Update and reversal instructions

Each semantics change records old/new folding and column contract reversal in ledger; revert operator class formula and prediction column scaling together with tests. Revert A17 by deleting `TimeSeriesModel._get_raw_product_initval`, `CombinedTimeSeries._get_raw_product_initval`, `SimpleMultiplicativeTimeSeries._get_initval` and the Normal/Beta hook implementations per ledger A17; formulas and columns are untouched.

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
### 2026-12-29T17:46:21+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-COMPOSITION_OPERATORS
- **observed:** P-COMPOSITION_OPERATORS: core/composition-operators contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:52+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-COMPOSITION_OPERATORS
- **observed:** P-COMPOSITION_OPERATORS: core/composition-operators contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none

### 2026-12-30T02:24:00+00:00 — E-0004-h-002-constant-operator-vs-anchor

- **actor/tool:** worker candidate for H-002-constant-operator-vs-anchor
- **working-tree hash:** `uncommitted candidate (A17, raw-product initval hook)`
- **environment:** PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5
- **hypothesis/probe:** operator-aware initialization for raw `*` vs centered `**`
- **observed:** `SimpleMultiplicativeTimeSeries._get_initval` merges `_get_raw_product_initval`; centered/additive unaffected; M2-NORMAL/M2-BETA raw variants improved, M2-UNIFORM unchanged
- **decision:** candidate pending targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/time_series.py`, `normal_constant.py`, `beta_constant.py`, tests, this spec, component/model specs, ledger A17
- **open risks / follow-up:** operator formulas unchanged; only initialization routing changed.
### 2026-12-30T07:07:08+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `62dbb656e481d92482e047e23baa7c8a9fa63f543ec902fd17679da5e6179d9c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-017: Guard `_get_raw_product_initval` recursion at centered/additive composition boundaries
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/core/composition-operators.md`, modified `src/vangja/time_series.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
