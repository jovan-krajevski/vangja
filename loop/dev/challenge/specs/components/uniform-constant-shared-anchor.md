---
spec_id: components/uniform-constant-shared-anchor
title: UniformConstant shared_anchor investigation
status: verified
revision: 7
last_updated: "2026-12-30T18:52:03+00:00"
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
  - A16
manual: false
probes:
  - probes/components/uniform-constant-shared-anchor/probe_uniform_constant_shared_anchor.py
---

## 1. Purpose and scope

Debug and challenge shared_anchor for partial UniformConstant under ** and *, including n_groups=1 and >1.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

For partial anchored: c_shared=anchor fixed; c_sigma~HalfNormal(max((u-l)/4 / shrinkage_strength, (u-l)/10)); offsets centered (sum offset=0) for n_groups>1; singleton keeps one free offset; c_g=clip(anchor + offset_g*c_sigma,l,u). Under ** product c_g*(1+f(t)) additively shifts level by c_g; under * c_g*f(t) scales only seasonal term.

## 3. Mathematical specification

Gauge between free multiplier and seasonal amplitude: raw product c*f is invariant under c→a c, f→f/a (up to sign); centered product c*(1+f) adds deterministic c to intercept/trend, so anchor moves gauge partly into intercept. Anchor can break exact scale symmetry but cannot remove all non-identifiability. The anchored group-deviation scale keeps a minimum floor of (u-l)/10: because the shared reference is deterministic, dividing the deviation scale linearly by a very large shrinkage_strength would shrink every group multiplier to the anchor and collapse anchored partial pooling into numerical complete pooling, defeating the signed group deviations the anchor is meant to preserve. The floor preserves ordinary shrinkage behavior when the range heuristic is above the floor and unbounded/default (u-l)/4/shrinkage elsewhere; unanchored partial and transfer branches are unchanged.

## 4. Assumptions, identifiability, and justification

Anchor is a hard prior specification, not learned; only valid for partial pooling and no tune_method; empirical value may differ under ** vs * and with n_groups=1. Under extreme shrinkage_strength the anchored group-deviation scale is floored at one tenth of the bounds range so signed group amplitudes remain identifiable rather than collapsing to the deterministic anchor.

## 5. Code-to-spec mapping

`UniformConstant.__init__` validation, `_partial_definition` anchored branch (including c_sigma floor), centering/singleton logic, initval skip; ledger A7/A9/A16.

## 6. Contracts and invariants

Anchor validation messages; centered offsets sum≈0 for multi-group; singleton offset free; anchored c_sigma scale = max((u-l)/4/shrinkage_strength, (u-l)/10); clip support; finite fits under both operators; report explicit whether anchor improves metrics/identifiability.

## 7. Challenge hypotheses and probes

P-ANCHOR-001: probe checks anchored partial shapes and centering/singleton semantics + operator formulas; manual Model 2/3/4 commands compare anchored vs unanchored metrics. Expected structural pass; empirical decision deferred.

Probe script: `probes/components/uniform-constant-shared-anchor/probe_uniform_constant_shared_anchor.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

EMPIRICAL CANDIDATE (A16) applied in working tree. Structural probe passes; targeted M2-UNIFORM (D-TIMESEERS, fast mapx, seed 42, scaler=maxabs, scale_mode=individual, sigma_pool_type=individual) improved the anchored_partial_star_star variant: summer_2 MAE 76.672→74.204 (-3.22%), MSE 8947.39→8379.81 (-6.34%), RMSE 94.591→91.541 (-3.22%), MAPE -1.95%; winter_1 MAE 93.347→90.724 (-2.81%), MSE 12669.96→12226.41 (-3.50%), RMSE -1.77%, MAPE -2.63%; all other M2-UNIFORM anchored metrics stayed within +5% (worst +2.23% summer_1 MSE), unanchored/individual variants unchanged, 8 metrics improved >1%, 0 regressions. M4-SMARTHOME remains failed in the baseline due to engine artifact serialization (`TypeError: Object of type DataTree is not JSON serializable` from looplib/models.py fit_config idata); this failure is independent of UniformConstant and prevents empirical M4 comparison.

## 9. Update and reversal instructions

If anchor behavior changes, update this spec and ledger A7/A9/A16; reverting A16 means restoring `c_sigma_scale = max((range_size / 4) / self.shrinkage_strength, 1e-6)` for the anchored branch (removing the `range_size / 10` floor), removing the floor regression test, and restoring sections 2/3/4/6/8. Do not add shared_anchor to other constants without separate spec/tests/ledger.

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
### 2026-12-29T19:24:12+00:00 — E-0001-h-001-uniform-shared-anchor

- **actor/tool:** worker candidate for H-001-uniform-shared-anchor
- **working-tree hash:** `pre-experiment backup df3a1273a02296bae5f25412fef93ee0997801311de53e71e290762a42aefdcd` (candidate uncommitted)
- **environment:** current uv environment (PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5)
- **hypothesis/probe:** H-001; P-ANCHOR-001 plus targeted M2-UNIFORM
- **observed:** Anchored partial c_sigma floor at (u-l)/10 improved M2-UNIFORM anchored_partial_star_star summer_2/winter_1 metrics (8 improvements >1%, worst non-improved delta +2.23%, 0 regressions); M4-SMARTHOME baseline remains failed from engine DataTree JSON serialization, so no M4 component signal.
- **decision:** candidate pending targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/components/uniform_constant.py`, `tests/test_components_audit_fixes.py`, this spec, `loop/dev/challenge/specs/components/uniform-constant.md`, `loop/BEHAVIOR_CHANGE_LEDGER.md`
- **open risks / follow-up:** floor constant is empirical minimum-spread guard; M4-SMARTHOME artifact serialization must be fixed in the engine before its metrics can be compared.
### 2026-12-29T20:48:05+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `c5e9e14490b529372e61ccf57cc2248b90125f6279a2c0b2401f8ad9bd6f54a2`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-001-uniform-shared-anchor: Challenge UniformConstant shared_anchor usage and partial-pooling benefit
- **observed:** [{"case_id": "M2-INDIVIDUAL", "metric": "all_year.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mape", "reason": "candidate metric missing"}]
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/uniform-constant-shared-anchor.md`, modified `loop/dev/challenge/specs/components/uniform-constant.md`, modified `src/vangja/components/uniform_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T02:13:12+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `9972e630b3e98205007d6755d2b4eaa5dd7050beaaf0bec3cb7527759015c132`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-001-uniform-shared-anchor: Challenge UniformConstant shared_anchor usage and partial-pooling benefit
- **observed:** {"verdict": "refine", "rationale": "Direction is defensible (an anchored branch must not collapse signed group deviations onto the deterministic anchor under large shrinkage_strength, and A17 replaces A16's arbitrary range/10 floor with a simpler fixed scale) and the change is safely scoped: only anchored partial changes, all 72 metrics of the non-anchored M2-UNIFORM variants are bit-identical, no guardrail case regresses, and 88 structural tests pass. But the evidence is too thin and the contract changes are unresolved: (1) the entire gain is 1 metric of 24 (summer_2 MSE -1.08%) in one case/variant (anchored_partial_star_star)/estimator (fast mapx)/seed (42), while MAE/MAPE moves are <0.5%; (2) the second declared target case M4-SMARTHOME is bit-identical because it uses unanchored partial UniformConstant, so half the hypothesis has no empirical signal; (3) dropping offset mean-centering removes the A16 invariant that the mean group multiplier equals the anchor - the deleted code comment itself warned that without centering all offsets can drift together and approximately undo the anchor - so the anchor is now only a wide prior mean, with no identifiability evidence produced despite the hypothesis asking to preserve identifiability; (4) fixed c_sigma=(u-l)/4 silently ignores shrinkage_strength (M2-UNIFORM passes shrinkage_strength=1000) and for anchor=0.5 in [-1,1] puts ~16% of the N(0.5,0.5) prior above upper=1, i.e. clip saturation/zero-gradient territory the spec itself flags. Not ready to entrench as permanent library behavior; refine the scale/centering semantics and get multi-seed and posterior-level evidence.", "metrics_summary": "Targeted M2-UNIFORM: only variants.anchored_partial_star_star moves; 20/24 anchored metrics improved but only 1 clears the 1% margin (summer_2 MSE 8379.808555->8288.909531, -1.0847%; next: summer_1 MSE -0.7478%, summer_1 MAE -0.4397%, summer_2 MAE -0.2247%, winter_2 MAE -0.1716%), with small regressions winter_1 MAE +0.2409% and su
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/uniform-constant-shared-anchor.md`, modified `loop/dev/challenge/specs/components/uniform-constant.md`, modified `src/vangja/components/uniform_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T18:52:03+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `0fc420f63e244391d7faea17dc401bccd7e25c1c20c1c55b9d2b779abaf09634`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-001-uniform-shared-anchor: Challenge UniformConstant shared_anchor usage and partial-pooling benefit
- **observed:** {"verdict": "refine", "rationale": "The code change is small, well-scoped and well-tested (raw-product init hook reuse, bit-identical anchored/centered/without_constant/Normal/Beta variants, 124 structural tests pass, specs+ledger with reversal), and the mechanical gate passes. But it does not answer the stated hypothesis: H-001 asked whether using/fixing shared_anchor improves partial-pooled results, and the candidate changes NO shared_anchor or anchored-pooling semantics \u2014 anchored_partial_star_star on M2-UNIFORM and every anchored arm are bit-identical; the worker's own sweeps (sweep_m2_anchored.json, sweep_partial_smooth.json, diag_current.json) show anchored scale/centering/transform variants cannot clear ~1%. All observed gain comes from a different mechanism: lowering the MAP initial point for free native Uniform variables in raw `*` compositions from 0.5 to 0.1 (ledger A21). The rationale is sound as a basin/saddle-avoidance convention consistent with A17, but since the posterior/likelihood/prior are unchanged and raw `c*f` is exactly scale/sign gauge-degenerate (c\u2192ac, f\u2192f/a), the ~1-2% M2 deltas and one-group-dominated M4 gain are plausibly optimizer-path/basin selection, not a mathematical defect fix. Evidence is single-seed (42) fast-mapx only; the improvement is concentrated (M2 weighted aggregate all_year MAE \u22120.17%, MSE \u22120.11%, only 4/24 metrics >1%; M4 star dominated by Furnace 2 MAPE \u22127.61% while Fridge MSE +3.62% and Furnace 1 MSE +0.32% regress; M3 star worst +4.44% MAPE, Furnace 1 MSE +3.97%). Recommend refining: keep the change, but restate the ledger/spec attribution as an A21 initialization-convention alignment (not a shared_anchor/identifiability fix), add multi-seed replication (\u22653 seeds) plus a NUTS/ADVI or posterior-uncertainty sanity check to confirm the effect is not a single-seed MAP-basin artifact, dump candidate parameter values for M4 star (they are absent; diag_current.json contains baseline metrics
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/uniform-constant-shared-anchor.md`, modified `loop/dev/challenge/specs/components/uniform-constant.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `src/vangja/components/uniform_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
