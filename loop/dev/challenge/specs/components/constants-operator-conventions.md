---
spec_id: components/constants-operator-conventions
title: Constant × Fourier operator conventions and constant rationale
status: verified
revision: 8
last_updated: "2026-12-30T19:18:37+00:00"
current_code_refs:
  - "src/vangja/time_series.py:SimpleMultiplicativeTimeSeries"
  - "src/vangja/time_series.py:MultiplicativeTimeSeries"
  - "src/vangja/components/uniform_constant.py:UniformConstant"
  - "src/vangja/components/normal_constant.py:NormalConstant"
  - "src/vangja/components/beta_constant.py:BetaConstant"
related_specs:
  - components/uniform-constant-shared-anchor
  - models/model-2-timeseers-like
related_tests:
  - tests/test_components_audit_fixes.py
  - tests/test_time_series.py
ledger_ids:
  - A7
  - A9
  - A10
  - A17
  - A18
  - CORE-7
manual: false
probes:
  - probes/components/constants-operator-conventions/probe_constants_operator_conventions.py
---

## 1. Purpose and scope

Investigate notebook inconsistency between UniformConstant ** FourierSeasonality (centered c*(1+f)) and * (raw c*f) for Uniform/Normal/Beta constants.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Operator ** = centered multiplicative c*(1+f) adds deterministic c to trend/level; * = raw product c*f scales only seasonal term and has zero-product saddle at c=0 or f=0. For each constant family, evaluate matched models on same dataset/split/config. A17 addresses only the raw `*` saddle: native untransferred NormalConstant/BetaConstant free variables receive a deterministic nonzero interior start when they are an operand of SimpleMultiplicativeTimeSeries, while centered `**`/additive compositions keep the prior default location start (at c=0, `**` has nonzero derivative 1+f with respect to c and is not a stationary point). A18 separately initializes the NormalConstant partial-pooling group scale `c_sigma` away from an extreme-shrinkage boundary (`max(sd_eff/shrinkage_strength, 0.1*sd_eff)`), which is a scale-only start independent of operator and never a location override. UniformConstant keeps its pre-existing nonzero interior start for both operators.

## 3. Mathematical specification

Matched variants: for c in {UniformConstant(-1,1), NormalConstant(0,1), BetaConstant(-1,1,1,1)} compare M_no_const, M_star_star, M_star, crossing pooling/anchor where defined. Record notebook cells: notebook 06 uses **; smart-home notebook 01 code uses * despite prose; preserve reference comparison with the operator that produced it.

Selected candidate (A17, E-0004): operator formulas and priors are unchanged (`**`: `f*(1+g)` and `*`: `f*g`; a constant on the left is `c*(1+f)` or `c*f`). For raw `*` only, `SimpleMultiplicativeTimeSeries._get_initval` merges `_get_raw_product_initval` from its operands: native NormalConstant starts at `mu` when `|mu| > 1e-12` else `0.1*sd`; native BetaConstant starts at `beta = clip((c_seed-lower)/(upper-lower), 1e-3, 1-1e-3)` with `c_seed = 0.1*max(upper, -lower)` for `lower < 0 < upper` else `0.5*(lower+upper)`. Transferred branches emit no A17 location override. Centered `**` and additive compositions receive no Normal/Beta location start override; A18 may still emit the partial Normal `c_sigma` scale start for any composition.

## 4. Assumptions, identifiability, and justification

No convention may be assumed silently. ** alters intercept/scale identifiability; * suffers saddle/sign symmetry. Canonical vangja convention selection must be supported by spec and empirical comparison.

A17 justification: at `c = 0, f = 0` the raw product `c * f` satisfies `d/dc = f = 0` and `d/df = c = 0`, so MAP cannot leave the saddle and the seasonal product is stuck at zero; any small nonzero start escapes it. The centered product `c * (1 + f)` instead has `d/dc = 1 + f ≈ 1` at zero, so it is not a stationary point and seeding it is unnecessary; empirically, seeding BetaConstant inside centered `**` moved M4-SMARTHOME `constants_variants.beta` into a worse basin (Fridge MAE +177%), confirming the scoped rule. No Normal/Beta `shared_anchor` API is added: the raw saddle is an initialization defect, not an identifiability defect requiring anchor semantics; Uniform `shared_anchor` semantics stay as specified in `components/uniform-constant-shared-anchor`.

## 5. Code-to-spec mapping

Operator classes in `time_series.py` (including `TimeSeriesModel._get_raw_product_initval`, `CombinedTimeSeries._get_raw_product_initval`, `SimpleMultiplicativeTimeSeries._get_initval`); `NormalConstant`/`BetaConstant` `_get_raw_product_initval`; model builders in `looplib.models`; notebook cells under `docs/source/notebooks`; ledger CORE-7/A7/A9/A10/A17.

## 6. Contracts and invariants

Both operators construct and predict; metrics recorded separately; no mixing of reference numbers; if docs correction needed, update notebook/doc and related tests. A17 initval contract: raw `*` operands get saddle-breaking starts for native untransferred Normal/Beta free variables with shapes matching the RV (`()` scalar for complete/partial shared variable, `(n_groups,)` for individual pooling); transferred `parametric`/`prior_from_idata` branches and centered `**`/additive compositions emit no Normal/Beta location override; A18 partial Normal `c_sigma` scale start is emitted independent of operator and never overrides the location variable; UniformConstant A9/A10 initialization is unchanged.

## 7. Challenge hypotheses and probes

P-CONV-001: probe verifies both operator tree types and formula difference on simple components; manual model commands compare metrics. Expected structural pass; canonical selection deferred.

Probe script: `probes/components/constants-operator-conventions/probe_constants_operator_conventions.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

A17 candidate applied in working tree; operator formulas unchanged. Development comparison (D-TIMESEERS, fast `mapx`, seed 42, `scaler=maxabs`, `scale_mode=individual`, `sigma_pool_type=individual`, against campaign baseline; full comparison in `experiments/E-0004-h-002-constant-operator-vs-anchor/worker_artifacts/signed_constant_m2_comparison.json`):
- M2-NORMAL: 23 metrics improved >1%, 0 regressions or missing; `raw_product_star` all_year MAE 90.1146→80.1052 (-11.11%), MSE 12654.47→10176.02 (-19.59%), `summer_1` MSE 56863.68→20636.13 (-63.71%); centered/partial variants unchanged.
- M2-BETA: 22 metrics improved >1%, 0 regressions or missing; `raw_product_star` all_year MAE 90.1173→80.5297 (-10.64%), MSE 12654.45→10224.56 (-19.20%), `summer_1` MSE 56791.02→21106.80 (-62.83%); centered and `positive_interval_probe` variants unchanged.
- M2-UNIFORM: all 96 metrics unchanged (0 deltas).
- A18 candidate: M2-NORMAL `partial_constant_star_star` (partial NormalConstant `**` partial FS, shrinkage=1000) improved all 24 metrics >1%, 0 regressions (`all_year` MAE 82.5314→79.3423, -3.86%; MSE 10690.88→9982.55, -6.63%); M2-BETA/M2-UNIFORM and M3/M4-SMARTHOME constants paths unchanged. Details in `experiments/E-0008-h-006-normal-beta-constants/worker_artifacts/normal_partial_candidate_comparison.json`, ledger A18.
- M3-SMARTHOME and M4-SMARTHOME baseline metrics are now populated; their models use UniformConstant or centered `**` only, so A17 leaves all their metrics unchanged (M4 `constants_variants.normal`/`beta` verified 0.0% delta in `signed_constant_smarthome_comparison.json`). Raw `*` already outperforms centered `**` in the smart-home Uniform variants at baseline; no Normal/Beta `shared_anchor` API was added. Structural operator probes pass; empirical decision pending campaign targeted/guardrail evaluation.

## 9. Update and reversal instructions

Switch canonical convention by updating model spec + notebook/docs + tests + ledger; reverting is choosing the other operator in model builders (no package-core change unless operator semantics change). For A17 specifically: delete `_get_raw_product_initval` from `time_series.py` (`TimeSeriesModel`/`CombinedTimeSeries`) and `SimpleMultiplicativeTimeSeries._get_initval`, remove `_native_initval_vars` tracking and `_get_raw_product_initval` from `normal_constant.py`/`beta_constant.py` (leaving `_get_initval` returning `{}`), delete `TestSignedConstantInteriorInitval` from `tests/test_components_audit_fixes.py`, and restore sections 2/3/4/5/6/8 plus ledger A17 and the component/model spec entries.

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
### 2026-12-29T17:47:06+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-CONSTANTS_OPERATOR_CONVENTIONS
- **observed:** P-CONSTANTS_OPERATOR_CONVENTIONS: components/constants-operator-conventions contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:36+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-CONSTANTS_OPERATOR_CONVENTIONS
- **observed:** P-CONSTANTS_OPERATOR_CONVENTIONS: components/constants-operator-conventions contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T21:04:05+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `dcbbfb33ac8038a68b5030d85420d45fee0abe027953de3686bc60bdccfa739d`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-002-constant-operator-vs-anchor: Compare Uniform/Normal/BetaConstant ** versus * and anchor semantics
- **observed:** [{"case_id": "M2-INDIVIDUAL", "metric": "all_year.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mape", "reason": "candidate metric missing"}]
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/beta-constant.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/components/normal-constant.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `src/vangja/components/beta_constant.py`, modified `src/vangja/components/normal_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T02:24:00+00:00 — E-0004-h-002-constant-operator-vs-anchor

- **actor/tool:** worker candidate for H-002-constant-operator-vs-anchor
- **working-tree hash:** `uncommitted candidate (A17, raw-product-only saddle break)`
- **environment:** current uv environment (PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5)
- **hypothesis/probe:** H-002; P-CONSTANTS_OPERATOR_CONVENTIONS plus M2-NORMAL/M2-BETA/M2-UNIFORM and M4-SMARTHOME constants diagnostics
- **observed:** centered `**` keeps default Normal/Beta starts; raw `*` adds nonzero interior starts for native Normal/Beta constants. M2-NORMAL 23 and M2-BETA 22 metrics improved >1% (all raw_product_star), 0 regressions; M2-UNIFORM unchanged (96 metrics); M4-SMARTHOME constants variants unchanged (0.0% deltas).
- **decision:** candidate pending targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/time_series.py`, `src/vangja/components/normal_constant.py`, `src/vangja/components/beta_constant.py`, `tests/test_components_audit_fixes.py`, this spec, `components/normal-constant.md`, `components/beta-constant.md`, `models/constant-operator-shared-anchor-investigation.md`, `core/composition-operators.md`, `loop/BEHAVIOR_CHANGE_LEDGER.md` (A17)
- **open risks / follow-up:** M3/M4 smart-home uniform variants unchanged by design; Normal/Beta `shared_anchor` API not added (documented as not needed for the raw saddle).
### 2026-12-30T02:32:28+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `ed6315792a82f2afa557ef2d360c22755c769f050fc4436f6a0c8be7d7d3ab36`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-002-constant-operator-vs-anchor: Compare Uniform/Normal/BetaConstant ** versus * and anchor semantics
- **observed:** The candidate is a minimal, mechanistically correct fix rather than a metric-chasing change: operator formulas and priors are untouched (`f*(1+g)` and `f*g`), and A17 only seeds a deterministic nonzero interior start for native (untransferred) Normal/Beta free variables when they are operands of raw `*` (SimpleMultiplicativeTimeSeries._get_initval merges _get_raw_product_initval). The justification matches the math and the code: at (c=0, f=0) the raw product has zero gradient in both factors, while centered c*(1+f) has dc-derivative 1+f != 0, so the raw variant was sitting in a stationary sink. The scoping to raw-only is backed by a direct counter-test on M4-SMARTHOME (seeding centered Beta regressed Fridge MAE 0.0360->0.0997, +177%), which is the right discipline even though it means the centered path stays default. Empirically the improvement restores the broken raw variant to parity with the already-working centered variant (all_year MAE 80.105 vs 80.123; all_year MSE 10176 vs 10180), is coherent across two constant families and all seasonal splits for both, and produces bit-identical metrics everywhere else in the 22-case guardrail (M2-UNIFORM, M3/M4-SMARTHOME constants and star/star_star variants, M4-STOCKS, M2-INDIVIDUAL/PARTIAL/TREND identical to baseline), with 166 structural tests passing. Residual notes, none blocking: (a) two of the five declared target cases (M3-SMARTHOME, M4-SMARTHOME) are bit-identical, so their half of the target comparison carries no signal; (b) the hypothesis's normative operator/anchor question is not settled by this candidate - centered `**` and raw `*` are now tied and both remain slightly worse than `no constant` on M2 (79.84), and no Normal/Beta shared_anchor evidence was produced; (c) `CombinedTimeSeries._get_raw_product_initval` recurses into every CombinedTimeSeries child regardless of operator class, so a Normal/Beta constant inside a centered `**` or additive subtree nested under a raw `*` would get the raw override, contr
- **decision:** accept candidate improvement
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/beta-constant.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/components/normal-constant.md`, modified `loop/dev/challenge/specs/core/composition-operators.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `loop/dev/challenge/specs/models/model-2-timeseers-like.md`, modified `src/vangja/components/beta_constant.py`, modified `src/vangja/components/normal_constant.py`, modified `src/vangja/time_series.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts

### 2026-12-30T03:43:08+00:00 — E-0008-h-006-normal-beta-constants

- **actor/tool:** worker candidate for H-006-normal-beta-constants
- **working-tree hash:** `uncommitted candidate (A18)`
- **environment:** PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5
- **hypothesis/probe:** constant-operator convention under Normal/Beta partial hierarchy update
- **observed:** centered `**`/raw `*` formulas unchanged; A18 adds only partial Normal group-scale start and offset centering; M2-NORMAL partial variant improves 24 metrics >1%, M2-BETA/Uniform unchanged
- **decision:** candidate pending targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/components/normal_constant.py`, tests, component/model specs, ledger A18
- **open risks / follow-up:** no Normal/Beta shared_anchor API added; full guardrail matrix run by campaign engine.
### 2026-12-30T19:18:37+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `327ed98b4fcb4fbcf68d83e95679642b00c468ffa4ca63b5e4c478ce461895a3`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-002-constant-operator-vs-anchor: Compare Uniform/Normal/BetaConstant ** versus * and anchor semantics
- **observed:** {"verdict": "refine", "rationale": "The code change is small, init-only, spec/ledger-consistent and passes the mechanical gate, but it does not settle H-002 and its positive evidence is too fragile to accept as-is. A21 changes only the MAP initial point of native free UniformConstant operands of raw `*` (0.5 -> 0.1 of the farther bound), plus a separate Additive/Multiplicative raw-hook scoping override. Unchanged: priors, likelihood, operator formulas (`c*f` vs `c*(1+f)`), anchors, transfer branches. The mathematical justification for breaking the `(c=0,f=0)` saddle is sound and matches A17, and the centered-start sensitivity check (0.5 vs 0.1/0.0 on M3 star_star.no_transfer giving c~-1 and worse Wine MAE) is honest. But raw `c*f` remains exactly scale/sign gauge-degenerate (c->ac, f->f/a), so the win is a different MAP basin on a flat ridge, not a defect fix. On M2-UNIFORM the raw arm improves uniformly but trivially (all_year MAE 80.389->80.256, -0.17%; MSE 10205->10194, -0.11%; only 4/24 metrics clear the 1% threshold across splits) and raw `*` still does not beat centered `**` (all_year MSE 10193.5) or `without_constant` (79.84 MAE, 10160.9 MSE). On M3-SMARTHOME the raw star arms are net worse: ~28 of 48 metrics regress (median delta about +1%, worst +4.44% Furnace 2 prior_from_idata MAPE, +3.96% MSE, +2.98% MAE), passing only because the tolerance gate is 5%. On M4-SMARTHOME the raw star fit terminates at jac_l2=10.52 with fun=-919.27 while every other arm terminates at jac_l2 0.02-2.3, and the dumped candidate parameters show `uc_0 - c` = 0.99999999 (two groups pinned at the +1 support bound), 0.997, with c_shared=0.333 and c_sigma=0.9145 (near the full support span) - i.e. boundary/gauge saturation, so the -7.6% Furnace 2 MAPE is which clip boundary the optimizer happened to land on. The 'multi-seed' robustness check (seeds 0/7/42 bit-identical) is vacuous: MAP with deterministic name-keyed initvals and jitter=False is seed-independent by construction, so it 
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/components/uniform-constant-shared-anchor.md`, modified `loop/dev/challenge/specs/components/uniform-constant.md`, modified `loop/dev/challenge/specs/core/composition-operators.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `loop/dev/challenge/specs/models/model-2-timeseers-like.md`, modified `src/vangja/components/uniform_constant.py`, modified `src/vangja/time_series.py`, modified `tests/test_components_audit_fixes.py`, modified `tests/test_uniform_constant_anchor.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
