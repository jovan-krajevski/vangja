---
spec_id: components/normal-constant
title: NormalConstant component contract
status: verified
revision: 7
last_updated: "2026-12-30T20:58:15+00:00"
current_code_refs:
  - "src/vangja/components/normal_constant.py:NormalConstant"
related_specs:
  - matrices/transfer-matrix
  - components/constants-operator-conventions
related_tests:
  - tests/test_components_audit_fixes.py
  - tests/test_transfer_learning.py
ledger_ids:
  - A9
  - A10
  - A12
  - A17
  - A18
manual: false
probes:
  - probes/components/normal-constant/probe_normal_constant.py
---

## 1. Purpose and scope

Specify NormalConstant prior, hierarchical branches, parametric prior_from_idata transfer, prediction squeeze handling and initval policy.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

c~Normal(mu,sd). Complete scalar; partial c=c_shared+c_sigma*offset with c_shared~Normal(mu,sd), c_sigma~HalfNormal(sd_eff/shrinkage_strength), offset~Normal(0,1), and offsets centered as offset-mean(offset) when n_groups>1 (uncentered for n_groups==1); individual independent Normal(mu,sd). Overrides override_mu_for_tune/override_sd_for_tune replace posterior moments for parametric path. A17 raw-product start: when a native (untransferred) NormalConstant is an operand of raw `*`, `_get_raw_product_initval` starts the free Normal RV at `mu` when `|mu| > 1e-12`, else `0.1*sd`, with `()` scalar shape for complete/partial shared variables and `(n_groups,)` for individual pooling. A18 partial hierarchy start: `_get_initval` returns only `{nc_i - c_sigma: max(sd_eff/shrinkage_strength, 0.1*sd_eff)}` for partial pooling and `{}` for complete/individual; it never overrides the free location variable (`nc_i - c` or `nc_i - c_shared`). Centered `**` and additive compositions keep their default location start; transferred branches emit no A17 override and use source sd as sd_eff for the A18 scale start when available.

## 3. Mathematical specification

Transfer parametric: location/sd from posterior mean/std (or override fields); prior_from_idata deterministic joint MVN for complete/partial or marginal branch; idata=None fallback to native prior. No bounds clipping. Prediction squeeze-safe for n_groups==1. A17 initialization: `SimpleMultiplicativeTimeSeries._get_initval` merges the raw-product hook into the analytic initvals; the location start is unchanged from default for centered `**` because `c*(1+f)` has nonzero `d/dc = 1+f` at `c=0`. A18 partial hierarchy: for n_groups>1, offsets are mean-centered so `c_shared` is the exact population mean and cannot trade off with a common location shift; for n_groups==1 centering is skipped so the sole group retains free partial deviation. For partial pooling, `c_sigma` starts at `max(sd_eff / shrinkage_strength, 0.1*sd_eff)` (effective `sd_eff` is source posterior sd on transferred branches, otherwise `self.sd`). For `shrinkage_strength <= 10` this equals or exceeds the prior scale and matches PyMC's default start; for stronger shrinkage (e.g. `1000` with `sd=1`) it lifts the start from `0.001` to `0.1`, avoiding a near-zero boundary start that otherwise leaves L-BFGS-B at a poor truncated MAP point.

## 4. Assumptions, identifiability, and justification

Unbounded parameter can trade off with free Fourier amplitudes in raw products, causing weak identifiability/scale symmetry. A shared_anchor-like parameter is not implemented; the A17 raw-product start removes the exact zero-gradient `(c=0, f=0)` MAP saddle without adding an anchor API (evaluate anchor semantics in investigation spec before adding API). A18 justification: mean-centering group offsets is the standard hierarchical identifiability convention analogous to UniformConstant offset centering and fixes `c_shared` as the exact group mean without adding an anchor parameter; it changes the prior geometry only by projecting the i.i.d. Normal offsets onto the zero-sum subspace when `n_groups>1` (and leaves singletons free). The scale-start floor is an optimizer stabilization, not a prior change: the `HalfNormal` sigma remains `sd_eff/shrinkage_strength`; only the initial point is kept at least one tenth of the base scale, because extreme shrinkage otherwise initializes `c_sigma` within 0.1% of zero and produced max-iteration truncation and a worse MAP basin on M2-NORMAL. E-0008 BetaConstant diagnostics over moments, support clipping, and Beta-space partial hierarchy found bounded support already limits scale and clipping remains unchanged; no Normal/Beta `shared_anchor` API was added.

## 5. Code-to-spec mapping

`NormalConstant.__init__`, `_definition`, complete/partial/individual (including A18 offset centering in `_partial_definition`), `_get_params_from_idata`, prediction methods, `_get_initval` (A18 partial `c_sigma` scale start), `_get_raw_product_initval`, `TimeSeriesModel._get_raw_product_initval`, `SimpleMultiplicativeTimeSeries._get_initval`; ledger A9/A10/A12/A17/A18.

## 6. Contracts and invariants

Finite mu/sd validation; exact per-group shapes; override fields recorded; squeeze-safe predictions; fallback explicit; initvals arrays for non-complete; A17 raw-product start = `mu` or `0.1*sd`, emitted only inside raw `*` for native free Normal variables; A18 partial offsets are mean-centered iff n_groups>1, and `_get_initval` returns only `{nc_i - c_sigma: max(sd_eff/shrinkage_strength, 0.1*sd_eff)}` for partial pooling (with `sd_eff` source sd on transferred branches and `self.sd` otherwise) and `{}` for complete/individual, never overriding the free location variable; transferred/default centered location branches emit no A17 override.

## 7. Challenge hypotheses and probes

P-COMP-NC-001: probe checks constructor validation, shape/prediction squeeze and parametric override/source branch; manual constants investigation checks `**` vs `*` and anchor need. Expected structural pass.

Probe script: `probes/components/normal-constant/probe_normal_constant.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

A17 candidate applied: D-TIMESEERS M2-NORMAL fast `mapx` seed 42 improved 23 metrics >1% with 0 regressions or missing (all in `raw_product_star`): all_year MAE 90.1146→80.1052 (-11.11%), MSE 12654.47→10176.02 (-19.59%), `summer_1` MSE 56863.68→20636.13 (-63.71%); centered and partial variants unchanged. M4-SMARTHOME `constants_variants.normal` (centered `**`) unchanged (0.0% deltas). Details in `experiments/E-0004-h-002-constant-operator-vs-anchor/worker_artifacts/signed_constant_m2_comparison.json` and `signed_constant_smarthome_comparison.json`, ledger A17. Scale/sign identifiability of RHS constant remains an empirical caveat; no shared_anchor API added.

A18 candidate applied: D-TIMESEERS M2-NORMAL fast `mapx` seed 42, `scaler=maxabs`, `scale_mode=individual`, `sigma_pool_type=individual`: `partial_constant_star_star` improved all 24 metrics >1% with 0 regressions or missing, converging instead of hitting max-iterations: `all_year` MAE 82.5314→79.3423 (-3.86%), MSE 10690.88→9982.55 (-6.63%), RMSE 103.3967→99.9127 (-3.37%), MAPE 0.018443→0.017724 (-3.90%); `summer_2` MSE 10525.04→8444.71 (-19.77%); `winter_2` MAE 152.8686→131.4189 (-14.03%), MSE 37326.15→27895.99 (-25.26%); weakest split `winter_1` MAE -1.80%, MSE -3.93%. M2-BETA and M2-UNIFORM were bit-identical (0 deltas); M3-SMARTHOME and M4-SMARTHOME `constants_variants.normal`/`beta` use individual pooling and were unchanged (0.0% deltas). BetaConstant support-clipping/moment/hierarchy diagnostics in E-0008 showed bounded support already limits multiplier scale and no >1% target improvement, so BetaConstant code is unchanged; no Normal/Beta `shared_anchor` API was added. Details in `experiments/E-0008-h-006-normal-beta-constants/worker_artifacts/normal_partial_candidate_comparison.json` and `diag_smarthome_constants.json`, ledger A18.

## 9. Update and reversal instructions

Revert A9/A10/A12 snippets/tests from ledger; add shared_anchor only via a new approved spec/revision with ledger path. Revert A17 by removing `_native_initval_vars` tracking and `_get_raw_product_initval` from `src/vangja/components/normal_constant.py`, deleting the time_series `_get_raw_product_initval`/`SimpleMultiplicativeTimeSeries._get_initval` hook, deleting `TestSignedConstantInteriorInitval` from `tests/test_components_audit_fixes.py`, and restoring sections 2/3/4/5/6/8 plus ledger A17. Revert A18 by removing `self._partial_hierarchy_sd` initialisation/reset/assignment, deleting the `if self.n_groups > 1: c_offset = c_offset - pm.math.mean(c_offset)` block in `_partial_definition`, restoring `_get_initval` to `return {}`, deleting `TestNormalConstantPartialHierarchy` from `tests/test_components_audit_fixes.py` and restoring the `TestSignedConstantInteriorInitval` partial assertion `nc._get_initval({}, model) == {}`, and restoring sections 2/3/4/5/6/8 plus ledger A18.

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
### 2026-12-29T17:47:24+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-NORMAL_CONSTANT
- **observed:** P-NORMAL_CONSTANT: components/normal-constant contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:54+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-NORMAL_CONSTANT
- **observed:** P-NORMAL_CONSTANT: components/normal-constant contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T22:05:22+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `4dd5f9762b591f8dca659320da18f6732b6fc67062201962efb1c29dcb5b95cd`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-006-normal-beta-constants: Challenge NormalConstant and BetaConstant transfer/anchors and operator behavior
- **observed:** [{"case_id": "M2-INDIVIDUAL", "metric": "all_year.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mape", "reason": "candidate metric missing"}]
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/beta-constant.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/components/normal-constant.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `src/vangja/components/beta_constant.py`, modified `src/vangja/components/normal_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts

### 2026-12-30T02:24:00+00:00 — E-0004-h-002-constant-operator-vs-anchor

- **actor/tool:** worker candidate for H-002-constant-operator-vs-anchor
- **working-tree hash:** `uncommitted candidate (A17)`
- **environment:** PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5
- **hypothesis/probe:** normal-constant operator behavior; native raw-`*` interior start
- **observed:** M2-NORMAL `raw_product_star` fixed (MAE 90.1146→80.1052); 23 metrics improved >1%, 0 regressions; centered `**` and M4-SMARTHOME normal constants unchanged
- **decision:** candidate pending targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/components/normal_constant.py`, `src/vangja/time_series.py`, `tests/test_components_audit_fixes.py`, this spec, `components/constants-operator-conventions.md`, `components/beta-constant.md`, `models/constant-operator-shared-anchor-investigation.md`, `core/composition-operators.md`, `loop/BEHAVIOR_CHANGE_LEDGER.md` (A17)
- **open risks / follow-up:** no Normal shared_anchor API added (documented as not needed for the saddle); centered `**` still relies on default start.

### 2026-12-30T03:43:08+00:00 — E-0008-h-006-normal-beta-constants

- **actor/tool:** worker candidate for H-006-normal-beta-constants
- **working-tree hash:** `uncommitted candidate (A18)`
- **environment:** PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5
- **hypothesis/probe:** NormalConstant partial hierarchy identifiability and extreme-shrinkage scale initialization; BetaConstant moments/support/anchor diagnostics
- **observed:** M2-NORMAL `partial_constant_star_star` 24 metrics improved >1%, 0 regressions (`all_year` MAE 82.5314→79.3423, -3.86%; MSE 10690.88→9982.55, -6.63%; `winter_2` MAE 152.8686→131.4189, -14.03%); M2-BETA/M2-UNIFORM and individual Normal/Beta smart-home paths unchanged
- **decision:** candidate pending targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/components/normal_constant.py`, `tests/test_components_audit_fixes.py`, this spec, `components/beta-constant.md`, `components/constants-operator-conventions.md`, `models/constant-operator-shared-anchor-investigation.md`, `models/model-2-timeseers-like.md`, `loop/BEHAVIOR_CHANGE_LEDGER.md` (A18)
- **open risks / follow-up:** Beta partial scale/centering unchanged because diagnostics showed no target improvement; no shared_anchor API added; full guardrail matrix run by campaign engine.
### 2026-12-30T03:54:26+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `2b4de77bc10f994fc0e82bf9f220f6d71d255252c2e48fa51c075c884dbabacd`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-006-normal-beta-constants: Challenge NormalConstant and BetaConstant transfer/anchors and operator behavior
- **observed:** The improvement is a genuine convergence fix, not a metric artifact. Baseline M2-NORMAL partial_constant_star_star stopped with L-BFGS-B status=1 'TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT' (nfev=10001, nit=9212, fun=-4201.09, jac_l2=1013.6, success=0) in the E-0006 baseline artifact, while the A18 candidate converges normally (status=0, success=1, nit=5741, nfev=6194, fun=-4310.30, jac_l2=114.97; artifact targeted/M2-NORMAL.json). Mechanism is coherent: shrinkage_strength=1000 gives c_sigma ~ HalfNormal(sd/1000) with sd=1, so the default PyMC start sat at the near-degenerate boundary and L-BFGS-B truncated; flooring the initial c_sigma at 0.1*sd and mean-centering group offsets lets the optimizer reach a better MAP. The change is scoped and minimal: only NormalConstant partial pooling is touched; priors and operators are unchanged except the documented zero-sum offset constraint (same convention as UniformConstant). All other variants in M2-NORMAL, M2-BETA, M2-UNIFORM and the other 21 guardrail cases are bit-identical, so there are no collateral changes. Two of three target cases (M2-BETA, M3-SMARHOME) carry no signal by design, and the BetaConstant diagnostics (beta_hierarchy_diagnostics.json, diag_smarthome_constants.json) correctly show Beta partial already converges (M2-BETA positive_interval_probe status=0, fun=-4237.18) and beta_sigma start sweeps / offset centering do not give >1%. Notes that are non-blocking: the gain is not ablated between offset centering and the c_sigma scale floor; centering changes prior geometry for all multi-group partial NormalConstant models regardless of shrinkage and has no guardrail coverage at ordinary shrinkage; the initval is emitted for all inference methods (time_series.py passes it to NUTS/VI, not only MAP); and the 0.1*sd floor is 100 prior-sigma at shrinkage=1000.
- **decision:** accept candidate improvement
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/beta-constant.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/components/normal-constant.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `loop/dev/challenge/specs/models/model-2-timeseers-like.md`, modified `src/vangja/components/normal_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T08:47:49+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `dcf886674b36f634b17add743dddd81cddf8c08f7f1f18cfce17ce3600101206`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-022: Ablate NormalConstant partial offset centering vs extreme-shrinkage c_sigma start floor
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/normal-constant.md`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T20:58:15+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `a3dc2b0fe9f382ef3e528dd2a9c1eb66e9061bc47bd34ff0e6e763d4cd8942c8`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-006-normal-beta-constants: Challenge NormalConstant and BetaConstant transfer/anchors and operator behavior
- **observed:** {"verdict": "refine", "rationale": "A22 is a 3-line, mathematically sound change to BetaConstant._partial_definition: it projects `beta_offset` onto the zero-sum subspace when n_groups>1, making `mu_beta` the exact population mean in Beta space. The prior penalty on the uncentered offsets (0.5*sum(offset^2)) pins the common-mean direction to zero, so there is no flat direction in the MAP objective, and the change mirrors the already-accepted NormalConstant A18 convention (src/vangja/components/beta_constant.py lines ~325-334; tests/test_components_audit_fixes.py::TestBetaConstantPartialHierarchy is correct, including the singleton no-centering case). The improvement is real and not a font/scale/sign artifact: on M2-BETA `positive_interval_probe` (partial BetaConstant ** partial Fourier, shrinkage=1000) five of six product series improve on all four metrics and the net MSE across series drops ~1.7%, concentrated in winter_1 (MSE -7.56%, MAE -5.16%, MAPE -7.33%, RMSE -3.85%), winter_2 MSE -1.88%, summer_2 MSE -1.77%; MAP diagnostics stay normal (status 0, success 1) and the objective improves from fun=-4237.18 to -4258.22, i.e. the centered parameterization finds a genuinely better MAP point rather than a worse basin. However, two things should be fixed before acceptance: (1) the reported claim in ledger A22 and in components/beta-constant.md, components/constants-operator-conventions.md and models/constant-operator-shared-anchor-investigation.md that '23/24 positive-probe metrics improve' is not recomputable from the artifact - the all_year series regresses on all four metrics (MAE 79.6898->79.7905, MAPE 0.0178005->0.0178205, MSE 10150.26->10161.23, RMSE 100.7485->100.8029), so the true count is 20/24 (which does match the worker's own '5 of 6 windows on all four metrics' statement); (2) the evidence base is a single case, single canonical config, MAP-only - the worker's shrinkage sweep recorded only all_year metrics, so the winter_1 gain is not verified at shrinkage
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/beta-constant.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `loop/dev/challenge/specs/models/model-2-timeseers-like.md`, modified `src/vangja/components/beta_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
