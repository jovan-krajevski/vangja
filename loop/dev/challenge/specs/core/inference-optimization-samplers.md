---
spec_id: core/inference-optimization-samplers
title: Inference methods, optimization and samplers
status: verified
revision: 6
last_updated: "2026-12-31T00:40:57+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel.fit"
  - "src/vangja/time_series.py:TimeSeriesModel._map_multistart"
related_specs:
  - matrices/reproducibility-matrix
  - core/diagnostics-comparison-summaries
related_tests:
  - tests/test_time_series.py
  - tests/test_map_multistart.py
  - tests/test_integration.py
ledger_ids:
  - CORE-18
  - CORE-1
  - CORE-2
  - CORE-3
  - CORE-4
  - CORE-5
manual: false
probes:
  - probes/core/inference-optimization-samplers/probe_inference_optimization_samplers.py
---

## 1. Purpose and scope

Specify dispatch/arguments for mapx, map, nuts, metropolis, demetropolisz, advi, fullrank_advi, svgd, asvgd and MAP multistart/diagnostics.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

mapx: pm.find_MAP(return_inferencedata=True, backend="jax", jitter=False, options={"maxiter":...}, random_seed=seed) producing map_approx and fit_info map_approx key/diagnostics. map: non-JAX pm.find_MAP with analytic initvals; no sigma_log__ transformed leakage. NUTS samplers allowed pymc/nutpie/numpyro; reject blackjax; target_accept forwarded via nuts={...}; never pass explicit step with nuts_sampler. Metropolis/DEMetropolisZ use explicit step only for those methods. VI pm.fit with n; samples draws stored in self.trace unchanged. VI point forecasts (predict, predict_uncertainty point columns, residual calibration) use the exact constrained-space variational posterior mean when the approximation is Gaussian (mean-field/full-rank; CORE-18), computed from variational mu and 32-point Gauss-Hermite quadrature for transformed RVs, falling back to trace mean for non-Gaussian approximations. MAP multistart start 0 uses name-keyed analytic initvals; starts i perturb analytic point with Normal(0,0.1) seed (base+1000003*i) mod 2^31-1; select lowest finite objective, tie lower index.

## 3. Mathematical specification

Determinism: resolve seed upfront and use across starts/MCMC/VI. Convergence diagnostics: R-hat (multi-chain only), bulk/tail ESS, BFMI, divergences, tree depth caps, fit_info mcmc_diagnostics. Unsupported sampler raises ValueError; NUTS step conflict rejected. Backend/device CPU JAX default.

## 4. Assumptions, identifiability, and justification

MAP hessian/inverse memory behavior must avoid dense n×n Hessian where possible; multistart start selection only on finite objective. VI limitations documented; no covariance claims from ADVI. L-BFGS-B default optimizer with maxiter cap.

## 5. Code-to-spec mapping

`TimeSeriesModel.fit`, `_make_mapx...` currently in fit, `map_start_seed`, `perturb_map_initvals`, diagnostics helpers, tests.

## 6. Contracts and invariants

All methods leave model with map_approx or trace; fit_info records method/seed/sampler/target_accept, warnings metadata; no step+nuts_sampler; deterministic repeated MAP; multistart labels/diagnostics recorded; no hidden monkeypatch. VI trace draw count stays equal to samples; VI point forecasts are independent of the posterior draw seed (CORE-18).

## 7. Challenge hypotheses and probes

P-REPRO-001 verifies seed/fit_info and step rejection; P-INFER-001 checks method dispatch errors/aliases and MAP simplified fits; manual M1-AIR-INFER gates reference tolerance. Expected dispatch/validation pass.

Probe script: `probes/core/inference-optimization-samplers/probe_inference_optimization_samplers.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only outside manual M1 inference case.

### E-0012 / ADVI gradient-norm cap decision (not adopted)

`E-0012-h-follow-012` diagnosed ADVI `n=50000` underconvergence and gradient-norm spikes, and proposed a global `total_grad_norm_constraint=3000` cap. The decision is **not adopted/deferred**: the constant was selected on a noisy fixed-seed curve to fit the reference band, is not scale-free across datasets/parameter counts, applies globally to all ADVI/fullrank fits without an override, and the guardrail has no other ADVI case to test collateral effects. The baseline M1-AIR-INFER gate is already satisfied by CORE-18's exact variational mean (Rao-Blackwellized VI point forecast); no gradient-cap code is retained. If revisited, it should be a new hypothesis with a scale-free/adaptive rule and multi-seed verification.

## 9. Update and reversal instructions

Dependency + find_MAP migration is a bundle (CORE-1/DEP-1); revert requires pyproject/uv.lock and time_series code together. A1 prior family change separate. Other reversals per CORE-2..5/CORE-18 snippets and tests. CORE-18 reversal: remove the VI point-trace helpers/wiring in `src/vangja/time_series.py` and restore `self.trace` in point forecast paths (details in `loop/BEHAVIOR_CHANGE_LEDGER.md` CORE-18).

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
### 2026-12-29T17:46:30+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-INFERENCE_OPTIMIZATION_SAMPLERS
- **observed:** P-INFERENCE_OPTIMIZATION_SAMPLERS: core/inference-optimization-samplers contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:01+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-INFERENCE_OPTIMIZATION_SAMPLERS
- **observed:** P-INFERENCE_OPTIMIZATION_SAMPLERS: core/inference-optimization-samplers contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none

### 2026-12-30T01:16:49+00:00 — E-0001-h-baseline-m1-air-infer

- **actor/tool:** worker/challenge-loop candidate E-0001-h-baseline-m1-air-infer (CORE-18)
- **working-tree hash:** `uncommitted-working-tree` (no commit/push)
- **environment:** PyMC 6.5.1 / PyTensor 3.4.1 / ArviZ 1.4.0
- **hypothesis/probe:** H-BASELINE-m1-air-infer — VI point forecasts should use exact variational posterior mean, not finite-draw Monte Carlo mean.
- **observed:** M1-AIR-INFER ADVI MSE 567.7868 → 520.5407; arm gate passed; trace/uncertainty algorithms unchanged (trace reproducibility tests pass).
- **decision:** pending engine targeted/guardrail validation (development only)
- **files/tests changed:** `src/vangja/time_series.py`, `tests/test_time_series.py::TestVariationalPointPrediction`, `loop/BEHAVIOR_CHANGE_LEDGER.md` CORE-18.
- **open risks / follow-up:** underlying ADVI n=50000 optimisation remains slowly converging; revert CORE-18 if guardrails regress.
### 2026-12-30T05:58:05+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `f78fffdb76b811ab4b5122662349cc02b684214fc08042509a19c8ea4a72cd7f`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-013: Center predictive intervals and residual calibration on the exact variational mean
- **observed:** worker failed/blocked
- **decision:** reject candidate
- **files/tests changed:** none (rollback/rejection)
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T06:10:29+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `65737269647a92969b96b29abe5988e17500bbe538c60e237e8a52aef25b6d5d`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-014: Extend Gaussian VI exact-mean coverage to fullrank ADVI, vector-shaped RVs and bounded constants
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/inference-optimization-samplers.md`, modified `src/vangja/time_series.py`, modified `tests/test_time_series.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T06:34:43+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `a7b35fae7bbeaa74c19581906dd64ab2b5c0f0c98bb6699df0d3dc3e49023879`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-015: Seed-magnitude, multi-seed and MCMC robustness of the raw `*` saddle escape
- **observed:** {"verdict": "refine", "rationale": "The candidate is safe and well-scoped: it only replaces BetaConstant's arbitrary zero-spanning raw-`*` seed `c_seed=0.1*max(upper,-lower)` (beta=0.55 for [-1,1]) with `c_seed` = half the support bound farther from zero (beta=0.75), which I verified is exactly `UniformConstant._interior_initial_value()` (src/vangja/components/uniform_constant.py:489-511; new code at src/vangja/components/beta_constant.py:495-502), and the added test asserts that equality against the UniformConstant helper. 21 of 22 guardrail cases are bit-identical, 0 regressions, 0 missing, and M2-NORMAL carries no signal at all. The real hypothesis question (is the A17 saddle escape seed/magnitude/multistart robust?) is answered thoroughly and affirmatively: analytic initvals make mapx deterministic, so seeds 0/7/42 give bit-identical objectives and metrics; the magnitude sweep 1e-2..0.75 all reach the escaping basin; and multistart with no override stays at fun ~-3970/-3985, MAE ~90.1 while A17/A20 reaches fun ~-4354..-4370, MAE ~80.0-80.3. However the *credited* improvement does not survive scrutiny as a performance gain: (a) the hole headline metrics move only -0.35% (all_year MAE 80.5297->80.2499, MSE -0.36%, RMSE -0.18%), below the 1% gate margin, so the pass rides entirely on 7 secondary seasonal cells; (b) the chosen magnitude is not even the sweep optimum (0.75 gives all_year MAE 80.148 and MSE ~10163, better than the adopted 0.5 on both; 0.05 gives 80.245, 0.25 gives 80.370 - the response to magnitude is non-monotone); and (c) decisively, the 0.1-vs-0.5 gap disappears under multistart, where 0.1 best-per-run MAE is 80.165-80.279 and 0.5 is 80.182-80.250 (0.1/seed7 selected fun -4370.22, better than any 0.5 run). Since fit(map_starts=1) is the default (src/vangja/time_series.py:896-907), the candidate only makes the single-start lucky landing slightly luckier (~0.03-0.3% MAE), i.e. the gain is a single-start optimizer-landing artifact of a near-degenerate
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/beta-constant.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/components/normal-constant.md`, modified `loop/dev/challenge/specs/core/inference-optimization-samplers.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `loop/dev/challenge/specs/models/model-2-timeseers-like.md`, modified `src/vangja/components/beta_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-31T00:40:57+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `ed554e770ed034909c179ed0241b1dcd9f6008a186cc6a90e0b422dc4a62387f`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-018: Resolve the flat ridge in the individual transfer_only MAP solution
- **observed:** {"verdict": "refine", "rationale": "The root cause and fix are sound and the evidence is strong, but one provenance contract gap introduced by the diff should be closed before acceptance. Verified: source trace y-scale denominator is 1465.105 (^GSPC maxabs, t_scale_params 2009-01-05..2012-12-31) while the M3-STOCKS target (scale_mode=complete across 8 split-adjusted tickers, max BRK-B) has 90.615, ratio 16.168; diag_decomp.json confirms the baseline transfer_only MAP slopes sat exactly on the unscaled source mean (slope_prior term -0.0022, slopes 0.00478-0.00524), i.e. a genuine unit mismatch in the transferred prior, not a metric/scale artifact (metrics are inverse-scaled identically in both arms). The fix (LinearTrend._transfer_y_scale_ratio applied in _get_slope_params_from_idata/_get_delta_params_from_idata, gated on pool_type='individual', legacy fallback when metadata absent) adds no tunable, and fit_info['map_spread'] implements the committed multi-start diagnostic the hypothesis asked for. Issue: for the prior_from_idata+individual path that A23 rescales, the recorded prior summary (TimeSeriesModel.transfer_prior, time_series.py:2593-2665) still takes raw source draws; LinearTrend._prior_source_overrides (linear_trend.py:1113-1140) handles only delta_side='left' slope+delta, so transferred moments/digest for `lt_0 - slope` remain source-scaled (~0.005) while the fitted Normal prior is 16.168x larger (~0.08 in target scaled-y per unit t). The parametric path (_get_marginal_prior_params) does report rescaled moments, so the package now reports two different priors for the same conversion, and spec \u00a73/\u00a76 does not say which coordinate the reported moments live in. Smallest fix: apply the same y-scale ratio inside _prior_source_overrides (or record y_scale_ratio and state moments are source-scaled) and add one test asserting reported mean/sd == fitted Normal moments. Also note the conversion assumes shared t_scale_params (no ds_min/ds_max recorded to ch
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/linear-trend.md`, modified `loop/dev/challenge/specs/core/inference-optimization-samplers.md`, modified `loop/dev/challenge/specs/core/preprocessing-scaling-validation.md`, modified `loop/dev/challenge/specs/core/transfer-learning-provenance.md`, modified `src/vangja/components/linear_trend.py`, modified `src/vangja/time_series.py`, modified `tests/test_map_multistart.py`, modified `tests/test_transfer_learning.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
