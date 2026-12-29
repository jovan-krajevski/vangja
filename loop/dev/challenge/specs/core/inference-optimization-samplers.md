---
spec_id: core/inference-optimization-samplers
title: Inference methods, optimization and samplers
status: verified
revision: 3
last_updated: "2026-12-29T18:10:01+00:00"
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
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

mapx: pm.find_MAP(return_inferencedata=True, backend="jax", jitter=False, options={"maxiter":...}, random_seed=seed) producing map_approx and fit_info map_approx key/diagnostics. map: non-JAX pm.find_MAP with analytic initvals; no sigma_log__ transformed leakage. NUTS samplers allowed pymc/nutpie/numpyro; reject blackjax; target_accept forwarded via nuts={...}; never pass explicit step with nuts_sampler. Metropolis/DEMetropolisZ use explicit step only for those methods. VI pm.fit with n; samples draws. MAP multistart start 0 uses name-keyed analytic initvals; starts i perturb analytic point with Normal(0,0.1) seed (base+1000003*i) mod 2^31-1; select lowest finite objective, tie lower index.

## 3. Mathematical specification

Determinism: resolve seed upfront and use across starts/MCMC/VI. Convergence diagnostics: R-hat (multi-chain only), bulk/tail ESS, BFMI, divergences, tree depth caps, fit_info mcmc_diagnostics. Unsupported sampler raises ValueError; NUTS step conflict rejected. Backend/device CPU JAX default.

## 4. Assumptions, identifiability, and justification

MAP hessian/inverse memory behavior must avoid dense n×n Hessian where possible; multistart start selection only on finite objective. VI limitations documented; no covariance claims from ADVI. L-BFGS-B default optimizer with maxiter cap.

## 5. Code-to-spec mapping

`TimeSeriesModel.fit`, `_make_mapx...` currently in fit, `map_start_seed`, `perturb_map_initvals`, diagnostics helpers, tests.

## 6. Contracts and invariants

All methods leave model with map_approx or trace; fit_info records method/seed/sampler/target_accept, warnings metadata; no step+nuts_sampler; deterministic repeated MAP; multistart labels/diagnostics recorded; no hidden monkeypatch.

## 7. Challenge hypotheses and probes

P-REPRO-001 verifies seed/fit_info and step rejection; P-INFER-001 checks method dispatch errors/aliases and MAP simplified fits; manual M1-AIR-INFER gates reference tolerance. Expected dispatch/validation pass.

Probe script: `probes/core/inference-optimization-samplers/probe_inference_optimization_samplers.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only outside manual M1 inference case.

## 9. Update and reversal instructions

Dependency + find_MAP migration is a bundle (CORE-1/DEP-1); revert requires pyproject/uv.lock and time_series code together. A1 prior family change separate. Other reversals per CORE-2..5 snippets and tests.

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
