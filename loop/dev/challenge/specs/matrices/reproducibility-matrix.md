---
spec_id: matrices/reproducibility-matrix
title: Reproducibility matrix
status: verified
revision: 3
last_updated: "2026-12-29T18:09:41+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel.fit"
  - "src/vangja/time_series.py:TimeSeriesModel.sample_prior_predictive"
  - "src/vangja/time_series.py:TimeSeriesModel.predict_uncertainty"
related_specs:
  - core/reproducibility-environment-packaging
  - core/inference-optimization-samplers
  - core/prediction-inverse-scaling-uncertainty
related_tests:
  - tests/test_map_multistart.py
  - tests/test_time_series.py
  - tests/test_components_audit_fixes.py
ledger_ids:
  - CORE-3
  - CORE-4
  - CORE-10
  - CORE-12
  - CORE-16
manual: false
probes:
  - probes/matrices/reproducibility-matrix/probe_reproducibility_matrix.py
---

## 1. Purpose and scope

Challenge fixed integer seed, Generator seed, multistart, NUTS/nutpie/numpyro, VI, prior/posterior predictive and predict_uncertainty, comparing fit_info/artifacts and repeated-run equality.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Seeds normalized to concrete integer: Generator draws an integer once; fit_info records resolved seed. MAP/MCMC/VI/prior-posterior predictive all consume recorded seeds. Repeated runs with same code/seed must match numerically where deterministic; NUTS chains may differ only if backend not seeded consistently (must be caught).

## 3. Mathematical specification

MAP multistart seeds: start 0 uses base seed; start i uses (base + 1000003*i) mod (2^31 - 1). NUTS accepts target_accept forwarded via nuts=..., never combined with explicit step. VI samples use same resolved seed. `predict_uncertainty` has explicit random_seed argument and Re{peated predictions with same seed match.

## 4. Assumptions, identifiability, and justification

Reproducibility means deterministic numeric output and recorded provenance, not bitwise identical MCMC across different backends. Generator input must resolve once before subprocess/library calls.

## 5. Code-to-spec mapping

`fit`, `_resolve_seed`, `map_start_seed`, `sample_prior_predictive`, `sample_posterior_predictive`, `predict_uncertainty`; fit_info seed/backend fields; `tests/test_map_multistart.py`.

## 6. Contracts and invariants

No missing seeds for reported runs; `step` with `nuts_sampler` rejected; same-seed repeated MAP predictions equal within tolerance; fit_info includes random_seed, target_accept, map_approx/diagnostics; no leakage of transformed sigma_log__ keys in MAP summary.

## 7. Challenge hypotheses and probes

P-REPRO-001: probe repeats tiny MAP fit with int and Generator seed, checks equality and fit_info keys; checks step+nuts_sampler rejection and prior-predictive seed reproducibility. Expected: exact stable keys and finite equal outputs.

Probe script: `probes/matrices/reproducibility-matrix/probe_reproducibility_matrix.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; manual model runs verify reference tolerances and NUTS diagnostics.

## 9. Update and reversal instructions

Seed/parameterization changes pair with fit_info schema tests and ledger CORE-3/CORE-4/CORE-10/CORE-12. Revert code and tests together; do not weaken determinism assertions.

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
### 2026-12-29T17:46:09+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-REPRODUCIBILITY_MATRIX
- **observed:** P-REPRODUCIBILITY_MATRIX: matrices/reproducibility-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:41+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-REPRODUCIBILITY_MATRIX
- **observed:** P-REPRODUCIBILITY_MATRIX: matrices/reproducibility-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
