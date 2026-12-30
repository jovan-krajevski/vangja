---
spec_id: core/transfer-learning-provenance
title: Transfer learning and provenance contract
status: verified
revision: 3
last_updated: "2026-12-29T18:10:28+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel.fit"
  - "src/vangja/time_series.py:TimeSeriesModel.marginal_transfer_prior"
  - "src/vangja/components/linear_trend.py:LinearTrend._get_params_from_idata"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._get_params_from_idata"
related_specs:
  - matrices/transfer-matrix
  - core/transfer-regularization-potentials
related_tests:
  - tests/test_transfer_learning.py
  - tests/test_components_audit_fixes.py
ledger_ids:
  - A1
  - A2
  - A3
  - A5
  - A9
  - A10
  - CORE-9
  - CORE-15
manual: false
probes:
  - probes/core/transfer-learning-provenance/probe_transfer_learning_provenance.py
---

## 1. Purpose and scope

Specify parametric and prior_from_idata transfer pipelines, covariance handling, overrides and no-silent-drop reporting.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Parametric: per-component moment matching (Normal mean/sd, Laplace mean/sd√2, truncated Normal on bounds, Beta method-of-moments). Independent priors, no covariance claim. prior_from_idata: source posterior group required with chain/draw dims; flatten chain×draw, concatenate variables in declared order; covariance np.cov(rowvar=False,ddof=1); joint MVN for complete/partial; individual marginal path for individual pooling; single-group shape preserved. Bounds components clip after MVN draw. Overrides replace moments; missing source variables reported in transfer_prior/marginal_transfer_prior summary.

## 3. Mathematical specification

Transfer reports record declared_variables, dropped/missing variables, per-variable/joint moments, source_draws_sha256, digest_variables, joint_covariance_used, fallback reason. Trend end slope transform: left side transfers slope+sum(delta), right side transfers raw slope. Transfer regularization potential uses -loss quadratic or one-sided cap (separate spec).

## 4. Assumptions, identifiability, and justification

MAP source is not posterior evidence; prior_from_idata requires MCMC/VI draws and mean-field ADVI diagonal cov is not evidence of covariance preservation. Transfer does not mutate source model; include_source_in_target semantics separate Model 4 spec.

## 5. Code-to-spec mapping

`fit(idata=...)`, `prior_from_idata` wrappers, `marginal_transfer_prior`, component `_get_*_params_from_idata`, `_get_prior_var_names`, transfer report metadata; tests in transfer suite.

## 6. Contracts and invariants

No silent drops; deterministic digest; fallback explicit; overrides recorded; bounds enforced; single group shape; covariance estimator finite-checked; independent parametric priors explicitly stated.

## 7. Challenge hypotheses and probes

P-TRANSFER-001: probe checks report/digest determinism, missing variable reporting, bounds clip and parametric moment formulas on synthetic data; related tests exercise branches. Expected explicit summaries and finite fits.

Probe script: `probes/core/transfer-learning-provenance/probe_transfer_learning_provenance.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; empirical prior-family comparisons (A1 etc.) pending dev dataset.

## 9. Update and reversal instructions

Each transfer branch has ledger reversal snippet. Revert code+tests+spec together; do not drop reporting silently; prior_from_idata provenance fields must not be deleted except with CORE-15 reversal.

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
### 2026-12-29T17:46:58+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-TRANSFER_LEARNING_PROVENANCE
- **observed:** P-TRANSFER_LEARNING_PROVENANCE: core/transfer-learning-provenance contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:28+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-TRANSFER_LEARNING_PROVENANCE
- **observed:** P-TRANSFER_LEARNING_PROVENANCE: core/transfer-learning-provenance contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
