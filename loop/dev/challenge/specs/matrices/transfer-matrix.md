---
spec_id: matrices/transfer-matrix
title: Transfer matrix
status: verified
revision: 3
last_updated: "2026-12-29T18:09:50+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel.marginal_transfer_prior"
  - "src/vangja/components/linear_trend.py:LinearTrend._definition"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._definition"
  - "src/vangja/components/flat_trend.py:FlatTrend._definition"
related_specs:
  - core/transfer-learning-provenance
  - core/transfer-regularization-potentials
  - components/linear-trend-partial-parametric-delta-prior
related_tests:
  - tests/test_transfer_learning.py
  - tests/test_regularization.py
ledger_ids:
  - A1
  - A2
  - A3
  - A5
  - A9
  - A10
  - CORE-9
manual: false
probes:
  - probes/matrices/transfer-matrix/probe_transfer_matrix.py
---

## 1. Purpose and scope

Challenge every component × {None, parametric, prior_from_idata} × pooling × source-variable-present/absent × idata=None fallback.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Transfer methods: None uses native priors; parametric replaces component prior parameters with posterior mean/sd moments (Normal, Laplace mean/sd√2, truncated Normal, Beta moment matching); prior_from_idata uses posterior draws as joint/marginal prior. Source idata must contain required posterior variables; missing variables are reported, never silently dropped.

## 3. Mathematical specification

For parametric Fourier: beta_new ~ Normal(mu_beta_source, sd_beta_source); for partial pooling, shared hyperprior uses source moments while group offsets remain free. For prior_from_idata, draw vector order is flattened chain × draw with covariance np.cov(rowvar=False, ddof=1); single group uses proper shape. Mean-field ADVI is not evidence of covariance preservation.

## 4. Assumptions, identifiability, and justification

MAP is not a valid posterior source for prior_from_idata; parametric remains moment matching. Missing source variables must fall back explicitly with a report entry rather than raising an unexplained KeyError.

## 5. Code-to-spec mapping

Component `_get_*_params_from_idata`, `marginal_transfer_prior`, `prior_from_idata` branches, fit_info raw/tuned summaries, and variable-name filtering via `_get_prior_var_names`.

## 6. Contracts and invariants

No silent drops; deterministic digest; missing-source fallback recorded; no covariance claim from diagonal ADVI; fits consume tiny deterministic frames; strict seed 42.

## 7. Challenge hypotheses and probes

P-TRANSFER-001: probe checks transfer reports/digests and missing-variable reporting on in-memory frames; related pytest suite exercises component branches. Expected: explicit fallback, finite outputs, no crash.

Probe script: `probes/matrices/transfer-matrix/probe_transfer_matrix.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; open empirical comparison for A1 delta_shared Laplace vs matched-variance Normal and component transfer/anchors is scheduled for the development dataset.

## 9. Update and reversal instructions

Use component-specific reversal snippets in the ledger (A1/A2/A3/A5/A9/A10/CORE-9). Restore both code and tests; update empirical status to reverted; never retain a silently changed prior family.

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
### 2026-12-29T17:46:18+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-TRANSFER_MATRIX
- **observed:** P-TRANSFER_MATRIX: matrices/transfer-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:50+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-TRANSFER_MATRIX
- **observed:** P-TRANSFER_MATRIX: matrices/transfer-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
