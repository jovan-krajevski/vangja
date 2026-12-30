---
spec_id: core/diagnostics-comparison-summaries
title: Post-fit diagnostics, comparison and summaries
status: verified
revision: 3
last_updated: "2026-12-29T18:09:55+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel.waic"
  - "src/vangja/utils.py:compare_models"
  - "src/vangja/utils.py:plot_prior_predictive"
  - "src/vangja/time_series.py:TimeSeriesModel.summary"
related_specs:
  - core/prediction-inverse-scaling-uncertainty
  - matrices/docs-implementation-matrix
related_tests:
  - tests/test_utils.py
  - tests/test_utils_audit_fixes.py
  - tests/test_plot_utils.py
ledger_ids:
  - CORE-11
  - CORE-13
  - UTIL-1
  - UTIL-2
  - UTIL-5
  - UTIL-6
  - UTIL-7
manual: false
probes:
  - probes/core/diagnostics-comparison-summaries/probe_diagnostics_comparison_summaries.py
---

## 1. Purpose and scope

Specify log-likelihood/WAIC/LOO/comparison extraction, predictive checks and summary/plot wrappers including ArviZ 1.x compatibility.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Pointwise log likelihood summed across multiple log_likelihood vars; WAIC uses logsumexp stable identity; compare_models detects ArviZ 1.x capabilities (no az.waic; az.compare has no ic arg unless inspect signature supports). prior_predictive_coverage identifies observation dimension by name and filters series correctly. summary/plot wrappers validate inputs and filter _log__ transformed keys.

## 3. Mathematical specification

WAIC = -2(lppd - p_waic) with stable logsumexp; compare_models handles no IC support gracefully. prior_sensitivity_analysis forwards freq and pool_type; unknown distributions raise instead of silent skip. plot_posterior uses az.plot_dist on ArviZ 1.x (no deprecated plot_posterior).

## 4. Assumptions, identifiability, and justification

ArviZ DataTree representation: az.InferenceData(xr.Dataset(), children={group: xr.DataTree(ds)}). Numerics must be finite/stable under overflow; fitted source requires trace/log_likelihood.

## 5. Code-to-spec mapping

`compute_log_likelihood`, `waic`, `loo`, `compare_models`, `prior_predictive_coverage`, summary/convergence_summary/trace/energy/posterior wrappers, plotting utils.

## 6. Contracts and invariants

No NaN overflow on valid inputs; multiple likelihood variables summed; DataTree compatibility; explicit error for unsupported/missing data; no silent swallow in sensitivity analysis.

## 7. Challenge hypotheses and probes

P-DIAG-001: probe checks WAIC stability on tiny synthetic arrays/idata, summary key formatting and utility validation; related tests cover ArviZ integration. Expected finite stable metrics.

Probe script: `probes/core/diagnostics-comparison-summaries/probe_diagnostics_comparison_summaries.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only.

## 9. Update and reversal instructions

Revert CORE-11/13/UTIL-1/2/5/6/7 snippets/tests from ledger. Keep ArviZ 1.x detection paired with dependency version; do not restore deprecated az.waic / ic args.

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
### 2026-12-29T17:46:24+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-DIAGNOSTICS_COMPARISON_SUMMARIES
- **observed:** P-DIAGNOSTICS_COMPARISON_SUMMARIES: core/diagnostics-comparison-summaries contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:55+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-DIAGNOSTICS_COMPARISON_SUMMARIES
- **observed:** P-DIAGNOSTICS_COMPARISON_SUMMARIES: core/diagnostics-comparison-summaries contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
