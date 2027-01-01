---
spec_id: components/linear-trend-partial-parametric-delta-prior
title: LinearTrend partial pooling parametric delta prior family
status: verified
revision: 6
last_updated: "2026-12-30T19:48:42+00:00"
current_code_refs:
  - "src/vangja/components/linear_trend.py:LinearTrend._definition"
related_specs:
  - components/linear-trend
  - core/pooling-hierarchy
  - matrices/transfer-matrix
related_tests:
  - tests/test_components_audit_fixes.py
  - tests/test_regularization.py
ledger_ids:
  - A1
manual: false
probes:
  - probes/components/linear-trend-partial-parametric-delta-prior/probe_linear_trend_partial_parametric_delta_prior.py
---

## 1. Purpose and scope

Version and challenge the partial delta pooling parametric prior family: current code uses Laplace shared prior with scale=source std/sqrt(2); alternative is Normal with matched variance sigma=source std.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

delta_shared location=mean(delta_source); Laplace standard deviation convention parameter scale=std/sqrt(2); offset z ~ Laplace(0,1); delta_sigma ~ HalfCauchy(scale/shrinkage_strength); delta_g = delta_shared + z_g * delta_sigma. Resulting delta_g is not itself Laplace.

## 3. Mathematical specification

Current: delta_shared ~ Laplace(loc=delta_loc, scale=delta_scale) where delta_scale = std(source)/sqrt(2) from `_get_delta_params_from_idata`. Alternative under challenge: delta_shared ~ Normal(loc=delta_loc, scale=std(source)) (matched variance); old code used Normal with std/sqrt(2), under-scaling variance by half. Shared branch offset family uses Laplace in sibling branches.

## 4. Assumptions, identifiability, and justification

Why Laplace: moment-to-parameter conversion in `_get_delta_params_from_idata` assumes Laplace std=scale*sqrt(2), and sibling branches use Laplace. Why not accepted empirically: no predictive/optimization comparison yet on development data.

## 5. Code-to-spec mapping

`LinearTrend._definition` partial delta parametric branch; `_get_delta_params_from_idata`; ledger A1.

## 6. Contracts and invariants

Structural tests pass; empirical acceptance gate requires old vs matched-variance Normal vs current Laplace evaluation on development dataset with frozen config/seed and fit_info.

## 7. Challenge hypotheses and probes

P-DELTA-001: probe checks prior branch identity/parameters in model graph; P-DELTA-002 (manual development comparison planned) measures forecast metrics/posterior diagnostics for three variants. Expected structural pass; empirical decision deferred.

Probe script: `probes/components/linear-trend-partial-parametric-delta-prior/probe_linear_trend_partial_parametric_delta_prior.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

EMPIRICAL DECISION NEEDED. Structural/contractual only; this is not evidence of superior forecasting. Do not mark verified until development dataset comparison is recorded.

## 9. Update and reversal instructions

Exact old snippet: `pm.Normal("lt_{i} - delta_shared", mu=delta_loc, sigma=delta_scale)` with delta_scale passed from `_get_delta_params_from_idata`; alternative matched-variance Normal uses sigma=std_source (not std/sqrt(2)). Switch through a spec revision, update tests expecting branch distribution, and log ledger A1. Reverting code without spec/test update is forbidden.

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
### 2026-12-29T17:47:21+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-LINEAR_TREND_PARTIAL_PARAMETRIC_DELTA_PRIOR
- **observed:** P-LINEAR_TREND_PARTIAL_PARAMETRIC_DELTA_PRIOR: components/linear-trend-partial-parametric-delta-prior contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:51+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-LINEAR_TREND_PARTIAL_PARAMETRIC_DELTA_PRIOR
- **observed:** P-LINEAR_TREND_PARTIAL_PARAMETRIC_DELTA_PRIOR: components/linear-trend-partial-parametric-delta-prior contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T21:17:43+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `d90b8921c4ed4f3169e1eeb572cf2d5eca3033d5abc76a33f4d14aade480d3a9`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-003-linear-trend-delta-prior: Challenge LinearTrend partial-parametric delta_shared Normal versus matched-variance Laplace
- **observed:** N NEEDED' in '## 1. Purpose and scope\n\nVersion and challenge the partial delta pooling parametric prior family: current code uses...l partial branch matched-Normal interaction with M2-UNIFORM anchored should be investigated separately if attempted.\n'
E    +  where '## 1. Purpose and scope\n\nVersion and challenge the partial delta pooling parametric prior family: current code uses...l partial branch matched-Normal interaction with M2-UNIFORM anchored should be investigated separately if attempted.\n' = Spec(path=PosixPath('/home/jovan/repos/vangja/loop/dev/challenge/specs/components/linear-trend-partial-parametric-delt... probes/components/linear-trend-partial-parametric-delta-prior/probe_linear_trend_partial_parametric_delta_prior.py\n').body
=========================== short test summary info ============================
FAILED tests/test_challenge_loop.py::test_show_spec_contains_log_and_manual_flag
======================== 1 failed, 140 passed in 7.98s =========================

- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/linear-trend-partial-parametric-delta-prior.md`, modified `loop/dev/challenge/specs/components/linear-trend.md`, modified `loop/dev/challenge/specs/matrices/transfer-matrix.md`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T02:41:33+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `adc03e4c7a55761a06042bf3e08922ec52bf0696d6942a1b1b8eac572ce97742`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-003-linear-trend-delta-prior: Challenge LinearTrend partial-parametric delta_shared Normal versus matched-variance Laplace
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/linear-trend-partial-parametric-delta-prior.md`, modified `loop/dev/challenge/specs/components/linear-trend.md`, modified `loop/dev/challenge/specs/matrices/transfer-matrix.md`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T19:48:42+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `d12602a9c5b364cee4a920e22c62c02c26a648b3b727d521763e871ba8c9a07f`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-003-linear-trend-delta-prior: Challenge LinearTrend partial-parametric delta_shared Normal versus matched-variance Laplace
- **observed:** {"verdict": "refine", "rationale": "The code change is minimal, reversible, spec/ledger-consistent and structurally well-tested (180 structural tests pass; transfer branches, likelihood and operator formulas untouched). It also passes the mechanical gate (M2-PARTIAL 24/24 metrics improved; no guardrail regression >5%). But it does not settle H-003 and the evidence is a weak, confounded, single-unit MAP artifact. (1) Hypothesis mismatch: H-003 is about partial-pooling *parametric delta_shared* (transfer branch with Laplace scale=std/sqrt(2)); that branch is untouched, and 2 of 3 target cases (M2-RADTKE-HIER, M3-RADTKE) are FlatTrend-based and cannot instantiate the changed code -> bit-identical metrics. Only M2-PARTIAL moves. (2) One statistical unit: M2-PARTIAL is an in-sample (horizon=0) MAP fit on the single 6-series D-TIMESEERS fixture; the M2-UNIFORM/NORMAL/BETA/TREND 'guardrail improvements' are the same model/data re-run (`without_constant` and `arms.linear` are bit-identical to M2-PARTIAL), so cross-case replication is illusory. (3) Magnitude is tiny: all_year MAE -0.17%, MSE -0.27%, only 4/24 metrics >1% (best summer_2.mse -2.53%). (4) Mechanistic evidence points to MAP optimizer smoothing rather than a better prior: baseline M2-PARTIAL L-BFGS-B stalled at jac_l2=144.35 on the kinked Laplace(delta_shared); candidate reaches jac_l2=33.9, and in local_screen every variant that removes the shared-Laplace kink improves all 24 metrics (nm jac 29.5 best -2.12%; no_ou jac 33.9 best -2.53%; no_on jac 5.4 best -3.38%) while every variant that keeps Laplace shared (ou, on, beta01) improves nothing (worst +0.77% to +1.27%). (5) The candidate is not variance-matched as framed: Normal(sigma=delta_sd) halves the shared variance vs Laplace(scale=delta_sd) (2*delta_sd^2 -> delta_sd^2) and Laplace offset scale 1/sqrt(2) halves the offset variance, so shape and 2x prior tightening are completely confounded. (6) It introduces a new non-converged guardrail MAP: M2-NORMAL `parti
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/linear-trend-partial-parametric-delta-prior.md`, modified `loop/dev/challenge/specs/components/linear-trend.md`, modified `loop/dev/challenge/specs/matrices/transfer-matrix.md`, modified `src/vangja/components/linear_trend.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
