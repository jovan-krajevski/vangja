---
spec_id: core/transfer-regularization-potentials
title: Transfer regularization potentials
status: verified
revision: 6
last_updated: "2026-12-30T14:00:47+00:00"
current_code_refs:
  - "src/vangja/components/linear_trend.py:LinearTrend._definition"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._definition"
related_specs:
  - matrices/math-sign-gradient-matrix
  - components/fourier-shift-for-tune
related_tests:
  - tests/test_regularization.py
ledger_ids:
  - A4
  - A19
  - CORE-9
  - DOC-1
manual: false
probes:
  - probes/core/transfer-regularization-potentials/probe_transfer_regularization_potentials.py
---

## 1. Purpose and scope

Specify signs, gates, normalization and group sums for trend and seasonal transfer potentials; distinguish potential from prior.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Trend: V_trend = -loss * Σ_g (end_slope_g - slope_transferred_mean)^2 in all pooling modes, where left side end_slope = slope + Σδ and right side uses slope. Seasonality: complete and partial pooling use aggregate curve energy V_season = loss * Σ_g λ_g * min(0, ||f_old||^2 - ||f_new,g||^2), f_old from transferred source beta mean. Individual pooling uses a per-coefficient one-sided cap V_season = loss * Σ_g λ_g * Σ_k E_k * min(0, β_old,k^2 - β_new,g,k^2), where E_k = Σ_t φ_k(t)^2 is the grid energy of Fourier basis column k and β_old is the transferred source beta mean. For proportionally scaled coefficients the two forms coincide on an orthogonal full-period grid because Σ_k E_k β_k^2 = ||f||^2. λ_g=1/n_t if period > 2*n_obs,g else 0; n_t grid resolution. V<=0, growth beyond source curve/coefficient energy penalized.

## 3. Mathematical specification

Potential value adds directly to log-posterior (subtractive penalty). Verify numeric sign, gradient, group sum, exact n_obs gate and full-period grid energy. Aggregate curve energy is invariant to arbitrary time/phase shifts; the individual per-coefficient cap is defined on the unshifted coefficient basis and is invariant to overall amplitude scaling, not to arbitrary sin/cos phase rotations. Loss factor multiplies potential; loss=0 disables.

## 4. Assumptions, identifiability, and justification

These are not normalized priors and do not add normalization constants. The aggregate one-sided Fourier cap prevents amplitude growth but not arbitrary shape redistribution at equal/lower energy. Individual pooling (no hierarchical shrinkage across groups) applies the per-coefficient cap so energy cannot be redistributed across Fourier modes at equal/lower total energy while remaining proportional-consistent. Complete and partial pooling retain the aggregate cap because their seasonal curve is shared/hierarchically tied across groups. The individual per-coefficient cap is not phase-invariant: combining it with a learned shift_for_tune rotation can penalise coefficient rotation. Rapidly varying gradient at boundaries; use full-period grid.

## 5. Code-to-spec mapping

`LinearTrend._definition` trend potential, `FourierSeasonality._definition` seasonal potential; docs corrected in architecture/failure-modes; tests compile pytensor expressions.

## 6. Contracts and invariants

Trend zero at equality; Fourier cap one-sided, aggregate in complete/partial and per-coefficient in individual; proportional rescaling gives identical penalties across pooling modes on orthogonal full-period grids; exact gate period > 2*n_obs; group sums; finite-difference gradient matches symbolic; no gate for missing transferred source (skip potential).

## 7. Challenge hypotheses and probes

P-MATH-001 covers potential signs/symmetry/gradients using proportional updates (so aggregate and per-coefficient branches agree); P-REG-001 checks period gate and full-period shifted-curve energy. Expected probes pass; related tests full contract.

Probe script: `probes/core/transfer-regularization-potentials/probe_transfer_regularization_potentials.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; A4 shift empirical field remains open. E-0009-h-007 worker diagnostics on development targets (fast mapx, seed 42, campaign baselines): M3-STOCKS improves 9 metrics >1% with 0 regressions (transfer_only AAPL MAE -14.42%, MSE -24.19%, META MAE -10.30%, MSE -18.54%, XOM MSE -1.51%); affected guardrail M4-STOCKS improves 22 metrics with 0 regressions; M3-RADTKE, M3-SMARTHOME, M4-RADTKE and M4-SMARTHOME are unchanged. A full-pooling per-coefficient variant regressed M3-SMARTHOME Furnace 1 (pfi raw * MAE +18.5%, MSE +38.4%) and was not adopted.

## 9. Update and reversal instructions

Reverse code to old trend/seasonal potential snippets in ledger A4/CORE-9 and the E-0009/A19 individual-pooling per-coefficient cap; DOC-1 is docs-only. For A19 restore the individual-pooling seasonal potential block to the aggregate-energy form, remove the per-coefficient tests and restore the spec wording. Coordinate with tests/test_regularization.py; never flip sign without empirical/contract revision.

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
### 2026-12-29T17:47:00+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-TRANSFER_REGULARIZATION_POTENTIALS
- **observed:** P-TRANSFER_REGULARIZATION_POTENTIALS: core/transfer-regularization-potentials contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:31+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-TRANSFER_REGULARIZATION_POTENTIALS
- **observed:** P-TRANSFER_REGULARIZATION_POTENTIALS: core/transfer-regularization-potentials contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T22:39:10+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `1a84b2caa60bcaea2ac7bbd240c3d1de766ad7a599bceb351a9f1acf46ca6b57`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-007-transfer-regularization: Challenge trend/seasonality transfer regularization gates and scales
- **observed:** [{"case_id": "M2-INDIVIDUAL", "metric": "all_year.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mape", "reason": "candidate metric missing"}]
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T04:04:26+00:00 — E-0009-h-007-transfer-regularization

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-007-transfer-regularization: individual-pooling per-coefficient one-sided seasonal transfer cap; P-TRANSFER_REGULARIZATION_POTENTIALS plus tests/test_regularization.py
- **observed:** M3-STOCKS 9 metric improvements >1% and 0 regressions (transfer_only AAPL MAE 62.9036->53.8333, MSE 8168.49->6192.88; META MAE 42.2951->37.9372, MSE 2774.17->2259.73); M4-STOCKS 22 improvements, 0 regressions; M3-RADTKE/M3-SMARTHOME/M4-RADTKE/M4-SMARTHOME unchanged; complete/partial per-coefficient variant rejected for M3-SMARTHOME regression.
- **decision:** candidate pending campaign targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/components/fourier_seasonality.py`, `tests/test_regularization.py`, this spec, `loop/dev/challenge/specs/matrices/math-sign-gradient-matrix.md`, `loop/BEHAVIOR_CHANGE_LEDGER.md` (A19), worker diagnostics under E-0009 `worker_artifacts/`
- **open risks / follow-up:** individual per-coefficient cap is not phase-invariant under learned shift_for_tune coefficient rotation; affected stock cases have shift disabled; full 22-case guardrail matrix left to campaign engine
### 2026-12-30T04:14:17+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `7c03592a792b53b350bce4c8d7e22595021da13138397e97fa299b1727ac8f58`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-007-transfer-regularization: Challenge trend/seasonality transfer regularization gates and scales
- **observed:** The candidate is a minimal, sign-correct, fully reversible change to one code block: FourierSeasonality._individual_definition now applies the seasonal transfer cap per Fourier coefficient, V = loss*sum_g sum_k (1/n_t) E_k min(0, beta_old,k^2 - beta_g,k^2), instead of the aggregate curve-energy cap. The math is coherent: on an orthogonal full-period grid sum_k E_k beta_k^2 = ||f||^2, so the new form reduces to the old one for proportional scaling and is strictly weaker-valued (more penalizing) otherwise because sum_k min(0,x_k) <= min(0, sum_k x_k); the sign stays one-sided and non-positive, the exact period > 2*n_obs,g gate and 1/n_t normalization are retained, no new priors/hyperparameters are added, and the transferred prior is unchanged. The scope is precisely verifiable from the evidence: only the individual-pooling path with a transfer prior and loss_factor_for_tune>0 changes code (fourier_seasonality.py:660-700), which is exactly the M3-STOCKS/M4-STOCKS transfer_only arm (looplib/models.py:1506-1509, 1492-1503: pool='individual', prior_from_idata, loss=1 on FS365 only). Accordingly 3 of 4 target cases and 20 of 22 guardrail cases are bit-identical, and the target gain is in a converged fit (M3-STOCKS transfer_only: baseline nit 2115/status 0, candidate nit 2165/status 0). Improvement direction is consistent across the affected arm in two independent cases and 8 tickers. The worker also behaved with discipline: extending the per-coefficient cap to complete/partial pooling regressed M3-SMARTHOME Furnace 1 (raw * MAE +18.5%, MSE +38.4%, worker_artifacts/allmode_percoef_targets.json) and was rejected, and a loss-scale sweep found no >1% gain, so gates/scales were left alone. 80 structural tests pass including three new focused contract tests (equal-energy shape redistribution penalized only in individual mode, coefficient-growth-with-lower-total-energy penalized, half-period gate respected), docs/specs/ledger A19 updated with old/new snippets and reversal steps. 
- **decision:** accept candidate improvement
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`, modified `loop/dev/challenge/specs/matrices/math-sign-gradient-matrix.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T09:45:56+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `1a05a2eb10b18c8f5dac930d30f6a00b96e556680154f31d7baab5cf112c8cc4`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-025: Rotation-invariant per-harmonic cap and convergence-safe individual transfer penalty
- **observed:** {"verdict": "reject", "rationale": "The candidate's rotation-invariant per-harmonic pair cap is clean, minimal, fully tested and inert outside individual+transfer+loss>0 (20/22 guardrail cases bit-identical, 81 structural tests pass), and the algebra is right: on an orthogonal full-period grid sum_k E_k*(beta_sin^2+beta_cos^2)=||f||^2 with E_k=n_t/2, so the unsmoothed pair cap reduces to the aggregate energy cap under proportional scaling and adds cross-harmonic redistribution protection. But the shipped smoothed form (tau=p_old) is not a cap and the reported targeted gain does not survive scrutiny. (a) The whole M4-STOCKS half of the gain (23 of 33 improvement metrics, all 8 tickers) is measured at a truncated non-stationary MAP iterate: worker_artifacts/diag_final_m4_transfer_only.json and actual_M4-STOCKS.json show status=1, success=0, nfev=10001, nit=9412, jac_l2=5681.6 (baseline is equally unconverged at nfev 10001). When both are run to convergence with maxiter=30000 (diag_box_m4_all_maxiter30k.json vs diag_tmp_c1_maxiter30k_m4.json, both status 0), the sign reverses: META MSE 302.22->376.28 (+24.5%), JPM 257.70->303.19 (+17.7%), MSFT 124.56->133.56 (+7.2%), XOM 406.82->427.99 (+5.2%), BRK-B 2512.92->2555.77 (+1.7%), only GOOGL improves (-2.7%). The hypothesis's own prediction ('regressions vanish at the converged optimum') is falsified; at convergence the candidate degrades M4. (b) The M3-STOCKS gain is at a converged MAP (status 0, nit 1709) but is hyperparameter-resonant: sweeping the smoothing width c (tau=c*p_old) on M3 transfer_only gives AAPL/META MSE box 6192.88/2259.73, unsmoothed pair 8068.69/2899.09, c=0.05 7451.39/2675.13, c=0.25 9088.42/2877.68, c=0.5 7618.37/2597.27, c=1.0 5407.04/1456.36, c=2.0 8734.15/2760.63: only c=1.0 improves while c=0.25/0.5/2.0 regress by 20-41%, and the MAP objective across variants varies by only ~4.5 log-posterior units (fun -2434.1..-2429.6; c=1.0 has the second-worst fun) while test MSE swings up to 68%. That is basi
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`, modified `loop/dev/challenge/specs/matrices/docs-implementation-matrix.md`, modified `loop/dev/challenge/specs/matrices/math-sign-gradient-matrix.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T10:00:03+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `e26d6aa1900901567d97ae21f5f221036b942a27729753f2433413d3de5cbf8a`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-026: Source-uncertainty-aware seasonal cap and non-integer-period grid contract test
- **observed:** {"improvements": 11, "regressions": 10}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`, modified `loop/dev/challenge/specs/matrices/math-sign-gradient-matrix.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T10:29:42+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `4c922a526fd7a347f08d44f9fd8b9137a7fadf2f80ab741dd31911596aa104e0`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-027: Trend versus seasonal transfer-potential scaling and gate sweep across pooling modes
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`
- **open risks / follow-up:** see campaign report and experiment artifacts
