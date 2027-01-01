---
spec_id: core/transfer-regularization-potentials
title: Transfer regularization potentials
status: verified
revision: 10
last_updated: "2026-12-30T23:48:51+00:00"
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
  - A21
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

Trend: V_trend = -loss * Σ_g (end_slope_g - slope_transferred_mean)^2 in all pooling modes, where left side end_slope = slope + Σδ and right side uses slope. Seasonality: complete and partial pooling use aggregate curve energy V_season = loss * Σ_g λ_g * min(0, ||f_old||^2 - ||f_new,g||^2), f_old from transferred source beta mean. Individual pooling uses a per-coefficient one-sided cap standardized by the source posterior variance V_season = loss * Σ_g λ_g * Σ_k E_k * min(0, β_old,k^2 - β_new,g,k^2) / (2 σ_old,k^2), where E_k = Σ_t φ_k(t)^2 is the grid energy of Fourier basis column k, β_old is the transferred source beta mean, and σ_old,k is the source posterior standard deviation of coefficient k (the scale of the transferred Normal prior). When every source coefficient has numerically zero posterior sd (degenerate point source), the unstandardized form V_season = loss * Σ_g λ_g * Σ_k E_k * min(0, β_old,k^2 - β_new,g,k^2) is used instead. For proportionally scaled coefficients the unstandardized forms coincide on an orthogonal full-period grid because Σ_k E_k β_k^2 = ||f||^2; the standardized individual form additionally weights coefficient k by 1/(2 σ_old,k^2), so it is proportional to the aggregate form with factor 1/(2 σ^2) when the source posterior variance is uniform across coefficients, and equals it under the degenerate all-zero-sd fallback. λ_g=1/n_t if period > 2*n_obs,g else 0; n_t grid resolution. V<=0, growth beyond source curve/coefficient energy penalized.

## 3. Mathematical specification

Potential value adds directly to log-posterior (subtractive penalty). Verify numeric sign, gradient, group sum, exact n_obs gate and full-period grid energy. Aggregate curve energy is invariant to arbitrary time/phase shifts; the individual per-coefficient cap is defined on the unshifted coefficient basis and is invariant to overall amplitude scaling, not to arbitrary sin/cos phase rotations. The individual energy excess is divided by 2 σ_old,k^2 (with a 1e-12 variance floor for individual zero-variance coefficients) so the cap is dimensionless and homogeneous degree 2 in the coefficients; a degenerate all-zero source sd falls back to the unstandardized cap. Loss factor multiplies potential; loss=0 disables.

## 4. Assumptions, identifiability, and justification

These are not normalized priors and do not add normalization constants. The aggregate one-sided Fourier cap prevents amplitude growth but not arbitrary shape redistribution at equal/lower energy. Individual pooling (no hierarchical shrinkage across groups) applies the per-coefficient cap so energy cannot be redistributed across Fourier modes at equal/lower total energy; standardizing the energy excess by the source posterior variance 2 σ_old,k^2 expresses the cap in the same dimensionless units as the transferred Normal prior N(β_old,k, σ_old,k^2), keeping it comparable to the prior rather than dominated by it. This matters for short target histories (< half a period, the gate region) where the target data cannot identify the yearly harmonics and an unstandardized cap was negligible relative to the prior, leaving amplitude growth effectively unregularized. The degenerate all-zero-sd fallback keeps the unstandardized cap for point sources. Complete and partial pooling retain the unstandardized aggregate cap because their seasonal curve is shared/hierarchically tied across groups. The individual per-coefficient cap is not phase-invariant: combining it with a learned shift_for_tune rotation can penalise coefficient rotation. Rapidly varying gradient at boundaries; use full-period grid.

## 5. Code-to-spec mapping

`LinearTrend._definition` trend potential, `FourierSeasonality._definition` seasonal potential; docs corrected in architecture/failure-modes; tests compile pytensor expressions.

## 6. Contracts and invariants

Trend zero at equality; Fourier cap one-sided, aggregate in complete/partial and per-coefficient standardized by 2 σ_old,k^2 in individual; proportional rescaling scales all penalties quadratically and the unstandardized forms coincide across pooling modes on orthogonal full-period grids, while the standardized individual form is proportional to the aggregate cap for uniform source posterior variance (factor 1/(2 σ^2)) and equals it under the degenerate all-zero-sd fallback; exact gate period > 2*n_obs; group sums; finite-difference gradient matches symbolic; no gate for missing transferred source (skip potential).

## 7. Challenge hypotheses and probes

P-MATH-001 covers potential signs/symmetry/gradients using proportional updates on complete pooling; P-REG-001 checks period gate and full-period shifted-curve energy. The standardized individual branch is covered by tests/test_regularization.py (exact value, degenerate fallback, half-period gate and finite-difference gradient); no probe edits. Expected probes pass; related tests full contract.

Probe script: `probes/core/transfer-regularization-potentials/probe_transfer_regularization_potentials.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; A4 shift empirical field remains open. E-0009-h-007 worker diagnostics on development targets (fast mapx, seed 42, campaign baselines): M3-STOCKS improves 9 metrics >1% with 0 regressions (transfer_only AAPL MAE -14.42%, MSE -24.19%, META MAE -10.30%, MSE -18.54%, XOM MSE -1.51%); affected guardrail M4-STOCKS improves 22 metrics with 0 regressions; M3-RADTKE, M3-SMARTHOME, M4-RADTKE and M4-SMARTHOME are unchanged. A full-pooling per-coefficient variant regressed M3-SMARTHOME Furnace 1 (pfi raw * MAE +18.5%, MSE +38.4%) and was not adopted.

E-0007-h-007 worker diagnostics in campaign challenge-20261230T180824Z-206775 (fast mapx, seed 42, campaign baselines, E-0007 worker_artifacts): the source-posterior-variance standardized individual cap improves all 32 M3-STOCKS transfer_only metrics >1% with 0 regressions (min improvement 7.33%, max 62.29%; AAPL MSE -61.63%, MAE -33.65%) and all 32 affected guardrail M4-STOCKS transfer_only metrics with 0 regressions (min 3.58%, max 29.44% against the converged maxiter=30000 baseline). Both transfer_only MAP fits converge (status 0, nit 2608 / 3536) at the default maxiter=10000. M3-RADTKE, M3-SMARTHOME, M4-RADTKE, M3-STOCKS main/no_transfer/target_only and M4-STOCKS main are bit-identical. A normalization sweep c in {0.25, 0.5, 1, 2, 4} times 2 sigma^2 improves all 32 M3-STOCKS metrics with 0 regressions at every c and leaves M4-STOCKS within case tolerance, so the prior-consistent c=1 was not tuned.

## 9. Update and reversal instructions

Reverse code to old trend/seasonal potential snippets in ledger A4/CORE-9 and the E-0009/A19 individual-pooling per-coefficient cap; DOC-1 is docs-only. For A19 restore the individual-pooling seasonal potential block to the aggregate-energy form, remove the per-coefficient tests and restore the spec wording. For A21 remove the source-posterior-variance standardization (restore the unstandardized per-coefficient excess `min(0, beta_old,k^2 - beta_new,g,k^2)`), remove the A21 tests and restore the unstandardized spec wording. Coordinate with tests/test_regularization.py; never flip sign without empirical/contract revision.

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
### 2026-12-30T21:21:04+00:00 — E-0007-h-007-transfer-regularization

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-007-transfer-regularization: standardize the individual-pooling per-coefficient seasonal cap by the source posterior variance (divide energy excess by 2*sigma_old,k^2); P-TRANSFER_REGULARIZATION_POTENTIALS plus tests/test_regularization.py
- **observed:** M3-STOCKS transfer_only improves all 32 metrics >1% with 0 regressions (min 7.33%, max 62.29%; AAPL MSE -61.63%, MAE -33.65%); M4-STOCKS transfer_only improves all 32 metrics with 0 regressions vs converged baseline (min 3.58%, max 29.44%); both MAP fits converge status 0 at maxiter 10000; other target and guardrail arms unchanged. Degenerate all-zero source sd falls back to the unstandardized cap.
- **decision:** candidate pending campaign targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/components/fourier_seasonality.py`, `tests/test_regularization.py`, this spec, `loop/dev/challenge/specs/matrices/math-sign-gradient-matrix.md`, `loop/BEHAVIOR_CHANGE_LEDGER.md` (A21), worker diagnostics under E-0007 `worker_artifacts/`
- **open risks / follow-up:** the standardized individual cap breaks the exact cross-mode proportional-rescaling equality when source posterior variances are non-uniform (documented in section 6); affected cases are only individual Fourier transfer with loss>0; full 22-case guardrail matrix left to campaign engine
### 2026-12-30T21:33:31+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `1301ca1f8df4c9dc0e16c1dbd812660c59328155d44bebd53a184b70083e55f8`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-007-transfer-regularization: Challenge trend/seasonality transfer regularization gates and scales
- **observed:** The candidate is a one-block, minimal, reversible change to FourierSeasonality._individual_definition that makes the existing one-sided seasonal transfer cap dimensionless: V = loss*sum_g lambda_g*sum_k E_k*min(0, beta_old,k^2 - beta_new,g,k^2)/(2*sigma_old,k^2), with the unstandardized A19 form kept when every source coefficient has numerically zero sd. The justification is sound and verifiable from the code: the transferred prior on the same branch is Normal(beta_old,k, sigma_old,k^2) (fourier_seasonality.py:641-690), so dividing by 2*sigma_old,k^2 puts the cap in the same precision units as that prior instead of squared-y units. Invariants hold: V<=0, the exact lambda_g = 1/n_t gate on period > 2*n_obs,g is unchanged, homogeneity of degree 2 in the target coefficients is preserved, the group sum is unchanged, and the posterior stays proper because the prior precision always exceeds the added curvature by factor (1 + loss*E_k/n_t). The empirical effect is coherent with the identifiability story: D-STOCKS targets have 60 training rows each with a 365.25-day period (gate active, and 60 obs cannot identify 12 annual harmonics) and a 252-row test horizon, so a too-weak cap let the transferred annual amplitude grow and extrapolate badly over a full year. Diagnostics show the baseline was not simply unconverged (M3-STOCKS baseline transfer_only MAP status 0, nit 2165; M4-STOCKS converged maxiter=30000 baseline also beaten by 3.58-29.4%). The change is inert outside individual+Fourier-transfer+loss>0 (20/22 guardrail cases and M3-STOCKS main/no_transfer/target_only and M4-STOCKS main bit-identical), which matches the code seam. Residual concerns are documented below rather than blocking: the evidence rests on essentially one dataset/model pair (D-STOCKS transfer_only), the chosen constant is defensible only on principle (the sweep is monotone toward stronger normalization), the affected MAP solution shows ridge-level multimodality, and the affected arm still trails the p
- **decision:** accept candidate improvement
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`, modified `loop/dev/challenge/specs/matrices/math-sign-gradient-matrix.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T23:15:43+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `677e04722ace3de50440890d8c65e6f61eff06f1591891f54551dfcd71e11350`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-016: Learned shift rotation versus the individual per-coefficient seasonal cap
- **observed:** {"verdict": "refine", "rationale": "The mathematical defect is real and the proposed fix is the right one in principle: the A21 per-coefficient box cap is not invariant to a within-harmonic rotation (a learned shift_for_tune rotation and any free per-group phase rotation), and the per-harmonic pair-energy cap V = loss * sum_g lam_g * sum_h E_h * min(0, p_old,h - p_new,g,h)/(2 v_old,h) is exactly rotation-invariant, keeps the period > 2*n_obs gate, the sign (V<=0), the 1/n_t normalization, group sums, the degenerate-source fallback, the finite-difference gradient contract, and adds no tunable hyperparameter. The code is clean and correct (column order [sin_h, cos_h] verified at src/vangja/components/fourier_seasonality.py:389-404, so the 0::2/1::2 pairing and pair_energy = 0.5*(E_sin+E_cos) are right), the removed test was genuinely a pure in-harmonic equal-energy rotation (BETA_MEAN [0.3,-0.2,0.1,0.4] -> pair energies 0.13/0.17 vs replacement [0.2,0.3,0.4,0.1] -> 0.13/0.17), so the test rewrite is deliberate contract change rather than weakening, and 20/22 guardrail cases are bit-identical. However, the acceptance evidence is not defensible. (1) On the target M3-STOCKS the headline gain is stopping-point/basin dependent: the engine's candidate MAP has a *lower* log posterior than the engine's baseline MAP (-2402.64 vs -2431.67) while improving AAPL MSE 2376.07 -> 54.68, and a candidate multistart (map_starts=3) reaches fun -2419.55 with AAPL MSE 8363.80 / META 1518.27 / XOM 2897.90 - a better objective value and 2-orders-of-magnitude worse forecasts. The per-target AAPL forecast is not identified by the log posterior, so the -97.7% AAPL MSE figure is a basin artifact, not a measurement. (2) On the guardrail M4-STOCKS both baseline and candidate terminate at nfev=10001 (status 1, jac_l2 6066.7 / 6654.0), and the candidate's split is 14 metrics improved >1% vs 12 regressed >1% (AAPL mse +8.55%, AMZN mse +12.06%, XOM mse +9.72%); the worker's own converged 30k run (sta
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`, modified `loop/dev/challenge/specs/matrices/math-sign-gradient-matrix.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T23:48:51+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `15b460de9d51dc84a3ffe1437cd49b64e401096888357dc3fd1ed3a2a963e34c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-017: Variance-standardized seasonal cap in partial pooling (headline main arm)
- **observed:** {"verdict": "refine", "rationale": "The code change is minimal, correct, reversible, well-specified and well-tested, and the guardrail is clean (20/22 cases bit-identical; no metric regressed anywhere). But the empirical basis for the headline improvement is not robust enough to accept a behavioural change on the main arm: (1) the gain is a knife-edge on an arbitrary dimensionless constant - the shipped normalization 2*(sigma_old^2+beta_old^2) is the ONLY value in the worker's own 20-variant sweep that improves M3-STOCKS main (AAPL MSE 25.50 at f=2 vs 219.94 at f=1, 433.61 at f=4, 414.60 at f=8, 242.51 at f=16, 102.50 for relmax, 284.38 baseline), i.e. a factor-2 change flips -91% to +52% on the same objective family, which is the signature of a non-convex piecewise-MAP basin switch (the potential uses min(0,.) kinks) rather than a smooth regularization effect (contrast A21, whose c in {0.25..4} sweep improved monotonically with 0 regressions at every c); (2) the denominator's sigma_old comes from the transferred source posterior sd of a 2-chain x 500-draw FAST_NUTS source fit whose own diagnostics are poor (E-0025 source_meta.json: max R-hat 1.1047, min ESS_bulk 23.38, 32/46 params R-hat>1.01, n_max_tree_depth_hits 977), so the per-coefficient weights 1/(2(sigma^2+beta^2)) for the low-amplitude high harmonics are dominated by Monte-Carlo noise and were never varied (all robustness runs reuse one pickled source trace); (3) the 'seed 0/1/42 + maxiter 30000 stability' evidence is vacuous - robustness_m3.py loads one fixed src trace and mapx init is deterministic, so all blocks are bit-identical by construction; (4) the fitted partial-pooling arm is numerically degenerate (fs_0 - beta_sigma ~ 5.8e-6 with shrinkage_strength=10000, i.e. complete pooling) on a 60-row/ticker window with 25 changepoints, and the trend potential -loss*(slope-slope_transferred)^2 is still in squared-scaled-y units (~1e-5 magnitude, effectively inert), so trend/seasonal decomposition is uniden
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`, modified `loop/dev/challenge/specs/matrices/math-sign-gradient-matrix.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
