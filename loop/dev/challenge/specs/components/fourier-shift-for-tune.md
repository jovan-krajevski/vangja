---
spec_id: components/fourier-shift-for-tune
title: FourierSeasonality shift_for_tune
status: verified
revision: 10
last_updated: "2026-12-30T14:00:47+00:00"
current_code_refs:
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._definition"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._shift_enabled"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._shift_prior_scale"
related_specs:
  - components/fourier-seasonality
  - core/transfer-regularization-potentials
related_tests:
  - tests/test_components_audit_fixes.py
  - tests/test_regularization.py
ledger_ids:
  - A4
manual: false
probes:
  - probes/components/fourier-shift-for-tune/probe_fourier_shift_for_tune.py
---

## 1. Purpose and scope

Version the shift_for_tune branch and candidate auto policy (E-0006): shift RV
prior Normal(0, period / (2 * n_obs_g)), scalar complete vs per-group vector,
auto enablement for mixed-coverage partial/individual components, prediction
and phase-invariant energy.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Shift Δ_g ~ Normal(0, period / (2 * n_obs_g)) days, where n_obs_g is the row
count of group g; basis uses t_days+Δ_g. Complete pooling uses scalar shift;
partial/individual use length-n_groups vector shift_g; prediction selects scalar
or group-specific shift. Default `shift_for_tune=None` auto-enables the shift
only for partial/individual components with n_groups > 1 where every group
spans at least period/4 days, at least one group spans at least period/2 days
(phase anchor), and at least one group spans less than period/2 days
(under-covered phase). Explicit True enables the shift for any pooling;
explicit False disables it. Energy grid spans one full period; shifting a
full-period Fourier grid preserves total energy.

## 3. Mathematical specification

t_shifted = t_days + shift; θ=2πh t_shifted/period; potential uses full-period
grid with old/new Fourier energies. Auto gate uses observation spans in days:
enable iff pool_type != complete, n_groups > 1, min_g span_g >= period/4,
max_g span_g >= period/2, and min_g span_g < period/2. Prior scale is
period / (2 * n_obs_g) per group (scalar complete, vector non-complete), so the
shift is bounded by observation temporal resolution instead of period/4.
Phase invariance: Σ_t ||f(t+Δ)||² independent of Δ for full period grid; the
seasonal potential depends only on beta energies and is unchanged by Δ; do not
change λ normalization accidentally.

## 4. Assumptions, identifiability, and justification

A time shift rotates each Fourier harmonic and is redundant with rotating beta,
so a wide Normal(0, period/4) prior creates an unidentifiable phase ridge and
can erase the transferred prior phase on short target histories. Auto mode
therefore keeps complete pooling and homogeneously covered components
unshifted, enables relative phase alignment only when a phase-anchoring group
(>= period/2 cover) coexists with an under-covered group (< period/2 cover),
and requires every group to cover at least period/4 so the shift has enough
phase information to be supported. The per-group scale period/(2*n_obs_g)
limits the phase correction to each group's temporal resolution. Complete
pooling uses scalar to match single shape; non-complete retains per-group dim.

## 5. Code-to-spec mapping

`FourierSeasonality._definition` shift branch; `FourierSeasonality._shift_enabled`,
`_shift_prior_scale`, `_group_observation_counts`, `_group_observation_spans`;
`_fourier_series(shift=...)`; shift prediction helper; ledger A4.

## 6. Contracts and invariants

Shape rules for scalar/vector shift; finite MAP/MCMC predictions; per-group
prior scale period/(2*n_obs_g) and auto mixed-coverage gate; explicit
shift_for_tune True/False overrides; energy invariance test within tolerance;
seasonal potential unchanged by shift; gate still uses transferred old
coefficients means.

## 7. Challenge hypotheses and probes

P-SHIFT-001: probe checks shift branch RV prior/scale/shape and full-period
energy invariance via basis computation; P-SHIFT-002 (manual) compares
shift=False/True forecast metrics. Regression tests cover the auto gate,
scaled prior and phase-invariant regularisation. Expected structural pass.

Probe script: `probes/components/fourier-shift-for-tune/probe_fourier_shift_for_tune.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Candidate E-0006 implemented and development-checked: on M4-RADTKE it improves
MAE -1.60%, MAPE -1.62%, MSE -2.76%, RMSE -1.39% (candidate status passed)
relative to campaign baseline `challenge-20261230T004647Z-97667`; M3-RADTKE and
M3-SMARTHOME are byte-identical (auto gate disabled), and diagnostic guardrail
runs (M2-RADTKE-HIER, M2-PARTIAL, M3-SYNTHETIC, M4-SYNTHETIC, M4-SMARTHOME)
show zero metric deltas. On M4-RADTKE the learned MAP shift is -1.676 days for
`bike_sales` (prior scale 1.723, span 105 days) and +0.011 days for
`temperature` (prior scale 0.222, span 821 days); quarter/month/week components
stay unshifted. Artifacts:
`loop/dev/challenge/campaigns/challenge-20261230T004647Z-97667/experiments/E-0006-h-004-fourier-shift-for-tune/worker_artifacts/diag_target.json`,
`diag_guardrails.json` and `diag_shift_values.json`. A4 remains EMPIRICAL
DECISION NEEDED pending the campaign engine's full guardrail confirmation.

## 9. Update and reversal instructions

To reverse candidate E-0006 to the pre-candidate A4 implementation: restore
`shift_for_tune: bool = False` default and docstring, delete `_shift_enabled`,
`_shift_prior_scale`, `_group_observation_counts` and
`_group_observation_spans`, and in all three definitions replace
`if self._shift_enabled(data) and transferred_beta_mean is not None:` with
`if self.shift_for_tune and transferred_beta_mean is not None:` and
`sigma=self._shift_prior_scale(data)` with `sigma=self.period / 4`; remove the
E-0006 tests and update this spec/ledger. To revert A4 itself to the old no-op
branch use the original ledger A4 snippet (remove shift RV and use original
basis); update tests that expect shift keys; never leave hidden RV in names.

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
### 2026-12-29T17:47:15+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-FOURIER_SHIFT_FOR_TUNE
- **observed:** P-FOURIER_SHIFT_FOR_TUNE: components/fourier-shift-for-tune contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:45+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-FOURIER_SHIFT_FOR_TUNE
- **observed:** P-FOURIER_SHIFT_FOR_TUNE: components/fourier-shift-for-tune contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T21:38:40+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `6880fcbcc5ad49e399754ab3028730b9189d1b60702e58c2b5b83eaeca787492`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-004-fourier-shift-for-tune: Challenge FourierSeasonality shift_for_tune transfer behavior
- **observed:** [{"case_id": "M2-INDIVIDUAL", "metric": "all_year.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mape", "reason": "candidate metric missing"}]
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_components_audit_fixes.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T02:50:07+00:00 — E-0006-h-004-fourier-shift-for-tune

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-004-fourier-shift-for-tune
- **observed:** auto mixed-coverage shift with per-group prior scale
  period/(2*n_obs_g) improves M4-RADTKE MAE -1.60%, MAPE -1.62%, MSE -2.76%,
  RMSE -1.39%; M3-RADTKE, M3-SMARTHOME and measured transfer guardrails
  unchanged (auto gate disabled).
- **decision:** candidate implemented; awaiting campaign targeted/guardrail decision
- **files/tests changed:** modified `src/vangja/components/fourier_seasonality.py`,
  `tests/test_components_audit_fixes.py`, `tests/test_regularization.py`,
  `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`,
  `loop/dev/challenge/specs/components/fourier-seasonality.md`,
  `loop/BEHAVIOR_CHANGE_LEDGER.md`
- **open risks / follow-up:** candidate must pass four-family guardrails
### 2026-12-30T03:05:42+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `43ac07d6dbb16af1233fec4d9f1c69ff78e54317929e128bfd50064985f82725`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-004-fourier-shift-for-tune: Challenge FourierSeasonality shift_for_tune transfer behavior
- **observed:** The candidate is a minimal, mechanistically coherent, fully reversible change to FourierSeasonality (src/vangja/components/fourier_seasonality.py:200-250, 395-401, 517-524, 636-643): shift_for_tune default becomes None with an explicit mixed-coverage auto gate, and the shift prior scale becomes per-group period/(2*n_obs_g) instead of the unidentifiable period/4. The controlled baseline-vs-candidate difference in M4-RADTKE is exactly shift off vs on for one component (132 -> 134 free parameters), both MAP fits converge (L-BFGS-B status 0, success 1, 1216 -> 2249 nit), and the improvement is out-of-sample on 716 forecast days (sales_test ds >= 2013-10-15, ~2 annual cycles), which is why an annual-phase correction is detectable. Prediction applies the learned shift (fourier_seasonality.py:772-788 map read, 795-834 MCMC read), the seasonal energy potential stays phase-invariant (regression grid unshifted, 413-416/536-538/655-657) and the new test test_phase_invariant_regularization_with_shift_for_tune proves penalty invariance to shift plus the half-period gate; gate and prior-scale invariants are covered by test_auto_shift_disabled_for_complete_and_homogeneous_coverage, test_auto_shift_enabled_for_mixed_coverage_with_scaled_prior, test_explicit_false_disables_auto_shift (no existing test weakened). Full 22-case guardrail shows zero regressions and byte-identical metrics on the other 21 cases, so the auto gate is provably inert everywhere except the M4-RADTKE annual component; spec (components/fourier-shift-for-tune rev 5), ledger A4, and reversal instructions were updated in the same change. The previous-campaign rejection of this identical candidate (challenge-20261229T201918Z-78003/E-0004, 52 'candidate metric missing' regressions on M2-INDIVIDUAL/M2-PARTIAL/M2-RADTKE-HIER) was a metric-key flattening artifact, not a real regression: guardrail/M2-INDIVIDUAL.json in that run holds status 'passed' with metrics identical to baseline (all_year mae 79.79047218179875 both 
- **decision:** accept candidate improvement
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_components_audit_fixes.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T07:24:07+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `b5e7f089439e595af76918e8457d166910096d106bd3176cda2008b7d9504db6`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-018: Prior-scale sensitivity of the frozen-transfer seasonal shift
- **observed:** {"verdict": "refine", "rationale": "The sensitivity study is well-executed and answers the hypothesis: the requested sweep k=1/4,1/2,const 2d,1 is monotone improving (MAE 16.9534->16.7607->16.6810->16.0062) and not a knife-edge at 1/2, and the extended sweep shows an interior peak at k=1.5*period/n_obs_g and degradation beyond, so 'prior-limited at 1/2' is real. The code change is minimal and correct (one line: (2/3)*period/counts in _shift_prior_scale; docstrings, spec, ledger and tests updated; 173 structural tests pass; L-BFGS converges status 0/success 1; only the M4-RADTKE annual partial component is affected, 21/22 guardrail cases and M3-RADTKE/M4-SYNTHETIC are bit-identical). However, the candidate is NOT a principled choice: k=2/3 is selected because it is the largest k that still passes the frozen M4-RADTKE reference gate (MSE 438.605 = 4.62% below ref 459.83, tolerance 5%; k=0.70 gives 434.843 = 5.43% and status 'failed'), while the hypothesis-requested natural setting period/n_obs_g (MAE 16.0062, -4.5%) and the empirical peak k=1.5 (MAE 15.5235) are better on every metric but fail that same gate. Choosing a hyperparameter to sit just below a two-sided benchmark tolerance, using test-horizon metrics (sales_test), is selection on the evaluation artifact, not a defensible scale; and the likelihood never identifies the shift (see identifiability_notes), so the optimum is dataset-specific. The target gain is also marginal (MAE -1.056% barely over the 1% margin; MAPE -0.938% and RMSE -0.906% under it). Refine: record the sweep as the deliverable, either keep the default at 1/2 until a principled scale is chosen, or adopt a principled scale (e.g. period/n_obs_g) with the symmetric reference-tolerance failure explicitly recorded as a gate artifact, and add seed/phase-offset robustness and a posterior (not MAP-only) check before changing the default.", "metrics_summary": "Baseline E-0006 (k=1/2): MAE 16.7607, MAPE 0.8650, MSE 446.666, RMSE 21.134. Candidate k=2/3:
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T08:16:37+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `9cfdd468f9a26ae652854d0c0b85337fbfa396015a8908a4bcc19ea6be94b21c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-020: Relative-shift parameterisation and removal of the count-scaled prior
- **observed:** {"verdict": "refine", "rationale": "The core hypothesis is implemented cleanly and correctly: partial/individual shifts are now relative (longest-span anchor fixed at zero via pt.set_subtensor, free RV length n_groups-1), the prior is phase-resolution period/(2*span_g) instead of 1/n_obs, explicit shift_for_tune=True no longer collapses on dense long series (learned 4.762 d vs 5 d true, prior sd 3.095 d vs 0.061 d), and M4-RADTKE shows a single-mode profile. However, the metric improvement that justifies acceptance (M3-SMARTHOME) does not come from the relative parameterisation or the span scale itself, but from the newly added homogeneous-under-covered branch of the auto gate, and the worker's own diagnostics show that improvement is not robust: a ~1% prior-sd perturbation (count vs span scale, identical gate and enabled components) swings M3-SMARTHOME Furnace 1 MSE from +3.74% to -7.68% relative to the candidate, and the scale sweep shows c=1/4 yields 0 improvements >1%, c=1/6 reverses sign, c=1/8 gives +35.6% regression. The gate that excludes M4-SMARTHOME sits only 1.3 days from the threshold (90 d span vs period/4 = 91.31 d), and the anchor is arbitrary among M3-SMARTHOME's four equal-span groups. These are scale/gate/convergence artifacts exactly of the kind the review must exclude, and the hypothesis's own check (b) was only run on M4-RADTKE (no metric change), not on the improving case. Mechanically the change is sound and reversible, so refine rather than reject: keep the relative/span parameterisation, and require robustness evidence (anchor invariance, prior-scale and gate-boundary sensitivity, identifiability profile on M3-SMARTHOME, optimizer stability) before accepting the gate relaxation.", "metrics_summary": "M3-SMARTHOME: 9 metrics improve >1% (variants.star.parametric Furnace 1 MAE 0.06322->0.06138 -2.90%, MSE 0.004917->0.004668 -5.06%; variants.star.prior_from_idata Furnace 2 MAE -2.22%, MSE -2.23%; Fridge MSE -1.29%), with 6 metrics regressing 1-
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_components_audit_fixes.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T08:34:38+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `069d752cc77b36cafacded327ed66a85b35b1c219462f424cc228770ed4d4b8c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-021: Auto-gate threshold robustness for mixed-coverage detection
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
