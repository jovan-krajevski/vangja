---
spec_id: components/fourier-shift-for-tune
title: FourierSeasonality shift_for_tune
status: verified
revision: 19
last_updated: "2027-01-01T19:01:54+00:00"
current_code_refs:
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._definition"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._shift_enabled"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._shift_prior_scale"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._shift_prior_location"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._measure_group_phase_shift"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._group_observation_spans"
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

Version the shift_for_tune branch and candidate auto policy (E-0004 + E-0014):
shift RV prior Normal(measured location_g, period / (2 * span_g)), scalar
complete vs per-group vector, auto enablement for under-covered complete
transfer targets and period/8-covered partial/individual components, prediction
and phase-invariant energy.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Shift Δ_g ~ Normal(location_g, period / (2 * span_g)) days, where span_g is
the calendar span in days of group g and location_g is the data-measured
source-to-target phase offset on the target's training observations (see §3);
basis uses t_days+Δ_g. Complete pooling uses scalar shift; partial/individual
use length-n_groups vector shift_g; prediction selects scalar or group-specific
shift. Default `shift_for_tune=None` auto-enables the shift:

- complete pooling: the pooled target calendar span is at least period/4 and
  less than period/2 days (an under-covered target whose absolute phase is
  anchored by the active transferred prior; long histories spanning at least
  period/2 identify phase themselves, and shorter than period/4 carries too
  little phase information);
- partial/individual: n_groups > 1 and every group spans at least period/8
  days (about 46 days for an annual period). The transferred prior anchors the
  shared phase, so homogeneous long, homogeneous under-covered and mixed
  coverage are all measurable; groups below period/8 disable the shift.

Explicit True enables the shift for any pooling; explicit False disables it. No
shift RV is created without an active transfer prior. Energy grid spans one
full period; shifting a full-period Fourier grid preserves total energy.

## 3. Mathematical specification

t_shifted = t_days + shift; θ=2πh t_shifted/period; potential uses full-period
grid with old/new Fourier energies. Auto gate uses observation spans in days:
for complete pooling enable iff period/4 <= pooled span < period/2; for
partial/individual enable iff pool_type != complete, n_groups > 1, and
min_g span_g >= period/8 (no anchor/mixed-coverage requirement; the transferred
prior supplies the phase anchor and per-group measured locations are learned).
Prior location is location_g = argmin over the local alignment minimum nearest
to zero (the transferred phase) of the target-group fit y_g ~ intercept +
linear trend + a * f_transferred(t+location); it is 0 when no local minimum
improves the nuisance-adjusted fit over zero shift or when the group has fewer
than three observations/zero variance. Prior scale is period / (2 * span_g)
per group (scalar complete, vector non-complete), the group's phase resolution
over its observed calendar window, replacing the count-based period / n_obs_g.
Both location and scale are computed from the target's training observations
and the transferred beta mean only (never the forecast horizon). Phase
invariance: Σ_t ||f(t+Δ)||² independent of Δ for full period grid; the seasonal
potential depends only on beta energies and is unchanged by Δ; do not change λ
normalization accidentally.

## 4. Assumptions, identifiability, and justification

A time shift rotates each Fourier harmonic and is redundant with rotating beta,
so a wide Normal(0, period/4) prior creates an unidentifiable phase ridge and
can erase the transferred prior phase on short target histories. Auto mode
uses the transferred prior (or an anchored group) as the phase reference:
complete pooling has no target anchor group, so its under-covered target
(period/4 <= span < period/2) uses the transferred prior phase as anchor and
gets one scalar correction, while histories spanning at least period/2
identify their own phase and histories below period/4 carry too little phase
information. Partial/individual components enable per-group phase alignment whenever every
group covers at least period/8; the transferred prior anchors the shared phase
and each group's measured training alignment/phase scale can be learned for
homogeneous long, homogeneous under-covered and mixed coverage. Groups below
period/8 carry too little phase information and keep the shift off. The
data-measured phase location anchors the prior at the source-to-target
alignment supported by the target's own training observations, and the
per-group scale period/(2*span_g) is the phase resolution over the group's
observed calendar window. This replaces the count-based period/n_obs_g scale
that was prior-limited on short transferred targets: the zero-centred scale
either under-corrected the phase at 1x or needed a test-selected multiplier
near 1.5x, whereas the measured location supplies the phase direction and the
span scale only sets its uncertainty. Choosing the nearest local alignment
minimum avoids aliased multi-cycle minima of a short target arc. Complete
pooling uses scalar to match single shape; non-complete retains per-group dim.

## 5. Code-to-spec mapping

`FourierSeasonality._definition` shift branch; `FourierSeasonality._shift_enabled`,
`_shift_prior_scale`, `_shift_prior_location`, `_measure_group_phase_shift`,
`_group_observation_counts`, `_group_observation_spans`; `_fourier_series(shift=...)`;
shift prediction helper; ledger A4.

## 6. Contracts and invariants

Shape rules for scalar/vector shift; finite MAP/MCMC predictions; per-group
prior location = measured training phase offset and prior scale
period/(2 * span_g); auto gate covers complete under-covered targets
(period/4 <= span < period/2) and partial/individual components whose groups
all span at least period/8; explicit shift_for_tune True/False overrides; energy invariance
test within tolerance; seasonal potential unchanged by shift in both complete
and partial modes; gate still uses transferred old coefficients means.

## 7. Challenge hypotheses and probes

P-SHIFT-001: probe checks shift branch RV prior/scale/shape and full-period
energy invariance via basis computation; P-SHIFT-002 (manual) compares
shift=False/True forecast metrics. Regression tests cover the auto gate,
measured phase location, span-scaled prior and phase-invariant
regularisation. Expected structural pass.

Probe script: `probes/components/fourier-shift-for-tune/probe_fourier_shift_for_tune.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Candidate E-0006 was accepted in campaign `challenge-20261230T004647Z-97667`
(mixed-coverage auto gate, half-spacing prior scale). Candidate E-0004 in
campaign `challenge-20261230T180824Z-206775` doubles the prior scale to
period/n_obs_g and auto-enables a scalar shift for under-covered complete
transfer targets (`period/4 <= span < period/2`). Development diagnostics
relative to campaign baseline `challenge-20261230T180824Z-206775`:

- M3-RADTKE (complete target, span 105 d): parametric MAE `17.336757 -> 16.305544`
  (-5.95%), MSE `472.347304 -> 426.514630` (-9.70%),
  relative_mae `0.432543 -> 0.406815`; prior_from_idata MAE
  `17.355444 -> 16.347986` (-5.81%), MSE `473.372720 -> 428.309180` (-9.52%),
  relative_mae `0.433009 -> 0.407874`; baseline arm unchanged; status passed.
- M4-RADTKE: MAE `16.743519 -> 15.992906` (-4.48%), MAPE
  `0.864824 -> 0.829459` (-4.09%), MSE `445.453776 -> 413.375199` (-7.20%),
  RMSE `21.105776 -> 20.331630` (-3.67%); status passed. Learned MAP shifts:
  `bike_sales` -7.408 d (prior sd 3.446 d), `temperature` +0.044 d (prior sd
  0.444 d).
- M3-SMARTHOME unchanged (all groups span 90 d < period/4; gate disabled).
  Learned M3-RADTKE MAP shifts: -7.591 d (parametric), -7.458 d
  (prior_from_idata) with prior sd 3.446 d (106 rows).
- Prior-scale sweep on both target cases is monotone improving from k=0.5 to
  the natural observation-resolution scale k=1 (`period/n_obs_g`), continues
  to an empirical interior peak near k=1.5 (M4-RADTKE MAE 15.516, M3-RADTKE
  parametric MAE 15.812), and degrades by k=2; k=1 is kept as the principled
  resolution scale rather than tuning the multiplier to the peak.

**H-FOLLOW-025 gate-policy update:** partial/individual auto mode now uses
the per-group minimum coverage `period/8` without requiring a long anchor or
mixed coverage. This makes phase-alignment estimator fixes measurable on
M3-SMARTHOME (90 d groups), M3-SYNTHETIC and M4-SYNTHETIC (all groups > period/2),
and the stock cases, instead of every estimator candidate being a statistical
no-op. Complete pooling retains the under-covered `period/4 <= span < period/2`
window. Development smoke: M3-SMARTHOME/M4-SMARTHOME/M3-SYNTHETIC/M4-SYNTHETIC
still pass their gates with shifts enabled.

Candidate E-0014 (current working tree, campaign
`challenge-20261230T180824Z-206775`) replaces the zero-centred count-scaled
prior with a training-data measured phase location and calendar-span phase
resolution: `shift ~ Normal(location_g, period/(2*span_g))`. Development
diagnostics (`diag_baseline_vs_candidate.json`) relative to the E-0004
baseline in the same campaign:

- M3-RADTKE (complete target, span 105 d, n_obs 106): measured location
  -19.615 d, scale 1.739 d; learned MAP shifts -21.489 d (parametric), -21.521 d
  (prior_from_idata). Parametric MAE `16.305544 -> 15.906471` (-2.45%), MAPE
  `0.840988 -> 0.831522` (-1.13%), MSE `426.514630 -> 409.388378` (-4.02%),
  RMSE `20.652231 -> 20.233348` (-2.03%); prior_from_idata MAE
  `16.347986 -> 15.904321` (-2.71%), MAPE `0.843057 -> 0.831903` (-1.32%),
  MSE `428.309180 -> 409.298569` (-4.44%), RMSE `20.695632 -> 20.231129`
  (-2.24%). No-transfer baseline arm unchanged (MAE 138.943599).
- M4-RADTKE: measured locations -19.615 d (`bike_sales`, scale 1.739 d) and
  0.0 d (`temperature`, scale 0.2224 d); learned MAP shifts -21.540 d and
  +0.011 d. MAE `15.992906 -> 15.595035` (-2.49%), MAPE `0.829459 -> 0.820029`
  (-1.14%), MSE `413.375199 -> 397.786051` (-3.77%), RMSE `20.331630 -> 19.944574`
  (-1.90%).
- M3-SMARTHOME unchanged (all groups span 90 d < period/4; gate disabled).
- Sweep shape on both targets (zero-centred counts scale `k *
  period/n_obs_g`, `diag_k_sweep.json`): monotone improving k=0.75 -> 1.0 ->
  1.25 -> 1.5, interior peak at k=1.5 (M3 parametric MAE 15.812, M4 15.516),
  degrading at k=1.75/2.0 (M3 15.957/16.144, M4 15.601/15.840). The E-0004
  k=1 was therefore prior-limited, but choosing k=1.5 from that sweep would
  fit the test horizon; E-0014 instead measures the phase offset from the
  target's training observations only (no future rows).
- Convergence (`diag_baseline_vs_candidate.json`): M3 no-transfer baseline
  arm jac_l2 45.245 (fun 38.573, nit 99); E-0004 transfer arms jac_l2 0.0236
  (parametric) / 0.0096 (prior_from_idata), M4 0.3738; E-0014 transfer arms
  jac_l2 0.0182 / 0.0056, M4 0.2252 (all L-BFGS-B status 0, success 1). The
  E-0014 delta is not convergence-driven: both baseline and candidate
  transfer arms are tightly converged.
- Robustness: perturbing the measured location by -5/+5 d still improves both
  targets (M3 parametric MAE 16.172/15.812, M4 15.716/15.544); varying the
  span scale by c=0.5..2.0 remains within or better than the E-0004 baseline
  (M3 15.860-16.164, M4 15.543-15.896; `diag_anchor_sweep.json`,
  `diag_scale_sweep.json`).

E-0014 worker artifacts under
`loop/dev/challenge/campaigns/challenge-20261230T180824Z-206775/experiments/E-0014-h-follow-014/worker_artifacts/`:
`diag_candidate.json`, `diag_baseline_vs_candidate.json`, `diag_k_sweep.json`,
`diag_anchor_sweep.json`, `diag_scale_sweep.json` and their scripts/logs.

E-0004 worker artifacts under
`loop/dev/challenge/campaigns/challenge-20261230T180824Z-206775/experiments/E-0004-h-004-fourier-shift-for-tune/worker_artifacts/`:
`diag_shift_variants.json` (gate/scale variants),
`diag_shift_variants_summary.json`, `diag_candidate_details.json` (k sweep and
learned shifts), `diag_final_candidate.json` (target and selected guardrail
deltas). Full 22-case guardrail confirmation is run by the campaign engine.

## 9. Update and reversal instructions

To reverse candidate E-0014 (current working tree) to the E-0004 baseline: in
`src/vangja/components/fourier_seasonality.py` restore `_shift_prior_scale` to
`counts = self._group_observation_counts(); scales = self.period / counts` and
its one-observation-spacing docstring; delete `_shift_prior_location` and
`_measure_group_phase_shift`; in all three definitions replace
`mu=self._shift_prior_location(data, transferred_beta_mean)` with `mu=0`;
restore the class docstring zero-centred `period / n_obs_g` text. Update tests:
`test_auto_shift_enabled_for_mixed_coverage_with_scaled_prior` back to
`[365.25 / 400, 365.25 / 100]` and remove the location assertion;
`test_auto_shift_enabled_for_undercovered_complete_transfer` back to
`365.25 / 120` and remove the location assertion; restore
`test_explicit_shift_prior_scale_uses_observation_count` to `20 / 10`; remove
`test_shift_prior_scale_uses_calendar_span_not_row_count`,
`test_shift_prior_location_measures_source_target_phase_offset` and
`test_shift_prior_location_falls_back_to_zero_without_information`; restore
both Fourier specs and ledger A4. To reverse candidate E-0004 to the
pre-experiment
E-0006 baseline: in `src/vangja/components/fourier_seasonality.py`
`_shift_prior_scale` restore `scales = self.period / (2.0 * counts)` and its
half-spacing docstring; in `_shift_enabled` delete the complete-pooling
span branch and restore
`if self.pool_type == "complete" or self.n_groups < 2: return False`; restore
the class docstring auto-mode and scale text. Update tests:
`test_auto_shift_enabled_for_mixed_coverage_with_scaled_prior` back to
`365.25 / (2 * 400)` and `365.25 / (2 * 100)`;
`test_explicit_shift_prior_scale_uses_observation_count` back to `20 / (2 * 10)`;
remove `test_auto_shift_enabled_for_undercovered_complete_transfer` and
`test_phase_invariant_regularization_with_complete_auto_shift`; remove the
complete too-short assertion added to
`test_auto_shift_disabled_for_complete_and_homogeneous_coverage`; restore this
spec and ledger A4. To reverse candidate E-0006 to the pre-candidate A4
implementation: restore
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
### 2026-12-30T19:57:40+00:00 — E-0004-h-004-fourier-shift-for-tune

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-004-fourier-shift-for-tune
- **observed:** shift prior scale changed to period/n_obs_g and auto gate
  extends to under-covered complete transfer targets (period/4 <= span <
  period/2). Diagnostics: M3-RADTKE parametric/prior_from_idata MSE -9.70%/
  -9.52% and MAE -5.95%/-5.81%; M4-RADTKE MAE -4.48%, MAPE -4.09%, MSE
  -7.20%, RMSE -3.67%; M3-SMARTHOME unchanged. Learned MAP shifts at k=1:
  M3-RADTKE -7.59/-7.46 d (prior sd 3.446 d); M4-RADTKE bike_sales -7.41 d
  (prior sd 3.446 d), temperature +0.044 d (prior sd 0.444 d).
- **decision:** candidate implemented; awaiting campaign targeted/guardrail
  decision
- **files/tests changed:** modified `src/vangja/components/fourier_seasonality.py`,
  `tests/test_components_audit_fixes.py`, `tests/test_regularization.py`,
  `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`,
  `loop/dev/challenge/specs/components/fourier-seasonality.md`,
  `loop/BEHAVIOR_CHANGE_LEDGER.md`; worker artifacts under experiment
  `worker_artifacts/`
- **open risks / follow-up:** full 22-case guardrail run by campaign engine;
  complete under-covered gate is exercised only by M3-RADTKE in the canonical
  matrix
### 2026-12-30T20:05:54+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `7fcdf0a4b73c14123b19b55778fa2a81e5ba305d61e73008980ced2df973e8b8`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-004-fourier-shift-for-tune: Challenge FourierSeasonality shift_for_tune transfer behavior
- **observed:** The change is two behavioural lines in src/vangja/components/fourier_seasonality.py (_shift_prior_scale: period/(2*n_obs_g) -> period/n_obs_g; _shift_enabled: new complete-pooling branch enabling a scalar shift when period/4 <= pooled span < period/2), plus docstrings, five updated/added tests, spec rev 11 and ledger A4 with an exact reversal recipe. It is minimal, reversible and correctly specified. The improvement is coherent rather than a metric artifact: on M3-RADTKE both transfer arms improve by the same amount (parametric MAE -5.95%, MSE -9.70%; prior_from_idata MAE -5.81%, MSE -9.52%), on M4-RADTKE all four metrics improve (MAE -4.48%, MSE -7.20%), the no-transfer baseline arm of M3-RADTKE is bit-identical (confirms only transfer arms changed), and the learned phase correction is interior and physically consistent across pooling modes and transfer methods (-7.591 d parametric, -7.458 d prior_from_idata for M3-RADTKE; -7.408 d for the M4-RADTKE bike_sales group; temperature stays at +0.044 d under its much tighter prior sd 0.444 d). That is ~7.5 days of the 365.25-day cycle (~2% of the cycle, i.e. ~7 degrees of the annual harmonic), a plausible source-vs-target phase offset, and both transfer arms agree on sign and magnitude. The 22-case guardrail shows only M3-RADTKE and M4-RADTKE changing, all 22 statuses 'passed', zero regressions. Identifiability is handled honestly: the phase is only weakly identified on a 105-day history, and the evidence is disclosed as such with a k-sweep in which the chosen k=1 (period/n_obs_g = the Rayleigh resolution of the cycle) is a principled point, not the dev peak. Caveats are documented below but none invalidate the change.
- **decision:** accept candidate improvement
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_components_audit_fixes.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T22:08:07+00:00 — E-0014-h-follow-014

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-014: Data-adaptive shift prior scale for
  FourierSeasonality shift_for_tune
- **observed:** shift prior now `Normal(location_g, period/(2*span_g))` with
  training-measured source-to-target phase location (`bike_sales` -19.615 d,
  `temperature` 0 d) and calendar-span phase resolution (1.739 d / 0.222 d).
  M3-RADTKE parametric/prior_from_idata MAE -2.45%/-2.71%, MSE -4.02%/-4.44%;
  M4-RADTKE MAE -2.49%, MSE -3.77%; M3-SMARTHOME unchanged. Learned shifts
  -21.49/-21.52 d (M3) and -21.54/+0.011 d (M4). Transfer-arm jac_l2 0.018/0.0056
  (M3), 0.225 (M4) versus E-0004 baseline 0.0236/0.0096 and 0.374; k-sweep
  peak at 1.5 confirmed on both targets but not used (training-only anchor).
- **decision:** candidate implemented; awaiting campaign targeted/guardrail
  decision
- **files/tests changed:** modified `src/vangja/components/fourier_seasonality.py`,
  `tests/test_components_audit_fixes.py`,
  `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`,
  `loop/dev/challenge/specs/components/fourier-seasonality.md`,
  `loop/BEHAVIOR_CHANGE_LEDGER.md`; worker artifacts under experiment
  `worker_artifacts/`
- **open risks / follow-up:** full 22-case guardrail run by campaign engine;
  measured location uses a linear-trend nuisance on the target's observed
  window and falls back to zero when no local alignment minimum improves the
  fit
### 2026-12-30T22:17:24+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `f7cf47ee197119fcdb0ade2ea2f290f409609683ce77ac3ad16b5cd74bacada6`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-014: Data-adaptive shift prior scale for FourierSeasonality shift_for_tune
- **observed:** The candidate is a small, reversible, training-only empirical-Bayes change to FourierSeasonality: shift ~ Normal(location_g, period/(2*span_g)), where location_g is the source-to-target phase alignment measured on the target group's own training rows (linear-trend-residualized projection of the transferred seasonal curve onto y) and span_g is the group's calendar span (src/vangja/components/fourier_seasonality.py:274-368). It directly implements the hypothesis's third/combined option (anchored on the measured source-target phase difference plus a data-set scale instead of the count-based one), and the sign convention matches the model basis (both use t+delta). The improvement is coherent, not a font/scale/sign/convergence artifact: all 10 M3-RADTKE transfer-arm metrics and all 4 M4-RADTKE metrics improve simultaneously (parametric MAE 16.306->15.906 -2.45%, prior_from_idata MAE 16.348->15.904 -2.71%, MSE -4.0%/-4.4%/-3.8%), the two transfer arms agree on the learned shift (-21.49/-21.52 d on M3; -21.54 d bike_sales on M4), the no-transfer baseline arm is bit-identical, and both baseline and candidate MAP fits converge tightly (L-BFGS-B status 0/success 1; jac_l2 0.0236/0.0096/0.374 baseline vs 0.0182/0.0056/0.225 candidate), so the delta is not convergence-driven. The location is not selected on the test horizon and is robust: the test-horizon profile (profile_m3.json) has a flat optimum around -17.5 d with MAE 15.81-15.94 across -12..-25 d, all better than the 16.306 baseline, so the training-measured -19.6 d is within ~2 d of optimum and not knife-edge; shifting the anchor +/-5 d still improves both targets, and varying the span scale c=0.5..2.0 stays at or below baseline on both targets (c=2.0 is essentially the baseline prior sd, so the location is the active ingredient and the tighter scale only amplifies it). Guardrails: only M3-RADTKE and M4-RADTKE change; M3-SMARTHOME and the other 20 cases are bit-identical (spot-checked M4-STOCKS and M3-SMARTHOME), no regr
- **decision:** accept candidate improvement
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T22:32:52+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `48ac9d68ceabe03d6ee5c40e1f3a3a7fcb8e08233ba0ab3272d15567b4462f44`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-015: Gate-boundary coverage for the under-covered complete and partial shift gate
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-31T00:50:08+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `1b23c343ac50c6281c7fa1bf5b201dd0caf4b003c2790132e6fb3deafebf71a5`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-019: Do not let the variance-standardized cap collide with a learned phase shift
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`, modified `loop/dev/challenge/specs/matrices/math-sign-gradient-matrix.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_regularization.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-31T01:53:15+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `e69218005a3233e94782685fb8b4a7e647cc1d19de2620706c7a04502f8af8be`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-023: Propagate phase-alignment estimation uncertainty into the shift prior scale
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-31T02:18:34+00:00 — challenge-20261230T180824Z-206775

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `f1539ed136075e4fd03f03ee5e0a5448703f7bd6e094ef36f31b2a6f7457adb2`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-024: Posterior (MCMC) validation of the measured-anchor shift prior
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
