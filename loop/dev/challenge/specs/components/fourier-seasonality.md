---
spec_id: components/fourier-seasonality
title: FourierSeasonality component contract
status: verified
revision: 7
last_updated: "2027-01-01T19:10:02+00:00"
current_code_refs:
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality"
related_specs:
  - core/pooling-hierarchy
  - components/fourier-shift-for-tune
  - core/transfer-learning-provenance
related_tests:
  - tests/test_time_series.py
  - tests/test_components_audit_fixes.py
  - tests/test_regularization.py
ledger_ids:
  - A20
  - A21
  - A4
  - A5
  - A11
  - CORE-9
  - DOC-1
  - CORE-17
manual: false
probes:
  - probes/components/fourier-seasonality/probe_fourier_seasonality.py
---

## 1. Purpose and scope

Specify calendar-day Fourier basis, column order, period semantics, pooling/transfer and seasonal potential.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

t_days=days(ds); θ_h(t)=2πh(t_days+shift)/period; design matrix columns in order [cos(1),sin(1),...,cos(H),sin(H)]? Implementation pairs columns consistently with beta; coefficient vector length 2*series_order. Complete shares beta; partial shares beta_shared plus group scale/offset; individual free beta_g. Period is calendar days independent of normalized t. For partial transfer, beta_sigma scale is source posterior sd / shrinkage_strength, except for explicit co-learning (include_source_in_target/source_data appends reserved group source) with loss_factor_for_tune == 0, where the scale is source posterior sd / min(shrinkage_strength, 1.0); amplitude-capped co-learning keeps the ordinary shrinkage division (A20).

## 3. Mathematical specification

y(t) = Σ_h 2H basis * beta. Complete beta ~ Normal(beta_mean,beta_sd); partial adds shrinkage-scaled group deviations; shrinkage higher = stronger pooling. Transfer parametric matches Normal mean/sd per coefficient; prior_from_idata joint MVN across beta or individual marginal path; missing source falls back explicitly. Shift_for_tune adds shift RV Normal(location_g, period/(2*span_g)) (scalar complete, vector per group), where location_g is the training-data measured source-to-target phase offset and span_g the group calendar span; auto-enabled for under-covered complete transfer targets (period/4 <= pooled span < period/2) and partial/individual multi-group components whose groups all span at least period/8 (A22; see components/fourier-shift-for-tune), and a phase-invariant energy grid. Seasonal potential one-sided cap as in `matrices/math-sign-gradient-matrix`.

## 4. Assumptions, identifiability, and justification

Fourier basis pairs must match prediction and coefficient ordering; period in calendar days prevents mis-specified non-daily data. Raw multiplicative products create scale/phase identifiability concerns; shift_for_tune auto mode uses the transferred prior as phase reference; complete pooling keeps long-history (>= period/2) and too-short (< period/4) components unshifted, while partial/individual components enable per-group shifts whenever every group spans at least period/8 (homogeneous long/short and mixed coverage).

## 5. Code-to-spec mapping

`FourierSeasonality.__init__`, `_fourier_series`, `_definition` pool branches, transfer branches, `_predict_map`/`_predict_mcmc`, shift helpers (`_shift_enabled`, `_shift_prior_scale`, `_shift_prior_location`, `_measure_group_phase_shift`); docs formula corrected DOC-1.

## 6. Contracts and invariants

series_order integral coercion, fractional rejection, period>0 finite; basis deterministic; shift prior and predictions correct; regularization gate period > 2*n_obs; no silent missing-source drop.

## 7. Challenge hypotheses and probes

P-COMP-FOURIER-001: probe checks basis shape/order, validation and transfer/regularization summaries; related pytest covers graph and regularization. Expected: exact deterministic basis and finite predictions.

Probe script: `probes/components/fourier-seasonality/probe_fourier_seasonality.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Candidate E-0004 in campaign `challenge-20261230T180824Z-206775` scales the shift prior to `period/n_obs_g` and enables a scalar shift for under-covered complete transfer targets, improving M3-RADTKE and M4-RADTKE development metrics with M3-SMARTHOME unchanged (details in components/fourier-shift-for-tune). Candidate E-0014 (current working tree) replaces that centre/scale with training-measured `location_g` and `period/(2*span_g)`, improving all four metrics on both M3-RADTKE transfer arms and M4-RADTKE with M3-SMARTHOME unchanged; Fourier docs sign was documentation-only.

## 9. Update and reversal instructions

Revert DOC-1 text separately from code; for A4 restore no-shift implementation/tests or keep shift gated as documented; update spec/ledger on every behavior switch.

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
### 2026-12-29T17:47:12+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-FOURIER_SEASONALITY
- **observed:** P-FOURIER_SEASONALITY: components/fourier-seasonality contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:42+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-FOURIER_SEASONALITY
- **observed:** P-FOURIER_SEASONALITY: components/fourier-seasonality contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-30T02:50:07+00:00 — E-0006-h-004-fourier-shift-for-tune

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-004-fourier-shift-for-tune
- **observed:** shift prior scale updated to period/(2*n_obs_g) with mixed-coverage auto gate; M4-RADTKE improved, measured M3/M4 transfer guardrails unchanged.
- **decision:** candidate implemented; awaiting campaign decision
- **files/tests changed:** see components/fourier-shift-for-tune challenge log entry
- **open risks / follow-up:** full four-family guardrail run pending
### 2026-12-30T19:57:46+00:00 — E-0004-h-004-fourier-shift-for-tune

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-004-fourier-shift-for-tune
- **observed:** shift_for_tune prior scale is now period/n_obs_g with complete under-covered auto-enable; phase-invariant energy cap verified for both complete and partial pooling; M3-RADTKE and M4-RADTKE improve, M3-SMARTHOME unchanged.
- **decision:** candidate implemented; awaiting campaign decision
- **files/tests changed:** see components/fourier-shift-for-tune challenge log and ledger A4
- **open risks / follow-up:** full guardrail run by campaign engine
### 2026-12-30T21:21:04+00:00 — E-0007-h-007-transfer-regularization

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-007-transfer-regularization: individual-pooling per-coefficient seasonal transfer cap standardized by source posterior variance; P-COMP-FOURIER-001 plus tests/test_regularization.py
- **observed:** individual cap now divides the energy excess by 2*sigma_old,k^2 with degenerate all-zero-sd fallback; M3-STOCKS transfer_only 32/32 metrics improved >1% and 0 regressions, M4-STOCKS transfer_only 32/32 improved and 0 regressions; other target/guardrail cases bit-identical.
- **decision:** candidate implemented; awaiting campaign decision
- **files/tests changed:** `src/vangja/components/fourier_seasonality.py`, `tests/test_regularization.py`, `core/transfer-regularization-potentials.md`, `matrices/math-sign-gradient-matrix.md`, ledger A21
- **open risks / follow-up:** standardized individual cap breaks exact cross-mode proportional-rescaling equality for non-uniform source variances; full guardrail run by campaign engine
### 2026-12-30T22:08:07+00:00 — E-0014-h-follow-014

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-014: data-adaptive shift prior location/scale
- **observed:** shift prior `Normal(location_g, period/(2*span_g))` with training-measured phase alignment; M3-RADTKE and M4-RADTKE improve all four metrics, M3-SMARTHOME unchanged.
- **decision:** candidate implemented; awaiting campaign decision
- **files/tests changed:** see components/fourier-shift-for-tune challenge log and ledger A4
- **open risks / follow-up:** full guardrail run by campaign engine
