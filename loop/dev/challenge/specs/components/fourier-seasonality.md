---
spec_id: components/fourier-seasonality
title: FourierSeasonality component contract
status: verified
revision: 6
last_updated: "2026-12-30T14:19:11+00:00"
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

y(t) = Σ_h 2H basis * beta. Complete beta ~ Normal(beta_mean,beta_sd); partial adds shrinkage-scaled group deviations; shrinkage higher = stronger pooling. Transfer parametric matches Normal mean/sd per coefficient; prior_from_idata joint MVN across beta or individual marginal path; missing source falls back explicitly. Shift_for_tune adds shift RV Normal(0, period/(2*n_obs_g)) (scalar complete, vector per group), auto-enabled only for mixed-coverage partial/individual multi-group components (candidate E-0006; see components/fourier-shift-for-tune), and a phase-invariant energy grid. Seasonal potential one-sided cap as in `matrices/math-sign-gradient-matrix`.

## 4. Assumptions, identifiability, and justification

Fourier basis pairs must match prediction and coefficient ordering; period in calendar days prevents mis-specified non-daily data. Raw multiplicative products create scale/phase identifiability concerns; shift_for_tune auto mode keeps complete pooling and homogeneously covered components unshifted and is experimental.

## 5. Code-to-spec mapping

`FourierSeasonality.__init__`, `_fourier_series`, `_definition` pool branches, transfer branches, `_predict_map`/`_predict_mcmc`, shift helper; docs formula corrected DOC-1.

## 6. Contracts and invariants

series_order integral coercion, fractional rejection, period>0 finite; basis deterministic; shift prior and predictions correct; regularization gate period > 2*n_obs; no silent missing-source drop.

## 7. Challenge hypotheses and probes

P-COMP-FOURIER-001: probe checks basis shape/order, validation and transfer/regularization summaries; related pytest covers graph and regularization. Expected: exact deterministic basis and finite predictions.

Probe script: `probes/components/fourier-seasonality/probe_fourier_seasonality.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Candidate E-0006 auto shift improves M4-RADTKE with other measured transfer cases unchanged; A4 empirical decision still pending full guardrail confirmation; Fourier docs sign was documentation-only.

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
