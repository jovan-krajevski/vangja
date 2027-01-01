---
spec_id: models/model-3-transfer-only
title: Model 3 — Transfer learning within targets (no context in likelihood)
status: active
revision: 2
last_updated: "2027-01-01T19:01:54+00:00"
current_code_refs:
  - loop/dev/challenge/looplib/models.py
  - src/vangja/time_series.py:TimeSeriesModel.fit
related_specs:
  - core/transfer-learning-provenance
  - core/transfer-regularization-potentials
  - models/model-2-timeseers-like
related_tests:
  - A1
  - A4
  - A5
  - A7
  - A9
  - A10
  - CORE-9
ledger_ids:
  - M3-RADTKE
  - M3-SMARTHOME
  - M3-STOCKS
  - M3-SYNTHETIC
manual: false
probes:
  - probes/models/model-3-transfer-only/probe_model_3_transfer_only.py
---
## 1. Purpose and scope

Define transfer-only family: source long-context posterior transferred via parametric/prior_from_idata while context never enters target likelihood; dataset cases and gates.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

M3-RADTKE source FlatTrend+FS365 fit nuts minmax; target baseline LinearTrend(5)+year/quarter/month/week; target transfer FlatTrend+FS365(tune_method=method)+other Fourier, fit mapx minmax idata/source t_scale_params; filter sales train+test dates; evaluate test. M3-SMARTHOME source Boston temp FlatTrend(0.5,0.1)+FS365(5,beta_sd1.5) nuts minmax; target FlatTrend individual + UniformConstant partial **/* FS365 partial tune loss=1 + FS7 partial; fit mapx minmax individual sigma individual idata t_scale_params; evaluate 4 appliance test rows; test constants variants. M3-STOCKS source ^GSPC maxabs complete LinearTrend+FS365/7 with nuts nutpie fast; target canonical arms main/transfer_only vs target_only/no_transfer on STOCKS_CHALLENGE_TICKERS using prior_from_idata; M3-SYNTHETIC source all_year<origin FlatTrend+FS365 nuts minmax; target partial FlatTrend+FS365(tune_method)+FS7 on gapped target trains, test clean >=origin.

## 3. Mathematical specification

Transfer must require posterior source (MCMC/VI) for prior_from_idata; never MAP source. Context series excluded from target likelihood and target aggregates. Reference/gates: Radtke references baseline MSE3563.91/RMSE59.70/MAE52.58/MAPE2.86; parametric 472.83/21.74/17.34/0.90; pfi 473.96/21.77/17.36/0.90 (±5–10%, transfer strongly beats baseline); SmartHome transfer improve/not regress beyond tolerance on median relative MAE vs baseline; Stocks transfer improve median relative MAE vs matched controls or record regression; Synthetic transfer beat no-transfer baseline on median relative MAE per method. Required probes across family: parametric & pfi, loss_factor 0 vs 1 trend/season separate, shift False vs True with transfer, delta_side left vs right, override_* params, missing-source reporting, constants transferred.

## 4. Assumptions, identifiability, and justification

No covariance claims from ADVI; transfer learning assumes related context seasonality/shape. Fast mode uses fast NUTS for source. Evaluation metrics via vangja.utils.metrics and relative_mae/persistence. Failure/availability recorded explicitly.

## 5. Code-to-spec mapping

`looplib.models._run_radtke_transfer`, `_run_smarthome_transfer(hier=False)`, `_run_stocks_transfer(hier=False)`, `_run_synthetic_transfer(hier=False)`; component transfer branches; datasets fixtures.

## 6. Contracts and invariants

Smarthome `_run_smarthome_transfer` also includes explicit `uniform_transfer` arms for `parametric` and `prior_from_idata`: a source model `FlatTrend + UniformConstant(complete) ** FourierSeasonality` supplies `uc_0 - c`/`fs_0 - beta` posteriors, and target arms set `tune_method=method` on `UniformConstant(partial)` (with source-in-likelihood context for Model 4). These arms record per-appliance metrics and interval diagnostics so A7/A8/A10 UniformConstant transfer and bounds clipping are empirically measurable (H-005).

Executed by run_all baseline/guardrail and experiments; seed42 target_accept0.9 no step with nuts_sampler; fit_info/hashes/seed/environment recorded; context excluded; availability/dropped tickers recorded; failing arms explicit; no commits/pushes; results development-only.

## 7. Challenge hypotheses and probes

P-MODEL3-001: contract probe verifies registry/config/gates and context-exclusion metadata; manual commands execute arms and record metrics/fit_info. Expected transfer gains/gates per case.

Probe script: `probes/models/model-3-transfer-only/probe_model_3_transfer_only.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Manual benchmarks required; A4/A7/A9/A10 empirical probes may run within model steps as variants; no auto-acceptance before results recorded.

## 9. Update and reversal instructions

Switch/revert transfer method or constant variants via component/spec ledger entries; if Model 1 hard gate fails during model remediation invoke candidate revert procedure. Update model spec challenge log with artifact+seed+hash.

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
