---
spec_id: models/model-4-transfer-hierarchy
title: Model 4 — Transfer + hierarchical co-learning (context included)
status: active
revision: 4
last_updated: "2027-01-01T19:01:54+00:00"
current_code_refs:
  - loop/dev/challenge/looplib/models.py
  - "src/vangja/time_series.py:TimeSeriesModel.fit"
related_specs:
  - models/model-3-transfer-only
  - core/pooling-hierarchy
  - core/transfer-learning-provenance
related_tests:
  - A7
  - A9
  - A10
  - CORE-8
  - CORE-9
ledger_ids:
  - M4-RADTKE
  - M4-SMARTHOME
  - M4-STOCKS
  - M4-SYNTHETIC
manual: false
probes:
  - probes/models/model-4-transfer-hierarchy/probe_model_4_transfer_hierarchy.py
---

## 1. Purpose and scope

Define transfer+hierarchy family where context is included as extra target-likelihood group plus posterior transfer; context excluded from target aggregates.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

M4-RADTKE combined temp822 + bike_sales_train106; FlatTrend individual + FS365 partial tune pfi shrink10 + FS91.31/30.44/7 partial shrink10; fit mapx minmax individual sigma individual idata temp.trace t_scale_params; horizon0; evaluate bike_sales test reference MSE459.83/RMSE21.44/MAE17.05/MAPE0.88 ±5%; verify include_source_in_target equivalence. M4-SMARTHOME combined smh_train+temp_train (series Temperature), test smh_test+temp_test; target FlatTrend(0.5,0.1,individual)+UniformConstant(partial,shrink1) ** FS365(beta_sd1.5,partial,tune pfi,loss1,shrink1)+FS7; also raw * and constants variants; fit mapx minmax individual sigma individual idata temp_trace t_scale_params; evaluate appliance test metrics partial. M4-STOCKS target+context ^GSPC group; context_group/combined configs with partial LinearTrend/FS and include_source_in_target/source_data and manual concat parity; exclude context from target metrics. M4-SYNTHETIC same target architecture as M3 plus all_year context training as extra group include_source_in_target; test both with/without posterior transfer and no-transfer+context baseline.

## 3. Mathematical specification

Context group enters likelihood and partial pooling but is always excluded from target aggregate metrics. Verify package include_source_in_target=True, source_data=context_train_df equivalent to explicit manual concatenation after mapping group codes/series names. Time scaling t_scale_params from source/context shared to target.

## 4. Assumptions, identifiability, and justification

Development campaign fast config; dataset availability/failures explicit; no commit/push. Reference tolerances ±5% Radtke, ±10% smart home, stocks no regression beyond tolerance, synthetic improvement/recorded; results development-only.

## 5. Code-to-spec mapping

`looplib.models._run_radtke_hier`, `_run_smarthome_transfer(hier=True)`, `_run_stocks_transfer(hier=True)`, `_run_synthetic_transfer(hier=True)`; include_source_in_target package path.

## 6. Contracts and invariants

Smarthome `_run_smarthome_transfer(hier=True)` also includes `uniform_transfer` arms with source `FlatTrend + UniformConstant(complete) ** FourierSeasonality` and target `UniformConstant(partial, tune_method=method)` fitted on combined appliance+Temperature data, recording per-target metrics and interval diagnostics to make UniformConstant transfer bounds measurable (H-005). Pooled/hierarchical interval diagnostics are emitted for H-FOLLOW-022 target cases (M1-MULTI-SIM, M2-INDIVIDUAL, M2-PARTIAL, M3-RADTKE, M4-RADKTE).

Executed by run_all baseline/guardrail and experiments; context group excluded from aggregate; include_source_in_target vs manual concat equivalence recorded; no silent drops; fast seeds/target_accept; fit_info/hashes recorded; no commits/pushes; results development-only.

## 7. Challenge hypotheses and probes

P-MODEL4-001: contract probe verifies registry/config/context-exclusion metadata; manual commands execute combined models and equivalence/parity checks. Expected reference/metric gates.

Probe script: `probes/models/model-4-transfer-hierarchy/probe_model_4_transfer_hierarchy.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Manual benchmarks required; equivalence tests structural if only tiny smoke; full results recorded manually.

## 9. Update and reversal instructions

Reverting context inclusion or transfer configuration follows model/component specs + ledger; repo-wide behavior revert only after Model 1 hard gate. Never include context in target aggregate metrics when reporting.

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
### 2026-12-30T01:52:01+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `e925cc38be007a7c919f3d968e06f16b83d46ff0a30e4742d2ded2c1ba4ebbfb`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-BASELINE-m4-synthetic: Resolve failed baseline case M4-SYNTHETIC (model4)
- **observed:** {"verdict": "refine", "rationale": "The direction is right and the improvement is real and coherent: baseline_M4-SYNTHETIC.json failed its gate (no_transfer median relative MAE 0.2758 vs parametric 0.6212 / prior_from_idata 0.6220, winter_1/winter_2 relative MAE ~1.77-1.83 i.e. far worse than persistence), and the candidate passes with 0.1456 / 0.1453. Every one of the five target series improves (parametric rel-MAE: s1 0.386->0.121, s2 0.621->0.059, s3 0.226->0.146, w1 1.773->0.281, w2 1.827->0.418), the no_transfer arm is bit-identical, the fits converge (L-BFGS-B status 0, success 1, nit 4608/4066 < maxiter 10000), no threshold/tolerance was widened, and the 22-case guardrail shows no regression (only M4-SYNTHETIC changes materially; M4-RADTKE 459.37->459.02; M3-SYNTHETIC and M4-SMARTHOME bit-identical). The diagnosis (HalfNormal(source_sd/shrinkage_strength) prior on fs_0 - beta_sigma with shrinkage_strength=10 drives MAP beta_sigma to its boundary, turning partial pooling into complete pooling around the shared context seasonal shape) is mechanically consistent with the observed collapse and matches the code at src/vangja/components/fourier_seasonality.py:482-500. However, the fix is not yet clean enough to entrench as a permanent library behavior: (1) the gate loss_factor_for_tune == 0 is not the causal variable - the double-shrinkage/problem applies identically to amplitude-capped co-learning (M4-STOCKS main uses shrinkage_strength=10000 with loss_factor_for_tune=1), so the carve-out reads as case/guardrail protection rather than a mechanism, and the spec gives no causal reason (model-4 spec section 3 simply asserts it); (2) in the activated path the user-visible parameter shrinkage_strength is silently ignored, and for shrinkage_strength < 1 the new scale is actually tighter than the old one, so it is a behavior-contract change that deserves a documented rule and a test; (3) the co-learning condition is detected by min-max value matching against idata['obser
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/core/pooling-hierarchy.md`, modified `loop/dev/challenge/specs/models/model-4-transfer-hierarchy.md`, modified `src/vangja/components/fourier_seasonality.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
### 2026-12-30T07:30:07+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `da347ffb6f5458af6ca79ddcfcfaa297c472f407633f402794f654e2def7b639`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-019: Multi-origin and per-horizon confirmation of the transfer shift
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/fourier-seasonality.md`, modified `loop/dev/challenge/specs/components/fourier-shift-for-tune.md`, modified `loop/dev/challenge/specs/models/model-4-transfer-hierarchy.md`
- **open risks / follow-up:** see campaign report and experiment artifacts
