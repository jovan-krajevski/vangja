---
spec_id: models/model-4-transfer-hierarchy
title: Model 4 — Transfer + hierarchical co-learning (context included)
status: active
revision: 1
last_updated: 2026-12-29T18:30:00+00:00
current_code_refs:
  - loop/dev/challenge/looplib/models.py
  - src/vangja/time_series.py:TimeSeriesModel.fit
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
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

M4-RADTKE combined temp822 + bike_sales_train106; FlatTrend individual + FS365 partial tune pfi shrink10 + FS91.31/30.44/7 partial shrink10; fit mapx minmax individual sigma individual idata temp.trace t_scale_params; horizon0; evaluate bike_sales test reference MSE459.83/RMSE21.44/MAE17.05/MAPE0.88 ±5%; verify include_source_in_target equivalence. M4-SMARTHOME combined smh_train+temp_train (series Temperature), test smh_test+temp_test; target FlatTrend(0.5,0.1,individual)+UniformConstant(partial,shrink1) ** FS365(beta_sd1.5,partial,tune pfi,loss1,shrink1)+FS7; also raw * and constants variants; fit mapx minmax individual sigma individual idata temp_trace t_scale_params; evaluate appliance test metrics partial. M4-STOCKS target+context ^GSPC group; context_group/combined configs with partial LinearTrend/FS and include_source_in_target/source_data and manual concat parity; exclude context from target metrics. M4-SYNTHETIC same target architecture as M3 plus all_year context training as extra group include_source_in_target; test both with/without posterior transfer and no-transfer+context baseline.

## 3. Mathematical specification

Context group enters likelihood and partial pooling but is always excluded from target aggregate metrics. Verify package include_source_in_target=True, source_data=context_train_df equivalent to explicit manual concatenation after mapping group codes/series names. Time scaling t_scale_params from source/context shared to target.

## 4. Assumptions, identifiability, and justification

Development campaign fast config; dataset availability/failures explicit; no commit/push. Reference tolerances ±5% Radtke, ±10% smart home, stocks no regression beyond tolerance, synthetic improvement/recorded; results development-only.

## 5. Code-to-spec mapping

`looplib.models._run_radtke_hier`, `_run_smarthome_transfer(hier=True)`, `_run_stocks_transfer(hier=True)`, `_run_synthetic_transfer(hier=True)`; include_source_in_target package path.

## 6. Contracts and invariants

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
change, and must link the corresponding `BEHAVIOR_CHANGE_LEDGER.md` entry when
one exists. Never create a git commit or push from the loop.

## 10. Challenge log

### 2026-12-29T18:30:00+00:00 — bootstrap

- **actor/tool:** challenge-loop bootstrap from `02-challenge-loop-guide.md`
- **working-tree hash:** `bootstrap-unrecorded`
- **environment:** `bootstrap-unrecorded`
- **hypothesis/probe:** initial normative specification and probe registration
- **observed:** spec created; no empirical run yet
- **decision:** defer (awaiting `/loop/dev/challenge/run` or manual model steps)
- **files/tests changed:** spec and probe registration only
- **open risks / follow-up:** see Section 8 and the related manual commands
