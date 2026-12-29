---
spec_id: models/model-1-prophet-like
title: Model 1 — Prophet-like basis gate
status: active
revision: 1
last_updated: 2026-12-29T18:30:00+00:00
current_code_refs:
  - README.md
  - loop/dev/challenge/looplib/models.py
related_specs:
  - components/linear-trend
  - components/fourier-seasonality
  - matrices/composition-matrix
related_tests:
  - A1
  - A4
  - A6
  - CORE-1
  - CORE-7
  - CORE-8
ledger_ids:
  - M1-AIR-ADD
  - M1-AIR-MULT
  - M1-AIR-INFER
  - M1-PEYTON
  - M1-MULTI-SEQ
  - M1-MULTI-SIM
  - M1-CAVEAT
manual: false
probes:
  - probes/models/model-1-prophet-like/probe_model_1_prophet_like.py
---
## 1. Purpose and scope

Define the Prophet-like basis gate: LinearTrend/FlatTrend + Fourier seasonality only, no constants/hierarchy/transfer; development campaign cases with exact splits, configs, references and tolerances.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Cases use D-AIR (additive mapx, multiplicative ** mapx, inference comparison mapx/map/advi/nuts), D-PEYTON (trend plus year/month/week Fourier), D-MULTISTORE sequential vs individual simultaneous, D-AIR+D-PEYTON dilution caveat. Fast policy uses seed 42, mapx; NUTS source fast 500/500/2 chains target_accept 0.9; full only via --full.

## 3. Mathematical specification

Metric definitions MSE/RMSE/MAE/MAPE via vangja.utils.metrics on matching test dates; acceptance relative tolerances MAP ±5%, ADVI ±10%, MCMC ±15% unless reference spec tighter; multiplicative must beat additive strongly; simultaneous must stay within ~5% of sequential and not wildly slower; dilution direction simultaneous worse for long-gap series is hard qualitative gate.

## 4. Assumptions, identifiability, and justification

Basis gate: if Model 1 fails beyond tolerance after a package change, the automatic candidate-revert procedure via ledger/spec reversal instructions must be invoked before accepting further changes. Do not compare numbers across fixture hash changes.

## 5. Code-to-spec mapping

`looplib.models.MODEL_CASES`, `_run_simple_air`, `_run_air_infer`, `_run_peyton`, `_run_multistore`, `_run_caveat`; dataset fixtures; manual `/model` command.

## 6. Contracts and invariants

Executed by run_all baseline/guardrail and isolated model command; one split/origin only; explicit random_seed/target_accept; fit_info recorded; failures explicit in artifacts/state; no commits/pushes; reference tolerance gate recorded; results development-only.

## 7. Challenge hypotheses and probes

P-MODEL1-001: contract probe verifies case registry entries/config/tolerance metadata only (no dataset/model fit); manual commands execute each case and record fit_info/metrics. Expected manual reference gates.

Probe script: `probes/models/model-1-prophet-like/probe_model_1_prophet_like.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Development campaign model runs required (baseline, targeted experiments, four-family guardrail). Structural probe alone is not empirical evidence; outputs are development-only.

## 9. Update and reversal instructions

If failing, invoke candidate revert in reverse behaviour-change order using ledger snippets (e.g., A1/A4/A6/CORE-7/8) and rerun Model 1 hard gate; update spec/log/ledger status; never weaken tolerances without documented amendment.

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
