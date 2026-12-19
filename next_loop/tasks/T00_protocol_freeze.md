# Task T00_protocol_freeze — freeze the non-model experimental protocol

Read `NEW_LOOP.MD` and `paired_time_series.md`. This task only sets the experiment-level rules. **Do not fit any model, do not freeze a generic model config, and do not run any dataset experiments.** Stage 0 design proposals (`D01_design_proposals`) must be written and human-approved before model configs/priors are frozen.

## Deliverables (checked by `complete`)
- `next_loop/protocol/PROTOCOL.md`: experimental protocol only:
  - dataset suitability/acceptance gate (access/licence, >=30 eligible units, >=2 non-overlapping origins/unit, >=5 calendar years context, >=80% coverage, fit-free descriptors/no outcome peeking, heavy-dataset policy);
  - no development origin; all usable origins are held-out confirmation origins; no post-result config changes;
  - frequency/conversion/alignment rules, context-cutoff/no-leakage rules, target evaluation units, horizons/origins (daily 91d T1/365d T2, weekly 13/52, monthly 12/24 as applicable), scaling `maxabs`/`individual`;
  - mandatory baseline union list, metrics (Relative MAE vs persistence epsilon 1e-3, MAE/RMSE/MASE, CRPS/coverage where valid/point-only disclosure), aggregation, win definition, failure/exclusion/provenance rules;
  - **Stage 0 design-approval gate:** model components, context vs target structure, trend/seasonality/constants/additive-multiplicative choices and priors are *not* frozen here; they must be proposed per dataset in `D01_design_proposals` and approved by the human before any evaluation task starts. State that no model fits/baselines/forecast evaluations are permitted until `next_loop/design/APPROVAL.json` matches the current design hashes;
  - design amendment rule: any change after approval requires explicit human approval/re-approval; no target-outcome peeking/tuning;
  - paper requirements including AI-use statement policy (AI only ran experiments/methodology; key Vangja/Bayesian transfer ideas human-made), claims/traceability, visual table QA, and status-bar rules.
- `next_loop/protocol/datasets.csv`: validate/update the 8 Tier A queued datasets (IDs, task IDs, slugs, source URLs, licences, context/target summaries, notes); status `queued`. Do not solicit downloads for fitting here; fit-free access/licence checks are fine but no model fits.
- `next_loop/DECISIONS.md`: append dated entries for the protocol choices above and state clearly that the earlier T01/T02/T03 results were discarded and that no model config is frozen until design approval. Preserve the reset record.

## Verification
- Confirm `uv run python -m next_loop.design status` reports PENDING and lists/requests the design files (they may not exist yet at this task; D01 creates them).
- Confirm `uv run python -m next_loop.status show` still shows `done=0/8 · wins=0 · rejected=0 · left=8`.
- Do not modify old loop state, old `fixed_case_studies` studies, or paper files. Do not freeze a `FROZEN_CONFIG.json` for model components here.

## Finish
Run `uv run python -m next_loop.tasks complete T00_protocol_freeze --summary "experimental protocol frozen; model design/config deferred to Stage 0 human approval"` and exit.
