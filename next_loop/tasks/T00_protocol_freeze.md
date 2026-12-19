# Task T00_protocol_freeze — freeze global protocol, configs, and queue

Read `NEW_LOOP.MD` and `paired_time_series.md`. This is the global prerequisite task; no dataset Vangja fit may start before it is `done`.

## Deliverables (all required for `complete`)
- `next_loop/protocol/PROTOCOL.md`: the frozen pre-registration for the benchmark. It must include:
  - dataset suitability gate thresholds/rules (access/licence, >=30 eligible units, >=2 non-overlapping origins per retained unit, >=5 calendar years context, >=80% coverage, fit-free descriptors/no outcome peeking, heavy-dataset policy);
  - **no development origin** decision: all usable origins are confirmation/held-out; one frozen global config per frequency chosen before target fits from the report + old smart-home/synthetic development evidence; no per-dataset tuning/test selection;
  - scaling `maxabs`/`individual`; context ends at origin; calendar alignment; no cross-split interpolation; context never enters target aggregates;
  - arms (headline seasonality-only `prior_from_idata` transfer; separate trend-transfer; no-transfer same pooling; target-only; context-group F-16; oracle upper bound; context arms X/P/A/N/S) and required baseline union list from `NEW_LOOP.MD`;
  - metrics/aggregation/win definition (headline Vangja transfer dataset-level median Relative MAE vs strongest baseline on identical eligible units/origins; epsilon 1e-3 rule; no pooled DM; cluster-aware summaries);
  - Bayesian context workflow requirements (prior table, prior predictive checks, NUTS diagnostics/convergence thresholds, prior sensitivity, context PPC, no silent ADVI/covariance claims);
  - failure/exclusion/provenance/manifests and paper/AI-use requirements; status schema and task-queue rules. The paper AI-use policy is mandatory: AI/LLM tools were used only to run the experiments (the methodology / experimental execution pipeline); the key ideas behind Vangja and transfer learning in the Bayesian setting are human-made contributions of the authors.
- `next_loop/protocol/FROZEN_CONFIG.json`: exact frozen configuration for at least the daily regime (and weekly/monthly if distinct, or explicitly state whether the same structure/period adaptations apply). Include component classes/periods/orders/pooling/priors/shrinkage/seasons, target inference approach, seeds/target_accept/sampler, baseline settings. Do not fit any confirmation dataset to choose it. Make reasonable defaults from `paired_time_series.md` and repo code; if the contract leaves a value open, record it in DECISIONS and freeze it now.
- `next_loop/protocol/datasets.csv`: validate/update the 8 Tier A dataset rows (IDs, task IDs, slugs, source URLs, licences, units/origins hints, status). Mark the initial queue `queued`; total = 8. Mention replacement policy (optional Tier B before any fit, logged, status total updated).
- `next_loop/DECISIONS.md`: append dated decisions for the frozen choices above (including the no-development-origin decision, scaling, inference, status win rule, any ambiguity resolution); preserve existing entries.

## Verification
- Ensure `uv run python -m next_loop.status sync` works and `next_loop/STATUS.json` shows `done=0/8`, `left=8`; verify the status helper output `DATASETS done=0/8 · wins=0 · rejected=0 · left=8` via `uv run python -m next_loop.status show`.
- Run `uv run python -m next_loop.gate --help`, `uv run python -m next_loop.tasks --help` (or check module health) and any offline smoke checks; do not start dataset fits or downloads beyond quick source/licence verification.
- Do not modify old loop state/ledgers/audits/frozen studies; do not commit raw data; paper stays local-only.

## Finish
Run `uv run python -m next_loop.tasks complete T00_protocol_freeze --summary "frozen protocol/config for 8-dataset benchmark; no development origin; status synced"` and exit. If you hit a genuine essential blocker, record it in DECISIONS and call `block T00_protocol_freeze --reason "..."` (the driver will stop because dataset tasks depend on this task).
