# Task T06_buildingsbench — BuildingsBench 200-building transfer subset (evaluation after design approval)

> **HARD GATE — NO EXPERIMENTS BEFORE HUMAN APPROVAL.** This evaluation task is blocked until the human approves the exact design document `next_loop/design/buildingsbench_DESIGN.md` (via `next_loop/design/APPROVAL.json`). The driver enforces this.
>
> Read `next_loop/design/buildingsbench_DESIGN.md` before doing anything. Implement the **approved** component/prior choices exactly; do not silently revert to a generic FlatTrend/Fourier sketch or omit a justified UniformConstant/trend/transformation. If you find a design problem, stop and request a human-approved design amendment; do not fit a different model. All fit-free screening, loader/study-folder, Bayesian context workflow, evaluation, reporting, and paper requirements from the existing brief below still apply after approval.

Read `NEW_LOOP.MD` and `paired_time_series.md` first. This brief is the task-level assignment; `NEW_LOOP.MD` is the full operating contract. Execute only this task, autonomously, without asking the human.

## Dataset starting facts from the report (verify live at fetch)
- **ID / slug:** A1_buildingsbench / `buildingsbench`
- **Domain / frequency:** buildings / daily
- **Context candidate:** NASA POWER T2M at building true/actual location (44 y); do NOT use dummy CONUS latlon for non-CONUS; peer building not primary context
- **Target:** Daily mean electricity load (kWh) per building from BuildingsBench frozen 100 commercial + 100 residential list
- **Expected units:** 200 externally frozen buildings
- **Span:** BDG-2 2016-2017; other datasets 2007-2018; 1-4 years daily
- **Origins/horizons default:** T1 91d origins ~4 where panel supports; T2 where >=2y supports; min(3, available) pre-register and report
- **Access:** OEDI S3 s3://oedi-data-lake/buildings-bench/v1.0.0/BuildingsBench/ (building CSVs, metadata, benchmark.toml, transfer lists); https://data.openei.org/submissions/5859
- **Licence/access note:** Code BSD-3; data per-dataset licences in BuildingsBench/LICENSES/ (verify at fetch)
- **Risks/notes:** Direct smart-home successor; ~0.5 GB; local calendar days with documented timezone; weather context not peer building (peer gap ~1.05).

## Mandatory steps
1. **Fit-free screening (before ANY Vangja fit on this dataset).** Write `next_loop/results/buildingsbench/screening.json` with the fit-free evidence fields expected by `next_loop/gate.py`: `access_public`, `licence_verified`, `pair_semantics_ok`, `multiple_origins_non_overlapping`, `context_years`, `units_eligible`, `min_origins_per_unit`, `coverage`, optional `descriptors`, `budget_ok`, `structural_signal_ok`, plus source/hash evidence and notes. Run:
   ```bash
   uv run python -m next_loop.gate check next_loop/results/buildingsbench/screening.json
   ```
   Compute model-free descriptors from long history/training only (never target outcomes), record them in the screening/result evidence, and record the exact unit/drop/coverage rules. Do not use Vangja results to decide either way.
   - If rejected/deferred by the gate, licence/access, <30 eligible units, <2 non-overlapping origins per unit, or practical local budget: record the exact reason and counts in `next_loop/availability.csv`, `next_loop/rejections.csv` (the CLI also writes there), `next_loop/PROGRESS.md`, and `next_loop/DECISIONS.md`; then run
     `uv run python -m next_loop.tasks reject T06_buildingsbench --reason "<exact reason incl. counts>"`
     and **stop**. Do not create a dataset folder/loader and do not fit Vangja for a rejected dataset.
2. **If accepted:** create/freeze `fixed_case_studies/buildingsbench/PROTOCOL.md` before fitting (pairs, split/origins/horizons, coverage/drop rules, scaling `maxabs`/`individual`, arms, baselines, seeds, inference, failure rules). Write the loader/downloader in `src/vangja/datasets/buildingsbench.py` with offline tests at `tests/test_buildingsbench_dataset.py`; create the new `fixed_case_studies/buildingsbench/` study folder with README, scripts, config, artifacts, manifests (same bar as smart-home/stocks; raw data stays in gitignored cache with SHA-256). Do **not** modify old study folders or old loop state.
3. **Bayesian context workflow:** write `fixed_case_studies/buildingsbench/BAYESIAN_WORKFLOW.md` and logs under `next_loop/results/buildingsbench/bayesian_workflow/` covering prior table/justification in scaled units, prior predictive checks, NUTS context diagnostics (R-hat/ESS/divergences/BFMI/tree depth; seeds; convergence gate), prior-sensitivity check, context-only posterior predictive check, and transfer prefix/`t_scale_params`/draw sanity. No target-origin tuning; no unconverged/ADVI silent fallback.
4. **Evaluate identically:** all required baselines from `NEW_LOOP.MD` (union of smart-home/stocks baselines, plus seasonal-index baseline where feasible) and the pre-registered Vangja arms/context controls on the same target histories/origins/horizons/observed dates; checkpoint/resume; record failures/fallbacks/exclusions without silent drops; computed metrics include Relative MAE vs persistence with epsilon 1e-3 rule and CRPS/coverage where valid/point-only disclosure otherwise. Use only the frozen global config for this frequency; no per-dataset hyperparameter tuning and no development origin.
5. **Report and update:** write `next_loop/results/buildingsbench/summary.json` with at minimum `task_id`, `dataset_id`, `slug`, `accepted: true`, `win: true|false` (headline Vangja transfer arm vs strongest baseline on identical eligible units/origins), units/origins used/dropped, metrics summary, provenance/hashes, artifact paths; write `fixed_case_studies/buildingsbench/README.md` with same-standard details and limitations. Update `next_loop/PROGRESS.md`, `next_loop/DECISIONS.md`, `next_loop/availability.csv`; update the paper incrementally via the generated tables/claims workflow and rebuild both PDFs (follow `NEW_LOOP.MD` paper, AI-use, and table-layout QA rules). Keep raw data uncommitted and commit/checkpoint code/docs/tests as needed.
6. **Finish:** run the relevant tests and checks, verify required outputs exist, then run exactly:
   ```bash
   uv run python -m next_loop.tasks complete T06_buildingsbench --summary "<one-line result>" --win yes
   # or --win no for tie/loss (headline Vangja arm does not strictly beat the strongest baseline)
   ```
   The `--win` flag defines the status-bar win count only from the pre-registered headline transfer arm's dataset-level median Relative MAE vs the strongest baseline. Do not call `block` unless a genuine essential blocker remains; do not start another dataset task; exit normally.

## Required outputs checked by `complete`
- `fixed_case_studies/buildingsbench/README.md`
- `fixed_case_studies/buildingsbench/PROTOCOL.md`
- `fixed_case_studies/buildingsbench/BAYESIAN_WORKFLOW.md`
- `src/vangja/datasets/buildingsbench.py`
- `tests/test_buildingsbench_dataset.py`
- `next_loop/results/buildingsbench/summary.json`

## Stop condition
Task is `done` only after the complete/checks pass; or `rejected` with a precise recorded reason (without fitting). Then exit so the driver can launch the next task in a fresh context.
