# Prompt — run an autonomous, task-based Vangja multi-dataset benchmark loop

You are starting **after the original Vangja research loop has finished**. Build and run a new, lightweight, autonomous benchmark loop for the long-context / short-target dataset pairs described in **`paired_time_series.md` in the root of this repository** (`/home/jovan/repos/vangja/paired_time_series.md`; if the invocation message names another path, use that file instead, and read any companion document it names).

Your job is to turn the report into a real, reproducible multi-dataset benchmark, **first think carefully about the modelling of every dataset and obtain explicit human approval of the pre-fit design proposals**, then evaluate the datasets **one by one as tasks** using those approved designs, decide which datasets pass the pre-registered suitability gate, fix/finish the paper, and leave a complete handoff. Use `paired_time_series.md` as the scientific/design source and this prompt as the operating contract where it makes decisions the report leaves open.

## Do not touch the finished loop

Leave the old loop's `.pi/state`, ledgers, worktrees, sealed bundles, gates, waivers, audit reseals, frozen study configs, external evidence bundles, and old research protocols **untouched and read-only**. Do not resume or add to its audit/DECIDE machinery, do not run its gates or create new frozen-audit cycles, and do not import its multi-agent review bureaucracy. The new loop lives in its own directories and uses simple state/checkpoint files. Do not modify or delete old `fixed_case_studies/` study folders; accepted new datasets get **new** folders under `fixed_case_studies/<dataset_id>/`. The paper is the one shared deliverable you update.

---

## Autonomy — read this first

**The loop is autonomous during the approved experimental phase, with exactly one mandatory human checkpoint: the pre-fit dataset design approval gate (Stage 0 below).** After the human approves the exact model-design documents, run the whole benchmark to completion without waiting for the human; there are no merge/review gates.

- Do not pause at the start to confirm the overall plan. Inspect the repository and `paired_time_series.md`, write the protocol and dataset model-design proposals, and then **stop before any experiment/fit** at the Stage 0 approval gate; wait for the human to approve the design documents.
- Make routine scientific, data-engineering, modelling, task-sequencing, reject/accept, status-bar, and paper-editing decisions yourself **after design approval**. When the report is ambiguous, choose the most conservative option consistent with its constraints; record the choice and reason in `next_loop/DECISIONS.md`; continue.
- Do not ask the human to choose datasets, configs, origins, units, samples, seeds, priors, baselines, output formats, table layouts, or whether to edit the paper, **except that the human must approve the pre-fit model-design proposals before any dataset is fit**.
- Work through the queued dataset **tasks sequentially** — one active dataset at a time — and continue through all feasible tasks after approval. Never stop after one dataset, one table, one commit, or one rejected download.
- Only interrupt the human otherwise for something genuinely essential that you cannot resolve from the report/repository/safe defaults: e.g. **every** remaining dataset requires a login/licence action only the human can perform, a destructive action outside the workspace, or a missing credential/access that blocks all remaining datasets. Ask at most once, with one consolidated blocker message and what you already completed; keep working on anything that is not blocked.
- Never wait for approval to download public data, create folders/loaders, fit models, update `paper/**`, or continue **after design approval**. If a dataset is blocked permanently (missing licence/login, broken source, insufficient units/origins, impractical size beyond the pre-registered local budget), record the exact reason and mark the task **rejected**; continue with the next task. Do not let one dataset stop the queue.
- A transient download error gets bounded retries/backoff or an official alternate mirror; if still unavailable, reject and move on. Do not wait on anything manually.
- Checkpoint every task so an interrupted process resumes; keep one job at a time on local CPU. Do **not** use HPC/GPU unless the human explicitly changes this later.
- Keep the loop lightweight: ordinary scripts, a local task queue, simple JSON/CSV/Markdown state, and plain progress reporting. Do **not** build a ledger/PR/gate/waiver/audit/reseal/approval machine.

---

## Work is done as tasks

Represent the work as a small, durable task queue under `next_loop/tasks/` (e.g. `next_loop/tasks.json` plus one Markdown brief per task). Each dataset is one self-contained task; there are also lightweight tasks for global protocol/config freeze, status-bar wiring, paper integration, and final QA.

- Each task records: id, dataset id (if any), objective, inputs, pre-registered acceptance criteria, outputs, status (`queued`, `active`, `done`, `rejected`, `blocked`), decision/reason, and checkpoint/evidence paths.
- The queue starts with `T00_protocol_freeze` (experimental protocol only, no model fitting), then `D01_design_proposals` (think about every dataset and write model-design proposals/prior justifications; **no experiments**), then the per-dataset evaluation tasks (`T01`…`T08`, all gated by `requires_design_approval`), then `T09_finalize_papers`.
- Execute **one dataset task at a time, sequentially** (dataset order below). Do not run two datasets concurrently. A dataset evaluation task moves through: `screen → accept/reject → fetch/freeze + loader + study folder → pre-register with approved design → Bayesian context workflow → run arms + baselines → report + status → paper update/verification → done`.
- Mark a task `done` only when its deliverables and verification exist; mark `rejected` only when the dataset is permanently not used (with the reason and counts recorded); `blocked` is only for a genuine global blocker. Update `next_loop/PROGRESS.md` and `next_loop/STATUS.json` immediately on every transition.
- If a process stops, resume the active task from its last checkpoint; completed tasks are immutable except for adding post-hoc errata via a new logged decision.
- Do not substitute the old loop's `.pi/state` ledger for this task queue. Do not use old gates or audits.

---

## Inputs and repository

Read carefully before acting:

- `paired_time_series.md` (repository root) — the research report and proposed benchmark plan. Its §1.3–§1.4 constraints, §3 candidate inventory/access notes, §4 descriptor method, §5 benchmark design, §6 audit mapping, and §8 risks are authoritative. Reuse its URLs/access notes; verify the live source/licence at fetch time. It is a report, not a ready-made data list, so the loop must implement the fetches/pairs itself.
- The finished repository: `AGENTS.md`, `README.md`, `src/vangja` (current API), `fixed_case_studies/` (smart-home/stocks are the development studies), `paper/`, `paper_build/`, `Makefile`, `tests/`, and docs/notebooks. Read the actual current API before coding; do not rely on old pseudocode.

### Initial dataset queue (frozen default)

The initial queue is the report's **eight Tier A datasets**, in feasibility order (easiest/highest-signal first):

1. **A2** — OPSD country electricity load; context = local NASA POWER temperature (exogenous) + peer-country arm/self arm where available.
2. **A7** — Melbourne pedestrian counts; context = local NASA POWER temperature + peer sensor.
3. **A5** — EPA AQS daily ozone (MDA8); context = local NASA POWER temperature + peer site.
4. **A4** — Eurostat NUTS3 weekly mortality; context = peer region (exogenous national aggregate only as a labelled control arm).
5. **A3** — Monash solar PV; context = NASA POWER irradiance (+ T2M where useful); positive control.
6. **A1** — BuildingsBench 200-building transfer subset (100 commercial + 100 residential); context = NASA POWER temperature at the **true/actual** location (beware the dummy CONUS `latlon` for non-CONUS datasets); use the frozen 200-building subset.
7. **A8** — Bike-share daily rides (Divvy/Citi Bike); context = NASA POWER city temperature; station-level if practical, otherwise a deterministic pre-registered station/system sample.
8. **A6** — CAMELS streamflow; context = peer basin; heavy download — use only if practical within the local budget, otherwise reject/defer with the exact reason.

- The loop may decide a dataset is **not okay to use** using the fit-free suitability gate below. Do not reject a dataset merely because Vangja later loses; that is a result, not a rejection. Do not shop for replacements after seeing Vangja outcomes.
- If a Tier A dataset fails the fit-free gate or is too heavy, record it as `rejected` (or `deferred` only if you commit to returning within this run; otherwise count it as rejected) and continue. You may promote a pre-registered Tier B replacement **only before any Vangja fit on it** (e.g. B1 tourism, B2 hospital, B4 Dominick with positive targets only); record the decision and update `total` before running. Optional B datasets are not silently added to inflate a win count. Monthly/weekly datasets are reported separately from the daily primary.
- For giant panels (e.g. bike-share/CAMELS/BuildingsBench), a deterministic pre-registered subsample chosen **before any Vangja fit** and recorded with sampling rule/hash is acceptable; the full panel is not required if local budget is exceeded. Prioritize finishing every feasible dataset over exhaustively running one.

---

## Fixed design decisions (do not ask; override only with a logged, fit-free reason)

1. **Model definition:** univariate Vangja only; no exogenous regressors. **Do not freeze a generic model config before Stage 0 design approval.** Each dataset's proposed model components, context model, target model, and priors must be written and justified from domain knowledge in `next_loop/design/<slug>_DESIGN.md`; after human approval, freeze the approved configs per dataset/frequency before the first target fit of that dataset. Use `scaler="maxabs"`, `scale_mode="individual"` for the benchmark; do not use `minmax` for confirmation results (if comparing smart-home, label that its old results used different scaling).
2. **Headline transfer arm:** seasonality-only `prior_from_idata` on Fourier components (context posterior → target priors), with the target model components including any justified sign/scale constant (e.g. `UniformConstant` multiplied with the annual component when the known domain relationship is anti-phase/uncertain). Keep `vangja_transfer_trend` as a separate arm, never pooled into the headline. Keep the context and target component prefix/order compatible; verify transfer keys (`fs_i - beta`), shapes, and `t_scale_params` with a fit-free/transfer-sanity check before the full grid. Do not use the removed `tune()` API; use `fit(..., idata=context.trace)` on a fresh target model.
3. **No development origin for hyperparameter tuning.** **Decision: not needed and not used.** Do not reserve one origin of a confirmation dataset to pick hyperparameters. Model structure/priors are proposed and justified from domain knowledge + report/old development evidence in Stage 0, approved by the human, and frozen before target fits; context-only Bayesian workflow checks justify priors without target outcomes. All dataset origins are held-out confirmation origins. No per-dataset grid search, no model/config changes after approval or after seeing target results; any post-approval change requires explicit human approval of a design amendment and is recorded.
4. **Multiple origins:** every retained unit must have **at least two non-overlapping usable forecast origins** (prefer four quarterly origins for daily T1 horizons; weekly/monthly use the equivalent report horizons). Aim for multiple origins per dataset; a dataset with fewer than two usable origins after the pre-registered rules is rejected (or units failing this are dropped and counted). Horizon defaults: daily T1 = 91 days, T2 = 365 days where data support it; weekly 13/52 weeks; monthly 12/24 months. Origins must be spaced so test windows do not overlap; report the number of origins per unit/dataset.
5. **No test-horizon selection/leakage:** context ends at the origin (never future context); target history only up to the origin; no cross-split interpolation/scaling; calendar alignment correct; context never scored as a target and never enters target aggregates. Ensure dates/coverage/missingness are handled per the report (e.g. trading days vs calendar days; local calendar aggregation; no silent drops).
6. **Human gates:** exactly one mandatory pre-fit human gate — approval of the Stage 0 model-design documents. No merge/review/approval gates for routine downstream work after design approval; complete the work and record decisions. If a commit/branch is used, keep the loop self-managed; the user need not review each dataset after design approval.
7. **Access:** no Kaggle/login/registration-gated sources by default; use direct public archives/APIs first. Verify licence/terms; if access/licence cannot be verified, reject and log. Never commit raw data or secrets; hash every downloaded/derived input with source URL/path, retrieval time, version/licence note and SHA-256.
8. **Compute:** local CPU, one job at a time, no HPC/GPU. Set a practical wall-clock budget per dataset/first pass at the start and record it; checkpoint/resume.

---

## Stage 0 — mandatory pre-fit thinking and human design-approval gate (NO EXPERIMENTS)

**Before running any experiment, fit, baseline forecast, or target evaluation, the loop must think about each dataset like a domain scientist and write an explicit modelling proposal and prior justification.** A generic model sketch copied across datasets is not acceptable. The human will inspect the design MDs and approve or revise them; **no experiments are allowed until the exact design files are approved**.

For every queued dataset, write `next_loop/design/<slug>_DESIGN.md` (and consolidate them in `next_loop/design/DESIGN_SUMMARY.md`) covering at minimum:

1. **Domain mechanism (common sense first).** What real-world process generates the target? How does the long context physically/behaviourally relate to it? What sign/phase should the annual/weekly relationship have? State known facts about heating/cooling, sunlight, weather, commuting, school/work calendars, holidays, hydrology/snowmelt, mortality seasonality, regulation, growth/decline, sensor changes, etc. Example: in smart-home electricity, colder outside → more heating → more electricity used; temperature peaks in summer while heating load peaks in winter, so the temperature and load annual profiles are **anti-phase** and the target model needs a sign-flipping `UniformConstant` on the yearly Fourier component. Do not blindly omit such a component because a generic sketch lacks it.
2. **Data frequency/transformation/units.** Raw source frequency vs modelled daily/weekly/monthly frequency; aggregation/calendar-local-day rules; any pre-registered transformation (e.g. log1p for skewed positive flow) and whether it applies to contexts/targets/baselines; expected zeros/near-zero values; horizon and multiple origins per report; context and target date alignment.
3. **Exact component decisions with justification:**
   - **Long context model vs short target model** separately: what is the long series (range, frequency, expected structure) and what is the short series (91 days/13 weeks/…, limited seasonal coverage)? Why context/target components share a compatible prefix/order for `prior_from_idata` while differing where needed.
   - **Trend:** `FlatTrend` vs `LinearTrend`; if `LinearTrend`, number of changepoints, `delta_side`, slope/intercept/changepoint priors and pooling; why that is identifiable on the short target window and context (do not default to `FlatTrend` or 25 changepoints unthinkingly).
   - **Seasonalities:** periods (annual 365.25 days/52 weeks, weekly 7 days, etc.), Fourier orders, whether each component is transferred or target-only, and whether the annual/weekly terms are physically/behaviourally plausible.
   - **Additive vs multiplicative:** `+` additive vs `**`/`*` multiplicative structure; justify from the domain (e.g. absolute load/counts vs proportional seasonal amplitude, positivity, heteroskedasticity).
   - **Sign/scale constants:** whether to include `UniformConstant` (or another constant component), where it multiplies (e.g. annual Fourier), its bounds (e.g. `[-1,1]` to allow sign flip, `[0,c]` to constrain positive amplitude), pooling, and why. If a known phenomenon implies anti-phase or uncertain sign, explicitly include sign handling; if the sign is known positive (e.g. irradiance → solar output, temperature → outdoor activity), justify either a positive-bounded scale constant or omitting sign flip.
   - **Pooling** for context and target components (complete/partial/individual, shrinkage strength), including what units/groups exist and why borrowing strength makes sense.
   - **Noise/observation model** and any model structure needed for zeros/outliers/regime exclusions (e.g. COVID, 2020) stated pre-fit.
4. **Priors — justified, not copied or guessed:** give the exact prior family and scale for every fitted parameter in `maxabs`-individual scaled units (context intercept/slope/changepoints, Fourier coefficients and pooling scales, UniformConstant bounds/pooling, noise), explain the domain/scaled-range rationale, and state the prior-predictive/sensitivity/convergence checks that will validate them on context data only. Do not claim a prior was “chosen by the Bayesian workflow” if it was merely copied; either justify it from domain/scale reasoning and validate it, or propose a principled context-only procedure. No target-outcome tuning; no development origin.
5. **Known risks/expected failure modes and fit-free checks:** what could go wrong (wrong sign/phase, over-parameterised annual harmonics for 91 days, trend extrapolation, COVID/regime breaks, missingness, unit heterogeneity, etc.), what fit-free suitability checks/descriptors will be computed (allowed calculations that do not use target outcomes), and what expected result would be scientifically plausible (without peeking at test results).
6. **Disagreement/approval flags:** explicitly list uncertain choices the human may want to change; no experiment may be run to resolve them before approval.

**Rules for Stage 0:**

- **No experiments are allowed in Stage 0.** Do not fit any Vangja context or target model, do not run baselines/forecast evaluations, do not inspect target-horizon outcomes, and do not call the evaluation pipeline. Lightweight fit-free metadata/coverage/descriptor calculations are allowed only to support suitability/feasibility, not to select models or tune priors; domain reasoning must come first and be recorded independently of any numbers.
- Do not use target outcomes to pick components/priors, and do not post-hoc rationalise a generic inherited choice. If a known mechanism (e.g. anti-phase heating vs temperature) requires a component such as `UniformConstant`, propose it before fitting.
- Write all design MDs and `next_loop/design/DESIGN_SUMMARY.md`, then **stop and wait for the human**. The driver enforces this: evaluation tasks carry `requires_design_approval` and the driver will refuse to claim them until the human approves the exact design-file hashes with `uv run python -m next_loop.design approve --note "..."` (or the human tells the operator to approve). If a design file is edited after approval, approval is invalidated and no experiment may start until re-approved.
- The status counts remain dataset counts; design documents are the review artifact. No dataset is discarded merely because an unapproved/badly designed model lost; fix the design through the approval process before wasting a confirmation run.

---

## Dataset suitability gate — the loop decides which datasets are acceptable

Before **any Vangja fit** on a new dataset, evaluate the task against the report and a pre-registered fit-free gate. Record every decision in `next_loop/DECISIONS.md`, `next_loop/availability.csv`, and `next_loop/rejections.csv`/the task file. Do not use any target-outcome information here.

Accept a dataset only if all hold (record thresholds in the protocol before use):

1. **Access and licence provenance:** public, direct download/API path is reproducible; licence/terms allow research use and redistribution constraints are understood; URL/version/retrieval date and hash recorded. (A failed/ambiguous licence = reject; no silent use.)
2. **Pair semantics:** a genuinely long context series (usually **≥5 calendar years**, prefer ≥10; annual Fourier shape identifiable) exists up to the target cutoff, local/phase-compatible with the target; target is short (91 days daily / 13 weeks / 24–36 months monthly) and not the context itself; univariate and calendar-anchored. Aggregate contexts that mechanically contain the target are controls only, never the headline. Context and target must be available at the origin; no future context.
3. **Sufficient units and multiple origins:** after pre-registered completeness rules (default ≥80% date coverage in the analysis window; no imputation across splits; valid target observations for train/horizon), **≥30 eligible target units** remain per dataset, and each retained unit has **≥2 non-overlapping usable origins**. Aim for 4 quarterly origins for daily T1; report actual counts. Drop/reject units failing rules and count them; no silent drops. If <30 units or <2 origins per retained unit/dataset → reject or defer with reason.
4. **Observable structure/headroom (fit-free):** compute the report's §4.2 model-free descriptors from long history/training only: annual/weekly/trend R², oracle gap, context–target seasonal similarity, coverage/zero fraction/mean/sd/trend. Report them; use them only through a pre-registered rule, never Vangja outcomes. Reject on structural non-identifiability/no seasonality only if the pre-registered rule says so; record the descriptor table even for negative/weak datasets. Do **not** reject simply because you expect Vangja to lose — negative results are part of the benchmark.
5. **Practicality:** the source can be fetched/derived within the local storage/time budget; if not, reject as `deferred/too-heavy` with exact reason and continue. Do not pause for a human to decide about a heavy dataset.

**Accepted** means: create the loader + `fixed_case_studies/<dataset_id>/` + task artifacts and proceed to the full evaluation. **Rejected** means: no Vangja fit is performed; record exact reason, counts, URL/hash if fetched, and move to the next dataset.

---

## Per-dataset task workflow (complete every accepted dataset end-to-end)

### 1. Screen and freeze the dataset task

- Write `next_loop/tasks/<task_id>.md` with objective/scope/acceptance criteria; update `next_loop/tasks.json` to `active`.
- Apply the suitability gate above; record the accept/reject decision and evidence. If rejected, write the rejection record, update `PROGRESS.md`/`STATUS.json`, set task `rejected`, and immediately start the next task.
- If accepted, write/freeze `fixed_case_studies/<dataset_id>/PROTOCOL.md` (and `config.py`/protocol JSON) **before fitting**: source URL(s)/version/licence/hash, target/context definitions, unit eligibility/coverage/drop rules, pairing rule, origins/dates, horizons, scaling, model arms/global config, baselines, seeds, inference method, metric definitions, failure/drop accounting, and expected unit/origin counts. No protocol changes after seeing Vangja target results; log any unavoidable bug-fix incident and rerun affected cells from frozen inputs.

### 2. Add the in-repo downloader/loader and the study folder

For **each accepted dataset**, make both of these permanent, tested parts of the repo:

**A. Vangja dataset loader/downloader code:** add `src/vangja/datasets/<dataset_id>.py` (and export it from `src/vangja/datasets/__init__.py` if that is the repo's public pattern) with:
- a public function to acquire/download the source (or documented fetch routine) into a gitignored local cache, with deterministic URL/path, cache layout, optional offline cache reuse, SHA-256 verification/sidecar, and provenance metadata (source URL, retrieval time, licence/access note, row/unit counts, date range);
- deterministic parsing/aggregation/preparation helpers (local calendar aggregation, minute/hour→daily rules, missingness/coverage, deterministic subsampling/pairing) with no test leakage and no network in offline tests;
- offline unit tests (`tests/test_<dataset_id>_dataset.py`) with small committed synthetic/fixture data or mocked HTTP; never commit raw data dumps;
- a docstring/README/API docs entry matching the repo's dataset module conventions.

**B. Accepted-dataset study folder:** create `fixed_case_studies/<dataset_id>/` with the same rigor as `fixed_case_studies/smart_home/` and `fixed_case_studies/stocks/`:
- `README.md` (what the dataset is, provenance/licence, pair/context construction, units/origins, results, failures, limitations, how to reproduce);
- frozen dataset `config.py`/protocol/paired schema and a small staged pipeline (e.g. `01_fetch_data.py`, `02_prepare_pairs.py`, `03_context_workflow.py`, `04_run_targets.py`, `05_run_baselines.py`, `06_report.py`, or equivalent clear modules) with runnable commands;
- tests for fetch/parse/pairing/leakage guards/metrics/status; use the repo's test tooling; smoke run on small/synthetic data before the full dataset;
- all artifacts/checkpoints/manifests/results under `fixed_case_studies/<dataset_id>/` or `next_loop/results/<dataset_id>/` (never raw data; hashes/manifests committed or kept in artifact bundles; raw data in cache with SHA-256).

### 3. Bayesian workflow for the long context series (mandatory before target transfer)

For each accepted dataset, do and document a real **Bayesian workflow for the large context series from which the target posterior is transferred** — not just a default fit. Write `fixed_case_studies/<dataset_id>/BAYESIAN_WORKFLOW.md` plus artifact logs under `next_loop/results/<dataset_id>/bayesian_workflow/` (and use the repository's `bayesian-workflow` skill/notebook guidance where relevant; adapt to this benchmark, no old bureaucracy):

- **Model and prior plan:** list every context-model parameter/component (intercept/level, slope/changepoints if any, yearly/weekly Fourier coefficients and partial-pooling scales, constants/noise) and its prior family/scale in **scaled maxabs-individual units**, with a domain/scale justification and the corresponding manuscript/code formula. Use the report's component design (e.g. `FlatTrend`/`LinearTrend` + shared annual Fourier prefix; weekly only on targets where applicable). Do not invent per-dataset hyperparameter tuning from target outcomes; priors must be justified by domain/range/context training evidence/prior predictive checks.
- **Prior predictive checks:** simulate prior predictive draws (e.g. ≥1,000) and verify the implied context forecast/seasonal amplitude/baseline is plausible for the observed context scale/range and not absurdly wide/narrow; record coverage/summary numbers and plots. Use context training data only, never target test windows.
- **Context posterior sampling and diagnostics:** fit context posteriors with **NUTS (`nutpie` on CPU)** (posterior draws are required for `prior_from_idata`), recording random seed, chains/draws/tuning, `target_accept`, runtime, R-hat/ESS/divergences/BFMI/tree-depth/energy diagnostics. Require convergence before transfer (target the repo's thresholds: R-hat ≲1.01, ESS ≳400 bulk/tail, 0 divergences, BFMI >0.3, no saturated tree depth; record exact thresholds). If a fit fails diagnostics, repair/reparameterize/run longer and record; only use a clearly labelled VI/ADVI fallback if unavoidable, with explicit convergence/covariance limitations and no covariance-preservation claim. Never silently transfer from an unconverged/mean-field fit.
- **Prior justification/sensitivity:** on a pre-selected representative context cluster × origin (context-only, before target evaluation), run a documented prior-scale sensitivity (e.g. baseline vs 0.5×/2× prior scale for the key seasonal/trend scales) and report whether the context posterior/seasonal shape is stable; use this to justify the chosen priors and record it in `BAYESIAN_WORKFLOW.md`. No target results may drive prior choice; if genuinely necessary, changes are made using context-only evidence and logged before target fits.
- **Posterior predictive/context check and transfer sanity:** run a posterior predictive/coverage/CRPS check on context-only held-out blocks where feasible; verify component prefix/order matching, `prior_from_idata` draw shapes, `t_scale_params` consistency, and that the context prior actually transfers the intended seasonal coefficients (not mis-indexed). Record covariance/uncertainty caveats honestly; posterior covariance claims require NUTS draws and the relevant diagnostic/transfer comparison.

### 4. Evaluate Vangja arms and all baselines on identical units/origins

Freeze the global config before target fits; run local CPU, checkpoint per unit/origin/cell, record all failures/exclusions/time. Use **identical target histories, origins, future dates, scaling and scored observations** for every arm/baseline.

**Mandatory baselines (the union of the smart-home and stocks study baselines, adapted to the dataset's seasonal period `p`):**

- `persistence` — last training value; the Relative-MAE denominator / first baseline;
- `drift` — random walk with drift;
- `seasonal_naive` — same seasonal phase at period `p` (7 daily, 52 weekly, 12 monthly where data support);
- `seasonal_naive_mean` — mean over seasonal phase/history;
- `rolling_mean` — short rolling means matching the smart-home/stocks convention mapped to the dataset frequency (e.g. daily 7 and 30 calendar days, or trading-day 5 and 20; weekly 4 and 13; monthly 3 and 12; record the exact windows in the protocol);
- `global_mean`;
- `arima_111` — ARIMA(1,1,1);
- `arima_211` — ARIMA(2,1,1) (include where smart-home used it);
- `arima_best` — auto/AIC-selected from the pre-registered small candidate set (including seasonal templates; fixed search budget, no test selection);
- `hw_aa` — Holt–Winters additive trend/additive seasonality;
- `hw_am` — Holt–Winters multiplicative seasonality (where positive data allow; record failures/fallbacks);
- `hw_da` — Holt–Winters damped trend;
- `seasonal_index_baseline` — the report's model-free context-shape plug-in competitor (context annual profile + target amplitude/level/trend), included where feasible;
- **official** Prophet/TimeSeers **only** if the real package is genuinely installed and configured; otherwise record `unavailable`. Never fit Vangja and label it Prophet/TimeSeers. The classical baselines above must not be replaced by Vangja arms.

Every baseline must record fit failures and fallbacks (e.g. fallback to persistence) in rows/manifests and counts — no silent replacement/drops. Use the repo's shared helpers where appropriate, but do not alter old frozen study bundles. Add the report's context-type/control arms where data permit: exogenous `X`, peer `P`, aggregate `A` (labelled control; never headline), phase-shifted/permuted null `N`, temporal-self `S` (upper bound, not cross-series transfer), and the transfer×context-group/hierarchy control on at least one dataset. Include `vangja_notransfer` with the same pooling/components as the transfer arm (primary contrast), `vangja_target_only`, `vangja_transfer` (headline seasonality-only), `vangja_transfer_trend` (reported separately), `vangja_context_group`, and `vangja_oracle` (full target history upper bound, not a competing baseline). Use `prior_from_idata` with the shared prefix; if the context posterior is VI-only, disclose and limit covariance claims.

**Metrics and accounting:**

- Primary metric: per-unit×origin **Relative MAE vs persistence** using the existing epsilon rule (`persistence MAE < 1e-3` on scaled target excluded and counted); report MAE/RMSE/MASE (and CRPS/coverage/PIT where posterior draws exist, at least on a NUTS subsample/finalists; otherwise state point-only explicitly).
- Aggregate unit effects then dataset-level medians, preserving equal dataset weight (the benchmark primary is the median of dataset medians; also report unit-pooled/win rates and paired differences/bootstrap descriptively; no pooled Diebold–Mariano). Report context excluded from all target aggregates by assertion.
- Record availability, exclusions, failed fits, fallbacks, runtimes, seeds, env/versions, config and data hashes in manifests. Report negative and mixed results plainly; do not overclaim significance from few/overlapping origins. Separate natural-short vs truncated target regimes where identifiable.

### 5. Per-dataset reporting, status update, and checkpoint

Write `fixed_case_studies/<dataset_id>/README.md` (plus machine-readable summary CSV/JSON and result manifests) covering: dataset provenance/licence, pair construction, unit/origin counts, descriptor table, priors/Bayesian-workflow summary/diagnostics, arms/baselines, win/loss/negative transfer, failures/exclusions, runtimes, reproduction commands, limitations. Update `next_loop/PROGRESS.md` and `next_loop/STATUS.json` immediately. Mark task `done` only after loader/tests/artifacts/report/paper wiring/verification pass. Then start the next queued task — do not wait.

---

## Status bar in pi (required)

The human wants a simple live status bar in pi showing dataset counts and Vangja wins. Implement and verify it as part of the new loop:

- Maintain **`next_loop/STATUS.json`** atomically (write temp+rename) with at least:

```json
{
  "schema": "vangja-next-status/1",
  "total": 8,
  "done": 0,
  "rejected": 0,
  "left": 8,
  "vangja_wins": 0,
  "active": null,
  "datasets": [],
  "updated_at": "ISO-8601"
}
```

Define counts precisely: `done` = accepted datasets fully evaluated and reported (even if Vangja lost); `rejected` = datasets permanently not accepted/evaluated (failed suitability, access/licence, too-heavy/deferred, etc. — each has a logged reason); `left = total - done - rejected` (includes queued and active; assert non-negative and sum consistency). `vangja_wins` = count among `done` datasets where the pre-registered **headline Vangja transfer arm** has a strictly lower dataset-level median Relative MAE than the strongest baseline (including persistence) on the identical eligible units/origins; record per-dataset `win` flag and report wins separately if a secondary Vangja arm wins. Update the file at every task transition and report.

- Add a small project-local TUI extension, e.g. **`.pi/extensions/dataset-status/index.ts`** (do not edit old loop state or old status logic; new extension folder is fine and auto-discovered by pi from `.pi/extensions/`), that reads `next_loop/STATUS.json` and sets the pi status line with **exactly**:

`DATASETS done=<done>/<total> · wins=<vangja_wins> · rejected=<rejected> · left=<left>`

Use a distinct status key (e.g. `"datasets"`) and optionally a small widget showing active/queued dataset names. Refresh on `session_start`, `agent_end`, `agent_settled`, and `tool_execution_end` (after status/task writes). Handle missing/invalid STATUS.json gracefully. Verify the helper/extension loads and the status line is rendered/refreshed; document the exact display in `next_loop/README.md`. The final status must reflect final counts.

---

## Paper: consider it stale; rewrite/reframe and report all new datasets

The existing manuscripts (`paper/main/paper.tex`, `paper/jss/paper.tex`) are **stale**: the old paper is based on smart-home development evidence and the stocks negative result, and must be updated rather than left as-is or merely append one small table. The new benchmark is the paper's main external evidence.

### Required framing

Frame the studies exactly in this spirit:

- **Smart home = development dataset:** we developed/designed Vangja on the smart-home data (labelled development/retrospective; no confirmation claim).
- **New multi-dataset benchmark = test of the idea:** we tested Vangja externally on a diverse set of public datasets (the accepted datasets from this loop, with all their contracts) to see whether the transfer idea works and when; report positive, mixed and negative results honestly.
- **Stocks = exploratory/just-for-fun boundary case with a negative result, as expected:** we also ran stocks for fun/exploration and got a negative result (expected because annual seasonality/trend structure is weak and the model lacks autoregressive/covariate terms); do not hide it or spin it as a win. It can be a boundary appendix/explanatory example, not the main validation.
- Do not claim “Vangja wins everywhere” or significance from small/overlapping origins. Every claim must match the evidence; “when does transfer work” (context-type similarity/descriptors, negative transfer) is the scientific framing, not a leaderboard.

### What must be reported for every accepted dataset

Give the new datasets the **same bar as smart-home and stocks** — not just a single leaderboard row. Across `paper/main` and `paper/jss` as appropriate, include:

- dataset characteristics/provenance table (domain, context/target, units, years, origins, horizons, licence/hash/retrieval, coverage/drop counts); report rejected/deferred/attempted datasets and reasons (no silent omissions);
- protocols/protocol summary and frozen config/scaling; development vs confirmation distinction; no test-origin selection; no context leakage;
- Bayesian workflow/prior justification summary and convergence/diagnostic outcomes; posterior/uncertainty coverage or explicit point-only limitations; seeds/reproducibility;
- model arms and all baselines (including official-vs-fake labelling), metric definitions (Relative MAE vs persistence epsilon rule, MAE/RMSE/MASE, CRPS/coverage where available), exclusions/failures/fallbacks, per-dataset results and paired/bootstrap summaries; negative/mixed results and negative-transfer rates;
- context-type ablation (`X/P/A/N/S`), descriptor/context-similarity analysis where computed, and the frozen-config/no-leakage limitations;
- artifact manifests/commands and claims traceability for every printed number. Preserve the valid old smart-home/stocks findings/claims, but update/reframe any that conflict with the new framing honestly (record in `DECISIONS.md` rather than silently changing).

### AI-use statement (mandatory wording policy)

When writing or revising the AI-use statement/acknowledgment in `paper/main/paper.tex` and `paper/jss/paper.tex`, state explicitly that **AI/LLM tools were used only to run the experiments (the methodology / experimental execution pipeline)**, and that **the key ideas behind Vangja and transfer learning in the Bayesian setting are human-made (the human authors' contributions)**. Do not state or imply that AI originated the method, the Bayesian transfer-learning idea, or the scientific contribution. Keep the statement consistent in both manuscripts; human authors remain responsible for the final submission and verification.

### Numbers, claims, and paper build

- Follow the current repository's actual paper workflow: `paper_build/build.py` / `paper_build/build.py --check` (or current generator), `paper/claims_check.py` / `paper/CLAIMS.json`, and `make -C paper all` / `make verify`; read `paper/README.md` and `Makefile` before editing. Do not rely on old commands if the repo has moved.
- Back up the local-only `paper/**` before major edits (e.g. `next_loop/paper_backups/<timestamp>/`, not committed/tracked). `paper/**` is local-only and must not be committed/tracked; never commit raw data.
- Extend the generator/claims data so new tables/rows/prose numbers are generated, not hand-typed; every decimal/new number must have a claims entry pointing to an artifact/manifest path + SHA (plus existing provenance rules). Never invent or manually copy numbers into generated tables.
- `paper/jss/paper.tex` is hash-linked to `examples/jss/BLOCKS.json` and the JSS example/package manifests: after editing it, regenerate the registry with `uv run python examples/jss/verify_examples.py --paper paper/jss/paper.tex --write-registry` and refresh the related `examples/jss/` and `fixed_case_studies/jss_paper/` manifests/tests via their documented build commands so `make verify` and the JSS tests stay green; update the AI-use statement in both manuscripts per the policy above.
- Rebuild both manuscripts and PDFs after each paper update; keep the claims check and `make verify` green; no DRAFT banners; remove stale claims/tables about scope.

### Table/layout quality (mandatory, visibly clean)

The paper must look good; tables must not be cramped, clipped or overflowing:

- Prefer readable generated tables: main summary table + per-dataset/appendix tables for details rather than one giant table; use `booktabs`, sensible column headers, `tabularx`/width controls, `\small`/`\footnotesize` only where needed, landscape if necessary, clear captions/notes. No tiny unreadable multi-page wall of all baselines × all datasets; split by domain/regime or move full tables to appendix and keep main text readable.
- Run LaTeX builds and check logs for **new** overfull `\hbox`/`\vbox` warnings, missing/duplicated captions/references, page-number overflow, or tables wider than `\textwidth`. Fix layout until clean (document any genuinely pre-existing warnings separately).
- **Visually inspect** every page with new/changed tables: render the PDF to PNGs (e.g. `pdftoppm -png -r 120`) and use image viewing/read checks (or equivalent) to verify the tables fit on the page, columns are readable, no text runs off the margin/overlaps, headers aren't broken, and captions are present. Record the commands, page numbers inspected, and outcome in `next_loop/TABLE_QA.md` / the task report. Fix and recompile until clean.
- Ensure the final PDFs compile with `make -C paper all` after the final edits; report page counts, hashes, and pass/fail checks.

Update the papers **incrementally after each dataset's evidence is verified** (or at minimum keep them current after each accepted dataset), and do a final full rewrite/QA pass after the queue finishes so the final paper integrates all results coherently rather than as disconnected addenda. Never wait for approval to edit `paper/**`.

---

## Suggested project and evidence layout

Use a self-contained lightweight tree, adapting as needed:

```
next_loop/
  README.md
  PROGRESS.md
  DECISIONS.md
  STATUS.json
  tasks.json
  tasks/<task_id>.md
  protocol/
    PROTOCOL.md              # global pre-registered benchmark protocol/config/decision log
    FROZEN_CONFIG.md         # frozen config + rationale per frequency
    datasets.csv             # queue + accepted/rejected + URLs/hashes/counts
  availability.csv
  rejections.csv
  results/<dataset_id>/      # checkpoints, summaries, manifests, Bayesian workflow logs
  reports/<dataset_id>.md
  paper_backups/<timestamp>/  # local-only, uncommitted
  tests/                     # lightweight loop/status/paper-wiring tests
  paper_QA.md / TABLE_QA.md

fixed_case_studies/<dataset_id>/
  README.md
  PROTOCOL.md
  config.py / config.json
  01_fetch_data.py
  02_prepare_pairs.py
  03_context_workflow.py
  04_run_targets.py
  05_run_baselines.py
  06_report.py
  ... (tests, results/manifests, reproducibility commands)

src/vangja/datasets/<dataset_id>.py    # downloader/loader, exported as appropriate
tests/test_<dataset_id>_dataset.py     # offline loader/parser/pairing tests
.pi/extensions/dataset-status/index.ts # pi status-bar extension (new folder)
```

Reuse Vangja and small helpers from the finished repo where useful (e.g. shared metrics/baselines procedural code) without importing the old loop's frozen study structure or governance machinery. Add your own unit tests for loaders, parser/aggregation, split/origin/leakage guards, metrics/accounting, status counts, and paper number wiring; if old shared helpers have known bugs, fix them in new code/tests or document, do not copy known-bad logic.

## Definition of done

The loop is done only when:

1. Every task in the frozen queue has been finalized: each dataset is either **done** (accepted, fully evaluated, reported, loaders/study folder/tests/artifacts present) or **rejected/deferred** with exact reason/counts; no silent omissions; `next_loop/STATUS.json` has `left = total - done - rejected` consistent, final counts (including `vangja_wins`), and the pi status line shows them.
2. Every accepted dataset has its repo downloader/loader (`src/vangja/datasets/...` + tests), its `fixed_case_studies/<dataset_id>/` folder/protocol/README/scripts, frozen inputs/hashes/manifests, Bayesian workflow documentation and diagnostics, all required baseline results/failures, and a per-dataset report; artifacts are checkpointed/resumable and reproducible.
3. The paper is rewritten/reframed as above with all accepted datasets reported at the same standard as smart-home/stocks, honest negative/mixed results, stocks framed as the exploratory/ just-for-fun negative case and smart home as development; both manuscripts/PDFs regenerate cleanly, claims and `make verify` pass, table layout visually verified and documented.
4. `next_loop/PROGRESS.md` and `next_loop/TABLE_QA.md`/final handoff list every dataset attempted, accepted/done, rejected/deferred, win/loss counts, key results (including where Vangja lost), failures/limitations, commands/artifact hashes, and any remaining residual limitations.

If you truly cannot finish because all remaining work needs the human, send **one consolidated blocker message** naming only the essential blockers and listing everything already completed. Otherwise keep going autonomously until the definition of done is met.
