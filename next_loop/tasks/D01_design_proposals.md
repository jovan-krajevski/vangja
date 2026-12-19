# Task D01_design_proposals — think about every dataset, write model/prior proposals, NO EXPERIMENTS

Read `NEW_LOOP.MD` (especially **Stage 0**), `paired_time_series.md`, and the existing Vangja component/API docs. **This is a thinking-and-writing task only. Do NOT fit Vangja, do NOT run baselines/forecasts, do NOT inspect target-horizon outcomes, and do NOT start any dataset evaluation.** The human will inspect your design MDs and must explicitly approve them before any experiment.

## Deliverable
Write one Markdown design document per queued dataset:
- `next_loop/design/opsd_load_DESIGN.md`
- `next_loop/design/melbourne_pedestrian_DESIGN.md`
- `next_loop/design/epa_ozone_DESIGN.md`
- `next_loop/design/eurostat_mortality_DESIGN.md`
- `next_loop/design/monash_solar_DESIGN.md`
- `next_loop/design/buildingsbench_DESIGN.md`
- `next_loop/design/bike_share_DESIGN.md`
- `next_loop/design/camels_streamflow_DESIGN.md`

plus shared `next_loop/design/DESIGN_COMMON.md` (common scaled priors/validation rules) and `next_loop/design/DESIGN_SUMMARY.md` with a compact comparison table and a list of open questions/uncertain choices for the human.

## Required content for EACH dataset design (common sense first, no outcome peeking)
1. **Domain mechanism and expected relationship.** Explain the known real-world process in plain English before any data-driven calculation: heating/cooling electricity vs temperature, sunlight/irradiance vs solar output, outdoor activity vs temperature, winter mortality/ageing, snowmelt/rainfall vs streamflow, ozone photochemistry vs heat/sunlight, building HVAC/occupancy, commuting/weekends, etc. State the expected **sign/phase** of the annual/weekly context–target relationship (e.g. colder weather → more heating → electricity load peaks in winter while temperature peaks in summer = **anti-phase**, requiring a sign-flipping `UniformConstant`; irradiance → solar output = in-phase positive). If the sign varies by unit/climate/building type, say so and propose how the model handles both signs. Do not just look at data and copy a generic model.
2. **Data frequency and treatment.** Raw vs modelled frequency (hourly→local calendar daily, weekly aggregation, etc.), units, local time/calendar alignment, zeros/skewness/log transform if justified, expected trends/regime breaks, target/context histories, horizon and multiple origins. This can reference the report and public docs; no target-horizon outcomes.
3. **Context model vs target model — exact component decisions, each justified:**
   - what the long context series is and its model (long series: pooling, trend/flat, seasonality, constants, noise, transformation);
   - what the short target series is and its model (short history, multi-unit pooling vs per-series; trend choice; seasonalities; constants; transformation);
   - **FlatTrend vs LinearTrend** and, if linear, **number of changepoints, delta_side, slope/intercept/changepoint priors and pooling**; why this matches the domain and is identifiable over 91 days/13 weeks/etc. Do not default to FlatTrend or 25 changepoints without thinking;
   - **seasonalities:** periods and Fourier orders (annual 365.25 days / 52 weeks, weekly 7 days, etc.), which components transfer via `prior_from_idata`, which target-only, and why;
   - **additive vs multiplicative** (`+` vs `**`/`*`) with domain justification (absolute vs proportional seasonality, positivity, heteroskedasticity);
   - **sign/scale constants:** whether/how to use `UniformConstant` (or other constant component), placement relative to annual Fourier, bounds/pooling, sign-flip vs positive-amplitude constraint; explicitly explain OPSD/smart-home anti-phase reasoning and similar sign reasoning for each other dataset. If sign is known positive (solar irradiance, outdoor activity), justify positive bound or omission; if anti-phase/uncertain (heating load, building HVAC), include sign flip;
   - **pooling** (complete/partial/individual, shrinkage strength) for each component and what groups exist; why it is sensible;
   - **noise model, outliers/regime exclusions, zero/transform handling**, and known risks.
4. **Priors — justified, not copied or guessed:** provide an exact prior table for the context and target parameters in `maxabs`-individual scaled units (intercept/level mean & sd, slope/changepoint priors if any, Fourier coefficient mean & beta_sd, partial-pooling heterogeneity scale & shrinkage, UniformConstant bounds/pooling, noise HalfNormal sigma, etc.). Explain each choice from known scale/range/domain and prior predictive reasoning; avoid meaningless copy-paste values (e.g. absurdly narrow intercept or overly wide beta_sd). State the planned context-only prior predictive checks, prior-scale sensitivity, NUTS convergence diagnostics, and how they will validate—not tune on target outcomes—the priors. If a prior is merely a reasonable weak default, say that honestly and state the planned check.
5. **Expected scientific rationale & fit-free checks:** note what descriptors/coverage/origin checks will be run later (fit-free, allowed), expected failure modes, and what would count as a model-design issue vs a scientific negative result. Do not use test-horizon results to choose anything.
6. **Human review flags:** list unresolved/uncertain modelling choices for approval.

## Hard rules
- **NO EXPERIMENTS:** no Vangja context/target fits, no baseline forecasts, no target evaluation, no scoring. Do not inspect target performance or horizons. You may read the report, public documentation, and run lightweight fit-free metadata/feasibility checks if needed, but **common-sense domain reasoning must be written first and must drive components/priors**.
- Do not silently reuse the previous flawed OPSD/Melbourne design (FlatTrend + Fourier without sign handling and generic priors). If a dataset's context can be anti-phase/uncertain, explicitly propose `UniformConstant` or explain why not. If a linear/local trend is plausible, propose and justify it or explain why flat is still chosen.
- Do not modify old loop state/studies, raw data, or paper files. Do not create dataset study folders/loaders or run fetches that are just for fitting; those happen in evaluation tasks after approval.
- After writing all design files, **do not approve them yourself**. The human approves; the driver will pause before any T01–T08 evaluation task until `next_loop/design/APPROVAL.json` matches the current design hashes.

## Finish
Verify all nine design files exist, run `uv run python -m next_loop.tasks complete D01_design_proposals --summary "per-dataset common-sense model/prior design proposals written; no experiments; awaiting human approval"`, and exit. The driver will stop with status `PAUSED awaiting human design approval` before any dataset experiment.
