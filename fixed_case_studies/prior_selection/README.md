# Prior selection for the long context model

Status: protocol. The loop runs this after the data fetch and before a frozen
study run. It is deliberately an **appendix** activity: the paper body reports
the resulting configuration, the appendix reports how it was chosen.

## Why this is a separate problem

The short target series do not have their own priors: their priors *are* the
posterior of the long context model. The only free prior choices are therefore
the ones used to fit the context:

| Context model | Parameter | Meaning |
|---|---|---|
| `LinearTrend` | `slope_sd` | scale of the base slope |
| `LinearTrend` | `intercept_sd` | scale of the level |
| `LinearTrend` | `delta_sd` (or the `delta` prior) | changepoint sizes |
| `FourierSeasonality` (yearly) | `beta_sd` | amplitude of the yearly shape |
| `FourierSeasonality` (weekly) | `beta_sd` | amplitude of the weekly shape |
| noise | `sigma_sd` | observation scale |

A context model that is too flexible passes an overconfident, wiggly posterior
to every target; one that is too rigid passes a posterior that cannot represent
the target's trend. This is a *prior* decision, not a test-set decision, so it
must be made without touching the forecast horizon.

## Procedure (the Bayesian workflow)

1. **Scale first.** Vangja scales `y` to ≈[-1, 1] and `t` to [0, 1]. All prior
   scales below refer to that space, so a "wide" prior is directly comparable
   across datasets.
2. **Prior-predictive calibration.** For each candidate, fit the graph with
   `method="mapx"` (cheap) and draw prior predictives. Compute the fraction of
   draws inside [-2, 2] (`vangja.utils.prior_predictive_coverage`). Target
   30–60 %: below 5 % is too wide, above 95 % is too tight. Record it; a
   candidate that fails this check is not allowed into the LOO stage.
3. **PSIS-LOO on the context training windows.** Use
   `fixed_case_studies.hyperparams.bayesian.run_loo_selection` with ADVI
   screening on a small, pre-registered candidate grid (one hyperparameter at a
   time, frozen values elsewhere). LOO is computed on the training observations
   only; the test horizon is never passed to this script.
4. **NUTS verification of the top two** with `verify_top_k`. ADVI is mean-field
   and can rank candidates incorrectly; the recommendation is taken from the
   NUTS table when it exists.
5. **Selection rule** (`recommend`): keep the current value unless the best
   candidate beats it by more than one difference-standard-error (`dse`); among
   candidates within 1 dse prefer the smaller prior scale (parsimony). Record
   the decision and the table.
6. **Sensitivity, not selection.** The selected values are then varied by ±1
   step in the full study on **development** origins only. If the study result
   is flat, report the flat region; if it changes, report both. This is an
   appendix table, never a reason to re-select on confirmation.

## What is frozen where

- The selected context priors are written into the source-model construction in
  `fixed_case_studies/stocks/runner.py` (`build_source_model`) and
  `fixed_case_studies/smart_home/runner.py` (temperature model), with a comment
  naming the evidence file below.
- The evidence bundle lives in
  `fixed_case_studies/prior_selection/results_prior_selection/` (gitignored) and
  an appendix-ready Markdown/LaTeX summary is committed under
  `fixed_case_studies/prior_selection/REPORT.md` by the loop once the run
  completes.
- Changing a selected value after the confirmation origins have been scored is
  a protocol amendment: record it and re-hash the affected files.

## Running it

```bash
# after 01_fetch_data.py has populated the caches
uv run python fixed_case_studies/prior_selection/run.py --study stocks
uv run python fixed_case_studies/prior_selection/run.py --study smart_home
uv run python fixed_case_studies/prior_selection/run.py --study stocks --smoke
```

The script writes `progress.json` (watchdog), `loo_<param>.csv`, `coverage.csv`,
`recommendation.json` and a Markdown report. It is checkpointed per
(parameter, candidate, origin) and resumes.

## What the appendix must say

1. The candidate grid and why those values.
2. Prior-predictive coverage per candidate.
3. PSIS-LOO (and NUTS where available) with dse, wall time, parameter count.
4. The selected value and the conservative selection rule.
5. The ±1-step sensitivity on development data.
6. The limitation: the context prior is selected on a finite window and the
   posterior inherits its misspecification; the transferred prior is a
   posterior, not a calibrated predictive distribution.
