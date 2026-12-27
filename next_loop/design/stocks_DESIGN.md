# Model & prior design — Stocks intentional negative result (`stocks`, `stocks`)

**Status: DRAFT PROPOSAL FOR HUMAN APPROVAL — INTENTIONAL NEGATIVE RESULT, NO NEW-LOOP EXPERIMENTS RUN.**
The legacy 2013-01..2014-12 development origins and 2023-01..2024-12 confirmation origins were already inspected in the old study and are archived exploratory only. The corrected new-loop evaluation uses new untouched monthly origins from **2015-01-01 through 2016-12-01**.

## Dataset and task

- **Target:** daily typical price of S&P 500 constituents at each origin, trading days only, from the frozen legacy stock cache `fixed_case_studies/stocks/data/tickers`; no interpolation.
- **Context:** S&P 500 index (`^GSPC`) daily typical price over the trailing 1460 calendar days ending origin-1; one shared context per origin.
- **Membership:** constituent list at each origin reconstructed from the frozen Wikipedia historical-changes snapshot; membership is not conditioned on survival through the horizon.
- **Frequency:** daily trading days.
- **Short target history:** 91 calendar days (~63 trading days); minimum 50 training observations.
- **Horizon:** 365 calendar days (~252 trading days), T1 only.
- **Origins:** 24 monthly origins from `2015-01-01` through `2016-12-01` (new confirmation origins). Earlier 2013-2014 development and 2023-2024 confirmation origins are archived exploratory only.
- **Role in paper:** intentional negative result/boundary case, reported honestly; never positive confirmation evidence.

## Data scaling and justification

- **Target y:** each stock series uses `maxabs`/individual scaling on its own 91-calendar-day training window only; forecasts are inverse-scaled to typical price. No target transform.
- **Context y:** the shared `^GSPC` series uses `maxabs`/individual scaling over the trailing 1460-day context window ending origin-1.
- **Time:** shared `t_scale_params` over the context window, inherited by the target panel; no test-horizon values enter scaling.
- **No leakage:** context ends at origin-1; target fit uses only trading days before the origin; membership uses only the frozen snapshot.

## Transfer regularization

Both the trend slope and annual Fourier coefficients use `tune_method="prior_from_idata"` from the Stage-1 S&P 500 posterior. The trend quadratic end-of-history slope potential and the one-sided seasonal amplitude cap are enabled (`loss_factor_for_tune=1.0`). Weekly Fourier order 3 is target-only and not transferred.

## Proposed model (working draft)

**Stage 1 — long-context model (S&P 500 index, complete pooling, NUTS):**

```python
LinearTrend(n_changepoints=25, changepoint_range=0.8, slope_mean=0.0, slope_sd=5.0,
            intercept_mean=0.5, intercept_sd=2.5, delta_mean=0.0, delta_sd=0.05,
            delta_side="right", pool_type="complete", delta_pool_type="complete",
            tune_method=None, delta_tune_method=None, loss_factor_for_tune=0.0)
** (
    FourierSeasonality(period=365.25, series_order=6, beta_mean=0.0, beta_sd=5.0,
                       pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
    + FourierSeasonality(period=7, series_order=3, beta_mean=0.0, beta_sd=5.0,
                         pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
)
```

**Stage 2 — joint hierarchical target model (S&P 500 constituent groups + the ^GSPC context group, partial pooling):**

```python
LinearTrend(n_changepoints=25, changepoint_range=0.8, slope_mean=0.0, slope_sd=5.0,
            intercept_mean=0.5, intercept_sd=2.5, delta_mean=0.0, delta_sd=0.05,
            delta_side="right", pool_type="partial", delta_pool_type="complete",
            tune_method="prior_from_idata", delta_tune_method=None,
            loss_factor_for_tune=1.0, shrinkage_strength=100)
** (
    FourierSeasonality(period=365.25, series_order=6, beta_mean=0.0, beta_sd=5.0,
                       pool_type="partial", tune_method="prior_from_idata",
                       loss_factor_for_tune=1.0, shrinkage_strength=100)
    + FourierSeasonality(period=7, series_order=3, beta_mean=0.0, beta_sd=5.0,
                         pool_type="individual", tune_method=None, loss_factor_for_tune=0.0)
)
```

## Five Vangja comparators

1. **Transfer + hierarchical** — Stage-2 joint partial-pooling model includes the ^GSPC context group and stock groups; Stage-1 posterior transferred as prior.
2. **Transfer only** — transferred prior/regularisation, no context group, independent target parameters.
3. **Hierarchical (TimeSeers-like)** — context group + stock groups with partial pooling, no transferred prior or regularisation.
4. **Target only (Prophet-like)** — stock series only, independent parameters, no context group and no transfer.
5. **Full history (reference)** — target-only model fitted on all available pre-origin stock history.

## Dataset-specific notes and open questions

- Negative-result role is mandatory; report honestly and do not count it as a positive confirmation dataset.
- New origins `2015-01-01..2016-12-01` are untouched by the earlier 2013-2014 and 2023-2024 evaluations.
- Trading-day observations: eligibility allows 55% of the 365 calendar-day span (~201 observations; actual ~252 trading days). Confirm this coverage rule.
- The legacy selected configuration used complete/individual pooling choices with target rescaling into the context range; the new-loop draft uses common maxabs/individual scaling with partial pooling across the context group and stock groups. Confirm the corrected combined model and scaling before approval.
- Legacy mean-field ADVI source fits are not carried forward; new-loop Stage-1 context fits use NUTS with convergence gates.

## Status of the working design

- DRAFT; no new-loop model fit, baseline forecast or target-horizon evaluation has been run.
- Legacy stocks results remain archived exploratory/negative-result evidence only.
