# Model & prior design — Smart-home development showcase (`dev/smart_home`, `smart_home`)

**Status: FINAL DEVELOPMENT-ONLY DESIGN — HUMAN APPROVAL WAIVED; NO CONFIRMATION CLAIM.**
This dataset is a development showcase only. Vangja was developed and tested on these appliance series during the development campaign, so all results are retrospective and illustrative and must never be reported as confirmation evidence. Development outcomes were inspected during this campaign; this design is not a pre-registered confirmation protocol. Human approval is waived for this development-only dataset; design hashes are tracked live by the loop.

## Dataset and task

- **Target:** daily-average appliance energy in kilowatts for four appliances: Fridge, Furnace 1, Furnace 2, Wine cellar, from the frozen legacy file `fixed_case_studies/smart_home/data/smart_home_daily.csv`.
- **Context:** one shared Boston daily mean temperature series from the frozen legacy file `boston_temp_until_20160701.csv`, truncated at origin-1 (temperature values below zero preserved).
- **Frequency:** daily.
- **Short target history:** 91 days.
- **Horizons and origins:** primary origin `2016-04-01` with a 260-day horizon; rolling origin `2016-07-01` with a 169-day horizon. Both are retrospective development splits copied from the legacy study; no new confirmation origins exist for smart-home.
- **Units:** four appliance series sharing the same context; the target panel is fitted jointly with partial pooling across the four appliances plus the shared context group.
- **Role in paper:** development showcase only; reported separately from the benchmark datasets and never counted as confirmatory evidence.

## Data scaling and justification

- **Target y:** each appliance series uses `maxabs`/individual scaling on its own 91-day training window only; forecasts are inverse-scaled to kilowatts. No target transform (additive energy in kilowatts).
- **Context y:** shared Boston daily temperature uses `maxabs`/individual scaling over the context window ending origin-1, preserving sign and the zero-degree reference.
- **Time:** shared `t_scale_params` over the context window, inherited by the target panel; no test-horizon values enter scaling.
- **No leakage:** context ends at origin-1; target fitting uses only dates before the origin.

### Development decision on scaling

`maxabs`/individual was retained after a full-panel development comparison against `minmax`/individual over all four appliances at both origins. `minmax` degraded the primary 260-day horizon and gave mixed effects on the 169-day rolling horizon; the decision is development-only and does not change the common `maxabs` protocol for confirmatory datasets. Development artifacts are archived under `next_loop/work/dev/smart_home/experiments/`.

## Transfer regularization

The target annual Fourier term uses `tune_method="prior_from_idata"` from the first-stage Boston temperature posterior with `loss_factor_for_tune=0.0` (seasonal amplitude cap off). The weekly Fourier term is target-only. Trend transfer regularization is inactive because the selected context model is `FlatTrend`.

### Development decision on the seasonal amplitude cap

The cap-on development variant (`loss_factor_for_tune=1.0`) was slightly worse than the cap-off variant on both development horizons, so the legacy cap-off setting was retained. Under this selected design the audit's seasonal-cap-off arm is expected to coincide with the headline model; that identity is recorded as a diagnostic, not hidden. Cap-on and cap-off development artifacts are archived under `next_loop/work/dev/smart_home/experiments/`.

### Development diagnostic on linear trend and right-side changepoint slope transfer

A secondary development diagnostic tested `LinearTrend` models with five and ten right-side changepoints, context-to-target slope transfer via `prior_from_idata`, and the trend-transfer regularization potential with strength one (plus trend-loss-zero ablation and a left-side directional check). The diagnostic verified that:

- for `delta_side="right"`, the trend `slope` parameter is the end-of-history slope and the transfer prior uses it directly;
- for `delta_side="left"`, the transferred end-of-history slope is `slope + sum(delta)`, and a package bug in the left-side `prior_from_idata` path was fixed and covered by regression tests;
- the partial target changepoint grid is taken from the long context series and target observations near the end of history use the right-side end slope correctly;
- with strong target slope pooling the slopes collapsed toward one shared value; weaker slope pooling reduced collapse but did not beat the selected `FlatTrend` baseline on both development horizons.

The linear-trend diagnostic is therefore not part of the selected primary design; its scripts and results are archived under `next_loop/work/dev/smart_home/experiments/`. The selected primary design remains the `FlatTrend` model below.

## Development decision on anchored hierarchical `UniformConstant`

The phase-11 development sweep selected the anchored raw-product hierarchical parameterization rather than the unanchored or `**` formulations:

- raw `*` only: `UniformConstant * annual Fourier`, preventing the `+c` intercept contamination of `**`;
- `UniformConstant(lower=-2, upper=2, pool_type="partial", shrinkage_strength=1, shared_anchor=0.18)` with centered signed group offsets; the nonzero deterministic shared anchor removes the zero-gradient saddle and fixes the shared scale/sign reference while allowing individual groups to learn opposite seasonal directions and amplitudes;
- deterministic nonzero interior initialisation for free Uniform parameters (package default), avoiding the historical zero start;
- annual Fourier `shrinkage_strength=10` (stronger shared annual shape); weekly Fourier `shrinkage_strength=1`;
- seasonal amplitude cap off (`loss_factor_for_tune=0.0`);
- context group included for transfer-plus-hierarchical and hierarchical-without-transfer comparators.

On the two development origins this achieved the intended ordering: transfer-plus-hierarchical beat hierarchical-without-transfer, both beat target-only, and transfer-plus-hierarchical beat every baseline in the final run summary, including the context-informed seasonal-index plug-in. Development caveats are documented in `docs/ANCHORED_UNIFORM_CONSTANT_GUIDE.md`: the hierarchical-without-transfer source group reaches the upper multiplier bound in some fits, and its multistart metric is unstable; transfer multistart is stable. These are development-only results and are not confirmation evidence.

## Selected model

**First stage — long-context model (Boston daily temperature, complete pooling, NUTS):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.1, pool_type="complete")
+ FourierSeasonality(period=365.25, series_order=5, beta_mean=0.0, beta_sd=1.0,
                     pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
```

**Second stage — joint hierarchical target model (four appliances plus the long context series as one partial-pooling group):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.1, pool_type="individual")
+ UniformConstant(lower=-2, upper=2, pool_type="partial", shrinkage_strength=1,
                 shared_anchor=0.18)
  * FourierSeasonality(period=365.25, series_order=5, beta_mean=0.0, beta_sd=0.25,
                       pool_type="partial", tune_method="prior_from_idata",
                       loss_factor_for_tune=0.0, shrinkage_strength=10, shift_for_tune=False)
+ FourierSeasonality(period=7, series_order=2, beta_mean=0.0, beta_sd=0.25,
                    pool_type="partial", tune_method=None, loss_factor_for_tune=0.0,
                    shrinkage_strength=1)
```

## Five Vangja comparators

1. **Transfer + hierarchical** — second-stage joint partial-pooling model includes the temperature context group and all four appliance groups; first-stage posterior transferred as prior.
2. **Transfer only** — same transferred prior/regularisation, no context group, independent target parameters.
3. **Hierarchical without transfer** — context group plus appliance groups with partial pooling, no transferred prior or regularisation.
4. **Target only without transfer** — four appliance series only, independent parameters, no context group and no transfer.
5. **Full history reference** — target-only model fitted on all available pre-origin appliance history; diagnostic upper bound.

## Dataset-specific notes and resolved development decisions

- Development-only status is mandatory; do not present smart-home as a confirmation benchmark dataset.
- Scaling is frozen to `maxabs`/individual for this development showcase.
- The horizons and origins are the legacy retrospective splits: 260 days at `2016-04-01` and 169 days at `2016-07-01`.
- The corrected joint context-plus-appliance hierarchical model is used for the transfer-plus-hierarchical and hierarchical-without-transfer comparators.
- The seasonal amplitude cap is off (`loss_factor_for_tune=0.0`) in the selected design.
- The selected hierarchical multiplier is anchored (`shared_anchor=0.18`, bounds `[-2,2]`, centered signed group offsets, nonzero initialisation) as documented above; see `docs/ANCHORED_UNIFORM_CONSTANT_GUIDE.md` for the development sweep, pitfall checks, shrinkage/anchor/bounds guidance and baseline comparisons.
- The right-side linear-trend diagnostic is documented above and archived; it is not the selected primary design.
- Target NUTS calibration on the representative panel did not pass all convergence gates in development; predictive summaries from that diagnostic are exploratory and no calibrated-interval claim is made.

## Status of the design and evidence

- FINAL DEVELOPMENT-ONLY selected design; all loop stages are rerun against this design.
- All empirical numbers in the paper appendix come from persisted loop artifacts and the claims registry; development experiment archives preserve the tested alternatives and earlier revisions.
- The legacy 2016 smart-home results remain prior-study development evidence only.
