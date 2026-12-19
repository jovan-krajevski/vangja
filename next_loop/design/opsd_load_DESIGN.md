# Model & prior design — OPSD country electricity load (`opsd_load`, `A2_opsd`, `T01_opsd_load`)

**Status: DRAFT PROPOSAL FOR HUMAN APPROVAL — NO EXPERIMENTS RUN.** No target-horizon outcome was inspected; the discarded prior OPSD run is not used. Common prior/validation rules are in `next_loop/design/DESIGN_COMMON.md`. The raw hourly source is aggregated to **local calendar days** (using `cet_cest_timestamp`; ≥18 valid hours/day) and modelled at **daily** frequency. Context = NASA POWER daily `T2M` at each country capital (1981 onward, cut at `origin − 1d`). Target history = **91 days**; T1 horizon = **91 days**, T2 = **365 days**; quarterly non-overlapping origins per report (fit-free screening decides eligibility/counts). `maxabs`/individual scaling on training window only; additive load model (MW).

## 1. Common-sense mechanism and expected sign/phase

Electricity demand is baseload plus heating/cooling plus economic/industrial/lighting activity. In most European countries, **heating dominates cold-season demand: colder outside → more electricity used**, so the country load annual profile often **peaks in winter while local temperature peaks in summer** — the annual profiles are **anti-phase**. In cooling-dominated countries the relationship can be in-phase (summer cooling peak), and mixed countries can have both. Therefore the transferred annual shape needs a per-country **sign flip and scale**: `UniformConstant(-1, 1) * annual Fourier`. Weekly industrial/occupancy activity creates a 7-day cycle. Local demand/efficiency/economy changes create modest level drift, but 91 days cannot identify multiple trend breaks.

## 2. Long context vs short target models

**Long context model (per country capital × origin; one series, complete pooling; NUTS):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete", shrinkage_strength=100)
+ FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.3,
                     pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
```

A smooth annual order-3 Fourier (6 coefficients) captures the weather cycle; no weekly term (temperature has no behavioral weekday cycle); no linear trend (avoids extrapolating climate drift; the 37-year context identifies the annual shape).

**Short target model (per country × origin; transfer from local temperature posterior; MAP grid):**

```python
LinearTrend(n_changepoints=0, changepoint_range=0.8, slope_mean=0.0, slope_sd=0.05,
            intercept_mean=0.5, intercept_sd=0.25, delta_side="right",
            pool_type="partial", delta_pool_type="partial", tune_method=None,
            delta_tune_method=None, loss_factor_for_tune=0.0, shrinkage_strength=4)
+ UniformConstant(lower=-1.0, upper=1.0, pool_type="partial", shrinkage_strength=4)
  * FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.25,
                       pool_type="partial", tune_method="prior_from_idata",
                       loss_factor_for_tune=1.0, shrinkage_strength=4, shift_for_tune=False)
+ FourierSeasonality(period=7, series_order=2, beta_mean=0.0, beta_sd=0.25,
                    pool_type="partial", tune_method=None, loss_factor_for_tune=0.0,
                    shrinkage_strength=4)
```

## 3. Decision justification

| Decision | Choice | Justification |
|---|---|---|
| Trend | `LinearTrend(n_changepoints=0)`, `slope_sd=0.05`, partial | Local demand/efficiency/economy drift is plausible; 91 days can support a weak linear trend, not multiple changepoints; no inherited FlatTrend default. |
| Annual seasonality | Context & target order 3, transferred for target | Smooth heating/cooling annual shape; order 3 captures asymmetry without high-order overfit on a 91-day target; context long history identifies it. |
| Weekly seasonality | Target-only period 7 order 2, partial, no transfer | Weekday/weekend industrial/occupancy cycle identifiable from 13 weekly cycles in 91 days; temperature context has no behavioral weekly cycle. |
| Additive/multiplicative | **Additive** (`+`) | Load MW is a sum of baseload + heating/cooling + weekday activity; `maxabs` normalization preserves relative amplitude; transfer prior semantics are additive. |
| Sign/scale | **`UniformConstant(-1,1)` on annual Fourier** | Winter heating load is anti-phase with summer temperature in many countries; `[-1,1]` allows per-country sign inversion and attenuation/amplitude scaling. Essential fix for the discarded run's missing component. |
| Pooling | Context complete (single series); target partial (`shrinkage_strength=4`) | One context series per fit; target units share seasonal shape but differ in level/sign/trend; moderate pooling balances borrowing strength vs heterogeneity. |
| Priors | See `DESIGN_COMMON.md`; context intercept `N(.5,.3)`, context beta `N(0,.3)`; target intercept `N(.5,.25)`, slope `N(0,.05)`, target beta heterogeneity `beta_sd=.25`, noise `HalfNormal(.5)` | Weakly informative in `maxabs` units; justified by scaled range/physics, not copied from the discarded run; validated context-only via prior predictive/sensitivity/NUTS convergence/PPC. |

## 4. Dataset-specific notes and open questions

- Transfer leaf order: context `FlatTrend` idx0 + annual Fourier idx1; target `LinearTrend` idx0 + annual Fourier idx1 + weekly idx2. Verify `fs_1 - beta` shape (6) and `t_scale_params` equality before any full fit; if trend-class difference prevents matching, align context trend class or seek a design amendment before target fits.
- Priors/estimates are not tuned on target outcomes; 91-day target fits use one start MAP and NUTS subsample; if target NUTS fails convergence gates, report point-only and no calibrated-interval/coverage claim.
- Risks: holidays/industrial shutdowns are not in temperature; order 3 cannot represent them (limitation, not a reason to add harmonics after seeing results). Some countries are cooling-dominated/mixed; UniformConstant lets data learn sign/amplitude. A strong local trend could make a single linear slope optimistic over 365 days; slope prior is deliberately conservative.
- **Questions for approval:** (1) approve `UniformConstant(-1,1) * annual Fourier`? (2) approve `LinearTrend(n_changepoints=0, slope_sd=0.05)` rather than FlatTrend or multi-changepoint trend? (3) approve annual order 3 + weekly order 2 (rather than order 5)? (4) approve weak priors subject to context-only checks?
