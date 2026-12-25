# Model & prior design — EPA AQS daily ozone MDA8 (`epa_ozone`, `A5_ozone`, `T03_epa_ozone`)

**Status: DRAFT PROPOSAL FOR HUMAN APPROVAL — NO EXPERIMENTS RUN.** No target-horizon outcome inspected; discarded partial T03 run not used. Common rules are in `next_loop/design/DESIGN_COMMON.md`. Target = daily maximum 8-hour ozone (MDA8, ppm) per monitoring site from public annual ZIP files (aggregate site-day rows to daily max); model frequency **daily**. Context = NASA POWER daily `T2M` at site coordinates over a trailing 10-year window ending at `origin − 1d` (e.g. 2008-01-01..2017-12-31, n=3,653 daily values, at origin 2018-01-01). Target history **91 days**; T1 horizon **91 days**, T2 **365 days**; fit-free screening requires ≥30 eligible sites and ≥2 origins/unit. `maxabs`/individual training-window scaling; additive concentration model (ppm).

**Pooling regime (human clarification): local long-context pair.** Each monitoring site has its **own site-coordinate temperature context**, so partial pooling across sites is not applicable. **Partial pooling is used only between the local long time series (site temperature) and the local short time series (site ozone)**; this local relation is the TimeSeers-like model (no transfer), and Vangja + partial pooling + transfer with transfer. Do not apply or claim cross-site partial pooling. Exact local-pair implementation/semantics will be discussed again after `/explain`.

## Data scaling and justification

- **Target y:** daily MDA8 ozone concentration (ppm, nonnegative) is scaled **individually with `maxabs` using each site's 91-day training window only**, preserving zero/reference semantics and mapping sites roughly to `[0,1]`. Individual scaling keeps sites with different concentration ranges comparable for priors and `UniformConstant` amplitude adaptation; `minmax` would shift each site by its training minimum, z-scoring would center at the mean and break the normalized intercept/amplitude prior semantics, and global scaling would let high-concentration sites dominate. Fit-free screening checks for zeros/skew/extreme sites; no log transform is in the primary design.
- **Context y:** site-coordinate daily `T2M` (°C, signed) is scaled **individually with `maxabs` over the site's trailing 10-year context window ending at `origin−1` only**, preserving sign and 0°C reference. `t_scale_params` normalize time to the context window `[context_start, origin−1]` and are inherited by the target fit.
- **No leakage/back-transform:** all scaling statistics come only from historical windows ending `origin−1`; no test horizon values enter scaling. Forecasts are inverse-scaled back to ppm for plots/metrics; baselines/metrics use raw original ppm units. Scaling is fixed pre-approval and tested later in scaling-sensitivity methodology.

## 1. Common-sense mechanism and expected sign/phase

Ground-level ozone is produced photochemically from precursor emissions in heat and sunlight: higher temperature/sunlight increases ozone production, so the target annual profile is expected **in-phase with local temperature** (summer daytime peak) — known **positive** sign. Weekday/weekend traffic/industrial NOx patterns create a 7-day cycle (weekend sign can vary by site). Regulatory/meteorological changes can shift local levels; 91 days supports only a conservative local drift. Temperature is a local exogenous proxy; site climate/NOx regime/elevation cause amplitude heterogeneity. Use an **identity-centered positive-bounded `UniformConstant(0.5,1.5)`** to adapt amplitude while preserving expected positive sign (no sign flip).

## 2. Long context vs short target models

**Long context (site T2M × origin; one series, complete pooling; NUTS):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete")
+ FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.3,
                     pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
```

10 years of daily temperature (trailing window ending at `origin−1`) identify a smooth annual cycle; no weekly term; no trend.

**Short target (per site × origin; local long-context pair; transfer from site temperature posterior; MAP grid):**

```python
LinearTrend(n_changepoints=0, changepoint_range=0.8, slope_mean=0.0, slope_sd=0.05,
            intercept_mean=0.5, intercept_sd=0.25, delta_side="right",
            pool_type="partial", delta_pool_type="partial", tune_method=None,
            delta_tune_method=None, loss_factor_for_tune=0.0, shrinkage_strength=100)
+ UniformConstant(lower=0.5, upper=1.5, pool_type="partial", shrinkage_strength=100)
  * FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.25,
                       pool_type="partial", tune_method="prior_from_idata",
                       loss_factor_for_tune=1.0, shrinkage_strength=100, shift_for_tune=False)
+ FourierSeasonality(period=7, series_order=2, beta_mean=0.0, beta_sd=0.25,
                    pool_type="partial", tune_method=None, loss_factor_for_tune=0.0,
                    shrinkage_strength=100)
```

## 3. Decision justification

| Decision | Choice | Justification |
|---|---|---|
| Trend | `LinearTrend(n_changepoints=0)`, `slope_sd=0.05`, partial | Regulatory/meteorological drift plausible; 91 days supports one weak local slope, not multiple changepoints; no inherited FlatTrend. |
| Annual seasonality | Order 3 transferred (context order 3) | Smooth photochemical annual cycle driven by heat/sunlight; context long history supplies shape; 6 coefficients avoid high-order overfit on 91 days. |
| Weekly seasonality | Target-only period 7 order 2, partial | Weekday/weekend NOx/emissions cycle; 13 weeks in 91 days; no weekly transfer from weather. |
| Additive/multiplicative | **Additive** concentration (ppm) | Ozone = background + photochemical seasonal + weekly increments; concentration additive; no log transform (check zeros/skew in fit-free screening and flag if extreme). |
| Sign/scale | Identity-centered positive **`UniformConstant(0.5,1.5)`** on annual | Heat/sunlight→ozone expected in-phase positive; amplitude adaptation across sites; no sign flip; with `shrinkage_strength=100` this partial `UniformConstant` is effectively a strongly pooled near-shared amplitude multiplier across units. |
| Pooling | Context complete (single local series); **local long–short pair partial pooling only**; **no cross-site pooling** | Each site has its own local temperature context, so cross-site partial pooling is not applicable; partial pooling operates only between the local long series and local short series (TimeSeers-like local model; Vangja + partial pooling + transfer adds transfer). Exact local-pair semantics to confirm after `/explain`. |
| Priors | `DESIGN_COMMON.md` defaults: context intercept `N(.5,.3)`, beta `N(0,.3)`; target intercept `N(.5,.25)`, slope `N(0,.05)`, beta_sd .25, noise `HalfNormal(.5)` | Weakly informative scaled priors; no target-outcome tuning; context-only checks planned. |

## 4. Dataset-specific notes and open questions

- Transfer leaf order: context `FlatTrend` idx0 + annual idx1; target `LinearTrend` idx0 + annual idx1 + weekly idx2; verify `fs_1 - beta` shape (6), `t_scale_params` equality.
- Risks: ozone chemistry also depends on sunlight/UV, precursor transport, elevation/coast/NOx regime; T2M is only a proxy—negative/mixed outcomes are scientific results, not reasons for post-hoc tuning. Wildfire/regulatory anomalies create outliers/local trends; slope prior conservative. Weekly weekend effect sign varies by site; weekly term target-only.
- Fit-free screening: handle multiple site-day rows by daily max; require coverage/site-history rules per report; exclude missing days not interpolate; no silent drops.
- **Questions for approval:** (1) approve identity-centered positive `UniformConstant(0.5,1.5)` on annual? (2) approve single-slope `LinearTrend(n_changepoints=0, slope_sd=0.05)` + annual order 3 + weekly order 2 + additive raw ppm? (3) should an irradiance/solar context be considered as an alternative primary context, or keep temperature as report's pre-registered primary context? (No experiments now.)
