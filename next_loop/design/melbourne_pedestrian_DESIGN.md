# Model & prior design — Melbourne pedestrian counts (`melbourne_pedestrian`, `A7_pedestrian`, `T02_melbourne_pedestrian`)

**Status: DRAFT PROPOSAL FOR HUMAN APPROVAL — NO EXPERIMENTS RUN.** No target-horizon outcome was inspected; the discarded prior Melbourne run is not used. Common rules are in `next_loop/design/DESIGN_COMMON.md`. Hourly sensor counts are aggregated to **local calendar-day totals** (≥18 valid hours/day); primary analysis truncated at **2019-12-31** to avoid 2020 COVID. Context = NASA POWER daily `T2M` at Melbourne, 1981 onward, cut at `origin − 1d`. Target history **91 days**; T1 horizon **91 days**, T2 **365 days**; quarterly origins as supported. `maxabs`/individual scaling on training only; additive daily-count model.

## 1. Common-sense mechanism and expected sign/phase

Outdoor pedestrian activity increases with **warmer, drier, daylight-rich weather** and decreases in cold/wet winter; Melbourne pedestrian counts are expected **in-phase** with local temperature (summer seasonal peak) at the annual scale. School holidays, events, office/retail location and sensor relocation add noise; some sensors may vary. Strong **weekly commuter vs weekend** pattern is expected. Sensor-specific growth/decline is plausible. Because the weather→pedestrian sign is expected **positive**, preserve positive sign with a positive-bounded `UniformConstant(0,2)` (amplitude adaptation) rather than arbitrary sign inversion.

## 2. Long context vs short target models

**Long context (Melbourne T2M × origin; one series, complete pooling; NUTS):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete", shrinkage_strength=100)
+ FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.3,
                     pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
```

38+ years of local temperature identify a smooth in-phase annual cycle; no weekly term (weather has no weekday cycle); no trend.

**Short target (per sensor × origin; transfer from Melbourne temperature posterior; MAP grid):**

```python
LinearTrend(n_changepoints=0, changepoint_range=0.8, slope_mean=0.0, slope_sd=0.05,
            intercept_mean=0.5, intercept_sd=0.25, delta_side="right",
            pool_type="partial", delta_pool_type="partial", tune_method=None,
            delta_tune_method=None, loss_factor_for_tune=0.0, shrinkage_strength=4)
+ UniformConstant(lower=0.0, upper=2.0, pool_type="partial", shrinkage_strength=4)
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
| Trend | `LinearTrend(n_changepoints=0)`, `slope_sd=0.05`, partial | Sensor growth/decline/events and city change plausible; 91 days supports conservative single slope only; avoids inherited FlatTrend. |
| Annual seasonality | Context & target order 3, transferred | Smooth temperature-driven annual activity shape; transfer supplies shape from 38 years instead of one quarter of target history. |
| Weekly seasonality | Target-only period 7 order 2, partial, no transfer | Strong weekday commuter vs weekend leisure cycle identifiable across 13 weeks; weather context has no behavioral weekly cycle. |
| Additive/multiplicative | **Additive** on `maxabs`-scaled counts | Daily counts = baseline + weather seasonal increment + weekday/weekend increment; additive normalized deviations comparable across sensors. Alternative log/multiplicative model flagged in open questions. |
| Sign/scale | **Positive `UniformConstant(0,2)` on annual Fourier** | Temperature→outdoor-activity sign expected positive; `[0,2]` preserves sign while allowing amplitude mismatch after per-series maxabs scaling (no sign flip). |
| Pooling | Context complete; target partial `shrinkage_strength=4` | Single weather series; sensors share shape; partial pooling handles heterogeneity; natural-short sensors remain eligible only via coverage/origin gate. |
| Priors | `DESIGN_COMMON.md` defaults in `maxabs` units: context intercept `N(.5,.3)`, beta `N(0,.3)`; target intercept `N(.5,.25)`, slope `N(0,.05)`, beta_sd .25, noise `HalfNormal(.5)` | Weakly informative, domain-scaled; no target-outcome tuning; context-only prior predictive/sensitivity/convergence/PPC planned. |

## 4. Dataset-specific notes and open questions

- Transfer leaf order: context `FlatTrend` idx0 + annual Fourier idx1; target `LinearTrend` idx0 + annual Fourier idx1 + weekly idx2; verify `fs_1 - beta` shape (6) and `t_scale_params` equality before full fit.
- Natural-short sensors (<2 years pre-origin history) are eligible only if they meet the same ≥2 origins/coverage gate; sensor relocations/zeros go to screening/failures and counts; no silent drops.
- Risks: events/holidays/sensor relocations add non-weather variance; order-3 Fourier cannot represent them (report as limitations, no post-hoc harmonic tuning). Daily counts are noisy/heteroskedastic; maxabs additive is chosen for baseline/transfer comparability; log/multiplicative alternative is open for human decision. `slope_sd=0.05` may be too weak/strong for individual sensors; human review requested.
- **Questions for approval:** (1) approve positive `UniformConstant(0,2)` on annual? (2) approve single-slope `LinearTrend(n_changepoints=0, slope_sd=0.05)`? (3) approve order 3 annual + order 2 weekly, additive? (4) maxabs additive without log transform, or should a log/multiplicative design be developed before approval?
