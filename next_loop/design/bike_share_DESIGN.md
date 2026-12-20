# Model & prior design — Bike-share daily rides (`bike_share`, `A8_bikeshare`, `T07_bike_share`)

**Status: DRAFT PROPOSAL FOR HUMAN APPROVAL — NO EXPERIMENTS RUN.** No target outcome inspected. Common rules are in `next_loop/design/DESIGN_COMMON.md`. Target = daily rides per station (preferred) or system from public Citi Bike/Divvy trip files; if station-level is too large/churny, a deterministic pre-registered station/system sample with complete records is allowed; model frequency **daily**. Context = NASA POWER daily `T2M` at city coordinates, 1981 onward, cut at `origin − 1d`. Target history **91 days**; T1 horizon **91 days**, T2 **365 days**; exclude 2020 ridership collapse/COVID regime per report; multiple quarterly origins; fit-free screening requires ≥30 eligible units and ≥2 origins/unit; verify licences/terms at fetch before use. `maxabs`/individual training scaling; additive daily-rides model (multiplicative/log alternative flagged).

**Pooling regime (human clarification; exact scope to confirm at `/explain`): conditional on target scope.** If the approved target sample uses **one shared city temperature context** for all short series (e.g. all stations/system in one city), then **partial pooling is used across all short series as well** in one shared-context joint panel with context→target transfer; **TimeSeers-like** = same joint panel plus partial pooling across short series, no transfer; **Vangja + partial pooling + transfer** adds transfer. If the approved sample spans **multiple cities with city-specific local T2M contexts**, then each city/unit belongs to the local long-context pair regime: **no cross-city partial pooling across short series**; partial pooling is used only between the local long time series (city T2M) and the local short time series, which is the TimeSeers-like model and (with transfer) Vangja + partial pooling + transfer. Confirm single-city vs multi-city sample and exact local-pair semantics after `/explain`; do not silently pool across cities with different contexts.

## Data scaling and justification

- **Target y:** daily rides (nonnegative counts) are scaled **individually with `maxabs` using each station/system's 91-day training window only**, preserving zero/ride-count reference and mapping units roughly to `[0,1]`. Individual scaling keeps stations/systems with very different ridership magnitudes comparable for shared-context partial pooling (if one city/context is shared) or local pairs; `minmax` would shift by training minimum, z-scoring would erase the physical zero/reference meaning expected by normalized priors, and global scaling would let busy stations dominate. Fit-free screening flags zero/constant series. The multiplicative/log alternative remains an open approval question; if log were chosen later it would need an explicit design amendment and the same transform on all baselines.
- **Context y:** city daily `T2M` (°C, signed) is scaled **individually with `maxabs` over the city's long context window only**, preserving sign/0°C reference. Time uses shared `t_scale_params` normalized to the context window `[context_start, origin−1]`.
- **No leakage/back-transform:** scalers use only historical windows ending `origin−1`; 2020 collapse/COVID is excluded from primary origins and no test/future values enter scaling. Forecasts are inverse-scaled to daily rides for plots/metrics; baselines/metrics use raw original counts. Scaling is fixed pre-approval and checked later in scaling-sensitivity methodology.

## 1. Common-sense mechanism and expected sign/phase

Bicycle sharing demand rises with **warmer, drier, daylight-rich weather** (spring/summer peak) and falls in cold/wet winter; local temperature and bike rides are expected **in-phase** at the annual scale in temperate cities (extreme heat/rain can mute or briefly invert short spells, but primary annual sign is positive). Weekly commuting (weekday peaks) vs weekend leisure creates a strong 7-day cycle. Dock/station network expansion creates growth trends; station churn/rebalancing adds noise. Use an **identity-centered positive-bounded `UniformConstant(0.5,1.5)`** on annual Fourier to preserve expected positive sign while adapting amplitude between normalized temperature and normalized rides; no sign flip under primary design (if fit-free descriptors later show negative similarity for a city, flag for human review rather than silently flipping).

## 2. Long context vs short target models

**Long context (city T2M × origin; one series, complete pooling; NUTS):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete")
+ FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.3,
                     pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
```

40+ years of city temperature identify smooth annual cycle; no weekly term; no trend.

**Short target (per station/system × origin; shared-city-context joint panel OR multi-city local-context pairs per the confirmed pooling scope; transfer from city temperature posterior; MAP grid):**

```python
LinearTrend(n_changepoints=0, changepoint_range=0.8, slope_mean=0.0, slope_sd=0.10,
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
| Trend | `LinearTrend(n_changepoints=0)`, `slope_sd=0.10`, partial | System/station growth or decline plausible; slightly wider slope prior than load to capture growth; still one slope only because 91 days cannot identify multiple bends. |
| Annual seasonality | Context & target order 3, transferred | Smooth weather-driven cycling season; context 40+ years supplies shape; target 91 days only sees one season. |
| Weekly seasonality | Target-only period 7 order 2, partial | Commuter weekday vs weekend leisure cycle; 13 weeks; no weekly transfer from weather. |
| Additive/multiplicative | **Additive** daily rides after maxabs (multiplicative/log alternative flagged open) | Daily rides = base + weather-seasonal increment + weekday/weekend + growth; additive on normalized counts preserves transfer prior semantics/baseline comparability. Since counts scale with system size and growth, a multiplicative/log design may be more natural—explicit human decision requested before approval. |
| Sign/scale | Identity-centered positive **`UniformConstant(0.5,1.5)`** on annual | Warmer/drier → more cycling expected in-phase positive; scale adapts amplitude, no sign flip. Extreme heat/rain caveat noted; with `shrinkage_strength=100` this partial `UniformConstant` is effectively a strongly pooled near-shared amplitude multiplier across units. |
| Pooling | Context complete; **shared-context case:** joint target panel with partial pooling across all short series; **multi-city local-context case:** local long–short pair partial pooling only, no cross-city pooling (exact scope confirmed at `/explain`) | One city context shared by all short series → partial pooling across short series; if multiple cities have local contexts → partial pooling only between each local city long series and local short series (TimeSeers-like; Vangja + partial pooling + transfer adds transfer), never cross-city pooling. |
| Priors | `DESIGN_COMMON.md` defaults: context intercept `N(.5,.3)`, beta `N(0,.3)`; target intercept `N(.5,.25)`, slope `N(0,.10)`, beta_sd .25, noise `HalfNormal(.5)` | Weak scaled priors; no target tuning; context-only checks planned. |

## 4. Dataset-specific notes and open questions

- 2020 ridership collapse/COVID must be excluded from primary origins; station churn/system growth means a single global linear slope may not represent all cities; deterministic sample/pairing rule must be recorded before fits; license/terms (Citi Bike custom, Divvy/Chicago) verified at fetch or reject.
- Heavy trip files: deterministic pre-registered sample required; if beyond local budget, reject/defer with counts rather than silently dropping stations.
- Transfer leaf order: context `FlatTrend` idx0 + annual Fourier idx1; target `LinearTrend` idx0 + annual idx1 + weekly idx2; verify `fs_1 - beta` shape (6), `t_scale_params` equality before full fit.
- Risks: humidity/rain omitted (Vangja univariate); city-level temperature coarse; commuting patterns vary by city; station-level counts sparse/churn. Report negative/heterogeneous results honestly.
- **Questions for approval:** (1) approve identity-centered positive `UniformConstant(0.5,1.5)`, annual order 3, weekly order 2, `LinearTrend(n_changepoints=0, slope_sd=0.10)`? (2) additive maxabs daily rides vs multiplicative/log alternative—if you want multiplicative/log, design/approve before any fit. (3) confirm station-level vs system-level deterministic sample rule and 2020 exclusion before approval. (4) confirm single-city shared context vs multi-city local-context pooling scope after `/explain`.
