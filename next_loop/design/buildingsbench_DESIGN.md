# Model & prior design — BuildingsBench 200-building subset (`buildingsbench`, `A1_buildingsbench`, `T06_buildingsbench`)

**Status: DRAFT PROPOSAL FOR HUMAN APPROVAL — NO EXPERIMENTS RUN.** No target outcome inspected. Common rules are in `next_loop/design/DESIGN_COMMON.md`. Target = daily mean electricity load (kWh) per building from the frozen BuildingsBench transfer list (100 commercial + 100 residential), hourly meters aggregated to local calendar days with per-dataset timezone documented; model frequency **daily**. Context = NASA POWER daily `T2M` at the building's **true/actual location** (44 years for CONUS, geocoded `actual_location` for non-CONUS; never the dummy CONUS `latlon` for London/Edinburgh/Sceaux), cut at `origin − 1d`. Target history **91 days**; T1 horizon **91 days**, T2 **365 days** where building-year span supports ≥2 origins; fit-free screening later requires ≥30 eligible buildings and ≥2 origins/unit. `maxabs`/individual training scaling; additive load model.

**Pooling regime (human clarification): local long-context pair.** Each building has its **own true-location NASA T2M context**, so cross-building partial pooling is not applicable. **Partial pooling is used only between the local long time series (building-location temperature) and the local short time series (building load)**; that local relation is the TimeSeers-like model, and with transfer it is Vangja + partial pooling + transfer. Do not apply or claim cross-building partial pooling. Exact local-pair semantics will be discussed again after `/explain`.

## Data scaling and justification

- **Target y:** daily mean electricity load (kWh, nonnegative) is scaled **individually with `maxabs` using each building's 91-day training window only**, preserving zero/physical baseline and mapping buildings roughly to `[0,1]`. Individual scaling is essential because building sizes/types differ by orders of magnitude; it makes normalized priors and `UniformConstant` sign/amplitude interpretation comparable across buildings. `minmax` would subtract each building's training minimum (destroying zero/intercept/additive semantics), z-scoring would center at the mean and break the normalized prior/amplitude interpretation, and global scaling would let huge commercial buildings dominate.
- **Context y:** NASA `T2M` at each building's **true/actual location** (°C, signed) is scaled **individually with `maxabs` over that location's long context window only**, preserving temperature sign and 0°C reference. Time uses shared `t_scale_params` normalized to the context window `[context_start, origin−1]`.
- **No leakage/back-transform:** scalers use only historical data ending `origin−1`; no test horizon enters scaling. Forecasts are inverse-scaled to kWh for plots/metrics; baselines/metrics use raw original units. Scaling is fixed pre-approval and checked later in scaling-sensitivity methodology.

## 1. Common-sense mechanism and expected sign/phase

Building electricity load = baseload (appliances/plug loads) + weather-driven HVAC heating/cooling + occupancy/lighting schedules. The annual sign of temperature sensitivity depends on building/climate: heating-dominated buildings use **more electricity when colder** (winter peak; **anti-phase** with temperature); cooling-dominated buildings use **more when hotter** (summer peak; **in-phase**); mixed buildings can have a dual annual shape. Therefore sign and amplitude vary by building → per-building **`UniformConstant(-1.5, 1.5) * annual Fourier`** (sign-flip and scale). Commercial occupancy produces weekday cycles; residential has weekend/evening patterns → weekly seasonality expected. Local occupancy/equipment/behavior changes permit modest local drift, but 91 days supports only a single conservative slope.

## 2. Long context vs short target models

**Long context (NASA POWER T2M at true building coordinates × origin; one series, complete pooling; NUTS):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete", shrinkage_strength=100)
+ FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.3,
                     pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
```

44 years of local temperature identify smooth annual cycle; no weekly term; no trend.

**Short target (per building × origin; local long-context pair; transfer from true-location temperature posterior; MAP grid):**

```python
LinearTrend(n_changepoints=0, changepoint_range=0.8, slope_mean=0.0, slope_sd=0.05,
            intercept_mean=0.5, intercept_sd=0.25, delta_side="right",
            pool_type="partial", delta_pool_type="partial", tune_method=None,
            delta_tune_method=None, loss_factor_for_tune=0.0, shrinkage_strength=4)
+ UniformConstant(lower=-1.5, upper=1.5, pool_type="partial", shrinkage_strength=4)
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
| Trend | `LinearTrend(n_changepoints=0)`, `slope_sd=0.05`, partial | Occupancy/equipment/behavior changes create local drift; 91 days can support a weak linear slope, not multiple changepoints; no inherited FlatTrend. |
| Annual seasonality | Context & target order 3, transferred | Smooth HVAC annual shape; context long history identifies; target 91 days lacks full annual coverage. |
| Weekly seasonality | Target-only period 7 order 2, partial | Commercial weekday vs residential weekend occupancy cycles; identifiable from 13 weeks; weather context has no behavioral weekday cycle. |
| Additive/multiplicative | **Additive** kWh | Baseload + HVAC + occupancy sum in kW/kWh; maxabs normalization; additive transfer priors. |
| Sign/scale | **`UniformConstant(-1.5,1.5)` on annual** | Heating vs cooling dominance changes sign by building/climate; ±1.5 allows sign inversion and amplitude beyond context scale. Essential for HVAC heterogeneity. |
| Pooling | Context complete (single local series per building); **local long–short pair partial pooling only**; **no cross-building pooling** | Each building has its own true-location temperature context, so cross-building partial pooling is not applicable; partial pooling operates only between the local long series and local short series (TimeSeers-like local model; Vangja + partial pooling + transfer adds transfer). Exact local-pair semantics to confirm after `/explain`; commercial/residential subgroups could be described in evaluation without pooling across buildings. |
| Priors | `DESIGN_COMMON.md` defaults: context intercept `N(.5,.3)`, beta `N(0,.3)`; target intercept `N(.5,.25)`, slope `N(0,.05)`, beta_sd .25, noise `HalfNormal(.5)` | Weakly informative scaled priors; no target tuning; context-only validation planned. |

## 4. Dataset-specific notes and open questions

- Context coordinates: verify at fetch that each building uses true `actual_location` (non-CONUS datasets have dummy CONUS `latlon`); a wrong-continent context invalidates transfer. Record coordinate source/hash in screening; if unavailable, reject/defer with reason.
- Many panels are 1–2 years: target origins/horizon availability constrained; drop units with <2 origins and count; T2 only where data support; no calibrated-interval claim if target NUTS subsample fails convergence.
- Transfer leaf order: context `FlatTrend` idx0 + annual Fourier idx1; target `LinearTrend` idx0 + annual idx1 + weekly idx2; verify `fs_1 - beta` shape (6) and `t_scale_params` equality before full fit.
- Risks: electric vs gas heating and commercial vs residential mix; a single shared annual prior may be weak for dual-peak buildings; UniformConstant handles sign/scale, not shape complexity—report subgroup/limitations. Local timezone/aggregation/weekend holidays vary per source; document in screening.
- **Questions for approval:** (1) approve `LinearTrend(n_changepoints=0, slope_sd=0.05)` + annual order 3 + weekly order 2 + `UniformConstant(-1.5,1.5)`? (2) approve bounds `[-1.5,1.5]` vs tighter `[-1,1]`? (3) confirm 200-building frozen subset, true-coordinate context rule, and drop units with <2 origins (aiming ≥30 buildings)?
