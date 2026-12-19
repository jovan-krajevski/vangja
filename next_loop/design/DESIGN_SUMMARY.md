# Stage 0 design summary — model/prior proposals for all queued datasets

**Status: DRAFT FOR HUMAN APPROVAL — NO EXPERIMENTS RUN.** The previous T01 OPSD, T02 Melbourne, and partial T03 ozone runs were **discarded**; workspace reset to clean slate. No target-horizon outcomes were used for these proposals. **The loop is paused at the approval gate: T01–T08 cannot run until the human approves these exact files via `next_loop/design/APPROVAL.json`.**

The design reasoning is based on `paired_time_series.md`, the datasets' known physical/behavioural mechanisms, and the current Vangja API. Each dataset has a dedicated MD in this directory; common prior/validation rules are in `DESIGN_COMMON.md`.

## Summary table

| Dataset (slug) | Data/frequency | Long context model | Short target trend | Seasonalities | Additive vs multiplicative | Sign/scale component | Key prior/component decisions |
|---|---|---|---|---|---|---|---|
| OPSD load (`opsd_load`) | hourly → **local daily** MW; 91d target; 91/365d horizons | `FlatTrend + annual Fourier(order 3)`, complete pooling, NUTS | `LinearTrend(n_changepoints=0, slope_sd=0.05, partial)` | annual order 3 (transferred) + weekly order 2 (target-only) | additive load | **`UniformConstant(-1,1)` on annual Fourier** (winter heating load is anti-phase with summer temperature; allows sign flip/scale per country) | context intercept N(.5,.3), beta N(0,.3); target intercept N(.5,.25), slope N(0,.05), beta_sd .25, partial shrinkage 4, noise HalfNormal(.5) |
| Melbourne pedestrian (`melbourne_pedestrian`) | hourly → **local daily** counts; 2019 cohort, exclude 2020 COVID | `FlatTrend + annual Fourier(order 3)`, complete, NUTS | `LinearTrend(n_changepoints=0, slope_sd=0.05, partial)` | annual order 3 transferred + weekly order 2 target-only | additive counts | positive **`UniformConstant(0,2)`** on annual Fourier (warmer/drier → outdoor activity, expected in-phase) | same weak `maxabs`-scaled priors as COMMON |
| EPA ozone (`epa_ozone`) | daily MDA8 ppm; 91d target; 91/365d | `FlatTrend + annual Fourier(order 3)`, complete, NUTS | `LinearTrend(n_changepoints=0, slope_sd=0.05, partial)` | annual order 3 transferred + weekly order 2 target-only | additive concentration | positive **`UniformConstant(0,2)`** on annual Fourier (heat/sunlight → photochemical ozone, in-phase) | same weak scaled priors |
| Eurostat mortality (`eurostat_mortality`) | **weekly** deaths; 13w target/horizon; exclude 2020–22 COVID | peer-region `FlatTrend + annual Fourier(order 2)`, complete, NUTS | `LinearTrend(n_changepoints=0, slope_sd=0.05, partial)` | annual order 2 transferred; **no weekly term** | additive deaths | positive **`UniformConstant(0,2)`** on annual Fourier (peer and target share winter peak) | same weak scaled priors; note weekly seasonal-cap gate unit caveat |
| Monash solar (`monash_solar`) | 10-min → **daily** energy; 2 T1 origins | irradiance `FlatTrend + annual Fourier(order 3)`, complete, NUTS | **`FlatTrend`** (fixed capacity; no trend) | annual order 3 transferred; **no weekly term** (no behavioral weekly cycle) | additive energy | positive **`UniformConstant(0,2)`** (irradiance→PV in-phase physics) | same weak scaled priors |
| BuildingsBench (`buildingsbench`) | hourly → **daily** kWh; frozen 200-building subset | true-location T2M `FlatTrend + annual Fourier(order 3)`, complete, NUTS | `LinearTrend(n_changepoints=0, slope_sd=0.05, partial)` | annual order 3 transferred + weekly order 2 target-only | additive load | **`UniformConstant(-1.5,1.5)`** on annual Fourier (heating vs cooling sign varies by building/climate) | same weak scaled priors; verify true `actual_location` coordinates |
| Bike-share (`bike_share`) | trips → **daily** rides; exclude 2020 collapse | city T2M `FlatTrend + annual Fourier(order 3)`, complete, NUTS | `LinearTrend(n_changepoints=0, slope_sd=0.10, partial)` | annual order 3 transferred + weekly order 2 target-only | additive rides (multiplicative/log alternative flagged) | positive **`UniformConstant(0,2)`** (warmer weather → more cycling, in-phase) | same weak scaled priors |
| CAMELS streamflow (`camels_streamflow`) | daily discharge; peer basins; heavy fetch | peer-basin `FlatTrend + annual Fourier(order 3)` on proposed `log1p` flow, complete, NUTS | **`FlatTrend`** (stationary over 91d) | annual order 3 transferred; no weekly | **proposed `log1p` + additive** (flagged for approval; multiplicative raw-flow effect) | positive **`UniformConstant(0,2)`** (same-variable peer basins in-phase) | same weak scaled priors |

## Cross-cutting design rationale

- **Why this was redone:** the discarded run used `FlatTrend + annual Fourier` without the smart-home sign-flipping `UniformConstant`, despite the known heating-vs-temperature anti-phase in OPSD; it also inherited FlatTrend without justification. That was a model-design failure; results were discarded, workspace reset, and no outcomes are used here.
- **Long context vs short target:** context is a single long series per context cluster/origin, so complete pooling fits one coherent annual shape; target is short (91 days or 13 weeks) and uses partial pooling across units plus a conservative trend/seasonal structure. Context/target leaf order and transfer key shape will be sanity-checked before any full fit.
- **Trend is deliberate per dataset:** no inherited `FlatTrend` default. OPSD, Melbourne, ozone, BuildingsBench and bike-share get `LinearTrend(n_changepoints=0)` with weak conservative slope priors; solar gets `FlatTrend` (fixed capacity physics); CAMELS gets `FlatTrend` (stationary 91-day flow); mortality gets a single-slope conservative LinearTrend for ageing/local trend. No 25-changepoint target default is used on 91-day or 13-week targets.
- **Seasonalities:** annual Fourier order 3 (smooth annual shape) for daily datasets; order 2 for weekly mortality; weekly order 2 only where a behavioral weekday/weekend cycle is plausible (electricity, pedestrian, ozone, buildings, bike-share) and omitted for solar, weekly mortality, streamflow.
- **Additive vs multiplicative:** additive on `maxabs`-individual scale for all datasets in the primary design (baseload + additive increments; preserves transfer-prior semantics and baseline comparability). CAMELS proposes `log1p` + additive to handle strong skew (multiplicative on raw flow after back-transform); multiplicative `**` alternatives are flagged as open questions for bike-share/CAMELS rather than silently introduced.
- **Sign/scale constants from domain mechanism:** OPSD `[-1,1]` and BuildingsBench `[-1.5,1.5]` allow sign inversion/amplitude scale where heating vs cooling makes sign uncertain; positive `[0,2]` for known in-phase relationships (pedestrian, ozone, solar, mortality peer, bike-share, streamflow); no arbitrary sign flip where physics fixes positive sign.
- **Priors:** weak, a priori, `maxabs`-scaled choices (`N(0.5,0.3)` context intercept; `N(0,0.3)` context Fourier coefficients; target intercept `N(0.5,0.25)`; slope `N(0,0.05)`/`N(0,0.10)`; target beta_sd 0.25; partial shrinkage 4; noise `HalfNormal(0.5)`). They are **not** claimed to be learned/tuned; they will be validated context-only with prior predictive, 0.5×/2× sensitivity, convergence gate and PPC. If a check fails, we stop and ask for a design amendment.
- **No development origin:** all origins remain held-out; no test-horizon tuning; any design edit invalidates human approval.

## Open decisions for human review

1. OPSD: approve `UniformConstant(-1,1) * annual Fourier`, annual order 3, weekly order 2, `LinearTrend(n_changepoints=0, slope_sd=0.05)`?
2. Melbourne / ozone / bike-share: approve positive `UniformConstant(0,2)`, annual order 3 + weekly order 2, single-slope LinearTrend (`slope_sd=0.05`, bike `0.10`), additive counts/concentrations/rides?
3. Eurostat mortality: approve peer-region context, weekly annual order 2 with **no weekly term**, LinearTrend 0 changepoints, positive `UniformConstant(0,2)`, and confirm min-mean-deaths/COVID exclusion thresholds?
4. Monash solar: approve **FlatTrend (no trend)**, annual order 3 only, no weekly term, positive `UniformConstant(0,2)`?
5. BuildingsBench: approve `UniformConstant(-1.5,1.5)` and annual order 3 + weekly order 2 + LinearTrend 0 changepoints; confirm 200-building subset and true-coordinate context rule?
6. CAMELS: decide `log1p` + additive vs raw-flow model (and matching baseline transform), peer pairing rule, and heavy-download budget policy.
7. Cross-cutting: confirm Fourier orders (annual 3 except mortality 2), partial shrinkage 4, slope prior scales, and weak priors subject to context-only validation checks.

## Approval commands

```bash
uv run python -m next_loop.design status
uv run python -m next_loop.design approve --note "Reviewed and approved model/prior designs"
```

No evaluation task (`T01`–`T08`) can start until `next_loop/design/APPROVAL.json` exists and its hashes match all design files.
