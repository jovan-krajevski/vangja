# Model & prior design — Melbourne pedestrian counts (`melbourne_pedestrian`, `A7_pedestrian`, `T02_melbourne_pedestrian`)

**Status: DRAFT PROPOSAL FOR HUMAN APPROVAL — NO TEST-HORIZON OUTCOMES INSPECTED.** No target-horizon outcome was used. Common rules are in `DESIGN_COMMON.md`. This proposal supersedes the archived raw-temperature design `melbourne_pedestrian_DESIGN_old.md`. It keeps the pre-registered **nonlinear comfort index** derived from daily maximum temperature and adds a **`log1p` target transform**, weekly Fourier order 3, moderate target partial pooling (`shrinkage_strength=10`), and a positive `UniformConstant(0.01,0.4)` annual-transfer scale selected in training-only iterations. Hourly sensor counts are aggregated to **local calendar-day totals** (≥18 valid hours/day); primary analysis truncated at **2019-12-31** to avoid the 2020 COVID collapse. Target history **91 days**; T1 horizon **91 days**, T2 **365 days**; quarterly origins as supported. All metrics/plots/baselines remain on raw pedestrian counts.

**Pooling regime (human clarification): shared long context.** The **same Melbourne comfort-index series is the long context for all short series (sensors)**. Therefore, in addition to context→target transfer, **partial pooling is used across all short series as well**: the target model is fitted jointly across all eligible sensors as one shared-context partial-pooling panel. **TimeSeers-like** = the same joint panel with partial pooling across sensors and no transfer; **Vangja + partial pooling + transfer** = the same panel plus transfer from the shared comfort-index posterior. Confirm exact scope at `/explain`.

## Data scaling and justification

- **Target y (data transformation):** daily pedestrian counts (nonnegative) are transformed as `y* = log1p(y)` before model fitting, then scaled **individually with `maxabs` using each sensor's 91-day training window only**. Predictions are inverse-transformed with `expm1`, clipped at 0, and all training metrics, plots, forecasts and baseline comparisons are reported in **raw counts**. The log transform reflects multiplicative/heteroskedastic count behavior and makes the additive Vangja model multiplicative on raw counts; it also guarantees nonnegative raw forecasts. `maxabs` scaling preserves the physical zero reference on the transformed scale and makes sensors comparable without letting large sensors dominate; `minmax` would shift the zero reference and z-scoring would change the prior/intercept semantics. Fit-free screening flags constant/zero-maximum sensors and records failures/exclusions rather than creating invalid scaling.
- **Context y:** a deterministic **comfort index** derived from NASA POWER daily maximum `T2M_MAX` at Melbourne over a trailing 10-year window ending at `origin−1` (e.g. 2008-01-01..2017-12-31, n=3,653, for origin 2018-01-01):
  \[
  C_t=\exp\!\left(-\frac{(T^{\max}_t-20^\circ\mathrm{C})^2}{2(5^\circ\mathrm{C})^2}\right)\in(0,1].
  \]
  The centre \(20^\circ\mathrm{C}\) and width \(5^\circ\mathrm{C}\) are fixed before target outcomes; they encode the domain expectation that outdoor walking is most comfortable in mild weather (roughly 15–25°C) and declines when too cold or too hot. The derived series is nonnegative with maximum 1 at the reference temperature, so `maxabs` scaling over the long historical context window preserves its natural scale and reference; no target values or test truth inform the transform. The raw NASA `T2M_MAX` cache and deterministic transform parameters are preserved in provenance; only the trailing 10-year context window ending at `origin−1` is used for fitting.
- **Time scaling / leakage:** context and target time use shared `t_scale_params` normalized to the context window `[context_start, origin−1]`; all scaling parameters and the comfort transform use only historical data through `origin−1`, never the test horizon. Forecasts are inverse-scaled and inverse-transformed back to raw counts for plots/metrics; baselines and metrics use raw original counts. Scaling and the context/target transforms are fixed pre-approval and checked later in methodology.

## 1. Common-sense mechanism and expected sign/phase

Outdoor pedestrian activity is expected to be **non-monotonic** in daytime maximum temperature: low in cold/wet winter, low during excessively hot summer days, and highest in mild conditions; this creates a bimodal annual activity pattern with spring and autumn peaks. The comfort transform \(C_t\) encodes this “just right” mechanism without using target outcomes: using daily maximum temperature makes the seasonal comfort profile peak in mild spring/autumn rather than at the hottest summer days. Strong **weekly commuter vs weekend** pattern is expected. Sensor-specific growth/decline is plausible. The target's annual amplitude relative to the comfort index is expected to be **positive** (higher comfort → more walking), so the annual Fourier term is multiplied by a positive `UniformConstant(0.01,0.4)`. The positive range is aligned to the log1p target scale: on the transformed/maxabs target scale the context Fourier prior has a large normalized amplitude, so bounds `[0.01,0.4]` allow plausible log-scale annual amplitudes without sign flips or implausible 10×+ seasonal swings; the bounds were refined in training-only iterations.

## 2. Long context vs short target models

**Long context (Melbourne comfort index \(C_t\) × origin; one series, complete pooling; NUTS):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete")
+ FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.3,
                     pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
```

10 years of local daily-maximum temperature identify the smooth annual comfort cycle, including the semiannual content; the context series is the pre-registered comfort index on the trailing 10-year window, not raw temperature. No weekly term (weather has no weekday cycle); no trend.

**Short target (all eligible sensors jointly as one shared-context partial-pooling panel × origin; fit on `log1p(y)`, inverse to raw counts; transfer from shared comfort-index posterior; MAP grid):**

```python
LinearTrend(n_changepoints=0, changepoint_range=0.8, slope_mean=0.0, slope_sd=0.05,
            intercept_mean=0.5, intercept_sd=0.25, delta_side="right",
            pool_type="partial", delta_pool_type="partial", tune_method=None,
            delta_tune_method=None, loss_factor_for_tune=0.0, shrinkage_strength=10)
+ UniformConstant(lower=0.01, upper=0.4, pool_type="partial", shrinkage_strength=10)
  * FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.25,
                       pool_type="partial", tune_method="prior_from_idata",
                       loss_factor_for_tune=1.0, shrinkage_strength=10, shift_for_tune=False)
+ FourierSeasonality(period=7, series_order=3, beta_mean=0.0, beta_sd=0.25,
                    pool_type="partial", tune_method=None, loss_factor_for_tune=0.0,
                    shrinkage_strength=10)
```

## 3. Decision justification

| Decision | Choice | Justification |
|---|---|---|
| Target transform | **`log1p`** before fitting; inverse `expm1`, clip ≥0; raw-scale reporting | Counts are nonnegative and heteroskedastic/multiplicative; log1p improved training-only fit and forecast sanity over raw additive counts and removes negative raw forecasts. |
| Context transform | **Gaussian comfort index** centered at 20°C with width 5°C on daily maximum `T2M_MAX` | Outdoor activity is expected to be low when too cold and too hot; daily maximum captures daytime heat; the transform yields a bimodal annual comfort profile whose Fourier shape target transfer can inherit. Parameters are fixed a priori and recorded in provenance. |
| Trend | `LinearTrend(n_changepoints=0)`, `slope_sd=0.05`, partial | Sensor growth/decline/events and city change plausible; 91 days supports conservative single slope only; avoids inherited FlatTrend. |
| Annual seasonality | Context and target order 3 on comfort index; transferred | Smooth comfort cycle including semiannual (spring/autumn) content; transfer supplies the shape from 10 years of local context instead of one quarter of target history. |
| Weekly seasonality | Target-only period 7 order 3, partial, no transfer | Strong weekday commuter vs weekend leisure cycle identifiable across 13 weeks; order 3 gave better training-only fit than order 2/4 on log targets; weather/comfort context has no behavioral weekly cycle. |
| Additive/multiplicative | **Additive on `log1p` target** = multiplicative on raw counts | Daily counts are positive/multiplicative in weekly and seasonal amplitude; log-additive effects avoid constant absolute seasonal swings and nonnegative raw predictions. |
| Sign/scale | **Positive `UniformConstant(0.01,0.4)` on annual Fourier** | Comfort→outdoor-activity sign expected positive; the range aligns the context Fourier amplitude with log1p target scaling (normalized target scale ~log counts), preventing implausible seasonal swings while allowing mild attenuation; with `shrinkage_strength=10` target partial pooling moderately pools sensor seasonal shapes/amplitude toward shared values (between strong pooling and near-individual fits). |
| Pooling | Context complete; **joint target panel with partial pooling across all sensors/short series** (`shrinkage_strength=10`) + shared-context transfer | One Melbourne comfort series is shared by all sensors; moderate partial pooling shrinks sensor heterogeneity toward shared seasonal/trend values on log counts while sharing context transfer; TimeSeers-like is this panel without transfer, Vangja + partial pooling + transfer adds transfer; natural-short sensors remain eligible only via coverage/origin gate. |
| Priors | `DESIGN_COMMON.md` defaults on maxabs-scaled transformed target: context intercept `N(.5,.3)`, beta `N(0,.3)`; target intercept `N(.5,.25)`, slope `N(0,.05)`, beta_sd .25, noise `HalfNormal(.5)` | Weakly informative, domain-scaled; no target-outcome tuning; context-only prior predictive/sensitivity/convergence/PPC planned. |

## 4. Dataset-specific notes and open questions

- **Raw-to-context transform:** compute \(C_t=\exp(-\tfrac12((T2M\_MAX_t-20)/5)^2)\) from NASA POWER daily maximum T2M_MAX (Melbourne coordinates) over the trailing 10-year window ending at `origin−1d` (n=3,653 at origin 2018-01-01); the raw T2M_MAX cache and transform parameters are retained in provenance. Context artifacts and audit context arms (`context_X`, `context_N`) use \(C_t\); target-counts controls (`context_S`, `context_P`, `context_A`) are unchanged local target series.
- **Raw-to-target transform:** `log1p` applied after the training-only cutoff to each sensor's 91-day training window; inverse `expm1` clipped at 0 before any raw-count metric/plot/baseline comparison. No test-horizon values enter fitting, scaling, or transform selection.
- Transfer leaf order: context `FlatTrend` idx0 + annual Fourier idx1; target `LinearTrend` idx0 + annual Fourier idx1 + weekly idx2; verify `fs_1 - beta` shape (6) and `t_scale_params` equality before full fit.
- Natural-short sensors (<2 years pre-origin history) are eligible only if they meet the same ≥2 origins/coverage gate; sensor relocations/zeros go to screening/failures and counts; no silent drops.
- Risks: events/holidays/sensor relocations add non-weather variance; order-3 Fourier cannot represent them (report as limitations, no post-hoc harmonic tuning). The comfort transform captures a **seasonal-average** mild-temperature preference; it does not model day-to-day temperature anomalies or humidity/rain, which would require an explicit exogenous response component and are outside this design. Daily counts remain noisy/heteroskedastic; log1p and bounded positive annual transfer were selected on training-only diagnostics, not test outcomes.
- **Questions for approval:** (1) approve the pre-registered comfort transform \(T^*=20^\circ\mathrm{C}\), width \(5^\circ\mathrm{C}\), Gaussian form on daily maximum `T2M_MAX` as the shared context series? (2) approve the `log1p` target transform with raw-count reporting and inverse `expm1`? (3) approve context/target annual Fourier order 3 with `prior_from_idata`, target weekly order 3, and positive `UniformConstant(0.01,0.4)`? (4) approve target partial pooling with `shrinkage_strength=10` and single-slope `LinearTrend(n_changepoints=0, slope_sd=0.05)`?
