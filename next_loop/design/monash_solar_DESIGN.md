# Model & prior design — Monash solar PV (`monash_solar`, `A3_solar`, `T05_monash_solar`)

**Status: DRAFT PROPOSAL FOR HUMAN APPROVAL — NO EXPERIMENTS RUN.** No target outcome inspected. Common rules are in `next_loop/design/DESIGN_COMMON.md`. Target = daily energy per PV station aggregated within local calendar day from 10-minute output; model frequency **daily**. Context = NASA POWER daily `ALLSKY_SFC_SW_DWN` irradiance at the Alabama site, 1981 onward, cut at `origin − 1d` (single primary context; T2M optional only if justified later, not in headline). Target history **91 days**; T1 horizon **91 days** (two non-overlapping origins per station supported by one year); T2 365-day only as 1-origin sensitivity where supported. `maxabs`/individual training scaling; additive daily energy model.

**Pooling regime (human clarification): shared long context.** The **same NASA irradiance context is the long time series for all short series (PV stations)**. Therefore, in addition to context→target transfer, **partial pooling is used across all short series as well**: the target model is fitted jointly across all eligible stations as one shared-context partial-pooling panel. **TimeSeers-like** = the same joint panel with partial pooling across stations and no transfer; **Vangja + partial pooling + transfer** = the same panel plus transfer from the shared irradiance posterior. Confirm exact scope at `/explain`.

## Data scaling and justification

- **Target y:** daily PV energy (nonnegative) is scaled **individually with `maxabs` using each station's 91-day training window only**, keeping zero/solar-energy reference and mapping stations roughly to `[0,1]`. Individual scaling is required for the shared-context joint panel because stations differ in capacity/cloudiness; it lets them share the normalized priors and partial-pooling structure without large stations dominating. `minmax` would shift each station by its training minimum (changing zero/intercept semantics), z-scoring would erase the physical zero/reference expected by the additive normalized model and priors, and global scaling would let high-capacity stations dominate.
- **Context y:** NASA daily irradiance at the Alabama site (nonnegative) is scaled **individually with `maxabs` over the long context window only**; the shared context scaling is reused for all stations while each station keeps its own target `y` scaling. Time uses shared `t_scale_params` normalized to the context window `[context_start, origin−1]`.
- **No leakage/back-transform:** scalers use only historical windows ending `origin−1`; no test horizon enters scaling. Forecasts are inverse-scaled to daily energy for plots/metrics; baselines/metrics use raw original units. Scaling is fixed pre-approval and tested later in scaling-sensitivity methodology.

## 1. Common-sense mechanism and expected sign/phase

Solar PV output is governed by solar geometry and irradiance: both irradiance and PV energy peak in summer and share the same annual phase, with strong positive day-to-day response to sunlight/clouds. This is the benchmark's **positive control**: the relationship is known **positive and in-phase**, not anti-phase. There is **no expected secular trend** (fixed installed capacity; negligible degradation over target window) and **no weekly/behavioral cycle** in daily solar generation (weekends do not change sunlight). Use an **identity-centered positive-bounded `UniformConstant(0.5,1.5)`** on annual Fourier only to adapt amplitude between normalized irradiance and normalized PV energy; no sign flip, no weekly term, no trend.

## 2. Long context vs short target models

**Long context (NASA POWER irradiance × origin; one series, complete pooling; NUTS):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete")
+ FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.3,
                     pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
```

44+ years of daily irradiance identify the smooth annual solar cycle; no trend, no weekly term.

**Short target (all eligible stations jointly as one shared-context partial-pooling panel × origin; transfer from the shared irradiance posterior; MAP grid):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.25, pool_type="partial", shrinkage_strength=100)
+ UniformConstant(lower=0.5, upper=1.5, pool_type="partial", shrinkage_strength=100)
  * FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.25,
                       pool_type="partial", tune_method="prior_from_idata",
                       loss_factor_for_tune=1.0, shrinkage_strength=100, shift_for_tune=False)
```

No weekly Fourier, no linear trend: neither is physically expected; adding them would fit weather noise on 91 days. Positive UniformConstant preserves in-phase sign and scales amplitude; additive normalized daily energy.

## 3. Decision justification

| Decision | Choice | Justification |
|---|---|---|
| Trend | **`FlatTrend`** (no slope/changepoints) | PV capacity fixed; panel degradation negligible relative to weather; a 91-day slope would mostly fit clouds, not physical trend. |
| Annual seasonality | Context & target order 3, transferred | Smooth solar-geometry annual cycle; 44-year context identifies shape; 6 coefficients avoid high-frequency weather overfit. |
| Weekly seasonality | **None** | Daily solar generation has no behavioral weekday/weekend seasonal physics; weekend/weekday difference is noise. |
| Additive/multiplicative | **Additive** normalized energy | PV energy responds approximately linearly to irradiance; additive seasonal curve on maxabs scale natural; no log transform. |
| Sign/scale | Identity-centered positive **`UniformConstant(0.5,1.5)`** on annual | Irradiance and PV output are physically in-phase; preserve positive sign while adapting normalized amplitude between context and target; with `shrinkage_strength=100` this partial `UniformConstant` is effectively a strongly pooled near-shared amplitude multiplier across units. |
| Pooling | Context complete; **joint target panel with partial pooling across all stations/short series** (`shrinkage_strength=100`) + shared-context transfer | One irradiance context is shared by all stations; partial pooling across short series borrows strength while allowing station heterogeneity; TimeSeers-like is this panel without transfer, Vangja + partial pooling + transfer adds transfer. |
| Priors | `DESIGN_COMMON.md` defaults: context intercept `N(.5,.3)`, beta `N(0,.3)`; target intercept `N(.5,.25)`, beta_sd .25, noise `HalfNormal(.5)` | Weakly informative scaled priors; validated context-only; no target tuning. |

## 4. Dataset-specific notes and open questions

- Transfer leaf order: `FlatTrend` idx0 + annual Fourier idx1 on both sides (same component classes); verify `fs_1 - beta` shape (6) and `t_scale_params` equality before full fit.
- One year of target data limits T1 origins to 2 and T2 sensitivity; report origin/unit counts; no expansion with post-2019 data in this design.
- Risks: clouds/aerosols cause high residual variance; additive Gaussian noise may be heteroskedastic near low irradiance; stations are spatially correlated in Alabama—treat blocks honestly, no independent-unit overclaim. If fit-free screening finds zeros/constant stations, record/exclude per pre-registered rules.
- **Questions for approval:** (1) approve FlatTrend (no trend), annual order 3, **no weekly term**, identity-centered positive `UniformConstant(0.5,1.5)` for solar? (2) approve additive `maxabs` daily energy on 10-minute→daily aggregated output? (3) keep single irradiance context (not T2M second component) for headline?
