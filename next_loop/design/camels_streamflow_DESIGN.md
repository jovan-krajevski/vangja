# Model & prior design — CAMELS daily streamflow (`camels_streamflow`, `A6_camels`, `T08_camels_streamflow`)

**Status: DRAFT PROPOSAL FOR HUMAN APPROVAL — NO EXPERIMENTS RUN.** No target outcome inspected. Common rules are in `next_loop/design/DESIGN_COMMON.md`. Target = daily discharge (mm/day) per CAMELS basin (derived compact streamflow-only CSV hashed from Zenodo record 15529996; do not commit ~15 GB raw archive). Context = **peer basin** in the same hydro-climatic region via deterministic pre-registered pairing rule (HUC2 region + nearest centroid/elevation/snow fraction; never target itself); context long peer-basin daily discharge truncated at origin. Target history **91 days**; T1 horizon **91 days**, T2 **365 days**; fit-free screening requires ≥30 eligible basins and ≥2 origins/unit; if fetch/derive exceeds practical local budget, reject/defer with exact reason.

**Transformation proposal (needs approval):** streamflow is positive and strongly right-skewed (near-zero baseflow to flood peaks), so the design proposes **`log1p(y)` for context and target** before `maxabs`/individual scaling, and applies the same `log1p` transform to all baselines, with forecasts back-transformed to raw mm/day for scoring (relative MAE vs raw persistence; no log-of-zero issues). This turns additive Fourier/trend effects into multiplicative/proportional effects on raw flow and stabilizes variance. If the human prefers no transform for simpler baseline/metric comparability, raw-flow model with heavier-tailed noise is the alternative—flag as explicit decision; do not change after fits.

**Pooling regime (human clarification): local long-context pair (paired peer basin).** Each target basin is paired with its **own peer basin in the same hydro-climatic region** as local long context (deterministic pre-registered rule; never the target itself), so contexts are local to each pair and cross-basin partial pooling is not applicable. **Partial pooling is used only between the local long time series (peer basin) and the local short time series (target basin)**; that local relation is the TimeSeers-like model, and with transfer it is Vangja + partial pooling + transfer. Do not apply or claim cross-basin partial pooling; exact pairing/local-pair semantics will be discussed again after `/explain`.

## Data scaling and justification

- **Target y (proposed transform):** daily discharge (mm/day, nonnegative, strongly right-skewed with near-zero baseflow and flood peaks) is proposed to be **`log1p`-transformed, then scaled individually with `maxabs` on each basin's 91-day training window only**. `log1p` stabilizes variance and makes additive seasonal/trend effects approximately proportional on raw flow; `maxabs` after `log1p` preserves the zero-after-log reference and maps basins roughly to `[0,1]` so basins with very different flow magnitudes share normalized priors. `minmax` would shift by training minimum; z-scoring would remove the physical reference and prior interpretation; global scaling would let large-flow basins dominate. If raw flow is approved instead, raw `maxabs` is the fallback with heavier tails/outliers flagged; do not switch transform after fits. Same `log1p` transform (if approved) applies to context and all baselines, with forecasts back-transformed to raw mm/day for scoring so metrics use original units.
- **Context y:** paired peer-basin daily discharge uses the same approved transform and **`maxabs` over the long peer context window only**. Time uses shared `t_scale_params` normalized to the context window `[context_start, origin−1]`.
- **No leakage/back-transform:** scalers/transform use only historical data ending `origin−1`; no test horizon enters scaling. Forecasts are back-transformed/inverse-scaled to raw mm/day for plots and Relative MAE/metrics; baselines also fitted/scored consistently on raw units after same transform/back-transform. Scaling is fixed pre-approval and checked later in scaling-sensitivity methodology.

## 1. Common-sense mechanism and expected sign/phase

Streamflow has a seasonal hydrological cycle driven by precipitation, snow accumulation/melt, evapotranspiration and catchment storage. Snow-dominated basins have a strong spring/summer snowmelt peak; rainfall-dominated basins have wet-season peaks; neighboring basins in the same hydro-climatic region share similar timing and response, so peer and target streamflow profiles are expected **in-phase** (positive annual similarity) — same variable, same season. No weekly behavioral seasonality is expected (river flow does not know weekends; dam operations may create steps; flag/record regulated basins). Long-term trends are generally weak/stationary over 1980–2014; regulated/trending basins are a heterogeneity risk. Use an identity-centered positive `UniformConstant(0.5,1.5)` only to adjust amplitude, no sign flip.

## 2. Long context vs short target models

**Long context (peer basin streamflow × origin; one series, complete pooling; NUTS; on approved `log1p` transform):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete")
+ FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.3,
                     pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
```

35 years of peer-basin daily streamflow identify the seasonal hydrograph; no weekly term; no linear trend in context (avoid extrapolating drift; peer shape supplies seasonal timing).

**Short target (per basin × origin; local peer-context pair; transfer from paired peer-basin posterior; MAP grid):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.25, pool_type="partial", shrinkage_strength=100)
+ UniformConstant(lower=0.5, upper=1.5, pool_type="partial", shrinkage_strength=100)
  * FourierSeasonality(period=365.25, series_order=3, beta_mean=0.0, beta_sd=0.25,
                       pool_type="partial", tune_method="prior_from_idata",
                       loss_factor_for_tune=1.0, shrinkage_strength=100, shift_for_tune=False)
```

No weekly component (no behavioral weekly cycle; dam operations not a regular weekly Fourier term). Additive on `log1p`-flow (proportional multiplicative on raw flow after back-transform); positive UniformConstant preserves same-variable seasonal sign. `FlatTrend` default because streamflow is treated as stationary over 91 days and local trends are easily noise; a single-slope `LinearTrend(0 cp, slope_sd=0.05)` is an open alternative if the human prefers capturing local drift.

## 3. Decision justification

| Decision | Choice | Justification |
|---|---|---|
| Trend | **`FlatTrend`** (alternative: `LinearTrend(0 cp)` flagged) | No strong secular discharge trend expected over 91 days; stationarity avoids trend extrapolation; if human wants local drift, switch before approval. |
| Annual seasonality | Context & target order 3, transferred | Snowmelt/rainfall hydrograph can be asymmetric/sharp; order 3 captures smooth annual cycle; context 35y identifies; target 91d needs transfer. |
| Weekly seasonality | **None** | No behavioral weekly cycle in river discharge; regulated dam operations are not modeled by a regular weekly Fourier term. |
| Additive/multiplicative | **Proposed `log1p` + additive** (raw additive alternative flagged) | Discharge positive/right-skewed; `log1p` + additive on normalized scale is standard hydrology and gives proportional effects after back-transform; same transform for all arms/baselines to keep comparison fair. |
| Sign/scale | Identity-centered positive **`UniformConstant(0.5,1.5)`** on annual | Peer and target are the same variable/region; same seasonal timing expected; scale adapts amplitude, no sign flip; with `shrinkage_strength=100` this partial `UniformConstant` is effectively a strongly pooled near-shared amplitude multiplier across units. |
| Pooling | Context complete (single paired-peer series per target pair); **local long–short pair partial pooling only**; **no cross-basin pooling** | Each target basin has its paired peer-basin context, so cross-basin partial pooling is not applicable; partial pooling operates only between the local long series and local short series (TimeSeers-like local model; Vangja + partial pooling + transfer adds transfer); pairing rule pre-registered. Exact pairing/local-pair semantics to confirm after `/explain`. |
| Priors | `DESIGN_COMMON.md` defaults: context intercept `N(.5,.3)`, beta `N(0,.3)`; target intercept `N(.5,.25)`, beta_sd .25, noise `HalfNormal(.5)` | Weakly informative scaled priors; validated context-only; no target tuning. |

## 4. Dataset-specific notes and open questions

- **Transformation/baseline handling:** if `log1p` approved, apply same transform to all baselines on identical splits, back-transform forecasts to raw mm/day, and compute metrics on raw target vs raw persistence (document exact formula); baseline fallback/failures counted. If not approved, use raw flow with maxabs and note heavy tails/outliers; no post-hoc transform switch.
- **Peer pairing:** deterministic HUC2 + nearest centroid/elevation/snow-fraction rule; never target itself; record pairing/source hashes and units; if no peer qualifies for a basin, drop/count or reject dataset per pre-registered thresholds. Regulated basins/ice-affected/missing records flagged; ≥80% coverage rule; min-flow/zero handling recorded.
- **Heavy fetch:** ~15 GB archive; derive compact streamflow-only CSV, hash, discard raw archive after deriving (or keep cache with hash); if impractical within local budget, reject/defer with exact reason and continue.
- Transfer leaf order: `FlatTrend` idx0 + annual Fourier idx1 both sides; verify `fs_1 - beta` shape (6), `t_scale_params` equality before full fit.
- **Questions for approval:** (1) approve `log1p` transform for context/target/all baselines with back-transformed raw-scale scoring, or keep raw flow? (2) approve FlatTrend target (stationary 91d) + annual order 3 + identity-centered positive `UniformConstant(0.5,1.5)`, no weekly term? (3) approve peer-basin pairing rule and heavy-download budget policy before any download/fit.
