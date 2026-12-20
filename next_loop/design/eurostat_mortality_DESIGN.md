# Model & prior design — Eurostat NUTS3 weekly mortality (`eurostat_mortality`, `A4_mortality`, `T04_eurostat_mortality`)

**Status: DRAFT PROPOSAL FOR HUMAN APPROVAL — NO EXPERIMENTS RUN.** No target outcome inspected. Common rules are in `next_loop/design/DESIGN_COMMON.md`. Target = Eurostat `demo_r_mwk3_t` **weekly deaths** per NUTS3 region (weekly frequency). Context = **peer NUTS3 region** in the same country (deterministic pairing rule, never target itself; national aggregate only as labelled mechanical control), truncated at origin. Target history **13 weeks**; T1 horizon **13 weeks**, T2 **52 weeks**; origins spaced 13 weeks; exclude 2020–2022 COVID regime per report; fit-free screening requires ≥30 eligible regions, ≥2 origins/unit, coverage/min-mean-deaths thresholds. `maxabs`/individual scaling on training only; additive weekly death-count model; no log transform.

**Pooling regime (human clarification): local long-context pair (paired peer region).** Each target region is paired with its own **peer NUTS3 region in the same country** as local long context (deterministic pre-registered pairing; never the target itself; national aggregate only as labelled control), so contexts are local to each pair and partial pooling across target regions is not currently applicable. **Partial pooling is used only between the local long time series (peer region) and the local short time series (target region)**; that local relation is the TimeSeers-like model, and with transfer it is Vangja + partial pooling + transfer. Do not apply or claim cross-region partial pooling; exact pairing/local-pair semantics will be discussed again after `/explain`.

## Data scaling and justification

- **Target y:** weekly all-cause death counts (nonnegative) are scaled **individually with `maxabs` using each region's 13-week training window only**, keeping zero/death-count reference semantics and putting regions roughly on `[0,1]`. Individual scaling prevents large regions from dominating and keeps prior/`UniformConstant` amplitude scales comparable; `minmax` would shift each region by its training minimum, z-scoring would remove the physical level meaning of the normalized intercept/seasonal priors, and global scaling would let populous regions dominate. Small/constant regions failing the min-mean-deaths/coverage screen are recorded as exclusions rather than silently rescaled.
- **Context y:** paired peer-region weekly deaths (nonnegative) are scaled **individually with `maxabs` over the long peer context window only**. Time is on the weekly frequency with shared `t_scale_params` normalized to the context window `[context_start, origin−1]`.
- **No leakage/back-transform:** scaling uses only historical data ending `origin−1` (COVID years excluded from primary origins); no test/future data enter scaling. Forecasts are inverse-scaled back to weekly deaths for plots/metrics; baselines/metrics use raw counts. Scaling is fixed pre-approval and checked later in scaling-sensitivity methodology.

## 1. Common-sense mechanism and expected sign/phase

All-cause mortality in European regions has a strong **winter peak** (cold weather, influenza/respiratory infections, cardiovascular outcomes) and summer trough; a smooth annual cycle plus a secular **ageing/upward trend** in many regions. The long context is a **peer region's weekly deaths in the same country**, so peer and target share the same winter-peak annual phase → **positive annual similarity** (unlike temperature, peer mortality is not anti-phase). Weekly data have no day-of-week cycle (no 7-day Fourier term). Winter severity/reporting/ageing vary by region; use a positive amplitude-scale `UniformConstant(0.5,1.5)` on annual Fourier, no sign flip expected. COVID is a massive regime break excluded from primary origins.

## 2. Long context vs short target models

**Long context (peer region weekly deaths × origin; one series, complete pooling; NUTS):**

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete")
+ FourierSeasonality(period=365.25, series_order=2, beta_mean=0.0, beta_sd=0.3,
                     pool_type="complete", tune_method=None, loss_factor_for_tune=0.0)
```

25 years of peer-region weekly deaths identify the smooth winter-peak shape; annual order 2 (4 coefficients) captures the broad mortality wave; no 7-day term (weekly aggregated data); no trend in context (seasonal shape only, avoid extrapolating ageing trend).

**Short target (per region × origin; local peer-context pair; transfer from paired peer-region posterior; MAP grid):**

```python
LinearTrend(n_changepoints=0, changepoint_range=0.8, slope_mean=0.0, slope_sd=0.05,
            intercept_mean=0.5, intercept_sd=0.25, delta_side="right",
            pool_type="partial", delta_pool_type="partial", tune_method=None,
            delta_tune_method=None, loss_factor_for_tune=0.0, shrinkage_strength=100)
+ UniformConstant(lower=0.5, upper=1.5, pool_type="partial", shrinkage_strength=100)
  * FourierSeasonality(period=365.25, series_order=2, beta_mean=0.0, beta_sd=0.25,
                       pool_type="partial", tune_method="prior_from_idata",
                       loss_factor_for_tune=1.0, shrinkage_strength=100, shift_for_tune=False)
```

No weekly Fourier component (weekly sampling; no weekday cycle). Annual order 2 transferred and positively scaled; single conservative linear slope for local ageing/trend; additive deaths.

## 3. Decision justification

| Decision | Choice | Justification |
|---|---|---|
| Trend | `LinearTrend(n_changepoints=0)`, `slope_sd=0.05`, partial | Ageing/epidemiological trend plausible; 13 weeks cannot identify multiple breaks; weak slope prior; FlatTrend not assumed. |
| Annual seasonality | Context & target order 2, transferred | Mortality winter peak is a broad smooth wave; order 2 (4 coefficients) sufficient and robust for 13-week target; weekly frequency no 7-day term. |
| Weekly seasonality | **None** | Data are weekly totals; no weekday cycle in deaths. Do not add 7-day Fourier to weekly data. |
| Additive/multiplicative | **Additive** weekly counts | Death counts = level + seasonal + trend increments; maxabs individual scaling; no log transform (coverage/min-mean-deaths rule handles small noisy regions). |
| Sign/scale | Identity-centered positive **`UniformConstant(0.5,1.5)`** on annual | Peer region and target share the same winter-peak seasonality (positive sign); allow amplitude differences without sign inversion; with `shrinkage_strength=100` this partial `UniformConstant` is effectively a strongly pooled near-shared amplitude multiplier across units. |
| Pooling | Context complete (single paired-peer series per target pair); **local long–short pair partial pooling only**; **no cross-region pooling** | Each target region has its paired peer-region context, so cross-region partial pooling is not applicable; partial pooling operates only between the local long series and local short series (TimeSeers-like local model; Vangja + partial pooling + transfer adds transfer). Exact pairing/local-pair semantics to confirm after `/explain`. |
| Priors | `DESIGN_COMMON.md` defaults: context intercept `N(.5,.3)`, beta `N(0,.3)`; target intercept `N(.5,.25)`, slope `N(0,.05)`, beta_sd .25, noise `HalfNormal(.5)` | Weakly informative scaled priors; validated context-only; no target tuning. |

## 4. Dataset-specific notes and open questions

- **Weekly seasonal-cap caveat:** Vangja's seasonal-cap gate compares `period` in days (365.25) to twice the observation count (13 weeks → 26), so it fires conservatively on weekly data; report this unit mismatch and do not compare cap effects across frequencies. `loss_factor_for_tune=1.0` is retained as pre-registered, with the caveat documented.
- **COVID/regime exclusions:** exclude 2020–2022 origins from primary; use only as separate stress test if at all. Week 53/ISO week handling in loader; no silent drops. Min mean deaths rule (report default ≥20/week) and ≥80% coverage thresholds to be confirmed at screening; small regions failing → recorded excluded/rejected.
- **Peer context:** deterministic matching within same country/nearby region; never use target itself; national aggregate only labelled mechanical control; record pairing rule/source hashes.
- Transfer leaf order: context `FlatTrend` idx0 + annual Fourier idx1; target `LinearTrend` idx0 + annual Fourier idx1; verify `fs_1 - beta` shape (4) and `t_scale_params` equality.
- **Questions for approval:** (1) approve peer-region long context with annual order 2, no 7-day term, target `LinearTrend(0 cp, slope_sd=0.05)`, identity-centered positive `UniformConstant(0.5,1.5)`, additive? (2) confirm 13-week/52-week horizons, COVID exclusion, min mean deaths ≥20/week and coverage thresholds? (3) confirm no log transform for weekly deaths?
