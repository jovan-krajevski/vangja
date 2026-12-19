# Common design rules — priors, validation and no-experiment gate

**Status: DRAFT FOR HUMAN APPROVAL — NO EXPERIMENTS HAVE BEEN RUN.** These proposals use `paired_time_series.md`, domain common sense, and the current Vangja API/components. No target-horizon outcomes were inspected; the previous T01/T02/partial-T03 results were discarded and are not used. **No Vangja fit, baseline forecast, or target evaluation is permitted until the human approves the exact design files via `next_loop/design/APPROVAL.json`.**

## Scaling and prior conventions

All parameter priors below are in **`maxabs`/individual scaled units**: each series is divided by its own training-window maximum absolute value, so positive series lie in `[0,1]` (temperature contexts can span roughly `[-0.7, 1]`). These are **a priori weakly informative choices** justified from domain scale/range reasoning; they are **not** copied from the discarded run, not learned from target outcomes, and not tuned on the test set. The context-only Bayesian workflow (prior predictive, 0.5×/2× prior-scale sensitivity, NUTS convergence, context PPC) is a validation/repair gate; if a check fails, stop and ask for a human-approved design amendment rather than silently changing the model.

### Long-context model priors (single long series per context cluster × origin; complete pooling)

| Parameter | Prior (scaled units) | Justification |
|---|---|---|
| `FlatTrend` intercept | `Normal(0.5, 0.3)` | `maxabs`-scaled level lies in/near `[0,1]`; weak prior covers plausible levels and is dominated by the long context (37–45 years for weather, 25–35 years for peer/aggregate). |
| Annual Fourier coefficients (`beta`, 6 coefficients for order 3; 4 for order 2 weekly-mortality) | `Normal(0, 0.3)` each | Normalized annual amplitudes are typically O(0.1–0.5); deliberately weak (avoids the absurdly wide `beta_sd=1.0` of the discarded run) but not over-constraining. |
| Noise `sigma` | `HalfNormal(0.5)` | Allows residual scatter around the normalized context curve; individual noise pooling (single context series). |
| Context slope/changepoint priors | None (`FlatTrend`) | Weather/peer context is used for a smooth annual shape; no linear trend is fit to avoid extrapolating climate/ageing/economic drift. If a dataset design uses `LinearTrend` for context, it is stated explicitly in that file. |

### Short-target model priors (per unit × origin; transfer from the approved context posterior)

| Parameter | Prior (scaled units) | Justification |
|---|---|---|
| Intercept | `Normal(0.5, 0.25)` | Weakly covers normalized level; partial pooling (`shrinkage_strength=4`) lets units differ while sharing a prior. |
| Linear trend slope (when `LinearTrend` is chosen; `n_changepoints=0`) | `Normal(0, 0.05)` (bike-share: `Normal(0, 0.10)`) | A 91-day history cannot identify multiple changepoints; slope prior limits expected drift to ≈±0.1 (±0.2 for bike-share) maxabs units over the training window, preventing wild 91/365-day extrapolation. No changepoint deltas (`n_changepoints=0`, `delta_side="right"` for consistency). |
| Annual Fourier coefficients | `prior_from_idata` from the approved context posterior; `beta_sd=0.25` heterogeneity scale; partial pooling `shrinkage_strength=4`; `loss_factor_for_tune=1.0` | The context posterior supplies seasonal shape; moderate partial pooling lets target units adapt while sharing; the one-sided amplitude cap guards short-history blow-up. |
| Target annual Fourier without transfer (`vangja_notransfer` / `vangja_target_only`) | `Normal(0, 0.25)`, partial for `notransfer`, individual for `target_only` | Weakly informative heterogeneity around zero; 91 days alone cannot identify a smooth annual curve—the context transfer is the mechanism under test. |
| Weekly Fourier (only where a behavioral 7-day cycle is plausible) | `beta_sd=0.25`, partial pooling `shrinkage_strength=4`, `tune_method=None`, `loss_factor_for_tune=0.0` | 91 days contain 13 weekly cycles, so a weekly cycle is identifiable; no context weekly transfer (weather/peer contexts generally lack behavioral weekly structure). |
| `UniformConstant` (sign/scale of annual component, where used) | Prior = uniform bounds stated per dataset (e.g. `[-1,1]` for plausible sign inversion; `[0,2]` for known-positive amplitude scaling; `[-1.5,1.5]` for heating/cooling sign mix); `pool_type="partial"`, `shrinkage_strength=4` | Bounds encode domain mechanism: allow sign inversion only where heating/cooling or unknown sign requires it; preserve known-positive physics; scale up to 2× allows amplitude mismatch after per-series `maxabs` normalization. |
| Noise `sigma` | `HalfNormal(0.5)`, individual pooling | Allows residual scatter around the normalized target curve. |

### Inference and validation plan (after approval, never target tuning)

- **Context NUTS:** `nutpie` CPU, 2 chains × 1000 draws + 1000 tune, `target_accept=0.9`, seed 42; convergence gate R-hat ≤ 1.01, ESS bulk/tail ≥ 400, divergences 0, BFMI > 0.3, no max-tree-depth hits; if fail, repair/rerun and record; no silent ADVI fallback.
- **Prior predictive/sensitivity:** on a representative context × origin (context data only): prior predictive draws (e.g. ≥1000–2000) to check plausible scaled levels/amplitudes and avoid absurdly wide priors; prior-scale sensitivity at 0.5×/1×/2× for intercept and Fourier scales; context-only held-out PPC; verify transfer leaf order (`FlatTrend`/`LinearTrend` idx 0 + annual Fourier idx 1), source key shape (`fs_1 - beta`), and `t_scale_params` equality before any full grid.
- **Target inference:** MAP (`mapx`, L-BFGS-B, seed 42, single start) for the grid; pre-registered NUTS uncertainty subsample; if it fails convergence gates, report point-only and make no calibrated-interval/coverage claim.
- **No development origin:** all origins are held-out; no model/prior changes after approval or after seeing target results without explicit human design amendment.
- **Fit-free checks only in evaluation:** public access/licence, ≥30 eligible units, ≥2 non-overlapping origins/unit, ≥5 years context, ≥80% coverage, deterministic pairing/subsampling rule, and model-free descriptors from training/pre-origin data. These are recorded descriptively; they do not silently replace the approved model.
- **Status win:** headline `vangja_transfer` dataset-level median Relative MAE (T1) strictly lower than strongest mandatory baseline on identical eligible cells; secondary context arms reported separately, never added to `vangja_wins`.
