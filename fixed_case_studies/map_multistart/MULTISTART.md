# Multi-start MAP diagnostics — pre-registered design (T-024 / PLAN P1-2)

Status: **pre-registered before the first real fit.** The SHA-256 of this file
is committed in `MULTISTART.sha256`; the diagnostics stage refuses to run if
the two differ. Nothing below may be moved, narrowed or widened after any
result from the frozen panel is seen.

Origin: `Vangja-project/REVIEW/PLAN.md` P1-2 ("Diagnostics exist for all
finalists and the representative failures; distinct-local-solution rates are
reported"), restated as residual risk in RV-038 (2), RV-039 (2) and RV-041
("two a single L-BFGS-B start with no multi-start and no optimality
certificate; jac_l2 0.0199-41.80").

## 1. What this is, and what it is not

This is a **diagnostic characterisation of the MAP optimizer**, not a new
confirmation run and not a model-selection exercise.

- The frozen 4 x 24 confirmation panel is re-fitted with 5 starts per cell
  under the **same** frozen configuration, origins, splits, metrics,
  exclusions, seed policy and frozen data as the confirmation bundle.
- The scored numbers remain the ones in `fixed_case_studies/confirmation/`
  (MANIFEST sha256 `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5`).
  This stage does not re-score, re-rank or select a configuration;
  `SELECTED_CONFIG = "seasonal_reg_on"` stays frozen.
- No optimality certificate, covariance, calibration, coverage, sharpness,
  seed-stability, significance or accuracy claim is made. A lower final
  objective is a property of the optimizer run, not evidence of a better
  forecast.

## 2. Panel and compute

| Item | Frozen value |
|---|---|
| Configurations | `CONFIRMATION_CONFIGS` = `seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only` (`fixed_case_studies/run_pipeline.py:97-102`) |
| Origins | 24 origins in `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` (sha256 sidecar verified at run time) |
| Cells | 4 x 24 = 96 |
| Starts per cell | 5 |
| Target MAP fits | 96 x 5 = 480 |
| Cell seed | `seed_for(origin_index, config_index) = 42 + origin_index*100 + config_index` |
| Source | the cached frozen NUTS source per origin (`source_seed_for(origin)`), reused read-only; never re-fitted |
| Data | the frozen price panel (`stocks/data/tickers`, digest `9db3efec…`) and frozen per-origin universes |
| Model | `build_target_model(cfg)`; `mapx`, `sigma_pool_type="individual"`, `scale_mode="complete"`, frozen horizon 365 |

Sizing (from committed evidence, not a guess): `confirmation/cells.csv:2`
records 70.061 s elapsed and 14.002 s fit for `seasonal_reg_on`/`2023-01-01`;
a 5-start cell is roughly 70 s + 4 x 14 s, so the 96-cell panel is roughly
3.4 h on CPU. The experiment record carries the measured one-cell pilot before
the full job is queued; the job has a 6 h wall clock.

## 3. Start scheme (declared)

Start 0 is exactly the frozen single-start fit:

- initvals: `TimeSeriesModel.get_initval(TimeSeriesModel._get_model_initvals(), model)`
  — data-derived per-group slope/intercept plus `sigma` (the same dict the
  frozen run passed to `pmx.find_MAP`);
- seed: the cell seed above, passed unchanged as `random_seed`;
- optimizer: `pmx.find_MAP(method="L-BFGS-B", use_grad=True,
  gradient_backend="jax", compile_kwargs={"mode": "JAX"},
  options={"maxiter": 10000})`, with the existing dense-inverse-Hessian drop
  (`time_series.py:_drop_dense_hess_inv`) unchanged.

Starts 1..4 perturb that same dict deterministically:

- seed for start `k`: `map_start_seed(cell_seed, k) = (cell_seed + 1_000_003*k) mod (2^31 - 1)`
  (so start seeds are `cell_seed + 1_000_003`, `+ 2_000_006`, `+ 3_000_009`,
  `+ 4_000_012`);
- slope/intercept entries: `v + Normal(0, 0.5*|v| + 0.1)`;
- positive scale entries (`sigma`): `v * exp(Normal(0, 0.5))`;
- every other free variable keeps PyMC's default initial point (only the
  analytic initvals are perturbed; those are the only data-derived entries).

No jitter is added by `find_MAP` itself (`jitter_rvs` is empty in the bookkeeping
used here), so the start seeds control only the declared perturbation and are
recorded truthfully.

Selection rule (fixed before results): among starts whose final objective
`fun` is finite, deliver the one with the **lowest** `fun`; ties break to the
lower `start_index`. `fit_info["map_diagnostics"]` then describes the selected
start with the same keys/values as a single-start fit. If every start's `fun`
is non-finite the cell fails and is recorded in `failures.csv` (it is not
silently replaced by start 0).

### Recorded per start

`start_index`, `seed`, `initval_digest` (SHA-256 of the canonical JSON of the
initval dict), `initval_summary {n_params, mean, sd, min, max}`, `status`,
`success`, `fun`, `jac_l2`, `nit`, `nfev`, `njev`, `message`, `x_l2`,
`x_shape`, `n_params`, `x_digest` (SHA-256 of the canonical float64 parameter
vector: posterior variables sorted by name, C-order flattened),
`x_abs_max`, `n_at_transform_boundary`, `x_has_nonfinite`, `warnings`.

`n_at_transform_boundary` counts transformed coordinates with `|x| >= 30`
(exp(30) ~ 1e13, exp(-30) ~ 1e-13): a numerical saturation / invalid-estimate
indicator, **not** a formal KKT boundary certificate. `status != 0` (e.g.
max-iterations) is reported, not filtered.

## 4. Distinct final solutions (declared metric and tolerance)

Two final solutions `a`, `b` are compared on the canonical float64 parameter
vectors used for `x_digest`:

```
d(a, b) = ||a - b||_2 / (1 + max(||a||_2, ||b||_2))
distinct(a, b)  iff  d(a, b) > 1e-4
```

Distinct-solution count per cell = number of connected components of the
"same solution" graph (edges where `d <= 1e-4`, transitive closure). All ten
pairwise distances are recorded per cell.

Rationale for 1e-4 (fixed now, not tuned later): a repeated L-BFGS-B run from
the *same* initvals reproduces the parameter vector to roughly 1e-8 relative
to its norm on this model class, so 1e-4 sits four orders above the numerical
noise floor and far below any materially different parameterisation. The
pilot additionally measures that noise floor by re-running start 0 twice; the
measurement is reported as evidence and is **not** used to change 1e-4.

## 5. Across-start forecast variability (declared endpoint)

For every frozen unit (target x origin) included by the frozen rule
(`common.REL_MAE_EPSILON = 1e-3` on the scaled persistence MAE), compute the
frozen Relative MAE for each of the 5 starts. Per cell report:

- `n_units`, `n_units_rel_mae_changed` (per-unit range `max_k - min_k > 1e-9`),
  median and maximum per-unit range across starts;
- the start-0 and selected-start cell medians and their difference (descriptive);
- forecast-magnitude variability on the same units: the maximum over the
  horizon of `max_k(yhat) - min_k(yhat)`, divided by the fit's y-scale span
  (scaled units), reported as median and maximum per unit; count of units with
  a non-zero range (> 1e-9 scaled).

No interval, test or significance statement is attached. These are
descriptive ranges, not a variance estimate.

## 6. Failure accounting (declared)

- A missing source-cache file, universe file, data file, plan/design mismatch
  or frozen registry digest mismatch aborts **before any fit**; the stage
  never re-fits a source and never fetches data.
- A cell that raises is written to `failures.csv` with its traceback and stays
  incomplete; `--collect` refuses to build a bundle from an incomplete run.
- Non-finite `fun` on some starts is recorded per start, excluded from
  selection, and counted (`n_nonfinite_fun`); non-zero optimizer status and
  warnings are recorded, never dropped.
- `SIGUSR1` finishes the current cell, flushes its checkpoint and exits 99;
  `--resume` (the default) skips every completed cell. A cell checkpoint is
  written atomically (`cell_<tag>.json` + `starts_<tag>.csv` + `units_<tag>.csv`).

## 7. Representative failures (declared definition)

"Representative failure" is defined on the **objective**, never on forecast
accuracy: for each configuration, the cell with the highest `fun_best` among
cells with at least one finite start is that configuration's representative
optimizer failure. In addition, every cell with `n_distinct > 1`, any
non-finite start, any non-zero optimizer status or any `n_at_transform_boundary
> 0` is listed as an anomaly in the bundle README. No cell is ranked by
Relative MAE.

## 8. Reproduction check (declared tolerances)

Start 0 for every cell is compared with:

- the frozen cell manifest's `fit_info.map_diagnostics` (where the machine-local
  frozen results tree is reachable): `fun`, `x_l2`, `jac_l2`, each with
  `|observed - frozen| / (1 + |frozen|) <= 1e-6`;
- the committed `fixed_case_studies/confirmation/cells.csv` cell median
  Relative MAE with `|observed - frozen| <= 1e-6` (the CSV rounds to 6 dp).

Each comparison is recorded as `match`, `mismatch` or `not_reachable` in
`reproduction_check.csv`. A mismatch is reported in the bundle README and the
PR as a discrepancy; it is never repaired by re-scoring or by moving a
tolerance after the fact.

## 9. Non-claims

This bundle does **not** claim, and must not be cited for: configuration
selection or ranking; improved accuracy; a global optimum or any optimality
certificate; posterior covariance preservation; calibration, coverage, PIT,
CRPS or sharpness; seed stability or a variance estimate; significance of any
difference; a replacement of the frozen confirmation numbers. `jac_l2` above
any threshold remains an optimizer limit, not a diagnosis.

## 10. Artifacts and commit order

The design commit (`MULTISTART.md` + `MULTISTART.sha256`) precedes the plan
commit (`plan.json` + `plan_manifest.json`), which precedes the run commit and
the collection commit. Payloads stay in the gitignored results tree of the
task worktree; the committed bundle is
`fixed_case_studies/map_multistart/{README.md,MANIFEST.json,SHA256SUMS,plan.json,plan_manifest.json,index.csv,start_diagnostics.csv,distinct_solutions.csv,summary_by_config.csv,forecast_variability.csv,failures.csv,reproduction_check.csv}`
plus the design files. `index.csv` carries a digest per payload file. Every
reported number names the bundle file and the `MANIFEST.json` digest.
