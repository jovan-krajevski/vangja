# Multi-start MAP diagnostics — pre-registered design (T-024 / PLAN P1-2)

Status: **pre-registered before the first real fit.** The SHA-256 of this file
is committed in `MULTISTART.sha256`; the diagnostics stage refuses to run if
the two differ. Nothing below may be moved, narrowed or widened after any
result from the frozen panel is seen.

**Amendment A3 (pre-run, pilot evidence).** The A2 scheme (perturb the
name-keyed *analytic* values) was measured on the frozen cell
`seasonal_reg_on`/`2023-01-01`: start 0 converged (fun -20612.29, status 0,
674 iterations, 763 evaluations), while all four perturbed starts reached the
10,000-evaluation cap (status 1, nfev 10001, fun -27137..-27525, jac_l2
942..1868) and the cell cost 275 s instead of 50 s. The analytic values are
far outside the optimizer's budget region, so that scheme would deliver
non-converged points and could not complete the 96-cell panel inside the 6 h
wall clock. Starts 1..4 are therefore a declared perturbation of start 0's
**effective** initial point: `model.initial_point()` in the transformed value
space that `pmx.find_MAP` optimizes in, plus iid `Normal(0, 0.1)`. Positive
parameters stay in support because their transformed coordinate is perturbed
(e.g. `sigma_log__`), not their constrained value. No tolerance, seed, metric,
exclusion or selection rule changed; the pre-A3 pilot payloads are discarded
and re-run after this text.

**Amendment A2 (pre-run, methodologist + critic review).** Two defects were
found in the pre-run code and fixed before the full run; no tolerance, seed,
metric, exclusion or selection rule changed. (1) The perturbation of starts
1..4 was silently dropped: ``get_initval`` keys the analytic initvals by PyMC
free-RV *objects*, and ``pmx.find_MAP(freeze_model=True)`` calls
``freeze_dims_and_data``, which clones the model, so the cloned variables no
longer match those keys and ``make_initial_point_fn`` ignores them. This is
the historical frozen behaviour (start 0 keeps it, which is why it reproduces
the frozen fit), but a perturbed start must actually reach the optimizer;
starts 1..4 are now passed name-keyed copies of the same values, perturbed.
(2) The distinct-solution count clustered every start, including non-converged
or non-finite ones, which inflates distinctness exactly when the optimizer
failed; only usable starts (finite objective/vector, ``status == 0``) are
clustered now, and a cell with fewer than two usable starts reports no
evidence. Both changes are stated in §3/§4 below. The pre-A2 pilot payloads
were discarded and are re-run after this text.

**Amendment A1 (pre-run, methodologist review).** Before the full run was
queued, the methodologist reviewed the design and required: (i) the
boundary/saturation flag must count the optimizer's *transformed* coordinates,
not the untransformed posterior point; (ii) representative failures must use
pre-declared criteria and may be zero, with the highest-objective cell
reported separately; (iii) the bundle must emit `pairwise_distances.csv`,
`anomalies.csv` and `representative_failures.csv`; (iv) the 1e-4 rationale must
rest on recorded reproduction evidence rather than a duplicate start-0 rerun,
and the sizing must use the whole panel and pilot the slowest config; (v)
variability must report scored/excluded/missing units, be nan-aware, store the
per-unit forecast ranges, and label the best-vs-start-0 delta as
optimistically biased; (vi) the reproduction check must also compare unit
counts and per-unit Relative MAE, and the README must say "no evidence" for
unreachable rows. All six are incorporated below. **No tolerance, seed,
metric, exclusion or selection rule was changed.** The one-cell pilot that had
run before this amendment was discarded and re-run after it, so every
committed result post-dates this text.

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

Sizing (from the committed evidence, not a guess): the 96 frozen cells in
`confirmation/cells.csv` record `sum(fit_seconds) = 3547.2 s` (0.99 h) for one
start and `sum(elapsed_seconds) = 5295.3 s`; the slowest configuration by mean
fit time is `no_transfer` (1626.1 s / 24 cells = 67.8 s per cell), whose
`2023-01-01` cell records 66.0 s fit / 73.2 s elapsed (the largest elapsed
single cell is `seasonal_reg_on`/`2024-12-01` at 123.3 s because of its data
load, not its fit). Five starts are therefore about
`5 x 3547 s + 1748 s of per-cell overhead = 5.4 h` as an upper bound (the first
start pays the JAX compile in each process, later starts in the same process
reuse it). The job has a 6 h wall clock and a per-cell checkpoint, so an
overrun loses at most the in-flight cell. The experiment record carries the
measured pilot on `no_transfer`/`2023-01-01` (the slowest config) before the
full job is queued.

## 3. Start scheme (declared)

Start 0 is exactly the frozen single-start fit:

- initvals: `TimeSeriesModel.get_initval(TimeSeriesModel._get_model_initvals(), model)`
  — data-derived per-group slope/intercept plus `sigma`, the same dict object
  the frozen run passed to `pmx.find_MAP`. That dict is keyed partly by free-RV
  objects; `pmx.find_MAP(freeze_model=True)` clones the model via
  `freeze_dims_and_data`, so those keys do not match the clones and PyMC's
  `make_initial_point_fn` ignores them. This is the historical behaviour and
  start 0 keeps it unchanged, because start 0 is the reproduction check;
- seed: the cell seed above, passed unchanged as `random_seed`;
- optimizer: `pmx.find_MAP(method="L-BFGS-B", use_grad=True,
  gradient_backend="jax", compile_kwargs={"mode": "JAX"},
  options={"maxiter": 10000})`, with the existing dense-inverse-Hessian drop
  (`time_series.py:_drop_dense_hess_inv`) unchanged.

Starts 1..4 perturb start 0's effective initial point deterministically,
keyed by variable **name** so the start actually reaches the optimizer:

- the base point is `model.initial_point()` filtered to the model's
  continuous value variables (`_default_initvals`), copied into a name-keyed
  dict. This is the transformed value space that `pmx.find_MAP` optimizes in,
  so positive parameters (e.g. `sigma_log__`) stay in support automatically;
- seed for start `k`: `map_start_seed(cell_seed, k) = (cell_seed + 1_000_003*k) mod (2^31 - 1)`
  (so start seeds are `cell_seed + 1_000_003`, `+ 2_000_006`, `+ 3_000_009`,
  `+ 4_000_012`);
- every entry receives iid additive `Normal(0, 0.1)` jitter;
- `initval_origin` is recorded per start: `frozen_analytic_dict` (start 0) or
  `default_point_perturbed` (starts 1..4).

If the name-keyed perturbation were dropped too, all starts would reproduce
start 0; a regression test builds the exact frozen model + `_make_initial_point`
call and asserts the start vectors differ, and the pilot's per-start
`initval_digest`/`nit`/`nfev` are recorded so the panel itself shows it.

No jitter is added by `find_MAP` itself (`jitter_rvs` is empty in the
bookkeeping used here), so the start seeds control only the declared
perturbation and are recorded truthfully.

Selection rule (fixed before results): among starts whose final objective
`fun` is finite, deliver the one with the **lowest** `fun`; ties break to the
lower `start_index`. `fit_info["map_diagnostics"]` then describes the selected
start with the same keys/values as a single-start fit. If every start's `fun`
is non-finite the cell fails and is recorded in `failures.csv` (it is not
silently replaced by start 0).

### Recorded per start

`start_index`, `seed`, `initval_origin`, `initval_digest` (SHA-256 of the
canonical JSON of the initval dict), `initval_summary {n_params, mean, sd, min, max}`, `status`,
`success`, `fun`, `jac_l2`, `nit`, `nfev`, `njev`, `message`, `x_l2`,
`x_shape`, `n_params`, `x_digest` (SHA-256 of the canonical float64 parameter
vector: posterior variables sorted by name, C-order flattened),
`x_abs_max`, `n_at_transform_boundary`, `x_has_nonfinite`, `warnings`.

`n_at_transform_boundary` counts transformed coordinates with `|x| >= 30`
(exp(30) ~ 1e13, exp(-30) ~ 1e-13): a numerical saturation / invalid-estimate
indicator, **not** a formal KKT boundary certificate. `status != 0` (e.g.
max-iterations) is reported, not filtered.

## 4. Distinct final solutions (declared metric and tolerance)

Only **usable** starts enter the comparison: a start is usable iff its final
objective and parameter vector are finite and its optimizer `status == 0`.
A cell with fewer than two usable starts reports `n_distinct = None` (no
evidence), never a fabricated count; unusable starts keep a null cluster id
and blank pairwise distances. The per-cell record carries
`n_starts_usable`. Two final solutions `a`, `b` are compared on the canonical
float64 parameter vectors used for `x_digest`:

```
d(a, b) = ||a - b||_2 / (1 + max(||a||_2, ||b||_2))
distinct(a, b)  iff  d(a, b) > 1e-4
```

Distinct-solution count per cell = number of connected components of the
"same solution" graph (edges where `d <= 1e-4`, transitive closure). All ten
pairwise distances are recorded per cell.

Rationale for 1e-4 (fixed now, not tuned later): the committed start-0
reproduction evidence for this panel shows that the same initvals and seed
reproduce the frozen fitting objective to the recorded tolerance (1e-6
relative; observed 0 at the pilot cell), so repeated converged L-BFGS-B runs
sit far below 1e-4. 1e-4 is therefore orders of magnitude above the numerical
reproduction floor and still far below a materially different
parameterisation. The pilot's recorded start-0 comparison is the evidence;
1e-4 is **not** changed after seeing any result. The distance has a max-norm
denominator, so it does not satisfy the triangle inequality; the transitive
closure is therefore a declared lower-bound summary, and the cell-level
forecast variability (§5) is the forecast-relevance check. Non-finite or
failed starts are reported separately and never counted as extra "distinct
solutions" in the summary (they are excluded from the vector comparison).

## 5. Across-start forecast variability (declared endpoint)

For every frozen unit (target x origin) included by the frozen rule
(`common.REL_MAE_EPSILON = 1e-3` on the scaled persistence MAE), compute the
frozen Relative MAE for each of the 5 starts. Per cell report:

- `n_units_total`, `n_units_scored`, `n_units_excluded`, `n_units_missing`
  (a unit is scored only when its frozen Relative MAE is finite; an excluded
  unit has `rel_mae = NaN` by the frozen rule and is never counted as scored);
- `n_units_rel_mae_changed` (per-unit range `max_k - min_k > 1e-9`), median
  and maximum per-unit range across starts, computed nan-aware;
- the start-0 and selected-start cell medians and their difference. The
  difference is **best-of-5 by training objective and therefore optimistically
  biased**; it is a diagnostic, never an accuracy benefit;
- forecast-magnitude variability on the same units: the maximum over the
  horizon of `max_k(yhat) - min_k(yhat)`, divided by the fit's y-scale span
  (scaled units), reported as median and maximum per unit, plus the count of
  units with a non-zero range (> 1e-9 scaled). The per-unit ranges are kept in
  the cell payload (`unit_forecast_ranges_scaled`), so the committed cell-level
  numbers are recomputable from the indexed payload, not only from this file.

No interval, test or significance statement is attached. These are
descriptive ranges, not a variance estimate.

## 6. Failure accounting (declared)

A cell is a **representative optimizer failure** if at least one of these
pre-declared criteria holds: a non-finite final objective on any start, a
non-finite parameter vector on any start, or an abnormal termination status
(`status != 0`) on any start. Start 0 can be at the optimizer's iteration cap
for a configuration (the frozen `no_transfer`/`2023-01-01` manifest records
`status 1.0`, `nfev 10001`, `nit 9498`); this is an optimizer limit, not a
model diagnosis, and such cells are failures under this rule. Failure rows are
filtered against the completed cells at collection: a failure that a resumed
run later turned into a completed cell is recorded as superseded, not counted
as an unresolved failure. The count may be zero; `representative_failures.csv`
is then header-only. Separately, the cell with the highest `fun_best` in each
configuration is reported as a descriptive "highest-objective cell" in
`summary_by_config.csv`; it is **not** called a failure and no criterion is
derived from where it lands. `anomalies.csv` lists every cell with any reason
(failure criteria plus `n_distinct > 1`, `not_enough_converged_starts` and
`transform_boundary`) and its reasons. Both `anomalies.csv` and
`representative_failures.csv` are written with their declared header even when
there are zero rows.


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

"Representative failure" is defined by the criteria in §6, never on forecast
accuracy: non-finite objective/vector or abnormal termination status. It may
be empty. The per-config highest-`fun_best` cell is reported separately as a
descriptive worst-objective cell, not as a failure. Every failure cell and
every anomaly (`n_distinct > 1`, any `n_at_transform_boundary > 0`) is listed
with its reasons in `anomalies.csv`; the bundle README (written at seal time)
summarises those rows, including "no evidence" wherever a comparison is
unreachable. No cell is ranked by Relative MAE.

## 8. Reproduction check (declared tolerances)

Start 0 for every cell is compared with:

- the frozen cell manifest's `fit_info.map_diagnostics` (where the machine-local
  frozen results tree is reachable): `fun`, `x_l2`, `jac_l2`, each with
  `|observed - frozen| / (1 + |frozen|) <= 1e-6`;
- the committed `fixed_case_studies/confirmation/cells.csv` cell median
  Relative MAE with `|observed - frozen| <= 1e-6` (the CSV rounds to 6 dp).

In addition, the start-0 unit count and exclusion count are compared exactly
with `confirmation/cells.csv` (`n_units`, `n_excluded`), and -- when the frozen
cell's units table is reachable -- the per-unit Relative MAE is compared with
`|observed - frozen| <= 1e-6` on every unit, with an exact exclusion-status
match. Each comparison is recorded as `match`, `mismatch` or `not_reachable`
in `reproduction_check.csv`. The bundle README states "no evidence" for every
`not_reachable` row and lists every mismatch as a discrepancy. A mismatch is
never repaired by re-scoring or by moving a tolerance after the fact. The run
records the frozen single-thread environment block
(`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS`, `XLA_FLAGS`, `JAX_PLATFORMS`) that the
confirmation bundle used.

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
`fixed_case_studies/map_multistart/{README.md,MANIFEST.json,SHA256SUMS,plan.json,plan_manifest.json,index.csv,start_diagnostics.csv,distinct_solutions.csv,pairwise_distances.csv,summary_by_config.csv,forecast_variability.csv,anomalies.csv,representative_failures.csv,failures.csv,reproduction_check.csv}`
plus the design files. `index.csv` carries a digest per payload file. Every
reported number names the bundle file and the `MANIFEST.json` digest.
