# Vangja behaviour-change ledger

This ledger records every change made in the current working tree that can change
model behaviour, fitted parameters, forecasts, prior/posterior geometry, data
contents, metrics, or public outputs. It is intentionally separate from the
mechanical bug fixes and formatting/doc changes.

- **Old baseline:** `git HEAD` (`f869796`, prior to this working tree's changes).
- **Proposed version:** current working tree (uncommitted).
- **Purpose:** make each behavioural change reviewable, empirically testable on
  the upcoming development dataset, and reversible without silently breaking
  another part of the package.
- **Important:** none of the model-prior/parameterization changes below were
  chosen from predictive-performance experiments. They were made for contract
  consistency, correctness, or crash fixes. Treat items marked **EMPIRICAL
  DECISION NEEDED** as candidates for old-vs-new experiments on the development
  dataset.

## How to switch safely

1. The old source for any file is available with `git show HEAD:<path>`.
2. Do **not** revert dependencies and code independently: the dependency upgrade
   and the `time_series.py` `find_MAP` migration form one bundle (see **DEP-1 /
   CORE-1**). Reverting only one side breaks fitting.
3. Revert each behavioural item together with its guarding test(s). If a test
   was added specifically for a new contract, keep the test in the new branch and
   flip it when comparing old behaviour.
4. For model comparisons, run the same data/config/seed under old and new and
   compare: posterior/prior predictive, MAP objective and diagnostics, LOO/WAIC,
   forecasts, interval coverage, and convergence `fit_info`.
5. Items below are ordered by likely impact on modelling results first, then
   data/metrics, then API/metadata/tooling.

---

# A. Model parameterization, priors, and initialization (highest impact)

## A1. LinearTrend partial-pooling parametric `delta_shared`: Normal → Laplace

**Status:** **EMPIRICAL DECISION NEEDED.** This is a prior-family change, not a
crash fix, for partial-pooling changepoint transfer.

- **Files/functions:** `src/vangja/components/linear_trend.py`,
  `LinearTrend._partial_definition`, branch
  `delta_pool_type == "partial"` and
  `delta_tune_method == "parametric"`.
- **Old (`HEAD`):**
  ```python
  delta_shared = pm.Normal(
      f"lt_{self.model_idx} - delta_shared", delta_loc, delta_scale
  )
  ```
- **New (current):**
  ```python
  delta_shared = pm.Laplace(
      f"lt_{self.model_idx} - delta_shared",
      delta_loc,
      delta_scale,
      shape=self.n_changepoints,
  )
  ```
- **Why changed:** `_get_delta_params_from_idata` returns
  `delta_scale = std(delta) / sqrt(2)`, which is the moment-matched **Laplace**
  scale (`Var = 2 b²`). Passing it to a Normal gives variance `std² / 2`. Old
  code was also the only delta branch using Normal instead of Laplace. The
  resulting partial-pooling group delta is still
  `delta_shared + delta_z_offset * delta_sigma`, not a Laplace variable itself.
- **Empirical evidence:** only a structural regression test
  (`tests/test_components_audit_fixes.py::...delta_shared...`) — **no**
  predictive/convergence comparison was run.
- **How to revert to old behaviour:** replace the new `pm.Laplace` block with
  the old `pm.Normal(delta_shared, delta_loc, delta_scale)` above. Note that
  exact old code also under-scales the Normal variance; if the experiment is
  “Normal with matched variance”, use `sigma = delta_scale * np.sqrt(2.0)` and
  record that as a different variant, not the old baseline.
- **Guard tests:** `tests/test_components_audit_fixes.py` F7 tests; run
  `tests/test_components.py tests/test_regularization.py
  tests/test_transfer_learning.py`.

## A2. LinearTrend delta-only `prior_from_idata` is now active

- **Files/functions:** `src/vangja/components/linear_trend.py`,
  `LinearTrend._get_prior_var_names`, `LinearTrend.needs_priors`.
- **Old:** both gated on `self.tune_method == "prior_from_idata"`; setting only
  `delta_tune_method="prior_from_idata"` with `tune_method=None` produced no
  prior transfer at all and silently fitted local changepoints.
- **New:** needs priors if `tune_method == "prior_from_idata"` **or**
  (`n_changepoints > 0` and `delta_tune_method == "prior_from_idata"`);
  declared variables are slope first (if requested), delta second (if
  requested).
- **Impact:** models with delta-only prior transfer change from local Laplace
  deltas to source-prior-initialized deltas. This is a correctness fix for
  documented independent dispatch, but it changes fits for that configuration.
- **How to revert:** restore the old `_get_prior_var_names` early return
  `if self.tune_method != "prior_from_idata": return []` and old
  `needs_priors` return `self.tune_method == "prior_from_idata"`.
- **Guard tests:** `tests/test_transfer_learning.py`,
  `tests/test_components_audit_fixes.py` (delta-only cases).

## A3. LinearTrend partial/individual-delta `prior_from_idata` shape fix changes prior

- **Files/functions:** `src/vangja/components/linear_trend.py`,
  `_partial_definition` branch `delta_pool_type == "individual"` with
  `delta_tune_method == "prior_from_idata"`.
- **Old:** `delta = pm.Deterministic(delta_key, priors[prior_delta])` (a 1-D
  shared prior). With multiple groups this raised
  `ValueError: Incompatible Elemwise input shapes`; it could not represent
  per-group deltas.
- **New:** independent per-group `pm.Laplace(delta_key, delta_loc,
  delta_scale, shape=(n_groups, n_changepoints))` from source moments
  (matching individual-pooling S-002 behaviour).
- **Impact:** previously crashing configuration now works; for one group a
  Deterministic prior becomes a free Laplace draw.
- **How to revert:** restore the old deterministic branch and accept that
  multi-group fits fail again; if only preserving old one-group behaviour is
  wanted, use `pm.Deterministic(delta_key, priors[prior_delta])` only for
  `n_groups == 1` and document that choice.
- **Guard tests:** `tests/test_components_audit_fixes.py` F3 shape tests.

## A4. FourierSeasonality `shift_for_tune` is now implemented (was a no-op), with candidate E-0006 auto phase-shift policy

**Status:** **accepted** in campaign `challenge-20261230T004647Z-97667`
(E-0006; development-only evidence, commit `8f676ad`).

- **Files/functions:** `src/vangja/components/fourier_seasonality.py`,
  `_complete_definition`, `_partial_definition`, `_individual_definition`,
  `_shift_enabled`, `_shift_prior_scale`, `_group_observation_counts`,
  `_group_observation_spans`, `_fourier_series`, `_predict_map`, `_predict_mcmc`.
- **Old (`git HEAD`):** `shift_for_tune` was stored but never used in any
  definition; predictions only used an externally supplied `fs_i - shift`
  trace entry in MCMC (scalar mean), and MAP ignored it.
- **Pre-candidate A4 (experiment backup):** when explicitly
  `shift_for_tune=True` and a transfer prior was active
  (`transferred_beta_mean is not None`), a free
  `fs_{i} - shift ~ Normal(0, period/4)` was created (scalar complete,
  `shape=n_groups` partial/individual), the training and prediction Fourier
  bases were phase-shifted symbolically, and the same learned shift was used
  in MAP/MCMC prediction. No shift RV without an active transfer prior. Default
  was `False`, so no shipped model case used a shift.
- **Candidate E-0006 (current working tree):** `shift_for_tune` defaults to
  `None` (auto). Auto mode enables the shift only for partial/individual
  components with `n_groups > 1` whose group calendar spans mix coverage:
  every group spans at least `period / 4` days, at least one spans at least
  `period / 2` days (phase anchor), and at least one spans less than
  `period / 2` days (under-covered phase). Explicit `True`/`False` still
  override. When enabled, the shift prior scale is
  `period / (2 * n_obs_g)` per group (scalar for complete pooling), bounding
  the phase correction by each group's observation resolution instead of an
  unidentifiable quarter-period prior. Training/prediction basis and
  phase-invariant full-period seasonal energy potential are unchanged in
  form.
- **Why changed:** a free time shift rotates the Fourier basis and is
  redundant with rotating `beta`; a wide `Normal(0, period/4)` prior creates a
  phase ridge that can erase the transferred prior phase on short histories.
  The mixed-coverage auto gate enables relative phase alignment only when an
  anchored group fixes phase and a short group needs alignment; complete
  pooling, homogeneous coverage and short groups (`< period/4`) stay
  unshifted, preserving transferred phase information elsewhere.
- **Impact:** `shift_for_tune=None` (default) now changes graph/forecasts for
  mixed-coverage partial/individual transfer components. Models that pass
  `shift_for_tune=False` or have complete/homogeneous/too-short coverage are
  unchanged. Explicitly passing `shift_for_tune=True` now uses the
  observation-count prior scale instead of `period/4`.
- **Empirical evidence (development only):** campaign baseline
  `challenge-20261230T004647Z-97667` (`E-0004-h-002-constant-operator-vs-anchor`
  artifacts), target cases M3-RADTKE, M3-SMARTHOME, M4-RADTKE:
  - M4-RADTKE: MAE `17.032967 -> 16.760660` (-1.60%), MAPE
    `0.879236 -> 0.864996` (-1.62%), MSE `459.366891 -> 446.665863`
    (-2.76%), RMSE `21.432846 -> 21.134471` (-1.39%); status passed both.
    The year Fourier component (period 365.25, partial groups bike sales train
    span 105 days and temperature span 821 days) auto-enables the shift; the
    learned MAP shift is -1.676 days for `bike_sales` (prior scale 1.723) and
    +0.011 days for `temperature` (prior scale 0.222), so the long anchor
    group stays locked to the transferred phase while the short group absorbs
    the relative phase offset. Quarter/month/week components stay unshifted
    (homogeneous/short gate).
  - M3-RADTKE and M3-SMARTHOME: zero metric deltas (complete pooling and
    too-short groups do not auto-enable).
  - Diagnostic guardrail cases run by the worker
    (M2-RADTKE-HIER, M2-PARTIAL, M3-SYNTHETIC, M4-SYNTHETIC, M4-SMARTHOME):
    zero metric deltas and unchanged statuses.
  - Artifacts:
    `loop/dev/challenge/campaigns/challenge-20261230T004647Z-97667/experiments/E-0006-h-004-fourier-shift-for-tune/worker_artifacts/diag_target.json`,
    `diag_guardrails.json` and `diag_shift_values.json`. Full 22-case guardrail
    run left to the campaign engine.
- **How to revert candidate E-0006 to pre-candidate A4:** in
  `src/vangja/components/fourier_seasonality.py` restore
  `shift_for_tune: bool = False` default and docstring; delete
  `_shift_enabled`, `_shift_prior_scale`, `_group_observation_counts` and
  `_group_observation_spans`; in all three definitions replace
  `if self._shift_enabled(data) and transferred_beta_mean is not None:` with
  `if self.shift_for_tune and transferred_beta_mean is not None:` and
  `sigma=self._shift_prior_scale(data)` with `sigma=self.period / 4`. Remove the
  E-0006 tests from `tests/test_components_audit_fixes.py` and
  `tests/test_regularization.py`; restore the two spec files
  (`components/fourier-shift-for-tune.md`,
  `components/fourier-seasonality.md`) and this ledger entry.
- **How to revert A4 to old no-op:** in all three definitions restore
  `x = self._fourier_series(data)` and delete the
  `if self._shift_enabled(...) ...` blocks; remove shift selection from
  `_predict_map`; in `_predict_mcmc` restore the old scalar
  `shift = trace["posterior"].get(...); shift = shift.mean()`.
- **Guard tests:** `tests/test_components_audit_fixes.py` F4 tests,
  `tests/test_regularization.py`
  `test_phase_invariant_regularization_with_shift_for_tune` and
  `tests/test_components.py`.

## A5. LinearTrend `delta_sd=None` orphan `tau` removed under delta transfer

- **Files/functions:** `src/vangja/components/linear_trend.py`,
  `_local_delta_scale`, `_partial_definition` delta branches.
- **Old:** partial pooling unconditionally created
  `lt_i - tau ~ Exponential(1.5)` whenever `delta_sd is None`, even when the
  delta transfer branches did not use `tau`; this was an unused free RV that
  changes MCMC/ADVI sampling and diagnostics.
- **New:** `tau` is created only in local fallback branches that actually use
  it (`_local_delta_scale`). Transfer branches use source moments/fallback
  scale and do not create `tau`.
- **How to revert:** in `_partial_definition`, before
  `if self.delta_pool_type == "partial":` restore:
  ```python
  delta_sd = self.delta_sd
  if self.delta_sd is None:
      delta_sd = pm.Exponential(f"lt_{self.model_idx} - tau", 1.5)
  ```
  and restore old use of `delta_sd` in the local branches (while leaving the
  transfer branches as they were in `HEAD`).
- **Guard tests:** `tests/test_components_audit_fixes.py` F8 tests.

## A6. LinearTrend complete-pooling changepoint grid now uses one representative series

- **Files/functions:** `src/vangja/components/linear_trend.py`,
  `_complete_definition`.
- **Old:** `hist_size = floor(data.shape[0] * changepoint_range)` and
  `data.iloc[cp_indexes]["t"]` on the concatenated multi-series frame. With
  interleaved series sharing dates this produced non-monotonic or duplicated
  changepoint locations.
- **New:** changepoints are selected from
  `representative = data[data["series"] == data["series"].iloc[0]]` (same
  convention as partial/individual pooling), yielding a monotonic grid.
- **Impact:** complete-pooling multi-series fits with `n_changepoints > 0`
  change `self.s`, hence trend/changepoint likelihood and forecasts.
- **How to revert:** replace the representative block with the old
  `hist_size = ... data.shape[0]` and `self.s = np.array(data.iloc[cp_indexes]
  ["t"].tail(-1))`.
- **Guard tests:** `tests/test_components_audit_fixes.py` F9 tests.

## A7. UniformConstant partial transfer group scale now uses source moments

- **Files/functions:** `src/vangja/components/uniform_constant.py`,
  `_partial_definition`.
- **Old:** `c_sigma ~ HalfNormal(sigma=(upper-lower)/4/shrinkage)` regardless
  of transfer method.
- **New:** for parametric/prior_from_idata transfer with available source
  posterior, `c_sigma` scale is
  `max(source_sd / shrinkage_strength, 1e-6)`. Untuned fits keep the old
  range/4 heuristic. This changes hierarchical partial-pooling transfer.
- **How to revert:** restore unconditional
  `sigma=(range_size / 4) / self.shrinkage_strength` and ignore `source_sd`.
- **Guard tests:** `tests/test_components_audit_fixes.py` F5 tests.

## A8. UniformConstant prior_from_idata respects bounds via clipping

- **Files/functions:** `src/vangja/components/uniform_constant.py`,
  `_complete_definition`, `_partial_definition` prior_from_idata branches.
- **Old:** `pm.Deterministic(c_key, priors[prior_c])` (and `c_shared`) had
  unbounded Gaussian support, so draws could fall outside `[lower, upper]`.
- **New:** deterministic values are clipped to `[lower, upper]` before use.
- **Impact:** clipped values change likelihood/gradients near bounds; prevents
  invalid bounded-constant draws.
- **How to revert:** remove the `pm.math.clip(..., self.lower, self.upper)`
  wrappers around the two deterministic prior mappings.
- **Guard tests:** `tests/test_components_audit_fixes.py` F6 tests.

## A9. UniformConstant anchored partial pooling with `n_groups == 1`

- **Files/functions:** `src/vangja/components/uniform_constant.py`,
  `_partial_definition`.
- **Old:** `c_offset = c_offset - pm.math.mean(c_offset)` for every anchored
  partial model; with one group this set the centered offset to exactly zero,
  so the multiplier was fixed to `shared_anchor` (free offset/sigma had no
  effect).
- **New:** centering is skipped when `n_groups == 1`, allowing the sole group
  to deviate around the anchor; multi-group centering unchanged.
- **How to revert:** restore the condition to `if self.shared_anchor is not
  None:` (without `and self.n_groups > 1`).
- **Guard tests:** `tests/test_uniform_constant_anchor.py`,
  `tests/test_components_audit_fixes.py` F10 tests.

## A10. BetaConstant partial pooling hierarchy scale and support clipping

- **Files/functions:** `src/vangja/components/beta_constant.py`,
  `_partial_definition`, `_complete_definition`, `_source_beta_sd`,
  `_beta_sd`.
- **Old:**
  - `beta_sigma ~ HalfNormal(sigma=0.1 / shrinkage_strength)` always.
  - `prior_from_idata` complete branch did not clip the Beta-space mapping;
    partial branch mapped `mu_beta` un-clipped before clipping the final
    `beta_rv`.
- **New:**
  - `beta_sigma` scale = `max(source_beta_sd_or_Beta(alpha,beta)_sd /
    shrinkage_strength, 1e-6)`, where source sd is in Beta space.
  - `prior_from_idata` mappings are clipped to `[0.001, 0.999]` in both
    complete and partial branches.
- **Impact:** changes partial Beta prior width and values at/over bounds.
- **How to revert:** restore `sigma=0.1 / self.shrinkage_strength` for
  `beta_sigma`; remove `pm.math.clip(..., 0.001, 0.999)` from the complete
  branch and from `mu_beta` in the partial branch (retain the original
  `pm.math.clip(beta_raw, 0.001, 0.999)` on the final partial beta).
- **Guard tests:** `tests/test_components_audit_fixes.py` F6/F11 tests.

## A11. BetaConstant validates `lower < upper` at construction

- **Old:** accepted `lower >= upper` or non-finite bounds, creating invalid
  Beta scaling later.
- **New:** raises `ValueError` for non-finite or non-increasing bounds.
- **How to revert:** remove the validation block at the top of
  `BetaConstant.__init__`; do this only if deliberately testing invalid inputs.
- **Guard tests:** `tests/test_components_audit_fixes.py` F11 tests.

## A12. NormalConstant/BetaConstant singleton MAP/MCMC prediction support

- **Old:** `_predict_map` did `c_value[group_code]` unconditionally for
  non-complete pooling; `find_MAP` squeezing made a 0-d scalar and crashed for
  `n_groups == 1`. `_predict_mcmc` similarly indexed squeezed traces.
- **New:** scalar/singleton-safe selection in both components.
- **Impact:** fixes crash; outputs for unaffected multi-group fits unchanged.
- **How to revert:** restore old indexing in both methods if reproducing the
  old crash is required.
- **Guard tests:** `tests/test_components_audit_fixes.py` F1 tests.

## A13. `FlatTrend`/`LinearTrend` initvals keyed by variable name, not RV object

- **Files/functions:** `src/vangja/components/flat_trend.py`,
  `src/vangja/components/linear_trend.py`, `_get_initval`.
- **Old:** returned dict keys as unfrozen PyMC `TensorVariable` objects
  (which older `pymc_extras.find_MAP` froze/cloned away and silently dropped).
- **New:** returns string variable names. Combined with the core MAP migration
  (CORE-2), analytic initvals actually reach the optimizer.
- **Impact:** MAP/VI optimization start point changes relative to old frozen
  calls; this is a behavioural change in fitted MAP estimates even though it is
  a bug fix.
- **How to revert:** change `result[intercept_name]` / `result[slope_name]` /
  `result[intercept_name]` keys back to the RV objects:
  `result[intercept_var]`, `result[slope_var]`, `result[intercept_var]`. If
  staying on `pymc.find_MAP 6.5`, RV keys are also accepted; if reverting
  dependencies too, old freeze behaviour returns.
- **Guard tests:** `tests/test_map_multistart.py`,
  `tests/test_components_audit_fixes.py` initval tests.

## A14. `prior_from_idata` branches with `idata=None` now fall back instead of raising

- **Files/functions:** `linear_trend.py` (`_complete_definition`,
  `_partial_definition`), `fourier_seasonality.py`
  (`_complete_definition`, `_partial_definition`), `normal_constant.py`
  (`_partial_definition`), `uniform_constant.py`.
- **Old:** direct `component.definition(model, data, priors={...}, idata=None)`
  could raise `AttributeError: 'NoneType' object has no attribute 'posterior'`
  because prior branches unconditionally called `_get_*_params_from_idata`.
- **New:** guards source-moment reads; uses component fallback scales and skips
  source-derived regularization if no `idata`.
- **Impact:** unusual direct API calls now build models with fallback scales;
  normal `fit()` with `idata` is unchanged in this respect.
- **How to revert:** remove `if idata is not None ...` guards and restore
  unconditional `_get_*_params_from_idata(idata)` calls; old fallback
  scales (`slope_sd`, `delta_sd`, `beta_sd`, `self.sd`) revert with them.
- **Guard tests:** `tests/test_components_audit_fixes.py` F12 tests.

## A15. Parametric transfer provenance hooks added

- **Files/functions:** `flat_trend.py`, `uniform_constant.py`,
  `normal_constant.py`, `beta_constant.py`
  (`_get_marginal_prior_vars`, `_get_marginal_prior_params`), and
  `linear_trend.py` `_get_marginal_digest_source_vars`.
- **Old:** only `LinearTrend` and `FourierSeasonality` reported marginal
  transfer info; parametric `FlatTrend`/constants produced
  `transfer_marginal_info = None`, unknown to artifact writers.
- **New:** all parametric-capable components report their actual prior moments;
  `marginal_transfer_prior` hashes additional dependency variables (e.g.
  source `delta` for left-side slope sum).
- **Impact:** metadata/artifact contents only; `fit_info` transfer summaries
  change (and `source_draws_sha256` for left-side parametric trend now includes
  delta dependency). Fits/probabilities unchanged.
- **How to revert:** remove the component hooks and use base empty returns;
  remove `digest_variables` use in `time_series.py` and hash only declared
  variables.
- **Guard tests:** `tests/test_regularization.py`,
  `tests/test_components_audit_fixes.py` / `tests/test_core_audit_fixes.py`.

## A16. UniformConstant anchored partial group-deviation scale floor

**Status:** challenge candidate from `E-0001-h-001-uniform-shared-anchor`
(working tree; targeted M2-UNIFORM evidence only).

- **Files/functions:** `src/vangja/components/uniform_constant.py`,
  `_partial_definition` anchored branch.
- **Old:**
  ```python
  elif self.shared_anchor is not None:
      c_sigma_scale = max((range_size / 4) / self.shrinkage_strength, 1e-6)
  ```
  (equivalently, the shared untuned formula for every non-transfer partial
  fit).
- **New:** when `shared_anchor` is set, the group-deviation scale is floored at
  one tenth of the Uniform range:
  ```python
  elif self.shared_anchor is not None:
      c_sigma_scale = max(
          (range_size / 4) / self.shrinkage_strength,
          range_size / 10,
      )
  ```
  Unanchored partial and transfer branches keep the old scale formula.
- **Why changed:** with a deterministic shared anchor, linear shrinkage by a
  large `shrinkage_strength` (e.g. `1000` in the M2-UNIFORM anchored variant)
  collapses `c_sigma` to ~`5e-4`, making anchored partial pooling effectively
  complete pooling at the anchor and preventing the signed group deviations
  that the anchor is meant to preserve. The floor retains at least 10% of the
  bounds range for signed group amplitudes when `(range/4)/shrinkage` would
  collapse, while leaving ordinary shrinkage (`shrinkage_strength <= 2.5` for
  range-width unit normalization) unchanged.
- **Empirical evidence (development only):** M2-UNIFORM fast `mapx`, seed 42,
  `scaler=maxabs`, `scale_mode=individual`, `sigma_pool_type=individual`,
  variant `anchored_partial_star_star`:
  `summer_2` MAE 76.672→74.204 (-3.22%), MSE 8947.39→8379.81 (-6.34%),
  RMSE 94.591→91.541 (-3.22%), MAPE -1.95%; `winter_1` MAE
  93.347→90.724 (-2.81%), MSE 12669.96→12226.41 (-3.50%), RMSE -1.77%,
  MAPE -2.63%. Eight metrics improved >1%; worst non-improved anchored
  metric delta +2.23% (`summer_1` MSE), all within the 5% tolerance; no
  regression. The three non-anchored M2-UNIFORM variants were unchanged.
  M4-SMARTHOME baseline remains failed from the engine's `DataTree` JSON
  serialization (`fit_config.idata`), independent of this component change.
- **How to revert A16:** restore the anchored branch to the old shared
  formula, i.e. remove the `elif self.shared_anchor is not None:` floor block
  so the `else` branch computes
  `max((range_size / 4) / self.shrinkage_strength, 1e-6)`; remove
  `test_anchored_partial_c_sigma_has_tenth_range_floor` from
  `tests/test_components_audit_fixes.py`; restore the anchored-scale wording in
  `loop/dev/challenge/specs/components/uniform-constant.md` and
  `loop/dev/challenge/specs/components/uniform-constant-shared-anchor.md`
  (sections 2/3/4/6/8 and challenge log).
- **Guard tests:** `tests/test_components_audit_fixes.py`
  (`test_anchored_partial_c_sigma_has_tenth_range_floor` and F5/F10 tests),
  `tests/test_uniform_constant_anchor.py`,
  `tests/test_challenge_loop.py`.

## A17. Raw-product saddle-breaking interior starts for NormalConstant/BetaConstant

**Status:** **accepted** in campaign `challenge-20261230T004647Z-97667`
(E-0004; development-only evidence on M2-NORMAL/M2-BETA target cases; commit
`8f676ad`).

- **Files/functions:** `src/vangja/time_series.py`
  (`TimeSeriesModel._get_raw_product_initval`,
  `CombinedTimeSeries._get_raw_product_initval`,
  `SimpleMultiplicativeTimeSeries._get_initval`),
  `src/vangja/components/normal_constant.py`
  (`_native_initval_vars` tracking, `_get_initval`,
  `_get_raw_product_initval`), and `src/vangja/components/beta_constant.py`
  (same methods).
- **Old:** `NormalConstant._get_initval` and `BetaConstant._get_initval`
  returned `{}`. The PyMC default initial point for `NormalConstant(0, sd)` is
  `c = 0` and for a symmetric `BetaConstant` such as `[-1, 1]` is
  `beta = 0.5 -> c = 0`. In a raw multiplicative composition `c * f` with a
  zero-initialised partner (e.g. zero-mean Fourier coefficients), `(c=0, f=0)`
  is a zero-gradient product saddle, so MAP stays at zero and the seasonal
  product contributes nothing. `SimpleMultiplicativeTimeSeries` inherited
  `CombinedTimeSeries._get_initval` unchanged.
- **New:** `_get_initval` for `NormalConstant`/`BetaConstant` remains `{}` for
  `**` (centered `c * (1 + f)`) and other compositions. A new
  `_get_raw_product_initval` hook, merged only by
  `SimpleMultiplicativeTimeSeries._get_initval`, emits deterministic nonzero
  interior starts for native (untransferred) `pm.Normal`/`pm.Beta` branches:
  - Normal: `seed = mu` if `|mu| > 1e-12`, else `0.1 * sd` (prior mean when
    nonzero, otherwise one tenth of prior sd).
  - Beta: for `lower < 0 < upper`, `c_seed = 0.1 * max(upper, -lower)`;
    otherwise `c_seed = 0.5 * (lower + upper)`; start is
    `beta_seed = clip((c_seed - lower) / (upper - lower), 1e-3, 1 - 1e-3)`.
  Shapes match the free RV (`()` scalar for complete/partial shared variable,
  `(n_groups,)` for individual pooling). Transferred `parametric`/
  `prior_from_idata` branches emit no override.
- **Why changed:** `*` = `c * f` has a true zero-gradient saddle at
  `c = 0, f = 0`; a small interior start symmetric with the existing
  `UniformConstant` A9/A10 rule removes it without changing the prior,
  likelihood, operator formula or transfer branches. `**` = `c * (1 + f)` has
  derivative `1 + f ~ 1` with respect to `c` at `c = 0`, so it is not a
  stationary point and needs no perturbation. Seeding `BetaConstant` inside
  centered `**` was observed to shift M4-SMARTHOME `constants_variants.beta`
  into a much worse basin (e.g. Fridge MAE `0.0360 -> 0.0997`, +177%), which
  is why the hook is wired only through raw `SimpleMultiplicativeTimeSeries`.
- **Empirical evidence (development only):** D-TIMESEERS M2 variants, fast
  `mapx`, seed 42, `scaler=maxabs`, `scale_mode=individual`,
  `sigma_pool_type=individual`, compared against campaign baseline:
  - M2-NORMAL: 23 metrics improved >1% (all in `raw_product_star`), 0
    regressions or missing metrics. `raw_product_star` all_year MAE
    `90.1146 -> 80.1052` (-11.11%), MSE `12654.47 -> 10176.02` (-19.59%),
    RMSE `112.49 -> 100.88` (-10.33%); `summer_1` MSE
    `56863.68 -> 20636.13` (-63.71%).
  - M2-BETA: 22 metrics improved >1% (all in `raw_product_star`), 0
    regressions or missing metrics. `raw_product_star` all_year MAE
    `90.1173 -> 80.5297` (-10.64%), MSE `12654.45 -> 10224.56` (-19.20%),
    RMSE `112.49 -> 101.12` (-10.11%); `summer_1` MSE
    `56791.02 -> 21106.80` (-62.83%).
  - M2-UNIFORM all 96 metrics unchanged (0 deltas); all centered `**` and
    positive-interval Beta variants unchanged; M4-SMARTHOME
    `constants_variants.normal`/`beta` (centered `**`) unchanged (all deltas
    0.0%).
  - Artifacts:
    `loop/dev/challenge/campaigns/challenge-20261230T004647Z-97667/experiments/E-0004-h-002-constant-operator-vs-anchor/worker_artifacts/signed_constant_m2_comparison.json`
    and `signed_constant_smarthome_comparison.json`.
- **How to revert A17:**
  1. In `src/vangja/components/normal_constant.py` and
     `src/vangja/components/beta_constant.py`, remove
     `self._native_initval_vars` initialisation and reset, remove the
     `_native_initval_vars.append(...)` lines in native branches, and delete
     `_get_raw_product_initval` (the `_get_initval` methods already return
     `{}`).
  2. In `src/vangja/time_series.py`, delete
     `TimeSeriesModel._get_raw_product_initval`,
     `CombinedTimeSeries._get_raw_product_initval` and
     `SimpleMultiplicativeTimeSeries._get_initval`.
  3. Delete `TestSignedConstantInteriorInitval` from
     `tests/test_components_audit_fixes.py` (including the centered/raw
     hook test).
  4. Restore spec sections listed below and remove this ledger entry.
- **Guard tests:** `tests/test_components_audit_fixes.py`
  (`TestSignedConstantInteriorInitval`),
  `tests/test_uniform_constant_anchor.py`,
  `tests/test_transfer_learning.py`,
  `tests/test_components.py`.

## A18. NormalConstant partial-pooling offset centering and extreme-shrinkage scale start

**Status:** **accepted** in campaign `challenge-20261230T004647Z-97667`
(E-0008; development-only evidence on M2-NORMAL; commit `8f676ad`).

- **Files/functions:** `src/vangja/components/normal_constant.py`
  (`NormalConstant.__init__`, `_partial_definition`, `definition`,
  `_get_initval`); `tests/test_components_audit_fixes.py`
  (`TestNormalConstantPartialHierarchy`, partial expectation in
  `TestSignedConstantInteriorInitval`).
- **Old:**
  - `_partial_definition` used uncentered `c_offset ~ Normal(0, 1)` in
    `c = c_shared + c_offset * c_sigma`, so a common location shift could be
    traded between `c_shared` and the mean of the group offsets and `c_shared`
    was not the exact population mean of `c`.
  - `_get_initval` returned `{}` unconditionally. PyMC therefore initialized
    `c_sigma ~ HalfNormal(sigma=sd / shrinkage_strength)` in transformed
    space at its prior scale (`log(0.001)` for `sd=1`,
    `shrinkage_strength=1000`). On M2-NORMAL `partial_constant_star_star`
    this produced a max-iteration L-BFGS-B stop (`status=1`,
    `fun=-4201.09`, 10001 evaluations) and a poor MAP basin
    (`all_year` MAE 82.5314, MSE 10690.88).
- **New:**
  - In `_partial_definition`, when `n_groups > 1`:
    ```python
    if self.n_groups > 1:
        c_offset = c_offset - pm.math.mean(c_offset)
    ```
    so `c_shared` is the exact group mean; `n_groups == 1` keeps the sole
    group offset uncentered so a singleton partial model can still deviate.
    The `HalfNormal` prior on `c_sigma` and all transfer branches/priors are
    unchanged; effective hierarchy `sd` is stored in
    `self._partial_hierarchy_sd` during definition.
  - `_get_initval` now returns only for partial pooling:
    ```python
    scale = max(
        float(hierarchy_sd) / float(self.shrinkage_strength),
        0.1 * float(hierarchy_sd),
    )
    result[f"nc_{self.model_idx} - c_sigma"] = float(scale)
    ```
    where `hierarchy_sd` is the source posterior sd on transferred branches
    and `self.sd` otherwise. Complete/individual pooling still return `{}`;
    the free location variable (`c` or `c_shared`) is never overridden.
    For `shrinkage_strength <= 10` the value equals the prior scale/PyMC
    default; for `shrinkage_strength=1000`, `sd=1` it raises the start from
    `0.001` to `0.1`.
- **Why changed:** mean-centering group offsets removes the location gauge
  between the hierarchical mean and the offsets (the same identifiability
  convention as `UniformConstant` offset centering, without adding an
  anchor parameter). Extreme shrinkage makes the `HalfNormal` prior scale
  tiny relative to the data scale; initializing the scale at that boundary
  left L-BFGS-B truncated at a poor MAP point. Flooring the *initial point*
  (not the prior) at one tenth of the base scale avoids that boundary without
  changing the model distribution. BetaConstant was re-checked for moments,
  Beta-space partial hierarchy, support clipping and anchor need; bounded
  support already limits scale, alternative Beta scale/centering starts did
  not improve M2-BETA `positive_interval_probe` by >1%, so BetaConstant and
  no `shared_anchor` API are unchanged.
- **Empirical evidence (development only):** D-TIMESEERS M2-NORMAL fast
  `mapx`, seed 42, `scaler=maxabs`, `scale_mode=individual`,
  `sigma_pool_type=individual`: `partial_constant_star_star` improved all 24
  metrics >1% with 0 regressions or missing. `all_year` MAE
  `82.5314 -> 79.3423` (-3.86%), MSE `10690.88 -> 9982.55` (-6.63%), RMSE
  `103.3967 -> 99.9127` (-3.37%), MAPE `0.018443 -> 0.017724` (-3.90%);
  `summer_2` MSE `10525.04 -> 8444.71` (-19.77%); `winter_2` MAE
  `152.8686 -> 131.4189` (-14.03%), MSE `37326.15 -> 27895.99` (-25.26%);
  weakest split `winter_1` MAE -1.80%, MSE -3.93%. M2-BETA and M2-UNIFORM
  were bit-identical (0 deltas); M3/M4-SMARTHOME `constants_variants.normal`
  and `.beta` use individual pooling and are unchanged (0.0% deltas).
  Artifacts:
  `loop/dev/challenge/campaigns/challenge-20261230T004647Z-97667/experiments/E-0008-h-006-normal-beta-constants/worker_artifacts/normal_partial_candidate_comparison.json`
  and `diag_smarthome_constants.json`.
- **How to revert A18:**
  1. In `src/vangja/components/normal_constant.py`, remove
     `self._partial_hierarchy_sd: float | None = None` from `__init__`,
     remove `self._partial_hierarchy_sd = None` and
     `self._partial_hierarchy_sd = float(sd)` assignments, delete the
     `if self.n_groups > 1: c_offset = c_offset - pm.math.mean(c_offset)`
     block in `_partial_definition`, and restore `_get_initval` body to
     `return {}` (keep the A17 `_get_raw_product_initval` hook).
  2. In `tests/test_components_audit_fixes.py`, delete
     `TestNormalConstantPartialHierarchy` and restore the partial branch of
     `TestSignedConstantInteriorInitval.test_normal_constant_native_initvals_break_zero_saddle`
     to assert `nc._get_initval({}, model) == {}` for every pooling mode.
  3. Restore `loop/dev/challenge/specs/components/normal-constant.md`,
     `components/beta-constant.md`, `components/constants-operator-conventions.md`,
     `models/constant-operator-shared-anchor-investigation.md`, and
     `models/model-2-timeseers-like.md` sections 2/3/4/6/8/9/10 to their
     pre-A18 text and remove this ledger entry.
- **Guard tests:** `tests/test_components_audit_fixes.py`
  (`TestNormalConstantPartialHierarchy`, `TestSignedConstantInteriorInitval`,
  F1/F12 tests), `tests/test_components.py`,
  `tests/test_transfer_learning.py`, `tests/test_regularization.py`,
  `tests/test_uniform_constant_anchor.py`.

## A19. Individual-pooling per-coefficient seasonal transfer cap

**Status:** **accepted** in campaign `challenge-20261230T004647Z-97667`
(E-0009; individual-pooling target development evidence only; commit
`8f676ad`).

- **Files/functions:** `src/vangja/components/fourier_seasonality.py`,
  `FourierSeasonality._individual_definition` seasonal transfer potential;
  docstring loss paragraph; `tests/test_regularization.py`
  (`TestSeasonalRegularizationScale`).
- **Old (aggregate-curve energy cap in individual pooling, same as
  complete/partial):**
  ```python
  old = pm.math.sum(reg_x * transferred_beta_mean, axis=1)
  new = pm.math.dot(beta, reg_x.T)
  ...
  pm.Potential(
      f"{beta_key} - loss",
      self.loss_factor_for_tune
      * pm.math.sum(
          lam
          * pm.math.minimum(
              0, pm.math.dot(old, old) - pm.math.sum(new * new, axis=1)
          )
      ),
  )
  ```
  i.e. `V = loss * sum_g lambda_g * min(0, ||f_old||^2 - ||f_new,g||^2)`.
- **New (individual pooling only):**
  ```python
  coef_energy = np.sum(reg_x**2, axis=0)
  old_beta = pt.as_tensor(transferred_beta_mean)
  ...
  pm.Potential(
      f"{beta_key} - loss",
      self.loss_factor_for_tune
      * pm.math.sum(
          lam
          * pm.math.sum(
              coef_energy
              * pm.math.minimum(
                  0, pm.math.sqr(old_beta) - pm.math.sqr(beta)
              ),
              axis=-1,
          )
      ),
  )
  ```
  i.e. `V = loss * sum_g lambda_g * sum_k E_k * min(0,
  beta_old,k^2 - beta_new,g,k^2)` with `E_k = sum_t phi_k(t)^2` the
  full-period grid energy of Fourier basis column `k`. Complete and partial
  pooling keep the aggregate curve-energy cap; their seasonal curve is
  shared/hierarchically tied across groups. For proportional coefficient
  rescaling the two forms coincide on an orthogonal full-period grid because
  `sum_k E_k beta_k^2 = ||f||^2` (checked by the existing probe and
  proportional-rescaling tests).
- **Why changed:** the previous aggregate cap only penalised total seasonal
  energy, so an individual series could redistribute energy across Fourier
  harmonics at equal or lower total energy into a different seasonal shape
  (the gap noted in `core/transfer-regularization-potentials` section 4).
  Individual pooling has no hierarchical shrinkage across groups, so the
  per-coefficient cap is the natural one-sided shape cap there. It remains
  one-sided and non-positive (`V <= 0`) and keeps the exact half-period gate
  (`period > 2*n_obs,g`). Complete and partial pooling were left unchanged
  because a full-pooling attempt on M3-SMARTHOME regressed Furnace 1
  (pfi raw `*` MAE +18.5%, MSE +38.4%), while this individual-only scope has
  no M3-SMARTHOME effect. The cap is defined on the unshifted coefficient
  basis; it is invariant to overall amplitude scaling but not to arbitrary
  sin/cos phase rotations, so combining it with a learned `shift_for_tune`
  rotation can penalise coefficient rotation (documented limitation; the
  affected M3/M4-STOCKS cases have shift disabled because target stock spans
  are below the quarter-period auto gate).
- **Empirical evidence (development only):** fast `mapx`, seed 42, current
  baseline `baselines.json` (E-0008 guardrail):
  - M3-STOCKS target: 9 metric improvements >1%, 0 regressions. `transfer_only`
    AAPL MAE `62.9036 -> 53.8333` (-14.42%), MSE `8168.49 -> 6192.88`
    (-24.19%), RMSE `90.3797 -> 78.6948` (-12.93%), MAPE `4.6811 -> 4.0027`
    (-14.49%); META MAE `42.2951 -> 37.9372` (-10.30%), MSE
    `2774.17 -> 2259.73` (-18.54%); XOM MSE `758.311 -> 746.832` (-1.51%).
    `main`, `no_transfer`, `target_only` arms unchanged.
  - M4-STOCKS affected guardrail: 22 metric improvements >1%, 0 regressions
    (transfer_only AAPL MAE `4.2069 -> 3.8233` -9.12%, MSE `28.380 ->
    26.123` -7.95%; AMZN MAE -4.95%, MSE -8.28%; BRK-B MAE -2.79%, MSE
    -4.90%; etc.; worst non-improved metric remains within case tolerance).
  - M3-RADTKE, M3-SMARTHOME, M4-RADTKE and M4-SMARTHOME are bit-identical
    (0 improvements, 0 regressions); other 16 guardrail cases do not enable
    `loss_factor_for_tune` or use individual Fourier transfer with loss.
  - Artifacts:
    `loop/dev/challenge/campaigns/challenge-20261230T004647Z-97667/experiments/E-0009-h-007-transfer-regularization/worker_artifacts/individual_percoef_targets.json`
    and `affected_guardrails_targets.json`.
- **How to revert A19:**
  1. In `src/vangja/components/fourier_seasonality.py`,
     `FourierSeasonality._individual_definition`, replace the
     `coef_energy` / `old_beta` block and the inner
     `pm.math.sum(coef_energy * pm.math.minimum(...), axis=-1)` potential with
     the old aggregate-curve snippets above, and restore the old loss
     docstring paragraph.
  2. In `tests/test_regularization.py`, remove
     `_expected_individual_coefficient_penalty`,
     `test_individual_caps_each_coefficient_at_transferred_energy`,
     `test_individual_penalizes_equal_energy_shape_redistribution`, and
     `test_individual_cap_respects_half_period_gate`; restore the original
     `test_consistency_across_pooling_modes` docstring if desired.
  3. Restore `loop/dev/challenge/specs/core/transfer-regularization-potentials.md`
     and `loop/dev/challenge/specs/matrices/math-sign-gradient-matrix.md`
     sections 2/3/4/6/7/8/9/10 to their pre-A19 text and remove this ledger
     entry.
- **Guard tests:** `tests/test_regularization.py` (including the three new
  individual per-coefficient tests and proportional-rescaling consistency),
  `tests/test_components.py`, `tests/test_transfer_learning.py`,
  `tests/test_components_audit_fixes.py`.

## A20. FourierSeasonality co-learning partial hierarchy scale

**Status:** implemented working-tree fix for the remaining M4-SYNTHETIC
baseline failure; development-only evidence.

- **Files/functions:** `src/vangja/components/fourier_seasonality.py`
  (`_partial_definition`); `src/vangja/time_series.py` (`fit` stores
  `self.data.attrs["include_source_in_target"]`);
  `loop/dev/challenge/looplib/models.py` (`_run_synthetic_transfer` uses the
  explicit `include_source_in_target`/`source_data` path without duplicate
  source concatenation).
- **Old:** partial-pooling transfer always used
  `beta_sigma ~ HalfNormal(beta_sd / shrinkage_strength)`. In co-learning
  (`include_source_in_target=True`, source appended as reserved group
  `source`) with `prior_from_idata`/`parametric` transfer and no amplitude cap,
  dividing the source posterior sd again by `shrinkage_strength` (e.g. 10)
  collapsed MAP `beta_sigma` to ~4e-5, made all target groups share the source
  yearly Fourier shape, and produced M4-SYNTHETIC median relative MAE
  0.621/0.622 vs no-transfer 0.276.
- **New:** when transfer is active, the source is explicitly in the target
  likelihood via `data.attrs["include_source_in_target"]` plus reserved group
  `source`, and `loss_factor_for_tune == 0`, the hierarchy scale is
  `beta_sd / min(shrinkage_strength, 1.0)` (source posterior sd; values below
  1 still widen). Amplitude-capped co-learning (`loss_factor_for_tune > 0`)
  and transfer-only fits retain `beta_sd / shrinkage_strength`. Co-learning
  provenance is explicit plumbing, not source-value matching; the
  M4-SYNTHETIC model runner no longer duplicates context by concatenating it
  before `include_source_in_target` appends the same source group again.
- **Why:** `beta_sd` from `prior_from_idata` is already the source posterior
  uncertainty; applying `shrinkage_strength` a second time to that sd makes the
  hierarchy prior near-degenerate and forces MAP to complete pooling around the
  source seasonality. The cap distinction is explicit contract scope:
  amplitude-capped co-learning keeps `shrinkage_strength` as its width
  control, while unregularized co-learning uses the source posterior sd.
- **Empirical evidence (development only, fast mapx seed 42):** M4-SYNTHETIC
  gate passes: no-transfer median relative MAE `0.2758`, parametric
  `0.6212 -> 0.1461`, prior_from_idata `0.6220 -> 0.1454` (single-source
  explicit path); all five target series improve and `M4-SYNTHETIC` status
  becomes passed. Guardrail M4-STOCKS main is unchanged by construction
  (`loss_factor_for_tune=1` path keeps old scale); M4-SYNTHETIC runner no
  longer duplicates the context group.
- **How to revert A20:** remove the `source_in_likelihood` branch and restore
  unconditional `beta_sigma = HalfNormal(..., sigma=beta_sd /
  self.shrinkage_strength)`; remove the `self.data.attrs` write in `fit`;
  restore the concatenated `data_for_fit` line in
  `_run_synthetic_transfer`; remove the A20 tests/spec notes.
- **Guard tests:** `tests/test_components_audit_fixes.py::TestFourierCoLearningHierarchyScale`,
  `tests/test_time_series.py::test_source_appended_as_group`,
  `tests/test_challenge_loop.py` (M4 synthetic fixture/gate coverage).

## GATE-1. Model reference gates are one-sided on improvement

**Status:** implemented working-tree fix requested before the next campaign.

- **Files/functions:** `loop/dev/challenge/looplib/models.py::_gate_check`;
  `loop/02-challenge-loop-guide.md` initial reference gate rule.
- **Old:** `_gate_check` compared `abs(observed - reference) / reference <=
  tolerance`, so a lower-is-better metric that improved beyond the lower edge
  of the frozen two-sided band flipped the case from passed to failed
  (e.g. M1-AIR-MULT MAPE below `0.0405365`).
- **New:** MSE/RMSE/MAE/MAPE reference gates are one-sided upper bounds:
  fail only when `observed > reference * (1 + tolerance)`; improvement below
  the reference is always accepted. Gate artifacts record `bound`,
  `bound_side`, `signed_relative_error` and `within_tolerance`; degradation
  beyond tolerance still fails.
- **Why:** initial reference numbers are sanity/calibration anchors, not
  targets to hit from above; rejecting a model because it improved too much
  is a gate artifact. This does not widen degradation tolerance and does not
  accept a non-improving candidate under the campaign improvement margin.
- **How to revert GATE-1:** restore the old `rel <= tolerance` comparison in
  `_gate_check` and the two-sided ± wording in `loop/02-challenge-loop-guide.md`.
- **Guard tests:** `tests/test_challenge_loop.py::test_reference_gate_allows_over_improvement_but_rejects_degradation`.

## UTIL-8. Uncertainty interval diagnostics for M1 development model cases

**Status:** implemented working-tree instrumentation for campaign observability.

- **Files/functions:** `loop/dev/challenge/looplib/models.py`
  (`_interval_diagnostics`, `_uncertainty_metrics`); `_run_simple_air` and
  `_run_air_infer`; `loop/dev/challenge/looplib/campaign.py` (`METRIC_KEYS`);
  `loop/02-challenge-loop-guide.md`; `specs/models/model-1-prophet-like.md`.
- **Old:** M1-AIR-ADD/MULT and M1-AIR-INFER arms scored only point
  MSE/RMSE/MAE/MAPE from `predict()`. VI interval-centering and MAP
  interval-calibration defects were therefore invisible to targeted/guardrail
  metrics and their experiments were mechanically rejected as no-improvement.
- **New:** after point-forecast scoring, M1-AIR-ADD and M1-AIR-MULT compute
  `model.predict_uncertainty(horizon=365, uncertainty_samples=200,
  interval_width=0.95, random_seed=42)`; each M1-AIR-INFER arm does the same.
  Recorded diagnostics: lower-is-better `interval_midpoint_mae` (mean
  |interval midpoint - point yhat|), `interval_coverage_error_95`
  (|empirical coverage - 0.95|), `interval_score_95` (95% weighted interval
  score including width + miss penalties); informational `coverage_95` and
  `interval_mean_width_95`, plus matched row count. These three scored keys are
  included in campaign `METRIC_KEYS`, so standard improvement/regression gates
  apply. Existing point gates are unchanged.
- **Empirical diagnostics (development-only, seed 42):**
  M1-AIR-ADD interval midpoint MAE 0.0, coverage 0.818, width 121.29;
  M1-AIR-MULT midpoint MAE 0.0, coverage 0.727, width 59.18; M1-AIR-INFER ADVI
  midpoint MAE 6.95, coverage 1.0, width 292.37; NUTS midpoint MAE 0.95,
  coverage 0.636, width 60.33. This makes E-0013/E-0030-class fixes measurable.
- **How to revert UTIL-8:** remove the helper functions and their calls in
  `_run_simple_air`/`_run_air_infer`, remove the three METRIC_KEYS entries, and
  delete the guide/model-spec notes and tests.
- **Guard tests:** `tests/test_challenge_loop.py::test_interval_diagnostics_and_campaign_metric_keys`.

## LOOP-1. Blocked workers become needs_human_review; no supervisor calls in workers

**Status:** implemented working-tree harness fix.

- **Files/functions:** `loop/dev/challenge/looplib/campaign.py`
  (`_worker_prompt`, `_analyst_prompt`, `_evaluate_worker_stage`);
  `.pi/extensions/challenge-loop.js` detached-response fallback;
  `loop/dev/challenge/orchestrator_instructions.md`.
- **Old:** workers that called `contact_supervisor` detached from the
  foreground delegation; the extension received a `failed` status with
  "Detached for intercom coordination" and submitted a failed worker result
  before the child's eventual blocked answer could be used (E-0013/E-0028/
  E-0030 logged as `worker failed: worker subagent status=failed`). Even a
  direct JSON `{"status":"blocked"}` response was treated as one of failure.
- **New:** worker/analyst prompts forbid `contact_supervisor`/subagent tools
  and instruct direct return of blocked/needs_human_review JSON; a parsed
  status `blocked`/`needs_human_review` is routed to `_mark_needs_review`
  (restores backups and records needs_human_review decision) rather than
  `_reject_experiment`; detached intercom response fallback is labelled
  needs_human_review instead of failed. No source-code changes can be accepted
  from a blocked worker.
- **How to revert LOOP-1:** restore the old worker_status rejection branch,
  restore old prompt text, and remove the extension detached mapping.
- **Guard tests:** `tests/test_challenge_loop.py::test_blocked_worker_response_marks_needs_human_review`.

---

# B. Core fit / inference / prediction / uncertainty

## CORE-1 + DEP-1. Dependency upgrade and `find_MAP` migration (revert as one bundle)

**Files:** `pyproject.toml`, `uv.lock`, `src/vangja/time_series.py`
(`method == "mapx"` block, `method == "map"` block,
`_drop_dense_hess_inv`, tests mocking `find_MAP`), `src/vangja/types.py`.

- **Old dependency pins:** `pymc[nutpie]~=6.2`,
  `pymc-extras~=0.14.0`, `scikit-learn~=1.9.0`, `blackjax~=1.6.2`,
  `numba>=0.66.0`, `numpy>=2.0,<2.5` (installed pre-change: PyMC 6.2.0,
  PyTensor 3.2.4, NumPy 2.4.6, numba 0.66.0, pandas 3.0.5, arviz 1.3.0, JAX
  0.11.1).
- **New:** PyMC 6.5.1, PyTensor 3.4.1, pymc-extras 0.20.0, NumPy 2.5.5
  (`<2.6`), numba 0.68.1, JAX 0.12.2, NumPyro 0.23.0, pandas 3.1.2,
  arviz 1.4.0, scikit-learn 1.10.0, blackjax 1.7.1; plus dev/doc extras
  `black`, `pypandoc-binary`.
- **Old `mapx`:** monkeypatched
  `pymc_extras.inference.laplace_approx.find_map.minimize` to drop dense
  `hess_inv`, called `pmx.find_MAP(gradient_backend="jax",
  compile_kwargs={"mode": "JAX"}, ...)`. **Old `map`:** called
  `pm.find_MAP(start=..., maxeval=...)` returning a dict including
  transformed variables (`sigma_log__`), no MAP diagnostics.
- **New:** both use `pymc.find_MAP(... return_inferencedata=True,
  jitter=False, options={"maxiter": maxiter})`; mapx uses `backend="jax"`;
  both derive `map_approx` from `map_result.posterior` (no transformed `__log__`
  variables) and record `fit_info["map_diagnostics"]`.
- **Impact:** huge: optimizer/backend/library numerical differences, different
  MAP point/admissible `map_approx` keys, diagnostics now available for `map`,
  L-BFGS inverse Hessian serialization changed. Also `pymc_extras.find_MAP` is
  deprecated/removed as a callable module path in 0.20, so **do not revert this
  code while keeping the new lockfile**.
- **How to revert the whole bundle:**
  1. Restore old `pyproject.toml` dependency/extras sections and run
     `git show HEAD:uv.lock > uv.lock` (or `git checkout HEAD -- pyproject.toml
     uv.lock`), then `uv sync --frozen --extra test --extra datasets` (and
     other extras as needed).
  2. Restore `git show HEAD:src/vangja/time_series.py` `mapx`/`map` blocks
     (the `from pymc_extras... import find_map`, `.minimize` monkeypatch, old
     `pmx.find_MAP` call and old `pm.find_MAP(start=..., maxeval=...)`), or
     selectively reapply old snippets from the diff.
  3. Restore tests that patch `vangja.time_series.pmx.find_MAP` (currently
     patch `pm.find_MAP`), and `tests/test_map_multistart.py` old
     freeze/initval expectations if also reverting CORE-2.
  4. Keep the new `numpyro` extra only if still desired; `numpyro` is
     independent of the MAP code.
- **Partial switch while keeping new PyMC:** you can keep new deps and toggle
  `method="map"` to return dict by removing `return_inferencedata=True` (not
  recommended; reintroduces FutureWarning). You cannot restore the old
  `pymc_extras...find_map.minimize` monkeypatch on 0.20 without adding a
  compatibility shim.
- **Guard tests:** `tests/test_map_multistart.py`,
  `tests/test_time_series.py::TestFitSeedsAndSamplerDispatch`,
  `tests/test_components` etc.

## CORE-2. Multi-start MAP starts now perturb analytic start 0 in the same coordinate space

- **Files/functions:** `src/vangja/time_series.py`, `_named_initvals`,
  `_default_initvals`, `perturb_map_initvals`, `fit` mapx start-spec loop.
- **Old:** start 0 used `get_initval` dict keyed by RV objects (dropped by the
  old frozen `pmx.find_MAP`), starts 1..N perturbed `_default_initvals(model)`
  (default `model.initial_point`, transformed names such as `sigma_log__`).
- **New:** all starts use `_named_initvals(...)` (name-keyed analytic values);
  start 0 = analytic dict; starts 1..N = `Normal(0, 0.1)` perturbation of that
  same analytic dict. Labels changed from
  `frozen_analytic_dict` / `default_point_perturbed` to
  `analytic_dict` / `analytic_point_perturbed`.
- **Impact:** start point and therefore MAP objective and selected best start
  can differ; diagnostics `initval_origin` strings changed (consumers/tests may
  depend on them).
- **How to revert:** restore old start-specs:
  ```python
  default_point = _default_initvals(self.model)
  for start_index in range(1, map_starts):
      start_seed = map_start_seed(base_seed, start_index)
      start_specs.append(
          (perturb_map_initvals(default_point, start_seed), start_seed,
           "default_point_perturbed")
      )
  ```
  use `(initval_dict, seed, "frozen_analytic_dict")` for start 0, restore old
  labels, and restore old `_named_initvals` use only for perturbed starts if
  desired. Keep tests in sync (`tests/test_map_multistart.py`).
- **Guard tests:** `tests/test_map_multistart.py`.

## CORE-3. `random_seed` generator handling

- **Old:** `fit_info["random_seed"]` consumed one draw from a supplied
  `np.random.Generator`, then the original Generator was passed to backend
  (`pm.find_MAP`/`pm.fit` crashed on Generator; MCMC's recorded seed did not
  reproduce the trace). `map_starts > 1` used the recorded int for start 0.
- **New:** a `np.random.Generator` is resolved once to an integer seed
  (`integers(0, 2**31 - 1)`), `self.random_seed`/`fit_info["random_seed"]` and
  all stochastic calls use that int consistently; `map_starts > 1` uses the
  same resolved seed.
- **Impact:** same int seeds unchanged; Generator seeds now work and are
  reproducible; default `predict_uncertainty` and predictive sampling inherit
  that resolved seed (see CORE-8/CORE-12).
- **How to revert:** remove the `if isinstance(random_seed, np.random.Generator)`
  normalization block, set `self.random_seed = random_seed`, and restore
  `random_seed.integers(...)` inside `fit_info`; pass original `random_seed` to
  backends. Note this reintroduces crashes for Generator + mapx/VI.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestFitSeedingAndMetadata`.

## CORE-4. Input validation and row-dropping in `_process_data`

- **Old:** `data.reset_index(drop=True).dropna()` dropped rows with any NaN in
  any column; no validation of scikit enum/range; zero maxabs, constant minmax,
  all-NaN or single-timestamp data produced NaNs or deep errors; invalid
  `scaler`/`scale_mode`/`sigma_pool_type` silently fell through.
- **New:** validates columns and enums, drops rows only missing
  `ds`/`y`/`series`, records `n_dropped_rows`, validates non-empty data,
  non-zero maxabs denominator, non-constant minmax range, finite scaling values,
  and `ds_max > ds_min`; raises clear `ValueError` otherwise.
- **Impact:** previously accepted degenerate data now raises; extra columns
  containing NaN no longer drop otherwise-valid training rows; `fit_info` gains
  `n_dropped_rows`; `sigma_pool_type` validation rejects unknown values.
- **How to revert:** restore old `_process_data` body (start from
  `git show HEAD:src/vangja/time_series.py` around lines 524-590), remove
  `_validate_y_scale` calls, and remove `n_dropped_rows`/enum validation from
  `fit`; existing tests must be restored with it if testing old crash paths.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestInputValidation`.

## CORE-5. `_get_model_initvals` finite fallback for degenerate groups

- **Old:** `slope = (y1-y0)/T` with `T=0` produced `nan` initvals when a group
  had a single distinct timestamp.
- **New:** when `T` is zero/non-finite or slope/intercept non-finite, uses
  `slope=0.0`, `intercept=y0` (first sorted row).
- **Impact:** degenerate multi-series cases initialize finitely and can fit
  instead of failing with nan starts; normal multi-point initvals unchanged
  (modulo repeated identical timestamps).
- **How to revert:** restore old `idxmin/idxmax` direct division block.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestInputValidation`.

## CORE-6. `_make_future_df` / `predict(freq=...)` date grid

- **Old:** historical date grid always hardcoded `freq="D"` from `ds_min` to
  `ds_max`; future grid used
  `pd.date_range(ds_max, ds_max + pd.Timedelta(horizon, freq), inclusive="right")`
  which used pandas' default daily frequency and broke for `M`/`Y`, ignored
  `freq` for historical rows and returned no future rows for `h`.
- **New:** historical dates are the observed unique training dates
  (`self.data["ds"]`) for non-daily frequency, while daily predictions retain
  the full daily calendar from `ds_min` to `ds_max` (so multi-series histories
  with disjoint date ranges still produce predictions on gap dates such as
  Air Passengers 1960 alongside Peyton Manning 2007-2015); future dates are
  `ds_max + (i+1) * to_offset(freq)` for `i in range(horizon)`, sorted/
  deduplicated; `freq` is validated via `to_offset`; `horizon` must be integer
  >= 0.
- **Impact:** `predict`/`predict_uncertainty` row dates and row counts change
  for non-daily data and for any `freq != "D"`; historical rows follow training
  observations rather than a synthetic daily grid for non-daily freq, while
  daily predictions include gap dates as the pre-audit code did. This changes
  downstream merging/metrics for non-daily data and restores daily
  multi-series gap coverage.
- **How to revert:** restore old `_make_future_df` implementation using
  `freq="D"` historical and `pd.Timedelta(horizon, freq)` future; remove
  horizon validation. Note old `freq="M"/"Y"` raises in pandas 3.1.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestMakeFutureFrame`
  (including `test_daily_historical_grid_fills_disjoint_series_gap`),
  `tests/test_time_series.py::TestMakeFutureDataframe`.

## CORE-7. `predict` / `predict_uncertainty` component-column units

- **Old:** `yhat_*` was inverse-scaled, and only `lt_*` component columns were
  also inverse-scaled (`* scale + y_min`); every other component column
  (`ft_*`, `fs_*`, `uc_*`, `nc_*`, `bc_*`) stayed in scaled units, and
  multiple `lt_*` columns each added `y_min`.
- **New:** `yhat_*` and `yhat_lower/upper_*` are inverse-scaled; all
  component-specific diagnostic columns remain in the model's internal scaled
  space consistently for every component type.
- **Impact:** plots/tables consuming component columns (especially `lt_*`)
  change values; `predict_uncertainty` same contract. Total `yhat_*` unchanged
  except whatever other model fixes do.
- **How to revert:** restore the old final loop in `predict` and
  `predict_uncertainty` that rescales only `model_type.startswith("lt")` columns
  (`* scale + y_min`), or choose a different explicit component-units contract
  and document it.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestPredictComponentColumns`.

## CORE-8. `predict_uncertainty` seeding and MAP uncertainty algorithm

- **Old MCMC/VI:**
  `rng = np.random.default_rng(42)` and
  `noise_rng = np.random.default_rng(43)` always; ignored fit `random_seed`.
- **New MCMC/VI:** uses `random_seed` argument if given, else
  `self.random_seed` resolved at fit, else fallback 42; subsampling seed is
  `seed_base`, observation noise seed is `seed_base + 1`; new keyword
  `random_seed`.
- **Old MAP:** global `n_train = len(self.data)` for every group, global
  `ds_max = t_scale_params["ds_max"]` for all forecast distances, residual
  failure silently swallowed, fallback `sigma_scaled[0]` for missing group.
- **New MAP:** per-forecast-group row masks and per-group `n_train_group`,
  group training end date for `h`, group-specific fitted sigma fallback, and
  residual calibration failure emits `RuntimeWarning` then falls back to group
  sigma.
- **Impact:** different intervals/seeds whenever fit seed ≠ 42 or data is
  multi-series/unequal length; behavior on calibration failure now visible.
- **How to revert:** restore literal `default_rng(42)`/`default_rng(43)`, remove
  `random_seed` parameter, restore global `len(self.data)`/`ds_max`, and wrap
  `_compute_residual_stds` failure silently; if only reverting MAP algorithm,
  keep seed normalization? Revert independently with care.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestUncertaintyFixes`.

## CORE-9. `include_source_in_target=True` reserved-name and source validation

- **Old:** concatenated source rows with `series="source"` even if target
  already had a series named `"source"` (silently merged groups); missing
  `ds`/`y` raised KeyError/deep error.
- **New:** raises `ValueError` if target already contains `"source"` or if
  `source_data` lacks `ds`/`y`.
- **How to revert:** remove the two validation blocks at top of the
  `if include_source_in_target:` branch in `fit`.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestInputValidation`.

## CORE-10. `fit` returns `fit_info` and records extra metadata

- **Old:** `fit()` returned `None`; `fit_info` contained method/seed/
  target_accept/include_source/versions/fit_started_at (local naive ISO) and
  diagnostics.
- **New:** returns `self.fit_info`; adds `scaler`, `scale_mode`,
  `t_scale_params` (ISO strings), `optimization_method`, `maxiter`, `n`,
  `samples`, `tune`, `chains`, `cores`, `nuts_sampler`, `sigma_sd`,
  `sigma_pool_type`, `sigma_shrinkage_strength`, `n_dropped_rows`; timestamp
  now UTC (`+00:00`).
- **Impact:** additive for callers using `model.fit_info`; return value changes
  from None to dict; `fit_started_at` format/tz changes.
- **How to revert:** remove `return self.fit_info` and extra keys/UTC timestamp;
  restore old minimal dict. Keep `self.fit_started_at` if artifacts parse it.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestFitSeedingAndMetadata`.

## CORE-11. WAIC manual fallback formula and validation

- **Old:** `np.log(np.exp(pointwise).mean())`, only first
  `log_likelihood` data variable, `ddof=1` var, could overflow/NaN for large
  negative log-likelihoods or one draw.
- **New:** `scipy.special.logsumexp` with `-log(n)`, sums compatible
  log-likelihood vars, requires >=2 draws, same formulas in `utils` helper.
- **Impact:** WAIC/LOO-comparison values change only where old overflow/NaN or
  multi-variable groups; valid single-var tests same numerically to tolerance.
  One-draw WAIC now raises instead of NaN.
- **How to revert:** restore old `TimeSeriesModel.waic` manual block and old
  `_compare_waic_table` implementation from HEAD.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestWaicSummaryPlotting`,
  `tests/test_utils_audit_fixes.py`.

## CORE-12. `summary()` MAP key format and transformed variables

- **Old:** `np.atleast_1d` made `ndim == 0` unreachable, so scalar MAP entries
  became `name[0]`; `method="map"` map_approx included `sigma_log__`, also
  exposed.
- **New:** 0-d/scalar entries keep key `name`; dimensions >1 use `name[i]`;
  keys ending `_log__`/`__` are filtered; method `map` now returns untransformed
  posterior variables only.
- **Impact:** summary DataFrame index changes; downstream parsers expecting
  `[0]` need update.
- **How to revert:** restore old summary MAP loop; reverting method `map`
  posterior conversion requires CORE-1.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestWaicSummaryPlotting`.

## CORE-13. `plot_posterior()` uses ArviZ `plot_dist`

- **Old:** `az.plot_posterior` (removed in ArviZ 1.4; calling fails with
  AttributeError).
- **New:** `az.plot_dist(self.trace, var_names=..., group="posterior",
  **kwargs)`.
- **Impact:** works with current ArviZ; returned plotting object/axes layout
  differs from old ArviZ `plot_posterior`.
- **How to revert:** restore `az.plot_posterior` only together with pinning an
  ArviZ version that still provides it (old lock arviz 1.3? check HEAD lock);
  otherwise keep `plot_dist`.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestWaicSummaryPlotting`.

## CORE-14. `sample_prior_predictive` defaults to fit seed

- **Old:** `pm.sample_prior_predictive(draws=samples, random_seed=random_seed)`
  with default `None`, independent of fit seed.
- **New:** when `random_seed is None`, uses `self.random_seed` (fallback None if
  fit had no seed).
- **Impact:** prior predictive samples change for calls that omit seed after a
  seeded fit (now deterministic/reproducible from fit seed).
- **How to revert:** restore `random_seed=random_seed` directly.
- **Guard tests:** existing prior predictive tests.

## CORE-15. Marginal transfer digest includes transform dependencies

- **Files/functions:** `time_series.py::_get_marginal_digest_source_vars`,
  `marginal_transfer_prior`; `linear_trend.py` override.
- **Old:** `source_draws_sha256` hashed only declared marginal variables
  (for left-side `LinearTrend` parametric slope, declared `slope` only, even
  though mean/sd used `slope + sum(delta)`).
- **New:** digest includes `delta` when left-side param slope uses it (and
  when delta itself is parametric); summary exposes `digest_variables`. Digests
  for left-side parametric trend change; provenance becomes sensitive to delta.
- **Impact:** artifact hashes/contents only, not posterior geometry.
- **How to revert:** remove the hook and loop; hash declared variables only as
  before.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestMarginalTransferDigest`.

## CORE-16. Public exports and `FreqStr` / type additions

- `src/vangja/__init__.py` now exports `TimeSeriesModel`, `CombinedTimeSeries`,
  `AdditiveTimeSeries`, `MultiplicativeTimeSeries`,
  `SimpleMultiplicativeTimeSeries`, `types`; `__all__` sorted.
- `types.FreqStr` replaced invalid pandas-3 aliases (`Y`, `M`, `m`, `ps`, long
  aliases) with valid aliases (`D`, `h`, `min`, `s`, `ms`, `us`, `ns`, `W`,
  `ME`, `YE`, `QE`, `MS`, `YS`, `QS`, `B`).
- `types.Type` docs corrected (`max(abs(y))`), TScaleParams annotated
  datetime-like rather than float (runtime values were already timestamps).
- **Impact:** additive exports; type alias/static docs differ; any code
  importing removed `FreqStr` members would already fail pandas 3 date_range.
  No runtime change to fit/predict beyond CORE-6.
- **How to revert:** restore old `__init__.py`/`types.py` if exact old type
  surface required; keep `__all__` additions if not harmful.

## CORE-17. Component constructor validation for period/trend enums and grid bounds

- **Files/functions:** `src/vangja/components/fourier_seasonality.py::FourierSeasonality.__init__`,
  `src/vangja/components/linear_trend.py::LinearTrend.__init__`.
- **Old:** `FourierSeasonality(period=0)` / negative / NaN / inf periods were
  accepted at construction (later failing or creating invalid basis),
  `LinearTrend(delta_side=...)` accepted arbitrary strings, and negative
  `n_changepoints` / out-of-range `changepoint_range` were accepted until a
  later grid failure.
- **New:** constructor raises `ValueError` for non-finite/non-positive
  `period`, `delta_side` not in `{"left", "right"}`, negative
  `n_changepoints`, or `changepoint_range` outside `(0, 1]`. Valid finite
  values retain prior behaviour (`period` stored as float).
- **Impact:** invalid inputs now fail explicitly at construction; valid model
  graphs/predictions are unchanged.
- **How to revert:** remove the new validation blocks in both constructors and
  restore raw attribute assignment; remove/relax the constructor tests in
  `tests/test_challenge_loop.py`.
- **Guard tests:** `tests/test_challenge_loop.py::test_constructor_validations_found_by_challenge_probes`
  and the existing component tests.

## CORE-18. VI point forecasts use the exact variational posterior mean (Rao-Blackwellized)

**Status:** **accepted** in campaign `challenge-20261230T004647Z-97667`
(E-0001; targeted M1-AIR-INFER development evidence; commit `8f676ad`).

- **Files/functions:** `src/vangja/time_series.py` (`_ConstantPosteriorEntry`,
  `_PointPosteriorTrace`, `_variational_posterior_means`,
  `_variational_point_trace`, `TimeSeriesModel.fit`,
  `TimeSeriesModel._point_prediction_trace`, `TimeSeriesModel.predict`,
  `TimeSeriesModel.predict_uncertainty`, `TimeSeriesModel._compute_residual_stds`).
- **Old:** After `pm.fit` (ADVI/fullrank ADVI/SVGD), `fit` stored
  `self.trace = approx.sample(draws=self.samples, random_seed=resolved_seed)` and
  every point forecast (`predict`, the point columns of `predict_uncertainty`,
  and in-sample residual calibration) averaged those `samples` Monte Carlo draws
  in each component's `_predict_mcmc`. The variational posterior itself is a
  Gaussian in unconstrained space whose mean is available directly from the
  variational parameters, so the Monte Carlo average added avoidable
  `O(samples**-0.5)` noise on top of the variational approximation. On
  M1-AIR-INFER the fitted ADVI approximation (n=50000, seed 42) had a stable
  exact mean but draw-averaged forecasts varied materially with the sampling
  seed/count.
- **New:** For Gaussian variational approximations (`MeanField` / `FullRank`,
  detected by a `mu` parameter in the approximation group), `fit` computes the
  exact constrained-space posterior mean of every free RV:
  untransformed RVs use the variational mean `mu` directly; constrained RVs
  (e.g. log-normal `sigma`, logit Beta / interval Uniform constants) use
  32-point Gauss-Hermite quadrature over the model's transformed value graph
  (`model.replace_rvs_by_values([rv])`). This is stored as a single-draw
  `_PointPosteriorTrace` (`_point_trace`) used only by point-prediction paths
  through `_point_prediction_trace()`. `self.trace` is unchanged (still
  `samples` seeded posterior draws) and continues to drive `predict_uncertainty`
  bands, `summary`, `plot_*`, WAIC/LOO and diagnostics. Non-Gaussian
  approximations (e.g. SVGD) or extraction failures fall back to the old
  trace-mean behaviour.
- **Why changed (diagnosis):** M1-AIR-INFER's ADVI arm failed the reference
  tolerance gate on MSE (567.7868 vs reference 490.517, relative error 0.1575
  > 0.15) while map/mapx/nuts passed. Regression check: with the same fitted
  ADVI approximation at n=50000, seed 42, changing only the posterior draw seed
  gave MSE 520.3–691.7 across seeds/counts (1000 draws: 520–692; 100k–300k
  draws: 521–524); the exact variational mean gives MSE 520.5407. The ADVI
  approximation itself is converged only slowly at n=50000 (ELBO still moving),
  which remains a risk, but the dominant avoidable error in the point forecast
  was Monte Carlo noise from averaging a modest number of draws over a long
  extrapolation horizon.
- **Empirical evidence (development only):** `run_model_case("M1-AIR-INFER")`
  fast mode, seed 42, D-AIR, ADVI n=50000/samples=1000:
  - ADVI MSE 567.7868 → 520.5407 (-8.32%); RMSE 23.8283 → 22.8154 (-4.25%);
    MAE 21.5612 → 20.3355 (-5.68%); MAPE 0.043922 → 0.041296 (-5.98%).
  - Gate relative errors vs references: MSE 0.1575 → 0.0612 (all four metrics
    within 15% tolerance; `within_tolerance=true`), arm status failed → passed.
  - map, mapx and nuts arms are bit-identical to baseline (change is scoped to
    VI point predictions).
  - Diagnostic scripts and candidate artifact are under
    `loop/dev/challenge/campaigns/challenge-20261230T004647Z-97667/experiments/E-0001-h-baseline-m1-air-infer/worker_artifacts/`.
- **How to revert CORE-18:**
  1. In `src/vangja/time_series.py`, delete the module-level helpers
     `_ConstantPosteriorEntry`, `_PointPosteriorTrace`,
     `_variational_posterior_means`, and `_variational_point_trace`, and remove
     the `_point_trace` initialisation in `fit` plus the
     `_variational_point_trace(...)` assignment after `approx.sample(...)`.
  2. Remove `TimeSeriesModel._point_prediction_trace` and restore the three
     call sites to pass `self.trace` directly: `predict`, the point-forecast
     call in the MCMC/VI branch of `predict_uncertainty`, and
     `_compute_residual_stds`.
  3. Remove `tests/test_time_series.py::TestVariationalPointPrediction` (and the
     `_variational_posterior_means` import); existing ADVI reproducibility and
     seed tests remain valid.
  4. Revert the CORE-18 notes/log entries in
     `loop/dev/challenge/specs/core/inference-optimization-samplers.md` and
     `loop/dev/challenge/specs/models/model-1-prophet-like.md`.
- **Guard tests:** `tests/test_time_series.py::TestVariationalPointPrediction`,
  `tests/test_time_series.py::TestFitSeedsAndSamplerDispatch` (ADVI seed and
  reproducibility), `tests/test_components.py` ADVI tests,
  `tests/test_transfer_learning.py`.

## CORE-19. MAP/MAPX point forecasts apply damped AR(1) residual-persistence correction

**Status:** **accepted** in campaign `challenge-20261230T004647Z-97667`
(E-0010; development-only evidence; commit `8f676ad`).

- **Files/functions:** `src/vangja/time_series.py`
  (`TimeSeriesModel._ar1_residual_persistence`,
  `TimeSeriesModel._training_step_days`,
  `TimeSeriesModel._apply_map_residual_persistence_correction`,
  `TimeSeriesModel.predict`, `TimeSeriesModel.predict_uncertainty`),
  `tests/test_core_audit_fixes.py::TestMapResidualPersistenceCorrection`,
  `loop/dev/challenge/specs/core/prediction-inverse-scaling-uncertainty.md`.
- **Old:** MAP/MAPX point forecasts were the pure plug-in forward model at
  `map_approx`; in-sample residual autocorrelation affected only the MAP
  uncertainty interval scale, not future point forecasts. If residuals at the
  end of training persisted, the forecast at horizon `h` ignored that
  conditional residual expectation.
- **New:** For `method in {"map", "mapx"}` only, `predict` (before inverse
  scaling) and the MAP branch of `predict_uncertainty` add a per-group AR(1)
  residual-persistence correction to dates strictly after that group's last
  training date:
  - residuals are the in-sample scaled-space residuals `y - mu_map` in
    chronological training order (same group masks and `_predict` call as
    `_compute_residual_stds`);
  - centered residuals give the lag-1 autocorrelation `rho`, clamped to
    `(0, 0.95]`; non-positive, constant or short (`<3`) residual series skip the
    correction; the damped persistence weight is `w = rho**2` (variance share
    explained by the last residual);
  - for future date `t > group_max`, step `h = max(round((t - group_max) /
    median_training_spacing_days), 1)`; correction is
    `w**h * e_last_centered` in scaled space only while `w**h >= 0.5` (within
    the residual half-life), else 0, then inverse scaled once with the group's
    `y_min, y_max`.
  - Historical rows, `horizon=0` predictions, MCMC/VI point forecasts,
    component diagnostic columns, beyond-half-life rows, and fits whose
    forecast groups are complete pooling over multiple observed groups are
    unchanged.
- **Why changed:** A positive AR(1) residual at the forecast origin is an
  unbiased signal of the conditional mean error of the first future steps; the
  conditional expectation of an AR(1) residual `h` steps ahead is `rho**h`
  times the last residual. Because a single endpoint residual is noisy, the
  persistence weight is damped to its variance share `w = rho**2` and truncated
  at the half-life (`w**h >= 0.5`). This is the same residual-correlation
  heuristic already used for MAP interval calibration, now applied to the
  point forecast where it belongs. It uses training residuals only, is
  deterministic for a fixed fit, and requires no new priors/hyperparameters.
- **Empirical evidence (development only, target cases, seed 42):**
  - `M1-AIR-ADD` (`mapx`): MAE `34.9301 -> 34.4689` (-1.32%), MAPE
    `0.068423 -> 0.067319` (-1.62%), MSE `2067.02 -> 2058.78` (-0.40%), RMSE
    `45.4645 -> 45.3738` (-0.20%); status passed both.
  - `M1-AIR-MULT` (`mapx`): MSE `641.600 -> 636.681` (-0.77%), RMSE
    `25.3298 -> 25.2325` (-0.38%), MAE `21.0392 -> 20.5492` (-2.33%), MAPE
    `0.042070 -> 0.040902` (-2.79%); status passed both.
  - `M2-PARTIAL` (`mapx`, `horizon=0`): all 24 metrics bit-identical (no
    future rows beyond each group's training end, so the correction mask is
    empty) — unchanged.
  - `M1-AIR-INFER`: map/mapx arms improve (max -2.82%), ADVI/NUTS unchanged;
    status passed.
  - Guardrail subset (not the full matrix; see worker artifacts):
    `M1-CAVEAT` max worsen +0.03%, improve -0.21%; `M1-PEYTON` unchanged;
    `M1-MULTI-SEQ`, `M2-UNIFORM`, `M2-RADTKE-HIER`, `M3-RADTKE`,
    `M4-RADTKE`, `M3-SYNTHETIC` unchanged; `M3-SMARTHOME` and `M4-SMARTHOME`
    improve -0.15% with no worsen; `M3-STOCKS` improve -0.12% with no worsen;
    `M4-STOCKS` max worsen +0.10%, improve -0.26%; `M4-SYNTHETIC` max worsen
    +0.00%, improve -1.45% (baseline already failed); all statuses match
    baseline.
  - Diagnostic artifacts:
    `loop/dev/challenge/campaigns/challenge-20261230T004647Z-97667/experiments/E-0010-h-008-prediction-scaling-uncertainty/worker_artifacts/`.
- **How to revert CORE-19:**
  1. In `src/vangja/time_series.py`, delete the three methods
     `_ar1_residual_persistence`, `_training_step_days`, and
     `_apply_map_residual_persistence_correction`; remove the
     `forecasts = self._apply_map_residual_persistence_correction(forecasts, future)`
     calls from `predict` and from the MAP branch of `predict_uncertainty`;
     remove the CORE-19 test class
     `tests/test_core_audit_fixes.py::TestMapResidualPersistenceCorrection`.
  2. Remove the CORE-19 normative text from
     `loop/dev/challenge/specs/core/prediction-inverse-scaling-uncertainty.md`
     (sections 3, 4, 6, 8, 9 and the challenge-log entry) and this ledger
     entry/row.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestMapResidualPersistenceCorrection`,
  `tests/test_time_series.py`, `tests/test_challenge_loop.py`.

## CORE-20. Attenuated AR(1) residual-persistence propagation over a bounded 3-step horizon

**Status:** **accepted** in campaign `challenge-20261230T004647Z-97667`
(E-0029; development-only evidence; commit `8f676ad`). Extends and supersedes
the CORE-19 propagation rule.

- **Files/functions:** `src/vangja/time_series.py`
  (`_MAP_AR1_MAX_PERSISTENCE_STEPS`, `TimeSeriesModel._ar1_residual_persistence`,
  `TimeSeriesModel._apply_map_residual_persistence_correction`),
  `tests/test_core_audit_fixes.py::TestMapResidualPersistenceCorrection`,
  `loop/dev/challenge/specs/core/prediction-inverse-scaling-uncertainty.md`,
  `loop/dev/challenge/specs/models/model-1-prophet-like.md`.
- **Old (CORE-19):** `_ar1_residual_persistence` returned the squared weight
  `w = rho**2`; future correction was `w**h * e_last` only where `w**h >= 0.5`
  (residual half-life). For `h=1` this is a hard activation gate at
  `rho >= 0.7071`: origins/groups with `0 < rho < 0.7071` received zero
  correction, while `rho` just above `0.7071` jumped to ~`0.5 * e_last`; beyond
  the half-life the tail was truncated (for `h>=2`, only `rho>~0.84` stayed
  active). Rolling-origin diagnostics show this left most origins inactive,
  including every D-PEYTON origin (observed `rho ~ 0.53-0.62`).
- **New:** `_ar1_residual_persistence` returns the clamped positive lag-1
  autocorrelation `rho` (0, 0.95] and the last centered residual. For each
  future step `h` (median training spacing, `h>=1`) strictly after the group's
  last training date, the correction is
  `rho**(h + 1) * e_last = rho**2 * rho**(h - 1) * e_last`: step 1 keeps the
  CORE-19 variance-share endpoint attenuation `rho**2`, subsequent steps decay
  at the AR(1) autocorrelation rate `rho` (no per-step re-squaring), and the
  correction is bounded to the first `_MAP_AR1_MAX_PERSISTENCE_STEPS = 3`
  steps. There is no `rho` activation/threshold gate; for every positively
  autocorrelated residual sequence the coefficient is smooth in `rho` and
  strictly decreases with horizon. Scope guards are unchanged: MAP/MAPX only,
  per-group future rows only, skipped for non-positive/constant/short residual
  sequences and complete-pooled multi-series fits, horizon=0 and MCMC/VI
  unchanged, component diagnostic columns remain scaled.
- **Why changed:** rolling-origin validation of CORE-19 showed the hard
  `w**h >= 0.5` gate made the correction effectively a single-origin
  high-`rho` switch (D-AIR origin 132 and briefly 108/120) rather than a general
  residual-persistence rule. On D-AIR the candidate's bounded attenuated AR(1)
  propagation improves error across the majority of rolling origins (including
  origins with `rho<0.707` where CORE-19 did nothing); on D-PEYTON the
  correction stays neutral (bounded to 3 daily steps). The 3-step horizon is
  motivated by the training residual ACF (e.g. D-AIR origin 132 ADD ACF lags
  `[0.737, 0.330, -0.043, -0.286, ...]`, MULT `[0.738, 0.517, 0.251, 0.095,
  -0.006, ...]`), which is negligible/non-positive beyond lag 3, and by
  rolling-origin checks where longer geometric extrapolation degrades error.
- **Empirical evidence (development only, mapx seed 42):**
  - Rolling origins (6 D-AIR ADD, 6 D-AIR MULT, 5 D-PEYTON origins; candidate
    vs CORE-19 baseline): D-AIR ADD mean MAE `-3.31%`, mean MSE `-5.16%`,
    4 origins improved >0.5% and 0 worsened >0.5%; D-AIR MULT mean MAE
    `-1.76%`, mean MSE `-2.34%`, 4 improved and 1 worsened >0.5% (max worsen
    `+0.84%` MAE); D-PEYTON mean MAE `+0.04%`, mean MSE `-0.01%`, all
    `|change| <= 0.25%` (neutral). Artifacts:
    `loop/dev/challenge/campaigns/challenge-20261230T004647Z-97667/experiments/E-0029-h-follow-029/worker_artifacts/rolling_origin_validation.{json,csv}`.
  - `M1-AIR-ADD`: MSE `2058.781 -> 2022.369` (-1.77%), RMSE
    `45.374 -> 44.971` (-0.89%), MAE `34.469 -> 33.873` (-1.73%), MAPE
    `0.067317 -> 0.065835` (-2.20%); status passed.
  - `M1-AIR-MULT`: MSE `636.681 -> 653.556` (+2.65%), RMSE
    `25.233 -> 25.565` (+1.32%), MAE `20.549 -> 20.455` (-0.46%), MAPE
    `0.040895 -> 0.040609` (-0.70%); status passed (MAPE stays above the
    two-sided reference lower tolerance bound `0.0405365`).
  - `M1-PEYTON`: MSE `0.292124 -> 0.292141`, MAE
    `0.418711 -> 0.418710`, MAPE `0.053934 -> 0.053930`; status passed.
  - `M2-PARTIAL`: all 24 metrics bit-identical (horizon=0, no future rows).
    Out-of-sample D-TIMESEERS diagnostics (`M2-PARTIAL`/`M2-INDIVIDUAL`,
    cutoffs 2019-01-01 and 2019-07-01, mapx seed 42) show residual lag-1
    autocorrelation mostly non-positive or `<= 0.09` per group, so the bounded
    correction changes metrics by `<0.01%`; artifacts
    `worker_artifacts/m2_oos_diag.json`.
  - Guardrail subset (not the full 22-case matrix): `M1-CAVEAT`,
    `M1-MULTI-SEQ`, `M1-MULTI-SIM`, `M2-RADTKE-HIER` all status passed with no
    regressions; only improvements `M1-CAVEAT` air simultaneous MAE `-1.02%`,
    MAPE `-1.35%`; artifact `worker_artifacts/candidate_guardrail_subset.json`.
  - Target validation candidate artifact:
    `worker_artifacts/candidate_targeted_validation.json`.
- **How to revert CORE-20:**
  1. In `src/vangja/time_series.py`, remove the module constant
     `_MAP_AR1_MAX_PERSISTENCE_STEPS = 3`; in `_ar1_residual_persistence`
     return `rho * rho` (restore the squared-weight contract/docstring); in
     `_apply_map_residual_persistence_correction` restore
     `weight, last_residual = params`, `persistence = np.power(weight, steps)`,
     `active = future_mask & (persistence >= 0.5)`, and remove the
     `steps <= _MAP_AR1_MAX_PERSISTENCE_STEPS` horizon bound.
  2. In `tests/test_core_audit_fixes.py::TestMapResidualPersistenceCorrection`,
     restore `weight == pytest.approx(expected_rho**2)` and
     `weight <= 0.95**2`, restore the thresholded expected values
     `[2.0 * 0.8**h if h <= 3 else 0.0 for h in range(1, 6)]`, and delete
     `test_map_residual_persistence_extends_ar1_decay_below_old_gate`.
  3. Restore the CORE-19 propagation/half-life wording in both specs and
     remove the CORE-20 spec/ledger entry and reversal-matrix row. To revert
     the whole feature to pre-CORE-19, follow the CORE-19 reversal steps.
- **Guard tests:** `tests/test_core_audit_fixes.py::TestMapResidualPersistenceCorrection`,
  `tests/test_time_series.py`, `tests/test_challenge_loop.py`.

---

# C. Utilities / metrics / evaluation changes

## UTIL-1. `metrics()` alignment, pooling, and new `group_mapping`

- **Files/functions:** `src/vangja/utils.py::metrics`.
- **Old:** group codes recomputed from `y_true` alone; partial/individual subsets
  could silently score wrong `yhat_k`; complete pooling with multiple truth
  series returned one pooled row indexed by first series name, merging duplicate
  dates with shared yhat.
- **New:** optional `group_mapping={code: series_name}` to align by series name;
  when omitted, partial/individual raises `ValueError` if number of `yhat_*`
  columns differs from unique series count; complete pooling with multiple
  series evaluates each series independently against `yhat_0` and returns one
  row per series.
- **Impact:** metric rows/values change for subset and complete-pooling
  multi-series calls; previously silent wrong scores now raise unless mapping
  passed.
- **How to revert:** restore old `metrics` body from HEAD; remove `group_mapping`
  parameter and associated validation.
- **Guard tests:** `tests/test_utils.py`, `tests/test_utils_extended.py`,
  `tests/test_utils_audit_fixes.py`.

## UTIL-2. `compare_models()` version detection and WAIC robustness

- **Old:** `try: az.compare(..., ic=ic) except TypeError: fallback` swallowed
  any internal TypeError; WAIC helper used `np.exp` overflow formula, first
  variable only, one-draw allowed.
- **New:** uses `inspect.signature(az.compare)` to see whether `ic` is supported
  (arity/VAR_KEYWORD); genuine TypeErrors propagate; WAIC helper uses logsumexp,
  sums compatible vars, requires >=2 draws, selects obs dim by name.
- **Impact:** compare_models may now propagate errors that were previously
  masked; WAIC values for extreme/multi-var/one-draw cases differ or raise.
  Normal LOO/WAIC cases unchanged.
- **How to revert:** restore old try/except and old `_compare_waic_table` body.
- **Guard tests:** `tests/test_plot_utils.py`,
  `tests/test_utils_audit_fixes.py`.

## UTIL-3. `remove_random_gaps()` exact placement, RNG behavior, validation

- **Files/functions:** `src/vangja/utils.py::remove_random_gaps`.
- **Old:** greedy random start selection could place fewer than `n_gaps` blocks
  (silently breaking when no positions left); `gap_fraction` giving
  `int(n*f) == 0` returned unchanged; used global `np.random`.
- **New:** exact stars-and-bars placement guaranteeing exactly `n_gaps` gaps of
  `gap_size = int(n*gap_fraction)` rows (reserves separators when possible);
  supports optional `random_state` (`int`/`Generator`), uses legacy global
  `np.random` only when `None`; raises `ValueError` if `gap_size < 1`.
- **Impact:** missing-data pattern changes for same global seed; previously
  accepted tiny fractions now raise; `random_state` reproducible/local.
- **How to revert:** restore old greedy loop and remove `random_state`/gap_size
  validation. Check callers relying on under-removal edge case.
- **Guard tests:** `tests/test_utils_extended.py`,
  `tests/test_utils_audit_fixes.py`.

## UTIL-4. `get_group_definition()` no input mutation, empty input error

- **Old:** assigned `data["series"] = pd.Categorical(...)` in place, mutating
  caller DataFrame dtype; empty `complete` hit `iloc[0]` IndexError.
- **New:** uses local `pd.factorize(..., sort=True)` without modifying input;
  empty DataFrame raises clear `ValueError`; group codes/mapping same ordering
  for ordinary strings.
- **Impact:** caller frame dtype no longer changes; NaN/non-string series
  edge behaviour may differ; empty frame error clear.
- **How to revert:** restore old categorical assignment block and remove
  empty-input check (existing tests updated for old IndexError→ValueError).
- **Guard tests:** `tests/test_utils.py`, `tests/test_utils_audit_fixes.py`.

## UTIL-5. Predictive plotting/coverage group filtering and dimension detection

- **Files/functions:** `plot_prior_predictive`, `plot_posterior_predictive`,
  `prior_predictive_coverage`, new helpers `_identify_obs_dim`,
  `_prepare_predictive_selection`, `_extract_obs_matrix`, `_align_x_axis`,
  `_select_observed_data`.
- **Old:** passing only `series_idx` or only `group` silently ignored filter;
  obs dimension found by first dimension whose size equals `len(group)` (could
  pick chain/draw); unfiltered `t`/`data` could mismatch subset length and
  crash; missing `series_idx` produced NaN/warning.
- **New:** requires both or neither with clear `ValueError`; selects obs dim by
  name preference; validates series presence; filters `obs`, `t`, and `data`
  consistently (accepting full-group or pre-filtered arrays).
- **Impact:** only plotting/coverage calls with subset/multi-group/`t` inputs;
  previously ignored filters now apply or raise clear errors. `t=None` full
  coverage path unchanged.
- **How to revert:** restore old functions/helpers from HEAD; this reintroduces
  misalignment/crash edge cases.
- **Guard tests:** `tests/test_plot_utils.py`,
  `tests/test_utils_audit_fixes.py`.

## UTIL-6. `plot_prior_posterior()` validation

- **Old:** empty `var_names={}` caused ZeroDivisionError; unknown `dist` drew
  zero prior density silently.
- **New:** raises `ValueError` for empty variable list and unsupported dist;
  filters non-finite posterior samples before histogram range.
- **Impact:** previously silent/typo calls now fail loudly; test
  `test_unknown_dist_does_not_raise` was deliberately changed to
  `test_unknown_dist_raises`.
- **How to revert:** restore silent zero-pdf fallback / no empty check; restore
  old test expectation if old behavior intended.
- **Guard tests:** `tests/test_plot_utils.py`,
  `tests/test_utils_audit_fixes.py`.

## UTIL-7. `prior_sensitivity_analysis()` parameters and error propagation

- **Old:** hardcoded `predict(horizon=horizon, freq="D")` and
  `metrics(..., pool_type="complete")`; swallowed all metric exceptions into
  NaN rows.
- **New:** optional `freq` and `pool_type` kwargs (defaults remain `"D"` and
  `"complete"`); exceptions now propagate instead of becoming silent NaN.
- **Impact:** non-daily/multi-pooling experiments can pass correct args; failed
  metric computation now raises (caller sees failure).
- **How to revert:** restore hardcoded args and broad `except Exception: NaN`.
- **Guard tests:** `tests/test_utils_audit_fixes.py`.

---

# D. Datasets / data provenance / synthetic generators

## DATA-1. Synthetic generators: RNG stream and calendar-day seasonality

**Status:** **EMPIRICAL / REPRODUCIBILITY IMPACT.** Exact generated values
change for the same `seed` even on daily data because generator algorithm
changes (`np.random.seed` legacy MT vs `default_rng` PCG64).

- **Files/functions:** `src/vangja/datasets/synthetic.py`,
  `generate_multi_store_data`, `generate_hierarchical_products`.
- **Old:** called `np.random.seed(seed)` and drew from global `np.random`
  (mutating caller's global RNG state); trend/seasonality used row index
  `t = np.arange(n)` / normalized `linspace` and row-count period
  `365.25`/`7` (wrong physical period for `freq != "D"`).
- **New:** local `rng = np.random.default_rng(seed)` without global RNG
  mutation; trend/seasonality computed from calendar-day offsets
  (`t_days = (dates - dates[0]) / 1 day`), physical periods 365.25 and 7 days.
  `_fourier_series` itself unchanged.
- **Impact:** all synthetic benchmark values change for same seed; non-daily
  synthetic data previously had wrong seasonal periods. Global caller RNG state
  no longer changed.
- **How to revert:** restore `np.random.seed(seed)`/global draws and row-index
  `t`/`linspace` period calculations from HEAD. Keep `_fourier_series` helper.
- **Guard tests:** `tests/test_datasets.py`,
  `tests/test_datasets_audit_fixes.py`.

## DATA-2. Kaggle loaders: date bounds, empty data, smart-home timestamps

- **Files/functions:** `src/vangja/datasets/loaders.py`,
  `load_kaggle_temperature`, `load_smart_home_readings`,
  `_normalize_date_bounds`, `_parse_smart_home_time`,
  `_empty_temperature_frame`, `_empty_smart_home_frame`.
- **Old:** `end_date="YYYY-MM-DD"` compared to midnight, excluding the rest of
  the day; reversed date range not validated; empty filtered data crashed pandas
  3 resample; smart-home ignored source `time`/`timestamp` column and synthesized
  a 1-minute range from 2016-01-01 05:00, relying on post-dropna; malformed last
  row was not explicitly logged.
- **New:** midnight/date-only end is normalized to 23:59:59.999999999 of that
  day; `start_date > end_date` raises ValueError; empty/all-NaN returns typed
  empty DataFrame with expected columns before resampling; smart-home uses
  `time`/`timestamp` column if present (numeric Unix seconds or datetime
  strings), falls back to synthetic range only when absent; invalid timestamp /
  non-numeric rows dropped with warning logs. The Kaggle `HomeC.csv` source
  stores its 1-minute readings with `time` starting at a Unix timestamp but
  incrementing by exactly 1 second per row (503,910 rows span only ~5.8 days
  literally); `_parse_smart_home_time` now detects that sequential-second
  encoding and reconstructs the intended 1-minute grid from the first
  timestamp, yielding the documented 2016-01-01..2016-12-16 daily range and
  1,404 appliance rows (4×351).
- **Impact:** date-only end ranges include a full extra day; empty queries
  return empty frames instead of crashing; smart-home timestamps shift/series
  rows differ if source time column existed and old synthetic assumption was
  wrong; specifically the real HomeC file now restores the notebook-parity
  351-day appliance span (91 train / 260 test days per series) instead of a
  bogus 7-day span. Normal no-date-filter/mock data mostly same (fallback path
  preserved; genuine minute-spaced timestamps parsed directly).
- **How to revert:** restore old date filtering/resample blocks and old
  `usecols=columns`/`date_range` timestamp creation; remove helper validation
  and remove the sequential-second repair branch in
  `_parse_smart_home_time` (which restores the literal 7-day misparse).
- **Guard tests:** `tests/test_kaggle_loaders.py`,
  `tests/test_datasets_audit_fixes.py`,
  `tests/test_datasets_audit_fixes.py::test_smart_home_repairs_sequential_second_homec_timestamps`,
  `tests/test_challenge_loop.py` fixture shape checks.

## DATA-3. `load_stock_data()` dropped-ticker reporting and collision check

- **Files/functions:** `loaders.py::load_stock_data`,
  `stocks.py::_download_stock_data`.
- **Old:** tickers missing from either split were silently filtered out; two
  distinct tickers whose sanitized names collided (e.g. `BRK.B` vs `BRK/B`)
  could share/write the same cache file.
- **New:** `train_df.attrs["dropped_series"]` and
  `test_df.attrs["dropped_series"]` hold sorted dropped tickers + warning log;
  `_download_stock_data` raises `ValueError` if requested tickers collide on
  cache filename; `_safe_ticker_filename` itself unchanged; docstrings clarify
  exact inclusive window semantics.
- **Impact:** outputs gain attrs and warning; collision now errors instead of
  silently reusing wrong cache; data values/window behavior unchanged.
- **How to revert:** remove collision check and attrs/warning assignments;
  restore old docstrings if needed.
- **Guard tests:** `tests/test_stocks.py`,
  `tests/test_datasets_audit_fixes.py`.

## DATA-4. `generic_cache` strict validation and cutoff-safe loading

- **Files/functions:** `src/vangja/datasets/generic_cache.py` (whole module).
- **Old:** header-only/malformed caches could return empty dict/frame silently;
  per-unit invalid CSV skipped with `continue`; full CSV loaded into memory
  before filtering by origin; `load_context(shared=False)` could silently fall
  back to a shared context if present.
- **New:** `EmptyCacheError(FileNotFoundError, ValueError)` for files with no
  valid rows; malformed columns raise; per-unit malformed files raise; CSV
  streaming in 200k-row chunks applies cutoff before collection; parquet
  validated/filtered; `load_context(shared=False)` raises KeyError instead of
  shared fallback; training/context results include empty frames for codes seen
  after cutoff (availability preserved).
- **Impact:** invalid/empty cache now errors; training loaders no longer load
  future rows; shared fallback for non-shared datasets now errors. Dataset
  adapter behavior changes for cache-powered studies/loop.
- **How to revert:** restore old simpler loaders from HEAD (reintroduces empty
  acceptance, malformed skip, shared fallback). If only cutting behavior is
  wanted, keep validation but set cutoff=None in training loaders.
- **Guard tests:** `tests/test_datasets_audit_fixes.py`.

## DATA-5. `opsd_load.py` self-contained (no `next_loop`) + provenance hash

- **Old:** imported `next_loop.registry.DatasetSpec`, `next_loop.common` helpers,
  `next_loop.workflow_state.sha256_file`, and lazily
  `next_loop.audit._peer_country`; module raised ModuleNotFoundError after loop
  removal; `_record_file` could preserve stale SHA when file size changed.
- **New:** local `DatasetSpec` dataclass, local `utc_now`, `read_json`,
  `write_json_atomic`, `sha256_file`, `_peer_country`; `_record_file` tracks
  size+mtime+current SHA and recomputes hash whenever content changes (updates
  provenance).
- **Impact:** module now importable standalone; peer selection same nearest-
  capital math as removed helper; provenance hash always current.
- **How to revert:** requires restoring original `next_loop` modules (not in
  current tree) or keeping local shims; reverting only imports reintroduces
  ModuleNotFoundError. Old stale-hash provenance behavior can be restored by
  restoring old `_record_file`, not recommended.
- **Guard tests:** `tests/test_opsd_load.py`.

## DATA-6. Melbourne pedestrian cache applies transforms and records start bound

- **Files/functions:** `src/vangja/datasets/melbourne_pedestrian.py`,
  `aggregate_daily_counts`, `build_normalized_cache`, new `PRIMARY_START`;
  `loaders.py` NYC temperature docstring only (no value conversion).
- **Old:** `context_transform`/`target_transform` were recorded in metadata but
  not applied to written CSVs; hard-coded 2009-05-01 filter inside
  `aggregate_daily_counts` undocumented; invalid transforms not rejected until
  metadata building.
- **New:** `target_transform="log1p"` transforms daily targets
  (`log1p(max(y,0))`); `context_transform="comfort_gaussian"` applies
  `comfort_index` before writing context CSV; unknown transforms raise
  `ValueError`; `PRIMARY_START`/`start_bound` parameterizes start cutoff and
  metadata/provenance record it.
- **Impact:** cache values change when transforms requested (previously silently
  raw while metadata lied); start bound configurable; default start same
  2009-05-01.
- **How to revert:** remove transform application/validation and `start_bound`
  parameters, restore hard-coded date; keep warning that old metadata was
  misleading.
- **Guard tests:** `tests/test_datasets_audit_fixes.py`.

## DATA-7. NYC temperature docstring only

- `load_nyc_temperature` now documents what body always did: values remain
  **Kelvin** (daily mean or raw hourly), no unit conversion. No value/behaviour
  change; no reversal required unless old misleading docs wanted.

---

# E. Dependencies, docs, and non-modelling-only items

## DEP-1 / CORE-1 bundle

See CORE-1: reverting dependency pins without reverting `time_series.py` MAP
blocks breaks because `pymc_extras.inference.laplace_approx.find_map` no longer
exposes `.minimize` in pymc-extras 0.20 and old code monkeypatches it. Also
`pymc.find_MAP`/`az.plot_posterior`/pandas-3 alias changes require current code.
Keep old/new dependency switch paired with code switches.

## DOC-1. Fourier seasonal regularization sign

**No code change; documentation-only correction.** Implementation before and
after is:

```python
self.loss_factor_for_tune
* lam
* pm.math.minimum(0, pm.math.dot(old, old) - pm.math.dot(new, new))
```

`min(0, old_energy - new_energy) <= 0`, so growth gets a negative potential
(penalty) and shrinking gets 0. Old docs/architecture/failure-modes wrote a
leading minus, which would have turned growth into a positive reward. The
implementation and existing tests were already correct; docs were corrected.
No reversal needed unless old contradictory documentation wanted.

## DOC-2. README / API docs / notebook / exports

- README corrected component signatures (`NormalConstant(sd=...)`,
  required Uniform/Beta bounds, Beta defaults) and transfer examples now pass
  `t_scale_params=base_model.t_scale_params`; parametric description corrected
  to posterior mean/sd moment matching, not MAP.
- Documentation build: `pypandoc-binary` added to `docs` extra, `conf.py`
  prefers bundled pandoc binary, release read from installed package metadata,
  doctest-style `|y|` docstring substitutions escaped, API reference adds
  `relative_mae`, `persistence_forecast`, `get_sp500_tickers_at_date`.
- `docs/source/index.rst` fixed typo `02_case_study_stocks`
  (`02_case_stydy_stocks.ipynb` renamed to
  `02_case_study_stocks.ipynb`); first 7 stale `MISC` result-loading cells
  referencing removed `case_studies/stocks/results/` paths removed.
- These do not change package runtime behavior except documentation/API
  discoverability and notebook output.

## DOC-3. Tooling additions

- Added `black` to `dev` extra, `pypandoc-binary` to `docs` extra,
  `numpyro` to runtime dependencies so the advertised `nuts_sampler="numpyro"`
  is installed; removed no public APIs. Reverting `numpyro` requires removing it
  from `pyproject.toml`/`uv.lock` and `types.py`/README sampler claims if exact
  old install surface wanted.

## DECISION: E-0012 ADVI gradient-norm cap not adopted

The `E-0012-h-follow-012` candidate (`total_grad_norm_constraint=3000` for
ADVI/fullrank ADVI) is **not adopted**; the human-review item is resolved as
rejected/deferred. Reasons: the constant was selected on a noisy fixed-seed
sweep to keep M1-AIR-INFER inside the old two-sided reference band, is not
scale-free, changes every ADVI/fullrank fit globally with no override, and has
no other ADVI guardrail case. CORE-18's exact variational posterior mean
already makes the M1-AIR-INFER baseline pass. No gradient-cap code is retained;
a future attempt should be a new hypothesis with a scale-free/adaptive rule
and multi-seed confirmation. This is a documentation-only decision, no reversal
needed.

---

# Quick reversal matrix

| ID | Area | Old-vs-new result risk | Revert complexity | Must pair with |
|---|---|---|---|---|
| A1 | LinearTrend partial parametric delta_shared | changes prior/fits | low (one block) | A2/A3 tests |
| A2 | delta-only prior_from_idata | changes transfer activation | low (2 functions) | A1/A3 |
| A3 | individual-delta prior_from_idata | old crashed multi-group | medium | A1/A2 |
| A4 | Fourier shift_for_tune (incl. E-0006 auto policy) | changes model graph/forecasts | medium | none |
| A5 | tau orphan removal | changes free RV graph/diagnostics | low | regression tests |
| A6 | complete-pooling changepoint grid | changes multi-series trend | low | trend tests |
| A7 | Uniform partial transfer scale | changes hierarchy width | low | none |
| A8 | Uniform bound clipping | changes bounded transfer | low | none |
| A9 | anchored Uniform singleton | changes n_groups=1 fixed vs free | low | none |
| A10 | Beta partial scale + clip | changes Beta hierarchy/support | medium | none |
| A11 | Beta bounds validation | invalid input now errors | low | none |
| A12 | constant squeeze prediction | old crashed singleton | low | none |
| A13 | string initval keys | changes MAP starts | low+core init | CORE-2 |
| A18 | Normal partial centering + scale-start floor | changes partial Normal MAP fits | low | A17 tests |
| A19 | individual-pooling per-coefficient seasonal cap | changes individual Fourier transfer fits with loss>0 | low | tests/specs |
| A20 | Fourier co-learning hierarchy scale | changes M4 co-learning beta_sigma prior | low | A20 tests |
| CORE-1/DEP-1 | dependency + find_MAP migration | changes all MAP/fit numerics | high (bundle) | CORE-2/3/12/13 |
| CORE-2 | multistart base/labels | changes multistart points/diagnostics | medium | CORE-1/A13 |
| CORE-3 | Generator seed normalization | old crashed/inconsistent | low | CORE-8/12 |
| CORE-4 | data validation/dropna | degenerate data now errors | medium | tests |
| CORE-5 | finite initvals fallback | degenerate group init changes | low | none |
| CORE-6 | future date/freq grid | changes predict row dates/counts | medium | types FreqStr |
| CORE-7 | component column units | changes component/plot columns | medium | docs |
| CORE-8 | uncertainty seed/algorithm | changes intervals | medium | CORE-3 |
| CORE-9 | source name validation | collision now errors | low | none |
| CORE-10 | fit return + metadata | additive/JSON format changes | low | artifact tests |
| CORE-11 | WAIC formula | extreme/multi-var WAIC changes | medium | utils WAIC |
| CORE-12 | summary MAP keys | output index changes | low | CORE-1 |
| CORE-13 | plot_posterior ArviZ1.4 | old call broken on arviz1.4 | low+dep | DEP |
| CORE-14 | prior predictive seed | prior draws change with seed | low | CORE-3 |
| CORE-15 | marginal transfer digest | hash metadata changes | low | none |
| CORE-16 | exports/FreqStr | additive/type surface | low | CORE-6 |
| CORE-17 | constructor input validation | invalid inputs now ValueError | low | tests |
| CORE-18 | VI point forecast exact variational mean | VI point forecasts change (noise removed); trace unchanged | low | tests/specs |
| CORE-19 | MAP/MAPX AR(1) residual-persistence point correction | future MAP/MAPX point forecasts change proportionally to `rho**h * e_last`; horizon=0 and non-MAP unchanged | low | tests/specs |
| CORE-20 | attenuated AR(1) decay over bounded 3-step horizon | future MAP/MAPX point forecasts change according to `rho**(h+1) * e_last` for `h<=3` (no `rho` gate); horizon=0/non-MAP unchanged | low | tests/specs |
| UTIL-1 | metrics alignment/pooling | scores change/raise | medium | none |
| UTIL-2 | compare_models/WAIC | errors propagate/values change | low | CORE-11 |
| UTIL-3 | remove_random_gaps | gap patterns change | low | tests |
| UTIL-4 | get_group_definition | no dtype mutation/empty error | low | tests |
| UTIL-5 | predictive plot filters | edge plots now filter/raise | low | none |
| UTIL-6 | plot_prior_posterior validation | unknown dist now raises | low | old test |
| UTIL-7 | prior_sensitivity_analysis | args/error behavior | low | none |
| DATA-1 | synthetic generators | all synthetic values change | low | none |
| DATA-2 | Kaggle loaders | date bounds/empty/timestamps | medium | none |
| DATA-3 | stock dropped/collision | attrs/errors only | low | none |
| DATA-4 | generic_cache | cache errors/future filtering | medium | none |
| DATA-5 | opsd standalone | import fixed/provenance hash | high if old next_loop absent | none |
| DATA-6 | Melbourne transforms/start | transformed cache values | low | none |
| DOC-1 | Fourier sign | docs only | none | none |
| DOC-2/3 | docs/notebook/extras | docs/tooling only | low | none |

## Suggested experiment protocol for A-items on the new dataset

For each candidate prior change (at minimum A1, A4, A6, A7, A9, A10, CORE-6/7/8):

1. Fit the same frozen grid/config/seed with old branch and new branch; record
   code diff hash, data SHA-256, environment fingerprint, and `fit_info`.
2. Compare MAP objective/status/parameters, posterior predictive checks,
   LOO/WAIC (when NUTS/VI), and held-out relative MAE vs persistence per
   target×origin.
3. Check convergence gates (`rhat <= 1.01`, ESS >= 400, BFMI > 0.3, zero
   divergences, no max-tree-depth hits) for any MCMC variant.
4. Prefer old behaviour unless new shows clear improvement or fixes a
   documented contract violation; record the decision in this ledger.
