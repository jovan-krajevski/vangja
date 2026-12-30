# Vangja and Dataset Testing Guide

This document explains the Vangja package and everything needed to test it on a time-series dataset. It is written for both human readers and language-model readers. Code identifiers, file names, and exact class names appear in backticks because those are the literal names used by the software; all explanations around them are in plain English.

The analysis in this guide is read-only and describes the `vangja `repository. The second document in this directory explains a proposed dataset loop that will help run experiments on various datasets.

---

## 1. Plain-language glossary

- **Time series:** a sequence of observations ordered by a date or timestamp. In Vangja the date column is named `ds` and the value column is named `y`.
- **Series or group:** one distinct time series, identified by a value in the `series` column. When a model contains several series, Vangja assigns each series a group number and records the mapping between group numbers and series names in `groups_`.
- **Long context series:** a long, related time series used to learn a seasonal shape, prior, or other information before fitting a short target series. The context series must stop strictly before the forecast origin.
- **Short target series:** the series being forecast. The end of its training window is the cutoff immediately before the forecast origin.
- **Origin:** the first date at which a forecast is made. Rows on or after the origin are future evaluation rows and must never be used to fit the model or compute training-window scaling.
- **Horizon:** the number of future dates forecast from the origin. A longer horizon may contain fewer observed dates than calendar dates if the series has gaps or trades only on business days.
- **Component:** one building block in a Vangja model, for example a flat trend, a linear trend, a Fourier seasonal component, or a constant multiplier.
- **Additive composition:** writing `left + right`, which produces the sum of the two components.
- **Raw product composition:** writing `left * right`, which produces the direct product of the two components. This operator creates a zero-product saddle and a scale/sign symmetry when both factors are free; section 5 explains the consequences.
- **Centered product composition:** writing `left ** right`, which Vangja defines as `left * (1 + right)`. This is the Prophet-style multiplicative-seasonality form. It is not ordinary exponentiation.
- **Pooling:** how parameters are shared across groups. Complete pooling uses one shared parameter for every group. Individual pooling gives each group an independent parameter. Partial pooling uses a shared parameter plus a group-level deviation whose scale is controlled by a shrinkage setting.
- **Shrinkage strength:** a number controlling how tightly group-level deviations in partial pooling are pulled toward the shared parameter. Larger values produce smaller deviation scales and stronger pooling toward the shared value.
- **Prior:** the probability distribution assigned to parameters before seeing the target observations.
- **Likelihood:** the probability of the observed target values given the model parameters.
- **Posterior:** the probability distribution of the parameters after combining the prior with the likelihood and observed data.
- **Transfer learning:** here, using the posterior of a long context model to construct informative priors for a short target model. Vangja supports two methods: `prior_from_idata`, which builds a multivariate normal prior from the context posterior draws, and `parametric`, which builds independent normal or Laplace priors from posterior moments.
- **Hierarchical co-learning:** including the long context series as an additional group in the second-stage likelihood together with the target groups, so shared partial-pooling parameters are informed by both the context and the targets.
- **Maximum a posteriori estimate:** the single parameter vector that maximizes the posterior density. In Vangja this is a point estimate, not a posterior distribution. The code method name is `mapx` or `map`.
- **No-U-Turn Sampler:** a Markov chain Monte Carlo algorithm for drawing samples from the posterior. The code method name is `nuts`; the package supports the `nutpie`, `numpyro`, and `pymc` backends. The `blackjax` backend is not supported in this checkout.
- **Markov chain Monte Carlo:** a family of sampling methods that draw correlated samples from a posterior distribution.
- **Automatic differentiation variational inference:** a faster approximate inference method. Mean-field variational inference produces a diagonal approximate posterior and therefore must not be used to claim that posterior correlations were preserved.
- **Effective sample size:** an estimate of how many independent samples a correlated posterior sample is worth.
- **R-hat:** a convergence diagnostic comparing between-chain and within-chain variability. Values close to 1 indicate better mixing.
- **Bayesian fraction of missing information:** an energy-based diagnostic for Hamiltonian Monte Carlo transitions.
- **Scaling:** converting the raw target values and dates into the numerical range used by the model. Vangja supports `maxabs` and `minmax` value scaling, and `complete` or `individual` scaling across groups.
- **Target transform:** an optional data transformation applied before fitting and inverted before reporting forecasts. The loop needs to support at least `none` and `log1p`; the Vangja package itself works on the transformed values supplied to it.
- **Forecast origin cutoff:** the last date allowed in any fit or scaling calculation, always one calendar step before the origin (`origin - 1 day` for daily data).

---

## 2. Repository map for Vangja and its supporting material

The relevant repository paths are:

- `src/vangja/time_series.py` — the `TimeSeriesModel` base class, the composition classes, fitting through PyMC and `pymc_extras`, scaling and un-scaling, prediction, uncertainty forecasting, posterior transfer helpers, and convergence diagnostics.
- `src/vangja/components/` — the model components:
  - `flat_trend.py` — `FlatTrend`
  - `linear_trend.py` — `LinearTrend`
  - `fourier_seasonality.py` — `FourierSeasonality`
  - `uniform_constant.py` — `UniformConstant`
  - `normal_constant.py` — `NormalConstant`
  - `beta_constant.py` — `BetaConstant`
- `src/vangja/types.py` — type aliases used by the package, including `PoolType`, `Scaler`, `ScaleMode`, `Method`, `NutsSampler`, `TuneMethod`, and optimization method names.
- `src/vangja/utils.py` — group-definition and utility helpers used by components.
- `src/vangja/datasets/` — dataset loaders and synthetic generators:
  - `loaders.py` — air passengers, Peyton Manning, Citi Bike sales, New York temperature, stock data, Kaggle temperature, and smart-home readings.
  - `stocks.py` — S&P 500 constituent reconstruction and cached market-data helpers.
  - `opsd_load.py` — Open Power System Data country electricity-load adapter.
  - `synthetic.py` — generated multi-store and hierarchical-product datasets.
  - `generic_cache.py` — shared cache loading for the tabular benchmark datasets.
  - `melbourne_pedestrian.py`, `epa_ozone.py`, `eurostat_mortality.py`, `monash_solar.py`, `buildingsbench.py`, `bike_share.py`, `camels_streamflow.py` — thin dataset wrappers around the generic cache.
- `tests/` — the package test suite.
- `fixed_case_studies/`, `paper/`, `paper_build/` — legacy study material, manuscript sources, and generated-paper infrastructure. `paper/` is treated as local-only in the repository and is not part of the Python package.
- `Vangja-project/` — a read-only audit archive; it must not be modified.

---

## 3. Environment and basic commands

The repository uses `uv` with the lockfile `uv.lock` as the authoritative dependency definition. The normal setup command is:

```bash
uv sync --extra test --extra datasets --extra reproducibility
```

The package has deliberately pinned dependencies, including:

- `pymc[nutpie]~=6.4`
- `pytensor~=3.3.8`
- `numpy>=2.0,<2.6`
- `numba>=0.68`
- `jax>=0.5`

Do not relax these pins without checking PyTensor's Numba dispatch behavior and the device benchmark. The normal test invocation is:

```bash
uv run pytest
```

A narrow test can be run by naming a test file:

```bash
uv run pytest tests/test_components.py -q
```

For local runs, set `TMPDIR=/home/USER/tmp/vangja-run-tmp` (USER is different on different machines) if following the repository's local disk conventions. Do not write large scratch data into a small `/tmp` filesystem.

The default maximum-a-posteriori backend is the JAX numerical library on the central processing unit. The code sets `JAX_PLATFORMS` to `cpu` by default for maximum-a-posteriori fits unless the caller has already set it. A graphics-processing-unit extra is opt-in and is not required for ordinary tests.

The package version can be queried inside Python:

```python
import vangja
print(vangja.__version__ if hasattr(vangja, "__version__") else "see package metadata")
```

Package versions and inference method details are also recorded in `model.fit_info` after a fit.

---

## 4. Input data, scaling, and transforms

### 4.1 Required DataFrame format

Every fit method expects a pandas `DataFrame` with:

- `ds`: the date or timestamp column; it is converted with `pandas.to_datetime`.
- `y`: the numeric value column; it is converted to floating point.
- `series`: an optional string column identifying each time series. If absent, Vangja creates a single series named `"series"`.

Rows with missing values are dropped by `_process_data` before fitting. The data are sorted by `ds` inside the model processing step. For multi-series data, the dates of the different series do not need to be identical, but all rows are placed on a single normalized time scale whose bounds are the minimum and maximum dates in the supplied DataFrame unless `t_scale_params` is provided.

### 4.2 Date and time scaling

Vangja normalizes time to a `t` column:

```text
t = (ds - ds_min) / (ds_max - ds_min)
```

The scaling dates are stored in `t_scale_params` as `ds_min` and `ds_max`. For a target model fitted from a context model, pass `t_scale_params=context_model.t_scale_params`. This makes the target and context use the same temporal origin and length, which is essential for transfer learning and for correct extrapolation.

Component formulas use the normalized `t` from the preprocessed data. For example, the linear trend is written as a linear function of `t`, not as a function of raw calendar days. A Fourier component computes its period from raw `ds` dates in days, independently of `t`.

### 4.3 Value scaling

The `fit` method accepts:

- `scaler="maxabs"` (the default in the package programming interface) or `scaler="minmax"`.
- `scale_mode="complete"` (the default in the direct package programming interface) or `scale_mode="individual"`.

The formulas are:

- For `maxabs`: `y_scaled = y / max(abs(y))` over the relevant fitting rows; the stored `y_min` is `0`.
- For `minmax`: `y_scaled = (y - y_min) / (y_max - y_min)`, where `y_min` and `y_max` are the minimum and maximum over the relevant rows.
- With `scale_mode="complete"`, one pair of value-scaling parameters is shared by all groups.
- With `scale_mode="individual"`, each group gets its own scaling pair stored under its group number in `y_scale_params`.

`maxabs` preserves the physical zero point for nonnegative variables such as electricity load, counts, deaths, or concentration, and preserves the sign and zero-degree reference for temperatures. `minmax` shifts the minimum to zero and removes that physical reference. Scaling is always computed from the fitting rows supplied to the method; no future values enter the scaler.

The loop's adapters usually combine target values and context values in the same second-stage model with `scale_mode="individual"` so that each series is normalized independently while sharing the same time scale.

### 4.4 Target transforms outside the package

The loop needs to provide `target_transform.py` with `none` and `log1p` transforms. Its functions are:

- `transform_target_series(values, name)` and `inverse_target_series(values, name)`.
- `transform_target_frame(frame, name)`.
- `inverse_fit_frame(frame, name)`.
- `inverse_forecast_frame(frame, name)`.

`log1p` applies `log(1 + max(y, 0))` to the target before fitting. Forecasts and fitted values are inverted with `max(expm1(value), 0)`. Metrics and plots are reported in original units after inversion. Context data are not transformed by `target_transform`; they remain in their natural units and are scaled by the model. If a dataset requires a context transform, the generic adapter supports a `context_transform` metadata entry, including an optional Gaussian comfort transform, but that must be specified in the dataset's design and cache metadata.

### 4.5 Including the long context series in the second-stage likelihood

`fit` accepts two additional arguments:

- `include_source_in_target=True`
- `source_data=context_dataframe`

When enabled, Vangja appends `source_data[["ds", "y"]]` to the target DataFrame as an extra group named `"source"` before scaling and model construction. The source series then participates in the same model definitions and partial-pooling parameters as the target series. This is the mechanism used by the loop for the hierarchical co-learning comparators.

Important consequences:

- The source group's values are scaled with the target model's scaling configuration. With `scale_mode="individual"` the source group has its own value scaler; with `scale_mode="complete"` all groups share one scaler.
- `include_source_in_target=True` has no shared-parameter effect for a component whose pooling mode is `individual`; the source group then has its own parameters.
- When the target template contains `LinearTrend`, the appended source group also receives a `LinearTrend`; the target template's trend parameterization therefore applies to the temperature or peer series too.
- When the target template contains `FourierSeasonality`, the appended source group participates in shared or partially pooled Fourier coefficients.
- The source series must end at or before the origin cutoff. The loop adapters enforce this for training-only methods and for target fits.

---

## 5. Model composition and the three operators

### 5.1 `TimeSeriesModel` and the component tree

Every Vangja model is a tree of `TimeSeriesModel` objects. Leaf components implement parameter definitions and predictions. Combined models implement the same methods by forwarding to their left and right children. The main classes are:

- `AdditiveTimeSeries` — `left + right`
- `SimpleMultiplicativeTimeSeries` — `left * right`
- `MultiplicativeTimeSeries` — `left * (1 + right)`
- `CombinedTimeSeries` — shared base class for the three combined forms.

A combined model forwards `_get_initval`, `definition`, `_predict`, `_get_leaf_components`, and plot methods to its children. Component indices are assigned separately for each component type (`ft` for FlatTrend, `lt` for LinearTrend, `fs` for FourierSeasonality, `uc` for UniformConstant, `nc` for NormalConstant, `bc` for BetaConstant).

### 5.2 Addition: `+`

```python
model = LinearTrend() + FourierSeasonality(period=365.25, series_order=10)
```

The prediction is the sum of the left and right component predictions. Addition is the correct default for a model whose trend and seasonal components are additive in the target's physical units.

### 5.3 Raw product: `*`

```python
model = UniformConstant(lower=-1, upper=1) * FourierSeasonality(period=365.25, series_order=3)
```

`a * b` evaluates as `left * right` exactly.

For example, with an additive flat trend, a raw-product annual component produces:

```text
prediction(t) = flat_intercept + multiplier * fourier_curve(t) + weekly_curve(t)
```

The raw product is the intended operator when a scalar multiplier should scale a seasonal shape around zero, such as a signed seasonal amplitude multiplier. It has serious pitfalls when both factors are free and initialized near zero:

1. **Zero-gradient saddle.** If the multiplier and the Fourier coefficients both start at zero, the product is zero and the gradient with respect to each factor is zero when the other factor is zero. A gradient-based maximum-a-posteriori optimizer cannot leave that point.
2. **Scale symmetry.** Multiplying the multiplier by a nonzero scalar `scale_factor` and dividing every Fourier coefficient by `scale_factor` gives the same product and therefore the same likelihood. Only priors, bounds, or an anchor can choose a point on this ridge.
3. **Sign symmetry.** Negating the multiplier and negating every Fourier coefficient also leaves the product unchanged.
4. **Sample-window mean interaction.** On a short window that does not cover a full period, a Fourier curve can have a nonzero sample mean. Multiplying it by a free scalar can then trade off against an additive intercept even though no explicit constant is added.

The package provides `UniformConstant(..., shared_anchor=...)` as an opt-in anchoring mechanism for partial pooling. It fixes the shared multiplier as a deterministic reference, centers signed group deviations around that reference, clips the resulting group multipliers to the declared bounds, and supplies deterministic nonzero interior starts for free Uniform parameters. This removes the zero-gradient saddle and breaks the global scale/sign symmetry, but it does not make an unidentifiable single-series product fully identifiable; see the `UniformConstant` section below for the exact behavior and the two-group mean constraint.

### 5.4 Centered product: `**`

```python
model = LinearTrend() ** FourierSeasonality(period=365.25, series_order=10)
```

`a ** b` is defined by `MultiplicativeTimeSeries` as:

```text
prediction(t) = left(t) * (1 + right(t))
```

This is the Prophet-style multiplicative-seasonality form. With a linear trend as the left operand and seasonality as the right operand, the seasonality modulates the trend around a multiplicative factor of one. It is useful when the amplitude of the seasonal cycle should scale with the level of the series and the left operand supplies the baseline level.

The \*_ operator is repurposed in Vangja and does not perform ordinary exponentiation. It is also not equivalent to `UniformConstant _ FourierSeasonality`:

- `trend ** seasonality` evaluates as `trend * (1 + seasonality)`, which has `trend` as the baseline at zero seasonality.
- `UniformConstant ** seasonality` evaluates as `uniform_constant * (1 + seasonality)`. If this is added to a separate `FlatTrend`, the total becomes:

```text
flat_intercept + uniform_constant + uniform_constant * seasonality
```

The extra `uniform_constant` term is an additive level contribution. It competes with the flat trend intercept and restores an exact scale/sign transformation involving the multiplier, Fourier coefficients, and intercept. For a model that wants a signed seasonal multiplier added to a separate intercept, raw `*` is the intended operator; centered `**` is appropriate when the multiplier is the base level itself, such as `LinearTrend ** FourierSeasonality`, not when it is an additive scaling term next to a separate intercept.

### 5.5 Component ordering, string representation, and parsing

`str(model)` shows the expression tree. For example, `TimeSeriesModel` renders `LinearTrend` and `FourierSeasonality` components with their constructor arguments, and the loop's `next_loop/model_spec.py` parses fenced Python blocks from design documents using a restricted abstract-syntax tree. The parser allows only:

- model component constructors from the allow-list;
- additive `+`;
- raw multiplicative `*`;
- centered multiplicative `**`;
- unary plus and minus;
- numeric, string, list, and tuple literals.

Design files therefore must use simple component expressions and cannot contain arbitrary Python statements inside the fenced model blocks.

---

## 6. Component reference

This section explains each component's mathematical definition, constructor arguments, pooling behavior, transfer behavior, initial values, and pitfalls. The formulas use descriptive names for clarity; the code uses normalized `t` for trend components and raw calendar dates for Fourier bases.

### 6.1 `FlatTrend`

Purpose: a constant-level trend with one intercept parameter and no slope.

Constructor:

```python
FlatTrend(
    intercept_mean=0,
    intercept_sd=5,
    pool_type="complete",
    tune_method=None,
    shrinkage_strength=100,
)
```

Definition:

- Complete pooling: one `Normal(intercept_mean, intercept_sd)` intercept shared by all groups.
- Partial pooling: a shared intercept and group deviations implemented as a hierarchical normal structure using `shrinkage_strength`; the shared level is represented through shared and offset parameters.
- Individual pooling: one independent `Normal(intercept_mean, intercept_sd)` per group.
- Transfer: with `tune_method="parametric"` and data in `idata`, the intercept prior becomes a normal distribution centered on the posterior intercept mean with posterior standard deviation. With `tune_method="prior_from_idata"`, a deterministic prior variable from the joint prior mapping is used.
- `_get_initval` currently returns intercept starts keyed by unfrozen PyMC variable objects from `initvals`. For single-start `find_MAP` with the frozen model clone, such variable-object keys can be dropped by the freeze; this is a known current initialization behavior to check when debugging a collapsed fit. (The newer `UniformConstant` initializer returns string-keyed names and does reach the optimizer.)

Prediction: returns the intercept for every time point, broadcast according to the group index.

Common pitfalls:

- A `FlatTrend` in the target template also applies to an appended source context group. With partial pooling, the context level and target level are shared or pulled together; with individual pooling they are separate.
- A flat trend cannot transfer a slope because it has no slope parameter.

### 6.2 `LinearTrend`

Purpose: a piecewise-linear trend with optional changepoints.

Constructor:

```python
LinearTrend(
    n_changepoints=25,
    changepoint_range=0.8,
    slope_mean=0,
    slope_sd=5,
    intercept_mean=0,
    intercept_sd=5,
    delta_mean=0,
    delta_sd=0.05,
    delta_side="left",
    pool_type="complete",
    delta_pool_type="complete",
    tune_method=None,
    delta_tune_method=None,
    override_slope_mean_for_tune=None,
    override_slope_sd_for_tune=None,
    override_delta_loc_for_tune=None,
    override_delta_scale_for_tune=None,
    shrinkage_strength=100,
    loss_factor_for_tune=0,
)
```

There are two variants of the trend definition:

- `delta_side="left"` (the default): the base slope parameter is the slope at the earliest time point. A changepoint at normalized time `s` activates for observations after `s` (`t > s`).
- `delta_side="right"`: the base slope parameter is the slope at the latest time point. A changepoint at `s` activates for observations before or at `s` (`t <= s`). This is the preferred orientation for hierarchical models in which short target series lie near the end of a longer context series, because the base slope is informed by the end-of-history observations.

For a changepoint vector `delta` and an indicator matrix `A` that activates each changepoint for the relevant time points, the trend is:

```text
slope_effective = base_slope + sum(A * delta)
intercept_effective = base_intercept + sum(A * (-changepoint_location * delta))
trend = slope_effective * normalized_time + intercept_effective
```

The subtraction of `changepoint_location * delta` makes the trend continuous at each changepoint. The matrix `A` has shape observations by changepoints. Changepoint locations are placed uniformly in the first `changepoint_range` fraction of the time index of the first time series used to construct the component definition.

Changepoint grid behavior:

- `n_changepoints=0` removes all changepoint, delta, and tau variables entirely; the trend reduces to a plain line.
- For partial or individual pooling with changepoints, the grid is computed from the first series in the data (`data[data["series"] == data["series"].iloc[0]]`). When a long source group and short target groups are stacked, sorting by date usually places the long source first; verify this explicitly when testing a new dataset. If the short series comes first, the grid is placed inside the short window instead of the long history.
- `changepoint_range=0.8` means the grid stops at 80% of the series length, which leaves room for extrapolation beyond the last changepoint.

Priors and pooling:

- The slope prior is normal with `slope_mean` and `slope_sd` in complete pooling. Partial pooling uses a shared normal plus group deviations with `shrinkage_strength`; individual pooling uses independent normal slopes per group.
- The intercept is always normal with `intercept_mean` and `intercept_sd`, with the same pooling mode applied by the trend component.
- Changepoint delta parameters use a Laplace prior with location `delta_mean` and scale `delta_sd`. If `delta_sd=None`, a shared exponential hyperprior `tau` is created instead.
- For partial pooling, `delta_pool_type` controls whether changepoint deltas are complete, partial, or individual across groups.
- `delta_mean`, `delta_sd`, `delta_side`, and the delta pooling type should be set deliberately in a design document.

End-of-history slope transfer:

- The quantity transferred from the context model is the **end-of-history slope**, not always the raw base slope.
- With `delta_side="right"`, the raw `slope` parameter already equals the end-of-history slope; `_get_slope_params_from_idata` uses the raw posterior `slope` draws.
- With `delta_side="left"`, the end-of-history slope is `slope + sum(delta)` because every changepoint precedes the end of history; the helper adds the sum of delta draws to each slope draw.
- The `tune_method="parametric"` path constructs a normal prior from the mean and standard deviation of those end-of-history slope draws.
- The `tune_method="prior_from_idata"` path uses a source-override hook so that the joint multivariate normal prior receives the transformed end-of-history slope variable for a left-side source; the right-side path keeps the raw slope variable. The `transfer_prior` summary is derived from the same transformed source block.
- `delta_tune_method` independently controls whether the changepoint delta vector is transferred. It does not inherit from `tune_method`; if it is `None`, delta parameters are fitted locally from their prior.
- The override arguments `override_slope_mean_for_tune`, `override_slope_sd_for_tune`, `override_delta_loc_for_tune`, and `override_delta_scale_for_tune` replace the corresponding posterior-moment statistics when supplied.
- The trend regularization potential adds `-loss_factor_for_tune * sum((end_of_history_group_slope - transferred_slope_mean)^2)` over groups when `idata` is supplied and `tune_method` is not `None`. With a right-side model, the end-of-history slope is the group slope; with a left-side model it is the group slope plus the sum of its group delta vector. A loss factor of zero disables the penalty. Do not confuse this penalty with a prior; it is a negative quadratic potential added to the log-posterior.

Prediction:

- `_predict_map` and `_predict_mcmc` evaluate the same piecewise formula on future `t` values, selecting either the raw slope or a prior slope when the fitted model stores a prior determinstic, and selecting delta vectors according to `delta_pool_type`.
- `Map` results from PyMC can squeeze singleton dimensions; the component includes helpers to recover the correct scalar or vector for single-group and multi-group fits.
- The component's `_get_initval` builds data-derived slope and intercept initial values keyed by unfrozen PyMC variable objects. As with `FlatTrend`, check whether the frozen single-start optimizer actually receives these values when diagnosing a suspicious fit; multi-start paths use a name-keyed copy.

Common pitfalls:

- If the context template uses `FlatTrend` and the target template uses `LinearTrend`, there is no context slope parameter to transfer. A target `LinearTrend` with `tune_method=None` only has a local slope prior; if the context series is appended to the target likelihood, that target trend class also gives the context group a slope parameter.
- If the source and target use opposite `delta_side` conventions, the slope transfer meaning changes because the raw slope parameter means the earliest slope on one side and the latest slope on the other. Keep the convention explicit and consistent.
- With a right-side model, future dates after every changepoint use only the base slope and intercept; this is the desired end-of-history extrapolation when changepoints are placed before the future window.

### 6.3 `FourierSeasonality`

Purpose: a seasonal component represented by sums of sine and cosine harmonics at a fixed period.

Constructor:

```python
FourierSeasonality(
    period,
    series_order,
    beta_mean=0,
    beta_sd=10,
    pool_type="complete",
    tune_method=None,
    override_beta_mean_for_tune=None,
    override_beta_sd_for_tune=None,
    shrinkage_strength=1,
    shift_for_tune=False,
    loss_factor_for_tune=0,
)
```

`period` is measured in calendar days for the Fourier basis. `series_order` must be an integer; integral floating-point values are coerced to integers and fractional values raise a `ValueError`. The number of Fourier coefficients is `2 * series_order`: alternating sine and cosine coefficients for harmonics one through the requested order.

Definition for one group:

```text
seasonal_value(t) = sum over harmonics of (basis_matrix(t) * coefficients_vector)
```

For order `k`, the basis evaluates sine and cosine terms at angular frequency `2 * pi * harmonic / period` using the raw date difference in days from 1970-01-01.

Pooling and priors:

- Complete pooling: one coefficient vector of length `2 * series_order`, normal prior `beta_mean` and `beta_sd`.
- Partial pooling: a shared coefficient vector `beta_shared` with normal prior around `beta_mean` and `beta_sd`, plus a group deviation `beta_sigma` with a HalfNormal scale `beta_sd / shrinkage_strength`, plus a standard-normal group offset `beta_z_offset` multiplied by the group deviation scale. The group coefficient is `beta_shared + offset * beta_sigma`.
- Individual pooling: one coefficient vector per group with normal prior `beta_mean` and `beta_sd`.
- With `shift_for_tune=True` and transfer, an extra learned shift parameter is introduced so the seasonal curve can be phase-shifted before multiplying by coefficients.

Transfer behavior:

- `_get_prior_var_names` returns `fs_{model_index} - beta` for `tune_method="prior_from_idata"`; the joint prior variable is `prior_fs_{model_index} - beta`.
- Complete pooling with `tune_method="prior_from_idata"` uses a deterministic prior variable from the joint multivariate prior mapping.
- Partial pooling with `tune_method="prior_from_idata"` uses a deterministic shared prior variable from the joint mapping, plus a group scale with the source posterior scale divided by shrinkage strength.
- Individual pooling with `tune_method="prior_from_idata"` draws independent normal group coefficients from the source marginal mean and standard deviation, rather than using the shared joint draw plus extra noise.
- `tune_method="parametric"` uses the source posterior coefficient mean and standard deviation as normal prior parameters, optionally overridden by `override_beta_mean_for_tune` and `override_beta_sd_for_tune`.
- If the requested source variable is absent from the source posterior, the definition falls back safely rather than creating a missing-variable error; the transfer report records declared and dropped variable names.

Seasonal regularization potential:

- The one-sided seasonal cap is active when `loss_factor_for_tune > 0` and the component has a transferred coefficient mean.
- On a regular grid of `n_t` points covering one full period, the code computes the old seasonal curve from the transferred coefficient mean and the new seasonal curve from the current coefficients.
- The penalty is:

```text
loss_factor * lambda * sum(min(0, ||old||^2 - ||new_group||^2))
```

where the grid weight `lambda` is `1 / n_t` if the component period is greater than twice the number of observations for that group (or the minimum group observation count in complete pooling), and zero otherwise. The `min(0, ...)` makes the penalty one-sided: shrinking below the transferred amplitude is unpenalized; inflating above it is penalized.

- In partial and individual pooling the penalty is summed over groups with each group's `lambda`; in complete pooling it is a single sum.
- The gate is based on the number of observations in the data actually supplied to that component definition, not on a separate calendar horizon. If the data window is longer than half a period, the cap is inactive even if the period is annual.
- `shift_for_tune=True` changes the basis when evaluating `old` and `new`; the transfer summary records the shift parameter if applicable.

Prediction:

- `_predict_map` uses the stored `fs_{index} - beta` vector or the prior-prefixed vector when a transfer prior is deterministic, reshaping/selecting the correct group row for partial or individual pooling.
- `_predict_mcmc` averages coefficients across chains and draws and evaluates the same basis; if a shift was learned, it uses the shifted basis.

Initialization:

- `_get_initval` currently returns an empty dictionary, so PyMC's default start is used for Fourier parameters. This interacts with raw product compositions: if the other factor also starts at zero, the product has a zero-gradient saddle. Use nonzero initialization on the other factor or avoid raw products without an anchor.

Common pitfalls:

- Annual and weekly components must use distinct periods and be composed carefully; the transfer prior dimension is tied to the source model's series order and component index.
- In partial pooling, high shrinkage makes group deviations very small; if groups genuinely have opposite seasonal signs, a shared multiplier or other explicit sign/amplitude mechanism may be needed because the shared Fourier coefficients can be pulled toward zero.
- The seasonal cap is not a general amplitude penalty when the training window is longer than half a period; the gate is deliberate and must be checked when designing the dataset.

### 6.4 `UniformConstant`

Purpose: a bounded constant component, commonly used as a multiplicative sign and scale factor for seasonal terms.

Constructor:

```python
UniformConstant(
    lower,
    upper,
    pool_type="complete",
    tune_method=None,
    shrinkage_strength=1,
    shared_anchor=None,
    initial_value=None,
)
```

The constructor validates:

- `lower` and `upper` are finite and `lower < upper`;
- `shared_anchor`, when provided, requires `pool_type="partial"`, must be finite, nonzero, and inside `[lower, upper]`, and cannot be combined with `tune_method`;
- `initial_value`, when provided, must be finite and inside `[lower, upper]`.

Pooling definitions:

- Complete pooling: a single `Uniform(lower, upper)` parameter named `uc_{index} - c`, unless transfer replaces it with a truncated normal or deterministic prior.
- Individual pooling: an independent bounded parameter per group, with shape equal to the number of groups.
- Partial pooling without an anchor: a shared parameter `c_shared` drawn from a Uniform prior over the bounds, a scale `c_sigma` drawn from a HalfNormal with scale `(upper - lower) / 4 / shrinkage_strength`, a group offset drawn from a standard normal with shape equal to the number of groups, and a deterministic group value `clip(c_shared + c_offset * c_sigma, lower, upper)` selected by each observation's group.
- Partial pooling with `shared_anchor`: the shared value `c_shared` is a deterministic constant equal to `shared_anchor`; the group offsets are recentered by subtracting their mean before scaling by `c_sigma`, so the pre-clipping group mean equals the anchor; group values are then clipped to the bounds. Individual groups can cross zero and take the opposite sign, while the shared reference scale and orientation are fixed. The deterministic shared anchor removes the scale/sign gauge with a free Fourier shape and avoids the zero product saddle when the target model is composed with raw multiplication.
- Transfer branches: `tune_method="parametric"` uses a truncated normal built from source posterior moments; `tune_method="prior_from_idata"` uses a deterministic prior variable in complete or partial pooling, while individual pooling uses independent truncated-normal group parameters from source moments. In partial pooling with `prior_from_idata`, the source shared value is used in the deterministic shared variable and group scale comes from source moments divided by shrinkage; no anchor is allowed simultaneously with transfer.

Initialization:

- `_get_initval` returns name-keyed starts for free `pm.Uniform` variables of this component. It skips deterministic, truncated-normal, or otherwise non-Uniform branches. For a free Uniform parameter, the default start is a deterministic nonzero interior value:
  - if `initial_value` is provided, use it;
  - if `lower == upper`, use `lower`;
  - if the interval contains zero, use half of the boundary farther from zero, breaking ties toward the positive side: `[-1, 1]` starts at `0.5`, `[-2, 1]` starts at `-1.0`, `[0, 1]` starts at `0.5`, and `[-1, 0]` starts at `-0.5`;
  - if the interval does not contain zero, use the midpoint.
- Name-keyed initialization is important because `pymc_extras.find_MAP` freezes the model before optimization; unfrozen variable-object keys can be dropped by that freeze. The UniformConstant initializer was updated to use string names for this reason.
- In anchored partial pooling, `c_shared` is deterministic and the group offsets start at zero, so every group multiplier starts at the nonzero anchor. This avoids a zero start without needing a separate free shared start.

Prediction:

- `_predict_map` and `_predict_mcmc` return a constant array for each group, selecting the scalar or group entry from the stored constant vector. For partial or individual fits, PyMC's squeezed singleton shapes are handled explicitly.
- With a raw product, the component's contribution is multiplied into the other component's prediction; with `**`, the component is used as the base factor in `left * (1 + right)`.

Important limitations and interpretation:

- Bounds are enforced by clipping in partial pooling after adding the deviation; clipping can break the exact pre-clipping mean-equals-anchor identity and should be diagnosed with the fitted parameter values. Choose bounds that contain the anchor and the expected signed amplitude range.
- In a two-group local pair containing a long source group and one target group, centered partial-pooling offsets imply that the average of the two group multipliers equals the anchor. If the long source series pins its multiplier near one, the target multiplier is approximately `2 * anchor - 1`, nearly the same across different targets unless a group-specific or source-anchored parameterization is used. This is a structural property, not a numerical error.
- A raw product `UniformConstant * FourierSeasonality` with a free Fourier component still has only weak identification between the multiplier and the Fourier scale within a single group; the anchor fixes the shared scale and sign, but the product `group_multiplier * group_fourier` is still the quantity the likelihood sees. Use the anchor, nonzero initialization, and adequate bounds together; inspect fitted multipliers, seasonal amplitudes, clipping, and multistart behavior.
- Never replace raw `*` with `**` in an expression like `FlatTrend + UniformConstant ** FourierSeasonality` without checking the extra `+uniform_constant` level term and the resulting intercept/scale gauge.

### 6.5 `NormalConstant`

Purpose: a normal-distributed scalar constant component; signature includes `mu` and `sd`, pooling, transfer method, shrinkage. Its pooling and transfer logic parallels `UniformConstant` but uses a normal distribution rather than uniform bounds. `_get_initval` returns an empty dictionary. It is useful for unbounded additive level components and is not a bounded sign/amplitude multiplier.

### 6.6 `BetaConstant`

Purpose: a Beta-distributed constant scaled to `[lower, upper]` with shape parameters `alpha` and `beta`. The scaled value is `beta_draw * (upper - lower) + lower`; default `alpha=0.5`, `beta=0.5` is a U-shaped prior, `alpha=beta=1` is uniform, and `alpha=beta=2` is bell-shaped. Constructor:

```python
BetaConstant(
    lower,
    upper,
    alpha=0.5,
    beta=0.5,
    pool_type="complete",
    tune_method=None,
    shrinkage_strength=1,
)
```

It supports the same complete, partial, and individual pooling modes and transfer branches as the other constants. It is not used in the current Open Power System Data, smart-home, or stocks headline models, but it is available for bounded positive scale factors when a Beta-shaped prior is preferred over a uniform prior.

### 6.7 Observation noise model

`fit` adds an observation noise parameter named `sigma` with a HalfNormal prior whose scale is `sigma_sd` (default `0.5`). The pooling behavior is controlled by `sigma_pool_type`:

- `"complete"`: one scalar `sigma`.
- `"individual"`: one `sigma` per group, shape equal to the number of groups.
- `"partial"`: a shared scale plus group deviations with `sigma_shrinkage_strength`.

The likelihood is a normal distribution with mean equal to the composed model prediction and standard deviation equal to the selected group's `sigma`. The target predictions are computed in scaled space and then inverse-scaled using the group's scaling parameters.

---

## 7. Pooling and hierarchy in complete detail

### 7.1 Group definitions

When `DataFrame` has a `series` column, Vangja creates groups keyed by sorted unique series names. The mapping is:

```python
model.groups_   # mapping from integer group code to series name
model.n_groups  # number of groups
```

If `include_source_in_target=True` and `source_data` is supplied, a group named `"source"` is appended to the target data. Its group code is assigned by the same sorted order as the target series names; do not hard-code that `"source"` is the last group. Use the helper in the loop (`_group_code_for_series`) or inspect `model.groups_` to recover a series's group code.

Even with one group, non-complete pooling definitions allocate a group dimension of length one because PyMC and component definitions distinguish scalar complete parameters from vector partial/individual parameters. Prediction and initialization helpers handle singleton squeezing.

### 7.2 Complete pooling

A parameter has one value shared by every group and every row:

```text
parameter for group = shared_parameter
```

Complete pooling is suitable for a single context series or for a model where the data really share one trend and one seasonal shape. When combined with `include_source_in_target`, complete-pooled components force the context group and target groups to share the parameter exactly.

### 7.3 Individual pooling

Each group has its own independent parameter drawn from the component's prior:

```text
parameter for group g ~ Prior(component parameters)
```

There is no shared hyperparameter borrowing across groups, so including the source group has no effect on the target group's individual-pooled parameters. `force_individual_pooling` in the loop sets both `pool_type` and `delta_pool_type` to `"individual"` on every leaf component. It does not remove components: a `UniformConstant` component still exists and still contributes its own bounded multiplier per group.

### 7.4 Partial pooling

Partial pooling creates a shared parameter and group-specific deviations. The exact parameterization differs by component:

- For intercept components and trends: a shared parameter plus group offsets scaled by a group standard deviation whose scale is `prior_scale / shrinkage_strength`.
- For Fourier coefficients: `beta_shared` normal around `beta_mean`; `beta_sigma` HalfNormal with scale `beta_sd / shrinkage_strength` for each coefficient; `beta_z_offset` standard normal with shape groups by coefficients; group beta is `beta_shared + beta_z_offset * beta_sigma`.
- For `UniformConstant` without anchor: `c_shared` uniform on `[lower, upper]`; `c_sigma` HalfNormal with scale `(upper - lower) / 4 / shrinkage_strength`; group offsets standard normal; group value is clipped `c_shared + c_offset * c_sigma`.
- For `UniformConstant` with `shared_anchor`: `c_shared` is deterministic at the anchor; raw group offsets are normalized to have mean zero before scaling; group values are clipped at the bounds.
- For `LinearTrend` changepoint deltas: partial or complete delta pooling is controlled by `delta_pool_type`; delta partial pooling has a shared delta vector, delta scale, and group delta offsets; complete delta pooling shares exactly one delta vector across groups.

A larger `shrinkage_strength` means a smaller group deviation scale and stronger attraction toward the shared parameter. A shrinkage strength of `1` lets group deviations be relatively large; `10`, `100`, or `1000` pull groups strongly toward the shared parameter. There is no universal best value. The desired amount of pooling depends on how similar the groups are and on the scale of the parameter.

### 7.5 Combining transfer with hierarchy

There are two distinct axes in Vangja:

1. **Context group in the target likelihood.** `include_source_in_target=True` adds the context series as another group alongside the target series.
2. **Posterior-to-prior transfer.** Passing `idata=context_model.trace` and setting a component's `tune_method` builds a prior for the target parameters from the context posterior.

The four combinations are:

- Transfer + hierarchy: context group included and `idata` supplied to target components with a tune method.
- Transfer only: no context group, `idata` supplied.
- Hierarchy without transfer: context group included, no `idata` or `tune_method=None`.
- Target only: no context group and no transfer.

The loop needs to name these comparators plainly. If a target template has no component with `tune_method` set, passing `idata` does not create any transfer because component definitions ignore `idata` unless their `tune_method` is set. `model_has_transfer_prior` and `model_uses_transfer` should check the component leaves.

---

## 8. Transfer learning and transfer regularization

### 8.1 How `prior_from_idata` works

1. Fit the context model and obtain a posterior trace accessible as `context_model.trace` (an ArviZ `InferenceData` object with a `posterior` group).
2. Build the target model from its template.
3. Call the target model's `fit` method with:
   - `idata=context_model.trace`;
   - `t_scale_params=context_model.t_scale_params`;
   - optionally `include_source_in_target=True` and `source_data=context_frame`.
4. Before building the PyMC model, `TimeSeriesModel.fit` calls `transfer_prior(idata)`.
5. The target model determines which source posterior variables its leaf components need by calling each leaf's `_get_prior_var_names()` after assigning model indices. For a Fourier component with `tune_method="prior_from_idata"`, that is `fs_{index} - beta`; for a LinearTrend with that tune method, it is `lt_{index} - slope`; if `delta_tune_method="prior_from_idata"`, it also includes `lt_{index} - delta`.
6. The selected posterior draws are flattened over chains and draws, concatenated in component-declaration order, and passed through `pymc_extras.prior.prior_from_idata` to create a joint multivariate normal prior named with the `prior_` prefix. The code stores a summary with moments, covariance, correlation, sample count, declared and dropped names, and a digest of the exact flattened draw block.
7. Component definitions then use the deterministic `prior_...` variables (or, for individual pooling, independent marginal draws as described below). The prior is therefore conditioned on the entire joint covariance of the selected source variables where the component uses the joint mapping.

For a LinearTrend with `delta_side="left"`, the transferred slope variable is transformed to `slope + sum(delta)` before the joint prior is built, because the end-of-history slope is the quantity that should initialize the target slope. With `delta_side="right"`, the raw slope is already the end-of-history slope and is used directly. The same end-of-history slope is used when computing the maximum or distributional checks in `_get_slope_params_from_idata`.

### 8.2 How `parametric` transfer works

With `tune_method="parametric"`, the target component does not build a joint multivariate normal prior. Instead, it constructs individual priors from source posterior moments:

- LinearTrend slope: normal with mean and standard deviation of the end-of-history slope draws (with optional overrides); truncation is not applied by the parametric slope branch.
- LinearTrend delta: Laplace with location equal to the mean delta draw and scale equal to the standard deviation divided by the square root of two (with optional overrides).
- Fourier coefficients: normal with source posterior coefficient means and standard deviations (with optional overrides).
- UniformConstant: truncated normal built from source posterior mean and standard deviation, bounded by the component's lower and upper limits.
- Other constants receive analogous moment-based priors.

Parametric transfer discards source posterior correlations between parameters. Do not describe it as preserving the joint covariance. `prior_from_idata` preserves a joint multivariate normal approximation only when the component uses the joint prior path; individual-pooling `prior_from_idata` components draw independent marginals from source moments, and mean-field variational inference source draws have diagonal covariance, so neither situation supports a claim of preserved posterior covariance.

### 8.3 Missing source variables and transfer reports

`_transfer_prior_vars` records:

- `declared`: source posterior variable names requested by the leaves;
- `dropped`: declared names that are absent from the supplied source posterior.

If all requested variables are absent, `transfer_prior` returns `None` and empty summary values rather than failing; if only some variables are absent, the remaining mappings are used. Components also guard definitions so a missing prior key or source posterior variable falls back safely instead of raising an unbound-variable error. `transfer_prior` / `marginal_transfer_prior` artifacts are the authoritative record of what was actually transferred; do not infer transfer solely from the presence of an `idata` argument.

### 8.4 Transfer regularization potentials

Vangja includes two optional penalty potentials applied during fitting:

1. **Trend slope penalty.** In `LinearTrend`, when `idata` is not `None` and `tune_method` is not `None`, the model adds:

```text
-loss_factor_for_tune * sum over groups of (end_of_history_slope[group] - transferred_slope_mean)^2
```

The transferred slope mean is the source posterior end-of-history slope mean. The potential is created in complete, partial, and individual pooling definitions. With `loss_factor_for_tune=0`, the penalty is zero. With a right-side model, the end-of-history slope is the base slope; with a left-side model, it is the base slope plus the sum of changepoint deltas.

2. **Seasonal amplitude cap.** In `FourierSeasonality`, when a transferred coefficient mean exists (from either `parametric` or `prior_from_idata` paths), the code adds:

```text
loss_factor_for_tune * grid_weight * sum_groups min(0, ||old_curve||^2 - ||new_curve_group||^2)
```

where the grid covers one full period and `grid_weight` is `1 / number_of_grid_points` if `period > 2 * number_of_observations_for_that_group`, otherwise zero. The old curve is evaluated from the transferred posterior mean coefficient vector; the new curve is evaluated from the current model coefficients. The penalty is one-sided: reducing the seasonal energy below the source curve is not penalized; increasing it beyond the source curve is penalized. In partial and individual pooling the energy difference is summed over groups with each group's gate. `shift_for_tune` changes the basis used for both curves.

These potentials are separate from pooling shrinkage. They are active only when the relevant tune method and source data/post-processing conditions hold, and they should be checked explicitly in a design rather than inferred from `loss_factor_for_tune` alone. For example, a Weekly Fourier component with `tune_method=None` has no transferred coefficient mean and therefore no seasonal cap even if `loss_factor_for_tune` is nonzero.

### 8.5 Common transfer pitfalls

- A context model and target model must have matching component types and indices for the requested source variable names. If the context model is `FlatTrend` and has no `lt_0 - slope`, requesting `LinearTrend(tune_method="prior_from_idata")` in the target finds no slope source variable and drops it in the transfer report.
- The first-stage context model's Fourier order must match the target Fourier order for the coefficient vector shape to be compatible. If the target order differs, the prior dimensions will not match; validate before fitting.
- The context trace must contain actual posterior draws. Maximum-a-posteriori fits produce `map_approx` and no `trace`; mean-field variational inference draws produce a diagonal approximate posterior. Do not use maximum-a-posteriori estimates or mean-field variational samples as if they were a full posterior covariance source.
- Passing `idata` without any component `tune_method` set does nothing. Check the component signatures and the transfer summary.
- If a context group is included with a target template containing `LinearTrend`, the context group receives the target's trend structure. If the context series is intended to have no time trend, either use `FlatTrend` in the target template or explicitly decide that the context group will be fitted with the target trend component and document it.
- If a target template uses `UniformConstant` with `shared_anchor`, the shared anchor must be inside the bounds and cannot be combined with a `UniformConstant` tune method. The source Fourier shape is still transferred independently; the anchor is not a transferred parameter.

---

## 9. Fitting, inference, diagnostics, and prediction

### 9.1 The `fit` call

Minimal signature:

```python
model.fit(
    data,
    scaler="maxabs",
    scale_mode="complete",
    t_scale_params=None,
    sigma_sd=0.5,
    sigma_pool_type="complete",
    sigma_shrinkage_strength=1,
    method="mapx",
    optimization_method="L-BFGS-B",
    maxiter=10000,
    map_starts=1,
    n=10000,
    samples=1000,
    tune=1000,
    chains=4,
    cores=4,
    nuts_sampler="pymc",
    progressbar=True,
    idata=None,
    random_seed=None,
    target_accept=None,
    include_source_in_target=False,
    source_data=None,
)
```

The default direct-package `method` is `"mapx"` (maximum a posteriori through `pymc_extras` with automatic-differentiation gradients computed by the JAX numerical library). The direct-package default `scale_mode` is `"complete"` and default `nuts_sampler` is `"pymc"`; the loop explicitly passes `scale_mode="individual"`, `method="mapx"`, `optimization_method="L-BFGS-B"`, `maxiter=10000`, `random_seed=42`, `sigma_sd=0.5`, `sigma_pool_type="individual"`, and `sigma_shrinkage_strength=1` for target fits, and uses `method="nuts"`, `nuts_sampler="nutpie"`, `samples=1000`, `tune=1000`, `chains=2`, `cores=1`, `target_accept=0.9`, `random_seed=42` for context fits with an optional doubled retry of 2000 samples and 2000 tuning steps when convergence gates fail.

Always pass a reproducible `random_seed`. For the No-U-Turn Sampler also pass `target_accept`. Never pass an explicit `step` argument together with `nuts_sampler`; use the `nuts={...}` dictionary when sampler-specific options are needed.

### 9.2 Inference methods and backends

The `method` argument supports:

- `"mapx"`: maximum a posteriori via `pymc_extras`, using the JAX automatic-differentiation backend and the L-BFGS-B optimiser. The JAX numerical-library cache is local to a process and is cleared by the loop after fits; `map_approx` stores the point estimate.
- `"map"`: PyMC maximum a posteriori point estimate.
- `"nuts"`: No-U-Turn Sampler. Supported sampler names are `"pymc"`, `"nutpie"`, and `"numpyro"`. The `"blackjax"` name raises a clear error because the installed PyMC and BlackJAX versions are incompatible. The loop uses `nutpie` on the central processing unit.
- `"metropolis"` and `"demetropolisz"`: simpler Markov chain Monte Carlo samplers.
- Variational methods: `"advi"`, `"fullrank_advi"`, `"svgd"`, `"asvgd"` with `n` iterations and `samples` returned draws. Mean-field `"advi"` is a diagonal approximation and is not suitable for covariance-preservation claims.

Maximum-a-posteriori fitting details:

- `map_starts=1` preserves the historical single-start behavior with `map_approx` and `map_diagnostics`.
- `map_starts > 1` requires `method="mapx"` and a non-`None` random seed. It runs deterministic starts: start zero uses the analytic initial-value dictionary and the caller's seed; additional starts perturb a name-keyed copy of the default initial point with seeded normal noise of standard deviation `0.1`. It records every start in `fit_info["map_multistart"]`, picks the finite objective minimum, and stores per-start approximations in `map_starts_approx`. The initial-value digest and summary are included in the record.
- `map_diagnostics` includes the optimizer status, objective value, gradient information, and other fields returned by the optimization result after a dense inverse-Hessian object is intentionally dropped to save memory on large individual-pooling models.

### 9.3 `fit_info` and diagnostics

After a fit, `model.fit_info` records:

- method, random seed, target acceptance setting, and whether source inclusion was requested;
- package versions for `vangja`, `pymc`, `arviz`, `numpy`, `pandas`, and `pytensor`;
- fit start timestamp;
- `map_diagnostics` and, for multiple starts, `map_multistart`, `map_starts`, and `map_selected_start`;
- for Markov chain Monte Carlo fits, `mcmc_diagnostics` with convergence fields.

The loop's `mcmc_diagnostics_ok` gate requires:

- R-hat at or below `1.01`;
- minimum bulk effective sample size at least `400`;
- minimum tail effective sample size at least `400`;
- minimum Bayesian fraction of missing information greater than `0.3`;
- zero divergences;
- no maximum-tree-depth hits (or the field unavailable);
- defined R-hat (more than one chain).

A failed convergence gate is recorded as a failed attempt and may trigger the doubled context retry; it is never hidden by substituting mean-field variational inference for a transfer prior. A maximum-a-posteriori fit should be checked for a successful optimizer status; a failed fit is recorded in the loop failure files.

`model.fit_info` is not itself a validation report for a target forecast. A maximum-a-posteriori point estimate has no posterior coverage; do not describe residual-calibrated maximum-a-posteriori intervals as calibrated posterior predictive intervals.

### 9.4 Posterior traces and saved artifacts

For sampling fits, `model.trace` is an ArviZ `InferenceData` object whose posterior group contains parameter variables such as `ft_0 - intercept`, `lt_0 - slope`, `lt_0 - delta`, `fs_0 - beta`, `uc_0 - c`, and `sigma`. ArviZ 1.x uses a DataTree structure; test fixtures should use the package's documented `DataTree` constructor.

The loop's `next_loop.runtime.save_trace_npz` saves the posterior variable arrays in compressed NumPy archive form with keys prefixed `posterior__`. `load_trace_npz` reconstructs an ArviZ `InferenceData` object with chain and draw dimensions (and additional dimensions if present). Transfer and reconstruction code use these saved traces rather than refitting the context model.

The loop's `save_target_cell` saves `target_<arm>.json` payloads containing `map_approx`, parameter summaries, `fit_info`, group mapping, `n_groups`, scaling parameters, time scaling, and component state. For a sampling fit, the trace file is saved separately. Do not confuse a maximum-a-posteriori `map_approx` JavaScript Object Notation with a posterior trace.

### 9.5 Prediction and inverse scaling

`model.predict(horizon=number_of_steps, freq="D")` constructs a future frame extending from the model's time-scale dates through `horizon` future calendar steps and calls `_predict`. It returns columns from Vangja's base prediction plus component-specific columns prefixed with component indices and group numbers. The total forecast column is named `yhat_<group_number>`; higher-level mapping of a series name to its numeric group code is the caller's responsibility when multiple groups are present.

The loop should use its own `predict_scaled`, `unscale_values`, `make_future_frame`, and model forecast wrappers to align forecasts to observed test dates and restore original units. `_scale_for_group` reads the group's `y_min` and `y_max` from `y_scale_params`; with `maxabs`, `y_min=0` and the scale is the maximum absolute value; with `minmax`, the scale is `y_max - y_min`. `unscale_values` reverses the scaling.

`model.predict_uncertainty(...)` has two distinct behaviors:

- For sampling fits, it propagates posterior draws and observation noise to produce intervals; the resulting intervals are posterior predictive intervals for the model and data scale.
- For maximum-a-posteriori fits, it uses a residual-calibrated hybrid approximation around the point forecast with a `sqrt(1 + horizon / number_of_training_rows)` widening heuristic. This is not a full posterior predictive distribution and should be described as a residual-calibrated point-forecast interval, not as calibrated posterior uncertainty.

For a target model with a target transform in the loop, all model-level predictions and fitted values are transformed back by the loop's target-transform functions before being compared with raw observations.

### 9.6 Prediction pitfalls

- `_make_future_df` in `TimeSeriesModel` uses daily calendar dates for its historical plus future frame by default; the loop has separate date-frame helpers and passes the dataset frequency explicitly. For a weekly or business-day dataset, build the future frame with the correct frequency and pass it to the model's internal prediction functions; do not assume the convenience method's date grid matches the observation grid.
- The context and target must share `t_scale_params`; otherwise the target's normalized time and Fourier prior phase will not align with the context.
- After `fit`, verify that the number of groups and group mapping match the intended series, especially when the context group was included and when a single target series is fitted alone.
- If a model has a raw product with a zero or near-zero multiplier, predictions can look constant even though the Fourier component has a nonzero prior. Inspect the fitted multiplier and Fourier coefficients before diagnosing the data.

---

## 10. Testing Vangja on a dataset: a practical, step-by-step procedure

The following procedure is the minimum disciplined workflow for testing Vangja on a new dataset. It separates training-only diagnostics from future evaluation and keeps every artifact reproducible.

### 10.1 Prepare the data without looking at the future

1. Identify the target series, the context series, the date frequency, the short training length, the forecast origins, and the forecast horizons from the dataset design.
2. Decide the first origin. Define the cutoff as one time step before the origin.
3. Load only rows with dates at or before the cutoff for fitting, scaling, and exploratory analysis. Do not load test-horizon target values for model selection or hyperparameter tuning.
4. Verify the context series ends at or before the cutoff and has the required minimum number of observations.
5. Record the source web address or local cache path, licence, retrieval time, row count, and SHA-256 checksum for each raw input.
6. Record the dataset scaling rules: `maxabs` or `minmax`, complete or individual, target transform `none` or `log1p`, and whether context uses a context transform.

### 10.2 Build the context model

1. Create a context DataFrame with `ds` and `y` columns. If there are multiple context units, include a `series` column.
2. Build the context model from the design. A common context model is a flat trend plus annual Fourier seasonality:

```python
from vangja import FlatTrend, FourierSeasonality

context_model = FlatTrend(intercept_mean=0.5, intercept_sd=0.3, pool_type="complete") + FourierSeasonality(
    period=365.25,
    series_order=3,
    beta_mean=0.0,
    beta_sd=0.3,
    pool_type="complete",
    tune_method=None,
    loss_factor_for_tune=0.0,
)
```

3. Fit the context model with recorded seed and sampler settings:

```python
context_model.fit(
    context_frame,
    scaler="maxabs",
    scale_mode="individual",
    method="nuts",
    nuts_sampler="nutpie",
    samples=1000,
    tune=1000,
    chains=2,
    cores=1,
    target_accept=0.9,
    random_seed=42,
    progressbar=False,
)
```

4. Inspect `context_model.fit_info["mcmc_diagnostics"]`. Do not proceed to use the posterior as a transfer source if convergence gates fail without recording the failure and either refitting or reporting the limitation. The loop's context helper retries once with doubled sampling and tuning when gates fail.
5. Save a trace if the downstream target model needs `idata=context_model.trace`, and record the trace hash. Save `context_model.t_scale_params` for the target fit.

### 10.3 Build and fit the target model

The target model structure must be chosen from the design. It may be additive, raw multiplicative, centered multiplicative, or a carefully anchored raw product. A canonical additive example is:

```python
from vangja import FlatTrend, FourierSeasonality, UniformConstant

target_model = FlatTrend(
    intercept_mean=0.5,
    intercept_sd=0.25,
    pool_type="individual",
) + UniformConstant(
    lower=-2.0,
    upper=2.0,
    pool_type="partial",
    shrinkage_strength=1,
    shared_anchor=0.5,
) * FourierSeasonality(
    period=365.25,
    series_order=3,
    beta_mean=0.0,
    beta_sd=0.25,
    pool_type="partial",
    tune_method="prior_from_idata",
    loss_factor_for_tune=1.0,
    shrinkage_strength=10,
    shift_for_tune=False,
) + FourierSeasonality(
    period=7,
    series_order=2,
    beta_mean=0.0,
    beta_sd=0.25,
    pool_type="partial",
    tune_method=None,
    loss_factor_for_tune=0.0,
    shrinkage_strength=1,
)
```

For a two-stage transfer-plus-hierarchy fit:

```python
target_model.fit(
    target_train_frame,              # rows with ds, y, and optionally series, all <= cutoff
    scaler="maxabs",
    scale_mode="individual",
    t_scale_params=context_model.t_scale_params,
    idata=context_model.trace,
    include_source_in_target=True,
    source_data=context_frame,        # columns ds and y; truncated at cutoff
    method="mapx",
    optimization_method="L-BFGS-B",
    maxiter=10000,
    random_seed=42,
    sigma_sd=0.5,
    sigma_pool_type="individual",
    sigma_shrinkage_strength=1,
    progressbar=False,
)
```

Checklist after fitting:

- Inspect `fit_info` for optimizer success or sampler convergence.
- Inspect `groups_`, `n_groups`, `y_scale_params`, and `t_scale_params`.
- Inspect the fitted multiplier, Fourier coefficients, and component seasonal amplitudes; a zero multiplier with zero Fourier coefficients indicates a multiplicative collapse, not a successful seasonal fit.
- Check whether any multiplier is at a bound and whether clips occurred.
- Compare source-versus-target parameter scales and time scaling.
- Save the fitted model artifacts and trace/manifold data needed to reconstruct predictions without refitting.
- Do not inspect target-horizon observations to choose the model or its hyperparameters. Use only the short training history, context-only checks, and the a-priori design. If a design-development origin with additional target history is ever used, label that work exploratory and recognize that it assumes access to more target data than the deployed short-history scenario permits.

### 10.4 Predict and evaluate on held-out data only after freezing the design

1. Build the future frame from the origin to the horizon using the dataset frequency. For daily data, include the origin through origin plus horizon minus one day; for trading-day data, use the observed trading dates or reindex the forecast to the observed dates.
2. Call the model's prediction path in scaled space, select the correct group code for each series, inverse-scale using the group's `y_scale_params`, and inverse-transform if `log1p` was used.
3. Align forecast values to observed test dates; drop or report dates without observations rather than silently interpolating them.
4. Compute per-unit, per-origin, per-horizon metrics against the persistence forecast. Persistence is the last training value carried forward over every observed test date.
5. Keep the failure/fallback/exclusion record for every series and horizon.

### 10.5 Metric definitions

The primary metric is **Relative Mean Absolute Error versus persistence**, computed per target series, origin, and horizon on the scaled target:

```text
scaled_true = true / target_scale
scaled_forecast = forecast / target_scale
scaled_persistence = last_training_value / target_scale
mean_absolute_error_scaled = mean(abs(scaled_true - scaled_forecast))
persistence_error_scaled = mean(abs(scaled_true - scaled_persistence))
relative_mean_absolute_error = mean_absolute_error_scaled / persistence_error_scaled
```

A unit is marked excluded when `persistence_error_scaled < 0.001`. The dataset aggregate is the median of eligible per-unit relative errors. The loop `metrics` should compute mean absolute error, root mean squared error, mean absolute percentage error, scaled mean absolute error, scaled persistence error, relative mean absolute error, exclusion flag, and target scale for every row.

The loop's mandatory baselines are:

- persistence;
- drift;
- seasonal naive;
- seasonal naive mean;
- rolling mean over seven observations;
- rolling mean over thirty observations;
- global mean;
- autoregressive integrated moving average model of order (1, 1, 1), baseline code `arima_111`;
- autoregressive integrated moving average model of order (2, 1, 1), baseline code `arima_211`;
- Akaike-information-criterion-selected autoregressive integrated moving average or seasonal autoregressive integrated moving average model over a small frozen candidate grid;
- Holt-Winters additive trend/additive seasonal;
- Holt-Winters additive trend/multiplicative seasonal;
- Holt-Winters damped additive trend/additive seasonal;
- seasonal-index plug-in baseline that regresses the raw training target on an intercept, linear time, and the fitted context annual curve.

Baseline failures must fall back explicitly to persistence with a recorded reason. Autoregressive integrated moving average models and Holt-Winters models require `statsmodels`; if unavailable, their failures are recorded rather than silently skipped.

### 10.6 Checking a model from an artifact without refitting

The loop should saves:

- `context_fit.json` and `context_trace_posterior.npz` per context unit;
- `target_<arm>.json` with map approximations, summaries, groups, scaling parameters, and component state;
- per-arm forecasts and metrics;
- context and target sample summaries in train-eval artifacts.

Use these saved artifacts for transfer-prior checks and reconstruction. Reconstructing a target maximum-a-posteriori model requires more than map approximations if the model contains `LinearTrend` changepoints: the changepoint grid `s` must be restored. The loop should provide `run_checkpoints.py` that stores and restores component state for `LinearTrend.s` so that reconstruction matches the original fit. If you write your own reconstruction, evaluate the component's initialization state, group mapping, `y_scale_params`, and `t_scale_params` exactly.

---

## 11. Troubleshooting catalogue

| Symptom                                                                                                                               | Likely cause                                                                                                                                                                   | What to check and do                                                                                                                                                                                                                                          |
| ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Target forecasts are almost constant and annual Fourier amplitude is zero or nearly zero                                              | Raw product `UniformConstant * FourierSeasonality` collapsed at a zero-product saddle because both factors were initialized at zero                                            | Check whether the multiplier and Fourier coefficients are both zero. Use an anchored partial `UniformConstant` or provide deterministic nonzero initialization; do not rely on default zero starts.                                                           |
| Fitted multiplier and Fourier coefficients trade off arbitrarily, with multipliers at bounds or changing sign under a different start | Raw product scale and sign symmetry; both factors are free with only weakly informative priors                                                                                 | Use `shared_anchor` or another fixed reference for the shared scale and orientation; inspect clipping and group deviations; consider a source-anchored parameterization for local pairs with heterogeneous signs.                                             |
| Using `**` removes a seasonal collapse but makes a level parameter disappear or shifts the intercept                                  | `a ** b` means `a * (1 + b)`; adding `UniformConstant ** Fourier` to `FlatTrend` creates an extra `+uniform_constant` additive level term and a new intercept/scale gauge      | Do not use `**` as a drop-in fix inside an additive model with a separate flat intercept. Use `trend ** seasonality` when the trend itself is the multiplicative base, and raw `*` with an anchor when the multiplier should scale an additive seasonal term. |
| Target model has no transfer prior                                                                                                    | `tune_method` is `None` or source variable names do not match component types/indices                                                                                          | Inspect `model.fit_info`, `transfer_prior` summary, declared and dropped variable names. Check context and target component classes, indices, and `series_order`.                                                                                             |
| Left-side trend slope transfer differs from expected                                                                                  | `delta_side="left"` means the raw slope is the earliest slope; the end-of-history slope is `slope + sum(delta)`                                                                | Use the helper's end-of-history conversion, verify the source override in `transfer_prior`, and check that source and target use the intended `delta_side` consistently.                                                                                      |
| Partial pooling gives same slopes or intercepts across all groups                                                                     | `shrinkage_strength` is very large; or `force_individual_pooling` was not applied when independent groups were intended; or `FlatTrend`/`LinearTrend` was in a shared template | Inspect `pool_type`, `shrinkage_strength`, group deviations, and fitted group parameters. Remember that a component in the target template also applies to an appended source group.                                                                          |
| Model with context group has weird trend or slope                                                                                     | Target template uses `LinearTrend`, so the appended temperature context group also receives a linear trend; partial pooling can pull target and context slopes together        | Decide whether the context should be `FlatTrend` and align trend classes; inspect fitted slopes by group and check whether a trend belongs to the context physics.                                                                                            |
| `fit` fails with optimizer success false or non-finite values                                                                         | Bad priors/scaling, wrong bounds, identifiability failure, or boundary saturation                                                                                              | Check data scale range, prior support, bounds, `map_diagnostics`, and whether parameter values are pinned at bounds. Use multi-start to detect local optima; do not hide failed fits.                                                                         |
| Posterior sampler fails convergence gates                                                                                             | Model geometry, too few chains or draws, high correlations, or an under-identified parameterization                                                                            | Inspect R-hat, effective sample sizes, divergence and tree-depth counts, and trace summaries. Refit with the documented retry budget or report the limitation; do not substitute a diagonal variational approximation for covariance claims.                  |
| `ValueError: operands could not be broadcast together` in a component                                                                 | Shape mismatch between a source posterior variable and a target parameter                                                                                                      | Check Fourier order and component indices; check partial-pooling group dimensions and singleton squeezing; inspect the component's slots and source trace variable shapes.                                                                                    |
| `ValueError` about non-integer `series_order` or fractional counts                                                                    | An integer parameter was given a fractional floating-point value                                                                                                               | Pass integer values. Integral floats such as `3.0` are coerced; `3.5` is rejected.                                                                                                                                                                            |
| `NotImplementedError` or error mentioning unavailable adapter/cache                                                                   | Dataset adapter is not implemented or its cache is missing                                                                                                                     | Check `next_loop/adapters/` and the configured cache layout; do not fabricate missing data. Implement the adapter and cache, or use a documented environment override for the cache path.                                                                     |
| Predictions after training look shifted or mis-scaled                                                                                 | `t_scale_params` or `y_scale_params` mismatch, or target transform was not inverted                                                                                            | Compare context and target `t_scale_params`; check `scale_mode`; invert target transform; verify group codes before indexing prediction arrays.                                                                                                               |
| A saved target model cannot be reconstructed from its JavaScript Object Notation file                                                 | Missing component state such as `LinearTrend.s` changepoint grid or missing trace/scaling parameters                                                                           | Use `next_loop.run_checkpoints` helpers to restore component state, or persist the component grid explicitly.                                                                                                                                                 |

---

## 12. Reproducibility and testing cautions

1. **Seeds.** Pass `random_seed` to every fit; for the No-U-Turn Sampler also pass `target_accept`. Record the seed and sampler settings in `fit_info` and in the artifact manifest.
2. **No test truth in training paths.** Cut target and context data at the cutoff before fitting and scaling. Training-only diagnostics must not load target rows at or after the origin. The dataset adapter should enforce the cutoff, not only the caller's convention.
3. **No silent drops.** Record every failed fit, excluded series, unavailable source, and baseline fallback in comma-separated values or JavaScript Object Notation failure and availability files. Do not replace a failed model with a different model without disclosure.
4. **Priors and hyperparameters.** Hyperparameters should come from the a-priori design, context-only prior predictive checks, and prior-scale sensitivity checks. Selecting hyperparameters on the target test horizon is not allowed. Selecting them on additional development origins from the same target series assumes access to more target history than the short-history deployment scenario provides and should not be presented as clean transfer evidence. If tuning uses the 91-day training window itself, treat it as model development on the available training data, disclose the selection, and beware of overfitting the tiny sample.
5. **Transfer covariance claims.** Joint covariance preservation requires a full posterior source trace and a component path that actually consumes the joint prior. Mean-field automatic differentiation variational inference and individual-pooling marginal paths do not preserve joint covariance.
6. **Independent tests.** Add focused regression tests for every package change. Never weaken or delete an existing test to make a change pass. Run the narrow test first, then the full suite where practical.
7. **Data provenance.** Record the source web address or file path, licence, retrieval time, byte count, and SHA-256 checksum. Do not commit large data dumps or result directories. Keep raw data caches and run artifacts in their designated local directories.

---

## 13. Quick reference: files to read when changing or testing Vangja

| Topic                                                               | File                                                                                 |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Base model, composition, fitting, prediction, transfer, diagnostics | `src/vangja/time_series.py`                                                          |
| Flat trend                                                          | `src/vangja/components/flat_trend.py`                                                |
| Linear trend, changepoints, slope transfer, regularization          | `src/vangja/components/linear_trend.py`                                              |
| Fourier seasonality, pooled coefficients, seasonal cap              | `src/vangja/components/fourier_seasonality.py`                                       |
| Uniform constant, anchor, nonzero initialization                    | `src/vangja/components/uniform_constant.py`                                          |
| Other constants                                                     | `src/vangja/components/normal_constant.py`, `src/vangja/components/beta_constant.py` |
| Dataset loaders and caches                                          | `src/vangja/datasets/`                                                               |
| Tests                                                               | `tests/`                                                                             |
