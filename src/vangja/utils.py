"""Utility functions for vangja time series models.

This module provides helper functions for data processing and evaluation
of time series models.

Functions
---------
remove_random_gaps
    Remove random contiguous intervals from a time series to simulate missing data.
get_group_definition
    Assign group codes to different time series based on pooling type.
filter_predictions_by_series
    Filter predictions to dates relevant to a specific series.
metrics
    Calculate evaluation metrics for time series predictions.
compare_models
    Bayesian model comparison using WAIC or LOO-CV.
prior_sensitivity_analysis
    Evaluate how sensitive posteriors are to changes in prior specifications.
prior_predictive_coverage
    Calculate the fraction of prior predictive samples within a plausible range.
plot_prior_posterior
    Visualise prior-to-posterior updating for selected parameters.
plot_posterior_predictive
    Plot posterior predictive samples against observed data.
plot_prior_predictive
    Plot prior predictive samples against observed data.
"""

import inspect
import itertools

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    root_mean_squared_error,
)

from vangja.types import PoolType


def remove_random_gaps(
    df: pd.DataFrame,
    n_gaps: int = 4,
    gap_fraction: float = 0.2,
    random_state: int | np.random.Generator | None = None,
) -> pd.DataFrame:
    """Remove random continuous intervals (gaps) from a time series DataFrame.

    Creates realistic missing-data scenarios by removing exactly ``n_gaps``
    non-overlapping contiguous blocks from the data. Each block removes
    ``int(len(df) * gap_fraction)`` rows, guaranteed by placing the gaps via a
    stars-and-bars partition of the rows that remain.

    Parameters
    ----------
    df : pd.DataFrame
        A time series DataFrame. Must have at least a ``ds`` column.
    n_gaps : int, default 4
        Number of contiguous intervals to remove.
    gap_fraction : float, default 0.2
        Fraction of total data points removed per gap.
    random_state : int, np.random.Generator or None, default None
        Seed or generator for gap placement. When ``None`` the legacy global
        ``numpy.random`` state is used; when given, a local generator is used
        without mutating global NumPy random state.

    Returns
    -------
    pd.DataFrame
        A copy of the input DataFrame with the specified gaps removed,
        index reset.

    Raises
    ------
    ValueError
        If ``gap_fraction`` rounds to fewer than one row per gap, or if the
        total number of points to remove is at least the length of the
        DataFrame.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     'ds': pd.date_range('2020-01-01', periods=100),
    ...     'y': range(100),
    ... })
    >>> df_with_gaps = remove_random_gaps(df, n_gaps=2, gap_fraction=0.1)
    >>> len(df_with_gaps) < len(df)
    True
    """
    n = len(df)
    gap_size = int(n * gap_fraction)

    if gap_size < 1:
        raise ValueError(
            f"Cannot remove gaps: gap_fraction={gap_fraction} yields "
            f"gap_size={gap_size} for data with {n} rows."
        )

    total_gap_size = n_gaps * gap_size

    if total_gap_size >= n:
        raise ValueError(
            f"Cannot remove {n_gaps} gaps of {gap_fraction * 100}% each from data"
        )

    if n_gaps == 0:
        return df.copy().reset_index(drop=True)

    if random_state is None:
        rng = np.random
    elif isinstance(random_state, np.random.Generator):
        rng = random_state
    else:
        rng = np.random.default_rng(random_state)

    def _random_composition(total: int, parts: int) -> list[int]:
        """Split ``total`` into ``parts`` non-negative random integers."""
        if parts == 1:
            return [int(total)]
        bars = np.sort(rng.choice(total + parts - 1, size=parts - 1, replace=False))
        chunks: list[int] = []
        previous = -1
        for bar in bars:
            bar_int = int(bar)
            chunks.append(bar_int - previous - 1)
            previous = bar_int
        chunks.append(int(total + parts - 2 - previous))
        return chunks

    remaining = n - total_gap_size
    if remaining >= n_gaps - 1:
        # Reserve one kept row between adjacent gaps so the n_gaps blocks
        # remain distinct contiguous runs whenever the data allows it.
        free_rows = remaining - (n_gaps - 1)
        allocations = _random_composition(free_rows, n_gaps + 1)
        separator = 1
    else:
        allocations = _random_composition(remaining, n_gaps + 1)
        separator = 0

    gap_starts: list[int] = []
    cursor = 0
    for i in range(n_gaps):
        cursor += allocations[i]
        if i > 0:
            cursor += separator
        gap_starts.append(cursor)
        cursor += gap_size

    keep_mask = np.ones(n, dtype=bool)
    for start in gap_starts:
        keep_mask[start : start + gap_size] = False

    return df[keep_mask].reset_index(drop=True)


def get_group_definition(
    data: pd.DataFrame, pool_type: PoolType
) -> tuple[np.ndarray, int, dict[int, str]]:
    """Assign group codes to different series based on pooling type.

    This function processes a multi-series dataframe and assigns integer codes
    to each unique series. The behavior depends on the pool_type parameter:

    - "complete": All series share a single group (code 0)
    - "partial" or "individual": Each unique series gets its own code

    Parameters
    ----------
    data : pd.DataFrame
        A pandas dataframe that must at least have columns ds (predictor), y
        (target) and series (name of time series).
    pool_type : PoolType
        Type of pooling performed when sampling. One of "complete", "partial",
        or "individual".

    Returns
    -------
    group : np.ndarray
        Array of integer group codes, one for each row in data.
    n_groups : int
        Number of unique groups.
    group_mapping : dict[int, str]
        Dictionary mapping group codes (int) to series names (str).

    Examples
    --------
    >>> import pandas as pd
    >>> data = pd.DataFrame({
    ...     'ds': pd.date_range('2020-01-01', periods=6),
    ...     'y': [1, 2, 3, 4, 5, 6],
    ...     'series': ['A', 'A', 'A', 'B', 'B', 'B']
    ... })
    >>> group, n_groups, mapping = get_group_definition(data, 'partial')
    >>> print(n_groups)
    2
    >>> print(mapping)
    {0: 'A', 1: 'B'}
    """
    if len(data) == 0:
        raise ValueError("Cannot determine group definition from an empty DataFrame.")

    pool_cols = "series"
    if pool_type == "complete":
        group = np.zeros(len(data), dtype="int")
        group_mapping = {0: data.iloc[0][pool_cols]}
        n_groups = 1
    else:
        codes, uniques = pd.factorize(data[pool_cols], sort=True)
        group = np.asarray(codes, dtype=int)
        group_mapping = {i: name for i, name in enumerate(uniques)}
        n_groups = len(group_mapping)

    return group, n_groups, group_mapping


def filter_predictions_by_series(
    future: pd.DataFrame,
    series_data: pd.DataFrame,
    yhat_col: str = "yhat_0",
    horizon: int = 0,
) -> pd.DataFrame:
    """Filter predictions to only include dates relevant to a specific series.

    When fitting multiple series simultaneously with different date ranges,
    the predict() method generates predictions for the entire combined time
    range. This function filters predictions to only include dates within a
    specific series' range, which is essential for correct metric calculation
    and plotting.

    Parameters
    ----------
    future : pd.DataFrame
        Predictions dataframe from model.predict() containing 'ds' and yhat columns.
    series_data : pd.DataFrame
        The original data for a specific series (train + test combined, or just
        the portion you want to filter to). Must have 'ds' column.
    yhat_col : str, default "yhat_0"
        The name of the prediction column to include in the output.
    horizon : int, default 0
        Additional days beyond the series' max date to include (for forecast period).

    Returns
    -------
    pd.DataFrame
        Filtered predictions with columns ['ds', 'yhat_0'] containing only dates
        within the series' range plus the specified horizon.

    Examples
    --------
    >>> # After fitting a multi-series model
    >>> future_combined = model.predict(horizon=365)
    >>> # Filter to only Air Passengers' relevant dates
    >>> future_passengers = filter_predictions_by_series(
    ...     future_combined,
    ...     air_passengers,  # full dataset (train + test)
    ...     yhat_col=f"yhat_{passengers_group}",
    ...     horizon=365
    ... )
    """
    date_min = series_data["ds"].min()
    date_max = series_data["ds"].max()

    filtered = future[["ds", yhat_col]].copy()
    filtered.columns = ["ds", "yhat_0"]
    filtered = filtered[
        (filtered["ds"] >= date_min)
        & (filtered["ds"] <= date_max + pd.Timedelta(days=horizon))
    ]
    return filtered.reset_index(drop=True)


def metrics(
    y_true: pd.DataFrame,
    future: pd.DataFrame,
    pool_type: PoolType = "complete",
    group_mapping: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Calculate evaluation metrics for time series predictions.

    Computes Mean Squared Error (MSE), Root Mean Squared Error (RMSE),
    Mean Absolute Error (MAE), and Mean Absolute Percentage Error (MAPE)
    for each time series in the dataset.

    Parameters
    ----------
    y_true : pd.DataFrame
        A pandas dataframe containing the true values for the inference period
        that must at least have columns ds (predictor), y (target) and series
        (name of time series).
    future : pd.DataFrame
        Pandas dataframe containing the timestamps and predictions. Must have
        columns named 'yhat_{group_code}' for each group. The 'ds' column is
        used to match predictions to test data by date.
    pool_type : PoolType
        Type of pooling performed when sampling. Used to determine group
        assignments in y_true.
    group_mapping : dict[int, str] or None, default None
        Optional explicit mapping from group code to series name (for example
        the model's ``group_mapping``/``groups_``). When provided, predictions
        are aligned to truth rows by series name using ``yhat_{group_code}``,
        so subset or non-contiguous group codes are scored correctly. When
        omitted, ``y_true`` defines the groups; for partial/individual pooling
        the number of ``yhat_<code>`` columns must match the number of unique
        series in ``y_true``. For complete pooling with multiple series, each
        series is evaluated against the shared ``yhat_0`` column and receives
        its own row.

    Returns
    -------
    pd.DataFrame
        A dataframe with series names as index and columns for each metric:
        'mse', 'rmse', 'mae', 'mape'.

    Examples
    --------
    >>> from vangja import LinearTrend
    >>> from vangja.utils import metrics
    >>> model = LinearTrend()
    >>> model.fit(train_data)
    >>> future = model.predict(horizon=30)
    >>> evaluation = metrics(test_data, future, pool_type="complete")
    >>> print(evaluation)
              mse     rmse      mae     mape
    series1  25.3    5.03    4.21    0.082

    Notes
    -----
    Predictions are matched to test data by merging on the 'ds' column. This
    correctly handles cases where predictions are at a different frequency
    than the test data (e.g., daily predictions vs monthly test data).
    """
    # Copy y_true and add a 'series' column if not present
    processed_y_true = y_true.copy()
    if "series" not in processed_y_true.columns:
        processed_y_true["series"] = "series"

    # Ensure ds columns are datetime for proper merging
    processed_y_true["ds"] = pd.to_datetime(processed_y_true["ds"])
    future = future.copy()
    future["ds"] = pd.to_datetime(future["ds"])

    metrics_dict: dict[str, dict[str, float]] = {
        "mse": {},
        "rmse": {},
        "mae": {},
        "mape": {},
    }

    def _record(group_code: int, group_name: str, group_rows: pd.DataFrame) -> None:
        yhat_col = f"yhat_{group_code}"
        if yhat_col not in future.columns:
            raise ValueError(
                f"Predictions are missing column '{yhat_col}' required for "
                f"series '{group_name}'."
            )
        merged = group_rows[["ds", "y"]].merge(
            future[["ds", yhat_col]],
            on="ds",
            how="inner",
        )
        if len(merged) == 0:
            raise ValueError(
                f"No matching dates found between test data and predictions for "
                f"series '{group_name}'. Ensure predictions cover the test period."
            )

        y = merged["y"]
        yhat = merged[yhat_col]
        metrics_dict["mse"][group_name] = mean_squared_error(y, yhat)
        metrics_dict["rmse"][group_name] = root_mean_squared_error(y, yhat)
        metrics_dict["mae"][group_name] = mean_absolute_error(y, yhat)
        metrics_dict["mape"][group_name] = mean_absolute_percentage_error(y, yhat)

    if group_mapping is not None:
        for group_code, group_name in group_mapping.items():
            group_rows = processed_y_true[processed_y_true["series"] == group_name]
            if group_rows.empty:
                continue
            _record(group_code, group_name, group_rows)
    elif pool_type == "complete":
        for group_name in pd.unique(processed_y_true["series"]):
            group_rows = processed_y_true[processed_y_true["series"] == group_name]
            _record(0, group_name, group_rows)
    else:
        if pool_type in ("partial", "individual"):
            yhat_cols = [
                col
                for col in future.columns
                if isinstance(col, str)
                and col.startswith("yhat_")
                and col[len("yhat_") :].isdigit()
            ]
            n_series = processed_y_true["series"].nunique()
            if len(yhat_cols) != n_series:
                raise ValueError(
                    f"Number of yhat_<code> columns ({len(yhat_cols)}) does not "
                    f"match the number of unique series in y_true ({n_series}). "
                    "Pass group_mapping to align predictions by series name."
                )
        test_group, _, test_groups_ = get_group_definition(processed_y_true, pool_type)
        for group_code, group_name in test_groups_.items():
            group_idx = test_group == group_code
            group_rows = processed_y_true[group_idx]
            _record(group_code, group_name, group_rows)

    return pd.DataFrame(metrics_dict)


def relative_mae(
    y_true,
    y_pred,
    y_persistence,
    epsilon: float | None = None,
) -> float:
    """Relative MAE of a forecast against the persistence forecast.

    Computes ``MAE(y_true, y_pred) / MAE(y_true, y_persistence)`` for one
    forecast unit (one target series over one forecast origin). Values
    below 1 mean the model beats persistence; values above 1 mean it is
    worse.

    Parameters
    ----------
    y_true : array-like
        True target values of the unit.
    y_pred : array-like
        Forecast of the model being evaluated (aligned with ``y_true``).
    y_persistence : array-like
        Persistence forecast (last observed value carried forward) aligned
        with ``y_true``.
    epsilon : float or None, default None
        Denominator safeguard: units whose persistence MAE is strictly
        below ``epsilon`` are excluded from the relative-MAE aggregate and
        this function returns ``np.nan`` for them. The threshold should be
        defined on the *scaled* target used for fitting/forecasting. When
        ``None`` no safeguard is applied.

    Returns
    -------
    float
        ``mae(model) / mae(persistence)``, or ``np.nan`` when the unit is
        excluded by the denominator rule or has no aligned observations.

    Notes
    -----
    This is the primary metric of the revised study protocol: it is
    scale-invariant, well-defined for near-zero series when combined with
    the denominator rule, and its aggregate (median across units) is the
    selection *and* reporting metric.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_persistence = np.asarray(y_persistence, dtype=float)

    if y_true.size == 0:
        return float("nan")

    denom = mean_absolute_error(y_true, y_persistence)
    if epsilon is not None and denom < epsilon:
        return float("nan")
    if denom == 0.0:
        return float("nan")

    return float(mean_absolute_error(y_true, y_pred) / denom)


def persistence_forecast(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Build the persistence forecast (last observed value carried forward).

    The persistence forecast for each series is its last training value
    repeated over the test horizon. This is the denominator of the Relative
    MAE metric and the primary study baseline.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training data with at least columns ``ds``, ``y`` and ``series``.
    test_df : pd.DataFrame
        Test data with at least columns ``ds`` and ``series``. The
        persistence forecast is aligned to the test dates of each series.

    Returns
    -------
    pd.DataFrame
        Long-format frame with columns ``ds``, ``series`` and ``yhat``,
        containing the per-series persistence forecast on the test dates.

    Examples
    --------
    >>> rel_mae = relative_mae(
    ...     test["y"], yhat, persistence_forecast(train, test)["yhat"]
    ... )
    """
    last_values = train_df.sort_values("ds").groupby("series")["y"].last().to_dict()
    rows = []
    for series_name, test_group in test_df.groupby("series"):
        if series_name not in last_values:
            continue
        rows.append(
            pd.DataFrame(
                {
                    "ds": test_group["ds"].values,
                    "series": series_name,
                    "yhat": np.full(len(test_group), last_values[series_name]),
                }
            )
        )
    if not rows:
        return pd.DataFrame(columns=["ds", "series", "yhat"])
    return pd.concat(rows, ignore_index=True)


def _select_observation_dim(data_array, name: str) -> str:
    """Identify the observation dimension of a log-likelihood DataArray."""
    dims = list(data_array.dims)
    sample_names = {"chain", "draw", "sample"}
    candidates = [dim for dim in dims if str(dim).lower() not in sample_names]
    if not candidates:
        raise ValueError(
            f"Model {name!r} log_likelihood variable has no non-sample "
            f"observation dimension (dims={dims})."
        )
    if len(candidates) == 1:
        return candidates[0]
    preferred = [
        dim
        for dim in candidates
        if "obs" in str(dim).lower() or "y" in str(dim).lower()
    ]
    if len(preferred) == 1:
        return preferred[0]
    if preferred:
        candidates = preferred
    raise ValueError(
        f"Could not uniquely identify the observation dimension of model "
        f"{name!r} log_likelihood (candidates={candidates}, dims={dims})."
    )


def _pointwise_log_likelihood(idt, name: str) -> np.ndarray:
    """Return a ``(n_samples, n_obs)`` pointwise log-likelihood matrix."""
    if not hasattr(idt, "log_likelihood"):
        raise ValueError(
            f"Model '{name}' is missing the log_likelihood group; "
            "call model.compute_log_likelihood() before comparing models."
        )
    ll_group = idt.log_likelihood
    if not ll_group.data_vars:
        raise ValueError(f"Model '{name}' has an empty log_likelihood group.")

    arrays: list[np.ndarray] = []
    expected_shape: tuple[int, int] | None = None
    for var_name in ll_group.data_vars:
        data_array = ll_group[var_name]
        obs_dim = _select_observation_dim(data_array, f"{name}.{var_name}")
        obs_axis = list(data_array.dims).index(obs_dim)
        values = np.asarray(data_array.values)
        moved = np.moveaxis(values, obs_axis, -1)
        n_samples = int(np.prod(moved.shape[:-1])) if moved.ndim > 1 else 1
        pointwise = moved.reshape(n_samples, moved.shape[-1])
        if expected_shape is None:
            expected_shape = pointwise.shape
        elif pointwise.shape != expected_shape:
            raise ValueError(
                f"Model '{name}' log_likelihood variables have incompatible "
                f"pointwise shapes: expected {expected_shape}, got "
                f"{pointwise.shape} for variable '{var_name}'."
            )
        arrays.append(pointwise)

    if len(arrays) == 1:
        return arrays[0]
    return np.sum(np.stack(arrays, axis=0), axis=0)


def _waic_from_log_likelihood(
    idata, name: str = "<model>"
) -> tuple[float, float, float]:
    """Compute ``(elpd_waic, p_waic, waic)`` stably from an InferenceData.

    This helper is self-contained so other modules (e.g. ``time_series``) can
    mirror the same numerically stable WAIC definition: lppd uses
    ``scipy.special.logsumexp`` instead of ``log(mean(exp(...)))``, multiple
    ``log_likelihood`` variables with compatible pointwise shapes are summed,
    and the observation dimension is identified by name rather than position.
    """
    pointwise = _pointwise_log_likelihood(idata, name)
    n_samples = int(pointwise.shape[0])
    if n_samples < 2:
        raise ValueError(
            f"Model '{name}' has {n_samples} log-likelihood sample(s); "
            "WAIC requires at least 2 draws for the p_waic variance term."
        )
    lppd_i = logsumexp(pointwise, axis=0) - np.log(n_samples)
    lppd = float(np.nansum(lppd_i))
    p_waic = float(np.nansum(np.var(pointwise, axis=0, ddof=1)))
    elpd_waic = lppd - p_waic
    waic = -2.0 * elpd_waic
    return elpd_waic, p_waic, waic


def _compare_waic_table(resolved: dict[str, az.InferenceData]) -> pd.DataFrame:
    """Compute a WAIC comparison table for arviz >= 1.x (which removed ``ic``).

    ArviZ 1.x removed the ``ic`` argument of ``az.compare`` (only PSIS-LOO is
    supported) as well as ``az.waic``.  This helper computes WAIC manually
    from the pointwise log-likelihood group of each InferenceData and returns
    a minimal comparison table.

    Parameters
    ----------
    resolved : dict[str, az.InferenceData]
        Mapping of model names to InferenceData objects. Each must contain a
        ``log_likelihood`` group with one or more data variables that share a
        compatible pointwise shape ``(n_samples, n_obs)``.

    Returns
    -------
    pd.DataFrame
        Table with columns ``rank``, ``elpd_waic``, ``p_waic``, ``waic``,
        ``d_waic`` and ``weight``, sorted by WAIC (best first).
    """
    rows: list[dict] = []
    for name, idt in resolved.items():
        elpd_waic, p_waic, waic = _waic_from_log_likelihood(idt, name)
        rows.append(
            {
                "name": name,
                "elpd_waic": elpd_waic,
                "p_waic": p_waic,
                "waic": waic,
            }
        )

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    min_waic = table["waic"].min()
    table["d_waic"] = table["waic"] - min_waic
    weights = np.exp(-0.5 * table["d_waic"].values)
    table["weight"] = weights / weights.sum()
    table["rank"] = table["waic"].rank(method="min").astype(int)
    table = table.set_index("name")
    return table.sort_values("waic")


def _az_compare_accepts_ic() -> bool:
    """Return whether the installed ``az.compare`` accepts an ``ic`` keyword."""
    try:
        parameters = inspect.signature(az.compare).parameters
    except (TypeError, ValueError):
        return False
    if "ic" in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def compare_models(
    model_dict: dict,
    ic: str = "loo",
) -> pd.DataFrame:
    """Compare multiple fitted models using information criteria.

    Wraps ``arviz.compare`` to produce a ranked table of models scored by
    WAIC or LOO-CV (PSIS).

    Parameters
    ----------
    model_dict : dict[str, az.InferenceData | object]
        Mapping of model names to either ``arviz.InferenceData`` objects or
        fitted vangja model objects that expose a ``.trace`` attribute.
    ic : {"loo", "waic"}, default "loo"
        Information criterion to use.  With arviz >= 1.x only ``"loo"`` is
        delegated to ``az.compare``; ``"waic"`` is computed directly from the
        pointwise log-likelihood group.

    Returns
    -------
    pd.DataFrame
        Comparison table sorted by the chosen criterion (best model first).

    Examples
    --------
    >>> from vangja.utils import compare_models
    >>> comparison = compare_models(
    ...     {"baseline": baseline_model, "transfer": transfer_model},
    ...     ic="loo",
    ... )
    """
    resolved: dict[str, az.InferenceData] = {}
    for name, obj in model_dict.items():
        if isinstance(obj, az.InferenceData):
            resolved[name] = obj
        elif hasattr(obj, "trace") and obj.trace is not None:
            resolved[name] = obj.trace
        else:
            raise ValueError(
                f"Model '{name}' does not have posterior samples. "
                "Fit with an MCMC or VI method."
            )

    supports_ic = _az_compare_accepts_ic()
    if ic == "waic":
        if supports_ic:
            return az.compare(resolved, ic=ic)  # type: ignore[call-arg]
        # arviz >= 1.x dropped the ic argument and az.waic
        return _compare_waic_table(resolved)
    if ic == "loo":
        if supports_ic:
            return az.compare(resolved, ic=ic)  # type: ignore[call-arg]
        return az.compare(resolved)  # type: ignore[arg-type]
    raise ValueError(f"Unknown information criterion '{ic}'. Use 'loo' or 'waic'.")


def _identify_obs_dim(data_array, context: str = "predictive") -> str:
    """Identify the observation dimension of a predictive DataArray by name."""
    dims = list(data_array.dims)
    sample_dim_names = {"chain", "draw", "sample"}
    candidates = [dim for dim in dims if str(dim).lower() not in sample_dim_names]
    if not candidates:
        raise ValueError(
            f"Could not identify an observation dimension in {context} "
            f"(dims={dims}); expected a non-chain/draw dimension."
        )
    if len(candidates) == 1:
        return candidates[0]
    preferred = [
        dim
        for dim in candidates
        if "obs" in str(dim).lower() or "y" in str(dim).lower()
    ]
    if len(preferred) == 1:
        return preferred[0]
    if preferred:
        candidates = preferred
    raise ValueError(
        f"Could not uniquely identify an observation dimension in {context}: "
        f"candidates={candidates}, dims={dims}."
    )


def _prepare_predictive_selection(pp, series_idx, group, context: str):
    """Validate series/group arguments and subset a predictive group."""
    if (series_idx is None) != (group is None):
        raise ValueError(
            "series_idx and group must be provided together or both omitted."
        )
    obs_dim = _identify_obs_dim(pp["obs"], context)
    if series_idx is None:
        return pp, obs_dim, None, None, None

    group_arr = np.asarray(group)
    if pp.sizes.get(obs_dim) != len(group_arr):
        raise ValueError(
            f"Observation dimension '{obs_dim}' of {context} has length "
            f"{pp.sizes.get(obs_dim)}, but group has length {len(group_arr)}."
        )
    mask = group_arr == series_idx
    if not np.any(mask):
        raise ValueError(
            f"series_idx {series_idx} is not present in the provided group array."
        )
    idx = np.flatnonzero(mask)
    return pp.isel({obs_dim: idx}), obs_dim, group_arr, mask, idx


def _extract_obs_matrix(pp, obs_dim: str) -> np.ndarray:
    """Flatten predictive sample dims and keep the observation axis last."""
    obs_da = pp["obs"]
    values = np.asarray(obs_da.values)
    obs_axis = list(obs_da.dims).index(obs_dim)
    moved = np.moveaxis(values, obs_axis, -1)
    return moved.reshape(-1, moved.shape[-1])


def _align_x_axis(t, group_arr, group_mask, selected_len: int) -> np.ndarray:
    """Align an optional x-axis array with the selected observations."""
    if t is None:
        return np.arange(selected_len)
    t_arr = np.asarray(t)
    if group_arr is not None:
        if len(t_arr) == len(group_arr):
            return t_arr[group_mask]
        if len(t_arr) == selected_len:
            return t_arr
        raise ValueError(
            f"t has length {len(t_arr)} but must match the group length "
            f"({len(group_arr)}) or the selected series length ({selected_len})."
        )
    if len(t_arr) != selected_len:
        raise ValueError(
            f"t has length {len(t_arr)} but the predictive data has "
            f"{selected_len} observations."
        )
    return t_arr


def _select_observed_data(
    data: pd.DataFrame, group_arr, group_mask, selected_len: int
) -> pd.DataFrame:
    """Align observed data with the selected predictive observations."""
    data_series = data
    if group_arr is not None:
        if len(data) == len(group_arr):
            data_series = data[group_mask]
        elif len(data) == selected_len:
            data_series = data
        else:
            raise ValueError(
                f"data has length {len(data)} but must match the group length "
                f"({len(group_arr)}) or the selected series length ({selected_len})."
            )
    if len(data_series) != selected_len:
        raise ValueError(
            f"Observed data has {len(data_series)} points but the predictive "
            f"data has {selected_len} observations."
        )
    return data_series


def prior_predictive_coverage(
    prior_predictive,
    low: float = -2.0,
    high: float = 2.0,
    series_idx: int | None = None,
    group: np.ndarray | None = None,
) -> float:
    """Calculate the fraction of prior predictive samples within a plausible range.

    This is a quantitative complement to visual prior predictive checks.
    Because vangja scales the data so that :math:`y \\approx [-1, 1]` and
    :math:`t \\in [0, 1]`, comparing the prior predictive samples against a
    fixed plausible window (default ``[-2, 2]``) reveals how informative or
    diffuse the chosen priors are.

    **How to interpret the result:**

    * **< 5 %** — priors are too loose.  The sampler wastes time in
      physically impossible regions.  Reduce the prior standard deviations.
    * **> 95 %** — priors may be too tight.  The model risks being unable to
      capture sudden spikes or changepoints.  Increase the prior standard
      deviations.
    * **30–60 %** — a reasonable sweet spot for flexible models like Prophet.
      The prior covers the data range without encouraging absurd values.

    Parameters
    ----------
    prior_predictive : az.InferenceData
        Result of ``model.sample_prior_predictive()``.
    low : float, default -2.0
        Lower bound of the plausible range (in scaled space).
    high : float, default 2.0
        Upper bound of the plausible range (in scaled space).
    series_idx : int or None
        If the prior predictive contains multiple series (e.g. from a hierarchical
        model), specify which one to calculate coverage for. If None, calculates for everything.
        If series_idx is not None you must also pass the corresponding group array
        to the group parameter.
    group : np.ndarray or None
        If the prior predictive contains multiple groups (e.g. from a hierarchical
        model), specify which element belongs to which group.

    Returns
    -------
    float
        Fraction of individual sample values inside ``[low, high]``,
        between 0 and 1.

    Examples
    --------
    >>> model = LinearTrend() + FourierSeasonality(365.25, 10)
    >>> model.fit(data, method="mapx")
    >>> ppc = model.sample_prior_predictive(samples=500)
    >>> coverage = prior_predictive_coverage(ppc)
    >>> print(f"{coverage * 100:.1f}% of prior samples are within [-2, 2]")
    """
    pp = prior_predictive.prior_predictive
    pp, _, _, _, _ = _prepare_predictive_selection(
        pp, series_idx, group, "prior predictive"
    )

    obs = pp["obs"].values
    mask = (obs >= low) & (obs <= high)
    return float(np.mean(mask))


def plot_prior_predictive(
    prior_predictive,
    series_idx: int | None = None,
    group: np.ndarray | None = None,
    data: pd.DataFrame | None = None,
    n_samples: int = 50,
    ax: plt.Axes | None = None,
    title: str = "Prior Predictive Check",
    show_hdi: bool = False,
    hdi_prob: float = 0.9,
    show_ref_lines: bool = False,
    ref_values: tuple[float, float] = (-1.0, 1.0),
    t: np.ndarray | None = None,
):
    """Plot prior predictive samples, optionally overlaid on observed data.

    Draws a "spaghetti plot" of prior predictive traces and, optionally,
    an HDI envelope and horizontal reference lines to help judge whether
    the chosen priors are plausible in the scaled data space.

    Parameters
    ----------
    prior_predictive : az.InferenceData
        Result of ``model.sample_prior_predictive()``.
    series_idx : int or None
        If the prior predictive contains multiple series (e.g. from a hierarchical
        model), specify which one to plot. If None, plots everything.
        If series_idx is not None you must also pass the corresponding group array
        to the group parameter.
    group : np.ndarray or None
        If the prior predictive contains multiple groups (e.g. from a hierarchical
        model), specify which element belongs to which group.
    data : pd.DataFrame or None
        Observed data with columns ``ds`` and ``y``.
    n_samples : int, default 50
        Number of prior predictive traces to draw.
    ax : matplotlib axes or None
        Axes to plot on.  Created if ``None``.
    title : str
        Plot title.
    show_hdi : bool, default False
        If True, shade the Highest Density Interval across time.
    hdi_prob : float, default 0.9
        Probability mass for the HDI band (ignored when ``show_hdi=False``).
    show_ref_lines : bool, default False
        If True, draw horizontal dashed lines at the scaled-data bounds
        given by ``ref_values``.  Useful for checking whether the prior
        predictive concentrates within the plausible region of scaled data.
    ref_values : tuple[float, float], default (-1.0, 1.0)
        ``(lower, upper)`` values for the reference lines (ignored when
        ``show_ref_lines=False``).  The defaults correspond to the
        approximate extent of maxabs-scaled data.
    t : np.ndarray or None
        x-axis values.  When ``None`` the observation index is used.  Pass
        ``model.data["t"].values`` for the normalised time axis, or
        ``model.data["ds"].values`` for calendar dates.

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    >>> model = LinearTrend() + FourierSeasonality(365.25, 10)
    >>> model.fit(data, method="mapx")
    >>> ppc = model.sample_prior_predictive(samples=200)
    >>> # Simple spaghetti plot
    >>> plot_prior_predictive(ppc)
    >>> # With HDI, reference lines and scaled time axis
    >>> plot_prior_predictive(
    ...     ppc,
    ...     data=data,
    ...     show_hdi=True,
    ...     show_ref_lines=True,
    ...     t=model.data["t"].values,
    ... )
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 5))

    pp = prior_predictive.prior_predictive
    pp, obs_dim, group_arr, group_mask, _ = _prepare_predictive_selection(
        pp, series_idx, group, "prior predictive"
    )
    obs_flat = _extract_obs_matrix(pp, obs_dim)
    x_axis = _align_x_axis(t, group_arr, group_mask, obs_flat.shape[1])

    # HDI band
    if show_hdi:
        alpha_val = 1 - hdi_prob
        lo = np.percentile(obs_flat, 100 * alpha_val / 2, axis=0)
        hi = np.percentile(obs_flat, 100 * (1 - alpha_val / 2), axis=0)
        ax.fill_between(
            x_axis,
            lo,
            hi,
            color="C0",
            alpha=0.2,
            label=f"{hdi_prob:.0%} HDI",
        )

    # Spaghetti traces
    idx = np.random.choice(
        obs_flat.shape[0], size=min(n_samples, obs_flat.shape[0]), replace=False
    )
    for i in idx:
        ax.plot(x_axis, obs_flat[i], color="C0", alpha=0.1, lw=0.5)

    if data is not None:
        data_series = _select_observed_data(
            data, group_arr, group_mask, obs_flat.shape[1]
        )
        ax.plot(
            x_axis, data_series["y"].values, color="C1", lw=2, label="Observed data"
        )

    # Reference lines
    if show_ref_lines:
        ax.axhline(
            ref_values[0],
            color="red",
            linestyle="--",
            lw=1,
            label=f"Ref lower ({ref_values[0]})",
        )
        ax.axhline(
            ref_values[1],
            color="red",
            linestyle="--",
            lw=1,
            label=f"Ref upper ({ref_values[1]})",
        )

    if data is not None or show_hdi or show_ref_lines:
        ax.legend()

    ax.set_title(title)
    ax.set_xlabel("t" if t is not None else "Observation index")
    ax.set_ylabel("y")
    return ax


def plot_posterior_predictive(
    posterior_predictive,
    series_idx: int | None = None,
    group: np.ndarray | None = None,
    data: pd.DataFrame | None = None,
    n_samples: int = 50,
    ax: plt.Axes | None = None,
    title: str = "Posterior Predictive Check",
    show_hdi: bool = False,
    hdi_prob: float = 0.9,
    show_ref_lines: bool = False,
    ref_values: tuple[float, float] = (-1.0, 1.0),
    t: np.ndarray | None = None,
):
    """Plot posterior predictive samples, overlaid on observed data.

    Parameters
    ----------
    posterior_predictive : az.InferenceData
        Result of ``model.sample_posterior_predictive()``.
    series_idx : int or None
        If the posterior predictive contains multiple series (e.g. from a hierarchical
        model), specify which one to plot. If None, plots everything.
        If series_idx is not None you must also pass the corresponding group array
        to the group parameter.
    group : np.ndarray or None
        If the posterior predictive contains multiple groups (e.g. from a hierarchical
        model), specify which element belongs to which group.
    data : pd.DataFrame or None
        Observed data with columns ``ds`` and ``y``.
    n_samples : int, default 50
        Number of posterior predictive traces to draw.
    ax : matplotlib axes or None
        Axes to plot on.
    title : str
        Plot title.
    show_hdi : bool, default False
        If True, shade the Highest Density Interval across time.
    hdi_prob : float, default 0.9
        Probability mass for the HDI band (ignored when ``show_hdi=False``).
    show_ref_lines : bool, default False
        If True, draw horizontal dashed lines at the scaled-data bounds
        given by ``ref_values``.
    ref_values : tuple[float, float], default (-1.0, 1.0)
        ``(lower, upper)`` values for the reference lines.
    t : np.ndarray or None
        x-axis values.  When ``None`` the observation index is used.  Pass
        ``model.data["t"].values`` for the normalised time axis, or
        ``model.data["ds"].values`` for calendar dates.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 5))

    pp = posterior_predictive.posterior_predictive
    pp, obs_dim, group_arr, group_mask, _ = _prepare_predictive_selection(
        pp, series_idx, group, "posterior predictive"
    )
    obs_flat = _extract_obs_matrix(pp, obs_dim)
    x_axis = _align_x_axis(t, group_arr, group_mask, obs_flat.shape[1])

    # HDI band
    if show_hdi:
        alpha_val = 1 - hdi_prob
        lo = np.percentile(obs_flat, 100 * alpha_val / 2, axis=0)
        hi = np.percentile(obs_flat, 100 * (1 - alpha_val / 2), axis=0)
        ax.fill_between(
            x_axis,
            lo,
            hi,
            color="C0",
            alpha=0.2,
            label=f"{hdi_prob:.0%} HDI",
        )

    # Spaghetti traces
    idx = np.random.choice(
        obs_flat.shape[0], size=min(n_samples, obs_flat.shape[0]), replace=False
    )
    for i in idx:
        ax.plot(x_axis, obs_flat[i], color="C0", alpha=0.1, lw=0.5)

    if data is not None:
        data_series = _select_observed_data(
            data, group_arr, group_mask, obs_flat.shape[1]
        )
        ax.plot(
            x_axis, data_series["y"].values, color="C1", lw=2, label="Observed data"
        )

    # Reference lines
    if show_ref_lines:
        ax.axhline(
            ref_values[0],
            color="red",
            linestyle="--",
            lw=1,
            label=f"Ref lower ({ref_values[0]})",
        )
        ax.axhline(
            ref_values[1],
            color="red",
            linestyle="--",
            lw=1,
            label=f"Ref upper ({ref_values[1]})",
        )

    if data is not None or show_hdi or show_ref_lines:
        ax.legend()

    ax.set_title(title)
    ax.set_xlabel("t" if t is not None else "Observation index")
    ax.set_ylabel("y")
    return ax


def plot_prior_posterior(
    trace,
    prior_params: dict[str, dict[str, float]],
    var_names: list[str] | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Plot prior and posterior densities on the same axes.

    Generates a grid of subplots, one per parameter, showing the prior
    density (from the analytic specification) and the posterior density
    (from MCMC/VI samples).

    Parameters
    ----------
    trace : az.InferenceData
        Posterior samples from a fitted model.
    prior_params : dict[str, dict[str, float]]
        Mapping of variable names to dicts describing the prior.  Each dict
        must contain ``"dist"`` (one of ``"normal"``, ``"halfnormal"``,
        ``"laplace"``) and the relevant parameters (``"mu"``/``"sigma"`` for
        Normal, ``"sigma"`` for HalfNormal, ``"mu"``/``"b"`` for Laplace).
    var_names : list[str] or None
        Subset of variables to include.  Defaults to all keys in
        ``prior_params``.
    figsize : tuple or None
        Figure size.

    Returns
    -------
    matplotlib.figure.Figure

    Examples
    --------
    >>> plot_prior_posterior(
    ...     model.trace,
    ...     {
    ...         "fs_0 - beta": {"dist": "normal", "mu": 0, "sigma": 10},
    ...     },
    ... )
    """
    if not prior_params:
        raise ValueError("prior_params must contain at least one prior specification.")
    if var_names is None:
        var_names = list(prior_params.keys())
    if len(var_names) == 0:
        raise ValueError("var_names must contain at least one variable name.")

    supported_dists = {"normal", "halfnormal", "laplace"}
    for var in var_names:
        if var not in prior_params:
            raise ValueError(
                f"No prior specification found for variable '{var}' in prior_params."
            )
        spec = prior_params[var]
        dist_name = str(spec.get("dist", "")).lower()
        if dist_name not in supported_dists:
            raise ValueError(
                f"Unsupported prior distribution '{spec.get('dist')}' for "
                f"variable '{var}'. Supported distributions are "
                "'normal', 'halfnormal', and 'laplace'."
            )

    n = len(var_names)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    if figsize is None:
        figsize = (5 * ncols, 4 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for i, var in enumerate(var_names):
        ax = axes.flat[i]
        # Posterior samples: drop non-finite values defensively
        post_samples = np.asarray(trace.posterior[var].values).flatten()
        finite_samples = post_samples[np.isfinite(post_samples)]
        if finite_samples.size == 0:
            plt.close(fig)
            raise ValueError(
                f"Posterior samples for variable '{var}' contain no finite values."
            )
        ax.hist(
            finite_samples,
            bins=50,
            density=True,
            alpha=0.5,
            color="C0",
            label="Posterior",
        )

        # Prior
        p = prior_params[var]
        x = np.linspace(finite_samples.min() - 1, finite_samples.max() + 1, 300)
        dist_name = str(p["dist"]).lower()
        if dist_name == "normal":
            pdf = stats.norm.pdf(x, loc=p.get("mu", 0), scale=p.get("sigma", 1))
        elif dist_name == "halfnormal":
            pdf = stats.halfnorm.pdf(x, scale=p.get("sigma", 1))
        elif dist_name == "laplace":
            pdf = stats.laplace.pdf(x, loc=p.get("mu", 0), scale=p.get("b", 1))
        else:
            plt.close(fig)
            raise ValueError(
                f"Unsupported prior distribution '{p['dist']}' for variable "
                f"'{var}'. Supported distributions are 'normal', 'halfnormal', "
                "and 'laplace'."
            )

        ax.plot(x, pdf, "C3-", lw=2, label="Prior")
        ax.set_title(var, fontsize=9)
        ax.legend(fontsize=8)

    # Hide unused axes
    for j in range(n, nrows * ncols):
        axes.flat[j].set_visible(False)

    fig.suptitle("Prior → Posterior Updating", fontsize=13)
    fig.tight_layout()
    return fig


def prior_sensitivity_analysis(
    model_factory,
    data: pd.DataFrame,
    param_grid: dict[str, list],
    fit_kwargs: dict | None = None,
    metric_data: pd.DataFrame | None = None,
    horizon: int = 0,
    freq: str = "D",
    pool_type: PoolType = "complete",
) -> pd.DataFrame:
    """Run prior sensitivity analysis by fitting a model under varied priors.

    Parameters
    ----------
    model_factory : callable
        A function that accepts keyword arguments from ``param_grid`` and
        returns an unfitted vangja model.  For example::

            def make_model(beta_sd=10):
                return FlatTrend() + FourierSeasonality(365.25, 6, beta_sd=beta_sd)

    data : pd.DataFrame
        Training data (columns ``ds``, ``y``).
    param_grid : dict[str, list]
        Dictionary mapping parameter names to lists of values to test.  A
        full Cartesian product is evaluated.
    fit_kwargs : dict or None
        Additional keyword arguments forwarded to ``model.fit()``.
    metric_data : pd.DataFrame or None
        If provided, compute forecast metrics against this test set for each
        configuration.
    horizon : int, default 0
        Forecast horizon used when computing metrics.
    freq : str, default "D"
        Frequency passed to ``model.predict(..., freq=freq)`` when computing
        metrics. Set this to the data frequency for non-daily series.
    pool_type : PoolType, default "complete"
        Pooling type passed to :func:`metrics`.

    Returns
    -------
    pd.DataFrame
        One row per configuration with the varied parameter values and, if
        ``metric_data`` is provided, the resulting forecast metrics.

    Raises
    ------
    ValueError
        Metric computation errors are not swallowed; any mismatch between
        predictions and ``metric_data`` propagates from :func:`metrics`.

    Examples
    --------
    >>> from vangja.utils import prior_sensitivity_analysis
    >>> results = prior_sensitivity_analysis(
    ...     model_factory=lambda beta_sd: (
    ...         FlatTrend() + FourierSeasonality(365.25, 6, beta_sd=beta_sd)
    ...     ),
    ...     data=train,
    ...     param_grid={"beta_sd": [1, 5, 10, 20]},
    ...     fit_kwargs={"method": "mapx", "scaler": "minmax"},
    ...     metric_data=test,
    ...     horizon=365,
    ... )
    """
    fit_kwargs = fit_kwargs or {}
    keys = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))

    rows: list[dict] = []
    for combo in combos:
        kw = dict(zip(keys, combo))
        model = model_factory(**kw)
        model.fit(data, **fit_kwargs)
        row = dict(kw)

        if metric_data is not None:
            pred = model.predict(horizon=horizon, freq=freq)
            m = metrics(metric_data, pred, pool_type=pool_type)
            for col in m.columns:
                row[col] = m.iloc[0][col]

        rows.append(row)

    return pd.DataFrame(rows)
