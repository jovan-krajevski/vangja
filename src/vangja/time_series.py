"""Time series model classes for vangja.

This module provides the core time series modeling classes that support
additive and multiplicative composition of model components.

Classes
-------
TimeSeriesModel
    Base class for all time series model components.
AdditiveTimeSeries
    Combination of two components using addition.
MultiplicativeTimeSeries
    Combination of two components using y = left * (1 + right).
SimpleMultiplicativeTimeSeries
    Combination of two components using y = left * right.
CombinedTimeSeries
    Base class for combined time series models.
"""

import hashlib
import json
import os
import warnings
from pathlib import Path

import arviz as az
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pymc_extras as pmx
import xarray as xr

from vangja.types import (
    FreqStr,
    Method,
    NutsSampler,
    OptimizationMethod,
    PoolType,
    ScaleMode,
    Scaler,
    TScaleParams,
    YScaleParams,
)
from vangja.utils import get_group_definition

matplotlib.use("Agg")


def _covariance_summary(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Covariance, correlation and sd of a ``(n_draws, n_params)`` block.

    Uses the same estimator as ``pymc_extras.prior._mean_chol`` (``np.cov``
    with ``rowvar=False`` and the default N-1 normalisation), so the saved
    moments describe the multivariate-normal prior ``prior_from_idata``
    actually builds.  A one-column block yields 1x1 matrices.
    """
    matrix = np.atleast_2d(matrix)
    if matrix.shape[0] < 2:
        covariance = np.zeros((matrix.shape[1], matrix.shape[1]))
    else:
        covariance = np.atleast_2d(np.cov(matrix, rowvar=False))
    sd = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    denominator = np.outer(sd, sd)
    correlation = np.eye(covariance.shape[0])
    np.divide(covariance, denominator, out=correlation, where=denominator > 0)
    return covariance, correlation, sd


def _json_moment(value) -> float | list:
    """A moment array as a JSON scalar (0-d) or nested list (>=1-d)."""
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        return float(array)
    return array.tolist()


# ---------------------------------------------------------------------------
# Opt-in multi-start MAP (diagnostics; see
# fixed_case_studies/map_multistart/MULTISTART.md for the pre-registered
# design).  Start 0 is always the analytic initval dict exactly as a
# single-start fit passes it; starts 1..N-1 are a declared seeded
# perturbation of the same dict.  Every start is recorded in
# ``fit_info['map_multistart']`` and the delivered MAP point is the start
# with the lowest finite final objective (ties break to the lower index).
# ---------------------------------------------------------------------------

MAP_MULTISTART_SEED_STRIDE = 1_000_003
MAP_MULTISTART_SEED_MOD = 2**31 - 1
MAP_MULTISTART_ADD_SD = 0.1
# A transformed coordinate this far from zero is numerically saturated
# (exp(30) ~ 1e13, exp(-30) ~ 1e-13): a boundary/invalid-estimate indicator,
# not a formal KKT boundary test.
MAP_MULTISTART_BOUNDARY_ABS = 30.0


def map_start_seed(base_seed: int, start_index: int) -> int:
    """Deterministic seed for MAP start ``start_index``.

    Start 0 uses the fit seed itself (so a single-start fit and the first
    start of a multi-start fit pass the identical ``random_seed`` to the
    optimizer); later starts use ``base_seed + 1000003 * k`` modulo
    ``2**31 - 1``.  Recorded per start in ``fit_info['map_multistart']``.
    """
    return int(
        (int(base_seed) + MAP_MULTISTART_SEED_STRIDE * int(start_index))
        % MAP_MULTISTART_SEED_MOD
    )


def _named_initvals(initvals: dict) -> dict:
    """Copy an initval dict keyed by PyMC variable *name*.

    ``get_initval`` may return free-RV objects (and components may already use
    string names).  Normalising to names gives every MAP start the same
    coordinate space and makes the initval digest independent of object
    identity.  ``pymc.find_MAP`` accepts these name-keyed overrides directly.
    """
    out: dict = {}
    for key, value in initvals.items():
        array = np.asarray(value, dtype=float)
        out[_initval_key_name(key)] = float(array) if array.ndim == 0 else array
    return out


def _default_initvals(model: pm.Model) -> dict:
    """Name-keyed initial point of every free RV (transformed value space).

    Diagnostic helper: ``model.initial_point()`` in PyMC's transformed value
    space (for example ``sigma_log__``).  Multi-start perturbed starts are
    built from the analytic :func:`_named_initvals` point instead, in the
    same coordinate space as start 0.
    """
    point = model.initial_point()
    names = {var.name for var in model.continuous_value_vars}
    out: dict = {}
    for name, value in point.items():
        if name not in names:
            continue
        array = np.asarray(value, dtype=float)
        out[name] = float(array) if array.ndim == 0 else array
    return out


def perturb_map_initvals(initvals: dict, seed: int) -> dict:
    """Declared seeded perturbation of a name-keyed analytic initval point.

    Every entry receives additive ``Normal(0, 0.1)`` jitter in the same
    primitive coordinate space as the start-0 analytic initvals.  The dict
    keys are preserved (starts 1..N are passed name-keyed).
    """
    rng = np.random.default_rng(int(seed))
    out: dict = {}
    for key, value in initvals.items():
        arr = np.asarray(value, dtype=float)
        new = arr + rng.normal(0.0, MAP_MULTISTART_ADD_SD, size=arr.shape)
        out[key] = float(new) if arr.ndim == 0 else new
    return out


def _initval_key_name(key) -> str:
    """Stable name for an initval key (PyMC variables or plain strings)."""
    name = getattr(key, "name", None)
    return str(name) if name is not None else str(key)


def map_parameter_vector(approx: dict) -> np.ndarray:
    """Canonical float64 parameter vector of a MAP point.

    Variables are sorted by name and each is flattened in C order before
    concatenation.  This is the order behind every per-start ``x_digest`` and
    the across-start distances in the diagnostics stage, so two points can be
    compared without relying on the posterior's storage order.
    """
    keys = sorted(approx)
    if not keys:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(
        [np.asarray(approx[k], dtype=np.float64).ravel(order="C") for k in keys]
    )


def _sha256_vector(vector: np.ndarray) -> str:
    """SHA-256 of a float64 vector's little-endian bytes."""
    return hashlib.sha256(
        np.ascontiguousarray(vector, dtype="<f8").tobytes()
    ).hexdigest()


def _initval_digest(initvals: dict) -> str:
    """SHA-256 of the canonical JSON form of an initval dict."""
    items = []
    for key, value in initvals.items():
        array = np.asarray(value, dtype=float).ravel(order="C")
        items.append([_initval_key_name(key), array.tolist()])
    items.sort(key=lambda pair: pair[0])
    payload = json.dumps(items, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _initval_summary(initvals: dict) -> dict:
    """Small, JSON-serialisable summary of an initval dict."""
    blocks = [
        np.asarray(value, dtype=float).ravel(order="C") for value in initvals.values()
    ]
    values = np.concatenate(blocks) if blocks else np.zeros(0, dtype=float)
    if values.size == 0:
        return {"n_params": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n_params": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _map_diagnostics_from_result(map_result) -> dict | None:
    """The single-start ``map_diagnostics`` block for one optimizer result."""
    try:
        diag: dict = {}
        for key in map_result["optimizer_result"].data_vars:
            val = map_result["optimizer_result"][key]
            if val.ndim == 0:
                try:
                    diag[key] = float(val)
                except (TypeError, ValueError):
                    diag[key] = str(val.values)
            else:
                arr = np.asarray(val)
                diag[f"{key}_l2"] = float(np.linalg.norm(arr))
                diag[f"{key}_shape"] = list(arr.shape)
        return diag
    except Exception:  # noqa: BLE001
        # Diagnostics must never break a fit.
        return None


def _map_start_record(
    start_index: int,
    seed,
    initvals: dict,
    approx: dict,
    diag: dict | None,
    warnings_seen: list[str] | None = None,
    x_vector: np.ndarray | None = None,
    initval_origin: str = "analytic_dict",
) -> dict:
    """One serialisable per-start record for ``fit_info['map_multistart']``.

    ``x_digest`` is taken over the canonical (untransformed) posterior vector;
    ``n_at_transform_boundary`` is taken over the optimizer's transformed
    coordinates when available (``|x| >= 30``), because that is where the
    log/logit transforms saturate.
    """
    vector = map_parameter_vector(approx)
    diag = diag or {}
    if x_vector is None:
        n_at_boundary = None
    else:
        x_flat = np.asarray(x_vector, dtype=float).ravel(order="C")
        n_at_boundary = int(np.sum(np.abs(x_flat) >= MAP_MULTISTART_BOUNDARY_ABS))
    return {
        "start_index": int(start_index),
        "seed": None if seed is None else int(seed),
        "initval_origin": str(initval_origin),
        "initval_digest": _initval_digest(initvals),
        "initval_summary": _initval_summary(initvals),
        "status": diag.get("status"),
        "success": diag.get("success"),
        "fun": diag.get("fun"),
        "jac_l2": diag.get("jac_l2"),
        "nit": diag.get("nit"),
        "nfev": diag.get("nfev"),
        "njev": diag.get("njev"),
        "message": diag.get("message"),
        "x_l2": diag.get("x_l2"),
        "x_shape": diag.get("x_shape"),
        "n_params": int(vector.size),
        "x_digest": _sha256_vector(vector),
        "x_abs_max": float(np.max(np.abs(vector))) if vector.size else 0.0,
        "n_at_transform_boundary": n_at_boundary,
        "x_has_nonfinite": bool(not np.all(np.isfinite(vector))),
        "warnings": list(warnings_seen or [])[:20],
    }


def _drop_dense_hess_inv(result):
    """Drop L-BFGS-B's low-rank inverse-Hessian from a MAP OptimizeResult.

    Legacy compatibility helper retained for callers/tests that built MAP
    results through older pymc-extras versions, which materialized an n-by-n
    ``LinearOperator`` as a dense matrix.  Current ``pymc.find_MAP`` (6.5+)
    already serializes the L-BFGS inverse Hessian as compact ``hess_inv_sk`` /
    ``hess_inv_yk`` vector pairs; applying this helper is therefore harmless
    and changes no MAP point.
    """
    from scipy.sparse.linalg import LinearOperator

    if isinstance(result.get("hess_inv"), LinearOperator):
        result["hess_inv"] = None
    return result


def _pointwise_log_likelihood(ll_group):
    """Return a ``(n_draws, n_obs)`` pointwise log-likelihood matrix.

    Supports a single or multiple ``log_likelihood`` data variables.  The
    observation dimension(s) are every dimension other than ``chain`` /
    ``draw``; sample dimensions are flattened and, if a log-likelihood group
    has several variables (for example independent observation blocks), their
    pointwise values are summed observation-by-observation.
    """
    data_vars = list(ll_group.data_vars)
    if not data_vars:
        raise ValueError(
            "WAIC requires the log_likelihood group; "
            "call model.compute_log_likelihood() first."
        )
    blocks: list[np.ndarray] = []
    for name in data_vars:
        da = ll_group[name]
        dims = list(da.dims)
        sample_dims = [d for d in dims if d in ("chain", "draw")]
        obs_dims = [d for d in dims if d not in sample_dims]
        if not obs_dims:
            raise ValueError(
                f"log_likelihood variable {name!r} has no observation dimension"
            )
        ordered = da.transpose(*(sample_dims + obs_dims))
        values = np.asarray(ordered.values, dtype=float)
        n_sample = (
            int(np.prod([da.sizes[d] for d in sample_dims])) if sample_dims else 1
        )
        blocks.append(values.reshape(n_sample, -1))
    first_shape = blocks[0].shape
    if any(block.shape != first_shape for block in blocks[1:]):
        raise ValueError(
            "log_likelihood data variables have incompatible sample/observation "
            f"shapes: {[block.shape for block in blocks]}"
        )
    return np.sum(blocks, axis=0)


class _ConstantPosteriorEntry:
    """Single deterministic posterior draw shaped like a trace entry."""

    def __init__(self, value: np.ndarray):
        self._value = np.asarray(value, dtype=float)

    def to_numpy(self) -> np.ndarray:
        return self._value.reshape((1, 1) + self._value.shape)

    @property
    def values(self) -> np.ndarray:
        return self.to_numpy()


class _PointPosteriorTrace:
    """Trace-like object carrying one exact variational mean per variable.

    Components' ``_predict_mcmc`` implementations index ``trace["posterior"]``
    and average over the chain and draw axes.  A single draw holding the exact
    variational posterior mean gives point predictions without Monte Carlo
    sampling noise while leaving the fitted posterior trace (used for
    uncertainty and diagnostics) untouched.
    """

    def __init__(self, posterior: dict[str, np.ndarray]):
        self.posterior = {
            name: _ConstantPosteriorEntry(value) for name, value in posterior.items()
        }

    def __getitem__(self, key: str) -> dict:
        if key != "posterior":
            raise KeyError(key)
        return self.posterior


def _variational_posterior_means(approx, model) -> dict[str, np.ndarray] | None:
    """Exact posterior means of free RVs under a Gaussian VI approximation.

    The variational posterior is Gaussian in unconstrained space (mean-field
    has a diagonal covariance; full-rank has ``L L^T``).  Averaging a finite
    number of ``approx.sample`` draws as a point estimate adds avoidable
    ``O(samples**-0.5)`` Monte Carlo noise, which is amplified over forecast
    horizons when trend/seasonality parameters are extrapolated.  Compute each
    RV's constrained-space mean directly from the variational parameters:
    identity for untransformed RVs and deterministic Gauss-Hermite quadrature
    of the model's transformed value graph for constrained RVs (e.g.
    log-normal ``sigma``, logit Beta/Uniform constants).  Returns ``None`` for
    non-Gaussian approximations so callers can fall back to the trace mean.
    """
    groups = getattr(approx, "groups", None)
    if not groups:
        return None
    try:
        import pytensor

        rv_by_value_name = {model.rvs_to_values[rv].name: rv for rv in model.free_RVs}
        nodes, weights = np.polynomial.hermite.hermgauss(32)
        weights = weights / np.sqrt(np.pi)
        means: dict[str, np.ndarray] = {}
        for group in groups:
            params = getattr(group, "params_dict", None)
            if not params or "mu" not in params:
                return None
            mean_fn = pytensor.function([], [group.mean, group.std])
            mu, std = mean_fn()
            mu = np.asarray(mu, dtype=float).ravel()
            std = np.asarray(std, dtype=float).ravel()
            for value_name, info in group.ordering.items():
                rv = rv_by_value_name.get(value_name)
                if rv is None:
                    continue
                slice_ = info[1]
                value_var = model.rvs_to_values[rv]
                rv_shape = tuple(value_var.type.shape)
                if any(dim is None for dim in rv_shape):
                    size = slice_.stop - slice_.start
                    rv_shape = (int(size),) if size != 1 else ()
                mu_block = np.asarray(mu[slice_], dtype=float).reshape(rv_shape)
                std_block = np.asarray(std[slice_], dtype=float).reshape(rv_shape)
                if model.rvs_to_transforms.get(rv) is None:
                    means[rv.name] = mu_block
                    continue
                expr = model.replace_rvs_by_values([rv])[0]
                constrained_fn = pytensor.function([value_var], expr)
                total = np.zeros(rv_shape, dtype=float)
                for node, weight in zip(nodes, weights):
                    point = mu_block + np.sqrt(2.0) * std_block * node
                    total = total + weight * np.asarray(
                        constrained_fn(point), dtype=float
                    ).reshape(rv_shape)
                means[rv.name] = total
    except Exception:  # noqa: BLE001 - fall back to trace mean on unknown VI families
        return None
    return means


def _variational_point_trace(approx, model, trace):
    """Build a point-prediction trace for a VI fit, or ``None`` on fallback."""
    if trace is None:
        return None
    exact_means = _variational_posterior_means(approx, model)
    if exact_means is None:
        return None
    posterior: dict[str, np.ndarray] = {}
    for name in trace.posterior.data_vars:
        if name in exact_means:
            posterior[name] = exact_means[name]
        else:
            values = np.asarray(trace.posterior[name].to_numpy(), dtype=float)
            posterior[name] = values.mean(axis=(0, 1))
    return _PointPosteriorTrace(posterior)


# Project thresholds (see .pi/skills/bayesian-workflow/references/thresholds.md).
R_HAT_LIMIT = 1.01
ESS_BULK_LIMIT = 400
# Short-horizon residual persistence: rolling-origin diagnostics show that the
# residual autocorrelation of Prophet-like models is negligible or non-positive
# beyond a few median-cadence steps, and longer extrapolations degrade error.
_MAP_AR1_MAX_PERSISTENCE_STEPS = 3


def _mcmc_diagnostics(trace: az.InferenceData) -> dict:
    """Summarise MCMC convergence for the fit manifest (review WS-S-007).

    The re-audit found that no case-study run stored R-hat, ESS, divergences,
    tree depth or BFMI.  ``fit_info`` carries a small, JSON-serialisable
    summary for every MCMC fit, so the study manifest can carry it.  The
    full per-parameter table remains available from
    :meth:`TimeSeriesModel.convergence_summary`.

    The aggregation follows the project's own gates: max-over-parameters of
    rank-normalised split R-hat, min-over-parameters of bulk/tail ESS, the
    count of parameters above/below the R-hat/ESS thresholds, divergences,
    the observed tree depth and the count of max-depth hits, and ArviZ's
    per-chain E-BFMI (``az.bfmi``).  A one-chain trace has no defined split
    R-hat; the value is reported as ``None`` and ``rhat_defined`` is False.
    """
    summary = az.summary(trace)
    out: dict = {
        "n_chains": int(trace.posterior.sizes["chain"]),
        "n_draws": int(trace.posterior.sizes["draw"]),
        "n_params": len(summary),
        "rhat_defined": False,
        "max_r_hat": None,
        "min_ess_bulk": None,
        "min_ess_tail": None,
        "n_params_r_hat_above_1.01": None,
        "n_params_ess_bulk_below_400": None,
        "n_divergences": None,
        "max_tree_depth": None,
        "n_max_tree_depth_hits": None,
        "min_bfmi": None,
    }
    for source, target in (
        ("r_hat", "max_r_hat"),
        ("ess_bulk", "min_ess_bulk"),
        ("ess_tail", "min_ess_tail"),
    ):
        if source in summary:
            values = summary[source].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size:
                out[target] = (
                    float(finite.max())
                    if target == "max_r_hat"
                    else float(finite.min())
                )
                if target == "max_r_hat":
                    out["rhat_defined"] = True
                    out["n_params_r_hat_above_1.01"] = int((finite > R_HAT_LIMIT).sum())
                elif target == "min_ess_bulk":
                    out["n_params_ess_bulk_below_400"] = int(
                        (finite < ESS_BULK_LIMIT).sum()
                    )
    if "sample_stats" in trace:
        stats = trace.sample_stats
        if "diverging" in stats:
            out["n_divergences"] = int(np.asarray(stats["diverging"]).sum())
        for depth_key in ("tree_depth", "depth"):
            if depth_key in stats:
                out["max_tree_depth"] = int(np.asarray(stats[depth_key]).max())
                break
        if "maxdepth_reached" in stats:
            out["n_max_tree_depth_hits"] = int(
                np.asarray(stats["maxdepth_reached"]).sum()
            )
        if "energy" in stats:
            bfmi = np.asarray(az.bfmi(trace)["energy"].values, dtype=float)
            finite = bfmi[np.isfinite(bfmi)]
            if finite.size:
                out["min_bfmi"] = float(finite.min())
    return out


class TimeSeriesModel:
    """Base class for time series model components.

    This class provides the foundation for building time series models in vangja.
    It handles data preprocessing, scaling, model fitting, and prediction. Model
    components can be combined using arithmetic operators (+, *, **) to create
    complex models.

    Attributes
    ----------
    data : pd.DataFrame
        The processed training data after fitting.
    y_scale_params : YScaleParams | dict[int, YScaleParams]
        Scaling parameters for the target variable y. Either a single dict for
        complete scaling or a dict of dicts for individual scaling.
    t_scale_params : TScaleParams
        Scaling parameters for the time variable t.
    group : np.ndarray
        Array of group codes for each data point.
    n_groups : int
        Number of unique groups/series in the data.
    groups_ : dict[int, str]
        Mapping from group codes to series names.
    model : pm.Model
        The PyMC model after fitting.
    model_idxs : dict[str, int]
        Counter for component indices by type.
    samples : int
        Number of posterior samples (for MCMC/VI methods).
    method : Method
        The inference method used for fitting.
    initvals : dict[str, float]
        Initial values for model parameters.
    map_approx : dict[str, np.ndarray] | None
        MAP parameter estimates (if using MAP inference).
    trace : az.InferenceData | None
        Posterior samples (if using MCMC/VI inference).

    Examples
    --------
    >>> from vangja import LinearTrend, FourierSeasonality
    >>> # Create an additive model
    >>> model = LinearTrend() + FourierSeasonality(period=365.25, series_order=10)
    >>> model.fit(data)
    >>> predictions = model.predict(horizon=30)

    >>> # Create a multiplicative model
    >>> model = LinearTrend() ** FourierSeasonality(period=7, series_order=3)
    >>> model.fit(data)

    Notes
    -----
    Subclasses should implement:
    - `definition`: Add parameters to the PyMC model
    - `_get_initval`: Provide initial values for parameters
    - `_predict_map`: Predict using MAP estimates
    - `_predict_mcmc`: Predict using MCMC samples
    - `_plot`: Plot the component's contribution
    """

    data: pd.DataFrame
    y_scale_params: YScaleParams | dict[int, YScaleParams]
    t_scale_params: TScaleParams

    group: np.ndarray
    n_groups: int
    groups_: dict[int, str]

    model: pm.Model
    model_idxs: dict[str, int]
    samples: int
    method: Method
    initvals: dict[str, float]
    map_approx: dict[str, np.ndarray] | None
    trace: az.InferenceData | None

    _predict_columns: dict[str, np.ndarray]

    def _get_leaf_components(self) -> list["TimeSeriesModel"]:
        """Return leaf components of the model tree.

        For a leaf component, returns itself. Combined models override
        this to recursively collect from children.

        Returns
        -------
        list[TimeSeriesModel]
            List of leaf components.
        """
        return [self]

    def _collect_predict_columns(self) -> dict[str, np.ndarray]:
        """Collect all pending prediction columns from leaf components.

        Gathers ``_predict_columns`` dicts stored by each leaf component
        during ``_predict_map`` / ``_predict_mcmc`` and merges them.

        Returns
        -------
        dict[str, np.ndarray]
            Merged mapping of column names to value arrays.
        """
        all_cols: dict[str, np.ndarray] = {}
        for leaf in self._get_leaf_components():
            all_cols.update(getattr(leaf, "_predict_columns", {}))
        return all_cols

    def _get_scale_params(
        self, series: pd.DataFrame, scaler: Scaler, t_scale_params: TScaleParams | None
    ) -> tuple[TScaleParams, YScaleParams]:
        return (
            (
                t_scale_params
                if t_scale_params is not None
                else {
                    "ds_min": series["ds"].min(),
                    "ds_max": series["ds"].max(),
                }
            ),
            {
                "scaler": scaler,
                "y_min": 0 if scaler == "maxabs" else series["y"].min(),
                "y_max": (
                    series["y"].abs().max() if scaler == "maxabs" else series["y"].max()
                ),
            },
        )

    @staticmethod
    def _validate_y_scale(
        y_params: YScaleParams, group_name: str | None = None
    ) -> None:
        """Validate that a target scaling denominator is usable and finite."""
        label = f" for series {group_name!r}" if group_name is not None else ""
        y_min = float(y_params["y_min"])
        y_max = float(y_params["y_max"])
        if not (np.isfinite(y_min) and np.isfinite(y_max)):
            raise ValueError(f"Non-finite y scaling parameters{label}")
        scaler = y_params["scaler"]
        if scaler == "maxabs":
            if not y_max > 0:
                raise ValueError(
                    f"maxabs scaling requires at least one nonzero y value{label}; "
                    f"got max(abs(y))={y_max}"
                )
        elif not y_max > y_min:
            raise ValueError(
                f"minmax scaling requires non-constant y values{label}; "
                f"got y_min={y_min}, y_max={y_max}"
            )

    def _process_data(
        self,
        data: pd.DataFrame,
        scaler: Scaler,
        scale_mode: ScaleMode,
        t_scale_params: TScaleParams | None,
    ) -> None:
        """Converts dataframe to correct format and scale dates and values.

        Parameters
        ----------
        data : pd.DataFrame
            A pandas dataframe that must at least have columns ds (predictor) and
            y (target). Column series (name of time series) is optional.
        scaler: Scaler
            Whether to use maxabs or minmax scaling of the y (target).
        scale_mode: ScaleMode
            Whether to scale each series individually or together.
        t_scale_params: TScaleParams | None
            Whether to override scale parameters for ds (predictor).
        """
        if scaler not in ("maxabs", "minmax"):
            raise ValueError(
                f"Unsupported scaler {scaler!r}; choose 'maxabs' or 'minmax'"
            )
        if scale_mode not in ("complete", "individual"):
            raise ValueError(
                f"Unsupported scale_mode {scale_mode!r}; choose 'complete' or 'individual'"
            )
        missing_cols = {"ds", "y"} - set(data.columns)
        if missing_cols:
            raise ValueError(
                f"Data must contain columns {sorted(missing_cols)}; got {list(data.columns)}"
            )

        raw_n = len(data)
        subset = ["ds", "y"] + (["series"] if "series" in data.columns else [])
        df = data.reset_index(drop=True).dropna(subset=subset).copy()
        self.n_dropped_rows = int(raw_n - len(df))
        if df.empty:
            raise ValueError(
                "No valid rows remain after dropping missing ds/y/series values"
            )

        df["ds"] = pd.to_datetime(df["ds"])
        if "y" not in df.columns:
            raise ValueError("Data must contain a 'y' column")
        try:
            df["y"] = df["y"].astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Column 'y' must be numeric") from exc
        if "series" not in df.columns:
            df["series"] = "series"
        df["t"] = 0.0

        df = df.sort_values("ds").reset_index(drop=True)
        self.data = df

        self.group, self.n_groups, self.groups_ = get_group_definition(
            self.data, "partial"
        )

        self.t_scale_params, _ = self._get_scale_params(
            self.data, scaler, t_scale_params
        )
        ds_min = pd.Timestamp(self.t_scale_params["ds_min"])
        ds_max = pd.Timestamp(self.t_scale_params["ds_max"])
        if not (ds_max > ds_min):
            raise ValueError(
                "Time scaling requires at least two distinct timestamps; "
                f"got ds_min={ds_min!r}, ds_max={ds_max!r}"
            )

        if scale_mode == "individual":
            self.y_scale_params = {}
            for group_code, group_name in self.groups_.items():
                group_mask = self.data["series"] == group_name
                _, y_params = self._get_scale_params(
                    self.data[group_mask], scaler, self.t_scale_params
                )
                self._validate_y_scale(y_params, str(group_name))
                self.data.loc[group_mask, "t"] = (
                    self.data.loc[group_mask, "ds"] - ds_min
                ) / (ds_max - ds_min)
                self.data.loc[group_mask, "y"] = (
                    self.data.loc[group_mask, "y"] - y_params["y_min"]
                ) / (y_params["y_max"] - y_params["y_min"])
                self.y_scale_params[group_code] = y_params
            return

        _, y_params = self._get_scale_params(self.data, scaler, self.t_scale_params)
        self._validate_y_scale(y_params)
        self.y_scale_params = y_params
        self.data["t"] = (self.data["ds"] - ds_min) / (ds_max - ds_min)
        self.data["y"] = (self.data["y"] - y_params["y_min"]) / (
            y_params["y_max"] - y_params["y_min"]
        )

    def _get_model_initvals(self) -> dict[str, float]:
        """Calculate initvals based on data."""
        initvals: dict[str, float] = {"sigma": 1.0}
        for key in sorted(self.groups_):
            series: pd.DataFrame = self.data[self.group == key].sort_values("ds")
            y0 = float(series["y"].iloc[0])
            y1 = float(series["y"].iloc[-1])
            t0 = float(series["t"].iloc[0])
            t1 = float(series["t"].iloc[-1])
            T = t1 - t0
            if not np.isfinite(T) or abs(T) <= 1e-12:
                slope = 0.0
                intercept = y0
            else:
                slope = (y1 - y0) / T
                intercept = y0 - slope * t0
                if not (np.isfinite(slope) and np.isfinite(intercept)):
                    slope = 0.0
                    intercept = y0
            initvals[f"slope_{key}"] = float(slope)
            initvals[f"intercept_{key}"] = float(intercept)

        return initvals

    def get_initval(self, initvals: dict[str, float], model: pm.Model) -> dict:
        """Get the initval of the standard deviation of the Normal prior of y (target).

        Parameters
        ----------
        initvals: dict[str, float]
            Calculated initvals based on data.
        model: pm.Model
            The model for which the initvals will be set.
        """
        sigma_var = model.named_vars["sigma"]
        sigma_val = initvals.get("sigma", 1)

        sigma_initvals = {}
        # Only set initvals for sigma if it's a free RV (skip Deterministic
        # sigma from partial pooling, which is determined by its parents)
        if sigma_var in model.free_RVs:
            # For individual pooling, sigma has shape (n_groups,) — broadcast
            # scalar initval to match the variable shape
            if sigma_var.type.ndim > 0:
                sigma_initvals[sigma_var] = np.ones(self.n_groups) * sigma_val
            else:
                sigma_initvals[sigma_var] = sigma_val

        return {
            **sigma_initvals,
            **self._get_initval(initvals, model),
        }

    def fit(
        self,
        data: pd.DataFrame,
        scaler: Scaler = "maxabs",
        scale_mode: ScaleMode = "complete",
        t_scale_params: TScaleParams | None = None,
        sigma_sd: float = 0.5,
        sigma_pool_type: PoolType = "complete",
        sigma_shrinkage_strength: float = 1,
        method: Method = "mapx",
        optimization_method: OptimizationMethod = "L-BFGS-B",
        maxiter: int = 10000,
        map_starts: int = 1,
        n: int = 10000,
        samples: int = 1000,
        tune: int = 1000,
        chains: int = 4,
        cores: int = 4,
        nuts_sampler: NutsSampler = "pymc",
        progressbar: bool = True,
        idata: az.InferenceData | None = None,
        random_seed: int | np.random.Generator | None = None,
        target_accept: float | None = None,
        include_source_in_target: bool = False,
        source_data: pd.DataFrame | None = None,
    ):
        """
        Create and fit the model to the data.

        Parameters
        ----------
        data : pd.DataFrame
            A pandas dataframe that must at least have columns ds (predictor), y
            (target) and series (name of time series).
        scaler: Scaler
            Whether to use maxabs or minmax scaling of the y (target).
        scale_mode: ScaleMode
            Whether to scale each series individually or together.
        t_scale_params: TScaleParams | None
            Whether to override scale parameters for ds (predictor).
        sigma_sd: float
            The standard deviation of the Normal prior of y (target).
        sigma_pool_type: PoolType
            Type of pooling for the sigma parameter that is performed when sampling.
        sigma_shrinkage_strength: float
            Shrinkage between groups for the hierarchical modeling.
        method: Method
            The Bayesian inference method to be used. Either a point estimate MAP), a
            VI method (advi etc.) or full Bayesian sampling (MCMC).
        optimization_method: OptimizationMethod
            The optimization method to be used for MAP inference. See
            scipy.optimize.minimize documentation for details.
        maxiter: int
            The maximum number of iterations for the L-BFGS-B optimization algorithm
            when using MAP inference.
        map_starts: int
            Number of MAP starts for ``method="mapx"`` (default 1).  ``1`` keeps
            the historical single-start behaviour: the analytic data-derived
            initvals, the caller's ``random_seed``, and a
            ``fit_info["map_diagnostics"]`` block; no ``map_multistart`` key is
            added.  ``N > 1`` runs ``N`` deterministic starts: start 0 uses the
            name-keyed analytic initvals and the fit seed; starts 1..N-1 use a
            seeded ``Normal(0, 0.1)`` perturbation of that same analytic point
            (see ``fixed_case_studies/map_multistart/MULTISTART.md``).  Every
            start is recorded in ``fit_info["map_multistart"]``; the delivered
            MAP point is the start with the lowest finite final objective (ties
            to the lower index) and ``fit_info["map_diagnostics"]`` describes
            it.  The per-start posterior points stay in
            ``self.map_starts_approx`` for diagnostics; the best point is
            ``self.map_approx``.  ``N > 1`` requires an integer ``random_seed``
            and ``method="mapx"``.
        n: int
            The number of iterations to be used for the VI methods.
        samples: int
            Denotes the number of samples to be drawn from the posterior for MCMC and
            VI methods.
        tune: int
            The number of tuning steps for MCMC methods. These samples are discarded
            and not included in the trace. Only applicable to the MCMC methods.
        chains: int
            Denotes the number of independent chains drawn from the posterior. Only
            applicable to the MCMC methods.
        nuts_sampler: NutsSampler
            The sampler for the NUTS method.
        progressbar: bool
            Whether to show a progressbar while fitting the model.
        idata: az.InferenceData | None
            Sample from a posterior. If it is not None, Vangja will use this to set the
            parameters' priors in the model. If idata is not None, each component from
            the model should specify how idata should be used to set its parameters'
            priors.
        random_seed: int | np.random.Generator | None
            Seed (or generator) for all stochastic inference steps:
            variational inference, MAP initialization, MCMC sampling,
            posterior/prior predictive sampling, and the MCMC uncertainty
            sub-sampling in :meth:`predict_uncertainty`.  A
            ``np.random.Generator`` is resolved once to a concrete integer seed
            recorded in ``fit_info["random_seed"]`` and used consistently for
            the whole fit. Passing the same seed reproduces the same fit to
            numerical tolerance.
        target_accept: float | None
            Target acceptance rate for NUTS (e.g. 0.9). Only used when
            ``method="nuts"``; forwarded to the NUTS sampler through
            ``nuts={"target_accept": ...}``. ``None`` keeps the backend default.
        include_source_in_target: bool
            If True and ``source_data`` is provided, the source series is
            appended to the training data as an additional group (named
            ``"source"``) before scaling and fitting. This turns transfer
            learning into a hierarchical co-learning ablation arm. Only
            meaningful with ``pool_type="partial"`` components, since with
            individual pooling the source group does not share parameters
            with the targets.
        source_data: pd.DataFrame | None
            Long context series used for the transfer (columns ``ds``,
            ``y``). Required when ``include_source_in_target=True``.
        """
        if include_source_in_target:
            if source_data is None:
                raise ValueError(
                    "include_source_in_target=True requires source_data "
                    "(the long context series with columns 'ds' and 'y')."
                )
            if not {"ds", "y"}.issubset(source_data.columns):
                raise ValueError(
                    "source_data must contain columns 'ds' and 'y'; got "
                    f"{list(source_data.columns)}"
                )
            if (
                "series" in data.columns
                and (data["series"].astype(str) == "source").any()
            ):
                raise ValueError(
                    "include_source_in_target=True reserves the series name "
                    "'source', which is already present in the target data"
                )
            source_df = source_data[["ds", "y"]].dropna().copy()
            source_df["series"] = "source"
            # Append the source series before data processing so it shares
            # the target model's scaling, time index and group definitions.
            if "series" in data.columns:
                data = pd.concat(
                    [data[["ds", "y", "series"]], source_df], ignore_index=True
                )
            else:
                target_df = data[["ds", "y"]].copy()
                target_df["series"] = "series"
                data = pd.concat([target_df, source_df], ignore_index=True)

        if sigma_pool_type not in ("complete", "partial", "individual"):
            raise ValueError(
                f"Unsupported sigma_pool_type {sigma_pool_type!r}; choose "
                "'complete', 'partial' or 'individual'"
            )

        self._process_data(data, scaler, scale_mode, t_scale_params)
        # Explicit co-learning provenance for components: source_data was
        # appended as the reserved group ``source`` when this flag is true.
        self.data.attrs["include_source_in_target"] = bool(include_source_in_target)

        supported_samplers = ("pymc", "nutpie", "numpyro")
        if nuts_sampler not in supported_samplers:
            raise ValueError(
                f"Unsupported nuts_sampler {nuts_sampler!r}; choose one of "
                f"{supported_samplers}. The 'blackjax' backend is not supported "
                "by vangja: use 'nutpie' on CPU or 'numpyro' for a GPU run."
            )
        if target_accept is not None and not (0 < target_accept < 1):
            raise ValueError("target_accept must be in (0, 1)")
        if isinstance(map_starts, bool) or not isinstance(
            map_starts, (int, np.integer)
        ):
            raise TypeError("map_starts must be an integer >= 1")
        map_starts = int(map_starts)
        if map_starts < 1:
            raise ValueError("map_starts must be >= 1")
        if map_starts > 1 and method != "mapx":
            raise ValueError(
                "map_starts > 1 is only supported for method='mapx'; got "
                f"method={method!r}"
            )

        if isinstance(random_seed, np.random.Generator):
            resolved_seed: int | None = int(random_seed.integers(0, 2**31 - 1))
        elif isinstance(random_seed, np.integer):
            resolved_seed = int(random_seed)
        else:
            resolved_seed = random_seed

        self.random_seed = resolved_seed
        self.target_accept = target_accept
        self.fit_info: dict = {
            "method": method,
            "random_seed": resolved_seed,
            "target_accept": target_accept,
            "include_source_in_target": include_source_in_target,
            "scaler": scaler,
            "scale_mode": scale_mode,
            "t_scale_params": {
                "ds_min": pd.Timestamp(self.t_scale_params["ds_min"]).isoformat(),
                "ds_max": pd.Timestamp(self.t_scale_params["ds_max"]).isoformat(),
            },
            "optimization_method": optimization_method,
            "maxiter": int(maxiter),
            "n": int(n),
            "samples": int(samples),
            "tune": int(tune),
            "chains": int(chains),
            "cores": int(cores),
            "nuts_sampler": nuts_sampler,
            "sigma_sd": float(sigma_sd),
            "sigma_pool_type": sigma_pool_type,
            "sigma_shrinkage_strength": float(sigma_shrinkage_strength),
            "n_dropped_rows": int(getattr(self, "n_dropped_rows", 0)),
        }
        try:
            import importlib.metadata as _im
            from datetime import UTC as _UTC
            from datetime import datetime as _dt

            for _pkg in ("vangja", "pymc", "arviz", "numpy", "pandas", "pytensor"):
                try:
                    self.fit_info[f"{_pkg}_version"] = _im.version(_pkg)
                except _im.PackageNotFoundError:
                    self.fit_info[f"{_pkg}_version"] = None
            self.fit_info["fit_started_at"] = _dt.now(_UTC).isoformat()
        except Exception:  # noqa: BLE001, S110  # pragma: no cover
            pass

        self.model = pm.Model()
        self.model_idxs = {}
        self.samples = samples
        self.method = method
        # The mapping/moment summary of the transferred prior actually built
        # from ``idata`` (PROTOCOL §8/§11); ``None`` when no transfer ran.
        self.transfer_prior_info = None
        # The marginal (parametric mean/sd) transfer summary actually used;
        # ``None`` when no component uses a parametric transfer.
        self.transfer_marginal_info = None
        # Per-start MAP posterior points (``map_starts > 1`` only); each entry
        # has the same variable keys as ``self.map_approx``.
        self.map_starts_approx: list[dict] | None = None
        # Exact variational posterior means for VI point predictions; ``None``
        # for MAP/MCMC fits (which use map_approx/self.trace as before).
        self._point_trace = None

        with self.model:
            priors = None
            if idata is not None and self.needs_priors():
                priors, self.transfer_prior_info = self.transfer_prior(
                    idata, model=self.model
                )
            if idata is not None:
                marginal = self.marginal_transfer_prior(idata)
                if marginal["variables"]:
                    self.transfer_marginal_info = marginal

            mu = self.definition(self.model, self.data, self.model_idxs, priors, idata)
            if sigma_pool_type == "partial":
                sigma_sigma = pm.HalfCauchy(
                    "sigma_sigma", sigma_sd / sigma_shrinkage_strength
                )
                sigma_offset = pm.HalfNormal("sigma_offset", 1, shape=self.n_groups)
                sigma = pm.Deterministic("sigma", sigma_offset * sigma_sigma)
                _ = pm.Normal(
                    "obs", mu=mu, sigma=sigma[self.group], observed=self.data["y"]
                )
            elif sigma_pool_type == "individual":
                sigma = pm.HalfNormal("sigma", sigma_sd, shape=self.n_groups)
                _ = pm.Normal(
                    "obs", mu=mu, sigma=sigma[self.group], observed=self.data["y"]
                )
            else:
                sigma = pm.HalfNormal("sigma", sigma_sd)
                _ = pm.Normal("obs", mu=mu, sigma=sigma, observed=self.data["y"])

            self.map_approx = None
            self.trace = None

        self.initvals = self._get_model_initvals()
        initval_dict = self.get_initval(self.initvals, self.model)

        with self.model:
            if self.method == "mapx":
                # Vangja models are small enough that JAX's per-op GPU latency
                # dominates: benchmarked MAP is ~2-3x faster on CPU than on a
                # GTX 1650 (fixed_case_studies/DEVICE_BENCHMARK.md). Default to
                # CPU unless the caller explicitly asks for another platform.
                os.environ.setdefault("JAX_PLATFORMS", "cpu")
                named_start = _named_initvals(initval_dict)
                if map_starts == 1:
                    start_specs = [(named_start, resolved_seed, "analytic_dict")]
                else:
                    base_seed = resolved_seed
                    if base_seed is None:
                        raise ValueError(
                            "map_starts > 1 requires a non-None random_seed "
                            "so every start is reproducible"
                        )
                    start_specs = [
                        (
                            named_start,
                            base_seed,
                            "analytic_dict",
                        )
                    ]
                    for start_index in range(1, map_starts):
                        start_seed = map_start_seed(base_seed, start_index)
                        start_specs.append(
                            (
                                perturb_map_initvals(named_start, start_seed),
                                start_seed,
                                "analytic_point_perturbed",
                            )
                        )

                per_start_approx: list[dict] = []
                per_start_diag: list[dict | None] = []
                start_records: list[dict] = []
                best_index = None
                best_fun = None
                best_approx = None
                best_diag = None
                for start_index, (
                    start_initvals,
                    start_seed,
                    initval_origin,
                ) in enumerate(start_specs):
                    map_kwargs = {
                        "method": optimization_method,
                        "use_grad": True,
                        "initvals": start_initvals,
                        "progressbar": progressbar,
                        "random_seed": start_seed,
                        "backend": "jax",
                        "jitter": False,
                        "return_inferencedata": True,
                        "options": {"maxiter": maxiter},
                    }
                    if map_starts == 1:
                        # Exact historical path: no warning capture, so a
                        # caller's warning filters / -W error still see
                        # whatever find_MAP emits in a single-start fit.
                        map_result = pm.find_MAP(**map_kwargs)
                        caught = []
                    else:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            map_result = pm.find_MAP(**map_kwargs)
                    # Convert InferenceData to dict format for consistent access
                    approx = {
                        var: map_result.posterior[var].values.squeeze()
                        for var in map_result.posterior.data_vars
                    }
                    # Keep the raw optimizer result for MAP diagnostics
                    # (termination status, objective, gradient norm, ...).
                    diag = _map_diagnostics_from_result(map_result)
                    try:
                        x_vector = np.asarray(
                            map_result["optimizer_result"]["x"].values,
                            dtype=float,
                        ).ravel(order="C")
                    except (KeyError, TypeError, ValueError, AttributeError):
                        x_vector = None
                    start_records.append(
                        _map_start_record(
                            start_index,
                            start_seed,
                            start_initvals,
                            approx,
                            diag,
                            [f"{w.category.__name__}: {w.message}" for w in caught],
                            x_vector=x_vector,
                            initval_origin=initval_origin,
                        )
                    )
                    per_start_approx.append(approx)
                    per_start_diag.append(diag)
                    fun = (diag or {}).get("fun")
                    if (
                        fun is not None
                        and np.isfinite(fun)
                        and (best_fun is None or fun < best_fun)
                    ):
                        best_index = start_index
                        best_fun = fun
                        best_approx = approx
                        best_diag = diag
                if best_index is None:
                    if map_starts == 1:
                        # Historical single-start behaviour: deliver the one
                        # point even when the optimizer diagnostics are
                        # unavailable (they are recorded as None).
                        best_index = 0
                        best_approx = per_start_approx[0]
                        best_diag = per_start_diag[0]
                    else:
                        raise RuntimeError(
                            "every MAP start produced a non-finite final objective; "
                            "no MAP point can be delivered"
                        )
                self.map_approx = best_approx
                self.fit_info["map_diagnostics"] = best_diag
                if map_starts > 1:
                    self.map_starts_approx = per_start_approx
                    self.fit_info["map_multistart"] = start_records
                    self.fit_info["map_starts"] = map_starts
                    self.fit_info["map_selected_start"] = int(best_index)
            elif self.method == "map":
                map_result = pm.find_MAP(
                    initvals=_named_initvals(initval_dict),
                    method=optimization_method,
                    progressbar=progressbar,
                    random_seed=resolved_seed,
                    jitter=False,
                    return_inferencedata=True,
                    options={"maxiter": maxiter},
                )
                self.map_approx = {
                    var: map_result.posterior[var].values.squeeze()
                    for var in map_result.posterior.data_vars
                }
                self.fit_info["map_diagnostics"] = _map_diagnostics_from_result(
                    map_result
                )
            elif self.method in ["fullrank_advi", "advi", "svgd", "asvgd"]:
                approx = pm.fit(
                    n,
                    method=self.method,
                    start=initval_dict if self.method != "asvgd" else None,
                    random_seed=resolved_seed,
                    progressbar=progressbar,
                )
                self.trace = approx.sample(
                    draws=self.samples, random_seed=resolved_seed
                )
                self._point_trace = _variational_point_trace(
                    approx, self.model, self.trace
                )
            elif self.method in ["nuts", "metropolis", "demetropolisz"]:
                if self.method == "nuts":
                    # Use the backend NUTS sampler; never pass an explicit
                    # step alongside nuts_sampler (the step silently overrides
                    # the advertised backend).
                    sample_kwargs = {}
                    if target_accept is not None:
                        sample_kwargs["nuts"] = {"target_accept": target_accept}
                    self.trace = pm.sample(
                        self.samples,
                        tune=tune,
                        chains=chains,
                        cores=cores,
                        nuts_sampler=nuts_sampler,
                        initvals=initval_dict,
                        random_seed=resolved_seed,
                        progressbar=progressbar,
                        **sample_kwargs,
                    )
                else:
                    step = (
                        pm.Metropolis()
                        if self.method == "metropolis"
                        else pm.DEMetropolisZ()
                    )
                    self.trace = pm.sample(
                        self.samples,
                        tune=tune,
                        chains=chains,
                        cores=cores,
                        step=step,
                        initvals=initval_dict,
                        random_seed=resolved_seed,
                        progressbar=progressbar,
                    )
            else:
                raise NotImplementedError(
                    f"Method {self.method} is not supported at the moment!"
                )

        if (
            self.method in ("nuts", "metropolis", "demetropolisz")
            and self.trace is not None
        ):
            try:
                self.fit_info["mcmc_diagnostics"] = _mcmc_diagnostics(self.trace)
            except Exception as exc:  # noqa: BLE001  # diagnostics never break a fit
                self.fit_info["mcmc_diagnostics"] = {
                    "error": f"{type(exc).__name__}: {exc}"
                }
        return self.fit_info

    def _make_future_df(self, horizon: int, freq: FreqStr = "D"):
        """
        Create a dataframe for inference.

        Parameters
        ----------
        horizon: int
            The number of steps in the future that we are forecasting.
        freq: FreqStr
            The distance between the forecasting steps.
        """
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
            raise TypeError("horizon must be an integer >= 0")
        horizon = int(horizon)
        if horizon < 0:
            raise ValueError("horizon must be >= 0")
        ds_min = pd.Timestamp(self.t_scale_params["ds_min"])
        ds_max = pd.Timestamp(self.t_scale_params["ds_max"])
        try:
            offset = pd.tseries.frequencies.to_offset(freq)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Unsupported pandas frequency {freq!r}") from exc

        daily = getattr(offset, "freqstr", str(offset)).upper() in {"D", "1D"}
        if daily:
            # Preserve the full daily prediction calendar between ds_min and
            # ds_max so multi-series fixtures with disjoint histories can be
            # scored on dates that lie in a gap between series ranges (e.g.
            # Air Passengers test 1960 alongside Peyton Manning 2007-2015).
            try:
                hist = list(pd.date_range(ds_min, ds_max, freq=freq))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Unsupported pandas frequency {freq!r}") from exc
        elif hasattr(self, "data") and len(self.data):
            hist = list(pd.DatetimeIndex(pd.to_datetime(self.data["ds"]).unique()))
            hist = sorted(hist)
        else:
            try:
                hist = list(pd.date_range(ds_min, ds_max, freq=freq))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Unsupported pandas frequency {freq!r}") from exc
        if not hist or hist[0] != ds_min:
            hist.insert(0, ds_min)
        if hist[-1] != ds_max:
            hist.append(ds_max)
        future_dates = [ds_max + (i + 1) * offset for i in range(horizon)]
        all_dates = pd.DatetimeIndex(hist + future_dates)
        all_dates = all_dates.drop_duplicates().sort_values()
        future = pd.DataFrame({"ds": all_dates})
        future["t"] = (future["ds"] - ds_min) / (ds_max - ds_min)
        return future

    def _point_prediction_trace(self):
        """Trace used for point forecasts: exact VI mean, else posterior trace."""
        point_trace = getattr(self, "_point_trace", None)
        return point_trace if point_trace is not None else self.trace

    def predict(self, horizon: int, freq: FreqStr = "D"):
        """
        Perform out-of-sample inference.

        Parameters
        ----------
        horizon: int
            The number of steps in the future that we are forecasting.
        freq: FreqStr
            The distance between the forecasting steps.

        Returns
        -------
        pd.DataFrame
            Historical and future dates with the inverse-scaled total
            prediction(s) ``yhat_<group>`` in original target units.
            Component-specific columns (``ft_*``, ``lt_*``, ``fs_*``,
            ``uc_*``, ``nc_*``, ``bc_*``) are diagnostic contributions in the
            model's internal scaled space, consistently for every component
            type.
        """
        future = self._make_future_df(horizon, freq)
        forecasts = self._predict(
            future, self.method, self.map_approx, self._point_prediction_trace()
        )
        # TODO come up with a better way to check this
        is_individual = "scaler" not in self.y_scale_params

        # Collect component columns set during _predict. They stay in the
        # internal scaled space; only the folded yhat columns are inverse
        # scaled so component columns are comparable across component types
        # and valid for both additive and multiplicative compositions.
        new_cols = self._collect_predict_columns()
        forecasts = self._apply_map_residual_persistence_correction(forecasts, future)

        for group_code in range(forecasts.shape[0]):
            y_min, y_max = self._get_y_bounds(group_code, is_individual)
            scale = y_max - y_min
            new_cols[f"yhat_{group_code}"] = forecasts[group_code] * scale + y_min

        return pd.concat([future, pd.DataFrame(new_cols, index=future.index)], axis=1)

    def _forecast_group_masks(self, n_forecast_groups: int) -> dict[int, np.ndarray]:
        """Boolean row masks for each forecast group in ``self.data``."""
        n_rows = len(self.data)
        if n_forecast_groups == self.n_groups:
            return {g: self.group == g for g in range(n_forecast_groups)}
        if n_forecast_groups == 1:
            return {0: np.ones(n_rows, dtype=bool)}
        return {g: self.group == g for g in range(n_forecast_groups)}

    @staticmethod
    def _ar1_residual_persistence(
        residuals: np.ndarray,
    ) -> tuple[float, float] | None:
        """Positive AR(1) residual autocorrelation and last centered residual.

        MAP residuals are in the model's scaled target space.  A positive
        lag-1 autocorrelation ``rho`` means the training-end residual carries
        information about near-future residuals; ``rho`` is clamped to
        ``(0, 0.95]``.  The endpoint attenuation ``rho**2`` (the lag-1 variance
        share explained by the last residual) and the per-step AR(1) decay
        ``rho`` are applied in
        :meth:`_apply_map_residual_persistence_correction`.  Returns
        ``(rho, last)``, or ``None`` when residuals are too short, constant,
        or not positively autocorrelated.
        """
        r = np.asarray(residuals, dtype=float)
        r = r[np.isfinite(r)]
        if r.size < 3:
            return None
        centered = r - r.mean()
        denom = float(
            np.sqrt(
                np.dot(centered[:-1], centered[:-1])
                * np.dot(centered[1:], centered[1:])
            )
        )
        if not np.isfinite(denom) or denom <= 0.0:
            return None
        rho = float(np.dot(centered[:-1], centered[1:]) / denom)
        if not np.isfinite(rho) or rho <= 0.0:
            return None
        rho = min(rho, 0.95)
        return rho, float(centered[-1])

    @staticmethod
    def _training_step_days(dates) -> float:
        """Median positive spacing in days of a group's training dates."""
        series = pd.to_datetime(pd.Series(dates)).dropna().sort_values()
        diffs = series.diff().dt.total_seconds().to_numpy(dtype=float) / 86400.0
        diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
        if diffs.size == 0:
            return 1.0
        return float(np.median(diffs))

    def _apply_map_residual_persistence_correction(
        self, forecasts: np.ndarray, future: pd.DataFrame
    ) -> np.ndarray:
        """Add MAP AR(1) residual-persistence correction to future rows.

        For MAP/MAPX fits, in-sample residuals can be positively
        autocorrelated (for example smoothed or slowly-varying series).  If
        the residual process is approximately AR(1) with positively
        correlated training residuals in the model's scaled space, the
        attenuated conditional residual expectation at forecast step ``h`` is
        ``rho**(h + 1) * e_last``: step 1 carries the endpoint variance-share
        attenuation ``rho**2``, and each further step decays at the AR(1)
        autocorrelation rate ``rho``.  The correction is added only to dates
        strictly after each group's last training date, at step counts
        measured in that group's median training spacing, and only through
        ``_MAP_AR1_MAX_PERSISTENCE_STEPS`` steps because residual
        autocorrelation is empirically negligible/non-positive beyond that
        short horizon.  In-sample predictions, longer-horizon rows and
        MCMC/VI forecasts are unchanged.
        """
        if self.method not in ("map", "mapx"):
            return forecasts
        n_forecast_groups = forecasts.shape[0]
        # A complete-pooled fit over multiple series has no single
        # well-defined chronological residual series / forecast origin.
        if n_forecast_groups == 1 and self.n_groups > 1:
            return forecasts
        group_masks = self._forecast_group_masks(n_forecast_groups)
        future_ds = pd.to_datetime(future["ds"])
        group_info: dict[int, tuple[np.ndarray, pd.Series, pd.Timestamp, bool]] = {}
        needs_correction = False
        for group_code in range(n_forecast_groups):
            mask = group_masks.get(group_code)
            if mask is None or not np.any(mask):
                mask = np.ones(len(self.data), dtype=bool)
            train_ds = pd.to_datetime(self.data.loc[mask, "ds"])
            group_max = train_ds.max()
            has_future = bool((future_ds > group_max).any())
            needs_correction = needs_correction or has_future
            group_info[group_code] = (mask, train_ds, group_max, has_future)
        if not needs_correction:
            return forecasts

        future_train = self.data[["ds", "t"]].copy()
        in_sample = self._predict(
            future_train,
            self.method,
            self.map_approx,
            self._point_prediction_trace(),
        )
        corrected = np.array(forecasts, dtype=float, copy=True)
        for group_code, (mask, train_ds, group_max, has_future) in group_info.items():
            if not has_future or group_code >= in_sample.shape[0]:
                continue
            y_true = self.data.loc[mask, "y"].to_numpy(dtype=float)
            y_pred = in_sample[group_code][mask]
            params = self._ar1_residual_persistence(y_true - y_pred)
            if params is None:
                continue
            rho, last_residual = params
            if last_residual == 0.0:
                continue
            spacing = self._training_step_days(train_ds)
            delta_days = (future_ds - group_max).dt.total_seconds().to_numpy(
                dtype=float
            ) / 86400.0
            future_mask = delta_days > 0.0
            if not np.any(future_mask):
                continue
            steps = np.maximum(np.rint(delta_days / spacing), 1.0)
            active = future_mask & (steps <= _MAP_AR1_MAX_PERSISTENCE_STEPS)
            if not np.any(active):
                continue
            persistence = np.power(rho, steps + 1.0)
            correction = np.zeros(len(future_ds), dtype=float)
            correction[active] = persistence[active] * last_residual
            corrected[group_code] = corrected[group_code] + correction
        return corrected

    def predict_uncertainty(
        self,
        horizon: int,
        freq: FreqStr = "D",
        uncertainty_samples: int = 200,
        interval_width: float = 0.95,
        random_seed: int | np.random.Generator | None = None,
    ) -> pd.DataFrame:
        """Predict with uncertainty intervals.

        For MCMC/VI methods, uncertainty is derived from posterior samples.
        Each posterior draw is propagated through the model and augmented
        with its own observation noise ``sigma`` to produce a family of
        predictive trajectories, from which percentile-based credible
        intervals are computed.

        For MAP methods, uncertainty is estimated using a hybrid approach:

        1. The fitted observation noise ``sigma`` provides a base noise level.
        2. In-sample residuals are used to calibrate the noise estimate.
        3. A forecast-distance scaling factor ``sqrt(1 + h/n)`` widens
           the intervals for predictions further from the training data,
           reflecting increasing epistemic uncertainty.  ``h`` and ``n`` are
           computed per forecast group.

        Parameters
        ----------
        horizon : int
            Number of future steps to forecast.
        freq : FreqStr, default "D"
            Frequency of forecast steps.
        uncertainty_samples : int, default 200
            Number of posterior draws to use for interval estimation.
            Only used for MCMC/VI methods.
        interval_width : float, default 0.95
            Width of the prediction interval (e.g. 0.95 for 95% interval).
        random_seed : int or np.random.Generator or None, default None
            Seed for the MCMC/VI posterior-draw subsampling and observation
            noise.  ``None`` defaults to the seed stored by :meth:`fit`
            (falling back to 42 when the fit had no seed).

        Returns
        -------
        pd.DataFrame
            The future DataFrame with columns ``yhat_<group>``,
            ``yhat_lower_<group>``, and ``yhat_upper_<group>`` for each group.
            ``yhat_*`` and interval columns are in original target units;
            component-specific diagnostic columns remain in the model's
            internal scaled space, consistently with :meth:`predict`.

        Notes
        -----
        See ``uncertainty.md`` for a detailed description of the approaches.
        """
        if interval_width is None or not (0.0 < float(interval_width) < 1.0):
            raise ValueError("interval_width must be in (0, 1)")
        if (
            isinstance(uncertainty_samples, bool)
            or not isinstance(uncertainty_samples, (int, np.integer))
            or int(uncertainty_samples) < 1
        ):
            raise ValueError("uncertainty_samples must be an integer >= 1")
        future = self._make_future_df(horizon, freq)
        is_individual = "scaler" not in self.y_scale_params
        alpha = 1.0 - float(interval_width)
        lower_q = alpha / 2.0
        upper_q = 1.0 - alpha / 2.0

        if isinstance(random_seed, np.random.Generator):
            seed_base = int(random_seed.integers(0, 2**31 - 1))
        elif isinstance(random_seed, np.integer):
            seed_base = int(random_seed)
        elif random_seed is None:
            seed_base = int(self.random_seed) if self.random_seed is not None else 42
        else:
            seed_base = int(random_seed)

        # Collect all new columns here, then concat at the end
        new_cols: dict[str, np.ndarray] = {}

        if self.method not in ["mapx", "map"] and self.trace is not None:
            # --- MCMC / VI: propagate posterior draws ---
            posterior = self.trace.posterior
            n_chains = posterior.dims["chain"]
            n_draws = posterior.dims["draw"]
            total_draws = n_chains * n_draws
            n_samples = min(int(uncertainty_samples), total_draws)

            # Sub-sample draw indices using the resolved seed.
            rng = np.random.default_rng(seed_base)
            flat_indices = rng.choice(total_draws, size=n_samples, replace=False)
            chain_indices = flat_indices % n_chains
            draw_indices = flat_indices // n_chains

            all_predictions = []
            for s in range(n_samples):
                ci, di = int(chain_indices[s]), int(draw_indices[s])
                draw_dict: dict[str, np.ndarray] = {}
                for var in posterior.data_vars:
                    draw_dict[var] = posterior[var].values[ci, di]

                future_copy = future[["ds", "t"]].copy()
                pred = self._predict(future_copy, "mapx", draw_dict, None)
                all_predictions.append(pred)

            # all_predictions: list of (n_groups, n_timepoints) arrays
            stacked = np.stack(all_predictions, axis=0)  # (n_samples, n_groups, T)

            # Observation noise: a prediction interval is for a new
            # observation, not only for its conditional mean.  Each posterior
            # draw carries its own sigma (scalar or per-group, in the model's
            # scaled space), so draw y_new = mu_draw + sigma_draw * eps.
            sigma_values = (
                posterior["sigma"].values if "sigma" in posterior.data_vars else None
            )
            noise_rng = np.random.default_rng(seed_base + 1)

            # Point forecast from the exact VI mean (or trace mean for MCMC)
            forecasts = self._predict(
                future, self.method, self.map_approx, self._point_prediction_trace()
            )

            # Collect component columns before any further _predict calls
            new_cols.update(self._collect_predict_columns())

            for group_code in range(forecasts.shape[0]):
                y_min, y_max = self._get_y_bounds(group_code, is_individual)
                scale = y_max - y_min

                new_cols[f"yhat_{group_code}"] = forecasts[group_code] * scale + y_min

                group_samples = stacked[:, group_code, :].copy()  # (n_samples, T)
                if sigma_values is not None:
                    eps = noise_rng.standard_normal(group_samples.shape)
                    for s in range(n_samples):
                        ci, di = int(chain_indices[s]), int(draw_indices[s])
                        sigma_draw = np.atleast_1d(
                            np.asarray(sigma_values[ci, di], dtype=float)
                        )
                        sigma_g = float(
                            sigma_draw[group_code]
                            if sigma_draw.size > 1
                            else sigma_draw[0]
                        )
                        group_samples[s, :] += sigma_g * eps[s, :]
                new_cols[f"yhat_lower_{group_code}"] = (
                    np.quantile(group_samples, lower_q, axis=0) * scale + y_min
                )
                new_cols[f"yhat_upper_{group_code}"] = (
                    np.quantile(group_samples, upper_q, axis=0) * scale + y_min
                )
        else:
            # --- MAP / MAPX: residual-calibrated intervals ---
            forecasts = self._predict(future, self.method, self.map_approx, self.trace)

            # Collect component columns before _compute_residual_stds
            # (which calls _predict again and would overwrite them)
            new_cols.update(self._collect_predict_columns())
            forecasts = self._apply_map_residual_persistence_correction(
                forecasts, future
            )

            # Get fitted sigma from map_approx
            sigma_scaled = np.asarray(self._get_map_sigma(), dtype=float).reshape(-1)

            # Compute in-sample residuals for calibration; failures are
            # surfaced as a warning and fall back to fitted sigma.
            try:
                residual_stds = self._compute_residual_stds(is_individual)
            except Exception as exc:  # noqa: BLE001  # pragma: no cover - defensive
                warnings.warn(
                    "In-sample residual calibration failed; using fitted sigma "
                    f"for MAP uncertainty ({type(exc).__name__}: {exc})",
                    RuntimeWarning,
                    stacklevel=2,
                )
                residual_stds = {}

            group_masks = self._forecast_group_masks(forecasts.shape[0])
            global_ds_max = pd.Timestamp(self.t_scale_params["ds_max"])
            mean_param_total = self._map_mean_parameter_count()
            n_total_obs = max(len(self.data), 1)

            for group_code in range(forecasts.shape[0]):
                y_min, y_max = self._get_y_bounds(group_code, is_individual)
                scale = y_max - y_min

                yhat = forecasts[group_code] * scale + y_min
                new_cols[f"yhat_{group_code}"] = yhat

                mask = group_masks.get(group_code)
                if mask is not None and np.any(mask):
                    n_train_group = int(np.sum(mask))
                    group_ds_max = pd.Timestamp(self.data.loc[mask, "ds"].max())
                else:
                    n_train_group = len(self.data)
                    group_ds_max = global_ds_max
                n_train_group = max(n_train_group, 1)

                sigma_default = (
                    float(sigma_scaled[group_code])
                    if sigma_scaled.size > 1 and group_code < sigma_scaled.size
                    else float(sigma_scaled[0])
                )
                # Noise estimate: use the larger of fitted sigma and residual std
                noise_scaled = max(
                    sigma_default,
                    float(residual_stds.get(group_code, sigma_default)),
                )

                # Residual degrees of freedom: the in-sample residual std is
                # computed with ddof=0 while the model fits
                # ``_map_mean_parameter_count`` mean parameters.  Convert it
                # to the residual standard error sqrt(RSS/(n-p_g)) and use the
                # matching Student-t dof n-p_g for the prediction interval.
                dof, dof_scale = self._map_residual_dof_scale(
                    n_train_group, n_total_obs, mean_param_total
                )

                # Forecast-distance scaling: uncertainty grows for predictions
                # further from this group's training data
                forecast_distances = np.maximum(
                    (future["ds"] - group_ds_max).dt.days.values, 0
                ).astype(float)
                distance_scaling = np.sqrt(
                    1.0 + forecast_distances / max(n_train_group, 1)
                )

                # Convert from Student-t quantile for small samples
                from scipy import stats as sp_stats

                z = sp_stats.t.ppf(upper_q, dof)

                half_width = z * noise_scaled * dof_scale * distance_scaling * scale

                new_cols[f"yhat_lower_{group_code}"] = yhat - half_width
                new_cols[f"yhat_upper_{group_code}"] = yhat + half_width

        return pd.concat([future, pd.DataFrame(new_cols, index=future.index)], axis=1)

    def _get_y_bounds(
        self, group_code: int, is_individual: bool
    ) -> tuple[float, float]:
        """Get y_min, y_max for a given group."""
        if is_individual:
            return (
                self.y_scale_params[group_code]["y_min"],
                self.y_scale_params[group_code]["y_max"],
            )
        return self.y_scale_params["y_min"], self.y_scale_params["y_max"]

    def _map_mean_parameter_count(self) -> float | None:
        """Count scalar mean parameters fitted by the MAP model.

        Free random variables whose names start with ``sigma`` are excluded:
        they parameterize the observation noise, not the mean, and their
        uncertainty is carried by the Student-t residual degrees of freedom.
        Returns ``None`` when the fitted model graph is unavailable so the
        interval branch can fall back to the historical two-parameter dof.
        """
        model = getattr(self, "model", None)
        free_rvs = getattr(model, "free_RVs", None) if model is not None else None
        if not free_rvs:
            return None
        total = 0
        for var in free_rvs:
            if str(getattr(var, "name", "")).startswith("sigma"):
                continue
            static_shape = getattr(getattr(var, "type", None), "shape", None)
            if static_shape is None or any(dim is None for dim in static_shape):
                return None
            total += int(np.prod(static_shape)) if len(static_shape) else 1
        return float(max(total, 1))

    @staticmethod
    def _map_residual_dof_scale(
        n_group: int, n_total: int, mean_param_total: float | None
    ) -> tuple[float, float]:
        """Per-group residual dof and ddof=0 to standard-error scale factor.

        The model's total mean-parameter count is allocated to a forecast
        group in proportion to that group's share of the training rows, so a
        single complete-pooled group uses all parameters and a balanced
        multi-group fit allocates the group-specific share.  When the model
        graph is unavailable the historical ``dof = max(n - 2, 1)`` with unit
        scale is kept.
        """
        if mean_param_total is None:
            return float(max(n_group - 2, 1)), 1.0
        n_group = max(int(n_group), 1)
        n_total = max(int(n_total), 1)
        group_params = mean_param_total * (n_group / n_total)
        dof = float(max(n_group - group_params, 1.0))
        return dof, float(np.sqrt(n_group / dof))

    def _get_map_sigma(self) -> np.ndarray:
        """Extract the fitted sigma values from map_approx.

        Returns
        -------
        np.ndarray
            Array of sigma values (one per group, or one shared value).
        """
        if self.map_approx is not None and "sigma" in self.map_approx:
            sigma = np.atleast_1d(self.map_approx["sigma"])
            return sigma
        # Fallback: estimate from the prior default
        return np.array([0.5])

    def _compute_residual_stds(self, is_individual: bool) -> dict[int, float]:
        """Compute per-group residual standard deviations from in-sample fit.

        Returns
        -------
        dict[int, float]
            Mapping from group_code to residual standard deviation (scaled).
        """
        result: dict[int, float] = {}
        future_train = self.data[["ds", "t"]].copy()
        in_sample = self._predict(
            future_train, self.method, self.map_approx, self._point_prediction_trace()
        )
        group_masks = self._forecast_group_masks(in_sample.shape[0])
        for group_code in range(in_sample.shape[0]):
            mask = group_masks.get(group_code)
            if mask is None or not np.any(mask):
                mask = np.ones(len(self.data), dtype=bool)
            y_true = self.data.loc[mask, "y"].values
            y_pred = in_sample[group_code][mask]
            residuals = y_true - y_pred
            result[group_code] = float(np.std(residuals))
        return result

    def _predict(
        self,
        future: pd.DataFrame,
        method: Method,
        map_approx: dict[str, np.ndarray] | None,
        trace: az.InferenceData | None,
    ):
        """
        Perform out-of-sample inference for each component.

        Parameters
        ----------
        future: pd.DataFrame
            Pandas dataframe containing the timestamps for which inference should be
            performed.
        method: Method
            The Bayesian inference method to be used. Either a point estimate MAP), a
            VI method (advi etc.) or full Bayesian sampling (MCMC).
        map_approx: dict[str, np.ndarray] | None
            The MAP posterior parameter estimate obtained with the Bayesian inference.
        trace: az.InferenceData | None
            Samples from the posterior obtained with the Bayesian inference.
        """
        if method in ["mapx", "map"]:
            return self._predict_map(future, map_approx)

        return self._predict_mcmc(future, trace)

    def plot(
        self,
        future: pd.DataFrame,
        series: str = "series",
        y_true: pd.DataFrame | None = None,
        clip_to_data: bool = True,
        file_path: Path | None = None,
    ):
        """
        Plot the inference results for a given series.

        Parameters
        ----------
        future : pd.DataFrame
            Pandas dataframe containing the timestamps for which inference should be
            performed.
        series : str
            The name of the time series.
        y_true : pd.DataFrame | None
            A pandas dataframe containing the true values for the inference period that
            must at least have columns ds (predictor), y (target) and series (name of
            time series).
        clip_to_data : bool
            If True, clip predictions to the date range of the training data
            (and y_true if provided). This avoids plotting predictions for
            periods before the target series' start date, which can happen
            when transfer learning shifts t_scale_params.
        """
        group_code: int | None = None
        for group_code_, group_name in self.groups_.items():
            if group_name == series:
                group_code = group_code_

        if group_code is None:
            raise ValueError(f"Time series {series} is not present in the dataset!")

        # Check if we have individual scaling
        is_individual = "scaler" not in self.y_scale_params

        # Filter data to only show the specific series
        series_data = self.data[self.data["series"] == series]

        # Clip future to target series date range when requested
        plot_future = future
        if clip_to_data:
            date_min = series_data["ds"].min()
            if y_true is not None:
                y_true_series = y_true.copy()
                if "series" not in y_true_series.columns:
                    y_true_series["series"] = "series"
                y_true_dates = y_true_series[y_true_series["series"] == series]["ds"]
                date_max = max(series_data["ds"].max(), y_true_dates.max())
            else:
                date_max = series_data["ds"].max()
            # Add a small buffer beyond last date for visibility
            plot_future = future[
                (future["ds"] >= date_min) & (future["ds"] <= date_max)
            ]

        plt.figure(figsize=(14, 100 * 6))
        plt.subplot(100, 1, 1)
        plt.title("Predictions")
        plt.grid()

        # Get the correct y_max and y_min for this series
        if is_individual:
            y_min = self.y_scale_params[group_code]["y_min"]
            y_max = self.y_scale_params[group_code]["y_max"]
        else:
            y_min = self.y_scale_params["y_min"]
            y_max = self.y_scale_params["y_max"]

        plt.scatter(
            series_data["ds"],
            series_data["y"] * (y_max - y_min) + y_min,
            s=3,
            color="C0",
            label="train y",
        )

        processed_y_true = None
        if y_true is not None:
            processed_y_true = y_true.copy()
            if "series" not in processed_y_true.columns:
                processed_y_true["series"] = "series"

        if processed_y_true is not None:
            plt.scatter(
                processed_y_true[processed_y_true["series"] == series]["ds"],
                processed_y_true[processed_y_true["series"] == series]["y"],
                s=3,
                color="C1",
                label="y_true",
            )

        plt.plot(
            plot_future["ds"],
            plot_future[f"yhat_{group_code}"],
            lw=1,
            label=r"$\widehat{y}$",
        )

        # Plot uncertainty bands if present
        lower_col = f"yhat_lower_{group_code}"
        upper_col = f"yhat_upper_{group_code}"
        if lower_col in plot_future.columns and upper_col in plot_future.columns:
            plt.fill_between(
                plot_future["ds"],
                plot_future[lower_col],
                plot_future[upper_col],
                alpha=0.2,
                color="C0",
                label="Uncertainty",
            )

        plt.legend()
        plot_params = {"idx": 1}
        self._plot(
            plot_params,
            plot_future,
            self.data,
            self.y_scale_params,
            processed_y_true,
            group_code,
        )

        if file_path is not None:
            plt.savefig(file_path, bbox_inches="tight")
        else:
            plt.show()

    def sample_prior_predictive(
        self, samples: int = 500, random_seed: int | None = None
    ) -> az.InferenceData:
        """Sample from the prior predictive distribution.

        Generates simulated observations from the model's priors *before*
        conditioning on data, enabling visual and quantitative verification
        that the chosen priors are scientifically plausible.

        Parameters
        ----------
        samples : int, default 500
            Number of samples to draw from the prior predictive.
        random_seed : int or None, default None
            Seed for the prior-predictive draw.

        Returns
        -------
        az.InferenceData
            ArviZ InferenceData with ``prior`` and ``prior_predictive`` groups.

        Raises
        ------
        RuntimeError
            If the model has not been fit yet (``self.model`` does not exist).

        Notes
        -----
        The model must be fit first so that the PyMC model graph exists.
        Calling this method does **not** alter the fitted posterior.

        Examples
        --------
        >>> model = LinearTrend() + FourierSeasonality(365.25, 10)
        >>> model.fit(data, method="mapx")
        >>> prior_pred = model.sample_prior_predictive(samples=200)
        """
        if not hasattr(self, "model"):
            raise RuntimeError("Model must be fit before sampling prior predictive.")
        seed = random_seed if random_seed is not None else self.random_seed
        with self.model:
            return pm.sample_prior_predictive(draws=samples, random_seed=seed)

    def sample_posterior_predictive(
        self, random_seed: int | None = None
    ) -> az.InferenceData:
        """Sample from the posterior predictive distribution.

        Generates replicated datasets from the posterior to assess goodness of
        fit.  Requires the model to have been fitted with an MCMC or VI
        method so that ``self.trace`` is available.

        Parameters
        ----------
        random_seed : int or None, default None
            Seed for the posterior-predictive draw. Defaults to the seed used
            during :meth:`fit` when ``None``.

        Returns
        -------
        az.InferenceData
            ArviZ InferenceData with a ``posterior_predictive`` group added.

        Raises
        ------
        RuntimeError
            If the model has not been fit yet.
        ValueError
            If the model was fit with a MAP method (no posterior trace).

        Examples
        --------
        >>> model.fit(data, method="nuts")
        >>> ppc = model.sample_posterior_predictive()
        """
        if not hasattr(self, "model"):
            raise RuntimeError(
                "Model must be fit before sampling posterior predictive."
            )
        if self.trace is None:
            raise ValueError(
                "Posterior predictive checks require posterior samples. "
                "Fit the model with an MCMC or VI method (e.g., method='nuts')."
            )
        seed = random_seed if random_seed is not None else self.random_seed
        with self.model:
            return pm.sample_posterior_predictive(self.trace, random_seed=seed)

    def convergence_summary(self, var_names: list[str] | None = None) -> pd.DataFrame:
        """Return an ArviZ convergence summary table.

        Reports posterior mean, sd, HDI, R-hat, and ESS for every (or
        selected) model parameter.

        Parameters
        ----------
        var_names : list[str] or None, default None
            Subset of variable names to include.  ``None`` includes all.

        Returns
        -------
        pd.DataFrame
            Summary table produced by ``az.summary``.

        Raises
        ------
        ValueError
            If the model was fit with MAP (no trace).

        Examples
        --------
        >>> model.fit(data, method="nuts")
        >>> model.convergence_summary()
        """
        if self.trace is None:
            raise ValueError(
                "Convergence diagnostics require posterior samples. "
                "Fit with an MCMC or VI method."
            )
        return az.summary(self.trace, var_names=var_names)

    def plot_trace(self, var_names: list[str] | None = None, **kwargs):
        """Plot trace and posterior density for model parameters.

        A thin wrapper around ``az.plot_trace``.

        Parameters
        ----------
        var_names : list[str] or None, default None
            Variables to include.  ``None`` plots all.
        **kwargs
            Additional keyword arguments forwarded to ``az.plot_trace``.

        Returns
        -------
        matplotlib.axes.Axes
            The plot axes.

        Raises
        ------
        ValueError
            If no trace is available.
        """
        if self.trace is None:
            raise ValueError("Trace plots require posterior samples.")
        return az.plot_trace(self.trace, var_names=var_names, **kwargs)

    def plot_energy(self, **kwargs):
        """Plot energy diagnostics for HMC/NUTS samplers.

        Wraps ``az.plot_energy`` and reports the Bayesian Fraction of Missing
        Information (BFMI).

        Parameters
        ----------
        **kwargs
            Additional keyword arguments forwarded to ``az.plot_energy``.

        Returns
        -------
        matplotlib.axes.Axes
            The plot axes.
        """
        if self.trace is None:
            raise ValueError("Energy plots require posterior samples.")
        return az.plot_energy(self.trace, **kwargs)

    def plot_posterior(self, var_names: list[str] | None = None, **kwargs):
        """Plot posterior density for model parameters.

        ArviZ 1.x removed ``az.plot_posterior``; this wrapper uses
        ``az.plot_dist`` with ``group="posterior"``.

        Parameters
        ----------
        var_names : list[str] or None, default None
            Variables to include.
        **kwargs
            Forwarded to ``az.plot_dist``.

        Returns
        -------
        matplotlib.axes.Axes
        """
        if self.trace is None:
            raise ValueError("Posterior plots require posterior samples.")
        return az.plot_dist(
            self.trace, var_names=var_names, group="posterior", **kwargs
        )

    def summary(self, var_names: list[str] | None = None) -> pd.DataFrame:
        """Return a formatted posterior summary table.

        For MCMC/VI models returns mean, sd, hdi_3%, hdi_97%, R-hat, and ESS.
        For MAP models returns the point estimates.

        Parameters
        ----------
        var_names : list[str] or None
            Parameter names to include.

        Returns
        -------
        pd.DataFrame
        """
        if self.trace is not None:
            return az.summary(self.trace, var_names=var_names)
        if self.map_approx is not None:
            rows = {}
            for k, v in self.map_approx.items():
                if str(k).endswith("_log__") or str(k).endswith("__"):
                    continue  # internal transformed variables
                arr = np.asarray(v)
                if arr.ndim == 0 or arr.size == 1:
                    rows[k] = {"map_estimate": float(arr.reshape(-1)[0])}
                else:
                    for i, vi in enumerate(arr.flat):
                        rows[f"{k}[{i}]"] = {"map_estimate": float(vi)}
            return pd.DataFrame(rows).T
        raise ValueError("Model has not been fit yet.")

    def compute_log_likelihood(self) -> None:
        """Compute log-likelihood for each observation and add to trace.

        This is required for WAIC and LOO-CV calculations. If the trace already
        contains log-likelihood, this method does nothing.

        Raises
        ------
        ValueError
            If no trace is available or the model has not been fit yet.
        """
        if self.trace is None:
            raise ValueError("Log-likelihood computation requires posterior samples.")

        if not hasattr(self.trace, "log_likelihood"):
            with self.model:
                pm.compute_log_likelihood(self.trace)

    def waic(self):
        """Compute the Widely Applicable Information Criterion.

        Requires pointwise log-likelihood; call :meth:`compute_log_likelihood`
        first if the trace does not contain it.  ArviZ 1.x removed
        ``az.waic``, so WAIC is computed directly from the pointwise
        log-likelihood group.

        Returns
        -------
        collections.namedtuple
            Result with fields ``waic``, ``elpd_waic``, ``p_waic``, ``se``
            (standard error) and ``waic_i`` (pointwise contributions).

        Raises
        ------
        ValueError
            If no trace is available or the trace lacks log-likelihood.
        """
        if self.trace is None:
            raise ValueError("WAIC requires posterior samples.")

        self.compute_log_likelihood()

        if hasattr(az, "waic"):
            result = az.waic(self.trace)
            return result

        ll_group = self.trace.log_likelihood
        if not ll_group.data_vars:
            raise ValueError(
                "WAIC requires the log_likelihood group; "
                "call model.compute_log_likelihood() first."
            )
        pointwise = _pointwise_log_likelihood(ll_group)
        n_draws = pointwise.shape[0]
        if n_draws < 2:
            raise ValueError(
                "WAIC requires at least two posterior draws to estimate p_waic"
            )
        from scipy.special import logsumexp

        lppd_i = logsumexp(pointwise, axis=0) - np.log(n_draws)
        p_waic_i = np.var(pointwise, axis=0, ddof=1)
        waic_i = -2.0 * lppd_i + 2.0 * p_waic_i
        waic = float(np.sum(waic_i))
        elpd_waic = float(np.sum(lppd_i - p_waic_i))
        p_waic = float(np.sum(p_waic_i))
        se = float(np.sqrt(len(waic_i)) * np.std(waic_i))

        from collections import namedtuple

        WaicResult = namedtuple(
            "WaicResult", ["waic", "elpd_waic", "p_waic", "se", "waic_i"]
        )
        return WaicResult(
            waic=waic, elpd_waic=elpd_waic, p_waic=p_waic, se=se, waic_i=waic_i
        )

    def loo(self):
        """Compute LOO-CV via Pareto-Smoothed Importance Sampling.

        Returns
        -------
        object
            LOO result object (``ELPDData`` from ``arviz.loo``).

        Raises
        ------
        ValueError
            If no trace is available.
        """
        if self.trace is None:
            raise ValueError("LOO requires posterior samples.")

        self.compute_log_likelihood()
        return az.loo(self.trace)

    def _get_prior_var_names(self) -> list[str]:
        """Return posterior variable names needed for prior_from_idata transfer.

        Each component overrides this to declare which variables from the
        source posterior it needs.  Called after ``_assign_model_idx``.

        Returns
        -------
        list[str]
            Variable names to request from ``prior_from_idata``.
        """
        return []

    def _prior_source_overrides(self, idata) -> dict[str, object]:
        """Source-posterior values used in place of raw draws for transfer.

        The dictionary is keyed by the declared posterior variable name (so
        the prior variable names and mapping stay unchanged).  Components
        whose transferred quantity is a deterministic transform of source
        posterior variables override this, e.g. ``LinearTrend`` with
        ``delta_side="left"`` transfers the end-of-history slope
        ``slope + sum(delta)`` rather than the raw ``slope`` variable.
        """
        return {}

    def _transfer_prior_vars(self, idata, report: dict | None = None) -> dict[str, str]:
        """Map source posterior variables to transferred-prior variable names.

        Only components whose ``needs_priors()`` is true declare variables,
        and only variables present in the source posterior are transferred.
        The mapping is deterministic for a given model structure and source
        trace; it is the same pre-pass :meth:`fit` performs.  When ``report``
        is given it is filled with the declared/available/dropped names, so a
        declared variable silently absent from the source cannot disappear
        from the artifact record (AGENTS.md: no silent drops).
        """
        report = report if report is not None else {}
        report["declared"] = []
        report["dropped"] = []
        if idata is None or not self.needs_priors():
            return {}
        # Pre-assign model indices so components can declare which posterior
        # variables they need for transfer learning.
        pre_idxs: dict[str, int] = {}
        self._assign_model_idx(pre_idxs)
        needed_vars = self._get_prior_var_names()
        available = set(idata["posterior"].data_vars)
        report["declared"] = list(needed_vars)
        report["dropped"] = [var for var in needed_vars if var not in available]
        return {var: f"prior_{var}" for var in needed_vars if var in available}

    def transfer_prior(
        self, idata, model: pm.Model | None = None
    ) -> tuple[dict | None, dict]:
        """Derive the transferred prior and its moment summary.

        This is the **single** derivation of the joint ``prior_from_idata``
        prior: :meth:`fit` calls it to build the joint MVN priors used by
        complete and partial pooling, and the ``fixed_case_studies`` §11
        artifact writer calls the same method on the fitted model, so the
        saved prior cannot diverge from the one the fit used.  The moment
        summary is computed from exactly the flattened ``chain x draw`` matrix
        that ``prior_from_idata`` builds its multivariate-normal approximation
        from (variables concatenated in the mapping's insertion order,
        ``np.cov`` with the default N-1 normalisation).

        Individual-pooling ``prior_from_idata`` components do not consume this
        joint MVN after the audit S-002 fix; they draw independent marginal
        priors at the source moments.  A §11 writer must therefore fail closed
        for such a model (see :meth:`individual_prior_from_idata_vars`) rather
        than label the joint covariance as the prior the fit used.

        Parameters
        ----------
        idata : az.InferenceData or None
            Source posterior.  ``None`` or a model with no transfer returns
            ``(None, empty_summary)``.
        model : pm.Model or None, default None
            Model context in which to create the symbolic prior variables.
            :meth:`fit` passes the target model; a caller that only needs the
            moment summary (the §11 artifact writer) can omit it and the prior
            is built in a throwaway model, leaving the fitted graph untouched.

        Returns
        -------
        tuple[dict | None, dict]
            ``(priors, summary)``.  ``priors`` is the dict of deterministic
            prior variables passed into ``definition()``; ``summary`` is
            JSON-serialisable with ``mapping``, per-variable ``mean``, ``sd``,
            ``covariance``, ``correlation`` and the joint matrices.
        """
        report: dict = {}
        prior_vars = self._transfer_prior_vars(idata, report)
        if not prior_vars:
            return None, {
                "mapping": {},
                "variables": {},
                "joint": None,
                "n_draws": 0,
                "declared": report.get("declared", []),
                "dropped": report.get("dropped", []),
                "finite": True,
                "source_draws_sha256": None,
                "estimator": "np.cov(rowvar=False, ddof=1) over chain x draw",
            }

        # Components may declare a transformed source quantity for a
        # declared variable (e.g. left-sided LinearTrend slope is
        # slope + sum(delta)).  Use the same source for both the MVN prior
        # and its moment/digest summary so the reported artifact is exactly
        # the prior the fit was built from.
        source = idata
        overrides = {
            var: values
            for var, values in self._prior_source_overrides(idata).items()
            if var in prior_vars
        }
        if overrides:
            posterior_dataset = idata["posterior"].to_dataset().copy(deep=False)
            for var, values in overrides.items():
                posterior_dataset[var] = values
            source = xr.DataTree.from_dict({"posterior": posterior_dataset})

        context = pm.Model() if model is None else model
        with context:
            priors = pmx.utils.prior.prior_from_idata(
                source,
                name="priors",
                **prior_vars,
            )

        posterior = source["posterior"]
        variables: dict[str, dict] = {}
        blocks: list[np.ndarray] = []
        for var, prior_name in prior_vars.items():
            stacked = posterior[var].stack(__sample__=["chain", "draw"])
            stacked = stacked.transpose("__sample__", ...)
            n_draws = int(stacked.sizes["__sample__"])
            shape = [int(stacked.sizes[d]) for d in stacked.dims if d != "__sample__"]
            block = np.asarray(stacked.values, dtype=float).reshape(n_draws, -1)
            covariance, correlation, sd = _covariance_summary(block)
            variables[var] = {
                "prior_name": prior_name,
                "shape": shape,
                "size": int(block.shape[1]),
                "mean": block.mean(axis=0).tolist(),
                "sd": sd.tolist(),
                "covariance": covariance.tolist(),
                "correlation": correlation.tolist(),
            }
            blocks.append(block)

        joint = np.concatenate(blocks, axis=1)
        covariance, correlation, sd = _covariance_summary(joint)
        summary = {
            "mapping": dict(prior_vars),
            "variables": variables,
            "joint": {
                "size": int(joint.shape[1]),
                "n_draws": int(joint.shape[0]),
                "mean": joint.mean(axis=0).tolist(),
                "sd": sd.tolist(),
                "covariance": covariance.tolist(),
                "correlation": correlation.tolist(),
            },
            "n_draws": int(joint.shape[0]),
            "declared": report.get("declared", []),
            "dropped": report.get("dropped", []),
            "finite": bool(np.all(np.isfinite(joint))),
            # A digest of the exact flattened chain x draw block: the artifact
            # writer recomputes it from the source it is handed and requires
            # equality, so "same variable names, different draws" cannot be
            # written as the prior the fit used.
            "source_draws_sha256": hashlib.sha256(
                np.ascontiguousarray(joint, dtype=np.float64).tobytes()
            ).hexdigest(),
            "estimator": "np.cov(rowvar=False, ddof=1) over chain x draw",
        }
        return priors, summary

    def _get_marginal_prior_vars(self) -> list[str]:
        """Source-posterior variables the ``parametric`` transfer path reads.

        Leaf components override this.  Separate from
        :meth:`_get_prior_var_names`, which lists the variables a
        ``prior_from_idata`` (joint MVN) transfer declares; a parametric
        transfer conditions on ``idata`` directly and therefore has
        ``needs_priors() == False`` while still consuming source draws.
        """
        return []

    def _get_marginal_prior_params(self, idata) -> dict[str, dict]:
        """Marginal moments the ``parametric`` path uses, per source variable.

        Leaf components override this by calling the very helper their
        parametric branch calls, so the summary is never a re-derivation from
        a different formula.
        """
        return {}

    def _get_marginal_digest_source_vars(self, idata) -> list[str]:
        """Source variables whose draws enter the marginal-transfer digest.

        Defaults to the declared marginal variables.  Components whose
        parametric transform depends on additional source variables override
        this so the provenance digest changes whenever those inputs change.
        """
        return self._get_marginal_prior_vars()

    def individual_prior_from_idata_vars(self) -> list[str]:
        """Names of ``prior_from_idata`` variables using individual pooling.

        Individual-pooling components build independent marginal priors from
        the source posterior moments (audit S-002) and ignore the joint MVN
        ``priors`` dict.  The PROTOCOL §11 writer calls this so it can fail
        closed rather than labelling an unused joint covariance as the prior
        the fit actually used.
        """
        names: list[str] = []
        for leaf in self._get_leaf_components():
            if getattr(leaf, "pool_type", None) != "individual":
                continue
            uses_individual_prior = (
                getattr(leaf, "tune_method", None) == "prior_from_idata"
                or getattr(leaf, "delta_tune_method", None) == "prior_from_idata"
            )
            if not uses_individual_prior:
                continue
            leaf_names = leaf._get_prior_var_names()
            if leaf_names:
                names.extend(leaf_names)
            else:
                names.append(
                    f"{type(leaf).__name__}(pool_type=individual, "
                    "tune_method=prior_from_idata)"
                )
        return names

    def marginal_transfer_prior(self, idata) -> dict:
        """Summarise the marginal (mean/sd) transfer prior actually used.

        ``tune_method='parametric'`` builds one independent prior per
        transferred variable from the source posterior's moments.  That prior
        is invisible to :meth:`transfer_prior`, whose mapping is empty when
        ``needs_priors()`` is false, so this method records it for the §11
        writer (PROTOCOL §8/§11) without ever claiming a covariance.

        The moments come from each component's own helper (the same call the
        definition makes), including the left-sided ``delta_side`` slope sum
        and the ``override_*_for_tune`` fields.  ``source_draws_sha256`` is a
        digest of the flattened raw ``chain x draw`` blocks of the declared
        source variables in declaration order, so a source with the same
        names but different draws cannot be written as this fit's prior.

        Returns
        -------
        dict
            JSON-serialisable with ``mode='marginal'``, per-variable
            ``mean``/``sd``/``shape``/``transform``, ``declared``/``dropped``,
            ``n_draws``, ``source_draws_sha256``,
            ``joint_covariance_used=False`` and the structural gap
            ``joint_covariance_not_used``.  Empty ``variables`` when no
            component uses a parametric transfer or no source is given.
        """
        empty = {
            "mode": "marginal",
            "variables": {},
            "declared": [],
            "dropped": [],
            "n_draws": 0,
            "source_draws_sha256": None,
            "joint_covariance_used": False,
            "structural_gaps": ["joint_covariance_not_used"],
            "finite": True,
            "estimator": (
                "component helpers (numpy mean/std, ddof=0) over chain x "
                "draw; independent per variable, no covariance"
            ),
        }
        if idata is None:
            return empty
        # Pre-assign model indices so component declarations and helpers use
        # the same variable names the definition did (same pre-pass as
        # _transfer_prior_vars).
        pre_idxs: dict[str, int] = {}
        self._assign_model_idx(pre_idxs)
        leaves = self._get_leaf_components()
        declared: list[str] = []
        for leaf in leaves:
            declared.extend(leaf._get_marginal_prior_vars())
        available = set(idata["posterior"].data_vars)
        dropped = [var for var in declared if var not in available]
        variables: dict[str, dict] = {}
        for leaf in leaves:
            for name, spec in leaf._get_marginal_prior_params(idata).items():
                if name in variables:
                    raise ValueError(
                        "duplicate marginal transfer variable "
                        f"{name!r}; two components read the same source "
                        "variable under different transforms"
                    )
                mean = spec.get("mean")
                sd = spec.get("sd")
                variables[name] = {
                    **spec,
                    "mean": _json_moment(mean),
                    "sd": _json_moment(sd),
                    "shape": [int(size) for size in np.shape(mean)],
                }
        if not variables:
            return {**empty, "declared": declared, "dropped": dropped}
        digest_vars: list[str] = []
        for leaf in leaves:
            hook = getattr(leaf, "_get_marginal_digest_source_vars", None)
            candidates = (
                hook(idata) if callable(hook) else leaf._get_marginal_prior_vars()
            )
            for var in candidates:
                if var not in digest_vars:
                    digest_vars.append(var)
        blocks: list[np.ndarray] = []
        for var in digest_vars:
            if var not in available:
                continue
            values = np.asarray(idata["posterior"][var].values, dtype=np.float64)
            n_chain, n_draw = int(values.shape[0]), int(values.shape[1])
            blocks.append(np.ascontiguousarray(values).reshape(n_chain * n_draw, -1))
        joint = np.concatenate(blocks, axis=1)
        return {
            **empty,
            "variables": variables,
            "declared": declared,
            "dropped": dropped,
            "digest_variables": digest_vars,
            "n_draws": int(joint.shape[0]),
            "source_draws_sha256": hashlib.sha256(
                np.ascontiguousarray(joint, dtype=np.float64).tobytes()
            ).hexdigest(),
            "finite": bool(np.all(np.isfinite(joint))),
        }

    def _assign_model_idx(self, model_idxs: dict[str, int]) -> None:
        """Pre-assign the component's model index without building the PyMC model.

        This mirrors the index-assignment logic inside ``definition()`` so
        that ``_get_prior_var_names()`` can be called *before* the actual
        model is constructed.

        Parameters
        ----------
        model_idxs : dict[str, int]
            Mutable counter dict, same semantics as in ``definition``.
        """
        # Leaf components override this.

    def needs_priors(self, *args, **kwargs):
        return False

    def _get_raw_product_initval(self, *args, **kwargs) -> dict:
        """Nonzero starts that break raw ``*`` zero-product saddles.

        A raw multiplicative composition ``c * f`` has a zero-gradient saddle
        at ``c = 0`` or ``f = 0``. Centered ``**`` (``left * (1 + right)``)
        has a nonzero derivative with respect to the multiplier at zero and
        needs no nudge. Components that want a start override only for raw
        products override this hook instead of ``_get_initval``.
        """
        return {}

    def is_individual(self, *args, **kwargs):
        return self.pool_type == "individual"

    def __add__(self, other):
        return AdditiveTimeSeries(self, other)

    def __radd__(self, other):
        return AdditiveTimeSeries(other, self)

    def __pow__(self, other):
        return MultiplicativeTimeSeries(self, other)

    def __rpow__(self, other):
        return MultiplicativeTimeSeries(other, self)

    def __mul__(self, other):
        return SimpleMultiplicativeTimeSeries(self, other)

    def __rmul__(self, other):
        return SimpleMultiplicativeTimeSeries(other, self)


class CombinedTimeSeries(TimeSeriesModel):
    """Base class for combined time series models.

    This class serves as the foundation for composing multiple time series
    components together. It provides common functionality for combining
    two components (left and right) and propagating method calls to both.

    Parameters
    ----------
    left : TimeSeriesModel | int | float
        The left operand of the combination. Can be a model component
        or a numeric constant.
    right : TimeSeriesModel | int | float
        The right operand of the combination. Can be a model component
        or a numeric constant.

    Attributes
    ----------
    left : TimeSeriesModel | int | float
        The left component of the combination.
    right : TimeSeriesModel | int | float
        The right component of the combination.

    See Also
    --------
    AdditiveTimeSeries : Combines components using addition.
    MultiplicativeTimeSeries : Combines using y = left * (1 + right).
    SimpleMultiplicativeTimeSeries : Combines using y = left * right.
    """

    def __init__(self, left, right):
        self.left = left
        self.right = right

    def _get_initval(self, *args, **kwargs):
        left = {}
        right = {}
        if not (type(self.left) is int or type(self.left) is float):
            left = self.left._get_initval(*args, **kwargs)

        if not (type(self.right) is int or type(self.right) is float):
            right = self.right._get_initval(*args, **kwargs)

        return {**left, **right}

    def _get_raw_product_initval(self, *args, **kwargs):
        left = {}
        right = {}
        if not (type(self.left) is int or type(self.left) is float):
            left = self.left._get_raw_product_initval(*args, **kwargs)

        if not (type(self.right) is int or type(self.right) is float):
            right = self.right._get_raw_product_initval(*args, **kwargs)

        return {**left, **right}

    def _plot(self, *args, **kwargs):
        if not (type(self.left) is int or type(self.left) is float):
            self.left._plot(*args, **kwargs)

        if not (type(self.right) is int or type(self.right) is float):
            self.right._plot(*args, **kwargs)

    def needs_priors(self, *args, **kwargs):
        left = False
        right = False
        if not (type(self.left) is int or type(self.left) is float):
            left = self.left.needs_priors(*args, **kwargs)

        if not (type(self.right) is int or type(self.right) is float):
            right = self.right.needs_priors(*args, **kwargs)

        return left or right

    def is_individual(self, *args, **kwargs):
        left = True
        right = True
        if not (type(self.left) is int or type(self.left) is float):
            left = self.left.is_individual(*args, **kwargs)

        if not (type(self.right) is int or type(self.right) is float):
            right = self.right.is_individual(*args, **kwargs)

        return left and right

    def _get_prior_var_names(self) -> list[str]:
        names: list[str] = []
        if not (type(self.left) is int or type(self.left) is float):
            names.extend(self.left._get_prior_var_names())
        if not (type(self.right) is int or type(self.right) is float):
            names.extend(self.right._get_prior_var_names())
        return names

    def _prior_source_overrides(self, idata) -> dict[str, object]:
        overrides: dict[str, object] = {}
        if not (type(self.left) is int or type(self.left) is float):
            overrides.update(self.left._prior_source_overrides(idata))
        if not (type(self.right) is int or type(self.right) is float):
            overrides.update(self.right._prior_source_overrides(idata))
        return overrides

    def _assign_model_idx(self, model_idxs: dict[str, int]) -> None:
        if not (type(self.left) is int or type(self.left) is float):
            self.left._assign_model_idx(model_idxs)
        if not (type(self.right) is int or type(self.right) is float):
            self.right._assign_model_idx(model_idxs)

    def _get_leaf_components(self) -> list["TimeSeriesModel"]:
        leaves: list[TimeSeriesModel] = []
        if not (type(self.left) is int or type(self.left) is float):
            leaves.extend(self.left._get_leaf_components())
        if not (type(self.right) is int or type(self.right) is float):
            leaves.extend(self.right._get_leaf_components())
        return leaves


class AdditiveTimeSeries(CombinedTimeSeries):
    """Combines two components using addition: y = left + right.

    This class is created when using the ``+`` operator between time series
    components. The resulting model sums the contributions from both
    components.

    Parameters
    ----------
    left : TimeSeriesModel | int | float
        The left operand of the addition.
    right : TimeSeriesModel | int | float
        The right operand of the addition.

    Examples
    --------
    >>> from vangja import LinearTrend, FourierSeasonality
    >>> # Create an additive model with trend + seasonality
    >>> model = LinearTrend() + FourierSeasonality(period=365.25, series_order=10)
    >>> print(model)
    LinearTrend(n_changepoints=25, changepoint_range=0.8, pool=complete, tune=None) + FourierSeasonality(period=365.25, series_order=10, pool=complete, tune=None)
    """

    def definition(self, *args, **kwargs):
        left = self.left
        if not (type(self.left) is int or type(self.left) is float):
            left = self.left.definition(*args, **kwargs)

        right = self.right
        if not (type(self.right) is int or type(self.right) is float):
            right = self.right.definition(*args, **kwargs)

        return left + right

    def _predict(self, *args, **kwargs):
        left = self.left
        if not (type(self.left) is int or type(self.left) is float):
            left = self.left._predict(*args, **kwargs)

        right = self.right
        if not (type(self.right) is int or type(self.right) is float):
            right = self.right._predict(*args, **kwargs)

        return left + right

    def __str__(self):
        return f"{self.left} + {self.right}"


class MultiplicativeTimeSeries(CombinedTimeSeries):
    """Combines two components using y = left * (1 + right).

    This class is created when using the ``**`` operator between time series
    components. This follows the Prophet-style multiplicative seasonality
    where the right component modulates the left component around its value.

    This formulation is useful when the amplitude of seasonality scales
    with the trend level (heteroscedastic seasonal patterns).

    Parameters
    ----------
    left : TimeSeriesModel | int | float
        The base component (typically a trend).
    right : TimeSeriesModel | int | float
        The multiplicative modifier (typically seasonality).

    Examples
    --------
    >>> from vangja import LinearTrend, FourierSeasonality
    >>> # Create a model with multiplicative seasonality
    >>> model = LinearTrend() ** FourierSeasonality(period=365.25, series_order=10)
    >>> print(model)
    LinearTrend(n_changepoints=25, changepoint_range=0.8, pool=complete, tune=None) * (1 + FourierSeasonality(period=365.25, series_order=10, pool=complete, tune=None))

    Notes
    -----
    The ``**`` operator was chosen because ``*`` is used for simple
    multiplication of components.
    """

    def definition(self, *args, **kwargs):
        left = self.left
        if not (type(self.left) is int or type(self.left) is float):
            left = self.left.definition(*args, **kwargs)

        right = self.right
        if not (type(self.right) is int or type(self.right) is float):
            right = self.right.definition(*args, **kwargs)

        return left * (1 + right)

    def _predict(self, *args, **kwargs):
        left = self.left
        if not (type(self.left) is int or type(self.left) is float):
            left = self.left._predict(*args, **kwargs)

        right = self.right
        if not (type(self.right) is int or type(self.right) is float):
            right = self.right._predict(*args, **kwargs)

        return left * (1 + right)

    def __str__(self):
        left = f"{self.left}"
        if type(self.left) is AdditiveTimeSeries:
            left = f"({self.left})"

        return f"{left} * (1 + {self.right})"


class SimpleMultiplicativeTimeSeries(CombinedTimeSeries):
    """Combines two components using simple multiplication: y = left * right.

    This class is created when using the ``*`` operator between time series
    components. The resulting model multiplies the contributions from both
    components directly.

    This is useful for applying scaling factors or when components should
    truly multiply (not modulate around 1).

    Parameters
    ----------
    left : TimeSeriesModel | int | float
        The left operand of the multiplication.
    right : TimeSeriesModel | int | float
        The right operand of the multiplication.

    Examples
    --------
    >>> from vangja import LinearTrend, UniformConstant
    >>> # Create a model with a scaling factor
    >>> model = LinearTrend() * UniformConstant(lower=0.8, upper=1.2)
    >>> print(model)
    LinearTrend(n_changepoints=25, changepoint_range=0.8, pool=complete, tune=None) * UniformConstant(lower=0.8, upper=1.2, pool=complete, tune=None)
    """

    def definition(self, *args, **kwargs):
        left = self.left
        if not (type(self.left) is int or type(self.left) is float):
            left = self.left.definition(*args, **kwargs)

        right = self.right
        if not (type(self.right) is int or type(self.right) is float):
            right = self.right.definition(*args, **kwargs)

        return left * right

    def _get_initval(self, *args, **kwargs):
        combined = super()._get_initval(*args, **kwargs)
        saddle = self._get_raw_product_initval(*args, **kwargs)
        return {**combined, **saddle}

    def _predict(self, *args, **kwargs):
        left = self.left
        if not (type(self.left) is int or type(self.left) is float):
            left = self.left._predict(*args, **kwargs)

        right = self.right
        if not (type(self.right) is int or type(self.right) is float):
            right = self.right._predict(*args, **kwargs)

        return left * right

    def __str__(self):
        left = f"{self.left}"
        if type(self.left) is AdditiveTimeSeries:
            left = f"({self.left})"

        right = f"{self.right}"
        if type(self.right) is AdditiveTimeSeries:
            right = f"({self.right})"

        return f"{left} * {right}"
