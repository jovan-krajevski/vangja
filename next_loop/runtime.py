"""Vangja runtime helpers shared by the new loop's command handlers.

These helpers only construct/fit models when a human-triggered command calls
them.  Importing this module performs no fit, fetch or prediction.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from vangja.time_series import TimeSeriesModel

from .model_spec import clone_model, parse_design_models
from .workflow_state import sha256_file


R_HAT_LIMIT = 1.01
ESS_BULK_LIMIT = 400.0
ESS_TAIL_LIMIT = 400.0
BFMI_LIMIT = 0.3


class CommandError(RuntimeError):
    """A user-facing command failure with a clear explanation."""


class MemoryRestartRequired(RuntimeError):
    """Raised after a completed checkpoint when resident memory reaches the guard mark.

    JAX executable caches are cleared by ``release_fit_memory``, but PyTensor's
    native Numba compilation cache cannot be unloaded from a running
    interpreter.  The CLI re-execs the identical command; atomic run/unit
    checkpoints make the restart a no-op for completed work.
    """


DEFAULT_MEMORY_RESTART_MB = 6000


def current_rss_mb() -> float | None:
    """Current resident set size in MiB from /proc/self/status (Linux)."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def release_fit_memory() -> None:
    """Release Python/JAX/glibc memory retained after a completed fit.

    Every target MAP arm uses pymc-extras' JAX backend.  JAX's executable cache
    and glibc arenas otherwise grow with the number of fitted graph instances
    until a long sweep is OOM-killed.  Clearing the caches changes no result;
    the next distinct graph is compiled again on demand.
    """
    import ctypes
    import gc
    import sys

    gc.collect()
    jax = sys.modules.get("jax")
    if jax is not None:
        try:
            jax.clear_caches()
        except Exception:
            pass
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except Exception:
        pass


def memory_restart_limit_mb() -> int | None:
    """RSS restart mark from NEXT_LOOP_MEMORY_RESTART_MB (0 disables)."""
    raw = (
        os.environ.get("NEXT_LOOP_MEMORY_RESTART_MB")
        or os.environ.get("VANGJA_MEMORY_RESTART_MB")
        or ""
    ).strip()
    if not raw:
        return DEFAULT_MEMORY_RESTART_MB
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MEMORY_RESTART_MB
    return value if value > 0 else None


def maybe_restart_for_memory(limit_mb: int | None = None) -> None:
    """Raise MemoryRestartRequired once RSS reaches the configured mark."""
    limit = memory_restart_limit_mb() if limit_mb is None else int(limit_mb)
    if limit is None or limit <= 0:
        return
    rss = current_rss_mb()
    if rss is not None and rss >= limit:
        raise MemoryRestartRequired(
            f"resident memory {rss:.0f} MB >= restart mark {limit} MB; "
            "restarting from saved checkpoints"
        )


@dataclass
class FitResult:
    model: TimeSeriesModel
    attempts: list[dict[str, Any]]
    diagnostics_ok: bool
    diagnostics_reason: str


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, str):
        return value
    try:
        return json_safe(value.item())
    except Exception:
        return str(value)


def mcmc_diagnostics_ok(diag: dict[str, Any] | None) -> tuple[bool, str]:
    if not isinstance(diag, dict):
        return False, "missing mcmc_diagnostics"
    if diag.get("error"):
        return False, f"diagnostics error: {diag['error']}"
    if diag.get("rhat_defined") is False:
        return False, "R-hat undefined (one chain)"
    checks = [
        ("max_r_hat", diag.get("max_r_hat"), lambda v: float(v) <= R_HAT_LIMIT, f"max R-hat <= {R_HAT_LIMIT}"),
        ("min_ess_bulk", diag.get("min_ess_bulk"), lambda v: float(v) >= ESS_BULK_LIMIT, f"min ESS bulk >= {ESS_BULK_LIMIT}"),
        ("min_ess_tail", diag.get("min_ess_tail"), lambda v: float(v) >= ESS_TAIL_LIMIT, f"min ESS tail >= {ESS_TAIL_LIMIT}"),
        ("min_bfmi", diag.get("min_bfmi"), lambda v: float(v) > BFMI_LIMIT, f"min BFMI > {BFMI_LIMIT}"),
        ("n_divergences", diag.get("n_divergences"), lambda v: int(v) == 0, "0 divergences"),
        (
            "n_max_tree_depth_hits",
            diag.get("n_max_tree_depth_hits"),
            lambda v: v is None or int(v) == 0,
            "0 max-tree-depth hits",
        ),
    ]
    reasons: list[str] = []
    for name, value, predicate, label in checks:
        if value is None:
            if name == "n_max_tree_depth_hits":
                continue
            reasons.append(f"{name} missing")
            continue
        try:
            if not predicate(value):
                reasons.append(f"{label} (got {value})")
        except (TypeError, ValueError):
            reasons.append(f"{name} invalid ({value!r})")
    return (not reasons), "; ".join(reasons) if reasons else "all convergence gates pass"


def fit_context_model(
    template: TimeSeriesModel,
    context_frame: pd.DataFrame,
    *,
    seed: int = 42,
    target_accept: float = 0.9,
    samples: int = 1000,
    tune: int = 1000,
    chains: int = 2,
    cores: int = 1,
    allow_convergence_retry: bool = True,
    retry_samples: int = 2000,
    retry_tune: int = 2000,
    progressbar: bool = False,
    scaler: str = "maxabs",
    scale_mode: str = "individual",
) -> FitResult:
    """Fit a long-context model with NUTS/nutpie, checking convergence gates.

    Attempt 1 uses the pre-registered budget; if it misses a gate and
    ``allow_convergence_retry`` is true, a fresh clone is fitted with doubled
    draws/tuning (matching the OPSD pilot repair) and both attempts are
    recorded.  No ADVI fallback is ever used for transfer priors.
    """
    attempts: list[dict[str, Any]] = []
    specs = [(samples, tune)]
    if allow_convergence_retry and (retry_samples, retry_tune) != (samples, tune):
        specs.append((retry_samples, retry_tune))
    last_model: TimeSeriesModel | None = None
    last_diag: dict[str, Any] | None = None
    last_ok = False
    last_reason = ""
    for idx, (n_samples, n_tune) in enumerate(specs, start=1):
        model = clone_model(template)
        start = time.perf_counter()
        model.fit(
            context_frame,
            scaler=scaler,
            scale_mode=scale_mode,
            method="nuts",
            nuts_sampler="nutpie",
            samples=int(n_samples),
            tune=int(n_tune),
            chains=int(chains),
            cores=int(cores),
            target_accept=target_accept,
            random_seed=int(seed),
            progressbar=progressbar,
            sigma_sd=0.5,
            sigma_pool_type="individual",
            sigma_shrinkage_strength=1,
        )
        elapsed = time.perf_counter() - start
        diag = model.fit_info.get("mcmc_diagnostics") if isinstance(model.fit_info, dict) else None
        ok, reason = mcmc_diagnostics_ok(diag)
        attempts.append(
            {
                "attempt": idx,
                "samples": int(n_samples),
                "tune": int(n_tune),
                "chains": int(chains),
                "target_accept": target_accept,
                "seed": int(seed),
                "elapsed_s": elapsed,
                "diagnostics_ok": ok,
                "diagnostics_reason": reason,
                "mcmc_diagnostics": diag,
            }
        )
        last_model, last_diag, last_ok, last_reason = model, diag, ok, reason
        if ok:
            break
    assert last_model is not None
    return FitResult(
        model=last_model,
        attempts=attempts,
        diagnostics_ok=last_ok,
        diagnostics_reason=last_reason,
    )


def fit_target_map(
    template: TimeSeriesModel,
    target_frame: pd.DataFrame,
    *,
    context_model: TimeSeriesModel | None = None,
    context_frame: pd.DataFrame | None = None,
    include_context_group: bool = False,
    use_transfer: bool = True,
    seed: int = 42,
    optimization_method: str = "L-BFGS-B",
    maxiter: int = 10000,
    progressbar: bool = False,
    scaler: str = "maxabs",
    scale_mode: str = "individual",
    map_starts: int = 1,
) -> TimeSeriesModel:
    model = clone_model(template)
    kwargs: dict[str, Any] = {
        "scaler": scaler,
        "scale_mode": scale_mode,
        "method": "mapx",
        "optimization_method": optimization_method,
        "maxiter": int(maxiter),
        "map_starts": int(map_starts),
        "random_seed": int(seed),
        "sigma_sd": 0.5,
        "sigma_pool_type": "individual",
        "sigma_shrinkage_strength": 1,
        "progressbar": progressbar,
    }
    if context_model is not None:
        kwargs["t_scale_params"] = context_model.t_scale_params
        if use_transfer:
            if context_model.trace is None:
                raise CommandError("context model has no posterior trace for transfer")
            kwargs["idata"] = context_model.trace
    if include_context_group:
        if context_frame is None or context_frame.empty:
            raise CommandError("include_context_group=True requires a non-empty context_frame")
        missing = {"ds", "y"} - set(context_frame.columns)
        if missing:
            raise CommandError(f"context_frame missing columns: {sorted(missing)}")
        kwargs["include_source_in_target"] = True
        kwargs["source_data"] = context_frame[["ds", "y"]].dropna().copy()
    model.fit(target_frame, **kwargs)
    if model.map_approx is None:
        raise CommandError("target MAP fit did not produce a map_approx")
    return model


def fit_target_nuts(
    template: TimeSeriesModel,
    target_frame: pd.DataFrame,
    *,
    context_model: TimeSeriesModel,
    context_frame: pd.DataFrame | None = None,
    include_context_group: bool = False,
    seed: int = 42,
    target_accept: float = 0.9,
    samples: int = 1000,
    tune: int = 1000,
    chains: int = 2,
    cores: int = 1,
    allow_convergence_retry: bool = True,
    retry_samples: int = 2000,
    retry_tune: int = 2000,
    progressbar: bool = False,
    scaler: str = "maxabs",
    scale_mode: str = "individual",
) -> FitResult:
    """Fit a target model with NUTS using a saved context posterior trace."""
    if context_model is None or getattr(context_model, "trace", None) is None:
        raise CommandError("target NUTS requires a context model with a posterior trace")
    attempts: list[dict[str, Any]] = []
    specs = [(int(samples), int(tune))]
    if allow_convergence_retry and (int(retry_samples), int(retry_tune)) != (int(samples), int(tune)):
        specs.append((int(retry_samples), int(retry_tune)))
    last_model: TimeSeriesModel | None = None
    last_ok = False
    last_reason = ""
    for idx, (n_samples, n_tune) in enumerate(specs, start=1):
        model = clone_model(template)
        start = time.perf_counter()
        fit_kwargs: dict[str, Any] = {
            "scaler": scaler,
            "scale_mode": scale_mode,
            "t_scale_params": context_model.t_scale_params,
            "idata": context_model.trace,
            "method": "nuts",
            "nuts_sampler": "nutpie",
            "samples": n_samples,
            "tune": n_tune,
            "chains": int(chains),
            "cores": int(cores),
            "target_accept": float(target_accept),
            "random_seed": int(seed),
            "progressbar": progressbar,
            "sigma_sd": 0.5,
            "sigma_pool_type": "individual",
            "sigma_shrinkage_strength": 1,
        }
        if include_context_group:
            if context_frame is None or context_frame.empty:
                raise CommandError("include_context_group=True requires a non-empty context_frame")
            missing = {"ds", "y"} - set(context_frame.columns)
            if missing:
                raise CommandError(f"context_frame missing columns: {sorted(missing)}")
            fit_kwargs["include_source_in_target"] = True
            fit_kwargs["source_data"] = context_frame[["ds", "y"]].dropna().copy()
        model.fit(target_frame, **fit_kwargs)
        elapsed = time.perf_counter() - start
        diag = model.fit_info.get("mcmc_diagnostics") if isinstance(model.fit_info, dict) else None
        ok, reason = mcmc_diagnostics_ok(diag)
        attempts.append(
            {
                "attempt": idx,
                "samples": n_samples,
                "tune": n_tune,
                "chains": int(chains),
                "target_accept": float(target_accept),
                "seed": int(seed),
                "elapsed_s": elapsed,
                "diagnostics_ok": ok,
                "diagnostics_reason": reason,
                "mcmc_diagnostics": diag,
            }
        )
        last_model, last_ok, last_reason = model, ok, reason
        if ok:
            break
    assert last_model is not None
    return FitResult(model=last_model, attempts=attempts, diagnostics_ok=last_ok, diagnostics_reason=last_reason)


def load_trace_npz(path: Path) -> Any:
    """Reconstruct an ArviZ InferenceData posterior from a saved trace npz.

    Only posterior variables are needed for transfer/audit analyses; the
    original chain/draw ordering is preserved.
    """
    import arviz as az
    import xarray as xr

    data = np.load(path)
    vars_dict: dict[str, Any] = {}
    for key in data.files:
        if not key.startswith("posterior__"):
            continue
        name = key[len("posterior__") :]
        arr = np.asarray(data[key])
        safe = "".join(ch if ch.isalnum() else "_" for ch in name)
        if arr.ndim >= 2:
            dims = ["chain", "draw"] + [f"dim_{i}_{safe}" for i in range(arr.ndim - 2)]
        elif arr.ndim == 1:
            # one-dimensional saved arrays are treated as a single chain/draw
            arr = arr.reshape(1, -1)
            dims = ["chain", "draw"]
        else:
            arr = arr.reshape(1, 1)
            dims = ["chain", "draw"]
        vars_dict[name] = (tuple(dims), arr)
    ds = xr.Dataset(vars_dict)
    # ArviZ 1.x is DataTree-based; use the documented fixture constructor so
    # `idata["posterior"]` and `.posterior` both work in Vangja.
    return az.InferenceData(xr.Dataset(), children={"posterior": xr.DataTree(ds)})


def _scale_for_group(model: TimeSeriesModel, group_code: int) -> tuple[float, float]:
    yp = model.y_scale_params
    if isinstance(yp, dict) and "scaler" not in yp:
        params = yp[int(group_code)]
    else:
        params = yp
    y_min = float(params["y_min"])
    y_max = float(params["y_max"])
    return y_min, y_max - y_min


def unscale_values(model: TimeSeriesModel, group_code: int, scaled_values: Any) -> np.ndarray:
    y_min, scale = _scale_for_group(model, group_code)
    return np.asarray(scaled_values, dtype=float) * scale + y_min


def predict_scaled(
    model: TimeSeriesModel,
    future: pd.DataFrame,
) -> np.ndarray:
    """Return group×time predictions in scaled units (mean for MCMC/VI)."""
    frame = future[["ds", "t"]].copy()
    pred = model._predict(frame, model.method, model.map_approx, model.trace)
    return np.asarray(pred, dtype=float)


def make_future_frame(
    model: TimeSeriesModel,
    origin: str | pd.Timestamp,
    horizon: int,
    *,
    freq: str = "D",
) -> pd.DataFrame:
    dates = pd.date_range(pd.Timestamp(origin), periods=int(horizon), freq=freq)
    ds_min = pd.Timestamp(model.t_scale_params["ds_min"])
    ds_max = pd.Timestamp(model.t_scale_params["ds_max"])
    t = (dates - ds_min) / (ds_max - ds_min)
    return pd.DataFrame({"ds": dates, "t": np.asarray(t, dtype=float)})


def training_fit_dataframe(
    model: TimeSeriesModel,
    *,
    selected_units: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Return per-observation in-sample actual/fit rows in original units."""
    data = model.data.copy().reset_index(drop=True)
    pred = predict_scaled(model, data[["ds", "t"]].copy())
    group_codes = np.asarray(model.group, dtype=int)
    rows: list[dict[str, Any]] = []
    wanted = set(selected_units) if selected_units is not None else None
    for i in range(len(data)):
        group_code = int(group_codes[i])
        series_name = str(data["series"].iloc[i])
        if wanted is not None and series_name not in wanted:
            continue
        y_scaled = float(data["y"].iloc[i])
        yhat_scaled = float(pred[group_code, i])
        y_actual = float(unscale_values(model, group_code, y_scaled))
        y_fit = float(unscale_values(model, group_code, yhat_scaled))
        rows.append(
            {
                "series": series_name,
                "ds": pd.Timestamp(data["ds"].iloc[i]),
                "y_actual": y_actual,
                "y_fit": y_fit,
                "residual": y_fit - y_actual,
            }
        )
    return pd.DataFrame(rows)


def training_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for series_name, sub in frame.groupby("series", sort=True):
        y = sub["y_actual"].to_numpy(dtype=float)
        yhat = sub["y_fit"].to_numpy(dtype=float)
        if len(y) == 0:
            continue
        sse = float(np.sum((y - yhat) ** 2))
        sst = float(np.sum((y - y.mean()) ** 2))
        rows.append(
            {
                "series": str(series_name),
                "n_train": int(len(y)),
                "train_r2": float(1.0 - sse / sst) if sst > 0 else float("nan"),
                "train_mae": float(np.mean(np.abs(y - yhat))),
                "train_rmse": float(np.sqrt(np.mean((y - yhat) ** 2))),
                "train_bias": float(np.mean(yhat - y)),
                "train_rmse_over_mean": float(
                    np.sqrt(np.mean((y - yhat) ** 2)) / np.mean(y)
                )
                if np.mean(y) != 0
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _beta_for_group(raw: Any, group_code: int, n_coeffs: int) -> np.ndarray:
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.shape[-1] == n_coeffs:
        if arr.ndim == 1:
            return arr.reshape(n_coeffs)
        return arr.reshape(-1, n_coeffs)[group_code]
    if arr.ndim == 1:
        if arr.size == n_coeffs:
            return arr.reshape(n_coeffs)
        return np.atleast_1d(arr[group_code]).reshape(n_coeffs)
    return arr.reshape(-1, n_coeffs)[group_code]


def _find_leaf(model: TimeSeriesModel, cls_name: str, *, period: float | None = None):
    for leaf in model._get_leaf_components():
        if type(leaf).__name__ != cls_name:
            continue
        if period is not None and hasattr(leaf, "period"):
            if abs(float(leaf.period) - float(period)) > 1e-6:
                continue
        return leaf
    return None


def annual_component_raw(
    model: TimeSeriesModel,
    dates: pd.DatetimeIndex | pd.Series,
    *,
    group_code: int = 0,
    is_context: bool = False,
    apply_constant: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluate the annual Fourier component (and target UniformConstant) raw."""
    frame = pd.DataFrame({"ds": pd.to_datetime(dates)})
    leaf = _find_leaf(model, "FourierSeasonality", period=365.25)
    if leaf is None:
        raise CommandError("model has no annual FourierSeasonality (period=365.25)")
    n_coeffs = 2 * int(leaf.series_order)
    beta_key = f"fs_{leaf.model_idx} - beta"
    beta_mean_info = None
    if is_context:
        if model.trace is None or beta_key not in model.trace.posterior:
            raise CommandError(f"context trace lacks {beta_key!r}")
        draws = model.trace.posterior[beta_key].to_numpy()
        beta_mean_info = draws.mean(axis=(0, 1))
        beta = _beta_for_group(beta_mean_info, group_code, n_coeffs)
    else:
        source = None
        if model.map_approx and beta_key in model.map_approx:
            source = model.map_approx[beta_key]
        elif model.map_approx and f"prior_{beta_key}" in model.map_approx:
            source = model.map_approx[f"prior_{beta_key}"]
        elif model.trace is not None and beta_key in model.trace.posterior:
            source = model.trace.posterior[beta_key].to_numpy().mean(axis=(0, 1))
        if source is None:
            raise CommandError(f"target model lacks {beta_key!r}")
        beta = _beta_for_group(source, group_code, n_coeffs)
    x = leaf._fourier_series(frame)
    curve_scaled = np.asarray(x @ beta, dtype=float)
    y_min, scale = _scale_for_group(model, group_code)
    curve_raw = unscale_values(model, group_code, curve_scaled) - y_min
    uc_val = None
    if apply_constant and not is_context:
        uc_leaf = _find_leaf(model, "UniformConstant")
        if uc_leaf is not None:
            c_key = f"uc_{uc_leaf.model_idx} - c"
            raw_c = None
            if model.map_approx and c_key in model.map_approx:
                raw_c = model.map_approx[c_key]
            elif model.trace is not None and c_key in model.trace.posterior:
                raw_c = model.trace.posterior[c_key].to_numpy().mean(axis=(0, 1))
            if raw_c is not None:
                arr_c = np.asarray(raw_c, dtype=float)
                if arr_c.ndim == 0:
                    uc_val = float(arr_c)
                elif arr_c.size == 1:
                    uc_val = float(arr_c.reshape(-1)[0])
                else:
                    uc_val = float(arr_c.reshape(-1)[group_code])
                curve_raw = curve_raw * uc_val
    meta = {
        "period": float(leaf.period),
        "series_order": int(leaf.series_order),
        "beta": beta.tolist(),
        "uniform_constant": uc_val,
        "y_min": float(y_min),
        "y_scale": float(scale),
        "amplitude": float(curve_raw.max() - curve_raw.min()),
        "peak_date": pd.Timestamp(frame["ds"].iloc[int(np.argmax(curve_raw))]).strftime("%Y-%m-%d"),
        "trough_date": pd.Timestamp(frame["ds"].iloc[int(np.argmin(curve_raw))]).strftime("%Y-%m-%d"),
    }
    return curve_raw, meta


def peak_month(date_str: str) -> str:
    return pd.Timestamp(date_str).strftime("%b %d")


def save_trace_npz(model: TimeSeriesModel, path: Path) -> dict[str, Any]:
    """Persist posterior draws (and sample stats if present) without pickling.

    The archive is written to a sibling temporary file and atomically renamed,
    so an interrupted fit cannot leave a valid-looking partial checkpoint.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    if model.trace is not None:
        for var in model.trace.posterior.data_vars:
            arrays[f"posterior__{var}"] = np.asarray(model.trace.posterior[var].values)
        if "sample_stats" in model.trace:
            for var in model.trace.sample_stats.data_vars:
                arrays[f"sample_stats__{var}"] = np.asarray(model.trace.sample_stats[var].values)
    import os
    import tempfile

    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return {
        "path": str(path),
        "variables": sorted(arrays),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def trace_summary(model: TimeSeriesModel) -> dict[str, Any]:
    if model.trace is None:
        return {"available": False}
    import arviz as az

    summary = az.summary(model.trace)
    records = json_safe(summary.reset_index().to_dict(orient="records"))
    return {
        "available": True,
        "variables": records,
        "n_chains": int(model.trace.posterior.sizes.get("chain", 0)),
        "n_draws": int(model.trace.posterior.sizes.get("draw", 0)),
    }


def map_approx_json(model: TimeSeriesModel) -> dict[str, Any]:
    if model.map_approx is None:
        return {}
    return {str(k): json_safe(v) for k, v in model.map_approx.items()}


def map_params_summary(model: TimeSeriesModel) -> dict[str, Any]:
    if model.map_approx is None:
        return {}
    out: dict[str, Any] = {}
    for key, value in model.map_approx.items():
        arr = np.asarray(value, dtype=float)
        out[str(key)] = {
            "shape": list(arr.shape),
            "min": float(arr.min()) if arr.size else None,
            "max": float(arr.max()) if arr.size else None,
            "mean": float(arr.mean()) if arr.size else None,
            "flat": arr.reshape(-1).tolist(),
        }
    return out


def fit_manifest_base(
    *,
    design_hashes: dict[str, str],
    provenance: dict[str, Any],
    command: str,
) -> dict[str, Any]:
    from .common import utc_now

    return {
        "command": command,
        "created_at": utc_now(),
        "design_hashes": design_hashes,
        "provenance": provenance,
    }


def save_json(path: Path, payload: Any) -> None:
    from .common import write_json_atomic

    write_json_atomic(path, json_safe(payload))


def save_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
