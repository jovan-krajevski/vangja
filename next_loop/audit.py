"""Supplemental pre-registered audit suite for new-loop datasets.

The core ``/run`` grid (five Vangja comparators: transfer + hierarchical,
transfer only, hierarchical without transfer, target-only without transfer,
and full-history reference, plus baselines) is saved per origin.  This module
adds the audit-required artifacts without changing the approved model/design:

* descriptors from training-only data;
* parametric-transfer arm and covariance summaries;
* seasonal-cap-off ablation and seasonal diagnostics;
* repeated-seed headline MAP fits;
* MAP multi-start diagnostics on a pre-registered representative panel;
* scaling-transform sensitivity on the representative panel;
* context-type arms X/P/A/N/S on the representative panel;
* target NUTS posterior-predictive calibration on the representative panel;
* a small synthetic mechanism probe;
* audit manifest/failures/inventory.

All extra fits use the saved context traces where possible; context arms,
alternative scaling and the synthetic probe require their own context fits.
The suite is checkpointed per artifact and safe to resume.  It never changes
or overwrites the core ``/run`` metrics, forecasts, cells or manifests.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .common import utc_now
from .metrics import aggregate_rel_mae, compute_unit_metrics
from .model_spec import (
    clone_model,
    force_individual_pooling,
    model_component_summary,
    strip_transfer,
)
from .registry import (
    DatasetSpec,
    min_context_obs,
    min_horizon_obs,
    min_train_obs,
    train_days as spec_train_days,
)
from .target_transform import (
    inverse_target_series,
    normalize_target_transform,
    transform_target_frame,
)
from .runtime import (
    CommandError,
    annual_component_raw,
    fit_context_model,
    fit_target_map,
    fit_target_nuts,
    json_safe,
    load_trace_npz,
    map_approx_json,
    map_params_summary,
    maybe_restart_for_memory,
    predict_scaled,
    release_fit_memory,
    save_json,
    save_trace_npz,
    sha256_file,
    trace_summary,
    unscale_values,
)
from .run_checkpoints import (
    apply_model_component_state,
    frame_digest,
    model_component_state,
)
from .workflow_state import stage_dir

AUDIT_SCHEMA = "vangja-next-audit/1"
AUDIT_PLAN_VERSION = "2026-12-20.2"
REPEATED_SEEDS = (42, 20240816, 7)
MULTISTART_STARTS = 5
REPRESENTATIVE_UNITS_PER_ORIGIN = 2


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def _json_load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _future_frame_for_model(model, origin: pd.Timestamp, horizon: int, freq: str) -> pd.DataFrame:
    dates = pd.date_range(origin, periods=int(horizon), freq=freq)
    ds_min = pd.Timestamp(model.t_scale_params["ds_min"])
    ds_max = pd.Timestamp(model.t_scale_params["ds_max"])
    return pd.DataFrame(
        {
            "ds": dates,
            "t": np.asarray((dates - ds_min) / (ds_max - ds_min), dtype=float),
        }
    )


def _group_code_for_series(model, series_name: str) -> int:
    for code, name in getattr(model, "groups_", {}).items():
        if str(name) == str(series_name):
            return int(code)
    if len(getattr(model, "groups_", {})) == 1:
        return int(next(iter(model.groups_.keys())))
    if getattr(model, "n_groups", 1) == 1:
        return 0
    raise CommandError(f"series {series_name!r} not present in fitted model groups")


def _train_frame(full_target: pd.DataFrame, origin: pd.Timestamp, train_days: int = 91) -> pd.DataFrame:
    cutoff = origin - pd.Timedelta(days=1)
    start = origin - pd.Timedelta(days=train_days)
    frame = full_target[(full_target["ds"] >= start) & (full_target["ds"] <= cutoff)].copy()
    return frame.sort_values("ds").reset_index(drop=True)


def _obs_frame(full_target: pd.DataFrame, origin: pd.Timestamp, steps: int, freq: str = "D") -> pd.DataFrame:
    dates = pd.date_range(origin, periods=int(steps), freq=freq)
    end = dates[-1] if len(dates) else origin
    return full_target[(full_target["ds"] >= origin) & (full_target["ds"] <= end)].copy().sort_values("ds").reset_index(drop=True)


def _context_window(origin: pd.Timestamp, spec: DatasetSpec | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    years = None
    if spec is not None:
        years = spec.extra.get("context_years")
    if years is None:
        years = 5
    return origin - pd.DateOffset(years=int(years)), origin - pd.Timedelta(days=1)


def _context_t_scale(origin: pd.Timestamp, context_frame: pd.DataFrame | None = None, spec: DatasetSpec | None = None) -> dict[str, pd.Timestamp]:
    if context_frame is not None and len(context_frame):
        return {
            "ds_min": pd.Timestamp(pd.to_datetime(context_frame["ds"]).min()),
            "ds_max": pd.Timestamp(pd.to_datetime(context_frame["ds"]).max()),
        }
    start, end = _context_window(origin, spec)
    return {"ds_min": pd.Timestamp(start), "ds_max": pd.Timestamp(end)}


def _scale_from_frame(frame: pd.DataFrame) -> dict[str, Any]:
    y = frame["y"].to_numpy(dtype=float)
    return {"scaler": "maxabs", "y_min": 0.0, "y_max": float(np.nanmax(np.abs(y))) if len(y) else 1.0}


def _fake_context_model(trace, context_frame: pd.DataFrame, spec: DatasetSpec | None = None):
    return SimpleNamespace(trace=trace, t_scale_params=_context_t_scale(pd.Timestamp(context_frame["ds"].max()) + pd.Timedelta(days=1), context_frame, spec))


def _assign_single_group(model, code: str) -> None:
    _assign_groups(model, {0: code})


def _assign_groups(model, groups: dict[int, str]) -> None:
    model._assign_model_idx({})
    norm = {int(k): str(v) for k, v in groups.items()}
    for leaf in model._get_leaf_components():
        leaf.groups_ = dict(norm)
        leaf.n_groups = len(norm)
    model.groups_ = dict(norm)
    model.n_groups = len(norm)


def _reconstruct_context_model(template, code: str, context_frame: pd.DataFrame, trace, spec: DatasetSpec | None = None):
    model = clone_model(template)
    _assign_single_group(model, code)
    model.y_scale_params = {0: _scale_from_frame(context_frame)}
    model.t_scale_params = _context_t_scale(pd.Timestamp(context_frame["ds"].max()) + pd.Timedelta(days=1), context_frame, spec)
    model.trace = trace
    model.map_approx = None
    model.method = "nuts"
    model.data = context_frame.copy()
    return model


def _reconstruct_target_map_model(
    template,
    code: str,
    train_frame: pd.DataFrame,
    origin: pd.Timestamp,
    map_approx: dict[str, Any],
    *,
    payload: dict[str, Any] | None = None,
    spec: DatasetSpec | None = None,
    target_transform: str = "none",
):
    model = clone_model(template)
    payload = payload or {}
    groups_raw = payload.get("groups") if isinstance(payload, dict) else None
    if isinstance(groups_raw, dict) and groups_raw:
        groups = {int(k): str(v) for k, v in groups_raw.items()}
        _assign_groups(model, groups)
        gcode = next((int(k) for k, v in groups.items() if str(v) == str(code)), 0)
        ysp = payload.get("y_scale_params")
        if isinstance(ysp, dict) and str(gcode) in ysp:
            model.y_scale_params = {int(k): v for k, v in ysp.items()}
        elif isinstance(ysp, dict) and "scaler" in ysp:
            model.y_scale_params = ysp
        else:
            fit_train = transform_target_frame(train_frame, target_transform)
            model.y_scale_params = {int(k): _scale_from_frame(fit_train) for k in groups}
        tsp = payload.get("t_scale_params")
        if isinstance(tsp, dict) and "ds_min" in tsp:
            model.t_scale_params = {k: pd.Timestamp(v) for k, v in tsp.items()}
        else:
            model.t_scale_params = _context_t_scale(origin, None, spec)
    else:
        _assign_single_group(model, code)
        fit_train = transform_target_frame(train_frame, target_transform)
        model.y_scale_params = {0: _scale_from_frame(fit_train)}
        model.t_scale_params = _context_t_scale(origin, None, spec)
    apply_model_component_state(model, payload.get("component_state"))
    model.map_approx = {str(k): np.asarray(v, dtype=float) for k, v in map_approx.items()}
    model.trace = None
    model.method = "mapx"
    model.data = transform_target_frame(train_frame, target_transform).copy()
    return model


def _evaluate_model(
    model,
    full_target: pd.DataFrame,
    origin: pd.Timestamp,
    horizon_cases: list[tuple[str, int]],
    code: str,
    config: str,
    train_frame: pd.DataFrame,
    freq: str,
    metric_rows: list[dict[str, Any]],
    failure_rows: list[dict[str, Any]],
    target_transform: str = "none",
    spec: DatasetSpec | None = None,
) -> None:
    origin_label = origin.strftime("%Y-%m-%d")
    train_y = train_frame["y"].to_numpy(dtype=float)
    for hkey, steps in horizon_cases:
        obs = _obs_frame(full_target, origin, steps, freq)
        min_obs = min_horizon_obs(spec, steps)
        if len(obs) < min_obs:
            continue
        try:
            future = _future_frame_for_model(model, origin, steps, freq)
            group_code = _group_code_for_series(model, code)
            pred_scaled = predict_scaled(model, future)[group_code]
            raw = unscale_values(model, group_code, pred_scaled)
            raw = inverse_target_series(raw, target_transform)
            forecast = pd.Series(np.asarray(raw, dtype=float), index=pd.DatetimeIndex(future["ds"]))
            obs_dates = pd.DatetimeIndex(pd.to_datetime(obs["ds"]))
            yhat = forecast.reindex(obs_dates).to_numpy(dtype=float)
            if not np.all(np.isfinite(yhat)):
                raise ValueError("non-finite audit forecast on observed test dates")
            row = compute_unit_metrics(
                obs["y"].to_numpy(dtype=float),
                yhat,
                train_y,
                series=code,
                origin=origin_label,
                horizon=hkey,
                method=config,
            )
            row["fallback"] = False
            row["fallback_reason"] = ""
            metric_rows.append(row)
        except Exception as exc:  # noqa: BLE001
            failure_rows.append(
                {
                    "origin": origin_label,
                    "series": code,
                    "stage": "audit_forecast",
                    "method": config,
                    "horizon": hkey,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )


def _annual_fourier_leaf(template):
    for leaf in template._get_leaf_components():
        if type(leaf).__name__ == "FourierSeasonality" and abs(float(getattr(leaf, "period", 0)) - 365.25) < 1e-6:
            return leaf
    return None


def _variant_template(target_template, variant: str):
    model = clone_model(target_template)
    leaf = _annual_fourier_leaf(model)
    if leaf is None:
        raise CommandError("target model has no annual Fourier component")
    if variant == "parametric":
        for component in model._get_leaf_components():
            if getattr(component, "tune_method", None) == "prior_from_idata":
                component.tune_method = "parametric"
            if getattr(component, "delta_tune_method", None) == "prior_from_idata":
                component.delta_tune_method = "parametric"
    elif variant == "cap_off":
        leaf.loss_factor_for_tune = 0.0
    elif variant == "trend_off":
        trend_leaves = [
            component for component in model._get_leaf_components()
            if type(component).__name__ == "LinearTrend"
        ]
        if not trend_leaves:
            raise CommandError("target model has no LinearTrend component")
        for component in trend_leaves:
            component.loss_factor_for_tune = 0.0
    else:
        raise ValueError(f"unknown target variant {variant}")
    return model


def _fit_extra_target(
    target_template,
    train_frame: pd.DataFrame,
    ctx_model,
    code: str,
    *,
    context_frame: pd.DataFrame | None = None,
    include_context_group: bool = True,
    variant: str | None = None,
    seed: int = 42,
    scaler: str = "maxabs",
    scale_mode: str = "individual",
    map_starts: int = 1,
    target_transform: str = "none",
):
    template = _variant_template(target_template, variant) if variant else clone_model(target_template)
    train_for_fit = transform_target_frame(train_frame, target_transform)
    train_for_fit["series"] = code
    ctx_for_fit = (
        transform_target_frame(context_frame[["ds", "y"]].copy(), target_transform)
        if context_frame is not None
        else None
    )
    return fit_target_map(
        template,
        train_for_fit,
        context_model=ctx_model,
        context_frame=ctx_for_fit,
        include_context_group=include_context_group,
        use_transfer=True,
        seed=seed,
        scaler=scaler,
        scale_mode=scale_mode,
        map_starts=map_starts,
    )


# ---------------------------------------------------------------------------
# Panel selection / cells
# ---------------------------------------------------------------------------


def _core_cells(out_dir: Path, origin_plan, spec: DatasetSpec) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for origin_ts, horizon_cases in origin_plan:
        origin_label = origin_ts.strftime("%Y-%m-%d")
        origin_dir = out_dir / "cells" / origin_label
        if not origin_dir.is_dir():
            continue
        for code_dir in sorted(origin_dir.iterdir()):
            if not code_dir.is_dir():
                continue
            if not (code_dir / "context_trace_posterior.npz").is_file():
                continue
            if not (code_dir / "target_vangja_transfer.json").is_file():
                continue
            cells.append(
                {
                    "origin": origin_ts,
                    "origin_label": origin_label,
                    "code": code_dir.name,
                    "horizon_cases": list(horizon_cases),
                    "cell_dir": code_dir,
                }
            )
    return cells


def _representative_cells(all_cells: list[dict[str, Any]], spec: DatasetSpec) -> list[dict[str, Any]]:
    preferred = list(spec.default_representative_units)
    selected: list[dict[str, Any]] = []
    by_origin: dict[str, list[dict[str, Any]]] = {}
    for cell in all_cells:
        by_origin.setdefault(cell["origin_label"], []).append(cell)
    for origin_label in sorted(by_origin):
        cells = sorted(by_origin[origin_label], key=lambda c: c["code"])
        picked: list[dict[str, Any]] = []
        for code in preferred:
            match = next((c for c in cells if c["code"] == code), None)
            if match is not None:
                picked.append(match)
            if len(picked) >= REPRESENTATIVE_UNITS_PER_ORIGIN:
                break
        if len(picked) < REPRESENTATIVE_UNITS_PER_ORIGIN:
            for cell in cells:
                if cell["code"] not in {c["code"] for c in picked}:
                    picked.append(cell)
                if len(picked) >= REPRESENTATIVE_UNITS_PER_ORIGIN:
                    break
        selected.extend(picked)
    return selected


# ---------------------------------------------------------------------------
# Analysis implementations
# ---------------------------------------------------------------------------


def _fourier_cols(dates: pd.DatetimeIndex, period: float, order: int) -> np.ndarray:
    t = (dates - pd.Timestamp("1970-01-01")).days.to_numpy(dtype=float)
    cols = []
    for k in range(1, order + 1):
        cols.append(np.sin(2 * np.pi * k * t / period))
        cols.append(np.cos(2 * np.pi * k * t / period))
    return np.column_stack(cols)


def _r2_ols(X: np.ndarray, y: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    X1 = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    pred = X1 @ coef
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst <= 0:
        return float("nan")
    return float(1.0 - np.sum((y - pred) ** 2) / sst)


def _descriptor_row(code: str, origin: pd.Timestamp, train_frame: pd.DataFrame, context_frame: pd.DataFrame, freq_alias: str = "D") -> dict[str, Any]:
    dates = pd.DatetimeIndex(pd.to_datetime(train_frame["ds"]))
    y = train_frame["y"].to_numpy(dtype=float)
    t = (dates - dates.min()).days.to_numpy(dtype=float)
    t = t / (t.max() if t.max() > 0 else 1.0)
    annual = _fourier_cols(dates, 365.25, 3)
    weekly = _fourier_cols(dates, 7.0, 2)
    trend = t[:, None]
    if freq_alias == "D":
        r2_annual = _r2_ols(np.column_stack([trend, weekly, annual]), y) - _r2_ols(np.column_stack([trend, weekly]), y)
        r2_weekly = _r2_ols(np.column_stack([trend, annual, weekly]), y) - _r2_ols(np.column_stack([trend, annual]), y)
        r2_trend = _r2_ols(np.column_stack([annual, weekly, trend]), y) - _r2_ols(np.column_stack([annual, weekly]), y)
    else:
        r2_annual = _r2_ols(np.column_stack([trend, annual]), y) - _r2_ols(trend, y)
        r2_weekly = float("nan")
        r2_trend = _r2_ols(np.column_stack([annual, trend]), y) - _r2_ols(annual, y)
    # Context similarity: correlation of the annual seasonal profiles on the
    # target training calendar dates (training-only data).
    c_dates = pd.DatetimeIndex(pd.to_datetime(context_frame["ds"]))
    c_y = context_frame["y"].to_numpy(dtype=float)
    try:
        c_X = np.column_stack([np.ones(len(c_y)), _fourier_cols(c_dates, 365.25, 3)])
        c_coef, *_ = np.linalg.lstsq(c_X, c_y, rcond=None)
        c_curve = c_coef[1:] @ _fourier_cols(dates, 365.25, 3).T
        t_X = np.column_stack([np.ones(len(y)), annual])
        t_coef, *_ = np.linalg.lstsq(t_X, y, rcond=None)
        t_curve = t_coef[1:] @ annual.T
        if np.std(c_curve) > 1e-12 and np.std(t_curve) > 1e-12:
            sim = float(np.corrcoef(c_curve, t_curve)[0, 1])
        else:
            sim = float("nan")
        # Compare dimensionless relative amplitudes (each series normalized by
        # its training maxabs), not raw temperature vs MW units.
        c_amp_rel = float(np.std(c_curve) / max(float(np.max(np.abs(c_y))), 1e-12))
        t_amp_rel = float(np.std(t_curve) / max(float(np.max(np.abs(y))), 1e-12))
        amp_ratio = float(t_amp_rel / max(c_amp_rel, 1e-12))
    except Exception:
        sim = float("nan")
        amp_ratio = float("nan")
    return {
        "origin": origin.strftime("%Y-%m-%d"),
        "series": code,
        "r2_annual": float(r2_annual),
        "r2_weekly": float(r2_weekly),
        "r2_trend": float(r2_trend),
        "context_similarity": sim,
        "context_to_target_amp_ratio": amp_ratio,
        "n_train": int(len(y)),
    }


def _source_covariance_summary(trace_path: Path, origin_label: str, code: str) -> list[dict[str, Any]]:
    data = np.load(trace_path)
    rows: list[dict[str, Any]] = []
    for key in data.files:
        if not key.startswith("posterior__") or not key.endswith("- beta"):
            continue
        var = key[len("posterior__") :]
        arr = np.asarray(data[key], dtype=float)
        block = arr.reshape(-1, arr.shape[-1]) if arr.ndim >= 2 else arr.reshape(1, -1)
        cov = np.cov(block, rowvar=False, ddof=1)
        corr = np.corrcoef(block, rowvar=False)
        eig = np.linalg.eigvalsh(cov)
        offdiag = corr - np.diag(np.diag(corr)) if corr.ndim == 2 else np.zeros((1, 1))
        rows.append(
            {
                "origin": origin_label,
                "series": code,
                "variable": var,
                "size": int(block.shape[1]),
                "n_draws": int(block.shape[0]),
                "mean_abs_corr_offdiag": float(np.mean(np.abs(offdiag))) if offdiag.size else 0.0,
                "max_abs_corr_offdiag": float(np.max(np.abs(offdiag))) if offdiag.size else 0.0,
                "cov_condition_number": float(eig.max() / max(eig.min(), 1e-30)) if eig.size else float("nan"),
                "cov_min_eigenvalue": float(eig.min()) if eig.size else float("nan"),
                "covariance": cov.tolist(),
                "correlation": corr.tolist(),
            }
        )
    return rows


def _crps_sample(samples: np.ndarray, y: float) -> float:
    s = np.sort(np.asarray(samples, dtype=float))
    n = len(s)
    if n == 0:
        return float("nan")
    term1 = float(np.mean(np.abs(s - y)))
    # 0.5 * mean_{i,j}|x_i - x_j| using sorted formula
    idx = np.arange(n, dtype=float)
    term2 = float(np.sum((2 * idx - n + 1) * s) / (n * n))
    return term1 - term2


def _predictive_calibration(
    model,
    future: pd.DataFrame,
    actual: np.ndarray,
    *,
    seed: int,
    max_draws: int = 200,
    group_code: int = 0,
    target_transform: str = "none",
) -> tuple[dict[str, float], dict[str, Any]]:
    posterior = model.trace.posterior
    n_chains = int(posterior.sizes["chain"])
    n_saved = int(posterior.sizes["draw"])
    total = n_chains * n_saved
    rng = np.random.default_rng(int(seed))
    n_use = min(int(max_draws), total)
    flat = rng.choice(total, size=n_use, replace=False)
    ds_min = pd.Timestamp(model.t_scale_params["ds_min"])
    ds_max = pd.Timestamp(model.t_scale_params["ds_max"])
    frame = future[["ds", "t"]].copy()
    frame["t"] = (pd.to_datetime(frame["ds"]) - ds_min) / (ds_max - ds_min)
    y_min, scale = (0.0, 1.0)
    yp = model.y_scale_params
    if isinstance(yp, dict) and "scaler" not in yp:
        yp = yp.get(int(group_code), next(iter(yp.values())))
    y_min = float(yp["y_min"])
    scale = float(yp["y_max"]) - y_min
    sigma_values = posterior["sigma"].values if "sigma" in posterior.data_vars else None
    noise_rng = np.random.default_rng(int(seed) + 1)
    samples = np.empty((n_use, len(frame)), dtype=float)
    for j, flat_idx in enumerate(flat):
        ci, di = divmod(int(flat_idx), n_saved)
        draw_dict = {var: posterior[var].values[ci, di] for var in posterior.data_vars}
        pred = model._predict(frame.copy(), "mapx", draw_dict, None)
        arr = np.asarray(pred, dtype=float)
        if arr.ndim == 2:
            arr = arr[int(group_code)] if arr.shape[0] > int(group_code) else arr[0]
        mu_raw = arr * scale + y_min
        if sigma_values is not None:
            sig = np.asarray(sigma_values[ci, di], dtype=float).reshape(-1)
            sig_g = float(sig[int(group_code)]) if sig.size > int(group_code) else (float(sig[0]) if sig.size else 0.0)
            samples[j] = mu_raw + sig_g * scale * noise_rng.standard_normal(len(frame))
        else:
            samples[j] = mu_raw
    if target_transform != "none":
        samples = inverse_target_series(samples, target_transform)
    q025 = np.percentile(samples, 2.5, axis=0)
    q975 = np.percentile(samples, 97.5, axis=0)
    q50 = np.median(samples, axis=0)
    mean = np.mean(samples, axis=0)
    sd = np.std(samples, axis=0, ddof=1)
    crps = np.array([_crps_sample(samples[:, i], float(actual[i])) for i in range(len(actual))])
    pit = np.array([float(np.mean(samples[:, i] <= actual[i])) for i in range(len(actual))])
    log_scores = []
    for i in range(len(actual)):
        var = max(float(sd[i]) ** 2, 1e-12)
        log_scores.append(-0.5 * math.log(2 * math.pi * var) - 0.5 * (float(actual[i]) - float(mean[i])) ** 2 / var)
    metrics = {
        "n_obs": int(len(actual)),
        "n_draws": int(n_use),
        "coverage_95": float(np.mean((actual >= q025) & (actual <= q975))),
        "mean_interval_width_95": float(np.mean(q975 - q025)),
        "mae_median": float(np.mean(np.abs(actual - q50))),
        "rmse_median": float(np.sqrt(np.mean((actual - q50) ** 2))),
        "crps_mean": float(np.mean(crps)),
        "pit_mean": float(np.mean(pit)),
        "log_score_mean": float(np.mean(log_scores)),
    }
    arrays = {
        "ds": np.asarray(list(pd.DatetimeIndex(frame["ds"]).strftime("%Y-%m-%d")), dtype="U10"),
        "actual": np.asarray(actual, dtype=float),
        "median": q50,
        "q025": q025,
        "q975": q975,
        "samples": samples,
    }
    return metrics, arrays


def _peer_country(code: str, eligible_codes: Iterable[str]) -> str | None:
    try:
        from .adapters.opsd import CAPS
    except Exception:
        CAPS = {}
    others = sorted(c for c in eligible_codes if c != code)
    if not others:
        return None
    if code in CAPS:
        _, lat, lon = CAPS[code]
        best = None
        best_d = float("inf")
        for other in others:
            if other not in CAPS:
                continue
            _, lat2, lon2 = CAPS[other]
            d = math.hypot((lat - lat2) * 111.0, (lon - lon2) * 111.0 * math.cos(math.radians((lat + lat2) / 2)))
            if d < best_d:
                best, best_d = other, d
        if best is not None:
            return best
    return others[0]


def _synthetic_mechanism_probe(
    context_template,
    target_template,
    *,
    seed: int,
    out_dir: Path,
    failure_rows: list[dict[str, Any]],
    target_transform: str = "none",
) -> list[dict[str, Any]]:
    """Small known-mechanism probe: aligned vs phase-shifted context."""
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(seed))
    # Deterministic synthetic calendar: 3-year context, 91-day target train,
    # 91-day test horizon.
    origin = pd.Timestamp("2020-01-01")
    ctx_dates = pd.date_range("2017-01-01", "2019-12-31", freq="D")
    train_dates = pd.date_range(origin - pd.Timedelta(days=91), periods=91, freq="D")
    test_dates = pd.date_range(origin, periods=91, freq="D")

    def annual_curve(dates: pd.DatetimeIndex, phase: float = 0.0) -> np.ndarray:
        t = (dates - pd.Timestamp("1970-01-01")).days.to_numpy(dtype=float)
        return np.sin(2 * np.pi * t / 365.25 + phase)

    regimes = [
        ("aligned_shared", 0.0, 0.0),
        ("phase_shifted_null", 0.0, math.pi),
        ("weak_context_signal", 0.15, 0.0),
        ("opposite_context_signal", 0.0, math.pi),
    ]
    for name, ctx_amp, phase in regimes:
        try:
            c_curve = annual_curve(ctx_dates, phase)
            full_target_dates = pd.DatetimeIndex(list(train_dates) + list(test_dates))
            t_full = annual_curve(full_target_dates, 0.0)
            ctx_y = 10.0 + ctx_amp * c_curve + rng.normal(0, 0.02, len(ctx_dates))
            target_y = 100.0 + 12.0 * t_full + rng.normal(0, 0.5, len(full_target_dates))
            ctx_frame = pd.DataFrame({"ds": ctx_dates, "y": ctx_y})
            full_target = pd.DataFrame({"ds": full_target_dates, "y": target_y})
            train_frame_raw = full_target.iloc[: len(train_dates)].copy()
            train_frame = transform_target_frame(train_frame_raw, target_transform)
            train_frame["series"] = "SYN"
            test_actual = full_target.iloc[len(train_dates) :]["y"].to_numpy(dtype=float)
            ctx_fit = fit_context_model(context_template, ctx_frame, seed=seed, samples=1000, tune=1000, allow_convergence_retry=False)
            ctx_model = ctx_fit.model
            trans = fit_target_map(
                target_template,
                train_frame,
                context_model=ctx_model,
                context_frame=ctx_frame,
                include_context_group=True,
                use_transfer=True,
                seed=seed,
            )
            no_tr = fit_target_map(
                strip_transfer(target_template),
                train_frame,
                context_model=ctx_model,
                context_frame=ctx_frame,
                include_context_group=True,
                use_transfer=False,
                seed=seed,
            )
            fut = _future_frame_for_model(trans, origin, 91, "D")
            def forecast(model):
                pred = predict_scaled(model, fut)[_group_code_for_series(model, "SYN")]
                raw = unscale_values(model, _group_code_for_series(model, "SYN"), pred)
                return inverse_target_series(raw, target_transform)
            yhat_t = forecast(trans)
            yhat_n = forecast(no_tr)
            mae_t = float(np.mean(np.abs(test_actual - yhat_t)))
            mae_n = float(np.mean(np.abs(test_actual - yhat_n)))
            rows.append(
                {
                    "regime": name,
                    "context_amplitude": float(ctx_amp),
                    "phase_shift_radians": float(phase),
                    "mae_transfer": mae_t,
                    "mae_notransfer": mae_n,
                    "ratio_transfer_over_notransfer": float(mae_t / max(mae_n, 1e-12)),
                    "context_convergence_ok": bool(ctx_fit.diagnostics_ok),
                    "context_convergence_reason": ctx_fit.diagnostics_reason,
                    "n_context": int(len(ctx_frame)),
                    "n_train": int(len(train_frame)),
                    "n_test": int(len(test_actual)),
                }
            )
        except Exception as exc:  # noqa: BLE001
            failure_rows.append(
                {
                    "origin": origin.strftime("%Y-%m-%d"),
                    "series": "SYN",
                    "stage": "mechanism_probe",
                    "method": name,
                    "horizon": "T1",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "tables" / "mechanism_summary.csv", index=False)
    return rows


def _optional_sha256(path: Path | None) -> str | None:
    """File sha256 when the artifact exists, otherwise ``None``."""
    if path is None or not path.is_file():
        return None
    return sha256_file(path)


def _model_fingerprint(model) -> Any:
    """Serializable component summary for the plan fingerprint."""
    try:
        return model_component_summary(model)
    except Exception:  # pragma: no cover - defensive for unusual templates
        return None


def _fingerprint_sha256(fingerprint: dict[str, Any]) -> str:
    """Stable sha256 of the canonical JSON form of the plan fingerprint."""
    text = json.dumps(
        fingerprint, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def audit_plan_fingerprint(
    *,
    spec: DatasetSpec,
    design_hashes: dict[str, str],
    target_transform: str,
    seed: int,
    origin_plan,
    all_cells: list[dict[str, Any]],
    rep_cells: list[dict[str, Any]],
    context_template,
    target_template,
    all_targets: dict[str, pd.DataFrame] | None = None,
    adapter=None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Deterministic fingerprint of every input that can change audit results.

    Includes the plan version, design hashes, seed/transform, origin and cell
    horizon cases, repeated-seed/multistart constants, template component
    configuration, core-cell artifact hashes, core metrics hash and
    target-data digests.  Two runs share a reusable audit directory only when
    this fingerprint matches exactly.
    """
    origins = [
        {
            "origin": pd.Timestamp(origin).strftime("%Y-%m-%d"),
            "horizons": [
                {"key": str(key), "steps": int(steps)} for key, steps in cases
            ],
        }
        for origin, cases in origin_plan
    ]
    cells: list[dict[str, Any]] = []
    for cell in all_cells:
        cell_dir = Path(cell["cell_dir"])
        cells.append(
            {
                "origin": str(cell["origin_label"]),
                "series": str(cell["code"]),
                "horizons": [
                    {"key": str(key), "steps": int(steps)}
                    for key, steps in cell.get("horizon_cases", [])
                ],
                "context_trace_sha256": _optional_sha256(
                    cell_dir / "context_trace_posterior.npz"
                ),
                "target_vangja_transfer_sha256": _optional_sha256(
                    cell_dir / "target_vangja_transfer.json"
                ),
            }
        )
    target_data: dict[str, str | None] | None = None
    if all_targets is not None:
        target_data = {}
        for code, frame in sorted(all_targets.items(), key=lambda item: str(item[0])):
            try:
                target_data[str(code)] = frame_digest(frame)
            except Exception:  # pragma: no cover - defensive for partial frames
                target_data[str(code)] = None
    spec_extra = json.loads(json.dumps(json_safe(dict(spec.extra))))
    return {
        "schema": AUDIT_SCHEMA,
        "plan_version": AUDIT_PLAN_VERSION,
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "design_hashes": {key: str(value) for key, value in sorted(design_hashes.items())},
        "target_transform": target_transform,
        "seed": int(seed),
        "repeated_seeds": [int(value) for value in REPEATED_SEEDS],
        "multistart_starts": int(MULTISTART_STARTS),
        "representative_units_per_origin": int(REPRESENTATIVE_UNITS_PER_ORIGIN),
        "spec": {
            "freq_alias": spec.freq_alias,
            "pooling_regime": spec.pooling_regime,
            "train_days": int(spec_train_days(spec)),
            "context_years": spec.extra.get("context_years"),
            "min_train_obs": int(min_train_obs(spec)),
            "min_context_obs": int(min_context_obs(spec)),
            "default_representative_units": [
                str(unit) for unit in spec.default_representative_units
            ],
            "extra": spec_extra,
        },
        "origin_plan": origins,
        "cells": cells,
        "representative_cells": [
            {"origin": str(cell["origin_label"]), "series": str(cell["code"])}
            for cell in rep_cells
        ],
        "core_metrics_sha256": _optional_sha256(
            (Path(out_dir) / "metrics.csv") if out_dir is not None else None
        ),
        "target_data_sha256": target_data,
        "context_template": _model_fingerprint(context_template),
        "target_template": _model_fingerprint(target_template),
    }


def _audit_plan_matches(
    plan: Any, fingerprint: dict[str, Any], fingerprint_sha256: str
) -> bool:
    """True only when an existing plan.json records the exact current inputs."""
    if not isinstance(plan, dict):
        return False
    if plan.get("plan_fingerprint") != fingerprint:
        return False
    if plan.get("plan_fingerprint_sha256") != fingerprint_sha256:
        return False
    # Also reject a hand-edited/inconsistent plan whose displayed fields no
    # longer agree with the fingerprint.
    for key in (
        "schema",
        "plan_version",
        "dataset_id",
        "slug",
        "design_hashes",
        "target_transform",
        "seed",
    ):
        if plan.get(key) != fingerprint.get(key):
            return False
    return True


def _archive_stale_audit_dir(out_dir: Path, audit_dir: Path) -> Path:
    """Move a stale audit tree aside without deleting evidence."""
    archive_root = out_dir / "audit_archive"
    archive_root.mkdir(parents=True, exist_ok=True)
    stamp = utc_now().replace("-", "").replace(":", "")
    candidate = archive_root / f"audit_{stamp}"
    counter = 1
    while candidate.exists():
        candidate = archive_root / f"audit_{stamp}_{counter}"
        counter += 1
    shutil.move(str(audit_dir), str(candidate))
    return candidate


def run_audit_suite(
    *,
    root_path: Path,
    spec: DatasetSpec,
    out_dir: Path,
    origin_plan,
    context_template,
    target_template,
    all_targets: dict[str, pd.DataFrame],
    adapter,
    design_hashes: dict[str, str],
    seed: int = 42,
    resume: bool = True,
) -> dict[str, Any]:
    """Generate the supplemental audit artifact tree under ``out_dir/audit``."""
    audit_dir = out_dir / "audit"
    started = time.perf_counter()
    target_transform = normalize_target_transform(getattr(adapter, "target_transform", "none"))
    all_cells = _core_cells(out_dir, origin_plan, spec)
    rep_cells = _representative_cells(all_cells, spec)
    plan_fingerprint = audit_plan_fingerprint(
        spec=spec,
        design_hashes=design_hashes,
        target_transform=target_transform,
        seed=seed,
        origin_plan=origin_plan,
        all_cells=all_cells,
        rep_cells=rep_cells,
        context_template=context_template,
        target_template=target_template,
        all_targets=all_targets,
        adapter=adapter,
        out_dir=out_dir,
    )
    plan_fingerprint_sha256 = _fingerprint_sha256(plan_fingerprint)
    archived_stale_audit: Path | None = None
    if audit_dir.is_dir() and any(audit_dir.iterdir()):
        existing_plan = None
        if (audit_dir / "plan.json").is_file():
            try:
                existing_plan = _json_load(audit_dir / "plan.json")
            except (OSError, ValueError):
                existing_plan = None
        if not _audit_plan_matches(
            existing_plan, plan_fingerprint, plan_fingerprint_sha256
        ):
            # A changed design/plan/core input makes every saved audit cell
            # untrustworthy.  Preserve it as evidence, then run fresh; no
            # stale artifact may be reused.
            archived_stale_audit = _archive_stale_audit_dir(out_dir, audit_dir)
    tables_dir = audit_dir / "tables"
    cells_dir = audit_dir / "cells"
    for d in (audit_dir, tables_dir, cells_dir):
        d.mkdir(parents=True, exist_ok=True)
    plan = {
        "schema": AUDIT_SCHEMA,
        "plan_version": AUDIT_PLAN_VERSION,
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "design_hashes": design_hashes,
        "target_transform": target_transform,
        "seed": int(seed),
        "repeated_seeds": list(REPEATED_SEEDS),
        "multistart_starts": int(MULTISTART_STARTS),
        "plan_fingerprint": plan_fingerprint,
        "plan_fingerprint_sha256": plan_fingerprint_sha256,
        "archived_stale_audit": (
            archived_stale_audit.relative_to(out_dir).as_posix()
            if archived_stale_audit is not None
            else None
        ),
        "representative_cells": [
            {"origin": c["origin_label"], "series": c["code"]} for c in rep_cells
        ],
        "all_core_cells": [
            {"origin": c["origin_label"], "series": c["code"]} for c in all_cells
        ],
        "scope": {
            "parametric_transfer": "all_core_cells",
            "cap_off_ablation": "all_core_cells",
            "trend_off_ablation": "all_core_cells where the approved target trend has active transfer regularisation",
            "repeated_seeds": "all_core_cells (extra seeds)",
            "covariance_source_summary": "all_core_cells",
            "descriptors": "all_core_cells",
            "seasonal_diagnostics": "all_core_cells",
            "scaling_sensitivity": "representative_cells",
            "context_replacement_controls": "representative_cells (peer, aggregate, phase-shifted null, and temporal-self context series subject to available pre-origin history and minimum length)",
            "target_nuts_calibration": "representative_cells",
            "map_multistart": "representative_cells",
            "mechanism_probe": "synthetic_known_mechanism",
        },
        "created_at": utc_now(),
    }
    save_json(audit_dir / "plan.json", plan)

    metric_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    descriptor_rows: list[dict[str, Any]] = []
    covariance_rows: list[dict[str, Any]] = []
    covariance_eval_rows: list[dict[str, Any]] = []
    seasonal_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    multistart_rows: list[dict[str, Any]] = []
    context_arm_rows: list[dict[str, Any]] = []
    scaling_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    context_cache: dict[tuple[str, str], pd.DataFrame] = {}
    is_shared = bool(getattr(adapter, "shared_context", False) or spec.pooling_regime == "shared")
    origin_panel_train: dict[str, pd.DataFrame] = {}
    if is_shared:
        by_origin_cells: dict[str, list[dict[str, Any]]] = {}
        for cell in all_cells:
            by_origin_cells.setdefault(cell["origin_label"], []).append(cell)
        for ol, cells in by_origin_cells.items():
            parts = []
            for c in cells:
                ft = all_targets[c["code"]].copy()
                ft["ds"] = pd.to_datetime(ft["ds"])
                tr = _train_frame(ft, c["origin"], train_days=spec_train_days(spec))
                parts.append(transform_target_frame(tr, target_transform).assign(series=c["code"]))
            if parts:
                origin_panel_train[ol] = pd.concat(parts, ignore_index=True).sort_values(["series", "ds"]).reset_index(drop=True)
    panel_target_cache: dict[tuple[Any, ...], Any] = {}

    def _panel_payload(model, arm: str, origin_label: str, code: str) -> dict[str, Any]:
        return {
            "arm": arm,
            "origin": origin_label,
            "unit": code,
            "target_transform": target_transform,
            "map_approx": map_approx_json(model),
            "map_summary": map_params_summary(model),
            "fit_info": model.fit_info,
            "groups": {str(k): str(v) for k, v in getattr(model, "groups_", {}).items()},
            "n_groups": int(getattr(model, "n_groups", 1)),
            "y_scale_params": json_safe(getattr(model, "y_scale_params", {})),
            "t_scale_params": json_safe(getattr(model, "t_scale_params", {})),
            "component_state": model_component_state(model),
        }

    def context_for(code: str, origin: pd.Timestamp) -> pd.DataFrame:
        key = (code, origin.strftime("%Y-%m-%d"))
        if key not in context_cache:
            frame = adapter.load_context(code, origin)
            if frame.empty or pd.Timestamp(frame["ds"].max()) > origin - pd.Timedelta(days=1):
                raise CommandError(f"context frame missing or beyond cutoff for {code} at {origin.date()}")
            context_cache[key] = frame
        return context_cache[key]

    def core_map_approx(cell: dict[str, Any], arm: str = "vangja_transfer") -> dict[str, Any]:
        path = cell["cell_dir"] / f"target_{arm}.json"
        payload = _json_load(path)
        return payload.get("map_approx", {})

    # ---- descriptors, covariance summary, seasonal diagnostics over core cells ----
    for idx, cell in enumerate(all_cells, start=1):
        origin_ts = cell["origin"]
        code = cell["code"]
        full_target = all_targets[code].copy()
        full_target["ds"] = pd.to_datetime(full_target["ds"])
        train_frame = _train_frame(full_target, origin_ts, train_days=spec_train_days(spec))
        try:
            ctx_frame = context_for(code, origin_ts)
            descriptor_rows.append(_descriptor_row(code, origin_ts, train_frame, ctx_frame, spec.freq_alias))
        except Exception as exc:  # noqa: BLE001
            failure_rows.append({"origin": cell["origin_label"], "series": code, "stage": "descriptors", "method": "descriptor", "horizon": "", "reason": f"{type(exc).__name__}: {exc}"})
        try:
            covariance_rows.extend(_source_covariance_summary(cell["cell_dir"] / "context_trace_posterior.npz", cell["origin_label"], code))
        except Exception as exc:  # noqa: BLE001
            failure_rows.append({"origin": cell["origin_label"], "series": code, "stage": "covariance_summary", "method": "source_cov", "horizon": "", "reason": f"{type(exc).__name__}: {exc}"})
        try:
            trace = load_trace_npz(cell["cell_dir"] / "context_trace_posterior.npz")
            ctx_model = _reconstruct_context_model(context_template, code, ctx_frame, trace, spec)
            core_payload = _json_load(cell["cell_dir"] / "target_vangja_transfer.json")
            target_model = _reconstruct_target_map_model(target_template, code, train_frame, origin_ts, core_payload.get("map_approx", {}), payload=core_payload, spec=spec, target_transform=target_transform)
            grid_dates = pd.date_range("2017-01-01", "2017-12-31", freq=spec.freq_alias)
            c_curve, c_meta = annual_component_raw(ctx_model, grid_dates, group_code=0, is_context=True)
            t_curve, t_meta = annual_component_raw(target_model, grid_dates, group_code=_group_code_for_series(target_model, code), is_context=False)
            corr = float(np.corrcoef(c_curve, t_curve)[0, 1]) if np.std(c_curve) > 1e-12 and np.std(t_curve) > 1e-12 else float("nan")
            uc_val = None
            for leaf in target_template._get_leaf_components():
                if type(leaf).__name__ == "UniformConstant":
                    key = f"uc_{getattr(leaf, 'model_idx', 0)} - c"
                    if key in target_model.map_approx:
                        uc_val = float(np.asarray(target_model.map_approx[key]).reshape(-1)[0])
                    break
            seasonal_rows.append(
                {
                    "origin": cell["origin_label"],
                    "series": code,
                    "context_amplitude": float(c_meta["amplitude"]),
                    "target_amplitude": float(t_meta["amplitude"]),
                    "context_peak_date": c_meta["peak_date"],
                    "target_peak_date": t_meta["peak_date"],
                    "context_trough_date": c_meta["trough_date"],
                    "target_trough_date": t_meta["trough_date"],
                    "annual_curve_correlation": corr,
                    "uniform_constant": uc_val,
                }
            )
        except Exception as exc:  # noqa: BLE001
            failure_rows.append({"origin": cell["origin_label"], "series": code, "stage": "seasonal_diagnostics", "method": "annual", "horizon": "", "reason": f"{type(exc).__name__}: {exc}"})
        if idx % 25 == 0:
            print(f"[audit] {spec.dataset_id}: core-cell summaries {idx}/{len(all_cells)}", flush=True)

    pd.DataFrame(descriptor_rows).to_csv(tables_dir / "descriptors.csv", index=False)
    cov_df = pd.DataFrame(covariance_rows)
    if not cov_df.empty:
        cov_df.drop(columns=[c for c in ("covariance", "correlation") if c in cov_df.columns]).to_csv(tables_dir / "covariance_source_summary.csv", index=False)
    else:
        pd.DataFrame().to_csv(tables_dir / "covariance_source_summary.csv", index=False)
    pd.DataFrame(seasonal_rows).to_csv(tables_dir / "seasonal_diagnostics.csv", index=False)

    # ---- repeated seeds, parametric, cap-off over all core cells ----
    for idx, cell in enumerate(all_cells, start=1):
        origin_ts = cell["origin"]
        code = cell["code"]
        full_target = all_targets[code].copy()
        full_target["ds"] = pd.to_datetime(full_target["ds"])
        train_frame = _train_frame(full_target, origin_ts, train_days=spec_train_days(spec))
        try:
            ctx_frame = context_for(code, origin_ts)
            trace = load_trace_npz(cell["cell_dir"] / "context_trace_posterior.npz")
            ctx_fake = SimpleNamespace(trace=trace, t_scale_params=_context_t_scale(origin_ts, ctx_frame, spec))
            ctx_for_fit = transform_target_frame(ctx_frame[["ds", "y"]].copy(), target_transform)
            # Parametric transfer arm
            param_path = audit_dir / "cells" / cell["origin_label"] / code / "target_vangja_transfer_parametric.json"
            if resume and param_path.is_file():
                param_payload = _json_load(param_path)
                model = _reconstruct_target_map_model(target_template, code, train_frame, origin_ts, param_payload.get("map_approx", {}), payload=param_payload, spec=spec, target_transform=target_transform)
                _evaluate_model(model, full_target, origin_ts, cell["horizon_cases"], code, "vangja_transfer_parametric", train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
            else:
                if is_shared:
                    key = ("parametric", cell["origin_label"], int(seed))
                    if key not in panel_target_cache:
                        panel_target_cache[key] = fit_target_map(
                            _variant_template(target_template, "parametric"),
                            origin_panel_train[cell["origin_label"]],
                            context_model=ctx_fake,
                            context_frame=ctx_for_fit,
                            include_context_group=True,
                            use_transfer=True,
                            seed=seed,
                        )
                    model = panel_target_cache[key]
                else:
                    model = _fit_extra_target(
                        target_template,
                        train_frame,
                        ctx_fake,
                        code,
                        context_frame=ctx_frame,
                        include_context_group=True,
                        variant="parametric",
                        seed=seed,
                        target_transform=target_transform,
                    )
                param_path.parent.mkdir(parents=True, exist_ok=True)
                save_json(param_path, _panel_payload(model, "vangja_transfer_parametric", cell["origin_label"], code))
                _evaluate_model(model, full_target, origin_ts, cell["horizon_cases"], code, "vangja_transfer_parametric", train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
            # Cap-off ablation
            cap_path = audit_dir / "cells" / cell["origin_label"] / code / "target_vangja_transfer_cap_off.json"
            if resume and cap_path.is_file():
                cap_payload = _json_load(cap_path)
                model = _reconstruct_target_map_model(target_template, code, train_frame, origin_ts, cap_payload.get("map_approx", {}), payload=cap_payload, spec=spec, target_transform=target_transform)
                _evaluate_model(model, full_target, origin_ts, cell["horizon_cases"], code, "vangja_transfer_cap_off", train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
            else:
                if is_shared:
                    key = ("cap_off", cell["origin_label"], int(seed))
                    if key not in panel_target_cache:
                        panel_target_cache[key] = fit_target_map(
                            _variant_template(target_template, "cap_off"),
                            origin_panel_train[cell["origin_label"]],
                            context_model=ctx_fake,
                            context_frame=ctx_for_fit,
                            include_context_group=True,
                            use_transfer=True,
                            seed=seed,
                        )
                    model = panel_target_cache[key]
                else:
                    model = _fit_extra_target(
                        target_template,
                        train_frame,
                        ctx_fake,
                        code,
                        context_frame=ctx_frame,
                        include_context_group=True,
                        variant="cap_off",
                        seed=seed,
                        target_transform=target_transform,
                    )
                cap_path.parent.mkdir(parents=True, exist_ok=True)
                save_json(cap_path, _panel_payload(model, "vangja_transfer_cap_off", cell["origin_label"], code))
                _evaluate_model(model, full_target, origin_ts, cell["horizon_cases"], code, "vangja_transfer_cap_off", train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
            trend_regularised = any(
                type(leaf).__name__ == "LinearTrend"
                and float(getattr(leaf, "loss_factor_for_tune", 0.0) or 0.0) > 0.0
                for leaf in target_template._get_leaf_components()
            )
            if trend_regularised:
                trend_path = audit_dir / "cells" / cell["origin_label"] / code / "target_vangja_transfer_trend_off.json"
                if resume and trend_path.is_file():
                    trend_payload = _json_load(trend_path)
                    model = _reconstruct_target_map_model(target_template, code, train_frame, origin_ts, trend_payload.get("map_approx", {}), payload=trend_payload, spec=spec, target_transform=target_transform)
                    _evaluate_model(model, full_target, origin_ts, cell["horizon_cases"], code, "vangja_transfer_trend_off", train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
                else:
                    if is_shared:
                        key = ("trend_off", cell["origin_label"], int(seed))
                        if key not in panel_target_cache:
                            panel_target_cache[key] = fit_target_map(
                                _variant_template(target_template, "trend_off"),
                                origin_panel_train[cell["origin_label"]],
                                context_model=ctx_fake,
                                context_frame=ctx_for_fit,
                                include_context_group=True,
                                use_transfer=True,
                                seed=seed,
                            )
                        model = panel_target_cache[key]
                    else:
                        model = _fit_extra_target(
                            target_template,
                            train_frame,
                            ctx_fake,
                            code,
                            context_frame=ctx_frame,
                            include_context_group=True,
                            variant="trend_off",
                            seed=seed,
                            target_transform=target_transform,
                        )
                    trend_path.parent.mkdir(parents=True, exist_ok=True)
                    save_json(trend_path, _panel_payload(model, "vangja_transfer_trend_off", cell["origin_label"], code))
                    _evaluate_model(model, full_target, origin_ts, cell["horizon_cases"], code, "vangja_transfer_trend_off", train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
            # Repeated seeds (extra seeds; seed 42 is the core headline arm)
            for alt_seed in REPEATED_SEEDS:
                if alt_seed == int(seed):
                    continue
                seed_path = audit_dir / "cells" / cell["origin_label"] / code / f"target_vangja_transfer_seed{alt_seed}.json"
                if resume and seed_path.is_file():
                    payload = _json_load(seed_path)
                    model = _reconstruct_target_map_model(target_template, code, train_frame, origin_ts, payload.get("map_approx", {}), payload=payload, spec=spec, target_transform=target_transform)
                else:
                    if is_shared:
                        key = ("seed", cell["origin_label"], int(alt_seed))
                        if key not in panel_target_cache:
                            panel_target_cache[key] = fit_target_map(
                                target_template,
                                origin_panel_train[cell["origin_label"]],
                                context_model=ctx_fake,
                                context_frame=ctx_for_fit,
                                include_context_group=True,
                                use_transfer=True,
                                seed=int(alt_seed),
                            )
                        model = panel_target_cache[key]
                    else:
                        model = _fit_extra_target(
                            target_template,
                            train_frame,
                            ctx_fake,
                            code,
                            context_frame=ctx_frame,
                            include_context_group=True,
                            seed=int(alt_seed),
                            target_transform=target_transform,
                        )
                    seed_path.parent.mkdir(parents=True, exist_ok=True)
                    payload = _panel_payload(model, "vangja_transfer", cell["origin_label"], code)
                    payload["seed"] = int(alt_seed)
                    save_json(seed_path, payload)
                _evaluate_model(model, full_target, origin_ts, cell["horizon_cases"], code, f"vangja_transfer_seed{alt_seed}", train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
        except Exception as exc:  # noqa: BLE001
            failure_rows.append({"origin": cell["origin_label"], "series": code, "stage": "audit_target_arm", "method": "parametric/cap/repeated_seed", "horizon": "", "reason": f"{type(exc).__name__}: {exc}"})
        if idx % 25 == 0:
            print(f"[audit] {spec.dataset_id}: target audit arms {idx}/{len(all_cells)}", flush=True)
        release_fit_memory()
        maybe_restart_for_memory()

    # ---- representative-panel analyses: scaling, context arms, calibration, multistart, covariance eval ----
    eligible_codes = sorted(c for c in all_targets if len(all_targets[c]) > 0)
    for idx, cell in enumerate(rep_cells, start=1):
        origin_ts = cell["origin"]
        origin_label = cell["origin_label"]
        code = cell["code"]
        full_target = all_targets[code].copy()
        full_target["ds"] = pd.to_datetime(full_target["ds"])
        train_frame = _train_frame(full_target, origin_ts, train_days=spec_train_days(spec))
        ctx_frame = context_for(code, origin_ts)
        trace = load_trace_npz(cell["cell_dir"] / "context_trace_posterior.npz")
        ctx_fake = SimpleNamespace(trace=trace, t_scale_params=_context_t_scale(origin_ts, ctx_frame, spec))
        ctx_for_fit = transform_target_frame(ctx_frame[["ds", "y"]].copy(), target_transform)
        cell_out = audit_dir / "cells" / origin_label / code
        cell_out.mkdir(parents=True, exist_ok=True)

        # Covariance transfer comparison for representative cells
        try:
            target_for_sanity = clone_model(target_template)
            target_for_sanity._assign_model_idx({})
            _, prior_summary = target_for_sanity.transfer_prior(trace)
            save_json(cell_out / "transfer_prior_covariance.json", prior_summary)
            source_rows = [r for r in covariance_rows if r["origin"] == origin_label and r["series"] == code]
            if source_rows and prior_summary.get("variables"):
                src_cov = np.asarray(source_rows[0]["covariance"], dtype=float)
                var_info = next(iter(prior_summary["variables"].values()))
                pr_cov = np.asarray(var_info["covariance"], dtype=float)
                if src_cov.shape == pr_cov.shape:
                    covariance_eval_rows.append(
                        {
                            "origin": origin_label,
                            "series": code,
                            "n_draws": int(prior_summary.get("n_draws", 0)),
                            "source_cov_condition": float(np.linalg.cond(src_cov)),
                            "prior_cov_condition": float(np.linalg.cond(pr_cov)),
                            "max_abs_cov_diff": float(np.max(np.abs(src_cov - pr_cov))),
                            "max_abs_corr_diff": float(
                                np.max(np.abs(
                                    np.asarray(source_rows[0]["correlation"], dtype=float)
                                    - np.asarray(var_info["correlation"], dtype=float)
                                ))
                            ),
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            failure_rows.append({"origin": origin_label, "series": code, "stage": "covariance_transfer", "method": "transfer_prior", "horizon": "", "reason": f"{type(exc).__name__}: {exc}"})

        # Scaling sensitivity: alternative minmax/individual context + target
        try:
            scaling_path = cell_out / "scaling_minmax_metrics.json"
            if resume and scaling_path.is_file():
                saved = _json_load(scaling_path)
                for row in saved.get("metrics", []):
                    metric_rows.append(row)
            else:
                if is_shared:
                    key = ("scaling_minmax", origin_label)
                    if key not in panel_target_cache:
                        alt_ctx = fit_context_model(context_template, ctx_frame, seed=seed, scaler="minmax", scale_mode="individual")
                        alt_model = alt_ctx.model
                        save_trace_npz(alt_model, cell_out / "context_scaling_minmax_trace.npz")
                        alt_target = fit_target_map(
                            target_template,
                            origin_panel_train[origin_label],
                            context_model=alt_model,
                            context_frame=ctx_for_fit,
                            include_context_group=True,
                            use_transfer=True,
                            seed=seed,
                            scaler="minmax",
                            scale_mode="individual",
                        )
                        panel_target_cache[key] = (alt_target, alt_ctx)
                    alt_target, alt_ctx = panel_target_cache[key]
                else:
                    alt_ctx = fit_context_model(context_template, ctx_frame, seed=seed, scaler="minmax", scale_mode="individual")
                    alt_model = alt_ctx.model
                    save_trace_npz(alt_model, cell_out / "context_scaling_minmax_trace.npz")
                    alt_target = fit_target_map(
                        target_template,
                        transform_target_frame(train_frame, target_transform).assign(series=code),
                        context_model=alt_model,
                        context_frame=ctx_for_fit,
                        include_context_group=True,
                        use_transfer=True,
                        seed=seed,
                        scaler="minmax",
                        scale_mode="individual",
                    )
                before = len(metric_rows)
                _evaluate_model(alt_target, full_target, origin_ts, cell["horizon_cases"], code, "scaling_minmax", train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
                saved_rows = metric_rows[before:]
                save_json(scaling_path, {"metrics": saved_rows, "context_diagnostics_ok": alt_ctx.diagnostics_ok, "context_diagnostics_reason": alt_ctx.diagnostics_reason})
                for r in saved_rows:
                    r["scaling"] = "minmax_individual"
            scaling_rows.append({"origin": origin_label, "series": code, "status": "done"})
        except Exception as exc:  # noqa: BLE001
            failure_rows.append({"origin": origin_label, "series": code, "stage": "scaling_sensitivity", "method": "minmax", "horizon": "", "reason": f"{type(exc).__name__}: {exc}"})
            scaling_rows.append({"origin": origin_label, "series": code, "status": f"failed: {type(exc).__name__}: {exc}"})

        # Context arms P/A/N/S
        for arm in ("context_P", "context_A", "context_N", "context_S"):
            try:
                arm_path = cell_out / f"{arm}_metrics.json"
                if resume and arm_path.is_file():
                    saved = _json_load(arm_path)
                    for row in saved.get("metrics", []):
                        metric_rows.append(row)
                    context_arm_rows.append({"origin": origin_label, "series": code, "arm": arm, "status": "resumed"})
                    continue
                arm_ctx = adapter.context_arm_frame(arm, code, origin_ts, ctx_frame, all_targets, eligible_codes)
                if arm_ctx.empty:
                    raise CommandError(f"{arm} returned empty context")
                arm_ctx = arm_ctx.sort_values("ds").reset_index(drop=True)
                min_ctx = 60 if spec.freq_alias == "D" else 8
                if len(arm_ctx) < min_ctx:
                    raise CommandError(f"{arm} context_n={len(arm_ctx)} (<{min_ctx})")
                arm_ctx_result = fit_context_model(context_template, arm_ctx, seed=seed)
                arm_ctx_model = arm_ctx_result.model
                save_trace_npz(arm_ctx_model, cell_out / f"{arm}_context_trace.npz")
                arm_ctx_for_fit = transform_target_frame(arm_ctx[["ds", "y"]].copy(), target_transform)
                arm_target = fit_target_map(
                    target_template,
                    transform_target_frame(train_frame, target_transform).assign(series=code),
                    context_model=arm_ctx_model,
                    context_frame=arm_ctx_for_fit,
                    include_context_group=True,
                    use_transfer=True,
                    seed=seed,
                )
                before = len(metric_rows)
                _evaluate_model(arm_target, full_target, origin_ts, cell["horizon_cases"], code, arm, train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
                saved_rows = metric_rows[before:]
                save_json(arm_path, {"arm": arm, "metrics": saved_rows, "context_diagnostics_ok": arm_ctx_result.diagnostics_ok, "context_diagnostics_reason": arm_ctx_result.diagnostics_reason})
                context_arm_rows.append({"origin": origin_label, "series": code, "arm": arm, "status": "done", "context_n": int(len(arm_ctx)), "context_diagnostics_ok": arm_ctx_result.diagnostics_ok})
            except Exception as exc:  # noqa: BLE001
                failure_rows.append({"origin": origin_label, "series": code, "stage": "context_arm", "method": arm, "horizon": "", "reason": f"{type(exc).__name__}: {exc}"})
                context_arm_rows.append({"origin": origin_label, "series": code, "arm": arm, "status": f"failed: {type(exc).__name__}: {exc}"})

        # MAP multistart
        try:
            ms_path = cell_out / "map_multistart.json"
            if resume and ms_path.is_file():
                payload = _json_load(ms_path)
                model = _reconstruct_target_map_model(target_template, code, train_frame, origin_ts, payload.get("map_approx", {}), payload=payload, spec=spec, target_transform=target_transform)
                _evaluate_model(model, full_target, origin_ts, cell["horizon_cases"], code, "map_multistart", train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
                ms_payload = payload
            else:
                if is_shared:
                    key = ("multistart", origin_label)
                    if key not in panel_target_cache:
                        panel_target_cache[key] = fit_target_map(
                            target_template,
                            origin_panel_train[origin_label],
                            context_model=ctx_fake,
                            context_frame=ctx_for_fit,
                            include_context_group=True,
                            use_transfer=True,
                            seed=seed,
                            map_starts=MULTISTART_STARTS,
                        )
                    model = panel_target_cache[key]
                else:
                    model = _fit_extra_target(
                        target_template,
                        train_frame,
                        ctx_fake,
                        code,
                        context_frame=ctx_frame,
                        include_context_group=True,
                        seed=seed,
                        map_starts=MULTISTART_STARTS,
                        target_transform=target_transform,
                    )
                ms_info = model.fit_info.get("map_multistart") if isinstance(model.fit_info, dict) else None
                ms_payload = {
                    "origin": origin_label,
                    "series": code,
                    "map_starts": MULTISTART_STARTS,
                    "map_multistart": ms_info,
                    **_panel_payload(model, "map_multistart", origin_label, code),
                }
                save_json(ms_path, ms_payload)
                _evaluate_model(model, full_target, origin_ts, cell["horizon_cases"], code, "map_multistart", train_frame, spec.freq_alias, metric_rows, failure_rows, target_transform=target_transform, spec=spec)
            ms_info = ms_payload.get("map_multistart") or []
            if isinstance(ms_info, list):
                success = [r for r in ms_info if isinstance(r, dict) and (r.get("success") or r.get("status") == 0)]
                distinct = len({str(r.get("x_digest")) for r in success if r.get("x_digest")})
                all_conv = bool(ms_info) and all(isinstance(r, dict) and bool(r.get("success") or r.get("status") == 0) for r in ms_info)
            elif isinstance(ms_info, dict):
                distinct = ms_info.get("n_distinct")
                all_conv = ms_info.get("all_converged")
            else:
                distinct, all_conv = None, None
            multistart_rows.append(
                {
                    "origin": origin_label,
                    "series": code,
                    "map_starts": MULTISTART_STARTS,
                    "distinct_solutions": distinct,
                    "all_converged": all_conv,
                    "map_multistart": ms_info,
                }
            )
        except Exception as exc:  # noqa: BLE001
            failure_rows.append({"origin": origin_label, "series": code, "stage": "map_multistart", "method": "mapx", "horizon": "", "reason": f"{type(exc).__name__}: {exc}"})

        # Target NUTS posterior-predictive calibration
        try:
            nuts_path = cell_out / "target_nuts_summary.json"
            if resume and nuts_path.is_file():
                saved = _json_load(nuts_path)
                calibration_rows.extend(saved.get("rows", []))
            else:
                if is_shared:
                    key = ("nuts", origin_label)
                    if key not in panel_target_cache:
                        nuts_fit = fit_target_nuts(
                            target_template,
                            origin_panel_train[origin_label],
                            context_model=ctx_fake,
                            context_frame=ctx_for_fit,
                            include_context_group=True,
                            seed=seed,
                        )
                        nuts_model = nuts_fit.model
                        save_trace_npz(nuts_model, cell_out / "target_nuts_trace.npz")
                        panel_target_cache[key] = (nuts_fit, nuts_model, cell_out / "target_nuts_trace.npz")
                    nuts_fit, nuts_model, trace_path = panel_target_cache[key]
                    if trace_path != (cell_out / "target_nuts_trace.npz") and not (cell_out / "target_nuts_trace.npz").is_file():
                        (cell_out / "target_nuts_trace.npz").write_bytes(trace_path.read_bytes())
                    # Reconstruct the panel model with the shared trace for this unit.
                    from .runtime import load_trace_npz as _load_trace
                    shared_trace = _load_trace(trace_path)
                    source_nuts_model = panel_target_cache[key][1]
                    nuts_model = clone_model(target_template)
                    _assign_groups(nuts_model, {int(k): str(v) for k, v in source_nuts_model.groups_.items()})
                    apply_model_component_state(nuts_model, model_component_state(source_nuts_model))
                    nuts_model.y_scale_params = {int(k): v for k, v in source_nuts_model.y_scale_params.items()}
                    nuts_model.t_scale_params = dict(source_nuts_model.t_scale_params)
                    nuts_model.trace = shared_trace
                    nuts_model.map_approx = None
                    nuts_model.method = "nuts"
                    gcode = _group_code_for_series(nuts_model, code)
                else:
                    nuts_fit = fit_target_nuts(
                        target_template,
                        transform_target_frame(train_frame, target_transform).assign(series=code),
                        context_model=ctx_fake,
                        context_frame=ctx_for_fit,
                        include_context_group=True,
                        seed=seed,
                    )
                    nuts_model = nuts_fit.model
                    save_trace_npz(nuts_model, cell_out / "target_nuts_trace.npz")
                    gcode = _group_code_for_series(nuts_model, code)
                rows: list[dict[str, Any]] = []
                for hkey, steps in cell["horizon_cases"]:
                    obs = _obs_frame(full_target, origin_ts, steps, spec.freq_alias)
                    if len(obs) < min_horizon_obs(spec, steps):
                        continue
                    future = _future_frame_for_model(nuts_model, origin_ts, steps, spec.freq_alias)
                    actual = obs["y"].to_numpy(dtype=float)
                    metrics, arrays = _predictive_calibration(nuts_model, future, actual, seed=seed, group_code=gcode, target_transform=target_transform)
                    np.savez_compressed(cell_out / f"target_nuts_ppc_{hkey}.npz", **arrays)
                    row = {
                        "origin": origin_label,
                        "series": code,
                        "horizon": hkey,
                        "inference_class": "NUTS",
                        "convergence_ok": bool(nuts_fit.diagnostics_ok),
                        "convergence_reason": nuts_fit.diagnostics_reason,
                        **metrics,
                    }
                    rows.append(row)
                    calibration_rows.append(row)
                save_json(nuts_path, {"rows": rows, "attempts": nuts_fit.attempts, "diagnostics_ok": nuts_fit.diagnostics_ok, "diagnostics_reason": nuts_fit.diagnostics_reason})
        except Exception as exc:  # noqa: BLE001
            failure_rows.append({"origin": origin_label, "series": code, "stage": "target_nuts_calibration", "method": "nuts", "horizon": "", "reason": f"{type(exc).__name__}: {exc}"})
        if idx % 2 == 0:
            print(f"[audit] {spec.dataset_id}: representative panel {idx}/{len(rep_cells)}", flush=True)
        release_fit_memory()
        maybe_restart_for_memory()

    # context_X alias from core headline transfer metrics on representative cells
    rep_keys = {(c["origin_label"], c["code"]) for c in rep_cells}
    core_metrics_path = out_dir / "metrics.csv"
    if core_metrics_path.is_file():
        core_df = pd.read_csv(core_metrics_path)
        if not core_df.empty:
            alias = core_df[
                (core_df["config"] == "vangja_transfer")
                & core_df.apply(lambda r: (str(r["origin"]), str(r["series"])) in rep_keys, axis=1)
            ].copy()
            if not alias.empty:
                alias["config"] = "context_X"
                metric_rows.extend(alias.to_dict(orient="records"))
                for (origin, series), grp in alias.groupby(["origin", "series"]):
                    context_arm_rows.append({"origin": origin, "series": series, "arm": "context_X", "status": "core_alias"})

    # synthetic mechanism probe
    mechanism_rows = _synthetic_mechanism_probe(
        context_template, target_template, seed=seed, out_dir=audit_dir, failure_rows=failure_rows,
        target_transform=target_transform,
    )
    release_fit_memory()

    # ---- write audit tables ----
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(tables_dir / "audit_metrics.csv", index=False)
    failures_df = pd.DataFrame(failure_rows)
    if failures_df.empty:
        failures_df = pd.DataFrame(columns=["origin", "series", "stage", "method", "horizon", "reason"])
    failures_df.to_csv(audit_dir / "failures.csv", index=False)
    pd.DataFrame(context_arm_rows).to_csv(tables_dir / "context_arms.csv", index=False)
    pd.DataFrame(scaling_rows).to_csv(tables_dir / "scaling_sensitivity_cells.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(tables_dir / "calibration_summary.csv", index=False)
    pd.DataFrame(covariance_eval_rows).to_csv(tables_dir / "covariance_comparison.csv", index=False)
    pd.DataFrame(multistart_rows).to_csv(tables_dir / "map_multistart.csv", index=False)
    # seed robustness from core seed 42 + extra seed metrics
    seed_metric_rows = []
    if core_metrics_path.is_file():
        core_df = pd.read_csv(core_metrics_path)
        if not core_df.empty:
            sub = core_df[core_df["config"] == "vangja_transfer"][["origin", "series", "horizon", "rel_mae"]].copy()
            sub["seed"] = int(seed)
            seed_metric_rows.extend(sub.to_dict(orient="records"))
    if not metrics_df.empty:
        for alt_seed in REPEATED_SEEDS:
            if alt_seed == int(seed):
                continue
            sub = metrics_df[metrics_df["config"] == f"vangja_transfer_seed{alt_seed}"][["origin", "series", "horizon", "rel_mae"]].copy()
            sub["seed"] = int(alt_seed)
            seed_metric_rows.extend(sub.to_dict(orient="records"))
    seed_df = pd.DataFrame(seed_metric_rows)
    if not seed_df.empty:
        agg = seed_df.groupby(["origin", "series", "horizon"])["rel_mae"].agg(["min", "max", "count"]).reset_index()
        agg["range"] = agg["max"] - agg["min"]
        agg.to_csv(tables_dir / "repeated_seeds_summary.csv", index=False)
    else:
        pd.DataFrame(columns=["origin", "series", "horizon", "min", "max", "count", "range"]).to_csv(tables_dir / "repeated_seeds_summary.csv", index=False)
    # paired audit comparisons by horizon (parametric vs core, cap_off vs core, scaling vs core)
    comparison_rows = []
    if core_metrics_path.is_file() and not metrics_df.empty:
        core_df = pd.read_csv(core_metrics_path)
        core_tr = core_df[core_df["config"] == "vangja_transfer"][["origin", "series", "horizon", "rel_mae"]].rename(columns={"rel_mae": "rel_mae_transfer"})
        for config in ("vangja_transfer_parametric", "vangja_transfer_cap_off", "vangja_transfer_trend_off", "scaling_minmax"):
            sub = metrics_df[metrics_df["config"] == config][["origin", "series", "horizon", "rel_mae"]].rename(columns={"rel_mae": f"rel_mae_{config}"})
            if sub.empty:
                continue
            merged = core_tr.merge(sub, on=["origin", "series", "horizon"], how="inner")
            for hkey, grp in merged.groupby("horizon"):
                diff = grp[f"rel_mae_{config}"] - grp["rel_mae_transfer"]
                comparison_rows.append(
                    {
                        "contrast": f"vangja_transfer vs {config}",
                        "horizon": hkey,
                        "n_paired": int(len(grp)),
                        "median_diff_second_minus_transfer": float(diff.median()),
                        "mean_diff_second_minus_transfer": float(diff.mean()),
                        "prop_transfer_better": float((diff > 0).mean()),
                    }
                )
    pd.DataFrame(comparison_rows).to_csv(tables_dir / "audit_paired_comparisons.csv", index=False)

    summary = {
        "schema": AUDIT_SCHEMA,
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "design_hashes": design_hashes,
        "target_transform": target_transform,
        "plan_version": AUDIT_PLAN_VERSION,
        "plan_fingerprint": plan_fingerprint,
        "plan_fingerprint_sha256": plan_fingerprint_sha256,
        "archived_stale_audit": (
            archived_stale_audit.relative_to(out_dir).as_posix()
            if archived_stale_audit is not None
            else None
        ),
        "n_core_cells": len(all_cells),
        "n_representative_cells": len(rep_cells),
        "n_audit_metric_rows": int(len(metrics_df)),
        "n_failures": int(len(failures_df)),
        "n_calibration_rows": len(calibration_rows),
        "n_multistart_rows": len(multistart_rows),
        "n_mechanism_rows": len(mechanism_rows),
        "elapsed_s": time.perf_counter() - started,
        "created_at": utc_now(),
        "tables": sorted(p.name for p in tables_dir.glob("*.csv")),
    }
    save_json(audit_dir / "summary.json", summary)
    files = {
        p.relative_to(audit_dir).as_posix(): sha256_file(p)
        for p in sorted(audit_dir.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    save_json(
        audit_dir / "manifest.json",
        {
            "schema": "vangja-next-audit-manifest/1",
            "created_at": utc_now(),
            "dataset_id": spec.dataset_id,
            "plan_version": AUDIT_PLAN_VERSION,
            "plan_fingerprint": plan_fingerprint,
            "plan_fingerprint_sha256": plan_fingerprint_sha256,
            "archived_stale_audit": (
                archived_stale_audit.relative_to(out_dir).as_posix()
                if archived_stale_audit is not None
                else None
            ),
            "design_hashes": design_hashes,
            "target_transform": target_transform,
            "files": files,
        },
    )
    return summary


__all__ = [
    "run_audit_suite",
    "audit_plan_fingerprint",
    "AUDIT_SCHEMA",
    "AUDIT_PLAN_VERSION",
]
