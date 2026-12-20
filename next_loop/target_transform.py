"""Optional target data transformations for training/evaluation in next_loop.

These are data transformations only; no Vangja package code is modified.
Models are fitted on the transformed target and predictions are inverted to
raw target units before metrics, plots and forecasts are reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VALID_TARGET_TRANSFORMS = {"none", "log1p"}


def normalize_target_transform(name: str | None) -> str:
    value = str(name or "none").strip().lower()
    if value in {"", "none", "identity"}:
        return "none"
    if value in {"log1p", "log"}:
        return "log1p"
    raise ValueError(f"unsupported target_transform {name!r}; expected one of {sorted(VALID_TARGET_TRANSFORMS)}")


def transform_target_series(y, name: str | None) -> np.ndarray:
    t = normalize_target_transform(name)
    arr = np.asarray(y, dtype=float)
    if t == "none":
        return arr.copy()
    if t == "log1p":
        return np.log1p(np.maximum(arr, 0.0))
    raise ValueError(t)


def inverse_target_series(values, name: str | None) -> np.ndarray:
    t = normalize_target_transform(name)
    arr = np.asarray(values, dtype=float)
    if t == "none":
        return arr.copy()
    if t == "log1p":
        return np.maximum(np.expm1(arr), 0.0)
    raise ValueError(t)


def transform_target_frame(frame: pd.DataFrame, name: str | None) -> pd.DataFrame:
    t = normalize_target_transform(name)
    out = frame.copy()
    if t != "none":
        out["y"] = transform_target_series(out["y"].to_numpy(dtype=float), t)
    return out


def inverse_fit_frame(frame: pd.DataFrame, name: str | None) -> pd.DataFrame:
    t = normalize_target_transform(name)
    if t == "none" or frame.empty:
        return frame.copy()
    out = frame.copy()
    out["y_actual"] = inverse_target_series(out["y_actual"].to_numpy(dtype=float), t)
    out["y_fit"] = inverse_target_series(out["y_fit"].to_numpy(dtype=float), t)
    out["residual"] = out["y_fit"] - out["y_actual"]
    return out


def inverse_forecast_frame(frame: pd.DataFrame, name: str | None) -> pd.DataFrame:
    t = normalize_target_transform(name)
    if t == "none" or frame.empty:
        return frame.copy()
    out = frame.copy()
    yhat = inverse_target_series(out["yhat_total"].to_numpy(dtype=float), t)
    out["yhat_total"] = yhat
    if "yhat_total_7d_mean" in out.columns:
        if "ds" in out.columns and len(out) > 0:
            out["yhat_total_7d_mean"] = (
                pd.Series(yhat, index=pd.to_datetime(out["ds"]))
                .rolling(7, center=True, min_periods=1)
                .mean()
                .to_numpy()
            )
        else:
            out["yhat_total_7d_mean"] = yhat
    return out


def update_forecast_summary_after_inverse(summary: dict, frame: pd.DataFrame, name: str | None) -> dict:
    t = normalize_target_transform(name)
    out = dict(summary)
    out["target_transform"] = t
    if t == "none":
        return out
    out["predicted_total_min"] = float(frame["yhat_total"].min())
    out["predicted_total_max"] = float(frame["yhat_total"].max())
    if "yhat_total_7d_mean" in frame.columns:
        vals = frame["yhat_total_7d_mean"].to_numpy(dtype=float)
        out["predicted_total_7d_min"] = float(np.min(vals))
        out["predicted_total_7d_max"] = float(np.max(vals))
        ds = pd.to_datetime(frame["ds"])
        out["predicted_total_7d_min_date"] = ds.iloc[int(np.argmin(vals))].strftime("%Y-%m-%d")
        out["predicted_total_7d_max_date"] = ds.iloc[int(np.argmax(vals))].strftime("%Y-%m-%d")
    return out
