"""Relative-MAE metrics, aggregation and descriptive paired bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

REL_MAE_EPSILON = 1e-3


def _mape(y: np.ndarray, yhat: np.ndarray, floor: float = 1e-6) -> float:
    denom = np.where(np.abs(y) < floor, floor, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.mean(np.abs((y - yhat) / denom)))


def compute_unit_metrics(
    y_true: np.ndarray,
    yhat: np.ndarray,
    train_y: np.ndarray,
    *,
    series: str,
    origin: str,
    horizon: str,
    method: str,
    target_scale: float | None = None,
    epsilon: float = REL_MAE_EPSILON,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute unit-level metrics for one series × origin × horizon × method."""
    y_true = np.asarray(y_true, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    train_y = np.asarray(train_y, dtype=float)
    if len(y_true) == 0 or len(y_true) != len(yhat):
        raise ValueError("empty or misaligned metric arrays")
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(yhat)):
        raise ValueError("non-finite true or forecast values")
    if target_scale is None:
        target_scale = float(np.max(np.abs(train_y))) if len(train_y) else 1.0
    if not np.isfinite(target_scale) or target_scale == 0.0:
        target_scale = 1.0
    y_s = y_true / target_scale
    yhat_s = yhat / target_scale
    last_train = float(train_y[-1]) if len(train_y) else 0.0
    pers_s = np.full(len(y_s), last_train / target_scale)
    mae_s = float(np.mean(np.abs(y_s - yhat_s)))
    pers_mae_s = float(np.mean(np.abs(y_s - pers_s)))
    excluded = bool(pers_mae_s < epsilon)
    rel_mae = float("nan") if excluded else float(mae_s / pers_mae_s)
    row: dict[str, Any] = {
        "series": str(series),
        "origin": str(origin),
        "horizon": str(horizon),
        "config": str(method),
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(y_true - yhat))),
        "rmse": float(np.sqrt(np.mean((y_true - yhat) ** 2))),
        "mape": _mape(y_true, yhat),
        "mae_scaled": mae_s,
        "persistence_mae_scaled": pers_mae_s,
        "rel_mae": rel_mae,
        "excluded": excluded,
        "target_scale": float(target_scale),
    }
    if extra:
        row.update(extra)
    return row


def aggregate_rel_mae(metrics: pd.DataFrame, *, config: str | None = None) -> dict[str, Any]:
    df = metrics
    if config is not None and "config" in df.columns:
        df = df[df["config"] == config]
    vals = pd.to_numeric(df["rel_mae"], errors="coerce").dropna()
    excluded = int(df["excluded"].fillna(False).sum()) if "excluded" in df.columns else 0
    if vals.empty:
        return {
            "median_rel_mae": None,
            "mean_rel_mae": None,
            "q1": None,
            "q3": None,
            "prop_below_1": None,
            "n_units": 0,
            "n_excluded": excluded,
            "n_failures": 0,
        }
    return {
        "median_rel_mae": float(vals.median()),
        "mean_rel_mae": float(vals.mean()),
        "q1": float(vals.quantile(0.25)),
        "q3": float(vals.quantile(0.75)),
        "prop_below_1": float((vals < 1).mean()),
        "n_units": int(len(vals)),
        "n_excluded": excluded,
        "n_failures": 0,
    }


def paired_differences(
    metrics: pd.DataFrame,
    *,
    config_a: str,
    config_b: str,
) -> pd.DataFrame:
    """Per series×origin paired differences of Relative MAE (a - b)."""
    subset = metrics[metrics["config"].isin([config_a, config_b])].copy()
    keys = ["series", "origin", "horizon"]
    a = (
        subset[subset["config"] == config_a]
        .set_index(keys)["rel_mae"]
        .rename("rel_mae_a")
    )
    b = (
        subset[subset["config"] == config_b]
        .set_index(keys)["rel_mae"]
        .rename("rel_mae_b")
    )
    joined = pd.concat([a, b], axis=1, join="inner").dropna().reset_index()
    joined["diff_rel_mae"] = joined["rel_mae_a"] - joined["rel_mae_b"]
    return joined


def block_bootstrap_median(
    paired: pd.DataFrame,
    *,
    diff_col: str = "diff_rel_mae",
    series_col: str = "series",
    origin_col: str = "origin",
    n_iter: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Two-way descriptive block bootstrap over series and origin blocks."""
    if paired.empty:
        return {
            "n_paired_units": 0,
            "n_iter": 0,
            "median_diff": None,
            "ci_2p5": None,
            "ci_97p5": None,
            "prop_diff_lt_0": None,
        }
    work = paired.copy()
    if "origin_block" not in work.columns:
        dates = pd.to_datetime(work[origin_col], errors="coerce")
        if dates.notna().all():
            work["origin_block"] = (
                dates.dt.year.astype(str)
                + "-H"
                + ((dates.dt.month >= 7) + 1).astype(str)
            )
        else:
            work["origin_block"] = work[origin_col].astype(str)
    rng = np.random.default_rng(int(seed))
    series_values = work[series_col].unique()
    block_values = work["origin_block"].unique()
    medians: list[float] = []
    for _ in range(int(n_iter)):
        s = rng.choice(series_values, size=len(series_values), replace=True)
        b = rng.choice(block_values, size=len(block_values), replace=True)
        s_counts = pd.Series(s).value_counts()
        b_counts = pd.Series(b).value_counts()
        multiplicity = (
            work[series_col].map(s_counts).fillna(0).astype(int).to_numpy()
            * work["origin_block"].map(b_counts).fillna(0).astype(int).to_numpy()
        )
        if multiplicity.sum() == 0:
            continue
        sub = work.loc[np.repeat(work.index.to_numpy(), multiplicity)]
        medians.append(float(sub[diff_col].median()))
    arr = np.asarray(medians, dtype=float)
    if arr.size == 0:
        return {
            "n_paired_units": int(len(work)),
            "n_iter": 0,
            "median_diff": float(work[diff_col].median()),
            "ci_2p5": None,
            "ci_97p5": None,
            "prop_diff_lt_0": None,
        }
    return {
        "n_paired_units": int(len(work)),
        "n_iter": int(arr.size),
        "median_diff": float(np.median(arr)),
        "ci_2p5": float(np.percentile(arr, 2.5)),
        "ci_97p5": float(np.percentile(arr, 97.5)),
        "prop_diff_lt_0": float((arr < 0).mean()),
    }


__all__ = [
    "REL_MAE_EPSILON",
    "compute_unit_metrics",
    "aggregate_rel_mae",
    "paired_differences",
    "block_bootstrap_median",
]
