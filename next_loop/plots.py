"""Plot helpers for loop commands (Agg backend, deterministic, no fits)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .runtime import annual_component_raw, peak_month, predict_scaled, unscale_values


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_three_panel(
    *,
    context: pd.DataFrame,
    target: pd.DataFrame,
    origin: str | pd.Timestamp,
    unit_label: str,
    context_label: str,
    target_label: str,
    output: Path,
    context_unit: str,
    target_unit: str,
) -> dict[str, Any]:
    """Three vertically aligned panels: full context, zoom, target training."""
    _ensure_parent(output)
    origin_ts = pd.Timestamp(origin)
    cutoff = origin_ts - pd.Timedelta(days=1)
    ctx = context.copy()
    ctx["ds"] = pd.to_datetime(ctx["ds"])
    ctx = ctx.sort_values("ds")
    trg = target.copy()
    trg["ds"] = pd.to_datetime(trg["ds"])
    trg = trg.sort_values("ds")
    train_start = trg["ds"].min()
    train_end = trg["ds"].max()
    assert train_end <= cutoff, "target training data reaches origin/test cutoff"

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 8.6),
        gridspec_kw={"height_ratios": [1.35, 1, 1]},
        sharex=False,
    )
    ax0, ax1, ax2 = axes
    ax0.plot(ctx["ds"], ctx["y"], color="#1f4e79", lw=1.0)
    ax0.axvspan(train_start, train_end, color="#f4a261", alpha=0.28,
                label=f"91-day target training window\n{train_start.date()}..{train_end.date()}")
    ax0.axvline(origin_ts, color="#c0392b", lw=1.2, ls="--", label=f"origin {origin_ts.date()} (future not shown)")
    ax0.set_title(f"{unit_label} — long context: {context_label} | full proposed context", loc="left", fontsize=11)
    ax0.set_ylabel(context_unit)
    ax0.grid(True, alpha=0.22)
    ax0.legend(loc="upper left", fontsize=8)

    zoom_ctx = ctx[(ctx["ds"] >= train_start) & (ctx["ds"] <= train_end)]
    ax1.plot(zoom_ctx["ds"], zoom_ctx["y"], color="#1f4e79", lw=1.7, marker="o", ms=2)
    ax1.set_title(
        f"Long context zoomed to the exact target-training dates: {train_start.date()}..{train_end.date()}",
        loc="left",
        fontsize=10.5,
    )
    ax1.set_ylabel(context_unit)
    ax1.grid(True, alpha=0.22)
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    ax2.plot(trg["ds"], trg["y"], color="#c05621", lw=1.7, marker="o", ms=2)
    ax2.axvline(origin_ts, color="#c0392b", lw=1.2, ls="--")
    ax2.set_title(
        f"{unit_label} — short target training series: {target_label} (training-only, no test truth)",
        loc="left",
        fontsize=10.5,
    )
    ax2.set_ylabel(target_unit)
    ax2.set_xlabel("Local calendar date")
    ax2.grid(True, alpha=0.22)
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(
        f"{unit_label} — context/target alignment at origin {origin_ts.date()} (training-only; test horizon untouched)",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return {
        "path": str(output),
        "context_n": int(len(ctx)),
        "zoom_context_n": int(len(zoom_ctx)),
        "target_train_n": int(len(trg)),
        "train_start": train_start.strftime("%Y-%m-%d"),
        "train_end": train_end.strftime("%Y-%m-%d"),
        "origin": origin_ts.strftime("%Y-%m-%d"),
    }


def plot_train_fit(
    *,
    fit_frame: pd.DataFrame,
    unit_label: str,
    metrics: dict[str, Any],
    output: Path,
    target_unit: str,
) -> str:
    _ensure_parent(output)
    sub = fit_frame.sort_values("ds").copy()
    fig, ax = plt.subplots(figsize=(14, 4.8))
    ax.plot(sub["ds"], sub["y_actual"], color="#1f4e79", lw=1.6, label="training actual")
    ax.plot(sub["ds"], sub["y_fit"], color="#c05621", lw=1.5, ls="--",
            label="in-sample MAP fit (proposed design)")
    ax.set_title(
        f"{unit_label} — in-sample training fit (NO test truth) | "
        f"train R²={metrics.get('train_r2', float('nan')):.3f}, "
        f"MAE={metrics.get('train_mae', float('nan')):.1f} {target_unit}, "
        f"RMSE={metrics.get('train_rmse', float('nan')):.1f} {target_unit}",
        loc="left",
        fontsize=10.5,
    )
    ax.set_ylabel(target_unit)
    ax.set_xlabel("Local calendar date (91-day training window only)")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper left", fontsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return str(output)


def plot_seasonality_transfer(
    *,
    context_model,
    target_model,
    unit_label: str,
    grid_dates: pd.DatetimeIndex,
    output: Path,
    context_unit: str,
    target_unit: str,
    group_code: int = 0,
    context_group_code: int = 0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    _ensure_parent(output)
    ctx_curve, ctx_meta = annual_component_raw(
        context_model, grid_dates, group_code=context_group_code, is_context=True
    )
    tgt_curve, tgt_meta = annual_component_raw(
        target_model, grid_dates, group_code=group_code, is_context=False
    )
    corr = float(np.corrcoef(ctx_curve, tgt_curve)[0, 1]) if np.std(ctx_curve) > 0 and np.std(tgt_curve) > 0 else float("nan")
    summary = {
        "unit": unit_label,
        "context_meta": ctx_meta,
        "target_meta": tgt_meta,
        "correlation_context_vs_target_annual": corr,
        "context_amplitude": float(ctx_curve.max() - ctx_curve.min()),
        "target_annual_amplitude": float(tgt_curve.max() - tgt_curve.min()),
        "context_peak": peak_month(ctx_meta["peak_date"]),
        "context_trough": peak_month(ctx_meta["trough_date"]),
        "target_peak": peak_month(tgt_meta["peak_date"]),
        "target_trough": peak_month(tgt_meta["trough_date"]),
    }
    curve_df = pd.DataFrame(
        {
            "unit": unit_label,
            "ds": pd.to_datetime(grid_dates),
            "context_annual": ctx_curve,
            "target_annual": tgt_curve,
        }
    )
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax2 = ax.twinx()
    l1, = ax.plot(curve_df["ds"], curve_df["context_annual"], color="#2b6cb0", lw=1.9,
                  label=f"context annual seasonal ({context_unit}, left axis)")
    l2, = ax2.plot(curve_df["ds"], curve_df["target_annual"], color="#c05621", lw=1.9, ls="--",
                   label=f"target annual component × UniformConstant ({target_unit}, right axis)")
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_title(
        f"{unit_label} — learned annual seasonality at this training origin | "
        f"UniformConstant c={tgt_meta.get('uniform_constant')} | corr={corr:.3f}",
        loc="left",
        fontsize=10.8,
    )
    ax.set_ylabel(f"Context seasonal ({context_unit})", color="#2b6cb0")
    ax2.set_ylabel(f"Target annual seasonal ({target_unit})", color="#c05621")
    ax.tick_params(axis="y", colors="#2b6cb0")
    ax2.tick_params(axis="y", colors="#c05621")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(pd.Timestamp(grid_dates.min()), pd.Timestamp(grid_dates.max()))
    ax.grid(True, alpha=0.22)
    ax.legend(handles=[l1, l2], loc="upper left", fontsize=8.5)
    ax.text(
        0.99,
        0.02,
        f"context amp {summary['context_amplitude']:.2f} {context_unit} (peak {summary['context_peak']}); "
        f"target amp {summary['target_annual_amplitude']:.1f} {target_unit} (peak {summary['target_peak']})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#333333",
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Calendar day of year (annual component only; no intercept/trend/weekly)")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    summary["plot_path"] = str(output)
    return summary, curve_df


def no_truth_forecast_frame(
    target_model,
    *,
    origin: str | pd.Timestamp,
    horizon: int,
    freq: str = "D",
    group_code: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Predict future dates from fitted target model; NO true test values."""
    from .runtime import make_future_frame

    future = make_future_frame(target_model, origin, horizon, freq=freq)
    scaled = predict_scaled(target_model, future)[group_code]
    yhat = unscale_values(target_model, group_code, scaled)
    annual, meta = annual_component_raw(
        target_model, future["ds"], group_code=group_code, is_context=False
    )
    df = future[["ds", "t"]].copy()
    df["yhat_total"] = np.asarray(yhat, dtype=float)
    df["yhat_total_7d_mean"] = (
        pd.Series(yhat, index=df["ds"]).rolling(7, center=True, min_periods=1).mean().to_numpy()
        if freq == "D"
        else np.asarray(yhat, dtype=float)
    )
    df["annual_component"] = annual
    summary = {
        "origin": pd.Timestamp(origin).strftime("%Y-%m-%d"),
        "horizon_steps": int(horizon),
        "freq": freq,
        "horizon_start": df["ds"].iloc[0].strftime("%Y-%m-%d"),
        "horizon_end": df["ds"].iloc[-1].strftime("%Y-%m-%d"),
        "n_days": int(len(df)),
        "test_truth_used": False,
        "annual_component": meta,
        "predicted_total_min": float(df["yhat_total"].min()),
        "predicted_total_max": float(df["yhat_total"].max()),
        "predicted_total_7d_min": float(df["yhat_total_7d_mean"].min()),
        "predicted_total_7d_max": float(df["yhat_total_7d_mean"].max()),
        "predicted_total_7d_min_date": df["ds"].iloc[int(np.argmin(df["yhat_total_7d_mean"]))].strftime("%Y-%m-%d"),
        "predicted_total_7d_max_date": df["ds"].iloc[int(np.argmax(df["yhat_total_7d_mean"]))].strftime("%Y-%m-%d"),
    }
    return df, summary


def plot_no_truth_forecast(
    *,
    forecast: pd.DataFrame,
    summary: dict[str, Any],
    unit_label: str,
    horizon_label: str,
    output: Path,
    target_unit: str,
    annual_secondary: bool = False,
    annual_label: str = "annual seasonal component",
) -> str:
    _ensure_parent(output)
    fig, ax = plt.subplots(figsize=(14, 4.8))
    handles = []
    h = ax.plot(forecast["ds"], forecast["yhat_total"], color="#f6ad55", lw=0.7, alpha=0.5,
            label="daily prediction")
    handles.extend(h)
    if summary.get("freq") == "D":
        h = ax.plot(forecast["ds"], forecast["yhat_total_7d_mean"], color="#c05621", lw=2.0,
                label="7-day mean of predicted total")
        handles.extend(h)
    if annual_secondary:
        ax2 = ax.twinx()
        h = ax2.plot(forecast["ds"], forecast["annual_component"], color="#2b6cb0", lw=1.6, ls="--",
                label=annual_label)
        handles.extend(h)
        ax2.set_ylabel(annual_label, color="#2b6cb0")
        ax2.tick_params(axis="y", colors="#2b6cb0")
    else:
        h = ax.plot(forecast["ds"], forecast["annual_component"], color="#2b6cb0", lw=1.6, ls="--",
                label=annual_label)
        handles.extend(h)
    ax.axhline(0, color="grey", lw=0.7, ls=":")
    uc = summary.get("annual_component", {}).get("uniform_constant")
    ax.set_title(
        f"{unit_label} — {horizon_label} out-of-sample prediction from origin {summary['origin']} "
        f"(NO test truth used) | UniformConstant c={uc}",
        loc="left",
        fontsize=10.8,
    )
    ax.set_ylabel(target_unit)
    ax.set_xlabel("Forecast date (prediction grid only; actual test values never loaded)")
    ax.grid(True, alpha=0.23)
    ax.legend(handles=handles, loc="upper left", fontsize=8.5)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.text(
        0.99,
        0.02,
        f"7-day total max {summary['predicted_total_7d_max']:.1f} ({summary['predicted_total_7d_max_date']}) | "
        f"min {summary['predicted_total_7d_min']:.1f} ({summary['predicted_total_7d_min_date']})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#333333",
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return str(output)


# ---------------------------------------------------------------------------
# Bayesian-workflow plots (generated from saved data; no fitting)
# ---------------------------------------------------------------------------


def plot_prior_predictive_summary(
    *,
    dates: pd.Series,
    obs: np.ndarray,
    draws: np.ndarray,
    title: str,
    output: Path,
    ylabel: str,
) -> str:
    """Plot prior predictive sample band and a subset of draws.

    ``draws`` shape ``(n_draws, n_obs)``; nothing is fit here.
    """
    _ensure_parent(output)
    x = pd.to_datetime(dates)
    draws = np.asarray(draws, dtype=float)
    lo = np.percentile(draws, 5, axis=0)
    hi = np.percentile(draws, 95, axis=0)
    mid = np.percentile(draws, 50, axis=0)
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.fill_between(x, lo, hi, color="#2b6cb0", alpha=0.2, label="prior predictive 5–95%")
    ax.plot(x, mid, color="#2b6cb0", lw=1.6, label="prior predictive median")
    for i in range(min(40, draws.shape[0])):
        ax.plot(x, draws[i], color="#2b6cb0", lw=0.35, alpha=0.08)
    ax.plot(x, obs, color="#c05621", lw=1.2, label="observed context (training)")
    ax.set_title(title, loc="left", fontsize=10.8)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper left", fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return str(output)


def plot_prior_sensitivity(
    *,
    summary: pd.DataFrame,
    output: Path,
    title: str,
) -> str:
    _ensure_parent(output)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax0, ax1 = axes
    groups = [str(g) for g in summary["prior_scale_factor"]]
    amps = summary["posterior_seasonal_amplitude"].to_numpy(dtype=float)
    rhat = summary["max_r_hat"].to_numpy(dtype=float)
    ax0.bar(groups, amps, color="#2b6cb0")
    ax0.set_title("Posterior seasonal amplitude by prior scale", loc="left", fontsize=10)
    ax0.set_xlabel("prior scale factor")
    ax0.set_ylabel("annual amplitude")
    ax0.grid(True, axis="y", alpha=0.2)
    ax1.plot(groups, rhat, marker="o", color="#c05621")
    ax1.axhline(1.01, color="grey", ls="--", lw=1)
    ax1.set_title("Max R-hat by prior scale", loc="left", fontsize=10)
    ax1.set_xlabel("prior scale factor")
    ax1.set_ylabel("max R-hat")
    ax1.grid(True, alpha=0.2)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return str(output)


def plot_ppc_summary(
    *,
    dates: pd.Series,
    actual: np.ndarray,
    draws: np.ndarray,
    title: str,
    output: Path,
    ylabel: str,
) -> str:
    _ensure_parent(output)
    x = pd.to_datetime(dates)
    draws = np.asarray(draws, dtype=float)
    lo = np.percentile(draws, 2.5, axis=0)
    hi = np.percentile(draws, 97.5, axis=0)
    mid = np.percentile(draws, 50, axis=0)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.fill_between(x, lo, hi, color="#2b6cb0", alpha=0.25, label="posterior predictive 95%")
    ax.plot(x, mid, color="#2b6cb0", lw=1.5, label="posterior predictive median")
    ax.plot(x, actual, color="#c05621", lw=1.5, label="held-out context truth")
    ax.set_title(title, loc="left", fontsize=10.8)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper left", fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return str(output)
