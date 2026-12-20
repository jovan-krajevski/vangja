"""Mandatory classical baselines for the new loop.

Functions forecast on the original target scale; callers align forecasts to
observed test dates and compute the scaled Relative MAE with the same
maxabs/individual training scaling used by Vangja.  ARIMA/Holt-Winters fit
failures fall back to persistence and are recorded explicitly (no silent
fallbacks).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

try:  # optional dependency (uv sync --extra reproducibility)
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
except ImportError:  # pragma: no cover
    ARIMA = None
    ExponentialSmoothing = None


@dataclass
class BaselineSpec:
    code: str
    description: str
    func: Callable[[], np.ndarray]
    requires_statsmodels: bool = False
    fallback_notes: list[str] = field(default_factory=list)


def persistence(train_y: np.ndarray, horizon: int) -> np.ndarray:
    if len(train_y) == 0:
        return np.full(horizon, np.nan)
    return np.full(horizon, float(train_y[-1]))


def drift(train_y: np.ndarray, horizon: int) -> np.ndarray:
    n = len(train_y)
    if n < 2:
        return persistence(train_y, horizon)
    slope = (float(train_y[-1]) - float(train_y[0])) / (n - 1)
    return float(train_y[-1]) + slope * np.arange(1, horizon + 1, dtype=float)


def seasonal_naive(train_y: np.ndarray, horizon: int, period: int) -> np.ndarray:
    if len(train_y) < period:
        return persistence(train_y, horizon)
    last = np.asarray(train_y[-period:], dtype=float)
    return np.tile(last, horizon // period + 1)[:horizon]


def seasonal_naive_mean(train_y: np.ndarray, horizon: int, period: int) -> np.ndarray:
    n = len(train_y)
    n_cycles = n // period
    if n_cycles < 1:
        return np.full(horizon, float(np.mean(train_y)) if n else np.nan)
    mat = np.asarray(train_y[-(n_cycles * period) :], dtype=float).reshape(n_cycles, period)
    avg = mat.mean(axis=0)
    return np.tile(avg, horizon // period + 1)[:horizon]


def rolling_mean(train_y: np.ndarray, horizon: int, window: int) -> np.ndarray:
    if len(train_y) == 0:
        return np.full(horizon, np.nan)
    w = min(len(train_y), int(window))
    return np.full(horizon, float(np.mean(train_y[-w:])))


def global_mean(train_y: np.ndarray, horizon: int) -> np.ndarray:
    return np.full(horizon, float(np.mean(train_y)) if len(train_y) else np.nan)


_ARIMA_NONSEASONAL = [
    (1, 0, 0),
    (1, 1, 0),
    (1, 1, 1),
    (2, 1, 1),
    (2, 1, 2),
    (0, 1, 1),
    (1, 0, 1),
]
_ARIMA_SEASONAL_TEMPLATES = [(1, 1, 1, 1, 0, 0), (1, 1, 1, 1, 0, 1)]


def fit_arima(
    train_y: np.ndarray,
    horizon: int,
    *,
    order: tuple = (1, 1, 1),
    seasonal_order: tuple = (0, 0, 0, 0),
    fallback_notes: list[str] | None = None,
) -> np.ndarray:
    if ARIMA is None:
        if fallback_notes is not None:
            fallback_notes.append("statsmodels_missing")
        return persistence(train_y, horizon)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(
                np.asarray(train_y, dtype=float),
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            result = model.fit(method_kwargs={"maxiter": 300})
            forecast = np.asarray(result.forecast(steps=horizon), dtype=float)
        if forecast.shape != (horizon,) or not np.all(np.isfinite(forecast)):
            raise ValueError("non-finite ARIMA forecast")
        return forecast
    except Exception as exc:  # noqa: BLE001 - baselines must record fallback
        if fallback_notes is not None:
            fallback_notes.append(f"arima_fit_error: {type(exc).__name__}: {exc}")
        return persistence(train_y, horizon)


def fit_arima_best(
    train_y: np.ndarray,
    horizon: int,
    seasonal_period: int = 7,
    *,
    fallback_notes: list[str] | None = None,
) -> np.ndarray:
    if ARIMA is None:
        if fallback_notes is not None:
            fallback_notes.append("statsmodels_missing")
        return persistence(train_y, horizon)
    candidates = [(o, (0, 0, 0, 0)) for o in _ARIMA_NONSEASONAL]
    candidates += [
        (tuple(t[:3]), tuple(t[3:]) + (int(seasonal_period),))
        for t in _ARIMA_SEASONAL_TEMPLATES
    ]
    best_aic = np.inf
    best_forecast = None
    for order, seasonal_order in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ARIMA(
                    np.asarray(train_y, dtype=float),
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                result = model.fit(method_kwargs={"maxiter": 300})
                if result.aic < best_aic:
                    candidate = np.asarray(result.forecast(steps=horizon), dtype=float)
                    if candidate.shape == (horizon,) and np.all(np.isfinite(candidate)):
                        best_aic = float(result.aic)
                        best_forecast = candidate
        except Exception:
            continue
    if best_forecast is None:
        if fallback_notes is not None:
            fallback_notes.append("arima_best_no_finite_candidate")
        return persistence(train_y, horizon)
    return best_forecast


def fit_holt_winters(
    train_y: np.ndarray,
    horizon: int,
    *,
    seasonal_periods: int = 7,
    trend: str = "add",
    seasonal: str | None = "add",
    damped_trend: bool = False,
    fallback_notes: list[str] | None = None,
) -> np.ndarray:
    if ExponentialSmoothing is None:
        if fallback_notes is not None:
            fallback_notes.append("statsmodels_missing")
        return persistence(train_y, horizon)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                np.asarray(train_y, dtype=float),
                seasonal_periods=int(seasonal_periods),
                trend=trend,
                seasonal=seasonal,
                damped_trend=damped_trend,
                initialization_method="estimated",
            )
            result = model.fit(optimized=True)
            forecast = np.asarray(result.forecast(steps=horizon), dtype=float)
        if forecast.shape != (horizon,) or not np.all(np.isfinite(forecast)):
            raise ValueError("non-finite Holt-Winters forecast")
        return forecast
    except Exception as exc:  # noqa: BLE001
        if fallback_notes is not None:
            fallback_notes.append(f"holt_winters_fit_error: {type(exc).__name__}: {exc}")
        return persistence(train_y, horizon)


def seasonal_index_forecast(
    train_frame: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    *,
    context_curve_train: np.ndarray | None,
    context_curve_future: np.ndarray | None,
    fallback_notes: list[str] | None = None,
) -> np.ndarray:
    """Model-free context-shape plug-in baseline.

    Regresses raw training target on intercept, linear time and the context's
    annual seasonal curve evaluated on the same calendar dates; forecasts on
    the future dates.  Returns persistence if context curve is unavailable or
    the regression is degenerate.
    """
    y = pd.to_numeric(train_frame["y"], errors="coerce").to_numpy(dtype=float)
    if context_curve_train is None or context_curve_future is None:
        if fallback_notes is not None:
            fallback_notes.append("seasonal_index_context_unavailable")
        return persistence(y, len(future_dates))
    try:
        n = len(y)
        if len(context_curve_train) != n or n < 4:
            raise ValueError("length mismatch")
        t = np.linspace(-1.0, 0.0, n, dtype=float)
        X = np.column_stack([np.ones(n), t, np.asarray(context_curve_train, dtype=float)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        tf = np.linspace(0.0, 1.0, len(future_dates), dtype=float)
        Xf = np.column_stack(
            [np.ones(len(future_dates)), tf, np.asarray(context_curve_future, dtype=float)]
        )
        out = Xf @ coef
        if not np.all(np.isfinite(out)):
            raise ValueError("non-finite forecast")
        return np.asarray(out, dtype=float)
    except Exception as exc:  # noqa: BLE001
        if fallback_notes is not None:
            fallback_notes.append(f"seasonal_index_error: {type(exc).__name__}: {exc}")
        return persistence(y, len(future_dates))


def make_baseline_specs(
    *,
    train_y: np.ndarray,
    horizon: int,
    freq: str,
    seasonal_period: int,
    rolling_windows: tuple[int, ...] = (7, 30),
    arima_seasonal_period: int = 7,
) -> list[BaselineSpec]:
    """Build the mandatory baseline list adapted to frequency/period."""

    def spec(code, description, factory, *, requires_statsmodels=False):
        notes: list[str] = []
        return BaselineSpec(
            code,
            description,
            lambda: factory(notes),
            requires_statsmodels=requires_statsmodels,
            fallback_notes=notes,
        )

    bus = dict(freq=freq, seasonal_period=seasonal_period, horizon=horizon)
    del bus
    return [
        spec("persistence", "last training value carried forward", lambda _n: persistence(train_y, horizon)),
        spec("drift", "random walk with training-window drift", lambda _n: drift(train_y, horizon)),
        spec("seasonal_naive", f"repeat last seasonal cycle (p={seasonal_period})", lambda _n: seasonal_naive(train_y, horizon, seasonal_period)),
        spec("seasonal_naive_mean", f"average seasonal cycle (p={seasonal_period})", lambda _n: seasonal_naive_mean(train_y, horizon, seasonal_period)),
        spec("rolling_mean_7", "constant mean of last 7 training values", lambda _n: rolling_mean(train_y, horizon, 7)),
        spec("rolling_mean_30", "constant mean of last 30 training values", lambda _n: rolling_mean(train_y, horizon, 30)),
        spec("global_mean", "constant mean of all training values", lambda _n: global_mean(train_y, horizon)),
        spec("arima_111", "ARIMA(1,1,1)", lambda notes: fit_arima(train_y, horizon, order=(1, 1, 1), fallback_notes=notes), requires_statsmodels=True),
        spec("arima_211", "ARIMA(2,1,1)", lambda notes: fit_arima(train_y, horizon, order=(2, 1, 1), fallback_notes=notes), requires_statsmodels=True),
        spec(
            "arima_best",
            "AIC-selected ARIMA/SARIMA over a small frozen candidate set",
            lambda notes: fit_arima_best(train_y, horizon, seasonal_period=arima_seasonal_period, fallback_notes=notes),
            requires_statsmodels=True,
        ),
        spec(
            "hw_aa",
            f"Holt-Winters additive trend/additive seasonal (p={arima_seasonal_period})",
            lambda notes: fit_holt_winters(train_y, horizon, seasonal_periods=arima_seasonal_period, trend="add", seasonal="add", damped_trend=False, fallback_notes=notes),
            requires_statsmodels=True,
        ),
        spec(
            "hw_am",
            f"Holt-Winters additive trend/multiplicative seasonal (p={arima_seasonal_period})",
            lambda notes: fit_holt_winters(train_y, horizon, seasonal_periods=arima_seasonal_period, trend="add", seasonal="mul", damped_trend=False, fallback_notes=notes),
            requires_statsmodels=True,
        ),
        spec(
            "hw_da",
            f"Holt-Winters damped additive trend/additive seasonal (p={arima_seasonal_period})",
            lambda notes: fit_holt_winters(train_y, horizon, seasonal_periods=arima_seasonal_period, trend="add", seasonal="add", damped_trend=True, fallback_notes=notes),
            requires_statsmodels=True,
        ),
    ]


MANDATORY_BASELINES = [
    "persistence",
    "drift",
    "seasonal_naive",
    "seasonal_naive_mean",
    "rolling_mean_7",
    "rolling_mean_30",
    "global_mean",
    "arima_111",
    "arima_211",
    "arima_best",
    "hw_aa",
    "hw_am",
    "hw_da",
    "seasonal_index_baseline",
]


__all__ = [
    "BaselineSpec",
    "MANDATORY_BASELINES",
    "persistence",
    "drift",
    "seasonal_naive",
    "seasonal_naive_mean",
    "rolling_mean",
    "global_mean",
    "fit_arima",
    "fit_arima_best",
    "fit_holt_winters",
    "seasonal_index_forecast",
    "make_baseline_specs",
]
