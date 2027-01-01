"""Canonical model families, fast/full configurations and development case runners.

Every case is executed by the autonomous ``run_all`` development campaign
(baseline matrix, targeted experiments and four-family guardrail battery) and
can also be rerun individually with ``/loop/dev/challenge/model <case-id>``.
All results on the datasets in this module are development-only, never final
benchmark/test-set claims. Fast mode follows §0.1.6.1 of the challenge-loop
guide: one split/origin, fast inference (MAP/MAPX; small NUTS source when
posterior transfer is needed), deterministic seed 42, and the fixed stock
subset only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .artifacts import (
    now_iso,
    record_fit_info,
    run_dir_for,
    sanitize_json_value,
    write_json,
)
from .fixtures import (
    DATASET_IDS,
    STOCKS_CHALLENGE_TICKERS,
    FixtureUnavailable,
    fixture_splits,
    load_fixture_frames,
    verify_fixture,
)
from .paths import relative_to_root

FAST_NUTS = {
    "method": "nuts",
    "nuts_sampler": "nutpie",
    "samples": 500,
    "tune": 500,
    "chains": 2,
    "cores": 2,
    "target_accept": 0.9,
}
FULL_NUTS = {
    "method": "nuts",
    "nuts_sampler": "pymc",
    "samples": 1000,
    "tune": 1000,
    "chains": 4,
    "cores": 4,
    "target_accept": 0.9,
}
SEED = 42


@dataclass(frozen=True)
class ModelCase:
    case_id: str
    family: str
    spec_id: str
    datasets: tuple[str, ...]
    description: str
    exact_model: str
    references: dict[str, Any] = field(default_factory=dict)
    tolerance: float = 0.05

    @property
    def command(self) -> str:
        return f"/loop/dev/challenge/model {self.case_id}"


MODEL_CASES: dict[str, ModelCase] = {
    # Model 1 — Prophet-like basis gate
    "M1-AIR-ADD": ModelCase(
        "M1-AIR-ADD",
        "model1",
        "models/model-1-prophet-like",
        ("D-AIR",),
        "Air Passengers additive Prophet-like model",
        "LinearTrend() + FourierSeasonality(365.25,10) + FourierSeasonality(7,3)",
        {"mse": 1988.497, "rmse": 44.593, "mae": 34.349, "mape": 0.067574},
    ),
    "M1-AIR-MULT": ModelCase(
        "M1-AIR-MULT",
        "model1",
        "models/model-1-prophet-like",
        ("D-AIR",),
        "Air Passengers centered-multiplicative Prophet-like model",
        "LinearTrend() ** (FourierSeasonality(365.25,10) + FourierSeasonality(7,3))",
        {"mse": 629.011, "rmse": 25.080, "mae": 21.254, "mape": 0.042670},
    ),
    "M1-AIR-INFER": ModelCase(
        "M1-AIR-INFER",
        "model1",
        "models/model-1-prophet-like",
        ("D-AIR",),
        "Inference-method comparison on Air Passengers multiplicative model",
        "multiplicative model with mapx, map, advi and nuts",
        {
            "mapx": {"mse": 629.011, "rmse": 25.080, "mae": 21.254, "mape": 0.042670},
            "map": {"mse": 648.634, "rmse": 25.468, "mae": 21.180, "mape": 0.042348},
            "advi": {"mse": 490.517, "rmse": 22.148, "mae": 19.328, "mape": 0.040094},
            "nuts": {"mse": 698.054, "rmse": 26.421, "mae": 22.330, "mape": 0.044714},
        },
        tolerance=0.15,
    ),
    "M1-PEYTON": ModelCase(
        "M1-PEYTON",
        "model1",
        "models/model-1-prophet-like",
        ("D-PEYTON",),
        "Peyton Manning daily Prophet-like model",
        "LinearTrend() + FS(365.25,10) + FS(12,5) + FS(7,3)",
        {"mse": 0.302963, "rmse": 0.550421, "mae": 0.431980, "mape": 0.055724},
    ),
    "M1-MULTI-SEQ": ModelCase(
        "M1-MULTI-SEQ",
        "model1",
        "models/model-1-prophet-like",
        ("D-MULTISTORE",),
        "Sequential per-store fitting on five-store fixture",
        "LinearTrend(15) + FS(365.25,10) + FS(7,3) per store",
        {
            "store_north": {
                "mse": 65.589,
                "rmse": 8.099,
                "mae": 6.451,
                "mape": 0.0342,
            }
        },
    ),
    "M1-MULTI-SIM": ModelCase(
        "M1-MULTI-SIM",
        "model1",
        "models/model-1-prophet-like",
        ("D-MULTISTORE",),
        "Simultaneous individual-pooled fitting on five-store fixture",
        "LinearTrend(15, individual) + FS(365.25,10,individual) + FS(7,3,individual)",
        {
            "store_north": {
                "mse": 65.489,
                "rmse": 8.093,
                "mae": 6.445,
                "mape": 0.0342,
            }
        },
    ),
    "M1-CAVEAT": ModelCase(
        "M1-CAVEAT",
        "model1",
        "models/model-1-prophet-like",
        ("D-AIR", "D-PEYTON"),
        "Dilution caveat combining monthly Air and daily Peyton series",
        "individual LinearTrend + FS(365.25,10) + FS(12,5) + FS(7,3)",
        {
            "air_simultaneous_mse": 2625.194,
            "peyton_simultaneous_mse": 0.893486,
        },
        tolerance=0.15,
    ),
    # Model 2 — TimeSeers-like hierarchical
    "M2-INDIVIDUAL": ModelCase(
        "M2-INDIVIDUAL",
        "model2",
        "models/model-2-timeseers-like",
        ("D-TIMESEERS",),
        "TimeSeers synthetic individual-pooled model",
        "LinearTrend(10,individual) + FS365(5,individual) + FS7(2,individual)",
        {"mean_rmse": 133.49, "mean_mae": 106.82},
    ),
    "M2-PARTIAL": ModelCase(
        "M2-PARTIAL",
        "model2",
        "models/model-2-timeseers-like",
        ("D-TIMESEERS",),
        "TimeSeers synthetic partial-pooled model",
        "LinearTrend(10,partial,shrink=10) + FS365(5,partial,shrink=1000) + FS7(2,partial,shrink=1000)",
        {"mean_rmse": 133.49, "mean_mae": 106.82},
    ),
    "M2-UNIFORM": ModelCase(
        "M2-UNIFORM",
        "model2",
        "models/model-2-timeseers-like",
        ("D-TIMESEERS",),
        "TimeSeers uniform-multiplier variants (`**`, `*`, anchor)",
        "partial model + UniformConstant(-1,1) ** FS365 + FS7; raw * and shared_anchor variants",
        {"mean_rmse": 99.800, "mean_mae": 79.536},
    ),
    "M2-NORMAL": ModelCase(
        "M2-NORMAL",
        "model2",
        "models/model-2-timeseers-like",
        ("D-TIMESEERS",),
        "TimeSeers normal-multiplier variants (`**`, `*`, partial)",
        "partial model + NormalConstant(0,1) ** FS365 + FS7; raw * and partial variants",
        {},
    ),
    "M2-BETA": ModelCase(
        "M2-BETA",
        "model2",
        "models/model-2-timeseers-like",
        ("D-TIMESEERS",),
        "TimeSeers beta-multiplier variants (`**`, `*`, positive support)",
        "partial model + BetaConstant(-1,1,1,1) ** FS365 + FS7; raw *, partial, positive probe",
        {},
    ),
    "M2-TREND": ModelCase(
        "M2-TREND",
        "model2",
        "models/model-2-timeseers-like",
        ("D-TIMESEERS",),
        "FlatTrend versus LinearTrend on TimeSeers synthetic fixture",
        "FlatTrend(partial,shrink=10) + partial FS365 + FS7",
        {},
    ),
    "M2-RADTKE-HIER": ModelCase(
        "M2-RADTKE-HIER",
        "model2",
        "models/model-2-timeseers-like",
        ("D-RADTKE",),
        "Tim Radtke hierarchy-only baseline (no transfer)",
        "FlatTrend(individual) + partial Fourier year/quarter/month/week",
        {},
    ),
    # Model 3 — transfer only
    "M3-RADTKE": ModelCase(
        "M3-RADTKE",
        "model3",
        "models/model-3-transfer-only",
        ("D-RADTKE",),
        "Tim Radtke temperature -> bike sales transfer without context in likelihood",
        "source FlatTrend + FS365; target baseline/parametric/prior_from_idata",
        {
            "baseline": {"mse": 3563.91, "rmse": 59.70, "mae": 52.58, "mape": 2.86},
            "parametric": {"mse": 472.83, "rmse": 21.74, "mae": 17.34, "mape": 0.90},
            "prior_from_idata": {
                "mse": 473.96,
                "rmse": 21.77,
                "mae": 17.36,
                "mape": 0.90,
            },
        },
        tolerance=0.10,
    ),
    "M3-SMARTHOME": ModelCase(
        "M3-SMARTHOME",
        "model3",
        "models/model-3-transfer-only",
        ("D-SMARTHOME",),
        "Boston temperature transfer to four smart-home appliance series",
        "target FlatTrend + UniformConstant ** FS365 + FS7; `*` variant too",
        {},
    ),
    "M3-STOCKS": ModelCase(
        "M3-STOCKS",
        "model3",
        "models/model-3-transfer-only",
        ("D-STOCKS",),
        "S&P 500 context transfer to fixed challenge stock subset",
        "source ^GSPC maxabs complete; target main/transfer_only vs controls",
        {},
        tolerance=0.15,
    ),
    "M3-SYNTHETIC": ModelCase(
        "M3-SYNTHETIC",
        "model3",
        "models/model-3-transfer-only",
        ("D-TIMESEERS",),
        "All-year synthetic context transfer to five gapped product series",
        "source FlatTrend + FS365; target partial FlatTrend + FS365 + FS7",
        {},
        tolerance=0.15,
    ),
    # Model 4 — transfer + hierarchy (context in target likelihood)
    "M4-RADTKE": ModelCase(
        "M4-RADTKE",
        "model4",
        "models/model-4-transfer-hierarchy",
        ("D-RADTKE",),
        "Tim Radtke hierarchical co-learning model",
        "temperature + bike_sales combined; FlatTrend(individual) + partial Fourier with prior_from_idata",
        {"mse": 459.83, "rmse": 21.44, "mae": 17.05, "mape": 0.88},
        tolerance=0.05,
    ),
    "M4-SMARTHOME": ModelCase(
        "M4-SMARTHOME",
        "model4",
        "models/model-4-transfer-hierarchy",
        ("D-SMARTHOME",),
        "Smart-home combined temperature/appliance hierarchical transfer model",
        "combined train/test frames + UniformConstant ** FS365 + FS7",
        {
            "Fridge [kW]": {
                "mse": 0.000159,
                "rmse": 0.012626,
                "mae": 0.009965,
                "mape": 0.1498,
            }
        },
        tolerance=0.10,
    ),
    "M4-STOCKS": ModelCase(
        "M4-STOCKS",
        "model4",
        "models/model-4-transfer-hierarchy",
        ("D-STOCKS",),
        "Stock target + ^GSPC context group with partial pooling and transfer",
        "context_group/combined configs; context excluded from target aggregates",
        {},
        tolerance=0.15,
    ),
    "M4-SYNTHETIC": ModelCase(
        "M4-SYNTHETIC",
        "model4",
        "models/model-4-transfer-hierarchy",
        ("D-TIMESEERS",),
        "All-year context included in target likelihood plus posterior transfer",
        "same target architecture as M3-SYNTHETIC with include_source_in_target",
        {},
        tolerance=0.15,
    ),
}

MANUAL_DATASET_COMMANDS = [f"/loop/dev/challenge/dataset {ds}" for ds in DATASET_IDS]
MANUAL_MODEL_COMMANDS = [case.command for case in MODEL_CASES.values()]
DATASET_COMMANDS = MANUAL_DATASET_COMMANDS
MODEL_COMMANDS = MANUAL_MODEL_COMMANDS


def model_case_registry() -> dict[str, Any]:
    return {case_id: case.__dict__ for case_id, case in MODEL_CASES.items()}


# ---------------------------------------------------------------------------
# Fitting / evaluation helpers
# ---------------------------------------------------------------------------


def _ensure_series(df: pd.DataFrame, default: str = "series") -> pd.DataFrame:
    out = df.copy()
    if "series" not in out.columns:
        out["series"] = default
    out["ds"] = pd.to_datetime(out["ds"])
    return out[["ds", "y", "series"]]


def _finite_metrics(metrics: pd.DataFrame) -> dict[str, float]:
    if metrics is None or metrics.empty:
        return {}
    row = metrics.iloc[0]
    return {key: float(row[key]) for key in ("mse", "rmse", "mae", "mape")}


def _interval_diagnostics(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    nominal: float = 0.95,
) -> dict[str, Any]:
    """Diagnostics for a central prediction interval on matched rows.

    All scored keys are lower-is-better so the campaign can compare them with
    the same improvement/regression policy: midpoint error measures interval
    centering relative to the point forecast, coverage error measures
    calibration, and the weighted interval score (WIS) combines coverage and
    sharpness into a proper score. Raw coverage and width are retained as
    informational fields.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    mask = (
        np.isfinite(y_true)
        & np.isfinite(y_hat)
        & np.isfinite(lower)
        & np.isfinite(upper)
    )
    if not mask.any():
        return {}
    y_true = y_true[mask]
    y_hat = y_hat[mask]
    lower = lower[mask]
    upper = upper[mask]
    alpha = 1.0 - float(nominal)
    midpoint = 0.5 * (lower + upper)
    width = upper - lower
    coverage = float(np.mean((y_true >= lower) & (y_true <= upper)))
    wis = (
        width
        + (2.0 / alpha) * np.maximum(lower - y_true, 0.0)
        + (2.0 / alpha) * np.maximum(y_true - upper, 0.0)
    )
    return {
        "interval_midpoint_mae": float(np.mean(np.abs(midpoint - y_hat))),
        "coverage_95": coverage,
        "interval_coverage_error_95": float(abs(coverage - nominal)),
        "interval_score_95": float(np.mean(wis)),
        "interval_mean_width_95": float(np.mean(width)),
    }


def _uncertainty_metrics(
    model: Any,
    test_df: pd.DataFrame,
    *,
    horizon: int,
    uncertainty_samples: int = 200,
) -> dict[str, Any]:
    """Compute interval diagnostics for complete, partial or individual models.

    Multi-series models are aligned by each series' group code from
    ``model.groups_`` (falling back to group 0 for single-group models); matched
    rows across target series are pooled for the interval diagnostics.
    """
    try:
        unc = model.predict_uncertainty(
            horizon=horizon,
            freq="D",
            uncertainty_samples=uncertainty_samples,
            interval_width=0.95,
            random_seed=SEED,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostics must not crash case
        return {"error": f"{type(exc).__name__}: {exc}"}
    if unc is None or unc.empty or "ds" not in unc.columns:
        return {"error": "predict_uncertainty returned no dated intervals"}
    test = test_df.copy()
    if "series" not in test.columns:
        test["series"] = "series"
    groups = getattr(model, "groups_", None) or {0: "series"}
    rows = []
    matched_series: list[str] = []
    for series_name, part in test.groupby("series", sort=True):
        code = next(
            (k for k, v in groups.items() if str(v) == str(series_name)),
            None,
        )
        if code is None and len(groups) == 1:
            code = next(iter(groups))
        if code is None:
            continue
        yhat_col = f"yhat_{code}"
        lower_col = f"yhat_lower_{code}"
        upper_col = f"yhat_upper_{code}"
        if not {yhat_col, lower_col, upper_col}.issubset(unc.columns):
            continue
        pred = unc[["ds", yhat_col, lower_col, upper_col]].rename(
            columns={yhat_col: "yhat", lower_col: "lower", upper_col: "upper"}
        )
        merged = part[["ds", "y"]].merge(pred, on="ds", how="inner")
        if merged.empty:
            continue
        rows.append(merged)
        matched_series.append(str(series_name))
    if not rows:
        return {"error": "no matching test dates for uncertainty diagnostics"}
    combined = pd.concat(rows, ignore_index=True)
    out = _interval_diagnostics(
        combined["y"].to_numpy(),
        combined["yhat"].to_numpy(),
        combined["lower"].to_numpy(),
        combined["upper"].to_numpy(),
    )
    out["matched_rows"] = len(combined)
    out["series_count"] = len(matched_series)
    return out


def _combine_uncertainty_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Average numeric interval diagnostics across per-series model fits."""
    numeric: dict[str, list[float]] = {}
    matched = 0
    for record in records:
        if not isinstance(record, dict) or "error" in record:
            continue
        matched += int(record.get("matched_rows", 0))
        for key, value in record.items():
            if key in {"matched_rows", "series_count"}:
                continue
            if isinstance(value, (int, float)) and np.isfinite(value):
                numeric.setdefault(key, []).append(float(value))
    if not numeric:
        return {"error": "no interval diagnostics available"}
    out: dict[str, Any] = {
        key: float(np.mean(values)) for key, values in numeric.items()
    }
    out["matched_rows"] = matched
    out["series_count"] = len(records)
    return out


def _metrics_records(metrics: pd.DataFrame) -> dict[str, dict[str, float]]:
    records: dict[str, dict[str, float]] = {}
    if metrics is None:
        return records
    for name, row in metrics.iterrows():
        records[str(name)] = {
            key: float(row[key]) for key in ("mse", "rmse", "mae", "mape")
        }
    return records


def _fit(model: Any, data: pd.DataFrame, method_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(method_cfg)
    if "progressbar" not in cfg:
        cfg["progressbar"] = False
    if "random_seed" not in cfg:
        cfg["random_seed"] = SEED
    method = cfg.get("method", "mapx")
    if method == "nuts":  # never pass explicit step with nuts_sampler
        cfg.setdefault("target_accept", 0.9)
        cfg.pop("step", None)
    info = model.fit(data, **cfg)
    return info or {}


def _predict_future(model: Any, *, horizon: int, freq: str = "D") -> pd.DataFrame:
    future = model.predict(horizon=horizon, freq=freq)
    if "ds" in future.columns:
        future["ds"] = pd.to_datetime(future["ds"])
    return future


def _forecast_horizon(train_df: pd.DataFrame, test_df: pd.DataFrame) -> int:
    """Calendar steps after ``train_df``'s last date needed to cover test.

    Vangja's ``predict(horizon=N, freq="D")`` returns observed historical dates
    plus N daily future dates.  Transfer/test evaluations need the future date
    grid to reach the latest test timestamp, otherwise ``metrics`` cannot match
    dates (implicitly returning no matching dates).
    """
    if train_df is None or test_df is None or train_df.empty or test_df.empty:
        return 0
    train_max = pd.to_datetime(train_df["ds"]).max()
    test_max = pd.to_datetime(test_df["ds"]).max()
    if pd.isna(train_max) or pd.isna(test_max) or test_max <= train_max:
        return 0
    return max(0, int((test_max - train_max).days))


def _metrics_for_model(
    model: Any,
    test_df: pd.DataFrame,
    future: pd.DataFrame,
    *,
    pool_type: str = "complete",
) -> pd.DataFrame:
    from vangja.utils import metrics

    group_mapping = getattr(model, "groups_", None)
    try:
        return metrics(
            test_df,
            future,
            pool_type=pool_type,
            group_mapping=group_mapping if pool_type != "complete" else None,
        )
    except Exception:  # noqa: BLE001
        return metrics(test_df, future, pool_type=pool_type)


def _relative_mae_for_frame(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    future: pd.DataFrame,
    *,
    model: Any | None = None,
) -> float | None:
    from vangja.utils import persistence_forecast, relative_mae

    try:
        persistence = persistence_forecast(train_df, test_df)
        group_mapping = getattr(model, "groups_", None) if model is not None else None
        values = []
        for series_name, part in test_df.groupby("series"):
            if model is not None and group_mapping:
                code = next(
                    (k for k, v in group_mapping.items() if v == series_name), None
                )
                yhat_col = f"yhat_{code}" if code is not None else "yhat_0"
            else:
                yhat_col = "yhat_0"
            merged = part.merge(future[["ds", yhat_col]], on="ds", how="inner").dropna()
            if merged.empty:
                continue
            pers = persistence[persistence["series"] == series_name][
                ["ds", "yhat"]
            ].rename(columns={"yhat": "pers"})
            merged = merged.merge(pers, on="ds", how="left")
            value = relative_mae(merged["y"], merged[yhat_col], merged["pers"])
            if np.isfinite(value):
                values.append(float(value))
        if values:
            return float(np.median(values))
    except Exception:  # noqa: BLE001
        return None
    return None


def _gate_check(
    case: ModelCase,
    observed: dict[str, Any],
    *,
    method_key: str | None = None,
) -> dict[str, Any]:
    refs = case.references
    if method_key and method_key in refs and isinstance(refs[method_key], dict):
        refs = refs[method_key]
    comparisons: list[dict[str, Any]] = []
    tolerance = case.tolerance
    lower_is_better = {"mse", "rmse", "mae", "mape"}
    for key in ("mse", "rmse", "mae", "mape"):
        if key in refs and isinstance(observed, dict) and key in observed:
            ref = float(refs[key])
            obs = float(observed[key])
            rel = abs(obs - ref) / abs(ref) if ref else abs(obs - ref)
            # One-sided sanity gate for lower-is-better errors: degradation
            # beyond the reference tolerance fails, but a model that is
            # *better* than the reference is never rejected for being
            # over-improved.
            if key in lower_is_better:
                bound = ref * (1.0 + tolerance)
                within = obs <= bound
                bound_side = "upper"
            else:
                bound = ref * (1.0 + tolerance)
                within = rel <= tolerance
                bound_side = "two_sided"
            comparisons.append(
                {
                    "metric": key,
                    "reference": ref,
                    "observed": obs,
                    "relative_error": rel,
                    "signed_relative_error": (
                        (obs - ref) / abs(ref) if ref else obs - ref
                    ),
                    "bound": bound,
                    "bound_side": bound_side,
                    "within_tolerance": within,
                }
            )
    if not comparisons:
        finite = all(
            np.isfinite(float(v))
            for v in observed.values()
            if isinstance(v, (int, float, np.floating))
        )
        return {
            "kind": "finite_nonreference",
            "passed": bool(finite),
            "tolerance": tolerance,
            "comparisons": [],
            "note": "no stored reference metrics; finiteness recorded",
        }
    return {
        "kind": "reference_tolerance",
        "passed": all(c["within_tolerance"] for c in comparisons),
        "tolerance": tolerance,
        "comparisons": comparisons,
    }


def _run_simple_air(case_id: str, *, full: bool, run_id: str | None) -> dict[str, Any]:
    from vangja import FourierSeasonality, LinearTrend

    split = fixture_splits("D-AIR")
    train, test = split["train"], split["test"]
    if case_id == "M1-AIR-ADD":
        model = (
            LinearTrend() + FourierSeasonality(365.25, 10) + FourierSeasonality(7, 3)
        )
    else:
        model = LinearTrend() ** (
            FourierSeasonality(365.25, 10) + FourierSeasonality(7, 3)
        )
    fit_cfg = {"method": "mapx", "random_seed": SEED, "progressbar": False}
    info = _fit(model, train, fit_cfg)
    future = _predict_future(model, horizon=365, freq="D")
    metrics = _metrics_for_model(model, test, future, pool_type="complete")
    observed = _finite_metrics(metrics)
    gate = _gate_check(MODEL_CASES[case_id], observed)
    uncertainty = _uncertainty_metrics(model, test, horizon=365)
    return {
        "status": "passed" if gate["passed"] else "failed",
        "metrics": observed,
        "uncertainty": uncertainty,
        "gate": gate,
        "fit_info": info,
        "fit_config": fit_cfg,
        "predictions_rows": len(future),
    }


def _run_air_infer(full: bool) -> dict[str, Any]:
    from vangja import FourierSeasonality, LinearTrend

    split = fixture_splits("D-AIR")
    train, test = split["train"], split["test"]

    def create() -> Any:
        return LinearTrend(n_changepoints=25) ** (
            FourierSeasonality(365.25, 10) + FourierSeasonality(7, 3)
        )

    configs = {
        "mapx": {"method": "mapx", "random_seed": SEED, "progressbar": False},
        "map": {"method": "map", "random_seed": SEED, "progressbar": False},
        "advi": {
            "method": "advi",
            "n": 50000,
            "samples": 1000,
            "random_seed": SEED,
            "progressbar": False,
        },
        "nuts": {
            **(FULL_NUTS if full else FAST_NUTS),
            "random_seed": SEED,
            "progressbar": False,
        },
    }
    arms: dict[str, Any] = {}
    all_fit_info: dict[str, Any] = {}
    for name, cfg in configs.items():
        model = create()
        info = _fit(model, train, cfg)
        future = _predict_future(model, horizon=365, freq="D")
        metrics = _metrics_for_model(model, test, future, pool_type="complete")
        observed = _finite_metrics(metrics)
        gate = _gate_check(MODEL_CASES["M1-AIR-INFER"], observed, method_key=name)
        uncertainty = _uncertainty_metrics(model, test, horizon=365)
        arms[name] = {
            "metrics": observed,
            "uncertainty": uncertainty,
            "gate": gate,
            "fit_config": cfg,
            "status": "passed" if gate["passed"] else "failed",
        }
        all_fit_info[name] = info
    passed = all(arm["status"] == "passed" for arm in arms.values())
    return {
        "status": "passed" if passed else "failed",
        "arms": arms,
        "fit_info": all_fit_info,
    }


def _run_peyton() -> dict[str, Any]:
    from vangja import FourierSeasonality, LinearTrend

    split = fixture_splits("D-PEYTON")
    train, test = split["train"], split["test"]
    model = (
        LinearTrend()
        + FourierSeasonality(365.25, 10)
        + FourierSeasonality(12, 5)
        + FourierSeasonality(7, 3)
    )
    cfg = {"method": "mapx", "random_seed": SEED, "progressbar": False}
    info = _fit(model, train, cfg)
    future = _predict_future(model, horizon=365, freq="D")
    metrics = _metrics_for_model(model, test, future, pool_type="complete")
    observed = _finite_metrics(metrics)
    gate = _gate_check(MODEL_CASES["M1-PEYTON"], observed)
    return {
        "status": "passed" if gate["passed"] else "failed",
        "metrics": observed,
        "gate": gate,
        "fit_info": info,
        "fit_config": cfg,
    }


def _run_multistore(case_id: str) -> dict[str, Any]:
    from vangja import FourierSeasonality, LinearTrend

    split = fixture_splits("D-MULTISTORE")
    train, test = split["train"], split["test"]
    cfg = {"method": "mapx", "random_seed": SEED, "progressbar": False}
    all_fit_info: dict[str, Any] = {}
    uncertainty: dict[str, Any] = {}
    if case_id == "M1-MULTI-SEQ":
        per_series_metrics: dict[str, Any] = {}
        combined_rows = []
        uncertainty_records = []
        for name, part in train.groupby("series", sort=True):
            model = (
                LinearTrend(n_changepoints=15)
                + FourierSeasonality(365.25, 10)
                + FourierSeasonality(7, 3)
            )
            info = _fit(model, part, cfg)
            all_fit_info[name] = info
            future = _predict_future(model, horizon=365, freq="D")
            test_part = test[test["series"] == name]
            m = _metrics_for_model(model, test_part, future, pool_type="complete")
            per_series_metrics[name] = _finite_metrics(m)
            combined_rows.append(m.rename(index={m.index[0]: name}))
            uncertainty_records.append(
                _uncertainty_metrics(model, test_part, horizon=365)
            )
        observed_all = per_series_metrics
        uncertainty = _combine_uncertainty_metrics(uncertainty_records)
    else:
        model = (
            LinearTrend(
                n_changepoints=15,
                pool_type="individual",
                delta_pool_type="individual",
            )
            + FourierSeasonality(365.25, 10, pool_type="individual")
            + FourierSeasonality(7, 3, pool_type="individual")
        )
        info = _fit(
            model,
            train,
            {**cfg, "scale_mode": "individual"},
        )
        all_fit_info["combined"] = info
        future = _predict_future(model, horizon=365, freq="D")
        m_all = _metrics_for_model(model, test, future, pool_type="individual")
        observed_all = _metrics_records(m_all)
        uncertainty = _uncertainty_metrics(model, test, horizon=365)
    gate = _gate_check(
        MODEL_CASES[case_id],
        observed_all.get("store_north", {}),
    )
    finite_ok = all(
        all(np.isfinite(v) for v in rec.values())
        for rec in observed_all.values()
        if rec
    )
    return {
        "status": "passed" if finite_ok and gate["passed"] else "failed",
        "per_series_metrics": observed_all,
        "uncertainty": uncertainty,
        "gate": gate,
        "fit_info": all_fit_info,
        "fit_config": cfg,
    }


def _run_caveat() -> dict[str, Any]:
    from vangja import FourierSeasonality, LinearTrend
    from vangja.utils import filter_predictions_by_series, metrics

    air = fixture_splits("D-AIR")
    pey = fixture_splits("D-PEYTON")
    air_train, air_test = air["train"].assign(series="air_passengers"), air[
        "test"
    ].assign(series="air_passengers")
    pey_train, pey_test = pey["train"].assign(series="peyton_manning"), pey[
        "test"
    ].assign(series="peyton_manning")
    combined_train = pd.concat([air_train, pey_train], ignore_index=True)
    cfg = {
        "method": "mapx",
        "random_seed": SEED,
        "progressbar": False,
        "scale_mode": "individual",
    }
    model = (
        LinearTrend(pool_type="individual", delta_pool_type="individual")
        + FourierSeasonality(365.25, 10, pool_type="individual")
        + FourierSeasonality(12, 5, pool_type="individual")
        + FourierSeasonality(7, 3, pool_type="individual")
    )
    info = _fit(model, combined_train, cfg)
    future = _predict_future(model, horizon=730, freq="D")
    groups = getattr(model, "groups_", {})
    air_code = next((k for k, v in groups.items() if v == "air_passengers"), 0)
    pey_code = next((k for k, v in groups.items() if v == "peyton_manning"), 1)
    air_pred = filter_predictions_by_series(
        future,
        air_train,
        yhat_col=f"yhat_{air_code}",
        horizon=730,
    )
    pey_pred = filter_predictions_by_series(
        future,
        pey_train,
        yhat_col=f"yhat_{pey_code}",
        horizon=365,
    )
    air_metrics = _finite_metrics(metrics(air_test, air_pred, "complete"))
    pey_metrics = _finite_metrics(metrics(pey_test, pey_pred, "complete"))
    # Expected dilution direction: simultaneous MSE worse than sequential for
    # the long-gap series (Peyton), recorded rather than requiring exact match.
    dilution_ok = pey_metrics.get("mse", 0) > MODEL_CASES["M1-PEYTON"].references["mse"]
    return {
        "status": "passed" if dilution_ok else "failed",
        "metrics": {
            "air_passengers_simultaneous": air_metrics,
            "peyton_manning_simultaneous": pey_metrics,
        },
        "gate": {
            "kind": "qualitative_dilution_direction",
            "passed": dilution_ok,
            "note": "simultaneous Peyton MSE should be worse than sequential reference",
        },
        "fit_info": info,
        "fit_config": cfg,
    }


def _timeseers_gapped() -> pd.DataFrame:
    frames = load_fixture_frames("D-TIMESEERS")
    return frames["data.csv"]


def _fit_timeseers_in_sample(model: Any, *, method: str = "mapx") -> dict[str, Any]:

    df = _timeseers_gapped()
    cfg = {
        "method": method,
        "random_seed": SEED,
        "progressbar": False,
        "scaler": "maxabs",
        "scale_mode": "individual",
        "sigma_pool_type": "individual",
    }
    info = _fit(model, df, cfg)
    future = _predict_future(model, horizon=0, freq="D")
    m = _metrics_for_model(model, df, future, pool_type="partial")
    # For individual pooling, request individual metrics explicitly.
    if getattr(model, "components", None):
        pools = [
            getattr(comp, "pool_type", None)
            for comp in getattr(model, "components", [])
        ]
    else:
        pools = []
    if any(pool == "individual" for pool in pools) and all(
        pool == "individual" for pool in pools if pool is not None
    ):
        m = _metrics_for_model(model, df, future, pool_type="individual")
    return {
        "metrics": _metrics_records(m),
        "uncertainty": _uncertainty_metrics(model, df, horizon=0),
        "fit_info": info,
        "fit_config": cfg,
        "predictions_rows": len(future),
    }


def _run_model2(case_id: str, *, full: bool) -> dict[str, Any]:
    from vangja import (
        BetaConstant,
        FlatTrend,
        FourierSeasonality,
        LinearTrend,
        NormalConstant,
        UniformConstant,
    )

    if case_id == "M2-INDIVIDUAL":
        model = (
            LinearTrend(
                n_changepoints=10,
                pool_type="individual",
                delta_pool_type="individual",
            )
            + FourierSeasonality(365.25, 5, pool_type="individual")
            + FourierSeasonality(7, 2, pool_type="individual")
        )
        res = _fit_timeseers_in_sample(model)
        return {"status": "passed" if res["metrics"] else "failed", **res}
    if case_id == "M2-PARTIAL":
        model = (
            LinearTrend(
                n_changepoints=10,
                pool_type="partial",
                delta_pool_type="partial",
                shrinkage_strength=10,
            )
            + FourierSeasonality(
                365.25, 5, pool_type="partial", shrinkage_strength=1000
            )
            + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
        )
        res = _fit_timeseers_in_sample(model)
        return {"status": "passed" if res["metrics"] else "failed", **res}
    if case_id in {"M2-UNIFORM", "M2-NORMAL", "M2-BETA"}:
        variants: dict[str, Any] = {}
        lags = (
            LinearTrend(
                n_changepoints=10,
                pool_type="partial",
                delta_pool_type="partial",
                shrinkage_strength=10,
            )
            + FourierSeasonality(
                365.25,
                5,
                pool_type="partial",
                shrinkage_strength=1000,
            )
            + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
        )
        if case_id == "M2-UNIFORM":
            variants["without_constant"] = lags
            variants["centered_product_star_star"] = (
                LinearTrend(
                    n_changepoints=10,
                    pool_type="partial",
                    delta_pool_type="partial",
                    shrinkage_strength=10,
                )
                + UniformConstant(-1, 1, pool_type="individual")
                ** FourierSeasonality(
                    365.25, 5, pool_type="partial", shrinkage_strength=1000
                )
                + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
            )
            variants["raw_product_star"] = (
                LinearTrend(
                    n_changepoints=10,
                    pool_type="partial",
                    delta_pool_type="partial",
                    shrinkage_strength=10,
                )
                + UniformConstant(-1, 1, pool_type="individual")
                * FourierSeasonality(
                    365.25, 5, pool_type="partial", shrinkage_strength=1000
                )
                + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
            )
            variants["anchored_partial_star_star"] = (
                LinearTrend(
                    n_changepoints=10,
                    pool_type="partial",
                    delta_pool_type="partial",
                    shrinkage_strength=10,
                )
                + UniformConstant(
                    -1,
                    1,
                    pool_type="partial",
                    shrinkage_strength=1000,
                    shared_anchor=0.5,
                )
                ** FourierSeasonality(
                    365.25, 5, pool_type="partial", shrinkage_strength=1000
                )
                + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
            )
        elif case_id == "M2-NORMAL":
            variants["without_constant"] = lags
            variants["centered_product_star_star"] = (
                LinearTrend(
                    n_changepoints=10,
                    pool_type="partial",
                    delta_pool_type="partial",
                    shrinkage_strength=10,
                )
                + NormalConstant(mu=0, sd=1, pool_type="individual")
                ** FourierSeasonality(
                    365.25, 5, pool_type="partial", shrinkage_strength=1000
                )
                + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
            )
            variants["raw_product_star"] = (
                LinearTrend(
                    n_changepoints=10,
                    pool_type="partial",
                    delta_pool_type="partial",
                    shrinkage_strength=10,
                )
                + NormalConstant(mu=0, sd=1, pool_type="individual")
                * FourierSeasonality(
                    365.25, 5, pool_type="partial", shrinkage_strength=1000
                )
                + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
            )
            variants["partial_constant_star_star"] = (
                LinearTrend(
                    n_changepoints=10,
                    pool_type="partial",
                    delta_pool_type="partial",
                    shrinkage_strength=10,
                )
                + NormalConstant(
                    mu=0, sd=1, pool_type="partial", shrinkage_strength=1000
                )
                ** FourierSeasonality(
                    365.25, 5, pool_type="partial", shrinkage_strength=1000
                )
                + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
            )
        else:
            variants["without_constant"] = lags
            variants["centered_product_star_star"] = (
                LinearTrend(
                    n_changepoints=10,
                    pool_type="partial",
                    delta_pool_type="partial",
                    shrinkage_strength=10,
                )
                + BetaConstant(
                    lower=-1,
                    upper=1,
                    alpha=1,
                    beta=1,
                    pool_type="individual",
                )
                ** FourierSeasonality(
                    365.25, 5, pool_type="partial", shrinkage_strength=1000
                )
                + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
            )
            variants["raw_product_star"] = (
                LinearTrend(
                    n_changepoints=10,
                    pool_type="partial",
                    delta_pool_type="partial",
                    shrinkage_strength=10,
                )
                + BetaConstant(
                    lower=-1,
                    upper=1,
                    alpha=1,
                    beta=1,
                    pool_type="individual",
                )
                * FourierSeasonality(
                    365.25, 5, pool_type="partial", shrinkage_strength=1000
                )
                + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
            )
            variants["positive_interval_probe"] = (
                LinearTrend(
                    n_changepoints=10,
                    pool_type="partial",
                    delta_pool_type="partial",
                    shrinkage_strength=10,
                )
                + BetaConstant(
                    lower=0,
                    upper=1,
                    alpha=2,
                    beta=2,
                    pool_type="partial",
                    shrinkage_strength=1000,
                )
                ** FourierSeasonality(
                    365.25, 5, pool_type="partial", shrinkage_strength=1000
                )
                + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
            )
        variant_results: dict[str, Any] = {}
        for key, model in variants.items():
            try:
                out = _fit_timeseers_in_sample(model)
                variant_results[key] = {"status": "passed", **out}
            except Exception as exc:  # noqa: BLE001
                variant_results[key] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
        overall = (
            "passed"
            if any(v["status"] == "passed" for v in variant_results.values())
            else "failed"
        )
        return {"status": overall, "variants": variant_results}

    if case_id == "M2-TREND":
        _timeseers_gapped()
        flat = (
            FlatTrend(pool_type="partial", shrinkage_strength=10)
            + FourierSeasonality(
                365.25, 5, pool_type="partial", shrinkage_strength=1000
            )
            + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
        )
        linear = (
            LinearTrend(
                n_changepoints=10,
                pool_type="partial",
                delta_pool_type="partial",
                shrinkage_strength=10,
            )
            + FourierSeasonality(
                365.25, 5, pool_type="partial", shrinkage_strength=1000
            )
            + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=1000)
        )
        arms = {}
        for name, model in (("flat", flat), ("linear", linear)):
            try:
                out = _fit_timeseers_in_sample(model)
                arms[name] = {"status": "passed", **out}
            except Exception as exc:  # noqa: BLE001
                arms[name] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
        return {
            "status": "passed" if arms["flat"]["status"] == "passed" else "failed",
            "arms": arms,
        }

    if case_id == "M2-RADTKE-HIER":
        splits = fixture_splits("D-RADTKE")
        temp = splits["temperature"].assign(series="temperature")
        sales_train = splits["sales_train"].assign(series="bike_sales")
        sales_test = splits["sales_test"].assign(series="bike_sales")
        hier = pd.concat([temp, sales_train], ignore_index=True)
        model = (
            FlatTrend(pool_type="individual")
            + FourierSeasonality(365.25, 6, pool_type="partial", shrinkage_strength=10)
            + FourierSeasonality(91.31, 4, pool_type="partial", shrinkage_strength=10)
            + FourierSeasonality(30.44, 3, pool_type="partial", shrinkage_strength=10)
            + FourierSeasonality(7, 3, pool_type="partial", shrinkage_strength=10)
        )
        cfg = {
            "method": "mapx",
            "random_seed": SEED,
            "progressbar": False,
            "scaler": "minmax",
            "scale_mode": "individual",
            "sigma_pool_type": "individual",
        }
        info = _fit(model, hier, cfg)
        future = _predict_future(
            model, horizon=_forecast_horizon(hier, sales_test), freq="D"
        )
        from vangja.utils import metrics

        code = next(
            (k for k, v in getattr(model, "groups_", {}).items() if v == "bike_sales"),
            0,
        )
        sales_pred = future[["ds", f"yhat_{code}"]].rename(
            columns={f"yhat_{code}": "yhat_0"}
        )
        observed = _finite_metrics(metrics(sales_test, sales_pred, "complete"))
        # Single-series target-only baseline for relative comparison.
        base = FlatTrend() + sum(
            [
                FourierSeasonality(365.25, 6),
                FourierSeasonality(91.31, 4),
                FourierSeasonality(30.44, 3),
                FourierSeasonality(7, 3),
            ]
        )
        base_info = _fit(base, sales_train, cfg)
        base_future = _predict_future(
            base, horizon=_forecast_horizon(sales_train, sales_test), freq="D"
        )
        base_metrics = _finite_metrics(metrics(sales_test, base_future, "complete"))
        return {
            "status": "passed" if observed else "failed",
            "metrics": observed,
            "uncertainty": _uncertainty_metrics(
                model, sales_test, horizon=_forecast_horizon(hier, sales_test)
            ),
            "baseline_metrics": base_metrics,
            "fit_info": {"hier": info, "baseline": base_info},
            "fit_config": cfg,
        }
    raise ValueError(f"unhandled Model 2 case {case_id}")


def _run_radtke_transfer(mode: str, *, full: bool) -> dict[str, Any]:
    from vangja import FlatTrend, FourierSeasonality, LinearTrend
    from vangja.utils import metrics

    splits = fixture_splits("D-RADTKE")
    temp = splits["temperature"].assign(series="temperature")
    sales_train = splits["sales_train"].assign(series="bike_sales")
    sales_test = splits["sales_test"].assign(series="bike_sales")

    source_model = FlatTrend() + FourierSeasonality(365.25, 6)
    source_cfg = {
        **(FULL_NUTS if full else FAST_NUTS),
        "random_seed": SEED,
        "progressbar": False,
        "scaler": "minmax",
    }
    source_info = _fit(source_model, temp, source_cfg)

    baseline = (
        LinearTrend(n_changepoints=5)
        + FourierSeasonality(365.25, 6)
        + FourierSeasonality(91.31, 4)
        + FourierSeasonality(30.44, 3)
        + FourierSeasonality(7, 2)
    )
    base_cfg = {
        "method": "mapx",
        "random_seed": SEED,
        "progressbar": False,
        "scaler": "minmax",
    }
    base_info = _fit(baseline, sales_train, base_cfg)
    base_pred = _predict_future(baseline, horizon=len(sales_test), freq="D")
    base_metrics = _finite_metrics(metrics(sales_test, base_pred, "complete"))

    results: dict[str, Any] = {
        "baseline": {
            "metrics": base_metrics,
            "uncertainty": _uncertainty_metrics(
                baseline, sales_test, horizon=_forecast_horizon(sales_train, sales_test)
            ),
            "fit_info": base_info,
            "status": "passed" if base_metrics else "failed",
        }
    }
    target_builder = lambda method: (
        FlatTrend()
        + FourierSeasonality(
            365.25,
            6,
            tune_method=method,
            loss_factor_for_tune=1,
        )
        + FourierSeasonality(91.31, 4)
        + FourierSeasonality(30.44, 3)
        + FourierSeasonality(7, 3)
    )
    for method in ("parametric", "prior_from_idata"):
        model = target_builder(method)
        cfg = {
            "method": "mapx",
            "random_seed": SEED,
            "progressbar": False,
            "scaler": "minmax",
            "idata": source_model.trace,
            "t_scale_params": source_model.t_scale_params,
        }
        try:
            info = _fit(model, sales_train, cfg)
            pred = _predict_future(model, horizon=len(sales_test), freq="D")
            pred = pred[
                (pred["ds"] >= sales_train["ds"].min())
                & (pred["ds"] <= sales_test["ds"].max())
            ]
            m = _finite_metrics(metrics(sales_test, pred, "complete"))
            # relative MAE for completeness (single target unit)
            rel = _relative_mae_for_frame(sales_train, sales_test, pred, model=model)
            results[method] = {
                "metrics": m,
                "uncertainty": _uncertainty_metrics(
                    model,
                    sales_test,
                    horizon=_forecast_horizon(sales_train, sales_test),
                ),
                "relative_mae": rel,
                "fit_info": info,
                "fit_config": cfg,
                "status": "passed" if m else "failed",
            }
        except Exception as exc:  # noqa: BLE001
            results[method] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
    # Hard gate: transfer must beat baseline by a clear margin (reference is ~7x).
    base_mse = results["baseline"]["metrics"].get("mse", float("inf"))
    transfer_ok = any(
        results.get(m, {}).get("metrics", {}).get("mse", float("inf")) < 0.5 * base_mse
        for m in ("parametric", "prior_from_idata")
    )
    gate = {
        "kind": "transfer_beats_baseline",
        "passed": bool(transfer_ok),
        "baseline_mse": base_mse,
        "tolerance": MODEL_CASES["M3-RADTKE"].tolerance,
    }
    return {
        "status": "passed" if transfer_ok else "failed",
        "arms": results,
        "gate": gate,
        "fit_info": {
            "source": source_info,
            **{k: v.get("fit_info") for k, v in results.items()},
        },
        "source_fit_config": source_cfg,
    }


def _run_smarthome_transfer(*, full: bool, hier: bool) -> dict[str, Any]:
    from vangja import (
        BetaConstant,
        FlatTrend,
        FourierSeasonality,
        NormalConstant,
        UniformConstant,
    )
    from vangja.utils import metrics

    splits = fixture_splits("D-SMARTHOME")
    temp_train = splits["temperature_train"].copy()
    temp_test = splits["temperature_test"].copy()
    smh_train = splits["appliances_train"].copy()
    smh_test = splits["appliances_test"].copy()
    temp_train["series"] = "Temperature"
    temp_test["series"] = "Temperature"

    source = FlatTrend(intercept_mean=0.5, intercept_sd=0.1) + FourierSeasonality(
        365.25, 5, beta_sd=1.5
    )
    source_cfg = {
        **(FULL_NUTS if full else FAST_NUTS),
        "random_seed": SEED,
        "progressbar": False,
        "scaler": "minmax",
    }
    source_info = _fit(source, temp_train, source_cfg)

    # Explicit UniformConstant transfer source/arm (H-005): the original
    # smarthome source model has no UniformConstant variable, so A7/A8/A10
    # UniformConstant transfer and bounds clipping were unmeasurable. Train a
    # source model containing UniformConstant so parametric/prior_from_idata
    # UniformConstant transfer is actually exercised by target metrics.
    uniform_source = FlatTrend(intercept_mean=0.5, intercept_sd=0.1) + UniformConstant(
        lower=-1, upper=1, pool_type="complete"
    ) ** (FourierSeasonality(365.25, 5, beta_sd=1.5))
    uniform_source_info = _fit(uniform_source, temp_train, source_cfg)

    def build_uniform_transfer_target(method: str) -> Any:
        year = FourierSeasonality(
            365.25,
            5,
            beta_sd=1.5,
            pool_type="partial",
            tune_method=method,
            loss_factor_for_tune=1,
            shrinkage_strength=1,
        )
        return (
            FlatTrend(
                intercept_mean=0.5,
                intercept_sd=0.1,
                pool_type="individual",
            )
            + UniformConstant(
                lower=-1,
                upper=1,
                pool_type="partial",
                shrinkage_strength=1,
                tune_method=method,
            )
            ** year
            + FourierSeasonality(
                7,
                3,
                beta_sd=1.5,
                pool_type="partial",
                shrinkage_strength=1,
            )
        )

    uniform_transfer: dict[str, Any] = {}
    uniform_train = (
        pd.concat([smh_train, temp_train], ignore_index=True) if hier else smh_train
    )
    for method in ("parametric", "prior_from_idata"):
        model = build_uniform_transfer_target(method)
        cfg = {
            "method": "mapx",
            "random_seed": SEED,
            "progressbar": False,
            "scaler": "minmax",
            "scale_mode": "individual",
            "sigma_pool_type": "individual",
            "idata": uniform_source.trace,
            "t_scale_params": uniform_source.t_scale_params,
        }
        try:
            info = _fit(model, uniform_train, cfg)
            pred = _predict_future(
                model,
                horizon=_forecast_horizon(uniform_train, smh_test),
                freq="D",
            )
            groups = getattr(model, "groups_", {})
            metrics_dict = {}
            for name, part in smh_test.groupby("series"):
                code = next((k for k, v in groups.items() if v == name), None)
                if code is None:
                    continue
                p = pred[["ds", f"yhat_{code}"]].rename(
                    columns={f"yhat_{code}": "yhat_0"}
                )
                metrics_dict[name] = _finite_metrics(metrics(part, p, "complete"))
            uniform_transfer[method] = {
                "status": "passed" if metrics_dict else "failed",
                "metrics": metrics_dict,
                "uncertainty": _uncertainty_metrics(
                    model,
                    smh_test,
                    horizon=_forecast_horizon(uniform_train, smh_test),
                ),
                "fit_info": info,
                "fit_config": cfg,
            }
        except Exception as exc:  # noqa: BLE001
            uniform_transfer[method] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }

    variants: dict[str, Any] = {}
    for operator_name, op in (("star_star", "centered"), ("star", "raw")):

        def build_target(method: str | None, op: str = op) -> Any:
            year = FourierSeasonality(
                365.25,
                5,
                beta_sd=1.5,
                pool_type="partial",
                tune_method=method,
                loss_factor_for_tune=1 if method else 0,
                shrinkage_strength=1,
            )
            product = (
                UniformConstant(
                    lower=-1,
                    upper=1,
                    pool_type="partial",
                    shrinkage_strength=1,
                )
                ** year
                if op == "centered"
                else UniformConstant(
                    lower=-1,
                    upper=1,
                    pool_type="partial",
                    shrinkage_strength=1,
                )
                * year
            )
            return (
                FlatTrend(
                    intercept_mean=0.5,
                    intercept_sd=0.1,
                    pool_type="individual",
                )
                + product
                + FourierSeasonality(
                    7,
                    3,
                    beta_sd=1.5,
                    pool_type="partial",
                    shrinkage_strength=1,
                )
            )

        if hier:
            combined_train = pd.concat([smh_train, temp_train], ignore_index=True)
            model = build_target("prior_from_idata")
            cfg = {
                "method": "mapx",
                "random_seed": SEED,
                "progressbar": False,
                "scaler": "minmax",
                "scale_mode": "individual",
                "sigma_pool_type": "individual",
                "idata": source.trace,
                "t_scale_params": source.t_scale_params,
            }
            try:
                info = _fit(model, combined_train, cfg)
                pred = _predict_future(
                    model,
                    horizon=_forecast_horizon(combined_train, smh_test),
                    freq="D",
                )
                groups = getattr(model, "groups_", {})
                metrics_dict = {}
                for name, part in smh_test.groupby("series"):
                    code = next(
                        (k for k, v in groups.items() if v == name),
                        None,
                    )
                    if code is None:
                        continue
                    p = pred[["ds", f"yhat_{code}"]].rename(
                        columns={f"yhat_{code}": "yhat_0"}
                    )
                    metrics_dict[name] = _finite_metrics(metrics(part, p, "complete"))
                variants[operator_name] = {
                    "status": "passed" if metrics_dict else "failed",
                    "metrics": metrics_dict,
                    "fit_info": info,
                    "fit_config": cfg,
                }
            except Exception as exc:  # noqa: BLE001
                variants[operator_name] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
        else:
            # Target-only per-series baseline and transfer variants.
            targets: dict[str, Any] = {}
            for method in (None, "parametric", "prior_from_idata"):
                key = "no_transfer" if method is None else method
                model = build_target(method)
                cfg = {
                    "method": "mapx",
                    "random_seed": SEED,
                    "progressbar": False,
                    "scaler": "minmax",
                    "scale_mode": "individual",
                    "sigma_pool_type": "individual",
                }
                if method is not None:
                    cfg["idata"] = source.trace
                    cfg["t_scale_params"] = source.t_scale_params
                try:
                    info = _fit(model, smh_train, cfg)
                    pred = _predict_future(model, horizon=len(smh_test), freq="D")
                    pred = pred[
                        (pred["ds"] >= smh_train["ds"].min())
                        & (pred["ds"] <= smh_test["ds"].max())
                    ]
                    m = _metrics_for_model(model, smh_test, pred, pool_type="partial")
                    targets[key] = {
                        "status": "passed" if not m.empty else "failed",
                        "metrics": _metrics_records(m),
                        "fit_info": info,
                        "fit_config": cfg,
                    }
                except Exception as exc:  # noqa: BLE001
                    targets[key] = {
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            variants[operator_name] = targets
    # Also test Normal/Beta constants on the target only (manual investigation).
    constants_variants: dict[str, Any] = {}
    for name, constant in (
        ("normal", NormalConstant(mu=0, sd=1, pool_type="individual")),
        (
            "beta",
            BetaConstant(lower=-1, upper=1, alpha=1, beta=1, pool_type="individual"),
        ),
    ):
        try:
            model = (
                FlatTrend(
                    intercept_mean=0.5,
                    intercept_sd=0.1,
                    pool_type="individual",
                )
                + constant
                ** FourierSeasonality(
                    365.25, 5, beta_sd=1.5, pool_type="partial", shrinkage_strength=1
                )
                + FourierSeasonality(
                    7, 3, beta_sd=1.5, pool_type="partial", shrinkage_strength=1
                )
            )
            cfg = {
                "method": "mapx",
                "random_seed": SEED,
                "progressbar": False,
                "scaler": "minmax",
                "scale_mode": "individual",
                "sigma_pool_type": "individual",
            }
            info = _fit(model, smh_train, cfg)
            pred = _predict_future(model, horizon=len(smh_test), freq="D")
            pred = pred[
                (pred["ds"] >= smh_train["ds"].min())
                & (pred["ds"] <= smh_test["ds"].max())
            ]
            m = _metrics_for_model(model, smh_test, pred, pool_type="partial")
            constants_variants[name] = {
                "status": "passed",
                "metrics": _metrics_records(m),
                "fit_info": info,
            }
        except Exception as exc:  # noqa: BLE001
            constants_variants[name] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
    return {
        "status": (
            "passed"
            if any(
                isinstance(v, dict)
                and (
                    v.get("status") == "passed"
                    or any(
                        isinstance(x, dict) and x.get("status") == "passed"
                        for x in v.values()
                    )
                )
                for v in variants.values()
            )
            else "failed"
        ),
        "variants": variants,
        "constants_variants": constants_variants,
        "uniform_transfer": uniform_transfer,
        "fit_info": {
            "source": source_info,
            "uniform_source": uniform_source_info,
            "variants": variants,
            "constants": constants_variants,
            "uniform_transfer": uniform_transfer,
        },
        "source_fit_config": source_cfg,
    }


def _run_stocks_transfer(*, full: bool, hier: bool) -> dict[str, Any]:
    from vangja import FourierSeasonality, LinearTrend
    from vangja.utils import metrics

    splits = fixture_splits("D-STOCKS")
    source_train = splits["context_train"].assign(series="^GSPC")
    splits["context_test"].assign(series="^GSPC")
    targets_train = splits["targets_train"].copy()
    targets_test = splits["targets_test"].copy()

    source_model = LinearTrend(
        n_changepoints=25,
        slope_sd=5,
        intercept_sd=5,
        delta_side="right",
        pool_type="complete",
        delta_pool_type="complete",
    ) ** (
        FourierSeasonality(365.25, 6, beta_sd=5, pool_type="complete")
        + FourierSeasonality(7, 3, beta_sd=5, pool_type="complete")
    )
    source_cfg = {
        **(FULL_NUTS if full else FAST_NUTS),
        "random_seed": SEED,
        "progressbar": False,
        "scaler": "maxabs",
    }
    source_info = _fit(source_model, source_train, source_cfg)

    def build_target(tune_method: str | None, pool: str) -> Any:
        return LinearTrend(
            n_changepoints=25,
            slope_sd=5,
            intercept_sd=5,
            delta_side="right",
            pool_type=pool,
            delta_pool_type="complete",
            tune_method=tune_method,
            shrinkage_strength=100,
            loss_factor_for_tune=1 if tune_method else 0,
        ) ** (
            FourierSeasonality(
                365.25,
                6,
                beta_sd=5,
                pool_type=pool,
                tune_method=tune_method,
                shrinkage_strength=10000,
                loss_factor_for_tune=1 if tune_method else 0,
            )
            + FourierSeasonality(7, 3, beta_sd=5, pool_type="individual")
        )

    arms: dict[str, Any] = {}
    target_series = sorted(
        t for t in targets_train["series"].unique() if t in STOCKS_CHALLENGE_TICKERS
    )
    if not target_series:
        return {
            "status": "failed",
            "error": "fixture has no available challenge tickers",
            "fit_info": {"source": source_info},
        }
    train = targets_train[targets_train["series"].isin(target_series)].copy()
    test = targets_test[targets_test["series"].isin(target_series)].copy()

    configs = {
        "target_only": (None, "individual"),
        "no_transfer": (None, "partial"),
        "main": ("prior_from_idata", "partial"),
        "transfer_only": ("prior_from_idata", "individual"),
    }
    for name, (method, pool) in configs.items():
        model = build_target(method, pool)
        cfg = {
            "method": "mapx",
            "random_seed": SEED,
            "progressbar": False,
            "scaler": "maxabs",
            "scale_mode": "complete",
            "sigma_pool_type": "individual",
        }
        if method is not None:
            cfg["idata"] = source_model.trace
            cfg["t_scale_params"] = source_model.t_scale_params
        data_for_fit = train
        if hier and name in {"main", "transfer_only"}:
            # Context group included in target likelihood; excluded from target
            # metric aggregation.
            data_for_fit = pd.concat(
                [train, source_train[["ds", "y", "series"]]], ignore_index=True
            )
            cfg["include_source_in_target"] = True
            cfg["source_data"] = source_train[["ds", "y", "series"]]
        try:
            info = _fit(model, data_for_fit, cfg)
            pred = _predict_future(
                model, horizon=_forecast_horizon(data_for_fit, test), freq="D"
            )
            groups = getattr(model, "groups_", {})
            per_series = {}
            for name_s in target_series:
                part = test[test["series"] == name_s]
                code = next((k for k, v in groups.items() if v == name_s), None)
                if code is None:
                    continue
                p = pred[["ds", f"yhat_{code}"]].rename(
                    columns={f"yhat_{code}": "yhat_0"}
                )
                m = metrics(part, p, "complete")
                per_series[name_s] = _finite_metrics(m)
            arms[name] = {
                "status": "passed" if per_series else "failed",
                "metrics": per_series,
                "fit_info": info,
                "fit_config": cfg,
            }
        except Exception as exc:  # noqa: BLE001
            arms[name] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
    transfer_ok = any(
        arms.get(arm, {}).get("status") == "passed" for arm in ("main", "transfer_only")
    ) and any(
        arms.get(control, {}).get("status") == "passed"
        for control in ("target_only", "no_transfer")
    )
    return {
        "status": "passed" if transfer_ok else "failed",
        "arms": arms,
        "fit_info": {
            "source": source_info,
            **{k: v.get("fit_info") for k, v in arms.items()},
        },
        "source_fit_config": source_cfg,
        "tickers": target_series,
    }


def _synthetic_transfer_gate(arms: dict[str, Any]) -> dict[str, Any]:
    """Spec-aligned synthetic transfer gate on median relative MAE.

    The synthetic transfer spec requires each transfer method (parametric and
    prior_from_idata) to beat the target-only no-transfer baseline on the
    median relative MAE across target products.  Using the worst absolute MSE
    instead penalises a single hard product and does not match the protocol
    metric.
    """
    base_rel_mae = arms.get("no_transfer", {}).get("median_relative_mae")
    transfer_methods = ("parametric", "prior_from_idata")
    improved = bool(base_rel_mae is not None) and all(
        (arms.get(name, {}).get("median_relative_mae") is not None)
        and float(arms[name]["median_relative_mae"]) < float(base_rel_mae)
        for name in transfer_methods
    )
    return {
        "kind": "transfer_beats_no_transfer_median_relative_mae",
        "passed": improved,
        "no_transfer_median_relative_mae": base_rel_mae,
        "transfer_median_relative_mae": {
            name: arms.get(name, {}).get("median_relative_mae")
            for name in transfer_methods
        },
    }


def _run_synthetic_transfer(*, full: bool, hier: bool) -> dict[str, Any]:
    from vangja import FlatTrend, FourierSeasonality
    from vangja.utils import metrics, persistence_forecast, relative_mae

    splits = fixture_splits("D-TIMESEERS")
    context_train = splits["all_year_train"].assign(series="all_year")
    target_train = splits["target_train"].copy()
    target_test = splits["target_test"].copy()

    source = FlatTrend(pool_type="complete") + FourierSeasonality(
        365.25, 3, pool_type="complete"
    )
    source_cfg = {
        **(FULL_NUTS if full else FAST_NUTS),
        "random_seed": SEED,
        "progressbar": False,
        "scaler": "minmax",
    }
    source_info = _fit(source, context_train, source_cfg)

    def build_target(method: str | None) -> Any:
        return (
            FlatTrend(pool_type="partial", shrinkage_strength=10)
            + FourierSeasonality(
                365.25,
                3,
                pool_type="partial",
                shrinkage_strength=10,
                tune_method=method,
            )
            + FourierSeasonality(7, 2, pool_type="partial", shrinkage_strength=10)
        )

    arms: dict[str, Any] = {}
    for name, method in (
        ("no_transfer", None),
        ("parametric", "parametric"),
        ("prior_from_idata", "prior_from_idata"),
    ):
        model = build_target(method)
        cfg = {
            "method": "mapx",
            "random_seed": SEED,
            "progressbar": False,
            "scaler": "minmax",
            "scale_mode": "individual",
            "sigma_pool_type": "individual",
        }
        if method is not None:
            cfg["idata"] = source.trace
            cfg["t_scale_params"] = source.t_scale_params
        data_for_fit = target_train
        if hier and method is not None:
            # Fit the target data plus the reserved source group through the
            # explicit include_source_in_target/source_data path. Do not also
            # pre-concatenate context_train, which would duplicate the source
            # as two likelihood groups (``all_year`` and ``source``).
            cfg["include_source_in_target"] = True
            cfg["source_data"] = context_train
        try:
            info = _fit(model, data_for_fit, cfg)
            pred = _predict_future(
                model, horizon=_forecast_horizon(data_for_fit, target_test), freq="D"
            )
            groups = getattr(model, "groups_", {})
            per_series = {}
            per_series_rel_mae = {}
            persistence = persistence_forecast(target_train, target_test)
            for name_s, part in target_test.groupby("series"):
                code = next((k for k, v in groups.items() if v == name_s), None)
                if code is None:
                    continue
                p = pred[["ds", f"yhat_{code}"]].rename(
                    columns={f"yhat_{code}": "yhat_0"}
                )
                m = metrics(part, p, "complete")
                per_series[name_s] = _finite_metrics(m)
                merged = part[["ds", "y"]].merge(
                    p[["ds", "yhat_0"]], on="ds", how="inner"
                )
                pers_part = persistence[persistence["series"] == name_s][["ds", "yhat"]]
                merged = merged.merge(pers_part, on="ds", how="inner")
                per_series_rel_mae[name_s] = relative_mae(
                    merged["y"], merged["yhat_0"], merged["yhat"]
                )
            arms[name] = {
                "status": "passed" if per_series else "failed",
                "metrics": per_series,
                "relative_mae": per_series_rel_mae,
                "median_relative_mae": (
                    float(np.nanmedian(list(per_series_rel_mae.values())))
                    if per_series_rel_mae
                    else None
                ),
                "fit_info": info,
                "fit_config": cfg,
            }
        except Exception as exc:  # noqa: BLE001
            arms[name] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
    gate = _synthetic_transfer_gate(arms)
    improved = bool(gate["passed"])
    return {
        "status": "passed" if improved else "failed",
        "arms": arms,
        "gate": gate,
        "fit_info": {
            "source": source_info,
            **{k: v.get("fit_info") for k, v in arms.items()},
        },
        "source_fit_config": source_cfg,
    }


def _run_radtke_hier() -> dict[str, Any]:
    from vangja import FlatTrend, FourierSeasonality
    from vangja.utils import metrics

    splits = fixture_splits("D-RADTKE")
    temp = splits["temperature"].assign(series="temperature")
    sales_train = splits["sales_train"].assign(series="bike_sales")
    sales_test = splits["sales_test"].assign(series="bike_sales")
    source = FlatTrend() + FourierSeasonality(365.25, 6)
    source_cfg = {
        **FAST_NUTS,
        "random_seed": SEED,
        "progressbar": False,
        "scaler": "minmax",
    }
    source_info = _fit(source, temp, source_cfg)
    combined = pd.concat([temp, sales_train], ignore_index=True)
    model = (
        FlatTrend(pool_type="individual")
        + FourierSeasonality(
            365.25,
            6,
            pool_type="partial",
            tune_method="prior_from_idata",
            shrinkage_strength=10,
        )
        + FourierSeasonality(91.31, 4, pool_type="partial", shrinkage_strength=10)
        + FourierSeasonality(30.44, 3, pool_type="partial", shrinkage_strength=10)
        + FourierSeasonality(7, 3, pool_type="partial", shrinkage_strength=10)
    )
    cfg = {
        "method": "mapx",
        "random_seed": SEED,
        "progressbar": False,
        "scaler": "minmax",
        "scale_mode": "individual",
        "sigma_pool_type": "individual",
        "idata": source.trace,
        "t_scale_params": source.t_scale_params,
    }
    info = _fit(model, combined, cfg)
    pred = _predict_future(
        model, horizon=_forecast_horizon(combined, sales_test), freq="D"
    )
    code = next(
        (k for k, v in getattr(model, "groups_", {}).items() if v == "bike_sales"),
        0,
    )
    p = pred[["ds", f"yhat_{code}"]].rename(columns={f"yhat_{code}": "yhat_0"})
    observed = _finite_metrics(metrics(sales_test, p, "complete"))
    gate = _gate_check(MODEL_CASES["M4-RADTKE"], observed)
    return {
        "status": "passed" if gate["passed"] else "failed",
        "metrics": observed,
        "uncertainty": _uncertainty_metrics(
            model, sales_test, horizon=_forecast_horizon(combined, sales_test)
        ),
        "gate": gate,
        "fit_info": {"source": source_info, "hier": info},
        "fit_config": {"source": source_cfg, "hier": cfg},
    }


def run_model_case(
    case_id: str,
    *,
    full: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    if case_id not in MODEL_CASES:
        raise ValueError(
            f"unknown model case {case_id!r}; valid: {', '.join(MODEL_CASES)}"
        )
    case = MODEL_CASES[case_id]
    started = time.time()
    result: dict[str, Any] = {
        "case_id": case_id,
        "family": case.family,
        "spec_id": case.spec_id,
        "mode": "full" if full else "fast",
        "started_at": now_iso(),
        "command": case.command,
        "seeds": [SEED],
        "tolerance": case.tolerance,
        "datasets": list(case.datasets),
    }
    try:
        for dataset_id in case.datasets:
            check = verify_fixture(dataset_id, require_data=True)
            if not check["ok"]:
                raise FixtureUnavailable(
                    f"{dataset_id} fixture verification failed: {'; '.join(check['issues'])}. "
                    f"Run `/loop/dev/challenge/dataset {dataset_id}` first."
                )
        if case_id in {"M1-AIR-ADD", "M1-AIR-MULT"}:
            out = _run_simple_air(case_id, full=full, run_id=run_id)
        elif case_id == "M1-AIR-INFER":
            out = _run_air_infer(full)
        elif case_id == "M1-PEYTON":
            out = _run_peyton()
        elif case_id in {"M1-MULTI-SEQ", "M1-MULTI-SIM"}:
            out = _run_multistore(case_id)
        elif case_id == "M1-CAVEAT":
            out = _run_caveat()
        elif case_id.startswith("M2-"):
            if case_id == "M2-RADTKE-HIER":
                out = _run_model2(case_id, full=full)
            else:
                out = _run_model2(case_id, full=full)
        elif case_id == "M3-RADTKE":
            out = _run_radtke_transfer("transfer", full=full)
        elif case_id == "M3-SMARTHOME":
            out = _run_smarthome_transfer(full=full, hier=False)
        elif case_id == "M3-STOCKS":
            out = _run_stocks_transfer(full=full, hier=False)
        elif case_id == "M3-SYNTHETIC":
            out = _run_synthetic_transfer(full=full, hier=False)
        elif case_id == "M4-RADTKE":
            out = _run_radtke_hier()
        elif case_id == "M4-SMARTHOME":
            out = _run_smarthome_transfer(full=full, hier=True)
        elif case_id == "M4-STOCKS":
            out = _run_stocks_transfer(full=full, hier=True)
        elif case_id == "M4-SYNTHETIC":
            out = _run_synthetic_transfer(full=full, hier=True)
        else:
            raise NotImplementedError(case_id)
        result.update(out)
    except Exception as exc:  # noqa: BLE001
        result.update(
            {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "error_type": type(exc).__name__,
            }
        )
    result["duration_s"] = round(time.time() - started, 3)
    result["finished_at"] = now_iso()
    result = sanitize_json_value(result)
    if run_id is not None:
        directory = run_dir_for(run_id)
        case_path = directory / "artifacts" / f"model_{case_id}.json"
        result["artifact_path"] = relative_to_root(case_path)
        write_json(case_path, result)
        fit_info = result.get("fit_info")
        if fit_info is not None:
            record_fit_info(run_id, case_id, fit_info, extra={"case_id": case_id})
    return result
