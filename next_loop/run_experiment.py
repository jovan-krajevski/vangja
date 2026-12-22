"""``/loop/dataset/{ID}/run`` — full multi-origin experiment for an approved design.

Fits all planned contexts and Vangja arms plus the mandatory baseline suite on
identical eligible units/origins/horizons.  Artifacts are persisted per origin
and per item so later ``/methodology`` and ``/paper`` steps analyse stored
results without refitting.  Requires a valid per-dataset human design approval.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .adapters import get_adapter
from .audit import run_audit_suite
from .baselines import MANDATORY_BASELINES, persistence, seasonal_index_forecast, make_baseline_specs
from .common import utc_now
from .metrics import (
    REL_MAE_EPSILON,
    aggregate_rel_mae,
    compute_unit_metrics,
)
from .model_spec import (
    DesignModelError,
    clone_model,
    force_individual_pooling,
    parse_design_models,
    strip_transfer,
)
from .registry import (
    DatasetSpec,
    REPO_ROOT,
    get_dataset,
    horizon_end,
    horizon_steps as registry_horizon_steps,
    min_context_obs,
    min_train_obs,
    train_days as spec_train_days,
)
from .runtime import (
    CommandError,
    annual_component_raw,
    fit_context_model,
    fit_target_map,
    make_future_frame,
    json_safe,
    map_approx_json,
    map_params_summary,
    mcmc_diagnostics_ok,
    predict_scaled,
    save_json,
    save_trace_npz,
    trace_summary,
    unscale_values,
)
from .target_transform import (
    inverse_target_series,
    normalize_target_transform,
    transform_target_frame,
)
from .train_eval import UNITS_BY_SLUG, horizon_steps
from .workflow_state import (
    approval_status,
    design_hashes,
    record_stage,
    require_approval,
    sha256_file,
    stage_dir,
)


def _origin_plan(spec: DatasetSpec) -> list[tuple[pd.Timestamp, list[tuple[str, int]]]]:
    t1 = list(spec.default_t1_origins)
    t2 = list(spec.default_t2_origins)
    if not t1 and not t2:
        raise CommandError(
            f"no default origins are defined for {spec.dataset_id}; the approved "
            "protocol/design must specify them before /run"
        )
    plan_map: dict[pd.Timestamp, list[tuple[str, int]]] = {}
    for hkey, origins in (("T1", t1), ("T2", t2)):
        if hkey not in spec.horizons:
            continue
        steps = horizon_steps(spec.horizons[hkey])
        for origin in origins:
            plan_map.setdefault(pd.Timestamp(origin), []).append((hkey, steps))
    return [(origin, cases) for origin, cases in sorted(plan_map.items())]


def _group_code_for_series(model, series_name: str) -> int:
    for code, name in getattr(model, "groups_", {}).items():
        if str(name) == str(series_name):
            return int(code)
    if len(getattr(model, "groups_", {})) == 1:
        return int(next(iter(model.groups_.keys())))
    if getattr(model, "n_groups", 1) == 1:
        return 0
    raise CommandError(f"series {series_name!r} not present in fitted model groups {model.groups_}")


def _future_frame_for_model(
    model,
    origin: pd.Timestamp,
    horizon: int,
    freq: str,
) -> pd.DataFrame:
    dates = pd.date_range(origin, periods=int(horizon), freq=freq)
    ds_min = pd.Timestamp(model.t_scale_params["ds_min"])
    ds_max = pd.Timestamp(model.t_scale_params["ds_max"])
    return pd.DataFrame(
        {
            "ds": dates,
            "t": np.asarray((dates - ds_min) / (ds_max - ds_min), dtype=float),
        }
    )


def _model_forecast_raw(
    model,
    *,
    origin: pd.Timestamp,
    horizon: int,
    freq: str,
    series_name: str,
    target_transform: str = "none",
) -> tuple[pd.Series, int]:
    future = _future_frame_for_model(model, origin, horizon, freq)
    group_code = _group_code_for_series(model, series_name)
    pred_scaled = predict_scaled(model, future)[group_code]
    raw = unscale_values(model, group_code, pred_scaled)
    raw = inverse_target_series(raw, target_transform)
    return pd.Series(np.asarray(raw, dtype=float), index=pd.DatetimeIndex(future["ds"])), group_code


def _classify_arms(context_template, target_template) -> list[dict[str, Any]]:
    context_has_slope = any(
        type(leaf).__name__ == "LinearTrend" for leaf in context_template._get_leaf_components()
    )
    target_has_slope = any(
        type(leaf).__name__ == "LinearTrend" for leaf in target_template._get_leaf_components()
    )
    trend_available = bool(context_has_slope and target_has_slope)
    trend_reason = (
        "available"
        if trend_available
        else "the approved context design is FlatTrend (no slope to transfer) and/"
        "or target trend tune_method=None; trend-transfer potential is inactive per design"
    )
    arms = [
        {
            "name": "vangja_transfer",
            "label": "Vangja + partial pooling + transfer (headline)",
            "status": "available",
            "reason": "approved design with context posterior transfer",
        },
        {
            "name": "vangja_notransfer",
            "label": "TimeSeers-like: Vangja + partial pooling, no transfer",
            "status": "available",
            "reason": "same target model components/pooling with transfer stripped",
        },
        {
            "name": "vangja_target_only",
            "label": "Prophet-like: Vangja target-only individual pooling, no transfer",
            "status": "available",
            "reason": "individual pooling and transfer stripped",
        },
        {
            "name": "vangja_transfer_trend",
            "label": "Vangja seasonality + trend transfer arm",
            "status": "available" if trend_available else "unavailable",
            "reason": trend_reason,
        },
        {
            "name": "vangja_oracle",
            "label": "Vangja oracle (full pre-origin target history)",
            "status": "available",
            "reason": "same target structure fitted on full target history before origin",
        },
        {
            "name": "vangja_context_group",
            "label": "Vangja F-16 context-as-group control (no transfer prior)",
            "status": "available",
            "reason": "context included as an extra hierarchical group with transfer stripped",
        },
    ]
    for arm in ("context_X", "context_P", "context_A", "context_N", "context_S"):
        arms.append(
            {
                "name": arm,
                "label": arm,
                "status": "not_defined",
                "reason": "no separate pre-registered context arm in the current approved proposal; recorded as a methodology gap rather than fabricated",
            }
        )
    return arms


def _fit_context_group_map(
    target_template,
    train_frame: pd.DataFrame,
    context_frame: pd.DataFrame,
    *,
    series_name: str,
    context_model,
    seed: int,
):
    model = clone_model(strip_transfer(target_template))
    model.fit(
        train_frame,
        scaler="maxabs",
        scale_mode="individual",
        t_scale_params=context_model.t_scale_params,
        include_source_in_target=True,
        source_data=context_frame[["ds", "y"]].copy(),
        method="mapx",
        optimization_method="L-BFGS-B",
        maxiter=10000,
        map_starts=1,
        random_seed=int(seed),
        sigma_sd=0.5,
        sigma_pool_type="individual",
        sigma_shrinkage_strength=1,
        progressbar=False,
    )
    if model.map_approx is None:
        raise CommandError("context-group MAP fit produced no map_approx")
    return model


def _save_target_cell(
    cell_dir: Path,
    model,
    *,
    arm: str,
    code: str,
    origin: str,
    design_hashes_value: dict[str, str],
    target_transform: str = "none",
) -> None:
    cell_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        cell_dir / f"target_{arm}.json",
        {
            "arm": arm,
            "unit": code,
            "origin": origin,
            "design_hashes": design_hashes_value,
            "target_transform": target_transform,
            "fit_info": model.fit_info,
            "map_approx": map_approx_json(model),
            "map_summary": map_params_summary(model),
            "model_str": str(model),
            "groups": {str(k): str(v) for k, v in getattr(model, "groups_", {}).items()},
            "n_groups": int(getattr(model, "n_groups", 1)),
            "y_scale_params": json_safe(getattr(model, "y_scale_params", {})),
            "t_scale_params": json_safe(getattr(model, "t_scale_params", {})),
        },
    )


def _obs_for_horizon(full_target: pd.DataFrame, origin: pd.Timestamp, steps: int, freq: str) -> pd.DataFrame:
    dates = pd.date_range(origin, periods=int(steps), freq=freq)
    if len(dates) == 0:
        return full_target.iloc[0:0].copy()
    end = dates[-1]
    return full_target[(full_target["ds"] >= origin) & (full_target["ds"] <= end)].copy().sort_values("ds").reset_index(drop=True)


def _run_shared_origin(
    *,
    root_path: Path,
    spec: DatasetSpec,
    adapter,
    context_template,
    target_template,
    arms_by_name: dict[str, Any],
    all_targets: dict[str, pd.DataFrame],
    origin_ts: pd.Timestamp,
    horizon_cases: list[tuple[str, int]],
    cells_dir: Path,
    forecasts_dir: Path,
    seed: int,
    hashes: dict[str, str],
    target_transform: str = "none",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[pd.DataFrame], dict[str, Any], list[dict[str, Any]]]:
    origin_label = origin_ts.strftime("%Y-%m-%d")
    cutoff = origin_ts - pd.Timedelta(days=1)
    train_start = origin_ts - pd.Timedelta(days=spec_train_days(spec))
    min_train = min_train_obs(spec)
    min_ctx = min_context_obs(spec)
    seasonal_period = 7 if spec.freq_alias == "D" else 52
    metric_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    forecast_frames: list[pd.DataFrame] = []
    availability_rows: list[dict[str, Any]] = []
    origin_summary: dict[str, Any] = {
        "origin": origin_label,
        "horizons": [k for k, _ in horizon_cases],
        "planned_units": sorted(all_targets),
        "units_attempted": 0,
        "units_skipped": {},
        "context_fits": {},
        "arm_fits": {},
    }
    unit_data: dict[str, tuple[pd.DataFrame, pd.DataFrame, list[tuple[str, int, pd.DataFrame]]]] = {}
    for code in sorted(all_targets):
        full_target = all_targets[code].copy()
        full_target["ds"] = pd.to_datetime(full_target["ds"])
        train_frame = full_target[(full_target["ds"] >= train_start) & (full_target["ds"] <= cutoff)].copy().sort_values("ds").reset_index(drop=True)
        if len(train_frame) < min_train:
            origin_summary["units_skipped"][code] = f"n_train={len(train_frame)} (<{min_train})"
            failure_rows.append({"origin": origin_label, "series": code, "stage": "eligibility_train", "method": "", "horizon": "", "reason": f"n_train={len(train_frame)} (<{min_train})"})
            availability_rows.append({"dataset_id": spec.dataset_id, "origin": origin_label, "series": code, "decision": "excluded", "reason": f"n_train={len(train_frame)} (<{min_train})"})
            continue
        horizons = []
        for hkey, steps in horizon_cases:
            obs = _obs_for_horizon(full_target, origin_ts, steps, spec.freq_alias)
            min_obs = int(math.ceil(0.8 * steps))
            if len(obs) < min_obs:
                failure_rows.append({"origin": origin_label, "series": code, "stage": "eligibility_horizon", "method": "", "horizon": hkey, "reason": f"n_test={len(obs)} (<80% of {steps})"})
                availability_rows.append({"dataset_id": spec.dataset_id, "origin": origin_label, "series": code, "horizon": hkey, "decision": "excluded", "reason": f"n_test={len(obs)} (<80% of {steps})"})
                continue
            horizons.append((hkey, steps, obs))
        if not horizons:
            origin_summary["units_skipped"][code] = "no horizon with sufficient observed test coverage"
            continue
        unit_data[code] = (full_target, train_frame, horizons)
    if not unit_data:
        return metric_rows, failure_rows, forecast_frames, origin_summary, availability_rows
    origin_summary["units_attempted"] = len(unit_data)
    first_code = sorted(unit_data)[0]
    try:
        context_frame = adapter.load_context(first_code, origin_ts)
        if len(context_frame) < min_ctx:
            raise CommandError(f"context_n={len(context_frame)} (<{min_ctx})")
        ctx_result = fit_context_model(context_template, context_frame, seed=seed)
        ctx_model = ctx_result.model
    except Exception as exc:  # noqa: BLE001
        reason = f"context_fit_error: {type(exc).__name__}: {exc}"
        for code in unit_data:
            failure_rows.append({"origin": origin_label, "series": code, "stage": "context_fit", "method": "", "horizon": "", "reason": reason})
            origin_summary.setdefault("context_fit_failures", {})[code] = reason
        return metric_rows, failure_rows, forecast_frames, origin_summary, availability_rows
    # Save the shared context trace once and copy it into every cell so the
    # audit/methodology artifact layout stays identical to local-context datasets.
    first_cell = cells_dir / origin_label / first_code
    first_cell.mkdir(parents=True, exist_ok=True)
    trace_info = save_trace_npz(ctx_model, first_cell / "context_trace_posterior.npz")
    ctx_fit_payload = {
        "origin": origin_label,
        "context_n": int(len(context_frame)),
        "attempts": ctx_result.attempts,
        "diagnostics_ok": ctx_result.diagnostics_ok,
        "diagnostics_reason": ctx_result.diagnostics_reason,
        "trace": trace_info,
        "params_summary": trace_summary(ctx_model),
        "fit_info": ctx_model.fit_info,
        "shared_context": True,
    }
    for code in unit_data:
        cell_dir = cells_dir / origin_label / code
        cell_dir.mkdir(parents=True, exist_ok=True)
        if code != first_code:
            (cell_dir / "context_trace_posterior.npz").write_bytes((first_cell / "context_trace_posterior.npz").read_bytes())
        save_json(cell_dir / "context_fit.json", {**ctx_fit_payload, "unit": code})
        origin_summary["context_fits"][code] = {
            "diagnostics_ok": ctx_result.diagnostics_ok,
            "diagnostics_reason": ctx_result.diagnostics_reason,
            "n_context": int(len(context_frame)),
            "n_attempts": len(ctx_result.attempts),
            "shared_context": True,
        }
    panel_train = pd.concat(
        [transform_target_frame(train, target_transform).assign(series=code) for code, (_f, train, _h) in unit_data.items()],
        ignore_index=True,
    )
    panel_train = panel_train.sort_values(["series", "ds"]).reset_index(drop=True)
    arm_models: dict[str, Any] = {}

    def fit_arm(name: str, builder) -> None:
        if arms_by_name.get(name, {}).get("status") != "available":
            return
        try:
            arm_models[name] = builder()
            origin_summary["arm_fits"][name] = {"status": "ok"}
        except Exception as exc:  # noqa: BLE001
            reason = f"{type(exc).__name__}: {exc}"
            origin_summary["arm_fits"][name] = {"status": "failed", "reason": reason}
            for code in unit_data:
                failure_rows.append({"origin": origin_label, "series": code, "stage": "target_fit", "method": name, "horizon": "", "reason": reason})

    fit_arm("vangja_transfer", lambda: fit_target_map(target_template, panel_train, context_model=ctx_model, use_transfer=True, seed=seed))
    fit_arm("vangja_notransfer", lambda: fit_target_map(strip_transfer(target_template), panel_train, context_model=ctx_model, use_transfer=False, seed=seed))
    fit_arm("vangja_target_only", lambda: fit_target_map(force_individual_pooling(strip_transfer(target_template)), panel_train, context_model=ctx_model, use_transfer=False, seed=seed))
    if arms_by_name.get("vangja_oracle", {}).get("status") == "available":
        oracle_panel = pd.concat(
            [
                transform_target_frame(full[full["ds"] <= cutoff].copy(), target_transform).assign(series=code)
                for code, (full, _t, _h) in unit_data.items()
            ],
            ignore_index=True,
        ).sort_values(["series", "ds"]).reset_index(drop=True)
        fit_arm("vangja_oracle", lambda: fit_target_map(strip_transfer(target_template), oracle_panel, context_model=ctx_model, use_transfer=False, seed=seed))
    if arms_by_name.get("vangja_context_group", {}).get("status") == "available":
        ctx_series = transform_target_frame(context_frame[["ds", "y"]].copy(), target_transform)
        ctx_series["series"] = "__context__"
        panel_plus = pd.concat([panel_train, ctx_series], ignore_index=True).sort_values(["series", "ds"]).reset_index(drop=True)
        fit_arm("vangja_context_group", lambda: fit_target_map(strip_transfer(target_template), panel_plus, context_model=ctx_model, use_transfer=False, seed=seed))
    for arm_name, model in arm_models.items():
        for code in unit_data:
            cell_dir = cells_dir / origin_label / code
            try:
                _save_target_cell(cell_dir, model, arm=arm_name, code=code, origin=origin_label, design_hashes_value=hashes, target_transform=target_transform)
            except Exception as exc:  # noqa: BLE001
                failure_rows.append({"origin": origin_label, "series": code, "stage": "save_target", "method": arm_name, "horizon": "", "reason": f"{type(exc).__name__}: {exc}"})

    # Evaluate panel arms per unit and horizon.
    for code, (full_target, train_frame, horizons) in unit_data.items():
        train_y = train_frame["y"].to_numpy(dtype=float)
        for hkey, steps, obs in horizons:
            obs_dates = pd.DatetimeIndex(pd.to_datetime(obs["ds"]))
            y_true = obs["y"].to_numpy(dtype=float)
            future = _future_frame_for_model(arm_models.get("vangja_transfer") or ctx_model, origin_ts, steps, spec.freq_alias)
            for arm_name, model in arm_models.items():
                try:
                    group_code = _group_code_for_series(model, code)
                    pred_scaled = predict_scaled(model, future)[group_code]
                    raw = unscale_values(model, group_code, pred_scaled)
                    raw = inverse_target_series(raw, target_transform)
                    forecast = pd.Series(np.asarray(raw, dtype=float), index=pd.DatetimeIndex(future["ds"]))
                    yhat = forecast.reindex(obs_dates).to_numpy(dtype=float)
                    if not np.all(np.isfinite(yhat)):
                        raise ValueError("non-finite model forecast on observed test dates")
                    row = compute_unit_metrics(y_true, yhat, train_y, series=code, origin=origin_label, horizon=hkey, method=arm_name)
                    row["fallback"] = False
                    row["fallback_reason"] = ""
                    metric_rows.append(row)
                    forecast_frames.append(pd.DataFrame({"origin": origin_label, "horizon": hkey, "series": code, "method": arm_name, "ds": obs_dates, "y_actual": y_true, "yhat": yhat, "fallback": False}))
                except Exception as exc:  # noqa: BLE001
                    failure_rows.append({"origin": origin_label, "series": code, "stage": "forecast", "method": arm_name, "horizon": hkey, "reason": f"{type(exc).__name__}: {exc}"})
            baseline_specs = make_baseline_specs(train_y=train_y, horizon=steps, freq=spec.freq_alias, seasonal_period=seasonal_period, arima_seasonal_period=seasonal_period)
            for bspec in baseline_specs:
                notes = bspec.fallback_notes
                notes.clear()
                try:
                    yhat_fb = np.asarray(bspec.func(), dtype=float)
                    if yhat_fb.shape != (steps,) or not np.all(np.isfinite(yhat_fb)):
                        notes.append("invalid_forecast_shape_or_nonfinite")
                        yhat_fb = persistence(train_y, steps)
                except Exception as exc:  # noqa: BLE001
                    notes.append(f"baseline_exception: {type(exc).__name__}: {exc}")
                    yhat_fb = persistence(train_y, steps)
                fseries = pd.Series(yhat_fb, index=pd.DatetimeIndex(pd.date_range(origin_ts, periods=steps, freq=spec.freq_alias)))
                yhat = fseries.reindex(obs_dates).to_numpy(dtype=float)
                if not np.all(np.isfinite(yhat)):
                    notes.append("missing_observed_date_after_forecast")
                    yhat = fseries.reindex(obs_dates).fillna(float(train_y[-1])).to_numpy(dtype=float)
                row = compute_unit_metrics(y_true, yhat, train_y, series=code, origin=origin_label, horizon=hkey, method=bspec.code)
                row["fallback"] = bool(notes)
                row["fallback_reason"] = "; ".join(notes)
                metric_rows.append(row)
                forecast_frames.append(pd.DataFrame({"origin": origin_label, "horizon": hkey, "series": code, "method": bspec.code, "ds": obs_dates, "y_actual": y_true, "yhat": yhat, "fallback": bool(notes)}))
                if notes:
                    failure_rows.append({"origin": origin_label, "series": code, "stage": "baseline_fallback", "method": bspec.code, "horizon": hkey, "reason": "; ".join(notes)})
            try:
                from .runtime import annual_component_raw
                from .baselines import seasonal_index_forecast
                train_dates = pd.DatetimeIndex(pd.to_datetime(train_frame["ds"]))
                ctx_train_curve, _ = annual_component_raw(ctx_model, train_dates, group_code=0, is_context=True)
                future_dates = pd.date_range(origin_ts, periods=steps, freq=spec.freq_alias)
                ctx_future_curve, _ = annual_component_raw(ctx_model, future_dates, group_code=0, is_context=True)
                fb_notes: list[str] = []
                yhat_si = seasonal_index_forecast(train_frame, future_dates, context_curve_train=ctx_train_curve, context_curve_future=ctx_future_curve, fallback_notes=fb_notes)
                si_series = pd.Series(yhat_si, index=pd.DatetimeIndex(future_dates))
                yhat = si_series.reindex(obs_dates).to_numpy(dtype=float)
                row = compute_unit_metrics(y_true, yhat, train_y, series=code, origin=origin_label, horizon=hkey, method="seasonal_index_baseline")
                row["fallback"] = bool(fb_notes)
                row["fallback_reason"] = "; ".join(fb_notes)
                metric_rows.append(row)
                forecast_frames.append(pd.DataFrame({"origin": origin_label, "horizon": hkey, "series": code, "method": "seasonal_index_baseline", "ds": obs_dates, "y_actual": y_true, "yhat": yhat, "fallback": bool(fb_notes)}))
            except Exception as exc:  # noqa: BLE001
                failure_rows.append({"origin": origin_label, "series": code, "stage": "baseline_forecast", "method": "seasonal_index_baseline", "horizon": hkey, "reason": f"{type(exc).__name__}: {exc}"})
    return metric_rows, failure_rows, forecast_frames, origin_summary, availability_rows


def run_experiment(
    root: Path | str | None,
    dataset: DatasetSpec | str,
    *,
    seed: int = 42,
    resume: bool = True,
    progressbar: bool = False,
) -> tuple[str, dict[str, Any]]:
    root_path = Path(root) if root is not None else REPO_ROOT
    spec = get_dataset(dataset) if isinstance(dataset, str) else dataset
    approval = require_approval(root_path, spec)
    adapter = get_adapter(root_path, spec)
    target_transform = normalize_target_transform(getattr(adapter, "target_transform", "none"))
    if not getattr(adapter, "implemented", False):
        raise NotImplementedError(
            f"the data/fitting adapter for {spec.dataset_id} ({spec.slug}) is not implemented in this checkout yet"
        )
    design_path = spec.design_path(root_path)
    if not design_path.is_file():
        raise CommandError(f"design proposal missing: {spec.design_relpath}")
    try:
        context_template, target_template = parse_design_models(design_path)
    except DesignModelError as exc:
        raise CommandError(f"cannot parse model code blocks from {spec.design_relpath}: {exc}") from exc
    hashes = design_hashes(root_path, spec)
    if approval.get("design_hashes") != hashes:
        raise CommandError(
            "design hashes changed between approval check and execution; re-approve before /run"
        )
    out_dir = stage_dir(root_path, spec, "run")
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_dir = out_dir / "cells"
    metrics_dir = out_dir / "metrics"
    forecasts_dir = out_dir / "forecasts"
    checkpoint_dir = out_dir / "checkpoints"
    for directory in (cells_dir, metrics_dir, forecasts_dir, checkpoint_dir):
        directory.mkdir(parents=True, exist_ok=True)
    origin_plan = _origin_plan(spec)
    arms_metadata = _classify_arms(context_template, target_template)
    arms_by_name = {arm["name"]: arm for arm in arms_metadata}
    started = time.perf_counter()

    record_stage(
        root_path,
        spec,
        "run",
        status="running",
        summary=f"full experiment across {len(origin_plan)} origin(s)",
        design_hashes=hashes,
    )
    try:
        all_targets, sources = adapter.load_full_daily_targets()
        if not all_targets:
            raise CommandError("OPSD adapter returned no target series")
        all_metric_rows: list[dict[str, Any]] = []
        all_failure_rows: list[dict[str, Any]] = []
        availability_rows: list[dict[str, Any]] = []
        existing_availability = (
            pd.read_csv(out_dir / "availability.csv")
            if resume and (out_dir / "availability.csv").is_file()
            else pd.DataFrame()
        )
        origin_summaries: dict[str, Any] = {}
        context_unit, target_unit = UNITS_BY_SLUG.get(spec.slug, ("context", "target"))
        period = 365.25
        seasonal_period = 7 if spec.freq_alias == "D" else 52

        for origin_ts, horizon_cases in origin_plan:
            origin_label = origin_ts.strftime("%Y-%m-%d")
            checkpoint_path = checkpoint_dir / f"{origin_label}.json"
            metrics_path = metrics_dir / f"metrics_{origin_label}.csv"
            if (
                resume
                and checkpoint_path.is_file()
                and metrics_path.is_file()
                and isinstance(json.loads(checkpoint_path.read_text()), dict)
                and json.loads(checkpoint_path.read_text()).get("design_hashes") == hashes
                and json.loads(checkpoint_path.read_text()).get("target_transform", "none") == target_transform
            ):
                print(f"[run] {spec.dataset_id}: resuming from existing origin checkpoint {origin_label}", flush=True)
                origin_df = pd.read_csv(metrics_path)
                all_metric_rows.extend(origin_df.to_dict(orient="records"))
                # Preserve saved per-origin failures and availability on resume;
                # do not overwrite them with empty rows.
                failure_path = metrics_dir / f"failures_{origin_label}.csv"
                if failure_path.is_file() and failure_path.stat().st_size > 0:
                    try:
                        fdf = pd.read_csv(failure_path)
                        all_failure_rows.extend(fdf.to_dict(orient="records"))
                    except pd.errors.EmptyDataError:
                        pass
                if not existing_availability.empty and "origin" in existing_availability.columns:
                    av = existing_availability[existing_availability["origin"].astype(str) == origin_label]
                    availability_rows.extend(av.to_dict(orient="records"))
                detail_path = checkpoint_dir / f"{origin_label}_detail.json"
                if detail_path.is_file():
                    origin_summaries[origin_label] = json.loads(detail_path.read_text())
                else:
                    origin_summaries[origin_label] = json.loads(checkpoint_path.read_text()).get("summary", {})
                continue
            print(
                f"[run] {spec.dataset_id}: origin {origin_label} "
                f"(horizons: {', '.join(k for k, _ in horizon_cases)})",
                flush=True,
            )
            cutoff = origin_ts - pd.Timedelta(days=1)
            train_start = origin_ts - pd.Timedelta(days=spec_train_days(spec))
            origin_metric_rows: list[dict[str, Any]] = []
            origin_failure_rows: list[dict[str, Any]] = []
            origin_forecast_frames: list[pd.DataFrame] = []
            origin_summary: dict[str, Any] = {
                "origin": origin_label,
                "horizons": [k for k, _ in horizon_cases],
                "planned_units": sorted(all_targets),
                "units_attempted": 0,
                "units_skipped": {},
                "context_fits": {},
                "arm_fits": {},
            }
            shared_context = bool(getattr(adapter, "shared_context", False) or spec.pooling_regime == "shared")
            if shared_context:
                s_metrics, s_failures, s_forecasts, s_summary, s_avail = _run_shared_origin(
                    root_path=root_path,
                    spec=spec,
                    adapter=adapter,
                    context_template=context_template,
                    target_template=target_template,
                    arms_by_name=arms_by_name,
                    all_targets=all_targets,
                    origin_ts=origin_ts,
                    horizon_cases=horizon_cases,
                    cells_dir=cells_dir,
                    forecasts_dir=forecasts_dir,
                    seed=seed,
                    hashes=hashes,
                    target_transform=target_transform,
                )
                origin_metric_rows.extend(s_metrics)
                origin_failure_rows.extend(s_failures)
                origin_forecast_frames.extend(s_forecasts)
                origin_summary.update(s_summary)
                availability_rows.extend(s_avail)
            for u_idx, code in enumerate(sorted(all_targets), start=1) if not shared_context else []:
                full_target = all_targets[code].copy()
                full_target["ds"] = pd.to_datetime(full_target["ds"])
                train_frame = full_target[
                    (full_target["ds"] >= train_start) & (full_target["ds"] <= cutoff)
                ].copy().sort_values("ds").reset_index(drop=True)
                min_train = min_train_obs(spec)
                if len(train_frame) < min_train:
                    origin_summary["units_skipped"][code] = f"n_train={len(train_frame)} (<{min_train})"
                    origin_failure_rows.append(
                        {
                            "origin": origin_label,
                            "series": code,
                            "stage": "eligibility_train",
                            "method": "",
                            "horizon": "",
                            "reason": f"n_train={len(train_frame)} (<{min_train})",
                        }
                    )
                    availability_rows.append(
                        {
                            "dataset_id": spec.dataset_id,
                            "origin": origin_label,
                            "series": code,
                            "decision": "excluded",
                            "reason": f"n_train={len(train_frame)} (<{min_train})",
                        }
                    )
                    continue
                horizon_data: list[tuple[str, int, pd.DataFrame]] = []
                for hkey, steps in horizon_cases:
                    obs = _obs_for_horizon(full_target, origin_ts, steps, spec.freq_alias)
                    min_obs = int(math.ceil(0.8 * steps))
                    if len(obs) < min_obs:
                        origin_failure_rows.append(
                            {
                                "origin": origin_label,
                                "series": code,
                                "stage": "eligibility_horizon",
                                "method": "",
                                "horizon": hkey,
                                "reason": f"n_test={len(obs)} (<80% of {steps})",
                            }
                        )
                        availability_rows.append(
                            {
                                "dataset_id": spec.dataset_id,
                                "origin": origin_label,
                                "series": code,
                                "horizon": hkey,
                                "decision": "excluded",
                                "reason": f"n_test={len(obs)} (<80% of {steps})",
                            }
                        )
                        continue
                    horizon_data.append((hkey, steps, obs))
                if not horizon_data:
                    origin_summary["units_skipped"][code] = "no horizon with sufficient observed test coverage"
                    continue
                origin_summary["units_attempted"] += 1
                print(f"[run] {origin_label} [{u_idx}/{len(all_targets)}] {code} train_n={len(train_frame)}", flush=True)
                try:
                    context_frame = adapter.load_context(code, origin_ts)
                    if len(context_frame) < min_context_obs(spec):
                        raise CommandError(f"context_n={len(context_frame)} (<{min_context_obs(spec)})")
                    ctx_result = fit_context_model(context_template, context_frame, seed=seed)
                    ctx_model = ctx_result.model
                    cell_dir = cells_dir / origin_label / code
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    ctx_trace = save_trace_npz(ctx_model, cell_dir / "context_trace_posterior.npz")
                    save_json(
                        cell_dir / "context_fit.json",
                        {
                            "origin": origin_label,
                            "unit": code,
                            "context_n": int(len(context_frame)),
                            "attempts": ctx_result.attempts,
                            "diagnostics_ok": ctx_result.diagnostics_ok,
                            "diagnostics_reason": ctx_result.diagnostics_reason,
                            "trace": ctx_trace,
                            "params_summary": trace_summary(ctx_model),
                            "fit_info": ctx_model.fit_info,
                        },
                    )
                    origin_summary["context_fits"][code] = {
                        "diagnostics_ok": ctx_result.diagnostics_ok,
                        "diagnostics_reason": ctx_result.diagnostics_reason,
                        "n_context": int(len(context_frame)),
                        "n_attempts": len(ctx_result.attempts),
                    }
                except Exception as exc:  # noqa: BLE001
                    reason = f"context_fit_error: {type(exc).__name__}: {exc}"
                    origin_failure_rows.append(
                        {"origin": origin_label, "series": code, "stage": "context_fit", "method": "", "horizon": "", "reason": reason}
                    )
                    origin_summary.setdefault("context_fit_failures", {})[code] = reason
                    continue

                train_for_fit = transform_target_frame(train_frame, target_transform)
                train_for_fit["series"] = code
                target_arm_models: dict[str, Any] = {}

                def _try_fit_arm(arm_name: str, builder):
                    if arms_by_name.get(arm_name, {}).get("status") != "available":
                        return
                    try:
                        arm_start = time.perf_counter()
                        model = builder()
                        target_arm_models[arm_name] = model
                        _save_target_cell(cell_dir, model, arm=arm_name, code=code, origin=origin_label, design_hashes_value=hashes, target_transform=target_transform)
                        origin_summary["arm_fits"].setdefault(code, {})[arm_name] = {
                            "status": "ok",
                            "seconds": time.perf_counter() - arm_start,
                        }
                    except Exception as exc:  # noqa: BLE001
                        reason = f"{type(exc).__name__}: {exc}"
                        origin_summary["arm_fits"].setdefault(code, {})[arm_name] = {
                            "status": "failed",
                            "reason": reason,
                        }
                        origin_failure_rows.append(
                            {"origin": origin_label, "series": code, "stage": "target_fit", "method": arm_name, "horizon": "", "reason": reason}
                        )

                _try_fit_arm(
                    "vangja_transfer",
                    lambda: fit_target_map(target_template, train_for_fit, context_model=ctx_model, use_transfer=True, seed=seed),
                )
                _try_fit_arm(
                    "vangja_notransfer",
                    lambda: fit_target_map(strip_transfer(target_template), train_for_fit, context_model=ctx_model, use_transfer=False, seed=seed),
                )
                _try_fit_arm(
                    "vangja_target_only",
                    lambda: fit_target_map(
                        force_individual_pooling(strip_transfer(target_template)),
                        train_for_fit,
                        context_model=ctx_model,
                        use_transfer=False,
                        seed=seed,
                    ),
                )
                if arms_by_name.get("vangja_oracle", {}).get("status") == "available":
                    oracle_frame = transform_target_frame(full_target[full_target["ds"] <= cutoff].copy(), target_transform)
                    oracle_frame["series"] = code
                    _try_fit_arm(
                        "vangja_oracle",
                        lambda: fit_target_map(
                            strip_transfer(target_template),
                            oracle_frame,
                            context_model=None,
                            use_transfer=False,
                            seed=seed,
                        ),
                    )
                if arms_by_name.get("vangja_context_group", {}).get("status") == "available":
                    _try_fit_arm(
                        "vangja_context_group",
                        lambda: _fit_context_group_map(
                            target_template,
                            train_for_fit,
                            transform_target_frame(context_frame, target_transform),
                            series_name=code,
                            context_model=ctx_model,
                            seed=seed,
                        ),
                    )

                # --- Evaluate target arms on each horizon ---
                for hkey, steps, obs in horizon_data:
                    obs_dates = pd.DatetimeIndex(pd.to_datetime(obs["ds"]))
                    y_true = obs["y"].to_numpy(dtype=float)
                    train_y = train_frame["y"].to_numpy(dtype=float)
                    for arm_name, arm_model in target_arm_models.items():
                        try:
                            forecast_series, group_code = _model_forecast_raw(
                                arm_model,
                                origin=origin_ts,
                                horizon=steps,
                                freq=spec.freq_alias,
                                series_name=code,
                                target_transform=target_transform,
                            )
                            yhat = forecast_series.reindex(obs_dates).to_numpy(dtype=float)
                            if not np.all(np.isfinite(yhat)):
                                raise ValueError("non-finite model forecast on observed test dates")
                            row = compute_unit_metrics(
                                y_true,
                                yhat,
                                train_y,
                                series=code,
                                origin=origin_label,
                                horizon=hkey,
                                method=arm_name,
                            )
                            row["fallback"] = False
                            row["fallback_reason"] = ""
                            origin_metric_rows.append(row)
                            origin_forecast_frames.append(
                                pd.DataFrame(
                                    {
                                        "origin": origin_label,
                                        "horizon": hkey,
                                        "series": code,
                                        "method": arm_name,
                                        "ds": obs_dates,
                                        "y_actual": y_true,
                                        "yhat": yhat,
                                        "fallback": False,
                                    }
                                )
                            )
                        except Exception as exc:  # noqa: BLE001
                            origin_failure_rows.append(
                                {
                                    "origin": origin_label,
                                    "series": code,
                                    "stage": "forecast",
                                    "method": arm_name,
                                    "horizon": hkey,
                                    "reason": f"{type(exc).__name__}: {exc}",
                                }
                            )

                    # --- Mandatory baselines on identical observed dates ---
                    baseline_specs = make_baseline_specs(
                        train_y=train_y,
                        horizon=steps,
                        freq=spec.freq_alias,
                        seasonal_period=seasonal_period,
                        arima_seasonal_period=seasonal_period,
                    )
                    for bspec in baseline_specs:
                        notes = bspec.fallback_notes
                        notes.clear()
                        try:
                            yhat_fb = np.asarray(bspec.func(), dtype=float)
                            if yhat_fb.shape != (steps,) or not np.all(np.isfinite(yhat_fb)):
                                notes.append("invalid_forecast_shape_or_nonfinite")
                                yhat_fb = persistence(train_y, steps)
                        except Exception as exc:  # noqa: BLE001
                            notes.append(f"baseline_exception: {type(exc).__name__}: {exc}")
                            yhat_fb = persistence(train_y, steps)
                        future_dates = pd.date_range(origin_ts, periods=steps, freq=spec.freq_alias)
                        fseries = pd.Series(yhat_fb, index=pd.DatetimeIndex(future_dates))
                        yhat = fseries.reindex(obs_dates).to_numpy(dtype=float)
                        if not np.all(np.isfinite(yhat)):
                            notes.append("missing_observed_date_after_forecast")
                            yhat = fseries.reindex(obs_dates).fillna(float(train_y[-1])).to_numpy(dtype=float)
                        row = compute_unit_metrics(
                            y_true,
                            yhat,
                            train_y,
                            series=code,
                            origin=origin_label,
                            horizon=hkey,
                            method=bspec.code,
                        )
                        row["fallback"] = bool(notes)
                        row["fallback_reason"] = "; ".join(notes)
                        origin_metric_rows.append(row)
                        origin_forecast_frames.append(
                            pd.DataFrame(
                                {
                                    "origin": origin_label,
                                    "horizon": hkey,
                                    "series": code,
                                    "method": bspec.code,
                                    "ds": obs_dates,
                                    "y_actual": y_true,
                                    "yhat": yhat,
                                    "fallback": bool(notes),
                                }
                            )
                        )
                        if notes:
                            origin_failure_rows.append(
                                {
                                    "origin": origin_label,
                                    "series": code,
                                    "stage": "baseline_fallback",
                                    "method": bspec.code,
                                    "horizon": hkey,
                                    "reason": "; ".join(notes),
                                }
                            )
                    # Seasonal-index plug-in baseline (uses context shape only)
                    try:
                        train_dates = pd.DatetimeIndex(pd.to_datetime(train_frame["ds"]))
                        ctx_train_curve, _ = annual_component_raw(
                            ctx_model, train_dates, group_code=0, is_context=True
                        )
                        ctx_future_curve, _ = annual_component_raw(
                            ctx_model,
                            pd.date_range(origin_ts, periods=steps, freq=spec.freq_alias),
                            group_code=0,
                            is_context=True,
                        )
                        fb_notes: list[str] = []
                        yhat_si = seasonal_index_forecast(
                            train_frame,
                            pd.date_range(origin_ts, periods=steps, freq=spec.freq_alias),
                            context_curve_train=ctx_train_curve,
                            context_curve_future=ctx_future_curve,
                            fallback_notes=fb_notes,
                        )
                        if yhat_si.shape != (steps,) or not np.all(np.isfinite(yhat_si)):
                            raise ValueError("invalid seasonal-index forecast")
                        si_series = pd.Series(
                            yhat_si,
                            index=pd.DatetimeIndex(pd.date_range(origin_ts, periods=steps, freq=spec.freq_alias)),
                        )
                        yhat = si_series.reindex(obs_dates).to_numpy(dtype=float)
                        row = compute_unit_metrics(
                            y_true, yhat, train_y, series=code, origin=origin_label, horizon=hkey, method="seasonal_index_baseline"
                        )
                        row["fallback"] = bool(fb_notes)
                        row["fallback_reason"] = "; ".join(fb_notes)
                        origin_metric_rows.append(row)
                        origin_forecast_frames.append(
                            pd.DataFrame(
                                {
                                    "origin": origin_label,
                                    "horizon": hkey,
                                    "series": code,
                                    "method": "seasonal_index_baseline",
                                    "ds": obs_dates,
                                    "y_actual": y_true,
                                    "yhat": yhat,
                                    "fallback": bool(fb_notes),
                                }
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        origin_failure_rows.append(
                            {
                                "origin": origin_label,
                                "series": code,
                                "stage": "baseline_forecast",
                                "method": "seasonal_index_baseline",
                                "horizon": hkey,
                                "reason": f"{type(exc).__name__}: {exc}",
                            }
                        )

                # Free big objects before next unit.
                target_arm_models.clear()

            # Save per-origin metrics/forecasts and checkpoint.
            origin_metrics_df = pd.DataFrame(origin_metric_rows)
            origin_metrics_df.to_csv(metrics_path, index=False)
            if origin_forecast_frames:
                fc_df = pd.concat(origin_forecast_frames, ignore_index=True)
                fc_df.to_csv(forecasts_dir / f"forecasts_{origin_label}.csv.gz", index=False, compression="gzip")
            else:
                (forecasts_dir / f"forecasts_{origin_label}.csv.gz").write_bytes(b"")
            if origin_failure_rows:
                pd.DataFrame(origin_failure_rows).to_csv(metrics_dir / f"failures_{origin_label}.csv", index=False)
            else:
                pd.DataFrame(columns=["origin", "series", "stage", "method", "horizon", "reason"]).to_csv(
                    metrics_dir / f"failures_{origin_label}.csv", index=False
                )
            origin_summary["summary"] = {
                "n_metric_rows": int(len(origin_metrics_df)),
                "n_failures": int(len(origin_failure_rows)),
            }
            checkpoint = {
                "schema": "vangja-next-run-origin-checkpoint/1",
                "origin": origin_label,
                "design_hashes": hashes,
                "target_transform": target_transform,
                "completed_at": utc_now(),
                "summary": origin_summary["summary"],
                "metrics_file": metrics_path.name,
            }
            save_json(checkpoint_path, checkpoint)
            save_json(checkpoint_dir / f"{origin_label}_detail.json", origin_summary)
            all_metric_rows.extend(origin_metric_rows)
            all_failure_rows.extend(origin_failure_rows)
            origin_summaries[origin_label] = origin_summary
            print(
                f"[run] origin {origin_label} done: {len(origin_metric_rows)} metric rows, "
                f"{len(origin_failure_rows)} failures",
                flush=True,
            )

        metrics_df = pd.DataFrame(all_metric_rows)
        if metrics_df.empty:
            metrics_df = pd.DataFrame(
                columns=[
                    "series", "origin", "horizon", "config", "n", "mae", "rmse", "mape",
                    "mae_scaled", "persistence_mae_scaled", "rel_mae", "excluded",
                    "target_scale", "fallback", "fallback_reason",
                ]
            )
        metrics_df.to_csv(out_dir / "metrics.csv", index=False)
        failures_df = pd.DataFrame(all_failure_rows)
        if failures_df.empty:
            failures_df = pd.DataFrame(
                columns=["origin", "series", "stage", "method", "horizon", "reason"]
            )
        failures_df.to_csv(out_dir / "failures.csv", index=False)
        availability_df = pd.DataFrame(availability_rows)
        if availability_df.empty:
            availability_df = pd.DataFrame(
                columns=["dataset_id", "origin", "series", "horizon", "decision", "reason"]
            )
        availability_df.to_csv(out_dir / "availability.csv", index=False)

        # Supplemental pre-registered audit suite (reuses saved core context
        # traces/cells; resumes independently; never overwrites core results).
        print(f"[run] {spec.dataset_id}: supplemental audit suite", flush=True)
        audit_summary = run_audit_suite(
            root_path=root_path,
            spec=spec,
            out_dir=out_dir,
            origin_plan=origin_plan,
            context_template=context_template,
            target_template=target_template,
            all_targets=all_targets,
            adapter=adapter,
            design_hashes=hashes,
            seed=seed,
            resume=resume,
        )
        print(
            f"[run] audit suite done: {audit_summary.get('n_audit_metric_rows')} metric rows, "
            f"{audit_summary.get('n_failures')} failures, "
            f"{audit_summary.get('n_calibration_rows')} calibration rows",
            flush=True,
        )

        baseline_names = list(MANDATORY_BASELINES)
        horizons_out: dict[str, Any] = {}
        horizon_labels: dict[str, str] = {}
        for hkey in ("T1", "T2"):
            if hkey not in spec.horizons:
                continue
            hdf = metrics_df[metrics_df["horizon"] == hkey] if not metrics_df.empty else pd.DataFrame()
            hdata: dict[str, Any] = {}
            if not hdf.empty:
                methods = sorted(hdf["config"].unique())
                for method in methods:
                    sub = hdf[hdf["config"] == method]
                    agg = aggregate_rel_mae(sub)
                    agg["n_cells"] = int(len(sub))
                    fail_count = int(
                        ((failures_df["horizon"] == hkey) & (failures_df["method"] == method)).sum()
                    ) if not failures_df.empty else 0
                    agg["n_failures"] = fail_count
                    agg["mean_fallback_rate"] = (
                        float(sub["fallback"].fillna(False).mean()) if "fallback" in sub else 0.0
                    )
                    if method in {a["name"] for a in arms_metadata}:
                        hdata.setdefault("arms", {})[method] = agg
                    elif method in baseline_names:
                        hdata.setdefault("baselines", {})[method] = agg
                # Direct listing keys for the four-model comparison.
                hdata["vangja_transfer"] = hdata.get("arms", {}).get("vangja_transfer")
                hdata["vangja_notransfer"] = hdata.get("arms", {}).get("vangja_notransfer")
                hdata["vangja_target_only"] = hdata.get("arms", {}).get("vangja_target_only")
                baseline_entries = {
                    name: entry
                    for name, entry in hdata.get("baselines", {}).items()
                    if entry.get("median_rel_mae") is not None
                }
                if baseline_entries:
                    best_name, best_entry = min(
                        baseline_entries.items(), key=lambda kv: float(kv[1]["median_rel_mae"])
                    )
                    hdata["best_baseline"] = {"name": best_name, **best_entry}
                else:
                    hdata["best_baseline"] = {"name": None, "median_rel_mae": None}
            else:
                hdata = {
                    "vangja_transfer": None,
                    "vangja_notransfer": None,
                    "vangja_target_only": None,
                    "best_baseline": {"name": None, "median_rel_mae": None},
                    "arms": {},
                    "baselines": {},
                }
            horizons_out[hkey] = hdata
            horizon_labels[hkey] = f"{hkey} {spec.horizons[hkey]}"

        t1 = horizons_out.get("T1") or {}
        transfer_val = (t1.get("vangja_transfer") or {}).get("median_rel_mae") if isinstance(t1.get("vangja_transfer"), dict) else None
        best_val = (t1.get("best_baseline") or {}).get("median_rel_mae") if isinstance(t1.get("best_baseline"), dict) else None
        if transfer_val is not None and best_val is not None:
            win = bool(float(transfer_val) < float(best_val))
        else:
            win = None
        summary = {
            "schema": "vangja-next-run-summary/1",
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "design_hashes": hashes,
            "target_transform": target_transform,
            "origin_plan": [
                {"origin": o.strftime("%Y-%m-%d"), "horizons": [{"key": k, "steps": s} for k, s in cases]}
                for o, cases in origin_plan
            ],
            "horizon_labels": horizon_labels,
            "horizons": horizons_out,
            "arms_metadata": arms_metadata,
            "win": win,
            "primary_horizon": "T1",
            "total_metric_rows": int(len(metrics_df)),
            "total_failures": int(len(failures_df)),
            "origin_summaries": origin_summaries,
            "elapsed_s": time.perf_counter() - started,
            "created_at": utc_now(),
            "target_unit": target_unit,
            "context_unit": context_unit,
            "audit": audit_summary,
        }
        summary["approval"] = {
            "approved_at": approval.get("approved_at"),
            "note": approval.get("note"),
            "design_hashes": approval.get("design_hashes"),
        }
        save_json(out_dir / "summary.json", summary)
        files: dict[str, str] = {}
        for path in sorted(out_dir.rglob("*")):
            if path.is_file() and path.name not in {"manifest.json"}:
                files[path.relative_to(root_path).as_posix()] = sha256_file(path)
        manifest = {
            "schema": "vangja-next-run-manifest/1",
            "command": "run",
            "created_at": utc_now(),
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "design_hashes": hashes,
            "target_transform": target_transform,
            "approval_hash": sha256_file(root_path / "next_loop" / "work" / spec.dataset_id / "approval.json"),
            "files": files,
        }
        save_json(out_dir / "manifest.json", manifest)
        record_stage(
            root_path,
            spec,
            "run",
            status="done",
            summary=(
                f"full experiment complete over {len(origin_plan)} origin(s): "
                f"{int(len(metrics_df))} core metric rows, {int(len(failures_df))} failures; "
                f"win={win}; audit rows={audit_summary.get('n_audit_metric_rows')}"
            ),
            artifacts={
                "summary": (out_dir / "summary.json").relative_to(root_path).as_posix(),
                "manifest": (out_dir / "manifest.json").relative_to(root_path).as_posix(),
                "metrics": (out_dir / "metrics.csv").relative_to(root_path).as_posix(),
                "audit_summary": (out_dir / "audit" / "summary.json").relative_to(root_path).as_posix(),
            },
            design_hashes=hashes,
        )
        lines = [
            f"run complete — {spec.dataset_id} ({spec.slug})",
            f"origins: {', '.join(o.strftime('%Y-%m-%d') for o, _ in origin_plan)}",
            f"metric rows: {len(metrics_df)} | failures: {len(failures_df)} | headline T1 win vs best baseline: {win}",
            "",
        ]
        for hkey, hlabel in horizon_labels.items():
            hdata = horizons_out.get(hkey) or {}
            lines.append(f"## {hlabel}")
            for key, label in (
                ("vangja_transfer", "Vangja + partial pooling + transfer"),
                ("vangja_notransfer", "TimeSeers-like (partial pooling, no transfer)"),
                ("vangja_target_only", "Prophet-like (target-only)"),
            ):
                entry = hdata.get(key) or {}
                val = entry.get("median_rel_mae") if isinstance(entry, dict) else None
                lines.append(f"- {label}: " + ("pending" if val is None else f"{float(val):.4f} (n_units={entry.get('n_units')})"))
            best = hdata.get("best_baseline") or {}
            bval = best.get("median_rel_mae") if isinstance(best, dict) else None
            lines.append(
                "- Best baseline: "
                + ("pending" if bval is None else f"{float(bval):.4f} ({best.get('name')}, n_units={best.get('n_units')})")
            )
            lines.append("")
        lines.append(
            f"Audit suite: {audit_summary.get('n_audit_metric_rows')} metric rows, "
            f"{audit_summary.get('n_calibration_rows')} calibration rows, "
            f"{audit_summary.get('n_failures')} audit failures"
        )
        lines.append(f"Artifacts: {out_dir.relative_to(root_path)} (summary.json, metrics.csv, forecasts/, cells/, checkpoints/, audit/)")
        return "\n".join(lines) + "\n", summary
    except Exception as exc:
        record_stage(
            root_path,
            spec,
            "run",
            status="failed",
            summary="full experiment failed",
            error=f"{type(exc).__name__}: {exc}",
            design_hashes=hashes,
        )
        if isinstance(exc, (CommandError, NotImplementedError, FileNotFoundError, KeyError, PermissionError)):
            raise
        raise CommandError(f"run failed: {type(exc).__name__}: {exc}") from exc


__all__ = ["run_experiment"]
