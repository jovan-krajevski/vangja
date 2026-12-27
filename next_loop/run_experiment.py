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
    min_horizon_obs,
    min_train_obs,
    train_days as spec_train_days,
)
from .runtime import (
    CommandError,
    MemoryRestartRequired,
    annual_component_raw,
    fit_context_model,
    fit_target_map,
    load_trace_npz,
    make_future_frame,
    json_safe,
    mcmc_diagnostics_ok,
    maybe_restart_for_memory,
    predict_scaled,
    release_fit_memory,
    save_json,
    save_trace_npz,
    trace_summary,
    unscale_values,
)
from .run_checkpoints import (
    SCHEMA_CONTEXT,
    SCHEMA_ORIGIN,
    SCHEMA_TARGET,
    SCHEMA_UNIT,
    copy_file_atomic,
    frame_digest,
    read_json,
    restore_context_model,
    restore_target_model,
    model_component_state,
    source_file_hashes,
    target_model_payload,
    verify_source_files,
    write_csv_atomic,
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


CORE_VANGJA_ARMS = (
    "vangja_transfer",
    "vangja_transfer_only",
    "vangja_notransfer",
    "vangja_target_only",
    "vangja_oracle",
)
CONTEXT_GROUP_ARMS = {"vangja_transfer", "vangja_notransfer"}
TRANSFER_ARMS = {"vangja_transfer", "vangja_transfer_only"}


def _arm_includes_context_group(arm_name: str) -> bool:
    return arm_name in CONTEXT_GROUP_ARMS


def _arm_uses_transfer(arm_name: str) -> bool:
    return arm_name in TRANSFER_ARMS


def _arm_template(target_template, arm_name: str):
    if arm_name == "vangja_transfer":
        return clone_model(target_template)
    if arm_name == "vangja_transfer_only":
        return force_individual_pooling(clone_model(target_template))
    if arm_name in {"vangja_notransfer", "vangja_oracle"}:
        return strip_transfer(target_template)
    if arm_name == "vangja_target_only":
        return force_individual_pooling(strip_transfer(target_template))
    raise ValueError(f"unknown target arm template {arm_name!r}")


def _context_frame_for_target(context_frame, target_transform: str):
    if context_frame is None:
        return None
    frame = context_frame[["ds", "y"]].copy()
    return transform_target_frame(frame, target_transform)


def _classify_arms(context_template, target_template) -> list[dict[str, Any]]:
    del context_template, target_template
    return [
        {
            "name": "vangja_transfer",
            "label": "Vangja with transfer and hierarchical pooling",
            "status": "available",
            "reason": "context included as a partial-pooling group with posterior-to-prior transfer",
        },
        {
            "name": "vangja_transfer_only",
            "label": "Vangja with transfer only",
            "status": "available",
            "reason": "posterior-to-prior transfer without context group in the hierarchical likelihood",
        },
        {
            "name": "vangja_notransfer",
            "label": "Hierarchical Vangja without transfer",
            "status": "available",
            "reason": "context included as a partial-pooling group without transfer",
        },
        {
            "name": "vangja_target_only",
            "label": "Target-only Vangja without transfer",
            "status": "available",
            "reason": "short target series only; independent parameters; no transfer",
        },
        {
            "name": "vangja_oracle",
            "label": "Full-history reference",
            "status": "available",
            "reason": "target-only model on all available pre-origin target history",
        },
    ]


def _save_target_cell(
    cell_dir: Path,
    model,
    *,
    arm: str,
    code: str,
    origin: str,
    design_hashes_value: dict[str, str],
    target_transform: str = "none",
) -> dict[str, Any]:
    cell_dir.mkdir(parents=True, exist_ok=True)
    payload = target_model_payload(
        model,
        arm=arm,
        code=code,
        origin=origin,
        design_hashes_value=design_hashes_value,
        target_transform=target_transform,
    )
    save_json(cell_dir / f"target_{arm}.json", payload)
    return payload


def _origin_fingerprint(
    spec: DatasetSpec,
    hashes: dict[str, str],
    target_transform: str,
    seed: int,
    origin_label: str,
    horizon_cases: list[tuple[str, int]],
) -> dict[str, Any]:
    return {
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "origin": origin_label,
        "design_hashes": dict(hashes),
        "target_transform": target_transform,
        "seed": int(seed),
        "context_years": spec.extra.get("context_years"),
        "train_days": spec_train_days(spec),
        "horizons": [{"key": str(k), "steps": int(s)} for k, s in horizon_cases],
    }


def _unit_fingerprint(
    spec: DatasetSpec,
    hashes: dict[str, str],
    target_transform: str,
    seed: int,
    origin_label: str,
    unit: str,
    train_frame: pd.DataFrame,
    horizon_cases: list[tuple[str, int]],
) -> dict[str, Any]:
    return {
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "origin": origin_label,
        "unit": unit,
        "design_hashes": dict(hashes),
        "target_transform": target_transform,
        "seed": int(seed),
        "context_years": spec.extra.get("context_years"),
        "target_train_sha256": frame_digest(train_frame),
        "horizons": [{"key": str(k), "steps": int(s)} for k, s in horizon_cases],
    }


def _context_fingerprint(
    spec: DatasetSpec,
    hashes: dict[str, str],
    seed: int,
    origin_label: str,
    unit: str,
    context_frame: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "origin": origin_label,
        "unit": unit,
        "design_hashes": dict(hashes),
        "seed": int(seed),
        "context_years": spec.extra.get("context_years"),
        "context_sha256": frame_digest(context_frame),
        "context_n": int(len(context_frame)),
    }


def _target_arm_fingerprint(
    unit_fp: dict[str, Any],
    *,
    arm: str,
    context_fp: dict[str, Any],
    context_trace_sha: str,
) -> dict[str, Any]:
    return {
        **unit_fp,
        "arm": arm,
        "include_context_group": _arm_includes_context_group(arm),
        "use_transfer": _arm_uses_transfer(arm),
        "context_sha256": context_fp.get("context_sha256"),
        "context_trace_sha256": context_trace_sha,
    }


def _shared_target_arm_fingerprint(
    spec: DatasetSpec,
    hashes: dict[str, str],
    target_transform: str,
    seed: int,
    origin_label: str,
    context_fp: dict[str, Any],
    context_trace_sha: str,
    panel_train: pd.DataFrame,
    arm: str,
) -> dict[str, Any]:
    return {
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "origin": origin_label,
        "design_hashes": dict(hashes),
        "target_transform": target_transform,
        "seed": int(seed),
        "context_years": spec.extra.get("context_years"),
        "arm": arm,
        "include_context_group": _arm_includes_context_group(arm),
        "use_transfer": _arm_uses_transfer(arm),
        "context_sha256": context_fp.get("context_sha256"),
        "context_trace_sha256": context_trace_sha,
        "panel_train_sha256": frame_digest(panel_train),
    }


def _output_path(out_dir: Path, value: str | Path) -> tuple[str, Path]:
    path = Path(value)
    try:
        rel = path.resolve().relative_to(out_dir.resolve()).as_posix()
    except ValueError:
        rel = str(path)
        return rel, path
    return rel, out_dir / rel


def _resolve_output_path(out_dir: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else out_dir / path


def _model_context_metadata(model) -> dict[str, Any]:
    return {
        "groups": {str(k): str(v) for k, v in getattr(model, "groups_", {}).items()},
        "n_groups": int(getattr(model, "n_groups", 1)),
        "y_scale_params": json_safe(getattr(model, "y_scale_params", {})),
        "t_scale_params": json_safe(getattr(model, "t_scale_params", {})),
        "component_state": model_component_state(model),
    }


def _obs_for_horizon(full_target: pd.DataFrame, origin: pd.Timestamp, steps: int, freq: str) -> pd.DataFrame:
    dates = pd.date_range(origin, periods=int(steps), freq=freq)
    if len(dates) == 0:
        return full_target.iloc[0:0].copy()
    end = dates[-1]
    return full_target[(full_target["ds"] >= origin) & (full_target["ds"] <= end)].copy().sort_values("ds").reset_index(drop=True)


FORECAST_COLUMNS = ["origin", "horizon", "series", "method", "ds", "y_actual", "yhat", "fallback"]


def _context_checkpoint_payload(
    *,
    out_dir: Path,
    origin_label: str,
    unit: str,
    fingerprint: dict[str, Any],
    status: str,
    cell_dir: Path,
    context_frame: pd.DataFrame | None = None,
    model=None,
    ctx_result=None,
    params_summary: dict[str, Any] | None = None,
    trace_info: dict[str, Any] | None = None,
    shared_context: bool = False,
    reason: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": SCHEMA_CONTEXT,
        "status": status,
        "fingerprint": fingerprint,
        "origin": origin_label,
        "unit": unit,
        "shared_context": bool(shared_context),
    }
    if status != "ok":
        payload["reason"] = reason
        return payload
    assert model is not None and ctx_result is not None and context_frame is not None and trace_info is not None
    trace_path = Path(trace_info["path"])
    try:
        trace_rel = trace_path.resolve().relative_to(out_dir.resolve()).as_posix()
    except ValueError:
        trace_rel = str(trace_path)
    if params_summary is None:
        params_summary = trace_summary(model)
    payload.update(
        {
            "context_n": int(len(context_frame)),
            "attempts": ctx_result.attempts,
            "diagnostics_ok": ctx_result.diagnostics_ok,
            "diagnostics_reason": ctx_result.diagnostics_reason,
            "trace_file": trace_rel,
            "trace": trace_info,
            "params_summary": params_summary,
            "fit_info": model.fit_info,
            **_model_context_metadata(model),
        }
    )
    return payload


def _context_cell_payload(context_payload: dict[str, Any], unit: str) -> dict[str, Any]:
    out = {
        "origin": context_payload.get("origin"),
        "unit": unit,
        "context_n": context_payload.get("context_n"),
        "attempts": context_payload.get("attempts"),
        "diagnostics_ok": context_payload.get("diagnostics_ok"),
        "diagnostics_reason": context_payload.get("diagnostics_reason"),
        "trace": context_payload.get("trace"),
        "params_summary": context_payload.get("params_summary"),
        "fit_info": context_payload.get("fit_info"),
        "component_state": context_payload.get("component_state"),
    }
    if context_payload.get("shared_context"):
        out["shared_context"] = True
    return out


def _load_context_checkpoint(
    path: Path,
    expected_fp: dict[str, Any],
    out_dir: Path,
    context_frame: pd.DataFrame,
    template,
    code: str,
) -> dict[str, Any] | None:
    payload = read_json(path)
    if not payload or payload.get("schema") != SCHEMA_CONTEXT:
        return None
    if payload.get("fingerprint") != expected_fp:
        return None
    status = payload.get("status")
    if status == "failed":
        return {"status": "failed", "reason": str(payload.get("reason", ""))}
    if status != "ok":
        return None
    trace_info = payload.get("trace") if isinstance(payload.get("trace"), dict) else {}
    trace_value = payload.get("trace_file")
    if not trace_value:
        return None
    trace_path = _resolve_output_path(out_dir, trace_value)
    if not trace_path.is_file():
        return None
    if trace_info.get("sha256") and sha256_file(trace_path) != str(trace_info["sha256"]):
        return None
    try:
        trace = load_trace_npz(trace_path)
        model = restore_context_model(template, code, context_frame, trace, payload)
    except Exception:
        return None
    return {
        "status": "ok",
        "model": model,
        "payload": payload,
        "params_summary": payload.get("params_summary", {}),
        "trace_info": trace_info,
    }


def _target_checkpoint_payload(
    *,
    fingerprint: dict[str, Any],
    status: str,
    model_payload: dict[str, Any] | None = None,
    fit_seconds: float | None = None,
    reason: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": SCHEMA_TARGET,
        "status": status,
        "fingerprint": fingerprint,
        "fit_seconds": fit_seconds,
    }
    if status == "ok":
        payload["model"] = model_payload
    else:
        payload["reason"] = reason
    return payload


def _load_target_checkpoint(
    path: Path,
    expected_fp: dict[str, Any],
    template,
    *,
    code: str,
    train_frame: pd.DataFrame,
    origin: pd.Timestamp,
    target_transform: str,
) -> dict[str, Any] | None:
    payload = read_json(path)
    if not payload or payload.get("schema") != SCHEMA_TARGET:
        return None
    if payload.get("fingerprint") != expected_fp:
        return None
    status = payload.get("status")
    if status == "failed":
        return {
            "status": "failed",
            "reason": str(payload.get("reason", "")),
            "fit_seconds": payload.get("fit_seconds"),
        }
    if status != "ok":
        return None
    model_payload = payload.get("model")
    if not isinstance(model_payload, dict):
        return None
    try:
        model = restore_target_model(template, code, train_frame, origin, model_payload, target_transform)
    except Exception:
        return None
    return {
        "status": "ok",
        "model": model,
        "model_payload": model_payload,
        "fit_seconds": payload.get("fit_seconds"),
    }


def _cell_file_hashes(out_dir: Path, cell_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not cell_dir.is_dir():
        return out
    for path in sorted(cell_dir.rglob("*")):
        if not path.is_file():
            continue
        try:
            rel = path.resolve().relative_to(out_dir.resolve()).as_posix()
        except ValueError:
            rel = str(path)
        out[rel] = sha256_file(path)
    return out


def _save_unit_checkpoint(
    *,
    out_dir: Path,
    unit_ckpt_dir: Path,
    unit_fp: dict[str, Any],
    status: str,
    origin_label: str,
    unit: str,
    metric_rows: list[dict[str, Any]],
    failure_rows: list[dict[str, Any]],
    forecast_frames: list[pd.DataFrame],
    summary_fragment: dict[str, Any],
    cell_dir: Path,
    reason: str = "",
) -> dict[str, Any]:
    unit_ckpt_dir.mkdir(parents=True, exist_ok=True)
    forecast_file = unit_ckpt_dir / "forecasts.csv.gz"
    if forecast_frames:
        fc_df = pd.concat(forecast_frames, ignore_index=True)
    else:
        fc_df = pd.DataFrame(columns=FORECAST_COLUMNS)
    write_csv_atomic(fc_df, forecast_file, compression="gzip")
    try:
        forecast_rel = forecast_file.resolve().relative_to(out_dir.resolve()).as_posix()
    except ValueError:
        forecast_rel = str(forecast_file)
    payload = {
        "schema": SCHEMA_UNIT,
        "status": status,
        "fingerprint": unit_fp,
        "origin": origin_label,
        "unit": unit,
        "metric_rows": json_safe(metric_rows),
        "failure_rows": json_safe(failure_rows),
        "summary": json_safe(summary_fragment),
        "forecast_file": forecast_rel,
        "forecast_sha256": sha256_file(forecast_file),
        "cell_files": _cell_file_hashes(out_dir, cell_dir),
        "completed_at": utc_now(),
    }
    if reason:
        payload["reason"] = reason
    save_json(unit_ckpt_dir / "unit.json", payload)
    return payload


def _load_unit_checkpoint(
    path: Path,
    expected_fp: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any] | None:
    payload = read_json(path)
    if not payload or payload.get("schema") != SCHEMA_UNIT:
        return None
    if payload.get("fingerprint") != expected_fp:
        return None
    if payload.get("status") not in {"done", "failed"}:
        return None
    forecast_value = payload.get("forecast_file")
    if forecast_value:
        forecast_path = _resolve_output_path(out_dir, forecast_value)
        if not forecast_path.is_file():
            return None
        if payload.get("forecast_sha256") and sha256_file(forecast_path) != str(payload["forecast_sha256"]):
            return None
    for rel, expected in (payload.get("cell_files") or {}).items():
        cell_path = _resolve_output_path(out_dir, rel)
        if not cell_path.is_file() or sha256_file(cell_path) != str(expected):
            return None
    return payload


def _read_unit_forecasts(payload: dict[str, Any], out_dir: Path) -> pd.DataFrame | None:
    value = payload.get("forecast_file")
    if not value:
        return None
    path = _resolve_output_path(out_dir, value)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _valid_origin_checkpoint(
    path: Path,
    expected_fp: dict[str, Any],
    *,
    root_path: Path,
    metrics_path: Path,
    failures_path: Path,
) -> dict[str, Any] | None:
    payload = read_json(path)
    if not payload or payload.get("schema") != SCHEMA_ORIGIN:
        return None
    if payload.get("fingerprint") != expected_fp:
        return None
    if not metrics_path.is_file() or not failures_path.is_file():
        return None
    if not verify_source_files(root_path, payload.get("source_files", {})):
        return None
    return payload


def _merge_unit_summary(origin_summary: dict[str, Any], payload: dict[str, Any]) -> None:
    summary = payload.get("summary") or {}
    for key in ("context_fits", "arm_fits", "context_fit_failures"):
        block = summary.get(key)
        if isinstance(block, dict) and block:
            origin_summary.setdefault(key, {}).update(block)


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
    checkpoint_dir: Path,
    seed: int,
    hashes: dict[str, str],
    target_transform: str = "none",
    resume: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[pd.DataFrame], dict[str, Any], list[dict[str, Any]]]:
    origin_label = origin_ts.strftime("%Y-%m-%d")
    cutoff = origin_ts - pd.Timedelta(days=1)
    train_start = origin_ts - pd.Timedelta(days=spec_train_days(spec))
    min_train = min_train_obs(spec)
    min_ctx = min_context_obs(spec)
    seasonal_period = int(spec.extra.get("seasonal_period", 7 if spec.freq_alias == "D" else 52))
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
    allowed_units = None
    universe_fn = getattr(adapter, "eligible_units_for_origin", None)
    if callable(universe_fn):
        allowed_units = set(universe_fn(origin_ts))
    for code in sorted(all_targets):
        if allowed_units is not None and code not in allowed_units:
            origin_summary["units_skipped"][code] = "not_in_origin_universe"
            availability_rows.append({"dataset_id": spec.dataset_id, "origin": origin_label, "series": code, "decision": "excluded", "reason": "not in origin universe"})
            continue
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
            min_obs = min_horizon_obs(spec, steps)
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
    out_dir = cells_dir.parent
    shared_ckpt_dir = checkpoint_dir / origin_label / "_shared"
    shared_ckpt_dir.mkdir(parents=True, exist_ok=True)
    shared_context_path = shared_ckpt_dir / "context.json"
    first_cell = cells_dir / origin_label / first_code
    first_cell.mkdir(parents=True, exist_ok=True)
    try:
        context_frame = adapter.load_context(first_code, origin_ts)
        if len(context_frame) < min_ctx:
            raise CommandError(f"context_n={len(context_frame)} (<{min_ctx})")
    except Exception as exc:  # noqa: BLE001
        reason = f"context_load_error: {type(exc).__name__}: {exc}"
        save_json(
            shared_context_path,
            _context_checkpoint_payload(
                out_dir=out_dir,
                origin_label=origin_label,
                unit=first_code,
                fingerprint={"shared_context": True, "origin": origin_label},
                status="failed",
                cell_dir=first_cell,
                shared_context=True,
                reason=reason,
            ),
        )
        for code in unit_data:
            failure_rows.append({"origin": origin_label, "series": code, "stage": "context_fit", "method": "", "horizon": "", "reason": reason})
            origin_summary.setdefault("context_fit_failures", {})[code] = reason
        return metric_rows, failure_rows, forecast_frames, origin_summary, availability_rows

    ctx_fp = {
        **_context_fingerprint(spec, hashes, seed, origin_label, first_code, context_frame),
        "shared_context": True,
    }
    loaded_ctx = _load_context_checkpoint(
        shared_context_path, ctx_fp, out_dir, context_frame, context_template, first_code
    ) if resume else None
    ctx_payload: dict[str, Any] | None = None
    ctx_model = None
    ctx_params_summary: dict[str, Any] | None = None
    ctx_trace_info: dict[str, Any] | None = None
    ctx_attempts: list[dict[str, Any]] = []
    ctx_diag_ok = False
    ctx_diag_reason = ""
    if loaded_ctx is not None and loaded_ctx.get("status") == "failed":
        reason = str(loaded_ctx.get("reason", "shared context fit failed"))
        for code in unit_data:
            failure_rows.append({"origin": origin_label, "series": code, "stage": "context_fit", "method": "", "horizon": "", "reason": reason})
            origin_summary.setdefault("context_fit_failures", {})[code] = reason
        return metric_rows, failure_rows, forecast_frames, origin_summary, availability_rows
    if loaded_ctx is not None and loaded_ctx.get("status") == "ok":
        ctx_model = loaded_ctx["model"]
        ctx_payload = loaded_ctx["payload"]
        ctx_params_summary = loaded_ctx.get("params_summary", {})
        ctx_trace_info = loaded_ctx.get("trace_info", {})
        ctx_attempts = list(ctx_payload.get("attempts") or [])
        ctx_diag_ok = bool(ctx_payload.get("diagnostics_ok"))
        ctx_diag_reason = str(ctx_payload.get("diagnostics_reason", ""))
        print(f"[run] {spec.dataset_id}: resuming shared context checkpoint for {origin_label}", flush=True)
    else:
        try:
            ctx_result = fit_context_model(context_template, context_frame, seed=seed)
            ctx_model = ctx_result.model
            ctx_params_summary = trace_summary(ctx_model)
            ctx_trace_info = save_trace_npz(ctx_model, first_cell / "context_trace_posterior.npz")
            ctx_attempts = list(ctx_result.attempts)
            ctx_diag_ok = bool(ctx_result.diagnostics_ok)
            ctx_diag_reason = str(ctx_result.diagnostics_reason)
            ctx_payload = _context_checkpoint_payload(
                out_dir=out_dir,
                origin_label=origin_label,
                unit=first_code,
                fingerprint=ctx_fp,
                status="ok",
                cell_dir=first_cell,
                context_frame=context_frame,
                model=ctx_model,
                ctx_result=ctx_result,
                params_summary=ctx_params_summary,
                trace_info=ctx_trace_info,
                shared_context=True,
            )
            save_json(shared_context_path, ctx_payload)
        except Exception as exc:  # noqa: BLE001
            reason = f"context_fit_error: {type(exc).__name__}: {exc}"
            save_json(
                shared_context_path,
                _context_checkpoint_payload(
                    out_dir=out_dir,
                    origin_label=origin_label,
                    unit=first_code,
                    fingerprint=ctx_fp,
                    status="failed",
                    cell_dir=first_cell,
                    shared_context=True,
                    reason=reason,
                ),
            )
            for code in unit_data:
                failure_rows.append({"origin": origin_label, "series": code, "stage": "context_fit", "method": "", "horizon": "", "reason": reason})
                origin_summary.setdefault("context_fit_failures", {})[code] = reason
            return metric_rows, failure_rows, forecast_frames, origin_summary, availability_rows
    assert ctx_model is not None and ctx_payload is not None and ctx_trace_info is not None
    # Save the shared context trace once and copy it into every cell so the
    # audit/methodology artifact layout stays identical to local-context datasets.
    first_trace = first_cell / "context_trace_posterior.npz"
    if not first_trace.is_file():
        # A resumed checkpoint's trace path should be the first cell; fail closed
        # by falling back to a fresh fit is handled by validation above.
        raise CommandError(f"shared context trace checkpoint missing: {first_trace}")
    for code in unit_data:
        cell_dir = cells_dir / origin_label / code
        cell_dir.mkdir(parents=True, exist_ok=True)
        target_trace = cell_dir / "context_trace_posterior.npz"
        if not target_trace.is_file() or sha256_file(target_trace) != sha256_file(first_trace):
            copy_file_atomic(first_trace, target_trace)
        save_json(cell_dir / "context_fit.json", _context_cell_payload(ctx_payload, code))
        origin_summary["context_fits"][code] = {
            "diagnostics_ok": ctx_diag_ok,
            "diagnostics_reason": ctx_diag_reason,
            "n_context": int(len(context_frame)),
            "n_attempts": len(ctx_attempts),
            "shared_context": True,
        }
    panel_train = pd.concat(
        [transform_target_frame(train, target_transform).assign(series=code) for code, (_f, train, _h) in unit_data.items()],
        ignore_index=True,
    )
    panel_train = panel_train.sort_values(["series", "ds"]).reset_index(drop=True)
    ctx_for_fit = _context_frame_for_target(context_frame, target_transform)
    arm_models: dict[str, Any] = {}
    shared_context_trace_sha = sha256_file(first_trace)

    def fit_arm(name: str, builder, *, arm_data: pd.DataFrame | None = None) -> None:
        if arms_by_name.get(name, {}).get("status") != "available":
            return
        arm_data = panel_train if arm_data is None else arm_data
        arm_fp = _shared_target_arm_fingerprint(
            spec,
            hashes,
            target_transform,
            seed,
            origin_label,
            ctx_fp,
            shared_context_trace_sha,
            arm_data,
            name,
        )
        arm_ckpt_path = shared_ckpt_dir / f"target_{name}.json"
        loaded_arm = None
        if resume:
            arm_template = _arm_template(target_template, name)
            loaded_arm = _load_target_checkpoint(
                arm_ckpt_path,
                arm_fp,
                arm_template,
                code=first_code,
                train_frame=arm_data,
                origin=origin_ts,
                target_transform=target_transform,
            )
        if loaded_arm is not None:
            if loaded_arm.get("status") == "failed":
                reason = str(loaded_arm.get("reason", "target arm failed"))
                origin_summary["arm_fits"][name] = {"status": "failed", "reason": reason}
                for code in unit_data:
                    failure_rows.append({"origin": origin_label, "series": code, "stage": "target_fit", "method": name, "horizon": "", "reason": reason})
                release_fit_memory()
                return
            model = loaded_arm["model"]
            arm_models[name] = model
            model_payload = loaded_arm.get("model_payload") or target_model_payload(
                model,
                arm=name,
                code=first_code,
                origin=origin_label,
                design_hashes_value=hashes,
                target_transform=target_transform,
            )
            for code in unit_data:
                cell_dir = cells_dir / origin_label / code
                cell_dir.mkdir(parents=True, exist_ok=True)
                save_json(cell_dir / f"target_{name}.json", {**model_payload, "unit": code})
            origin_summary["arm_fits"][name] = {
                "status": "ok",
                "resumed": True,
                "seconds": loaded_arm.get("fit_seconds"),
            }
            print(f"[run] {spec.dataset_id}: resuming shared target arm {name} for {origin_label}", flush=True)
            release_fit_memory()
            return
        arm_start = time.perf_counter()
        try:
            model = builder()
            arm_models[name] = model
            first_payload = None
            for code in unit_data:
                cell_dir = cells_dir / origin_label / code
                payload = _save_target_cell(
                    cell_dir,
                    model,
                    arm=name,
                    code=code,
                    origin=origin_label,
                    design_hashes_value=hashes,
                    target_transform=target_transform,
                )
                if first_payload is None:
                    first_payload = payload
            save_json(
                arm_ckpt_path,
                _target_checkpoint_payload(
                    fingerprint=arm_fp,
                    status="ok",
                    model_payload=first_payload,
                    fit_seconds=time.perf_counter() - arm_start,
                ),
            )
            origin_summary["arm_fits"][name] = {
                "status": "ok",
                "seconds": time.perf_counter() - arm_start,
            }
        except Exception as exc:  # noqa: BLE001
            reason = f"{type(exc).__name__}: {exc}"
            save_json(
                arm_ckpt_path,
                _target_checkpoint_payload(
                    fingerprint=arm_fp,
                    status="failed",
                    fit_seconds=time.perf_counter() - arm_start,
                    reason=reason,
                ),
            )
            origin_summary["arm_fits"][name] = {"status": "failed", "reason": reason}
            for code in unit_data:
                failure_rows.append({"origin": origin_label, "series": code, "stage": "target_fit", "method": name, "horizon": "", "reason": reason})
        release_fit_memory()

    fit_arm(
        "vangja_transfer",
        lambda: fit_target_map(
            target_template,
            panel_train,
            context_model=ctx_model,
            context_frame=ctx_for_fit,
            include_context_group=True,
            use_transfer=True,
            seed=seed,
        ),
    )
    fit_arm(
        "vangja_transfer_only",
        lambda: fit_target_map(
            force_individual_pooling(clone_model(target_template)),
            panel_train,
            context_model=ctx_model,
            include_context_group=False,
            use_transfer=True,
            seed=seed,
        ),
    )
    fit_arm(
        "vangja_notransfer",
        lambda: fit_target_map(
            strip_transfer(target_template),
            panel_train,
            context_model=ctx_model,
            context_frame=ctx_for_fit,
            include_context_group=True,
            use_transfer=False,
            seed=seed,
        ),
    )
    fit_arm(
        "vangja_target_only",
        lambda: fit_target_map(
            force_individual_pooling(strip_transfer(target_template)),
            panel_train,
            context_model=ctx_model,
            include_context_group=False,
            use_transfer=False,
            seed=seed,
        ),
    )
    if arms_by_name.get("vangja_oracle", {}).get("status") == "available":
        oracle_panel = pd.concat(
            [
                transform_target_frame(full[full["ds"] <= cutoff].copy(), target_transform).assign(series=code)
                for code, (full, _t, _h) in unit_data.items()
            ],
            ignore_index=True,
        ).sort_values(["series", "ds"]).reset_index(drop=True)
        fit_arm(
            "vangja_oracle",
            lambda: fit_target_map(
                strip_transfer(target_template),
                oracle_panel,
                context_model=ctx_model,
                include_context_group=False,
                use_transfer=False,
                seed=seed,
            ),
            arm_data=oracle_panel,
        )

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
        seasonal_period = int(spec.extra.get("seasonal_period", 7 if spec.freq_alias == "D" else 52))

        for origin_ts, horizon_cases in origin_plan:
            origin_label = origin_ts.strftime("%Y-%m-%d")
            checkpoint_path = checkpoint_dir / f"{origin_label}.json"
            metrics_path = metrics_dir / f"metrics_{origin_label}.csv"
            failure_path = metrics_dir / f"failures_{origin_label}.csv"
            forecasts_path = forecasts_dir / f"forecasts_{origin_label}.csv.gz"
            origin_fp = _origin_fingerprint(
                spec, hashes, target_transform, seed, origin_label, horizon_cases
            )
            origin_ckpt_payload = (
                _valid_origin_checkpoint(
                    checkpoint_path,
                    origin_fp,
                    root_path=root_path,
                    metrics_path=metrics_path,
                    failures_path=failure_path,
                )
                if resume
                else None
            )
            if origin_ckpt_payload is not None:
                print(f"[run] {spec.dataset_id}: resuming from existing origin checkpoint {origin_label}", flush=True)
                origin_df = pd.read_csv(metrics_path)
                all_metric_rows.extend(origin_df.to_dict(orient="records"))
                # Preserve saved per-origin failures and availability on resume;
                # do not overwrite them with empty rows.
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
                    origin_summaries[origin_label] = origin_ckpt_payload.get("summary", {})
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
                    checkpoint_dir=checkpoint_dir,
                    seed=seed,
                    hashes=hashes,
                    target_transform=target_transform,
                    resume=resume,
                )
                origin_metric_rows.extend(s_metrics)
                origin_failure_rows.extend(s_failures)
                origin_forecast_frames.extend(s_forecasts)
                origin_summary.update(s_summary)
                availability_rows.extend(s_avail)
            local_allowed_units = None
            universe_fn_local = getattr(adapter, "eligible_units_for_origin", None)
            if callable(universe_fn_local):
                local_allowed_units = set(universe_fn_local(origin_ts))
            for u_idx, code in enumerate(sorted(all_targets), start=1) if not shared_context else []:
                if local_allowed_units is not None and code not in local_allowed_units:
                    origin_summary["units_skipped"][code] = "not_in_origin_universe"
                    availability_rows.append({"dataset_id": spec.dataset_id, "origin": origin_label, "series": code, "decision": "excluded", "reason": "not in origin universe"})
                    continue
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
                    min_obs = min_horizon_obs(spec, steps)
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
                unit_fp = _unit_fingerprint(
                    spec,
                    hashes,
                    target_transform,
                    seed,
                    origin_label,
                    code,
                    train_frame,
                    horizon_cases,
                )
                unit_ckpt_dir = checkpoint_dir / origin_label / code
                unit_ckpt_dir.mkdir(parents=True, exist_ok=True)
                cell_dir = cells_dir / origin_label / code
                if resume:
                    loaded_unit = _load_unit_checkpoint(unit_ckpt_dir / "unit.json", unit_fp, out_dir)
                    if loaded_unit is not None:
                        print(f"[run] {origin_label} [{u_idx}/{len(all_targets)}] {code}: resuming unit checkpoint", flush=True)
                        _merge_unit_summary(origin_summary, loaded_unit)
                        origin_failure_rows.extend(loaded_unit.get("failure_rows") or [])
                        if loaded_unit.get("status") == "done":
                            origin_metric_rows.extend(loaded_unit.get("metric_rows") or [])
                            unit_fc = _read_unit_forecasts(loaded_unit, out_dir)
                            if unit_fc is not None and len(unit_fc) > 0:
                                origin_forecast_frames.append(unit_fc)
                        continue
                print(f"[run] {origin_label} [{u_idx}/{len(all_targets)}] {code} train_n={len(train_frame)}", flush=True)
                unit_metric_rows: list[dict[str, Any]] = []
                unit_failure_rows: list[dict[str, Any]] = []
                unit_forecast_frames: list[pd.DataFrame] = []
                context_frame = None
                ctx_model = None
                ctx_payload = None
                ctx_fp = None
                ctx_trace_sha = None
                context_failed_reason: str | None = None
                try:
                    context_frame = adapter.load_context(code, origin_ts)
                    if len(context_frame) < min_context_obs(spec):
                        raise CommandError(f"context_n={len(context_frame)} (<{min_context_obs(spec)})")
                except Exception as exc:  # noqa: BLE001
                    context_failed_reason = f"context_fit_error: {type(exc).__name__}: {exc}"
                if context_failed_reason is None and context_frame is not None:
                    ctx_fp = _context_fingerprint(spec, hashes, seed, origin_label, code, context_frame)
                    loaded_ctx = (
                        _load_context_checkpoint(
                            unit_ckpt_dir / "context.json",
                            ctx_fp,
                            out_dir,
                            context_frame,
                            context_template,
                            code,
                        )
                        if resume
                        else None
                    )
                    if loaded_ctx is not None and loaded_ctx.get("status") == "failed":
                        context_failed_reason = str(loaded_ctx.get("reason", "context fit failed"))
                    elif loaded_ctx is not None and loaded_ctx.get("status") == "ok":
                        ctx_model = loaded_ctx["model"]
                        ctx_payload = loaded_ctx["payload"]
                        ctx_trace_sha = str((loaded_ctx.get("trace_info") or {}).get("sha256") or "")
                        cell_dir.mkdir(parents=True, exist_ok=True)
                        save_json(cell_dir / "context_fit.json", _context_cell_payload(ctx_payload, code))
                        trace_path = _resolve_output_path(out_dir, ctx_payload.get("trace_file", ""))
                        cell_trace_path = cell_dir / "context_trace_posterior.npz"
                        if trace_path.resolve() != cell_trace_path.resolve():
                            copy_file_atomic(trace_path, cell_trace_path)
                        origin_summary["context_fits"][code] = {
                            "diagnostics_ok": bool(ctx_payload.get("diagnostics_ok")),
                            "diagnostics_reason": str(ctx_payload.get("diagnostics_reason", "")),
                            "n_context": int(ctx_payload.get("context_n", len(context_frame))),
                            "n_attempts": len(ctx_payload.get("attempts") or []),
                            "resumed": True,
                        }
                        print(f"[run] {origin_label} {code}: resuming context checkpoint", flush=True)
                    else:
                        try:
                            ctx_result = fit_context_model(context_template, context_frame, seed=seed)
                            ctx_model = ctx_result.model
                            cell_dir.mkdir(parents=True, exist_ok=True)
                            params_summary = trace_summary(ctx_model)
                            trace_info = save_trace_npz(ctx_model, cell_dir / "context_trace_posterior.npz")
                            ctx_payload = _context_checkpoint_payload(
                                out_dir=out_dir,
                                origin_label=origin_label,
                                unit=code,
                                fingerprint=ctx_fp,
                                status="ok",
                                cell_dir=cell_dir,
                                context_frame=context_frame,
                                model=ctx_model,
                                ctx_result=ctx_result,
                                params_summary=params_summary,
                                trace_info=trace_info,
                            )
                            save_json(cell_dir / "context_fit.json", _context_cell_payload(ctx_payload, code))
                            save_json(unit_ckpt_dir / "context.json", ctx_payload)
                            ctx_trace_sha = str(trace_info.get("sha256", ""))
                            origin_summary["context_fits"][code] = {
                                "diagnostics_ok": ctx_result.diagnostics_ok,
                                "diagnostics_reason": ctx_result.diagnostics_reason,
                                "n_context": int(len(context_frame)),
                                "n_attempts": len(ctx_result.attempts),
                            }
                        except Exception as exc:  # noqa: BLE001
                            context_failed_reason = f"context_fit_error: {type(exc).__name__}: {exc}"
                if context_failed_reason is not None:
                    reason = context_failed_reason
                    unit_failure_rows.append(
                        {"origin": origin_label, "series": code, "stage": "context_fit", "method": "", "horizon": "", "reason": reason}
                    )
                    origin_summary.setdefault("context_fit_failures", {})[code] = reason
                    if ctx_fp is not None and context_frame is not None:
                        save_json(
                            unit_ckpt_dir / "context.json",
                            _context_checkpoint_payload(
                                out_dir=out_dir,
                                origin_label=origin_label,
                                unit=code,
                                fingerprint=ctx_fp,
                                status="failed",
                                cell_dir=cell_dir,
                                reason=reason,
                            ),
                        )
                    summary_fragment = {
                        "context_fits": {},
                        "context_fit_failures": {code: reason},
                        "arm_fits": {},
                    }
                    if cell_dir.is_dir():
                        cell_dir.mkdir(parents=True, exist_ok=True)
                    _save_unit_checkpoint(
                        out_dir=out_dir,
                        unit_ckpt_dir=unit_ckpt_dir,
                        unit_fp=unit_fp,
                        status="failed",
                        origin_label=origin_label,
                        unit=code,
                        metric_rows=[],
                        failure_rows=unit_failure_rows,
                        forecast_frames=[],
                        summary_fragment=summary_fragment,
                        cell_dir=cell_dir,
                        reason=reason,
                    )
                    origin_failure_rows.extend(unit_failure_rows)
                    release_fit_memory()
                    maybe_restart_for_memory()
                    continue
                assert context_frame is not None and ctx_model is not None and ctx_payload is not None and ctx_fp is not None
                train_for_fit = transform_target_frame(train_frame, target_transform)
                train_for_fit["series"] = code
                ctx_for_fit = _context_frame_for_target(context_frame, target_transform)
                target_arm_models: dict[str, Any] = {}

                def _try_fit_arm(arm_name: str, builder):
                    if arms_by_name.get(arm_name, {}).get("status") != "available":
                        return
                    arm_fp = _target_arm_fingerprint(
                        unit_fp,
                        arm=arm_name,
                        context_fp=ctx_fp,
                        context_trace_sha=ctx_trace_sha or "",
                    )
                    arm_ckpt_path = unit_ckpt_dir / f"target_{arm_name}.json"
                    if resume:
                        loaded_arm = _load_target_checkpoint(
                            arm_ckpt_path,
                            arm_fp,
                            _arm_template(target_template, arm_name),
                            code=code,
                            train_frame=train_frame,
                            origin=origin_ts,
                            target_transform=target_transform,
                        )
                        if loaded_arm is not None:
                            if loaded_arm.get("status") == "failed":
                                reason = str(loaded_arm.get("reason", "target fit failed"))
                                origin_summary["arm_fits"].setdefault(code, {})[arm_name] = {
                                    "status": "failed",
                                    "reason": reason,
                                    "resumed": True,
                                }
                                unit_failure_rows.append(
                                    {"origin": origin_label, "series": code, "stage": "target_fit", "method": arm_name, "horizon": "", "reason": reason}
                                )
                                return
                            model = loaded_arm["model"]
                            target_arm_models[arm_name] = model
                            model_payload = loaded_arm.get("model_payload") or target_model_payload(
                                model,
                                arm=arm_name,
                                code=code,
                                origin=origin_label,
                                design_hashes_value=hashes,
                                target_transform=target_transform,
                            )
                            save_json(cell_dir / f"target_{arm_name}.json", model_payload)
                            origin_summary["arm_fits"].setdefault(code, {})[arm_name] = {
                                "status": "ok",
                                "resumed": True,
                                "seconds": loaded_arm.get("fit_seconds"),
                            }
                            print(f"[run] {origin_label} {code}: resuming target arm {arm_name}", flush=True)
                            return
                    arm_start = time.perf_counter()
                    try:
                        model = builder()
                        target_arm_models[arm_name] = model
                        model_payload = _save_target_cell(
                            cell_dir,
                            model,
                            arm=arm_name,
                            code=code,
                            origin=origin_label,
                            design_hashes_value=hashes,
                            target_transform=target_transform,
                        )
                        save_json(
                            arm_ckpt_path,
                            _target_checkpoint_payload(
                                fingerprint=arm_fp,
                                status="ok",
                                model_payload=model_payload,
                                fit_seconds=time.perf_counter() - arm_start,
                            ),
                        )
                        origin_summary["arm_fits"].setdefault(code, {})[arm_name] = {
                            "status": "ok",
                            "seconds": time.perf_counter() - arm_start,
                        }
                    except Exception as exc:  # noqa: BLE001
                        reason = f"{type(exc).__name__}: {exc}"
                        save_json(
                            arm_ckpt_path,
                            _target_checkpoint_payload(
                                fingerprint=arm_fp,
                                status="failed",
                                fit_seconds=time.perf_counter() - arm_start,
                                reason=reason,
                            ),
                        )
                        origin_summary["arm_fits"].setdefault(code, {})[arm_name] = {
                            "status": "failed",
                            "reason": reason,
                        }
                        unit_failure_rows.append(
                            {"origin": origin_label, "series": code, "stage": "target_fit", "method": arm_name, "horizon": "", "reason": reason}
                        )
                    finally:
                        release_fit_memory()

                _try_fit_arm(
                    "vangja_transfer",
                    lambda: fit_target_map(
                        target_template,
                        train_for_fit,
                        context_model=ctx_model,
                        context_frame=ctx_for_fit,
                        include_context_group=True,
                        use_transfer=True,
                        seed=seed,
                    ),
                )
                _try_fit_arm(
                    "vangja_transfer_only",
                    lambda: fit_target_map(
                        force_individual_pooling(clone_model(target_template)),
                        train_for_fit,
                        context_model=ctx_model,
                        include_context_group=False,
                        use_transfer=True,
                        seed=seed,
                    ),
                )
                _try_fit_arm(
                    "vangja_notransfer",
                    lambda: fit_target_map(
                        strip_transfer(target_template),
                        train_for_fit,
                        context_model=ctx_model,
                        context_frame=ctx_for_fit,
                        include_context_group=True,
                        use_transfer=False,
                        seed=seed,
                    ),
                )
                _try_fit_arm(
                    "vangja_target_only",
                    lambda: fit_target_map(
                        force_individual_pooling(strip_transfer(target_template)),
                        train_for_fit,
                        context_model=ctx_model,
                        include_context_group=False,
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
                            include_context_group=False,
                            use_transfer=False,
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
                            unit_metric_rows.append(row)
                            unit_forecast_frames.append(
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
                            unit_failure_rows.append(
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
                        unit_metric_rows.append(row)
                        unit_forecast_frames.append(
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
                            unit_failure_rows.append(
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
                        unit_metric_rows.append(row)
                        unit_forecast_frames.append(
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
                        unit_failure_rows.append(
                            {
                                "origin": origin_label,
                                "series": code,
                                "stage": "baseline_forecast",
                                "method": "seasonal_index_baseline",
                                "horizon": hkey,
                                "reason": f"{type(exc).__name__}: {exc}",
                            }
                        )

                summary_fragment = {
                    "context_fits": {code: origin_summary["context_fits"][code]}
                    if code in origin_summary.get("context_fits", {})
                    else {},
                    "context_fit_failures": {code: origin_summary["context_fit_failures"][code]}
                    if code in origin_summary.get("context_fit_failures", {})
                    else {},
                    "arm_fits": {code: origin_summary["arm_fits"][code]}
                    if code in origin_summary.get("arm_fits", {})
                    else {},
                }
                _save_unit_checkpoint(
                    out_dir=out_dir,
                    unit_ckpt_dir=unit_ckpt_dir,
                    unit_fp=unit_fp,
                    status="done",
                    origin_label=origin_label,
                    unit=code,
                    metric_rows=unit_metric_rows,
                    failure_rows=unit_failure_rows,
                    forecast_frames=unit_forecast_frames,
                    summary_fragment=summary_fragment,
                    cell_dir=cell_dir,
                )
                origin_metric_rows.extend(unit_metric_rows)
                origin_failure_rows.extend(unit_failure_rows)
                origin_forecast_frames.extend(unit_forecast_frames)

                # Free big objects before next unit.
                target_arm_models.clear()
                release_fit_memory()
                maybe_restart_for_memory()

            # Save per-origin metrics/forecasts and checkpoint atomically.
            origin_metrics_df = pd.DataFrame(origin_metric_rows)
            write_csv_atomic(origin_metrics_df, metrics_path)
            if origin_forecast_frames:
                fc_df = pd.concat(origin_forecast_frames, ignore_index=True)
            else:
                fc_df = pd.DataFrame(columns=FORECAST_COLUMNS)
            write_csv_atomic(fc_df, forecasts_path, compression="gzip")
            failures_df_origin = (
                pd.DataFrame(origin_failure_rows)
                if origin_failure_rows
                else pd.DataFrame(columns=["origin", "series", "stage", "method", "horizon", "reason"])
            )
            write_csv_atomic(failures_df_origin, failure_path)
            origin_summary["summary"] = {
                "n_metric_rows": int(len(origin_metrics_df)),
                "n_failures": int(len(origin_failure_rows)),
            }
            checkpoint = {
                "schema": SCHEMA_ORIGIN,
                "fingerprint": origin_fp,
                "origin": origin_label,
                "dataset_id": spec.dataset_id,
                "slug": spec.slug,
                "design_hashes": hashes,
                "target_transform": target_transform,
                "seed": int(seed),
                "context_years": spec.extra.get("context_years"),
                "source_files": source_file_hashes(adapter),
                "completed_at": utc_now(),
                "summary": origin_summary["summary"],
                "metrics_file": metrics_path.name,
                "failures_file": failure_path.name,
                "forecasts_file": forecasts_path.name,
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
            release_fit_memory()
            maybe_restart_for_memory()

        metrics_df = pd.DataFrame(all_metric_rows)
        if metrics_df.empty:
            metrics_df = pd.DataFrame(
                columns=[
                    "series", "origin", "horizon", "config", "n", "mae", "rmse", "mape",
                    "mae_scaled", "persistence_mae_scaled", "rel_mae", "excluded",
                    "target_scale", "fallback", "fallback_reason",
                ]
            )
        write_csv_atomic(metrics_df, out_dir / "metrics.csv")
        failures_df = pd.DataFrame(all_failure_rows)
        if failures_df.empty:
            failures_df = pd.DataFrame(
                columns=["origin", "series", "stage", "method", "horizon", "reason"]
            )
        write_csv_atomic(failures_df, out_dir / "failures.csv")
        availability_df = pd.DataFrame(availability_rows)
        if availability_df.empty:
            availability_df = pd.DataFrame(
                columns=["dataset_id", "origin", "series", "horizon", "decision", "reason"]
            )
        write_csv_atomic(availability_df, out_dir / "availability.csv")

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
                # Direct listing keys for every configured comparator arm.
                for arm in arms_metadata:
                    arm_name = str(arm["name"])
                    hdata[arm_name] = hdata.get("arms", {}).get(arm_name)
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
                    "best_baseline": {"name": None, "median_rel_mae": None},
                    "arms": {},
                    "baselines": {},
                }
                for arm in arms_metadata:
                    hdata[str(arm["name"])] = None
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
            "approved_by": approval.get("approved_by"),
            "note": approval.get("note"),
            "design_hashes": approval.get("design_hashes"),
            "development_only": bool(approval.get("development_only")),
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
            "approval_hash": (
                sha256_file(root_path / "next_loop" / "work" / spec.dataset_id / "approval.json")
                if (root_path / "next_loop" / "work" / spec.dataset_id / "approval.json").is_file()
                else None
            ),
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
                ("vangja_transfer", "Vangja: transfer + hierarchical pooling"),
                ("vangja_transfer_only", "Vangja: transfer only"),
                ("vangja_notransfer", "Hierarchical Vangja without transfer"),
                ("vangja_target_only", "Target-only Vangja without transfer"),
                ("vangja_oracle", "Full-history reference"),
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
    except MemoryRestartRequired as exc:
        print(f"[run] {spec.dataset_id}: memory restart required: {exc}", flush=True)
        raise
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
