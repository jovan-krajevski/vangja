"""Atomic, fingerprint-validated checkpoint helpers for ``/run``.

The run command checkpoints three levels:

* origin completion (``checkpoints/<origin>.json``),
* per-unit context fit and per-arm target MAP fit
  (``checkpoints/<origin>/<unit>/context.json`` and ``target_<arm>.json``),
* per-unit evaluation completion (``.../unit.json`` plus its forecast file).

Every checkpoint stores a fingerprint of the design hashes, seed, origin,
unit, transform and input data slices.  A checkpoint whose fingerprint or
recorded file hash does not match is ignored and recomputed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .model_spec import clone_model
from .runtime import json_safe, save_json
from .target_transform import transform_target_frame
from .workflow_state import sha256_file

SCHEMA_ORIGIN = "vangja-next-run-origin-checkpoint/2"
SCHEMA_CONTEXT = "vangja-next-run-context-checkpoint/1"
SCHEMA_TARGET = "vangja-next-run-target-checkpoint/1"
SCHEMA_UNIT = "vangja-next-run-unit-checkpoint/1"


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def frame_digest(frame: pd.DataFrame) -> str:
    """Stable sha256 of the ``ds``/``y`` (and ``series`` if present) slice."""
    if frame is None or len(frame) == 0:
        return hashlib.sha256(b"").hexdigest()
    cols = ["series", "ds", "y"] if "series" in frame.columns else ["ds", "y"]
    sub = frame[cols].copy()
    sub["ds"] = pd.to_datetime(sub["ds"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    sort_cols = ["series", "ds"] if "series" in sub.columns else ["ds"]
    sub = sub.sort_values(sort_cols).reset_index(drop=True)
    text = sub.to_csv(index=False, float_format="%.17g")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_csv_atomic(
    frame: pd.DataFrame,
    path: Path,
    *,
    compression: str | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        if compression == "gzip" or path.suffix == ".gz":
            with tmp.open("wb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
                    frame.to_csv(gz, index=False)
        else:
            frame.to_csv(tmp, index=False)
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def copy_file_atomic(source: Path, destination: Path) -> None:
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with source.open("rb") as src, tmp.open("wb") as dst:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        tmp.replace(destination)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def source_file_hashes(adapter) -> dict[str, str]:
    snapshot_fn = getattr(adapter, "provenance_snapshot", None)
    if not callable(snapshot_fn):
        return {}
    try:
        snapshot = snapshot_fn()
    except Exception:
        return {}
    files = snapshot.get("files") if isinstance(snapshot, dict) else None
    if not isinstance(files, dict):
        return {}
    out: dict[str, str] = {}
    for path, entry in sorted(files.items(), key=lambda item: str(item[0])):
        if isinstance(entry, dict) and entry.get("sha256"):
            out[str(path)] = str(entry["sha256"])
    return out


def verify_source_files(root_path: Path, files: dict[str, Any] | None) -> bool:
    if not isinstance(files, dict):
        return False
    for recorded_path, expected in files.items():
        path = Path(str(recorded_path))
        if not path.is_absolute():
            path = Path(root_path) / path
        if not path.is_file():
            return False
        if sha256_file(path) != str(expected):
            return False
    return True


def _assign_groups(model, groups: dict[int, str]) -> None:
    model._assign_model_idx({})
    norm = {int(k): str(v) for k, v in groups.items()}
    for leaf in model._get_leaf_components():
        leaf.groups_ = dict(norm)
        leaf.n_groups = len(norm)
    model.groups_ = dict(norm)
    model.n_groups = len(norm)


def _parse_y_scale_params(raw: Any) -> dict[int, dict[str, Any]] | None:
    if not isinstance(raw, dict) or not raw:
        return None
    if "scaler" in raw:
        return {0: raw}
    out: dict[int, dict[str, Any]] = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            out[int(key)] = value
    return out or None


def _parse_t_scale_params(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or not raw:
        return None
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key in {"ds_min", "ds_max"}:
            out[key] = pd.Timestamp(value)
        else:
            out[key] = value
    return out


def model_component_state(model) -> dict[str, Any]:
    """Serializable component state needed for prediction after restore.

    ``LinearTrend`` stores its normalized changepoint locations on the leaf
    during fitting; prediction needs the same grid, so persist it alongside
    map parameters and reattach it on restore.
    """
    out: dict[str, Any] = {}
    leaves = getattr(model, "_get_leaf_components", None)
    if not callable(leaves):
        return out
    for leaf in leaves():
        s = getattr(leaf, "s", None)
        if s is None:
            continue
        key = f"{type(leaf).__name__}_{getattr(leaf, 'model_idx', None)}"
        out[key] = {"s": [float(v) for v in np.asarray(s, dtype=float).reshape(-1)]}
    return out


def apply_model_component_state(model, state: dict[str, Any] | None) -> None:
    if not isinstance(state, dict):
        return
    leaves = getattr(model, "_get_leaf_components", None)
    if not callable(leaves):
        return
    for leaf in leaves():
        key = f"{type(leaf).__name__}_{getattr(leaf, 'model_idx', None)}"
        entry = state.get(key)
        if isinstance(entry, dict) and entry.get("s") is not None:
            leaf.s = np.asarray(entry["s"], dtype=float)


def restore_context_model(
    template,
    code: str,
    context_frame: pd.DataFrame,
    trace,
    payload: dict[str, Any],
):
    model = clone_model(template)
    groups_raw = payload.get("groups") if isinstance(payload, dict) else None
    groups = (
        {int(k): str(v) for k, v in groups_raw.items()}
        if isinstance(groups_raw, dict) and groups_raw
        else {0: str(code)}
    )
    _assign_groups(model, groups)
    ysp = _parse_y_scale_params(payload.get("y_scale_params"))
    if ysp is None:
        y = context_frame["y"].to_numpy(dtype=float)
        scale = float(np.nanmax(np.abs(y))) if len(y) else 1.0
        ysp = {0: {"scaler": "maxabs", "y_min": 0.0, "y_max": scale}}
    if len(groups) == 1:
        model.y_scale_params = ysp
    else:
        model.y_scale_params = ysp
    tsp = _parse_t_scale_params(payload.get("t_scale_params"))
    if tsp is None:
        tsp = {
            "ds_min": pd.Timestamp(pd.to_datetime(context_frame["ds"]).min()),
            "ds_max": pd.Timestamp(pd.to_datetime(context_frame["ds"]).max()),
        }
    model.t_scale_params = tsp
    apply_model_component_state(model, payload.get("component_state"))
    model.trace = trace
    model.map_approx = None
    model.method = "nuts"
    model.data = context_frame.copy()
    return model


def restore_target_model(
    template,
    code: str,
    train_frame: pd.DataFrame,
    origin: pd.Timestamp,
    payload: dict[str, Any],
    target_transform: str = "none",
):
    model = clone_model(template)
    groups_raw = payload.get("groups") if isinstance(payload, dict) else None
    groups = (
        {int(k): str(v) for k, v in groups_raw.items()}
        if isinstance(groups_raw, dict) and groups_raw
        else {0: str(code)}
    )
    _assign_groups(model, groups)
    apply_model_component_state(model, payload.get("component_state"))
    fit_train = transform_target_frame(train_frame, target_transform)
    ysp = _parse_y_scale_params(payload.get("y_scale_params"))
    if ysp is None:
        y = fit_train["y"].to_numpy(dtype=float)
        scale = float(np.nanmax(np.abs(y))) if len(y) else 1.0
        ysp = {int(g): {"scaler": "maxabs", "y_min": 0.0, "y_max": scale} for g in groups}
    model.y_scale_params = ysp
    tsp = _parse_t_scale_params(payload.get("t_scale_params"))
    if tsp is None:
        cutoff = pd.Timestamp(origin) - pd.Timedelta(days=1)
        tsp = {
            "ds_min": pd.Timestamp(pd.to_datetime(fit_train["ds"]).min()),
            "ds_max": pd.Timestamp(pd.to_datetime(fit_train["ds"]).max()),
            "origin": cutoff,
        }
    model.t_scale_params = tsp
    map_approx = payload.get("map_approx") or {}
    model.map_approx = {
        str(k): np.asarray(v, dtype=float)
        for k, v in map_approx.items()
        if v is not None
    }
    model.trace = None
    model.method = "mapx"
    model.data = fit_train.assign(series=code)
    return model


def target_model_payload(
    model,
    *,
    arm: str,
    code: str,
    origin: str,
    design_hashes_value: dict[str, str],
    target_transform: str = "none",
) -> dict[str, Any]:
    from .runtime import map_approx_json, map_params_summary

    return {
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
        "component_state": model_component_state(model),
    }


__all__ = [
    "SCHEMA_ORIGIN",
    "SCHEMA_CONTEXT",
    "SCHEMA_TARGET",
    "SCHEMA_UNIT",
    "read_json",
    "frame_digest",
    "write_csv_atomic",
    "copy_file_atomic",
    "source_file_hashes",
    "verify_source_files",
    "restore_context_model",
    "restore_target_model",
    "target_model_payload",
    "model_component_state",
    "apply_model_component_state",
]
