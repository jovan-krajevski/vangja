"""Run the synthetic mechanism study, one checkpointed cell at a time.

The runner is driven by ``fixed_case_studies/run_pipeline.py --study
mechanism``; it is not a second scoring entry point.  Every cell is a JSON
checkpoint written atomically under ``results/cells/``.  A completed cell is
skipped on resume and its file is never rewritten, so a killed run resumes
without recomputing or duplicating a row.

The protocol hash is recomputed at startup.  A one-byte edit aborts with
``MECHANISM_PROTOCOL_HASH_MISMATCH`` before any fit.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vangja import FourierSeasonality, LinearTrend
from vangja.utils import persistence_forecast, relative_mae

from fixed_case_studies import common
from fixed_case_studies.mechanism import generate
from fixed_case_studies.mechanism.generate import (
    PACKAGE_DIR,
    ProtocolHashError,
    Scenario,
    canonical_json,
    cell_id,
    frame_sha256,
    grid_cells,
    grid_sha256,
    load_protocol,
    protocol_sha256,
    sha256_file,
    sha256_text,
    target_frames,
    verify_protocol,
)

REPO_ROOT = PACKAGE_DIR.parents[1]
MAX_ATTEMPTS = 2
CELL_SCHEMA = "vangja-mechanism-cell/1.0"
RUN_SCHEMA = "vangja-mechanism-run/1.0"


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def results_dir(profile: str) -> Path:
    if profile == "smoke":
        return generate.SMOKE_DIR
    return generate.RESULTS_DIR


def summary_dir(profile: str) -> Path:
    if profile == "smoke":
        return generate.SMOKE_DIR / "summary"
    return generate.SUMMARY_DIR


def cells_dir(profile: str) -> Path:
    return results_dir(profile) / "cells"


def progress_path(profile: str) -> Path:
    return results_dir(profile) / "progress.json"


# ---------------------------------------------------------------------------
# Atomic JSON
# ---------------------------------------------------------------------------


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write_progress(profile: str, payload: dict) -> None:
    _write_json_atomic(progress_path(profile), payload)


def _iso() -> str:
    return datetime.now().isoformat()


# ---------------------------------------------------------------------------
# Signal handling: flush the checkpoint marker and leave a resumable state
# ---------------------------------------------------------------------------


def install_signal_handlers(profile: str) -> None:
    def handler(signum, _frame):
        path = progress_path(profile)
        try:
            payload = read_json(path) if path.exists() else {}
        except Exception:
            payload = {}
        code = 99 if signum == signal.SIGUSR1 else 143
        payload.update(
            {
                "status": "interrupted" if signum == signal.SIGTERM else "flushed",
                "signal": int(signum),
                "updated_at": _iso(),
                "resumable": True,
            }
        )
        _write_progress(profile, payload)
        sys.stderr.write(
            f"[mechanism] signal {signum}: progress flushed to {path}; resume with "
            "the same command\n"
        )
        sys.stderr.flush()
        # The signal may be delivered to a non-main thread (numba/JAX workers),
        # where ``sys.exit`` would only end that thread and the fit loop would
        # continue.  The checkpoint is already fsynced, so terminate hard.
        os._exit(code)

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, handler)


# ---------------------------------------------------------------------------
# Source model and cache
# ---------------------------------------------------------------------------


@dataclass
class SourceRef:
    trace: object | None
    t_scale_params: dict
    fit_info: dict
    frame_sha: str
    seed: int
    key: str | None
    mode: str  # "frame" or "advi"
    cached: bool
    elapsed_s: float
    posterior: dict | None
    params: dict

    def as_json(self) -> dict:
        return {
            "mode": self.mode,
            "cached": bool(self.cached),
            "key": self.key,
            "frame_sha256": self.frame_sha,
            "seed": int(self.seed),
            "elapsed_s": round(float(self.elapsed_s), 4),
            "posterior": self.posterior,
            "params": self.params,
            "t_scale": _dump_t_scale(self.t_scale_params),
            "fit_info": self.fit_info,
        }


def _dump_t_scale(params: dict) -> dict:
    return {
        "ds_min": pd.Timestamp(params["ds_min"]).isoformat(),
        "ds_max": pd.Timestamp(params["ds_max"]).isoformat(),
    }


def _load_t_scale(payload: dict) -> dict:
    return {
        "ds_min": pd.Timestamp(payload["ds_min"]),
        "ds_max": pd.Timestamp(payload["ds_max"]),
    }


def source_model_spec(protocol: dict) -> dict:
    return dict(protocol["estimator"]["source_model"])


def source_model(protocol: dict):
    spec = source_model_spec(protocol)
    trend = LinearTrend(
        n_changepoints=int(spec["n_changepoints"]),
        slope_sd=float(spec["slope_sd"]),
        intercept_sd=float(spec["intercept_sd"]),
        delta_side=spec["delta_side"],
        pool_type=spec["pool_type"],
        delta_pool_type=spec["delta_pool_type"],
        tune_method=None,
        delta_tune_method=None,
        loss_factor_for_tune=float(spec["loss_factor_for_tune"]),
        shrinkage_strength=float(spec["shrinkage_strength"]),
    )
    weekly = FourierSeasonality(
        period=float(spec["weekly_period"]),
        series_order=int(spec["weekly_series_order"]),
        beta_sd=float(spec["beta_sd"]),
        pool_type=spec["pool_type"],
        tune_method=None,
        loss_factor_for_tune=float(spec["loss_factor_for_tune"]),
        shrinkage_strength=float(spec["shrinkage_strength"]),
    )
    return trend + weekly


def _posterior_summary(trace) -> dict:
    out = {}
    if trace is None:
        return out
    posterior = trace["posterior"]
    for name in ("lt_0 - slope", "fs_0 - beta", "lt_0 - intercept"):
        if name in posterior:
            arr = np.asarray(posterior[name].values)
            out[name] = {
                "mean": np.asarray(arr.mean(axis=(0, 1))).tolist(),
                "sd": np.asarray(arr.std(axis=(0, 1))).tolist(),
                "n_draws": int(arr.shape[0] * arr.shape[1]),
            }
    return out


def source_cache_key(protocol: dict, source_frame_df: pd.DataFrame, seed: int) -> str:
    spec = source_model_spec(protocol)
    est = protocol["estimator"]["source_fit"]
    payload = {
        "frame_sha256": frame_sha256(source_frame_df),
        "model_spec": spec,
        "seed": int(seed),
        "method": est["method"],
        "n": int(est["n"]),
        "samples": int(est["samples"]),
        "scaler": est["scaler"],
        "scale_mode": est["scale_mode"],
        "sigma_pool_type": est["sigma_pool_type"],
    }
    return sha256_text(canonical_json(payload))


def frame_only_source(
    protocol: dict, source_df: pd.DataFrame, source_days: int, draw: int
) -> SourceRef:
    params = generate._draw_params(protocol, source_days, draw)
    return SourceRef(
        trace=None,
        t_scale_params={
            "ds_min": pd.Timestamp(source_df["ds"].min()),
            "ds_max": pd.Timestamp(source_df["ds"].max()),
        },
        fit_info={},
        frame_sha=frame_sha256(source_df),
        seed=generate.source_fit_seed(protocol, source_days, draw),
        key=None,
        mode="frame",
        cached=True,
        elapsed_s=0.0,
        posterior=None,
        params=params,
    )


def load_or_fit_source(
    protocol: dict,
    source_df: pd.DataFrame,
    source_days: int,
    draw: int,
    results: Path,
) -> tuple[SourceRef, bool]:
    """Return ``(ref, fitted_this_call)``; the cache is keyed by frame+spec+seed."""
    seed = generate.source_fit_seed(protocol, source_days, draw)
    key = source_cache_key(protocol, source_df, seed)
    cache_dir = results / "source_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = cache_dir / f"{key}.pkl"
    json_path = cache_dir / f"{key}.json"
    params = generate._draw_params(protocol, source_days, draw)
    if pkl_path.exists() and json_path.exists():
        try:
            with open(pkl_path, "rb") as fh:
                trace = pickle.load(fh)
            meta = read_json(json_path)
            return (
                SourceRef(
                    trace=trace,
                    t_scale_params=_load_t_scale(meta["t_scale"]),
                    fit_info=meta.get("fit_info", {}),
                    frame_sha=meta["frame_sha256"],
                    seed=seed,
                    key=key,
                    mode="advi",
                    cached=True,
                    elapsed_s=float(meta.get("elapsed_s", 0.0)),
                    posterior=meta.get("posterior"),
                    params=params,
                ),
                False,
            )
        except Exception as exc:  # a torn cache is refit, never silently used
            sys.stderr.write(
                f"[mechanism] source cache {key} unreadable ({type(exc).__name__}); "
                "refitting\n"
            )
            for path in (pkl_path, json_path):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass

    est = protocol["estimator"]["source_fit"]
    model = source_model(protocol)
    started = time.time()
    model.fit(
        source_df,
        scaler=est["scaler"],
        scale_mode=est["scale_mode"],
        sigma_pool_type=est["sigma_pool_type"],
        method=est["method"],
        n=int(est["n"]),
        samples=int(est["samples"]),
        random_seed=seed,
        progressbar=False,
    )
    elapsed = time.time() - started
    summary = _posterior_summary(model.trace)
    tmp_pkl = pkl_path.with_suffix(pkl_path.suffix + f".{os.getpid()}.tmp")
    with open(tmp_pkl, "wb") as fh:
        pickle.dump(model.trace, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_pkl, pkl_path)
    meta = {
        "key": key,
        "frame_sha256": frame_sha256(source_df),
        "seed": seed,
        "source_days": source_days,
        "draw": draw,
        "params": params,
        "t_scale": _dump_t_scale(model.t_scale_params),
        "fit_info": getattr(model, "fit_info", {}),
        "posterior": summary,
        "elapsed_s": round(elapsed, 4),
        "created_at": _iso(),
        "cache": "advi_mean_field",
    }
    _write_json_atomic(json_path, meta)
    return (
        SourceRef(
            trace=model.trace,
            t_scale_params=model.t_scale_params,
            fit_info=meta["fit_info"],
            frame_sha=meta["frame_sha256"],
            seed=seed,
            key=key,
            mode="advi",
            cached=False,
            elapsed_s=elapsed,
            posterior=summary,
            params=params,
        ),
        True,
    )


# ---------------------------------------------------------------------------
# Target model
# ---------------------------------------------------------------------------


def arm_spec(protocol: dict, arm: str) -> dict:
    try:
        return dict(protocol["arms"][arm])
    except KeyError as exc:
        raise KeyError(f"unknown arm {arm!r}") from exc


def build_target_model(protocol: dict, arm: str):
    spec = protocol["estimator"]["target_model"]
    a = arm_spec(protocol, arm)
    trend = LinearTrend(
        n_changepoints=int(spec["n_changepoints"]),
        slope_sd=float(spec["slope_sd"]),
        intercept_sd=float(spec["intercept_sd"]),
        delta_side=spec["delta_side"],
        pool_type=spec["pool_type"],
        delta_pool_type=spec["delta_pool_type"],
        tune_method=a["lt_tune"],
        delta_tune_method=None,
        loss_factor_for_tune=float(spec["loss_factor_for_tune"]),
        shrinkage_strength=float(spec["shrinkage_strength"]),
    )
    weekly = FourierSeasonality(
        period=float(spec["weekly_period"]),
        series_order=int(spec["weekly_series_order"]),
        beta_sd=float(spec["beta_sd"]),
        pool_type=spec["pool_type"],
        tune_method=a["fs_tune"],
        loss_factor_for_tune=float(spec["loss_factor_for_tune"]),
        shrinkage_strength=float(spec["shrinkage_strength"]),
    )
    return trend + weekly


def fit_target(
    protocol: dict,
    arm: str,
    train_df: pd.DataFrame,
    source_df: pd.DataFrame,
    source: SourceRef,
    *,
    seed: int,
):
    est = protocol["estimator"]["target_fit"]
    model = build_target_model(protocol, arm)
    kwargs = dict(
        scaler=est["scaler"],
        scale_mode=est["scale_mode"],
        sigma_pool_type=est["sigma_pool_type"],
        t_scale_params=source.t_scale_params,
        method=est["method"],
        random_seed=int(seed),
        progressbar=False,
    )
    a = arm_spec(protocol, arm)
    if a["use_source_idata"]:
        if source.trace is None:
            raise RuntimeError(f"arm {arm} needs an ADVI source trace but none was fitted")
        kwargs["idata"] = source.trace
    if a["include_source_in_target"]:
        kwargs["include_source_in_target"] = True
        kwargs["source_data"] = source_df
    model.fit(train_df, **kwargs)
    return model


# ---------------------------------------------------------------------------
# Metrics (target group only; the context is never scored)
# ---------------------------------------------------------------------------


def target_code(model) -> int:
    codes = [code for code, name in model.groups_.items() if name != "source"]
    if len(codes) != 1:
        raise RuntimeError(f"expected exactly one target group, got {model.groups_!r}")
    return codes[0]


def target_unit_metrics(
    model,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    future_df: pd.DataFrame,
    epsilon: float,
) -> dict:
    """Relative MAE on the target group, using the project metric utilities."""
    code = target_code(model)
    train = train_df.copy()
    test = test_df.copy()
    if "series" not in train.columns:
        train["series"] = "series"
    if "series" not in test.columns:
        test["series"] = "series"

    pers = persistence_forecast(train, test)
    merged = (
        test[["ds", "y"]]
        .merge(future_df[["ds", f"yhat_{code}"]], on="ds", how="inner")
        .merge(pers[["ds", "yhat"]].rename(columns={"yhat": "y_persistence"}), on="ds", how="inner")
        .dropna()
        .sort_values("ds")
    )
    if merged.empty:
        raise RuntimeError("no aligned target observations for the forecast")

    if "scaler" in model.y_scale_params:
        y_min = float(model.y_scale_params["y_min"])
        y_max = float(model.y_scale_params["y_max"])
    else:
        y_min = float(model.y_scale_params[code]["y_min"])
        y_max = float(model.y_scale_params[code]["y_max"])
    scale = y_max - y_min
    if not np.isfinite(scale) or scale == 0:
        raise RuntimeError(f"invalid y scale ({y_min}, {y_max})")

    y = merged["y"].to_numpy(dtype=float)
    yhat = merged[f"yhat_{code}"].to_numpy(dtype=float)
    y_pers = merged["y_persistence"].to_numpy(dtype=float)
    y_s = (y - y_min) / scale
    yhat_s = (yhat - y_min) / scale
    pers_s = (y_pers - y_min) / scale

    pers_mae = float(np.mean(np.abs(y_s - pers_s)))
    excluded = bool(pers_mae < float(epsilon))
    rel = relative_mae(y_s, yhat_s, pers_s, epsilon=float(epsilon))
    return {
        "rel_mae": None if rel is None or not np.isfinite(rel) else float(rel),
        "mae": float(np.mean(np.abs(y_s - yhat_s))),
        "mae_persistence": pers_mae,
        "mae_original": float(np.mean(np.abs(y - yhat))),
        "mae_persistence_original": float(np.mean(np.abs(y - y_pers))),
        "n_train": int(len(train)),
        "n_test": int(len(merged)),
        "excluded": excluded,
        "exclusion_reason": (
            "persistence_mae_scaled < 1e-3" if excluded else None
        ),
        "y_scale": {"y_min": y_min, "y_max": y_max, "scaler": "maxabs"},
    }


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------


def _cell_payload(protocol: dict, cell: dict, attempts: int) -> dict:
    scenario = generate.scenario_by_id(protocol, cell["scenario_id"])
    return {
        "schema": CELL_SCHEMA,
        "cell_id": cell["cell_id"],
        "profile": cell.get("profile", "full"),
        "scenario_id": scenario.scenario_id,
        "match": scenario.match,
        "target_history": scenario.target_history,
        "target_history_days": scenario.target_history_days,
        "horizon": scenario.horizon,
        "horizon_days": scenario.horizon_days,
        "context_certainty": scenario.context_certainty,
        "source_days": scenario.source_days,
        "draw": int(cell["draw"]),
        "arm": cell["arm"],
        "status": "running",
        "attempts": int(attempts),
        "created_at": _iso(),
        "seeds": {
            "source_dgp": generate.source_dgp_seed(
                protocol, scenario.source_days, int(cell["draw"])
            ),
            "source_fit": generate.source_fit_seed(
                protocol, scenario.source_days, int(cell["draw"])
            ),
            "target_dgp": generate.target_dgp_seed(protocol, scenario, int(cell["draw"])),
            "target_fit": generate.target_fit_seed(protocol, scenario, int(cell["draw"])),
        },
        "series": {},
        "metrics": {},
        "source": {},
        "fit_info": {},
        "map": {},
        "durations": {},
        "error": None,
        "traceback": None,
    }


def run_cell(protocol: dict, cell: dict, results: Path, attempts: int) -> dict:
    scenario = generate.scenario_by_id(protocol, cell["scenario_id"])
    arm = cell["arm"]
    draw = int(cell["draw"])
    payload = _cell_payload(protocol, cell, attempts)
    started = time.time()

    source_df, params = generate.source_frame(protocol, scenario.source_days, draw)
    train_df, test_df, full_target, target_params = target_frames(protocol, scenario, draw)
    payload["series"] = {
        "source_sha256": frame_sha256(source_df),
        "target_full_sha256": frame_sha256(full_target),
        "target_train_sha256": frame_sha256(train_df),
        "target_test_sha256": frame_sha256(test_df),
    }
    payload["dgp_target_params"] = target_params

    a = arm_spec(protocol, arm)
    source_started = time.time()
    if a["use_source_idata"]:
        source, source_fitted = load_or_fit_source(
            protocol, source_df, scenario.source_days, draw, results
        )
        source_elapsed = time.time() - source_started
    else:
        source = frame_only_source(protocol, source_df, scenario.source_days, draw)
        source_fitted = False
        source_elapsed = 0.0
    payload["source"] = source.as_json()
    payload["source"]["fitted_this_call"] = bool(source_fitted)

    fit_started = time.time()
    model = fit_target(
        protocol,
        arm,
        train_df,
        source_df,
        source,
        seed=generate.target_fit_seed(protocol, scenario, draw),
    )
    fit_elapsed = time.time() - fit_started
    yhat = model.predict(horizon=scenario.horizon_days)
    metrics = target_unit_metrics(
        model,
        train_df,
        test_df,
        yhat,
        epsilon=float(protocol["metrics"]["epsilon"]),
    )
    if metrics["n_test"] != scenario.horizon_days:
        raise RuntimeError(
            f"expected {scenario.horizon_days} test observations, got {metrics['n_test']}"
        )

    payload["metrics"] = metrics
    payload["status"] = "excluded" if metrics["excluded"] else "finished"
    payload["fit_info"] = getattr(model, "fit_info", {})
    payload["map"] = {
        name: np.asarray(value).tolist()
        for name, value in (getattr(model, "map_approx", None) or {}).items()
        if name in {"lt_0 - slope", "lt_0 - intercept", "fs_0 - beta", "sigma"}
    }
    payload["durations"] = {
        "source_s": round(float(source_elapsed), 4),
        "target_s": round(float(fit_elapsed), 4),
        "total_s": round(float(time.time() - started), 4),
    }
    payload["created_at"] = _iso()
    return payload


def _terminal(cell: dict) -> bool:
    if cell.get("status") in {"finished", "excluded", "failed"}:
        if cell.get("status") != "failed":
            return True
        return int(cell.get("attempts", 0)) >= MAX_ATTEMPTS
    return False


def _cell_status(cell: dict) -> str:
    status = cell.get("status")
    if status == "failed" and int(cell.get("attempts", 0)) < MAX_ATTEMPTS:
        return "retryable"
    return str(status)


# ---------------------------------------------------------------------------
# Run manifest and failure table
# ---------------------------------------------------------------------------


def _write_failure_table(profile: str, cells: list[dict]) -> Path:
    rows = []
    for cell in cells:
        if cell.get("status") == "failed":
            rows.append(
                {
                    "cell_id": cell["cell_id"],
                    "scenario_id": cell["scenario_id"],
                    "match": cell["match"],
                    "target_history": cell["target_history"],
                    "horizon": cell["horizon"],
                    "context_certainty": cell["context_certainty"],
                    "draw": cell["draw"],
                    "arm": cell["arm"],
                    "status": "failed",
                    "attempts": cell.get("attempts"),
                    "error": cell.get("error"),
                    "message": cell.get("message"),
                    "at": cell.get("created_at"),
                }
            )
    frame = pd.DataFrame(
        rows,
        columns=[
            "cell_id",
            "scenario_id",
            "match",
            "target_history",
            "horizon",
            "context_certainty",
            "draw",
            "arm",
            "status",
            "attempts",
            "error",
            "message",
            "at",
        ],
    )
    path = results_dir(profile) / "failures.csv"
    frame.to_csv(path, index=False)
    return path


def _hash_outputs(root: Path) -> dict:
    out = {}
    if not root.exists():
        return out
    for path in sorted(root.rglob("*")):
        if path.is_file():
            try:
                key = str(path.relative_to(REPO_ROOT))
            except ValueError:
                key = str(path)
            out[key] = sha256_file(path)
    return out


def run_manifest(
    protocol: dict,
    profile: str,
    run_id: str,
    results: Path,
    *,
    started_at: str,
    counts: dict,
    timings: dict,
) -> dict:
    grid = grid_cells(protocol, profile)
    command = (
        "uv run python fixed_case_studies/run_pipeline.py --study mechanism "
        f"--profile {profile} --run-id {run_id}"
    )
    return {
        "schema": RUN_SCHEMA,
        "task_id": protocol["task_id"],
        "study": "mechanism",
        "run_id": run_id,
        "profile": profile,
        "command": command,
        "resume_command": command,
        "started_at": started_at,
        "finished_at": _iso(),
        "commit": common.commit_sha(REPO_ROOT),
        "environment": common.environment_info(),
        "protocol_sha256": protocol_sha256(),
        "grid_sha256": grid_sha256(protocol, profile),
        "series_hashes_sha256": (
            sha256_file(generate.SERIES_HASHES_PATH)
            if generate.SERIES_HASHES_PATH.exists()
            else None
        ),
        "seeds": {
            "base": int(protocol["seeds"]["base"]),
            "draw_seeds": generate.draw_seeds(protocol),
            "rule": protocol["seeds"]["rule"],
        },
        "grid": {
            "cells_total": len(grid),
            "scenarios": len(generate.profile_scenarios(protocol, profile)),
            "draws": generate.draw_ids(protocol, profile),
            "arms": generate.arms(protocol),
        },
        "counts": counts,
        "timings": timings,
        "outputs": _hash_outputs(results),
        "data_hash_note": protocol["dgp"]["canonical_hash"]["data_hash_note"],
    }


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def run_stage(protocol: dict, profile: str, run_id: str) -> int:
    results = results_dir(profile)
    results.mkdir(parents=True, exist_ok=True)
    cells_root = cells_dir(profile)
    cells_root.mkdir(parents=True, exist_ok=True)
    grid = grid_cells(protocol, profile)
    started_at = _iso()
    t0 = time.time()

    existing = {}
    for cell in grid:
        path = cells_root / f"{cell['cell_id']}.json"
        if path.exists():
            try:
                existing[cell["cell_id"]] = read_json(path)
            except Exception:
                existing[cell["cell_id"]] = {
                    "cell_id": cell["cell_id"],
                    "status": "failed",
                    "attempts": 0,
                    "error": "CellJsonUnreadable",
                }
    terminal = sum(1 for c in existing.values() if _terminal(c))
    _write_progress(
        profile,
        {
            "status": "running",
            "run_id": run_id,
            "stage": "run",
            "completed": int(terminal),
            "total": len(grid),
            "updated_at": _iso(),
            "started_at": started_at,
            "resumable": True,
            "grid_sha256": grid_sha256(protocol, profile),
            "protocol_sha256": protocol_sha256(),
        },
    )

    skipped = 0
    target_fits_run = 0
    source_fits_run = 0
    failures = 0
    completed = 0
    all_cells = dict(existing)
    for cell in grid:
        cid = cell["cell_id"]
        path = cells_root / f"{cid}.json"
        prior = existing.get(cid)
        if prior is not None and _terminal(prior):
            skipped += 1
            _write_progress(
                profile,
                {
                    "status": "running",
                    "run_id": run_id,
                    "stage": "run",
                    "completed": int(completed),
                    "total": len(grid),
                    "updated_at": _iso(),
                    "started_at": started_at,
                    "last_cell": cid,
                    "last_cell_state": "skipped",
                    "resumable": True,
                },
            )
            continue

        attempts = int(prior.get("attempts", 0)) if prior else 0
        payload = None
        last_error = None
        while attempts < MAX_ATTEMPTS:
            attempts += 1
            try:
                payload = run_cell(protocol, cell, results, attempts)
                payload["attempts"] = attempts
                # Count only a fit that actually happened.
                if payload["source"].get("fitted_this_call"):
                    source_fits_run += 1
                target_fits_run += 1
                _write_json_atomic(path, payload)
                last_error = None
                break
            except Exception as exc:  # a failed cell is recorded, never dropped
                last_error = exc
                payload = _cell_payload(protocol, cell, attempts)
                payload.update(
                    {
                        "status": "failed",
                        "error": type(exc).__name__,
                        "message": str(exc)[:1000],
                        "traceback": traceback.format_exc()[:8000],
                    }
                )
                _write_json_atomic(path, payload)
                if attempts < MAX_ATTEMPTS:
                    sys.stderr.write(
                        f"[mechanism] cell {cid} attempt {attempts} failed: "
                        f"{type(exc).__name__}: {exc}; retrying\n"
                    )
        if payload is None:  # pragma: no cover - defensive
            payload = _cell_payload(protocol, cell, attempts)
            payload.update({"status": "failed", "error": "NoPayload"})
            _write_json_atomic(path, payload)
        all_cells[cid] = payload
        completed += 1
        if payload.get("status") == "failed":
            failures += 1
        _write_progress(
            profile,
            {
                "status": "running",
                "run_id": run_id,
                "stage": "run",
                "completed": int(completed),
                "total": len(grid),
                "updated_at": _iso(),
                "started_at": started_at,
                "last_cell": cid,
                "last_cell_state": payload.get("status"),
                "failures": int(failures),
                "resumable": True,
            },
        )
        common.release_fit_memory()

    ordered = [all_cells[c["cell_id"]] for c in grid if c["cell_id"] in all_cells]
    failure_path = _write_failure_table(profile, ordered)
    n_finished = sum(1 for c in ordered if c.get("status") == "finished")
    n_excluded = sum(1 for c in ordered if c.get("status") == "excluded")
    n_failed = sum(1 for c in ordered if c.get("status") == "failed")
    try:
        failures_rel = str(failure_path.relative_to(REPO_ROOT))
    except ValueError:
        failures_rel = str(failure_path)
    counts = {
        "cells_total": len(grid),
        "cells_finished": int(n_finished),
        "cells_excluded": int(n_excluded),
        "cells_failed": int(n_failed),
        "cells_skipped_this_call": int(skipped),
        "target_fits_run": int(target_fits_run),
        "source_fits_run": int(source_fits_run),
        "source_fits_total_unique": len(list((results / "source_cache").glob("*.pkl")))
        if (results / "source_cache").exists()
        else 0,
        "failures": int(n_failed),
        "failures_file": failures_rel,
    }
    timings = {"run_seconds": round(time.time() - t0, 3)}
    try:
        run_manifest_rel = str((results / "run_manifest.json").relative_to(REPO_ROOT))
    except ValueError:
        run_manifest_rel = str(results / "run_manifest.json")
    final_progress = {
        "status": "finished" if n_failed < len(grid) else "failed",
        "run_id": run_id,
        "stage": "run",
        "completed": len(grid),
        "total": len(grid),
        "updated_at": _iso(),
        "started_at": started_at,
        "finished_at": _iso(),
        "failures": int(n_failed),
        "resumable": True,
        "run_manifest": run_manifest_rel,
    }
    _write_progress(profile, final_progress)
    manifest = run_manifest(
        protocol,
        profile,
        run_id,
        results,
        started_at=started_at,
        counts=counts,
        timings=timings,
    )
    _write_json_atomic(results / "run_manifest.json", manifest)
    print(
        f"[mechanism] run {run_id}: {n_finished} finished, {n_excluded} excluded, "
        f"{n_failed} failed, {skipped} skipped; target fits {target_fits_run}, "
        f"source fits {source_fits_run}"
    )
    if n_failed == len(grid):
        sys.stderr.write("[mechanism] every cell failed; the run is not usable\n")
        return 1
    return 0


# ---------------------------------------------------------------------------
# NUTS diagnostic subset
# ---------------------------------------------------------------------------


def diagnostic_cells(protocol: dict) -> list[dict]:
    """The pre-registered <=8 NUTS cells, named explicitly in the protocol."""
    out = []
    for row in protocol["diagnostics"]["cells"]:
        scenario = generate.scenario_by_id(protocol, row["scenario_id"])
        out.append(
            {
                "cell_id": row["cell_id"],
                "scenario_id": row["scenario_id"],
                "draw": int(row["draw"]),
                "arm": row["arm"],
                "scenario": scenario,
            }
        )
    if len(out) > 8:
        raise ValueError(f"protocol registers {len(out)} NUTS cells; the maximum is 8")
    return out


def run_diagnostics(protocol: dict, profile: str, run_id: str) -> int:
    if profile == "smoke":
        print("[mechanism] diagnostics are not run for profile=smoke")
        return 0
    results = results_dir(profile)
    if not (results / "run_manifest.json").exists():
        sys.stderr.write("[mechanism] diagnostics need a completed run manifest\n")
        return 1
    cells_root = cells_dir(profile)
    diag_root = results / "diagnostics"
    diag_root.mkdir(parents=True, exist_ok=True)
    cells = diagnostic_cells(protocol)
    est = protocol["diagnostics"]["fit"]
    started_at = _iso()
    t0 = time.time()
    _write_progress(
        profile,
        {
            "status": "running",
            "run_id": run_id,
            "stage": "diagnostics",
            "completed": 0,
            "total": len(cells),
            "updated_at": _iso(),
            "started_at": started_at,
            "resumable": True,
        },
    )
    rows = []
    n_skipped = 0
    for i, entry in enumerate(cells, start=1):
        scenario = entry["scenario"]
        draw = entry["draw"]
        arm = entry["arm"]
        primary_path = cells_root / f"{entry['cell_id']}.json"
        primary = read_json(primary_path) if primary_path.exists() else None
        path = diag_root / f"{entry['cell_id']}.json"
        if path.exists():
            row = read_json(path)
            rows.append(row)
            n_skipped += 1
        elif primary is None or primary.get("status") not in {"finished", "excluded"}:
            row = {
                "kind": "target_nuts",
                "cell_id": entry["cell_id"],
                "scenario_id": scenario.scenario_id,
                "match": scenario.match,
                "target_history": scenario.target_history,
                "horizon": scenario.horizon,
                "context_certainty": scenario.context_certainty,
                "draw": draw,
                "arm": arm,
                "status": "skipped_no_primary_cell",
                "max_r_hat": None,
                "min_ess_bulk": None,
                "min_ess_tail": None,
                "n_divergences": None,
                "max_tree_depth": None,
                "error": None,
            }
        else:
            try:
                source_df, _ = generate.source_frame(
                    protocol, scenario.source_days, draw
                )
                train_df, test_df, _, _ = target_frames(protocol, scenario, draw)
                a = arm_spec(protocol, arm)
                if a["use_source_idata"]:
                    source, _ = load_or_fit_source(
                        protocol, source_df, scenario.source_days, draw, results
                    )
                else:
                    source = frame_only_source(
                        protocol, source_df, scenario.source_days, draw
                    )
                model = build_target_model(protocol, arm)
                kwargs = dict(
                    scaler=est["scaler"],
                    scale_mode=est["scale_mode"],
                    sigma_pool_type=est["sigma_pool_type"],
                    t_scale_params=source.t_scale_params,
                    method="nuts",
                    samples=int(est["samples"]),
                    tune=int(est["tune"]),
                    chains=int(est["chains"]),
                    cores=int(est["cores"]),
                    nuts_sampler=est["nuts_sampler"],
                    target_accept=float(est["target_accept"]),
                    random_seed=generate.target_fit_seed(protocol, scenario, draw),
                    progressbar=False,
                )
                if a["use_source_idata"]:
                    kwargs["idata"] = source.trace
                if a["include_source_in_target"]:
                    kwargs["include_source_in_target"] = True
                    kwargs["source_data"] = source_df
                t_fit = time.time()
                model.fit(train_df, **kwargs)
                elapsed = time.time() - t_fit
                diag = (model.fit_info or {}).get("mcmc_diagnostics", {})
                row = {
                    "kind": "target_nuts",
                    "cell_id": entry["cell_id"],
                    "scenario_id": scenario.scenario_id,
                    "match": scenario.match,
                    "target_history": scenario.target_history,
                    "horizon": scenario.horizon,
                    "context_certainty": scenario.context_certainty,
                    "draw": draw,
                    "arm": arm,
                    "status": "finished",
                    "max_r_hat": diag.get("max_r_hat"),
                    "min_ess_bulk": diag.get("min_ess_bulk"),
                    "min_ess_tail": diag.get("min_ess_tail"),
                    "n_divergences": diag.get("n_divergences"),
                    "max_tree_depth": diag.get("max_tree_depth"),
                    "n_max_tree_depth_hits": diag.get("n_max_tree_depth_hits"),
                    "elapsed_s": round(elapsed, 3),
                    "error": diag.get("error"),
                }
            except Exception as exc:
                row = {
                    "kind": "target_nuts",
                    "cell_id": entry["cell_id"],
                    "scenario_id": scenario.scenario_id,
                    "match": scenario.match,
                    "target_history": scenario.target_history,
                    "horizon": scenario.horizon,
                    "context_certainty": scenario.context_certainty,
                    "draw": draw,
                    "arm": arm,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            _write_json_atomic(path, row)
            rows.append(row)
        _write_progress(
            profile,
            {
                "status": "running",
                "run_id": run_id,
                "stage": "diagnostics",
                "completed": i,
                "total": len(cells),
                "updated_at": _iso(),
                "last_cell": entry["cell_id"],
                "resumable": True,
            },
        )
        common.release_fit_memory()

    # One row per unique ADVI source fit actually available in the cache.
    source_rows = []
    cache = results / "source_cache"
    if cache.exists():
        for meta_path in sorted(cache.glob("*.json")):
            meta = read_json(meta_path)
            source_rows.append(
                {
                    "kind": "source_advi",
                    "cell_id": None,
                    "scenario_id": None,
                    "match": None,
                    "target_history": None,
                    "horizon": None,
                    "context_certainty": None,
                    "draw": meta.get("draw"),
                    "arm": None,
                    "source_days": meta.get("source_days"),
                    "status": "finished",
                    "max_r_hat": None,
                    "min_ess_bulk": None,
                    "min_ess_tail": None,
                    "n_divergences": None,
                    "max_tree_depth": None,
                    "slope_mean": (
                        meta.get("posterior", {}).get("lt_0 - slope", {}).get("mean")
                    ),
                    "slope_sd": (
                        meta.get("posterior", {}).get("lt_0 - slope", {}).get("sd")
                    ),
                    "elapsed_s": meta.get("elapsed_s"),
                    "error": None,
                    "seed": meta.get("seed"),
                    "frame_sha256": meta.get("frame_sha256"),
                }
            )
    frame = pd.DataFrame([*source_rows, *rows])
    frame.to_csv(results / "diagnostics.csv", index=False)
    n_failed = sum(1 for r in rows if r.get("status") == "failed")
    _write_progress(
        profile,
        {
            "status": "finished",
            "run_id": run_id,
            "stage": "diagnostics",
            "completed": len(cells),
            "total": len(cells),
            "updated_at": _iso(),
            "started_at": started_at,
            "finished_at": _iso(),
            "diagnostics_failed": int(n_failed),
            "resumable": True,
            "elapsed_seconds": round(time.time() - t0, 3),
        },
    )
    print(
        f"[mechanism] diagnostics: {len(rows)} target cells "
        f"({n_failed} failed), {len(source_rows)} ADVI source fits"
    )
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def load_run_id(explicit: str | None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("VANGJA_RUN_ID", "").strip()
    if env:
        return env
    return f"mechanism-{datetime.now().strftime('%Y%m%dT%H%M%S')}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["full", "smoke"], default="full")
    ap.add_argument("--stage", choices=["run", "diagnostics"], default="run")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)

    try:
        protocol = verify_protocol()
    except ProtocolHashError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2

    profile = args.profile
    run_id = load_run_id(args.run_id)
    install_signal_handlers(profile)
    if args.stage == "run":
        return run_stage(protocol, profile, run_id)
    return run_diagnostics(protocol, profile, run_id)


if __name__ == "__main__":
    raise SystemExit(main())
