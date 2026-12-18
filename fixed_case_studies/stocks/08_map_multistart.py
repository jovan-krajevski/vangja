# ruff: noqa: N999
"""Multi-start MAP diagnostics for the four frozen stocks finalists.

    python fixed_case_studies/stocks/08_map_multistart.py --plan-only
    python fixed_case_studies/stocks/08_map_multistart.py --run --resume
    python fixed_case_studies/stocks/08_map_multistart.py --collect
    python fixed_case_studies/stocks/08_map_multistart.py --seal

This stage is **diagnostics only** (task T-024 / PLAN P1-2).  It re-fits the
target MAP of the 4 x 24 frozen confirmation cells with ``map_starts=5`` and
records what the optimizer did; it never selects, ranks or re-scores a
configuration, never re-fits a source, and never fetches data.  The frozen
confirmation numbers (``fixed_case_studies/confirmation/``) remain the scored
numbers; ``SELECTED_CONFIG`` stays ``seasonal_reg_on``.

Design (pre-registered before the first real fit):
``fixed_case_studies/map_multistart/MULTISTART.md`` +
``MULTISTART.sha256``.  The plan (cells, seeds, per-start seeds, frozen input
digests) is written by ``--plan-only`` before any fit.

Inputs are read-only and machine-local: the frozen price panel
(``stocks/data/tickers``, digest ``9db3efec...``), the frozen per-origin
universes, the frozen origins file and the 24 cached NUTS source posteriors
(``stocks/results/confirmation/source_cache``).  A missing source, universe or
data file aborts before the first fit — this stage has no refit path.

Checkpoint contract: one atomically written ``cells/cell_<tag>.json`` +
``cells/starts_<tag>.csv`` per completed (config, origin) cell; ``--resume``
(the default) skips a completed cell.  ``SIGUSR1`` finishes the current cell,
flushes progress and exits 99.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import vangja
from fixed_case_studies import common
from fixed_case_studies.run_pipeline import CONFIRMATION_CONFIGS
from fixed_case_studies.stocks import config as stock_config
from fixed_case_studies.stocks import runner
from vangja.time_series import map_parameter_vector, map_start_seed

STAGE = "map_multistart"
STUDY = "stocks"
TASK_ID = "T-024"

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_DIR = Path(__file__).resolve().parents[1] / "protocol"
BUNDLE_DIR = Path(__file__).resolve().parents[1] / "map_multistart"
CONFIG_PATH = Path(__file__).resolve().parent / "config.py"
DEFINITION_PATH = Path(__file__).resolve().parent / "runner.py"
CELLS_CSV = Path(__file__).resolve().parents[1] / "confirmation" / "cells.csv"

# Frozen registry digest (task brief / verified at base).
FROZEN_CONFIG_SHA = "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52"
# sha256 of json.dumps(data_sha256.json["files"], sort_keys=True); the same
# digest the frozen confirmation MANIFEST records for the stocks data tree.
FROZEN_DATA_DIGEST = "9db3efec5584a192c358fedaa8571240b3ea554c0b55f9aad3fb23bb332f556f"

STARTS = 5
# Pre-registered diagnostic rules (MULTISTART.md); never moved after results.
DISTINCT_REL_TOL = 1e-4
REPRO_FUN_REL_TOL = 1e-6
REPRO_X_L2_REL_TOL = 1e-6
REPRO_JAC_L2_REL_TOL = 1e-6
REPRO_MEDIAN_ABS_TOL = 1e-6
REPRO_UNIT_REL_TOL = 1e-6
FORECAST_CHANGE_TOL = 1e-9

_STOP_REQUESTED = {"value": False}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return common.sha256_file(path)


def thread_env() -> dict:
    """Record the frozen single-thread BLAS/XLA environment of the run.

    The frozen confirmation run used the env block recorded in
    ``confirmation/README.md``.  Reproducing start 0 means matching it.
    """
    keys = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "XLA_FLAGS",
        "JAX_PLATFORMS",
    )
    return {key: os.environ.get(key) for key in keys}


def _digest_json(payload) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest_data_files(files: dict) -> str:
    """The frozen data-digest recipe: sha256(json.dumps(files, sort_keys=True)).

    The frozen confirmation MANIFEST records this exact recipe; using it (and
    not a compact form) is what makes the expected ``9db3efec...`` check
    meaningful.
    """
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def cell_tag(config: str, origin: str, seed: int, starts: int) -> str:
    """Deterministic artifact tag for one (config, origin) cell."""
    return f"{config}__{origin}__seed{int(seed)}__starts{int(starts)}".replace("/", "_")


def design_digest() -> str:
    """Verify and return the pre-registered design sha256."""
    design = BUNDLE_DIR / "MULTISTART.md"
    sidecar = BUNDLE_DIR / "MULTISTART.sha256"
    if not design.exists() or not sidecar.exists():
        raise SystemExit(
            "Refusing to run: the pre-registered design is missing "
            f"({design} / {sidecar}). Commit it before any real fit."
        )
    actual = _sha256(design)
    stored = sidecar.read_text().split()[0] if sidecar.read_text().strip() else ""
    if actual != stored:
        raise SystemExit(
            "Refusing to run: MULTISTART.md does not match MULTISTART.sha256 "
            f"({actual} != {stored}). Re-registering a design after results "
            "would be a protocol change."
        )
    return actual


def frozen_origins() -> list[str]:
    frozen = common.load_confirmation_origins(PROTOCOL_DIR)
    return frozen["origin"].dt.strftime("%Y-%m-%d").tolist()


def _data_dir() -> Path:
    return Path(__file__).resolve().parent / "data"


def data_digest() -> dict:
    sidecar = _data_dir() / "data_sha256.json"
    if not sidecar.exists():
        raise SystemExit(f"Refusing to run: missing data digest {sidecar}")
    payload = common.load_json(sidecar)
    digest = _digest_data_files(payload["files"])
    return {
        "digest": digest,
        "n_files": len(payload["files"]),
        "sha256_sidecar": _sha256(sidecar),
    }


def source_paths(origin: str, cache_dir: Path) -> dict[str, Path]:
    seed = runner.source_seed_for(origin)
    tag = f"source__{origin}__nuts__seed{seed}".replace("/", "_")
    return {
        "tag": tag,
        "pkl": cache_dir / f"{tag}.pkl",
        "json": cache_dir / f"{tag}.json",
        "fit_info": cache_dir / f"{tag}.fit_info.json",
    }


def load_cached_source(origin: str, cache_dir: Path) -> tuple[runner.SourceRef, dict]:
    """Load the frozen cached NUTS source; never fit one here."""
    paths = source_paths(origin, cache_dir)
    for key in ("pkl", "json"):
        if not paths[key].exists():
            raise SystemExit(
                f"Refusing to run: cached source missing for {origin}: "
                f"{paths[key]}. This stage never re-fits a source."
            )
    with open(paths["pkl"], "rb") as fh:
        trace = pickle.load(fh)
    t_scale = runner._load_t_scale(paths["json"].read_text())
    fit_info = common.load_json(paths["fit_info"]) if paths["fit_info"].exists() else {}
    digests = {
        key: _sha256(paths[key])
        for key in ("pkl", "json", "fit_info")
        if paths[key].exists()
    }
    return (
        runner.SourceRef(trace=trace, t_scale_params=t_scale, fit_info=fit_info),
        {"tag": paths["tag"], **digests},
    )


# ---------------------------------------------------------------------------
# Plan (written before any fit)
# ---------------------------------------------------------------------------


def build_plan(starts: int = STARTS) -> dict:
    """Enumerate the frozen 96 cells and their 5 start seeds.

    Config-major order fixes ``config_index`` (the index in the frozen
    ``CONFIRMATION_CONFIGS`` tuple) and therefore ``seed_for(origin, config)``
    exactly as the confirmation run used it.  No fitting happens here.
    """
    origins = frozen_origins()
    cells: list[dict] = []
    index = 0
    for config_index, config in enumerate(CONFIRMATION_CONFIGS):
        for origin_index, origin in enumerate(origins):
            seed = int(runner.seed_for(origin_index, config_index))
            start_specs = []
            for start_index in range(starts):
                start_seed = (
                    seed if start_index == 0 else int(map_start_seed(seed, start_index))
                )
                start_specs.append({"start_index": start_index, "seed": start_seed})
            cells.append(
                {
                    "cell_index": index,
                    "config": config,
                    "config_index": config_index,
                    "origin": origin,
                    "origin_index": origin_index,
                    "seed": seed,
                    "tag": cell_tag(config, origin, seed, starts),
                    "starts": start_specs,
                }
            )
            index += 1
    return {
        "schema": "vangja-map-multistart-plan-1.0",
        "task_id": TASK_ID,
        "study": STUDY,
        "stage": STAGE,
        "design_path": "fixed_case_studies/map_multistart/MULTISTART.md",
        "n_cells": len(cells),
        "n_configs": len(CONFIRMATION_CONFIGS),
        "n_origins": len(origins),
        "configs": list(CONFIRMATION_CONFIGS),
        "origins": origins,
        "starts": int(starts),
        "seed_policy": {
            "base_seed": common.BASE_SEED,
            "cell_seed": "seed_for(origin_index, config_index)",
            "source_seed": "source_seed_for(origin) (one cached NUTS source per origin)",
            "start_seed_0": "cell seed (frozen single-start reproduction)",
            "start_seed_k": "map_start_seed(cell_seed, k)",
        },
        "start_scheme": {
            "start_0": "frozen analytic initvals + cell seed",
            "starts_1_to_4": "declared seeded perturbation of the same initvals",
        },
        "cells": cells,
    }


def plan_manifest(plan: dict, source_cache: Path) -> dict:
    """Deterministic gate-shaped manifest for the plan (no timestamps)."""
    origins = plan["origins"]
    unavailable_sources = {
        origin: str(source_paths(origin, source_cache)["pkl"])
        for origin in origins
        if not source_paths(origin, source_cache)["pkl"].exists()
    }
    return {
        "schema": "vangja-map-multistart-plan-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "study": STUDY,
        "design": {
            "path": plan["design_path"],
            "sha256": design_digest(),
        },
        "plan_digest": _digest_json(plan),
        "code": {
            "plan_code_note": (
                "the plan pins the runner, definition and registry by "
                "sha256; it is generated from and committed with that exact "
                "stage (no commit sha is recorded here because the plan "
                "commit moves HEAD)"
            ),
            "definition_sha256": _sha256(DEFINITION_PATH),
            "stage_sha256": _sha256(Path(__file__).resolve()),
            "config_sha256": _sha256(CONFIG_PATH),
            "config_sha256_expected": FROZEN_CONFIG_SHA,
            "vangja_version": vangja.__version__,
        },
        "environment": common.environment_info(),
        "inputs": {
            "confirmation_origins_sha256": _sha256(
                PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv"
            ),
            "confirmation_origins_sidecar_sha256": _sha256(
                PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256"
            ),
            "cells_csv_sha256": _sha256(CELLS_CSV),
            "data": data_digest(),
            "data_digest_expected": FROZEN_DATA_DIGEST,
            "source_cache": {
                "n_missing": len(unavailable_sources),
                "missing": unavailable_sources,
            },
        },
        "counts": {
            "cells": plan["n_cells"],
            "configs": plan["n_configs"],
            "origins": plan["n_origins"],
            "starts": plan["starts"],
            "start_rows": plan["n_cells"] * plan["starts"],
        },
    }


def write_plan(out_dir: Path, source_cache: Path, starts: int = STARTS) -> dict:
    plan = build_plan(starts)
    manifest = plan_manifest(plan, source_cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "plan.json"
    manifest_path = out_dir / "plan_manifest.json"
    _atomic_write_json(plan_path, plan)
    _atomic_write_json(manifest_path, manifest)
    print(f"[plan] {plan['n_cells']} cells x {plan['starts']} starts -> {plan_path}")
    print(f"[plan] plan sha256          {_sha256(plan_path)}")
    print(f"[plan] plan manifest sha256 {_sha256(manifest_path)}")
    return {
        "plan": plan,
        "plan_sha256": _sha256(plan_path),
        "manifest_sha256": _sha256(manifest_path),
    }


# ---------------------------------------------------------------------------
# Preflight (no fit until every frozen input is present)
# ---------------------------------------------------------------------------


def preflight(source_cache: Path) -> dict:
    design_sha = design_digest()
    config_sha = _sha256(CONFIG_PATH)
    if config_sha != FROZEN_CONFIG_SHA:
        raise SystemExit(
            "Refusing to run: fixed_case_studies/stocks/config.py sha256 "
            f"{config_sha} != frozen {FROZEN_CONFIG_SHA}"
        )
    origins = frozen_origins()  # verifies CONFIRMATION_ORIGINS.csv + sidecar
    data = data_digest()
    if data["digest"] != FROZEN_DATA_DIGEST:
        raise SystemExit(
            "Refusing to run: frozen stocks data digest "
            f"{data['digest']} != {FROZEN_DATA_DIGEST}"
        )
    missing: list[str] = []
    source_digests: dict[str, dict] = {}
    for origin in origins:
        universe = _data_dir() / "universe" / f"universe_{origin}.csv"
        if not universe.exists():
            missing.append(str(universe))
        paths = source_paths(origin, source_cache)
        for key in ("pkl", "json"):
            if not paths[key].exists():
                missing.append(str(paths[key]))
        if paths["pkl"].exists() and paths["json"].exists():
            source_digests[origin] = {
                key: _sha256(paths[key])
                for key in ("pkl", "json", "fit_info")
                if paths[key].exists()
            }
    if not CELLS_CSV.exists():
        missing.append(str(CELLS_CSV))
    # The sidecar digest above only proves the *recorded* mapping; verify the
    # files themselves so the loader can never silently re-download a missing
    # ticker and fit different bytes under the frozen digest.
    data_files = common.load_json(_data_dir() / "data_sha256.json")["files"]
    missing_data: list[str] = []
    mismatched_data: list[str] = []
    for name, expected in data_files.items():
        path = _data_dir() / "tickers" / name
        if not path.exists():
            missing_data.append(name)
        elif _sha256(path) != expected:
            mismatched_data.append(name)
    if missing_data or mismatched_data:
        raise SystemExit(
            "Refusing to run: the frozen price panel is incomplete or "
            f"modified ({len(missing_data)} missing, "
            f"{len(mismatched_data)} mismatched of {len(data_files)}):\n"
            "  missing: "
            + ", ".join(missing_data[:10])
            + "\n  mismatched: "
            + ", ".join(mismatched_data[:10])
        )
    if missing:
        raise SystemExit(
            "Refusing to run: missing frozen inputs (never fetched, never "
            "re-fit by this stage):\n  " + "\n  ".join(missing)
        )
    return {
        "design_sha256": design_sha,
        "config_sha256": config_sha,
        "origins": origins,
        "data": data,
        "source_cache": source_digests,
        "cells_csv_sha256": _sha256(CELLS_CSV),
    }


# ---------------------------------------------------------------------------
# Distinctness / variability (pre-registered in MULTISTART.md)
# ---------------------------------------------------------------------------


def relative_solution_distance(a: np.ndarray, b: np.ndarray) -> float:
    """``||a-b||_2 / (1 + max(||a||_2, ||b||_2))``."""
    denominator = 1.0 + max(float(np.linalg.norm(a)), float(np.linalg.norm(b)))
    return float(np.linalg.norm(a - b) / denominator)


def cluster_solutions(
    vectors: list[np.ndarray],
    usable: list[bool] | None = None,
    tol: float = DISTINCT_REL_TOL,
) -> dict:
    """Count distinct final solutions among usable starts.

    A start is usable only when its objective and parameter vector are finite
    and its optimizer status is 0 (``MULTISTART.md`` §4).  Unusable starts are
    recorded (``cluster_ids`` null) but never merged into a cluster; with fewer
    than two usable starts the distinct count is ``None`` (no evidence).
    """
    n = len(vectors)
    usable = [True] * n if usable is None else list(usable)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    distances = [[None] * n for _ in range(n)]
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if not (usable[i] and usable[j]):
                continue
            d = relative_solution_distance(vectors[i], vectors[j])
            distances[i][j] = distances[j][i] = d
            pairs.append(d)
            if d <= tol:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    roots: dict[int, int] = {}
    cluster_ids: list[int | None] = []
    for i in range(n):
        if not usable[i]:
            cluster_ids.append(None)
            continue
        root = find(i)
        if root not in roots:
            roots[root] = len(roots)
        cluster_ids.append(roots[root])
    usable_count = int(sum(usable))
    return {
        "tolerance": float(tol),
        "n_starts_usable": usable_count,
        "n_distinct": len(roots) if usable_count >= 2 else None,
        "cluster_ids": cluster_ids,
        "pairwise_rel_dist": distances,
        "min_pairwise_rel_dist": min(pairs) if pairs else None,
        "max_pairwise_rel_dist": max(pairs) if pairs else None,
    }


def _unit_forecast_ranges(
    model, forecasts: list[pd.DataFrame], test_df: pd.DataFrame
) -> dict[str, float]:
    """Max across-horizon range of the forecasts per unit, in scaled units."""
    scale = model.y_scale_params
    if "y_min" in scale and "y_max" in scale:
        span = float(scale["y_max"] - scale["y_min"])
    else:  # individual scaling: per-unit span from the model's own params
        span = None
    ranges: dict[str, float] = {}
    for code, name in model.groups_.items():
        if name in common.CONTEXT_SERIES:
            continue
        columns = [f"yhat_{code}" for _ in forecasts]
        dates = test_df[test_df["series"] == name][["ds"]].sort_values("ds")
        matrix = []
        for frame, column in zip(forecasts, columns):
            if column not in frame.columns:
                matrix = []
                break
            merged = dates.merge(frame[["ds", column]], on="ds", how="inner")
            if merged.empty:
                matrix = []
                break
            matrix.append(merged[column].to_numpy(dtype=float))
        if not matrix:
            continue
        stacked = np.vstack(matrix)
        unit_span = span
        if unit_span is None:
            y_min, y_max = common.per_series_scale_params(model)[name]
            unit_span = float(y_max - y_min) or 1.0
        if unit_span == 0:
            unit_span = 1.0
        ranges[name] = float(
            np.max(stacked.max(axis=0) - stacked.min(axis=0)) / unit_span
        )
    return ranges


def forecast_variability(
    unit_frames: list[pd.DataFrame],
    forecasts: list[pd.DataFrame],
    model,
    test_df: pd.DataFrame,
) -> dict:
    """Descriptive across-start variability on the frozen Relative MAE.

    Units excluded by the frozen denominator rule have ``rel_mae = NaN`` by
    construction; they are counted as excluded, never as scored.  All
    statistics are nan-aware and the per-unit forecast ranges are returned
    separately so the cell payload can keep them.
    """
    per_unit = [frame.set_index("series")["rel_mae"] for frame in unit_frames]
    excluded = [frame.set_index("series")["excluded"] for frame in unit_frames]
    all_units = sorted(set().union(*[set(frame.index) for frame in per_unit]))
    complete_units = sorted(set.intersection(*[set(frame.index) for frame in per_unit]))
    missing_units = sorted(set(all_units) - set(complete_units))
    excluded_units = {name for name in complete_units if bool(excluded[0].loc[name])}
    unit_ranges = {}
    changed = 0
    for name in complete_units:
        if name in excluded_units:
            continue
        values = np.asarray([float(frame.loc[name]) for frame in per_unit], dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        spread = float(finite.max() - finite.min())
        unit_ranges[name] = spread
        if spread > FORECAST_CHANGE_TOL:
            changed += 1
    ranges = list(unit_ranges.values())
    forecast_ranges = _unit_forecast_ranges(model, forecasts, test_df)
    unit_zero = unit_frames[0]
    zero_scored = int((~unit_zero["excluded"].astype(bool)).sum())
    return {
        "n_units_total": len(all_units),
        "n_units_start0": zero_scored,
        "n_units_scored": len(unit_ranges),
        "n_units_excluded": len(excluded_units),
        "n_units_missing": len(missing_units),
        "n_units_rel_mae_changed": int(changed),
        "rel_mae_range_unit_median": float(np.median(ranges)) if ranges else None,
        "rel_mae_range_unit_max": float(np.max(ranges)) if ranges else None,
        "n_units_forecast_changed": int(
            sum(1 for value in forecast_ranges.values() if value > FORECAST_CHANGE_TOL)
        ),
        "forecast_abs_range_unit_median_scaled": (
            float(np.median(list(forecast_ranges.values())))
            if forecast_ranges
            else None
        ),
        "forecast_abs_range_unit_max_scaled": (
            float(np.max(list(forecast_ranges.values()))) if forecast_ranges else None
        ),
        "forecast_change_tolerance": FORECAST_CHANGE_TOL,
        "unit_forecast_ranges_scaled": forecast_ranges,
    }


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------


def cell_paths(run_dir: Path, tag: str) -> dict[str, Path]:
    return {
        "json": run_dir / "cells" / f"cell_{tag}.json",
        "starts": run_dir / "cells" / f"starts_{tag}.csv",
        "units": run_dir / "cells" / f"units_{tag}.csv",
    }


def cell_complete(run_dir: Path, tag: str, starts: int = STARTS) -> bool:
    paths = cell_paths(run_dir, tag)
    if not paths["json"].exists() or not paths["starts"].exists():
        return False
    try:
        payload = common.load_json(paths["json"])
    except (OSError, ValueError):
        return False
    return (
        payload.get("status") == "ok"
        and int(payload.get("n_starts", -1)) == int(starts)
        and paths["units"].exists()
    )


def _finish_cell(
    cell: dict,
    model,
    cell_cfg,
    unit_frames: list[pd.DataFrame],
    forecasts: list[pd.DataFrame],
    test_df: pd.DataFrame,
    source_meta: dict,
    availability: dict,
    starts: int,
    elapsed: float,
    run_dir: Path,
) -> dict:
    records = model.fit_info["map_multistart"]
    selected = int(model.fit_info["map_selected_start"])
    vectors = [map_parameter_vector(point) for point in model.map_starts_approx]
    usable = [
        bool(
            rec.get("fun") is not None
            and np.isfinite(rec["fun"])
            and not rec.get("x_has_nonfinite")
            and rec.get("status") == 0
        )
        for rec in records
    ]
    distinct = cluster_solutions(vectors, usable)
    aggregates = [common.aggregate_rel_mae(frame) for frame in unit_frames]
    medians = [agg["median"] for agg in aggregates]
    funs = [rec.get("fun") for rec in records]
    finite_funs = [float(fun) for fun in funs if fun is not None and np.isfinite(fun)]
    variability = forecast_variability(unit_frames, forecasts, model, test_df)
    unit_forecast_ranges = variability.pop("unit_forecast_ranges_scaled", {})

    start_rows = []
    for record, aggregate, median in zip(records, aggregates, medians):
        start_rows.append(
            {
                "config": cell["config"],
                "config_index": cell["config_index"],
                "origin": cell["origin"],
                "origin_index": cell["origin_index"],
                "seed": cell["seed"],
                "tag": cell["tag"],
                "start_index": record["start_index"],
                "start_seed": record["seed"],
                "initval_origin": record["initval_origin"],
                "initval_digest": record["initval_digest"],
                "initval_n_params": record["initval_summary"]["n_params"],
                "initval_mean": record["initval_summary"]["mean"],
                "initval_min": record["initval_summary"]["min"],
                "initval_max": record["initval_summary"]["max"],
                "status": record["status"],
                "success": record["success"],
                "fun": record["fun"],
                "jac_l2": record["jac_l2"],
                "nit": record["nit"],
                "nfev": record["nfev"],
                "njev": record["njev"],
                "message": record["message"],
                "x_l2": record["x_l2"],
                "n_params": record["n_params"],
                "x_digest": record["x_digest"],
                "x_abs_max": record["x_abs_max"],
                "n_at_transform_boundary": record["n_at_transform_boundary"],
                "x_has_nonfinite": record["x_has_nonfinite"],
                "n_warnings": len(record["warnings"]),
                "warnings": " | ".join(record["warnings"])[:500],
                "selected": record["start_index"] == selected,
                "rel_mae_median": median,
                "n_units": aggregate["n_units"],
                "n_units_excluded": aggregate["n_excluded"],
            }
        )
    starts_frame = pd.DataFrame(start_rows)
    units_frame = pd.concat(unit_frames, ignore_index=True)
    units_frame["start_index"] = np.repeat(
        np.arange(starts), [len(frame) for frame in unit_frames]
    )

    payload = {
        "schema": "vangja-map-multistart-cell-1.0",
        "status": "ok",
        "study": STUDY,
        "stage": STAGE,
        "task_id": TASK_ID,
        "config": cell["config"],
        "config_index": cell["config_index"],
        "origin": cell["origin"],
        "origin_index": cell["origin_index"],
        "seed": cell["seed"],
        "tag": cell["tag"],
        "starts": int(starts),
        "n_starts": len(records),
        "selected_start": selected,
        "fun_start0": funs[0] if funs else None,
        "fun_best": float(min(finite_funs)) if finite_funs else None,
        "objective_gap_start0_minus_best": (
            float(funs[0] - min(finite_funs))
            if funs and funs[0] is not None and finite_funs
            else None
        ),
        "fun_range": (
            float(max(finite_funs) - min(finite_funs)) if finite_funs else None
        ),
        "n_nonfinite_fun": int(len(funs) - len(finite_funs)),
        "n_status_nonzero": int(
            sum(1 for rec in records if rec.get("status") not in (0.0, 0, None))
        ),
        "n_at_transform_boundary_total": int(
            sum(
                rec["n_at_transform_boundary"]
                for rec in records
                if rec["n_at_transform_boundary"] is not None
            )
        ),
        "n_at_transform_boundary_unmeasured": int(
            sum(1 for rec in records if rec["n_at_transform_boundary"] is None)
        ),
        "n_starts_with_warnings": int(sum(1 for rec in records if rec["warnings"])),
        "distinct_solutions": distinct,
        "forecast_variability": variability,
        "unit_forecast_ranges_scaled": unit_forecast_ranges,
        "start_summary": {
            "rel_mae_median_start0": medians[0] if medians else None,
            "rel_mae_median_best": medians[selected] if medians else None,
            "delta_median_best_minus_start0": (
                float(medians[selected] - medians[0])
                if medians and medians[0] is not None and medians[selected] is not None
                else None
            ),
            "delta_median_note": (
                "best-of-5 by training objective, optimistically biased; a "
                "descriptive diagnostic, never an accuracy benefit"
            ),
        },
        "source": source_meta,
        "availability": availability,
        "fit": {
            "commit": common.commit_sha(ROOT),
            "environment": common.environment_info(),
            "thread_env": thread_env(),
            "elapsed_seconds": float(elapsed),
            "map_starts": int(starts),
        },
        "files": {
            "starts": cell_paths(run_dir, cell["tag"])["starts"].name,
            "units": cell_paths(run_dir, cell["tag"])["units"].name,
        },
    }
    paths = cell_paths(run_dir, cell["tag"])
    _atomic_write_csv(paths["units"], units_frame)
    _atomic_write_csv(paths["starts"], starts_frame)
    _atomic_write_json(paths["json"], payload)
    return payload


def run_cell(
    cell: dict,
    *,
    smp_train: pd.DataFrame,
    stocks_train: pd.DataFrame,
    stocks_test: pd.DataFrame,
    availability: dict,
    source: runner.SourceRef,
    source_meta: dict,
    run_dir: Path,
    starts: int,
    horizon: int,
    progressbar: bool = False,
) -> dict:
    """Fit one cell with ``map_starts`` and record per-start diagnostics."""
    cell_cfg = stock_config.CONFIGS[cell["config"]]
    model = runner.build_target_model(cell_cfg)
    kwargs = {
        "scaler": "maxabs",
        "method": "mapx",
        "scale_mode": "complete",
        "sigma_pool_type": "individual",
        "t_scale_params": source.t_scale_params,
        "random_seed": cell["seed"],
        "progressbar": progressbar,
        "map_starts": int(starts),
    }
    if cell_cfg.tune_method is not None:
        kwargs["idata"] = source.trace
    if cell_cfg.include_context_group:
        kwargs["include_source_in_target"] = True
        kwargs["source_data"] = smp_train
    start_time = time.time()
    model.fit(stocks_train, **kwargs)
    elapsed = time.time() - start_time

    if model.map_starts_approx is None or len(model.map_starts_approx) != starts:
        raise RuntimeError(
            f"multi-start record missing: expected {starts} starts, got "
            f"{None if model.map_starts_approx is None else len(model.map_starts_approx)}"
        )

    unit_frames: list[pd.DataFrame] = []
    forecasts: list[pd.DataFrame] = []
    for start_index in range(starts):
        model.map_approx = model.map_starts_approx[start_index]
        forecast = model.predict(
            horizon=runner.forecast_horizon(cell["origin"], horizon, model)
        )
        unit = common.unit_metrics(
            model,
            stocks_test,
            forecast,
            origin=cell["origin"],
            config=cell["config"],
            stage=STAGE,
        )
        unit_frames.append(unit)
        forecasts.append(forecast)

    # Leave the model at the delivered (selected) point; the loop above moved
    # it across starts.  fit_info["map_diagnostics"] already describes it.
    model.map_approx = model.map_starts_approx[
        int(model.fit_info["map_selected_start"])
    ]

    return _finish_cell(
        cell,
        model,
        cell_cfg,
        unit_frames,
        forecasts,
        stocks_test,
        source_meta,
        availability,
        starts,
        elapsed,
        run_dir,
    )


# ---------------------------------------------------------------------------
# Run (resumable, one checkpoint per cell)
# ---------------------------------------------------------------------------


def _on_sigusr1(signum, frame):  # pragma: no cover - exercised by the smoke test
    _STOP_REQUESTED["value"] = True
    print(
        "[map_multistart] SIGUSR1 received: finishing the current cell, "
        "flushing checkpoints and exiting 99",
        flush=True,
    )


def run(
    source_cache: Path,
    run_dir: Path,
    *,
    starts: int = STARTS,
    horizon: int = stock_config.HORIZON_DAYS,
    origins: list[str] | None = None,
    configs: list[str] | None = None,
    max_new_cells: int | None = None,
    progressbar: bool = False,
    progress_file: Path | None = None,
) -> int:
    preflight(source_cache)
    plan = build_plan(starts)
    selected_origins = origins or plan["origins"]
    selected_configs = configs or plan["configs"]
    unknown = set(selected_origins) - set(plan["origins"])
    if unknown:
        raise SystemExit(
            f"origins not in the frozen confirmation file: {sorted(unknown)}"
        )
    unknown_configs = set(selected_configs) - set(plan["configs"])
    if unknown_configs:
        raise SystemExit(
            f"configs not in the frozen confirmation panel: {sorted(unknown_configs)}"
        )

    cells_by_origin: dict[str, list[dict]] = {}
    for cell in plan["cells"]:
        if cell["config"] not in selected_configs:
            continue
        cells_by_origin.setdefault(cell["origin"], []).append(cell)

    expected_cells = sum(
        len(cells_by_origin[o]) for o in selected_origins if o in cells_by_origin
    )
    if progress_file is not None:
        # The local runner passes the progress path in the experiment record
        # but does not export VANGJA_PROGRESS_FILE into the child, so the
        # stage sets it and writes the same marker the pipeline/watchdog uses.
        os.environ["VANGJA_PROGRESS_FILE"] = str(progress_file)
        os.environ["VANGJA_PROGRESS_TOTAL"] = str(expected_cells)
        common.progress_start(STAGE, expected_cells)
    completed_before = sum(
        1
        for o in selected_origins
        for cell in cells_by_origin.get(o, [])
        if cell_complete(run_dir, cell["tag"], starts)
    )
    print(
        f"[map_multistart] run dir {run_dir} | {expected_cells} cells selected "
        f"({len(selected_configs)} configs x {len(selected_origins)} origins) x "
        f"{starts} starts | {completed_before} already complete",
        flush=True,
    )

    new_cells = 0
    failed = 0
    signal.signal(signal.SIGUSR1, _on_sigusr1)
    for origin in selected_origins:
        cells = cells_by_origin.get(origin, [])
        pending = [
            cell for cell in cells if not cell_complete(run_dir, cell["tag"], starts)
        ]
        if not pending:
            continue
        if max_new_cells is not None and new_cells >= max_new_cells:
            break
        universe = runner.get_universe_for_origin(origin, require_frozen=True)
        source, source_meta = load_cached_source(origin, source_cache)
        smp_train, _smp_test, stocks_train, stocks_test, availability = (
            runner.load_origin_data(origin, universe, horizon_days=horizon)
        )
        stocks_train, stocks_test = runner.rescale_dataset(
            smp_train, stocks_train, stocks_test
        )
        for cell in pending:
            if max_new_cells is not None and new_cells >= max_new_cells:
                break
            cell_started = time.time()
            try:
                payload = run_cell(
                    cell,
                    smp_train=smp_train,
                    stocks_train=stocks_train,
                    stocks_test=stocks_test,
                    availability=availability,
                    source=source,
                    source_meta=source_meta,
                    run_dir=run_dir,
                    starts=starts,
                    horizon=horizon,
                    progressbar=progressbar,
                )
                new_cells += 1
                print(
                    f"[map_multistart] {cell['config']} :: {origin} :: "
                    f"seed {cell['seed']} | {payload['n_starts']} starts | "
                    f"distinct {payload['distinct_solutions']['n_distinct']} | "
                    f"{time.time() - cell_started:.1f}s",
                    flush=True,
                )
            except Exception as err:  # noqa: BLE001 - record every failure
                failed += 1
                common.record_failure(
                    run_dir,
                    study=STUDY,
                    stage=STAGE,
                    origin=origin,
                    config=cell["config"],
                    seed=cell["seed"],
                    error=err,
                    traceback_text=traceback.format_exc(),
                )
                print(
                    f"[map_multistart] FAILED {cell['config']} :: {origin}: "
                    f"{type(err).__name__}: {err}",
                    flush=True,
                )
            finally:
                common.release_fit_memory()
            common.progress_tick(cell["tag"])
            if _STOP_REQUESTED["value"]:
                common.progress_finish("interrupted", exit_code=99)
                print(
                    "[map_multistart] interrupted after a checkpointed cell", flush=True
                )
                return 99

    if max_new_cells is not None and new_cells >= max_new_cells:
        common.progress_finish("finished", stopped_after_max_new_cells=True)
        print(
            f"[map_multistart] stopped after {new_cells} new cell(s) "
            "(--max-new-cells); checkpointed cells are reused by --resume",
            flush=True,
        )
        return 0
    missing = [
        cell["tag"]
        for origin in selected_origins
        for cell in cells_by_origin.get(origin, [])
        if not cell_complete(run_dir, cell["tag"], starts)
    ]
    if missing:
        common.progress_finish("failed", missing=len(missing))
        print(f"[map_multistart] {len(missing)} cell(s) not complete:", flush=True)
        for tag in missing[:20]:
            print(f"  - {tag}", flush=True)
        return 1
    common.progress_finish("finished")
    print(
        f"[map_multistart] all {expected_cells} selected cells complete "
        f"({new_cells} fit in this invocation, {failed} failed)",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Collect / seal (committed thin bundle; payloads stay in the results tree)
# ---------------------------------------------------------------------------


FAILURE_REASONS = ("nonfinite_fun", "nonfinite_x", "abnormal_status")

# The declared anomaly vocabulary (``cell_anomaly_reasons``).  The README
# renders the observed and the not-observed reasons from the recorded rows, so
# a token that never occurs is never presented as an observation.
ANOMALY_REASON_VOCAB = (
    "nonfinite_fun",
    "nonfinite_x",
    "abnormal_status",
    "distinct_solutions",
    "not_enough_converged_starts",
    "transform_boundary",
)


def cell_anomaly_reasons(payload: dict) -> list[str]:
    """Pre-declared anomaly reasons for one cell (MULTISTART.md §6/§7).

    ``nonfinite_fun``/``nonfinite_x``/``abnormal_status`` are representative
    optimizer *failures*; ``distinct_solutions`` and ``transform_boundary``
    are anomalies that are reported but not failures.  The list can be empty.
    """
    reasons = []
    start_records = payload.get("_start_rows", [])
    if int(payload.get("n_nonfinite_fun", 0)) > 0:
        reasons.append("nonfinite_fun")
    if any(bool(row.get("x_has_nonfinite")) for row in start_records):
        reasons.append("nonfinite_x")
    if any(
        row.get("status") is not None and float(row["status"]) != 0.0
        for row in start_records
    ):
        reasons.append("abnormal_status")
    n_distinct = payload.get("distinct_solutions", {}).get("n_distinct")
    if n_distinct is not None and int(n_distinct) > 1:
        reasons.append("distinct_solutions")
    if n_distinct is None:
        reasons.append("not_enough_converged_starts")
    if int(payload.get("n_at_transform_boundary_total", 0)) > 0:
        reasons.append("transform_boundary")
    return reasons


def _anomaly_reason_counts(anomaly_rows: list[dict]) -> dict[str, int]:
    """Count the reason tokens actually recorded in ``anomalies.csv`` rows."""
    counts: dict[str, int] = {}
    for row in anomaly_rows:
        for token in str(row.get("reasons") or "").split():
            counts[token] = counts.get(token, 0) + 1
    return counts


def _load_cell_payloads(run_dir: Path) -> list[dict]:
    payloads = []
    for path in sorted((run_dir / "cells").glob("cell_*.json")):
        payload = common.load_json(path)
        if payload.get("status") == "ok":
            payloads.append(payload)
    return payloads


def _frozen_tag(payload: dict) -> str:
    return f"{payload['config']}__{payload['origin']}__seed{payload['seed']}"


def _reproduction_rows(
    payloads: list[dict], frozen_dir: Path | None, run_dir: Path
) -> pd.DataFrame:
    """Start-0 vs frozen cell records, with pre-declared tolerances.

    ``n_units`` and the exclusion count come from the committed
    ``confirmation/cells.csv``; ``fun``/``x_l2``/``jac_l2`` and the per-unit
    Relative MAE come from the frozen cell manifests/units when the
    machine-local frozen results tree is reachable.  An unreachable
    comparison is reported as ``not_reachable`` -- never silently dropped and
    never replaced by a different check.
    """
    frozen_cells = pd.read_csv(CELLS_CSV) if CELLS_CSV.exists() else pd.DataFrame()
    rows = []
    for payload in payloads:
        frozen = None
        frozen_units_path = None
        manifest_sha = None
        units_sha = None
        if frozen_dir is not None:
            tag = _frozen_tag(payload)
            manifest_path = frozen_dir / f"manifest_{tag}.json"
            frozen_units_path = frozen_dir / f"units_{tag}.csv"
            if manifest_path.exists():
                manifest_sha = _sha256(manifest_path)
            if frozen_units_path is not None and frozen_units_path.exists():
                units_sha = _sha256(frozen_units_path)
            if manifest_path.exists():
                manifest = common.load_json(manifest_path)
                diag = (manifest.get("fit_info") or {}).get("map_diagnostics") or {}
                frozen = {
                    "fun": diag.get("fun"),
                    "x_l2": diag.get("x_l2"),
                    "jac_l2": diag.get("jac_l2"),
                    "manifest": manifest_path.name,
                }
        start_rows = payload.get("_start_rows", [])
        start0 = next(
            (row for row in start_rows if int(row.get("start_index", -1)) == 0), {}
        )
        cells_row = None
        if not frozen_cells.empty:
            match = frozen_cells[
                (frozen_cells["config"] == payload["config"])
                & (frozen_cells["origin"] == payload["origin"])
            ]
            if not match.empty:
                cells_row = match.iloc[0]

        unit_max_abs = None
        exclusion_mismatches = None
        if frozen_units_path is not None and frozen_units_path.exists():
            observed_units = pd.read_csv(run_dir / "cells" / payload["files"]["units"])
            observed_units = observed_units[observed_units["start_index"] == 0][
                ["series", "rel_mae"]
            ]
            frozen_units = pd.read_csv(frozen_units_path)[["series", "rel_mae"]]
            merged = observed_units.merge(
                frozen_units, on="series", suffixes=("_obs", "_frozen")
            )
            obs = merged["rel_mae_obs"].to_numpy(dtype=float)
            exp = merged["rel_mae_frozen"].to_numpy(dtype=float)
            both = np.isfinite(obs) & np.isfinite(exp)
            unit_max_abs = (
                float(np.max(np.abs(obs[both] - exp[both]))) if both.any() else 0.0
            )
            exclusion_mismatches = int(np.sum(np.isnan(obs) ^ np.isnan(exp)))

        variability = payload.get("forecast_variability", {})
        comparisons = [
            (
                "fun",
                payload.get("fun_start0"),
                None if frozen is None else frozen.get("fun"),
                REPRO_FUN_REL_TOL,
                "rel",
            ),
            (
                "x_l2",
                start0.get("x_l2"),
                None if frozen is None else frozen.get("x_l2"),
                REPRO_X_L2_REL_TOL,
                "rel",
            ),
            (
                "jac_l2",
                start0.get("jac_l2"),
                None if frozen is None else frozen.get("jac_l2"),
                REPRO_JAC_L2_REL_TOL,
                "rel",
            ),
            (
                "median_rel_mae",
                payload.get("start_summary", {}).get("rel_mae_median_start0"),
                None if cells_row is None else float(cells_row["median_rel_mae"]),
                REPRO_MEDIAN_ABS_TOL,
                "abs",
            ),
            (
                "n_units",
                variability.get("n_units_start0"),
                None if cells_row is None else float(cells_row["n_units"]),
                0.0,
                "abs",
            ),
            (
                "n_units_excluded",
                variability.get("n_units_excluded"),
                None if cells_row is None else float(cells_row["n_excluded"]),
                0.0,
                "abs",
            ),
            (
                "unit_rel_mae_max_abs",
                unit_max_abs,
                0.0 if unit_max_abs is not None else None,
                REPRO_UNIT_REL_TOL,
                "abs",
            ),
            (
                "unit_rel_mae_exclusion_mismatches",
                exclusion_mismatches,
                0.0 if exclusion_mismatches is not None else None,
                0.0,
                "abs",
            ),
        ]
        for name, seen, expected, tol, mode in comparisons:
            if name == "unit_rel_mae_max_abs":
                # Not a frozen value: the expected value is 0.0, i.e. the
                # observed/frozen per-unit Relative MAE vectors must agree
                # exactly within REPRO_UNIT_REL_TOL.  Label it so the recorded
                # "frozen" column is not read as a frozen quantity.
                source = "self-consistency (max |observed-frozen| must be 0)"
                source_sha = None
            elif name.startswith("unit_rel_mae"):
                source = frozen_units_path.name if units_sha is not None else None
                source_sha = units_sha
            elif name in ("fun", "x_l2", "jac_l2"):
                source = None if manifest_sha is None else manifest_path.name
                source_sha = manifest_sha
            else:
                source = (
                    "fixed_case_studies/confirmation/cells.csv"
                    if cells_row is not None
                    else None
                )
                source_sha = _sha256(CELLS_CSV) if cells_row is not None else None
            row = {
                "config": payload["config"],
                "origin": payload["origin"],
                "seed": payload["seed"],
                "comparison": name,
                "observed": seen,
                "frozen": expected,
                "tolerance": tol,
                "tolerance_mode": mode,
                "frozen_source": source,
                "frozen_source_sha256": source_sha,
            }
            if seen is None or expected is None:
                row["status"] = "not_reachable"
                row["abs_diff"] = None
                row["rel_diff"] = None
            else:
                abs_diff = abs(float(seen) - float(expected))
                rel_diff = abs_diff / (1.0 + abs(float(expected)))
                row["abs_diff"] = abs_diff
                row["rel_diff"] = rel_diff
                value = rel_diff if mode == "rel" else abs_diff
                row["status"] = "match" if value <= tol else "mismatch"
            rows.append(row)
    return pd.DataFrame(rows)


def _reproduction_reference(
    payloads: list[dict], reproduction: pd.DataFrame, frozen_dir: Path
) -> dict:
    """Describe the bytes the start-0 comparison actually read.

    The frozen results tree is machine-local and can be rewritten after the
    confirmation bundle is sealed (the T-021 section-11 retention run did so).
    A current manifest digest that differs from ``cells.csv`` is reported with
    the commit and fit time that produced it, and the sealed ``units_sha256``
    and ``cells.csv`` comparisons anchor the chain; nothing is repaired by
    re-scoring or by moving a tolerance.
    """
    reference = {
        "manifests_compared": 0,
        "manifests_equal_sealed": 0,
        "manifests_differ_sealed": 0,
        "units_compared": 0,
        "units_equal_sealed": 0,
        "commits": {},
        "fit_started_at": [],
        "sealed_created_at": None,
        "example": None,
        "sealed_cells_comparisons": int(
            reproduction["comparison"]
            .isin(("median_rel_mae", "n_units", "n_units_excluded"))
            .sum()
        ),
    }
    if not CELLS_CSV.exists() or not frozen_dir.exists():
        return reference
    sealed = pd.read_csv(CELLS_CSV)
    needed = {"config", "origin", "seed", "manifest_sha256", "units_sha256"}
    if sealed.empty or not needed <= set(sealed.columns):
        return reference
    if "created_at" in sealed.columns:
        reference["sealed_created_at"] = str(sealed["created_at"].max())
    for payload in payloads:
        tag = _frozen_tag(payload)
        match = sealed[
            (sealed["config"] == payload["config"])
            & (sealed["origin"] == payload["origin"])
        ]
        if match.empty:
            continue
        sealed_row = match.iloc[0]
        manifest_path = frozen_dir / f"manifest_{tag}.json"
        if manifest_path.exists():
            current = _sha256(manifest_path)
            reference["manifests_compared"] += 1
            if current == str(sealed_row["manifest_sha256"]):
                reference["manifests_equal_sealed"] += 1
            else:
                reference["manifests_differ_sealed"] += 1
                manifest = common.load_json(manifest_path)
                commit = manifest.get("commit")
                if commit:
                    reference["commits"][str(commit)] = (
                        reference["commits"].get(str(commit), 0) + 1
                    )
                started = (manifest.get("fit_info") or {}).get("fit_started_at")
                if started and str(started) not in reference["fit_started_at"]:
                    reference["fit_started_at"].append(str(started))
                if reference["example"] is None:
                    reference["example"] = {
                        "config": payload["config"],
                        "origin": payload["origin"],
                        "current": current,
                        "sealed": str(sealed_row["manifest_sha256"]),
                    }
        units_path = frozen_dir / f"units_{tag}.csv"
        if units_path.exists():
            reference["units_compared"] += 1
            if _sha256(units_path) == str(sealed_row["units_sha256"]):
                reference["units_equal_sealed"] += 1
    reference["fit_started_at"].sort()
    return reference


def _provenance_note(reference: dict) -> str:
    """MANIFEST provenance note, including the reproduction reference."""
    note = (
        "payloads were fitted at run_commit_shas; the committed tables were "
        "regenerated by the collector at code_head_sha from those payloads "
        "(the two commits differ by design). tables_digest pins every "
        "generated table; --seal refuses a table that changed after collect."
    )
    if not reference.get("manifests_differ_sealed"):
        return note
    return note + (
        " Start-0 fun/x_l2/jac_l2 comparisons read the results-tree cell "
        "manifests as currently written: "
        f"{reference['manifests_differ_sealed']}/"
        f"{reference['manifests_compared']} differ from the sealed "
        "confirmation/cells.csv manifest_sha256 (the T-021 section-11 "
        "retention re-fit, not a fit by this stage). The current unit "
        "tables equal the sealed units_sha256 in "
        f"{reference['units_equal_sealed']}/{reference['units_compared']} "
        "cells, and the "
        f"{reference['sealed_cells_comparisons']} median_rel_mae/n_units/"
        "n_units_excluded comparisons read the sealed cells.csv. See "
        "README.md 'Provenance of the compared artifacts'."
    )


def collect(run_dir: Path, out_dir: Path, frozen_dir: Path | None) -> dict:
    if frozen_dir is None or not frozen_dir.exists():
        raise SystemExit(
            "Refusing to collect: --frozen-results must point at the frozen "
            "results tree with the 96 manifest/units files; the start-0 "
            "reproduction check is required (pass --frozen-results)."
        )
    payloads = _load_cell_payloads(run_dir)
    expected = len(CONFIRMATION_CONFIGS) * len(frozen_origins())
    if len(payloads) != expected:
        raise SystemExit(
            f"Refusing to collect: {len(payloads)} complete cells in {run_dir}, "
            f"expected {expected}. A partial run is not a bundle."
        )
    frozen_origins_list = frozen_origins()
    frozen_cells_frame = pd.read_csv(CELLS_CSV)
    missing_frozen = []
    for config in CONFIRMATION_CONFIGS:
        for origin in frozen_origins_list:
            seed = int(
                frozen_cells_frame[
                    (frozen_cells_frame["config"] == config)
                    & (frozen_cells_frame["origin"] == origin)
                ].iloc[0]["seed"]
            )
            tag = f"{config}__{origin}__seed{seed}"
            for name in (f"manifest_{tag}.json", f"units_{tag}.csv"):
                if not (frozen_dir / name).exists():
                    missing_frozen.append(name)
    if missing_frozen:
        raise SystemExit(
            "Refusing to collect: the frozen results tree is incomplete for "
            f"the reproduction check ({len(missing_frozen)} missing), e.g. "
            + ", ".join(missing_frozen[:6])
        )
    payloads.sort(key=lambda p: (p["config_index"], p["origin_index"]))
    plan_by_tag = {cell["tag"]: cell for cell in build_plan(STARTS)["cells"]}
    for payload in payloads:
        planned = plan_by_tag.get(payload["tag"])
        if planned is None:
            raise SystemExit(
                f"Refusing to collect: cell {payload['tag']} is not in the "
                "pre-registered plan"
            )
        if (
            int(payload["starts"]) != int(planned["starts"][-1]["start_index"]) + 1
            or int(payload["seed"]) != int(planned["seed"])
            or payload["config"] != planned["config"]
            or payload["origin"] != planned["origin"]
        ):
            raise SystemExit(
                f"Refusing to collect: cell {payload['tag']} does not match the "
                "pre-registered plan (seed/starts/config/origin mismatch)"
            )
        starts_csv = run_dir / "cells" / payload["files"]["starts"]
        payload["_start_rows"] = pd.read_csv(starts_csv).to_dict("records")

    start_rows = pd.concat(
        [pd.read_csv(run_dir / "cells" / p["files"]["starts"]) for p in payloads],
        ignore_index=True,
    )
    if len(start_rows) != expected * STARTS:
        raise SystemExit(
            f"Refusing to collect: {len(start_rows)} start rows, expected "
            f"{expected * STARTS} ({expected} cells x {STARTS} starts)."
        )
    distinct_rows = []
    pairwise_rows = []
    variability_rows = []
    anomaly_rows = []
    failure_rows = []
    summary_rows = []
    for payload in payloads:
        distinct = payload["distinct_solutions"]
        matrix = distinct["pairwise_rel_dist"]
        pair_columns = {}
        for i in range(len(matrix)):
            for j in range(i + 1, len(matrix)):
                pair_columns[f"d_{i}_{j}"] = matrix[i][j]
        pairwise_rows.append(
            {
                "config": payload["config"],
                "origin": payload["origin"],
                "seed": payload["seed"],
                "tolerance": distinct["tolerance"],
                **pair_columns,
            }
        )
        reasons = cell_anomaly_reasons(payload)
        payload["anomaly_reasons"] = reasons
        anomaly = {
            "config": payload["config"],
            "origin": payload["origin"],
            "seed": payload["seed"],
            "n_distinct": distinct["n_distinct"],
            "n_nonfinite_fun": payload["n_nonfinite_fun"],
            "n_status_nonzero": payload["n_status_nonzero"],
            "n_at_transform_boundary_total": payload["n_at_transform_boundary_total"],
            "fun_best": payload["fun_best"],
            "reasons": " ".join(reasons),
        }
        if reasons:
            anomaly_rows.append(anomaly)
        # A representative optimizer failure is a cell with a non-finite
        # objective/vector or an abnormal termination status.  It may be zero
        # cells; the highest-objective cell is reported separately and is not
        # called a failure.
        failure_reasons = [reason for reason in reasons if reason in FAILURE_REASONS]
        if failure_reasons:
            failure_rows.append(
                {**anomaly, "failure_reasons": " ".join(failure_reasons)}
            )
        distinct_rows.append(
            {
                "config": payload["config"],
                "config_index": payload["config_index"],
                "origin": payload["origin"],
                "origin_index": payload["origin_index"],
                "seed": payload["seed"],
                "starts": payload["starts"],
                "n_distinct": distinct["n_distinct"],
                "distinct_tolerance": distinct["tolerance"],
                "cluster_ids": " ".join(str(c) for c in distinct["cluster_ids"]),
                "min_pairwise_rel_dist": distinct["min_pairwise_rel_dist"],
                "max_pairwise_rel_dist": distinct["max_pairwise_rel_dist"],
                "fun_start0": payload["fun_start0"],
                "fun_best": payload["fun_best"],
                "objective_gap_start0_minus_best": payload[
                    "objective_gap_start0_minus_best"
                ],
                "selected_start": payload["selected_start"],
                "n_status_nonzero": payload["n_status_nonzero"],
                "n_nonfinite_fun": payload["n_nonfinite_fun"],
                "n_at_transform_boundary_total": payload[
                    "n_at_transform_boundary_total"
                ],
                "n_starts_with_warnings": payload["n_starts_with_warnings"],
            }
        )
        var = payload["forecast_variability"]
        variability_rows.append(
            {
                "config": payload["config"],
                "origin": payload["origin"],
                "seed": payload["seed"],
                **{k: v for k, v in var.items()},
                **payload["start_summary"],
            }
        )
    for config_index, config in enumerate(CONFIRMATION_CONFIGS):
        rows = [p for p in payloads if p["config"] == config]
        distinct_counts = [
            p["distinct_solutions"]["n_distinct"]
            for p in rows
            if p["distinct_solutions"]["n_distinct"] is not None
        ]
        not_converged = sum(
            1 for p in rows if p["distinct_solutions"]["n_distinct"] is None
        )
        usable_counts = [p["distinct_solutions"]["n_starts_usable"] for p in rows]
        gaps = [
            p["objective_gap_start0_minus_best"]
            for p in rows
            if p["objective_gap_start0_minus_best"] is not None
        ]
        ranges = [
            p["forecast_variability"]["rel_mae_range_unit_max"]
            for p in rows
            if p["forecast_variability"]["rel_mae_range_unit_max"] is not None
        ]
        highest = max(rows, key=lambda p: p["fun_best"]) if rows else None
        failure_count = sum(
            1
            for payload in rows
            if any(
                reason in payload.get("anomaly_reasons", [])
                for reason in FAILURE_REASONS
            )
        )
        summary_rows.append(
            {
                "config": config,
                "config_index": config_index,
                "n_cells": len(rows),
                "n_representative_failures": failure_count,
                "cell_with_highest_fun_best": (
                    f"{highest['origin']}__seed{highest['seed']}"
                    if highest is not None
                    else None
                ),
                "max_fun_best_descriptive_only": (
                    float(highest["fun_best"]) if highest is not None else None
                ),
                "n_cells_with_distinct_evidence": len(distinct_counts),
                "n_cells_all_starts_converged": int(
                    sum(
                        1
                        for p in rows
                        if p["distinct_solutions"]["n_starts_usable"]
                        == p["n_starts"]
                    )
                ),
                "n_cells_all_starts_same_solution": int(
                    sum(1 for n in distinct_counts if n == 1)
                ),
                "n_cells_not_enough_converged_starts": not_converged,
                "n_starts_usable_total": int(sum(usable_counts)),
                "n_starts_total": int(len(rows) * STARTS),
                "median_n_distinct": float(np.median(distinct_counts))
                if distinct_counts
                else None,
                "max_n_distinct": int(max(distinct_counts))
                if distinct_counts
                else None,
                "median_objective_gap_start0_minus_best": (
                    float(np.median(gaps)) if gaps else None
                ),
                "max_objective_gap_start0_minus_best": float(max(gaps))
                if gaps
                else None,
                "median_rel_mae_range_unit_max": (
                    float(np.median(ranges)) if ranges else None
                ),
                "max_rel_mae_range_unit_max": float(max(ranges)) if ranges else None,
            }
        )

    reproduction = _reproduction_rows(payloads, frozen_dir, run_dir)
    reference = _reproduction_reference(payloads, reproduction, frozen_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    failures = run_dir / "failures.csv"
    if failures.exists():
        failures_frame = pd.read_csv(failures)
    else:
        failures_frame = pd.DataFrame(
            columns=[
                "study",
                "stage",
                "origin",
                "config",
                "seed",
                "error",
                "message",
                "traceback",
                "at",
            ]
        )
    # A resumed cell may have failed once and succeeded later; the append-only
    # failures log keeps the old row.  A completed cell is no longer a failure.
    superseded_failures = 0
    if not failures_frame.empty and {
        "config",
        "origin",
        "seed",
    } <= set(failures_frame.columns):
        keep = []
        for _, row in failures_frame.iterrows():
            complete = cell_complete(
                run_dir,
                cell_tag(
                    str(row["config"]),
                    str(row["origin"]),
                    int(row["seed"]),
                    STARTS,
                ),
                STARTS,
            )
            keep.append(not complete)
        superseded_failures = int(sum(1 for value in keep if not value))
        failures_frame = failures_frame[keep].reset_index(drop=True)
    anomaly_columns = [
        "config",
        "origin",
        "seed",
        "n_distinct",
        "n_nonfinite_fun",
        "n_status_nonzero",
        "n_at_transform_boundary_total",
        "fun_best",
        "reasons",
    ]
    failure_columns = anomaly_columns + ["failure_reasons"]
    _atomic_write_csv(out_dir / "start_diagnostics.csv", start_rows)
    _atomic_write_csv(out_dir / "distinct_solutions.csv", pd.DataFrame(distinct_rows))
    _atomic_write_csv(out_dir / "pairwise_distances.csv", pd.DataFrame(pairwise_rows))
    _atomic_write_csv(
        out_dir / "anomalies.csv",
        pd.DataFrame(anomaly_rows, columns=anomaly_columns),
    )
    _atomic_write_csv(
        out_dir / "representative_failures.csv",
        pd.DataFrame(failure_rows, columns=failure_columns),
    )
    _atomic_write_csv(out_dir / "summary_by_config.csv", pd.DataFrame(summary_rows))
    _atomic_write_csv(
        out_dir / "forecast_variability.csv", pd.DataFrame(variability_rows)
    )
    _atomic_write_csv(out_dir / "failures.csv", failures_frame)
    _atomic_write_csv(out_dir / "reproduction_check.csv", reproduction)

    index_rows = []
    for payload in payloads:
        for key in ("starts", "units", "json"):
            if key == "json":
                path = run_dir / "cells" / f"cell_{payload['tag']}.json"
            else:
                path = run_dir / "cells" / payload["files"][key]
            index_rows.append(
                {
                    "config": payload["config"],
                    "origin": payload["origin"],
                    "seed": payload["seed"],
                    "kind": key,
                    "path": str(path.relative_to(run_dir.parent)),
                    "sha256": _sha256(path),
                    "bytes": path.stat().st_size,
                }
            )
    index_frame = pd.DataFrame(index_rows)
    _atomic_write_csv(out_dir / "index.csv", index_frame)

    code_heads = sorted({p["fit"]["commit"] for p in payloads})
    plan_path = BUNDLE_DIR / "plan.json"
    plan_manifest_path = BUNDLE_DIR / "plan_manifest.json"
    manifest = {
        "schema": "vangja-map-multistart-bundle-1.0",
        "task_id": TASK_ID,
        "study": STUDY,
        "stage": STAGE,
        "diagnostics_only": True,
        "design": {
            "path": "fixed_case_studies/map_multistart/MULTISTART.md",
            "sha256": design_digest(),
        },
        "plan": {
            "path": "fixed_case_studies/map_multistart/plan.json",
            "sha256": _sha256(plan_path) if plan_path.exists() else None,
            "manifest_path": "fixed_case_studies/map_multistart/plan_manifest.json",
            "manifest_sha256": _sha256(plan_manifest_path)
            if plan_manifest_path.exists()
            else None,
        },
        "code_head_sha": common.commit_sha(ROOT),
        "run_commit_shas": code_heads,
        "provenance_note": _provenance_note(reference),
        "tables_digest": _tables_digest(out_dir),
        "environment": common.environment_info(),
        "thread_env": thread_env(),
        "seed_policy": build_plan()["seed_policy"],
        "seeds": [int(common.BASE_SEED)],
        "starts": STARTS,
        "inputs": {
            "config_sha256": _sha256(CONFIG_PATH),
            "config_sha256_expected": FROZEN_CONFIG_SHA,
            "confirmation_origins_sha256": _sha256(
                PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv"
            ),
            "cells_csv_sha256": _sha256(CELLS_CSV),
            "frozen_results": {
                "path": str(frozen_dir),
                "manifests": len(frozen_origins()) * len(CONFIRMATION_CONFIGS),
                "units": len(frozen_origins()) * len(CONFIRMATION_CONFIGS),
            },
            "data": data_digest(),
            "data_digest_expected": FROZEN_DATA_DIGEST,
            "source_cache": {
                p["source"]["tag"]: {
                    key: value for key, value in p["source"].items() if key != "tag"
                }
                for p in payloads
                if p["config_index"] == 0
            },
        },
        "counts": {
            "cells_expected": expected,
            "cells_complete": len(payloads),
            "start_rows": len(start_rows),
            "distinct_solution_rows": len(distinct_rows),
            "forecast_variability_rows": len(variability_rows),
            "failures": len(failures_frame),
            "superseded_failures": superseded_failures,
            "anomaly_cells": len(anomaly_rows),
            "representative_failures": len(failure_rows),
            "reproduction_mismatches": int(
                (reproduction["status"] == "mismatch").sum()
            ),
            "reproduction_not_reachable": int(
                (reproduction["status"] == "not_reachable").sum()
            ),
        },
        "claims": {
            "diagnostics_only": True,
            "selection_or_ranking": False,
            "rescoring_of_frozen_confirmation": False,
            "optimality_certificate": False,
            "accuracy_or_significance_claim": False,
            "covariance_or_calibration_claim": False,
        },
    }
    _write_readme(
        out_dir,
        payloads,
        summary_rows,
        anomaly_rows,
        failure_rows,
        reproduction,
        frozen_dir,
        provenance=reference,
    )
    _atomic_write_json(out_dir / "MANIFEST.json", manifest)
    _seal(out_dir, manifest)
    return manifest


def _fmt(value, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}g}" if isinstance(value, float) else str(value)


def _reproduction_agreement(reproduction: pd.DataFrame) -> dict:
    """Summarise the recorded ``rel_diff``/``abs_diff`` columns (no typing)."""

    def numeric(column: str) -> pd.Series:
        if column not in reproduction.columns:
            return pd.Series(dtype=float)
        return pd.to_numeric(reproduction[column], errors="coerce")

    rel = numeric("rel_diff").dropna()
    abs_diff = numeric("abs_diff")
    fun = reproduction[reproduction["comparison"] == "fun"]
    fun_abs = (
        pd.to_numeric(fun["abs_diff"], errors="coerce").dropna()
        if "abs_diff" in fun.columns
        else pd.Series(dtype=float)
    )
    if "rel_diff" in reproduction.columns:
        nonzero = reproduction[numeric("rel_diff").fillna(0.0) != 0]
    else:
        nonzero = reproduction.iloc[0:0]
    breakdown = ", ".join(
        f"{comparison} {int(count)}"
        for comparison, count in (
            nonzero.groupby("comparison").size().sort_values(ascending=False).items()
        )
    )
    return {
        "rel_total": len(rel),
        "rel_zero": int((rel == 0).sum()),
        "rel_nonzero": int((rel != 0).sum()),
        "max_rel": float(rel.max()) if len(rel) else None,
        "max_abs": float(abs_diff.max()) if abs_diff.notna().any() else None,
        "nonzero_breakdown": breakdown,
        "n_fun_cells": len(fun),
        "max_fun_abs": float(fun_abs.max()) if len(fun_abs) else None,
    }


def _reproduction_agreement_lines(agreement: dict) -> list[str]:
    """Render the recorded start-0 agreement, zero and non-zero alike."""
    lines: list[str] = []
    if agreement["rel_total"]:
        line = (
            f"- `rel_diff` = 0 in {agreement['rel_zero']}/"
            f"{agreement['rel_total']} reachable comparisons"
        )
        if agreement["rel_nonzero"]:
            line += (
                f"; the {agreement['rel_nonzero']} non-zero rows are "
                f"{agreement['nonzero_breakdown']} (max "
                f"{agreement['max_rel']:.5g}, max absolute difference "
                f"{agreement['max_abs']:.5g})"
            )
        lines.append(line + ".")
    if agreement["n_fun_cells"]:
        if agreement["max_fun_abs"] == 0:
            lines.append(
                f"- `fun` is identical (abs_diff 0) in all "
                f"{agreement['n_fun_cells']} cells."
            )
        elif agreement["max_fun_abs"] is not None:
            lines.append(
                "- `fun` differs by at most abs_diff "
                f"{agreement['max_fun_abs']:.4g} over "
                f"{agreement['n_fun_cells']} cells."
            )
    return lines


def _provenance_lines(provenance: dict) -> list[str]:
    """Render the reproduction-reference provenance from the recorded bytes."""
    example = provenance.get("example") or {}
    example_text = (
        f" (e.g. `{example['config']}`/`{example['origin']}`: current "
        f"`{example['current'][:8]}...` vs sealed "
        f"`{example['sealed'][:8]}...`)"
        if example
        else ""
    )
    lines = [
        "",
        "### Provenance of the compared artifacts",
        "",
        (
            "`fun`/`x_l2`/`jac_l2` are compared with the cell manifests "
            "currently in the frozen results tree, not with the manifest bytes "
            "sealed in `confirmation/cells.csv`: "
            f"{provenance['manifests_differ_sealed']}/"
            f"{provenance['manifests_compared']} current manifest digests "
            f"differ from the sealed `manifest_sha256`{example_text}."
        ),
    ]
    commits = provenance.get("commits") or {}
    if commits:
        split = ", ".join(
            f"{count} at `{commit[:8]}...`"
            for commit, count in sorted(
                commits.items(), key=lambda item: (-item[1], item[0])
            )
        )
        started = provenance.get("fit_started_at") or []
        when = ""
        if started:
            when = (
                f" (`fit_started_at` {started[0]}"
                + (f"..{started[-1]}" if len(started) > 1 else "")
                + ")"
            )
        sealed = provenance.get("sealed_created_at")
        sealed_text = (
            ", after the sealed `cells.csv` rows were created (latest "
            f"`created_at` {sealed})"
            if sealed
            else ""
        )
        lines.append(
            f"The differing manifests record {split}{when}{sealed_text}; this "
            "is the T-021 section-11 retention re-fit documented in "
            "`fixed_case_studies/section11/README.md`, not a fit by this stage."
        )
    lines.append(
        "The chain remains verifiable: the current unit tables equal the "
        "sealed `cells.csv` `units_sha256` in "
        f"{provenance['units_equal_sealed']}/{provenance['units_compared']} "
        f"cells, and the {provenance['sealed_cells_comparisons']} "
        "`median_rel_mae`/`n_units`/`n_units_excluded` comparisons read the "
        "sealed `cells.csv` directly."
    )
    lines.append(
        "The sealed T-012 manifest bytes are not reachable through the current "
        "results tree; the reproduction evidence is the deterministic re-fit "
        "plus the sealed unit digests and `cells.csv` rows. No refit was run by "
        "this stage and no tolerance was moved."
    )
    return lines


def _write_readme(
    out_dir: Path,
    payloads: list[dict],
    summary_rows: list[dict],
    anomaly_rows: list[dict],
    failure_rows: list[dict],
    reproduction: pd.DataFrame,
    frozen_dir: Path,
    provenance: dict | None = None,
) -> None:
    """Write the bundle README from the recorded rows (no hand-typed numbers)."""
    counts = {
        "match": int((reproduction["status"] == "match").sum()),
        "mismatch": int((reproduction["status"] == "mismatch").sum()),
        "not_reachable": int((reproduction["status"] == "not_reachable").sum()),
    }
    agreement = _reproduction_agreement(reproduction)
    reason_counts = _anomaly_reason_counts(anomaly_rows)
    unknown_reasons = sorted(set(reason_counts) - set(ANOMALY_REASON_VOCAB))
    n_cells = len(payloads)
    start_rows = [
        row for payload in payloads for row in payload.get("_start_rows", [])
    ]
    usable_jac = [
        float(row["jac_l2"])
        for row in start_rows
        if row.get("status") == 0
        and row.get("jac_l2") is not None
        and np.isfinite(float(row["jac_l2"]))
    ]
    pair_distances = [
        float(value)
        for payload in payloads
        for matrix in [
            payload.get("distinct_solutions", {}).get("pairwise_rel_dist") or []
        ]
        for i, row in enumerate(matrix)
        for j, value in enumerate(row)
        if j > i and value is not None
    ]
    selected_rows = [row for row in start_rows if bool(row.get("selected"))]
    n_selected_not_start0 = sum(
        1 for row in selected_rows if int(row["start_index"]) != 0
    )
    n_selected_nonconverged = sum(
        1 for row in selected_rows if row.get("status") != 0
    )
    example = None
    for payload in payloads:
        chosen = [
            row
            for row in payload.get("_start_rows", [])
            if bool(row.get("selected"))
        ]
        gap = payload.get("objective_gap_start0_minus_best")
        if not chosen or gap is None or chosen[0].get("status") == 0:
            continue
        if example is None or float(gap) > example[0]:
            example = (float(gap), payload, chosen[0])
    deltas = [
        float(value)
        for payload in payloads
        for value in [
            payload.get("start_summary", {}).get("delta_median_best_minus_start0")
        ]
        if value is not None
    ]
    n_delta_pos = sum(1 for value in deltas if value > 0)
    n_delta_neg = sum(1 for value in deltas if value < 0)
    n_delta_zero = sum(1 for value in deltas if value == 0)
    mismatches = reproduction[reproduction["status"] == "mismatch"]
    not_reachable = reproduction[reproduction["status"] == "not_reachable"]
    lines = [
        "# Multi-start MAP diagnostics — stocks (T-024 / PLAN P1-2)",
        "",
        "**Diagnostics only.** This bundle characterises the MAP optimizer of the",
        "frozen stocks confirmation panel. It does not select, rank or re-score a",
        "configuration; `SELECTED_CONFIG` remains `seasonal_reg_on` and the scored",
        "numbers remain those in `fixed_case_studies/confirmation/` (MANIFEST sha256",
        "`8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5`). No",
        "optimality certificate, accuracy, covariance, calibration or significance",
        "claim is made.",
        "",
        "Generated by `fixed_case_studies/stocks/08_map_multistart.py --collect`",
        "from the indexed payloads. Every number below is a count or a statistic",
        "of the CSV files in this directory; `MANIFEST.json` carries their sha256.",
        "The payloads were fitted at `run_commit_shas`; these tables were",
        "regenerated by the collector at `code_head_sha` from those payloads, so",
        "the fit commit and the collector commit differ by design.",
        "",
        "## Scope",
        "",
        (
            f"- {len(payloads)} cells = {len(CONFIRMATION_CONFIGS)} frozen "
            f"configs x {len(frozen_origins())} frozen confirmation origins, "
            f"{STARTS} MAP starts each = {len(payloads) * STARTS} target MAP fits."
        ),
        "- Start 0 is the frozen single-start fit (analytic initvals + cell seed).",
        "- Starts 1-4 perturb start 0's *effective* initial point - the",
        "  `model.initial_point()` dict in the transformed space `pmx.find_MAP`",
        "  optimises in, because `freeze_dims_and_data` drops the analytic",
        "  RV-object-keyed dict for every start - with iid `Normal(0, 0.1)`; seeds",
        "  `(cell_seed + 1000003*k) mod (2**31-1)`. They are five points within",
        "  0.1 of one initialisation, not five dispersed initialisations.",
        "- Source posteriors are the cached frozen NUTS fits; no source was re-fitted",
        "  and no data was fetched by this stage.",
        f"- Design sha256: `{design_digest()}` (`MULTISTART.md`).",
        f"- Frozen results tree used for the start-0 comparison: `{frozen_dir}`.",
        "",
        "## Start-0 reproduction check",
        "",
        f"- matching comparisons: {counts['match']}",
        f"- mismatches: {counts['mismatch']}",
        f"- not reachable (no evidence): {counts['not_reachable']}",
        *_reproduction_agreement_lines(agreement),
    ]
    if provenance and provenance.get("manifests_differ_sealed"):
        lines += _provenance_lines(provenance)
    if not mismatches.empty:
        lines += ["", "### Discrepancies (match/mismatch is per comparison)", ""]
        for _, row in mismatches.iterrows():
            lines.append(
                f"- `{row['config']}` / `{row['origin']}` / `{row['comparison']}`: "
                f"observed {_fmt(row['observed'])} vs frozen {_fmt(row['frozen'])} "
                f"(tolerance {_fmt(row['tolerance'])}, {row['tolerance_mode']})."
            )
    if not not_reachable.empty:
        lines += [
            "",
            "### No evidence (these rows are NOT matches)",
            "",
            "The comparison target was not reachable at collection time; the",
            "observed value is recorded in `reproduction_check.csv` but carries no",
            "reproduction evidence.",
            "",
        ]
        unreachable = sorted(
            set(
                zip(
                    not_reachable["comparison"],
                    not_reachable["frozen_source"].fillna("no frozen source"),
                )
            )
        )
        for comparison, source in unreachable:
            lines.append(f"- `{comparison}` (source: `{source}`)")
    lines += [
        "",
        "## Distinct final solutions",
        "",
        "`d(a,b) = ||a-b||_2 / (1 + max(||a||_2, ||b||_2))`; two starts are the",
        f"same solution iff d <= {DISTINCT_REL_TOL:g} (transitive closure).",
        "The complete pairwise distances are in `pairwise_distances.csv`.",
        "",
        "The tolerance is a numerical-identity floor, not a materiality",
        "threshold: start 0 matches the frozen records inside the pre-declared",
        "tolerances"
        + (
            f" (largest recorded `rel_diff` {agreement['max_rel']:.5g})"
            if agreement["max_rel"] is not None
            else ""
        )
        + f", far below the distinctness floor {DISTINCT_REL_TOL:g}, so two"
        " starts at the same point differ by far less than that floor.",
    ]
    if pair_distances:
        lines += [
            (
                "In this panel the finite pairwise distances range from "
                f"{min(pair_distances):.4f} to {max(pair_distances):.4f}, and the "
                f"smallest is {min(pair_distances) / DISTINCT_REL_TOL:.0f}x the "
                "tolerance, so the counts do not depend on that choice. `d` is "
                "dominated by the largest coordinates and does not check "
                "coordinate-wise agreement."
            ),
        ]
    if usable_jac:
        lines += [
            (
                "The counts are counts of numerically distinct final parameter "
                "vectors, not of verified optima: there is no KKT check, and "
                "`jac_l2` of the converged starts is "
                f"{min(usable_jac):.1f}-{max(usable_jac):.1f}. `n_distinct` cannot "
                "exceed the number of usable starts, so the count is a lower bound "
                "on the number of distinct solutions, not an estimate."
            ),
        ]
    lines += [
        "",
        "| config | cells | usable starts | cells with all starts converged | cells with >=2 converged (distinct evidence) | cells with >1 solution | median n_distinct (converged) | max n_distinct | median objective gap (start0-best) | max objective gap |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summary_rows:
        evidence = row.get(
            "n_cells_with_distinct_evidence", row.get("n_cells_all_starts_converged")
        )
        more_than_one = (
            evidence - row["n_cells_all_starts_same_solution"]
            if evidence is not None
            else "n/a"
        )
        lines.append(
            f"| {row['config']} | {row['n_cells']} | "
            f"{row['n_starts_usable_total']}/{row['n_starts_total']} | "
            f"{row.get('n_cells_all_starts_converged')} | "
            f"{evidence} | {more_than_one} | "
            f"{_fmt(row['median_n_distinct'])} | {_fmt(row['max_n_distinct'])} | "
            f"{_fmt(row['median_objective_gap_start0_minus_best'])} | "
            f"{_fmt(row['max_objective_gap_start0_minus_best'])} |"
        )
    lines += [
        "",
        "A cell with fewer than two converged starts (status 0, finite",
        "objective/vector) has no distinct-solution evidence: `n_distinct` is",
        "`n/a` and the cell is listed in `anomalies.csv` as",
        "`not_enough_converged_starts`, never merged into a cluster. Unusable",
        "starts keep their pairwise distances blank. Start 0 may terminate at the",
        "optimizer's iteration cap (status 1, `nfev` at the limit); that is",
        "recorded per start and such cells are representative failures under the",
        "pre-declared criteria, not a model diagnosis.",
    ]
    lines += [
        "",
        "## Delivered start vs start 0",
        "",
        "Selection is by the lowest finite final objective, independent of the",
        "termination status. The delivered start is not start 0 in",
        f"{n_selected_not_start0}/{n_cells} cells, and it terminates with",
        f"`status != 0` in {n_selected_nonconverged}/{n_cells} cells; the",
        "delivered point for those cells is therefore not optimizer-converged.",
    ]
    if example is not None:
        gap, payload, chosen = example
        lines.append(
            f"Largest such gap: `{payload['config']}` / `{payload['origin']}` "
            f"delivers start {int(chosen['start_index'])} (`status` "
            f"{_fmt(chosen['status'])}, `fun` {_fmt(chosen['fun'])}) over start 0 "
            f"(`fun` {_fmt(payload.get('fun_start0'))}), a training-objective gap "
            f"of {gap:.6g}; the cell-median Relative MAE is "
            f"{_fmt(chosen.get('rel_mae_median'))} vs "
            f"{_fmt(payload.get('start_summary', {}).get('rel_mae_median_start0'))} "
            "for start 0. Lower training objective is not a forecast criterion."
        )
    lines += [
        "",
        "The per-config cell with the highest `fun_best` is reported in",
        "`summary_by_config.csv` (`cell_with_highest_fun_best`). It is a",
        "descriptive worst-objective cell, **not** a failure; no cell is ranked by",
        "forecast accuracy.",
        "",
        "## Across-start forecast variability",
        "",
        "Per-unit Relative MAE range (`max_k - min_k`) over the frozen units, with",
        "the frozen denominator rule (`REL_MAE_EPSILON = 1e-3`). Descriptive only.",
        "",
        "| config | units scored | units changed | median per-unit range | max per-unit range | median scaled yhat range |",
        "|---|---|---|---|---|---|",
    ]
    for row in summary_rows:
        cells = [p for p in payloads if p["config"] == row["config"]]
        scored = sum(p["forecast_variability"]["n_units_scored"] for p in cells)
        changed = sum(
            p["forecast_variability"]["n_units_rel_mae_changed"] for p in cells
        )
        lines.append(
            f"| {row['config']} | {scored} | {changed} | "
            f"{_fmt(row['median_rel_mae_range_unit_max'])} | "
            f"{_fmt(row['max_rel_mae_range_unit_max'])} | "
            f"{_fmt(np.median([p['forecast_variability']['forecast_abs_range_unit_median_scaled'] for p in cells if p['forecast_variability']['forecast_abs_range_unit_median_scaled'] is not None]) if cells else None)} |"
        )
    lines += [
        "",
        "The selected-start vs start-0 median difference",
        "(`delta_median_best_minus_start0` in `forecast_variability.csv`; start",
        "minus start 0) is best-of-5 by training",
        "objective and is optimistically biased; it is never an accuracy benefit.",
    ]
    if deltas:
        lines.append(
            f"In this panel that delta is > 0 in {n_delta_pos}/{len(deltas)} cells, "
            f"< 0 in {n_delta_neg} and 0 in {n_delta_zero}, so the "
            "lowest-objective fit has a worse-or-equal median Relative MAE in "
            f"{n_delta_pos + n_delta_zero}/{len(deltas)} cells; a lower training "
            "objective is not a forecast criterion."
        )
    lines += [
        "The per-unit range is computed on the frozen test horizon of",
        "already-scored origins and must not be used to choose or re-rank a",
        "configuration. The per-unit forecast ranges are stored in each cell",
        "payload (`unit_forecast_ranges_scaled`), so these cell-level numbers",
        "are recomputable from the indexed payload.",
        "",
        "## Anomalies and representative failures",
        "",
    ]
    if anomaly_rows:
        observed = [
            f"{reason} {reason_counts[reason]}"
            for reason in ANOMALY_REASON_VOCAB
            if reason_counts.get(reason)
        ]
        absent = [
            reason
            for reason in ANOMALY_REASON_VOCAB
            if not reason_counts.get(reason)
        ]
        summary = f"- anomaly cells: {len(anomaly_rows)} (see `anomalies.csv`; "
        summary += (
            "observed reasons: " + ", ".join(observed)
            if observed
            else "no reason tokens recorded"
        )
        if absent:
            summary += "; declared but not observed: " + ", ".join(absent)
        lines.append(summary + ")")
    else:
        lines.append("- anomaly cells: 0 (`anomalies.csv` has a header and no rows).")
    if unknown_reasons:
        lines.append(
            "- unexpected reason tokens (not in the declared vocabulary): "
            + ", ".join(unknown_reasons)
        )
    lines += [
        (
            f"- representative optimizer failures: {len(failure_rows)} "
            "(`representative_failures.csv`; header-only when zero)"
        ),
        "",
    ]
    if anomaly_rows:
        for row in anomaly_rows:
            lines.append(
                f"- `{row['config']}` / `{row['origin']}`: {row['reasons']} "
                f"(n_distinct {row['n_distinct']}, fun_best {_fmt(row['fun_best'])})"
            )
    else:
        lines.append("- no anomalies recorded.")
    lines += [
        "",
        "A representative failure requires a non-finite objective or parameter",
        "vector, or an abnormal termination status; it may be zero cells. All",
        "captured optimizer warnings are in `start_diagnostics.csv`.",
        "",
        "## Limitations",
        "",
        "- Five starts are five points within 0.1 (transformed space) of one",
        "  effective initial point, not five dispersed initialisations: the",
        "  counts are a local ruggedness probe and a lower bound, not an estimate",
        "  of the number of distinct solutions. No jitter-scale sensitivity run",
        "  exists.",
        "- `n_distinct <= n_usable_starts` by construction; four perturbed",
        "  points cannot bound the number of optima.",
        "- `jac_l2` is the optimizer's gradient norm at termination, not a KKT",
        "  or optimality certificate. Non-converged starts are retained and",
        "  reported, and the best-by-objective rule can deliver one.",
        "- No unit was excluded by the frozen epsilon rule in this panel, so the",
        "  excluded-unit branch of the variability endpoint is unexercised.",
        "- `failures.csv` covers this run directory only; a job-level failure",
        "  before any cell fit is recorded in the experiment ledger, not here.",
        "- Payloads stay in the gitignored results tree; `index.csv` records",
        "  their digests so the tables are recomputable where the payloads exist.",
        "",
        "## Non-claims",
        "",
        "This bundle does not claim: configuration selection or ranking; improved",
        "accuracy; a global optimum or optimality certificate; posterior covariance",
        "preservation; calibration, coverage, PIT, CRPS or sharpness; seed",
        "stability or a variance estimate; significance of any difference; or a",
        "replacement of the frozen confirmation numbers. `jac_l2` above any",
        "threshold remains an optimizer limit, not a diagnosis.",
        "",
        "## Payloads",
        "",
        "`index.csv` maps every per-cell payload (cell JSON, per-start CSV, per-unit",
        "CSV) to its path, sha256 and size. Payloads stay in the gitignored results",
        "tree of the run; only this thin bundle (tables, manifest, digests, design",
        "and plan) is committed.",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines))


SEAL_TABLES = (
    "start_diagnostics.csv",
    "distinct_solutions.csv",
    "summary_by_config.csv",
    "forecast_variability.csv",
    "anomalies.csv",
    "representative_failures.csv",
    "failures.csv",
    "pairwise_distances.csv",
    "reproduction_check.csv",
    "index.csv",
)


def _tables_digest(out_dir: Path) -> str:
    """Digest of every generated table, anchored inside MANIFEST.json.

    The digest is recorded by ``--collect``; ``--seal`` recomputes it, so a
    hand-edited table - even a value change that keeps the row count - is
    refused instead of blessed.  Regenerating tables therefore requires
    ``--collect``, never ``--seal``.
    """
    digest = hashlib.sha256()
    for name in SEAL_TABLES:
        path = out_dir / name
        if not path.exists():
            raise SystemExit(f"Refusing to seal: missing table {name}")
        digest.update(f"{name}\0{_sha256(path)}\n".encode())
    return digest.hexdigest()


def _seal_count_mismatches(out_dir: Path, manifest: dict) -> list[str]:
    """Re-derive the cheap table counts and compare them with ``MANIFEST``.

    ``_seal`` re-hashes whatever is on disk; without this guard an edited
    table plus a reseal would look internally consistent.  The counts below
    are pure functions of the committed CSVs, so a table that no longer
    matches the manifest is refused instead of blessed.
    """
    counts = dict(manifest.get("counts") or {})
    problems: list[str] = []
    row_counts = {
        "start_rows": "start_diagnostics.csv",
        "distinct_solution_rows": "distinct_solutions.csv",
        "forecast_variability_rows": "forecast_variability.csv",
        "representative_failures": "representative_failures.csv",
        "failures": "failures.csv",
    }
    for key, name in row_counts.items():
        path = out_dir / name
        if not path.exists():
            problems.append(f"{name} is missing")
            continue
        seen = len(pd.read_csv(path))
        if key in counts and int(counts[key]) != seen:
            problems.append(f"{key}: MANIFEST says {counts[key]}, {name} has {seen}")
    reproduction = out_dir / "reproduction_check.csv"
    if reproduction.exists() and "reproduction_mismatches" in counts:
        frame = pd.read_csv(reproduction)
        seen = int((frame["status"] == "mismatch").sum())
        if int(counts["reproduction_mismatches"]) != seen:
            problems.append(
                "reproduction_mismatches: MANIFEST says "
                f"{counts['reproduction_mismatches']}, the table has {seen}"
            )
    return problems


def _seal(out_dir: Path, manifest: dict | None = None) -> None:
    """Recompute MANIFEST file digests + SHA256SUMS over the committed bundle."""
    skip = {"SHA256SUMS", "MANIFEST.json"}
    files = sorted(
        path for path in out_dir.iterdir() if path.is_file() and path.name not in skip
    )
    digests = {path.name: _sha256(path) for path in files}
    if manifest is None:
        manifest = common.load_json(out_dir / "MANIFEST.json")
        recorded = manifest.get("tables_digest")
        if recorded is None or recorded != _tables_digest(out_dir):
            raise SystemExit(
                "Refusing to seal: a generated table changed since the "
                "MANIFEST was written. Re-run --collect instead."
            )
        problems = _seal_count_mismatches(out_dir, manifest)
        if problems:
            raise SystemExit(
                "Refusing to seal: the tables no longer match the MANIFEST "
                "counts (" + "; ".join(problems[:6]) + "). Re-run --collect."
            )
    manifest["files"] = digests
    _atomic_write_json(out_dir / "MANIFEST.json", manifest)
    lines = [f"{digest}  {name}" for name, digest in digests.items()]
    lines.append(f"{_sha256(out_dir / 'MANIFEST.json')}  MANIFEST.json")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--plan-only", action="store_true", help="write plan.json + plan_manifest.json"
    )
    mode.add_argument(
        "--run", action="store_true", help="fit the selected cells (resumable)"
    )
    mode.add_argument(
        "--collect", action="store_true", help="build the thin committed bundle"
    )
    mode.add_argument(
        "--seal", action="store_true", help="recompute MANIFEST.json + SHA256SUMS"
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="skip cells with a complete checkpoint (default)",
    )
    ap.add_argument("--starts", type=int, default=STARTS)
    ap.add_argument(
        "--source-cache",
        type=Path,
        default=runner.RESULTS_ROOT / "confirmation" / "source_cache",
        help="read-only cache of the 24 frozen NUTS source fits",
    )
    ap.add_argument(
        "--frozen-results",
        type=Path,
        default=runner.RESULTS_ROOT / "confirmation",
        help="read-only directory with the frozen cell manifests (start-0 comparison)",
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=runner.RESULTS_ROOT / "map_multistart" / "run",
    )
    ap.add_argument("--bundle-dir", type=Path, default=BUNDLE_DIR)
    ap.add_argument("--origins", nargs="*", default=None)
    ap.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="plan/run subset for smoke tests only",
    )
    ap.add_argument(
        "--max-new-cells",
        type=int,
        default=None,
        help="fit at most N new cells (tests only)",
    )
    ap.add_argument(
        "--progress-file",
        type=Path,
        default=None,
        help="progress marker for the local watchdog (written per completed cell)",
    )
    ap.add_argument("--progressbar", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.starts < 2:
        raise SystemExit(
            "--starts must be >= 2 for this diagnostics stage (single-start "
            "behaviour is covered by the library tests)"
        )
    if args.plan_only:
        write_plan(args.bundle_dir, args.source_cache, args.starts)
        return
    if args.run:
        raise SystemExit(
            run(
                args.source_cache,
                args.run_dir,
                starts=args.starts,
                origins=args.origins,
                configs=args.configs,
                max_new_cells=args.max_new_cells,
                progressbar=args.progressbar,
                progress_file=args.progress_file,
            )
        )
    if args.collect:
        frozen_dir = args.frozen_results if args.frozen_results.exists() else None
        manifest = collect(args.run_dir, args.bundle_dir, frozen_dir)
        print(
            f"[collect] {manifest['counts']['cells_complete']} cells, "
            f"{manifest['counts']['start_rows']} start rows, "
            f"{manifest['counts']['failures']} failures, "
            f"{manifest['counts']['reproduction_mismatches']} reproduction mismatches -> "
            f"{args.bundle_dir}",
            flush=True,
        )
        return
    if args.seal:
        _seal(args.bundle_dir)
        print(f"[seal] MANIFEST.json + SHA256SUMS regenerated in {args.bundle_dir}")
        return
    raise SystemExit("no mode selected")


if __name__ == "__main__":
    main()
