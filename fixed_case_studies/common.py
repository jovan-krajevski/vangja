"""Shared infrastructure for the fixed case studies.

This module implements the pieces of the revised protocol
(`PROTOCOL.md` in the review) that are shared by both case studies:

- **Primary metric.** Relative MAE against persistence per
  (target x origin) unit, with a denominator threshold ``EPSILON`` applied on
  the *scaled* target (the scale used for fitting). Aggregates: median
  (the headline), mean, IQR, proportion below 1, exclusions and failure
  counts. MAPE is kept only as a safeguarded secondary metric.
- **Persistence baseline.** Last observed value carried forward, computed in
  scaled units so the denominator rule is well defined.
- **Provenance.** Every artifact records the producing commit SHA, package
  versions, seeds, configuration, and data hashes.
- **Dependence-aware paired comparison.** Two-way block resampling over
  stocks and forecast-origin blocks (no pooled Diebold-Mariano, no
  stock-only bootstrap) for the transfer vs no-transfer comparison.
- **Freeze checks.** The confirmation-origin file is hashed and verified
  before any confirmation scoring.

Nothing in this module downloads data, fits models, or looks at test
horizons. All randomness is seeded explicitly.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# ---------------------------------------------------------------------------
# Frozen protocol constants
# ---------------------------------------------------------------------------

# Denominator rule (PROTOCOL.md §4): Relative-MAE units whose persistence MAE
# on the *scaled* target is strictly below this threshold are excluded from
# the relative-MAE aggregate (their absolute MAE is reported separately).
REL_MAE_EPSILON = 1e-3

# Global seed policy (PROTOCOL.md §10). Every fit gets a seed derived from
# these constants; they are recorded in every artifact.
BASE_SEED = 42
FINALIST_SEEDS = (42, 20240816, 7)  # repeated-seed robustness for finalists

# Series names that are context, never targets (PROTOCOL.md §7).
CONTEXT_SERIES = {"source", "^GSPC"}


# ---------------------------------------------------------------------------
# Live progress (local runner watchdog)
# ---------------------------------------------------------------------------


def results_dir(default: Path) -> Path:
    """Results directory for the active profile.

    Smoke runs write to ``<dir>_smoke`` so their numbers can never be
    mistaken for the frozen study; the profile is set by
    ``run_pipeline.py`` (``VANGJA_PROFILE``).
    """
    if os.environ.get("VANGJA_PROFILE", "full") == "smoke":
        return default.with_name(default.name + "_smoke")
    return default


def progress_path() -> Path | None:
    """The progress file for this stage, when the local runner set one.

    The local experiment runner exports ``VANGJA_PROGRESS_FILE`` and
    ``VANGJA_PROGRESS_TOTAL`` for every stage.  Long fits call
    :func:`progress_tick` after each completed unit so the loop can tell the
    difference between a slow cell and a stuck sampler.
    """
    raw = os.environ.get("VANGJA_PROGRESS_FILE", "").strip()
    return Path(raw) if raw else None


def _write_progress(payload: dict) -> None:
    path = progress_path()
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def progress_start(stage: str, total: int, **extra) -> None:
    """Create the progress file for a stage (completed = 0)."""
    _write_progress(
        {
            "status": "running",
            "stage": stage,
            "completed": 0,
            "total": int(total),
            "updated_at": datetime.now().isoformat(),
            "started_at": datetime.now().isoformat(),
            **extra,
        }
    )


def progress_tick(unit: str, **extra) -> int:
    """Advance the completed-unit counter and stamp ``updated_at``.

    Returns the number of completed units (0 when no progress file is set).
    The watchdog uses the timestamp to detect a stalled fit: no tick and no
    CPU activity for longer than the configured window.
    """
    path = progress_path()
    if path is None:
        return 0
    try:
        payload = load_json(path)
    except Exception:
        payload = {"stage": os.environ.get("VANGJA_STAGE", "unknown"), "total": 0}
    payload["completed"] = int(payload.get("completed", 0)) + 1
    payload["total"] = int(os.environ.get("VANGJA_PROGRESS_TOTAL", payload.get("total", 0)) or 0)
    payload["last_unit"] = unit
    payload["updated_at"] = datetime.now().isoformat()
    if extra:
        payload.update(extra)
    _write_progress(payload)
    return payload["completed"]


def progress_finish(status: str = "finished", **extra) -> None:
    """Mark the stage finished (or failed) in the progress file."""
    path = progress_path()
    if path is None:
        return
    try:
        payload = load_json(path)
    except Exception:
        payload = {"completed": 0, "total": 0}
    payload.update(
        {
            "status": status,
            "updated_at": datetime.now().isoformat(),
            "finished_at": datetime.now().isoformat(),
            **extra,
        }
    )
    _write_progress(payload)


# ---------------------------------------------------------------------------
# Fit-memory release
# ---------------------------------------------------------------------------


def _clear_jax_caches() -> None:
    """Drop JAX's global compilation/executable caches, if JAX is loaded."""
    try:
        import jax

        jax.clear_caches()
    except Exception:  # pragma: no cover - absent or exotic JAX builds
        pass


def _malloc_trim() -> None:
    """Return free glibc arenas to the OS (no-op where unsupported)."""
    try:
        import ctypes

        ctypes.CDLL(None).malloc_trim(0)
    except Exception:  # pragma: no cover - non-glibc platforms
        pass


def release_fit_memory() -> None:
    """Release memory retained by a completed fit before the next cell.

    MAP/ADVI fits compile JAX programs whose executables are cached globally
    and keyed by the graph shape.  A full stocks development stage sees a new
    target shape at almost every origin, so without an explicit release the
    executable cache and the glibc arenas grow with the cell count until the
    runner is OOM-killed on a memory-limited host (observed at 4.8 GB anon-RSS
    after the second cell, B-01/E-0002).  Clearing the caches changes no
    result: the next distinct shape is recompiled on demand.
    """
    import gc

    gc.collect()
    _clear_jax_caches()
    _malloc_trim()


# ---------------------------------------------------------------------------
# Resident-memory guard for long sweeps
# ---------------------------------------------------------------------------


class MemoryRestartRequired(RuntimeError):
    """Raised when a long fit loop reaches the process restart mark.

    ``release_fit_memory`` frees Python objects and JAX caches, but PyTensor's
    numba/NumbaLinker compilation cache is native (one compiled module per
    graph shape) and cannot be unloaded from the running interpreter.  A
    sweep therefore re-execs itself at a high-water mark; the per-cell fit
    cache makes the restart resumable and the results identical.
    """


def current_rss_mb() -> float | None:
    """Current resident set size in MiB (``None`` when unavailable).

    Uses ``/proc/self/status`` on Linux; falls back to ``ru_maxrss`` (peak,
    so the guard is conservative) elsewhere.
    """
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:  # pragma: no cover - non-POSIX
        return None


def maybe_restart_for_memory(limit_mb: int | None) -> None:
    """Raise :class:`MemoryRestartRequired` when RSS reaches ``limit_mb``.

    ``None`` disables the guard (the default for callers that do not opt in).
    """
    if limit_mb is None:
        return
    rss = current_rss_mb()
    if rss is not None and rss >= limit_mb:
        raise MemoryRestartRequired(
            f"resident memory {rss:.0f} MB >= restart mark {limit_mb} MB; "
            "re-run the same command to resume from the fit cache"
        )


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def commit_sha(repo_root: Path | None = None) -> str:
    """Return the producing commit SHA (or 'unknown' if not in a git repo)."""
    root = repo_root or Path(__file__).resolve().parents[1]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def environment_info() -> dict:
    """Versions of the packages that produce artifacts (PROTOCOL.md §13)."""
    import importlib.metadata as im

    info = {}
    for pkg in (
        "vangja",
        "pymc",
        "arviz",
        "numpy",
        "pandas",
        "pytensor",
        "scikit-learn",
    ):
        try:
            info[pkg] = im.version(pkg)
        except im.PackageNotFoundError:
            info[pkg] = None
    return info


def sha256_file(path: Path) -> str:
    """SHA-256 of a file (data provenance sidecars, PROTOCOL.md §13)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str, sort_keys=True)


def load_json(path: Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def record_sidecars(data_dir: Path) -> dict[str, str]:
    """Write a SHA-256 manifest for every file under ``data_dir``."""
    hashes = {}
    if data_dir.exists():
        for f in sorted(data_dir.rglob("*")):
            if f.is_file():
                hashes[str(f.relative_to(data_dir))] = sha256_file(f)
    manifest = data_dir.parent / "data_sha256.json"
    save_json(manifest, {"files": hashes, "created_at": datetime.now().isoformat()})
    return hashes


# ---------------------------------------------------------------------------
# Scaling helpers
# ---------------------------------------------------------------------------


def per_series_scale_params(model) -> dict[str, tuple[float, float]]:
    """(y_min, y_max) used for fitting, per series name.

    Handles both complete scaling (a single shared dict with a 'scaler' key)
    and individual scaling (a per-group dict of dicts).
    """
    if isinstance(model.y_scale_params, dict) and "scaler" in model.y_scale_params:
        shared = model.y_scale_params
        return {
            name: (shared["y_min"], shared["y_max"]) for name in model.groups_.values()
        }
    return {
        name: (
            model.y_scale_params[code]["y_min"],
            model.y_scale_params[code]["y_max"],
        )
        for code, name in model.groups_.items()
    }


def scale_y(y, y_min: float, y_max: float) -> np.ndarray:
    """Apply the model's y scaling: (y - y_min) / (y_max - y_min).

    This reproduces both the maxabs (y_min=0) and minmax scalers used by
    ``TimeSeriesModel._process_data``.
    """
    return (np.asarray(y, dtype=float) - y_min) / (y_max - y_min)


def safeguarded_mape(y, yhat, floor: float = 1e-6) -> float:
    """MAPE with a floor on |y| so near-zero targets cannot explode.

    MAPE is only a secondary, continuity metric (PROTOCOL.md §4); the
    primary metric is Relative MAE.
    """
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    denom = np.where(np.abs(y) < floor, floor, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.mean(np.abs((y - yhat) / denom)))


# ---------------------------------------------------------------------------
# Unit metrics (per target x origin)
# ---------------------------------------------------------------------------


def unit_metrics(
    model,
    test_df: pd.DataFrame,
    future_df: pd.DataFrame,
    origin: str,
    config: str,
    stage: str,
    exclude_series: set[str] | None = None,
    epsilon: float = REL_MAE_EPSILON,
) -> pd.DataFrame:
    """Compute per-series metrics for one fitted model on one origin.

    Relative MAE is computed in the *scaled* space used for fitting, and the
    denominator rule uses the persistence MAE in that space.  Absolute MAE /
    RMSE / safeguarded MAPE are reported in original units as secondaries.

    Context series (``exclude_series``, plus the frozen ``CONTEXT_SERIES``)
    never appear in the output (PROTOCOL.md §7).
    """
    exclude = set(CONTEXT_SERIES)
    if exclude_series:
        exclude |= set(exclude_series)

    scale_params = per_series_scale_params(model)
    last_scaled = model.data.groupby("series")["y"].last()

    rows = []
    for code, name in model.groups_.items():
        if name in exclude or name not in last_scaled.index:
            continue
        test_series = test_df[test_df["series"] == name]
        if not test_series.empty:
            expected_dates = set(pd.to_datetime(test_series["ds"]))
            available_dates = set(pd.to_datetime(future_df["ds"]))
            missing_dates = sorted(expected_dates - available_dates)
            if missing_dates:
                preview = ", ".join(str(d.date()) for d in missing_dates[:5])
                raise ValueError(
                    f"unit_metrics: forecast grid is missing {len(missing_dates)} "
                    f"test date(s) for series {name!r} (origin={origin}, "
                    f"config={config}): {preview}"
                )
        merged = (
            test_series[["ds", "y"]]
            .merge(future_df[["ds", f"yhat_{code}"]], on="ds", how="inner")
            .dropna()
        )
        if merged.empty:
            continue
        y = merged["y"].values
        yhat = merged[f"yhat_{code}"].values
        y_min, y_max = scale_params[name]

        y_s = scale_y(y, y_min, y_max)
        yhat_s = scale_y(yhat, y_min, y_max)
        pers_s = np.full(len(y), float(last_scaled.loc[name]))

        mae_s = mean_absolute_error(y_s, yhat_s)
        pers_mae_s = mean_absolute_error(y_s, pers_s)
        excluded = bool(pers_mae_s < epsilon)
        rel_mae = float("nan") if excluded else float(mae_s / pers_mae_s)

        rows.append(
            {
                "series": name,
                "origin": origin,
                "config": config,
                "stage": stage,
                "n": int(len(y)),
                "mae": float(mean_absolute_error(y, yhat)),
                "rmse": float(root_mean_squared_error(y, yhat)),
                "mape": safeguarded_mape(y, yhat),
                "mae_scaled": float(mae_s),
                "persistence_mae_scaled": float(pers_mae_s),
                "rel_mae": rel_mae,
                "excluded": excluded,
            }
        )
    return pd.DataFrame(rows)


def baseline_unit_metrics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    yhat_df: pd.DataFrame,
    origin: str,
    baseline: str,
    stage: str,
    scale_mode: str = "minmax_individual",
    epsilon: float = REL_MAE_EPSILON,
    exclude_series: set[str] | None = None,
    seed: int = BASE_SEED,
) -> pd.DataFrame:
    """Per-series metrics for one model-free baseline forecast.

    Schema-identical to :func:`unit_metrics` (``config`` = baseline code) so
    the report scripts can aggregate the classical baselines together with
    the vangja arms. ``yhat_df`` is long format (``ds``, ``series``,
    ``yhat``) for a single baseline.

    Relative MAE is computed in the **same scaled space the vangja models
    use**, so the denominators are directly comparable:

    - ``minmax_individual`` (smart home): per-series min-max on the training
      window (matches ``scaler="minmax", scale_mode="individual"``);
    - ``maxabs_complete`` (stocks): one global scale on the (rescaled)
      training data, ``y_min = 0``, ``y_max = max|y|`` (matches
      ``scaler="maxabs", scale_mode="complete"``).

    Persistence = the last training value in that space (the denominator,
    PROTOCOL.md §4). Context series are never scored.
    """
    exclude = set(CONTEXT_SERIES)
    if exclude_series:
        exclude |= set(exclude_series)

    if scale_mode == "maxabs_complete":
        y_max_global = float(np.abs(train_df["y"]).max()) if len(train_df) else 1.0
        if not np.isfinite(y_max_global) or y_max_global == 0:
            y_max_global = 1.0

    rows = []
    for name in sorted(train_df["series"].unique()):
        if name in exclude:
            continue
        tr = train_df[train_df["series"] == name].sort_values("ds")
        te = test_df[test_df["series"] == name].sort_values("ds")
        fh = yhat_df[yhat_df["series"] == name].sort_values("ds")
        if tr.empty or te.empty or fh.empty:
            continue
        merged = (
            te[["ds", "y"]].merge(fh[["ds", "yhat"]], on="ds", how="inner").dropna()
        )
        if merged.empty:
            continue
        y = merged["y"].values
        yhat = merged["yhat"].values
        if scale_mode == "maxabs_complete":
            y_min, y_max = 0.0, y_max_global
        else:
            y_min = float(tr["y"].min())
            y_max = float(tr["y"].max())
            if y_max <= y_min:
                y_max = y_min + 1.0  # flat series: avoid division by zero

        y_s = scale_y(y, y_min, y_max)
        yhat_s = scale_y(yhat, y_min, y_max)
        last_s = scale_y(float(tr["y"].iloc[-1]), y_min, y_max)
        pers_s = np.full(len(y), last_s)

        mae_s = mean_absolute_error(y_s, yhat_s)
        pers_mae_s = mean_absolute_error(y_s, pers_s)
        excluded = bool(pers_mae_s < epsilon)
        rel_mae = float("nan") if excluded else float(mae_s / pers_mae_s)

        rows.append(
            {
                "series": name,
                "origin": origin,
                "config": baseline,
                "stage": stage,
                "n": int(len(y)),
                "mae": float(mean_absolute_error(y, yhat)),
                "rmse": float(root_mean_squared_error(y, yhat)),
                "mape": safeguarded_mape(y, yhat),
                "mae_scaled": float(mae_s),
                "persistence_mae_scaled": float(pers_mae_s),
                "rel_mae": rel_mae,
                "excluded": excluded,
                "seed": seed,
            }
        )
    return pd.DataFrame(rows)


def aggregate_rel_mae(unit_df: pd.DataFrame) -> dict:
    """Primary aggregate: median Relative MAE across target x origin units."""
    vals = unit_df["rel_mae"].dropna()
    if vals.empty:
        return {
            "median": None,
            "mean": None,
            "q1": None,
            "q3": None,
            "prop_below_1": None,
            "n_units": 0,
            "n_excluded": int(unit_df["excluded"].sum())
            if "excluded" in unit_df
            else 0,
        }
    return {
        "median": float(vals.median()),
        "mean": float(vals.mean()),
        "q1": float(vals.quantile(0.25)),
        "q3": float(vals.quantile(0.75)),
        "prop_below_1": float((vals < 1).mean()),
        "n_units": int(len(vals)),
        "n_excluded": int(unit_df["excluded"].sum()) if "excluded" in unit_df else 0,
    }


def add_origin_block(
    unit_df: pd.DataFrame, block_by: str = "half_year"
) -> pd.DataFrame:
    """Add an ``origin_block`` column grouping overlapping origins.

    Origins within the same block have heavily overlapping horizons, so the
    two-way block bootstrap resamples whole blocks (PROTOCOL.md §9).
    """
    out = unit_df.copy()
    if not out["origin"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$").all():
        # Non-date origin labels (e.g. the smart-home splits): each origin
        # is its own block.
        out["origin_block"] = out["origin"].astype(str)
        return out
    origins = pd.to_datetime(out["origin"])
    if block_by == "half_year":
        out["origin_block"] = (
            origins.dt.year.astype(str)
            + "-H"
            + ((origins.dt.month >= 7) + 1).astype(str)
        )
    else:  # year blocks
        out["origin_block"] = origins.dt.year.astype(str)
    return out


def two_way_block_bootstrap(
    paired: pd.DataFrame,
    diff_col: str = "diff_rel_mae",
    series_col: str = "series",
    block_col: str = "origin_block",
    n_iter: int = 2000,
    seed: int = 0,
) -> dict:
    """Two-way block resampling over series and origin blocks (PROTOCOL §9).

    Resamples target series with replacement and forecast-origin *blocks*
    with replacement (so overlapping horizons stay grouped), recomputes the
    median paired difference each iteration, and returns percentile CIs.
    """
    rng = np.random.default_rng(seed)
    series_choices = paired[series_col].unique()
    block_choices = paired[block_col].unique()
    medians = []
    for _ in range(n_iter):
        s = rng.choice(series_choices, size=len(series_choices), replace=True)
        b = rng.choice(block_choices, size=len(block_choices), replace=True)
        # Keep duplicates from the resampling draws: a series or block drawn
        # twice must appear with multiplicity two.  The previous isin mask
        # collapsed repeats to a single copy and understated bootstrap spread.
        series_counts = pd.Series(s).value_counts()
        block_counts = pd.Series(b).value_counts()
        multiplicity = (
            paired[series_col].map(series_counts).fillna(0).astype(int).to_numpy()
            * paired[block_col].map(block_counts).fillna(0).astype(int).to_numpy()
        )
        sub = paired.loc[np.repeat(paired.index.to_numpy(), multiplicity)]
        if sub.empty:
            continue
        medians.append(float(sub[diff_col].median()))
    medians = np.asarray(medians)
    return {
        "n_iter": int(len(medians)),
        "median_diff": float(np.median(medians)),
        "ci_2p5": float(np.percentile(medians, 2.5)),
        "ci_97p5": float(np.percentile(medians, 97.5)),
        "prop_diff_lt_0": float((medians < 0).mean()),
    }


def paired_transfer_comparison(
    unit_df: pd.DataFrame,
    transfer_config: str,
    no_transfer_config: str,
    stage_filter: str | None = None,
    n_iter: int = 2000,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Paired (per target x origin) Relative-MAE differences.

    Returns the paired differences and the two-way block-bootstrap summary
    for the transfer vs no-transfer comparison (frozen finalists only).
    """
    df = unit_df.copy()
    if stage_filter is not None:
        df = df[df["stage"] == stage_filter]
    if transfer_config not in set(df["config"]) or no_transfer_config not in set(
        df["config"]
    ):
        empty = pd.DataFrame(
            columns=[
                "series",
                "origin",
                "transfer_rel_mae",
                "no_transfer_rel_mae",
                "diff_rel_mae",
                "origin_block",
            ]
        )
        return empty, {
            "n_paired_units": 0,
            "prop_units_transfer_better": None,
            "median_paired_diff": None,
            "negative_transfer_rate": None,
            "note": "one of the configs is missing; run both first",
        }
    a = (
        df[df["config"] == transfer_config]
        .set_index(["series", "origin"])["rel_mae"]
        .rename(transfer_config)
    )
    b = (
        df[df["config"] == no_transfer_config]
        .set_index(["series", "origin"])["rel_mae"]
        .rename(no_transfer_config)
    )
    joined = (
        pd.concat([a, b], axis=1, join="inner")
        .dropna()
        .reset_index()
        .rename(
            columns={
                transfer_config: "transfer_rel_mae",
                no_transfer_config: "no_transfer_rel_mae",
            }
        )
    )
    joined["diff_rel_mae"] = joined["transfer_rel_mae"] - joined["no_transfer_rel_mae"]
    joined = add_origin_block(joined)
    summary = two_way_block_bootstrap(joined, n_iter=n_iter, seed=seed)
    summary["n_paired_units"] = int(len(joined))
    summary["prop_units_transfer_better"] = float((joined["diff_rel_mae"] < 0).mean())
    summary["median_paired_diff"] = float(joined["diff_rel_mae"].median())
    summary["negative_transfer_rate"] = float((joined["diff_rel_mae"] > 0).mean())
    return joined, summary


# ---------------------------------------------------------------------------
# PROTOCOL §11 uncertainty artifacts
# ---------------------------------------------------------------------------

UNCERTAINTY_SCHEMA = "vangja-uncertainty-1.0"
POSTERIOR_PREDICTIVE_LABELS = (
    "posterior_predictive",
    "map_residual_heuristic",
    "not_available",
)
MAP_METHODS = {"map", "mapx"}


def uncertainty_tag(*, config: str, origin: str, seed, tag_suffix: str = "") -> str:
    """The cell artifact tag shared by the manifest and every §11 file."""
    return f"{config}__{origin}__seed{seed}{tag_suffix}".replace("/", "_")


def posterior_predictive_label(model) -> str:
    """Classify the predictive distribution a §11 artifact may claim.

    ``posterior_predictive`` is written only when the fitted model carries a
    real posterior (``model.trace is not None`` and the inference method is
    not one of the MAP point-estimate methods) and the inference method is
    known.  The MAP/MAPX path is a residual-calibrated heuristic and is
    labelled as such; a duck-typed object with neither is ``not_available``.
    """
    method = getattr(model, "method", None)
    trace = getattr(model, "trace", None)
    if trace is not None and method is not None and method not in MAP_METHODS:
        return "posterior_predictive"
    if method in MAP_METHODS:
        return "map_residual_heuristic"
    return "not_available"


def inference_class(method: str | None) -> str:
    """Name the inferential class of a fitted model or source posterior.

    Recorded next to every label so a mean-field ADVI posterior can never be
    pooled with NUTS draws without the difference being visible (AGENTS.md:
    mean-field ADVI is not evidence of covariance preservation).
    """
    if method in MAP_METHODS:
        return "map_point"
    if method in {"advi", "svgd"}:
        return "vi_meanfield"
    if method in {"fullrank_advi"}:
        return "vi_fullrank"
    if method in {"nuts", "metropolis", "pymc"}:
        return "mcmc"
    return "unknown"


def require_netcdf_engine() -> str:
    """Return the NetCDF4 write engine, or raise with the install hint.

    ``DataTree.to_netcdf`` needs ``netCDF4`` or ``h5netcdf`` + ``h5py``; the
    study environment gets the latter from the ``reproducibility`` extra.
    Callers can preflight this before a long run instead of failing after the
    first expensive fit.
    """
    try:
        import h5py  # noqa: F401
        import h5netcdf  # noqa: F401

        return "h5netcdf"
    except ImportError:
        pass
    try:
        import netCDF4  # noqa: F401

        return "netCDF4"
    except ImportError as err:
        raise RuntimeError(
            "Writing the PROTOCOL §11 source-posterior artifact needs a "
            "NetCDF4 engine. Install the reproducibility extra "
            "(uv sync --extra reproducibility: h5netcdf + h5py) or netCDF4."
        ) from err


def _label_description(label: str, method: str | None = None) -> str:
    kind = inference_class(method)
    if label == "posterior_predictive":
        return (
            "Posterior predictive draws: each draw is propagated through the "
            f"fitted {kind} posterior and includes observation noise, not a "
            "residual heuristic."
        )
    if label == "map_residual_heuristic":
        return (
            "Residual-calibrated heuristic: in-sample residual standard "
            "deviation with sqrt(1 + h/n) widening, NOT a posterior predictive "
            "distribution. MAP is a point estimate, so these draws are a "
            "calibrated approximation, not posterior draws, and are not usable "
            "for interval scores such as CRPS/PIT."
        )
    return (
        "Not available: the fitted model exposes no posterior and is not a "
        "MAP/MAPX fit."
    )


class UncertaintyArtifactError(RuntimeError):
    """A §11 artifact is missing, mislabelled or does not match its manifest."""


def record_uncertainty_gap(out_dir: Path, *, tag: str, reason: str) -> dict:
    """Record a missing §11 artifact instead of hiding it (one row per cell).

    A cached cell whose manifest predates the ``uncertainty`` block is reused
    without a refit; this file makes the resulting gap visible.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "uncertainty_gaps.json"
    payload = load_json(path) if path.exists() else {"gaps": []}
    gaps = [g for g in payload.get("gaps", []) if g.get("tag") != tag]
    gaps.append(
        {
            "tag": tag,
            "reason": reason,
            "recorded_at": datetime.now().isoformat(),
        }
    )
    payload = {"artifact_schema": UNCERTAINTY_SCHEMA, "gaps": gaps}
    save_json(path, payload)
    return payload


def verify_uncertainty_block(block: dict | None, out_dir: Path) -> bool:
    """Re-hash and re-read every file named by a manifest ``uncertainty`` block.

    Raises :class:`UncertaintyArtifactError` with a named message when the
    block is absent, the label is unknown, a file is missing, a file's
    sha256/byte size no longer matches the manifest, or a file's own content
    contradicts the manifest (the predictive npz label/shape, the errors CSV
    shape, the transferred-prior joint size).  The content checks are what
    stop a relabelled manifest from passing as a different claim.
    """
    if not isinstance(block, dict):
        raise UncertaintyArtifactError(
            "uncertainty block missing from the manifest; the cell does not "
            "carry the PROTOCOL §11 set"
        )
    errors: list[str] = []
    label = block.get("posterior_predictive_label")
    if label not in POSTERIOR_PREDICTIVE_LABELS:
        errors.append(f"unknown posterior_predictive_label {label!r}")
    files = block.get("files")
    if not isinstance(files, dict) or not files:
        errors.append("uncertainty block has no files")
        files = {}
    for role, entry in files.items():
        if not isinstance(entry, dict) or not entry.get("path"):
            errors.append(f"uncertainty entry {role!r} has no path")
            continue
        path = out_dir / entry["path"]
        if not path.exists():
            errors.append(f"uncertainty file missing: {entry['path']} ({role})")
            continue
        digest = sha256_file(path)
        if digest != entry.get("sha256"):
            errors.append(
                f"uncertainty file sha256 mismatch: {entry['path']} ({role})"
            )
        if int(path.stat().st_size) != int(entry.get("bytes", -1)):
            errors.append(
                f"uncertainty file byte-size mismatch: {entry['path']} ({role})"
            )
            continue
        try:
            if role == "predictive_draws":
                with np.load(path) as payload:
                    file_label = str(payload["label"])
                    if file_label != label:
                        errors.append(
                            "predictive_draws label mismatch: file says "
                            f"{file_label!r}, manifest says {label!r}"
                        )
                    file_shape = list(payload["draws"].shape)
                    if file_shape != list(entry.get("shape") or []):
                        errors.append(
                            "predictive_draws shape mismatch: file says "
                            f"{file_shape}, manifest says {entry.get('shape')}"
                        )
            elif role == "per_horizon_errors":
                frame = pd.read_csv(path)
                if list(frame.shape) != list(entry.get("shape") or []):
                    errors.append(
                        "per_horizon_errors shape mismatch: file says "
                        f"{list(frame.shape)}, manifest says {entry.get('shape')}"
                    )
            elif role == "transferred_prior":
                payload = load_json(path)
                if payload.get("label") == "parametric_mean_sd":
                    if payload.get("transfer_mode") != "marginal":
                        errors.append(
                            "transferred_prior marginal label with "
                            f"transfer_mode {payload.get('transfer_mode')!r}"
                        )
                    if payload.get("joint_covariance_used") is not False:
                        errors.append(
                            "parametric_mean_sd artifact claims a joint "
                            "covariance it did not use"
                        )
                    if "joint" in payload:
                        errors.append(
                            "parametric_mean_sd artifact carries a joint "
                            "covariance/correlation block"
                        )
                    parameter_size = int(payload.get("parameter_size", -1))
                    if parameter_size != int(entry.get("parameter_size", -1)):
                        errors.append(
                            "transferred_prior parameter size mismatch: file "
                            f"says {parameter_size}, manifest says "
                            f"{entry.get('parameter_size')}"
                        )
                else:
                    joint_size = int(payload["joint"]["size"])
                    if joint_size != int(entry.get("joint_size", -1)):
                        errors.append(
                            "transferred_prior joint size mismatch: file says "
                            f"{joint_size}, manifest says {entry.get('joint_size')}"
                        )
        except (OSError, ValueError, KeyError) as err:
            errors.append(
                f"uncertainty file unreadable: {entry['path']} ({role}): {err}"
            )
    if errors:
        raise UncertaintyArtifactError("; ".join(errors))
    return True


def _file_entry(
    path: Path, *, role: str, label: str, shape, draws: int | None
) -> dict:
    """Manifest entry for one written §11 file (path, sha256, bytes, shape)."""
    return {
        "role": role,
        "path": path.name,
        "sha256": sha256_file(path),
        "bytes": int(path.stat().st_size),
        "shape": list(shape) if shape is not None else None,
        "draws": None if draws is None else int(draws),
        "label": label,
    }


def _write_source_posterior(path: Path, source_idata, attrs: dict) -> dict:
    """Write the source posterior as a self-describing DataTree NetCDF file.

    Uses xarray's ``DataTree.to_netcdf`` (the ArviZ 1.x inference-data
    container is a DataTree), which needs a NetCDF4 write engine.  The study
    environment provides one through the ``reproducibility`` extra
    (``h5netcdf`` + ``h5py``); the error says exactly what is missing rather
    than silently skipping the §11 artifact.
    """
    # A NetCDF4-capable engine is required; scipy's NETCDF3 cannot hold groups.
    require_netcdf_engine()
    tree = (
        source_idata.copy(deep=False)
        if hasattr(source_idata, "copy")
        else source_idata
    )
    if not hasattr(tree, "to_netcdf"):
        raise TypeError(
            "source_idata must be an ArviZ InferenceData/DataTree with "
            "to_netcdf(); got " + type(source_idata).__name__
        )
    tree.attrs.update(attrs)
    tree.to_netcdf(path)
    children = getattr(tree, "children", {})
    posterior = tree["posterior"] if "posterior" in children else None
    n_draws = None
    if posterior is not None and {"chain", "draw"} <= set(posterior.sizes):
        n_draws = int(posterior.sizes["chain"] * posterior.sizes["draw"])
    return {
        "n_draws": n_draws,
        "groups": sorted(getattr(tree, "children", {})),
        "data_vars": {
            group: sorted(tree[group].data_vars)
            for group in sorted(getattr(tree, "children", {}))
        },
    }


def _posterior_ensemble(model, future: pd.DataFrame, n_draws: int, seed: int) -> tuple:
    """Propagate posterior draws through the model (posterior-predictive path).

    Mirrors the draw propagation inside ``TimeSeriesModel.predict_uncertainty``
    (and the study's ``hyperparams.ts_cv.predictive_draws``): subsample
    ``chain x draw`` posterior draws without replacement and evaluate the
    model on each.  Unlike ``predict_uncertainty``'s mean-only MCMC path, the
    observation noise is added here (``mu + sigma * epsilon``), because a
    posterior **predictive** draw is a draw of the observation, not of its
    conditional mean; the per-draw sigma is rescaled with the target.  The
    returned draws are in original target units.
    """
    posterior = model.trace.posterior
    n_chains = int(posterior.sizes["chain"])
    n_available = int(posterior.sizes["draw"])
    total = n_chains * n_available
    n_samples = min(int(n_draws), total)
    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng(seed + 1)
    flat = rng.choice(total, size=n_samples, replace=False)
    predictions = []
    for index in flat:
        chain, draw = int(index % n_chains), int(index // n_chains)
        draw_vars = {
            var: posterior[var].values[chain, draw] for var in posterior.data_vars
        }
        predictions.append(
            model._predict(future[["ds", "t"]], "mapx", draw_vars, None)
        )
    stacked = np.stack(predictions, axis=0).astype(float)
    is_individual = "scaler" not in model.y_scale_params
    has_noise = False
    for sample, index in enumerate(flat):
        chain, draw = int(index % n_chains), int(index // n_chains)
        sigma_draw = (
            posterior["sigma"].values[chain, draw] if "sigma" in posterior else None
        )
        for group_code in range(stacked.shape[1]):
            y_min, y_max = model._get_y_bounds(group_code, is_individual)
            scale = y_max - y_min
            mu = stacked[sample, group_code, :] * scale + y_min
            if sigma_draw is not None:
                sigma = np.atleast_1d(np.asarray(sigma_draw, dtype=float))
                sigma_g = float(sigma[group_code] if sigma.size > 1 else sigma[0])
                mu = mu + sigma_g * scale * noise_rng.standard_normal(len(mu))
                has_noise = True
            stacked[sample, group_code, :] = mu
    meta = {
        "distribution": (
            "posterior_draws_with_observation_noise"
            if has_noise
            else "posterior_draws_without_observation_noise"
        ),
        "includes_observation_noise": bool(has_noise),
        "usable_for_interval_scores": bool(has_noise),
        "n_available_draws": int(total),
        "draws_subsampled": bool(n_samples < total),
    }
    return stacked, meta


def _future_mask(model, future: pd.DataFrame) -> np.ndarray:
    """Rows of the model's full frame that lie after the training range.

    ``TimeSeriesModel.predict``/``predict_uncertainty`` evaluate the whole
    ``ds_min .. ds_max + horizon`` frame; §11 artifacts only need the
    out-of-sample portion (storing posterior draws over the training range
    would bloat every cell without adding evidence).
    """
    ds_max = pd.Timestamp(model.t_scale_params["ds_max"])
    return (pd.to_datetime(future["ds"]) > ds_max).to_numpy()


def _map_ensemble(
    model, *, horizon: int, n_draws: int, seed: int, interval_width: float
):
    """Sample the residual-calibrated MAP predictive distribution.

    ``predict_uncertainty`` computes a Student-t interval with
    ``half_width = z * noise * sqrt(1 + h/n) * scale``.  Sampling a Student-t
    with the same degrees of freedom and ``scale = half_width / z`` yields the
    distribution those intervals describe; it is explicitly **not** a
    posterior predictive distribution (see the label).
    """
    from scipy import stats as sp_stats

    interval = model.predict_uncertainty(
        horizon=horizon,
        uncertainty_samples=n_draws,
        interval_width=interval_width,
    )
    future = interval[["ds"]].reset_index(drop=True)
    mask = _future_mask(model, future)
    future = future[mask].reset_index(drop=True)
    n_train = len(model.data)
    dof = max(n_train - 2, 1)
    alpha = 1.0 - interval_width
    z = float(sp_stats.t.ppf(1.0 - alpha / 2.0, dof))
    codes = sorted(model.groups_)
    n_steps = int(mask.sum())
    draws = np.empty((int(n_draws), len(codes), n_steps), dtype=float)
    rng = np.random.default_rng(seed)
    for position, code in enumerate(codes):
        yhat = interval[f"yhat_{code}"].to_numpy(dtype=float)[mask]
        lower = interval[f"yhat_lower_{code}"].to_numpy(dtype=float)[mask]
        upper = interval[f"yhat_upper_{code}"].to_numpy(dtype=float)[mask]
        scale = (upper - lower) / (2.0 * z)
        draws[:, position, :] = yhat[None, :] + scale[None, :] * rng.standard_t(
            dof, size=(int(n_draws), n_steps)
        )
    meta = {
        "distribution": "student_t_residual_calibrated",
        "dof": int(dof),
        "dof_basis": (
            "max(len(model.data) - 2, 1): the pooled training-row count "
            "predict_uncertainty uses for its interval quantile"
        ),
        "noise_source": (
            "max(fitted sigma, in-sample residual std) with sqrt(1 + h/n) "
            "widening, the predict_uncertainty MAP heuristic"
        ),
        "includes_observation_noise": False,
        "usable_for_interval_scores": False,
        "n_available_draws": None,
        "draws_subsampled": False,
    }
    return future, draws, meta


def per_horizon_errors(
    model,
    test_df: pd.DataFrame,
    future_df: pd.DataFrame,
    *,
    exclude_series: set[str] | None = None,
) -> pd.DataFrame:
    """Per-horizon point-forecast errors against the aligned test rows.

    One row per (series, test date) where the forecast and observation align.

    - ``h`` is the 1-based calendar-day step after ``t_scale_params["ds_max"]``
      (the anchor ``_make_future_df`` uses for the future frame), so
      ``draw_index = h - 1`` indexes the third axis of
      ``predictive_draws_<tag>.npz`` directly, including across trading-day
      gaps and weekends;
    - ``days_ahead`` is the calendar distance from that series' last training
      observation (it can differ from ``h`` when the training window ends
      before ``ds_max``);
    - ``error`` is ``y - yhat`` (observed minus forecast).
    """
    exclude = set(CONTEXT_SERIES)
    if exclude_series:
        exclude |= set(exclude_series)
    train_last = model.data.groupby("series")["ds"].max()
    anchor = pd.Timestamp(model.t_scale_params["ds_max"])
    frames = []
    for code, name in sorted(model.groups_.items()):
        column = f"yhat_{code}"
        if name in exclude or column not in future_df.columns:
            continue
        if name not in set(test_df["series"]):
            continue
        merged = (
            test_df[test_df["series"] == name][["ds", "y"]]
            .merge(future_df[["ds", column]], on="ds", how="inner")
            .dropna()
            .sort_values("ds")
            .reset_index(drop=True)
        )
        if merged.empty:
            continue
        y = merged["y"].to_numpy(dtype=float)
        yhat = merged[column].to_numpy(dtype=float)
        last_train = pd.Timestamp(train_last[name])
        ds_values = pd.to_datetime(merged["ds"])
        h = (ds_values - anchor).dt.days.to_numpy()
        frames.append(
            pd.DataFrame(
                {
                    "series": name,
                    "group_code": int(code),
                    "ds": ds_values,
                    "h": h,
                    "draw_index": h - 1,
                    "days_ahead": (ds_values - last_train).dt.days,
                    "y": y,
                    "yhat": yhat,
                    "error": y - yhat,
                    "abs_error": np.abs(y - yhat),
                    "squared_error": (y - yhat) ** 2,
                }
            )
        )
    if not frames:
        return pd.DataFrame(
            columns=[
                "series",
                "group_code",
                "ds",
                "h",
                "draw_index",
                "days_ahead",
                "y",
                "yhat",
                "error",
                "abs_error",
                "squared_error",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def _marginal_summaries_match(recorded: dict, rederived: dict) -> list[str]:
    """Compare the fit-time marginal summary with a writer re-derivation.

    The writer re-derives the moments from the source posterior it was handed
    and requires equality with what ``fit()`` recorded.  That is what stops
    "same variable names, different draws" from being saved as the prior the
    fit was built with, exactly as ``source_draws_sha256`` does for the joint
    ``prior_from_idata`` path.
    """
    errors: list[str] = []
    if list(recorded.get("declared") or []) != list(rederived.get("declared") or []):
        errors.append(
            "declared transfer variables changed: "
            f"{recorded.get('declared')} != {rederived.get('declared')}"
        )
    if list(recorded.get("dropped") or []) != list(rederived.get("dropped") or []):
        errors.append(
            "dropped transfer variables changed: "
            f"{recorded.get('dropped')} != {rederived.get('dropped')}"
        )
    if recorded.get("source_draws_sha256") != rederived.get("source_draws_sha256"):
        errors.append(
            "marginal-transfer source draws differ from the draws the fit "
            "used (sha256 mismatch)"
        )
    recorded_vars = recorded.get("variables") or {}
    rederived_vars = rederived.get("variables") or {}
    if sorted(recorded_vars) != sorted(rederived_vars):
        errors.append(
            "marginal transfer variables changed: "
            f"{sorted(recorded_vars)} != {sorted(rederived_vars)}"
        )
    for name in sorted(set(recorded_vars) & set(rederived_vars)):
        left, right = recorded_vars[name], rederived_vars[name]
        if list(left.get("shape") or []) != list(right.get("shape") or []):
            errors.append(
                f"{name}: recorded shape {left.get('shape')} != "
                f"re-derived shape {right.get('shape')}"
            )
        for key in ("mean", "sd"):
            if not np.array_equal(
                np.asarray(left.get(key), dtype=float),
                np.asarray(right.get(key), dtype=float),
            ):
                errors.append(
                    f"{name}: recorded {key} differs from the re-derived "
                    "moment"
                )
    return errors


def save_uncertainty_artifacts(
    out_dir: Path,
    *,
    study: str,
    stage: str,
    origin: str,
    config: str,
    model,
    future_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    horizon: int | None = None,
    source_idata=None,
    source_fit_info: dict | None = None,
    source_method: str | None = None,
    n_predictive_draws: int = 200,
    seed: int = BASE_SEED,
    tag_suffix: str = "",
    interval_width: float = 0.95,
) -> dict:
    """Write the PROTOCOL §11 uncertainty set for one fitted cell.

    Writes, into ``out_dir`` and under the cell tag:

    - ``source_posterior_<tag>.nc``: the source posterior and its diagnostics
      (an ArviZ DataTree NetCDF file, self-describing attrs included);
    - ``transferred_prior_<tag>.json``: the transferred-prior
      source-var -> prior-name mapping plus per-variable and joint mean, sd,
      covariance and correlation matrices, derived through the same
      ``TimeSeriesModel.transfer_prior`` code path the fit used;
    - ``predictive_draws_<tag>.npz``: target predictive draws with the
      explicit :func:`posterior_predictive_label` label (the MAP path is a
      residual-calibrated heuristic, never presented as a posterior
      predictive);
    - ``per_horizon_errors_<tag>.csv``: point-forecast errors against the
      aligned test rows.

    Every file is recorded in the returned ``uncertainty`` block with path,
    sha256, byte size, shape, draw count and label.  Missing components (e.g.
    a target with no transfer) are listed under ``gaps`` rather than omitted
    silently.  Individual-pooling ``prior_from_idata`` cells (which use
    independent marginal priors, not the joint MVN; audit S-002) fail closed
    with :class:`UncertaintyArtifactError` before any §11 file is written.
    This function performs no fit.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = uncertainty_tag(
        config=config,
        origin=origin,
        seed=model.random_seed,
        tag_suffix=tag_suffix,
    )
    method = getattr(model, "method", None)
    target_class = inference_class(method)
    source_class = inference_class(source_method)
    label = posterior_predictive_label(model)
    if label == "posterior_predictive" and (
        getattr(model, "trace", None) is None or method in MAP_METHODS
    ):
        # Defence in depth: a caller that forces the label must not be able to
        # write it for a point-estimate fit.
        raise UncertaintyArtifactError(
            "posterior_predictive label requested for a model without a "
            "posterior (method=" + repr(method) + ")"
        )

    files: dict[str, dict] = {}
    gaps: list[dict] = []
    if target_class.startswith("vi"):
        # fit_info does not carry the VI loss/convergence trace; say so next
        # to the draws instead of letting a reader assume MCMC diagnostics.
        gaps.append(
            {
                "component": "inference_diagnostics",
                "reason": (
                    "the target is a variational fit; fit_info has no "
                    "ELBO/convergence trace, and §11 diagnostics for VI are "
                    "recorded only as inference_class/method"
                ),
            }
        )
    created_at = datetime.now().isoformat()
    base_attrs = {
        "study": study,
        "stage": stage,
        "origin": origin,
        "config": config,
        "tag": tag,
        "commit": commit_sha(),
        "created_at": created_at,
        "source_method": str(source_method),
        "environment_json": json.dumps(environment_info(), default=str),
    }

    recorded_joint = getattr(model, "transfer_prior_info", None) or {}
    recorded_joint_mapping = recorded_joint.get("mapping") or {}
    recorded_marginal = getattr(model, "transfer_marginal_info", None) or {}
    recorded_marginal_vars = recorded_marginal.get("variables") or {}
    if recorded_joint_mapping and recorded_marginal_vars:
        # A cell whose fit used both a joint MVN prior and independent
        # per-variable mean/sd priors cannot be summarised by one label
        # without mislabelling part of the transfer.  Refuse rather than
        # write a half-truth; a future mixed configuration needs its own
        # per-variable-mode artifact schema.
        raise UncertaintyArtifactError(
            "mixed transfer modes: the fit used marginal mean/sd priors for "
            f"{sorted(recorded_marginal_vars)} and a joint prior_from_idata "
            f"MVN for {sorted(recorded_joint_mapping)}; refusing to write one "
            "artifact that would label either claim for the whole cell"
        )
    individual_joint_vars = []
    if callable(getattr(model, "individual_prior_from_idata_vars", None)):
        individual_joint_vars = model.individual_prior_from_idata_vars()
    if individual_joint_vars:
        # S-002: individual pooling ignores the joint MVN and draws independent
        # marginal priors.  Writing the joint covariance as the prior used
        # would misdescribe the fit; fail closed instead.
        raise UncertaintyArtifactError(
            "individual-pooling prior_from_idata uses independent marginal "
            f"priors for {sorted(individual_joint_vars)}, not the joint MVN; "
            "refusing to write a prior_from_idata_mvn artifact that would "
            "misdescribe the prior the fit used"
        )

    # Re-derive and validate the marginal transfer *before* writing the source
    # posterior: a mismatch must not leave an orphan .nc that no manifest
    # block references.
    marginal_summary = None
    if source_idata is not None and recorded_marginal_vars:
        marginal_summary = model.marginal_transfer_prior(source_idata)
        mismatch = _marginal_summaries_match(recorded_marginal, marginal_summary)
        if mismatch:
            raise UncertaintyArtifactError(
                "marginal-transfer prior re-derived for the artifact differs "
                "from what the fit recorded: " + "; ".join(mismatch)
            )
        if not marginal_summary.get("finite", True):
            raise UncertaintyArtifactError(
                "marginal transfer has non-finite mean/sd; refusing to write "
                "a NaN marginal artifact"
            )

    source_file = None
    source_hash = None
    if source_idata is None:
        gaps.append(
            {"component": "source_posterior", "reason": "no source posterior provided"}
        )
    else:
        source_path = out_dir / f"source_posterior_{tag}.nc"
        info = _write_source_posterior(
            source_path,
            source_idata,
            {
                **base_attrs,
                "artifact": "source_posterior",
                "transfer_label": "source_posterior_draws",
                "source_fit_info_json": json.dumps(source_fit_info or {}, default=str),
            },
        )
        source_file = source_path.name
        source_hash = sha256_file(source_path)
        files["source_posterior"] = {
            **_file_entry(
                source_path,
                role="source_posterior",
                label="source_posterior_draws",
                shape=[info["n_draws"]],
                draws=info["n_draws"],
            ),
            "groups": info["groups"],
            "data_vars": info["data_vars"],
            "format": "netcdf4-datatree",
            "source_inference_class": source_class,
        }

    if source_idata is not None and recorded_marginal_vars:
        summary = marginal_summary
        if summary.get("dropped"):
            gaps.append(
                {
                    "component": "transferred_prior",
                    "reason": (
                        "declared marginal-transfer variables absent from the "
                        f"source posterior: {summary['dropped']}"
                    ),
                }
            )
        if not summary.get("finite", True):
            raise UncertaintyArtifactError(
                "marginal transfer has non-finite mean/sd; refusing to write "
                "a NaN marginal artifact"
            )
        parameter_size = sum(
            int(np.prod(spec.get("shape") or [])) if spec.get("shape") else 1
            for spec in summary["variables"].values()
        )
        prior_path = out_dir / f"transferred_prior_{tag}.json"
        payload = {
            "artifact_schema": "vangja-transferred-prior-1.0",
            "label": "parametric_mean_sd",
            "mode": "marginal",
            "transfer_mode": "marginal",
            "joint_covariance_used": False,
            "source_covariance_used": False,
            "source_covariance_capable": source_class == "mcmc",
            "source_mean_field": source_class == "vi_meanfield",
            "structural_gaps": ["joint_covariance_not_used"],
            **base_attrs,
            "target_inference_class": target_class,
            "source_inference_class": source_class,
            "n_source_draws": summary["n_draws"],
            "parameter_size": int(parameter_size),
            "ddof": 0,
            "source_posterior_file": source_file,
            "source_posterior_sha256": source_hash,
            "fit_marginal_info_matches": True,
            "variables": summary["variables"],
            "declared": summary["declared"],
            "dropped": summary["dropped"],
            "source_draws_sha256": summary["source_draws_sha256"],
            "estimator": summary["estimator"],
        }
        save_json(prior_path, payload)
        files["transferred_prior"] = {
            **_file_entry(
                prior_path,
                role="transferred_prior",
                label="parametric_mean_sd",
                shape=[parameter_size],
                draws=summary["n_draws"],
            ),
            "variables": list(summary["variables"]),
            "parameter_size": int(parameter_size),
            "transfer_mode": "marginal",
            "joint_covariance_used": False,
            "source_inference_class": source_class,
            "source_covariance_capable": source_class == "mcmc",
        }
        gaps.append(
            {
                "component": "transferred_prior",
                "reason": (
                    "joint_covariance_not_used: the parametric transfer used "
                    "independent per-variable mean/sd priors; no joint "
                    "covariance exists for this cell"
                ),
            }
        )
    elif source_idata is not None and callable(getattr(model, "transfer_prior", None)):
        priors, summary = model.transfer_prior(source_idata)
        recorded = getattr(model, "transfer_prior_info", None) or {}
        recorded_mapping = recorded.get("mapping") or {}
        if recorded_mapping and summary.get("mapping") != recorded_mapping:
            raise UncertaintyArtifactError(
                "transferred-prior mapping re-derived for the artifact differs "
                "from the mapping the fit recorded: "
                f"{summary.get('mapping')} != {recorded_mapping}"
            )
        recorded_digest = recorded.get("source_draws_sha256")
        if (
            recorded_digest is not None
            and summary.get("source_draws_sha256") != recorded_digest
        ):
            raise UncertaintyArtifactError(
                "transferred-prior source draws differ from the draws the fit "
                "used (sha256 mismatch); the saved covariance would not be the "
                "prior the fit was built with"
            )
        if summary.get("dropped"):
            gaps.append(
                {
                    "component": "transferred_prior",
                    "reason": (
                        "declared transfer variables absent from the source "
                        f"posterior: {summary['dropped']}"
                    ),
                }
            )
        if not summary.get("finite", True):
            raise UncertaintyArtifactError(
                "transferred prior has non-finite mean/sd/covariance; refusing "
                "to write a NaN covariance as §8 evidence"
            )
        if summary.get("mapping"):
            prior_path = out_dir / f"transferred_prior_{tag}.json"
            payload = {
                "artifact_schema": "vangja-transferred-prior-1.0",
                "label": "prior_from_idata_mvn",
                **base_attrs,
                "target_inference_class": target_class,
                "source_inference_class": source_class,
                "source_covariance_capable": source_class == "mcmc",
                "mean_field": source_class == "vi_meanfield",
                "n_source_draws": summary["n_draws"],
                "ddof": 1,
                "source_posterior_file": source_file,
                "source_posterior_sha256": source_hash,
                "fit_mapping_matches": (
                    True if recorded_mapping else None
                ),
                **summary,
            }
            save_json(prior_path, payload)
            files["transferred_prior"] = {
                **_file_entry(
                    prior_path,
                    role="transferred_prior",
                    label="prior_from_idata_mvn",
                    shape=[summary["joint"]["size"]],
                    draws=summary["n_draws"],
                ),
                "variables": list(summary["mapping"]),
                "joint_size": int(summary["joint"]["size"]),
                "source_inference_class": source_class,
                "source_covariance_capable": source_class == "mcmc",
            }
            if not recorded_mapping:
                gaps.append(
                    {
                        "component": "transferred_prior",
                        "reason": (
                            "the fit recorded no transfer mapping; moments were "
                            "re-derived from the supplied source posterior and "
                            "are not evidence of the prior the fit used"
                        ),
                    }
                )
        else:
            gaps.append(
                {
                    "component": "transferred_prior",
                    "reason": "model declares no prior_from_idata transfer variables",
                }
            )
    else:
        gaps.append(
            {
                "component": "transferred_prior",
                "reason": (
                    "no source posterior or no transfer_prior helper on the "
                    "fitted model"
                ),
            }
        )

    prediction_meta: dict = {}
    caught_warnings: list = []
    if horizon is None or label == "not_available":
        gaps.append(
            {
                "component": "predictive_draws",
                "reason": (
                    "horizon is required"
                    if horizon is None
                    else _label_description(label, method)
                ),
            }
        )
    else:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            if label == "posterior_predictive":
                future = model._make_future_df(horizon, "D")
                future = future[_future_mask(model, future)].reset_index(drop=True)
                draws, prediction_meta = _posterior_ensemble(
                    model, future, n_predictive_draws, seed
                )
            else:
                future, draws, prediction_meta = _map_ensemble(
                    model,
                    horizon=horizon,
                    n_draws=n_predictive_draws,
                    seed=seed,
                    interval_width=interval_width,
                )
            ds_values = pd.to_datetime(future["ds"]).to_numpy()
            forecast_ds = pd.to_datetime(
                future_df.loc[_future_mask(model, future_df), "ds"]
            ).to_numpy()
            if not np.array_equal(forecast_ds, ds_values):
                raise UncertaintyArtifactError(
                    "predictive draws are not aligned with the cell's forecast "
                    "frame; refusing to write an unjoinable §11 set"
                )
        if draws.shape[0] == 0 or draws.shape[2] == 0:
            gaps.append(
                {
                    "component": "predictive_draws",
                    "reason": "no out-of-sample predictive draws (empty frame)",
                }
            )
        else:
            draw_path = out_dir / f"predictive_draws_{tag}.npz"
            codes = sorted(model.groups_)
            series = np.asarray([model.groups_[code] for code in codes], dtype=str)
            fit_seed = getattr(model, "random_seed", None)
            np.savez_compressed(
                draw_path,
                draws=draws.astype(np.float32),
                ds=ds_values,
                group_codes=np.asarray(codes, dtype=int),
                series=series,
                label=np.asarray(label),
                label_description=np.asarray(_label_description(label, method)),
                inference_method=np.asarray(str(method)),
                inference_class=np.asarray(target_class),
                distribution=np.asarray(prediction_meta["distribution"]),
                draw_subsample_seed=np.asarray(int(seed)),
                fit_seed=np.asarray(-1 if fit_seed is None else int(fit_seed)),
                interval_width=np.asarray(float(interval_width)),
                dof=np.asarray(int(prediction_meta.get("dof") or -1)),
                dof_basis=np.asarray(str(prediction_meta.get("dof_basis") or "")),
                noise_source=np.asarray(str(prediction_meta.get("noise_source") or "")),
                includes_observation_noise=np.asarray(
                    bool(prediction_meta.get("includes_observation_noise"))
                ),
                usable_for_interval_scores=np.asarray(
                    bool(prediction_meta.get("usable_for_interval_scores"))
                ),
                n_available_draws=np.asarray(
                    -1
                    if prediction_meta.get("n_available_draws") is None
                    else int(prediction_meta["n_available_draws"])
                ),
                draws_subsampled=np.asarray(
                    bool(prediction_meta.get("draws_subsampled"))
                ),
                aligned_with_forecasts=np.asarray(True),
            )
            draw_shape = [
                int(draws.shape[0]),
                int(draws.shape[1]),
                int(draws.shape[2]),
            ]
            files["predictive_draws"] = {
                **_file_entry(
                    draw_path,
                    role="predictive_draws",
                    label=label,
                    shape=draw_shape,
                    draws=draw_shape[0],
                ),
                "distribution": prediction_meta["distribution"],
                "groups": [str(model.groups_[code]) for code in codes],
                "inference_class": target_class,
                "includes_observation_noise": bool(
                    prediction_meta.get("includes_observation_noise")
                ),
                "usable_for_interval_scores": bool(
                    prediction_meta.get("usable_for_interval_scores")
                ),
                "n_available_draws": prediction_meta.get("n_available_draws"),
                "draws_subsampled": bool(prediction_meta.get("draws_subsampled")),
                "aligned_with_forecasts": True,
            }

    if test_df is None:
        gaps.append(
            {
                "component": "per_horizon_errors",
                "reason": "no test frame provided",
            }
        )
    else:
        errors = per_horizon_errors(model, test_df, future_df)
        if errors.empty:
            gaps.append(
                {
                    "component": "per_horizon_errors",
                    "reason": "no test rows aligned with the forecast frame",
                }
            )
        errors_path = out_dir / f"per_horizon_errors_{tag}.csv"
        errors.to_csv(errors_path, index=False)
        files["per_horizon_errors"] = {
            **_file_entry(
                errors_path,
                role="per_horizon_errors",
                label="point_forecast",
                shape=list(errors.shape),
                draws=None,
            ),
            "columns": list(errors.columns),
        }

    if "transferred_prior" in files:
        transfer_mode = files["transferred_prior"].get("transfer_mode") or "joint"
    else:
        transfer_mode = "none"

    block = {
        "artifact_schema": UNCERTAINTY_SCHEMA,
        "protocol": "PROTOCOL.md §11",
        "study": study,
        "stage": stage,
        "origin": origin,
        "config": config,
        "tag": tag,
        "created_at": created_at,
        "commit": base_attrs["commit"],
        "inference_method": method,
        "inference_class": target_class,
        "source_method": source_method,
        "source_inference_class": source_class,
        "source_covariance_capable": source_class == "mcmc",
        "source_mean_field": source_class == "vi_meanfield",
        "transfer_mode": transfer_mode,
        "joint_covariance_used": transfer_mode == "joint",
        "source_covariance_used": transfer_mode == "joint",
        "source_fit_info": source_fit_info or {},
        "target_fit_info_location": "manifest.fit_info",
        "posterior_predictive_label": label,
        "posterior_predictive_label_description": _label_description(label, method),
        "includes_observation_noise": bool(
            prediction_meta.get("includes_observation_noise")
        ),
        "usable_for_interval_scores": bool(
            prediction_meta.get("usable_for_interval_scores")
        ),
        "aligned_with_forecasts": "predictive_draws" in files,
        "n_predictive_draws": (
            int(files["predictive_draws"]["draws"])
            if "predictive_draws" in files
            else 0
        ),
        "warnings": [
            f"{item.category.__name__}: {item.message}" for item in caught_warnings
        ],
        "files": files,
        "gaps": gaps,
    }
    verify_uncertainty_block(block, out_dir)
    return block


# ---------------------------------------------------------------------------
# Artifact recording
# ---------------------------------------------------------------------------


def record_artifact(
    out_dir: Path,
    *,
    study: str,
    stage: str,
    origin: str,
    config: str,
    model,
    unit_df: pd.DataFrame,
    future_df: pd.DataFrame,
    extra: dict | None = None,
    tag_suffix: str = "",
    uncertainty: dict | None = None,
) -> dict:
    """Write the per-run artifact bundle (PROTOCOL.md §11).

    Saves the aligned forecasts (``forecasts_<tag>.csv``), the per-unit
    metrics (``units_<tag>.csv``), and a JSON manifest with provenance
    (commit, versions, seeds, fit diagnostics, aggregate).  When the caller
    passes the block returned by :func:`save_uncertainty_artifacts`, the
    manifest also carries that ``uncertainty`` block (schema 1.1); the block's
    file hashes are re-verified before the manifest is written.

    ``tag_suffix`` is appended to the artifact tag (the runner passes its
    ``__h<horizon>`` fast-iteration marker).  The cell cache looks for the
    same tag, so a horizon-overridden cell is reused instead of refit.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = uncertainty_tag(
        config=config, origin=origin, seed=model.random_seed, tag_suffix=tag_suffix
    )

    future_path = out_dir / f"forecasts_{tag}.csv"
    future_df.to_csv(future_path, index=False)

    unit_path = out_dir / f"units_{tag}.csv"
    unit_df.to_csv(unit_path, index=False)

    manifest = {
        "artifact_schema": "vangja-fixed-case-studies-1.1",
        "study": study,
        "stage": stage,
        "origin": origin,
        "config": config,
        "seed": model.random_seed,
        "commit": commit_sha(),
        "created_at": datetime.now().isoformat(),
        "environment": environment_info(),
        "fit_info": getattr(model, "fit_info", {}),
        "aggregate": aggregate_rel_mae(unit_df),
        "n_units": int(len(unit_df)),
        "files": {
            "forecasts": future_path.name,
            "units": unit_path.name,
        },
    }
    if extra:
        manifest["extra"] = extra
    if uncertainty is not None:
        verify_uncertainty_block(uncertainty, out_dir)
        manifest["uncertainty"] = uncertainty
    manifest_path = out_dir / f"manifest_{tag}.json"
    save_json(manifest_path, manifest)
    return manifest


def record_failure(
    out_dir: Path,
    *,
    study: str,
    stage: str,
    origin: str,
    config: str,
    seed,
    error: Exception,
    traceback_text: str,
) -> None:
    """Record a failed fit so failure rates can be reported (PROTOCOL §4)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "failures.csv"
    row = pd.DataFrame(
        [
            {
                "study": study,
                "stage": stage,
                "origin": origin,
                "config": config,
                "seed": seed,
                "error": type(error).__name__,
                "message": str(error)[:500],
                "traceback": traceback_text[:2000],
                "at": datetime.now().isoformat(),
            }
        ]
    )
    header = not path.exists()
    row.to_csv(path, mode="a", header=header, index=False)


# ---------------------------------------------------------------------------
# Frozen confirmation origins
# ---------------------------------------------------------------------------


def load_confirmation_origins(protocol_dir: Path) -> pd.DataFrame:
    """Load the frozen confirmation origins and verify their hash.

    The hash of ``CONFIRMATION_ORIGINS.csv`` is recorded in the README before
    any confirmation results were produced; scoring must refuse to run if
    the file has been modified (PROTOCOL.md §2.2).
    """
    path = protocol_dir / "CONFIRMATION_ORIGINS.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing frozen confirmation origins: {path}")
    text = path.read_text()
    digest = sha256_bytes(text.encode())
    stored = (protocol_dir / "CONFIRMATION_ORIGINS.sha256").read_text().strip()
    # Accept both the bare hash and the two-column output of sha256sum.
    expected = stored.split()[0] if stored else ""
    if digest != expected:
        raise RuntimeError(
            "CONFIRMATION_ORIGINS.csv hash mismatch: the frozen origins were "
            "modified after being committed. Refusing to score confirmation."
        )
    return pd.read_csv(path, parse_dates=["origin"])
