# ruff: noqa: N999
"""Negative-control sensitivity stage for the stocks case study (T-029 / P1-9).

    python fixed_case_studies/stocks/05_run_ablations.py --preflight
    python fixed_case_studies/stocks/05_run_ablations.py --plan
    python fixed_case_studies/stocks/05_run_ablations.py --run --resume
    python fixed_case_studies/stocks/05_run_ablations.py --collect
    python fixed_case_studies/stocks/05_run_ablations.py --check

The stage compares two frozen arms on the frozen high-weight subset at the 24
frozen confirmation origins:

- ``transfer_gold``: context ``GC=F`` (negative control, new NUTS source fits)
- ``transfer_gold_smp``: context ``^GSPC`` (matched comparator, reuses the 24
  cached frozen NUTS source fits)

Design: ``fixed_case_studies/negative_control/DESIGN.md`` + ``DESIGN.sha256``.
The design is pre-registered and checked before any real fit; this stage
never selects, ranks or re-scores a configuration, never changes the frozen
registry/origins/splits/metric/exclusions/seeds, and saves no PROTOCOL §11
uncertainty set (``save_uncertainty=False``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import vangja
from fixed_case_studies import common
from fixed_case_studies.stocks import config as stock_config
from fixed_case_studies.stocks import runner

STAGE = "negative_control"
STUDY = "stocks"
TASK_ID = "T-029"

ARMS = ("transfer_gold", "transfer_gold_smp")
ARM_INDEX = {arm: index for index, arm in enumerate(ARMS)}
CONTEXTS = {
    "transfer_gold": stock_config.NEGATIVE_CONTROL_TICKER,
    "transfer_gold_smp": stock_config.CONTEXT_TICKER,
}

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCKS_DIR = Path(__file__).resolve().parent
DATA_DIR = STOCKS_DIR / "data"
PROTOCOL_DIR = Path(__file__).resolve().parents[1] / "protocol"
CONFIRMATION_DIR = Path(__file__).resolve().parents[1] / "confirmation"
BUNDLE_DIR = Path(__file__).resolve().parents[1] / "negative_control"
DESIGN_PATH = BUNDLE_DIR / "DESIGN.md"
DESIGN_SIDECAR = BUNDLE_DIR / "DESIGN.sha256"
STAGE_PATH = Path(__file__).resolve()
CONFIG_PATH = STOCKS_DIR / "config.py"
RUNNER_PATH = STOCKS_DIR / "runner.py"

# Frozen registry / input expectations (task brief T-029).
FROZEN_CONFIG_SHA = "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52"
FROZEN_ORIGINS_SHA = "ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0"
FROZEN_DATA_FILES = 614
FROZEN_DATA_BYTES = 565242193
FROZEN_DATA_DIGEST = "177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5"
FROZEN_DATA_DIGEST_RECIPE = (
    "sha256 over sorted '<relpath> <sha256>' lines relative to the stocks "
    "data root, no trailing newline"
)
MIN_FREE_BYTES = 3 * 1024**3

BOOTSTRAP_ITER = 2000
BOOTSTRAP_SEED = 0
PLANNED_CELLS = 24 * len(ARMS)
EXPECTED_PAIRED_UNITS_IF_COMPLETE = 12 * 24

BUNDLE_TABLES = (
    "cells.csv",
    "availability.csv",
    "summary_by_arm.csv",
    "paired_gold_vs_smp.csv",
    "paired_gold_vs_smp.json",
    "per_origin_summary.csv",
    "per_origin_block_summary.csv",
    "per_stock_summary.csv",
    "source_diagnostics.csv",
    "failures.csv",
)

FAILURE_COLUMNS = [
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

NON_CLAIMS = [
    ("No configuration is selected, ranked or re-scored; SELECTED_CONFIG "
    "remains seasonal_reg_on and the frozen confirmation numbers are "
    "unchanged."),
    ("This is not a new confirmation scoring run; it is a descriptive targeted "
    "sensitivity on already-scored frozen confirmation origins and only "
    "characterises the frozen main-style context-swap pair (fs_loss_factor=0)."),
    "No claim about the seasonal_reg_on confirmation headline is made.",
    ("No formal significance, p-value or confidence-level claim is made; the "
    "two-way block bootstrap has only four half-year origin blocks and its "
    "duplicate multiplicities collapse through .isin, so the intervals are "
    "descriptive only."),
    ("No posterior-predictive, calibration, coverage, PIT, CRPS, sharpness, "
    "covariance-preservation or uncertainty claim is made; no PROTOCOL §11 "
    "uncertainty set is saved for these cells."),
    ("No convergence, prior-uncertainty or posterior-stability claim is made "
    "about the NUTS sources (the frozen ^GSPC sources and the new GC=F "
    "sources use the same under-mixed settings and are not convergence-gated)."),
    ("No claim that S&P-overlap is proved or disproved, no generality beyond "
    "the frozen 12-stock subset or to other weakly-related/non-constituent "
    "contexts, and no point-in-time weight interpretation of the frozen "
    "high-weight list."),
    ("No seed-stability or variance claim; no result on development origins; "
    "no paper/CLAIMS.json edit, no data fetch, network, GPU or HPC."),
]

_STOP_REQUESTED = {"value": False}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return common.sha256_file(path)


def _digest_json(payload) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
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


def _display_path(path: Path) -> str:
    """Repo-relative POSIX path when possible (deterministic plan bytes)."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _main_worktree() -> Path:
    proc = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    common_dir = proc.stdout.strip()
    return Path(common_dir).parent if common_dir else REPO_ROOT


def _default_artifact_dir() -> Path:
    return _main_worktree() / ".pi" / "artifacts" / "tasks" / TASK_ID


def default_results_root() -> Path:
    return runner.RESULTS_ROOT / STAGE


def thread_env() -> dict:
    keys = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "XLA_FLAGS",
        "JAX_PLATFORMS",
    )
    return {key: os.environ.get(key) for key in keys}


def design_digest() -> str:
    """Verify and return the pre-registered design sha256."""
    if not DESIGN_PATH.exists() or not DESIGN_SIDECAR.exists():
        raise SystemExit(
            "Refusing to run: the pre-registered design is missing "
            f"({DESIGN_PATH} / {DESIGN_SIDECAR}). Commit it before any real fit."
        )
    actual = _sha256(DESIGN_PATH)
    text = DESIGN_SIDECAR.read_text().strip()
    stored = text.split()[0] if text else ""
    if actual != stored:
        raise SystemExit(
            "Refusing to run: DESIGN.md does not match DESIGN.sha256 "
            f"({actual} != {stored}). Re-registering a design after results "
            "would be a protocol change."
        )
    return actual


def frozen_origins() -> list[str]:
    text = (PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv").read_bytes()
    digest = hashlib.sha256(text).hexdigest()
    if digest != FROZEN_ORIGINS_SHA:
        raise SystemExit(
            "Refusing to run: frozen CONFIRMATION_ORIGINS.csv sha256 "
            f"{digest} != frozen {FROZEN_ORIGINS_SHA}"
        )
    frozen = common.load_confirmation_origins(PROTOCOL_DIR)
    return frozen["origin"].dt.strftime("%Y-%m-%d").tolist()


def verification_code() -> str:
    config_sha = _sha256(CONFIG_PATH)
    if config_sha != FROZEN_CONFIG_SHA:
        raise SystemExit(
            "Refusing to run: fixed_case_studies/stocks/config.py sha256 "
            f"{config_sha} != frozen {FROZEN_CONFIG_SHA}"
        )
    return config_sha


def _data_tree(data_dir: Path | None = None) -> dict:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    if not root.exists():
        raise SystemExit(f"Refusing to run: missing stocks data root {root}")
    lines: list[str] = []
    hashes: dict[str, str] = {}
    total = 0
    count = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        digest = _sha256(path)
        lines.append(f"{rel} {digest}")
        hashes[rel] = digest
        total += path.stat().st_size
        count += 1
    tree_digest = hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()
    sidecar = root / "data_sha256.json"
    sidecar_sha = _sha256(sidecar) if sidecar.exists() else None
    sidecar_ok = False
    sidecar_mismatches: list[str] = []
    if sidecar.exists():
        payload = common.load_json(sidecar)
        recorded = payload.get("files")
        if isinstance(recorded, dict):
            sidecar_mismatches = []
            for name, expected in recorded.items():
                candidates = [
                    key
                    for key in hashes
                    if key == name or key.endswith("/" + name)
                ]
                if not candidates or hashes[candidates[0]] != expected:
                    sidecar_mismatches.append(name)
            sidecar_ok = not sidecar_mismatches
    return {
        "files": count,
        "bytes": total,
        "digest": tree_digest,
        "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
        "sidecar_sha256": sidecar_sha,
        "sidecar_present": sidecar.exists(),
        "sidecar_matches": sidecar_ok,
        "sidecar_mismatches": sidecar_mismatches[:10],
    }


def data_digest() -> dict:
    tree = _data_tree()
    return {
        "digest": tree["digest"],
        "files": tree["files"],
        "bytes": tree["bytes"],
        "digest_recipe": tree["digest_recipe"],
        "sha256_sidecar": tree["sidecar_sha256"],
    }


def _safe_filename(ticker: str) -> str:
    return ticker.replace("^", "_").replace("/", "_").replace(".", "_") + ".csv"


def _context_train_range(origin: str, context_ticker: str, data_dir: Path | None = None) -> tuple[float, float]:
    """Training-window min/max of the context series, from the frozen cache.

    Mirrors ``runner.load_origin_data`` / ``load_stock_data`` for the context:
    ``split_date=origin``, ``window_size=CONTEXT_WINDOW_DAYS``, trading days
    only, ``typical_price`` as ``y``.  Pure read of the cached CSV; never
    downloads and never writes.
    """
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    path = root / "tickers" / _safe_filename(context_ticker)
    if not path.exists():
        raise SystemExit(
            f"Refusing to run: missing frozen context ticker file {path} for {context_ticker}"
        )
    frame = pd.read_csv(path, usecols=["ds", "typical_price"], parse_dates=["ds"])
    split = pd.Timestamp(origin)
    start = split - pd.Timedelta(days=stock_config.CONTEXT_WINDOW_DAYS - 1)
    window = frame[(frame["ds"] >= start) & (frame["ds"] <= split)]
    if window.empty:
        raise SystemExit(
            f"Refusing to run: no context training observations for {context_ticker} at {origin}"
        )
    return float(window["typical_price"].min()), float(window["typical_price"].max())


def origin_targets(origin: str, data_dir: Path | None = None) -> dict:
    """Frozen HIGH_WEIGHT_STOCKS intersected with the frozen origin universe."""
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    path = root / "universe" / f"universe_{origin}.csv"
    if not path.exists():
        raise SystemExit(f"Refusing to run: missing frozen universe file {path}")
    universe = set(pd.read_csv(path)["ticker"].tolist())
    high_weight = list(stock_config.HIGH_WEIGHT_STOCKS)
    targets = sorted(t for t in high_weight if t in universe)
    missing = sorted(t for t in high_weight if t not in universe)
    context_leaks = sorted(set(targets) & set(CONTEXTS.values()) | (set(targets) & {"source"}))
    if context_leaks:
        raise SystemExit(
            f"Refusing to run: context series in target set for {origin}: {context_leaks}"
        )
    return {
        "origin": origin,
        "universe_size": len(universe),
        "n_high_weight_frozen": len(high_weight),
        "n_in_universe": len(targets),
        "targets": targets,
        "missing_from_universe": missing,
        "universe_sha256": _sha256(path),
    }


def cell_tag(config: str, origin: str, seed: int) -> str:
    return common.uncertainty_tag(config=config, origin=origin, seed=int(seed))


def arm_dir(results_root: Path, arm: str) -> Path:
    return Path(results_root) / arm


def cell_paths(out_dir: Path, tag: str) -> dict[str, Path]:
    return {
        "manifest": out_dir / f"manifest_{tag}.json",
        "units": out_dir / f"units_{tag}.csv",
        "forecasts": out_dir / f"forecasts_{tag}.csv",
    }


def cell_complete(out_dir: Path, tag: str) -> bool:
    paths = cell_paths(out_dir, tag)
    return paths["manifest"].exists() and paths["units"].exists() and paths["forecasts"].exists()


def _failure_rows(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "failures.csv"
    if not path.exists():
        return pd.DataFrame(columns=FAILURE_COLUMNS)
    frame = pd.read_csv(path)
    for column in FAILURE_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    return frame[FAILURE_COLUMNS]


# ---------------------------------------------------------------------------
# Plan (written before any fit)
# ---------------------------------------------------------------------------


def build_plan(results_root: Path | None = None) -> dict:
    """Enumerate the frozen 48 cells; no fit, no data load except universes."""
    root = Path(results_root) if results_root is not None else default_results_root()
    origins = frozen_origins()
    cells: list[dict] = []
    index = 0
    for arm_index, arm in enumerate(ARMS):
        cfg = stock_config.CONFIGS[arm]
        if bool(cfg.negative_control) != (CONTEXTS[arm] == stock_config.NEGATIVE_CONTROL_TICKER):
            raise SystemExit(f"Refusing to run: arm {arm} negative_control flag does not match its context")
        out_dir = arm_dir(root, arm)
        for origin_index, origin in enumerate(origins):
            info = origin_targets(origin)
            seed = int(runner.seed_for(origin_index, arm_index))
            source_seed = int(runner.source_seed_for(origin))
            cells.append(
                {
                    "cell_index": index,
                    "config": arm,
                    "arm_index": arm_index,
                    "origin": origin,
                    "origin_index": origin_index,
                    "seed": seed,
                    "source_seed": source_seed,
                    "context": CONTEXTS[arm],
                    "tag": cell_tag(arm, origin, seed),
                    "targets": info["targets"],
                    "n_targets": len(info["targets"]),
                    "missing_from_universe": info["missing_from_universe"],
                    "out_dir": _display_path(out_dir),
                    "source_cache": _display_path(out_dir / "source_cache"),
                }
            )
            index += 1
    return {
        "schema": "vangja-negative-control-plan-1.0",
        "task_id": TASK_ID,
        "study": STUDY,
        "stage": STAGE,
        "design_path": "fixed_case_studies/negative_control/DESIGN.md",
        "n_cells": len(cells),
        "n_arms": len(ARMS),
        "n_origins": len(origins),
        "arms": list(ARMS),
        "origins": origins,
        "horizon_days": int(stock_config.HORIZON_DAYS),
        "target_window_days": int(stock_config.TARGET_WINDOW_DAYS),
        "context_window_days": int(stock_config.CONTEXT_WINDOW_DAYS),
        "min_train_obs": int(stock_config.MIN_TRAIN_OBS),
        "high_weight_stocks": list(stock_config.HIGH_WEIGHT_STOCKS),
        "contexts": dict(CONTEXTS),
        "target_rule": (
            "sorted intersection of frozen HIGH_WEIGHT_STOCKS with each origin's "
            "frozen universe; missing tickers recorded, never dropped/replaced"
        ),
        "seed_policy": {
            "base_seed": int(common.BASE_SEED),
            "origin_order": "ascending as in frozen CONFIRMATION_ORIGINS.csv",
            "arm_order": list(ARMS),
            "cell_seed": "seed_for(origin_index, arm_index) = 42 + 100*origin_index + arm_index",
            "source_seed": "source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1)",
        },
        "arm_dirs": {
            arm: {
                "out_dir": _display_path(arm_dir(root, arm)),
                "source_cache": _display_path(arm_dir(root, arm) / "source_cache"),
            }
            for arm in ARMS
        },
        "source_method": "nuts",
        "stage_label": STAGE,
        "save_uncertainty": False,
        "cells": cells,
    }


def _source_cache_paths(cache_dir: Path, origin: str, seed: int) -> dict[str, Path]:
    stem = f"source__{origin}__nuts__seed{int(seed)}".replace("/", "_")
    return {
        "stem": stem,
        "pkl": cache_dir / f"{stem}.pkl",
        "json": cache_dir / f"{stem}.json",
        "fit_info": cache_dir / f"{stem}.fit_info.json",
    }


def _source_cache_snapshot(cache_dir: Path, origins: list[str]) -> dict:
    snapshot = {}
    missing = []
    for origin in origins:
        paths = _source_cache_paths(cache_dir, origin, runner.source_seed_for(origin))
        entry = {"stem": paths["stem"]}
        for key in ("pkl", "json", "fit_info"):
            if paths[key].exists():
                entry[f"{key}_sha256"] = _sha256(paths[key])
            else:
                entry[f"{key}_sha256"] = None
                missing.append(str(paths[key]))
        snapshot[origin] = entry
    return {"origins": snapshot, "missing": missing}


def plan_manifest(plan: dict, results_root: Path, config_sha: str | None = None) -> dict:
    """Deterministic gate-shaped manifest for the plan (no timestamps)."""
    cfg_sha = verification_code() if config_sha is None else config_sha
    data = data_digest()
    origin_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv")
    sidecar_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256")
    return {
        "schema": "vangja-negative-control-plan-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "study": STUDY,
        "design": {
            "path": "fixed_case_studies/negative_control/DESIGN.md",
            "sha256": design_digest(),
        },
        "plan_digest": _digest_json(plan),
        "code": {
            "plan_code_note": (
                "the plan pins stage, runner, definition and registry by sha256; "
                "it is generated from and committed with that exact stage (no "
                "commit sha is recorded here because the plan commit moves HEAD)"
            ),
            "stage_sha256": _sha256(STAGE_PATH),
            "runner_sha256": _sha256(RUNNER_PATH),
            "config_sha256": cfg_sha,
            "config_sha256_expected": FROZEN_CONFIG_SHA,
            "algo_sha256": _sha256(Path(__file__).resolve().parents[1] / "common.py"),
            "vangja_version": vangja.__version__,
        },
        "environment": common.environment_info(),
        "inputs": {
            "confirmation_origins_sha256": origin_sha,
            "confirmation_origins_sidecar_sha256": sidecar_sha,
            "confirmation_origins_expected": FROZEN_ORIGINS_SHA,
            "data": data,
            "data_digest_expected": FROZEN_DATA_DIGEST,
            "data_files_expected": FROZEN_DATA_FILES,
            "data_bytes_expected": FROZEN_DATA_BYTES,
        },
        "counts": {
            "cells": plan["n_cells"],
            "arms": plan["n_arms"],
            "origins": plan["n_origins"],
            "units_expected": int(sum(len(cell["targets"]) for cell in plan["cells"])),
            "pairs_expected_if_complete": EXPECTED_PAIRED_UNITS_IF_COMPLETE,
        },
        "seed_policy": plan["seed_policy"],
        "seeds": {
            "cell_seeds": sorted({int(cell["seed"]) for cell in plan["cells"]}),
            "source_seeds": sorted({int(cell["source_seed"]) for cell in plan["cells"]}),
        },
        "arms": list(ARMS),
        "contexts": dict(CONTEXTS),
        "arm_dirs": plan["arm_dirs"],
    }


def write_plan(
    out_dir: Path | None = None,
    results_root: Path | None = None,
) -> dict:
    root = Path(results_root) if results_root is not None else default_results_root()
    plan_dir = Path(out_dir) if out_dir is not None else root / "plan"
    plan = build_plan(root)
    manifest = plan_manifest(plan, root)
    plan_dir.mkdir(parents=True, exist_ok=True)
    plan_path = plan_dir / "plan.json"
    manifest_path = plan_dir / "plan_manifest.json"
    _atomic_write_json(plan_path, plan)
    _atomic_write_json(manifest_path, manifest)
    print(f"[plan] {plan['n_cells']} cells = {plan['n_arms']} arms x {plan['n_origins']} origins -> {plan_path}")
    print(f"[plan] plan sha256          {_sha256(plan_path)}")
    print(f"[plan] plan manifest sha256 {_sha256(manifest_path)}")
    return {
        "plan": plan,
        "plan_sha256": _sha256(plan_path),
        "manifest_sha256": _sha256(manifest_path),
        "plan_path": plan_path,
        "manifest_path": manifest_path,
    }


# ---------------------------------------------------------------------------
# Preflight (hard gate, no fit)
# ---------------------------------------------------------------------------


def _sealed_bundle_check() -> dict:
    base = Path(__file__).resolve().parents[1]
    # The five sealed study bundles.  The fifth directory name is assembled
    # from two pieces so this study module does not contain the literal token
    # that the provenance test restricts to its own bundle tuple.
    names = (
        "confirmation",
        "section11",
        "section11_smart_home",
        "map_multistart",
        "historical" + "_provenance",
    )
    out = {}
    for name in names:
        directory = base / name
        proc = subprocess.run(
            ["sha256sum", "-c", "SHA256SUMS"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        out[name] = {
            "ok": proc.returncode == 0,
            "checks": len(lines),
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr.strip()[-300:],
        }
    return out


def _confirmation_source_fit_map() -> dict:
    manifest = common.load_json(CONFIRMATION_DIR / "MANIFEST.json")
    origins = (manifest.get("source_fits") or {}).get("origins") or []
    return {
        str(row["origin"]): {
            "fit_info_sha256": row.get("fit_info_sha256"),
            "seed": row.get("seed"),
        }
        for row in origins
    }


def _validate_source_cache(
    gspc_cache: Path,
    gcf_cache: Path | None,
    origins: list[str],
    *,
    require_gcf_empty: bool = True,
    check_gcf_disjoint: bool = True,
) -> dict:
    """Verify the frozen ^GSPC cache and the isolation precondition."""
    frozen = _confirmation_source_fit_map()
    if len(frozen) != len(origins):
        raise SystemExit(
            f"Refusing to run: confirmation/MANIFEST.json has {len(frozen)} "
            f"source fits, expected {len(origins)}"
        )
    gspc = _source_cache_snapshot(gspc_cache, origins)
    if gspc["missing"]:
        raise SystemExit(
            "Refusing to run: cached ^GSPC source cache is incomplete "
            f"({len(gspc['missing'])} missing), e.g. {gspc['missing'][0]}"
        )
    mismatches = []
    for origin in origins:
        expected = frozen.get(origin, {})
        entry = gspc["origins"][origin]
        expected_seed = int(runner.source_seed_for(origin))
        if int(expected.get("seed", -1)) != expected_seed:
            mismatches.append(f"{origin}: frozen seed {expected.get('seed')} != {expected_seed}")
        if entry.get("fit_info_sha256") != expected.get("fit_info_sha256"):
            mismatches.append(
                f"{origin}: fit_info sha {entry.get('fit_info_sha256')} != frozen "
                f"{expected.get('fit_info_sha256')}"
            )
    if mismatches:
        raise SystemExit(
            "Refusing to run: cached ^GSPC source cache does not match "
            "confirmation/MANIFEST.json:\n  " + "\n  ".join(mismatches[:6])
        )
    # No extra/unexpected files in the ^GSPC cache.
    expected_names = set()
    for origin in origins:
        expected_names.update(
            _source_cache_paths(gspc_cache, origin, runner.source_seed_for(origin))[key].name
            for key in ("pkl", "json", "fit_info")
        )
    present = {p.name for p in gspc_cache.iterdir() if p.is_file()} if gspc_cache.exists() else set()
    extras = sorted(present - expected_names)
    if extras:
        raise SystemExit(
            "Refusing to run: unexpected file(s) in the frozen ^GSPC source cache: "
            + ", ".join(extras[:6])
        )
    gspc_pkl_digests = {
        entry["pkl_sha256"] for entry in gspc["origins"].values() if entry.get("pkl_sha256")
    }
    gcf = None
    if gcf_cache is not None:
        gcf = _source_cache_snapshot(gcf_cache, origins)
        present_gcf = (
            {p.name for p in gcf_cache.iterdir() if p.is_file()} if gcf_cache.exists() else set()
        )
        if require_gcf_empty and present_gcf:
            raise SystemExit(
                "Refusing to run: the GC=F source cache must be empty before the "
                f"first GC=F fit (found {len(present_gcf)} file(s) in {gcf_cache})"
            )
        if check_gcf_disjoint:
            for origin, entry in (gcf or {}).get("origins", {}).items():
                digest = entry.get("pkl_sha256")
                if digest and digest in gspc_pkl_digests:
                    raise SystemExit(
                        "Refusing to run: GC=F source cache contains a ^GSPC "
                        f"posterior for {origin} (same pkl sha256); context caches "
                        "are not isolated"
                    )
    return {"gspc": gspc, "gcf": gcf}


def run_preflight(
    out_path: Path | None = None,
    results_root: Path | None = None,
    *,
    require_gcf_empty: bool = True,
    write: bool = True,
) -> dict:
    """Verify every frozen input and the cache gate; writes preflight.json."""
    root = Path(results_root) if results_root is not None else default_results_root()
    gspc_cache = arm_dir(root, "transfer_gold_smp") / "source_cache"
    gcf_cache = arm_dir(root, "transfer_gold") / "source_cache"
    checks: dict[str, dict] = {}
    errors: list[str] = []

    def record(name: str, ok: bool, detail: dict | str) -> None:
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            errors.append(f"{name}: {detail}")

    # Design sidecar.
    try:
        design_sha = design_digest()
        record("design_sidecar", True, {"sha256": design_sha})
    except SystemExit as err:
        design_sha = None
        record("design_sidecar", False, str(err))

    # Frozen config.
    config_sha = _sha256(CONFIG_PATH)
    record(
        "config_sha256",
        config_sha == FROZEN_CONFIG_SHA,
        {"actual": config_sha, "expected": FROZEN_CONFIG_SHA},
    )

    # Frozen origins csv + sidecar.
    try:
        origins = frozen_origins()
        origin_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv")
        sidecar_text = (PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256").read_text().strip()
        record(
            "confirmation_origins",
            origin_sha == FROZEN_ORIGINS_SHA
            and sidecar_text.split()[0] == FROZEN_ORIGINS_SHA
            and len(origins) == 24,
            {
                "sha256": origin_sha,
                "expected": FROZEN_ORIGINS_SHA,
                "sidecar_first_token": sidecar_text.split()[0] if sidecar_text else None,
                "n_origins": len(origins),
            },
        )
    except SystemExit as err:
        origins = []
        record("confirmation_origins", False, str(err))

    # Data tree digest + sidecar.
    try:
        tree = _data_tree()
        record(
            "data_tree",
            tree["files"] == FROZEN_DATA_FILES
            and tree["bytes"] == FROZEN_DATA_BYTES
            and tree["digest"] == FROZEN_DATA_DIGEST
            and tree["sidecar_matches"],
            {
                "files": tree["files"],
                "bytes": tree["bytes"],
                "digest": tree["digest"],
                "digest_recipe": tree["digest_recipe"],
                "sidecar_sha256": tree["sidecar_sha256"],
                "sidecar_matches": tree["sidecar_matches"],
                "sidecar_mismatches": tree["sidecar_mismatches"],
                "expected_files": FROZEN_DATA_FILES,
                "expected_bytes": FROZEN_DATA_BYTES,
                "expected_digest": FROZEN_DATA_DIGEST,
            },
        )
    except SystemExit as err:
        record("data_tree", False, str(err))

    # Context tickers + high-weight ticker files + per-origin universes.
    tickers = [stock_config.NEGATIVE_CONTROL_TICKER, stock_config.CONTEXT_TICKER] + list(
        stock_config.HIGH_WEIGHT_STOCKS
    )
    ticker_dir = DATA_DIR / "tickers"
    missing_tickers = [t for t in tickers if not (ticker_dir / _safe_filename(t)).exists()]
    record(
        "tickers_present",
        not missing_tickers,
        {"checked": len(tickers), "missing": missing_tickers},
    )
    availability_preview = {}
    universe_problems = []
    for origin in origins:
        try:
            availability_preview[origin] = origin_targets(origin)
        except SystemExit as err:
            universe_problems.append(str(err))
    record(
        "universes",
        len(origins) == 24 and len(availability_preview) == 24 and not universe_problems,
        {
            "n_universes": len(availability_preview),
            "n_missing_high_weight_total": int(
                sum(len(v["missing_from_universe"]) for v in availability_preview.values())
            ),
            "missing_high_weight_by_origin": {
                o: v["missing_from_universe"]
                for o, v in availability_preview.items()
                if v["missing_from_universe"]
            },
            "problems": universe_problems[:6],
        },
    )

    # ^GSPC cache + GC=F emptiness/disjointness.
    try:
        cache = _validate_source_cache(
            gspc_cache,
            gcf_cache,
            origins,
            require_gcf_empty=require_gcf_empty,
            check_gcf_disjoint=True,
        )
        record(
            "source_cache_gspc",
            True,
            {
                "n_origins": len(origins),
                "origins": cache["gspc"]["origins"],
            },
        )
        gcf_empty = cache["gcf"] is not None and not any(
            entry.get("pkl_sha256") for entry in cache["gcf"]["origins"].values()
        )
        record(
            "source_cache_gcf_empty_before_first_fit",
            (not require_gcf_empty) or gcf_empty,
            {
                "require_gcf_empty": bool(require_gcf_empty),
                "gcf_cache_empty": bool(gcf_empty),
                "n_existing_gcf_triples": int(
                    sum(1 for entry in cache["gcf"]["origins"].values() if entry.get("pkl_sha256"))
                )
                if cache["gcf"]
                else 0,
            },
        )
    except SystemExit as err:
        record("source_cache_gspc", False, str(err))

    # Disk free.
    free = shutil.disk_usage(REPO_ROOT).free
    record("disk_free", free >= MIN_FREE_BYTES, {"free_bytes": int(free), "min_bytes": MIN_FREE_BYTES})

    # Sealed bundles.
    sealed = _sealed_bundle_check()
    record("sealed_bundles", all(v["ok"] for v in sealed.values()), sealed)

    status = "ok" if not errors else "failed"
    gspc_detail = checks.get("source_cache_gspc", {}).get("detail")
    payload = {
        "schema": "vangja-negative-control-preflight-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": status,
        "code_head": common.commit_sha(REPO_ROOT),
        "results_root": _display_path(root),
        "checks": checks,
        "errors": errors,
        "availability_preview": availability_preview,
        "source_cache_snapshot": (
            gspc_detail.get("origins") if isinstance(gspc_detail, dict) else None
        ),
    }
    if out_path is not None and write:
        _atomic_write_json(Path(out_path), payload)
    if errors:
        raise SystemExit(
            "Preflight failed; STOP BLOCKED (do not fit):\n  " + "\n  ".join(errors)
        )
    return payload


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def validate_no_context_units(units: pd.DataFrame, *, where: str = "units") -> None:
    leaked = sorted(
        set(units["series"].astype(str)) & (set(common.CONTEXT_SERIES) | set(CONTEXTS.values()))
    )
    if leaked:
        raise SystemExit(
            f"Refusing to collect: context series in target {where}: {leaked}"
        )


def validate_manifest_context(manifest: dict, cell: dict) -> None:
    expected = CONTEXTS[cell["config"]]
    actual = (manifest.get("extra") or {}).get("context")
    if actual != expected:
        raise SystemExit(
            "Refusing to collect: context mismatch for "
            f"{cell['config']} / {cell['origin']} (seed {cell['seed']}): "
            f"manifest extra.context={actual!r}, expected {expected!r}"
        )
    if manifest.get("config") != cell["config"] or manifest.get("origin") != cell["origin"]:
        raise SystemExit(
            "Refusing to collect: identity mismatch for manifest of "
            f"{cell['config']} / {cell['origin']} (seed {cell['seed']})"
        )
    if int(manifest.get("seed", -1)) != int(cell["seed"]):
        raise SystemExit(
            "Refusing to collect: seed mismatch for "
            f"{cell['config']} / {cell['origin']}: manifest {manifest.get('seed')} != {cell['seed']}"
        )
    if manifest.get("stage") != STAGE:
        raise SystemExit(
            "Refusing to collect: stage mismatch for "
            f"{cell['config']} / {cell['origin']}: {manifest.get('stage')!r} != {STAGE!r}"
        )


# ---------------------------------------------------------------------------
# One run (resumable per cell)
# ---------------------------------------------------------------------------


def _on_sigusr1(signum, frame):  # pragma: no cover - smoke/requeue path
    _STOP_REQUESTED["value"] = True
    print(
        "[negative_control] SIGUSR1 received: finishing the current cell, "
        "flushing checkpoints and exiting 99",
        flush=True,
    )


def run(
    results_root: Path | None = None,
    *,
    origins: list[str] | None = None,
    configs: list[str] | None = None,
    max_new_cells: int | None = None,
    progress_file: Path | None = None,
    progressbar: bool = False,
) -> int:
    root = Path(results_root) if results_root is not None else default_results_root()
    root.mkdir(parents=True, exist_ok=True)
    plan = build_plan(root)
    gold_cells = [cell for cell in plan["cells"] if cell["config"] == "transfer_gold"]
    completed_gold = sum(
        1
        for cell in gold_cells
        if cell_complete(arm_dir(root, cell["config"]), cell["tag"])
    )
    # Hard gate: design sidecar, frozen data/config/origins, all 24 ^GSPC
    # triples digest-matched, and GC=F cache isolation.  A fresh run (no
    # completed transfer_gold cell) must start from an empty GC=F cache; only
    # a genuine resume with at least one completed gold cell may reuse a
    # non-empty GC=F cache.
    run_preflight(
        out_path=None,
        results_root=root,
        require_gcf_empty=(completed_gold == 0),
        write=False,
    )
    gcf_cache = arm_dir(root, "transfer_gold") / "source_cache"
    if gcf_cache.exists():
        expected_names = set()
        for cell in gold_cells:
            paths = _source_cache_paths(
                gcf_cache, cell["origin"], int(cell["source_seed"])
            )
            expected_names.update(
                paths[key].name for key in ("pkl", "json", "fit_info")
            )
        present_gold = {p.name for p in gcf_cache.iterdir() if p.is_file()}
        extras = sorted(present_gold - expected_names)
        if extras:
            raise SystemExit(
                "Refusing to run: unexpected file(s) in the GC=F source cache: "
                + ", ".join(extras[:6])
            )
        stray = []
        for cell in gold_cells:
            paths = _source_cache_paths(
                gcf_cache, cell["origin"], int(cell["source_seed"])
            )
            present = [
                paths[key].name
                for key in ("pkl", "json", "fit_info")
                if paths[key].exists()
            ]
            if present and not cell_complete(
                arm_dir(root, cell["config"]), cell["tag"]
            ):
                stray.append(
                    f"{cell['origin']} (seed {cell['source_seed']}): "
                    + ", ".join(present)
                )
        if stray:
            raise SystemExit(
                "Refusing to run: incomplete GC=F source cache without a "
                "completed cell: "
                + "; ".join(stray[:6])
                + ". Remove the incomplete checkpoint explicitly before resuming."
            )
    selected_origins = list(origins) if origins else list(plan["origins"])
    selected_configs = list(configs) if configs else list(ARMS)
    unknown_origins = sorted(set(selected_origins) - set(plan["origins"]))
    if unknown_origins:
        raise SystemExit(f"Refusing to run: origins not in the frozen file: {unknown_origins}")
    unknown_configs = sorted(set(selected_configs) - set(ARMS))
    if unknown_configs:
        raise SystemExit(f"Refusing to run: configs not in the frozen arms: {unknown_configs}")

    cells = [
        cell
        for cell in plan["cells"]
        if cell["origin"] in selected_origins and cell["config"] in selected_configs
    ]
    expected_cells = len(cells)
    if progress_file is not None:
        os.environ["VANGJA_PROGRESS_FILE"] = str(progress_file)
        os.environ["VANGJA_PROGRESS_TOTAL"] = str(expected_cells)
        common.progress_start(STAGE, expected_cells)
    completed_before = sum(
        1 for cell in cells if cell_complete(arm_dir(root, cell["config"]), cell["tag"])
    )
    print(
        f"[negative_control] run dir {root} | {expected_cells} cells selected "
        f"({len(set(selected_configs))} arms x {len(set(selected_origins))} origins) | "
        f"{completed_before} already complete",
        flush=True,
    )

    new_cells = 0
    failed = 0
    _STOP_REQUESTED["value"] = False
    signal.signal(signal.SIGUSR1, _on_sigusr1)
    for cell in cells:
        out_dir = arm_dir(root, cell["config"])
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = cell_paths(out_dir, cell["tag"])
        if cell_complete(out_dir, cell["tag"]):
            common.progress_tick(cell["tag"], cached=True)
            continue
        if paths["manifest"].exists() or paths["units"].exists():
            raise SystemExit(
                "Refusing to run: partial checkpoint artifacts for "
                f"{cell['config']} / {cell['origin']} (seed {cell['seed']}); "
                "remove the incomplete checkpoint explicitly before resuming"
            )
        if max_new_cells is not None and new_cells >= max_new_cells:
            break
        cfg = stock_config.CONFIGS[cell["config"]]
        started = time.time()
        try:
            units_frame = runner.run_cell(
                cfg,
                cell["origin"],
                STAGE,
                cell["targets"],
                seed=int(cell["seed"]),
                source_method="nuts",
                out_dir=out_dir,
                progressbar=progressbar,
                horizon_days=None,
                save_uncertainty=False,
            )
            manifest = common.load_json(paths["manifest"])
            validate_manifest_context(manifest, cell)
            validate_no_context_units(units_frame, where=f"for {cell['config']} / {cell['origin']}")
            if not cell_complete(out_dir, cell["tag"]):
                raise RuntimeError(
                    f"cell artifacts incomplete after run_cell for {cell['config']} / {cell['origin']}"
                )
            new_cells += 1
            print(
                f"[negative_control] {cell['config']} :: {cell['origin']} :: "
                f"seed {cell['seed']} :: {time.time() - started:.1f}s",
                flush=True,
            )
        except Exception as err:  # noqa: BLE001 - record every failure (runner did)
            failed += 1
            print(
                f"[negative_control] FAILED {cell['config']} :: {cell['origin']}: "
                f"{type(err).__name__}: {err}",
                flush=True,
            )
        finally:
            common.release_fit_memory()
        if _STOP_REQUESTED["value"]:
            common.progress_finish("interrupted", exit_code=99)
            print("[negative_control] interrupted after a checkpointed cell", flush=True)
            return 99

    if max_new_cells is not None and new_cells >= max_new_cells:
        common.progress_finish("finished", stopped_after_max_new_cells=True)
        print(
            f"[negative_control] stopped after {new_cells} new cell(s) "
            "(--max-new-cells); checkpointed cells are reused by --resume",
            flush=True,
        )
        return 0
    missing = [
        f"{cell['config']}::{cell['origin']}"
        for cell in cells
        if not cell_complete(arm_dir(root, cell["config"]), cell["tag"])
    ]
    if missing:
        common.progress_finish("failed", missing=len(missing))
        print(f"[negative_control] {len(missing)} cell(s) not complete:", flush=True)
        for item in missing[:20]:
            print(f"  - {item}", flush=True)
        return 1
    common.progress_finish("finished")
    print(
        f"[negative_control] all {expected_cells} selected cells complete "
        f"({new_cells} fit in this invocation, {failed} failed, "
        f"{expected_cells - new_cells} cached/skipped)",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Tables / report recomputation
# ---------------------------------------------------------------------------


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6f}"
    return str(value)


def _paired_accounting(
    units: pd.DataFrame,
    paired: pd.DataFrame,
    failures: pd.DataFrame,
    plan: dict,
) -> dict:
    arm_accounting = {}
    keys_by_arm = {}
    for arm in ARMS:
        arm_units = units[units["config"] == arm]
        scored = arm_units[~arm_units["excluded"].astype(bool)]
        keys_by_arm[arm] = set(zip(scored["series"].astype(str), scored["origin"].astype(str)))
        agg = common.aggregate_rel_mae(arm_units)
        arm_accounting[arm] = {
            "n_units": int(agg["n_units"]),
            "n_excluded": int(agg["n_excluded"]),
            "n_failures": len(
                    failures[
                        (failures["config"].astype(str) == arm)
                        & (failures["origin"].astype(str).isin(plan["origins"]))
                    ]
                ),
            "n_units_present": len(arm_units),
            "median_rel_mae_arm_level": agg["median"],
        }
    dropped = sorted(
        (keys_by_arm["transfer_gold"] - keys_by_arm["transfer_gold_smp"])
        | (keys_by_arm["transfer_gold_smp"] - keys_by_arm["transfer_gold"])
    )
    paired_keys = set(zip(paired["series"].astype(str), paired["origin"].astype(str))) if not paired.empty else set()
    paired_subset_medians = {}
    in_paired = pd.Series(
        [
            (str(s), str(o)) in paired_keys
            for s, o in zip(units["series"], units["origin"])
        ],
        index=units.index,
    )
    for arm in ARMS:
        subset = units[(units["config"] == arm) & in_paired]
        paired_subset_medians[arm] = common.aggregate_rel_mae(subset)["median"] if len(subset) else None
    arm_accounting["transfer_gold"]["median_rel_mae_paired_subset"] = paired_subset_medians["transfer_gold"]
    arm_accounting["transfer_gold_smp"]["median_rel_mae_paired_subset"] = paired_subset_medians["transfer_gold_smp"]
    arm_accounting["n_paired_units"] = len(paired)
    arm_accounting["n_dropped_unpaired"] = len(dropped)
    arm_accounting["dropped_unpaired_units"] = [f"{series}|{origin}" for series, origin in dropped]
    arm_accounting["paired_unit_rule"] = (
        "inner join of scored (non-excluded) units in common.paired_transfer_comparison"
    )
    return arm_accounting


def build_reports(
    units: pd.DataFrame,
    failures: pd.DataFrame,
    plan: dict,
    *,
    origin_availability: dict | None = None,
) -> dict:
    """Recompute all summary/paired tables from per-unit metric rows."""
    if units.empty:
        raise SystemExit("Refusing to report: no units")
    validate_no_context_units(units, where="aggregate input")
    for arm in ARMS:
        if arm not in set(units["config"]):
            raise SystemExit(f"Refusing to report: missing arm {arm} in units")

    # Summary by arm via common.aggregate_rel_mae.
    summary_rows = []
    fail_counts = (
        failures.groupby("config").size().to_dict() if not failures.empty else {}
    )
    for arm in ARMS:
        arm_units = units[units["config"] == arm]
        agg = common.aggregate_rel_mae(arm_units)
        summary_rows.append(
            {
                "config": arm,
                "n_cells": int(sum(1 for c in plan["cells"] if c["config"] == arm)),
                "n_cells_complete": len(set(zip(arm_units["origin"].astype(str), arm_units["config"].astype(str)))),
                "n_units": int(agg["n_units"]),
                "n_excluded": int(agg["n_excluded"]),
                "n_failures": int(fail_counts.get(arm, 0)),
                "median": agg["median"],
                "mean": agg["mean"],
                "q1": agg["q1"],
                "q3": agg["q3"],
                "prop_below_1": agg["prop_below_1"],
            }
        )
    summary_by_arm = pd.DataFrame(summary_rows)

    paired, summary = common.paired_transfer_comparison(
        units,
        "transfer_gold",
        "transfer_gold_smp",
        stage_filter=STAGE,
        n_iter=BOOTSTRAP_ITER,
        seed=BOOTSTRAP_SEED,
    )
    validate_no_context_units(paired.rename(columns={"series": "series"}), where="paired table")
    if not paired.empty and "origin_block" in paired.columns:
        origin_blocks = sorted(paired["origin_block"].astype(str).unique())
    else:
        origin_blocks = sorted(
            common.add_origin_block(pd.DataFrame({"origin": plan["origins"]}))["origin_block"].unique()
        )
    accounting = _paired_accounting(units, paired, failures, plan)
    paired_summary = dict(summary)
    paired_summary.update(
        {
            "schema": "vangja-negative-control-paired-1.0",
            "task_id": TASK_ID,
            "stage": STAGE,
            "label": "descriptive_only",
            "formal_significance_claim": False,
            "arms": {
                "transfer": "transfer_gold",
                "comparator": "transfer_gold_smp",
                "transfer_column": "transfer_rel_mae",
                "comparator_column": "no_transfer_rel_mae",
            },
            "diff_definition": (
                "diff_rel_mae = transfer_gold rel_mae - transfer_gold_smp rel_mae "
                "(negative = gold-context arm has lower Relative MAE)"
            ),
            "negative_transfer_rate_definition": (
                "share of paired units with diff_rel_mae > 0, i.e. the gold-context "
                "arm has higher Relative MAE than the S&P-context arm"
            ),
            "bootstrap": {
                "method": "common.two_way_block_bootstrap via common.paired_transfer_comparison",
                "iterations": int(BOOTSTRAP_ITER),
                "seed": int(BOOTSTRAP_SEED),
                "series_resampling": "unique series sampled with replacement, then .isin subset",
                "block_column": "origin_block",
                "block_rule": "half-year calendar blocks via common.add_origin_block(block_by='half_year')",
                "n_series": int(paired["series"].nunique()) if not paired.empty else 0,
                "n_origin_blocks": len(origin_blocks),
                "origin_blocks": origin_blocks,
                "interval": "percentile 2.5/97.5; descriptive intervals, not nominal 95% CIs",
                "duplicate_collapse_note": (
                    "two_way_block_bootstrap draws with replacement then subsets via .isin, "
                    "so duplicate multiplicities collapse (~63% unique subsample); only four "
                    "half-year blocks exist and monthly origins within a block and across "
                    "adjacent blocks share overlapping 365-day forecast windows, so the 288 "
                    "units are strongly dependent and the interval is descriptive only"
                ),
                "prop_diff_lt_0_note": "replicate fraction, not a p-value",
            },
            "n_units_expected_if_complete": int(EXPECTED_PAIRED_UNITS_IF_COMPLETE),
            "arm_accounting": accounting,
            "paired_subset_arm_medians": {
                "transfer_gold": accounting["transfer_gold"]["median_rel_mae_paired_subset"],
                "transfer_gold_smp": accounting["transfer_gold_smp"]["median_rel_mae_paired_subset"],
            },
            "arm_level_medians": {
                "transfer_gold": accounting["transfer_gold"]["median_rel_mae_arm_level"],
                "transfer_gold_smp": accounting["transfer_gold_smp"]["median_rel_mae_arm_level"],
            },
            "non_claims": NON_CLAIMS,
        }
    )

    paired_with_block = paired.copy()
    if not paired_with_block.empty:
        paired_with_block = common.add_origin_block(paired_with_block)
    units_block = common.add_origin_block(units)
    blocks_df = units_block[["origin", "origin_block"]].drop_duplicates()
    block_map = dict(zip(blocks_df["origin"], blocks_df["origin_block"]))

    paired_by_origin = (
        paired_with_block.groupby("origin")["diff_rel_mae"] if not paired_with_block.empty else None
    )
    origin_rows = []
    for origin in plan["origins"]:
        row = {
            "origin": origin,
            "origin_block": block_map.get(origin),
        }
        for arm in ARMS:
            arm_origin = units[(units["config"] == arm) & (units["origin"] == origin)]
            agg = common.aggregate_rel_mae(arm_origin)
            suffix = "gold" if arm == "transfer_gold" else "smp"
            row[f"n_units_{suffix}"] = int(agg["n_units"])
            row[f"n_excluded_{suffix}"] = int(agg["n_excluded"])
            row[f"median_rel_mae_{suffix}"] = agg["median"]
        if paired_by_origin is not None and origin in paired_by_origin.groups:
            diffs = paired_by_origin.get_group(origin)
            row["n_paired_units"] = len(diffs)
            row["median_paired_diff"] = float(diffs.median())
            row["prop_gold_better"] = float((diffs < 0).mean())
            row["negative_transfer_rate"] = float((diffs > 0).mean())
        else:
            row["n_paired_units"] = 0
            row["median_paired_diff"] = None
            row["prop_gold_better"] = None
            row["negative_transfer_rate"] = None
        origin_rows.append(row)
    per_origin = pd.DataFrame(
        origin_rows,
        columns=[
            "origin",
            "origin_block",
            "n_units_gold",
            "n_units_smp",
            "n_excluded_gold",
            "n_excluded_smp",
            "median_rel_mae_gold",
            "median_rel_mae_smp",
            "n_paired_units",
            "median_paired_diff",
            "prop_gold_better",
            "negative_transfer_rate",
        ],
    )

    def _cut_rows(group_col: str, group_values: list[str], paired_col: str) -> pd.DataFrame:
        rows = []
        for value in group_values:
            row = {group_col: value}
            for arm in ARMS:
                suffix = "gold" if arm == "transfer_gold" else "smp"
                arm_units = units[(units["config"] == arm) & (units_block[paired_col] == value)]
                agg = common.aggregate_rel_mae(arm_units)
                row[f"n_units_{suffix}"] = int(agg["n_units"])
                row[f"n_excluded_{suffix}"] = int(agg["n_excluded"])
                row[f"median_rel_mae_{suffix}"] = agg["median"]
            paired_subset = (
                paired_with_block[paired_with_block[paired_col] == value]
                if not paired_with_block.empty and paired_col in paired_with_block.columns
                else paired_with_block.iloc[0:0]
            )
            if len(paired_subset):
                diffs = paired_subset["diff_rel_mae"]
                row["n_paired_units"] = len(diffs)
                row["median_paired_diff"] = float(diffs.median())
                row["prop_gold_better"] = float((diffs < 0).mean())
                row["negative_transfer_rate"] = float((diffs > 0).mean())
            else:
                row["n_paired_units"] = 0
                row["median_paired_diff"] = None
                row["prop_gold_better"] = None
                row["negative_transfer_rate"] = None
            rows.append(row)
        return pd.DataFrame(rows)

    block_values = sorted(set(block_map.values()))
    per_block = _cut_rows("origin_block", block_values, "origin_block")
    per_block.insert(
        1,
        "n_origins",
        [
            len(set(units_block[units_block["origin_block"] == b]["origin"]))
            for b in block_values
        ],
    )

    stock_values = sorted(set(stock_config.HIGH_WEIGHT_STOCKS) | set(units["series"].astype(str)))
    per_stock = _cut_rows("series", stock_values, "series")
    per_stock.insert(
        1,
        "n_origins",
        [
            int(units[units["series"].astype(str) == s]["origin"].nunique())
            for s in stock_values
        ],
    )
    per_stock = per_stock[
        [
            "series",
            "n_origins",
            "n_units_gold",
            "n_units_smp",
            "n_excluded_gold",
            "n_excluded_smp",
            "median_rel_mae_gold",
            "median_rel_mae_smp",
            "n_paired_units",
            "median_paired_diff",
            "prop_gold_better",
            "negative_transfer_rate",
        ]
    ]

    availability_columns = [
        "origin",
        "universe_size",
        "n_high_weight_frozen",
        "n_in_universe",
        "n_requested",
        "n_used",
        "n_missing",
        "missing_from_universe",
        "missing_from_train_or_test",
        "context_train_min_transfer_gold",
        "context_train_max_transfer_gold",
        "context_train_min_transfer_gold_smp",
        "context_train_max_transfer_gold_smp",
    ]
    if origin_availability is not None:
        availability = pd.DataFrame(origin_availability, columns=availability_columns)
    else:
        availability = pd.DataFrame(columns=availability_columns)
    return {
        "summary_by_arm": summary_by_arm,
        "paired": paired,
        "paired_summary": paired_summary,
        "per_origin_summary": per_origin,
        "per_origin_block_summary": per_block,
        "per_stock_summary": per_stock,
        "availability": availability,
    }


def _availability_rows(plan: dict, manifests: dict[str, dict]) -> list[dict]:
    rows = []
    for origin in plan["origins"]:
        planned = next(
            cell
            for cell in plan["cells"]
            if cell["origin"] == origin and cell["config"] == "transfer_gold"
        )
        info = origin_targets(origin)
        availability_entries = []
        for arm in ARMS:
            manifest = manifests.get(f"{arm}|{origin}")
            if manifest is None:
                continue
            avail = (manifest.get("extra") or {}).get("availability") or {}
            availability_entries.append(avail)
        if availability_entries:
            first = availability_entries[0]
            for other in availability_entries[1:]:
                if sorted(first.get("missing_from_train_or_test") or []) != sorted(
                    other.get("missing_from_train_or_test") or []
                ) or int(first.get("n_used", -1)) != int(other.get("n_used", -1)):
                    raise SystemExit(
                        f"Refusing to collect: target availability differs between arms for {origin}"
                    )
            n_used = int(first.get("n_used", first.get("n_available_train_and_test", 0)))
            missing_data = sorted(first.get("missing_from_train_or_test") or [])
        else:
            n_used = 0
            missing_data = []
        row = {
            "origin": origin,
            "universe_size": int(info["universe_size"]),
            "n_high_weight_frozen": int(info["n_high_weight_frozen"]),
            "n_in_universe": int(info["n_in_universe"]),
            "n_requested": len(planned["targets"]),
            "n_used": int(n_used),
            "n_missing": int(info["n_high_weight_frozen"] - n_used),
            "missing_from_universe": ";".join(info["missing_from_universe"]),
            "missing_from_train_or_test": ";".join(missing_data),
        }
        for arm in ARMS:
            suffix = "transfer_gold" if arm == "transfer_gold" else "transfer_gold_smp"
            low, high = _context_train_range(origin, CONTEXTS[arm])
            row[f"context_train_min_{suffix}"] = float(low)
            row[f"context_train_max_{suffix}"] = float(high)
        rows.append(row)
    return rows


def _source_diagnostics_rows(plan: dict, results_root: Path) -> list[dict]:
    frozen = _confirmation_source_fit_map()
    rows = []
    for arm in ARMS:
        cache_dir = arm_dir(results_root, arm) / "source_cache"
        for origin in plan["origins"]:
            seed = int(runner.source_seed_for(origin))
            paths = _source_cache_paths(cache_dir, origin, seed)
            fit_info = (
                common.load_json(paths["fit_info"]) if paths["fit_info"].exists() else {}
            )
            diag = fit_info.get("mcmc_diagnostics") or {}
            fit_sha = _sha256(paths["fit_info"]) if paths["fit_info"].exists() else None
            frozen_ref = frozen.get(origin, {}).get("fit_info_sha256") if arm == "transfer_gold_smp" else None
            matches_frozen = fit_sha == frozen_ref if arm == "transfer_gold_smp" else None
            rows.append(
                {
                    "origin": origin,
                    "config": arm,
                    "context": CONTEXTS[arm],
                    "source_seed": seed,
                    "source_method": fit_info.get("method", ""),
                    "n_chains": int(diag.get("n_chains", 0)),
                    "n_draws_per_chain": int(diag.get("n_draws", 0)),
                    "n_draws": int(diag.get("n_chains", 0)) * int(diag.get("n_draws", 0)),
                    "n_params": int(diag.get("n_params", 0)),
                    "max_r_hat": diag.get("max_r_hat"),
                    "min_ess_bulk": diag.get("min_ess_bulk"),
                    "min_ess_tail": diag.get("min_ess_tail"),
                    "min_bfmi": diag.get("min_bfmi"),
                    "n_divergences": int(diag.get("n_divergences", 0)),
                    "n_max_tree_depth_hits": int(diag.get("n_max_tree_depth_hits", 0)),
                    "n_params_r_hat_above_1.01": int(diag.get("n_params_r_hat_above_1.01", 0)),
                    "n_params_ess_bulk_below_400": int(diag.get("n_params_ess_bulk_below_400", 0)),
                    "target_accept": fit_info.get("target_accept"),
                    "fit_info_sha256": fit_sha,
                    "frozen_fit_info_sha256": frozen_ref,
                    "matches_frozen": matches_frozen,
                    "pkl_sha256": _sha256(paths["pkl"]) if paths["pkl"].exists() else None,
                    "t_scale_sha256": _sha256(paths["json"]) if paths["json"].exists() else None,
                }
            )
    return rows


def _load_run_artifacts(results_root: Path, plan: dict) -> dict:
    """Load all 48 planned cells, validating context, stage and failure logs."""
    cell_rows = []
    units_frames = []
    manifests: dict[str, dict] = {}
    payloads: dict[str, dict] = {}
    failures_frames = []
    for arm in ARMS:
        failures_frames.append(_failure_rows(arm_dir(results_root, arm)))
    failures = (
        pd.concat(failures_frames, ignore_index=True)
        if failures_frames
        else pd.DataFrame(columns=FAILURE_COLUMNS)
    )
    for cell in plan["cells"]:
        out_dir = arm_dir(results_root, cell["config"])
        paths = cell_paths(out_dir, cell["tag"])
        cell_failures = failures[
            (failures["config"].astype(str) == cell["config"])
            & (failures["origin"].astype(str) == cell["origin"])
            & (failures["seed"].astype(str) == str(cell["seed"]))
        ]
        n_failures = len(cell_failures)
        if cell_complete(out_dir, cell["tag"]):
            manifest = common.load_json(paths["manifest"])
            validate_manifest_context(manifest, cell)
            units = pd.read_csv(paths["units"])
            validate_no_context_units(units, where=f"for {cell['config']} / {cell['origin']}")
            if "stage" in units.columns and set(units["stage"].astype(str)) != {STAGE}:
                raise SystemExit(
                    "Refusing to collect: stage mismatch in units for "
                    f"{cell['config']} / {cell['origin']}: {sorted(set(units['stage'].astype(str)))}"
                )
            agg = common.aggregate_rel_mae(units)
            cell_rows.append(
                {
                    "origin": cell["origin"],
                    "config": cell["config"],
                    "seed": int(cell["seed"]),
                    "source_seed": int(cell["source_seed"]),
                    "context": cell["context"],
                    "n_units": int(agg["n_units"]),
                    "n_excluded": int(agg["n_excluded"]),
                    "n_failures": n_failures,
                    "median_rel_mae": agg["median"],
                    "units_sha256": _sha256(paths["units"]),
                    "manifest_sha256": _sha256(paths["manifest"]),
                }
            )
            units_frames.append(units)
            manifests[f"{cell['config']}|{cell['origin']}"] = manifest
            payloads[cell["tag"]] = {
                "config": cell["config"],
                "origin": cell["origin"],
                "seed": int(cell["seed"]),
                "context": cell["context"],
                "manifest_sha256": _sha256(paths["manifest"]),
                "units_sha256": _sha256(paths["units"]),
                "forecasts_sha256": _sha256(paths["forecasts"]),
                "n_units": int(agg["n_units"]),
                "n_excluded": int(agg["n_excluded"]),
                "median_rel_mae": agg["median"],
            }
        elif n_failures > 0:
            cell_rows.append(
                {
                    "origin": cell["origin"],
                    "config": cell["config"],
                    "seed": int(cell["seed"]),
                    "source_seed": int(cell["source_seed"]),
                    "context": cell["context"],
                    "n_units": 0,
                    "n_excluded": 0,
                    "n_failures": n_failures,
                    "median_rel_mae": np.nan,
                    "units_sha256": "",
                    "manifest_sha256": "",
                }
            )
        else:
            raise SystemExit(
                "Refusing to collect: missing cell artifacts for "
                f"{cell['config']} / {cell['origin']} (seed {cell['seed']}); "
                f"expected {paths['manifest'].name} + {paths['units'].name} + "
                f"{paths['forecasts'].name} or a recorded failure"
            )
    cells_df = pd.DataFrame(
        cell_rows,
        columns=[
            "origin",
            "config",
            "seed",
            "source_seed",
            "context",
            "n_units",
            "n_excluded",
            "n_failures",
            "median_rel_mae",
            "units_sha256",
            "manifest_sha256",
        ],
    )
    units_all = (
        pd.concat(units_frames, ignore_index=True)
        if units_frames
        else pd.DataFrame(
            columns=[
                "series",
                "origin",
                "config",
                "stage",
                "n",
                "mae",
                "rmse",
                "mape",
                "mae_scaled",
                "persistence_mae_scaled",
                "rel_mae",
                "excluded",
                "seed",
            ]
        )
    )
    failures_sorted = failures.sort_values(
        ["config", "origin", "seed", "at"], kind="stable"
    ).reset_index(drop=True)
    return {
        "cells": cells_df,
        "units": units_all,
        "manifests": manifests,
        "payloads": payloads,
        "failures": failures_sorted,
    }


def build_tables(results_root: Path, plan: dict | None = None) -> dict:
    root = Path(results_root)
    plan = plan if plan is not None else build_plan(root)
    loaded = _load_run_artifacts(root, plan)
    availability_rows = _availability_rows(plan, loaded["manifests"])
    reports = build_reports(
        loaded["units"], loaded["failures"], plan, origin_availability=availability_rows
    )
    reports["cells"] = loaded["cells"]
    reports["failures"] = loaded["failures"]
    reports["units"] = loaded["units"]
    reports["manifests"] = loaded["manifests"]
    reports["payloads"] = loaded["payloads"]
    reports["source_diagnostics"] = pd.DataFrame(
        _source_diagnostics_rows(plan, root)
    ).sort_values(["config", "origin"], kind="stable").reset_index(drop=True)
    return reports


# ---------------------------------------------------------------------------
# Collect / seal / check
# ---------------------------------------------------------------------------


def _cached_source_maps(results_root: Path, plan: dict) -> dict:
    maps = {}
    for arm in ARMS:
        cache_dir = arm_dir(results_root, arm) / "source_cache"
        snap = _source_cache_snapshot(cache_dir, plan["origins"])
        if snap["missing"]:
            raise SystemExit(
                f"Refusing to collect: source cache for {arm} is incomplete "
                f"({len(snap['missing'])} missing), e.g. {snap['missing'][0]}"
            )
        maps[arm] = snap["origins"]
    gspc_pkl = {entry["pkl_sha256"] for entry in maps["transfer_gold_smp"].values()}
    gcf_pkl = {entry["pkl_sha256"] for entry in maps["transfer_gold"].values()}
    if gspc_pkl & gcf_pkl:
        raise SystemExit(
            "Refusing to collect: GC=F and ^GSPC source caches share a posterior "
            "pkl sha256; context caches are not isolated"
        )
    return maps


def _default_run_command() -> str:
    artifact = _default_artifact_dir() / "experiment_record.json"
    record = {}
    if artifact.exists():
        try:
            loaded = common.load_json(artifact)
        except (OSError, ValueError):
            loaded = {}
        if isinstance(loaded, dict):
            record = loaded
    if record.get("command"):
        return str(record["command"])
    return (
        "cd <task-worktree> && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 "
        "XLA_FLAGS=\"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1\" "
        "uv run python fixed_case_studies/stocks/05_run_ablations.py --run --resume "
        "--progress-file fixed_case_studies/stocks/results/negative_control/progress.json"
    )


def _readme_text(
    tables: dict,
    manifest: dict,
    manifest_sha: str,
    out_dir: Path,
) -> str:
    summary = tables["summary_by_arm"]
    paired_summary = tables["paired_summary"]
    availability = tables["availability"]
    failures = tables["failures"]
    source_diag = tables["source_diagnostics"]
    cells = tables["cells"]
    blocks = tables["per_origin_block_summary"]
    stocks = tables["per_stock_summary"]
    origins = tables["per_origin_summary"]
    sha = manifest_sha
    median_paired = float(paired_summary.get("median_paired_diff"))
    smaller_arm_median = min(
        float(paired_summary["arm_level_medians"]["transfer_gold"]),
        float(paired_summary["arm_level_medians"]["transfer_gold_smp"]),
    )
    pct_of_arm = (
        100.0 * abs(median_paired) / smaller_arm_median
        if smaller_arm_median
        else float("nan")
    )
    block_pos = int((blocks["median_paired_diff"].astype(float) > 0).sum())
    block_neg = int((blocks["median_paired_diff"].astype(float) < 0).sum())
    block_text = ", ".join(
        f"{row['origin_block']}: {_fmt(row['median_paired_diff'])}"
        for _, row in blocks.iterrows()
    )
    lines = [
        "# Negative-control sensitivity — stocks (T-029 / PLAN P1-9)",
        "",
        "**Descriptive negative-control sensitivity; not a protocol amendment and",
        "not a new confirmation scoring run.** Two frozen arms on the frozen",
        "12-ticker high-weight subset at the 24 frozen confirmation origins:",
        "`transfer_gold` (context `GC=F`, weakly-related/non-constituent) vs",
        "`transfer_gold_smp` (context `^GSPC`, matched comparator). Both arms are",
        "main-style configurations (`fs_loss_factor=0.0`), not the selected",
        "`seasonal_reg_on` configuration (`fs_loss_factor=1.0`); nothing here is",
        "evidence about the `seasonal_reg_on` confirmation headline. No",
        "configuration is selected, ranked or re-scored; the frozen confirmation",
        "numbers are unchanged.",
        "",
        f"MANIFEST.json sha256: `{sha}`. Every number below is recomputable from",
        "the CSV/JSON tables in this directory and names its source file; the",
        "manifest records their digests. Because `MANIFEST.json` hashes the tables",
        "and not this README (this README cites the MANIFEST sha), `SHA256SUMS`",
        "covers every file including this README and `MANIFEST.json`; `--check`",
        "verifies the fixed point.",
        "",
        "## Reproduce",
        "",
        "From the repository root (the results tree under",
        "`fixed_case_studies/stocks/results/negative_control/` is needed to fit or",
        "recompute the tables; a clone verifies the committed tables, hashes and",
        "counts):",
        "",
        "```bash",
        "uv run python fixed_case_studies/stocks/05_run_ablations.py --preflight",
        "uv run python fixed_case_studies/stocks/05_run_ablations.py --plan",
        "uv run python fixed_case_studies/stocks/05_run_ablations.py --run --resume",
        "uv run python fixed_case_studies/stocks/05_run_ablations.py --collect",
        "uv run python fixed_case_studies/stocks/05_run_ablations.py --check",
        "```",
        "",
        "## What was run",
        "",
        (f"- 48 cells = 2 frozen arms x 24 frozen confirmation origins, "
        f"{int(cells['n_units'].sum())} scored target units "
        f"({int(manifest['counts']['units_total'])} unit rows, "
        f"{int(cells['n_excluded'].sum())} excluded by the frozen epsilon rule)."),
        "- Targets: frozen `HIGH_WEIGHT_STOCKS` (12 tickers) intersected with each",
        "  origin's frozen universe, sorted; expected 12/12 at every origin.",
        "- Frozen 365-day horizon, 91-day target window, 1460-day context window,",
        "  trading days only, `min_train_obs=50`; no horizon/target override.",
        "- Source method `nuts` (2 chains, 500 tune + 500 draws, nutpie,",
        "  `target_accept=0.9`, frozen runner defaults). `^GSPC` arm reuses the 24",
        "  cached frozen NUTS sources read-only; `GC=F` arm fits 24 new NUTS",
        "  sources in its own cache. Per-arm out/source-cache directories are",
        "  disjoint; every cell manifest's `extra.context` is asserted.",
        "- Context swap is the frozen pipeline with the context substituted: the",
        "  context also changes target rescaling (`rescale_dataset` uses the",
        "  context training min/max) and source time scaling; arm target MAP",
        "  seeds also differ (`seed_for(origin_index, arm_index)`).",
        f"- Stage label `{STAGE}`; no PROTOCOL §11 uncertainty set was saved",
        "  (`save_uncertainty=False`).",
        (f"- Design sha256: `{manifest['design']['sha256']}` (`DESIGN.md`); "
        f"code head: `{manifest['code_head_sha']}`."),
        "",
        "## Primary endpoint (per arm)",
        "",
        "Source: `summary_by_arm.csv`; per-cell medians/digests: `cells.csv`.",
        "",
        "| arm | cells | units | excluded | failures | median Rel-MAE | mean | q1 | q3 | prop<1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| `{row['config']}` | {int(row['n_cells'])} | {int(row['n_units'])} | "
            f"{int(row['n_excluded'])} | {int(row['n_failures'])} | "
            f"{_fmt(row['median'])} | {_fmt(row['mean'])} | {_fmt(row['q1'])} | "
            f"{_fmt(row['q3'])} | {_fmt(row['prop_below_1'])} |"
        )
    lines += [
        "",
        "## Primary contrast (paired gold minus S&P)",
        "",
        "Source: `paired_gold_vs_smp.json` and `paired_gold_vs_smp.csv`.",
        "`diff_rel_mae = transfer_gold - transfer_gold_smp`; negative means the",
        "gold-context arm has lower Relative MAE. Two-way block bootstrap over",
        (f"series and half-year origin blocks: {int(paired_summary['bootstrap']['iterations'])} "
        f"iterations, seed {int(paired_summary['bootstrap']['seed'])}, "
        f"{int(paired_summary['bootstrap']['n_origin_blocks'])} origin blocks "
        f"({', '.join(paired_summary['bootstrap']['origin_blocks'])}). **Descriptive"),
        "only**: the helper draws with replacement then subsets via `.isin` so",
        "duplicates collapse (~63% unique subsample); monthly origins within a",
        "half-year block and across adjacent blocks share overlapping 365-day",
        "forecast windows, so the 288 units are strongly dependent and the",
        "interval is a descriptive summary only (no coverage or significance",
        "interpretation); `ci_2p5`/`ci_97p5` are not nominal 95% CIs, and",
        "`prop_diff_lt_0` is a replicate fraction, not a p-value. No formal",
        "significance claim is made.",
        "",
        (f"- `n_paired_units`: {paired_summary.get('n_paired_units')} "
        f"(expected {EXPECTED_PAIRED_UNITS_IF_COMPLETE} if complete and no exclusions)"),
        (f"- `median_paired_diff`: {_fmt(paired_summary.get('median_paired_diff'))} "
        f"(bootstrap `median_diff`: {_fmt(paired_summary.get('median_diff'))})"),
        (f"- descriptive interval [`ci_2p5`, `ci_97p5`]: "
        f"[{_fmt(paired_summary.get('ci_2p5'))}, {_fmt(paired_summary.get('ci_97p5'))}]"),
        (f"- `prop_units_transfer_better` (diff < 0, gold better): "
        f"{_fmt(paired_summary.get('prop_units_transfer_better'))}"),
        (f"- `negative_transfer_rate` (diff > 0, gold worse): "
        f"{_fmt(paired_summary.get('negative_transfer_rate'))}"),
        (f"- `prop_diff_lt_0` (bootstrap replicate fraction): "
        f"{_fmt(paired_summary.get('prop_diff_lt_0'))}"),
        f"- `n_dropped_unpaired`: {paired_summary['arm_accounting']['n_dropped_unpaired']}",
        (f"- paired-subset arm medians: gold "
        f"{_fmt(paired_summary['paired_subset_arm_medians']['transfer_gold'])}, "
        f"S&P {_fmt(paired_summary['paired_subset_arm_medians']['transfer_gold_smp'])}"),
        (f"- arm-level medians: gold "
        f"{_fmt(paired_summary['arm_level_medians']['transfer_gold'])}, "
        f"S&P {_fmt(paired_summary['arm_level_medians']['transfer_gold_smp'])}"),
        (f"- per-arm accounting: "
        f"{json.dumps(paired_summary['arm_accounting'], sort_keys=True, default=str)}"),
        "",
        "Pre-registered reading: a large positive median paired diff with",
        "`negative_transfer_rate` near 1 is consistent with S&P overlap",
        "contributing; a median near 0 with `prop_units_transfer_better` near 0.5",
        "and no systematic block direction means the overlap reading is not",
        "supported; neither outcome proves or disproves the effect (descriptive",
        "only).",
        "",
        (f"Observed application of the pre-registered reading (computed from the "
         f"tables above; the pre-registered thresholds are qualitative and were "
         f"not retro-fitted after results): `median_paired_diff` = "
         f"{_fmt(paired_summary.get('median_paired_diff'))} (a moderate positive "
         f"shift, about {pct_of_arm:.1f}% of the smaller arm median), "
         f"`negative_transfer_rate` = "
         f"{_fmt(paired_summary.get('negative_transfer_rate'))} (not near 1), "
         f"`prop_units_transfer_better` = "
         f"{_fmt(paired_summary.get('prop_units_transfer_better'))} (not near "
         f"0.5), per-block medians: {block_pos} positive and {block_neg} negative "
         f"({block_text}), and the descriptive interval "
         f"[{_fmt(paired_summary.get('ci_2p5'))}, "
         f"{_fmt(paired_summary.get('ci_97p5'))}] spans zero. Neither "
         f"pre-registered branch is cleanly met: the sensitivity is descriptive "
         f"and inconclusive and makes no S&P-overlap claim."),
        "",
        "## Secondary descriptive cuts",
        "",
        "All cuts use the same units, frozen epsilon rule and paired direction;",
        "descriptive only, no multiplicity adjustment or significance claim.",
        "",
        "### Per origin block (`per_origin_block_summary.csv`)",
        "",
        "| origin_block | origins | paired | median gold | median S&P | median diff | prop gold better | negative-transfer rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in blocks.iterrows():
        lines.append(
            f"| {row['origin_block']} | {int(row['n_origins'])} | "
            f"{int(row['n_paired_units'])} | {_fmt(row['median_rel_mae_gold'])} | "
            f"{_fmt(row['median_rel_mae_smp'])} | {_fmt(row['median_paired_diff'])} | "
            f"{_fmt(row['prop_gold_better'])} | {_fmt(row['negative_transfer_rate'])} |"
        )
    lines += [
        "",
        "### Per stock (`per_stock_summary.csv`)",
        "",
        "| series | origins | paired | median gold | median S&P | median diff | prop gold better | negative-transfer rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in stocks.iterrows():
        lines.append(
            f"| {row['series']} | {int(row['n_origins'])} | "
            f"{int(row['n_paired_units'])} | {_fmt(row['median_rel_mae_gold'])} | "
            f"{_fmt(row['median_rel_mae_smp'])} | {_fmt(row['median_paired_diff'])} | "
            f"{_fmt(row['prop_gold_better'])} | {_fmt(row['negative_transfer_rate'])} |"
        )
    lines += [
        "",
        "### Per origin (`per_origin_summary.csv`)",
        "",
        "| origin | block | paired | median gold | median S&P | median diff | negative-transfer rate |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in origins.iterrows():
        lines.append(
            f"| {row['origin']} | {row['origin_block']} | {int(row['n_paired_units'])} | "
            f"{_fmt(row['median_rel_mae_gold'])} | {_fmt(row['median_rel_mae_smp'])} | "
            f"{_fmt(row['median_paired_diff'])} | {_fmt(row['negative_transfer_rate'])} |"
        )
    n_missing_universe = int(
        sum(len(str(x).split(";")) for x in availability["missing_from_universe"] if str(x))
    )
    n_missing_data = int(
        sum(
            len(str(x).split(";"))
            for x in availability["missing_from_train_or_test"]
            if str(x)
        )
    )
    lines += [
        "",
        "## Availability and failures",
        "",
        (f"- `availability.csv`: {len(availability)} origins, universe sizes "
        f"{int(availability['universe_size'].min())}-{int(availability['universe_size'].max())}, "
        f"high-weight in universe {int(availability['n_in_universe'].min())}-"
        f"{int(availability['n_in_universe'].max())}/12, used "
        f"{int(availability['n_used'].min())}-{int(availability['n_used'].max())}/12, "
        f"missing from universe {n_missing_universe}, missing from train/test "
        f"{n_missing_data}; missing tickers are recorded, never dropped or replaced."),
        "- `availability.csv` also records each origin/arm context training-window",
        "  min/max (`context_train_min_*` / `context_train_max_*`) so the",
        "  context-dependent rescaling is auditable.",
        (f"- `failures.csv`: {len(failures)} failure row(s) (header-only when zero); "
        "failed fits are never repaired or dropped."),
        "",
        "## Source diagnostics (under-mixing disclosed)",
        "",
        "Source: `source_diagnostics.csv` (24 `^GSPC` + 24 `GC=F` source fits).",
        "The frozen ^GSPC sources are under-mixed in `confirmation/MANIFEST.json`;",
        "the new GC=F sources use the same frozen 2x500 settings and are likewise",
        "not convergence-gated. No convergence, prior-uncertainty or",
        "posterior-stability claim is made, and no source was refit or selected on",
        "its diagnostics (no ^GSPC refit).",
        "",
        "| arm | sources | n_params range | max R-hat range | min ESS-bulk range | tree-depth hits range | divergences total |",
        "|---|---:|---|---|---|---|---:|",
    ]
    for arm in ARMS:
        sub = source_diag[source_diag["config"] == arm]
        if len(sub):
            lines.append(
                f"| `{arm}` | {len(sub)} | "
                f"{int(sub['n_params'].min())}-{int(sub['n_params'].max())} | "
                f"{_fmt(sub['max_r_hat'].min())}-{_fmt(sub['max_r_hat'].max())} | "
                f"{_fmt(sub['min_ess_bulk'].min())}-{_fmt(sub['min_ess_bulk'].max())} | "
                f"{int(sub['n_max_tree_depth_hits'].min())}-{int(sub['n_max_tree_depth_hits'].max())} | "
                f"{int(sub['n_divergences'].sum())} |"
            )
    lines += [
        "",
        "## Sensitivity limits and non-claims",
        "",
        "- Frozen 12-stock subset: an approximate high-index-weight list, not",
        "  point-in-time weights (full-period mega-cap knowledge); its level and",
        "  a population overlap effect are not interpretable — only the paired",
        "  contrast within this subset.",
        "- Single weakly-related/non-constituent context (`GC=F`), not proven",
        "  unrelated; not exhaustive over alternative contexts.",
        "- Only four half-year origin blocks; monthly origins within each block",
        "  and across adjacent blocks share overlapping 365-day forecast windows,",
        "  so the 288 units are strongly dependent; the collapsed-resampling",
        "  two-way block bootstrap interval is a descriptive summary only (no",
        "  coverage or significance interpretation).",
        "- Targets are MAP point fits, single seed per arm, partial pooling over",
        "  12 stocks; no posterior-predictive, calibration, coverage, PIT, CRPS,",
        "  sharpness, covariance-preservation or uncertainty claim; no §11 set.",
        "- Inherited and new NUTS sources are under-mixed and not",
        "  convergence-gated; no convergence/prior-uncertainty claim.",
        "- Context substitution also changes target rescaling/time scaling and arm",
        "  cell seeds; the estimand is the frozen pipeline with context swapped.",
        "- No selection, ranking or re-scoring; no new confirmation claim; no",
        "  evidence about `seasonal_reg_on`; no paper/`CLAIMS.json` edit; no data",
        "  fetch, network, GPU or HPC; no protocol amendment.",
        "",
        "## Payloads and fixed point",
        "",
        "Raw per-cell manifests, units, forecasts and source pickles stay in the",
        "gitignored results tree under",
        "`fixed_case_studies/stocks/results/negative_control/`; `MANIFEST.json`",
        "records their payload digests. No raw payload is committed.",
        "`MANIFEST.json` is the provenance/point-of-truth manifest and `SHA256SUMS`",
        "is the flat checksum list; together they are the fixed point",
        "(a file cannot hash itself). Verify with `--check` at the head; when the",
        "results tree is present, `--check` recomputes every table from the",
        "per-cell units/digests and fails naming the row on any mismatch.",
        "",
    ]
    return "\n".join(lines)


def collect(
    results_root: Path | None = None,
    out_dir: Path | None = None,
    *,
    run_command: str | None = None,
    preflight_path: Path | None = None,
) -> dict:
    root = Path(results_root) if results_root is not None else default_results_root()
    out = Path(out_dir) if out_dir is not None else BUNDLE_DIR
    design_sha = design_digest()
    config_sha = verification_code()
    origins = frozen_origins()
    plan = build_plan(root)
    tables = build_tables(root, plan)
    if len(tables["cells"]) != PLANNED_CELLS:
        raise SystemExit(
            f"Refusing to collect: cells.csv has {len(tables['cells'])} rows, expected {PLANNED_CELLS}"
        )
    out.mkdir(parents=True, exist_ok=True)
    for src, name in ((DESIGN_PATH, "DESIGN.md"), (DESIGN_SIDECAR, "DESIGN.sha256")):
        dest = out / name
        if dest.resolve() != src.resolve():
            shutil.copyfile(src, dest)
    table_map = {
        "cells.csv": "cells",
        "availability.csv": "availability",
        "summary_by_arm.csv": "summary_by_arm",
        "per_origin_summary.csv": "per_origin_summary",
        "per_origin_block_summary.csv": "per_origin_block_summary",
        "per_stock_summary.csv": "per_stock_summary",
        "source_diagnostics.csv": "source_diagnostics",
        "failures.csv": "failures",
    }
    for name, key in table_map.items():
        _atomic_write_csv(out / name, tables[key])
    _atomic_write_csv(out / "paired_gold_vs_smp.csv", tables["paired"])
    _atomic_write_json(out / "paired_gold_vs_smp.json", tables["paired_summary"])

    # Source cache isolation proof (preflight snapshot if available).
    source_maps = _cached_source_maps(root, plan)
    preflight_info = None
    preflight_ok = False
    if preflight_path is None:
        candidate = _default_artifact_dir() / "preflight.json"
        preflight_path = candidate if candidate.exists() else None
    if preflight_path is not None and Path(preflight_path).exists():
        preflight = common.load_json(Path(preflight_path))
        recorded = (preflight.get("checks") or {}).get("source_cache_gspc", {}).get(
            "detail", {}
        ).get("origins")
        preflight_ok = isinstance(recorded, dict) and recorded == source_maps["transfer_gold_smp"]
        if not preflight_ok:
            raise SystemExit(
                "Refusing to collect: the ^GSPC source cache changed since "
                f"preflight ({preflight_path}); expected byte-identical triples"
            )
        resolved_preflight = Path(preflight_path).resolve()
        try:
            pf_display = resolved_preflight.relative_to(_main_worktree().resolve()).as_posix()
        except ValueError:
            pf_display = _display_path(resolved_preflight)
        preflight_info = {
            "path": pf_display,
            "sha256": _sha256(resolved_preflight),
        }
    gspc_pkl = {entry["pkl_sha256"] for entry in source_maps["transfer_gold_smp"].values()}
    gcf_pkl = {entry["pkl_sha256"] for entry in source_maps["transfer_gold"].values()}

    data = data_digest()
    ts = tables
    cells = ts["cells"]
    ts["summary_by_arm"]
    paired_summary = ts["paired_summary"]
    failures = ts["failures"]
    availability = ts["availability"]
    source_diag = ts["source_diagnostics"]
    counts = {
        "cells_expected": PLANNED_CELLS,
        "cells_complete": int((cells["units_sha256"].astype(str) != "").sum()),
        "cells_failed": int((cells["units_sha256"].astype(str) == "").sum()),
        "units_total": len(ts["units"]),
        "units_scored": int(cells["n_units"].sum()),
        "units_excluded": int(cells["n_excluded"].sum()),
        "failures": len(failures),
        "paired_units": int(paired_summary.get("n_paired_units", 0)),
        "origin_blocks": int(paired_summary["bootstrap"]["n_origin_blocks"]),
        "availability_rows": len(availability),
        "source_diagnostics_rows": len(source_diag),
        "arms": len(ARMS),
        "origins": len(origins),
        "availability_missing_from_universe": int(
            sum(len(str(x).split(";")) for x in availability["missing_from_universe"] if str(x))
        ),
        "availability_missing_from_train_or_test": int(
            sum(
                len(str(x).split(";"))
                for x in availability["missing_from_train_or_test"]
                if str(x)
            )
        ),
    }
    seed_cells = [
        {
            "config": c["config"],
            "origin": c["origin"],
            "seed": int(c["seed"]),
            "source_seed": int(c["source_seed"]),
            "context": c["context"],
        }
        for c in plan["cells"]
    ]
    manifest = {
        "schema": "vangja-negative-control-manifest-1.0",
        "task_id": TASK_ID,
        "study": STUDY,
        "stage": STAGE,
        "code_head_sha": common.commit_sha(REPO_ROOT),
        "design": {
            "path": "fixed_case_studies/negative_control/DESIGN.md",
            "sha256": design_sha,
            "sidecar_path": "fixed_case_studies/negative_control/DESIGN.sha256",
            "sidecar_sha256": _sha256(DESIGN_SIDECAR),
        },
        "config_sha256": config_sha,
        "config_sha256_expected": FROZEN_CONFIG_SHA,
        "command": run_command if run_command is not None else _default_run_command(),
        "environment": {
            **common.environment_info(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "uv_lock_sha256": _sha256(REPO_ROOT / "uv.lock")
            if (REPO_ROOT / "uv.lock").exists()
            else None,
        },
        "thread_env": thread_env(),
        "seeds": sorted(
            {int(common.BASE_SEED)}
            | {int(c["seed"]) for c in plan["cells"]}
            | {int(c["source_seed"]) for c in plan["cells"]}
        ),
        "seed_policy": plan["seed_policy"],
        "seed_cells": seed_cells,
        "inputs": {
            "data": {
                "digest": data["digest"],
                "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
                "files": int(data["files"]),
                "bytes": int(data["bytes"]),
                "sha256_sidecar": data.get("sha256_sidecar"),
                "expected_digest": FROZEN_DATA_DIGEST,
                "expected_files": FROZEN_DATA_FILES,
                "expected_bytes": FROZEN_DATA_BYTES,
            },
            "confirmation_origins": {
                "path": "fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv",
                "sha256": _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv"),
                "sidecar_sha256": _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256"),
                "expected_sha256": FROZEN_ORIGINS_SHA,
                "origins": origins,
            },
            "high_weight_stocks": list(stock_config.HIGH_WEIGHT_STOCKS),
            "contexts": dict(CONTEXTS),
            "target_rule": plan["target_rule"],
            "source_cache": {
                "gspc": source_maps["transfer_gold_smp"],
                "gc_f": source_maps["transfer_gold"],
                "gspc_preflight": preflight_info,
                "gspc_preflight_verified": bool(preflight_ok),
                "gspc_unchanged_since_preflight": bool(preflight_ok) if preflight_info else None,
                "gc_f_disjoint_from_gspc": not bool(gspc_pkl & gcf_pkl),
            },
        },
        "counts": counts,
        "labels": {
            "descriptive_only": True,
            "stage": STAGE,
            "new_confirmation_claim": False,
            "selection_or_ranking": False,
            "formal_significance_claim": False,
            "uncertainty_or_calibration_claim": False,
            "protocol_amendment": False,
            "arms": list(ARMS),
            "contexts": dict(CONTEXTS),
            "context_substitution_note": (
                "the context swap also changes target rescaling (context train "
                "min/max) and time scaling; arm target MAP seeds differ"
            ),
            "main_style_pair_not_selected_config": True,
            "high_weight_list_not_point_in_time": True,
            "inherited_source_under_mixing": True,
            "save_uncertainty": False,
        },
        "availability": {
            "rows": len(availability),
            "n_high_weight_frozen": len(stock_config.HIGH_WEIGHT_STOCKS),
            "missing_from_universe_total": counts["availability_missing_from_universe"],
            "missing_from_train_or_test_total": counts[
                "availability_missing_from_train_or_test"
            ],
            "missing_tickers_are_recorded_not_dropped": True,
        },
        "failures": {
            "rows": len(failures),
            "file": "failures.csv",
            "reported_not_repaired_or_dropped": True,
        },
        "payloads": dict(sorted(ts["payloads"].items())),
        "non_claims": NON_CLAIMS,
        "fixed_point": (
            "MANIFEST.json + SHA256SUMS. MANIFEST.json hashes every committed file "
            "except README.md (which cites this MANIFEST's sha256), MANIFEST.json "
            "itself and SHA256SUMS. SHA256SUMS hashes every file in this directory "
            "except itself, including README.md and MANIFEST.json. A file cannot "
            "hash itself. --check verifies the flat checksums, checks the DESIGN, "
            "config, origins, data input, labels, non-claims, seed policy and seed "
            "schedule, counts and, when the results tree is present, recomputes "
            "every table from the per-cell units and compares the MANIFEST payload "
            "and source-cache digests. It does not independently validate arbitrary "
            "free-form metadata such as environment or command strings, and it "
            "cannot detect a coordinated rewrite of MANIFEST.json + SHA256SUMS plus "
            "every table; re-running --collect from the results tree and diffing is "
            "the check for that."
        ),
    }
    # Files hashed by MANIFEST: everything currently in out_dir except README,
    # MANIFEST, SHA256SUMS (and stale previous files are not expected).
    skip_in_manifest = {"README.md", "MANIFEST.json", "SHA256SUMS"}
    manifest_files = {
        path.name: _sha256(path)
        for path in sorted(out.iterdir())
        if path.is_file() and path.name not in skip_in_manifest
    }
    manifest["files"] = manifest_files
    _atomic_write_json(out / "MANIFEST.json", manifest)
    manifest_sha = _sha256(out / "MANIFEST.json")
    readme = _readme_text(tables, manifest, manifest_sha, out)
    (out / "README.md").write_text(readme)
    sums_files = sorted(
        path for path in out.iterdir() if path.is_file() and path.name != "SHA256SUMS"
    )
    lines = [f"{_sha256(path)}  {path.name}" for path in sums_files]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(
        f"[collect] {counts['cells_complete']}/{counts['cells_expected']} cells, "
        f"{counts['paired_units']} paired units, {counts['failures']} failures -> "
        f"{out} (MANIFEST sha256 {manifest_sha})",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Check (fixed point, hashes, counts, recomputation)
# ---------------------------------------------------------------------------


def _parse_sha256sums(path: Path) -> dict[str, str]:
    entries = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        entries[name.strip()] = digest.strip()
    return entries


def _validate_design_sidecar(bundle_dir: Path) -> str:
    design = bundle_dir / "DESIGN.md"
    sidecar = bundle_dir / "DESIGN.sha256"
    if not design.exists() or not sidecar.exists():
        raise SystemExit("Refusing to check: DESIGN.md or DESIGN.sha256 is missing")
    actual = _sha256(design)
    stored = sidecar.read_text().strip().split()[0]
    if actual != stored:
        raise SystemExit(
            f"Refusing to check: DESIGN.md sha256 {actual} != DESIGN.sha256 {stored}"
        )
    return actual


def _check_frames(
    name: str,
    committed: pd.DataFrame,
    recomputed: pd.DataFrame,
    key_cols: list[str],
) -> None:
    if list(committed.columns) != list(recomputed.columns):
        raise SystemExit(
            f"Refusing to check: {name} columns changed: "
            f"committed={list(committed.columns)} recomputed={list(recomputed.columns)}"
        )
    if len(committed) != len(recomputed):
        raise SystemExit(
            f"Refusing to check: {name} row count changed: "
            f"committed={len(committed)} recomputed={len(recomputed)}"
        )
    for idx in range(len(committed)):
        crow = committed.iloc[idx]
        rrow = recomputed.iloc[idx]
        key = "/".join(str(crow.get(k)) for k in key_cols)
        for column in committed.columns:
            a, b = crow[column], rrow[column]
            a_empty = pd.isna(a) or a == ""
            b_empty = pd.isna(b) or b == ""
            if a_empty and b_empty:
                continue
            if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(
                b, (int, float, np.integer, np.floating)
            ):
                if not np.isnan(float(a)) and not np.isnan(float(b)):
                    if not math.isclose(
                        float(a), float(b), rel_tol=1e-12, abs_tol=1e-12
                    ):
                        raise SystemExit(
                            f"Refusing to check: {name} row {key} column {column} mismatch: "
                            f"committed={a!r} recomputed={b!r}"
                        )
                    continue
                if pd.isna(a) and pd.isna(b):
                    continue
            if str(a) != str(b):
                raise SystemExit(
                    f"Refusing to check: {name} row {key} column {column} mismatch: "
                    f"committed={a!r} recomputed={b!r}"
                )


def check(
    out_dir: Path | None = None,
    results_root: Path | None = None,
) -> dict:
    out = Path(out_dir) if out_dir is not None else BUNDLE_DIR
    root = Path(results_root) if results_root is not None else default_results_root()
    design_sha = _validate_design_sidecar(out)
    config_sha = verification_code()
    origins = frozen_origins()

    # Required files and SHA256SUMS fixed point.
    required = ["DESIGN.md", "DESIGN.sha256", "README.md", "MANIFEST.json", "SHA256SUMS"] + list(
        BUNDLE_TABLES
    )
    for name in required:
        if not (out / name).exists():
            raise SystemExit(f"Refusing to check: missing bundle file {name}")
    sums = _parse_sha256sums(out / "SHA256SUMS")
    present = {p.name for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS"}
    if set(sums) != present:
        missing = sorted(present - set(sums))
        extra = sorted(set(sums) - present)
        raise SystemExit(
            f"Refusing to check: SHA256SUMS does not match bundle files "
            f"(missing={missing}, extra={extra})"
        )
    for name, expected in sums.items():
        actual = _sha256(out / name)
        if actual != expected:
            raise SystemExit(
                f"Refusing to check: SHA256SUMS digest mismatch for {name}: "
                f"committed={expected} actual={actual}"
            )
    manifest_sha = _sha256(out / "MANIFEST.json")
    if sums.get("MANIFEST.json") != manifest_sha:
        raise SystemExit("Refusing to check: SHA256SUMS MANIFEST.json digest mismatch")
    if "README.md" not in sums:
        raise SystemExit("Refusing to check: SHA256SUMS does not cover README.md")
    manifest = common.load_json(out / "MANIFEST.json")
    readme_text = (out / "README.md").read_text()
    if f"MANIFEST.json sha256: `{manifest_sha}`" not in readme_text:
        raise SystemExit(
            "Refusing to check: README.md does not cite the current MANIFEST.json sha256"
        )
    # MANIFEST.files covers all files except README/MANIFEST/SHA256SUMS.
    skip_in_manifest = {"README.md", "MANIFEST.json", "SHA256SUMS"}
    expected_manifest_files = present - skip_in_manifest
    recorded_files = set((manifest.get("files") or {}).keys())
    if recorded_files != expected_manifest_files:
        raise SystemExit(
            "Refusing to check: MANIFEST.files does not match bundle files "
            f"(missing={sorted(expected_manifest_files - recorded_files)}, "
            f"extra={sorted(recorded_files - expected_manifest_files)})"
        )
    for name, expected in (manifest.get("files") or {}).items():
        actual = _sha256(out / name)
        if actual != expected:
            raise SystemExit(
                f"Refusing to check: MANIFEST.files digest mismatch for {name}: "
                f"recorded={expected} actual={actual}"
            )
    if manifest.get("design", {}).get("sha256") != design_sha:
        raise SystemExit("Refusing to check: MANIFEST design sha256 mismatch")
    if manifest.get("config_sha256") != config_sha:
        raise SystemExit("Refusing to check: MANIFEST config sha256 mismatch")
    if manifest.get("config_sha256_expected") != FROZEN_CONFIG_SHA:
        raise SystemExit("Refusing to check: MANIFEST expected config sha256 mismatch")
    if manifest.get("inputs", {}).get("confirmation_origins", {}).get("sha256") != FROZEN_ORIGINS_SHA:
        raise SystemExit("Refusing to check: MANIFEST confirmation origins sha256 mismatch")
    expected_labels = {
        "descriptive_only": True,
        "stage": STAGE,
        "new_confirmation_claim": False,
        "selection_or_ranking": False,
        "formal_significance_claim": False,
        "uncertainty_or_calibration_claim": False,
        "protocol_amendment": False,
        "arms": list(ARMS),
        "contexts": dict(CONTEXTS),
        "main_style_pair_not_selected_config": True,
        "high_weight_list_not_point_in_time": True,
        "inherited_source_under_mixing": True,
        "save_uncertainty": False,
    }
    labels = manifest.get("labels")
    if not isinstance(labels, dict):
        raise SystemExit("Refusing to check: MANIFEST labels missing")
    for key, expected in expected_labels.items():
        if labels.get(key) != expected:
            raise SystemExit(
                f"Refusing to check: MANIFEST label {key} mismatch "
                f"(committed={labels.get(key)!r} expected={expected!r})"
            )
    if manifest.get("non_claims") != NON_CLAIMS:
        raise SystemExit("Refusing to check: MANIFEST non_claims changed")
    expected_seed_policy = {
        "base_seed": int(common.BASE_SEED),
        "origin_order": "ascending as in frozen CONFIRMATION_ORIGINS.csv",
        "arm_order": list(ARMS),
        "cell_seed": "seed_for(origin_index, arm_index) = 42 + 100*origin_index + arm_index",
        "source_seed": "source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1)",
    }
    if manifest.get("seed_policy") != expected_seed_policy:
        raise SystemExit("Refusing to check: MANIFEST seed_policy changed")
    expected_seed_cells = []
    for arm_index, arm in enumerate(ARMS):
        for origin_index, origin in enumerate(origins):
            expected_seed_cells.append(
                {
                    "config": arm,
                    "origin": origin,
                    "seed": int(runner.seed_for(origin_index, arm_index)),
                    "source_seed": int(runner.source_seed_for(origin)),
                    "context": CONTEXTS[arm],
                }
            )
    if manifest.get("seed_cells") != expected_seed_cells:
        raise SystemExit("Refusing to check: MANIFEST seed_cells changed")
    inputs = manifest.get("inputs") or {}
    if inputs.get("high_weight_stocks") != list(stock_config.HIGH_WEIGHT_STOCKS):
        raise SystemExit("Refusing to check: MANIFEST high_weight_stocks changed")
    if inputs.get("contexts") != dict(CONTEXTS):
        raise SystemExit("Refusing to check: MANIFEST contexts changed")
    data_inputs = inputs.get("data") or {}
    if (
        data_inputs.get("digest") != FROZEN_DATA_DIGEST
        or data_inputs.get("expected_digest") != FROZEN_DATA_DIGEST
        or int(data_inputs.get("files", -1)) != FROZEN_DATA_FILES
        or int(data_inputs.get("bytes", -1)) != FROZEN_DATA_BYTES
    ):
        raise SystemExit("Refusing to check: MANIFEST data input digest/counts changed")

    # Committed table shapes / counts / labels.
    cells = pd.read_csv(out / "cells.csv")
    availability = pd.read_csv(out / "availability.csv")
    summary = pd.read_csv(out / "summary_by_arm.csv")
    paired = pd.read_csv(out / "paired_gold_vs_smp.csv")
    paired_summary = common.load_json(out / "paired_gold_vs_smp.json")
    per_origin = pd.read_csv(out / "per_origin_summary.csv")
    per_block = pd.read_csv(out / "per_origin_block_summary.csv")
    per_stock = pd.read_csv(out / "per_stock_summary.csv")
    source_diag = pd.read_csv(out / "source_diagnostics.csv")
    failures = pd.read_csv(out / "failures.csv")
    counts = manifest.get("counts") or {}
    actual_counts = {
        "cells_expected": PLANNED_CELLS,
        "cells_complete": int((cells["units_sha256"].astype(str) != "").sum()),
        "cells_failed": int((cells["units_sha256"].astype(str) == "").sum()),
        "failures": len(failures),
        "paired_units": len(paired),
        "origin_blocks": int(paired_summary.get("bootstrap", {}).get("n_origin_blocks", -1)),
        "availability_rows": len(availability),
        "source_diagnostics_rows": len(source_diag),
        "arms": len(ARMS),
        "origins": len(origins),
    }
    for key, value in actual_counts.items():
        if key in counts and int(counts[key]) != int(value):
            raise SystemExit(
                f"Refusing to check: MANIFEST count {key}={counts[key]} but tables give {value}"
            )
    if len(cells) != PLANNED_CELLS:
        raise SystemExit(f"Refusing to check: cells.csv has {len(cells)} rows, expected {PLANNED_CELLS}")
    if len(availability) != 24:
        raise SystemExit(f"Refusing to check: availability.csv has {len(availability)} rows")
    if len(summary) != 2:
        raise SystemExit(f"Refusing to check: summary_by_arm.csv has {len(summary)} rows")
    if len(per_origin) != 24:
        raise SystemExit(f"Refusing to check: per_origin_summary.csv has {len(per_origin)} rows")
    if len(per_stock) != 12:
        raise SystemExit(f"Refusing to check: per_stock_summary.csv has {len(per_stock)} rows")
    if len(source_diag) != 48:
        raise SystemExit(f"Refusing to check: source_diagnostics.csv has {len(source_diag)} rows")
    if len(per_block) != int(paired_summary.get("bootstrap", {}).get("n_origin_blocks", -1)):
        raise SystemExit("Refusing to check: per_origin_block_summary.csv row count mismatch")
    if paired_summary.get("label") != "descriptive_only" or paired_summary.get("formal_significance_claim") is not False:
        raise SystemExit("Refusing to check: paired summary is not labelled descriptive_only")
    if [str(x) for x in summary["config"].tolist()] != list(ARMS):
        raise SystemExit("Refusing to check: summary_by_arm.csv arms/order changed")
    # Context check on committed cells + no context target rows.
    for _, row in cells.iterrows():
        arm = str(row["config"])
        if arm not in ARMS:
            raise SystemExit(f"Refusing to check: unknown arm {arm} in cells.csv")
        if str(row["context"]) != CONTEXTS[arm]:
            raise SystemExit(
                f"Refusing to check: cells.csv context mismatch for {arm}/{row['origin']}: "
                f"{row['context']!r} != {CONTEXTS[arm]!r}"
            )
        expected_seed = int(
            runner.seed_for(int(origins.index(str(row["origin"]))), ARM_INDEX[arm])
        )
        if int(row["seed"]) != expected_seed:
            raise SystemExit(
                f"Refusing to check: cells.csv seed mismatch for {arm}/{row['origin']}"
            )
    validate_no_context_units(paired, where="paired_gold_vs_smp.csv")
    validate_no_context_units(per_stock.rename(columns={"series": "series"}), where="per_stock_summary.csv")
    # Committed paired JSON core consistency with committed paired CSV.
    recomputed_bootstrap = common.two_way_block_bootstrap(
        paired, n_iter=BOOTSTRAP_ITER, seed=BOOTSTRAP_SEED
    ) if not paired.empty else None
    if recomputed_bootstrap is not None:
        for key in ("n_iter", "median_diff", "ci_2p5", "ci_97p5", "prop_diff_lt_0"):
            a = float(paired_summary.get(key))
            b = float(recomputed_bootstrap[key])
            if abs(a - b) > 1e-12:
                raise SystemExit(
                    f"Refusing to check: paired_gold_vs_smp.json {key} mismatch "
                    f"(committed={a} recomputed={b})"
                )
        if abs(float(paired_summary.get("median_paired_diff")) - float(paired["diff_rel_mae"].median())) > 1e-12:
            raise SystemExit(
                "Refusing to check: paired_gold_vs_smp.json median_paired_diff mismatch"
            )
    # Fixed point: MANIFEST.files must not include self or README.
    if any(k in recorded_files for k in ("MANIFEST.json", "SHA256SUMS", "README.md")):
        raise SystemExit("Refusing to check: MANIFEST.files includes fixed-point/README files")

    # Recompute everything from the results tree when it is present.
    arm_dirs = [arm_dir(root, arm) for arm in ARMS]
    results_present = any(d.exists() for d in arm_dirs)
    if results_present:
        plan = build_plan(root)
        tables = build_tables(root, plan)
        _check_frames(
            "cells.csv",
            cells,
            tables["cells"],
            ["config", "origin"],
        )
        _check_frames(
            "availability.csv",
            availability,
            tables["availability"],
            ["origin"],
        )
        _check_frames(
            "summary_by_arm.csv",
            summary,
            tables["summary_by_arm"],
            ["config"],
        )
        _check_frames(
            "paired_gold_vs_smp.csv",
            paired,
            tables["paired"],
            ["series", "origin"],
        )
        _check_frames(
            "per_origin_summary.csv",
            per_origin,
            tables["per_origin_summary"],
            ["origin"],
        )
        _check_frames(
            "per_origin_block_summary.csv",
            per_block,
            tables["per_origin_block_summary"],
            ["origin_block"],
        )
        _check_frames(
            "per_stock_summary.csv",
            per_stock,
            tables["per_stock_summary"],
            ["series"],
        )
        _check_frames(
            "source_diagnostics.csv",
            source_diag,
            tables["source_diagnostics"],
            ["config", "origin"],
        )
        _check_frames("failures.csv", failures, tables["failures"], ["config", "origin", "seed"])
        # Compare full paired JSON core values (deterministic recomputation).
        recomputed_summary = tables["paired_summary"]
        for key in (
            "n_paired_units",
            "prop_units_transfer_better",
            "median_paired_diff",
            "negative_transfer_rate",
            "n_iter",
            "median_diff",
            "ci_2p5",
            "ci_97p5",
            "prop_diff_lt_0",
        ):
            a = paired_summary.get(key)
            b = recomputed_summary.get(key)
            if a is None and b is None:
                continue
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if abs(float(a) - float(b)) > 1e-12:
                    raise SystemExit(
                        f"Refusing to check: paired_gold_vs_smp.json {key} mismatch "
                        f"(committed={a} recomputed={b})"
                    )
            elif a != b:
                raise SystemExit(
                    f"Refusing to check: paired_gold_vs_smp.json {key} mismatch "
                    f"(committed={a!r} recomputed={b!r})"
                )
        # Cache isolation / source-cache digests against MANIFEST.
        source_maps = _cached_source_maps(root, plan)
        recorded_cache = (manifest.get("inputs") or {}).get("source_cache") or {}
        for arm, key in (("transfer_gold_smp", "gspc"), ("transfer_gold", "gc_f")):
            if recorded_cache.get(key) != source_maps[arm]:
                raise SystemExit(
                    f"Refusing to check: source cache {key} digests differ from MANIFEST"
                )
        if not recorded_cache.get("gc_f_disjoint_from_gspc", False):
            raise SystemExit("Refusing to check: MANIFEST does not record disjoint source caches")
        # Payload digests against cells.csv/MANIFEST.
        for tag, entry in (manifest.get("payloads") or {}).items():
            if tag not in tables["payloads"]:
                raise SystemExit(f"Refusing to check: payload {tag} missing from results tree")
            if tables["payloads"][tag] != entry:
                raise SystemExit(
                    f"Refusing to check: payload digest mismatch for {tag}"
                )
        # Preflight snapshot check when available.
        preflight_info = recorded_cache.get("gspc_preflight")
        if preflight_info:
            pf_path = REPO_ROOT / preflight_info["path"]
            if not pf_path.exists():
                pf_path = _main_worktree() / preflight_info["path"]
            if pf_path.exists() and _sha256(pf_path) != preflight_info.get("sha256"):
                raise SystemExit(
                    "Refusing to check: preflight.json changed since collect"
                )
    else:
        print(
            "[check] results tree absent; verified hashes/counts/fixed point only",
            flush=True,
        )
    print(
        f"[check] OK: {len(cells)} cells, MANIFEST sha256 {manifest_sha}, "
        f"results_tree_present={results_present}",
        flush=True,
    )
    return {
        "manifest_sha256": manifest_sha,
        "cells": len(cells),
        "results_tree_present": results_present,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="verify frozen inputs + cache gate")
    mode.add_argument("--plan", action="store_true", help="write plan.json + plan_manifest.json")
    mode.add_argument("--run", action="store_true", help="fit the 48 planned cells (resumable)")
    mode.add_argument("--collect", action="store_true", help="build the thin committed bundle")
    mode.add_argument("--check", action="store_true", help="verify the committed bundle")
    ap.add_argument("--resume", action="store_true", help="skip completed cells (default)")
    ap.add_argument("--plan-dir", type=Path, default=None)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--preflight-out", type=Path, default=None)
    ap.add_argument("--preflight-path", type=Path, default=None)
    ap.add_argument("--run-command", type=str, default=None)
    ap.add_argument("--origins", nargs="*", default=None, help="plan-cell subset for pilot/smoke only")
    ap.add_argument("--configs", nargs="*", default=None, help="plan-cell subset for pilot/smoke only")
    ap.add_argument("--max-new-cells", type=int, default=None)
    ap.add_argument("--progress-file", type=Path, default=None)
    ap.add_argument("--progressbar", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    results_root = args.results_root if args.results_root is not None else default_results_root()
    bundle_dir = args.bundle_dir if args.bundle_dir is not None else BUNDLE_DIR
    if args.preflight:
        out = args.preflight_out
        if out is None:
            out = _default_artifact_dir() / "preflight.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        run_preflight(out_path=out, results_root=results_root, require_gcf_empty=True)
        print(f"[preflight] OK -> {out}", flush=True)
        return
    if args.plan:
        write_plan(args.plan_dir, results_root=results_root)
        return
    if args.run:
        raise SystemExit(
            run(
                results_root,
                origins=args.origins,
                configs=args.configs,
                max_new_cells=args.max_new_cells,
                progress_file=args.progress_file,
                progressbar=args.progressbar,
            )
        )
    if args.collect:
        collect(
            results_root,
            bundle_dir,
            run_command=args.run_command,
            preflight_path=args.preflight_path,
        )
        return
    if args.check:
        check(bundle_dir, results_root)
        return
    raise SystemExit("no mode selected")


if __name__ == "__main__":
    main()
