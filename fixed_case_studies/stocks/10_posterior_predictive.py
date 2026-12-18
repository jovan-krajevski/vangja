# ruff: noqa: N999, ISC004
"""Posterior-predictive finalist stage for PROTOCOL section 11 (T-031 / P1-4).

    python fixed_case_studies/stocks/10_posterior_predictive.py --preflight
    python fixed_case_studies/stocks/10_posterior_predictive.py --plan
    python fixed_case_studies/stocks/10_posterior_predictive.py --run --resume
    python fixed_case_studies/stocks/10_posterior_predictive.py --collect
    python fixed_case_studies/stocks/10_posterior_predictive.py --check

Pre-registered design: ``fixed_case_studies/posterior_predictive/DESIGN.md`` +
``DESIGN.sha256``.  Ten fixed cells: four stocks frozen CONFIRMATION_CONFIGS at
origin 2023-01-01 (seeds 42/43/44/45, cached ^GSPC NUTS source seed 120042) and
six smart-home finalist cells (main/no_transfer x primary/origin_apr/origin_jul,
seed 42, cached temperature traces).  Target inference is mean-field ADVI
(method="advi", n=2000, samples=200, cores=1), labelled posterior_predictive /
vi_meanfield with observation noise; 200 predictive draws per cell.  Reused
sources are gated read-only before the first fit; no source refit, no fetch,
no selection/ranking/re-scoring, no calibration/covariance/confirmation claim.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import vangja
from fixed_case_studies import common
from fixed_case_studies.run_pipeline import CONFIRMATION_CONFIGS
from fixed_case_studies.smart_home import config as smart_config
from fixed_case_studies.smart_home import runner as smart_runner
from fixed_case_studies.stocks import config as stock_config
from fixed_case_studies.stocks import runner

STAGE = "posterior_predictive"
RESULTS_STAGE = "posterior_predictive"
TASK_ID = "T-031"
TAG_SUFFIX = "__posterior_predictive"
FROZEN_BASE_SHA = "09fc9f31bf77d85039682db9b2c0aa3cfb557d59"
BRANCH = "work/T-031-p14-posterior-predictive"

STOCKS_CONFIGS = tuple(CONFIRMATION_CONFIGS)
STOCK_ORIGIN = "2023-01-01"
STOCK_ORIGIN_INDEX = 0
STOCK_SOURCE_SEED = 120042
STOCK_SEEDS = tuple(
    int(runner.seed_for(STOCK_ORIGIN_INDEX, index))
    for index in range(len(STOCKS_CONFIGS))
)
SMART_HOME_CONFIGS = ("main", "no_transfer")
SMART_HOME_SPLITS = ("primary", "origin_apr", "origin_jul")
SMART_HOME_SEED = int(common.FINALIST_SEEDS[0])
SMART_HOME_SOURCE_SEED = int(common.BASE_SEED)
SMART_HOME_SERIES = tuple(smart_config.SMART_HOME_COLUMNS)

ADVI_N = 2000
ADVI_SAMPLES = 200
N_PREDICTIVE_DRAWS = 200
CORES = 1
EXPECTED_LABEL = "posterior_predictive"
EXPECTED_INFERENCE_METHOD = "advi"
EXPECTED_INFERENCE_CLASS = "vi_meanfield"
EXPECTED_DISTRIBUTION = "posterior_draws_with_observation_noise"
SAMPLING_SETTINGS = {
    "method": EXPECTED_INFERENCE_METHOD,
    "n": ADVI_N,
    "samples": ADVI_SAMPLES,
    "chains": None,
    "tune": None,
    "target_accept": None,
    "nuts_sampler": None,
    "cores": CORES,
    "n_predictive_draws": N_PREDICTIVE_DRAWS,
}
PLANNED_CELLS = len(STOCKS_CONFIGS) + len(SMART_HOME_CONFIGS) * len(SMART_HOME_SPLITS)

CATEGORY_4_TICKERS = ("A", "AAL", "AAP")
CATEGORY_5_TICKERS = ("ZBRA", "ZION", "ZTS")
SMART_HOME_FIRST = ("Furnace 1 [kW]", "Furnace 2 [kW]")
SMART_HOME_LAST = ("Fridge [kW]", "Wine cellar [kW]")

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCKS_DIR = Path(__file__).resolve().parent
DATA_DIR = STOCKS_DIR / "data"
PROTOCOL_DIR = Path(__file__).resolve().parents[1] / "protocol"
CONFIRMATION_DIR = Path(__file__).resolve().parents[1] / "confirmation"
SECTION11_DIR = Path(__file__).resolve().parents[1] / "section11"
SECTION11_SMART_HOME_DIR = (
    Path(__file__).resolve().parents[1] / "section11_smart_home"
)
SMART_HOME_REPRO_PATH = SECTION11_SMART_HOME_DIR / "reproduction.csv"
BUNDLE_DIR = Path(__file__).resolve().parents[1] / "posterior_predictive"
DESIGN_PATH = BUNDLE_DIR / "DESIGN.md"
DESIGN_SIDECAR = BUNDLE_DIR / "DESIGN.sha256"
STAGE_PATH = Path(__file__).resolve()
CONFIG_PATH = STOCKS_DIR / "config.py"
RUNNER_PATH = STOCKS_DIR / "runner.py"
COMMON_PATH = Path(__file__).resolve().parents[1] / "common.py"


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


def _default_t022_results() -> Path:
    return (
        _main_worktree()
        / ".pi"
        / "state"
        / "worktrees"
        / "T-022"
        / "fixed_case_studies"
        / "smart_home"
        / "results"
        / "main"
    )


def _default_t022_data() -> Path:
    return (
        _main_worktree()
        / ".pi"
        / "state"
        / "worktrees"
        / "T-022"
        / "fixed_case_studies"
        / "smart_home"
        / "data"
    )


def _default_artifact_dir() -> Path:
    return _main_worktree() / ".pi" / "artifacts" / "tasks" / TASK_ID


# Module-level machine-local input roots (monkeypatched in tests).
T022_RESULTS_DIR = _default_t022_results()
T022_DATA_DIR = _default_t022_data()

FROZEN_CONFIG_SHA = "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52"
FROZEN_ORIGINS_SHA = "ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0"
FROZEN_DATA_FILES = 614
FROZEN_DATA_BYTES = 565242193
FROZEN_DATA_DIGEST = "177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5"
FROZEN_DATA_DIGEST_RECIPE = (
    "sha256 over sorted '<relpath> <sha256>' lines relative to the stocks "
    "data root, no trailing newline"
)
FROZEN_T022_DATA_FILES = 3
FROZEN_T022_DATA_BYTES = 154364
FROZEN_T022_DATA_DIGEST = (
    "dfafc804259f369e65478fc698400e9e6e1c6038828ebb2b57934c662245db3e"
)
FROZEN_T022_DATA_HASHES = {
    "boston_temp_until_20160401.csv": (
        "e89f9dbbea35f9ab91524b608114684548386d433619bee20f4432d13640c2e9"
    ),
    "boston_temp_until_20160701.csv": (
        "0ae7bdbc8ea87eec17ed07b0011c3a321a09d338ee08f5dd052d9b4135dfe5c2"
    ),
    "smart_home_daily.csv": (
        "8cfd2a6106a5dc26ddf97a7aa116db4dabb9c799409132f80c9d30e432e74abd"
    ),
}
FROZEN_TEMP_DIGESTS = {
    "temp__primary__seed42.pkl": (
        "1ab17b3bb6e24ab837926fc7d9743787bf748c2b4f20c6bfc388e616f8f77c8b"
    ),
    "temp__primary__seed42.json": (
        "bfc8623fb5a5f1c0f1e7f8f97d98951f7828bf54a066c18afa3876a3635d773c"
    ),
    "temp__origin_apr__seed42.pkl": (
        "460c291e83b8602f5f0627ae8f5e7b7e39d4b0d1b034fe1754b9fd77cb2428ed"
    ),
    "temp__origin_apr__seed42.json": (
        "bfc8623fb5a5f1c0f1e7f8f97d98951f7828bf54a066c18afa3876a3635d773c"
    ),
    "temp__origin_jul__seed42.pkl": (
        "d1cfd9e169bc9b402b40d8fa44729fef65fff2957af4576d4504c6cdffda8620"
    ),
    "temp__origin_jul__seed42.json": (
        "b0eeef2a5fea119fdd52f25471c37a12846b10366f210cae18b2011c6d0a34ef"
    ),
}
MIN_FREE_BYTES = 3 * 1024**3
EXPECTED_T022_UNITS = 33
EXPECTED_T022_MANIFESTS = 33
EXPECTED_REPRO_ROWS = 33

CATEGORIES_COLUMNS = [
    "category",
    "requirement",
    "quote",
    "status",
    "n_cells",
    "n_cases",
    "cells_or_cases",
    "reason",
    "evidence",
]
INDEX_COLUMNS = [
    "category",
    "study",
    "origin_or_split",
    "config",
    "target_seed",
    "source_seed",
    "tag",
    "inference_method",
    "inference_class",
    "label",
    "distribution",
    "includes_observation_noise",
    "usable_for_interval_scores",
    "n_draws",
    "n_available_draws",
    "draws_subsampled",
    "sampling_settings",
    "path",
    "sha256",
    "bytes",
    "shape",
    "manifest_path",
    "manifest_sha256",
    "source_posterior_path",
    "source_posterior_sha256",
    "transferred_prior_path",
    "transferred_prior_sha256",
]
DIAGNOSTICS_COLUMNS = [
    "study",
    "origin_or_split",
    "config",
    "target_seed",
    "tag",
    "inference_method",
    "inference_class",
    "n_posterior_chains",
    "n_posterior_draws",
    "n_predictive_draws",
    "r_hat_max",
    "ess_bulk_min",
    "ess_tail_min",
    "divergences",
    "max_tree_depth_hits",
    "bfmi_min",
    "mcmc_diagnostics_applicable",
    "diagnostics_note",
    "fit_info_path",
    "fit_info_sha256",
    "source_fit_info_sha256",
    "source_max_r_hat",
    "source_min_ess_bulk",
    "source_divergences",
    "source_max_tree_depth_hits",
    "source_note",
    "warnings",
    "availability_note",
]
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
    "superseded",
]
BUNDLE_TABLES = (
    "categories.csv",
    "index.csv",
    "diagnostics.csv",
    "failures.csv",
)

NON_CLAIMS = [
    (
        "No configuration is selected, ranked or re-scored; SELECTED_CONFIG "
        "remains seasonal_reg_on and the frozen confirmation MAP numbers are "
        "unchanged."
    ),
    (
        "These cells are a separate posterior_predictive panel, never pooled "
        "with, substituted for or compared as the frozen confirmation, "
        "seed_robustness or retrospective panels; no new confirmation claim is "
        "made."
    ),
    (
        "Categories 1 and 2 are partial (4/96 frozen stocks finalist cells at "
        "one fixed origin; 6/18 smart-home frozen-grid cells at seed 42 only, "
        "where primary and origin_apr are the identical frozen split so the six "
        "smart-home cells are four distinct data/config prediction sets, not "
        "independent replicates; 23/24 stocks origins and 2/3 smart-home "
        "finalist seeds remain MAP-only); no full-panel posterior-predictive "
        "claim is made."
    ),
    (
        "Category 3 is absent (frozen baselines are point forecasts only; no "
        "probabilistic baseline exists and none was added). Category 6 is "
        "absent: attempted; no source posterior meets the usability gate, so "
        "no covariance evidence exists (covariance_comparison/DESIGN.md "
        "sections 6-7: 0/24 usable; no covariance-preservation claim; P1-3 "
        "out of scope)."
    ),
    (
        "Categories 4 and 5 are partial illustrative fixed-index cases "
        "(stocks A/AAL/AAP and ZBRA/ZION/ZTS; smart-home Furnace 1/Furnace 2 "
        "and Fridge/Wine cellar); confirmation outcomes were already observed "
        "at T-012, so these are not outcome-selected successful/negative "
        "transfer cases and carry no success-transfer, negative-transfer or "
        "transfer-strength claim."
    ),
    (
        "Target inference is mean-field ADVI (method=advi, n=2000, samples=200, "
        "200 predictive draws, diagonal variational posterior): a coarse "
        "fixed-budget approximation, not a NUTS posterior; fit() retains no "
        "ELBO history, no MCMC/R-hat/ESS/BFMI diagnostics exist and no "
        "convergence or optimality claim is made."
    ),
    (
        "No calibration, coverage, CRPS, PIT, sharpness, interval-validity or "
        "posterior-predictive goodness-of-fit claim is made (P2-1 later); "
        "usable_for_interval_scores=true is the writer's observation-noise "
        "inclusion flag, not a calibration claim; posterior_predictive here "
        "means a diagonal variational approximation."
    ),
    (
        "No covariance-preservation, covariance-comparison, seed-distribution, "
        "seed-variability or uncertainty-validity claim is made; the 24 cached "
        "^GSPC NUTS sources are under-mixed (max R-hat 1.07-1.46, min ESS-bulk "
        "4.35-37.7, 974-992/1000 tree-depth hits, 0/24 usable) and are reused "
        "read-only as the prior inputs, not refit; smart-home traces have no "
        "fit_info sidecar."
    ),
    (
        "MANIFEST.json payloads.*.aggregate median Relative MAE values are "
        "point-forecast errors of the coarse ADVI posterior mean, not "
        "posterior-predictive scores, calibration evidence or accuracy/ranking "
        "evidence; any magnitude contrast with the frozen confirmation MAP "
        "scores is descriptive only, and no cross-cell accuracy or ranking "
        "comparison or re-scoring is made."
    ),
    (
        "Smart home is retrospective/illustrative (PROTOCOL section 3); primary "
        "and origin_apr are the identical frozen split (same 2016-04-01 train "
        "cutoff, same 2016-04-01..2016-12-16 test window and 260-day horizon), "
        "so their payloads are byte-identical per config and the six smart-home "
        "grid cells are four distinct data/config prediction sets, not six "
        "independent replicates. No intentional data fetch or network (the "
        "frozen loader attempts yfinance for the 31 missing tickers as in "
        "T-021/T-030; no bytes are written and the read-only data digest is "
        "unchanged), no GPU or HPC, no source refit, no smart-home refit, no "
        "paper/CLAIMS.json edit, no edit to frozen "
        "runner/common/config/run_pipeline/protocol or any sealed section11 "
        "bundle."
    ),
]

_STOP_REQUESTED = {"value": False}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return common.sha256_file(Path(path))


def _digest_json(payload) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _atomic_write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key, "")) for key in columns})
    tmp.replace(path)


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def _read_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _display_path(path: Path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _default_results_root() -> Path:
    return runner.RESULTS_ROOT / RESULTS_STAGE


def _thread_env() -> dict:
    keys = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "XLA_FLAGS",
        "JAX_PLATFORMS",
    )
    return {key: os.environ.get(key) for key in keys}


def _git_branch() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or "unknown"


def design_digest() -> str:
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
            f"({actual} != {stored})."
        )
    return actual


def frozen_origins() -> list[str]:
    path = PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv"
    if not path.exists():
        raise SystemExit(f"Refusing to run: missing frozen origins {path}")
    digest = _sha256(path)
    sidecar_path = PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256"
    sidecar = sidecar_path.read_text().strip() if sidecar_path.exists() else ""
    expected = sidecar.split()[0] if sidecar else ""
    if digest != FROZEN_ORIGINS_SHA or expected != FROZEN_ORIGINS_SHA:
        raise SystemExit(
            "Refusing to run: frozen CONFIRMATION_ORIGINS.csv sha256/sidecar "
            f"{digest}/{expected} != frozen {FROZEN_ORIGINS_SHA}"
        )
    frozen = common.load_confirmation_origins(PROTOCOL_DIR)
    origins = frozen["origin"].dt.strftime("%Y-%m-%d").tolist()
    if len(origins) != 24:
        raise SystemExit(
            f"Refusing to run: expected 24 frozen confirmation origins, got {len(origins)}"
        )
    return origins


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
            for name, expected in recorded.items():
                candidates = [
                    key for key in hashes if key == name or key.endswith("/" + name)
                ]
                if not candidates or hashes[candidates[0]] != expected:
                    sidecar_mismatches.append(name)
            sidecar_ok = not sidecar_mismatches
    writable = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and (path.stat().st_mode & 0o222)
    )
    return {
        "files": count,
        "bytes": total,
        "digest": tree_digest,
        "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
        "sidecar_sha256": sidecar_sha,
        "sidecar_present": sidecar.exists(),
        "sidecar_matches": sidecar_ok,
        "sidecar_mismatches": sidecar_mismatches[:10],
        "writable_files": writable[:10],
        "n_writable_files": len(writable),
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


# ---------------------------------------------------------------------------
# Frozen source / temperature caches and smart-home inputs
# ---------------------------------------------------------------------------


def _source_cache_paths(cache_dir: Path, origin: str, seed: int) -> dict[str, Path]:
    stem = f"source__{origin}__nuts__seed{int(seed)}".replace("/", "_")
    return {
        "stem": stem,
        "pkl": cache_dir / f"{stem}.pkl",
        "json": cache_dir / f"{stem}.json",
        "fit_info": cache_dir / f"{stem}.fit_info.json",
    }


def _confirmation_source_fit_map(
    confirmation_dir: Path | None = None,
) -> dict[str, dict]:
    directory = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    manifest_path = directory / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(f"Refusing to run: missing {manifest_path}")
    manifest = common.load_json(manifest_path)
    rows = (manifest.get("source_fits") or {}).get("origins") or []
    return {
        str(row["origin"]): {
            "fit_info_sha256": row.get("fit_info_sha256"),
            "seed": row.get("seed"),
            "max_r_hat": row.get("max_r_hat"),
            "min_ess_bulk": row.get("min_ess_bulk"),
            "n_divergences": row.get("n_divergences"),
            "n_max_tree_depth_hits": row.get("n_max_tree_depth_hits"),
        }
        for row in rows
    }


def _source_cache_snapshot(cache_dir: Path, origins: list[str]) -> dict:
    snapshot: dict[str, dict] = {}
    missing: list[str] = []
    for origin in origins:
        paths = _source_cache_paths(cache_dir, origin, runner.source_seed_for(origin))
        entry = {"stem": paths["stem"], "seed": int(runner.source_seed_for(origin))}
        for key in ("pkl", "json", "fit_info"):
            if paths[key].exists():
                entry[f"{key}_sha256"] = _sha256(paths[key])
            else:
                entry[f"{key}_sha256"] = None
                missing.append(_display_path(paths[key]))
        snapshot[origin] = entry
    return {"origins": snapshot, "missing": missing}


def _validate_source_cache(
    cache_dir: Path,
    origins: list[str],
    expected_fit_map: dict[str, dict] | None = None,
    *,
    require_read_only: bool = True,
) -> dict:
    """Hard gate: exactly the 24 digest-matched ^GSPC triples, no stray files."""
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        raise SystemExit(
            "Refusing to run: the read-only ^GSPC source cache is missing "
            f"({cache_dir}); pre-seed the 24 frozen triples before any fit"
        )
    frozen = (
        _confirmation_source_fit_map() if expected_fit_map is None else expected_fit_map
    )
    if len(frozen) != len(origins):
        raise SystemExit(
            f"Refusing to run: confirmation/MANIFEST.json has {len(frozen)} "
            f"source fits, expected {len(origins)}"
        )
    expected_names: set[str] = set()
    for origin in origins:
        paths = _source_cache_paths(cache_dir, origin, runner.source_seed_for(origin))
        expected_names.update(paths[key].name for key in ("pkl", "json", "fit_info"))
    entries = list(cache_dir.iterdir())
    subdirs = sorted(p.name for p in entries if p.is_dir())
    if subdirs:
        raise SystemExit(
            "Refusing to run: unexpected directory(s) in the ^GSPC source cache: "
            + ", ".join(subdirs[:6])
        )
    present = {p.name for p in entries if p.is_file()}
    extras = sorted(present - expected_names)
    if extras:
        raise SystemExit(
            "Refusing to run: stray file(s) in the ^GSPC source cache: "
            + ", ".join(extras[:6])
        )
    snapshot = _source_cache_snapshot(cache_dir, origins)
    if snapshot["missing"]:
        raise SystemExit(
            "Refusing to run: cached ^GSPC source cache is incomplete "
            f"({len(snapshot['missing'])} missing), e.g. {snapshot['missing'][0]}"
        )
    mismatches: list[str] = []
    for origin in origins:
        expected = frozen.get(origin, {})
        entry = snapshot["origins"][origin]
        expected_seed = int(runner.source_seed_for(origin))
        if int(expected.get("seed", -1)) != expected_seed:
            mismatches.append(
                f"{origin}: source seed {expected_seed} != confirmation {expected.get('seed')}"
            )
        if entry["fit_info_sha256"] != expected.get("fit_info_sha256"):
            mismatches.append(
                f"{origin}: fit_info sha256 {entry['fit_info_sha256']} does not "
                f"match confirmation/MANIFEST.json {expected.get('fit_info_sha256')}"
            )
    if mismatches:
        raise SystemExit(
            "Refusing to run: ^GSPC source cache does not match the frozen "
            "confirmation MANIFEST: " + "; ".join(mismatches[:6])
        )
    writable = sorted(
        p.name
        for p in entries
        if p.is_file() and (p.stat().st_mode & 0o222)
    )
    if require_read_only and writable:
        raise SystemExit(
            "Refusing to run: source cache files are writable (must be copied "
            "read-only): " + ", ".join(writable[:6])
        )
    return {
        "n_origins": len(origins),
        "n_files": len(present),
        "origins": snapshot["origins"],
        "read_only": not writable,
    }


def _temp_cache_names() -> list[str]:
    names: list[str] = []
    for split in SMART_HOME_SPLITS:
        for ext in ("pkl", "json"):
            names.append(f"temp__{split}__seed{SMART_HOME_SOURCE_SEED}.{ext}")
    return names


def _temp_cache_snapshot(cache_dir: Path) -> dict:
    cache_dir = Path(cache_dir)
    files: dict[str, dict] = {}
    missing: list[str] = []
    for name in _temp_cache_names():
        path = cache_dir / name
        if path.exists():
            files[name] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
        else:
            files[name] = {"sha256": None, "bytes": None}
            missing.append(name)
    extras: list[str] = []
    if cache_dir.exists():
        present = {p.name for p in cache_dir.iterdir() if p.is_file()}
        extras = sorted(present - set(_temp_cache_names()))
    return {"files": files, "missing": missing, "extras": extras}


def _validate_temp_cache(cache_dir: Path, *, require_read_only: bool = True) -> dict:
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        raise SystemExit(
            "Refusing to run: copied temperature temp_cache is missing "
            f"({cache_dir})"
        )
    subdirs = sorted(p.name for p in cache_dir.iterdir() if p.is_dir())
    if subdirs:
        raise SystemExit(
            "Refusing to run: unexpected directory(s) in temp_cache: "
            + ", ".join(subdirs[:6])
        )
    snap = _temp_cache_snapshot(cache_dir)
    if snap["extras"]:
        raise SystemExit(
            "Refusing to run: stray file(s) in temp_cache: "
            + ", ".join(snap["extras"][:6])
        )
    if snap["missing"]:
        raise SystemExit(
            "Refusing to run: copied temperature temp_cache is incomplete: "
            + ", ".join(snap["missing"][:6])
        )
    mismatches = [
        name
        for name, digest in FROZEN_TEMP_DIGESTS.items()
        if snap["files"][name]["sha256"] != digest
    ]
    if mismatches:
        raise SystemExit(
            "Refusing to run: temp_cache file(s) do not match frozen T-022 "
            "digests: " + ", ".join(mismatches[:6])
        )
    # If the T-022 originals are present, require byte equality too.
    originals = Path(T022_RESULTS_DIR) / "temp_cache"
    if originals.exists():
        for name, digest in FROZEN_TEMP_DIGESTS.items():
            src = originals / name
            if src.exists() and _sha256(src) != digest:
                raise SystemExit(
                    f"Refusing to run: T-022 temperature original {name} changed"
                )
    writable = sorted(
        p.name
        for p in cache_dir.iterdir()
        if p.is_file() and (p.stat().st_mode & 0o222)
    )
    if require_read_only and writable:
        raise SystemExit(
            "Refusing to run: temp_cache files are writable (must be copied "
            "read-only): " + ", ".join(writable[:6])
        )
    return {"files": snap["files"], "read_only": not writable}


def _smart_home_data_tree(data_dir: Path | None = None) -> dict:
    root = Path(data_dir) if data_dir is not None else T022_DATA_DIR
    if not root.exists():
        raise SystemExit(f"Refusing to run: missing T-022 smart-home data {root}")
    files = {}
    lines: list[str] = []
    total = 0
    for name in sorted(FROZEN_T022_DATA_HASHES):
        path = root / name
        if not path.exists():
            raise SystemExit(f"Refusing to run: missing T-022 data file {path}")
        digest = _sha256(path)
        files[name] = {"sha256": digest, "bytes": path.stat().st_size}
        lines.append(f"{name} {digest}")
        total += path.stat().st_size
    digest = hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()
    mismatches = [
        name
        for name, expected in FROZEN_T022_DATA_HASHES.items()
        if files[name]["sha256"] != expected
    ]
    return {
        "files": len(files),
        "bytes": total,
        "digest": digest,
        "file_digests": files,
        "mismatches": mismatches,
    }


def _smart_home_inputs() -> dict:
    root = Path(T022_RESULTS_DIR)
    if not root.exists():
        raise SystemExit(f"Refusing to run: missing T-022 results tree {root}")
    if not SMART_HOME_REPRO_PATH.exists():
        raise SystemExit(
            f"Refusing to run: missing section11_smart_home reproduction {SMART_HOME_REPRO_PATH}"
        )
    rows = [
        row
        for row in _read_csv_rows(SMART_HOME_REPRO_PATH)
        if row.get("config") != "__summary__"
    ]
    if len(rows) != EXPECTED_REPRO_ROWS:
        raise SystemExit(
            f"Refusing to run: reproduction.csv has {len(rows)} rows, expected "
            f"{EXPECTED_REPRO_ROWS}"
        )
    unit_files = sorted(root.glob("units_*.csv"))
    manifest_files = sorted(root.glob("manifest_*.json"))
    if len(unit_files) != EXPECTED_T022_UNITS or len(manifest_files) != EXPECTED_T022_MANIFESTS:
        raise SystemExit(
            "Refusing to run: T-022 results tree has "
            f"{len(unit_files)} units + {len(manifest_files)} manifests, expected "
            f"{EXPECTED_T022_UNITS}/{EXPECTED_T022_MANIFESTS}"
        )
    verification = []
    for row in rows:
        tag = common.uncertainty_tag(
            config=row["config"], origin=row["origin"], seed=int(row["seed"])
        )
        unit_path = root / f"units_{tag}.csv"
        manifest_path = root / f"manifest_{tag}.json"
        if not unit_path.exists() or not manifest_path.exists():
            raise SystemExit(
                f"Refusing to run: T-022 finalist cell {tag} units/manifest missing"
            )
        digest = _sha256(unit_path)
        if digest != row["run_units_sha256"] or row.get("units_match") not in ("True", True):
            raise SystemExit(
                f"Refusing to run: T-022 unit digest mismatch for {tag}"
            )
        verification.append(
            {
                "tag": tag,
                "config": row["config"],
                "split": row["origin"],
                "seed": int(row["seed"]),
                "units_sha256": digest,
                "manifest_sha256": _sha256(manifest_path),
            }
        )
    failures_path = root / "failures.csv"
    if failures_path.exists() and failures_path.stat().st_size > 0:
        with open(failures_path, "r", encoding="utf-8") as handle:
            lines = [line for line in handle.read().splitlines() if line.strip()]
        if len(lines) > 1:
            raise SystemExit("Refusing to run: T-022 results tree has failures")
    data = _smart_home_data_tree()
    if data["mismatches"]:
        raise SystemExit(
            "Refusing to run: T-022 smart-home data hash mismatch: "
            + ", ".join(data["mismatches"])
        )
    if (
        data["files"] != FROZEN_T022_DATA_FILES
        or data["bytes"] != FROZEN_T022_DATA_BYTES
        or data["digest"] != FROZEN_T022_DATA_DIGEST
    ):
        raise SystemExit(
            "Refusing to run: T-022 smart-home data tree digest/size mismatch: "
            f"{data['files']} files / {data['bytes']} B / {data['digest']}"
        )
    originals = root / "temp_cache"
    temp_files = {}
    for name, expected in FROZEN_TEMP_DIGESTS.items():
        path = originals / name
        if not path.exists():
            raise SystemExit(f"Refusing to run: T-022 temperature original missing {path}")
        digest = _sha256(path)
        if digest != expected:
            raise SystemExit(
                f"Refusing to run: T-022 temperature original {name} digest changed"
            )
        temp_files[name] = {"sha256": digest, "bytes": path.stat().st_size}
    return {
        "root": root,
        "reproduction_sha256": _sha256(SMART_HOME_REPRO_PATH),
        "n_repro_rows": len(rows),
        "n_units_files": len(unit_files),
        "n_manifest_files": len(manifest_files),
        "finalists": verification,
        "data": data,
        "temp_originals": temp_files,
    }


# ---------------------------------------------------------------------------
# Plan enumeration
# ---------------------------------------------------------------------------


def _smart_home_splits() -> list[dict]:
    data_end = pd.Timestamp(smart_config.DATA_END)
    splits = [
        {
            "label": "primary",
            "train_start": "2016-01-01",
            "train_end": smart_config.PRIMARY_TRAIN_CUTOFF,
            "horizon": int(smart_config.HORIZON_DAYS),
        }
    ]
    for rolling in smart_config.ROLLING_ORIGINS:
        splits.append(
            {
                **rolling,
                "horizon": int((data_end - pd.Timestamp(rolling["train_end"])).days) + 1,
            }
        )
    return splits


def cell_tag(config: str, origin_or_split: str, seed: int) -> str:
    return common.uncertainty_tag(
        config=config, origin=origin_or_split, seed=int(seed), tag_suffix=TAG_SUFFIX
    )


def cell_paths(root: Path, tag: str) -> dict[str, Path]:
    root = Path(root)
    return {
        "manifest": root / f"manifest_{tag}.json",
        "units": root / f"units_{tag}.csv",
        "forecasts": root / f"forecasts_{tag}.csv",
        "source_posterior": root / f"source_posterior_{tag}.nc",
        "transferred_prior": root / f"transferred_prior_{tag}.json",
        "predictive_draws": root / f"predictive_draws_{tag}.npz",
        "per_horizon_errors": root / f"per_horizon_errors_{tag}.csv",
    }


def _cell_category(cell: dict) -> str:
    if cell["study"] == "stocks":
        if cell["config"] == "seasonal_reg_on":
            return "1;4;5"
        if cell["config"] == "transfer_only":
            return "1"
        return "2"
    if cell["config"] == "main":
        if cell.get("origin_or_split", cell.get("split", "")) == "primary":
            return "1;4;5"
        return "1"
    return "2"


def _build_cells(root: Path) -> list[dict]:
    cells: list[dict] = []
    index = 0
    for config_index, config in enumerate(STOCKS_CONFIGS):
        seed = int(STOCK_SEEDS[config_index])
        tag = cell_tag(config, STOCK_ORIGIN, seed)
        paths = cell_paths(root, tag)
        deterministic = json.dumps(
            {**SAMPLING_SETTINGS, "draw_subsample_seed": seed},
            sort_keys=True,
            separators=(",", ":"),
        )
        cells.append(
            {
                "cell_index": index,
                "study": "stocks",
                "config": config,
                "origin_or_split": STOCK_ORIGIN,
                "origin": STOCK_ORIGIN,
                "split": "",
                "origin_index": STOCK_ORIGIN_INDEX,
                "config_index": config_index,
                "target_seed": seed,
                "source_seed": int(runner.source_seed_for(STOCK_ORIGIN)),
                "context": stock_config.CONTEXT_TICKER,
                "tag": tag,
                "category": _cell_category(
                    {"study": "stocks", "config": config}
                ),
                "sampling_settings": deterministic,
                "out_dir": _display_path(root),
                "manifest_path": _display_path(paths["manifest"]),
                "units_path": _display_path(paths["units"]),
                "forecasts_path": _display_path(paths["forecasts"]),
                "predictive_draws_path": _display_path(paths["predictive_draws"]),
                "source_posterior_path": _display_path(paths["source_posterior"]),
                "transferred_prior_path": _display_path(paths["transferred_prior"]),
                "per_horizon_errors_path": _display_path(paths["per_horizon_errors"]),
                "n_targets_requested": None,
                "expected_n_predictive_draws": N_PREDICTIVE_DRAWS,
                "expected_label": EXPECTED_LABEL,
                "expected_inference_class": EXPECTED_INFERENCE_CLASS,
                "expected_inference_method": EXPECTED_INFERENCE_METHOD,
            }
        )
        index += 1
    splits = _smart_home_splits()
    split_by_label = {split["label"]: split for split in splits}
    for config in SMART_HOME_CONFIGS:
        for split_label in SMART_HOME_SPLITS:
            split = split_by_label[split_label]
            seed = SMART_HOME_SEED
            tag = cell_tag(config, split_label, seed)
            paths = cell_paths(root, tag)
            deterministic = json.dumps(
                {**SAMPLING_SETTINGS, "draw_subsample_seed": seed},
                sort_keys=True,
                separators=(",", ":"),
            )
            cells.append(
                {
                    "cell_index": index,
                    "study": "smart_home",
                    "config": config,
                    "origin_or_split": split_label,
                    "origin": "",
                    "split": split_label,
                    "train_start": split["train_start"],
                    "train_end": split["train_end"],
                    "horizon": int(split["horizon"]),
                    "target_seed": seed,
                    "source_seed": SMART_HOME_SOURCE_SEED,
                    "context": smart_config.TEMP_CITY,
                    "tag": tag,
                    "category": _cell_category(
                        {
                            "study": "smart_home",
                            "config": config,
                            "origin_or_split": split_label,
                        }
                    ),
                    "sampling_settings": deterministic,
                    "out_dir": _display_path(root),
                    "manifest_path": _display_path(paths["manifest"]),
                    "units_path": _display_path(paths["units"]),
                    "forecasts_path": _display_path(paths["forecasts"]),
                    "predictive_draws_path": _display_path(paths["predictive_draws"]),
                    "source_posterior_path": _display_path(paths["source_posterior"]),
                    "transferred_prior_path": _display_path(paths["transferred_prior"]),
                    "per_horizon_errors_path": _display_path(paths["per_horizon_errors"]),
                    "n_targets_requested": len(SMART_HOME_SERIES),
                    "expected_n_predictive_draws": N_PREDICTIVE_DRAWS,
                    "expected_label": EXPECTED_LABEL,
                    "expected_inference_class": EXPECTED_INFERENCE_CLASS,
                    "expected_inference_method": EXPECTED_INFERENCE_METHOD,
                }
            )
            index += 1
    if len(cells) != PLANNED_CELLS:
        raise SystemExit(
            f"Refusing to plan: enumerated {len(cells)} cells, expected {PLANNED_CELLS}"
        )
    return cells


def _origin_targets(origin: str) -> list[str]:
    path = DATA_DIR / "universe" / f"universe_{origin}.csv"
    if not path.exists():
        raise SystemExit(f"Refusing to run: missing frozen universe {path}")
    frame = pd.read_csv(path)
    column = "ticker" if "ticker" in frame.columns else frame.columns[0]
    return sorted(frame[column].astype(str).tolist())


def build_plan(results_root: Path | None = None) -> dict:
    root = Path(results_root) if results_root is not None else _default_results_root()
    origins = frozen_origins()
    cache_dir = root / "source_cache"
    frozen_fits = _confirmation_source_fit_map()
    source_entries = {}
    for origin in origins:
        seed = int(runner.source_seed_for(origin))
        paths = _source_cache_paths(cache_dir, origin, seed)
        entry = {
            "origin": origin,
            "stem": paths["stem"],
            "seed": seed,
            "expected_fit_info_sha256": frozen_fits.get(origin, {}).get(
                "fit_info_sha256"
            ),
        }
        for key in ("pkl", "json", "fit_info"):
            entry[f"{key}_sha256"] = _sha256(paths[key]) if paths[key].exists() else None
        source_entries[origin] = entry
    temp_dir = root / "temp_cache"
    temp_snapshot = _temp_cache_snapshot(temp_dir)
    cells = _build_cells(root)
    try:
        origin_targets = _origin_targets(STOCK_ORIGIN)
    except SystemExit:
        origin_targets = []
    for cell in cells:
        if cell["study"] == "stocks":
            cell["n_targets_requested"] = (
                len(origin_targets) if origin_targets else None
            )
    category_map = {
        str(number): [
            cell["tag"]
            for cell in cells
            if str(number) in cell["category"].split(";")
        ]
        for number in range(1, 7)
    }
    try:
        smart_root = Path(T022_RESULTS_DIR) / "temp_cache"
        smart_temp_files = {
            name: (_sha256(smart_root / name) if (smart_root / name).exists() else None)
            for name in _temp_cache_names()
        }
        data_root = T022_DATA_DIR
        data_files = {
            name: (_sha256(data_root / name) if (data_root / name).exists() else None)
            for name in FROZEN_T022_DATA_HASHES
        }
    except OSError:
        smart_temp_files = {}
        data_files = {}
    return {
        "schema": "vangja-posterior-predictive-plan-1.0",
        "task_id": TASK_ID,
        "study": "stocks+smart_home",
        "stage": STAGE,
        "design_path": "fixed_case_studies/posterior_predictive/DESIGN.md",
        "n_cells": len(cells),
        "n_stocks_cells": len(STOCKS_CONFIGS),
        "n_smart_home_cells": len(SMART_HOME_CONFIGS) * len(SMART_HOME_SPLITS),
        "stocks_configs": list(STOCKS_CONFIGS),
        "stocks_origin": STOCK_ORIGIN,
        "stocks_seeds": list(STOCK_SEEDS),
        "stocks_source_seed": STOCK_SOURCE_SEED,
        "smart_home_configs": list(SMART_HOME_CONFIGS),
        "smart_home_splits": list(SMART_HOME_SPLITS),
        "smart_home_seed": SMART_HOME_SEED,
        "smart_home_source_seed": SMART_HOME_SOURCE_SEED,
        "horizon_days": int(stock_config.HORIZON_DAYS),
        "target_window_days": int(stock_config.TARGET_WINDOW_DAYS),
        "context_window_days": int(stock_config.CONTEXT_WINDOW_DAYS),
        "min_train_obs": int(stock_config.MIN_TRAIN_OBS),
        "origins": origins,
        "inference": {
            "method": EXPECTED_INFERENCE_METHOD,
            "n": ADVI_N,
            "samples": ADVI_SAMPLES,
            "chains": None,
            "tune": None,
            "target_accept": None,
            "nuts_sampler": None,
            "cores": CORES,
            "n_predictive_draws": N_PREDICTIVE_DRAWS,
            "label": EXPECTED_LABEL,
            "inference_class": EXPECTED_INFERENCE_CLASS,
            "distribution": EXPECTED_DISTRIBUTION,
            "includes_observation_noise": True,
            "usable_for_interval_scores": True,
        },
        "seed_policy": {
            "base_seed": int(common.BASE_SEED),
            "stocks_target_seed": (
                "runner.seed_for(0, config_index) = 42 + config_index in frozen "
                "CONFIRMATION_CONFIGS order: 42, 43, 44, 45"
            ),
            "stocks_source_seed": "runner.source_seed_for('2023-01-01') = 120042",
            "smart_home_target_seed": "FINALIST_SEEDS[0] = 42 for every smart-home cell",
            "smart_home_source_seed": "BASE_SEED = 42 (frozen temperature trace)",
            "panel_separate_from_confirmation": True,
        },
        "stock_origin_targets": origin_targets,
        "pinned_cases": {
            "category_4_stocks_tickers": list(CATEGORY_4_TICKERS),
            "category_5_stocks_tickers": list(CATEGORY_5_TICKERS),
            "category_4_smart_home_series": list(SMART_HOME_FIRST),
            "category_5_smart_home_series": list(SMART_HOME_LAST),
        },
        "categories": category_map,
        "source_cache": {
            "dir": _display_path(cache_dir),
            "entries": source_entries,
        },
        "temp_cache": {
            "dir": _display_path(temp_dir),
            "files": temp_snapshot["files"],
            "t022_originals": smart_temp_files,
        },
        "smart_home_data": {
            "dir": _display_path(T022_DATA_DIR),
            "file_digests": data_files,
        },
        "cells": cells,
    }


def plan_manifest(plan: dict, results_root: Path, config_sha: str | None = None) -> dict:
    cfg_sha = verification_code() if config_sha is None else config_sha
    data = data_digest()
    origin_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv")
    sidecar_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256")
    source_snapshot = plan["source_cache"]["entries"]
    return {
        "schema": "vangja-posterior-predictive-plan-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "study": "stocks+smart_home",
        "design": {
            "path": "fixed_case_studies/posterior_predictive/DESIGN.md",
            "sha256": design_digest(),
        },
        "plan_digest": _digest_json(plan),
        "code": {
            "stage_sha256": _sha256(STAGE_PATH),
            "runner_sha256": _sha256(RUNNER_PATH),
            "config_sha256": cfg_sha,
            "config_sha256_expected": FROZEN_CONFIG_SHA,
            "algo_sha256": _sha256(COMMON_PATH),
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
            "source_cache_digest": _digest_json(source_snapshot),
            "source_cache_expected_fit_info": {
                origin: entry["expected_fit_info_sha256"]
                for origin, entry in source_snapshot.items()
            },
            "temp_cache_files": plan["temp_cache"]["files"],
            "smart_home_data": plan["smart_home_data"],
        },
        "counts": {
            "cells": plan["n_cells"],
            "stocks_cells": plan["n_stocks_cells"],
            "smart_home_cells": plan["n_smart_home_cells"],
            "n_targets_requested": int(
                sum(
                    cell["n_targets_requested"] or 0 for cell in plan["cells"]
                )
            ),
        },
        "seed_policy": plan["seed_policy"],
        "seeds": {
            "stocks_seeds": list(STOCK_SEEDS),
            "smart_home_seed": SMART_HOME_SEED,
            "source_seeds": sorted({int(c["source_seed"]) for c in plan["cells"]}),
        },
        "inference": plan["inference"],
        "pinned_cases": plan["pinned_cases"],
        "categories": plan["categories"],
        "cells": plan["cells"],
    }


def write_plan(out_dir: Path | None = None, results_root: Path | None = None) -> dict:
    root = Path(results_root) if results_root is not None else _default_results_root()
    plan_dir = (
        Path(out_dir) if out_dir is not None else _default_artifact_dir() / "plan"
    )
    plan = build_plan(root)
    manifest = plan_manifest(plan, root)
    plan_dir.mkdir(parents=True, exist_ok=True)
    plan_path = plan_dir / "plan.json"
    manifest_path = plan_dir / "plan_manifest.json"
    _atomic_write_json(plan_path, plan)
    _atomic_write_json(manifest_path, manifest)
    print(
        f"[plan] {plan['n_cells']} posterior-predictive cells = "
        f"{plan['n_stocks_cells']} stocks + {plan['n_smart_home_cells']} smart-home -> {plan_path}"
    )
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
# Preflight
# ---------------------------------------------------------------------------


def _sealed_bundle_check() -> dict:
    base = Path(__file__).resolve().parents[1]
    names = (
        "confirmation",
        "section11",
        "section11_smart_home",
        "map_multistart",
        "historical" + "_provenance",
        "negative_control",
        "repeated_seeds",
    )
    out: dict[str, dict] = {}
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
    cov = base / "covariance_comparison"
    proc = subprocess.run(
        ["sha256sum", "-c", "DESIGN.sha256"],
        cwd=cov,
        capture_output=True,
        text=True,
        check=False,
    )
    out["covariance_comparison_design"] = {
        "ok": proc.returncode == 0,
        "checks": len([line for line in proc.stdout.splitlines() if line.strip()]),
        "returncode": proc.returncode,
        "stderr_tail": proc.stderr.strip()[-300:],
    }
    proc = subprocess.run(
        ["sha256sum", "-c", "fixed_case_studies/reaudit/SHA256SUMS"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    out["reaudit"] = {
        "ok": proc.returncode == 0,
        "checks": len([line for line in proc.stdout.splitlines() if line.strip()]),
        "returncode": proc.returncode,
        "stderr_tail": proc.stderr.strip()[-300:],
    }
    return out


def run_preflight(
    out_path: Path | None = None,
    results_root: Path | None = None,
    *,
    write: bool = True,
    check_sealed: bool = True,
) -> dict:
    root = Path(results_root) if results_root is not None else _default_results_root()
    cache_dir = root / "source_cache"
    temp_dir = root / "temp_cache"
    checks: dict[str, dict] = {}
    errors: list[str] = []

    def record(name: str, ok: bool, detail: dict | str) -> None:
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            errors.append(f"{name}: {detail}")

    try:
        design_sha = design_digest()
        record("design_sidecar", True, {"sha256": design_sha})
    except SystemExit as err:
        design_sha = None
        record("design_sidecar", False, str(err))

    config_sha = _sha256(CONFIG_PATH)
    record(
        "config_sha256",
        config_sha == FROZEN_CONFIG_SHA,
        {"actual": config_sha, "expected": FROZEN_CONFIG_SHA},
    )

    try:
        origins = frozen_origins()
        origin_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv")
        sidecar_path = PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256"
        sidecar_text = sidecar_path.read_text().strip() if sidecar_path.exists() else ""
        record(
            "confirmation_origins",
            origin_sha == FROZEN_ORIGINS_SHA
            and sidecar_text.split()[0] == FROZEN_ORIGINS_SHA
            and len(origins) == 24,
            {
                "sha256": origin_sha,
                "expected": FROZEN_ORIGINS_SHA,
                "n_origins": len(origins),
            },
        )
    except SystemExit as err:
        origins = []
        record("confirmation_origins", False, str(err))

    try:
        tree = _data_tree()
        record(
            "data_tree",
            tree["files"] == FROZEN_DATA_FILES
            and tree["bytes"] == FROZEN_DATA_BYTES
            and tree["digest"] == FROZEN_DATA_DIGEST
            and tree["sidecar_matches"]
            and tree["n_writable_files"] == 0,
            {
                "files": tree["files"],
                "bytes": tree["bytes"],
                "digest": tree["digest"],
                "digest_recipe": tree["digest_recipe"],
                "sidecar_sha256": tree["sidecar_sha256"],
                "sidecar_matches": tree["sidecar_matches"],
                "sidecar_mismatches": tree["sidecar_mismatches"],
                "n_writable_files": tree["n_writable_files"],
                "writable_files": tree["writable_files"],
                "expected_files": FROZEN_DATA_FILES,
                "expected_bytes": FROZEN_DATA_BYTES,
                "expected_digest": FROZEN_DATA_DIGEST,
            },
        )
    except SystemExit as err:
        record("data_tree", False, str(err))

    universe_sizes: dict[str, int] = {}
    universe_problems: list[str] = []
    for origin in origins:
        try:
            universe_sizes[origin] = len(_origin_targets(origin))
        except SystemExit as err:
            universe_problems.append(str(err))
    record(
        "universes",
        len(origins) == 24
        and len(universe_sizes) == 24
        and not universe_problems,
        {
            "n_universes": len(universe_sizes),
            "n_tickers_by_origin": universe_sizes,
            "n_tickers_min": min(universe_sizes.values()) if universe_sizes else None,
            "n_tickers_max": max(universe_sizes.values()) if universe_sizes else None,
            "problems": universe_problems[:6],
        },
    )

    cache_snapshot = None
    try:
        cache = _validate_source_cache(cache_dir, origins)
        cache_snapshot = cache["origins"]
        record(
            "source_cache_gspc",
            True,
            {
                "n_origins": cache["n_origins"],
                "n_files": cache["n_files"],
                "read_only": cache["read_only"],
                "origins": cache["origins"],
            },
        )
    except SystemExit as err:
        record("source_cache_gspc", False, str(err))

    temp_snapshot = None
    try:
        temp = _validate_temp_cache(temp_dir)
        temp_snapshot = temp["files"]
        record(
            "temp_cache_boston",
            True,
            {"files": temp["files"], "read_only": temp["read_only"]},
        )
    except SystemExit as err:
        record("temp_cache_boston", False, str(err))

    smart_snapshot = None
    try:
        smart = _smart_home_inputs()
        smart_snapshot = {
            "root": _display_path(smart["root"]),
            "reproduction_sha256": smart["reproduction_sha256"],
            "n_repro_rows": smart["n_repro_rows"],
            "n_units_files": smart["n_units_files"],
            "n_manifest_files": smart["n_manifest_files"],
            "finalists": smart["finalists"],
            "data": smart["data"],
            "temp_originals": smart["temp_originals"],
        }
        record(
            "smart_home_inputs",
            len(smart["finalists"]) == EXPECTED_REPRO_ROWS,
            {
                "root": smart_snapshot["root"],
                "reproduction_sha256": smart["reproduction_sha256"],
                "n_repro_rows": smart["n_repro_rows"],
                "n_units_files": smart["n_units_files"],
                "n_manifest_files": smart["n_manifest_files"],
                "data_digest": smart["data"]["digest"],
                "n_t022_temp_originals": len(smart["temp_originals"]),
            },
        )
    except SystemExit as err:
        record("smart_home_inputs", False, str(err))

    free = shutil.disk_usage(REPO_ROOT).free
    record(
        "disk_free",
        free >= MIN_FREE_BYTES,
        {"free_bytes": int(free), "min_bytes": MIN_FREE_BYTES},
    )

    sealed = _sealed_bundle_check() if check_sealed else {"skipped": {"ok": True}}
    record("sealed_bundles", all(v["ok"] for v in sealed.values()), sealed)

    status = "ok" if not errors else "failed"
    payload = {
        "schema": "vangja-posterior-predictive-preflight-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": status,
        "code_head": common.commit_sha(REPO_ROOT),
        "results_root": _display_path(root),
        "design_sha256": design_sha,
        "checks": checks,
        "errors": errors,
        "source_cache_snapshot": cache_snapshot,
        "temp_cache_snapshot": temp_snapshot,
        "smart_home_snapshot": smart_snapshot,
        "availability_preview": {
            origin: {"universe_size": size}
            for origin, size in universe_sizes.items()
        },
    }
    if out_path is not None and write:
        _atomic_write_json(Path(out_path), payload)
    if errors:
        raise SystemExit(
            "Preflight failed; STOP BLOCKED (do not fit):\n  " + "\n  ".join(errors)
        )
    return payload


# ---------------------------------------------------------------------------
# Cell validation, fit and resume
# ---------------------------------------------------------------------------


def _canonical_fit_info_digest(fit_info: dict) -> str:
    return _digest_json(fit_info or {})


def _validate_uncertainty_contract(
    model,
    uncertainty: dict,
    root: Path,
    *,
    tag: str,
    target_seed: int,
) -> dict:
    method = getattr(model, "method", None)
    trace = getattr(model, "trace", None)
    if method != EXPECTED_INFERENCE_METHOD:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: method {method!r} "
            f"!= {EXPECTED_INFERENCE_METHOD!r}"
        )
    if trace is None:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: model.trace is None"
        )
    posterior = trace.posterior
    sigma_present = "sigma" in posterior.data_vars
    if not sigma_present:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: sigma missing from posterior trace"
        )
    if {"chain", "draw"} - set(posterior.sizes):
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: posterior lacks chain/draw dims"
        )
    n_chains = int(posterior.sizes["chain"])
    n_posterior_draws = int(posterior.sizes["draw"])
    label = common.posterior_predictive_label(model)
    inference_cls = common.inference_class(method)
    if label != EXPECTED_LABEL:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: label {label!r}"
        )
    if inference_cls != EXPECTED_INFERENCE_CLASS:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: inference_class {inference_cls!r}"
        )
    if not isinstance(uncertainty, dict):
        raise TypeError(
            f"posterior-predictive contract mismatch for {tag}: missing uncertainty block"
        )
    for key, expected in (
        ("inference_method", EXPECTED_INFERENCE_METHOD),
        ("inference_class", EXPECTED_INFERENCE_CLASS),
        ("posterior_predictive_label", EXPECTED_LABEL),
        ("includes_observation_noise", True),
        ("usable_for_interval_scores", True),
    ):
        if uncertainty.get(key) != expected:
            raise RuntimeError(
                f"posterior-predictive contract mismatch for {tag}: uncertainty.{key} "
                f"{uncertainty.get(key)!r} != {expected!r}"
            )
    files = uncertainty.get("files") or {}
    entry = files.get("predictive_draws")
    if not entry:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: no predictive_draws file"
        )
    draw_path = root / entry["path"]
    with np.load(draw_path) as payload:
        npz_label = str(payload["label"])
        npz_method = str(payload["inference_method"])
        npz_class = str(payload["inference_class"])
        npz_distribution = str(payload["distribution"])
        noise = bool(payload["includes_observation_noise"])
        usable = bool(payload["usable_for_interval_scores"])
        draws = np.asarray(payload["draws"])
        n_available = int(payload["n_available_draws"])
        subsampled = bool(payload["draws_subsampled"])
    if npz_label != EXPECTED_LABEL:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: npz label {npz_label!r}"
        )
    if npz_method != EXPECTED_INFERENCE_METHOD:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: npz method {npz_method!r}"
        )
    if npz_class != EXPECTED_INFERENCE_CLASS:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: npz inference_class {npz_class!r}"
        )
    if npz_distribution != EXPECTED_DISTRIBUTION:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: distribution {npz_distribution!r}"
        )
    if noise is not True or usable is not True:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: noise/usable flags"
        )
    if draws.ndim != 3 or draws.shape[0] != N_PREDICTIVE_DRAWS:
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: draws shape {list(draws.shape)}"
        )
    if not np.isfinite(draws).all():
        raise RuntimeError(
            f"posterior-predictive contract mismatch for {tag}: non-finite draws"
        )
    expected_settings = json.dumps(
        {**SAMPLING_SETTINGS, "draw_subsample_seed": int(target_seed)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "label": npz_label,
        "inference_class": npz_class,
        "inference_method": npz_method,
        "distribution": npz_distribution,
        "includes_observation_noise": True,
        "usable_for_interval_scores": True,
        "n_draws": int(draws.shape[0]),
        "draws_shape": [int(v) for v in draws.shape],
        "posterior_n_chains": n_chains,
        "posterior_n_draws": n_posterior_draws,
        "posterior_n_available_draws": n_available,
        "draws_subsampled": subsampled,
        "sigma_present": True,
        "finite_draws": True,
        "sampling_settings": expected_settings,
    }


def _validate_manifest_identity(manifest: dict, cell: dict) -> None:
    expected = {
        "study": cell["study"],
        "stage": STAGE,
        "origin": cell["origin_or_split"],
        "config": cell["config"],
        "seed": int(cell["target_seed"]),
    }
    errors = [
        f"{key}={manifest.get(key)!r} != {value!r}"
        for key, value in expected.items()
        if manifest.get(key) != value
    ]
    uncertainty = manifest.get("uncertainty")
    if not isinstance(uncertainty, dict):
        errors.append("uncertainty block missing")
    else:
        if uncertainty.get("tag") != cell["tag"]:
            errors.append(
                f"uncertainty.tag={uncertainty.get('tag')!r} != {cell['tag']!r}"
            )
    if errors:
        raise SystemExit(
            f"Manifest validation failed for {cell['tag']}: " + "; ".join(errors)
        )


def cell_complete(root: Path, cell: dict) -> bool:
    paths = cell_paths(root, cell["tag"])
    required = (
        paths["manifest"],
        paths["units"],
        paths["forecasts"],
        paths["predictive_draws"],
        paths["source_posterior"],
        paths["per_horizon_errors"],
    )
    if not all(path.exists() for path in required):
        return False
    try:
        manifest = common.load_json(paths["manifest"])
        _validate_manifest_identity(manifest, cell)
        uncertainty = manifest.get("uncertainty")
        common.verify_uncertainty_block(uncertainty, root)
        if (
            "transferred_prior" in (uncertainty or {}).get("files", {})
            and not paths["transferred_prior"].exists()
        ):
            return False
    except Exception:  # noqa: BLE001 - any invalid checkpoint is treated as incomplete
        return False
    return True


def _fit_stocks_cell(cell: dict, root: Path, design_sha: str) -> dict:
    cfg = stock_config.CONFIGS[cell["config"]]
    origin = cell["origin_or_split"]
    seed = int(cell["target_seed"])
    universe = runner.get_universe_for_origin(origin, require_frozen=True)
    smp_train, _smp_test, stocks_train, stocks_test, availability = runner.load_origin_data(
        origin,
        universe,
        negative_control=cfg.negative_control,
        max_stocks=None,
        seed=seed,
        horizon_days=None,
    )
    stocks_train, stocks_test = runner.rescale_dataset(
        smp_train, stocks_train, stocks_test
    )
    source_model = runner.load_or_fit_source(
        smp_train,
        origin=origin,
        method="nuts",
        seed=runner.source_seed_for(origin),
        cache_dir=root / "source_cache",
        progressbar=False,
    )
    model = runner.build_target_model(cfg)
    kwargs = {
        "scaler": "maxabs",
        "method": "advi",
        "scale_mode": "complete",
        "sigma_pool_type": "individual",
        "t_scale_params": source_model.t_scale_params,
        "random_seed": seed,
        "progressbar": False,
        "n": ADVI_N,
        "samples": ADVI_SAMPLES,
    }
    if cfg.tune_method is not None:
        kwargs["idata"] = source_model.trace
    if cfg.include_context_group:
        kwargs["include_source_in_target"] = True
        kwargs["source_data"] = smp_train
    model.fit(stocks_train, **kwargs)
    horizon = int(stock_config.HORIZON_DAYS)
    pred_horizon = runner.forecast_horizon(origin, horizon, model)
    yhat = model.predict(horizon=pred_horizon)
    unit_df = common.unit_metrics(
        model,
        stocks_test,
        yhat,
        origin=origin,
        config=cfg.name,
        stage=STAGE,
    )
    unit_df["seed"] = seed
    uncertainty = common.save_uncertainty_artifacts(
        root,
        study="stocks",
        stage=STAGE,
        origin=origin,
        config=cfg.name,
        model=model,
        future_df=yhat,
        test_df=stocks_test,
        horizon=pred_horizon,
        source_idata=source_model.trace,
        source_fit_info=getattr(source_model, "fit_info", {}),
        source_method="nuts",
        n_predictive_draws=N_PREDICTIVE_DRAWS,
        seed=seed,
        tag_suffix=TAG_SUFFIX,
    )
    contract = _validate_uncertainty_contract(
        model, uncertainty, root, tag=cell["tag"], target_seed=seed
    )
    manifest = common.record_artifact(
        root,
        study="stocks",
        stage=STAGE,
        origin=origin,
        config=cfg.name,
        model=model,
        unit_df=unit_df,
        future_df=yhat,
        tag_suffix=TAG_SUFFIX,
        uncertainty=uncertainty,
        extra={
            "availability": availability,
            "source_method": "nuts",
            "source_fit_info": getattr(source_model, "fit_info", {}),
            "context": stock_config.CONTEXT_TICKER,
            "inference_method": EXPECTED_INFERENCE_METHOD,
            "advi_n": ADVI_N,
            "advi_samples": ADVI_SAMPLES,
            "n_predictive_draws": N_PREDICTIVE_DRAWS,
            "draw_subsample_seed": seed,
            "design_sha256": design_sha,
            "contract": contract,
        },
    )
    return manifest


def _load_smart_home_split(split: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = Path(T022_DATA_DIR)
    sh_path = data_dir / "smart_home_daily.csv"
    if not sh_path.exists():
        raise FileNotFoundError(f"missing frozen smart-home data {sh_path}")
    sh = pd.read_csv(sh_path, parse_dates=["ds"])
    sh = sh[sh["series"].isin(SMART_HOME_SERIES)].copy()
    train_end = pd.Timestamp(split["train_end"])
    data_end = pd.Timestamp(smart_config.DATA_END)
    train = sh[sh["ds"] < train_end]
    if split.get("train_start") is not None:
        train = train[train["ds"] >= pd.Timestamp(split["train_start"])]
    train = train.copy()
    test = sh[(sh["ds"] >= train_end) & (sh["ds"] <= data_end)].copy()
    tag = split["train_end"].replace("-", "")
    temp_path = data_dir / f"boston_temp_until_{tag}.csv"
    if not temp_path.exists():
        raise FileNotFoundError(f"missing frozen temperature data {temp_path}")
    temp = pd.read_csv(temp_path, parse_dates=["ds"])
    temp = temp[["ds", "y", "series"]].copy()
    return train, test, temp


def _fit_smart_home_cell(cell: dict, root: Path, design_sha: str) -> dict:
    cfg = smart_config.CONFIGS[cell["config"]]
    split = {
        "label": cell["origin_or_split"],
        "train_start": cell["train_start"],
        "train_end": cell["train_end"],
        "horizon": int(cell["horizon"]),
    }
    seed = int(cell["target_seed"])
    train, test, temp_train = _load_smart_home_split(split)
    temp_model = smart_runner.load_or_fit_temp_model(
        temp_train,
        split_label=split["label"],
        scaler="minmax",
        seed=SMART_HOME_SOURCE_SEED,
        cache_dir=root / "temp_cache",
        progressbar=False,
    )
    model = smart_runner.build_target_model(cfg)
    kwargs = {
        "scaler": "minmax",
        "method": "advi",
        "scale_mode": "individual",
        "sigma_pool_type": "individual",
        "t_scale_params": temp_model.t_scale_params,
        "random_seed": seed,
        "progressbar": False,
        "n": ADVI_N,
        "samples": ADVI_SAMPLES,
    }
    if cfg.tune_method is not None:
        kwargs["idata"] = temp_model.trace
    if cfg.include_context_group:
        kwargs["include_source_in_target"] = True
        kwargs["source_data"] = temp_train
    model.fit(train, **kwargs)
    horizon = int(split["horizon"])
    yhat = model.predict(horizon=horizon)
    unit_df = common.unit_metrics(
        model,
        test,
        yhat,
        origin=split["label"],
        config=cfg.name,
        stage=STAGE,
    )
    unit_df["seed"] = seed
    uncertainty = common.save_uncertainty_artifacts(
        root,
        study="smart_home",
        stage=STAGE,
        origin=split["label"],
        config=cfg.name,
        model=model,
        future_df=yhat,
        test_df=test,
        horizon=horizon,
        source_idata=temp_model.trace,
        source_fit_info=getattr(temp_model, "fit_info", {}),
        source_method="nuts",
        n_predictive_draws=N_PREDICTIVE_DRAWS,
        seed=seed,
        tag_suffix=TAG_SUFFIX,
    )
    contract = _validate_uncertainty_contract(
        model, uncertainty, root, tag=cell["tag"], target_seed=seed
    )
    manifest = common.record_artifact(
        root,
        study="smart_home",
        stage=STAGE,
        origin=split["label"],
        config=cfg.name,
        model=model,
        unit_df=unit_df,
        future_df=yhat,
        tag_suffix=TAG_SUFFIX,
        uncertainty=uncertainty,
        extra={
            "split": split,
            "temp_context_end": temp_train["ds"].max().strftime("%Y-%m-%d"),
            "horizon": horizon,
            "source_fit_info": getattr(temp_model, "fit_info", {}),
            "context": smart_config.TEMP_CITY,
            "inference_method": EXPECTED_INFERENCE_METHOD,
            "advi_n": ADVI_N,
            "advi_samples": ADVI_SAMPLES,
            "n_predictive_draws": N_PREDICTIVE_DRAWS,
            "draw_subsample_seed": seed,
            "design_sha256": design_sha,
            "contract": contract,
        },
    )
    return manifest


def _run_cell(cell: dict, root: Path, design_sha: str) -> dict:
    try:
        if cell["study"] == "stocks":
            return _fit_stocks_cell(cell, root, design_sha)
        return _fit_smart_home_cell(cell, root, design_sha)
    except Exception as err:
        common.record_failure(
            root,
            study=cell["study"],
            stage=STAGE,
            origin=cell["origin_or_split"],
            config=cell["config"],
            seed=int(cell["target_seed"]),
            error=err,
            traceback_text=traceback.format_exc(),
        )
        raise
    finally:
        common.release_fit_memory()


def _input_snapshots(root: Path) -> dict:
    origins = frozen_origins()
    data = _smart_home_data_tree()
    return {
        "source_cache": _source_cache_snapshot(root / "source_cache", origins),
        "temp_cache": _temp_cache_snapshot(root / "temp_cache"),
        "smart_home_data": {
            name: entry["sha256"] for name, entry in data["file_digests"].items()
        },
        "t022_temp_originals": {
            name: _sha256(Path(T022_RESULTS_DIR) / "temp_cache" / name)
            if (Path(T022_RESULTS_DIR) / "temp_cache" / name).exists()
            else None
            for name in _temp_cache_names()
        },
    }


def _verify_inputs_unchanged(root: Path, pre: dict) -> dict:
    post = _input_snapshots(root)
    if post != pre:
        changed = []
        for section in sorted(pre):
            if post.get(section) != pre.get(section):
                changed.append(section)
        raise SystemExit(
            "Refusing to continue: frozen read-only inputs changed during run "
            f"({', '.join(changed)}); no source/temp refit or new source file allowed"
        )
    _atomic_write_json(root / "input_snapshots_post.json", post)
    return post


def _on_sigusr1(signum, frame):  # pragma: no cover - smoke/requeue path
    _STOP_REQUESTED["value"] = True


def run(
    results_root: Path | None = None,
    *,
    tags: list[str] | None = None,
    configs: list[str] | None = None,
    splits: list[str] | None = None,
    studies: list[str] | None = None,
    max_new_cells: int | None = None,
    progress_file: Path | None = None,
    progressbar: bool = False,
) -> int:
    root = Path(results_root) if results_root is not None else _default_results_root()
    root.mkdir(parents=True, exist_ok=True)
    design_sha = design_digest()
    payload = run_preflight(
        out_path=None,
        results_root=root,
        write=False,
    )
    plan = build_plan(root)
    pre = _input_snapshots(root)
    if pre["source_cache"]["origins"] != (payload["source_cache_snapshot"] or {}):
        raise SystemExit(
            "Refusing to run: source cache changed between preflight and run start"
        )
    _atomic_write_json(root / "input_snapshots_pre.json", pre)
    run_context = {
        "argv": list(sys.argv),
        "thread_env": _thread_env(),
        "commit_sha": common.commit_sha(REPO_ROOT),
        "started_at": datetime.now().isoformat(),
        "design_sha256": design_sha,
        "progressbar": bool(progressbar),
    }
    _atomic_write_json(root / "run_context.json", run_context)
    cells = list(plan["cells"])
    if tags:
        wanted = set(tags)
        cells = [cell for cell in cells if cell["tag"] in wanted]
    if configs:
        wanted = set(configs)
        cells = [cell for cell in cells if cell["config"] in wanted]
    if splits:
        wanted = set(splits)
        cells = [
            cell
            for cell in cells
            if (cell["split"] or cell["origin"]) in wanted
        ]
    if studies:
        wanted = set(studies)
        cells = [cell for cell in cells if cell["study"] in wanted]
    if tags:
        unknown = sorted(set(tags) - {c["tag"] for c in plan["cells"]})
        if unknown:
            raise SystemExit(f"Refusing to run: unknown cell tag(s): {unknown}")
    if configs:
        unknown = sorted(set(configs) - {c["config"] for c in plan["cells"]})
        if unknown:
            raise SystemExit(f"Refusing to run: unknown config(s): {unknown}")
    if splits:
        unknown = sorted(set(splits) - {c["origin_or_split"] for c in plan["cells"]})
        if unknown:
            raise SystemExit(f"Refusing to run: unknown origin/split label(s): {unknown}")
    if studies:
        unknown = sorted(set(studies) - {"stocks", "smart_home"})
        if unknown:
            raise SystemExit(f"Refusing to run: unknown study name(s): {unknown}")
    expected_cells = len(cells)
    if progress_file is not None:
        os.environ["VANGJA_PROGRESS_FILE"] = str(progress_file)
        os.environ["VANGJA_PROGRESS_TOTAL"] = str(expected_cells)
        common.progress_start(STAGE, expected_cells)
    completed_before = sum(1 for cell in cells if cell_complete(root, cell))
    print(
        f"[posterior_predictive] run dir {root} | {expected_cells} cells selected "
        f"| {completed_before} already complete",
        flush=True,
    )
    new_cells = 0
    failed = 0
    _STOP_REQUESTED["value"] = False
    signal.signal(signal.SIGUSR1, _on_sigusr1)
    for cell in cells:
        if cell_complete(root, cell):
            common.progress_tick(cell["tag"], cached=True)
            continue
        paths = cell_paths(root, cell["tag"])
        if any(
            path.exists()
            for key, path in paths.items()
            if key
            in (
                "manifest",
                "units",
                "forecasts",
                "predictive_draws",
                "source_posterior",
                "per_horizon_errors",
            )
        ):
            raise SystemExit(
                "Refusing to run: partial checkpoint artifacts for "
                f"{cell['config']} / {cell['origin_or_split']} / seed {cell['target_seed']} "
                f"({cell['tag']}); remove the incomplete checkpoint explicitly before resuming"
            )
        if max_new_cells is not None and new_cells >= max_new_cells:
            break
        started = time.time()
        try:
            _run_cell(cell, root, design_sha)
        except Exception as err:  # noqa: BLE001 - failure was recorded by _run_cell
            failed += 1
            common.progress_tick(cell["tag"], last_error=type(err).__name__)
            print(
                f"[posterior_predictive] FAILED {cell['study']} / {cell['config']} / "
                f"{cell['origin_or_split']} / seed {cell['target_seed']}: "
                f"{type(err).__name__}: {err}",
                flush=True,
            )
            common.release_fit_memory()
        else:
            if not cell_complete(root, cell):
                raise SystemExit(
                    f"Refusing to run: artifacts incomplete after fit for {cell['tag']}"
                )
            common.progress_tick(cell["tag"])
            new_cells += 1
            print(
                f"[posterior_predictive] {cell['study']} / {cell['config']} / "
                f"{cell['origin_or_split']} / seed {cell['target_seed']} :: "
                f"{time.time() - started:.1f}s",
                flush=True,
            )
            common.release_fit_memory()
        if _STOP_REQUESTED["value"]:
            _verify_inputs_unchanged(root, pre)
            common.progress_finish("interrupted", exit_code=99)
            print("[posterior_predictive] interrupted after a checkpointed cell", flush=True)
            return 99
    _verify_inputs_unchanged(root, pre)
    if max_new_cells is not None and new_cells >= max_new_cells:
        common.progress_finish("finished", stopped_after_max_new_cells=True)
        print(
            f"[posterior_predictive] stopped after {new_cells} new cell(s) "
            "(--max-new-cells); checkpointed cells are reused by --resume",
            flush=True,
        )
        return 0
    missing = [
        cell["tag"] for cell in cells if not cell_complete(root, cell)
    ]
    if missing:
        common.progress_finish("failed", missing=len(missing))
        print(f"[posterior_predictive] {len(missing)} cell(s) not complete:", flush=True)
        for item in missing[:20]:
            print(f"  - {item}", flush=True)
        return 1
    common.progress_finish("finished")
    print(
        f"[posterior_predictive] all {expected_cells} selected cells complete "
        f"({new_cells} fit in this invocation, {failed} failed, "
        f"{expected_cells - new_cells} cached/skipped)",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Categories, tables and bundle
# ---------------------------------------------------------------------------


def _categories_rows() -> list[dict]:
    return [
        {
            "category": 1,
            "requirement": "1. the selected transfer model",
            "quote": "1. the selected transfer model;",
            "status": "partial",
            "n_cells": 5,
            "n_cases": "",
            "cells_or_cases": (
                "stocks seasonal_reg_on/2023-01-01/seed42 + transfer_only/2023-01-01/seed44; "
                "smart_home main/primary/origin_apr/origin_jul seed42"
            ),
            "reason": (
                "Posterior-predictive draws (posterior_predictive, vi_meanfield, mean-field "
                "ADVI) are emitted for 4/96 frozen stocks finalist cells (one fixed origin x "
                "all four configs; 23/24 origins remain MAP-only) and 6/18 smart-home "
                "frozen-grid cells (seed 42 only; seeds 20240816 and 7 remain MAP-only; "
                "primary and origin_apr are the identical frozen split, so the six grid "
                "cells are four distinct data/config prediction sets, not independent "
                "replicates). No full-panel claim; no convergence/calibration claim."
            ),
            "evidence": (
                "index.csv rows for seasonal_reg_on, transfer_only, main; diagnostics.csv; "
                "MANIFEST.json categories"
            ),
        },
        {
            "category": 2,
            "requirement": "2. the selected non-transfer Vangja model",
            "quote": "2. the selected non-transfer Vangja model;",
            "status": "partial",
            "n_cells": 5,
            "n_cases": "",
            "cells_or_cases": (
                "stocks no_transfer/2023-01-01/seed43 + target_only/2023-01-01/seed45; "
                "smart_home no_transfer/primary/origin_apr/origin_jul seed42"
            ),
            "reason": (
                "Posterior-predictive draws are emitted for 4/96 frozen stocks finalist "
                "cells and 6/18 smart-home frozen-grid cells (same coverage as category 1; "
                "primary and origin_apr are the identical frozen split, so the six grid "
                "cells are four distinct data/config prediction sets, not independent "
                "replicates; structural transferred_prior gap for "
                "no_transfer/target_only). 23/24 stocks origins and 2/3 smart-home "
                "finalist seeds remain MAP-only."
            ),
            "evidence": (
                "index.csv rows for no_transfer, target_only; diagnostics.csv; "
                "MANIFEST.json categories"
            ),
        },
        {
            "category": 3,
            "requirement": "3. the main probabilistic baseline (where available)",
            "quote": "3. the main probabilistic baseline (where available);",
            "status": "absent",
            "n_cells": 0,
            "n_cases": 0,
            "cells_or_cases": "none",
            "reason": (
                "The frozen baselines (persistence, drift, seasonal naive, ARIMA, "
                "Holt-Winters) are classical point forecasts; no probabilistic baseline "
                "exists in the frozen design and adding one would be a protocol amendment, "
                "so none was added."
            ),
            "evidence": "fixed_case_studies/baselines.py; section11/requirements.csv category 3",
        },
        {
            "category": 4,
            "requirement": "4. representative successful-transfer cases",
            "quote": "4. representative successful-transfer cases;",
            "status": "partial",
            "n_cells": 2,
            "n_cases": 5,
            "cells_or_cases": (
                "stocks seasonal_reg_on/2023-01-01/seed42 fixed tickers "
                + ",".join(CATEGORY_4_TICKERS)
                + "; smart_home main/primary/seed42 fixed appliances "
                + ",".join(SMART_HOME_FIRST)
            ),
            "reason": (
                "illustrative fixed-index outcome-blind cases over the frozen cell's "
                "available target series (sorted included target groups excluding context; "
                "first 3 stocks tickers A/AAL/AAP and first 2 smart-home appliances "
                "Furnace 1 [kW]/Furnace 2 [kW]). Confirmation outcomes were already "
                "observed at T-012, so these are NOT outcome-selected successful-transfer "
                "cases and carry no success-transfer or transfer-strength claim."
            ),
            "evidence": "index.csv rows seasonal_reg_on__2023-01-01__seed42__posterior_predictive and main__primary__seed42__posterior_predictive",
        },
        {
            "category": 5,
            "requirement": "5. representative negative-transfer cases",
            "quote": "5. representative negative-transfer cases;",
            "status": "partial",
            "n_cells": 2,
            "n_cases": 5,
            "cells_or_cases": (
                "stocks seasonal_reg_on/2023-01-01/seed42 fixed tickers "
                + ",".join(CATEGORY_5_TICKERS)
                + "; smart_home main/primary/seed42 fixed appliances "
                + ",".join(SMART_HOME_LAST)
            ),
            "reason": (
                "illustrative fixed-index outcome-blind cases over the same defined "
                "available target series (last 3 stocks tickers ZBRA/ZION/ZTS and last 2 "
                "smart-home appliances Fridge [kW]/Wine cellar [kW]). Confirmation "
                "outcomes were already observed at T-012, so these are NOT outcome-selected "
                "negative-transfer cases and carry no negative-transfer or transfer-strength claim."
            ),
            "evidence": "index.csv rows seasonal_reg_on__2023-01-01__seed42__posterior_predictive and main__primary__seed42__posterior_predictive",
        },
        {
            "category": 6,
            "requirement": "6. a representative covariance-capable source comparison",
            "quote": "6. a representative covariance-capable source comparison.",
            "status": "absent",
            "n_cells": 0,
            "n_cases": 0,
            "cells_or_cases": "none",
            "reason": (
                "attempted; no source posterior meets the usability gate, so no covariance "
                "evidence exists (covariance_comparison/DESIGN.md sections 6-7: 0/24 usable "
                "sources; max R-hat 1.074-1.459, min ESS-bulk 4.35-37.7, 974-992/1000 "
                "tree-depth hits; pre-declared no_empirical_claim). P1-3 joint-vs-marginal "
                "comparison is out of scope and no covariance-preservation claim is made."
            ),
            "evidence": "covariance_comparison/DESIGN.md; section11/diagnostics.csv",
        },
    ]


def _temperature_source_diagnostics(path: Path) -> dict:
    try:
        import arviz as az
    except Exception as err:  # pragma: no cover - environment guard  # noqa: BLE001
        return {"error": f"{type(err).__name__}: {err}"}
    try:
        with open(path, "rb") as handle:
            idata = pickle.load(handle)
        if not hasattr(idata, "posterior"):
            return {"error": "trace has no posterior group"}
        summary = az.summary(idata)
        out: dict = {}
        for source, target in (
            ("r_hat", "max_r_hat"),
            ("ess_bulk", "min_ess_bulk"),
            ("ess_tail", "min_ess_tail"),
        ):
            if source in summary:
                values = np.asarray(summary[source], dtype=float)
                finite = values[np.isfinite(values)]
                if finite.size:
                    out[target] = float(finite.max() if target == "max_r_hat" else finite.min())
        stats = idata.sample_stats
        if "diverging" in stats:
            out["n_divergences"] = int(np.asarray(stats["diverging"]).sum())
        if "maxdepth_reached" in stats:
            out["n_max_tree_depth_hits"] = int(np.asarray(stats["maxdepth_reached"]).sum())
        if "energy" in stats:
            bfmi = np.asarray(az.bfmi(idata)["energy"].values, dtype=float)
            finite = bfmi[np.isfinite(bfmi)]
            if finite.size:
                out["min_bfmi"] = float(finite.min())
        return out
    except Exception as err:  # noqa: BLE001 - diagnostics are non-fatal and reported
        return {"error": f"{type(err).__name__}: {err}"}


def _build_index_rows(
    root: Path, plan: dict, cells_data: dict
) -> list[dict]:
    rows: list[dict] = []
    for cell in plan["cells"]:
        tag = cell["tag"]
        info = cells_data[tag]
        manifest = info["manifest"]
        uncertainty = manifest["uncertainty"]
        files = uncertainty["files"]
        pred = files["predictive_draws"]
        pred_path = root / pred["path"]
        with np.load(pred_path) as payload:
            draws = np.asarray(payload["draws"])
            n_draws = int(draws.shape[0])
            shape = [int(v) for v in draws.shape]
            npz_label = str(payload["label"])
            npz_distribution = str(payload["distribution"])
            noise = bool(payload["includes_observation_noise"])
            usable = bool(payload["usable_for_interval_scores"])
            n_available = int(payload["n_available_draws"])
            subsampled = bool(payload["draws_subsampled"])
            npz_method = str(payload["inference_method"])
            npz_class = str(payload["inference_class"])
        if npz_label != EXPECTED_LABEL or npz_method != EXPECTED_INFERENCE_METHOD:
            raise SystemExit(
                f"index.csv row {tag}: payload label/method {npz_label!r}/{npz_method!r} "
                f"!= {EXPECTED_LABEL!r}/{EXPECTED_INFERENCE_METHOD!r}"
            )
        if npz_class != EXPECTED_INFERENCE_CLASS or npz_distribution != EXPECTED_DISTRIBUTION:
            raise SystemExit(
                f"index.csv row {tag}: payload class/distribution "
                f"{npz_class!r}/{npz_distribution!r} mismatch"
            )
        if noise is not True or usable is not True:
            raise SystemExit(
                f"index.csv row {tag}: payload noise/usable flags must be true"
            )
        if n_draws != N_PREDICTIVE_DRAWS or not np.isfinite(draws).all():
            raise SystemExit(
                f"index.csv row {tag}: expected {N_PREDICTIVE_DRAWS} finite draws, got {n_draws}"
            )
        source_entry = files.get("source_posterior")
        transfer_entry = files.get("transferred_prior")
        manifest_path = cell_paths(root, tag)["manifest"]
        row = {
            "category": cell["category"],
            "study": cell["study"],
            "origin_or_split": cell["origin_or_split"],
            "config": cell["config"],
            "target_seed": int(cell["target_seed"]),
            "source_seed": int(cell["source_seed"]),
            "tag": tag,
            "inference_method": EXPECTED_INFERENCE_METHOD,
            "inference_class": EXPECTED_INFERENCE_CLASS,
            "label": EXPECTED_LABEL,
            "distribution": EXPECTED_DISTRIBUTION,
            "includes_observation_noise": True,
            "usable_for_interval_scores": True,
            "n_draws": n_draws,
            "n_available_draws": n_available,
            "draws_subsampled": subsampled,
            "sampling_settings": cell["sampling_settings"],
            "path": pred["path"],
            "sha256": pred["sha256"],
            "bytes": int(pred["bytes"]),
            "shape": json.dumps(shape, separators=(",", ":")),
            "manifest_path": f"manifest_{tag}.json",
            "manifest_sha256": _sha256(manifest_path),
            "source_posterior_path": source_entry["path"] if source_entry else "",
            "source_posterior_sha256": source_entry["sha256"] if source_entry else "",
            "transferred_prior_path": transfer_entry["path"] if transfer_entry else "",
            "transferred_prior_sha256": transfer_entry["sha256"] if transfer_entry else "",
        }
        rows.append(row)
    return rows


def _build_diagnostics_rows(
    root: Path, plan: dict, cells_data: dict
) -> list[dict]:
    source_fits = _confirmation_source_fit_map()
    temp_cache_diag: dict[str, dict] = {}
    rows: list[dict] = []
    for cell in plan["cells"]:
        tag = cell["tag"]
        manifest = cells_data[tag]["manifest"]
        uncertainty = manifest["uncertainty"]
        contract = manifest.get("extra", {}).get("contract", {})
        fit_info = manifest.get("fit_info", {})
        if cell["study"] == "stocks":
            source = source_fits.get(STOCK_ORIGIN, {})
            source_note = (
                "cached ^GSPC NUTS source reused read-only; under-mixed at frozen 2x500 "
                "settings (0/24 usable in section11/diagnostics.csv); prior moments are not "
                "a stable posterior estimate"
            )
            availability = manifest.get("extra", {}).get("availability", {})
            availability_note = (
                f"n_requested={availability.get('n_requested')}; "
                f"n_available_train_and_test={availability.get('n_available_train_and_test')}; "
                f"missing={len(availability.get('missing_from_train_or_test', []))}"
            )
            source_fields = {
                "source_fit_info_sha256": source.get("fit_info_sha256") or "",
                "source_max_r_hat": source.get("max_r_hat") or "",
                "source_min_ess_bulk": source.get("min_ess_bulk") or "",
                "source_divergences": (
                    "" if source.get("n_divergences") is None else source.get("n_divergences")
                ),
                "source_max_tree_depth_hits": (
                    ""
                    if source.get("n_max_tree_depth_hits") is None
                    else source.get("n_max_tree_depth_hits")
                ),
            }
        else:
            split = cell["origin_or_split"]
            if split not in temp_cache_diag:
                pkl_path = root / "temp_cache" / f"temp__{split}__seed{SMART_HOME_SOURCE_SEED}.pkl"
                temp_cache_diag[split] = (
                    _temperature_source_diagnostics(pkl_path) if pkl_path.exists() else {}
                )
            diag = temp_cache_diag[split]
            source_note = (
                "cached Boston-temperature NUTS trace reused read-only (no fit_info "
                "sidecar; diagnostics recomputed from the trace if available); "
                "smart-home study is retrospective/illustrative"
            )
            availability_note = f"n_series={len(SMART_HOME_SERIES)}; no availability gap"
            source_fields = {
                "source_fit_info_sha256": "",
                "source_max_r_hat": diag.get("max_r_hat", ""),
                "source_min_ess_bulk": diag.get("min_ess_bulk", ""),
                "source_divergences": diag.get("n_divergences", ""),
                "source_max_tree_depth_hits": diag.get("n_max_tree_depth_hits", ""),
            }
        rows.append(
            {
                "study": cell["study"],
                "origin_or_split": cell["origin_or_split"],
                "config": cell["config"],
                "target_seed": int(cell["target_seed"]),
                "tag": tag,
                "inference_method": EXPECTED_INFERENCE_METHOD,
                "inference_class": EXPECTED_INFERENCE_CLASS,
                "n_posterior_chains": contract.get("posterior_n_chains", ""),
                "n_posterior_draws": contract.get("posterior_n_draws", ""),
                "n_predictive_draws": contract.get("n_draws", N_PREDICTIVE_DRAWS),
                "r_hat_max": "",
                "ess_bulk_min": "",
                "ess_tail_min": "",
                "divergences": "",
                "max_tree_depth_hits": "",
                "bfmi_min": "",
                "mcmc_diagnostics_applicable": False,
                "diagnostics_note": (
                    "mean-field ADVI; diagonal variational posterior; no MCMC/R-hat/ESS/BFMI "
                    "diagnostics; fit() retains no ELBO/convergence trace; no convergence claim"
                ),
                "fit_info_path": f"manifest_{tag}.json#fit_info",
                "fit_info_sha256": _canonical_fit_info_digest(fit_info),
                **source_fields,
                "source_note": source_note,
                "warnings": json.dumps(uncertainty.get("warnings", []), separators=(",", ":")),
                "availability_note": availability_note,
            }
        )
    return rows


def _failure_rows(
    root: Path, plan: dict, complete_tags: set[str]
) -> list[dict]:
    path = root / "failures.csv"
    if not path.exists():
        return []
    raw = _read_csv_rows(path)
    tag_by_key = {
        (
            cell["study"],
            cell["origin_or_split"],
            cell["config"],
            int(cell["target_seed"]),
        ): cell["tag"]
        for cell in plan["cells"]
    }
    rows = []
    for row in raw:
        key = (
            row.get("study", ""),
            row.get("origin", ""),
            row.get("config", ""),
            int(float(row.get("seed", "-1"))),
        )
        tag = tag_by_key.get(key)
        superseded = bool(tag and tag in complete_tags)
        rows.append({**row, "superseded": superseded})
    return rows


def build_tables(root: Path, plan: dict) -> dict:
    root = Path(root)
    missing = [
        cell["tag"] for cell in plan["cells"] if not cell_complete(root, cell)
    ]
    if missing:
        raise SystemExit(
            "Refusing to collect: missing/incomplete planned cell(s): "
            + ", ".join(missing[:10])
        )
    cells_data: dict[str, dict] = {}
    for cell in plan["cells"]:
        tag = cell["tag"]
        manifest_path = cell_paths(root, tag)["manifest"]
        manifest = common.load_json(manifest_path)
        _validate_manifest_identity(manifest, cell)
        uncertainty = manifest["uncertainty"]
        common.verify_uncertainty_block(uncertainty, root)
        files = uncertainty["files"]
        for role in ("predictive_draws", "source_posterior", "per_horizon_errors"):
            if role not in files:
                raise SystemExit(
                    f"cell {tag}: missing uncertainty role {role}"
                )
        if (cell["config"] in ("seasonal_reg_on", "transfer_only", "main")) and (
            "transferred_prior" not in files
        ):
            raise SystemExit(f"cell {tag}: missing transferred_prior for transfer config")
        if (cell["config"] in ("no_transfer", "target_only")) and (
            "transferred_prior" in files
        ):
            raise SystemExit(f"cell {tag}: unexpected transferred_prior for no-transfer config")
        cells_data[tag] = {"manifest": manifest, "path": manifest_path}
    index_rows = _build_index_rows(root, plan, cells_data)
    diagnostics_rows = _build_diagnostics_rows(root, plan, cells_data)
    categories_rows = _categories_rows()
    complete_tags = {cell["tag"] for cell in plan["cells"]}
    failures_rows = _failure_rows(root, plan, complete_tags)
    return {
        "categories": categories_rows,
        "index": index_rows,
        "diagnostics": diagnostics_rows,
        "failures": failures_rows,
        "cells_data": cells_data,
    }


def _availability_summary(root: Path, plan: dict) -> dict:
    per_origin: dict[str, dict] = {}
    for cell in plan["cells"]:
        if cell["study"] != "stocks":
            continue
        manifest = common.load_json(cell_paths(root, cell["tag"])["manifest"])
        availability = manifest.get("extra", {}).get("availability", {})
        per_origin[cell["origin_or_split"]] = availability
    missing_distinct: set[str] = set()
    for entry in per_origin.values():
        missing_distinct.update(entry.get("missing_from_train_or_test", []))
    return {
        "stocks_per_origin": per_origin,
        "stocks_missing_distinct": sorted(missing_distinct),
        "stocks_missing_distinct_count": len(missing_distinct),
        "smart_home_series": list(SMART_HOME_SERIES),
    }


def _manifest_payload(
    root: Path,
    bundle: Path,
    plan: dict,
    tables: dict,
    design_sha: str,
) -> dict:
    index_rows = tables["index"]
    cells_data = tables["cells_data"]
    fit_commits = sorted(
        {
            str(info["manifest"].get("commit", "unknown"))
            for info in cells_data.values()
        }
    )
    run_context_path = root / "run_context.json"
    run_context = (
        common.load_json(run_context_path)
        if run_context_path.exists()
        else {
            "argv": [],
            "thread_env": _thread_env(),
            "commit_sha": common.commit_sha(REPO_ROOT),
        }
    )
    payloads = {}
    for row in index_rows:
        cell = next(c for c in plan["cells"] if c["tag"] == row["tag"])
        info = cells_data[row["tag"]]
        manifest = info["manifest"]
        files = manifest["uncertainty"]["files"]
        entry = {
            "study": cell["study"],
            "origin_or_split": cell["origin_or_split"],
            "config": cell["config"],
            "target_seed": int(cell["target_seed"]),
            "path": row["path"],
            "sha256": row["sha256"],
            "bytes": int(row["bytes"]),
            "shape": json.loads(row["shape"]),
            "n_draws": int(row["n_draws"]),
            "manifest_sha256": row["manifest_sha256"],
            "files": {
                role: {
                    "path": entry["path"],
                    "sha256": entry["sha256"],
                    "bytes": int(entry["bytes"]),
                }
                for role, entry in sorted(files.items())
            },
            "aggregate": manifest.get("aggregate", {}),
            "n_units": int(manifest.get("n_units", 0)),
        }
        payloads[row["tag"]] = entry
    bundle_files = {}
    for name in sorted(BUNDLE_TABLES) + ["DESIGN.md", "DESIGN.sha256"]:
        path = bundle / name
        if path.exists():
            bundle_files[name] = _sha256(path)
    data_root = DATA_DIR
    data_info = None
    if data_root.exists():
        tree = _data_tree(data_root)
        data_info = {
            "digest": tree["digest"],
            "files": tree["files"],
            "bytes": tree["bytes"],
            "digest_recipe": tree["digest_recipe"],
            "sha256_sidecar": tree["sha256_sidecar"] if "sha256_sidecar" in tree else tree["sidecar_sha256"],
        }
    else:
        data_info = {
            "digest": FROZEN_DATA_DIGEST,
            "files": FROZEN_DATA_FILES,
            "bytes": FROZEN_DATA_BYTES,
            "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
            "absent_on_machine": True,
        }
    origins_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv")
    source_snapshot = plan["source_cache"]["entries"]
    temp_snapshot = plan["temp_cache"]["files"]
    failures_rows = tables["failures"]
    counts = {
        "cells_expected": PLANNED_CELLS,
        "cells_complete": len(index_rows),
        "cells_failed": 0,
        "stocks_cells": len(STOCKS_CONFIGS),
        "smart_home_cells": len(SMART_HOME_CONFIGS) * len(SMART_HOME_SPLITS),
        "payload_rows": len(index_rows),
        "categories": 6,
        "category_status_counts": {
            status: sum(1 for row in tables["categories"] if row["status"] == status)
            for status in ("satisfied", "partial", "absent")
        },
        "failures_rows_raw": len(failures_rows),
        "superseded_failure_rows": sum(
            1 for row in failures_rows if str(row.get("superseded", "")).lower() == "true"
        ),
        "units_total": sum(int(info["manifest"].get("n_units", 0)) for info in cells_data.values()),
        "units_scored": sum(
            int(info["manifest"].get("aggregate", {}).get("n_units", 0))
            for info in cells_data.values()
        ),
        "units_excluded": sum(
            int(info["manifest"].get("aggregate", {}).get("n_excluded", 0))
            for info in cells_data.values()
        ),
    }
    seed_cells = [
        {
            "study": cell["study"],
            "origin_or_split": cell["origin_or_split"],
            "config": cell["config"],
            "target_seed": int(cell["target_seed"]),
            "source_seed": int(cell["source_seed"]),
            "tag": cell["tag"],
        }
        for cell in plan["cells"]
    ]
    return {
        "schema": "vangja-posterior-predictive-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "study": "stocks+smart_home",
        "base_sha": FROZEN_BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": common.commit_sha(REPO_ROOT),
        "fit_run_commits": fit_commits,
        "design": {
            "path": "fixed_case_studies/posterior_predictive/DESIGN.md",
            "sha256": design_sha,
        },
        "command": " ".join(run_context.get("argv", [])) or "",
        "run_context": run_context,
        "thread_env": run_context.get("thread_env", _thread_env()),
        "environment": common.environment_info(),
        "inference": {
            "method": EXPECTED_INFERENCE_METHOD,
            "n": ADVI_N,
            "samples": ADVI_SAMPLES,
            "chains": None,
            "tune": None,
            "target_accept": None,
            "nuts_sampler": None,
            "cores": CORES,
            "n_predictive_draws": N_PREDICTIVE_DRAWS,
            "label": EXPECTED_LABEL,
            "inference_class": EXPECTED_INFERENCE_CLASS,
            "distribution": EXPECTED_DISTRIBUTION,
            "includes_observation_noise": True,
            "usable_for_interval_scores": True,
        },
        "seeds": {
            "stocks_configs": list(STOCKS_CONFIGS),
            "stocks_origin": STOCK_ORIGIN,
            "stocks_target_seeds": list(STOCK_SEEDS),
            "stocks_source_seed": STOCK_SOURCE_SEED,
            "smart_home_configs": list(SMART_HOME_CONFIGS),
            "smart_home_splits": list(SMART_HOME_SPLITS),
            "smart_home_target_seed": SMART_HOME_SEED,
            "smart_home_source_seed": SMART_HOME_SOURCE_SEED,
            "policy": plan["seed_policy"],
        },
        "seed_cells": seed_cells,
        "inputs": {
            "stocks_data": data_info,
            "config_sha256": _sha256(CONFIG_PATH),
            "config_sha256_expected": FROZEN_CONFIG_SHA,
            "confirmation_origins_sha256": origins_sha,
            "confirmation_origins_expected": FROZEN_ORIGINS_SHA,
            "source_cache": source_snapshot,
            "temp_cache": temp_snapshot,
            "smart_home_data": plan["smart_home_data"],
            "frozen_bundles": {
                "confirmation_MANIFEST_sha256": (
                    _sha256(CONFIRMATION_DIR / "MANIFEST.json")
                    if (CONFIRMATION_DIR / "MANIFEST.json").exists()
                    else None
                ),
                "section11_MANIFEST_sha256": (
                    _sha256(SECTION11_DIR / "MANIFEST.json")
                    if (SECTION11_DIR / "MANIFEST.json").exists()
                    else None
                ),
                "section11_smart_home_MANIFEST_sha256": (
                    _sha256(SECTION11_SMART_HOME_DIR / "MANIFEST.json")
                    if (SECTION11_SMART_HOME_DIR / "MANIFEST.json").exists()
                    else None
                ),
                "covariance_comparison_DESIGN_sha256": (
                    _sha256(
                        Path(__file__).resolve().parents[1]
                        / "covariance_comparison"
                        / "DESIGN.md"
                    )
                    if (
                        Path(__file__).resolve().parents[1]
                        / "covariance_comparison"
                        / "DESIGN.md"
                    ).exists()
                    else None
                ),
            },
        },
        "counts": counts,
        "payloads": payloads,
        "index_rows": index_rows,
        "diagnostics_rows": len(tables["diagnostics"]),
        "categories": tables["categories"],
        "pinned_cases": plan["pinned_cases"],
        "availability": _availability_summary(root, plan),
        "failures": {
            "rows": failures_rows,
            "raw_rows": len(failures_rows),
            "cells_failed": counts["cells_failed"],
            "superseded_rows": counts["superseded_failure_rows"],
        },
        "non_claims": NON_CLAIMS,
        "fixed_point": (
            "MANIFEST.json + SHA256SUMS. MANIFEST.json hashes every committed file "
            "except README.md (which cites this MANIFEST sha256), MANIFEST.json itself "
            "and SHA256SUMS. SHA256SUMS hashes every file in this directory except "
            "itself. --check verifies the flat checksums, fixed point, DESIGN sidecar, "
            "six categories, counts, labels/settings/seeds/tags and, when the results "
            "tree is present, re-hashes every referenced payload and recomputes every "
            "table from the results tree, naming the row/cell on mismatch."
        ),
        "files": bundle_files,
    }


def _readme_text(
    manifest: dict,
    bundles_tables: dict,
    manifest_sha256: str,
) -> str:
    categories = bundles_tables["categories"]
    index_rows = bundles_tables["index"]
    diag_rows = bundles_tables["diagnostics"]
    failures_rows = bundles_tables["failures"]
    counts = manifest["counts"]
    inference = manifest["inference"]
    status_counts = ", ".join(
        f"{status} {manifest['counts']['category_status_counts'].get(status, 0)}"
        for status in ("satisfied", "partial", "absent")
    )
    lines = [
        "# Posterior-predictive finalist runs — PROTOCOL §11 (T-031 / PLAN P1-4)",
        "",
        "**Approximate mean-field ADVI posterior predictives for a fixed, pre-registered "
        "10-cell subset; partial §11 coverage, not a new confirmation run.**",
        "",
        f"MANIFEST.json sha256: `{manifest_sha256}`. Numbers in the committed CSV tables "
        "below are recomputable from those tables and name their source file; "
        "`MANIFEST.json`-recorded per-cell aggregate medians are recomputable from the "
        "machine-local results tree when it is present. `MANIFEST.json` hashes the "
        "tables and not this README (this README cites the MANIFEST sha); `SHA256SUMS` "
        "covers every file including this README and `MANIFEST.json`; `--check` verifies "
        "the fixed point.",
        "",
        "## Reproduce",
        "",
        "From the repository root (the machine-local results tree under "
        "`fixed_case_studies/stocks/results/posterior_predictive/` is needed to fit or "
        "recompute payloads; a clone verifies the committed tables, hashes and counts):",
        "",
        "```bash",
        "uv run python fixed_case_studies/stocks/10_posterior_predictive.py --preflight",
        "uv run python fixed_case_studies/stocks/10_posterior_predictive.py --plan",
        "uv run python fixed_case_studies/stocks/10_posterior_predictive.py --run --resume",
        "uv run python fixed_case_studies/stocks/10_posterior_predictive.py --collect",
        "uv run python fixed_case_studies/stocks/10_posterior_predictive.py --check",
        "```",
        "",
        "## What was run",
        "",
        f"- {counts['cells_complete']}/{counts['cells_expected']} planned cells complete "
        f"({counts['stocks_cells']} stocks + {counts['smart_home_cells']} smart-home), "
        f"{counts['payload_rows']} posterior-predictive payload row(s), "
        f"{counts['failures_rows_raw']} raw failure row(s), "
        f"{counts['units_total']} unit row(s) "
        f"({counts['units_scored']} scored / {counts['units_excluded']} excluded).",
        f"- Stocks: frozen `CONFIRMATION_CONFIGS` = {', '.join(manifest['seeds']['stocks_configs'])} "
        f"at fixed frozen confirmation origin `{manifest['seeds']['stocks_origin']}` with "
        f"target seeds {manifest['seeds']['stocks_target_seeds']} (frozen "
        f"`runner.seed_for(0, ci)`), cached `^GSPC` NUTS source seed "
        f"`{manifest['seeds']['stocks_source_seed']}` reused read-only; frozen 365-day "
        "horizon, 91-day target window, 1460-day context window, trading days only, "
        "`min_train_obs=50`; no `--max-stocks`/`--horizon-days` override.",
        f"- Smart home: frozen finalist pair {', '.join(manifest['seeds']['smart_home_configs'])} "
        f"x frozen splits {', '.join(manifest['seeds']['smart_home_splits'])}, target "
        f"seed `{manifest['seeds']['smart_home_target_seed']}` and reused temperature "
        f"source seed `{manifest['seeds']['smart_home_source_seed']}`; retrospective/"
        "illustrative; `primary` and `origin_apr` are the identical frozen split (same "
        "2016-04-01 train cutoff, same 2016-04-01..2016-12-16 test window and 260-day "
        "horizon), so their payloads are byte-identical per config "
        "(see `index.csv`) and the six smart-home grid cells are four distinct "
        "data/config prediction sets, not six independent replicates; `6/18` counts "
        "frozen-grid cells with no independence or replication claim.",
        f"- Target inference: `method={inference['method']}` (mean-field ADVI), "
        f"n={inference['n']}, samples={inference['samples']}, cores={inference['cores']}, "
        f"n_predictive_draws={inference['n_predictive_draws']}, no chains/tune/"
        "target_accept (not applicable to VI). Each cell carries "
        f"`label={inference['label']}`, `inference_class={inference['inference_class']}`, "
        f"`distribution={inference['distribution']}`, "
        f"`includes_observation_noise={inference['includes_observation_noise']}`, "
        f"`usable_for_interval_scores={inference['usable_for_interval_scores']}` — the "
        "last is the writer's observation-noise-inclusion flag, not a calibration claim, "
        "and `posterior_predictive` here means a diagonal variational approximation.",
        "- Stage label `posterior_predictive` in every cell manifest (distinct from "
        "`confirmation`/`seed_robustness`/`retrospective`); separate results tree; the "
        "24 `^GSPC` source triples and 3 temperature traces were copied read-only and "
        "gated before the first fit (no source/temperature refit; no new source file); "
        "no intentional data fetch or network (the frozen loader attempts yfinance "
        "for the 31 missing tickers as in T-021/T-030; no bytes are written and the "
        "read-only data digest is unchanged); no GPU or HPC.",
        f"- Design sha256: `{manifest['design']['sha256']}`; code head: "
        f"`{manifest['code_head_sha']}`; fit-run commits: "
        f"{', '.join(manifest['fit_run_commits'])}.",
        "",
        "## Observed tables and counts",
        "",
        "`categories.csv` (six PROTOCOL §11 categories; status counts: "
        f"{status_counts}):",
        "",
        "| category | status | cells | cases | reason |",
        "|---:|---|---:|---:|---|",
    ]
    for row in categories:
        lines.append(
            f"| {row['category']} | {row['status']} | {row['n_cells']} | "
            f"{row['n_cases']} | {row['reason']} |"
        )
    lines += [
        "",
        "`categories.csv` keeps the seven frozen DESIGN §5 fields "
        "(`category, requirement, quote, status, cells_or_cases, reason, evidence`) "
        "and adds two reporting count columns: `n_cells` = pre-registered "
        "posterior-predictive cells assigned to the category (5 each for categories "
        "1/2 = 2 stocks config cells + 3 smart-home config cells; 2 each for "
        "categories 4/5 = the pinned-case cells `seasonal_reg_on__2023-01-01__seed42` "
        "and `main__primary__seed42`; 0 for absent categories 3/6), and `n_cases` = "
        "pinned illustrative series cases (5 each for categories 4/5 = 3 stock tickers "
        "+ 2 smart-home appliances; blank for categories 1-2; 0 for absent categories "
        "3/6). The additive columns change no status, rule or category mapping.",
        "",
        "`index.csv` (one row per posterior-predictive payload; "
        f"{len(index_rows)} rows):",
        "",
        "| study | origin/split | config | target seed | source seed | draws | bytes | shape | sha256 (short) |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in index_rows:
        lines.append(
            f"| {row['study']} | {row['origin_or_split']} | {row['config']} | "
            f"{row['target_seed']} | {row['source_seed']} | {row['n_draws']} | "
            f"{row['bytes']} | `{row['shape']}` | `{str(row['sha256'])[:12]}...` |"
        )
    lines += [
        "",
        "`diagnostics.csv` (one row per fitted cell; target ADVI has no MCMC diagnostics):",
        "",
        "| study | origin/split | config | target seed | inference | posterior chains x draws | predictive draws | source note |",
        "|---|---|---|---:|---|---:|---:|---|",
    ]
    for row in diag_rows:
        lines.append(
            f"| {row['study']} | {row['origin_or_split']} | {row['config']} | "
            f"{row['target_seed']} | {row['inference_method']}/{row['inference_class']} | "
            f"{row['n_posterior_chains']} x {row['n_posterior_draws']} | "
            f"{row['n_predictive_draws']} | {row['source_note']} |"
        )
    stock_medians = []
    smart_medians = []
    for row in index_rows:
        aggregate = manifest.get("payloads", {}).get(row["tag"], {}).get("aggregate", {})
        median = aggregate.get("median")
        value = f"{float(median):.6f}" if isinstance(median, (int, float)) else "na"
        item = f"`{row['config']}/{row['origin_or_split']}` {value}"
        if row["study"] == "stocks":
            stock_medians.append(item)
        else:
            smart_medians.append(item)
    lines += [
        "",
        "`MANIFEST.json:payloads.*.aggregate` records the cell point-forecast median "
        "Relative MAE of the ADVI posterior mean: stocks "
        + ", ".join(stock_medians)
        + "; smart-home "
        + ", ".join(smart_medians)
        + ". These are point-forecast errors of the coarse ADVI mean (descriptive "
        "contrast only with the frozen confirmation MAP cell medians in "
        "`confirmation/cells.csv`; not posterior-predictive scores, calibration "
        "evidence or accuracy/ranking evidence), excluded from any cross-cell "
        "accuracy or ranking comparison or re-scoring.",
    ]
    avail = manifest["availability"]
    lines += [
        "",
        "Availability: stocks origin `2023-01-01` requested "
        f"{avail['stocks_per_origin'].get('2023-01-01', {}).get('n_requested')} tickers, "
        f"available {avail['stocks_per_origin'].get('2023-01-01', {}).get('n_available_train_and_test')}, "
        f"missing {len(avail['stocks_per_origin'].get('2023-01-01', {}).get('missing_from_train_or_test', []))} "
        "recorded (never dropped or replaced); smart-home series: "
        f"{', '.join(avail['smart_home_series'])}. Failures: "
        f"{counts['failures_rows_raw']} raw failure row(s), {counts['cells_failed']} failed cell(s), "
        f"{counts['superseded_failure_rows']} superseded; `failures.csv` has "
        f"{len(failures_rows)} row(s) (header-only when zero).",
        "",
        "## Non-claims and limits",
        "",
    ]
    for claim in manifest["non_claims"]:
        lines.append(f"- {claim}")
    lines += [
        "",
        "## Fixed point",
        "",
        manifest["fixed_point"],
        "",
    ]
    return "\n".join(lines)


def collect(
    results_root: Path | None = None,
    bundle_dir: Path | None = None,
    *,
    run_command: str | None = None,
    preflight_path: Path | None = None,
) -> dict:
    root = Path(results_root) if results_root is not None else _default_results_root()
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    design_sha = design_digest()
    verification_code()
    plan = build_plan(root)
    tables = build_tables(root, plan)
    bundle.mkdir(parents=True, exist_ok=True)
    for name in ("DESIGN.md", "DESIGN.sha256"):
        if not (bundle / name).exists():
            src = BUNDLE_DIR / name
            if src.resolve() != (bundle / name).resolve() and src.exists():
                shutil.copyfile(src, bundle / name)
    _atomic_write_csv(bundle / "categories.csv", tables["categories"], CATEGORIES_COLUMNS)
    _atomic_write_csv(bundle / "index.csv", tables["index"], INDEX_COLUMNS)
    _atomic_write_csv(
        bundle / "diagnostics.csv", tables["diagnostics"], DIAGNOSTICS_COLUMNS
    )
    _atomic_write_csv(bundle / "failures.csv", tables["failures"], FAILURE_COLUMNS)
    if run_command:
        run_context_path = root / "run_context.json"
        if run_context_path.exists():
            context = common.load_json(run_context_path)
        else:
            context = {}
        context["command"] = run_command
        _atomic_write_json(run_context_path, context)
    manifest = _manifest_payload(root, bundle, plan, tables, design_sha)
    if run_command:
        manifest["command"] = run_command
        manifest["run_context"]["command"] = run_command
    _atomic_write_json(bundle / "MANIFEST.json", manifest)
    manifest_sha = _sha256(bundle / "MANIFEST.json")
    readme = _readme_text(manifest, tables, manifest_sha)
    (bundle / "README.md").write_text(readme, encoding="utf-8")
    # SHA256SUMS covers every file in the directory except itself.
    lines = []
    for path in sorted(bundle.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha256(path)}  {path.name}")
    (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[collect] bundle {bundle} | {len(tables['index'])} index rows | "
        f"MANIFEST sha256 {manifest_sha}"
    )
    return manifest


# ---------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------


def _parse_sha256sums(path: Path) -> dict[str, str]:
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise SystemExit(f"malformed SHA256SUMS line: {line!r}")
        digest, name = parts[0], parts[1].strip()
        if name in entries:
            raise SystemExit(f"duplicate SHA256SUMS entry: {name}")
        entries[name] = digest
    return entries


def _compare_table_rows(
    committed: list[dict],
    fresh: list[dict],
    *,
    table: str,
    key_fields: tuple[str, ...],
    errors: list[str],
) -> None:
    committed_by_key = {
        tuple(str(row.get(field, "")) for field in key_fields): row for row in committed
    }
    fresh_by_key = {
        tuple(str(row.get(field, "")) for field in key_fields): row for row in fresh
    }
    if set(committed_by_key) != set(fresh_by_key):
        missing = sorted(set(fresh_by_key) - set(committed_by_key))
        extra = sorted(set(committed_by_key) - set(fresh_by_key))
        if missing:
            errors.append(f"{table} missing row(s): {missing[:5]}")
        if extra:
            errors.append(f"{table} unexpected row(s): {extra[:5]}")
    for key in sorted(set(committed_by_key) & set(fresh_by_key)):
        left = committed_by_key[key]
        right = fresh_by_key[key]
        for column in committed_by_key[key]:
            if str(left.get(column, "")) != str(right.get(column, "")):
                errors.append(
                    f"{table} row {key}: {column} {left.get(column)!r} != {right.get(column)!r}"
                )
                break


def _validate_bundle_tables(
    manifest: dict,
    tables: dict,
    plan: dict,
    errors: list[str],
) -> None:
    categories = tables["categories"]
    if len(categories) != 6:
        errors.append(f"categories.csv has {len(categories)} rows, expected 6")
    expected_status = {
        1: "partial",
        2: "partial",
        3: "absent",
        4: "partial",
        5: "partial",
        6: "absent",
    }
    expected_n_cells = {1: "5", 2: "5", 3: "0", 4: "2", 5: "2", 6: "0"}
    expected_n_cases = {1: "", 2: "", 3: "0", 4: "5", 5: "5", 6: "0"}
    for row in categories:
        try:
            category = int(float(row.get("category", "-1")))
        except ValueError:
            errors.append(f"categories.csv row has non-numeric category {row.get('category')!r}")
            continue
        status = row.get("status")
        if expected_status.get(category) != status:
            errors.append(
                f"categories.csv row {category}: status {status!r} != {expected_status.get(category)!r}"
            )
        if str(row.get("n_cells", "")) != expected_n_cells.get(category):
            errors.append(
                f"categories.csv row {category}: n_cells {row.get('n_cells')!r} != {expected_n_cells.get(category)!r}"
            )
        if str(row.get("n_cases", "")) != expected_n_cases.get(category):
            errors.append(
                f"categories.csv row {category}: n_cases {row.get('n_cases')!r} != {expected_n_cases.get(category)!r}"
            )
        for column in ("requirement", "quote", "cells_or_cases", "reason", "evidence"):
            if not str(row.get(column, "")).strip():
                errors.append(f"categories.csv row {category}: empty {column}")
    row4 = next((r for r in categories if str(r.get("category")) == "4"), {})
    row5 = next((r for r in categories if str(r.get("category")) == "5"), {})
    for ticker in CATEGORY_4_TICKERS:
        if ticker not in str(row4.get("cells_or_cases", "")):
            errors.append(f"categories.csv row 4: pinned ticker {ticker} missing")
    for ticker in CATEGORY_5_TICKERS:
        if ticker not in str(row5.get("cells_or_cases", "")):
            errors.append(f"categories.csv row 5: pinned ticker {ticker} missing")
    for series in SMART_HOME_FIRST:
        if series not in str(row4.get("cells_or_cases", "")):
            errors.append(f"categories.csv row 4: pinned appliance {series} missing")
    for series in SMART_HOME_LAST:
        if series not in str(row5.get("cells_or_cases", "")):
            errors.append(f"categories.csv row 5: pinned appliance {series} missing")
    row6 = next((r for r in categories if str(r.get("category")) == "6"), {})
    if "attempted; no source posterior meets the usability gate" not in str(
        row6.get("reason", "")
    ):
        errors.append("categories.csv row 6: frozen covariance wording missing")

    index_rows = tables["index"]
    expected_tags = [cell["tag"] for cell in plan["cells"]]
    if [row.get("tag") for row in index_rows] != expected_tags:
        errors.append(
            "index.csv tag order/set differs from the pre-registered cells: "
            f"{[row.get('tag') for row in index_rows][:3]} != {expected_tags[:3]}"
        )
    for row in index_rows:
        tag = row.get("tag", "?")
        if row.get("inference_method") != EXPECTED_INFERENCE_METHOD:
            errors.append(f"index.csv row {tag}: inference_method mismatch")
        if row.get("inference_class") != EXPECTED_INFERENCE_CLASS:
            errors.append(f"index.csv row {tag}: inference_class mismatch")
        if row.get("label") != EXPECTED_LABEL:
            errors.append(f"index.csv row {tag}: label mismatch")
        if row.get("distribution") != EXPECTED_DISTRIBUTION:
            errors.append(f"index.csv row {tag}: distribution mismatch")
        if str(row.get("includes_observation_noise")) not in ("True", "true", "1"):
            errors.append(f"index.csv row {tag}: includes_observation_noise must be true")
        if str(row.get("usable_for_interval_scores")) not in ("True", "true", "1"):
            errors.append(f"index.csv row {tag}: usable_for_interval_scores must be true")
        if int(float(row.get("n_draws", "-1"))) != N_PREDICTIVE_DRAWS:
            errors.append(f"index.csv row {tag}: n_draws != {N_PREDICTIVE_DRAWS}")
        try:
            settings = json.loads(row.get("sampling_settings", ""))
        except (TypeError, ValueError):
            errors.append(f"index.csv row {tag}: invalid sampling_settings JSON")
            settings = {}
        for key, expected in SAMPLING_SETTINGS.items():
            if settings.get(key) != expected:
                errors.append(
                    f"index.csv row {tag}: sampling_settings.{key} "
                    f"{settings.get(key)!r} != {expected!r}"
                )
        if int(settings.get("draw_subsample_seed", -1)) != int(row.get("target_seed", -2)):
            errors.append(
                f"index.csv row {tag}: sampling_settings.draw_subsample_seed mismatch"
            )
        sha = str(row.get("sha256", ""))
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            errors.append(f"index.csv row {tag}: invalid sha256")
        try:
            shape = json.loads(row.get("shape", ""))
        except (TypeError, ValueError):
            errors.append(f"index.csv row {tag}: invalid shape JSON")
            shape = []
        if len(shape) != 3 or int(shape[0]) != N_PREDICTIVE_DRAWS:
            errors.append(f"index.csv row {tag}: invalid shape {shape!r}")

    diag_rows = tables["diagnostics"]
    if [row.get("tag") for row in diag_rows] != expected_tags:
        errors.append("diagnostics.csv tag order/set differs from the pre-registered cells")
    for row in diag_rows:
        tag = row.get("tag", "?")
        if str(row.get("mcmc_diagnostics_applicable")).lower() not in ("false", "0", ""):
            errors.append(
                f"diagnostics.csv row {tag}: mcmc_diagnostics_applicable must be false"
            )
        for blank in ("r_hat_max", "ess_bulk_min", "ess_tail_min", "divergences",
                      "max_tree_depth_hits", "bfmi_min"):
            if str(row.get(blank, "")).strip() != "":
                errors.append(f"diagnostics.csv row {tag}: ADVI {blank} must be blank")
        if len(str(row.get("fit_info_sha256", ""))) != 64:
            errors.append(f"diagnostics.csv row {tag}: invalid fit_info_sha256")

    manifest_tags = [row.get("tag") for row in manifest.get("index_rows", [])]
    if manifest_tags != expected_tags:
        errors.append("MANIFEST.json index_rows tags differ from the pre-registered cells")
    if manifest.get("counts", {}).get("cells_expected") != PLANNED_CELLS:
        errors.append("MANIFEST.json counts.cells_expected mismatch")
    if manifest.get("counts", {}).get("payload_rows") != PLANNED_CELLS:
        errors.append("MANIFEST.json counts.payload_rows mismatch")
    if len(manifest.get("seed_cells", [])) != PLANNED_CELLS:
        errors.append("MANIFEST.json seed_cells count mismatch")
    for row in manifest.get("seed_cells", []):
        tag = row.get("tag", "?")
        cell = next((c for c in plan["cells"] if c["tag"] == tag), None)
        if cell is None:
            errors.append(f"MANIFEST.json seed_cells unknown tag {tag}")
            continue
        for field in ("study", "origin_or_split", "config", "target_seed", "source_seed"):
            if str(row.get(field)) != str(cell[field]):
                errors.append(f"MANIFEST.json seed_cells row {tag}: {field} mismatch")
                break
    if manifest.get("counts", {}).get("category_status_counts") != {
        "satisfied": 0,
        "partial": 4,
        "absent": 2,
    }:
        errors.append("MANIFEST.json category_status_counts mismatch")
    if not manifest.get("non_claims"):
        errors.append("MANIFEST.json non_claims missing")


def check(
    bundle_dir: Path | None = None,
    results_root: Path | None = None,
    *,
    check_sealed: bool = True,
) -> dict:
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    root = Path(results_root) if results_root is not None else _default_results_root()
    errors: list[str] = []
    if not bundle.exists():
        raise SystemExit(f"check failed: bundle directory missing {bundle}")
    sums_path = bundle / "SHA256SUMS"
    if not sums_path.exists():
        raise SystemExit(f"check failed: missing {sums_path}")
    sums = _parse_sha256sums(sums_path)
    actual_files = {
        p.name for p in bundle.iterdir() if p.is_file() and p.name != "SHA256SUMS"
    }
    if set(sums) != actual_files:
        missing = sorted(actual_files - set(sums))
        extra = sorted(set(sums) - actual_files)
        raise SystemExit(
            "check failed: SHA256SUMS file list mismatch"
            + (f"; unlisted: {missing}" if missing else "")
            + (f"; missing: {extra}" if extra else "")
        )
    for name, expected in sorted(sums.items()):
        actual = _sha256(bundle / name)
        if actual != expected:
            raise SystemExit(
                f"check failed: SHA256SUMS mismatch for {name} ({actual} != {expected})"
            )
    manifest_path = bundle / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit("check failed: MANIFEST.json missing")
    manifest = common.load_json(manifest_path)
    manifest_sha = _sha256(manifest_path)
    # Fixed point: MANIFEST.files covers DESIGN + tables, not README/MANIFEST/SHA.
    expected_manifest_files = set(BUNDLE_TABLES) | {"DESIGN.md", "DESIGN.sha256"}
    recorded_files = manifest.get("files", {})
    if set(recorded_files) != expected_manifest_files:
        errors.append(
            "MANIFEST.json files set mismatch: "
            f"{sorted(recorded_files)} != {sorted(expected_manifest_files)}"
        )
    for name, expected in sorted(recorded_files.items()):
        path = bundle / name
        if not path.exists():
            errors.append(f"MANIFEST.json file missing: {name}")
            continue
        actual = _sha256(path)
        if actual != expected:
            errors.append(f"MANIFEST.json file digest mismatch for {name}")
    try:
        design_sha = design_digest() if bundle.resolve() == BUNDLE_DIR.resolve() else (
            _sha256(bundle / "DESIGN.md")
            if _sha256(bundle / "DESIGN.md")
            == (bundle / "DESIGN.sha256").read_text().strip().split()[0]
            else ""
        )
    except SystemExit as err:
        design_sha = ""
        errors.append(str(err))
    if bundle.resolve() == BUNDLE_DIR.resolve():
        if manifest.get("design", {}).get("sha256") != design_sha:
            errors.append("MANIFEST.json design.sha256 mismatch")
    else:
        sidecar = (bundle / "DESIGN.sha256")
        if not sidecar.exists():
            errors.append("bundle DESIGN.sha256 missing")
        else:
            expected = sidecar.read_text().strip().split()[0]
            actual = _sha256(bundle / "DESIGN.md") if (bundle / "DESIGN.md").exists() else ""
            if actual != expected:
                errors.append(f"DESIGN.md does not match DESIGN.sha256 ({actual} != {expected})")
            design_sha = actual
        if manifest.get("design", {}).get("sha256") != design_sha:
            errors.append("MANIFEST.json design.sha256 mismatch")

    config_sha = _sha256(CONFIG_PATH)
    if config_sha != FROZEN_CONFIG_SHA:
        errors.append(f"config.py sha256 {config_sha} != frozen {FROZEN_CONFIG_SHA}")
    frozen_origins()
    origins_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv")
    if origins_sha != FROZEN_ORIGINS_SHA:
        errors.append("CONFIRMATION_ORIGINS.csv sha256 mismatch")
    if manifest.get("inputs", {}).get("config_sha256") != FROZEN_CONFIG_SHA:
        errors.append("MANIFEST.json config_sha256 mismatch")
    if manifest.get("inputs", {}).get("confirmation_origins_sha256") != FROZEN_ORIGINS_SHA:
        errors.append("MANIFEST.json confirmation_origins_sha256 mismatch")
    if check_sealed:
        sealed = _sealed_bundle_check()
        for name, info in sealed.items():
            if not info.get("ok"):
                errors.append(f"sealed bundle red: {name}")

    # Load committed tables and regenerate README.
    tables = {
        "categories": _read_csv_rows(bundle / "categories.csv"),
        "index": _read_csv_rows(bundle / "index.csv"),
        "diagnostics": _read_csv_rows(bundle / "diagnostics.csv"),
        "failures": _read_csv_rows(bundle / "failures.csv"),
    }
    plan = build_plan(root if root.exists() else _default_results_root())
    _validate_bundle_tables(manifest, tables, plan, errors)
    readme_path = bundle / "README.md"
    if not readme_path.exists():
        errors.append("README.md missing")
    else:
        expected_readme = _readme_text(manifest, tables, manifest_sha)
        committed_readme = readme_path.read_text(encoding="utf-8")
        if committed_readme != expected_readme:
            for index, (left, right) in enumerate(
                zip(committed_readme.splitlines(), expected_readme.splitlines()), start=1
            ):
                if left != right:
                    errors.append(
                        f"README.md line {index} differs from regenerated text: {left!r}"
                    )
                    break
            else:
                errors.append("README.md differs from regenerated text (line count)")

    results_tree_present = root.exists() and any(
        cell_complete(root, cell) for cell in plan["cells"]
    )
    cells_checked = 0
    if results_tree_present:
        try:
            fresh = build_tables(root, plan)
        except SystemExit as err:
            errors.append(str(err))
            fresh = None
        if fresh is not None:
            _compare_table_rows(
                tables["categories"],
                fresh["categories"],
                table="categories.csv",
                key_fields=("category",),
                errors=errors,
            )
            _compare_table_rows(
                tables["index"],
                fresh["index"],
                table="index.csv",
                key_fields=("tag",),
                errors=errors,
            )
            _compare_table_rows(
                tables["diagnostics"],
                fresh["diagnostics"],
                table="diagnostics.csv",
                key_fields=("tag",),
                errors=errors,
            )
            for cell in plan["cells"]:
                tag = cell["tag"]
                if not cell_complete(root, cell):
                    errors.append(f"results tree missing/incomplete cell {tag}")
                    continue
                cells_checked += 1
                manifest_cell = common.load_json(cell_paths(root, tag)["manifest"])
                _validate_manifest_identity(manifest_cell, cell)
                common.verify_uncertainty_block(manifest_cell["uncertainty"], root)
                row = next(
                    (r for r in fresh["index"] if r["tag"] == tag), None
                )
                if row is None:
                    errors.append(f"index.csv row {tag} missing from recomputed rows")
                    continue
                payload = root / row["path"]
                if not payload.exists():
                    errors.append(f"index.csv row {tag}: payload missing {row['path']}")
                elif _sha256(payload) != row["sha256"]:
                    errors.append(
                        f"index.csv row {tag}: payload sha256 mismatch"
                    )
            # Compare manifest payloads with fresh index rows.
            for row in fresh["index"]:
                entry = manifest.get("payloads", {}).get(row["tag"])
                if entry is None:
                    errors.append(f"MANIFEST.json payloads missing {row['tag']}")
                elif entry.get("sha256") != row["sha256"]:
                    errors.append(
                        f"MANIFEST.json payloads {row['tag']}: sha256 mismatch"
                    )
            pre_path = root / "input_snapshots_pre.json"
            post_path = root / "input_snapshots_post.json"
            if pre_path.exists() and post_path.exists():
                pre = common.load_json(pre_path)
                post = common.load_json(post_path)
                if pre != post:
                    errors.append("input_snapshots_pre/post differ")
                current = _input_snapshots(root)
                if current != pre:
                    errors.append("frozen read-only inputs changed vs snapshot")
            if manifest.get("counts", {}).get("cells_complete") != cells_checked:
                errors.append(
                    f"MANIFEST.json counts.cells_complete "
                    f"{manifest.get('counts', {}).get('cells_complete')} != {cells_checked}"
                )
            # Verify data input digest if data tree is present.
            if DATA_DIR.exists():
                tree = _data_tree(DATA_DIR)
                if tree["digest"] != manifest.get("inputs", {}).get("stocks_data", {}).get("digest"):
                    errors.append("MANIFEST.json stocks_data digest mismatch")
    if errors:
        raise SystemExit("check failed: " + "; ".join(errors[:20]))
    return {
        "manifest_sha256": manifest_sha,
        "results_tree_present": bool(results_tree_present),
        "cells_checked": cells_checked,
        "categories": len(tables["categories"]),
        "index_rows": len(tables["index"]),
        "diagnostics_rows": len(tables["diagnostics"]),
        "failures_rows": len(tables["failures"]),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="verify frozen inputs + cache gates")
    mode.add_argument("--plan", action="store_true", help="write plan.json + plan_manifest.json")
    mode.add_argument("--run", action="store_true", help="fit the 10 planned cells (resumable)")
    mode.add_argument("--collect", action="store_true", help="build the thin committed bundle")
    mode.add_argument("--check", action="store_true", help="verify the committed bundle")
    ap.add_argument("--resume", action="store_true", help="skip completed cells (default)")
    ap.add_argument("--plan-dir", type=Path, default=None)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--preflight-out", type=Path, default=None)
    ap.add_argument("--run-command", type=str, default=None)
    ap.add_argument("--tags", nargs="*", default=None, help="planned-cell subset for pilot/smoke only")
    ap.add_argument("--configs", nargs="*", default=None, help="planned-cell subset for pilot/smoke only")
    ap.add_argument("--splits", nargs="*", default=None, help="planned-cell subset for pilot/smoke only")
    ap.add_argument("--studies", nargs="*", default=None, help="planned-cell subset for pilot/smoke only")
    ap.add_argument("--max-new-cells", type=int, default=None)
    ap.add_argument("--progress-file", type=Path, default=None)
    ap.add_argument("--progressbar", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.preflight:
        out = args.preflight_out or (_default_artifact_dir() / "preflight.json")
        payload = run_preflight(out_path=out, results_root=args.results_root)
        print(f"[preflight] {payload['status']} -> {out}")
        return
    if args.plan:
        write_plan(out_dir=args.plan_dir, results_root=args.results_root)
        return
    if args.run:
        code = run(
            results_root=args.results_root,
            tags=args.tags,
            configs=args.configs,
            splits=args.splits,
            studies=args.studies,
            max_new_cells=args.max_new_cells,
            progress_file=args.progress_file,
            progressbar=args.progressbar,
        )
        if code != 0:
            raise SystemExit(code)
        return
    if args.collect:
        collect(
            results_root=args.results_root,
            bundle_dir=args.bundle_dir,
            run_command=args.run_command,
        )
        return
    if args.check:
        result = check(
            bundle_dir=args.bundle_dir,
            results_root=args.results_root,
        )
        print(
            f"[check] ok manifest_sha256={result['manifest_sha256']} "
            f"results_tree_present={result['results_tree_present']} "
            f"cells_checked={result['cells_checked']}"
        )
        return


if __name__ == "__main__":
    main()
