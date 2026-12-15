# ruff: noqa: N999
"""Repeated-seed robustness stage for the frozen finalists (T-030 / P1-10).

    python fixed_case_studies/stocks/09_repeated_seeds.py --preflight
    python fixed_case_studies/stocks/09_repeated_seeds.py --plan
    python fixed_case_studies/stocks/09_repeated_seeds.py --run --resume
    python fixed_case_studies/stocks/09_repeated_seeds.py --collect
    python fixed_case_studies/stocks/09_repeated_seeds.py --check

Stocks side: 288 new target MAP cells = 4 frozen ``CONFIRMATION_CONFIGS`` x 24
frozen confirmation origins x the frozen ``common.FINALIST_SEEDS`` (42,
20240816, 7), reusing the 24 cached ``^GSPC`` NUTS sources read-only (no source
fit) on the frozen data tree.  Smart-home side: the 18 existing finalist cells
(``main`` / ``no_transfer`` x 3 split labels x FINALIST_SEEDS) are read-only
inputs from the T-022 results tree and are never refitted.

Design: ``fixed_case_studies/repeated_seeds/DESIGN.md`` +
``DESIGN.sha256`` (pre-registered and verified before any fit).  This is a
descriptive seed-variability panel, not a confirmation scoring run: no
configuration is selected, ranked or re-scored, no new confirmation claim is
made, and ``save_uncertainty=False`` (no PROTOCOL §11 uncertainty set).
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
from fixed_case_studies.run_pipeline import CONFIRMATION_CONFIGS
from fixed_case_studies.stocks import config as stock_config
from fixed_case_studies.stocks import runner

STAGE = "seed_robustness"
RESULTS_STAGE = "repeated_seeds"
STUDY = "stocks"
TASK_ID = "T-030"

CONFIGS = tuple(CONFIRMATION_CONFIGS)
SEEDS = tuple(int(seed) for seed in common.FINALIST_SEEDS)
CONTEXT = stock_config.CONTEXT_TICKER
SMART_HOME_CONFIGS = ("main", "no_transfer")
SMART_HOME_SPLITS = ("primary", "origin_apr", "origin_jul")

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCKS_DIR = Path(__file__).resolve().parent
DATA_DIR = STOCKS_DIR / "data"
PROTOCOL_DIR = Path(__file__).resolve().parents[1] / "protocol"
CONFIRMATION_DIR = Path(__file__).resolve().parents[1] / "confirmation"
BUNDLE_DIR = Path(__file__).resolve().parents[1] / "repeated_seeds"
SMART_HOME_REPRO_PATH = (
    Path(__file__).resolve().parents[1]
    / "section11_smart_home"
    / "reproduction.csv"
)
DESIGN_PATH = BUNDLE_DIR / "DESIGN.md"
DESIGN_SIDECAR = BUNDLE_DIR / "DESIGN.sha256"
STAGE_PATH = Path(__file__).resolve()
CONFIG_PATH = STOCKS_DIR / "config.py"
RUNNER_PATH = STOCKS_DIR / "runner.py"
COMMON_PATH = Path(__file__).resolve().parents[1] / "common.py"

# Frozen registry / input expectations (task brief T-030).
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

PLANNED_CELLS = 24 * len(CONFIGS) * len(SEEDS)
PLANNED_SMART_HOME_CELLS = (
    len(SMART_HOME_CONFIGS) * len(SMART_HOME_SPLITS) * len(SEEDS)
)
PLANNED_REPRO_ROWS = 33

CELLS_COLUMNS = [
    "origin",
    "config",
    "seed",
    "source_seed",
    "context",
    "status",
    "n_units",
    "n_excluded",
    "n_failures",
    "median_rel_mae",
    "units_sha256",
    "manifest_sha256",
]
SUMMARY_BY_CONFIG_COLUMNS = [
    "config",
    "seed",
    "n_cells_complete",
    "n_cells_failed",
    "n_units",
    "n_excluded",
    "median_rel_mae",
    "mean_rel_mae",
    "q1_rel_mae",
    "q3_rel_mae",
    "prop_below_1",
    "config_n_origins_all_seeds_complete",
    "config_n_origins_incomplete",
    "config_n_units_multi_seed",
    "config_n_units_excluded_any_seed",
    "config_n_units_missing_any_seed",
    "config_n_units_failed_any_seed",
    "config_median_rel_mae_min",
    "config_median_rel_mae_max",
    "config_median_rel_mae_range",
    "config_unit_range_mean",
    "config_unit_range_median",
    "config_unit_range_q1",
    "config_unit_range_q3",
    "config_unit_range_max",
    "config_cell_median_range_median",
    "config_cell_median_range_max",
]
PER_ORIGIN_COLUMNS = [
    "config",
    "origin",
    "n_seeds_planned",
    "n_seeds_complete",
    "median_rel_mae_seed_42",
    "median_rel_mae_seed_20240816",
    "median_rel_mae_seed_7",
    "median_rel_mae_min",
    "median_rel_mae_max",
    "median_rel_mae_range",
    "n_units_multi_seed",
    "n_units_excluded_any_seed",
    "n_units_missing_any_seed",
    "n_units_failed_any_seed",
    "unit_range_median",
    "unit_range_max",
    "n_failures",
]
SMART_HOME_COLUMNS = [
    "row_type",
    "config",
    "split",
    "series",
    "seed",
    "excluded",
    "excluded_any",
    "n_seeds",
    "n_units",
    "n_excluded",
    "median_rel_mae",
    "mean_rel_mae",
    "q1_rel_mae",
    "q3_rel_mae",
    "prop_below_1",
    "rel_mae",
    "min_rel_mae",
    "max_rel_mae",
    "range_rel_mae",
    "cells_n",
    "cell_median_min",
    "cell_median_max",
    "cell_median_range",
    "units_sha256",
    "manifest_sha256",
]
FAILURE_RECORD_COLUMNS = [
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
BUNDLE_FAILURE_COLUMNS = FAILURE_RECORD_COLUMNS + ["superseded"]
BUNDLE_TABLES = (
    "cells.csv",
    "summary_by_config.csv",
    "per_origin_summary.csv",
    "smart_home_seed_variability.csv",
    "failures.csv",
)

NON_CLAIMS = [
    (
        "No configuration is selected, ranked or re-scored; SELECTED_CONFIG "
        "remains seasonal_reg_on and the frozen confirmation numbers are "
        "unchanged."
    ),
    (
        "This is not a new confirmation scoring run; the seed_robustness "
        "cells are a separate descriptive panel, never pooled with, joined to "
        "or substituted for the frozen confirmation seed_for cells (the target "
        "seed rule coincides with seed_for(0,0)=42 only at seasonal_reg_on / "
        "2023-01-01)."
    ),
    (
        "No posterior-predictive, calibration, coverage, PIT, CRPS, sharpness, "
        "covariance-preservation or PROTOCOL section 11 uncertainty claim is "
        "made; MAP target cells are point estimates, save_uncertainty=False "
        "and no section 11 uncertainty set is saved."
    ),
    (
        "No convergence, optimality, prior-uncertainty or posterior-stability "
        "claim is made about the inherited cached ^GSPC NUTS sources "
        "(under-mixed under the frozen 2x500 settings) or the new target MAP "
        "fits. Single-start MAP uses a deterministic, seed-independent "
        "effective initial point (the frozen analytic initvals are RV-keyed "
        "and dropped when find_MAP clones the model), so the observed zero "
        "across-seed range is a determinism/plumbing result by construction, "
        "not evidence on seed-dependent initialization, optimizer-path "
        "variability, seed stability or seed distribution, and not model "
        "uncertainty; the pre-registered DESIGN.md phrase 'seed-dependent "
        "default initial point' is recorded as an erratum/limitation and the "
        "frozen design is not edited."
    ),
    (
        "The smart-home table is retrospective/illustrative, reuses the 18 "
        "existing T-022 finalist cells read-only without refit, and its zero "
        "ranges are a prediction (contradicting the frozen section 3.11 "
        "invariance note if nonzero), not a pass gate."
    ),
    (
        "Only the three deterministic frozen seeds (42, 20240816, 7) are run; "
        "no seed-distribution, variance-component, replication-rate, "
        "stability or inferential seed claim is made."
    ),
    (
        "No data fetch, network, GPU or HPC is used; no source is refit; "
        "availability gaps are recorded and never dropped or replaced; no "
        "paper/CLAIMS.json edit."
    ),
]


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


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        pass
    try:
        return path.resolve().relative_to(_main_worktree().resolve()).as_posix()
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


def _default_smart_home_results() -> Path | None:
    candidate = (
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
    return candidate if candidate.exists() else None


# Module-level input roots (monkeypatched in tests).
SMART_HOME_RESULTS_DIR = _default_smart_home_results()


def default_results_root() -> Path:
    return runner.RESULTS_ROOT / RESULTS_STAGE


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
    path = PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv"
    if not path.exists():
        raise SystemExit(f"Refusing to run: missing frozen origins {path}")
    digest = _sha256(path)
    sidecar = (PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256").read_text().strip()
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


# ---------------------------------------------------------------------------
# Frozen source cache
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
) -> dict:
    """Hard gate: exactly 24 digest-matched ^GSPC triples, no stray files."""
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
        expected_names.update(
            paths[key].name for key in ("pkl", "json", "fit_info")
        )
    present_entries = list(cache_dir.iterdir())
    subdirs = sorted(p.name for p in present_entries if p.is_dir())
    if subdirs:
        raise SystemExit(
            "Refusing to run: unexpected directorie(s) in the ^GSPC source cache: "
            + ", ".join(subdirs[:6])
        )
    present = {p.name for p in present_entries if p.is_file()}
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
                f"{origin}: frozen seed {expected.get('seed')} != {expected_seed}"
            )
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
    return {"origins": snapshot["origins"], "n_files": len(present), "missing": []}


# ---------------------------------------------------------------------------
# Smart-home read-only inputs
# ---------------------------------------------------------------------------


def _smart_home_expected_rows() -> list[dict]:
    path = Path(SMART_HOME_REPRO_PATH)
    if not path.exists():
        raise SystemExit(
            f"Refusing to run: missing smart-home reproduction table {path}"
        )
    frame = pd.read_csv(path)
    required = {
        "config",
        "origin",
        "seed",
        "baseline_units_sha256",
        "run_units_sha256",
        "units_match",
        "run_n_failures",
        "run_n_units",
        "run_n_excluded",
    }
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(
            f"Refusing to run: smart-home reproduction.csv missing columns {sorted(missing)}"
        )
    rows = [row for _, row in frame.iterrows() if str(row["config"]) != "__summary__"]
    if len(rows) != PLANNED_REPRO_ROWS:
        raise SystemExit(
            f"Refusing to run: smart-home reproduction.csv has {len(rows)} cell "
            f"rows, expected {PLANNED_REPRO_ROWS}"
        )
    return [
        {
            "config": str(row["config"]),
            "split": str(row["origin"]),
            "seed": int(row["seed"]),
            "baseline_units_sha256": str(row["baseline_units_sha256"]),
            "run_units_sha256": str(row["run_units_sha256"]),
            "units_match": str(row["units_match"]).strip().lower() == "true",
            "run_n_failures": int(row["run_n_failures"]),
            "n_units": int(row["run_n_units"]),
            "n_excluded": int(row["run_n_excluded"]),
        }
        for row in rows
    ]


def _smart_home_inputs(smart_home_root: Path | str | None = None) -> dict:
    root = (
        Path(smart_home_root)
        if smart_home_root is not None
        else (Path(SMART_HOME_RESULTS_DIR) if SMART_HOME_RESULTS_DIR else None)
    )
    if root is None or not Path(root).exists():
        raise SystemExit(
            "Refusing to run: the read-only T-022 smart-home results tree is "
            f"missing ({root}); it holds the 33 units + 33 manifests required "
            "for the 18 finalist input cells"
        )
    root = Path(root)
    rows = _smart_home_expected_rows()
    files: dict[str, dict] = {}
    for row in rows:
        tag = common.uncertainty_tag(
            config=row["config"], origin=row["split"], seed=row["seed"]
        )
        unit_path = root / f"units_{tag}.csv"
        manifest_path = root / f"manifest_{tag}.json"
        if not unit_path.exists():
            raise SystemExit(f"Refusing to run: missing smart-home unit file {unit_path}")
        if not manifest_path.exists():
            raise SystemExit(
                f"Refusing to run: missing smart-home manifest {manifest_path}"
            )
        unit_sha = _sha256(unit_path)
        if (
            not row["units_match"]
            or row["run_n_failures"] != 0
            or unit_sha != row["baseline_units_sha256"]
            or unit_sha != row["run_units_sha256"]
        ):
            raise SystemExit(
                "Refusing to run: smart-home unit digest/failure mismatch for "
                f"{row['config']} / {row['split']} / seed {row['seed']}: "
                f"actual={unit_sha}, baseline={row['baseline_units_sha256']}, "
                f"run={row['run_units_sha256']}, failures={row['run_n_failures']}"
            )
        manifest = common.load_json(manifest_path)
        if manifest.get("config") != row["config"] or manifest.get("origin") != row["split"]:
            raise SystemExit(
                "Refusing to run: smart-home manifest identity mismatch for "
                f"{row['config']} / {row['split']} / seed {row['seed']}"
            )
        if int(manifest.get("seed", -1)) != row["seed"]:
            raise SystemExit(
                "Refusing to run: smart-home manifest seed mismatch for "
                f"{row['config']} / {row['split']} / seed {row['seed']}"
            )
        files[tag] = {
            "tag": tag,
            "config": row["config"],
            "split": row["split"],
            "seed": row["seed"],
            "units_file": unit_path.name,
            "manifest_file": manifest_path.name,
            "units_sha256": unit_sha,
            "manifest_sha256": _sha256(manifest_path),
            "n_units": row["n_units"],
            "n_excluded": row["n_excluded"],
        }
    failures_path = root / "failures.csv"
    if failures_path.exists():
        failures = pd.read_csv(failures_path)
        if len(failures) > 0:
            raise SystemExit(
                f"Refusing to run: smart-home results tree has {len(failures)} "
                f"failure row(s) in {failures_path}; expected zero"
            )
    expected_finalist = []
    for config in SMART_HOME_CONFIGS:
        for split in SMART_HOME_SPLITS:
            for seed in SEEDS:
                tag = common.uncertainty_tag(config=config, origin=split, seed=seed)
                if tag not in files:
                    raise SystemExit(
                        "Refusing to run: expected smart-home finalist input "
                        f"cell {tag} is missing from the reproduction table"
                    )
                expected_finalist.append(files[tag])
    if len(expected_finalist) != PLANNED_SMART_HOME_CELLS:
        raise SystemExit(
            f"Refusing to run: expected {PLANNED_SMART_HOME_CELLS} smart-home "
            f"finalist cells, got {len(expected_finalist)}"
        )
    expected_tags = {item["tag"] for item in expected_finalist}
    extra_units = sorted(
        p.name
        for p in root.iterdir()
        if p.is_file()
        and p.name.startswith("units_")
        and any(
            p.name.startswith(f"units_{cfg}__") for cfg in SMART_HOME_CONFIGS
        )
        and p.name[len("units_") : -len(".csv")] not in expected_tags
        and p.suffix == ".csv"
    )
    extra_manifests = sorted(
        p.name
        for p in root.iterdir()
        if p.is_file()
        and p.name.startswith("manifest_")
        and any(
            p.name.startswith(f"manifest_{cfg}__") for cfg in SMART_HOME_CONFIGS
        )
        and p.name[len("manifest_") : -len(".json")] not in expected_tags
        and p.suffix == ".json"
    )
    if extra_units or extra_manifests:
        raise SystemExit(
            "Refusing to run: unexpected finalist smart-home file(s): "
            + ", ".join((extra_units + extra_manifests)[:6])
        )
    return {
        "root": root,
        "reproduction_sha256": _sha256(Path(SMART_HOME_REPRO_PATH)),
        "rows": rows,
        "files": files,
        "finalists": expected_finalist,
    }


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def _origin_targets(origin: str, data_dir: Path | None = None) -> list[str]:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    path = root / "universe" / f"universe_{origin}.csv"
    if not path.exists():
        raise SystemExit(f"Refusing to run: missing frozen universe file {path}")
    frame = pd.read_csv(path)
    if "ticker" not in frame.columns:
        raise SystemExit(f"Refusing to run: universe file {path} has no ticker column")
    targets = sorted({str(t) for t in frame["ticker"].tolist()})
    leaks = sorted(
        set(targets)
        & (set(common.CONTEXT_SERIES) | {CONTEXT, stock_config.NEGATIVE_CONTROL_TICKER})
    )
    if leaks:
        raise SystemExit(
            f"Refusing to run: context series in target universe for {origin}: {leaks}"
        )
    return targets


def cell_tag(config: str, origin: str, seed: int) -> str:
    return common.uncertainty_tag(config=config, origin=origin, seed=int(seed))


def cell_paths(out_dir: Path, tag: str) -> dict[str, Path]:
    return {
        "manifest": out_dir / f"manifest_{tag}.json",
        "units": out_dir / f"units_{tag}.csv",
        "forecasts": out_dir / f"forecasts_{tag}.csv",
    }


def cell_complete(out_dir: Path, tag: str) -> bool:
    paths = cell_paths(out_dir, tag)
    return all(path.exists() for path in paths.values())


def build_plan(
    results_root: Path | None = None,
    *,
    include_smart_home: bool = True,
    smart_home_root: Path | str | None = None,
) -> dict:
    """Enumerate exactly 288 stocks cells + 18 smart-home inputs; no fit."""
    root = Path(results_root) if results_root is not None else default_results_root()
    origins = frozen_origins()
    origins_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv")
    if origins_sha != FROZEN_ORIGINS_SHA:
        raise SystemExit(
            "Refusing to run: frozen CONFIRMATION_ORIGINS.csv changed before plan"
        )
    origin_targets = {origin: _origin_targets(origin) for origin in origins}
    cache_dir = root / "source_cache"
    frozen_fits = _confirmation_source_fit_map()
    source_cache_entries = {}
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
        source_cache_entries[origin] = entry
    cells: list[dict] = []
    index = 0
    for config in CONFIGS:
        for origin_index, origin in enumerate(origins):
            targets = origin_targets[origin]
            for seed in SEEDS:
                tag = cell_tag(config, origin, seed)
                paths = cell_paths(root, tag)
                cells.append(
                    {
                        "cell_index": index,
                        "config": config,
                        "config_index": list(CONFIGS).index(config),
                        "origin": origin,
                        "origin_index": origin_index,
                        "seed": int(seed),
                        "source_seed": int(runner.source_seed_for(origin)),
                        "context": CONTEXT,
                        "tag": tag,
                        "targets_origin": origin,
                        "n_targets": len(targets),
                        "out_dir": _display_path(root),
                        "manifest_path": _display_path(paths["manifest"]),
                        "units_path": _display_path(paths["units"]),
                        "forecasts_path": _display_path(paths["forecasts"]),
                        "source_cache": _display_path(cache_dir),
                    }
                )
                index += 1
    if len(cells) != PLANNED_CELLS:
        raise SystemExit(
            f"Refusing to plan: enumerated {len(cells)} stocks cells, expected {PLANNED_CELLS}"
        )
    smart_home_cells: list[dict] = []
    smart_home_info = None
    if include_smart_home:
        smart_home_info = _smart_home_inputs(smart_home_root)
        for item in smart_home_info["finalists"]:
            smart_home_cells.append(
                {
                    "config": item["config"],
                    "split": item["split"],
                    "seed": int(item["seed"]),
                    "tag": item["tag"],
                    "units_file": item["units_file"],
                    "manifest_file": item["manifest_file"],
                    "units_sha256": item["units_sha256"],
                    "manifest_sha256": item["manifest_sha256"],
                }
            )
    return {
        "schema": "vangja-repeated-seeds-plan-1.0",
        "task_id": TASK_ID,
        "study": STUDY,
        "stage": STAGE,
        "design_path": "fixed_case_studies/repeated_seeds/DESIGN.md",
        "n_cells": len(cells),
        "n_configs": len(CONFIGS),
        "n_origins": len(origins),
        "n_seeds": len(SEEDS),
        "configs": list(CONFIGS),
        "origins": origins,
        "seeds": list(SEEDS),
        "horizon_days": int(stock_config.HORIZON_DAYS),
        "target_window_days": int(stock_config.TARGET_WINDOW_DAYS),
        "context_window_days": int(stock_config.CONTEXT_WINDOW_DAYS),
        "min_train_obs": int(stock_config.MIN_TRAIN_OBS),
        "context": CONTEXT,
        "source_method": "nuts",
        "stage_label": STAGE,
        "save_uncertainty": False,
        "seed_policy": {
            "base_seed": int(common.BASE_SEED),
            "origin_order": "ascending as in frozen CONFIRMATION_ORIGINS.csv",
            "config_order": list(CONFIGS),
            "seed_order": list(SEEDS),
            "cell_seed": (
                "FINALIST_SEEDS value verbatim (42, 20240816, 7), NOT "
                "seed_for(origin_index, config_index)"
            ),
            "source_seed": (
                "source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1)"
            ),
            "seed_coincidence_note": (
                "FINALIST_SEEDS[0]=42 coincides with seed_for(0,0)=42 only at "
                "(seasonal_reg_on, 2023-01-01); panels are kept separate by "
                "stage label, out_dir and manifest checks, never by disjoint seeds"
            ),
            "confirmation_panel_separate": True,
        },
        "origin_targets": origin_targets,
        "source_cache": {
            "dir": _display_path(cache_dir),
            "entries": source_cache_entries,
        },
        "cells": cells,
        "n_smart_home_cells": len(smart_home_cells),
        "smart_home_cells": smart_home_cells,
        "smart_home_inputs": (
            {
                "reproduction_sha256": smart_home_info["reproduction_sha256"],
                "root_display": _display_path(smart_home_info["root"]),
                "finalist_units_sha256": {
                    item["tag"]: item["units_sha256"]
                    for item in smart_home_info["finalists"]
                },
                "finalist_manifests_sha256": {
                    item["tag"]: item["manifest_sha256"]
                    for item in smart_home_info["finalists"]
                },
            }
            if smart_home_info is not None
            else None
        ),
    }


def plan_manifest(plan: dict, results_root: Path, config_sha: str | None = None) -> dict:
    """Deterministic gate-shaped manifest for the plan (no timestamps)."""
    cfg_sha = verification_code() if config_sha is None else config_sha
    data = data_digest()
    origin_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv")
    sidecar_sha = _sha256(PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256")
    source_snapshot = plan["source_cache"]["entries"]
    source_cache_complete = all(
        all(entry.get(f"{key}_sha256") is not None for key in ("pkl", "json", "fit_info"))
        for entry in source_snapshot.values()
    )
    return {
        "schema": "vangja-repeated-seeds-plan-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "study": STUDY,
        "design": {
            "path": "fixed_case_studies/repeated_seeds/DESIGN.md",
            "sha256": design_digest(),
        },
        "plan_digest": _digest_json(plan),
        "code": {
            "plan_code_note": (
                "the plan pins stage, runner, config and common by sha256; it is "
                "generated from and committed with that exact stage (no commit "
                "sha is recorded here because the plan commit moves HEAD)"
            ),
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
            "source_cache_complete": bool(source_cache_complete),
            "source_cache_digest": _digest_json(source_snapshot),
            "source_cache_expected_fit_info": {
                origin: entry["expected_fit_info_sha256"]
                for origin, entry in source_snapshot.items()
            },
            "smart_home": plan.get("smart_home_inputs"),
        },
        "counts": {
            "cells": plan["n_cells"],
            "configs": plan["n_configs"],
            "origins": plan["n_origins"],
            "seeds": plan["n_seeds"],
            "smart_home_cells": plan["n_smart_home_cells"],
            "planned_units_requested": int(
                sum(cell["n_targets"] for cell in plan["cells"])
            ),
        },
        "seed_policy": plan["seed_policy"],
        "seeds": {
            "finalist_seeds": list(SEEDS),
            "cell_seeds": sorted({int(cell["seed"]) for cell in plan["cells"]}),
            "source_seeds": sorted(
                {int(cell["source_seed"]) for cell in plan["cells"]}
            ),
        },
        "configs": list(CONFIGS),
        "origins": plan["origins"],
        "smart_home_cells": plan["smart_home_cells"],
        "source_cache": {
            "dir": plan["source_cache"]["dir"],
            "entries": source_snapshot,
        },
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
    print(
        f"[plan] {plan['n_cells']} stocks cells = {plan['n_configs']} configs x "
        f"{plan['n_origins']} origins x {plan['n_seeds']} seeds + "
        f"{plan['n_smart_home_cells']} smart-home input cells -> {plan_path}"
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
    proc = subprocess.run(
        ["sha256sum", "-c", "fixed_case_studies/reaudit/SHA256SUMS"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    out["reaudit"] = {
        "ok": proc.returncode == 0,
        "checks": len(lines),
        "returncode": proc.returncode,
        "stderr_tail": proc.stderr.strip()[-300:],
    }
    return out


def run_preflight(
    out_path: Path | None = None,
    results_root: Path | None = None,
    *,
    write: bool = True,
    smart_home_root: Path | str | None = None,
    check_sealed: bool = True,
) -> dict:
    """Verify every frozen input and the source-cache gate; writes preflight.json."""
    root = Path(results_root) if results_root is not None else default_results_root()
    cache_dir = root / "source_cache"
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
        sidecar_text = (
            PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256"
        ).read_text().strip()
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
            {"n_origins": len(origins), "n_files": cache["n_files"], "origins": cache["origins"]},
        )
    except SystemExit as err:
        record("source_cache_gspc", False, str(err))

    smart_snapshot = None
    try:
        smart = _smart_home_inputs(smart_home_root)
        finalist_tags = {item["tag"] for item in smart["finalists"]}
        smart_snapshot = {
            "root": _display_path(smart["root"]),
            "reproduction_sha256": smart["reproduction_sha256"],
            "n_repro_rows": len(smart["rows"]),
            "n_finalist_cells": len(smart["finalists"]),
            "finalist_cells": [
                {
                    "config": item["config"],
                    "split": item["split"],
                    "seed": int(item["seed"]),
                    "tag": item["tag"],
                    "units_sha256": item["units_sha256"],
                    "manifest_sha256": item["manifest_sha256"],
                    "n_units": int(item["n_units"]),
                    "n_excluded": int(item["n_excluded"]),
                }
                for item in smart["finalists"]
            ],
            "n_all_unit_files_verified": int(
                sum(1 for item in smart["files"].values() if item["units_sha256"])
            ),
            "n_all_manifest_files_verified": int(
                sum(1 for item in smart["files"].values() if item["manifest_sha256"])
            ),
            "all_units_sha256": {
                tag: item["units_sha256"] for tag, item in sorted(smart["files"].items())
            },
            "all_manifests_sha256": {
                tag: item["manifest_sha256"] for tag, item in sorted(smart["files"].items())
            },
        }
        record(
            "smart_home_inputs",
            len(smart["rows"]) == PLANNED_REPRO_ROWS
            and len(smart["finalists"]) == PLANNED_SMART_HOME_CELLS
            and len(finalist_tags) == PLANNED_SMART_HOME_CELLS,
            {
                "n_repro_rows": len(smart["rows"]),
                "n_finalist_cells": len(smart["finalists"]),
                "reproduction_sha256": smart["reproduction_sha256"],
                "finalist_tags": sorted(finalist_tags),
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
        "schema": "vangja-repeated-seeds-preflight-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": status,
        "code_head": common.commit_sha(REPO_ROOT),
        "results_root": _display_path(root),
        "checks": checks,
        "errors": errors,
        "availability_preview": {
            origin: {"universe_size": size}
            for origin, size in universe_sizes.items()
        },
        "source_cache_snapshot": cache_snapshot,
        "smart_home_snapshot": smart_snapshot,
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
    if "series" not in units.columns:
        raise SystemExit(f"Refusing to run: {where} has no series column")
    forbidden = (
        set(common.CONTEXT_SERIES)
        | {CONTEXT, stock_config.NEGATIVE_CONTROL_TICKER}
    )
    leaked = sorted(set(units["series"].astype(str)) & forbidden)
    if leaked:
        raise SystemExit(
            f"Refusing to run: context series in target {where}: {leaked}"
        )


def validate_manifest(
    manifest: dict,
    cell: dict,
    units: pd.DataFrame | None = None,
    targets: list[str] | None = None,
) -> None:
    tag = cell["tag"]
    identity = f"{cell['config']} / {cell['origin']} / seed {cell['seed']} ({tag})"
    if manifest.get("config") != cell["config"] or manifest.get("origin") != cell["origin"]:
        raise SystemExit(
            f"Refusing to run: identity mismatch for manifest of {identity}: "
            f"config={manifest.get('config')!r} origin={manifest.get('origin')!r}"
        )
    if manifest.get("stage") != STAGE:
        raise SystemExit(
            f"Refusing to run: stage mismatch for {identity}: "
            f"{manifest.get('stage')!r} != {STAGE!r}"
        )
    if int(manifest.get("seed", -999999)) != int(cell["seed"]):
        raise SystemExit(
            f"Refusing to run: seed mismatch for {identity}: "
            f"manifest seed {manifest.get('seed')!r} != {cell['seed']}"
        )
    extra = manifest.get("extra") or {}
    if extra.get("context") != CONTEXT:
        raise SystemExit(
            f"Refusing to run: context mismatch for {identity}: "
            f"manifest extra.context={extra.get('context')!r}, expected {CONTEXT!r}"
        )
    if extra.get("source_method") != "nuts":
        raise SystemExit(
            f"Refusing to run: source_method mismatch for {identity}: "
            f"{extra.get('source_method')!r} != 'nuts'"
        )
    availability = extra.get("availability")
    if not isinstance(availability, dict):
        raise SystemExit(
            f"Refusing to run: manifest extra.availability missing for {identity}"
        )
    for key in (
        "n_requested",
        "n_available_train_and_test",
        "missing_from_train_or_test",
    ):
        if key not in availability:
            raise SystemExit(
                f"Refusing to run: availability.{key} missing for {identity}"
            )
    if units is not None:
        validate_no_context_units(units, where=f"units for {identity}")
        for column, expected in (
            ("config", cell["config"]),
            ("origin", cell["origin"]),
            ("stage", STAGE),
        ):
            if column in units.columns:
                vals = {str(v) for v in units[column].dropna().unique()}
                if vals and vals != {expected}:
                    raise SystemExit(
                        f"Refusing to run: units column {column} mismatch for "
                        f"{identity}: {sorted(vals)} != {expected!r}"
                    )
        if "seed" in units.columns:
            vals = {int(v) for v in units["seed"].dropna().unique()}
            if vals and vals != {int(cell["seed"])}:
                raise SystemExit(
                    f"Refusing to run: units seed mismatch for {identity}: "
                    f"{sorted(vals)} != {cell['seed']}"
                )
        if "series" not in units.columns:
            raise SystemExit(f"Refusing to run: units for {identity} has no series column")
        series_list = units["series"].astype(str).tolist()
        if len(series_list) != len(set(series_list)):
            dupes = sorted({s for s in series_list if series_list.count(s) > 1})[:5]
            raise SystemExit(
                f"Refusing to run: duplicate unit series for {identity}: {dupes}"
            )
        if targets is not None:
            missing = [str(t) for t in availability.get("missing_from_train_or_test", [])]
            expected_series = set(map(str, targets)) - set(missing)
            actual_series = set(series_list)
            if actual_series != expected_series:
                raise SystemExit(
                    f"Refusing to run: units series set mismatch for {identity}: "
                    f"missing={sorted(expected_series - actual_series)[:5]}, "
                    f"extra={sorted(actual_series - expected_series)[:5]}; missing "
                    "units must be recorded in manifest extra.availability, never "
                    "silently dropped or counted as excluded"
                )
            if int(availability.get("n_requested", -1)) != len(targets):
                raise SystemExit(
                    f"Refusing to run: availability.n_requested mismatch for {identity}: "
                    f"{availability.get('n_requested')} != {len(targets)}"
                )
            if int(availability.get("n_available_train_and_test", -1)) != len(actual_series):
                raise SystemExit(
                    f"Refusing to run: availability.n_available_train_and_test mismatch "
                    f"for {identity}: {availability.get('n_available_train_and_test')} "
                    f"!= {len(actual_series)}"
                )


# ---------------------------------------------------------------------------
# Run (resumable per cell)
# ---------------------------------------------------------------------------

_STOP_REQUESTED = {"value": False}


def _on_sigusr1(signum, frame):  # pragma: no cover - smoke/requeue path
    _STOP_REQUESTED["value"] = True
    print(
        "[seed_robustness] SIGUSR1 received: finishing the current cell, "
        "flushing checkpoints and exiting 99",
        flush=True,
    )


def _verify_source_cache_unchanged(
    root: Path, origins: list[str], pre_snapshot: dict
) -> dict:
    cache_dir = root / "source_cache"
    post = _source_cache_snapshot(cache_dir, origins)
    expected_names = set()
    for origin in origins:
        paths = _source_cache_paths(
            cache_dir, origin, runner.source_seed_for(origin)
        )
        expected_names.update(
            paths[key].name for key in ("pkl", "json", "fit_info")
        )
    present = {p.name for p in cache_dir.iterdir() if p.is_file()} if cache_dir.exists() else set()
    extras = sorted(present - expected_names)
    if extras or present != expected_names or post["missing"]:
        raise SystemExit(
            "Refusing to run: the ^GSPC source cache gained/lost files during "
            f"the run (extras={extras[:6]}, missing={post['missing'][:3]})"
        )
    if post["origins"] != pre_snapshot["origins"]:
        changed = [
            origin
            for origin in origins
            if post["origins"][origin] != pre_snapshot["origins"][origin]
        ]
        raise SystemExit(
            "Refusing to run: ^GSPC source cache triples changed during the run: "
            + ", ".join(changed[:6])
        )
    _atomic_write_json(root / "source_cache_snapshot_post.json", post)
    return post


def run(
    results_root: Path | None = None,
    *,
    origins: list[str] | None = None,
    configs: list[str] | None = None,
    seeds: list[int] | None = None,
    max_new_cells: int | None = None,
    progress_file: Path | None = None,
    progressbar: bool = False,
    smart_home_root: Path | str | None = None,
) -> int:
    root = Path(results_root) if results_root is not None else default_results_root()
    root.mkdir(parents=True, exist_ok=True)
    # Hard gate before the first fit: design, frozen inputs, exact 24-triple
    # read-only source cache, smart-home inputs, sealed bundles, disk.
    payload = run_preflight(
        out_path=None,
        results_root=root,
        write=False,
        smart_home_root=smart_home_root,
    )
    plan = build_plan(root, smart_home_root=smart_home_root)
    all_origins = list(plan["origins"])
    pre_snapshot = _source_cache_snapshot(root / "source_cache", all_origins)
    if pre_snapshot["origins"] != (payload["source_cache_snapshot"] or {}):
        raise SystemExit(
            "Refusing to run: source cache changed between preflight and run start"
        )
    _atomic_write_json(root / "source_cache_snapshot_pre.json", pre_snapshot)
    selected_origins = list(origins) if origins else list(plan["origins"])
    selected_configs = list(configs) if configs else list(CONFIGS)
    selected_seeds = [int(s) for s in seeds] if seeds else list(SEEDS)
    unknown_origins = sorted(set(selected_origins) - set(plan["origins"]))
    if unknown_origins:
        raise SystemExit(f"Refusing to run: origins not in the frozen file: {unknown_origins}")
    unknown_configs = sorted(set(selected_configs) - set(CONFIGS))
    if unknown_configs:
        raise SystemExit(f"Refusing to run: configs not in the frozen finalists: {unknown_configs}")
    unknown_seeds = sorted(set(selected_seeds) - set(SEEDS))
    if unknown_seeds:
        raise SystemExit(f"Refusing to run: seeds not in FINALIST_SEEDS: {unknown_seeds}")
    cells = [
        cell
        for cell in plan["cells"]
        if cell["origin"] in selected_origins
        and cell["config"] in selected_configs
        and int(cell["seed"]) in selected_seeds
    ]
    expected_cells = len(cells)
    if progress_file is not None:
        os.environ["VANGJA_PROGRESS_FILE"] = str(progress_file)
        os.environ["VANGJA_PROGRESS_TOTAL"] = str(expected_cells)
        common.progress_start(STAGE, expected_cells)
    completed_before = sum(
        1 for cell in cells if cell_complete(root, cell["tag"])
    )
    print(
        f"[seed_robustness] run dir {root} | {expected_cells} cells selected "
        f"({len(set(selected_configs))} configs x {len(set(selected_origins))} origins "
        f"x {len(set(selected_seeds))} seeds) | {completed_before} already complete",
        flush=True,
    )
    new_cells = 0
    failed = 0
    _STOP_REQUESTED["value"] = False
    signal.signal(signal.SIGUSR1, _on_sigusr1)
    for cell in cells:
        paths = cell_paths(root, cell["tag"])
        if cell_complete(root, cell["tag"]):
            common.progress_tick(cell["tag"], cached=True)
            continue
        if paths["manifest"].exists() or paths["units"].exists() or paths["forecasts"].exists():
            raise SystemExit(
                "Refusing to run: partial checkpoint artifacts for "
                f"{cell['config']} / {cell['origin']} / seed {cell['seed']} "
                f"({cell['tag']}); remove the incomplete checkpoint explicitly before resuming"
            )
        if max_new_cells is not None and new_cells >= max_new_cells:
            break
        cfg = stock_config.CONFIGS[cell["config"]]
        targets = plan["origin_targets"][cell["origin"]]
        started = time.time()
        try:
            units_frame = runner.run_cell(
                cfg,
                cell["origin"],
                STAGE,
                targets,
                seed=int(cell["seed"]),
                source_method="nuts",
                out_dir=root,
                progressbar=progressbar,
                horizon_days=None,
                save_uncertainty=False,
            )
        except Exception as err:  # noqa: BLE001 - runner already recorded failure
            failed += 1
            print(
                f"[seed_robustness] FAILED {cell['config']} :: {cell['origin']} :: "
                f"seed {cell['seed']}: {type(err).__name__}: {err}",
                flush=True,
            )
            common.release_fit_memory()
        else:
            manifest = common.load_json(paths["manifest"])
            validate_manifest(manifest, cell, units_frame, targets)
            if not cell_complete(root, cell["tag"]):
                raise SystemExit(
                    f"Refusing to run: artifacts incomplete after run_cell for {cell['tag']}"
                )
            new_cells += 1
            print(
                f"[seed_robustness] {cell['config']} :: {cell['origin']} :: "
                f"seed {cell['seed']} :: {time.time() - started:.1f}s",
                flush=True,
            )
            common.release_fit_memory()
        if _STOP_REQUESTED["value"]:
            _verify_source_cache_unchanged(root, all_origins, pre_snapshot)
            common.progress_finish("interrupted", exit_code=99)
            print("[seed_robustness] interrupted after a checkpointed cell", flush=True)
            return 99
    _verify_source_cache_unchanged(root, all_origins, pre_snapshot)
    if max_new_cells is not None and new_cells >= max_new_cells:
        common.progress_finish("finished", stopped_after_max_new_cells=True)
        print(
            f"[seed_robustness] stopped after {new_cells} new cell(s) "
            "(--max-new-cells); checkpointed cells are reused by --resume",
            flush=True,
        )
        return 0
    missing = [
        f"{cell['config']}::{cell['origin']}::seed{cell['seed']} ({cell['tag']})"
        for cell in cells
        if not cell_complete(root, cell["tag"])
    ]
    if missing:
        common.progress_finish("failed", missing=len(missing))
        print(f"[seed_robustness] {len(missing)} cell(s) not complete:", flush=True)
        for item in missing[:20]:
            print(f"  - {item}", flush=True)
        return 1
    common.progress_finish("finished")
    print(
        f"[seed_robustness] all {expected_cells} selected cells complete "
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


def _failure_rows(out_dir: Path) -> pd.DataFrame:
    path = Path(out_dir) / "failures.csv"
    if not path.exists():
        return pd.DataFrame(columns=BUNDLE_FAILURE_COLUMNS)
    frame = pd.read_csv(path)
    for column in FAILURE_RECORD_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame


def _cell_failure_match(
    failures: pd.DataFrame, cell: dict
) -> int:
    if failures.empty:
        return 0
    mask = (
        (failures["study"].astype(str) == STUDY)
        & (failures["stage"].astype(str) == STAGE)
        & (failures["origin"].astype(str) == str(cell["origin"]))
        & (failures["config"].astype(str) == str(cell["config"]))
        & (failures["seed"].astype(int) == int(cell["seed"]))
    )
    return int(mask.sum())


def _norm_key(value) -> str:
    return "" if pd.isna(value) else str(value)


def build_smart_home_table(
    smart_home_root: Path | str | None = None,
    *,
    expected_finalists: list[dict] | None = None,
) -> pd.DataFrame:
    """Recompute the smart-home seed-variability table directly from units."""
    smart = _smart_home_inputs(smart_home_root)
    if expected_finalists is not None:
        expected_map = {
            (item["config"], item["split"], int(item["seed"])): item
            for item in expected_finalists
        }
        for item in smart["finalists"]:
            key = (item["config"], item["split"], int(item["seed"]))
            expected = expected_map.get(key)
            if expected is None:
                raise SystemExit(
                    f"Refusing to collect: smart-home finalist {item['tag']} is not in the plan"
                )
            if (
                expected.get("units_sha256") != item["units_sha256"]
                or expected.get("manifest_sha256") != item["manifest_sha256"]
            ):
                raise SystemExit(
                    f"Refusing to collect: smart-home input digest mismatch for {item['tag']}"
                )
    root = smart["root"]
    rows: list[dict] = []
    # cell rows (18)
    cell_records: dict[tuple[str, str, int], dict] = {}
    for item in smart["finalists"]:
        unit_path = root / item["units_file"]
        units = pd.read_csv(unit_path)
        validate_no_context_units(units, where=f"smart-home units {item['tag']}")
        for column, expected in (
            ("config", item["config"]),
            ("origin", item["split"]),
        ):
            if column in units.columns:
                vals = {str(v) for v in units[column].dropna().unique()}
                if vals and vals != {expected}:
                    raise SystemExit(
                        f"Refusing to collect: smart-home units {column} mismatch for {item['tag']}"
                    )
        if "seed" in units.columns:
            vals = {int(v) for v in units["seed"].dropna().unique()}
            if vals and vals != {int(item["seed"])}:
                raise SystemExit(
                    f"Refusing to collect: smart-home units seed mismatch for {item['tag']}"
                )
        agg = common.aggregate_rel_mae(units)
        row = {
            "row_type": "cell",
            "config": item["config"],
            "split": item["split"],
            "series": None,
            "seed": int(item["seed"]),
            "excluded": None,
            "excluded_any": None,
            "n_seeds": None,
            "n_units": int(agg["n_units"]),
            "n_excluded": int(agg["n_excluded"]),
            "median_rel_mae": agg["median"],
            "mean_rel_mae": agg["mean"],
            "q1_rel_mae": agg["q1"],
            "q3_rel_mae": agg["q3"],
            "prop_below_1": agg["prop_below_1"],
            "rel_mae": None,
            "min_rel_mae": None,
            "max_rel_mae": None,
            "range_rel_mae": None,
            "cells_n": None,
            "cell_median_min": None,
            "cell_median_max": None,
            "cell_median_range": None,
            "units_sha256": item["units_sha256"],
            "manifest_sha256": item["manifest_sha256"],
        }
        rows.append(row)
        cell_records[(item["config"], item["split"], int(item["seed"]))] = {
            "row": row,
            "units": units,
        }
    # series_seed (72) and series_range (24), deterministic order
    for config in SMART_HOME_CONFIGS:
        for split in SMART_HOME_SPLITS:
            seed_series: dict[str, dict[int, tuple[bool, float]]] = {}
            all_series: set[str] = set()
            for seed in SEEDS:
                rec = cell_records[(config, split, int(seed))]
                units = rec["units"]
                for _, urow in units.iterrows():
                    series = str(urow["series"])
                    all_series.add(series)
                    excluded = bool(urow["excluded"])
                    rel = urow["rel_mae"]
                    rel_val = None if excluded or pd.isna(rel) else float(rel)
                    seed_series.setdefault(series, {})[int(seed)] = (excluded, rel_val)
                    rows.append(
                        {
                            "row_type": "series_seed",
                            "config": config,
                            "split": split,
                            "series": series,
                            "seed": int(seed),
                            "excluded": excluded,
                            "excluded_any": None,
                            "n_seeds": None,
                            "n_units": None,
                            "n_excluded": None,
                            "median_rel_mae": None,
                            "mean_rel_mae": None,
                            "q1_rel_mae": None,
                            "q3_rel_mae": None,
                            "prop_below_1": None,
                            "rel_mae": rel_val,
                            "min_rel_mae": None,
                            "max_rel_mae": None,
                            "range_rel_mae": None,
                            "cells_n": None,
                            "cell_median_min": None,
                            "cell_median_max": None,
                            "cell_median_range": None,
                            "units_sha256": None,
                            "manifest_sha256": None,
                        }
                    )
            for series in sorted(all_series):
                entries = seed_series.get(series, {})
                excluded_any = any(
                    entries.get(int(seed), (False, None))[0] for seed in SEEDS
                )
                values = [
                    entries[int(seed)][1]
                    for seed in SEEDS
                    if int(seed) in entries and not entries[int(seed)][0] and entries[int(seed)][1] is not None
                ]
                n_seeds = len(values)
                min_rel = max_rel = rel_range = None
                if not excluded_any and n_seeds == len(SEEDS):
                    min_rel = min(values)
                    max_rel = max(values)
                    rel_range = max_rel - min_rel
                rows.append(
                    {
                        "row_type": "series_range",
                        "config": config,
                        "split": split,
                        "series": series,
                        "seed": None,
                        "excluded": None,
                        "excluded_any": bool(excluded_any),
                        "n_seeds": n_seeds,
                        "n_units": None,
                        "n_excluded": None,
                        "median_rel_mae": None,
                        "mean_rel_mae": None,
                        "q1_rel_mae": None,
                        "q3_rel_mae": None,
                        "prop_below_1": None,
                        "rel_mae": None,
                        "min_rel_mae": min_rel,
                        "max_rel_mae": max_rel,
                        "range_rel_mae": rel_range,
                        "cells_n": None,
                        "cell_median_min": None,
                        "cell_median_max": None,
                        "cell_median_range": None,
                        "units_sha256": None,
                        "manifest_sha256": None,
                    }
                )
    def _summary_row(
        row_type: str,
        *,
        config: str | None,
        split: str | None,
        medians: list[float],
    ) -> dict:
        vals = [float(v) for v in medians if v is not None and not pd.isna(v)]
        return {
            "row_type": row_type,
            "config": config,
            "split": split,
            "series": None,
            "seed": None,
            "excluded": None,
            "excluded_any": None,
            "n_seeds": None,
            "n_units": None,
            "n_excluded": None,
            "median_rel_mae": None,
            "mean_rel_mae": None,
            "q1_rel_mae": None,
            "q3_rel_mae": None,
            "prop_below_1": None,
            "rel_mae": None,
            "min_rel_mae": None,
            "max_rel_mae": None,
            "range_rel_mae": None,
            "cells_n": len(vals),
            "cell_median_min": min(vals) if vals else None,
            "cell_median_max": max(vals) if vals else None,
            "cell_median_range": (max(vals) - min(vals)) if vals else None,
            "units_sha256": None,
            "manifest_sha256": None,
        }

    for config in SMART_HOME_CONFIGS:
        for split in SMART_HOME_SPLITS:
            medians = [
                cell_records[(config, split, int(seed))]["row"]["median_rel_mae"]
                for seed in SEEDS
            ]
            rows.append(_summary_row("config_split", config=config, split=split, medians=medians))
    for config in SMART_HOME_CONFIGS:
        medians = [
            cell_records[(config, split, int(seed))]["row"]["median_rel_mae"]
            for split in SMART_HOME_SPLITS
            for seed in SEEDS
        ]
        rows.append(_summary_row("config", config=config, split=None, medians=medians))
    for split in SMART_HOME_SPLITS:
        medians = [
            cell_records[(config, split, int(seed))]["row"]["median_rel_mae"]
            for config in SMART_HOME_CONFIGS
            for seed in SEEDS
        ]
        rows.append(_summary_row("split", config=None, split=split, medians=medians))
    frame = pd.DataFrame(rows, columns=SMART_HOME_COLUMNS)
    if len(frame) != 125:
        raise SystemExit(
            f"Refusing to collect: smart-home table has {len(frame)} rows, expected 125"
        )
    return frame


def _validate_availability_against_confirmation(
    availability_by_origin: dict[str, dict],
    origins: list[str],
) -> dict:
    manifest_path = CONFIRMATION_DIR / "MANIFEST.json"
    if not manifest_path.exists():
        return {"confirmation_manifest_present": False}
    manifest = common.load_json(manifest_path)
    availability = manifest.get("availability") or {}
    per_origin = availability.get("per_origin") or {}
    missing_info = availability.get("missing_tickers") or {}
    for origin in origins:
        record = availability_by_origin.get(origin)
        if record is None:
            continue
        expected = per_origin.get(origin)
        if expected is None:
            raise SystemExit(
                f"Refusing to collect: confirmation MANIFEST has no availability record for {origin}"
            )
        if int(record["n_requested"]) != int(expected.get("n_requested", -1)):
            raise SystemExit(
                f"Refusing to collect: availability n_requested mismatch for {origin}: "
                f"{record['n_requested']} != {expected.get('n_requested')}"
            )
        if int(record["n_available_train_and_test"]) != int(
            expected.get("n_available_train_and_test", -1)
        ):
            raise SystemExit(
                f"Refusing to collect: availability n_available_train_and_test mismatch "
                f"for {origin}: {record['n_available_train_and_test']} != "
                f"{expected.get('n_available_train_and_test')}"
            )
        missing_list = [str(t) for t in record["missing_from_train_or_test"]]
        if len(missing_list) != int(expected.get("n_missing", -1)):
            raise SystemExit(
                f"Refusing to collect: availability n_missing mismatch for {origin}: "
                f"{len(missing_list)} != {expected.get('n_missing')}"
            )
    union = set()
    for origin in origins:
        record = availability_by_origin.get(origin)
        if record is not None:
            union.update(str(t) for t in record["missing_from_train_or_test"])
    expected_missing = missing_info.get("list")
    if expected_missing is not None and union != {str(t) for t in expected_missing}:
        raise SystemExit(
            "Refusing to collect: union of missing_from_train_or_test does not equal "
            "confirmation availability.missing_tickers.list "
            f"(actual={len(union)}, expected={len(expected_missing)})"
        )
    return {
        "confirmation_manifest_present": True,
        "matched_per_origin": True,
        "missing_distinct": len(union),
        "missing_list": sorted(union),
    }


def build_tables(
    results_root: Path | None = None,
    plan: dict | None = None,
    *,
    smart_home_root: Path | str | None = None,
    include_smart_home: bool = True,
) -> dict:
    """Recompute all summary tables from per-cell results and smart-home units."""
    root = Path(results_root) if results_root is not None else default_results_root()
    if plan is None:
        plan = build_plan(root, include_smart_home=include_smart_home, smart_home_root=smart_home_root)
    failures_raw = _failure_rows(root)
    cells_rows: list[dict] = []
    payloads: dict[str, dict] = {}
    units_by_tag: dict[str, pd.DataFrame] = {}
    availability_by_origin: dict[str, dict] = {}
    missing_artifacts: list[str] = []
    for cell in plan["cells"]:
        tag = cell["tag"]
        paths = cell_paths(root, tag)
        missing_names = [key for key, p in paths.items() if not p.exists()]
        if not missing_names:
            units = pd.read_csv(paths["units"])
            manifest = common.load_json(paths["manifest"])
            validate_manifest(
                manifest,
                cell,
                units,
                plan["origin_targets"][cell["origin"]],
            )
            validate_no_context_units(
                units, where=f"units for {cell['config']} / {cell['origin']} ({tag})"
            )
            agg = common.aggregate_rel_mae(units)
            units_sha = _sha256(paths["units"])
            manifest_sha = _sha256(paths["manifest"])
            forecasts_sha = _sha256(paths["forecasts"])
            availability = (manifest.get("extra") or {}).get("availability") or {}
            origin = str(cell["origin"])
            if origin not in availability_by_origin:
                availability_by_origin[origin] = {
                    "n_requested": int(availability.get("n_requested", 0)),
                    "n_available_train_and_test": int(
                        availability.get("n_available_train_and_test", 0)
                    ),
                    "missing_from_train_or_test": sorted(
                        str(t) for t in availability.get("missing_from_train_or_test", [])
                    ),
                }
            elif availability_by_origin[origin] != {
                "n_requested": int(availability.get("n_requested", 0)),
                "n_available_train_and_test": int(
                    availability.get("n_available_train_and_test", 0)
                ),
                "missing_from_train_or_test": sorted(
                    str(t) for t in availability.get("missing_from_train_or_test", [])
                ),
            }:
                raise SystemExit(
                    f"Refusing to collect: availability differs across cells for origin {origin} "
                    f"(cell {tag})"
                )
            cells_rows.append(
                {
                    "origin": cell["origin"],
                    "config": cell["config"],
                    "seed": int(cell["seed"]),
                    "source_seed": int(cell["source_seed"]),
                    "context": CONTEXT,
                    "status": "complete",
                    "n_units": int(agg["n_units"]),
                    "n_excluded": int(agg["n_excluded"]),
                    "n_failures": 0,
                    "median_rel_mae": agg["median"],
                    "units_sha256": units_sha,
                    "manifest_sha256": manifest_sha,
                }
            )
            payloads[tag] = {
                "config": cell["config"],
                "origin": cell["origin"],
                "seed": int(cell["seed"]),
                "source_seed": int(cell["source_seed"]),
                "context": CONTEXT,
                "status": "complete",
                "n_units": int(agg["n_units"]),
                "n_excluded": int(agg["n_excluded"]),
                "unit_rows": len(units),
                "median_rel_mae": agg["median"],
                "units_sha256": units_sha,
                "manifest_sha256": manifest_sha,
                "forecasts_sha256": forecasts_sha,
                "availability": {
                    "n_requested": int(availability.get("n_requested", 0)),
                    "n_available_train_and_test": int(
                        availability.get("n_available_train_and_test", 0)
                    ),
                    "missing_from_train_or_test": sorted(
                        str(t) for t in availability.get("missing_from_train_or_test", [])
                    ),
                },
            }
            units_by_tag[tag] = units
        else:
            n_fail = _cell_failure_match(failures_raw, cell)
            if n_fail == 0:
                missing_artifacts.append(
                    f"{tag} (missing {', '.join(missing_names)})"
                )
                continue
            cells_rows.append(
                {
                    "origin": cell["origin"],
                    "config": cell["config"],
                    "seed": int(cell["seed"]),
                    "source_seed": int(cell["source_seed"]),
                    "context": CONTEXT,
                    "status": "failed",
                    "n_units": 0,
                    "n_excluded": 0,
                    "n_failures": 1,
                    "median_rel_mae": None,
                    "units_sha256": "",
                    "manifest_sha256": "",
                }
            )
            payloads[tag] = {
                "config": cell["config"],
                "origin": cell["origin"],
                "seed": int(cell["seed"]),
                "source_seed": int(cell["source_seed"]),
                "context": CONTEXT,
                "status": "failed",
                "n_units": 0,
                "n_excluded": 0,
                "unit_rows": 0,
                "median_rel_mae": None,
                "units_sha256": "",
                "manifest_sha256": "",
                "forecasts_sha256": "",
                "availability": None,
            }
    if missing_artifacts:
        raise SystemExit(
            "Refusing to collect: planned cell(s) missing without a recorded "
            "failure row: " + "; ".join(missing_artifacts[:6])
        )
    if len(cells_rows) != PLANNED_CELLS:
        raise SystemExit(
            f"Refusing to collect: cells table has {len(cells_rows)} rows, expected {PLANNED_CELLS}"
        )
    cells = pd.DataFrame(cells_rows, columns=CELLS_COLUMNS)
    status_by_tag = {
        cell["tag"]: row["status"]
        for cell, row in zip(plan["cells"], cells_rows)
    }
    failures = failures_raw.copy()
    if failures.empty:
        failures = pd.DataFrame(columns=BUNDLE_FAILURE_COLUMNS)
    else:
        for column in BUNDLE_FAILURE_COLUMNS:
            if column not in failures.columns:
                failures[column] = False
        failures = failures[BUNDLE_FAILURE_COLUMNS]
        superseded_flags = []
        for _, frow in failures.iterrows():
            tag = cell_tag(str(frow["config"]), str(frow["origin"]), int(frow["seed"]))
            superseded_flags.append(status_by_tag.get(tag) == "complete")
        failures["superseded"] = superseded_flags
    # availability comparison and summary
    origins = list(plan["origins"])
    availability_check = _validate_availability_against_confirmation(
        availability_by_origin, origins
    )
    union_missing: set[str] = set()
    always_missing: set[str] | None = None
    for origin in origins:
        record = availability_by_origin.get(origin)
        if record is None:
            continue
        missing = set(record["missing_from_train_or_test"])
        union_missing |= missing
        always_missing = missing if always_missing is None else (always_missing & missing)
    always_list = sorted(always_missing or set())
    # build per-origin and per-config summaries
    cell_by_key = {
        (row["config"], row["origin"], int(row["seed"])): row
        for _, row in cells.iterrows()
    }
    per_origin_rows: list[dict] = []
    per_config_cols: dict[str, dict] = {}
    config_stats_by_config: dict[str, dict] = {}
    for config in CONFIGS:
        config_per_seed_frames: dict[int, list[pd.DataFrame]] = {int(s): [] for s in SEEDS}
        config_per_seed_cells_complete: dict[int, int] = {int(s): 0 for s in SEEDS}
        config_per_seed_cells_failed: dict[int, int] = {int(s): 0 for s in SEEDS}
        config_ranges: list[float] = []
        config_cell_ranges: list[float] = []
        agg_n_multi = 0
        agg_n_excl = 0
        agg_n_miss = 0
        agg_n_failed = 0
        n_complete_origins = 0
        n_incomplete_origins = 0
        for origin in origins:
            per_seed_medians: dict[int, float | None] = {}
            n_complete = 0
            per_seed_units: dict[int, pd.DataFrame] = {}
            for seed in SEEDS:
                cseed = int(seed)
                row = cell_by_key.get((config, origin, cseed))
                tag = cell_tag(config, origin, cseed)
                if row is not None and row["status"] == "complete":
                    n_complete += 1
                    config_per_seed_cells_complete[cseed] += 1
                    per_seed_medians[cseed] = (
                        None
                        if pd.isna(row["median_rel_mae"])
                        else float(row["median_rel_mae"])
                    )
                    frame = units_by_tag[tag]
                    per_seed_units[cseed] = frame
                    config_per_seed_frames[cseed].append(frame)
                else:
                    config_per_seed_cells_failed[cseed] += 1
                    per_seed_medians[cseed] = None
            origin_row: dict = {
                "config": config,
                "origin": origin,
                "n_seeds_planned": len(SEEDS),
                "n_seeds_complete": n_complete,
                "median_rel_mae_seed_42": per_seed_medians.get(42),
                "median_rel_mae_seed_20240816": per_seed_medians.get(20240816),
                "median_rel_mae_seed_7": per_seed_medians.get(7),
                "median_rel_mae_min": None,
                "median_rel_mae_max": None,
                "median_rel_mae_range": None,
                "n_units_multi_seed": 0,
                "n_units_excluded_any_seed": 0,
                "n_units_missing_any_seed": 0,
                "n_units_failed_any_seed": 0,
                "unit_range_median": None,
                "unit_range_max": None,
                "n_failures": len(SEEDS) - n_complete,
            }
            if n_complete == len(SEEDS):
                n_complete_origins += 1
                medians = [
                    per_seed_medians[int(seed)]
                    for seed in SEEDS
                    if per_seed_medians.get(int(seed)) is not None
                ]
                if len(medians) == len(SEEDS):
                    origin_row["median_rel_mae_min"] = min(medians)
                    origin_row["median_rel_mae_max"] = max(medians)
                    origin_row["median_rel_mae_range"] = max(medians) - min(medians)
                    config_cell_ranges.append(max(medians) - min(medians))
                series_maps: dict[str, dict[int, dict]] = {}
                all_series: set[str] = set()
                for seed in SEEDS:
                    cseed = int(seed)
                    frame = per_seed_units[cseed]
                    for _, urow in frame.iterrows():
                        series = str(urow["series"])
                        all_series.add(series)
                        excluded = bool(urow["excluded"])
                        rel = urow["rel_mae"]
                        series_maps.setdefault(series, {})[cseed] = {
                            "excluded": excluded,
                            "rel_mae": None if excluded or pd.isna(rel) else float(rel),
                        }
                ranges: list[float] = []
                n_multi = 0
                n_excluded_any = 0
                n_missing_any = 0
                for series in sorted(all_series):
                    entries = series_maps.get(series, {})
                    excluded_any = any(
                        entries.get(int(seed), {}).get("excluded", False)
                        for seed in SEEDS
                    )
                    present_all = all(int(seed) in entries for seed in SEEDS)
                    if excluded_any:
                        n_excluded_any += 1
                    elif not present_all:
                        n_missing_any += 1
                    else:
                        vals = [
                            entries[int(seed)]["rel_mae"] for seed in SEEDS
                        ]
                        if any(v is None for v in vals):
                            n_missing_any += 1
                        else:
                            n_multi += 1
                            ranges.append(max(vals) - min(vals))
                origin_row["n_units_multi_seed"] = n_multi
                origin_row["n_units_excluded_any_seed"] = n_excluded_any
                origin_row["n_units_missing_any_seed"] = n_missing_any
                if ranges:
                    origin_row["unit_range_median"] = float(np.median(ranges))
                    origin_row["unit_range_max"] = float(np.max(ranges))
                agg_n_multi += n_multi
                agg_n_excl += n_excluded_any
                agg_n_miss += n_missing_any
                config_ranges.extend(ranges)
            else:
                n_incomplete_origins += 1
                series_union: set[str] = set()
                for seed in SEEDS:
                    frame = per_seed_units.get(int(seed))
                    if frame is not None and "series" in frame.columns:
                        series_union.update(frame["series"].astype(str).tolist())
                if not series_union:
                    series_union = set(
                        map(str, plan["origin_targets"].get(origin, []))
                    )
                origin_row["n_units_failed_any_seed"] = len(series_union)
                agg_n_failed += len(series_union)
            per_origin_rows.append(origin_row)
        pooled_medians: dict[int, float | None] = {}
        for seed in SEEDS:
            cseed = int(seed)
            frames = config_per_seed_frames[cseed]
            if frames:
                pooled = pd.concat(frames, ignore_index=True)
                agg = common.aggregate_rel_mae(pooled)
                pooled_medians[cseed] = agg["median"]
            else:
                agg = common.aggregate_rel_mae(
                    pd.DataFrame(columns=["rel_mae", "excluded"])
                )
                pooled_medians[cseed] = None
            per_config_cols.setdefault(str(cseed), {})[config] = {
                "agg": agg,
                "n_cells_complete": config_per_seed_cells_complete[cseed],
                "n_cells_failed": config_per_seed_cells_failed[cseed],
            }
        med_vals = [
            pooled_medians[int(seed)]
            for seed in SEEDS
            if pooled_medians.get(int(seed)) is not None
        ]
        config_median_stats = {
            "config_n_origins_all_seeds_complete": n_complete_origins,
            "config_n_origins_incomplete": n_incomplete_origins,
            "config_n_units_multi_seed": agg_n_multi,
            "config_n_units_excluded_any_seed": agg_n_excl,
            "config_n_units_missing_any_seed": agg_n_miss,
            "config_n_units_failed_any_seed": agg_n_failed,
            "config_median_rel_mae_min": min(med_vals) if len(med_vals) == len(SEEDS) else None,
            "config_median_rel_mae_max": max(med_vals) if len(med_vals) == len(SEEDS) else None,
            "config_median_rel_mae_range": (
                max(med_vals) - min(med_vals) if len(med_vals) == len(SEEDS) else None
            ),
            "config_unit_range_mean": (
                float(np.mean(config_ranges)) if config_ranges else None
            ),
            "config_unit_range_median": (
                float(np.median(config_ranges)) if config_ranges else None
            ),
            "config_unit_range_q1": (
                float(np.quantile(config_ranges, 0.25)) if config_ranges else None
            ),
            "config_unit_range_q3": (
                float(np.quantile(config_ranges, 0.75)) if config_ranges else None
            ),
            "config_unit_range_max": (
                float(np.max(config_ranges)) if config_ranges else None
            ),
            "config_cell_median_range_median": (
                float(np.median(config_cell_ranges)) if config_cell_ranges else None
            ),
            "config_cell_median_range_max": (
                float(np.max(config_cell_ranges)) if config_cell_ranges else None
            ),
        }
        config_stats_by_config[config] = config_median_stats
    summary_rows: list[dict] = []
    for config in CONFIGS:
        stats = config_stats_by_config[config]
        for seed in SEEDS:
            cseed = int(seed)
            entry = per_config_cols[str(cseed)][config]
            agg = entry["agg"]
            summary_rows.append(
                {
                    "config": config,
                    "seed": cseed,
                    "n_cells_complete": entry["n_cells_complete"],
                    "n_cells_failed": entry["n_cells_failed"],
                    "n_units": int(agg["n_units"]),
                    "n_excluded": int(agg["n_excluded"]),
                    "median_rel_mae": agg["median"],
                    "mean_rel_mae": agg["mean"],
                    "q1_rel_mae": agg["q1"],
                    "q3_rel_mae": agg["q3"],
                    "prop_below_1": agg["prop_below_1"],
                    **stats,
                }
            )
    summary_by_config = pd.DataFrame(summary_rows, columns=SUMMARY_BY_CONFIG_COLUMNS)
    per_origin_summary = pd.DataFrame(per_origin_rows, columns=PER_ORIGIN_COLUMNS)
    smart_home_table = None
    smart_home_payloads = None
    if include_smart_home:
        expected_finalists = plan.get("smart_home_cells") or None
        smart_home_table = build_smart_home_table(
            smart_home_root, expected_finalists=expected_finalists
        )
        smart = _smart_home_inputs(smart_home_root)
        smart_home_payloads = {
            item["tag"]: {
                "config": item["config"],
                "split": item["split"],
                "seed": int(item["seed"]),
                "units_sha256": item["units_sha256"],
                "manifest_sha256": item["manifest_sha256"],
                "n_units": int(item["n_units"]),
                "n_excluded": int(item["n_excluded"]),
            }
            for item in smart["finalists"]
        }
    return {
        "cells": cells,
        "summary_by_config": summary_by_config,
        "per_origin_summary": per_origin_summary,
        "smart_home_seed_variability": smart_home_table,
        "failures": failures,
        "payloads": payloads,
        "smart_home_payloads": smart_home_payloads,
        "availability_by_origin": availability_by_origin,
        "availability_check": availability_check,
        "availability_union": sorted(union_missing),
        "availability_always": always_list,
        "failures_rows_raw": len(failures_raw),
        "superseded_failure_rows": int(
            failures["superseded"].astype(bool).sum() if len(failures) else 0
        ),
    }


# ---------------------------------------------------------------------------
# Collect
# ---------------------------------------------------------------------------


def _cached_source_maps(results_root: Path, plan: dict) -> dict:
    cache_dir = results_root / "source_cache"
    return _source_cache_snapshot(cache_dir, plan["origins"])["origins"]


def _default_run_command() -> str:
    return (
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        "NUMEXPR_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1 "
        'XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" '
        "uv run python fixed_case_studies/stocks/09_repeated_seeds.py --run --resume "
        "--progress-file fixed_case_studies/stocks/results/repeated_seeds/progress.json"
    )


def _readme_text(
    tables: dict,
    manifest: dict,
    manifest_sha: str,
    out_dir: Path,
) -> str:
    summary = tables["summary_by_config"]
    smart = tables["smart_home_seed_variability"]
    failures = tables["failures"]
    counts = manifest["counts"]
    lines = [
        "# Repeated-seed robustness — frozen finalists (T-030 / PLAN P1-10)",
        "",
        "**Descriptive seed-variability panel; not a new confirmation scoring run.**",
        ("Stocks: 288 new target MAP cells = 4 frozen finalists "
        "(`seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only`) x 24"),
        "frozen confirmation origins x the 3 frozen `FINALIST_SEEDS` (42, 20240816, 7),",
        "reusing the 24 cached `^GSPC` NUTS sources read-only (no source fit). Smart",
        "home: the 18 existing finalist cells (2 configs x 3 splits x 3 seeds) from",
        "the T-022 read-only results tree (no refit). No configuration is selected,",
        "ranked or re-scored; the frozen confirmation numbers are unchanged.",
        "",
        f"MANIFEST.json sha256: `{manifest_sha}`. Every number below is recomputable from",
        "the CSV tables in this directory and names its source file; the manifest",
        "records their digests. `MANIFEST.json` hashes the tables and not this README",
        "(this README cites the MANIFEST sha); `SHA256SUMS` covers every file including",
        "this README and `MANIFEST.json`; `--check` verifies the fixed point.",
        "",
        "## Reproduce",
        "",
        "From the repository root (the results tree under",
        "`fixed_case_studies/stocks/results/repeated_seeds/` and the read-only T-022",
        "smart-home tree are needed to fit or recompute tables; a clone verifies the",
        "committed tables, hashes and counts):",
        "",
        "```bash",
        "uv run python fixed_case_studies/stocks/09_repeated_seeds.py --preflight",
        "uv run python fixed_case_studies/stocks/09_repeated_seeds.py --plan",
        "uv run python fixed_case_studies/stocks/09_repeated_seeds.py --run --resume",
        "uv run python fixed_case_studies/stocks/09_repeated_seeds.py --collect",
        "uv run python fixed_case_studies/stocks/09_repeated_seeds.py --check",
        "```",
        "",
        "## What was run",
        "",
        (f"- Stocks: {counts['cells_expected']} planned cells, {counts['cells_complete']} complete, "
        f"{counts['cells_failed']} failed; {counts['units_scored']} scored units, "
        f"{counts['units_excluded']} excluded by the frozen epsilon rule (`common.REL_MAE_EPSILON`), "
        f"{counts['failures_rows_raw']} raw failure row(s)."),
        "- Frozen 365-day horizon, 91-day target window, 1460-day context window,",
        "  trading days only, `min_train_obs=50`; context `^GSPC`; no target/horizon",
        "  override. Stage label `seed_robustness`; `save_uncertainty=False` (no",
        "  PROTOCOL section 11 uncertainty set).",
        "- Target seed = `FINALIST_SEEDS` verbatim, NOT the confirmation `seed_for` rule;",
        "  the two rules coincide only at `(seasonal_reg_on, 2023-01-01)` where",
        "  `FINALIST_SEEDS[0] = seed_for(0,0) = 42`. The panels are separate descriptive",
        "  panels, separated by stage label/out_dir/manifest checks and never pooled.",
        "- Smart home: 18 existing T-022 finalist cells (`main`/`no_transfer` x",
        "  `primary`/`origin_apr`/`origin_jul` x `FINALIST_SEEDS`), units digests",
        "  verified against `section11_smart_home/reproduction.csv` (33/33); no refit,",
        "  no write into the T-022 tree, and `05_report.py` is not edited.",
        "- Source cache: one stage `source_cache/` with exactly the 24 read-only `^GSPC`",
        "  triples; 24/24 `fit_info` digests equal `confirmation/MANIFEST.json`; pre/post",
        "  snapshots identical and no new source file appeared (no source fit).",
        (f"- Design sha256: `{manifest['design']['sha256']}` (`DESIGN.md`); code head: "
        f"`{manifest['code_head_sha']}`."),
        "",
        "## Primary stocks endpoints",
        "",
        "Source: `summary_by_config.csv` (12 rows = 4 configs x 3 seeds; per-(config,",
        "seed) aggregates pool all scored units over the 24 origins) and `cells.csv`.",
        "",
        "| config | seed | complete | failed | units | excluded | median Rel-MAE | mean | q1 | q3 | prop<1 | config median range | unit-range median | unit-range max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["config"],
                int(row["seed"]),
                int(row["n_cells_complete"]),
                int(row["n_cells_failed"]),
                int(row["n_units"]),
                int(row["n_excluded"]),
                _fmt(row["median_rel_mae"]),
                _fmt(row["mean_rel_mae"]),
                _fmt(row["q1_rel_mae"]),
                _fmt(row["q3_rel_mae"]),
                _fmt(row["prop_below_1"]),
                _fmt(row["config_median_rel_mae_range"]),
                _fmt(row["config_unit_range_median"]),
                _fmt(row["config_unit_range_max"]),
            )
        )
    lines += [
        "",
        "Across-seed per-unit range (`unit_range = max_seed rel_mae - min_seed rel_mae`)",
        "is computed over units present and non-excluded in all three seeds on origins",
        "where all three seed cells are complete (units excluded/missing are counted,",
        "never silently dropped). Per-origin rows (96 = 4 configs x 24 origins) are in",
        "`per_origin_summary.csv`; across-seed cell-median ranges and per-seed medians",
        "are there and in `summary_by_config.csv`. The observed across-seed ranges in",
        "this run are 0.0 because single-start MAP uses a deterministic,",
        "seed-independent effective initial point: `get_initval` keys the analytic",
        "initvals by PyMC RV objects and `pmx.find_MAP(freeze_model=True)` drops those",
        "keys when it clones the model, so the effective start is",
        "`model.initial_point()` and `random_seed` enters only the recorded",
        "`fit_info`/tags (`src/vangja/time_series.py:113-140`;",
        "`fixed_case_studies/map_multistart/MULTISTART.md:26-29`). The zero ranges are",
        "therefore a determinism/plumbing result by construction (as for smart home),",
        "not evidence on seed-dependent initialization, optimizer-path variability,",
        "seed stability or seed distribution, and not model uncertainty. The",
        "pre-registered `DESIGN.md` phrase 'seed-dependent default initial point' is",
        "recorded as an erratum/limitation and the frozen design is not edited. The",
        "frozen MAP optimizer behaviour (27/96 frozen confirmation cells not",
        "optimizer-converged; `no_transfer` hits the evaluation cap) is inherited and no",
        "convergence/optimality claim is made.",
        "",
        ("Smart-home seed variability source: `smart_home_seed_variability.csv` "
        f"({counts['smart_home_rows']} rows = 18 cells + 72 series-seed + 24 series-range + "
        "6 config-split + 2 config + 3 split)."),
        "",
    ]
    # smart-home summary numbers (cell rows)
    sm_cells = smart[smart["row_type"] == "cell"]
    lines += [
        "| config | split | seed | units | excluded | median Rel-MAE | units sha256 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for _, row in sm_cells.iterrows():
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | `{}` |".format(
                row["config"],
                row["split"],
                int(row["seed"]),
                int(row["n_units"]),
                int(row["n_excluded"]),
                _fmt(row["median_rel_mae"]),
                str(row["units_sha256"])[:16] + "...",
            )
        )
    sm_ranges = smart[smart["row_type"] == "series_range"]
    max_range = sm_ranges["range_rel_mae"].dropna().max() if len(sm_ranges) else None
    sm_cfg_split = smart[smart["row_type"] == "config_split"]
    cs_max = (
        sm_cfg_split["cell_median_range"].dropna().max()
        if len(sm_cfg_split)
        else None
    )
    lines += [
        "",
        (f"Smart-home observed across-seed series range max = {_fmt(max_range)} and "
        f"per-config/split cell-median range max = {_fmt(cs_max)}; all 18 finalist "
        "cells are reported verbatim above and in the CSV. Zero ranges are the frozen"),
        "README section 3.11 prediction (repeated seeds are a reproducibility device),",
        "not a pass gate; any nonzero range would be reported as a contradiction.",
        "CSV type note: blank-padded integer columns (`seed`, `n_units`,",
        "`n_excluded`, `n_seeds`, `cells_n`) serialize as floats (e.g. `42.0`)",
        "because blank rows in the same column force pandas float promotion; the",
        "numeric values are unchanged.",
        "",
        "## Availability and failures",
        "",
        (f"- Availability: {counts['availability_origins']} origins; "
        f"{counts['availability_missing_distinct']} distinct missing tickers across the 24 origins "
        f"({counts['availability_missing_at_all_origins']} absent at all origins), "
        f"{counts['availability_missing_min_per_origin']}-{counts['availability_missing_max_per_origin']} "
        "per origin; `n_requested` 503/504, `n_available_train_and_test` 471-479. "
        "Recorded from the cell manifests in `MANIFEST.json:availability`, matched to "
        "`confirmation/MANIFEST.json:availability`; missing tickers are never dropped or "
        "replaced."),
        (f"- Failures: {counts['failures_rows_raw']} raw failure row(s), "
        f"{counts['cells_failed']} failed cell(s), {counts['superseded_failure_rows']} "
        f"superseded retry row(s); `failures.csv` has {len(failures)} row(s) "
        "(header-only when zero). Failed cells are never repaired or dropped."),
        "",
        "## Non-claims and limits",
        "",
    ]
    for claim in manifest["non_claims"]:
        lines.append(f"- {claim}")
    lines += [
        "- Three deterministic seeds only; no seed-distribution, variance-component or",
        "  inferential claim. The stocks `seed_robustness` panel is not the frozen",
        "  confirmation `seed_for` panel (coinciding only at one cell) and never replaces",
        "  it; no paper/CLAIMS.json edit.",
        "- Availability gaps match the frozen confirmation panel (37 distinct missing",
        "  tickers across 24 origins, 22 absent at all origins); no substitution or",
        "  imputation.",
        "",
        "## Fixed point",
        "",
        manifest["fixed_point"],
        "",
    ]
    return "\n".join(lines)


def collect(
    results_root: Path | None = None,
    out_dir: Path | None = None,
    *,
    run_command: str | None = None,
    preflight_path: Path | None = None,
    smart_home_root: Path | str | None = None,
) -> dict:
    root = Path(results_root) if results_root is not None else default_results_root()
    out = Path(out_dir) if out_dir is not None else BUNDLE_DIR
    design_sha = design_digest()
    config_sha = verification_code()
    origins = frozen_origins()
    plan = build_plan(root, smart_home_root=smart_home_root)
    tables = build_tables(root, plan, smart_home_root=smart_home_root)
    cells = tables["cells"]
    summary = tables["summary_by_config"]
    per_origin = tables["per_origin_summary"]
    smart = tables["smart_home_seed_variability"]
    failures = tables["failures"]
    if len(cells) != PLANNED_CELLS:
        raise SystemExit(
            f"Refusing to collect: cells.csv has {len(cells)} rows, expected {PLANNED_CELLS}"
        )
    if len(summary) != 12:
        raise SystemExit(
            f"Refusing to collect: summary_by_config.csv has {len(summary)} rows, expected 12"
        )
    if len(per_origin) != 96:
        raise SystemExit(
            f"Refusing to collect: per_origin_summary.csv has {len(per_origin)} rows, expected 96"
        )
    if smart is None or len(smart) != 125:
        raise SystemExit(
            "Refusing to collect: smart_home_seed_variability.csv has "
            f"{0 if smart is None else len(smart)} rows, expected 125"
        )
    out.mkdir(parents=True, exist_ok=True)
    for src, name in ((DESIGN_PATH, "DESIGN.md"), (DESIGN_SIDECAR, "DESIGN.sha256")):
        dest = out / name
        if dest.resolve() != src.resolve():
            shutil.copyfile(src, dest)
    table_map = {
        "cells.csv": cells,
        "summary_by_config.csv": summary,
        "per_origin_summary.csv": per_origin,
        "smart_home_seed_variability.csv": smart,
        "failures.csv": failures,
    }
    for name, frame in table_map.items():
        _atomic_write_csv(out / name, frame)
    source_maps = _cached_source_maps(root, plan)
    source_check = _validate_source_cache(root / "source_cache", origins)
    if source_maps != source_check["origins"]:
        raise SystemExit("Refusing to collect: source cache snapshot mismatch")
    preflight_info = None
    preflight_ok = False
    if preflight_path is None:
        candidate = _default_artifact_dir() / "preflight.json"
        preflight_path = candidate if candidate.exists() else None
    preflight_payload = None
    if preflight_path is not None and Path(preflight_path).exists():
        preflight_payload = common.load_json(Path(preflight_path))
        recorded = preflight_payload.get("source_cache_snapshot")
        preflight_ok = isinstance(recorded, dict) and recorded == source_maps
        if not preflight_ok:
            raise SystemExit(
                "Refusing to collect: the ^GSPC source cache changed since preflight "
                f"({preflight_path}); expected byte-identical triples"
            )
        resolved_preflight = Path(preflight_path).resolve()
        try:
            pf_display = resolved_preflight.relative_to(
                _main_worktree().resolve()
            ).as_posix()
        except ValueError:
            pf_display = _display_path(resolved_preflight)
        preflight_info = {
            "path": pf_display,
            "sha256": _sha256(resolved_preflight),
        }
    pre_snapshot_path = root / "source_cache_snapshot_pre.json"
    post_snapshot_path = root / "source_cache_snapshot_post.json"
    pre_snapshot_sha = _sha256(pre_snapshot_path) if pre_snapshot_path.exists() else None
    post_snapshot_sha = (
        _sha256(post_snapshot_path) if post_snapshot_path.exists() else None
    )
    data = data_digest()
    smart_inputs = _smart_home_inputs(smart_home_root)
    failures_raw_count = tables["failures_rows_raw"]
    counts = {
        "cells_expected": PLANNED_CELLS,
        "cells_complete": int((cells["status"].astype(str) == "complete").sum()),
        "cells_failed": int((cells["status"].astype(str) == "failed").sum()),
        "units_total": int(cells["n_units"].sum() + cells["n_excluded"].sum()),
        "units_scored": int(cells["n_units"].sum()),
        "units_excluded": int(cells["n_excluded"].sum()),
        "failures_rows_raw": int(failures_raw_count),
        "superseded_failure_rows": int(tables["superseded_failure_rows"]),
        "configs": len(CONFIGS),
        "origins": len(origins),
        "seeds": len(SEEDS),
        "smart_home_cells": PLANNED_SMART_HOME_CELLS,
        "smart_home_rows": len(smart),
        "smart_home_units_total": int(smart[smart["row_type"] == "cell"]["n_units"].sum()),
        "availability_origins": len(tables["availability_by_origin"]),
        "availability_missing_distinct": len(tables["availability_union"]),
        "availability_missing_at_all_origins": len(tables["availability_always"]),
        "availability_missing_min_per_origin": min(
            len(v["missing_from_train_or_test"])
            for v in tables["availability_by_origin"].values()
        )
        if tables["availability_by_origin"]
        else 0,
        "availability_missing_max_per_origin": max(
            len(v["missing_from_train_or_test"])
            for v in tables["availability_by_origin"].values()
        )
        if tables["availability_by_origin"]
        else 0,
    }
    seed_cells = [
        {
            "config": cell["config"],
            "origin": cell["origin"],
            "seed": int(cell["seed"]),
            "source_seed": int(cell["source_seed"]),
            "context": CONTEXT,
            "tag": cell["tag"],
            "stage": STAGE,
        }
        for cell in plan["cells"]
    ]
    smart_seed_cells = [
        {
            "config": cell["config"],
            "split": cell["split"],
            "seed": int(cell["seed"]),
            "tag": cell["tag"],
            "units_sha256": cell["units_sha256"],
            "manifest_sha256": cell["manifest_sha256"],
        }
        for cell in plan["smart_home_cells"]
    ]
    availability_block = {
        "per_origin": {
            origin: {
                "n_requested": int(rec["n_requested"]),
                "n_available_train_and_test": int(rec["n_available_train_and_test"]),
                "n_missing": len(rec["missing_from_train_or_test"]),
                "missing_from_train_or_test": list(rec["missing_from_train_or_test"]),
            }
            for origin, rec in sorted(tables["availability_by_origin"].items())
        },
        "missing_distinct": list(tables["availability_union"]),
        "missing_distinct_count": len(tables["availability_union"]),
        "missing_at_all_origins": list(tables["availability_always"]),
        "missing_at_all_origins_count": len(tables["availability_always"]),
        "missing_tickers_are_recorded_not_dropped": True,
        "confirmation_comparison": tables["availability_check"],
    }
    manifest = {
        "schema": "vangja-repeated-seeds-manifest-1.0",
        "task_id": TASK_ID,
        "study": STUDY,
        "stage": STAGE,
        "code_head_sha": common.commit_sha(REPO_ROOT),
        "design": {
            "path": "fixed_case_studies/repeated_seeds/DESIGN.md",
            "sha256": design_sha,
            "sidecar_path": "fixed_case_studies/repeated_seeds/DESIGN.sha256",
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
            | set(SEEDS)
            | {int(cell["source_seed"]) for cell in plan["cells"]}
        ),
        "seed_policy": plan["seed_policy"],
        "seed_cells": seed_cells,
        "smart_home_seed_cells": smart_seed_cells,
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
                "sidecar_sha256": _sha256(
                    PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256"
                ),
                "expected_sha256": FROZEN_ORIGINS_SHA,
                "origins": origins,
            },
            "source_cache": {
                "gspc": source_maps,
                "source_cache_dir": _display_path(root / "source_cache"),
                "n_files": 72,
                "preflight": preflight_info,
                "preflight_verified": bool(preflight_ok),
                "unchanged_since_preflight": bool(preflight_ok),
                "pre_snapshot_sha256": pre_snapshot_sha,
                "post_snapshot_sha256": post_snapshot_sha,
                "no_new_source_file": True,
            },
            "smart_home": {
                "read_only_tree": _display_path(smart_inputs["root"]),
                "reproduction_path": "fixed_case_studies/section11_smart_home/reproduction.csv",
                "reproduction_sha256": smart_inputs["reproduction_sha256"],
                "n_repro_rows": len(smart_inputs["rows"]),
                "n_finalist_cells": len(smart_inputs["finalists"]),
                "finalist_units_sha256": {
                    item["tag"]: item["units_sha256"]
                    for item in smart_inputs["finalists"]
                },
                "finalist_manifests_sha256": {
                    item["tag"]: item["manifest_sha256"]
                    for item in smart_inputs["finalists"]
                },
                "all_units_sha256": {
                    tag: item["units_sha256"]
                    for tag, item in sorted(smart_inputs["files"].items())
                },
                "all_manifests_sha256": {
                    tag: item["manifest_sha256"]
                    for tag, item in sorted(smart_inputs["files"].items())
                },
                "no_smart_home_refit": True,
            },
        },
        "counts": counts,
        "availability": availability_block,
        "failures": {
            "rows_raw": counts["failures_rows_raw"],
            "cells_failed": counts["cells_failed"],
            "superseded_rows": counts["superseded_failure_rows"],
            "file": "failures.csv",
            "reported_not_repaired_or_dropped": True,
        },
        "labels": {
            "descriptive_only": True,
            "stage": STAGE,
            "not_confirmation_panel": True,
            "new_confirmation_claim": False,
            "selection_or_ranking": False,
            "uncertainty_or_calibration_claim": False,
            "seed_distribution_or_inference_claim": False,
            "protocol_amendment": False,
            "save_uncertainty": False,
            "stocks_finalists": list(CONFIGS),
            "stocks_seeds": list(SEEDS),
            "smart_home_finalists": list(SMART_HOME_CONFIGS),
            "smart_home_splits": list(SMART_HOME_SPLITS),
            "smart_home_retrospective": True,
            "context": CONTEXT,
            "confirmation_panel_separate": True,
            "seed_coincidence_note": plan["seed_policy"]["seed_coincidence_note"],
        },
        "payloads": dict(sorted(tables["payloads"].items())),
        "smart_home_payloads": dict(
            sorted((tables["smart_home_payloads"] or {}).items())
        ),
        "non_claims": NON_CLAIMS,
        "fixed_point": (
            "MANIFEST.json + SHA256SUMS. MANIFEST.json hashes every committed file "
            "except README.md (which cites this MANIFEST's sha256), MANIFEST.json "
            "itself and SHA256SUMS. SHA256SUMS hashes every file in this directory "
            "except itself, including README.md and MANIFEST.json. A file cannot "
            "hash itself. --check verifies the flat checksums, DESIGN, config, "
            "origins, data input, labels, non-claims, seed policy and seed schedule, "
            "counts and, when the results trees are present, recomputes every table "
            "from the per-cell units and smart-home units and compares the MANIFEST "
            "payload and source-cache digests. --check also regenerates the README "
            "text from the committed tables and MANIFEST and rejects any line that "
            "disagrees, so tampering README.md alone (even with a re-signed "
            "SHA256SUMS) fails naming the README line. It does not independently "
            "validate arbitrary free-form metadata such as environment or command "
            "strings, and it cannot detect a coordinated rewrite of MANIFEST.json + "
            "SHA256SUMS + README.md plus every table; re-running --collect from "
            "the results tree and diffing is the check for that."
        ),
    }
    skip_in_manifest = {"README.md", "MANIFEST.json", "SHA256SUMS"}
    manifest["files"] = {
        path.name: _sha256(path)
        for path in sorted(out.iterdir())
        if path.is_file() and path.name not in skip_in_manifest
    }
    _atomic_write_json(out / "MANIFEST.json", manifest)
    manifest_sha = _sha256(out / "MANIFEST.json")
    readme = _readme_text(tables, manifest, manifest_sha, out)
    (out / "README.md").write_text(readme)
    sums_files = sorted(
        path
        for path in out.iterdir()
        if path.is_file() and path.name != "SHA256SUMS"
    )
    lines = [f"{_sha256(path)}  {path.name}" for path in sums_files]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(
        f"[collect] {counts['cells_complete']}/{counts['cells_expected']} cells, "
        f"{counts['units_scored']} scored units, {counts['cells_failed']} failed, "
        f"{counts['smart_home_cells']} smart-home cells -> {out} "
        f"(MANIFEST sha256 {manifest_sha})",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Check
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
        key = "/".join(_norm_key(crow.get(k)) for k in key_cols)
        for column in committed.columns:
            a, b = crow[column], rrow[column]
            a_empty = pd.isna(a) or a == ""
            b_empty = pd.isna(b) or b == ""
            if a_empty and b_empty:
                continue
            if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
                if bool(a) != bool(b):
                    raise SystemExit(
                        f"Refusing to check: {name} row {key} column {column} mismatch: "
                        f"committed={a!r} recomputed={b!r}"
                    )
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
    *,
    smart_home_root: Path | str | None = None,
) -> dict:
    out = Path(out_dir) if out_dir is not None else BUNDLE_DIR
    root = Path(results_root) if results_root is not None else default_results_root()
    design_sha = _validate_design_sidecar(out)
    config_sha = verification_code()
    origins = frozen_origins()

    required = [
        "DESIGN.md",
        "DESIGN.sha256",
        "README.md",
        "MANIFEST.json",
        "SHA256SUMS",
    ] + list(BUNDLE_TABLES)
    for name in required:
        if not (out / name).exists():
            raise SystemExit(f"Refusing to check: missing bundle file {name}")
    sums = _parse_sha256sums(out / "SHA256SUMS")
    present = {p.name for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS"}
    if set(sums) != present:
        missing = sorted(present - set(sums))
        extra = sorted(set(sums) - present)
        raise SystemExit(
            "Refusing to check: SHA256SUMS does not match bundle files "
            f"(missing={missing}, extra={extra})"
        )
    manifest_sha = _sha256(out / "MANIFEST.json")
    if "README.md" not in sums:
        raise SystemExit("Refusing to check: SHA256SUMS does not cover README.md")
    manifest = common.load_json(out / "MANIFEST.json")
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
        "not_confirmation_panel": True,
        "new_confirmation_claim": False,
        "selection_or_ranking": False,
        "uncertainty_or_calibration_claim": False,
        "seed_distribution_or_inference_claim": False,
        "protocol_amendment": False,
        "save_uncertainty": False,
        "stocks_finalists": list(CONFIGS),
        "stocks_seeds": list(SEEDS),
        "smart_home_finalists": list(SMART_HOME_CONFIGS),
        "smart_home_splits": list(SMART_HOME_SPLITS),
        "smart_home_retrospective": True,
        "context": CONTEXT,
        "confirmation_panel_separate": True,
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
        "config_order": list(CONFIGS),
        "seed_order": list(SEEDS),
        "cell_seed": (
            "FINALIST_SEEDS value verbatim (42, 20240816, 7), NOT "
            "seed_for(origin_index, config_index)"
        ),
        "source_seed": (
            "source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1)"
        ),
        "seed_coincidence_note": (
            "FINALIST_SEEDS[0]=42 coincides with seed_for(0,0)=42 only at "
            "(seasonal_reg_on, 2023-01-01); panels are kept separate by "
            "stage label, out_dir and manifest checks, never by disjoint seeds"
        ),
        "confirmation_panel_separate": True,
    }
    if manifest.get("seed_policy") != expected_seed_policy:
        raise SystemExit("Refusing to check: MANIFEST seed_policy changed")
    expected_seed_cells = []
    for config_index, config in enumerate(CONFIGS):
        for origin_index, origin in enumerate(origins):
            for seed in SEEDS:
                expected_seed_cells.append(
                    {
                        "config": config,
                        "origin": origin,
                        "seed": int(seed),
                        "source_seed": int(runner.source_seed_for(origin)),
                        "context": CONTEXT,
                        "tag": cell_tag(config, origin, seed),
                        "stage": STAGE,
                    }
                )
    committed_seed_cells = manifest.get("seed_cells")
    if not isinstance(committed_seed_cells, list) or len(committed_seed_cells) != len(
        expected_seed_cells
    ):
        raise SystemExit(
            "Refusing to check: MANIFEST seed_cells count mismatch "
            f"(committed={len(committed_seed_cells or [])}, expected={len(expected_seed_cells)})"
        )
    for idx, (committed, expected) in enumerate(
        zip(committed_seed_cells, expected_seed_cells)
    ):
        if committed != expected:
            cell = expected
            raise SystemExit(
                "Refusing to check: MANIFEST seed_cells mismatch at row "
                f"{idx} ({cell['config']} / {cell['origin']} / seed {cell['seed']}, "
                f"{cell['tag']}): committed={committed!r} expected={expected!r}"
            )
    expected_smart_seed_cells = []
    for config in SMART_HOME_CONFIGS:
        for split in SMART_HOME_SPLITS:
            for seed in SEEDS:
                tag = common.uncertainty_tag(config=config, origin=split, seed=seed)
                expected_smart_seed_cells.append(
                    {
                        "config": config,
                        "split": split,
                        "seed": int(seed),
                        "tag": tag,
                        "units_sha256": None,
                        "manifest_sha256": None,
                    }
                )
    committed_smart = manifest.get("smart_home_seed_cells")
    if not isinstance(committed_smart, list) or len(committed_smart) != len(
        expected_smart_seed_cells
    ):
        raise SystemExit(
            "Refusing to check: MANIFEST smart_home_seed_cells count mismatch"
        )
    smart_inputs_manifest = (manifest.get("inputs") or {}).get("smart_home") or {}
    committed_units = smart_inputs_manifest.get("finalist_units_sha256") or {}
    committed_manifests = smart_inputs_manifest.get("finalist_manifests_sha256") or {}
    for committed, expected in zip(committed_smart, expected_smart_seed_cells):
        tag = expected["tag"]
        if (
            committed.get("config") != expected["config"]
            or committed.get("split") != expected["split"]
            or int(committed.get("seed", -1)) != expected["seed"]
            or committed.get("tag") != tag
        ):
            raise SystemExit(
                "Refusing to check: MANIFEST smart_home_seed_cells mismatch for " + tag
            )
        if (
            committed.get("units_sha256") != committed_units.get(tag)
            or committed.get("manifest_sha256") != committed_manifests.get(tag)
        ):
            raise SystemExit(
                "Refusing to check: MANIFEST smart-home digest mismatch for " + tag
            )
    readme_text = (out / "README.md").read_text()
    if f"MANIFEST.json sha256: `{manifest_sha}`" not in readme_text:
        raise SystemExit(
            "Refusing to check: README.md does not cite the current MANIFEST.json sha256"
        )
    inputs = manifest.get("inputs") or {}
    data_inputs = inputs.get("data") or {}
    if (
        data_inputs.get("digest") != FROZEN_DATA_DIGEST
        or data_inputs.get("expected_digest") != FROZEN_DATA_DIGEST
        or int(data_inputs.get("files", -1)) != FROZEN_DATA_FILES
        or int(data_inputs.get("bytes", -1)) != FROZEN_DATA_BYTES
    ):
        raise SystemExit("Refusing to check: MANIFEST data input digest/counts changed")
    smart_inputs_manifest_check = inputs.get("smart_home") or {}
    if (
        smart_inputs_manifest_check.get("reproduction_path")
        != "fixed_case_studies/section11_smart_home/reproduction.csv"
        or int(smart_inputs_manifest_check.get("n_repro_rows", -1)) != PLANNED_REPRO_ROWS
        or int(smart_inputs_manifest_check.get("n_finalist_cells", -1))
        != PLANNED_SMART_HOME_CELLS
    ):
        raise SystemExit("Refusing to check: MANIFEST smart-home inputs changed")

    cells = pd.read_csv(out / "cells.csv")
    summary = pd.read_csv(out / "summary_by_config.csv")
    per_origin = pd.read_csv(out / "per_origin_summary.csv")
    smart = pd.read_csv(out / "smart_home_seed_variability.csv")
    failures = pd.read_csv(out / "failures.csv")
    if list(cells.columns) != CELLS_COLUMNS:
        raise SystemExit("Refusing to check: cells.csv columns changed")
    if list(summary.columns) != SUMMARY_BY_CONFIG_COLUMNS:
        raise SystemExit("Refusing to check: summary_by_config.csv columns changed")
    if list(per_origin.columns) != PER_ORIGIN_COLUMNS:
        raise SystemExit("Refusing to check: per_origin_summary.csv columns changed")
    if list(smart.columns) != SMART_HOME_COLUMNS:
        raise SystemExit("Refusing to check: smart_home_seed_variability.csv columns changed")
    if list(failures.columns) != BUNDLE_FAILURE_COLUMNS:
        raise SystemExit("Refusing to check: failures.csv columns changed")
    if len(cells) != PLANNED_CELLS:
        raise SystemExit(
            f"Refusing to check: cells.csv has {len(cells)} rows, expected {PLANNED_CELLS}"
        )
    if len(summary) != 12:
        raise SystemExit("Refusing to check: summary_by_config.csv has != 12 rows")
    if len(per_origin) != 96:
        raise SystemExit("Refusing to check: per_origin_summary.csv has != 96 rows")
    if len(smart) != 125:
        raise SystemExit("Refusing to check: smart_home_seed_variability.csv has != 125 rows")
    row_type_counts = smart["row_type"].value_counts().to_dict()
    if row_type_counts != {
        "cell": 18,
        "series_seed": 72,
        "series_range": 24,
        "config_split": 6,
        "config": 2,
        "split": 3,
    }:
        raise SystemExit(
            f"Refusing to check: smart-home row_type counts changed: {row_type_counts}"
        )
    if len(failures) != int((manifest.get("counts") or {}).get("failures_rows_raw", -1)):
        raise SystemExit("Refusing to check: failures.csv row count mismatch")
    if list(summary["config"]) != [
        config for config in CONFIGS for _ in SEEDS
    ]:
        raise SystemExit("Refusing to check: summary_by_config config/seed order changed")
    if [int(x) for x in summary["seed"]] != [
        int(seed) for _ in CONFIGS for seed in SEEDS
    ]:
        raise SystemExit("Refusing to check: summary_by_config seed order changed")
    if list(per_origin["config"]) != [
        config for config in CONFIGS for _ in origins
    ]:
        raise SystemExit("Refusing to check: per_origin_summary config/origin order changed")
    if list(per_origin["origin"]) != [
        origin for _ in CONFIGS for origin in origins
    ]:
        raise SystemExit("Refusing to check: per_origin_summary origin order changed")
    counts = manifest.get("counts") or {}
    actual_counts = {
        "cells_expected": PLANNED_CELLS,
        "cells_complete": int((cells["status"].astype(str) == "complete").sum()),
        "cells_failed": int((cells["status"].astype(str) == "failed").sum()),
        "units_scored": int(cells["n_units"].sum()),
        "units_excluded": int(cells["n_excluded"].sum()),
        "failures_rows_raw": len(failures),
        "configs": len(CONFIGS),
        "origins": len(origins),
        "seeds": len(SEEDS),
        "smart_home_cells": PLANNED_SMART_HOME_CELLS,
        "smart_home_rows": 125,
    }
    for key, value in actual_counts.items():
        if key in counts and int(counts[key]) != int(value):
            raise SystemExit(
                f"Refusing to check: MANIFEST count {key}={counts[key]} but tables give {value}"
            )
    if int((cells["n_units"] + cells["n_excluded"]).sum()) != int(
        counts.get("units_total", -1)
    ):
        raise SystemExit("Refusing to check: MANIFEST units_total mismatch")
    # cells.csv seed/config/origin/context/status/digest consistency
    expected_cell_rows = []
    for config in CONFIGS:
        for origin in origins:
            for seed in SEEDS:
                expected_cell_rows.append(
                    (
                        origin,
                        config,
                        int(seed),
                        int(runner.source_seed_for(origin)),
                        CONTEXT,
                    )
                )
    for idx, row in cells.iterrows():
        key = f"{row['config']} / {row['origin']} / seed {int(row['seed'])}"
        expected = expected_cell_rows[idx]
        if (
            row["origin"] != expected[0]
            or row["config"] != expected[1]
            or int(row["seed"]) != expected[2]
            or int(row["source_seed"]) != expected[3]
            or row["context"] != expected[4]
        ):
            raise SystemExit(
                f"Refusing to check: cells.csv row {key} seed/tag/config/origin mismatch"
            )
        status = str(row["status"])
        if status not in {"complete", "failed"}:
            raise SystemExit(f"Refusing to check: cells.csv row {key} invalid status {status!r}")
        if status == "failed":
            if not (
                int(row["n_units"]) == 0
                and int(row["n_excluded"]) == 0
                and int(row["n_failures"]) == 1
                and (pd.isna(row["median_rel_mae"]) or row["median_rel_mae"] == "")
                and (pd.isna(row["units_sha256"]) or str(row["units_sha256"]) == "")
                and (pd.isna(row["manifest_sha256"]) or str(row["manifest_sha256"]) == "")
            ):
                raise SystemExit(
                    f"Refusing to check: cells.csv failed row {key} has non-empty metrics/digests"
                )
        else:
            if int(row["n_failures"]) != 0:
                raise SystemExit(
                    f"Refusing to check: cells.csv complete row {key} has n_failures != 0"
                )
    payloads = manifest.get("payloads") or {}
    if set(payloads) != {
        cell_tag(config, origin, seed)
        for config in CONFIGS
        for origin in origins
        for seed in SEEDS
    }:
        raise SystemExit("Refusing to check: MANIFEST payloads keys changed")
    for idx, row in cells.iterrows():
        tag = cell_tag(str(row["config"]), str(row["origin"]), int(row["seed"]))
        payload = payloads.get(tag) or {}
        key = f"{row['config']} / {row['origin']} / seed {int(row['seed'])} ({tag})"
        if payload.get("status") != str(row["status"]):
            raise SystemExit(f"Refusing to check: payload status mismatch for {key}")
        if int(payload.get("n_units", -1)) != int(row["n_units"]):
            raise SystemExit(f"Refusing to check: payload n_units mismatch for {key}")
        if int(payload.get("n_excluded", -1)) != int(row["n_excluded"]):
            raise SystemExit(f"Refusing to check: payload n_excluded mismatch for {key}")
        if str(row["status"]) == "complete":
            if str(payload.get("units_sha256")) != str(row["units_sha256"]):
                raise SystemExit(f"Refusing to check: payload units_sha256 mismatch for {key}")
            if str(payload.get("manifest_sha256")) != str(row["manifest_sha256"]):
                raise SystemExit(
                    f"Refusing to check: payload manifest_sha256 mismatch for {key}"
                )
            a = payload.get("median_rel_mae")
            b = row["median_rel_mae"]
            if (
                a is not None
                and not pd.isna(a)
                and not pd.isna(b)
                and not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise SystemExit(
                    f"Refusing to check: payload median_rel_mae mismatch for {key}"
                )
    if set(cells["context"].astype(str)) != {CONTEXT}:
        raise SystemExit("Refusing to check: cells.csv context changed")

    # Recompute from the machine-local results trees when present.
    results_present = (root / "failures.csv").exists() or (
        root.exists()
        and any(
            (root / f"manifest_{cell_tag(config, origin, seed)}.json").exists()
            or (root / f"units_{cell_tag(config, origin, seed)}.csv").exists()
            for config in CONFIGS
            for origin in origins
            for seed in SEEDS
        )
    )
    smart_dir = (
        Path(smart_home_root)
        if smart_home_root is not None
        else (Path(SMART_HOME_RESULTS_DIR) if SMART_HOME_RESULTS_DIR else None)
    )
    smart_present = smart_dir is not None and Path(smart_dir).exists()
    if results_present:
        plan = build_plan(
            root,
            include_smart_home=smart_present,
            smart_home_root=smart_dir if smart_present else None,
        )
        tables = build_tables(
            root,
            plan,
            smart_home_root=smart_dir if smart_present else None,
            include_smart_home=smart_present,
        )
        _check_frames("cells.csv", cells, tables["cells"], ["config", "origin", "seed"])
        _check_frames(
            "summary_by_config.csv",
            summary,
            tables["summary_by_config"],
            ["config", "seed"],
        )
        _check_frames(
            "per_origin_summary.csv",
            per_origin,
            tables["per_origin_summary"],
            ["config", "origin"],
        )
        if smart_present:
            _check_frames(
                "smart_home_seed_variability.csv",
                smart,
                tables["smart_home_seed_variability"],
                ["row_type", "config", "split", "series", "seed"],
            )
        _check_frames(
            "failures.csv",
            failures,
            tables["failures"],
            ["config", "origin", "seed", "error", "at"],
        )
        # Source-cache digests against MANIFEST / current read-only cache.
        source_maps = _cached_source_maps(root, plan)
        recorded_cache = (manifest.get("inputs") or {}).get("source_cache") or {}
        if recorded_cache.get("gspc") != source_maps:
            raise SystemExit(
                "Refusing to check: source cache digests differ from MANIFEST"
            )
        if not recorded_cache.get("no_new_source_file", False):
            raise SystemExit("Refusing to check: MANIFEST does not record no new source file")
        _validate_source_cache(root / "source_cache", origins)
        for tag, entry in payloads.items():
            if tag not in tables["payloads"]:
                raise SystemExit(f"Refusing to check: payload {tag} missing from results tree")
            if tables["payloads"][tag] != entry:
                raise SystemExit(f"Refusing to check: payload digest mismatch for {tag}")
        preflight_info = recorded_cache.get("preflight")
        if preflight_info:
            pf_path = _repo_path(preflight_info["path"])
            if (
                pf_path is not None
                and pf_path.exists()
                and _sha256(pf_path) != preflight_info.get("sha256")
            ):
                raise SystemExit("Refusing to check: preflight.json changed since collect")
        if smart_present and (tables["smart_home_payloads"] or {}) != (
            manifest.get("smart_home_payloads") or {}
        ):
            raise SystemExit("Refusing to check: smart-home payloads differ from MANIFEST")
    else:
        print(
            "[check] results tree absent; verified hashes/counts/fixed point only",
            flush=True,
        )

    expected_readme = _readme_text(
        {
            "summary_by_config": summary,
            "smart_home_seed_variability": smart,
            "failures": failures,
        },
        manifest,
        manifest_sha,
        out,
    )
    if readme_text != expected_readme:
        committed_lines = readme_text.splitlines()
        expected_lines = expected_readme.splitlines()
        for lineno, (got, want) in enumerate(zip(committed_lines, expected_lines), start=1):
            if got != want:
                raise SystemExit(
                    "Refusing to check: README.md line "
                    f"{lineno} differs from the content regenerated from the "
                    f"committed tables/MANIFEST: committed={got!r} expected={want!r}"
                )
        raise SystemExit(
            "Refusing to check: README.md differs from the content regenerated from "
            f"the committed tables/MANIFEST (line count {len(committed_lines)} vs "
            f"{len(expected_lines)})"
        )

    # README content is validated against the committed tables and MANIFEST
    # (after table recomputation so a tampered table names its row first).
    # Fixed point: SHA256SUMS and MANIFEST.files (checked last so a tampered
    # committed table with the results tree present names the row first).
    for name, expected in sums.items():
        actual = _sha256(out / name)
        if actual != expected:
            raise SystemExit(
                f"Refusing to check: SHA256SUMS digest mismatch for {name}: "
                f"committed={expected} actual={actual}"
            )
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
    if any(k in recorded_files for k in ("MANIFEST.json", "SHA256SUMS", "README.md")):
        raise SystemExit("Refusing to check: MANIFEST.files includes fixed-point/README files")
    print(
        f"[check] OK: {len(cells)} cells, MANIFEST sha256 {manifest_sha}, "
        f"results_tree_present={results_present}, smart_home_present={smart_present}",
        flush=True,
    )
    return {
        "manifest_sha256": manifest_sha,
        "cells": len(cells),
        "results_tree_present": results_present,
        "smart_home_present": smart_present,
    }


def _repo_path(display: str) -> Path | None:
    path = Path(display)
    if path.is_absolute():
        return path
    for base in (REPO_ROOT, _main_worktree()):
        candidate = base / path
        if candidate.exists():
            return candidate
    return _main_worktree() / path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="verify frozen inputs + cache gate")
    mode.add_argument("--plan", action="store_true", help="write plan.json + plan_manifest.json")
    mode.add_argument("--run", action="store_true", help="fit the 288 planned cells (resumable)")
    mode.add_argument("--collect", action="store_true", help="build the thin committed bundle")
    mode.add_argument("--check", action="store_true", help="verify the committed bundle")
    ap.add_argument("--resume", action="store_true", help="skip completed cells (default)")
    ap.add_argument("--plan-dir", type=Path, default=None)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--preflight-out", type=Path, default=None)
    ap.add_argument("--preflight-path", type=Path, default=None)
    ap.add_argument("--run-command", type=str, default=None)
    ap.add_argument("--smart-home-results", type=Path, default=None)
    ap.add_argument("--origins", nargs="*", default=None, help="plan-cell subset for pilot/smoke only")
    ap.add_argument("--configs", nargs="*", default=None, help="plan-cell subset for pilot/smoke only")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="plan-cell subset for pilot/smoke only")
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
        run_preflight(
            out_path=out,
            results_root=results_root,
            smart_home_root=args.smart_home_results,
        )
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
                seeds=args.seeds,
                max_new_cells=args.max_new_cells,
                progress_file=args.progress_file,
                progressbar=args.progressbar,
                smart_home_root=args.smart_home_results,
            )
        )
    if args.collect:
        collect(
            results_root,
            bundle_dir,
            run_command=args.run_command,
            preflight_path=args.preflight_path,
            smart_home_root=args.smart_home_results,
        )
        return
    if args.check:
        check(
            bundle_dir,
            results_root,
            smart_home_root=args.smart_home_results,
        )
        return
    raise SystemExit("no mode selected")


if __name__ == "__main__":
    main()
