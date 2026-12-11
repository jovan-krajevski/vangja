"""Prepare and verify the frozen inputs for the smart-home PROTOCOL §11 run.

T-022 (P0-15c) re-executes the frozen smart-home retrospective matrix
(7 configurations x 3 frozen split labels, finalist repeated seeds) in a fresh
worktree, reusing the three cached Boston-temperature NUTS traces from the
T-009 run, so the §11 retention set exists for exactly the frozen cells and the
scored panel reproduces the frozen baseline byte for byte.

This module is the *preparer*: it copies the gitignored frozen inputs out of
the T-009 worktree (and the three data CSVs out of the main checkout) into the
run worktree -- never the other way -- then verifies every digest the analysis
pinned in the task brief (``.pi/state/tasks/T-022.md``).  It performs no fit,
no fetch and no network access of its own.

    uv run python fixed_case_studies/section11_smart_home/prepare_run.py \
        --source-root .pi/state/worktrees/T-009 \
        --data-root /home/jovan/repos/vangja \
        --baseline-dir .pi/artifacts/tasks/T-022/baseline \
        --out .pi/artifacts/tasks/T-022/preflight.json --copy

A mismatch never warns: every check raises :class:`PreflightError` with a
``<check_name>: ...`` message, the JSON record is still written with
``"status": "failed"``, and the process exits non-zero.  The run must not start
on a failed preflight.

Two honest limitations this module records rather than hides:

* the frozen study runner loads its two datasets through the package loaders,
  which resolve the Kaggle dataset *version* through ``api.kaggle.com`` even
  when the payload is already cached (``kagglehub`` 1.0.2
  ``DatasetHttpResolver._resolve`` calls ``_get_current_version`` for an
  unversioned handle).  No data is downloaded and the frozen data tree is
  byte-identical before and after, but the metadata request exists; the
  preflight records the loader code path so the claim "no fetch" is exact;
* the three cached temperature traces have no ``.fit_info.json`` sidecar
  (they were written by the T-009 runner before that sidecar existed), so the
  source diagnostics are recomputed from the retained posterior and
  sample_stats draws and ``fit_info_sha256`` is null with that reason.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TASK_ID = "T-022"
SCHEMA = "vangja-section11-smart-home-preflight-1.0"

# This study preflight is machine-local by construction: the baseline it
# reproduces lives in the gitignored T-009 worktree of the main checkout, not
# inside this worktree (a worktree has no ``.pi/state`` of its own).
MAIN_CHECKOUT = Path(
    os.environ.get("VANGJA_MAIN_CHECKOUT", "/home/jovan/repos/vangja")
)

# Frozen values, published in the T-022 brief and re-derived here.
DATA_TREE_SHA256 = "dfafc804259f369e65478fc698400e9e6e1c6038828ebb2b57934c662245db3e"
DATA_FILES = 3
DATA_BYTES = 154364
DATA_FILE_SHA256 = {
    "boston_temp_until_20160401.csv": "e89f9dbbea35f9ab91524b608114684548386d433619bee20f4432d13640c2e9",
    "boston_temp_until_20160701.csv": "0ae7bdbc8ea87eec17ed07b0011c3a321a09d338ee08f5dd052d9b4135dfe5c2",
    "smart_home_daily.csv": "8cfd2a6106a5dc26ddf97a7aa116db4dabb9c799409132f80c9d30e432e74abd",
}
# split label -> (pkl sha256, pkl bytes); the .json sidecars are recorded, not
# pinned (they are 66-byte timestamp pairs, not numerics).
TEMP_TRACES = {
    "primary": (
        "1ab17b3bb6e24ab837926fc7d9743787bf748c2b4f20c6bfc388e616f8f77c8b",
        496279,
    ),
    "origin_apr": (
        "460c291e83b8602f5f0627ae8f5e7b7e39d4b0d1b034fe1754b9fd77cb2428ed",
        496279,
    ),
    "origin_jul": (
        "d1cfd9e169bc9b402b40d8fa44729fef65fff2957af4576d4504c6cdffda8620",
        497735,
    ),
}
TEMP_SEED = 42  # common.BASE_SEED; the cache tag is temp__<split>__seed42
# Baseline units digests pinned in the brief (sampled evidence, not the whole
# 33-row table: the other 29 are recorded from the read-only T-009 tree).
PINNED_BASELINE_UNITS = {
    "main__primary__seed42": "51b7d6e208b991226cf619699f8706defcf3aac338273c7e7cbdaf2f1923fc51",
    "no_transfer__primary__seed42": "e6c7834bf2a112f1ac6c01ecdb61858977a2837bce2f6937ff2597d879193da6",
    "target_only__primary__seed44": "6044da642f85caba54d9317cf7fa0db51f56601f200c3193be6dc8606b65b93b",
    "main__origin_jul__seed7": "9f21883a43cad935ef01e892c63b52e75ec7c41c50f1e3fc895dff985e387bd3",
}
# PROGRESS.md smart-home medians (3 dp, the committed aggregate).
PROGRESS_MEDIANS = {
    "main": 0.851,
    "regularised": 0.854,
    "shrinkage_10": 0.974,
    "context_group": 1.263,
    "no_transfer": 1.263,
    "uniform_constant_off": 1.341,
    "target_only": 1.976,
}
# The same seven medians re-derived from the 33 baseline units with the
# documented recipe, at six decimals.  Frozen here so a silent change of the
# recipe or of the baseline tree is a named failure.
BASELINE_MEDIANS_6DP = {
    "main": 0.850589,
    "regularised": 0.853742,
    "shrinkage_10": 0.973836,
    "context_group": 1.263010,
    "no_transfer": 1.263025,
    "uniform_constant_off": 1.340797,
    "target_only": 1.976016,
}
SEED_COLLAPSE_RECIPE = (
    "drop excluded rows; take the mean rel_mae across seeds per "
    "(config, series, origin); take the median over the resulting 12 units"
)
EXPECTED_CELLS = 33
EXPECTED_FINALIST_CELLS = 18
EXPECTED_BASELINE_FILES = 33
UNITS_PER_CELL = 4
UV_LOCK_SHA256 = "5b314d926a7173c5ee7fd7c36f472595e55590088fe883997fe3beb95ae179b4"
MIN_FREE_BYTES = 5 * 1024**3
FROZEN_BASELINE_COMMIT = "258a39155ce51a9ac00bf0a77677d4f0c97934a8"

DATA_SUBDIR = Path("fixed_case_studies/smart_home/data")
DATA_SIDECAR_SUBDIR = Path("fixed_case_studies/smart_home/data_sha256.json")
SOURCE_RESULTS_SUBDIR = Path("fixed_case_studies/smart_home/results/main")
SOURCE_TEMP_SUBDIR = SOURCE_RESULTS_SUBDIR / "temp_cache"
DEST_RESULTS_SUBDIR = Path("fixed_case_studies/smart_home/results/main")
DEST_TEMP_SUBDIR = DEST_RESULTS_SUBDIR / "temp_cache"
WRITER_CODE_PATHS = (
    "fixed_case_studies/common.py",
    "fixed_case_studies/run_pipeline.py",
    "fixed_case_studies/smart_home/03_run_main.py",
    "fixed_case_studies/smart_home/config.py",
    "fixed_case_studies/smart_home/runner.py",
)


class PreflightError(RuntimeError):
    """A named preflight failure (``<check>: ...``)."""

    def __init__(self, check: str, message: str) -> None:
        self.check = check
        super().__init__(f"{check}: {message}")


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def tree_digest(root: Path, *, relative_to: Path | None = None) -> dict:
    """``sha256`` over sorted ``<relpath> <sha256>`` lines (no trailing newline).

    This is the T-021 data-tree recipe reused verbatim, so the smart-home data
    digest and the stocks data digest are comparable artifacts.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    base = Path(relative_to) if relative_to is not None else root
    lines = [f"{p.relative_to(base).as_posix()} {sha256_file(p)}" for p in files]
    payload = "\n".join(lines)
    return {
        "root": str(root),
        "relative_to": str(base),
        "files": len(files),
        "bytes": int(sum(p.stat().st_size for p in files)),
        "digest": sha256_bytes(payload.encode()),
        "digest_recipe": "sha256 over sorted '<relpath> <sha256>' lines, no trailing newline",
    }


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# Cell enumeration (the frozen matrix)
# ---------------------------------------------------------------------------


def smart_home_splits() -> list[dict]:
    """The three frozen split labels, in pipeline order, with their horizons."""
    from fixed_case_studies.run_pipeline import smart_home_splits as _splits

    return _splits()


def expected_cells() -> list[dict]:
    """The 33 (origin, config, seed, tag) rows in pipeline order.

    Mirrors ``03_run_main.main``: ``for oi, split in enumerate(splits): for ci,
    name in enumerate(cfg.MAIN_MATRIX)`` with the frozen repeated-seed rule for
    the finalists and ``runner.seed_for(oi, ci)`` otherwise.  The source fit is
    one cached NUTS temperature trace per split, fitted with
    ``common.BASE_SEED``.
    """
    from fixed_case_studies import common
    from fixed_case_studies.smart_home import config as cfg
    from fixed_case_studies.smart_home.runner import seed_for

    finalists = {name for pair in cfg.FINALIST_PAIRS for name in pair}
    cells = []
    for oi, split in enumerate(smart_home_splits()):
        for ci, name in enumerate(cfg.MAIN_MATRIX):
            seeds = (
                list(common.FINALIST_SEEDS) if name in finalists else [seed_for(oi, ci)]
            )
            for seed in seeds:
                cells.append(
                    {
                        "split_index": oi,
                        "config_index": ci,
                        "origin": split["label"],
                        "config": name,
                        "seed": int(seed),
                        "source_seed": int(common.BASE_SEED),
                        "finalist": name in finalists,
                        "transfer": cfg.CONFIGS[name].tune_method is not None,
                        "train_end": split["train_end"],
                        "horizon": int(split["horizon"]),
                        "tag": common.uncertainty_tag(
                            config=name, origin=split["label"], seed=seed
                        ),
                    }
                )
    if len(cells) != EXPECTED_CELLS:
        raise PreflightError(
            "cell_enumeration",
            f"enumerated {len(cells)} cells from the frozen matrix, expected {EXPECTED_CELLS}",
        )
    finalist_cells = sum(1 for cell in cells if cell["finalist"])
    if finalist_cells != EXPECTED_FINALIST_CELLS:
        raise PreflightError(
            "cell_enumeration",
            f"enumerated {finalist_cells} finalist cells, expected {EXPECTED_FINALIST_CELLS}",
        )
    tags = [cell["tag"] for cell in cells]
    if len(set(tags)) != len(tags):
        raise PreflightError("cell_enumeration", "cell tags are not unique")
    return cells


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_data_sidecar(data_dir: Path) -> dict:
    """The three data CSVs must equal the committed ``data_sha256.json``."""
    data_dir = Path(data_dir)
    sidecar_path = data_dir.parent / "data_sha256.json"
    if not sidecar_path.exists():
        raise PreflightError("data_sha256", f"sidecar is missing: {sidecar_path}")
    sidecar = load_json(sidecar_path)
    recorded = sidecar.get("files") or {}
    if recorded != DATA_FILE_SHA256:
        raise PreflightError(
            "data_sha256",
            "the committed data_sha256.json entries differ from the frozen "
            f"constants: {recorded}",
        )
    verified = 0
    for name, expected in sorted(DATA_FILE_SHA256.items()):
        path = data_dir / name
        if not path.exists():
            raise PreflightError("data_sha256", f"data file is missing: {name}")
        digest = sha256_file(path)
        if digest != expected:
            raise PreflightError(
                "data_sha256", f"{name}: sha256 {digest} != frozen {expected}"
            )
        verified += 1
    return {
        "sidecar": str(sidecar_path),
        "sidecar_sha256": sha256_file(sidecar_path),
        "files": verified,
        "expected": DATA_FILE_SHA256,
    }


def check_data_tree(data_dir: Path) -> dict:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise PreflightError("data_tree", f"data tree is missing: {data_dir}")
    record = tree_digest(data_dir)
    if record["files"] != DATA_FILES:
        raise PreflightError(
            "data_tree", f"file count {record['files']} != frozen {DATA_FILES}"
        )
    if record["bytes"] != DATA_BYTES:
        raise PreflightError(
            "data_tree", f"byte count {record['bytes']} != frozen {DATA_BYTES}"
        )
    if record["digest"] != DATA_TREE_SHA256:
        raise PreflightError(
            "data_tree", f"digest {record['digest']} != frozen {DATA_TREE_SHA256}"
        )
    return record


def check_temp_cache(cache_dir: Path) -> dict:
    """The three cached temperature traces must be byte-identical to T-009."""
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        raise PreflightError("temp_cache", f"temperature cache is missing: {cache_dir}")
    rows = []
    for split, (expected_pkl, expected_bytes) in sorted(TEMP_TRACES.items()):
        stem = f"temp__{split}__seed{TEMP_SEED}"
        pkl = cache_dir / f"{stem}.pkl"
        sidecar = cache_dir / f"{stem}.json"
        if not pkl.exists():
            raise PreflightError("temp_cache", f"cached trace is missing: {pkl.name}")
        if not sidecar.exists():
            raise PreflightError(
                "temp_cache",
                f"cached t_scale_params sidecar is missing: {sidecar.name}",
            )
        digest = sha256_file(pkl)
        if digest != expected_pkl:
            raise PreflightError(
                "temp_cache",
                f"{pkl.name}: sha256 {digest} != frozen {expected_pkl}",
            )
        size = int(pkl.stat().st_size)
        if size != expected_bytes:
            raise PreflightError(
                "temp_cache", f"{pkl.name}: bytes {size} != frozen {expected_bytes}"
            )
        rows.append(
            {
                "split": split,
                "stem": stem,
                "pkl_sha256": digest,
                "pkl_bytes": size,
                "t_scale_sha256": sha256_file(sidecar),
                "t_scale_bytes": int(sidecar.stat().st_size),
                "fit_info_sha256": (
                    sha256_file(cache_dir / f"{stem}.fit_info.json")
                    if (cache_dir / f"{stem}.fit_info.json").exists()
                    else None
                ),
            }
        )
    pkls = sorted(cache_dir.glob("*.pkl"))
    if len(pkls) != len(TEMP_TRACES):
        raise PreflightError(
            "temp_cache",
            f"found {len(pkls)} cached .pkl files, expected {len(TEMP_TRACES)} "
            f"({[p.name for p in pkls]})",
        )
    return {
        "files": rows,
        "count": len(rows),
        "fit_info_note": (
            "no .fit_info.json sidecar exists on the reused traces (written by "
            "the T-009 runner before that sidecar); source diagnostics are "
            "recomputed from the retained posterior and sample_stats draws"
        ),
    }


def read_baseline_units(baseline_dir: Path) -> dict:
    """Read the 33 read-only baseline units files and recompute the medians."""
    import pandas as pd

    baseline_dir = Path(baseline_dir)
    if not baseline_dir.exists():
        raise PreflightError(
            "baseline_units", f"baseline directory is missing: {baseline_dir}"
        )
    units = sorted(baseline_dir.glob("units_*.csv"))
    if len(units) != EXPECTED_BASELINE_FILES:
        raise PreflightError(
            "baseline_units",
            f"found {len(units)} baseline units files, expected {EXPECTED_BASELINE_FILES}",
        )
    rows = []
    frames = []
    for path in units:
        tag = path.stem[len("units_") :]
        digest = sha256_file(path)
        pinned = PINNED_BASELINE_UNITS.get(tag)
        if pinned is not None and digest != pinned:
            raise PreflightError(
                "baseline_units",
                f"{tag}: sha256 {digest} != pinned {pinned}",
            )
        frame = pd.read_csv(path)
        if len(frame) != UNITS_PER_CELL:
            raise PreflightError(
                "baseline_units",
                f"{tag}: {len(frame)} units, expected {UNITS_PER_CELL}",
            )
        frames.append(frame)
        rows.append(
            {
                "tag": tag,
                "sha256": digest,
                "bytes": int(path.stat().st_size),
                "n_units": int(len(frame)),
                "n_excluded": int(frame["excluded"].sum()),
                "median_rel_mae": float(frame["rel_mae"].dropna().median()),
                "pinned": pinned is not None,
            }
        )
    allf = pd.concat(frames, ignore_index=True)
    kept = allf[~allf["excluded"].astype(bool)]
    collapsed = kept.groupby(["config", "series", "origin"], as_index=False)[
        "rel_mae"
    ].mean()
    medians = {
        str(name): round(float(value), 6)
        for name, value in collapsed.groupby("config")["rel_mae"].median().items()
    }
    if medians != BASELINE_MEDIANS_6DP:
        raise PreflightError(
            "baseline_units",
            f"baseline medians {medians} != frozen {BASELINE_MEDIANS_6DP}",
        )
    per_config_counts = {
        str(name): int(count)
        for name, count in collapsed.groupby("config").size().items()
    }
    return {
        "files": rows,
        "count": len(rows),
        "pinned_verified": len(PINNED_BASELINE_UNITS),
        "units_per_config": per_config_counts,
        "medians_6dp": medians,
        "recipe": SEED_COLLAPSE_RECIPE,
        "failures_file_present": (baseline_dir / "failures.csv").exists(),
        "n_failures": 0,
        "n_failures_note": (
            "the baseline directory carries no failures.csv; the T-009 run "
            "recorded 33/33 cells and the brief pins n_failures=0"
        ),
    }


_PROGRESS_ROW = r"^\|\s*`([a-z0-9_]+)`\s*\|\s*([0-9.]+)\s*\|\s*(\d+)\s*\|\s*([0-9]+)%\s*\|\s*(\d+)\s*\|$"


def check_progress_medians(progress_path: Path) -> dict:
    """Parse the committed PROGRESS.md smart-home table and match the brief."""
    import re

    progress_path = Path(progress_path)
    if not progress_path.exists():
        raise PreflightError(
            "progress_medians",
            f"PROGRESS.md is missing: {progress_path} (the committed aggregate is required)",
        )
    text = progress_path.read_text()
    start = text.find("## Smart home")
    if start < 0:
        raise PreflightError(
            "progress_medians", "PROGRESS.md has no '## Smart home' section"
        )
    section = text[start:]
    end = section.find("\n## ", 1)
    if end > 0:
        section = section[:end]
    pattern = re.compile(_PROGRESS_ROW)
    found: dict[str, dict] = {}
    for line in section.splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        name, median, units, share, failed = match.groups()
        found[name] = {
            "median": float(median),
            "units": int(units),
            "share_below_1": int(share),
            "failed_cells": int(failed),
        }
    missing = sorted(set(PROGRESS_MEDIANS) - set(found))
    if missing:
        raise PreflightError(
            "progress_medians",
            f"PROGRESS.md smart-home table is missing row(s) {missing}",
        )
    for name, expected in sorted(PROGRESS_MEDIANS.items()):
        row = found[name]
        if abs(row["median"] - expected) > 5e-4:
            raise PreflightError(
                "progress_medians",
                f"{name}: PROGRESS.md median {row['median']} != frozen {expected}",
            )
        if row["units"] != 12:
            raise PreflightError(
                "progress_medians", f"{name}: {row['units']} units, expected 12"
            )
        if row["failed_cells"] != 0:
            raise PreflightError(
                "progress_medians",
                f"{name}: {row['failed_cells']} failed cells in PROGRESS.md",
            )
    return {
        "path": str(progress_path),
        "sha256": sha256_file(progress_path),
        "rows": {name: found[name] for name in sorted(PROGRESS_MEDIANS)},
        "frozen_3dp": PROGRESS_MEDIANS,
    }


def uv_lock_relation(lock_path: Path) -> dict:
    """The lock must be the frozen T-021 lock (5b314d92...), exactly."""
    lock_path = Path(lock_path)
    if not lock_path.exists():
        raise PreflightError("uv_lock", f"uv.lock is missing: {lock_path}")
    digest = sha256_file(lock_path)
    if digest != UV_LOCK_SHA256:
        raise PreflightError(
            "uv_lock", f"sha256 {digest} != frozen {UV_LOCK_SHA256}"
        )
    parsed = tomllib.loads(lock_path.read_text())
    packages = {
        entry["name"]: entry["version"] for entry in parsed.get("package", [])
    }
    for name in ("h5netcdf", "h5py"):
        if name not in packages:
            raise PreflightError(
                "uv_lock", f"the reproducibility extra is missing {name} from uv.lock"
            )
    return {
        "sha256": digest,
        "relation": "exact",
        "packages": {key: packages[key] for key in ("h5netcdf", "h5py")},
    }


def check_netcdf_engine() -> dict:
    try:
        from fixed_case_studies import common
    except Exception as err:  # pragma: no cover - environmental
        raise PreflightError(
            "netcdf_engine", f"cannot import fixed_case_studies: {err}"
        ) from err
    try:
        engine = common.require_netcdf_engine()
    except Exception as err:
        raise PreflightError(
            "netcdf_engine",
            "no NetCDF4 write engine (netCDF4 or h5netcdf+h5py): run "
            "`uv sync --extra reproducibility`; " + str(err),
        ) from err
    if engine != "h5netcdf":
        raise PreflightError(
            "netcdf_engine", f"engine {engine!r} != the frozen 'h5netcdf'"
        )
    import h5netcdf
    import h5py

    return {
        "engine": engine,
        "h5netcdf": h5netcdf.__version__,
        "h5py": h5py.__version__,
    }


def check_disk_free(path: Path, minimum_bytes: int = MIN_FREE_BYTES) -> dict:
    target = Path(path)
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    if usage.free < minimum_bytes:
        raise PreflightError(
            "disk_free",
            f"{usage.free} bytes free under {target} < required {minimum_bytes}",
        )
    return {
        "path": str(target),
        "free_bytes": int(usage.free),
        "required_bytes": int(minimum_bytes),
    }


def check_cell_tags_absent(results_dir: Path, cells: list[dict]) -> dict:
    results_dir = Path(results_dir)
    prefixes = (
        ("manifest", "json"),
        ("units", "csv"),
        ("source_posterior", "nc"),
        ("predictive_draws", "npz"),
        ("per_horizon_errors", "csv"),
        ("transferred_prior", "json"),
    )
    present = []
    if results_dir.exists():
        for cell in cells:
            for prefix, suffix in prefixes:
                name = f"{prefix}_{cell['tag']}.{suffix}"
                if (results_dir / name).exists():
                    present.append(name)
    if present:
        raise PreflightError(
            "cell_tags_absent",
            f"{len(present)} cell artifact(s) already exist under {results_dir}: "
            f"{present[:5]}",
        )
    return {"cells": len(cells), "present": 0, "results_dir": str(results_dir)}


def check_source_tree(source_root: Path) -> dict:
    """Digest and full listing of the read-only T-009 baseline tree."""
    source_root = Path(source_root)
    results = source_root / SOURCE_RESULTS_SUBDIR
    if not results.exists():
        raise PreflightError(
            "source_tree", f"T-009 smart-home results are missing: {results}"
        )
    record = tree_digest(results)
    listing = [
        {
            "path": p.relative_to(results).as_posix(),
            "sha256": sha256_file(p),
            "bytes": int(p.stat().st_size),
        }
        for p in sorted(results.rglob("*"))
        if p.is_file()
    ]
    record["listing"] = listing
    record["listing_digest"] = sha256_bytes(
        "\n".join(f"{row['path']} {row['sha256']} {row['bytes']}" for row in listing).encode()
    )
    return record


def check_writer_code(repo_root: Path) -> dict:
    """Record the exact writer code the run executes (idempotency input)."""
    repo_root = Path(repo_root)
    lines = []
    files = {}
    for rel in WRITER_CODE_PATHS:
        path = repo_root / rel
        if not path.exists():
            raise PreflightError("writer_code", f"writer code is missing: {rel}")
        digest = sha256_file(path)
        files[rel] = digest
        lines.append(f"{rel} {digest}")
    return {
        "files": files,
        "code_sha256": sha256_bytes("\n".join(lines).encode()),
    }


def baseline_data_defect() -> dict:
    """Name the frozen-loader egress this run cannot avoid (RV-037-F2 class)."""
    return {
        "loader": "src/vangja/datasets/loaders.py:452 load_kaggle_temperature, "
        ":554 load_smart_home_readings",
        "network_call": (
            "kagglehub.dataset_download() resolves the latest dataset version over "
            "api.kaggle.com even when the payload is cached "
            "(kagglehub 1.0.2 DatasetHttpResolver._resolve -> _get_current_version)"
        ),
        "consequence": (
            "the frozen runner path makes one metadata request per dataset; no "
            "bytes are downloaded, the fetch stage is not selected, and the frozen "
            "data tree digest is identical before and after the run"
        ),
    }


# ---------------------------------------------------------------------------
# Copy
# ---------------------------------------------------------------------------


def copy_frozen_inputs(
    source_root: Path,
    dest_root: Path,
    *,
    data_root: Path,
    baseline_dir: Path,
) -> dict:
    """Copy data/, the cached temperature traces and the baseline units in.

    The T-009 tree is only ever read; the copies are hash-verified by the
    checks that follow.  The baseline units are chmod'ed read-only so a later
    step cannot "fix" the comparison.
    """
    source_root = Path(source_root)
    dest_root = Path(dest_root)
    data_root = Path(data_root)
    baseline_dir = Path(baseline_dir)
    copied = []

    data_src = data_root / DATA_SUBDIR
    data_dst = dest_root / DATA_SUBDIR
    if not data_src.exists():
        raise PreflightError("copy", f"data tree is missing at the source: {data_src}")
    data_dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(data_src.glob("*.csv")):
        shutil.copy2(path, data_dst / path.name)
    sidecar_src = data_root / DATA_SIDECAR_SUBDIR
    if sidecar_src.exists():
        shutil.copy2(sidecar_src, dest_root / DATA_SIDECAR_SUBDIR)
    copied.append(
        {
            "path": str(DATA_SUBDIR),
            "files": len(list(data_dst.glob("*.csv"))),
            "source": str(data_src),
        }
    )

    temp_src = source_root / SOURCE_TEMP_SUBDIR
    temp_dst = dest_root / DEST_TEMP_SUBDIR
    if not temp_src.exists():
        raise PreflightError("copy", f"temperature cache is missing: {temp_src}")
    temp_dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(temp_src.glob("temp__*")):
        shutil.copy2(path, temp_dst / path.name)
    copied.append(
        {
            "path": str(DEST_TEMP_SUBDIR),
            "files": len(list(temp_dst.glob("temp__*"))),
            "source": str(temp_src),
        }
    )

    units_src = source_root / SOURCE_RESULTS_SUBDIR
    baseline_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(units_src.glob("units_*.csv")):
        target = baseline_dir / path.name
        shutil.copy2(path, target)
        os.chmod(target, 0o444)
        count += 1
    copied.append(
        {
            "path": str(baseline_dir),
            "files": count,
            "source": str(units_src),
            "mode": "0444 read-only",
        }
    )
    return {"copied": copied}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass
class Preflight:
    repo_root: Path
    source_root: Path
    data_root: Path
    baseline_dir: Path
    out_path: Path | None = None
    min_free_gb: float = 5.0
    checks: list[dict] = field(default_factory=list)
    cells: list[dict] = field(default_factory=list)

    def run_check(self, name: str, fn, *args, **kwargs) -> dict:
        try:
            detail = fn(*args, **kwargs)
        except PreflightError as err:
            self.checks.append(
                {"name": name, "status": "failed", "error": str(err), "detail": None}
            )
            raise
        except Exception as err:
            message = f"{name}: {type(err).__name__}: {err}"
            self.checks.append(
                {"name": name, "status": "failed", "error": message, "detail": None}
            )
            raise PreflightError(name, f"{type(err).__name__}: {err}") from err
        self.checks.append(
            {"name": name, "status": "ok", "error": None, "detail": detail}
        )
        return detail

    def payload(
        self, *, status: str, error: str | None = None, extra: dict | None = None
    ) -> dict:
        return {
            "schema": SCHEMA,
            "task_id": TASK_ID,
            "status": status,
            "error": error,
            "generated_at": datetime.now().isoformat(),
            "repo_root": str(self.repo_root),
            "source_root": str(self.source_root),
            "baseline_dir": str(self.baseline_dir),
            "checks": self.checks,
            "cells": self.cells,
            "expectations": {
                "data_sha256": DATA_TREE_SHA256,
                "data_files": DATA_FILES,
                "data_bytes": DATA_BYTES,
                "temp_traces": {k: v[0] for k, v in TEMP_TRACES.items()},
                "baseline_units_files": EXPECTED_BASELINE_FILES,
                "baseline_medians_6dp": BASELINE_MEDIANS_6DP,
                "progress_medians_3dp": PROGRESS_MEDIANS,
                "uv_lock_sha256": UV_LOCK_SHA256,
                "cells": EXPECTED_CELLS,
                "finalist_cells": EXPECTED_FINALIST_CELLS,
                "frozen_baseline_commit": FROZEN_BASELINE_COMMIT,
                "seed_collapse_recipe": SEED_COLLAPSE_RECIPE,
            },
            "loader_egress": baseline_data_defect(),
            **(extra or {}),
        }


def run_preflight(
    repo_root: Path,
    *,
    source_root: Path,
    data_root: Path,
    baseline_dir: Path,
    min_free_gb: float = 5.0,
    out_path: Path | None = None,
) -> dict:
    """Run every check in order; raise :class:`PreflightError` on the first failure."""
    pre = Preflight(
        repo_root=Path(repo_root),
        source_root=Path(source_root),
        data_root=Path(data_root),
        baseline_dir=Path(baseline_dir),
        out_path=out_path,
    )
    try:
        pre.cells = expected_cells()
        pre.run_check("cell_enumeration", lambda: {
            "cells": len(pre.cells),
            "finalist_cells": sum(1 for c in pre.cells if c["finalist"]),
            "origins": sorted({c["origin"] for c in pre.cells}),
            "configs": sorted({c["config"] for c in pre.cells}),
        })
        pre.run_check("data_sha256", check_data_sidecar, pre.repo_root / DATA_SUBDIR)
        pre.run_check("data_tree", check_data_tree, pre.repo_root / DATA_SUBDIR)
        pre.run_check("temp_cache", check_temp_cache, pre.repo_root / DEST_TEMP_SUBDIR)
        pre.run_check("baseline_units", read_baseline_units, pre.baseline_dir)
        pre.run_check(
            "progress_medians", check_progress_medians, pre.repo_root / "PROGRESS.md"
        )
        pre.run_check("uv_lock", uv_lock_relation, pre.repo_root / "uv.lock")
        pre.run_check("writer_code", check_writer_code, pre.repo_root)
        pre.run_check("netcdf_engine", check_netcdf_engine)
        pre.run_check(
            "disk_free", check_disk_free, pre.repo_root, int(min_free_gb * 1024**3)
        )
        pre.run_check(
            "cell_tags_absent",
            check_cell_tags_absent,
            pre.repo_root / DEST_RESULTS_SUBDIR,
            pre.cells,
        )
        pre.run_check("source_tree", check_source_tree, pre.source_root)
    except PreflightError as err:
        payload = pre.payload(status="failed", error=str(err))
        if out_path is not None:
            _write_json(out_path, payload)
        raise
    payload = pre.payload(status="ok")
    if out_path is not None:
        _write_json(out_path, payload)
    return payload


def _write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=MAIN_CHECKOUT / ".pi/state/worktrees/T-009",
        help="the T-009 worktree holding the gitignored smart-home baseline (read-only)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=MAIN_CHECKOUT,
        help="the checkout holding fixed_case_studies/smart_home/data (read-only)",
    )
    parser.add_argument("--repo-root", type=Path, default=ROOT, help="the run worktree")
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=None,
        help="read-only copy of the 33 baseline units files (default: "
        ".pi/artifacts/tasks/T-022/baseline)",
    )
    parser.add_argument("--out", type=Path, default=None, help="preflight.json path")
    parser.add_argument("--min-free-gb", type=float, default=5.0)
    parser.add_argument("--copy", action="store_true", help="copy the frozen inputs first")
    args = parser.parse_args(argv)

    baseline_dir = (
        args.baseline_dir
        if args.baseline_dir is not None
        else MAIN_CHECKOUT / ".pi/artifacts/tasks/T-022/baseline"
    )

    if args.copy:
        before = check_source_tree(args.source_root)
        copied = copy_frozen_inputs(
            args.source_root,
            args.repo_root,
            data_root=args.data_root,
            baseline_dir=baseline_dir,
        )
        after = check_source_tree(args.source_root)
        if before["digest"] != after["digest"]:
            raise SystemExit(
                "source_tree: the T-009 tree changed during the copy "
                f"({before['digest']} -> {after['digest']})"
            )
    else:
        before = after = None
        copied = None

    try:
        payload = run_preflight(
            args.repo_root,
            source_root=args.source_root,
            data_root=args.data_root,
            baseline_dir=baseline_dir,
            min_free_gb=args.min_free_gb,
            out_path=args.out,
        )
    except PreflightError as err:
        print(f"PREFLIGHT FAILED: {err}", file=sys.stderr)
        return 1
    if copied is not None:
        payload["copy"] = copied
        payload["source_tree_before"] = before
        payload["source_tree_after"] = after
        if args.out is not None:
            _write_json(args.out, payload)
    print(
        f"preflight ok: {len(payload['checks'])} checks, "
        f"{len(payload['cells'])} cells, baseline "
        f"{payload['baseline_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
