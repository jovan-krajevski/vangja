# ruff: noqa: N999, ISC004
"""Four-arm transfer x hierarchy attribution stage (T-033 / PLAN P1-5).

    python fixed_case_studies/stocks/12_four_arm.py --preflight
    python fixed_case_studies/stocks/12_four_arm.py --plan
    python fixed_case_studies/stocks/12_four_arm.py --run --resume
    python fixed_case_studies/stocks/12_four_arm.py --collect
    python fixed_case_studies/stocks/12_four_arm.py --check

Post-hoc descriptive analysis on the 24 frozen retrospective development
origins (``DEV_ORIGINS``): the missing ``combined`` arm (arm 4) is fitted with
the frozen config via ``runner.run_cell`` (``source_method="advi"`` reusing the
24 cached ADVI source triples read-only), arms 1-3 are reused read-only from
the frozen T-009 development results tree, and the four-arm table plus the 7
pre-declared paired/2x2 contrasts are written to the thin bundle
``fixed_case_studies/four_arm/``.  Design:
``fixed_case_studies/four_arm/DESIGN.md`` + ``DESIGN.sha256``.  No selection,
ranking, re-scoring, confirmation stage, data fetch/network, GPU or HPC; no
calibration/covariance/seed/§11/paper claim.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from fixed_case_studies import common
from fixed_case_studies.stocks import config as stock_config
from fixed_case_studies.stocks import runner

STAGE = "four_arm"
STUDY = "stocks"
TASK_ID = "T-033"
BASE_SHA = "5d4063d5a715a76c8a0b0d0ba18a5c3921370a4c"
BRANCH = "work/T-033-p15-four-arm"
COMBINED_CONFIG_INDEX = len(stock_config.MAIN_MATRIX)

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCKS_DIR = Path(__file__).resolve().parent
FIXED_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = STOCKS_DIR / "data"
PROTOCOL_DIR = FIXED_DIR / "protocol"
CONFIRMATION_DIR = FIXED_DIR / "confirmation"
BUNDLE_DIR = FIXED_DIR / "four_arm"
DESIGN_PATH = BUNDLE_DIR / "DESIGN.md"
DESIGN_SIDECAR = BUNDLE_DIR / "DESIGN.sha256"
STAGE_PATH = Path(__file__).resolve()
CONFIG_PATH = STOCKS_DIR / "config.py"
COMMON_PATH = FIXED_DIR / "common.py"
RUNNER_PATH = STOCKS_DIR / "runner.py"
ORIGINS_PATH = PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv"
ORIGINS_SIDECAR = PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256"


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


MAIN_WORKTREE = _main_worktree()
DEV_RESULTS_DIR = (
    MAIN_WORKTREE
    / ".pi"
    / "state"
    / "worktrees"
    / "T-009"
    / "fixed_case_studies"
    / "stocks"
    / "results"
    / "development"
)
RESULTS_ROOT = STOCKS_DIR / "results" / "four_arm"
ARTIFACT_DIR = MAIN_WORKTREE / ".pi" / "artifacts" / "tasks" / TASK_ID
LEDGER_EXPERIMENTS_PATH = MAIN_WORKTREE / ".pi" / "state" / "EXPERIMENTS.jsonl"

FROZEN_CONFIG_SHA = "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52"
FROZEN_ORIGINS_SHA = "ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0"
FROZEN_CONFIRMATION_MANIFEST_SHA = (
    "8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5"
)
FROZEN_CONFIRMATION_AGGREGATE_SHA = (
    "dfcb1fa1513091b25c3777ad5bc6ad1cf9be4a5eda8e36c9d97b50c029c472d0"
)
FROZEN_CONFIRMATION_CELLS_SHA = (
    "ef13c1ce94310831dafe4da39e040798509fbb35021706fba59cff7729158562"
)
FROZEN_DEV_SUMMARY_SHA = (
    "621c0ed3d7335df387a85b5e013b0bcbb1cbac40b086053088f033245c59b787"
)
FROZEN_DATA_FILES = 614
FROZEN_DATA_BYTES = 565242193
FROZEN_DATA_DIGEST = "177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5"
FROZEN_DATA_DIGEST_RECIPE = (
    "sha256 over sorted '<relpath> <sha256>' lines relative to the stocks "
    "data root, no trailing newline"
)
FROZEN_SOURCE_CACHE_FILES = 48
FROZEN_SOURCE_CACHE_DIGEST = (
    "799652371c6f581749e9ea3c45fe00537485979e3e34202e5457bdcc92e7baf0"
)

EXPECTED_UNITS_PER_ARM = 8925
EXPECTED_JOINED_UNITS = 8925
EXPECTED_SERIES = 386
EXPECTED_ORIGINS = 24
EXPECTED_CELLS = 96
EXPECTED_DEV_CELLS = 72
EXPECTED_COMBINED_CELLS = 24
EXPECTED_PER_ORIGIN_MIN = 363
EXPECTED_PER_ORIGIN_MAX = 379
EXPECTED_REAUDIT_ROWS = 27
EXPECTED_REAUDIT_LOGS = 44
EXPECTED_REAUDIT_STATUS_COUNTS = {
    "fixed": 15,
    "still-open": 12,
    "refuted": 0,
    "retired": 0,
}
CONTEXT_FORBIDDEN = ("^GSPC", "source", "GC=F")
ACTIVE_EXPERIMENT_STATUSES = ("queued", "running", "collecting", "requeue_requested")

ARM_ORDER = [
    {"arm_id": 1, "config": "target_only"},
    {"arm_id": 2, "config": "transfer_only"},
    {"arm_id": 3, "config": "context_group"},
    {"arm_id": 4, "config": "combined"},
]
ARM_CONFIGS = tuple(arm["config"] for arm in ARM_ORDER)
DEV_ARM_CONFIGS = ("target_only", "transfer_only", "context_group")
ARM_BY_CONFIG = {arm["config"]: arm["arm_id"] for arm in ARM_ORDER}
ARM_BY_ID = {arm["arm_id"]: arm["config"] for arm in ARM_ORDER}

EXPECTED_ARM_FIELDS = {
    "target_only": {
        "description": (
            "Arm 1: no transfer, individual pooling, no context group. "
            "Isolated per-stock Prophet-like Vangja (honest relabel of the "
            "former 'Prophet' arm)."
        ),
        "fs_loss_factor": 0.0,
        "fs_pool": "individual",
        "fs_shrinkage": 100,
        "high_weight_subset": False,
        "include_context_group": False,
        "lt_loss_factor": 0.0,
        "lt_pool": "individual",
        "lt_shrinkage": 100,
        "n_changepoints": 25,
        "name": "target_only",
        "negative_control": False,
        "tune_method": None,
    },
    "transfer_only": {
        "description": (
            "Arm 2 (protocol): transfer prior from the S&P 500 posterior "
            "+ individual pooling; no hierarchical pooling, no context "
            "group. Isolates the pure effect of the informed prior."
        ),
        "fs_loss_factor": 0.0,
        "fs_pool": "individual",
        "fs_shrinkage": 100,
        "high_weight_subset": False,
        "include_context_group": False,
        "lt_loss_factor": 1.0,
        "lt_pool": "individual",
        "lt_shrinkage": 100,
        "n_changepoints": 25,
        "name": "transfer_only",
        "negative_control": False,
        "tune_method": "prior_from_idata",
    },
    "context_group": {
        "description": (
            "Arm 3: S&P 500 included as an additional hierarchical group "
            "(co-learning) but no transfer prior."
        ),
        "fs_loss_factor": 0.0,
        "fs_pool": "partial",
        "fs_shrinkage": 100,
        "high_weight_subset": False,
        "include_context_group": True,
        "lt_loss_factor": 1.0,
        "lt_pool": "partial",
        "lt_shrinkage": 100,
        "n_changepoints": 25,
        "name": "context_group",
        "negative_control": False,
        "tune_method": None,
    },
    "combined": {
        "description": (
            "Arm 4: transfer prior AND S&P 500 as a hierarchical group "
            "(confounds the two contributions; only run to reproduce the "
            "former headline, not to attribute gains)."
        ),
        "fs_loss_factor": 0.0,
        "fs_pool": "partial",
        "fs_shrinkage": 100,
        "high_weight_subset": False,
        "include_context_group": True,
        "lt_loss_factor": 1.0,
        "lt_pool": "partial",
        "lt_shrinkage": 100,
        "n_changepoints": 25,
        "name": "combined",
        "negative_control": False,
        "tune_method": "prior_from_idata",
    },
}

CONTRASTS = [
    {
        "contrast_id": "transfer_only_minus_target_only",
        "formula": "m_2 - m_1",
        "arms": [1, 2],
    },
    {
        "contrast_id": "context_group_minus_target_only",
        "formula": "m_3 - m_1",
        "arms": [1, 3],
    },
    {
        "contrast_id": "combined_minus_context_group",
        "formula": "m_4 - m_3",
        "arms": [3, 4],
    },
    {
        "contrast_id": "combined_minus_transfer_only",
        "formula": "m_4 - m_2",
        "arms": [2, 4],
    },
    {
        "contrast_id": "interaction_difference_in_differences",
        "formula": "(m_4 - m_3) - (m_2 - m_1)",
        "arms": [1, 2, 3, 4],
    },
    {
        "contrast_id": "main_effect_transfer",
        "formula": "((m_2 - m_1) + (m_4 - m_3)) / 2",
        "arms": [1, 2, 3, 4],
    },
    {
        "contrast_id": "main_effect_hierarchy",
        "formula": "((m_3 - m_1) + (m_4 - m_2)) / 2",
        "arms": [1, 2, 3, 4],
    },
]

ARM_SUMMARY_COLUMNS = [
    "arm_id",
    "config",
    "n_units",
    "median",
    "mean",
    "q1",
    "q3",
    "prop_below_1",
    "n_excluded",
    "n_failures",
]
CONTRAST_COLUMNS = [
    "contrast_id",
    "formula",
    "n_paired_units",
    "n_origins",
    "n_series",
    "median_diff",
    "mean_diff",
    "q1_diff",
    "q3_diff",
    "iqr_diff",
    "n_diff_lt_0",
    "n_diff_gt_0",
    "n_diff_eq_0",
    "prop_diff_lt_0",
    "prop_diff_gt_0",
]
PER_ORIGIN_COLUMNS = [
    "origin",
    "arm_id",
    "config",
    "seed",
    "n_units",
    "n_excluded",
    "n_failures",
    "median",
    "mean",
    "q1",
    "q3",
    "prop_below_1",
]
ACCOUNTING_COLUMNS = [
    "origin",
    "arm_id",
    "config",
    "seed",
    "source_kind",
    "source_method",
    "cell_complete",
    "n_units",
    "n_excluded",
    "n_failures",
    "n_join_units",
    "n_units_not_joined",
    "units_sha256",
    "manifest_sha256",
]
FAILURE_COLUMNS = [
    "arm_id",
    "config",
    "origin",
    "seed",
    "stage",
    "error_type",
    "error",
]
BUNDLE_TABLES = [
    "arm_summary.csv",
    "contrast_summary.csv",
    "per_origin_summary.csv",
    "accounting.csv",
    "failures.csv",
]
SEALED_BUNDLE_DIRS = [
    "confirmation",
    "section11",
    "section11_smart_home",
    "map_multistart",
    "historical" + "_provenance",
    "negative_control",
    "repeated_seeds",
    "posterior_predictive",
    "negative_transfer",
]
NON_CLAIMS = [
    "Post-hoc descriptive analysis of already-observed retrospective development outcomes (observed at T-008/T-009); not pre-registered before development outcomes and not a confirmation claim.",
    "No confirmation-origin fit, no confirmation scoring, no re-scoring, no selection or ranking; combined is never used to select or rank a configuration.",
    "The four frozen arms are not a clean factorial: target_only lt_loss_factor=0.0 vs 1.0 in arms 2-4, individual pooling (arms 1-2) vs partial (arms 3-4), context group only arms 3-4, tune_method only arms 2/4; lt_loss_factor is inert in arms 1 and 3 because tune_method=None suppresses idata and the trend potential; combined_minus_context_group toggles tune_method (transferred prior + active trend potential), single frozen-field but not prior-only; no pure causal/interaction attribution claim.",
    "The 8,925 units per arm are dependent: 386 distinct stock series across 24 monthly origins with overlapping 365-day horizons and shared market shocks; no significance test, p-value, nominal-confidence interval, standard error, multiplicity adjustment, population or causal claim.",
    "Reused ^GSPC context posteriors are the frozen T-009 mean-field ADVI source cache (source_method=advi); no MCMC, calibration, coverage, CRPS, PIT, sharpness, interval-validity or covariance/joint-transfer claim.",
    "No seed-distribution/seed-variability claim, no §11 posterior-predictive claim, no negative-transfer regime or seasonal-potential diagnostic claim, no negative-control or parametric-transfer sensitivity claim, no paper/** or CLAIMS.json edit, no merge or self-review.",
    "Raw units, forecasts and the results tree are gitignored/machine-local; clone verification is limited to the committed tables, hashes, inputs and fixed point (disclosed fixed-point ceiling for non-derivable metadata).",
]


# ---------------------------------------------------------------------------
# Small deterministic I/O helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_text(payload) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict) -> None:
    _atomic_write_text(path, _json_text(payload))


def _csv_text(rows: list[dict], columns: list[str]) -> str:
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=columns, lineterminator="\n", extrasaction="ignore"
    )
    writer.writeheader()
    for row in rows:
        norm = {}
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                norm[col] = repr(value)
            elif isinstance(value, (np.floating,)):
                norm[col] = repr(float(value))
            elif isinstance(value, (np.integer,)):
                norm[col] = str(int(value))
            elif isinstance(value, (np.bool_, bool)):
                norm[col] = "True" if bool(value) else "False"
            elif value is None:
                norm[col] = ""
            else:
                norm[col] = value
        writer.writerow(norm)
    return buf.getvalue()


def _atomic_write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    _atomic_write_text(path, _csv_text(rows, columns))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _display_path(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def _default_artifact_dir() -> Path:
    return ARTIFACT_DIR


def _default_results_root() -> Path:
    return RESULTS_ROOT


def _default_dev_results_root() -> Path:
    return DEV_RESULTS_DIR


def _safe_ticker_filename(ticker: str) -> str:
    return str(ticker).replace("^", "_").replace("/", "_").replace(".", "_")


def _parse_sha256sums(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise SystemExit(f"malformed SHA256SUMS line in {path}: {line!r}")
        digest, name = parts[0], parts[1].strip()
        if name in entries:
            raise SystemExit(f"duplicate SHA256SUMS entry in {path}: {name}")
        entries[name] = digest
    return entries


def _verify_sums_dir(directory: Path, label: str) -> dict:
    sums_path = directory / "SHA256SUMS"
    if not sums_path.exists():
        raise SystemExit(f"sealed bundle red: {label} missing {sums_path}")
    entries = _parse_sha256sums(sums_path)
    if not entries:
        raise SystemExit(f"sealed bundle red: {label} empty SHA256SUMS")
    for name, expected in sorted(entries.items()):
        path = directory / name
        if not path.exists():
            # Some bundles (e.g. reaudit) record repo-root-relative paths.
            path = FIXED_DIR.parent / name
        if not path.exists():
            raise SystemExit(f"sealed bundle red: {label} missing {name}")
        actual = _sha256(path)
        if actual != expected:
            raise SystemExit(
                f"sealed bundle red: {label}/{name} sha256 {actual} != {expected}"
            )
    return {"files": len(entries), "ok": True, "sums_sha256": _sha256(sums_path)}


# ---------------------------------------------------------------------------
# Design, arms, frozen inputs
# ---------------------------------------------------------------------------


def design_digest(bundle_dir: Path | None = None) -> str:
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    design = bundle / "DESIGN.md"
    sidecar = bundle / "DESIGN.sha256"
    if not design.exists():
        raise SystemExit(f"design missing: {design}")
    if not sidecar.exists():
        raise SystemExit(f"design sidecar missing: {sidecar}")
    stored = sidecar.read_text(encoding="utf-8").strip().split()
    expected = stored[0] if stored else ""
    actual = _sha256(design)
    if actual != expected:
        raise SystemExit(
            f"DESIGN.sha256 mismatch: {design} sha256 {actual} != {expected}"
        )
    return actual


def arm_definitions(config_path: Path | None = None) -> list[dict]:
    path = Path(config_path) if config_path is not None else CONFIG_PATH
    if _sha256(path) != FROZEN_CONFIG_SHA:
        raise SystemExit(
            f"frozen config hash mismatch: {path} sha256 "
            f"{_sha256(path)} != {FROZEN_CONFIG_SHA}"
        )
    arms = []
    for arm in ARM_ORDER:
        name = arm["config"]
        cfg = stock_config.CONFIGS[name]
        fields = asdict(cfg)
        expected = EXPECTED_ARM_FIELDS[name]
        for key, value in expected.items():
            if fields.get(key) != value:
                raise SystemExit(
                    f"frozen arm config mismatch: {name}.{key} "
                    f"{fields.get(key)!r} != {value!r}"
                )
        arms.append(
            {
                "arm_id": arm["arm_id"],
                "config": name,
                "fields": fields,
                "effective_trend_potential": (
                    "active"
                    if cfg.tune_method is not None and cfg.lt_loss_factor != 0.0
                    else "inactive"
                ),
            }
        )
    return arms


def combined_seed_for(origin_index: int) -> int:
    return int(runner.seed_for(origin_index, COMBINED_CONFIG_INDEX))


def dev_seed_for(origin_index: int, config: str) -> int:
    return int(runner.seed_for(origin_index, stock_config.MAIN_MATRIX.index(config)))


def source_seed_for(origin: str) -> int:
    return int(runner.source_seed_for(origin))


def _frozen_universe(origin: str, data_dir: Path | None = None) -> list[str]:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    path = root / "universe" / f"universe_{origin}.csv"
    if not path.exists():
        raise SystemExit(f"Frozen universe missing for origin {origin}: {path}")
    frame = pd.read_csv(path)
    if "ticker" not in frame.columns:
        raise SystemExit(f"Frozen universe for {origin} has no ticker column: {path}")
    tickers = [str(t) for t in frame["ticker"].dropna().tolist()]
    if not tickers:
        raise SystemExit(f"Frozen universe for {origin} is empty: {path}")
    return tickers


def _data_tree(data_dir: Path | None = None) -> dict:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    if not root.exists():
        raise SystemExit(f"Stocks data tree missing: {root}")
    entries = []
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            total += path.stat().st_size
            entries.append(f"{path.relative_to(root).as_posix()} {_sha256(path)}")
    digest = hashlib.sha256("\n".join(entries).encode()).hexdigest()
    return {
        "files": len(entries),
        "bytes": total,
        "digest": digest,
        "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
    }


def _sealed_record(sealed: dict) -> dict:
    """Stable projection of sealed-bundle status: file counts/ok, no volatile sums.

    SHA256SUMS digests are verified green at collect/check time rather than
    pinned in MANIFEST.json: the disclosed re-audit reseal after the README
    edit changes reaudit/** and would otherwise make the manifest digest depend
    on the README that cites it.
    """
    return {
        name: {key: value for key, value in item.items() if key != "sums_sha256"}
        for name, item in sealed.items()
    }


def _sealed_bundles(check_reaudit_status: bool = True) -> dict:
    out = {}
    for name in SEALED_BUNDLE_DIRS:
        out[name] = _verify_sums_dir(FIXED_DIR / name, name)
    cov_dir = FIXED_DIR / "covariance_comparison"
    design = cov_dir / "DESIGN.md"
    sidecar = cov_dir / "DESIGN.sha256"
    if not design.exists() or not sidecar.exists():
        raise SystemExit(
            "sealed bundle red: covariance_comparison DESIGN sidecar missing"
        )
    stored = sidecar.read_text(encoding="utf-8").strip().split()[0]
    actual = _sha256(design)
    if actual != stored:
        raise SystemExit(
            f"sealed bundle red: covariance_comparison DESIGN sha256 {actual} != {stored}"
        )
    out["covariance_comparison"] = {"files": 2, "ok": True, "design_sha256": actual}
    reaudit = FIXED_DIR / "reaudit"
    reaudit_info = _verify_sums_dir(reaudit, "reaudit")
    if reaudit_info["files"] != 46:
        raise SystemExit(
            f"sealed bundle red: reaudit SHA256SUMS has {reaudit_info['files']} entries, expected 46"
        )
    if check_reaudit_status:
        fs_path = reaudit / "FINDING_STATUS.json"
        manifest_path = reaudit / "MANIFEST.json"
        if not fs_path.exists() or not manifest_path.exists():
            raise SystemExit("sealed bundle red: reaudit status/manifest missing")
        status = common.load_json(fs_path)
        if status.get("status_counts") != EXPECTED_REAUDIT_STATUS_COUNTS:
            raise SystemExit(
                "sealed bundle red: reaudit status_counts "
                f"{status.get('status_counts')} != {EXPECTED_REAUDIT_STATUS_COUNTS}"
            )
        rows = status.get("rows", status.get("findings", []))
        if len(rows) != EXPECTED_REAUDIT_ROWS:
            raise SystemExit(
                f"sealed bundle red: reaudit rows {len(rows)} != {EXPECTED_REAUDIT_ROWS}"
            )
        manifest = common.load_json(manifest_path)
        logs = manifest.get("logs", [])
        if len(logs) != EXPECTED_REAUDIT_LOGS:
            raise SystemExit(
                f"sealed bundle red: reaudit MANIFEST.logs {len(logs)} != {EXPECTED_REAUDIT_LOGS}"
            )
    out["reaudit"] = reaudit_info
    return out


def _verify_confirmation(confirmation_dir: Path) -> dict:
    manifest = confirmation_dir / "MANIFEST.json"
    aggregate = confirmation_dir / "aggregate_by_config.csv"
    cells = confirmation_dir / "cells.csv"
    for path in (manifest, aggregate, cells):
        if not path.exists():
            raise SystemExit(f"confirmation input missing: {path}")
    if _sha256(manifest) != FROZEN_CONFIRMATION_MANIFEST_SHA:
        raise SystemExit(
            "confirmation MANIFEST.json sha256 mismatch: "
            f"{_sha256(manifest)} != {FROZEN_CONFIRMATION_MANIFEST_SHA}"
        )
    if _sha256(aggregate) != FROZEN_CONFIRMATION_AGGREGATE_SHA:
        raise SystemExit(
            "confirmation aggregate_by_config.csv sha256 mismatch: "
            f"{_sha256(aggregate)} != {FROZEN_CONFIRMATION_AGGREGATE_SHA}"
        )
    if _sha256(cells) != FROZEN_CONFIRMATION_CELLS_SHA:
        raise SystemExit(
            "confirmation cells.csv sha256 mismatch: "
            f"{_sha256(cells)} != {FROZEN_CONFIRMATION_CELLS_SHA}"
        )
    sums = _verify_sums_dir(confirmation_dir, "confirmation")
    rows = _read_csv_rows(aggregate)
    dev_rows = {}
    for row in rows:
        if row.get("stage") == "development" and row.get("config") in DEV_ARM_CONFIGS:
            dev_rows[row["config"]] = row
    for config in DEV_ARM_CONFIGS:
        if config not in dev_rows:
            raise SystemExit(
                f"confirmation aggregate missing development row for {config}"
            )
        row = dev_rows[config]
        if int(row["n_units"]) != EXPECTED_UNITS_PER_ARM:
            raise SystemExit(
                f"confirmation aggregate development row {config}: n_units "
                f"{row['n_units']} != {EXPECTED_UNITS_PER_ARM}"
            )
        if int(row["n_excluded"]) != 0 or int(row["n_failures"]) != 0:
            raise SystemExit(
                f"confirmation aggregate development row {config}: "
                f"n_excluded/n_failures not 0 ({row['n_excluded']}/{row['n_failures']})"
            )
    return {
        "manifest_sha256": FROZEN_CONFIRMATION_MANIFEST_SHA,
        "aggregate_sha256": FROZEN_CONFIRMATION_AGGREGATE_SHA,
        "cells_sha256": FROZEN_CONFIRMATION_CELLS_SHA,
        "sums": sums,
        "development_rows": dev_rows,
    }


def _verify_origins(protocol_dir: Path) -> dict:
    path = protocol_dir / "CONFIRMATION_ORIGINS.csv"
    sidecar = protocol_dir / "CONFIRMATION_ORIGINS.sha256"
    if not path.exists() or not sidecar.exists():
        raise SystemExit(f"frozen protocol origins or sidecar missing: {path}")
    actual = _sha256(path)
    if actual != FROZEN_ORIGINS_SHA:
        raise SystemExit(
            f"CONFIRMATION_ORIGINS.csv sha256 mismatch: {actual} != {FROZEN_ORIGINS_SHA}"
        )
    stored = sidecar.read_text(encoding="utf-8").strip().split()
    expected = stored[0] if stored else ""
    if expected != actual:
        raise SystemExit(
            f"CONFIRMATION_ORIGINS.sha256 mismatch: {expected} != {actual}"
        )
    frame = pd.read_csv(path)
    return {"sha256": actual, "sidecar_sha256": _sha256(sidecar), "rows": len(frame)}


def _source_cache_snapshot(cache_dir: Path) -> dict:
    if not cache_dir.exists():
        raise SystemExit(f"source cache missing: {cache_dir}")
    entries = {}
    for path in sorted(cache_dir.iterdir()):
        if path.is_file():
            entries[path.name] = _sha256(path)
    digest = hashlib.sha256(
        "\n".join(f"{name} {entries[name]}" for name in sorted(entries)).encode()
    ).hexdigest()
    return {"entries": entries, "digest": digest, "files": len(entries)}


def _expected_source_cache(dev_root: Path, origins: list[str]) -> dict:
    entries = {}
    for origin in origins:
        seed = source_seed_for(origin)
        stem = f"source__{origin}__advi__seed{seed}".replace("/", "_")
        entries[f"{stem}.pkl"] = None
        entries[f"{stem}.json"] = None
    cache_dir = dev_root / "source_cache"
    snapshot = _source_cache_snapshot(cache_dir)
    if set(snapshot["entries"]) != set(entries):
        missing = sorted(set(entries) - set(snapshot["entries"]))
        extra = sorted(set(snapshot["entries"]) - set(entries))
        raise SystemExit(
            "frozen source cache file set mismatch: "
            + (f"missing={missing[:5]} " if missing else "")
            + (f"extra={extra[:5]}" if extra else "")
        )
    if snapshot["files"] != FROZEN_SOURCE_CACHE_FILES:
        raise SystemExit(
            f"frozen source cache files {snapshot['files']} != {FROZEN_SOURCE_CACHE_FILES}"
        )
    if snapshot["digest"] != FROZEN_SOURCE_CACHE_DIGEST:
        raise SystemExit(
            "frozen source cache digest mismatch: "
            f"{snapshot['digest']} != {FROZEN_SOURCE_CACHE_DIGEST}"
        )
    return snapshot


def _frozen_checks_from_manifest(
    manifest: dict,
    *,
    config: str,
    origin: str,
    seed: int,
    stage: str,
    expected_source_method: str = "advi",
) -> None:
    label = f"{config}/{origin}/seed{seed}"
    for key, expected in (
        ("study", STUDY),
        ("stage", stage),
        ("origin", origin),
        ("config", config),
        ("seed", int(seed)),
    ):
        if manifest.get(key) != expected:
            raise SystemExit(
                f"cell manifest mismatch for {label}: {key} {manifest.get(key)!r} != {expected!r}"
            )
    extra = manifest.get("extra") or {}
    if extra.get("source_method") != expected_source_method:
        raise SystemExit(
            f"cell manifest {label}: extra.source_method {extra.get('source_method')!r} "
            f"!= {expected_source_method!r}"
        )
    if extra.get("context") != stock_config.CONTEXT_TICKER:
        raise SystemExit(
            f"cell manifest {label}: extra.context {extra.get('context')!r} "
            f"!= {stock_config.CONTEXT_TICKER!r}"
        )
    availability = extra.get("availability")
    if not isinstance(availability, dict):
        raise SystemExit(f"cell manifest {label}: availability block missing")


def _load_units_frame(
    units_path: Path,
    *,
    config: str,
    origin: str,
    stage: str,
    seed: int,
    label: str,
    allow_exclusions: bool = False,
) -> pd.DataFrame:
    if not units_path.exists():
        raise SystemExit(f"cell units missing for {label}: {units_path}")
    frame = pd.read_csv(units_path)
    required = {
        "series",
        "origin",
        "config",
        "stage",
        "mae_scaled",
        "persistence_mae_scaled",
        "excluded",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"cell units {label}: missing columns {missing}")
    if len(frame) == 0:
        raise SystemExit(f"cell units {label}: empty")
    if set(frame["series"]) & set(CONTEXT_FORBIDDEN):
        raise SystemExit(
            f"cell units {label}: context series present "
            f"{sorted(set(frame['series']) & set(CONTEXT_FORBIDDEN))}"
        )
    for key, expected in (
        ("origin", origin),
        ("config", config),
        ("stage", stage),
    ):
        if not (frame[key].astype(str) == str(expected)).all():
            raise SystemExit(f"cell units {label}: {key} column mismatch")
    if "seed" in frame.columns and not (frame["seed"].astype(int) == int(seed)).all():
        raise SystemExit(f"cell units {label}: seed column mismatch")
    if frame.duplicated(subset=["series", "origin"]).any():
        raise SystemExit(f"cell units {label}: duplicate (series, origin) rows")
    excluded = frame["excluded"].astype(bool)
    if not allow_exclusions and excluded.any():
        bad = sorted(frame.loc[excluded, "series"].astype(str).tolist())
        raise SystemExit(
            f"unexpected exclusion(s) in {label}: {len(bad)} unit(s) {bad[:5]}"
        )
    return frame


def _recompute_units(frames: list[pd.DataFrame]) -> pd.DataFrame:
    concat = pd.concat(frames, ignore_index=True)
    keep = ["series", "origin", "config", "stage", "excluded"]
    mean_cols = ["mae", "rmse", "mape", "mae_scaled", "persistence_mae_scaled"]
    for col in mean_cols:
        if col not in concat.columns:
            concat[col] = np.nan
    grouped = concat.groupby(keep, as_index=False, dropna=False)[mean_cols].mean()
    grouped["rel_mae"] = grouped["mae_scaled"] / grouped["persistence_mae_scaled"]
    grouped.loc[grouped["excluded"].astype(bool), "rel_mae"] = np.nan
    return grouped


def _load_dev_arms(
    dev_root: Path,
    origins: list[str],
    confirmation_rows: dict | None = None,
) -> dict:
    """Read and validate the 72 frozen development cells for arms 1-3."""
    if not dev_root.exists():
        raise SystemExit(f"frozen development results tree missing: {dev_root}")
    summary = dev_root / "summary_by_config.csv"
    if not summary.exists():
        raise SystemExit(f"frozen development summary missing: {summary}")
    if _sha256(summary) != FROZEN_DEV_SUMMARY_SHA:
        raise SystemExit(
            "frozen development summary_by_config.csv sha256 mismatch: "
            f"{_sha256(summary)} != {FROZEN_DEV_SUMMARY_SHA}"
        )
    manifest_files = sorted(dev_root.glob("manifest_*.json"))
    units_files = sorted(dev_root.glob("units_*.csv"))
    if len(manifest_files) != 192 or len(units_files) != 192:
        raise SystemExit(
            "frozen development tree census mismatch: "
            f"manifests={len(manifest_files)} units={len(units_files)} expected 192/192"
        )
    expected_tags = {}
    for config in stock_config.MAIN_MATRIX:
        for oi, origin in enumerate(origins):
            seed = dev_seed_for(oi, config)
            tag = common.uncertainty_tag(config=config, origin=origin, seed=seed)
            expected_tags[tag] = (config, origin, seed)
    if {p.stem.removeprefix("manifest_") for p in manifest_files} != set(expected_tags):
        raise SystemExit(
            "frozen development manifest set does not match the 192 expected cells"
        )
    if {p.stem.removeprefix("units_") for p in units_files} != set(expected_tags):
        raise SystemExit(
            "frozen development units set does not match the 192 expected cells"
        )
    failures_path = dev_root / "failures.csv"
    if failures_path.exists() and len(_read_csv_rows(failures_path)) > 0:
        raise SystemExit(f"frozen development tree has failure rows in {failures_path}")

    manifests = {}
    availability_by_origin: dict[str, dict] = {}
    for tag, (config, origin, seed) in expected_tags.items():
        manifest_path = dev_root / f"manifest_{tag}.json"
        manifest = common.load_json(manifest_path)
        _frozen_checks_from_manifest(
            manifest,
            config=config,
            origin=origin,
            seed=seed,
            stage="development",
        )
        if manifest.get("files", {}).get("units") != f"units_{tag}.csv":
            raise SystemExit(
                f"frozen development manifest {tag}: units file reference mismatch"
            )
        avail = manifest["extra"]["availability"]
        if origin in availability_by_origin:
            if availability_by_origin[origin] != avail:
                raise SystemExit(
                    f"frozen development availability differs across configs at {origin}"
                )
        else:
            availability_by_origin[origin] = avail
        manifests[tag] = manifest
    if set(availability_by_origin) != set(origins):
        raise SystemExit("frozen development availability missing origins")

    grouped_by_arm: dict[str, pd.DataFrame] = {}
    cell_meta: dict[tuple[str, str], dict] = {}
    arm_census = {}
    surface_keys = {}
    for config in DEV_ARM_CONFIGS:
        arm_id = ARM_BY_CONFIG[config]
        frames = []
        for oi, origin in enumerate(origins):
            seed = dev_seed_for(oi, config)
            tag = common.uncertainty_tag(config=config, origin=origin, seed=seed)
            label = f"{config}/{origin}/seed{seed}"
            units_path = dev_root / f"units_{tag}.csv"
            frame = _load_units_frame(
                units_path,
                config=config,
                origin=origin,
                stage="development",
                seed=seed,
                label=label,
                allow_exclusions=False,
            )
            manifest = manifests[tag]
            if int(manifest.get("n_units", -1)) != len(frame):
                raise SystemExit(
                    f"frozen development cell {label}: manifest n_units "
                    f"{manifest.get('n_units')} != units rows {len(frame)}"
                )
            agg = manifest.get("aggregate") or {}
            if (
                int(agg.get("n_units", -1)) != len(frame)
                or int(agg.get("n_excluded", -1)) != 0
            ):
                raise SystemExit(
                    f"frozen development cell {label}: manifest aggregate mismatch"
                )
            frames.append(frame)
            cell_meta[(config, origin)] = {
                "arm_id": arm_id,
                "config": config,
                "origin": origin,
                "seed": seed,
                "source_kind": "frozen_development_tree",
                "source_method": "advi",
                "n_units": len(frame),
                "n_excluded": int(frame["excluded"].astype(bool).sum()),
                "n_failures": 0,
                "manifest_sha256": _sha256(dev_root / f"manifest_{tag}.json"),
                "units_sha256": _sha256(units_path),
            }
        grouped = _recompute_units(frames)
        grouped_by_arm[config] = grouped
        agg = common.aggregate_rel_mae(grouped)
        arm_census[config] = {
            "arm_id": arm_id,
            "config": config,
            "cells": len(origins),
            "n_units": int(agg["n_units"]),
            "n_excluded": int(agg["n_excluded"]),
            "n_failures": 0,
            "median": float(agg["median"]),
            "mean": float(agg["mean"]),
            "q1": float(agg["q1"]),
            "q3": float(agg["q3"]),
            "prop_below_1": float(agg["prop_below_1"]),
        }
        if int(agg["n_units"]) != EXPECTED_UNITS_PER_ARM:
            raise SystemExit(
                f"frozen development arm {config}: n_units {agg['n_units']} "
                f"!= {EXPECTED_UNITS_PER_ARM}"
            )
        if int(agg["n_excluded"]) != 0:
            raise SystemExit(
                f"frozen development arm {config}: n_excluded {agg['n_excluded']} != 0"
            )
        origin_counts = (
            grouped[~grouped["excluded"].astype(bool)].groupby("origin").size()
        )
        if set(origin_counts.index) != set(origins):
            raise SystemExit(f"frozen development arm {config}: origin set mismatch")
        if (
            int(origin_counts.min()) < EXPECTED_PER_ORIGIN_MIN
            or int(origin_counts.max()) > EXPECTED_PER_ORIGIN_MAX
        ):
            raise SystemExit(
                f"frozen development arm {config}: per-origin unit range "
                f"{int(origin_counts.min())}-{int(origin_counts.max())} outside "
                f"{EXPECTED_PER_ORIGIN_MIN}-{EXPECTED_PER_ORIGIN_MAX}"
            )
        keys = set(
            zip(
                grouped.loc[~grouped["excluded"].astype(bool), "series"],
                grouped.loc[~grouped["excluded"].astype(bool), "origin"],
            )
        )
        surface_keys[config] = keys
        distinct_series = int(grouped["series"].nunique())
        if distinct_series != EXPECTED_SERIES:
            raise SystemExit(
                f"frozen development arm {config}: distinct series {distinct_series} "
                f"!= {EXPECTED_SERIES}"
            )
    if not (
        surface_keys["target_only"]
        == surface_keys["transfer_only"]
        == surface_keys["context_group"]
    ):
        raise SystemExit("frozen development arms 1-3 do not share identical unit keys")

    if confirmation_rows is not None:
        for config in DEV_ARM_CONFIGS:
            row = confirmation_rows[config]
            census = arm_census[config]
            checks = [
                ("median", "median"),
                ("mean", "mean"),
                ("q1", "q1"),
                ("q3", "q3"),
                ("prop_below_1", "prop_below_1"),
            ]
            for column, key in checks:
                expected = float(row[column])
                actual = float(census[key])
                if actual != expected:
                    raise SystemExit(
                        f"frozen development arm {config}: {column} {actual!r} "
                        f"!= committed aggregate_by_config.csv development row {expected!r}"
                    )
            if int(row["n_units"]) != census["n_units"]:
                raise SystemExit(
                    f"frozen development arm {config}: n_units mismatch vs committed row"
                )
    return {
        "grouped_by_arm": grouped_by_arm,
        "cell_meta": cell_meta,
        "arm_census": arm_census,
        "expected_availability_by_origin": availability_by_origin,
        "summary_sha256": FROZEN_DEV_SUMMARY_SHA,
        "manifest_files": len(manifest_files),
        "units_files": len(units_files),
        "series": EXPECTED_SERIES,
    }


def _verify_source_cache(dev_root: Path, origins: list[str]) -> dict:
    snapshot = _expected_source_cache(dev_root, origins)
    # Verify every file is non-empty (the digest was checked by _expected_source_cache).
    for name in snapshot["entries"]:
        path = dev_root / "source_cache" / name
        if path.stat().st_size == 0:
            raise SystemExit(f"frozen source cache file is empty: {path}")
    return snapshot


def _offline_availability_check(
    data_dir: Path,
    origins: list[str],
    expected_by_origin: dict[str, dict],
) -> dict:
    """Cache-only availability computation matching runner.load_origin_data."""
    tickers_dir = data_dir / "tickers"
    universe_dir = data_dir / "universe"
    if not tickers_dir.exists() or not universe_dir.exists():
        raise SystemExit(f"data tree missing tickers/ or universe/: {data_dir}")
    context_file = (
        tickers_dir / f"{_safe_ticker_filename(stock_config.CONTEXT_TICKER)}.csv"
    )
    if not context_file.exists():
        raise SystemExit(f"context ticker cache missing: {context_file}")
    dates_cache: dict[str, np.ndarray] = {}
    per_origin = []
    for origin in origins:
        split = pd.Timestamp(origin)
        start = split - pd.Timedelta(days=stock_config.TARGET_WINDOW_DAYS - 1)
        end = split + pd.Timedelta(days=stock_config.HORIZON_DAYS)
        uni = _frozen_universe(origin, data_dir)
        requested = len(set(uni))
        valid = []
        for ticker in sorted(set(uni)):
            fname = tickers_dir / f"{_safe_ticker_filename(ticker)}.csv"
            if not fname.exists():
                continue
            if ticker not in dates_cache:
                ds = pd.read_csv(fname, usecols=["ds"], parse_dates=["ds"])[
                    "ds"
                ].to_numpy()
                dates_cache[ticker] = ds
            ds = dates_cache[ticker]
            train_count = int(
                ((ds >= start.to_datetime64()) & (ds <= split.to_datetime64())).sum()
            )
            test_count = int(
                ((ds > split.to_datetime64()) & (ds <= end.to_datetime64())).sum()
            )
            if train_count >= stock_config.MIN_TRAIN_OBS and test_count > 0:
                valid.append(ticker)
        valid = sorted(valid)
        availability = {
            "universe_rule": "members_at_origin",
            "n_requested": requested,
            "n_available_train_and_test": len(valid),
            "missing_from_train_or_test": sorted(set(uni) - set(valid)),
            "min_train_obs": stock_config.MIN_TRAIN_OBS,
            "n_used": len(valid),
        }
        expected = expected_by_origin.get(origin)
        if expected is None:
            raise SystemExit(
                f"offline availability: missing frozen expected block for {origin}"
            )
        if availability != expected:
            mismatches = [
                key
                for key in sorted(set(availability) | set(expected))
                if availability.get(key) != expected.get(key)
            ]
            raise SystemExit(
                f"offline availability mismatch at origin {origin}: fields {mismatches}"
            )
        per_origin.append(
            {
                "origin": origin,
                "n_requested": availability["n_requested"],
                "n_available_train_and_test": availability[
                    "n_available_train_and_test"
                ],
                "matches_frozen": True,
            }
        )
    return {
        "origins_checked": len(per_origin),
        "all_match": True,
        "per_origin": per_origin,
    }


def _active_experiments() -> list[dict]:
    path = LEDGER_EXPERIMENTS_PATH
    if not path.exists():
        return []
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        exp_id = record.get("id")
        if exp_id:
            latest[str(exp_id)] = record
    return [
        {"id": exp_id, "status": rec.get("status")}
        for exp_id, rec in sorted(latest.items())
        if str(rec.get("status")) in ACTIVE_EXPERIMENT_STATUSES
    ]


def _verify_frozen_inputs(
    *,
    confirmation_dir: Path | None = None,
    protocol_dir: Path | None = None,
    config_path: Path | None = None,
    data_dir: Path | None = None,
    dev_results_root: Path | None = None,
    check_sealed: bool = True,
    check_data: bool = True,
    check_dev: bool = True,
    check_source_cache: bool = True,
    check_offline_availability: bool = False,
    check_reaudit_status: bool = True,
) -> dict:
    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    cfg_path = Path(config_path) if config_path is not None else CONFIG_PATH
    data_root = Path(data_dir) if data_dir is not None else DATA_DIR
    dev_root = (
        Path(dev_results_root) if dev_results_root is not None else DEV_RESULTS_DIR
    )
    arms = arm_definitions(cfg_path)
    config_sha = _sha256(cfg_path)
    origins_info = _verify_origins(proto)
    confirmation_info = _verify_confirmation(conf)
    sealed_info = _sealed_bundles(check_reaudit_status) if check_sealed else {}
    info = {
        "arms": arms,
        "config_sha256": config_sha,
        "origins": origins_info,
        "confirmation": confirmation_info,
        "sealed": sealed_info,
        "data_tree": None,
        "dev_tree": None,
        "source_cache": None,
        "offline_availability": None,
    }
    origins = list(stock_config.DEV_ORIGINS)
    if check_data:
        tree = _data_tree(data_root)
        if tree["files"] != FROZEN_DATA_FILES:
            raise SystemExit(f"data tree files {tree['files']} != {FROZEN_DATA_FILES}")
        if tree["bytes"] != FROZEN_DATA_BYTES:
            raise SystemExit(f"data tree bytes {tree['bytes']} != {FROZEN_DATA_BYTES}")
        if tree["digest"] != FROZEN_DATA_DIGEST:
            raise SystemExit(
                f"data tree digest {tree['digest']} != {FROZEN_DATA_DIGEST}"
            )
        for origin in origins:
            _frozen_universe(origin, data_root)
        info["data_tree"] = {**tree, "universes_present": len(origins)}
    dev_loaded = None
    if check_dev:
        dev_loaded = _load_dev_arms(
            dev_root,
            origins,
            confirmation_rows=confirmation_info["development_rows"],
        )
        info["dev_tree"] = {
            "path": _display_path(dev_root),
            "summary_sha256": dev_loaded["summary_sha256"],
            "manifest_files": dev_loaded["manifest_files"],
            "units_files": dev_loaded["units_files"],
            "arm_census": dev_loaded["arm_census"],
            "series": dev_loaded["series"],
            "expected_availability_by_origin": dev_loaded[
                "expected_availability_by_origin"
            ],
        }
    if check_source_cache:
        snapshot = _verify_source_cache(dev_root, origins)
        info["source_cache"] = {
            "files": snapshot["files"],
            "digest": snapshot["digest"],
        }
    if check_offline_availability:
        if dev_loaded is None:
            raise SystemExit("offline availability check needs check_dev=True")
        info["offline_availability"] = _offline_availability_check(
            data_root,
            origins,
            dev_loaded["expected_availability_by_origin"],
        )
    if dev_loaded is not None:
        info["_dev_loaded"] = dev_loaded
    return info


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


def run_preflight(
    out_path: Path | None = None,
    results_root: Path | None = None,
    *,
    write: bool = True,
) -> dict:
    design_sha = design_digest()
    info = _verify_frozen_inputs(check_offline_availability=True)
    active = _active_experiments()
    if active:
        raise SystemExit(
            "preflight failed: active experiment(s) present: "
            + ", ".join(f"{item['id']}({item['status']})" for item in active)
        )
    dev_loaded = info.pop("_dev_loaded")
    payload = {
        "schema": "vangja-four-arm-preflight-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": "ok",
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "design": {
            "path": "fixed_case_studies/four_arm/DESIGN.md",
            "sha256": design_sha,
            "sidecar_sha256": _sha256(DESIGN_SIDECAR),
        },
        "active_experiments": {"count": 0, "active": []},
        "inputs": {
            "config_sha256": info["config_sha256"],
            "config_expected": FROZEN_CONFIG_SHA,
            "origins": info["origins"],
            "confirmation": {
                "manifest_sha256": info["confirmation"]["manifest_sha256"],
                "aggregate_sha256": info["confirmation"]["aggregate_sha256"],
                "cells_sha256": info["confirmation"]["cells_sha256"],
                "sums": info["confirmation"]["sums"],
            },
            "data_tree": info["data_tree"],
            "dev_tree": info["dev_tree"],
            "source_cache": info["source_cache"],
            "sealed_bundles": info["sealed"],
        },
        "offline_availability": info["offline_availability"],
        "arm_census": dev_loaded["arm_census"],
        "counts": {
            "origins": EXPECTED_ORIGINS,
            "arms": 4,
            "dev_cells": EXPECTED_DEV_CELLS,
            "combined_cells": EXPECTED_COMBINED_CELLS,
            "cells_total": EXPECTED_CELLS,
            "units_per_arm": EXPECTED_UNITS_PER_ARM,
            "joined_units": EXPECTED_JOINED_UNITS,
            "series": EXPECTED_SERIES,
            "exclusions": 0,
            "failures": 0,
        },
    }
    if write:
        target = (
            Path(out_path)
            if out_path is not None
            else (_default_artifact_dir() / "preflight.json")
        )
        _atomic_write_json(target, payload)
        print(f"[preflight] ok -> {target}")
    return payload


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def _plan_input_digests(
    *,
    confirmation_dir: Path,
    protocol_dir: Path,
    config_path: Path,
    data_dir: Path,
    dev_root: Path,
) -> dict:
    if not config_path.exists():
        raise SystemExit(f"config missing: {config_path}")
    if _sha256(config_path) != FROZEN_CONFIG_SHA:
        raise SystemExit(
            f"frozen config hash mismatch: {_sha256(config_path)} != {FROZEN_CONFIG_SHA}"
        )
    if not Path(protocol_dir).exists():
        raise SystemExit(f"protocol dir missing: {protocol_dir}")
    origins_info = _verify_origins(Path(protocol_dir))
    conf = Path(confirmation_dir)
    if not conf.exists():
        raise SystemExit(f"confirmation dir missing: {conf}")
    confirmation_info = _verify_confirmation(conf)
    data_root = Path(data_dir)
    if not data_root.exists():
        raise SystemExit(f"data tree missing: {data_root}")
    tree = _data_tree(data_root)
    origins = list(stock_config.DEV_ORIGINS)
    for origin in origins:
        _frozen_universe(origin, data_root)
    dev_root = Path(dev_root)
    summary = dev_root / "summary_by_config.csv"
    if not summary.exists() or _sha256(summary) != FROZEN_DEV_SUMMARY_SHA:
        raise SystemExit("frozen development summary missing or sha mismatch")
    manifests = len(list(dev_root.glob("manifest_*.json")))
    units = len(list(dev_root.glob("units_*.csv")))
    if manifests != 192 or units != 192:
        raise SystemExit(
            f"frozen development tree census mismatch: manifests={manifests} units={units}"
        )
    snapshot = _verify_source_cache(dev_root, origins)
    return {
        "config_sha256": FROZEN_CONFIG_SHA,
        "origins": origins_info,
        "confirmation": {
            "manifest_sha256": confirmation_info["manifest_sha256"],
            "aggregate_sha256": confirmation_info["aggregate_sha256"],
            "cells_sha256": confirmation_info["cells_sha256"],
        },
        "data_tree": tree,
        "dev_tree": {
            "path": _display_path(dev_root),
            "summary_sha256": FROZEN_DEV_SUMMARY_SHA,
            "manifest_files": manifests,
            "units_files": units,
        },
        "source_cache": snapshot,
    }


def build_plan(
    results_root: Path | None = None,
    *,
    dev_results_root: Path | None = None,
    confirmation_dir: Path | None = None,
    protocol_dir: Path | None = None,
    config_path: Path | None = None,
    data_dir: Path | None = None,
    bundle_dir: Path | None = None,
) -> dict:
    root = Path(results_root) if results_root is not None else _default_results_root()
    dev_root = (
        Path(dev_results_root)
        if dev_results_root is not None
        else _default_dev_results_root()
    )
    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    cfg_path = Path(config_path) if config_path is not None else CONFIG_PATH
    ddir = Path(data_dir) if data_dir is not None else DATA_DIR
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    design_sha = design_digest(bundle)
    arms = arm_definitions(cfg_path)
    inputs = _plan_input_digests(
        confirmation_dir=conf,
        protocol_dir=proto,
        config_path=cfg_path,
        data_dir=ddir,
        dev_root=dev_root,
    )
    origins = list(stock_config.DEV_ORIGINS)
    cells = []
    for oi, origin in enumerate(origins):
        seed = combined_seed_for(oi)
        tag = common.uncertainty_tag(config="combined", origin=origin, seed=seed)
        cells.append(
            {
                "cell_index": oi,
                "arm_id": ARM_BY_CONFIG["combined"],
                "config": "combined",
                "origin_index": oi,
                "origin": origin,
                "target_seed": seed,
                "source_seed": source_seed_for(origin),
                "source_method": "advi",
                "stage": STAGE,
                "tag": tag,
                "manifest_path": _display_path(root / f"manifest_{tag}.json"),
                "units_path": _display_path(root / f"units_{tag}.csv"),
                "forecasts_path": _display_path(root / f"forecasts_{tag}.json"),
            }
        )
    # Correct forecasts suffix (csv) deterministically.
    for cell in cells:
        cell["forecasts_path"] = (
            cell["manifest_path"]
            .replace("manifest_", "forecasts_")
            .replace(".json", ".csv")
        )
    expected_tables = {
        "arm_summary.csv": {
            "columns": ARM_SUMMARY_COLUMNS,
            "rows": 4,
            "key": ["arm_id", "config"],
        },
        "contrast_summary.csv": {
            "columns": CONTRAST_COLUMNS,
            "rows": 7,
            "key": ["contrast_id"],
        },
        "per_origin_summary.csv": {
            "columns": PER_ORIGIN_COLUMNS,
            "rows": 96,
            "key": ["origin", "arm_id"],
        },
        "accounting.csv": {
            "columns": ACCOUNTING_COLUMNS,
            "rows": 96,
            "key": ["origin", "arm_id"],
        },
        "failures.csv": {
            "columns": FAILURE_COLUMNS,
            "rows": 0,
            "key": [],
        },
    }
    plan = {
        "schema": "vangja-four-arm-plan-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "design": {
            "path": "fixed_case_studies/four_arm/DESIGN.md",
            "sha256": design_sha,
            "sidecar_sha256": _sha256(bundle / "DESIGN.sha256"),
        },
        "code": {
            "stage_sha256": _sha256(STAGE_PATH),
            "config_sha256": FROZEN_CONFIG_SHA,
            "common_sha256": _sha256(COMMON_PATH),
            "runner_sha256": _sha256(RUNNER_PATH),
        },
        "arms": arms,
        "arm_order": [arm["config"] for arm in ARM_ORDER],
        "seed_policy": {
            "base_seed": common.BASE_SEED,
            "combined_config_index": COMBINED_CONFIG_INDEX,
            "combined_target_seed_rule": (
                "runner.seed_for(origin_index, len(MAIN_MATRIX)) = "
                "42 + 100*origin_index + 8"
            ),
            "combined_target_seeds": [
                combined_seed_for(i) for i in range(len(origins))
            ],
            "source_seed_rule": (
                "runner.source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1)"
            ),
            "source_seeds": [source_seed_for(o) for o in origins],
            "dev_arm_seeds": {
                config: [dev_seed_for(i, config) for i in range(len(origins))]
                for config in DEV_ARM_CONFIGS
            },
        },
        "origins": origins,
        "cells": cells,
        "contrasts": CONTRASTS,
        "expected_tables": expected_tables,
        "expected_counts": {
            "origins": EXPECTED_ORIGINS,
            "arms": 4,
            "cells_total": EXPECTED_CELLS,
            "dev_cells": EXPECTED_DEV_CELLS,
            "combined_cells": EXPECTED_COMBINED_CELLS,
            "units_per_arm": EXPECTED_UNITS_PER_ARM,
            "joined_units": EXPECTED_JOINED_UNITS,
            "series": EXPECTED_SERIES,
            "per_origin_min": EXPECTED_PER_ORIGIN_MIN,
            "per_origin_max": EXPECTED_PER_ORIGIN_MAX,
            "exclusions": 0,
            "failures": 0,
            "arm_summary_rows": 4,
            "contrast_summary_rows": 7,
            "per_origin_summary_rows": 96,
            "accounting_rows": 96,
            "failures_rows": 0,
        },
        "expected_outputs": {
            "combined": [
                "manifest_combined__*__seed*.json",
                "units_combined__*__seed*.csv",
                "forecasts_combined__*__seed*.csv",
                "progress.json",
                "source_cache_snapshot_pre.json",
                "source_cache_snapshot_post.json",
                "run_context.json",
            ],
            "bundle": [
                "DESIGN.md",
                "DESIGN.sha256",
                "README.md",
                "arm_summary.csv",
                "contrast_summary.csv",
                "per_origin_summary.csv",
                "accounting.csv",
                "failures.csv",
                "MANIFEST.json",
                "SHA256SUMS",
            ],
        },
        "inputs": inputs,
        "non_claims": NON_CLAIMS,
        "note": "Plan computes nothing: no fit, no result table; deterministic metadata only.",
    }
    return plan


def plan_manifest(plan: dict) -> dict:
    plan_sha = hashlib.sha256(_json_text(plan).encode()).hexdigest()
    counts = dict(plan["expected_counts"])
    return {
        "schema": "vangja-four-arm-plan-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "mode": "plan",
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "plan_sha256": plan_sha,
        "design": plan["design"],
        "code": plan["code"],
        "arms": plan["arm_order"],
        "seed_policy": plan["seed_policy"],
        "cells": [
            {
                "tag": c["tag"],
                "origin": c["origin"],
                "config": c["config"],
                "target_seed": c["target_seed"],
                "source_seed": c["source_seed"],
                "source_method": c["source_method"],
            }
            for c in plan["cells"]
        ],
        "expected_counts": counts,
        "expected_tables": plan["expected_tables"],
        "expected_outputs": plan["expected_outputs"],
        "inputs": plan["inputs"],
        "contrasts": plan["contrasts"],
        "non_claims": plan["non_claims"],
        "note": "Gate-shaped plan manifest; no fit or table was computed.",
    }


def write_plan(
    out_dir: Path | None = None,
    results_root: Path | None = None,
    *,
    dev_results_root: Path | None = None,
    confirmation_dir: Path | None = None,
    protocol_dir: Path | None = None,
    config_path: Path | None = None,
    data_dir: Path | None = None,
    bundle_dir: Path | None = None,
) -> dict:
    plan = build_plan(
        results_root,
        dev_results_root=dev_results_root,
        confirmation_dir=confirmation_dir,
        protocol_dir=protocol_dir,
        config_path=config_path,
        data_dir=data_dir,
        bundle_dir=bundle_dir,
    )
    manifest = plan_manifest(plan)
    directory = (
        Path(out_dir) if out_dir is not None else (_default_artifact_dir() / "plan")
    )
    directory.mkdir(parents=True, exist_ok=True)
    plan_path = directory / "plan.json"
    manifest_path = directory / "plan_manifest.json"
    _atomic_write_json(plan_path, plan)
    _atomic_write_json(manifest_path, manifest)
    print(
        f"[plan] wrote {plan_path} (sha256 {_sha256(plan_path)}) and "
        f"{manifest_path} (sha256 {_sha256(manifest_path)})"
    )
    return {
        "plan": plan,
        "plan_manifest": manifest,
        "plan_path": plan_path,
        "manifest_path": manifest_path,
    }


def _prepare_bundle_design(bundle: Path) -> str:
    source_design = BUNDLE_DIR / "DESIGN.md"
    source_sidecar = BUNDLE_DIR / "DESIGN.sha256"
    if not source_design.exists() or not source_sidecar.exists():
        raise SystemExit(f"design source missing under {BUNDLE_DIR}")
    source_sha = design_digest(BUNDLE_DIR)
    if Path(bundle).resolve() == BUNDLE_DIR.resolve():
        return source_sha
    bundle.mkdir(parents=True, exist_ok=True)
    for name in ("DESIGN.md", "DESIGN.sha256"):
        src = BUNDLE_DIR / name
        dst = bundle / name
        if dst.exists():
            if _sha256(dst) != _sha256(src):
                raise SystemExit(f"bundle {name} differs from frozen design copy")
        else:
            dst.write_bytes(src.read_bytes())
    return design_digest(bundle)


@contextlib.contextmanager
def offline_loader_guard():
    """Force the cache-only loader path: yfinance.download returns an empty frame."""
    import yfinance as yf

    original = yf.download

    def _offline_download(*args, **kwargs):
        return pd.DataFrame()

    _offline_download._vangja_offline_stub = True
    yf.download = _offline_download
    try:
        if not getattr(yf.download, "_vangja_offline_stub", False):
            raise SystemExit("offline loader guard was not active")
        yield yf
    finally:
        yf.download = original


def _source_cache_entries_from_plan(plan: dict) -> dict[str, str]:
    entries = plan["inputs"]["source_cache"]["entries"]
    if not isinstance(entries, dict):
        raise SystemExit("plan source_cache entries missing")
    return {str(k): str(v) for k, v in entries.items()}


def _prepare_source_cache(dev_root: Path, root: Path, plan: dict) -> dict:
    frozen_cache = dev_root / "source_cache"
    frozen = _source_cache_snapshot(frozen_cache)
    expected_entries = _source_cache_entries_from_plan(plan)
    if frozen["entries"] != expected_entries:
        raise SystemExit("frozen source cache entries differ from plan snapshot")
    target_cache = root / "source_cache"
    target_cache.mkdir(parents=True, exist_ok=True)
    for name, expected_sha in sorted(expected_entries.items()):
        src = frozen_cache / name
        dst = target_cache / name
        if not src.exists():
            raise SystemExit(f"frozen source cache file missing: {src}")
        if _sha256(src) != expected_sha:
            raise SystemExit(f"frozen source cache hash mismatch: {src}")
        if dst.exists():
            if _sha256(dst) != expected_sha:
                raise SystemExit(f"four-arm source cache file mismatch: {dst}")
        else:
            shutil.copyfile(src, dst)
            dst.chmod(0o444)
    actual = _source_cache_snapshot(target_cache)
    if actual["entries"] != expected_entries:
        missing = sorted(set(expected_entries) - set(actual["entries"]))
        extra = sorted(set(actual["entries"]) - set(expected_entries))
        raise SystemExit(
            f"four-arm source cache file set mismatch: missing={missing[:5]} extra={extra[:5]}"
        )
    pre = {
        "entries": actual["entries"],
        "digest": actual["digest"],
        "files": actual["files"],
    }
    _atomic_write_json(root / "source_cache_snapshot_pre.json", pre)
    return pre


def _verify_source_cache_ready(cache_dir: Path, plan: dict) -> None:
    expected_entries = _source_cache_entries_from_plan(plan)
    if not cache_dir.exists():
        raise SystemExit(f"Refusing to run: source cache missing {cache_dir}")
    actual = _source_cache_snapshot(cache_dir)
    missing = sorted(set(expected_entries) - set(actual["entries"]))
    extra = sorted(set(actual["entries"]) - set(expected_entries))
    if missing:
        raise SystemExit(
            f"Refusing to run: missing cached source triple(s) {missing[:5]}"
        )
    if extra:
        raise SystemExit(
            f"Refusing to run: unexpected source cache file(s) {extra[:5]}"
        )
    for name, expected_sha in sorted(expected_entries.items()):
        if actual["entries"].get(name) != expected_sha:
            raise SystemExit(
                f"Refusing to run: source triple {name} hash "
                f"{actual['entries'].get(name)} != frozen {expected_sha}"
            )
    if actual["digest"] != FROZEN_SOURCE_CACHE_DIGEST:
        raise SystemExit(
            "Refusing to run: source cache digest "
            f"{actual['digest']} != {FROZEN_SOURCE_CACHE_DIGEST}"
        )


def _verify_source_cache_post(root: Path, plan: dict, pre: dict) -> dict:
    cache_dir = root / "source_cache"
    _verify_source_cache_ready(cache_dir, plan)
    post = _source_cache_snapshot(cache_dir)
    if post["entries"] != pre["entries"] or post["digest"] != pre["digest"]:
        changed = sorted(
            name
            for name in set(post["entries"]) | set(pre["entries"])
            if post["entries"].get(name) != pre["entries"].get(name)
        )
        raise SystemExit(
            "Refusing to run: source cache changed during the run: "
            + ", ".join(changed[:8])
        )
    _atomic_write_json(root / "source_cache_snapshot_post.json", post)
    return post


def cell_paths(root: Path, tag: str) -> dict[str, Path]:
    return {
        "manifest": root / f"manifest_{tag}.json",
        "units": root / f"units_{tag}.csv",
        "forecasts": root / f"forecasts_{tag}.csv",
    }


def _validate_combined_cell(
    root: Path,
    cell: dict,
    *,
    expected_availability: dict | None,
    frame: pd.DataFrame | None = None,
) -> dict:
    tag = cell["tag"]
    paths = cell_paths(root, tag)
    if not paths["manifest"].exists():
        raise SystemExit(f"combined cell manifest missing: {tag}")
    manifest = common.load_json(paths["manifest"])
    _frozen_checks_from_manifest(
        manifest,
        config=cell["config"],
        origin=cell["origin"],
        seed=int(cell["target_seed"]),
        stage=STAGE,
        expected_source_method="advi",
    )
    if manifest.get("files", {}).get("units") != f"units_{tag}.csv":
        raise SystemExit(f"combined cell {tag}: manifest units reference mismatch")
    availability = manifest["extra"]["availability"]
    if expected_availability is not None and availability != expected_availability:
        mism = [
            k
            for k in sorted(set(availability) | set(expected_availability))
            if availability.get(k) != expected_availability.get(k)
        ]
        raise SystemExit(
            f"combined cell {tag}: availability differs from frozen origin "
            f"availability (fields {mism})"
        )
    units_frame = frame if frame is not None else pd.read_csv(paths["units"])
    units_frame = _load_units_frame(
        paths["units"],
        config=cell["config"],
        origin=cell["origin"],
        stage=STAGE,
        seed=int(cell["target_seed"]),
        label=tag,
        allow_exclusions=False,
    )
    if int(manifest.get("n_units", -1)) != len(units_frame):
        raise SystemExit(
            f"combined cell {tag}: manifest n_units {manifest.get('n_units')} "
            f"!= units rows {len(units_frame)}"
        )
    if int(availability.get("n_available_train_and_test", -1)) != len(units_frame):
        raise SystemExit(
            f"combined cell {tag}: availability n_available_train_and_test "
            f"{availability.get('n_available_train_and_test')} != units rows {len(units_frame)}"
        )
    agg = manifest.get("aggregate") or {}
    if (
        int(agg.get("n_units", -1)) != len(units_frame)
        or int(agg.get("n_excluded", -1)) != 0
    ):
        raise SystemExit(f"combined cell {tag}: manifest aggregate mismatch")
    fit_info = manifest.get("fit_info")
    if (
        not isinstance(fit_info, dict)
        or not fit_info
        or fit_info.get("method") != "mapx"
    ):
        raise SystemExit(f"combined cell {tag}: MAP fit_info missing or wrong method")
    excluded = units_frame["excluded"].astype(bool)
    if excluded.any():
        bad = sorted(units_frame.loc[excluded, "series"].astype(str).tolist())
        raise SystemExit(f"combined cell {tag}: unexpected excluded unit(s) {bad[:5]}")
    rel = units_frame["mae_scaled"].astype(float) / units_frame[
        "persistence_mae_scaled"
    ].astype(float)
    if not np.isfinite(rel.to_numpy(dtype=float)).all():
        raise SystemExit(f"combined cell {tag}: non-finite Relative MAE")
    meta = {
        "arm_id": ARM_BY_CONFIG["combined"],
        "config": "combined",
        "origin": cell["origin"],
        "seed": int(cell["target_seed"]),
        "tag": tag,
        "source_kind": "four_arm_results_tree",
        "source_method": "advi",
        "n_units": len(units_frame),
        "n_excluded": 0,
        "n_failures": 0,
        "manifest_sha256": _sha256(paths["manifest"]),
        "units_sha256": _sha256(paths["units"]),
        "availability": availability,
        "fit_info_method": fit_info.get("method"),
    }
    return {"manifest": manifest, "frame": units_frame, "meta": meta}


def _cell_present(root: Path, tag: str) -> bool:
    paths = cell_paths(root, tag)
    return paths["manifest"].exists() and paths["units"].exists()


def cell_complete(root: Path, cell: dict) -> bool:
    return _cell_present(root, cell["tag"])


def _load_combined_cells(
    root: Path,
    cells: list[dict],
    expected_availability: dict[str, dict],
) -> dict:
    failures_path = root / "failures.csv"
    if failures_path.exists():
        rows = _read_csv_rows(failures_path)
        if rows:
            row = rows[0]
            raise SystemExit(
                "combined arm has recorded failure(s): "
                f"config={row.get('config')} origin={row.get('origin')} "
                f"seed={row.get('seed')} error={row.get('error')} ({len(rows)} row(s))"
            )
    frames = []
    metas = {}
    for cell in cells:
        tag = cell["tag"]
        paths = cell_paths(root, tag)
        if not paths["manifest"].exists() or not paths["units"].exists():
            raise SystemExit(
                f"combined cell missing/incomplete: {tag} "
                f"(manifest={paths['manifest'].exists()} units={paths['units'].exists()})"
            )
        expected_avail = expected_availability.get(cell["origin"])
        loaded = _validate_combined_cell(
            root, cell, expected_availability=expected_avail
        )
        frames.append(loaded["frame"])
        metas[("combined", cell["origin"])] = loaded["meta"]
    grouped = _recompute_units(frames)
    return {"frames": frames, "grouped": grouped, "cell_meta": metas}


def _diff_summary(diff: pd.Series) -> dict:
    vals = diff.dropna()
    if vals.empty:
        raise SystemExit("contrast has no paired units")
    q1 = float(vals.quantile(0.25))
    q3 = float(vals.quantile(0.75))
    n_lt = int((vals < 0).sum())
    n_gt = int((vals > 0).sum())
    n_eq = int((vals == 0).sum())
    n = len(vals)
    return {
        "median_diff": float(vals.median()),
        "mean_diff": float(vals.mean()),
        "q1_diff": q1,
        "q3_diff": q3,
        "iqr_diff": float(q3 - q1),
        "n_diff_lt_0": n_lt,
        "n_diff_gt_0": n_gt,
        "n_diff_eq_0": n_eq,
        "prop_diff_lt_0": float(n_lt / n),
        "prop_diff_gt_0": float(n_gt / n),
    }


def _contrast_series(contrast_id: str, maps: dict[str, pd.Series]) -> pd.Series:
    m1 = maps["target_only"]
    m2 = maps["transfer_only"]
    m3 = maps["context_group"]
    m4 = maps["combined"]
    if contrast_id == "transfer_only_minus_target_only":
        return m2 - m1
    if contrast_id == "context_group_minus_target_only":
        return m3 - m1
    if contrast_id == "combined_minus_context_group":
        return m4 - m3
    if contrast_id == "combined_minus_transfer_only":
        return m4 - m2
    if contrast_id == "interaction_difference_in_differences":
        return (m4 - m3) - (m2 - m1)
    if contrast_id == "main_effect_transfer":
        return ((m2 - m1) + (m4 - m3)) / 2.0
    if contrast_id == "main_effect_hierarchy":
        return ((m3 - m1) + (m4 - m2)) / 2.0
    raise SystemExit(f"unknown contrast_id: {contrast_id}")


def _build_tables(
    grouped_by_arm: dict[str, pd.DataFrame],
    cell_meta: dict[tuple[str, str], dict],
    origins: list[str],
) -> dict:
    arm_summary = []
    per_origin = []
    keys_by_arm_origin: dict[str, dict[str, set]] = {}
    for arm in ARM_ORDER:
        config = arm["config"]
        arm_id = arm["arm_id"]
        if config not in grouped_by_arm:
            raise SystemExit(f"missing grouped frame for arm {config}")
        grouped = grouped_by_arm[config]
        agg = common.aggregate_rel_mae(grouped)
        if int(agg["n_excluded"]) != 0:
            raise SystemExit(
                f"arm {config}: n_excluded {agg['n_excluded']} != 0 (predeclared stop rule)"
            )
        if int(agg["n_units"]) != EXPECTED_UNITS_PER_ARM:
            raise SystemExit(
                f"arm {config}: n_units {agg['n_units']} != {EXPECTED_UNITS_PER_ARM}"
            )
        arm_summary.append(
            {
                "arm_id": arm_id,
                "config": config,
                "n_units": int(agg["n_units"]),
                "median": float(agg["median"]),
                "mean": float(agg["mean"]),
                "q1": float(agg["q1"]),
                "q3": float(agg["q3"]),
                "prop_below_1": float(agg["prop_below_1"]),
                "n_excluded": int(agg["n_excluded"]),
                "n_failures": 0,
            }
        )
        keys_by_arm_origin[config] = {}
        for origin in origins:
            sub = grouped[grouped["origin"].astype(str) == origin]
            if len(sub) == 0:
                raise SystemExit(f"arm {config}: no units at origin {origin}")
            ag = common.aggregate_rel_mae(sub)
            cell = cell_meta.get((config, origin))
            if cell is None:
                raise SystemExit(f"arm {config}: missing cell metadata for {origin}")
            per_origin.append(
                {
                    "origin": origin,
                    "arm_id": arm_id,
                    "config": config,
                    "seed": int(cell["seed"]),
                    "n_units": int(ag["n_units"]),
                    "n_excluded": int(ag["n_excluded"]),
                    "n_failures": 0,
                    "median": float(ag["median"]),
                    "mean": float(ag["mean"]),
                    "q1": float(ag["q1"]),
                    "q3": float(ag["q3"]),
                    "prop_below_1": float(ag["prop_below_1"]),
                }
            )
            sub_ok = sub[~sub["excluded"].astype(bool)]
            keys_by_arm_origin[config][origin] = set(
                zip(sub_ok["series"].astype(str), sub_ok["origin"].astype(str))
            )
    accounting = []
    joined_total = 0
    for origin in origins:
        sets = {
            arm["config"]: keys_by_arm_origin[arm["config"]][origin]
            for arm in ARM_ORDER
        }
        inter = set.intersection(*sets.values())
        joined_total += len(inter)
        for arm in ARM_ORDER:
            config = arm["config"]
            cell = cell_meta[(config, origin)]
            n_not_joined = len(sets[config] - inter)
            if n_not_joined != 0:
                raise SystemExit(
                    f"four-arm join mismatch at origin {origin} arm {config}: "
                    f"{n_not_joined} unit(s) not joined"
                )
            accounting.append(
                {
                    "origin": origin,
                    "arm_id": arm["arm_id"],
                    "config": config,
                    "seed": int(cell["seed"]),
                    "source_kind": cell["source_kind"],
                    "source_method": cell["source_method"],
                    "cell_complete": True,
                    "n_units": int(cell["n_units"]),
                    "n_excluded": int(cell["n_excluded"]),
                    "n_failures": int(cell["n_failures"]),
                    "n_join_units": len(inter),
                    "n_units_not_joined": int(n_not_joined),
                    "units_sha256": cell["units_sha256"],
                    "manifest_sha256": cell["manifest_sha256"],
                }
            )
    if joined_total != EXPECTED_JOINED_UNITS:
        raise SystemExit(f"joined units {joined_total} != {EXPECTED_JOINED_UNITS}")
    maps = {}
    for arm in ARM_ORDER:
        config = arm["config"]
        g = grouped_by_arm[config]
        ok = g[~g["excluded"].astype(bool)]
        maps[config] = ok.set_index(["series", "origin"])["rel_mae"].sort_index()
    base_index = maps[ARM_CONFIGS[0]].index
    for config in ARM_CONFIGS[1:]:
        if not maps[config].index.equals(base_index):
            raise SystemExit(
                f"four-arm paired unit index differs for {config} vs {ARM_CONFIGS[0]}"
            )
    if len(base_index) != EXPECTED_JOINED_UNITS:
        raise SystemExit(
            f"paired index has {len(base_index)} units != {EXPECTED_JOINED_UNITS}"
        )
    distinct_series = int(base_index.get_level_values(0).nunique())
    distinct_origins = int(base_index.get_level_values(1).nunique())
    if distinct_series != EXPECTED_SERIES:
        raise SystemExit(
            f"paired units have {distinct_series} series != {EXPECTED_SERIES}"
        )
    if distinct_origins != EXPECTED_ORIGINS:
        raise SystemExit(
            f"paired units have {distinct_origins} origins != {EXPECTED_ORIGINS}"
        )
    contrast_rows = []
    for contrast in CONTRASTS:
        diff = _contrast_series(contrast["contrast_id"], maps)
        stats = _diff_summary(diff)
        contrast_rows.append(
            {
                "contrast_id": contrast["contrast_id"],
                "formula": contrast["formula"],
                "n_paired_units": len(diff),
                "n_origins": distinct_origins,
                "n_series": distinct_series,
                **stats,
            }
        )
    return {
        "arm_summary": arm_summary,
        "contrast_summary": contrast_rows,
        "per_origin_summary": per_origin,
        "accounting": accounting,
        "failures": [],
    }


def _committed_dev_rows(confirmation_dir: Path) -> dict[str, dict[str, str]]:
    rows = _read_csv_rows(Path(confirmation_dir) / "aggregate_by_config.csv")
    out = {}
    for row in rows:
        if row.get("stage") == "development" and row.get("config") in DEV_ARM_CONFIGS:
            out[row["config"]] = row
    for config in DEV_ARM_CONFIGS:
        if config not in out:
            raise SystemExit(
                f"committed confirmation aggregate missing development row for {config}"
            )
    return out


def _validate_table_semantics(
    tables: dict,
    confirmation_dir: Path,
    *,
    label: str = "tables",
) -> list[str]:
    errors: list[str] = []
    committed = _committed_dev_rows(confirmation_dir)
    arm_rows = tables["arm_summary"]
    if len(arm_rows) != 4:
        errors.append(f"arm_summary.csv has {len(arm_rows)} rows, expected 4")
    for i, arm in enumerate(ARM_ORDER):
        if i >= len(arm_rows):
            break
        row = arm_rows[i]
        config = arm["config"]
        if (
            str(row.get("config")) != config
            or int(row.get("arm_id", -1)) != arm["arm_id"]
        ):
            errors.append(
                f"arm_summary.csv row {i}: config/arm_id {row.get('config')!r}/"
                f"{row.get('arm_id')!r} != {config!r}/{arm['arm_id']}"
            )
            continue
        if int(row.get("n_units", -1)) != EXPECTED_UNITS_PER_ARM:
            errors.append(
                f"arm_summary.csv row {config}: n_units {row.get('n_units')} != {EXPECTED_UNITS_PER_ARM}"
            )
        if int(row.get("n_excluded", -1)) != 0 or int(row.get("n_failures", -1)) != 0:
            errors.append(
                f"arm_summary.csv row {config}: n_excluded/n_failures must be 0"
            )
        if config in committed:
            crow = committed[config]
            for column in ("median", "mean", "q1", "q3", "prop_below_1"):
                try:
                    actual = float(row[column])
                    expected = float(crow[column])
                except (ValueError, TypeError, KeyError):
                    errors.append(
                        f"arm_summary.csv row {config}: non-numeric {column} {row.get(column)!r}"
                    )
                    continue
                if actual != expected:
                    errors.append(
                        f"arm_summary.csv row {config}: {column} {actual!r} "
                        f"!= committed development row {expected!r}"
                    )
            for column in ("n_units", "n_excluded", "n_failures"):
                if str(row.get(column)) != str(crow[column]):
                    errors.append(
                        f"arm_summary.csv row {config}: {column} {row.get(column)!r} "
                        f"!= committed development row {crow[column]!r}"
                    )
    expected_ids = [c["contrast_id"] for c in CONTRASTS]
    crows = tables["contrast_summary"]
    if [r.get("contrast_id") for r in crows] != expected_ids:
        errors.append("contrast_summary.csv contrast_id order/set mismatch")
    for row in crows:
        cid = row.get("contrast_id", "?")
        formula = next(
            (c["formula"] for c in CONTRASTS if c["contrast_id"] == cid), None
        )
        if formula is None:
            errors.append(f"contrast_summary.csv row {cid}: unexpected contrast_id")
            continue
        if str(row.get("formula")) != formula:
            errors.append(f"contrast_summary.csv row {cid}: formula mismatch")
        for col, expected in (
            ("n_paired_units", EXPECTED_UNITS_PER_ARM),
            ("n_origins", EXPECTED_ORIGINS),
            ("n_series", EXPECTED_SERIES),
        ):
            try:
                if int(float(row[col])) != expected:
                    errors.append(
                        f"contrast_summary.csv row {cid}: {col} {row.get(col)!r} != {expected}"
                    )
            except (ValueError, TypeError, KeyError):
                errors.append(
                    f"contrast_summary.csv row {cid}: non-numeric {col} {row.get(col)!r}"
                )
        try:
            n = int(float(row["n_paired_units"]))
            n_lt = int(float(row["n_diff_lt_0"]))
            n_gt = int(float(row["n_diff_gt_0"]))
            n_eq = int(float(row["n_diff_eq_0"]))
            if n_lt + n_gt + n_eq != n:
                errors.append(
                    f"contrast_summary.csv row {cid}: diff counts do not sum to n_paired_units"
                )
            for col in (
                "median_diff",
                "mean_diff",
                "q1_diff",
                "q3_diff",
                "iqr_diff",
                "prop_diff_lt_0",
                "prop_diff_gt_0",
            ):
                float(row[col])
            if abs(float(row["prop_diff_lt_0"]) - n_lt / n) > 1e-15:
                errors.append(
                    f"contrast_summary.csv row {cid}: prop_diff_lt_0 inconsistent"
                )
            if abs(float(row["prop_diff_gt_0"]) - n_gt / n) > 1e-15:
                errors.append(
                    f"contrast_summary.csv row {cid}: prop_diff_gt_0 inconsistent"
                )
        except (ValueError, TypeError, KeyError) as err:
            errors.append(f"contrast_summary.csv row {cid}: numeric parse error {err}")
    expected_keys_per_origin = [
        (origin, arm["arm_id"], arm["config"])
        for origin in stock_config.DEV_ORIGINS
        for arm in ARM_ORDER
    ]
    prows = tables["per_origin_summary"]
    if len(prows) != len(expected_keys_per_origin):
        errors.append(
            f"per_origin_summary.csv has {len(prows)} rows, expected {len(expected_keys_per_origin)}"
        )
    seen = {}
    for row in prows:
        key = (str(row.get("origin")), int(float(row.get("arm_id", -1))))
        if key in seen:
            errors.append(f"per_origin_summary.csv duplicate row {key}")
            continue
        seen[key] = row
        expected = next(
            (
                item
                for item in expected_keys_per_origin
                if item[0] == key[0] and item[1] == key[1]
            ),
            None,
        )
        if expected is None:
            errors.append(f"per_origin_summary.csv unexpected row {key}")
            continue
        if str(row.get("config")) != expected[2]:
            errors.append(f"per_origin_summary.csv row {key}: config mismatch")
        if (
            int(float(row.get("n_excluded", -1))) != 0
            or int(float(row.get("n_failures", -1))) != 0
        ):
            errors.append(
                f"per_origin_summary.csv row {key}: n_excluded/n_failures must be 0"
            )
        for col in ("median", "mean", "q1", "q3", "prop_below_1"):
            try:
                float(row[col])
            except (ValueError, TypeError, KeyError):
                errors.append(f"per_origin_summary.csv row {key}: non-numeric {col}")
    for item in expected_keys_per_origin:
        if (item[0], item[1]) not in seen:
            errors.append(f"per_origin_summary.csv missing row {(item[0], item[1])}")
    arows = tables["accounting"]
    if len(arows) != len(expected_keys_per_origin):
        errors.append(
            f"accounting.csv has {len(arows)} rows, expected {len(expected_keys_per_origin)}"
        )
    aseen = {}
    arm_unit_totals = {arm["config"]: 0 for arm in ARM_ORDER}
    arm_join_totals = {arm["config"]: 0 for arm in ARM_ORDER}
    for row in arows:
        key = (str(row.get("origin")), int(float(row.get("arm_id", -1))))
        if key in aseen:
            errors.append(f"accounting.csv duplicate row {key}")
            continue
        aseen[key] = row
        config = str(row.get("config"))
        if config not in arm_unit_totals:
            errors.append(f"accounting.csv row {key}: unknown config {config!r}")
            continue
        try:
            n_units = int(float(row["n_units"]))
            n_excluded = int(float(row["n_excluded"]))
            n_failures = int(float(row["n_failures"]))
            n_join = int(float(row["n_join_units"]))
            n_not = int(float(row["n_units_not_joined"]))
            arm_unit_totals[config] += n_units
            arm_join_totals[config] += n_join
            if n_excluded != 0 or n_failures != 0:
                errors.append(f"accounting.csv row {key}: nonzero exclusions/failures")
            if n_not != 0:
                errors.append(f"accounting.csv row {key}: n_units_not_joined={n_not}")
            if str(row.get("source_method")) != "advi":
                errors.append(f"accounting.csv row {key}: source_method != advi")
            expected_kind = (
                "frozen_development_tree"
                if config in DEV_ARM_CONFIGS
                else "four_arm_results_tree"
            )
            if str(row.get("source_kind")) != expected_kind:
                errors.append(
                    f"accounting.csv row {key}: source_kind != {expected_kind}"
                )
            if str(row.get("cell_complete")).lower() not in ("true", "1"):
                errors.append(f"accounting.csv row {key}: cell_complete not true")
            for col in ("units_sha256", "manifest_sha256"):
                value = str(row.get(col, ""))
                if len(value) != 64 or any(
                    ch not in "0123456789abcdef" for ch in value
                ):
                    errors.append(f"accounting.csv row {key}: invalid {col}")
        except (ValueError, TypeError, KeyError) as err:
            errors.append(f"accounting.csv row {key}: numeric parse error {err}")
    for item in expected_keys_per_origin:
        if (item[0], item[1]) not in aseen:
            errors.append(f"accounting.csv missing row {(item[0], item[1])}")
    for config, total in arm_unit_totals.items():
        if total != EXPECTED_UNITS_PER_ARM:
            errors.append(
                f"accounting.csv arm {config}: n_units total {total} != {EXPECTED_UNITS_PER_ARM}"
            )
        if arm_join_totals[config] != EXPECTED_JOINED_UNITS:
            errors.append(
                f"accounting.csv arm {config}: n_join_units total {arm_join_totals[config]} != {EXPECTED_JOINED_UNITS}"
            )
    if tables["failures"]:
        for row in tables["failures"]:
            errors.append(
                f"failures.csv row config={row.get('config')} origin={row.get('origin')} "
                f"seed={row.get('seed')}: failure rows must be zero in a committed bundle"
            )
    return errors


def _manifest_payload(
    bundle: Path,
    results_root: Path,
    plan: dict,
    tables: dict,
    cell_meta: dict[tuple[str, str], dict],
    info: dict,
    design_sha: str,
    run_command: str | None,
) -> dict:
    origins = list(stock_config.DEV_ORIGINS)
    payloads = []
    for origin in origins:
        for arm in ARM_ORDER:
            config = arm["config"]
            meta = cell_meta[(config, origin)]
            if config == "combined":
                seed = combined_seed_for(origins.index(origin))
                tag = common.uncertainty_tag(config=config, origin=origin, seed=seed)
            else:
                seed = dev_seed_for(origins.index(origin), config)
                tag = common.uncertainty_tag(config=config, origin=origin, seed=seed)
            payloads.append(
                {
                    "tag": tag,
                    "arm_id": arm["arm_id"],
                    "config": config,
                    "origin": origin,
                    "seed": int(seed),
                    "source_kind": meta["source_kind"],
                    "source_method": meta["source_method"],
                    "n_units": int(meta["n_units"]),
                    "n_excluded": int(meta["n_excluded"]),
                    "n_failures": int(meta["n_failures"]),
                    "manifest_sha256": meta["manifest_sha256"],
                    "units_sha256": meta["units_sha256"],
                }
            )
    files = {}
    for name in ["DESIGN.md", "DESIGN.sha256", *BUNDLE_TABLES]:
        path = bundle / name
        if not path.exists():
            raise SystemExit(f"bundle file missing before manifest: {name}")
        files[name] = _sha256(path)
    run_context = {}
    run_context_path = results_root / "run_context.json"
    if run_context_path.exists():
        try:
            run_context = common.load_json(run_context_path)
        except (OSError, ValueError):
            run_context = {}
    data_tree = info.get("data_tree") or {}
    dev_tree = info.get("dev_tree") or {}
    sealed = _sealed_record(info.get("sealed") or {})
    counts = {
        "arms": 4,
        "origins": EXPECTED_ORIGINS,
        "cells_total": EXPECTED_CELLS,
        "cells_complete": EXPECTED_CELLS,
        "dev_cells": EXPECTED_DEV_CELLS,
        "combined_cells": EXPECTED_COMBINED_CELLS,
        "units_per_arm": EXPECTED_UNITS_PER_ARM,
        "joined_units": EXPECTED_JOINED_UNITS,
        "series": EXPECTED_SERIES,
        "exclusions": 0,
        "failures": 0,
        "arm_summary_rows": len(tables["arm_summary"]),
        "contrast_summary_rows": len(tables["contrast_summary"]),
        "per_origin_summary_rows": len(tables["per_origin_summary"]),
        "accounting_rows": len(tables["accounting"]),
        "failures_rows": len(tables["failures"]),
    }
    return {
        "schema": "vangja-four-arm-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "study": STUDY,
        "task_base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": common.commit_sha(REPO_ROOT),
        "design": {
            "path": "fixed_case_studies/four_arm/DESIGN.md",
            "sha256": design_sha,
        },
        "command": run_command or run_context.get("command", ""),
        "run_context": run_context,
        "environment": common.environment_info(),
        "inputs": {
            "config_sha256": info["config_sha256"],
            "origins_sha256": info["origins"]["sha256"],
            "origins_sidecar_sha256": info["origins"]["sidecar_sha256"],
            "confirmation_manifest_sha256": info["confirmation"]["manifest_sha256"],
            "confirmation_aggregate_sha256": info["confirmation"]["aggregate_sha256"],
            "confirmation_cells_sha256": info["confirmation"]["cells_sha256"],
            "data_tree": data_tree,
            "frozen_dev_tree": {
                "path": dev_tree.get("path"),
                "summary_sha256": dev_tree.get("summary_sha256"),
                "manifest_files": dev_tree.get("manifest_files"),
                "units_files": dev_tree.get("units_files"),
                "arm_census": dev_tree.get("arm_census"),
                "series": dev_tree.get("series"),
            },
            "source_cache": {
                "files": info["source_cache"]["files"],
                "digest": info["source_cache"]["digest"],
            },
            "sealed_bundles": sealed,
            "sealed_bundles_policy": (
                "SHA256SUMS of every sealed bundle (including reaudit/) are verified "
                "green at collect/check time; MANIFEST records their stable file "
                "counts/ok (and the covariance design_sha256) but not the reaudit "
                "sums digest, because the disclosed re-audit reseal after the README "
                "edit changes reaudit/** after --collect."
            ),
        },
        "arms": plan["arms"],
        "contrasts": [
            {
                "contrast_id": c["contrast_id"],
                "formula": c["formula"],
                "arms": c["arms"],
            }
            for c in CONTRASTS
        ],
        "seeds": plan["seed_policy"],
        "counts": counts,
        "payloads": payloads,
        "non_claims": NON_CLAIMS,
        "fixed_point": (
            "MANIFEST.json + SHA256SUMS. MANIFEST.json hashes DESIGN.md, DESIGN.sha256 "
            "and the five committed CSV tables, not README.md (which cites this MANIFEST "
            "sha256), MANIFEST.json itself or SHA256SUMS. SHA256SUMS hashes every file "
            "in this directory except itself. --check verifies the flat checksums, fixed "
            "point, DESIGN sidecar, frozen input hashes, sealed-bundle file-count/status "
            "match (SHA256SUMS verified live), accounting/row gates, byte-identical table "
            "recomputation when the source result trees are present, and README regeneration, "
            "naming the row/cell/input on mismatch."
        ),
        "files": files,
    }


def _readme_text(manifest: dict, tables: dict, manifest_sha: str) -> str:
    counts = manifest["counts"]
    lines = [
        "# Four-arm transfer × hierarchy attribution — T-033 / PLAN P1-5",
        "",
        "**Post-hoc descriptive analysis on the 24 frozen retrospective development "
        "origins; not a confirmation run.**",
        "",
        f"MANIFEST.json sha256: `{manifest_sha}`. Every table below is committed in "
        "this bundle (`arm_summary.csv`, `contrast_summary.csv`, "
        "`per_origin_summary.csv`, `accounting.csv`, `failures.csv`); numbers are "
        "recomputable from those tables and cite this MANIFEST sha.",
        "",
        "## What was run",
        "",
        f"- {counts['cells_complete']}/{counts['cells_total']} cells = 4 frozen PROTOCOL §7 "
        f"arms (arm 1 `target_only`, arm 2 `transfer_only`, arm 3 `context_group`, arm 4 "
        f"`combined`) × {counts['origins']} frozen `DEV_ORIGINS` (2013-01-01..2014-12-01). "
        f"Arms 1-3 are the {counts['dev_cells']} frozen T-009 development cells reused "
        "read-only (hash-verified, never refitted); the missing arm 4 is "
        f"{counts['combined_cells']} newly fitted combined cells in the separate `four_arm` "
        "results tree.",
        f"- {counts['units_per_arm']} target × origin units per arm, {counts['series']} "
        f"distinct stock series, {counts['joined_units']} common joined units, "
        f"{counts['exclusions']} exclusions, {counts['failures']} failures; frozen arms 1-3 "
        "reproduce the committed `confirmation/aggregate_by_config.csv` development rows "
        "at full precision.",
        "- Combined cell target seed rule: `runner.seed_for(origin_index, 8) = "
        "42 + 100*origin_index + 8` (`50, 150, ..., 2350`), distinct from arms 1-3; "
        "source seed `runner.source_seed_for(origin)`, `source_method=advi` reusing the "
        "24 frozen ADVI source triples read-only; MAP target fits; offline cache-only "
        "loader guard; no data fetch/network, no NUTS source fit, no confirmation fits, "
        "no GPU/HPC.",
        f"- Design sha256 `{manifest['design']['sha256']}`; code head "
        f"`{manifest['code_head_sha']}`; command `{manifest.get('command', '')}`.",
        "",
        "## Arm summary (`arm_summary.csv`)",
        "",
        "| arm | config | n_units | median | mean | q1 | q3 | prop_below_1 | n_excluded | n_failures |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in tables["arm_summary"]:
        lines.append(
            f"| {row['arm_id']} | `{row['config']}` | {row['n_units']} | "
            f"{float(row['median']):.6f} | {float(row['mean']):.6f} | "
            f"{float(row['q1']):.6f} | {float(row['q3']):.6f} | "
            f"{float(row['prop_below_1']):.6f} | {row['n_excluded']} | {row['n_failures']} |"
        )
    lines += [
        "",
        "Full-precision values are in `arm_summary.csv`; arms 1-3 match the committed "
        "development rows in `confirmation/aggregate_by_config.csv` exactly.",
        "",
        "## Pre-declared paired / 2×2 contrasts (`contrast_summary.csv`)",
        "",
        "Sign convention: formula minus comparator; positive means the first arm/formula "
        "has higher Relative MAE (worse). Descriptive finite-panel arithmetic only; no "
        "significance test, nominal-CI, standard error, multiplicity or causal/interaction claim.",
        "",
        "| contrast_id | formula | n_paired_units | median_diff | mean_diff | q1_diff | q3_diff | prop_diff_lt_0 | prop_diff_gt_0 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in tables["contrast_summary"]:
        lines.append(
            f"| `{row['contrast_id']}` | `{row['formula']}` | {row['n_paired_units']} | "
            f"{float(row['median_diff']):.6f} | {float(row['mean_diff']):.6f} | "
            f"{float(row['q1_diff']):.6f} | {float(row['q3_diff']):.6f} | "
            f"{float(row['prop_diff_lt_0']):.6f} | {float(row['prop_diff_gt_0']):.6f} |"
        )
    lines += [
        "",
        "## Attribution and disclosed limits",
        "",
        "The four frozen arms are **not a clean factorial**: `target_only` has "
        "`lt_loss_factor=0.0` while arms 2-4 have `1.0`; arms 1-2 use individual pooling "
        "and arms 3-4 partial pooling; `include_context_group` is true only for arms 3-4; "
        "`tune_method=prior_from_idata` only for arms 2 and 4. Because `fit_target` passes "
        "`idata` only when `tune_method` is set and the trend potential is built only "
        "when `idata is not None` and `tune_method is not None`, `lt_loss_factor=1.0` is "
        "inert in arms 1 and 3 and active only in arms 2 and 4. Thus "
        "`combined_minus_context_group` (m_4 - m_3) is the only single frozen-field "
        "contrast, toggling `tune_method` — both the transferred prior and the active "
        "trend potential — so it is not prior-only; the other simple contrasts and the "
        "descriptive difference-in-differences/main-effect rows inherit the disclosed "
        "pooling/context/trend-potential confounds (`contrast_summary.csv`). No pure "
        "causal or interaction attribution is claimed.",
        "",
        f"Dependence: the {counts['units_per_arm']} units per arm are not independent — "
        f"{counts['series']} repeated series across {counts['origins']} monthly origins with "
        "overlapping 365-day horizons and shared market shocks; all summaries are descriptive. "
        "Outcomes were already observed at T-008/T-009, so this is post-hoc descriptive "
        "development analysis, never a confirmation claim; no selection, ranking or re-scoring.",
        "",
        "Sources: `accounting.csv` (96 origin × arm rows, `n_join_units` and "
        "`n_units_not_joined`, manifest/units sha256) and `per_origin_summary.csv` (96 rows); "
        "`failures.csv` is header-only because 0 failures are allowed in a committed bundle "
        "(any failure/exclusion/count mismatch stops BLOCKED). Raw units/forecasts and the "
        "results trees are gitignored/machine-local; clone verification is limited to the "
        "committed tables, hashes, inputs and fixed point (disclosed fixed-point ceiling).",
        "",
        "## Non-claims",
        "",
    ]
    for claim in manifest["non_claims"]:
        lines.append(f"- {claim}")
    lines += [
        "",
        "## Fixed point and commands",
        "",
        manifest["fixed_point"],
        "",
        "```bash",
        "uv run python fixed_case_studies/stocks/12_four_arm.py --preflight",
        "uv run python fixed_case_studies/stocks/12_four_arm.py --plan",
        "uv run python fixed_case_studies/stocks/12_four_arm.py --run --resume \\",
        "  --progress-file fixed_case_studies/stocks/results/four_arm/progress.json",
        "uv run python fixed_case_studies/stocks/12_four_arm.py --collect",
        "uv run python fixed_case_studies/stocks/12_four_arm.py --check",
        "```",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Run (fit only combined, resumable, checkpointed)
# ---------------------------------------------------------------------------

_STOP_REQUESTED = {"value": False}


def _on_sigusr1(signum, frame):  # pragma: no cover - smoke/requeue path
    _STOP_REQUESTED["value"] = True
    print(
        "[four_arm] SIGUSR1 received: finishing the current cell, "
        "flushing checkpoints and exiting 99",
        flush=True,
    )


def run(
    results_root: Path | None = None,
    *,
    origins: list[str] | None = None,
    max_new_cells: int | None = None,
    progress_file: Path | None = None,
    progressbar: bool = False,
    dev_results_root: Path | None = None,
) -> int:
    root = Path(results_root) if results_root is not None else _default_results_root()
    dev_root = (
        Path(dev_results_root)
        if dev_results_root is not None
        else _default_dev_results_root()
    )
    if (
        root.resolve() == dev_root.resolve()
        or dev_root.resolve() in root.resolve().parents
    ):
        raise SystemExit(
            "Refusing to run: four-arm results root overlaps the frozen T-009 development tree"
        )
    root.mkdir(parents=True, exist_ok=True)
    # Hard gate before the first fit: design sidecar, frozen inputs/dev tree/
    # source cache/sealed bundles/data digest (no network).
    design_digest()
    info = _verify_frozen_inputs(
        dev_results_root=dev_root,
        check_sealed=True,
        check_data=True,
        check_dev=True,
        check_source_cache=True,
        check_offline_availability=False,
    )
    dev_loaded = info.pop("_dev_loaded")
    plan = build_plan(root, dev_results_root=dev_root)
    all_origins = list(plan["origins"])
    selected_origins = list(origins) if origins else list(all_origins)
    unknown = sorted(set(selected_origins) - set(all_origins))
    if unknown:
        raise SystemExit(
            f"Refusing to run: origins not in frozen DEV_ORIGINS: {unknown}"
        )
    cells = [cell for cell in plan["cells"] if cell["origin"] in selected_origins]
    expected_cells = len(cells)
    pre_snapshot = _prepare_source_cache(dev_root, root, plan)
    _atomic_write_json(
        root / "run_context.json",
        {
            "argv": list(sys.argv),
            "commit_sha": common.commit_sha(REPO_ROOT),
            "stage": STAGE,
            "source_method": "advi",
        },
    )
    if progress_file is not None:
        os.environ["VANGJA_PROGRESS_FILE"] = str(progress_file)
        os.environ["VANGJA_PROGRESS_TOTAL"] = str(expected_cells)
        common.progress_start(STAGE, expected_cells)
    completed_before = sum(1 for cell in cells if _cell_present(root, cell["tag"]))
    print(
        f"[four_arm] run dir {root} | {expected_cells} cells selected "
        f"(combined arm x {len(set(selected_origins))} origins) | {completed_before} already complete",
        flush=True,
    )
    expected_avail = dev_loaded["expected_availability_by_origin"]
    new_cells = 0
    failed = 0
    _STOP_REQUESTED["value"] = False
    signal.signal(signal.SIGUSR1, _on_sigusr1)
    for cell in cells:
        tag = cell["tag"]
        paths = cell_paths(root, tag)
        if _cell_present(root, tag):
            _validate_combined_cell(
                root,
                cell,
                expected_availability=expected_avail.get(cell["origin"]),
            )
            common.progress_tick(tag, cached=True)
            continue
        if (
            paths["manifest"].exists()
            or paths["units"].exists()
            or paths["forecasts"].exists()
        ):
            raise SystemExit(
                "Refusing to run: partial checkpoint artifacts for "
                f"combined / {cell['origin']} / seed {cell['target_seed']} ({tag}); "
                "remove the incomplete checkpoint explicitly before resuming"
            )
        if max_new_cells is not None and new_cells >= max_new_cells:
            break
        _verify_source_cache_ready(root / "source_cache", plan)
        universe = _frozen_universe(cell["origin"])
        started = time.time()
        with offline_loader_guard() as yf:
            if not getattr(yf.download, "_vangja_offline_stub", False):
                raise SystemExit("Refusing to run: offline loader guard was not active")
            try:
                units_frame = runner.run_cell(
                    stock_config.CONFIGS["combined"],
                    cell["origin"],
                    STAGE,
                    universe,
                    seed=int(cell["target_seed"]),
                    source_method="advi",
                    out_dir=root,
                    max_stocks=None,
                    progressbar=progressbar,
                    horizon_days=None,
                    save_uncertainty=False,
                )
            except Exception as err:
                failed += 1
                common.progress_finish("failed", failed_cell=tag)
                print(
                    f"[four_arm] FAILED combined :: {cell['origin']} :: "
                    f"seed {cell['target_seed']}: {type(err).__name__}: {err}",
                    flush=True,
                )
                raise SystemExit(
                    f"Refusing to continue: combined cell {tag} failed "
                    f"({type(err).__name__}: {err}); predeclared stop rule"
                ) from err
        try:
            loaded = _validate_combined_cell(
                root,
                cell,
                expected_availability=expected_avail.get(cell["origin"]),
                frame=units_frame,
            )
        except SystemExit:
            common.progress_finish("failed", failed_cell=tag)
            raise
        new_cells += 1
        print(
            f"[four_arm] combined :: {cell['origin']} :: seed {cell['target_seed']} :: "
            f"{time.time() - started:.1f}s :: n_units={loaded['meta']['n_units']}",
            flush=True,
        )
        common.release_fit_memory()
        if _STOP_REQUESTED["value"]:
            _verify_source_cache_post(root, plan, pre_snapshot)
            common.progress_finish("interrupted", exit_code=99)
            print("[four_arm] interrupted after a checkpointed cell", flush=True)
            return 99
    _verify_source_cache_post(root, plan, pre_snapshot)
    if max_new_cells is not None and new_cells >= max_new_cells:
        common.progress_finish("finished", stopped_after_max_new_cells=True)
        print(
            f"[four_arm] stopped after {new_cells} new cell(s) (--max-new-cells); "
            "checkpointed cells are reused by --resume",
            flush=True,
        )
        return 0
    missing = [
        f"combined::{cell['origin']}::seed{cell['target_seed']} ({cell['tag']})"
        for cell in cells
        if not _cell_present(root, cell["tag"])
    ]
    if missing:
        common.progress_finish("failed", missing=len(missing))
        print(f"[four_arm] {len(missing)} cell(s) not complete:", flush=True)
        for item in missing[:20]:
            print(f"  - {item}", flush=True)
        return 1
    common.progress_finish("finished")
    print(
        f"[four_arm] all {expected_cells} selected cells complete "
        f"({new_cells} fit in this invocation, {failed} failed, "
        f"{expected_cells - new_cells} cached/skipped)",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Collect
# ---------------------------------------------------------------------------


def collect(
    results_root: Path | None = None,
    bundle_dir: Path | None = None,
    *,
    dev_results_root: Path | None = None,
    run_command: str | None = None,
    check_sealed: bool = True,
    confirmation_dir: Path | None = None,
    protocol_dir: Path | None = None,
    config_path: Path | None = None,
    data_dir: Path | None = None,
) -> dict:
    root = Path(results_root) if results_root is not None else _default_results_root()
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    dev_root = (
        Path(dev_results_root)
        if dev_results_root is not None
        else _default_dev_results_root()
    )
    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    cfg_path = Path(config_path) if config_path is not None else CONFIG_PATH
    ddir = Path(data_dir) if data_dir is not None else DATA_DIR
    source_design_sha = _prepare_bundle_design(bundle)
    info = _verify_frozen_inputs(
        confirmation_dir=conf,
        protocol_dir=proto,
        config_path=cfg_path,
        data_dir=ddir,
        dev_results_root=dev_root,
        check_sealed=check_sealed,
        check_data=True,
        check_dev=True,
        check_source_cache=True,
        check_offline_availability=False,
        check_reaudit_status=check_sealed,
    )
    dev_loaded = info.pop("_dev_loaded")
    design_sha = design_digest(bundle)
    if design_sha != source_design_sha:
        raise SystemExit("bundle DESIGN.md/sidecar differs from frozen design copy")
    plan = build_plan(
        root,
        dev_results_root=dev_root,
        confirmation_dir=conf,
        protocol_dir=proto,
        config_path=cfg_path,
        data_dir=ddir,
        bundle_dir=bundle,
    )
    combined = _load_combined_cells(
        root, plan["cells"], dev_loaded["expected_availability_by_origin"]
    )
    grouped_by_arm = dict(dev_loaded["grouped_by_arm"])
    grouped_by_arm["combined"] = combined["grouped"]
    cell_meta = dict(dev_loaded["cell_meta"])
    cell_meta.update(combined["cell_meta"])
    tables = _build_tables(grouped_by_arm, cell_meta, list(stock_config.DEV_ORIGINS))
    errors = _validate_table_semantics(tables, conf)
    if errors:
        raise SystemExit("collect failed: " + "; ".join(errors[:20]))
    bundle.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv(
        bundle / "arm_summary.csv", tables["arm_summary"], ARM_SUMMARY_COLUMNS
    )
    _atomic_write_csv(
        bundle / "contrast_summary.csv", tables["contrast_summary"], CONTRAST_COLUMNS
    )
    _atomic_write_csv(
        bundle / "per_origin_summary.csv",
        tables["per_origin_summary"],
        PER_ORIGIN_COLUMNS,
    )
    _atomic_write_csv(
        bundle / "accounting.csv", tables["accounting"], ACCOUNTING_COLUMNS
    )
    _atomic_write_csv(bundle / "failures.csv", tables["failures"], FAILURE_COLUMNS)
    manifest = _manifest_payload(
        bundle,
        root,
        plan,
        tables,
        cell_meta,
        info,
        design_sha,
        run_command,
    )
    _atomic_write_json(bundle / "MANIFEST.json", manifest)
    manifest_sha = _sha256(bundle / "MANIFEST.json")
    readme = _readme_text(manifest, tables, manifest_sha)
    _atomic_write_text(bundle / "README.md", readme)
    lines = []
    for path in sorted(bundle.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha256(path)}  {path.name}")
    _atomic_write_text(bundle / "SHA256SUMS", "\n".join(lines) + "\n")
    print(
        f"[collect] bundle {bundle} | MANIFEST sha256 {manifest_sha} | "
        f"{len(tables['arm_summary'])} arms | {len(tables['accounting'])} accounting rows"
    )
    return manifest


# ---------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------


def _read_csv_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    return columns, rows


def _compare_table_text(
    committed_text: str,
    fresh_rows: list[dict],
    columns: list[str],
    table: str,
    key_fields: list[str],
    errors: list[str],
) -> None:
    fresh_text = _csv_text(fresh_rows, columns)
    if fresh_text == committed_text:
        return
    committed_reader = csv.DictReader(committed_text.splitlines())
    committed_rows = list(committed_reader)
    fresh_reader = csv.DictReader(fresh_text.splitlines())
    fresh_parsed = list(fresh_reader)
    if committed_reader.fieldnames != columns:
        errors.append(
            f"{table}: committed header {committed_reader.fieldnames} != expected {columns}"
        )
        return
    if not key_fields:
        if len(committed_rows) != len(fresh_parsed):
            errors.append(
                f"{table}: row count {len(committed_rows)} != recomputed {len(fresh_parsed)}"
            )
        else:
            errors.append(f"{table}: byte-identical recomputation mismatch")
        return
    committed_by_key = {
        tuple(str(r.get(f, "")) for f in key_fields): r for r in committed_rows
    }
    fresh_by_key = {
        tuple(str(r.get(f, "")) for f in key_fields): r for r in fresh_parsed
    }
    missing = sorted(set(fresh_by_key) - set(committed_by_key))
    extra = sorted(set(committed_by_key) - set(fresh_by_key))
    for key in missing[:5]:
        errors.append(f"{table} missing row {key}")
    for key in extra[:5]:
        errors.append(f"{table} unexpected row {key}")
    for key in sorted(set(committed_by_key) & set(fresh_by_key)):
        left = committed_by_key[key]
        right = fresh_by_key[key]
        for col in columns:
            if str(left.get(col, "")) != str(right.get(col, "")):
                errors.append(
                    f"{table} row {key}: {col} {left.get(col)!r} != recomputed {right.get(col)!r}"
                )
                break
    if not missing and not extra and not any(table in e for e in errors):
        errors.append(f"{table}: byte-identical recomputation mismatch")


def check(
    bundle_dir: Path | None = None,
    results_root: Path | None = None,
    *,
    dev_results_root: Path | None = None,
    check_sealed: bool = True,
    confirmation_dir: Path | None = None,
    protocol_dir: Path | None = None,
    config_path: Path | None = None,
    data_dir: Path | None = None,
) -> dict:
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    root = Path(results_root) if results_root is not None else _default_results_root()
    dev_root = (
        Path(dev_results_root)
        if dev_results_root is not None
        else _default_dev_results_root()
    )
    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    cfg_path = Path(config_path) if config_path is not None else CONFIG_PATH
    ddir = Path(data_dir) if data_dir is not None else DATA_DIR
    errors: list[str] = []
    fresh_sealed = None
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
        path = bundle / name
        if not path.exists():
            raise SystemExit(f"check failed: SHA256SUMS missing file {name}")
        actual = _sha256(path)
        if actual != expected:
            raise SystemExit(
                f"check failed: SHA256SUMS mismatch for {name} ({actual} != {expected})"
            )
    manifest_path = bundle / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit("check failed: MANIFEST.json missing")
    manifest = common.load_json(manifest_path)
    manifest_sha = _sha256(manifest_path)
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
        design_sha = design_digest(bundle)
    except SystemExit as err:
        errors.append(str(err))
        design_sha = ""
    if manifest.get("design", {}).get("sha256") != design_sha:
        errors.append(
            f"MANIFEST.json design.sha256 {manifest.get('design', {}).get('sha256')!r} "
            f"!= DESIGN.md {design_sha!r}"
        )
    for key, expected in (
        ("schema", "vangja-four-arm-manifest-1.0"),
        ("task_id", TASK_ID),
        ("stage", STAGE),
        ("study", STUDY),
        ("task_base_sha", BASE_SHA),
        ("branch", BRANCH),
    ):
        if manifest.get(key) != expected:
            errors.append(f"MANIFEST.json {key} {manifest.get(key)!r} != {expected!r}")
    if not manifest.get("non_claims"):
        errors.append("MANIFEST.json non_claims missing")
    try:
        config_sha = _sha256(cfg_path)
        if config_sha != FROZEN_CONFIG_SHA:
            errors.append(
                f"config input sha256 {config_sha} != frozen {FROZEN_CONFIG_SHA}"
            )
        origins_info = _verify_origins(proto)
        confirmation_info = _verify_confirmation(conf)
        if check_sealed:
            fresh_sealed = _sealed_bundles(check_reaudit_status=True)
    except SystemExit as err:
        errors.append(str(err))
        origins_info = None
        confirmation_info = None
        fresh_sealed = None
    inputs = manifest.get("inputs", {})
    if inputs.get("config_sha256") != FROZEN_CONFIG_SHA:
        errors.append("MANIFEST.json inputs.config_sha256 mismatch")
    if (
        origins_info is not None
        and inputs.get("origins_sha256") != origins_info["sha256"]
    ):
        errors.append(
            "MANIFEST.json inputs.origins_sha256 mismatch against CONFIRMATION_ORIGINS.csv"
        )
    if confirmation_info is not None:
        for key, value in (
            ("confirmation_manifest_sha256", confirmation_info["manifest_sha256"]),
            ("confirmation_aggregate_sha256", confirmation_info["aggregate_sha256"]),
            ("confirmation_cells_sha256", confirmation_info["cells_sha256"]),
        ):
            if inputs.get(key) != value:
                errors.append(f"MANIFEST.json inputs.{key} mismatch")
    if fresh_sealed is not None:
        recorded_sealed = inputs.get("sealed_bundles") or {}
        expected_sealed = _sealed_record(fresh_sealed)
        if recorded_sealed != expected_sealed:
            for name in sorted(set(expected_sealed) | set(recorded_sealed)):
                if recorded_sealed.get(name) != expected_sealed.get(name):
                    errors.append(
                        f"MANIFEST.json inputs.sealed_bundles.{name} mismatch: "
                        f"{recorded_sealed.get(name)!r} != {expected_sealed.get(name)!r}"
                    )
    if ddir.exists():
        try:
            tree = _data_tree(ddir)
            recorded = inputs.get("data_tree") or {}
            if (
                recorded.get("digest") != tree["digest"]
                or int(recorded.get("files", -1)) != int(tree["files"])
                or int(recorded.get("bytes", -1)) != int(tree["bytes"])
            ):
                errors.append("MANIFEST.json inputs.data_tree digest mismatch")
        except SystemExit as err:
            errors.append(str(err))
    # Read committed tables with headers and validate columns/content.
    table_columns = {
        "arm_summary.csv": ARM_SUMMARY_COLUMNS,
        "contrast_summary.csv": CONTRAST_COLUMNS,
        "per_origin_summary.csv": PER_ORIGIN_COLUMNS,
        "accounting.csv": ACCOUNTING_COLUMNS,
        "failures.csv": FAILURE_COLUMNS,
    }
    tables: dict[str, list[dict[str, str]]] = {}
    headers: dict[str, list[str]] = {}
    for name, cols in table_columns.items():
        path = bundle / name
        if not path.exists():
            errors.append(f"bundle table missing: {name}")
            continue
        header, rows = _read_csv_table(path)
        headers[name] = header
        tables[name] = rows
        if header != cols:
            errors.append(f"{name}: header {header} != expected columns {cols}")
    if len(tables) == len(table_columns) and all(
        headers.get(name) == cols for name, cols in table_columns.items()
    ):
        tables_for_gate = {
            "arm_summary": tables["arm_summary.csv"],
            "contrast_summary": tables["contrast_summary.csv"],
            "per_origin_summary": tables["per_origin_summary.csv"],
            "accounting": tables["accounting.csv"],
            "failures": tables["failures.csv"],
        }
        try:
            errors.extend(_validate_table_semantics(tables_for_gate, conf))
        except SystemExit as err:
            errors.append(str(err))
    else:
        tables_for_gate = {
            "arm_summary": tables.get("arm_summary.csv", []),
            "contrast_summary": tables.get("contrast_summary.csv", []),
            "per_origin_summary": tables.get("per_origin_summary.csv", []),
            "accounting": tables.get("accounting.csv", []),
            "failures": tables.get("failures.csv", []),
        }
    counts = manifest.get("counts", {})
    for key, expected in (
        ("arms", 4),
        ("origins", EXPECTED_ORIGINS),
        ("cells_total", EXPECTED_CELLS),
        ("cells_complete", EXPECTED_CELLS),
        ("dev_cells", EXPECTED_DEV_CELLS),
        ("combined_cells", EXPECTED_COMBINED_CELLS),
        ("units_per_arm", EXPECTED_UNITS_PER_ARM),
        ("joined_units", EXPECTED_JOINED_UNITS),
        ("series", EXPECTED_SERIES),
        ("exclusions", 0),
        ("failures", 0),
        ("arm_summary_rows", 4),
        ("contrast_summary_rows", 7),
        ("per_origin_summary_rows", 96),
        ("accounting_rows", 96),
        ("failures_rows", 0),
    ):
        if counts.get(key) != expected:
            errors.append(
                f"MANIFEST.json counts.{key} {counts.get(key)!r} != {expected!r}"
            )
    if len(manifest.get("payloads", [])) != EXPECTED_CELLS:
        errors.append(
            f"MANIFEST.json payloads count {len(manifest.get('payloads', []))} != {EXPECTED_CELLS}"
        )
    # README regeneration (uses committed manifest sha and committed table rows).
    readme_path = bundle / "README.md"
    if not readme_path.exists():
        errors.append("README.md missing")
    else:
        expected_readme = _readme_text(manifest, tables_for_gate, manifest_sha)
        committed_readme = readme_path.read_text(encoding="utf-8")
        if committed_readme != expected_readme:
            for index, (left, right) in enumerate(
                zip(committed_readme.splitlines(), expected_readme.splitlines()),
                start=1,
            ):
                if left != right:
                    errors.append(
                        f"README.md line {index} differs from regenerated text: "
                        f"{left!r} != {right!r}"
                    )
                    break
            else:
                errors.append("README.md differs from regenerated text (line count)")
    # Source-tree presence and byte-identical recomputation.
    origins = list(stock_config.DEV_ORIGINS)
    combined_cells = []
    for oi, origin in enumerate(origins):
        seed = combined_seed_for(oi)
        tag = common.uncertainty_tag(config="combined", origin=origin, seed=seed)
        combined_cells.append(
            {
                "origin": origin,
                "config": "combined",
                "target_seed": seed,
                "tag": tag,
            }
        )
    dev_missing = []
    for config in DEV_ARM_CONFIGS:
        for oi, origin in enumerate(origins):
            seed = dev_seed_for(oi, config)
            tag = common.uncertainty_tag(config=config, origin=origin, seed=seed)
            paths = cell_paths(dev_root, tag)
            if not paths["manifest"].exists() or not paths["units"].exists():
                dev_missing.append(f"{config}/{origin}/seed{seed}")
    combined_missing = []
    for cell in combined_cells:
        paths = cell_paths(root, cell["tag"])
        if not paths["manifest"].exists() or not paths["units"].exists():
            combined_missing.append(cell["tag"])
    dev_present = dev_root.exists() and not dev_missing
    combined_present = root.exists() and not combined_missing
    results_tree_present = dev_present and combined_present
    cells_checked = 0
    if results_tree_present:
        try:
            fresh_info = _verify_frozen_inputs(
                confirmation_dir=conf,
                protocol_dir=proto,
                config_path=cfg_path,
                data_dir=ddir,
                dev_results_root=dev_root,
                check_sealed=False,
                check_data=ddir.exists(),
                check_dev=True,
                check_source_cache=True,
                check_offline_availability=False,
            )
            dev_loaded = fresh_info.pop("_dev_loaded")
            combined = _load_combined_cells(
                root, combined_cells, dev_loaded["expected_availability_by_origin"]
            )
            grouped_by_arm = dict(dev_loaded["grouped_by_arm"])
            grouped_by_arm["combined"] = combined["grouped"]
            fresh_meta = dict(dev_loaded["cell_meta"])
            fresh_meta.update(combined["cell_meta"])
            fresh_tables = _build_tables(grouped_by_arm, fresh_meta, origins)
            for table_name, rows_key, cols, keys in (
                (
                    "arm_summary.csv",
                    "arm_summary",
                    ARM_SUMMARY_COLUMNS,
                    ["arm_id", "config"],
                ),
                (
                    "contrast_summary.csv",
                    "contrast_summary",
                    CONTRAST_COLUMNS,
                    ["contrast_id"],
                ),
                (
                    "per_origin_summary.csv",
                    "per_origin_summary",
                    PER_ORIGIN_COLUMNS,
                    ["origin", "arm_id"],
                ),
                (
                    "accounting.csv",
                    "accounting",
                    ACCOUNTING_COLUMNS,
                    ["origin", "arm_id"],
                ),
                ("failures.csv", "failures", FAILURE_COLUMNS, []),
            ):
                if table_name not in tables:
                    continue
                _compare_table_text(
                    (bundle / table_name).read_text(encoding="utf-8"),
                    fresh_tables[rows_key],
                    cols,
                    table_name,
                    keys,
                    errors,
                )
            # Verify payload digests from MANIFEST against fresh cell metadata.
            fresh_by_tag = {
                common.uncertainty_tag(
                    config=config, origin=origin, seed=int(meta["seed"])
                ): meta
                for (config, origin), meta in fresh_meta.items()
            }
            for payload in manifest.get("payloads", []):
                tag = str(payload.get("tag"))
                meta = fresh_by_tag.get(tag)
                if meta is None:
                    errors.append(
                        f"MANIFEST payload row {tag}: cell missing from recomputation"
                    )
                    continue
                for col in ("manifest_sha256", "units_sha256", "n_units", "n_excluded"):
                    if str(payload.get(col)) != str(meta.get(col)):
                        errors.append(
                            f"MANIFEST payload row {tag}: {col} {payload.get(col)!r} "
                            f"!= recomputed {meta.get(col)!r}"
                        )
                        break
            cells_checked = len(fresh_meta)
        except SystemExit as err:
            errors.append(str(err))
    elif (
        dev_root.exists()
        and combined_missing
        and any(
            (root / f"manifest_{cell['tag']}.json").exists()
            or (root / f"units_{cell['tag']}.csv").exists()
            for cell in combined_cells
        )
    ):
        for cell in combined_cells:
            paths = cell_paths(root, cell["tag"])
            if not paths["manifest"].exists() or not paths["units"].exists():
                errors.append(f"results tree missing/incomplete cell {cell['tag']}")
    if errors:
        raise SystemExit("check failed: " + "; ".join(errors[:20]))
    return {
        "manifest_sha256": manifest_sha,
        "results_tree_present": bool(results_tree_present),
        "cells_checked": int(cells_checked),
        "arm_summary_rows": len(tables_for_gate["arm_summary"]),
        "contrast_summary_rows": len(tables_for_gate["contrast_summary"]),
        "per_origin_summary_rows": len(tables_for_gate["per_origin_summary"]),
        "accounting_rows": len(tables_for_gate["accounting"]),
        "failures_rows": len(tables_for_gate["failures"]),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--preflight", action="store_true", help="verify frozen inputs and gates"
    )
    mode.add_argument(
        "--plan", action="store_true", help="write deterministic plan JSON + manifest"
    )
    mode.add_argument(
        "--run", action="store_true", help="fit the planned combined cells (resumable)"
    )
    mode.add_argument(
        "--collect", action="store_true", help="write the thin four-arm bundle"
    )
    mode.add_argument(
        "--check", action="store_true", help="verify the committed bundle"
    )
    ap.add_argument(
        "--resume", action="store_true", help="skip complete cells (default)"
    )
    ap.add_argument("--plan-dir", type=Path, default=None)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--dev-results-root", type=Path, default=None)
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--preflight-out", type=Path, default=None)
    ap.add_argument("--run-command", type=str, default=None)
    ap.add_argument(
        "--origins",
        nargs="*",
        default=None,
        help="planned-origin subset for smoke only",
    )
    ap.add_argument("--max-new-cells", type=int, default=None)
    ap.add_argument("--progress-file", type=Path, default=None)
    ap.add_argument("--progressbar", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.preflight:
        run_preflight(out_path=args.preflight_out, results_root=args.results_root)
        return
    if args.plan:
        write_plan(
            out_dir=args.plan_dir,
            results_root=args.results_root,
            dev_results_root=args.dev_results_root,
            bundle_dir=args.bundle_dir,
        )
        return
    if args.run:
        code = run(
            results_root=args.results_root,
            origins=args.origins,
            max_new_cells=args.max_new_cells,
            progress_file=args.progress_file,
            progressbar=args.progressbar,
            dev_results_root=args.dev_results_root,
        )
        if code != 0:
            raise SystemExit(code)
        return
    if args.collect:
        collect(
            results_root=args.results_root,
            bundle_dir=args.bundle_dir,
            dev_results_root=args.dev_results_root,
            run_command=args.run_command,
        )
        return
    if args.check:
        result = check(
            bundle_dir=args.bundle_dir,
            results_root=args.results_root,
            dev_results_root=args.dev_results_root,
        )
        print(
            f"[check] ok manifest_sha256={result['manifest_sha256']} "
            f"results_tree_present={result['results_tree_present']} "
            f"cells_checked={result['cells_checked']} "
            f"arm_summary_rows={result['arm_summary_rows']} "
            f"contrast_summary_rows={result['contrast_summary_rows']} "
            f"per_origin_summary_rows={result['per_origin_summary_rows']} "
            f"accounting_rows={result['accounting_rows']} "
            f"failures_rows={result['failures_rows']}"
        )
        return


if __name__ == "__main__":
    main()
