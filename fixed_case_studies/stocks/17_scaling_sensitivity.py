# ruff: noqa: N999
"""Scaling-transform sensitivity stage (T-039 / PLAN P2-4).

    python fixed_case_studies/stocks/17_scaling_sensitivity.py --preflight
    python fixed_case_studies/stocks/17_scaling_sensitivity.py --plan
    python fixed_case_studies/stocks/17_scaling_sensitivity.py --run --resume
    python fixed_case_studies/stocks/17_scaling_sensitivity.py --collect
    python fixed_case_studies/stocks/17_scaling_sensitivity.py --check

Pre-registered post-hoc descriptive design:
``fixed_case_studies/scaling_sensitivity/DESIGN.md`` + ``DESIGN.sha256``.
One alternative scaling-transform arm (``moment_maxabs_aligned``) runs on the
frozen 24-origin x 4-config stocks confirmation panel (96 MAP target cells),
reusing the frozen loader, model construction, target seeds, cached ^GSPC NUTS
source triples (read-only, never refit), horizon/window/min-obs, metric and
exclusion rule.  Only the target->context range-alignment map is replaced by a
training-only moment-alignment map; the frozen comparator is the 96 frozen
confirmation ``units_*.csv`` files, hash-verified read-only.  No selection,
ranking, re-scoring, confirmation stage, data fetch, network, GPU, HPC or
source refit.  The committed thin bundle reports only descriptive paired
Relative-MAE summaries; all raw payloads stay in a separate gitignored results
tree.
"""

from __future__ import annotations

import argparse
import contextlib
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from fixed_case_studies import common
from fixed_case_studies.run_pipeline import CONFIRMATION_CONFIGS
from fixed_case_studies.stocks import config as stock_config
from fixed_case_studies.stocks import runner

STAGE = "scaling_sensitivity"
STUDY = "stocks"
TASK_ID = "T-039"
BASE_SHA = "a50a358ff25a886e2e7d96f4ec90de1365b620df"
BRANCH = "work/T-039-p24-scaling-sensitivity"
TAG_SUFFIX = "__scaling_moment"
TRANSFORM_NAME = "moment_maxabs_aligned"
TRANSFORM_VERSION = "1"
DESIGN_PATH_REL = "fixed_case_studies/scaling_sensitivity/DESIGN.md"
DESIGN_SIDECAR_REL = "fixed_case_studies/scaling_sensitivity/DESIGN.sha256"
CANONICAL_RUN_COMMAND = (
    "cd <worktree> && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
    "MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 JAX_PLATFORMS=cpu "
    "PYTHONUNBUFFERED=1 XLA_FLAGS=\"--xla_cpu_multi_thread_eigen=false "
    "intra_op_parallelism_threads=1\" uv run python "
    "fixed_case_studies/stocks/17_scaling_sensitivity.py --run --resume "
    "--progress-file "
    "fixed_case_studies/stocks/results/scaling_sensitivity/progress.json"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCKS_DIR = Path(__file__).resolve().parent
FIXED_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = STOCKS_DIR / "data"
PROTOCOL_DIR = FIXED_DIR / "protocol"
CONFIRMATION_DIR = FIXED_DIR / "confirmation"
SECTION11_DIR = FIXED_DIR / "section11"
BUNDLE_DIR = FIXED_DIR / "scaling_sensitivity"
DESIGN_PATH = BUNDLE_DIR / "DESIGN.md"
DESIGN_SIDECAR = BUNDLE_DIR / "DESIGN.sha256"
RESULTS_ROOT = STOCKS_DIR / "results" / "scaling_sensitivity"
STAGE_PATH = Path(__file__).resolve()
CONFIG_PATH = STOCKS_DIR / "config.py"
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
T021_TREE = (
    MAIN_WORKTREE / ".pi" / "state" / "worktrees" / "T-021"
    / "fixed_case_studies" / "stocks"
)
DEFAULT_FROZEN_RESULTS_DIR = T021_TREE / "results" / "confirmation"
DEFAULT_SOURCE_CACHE_DIR = DEFAULT_FROZEN_RESULTS_DIR / "source_cache"
ARTIFACT_DIR = MAIN_WORKTREE / ".pi" / "artifacts" / "tasks" / TASK_ID
LEDGER_EXPERIMENTS_PATH = MAIN_WORKTREE / ".pi" / "state" / "EXPERIMENTS.jsonl"

FROZEN_DESIGN_SHA = "1c491d513b635f52eaed8d00b915b834dcb1a37cfd098609a46e7c9a0fbc100a"
FROZEN_CONFIG_SHA = "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52"
FROZEN_ORIGINS_SHA = "ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0"
FROZEN_ORIGINS_SIDECAR_SHA = (
    "3e447a982a614ddb37e4b9716f96bc7f9c651dbe06a3adf59c0a506ff636329d"
)
FROZEN_CONFIRMATION_MANIFEST_SHA = (
    "8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5"
)
FROZEN_CONFIRMATION_CELLS_SHA = (
    "ef13c1ce94310831dafe4da39e040798509fbb35021706fba59cff7729158562"
)
FROZEN_AGGREGATE_SHA = "dfcb1fa1513091b25c3777ad5bc6ad1cf9be4a5eda8e36c9d97b50c029c472d0"
FROZEN_DATA_FILES = 614
FROZEN_DATA_BYTES = 565242193
FROZEN_DATA_DIGEST = "177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5"
FROZEN_DATA_DIGEST_RECIPE = (
    "sha256 over sorted '<relpath> <sha256>' lines relative to the stocks "
    "data root, no trailing newline"
)
FROZEN_SOURCE_CACHE_FILES = 72
FROZEN_SOURCE_CACHE_TRIPLES = 24
FROZEN_REAUDIT_FILES = 46
EXPECTED_ORIGINS = 24
EXPECTED_CONFIGS = 4
EXPECTED_CELLS = 96
EXPECTED_UNITS = 45684
EXPECTED_EXCLUDED = 0
EXPECTED_MISSING_TICKERS = 37
MIN_FREE_BYTES = 3 * 1024**3
ACTIVE_EXPERIMENT_STATUSES = ("queued", "running", "collecting", "requeue_requested")
FORBIDDEN_FLAGS = (
    "--select",
    "--rank",
    "--ranking",
    "--rescore",
    "--re-score",
    "--max-stocks",
    "--horizon-days",
    "--configs",
    "--confirmation",
)
TRANSFORM_NAMES = (TRANSFORM_NAME,)

SEALED_BUNDLE_SPECS = (
    ("confirmation", 11, FROZEN_CONFIRMATION_MANIFEST_SHA),
    ("section11", 8, "c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc"),
    ("section11_smart_home", 9, "a4134ece9292c981933cde21ac5848ada4e02891a2d25d669d66f2ba45b480df"),
    ("map_multistart", 16, "64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3"),
    ("historical" + "_provenance", 21, "98e072ad937f306cb604a0ca2d1755ed91ffb54349408b139d06a5ca1454b796"),
    ("negative_control", 14, "5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d"),
    ("repeated_seeds", 9, "f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3"),
    ("posterior_predictive", 8, "3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476"),
    ("negative_transfer", 11, "0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3"),
    ("four_arm", 9, "a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1"),
    ("covariance_evaluation", 13, "3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f"),
    ("seasonal_diagnostics", 13, "14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238"),
    ("parametric_sensitivity", 11, "0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb"),
    ("calibration", 18, "8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e"),
    ("stocks/provenance", 5, "1ad01963a0d0dd5bb13f98b1d186c034924766437091bda8b422baec5c2d5dd3"),
    ("p2_3_evidence", 16, "1d26df3e4443002e1ce3997523dce99c374fb8da16b2f866e695f031615aad33"),
    ("reaudit", FROZEN_REAUDIT_FILES, None),
)

CELL_COLUMNS = [
    "origin",
    "config",
    "seed",
    "source_seed",
    "transform",
    "tag",
    "n_units",
    "n_excluded",
    "n_failures",
    "median_rel_mae",
    "units_sha256",
    "manifest_sha256",
    "forecasts_sha256",
    "comparator_units_sha256",
    "fit_run_commit",
]
ARM_SUMMARY_COLUMNS = [
    "arm",
    "transform",
    "scope",
    "config",
    "n_cells",
    "n_units",
    "n_excluded",
    "n_failures",
    "median",
    "mean",
    "q1",
    "q3",
    "prop_below_1",
]
PAIRED_SUMMARY_COLUMNS = [
    "scope",
    "config",
    "n_units_frozen",
    "n_units_alternative",
    "n_paired_units",
    "n_excluded_frozen",
    "n_excluded_alternative",
    "n_only_frozen",
    "n_only_alternative",
    "n_unpaired_frozen",
    "n_unpaired_alternative",
    "n_unexplained_unpaired",
    "frozen_median",
    "frozen_mean",
    "frozen_q1",
    "frozen_q3",
    "frozen_prop_below_1",
    "alt_median",
    "alt_mean",
    "alt_q1",
    "alt_q3",
    "alt_prop_below_1",
    "median_paired_diff",
    "mean_paired_diff",
    "q1_paired_diff",
    "q3_paired_diff",
    "prop_paired_diff_lt_0",
    "sign_agreement",
]
PER_ORIGIN_COLUMNS = [
    "origin",
    "n_paired_units",
    "frozen_median",
    "alt_median",
    "median_paired_diff",
    "mean_paired_diff",
    "prop_paired_diff_lt_0",
    "sign_agreement",
]
SCOPE_COLUMNS = ["item", "status", "citations", "reason", "evidence"]
ACCOUNTING_COLUMNS = ["item", "count", "expected", "status", "detail"]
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
BUNDLE_TABLES = [
    "cells.csv",
    "arm_summary.csv",
    "paired_summary.csv",
    "paired_summary.json",
    "per_origin_summary.csv",
    "scope_decisions.csv",
    "accounting.csv",
    "failures.csv",
]
NON_CLAIMS = [
    "No confirmation, new confirmation result, or re-scoring of frozen confirmation cells.",
    "No accuracy improvement/degradation, best-configuration selection, ranking or re-scoring claim.",
    "No significance test, confidence interval, bootstrap, p-value, multiplicity, standard error or causal claim; dependent repeated series/overlapping origins, descriptive only.",
    "No calibration, coverage, interval validity, CRPS, PIT, sharpness, covariance/joint-transfer, seed-distribution/uncertainty, section-11 posterior-predictive, seasonal-potential, negative-transfer, negative-control, parametric-sensitivity or returns-subset claim.",
    "No leave-one-stock-out index result; no fabricated weights/indices; high-weight list is an approximate non-point-in-time proxy.",
    "No paper/** or CLAIMS.json edit; P2-3/B-05/B-06 remain incomplete until PAPER.",
]
LIMITATIONS = [
    "Post-hoc descriptive sensitivity after frozen confirmation outcomes were observed; the frozen confirmation panel is read-only and unchanged.",
    "96 cells and ~45,684 units are dependent: repeated target series, 24 overlapping 365-day origins, four configs sharing one cached ^GSPC NUTS source per origin; no inferential claim.",
    "Target normalized space u/K vs source S/B_S carries a per-origin prior-scale factor B_S/K (recorded, not corrected); estimand is the full alternative scaling pipeline, not a pure prior-free transform effect.",
    "24 cached ^GSPC NUTS sources are under-mixed per confirmation/MANIFEST.json source_fits and are reused identically in both arms; no source-posterior/transfer-strength/covariance claim.",
    "Inherited S&P mechanical overlap/survivorship; 37 missing tickers recorded as availability outcomes, never dropped; B-07 cause unresolved.",
    "Thin bundle only: raw units/forecasts/manifests/source pickles stay in gitignored machine-local trees; clean-clone check verifies committed inputs/tables/fixed point but cannot re-hash machine-local payloads; coordinated rewrite fixed-point ceiling.",
]
_STOP_REQUESTED = {"value": False}


def _on_sigusr1(signum, frame):  # pragma: no cover - smoke/requeue path
    _STOP_REQUESTED["value"] = True


# ---------------------------------------------------------------------------
# Basic IO helpers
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
            elif isinstance(value, np.floating):
                norm[col] = repr(float(value))
            elif isinstance(value, np.integer):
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


def _read_csv_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _display_path(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def _default_artifact_dir() -> Path:
    return ARTIFACT_DIR


def _default_results_root() -> Path:
    return RESULTS_ROOT


def _default_frozen_results_dir() -> Path:
    return DEFAULT_FROZEN_RESULTS_DIR


def _normalise_source_cache_path(value):
    """Compare machine-local cache paths relative to this checkout root.

    The sealed manifest was collected in a worktree, so a cache kept in the
    main checkout can be recorded as an absolute path while a fresh run in the
    main checkout reports it relative to REPO_ROOT.  Normalise both sides to a
    path relative to the main worktree without weakening any file/digest checks.
    """
    if not isinstance(value, dict):
        return value
    out = dict(value)
    raw = out.get("path")
    if isinstance(raw, str):
        try:
            path = Path(raw)
            if not path.is_absolute():
                path = MAIN_WORKTREE / path
            out["path"] = path.resolve().relative_to(MAIN_WORKTREE.resolve()).as_posix()
        except (OSError, ValueError):
            pass
    return out


def _default_source_cache_dir() -> Path:
    return DEFAULT_SOURCE_CACHE_DIR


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


def _verify_sums_dir(
    directory: Path, label: str, expected_files: int | None = None
) -> dict:
    directory = Path(directory)
    sums_path = directory / "SHA256SUMS"
    if not sums_path.exists():
        raise SystemExit(f"sealed bundle red: {label} missing {sums_path}")
    entries = _parse_sha256sums(sums_path)
    if not entries:
        raise SystemExit(f"sealed bundle red: {label} empty SHA256SUMS")
    if expected_files is not None and len(entries) != expected_files:
        raise SystemExit(
            f"sealed bundle red: {label} SHA256SUMS entries {len(entries)} != "
            f"{expected_files}"
        )
    for name, expected in sorted(entries.items()):
        path = directory / name
        if not path.exists():
            path = FIXED_DIR.parent / name
        if not path.exists():
            raise SystemExit(f"sealed bundle red: {label} missing {name}")
        actual = _sha256(path)
        if actual != expected:
            raise SystemExit(
                f"sealed bundle red: {label}/{name} sha256 {actual} != {expected}"
            )
    return {"files": len(entries), "ok": True, "sums_sha256": _sha256(sums_path)}


def _git(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    return proc.stdout.strip()


def _commit_sha_or_unknown() -> str:
    return str(common.commit_sha(REPO_ROOT))


def _text_has_forbidden_flag(text: str) -> str | None:
    for flag in FORBIDDEN_FLAGS:
        if flag in text:
            return flag
    return None


# ---------------------------------------------------------------------------
# Design / frozen input verification
# ---------------------------------------------------------------------------


def design_digest(
    design_path: Path | None = None, sidecar_path: Path | None = None
) -> str:
    design = Path(design_path) if design_path is not None else DESIGN_PATH
    sidecar = Path(sidecar_path) if sidecar_path is not None else DESIGN_SIDECAR
    if not design.exists():
        raise SystemExit(f"design missing: {design}")
    if not sidecar.exists():
        raise SystemExit(f"design sidecar missing: {sidecar}")
    stored_parts = sidecar.read_text(encoding="utf-8").strip().split()
    expected = stored_parts[0] if stored_parts else ""
    actual = _sha256(design)
    if actual != expected:
        raise SystemExit(
            f"DESIGN.sha256 mismatch: {design} sha256 {actual} != {expected}"
        )
    if actual != FROZEN_DESIGN_SHA:
        raise SystemExit(
            f"DESIGN.md sha256 {actual} != frozen T-039 design {FROZEN_DESIGN_SHA}"
        )
    return actual


def _verify_frozen_config(config_path: Path | None = None) -> str:
    path = Path(config_path) if config_path is not None else CONFIG_PATH
    if not path.exists():
        raise SystemExit(f"frozen stocks config missing: {path}")
    sha = _sha256(path)
    if sha != FROZEN_CONFIG_SHA:
        raise SystemExit(
            f"frozen stocks config sha256 mismatch: {path} {sha} != {FROZEN_CONFIG_SHA}"
        )
    return sha


def _verify_origins(protocol_dir: Path | None = None) -> dict:
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    path = proto / "CONFIRMATION_ORIGINS.csv"
    sidecar = proto / "CONFIRMATION_ORIGINS.sha256"
    if not path.exists():
        raise SystemExit(f"frozen origins CSV missing: {path}")
    sha = _sha256(path)
    if sha != FROZEN_ORIGINS_SHA:
        raise SystemExit(
            f"frozen origins sha256 mismatch: {path} {sha} != {FROZEN_ORIGINS_SHA}"
        )
    if not sidecar.exists():
        raise SystemExit(f"frozen origins sidecar missing: {sidecar}")
    sidecar_sha = _sha256(sidecar)
    if sidecar_sha != FROZEN_ORIGINS_SIDECAR_SHA:
        raise SystemExit(
            f"frozen origins sidecar sha256 mismatch: {sidecar} {sidecar_sha} != "
            f"{FROZEN_ORIGINS_SIDECAR_SHA}"
        )
    stored = sidecar.read_text(encoding="utf-8").strip().split()
    if not stored or stored[0] != sha:
        raise SystemExit(
            f"frozen origins sidecar mismatch: {sidecar} {stored[:1]} != {sha}"
        )
    rows = _read_csv_rows(path)
    if len(rows) != EXPECTED_ORIGINS:
        raise SystemExit(f"frozen origins row count {len(rows)} != {EXPECTED_ORIGINS}")
    return {
        "path": _display_path(path),
        "sha256": sha,
        "sidecar_sha256": sidecar_sha,
        "rows": len(rows),
    }


def _frozen_origins_list(protocol_dir: Path | None = None) -> list[str]:
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    path = proto / "CONFIRMATION_ORIGINS.csv"
    return [row["origin"] for row in _read_csv_rows(path)]


def _verify_confirmation(conf_dir: Path | None = None) -> dict:
    conf = Path(conf_dir) if conf_dir is not None else CONFIRMATION_DIR
    manifest_path = conf / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(f"frozen confirmation manifest missing: {manifest_path}")
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != FROZEN_CONFIRMATION_MANIFEST_SHA:
        raise SystemExit(
            "frozen confirmation MANIFEST.json sha256 mismatch: "
            f"{manifest_sha} != {FROZEN_CONFIRMATION_MANIFEST_SHA}"
        )
    manifest = common.load_json(manifest_path)
    sums = _verify_sums_dir(conf, "confirmation", expected_files=11)
    cells_path = conf / "cells.csv"
    if not cells_path.exists():
        raise SystemExit(f"frozen confirmation cells.csv missing: {cells_path}")
    cells_sha = _sha256(cells_path)
    if cells_sha != FROZEN_CONFIRMATION_CELLS_SHA:
        raise SystemExit(
            f"frozen confirmation cells.csv sha256 mismatch: {cells_sha} != "
            f"{FROZEN_CONFIRMATION_CELLS_SHA}"
        )
    recorded = manifest.get("files", {}).get("cells.csv")
    if recorded != cells_sha:
        raise SystemExit(
            f"confirmation MANIFEST cells.csv digest {recorded} != actual {cells_sha}"
        )
    aggregate_sha = manifest.get("files", {}).get("aggregate_by_config.csv")
    if aggregate_sha != FROZEN_AGGREGATE_SHA:
        raise SystemExit(
            f"confirmation aggregate_by_config.csv digest {aggregate_sha} != "
            f"{FROZEN_AGGREGATE_SHA}"
        )
    rows = _read_csv_rows(cells_path)
    if len(rows) != EXPECTED_CELLS:
        raise SystemExit(
            f"confirmation cells.csv rows {len(rows)} != {EXPECTED_CELLS}"
        )
    return {
        "manifest_sha256": manifest_sha,
        "cells_sha256": cells_sha,
        "cells_rows": len(rows),
        "aggregate_sha256": aggregate_sha,
        "source_fits": manifest.get("source_fits", {}),
        "availability_missing_tickers": manifest.get("availability", {})
        .get("missing_tickers", {})
        .get("distinct", None),
        "sums": sums,
    }


def _verify_sealed_bundles(
    specs: tuple | None = None, fixed_dir: Path | None = None
) -> dict:
    use_specs = SEALED_BUNDLE_SPECS if specs is None else specs
    base = Path(fixed_dir) if fixed_dir is not None else FIXED_DIR
    out: dict[str, dict] = {}
    for spec in use_specs:
        name, expected_files, manifest_sha = spec
        directory = base / name
        info = _verify_sums_dir(directory, name, expected_files=expected_files)
        if manifest_sha is not None:
            manifest_path = directory / "MANIFEST.json"
            if not manifest_path.exists():
                raise SystemExit(f"sealed bundle red: {name} missing MANIFEST.json")
            actual_manifest = _sha256(manifest_path)
            if actual_manifest != manifest_sha:
                raise SystemExit(
                    f"sealed bundle red: {name}/MANIFEST.json sha256 "
                    f"{actual_manifest} != {manifest_sha}"
                )
        if name == "reaudit":
            status = common.load_json(directory / "FINDING_STATUS.json")
            expected_counts = {
                "fixed": 15,
                "still-open": 12,
                "refuted": 0,
                "retired": 0,
            }
            if status.get("status_counts") != expected_counts:
                raise SystemExit(
                    "sealed bundle red: reaudit status_counts "
                    f"{status.get('status_counts')} != {expected_counts}"
                )
            rows = status.get("rows", status.get("findings", []))
            if len(rows) != 27:
                raise SystemExit(
                    f"sealed bundle red: reaudit rows {len(rows)} != 27"
                )
            audit_manifest = common.load_json(directory / "MANIFEST.json")
            if len(audit_manifest.get("logs", [])) != 44:
                raise SystemExit(
                    "sealed bundle red: reaudit MANIFEST.logs "
                    f"{len(audit_manifest.get('logs', []))} != 44"
                )
        out[name] = info
    return out


def _sealed_record(sealed: dict) -> dict:
    return {
        name: {"files": item["files"], "ok": bool(item["ok"])}
        for name, item in sorted(sealed.items())
    }


def _data_tree_digest(data_dir: Path | None = None) -> dict:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    if not root.is_dir():
        raise SystemExit(f"frozen stocks data tree missing: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    lines = []
    total = 0
    for path in files:
        rel = path.relative_to(root).as_posix()
        total += path.stat().st_size
        lines.append(f"{rel} {_sha256(path)}")
    digest = hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()
    return {
        "path": _display_path(root),
        "files": len(files),
        "bytes": int(total),
        "digest": digest,
        "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
    }


def _verify_data_tree(
    data_dir: Path | None = None,
    origins: list[str] | None = None,
    *,
    confirmation_dir: Path | None = None,
) -> dict:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    if not root.is_dir():
        raise SystemExit(f"frozen stocks data tree missing: {root}")
    tree = _data_tree_digest(root)
    if tree["files"] != FROZEN_DATA_FILES:
        raise SystemExit(
            f"data tree files {tree['files']} != {FROZEN_DATA_FILES} ({root})"
        )
    if tree["bytes"] != FROZEN_DATA_BYTES:
        raise SystemExit(
            f"data tree bytes {tree['bytes']} != {FROZEN_DATA_BYTES} ({root})"
        )
    if tree["digest"] != FROZEN_DATA_DIGEST:
        raise SystemExit(
            f"data tree digest {tree['digest']} != {FROZEN_DATA_DIGEST} ({root})"
        )
    origin_list = list(origins or _frozen_origins_list())
    universes = []
    for origin in origin_list:
        path = root / "universe" / f"universe_{origin}.csv"
        if not path.exists():
            raise SystemExit(f"frozen universe missing for {origin}: {path}")
        universes.append(origin)
    tree["universes_present"] = len(universes)
    if confirmation_dir is not None:
        cells_path = Path(confirmation_dir) / "cells.csv"
        if not cells_path.exists():
            raise SystemExit(f"universe cross-check needs confirmation/cells.csv: {cells_path}")
        by_origin: dict[str, set[str]] = {}
        for row in _read_csv_rows(cells_path):
            by_origin.setdefault(row["origin"], set()).add(row["universe_sha256"])
        matched = 0
        for origin in origin_list:
            expected = by_origin.get(origin)
            if not expected:
                raise SystemExit(
                    f"universe cross-check: confirmation/cells.csv lacks origin {origin}"
                )
            if len(expected) != 1:
                raise SystemExit(
                    f"universe cross-check: origin {origin} has inconsistent "
                    f"universe_sha256 values {sorted(expected)}"
                )
            actual = _sha256(root / "universe" / f"universe_{origin}.csv")
            wanted = next(iter(expected))
            if actual != wanted:
                raise SystemExit(
                    f"universe cross-check: universe_{origin}.csv sha256 {actual} != "
                    f"confirmation/cells.csv universe_sha256 {wanted}"
                )
            matched += 1
        tree["universe_sha256_matched"] = matched
    return tree


def _source_cache_snapshot(cache_dir: Path) -> dict:
    root = Path(cache_dir)
    if not root.is_dir():
        raise SystemExit(f"source cache directory missing: {root}")
    entries: dict[str, str] = {}
    dirs = []
    for path in sorted(root.iterdir()):
        if path.is_dir():
            dirs.append(path.name)
            continue
        entries[path.name] = _sha256(path)
    if dirs:
        raise SystemExit(f"source cache contains unexpected directories: {dirs}")
    digest = hashlib.sha256(
        "\n".join(f"{name} {entries[name]}" for name in sorted(entries)).encode()
    ).hexdigest()
    return {"entries": entries, "digest": digest, "files": len(entries)}


def _source_cache_expected_entries(sec_dir: Path | None = None) -> dict[str, str]:
    sec = Path(sec_dir) if sec_dir is not None else SECTION11_DIR
    manifest = common.load_json(sec / "MANIFEST.json")
    files = manifest.get("inputs", {}).get("source_cache", {}).get("files", [])
    if len(files) != FROZEN_SOURCE_CACHE_TRIPLES:
        raise SystemExit(
            f"sealed section11 source_cache entries {len(files)} != "
            f"{FROZEN_SOURCE_CACHE_TRIPLES}"
        )
    origin_stems = {
        f"source__{origin}__nuts__seed{runner.source_seed_for(origin)}"
        for origin in _frozen_origins_list()
    }
    entries: dict[str, str] = {}
    seen = set()
    for entry in files:
        stem = entry["stem"]
        seen.add(stem)
        if stem not in origin_stems:
            raise SystemExit(f"sealed section11 source_cache unexpected stem {stem}")
        entries[f"{stem}.pkl"] = entry["pkl_sha256"]
        entries[f"{stem}.json"] = entry["t_scale_sha256"]
        entries[f"{stem}.fit_info.json"] = entry["fit_info_sha256"]
    missing = sorted(origin_stems - seen)
    if missing:
        raise SystemExit(f"sealed section11 source_cache lacks stems {missing}")
    if len(entries) != FROZEN_SOURCE_CACHE_FILES:
        raise SystemExit(
            f"sealed source_cache entries {len(entries)} != {FROZEN_SOURCE_CACHE_FILES}"
        )
    return entries


def _verify_source_cache(
    cache_dir: Path | None = None,
    *,
    sec_dir: Path | None = None,
    conf_dir: Path | None = None,
    origins: list[str] | None = None,
) -> dict:
    root = Path(cache_dir) if cache_dir is not None else DEFAULT_SOURCE_CACHE_DIR
    sec = Path(sec_dir) if sec_dir is not None else SECTION11_DIR
    conf = Path(conf_dir) if conf_dir is not None else CONFIRMATION_DIR
    expected = _source_cache_expected_entries(sec)
    snapshot = _source_cache_snapshot(root)
    if snapshot["files"] != FROZEN_SOURCE_CACHE_FILES:
        raise SystemExit(
            f"source cache files {snapshot['files']} != {FROZEN_SOURCE_CACHE_FILES} ({root})"
        )
    missing = sorted(set(expected) - set(snapshot["entries"]))
    extra = sorted(set(snapshot["entries"]) - set(expected))
    if missing:
        raise SystemExit(f"source cache missing triple file(s): {missing[:5]}")
    if extra:
        raise SystemExit(f"source cache stray/unexpected file(s): {extra[:5]}")
    for name, expected_sha in sorted(expected.items()):
        actual = snapshot["entries"].get(name)
        if actual != expected_sha:
            raise SystemExit(
                f"source cache triple {name} sha256 {actual} != frozen {expected_sha}"
            )
    sec_manifest = common.load_json(sec / "MANIFEST.json")
    sec_files = {
        e["stem"]: e for e in sec_manifest["inputs"]["source_cache"]["files"]
    }
    conf_manifest = common.load_json(conf / "MANIFEST.json")
    conf_fits = {row["origin"]: row for row in conf_manifest["source_fits"]["origins"]}
    origin_list = list(origins or _frozen_origins_list())
    if len(conf_fits) != FROZEN_SOURCE_CACHE_TRIPLES:
        raise SystemExit(
            f"confirmation source_fits origins {len(conf_fits)} != "
            f"{FROZEN_SOURCE_CACHE_TRIPLES}"
        )
    fit_matches = 0
    for origin in origin_list:
        stem = f"source__{origin}__nuts__seed{runner.source_seed_for(origin)}"
        pkl_path = root / f"{stem}.pkl"
        if pkl_path.stat().st_size != int(sec_files[stem]["bytes"]):
            raise SystemExit(
                f"source cache {stem}.pkl bytes {pkl_path.stat().st_size} != "
                f"sealed {sec_files[stem]['bytes']}"
            )
        fit_sha = snapshot["entries"][f"{stem}.fit_info.json"]
        expected_fit = conf_fits[origin]["fit_info_sha256"]
        if fit_sha != expected_fit:
            raise SystemExit(
                f"source cache fit_info sha256 mismatch for {origin}: "
                f"{fit_sha} != confirmation {expected_fit}"
            )
        fit_matches += 1
    return {
        "path": _display_path(root),
        "files": snapshot["files"],
        "triples": len(origin_list),
        "digest": snapshot["digest"],
        "entries": snapshot["entries"],
        "fit_info_matches": fit_matches,
        "pkl_bytes_matched": len(origin_list),
    }


def _expected_cells(protocol_dir: Path | None = None) -> list[dict]:
    origins = _frozen_origins_list(protocol_dir)
    cells = []
    for oi, origin in enumerate(origins):
        for ci, config in enumerate(CONFIRMATION_CONFIGS):
            seed = runner.seed_for(oi, ci)
            source_seed = runner.source_seed_for(origin)
            stem = f"source__{origin}__nuts__seed{source_seed}"
            tag = common.uncertainty_tag(
                config=config, origin=origin, seed=seed, tag_suffix=TAG_SUFFIX
            )
            cells.append(
                {
                    "origin": origin,
                    "origin_index": oi,
                    "config": config,
                    "config_index": ci,
                    "seed": int(seed),
                    "source_seed": int(source_seed),
                    "source_stem": stem,
                    "tag": tag,
                    "transform": TRANSFORM_NAME,
                }
            )
    return cells


def _verify_frozen_units(
    conf_dir: Path | None = None,
    results_dir: Path | None = None,
    *,
    cells: list[dict] | None = None,
) -> dict:
    conf = Path(conf_dir) if conf_dir is not None else CONFIRMATION_DIR
    results = (
        Path(results_dir) if results_dir is not None else DEFAULT_FROZEN_RESULTS_DIR
    )
    cell_list = list(cells) if cells is not None else _expected_cells()
    cells_path = conf / "cells.csv"
    if not cells_path.exists():
        raise SystemExit(f"confirmation cells.csv missing: {cells_path}")
    rows = _read_csv_rows(cells_path)
    by_key = {
        (row["config"], row["origin"], int(row["seed"])): row for row in rows
    }
    if len(by_key) != EXPECTED_CELLS:
        raise SystemExit(
            f"confirmation cells.csv unique cells {len(by_key)} != {EXPECTED_CELLS}"
        )
    expected_keys = {
        (c["config"], c["origin"], int(c["seed"])) for c in cell_list
    }
    if set(by_key) != expected_keys:
        missing = sorted(expected_keys - set(by_key))
        extra = sorted(set(by_key) - expected_keys)
        raise SystemExit(
            f"confirmation cells.csv keys mismatch plan: missing={missing[:3]} "
            f"extra={extra[:3]}"
        )
    if not results.is_dir():
        raise SystemExit(f"frozen confirmation results tree missing: {results}")
    entries: dict[str, str] = {}
    n_units_by_key: dict[str, int] = {}
    for cell in cell_list:
        key = (cell["config"], cell["origin"], int(cell["seed"]))
        row = by_key[key]
        tag = f"{cell['config']}__{cell['origin']}__seed{cell['seed']}"
        units_path = results / f"units_{tag}.csv"
        if not units_path.exists():
            raise SystemExit(f"frozen comparator units missing for cell {tag}: {units_path}")
        actual = _sha256(units_path)
        if actual != row["units_sha256"]:
            raise SystemExit(
                f"frozen comparator units sha256 mismatch for cell {tag}: "
                f"{actual} != confirmation {row['units_sha256']}"
            )
        with open(units_path, newline="", encoding="utf-8") as fh:
            unit_rows = list(csv.DictReader(fh))
        if len(unit_rows) != int(row["n_units"]):
            raise SystemExit(
                f"frozen comparator units rows mismatch for cell {tag}: "
                f"{len(unit_rows)} != confirmation {row['n_units']}"
            )
        entries[tag] = actual
        n_units_by_key[tag] = len(unit_rows)
        manifest_path = results / f"manifest_{tag}.json"
        if manifest_path.exists():
            manifest = common.load_json(manifest_path)
            if manifest.get("stage") != "confirmation":
                raise SystemExit(
                    f"frozen comparator manifest stage mismatch for cell {tag}: "
                    f"{manifest.get('stage')!r}"
                )
        else:
            raise SystemExit(
                f"frozen comparator manifest missing for cell {tag}: {manifest_path}"
            )
    return {
        "verified": len(entries),
        "entries": entries,
        "n_units_by_tag": n_units_by_key,
        "results_dir": _display_path(results),
    }


def _check_disk_free(required_bytes: int = MIN_FREE_BYTES) -> dict:
    usage = shutil.disk_usage(REPO_ROOT)
    info = {
        "free_bytes": int(usage.free),
        "required_bytes": int(required_bytes),
        "ok": bool(usage.free >= required_bytes),
    }
    if not info["ok"]:
        raise SystemExit(
            f"disk free {usage.free} bytes < required {required_bytes} bytes"
        )
    return info


def _active_experiments(path: Path | None = None) -> list[dict]:
    ledger = Path(path) if path is not None else LEDGER_EXPERIMENTS_PATH
    if not ledger.exists():
        return []
    latest: dict[str, dict] = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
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


def _refuse_active_experiments(path: Path | None = None) -> list[dict]:
    active = _active_experiments(path)
    if active:
        raise SystemExit(
            "preflight failed: active experiment(s) present: "
            + ", ".join(f"{item['id']}({item['status']})" for item in active)
        )
    return active


# ---------------------------------------------------------------------------
# Alternative transform
# ---------------------------------------------------------------------------


def compute_transform_stats(
    smp_train: pd.DataFrame,
    stocks_train: pd.DataFrame,
    stocks_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Moment-aligned, training-only target transform (DESIGN.md §3.1).

    Returns transformed copies of ``(stocks_train, stocks_test)`` and a
    deterministic stats payload. Does not mutate the inputs.
    """
    smp = smp_train["y"].to_numpy(dtype=float)
    if smp.size == 0 or not np.all(np.isfinite(smp)):
        raise ValueError("context training y is empty or non-finite")
    m_s = float(smp.mean())
    d_s = float(smp.std(ddof=0))
    b_s = float(np.abs(smp).max())
    if not (math.isfinite(m_s) and math.isfinite(d_s) and math.isfinite(b_s)):
        raise ValueError("context training statistics are non-finite")
    if d_s <= 0.0 or b_s <= 0.0:
        raise ValueError(
            f"degenerate context statistics: sd={d_s!r}, maxabs={b_s!r}"
        )

    out_train = stocks_train.copy(deep=True)
    out_test = stocks_test.copy(deep=True)
    per_series: dict[str, dict] = {}
    flat_series: list[str] = []
    train_arrays: list[np.ndarray] = []
    for series in sorted(stocks_train["series"].unique()):
        mask_tr = stocks_train["series"] == series
        mask_te = stocks_test["series"] == series
        y_tr = stocks_train.loc[mask_tr, "y"].to_numpy(dtype=float)
        y_te = stocks_test.loc[mask_te, "y"].to_numpy(dtype=float)
        if y_tr.size == 0:
            continue
        mu = float(y_tr.mean())
        sd = float(y_tr.std(ddof=0))
        if not (math.isfinite(mu) and math.isfinite(sd) and sd > 0.0):
            if not (math.isfinite(mu) and math.isfinite(sd)):
                raise ValueError(
                    f"target series {series} has non-finite training statistics"
                )
            if sd <= 0.0:
                flat_series.append(series)
            u_tr = y_tr.copy()
            u_te = y_te.copy()
        else:
            u_tr = m_s + d_s * (y_tr - mu) / sd
            u_te = m_s + d_s * (y_te - mu) / sd
        if not (np.all(np.isfinite(u_tr)) and np.all(np.isfinite(u_te))):
            raise ValueError(f"target series {series} produced non-finite values")
        out_train.loc[mask_tr, "y"] = u_tr
        out_test.loc[mask_te, "y"] = u_te
        per_series[series] = {
            "mean": mu,
            "sd": sd,
            "flat_series": bool(series in flat_series),
        }
        train_arrays.append(np.abs(u_tr))
    if not train_arrays:
        raise ValueError("no target series in stocks_train")
    k = float(max(float(arr.max()) for arr in train_arrays))
    if not math.isfinite(k) or k <= 0.0:
        raise ValueError(f"degenerate target maxabs normalization K={k!r}")
    ratio = float(b_s / k)
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(f"degenerate prior-scale ratio B_S/K={ratio!r}")
    stats = {
        "transform": TRANSFORM_NAME,
        "transform_version": TRANSFORM_VERSION,
        "context_mean": m_s,
        "context_sd": d_s,
        "context_maxabs": b_s,
        "target_maxabs": k,
        "prior_scale_ratio": ratio,
        "n_series": len(per_series),
        "flat_series": sorted(flat_series),
        "series_params": per_series,
    }
    canonical = {
        "transform": TRANSFORM_NAME,
        "transform_version": TRANSFORM_VERSION,
        "context_mean": m_s,
        "context_sd": d_s,
        "context_maxabs": b_s,
        "target_maxabs": k,
        "prior_scale_ratio": ratio,
        "n_series": len(per_series),
        "flat_series": sorted(flat_series),
        "series_params": per_series,
    }
    stats["series_params_sha256"] = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return out_train, out_test, stats


def _transform_summary(stats: dict) -> dict:
    return {
        "transform": stats["transform"],
        "transform_version": stats["transform_version"],
        "context_mean": stats["context_mean"],
        "context_sd": stats["context_sd"],
        "context_maxabs": stats["context_maxabs"],
        "target_maxabs": stats["target_maxabs"],
        "prior_scale_ratio": stats["prior_scale_ratio"],
        "n_series": stats["n_series"],
        "flat_series": stats["flat_series"],
        "series_params_sha256": stats["series_params_sha256"],
    }


@contextlib.contextmanager
def offline_loader_guard():
    """Force the cache-only loader path: yfinance.download returns an empty frame."""
    try:
        import yfinance as yf
    except ImportError:  # pragma: no cover - minimal test environments
        yield None
        return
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


def _transform_gate_for_origin(origin: str, data_dir: Path | None = None) -> dict:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    universe_path = root / "universe" / f"universe_{origin}.csv"
    if not universe_path.exists():
        raise SystemExit(f"frozen universe missing for {origin}: {universe_path}")
    tickers = pd.read_csv(universe_path)["ticker"].tolist()
    with offline_loader_guard():
        smp_train, _smp_test, stocks_train, stocks_test, availability = (
            runner.load_origin_data(
                origin,
                tickers,
                negative_control=False,
                max_stocks=None,
                seed=common.BASE_SEED,
                horizon_days=None,
            )
        )
    try:
        _tr, _te, stats = compute_transform_stats(smp_train, stocks_train, stocks_test)
    except ValueError as err:
        raise SystemExit(
            f"transform preflight gate failed for origin {origin}: {err}"
        ) from err
    if stats["flat_series"]:
        raise SystemExit(
            f"transform preflight gate failed for origin {origin}: flat target series "
            f"{stats['flat_series'][:5]} (no silent flat-series fallback allowed)"
        )
    summary = _transform_summary(stats)
    summary["availability_n_used"] = int(availability.get("n_used", 0))
    summary["availability_n_missing"] = len(
        availability.get("missing_from_train_or_test", [])
    )
    return summary


def _transform_gate_all_origins(
    origins: list[str], data_dir: Path | None = None
) -> dict:
    return {origin: _transform_gate_for_origin(origin, data_dir) for origin in origins}


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


def _verify_frozen_inputs(
    *,
    check_sealed: bool = True,
    check_data: bool = True,
    check_source_cache: bool = True,
    check_frozen_units: bool = True,
    check_disk: bool = True,
    check_active: bool = False,
    config_path: Path | None = None,
    protocol_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    data_dir: Path | None = None,
    source_cache_dir: Path | None = None,
    frozen_results_dir: Path | None = None,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
    ledger_path: Path | None = None,
) -> dict:
    design_sha = design_digest(design_path, design_sidecar)
    config_sha = _verify_frozen_config(config_path)
    origins_info = _verify_origins(protocol_dir)
    confirmation_info = _verify_confirmation(confirmation_dir)
    sealed_info = _verify_sealed_bundles() if check_sealed else {}
    disk = _check_disk_free() if check_disk else {}
    cells = _expected_cells(protocol_dir)
    data_info = None
    if check_data:
        data_info = _verify_data_tree(
            data_dir,
            _frozen_origins_list(protocol_dir),
            confirmation_dir=confirmation_dir or CONFIRMATION_DIR,
        )
    source_cache_info = None
    if check_source_cache:
        source_cache_info = _verify_source_cache(
            source_cache_dir,
            sec_dir=section11_dir,
            conf_dir=confirmation_dir,
            origins=_frozen_origins_list(protocol_dir),
        )
    units_info = None
    if check_frozen_units:
        units_info = _verify_frozen_units(
            confirmation_dir,
            frozen_results_dir,
            cells=cells,
        )
    active = _active_experiments(ledger_path)
    if check_active and active:
        raise SystemExit(
            "preflight failed: active experiment(s) present: "
            + ", ".join(f"{item['id']}({item['status']})" for item in active)
        )
    return {
        "design_sha256": design_sha,
        "config_sha256": config_sha,
        "origins": origins_info,
        "confirmation": confirmation_info,
        "section11": {
            "manifest_sha256": _sha256(
                Path(section11_dir or SECTION11_DIR) / "MANIFEST.json"
            ),
            "sums": _verify_sums_dir(
                Path(section11_dir or SECTION11_DIR), "section11", expected_files=8
            ),
        },
        "sealed_bundles": sealed_info,
        "disk": disk,
        "data_tree": data_info,
        "source_cache": source_cache_info,
        "frozen_units": units_info,
        "active_experiments": active,
        "cells": cells,
    }


def run_preflight(
    out_path: Path | None = None,
    *,
    write: bool = True,
    check_transform: bool = True,
    data_dir: Path | None = None,
    config_path: Path | None = None,
    protocol_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    source_cache_dir: Path | None = None,
    frozen_results_dir: Path | None = None,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
    ledger_path: Path | None = None,
) -> dict:
    info = _verify_frozen_inputs(
        check_active=True,
        check_data=True,
        check_source_cache=True,
        check_frozen_units=True,
        check_disk=True,
        config_path=config_path,
        protocol_dir=protocol_dir,
        confirmation_dir=confirmation_dir,
        section11_dir=section11_dir,
        data_dir=data_dir,
        source_cache_dir=source_cache_dir,
        frozen_results_dir=frozen_results_dir,
        design_path=design_path,
        design_sidecar=design_sidecar,
        ledger_path=ledger_path,
    )
    origin_list = _frozen_origins_list(protocol_dir)
    transform_gate = (
        _transform_gate_all_origins(origin_list, data_dir) if check_transform else {}
    )
    payload = {
        "schema": "vangja-scaling-sensitivity-preflight-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": "ok",
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "design": {
            "path": DESIGN_PATH_REL,
            "sha256": info["design_sha256"],
            "sidecar_sha256": _sha256(design_sidecar or DESIGN_SIDECAR),
        },
        "active_experiments": {
            "count": len(info["active_experiments"]),
            "active": info["active_experiments"],
        },
        "inputs": {
            "stocks_config": {
                "path": _display_path(config_path or CONFIG_PATH),
                "sha256": info["config_sha256"],
                "expected": FROZEN_CONFIG_SHA,
            },
            "origins": info["origins"],
            "confirmation": {
                "manifest_sha256": info["confirmation"]["manifest_sha256"],
                "cells_sha256": info["confirmation"]["cells_sha256"],
                "cells_rows": info["confirmation"]["cells_rows"],
                "sums": info["confirmation"]["sums"],
            },
            "section11": info["section11"],
            "data_tree": info["data_tree"],
            "source_cache": info["source_cache"],
            "frozen_units": info["frozen_units"],
            "sealed_bundles": _sealed_record(info["sealed_bundles"]),
            "disk": info["disk"],
            "transform_gate": transform_gate,
        },
        "counts": {
            "origins": EXPECTED_ORIGINS,
            "configs": EXPECTED_CONFIGS,
            "cells": EXPECTED_CELLS,
            "source_cache_files": FROZEN_SOURCE_CACHE_FILES,
            "source_cache_triples": FROZEN_SOURCE_CACHE_TRIPLES,
            "frozen_units_verified": info["frozen_units"]["verified"],
        },
        "transform_declarations": {
            "transform": TRANSFORM_NAME,
            "transform_version": TRANSFORM_VERSION,
            "frozen_chain_stage_1": "runner.rescale_dataset min/max range map (read-only comparator)",
            "alternative_stage_1": (
                "training moment alignment u=M_S+D_S*(y-mu_i)/sigma_i, then "
                "scaler=maxabs scale_mode=complete -> target normalized u/K"
            ),
            "source_prior_units": "source normalized S/B_S; expected per-origin misalignment factor B_S/K",
        },
        "non_claims": list(NON_CLAIMS),
    }
    if write:
        target = (
            Path(out_path)
            if out_path is not None
            else (_default_artifact_dir() / "preflight.json")
        )
        _atomic_write_json(target, payload)
        print(f"[preflight] ok -> {target}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def _plan_inputs(
    *,
    verify_machine_local: bool,
    config_path: Path | None = None,
    protocol_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    data_dir: Path | None = None,
    source_cache_dir: Path | None = None,
    frozen_results_dir: Path | None = None,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
) -> dict:
    design_sha = design_digest(design_path, design_sidecar)
    config_sha = _verify_frozen_config(config_path)
    origins_info = _verify_origins(protocol_dir)
    confirmation = _verify_confirmation(confirmation_dir)
    sealed = _verify_sealed_bundles()
    cells = _expected_cells(protocol_dir)
    expected = _source_cache_expected_entries(section11_dir)
    out = {
        "design_sha256": design_sha,
        "design_sidecar_sha256": _sha256(design_sidecar or DESIGN_SIDECAR),
        "stocks_config": {
            "path": _display_path(config_path or CONFIG_PATH),
            "sha256": config_sha,
        },
        "origins": origins_info,
        "confirmation": {
            "manifest_sha256": confirmation["manifest_sha256"],
            "cells_sha256": confirmation["cells_sha256"],
            "cells_rows": confirmation["cells_rows"],
            "sums": confirmation["sums"],
        },
        "section11": {
            "manifest_sha256": _sha256(
                Path(section11_dir or SECTION11_DIR) / "MANIFEST.json"
            ),
            "source_cache_expected_files": FROZEN_SOURCE_CACHE_FILES,
            "source_cache_entries_sha256": hashlib.sha256(
                json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        },
        "sealed_bundles": _sealed_record(sealed),
        "machine_local_verified": bool(verify_machine_local),
    }
    if verify_machine_local:
        data_tree = _verify_data_tree(
            data_dir,
            _frozen_origins_list(protocol_dir),
            confirmation_dir=confirmation_dir or CONFIRMATION_DIR,
        )
        source_cache = _verify_source_cache(
            source_cache_dir,
            sec_dir=section11_dir,
            conf_dir=confirmation_dir,
            origins=_frozen_origins_list(protocol_dir),
        )
        frozen_units = _verify_frozen_units(
            confirmation_dir, frozen_results_dir, cells=cells
        )
        out["data_tree"] = data_tree
        out["source_cache"] = {
            "files": source_cache["files"],
            "triples": source_cache["triples"],
            "digest": source_cache["digest"],
            "fit_info_matches": source_cache["fit_info_matches"],
            "pkl_bytes_matched": source_cache["pkl_bytes_matched"],
        }
        out["frozen_units"] = {
            "verified": frozen_units["verified"],
            "entries": frozen_units["entries"],
        }
    else:
        out["data_tree"] = None
        out["source_cache"] = None
        out["frozen_units"] = None
    return out


def build_plan(
    *,
    check_transform: bool = True,
    verify_machine_local: bool = True,
    config_path: Path | None = None,
    protocol_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    data_dir: Path | None = None,
    source_cache_dir: Path | None = None,
    frozen_results_dir: Path | None = None,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
) -> dict:
    design_sha = design_digest(design_path, design_sidecar)
    config_sha = _verify_frozen_config(config_path)
    cells = _expected_cells(protocol_dir)
    if len(cells) != EXPECTED_CELLS:
        raise SystemExit(f"expected {EXPECTED_CELLS} cells, got {len(cells)}")
    section11_manifest = common.load_json(
        Path(section11_dir or SECTION11_DIR) / "MANIFEST.json"
    )
    source_files = {
        entry["stem"]: entry
        for entry in section11_manifest["inputs"]["source_cache"]["files"]
    }
    plan_cells = []
    for cell in cells:
        entry = source_files[cell["source_stem"]]
        plan_cells.append(
            {
                **cell,
                "source_pkl_sha256": entry["pkl_sha256"],
                "source_t_scale_sha256": entry["t_scale_sha256"],
                "source_fit_info_sha256": entry["fit_info_sha256"],
                "expected_manifest": f"manifest_{cell['tag']}.json",
                "expected_units": f"units_{cell['tag']}.csv",
                "expected_forecasts": f"forecasts_{cell['tag']}.csv",
            }
        )
    transform_gate = {}
    if check_transform:
        transform_gate = _transform_gate_all_origins(
            _frozen_origins_list(protocol_dir), data_dir
        )
    inputs = _plan_inputs(
        verify_machine_local=verify_machine_local,
        config_path=config_path,
        protocol_dir=protocol_dir,
        confirmation_dir=confirmation_dir,
        section11_dir=section11_dir,
        data_dir=data_dir,
        source_cache_dir=source_cache_dir,
        frozen_results_dir=frozen_results_dir,
        design_path=design_path,
        design_sidecar=design_sidecar,
    )
    return {
        "schema": "vangja-scaling-sensitivity-plan-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": "planned_not_run",
        "design_sha256": design_sha,
        "stocks_config_sha256": config_sha,
        "protocol": "Vangja-project/REVIEW/PLAN.md:350-355 (P2-4)",
        "counts": {
            "origins": EXPECTED_ORIGINS,
            "configs": EXPECTED_CONFIGS,
            "cells": len(plan_cells),
            "alternative_arms": 1,
            "frozen_comparator_cells": EXPECTED_CELLS,
        },
        "origins": _frozen_origins_list(protocol_dir),
        "configs": list(CONFIRMATION_CONFIGS),
        "arms": [TRANSFORM_NAME],
        "transform_declarations": {
            "transform": TRANSFORM_NAME,
            "transform_version": TRANSFORM_VERSION,
            "definition": (
                "training-only u_i = M_S + D_S*(y_i - mu_i)/sigma_i applied to "
                "train and test; scaler=maxabs scale_mode=complete; target "
                "normalized y = u_i/K; source normalized y = S/B_S; expected "
                "per-origin prior-scale misalignment factor B_S/K"
            ),
            "frozen_chain_stage_1_unchanged": False,
            "stage_2_unchanged": True,
            "preflight_transform_gate": transform_gate,
        },
        "seed_policy": {
            "base_seed": common.BASE_SEED,
            "target_seed_rule": "seed_for(oi, ci) = 42 + 100*oi + ci",
            "source_seed_rule": (
                "source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1)"
            ),
            "no_seed_averaging": True,
            "matches_frozen_confirmation_cells": True,
        },
        "tag_policy": {
            "tag_suffix": TAG_SUFFIX,
            "tag_pattern": "<config>__<origin>__seed<seed>__scaling_moment",
            "distinct_from_confirmation_and_section11": True,
        },
        "endpoint": {
            "unit": "series x origin x config",
            "metric": "Relative MAE vs persistence (common.unit_metrics, REL_MAE_EPSILON=1e-3)",
            "difference": "rel_mae(moment_maxabs_aligned) - rel_mae(frozen_confirmation)",
            "positive_means": "alternative worse than frozen",
            "primary_row": "pooled paired row in paired_summary.csv",
            "descriptive_only": True,
            "no_inference": "no significance test/CI/bootstrap/p-value/multiplicity claim",
        },
        "scope_decisions": scope_decisions_rows(),
        "non_claims": list(NON_CLAIMS),
        "limitations": list(LIMITATIONS),
        "expected_tables": list(BUNDLE_TABLES),
        "expected_counts": {
            "cells": EXPECTED_CELLS,
            "alternative_units_csv": EXPECTED_CELLS,
            "alternative_manifests": EXPECTED_CELLS,
            "alternative_forecasts_csv": EXPECTED_CELLS,
            "source_cache_triples": FROZEN_SOURCE_CACHE_TRIPLES,
            "source_cache_files": FROZEN_SOURCE_CACHE_FILES,
            "frozen_comparator_units_verified": EXPECTED_CELLS,
        },
        "cells": plan_cells,
        "inputs": inputs,
    }


def plan_manifest(plan: dict) -> dict:
    plan_sha = hashlib.sha256(_json_text(plan).encode()).hexdigest()
    return {
        "schema": "vangja-scaling-sensitivity-plan-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": "planned_not_run",
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "design_sha256": plan["design_sha256"],
        "stocks_config_sha256": plan["stocks_config_sha256"],
        "plan_sha256": plan_sha,
        "command": (
            "uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py "
            "--plan --plan-dir <dir>"
        ),
        "counts": plan["counts"],
        "expected_counts": plan["expected_counts"],
        "expected_tables": plan["expected_tables"],
        "transform_declarations": plan["transform_declarations"],
        "scope_decisions": plan["scope_decisions"],
        "cells": [
            {
                "origin": c["origin"],
                "config": c["config"],
                "seed": c["seed"],
                "source_seed": c["source_seed"],
                "source_stem": c["source_stem"],
                "tag": c["tag"],
                "transform": c["transform"],
                "source_pkl_sha256": c["source_pkl_sha256"],
                "source_t_scale_sha256": c["source_t_scale_sha256"],
                "source_fit_info_sha256": c["source_fit_info_sha256"],
            }
            for c in plan["cells"]
        ],
        "inputs": plan["inputs"],
        "non_claims": plan["non_claims"],
        "does_not": [
            "fit any model or compute any forecast/metric",
            "fetch data or touch the network",
            "select, rank or re-score a configuration",
            "write the frozen T-021/T-012 results trees or a sealed bundle",
        ],
    }


def write_plan(out_dir: Path | None = None, **kwargs) -> dict:
    plan = build_plan(**kwargs)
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
        f"{manifest_path} (sha256 {_sha256(manifest_path)})",
        flush=True,
    )
    return {
        "plan": plan,
        "plan_manifest": manifest,
        "plan_path": plan_path,
        "manifest_path": manifest_path,
    }


# ---------------------------------------------------------------------------
# Run / resume
# ---------------------------------------------------------------------------


def cell_paths(root: Path, tag: str) -> dict[str, Path]:
    root = Path(root)
    return {
        "manifest": root / f"manifest_{tag}.json",
        "units": root / f"units_{tag}.csv",
        "forecasts": root / f"forecasts_{tag}.csv",
    }


def _refuse_frozen_results_root(root: Path) -> None:
    resolved = Path(root).resolve()
    forbidden = [
        CONFIRMATION_DIR.resolve(),
        SECTION11_DIR.resolve(),
        BUNDLE_DIR.resolve(),
        T021_TREE.resolve(),
        PROTOCOL_DIR.resolve(),
    ] + [(FIXED_DIR / name).resolve() for name, _, _ in SEALED_BUNDLE_SPECS]
    for path in forbidden:
        if resolved == path or path in resolved.parents or resolved in path.parents:
            raise SystemExit(
                f"Refusing to write results under a frozen/sealed tree: {root} overlaps {path}"
            )
    if resolved.name == "confirmation" or resolved.name.startswith("results_smoke"):
        raise SystemExit(f"Refusing results root name {resolved.name!r}: {root}")


def _refuse_frozen_bundle_dir(bundle: Path) -> None:
    resolved = Path(bundle).resolve()
    frozen_paths = [
        CONFIRMATION_DIR.resolve(),
        SECTION11_DIR.resolve(),
        PROTOCOL_DIR.resolve(),
        DATA_DIR.resolve(),
        T021_TREE.resolve(),
    ] + [(FIXED_DIR / name).resolve() for name, _, _ in SEALED_BUNDLE_SPECS]
    # Our own bundle dir is the only allowed fixed_case_studies/scaling_sensitivity.
    for path in frozen_paths:
        if resolved == path or resolved in path.parents or path in resolved.parents:
            raise SystemExit(
                f"Refusing bundle under a frozen/sealed tree: {bundle} overlaps {path}"
            )


def _prepare_source_cache(frozen_cache: Path, root: Path, entries: dict) -> dict:
    # Verify frozen cache matches the sealed section11 entries before copying.
    frozen = _source_cache_snapshot(Path(frozen_cache))
    if frozen["entries"] != entries:
        missing = sorted(set(entries) - set(frozen["entries"]))
        extra = sorted(set(frozen["entries"]) - set(entries))
        mismatch = sorted(
            name
            for name in set(entries) & set(frozen["entries"])
            if entries[name] != frozen["entries"][name]
        )
        raise SystemExit(
            "frozen source cache differs from plan entries: "
            f"missing={missing[:5]} extra={extra[:5]} mismatch={mismatch[:5]}"
        )
    target = Path(root) / "source_cache"
    target.mkdir(parents=True, exist_ok=True)
    existing = _source_cache_snapshot(target)
    extra = sorted(set(existing["entries"]) - set(entries))
    if extra:
        raise SystemExit(f"target source cache has stray file(s): {extra[:5]}")
    for name, expected_sha in sorted(entries.items()):
        src = Path(frozen_cache) / name
        dst = target / name
        if dst.exists():
            if _sha256(dst) != expected_sha:
                raise SystemExit(
                    f"target source cache file mismatch: {name} "
                    f"{_sha256(dst)} != {expected_sha}"
                )
        else:
            shutil.copyfile(src, dst)
            dst.chmod(0o444)
    actual = _source_cache_snapshot(target)
    missing = sorted(set(entries) - set(actual["entries"]))
    extra = sorted(set(actual["entries"]) - set(entries))
    if missing or extra:
        raise SystemExit(
            f"source cache file set mismatch: missing={missing[:5]} extra={extra[:5]}"
        )
    for name, expected_sha in sorted(entries.items()):
        if actual["entries"].get(name) != expected_sha:
            raise SystemExit(
                f"source cache file {name} hash {actual['entries'].get(name)} != "
                f"frozen {expected_sha}"
            )
    pre = {
        "entries": actual["entries"],
        "digest": actual["digest"],
        "files": actual["files"],
    }
    _atomic_write_json(Path(root) / "source_cache_snapshot_pre.json", pre)
    return pre


def _verify_source_cache_ready(cache_dir: Path, entries: dict) -> None:
    snapshot = _source_cache_snapshot(Path(cache_dir))
    missing = sorted(set(entries) - set(snapshot["entries"]))
    extra = sorted(set(snapshot["entries"]) - set(entries))
    if missing:
        raise SystemExit(
            f"Refusing to run: missing cached source triple file(s) {missing[:5]}"
        )
    if extra:
        raise SystemExit(
            f"Refusing to run: stray/unexpected source cache file(s) {extra[:5]}"
        )
    for name, expected_sha in sorted(entries.items()):
        actual = snapshot["entries"].get(name)
        if actual != expected_sha:
            raise SystemExit(
                f"Refusing to run: source cache {name} sha256 {actual} != frozen {expected_sha}"
            )


def _verify_source_cache_snapshots(
    root: Path, expected_entries: dict | None = None, *, require: bool = False
) -> dict:
    root = Path(root)
    pre_path = root / "source_cache_snapshot_pre.json"
    post_path = root / "source_cache_snapshot_post.json"
    if not (pre_path.exists() and post_path.exists()):
        if require:
            raise SystemExit(
                "collect/check failed: missing source_cache_snapshot_pre/post.json"
            )
        return {"ok": not require, "files": 0,
                "detail": "snapshots absent (synthetic/clean-clone mode)"}
    pre = common.load_json(pre_path)
    post = common.load_json(post_path)
    same = (
        pre.get("entries") == post.get("entries")
        and pre.get("digest") == post.get("digest")
        and int(pre.get("files", -1)) == int(post.get("files", -2))
    )
    if not same:
        raise SystemExit(
            "collect/check failed: source cache snapshot pre/post differ "
            "(source cache changed during run)"
        )
    files = int(pre.get("files", 0))
    if require:
        if files != FROZEN_SOURCE_CACHE_FILES:
            raise SystemExit(
                f"collect/check failed: source cache snapshot files {files} != "
                f"{FROZEN_SOURCE_CACHE_FILES}"
            )
        if expected_entries is not None and pre.get("entries") != expected_entries:
            raise SystemExit(
                "collect/check failed: source cache snapshot entries differ from "
                "frozen section11 expected triples"
            )
        _verify_source_cache_ready(root / "source_cache", expected_entries or {})
    return {"ok": True, "files": files, "digest": pre.get("digest")}


def _verify_source_cache_post(root: Path, entries: dict, pre: dict) -> dict:
    cache_dir = Path(root) / "source_cache"
    _verify_source_cache_ready(cache_dir, entries)
    post = _source_cache_snapshot(cache_dir)
    if post["entries"] != pre["entries"] or post["digest"] != pre["digest"]:
        changed = sorted(
            name
            for name in set(post["entries"]) | set(pre["entries"])
            if post["entries"].get(name) != pre["entries"].get(name)
        )
        raise SystemExit(
            "Refusing to finish: source cache changed during the run: "
            + ", ".join(changed[:8])
        )
    payload = {
        "entries": post["entries"],
        "digest": post["digest"],
        "files": post["files"],
    }
    _atomic_write_json(Path(root) / "source_cache_snapshot_post.json", payload)
    return payload


def _load_source_ref(cache_dir: Path, origin: str, source_seed: int):
    stem = f"source__{origin}__nuts__seed{source_seed}".replace("/", "_")
    pkl_path = Path(cache_dir) / f"{stem}.pkl"
    json_path = Path(cache_dir) / f"{stem}.json"
    fit_info_path = Path(cache_dir) / f"{stem}.fit_info.json"
    if not (pkl_path.exists() and json_path.exists()):
        raise SystemExit(
            f"Refusing to run: missing cached source triple for {origin} ({stem})"
        )
    if not fit_info_path.exists():
        raise SystemExit(
            f"Refusing to run: missing cached source fit_info for {origin} ({stem})"
        )
    with open(pkl_path, "rb") as fh:
        trace = pickle.load(fh)
    fit_info = common.load_json(fit_info_path)
    return runner.SourceRef(
        trace=trace,
        t_scale_params=runner._load_t_scale(json_path.read_text()),
        fit_info=fit_info,
    )


def _validate_cell(
    root: Path,
    cell: dict,
    *,
    comparator_sha: str | None = None,
    design_sha: str | None = None,
) -> dict:
    paths = cell_paths(root, cell["tag"])
    for key in ("manifest", "units", "forecasts"):
        if not paths[key].exists():
            raise SystemExit(
                f"cell {cell['tag']} incomplete: missing {paths[key].name}"
            )
    manifest = common.load_json(paths["manifest"])
    if manifest.get("stage") != STAGE:
        raise SystemExit(
            f"cell {cell['tag']} manifest stage {manifest.get('stage')!r} != {STAGE!r}"
        )
    if manifest.get("study") != STUDY:
        raise SystemExit(
            f"cell {cell['tag']} manifest study {manifest.get('study')!r} != {STUDY!r}"
        )
    if manifest.get("origin") != cell["origin"]:
        raise SystemExit(
            f"cell {cell['tag']} manifest origin {manifest.get('origin')!r} != "
            f"{cell['origin']!r}"
        )
    if manifest.get("config") != cell["config"]:
        raise SystemExit(
            f"cell {cell['tag']} manifest config {manifest.get('config')!r} != "
            f"{cell['config']!r}"
        )
    if int(manifest.get("seed", -1)) != int(cell["seed"]):
        raise SystemExit(
            f"cell {cell['tag']} manifest seed {manifest.get('seed')!r} != {cell['seed']}"
        )
    if manifest.get("artifact_schema") != "vangja-fixed-case-studies-1.1":
        raise SystemExit(
            f"cell {cell['tag']} artifact_schema {manifest.get('artifact_schema')!r} "
            "!= 'vangja-fixed-case-studies-1.1'"
        )
    if "uncertainty" in manifest:
        raise SystemExit(
            f"cell {cell['tag']} has an uncertainty block (save_uncertainty must be False)"
        )
    extra = manifest.get("extra") or {}
    if extra.get("transform") != TRANSFORM_NAME:
        raise SystemExit(
            f"cell {cell['tag']} stale/forbidden transform label {extra.get('transform')!r} "
            f"!= {TRANSFORM_NAME!r}"
        )
    if str(extra.get("transform_version")) != TRANSFORM_VERSION:
        raise SystemExit(
            f"cell {cell['tag']} transform version {extra.get('transform_version')!r} "
            f"!= {TRANSFORM_VERSION!r}"
        )
    if extra.get("tag") != cell["tag"]:
        raise SystemExit(
            f"cell {cell['tag']} stale/forbidden tag label {extra.get('tag')!r} "
            f"!= {cell['tag']!r}"
        )
    if extra.get("source_stem") != cell["source_stem"]:
        raise SystemExit(
            f"cell {cell['tag']} source_stem {extra.get('source_stem')!r} != "
            f"{cell['source_stem']!r}"
        )
    if int(extra.get("source_seed", -1)) != int(cell["source_seed"]):
        raise SystemExit(
            f"cell {cell['tag']} source_seed {extra.get('source_seed')!r} != "
            f"{cell['source_seed']}"
        )
    for digest_key in (
        "source_pkl_sha256",
        "source_t_scale_sha256",
        "source_fit_info_sha256",
    ):
        if digest_key in cell and extra.get(digest_key) != cell[digest_key]:
            raise SystemExit(
                f"cell {cell['tag']} {digest_key} mismatch: "
                f"{extra.get(digest_key)!r} != {cell[digest_key]!r}"
            )
    if extra.get("design_sha256") != (design_sha or design_digest()):
        raise SystemExit(f"cell {cell['tag']} design_sha256 mismatch")
    if extra.get("scale_params", {}).get("scaler") != "maxabs":
        raise SystemExit(f"cell {cell['tag']} scaler != maxabs")
    if extra.get("scale_params", {}).get("scale_mode") != "complete":
        raise SystemExit(f"cell {cell['tag']} scale_mode != complete")
    if extra.get("horizon_days") != 365:
        raise SystemExit(f"cell {cell['tag']} horizon_days != 365")
    if extra.get("save_uncertainty") is not False:
        raise SystemExit(f"cell {cell['tag']} save_uncertainty != False")
    if extra.get("comparator_units_sha256") != comparator_sha and comparator_sha is not None:
        raise SystemExit(
            f"cell {cell['tag']} comparator_units_sha256 mismatch"
        )
    tstats = extra.get("transform_stats") or {}
    if tstats.get("transform") != TRANSFORM_NAME:
        raise SystemExit(f"cell {cell['tag']} transform_stats transform mismatch")
    if float(tstats.get("target_maxabs", 0.0)) <= 0.0:
        raise SystemExit(f"cell {cell['tag']} transform_stats target_maxabs <= 0")
    if tstats.get("flat_series"):
        raise SystemExit(
            f"cell {cell['tag']} flat series present: {tstats.get('flat_series')}"
        )
    header, unit_rows = _read_csv_table(paths["units"])
    if header != [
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
    ]:
        raise SystemExit(f"cell {cell['tag']} unexpected units.csv header {header}")
    if len(unit_rows) != int(manifest.get("n_units", -1)):
        raise SystemExit(
            f"cell {cell['tag']} units rows {len(unit_rows)} != manifest n_units "
            f"{manifest.get('n_units')}"
        )
    if len({r["series"] for r in unit_rows}) != len(unit_rows):
        raise SystemExit(f"cell {cell['tag']} duplicate series rows")
    for row in unit_rows:
        if row["stage"] != STAGE:
            raise SystemExit(
                f"cell {cell['tag']} units row stage {row['stage']!r} != {STAGE!r}"
            )
        if row["origin"] != cell["origin"] or row["config"] != cell["config"]:
            raise SystemExit(f"cell {cell['tag']} units row origin/config mismatch")
        if int(row["seed"]) != int(cell["seed"]):
            raise SystemExit(f"cell {cell['tag']} units row seed mismatch")
    unit_df = pd.read_csv(paths["units"])
    agg = common.aggregate_rel_mae(unit_df)
    n_excluded = int(agg["n_excluded"])
    if int(manifest.get("aggregate", {}).get("n_excluded", n_excluded)) != n_excluded:
        raise SystemExit(f"cell {cell['tag']} manifest aggregate n_excluded mismatch")
    forecast_header, _ = _read_csv_table(paths["forecasts"])
    if "ds" not in forecast_header or not any(
        col.startswith("yhat_") for col in forecast_header
    ):
        raise SystemExit(f"cell {cell['tag']} forecasts header lacks ds/yhat columns")
    return {
        "tag": cell["tag"],
        "origin": cell["origin"],
        "config": cell["config"],
        "seed": int(cell["seed"]),
        "source_seed": int(cell["source_seed"]),
        "transform": TRANSFORM_NAME,
        "units": paths["units"],
        "manifest": paths["manifest"],
        "forecasts": paths["forecasts"],
        "units_sha256": _sha256(paths["units"]),
        "manifest_sha256": _sha256(paths["manifest"]),
        "forecasts_sha256": _sha256(paths["forecasts"]),
        "n_units": len(unit_rows),
        "n_excluded": n_excluded,
        "n_failures": 0,
        "median_rel_mae": float(agg["median"]),
        "mean_rel_mae": float(agg["mean"]),
        "q1_rel_mae": float(agg["q1"]),
        "q3_rel_mae": float(agg["q3"]),
        "prop_below_1": float(agg["prop_below_1"]),
        "fit_run_commit": manifest.get("commit"),
        "transform_stats": tstats,
        "unit_df": unit_df,
    }


def _cell_complete(root: Path, cell: dict) -> bool:
    paths = cell_paths(root, cell["tag"])
    return all(paths[key].exists() for key in ("manifest", "units", "forecasts"))


def _run_one_cell(
    cell: dict,
    root: Path,
    *,
    design_sha: str,
    comparator_sha: str,
    progressbar: bool = False,
) -> dict:
    tag = cell["tag"]
    cfg = stock_config.CONFIGS[cell["config"]]
    universe = runner.get_universe_for_origin(cell["origin"], require_frozen=True)
    with offline_loader_guard() as yf:
        if yf is not None and not getattr(yf.download, "_vangja_offline_stub", False):
            raise SystemExit("Refusing to run: offline loader guard was not active")
        smp_train, _smp_test, stocks_train, stocks_test, availability = (
            runner.load_origin_data(
                cell["origin"],
                universe,
                negative_control=cfg.negative_control,
                max_stocks=None,
                seed=int(cell["seed"]),
                horizon_days=None,
            )
        )
    try:
        stocks_train, stocks_test, stats = compute_transform_stats(
            smp_train, stocks_train, stocks_test
        )
    except ValueError as err:
        raise SystemExit(
            f"transform gate failed for cell {tag}: {err}"
        ) from err
    if stats["flat_series"]:
        raise SystemExit(
            f"transform gate failed for cell {tag}: flat series {stats['flat_series'][:5]}"
        )
    _atomic_write_json(root / f"transform_params_{cell['origin']}.json", stats)
    source_model = _load_source_ref(
        root / "source_cache", cell["origin"], int(cell["source_seed"])
    )
    model = runner.fit_target(
        cfg,
        stocks_train,
        source_model,
        smp_train,
        seed=int(cell["seed"]),
        method="mapx",
        progressbar=progressbar,
    )
    yhat = model.predict(
        horizon=runner.forecast_horizon(
            cell["origin"], stock_config.HORIZON_DAYS, model
        )
    )
    unit_df = common.unit_metrics(
        model,
        stocks_test,
        yhat,
        origin=cell["origin"],
        config=cfg.name,
        stage=STAGE,
    )
    unit_df["seed"] = int(cell["seed"])
    scale_params = dict(model.y_scale_params)
    if abs(float(scale_params.get("y_max", 0.0)) - stats["target_maxabs"]) > (
        1e-6 * max(1.0, stats["target_maxabs"])
    ):
        raise SystemExit(
            f"cell {tag}: fitted y_scale_params y_max {scale_params.get('y_max')} "
            f"!= transform K {stats['target_maxabs']}"
        )
    extra = {
        "tag": tag,
        "design_sha256": design_sha,
        "transform": TRANSFORM_NAME,
        "transform_version": TRANSFORM_VERSION,
        "transform_stats": _transform_summary(stats),
        "scale_params": {
            "scaler": scale_params.get("scaler"),
            "scale_mode": "complete",
            "y_min": float(scale_params.get("y_min", 0.0)),
            "y_max": float(scale_params.get("y_max", 0.0)),
        },
        "availability": availability,
        "source_method": "nuts",
        "source_seed": int(cell["source_seed"]),
        "source_stem": cell["source_stem"],
        "source_pkl_sha256": cell["source_pkl_sha256"],
        "source_t_scale_sha256": cell["source_t_scale_sha256"],
        "source_fit_info_sha256": cell["source_fit_info_sha256"],
        "source_fit_info": getattr(source_model, "fit_info", {}),
        "comparator_units_sha256": comparator_sha,
        "context": stock_config.CONTEXT_TICKER,
        "horizon_days": stock_config.HORIZON_DAYS,
        "window_days": stock_config.TARGET_WINDOW_DAYS,
        "min_train_obs": stock_config.MIN_TRAIN_OBS,
        "save_uncertainty": False,
    }
    common.record_artifact(
        root,
        study=STUDY,
        stage=STAGE,
        origin=cell["origin"],
        config=cfg.name,
        model=model,
        unit_df=unit_df,
        future_df=yhat,
        tag_suffix=TAG_SUFFIX,
        uncertainty=None,
        extra=extra,
    )
    return _validate_cell(
        root, cell, comparator_sha=comparator_sha, design_sha=design_sha
    )


def run(
    results_root: Path | None = None,
    *,
    origins: list[str] | None = None,
    max_new_cells: int | None = None,
    progress_file: Path | None = None,
    progressbar: bool = False,
    frozen_source_cache_dir: Path | None = None,
    frozen_results_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    protocol_dir: Path | None = None,
    config_path: Path | None = None,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
) -> int:
    root = Path(results_root) if results_root is not None else _default_results_root()
    frozen_results = (
        Path(frozen_results_dir)
        if frozen_results_dir is not None
        else _default_frozen_results_dir()
    )
    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    cfg_path = Path(config_path) if config_path is not None else CONFIG_PATH
    design_sha = design_digest(design_path, design_sidecar)
    _verify_frozen_config(cfg_path)
    _verify_origins(proto)
    _verify_confirmation(conf)
    _verify_sealed_bundles()
    _verify_data_tree(DATA_DIR, _frozen_origins_list(proto), confirmation_dir=conf)
    cells_all = _expected_cells(proto)
    section11_manifest = common.load_json(SECTION11_DIR / "MANIFEST.json")
    source_files = {
        entry["stem"]: entry
        for entry in section11_manifest["inputs"]["source_cache"]["files"]
    }
    for cell in cells_all:
        entry = source_files[cell["source_stem"]]
        cell["source_pkl_sha256"] = entry["pkl_sha256"]
        cell["source_t_scale_sha256"] = entry["t_scale_sha256"]
        cell["source_fit_info_sha256"] = entry["fit_info_sha256"]
    units_info = _verify_frozen_units(conf, frozen_results, cells=cells_all)
    _refuse_frozen_results_root(root)
    root.mkdir(parents=True, exist_ok=True)
    selected_origins = list(origins) if origins else _frozen_origins_list(proto)
    unknown = sorted(set(selected_origins) - set(_frozen_origins_list(proto)))
    if unknown:
        raise SystemExit(f"Refusing to run: origins not in frozen origins: {unknown}")
    cells = [c for c in cells_all if c["origin"] in selected_origins]
    expected_cells = len(cells)
    entries = _source_cache_expected_entries(SECTION11_DIR)
    frozen_cache = (
        Path(frozen_source_cache_dir)
        if frozen_source_cache_dir is not None
        else _default_source_cache_dir()
    )
    _verify_source_cache(
        frozen_cache,
        sec_dir=SECTION11_DIR,
        conf_dir=conf,
        origins=_frozen_origins_list(proto),
    )
    pre_snapshot = _prepare_source_cache(frozen_cache, root, entries)
    _verify_source_cache_ready(root / "source_cache", entries)
    run_context = {
        "argv": list(sys.argv),
        "commit_sha": _commit_sha_or_unknown(),
        "stage": STAGE,
        "design_sha256": design_sha,
        "source_method": "nuts",
        "target_inference": "mapx",
        "transform": TRANSFORM_NAME,
        "transform_version": TRANSFORM_VERSION,
        "results_root": str(root),
        "selected_origins": selected_origins,
        "expected_cells": expected_cells,
        "command": CANONICAL_RUN_COMMAND,
        "env": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "JAX_PLATFORMS",
                "PYTHONUNBUFFERED",
                "XLA_FLAGS",
            )
            if os.environ.get(key) is not None
        },
    }
    _atomic_write_json(root / "run_context.json", run_context)
    if progress_file is not None:
        os.environ["VANGJA_PROGRESS_FILE"] = str(progress_file)
        os.environ["VANGJA_PROGRESS_TOTAL"] = str(expected_cells)
        common.progress_start(STAGE, expected_cells)
    completed_before = sum(1 for c in cells if _cell_complete(root, c))
    print(
        f"[scaling_sensitivity] run dir {root} | {expected_cells} cells selected "
        f"({len(set(selected_origins))} origins x {EXPECTED_CONFIGS} configs) | "
        f"{completed_before} already complete",
        flush=True,
    )
    new_cells = 0
    failed = 0
    _STOP_REQUESTED["value"] = False
    try:
        signal.signal(signal.SIGUSR1, _on_sigusr1)
    except (ValueError, NameError):
        pass
    for cell in cells:
        tag = cell["tag"]
        comparator_sha = units_info["entries"][
            f"{cell['config']}__{cell['origin']}__seed{cell['seed']}"
        ]
        if _cell_complete(root, cell):
            _validate_cell(
                root,
                cell,
                comparator_sha=comparator_sha,
                design_sha=design_sha,
            )
            common.progress_tick(tag, cached=True)
            continue
        if max_new_cells is not None and new_cells >= max_new_cells:
            break
        _verify_source_cache_ready(root / "source_cache", entries)
        started = time.time()
        try:
            loaded = _run_one_cell(
                cell,
                root,
                design_sha=design_sha,
                comparator_sha=comparator_sha,
                progressbar=progressbar,
            )
        except Exception as err:  # failed fit -> recorded, run stops
            failed += 1
            common.progress_tick(tag, last_error=type(err).__name__)
            common.record_failure(
                root,
                study=STUDY,
                stage=STAGE,
                origin=cell["origin"],
                config=cell["config"],
                seed=int(cell["seed"]),
                error=err,
                traceback_text=traceback.format_exc(),
            )
            if progress_file is not None:
                common.progress_finish("failed", failed_cell=tag)
            print(
                f"[scaling_sensitivity] FAILED {cell['config']} :: {cell['origin']} :: "
                f"seed {cell['seed']}: {type(err).__name__}: {err}",
                flush=True,
            )
            raise SystemExit(
                f"Refusing to continue: cell {tag} failed "
                f"({type(err).__name__}: {err}); predeclared stop rule"
            ) from err
        finally:
            common.release_fit_memory()
        new_cells += 1
        common.progress_tick(tag)
        print(
            f"[scaling_sensitivity] {cell['config']} :: {cell['origin']} :: "
            f"seed {cell['seed']} :: {time.time() - started:.1f}s :: "
            f"n_units={loaded['n_units']} excluded={loaded['n_excluded']}",
            flush=True,
        )
        if _STOP_REQUESTED["value"]:
            _verify_source_cache_post(root, entries, pre_snapshot)
            if progress_file is not None:
                common.progress_finish("interrupted", exit_code=99)
            print("[scaling_sensitivity] interrupted after a checkpointed cell", flush=True)
            return 99
    _verify_source_cache_post(root, entries, pre_snapshot)
    if max_new_cells is not None and new_cells >= max_new_cells:
        if progress_file is not None:
            common.progress_finish("finished", stopped_after_max_new_cells=True)
        print(
            f"[scaling_sensitivity] stopped after {new_cells} new cell(s) "
            "(--max-new-cells); checkpointed cells are reused by --resume",
            flush=True,
        )
        return 0
    missing = [
        cell["tag"] for cell in cells if not _cell_complete(root, cell)
    ]
    if missing:
        if progress_file is not None:
            common.progress_finish("failed", missing=len(missing))
        print(
            f"[scaling_sensitivity] {len(missing)} cell(s) not complete: {missing[:5]}",
            flush=True,
        )
        return 1
    if progress_file is not None:
        common.progress_finish("finished")
    print(
        f"[scaling_sensitivity] all {expected_cells} selected cells complete "
        f"({new_cells} fit in this invocation, {failed} failed, "
        f"{expected_cells - new_cells} cached/skipped)",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Tables / summaries
# ---------------------------------------------------------------------------


def scope_decisions_rows() -> list[dict]:
    return [
        {
            "item": "scaling_transform",
            "status": "run",
            "citations": (
                "Vangja-project/REVIEW/PLAN.md:350-355; "
                "fixed_case_studies/stocks/runner.py:110-138,191-234,271-298; "
                "fixed_case_studies/scaling_sensitivity/DESIGN.md"
            ),
            "reason": (
                "P2-4 core deliverable: one pre-registered alternative scaling "
                "transform (moment_maxabs_aligned) run descriptively on the "
                "frozen 24-origin x 4-config stocks confirmation panel."
            ),
            "evidence": "fixed_case_studies/scaling_sensitivity/cells.csv (96 alternative cells)",
        },
        {
            "item": "returns_based_subset",
            "status": "deferred",
            "citations": (
                "Vangja-project/REVIEW/PLAN.md:350-355 ('optional returns-based subset'); "
                "Vangja-project/REVIEW/PROTOCOL.md:55-66 (quote :56-57: switching fully "
                "to returns is a different study and is not required)"
            ),
            "reason": (
                "Optional in PLAN and PROTOCOL section 2.3 declares a returns switch a "
                "different study; no bounded returns secondary run is pre-registered or "
                "fitted in this single-experiment task."
            ),
            "evidence": "no returns-transformed cell in cells.csv (price-level transform only)",
        },
        {
            "item": "leave_one_stock_out_indices",
            "status": "infeasible",
            "citations": (
                "Vangja-project/REVIEW/PROTOCOL.md:68-75 (leave-one-stock-out only if "
                "reliable historical weights and constituent data are available); "
                "fixed_case_studies/README.md:191-245 (section 3.6); "
                "fixed_case_studies/stocks/config.py:41-45 (HIGH_WEIGHT_STOCKS); "
                "fixed_case_studies/stocks/provenance/availability_48.csv"
            ),
            "reason": (
                "No point-in-time weights/constituents dataset exists in the repository; "
                "only frozen membership/availability and an explicitly approximate, "
                "not-point-in-time 12-stock high-weight proxy. No weights or indices "
                "are fabricated."
            ),
            "evidence": (
                "universe files + availability_48.csv only; no leave-one-stock-out "
                "index computed"
            ),
        },
    ]


def _aggregate_fields(unit_df: pd.DataFrame) -> dict:
    agg = common.aggregate_rel_mae(unit_df)
    return {
        "n_units": int(agg["n_units"]),
        "n_excluded": int(agg["n_excluded"]),
        "median": agg["median"],
        "mean": agg["mean"],
        "q1": agg["q1"],
        "q3": agg["q3"],
        "prop_below_1": agg["prop_below_1"],
    }


def _paired_row(
    scope: str,
    config: str,
    frozen_df: pd.DataFrame,
    alt_df: pd.DataFrame,
) -> dict:
    key_cols = ["config", "origin", "series"]
    f = frozen_df.copy()
    a = alt_df.copy()
    f["rel_mae"] = pd.to_numeric(f["rel_mae"], errors="coerce")
    a["rel_mae"] = pd.to_numeric(a["rel_mae"], errors="coerce")
    f["excluded"] = f["excluded"].astype(str).str.lower() == "true"
    a["excluded"] = a["excluded"].astype(str).str.lower() == "true"
    merged = f[key_cols + ["rel_mae", "excluded"]].merge(
        a[key_cols + ["rel_mae", "excluded"]],
        on=key_cols,
        how="outer",
        suffixes=("_frozen", "_alt"),
        indicator=True,
    )
    n_units_frozen = len(f)
    n_units_alt = len(a)
    n_excluded_frozen = int(f["excluded"].sum())
    n_excluded_alt = int(a["excluded"].sum())
    only_frozen = int((merged["_merge"] == "left_only").sum())
    only_alt = int((merged["_merge"] == "right_only").sum())
    both = merged[merged["_merge"] == "both"].copy()
    both["paired"] = (
        (~both["excluded_frozen"])
        & (~both["excluded_alt"])
        & both["rel_mae_frozen"].notna()
        & both["rel_mae_alt"].notna()
        & np.isfinite(both["rel_mae_frozen"].to_numpy(dtype=float))
        & np.isfinite(both["rel_mae_alt"].to_numpy(dtype=float))
    )
    paired = both[both["paired"]].copy()
    n_paired = len(paired)
    if n_paired == 0:
        raise SystemExit(f"no paired units for scope {scope} config {config}")
    paired["diff"] = paired["rel_mae_alt"] - paired["rel_mae_frozen"]
    frozen_stats = _aggregate_fields(
        pd.DataFrame(
            {"rel_mae": paired["rel_mae_frozen"], "excluded": False}
        )
    )
    alt_stats = _aggregate_fields(
        pd.DataFrame(
            {"rel_mae": paired["rel_mae_alt"], "excluded": False}
        )
    )
    diff = paired["diff"].to_numpy(dtype=float)
    med_diff = float(np.median(diff))
    alt_med = float(alt_stats["median"])
    frozen_med = float(frozen_stats["median"])
    sign_paired = 0 if med_diff == 0 else (1 if med_diff > 0 else -1)
    delta_med = alt_med - frozen_med
    sign_delta = 0 if delta_med == 0 else (1 if delta_med > 0 else -1)
    n_unpaired_frozen = n_units_frozen - n_paired
    n_unpaired_alt = n_units_alt - n_paired
    n_unexplained = only_frozen + only_alt
    return {
        "scope": scope,
        "config": config,
        "n_units_frozen": n_units_frozen,
        "n_units_alternative": n_units_alt,
        "n_paired_units": n_paired,
        "n_excluded_frozen": n_excluded_frozen,
        "n_excluded_alternative": n_excluded_alt,
        "n_only_frozen": only_frozen,
        "n_only_alternative": only_alt,
        "n_unpaired_frozen": n_unpaired_frozen,
        "n_unpaired_alternative": n_unpaired_alt,
        "n_unexplained_unpaired": n_unexplained,
        "frozen_median": frozen_med,
        "frozen_mean": float(frozen_stats["mean"]),
        "frozen_q1": float(frozen_stats["q1"]),
        "frozen_q3": float(frozen_stats["q3"]),
        "frozen_prop_below_1": float(frozen_stats["prop_below_1"]),
        "alt_median": alt_med,
        "alt_mean": float(alt_stats["mean"]),
        "alt_q1": float(alt_stats["q1"]),
        "alt_q3": float(alt_stats["q3"]),
        "alt_prop_below_1": float(alt_stats["prop_below_1"]),
        "median_paired_diff": med_diff,
        "mean_paired_diff": float(np.mean(diff)),
        "q1_paired_diff": float(np.quantile(diff, 0.25)),
        "q3_paired_diff": float(np.quantile(diff, 0.75)),
        "prop_paired_diff_lt_0": float((diff < 0).mean()),
        "sign_agreement": bool(sign_paired == sign_delta),
    }


def _per_origin_row(origin: str, frozen_df: pd.DataFrame, alt_df: pd.DataFrame) -> dict:
    row = _paired_row(f"origin:{origin}", "all", frozen_df, alt_df)
    return {
        "origin": origin,
        "n_paired_units": row["n_paired_units"],
        "frozen_median": row["frozen_median"],
        "alt_median": row["alt_median"],
        "median_paired_diff": row["median_paired_diff"],
        "mean_paired_diff": row["mean_paired_diff"],
        "prop_paired_diff_lt_0": row["prop_paired_diff_lt_0"],
        "sign_agreement": row["sign_agreement"],
    }


def _failures_rows(root: Path) -> list[dict]:
    path = Path(root) / "failures.csv"
    if not path.exists():
        return []
    return _read_csv_rows(path)


def _build_bundle_tables(
    root: Path,
    cells: list[dict],
    *,
    confirmation_dir: Path,
    frozen_results_dir: Path,
    verify_source_cache_snapshots: bool = False,
) -> dict:
    root = Path(root)
    conf = Path(confirmation_dir)
    frozen_root = Path(frozen_results_dir)
    units_info = _verify_frozen_units(conf, frozen_root, cells=cells)
    expected_entries = (
        _source_cache_expected_entries(SECTION11_DIR)
        if verify_source_cache_snapshots
        else None
    )
    snapshot_info = _verify_source_cache_snapshots(
        root, expected_entries, require=verify_source_cache_snapshots
    )
    failures = _failures_rows(root)
    if failures:
        raise SystemExit(
            "collect refused: frozen/alternative failures present: "
            + "; ".join(
                f"{r.get('origin')}/{r.get('config')}: {r.get('error')}"
                for r in failures[:5]
            )
        )
    observed = []
    missing = []
    for cell in cells:
        if not _cell_complete(root, cell):
            missing.append(cell["tag"])
            continue
        comp_tag = (
            f"{cell['config']}__{cell['origin']}__seed{cell['seed']}"
        )
        loaded = _validate_cell(
            root,
            cell,
            comparator_sha=units_info["entries"][comp_tag],
            design_sha=design_digest(),
        )
        loaded["comparator_units_sha256"] = units_info["entries"][comp_tag]
        observed.append(loaded)
    if missing:
        raise SystemExit(
            f"collect refused: observed_cells={len(observed)} < {EXPECTED_CELLS}; "
            f"missing {missing[:5]}"
        )
    if len(observed) != EXPECTED_CELLS:
        raise SystemExit(
            f"collect refused: observed_cells {len(observed)} != {EXPECTED_CELLS}"
        )
    by_cell = {(c["config"], c["origin"], int(c["seed"])): c for c in observed}
    fit_commits = {str(c["fit_run_commit"]) for c in observed}
    if len(fit_commits) != 1 or "None" in fit_commits:
        raise SystemExit(
            f"collect failed: expected one fit-run commit, got {sorted(fit_commits)}"
        )
    fit_run_commit = next(iter(fit_commits))
    cells_rows = []
    payload_digests = {}
    alt_frames = []
    frozen_frames = []
    for cell in cells:
        loaded = by_cell[(cell["config"], cell["origin"], int(cell["seed"]))]
        comp_tag = f"{cell['config']}__{cell['origin']}__seed{cell['seed']}"
        frozen_path = frozen_root / f"units_{comp_tag}.csv"
        frozen_df = pd.read_csv(frozen_path)
        frozen_df["excluded"] = (
            frozen_df["excluded"].astype(str).str.lower() == "true"
        )
        if len(frozen_df) != loaded["n_units"]:
            raise SystemExit(
                f"cell {loaded['tag']}: alternative n_units {loaded['n_units']} != "
                f"frozen comparator n_units {len(frozen_df)}"
            )
        alt_frames.append(loaded["unit_df"].assign(_origin=cell["origin"]))
        frozen_frames.append(frozen_df.assign(_origin=cell["origin"]))
        cells_rows.append(
            {
                "origin": cell["origin"],
                "config": cell["config"],
                "seed": int(cell["seed"]),
                "source_seed": int(cell["source_seed"]),
                "transform": TRANSFORM_NAME,
                "tag": loaded["tag"],
                "n_units": int(loaded["n_units"]),
                "n_excluded": int(loaded["n_excluded"]),
                "n_failures": 0,
                "median_rel_mae": float(loaded["median_rel_mae"]),
                "units_sha256": loaded["units_sha256"],
                "manifest_sha256": loaded["manifest_sha256"],
                "forecasts_sha256": loaded["forecasts_sha256"],
                "comparator_units_sha256": loaded["comparator_units_sha256"],
                "fit_run_commit": fit_run_commit,
            }
        )
        payload_digests[loaded["tag"]] = {
            "origin": cell["origin"],
            "config": cell["config"],
            "seed": int(cell["seed"]),
            "units_sha256": loaded["units_sha256"],
            "manifest_sha256": loaded["manifest_sha256"],
            "forecasts_sha256": loaded["forecasts_sha256"],
            "comparator_units_sha256": loaded["comparator_units_sha256"],
            "transform_params_sha256": loaded["transform_stats"].get(
                "series_params_sha256"
            ),
        }
    alt_all = pd.concat(alt_frames, ignore_index=True)
    frozen_all = pd.concat(frozen_frames, ignore_index=True)
    alt_all["config"] = alt_all["config"].astype(str)
    frozen_all["config"] = frozen_all["config"].astype(str)
    arm_rows = []
    for arm_name, transform_label, frame in (
        ("moment_maxabs_aligned", TRANSFORM_NAME, alt_all),
        ("frozen_confirmation", "frozen_confirmation", frozen_all),
    ):
        for scope in ("pooled",) + tuple(CONFIRMATION_CONFIGS):
            subset = frame if scope == "pooled" else frame[frame["config"] == scope]
            agg = _aggregate_fields(subset)
            arm_rows.append(
                {
                    "arm": arm_name,
                    "transform": transform_label,
                    "scope": scope,
                    "config": "all" if scope == "pooled" else scope,
                    "n_cells": EXPECTED_CELLS
                    if scope == "pooled"
                    else EXPECTED_CELLS // EXPECTED_CONFIGS,
                    "n_units": agg["n_units"],
                    "n_excluded": agg["n_excluded"],
                    "n_failures": 0,
                    "median": agg["median"],
                    "mean": agg["mean"],
                    "q1": agg["q1"],
                    "q3": agg["q3"],
                    "prop_below_1": agg["prop_below_1"],
                }
            )
    paired_rows = [
        _paired_row("pooled", "all", frozen_all, alt_all)
    ] + [
        _paired_row(config, config, frozen_all[frozen_all["config"] == config],
                    alt_all[alt_all["config"] == config])
        for config in CONFIRMATION_CONFIGS
    ]
    per_origin_rows = [
        _per_origin_row(origin, frozen_all[frozen_all["origin"] == origin],
                        alt_all[alt_all["origin"] == origin])
        for origin in _frozen_origins_list()
    ]
    paired_summary_json = {
        "schema": "vangja-scaling-sensitivity-paired-summary-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "transform": TRANSFORM_NAME,
        "transform_version": TRANSFORM_VERSION,
        "unit": "series x origin x config",
        "difference_definition": (
            "rel_mae(moment_maxabs_aligned) - rel_mae(frozen_confirmation); "
            "positive means the alternative transform has higher Relative MAE "
            "(worse) than the frozen transform on that unit"
        ),
        "primary_row": "pooled",
        "arm_stats_basis": (
            "frozen/alternative arm fields in paired rows are on the paired "
            "(retained in both arms) set; arm_summary.csv separately reports "
            "each arm's own retained set"
        ),
        "descriptive_only": True,
        "no_inference": True,
        "dependence_caveat": (
            "96 cells / ~45,684 units are dependent (repeated target series, "
            "24 overlapping 365-day origins, four configs sharing one cached "
            "^GSPC NUTS source per origin); descriptive only, no significance "
            "test, CI, bootstrap, p-value or multiplicity claim"
        ),
        "rows": paired_rows,
        "non_claims": list(NON_CLAIMS),
    }
    pooled = paired_rows[0]
    excluded_frozen = int(frozen_all["excluded"].sum())
    excluded_alt = int(alt_all["excluded"].sum())
    accounting_rows = [
        {
            "item": "planned_cells",
            "count": EXPECTED_CELLS,
            "expected": EXPECTED_CELLS,
            "status": "ok",
            "detail": "24 frozen origins x 4 frozen CONFIRMATION_CONFIGS",
        },
        {
            "item": "observed_cells",
            "count": len(observed),
            "expected": EXPECTED_CELLS,
            "status": "ok" if len(observed) == EXPECTED_CELLS else "fail",
            "detail": "alternative cells with validated manifest+units+forecasts",
        },
        {
            "item": "failed_cells",
            "count": len(failures),
            "expected": 0,
            "status": "ok" if not failures else "fail",
            "detail": "failures.csv rows in results tree",
        },
        {
            "item": "hidden_failures",
            "count": 0,
            "expected": 0,
            "status": "ok",
            "detail": "no observed cell is failed and omitted from the bundle",
        },
        {
            "item": "frozen_units_verified",
            "count": int(units_info["verified"]),
            "expected": EXPECTED_CELLS,
            "status": "ok"
            if int(units_info["verified"]) == EXPECTED_CELLS
            else "fail",
            "detail": "sha256 verified against frozen confirmation/cells.csv",
        },
        {
            "item": "alternative_total_units",
            "count": len(alt_all),
            "expected": len(frozen_all),
            "status": "ok" if len(alt_all) == len(frozen_all) else "fail",
            "detail": "sum of per-cell unit rows",
        },
        {
            "item": "frozen_total_units",
            "count": len(frozen_all),
            "expected": len(frozen_all),
            "status": "ok",
            "detail": "sum of per-cell frozen comparator unit rows",
        },
        {
            "item": "paired_units",
            "count": int(pooled["n_paired_units"]),
            "expected": int(pooled["n_paired_units"]),
            "status": "ok",
            "detail": "present in both arms, finite non-excluded rel_mae",
        },
        {
            "item": "excluded_units_frozen",
            "count": excluded_frozen,
            "expected": excluded_frozen,
            "status": "ok",
            "detail": "scaled persistence MAE < REL_MAE_EPSILON in frozen arm",
        },
        {
            "item": "excluded_units_alternative",
            "count": excluded_alt,
            "expected": excluded_alt,
            "status": "ok",
            "detail": "scaled persistence MAE < REL_MAE_EPSILON in alternative arm",
        },
        {
            "item": "unpaired_units_frozen",
            "count": int(pooled["n_unpaired_frozen"]),
            "expected": int(pooled["n_unpaired_frozen"]),
            "status": "ok",
            "detail": "frozen units not paired (excluded or absent in alternative)",
        },
        {
            "item": "unpaired_units_alternative",
            "count": int(pooled["n_unpaired_alternative"]),
            "expected": int(pooled["n_unpaired_alternative"]),
            "status": "ok",
            "detail": "alternative units not paired (excluded or absent in frozen)",
        },
        {
            "item": "only_frozen_units",
            "count": int(pooled["n_only_frozen"]),
            "expected": 0,
            "status": "ok" if pooled["n_only_frozen"] == 0 else "fail",
            "detail": "frozen units absent from alternative (must be 0)",
        },
        {
            "item": "only_alternative_units",
            "count": int(pooled["n_only_alternative"]),
            "expected": 0,
            "status": "ok" if pooled["n_only_alternative"] == 0 else "fail",
            "detail": "alternative units absent from frozen (must be 0)",
        },
        {
            "item": "unexplained_unpaired",
            "count": int(pooled["n_unexplained_unpaired"]),
            "expected": 0,
            "status": "ok" if pooled["n_unexplained_unpaired"] == 0 else "fail",
            "detail": "only-arm units not explained by exclusion/failure accounting",
        },
        {
            "item": "source_cache_files",
            "count": FROZEN_SOURCE_CACHE_FILES,
            "expected": FROZEN_SOURCE_CACHE_FILES,
            "status": "ok",
            "detail": "72 cached ^GSPC NUTS triple files reused read-only",
        },
        {
            "item": "source_cache_pre_post_match",
            "count": 1 if snapshot_info.get("ok") else 0,
            "expected": 1,
            "status": "ok" if snapshot_info.get("ok") else "fail",
            "detail": (
                "source_cache snapshot pre/post byte-identical; no new source file"
                if snapshot_info.get("ok")
                else snapshot_info.get("detail", "snapshot mismatch")
            ),
        },
        {
            "item": "source_cache_fit_info_matches",
            "count": FROZEN_SOURCE_CACHE_TRIPLES,
            "expected": FROZEN_SOURCE_CACHE_TRIPLES,
            "status": "ok",
            "detail": "fit_info sha256 equals confirmation/MANIFEST source_fits 24/24",
        },
        {
            "item": "availability_missing_tickers",
            "count": EXPECTED_MISSING_TICKERS,
            "expected": EXPECTED_MISSING_TICKERS,
            "status": "ok",
            "detail": "frozen availability outcomes recorded, never dropped",
        },
    ]
    return {
        "cells": cells_rows,
        "arm_summary": arm_rows,
        "paired_summary_rows": paired_rows,
        "paired_summary": paired_summary_json,
        "per_origin_summary": per_origin_rows,
        "scope_decisions": scope_decisions_rows(),
        "accounting": accounting_rows,
        "failures": failures,
        "payload_digests": payload_digests,
        "fit_run_commit": fit_run_commit,
        "alt_all": alt_all,
        "frozen_all": frozen_all,
    }


# ---------------------------------------------------------------------------
# Input digests for the committed bundle
# ---------------------------------------------------------------------------


def _transform_params_from_results(root: Path) -> dict:
    root = Path(root)
    out = {}
    for origin in _frozen_origins_list():
        path = root / f"transform_params_{origin}.json"
        if not path.exists():
            raise SystemExit(
                f"collect/check failed: missing transform params for {origin}: {path}"
            )
        stats = common.load_json(path)
        out[origin] = {
            "context_mean": stats["context_mean"],
            "context_sd": stats["context_sd"],
            "context_maxabs": stats["context_maxabs"],
            "target_maxabs": stats["target_maxabs"],
            "prior_scale_ratio": stats["prior_scale_ratio"],
            "n_series": stats["n_series"],
            "flat_series": stats["flat_series"],
            "series_params_sha256": stats["series_params_sha256"],
        }
    return out


def _input_digests_for_bundle(
    *,
    verify_frozen: bool,
    config_path: Path | None = None,
    protocol_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    data_dir: Path | None = None,
    source_cache_dir: Path | None = None,
    frozen_results_dir: Path | None = None,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
    results_root: Path | None = None,
    cells: list[dict] | None = None,
    require_machine_local: bool = True,
) -> dict:
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    sec = Path(section11_dir) if section11_dir is not None else SECTION11_DIR
    cfg = Path(config_path) if config_path is not None else CONFIG_PATH
    cell_list = list(cells) if cells is not None else _expected_cells(proto)
    design_sha = design_digest(design_path, design_sidecar)
    origin_list = _frozen_origins_list(proto)
    out = {
        "design_sha256": design_sha,
        "design_sidecar_sha256": _sha256(design_sidecar or DESIGN_SIDECAR),
        "origins": {
            "path": _display_path(proto / "CONFIRMATION_ORIGINS.csv"),
            "sha256": _sha256(proto / "CONFIRMATION_ORIGINS.csv")
            if (proto / "CONFIRMATION_ORIGINS.csv").exists()
            else None,
            "rows": len(origin_list),
        },
        "stocks_config": {
            "path": _display_path(cfg),
            "sha256": _sha256(cfg) if cfg.exists() else None,
        },
        "confirmation": {},
        "section11": {},
        "sealed_bundles": {},
        "frozen_units": {},
        "transform_params": {},
        "machine_local_inputs_present": False,
    }
    if verify_frozen:
        out["stocks_config"]["sha256"] = _verify_frozen_config(cfg)
        out["origins"] = _verify_origins(proto)
        confirmation = _verify_confirmation(conf)
        sealed = _verify_sealed_bundles()
        out["confirmation"] = {
            "manifest_sha256": confirmation["manifest_sha256"],
            "cells_sha256": confirmation["cells_sha256"],
            "cells_rows": confirmation["cells_rows"],
            "aggregate_sha256": confirmation["aggregate_sha256"],
            "sums": confirmation["sums"],
        }
        out["section11"] = {
            "manifest_sha256": _sha256(sec / "MANIFEST.json"),
            "source_cache_entries_sha256": hashlib.sha256(
                json.dumps(
                    _source_cache_expected_entries(sec),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest(),
        }
        out["sealed_bundles"] = _sealed_record(sealed)
    else:
        conf_manifest = conf / "MANIFEST.json"
        cells_path = conf / "cells.csv"
        out["confirmation"] = {
            "manifest_sha256": _sha256(conf_manifest)
            if conf_manifest.exists()
            else None,
            "cells_sha256": _sha256(cells_path) if cells_path.exists() else None,
            "cells_rows": len(_read_csv_rows(cells_path))
            if cells_path.exists()
            else 0,
            "aggregate_sha256": None,
            "sums": {},
        }
        sec_manifest = sec / "MANIFEST.json"
        out["section11"] = {
            "manifest_sha256": _sha256(sec_manifest)
            if sec_manifest.exists()
            else None,
            "source_cache_entries_sha256": None,
        }
        out["sealed_bundles"] = {}
    # Frozen comparator units are always verified against confirmation/cells.csv
    # when the frozen tree is available (required for collect); check may pass
    # absent machine-local paths in a clean clone.
    frozen_dir = (
        Path(frozen_results_dir)
        if frozen_results_dir is not None
        else _default_frozen_results_dir()
    )
    if frozen_dir.is_dir() and (conf / "cells.csv").exists():
        units_info = _verify_frozen_units(conf, frozen_dir, cells=cell_list)
        out["frozen_units"] = {
            "verified": units_info["verified"],
            "entries": units_info["entries"],
        }
    elif verify_frozen and require_machine_local:
        raise SystemExit(f"frozen confirmation results tree missing: {frozen_dir}")
    else:
        out["frozen_units"] = {"verified": 0, "entries": {}}
    ddir = Path(data_dir) if data_dir is not None else DATA_DIR
    sdir = (
        Path(source_cache_dir)
        if source_cache_dir is not None
        else _default_source_cache_dir()
    )
    machine_present = bool(
        ddir.is_dir()
        and sdir.is_dir()
        and frozen_dir.is_dir()
        and (conf / "cells.csv").exists()
    )
    if verify_frozen and machine_present:
        data_tree = _verify_data_tree(ddir, origin_list, confirmation_dir=conf)
        source_cache = _verify_source_cache(
            sdir, sec_dir=sec, conf_dir=conf, origins=origin_list
        )
        out["data_tree"] = data_tree
        out["source_cache"] = {
            "path": source_cache["path"],
            "files": source_cache["files"],
            "triples": source_cache["triples"],
            "digest": source_cache["digest"],
            "fit_info_matches": source_cache["fit_info_matches"],
            "pkl_bytes_matched": source_cache["pkl_bytes_matched"],
        }
        out["machine_local_inputs_present"] = True
    elif verify_frozen:
        if require_machine_local:
            missing = [
                str(p)
                for p in (ddir, sdir, frozen_dir)
                if not p.is_dir()
            ]
            raise SystemExit(
                "frozen machine-local input tree missing: "
                + (", ".join(missing) if missing else str(conf / "cells.csv"))
            )
        out["data_tree"] = None
        out["source_cache"] = None
        out["frozen_units"] = {"verified": 0, "entries": {}}
        out["machine_local_inputs_present"] = False
    else:
        out["data_tree"] = (
            _data_tree_digest(ddir) if ddir.is_dir() else None
        )
        out["source_cache"] = (
            {
                "path": _display_path(sdir),
                "files": _source_cache_snapshot(sdir)["files"],
                "digest": _source_cache_snapshot(sdir)["digest"],
                "triples": FROZEN_SOURCE_CACHE_TRIPLES,
            }
            if sdir.is_dir()
            else None
        )
        out["machine_local_inputs_present"] = bool(ddir.is_dir() and sdir.is_dir())
    if results_root is not None and Path(results_root).is_dir():
        try:
            out["transform_params"] = _transform_params_from_results(results_root)
        except SystemExit:
            if verify_frozen and require_machine_local:
                raise
    elif verify_frozen and require_machine_local and results_root is not None:
        raise SystemExit(
            f"results tree missing for transform params: {results_root}"
        )
    return out


# ---------------------------------------------------------------------------
# Collect
# ---------------------------------------------------------------------------


def _readme_text(manifest: dict, tables: dict, manifest_sha: str) -> str:
    cells_rows = tables["cells"]
    paired = {r["scope"]: r for r in tables["paired_summary_rows"]}
    pooled = paired["pooled"]
    arms = {
        (r["arm"], r["scope"]): r for r in tables["arm_summary"]
    }
    alt_pooled = arms[("moment_maxabs_aligned", "pooled")]
    frozen_pooled = arms[("frozen_confirmation", "pooled")]
    transform_params = manifest.get("inputs", {}).get("transform_params", {})
    ratios = [
        v["prior_scale_ratio"] for v in transform_params.values()
        if v.get("prior_scale_ratio") is not None
    ]
    ratio_text = (
        f"range {min(ratios):.6f}-{max(ratios):.6f}"
        if ratios
        else "not available"
    )
    lines = [
        "# Scaling-transform sensitivity — thin committed bundle (T-039 / PLAN P2-4)",
        "",
        f"- **Task:** T-039 (P2-4 broader sensitivities), base `{manifest['base_sha']}`, branch `{manifest['branch']}`.",
        f"- **Bundle MANIFEST.json sha256:** `{manifest_sha}`",
        f"- **Fit-run commit:** `{manifest['fit_run_commit']}` (bundle collect-time code head `{manifest['code_head_sha']}`).",
        f"- **Design:** `fixed_case_studies/scaling_sensitivity/DESIGN.md` sha256 `{manifest['design_sha256']}` (sidecar `DESIGN.sha256`).",
        f"- **Transform:** one pre-registered alternative arm `{TRANSFORM_NAME}` (version {TRANSFORM_VERSION}) on the frozen 24-origin x 4-config confirmation panel (96 MAP target cells); frozen loader/configs/seeds/origins/horizon/window/min-obs/metric/exclusions and cached ^GSPC NUTS sources reused read-only; no source or confirmation-cell refit.",
        "- **Comparator:** the 96 frozen confirmation `units_*.csv` read-only from the T-021 tree, cell-by-cell sha256 verified against `confirmation/cells.csv` (96/96).",
        f"- **Transform normalization:** training-only `u_i = M_S + D_S*(y_i - mu_i)/sigma_i`; `scaler=maxabs, scale_mode=complete`; target normalized `u_i/K` vs source `S/B_S`; per-origin prior-scale factor `B_S/K` {ratio_text} (recorded, not corrected).",
        "",
        "## Descriptive results (no inferential claim)",
        "",
        "All numbers below are from this bundle's committed tables at the MANIFEST sha above.",
        "",
        "| arm | scope | n_cells | n_units | n_excluded | n_failures | median | mean | Q1 | Q3 | prop_below_1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name in ("frozen_confirmation", "moment_maxabs_aligned"):
        for scope in ("pooled",) + tuple(CONFIRMATION_CONFIGS):
            r = arms[(arm_name, scope)]
            lines.append(
                f"| {r['arm']} | {r['scope']} | {r['n_cells']} | {r['n_units']} | "
                f"{r['n_excluded']} | {r['n_failures']} | {float(r['median']):.6f} | "
                f"{float(r['mean']):.6f} | {float(r['q1']):.6f} | {float(r['q3']):.6f} | "
                f"{float(r['prop_below_1']):.6f} |"
            )
    lines += [
        "",
        "**Primary descriptive summary (`paired_summary.csv`, `scope=pooled`, `paired_summary.json`):**",
        f"- n_paired_units: {pooled['n_paired_units']}; excluded frozen/alternative: {pooled['n_excluded_frozen']}/{pooled['n_excluded_alternative']}; unpaired frozen/alternative: {pooled['n_unpaired_frozen']}/{pooled['n_unpaired_alternative']}; unexplained unpaired: {pooled['n_unexplained_unpaired']}.",
        f"- paired Relative MAE difference (alternative minus frozen; positive = alternative worse): median {float(pooled['median_paired_diff']):.6f}, mean {float(pooled['mean_paired_diff']):.6f}, Q1-Q3 {float(pooled['q1_paired_diff']):.6f} to {float(pooled['q3_paired_diff']):.6f}, prop(diff<0) {float(pooled['prop_paired_diff_lt_0']):.6f}, sign_agreement {pooled['sign_agreement']}.",
        f"- paired-set naive arm medians: frozen {float(pooled['frozen_median']):.6f} vs alternative {float(pooled['alt_median']):.6f}; own-retained-set pooled medians: frozen {float(frozen_pooled['median']):.6f} vs alternative {float(alt_pooled['median']):.6f}.",
        "",
        "**Per-config paired rows (`paired_summary.csv`; secondary, no row selection):**",
        "",
        "| config | n_paired_units | median_paired_diff | prop_diff_lt_0 | sign_agreement |",
        "|---|---:|---:|---:|---|",
    ]
    for config in CONFIRMATION_CONFIGS:
        r = paired[config]
        lines.append(
            f"| {config} | {r['n_paired_units']} | {float(r['median_paired_diff']):.6f} | "
            f"{float(r['prop_paired_diff_lt_0']):.6f} | {r['sign_agreement']} |"
        )
    lines += [
        "",
        "Per-origin paired medians are in `per_origin_summary.csv` (24 rows, secondary).",
        "",
        "## P2-4 scope decisions (`scope_decisions.csv`)",
        "",
        "- `scaling_transform`: **run** — this alternative-arm sensitivity.",
        "- `returns_based_subset`: **deferred** — PLAN P2-4 says optional; PROTOCOL §2.3 (`:55-66`, quote `:56-57`) says switching fully to returns is a different study and is not required; no returns cell was run.",
        "- `leave_one_stock_out_indices`: **infeasible** — PROTOCOL §2.4 (`:68-75`) requires reliable historical weights/constituents; repository has only frozen membership/availability and the approximate, not-point-in-time 12-stock `HIGH_WEIGHT_STOCKS` proxy (`stocks/config.py:41-45`, README §3.6); no weights or indices fabricated.",
        "",
        "## Accounting (`accounting.csv`) and failures (`failures.csv`)",
        "",
        f"- Planned/observed alternative cells: {EXPECTED_CELLS}/{len(cells_rows)}; failures: {len(tables['failures'])} (header-only if zero); hidden failures: 0; frozen units verified: {manifest['counts']['frozen_units_verified']}/{EXPECTED_CELLS}; availability missing tickers recorded: {EXPECTED_MISSING_TICKERS}, never dropped.",
        f"- Source cache: {FROZEN_SOURCE_CACHE_FILES} files / {FROZEN_SOURCE_CACHE_TRIPLES} triples, byte-identical pre/post, fit_info matched confirmation/MANIFEST 24/24; no new source file.",
        "",
        "## Limits and non-claims",
        "",
    ]
    for item in manifest["non_claims"]:
        lines.append(f"- {item}")
    lines.append("")
    for item in manifest["limitations"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "P2-3/B-05/B-06 remain incomplete until PAPER; P2-4 closure is reported only as these pre-registered scope decisions. No paper/** or CLAIMS.json edit.",
        "",
        "## Commands and fixed point",
        "",
        "- Preflight: `uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py --preflight`",
        "- Plan: `uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py --plan`",
        "- Run/resume: see `MANIFEST.json` `commands.run` / `commands.run_argv`.",
        "- Collect: `uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py --collect`",
        "- Check: `uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py --check`",
        "",
        "Fixed point: `MANIFEST.json` and `SHA256SUMS` are the only self-excluded files; `--check` verifies DESIGN sha, committed/machine-local inputs when present, accounting/counts, deterministic byte-identical table recomputation from the machine-local results tree when present, README regeneration and the SHA256SUMS/MANIFEST fixed point; exits non-zero naming the row/cell on tamper/mismatch. Thin bundle only: raw units/forecasts/manifests/source pickles stay in the gitignored machine-local results tree; a clean clone without those trees verifies committed inputs/tables/fixed point but cannot re-hash machine-local payloads.",
        "",
    ]
    return "\n".join(lines)


def collect(
    results_root: Path | None = None,
    bundle_dir: Path | None = None,
    *,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    protocol_dir: Path | None = None,
    config_path: Path | None = None,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
    data_dir: Path | None = None,
    source_cache_dir: Path | None = None,
    frozen_results_dir: Path | None = None,
    verify_frozen: bool = True,
    run_command: str | None = None,
    check_manifest: bool = True,
) -> dict:
    root = Path(results_root) if results_root is not None else _default_results_root()
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    sec = Path(section11_dir) if section11_dir is not None else SECTION11_DIR
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    cfg = Path(config_path) if config_path is not None else CONFIG_PATH
    frozen_dir = (
        Path(frozen_results_dir)
        if frozen_results_dir is not None
        else _default_frozen_results_dir()
    )
    _refuse_frozen_results_root(root)
    _refuse_frozen_bundle_dir(bundle)
    design_sha = design_digest(design_path, design_sidecar)
    cells = _expected_cells(proto)
    tables = _build_bundle_tables(
        root,
        cells,
        confirmation_dir=conf,
        frozen_results_dir=frozen_dir,
        verify_source_cache_snapshots=verify_frozen,
    )
    inputs = _input_digests_for_bundle(
        verify_frozen=verify_frozen,
        config_path=cfg,
        protocol_dir=proto,
        confirmation_dir=conf,
        section11_dir=sec,
        data_dir=data_dir,
        source_cache_dir=source_cache_dir,
        frozen_results_dir=frozen_dir,
        design_path=design_path,
        design_sidecar=design_sidecar,
        results_root=root,
        cells=cells,
        require_machine_local=verify_frozen,
    )
    if not inputs.get("transform_params"):
        raise SystemExit(
            "collect failed: transformed target normalization parameters missing"
        )
    for origin, stats in inputs["transform_params"].items():
        if stats.get("flat_series"):
            raise SystemExit(
                f"collect failed: flat series recorded for origin {origin}"
            )
        if not math.isfinite(float(stats.get("prior_scale_ratio", float("nan")))):
            raise SystemExit(
                f"collect failed: non-finite prior_scale_ratio for origin {origin}"
            )
    run_context_path = root / "run_context.json"
    run_context = common.load_json(run_context_path) if run_context_path.exists() else {}
    argv_text = " ".join(str(a) for a in (run_context.get("argv") or []))
    flag = _text_has_forbidden_flag(
        argv_text + " " + str(run_context.get("command", ""))
    )
    if flag:
        raise SystemExit(f"collect refused: forbidden flag {flag!r} in run context")
    bundle.mkdir(parents=True, exist_ok=True)
    design_src = Path(design_path) if design_path is not None else DESIGN_PATH
    sidecar_src = Path(design_sidecar) if design_sidecar is not None else DESIGN_SIDECAR
    for src, name in ((design_src, "DESIGN.md"), (sidecar_src, "DESIGN.sha256")):
        dst = bundle / name
        if dst.resolve() != Path(src).resolve():
            shutil.copyfile(src, dst)
    table_writers = {
        "cells.csv": ("cells", CELL_COLUMNS),
        "arm_summary.csv": ("arm_summary", ARM_SUMMARY_COLUMNS),
        "paired_summary.csv": ("paired_summary_rows", PAIRED_SUMMARY_COLUMNS),
        "per_origin_summary.csv": ("per_origin_summary", PER_ORIGIN_COLUMNS),
        "scope_decisions.csv": ("scope_decisions", SCOPE_COLUMNS),
        "accounting.csv": ("accounting", ACCOUNTING_COLUMNS),
        "failures.csv": ("failures", FAILURE_COLUMNS),
    }
    for name, (key, columns) in table_writers.items():
        _atomic_write_csv(bundle / name, tables[key], columns)
    _atomic_write_json(bundle / "paired_summary.json", tables["paired_summary"])
    table_digests = {name: _sha256(bundle / name) for name in BUNDLE_TABLES}
    counts_table = {
        "origins": EXPECTED_ORIGINS,
        "configs": EXPECTED_CONFIGS,
        "cells": len(tables["cells"]),
        "frozen_units_verified": inputs["frozen_units"].get("verified", 0),
        "paired_units": int(tables["paired_summary_rows"][0]["n_paired_units"]),
        "unexplained_unpaired": int(
            tables["paired_summary_rows"][0]["n_unexplained_unpaired"]
        ),
        "failures": len(tables["failures"]),
        "hidden_failures": 0,
        "source_cache_files": FROZEN_SOURCE_CACHE_FILES,
        "source_cache_triples": FROZEN_SOURCE_CACHE_TRIPLES,
        "scale_ratio_min": min(
            v["prior_scale_ratio"] for v in inputs["transform_params"].values()
        ),
        "scale_ratio_max": max(
            v["prior_scale_ratio"] for v in inputs["transform_params"].values()
        ),
    }
    seeds_payload = {
        "base_seed": common.BASE_SEED,
        "target_seed_rule": "seed_for(oi, ci) = 42 + 100*oi + ci",
        "source_seed_rule": "source_seed_for(origin) constant across configs of an origin",
        "target_seeds": [
            {"origin": c["origin"], "config": c["config"], "seed": int(c["seed"])}
            for c in cells
        ],
        "source_seeds": sorted(
            {(c["origin"], int(c["source_seed"])) for c in cells}
        ),
        "no_seed_averaging": True,
    }
    manifest = {
        "schema": "vangja-scaling-sensitivity-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "study": STUDY,
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "fit_run_commit": tables["fit_run_commit"],
        "design": {"path": DESIGN_PATH_REL, "sha256": design_sha},
        "design_sha256": design_sha,
        "commands": {
            "preflight": (
                "uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py "
                "--preflight"
            ),
            "plan": (
                "uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py "
                "--plan"
            ),
            "run": run_command
            or run_context.get("command", CANONICAL_RUN_COMMAND),
            "run_argv": run_context.get("argv"),
            "collect": (
                "uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py "
                "--collect"
            ),
            "check": (
                "uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py "
                "--check"
            ),
            "run_env": run_context.get("env", {}),
        },
        "seeds": seeds_payload,
        "transform_declarations": {
            "transform": TRANSFORM_NAME,
            "transform_version": TRANSFORM_VERSION,
            "frozen_chain_stage_1": "runner.rescale_dataset min/max range map (frozen comparator)",
            "alternative_stage_1": (
                "training-only moment alignment u=M_S+D_S*(y-mu_i)/sigma_i; "
                "scaler=maxabs scale_mode=complete; target normalized u/K; "
                "source normalized S/B_S; expected per-origin prior-scale factor B_S/K"
            ),
            "single_alternative_arm": True,
            "selector_or_ranking": False,
            "source_refit": False,
            "save_uncertainty": False,
        },
        "scope_decisions": tables["scope_decisions"],
        "inputs": inputs,
        "tables": table_digests,
        "payload_digests": tables["payload_digests"],
        "counts": counts_table,
        "non_claims": list(NON_CLAIMS),
        "limitations": list(LIMITATIONS),
        "fixed_point": (
            "MANIFEST.json + SHA256SUMS are the only self-excluded files; every "
            "other bundle file is listed in SHA256SUMS and MANIFEST.tables holds "
            "the CSV/JSON table digests; --check verifies DESIGN sha, input "
            "hashes (committed always; machine-local data/source/frozen-units "
            "when present), accounting/counts, deterministic byte-identical table "
            "recomputation from the machine-local results tree when present, "
            "README regeneration and this fixed point; a coordinated rewrite of "
            "tables+MANIFEST+README+SHA256SUMS has the disclosed fixed-point "
            "ceiling"
        ),
        "raw_payloads_committed": False,
        "note": (
            "Thin bundle only: no raw units, forecasts, manifests, source cache "
            "files, predictive draws or pickles are committed; those stay in "
            "the gitignored machine-local results tree."
        ),
    }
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
        f"{len(tables['cells'])} cells | paired_units "
        f"{tables['paired_summary_rows'][0]['n_paired_units']}",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------


def _first_row_diff(
    committed: list[dict[str, str]],
    recomputed: list[dict],
    columns: list[str],
    key_fields: tuple[str, ...],
    table_name: str,
) -> str | None:
    def key(row: dict) -> tuple:
        return tuple(str(row.get(k, "")) for k in key_fields)

    c_map = {key(r): r for r in committed}
    r_map = {key(r): r for r in recomputed}
    for k in sorted(set(r_map) - set(c_map)):
        return f"{table_name}: missing committed row {k}"
    for k in sorted(set(c_map) - set(r_map)):
        return f"{table_name}: extra committed row {k}"
    for k in sorted(r_map):
        a = _csv_text([c_map[k]], columns).splitlines()[1] + "\n"
        b = (
            _csv_text(
                [{col: r_map[k].get(col, "") for col in columns}], columns
            ).splitlines()[1]
            + "\n"
        )
        if a != b:
            return f"{table_name}: tampered row {k}"
    return None


def _validate_committed_tables(
    tables: dict, manifest: dict, *, verify_frozen: bool, expected_cells: list[dict] | None = None
) -> list[str]:
    errors: list[str] = []
    cells = tables.get("cells.csv", [])
    if len(cells) != EXPECTED_CELLS:
        errors.append(f"cells.csv rows {len(cells)} != {EXPECTED_CELLS}")
    expected_cells = list(expected_cells) if expected_cells is not None else _expected_cells()
    expected_by_key = {
        (c["config"], c["origin"]): c for c in expected_cells
    }
    seen = set()
    for row in cells:
        key = (row.get("config"), row.get("origin"))
        if key in seen:
            errors.append(f"cells.csv duplicate cell {key}")
        seen.add(key)
        exp = expected_by_key.get(key)
        if exp is None:
            errors.append(f"cells.csv unexpected cell {key}")
            continue
        if row.get("transform") != TRANSFORM_NAME:
            errors.append(
                f"cells.csv cell {key}: stale/forbidden transform "
                f"{row.get('transform')!r} != {TRANSFORM_NAME!r}"
            )
        if row.get("tag") != exp["tag"]:
            errors.append(
                f"cells.csv cell {key}: stale/forbidden tag {row.get('tag')!r} "
                f"!= {exp['tag']!r}"
            )
        if int(float(row.get("seed", -1))) != int(exp["seed"]):
            errors.append(
                f"cells.csv cell {key}: seed {row.get('seed')!r} != {exp['seed']}"
            )
        if int(float(row.get("source_seed", -1))) != int(exp["source_seed"]):
            errors.append(
                f"cells.csv cell {key}: source_seed {row.get('source_seed')!r} "
                f"!= {exp['source_seed']}"
            )
        for col in (
            "units_sha256",
            "manifest_sha256",
            "forecasts_sha256",
            "comparator_units_sha256",
        ):
            val = str(row.get(col, ""))
            if len(val) != 64 or any(ch not in "0123456789abcdef" for ch in val):
                errors.append(f"cells.csv cell {key}: invalid {col} digest")
        if int(float(row.get("n_failures", -1))) != 0:
            errors.append(f"cells.csv cell {key}: n_failures != 0")
        if int(float(row.get("n_units", 0))) <= 0:
            errors.append(f"cells.csv cell {key}: n_units <= 0")
        try:
            med = float(row.get("median_rel_mae", "nan"))
            if not math.isfinite(med):
                errors.append(f"cells.csv cell {key}: median_rel_mae non-finite")
        except ValueError:
            errors.append(f"cells.csv cell {key}: median_rel_mae not numeric")
    if seen != set(expected_by_key):
        missing = sorted(set(expected_by_key) - seen)
        extra = sorted(seen - set(expected_by_key))
        if missing:
            errors.append(f"cells.csv missing cell(s) {missing[:3]}")
        if extra:
            errors.append(f"cells.csv extra cell(s) {extra[:3]}")
    # Frozen comparator digests match committed confirmation/cells.csv when available.
    if verify_frozen:
        conf_rows = {
            (r["config"], r["origin"], int(r["seed"])): r
            for r in _read_csv_rows(CONFIRMATION_DIR / "cells.csv")
        }
        for row in cells:
            key = (row.get("config"), row.get("origin"), int(float(row.get("seed", -1))))
            crow = conf_rows.get(key)
            if crow is None:
                errors.append(f"cells.csv cell {key}: absent from confirmation/cells.csv")
            elif row.get("comparator_units_sha256") != crow.get("units_sha256"):
                errors.append(
                    f"cells.csv cell {key}: comparator_units_sha256 mismatches "
                    "confirmation/cells.csv"
                )
    arms = tables.get("arm_summary.csv", [])
    expected_arms = set()
    for arm_name in ("moment_maxabs_aligned", "frozen_confirmation"):
        for scope in ("pooled",) + tuple(CONFIRMATION_CONFIGS):
            expected_arms.add((arm_name, scope))
    seen_arms = set()
    for row in arms:
        key = (row.get("arm"), row.get("scope"))
        seen_arms.add(key)
        if key not in expected_arms:
            errors.append(f"arm_summary.csv unexpected row {key}")
        expected_cells_n = EXPECTED_CELLS if row.get("scope") == "pooled" else 24
        if int(float(row.get("n_cells", -1))) != expected_cells_n:
            errors.append(f"arm_summary.csv row {key}: n_cells != {expected_cells_n}")
        if int(float(row.get("n_failures", -1))) != 0:
            errors.append(f"arm_summary.csv row {key}: n_failures != 0")
        if row.get("arm") == "moment_maxabs_aligned" and row.get("transform") != TRANSFORM_NAME:
            errors.append(f"arm_summary.csv row {key}: transform label mismatch")
    if seen_arms != expected_arms:
        errors.append("arm_summary.csv row set incomplete")
    paired = tables.get("paired_summary.csv", [])
    expected_scopes = ["pooled"] + list(CONFIRMATION_CONFIGS)
    if [r.get("scope") for r in paired] != expected_scopes:
        errors.append("paired_summary.csv scope rows mismatch")
    for row in paired:
        if int(float(row.get("n_paired_units", 0))) <= 0:
            errors.append(f"paired_summary.csv scope {row.get('scope')}: n_paired_units <= 0")
        if int(float(row.get("n_unexplained_unpaired", -1))) != 0:
            errors.append(
                f"paired_summary.csv scope {row.get('scope')}: "
                "n_unexplained_unpaired != 0"
            )
        for col in (
            "frozen_median",
            "alt_median",
            "median_paired_diff",
            "mean_paired_diff",
            "prop_paired_diff_lt_0",
        ):
            try:
                if not math.isfinite(float(row.get(col))):
                    errors.append(f"paired_summary.csv scope {row.get('scope')}: {col} non-finite")
            except (TypeError, ValueError):
                errors.append(f"paired_summary.csv scope {row.get('scope')}: {col} invalid")
    per_origin = tables.get("per_origin_summary.csv", [])
    if len(per_origin) != EXPECTED_ORIGINS:
        errors.append(f"per_origin_summary.csv rows {len(per_origin)} != {EXPECTED_ORIGINS}")
    scope_rows = tables.get("scope_decisions.csv", [])
    expected_scope = {
        "scaling_transform": "run",
        "returns_based_subset": "deferred",
        "leave_one_stock_out_indices": "infeasible",
    }
    if {r.get("item"): r.get("status") for r in scope_rows} != expected_scope:
        errors.append("scope_decisions.csv items/statuses do not match pre-registered scope")
    for row in scope_rows:
        if not row.get("citations") or not row.get("reason"):
            errors.append(
                f"scope_decisions.csv row {row.get('item')}: citations/reason empty"
            )
    accounting = {r.get("item"): r for r in tables.get("accounting.csv", [])}
    for item in (
        "planned_cells",
        "observed_cells",
        "failed_cells",
        "hidden_failures",
        "frozen_units_verified",
        "unexplained_unpaired",
        "source_cache_files",
        "source_cache_pre_post_match",
        "source_cache_fit_info_matches",
        "availability_missing_tickers",
    ):
        if item not in accounting:
            errors.append(f"accounting.csv missing item {item}")
        elif accounting[item].get("status") != "ok":
            errors.append(f"accounting.csv item {item}: status != ok")
    if int(float(accounting.get("observed_cells", {}).get("count", 0))) != EXPECTED_CELLS:
        errors.append("accounting.csv observed_cells != 96")
    if int(float(accounting.get("failed_cells", {}).get("count", 1))) != 0:
        errors.append("accounting.csv failed_cells != 0")
    if int(float(accounting.get("hidden_failures", {}).get("count", 1))) != 0:
        errors.append("accounting.csv hidden_failures != 0")
    if tables.get("failures.csv"):
        errors.append(
            f"failures.csv has {len(tables.get('failures.csv', []))} rows (must be header-only)"
        )
    if manifest.get("schema") != "vangja-scaling-sensitivity-manifest-1.0":
        errors.append(f"MANIFEST.json schema {manifest.get('schema')!r} mismatch")
    for key, expected in (
        ("task_id", TASK_ID),
        ("stage", STAGE),
        ("study", STUDY),
        ("base_sha", BASE_SHA),
        ("branch", BRANCH),
    ):
        if manifest.get(key) != expected:
            errors.append(f"MANIFEST.json {key} {manifest.get(key)!r} != {expected!r}")
    if sorted(manifest.get("tables", {})) != sorted(BUNDLE_TABLES):
        errors.append("MANIFEST.json tables set mismatch")
    payload = manifest.get("payload_digests") or {}
    if len(payload) != EXPECTED_CELLS:
        errors.append(
            f"MANIFEST.json payload_digests entries {len(payload)} != {EXPECTED_CELLS}"
        )
    for row in cells:
        tag = row.get("tag")
        entry = payload.get(tag)
        if not entry:
            errors.append(f"MANIFEST.json payload_digests missing cell {tag}")
            continue
        for col in ("units_sha256", "manifest_sha256", "forecasts_sha256"):
            if row.get(col) != entry.get(col):
                errors.append(
                    f"cells.csv row {tag}: {col} differs from MANIFEST payload_digests"
                )
        if row.get("comparator_units_sha256") != entry.get("comparator_units_sha256"):
            errors.append(
                f"cells.csv row {tag}: comparator_units_sha256 differs from MANIFEST"
            )
    decl = manifest.get("transform_declarations") or {}
    if decl.get("transform") != TRANSFORM_NAME:
        errors.append(
            f"MANIFEST.json stale/forbidden transform label "
            f"{decl.get('transform')!r} != {TRANSFORM_NAME!r}"
        )
    if decl.get("selector_or_ranking") is not False or decl.get("source_refit") is not False:
        errors.append("MANIFEST.json transform_declarations selector/source_refit must be false")
    if decl.get("single_alternative_arm") is not True:
        errors.append("MANIFEST.json transform_declarations single_alternative_arm must be true")
    return errors


def check(
    bundle_dir: Path | None = None,
    results_root: Path | None = None,
    *,
    verify_frozen: bool = True,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    protocol_dir: Path | None = None,
    config_path: Path | None = None,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
    data_dir: Path | None = None,
    source_cache_dir: Path | None = None,
    frozen_results_dir: Path | None = None,
) -> dict:
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    root = Path(results_root) if results_root is not None else _default_results_root()
    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    sec = Path(section11_dir) if section11_dir is not None else SECTION11_DIR
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    cfg = Path(config_path) if config_path is not None else CONFIG_PATH
    frozen_dir = (
        Path(frozen_results_dir)
        if frozen_results_dir is not None
        else _default_frozen_results_dir()
    )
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
    errors: list[str] = []
    design_sha = design_digest(design_path, design_sidecar)
    if (manifest.get("design") or {}).get("sha256") != design_sha:
        errors.append(
            f"MANIFEST.json design.sha256 "
            f"{(manifest.get('design') or {}).get('sha256')!r} != DESIGN.md {design_sha!r}"
        )
    if manifest.get("design_sha256") != design_sha:
        errors.append("MANIFEST.json design_sha256 mismatch")
    recorded_tables = manifest.get("tables") or {}
    if sorted(recorded_tables) != sorted(BUNDLE_TABLES):
        errors.append(
            f"MANIFEST.json tables set {sorted(recorded_tables)} != {sorted(BUNDLE_TABLES)}"
        )
    for name, expected in sorted(recorded_tables.items()):
        path = bundle / name
        if not path.exists():
            errors.append(f"MANIFEST.json table missing: {name}")
            continue
        actual = _sha256(path)
        if actual != expected:
            errors.append(
                f"MANIFEST.json table digest mismatch for {name} ({actual} != {expected})"
            )
    table_columns = {
        "cells.csv": CELL_COLUMNS,
        "arm_summary.csv": ARM_SUMMARY_COLUMNS,
        "paired_summary.csv": PAIRED_SUMMARY_COLUMNS,
        "per_origin_summary.csv": PER_ORIGIN_COLUMNS,
        "scope_decisions.csv": SCOPE_COLUMNS,
        "accounting.csv": ACCOUNTING_COLUMNS,
        "failures.csv": FAILURE_COLUMNS,
    }
    tables: dict[str, list[dict[str, str]]] = {}
    for name, cols in table_columns.items():
        path = bundle / name
        if not path.exists():
            errors.append(f"bundle table missing: {name}")
            continue
        header, rows = _read_csv_table(path)
        if header != cols:
            errors.append(f"{name}: header {header} != expected columns {cols}")
        tables[name] = rows
    if "paired_summary.json" not in actual_files:
        errors.append("bundle table missing: paired_summary.json")
    if errors:
        raise SystemExit("check failed: " + "; ".join(errors[:20]))
    tables["paired_summary.json"] = common.load_json(bundle / "paired_summary.json")
    cells_plan = _expected_cells(proto)
    # Forbidden flags / labels in manifest commands/flags.
    flag = _text_has_forbidden_flag(
        str((manifest.get("commands") or {}).get("run_argv"))
        + " "
        + str((manifest.get("commands") or {}).get("run"))
    )
    if flag:
        raise SystemExit(
            f"check failed: forbidden selection/ranking/re-scoring flag {flag!r} in MANIFEST commands"
        )
    if any(label not in TRANSFORM_NAMES for label in [manifest.get("transform_declarations", {}).get("transform")]):
        raise SystemExit(
            "check failed: stale/forbidden transform label in MANIFEST.transform_declarations"
        )
    errors = _validate_committed_tables(
        tables, manifest, verify_frozen=verify_frozen, expected_cells=cells_plan
    )
    if errors:
        raise SystemExit("check failed: " + "; ".join(errors[:20]))
    # Input digests.
    inputs = _input_digests_for_bundle(
        verify_frozen=verify_frozen,
        config_path=cfg,
        protocol_dir=proto,
        confirmation_dir=conf,
        section11_dir=sec,
        data_dir=data_dir,
        source_cache_dir=source_cache_dir,
        frozen_results_dir=frozen_dir,
        design_path=design_path,
        design_sidecar=design_sidecar,
        results_root=root if root.is_dir() else None,
        cells=cells_plan,
        require_machine_local=False,
    )
    recorded_inputs = manifest.get("inputs") or {}
    machine_keys = {"data_tree", "source_cache", "frozen_units", "transform_params"}
    unavailable: set[str] = set()
    if inputs.get("data_tree") is None:
        unavailable.add("data_tree")
    if inputs.get("source_cache") is None:
        unavailable.add("source_cache")
    if int((inputs.get("frozen_units") or {}).get("verified", 0)) == 0:
        unavailable.add("frozen_units")
    if not inputs.get("transform_params"):
        unavailable.add("transform_params")
    if not verify_frozen and not inputs.get("machine_local_inputs_present"):
        # Synthetic mode without machine-local inputs: compare only committed keys.
        unavailable |= machine_keys
    keys_to_compare = [
        k
        for k in sorted(set(inputs) | set(recorded_inputs))
        if k not in unavailable and k != "machine_local_inputs_present"
    ]
    for key in keys_to_compare:
        left = inputs.get(key)
        right = recorded_inputs.get(key)
        if key == "source_cache":
            left = _normalise_source_cache_path(left)
            right = _normalise_source_cache_path(right)
        if left != right:
            raise SystemExit(
                f"check failed: MANIFEST.json input digest mismatch for {key}"
            )
    # Deterministic byte-identical table recomputation when machine-local results exist.
    from_results = False
    results_tree_present = root.is_dir() and any(
        (root / f"manifest_{c['tag']}.json").exists() for c in cells_plan
    )
    if results_tree_present:
        recomputed = _build_bundle_tables(
            root,
            cells_plan,
            confirmation_dir=conf,
            frozen_results_dir=frozen_dir,
            verify_source_cache_snapshots=verify_frozen,
        )
        key_map = {
            "cells.csv": ("config", "origin"),
            "arm_summary.csv": ("arm", "scope"),
            "paired_summary.csv": ("scope",),
            "per_origin_summary.csv": ("origin",),
            "scope_decisions.csv": ("item",),
            "accounting.csv": ("item",),
            "failures.csv": ("origin", "config"),
        }
        recomputed_rows = {
            "cells.csv": recomputed["cells"],
            "arm_summary.csv": recomputed["arm_summary"],
            "paired_summary.csv": recomputed["paired_summary_rows"],
            "per_origin_summary.csv": recomputed["per_origin_summary"],
            "scope_decisions.csv": recomputed["scope_decisions"],
            "accounting.csv": recomputed["accounting"],
            "failures.csv": recomputed["failures"],
        }
        for name, cols in table_columns.items():
            committed_text = (bundle / name).read_text(encoding="utf-8")
            recomputed_text = _csv_text(recomputed_rows[name], cols)
            if committed_text != recomputed_text:
                msg = _first_row_diff(
                    tables[name],
                    recomputed_rows[name],
                    cols,
                    key_map[name],
                    name,
                )
                raise SystemExit(
                    f"check failed: {msg or name + ' differs from recomputation'}"
                )
        if _json_text(recomputed["paired_summary"]) != (
            bundle / "paired_summary.json"
        ).read_text(encoding="utf-8"):
            raise SystemExit(
                "check failed: paired_summary.json differs from deterministic recomputation"
            )
        from_results = True
    expected_readme = _readme_text(
        manifest,
        {
            "cells": tables["cells.csv"],
            "paired_summary_rows": tables["paired_summary.csv"],
            "arm_summary": tables["arm_summary.csv"],
            "failures": tables["failures.csv"],
        },
        manifest_sha,
    )
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    if readme != expected_readme:
        raise SystemExit(
            "check failed: README.md differs from deterministic regeneration "
            f"for MANIFEST.json sha256 {manifest_sha}"
        )
    return {
        "ok": True,
        "manifest_sha256": manifest_sha,
        "machine_local_inputs_present": bool(
            inputs.get("machine_local_inputs_present", False)
        ),
        "results_tree_present": bool(results_tree_present),
        "tables_recomputed_from_results": bool(from_results),
        "cells_checked": len(tables["cells.csv"]),
        "arm_summary_rows": len(tables["arm_summary.csv"]),
        "paired_rows": len(tables["paired_summary.csv"]),
        "per_origin_rows": len(tables["per_origin_summary.csv"]),
        "scope_decision_rows": len(tables["scope_decisions.csv"]),
        "accounting_rows": len(tables["accounting.csv"]),
        "failures_rows": len(tables["failures.csv"]),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="verify frozen inputs and gates")
    mode.add_argument("--plan", action="store_true", help="write deterministic plan JSON + manifest")
    mode.add_argument("--run", action="store_true", help="fit the 96 alternative-arm cells (resumable)")
    mode.add_argument("--collect", action="store_true", help="write the thin scaling-sensitivity bundle")
    mode.add_argument("--check", action="store_true", help="verify the committed bundle")
    ap.add_argument("--resume", action="store_true", help="skip complete cells (default)")
    ap.add_argument("--plan-dir", type=Path, default=None)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--preflight-out", type=Path, default=None)
    ap.add_argument("--run-command", type=str, default=None)
    ap.add_argument(
        "--origins",
        nargs="*",
        default=None,
        help="planned-origin subset for artifact-side smoke only",
    )
    ap.add_argument("--max-new-cells", type=int, default=None)
    ap.add_argument("--progress-file", type=Path, default=None)
    ap.add_argument("--progressbar", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.preflight:
        run_preflight(out_path=args.preflight_out)
        return
    if args.plan:
        write_plan(out_dir=args.plan_dir)
        return
    if args.run:
        code = run(
            results_root=args.results_root,
            origins=args.origins,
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
            f"machine_local_inputs_present={result['machine_local_inputs_present']} "
            f"results_tree_present={result['results_tree_present']} "
            f"tables_recomputed_from_results={result['tables_recomputed_from_results']} "
            f"cells_checked={result['cells_checked']} "
            f"arm_summary_rows={result['arm_summary_rows']} "
            f"paired_rows={result['paired_rows']} "
            f"per_origin_rows={result['per_origin_rows']} "
            f"scope_decision_rows={result['scope_decision_rows']} "
            f"accounting_rows={result['accounting_rows']} "
            f"failures_rows={result['failures_rows']}",
            flush=True,
        )
        return


if __name__ == "__main__":  # pragma: no cover
    main()
