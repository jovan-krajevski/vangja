# ruff: noqa: N999
"""Negative-transfer regime analysis stage (T-032 / PLAN P1-6).

    python fixed_case_studies/stocks/11_negative_transfer.py --plan
    python fixed_case_studies/stocks/11_negative_transfer.py --build
    python fixed_case_studies/stocks/11_negative_transfer.py --check

Post-hoc descriptive analysis of the two frozen confirmation finalist pairs
from the committed paired CSVs (no new fit, no re-scoring, no selection/
ranking).  Design: ``fixed_case_studies/negative_transfer/DESIGN.md`` +
``DESIGN.sha256``.  The three post-hoc outcome-blind regime dimensions are
origin block, origin coverage stratum (from committed cells.csv n_units) and
frozen HIGH_WEIGHT_STOCKS vs complement.  Everything is finite-panel
descriptive; no significance/CI/multiplicity/causal claim is made.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from fixed_case_studies import common
from fixed_case_studies.stocks import config as stock_config

STAGE = "negative_transfer"
STUDY = "stocks"
TASK_ID = "T-032"
TASK_BASE_SHA = "f1956859c49fdaa2eb5fe6d1bed47036364ee400"
TASK_BRANCH = "work/T-032-p16-negative-transfer"
ANALYSIS_KIND = (
    "post-hoc descriptive analysis of already-observed frozen confirmation "
    "pair outcomes (observed at T-012); definitions fixed before this task's "
    "computation and never changed after"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCKS_DIR = Path(__file__).resolve().parent
FIXED_DIR = Path(__file__).resolve().parents[1]
CONFIRMATION_DIR = FIXED_DIR / "confirmation"
PROTOCOL_DIR = FIXED_DIR / "protocol"
BUNDLE_DIR = FIXED_DIR / "negative_transfer"
DESIGN_PATH = BUNDLE_DIR / "DESIGN.md"
DESIGN_SIDECAR = BUNDLE_DIR / "DESIGN.sha256"
STAGE_PATH = Path(__file__).resolve()
CONFIG_PATH = STOCKS_DIR / "config.py"
COMMON_PATH = FIXED_DIR / "common.py"
ORIGINS_PATH = PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv"
ORIGINS_SIDECAR = PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256"

FROZEN_CONFIG_SHA = "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52"
FROZEN_ORIGINS_SHA = "ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0"
FROZEN_CELLS_SHA = "ef13c1ce94310831dafe4da39e040798509fbb35021706fba59cff7729158562"
FROZEN_CONFIRMATION_MANIFEST_SHA = (
    "8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5"
)

EXPECTED_UNITS = 11421
EXPECTED_SERIES = 498
EXPECTED_ORIGINS = 24
EXPECTED_ORIGIN_BLOCKS = 4
EXPECTED_PER_ORIGIN_MIN = 471
EXPECTED_PER_ORIGIN_MAX = 479
ORIGIN_BLOCK_LEVELS = ["2023-H1", "2023-H2", "2024-H1", "2024-H2"]
COVERAGE_LEVELS = ["below_median", "at_or_above_median"]
HIGH_WEIGHT_LEVELS = ["high_weight", "other"]
DIMENSION_ORDER = ["origin_block", "coverage_stratum", "high_weight_subgroup"]
CONTEXT_FORBIDDEN = ("^GSPC", "source", "GC=F")

# Pairs fixed to stocks/config.py:254-257 FINALIST_PAIRS, in frozen order.
FROZEN_PAIRS = [
    {
        "pair_id": "pair_0",
        "transfer_config": "seasonal_reg_on",
        "comparator_config": "no_transfer",
        "csv_name": "paired_confirmation.csv",
        "csv_sha256": (
            "ed0dea5dc1e8e026701c9968c781f5c9ad4b815fd4c990b99547e42d0ea7faa9"
        ),
        "json_name": "paired_confirmation.json",
        "json_sha256": (
            "c1bcb8037d748fc7cbf5f8305f267c1f9167daf53010d6137b1cbd45aaa2c229"
        ),
        "expected_json_n_paired_units": 11421,
        "expected_json_negative_transfer_rate": 0.08957184134489099,
    },
    {
        "pair_id": "pair_1",
        "transfer_config": "transfer_only",
        "comparator_config": "target_only",
        "csv_name": "paired_confirmation__transfer_only__target_only.csv",
        "csv_sha256": (
            "dccaf14548b29806871937848400b662fd589c483bf6fc543ee635f0871e4fcf"
        ),
        "json_name": "paired_confirmation__transfer_only__target_only.json",
        "json_sha256": (
            "3484e4516229994e5ff6f5b8212420dbb538e762b08f4d9eea325976bd64ad79"
        ),
        "expected_json_n_paired_units": 11421,
        "expected_json_negative_transfer_rate": 0.7939760091060327,
    },
]

REGIME_DEFINITIONS = [
    {
        "dimension": "origin_block",
        "levels": list(ORIGIN_BLOCK_LEVELS),
        "source": (
            "fixed_case_studies/confirmation/paired_confirmation*.csv:origin_block "
            "verified against fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv"
        ),
        "rule": (
            "each row takes its origin's frozen half-year block; month 01-06 -> H1, "
            "07-12 -> H2; four levels in fixed order 2023-H1, 2023-H2, 2024-H1, "
            "2024-H2; no regrouping or outcome-derived strata"
        ),
    },
    {
        "dimension": "coverage_stratum",
        "levels": list(COVERAGE_LEVELS),
        "source": (
            "fixed_case_studies/confirmation/cells.csv:n_units per origin "
            "(all four configs required equal)"
        ),
        "rule": (
            "sort the 24 committed per-origin n_units values; median_coverage = "
            "mean of the 12th and 13th sorted values (standard even-n median); "
            "origin is below_median if n_units < median_coverage else "
            "at_or_above_median (n_units >= median_coverage); fixed coverage-only "
            "rule, no outcome threshold"
        ),
    },
    {
        "dimension": "high_weight_subgroup",
        "levels": list(HIGH_WEIGHT_LEVELS),
        "source": (
            "fixed_case_studies/stocks/config.py:41-45 HIGH_WEIGHT_STOCKS "
            "(frozen 12 tickers)"
        ),
        "rule": (
            "high_weight = series in the frozen 12-ticker HIGH_WEIGHT_STOCKS list; "
            "other = all other series; per-origin present/missing intersection "
            "recorded in high_weight_availability.csv, missing tickers never "
            "added, imputed or dropped; list is approximate and not point-in-time"
        ),
    },
]

HIGH_WEIGHT_TICKERS = tuple(str(x) for x in stock_config.HIGH_WEIGHT_STOCKS)

SUMMARY_BY_PAIR_COLUMNS = [
    "pair_id",
    "transfer_config",
    "comparator_config",
    "n_units",
    "n_origins",
    "n_origin_blocks",
    "n_series",
    "n_high_weight_units",
    "n_other_units",
    "n_negative_transfer",
    "n_transfer_better",
    "n_ties",
    "negative_transfer_rate",
    "prop_transfer_better",
    "prop_tie",
    "transfer_median_rel_mae",
    "comparator_median_rel_mae",
    "diff_median",
    "diff_mean",
    "diff_q25",
    "diff_q75",
    "diff_iqr",
    "json_n_paired_units",
    "json_negative_transfer_rate",
    "json_prop_units_transfer_better",
    "json_median_paired_diff",
    "n_paired_units_abs_diff",
    "negative_transfer_rate_abs_diff",
    "prop_units_transfer_better_abs_diff",
    "median_paired_diff_abs_diff",
    "accounting_pass",
]

REGIME_SUMMARY_COLUMNS = [
    "pair_id",
    "transfer_config",
    "comparator_config",
    "dimension",
    "level",
    "n_units",
    "n_origins",
    "n_series",
    "n_negative_transfer",
    "n_transfer_better",
    "n_ties",
    "negative_transfer_rate",
    "prop_transfer_better",
    "prop_tie",
    "transfer_median_rel_mae",
    "comparator_median_rel_mae",
    "diff_median",
    "diff_mean",
    "diff_q25",
    "diff_q75",
    "diff_iqr",
]

PER_ORIGIN_SUMMARY_COLUMNS = [
    "pair_id",
    "transfer_config",
    "comparator_config",
    "origin",
    "origin_block",
    "coverage_stratum",
    "n_units",
    "n_series",
    "n_negative_transfer",
    "n_transfer_better",
    "n_ties",
    "negative_transfer_rate",
    "prop_transfer_better",
    "prop_tie",
    "transfer_median_rel_mae",
    "comparator_median_rel_mae",
    "diff_median",
    "diff_mean",
    "diff_q25",
    "diff_q75",
    "diff_iqr",
    "n_high_weight_units",
    "n_other_units",
    "n_high_weight_frozen",
    "n_high_weight_present",
    "n_high_weight_missing",
    "missing_high_weight_tickers",
]

SUBGROUP_SUMMARY_COLUMNS = [
    "pair_id",
    "transfer_config",
    "comparator_config",
    "subgroup",
    "n_units",
    "n_origins",
    "n_series",
    "n_negative_transfer",
    "n_transfer_better",
    "n_ties",
    "negative_transfer_rate",
    "prop_transfer_better",
    "prop_tie",
    "transfer_median_rel_mae",
    "comparator_median_rel_mae",
    "diff_median",
    "diff_mean",
    "diff_q25",
    "diff_q75",
    "diff_iqr",
    "pair_n_high_weight_frozen",
    "pair_n_high_weight_present_distinct",
    "pair_n_high_weight_absent_distinct",
    "pair_n_high_weight_missing_slots",
    "pair_missing_high_weight_tickers",
]

HIGH_WEIGHT_AVAILABILITY_COLUMNS = [
    "pair_id",
    "origin",
    "n_high_weight_frozen",
    "n_high_weight_present",
    "n_high_weight_missing",
    "present_tickers",
    "missing_tickers",
]

ACCOUNTING_COLUMNS = [
    "pair_id",
    "transfer_config",
    "comparator_config",
    "input_csv_path",
    "input_csv_sha256",
    "input_json_path",
    "input_json_sha256",
    "rows_input",
    "units_kept",
    "units_excluded",
    "units_dropped",
    "n_series",
    "n_origins",
    "n_origin_blocks",
    "n_negative_transfer",
    "n_transfer_better",
    "n_ties",
    "max_abs_diff_identity",
    "json_n_paired_units",
    "computed_n_paired_units",
    "n_paired_units_abs_diff",
    "json_negative_transfer_rate",
    "computed_negative_transfer_rate",
    "negative_transfer_rate_abs_diff",
    "json_prop_units_transfer_better",
    "computed_prop_units_transfer_better",
    "prop_units_transfer_better_abs_diff",
    "json_median_paired_diff",
    "computed_median_paired_diff",
    "median_paired_diff_abs_diff",
    "keys_identical_across_pairs",
    "cells_join_origins_checked",
    "cells_join_mismatches",
    "high_weight_missing_ticker_origin_rows",
    "context_rows_present",
    "duplicate_key_rows",
    "missing_value_rows",
    "accounting_pass",
]

FAILURES_COLUMNS = ["pair_id", "stage", "check", "detail"]

TABLE_SPECS = {
    "summary_by_pair.csv": {
        "rows": 2,
        "columns": SUMMARY_BY_PAIR_COLUMNS,
        "key": ["pair_id"],
    },
    "regime_summary.csv": {
        "rows": 16,
        "columns": REGIME_SUMMARY_COLUMNS,
        "key": ["pair_id", "dimension", "level"],
    },
    "per_origin_summary.csv": {
        "rows": 48,
        "columns": PER_ORIGIN_SUMMARY_COLUMNS,
        "key": ["pair_id", "origin"],
    },
    "subgroup_summary.csv": {
        "rows": 4,
        "columns": SUBGROUP_SUMMARY_COLUMNS,
        "key": ["pair_id", "subgroup"],
    },
    "high_weight_availability.csv": {
        "rows": 48,
        "columns": HIGH_WEIGHT_AVAILABILITY_COLUMNS,
        "key": ["pair_id", "origin"],
    },
    "accounting.csv": {
        "rows": 2,
        "columns": ACCOUNTING_COLUMNS,
        "key": ["pair_id"],
    },
    "failures.csv": {
        "rows": 0,
        "columns": FAILURES_COLUMNS,
        "key": ["pair_id", "stage", "check"],
    },
}

NON_CLAIMS = [
    "Post-hoc descriptive analysis of already-observed frozen confirmation pair outcomes (observed at T-012); NOT pre-registered before confirmation results, definitions fixed before this task's computation and never changed after, no confirmatory or new confirmation claim.",
    "No selection, ranking or re-scoring; SELECTED_CONFIG remains seasonal_reg_on and all frozen confirmation results/configs/origins/splits/metrics/exclusions/seeds/sealed bundles are unchanged.",
    "Finite-panel descriptions only: the 11,421 paired units per pair are dependent (498 repeated series, 24 monthly origins with overlapping 365-day horizons, 4 half-year origin blocks); no significance test, nominal-coverage CI, multiplicity claim, causal regime claim, between-regime contrast, difference-in-rates or heterogeneity test.",
    "Only three pre-declared post-hoc outcome-blind regime dimensions (origin_block, coverage_stratum from cells.csv n_units, high_weight_subgroup from frozen HIGH_WEIGHT_STOCKS vs complement); no outcome-derived strata, post-hoc threshold, per-ticker cherry-picking or representative-case selection.",
    "No calibration, coverage, CRPS, PIT, sharpness or interval-validity claim (P2-1 out of scope); no covariance-preservation or joint-vs-marginal claim (P1-3 out of scope); no seed-distribution/seed-variability claim; no PROTOCOL section 11 uncertainty claim; no paper/** or CLAIMS.json edit or claim.",
    "The frozen 12-ticker high-weight list is an approximate, non-point-in-time mega-cap proxy; missing high-weight tickers are recorded per origin and never added, imputed or dropped; observed units only in the subgroup rows.",
    "pair_0 vs pair_1 confounds pooling with the seasonal cap (inherited frozen disclosure; not an identified interaction); diff_mean is tail-sensitive, median/IQR are the primary description.",
    "No new fit/refit, sampler, data fetch, network, GPU, HPC or experiment queue; 37 frozen unavailable tickers remain excluded from the scored panel and the unresolved B-07 cause is not adjudicated here; failures.csv is header-only when zero.",
    "Every number is recomputable from the committed bundle tables and cites the bundle file plus MANIFEST.json sha256; a clone verifies tables/hashes/fixed point from committed frozen inputs.",
]

SEEDS_METADATA = {
    "used": False,
    "base_seed": None,
    "note": (
        "Deterministic offline aggregation of committed paired CSVs; no model "
        "fit, sampler or random number drawn; frozen study/finalist seeds "
        "unchanged and not consumed"
    ),
}

LABELS = {
    "descriptive_only": True,
    "post_hoc": True,
    "outcome_blind_regime_rules": True,
    "new_confirmation_claim": False,
    "selection_or_ranking": False,
    "formal_significance_claim": False,
    "heterogeneity_or_between_regime_contrast_claim": False,
    "uncertainty_or_calibration_claim": False,
    "covariance_claim": False,
    "seed_claim": False,
    "section11_claim": False,
    "paper_claim": False,
    "protocol_amendment": False,
    "fit_or_rescore": False,
    "high_weight_list_not_point_in_time": True,
    "ties_neither_negative_nor_better": True,
}

DEFAULT_COMMAND = (
    "uv run python fixed_case_studies/stocks/11_negative_transfer.py --build"
)

FIXED_POINT_TEXT = (
    "MANIFEST.json + SHA256SUMS. MANIFEST.json hashes every committed bundle "
    "file except README.md (which cites this MANIFEST sha256), MANIFEST.json "
    "itself and SHA256SUMS. SHA256SUMS hashes every file in this directory "
    "except itself, including README.md and MANIFEST.json. A file cannot hash "
    "itself. --check verifies the DESIGN sidecar, frozen input digests, "
    "sealed-JSON/accounting joins, partition sums, byte-identical table "
    "recomputation from committed inputs, regime/pair definitions, "
    "MANIFEST/SHA256SUMS fixed point and README regeneration; any tamper or "
    "mismatch exits non-zero naming the row/cell. A coordinated rewrite of all "
    "tables + MANIFEST + SHA256SUMS + README has the same fixed-point ceiling; "
    "re-running --build and diffing is the control."
)


# ---------------------------------------------------------------------------
# Small deterministic I/O helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _digest_json(payload) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_text(payload) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict) -> None:
    _atomic_write_text(path, _json_text(payload))


def _csv_text(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, lineterminator="\n")


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    _atomic_write_text(path, _csv_text(frame))


def _display_path(path: Path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _main_worktree() -> Path:
    proc = subprocess.run(
        [
            "git",
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    common_dir = proc.stdout.strip()
    return Path(common_dir).parent if common_dir else REPO_ROOT


def _default_artifact_dir() -> Path:
    return _main_worktree() / ".pi" / "artifacts" / "tasks" / TASK_ID


def _fmt(value, digits: int = 6) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(x):
        return "nan"
    return f"{x:.{digits}f}"


# ---------------------------------------------------------------------------
# Frozen input / design verification
# ---------------------------------------------------------------------------


def design_digest(
    design_path: Path = DESIGN_PATH, sidecar_path: Path = DESIGN_SIDECAR
) -> dict:
    if not design_path.exists():
        raise SystemExit(
            f"Refusing: missing frozen design {_display_path(design_path)}"
        )
    if not sidecar_path.exists():
        raise SystemExit(
            f"Refusing: missing design sidecar {_display_path(sidecar_path)}"
        )
    actual = _sha256(design_path)
    parts = sidecar_path.read_text(encoding="utf-8").strip().split()
    if not parts:
        raise SystemExit(
            f"Refusing: empty design sidecar {_display_path(sidecar_path)}"
        )
    stored = parts[0]
    if len(parts) > 1 and Path(parts[1]).name != design_path.name:
        raise SystemExit(
            f"Refusing: design sidecar {_display_path(sidecar_path)} names "
            f"{parts[1]!r}, expected {design_path.name!r}"
        )
    if actual != stored:
        raise SystemExit(
            f"Refusing: DESIGN.md sha256 mismatch at {_display_path(design_path)}: "
            f"actual={actual} DESIGN.sha256={stored}"
        )
    return {
        "path": _display_path(design_path),
        "sha256": actual,
        "sidecar_path": _display_path(sidecar_path),
        "sidecar_sha256": _sha256(sidecar_path),
    }


def verify_origins(origins_path: Path = ORIGINS_PATH) -> dict:
    path = Path(origins_path)
    if not path.exists():
        raise SystemExit(f"Refusing: missing frozen origins {_display_path(path)}")
    actual = _sha256(path)
    if actual != FROZEN_ORIGINS_SHA:
        raise SystemExit(
            f"Refusing: frozen origins sha256 mismatch at {_display_path(path)}: "
            f"actual={actual} expected={FROZEN_ORIGINS_SHA}"
        )
    sidecar = path.with_name("CONFIRMATION_ORIGINS.sha256")
    if not sidecar.exists():
        raise SystemExit(
            f"Refusing: missing origins sidecar {_display_path(sidecar)}"
        )
    side_parts = sidecar.read_text(encoding="utf-8").strip().split()
    if not side_parts or side_parts[0] != actual:
        raise SystemExit(
            f"Refusing: origins sidecar mismatch at {_display_path(sidecar)}: "
            f"actual={actual} sidecar={side_parts[0] if side_parts else None}"
        )
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {
            "origin",
            "horizon_days",
            "window_days",
            "min_train_obs",
            "context",
        }
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise SystemExit(
                f"Refusing: origins header missing columns at {_display_path(path)}"
            )
        rows = list(reader)
    origins = [str(r["origin"]) for r in rows]
    if len(rows) != EXPECTED_ORIGINS or len(set(origins)) != EXPECTED_ORIGINS:
        raise SystemExit(
            f"Refusing: origins must have {EXPECTED_ORIGINS} unique rows, "
            f"got {len(rows)} rows / {len(set(origins))} unique at {_display_path(path)}"
        )
    if origins != sorted(origins):
        raise SystemExit(
            f"Refusing: origins not sorted ascending in {_display_path(path)}"
        )
    for row in rows:
        origin = str(row["origin"])
        if (
            int(row["horizon_days"]) != 365
            or int(row["window_days"]) != 91
            or int(row["min_train_obs"]) != 50
            or str(row["context"]) != "^GSPC"
        ):
            raise SystemExit(
                f"Refusing: frozen origin rule mismatch for cell {origin} in "
                f"{_display_path(path)}"
            )
    return {
        "path": _display_path(path),
        "sha256": actual,
        "sidecar_path": _display_path(sidecar),
        "sidecar_sha256": _sha256(sidecar),
        "origins": origins,
        "rows": len(rows),
    }


def _expected_origin_block(origin: str) -> str:
    text = str(origin)
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        raise SystemExit(f"Refusing: malformed origin date {text!r}")
    year = int(text[:4])
    month = int(text[5:7])
    if not 1 <= month <= 12:
        raise SystemExit(f"Refusing: malformed origin month in {text!r}")
    return f"{year}-H{1 if month <= 6 else 2}"


def _input_specs(confirmation_dir: Path) -> list[dict]:
    conf = Path(confirmation_dir)
    specs = [
        {
            "key": "cells_csv",
            "path": conf / "cells.csv",
            "expected_sha256": FROZEN_CELLS_SHA,
            "role": "confirmation cells.csv",
        },
        {
            "key": "confirmation_manifest_json",
            "path": conf / "MANIFEST.json",
            "expected_sha256": FROZEN_CONFIRMATION_MANIFEST_SHA,
            "role": "confirmation MANIFEST.json",
        },
    ]
    for pair in FROZEN_PAIRS:
        specs.append(
            {
                "key": f"{pair['pair_id']}_csv",
                "path": conf / pair["csv_name"],
                "expected_sha256": pair["csv_sha256"],
                "role": f"{pair['pair_id']} paired CSV",
            }
        )
        specs.append(
            {
                "key": f"{pair['pair_id']}_json",
                "path": conf / pair["json_name"],
                "expected_sha256": pair["json_sha256"],
                "role": f"{pair['pair_id']} paired JSON",
            }
        )
    return specs


def verify_frozen_inputs(
    confirmation_dir: Path = CONFIRMATION_DIR,
    origins_path: Path = ORIGINS_PATH,
    config_path: Path = CONFIG_PATH,
) -> dict:
    conf = Path(confirmation_dir)
    inputs: dict[str, dict] = {}
    for spec in _input_specs(conf):
        path = Path(spec["path"])
        if not path.exists():
            raise SystemExit(
                f"Refusing: missing frozen input {spec['role']} at "
                f"{_display_path(path)}"
            )
        actual = _sha256(path)
        if actual != spec["expected_sha256"]:
            raise SystemExit(
                f"Refusing: frozen input digest mismatch for {spec['role']} at "
                f"{_display_path(path)}: actual={actual} "
                f"expected={spec['expected_sha256']}"
            )
        inputs[spec["key"]] = {
            "path": _display_path(path),
            "sha256": actual,
            "expected_sha256": spec["expected_sha256"],
            "role": spec["role"],
        }
    cfg = Path(config_path)
    if not cfg.exists():
        raise SystemExit(f"Refusing: missing frozen registry {_display_path(cfg)}")
    cfg_sha = _sha256(cfg)
    if cfg_sha != FROZEN_CONFIG_SHA:
        raise SystemExit(
            f"Refusing: frozen registry digest mismatch at {_display_path(cfg)}: "
            f"actual={cfg_sha} expected={FROZEN_CONFIG_SHA}"
        )
    origins_info = verify_origins(Path(origins_path))
    if tuple(
        (str(a), str(b)) for a, b in stock_config.FINALIST_PAIRS
    ) != tuple(
        (p["transfer_config"], p["comparator_config"]) for p in FROZEN_PAIRS
    ):
        raise SystemExit(
            "Refusing: frozen FINALIST_PAIRS mismatch: "
            f"config={stock_config.FINALIST_PAIRS!r} expected="
            f"{[(p['transfer_config'], p['comparator_config']) for p in FROZEN_PAIRS]!r}"
        )
    if len(HIGH_WEIGHT_TICKERS) != 12 or len(set(HIGH_WEIGHT_TICKERS)) != 12:
        raise SystemExit(
            "Refusing: frozen HIGH_WEIGHT_STOCKS must have 12 unique tickers, "
            f"got {HIGH_WEIGHT_TICKERS!r}"
        )
    return {
        "inputs": inputs,
        "config": {
            "path": _display_path(cfg),
            "sha256": cfg_sha,
            "expected_sha256": FROZEN_CONFIG_SHA,
        },
        "origins": origins_info,
        "high_weight_stocks": list(HIGH_WEIGHT_TICKERS),
        "finalist_pairs": [
            {
                "pair_id": p["pair_id"],
                "transfer_config": p["transfer_config"],
                "comparator_config": p["comparator_config"],
            }
            for p in FROZEN_PAIRS
        ],
    }


# ---------------------------------------------------------------------------
# Input loading and validation
# ---------------------------------------------------------------------------


def high_weight_presence(
    series: list[str] | set[str], high_weight_tickers: list[str] | tuple[str, ...]
) -> dict:
    """Deterministic per-origin high-weight presence/missing accounting."""
    frozen = [str(x) for x in high_weight_tickers]
    observed = {str(x) for x in series}
    present = sorted(observed & set(frozen))
    missing = sorted(set(frozen) - observed)
    return {
        "n_high_weight_frozen": len(frozen),
        "n_high_weight_present": len(present),
        "n_high_weight_missing": len(missing),
        "present_tickers": ";".join(present),
        "missing_tickers": ";".join(missing),
    }


def coverage_median(n_units_by_origin: dict[str, int]) -> float:
    """Standard even-n median: mean of the two middle sorted values."""
    values = sorted(int(v) for v in n_units_by_origin.values())
    n = len(values)
    if n == 0:
        raise SystemExit("Refusing: no origins for coverage median")
    if n % 2 == 1:
        return float(values[n // 2])
    return (float(values[n // 2 - 1]) + float(values[n // 2])) / 2.0


def _load_cells(cells_path: Path, origins: list[str]) -> dict:
    path = Path(cells_path)
    if not path.exists():
        raise SystemExit(f"Refusing: missing frozen cell table {_display_path(path)}")
    try:
        cells = pd.read_csv(path, dtype={"config": str, "origin": str})
    except Exception as err:
        raise SystemExit(
            f"Refusing: cannot read frozen cell table {_display_path(path)}: {err}"
        ) from err
    required = [
        "config",
        "origin",
        "n_units",
        "n_excluded",
        "n_failures",
        "median_rel_mae",
    ]
    missing_cols = [c for c in required if c not in cells.columns]
    if missing_cols:
        raise SystemExit(
            f"Refusing: cells.csv missing columns {missing_cols} in {_display_path(path)}"
        )
    expected_configs = sorted(
        {p["transfer_config"] for p in FROZEN_PAIRS}
        | {p["comparator_config"] for p in FROZEN_PAIRS}
    )
    observed_configs = sorted(str(x) for x in cells["config"].unique())
    if observed_configs != expected_configs:
        raise SystemExit(
            f"Refusing: cells.csv configs mismatch in {_display_path(path)}: "
            f"observed={observed_configs} expected={expected_configs}"
        )
    observed_origins = sorted(str(x) for x in cells["origin"].unique())
    if observed_origins != list(origins):
        missing_origins = sorted(set(origins) - set(observed_origins))
        extra_origins = sorted(set(observed_origins) - set(origins))
        raise SystemExit(
            f"Refusing: cells.csv origin coverage mismatch in {_display_path(path)} "
            f"(missing={missing_origins}, extra={extra_origins})"
        )
    if len(cells) != 96:
        raise SystemExit(
            f"Refusing: cells.csv has {len(cells)} rows, expected 96 at "
            f"{_display_path(path)}"
        )
    if cells.duplicated(["origin", "config"]).any():
        dup = cells[cells.duplicated(["origin", "config"], keep=False)].iloc[0]
        raise SystemExit(
            f"Refusing: cells.csv duplicate cell origin={dup['origin']} "
            f"config={dup['config']}"
        )
    for col in ("n_units", "n_excluded", "n_failures", "median_rel_mae"):
        try:
            cells[col] = pd.to_numeric(cells[col], errors="raise")
        except Exception as err:
            raise SystemExit(
                f"Refusing: cells.csv non-numeric column {col} in {_display_path(path)}"
            ) from err
    if cells[["n_units", "n_excluded", "n_failures"]].isna().any().any():
        raise SystemExit(
            f"Refusing: cells.csv has missing accounting values in {_display_path(path)}"
        )
    per_origin_values: dict[str, set[int]] = {}
    for origin in origins:
        sub = cells[cells["origin"] == origin]
        if len(sub) != len(expected_configs):
            raise SystemExit(
                f"Refusing: cells.csv missing config cell for origin {origin}: "
                f"found {len(sub)} rows, expected {len(expected_configs)}"
            )
        per_origin_values[origin] = {int(v) for v in sub["n_units"]}
    for origin, values in per_origin_values.items():
        if len(values) != 1:
            detail = cells[cells["origin"] == origin][
                ["config", "n_units"]
            ].to_dict("records")
            raise SystemExit(
                f"Refusing: cells.csv n_units disagree across configs for origin "
                f"{origin}: {detail}"
            )
    n_units_by_origin = {
        origin: int(next(iter(values)))
        for origin, values in per_origin_values.items()
    }
    min_units = min(n_units_by_origin.values())
    max_units = max(n_units_by_origin.values())
    if (
        min_units != EXPECTED_PER_ORIGIN_MIN
        or max_units != EXPECTED_PER_ORIGIN_MAX
    ):
        raise SystemExit(
            f"Refusing: cells.csv n_units range {min_units}..{max_units} differs "
            f"from frozen {EXPECTED_PER_ORIGIN_MIN}..{EXPECTED_PER_ORIGIN_MAX}"
        )
    for config in expected_configs:
        total = int(cells[cells["config"] == config]["n_units"].sum())
        if total != EXPECTED_UNITS:
            raise SystemExit(
                f"Refusing: cells.csv config {config} n_units sum {total} != "
                f"expected {EXPECTED_UNITS}"
            )
    median_cov = coverage_median(n_units_by_origin)
    strata = {
        origin: (
            "below_median"
            if int(n_units) < median_cov
            else "at_or_above_median"
        )
        for origin, n_units in n_units_by_origin.items()
    }
    counts = Counter(strata.values())
    return {
        "path": _display_path(path),
        "sha256": _sha256(path),
        "frame": cells,
        "rows": len(cells),
        "configs": expected_configs,
        "origins": list(origins),
        "n_units_by_origin": n_units_by_origin,
        "coverage_median": median_cov,
        "coverage_stratum_by_origin": strata,
        "coverage_stratum_origin_counts": {
            "below_median": int(counts.get("below_median", 0)),
            "at_or_above_median": int(counts.get("at_or_above_median", 0)),
        },
        "n_excluded_total": int(cells["n_excluded"].sum()),
        "n_failures_total": int(cells["n_failures"].sum()),
    }


def _load_pair(pair: dict, confirmation_dir: Path, cells_info: dict) -> dict:
    csv_path = Path(confirmation_dir) / pair["csv_name"]
    json_path = Path(confirmation_dir) / pair["json_name"]
    if not csv_path.exists():
        raise SystemExit(
            f"Refusing: missing frozen paired CSV for {pair['pair_id']} at "
            f"{_display_path(csv_path)}"
        )
    if not json_path.exists():
        raise SystemExit(
            f"Refusing: missing frozen paired JSON for {pair['pair_id']} at "
            f"{_display_path(json_path)}"
        )
    try:
        df = pd.read_csv(
            csv_path,
            dtype={"series": str, "origin": str, "origin_block": str},
        )
    except Exception as err:
        raise SystemExit(
            f"Refusing: cannot read paired CSV {_display_path(csv_path)}: {err}"
        ) from err
    required = [
        "series",
        "origin",
        "transfer_rel_mae",
        "no_transfer_rel_mae",
        "diff_rel_mae",
        "origin_block",
    ]
    if list(df.columns) != required:
        raise SystemExit(
            f"Refusing: paired CSV columns changed in {_display_path(csv_path)}: "
            f"observed={list(df.columns)} expected={required}"
        )
    n_expected = int(pair["expected_json_n_paired_units"])
    if len(df) != n_expected:
        raise SystemExit(
            f"Refusing: paired CSV row count mismatch for {pair['pair_id']} at "
            f"{_display_path(csv_path)}: actual={len(df)} expected={n_expected}"
        )
    nan_rows = df[required].isna().any(axis=1)
    if nan_rows.any():
        row = df[nan_rows].iloc[0]
        raise SystemExit(
            f"Refusing: missing value for {pair['pair_id']} row "
            f"{row['series']}/{row['origin']} in {_display_path(csv_path)}"
        )
    empty_rows = (
        df[required]
        .astype(str)
        .apply(lambda col: col.str.strip() == "")
        .any(axis=1)
    )
    if empty_rows.any():
        row = df[empty_rows].iloc[0]
        raise SystemExit(
            f"Refusing: empty value for {pair['pair_id']} row "
            f"{row['series']}/{row['origin']} in {_display_path(csv_path)}"
        )
    dup = df[df.duplicated(["series", "origin"], keep=False)]
    if not dup.empty:
        row = dup.iloc[0]
        raise SystemExit(
            f"Refusing: duplicate key for {pair['pair_id']} row "
            f"{row['series']}/{row['origin']} in {_display_path(csv_path)}"
        )
    for col in ("transfer_rel_mae", "no_transfer_rel_mae", "diff_rel_mae"):
        try:
            df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
        except Exception as err:
            raise SystemExit(
                f"Refusing: non-numeric column {col} for {pair['pair_id']} in "
                f"{_display_path(csv_path)}"
            ) from err
        if not np.isfinite(df[col].to_numpy()).all():
            bad = df.loc[~np.isfinite(df[col].to_numpy())].iloc[0]
            raise SystemExit(
                f"Refusing: non-finite value in {pair['pair_id']} row "
                f"{bad['series']}/{bad['origin']} column {col}"
            )
    identity = (
        df["transfer_rel_mae"] - df["no_transfer_rel_mae"] - df["diff_rel_mae"]
    ).abs()
    max_identity = float(identity.max())
    if max_identity > 1e-12:
        idx = int(identity.idxmax())
        row = df.loc[idx]
        raise SystemExit(
            f"Refusing: diff identity mismatch for {pair['pair_id']} row "
            f"{row['series']}/{row['origin']}: "
            f"transfer-comparator-diff={identity.loc[idx]} > 1e-12"
        )
    forbidden = df[df["series"].isin(CONTEXT_FORBIDDEN)]
    if not forbidden.empty:
        row = forbidden.iloc[0]
        raise SystemExit(
            f"Refusing: context series in paired units for {pair['pair_id']} row "
            f"{row['series']}/{row['origin']}"
        )
    origins = cells_info["origins"]
    if set(df["origin"].unique()) != set(origins):
        missing_o = sorted(set(origins) - set(df["origin"].unique()))
        extra_o = sorted(set(df["origin"].unique()) - set(origins))
        raise SystemExit(
            f"Refusing: origin set mismatch for {pair['pair_id']} "
            f"(missing={missing_o}, extra={extra_o})"
        )
    derived_block = df["origin"].map(_expected_origin_block)
    bad_block = df[df["origin_block"].astype(str) != derived_block.astype(str)]
    if not bad_block.empty:
        row = bad_block.iloc[0]
        raise SystemExit(
            f"Refusing: origin_block mismatch for {pair['pair_id']} row "
            f"{row['series']}/{row['origin']}: committed={row['origin_block']} "
            f"expected={derived_block.loc[row.name]}"
        )
    observed_blocks = sorted(str(x) for x in df["origin_block"].unique())
    if observed_blocks != ORIGIN_BLOCK_LEVELS:
        raise SystemExit(
            f"Refusing: origin block levels mismatch for {pair['pair_id']}: "
            f"observed={observed_blocks} expected={ORIGIN_BLOCK_LEVELS}"
        )
    # Cells join: paired rows per origin must equal cells.csv n_units for both arms.
    counts_by_origin = df.groupby("origin").size().to_dict()
    mismatches = []
    for origin, expected_n in cells_info["n_units_by_origin"].items():
        got = int(counts_by_origin.get(origin, 0))
        if got != int(expected_n):
            mismatches.append(f"{origin}:paired_rows={got}!=cells_n_units={expected_n}")
    if mismatches:
        raise SystemExit(
            f"Refusing: cells join mismatch for {pair['pair_id']}: "
            + "; ".join(mismatches[:6])
        )
    df = df.rename(columns={"no_transfer_rel_mae": "comparator_rel_mae"})
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as err:
        raise SystemExit(
            f"Refusing: cannot parse paired JSON {_display_path(json_path)}: {err}"
        ) from err
    required_json = [
        "n_paired_units",
        "negative_transfer_rate",
        "prop_units_transfer_better",
        "median_paired_diff",
    ]
    missing_json = [k for k in required_json if k not in payload]
    if missing_json:
        raise SystemExit(
            f"Refusing: paired JSON missing fields {missing_json} for "
            f"{pair['pair_id']} at {_display_path(json_path)}"
        )
    if (
        int(payload["n_paired_units"]) != n_expected
        or abs(
            float(payload["negative_transfer_rate"])
            - float(pair["expected_json_negative_transfer_rate"])
        )
        > 1e-12
    ):
        raise SystemExit(
            f"Refusing: committed paired JSON frozen values differ for "
            f"{pair['pair_id']} at {_display_path(json_path)}"
        )
    computed_neg = int((df["diff_rel_mae"] > 0).sum())
    computed_better = int((df["diff_rel_mae"] < 0).sum())
    computed_ties = int((df["diff_rel_mae"] == 0).sum())
    computed_rate = float(computed_neg / len(df))
    computed_better_rate = float(computed_better / len(df))
    computed_median = float(df["diff_rel_mae"].median())
    if int(payload["n_paired_units"]) != len(df):
        raise SystemExit(
            f"Refusing: paired JSON n_paired_units mismatch for {pair['pair_id']}: "
            f"json={payload['n_paired_units']} computed={len(df)}"
        )
    if abs(computed_rate - float(payload["negative_transfer_rate"])) > 1e-12:
        raise SystemExit(
            f"Refusing: paired JSON negative_transfer_rate mismatch for "
            f"{pair['pair_id']}: json={payload['negative_transfer_rate']!r} "
            f"computed={computed_rate!r}"
        )
    if (
        abs(
            computed_better_rate
            - float(payload["prop_units_transfer_better"])
        )
        > 1e-12
    ):
        raise SystemExit(
            f"Refusing: paired JSON prop_units_transfer_better mismatch for "
            f"{pair['pair_id']}: json={payload['prop_units_transfer_better']!r} "
            f"computed={computed_better_rate!r}"
        )
    if abs(computed_median - float(payload["median_paired_diff"])) > 1e-12:
        raise SystemExit(
            f"Refusing: paired JSON median_paired_diff mismatch for "
            f"{pair['pair_id']}: json={payload['median_paired_diff']!r} "
            f"computed={computed_median!r}"
        )
    return {
        "pair_id": pair["pair_id"],
        "transfer_config": pair["transfer_config"],
        "comparator_config": pair["comparator_config"],
        "csv_path": _display_path(csv_path),
        "csv_sha256": _sha256(csv_path),
        "json_path": _display_path(json_path),
        "json_sha256": _sha256(json_path),
        "frame": df,
        "json": payload,
        "n_units": len(df),
        "n_series": int(df["series"].nunique()),
        "n_origins": int(df["origin"].nunique()),
        "n_origin_blocks": int(df["origin_block"].nunique()),
        "n_negative_transfer": computed_neg,
        "n_transfer_better": computed_better,
        "n_ties": computed_ties,
        "negative_transfer_rate": computed_rate,
        "prop_transfer_better": computed_better_rate,
        "prop_tie": float(computed_ties / len(df)),
        "max_abs_diff_identity": max_identity,
    }


def _load_all_inputs(
    confirmation_dir: Path = CONFIRMATION_DIR,
    origins_path: Path = ORIGINS_PATH,
    config_path: Path = CONFIG_PATH,
) -> dict:
    verified = verify_frozen_inputs(
        confirmation_dir=confirmation_dir,
        origins_path=origins_path,
        config_path=config_path,
    )
    origins = verified["origins"]["origins"]
    cells_info = _load_cells(Path(confirmation_dir) / "cells.csv", origins)
    pairs = []
    for pair in FROZEN_PAIRS:
        loaded = _load_pair(pair, Path(confirmation_dir), cells_info)
        if loaded["n_series"] != EXPECTED_SERIES:
            raise SystemExit(
                f"Refusing: series count mismatch for {pair['pair_id']}: "
                f"actual={loaded['n_series']} expected={EXPECTED_SERIES}"
            )
        if loaded["n_origins"] != EXPECTED_ORIGINS:
            raise SystemExit(
                f"Refusing: origin count mismatch for {pair['pair_id']}: "
                f"actual={loaded['n_origins']} expected={EXPECTED_ORIGINS}"
            )
        if loaded["n_origin_blocks"] != EXPECTED_ORIGIN_BLOCKS:
            raise SystemExit(
                f"Refusing: origin block count mismatch for {pair['pair_id']}: "
                f"actual={loaded['n_origin_blocks']} expected={EXPECTED_ORIGIN_BLOCKS}"
            )
        pairs.append(loaded)
    key_sets = []
    for loaded in pairs:
        df = loaded["frame"]
        key_sets.append(set(zip(df["series"].astype(str), df["origin"].astype(str))))
    keys_identical = len(key_sets) == 2 and key_sets[0] == key_sets[1]
    if not keys_identical:
        only_0 = sorted(key_sets[0] - key_sets[1])[:3]
        only_1 = sorted(key_sets[1] - key_sets[0])[:3]
        raise SystemExit(
            f"Refusing: paired keys differ across pairs "
            f"(only_pair_0={only_0}, only_pair_1={only_1})"
        )
    return {
        "verified": verified,
        "cells": cells_info,
        "pairs": pairs,
        "keys_identical": bool(keys_identical),
        "high_weight_tickers": list(HIGH_WEIGHT_TICKERS),
    }


# ---------------------------------------------------------------------------
# Table computation
# ---------------------------------------------------------------------------


def _stats(sub: pd.DataFrame) -> dict:
    n_units = len(sub)
    if n_units == 0:
        return {
            "n_units": 0,
            "n_origins": 0,
            "n_series": 0,
            "n_negative_transfer": 0,
            "n_transfer_better": 0,
            "n_ties": 0,
            "negative_transfer_rate": float("nan"),
            "prop_transfer_better": float("nan"),
            "prop_tie": float("nan"),
            "transfer_median_rel_mae": float("nan"),
            "comparator_median_rel_mae": float("nan"),
            "diff_median": float("nan"),
            "diff_mean": float("nan"),
            "diff_q25": float("nan"),
            "diff_q75": float("nan"),
            "diff_iqr": float("nan"),
        }
    diff = sub["diff_rel_mae"].astype(float)
    n_neg = int((diff > 0).sum())
    n_better = int((diff < 0).sum())
    n_ties = int((diff == 0).sum())
    q25 = float(diff.quantile(0.25))
    q75 = float(diff.quantile(0.75))
    return {
        "n_units": n_units,
        "n_origins": int(sub["origin"].nunique()),
        "n_series": int(sub["series"].nunique()),
        "n_negative_transfer": n_neg,
        "n_transfer_better": n_better,
        "n_ties": n_ties,
        "negative_transfer_rate": float(n_neg / n_units),
        "prop_transfer_better": float(n_better / n_units),
        "prop_tie": float(n_ties / n_units),
        "transfer_median_rel_mae": float(sub["transfer_rel_mae"].median()),
        "comparator_median_rel_mae": float(sub["comparator_rel_mae"].median()),
        "diff_median": float(diff.median()),
        "diff_mean": float(diff.mean()),
        "diff_q25": q25,
        "diff_q75": q75,
        "diff_iqr": float(q75 - q25),
    }


def _compute_tables(context: dict) -> dict:
    cells = context["cells"]
    pairs = context["pairs"]
    high_weight = context["high_weight_tickers"]
    origins = list(cells["origins"])
    strata = cells["coverage_stratum_by_origin"]
    summary_rows = []
    regime_rows = []
    per_origin_rows = []
    subgroup_rows = []
    availability_rows = []
    accounting_rows = []
    accounting_pass_all = True

    for pair in pairs:
        df = pair["frame"]
        pid = pair["pair_id"]
        tc = pair["transfer_config"]
        cc = pair["comparator_config"]
        base = {"pair_id": pid, "transfer_config": tc, "comparator_config": cc}
        stats = _stats(df)
        hw_mask = df["series"].isin(high_weight)
        hw_units = int(hw_mask.sum())
        other_units = int((~hw_mask).sum())
        js = pair["json"]
        n_paired_abs = abs(len(df) - int(js["n_paired_units"]))
        rate_abs = abs(float(stats["negative_transfer_rate"]) - float(js["negative_transfer_rate"]))
        prop_abs = abs(
            float(stats["prop_transfer_better"])
            - float(js["prop_units_transfer_better"])
        )
        median_abs = abs(
            float(stats["diff_median"]) - float(js["median_paired_diff"])
        )
        pair_pass = (
            n_paired_abs == 0
            and rate_abs <= 1e-12
            and prop_abs <= 1e-12
            and median_abs <= 1e-12
        )
        summary_rows.append(
            {
                **base,
                **stats,
                "n_origin_blocks": int(df["origin_block"].nunique()),
                "n_high_weight_units": hw_units,
                "n_other_units": other_units,
                "json_n_paired_units": int(js["n_paired_units"]),
                "json_negative_transfer_rate": float(js["negative_transfer_rate"]),
                "json_prop_units_transfer_better": float(
                    js["prop_units_transfer_better"]
                ),
                "json_median_paired_diff": float(js["median_paired_diff"]),
                "n_paired_units_abs_diff": int(n_paired_abs),
                "negative_transfer_rate_abs_diff": float(rate_abs),
                "prop_units_transfer_better_abs_diff": float(prop_abs),
                "median_paired_diff_abs_diff": float(median_abs),
                "accounting_pass": bool(pair_pass),
            }
        )

        # Regime dimensions (order pair, dimension, level).
        regime_subsets = [
            (
                "origin_block",
                ORIGIN_BLOCK_LEVELS,
                lambda frame, level: frame["origin_block"].astype(str) == level,
            ),
            (
                "coverage_stratum",
                COVERAGE_LEVELS,
                lambda frame, level: frame["origin"].map(strata).astype(str) == level,
            ),
            (
                "high_weight_subgroup",
                HIGH_WEIGHT_LEVELS,
                lambda frame, level: (
                    frame["series"].isin(high_weight)
                    if level == "high_weight"
                    else ~frame["series"].isin(high_weight)
                ),
            ),
        ]
        for dimension, levels, mask_fn in regime_subsets:
            for level in levels:
                sub = df[mask_fn(df, level)]
                regime_rows.append(
                    {
                        **base,
                        "dimension": dimension,
                        "level": level,
                        **_stats(sub),
                    }
                )

        # Per-origin table and availability.
        for origin in origins:
            sub = df[df["origin"].astype(str) == origin]
            if sub.empty:
                raise SystemExit(
                    f"Refusing: missing paired cell for {pid} origin {origin}"
                )
            block = str(sub["origin_block"].iloc[0])
            presence = high_weight_presence(sub["series"].tolist(), high_weight)
            hw_n = int(sub["series"].isin(high_weight).sum())
            per_origin_rows.append(
                {
                    **base,
                    "origin": origin,
                    "origin_block": block,
                    "coverage_stratum": strata[origin],
                    **_stats(sub),
                    "n_high_weight_units": hw_n,
                    "n_other_units": int(len(sub) - hw_n),
                    "n_high_weight_frozen": presence["n_high_weight_frozen"],
                    "n_high_weight_present": presence["n_high_weight_present"],
                    "n_high_weight_missing": presence["n_high_weight_missing"],
                    "missing_high_weight_tickers": presence["missing_tickers"],
                }
            )
            availability_rows.append(
                {
                    "pair_id": pid,
                    "origin": origin,
                    **presence,
                }
            )

        # Subgroup table (pair-level missing ticker accounting on every row).
        observed_series = set(df["series"].astype(str))
        frozen_set = set(high_weight)
        present_distinct = sorted(observed_series & frozen_set)
        absent_distinct = sorted(frozen_set - observed_series)
        missing_slots = 0
        missing_distinct: set[str] = set()
        for origin in origins:
            sub = df[df["origin"].astype(str) == origin]
            presence = high_weight_presence(sub["series"].tolist(), high_weight)
            missing_slots += int(presence["n_high_weight_missing"])
            if presence["missing_tickers"]:
                missing_distinct.update(presence["missing_tickers"].split(";"))
        pair_missing_tickers = ";".join(sorted(missing_distinct))
        for subgroup, mask in (
            ("high_weight", df["series"].isin(high_weight)),
            ("other", ~df["series"].isin(high_weight)),
        ):
            sub = df[mask]
            subgroup_rows.append(
                {
                    **base,
                    "subgroup": subgroup,
                    **_stats(sub),
                    "pair_n_high_weight_frozen": len(high_weight),
                    "pair_n_high_weight_present_distinct": len(present_distinct),
                    "pair_n_high_weight_absent_distinct": len(absent_distinct),
                    "pair_n_high_weight_missing_slots": int(missing_slots),
                    "pair_missing_high_weight_tickers": pair_missing_tickers,
                }
            )

        # Accounting row.
        cells_excluded = int(cells["frame"]["n_excluded"].sum())
        cells_failures = int(cells["frame"]["n_failures"].sum())
        accounting_rows.append(
            {
                **base,
                "input_csv_path": pair["csv_path"],
                "input_csv_sha256": pair["csv_sha256"],
                "input_json_path": pair["json_path"],
                "input_json_sha256": pair["json_sha256"],
                "rows_input": len(df),
                "units_kept": len(df),
                "units_excluded": 0,
                "units_dropped": 0,
                "n_series": pair["n_series"],
                "n_origins": pair["n_origins"],
                "n_origin_blocks": pair["n_origin_blocks"],
                "n_negative_transfer": pair["n_negative_transfer"],
                "n_transfer_better": pair["n_transfer_better"],
                "n_ties": pair["n_ties"],
                "max_abs_diff_identity": float(pair["max_abs_diff_identity"]),
                "json_n_paired_units": int(js["n_paired_units"]),
                "computed_n_paired_units": len(df),
                "n_paired_units_abs_diff": int(n_paired_abs),
                "json_negative_transfer_rate": float(js["negative_transfer_rate"]),
                "computed_negative_transfer_rate": float(
                    stats["negative_transfer_rate"]
                ),
                "negative_transfer_rate_abs_diff": float(rate_abs),
                "json_prop_units_transfer_better": float(
                    js["prop_units_transfer_better"]
                ),
                "computed_prop_units_transfer_better": float(
                    stats["prop_transfer_better"]
                ),
                "prop_units_transfer_better_abs_diff": float(prop_abs),
                "json_median_paired_diff": float(js["median_paired_diff"]),
                "computed_median_paired_diff": float(stats["diff_median"]),
                "median_paired_diff_abs_diff": float(median_abs),
                "keys_identical_across_pairs": bool(context["keys_identical"]),
                "cells_join_origins_checked": len(origins),
                "cells_join_mismatches": 0,
                "high_weight_missing_ticker_origin_rows": int(missing_slots),
                "context_rows_present": 0,
                "duplicate_key_rows": 0,
                "missing_value_rows": 0,
                "accounting_pass": bool(pair_pass and cells_excluded == 0 and cells_failures == 0),
            }
        )
        accounting_pass_all &= bool(pair_pass)

    tables = {
        "summary_by_pair": pd.DataFrame(summary_rows, columns=SUMMARY_BY_PAIR_COLUMNS),
        "regime_summary": pd.DataFrame(regime_rows, columns=REGIME_SUMMARY_COLUMNS),
        "per_origin_summary": pd.DataFrame(
            per_origin_rows, columns=PER_ORIGIN_SUMMARY_COLUMNS
        ),
        "subgroup_summary": pd.DataFrame(
            subgroup_rows, columns=SUBGROUP_SUMMARY_COLUMNS
        ),
        "high_weight_availability": pd.DataFrame(
            availability_rows, columns=HIGH_WEIGHT_AVAILABILITY_COLUMNS
        ),
        "accounting": pd.DataFrame(accounting_rows, columns=ACCOUNTING_COLUMNS),
        "failures": pd.DataFrame(columns=FAILURES_COLUMNS),
    }
    _validate_tables(tables, context)
    if not accounting_pass_all:
        raise SystemExit("Refusing: accounting_pass is not true for every pair")
    return tables


def _validate_tables(tables: dict, context: dict) -> None:
    key_to_file = {
        "summary_by_pair": "summary_by_pair.csv",
        "regime_summary": "regime_summary.csv",
        "per_origin_summary": "per_origin_summary.csv",
        "subgroup_summary": "subgroup_summary.csv",
        "high_weight_availability": "high_weight_availability.csv",
        "accounting": "accounting.csv",
        "failures": "failures.csv",
    }
    # Shape / column / row count.
    for name, frame in tables.items():
        filename = key_to_file[name]
        spec = TABLE_SPECS[filename]
        if list(frame.columns) != list(spec["columns"]):
            raise SystemExit(
                f"Refusing: table {filename} columns mismatch: "
                f"observed={list(frame.columns)} expected={spec['columns']}"
            )
        if len(frame) != spec["rows"]:
            raise SystemExit(
                f"Refusing: table {filename} row count mismatch: "
                f"observed={len(frame)} expected={spec['rows']}"
            )
    summary = tables["summary_by_pair"]
    regime = tables["regime_summary"]
    per_origin = tables["per_origin_summary"]
    subgroup = tables["subgroup_summary"]
    accounting = tables["accounting"]
    # Every row's partition identity.
    for table_name, frame in (
        ("summary_by_pair", summary),
        ("regime_summary", regime),
        ("per_origin_summary", per_origin),
        ("subgroup_summary", subgroup),
    ):
        for _, row in frame.iterrows():
            key = "/".join(
                str(row.get(k))
                for k in TABLE_SPECS[key_to_file[table_name]]["key"]
            )
            for col in ("n_units", "n_negative_transfer", "n_transfer_better", "n_ties"):
                if pd.isna(row[col]):
                    raise SystemExit(
                        f"Refusing: partition gate NaN at {table_name} row {key} column {col}"
                    )
            total = (
                int(row["n_negative_transfer"])
                + int(row["n_transfer_better"])
                + int(row["n_ties"])
            )
            if total != int(row["n_units"]):
                raise SystemExit(
                    f"Refusing: partition gate failed at {table_name} row {key}: "
                    f"n_negative_transfer+n_transfer_better+n_ties={total} "
                    f"!= n_units={int(row['n_units'])}"
                )
            if abs(float(row["negative_transfer_rate"]) - int(row["n_negative_transfer"]) / int(row["n_units"])) > 1e-12:
                raise SystemExit(
                    f"Refusing: rate identity failed at {table_name} row {key} "
                    "column negative_transfer_rate"
                )
    # Per-pair partition sums for each dimension and overall = level sums.
    for pair in FROZEN_PAIRS:
        pid = pair["pair_id"]
        srow = summary[summary["pair_id"] == pid]
        if len(srow) != 1:
            raise SystemExit(f"Refusing: summary_by_pair missing row {pid}")
        srow = srow.iloc[0]
        if int(srow["n_units"]) != EXPECTED_UNITS:
            raise SystemExit(
                f"Refusing: partition gate failed for {pid}: summary n_units="
                f"{int(srow['n_units'])} != {EXPECTED_UNITS}"
            )
        for dimension in DIMENSION_ORDER:
            sub = regime[
                (regime["pair_id"] == pid) & (regime["dimension"] == dimension)
            ]
            if sub.empty:
                raise SystemExit(
                    f"Refusing: missing regime rows for {pid}/{dimension}"
                )
            total = int(sub["n_units"].sum())
            if total != int(srow["n_units"]):
                raise SystemExit(
                    f"Refusing: partition gate failed for {pid} dimension "
                    f"{dimension}: level n_units sum={total} != overall={int(srow['n_units'])}"
                )
            for col in ("n_negative_transfer", "n_transfer_better", "n_ties"):
                total_col = int(sub[col].sum())
                if total_col != int(srow[col]):
                    raise SystemExit(
                        f"Refusing: partition gate failed for {pid} dimension "
                        f"{dimension} column {col}: level sum={total_col} "
                        f"!= overall={int(srow[col])}"
                    )
        por = per_origin[per_origin["pair_id"] == pid]
        if int(por["n_units"].sum()) != int(srow["n_units"]):
            raise SystemExit(
                f"Refusing: per-origin partition failed for {pid}: sum="
                f"{int(por['n_units'].sum())} != overall={int(srow['n_units'])}"
            )
        for origin, expected_n in context["cells"]["n_units_by_origin"].items():
            row = por[por["origin"] == origin]
            if len(row) != 1:
                raise SystemExit(
                    f"Refusing: per_origin_summary missing cell {pid}/{origin}"
                )
            if int(row.iloc[0]["n_units"]) != int(expected_n):
                raise SystemExit(
                    f"Refusing: cells join mismatch at per_origin_summary row "
                    f"{pid}/{origin}: n_units={int(row.iloc[0]['n_units'])} "
                    f"!= cells.csv n_units={int(expected_n)}"
                )
        ss = subgroup[subgroup["pair_id"] == pid]
        if int(ss["n_units"].sum()) != int(srow["n_units"]):
            raise SystemExit(
                f"Refusing: subgroup partition failed for {pid}: sum="
                f"{int(ss['n_units'].sum())} != overall={int(srow['n_units'])}"
            )
        arow = accounting[accounting["pair_id"] == pid]
        if len(arow) != 1 or not bool(arow.iloc[0]["accounting_pass"]):
            raise SystemExit(f"Refusing: accounting row failed for {pid}")
    if not bool(tables["failures"].empty):
        raise SystemExit("Refusing: failures table must be empty (header-only)")


def build_tables(
    confirmation_dir: Path = CONFIRMATION_DIR,
    origins_path: Path = ORIGINS_PATH,
    config_path: Path = CONFIG_PATH,
) -> dict:
    context = _load_all_inputs(
        confirmation_dir=confirmation_dir,
        origins_path=origins_path,
        config_path=config_path,
    )
    return _compute_tables(context)


# ---------------------------------------------------------------------------
# Plan (no regime results)
# ---------------------------------------------------------------------------


def build_plan(
    confirmation_dir: Path = CONFIRMATION_DIR,
    origins_path: Path = ORIGINS_PATH,
    config_path: Path = CONFIG_PATH,
) -> dict:
    verified = verify_frozen_inputs(
        confirmation_dir=confirmation_dir,
        origins_path=origins_path,
        config_path=config_path,
    )
    design = design_digest()
    pairs = [
        {
            "pair_id": p["pair_id"],
            "transfer_config": p["transfer_config"],
            "comparator_config": p["comparator_config"],
            "csv_path": verified["inputs"][f"{p['pair_id']}_csv"]["path"],
            "csv_sha256": verified["inputs"][f"{p['pair_id']}_csv"]["sha256"],
            "json_path": verified["inputs"][f"{p['pair_id']}_json"]["path"],
            "json_sha256": verified["inputs"][f"{p['pair_id']}_json"]["sha256"],
            "expected_json_n_paired_units": p["expected_json_n_paired_units"],
            "expected_json_negative_transfer_rate": p[
                "expected_json_negative_transfer_rate"
            ],
        }
        for p in FROZEN_PAIRS
    ]
    tags = []
    for p in FROZEN_PAIRS:
        tags.append(p["pair_id"])
        for d in REGIME_DEFINITIONS:
            for level in d["levels"]:
                tags.append(f"{p['pair_id']}:{d['dimension']}:{level}")
    return {
        "schema": "vangja-negative-transfer-plan-1.0",
        "task_id": TASK_ID,
        "study": STUDY,
        "stage": STAGE,
        "analysis_kind": ANALYSIS_KIND,
        "base_sha": TASK_BASE_SHA,
        "branch": TASK_BRANCH,
        "design": design,
        "pairs": pairs,
        "regime_dimensions": REGIME_DEFINITIONS,
        "tags": tags,
        "inputs": {
            **{k: {"path": v["path"], "sha256": v["sha256"], "role": v["role"]} for k, v in verified["inputs"].items()},
            "config": {
                "path": verified["config"]["path"],
                "sha256": verified["config"]["sha256"],
            },
            "confirmation_origins": {
                "path": verified["origins"]["path"],
                "sha256": verified["origins"]["sha256"],
                "sidecar_path": verified["origins"]["sidecar_path"],
                "sidecar_sha256": verified["origins"]["sidecar_sha256"],
                "origins": verified["origins"]["origins"],
            },
            "high_weight_stocks": verified["high_weight_stocks"],
        },
        "expected_tables": {
            name: {
                "rows": spec["rows"],
                "key": list(spec["key"]),
                "columns": list(spec["columns"]),
            }
            for name, spec in TABLE_SPECS.items()
        },
        "expected_counts": {
            "pairs": len(FROZEN_PAIRS),
            "rows_per_pair": EXPECTED_UNITS,
            "series": EXPECTED_SERIES,
            "origins": EXPECTED_ORIGINS,
            "origin_blocks": EXPECTED_ORIGIN_BLOCKS,
            "origin_block_levels": list(ORIGIN_BLOCK_LEVELS),
            "exclusions": 0,
            "drops": 0,
        },
        "expected_regime_count": len(FROZEN_PAIRS)
        * sum(len(d["levels"]) for d in REGIME_DEFINITIONS),
        "no_regime_results_computed": True,
        "labels": LABELS,
        "non_claims": NON_CLAIMS,
    }


def plan_manifest(plan: dict, plan_sha256: str = "") -> dict:
    verified_design = plan["design"]
    return {
        "schema": "vangja-negative-transfer-plan-manifest-1.0",
        "task_id": TASK_ID,
        "study": STUDY,
        "stage": STAGE,
        "design": verified_design,
        "plan_digest": _digest_json(plan),
        "plan_sha256": plan_sha256,
        "code": {
            "stage_sha256": _sha256(STAGE_PATH),
            "config_sha256": _sha256(CONFIG_PATH),
            "config_sha256_expected": FROZEN_CONFIG_SHA,
            "common_sha256": _sha256(COMMON_PATH),
        },
        "pairs": plan["pairs"],
        "regime_dimensions": plan["regime_dimensions"],
        "expected_tables": plan["expected_tables"],
        "expected_counts": plan["expected_counts"],
        "labels": plan["labels"],
        "no_regime_results_computed": True,
    }


def write_plan(
    out_dir: Path | None = None,
    confirmation_dir: Path = CONFIRMATION_DIR,
    origins_path: Path = ORIGINS_PATH,
    config_path: Path = CONFIG_PATH,
) -> dict:
    plan_dir = Path(out_dir) if out_dir is not None else _default_artifact_dir() / "plan"
    plan = build_plan(
        confirmation_dir=confirmation_dir,
        origins_path=origins_path,
        config_path=config_path,
    )
    plan_dir.mkdir(parents=True, exist_ok=True)
    plan_path = plan_dir / "plan.json"
    _atomic_write_json(plan_path, plan)
    manifest = plan_manifest(plan, _sha256(plan_path))
    manifest_path = plan_dir / "plan_manifest.json"
    _atomic_write_json(manifest_path, manifest)
    print(
        f"[plan] {len(plan['pairs'])} pairs, "
        f"{len(plan['regime_dimensions'])} regime dimensions -> {plan_path}"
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
# Manifest / README / bundle build
# ---------------------------------------------------------------------------


def _manifest(
    context: dict,
    tables: dict,
    *,
    design: dict,
    command: str,
) -> dict:
    verified = context["verified"]
    cells = context["cells"]
    summary = tables["summary_by_pair"]
    regime = tables["regime_summary"]
    failures = tables["failures"]
    pair_defs = []
    for pair in context["pairs"]:
        js = pair["json"]
        pair_defs.append(
            {
                "pair_id": pair["pair_id"],
                "transfer_config": pair["transfer_config"],
                "comparator_config": pair["comparator_config"],
                "csv_path": pair["csv_path"],
                "csv_sha256": pair["csv_sha256"],
                "json_path": pair["json_path"],
                "json_sha256": pair["json_sha256"],
                "json_n_paired_units": int(js["n_paired_units"]),
                "json_negative_transfer_rate": float(
                    js["negative_transfer_rate"]
                ),
                "json_prop_units_transfer_better": float(
                    js["prop_units_transfer_better"]
                ),
                "json_median_paired_diff": float(js["median_paired_diff"]),
            }
        )
    hw_by_pair = {}
    for pair in context["pairs"]:
        pid = pair["pair_id"]
        sub = tables["subgroup_summary"][tables["subgroup_summary"]["pair_id"] == pid]
        row = sub.iloc[0]
        hw_by_pair[pid] = {
            "present_distinct": int(row["pair_n_high_weight_present_distinct"]),
            "absent_distinct": int(row["pair_n_high_weight_absent_distinct"]),
            "missing_slots": int(row["pair_n_high_weight_missing_slots"]),
            "missing_tickers": str(row["pair_missing_high_weight_tickers"]),
        }
    counts = {
        "pairs": len(context["pairs"]),
        "units_per_pair": EXPECTED_UNITS,
        "units_total": int(sum(p["n_units"] for p in context["pairs"])),
        "series_per_pair": EXPECTED_SERIES,
        "origins": EXPECTED_ORIGINS,
        "origin_blocks": EXPECTED_ORIGIN_BLOCKS,
        "exclusions": 0,
        "drops": 0,
        "input_rows_total": int(sum(p["n_units"] for p in context["pairs"])),
        "table_rows": {
            name: len(frame) for name, frame in sorted(tables.items())
        },
        "regime_rows": len(regime),
        "summary_rows": len(summary),
        "failures": len(failures),
        "cells_join_origins_checked": EXPECTED_ORIGINS,
        "high_weight_units_per_pair": int(
            summary.iloc[0]["n_high_weight_units"]
        ),
        "other_units_per_pair": int(summary.iloc[0]["n_other_units"]),
    }
    counts["high_weight_missing_slots_total"] = int(
        sum(v["missing_slots"] for v in hw_by_pair.values())
    )
    return {
        "schema": "vangja-negative-transfer-manifest-1.0",
        "task_id": TASK_ID,
        "study": STUDY,
        "stage": STAGE,
        "analysis_kind": ANALYSIS_KIND,
        "base_sha": TASK_BASE_SHA,
        "code_head_sha": common.commit_sha(REPO_ROOT),
        "branch": TASK_BRANCH,
        "command": command,
        "environment": {
            **common.environment_info(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "uv_lock_sha256": (
                _sha256(REPO_ROOT / "uv.lock")
                if (REPO_ROOT / "uv.lock").exists()
                else None
            ),
        },
        "design": design,
        "config_sha256": verified["config"]["sha256"],
        "config_sha256_expected": FROZEN_CONFIG_SHA,
        "inputs": {
            **verified["inputs"],
            "config": verified["config"],
            "confirmation_origins": verified["origins"],
            "high_weight_stocks": verified["high_weight_stocks"],
            "cells": {
                "path": cells["path"],
                "sha256": cells["sha256"],
                "rows": cells["rows"],
                "configs": cells["configs"],
                "origins": cells["origins"],
                "n_units_by_origin": cells["n_units_by_origin"],
                "n_excluded_total": cells["n_excluded_total"],
                "n_failures_total": cells["n_failures_total"],
                "coverage_median": cells["coverage_median"],
                "coverage_stratum_by_origin": cells["coverage_stratum_by_origin"],
                "coverage_stratum_origin_counts": cells[
                    "coverage_stratum_origin_counts"
                ],
            },
        },
        "pairs": pair_defs,
        "regime_definitions": REGIME_DEFINITIONS,
        "regime_dimensions": list(DIMENSION_ORDER),
        "high_weight_accounting": hw_by_pair,
        "labels": dict(LABELS),
        "seeds": dict(SEEDS_METADATA),
        "counts": counts,
        "non_claims": list(NON_CLAIMS),
        "failures": {
            "file": "failures.csv",
            "rows": len(failures),
            "reported_not_dropped": True,
        },
        "fixed_point": FIXED_POINT_TEXT,
    }


def _readme_text(
    tables: dict,
    manifest: dict,
    manifest_sha: str,
) -> str:
    summary = tables["summary_by_pair"]
    regime = tables["regime_summary"]
    subgroup = tables["subgroup_summary"]
    availability = tables["high_weight_availability"]
    design_sha = manifest["design"]["sha256"]
    lines = [
        "# Negative-transfer regimes — frozen confirmation finalist pairs (T-032 / PLAN P1-6)",
        "",
        "**Post-hoc descriptive analysis of already-observed frozen confirmation",
        "outcomes (observed at T-012); definitions fixed before this task's",
        "computation. No new fit, refit, re-scoring, selection or ranking.**",
        "",
        f"MANIFEST.json sha256: `{manifest_sha}`. Every number below is",
        "recomputable from the committed CSV tables in this directory and cites its",
        "source file; MANIFEST.json records their digests and the code/design/input",
        "provenance. MANIFEST.json hashes the tables and not this README (this README",
        "cites the MANIFEST sha); SHA256SUMS covers every file including this README",
        "and MANIFEST.json; --check verifies the fixed point.",
        "",
        "## Reproduce and verify",
        "",
        "```bash",
        "uv run python fixed_case_studies/stocks/11_negative_transfer.py --plan",
        "uv run python fixed_case_studies/stocks/11_negative_transfer.py --build",
        "uv run python fixed_case_studies/stocks/11_negative_transfer.py --check",
        "```",
        "",
        "`--plan` computes no regime result and writes a deterministic plan JSON +",
        "plan manifest. `--build`/`--collect` recomputes all tables from the committed",
        "frozen paired CSVs/JSONs, cells.csv, origins and registry after verifying",
        "their sha256 and the DESIGN sidecar; it writes this thin bundle only (no raw",
        "paired CSV/payload copy, no results tree, no network, no sampler, no fit).",
        "`--check` re-verifies the design sidecar, frozen inputs, accounting/partition",
        "joins, byte-identical table recomputation, definitions and MANIFEST/SHA256SUMS",
        "fixed point, naming the row/cell on mismatch.",
        "",
        "## What was run",
        "",
        "- **Design:** post-hoc descriptive pre-declared outcome-blind regime rules,",
        f"  DESIGN.md sha256 `{design_sha}` (committed before any regime table).",
        "- **Pairs (fixed to `config.py:254-257` FINALIST_PAIRS):**",
        "  `pair_0` = `seasonal_reg_on` (transfer) vs `no_transfer` (comparator);",
        "  `pair_1` = `transfer_only` (transfer) vs `target_only` (comparator).",
        "- **Inputs (read-only, sha256-verified):** committed",
        "  `confirmation/paired_confirmation*.csv` (11,421 rows each; 498 series, 24",
        "  origins, 4 half-year origin blocks), the two committed paired JSONs,",
        "  `confirmation/cells.csv` (96 cells, 471-479 units per origin), frozen",
        "  confirmation origins and frozen `stocks/config.py`.",
        "- **Accounting:** 11,421 paired units per pair kept, 0 excluded, 0 dropped,",
        "  0 ties, 0 duplicate keys, 0 missing values, 0 context rows; the joined",
        "  rates reproduce both sealed JSONs to <=1e-12 (`summary_by_pair.csv`,",
        "  `accounting.csv`). No raw paired CSV or payload is committed.",
        "- **Failed rows:** 0; `failures.csv` is header-only.",
        "- **Seeds:** none drawn or consumed (`MANIFEST.json` `seeds.used=false`,",
        "  `base_seed=null`); deterministic offline aggregation only.",
        "- **No new fit/refit/sampler, no data fetch, no network, no GPU/HPC, no",
        "  experiment queue, no results tree, no frozen-file edit, no paper/** or",
        "  CLAIMS.json edit.**",
        "",
        "## Observed rates (source: `summary_by_pair.csv`)",
        "",
        "| pair | transfer vs comparator | n units | n series | n origins | negative-transfer rate (diff>0) | transfer better (diff<0) | ties | transfer median Rel-MAE | comparator median Rel-MAE | diff median | diff mean (tail-sensitive) | diff Q25-Q75 (IQR) | sealed JSON n / rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| `{row['pair_id']}` | `{row['transfer_config']}` vs "
            f"`{row['comparator_config']}` | {int(row['n_units'])} | "
            f"{int(row['n_series'])} | {int(row['n_origins'])} | "
            f"{_fmt(row['negative_transfer_rate'])} | "
            f"{_fmt(row['prop_transfer_better'])} | {int(row['n_ties'])} | "
            f"{_fmt(row['transfer_median_rel_mae'], 4)} | "
            f"{_fmt(row['comparator_median_rel_mae'], 4)} | "
            f"{_fmt(row['diff_median'], 4)} | {_fmt(row['diff_mean'], 4)} | "
            f"{_fmt(row['diff_q25'], 4)} to {_fmt(row['diff_q75'], 4)} "
            f"(IQR {_fmt(row['diff_iqr'], 4)}) | "
            f"{int(row['json_n_paired_units'])} / "
            f"{_fmt(row['json_negative_transfer_rate'])} |"
        )
    lines += [
        "",
        "`summary_by_pair.csv` also records the absolute differences between",
        "recomputed and sealed JSON `n_paired_units`, `negative_transfer_rate`,",
        "`prop_units_transfer_better` and `median_paired_diff` (all <= `1e-12`; raw",
        "`diff_median` is distinct from the frozen bootstrap JSON `median_diff`, which",
        "is not recomputed or claimed). `n_negative_transfer + n_transfer_better +",
        "n_ties = n_units` in every row; ties are neither negative nor better.",
        "",
        "## Observed regimes (source: `regime_summary.csv`)",
        "",
        "Three post-hoc outcome-blind dimensions fixed in DESIGN.md before this task's",
        "computation: `origin_block` (4 frozen blocks), `coverage_stratum` (from",
        "committed `cells.csv` per-origin n_units; even-n median 476 -> 11",
        "`below_median` vs 13 `at_or_above_median` origins, origins at 476 group",
        "above), and `high_weight_subgroup` (frozen 12-ticker HIGH_WEIGHT_STOCKS vs",
        "complement).",
        "",
        "| pair | dimension | level | n units | n origins | n series | negative-transfer rate | transfer better | diff median | diff Q25-Q75 | transfer median Rel-MAE | comparator median Rel-MAE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for _, row in regime.iterrows():
        lines.append(
            f"| `{row['pair_id']}` | `{row['dimension']}` | `{row['level']}` | "
            f"{int(row['n_units'])} | {int(row['n_origins'])} | "
            f"{int(row['n_series'])} | {_fmt(row['negative_transfer_rate'])} | "
            f"{_fmt(row['prop_transfer_better'])} | {_fmt(row['diff_median'], 4)} | "
            f"{_fmt(row['diff_q25'], 4)} to {_fmt(row['diff_q75'], 4)} | "
            f"{_fmt(row['transfer_median_rel_mae'], 4)} | "
            f"{_fmt(row['comparator_median_rel_mae'], 4)} |"
        )
    # Short deterministic highlight lines computed from the committed tables.
    highlights = []
    for pair_id in ("pair_0", "pair_1"):
        sub = regime[regime["pair_id"] == pair_id]
        for dimension in DIMENSION_ORDER:
            dsub = sub[sub["dimension"] == dimension]
            parts = [
                f"`{r['level']}` {_fmt(r['negative_transfer_rate'])} "
                f"(n={int(r['n_units'])})"
                for _, r in dsub.iterrows()
            ]
            highlights.append(
                f"- `{pair_id}` `{dimension}` negative-transfer rate: "
                + "; ".join(parts)
                + "."
            )
    lines += ["", "Regime highlights (same `regime_summary.csv`, displayed rounded):", *highlights]
    lines += [
        "",
        "Per-origin rows (24 origins x 2 pairs = 48 rows) are in",
        "`per_origin_summary.csv`; high-weight membership/missing accounting per",
        "pair x origin (48 rows) is in `high_weight_availability.csv`. Distinct",
        "high-weight presence/missing is reported separately in",
        "`subgroup_summary.csv` (observed units/series only; missing tickers never",
        "added, imputed or dropped):",
        "",
    ]
    for _, row in subgroup.iterrows():
        lines.append(
            f"- `{row['pair_id']}` `{row['subgroup']}`: n_units={int(row['n_units'])}, "
            f"n_series={int(row['n_series'])}, "
            f"negative_transfer_rate={_fmt(row['negative_transfer_rate'])}, "
            f"prop_transfer_better={_fmt(row['prop_transfer_better'])}, "
            f"diff_median={_fmt(row['diff_median'], 4)}; pair high-weight frozen="
            f"{int(row['pair_n_high_weight_frozen'])}, present distinct="
            f"{int(row['pair_n_high_weight_present_distinct'])}, absent distinct="
            f"{int(row['pair_n_high_weight_absent_distinct'])}, missing slots="
            f"{int(row['pair_n_high_weight_missing_slots'])}"
            + (
                f", missing tickers=`{row['pair_missing_high_weight_tickers']}`"
                if str(row["pair_missing_high_weight_tickers"])
                else ", missing tickers=none"
            )
            + "."
        )
    missing_rows = int((availability["n_high_weight_missing"].astype(int) > 0).sum())
    lines += [
        "",
        f"High-weight availability: {missing_rows} of {len(availability)} pair x",
        "origin rows have a missing frozen high-weight ticker (recorded in",
        "`high_weight_availability.csv`, never dropped/imputed; 37 frozen unavailable",
        "tickers remain excluded from the scored panel and the unresolved B-07 cause",
        "is not adjudicated here).",
        "",
        "## Limits and explicit non-claims",
        "",
        "- **Post-hoc, after outcomes observed:** the frozen confirmation outcomes",
        "  were already observed at T-012 and the frozen `RESULTS.md` aggregate/block",
        "  summary was already visible; this is not a pre-registration before",
        "  confirmation results. Only the level rules fixed in DESIGN.md before this",
        "  task's computation are outcome-blind. No new confirmation claim.",
        "- **Dependence / descriptive only:** the 11,421 paired units per pair are",
        "  dependent (498 repeated series, 24 monthly origins with overlapping",
        "  365-day horizons, 4 half-year origin blocks). No significance test,",
        "  nominal-coverage CI, multiplicity claim, causal regime claim,",
        "  between-regime contrast, difference-in-rates or heterogeneity test is",
        "  claimed; dependence-aware inference remains P1-7. `diff_mean` is",
        "  tail-sensitive; median/IQR are primary.",
        "- **Coverage stratum** is a coarse availability split from committed",
        "  `cells.csv` n_units (471-479; median 476; 11 below vs 13 at-or-above),",
        "  not a coverage gradient or outcome threshold.",
        "- **High-weight list** is the frozen approximate, non-point-in-time",
        "  12-ticker proxy; the subgroup contrast describes only that frozen",
        "  approximation, is not a population overlap or causal effect, and",
        "  missing tickers are reported separately (not added/imputed/dropped).",
        "- **Confounded pair contrast:** pair_0 vs pair_1 confounds pooling with the",
        "  seasonal amplitude cap (inherited frozen disclosure; not an identified",
        "  interaction).",
        "- **Out of scope / not touched:** no selection, ranking or re-scoring",
        "  (SELECTED_CONFIG remains seasonal_reg_on); no calibration/coverage/CRPS/",
        "  PIT/sharpness/interval-validity claim (P2-1); no covariance-preservation",
        "  or joint-vs-marginal claim (P1-3); no seed-distribution/seed-variability",
        "  or PROTOCOL section 11 claim; no new fit/refit/sampler/data fetch/network/",
        "  GPU/HPC/experiment queue; no protocol amendment, frozen-file edit, sealed",
        "  bundle edit, paper/** or CLAIMS.json edit; categories/claims untouched;",
        "  failures.csv header-only (0 failed rows).",
        "",
        "## Fixed point",
        "",
        FIXED_POINT_TEXT,
        "",
    ]
    return "\n".join(lines)


def collect(
    out_dir: Path | None = None,
    confirmation_dir: Path = CONFIRMATION_DIR,
    origins_path: Path = ORIGINS_PATH,
    config_path: Path = CONFIG_PATH,
    *,
    command: str | None = None,
) -> dict:
    out = Path(out_dir) if out_dir is not None else BUNDLE_DIR
    source_design = design_digest(BUNDLE_DIR / "DESIGN.md", BUNDLE_DIR / "DESIGN.sha256")
    context = _load_all_inputs(
        confirmation_dir=confirmation_dir,
        origins_path=origins_path,
        config_path=config_path,
    )
    tables = _compute_tables(context)
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() != BUNDLE_DIR.resolve():
        _atomic_write_text(out / "DESIGN.md", (BUNDLE_DIR / "DESIGN.md").read_text(encoding="utf-8"))
        _atomic_write_text(out / "DESIGN.sha256", (BUNDLE_DIR / "DESIGN.sha256").read_text(encoding="utf-8"))
        design = design_digest(out / "DESIGN.md", out / "DESIGN.sha256")
        design["path"] = source_design["path"]
        design["sidecar_path"] = source_design["sidecar_path"]
    else:
        design = source_design
    table_files = {
        "summary_by_pair.csv": tables["summary_by_pair"],
        "regime_summary.csv": tables["regime_summary"],
        "per_origin_summary.csv": tables["per_origin_summary"],
        "subgroup_summary.csv": tables["subgroup_summary"],
        "high_weight_availability.csv": tables["high_weight_availability"],
        "accounting.csv": tables["accounting"],
        "failures.csv": tables["failures"],
    }
    for name, frame in table_files.items():
        _atomic_write_csv(out / name, frame)
    manifest = _manifest(
        context,
        tables,
        design=design,
        command=command if command is not None else DEFAULT_COMMAND,
    )
    manifest["tables"] = {
        name: {
            "rows": len(frame),
            "columns": list(frame.columns),
            "sha256": _sha256(out / name),
        }
        for name, frame in table_files.items()
    }
    skip_in_manifest = {"README.md", "MANIFEST.json", "SHA256SUMS"}
    manifest["files"] = {
        path.name: _sha256(path)
        for path in sorted(out.iterdir())
        if path.is_file()
        and path.name not in skip_in_manifest
        and path.name in {"DESIGN.md", "DESIGN.sha256", *table_files}
    }
    _atomic_write_json(out / "MANIFEST.json", manifest)
    manifest_sha = _sha256(out / "MANIFEST.json")
    readme = _readme_text(tables, manifest, manifest_sha)
    _atomic_write_text(out / "README.md", readme)
    files = sorted(path for path in out.iterdir() if path.is_file())
    allowed = {
        "DESIGN.md",
        "DESIGN.sha256",
        "README.md",
        "MANIFEST.json",
        "SHA256SUMS",
        *table_files,
    }
    extra = sorted(path.name for path in files if path.name not in allowed)
    if extra:
        raise SystemExit(f"Refusing: unexpected file(s) in bundle dir: {extra}")
    sums = []
    for path in files:
        if path.name == "SHA256SUMS":
            continue
        sums.append(f"{_sha256(path)}  {path.name}")
    _atomic_write_text(out / "SHA256SUMS", "\n".join(sums) + "\n")
    print(
        f"[build] {len(context['pairs'])} pairs x {EXPECTED_UNITS} units; "
        f"0 failures -> {out} (MANIFEST sha256 {manifest_sha})",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Check (hashes, definitions, recomputation, fixed point, tamper naming)
# ---------------------------------------------------------------------------


def _parse_sha256sums(path: Path) -> dict[str, str]:
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if "  " not in line:
            raise SystemExit(f"Refusing: malformed SHA256SUMS line in {_display_path(path)}: {line!r}")
        digest, name = line.split("  ", 1)
        entries[name.strip()] = digest.strip()
    return entries


def _norm_key(value) -> str:
    if pd.isna(value):
        return ""
    return str(value)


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
    committed_keys = [
        "/".join(_norm_key(row[k]) for k in key_cols) for _, row in committed.iterrows()
    ]
    recomputed_keys = [
        "/".join(_norm_key(row[k]) for k in key_cols) for _, row in recomputed.iterrows()
    ]
    cset, rset = set(committed_keys), set(recomputed_keys)
    if cset != rset:
        raise SystemExit(
            f"Refusing to check: {name} key mismatch "
            f"(missing_rows={sorted(rset - cset)}, extra_rows={sorted(cset - rset)})"
        )
    if len(committed) != len(recomputed) or committed_keys != recomputed_keys:
        mismatch = next(
            (
                (i, ck, rk)
                for i, (ck, rk) in enumerate(zip(committed_keys, recomputed_keys))
                if ck != rk
            ),
            None,
        )
        if mismatch:
            i, ck, rk = mismatch
            raise SystemExit(
                f"Refusing to check: {name} row order/key mismatch at row {i}: "
                f"committed={ck} recomputed={rk}"
            )
        raise SystemExit(
            f"Refusing to check: {name} row count changed: "
            f"committed={len(committed)} recomputed={len(recomputed)}"
        )
    for idx in range(len(committed)):
        crow = committed.iloc[idx]
        rrow = recomputed.iloc[idx]
        key = committed_keys[idx]
        for column in committed.columns:
            a, b = crow[column], rrow[column]
            a_empty = pd.isna(a) or a == ""
            b_empty = pd.isna(b) or b == ""
            if a_empty and b_empty:
                continue
            if a_empty != b_empty:
                raise SystemExit(
                    f"Refusing to check: {name} row {key} column {column} mismatch: "
                    f"committed={a!r} recomputed={b!r}"
                )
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
                if math.isnan(float(a)) and math.isnan(float(b)):
                    continue
                if math.isnan(float(a)) != math.isnan(float(b)):
                    raise SystemExit(
                        f"Refusing to check: {name} row {key} column {column} mismatch: "
                        f"committed={a!r} recomputed={b!r}"
                    )
                if not math.isclose(
                    float(a), float(b), rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise SystemExit(
                        f"Refusing to check: {name} row {key} column {column} mismatch: "
                        f"committed={a!r} recomputed={b!r}"
                    )
                continue
            if str(a) != str(b):
                raise SystemExit(
                    f"Refusing to check: {name} row {key} column {column} mismatch: "
                    f"committed={a!r} recomputed={b!r}"
                )


def _validate_manifest_content(
    manifest: dict,
    design: dict,
    verified: dict,
    tables: dict,
    context: dict,
    *,
    manifest_sha: str,
    readme_text: str,
) -> None:
    expected_top = {
        "schema": "vangja-negative-transfer-manifest-1.0",
        "task_id": TASK_ID,
        "study": STUDY,
        "stage": STAGE,
        "analysis_kind": ANALYSIS_KIND,
        "base_sha": TASK_BASE_SHA,
        "branch": TASK_BRANCH,
    }
    for key, expected in expected_top.items():
        if manifest.get(key) != expected:
            raise SystemExit(
                f"Refusing to check: MANIFEST {key} mismatch: "
                f"committed={manifest.get(key)!r} expected={expected!r}"
            )
    if manifest.get("design", {}).get("sha256") != design["sha256"]:
        raise SystemExit(
            "Refusing to check: MANIFEST design.sha256 mismatch: "
            f"committed={manifest.get('design', {}).get('sha256')!r} "
            f"expected={design['sha256']!r}"
        )
    if manifest.get("config_sha256") != verified["config"]["sha256"]:
        raise SystemExit("Refusing to check: MANIFEST config_sha256 mismatch")
    if manifest.get("config_sha256_expected") != FROZEN_CONFIG_SHA:
        raise SystemExit(
            "Refusing to check: MANIFEST config_sha256_expected mismatch"
        )
    # Pair definitions exactly as frozen config FINALIST_PAIRS + input hashes.
    context_pairs = {p["pair_id"]: p for p in context["pairs"]}
    expected_pairs = []
    for p in FROZEN_PAIRS:
        csv_info = verified["inputs"][f"{p['pair_id']}_csv"]
        json_info = verified["inputs"][f"{p['pair_id']}_json"]
        json_payload = context_pairs[p["pair_id"]]["json"]
        expected_pairs.append(
            {
                "pair_id": p["pair_id"],
                "transfer_config": p["transfer_config"],
                "comparator_config": p["comparator_config"],
                "csv_path": csv_info["path"],
                "csv_sha256": csv_info["sha256"],
                "json_path": json_info["path"],
                "json_sha256": json_info["sha256"],
                "json_n_paired_units": int(json_payload["n_paired_units"]),
                "json_negative_transfer_rate": float(
                    json_payload["negative_transfer_rate"]
                ),
                "json_prop_units_transfer_better": float(
                    json_payload["prop_units_transfer_better"]
                ),
                "json_median_paired_diff": float(
                    json_payload["median_paired_diff"]
                ),
            }
        )
    committed_pairs = manifest.get("pairs")
    if not isinstance(committed_pairs, list) or len(committed_pairs) != len(expected_pairs):
        raise SystemExit(
            "Refusing to check: MANIFEST pairs count/definition mismatch "
            f"(committed={committed_pairs!r})"
        )
    for i, (committed_pair, expected_pair) in enumerate(
        zip(committed_pairs, expected_pairs, strict=True)
    ):
        if set(committed_pair) != set(expected_pair):
            raise SystemExit(
                f"Refusing to check: MANIFEST pairs[{i}] pair_id="
                f"{expected_pair['pair_id']} keys mismatch: "
                f"committed={sorted(committed_pair)} expected={sorted(expected_pair)}"
            )
        for key, expected in expected_pair.items():
            if committed_pair.get(key) != expected:
                raise SystemExit(
                    f"Refusing to check: MANIFEST pairs[{i}] pair_id="
                    f"{expected_pair['pair_id']} cell {key} mismatch: "
                    f"committed={committed_pair.get(key)!r} expected={expected!r}"
                )
    # Regime definitions: exact pre-declared list; name stale/renamed/extra cell.
    committed_dims = manifest.get("regime_definitions")
    if not isinstance(committed_dims, list):
        raise SystemExit("Refusing to check: MANIFEST regime_definitions missing")
    expected_by_name = {d["dimension"]: d for d in REGIME_DEFINITIONS}
    seen_names = []
    for i, dim in enumerate(committed_dims):
        if not isinstance(dim, dict) or "dimension" not in dim:
            raise SystemExit(
                f"Refusing to check: MANIFEST regime_definitions[{i}] malformed"
            )
        name = dim.get("dimension")
        if name not in expected_by_name:
            raise SystemExit(
                f"Refusing to check: MANIFEST regime_definitions[{i}] forbidden/renamed "
                f"dimension cell dimension={name!r}; allowed={[d['dimension'] for d in REGIME_DEFINITIONS]}"
            )
        seen_names.append(name)
        expected = expected_by_name[name]
        if dim.get("levels") != expected["levels"]:
            raise SystemExit(
                f"Refusing to check: MANIFEST regime_definitions dimension={name} "
                f"levels cell mismatch: committed={dim.get('levels')!r} "
                f"expected={expected['levels']!r}"
            )
        if dim.get("source") != expected["source"]:
            raise SystemExit(
                f"Refusing to check: MANIFEST regime_definitions dimension={name} "
                f"source cell mismatch: committed={dim.get('source')!r} "
                f"expected={expected['source']!r}"
            )
        if dim.get("rule") != expected["rule"]:
            raise SystemExit(
                f"Refusing to check: MANIFEST regime_definitions dimension={name} "
                f"rule cell mismatch: committed={dim.get('rule')!r} "
                f"expected={expected['rule']!r}"
            )
    if seen_names != [d["dimension"] for d in REGIME_DEFINITIONS]:
        raise SystemExit(
            "Refusing to check: MANIFEST regime_definitions dimension order/set mismatch: "
            f"committed={seen_names!r} expected={[d['dimension'] for d in REGIME_DEFINITIONS]!r}"
        )
    if manifest.get("regime_dimensions") != list(DIMENSION_ORDER):
        raise SystemExit(
            "Refusing to check: MANIFEST regime_dimensions mismatch: "
            f"committed={manifest.get('regime_dimensions')!r}"
        )
    if manifest.get("labels") != LABELS:
        bad = [
            k
            for k in sorted(set(LABELS) | set(manifest.get("labels") or {}))
            if (manifest.get("labels") or {}).get(k) != LABELS.get(k)
        ]
        raise SystemExit(
            f"Refusing to check: MANIFEST labels cell mismatch at {bad[:5]}: "
            f"committed={manifest.get('labels')!r}"
        )
    if manifest.get("seeds") != SEEDS_METADATA:
        raise SystemExit(
            "Refusing to check: MANIFEST seeds cell mismatch: "
            f"committed={manifest.get('seeds')!r} expected={SEEDS_METADATA!r}"
        )
    if manifest.get("non_claims") != NON_CLAIMS:
        raise SystemExit("Refusing to check: MANIFEST non_claims changed")
    if manifest.get("fixed_point") != FIXED_POINT_TEXT:
        raise SystemExit("Refusing to check: MANIFEST fixed_point changed")
    # Input hashes in manifest.
    inputs = manifest.get("inputs") or {}
    for key, info in verified["inputs"].items():
        recorded = inputs.get(key) or {}
        if recorded.get("path") != info["path"] or recorded.get("sha256") != info["sha256"]:
            raise SystemExit(
                f"Refusing to check: MANIFEST inputs.{key} path/sha mismatch: "
                f"committed={recorded!r} expected={info!r}"
            )
    if (inputs.get("config") or {}).get("sha256") != verified["config"]["sha256"]:
        raise SystemExit("Refusing to check: MANIFEST inputs.config sha mismatch")
    origins_rec = inputs.get("confirmation_origins") or {}
    if (
        origins_rec.get("sha256") != verified["origins"]["sha256"]
        or origins_rec.get("origins") != verified["origins"]["origins"]
    ):
        raise SystemExit(
            "Refusing to check: MANIFEST inputs.confirmation_origins mismatch"
        )
    if inputs.get("high_weight_stocks") != verified["high_weight_stocks"]:
        raise SystemExit(
            "Refusing to check: MANIFEST inputs.high_weight_stocks mismatch"
        )
    cells_rec = inputs.get("cells") or {}
    cells = context["cells"]
    expected_cells = {
        "path": cells["path"],
        "sha256": cells["sha256"],
        "rows": cells["rows"],
        "configs": cells["configs"],
        "origins": cells["origins"],
        "n_units_by_origin": cells["n_units_by_origin"],
        "n_excluded_total": cells["n_excluded_total"],
        "n_failures_total": cells["n_failures_total"],
        "coverage_median": cells["coverage_median"],
        "coverage_stratum_by_origin": cells["coverage_stratum_by_origin"],
        "coverage_stratum_origin_counts": cells["coverage_stratum_origin_counts"],
    }
    for key, expected in expected_cells.items():
        if cells_rec.get(key) != expected:
            raise SystemExit(
                f"Refusing to check: MANIFEST inputs.cells.{key} mismatch: "
                f"committed={cells_rec.get(key)!r} expected={expected!r}"
            )
    # High-weight accounting block must equal the recomputed subgroup accounting.
    expected_hw: dict[str, dict] = {}
    for pair in context["pairs"]:
        pid = pair["pair_id"]
        sub = tables["subgroup_summary"][
            tables["subgroup_summary"]["pair_id"] == pid
        ]
        row = sub.iloc[0]
        expected_hw[pid] = {
            "present_distinct": int(row["pair_n_high_weight_present_distinct"]),
            "absent_distinct": int(row["pair_n_high_weight_absent_distinct"]),
            "missing_slots": int(row["pair_n_high_weight_missing_slots"]),
            "missing_tickers": str(row["pair_missing_high_weight_tickers"]),
        }
    if manifest.get("high_weight_accounting") != expected_hw:
        raise SystemExit(
            "Refusing to check: MANIFEST high_weight_accounting mismatch: "
            f"committed={manifest.get('high_weight_accounting')!r} "
            f"expected={expected_hw!r}"
        )
    # Counts.
    counts = manifest.get("counts") or {}
    expected_counts = {
        "pairs": len(context["pairs"]),
        "units_per_pair": EXPECTED_UNITS,
        "units_total": int(sum(p["n_units"] for p in context["pairs"])),
        "series_per_pair": EXPECTED_SERIES,
        "origins": EXPECTED_ORIGINS,
        "origin_blocks": EXPECTED_ORIGIN_BLOCKS,
        "exclusions": 0,
        "drops": 0,
        "input_rows_total": int(sum(p["n_units"] for p in context["pairs"])),
        "table_rows": {
            name: len(frame) for name, frame in sorted(tables.items())
        },
        "regime_rows": len(tables["regime_summary"]),
        "summary_rows": len(tables["summary_by_pair"]),
        "failures": len(tables["failures"]),
        "cells_join_origins_checked": EXPECTED_ORIGINS,
        "high_weight_units_per_pair": int(
            tables["summary_by_pair"].iloc[0]["n_high_weight_units"]
        ),
        "other_units_per_pair": int(
            tables["summary_by_pair"].iloc[0]["n_other_units"]
        ),
        "high_weight_missing_slots_total": int(
            sum(
                int(
                    tables["subgroup_summary"]
                    .iloc[i]["pair_n_high_weight_missing_slots"]
                )
                for i in range(len(tables["subgroup_summary"]))
                if tables["subgroup_summary"].iloc[i]["subgroup"] == "high_weight"
            )
        ),
    }
    for key, expected in expected_counts.items():
        if counts.get(key) != expected:
            raise SystemExit(
                f"Refusing to check: MANIFEST counts.{key} mismatch: "
                f"committed={counts.get(key)!r} expected={expected!r}"
            )
    expected_failures = {
        "file": "failures.csv",
        "rows": 0,
        "reported_not_dropped": True,
    }
    if manifest.get("failures") != expected_failures:
        raise SystemExit(
            "Refusing to check: MANIFEST failures metadata mismatch: "
            f"committed={manifest.get('failures')!r} expected={expected_failures!r}"
        )
    command = manifest.get("command")
    if not isinstance(command, str) or not command.strip():
        raise SystemExit("Refusing to check: MANIFEST command missing/empty")
    environment = manifest.get("environment")
    if not isinstance(environment, dict) or not environment:
        raise SystemExit("Refusing to check: MANIFEST environment missing/empty")
    # Tables metadata.
    tables_meta = manifest.get("tables") or {}
    if set(tables_meta) != set(TABLE_SPECS):
        raise SystemExit(
            f"Refusing to check: MANIFEST.tables set mismatch: {sorted(tables_meta)}"
        )
    for name, spec in TABLE_SPECS.items():
        expected = {
            "rows": spec["rows"],
            "columns": list(spec["columns"]),
        }
        got = tables_meta.get(name) or {}
        if got.get("rows") != expected["rows"]:
            raise SystemExit(
                f"Refusing to check: MANIFEST.tables.{name}.rows mismatch: "
                f"{got.get('rows')!r} != {expected['rows']!r}"
            )
        if got.get("columns") != expected["columns"]:
            raise SystemExit(
                f"Refusing to check: MANIFEST.tables.{name}.columns mismatch"
            )


def check(
    out_dir: Path | None = None,
    confirmation_dir: Path = CONFIRMATION_DIR,
    origins_path: Path = ORIGINS_PATH,
    config_path: Path = CONFIG_PATH,
) -> dict:
    out = Path(out_dir) if out_dir is not None else BUNDLE_DIR
    required = [
        "DESIGN.md",
        "DESIGN.sha256",
        "README.md",
        "MANIFEST.json",
        "SHA256SUMS",
        *sorted(TABLE_SPECS),
    ]
    for name in required:
        if not (out / name).exists():
            raise SystemExit(f"Refusing to check: missing bundle file {name}")
    design = design_digest(out / "DESIGN.md", out / "DESIGN.sha256")
    # If bundle design lives in out but is the same canonical file, report canonical paths.
    if out.resolve() == BUNDLE_DIR.resolve():
        design["path"] = _display_path(DESIGN_PATH)
        design["sidecar_path"] = _display_path(DESIGN_SIDECAR)
    verified = verify_frozen_inputs(
        confirmation_dir=confirmation_dir,
        origins_path=origins_path,
        config_path=config_path,
    )
    try:
        manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    except Exception as err:
        raise SystemExit(
            f"Refusing to check: cannot parse MANIFEST.json: {err}"
        ) from err
    if not isinstance(manifest, dict):
        raise SystemExit("Refusing to check: MANIFEST.json is not an object")
    manifest_sha = _sha256(out / "MANIFEST.json")
    readme_text = (out / "README.md").read_text(encoding="utf-8")
    # Load inputs and recompute tables.
    context = _load_all_inputs(
        confirmation_dir=confirmation_dir,
        origins_path=origins_path,
        config_path=config_path,
    )
    tables = _compute_tables(context)
    _validate_manifest_content(
        manifest,
        design,
        verified,
        tables,
        context,
        manifest_sha=manifest_sha,
        readme_text=readme_text,
    )
    key_map = {
        "summary_by_pair.csv": "summary_by_pair",
        "regime_summary.csv": "regime_summary",
        "per_origin_summary.csv": "per_origin_summary",
        "subgroup_summary.csv": "subgroup_summary",
        "high_weight_availability.csv": "high_weight_availability",
        "accounting.csv": "accounting",
        "failures.csv": "failures",
    }
    for filename, key in key_map.items():
        committed = pd.read_csv(out / filename, dtype=str, keep_default_na=False)
        recomputed_frame = tables[key]
        recomputed = pd.read_csv(
            io.StringIO(_csv_text(recomputed_frame)),
            dtype=str,
            keep_default_na=False,
        )
        _check_frames(
            filename,
            committed,
            recomputed,
            list(TABLE_SPECS[filename]["key"]),
        )
        if (out / filename).read_text(encoding="utf-8") != _csv_text(recomputed_frame):
            raise SystemExit(
                f"Refusing to check: {filename} bytes differ from deterministic recomputation"
            )
        # Table digest recorded in MANIFEST.tables.
        expected_digest = (manifest.get("tables") or {}).get(filename, {}).get(
            "sha256"
        )
        if expected_digest != _sha256(out / filename):
            raise SystemExit(
                f"Refusing to check: MANIFEST.tables.{filename}.sha256 mismatch"
            )
    # README citations and exact regeneration check.
    if f"MANIFEST.json sha256: `{manifest_sha}`" not in readme_text:
        raise SystemExit(
            "Refusing to check: README.md does not cite current MANIFEST.json sha256"
        )
    expected_readme = _readme_text(tables, manifest, manifest_sha)
    if readme_text != expected_readme:
        c_lines = readme_text.splitlines()
        e_lines = expected_readme.splitlines()
        mismatch_line = next(
            (
                i + 1
                for i in range(max(len(c_lines), len(e_lines)))
                if (c_lines[i] if i < len(c_lines) else None)
                != (e_lines[i] if i < len(e_lines) else None)
            ),
            None,
        )
        raise SystemExit(
            "Refusing to check: README.md differs from deterministic regeneration "
            f"at line {mismatch_line}"
        )
    # MANIFEST.files and SHA256SUMS fixed point.
    present = {
        p.name for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS"
    }
    sums = _parse_sha256sums(out / "SHA256SUMS")
    if set(sums) != present:
        raise SystemExit(
            "Refusing to check: SHA256SUMS does not match bundle files "
            f"(missing={sorted(present - set(sums))}, extra={sorted(set(sums) - present)})"
        )
    for name, expected in sums.items():
        actual = _sha256(out / name)
        if actual != expected:
            raise SystemExit(
                f"Refusing to check: SHA256SUMS digest mismatch for {name}: "
                f"committed={expected} actual={actual}"
            )
    if sums.get("MANIFEST.json") != manifest_sha:
        raise SystemExit("Refusing to check: SHA256SUMS MANIFEST.json digest mismatch")
    if "README.md" not in sums:
        raise SystemExit("Refusing to check: SHA256SUMS does not cover README.md")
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
    if manifest.get("code_head_sha") != common.commit_sha(REPO_ROOT):
        # Recorded code head may differ from a later README/reporting commit; do not
        # require equality, only a non-empty commit sha string.
        pass
    code_head = str(manifest.get("code_head_sha") or "")
    if len(code_head) < 7:
        raise SystemExit("Refusing to check: MANIFEST code_head_sha missing")
    return {
        "ok": True,
        "manifest_sha256": manifest_sha,
        "tables": {k: len(v) for k, v in tables.items()},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--plan",
        action="store_true",
        help="write deterministic plan.json + plan_manifest.json (no regime results)",
    )
    mode.add_argument(
        "--build",
        action="store_true",
        help="build the thin committed bundle from the frozen inputs",
    )
    mode.add_argument(
        "--collect",
        action="store_true",
        help="alias of --build (build the thin committed bundle)",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify the committed bundle hashes/accounting/recomputation/fixed point",
    )
    ap.add_argument("--plan-dir", type=Path, default=None)
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--confirmation-dir", type=Path, default=None)
    ap.add_argument("--origins-path", type=Path, default=None)
    ap.add_argument("--config-path", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    confirmation_dir = (
        args.confirmation_dir if args.confirmation_dir is not None else CONFIRMATION_DIR
    )
    origins_path = (
        args.origins_path if args.origins_path is not None else ORIGINS_PATH
    )
    config_path = args.config_path if args.config_path is not None else CONFIG_PATH
    bundle_dir = args.bundle_dir if args.bundle_dir is not None else BUNDLE_DIR
    if args.plan:
        write_plan(
            args.plan_dir,
            confirmation_dir=confirmation_dir,
            origins_path=origins_path,
            config_path=config_path,
        )
        return
    if args.build or args.collect:
        collect(
            bundle_dir,
            confirmation_dir=confirmation_dir,
            origins_path=origins_path,
            config_path=config_path,
        )
        return
    if args.check:
        result = check(
            bundle_dir,
            confirmation_dir=confirmation_dir,
            origins_path=origins_path,
            config_path=config_path,
        )
        print(
            f"[check] OK manifest sha256 {result['manifest_sha256']} "
            f"tables={result['tables']}",
            flush=True,
        )
        return


if __name__ == "__main__":
    main()
