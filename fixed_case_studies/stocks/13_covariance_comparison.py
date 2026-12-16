# ruff: noqa: N999, ISC004
"""Joint-vs-marginal covariance-transfer evaluation stage (T-034 / P1-3).

    python fixed_case_studies/stocks/13_covariance_comparison.py --preflight
    python fixed_case_studies/stocks/13_covariance_comparison.py --plan
    python fixed_case_studies/stocks/13_covariance_comparison.py --run --resume
    python fixed_case_studies/stocks/13_covariance_comparison.py --collect
    python fixed_case_studies/stocks/13_covariance_comparison.py --check

Runs exactly the 48 marginal MAP target cells frozen by
``fixed_case_studies/covariance_comparison/DESIGN.md``: the 24 frozen
confirmation origins x the two marginal twins (``seasonal_reg_on_marginal``,
``transfer_only_marginal``, ``tune_method='parametric'``), with the frozen
target seeds and the 24 cached NUTS ``^GSPC`` source triples reused read-only
(no source refit), ``save_uncertainty=True``, a separate results tree, and
per-cell checkpoints.  It never selects, ranks or re-scores a configuration,
never refits the joint comparator or a source, never fetches data, and never
writes the frozen T-021/T-012/T-009 trees or a sealed bundle.  The thin bundle
``fixed_case_studies/covariance_evaluation/`` reports the pre-declared
classification (``no_empirical_claim`` because 0/24 sources pass the strict
usability gate) and the descriptive point-forecast contrast.  No paper edit.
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from fixed_case_studies import common
from fixed_case_studies.covariance_comparison import compare
from fixed_case_studies.covariance_comparison import config as cov_config
from fixed_case_studies.stocks import runner

STAGE = "covariance_evaluation"
STUDY = "stocks"
TASK_ID = "T-034"
BASE_SHA = "85e07d0ff1a5f4604dbeb4c5629ace7d75a2ec72"
BRANCH = "work/T-034-p13-covariance-eval"
DESIGN_PATH_REL = "fixed_case_studies/covariance_comparison/DESIGN.md"
CANONICAL_RUN_COMMAND = (
    "cd <worktree> && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
    "MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 JAX_PLATFORMS=cpu "
    "PYTHONUNBUFFERED=1 XLA_FLAGS=\"--xla_cpu_multi_thread_eigen=false "
    "intra_op_parallelism_threads=1\" uv run python "
    "fixed_case_studies/stocks/13_covariance_comparison.py --run --resume "
    "--progress-file "
    "fixed_case_studies/stocks/results/covariance_evaluation/progress.json"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCKS_DIR = Path(__file__).resolve().parent
FIXED_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = STOCKS_DIR / "data"
PROTOCOL_DIR = FIXED_DIR / "protocol"
CONFIRMATION_DIR = FIXED_DIR / "confirmation"
SECTION11_DIR = FIXED_DIR / "section11"
COVARIANCE_TASK_DIR = FIXED_DIR / "covariance_comparison"
DESIGN_PATH = COVARIANCE_TASK_DIR / "DESIGN.md"
DESIGN_SIDECAR = COVARIANCE_TASK_DIR / "DESIGN.sha256"
BUNDLE_DIR = FIXED_DIR / "covariance_evaluation"
RESULTS_ROOT = STOCKS_DIR / "results" / "covariance_evaluation"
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
    MAIN_WORKTREE
    / ".pi"
    / "state"
    / "worktrees"
    / "T-021"
    / "fixed_case_studies"
    / "stocks"
)
T021_CONFIRMATION_DIR = T021_TREE / "results" / "confirmation"
T021_SOURCE_CACHE_DIR = T021_CONFIRMATION_DIR / "source_cache"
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
FROZEN_SECTION11_MANIFEST_SHA = (
    "c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc"
)
FROZEN_SECTION11_INDEX_SHA = (
    "132ef476a855ca4cff511693b6a179fac73101f80b9d974e6f7f827d39398752"
)
FROZEN_DESIGN_SHA = "3d6d30d0f129a2dc360538287e8944fbb4df408d4df79ec3f95327ab9450ba11"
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
EXPECTED_TWINS = 2
EXPECTED_MARGINAL_CELLS = 48
EXPECTED_JOINT_UNITS = 48
EXPECTED_JOINT_UNIQUE_PRIORS = 24
EXPECTED_CONFIRMATION_CELLS = 96
EXPECTED_SECTION11_INDEX_ROWS = 336
EXPECTED_SECTION11_TRANSFERRED_PRIORS = 48
EXPECTED_SECTION11_DIAGNOSTICS_ROWS = 24
MIN_FREE_BYTES = 15 * 1024**3

SEALED_BUNDLES = (
    "section11_smart_home",
    "map_multistart",
    "historical" + "_provenance",
    "negative_control",
    "repeated_seeds",
    "posterior_predictive",
    "negative_transfer",
    "four_arm",
    "reaudit",
)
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

CELL_COLUMNS = [
    "origin",
    "twin",
    "joint_config",
    "joint_tag",
    "marginal_tag",
    "seed",
    "source_seed",
    "source_stem",
    "n_units",
    "n_excluded",
    "n_failures",
    "median_rel_mae",
    "label",
    "transfer_mode",
    "joint_covariance_used",
    "structural_gaps",
    "source_draws_sha256",
    "units_sha256",
    "manifest_sha256",
    "transferred_prior_sha256",
    "source_posterior_sha256",
    "predictive_draws_sha256",
    "per_horizon_errors_sha256",
    "forecasts_sha256",
    "fit_run_commit",
]
JOINT_VERIFICATION_COLUMNS = [
    "role",
    "origin",
    "config",
    "tag",
    "seed",
    "path",
    "frozen_sha256",
    "actual_sha256",
    "frozen_bytes",
    "actual_bytes",
    "match",
    "source",
    "note",
]
PAIRING_ACCOUNTING_COLUMNS = [
    "scope",
    "n_cells",
    "n_joint_rows",
    "n_marginal_rows",
    "n_joint_excluded",
    "n_marginal_excluded",
    "n_joint_non_finite",
    "n_marginal_non_finite",
    "n_paired",
    "n_joint_only",
    "n_marginal_only",
    "n_unexplained_unpaired",
]
PAIRED_SUMMARY_COLUMNS = [
    "scope",
    "kind",
    "twin",
    "origin",
    "n_units",
    "median_joint_rel_mae_paired",
    "median_marginal_rel_mae_paired",
    "aggregate_diff_paired_rel_mae",
    "median_diff_rel_mae",
    "mean_diff_rel_mae",
    "q1_diff_rel_mae",
    "q3_diff_rel_mae",
    "prop_diff_gt_0",
    "prop_abs_diff_gt_1e_3",
    "sign_agreement_paired_vs_aggregate",
    "bootstrap_n_iter",
    "bootstrap_median_diff",
    "bootstrap_ci_2p5",
    "bootstrap_ci_97p5",
    "bootstrap_prop_diff_lt_0",
    "sign_disagreement_across_twins",
    "practical_gain",
    "sign_aware_wording",
]
COVARIANCE_PER_ORIGIN_COLUMNS = [
    "origin",
    "source_usable",
    "max_abs_offdiag",
    "median_abs_offdiag",
    "n_pairs",
    "correlation_rule_holds",
    "counts_toward_covariance",
    "max_r_hat",
    "min_ess_bulk",
    "min_ess_tail",
    "min_bfmi",
    "n_divergences",
    "n_max_tree_depth_hits",
]
CLASSIFICATION_COLUMNS = [
    "key",
    "label",
    "protocol_wording",
    "selected",
    "outcome_wording",
    "reachable",
    "n_origins",
    "n_sources_usable",
    "n_origins_meaningful",
    "covariance_usable",
    "covariance_meaningful",
    "practical_gain",
    "paired_median_diff_seasonal_reg_on_marginal",
    "paired_median_diff_transfer_only_marginal",
    "pooled_median_diff_rel_mae",
    "sign_disagreement_across_twins",
    "sign_aware_wording",
    "evidence",
    "notes",
]
PROTOCOL_GAPS_COLUMNS = ["item", "requirement", "status", "evidence", "reason"]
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
MAP_OPTIMIZER_COLUMNS = [
    "cell_type",
    "tag",
    "origin",
    "config",
    "seed",
    "stage",
    "method",
    "termination_status",
    "termination_message",
    "objective",
    "gradient_norm",
    "l2_param_norm",
    "nit",
    "nfev",
    "njev",
    "success",
]
BUNDLE_TABLES = [
    "cells.csv",
    "joint_verification.csv",
    "pairing_accounting.csv",
    "paired_summary.csv",
    "paired_summary.json",
    "covariance_per_origin.csv",
    "covariance_summary.json",
    "classification.csv",
    "protocol_gaps.csv",
    "failures.csv",
    "map_optimizer_diagnostics.csv",
]

PROTOCOL_CLASSIFICATION_WORDING = {
    "main": (
        "Main contribution: meaningful covariance is present and joint transfer "
        "improves forecasting, calibration, or robustness."
    ),
    "secondary": (
        "Secondary contribution: meaningful covariance is present, but practical "
        "gains over marginal transfer are limited."
    ),
    "package_capability_only": (
        "Package capability only: joint transfer adds no measurable scientific "
        "value in the evaluated settings."
    ),
    "no_empirical_claim": (
        "No empirical covariance claim: the covariance-capable comparison is not "
        "performed."
    ),
}
ATTEMPTED_NO_SOURCE_WORDING = (
    "attempted; no source posterior meets the usability gate, so no covariance "
    "evidence exists"
)

NON_CLAIMS = [
    "No nominal significance claim: the two-way block bootstrap interval is descriptive; no p-value, no 'significant'/'confirmed' wording (DESIGN.md §8.1).",
    "No calibration claim: every target fit is MAP (mapx), no posterior predictives; no coverage, CRPS, PIT, sharpness or calibration-by-horizon evidence (DESIGN.md §8.2).",
    "No covariance-preservation claim from point forecasts: the covariance evidence is only the joint prior's correlation summary, a property of the prior the target fit received (DESIGN.md §8.3, §8.7).",
    "No well-mixed-source claim: all 24 reused NUTS sources fail the strict usability gate (0/24 usable); the covariance is the prior each fit received, not a stable source posterior (DESIGN.md §8.4, §8.9).",
    "No selection claim: the selected configuration stays seasonal_reg_on; no twin enters stocks.CONFIGS, MAIN_MATRIX, TARGETED, CONFIRMATION_CONFIGS or SELECTED_CONFIG (DESIGN.md §8.5).",
    "No claim from the parametric arm alone: the marginal twin exists only to contrast the joint prior and is not a new candidate model (DESIGN.md §8.6).",
    "No 'preserved' wording: a meaningful joint-prior correlation summary would be a property of the transferred prior, not target-posterior covariance preservation (DESIGN.md §8.7).",
    "Unmet PROTOCOL §8 save item: calibration and uncertainty results cannot be supported because targets are MAP; map_residual_heuristic draws are not posterior predictives and are never cited as uncertainty evidence (DESIGN.md §8.8).",
    "No transfer-strength claim from under-mixed sources; covariance-attributable wording is scoped to seasonal_reg_on, while transfer_only carries a prior-width confound (DESIGN.md §3, §7, §8.9).",
    "No accuracy, calibration, coverage, CRPS, PIT, sharpness, interval-validity, covariance-preservation, significance, selection, causal, seed-distribution, §11-uncertainty-validity, new-confirmation or paper/CLAIMS.json claim is made; the bundle reports only the pre-declared classification and the descriptive point-forecast contrast.",
]
LIMITATIONS = [
    "0/24 reused NUTS sources pass the strict usability gate (max R-hat 1.074-1.459, min ESS-bulk 4.35-37.7, 974-992/1000 max-tree-depth hits), so covariance_usable=false and the pre-declared outcome is no_empirical_claim before any marginal fit.",
    "The 48 marginal cells buy only the descriptive point-forecast contrast; a null or negative forecast result is not evidence about covariance-preserving transfer in general.",
    "Every target fit is MAP (mapx), so PROTOCOL §8's calibration and uncertainty save item is unmet; the emitted predictive_draws are labelled map_residual_heuristic and are not posterior predictives.",
    "The individual-pooling joint arm (transfer_only) places a Normal layer on the MVN location, so its prior is about sqrt(2) wider than the marginal twin's; transfer_only is descriptive only and covariance-attributable wording is scoped to seasonal_reg_on.",
    "The paired units are dependent (repeated series, overlapping 365-day origins, shared market shocks); the two-way block bootstrap resamples series and half-year blocks as sets and is descriptive only. The twin-pooled median double-counts each series x origin across the two twins and is descriptive only.",
    "Smart-home covariance evidence is not part of this stock design; no paper/** or CLAIMS.json claim is made.",
    "MAP optimizer diagnostics (termination status, objective, gradient norm) for all 48 marginal and 48 joint comparator cells are reported in map_optimizer_diagnostics.csv; the arms start from different initvals (the joint slope is a Deterministic), so any systematic arm difference in termination is a limitation and caps covariance-attributable wording.",
]

_STOP_REQUESTED = {"value": False}


def _on_sigusr1(signum, frame):  # pragma: no cover - smoke/requeue path
    _STOP_REQUESTED["value"] = True
    print(
        "[covariance_evaluation] SIGUSR1 received: finishing the current cell, "
        "flushing checkpoints and exiting 99",
        flush=True,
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


def _default_joint_results_root() -> Path:
    return T021_CONFIRMATION_DIR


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
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def _commit_sha_or_unknown() -> str:
    sha = common.commit_sha(REPO_ROOT)
    return str(sha)


# ---------------------------------------------------------------------------
# Frozen design / input verification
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
            f"DESIGN.md sha256 {actual} != frozen T-023 design {FROZEN_DESIGN_SHA}"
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
    stored = sidecar.read_text(encoding="utf-8").strip().split()
    if not stored or stored[0] != sha:
        raise SystemExit(
            f"frozen origins sidecar mismatch: {sidecar} {stored[:1]} != {sha}"
        )
    rows = _read_csv_rows(path)
    if len(rows) != EXPECTED_ORIGINS:
        raise SystemExit(
            f"frozen origins row count {len(rows)} != {EXPECTED_ORIGINS}"
        )
    return {
        "path": _display_path(path),
        "sha256": sha,
        "sidecar_sha256": _sha256(sidecar),
        "rows": len(rows),
    }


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
    sums = _verify_sums_dir(conf, "confirmation")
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
    if aggregate_sha != FROZEN_CONFIRMATION_AGGREGATE_SHA:
        raise SystemExit(
            f"confirmation aggregate_by_config.csv digest {aggregate_sha} != "
            f"{FROZEN_CONFIRMATION_AGGREGATE_SHA}"
        )
    rows = _read_csv_rows(cells_path)
    if len(rows) != EXPECTED_CONFIRMATION_CELLS:
        raise SystemExit(
            f"confirmation cells.csv rows {len(rows)} != {EXPECTED_CONFIRMATION_CELLS}"
        )
    return {
        "manifest_sha256": manifest_sha,
        "cells_sha256": cells_sha,
        "cells_rows": len(rows),
        "aggregate_sha256": aggregate_sha,
        "source_fits": manifest.get("source_fits", {}),
        "sums": sums,
    }


def _diagnostics_gate(rows: list[dict]) -> tuple[int, dict]:
    r_hat = [float(r["max_r_hat"]) for r in rows]
    ess_bulk = [float(r["min_ess_bulk"]) for r in rows]
    ess_tail = [float(r["min_ess_tail"]) for r in rows]
    bfmi = [float(r["min_bfmi"]) for r in rows]
    tree = [int(r["n_max_tree_depth_hits"]) for r in rows]
    divergences = [int(r["n_divergences"]) for r in rows]
    passed = 0
    for row in rows:
        if compare.source_is_usable(
            {
                "max_r_hat": float(row["max_r_hat"]),
                "min_ess_bulk": float(row["min_ess_bulk"]),
                "min_ess_tail": float(row["min_ess_tail"]),
                "min_bfmi": float(row["min_bfmi"]),
                "n_divergences": int(row["n_divergences"]),
                "n_max_tree_depth_hits": int(row["n_max_tree_depth_hits"]),
            }
        ):
            passed += 1
    summary = {
        "n_sources": len(rows),
        "max_r_hat_min": min(r_hat),
        "max_r_hat_max": max(r_hat),
        "min_ess_bulk_min": min(ess_bulk),
        "min_ess_bulk_max": max(ess_bulk),
        "min_ess_tail_min": min(ess_tail),
        "min_bfmi_min": min(bfmi),
        "n_max_tree_depth_hits_min": min(tree),
        "n_max_tree_depth_hits_max": max(tree),
        "n_divergences_max": max(divergences),
        "n_sources_passing_gate": int(passed),
    }
    return passed, summary


def _verify_section11(sec_dir: Path | None = None) -> dict:
    sec = Path(sec_dir) if sec_dir is not None else SECTION11_DIR
    manifest_path = sec / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(f"sealed section11 MANIFEST.json missing: {manifest_path}")
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != FROZEN_SECTION11_MANIFEST_SHA:
        raise SystemExit(
            "sealed section11 MANIFEST.json sha256 mismatch: "
            f"{manifest_sha} != {FROZEN_SECTION11_MANIFEST_SHA}"
        )
    manifest = common.load_json(manifest_path)
    sums = _verify_sums_dir(sec, "section11")
    index_path = sec / "index.csv"
    if not index_path.exists():
        raise SystemExit(f"sealed section11 index.csv missing: {index_path}")
    index_sha = _sha256(index_path)
    if index_sha != FROZEN_SECTION11_INDEX_SHA:
        raise SystemExit(
            f"sealed section11 index.csv sha256 mismatch: {index_sha} != "
            f"{FROZEN_SECTION11_INDEX_SHA}"
        )
    index_rows = _read_csv_rows(index_path)
    if len(index_rows) != EXPECTED_SECTION11_INDEX_ROWS:
        raise SystemExit(
            f"section11 index.csv rows {len(index_rows)} != "
            f"{EXPECTED_SECTION11_INDEX_ROWS}"
        )
    prior_rows = [r for r in index_rows if r.get("role") == "transferred_prior"]
    if len(prior_rows) != EXPECTED_SECTION11_TRANSFERRED_PRIORS:
        raise SystemExit(
            "section11 index.csv transferred_prior rows "
            f"{len(prior_rows)} != {EXPECTED_SECTION11_TRANSFERRED_PRIORS}"
        )
    diagnostics_path = sec / "diagnostics.csv"
    if not diagnostics_path.exists():
        raise SystemExit(f"sealed section11 diagnostics.csv missing: {diagnostics_path}")
    diag_rows = _read_csv_rows(diagnostics_path)
    if len(diag_rows) != EXPECTED_SECTION11_DIAGNOSTICS_ROWS:
        raise SystemExit(
            f"section11 diagnostics.csv rows {len(diag_rows)} != "
            f"{EXPECTED_SECTION11_DIAGNOSTICS_ROWS}"
        )
    passed, diag_summary = _diagnostics_gate(diag_rows)
    if passed != 0:
        raise SystemExit(
            f"section11 diagnostics sanity failed: expected 0/24 passing strict "
            f"gate, got {passed}/24"
        )
    return {
        "manifest_sha256": manifest_sha,
        "index_sha256": index_sha,
        "index_rows": len(index_rows),
        "transferred_prior_rows": len(prior_rows),
        "diagnostics_rows": len(diag_rows),
        "diagnostics_summary": diag_summary,
        "n_sources_passing_gate": passed,
        "diagnostics": diag_rows,
        "source_cache_count": int(
            manifest.get("inputs", {}).get("source_cache", {}).get("count", 0)
        ),
        "sums": sums,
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
    origin_list = list(origins or stock_config_origins())
    universes = []
    for origin in origin_list:
        path = root / "universe" / f"universe_{origin}.csv"
        if not path.exists():
            raise SystemExit(f"frozen universe missing for {origin}: {path}")
        universes.append(origin)
    tree["universes_present"] = len(universes)
    if confirmation_dir is not None:
        conf = Path(confirmation_dir)
        cells_path = conf / "cells.csv"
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


def stock_config_origins() -> list[str]:
    return cov_config.origins()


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
    origin_stems = {cov_config.source_stem(o) for o in cov_config.origins()}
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
    root = Path(cache_dir) if cache_dir is not None else T021_SOURCE_CACHE_DIR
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
    # pkl bytes must match the sealed byte size; fit_info digests must match
    # confirmation/MANIFEST.json source_fits origins 24/24.
    sec_manifest = common.load_json(sec / "MANIFEST.json")
    sec_files = {
        e["stem"]: e for e in sec_manifest["inputs"]["source_cache"]["files"]
    }
    conf_manifest = common.load_json(conf / "MANIFEST.json")
    conf_fits = {
        row["origin"]: row for row in conf_manifest["source_fits"]["origins"]
    }
    origin_list = list(origins or cov_config.origins())
    if len(conf_fits) != FROZEN_SOURCE_CACHE_TRIPLES:
        raise SystemExit(
            f"confirmation source_fits origins {len(conf_fits)} != "
            f"{FROZEN_SOURCE_CACHE_TRIPLES}"
        )
    fit_matches = 0
    for origin in origin_list:
        stem = cov_config.source_stem(origin)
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


def _verify_joint_tree(
    joint_results_dir: Path | None = None,
    *,
    conf_dir: Path | None = None,
    sec_dir: Path | None = None,
    cells: list[dict] | None = None,
) -> dict:
    joint_root = (
        Path(joint_results_dir)
        if joint_results_dir is not None
        else T021_CONFIRMATION_DIR
    )
    conf = Path(conf_dir) if conf_dir is not None else CONFIRMATION_DIR
    sec = Path(sec_dir) if sec_dir is not None else SECTION11_DIR
    cell_list = list(cells) if cells is not None else cov_config.expected_cells()
    if not joint_root.is_dir():
        raise SystemExit(f"T-021 joint results tree missing: {joint_root}")
    top_files = [p for p in joint_root.iterdir() if p.is_file()]
    names = [p.name for p in top_files]
    expected_counts = {
        "manifest_": EXPECTED_CONFIRMATION_CELLS,
        "units_": EXPECTED_CONFIRMATION_CELLS,
        "forecasts_": EXPECTED_CONFIRMATION_CELLS,
        "source_posterior_": EXPECTED_CONFIRMATION_CELLS,
        "predictive_draws_": EXPECTED_CONFIRMATION_CELLS,
        "per_horizon_errors_": EXPECTED_CONFIRMATION_CELLS,
        "transferred_prior_": EXPECTED_SECTION11_TRANSFERRED_PRIORS,
    }
    counts = {}
    for prefix, expected_n in expected_counts.items():
        n = sum(1 for name in names if name.startswith(prefix))
        if n != expected_n:
            raise SystemExit(
                f"T-021 results tree {prefix}* count {n} != {expected_n} ({joint_root})"
            )
        counts[prefix.rstrip("_")] = n
    allowed_other = {"summary_by_config.csv"}
    unexpected_files = sorted(
        name
        for name in names
        if name not in allowed_other
        and not any(name.startswith(prefix) for prefix in expected_counts)
    )
    if unexpected_files:
        raise SystemExit(
            f"T-021 results tree unexpected top-level file(s): {unexpected_files[:5]}"
        )
    cache = joint_root / "source_cache"
    if not cache.is_dir():
        raise SystemExit(f"T-021 results tree missing source_cache dir: {cache}")

    conf_rows = {
        (row["config"], row["origin"], int(row["seed"])): row
        for row in _read_csv_rows(conf / "cells.csv")
    }
    sec_rows: dict[str, dict] = {}
    for row in _read_csv_rows(sec / "index.csv"):
        if row.get("role") == "transferred_prior":
            sec_rows[row["tag"]] = row
    units_matched = 0
    priors_matched = 0
    prior_payloads: dict[str, dict] = {}
    for cell in cell_list:
        key = (cell["joint_config"], cell["origin"], int(cell["seed"]))
        if key not in conf_rows:
            raise SystemExit(f"confirmation cells.csv lacks joint cell {key}")
        row = conf_rows[key]
        units_path = joint_root / f"units_{cell['joint_tag']}.csv"
        if not units_path.exists():
            raise SystemExit(f"T-021 joint units missing: {units_path.name}")
        actual_units = _sha256(units_path)
        if actual_units != row["units_sha256"]:
            raise SystemExit(
                f"T-021 joint units sha256 mismatch for {cell['joint_tag']}: "
                f"{actual_units} != confirmation {row['units_sha256']}"
            )
        units_matched += 1
        if cell["joint_tag"] not in sec_rows:
            raise SystemExit(
                f"section11 index lacks joint prior for {cell['joint_tag']}"
            )
        prior_row = sec_rows[cell["joint_tag"]]
        prior_path = joint_root / prior_row["path"]
        if not prior_path.exists():
            raise SystemExit(f"T-021 joint prior missing: {prior_path.name}")
        actual_prior = _sha256(prior_path)
        if actual_prior != prior_row["sha256"]:
            raise SystemExit(
                f"T-021 joint prior sha256 mismatch for {cell['joint_tag']}: "
                f"{actual_prior} != section11 {prior_row['sha256']}"
            )
        priors_matched += 1
        prior_payloads[cell["joint_tag"]] = common.load_json(prior_path)

    # One unique prior per origin: verify schema and that both finalists'
    # joint matrices are identical at the origin (DESIGN.md §6).
    unique_verified = 0
    for origin in cov_config.origins():
        origin_cells = [c for c in cell_list if c["origin"] == origin]
        canon = next(c for c in origin_cells if c["joint_config"] == "seasonal_reg_on")
        other = next(c for c in origin_cells if c["joint_config"] == "transfer_only")
        a = prior_payloads[canon["joint_tag"]]
        b = prior_payloads[other["joint_tag"]]
        for tag, payload in ((canon["joint_tag"], a), (other["joint_tag"], b)):
            if payload.get("label") != "prior_from_idata_mvn":
                raise SystemExit(
                    f"joint prior {tag} label {payload.get('label')!r} != prior_from_idata_mvn"
                )
            joint = payload.get("joint") or {}
            if not joint.get("correlation") or joint.get("size") is None:
                raise SystemExit(
                    f"joint prior {tag} lacks joint.correlation / joint.size"
                )
            variables = payload.get("variables") or {}
            if not variables:
                raise SystemExit(f"joint prior {tag} lacks per-variable blocks")
            for name, spec in variables.items():
                if "correlation" not in spec:
                    raise SystemExit(
                        f"joint prior {tag} variable {name!r} lacks correlation"
                    )
        for key in ("mapping", "joint", "variables"):
            if a.get(key) != b.get(key):
                raise SystemExit(
                    f"joint priors for {origin} differ between finalists on {key!r}"
                )
        if a.get("source_draws_sha256") != b.get("source_draws_sha256"):
            raise SystemExit(
                f"joint priors for {origin} differ in source_draws_sha256"
            )
        unique_verified += 1
    return {
        "path": _display_path(joint_root),
        "counts": counts,
        "units_matched": units_matched,
        "priors_matched": priors_matched,
        "unique_priors_verified": unique_verified,
        "prior_schema_ok": True,
    }


def _sealed_bundles() -> dict:
    out = {}
    for name in SEALED_BUNDLES:
        info = _verify_sums_dir(FIXED_DIR / name, name)
        if name == "reaudit":
            if info["files"] != FROZEN_REAUDIT_FILES:
                raise SystemExit(
                    f"sealed bundle red: reaudit SHA256SUMS entries {info['files']} != "
                    f"{FROZEN_REAUDIT_FILES}"
                )
            status = common.load_json(FIXED_DIR / "reaudit" / "FINDING_STATUS.json")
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
            audit_manifest = common.load_json(FIXED_DIR / "reaudit" / "MANIFEST.json")
            if len(audit_manifest.get("logs", [])) != 44:
                raise SystemExit(
                    "sealed bundle red: reaudit MANIFEST.logs "
                    f"{len(audit_manifest.get('logs', []))} != 44"
                )
        out[name] = info
    return out


def _sealed_record(sealed: dict) -> dict:
    """Stable projection of sealed-bundle status: file counts/ok only.

    SHA256SUMS digests are verified green at collect/check time rather than
    pinned in MANIFEST.json: the disclosed re-audit reseal after the README
    edit changes reaudit/** and would otherwise make the manifest digest
    depend on the README that cites it.
    """
    return {
        name: {key: value for key, value in item.items() if key != "sums_sha256"}
        for name, item in sealed.items()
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
    check_sealed: bool = True,
    check_data: bool = True,
    check_source_cache: bool = True,
    check_joint: bool = True,
    check_disk: bool = True,
    check_active: bool = False,
    config_path: Path | None = None,
    protocol_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    data_dir: Path | None = None,
    source_cache_dir: Path | None = None,
    joint_results_dir: Path | None = None,
) -> dict:
    design_sha = design_digest()
    config_sha = _verify_frozen_config(config_path)
    origins_info = _verify_origins(protocol_dir)
    confirmation_info = _verify_confirmation(confirmation_dir)
    section11_info = _verify_section11(section11_dir)
    sealed_info = _sealed_bundles() if check_sealed else {}
    disk = _check_disk_free() if check_disk else {}
    cells = cov_config.expected_cells()
    data_info = None
    if check_data:
        data_info = _verify_data_tree(
            data_dir,
            cov_config.origins(),
            confirmation_dir=confirmation_dir or CONFIRMATION_DIR,
        )
    source_cache_info = None
    if check_source_cache:
        source_cache_info = _verify_source_cache(
            source_cache_dir,
            sec_dir=section11_dir,
            conf_dir=confirmation_dir,
            origins=cov_config.origins(),
        )
    joint_info = None
    if check_joint:
        joint_info = _verify_joint_tree(
            joint_results_dir,
            conf_dir=confirmation_dir,
            sec_dir=section11_dir,
            cells=cells,
        )
    active = _active_experiments()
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
        "section11": section11_info,
        "sealed_bundles": sealed_info,
        "disk": disk,
        "data_tree": data_info,
        "source_cache": source_cache_info,
        "joint_tree": joint_info,
        "active_experiments": active,
        "cells": cells,
    }


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


def run_preflight(out_path: Path | None = None, *, write: bool = True) -> dict:
    info = _verify_frozen_inputs(check_active=True)
    section11 = info["section11"]
    confirmation = info["confirmation"]
    payload = {
        "schema": "vangja-covariance-evaluation-preflight-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": "ok",
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "design": {
            "path": DESIGN_PATH_REL,
            "sha256": info["design_sha256"],
            "sidecar_sha256": _sha256(DESIGN_SIDECAR),
        },
        "active_experiments": {"count": 0, "active": []},
        "inputs": {
            "stocks_config": {
                "path": _display_path(CONFIG_PATH),
                "sha256": info["config_sha256"],
                "expected": FROZEN_CONFIG_SHA,
            },
            "origins": info["origins"],
            "confirmation": {
                "manifest_sha256": confirmation["manifest_sha256"],
                "cells_sha256": confirmation["cells_sha256"],
                "cells_rows": confirmation["cells_rows"],
                "sums": confirmation["sums"],
            },
            "section11": {
                "manifest_sha256": section11["manifest_sha256"],
                "index_sha256": section11["index_sha256"],
                "index_rows": section11["index_rows"],
                "transferred_prior_rows": section11["transferred_prior_rows"],
                "diagnostics_rows": section11["diagnostics_rows"],
                "diagnostics_summary": section11["diagnostics_summary"],
                "n_sources_passing_gate": section11["n_sources_passing_gate"],
                "sums": section11["sums"],
            },
            "covariance_comparison": {
                "files": {
                    name: {
                        "sha256": _sha256(COVARIANCE_TASK_DIR / name),
                        "bytes": (COVARIANCE_TASK_DIR / name).stat().st_size,
                    }
                    for name in (
                        "DESIGN.md",
                        "DESIGN.sha256",
                        "__init__.py",
                        "config.py",
                        "compare.py",
                        "run.py",
                    )
                }
            },
            "data_tree": info["data_tree"],
            "source_cache": info["source_cache"],
            "joint_tree": info["joint_tree"],
            "sealed_bundles": info["sealed_bundles"],
            "disk": info["disk"],
        },
        "counts": {
            "origins": EXPECTED_ORIGINS,
            "twins": EXPECTED_TWINS,
            "marginal_cells": EXPECTED_MARGINAL_CELLS,
            "joint_units": EXPECTED_JOINT_UNITS,
            "joint_unique_priors": EXPECTED_JOINT_UNIQUE_PRIORS,
            "joint_priors": EXPECTED_SECTION11_TRANSFERRED_PRIORS,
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


def _plan_inputs() -> dict:
    """Deterministic frozen-input digests read only from committed metadata."""
    origins_info = _verify_origins()
    confirmation = _verify_confirmation()
    section11 = _verify_section11()
    design_sha = design_digest()
    config_sha = _verify_frozen_config()
    source_cache_entries = _source_cache_expected_entries()
    joint_digests = cov_config.joint_artifact_digests()
    joint_units = {
        cell["joint_tag"]: joint_digests[cell["joint_tag"]]["units"]["sha256"]
        for cell in cov_config.expected_cells()
    }
    joint_priors = {
        cell["joint_tag"]: joint_digests[cell["joint_tag"]]["transferred_prior"]["sha256"]
        for cell in cov_config.expected_cells()
    }
    return {
        "design": {"path": DESIGN_PATH_REL, "sha256": design_sha},
        "stocks_config": {
            "path": _display_path(CONFIG_PATH),
            "sha256": config_sha,
        },
        "confirmation_origins_csv": {
            "path": "fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv",
            "sha256": origins_info["sha256"],
        },
        "confirmation_origins_sha256_file": {
            "path": "fixed_case_studies/protocol/CONFIRMATION_ORIGINS.sha256",
            "sha256": origins_info["sidecar_sha256"],
        },
        "confirmation_manifest_json": {
            "path": "fixed_case_studies/confirmation/MANIFEST.json",
            "sha256": confirmation["manifest_sha256"],
        },
        "confirmation_cells_csv": {
            "path": "fixed_case_studies/confirmation/cells.csv",
            "sha256": confirmation["cells_sha256"],
        },
        "section11_manifest_json": {
            "path": "fixed_case_studies/section11/MANIFEST.json",
            "sha256": section11["manifest_sha256"],
        },
        "section11_index_csv": {
            "path": "fixed_case_studies/section11/index.csv",
            "sha256": section11["index_sha256"],
        },
        "section11_diagnostics_csv": {
            "path": "fixed_case_studies/section11/diagnostics.csv",
            "sha256": _sha256(SECTION11_DIR / "diagnostics.csv"),
        },
        "covariance_comparison": {
            name: _sha256(COVARIANCE_TASK_DIR / name)
            for name in (
                "DESIGN.md",
                "DESIGN.sha256",
                "__init__.py",
                "config.py",
                "compare.py",
                "run.py",
            )
        },
        "data_tree": {
            "files": FROZEN_DATA_FILES,
            "bytes": FROZEN_DATA_BYTES,
            "digest": FROZEN_DATA_DIGEST,
            "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
        },
        "source_cache": {
            "files": FROZEN_SOURCE_CACHE_FILES,
            "triples": FROZEN_SOURCE_CACHE_TRIPLES,
            "entries": source_cache_entries,
        },
        "joint_comparator": {
            "units": joint_units,
            "priors": joint_priors,
        },
        "uv_lock": {
            "path": "uv.lock",
            "sha256": _sha256(REPO_ROOT / "uv.lock"),
        },
    }


def build_plan() -> dict:
    design_sha = design_digest()
    config_sha = _verify_frozen_config()
    cells = cov_config.expected_cells()
    if len(cells) != EXPECTED_MARGINAL_CELLS:
        raise SystemExit(
            f"expected {EXPECTED_MARGINAL_CELLS} marginal cells, got {len(cells)}"
        )
    source_digests = cov_config.source_cache_digests()
    joint_digests = cov_config.joint_artifact_digests()
    section11_tags = {row["tag"] for row in cov_config.section11_index()}
    marginal_tags = [c["marginal_tag"] for c in cells]
    if len(set(marginal_tags)) != len(marginal_tags):
        raise SystemExit("marginal tags are not unique")
    collisions = sorted(set(marginal_tags) & section11_tags)
    if collisions:
        raise SystemExit(f"marginal tags collide with sealed section11 tags: {collisions}")

    plan_cells = []
    for cell in cells:
        source = source_digests[cell["source_stem"]]
        joint = joint_digests[cell["joint_tag"]]
        source_seed = int(cell["source_stem"].rsplit("seed", 1)[1])
        plan_cells.append(
            {
                **cell,
                "source_seed": source_seed,
                "source_method": "nuts",
                "save_uncertainty": True,
                "source_pkl_sha256": source["pkl_sha256"],
                "source_t_scale_sha256": source["t_scale_sha256"],
                "source_fit_info_sha256": source["fit_info_sha256"],
                "source_cache_bytes": source["bytes"],
                "joint_units_sha256": joint["units"]["sha256"],
                "joint_units_n_units": joint["units"]["n_units"],
                "joint_units_n_excluded": joint["units"]["n_excluded"],
                "joint_units_n_failures": joint["units"]["n_failures"],
                "joint_prior_sha256": joint["transferred_prior"]["sha256"],
            }
        )
    _passed, diag_summary = _diagnostics_gate(
        _read_csv_rows(SECTION11_DIR / "diagnostics.csv")
    )
    return {
        "schema": "vangja-covariance-evaluation-plan-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": "planned_not_run",
        "design_sha256": design_sha,
        "stocks_config_sha256": config_sha,
        "protocol": "Vangja-project/REVIEW/PROTOCOL.md §8",
        "counts": {
            "origins": EXPECTED_ORIGINS,
            "twins": EXPECTED_TWINS,
            "marginal_cells": len(plan_cells),
            "joint_units": EXPECTED_JOINT_UNITS,
            "joint_unique_priors": EXPECTED_JOINT_UNIQUE_PRIORS,
        },
        "origins": cov_config.origins(),
        "twin_names": list(cov_config.MARGINAL_CONFIGS),
        "seed_policy": {
            "base_seed": common.BASE_SEED,
            "target_seed_rule": (
                "twin reuses comparator seed_for(origin_index, config_index): "
                "seasonal_reg_on_marginal = seed_for(oi, 0) = 42 + 100*oi; "
                "transfer_only_marginal = seed_for(oi, 2) = 44 + 100*oi"
            ),
            "source_seed_rule": (
                "source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1); "
                "same cached NUTS source triple per origin as the joint comparator"
            ),
            "no_seed_averaging": True,
        },
        "endpoint": {
            "unit": "series x origin",
            "metric": "Relative MAE vs persistence (frozen definition)",
            "difference": compare.DIFF_COLUMN,
            "difference_definition": (
                "rel_mae(marginal) - rel_mae(joint); positive favours joint"
            ),
            "aggregate": "median over paired units (per twin, per origin, pooled)",
            "bootstrap": {
                "fn": "fixed_case_studies.common.two_way_block_bootstrap",
                "n_iter": compare.BOOTSTRAP_ITERATIONS,
                "seed": compare.BOOTSTRAP_SEED,
                "block_by": compare.BOOTSTRAP_BLOCK_BY,
                "inference": (
                    "descriptive interval only; prop_diff_lt_0 is a share, never "
                    "a p-value; no nominal significance claim"
                ),
            },
            "exclusions": (
                "units excluded in either arm (persistence denominator below "
                "REL_MAE_EPSILON) or non-finite Relative MAE are dropped "
                "before pairing and counted"
            ),
        },
        "covariance_summary": {
            "source": (
                "one joint transferred_prior_<joint_tag>.json payload per origin "
                "(label prior_from_idata_mvn); both finalists' joint matrices are "
                "identical at an origin, verified for all 24 origins"
            ),
            "source_usability_gate": {
                "thresholds": dict(compare.SOURCE_USABILITY_THRESHOLDS),
                "committed_diagnostics": {
                    **diag_summary,
                    "note": (
                        "every recorded source fails the gate; covariance_usable "
                        "is false and classification is no_empirical_claim before "
                        "any marginal fit"
                    ),
                },
            },
            "meaningful_covariance_rule": {
                "expected_origins": EXPECTED_ORIGINS,
                "min_sources_usable_fraction": compare.MIN_SOURCES_USABLE_FRACTION,
                "min_meaningful_origin_fraction": compare.MIN_MEANINGFUL_ORIGIN_FRACTION,
                "max_abs_offdiag_at_least": compare.MEANINGFUL_MAX_ABS_OFFDIAG,
                "median_abs_offdiag_at_least": compare.MEANINGFUL_MEDIAN_ABS_OFFDIAG,
            },
        },
        "classification": {
            "keys": list(compare.CLASSIFICATION_LABELS),
            "labels": dict(compare.CLASSIFICATION_LABELS),
            "protocol_wording": dict(PROTOCOL_CLASSIFICATION_WORDING),
            "rule": (
                "comparison not performed or <75% of the 24 sources usable -> "
                "no empirical covariance claim (recorded as 'attempted; no source "
                "posterior meets the usability gate, so no covariance evidence "
                "exists', never 'not performed'); usable and no meaningful "
                "covariance -> package capability only; usable and meaningful -> "
                "secondary (main unreachable in this MAP-only design)"
            ),
            "practical_gain_rule": (
                "both per-twin paired medians > 0, descriptive Boolean only; "
                "never lifts the outcome above secondary and is never attributed "
                "to covariance"
            ),
            "main_reachable": False,
        },
        "non_selection": (
            "This stage never selects, ranks or re-scores a configuration. "
            "SELECTED_CONFIG stays seasonal_reg_on; no twin enters stocks.CONFIGS, "
            "MAIN_MATRIX, TARGETED, CONFIRMATION_CONFIGS or SELECTED_CONFIG."
        ),
        "non_claims": list(NON_CLAIMS),
        "expected_tables": list(BUNDLE_TABLES),
        "expected_counts": {
            "marginal_cells": EXPECTED_MARGINAL_CELLS,
            "joint_units_verified": EXPECTED_JOINT_UNITS,
            "joint_unique_priors_verified": EXPECTED_JOINT_UNIQUE_PRIORS,
            "marginal_units_csv": EXPECTED_MARGINAL_CELLS,
            "marginal_manifests": EXPECTED_MARGINAL_CELLS,
            "marginal_forecasts_csv": EXPECTED_MARGINAL_CELLS,
            "marginal_source_posterior_nc": EXPECTED_MARGINAL_CELLS,
            "marginal_transferred_prior_json": EXPECTED_MARGINAL_CELLS,
            "marginal_predictive_draws_npz": EXPECTED_MARGINAL_CELLS,
            "marginal_per_horizon_errors_csv": EXPECTED_MARGINAL_CELLS,
            "map_optimizer_diagnostics_rows": EXPECTED_MARGINAL_CELLS + EXPECTED_JOINT_UNITS,
        },
        "planned_artifacts_per_cell": [
            "manifest_<marginal_tag>.json (uncertainty block, label parametric_mean_sd)",
            "units_<marginal_tag>.csv",
            "forecasts_<marginal_tag>.csv",
            "source_posterior_<marginal_tag>.nc",
            "transferred_prior_<marginal_tag>.json (label parametric_mean_sd)",
            "predictive_draws_<marginal_tag>.npz (label map_residual_heuristic)",
            "per_horizon_errors_<marginal_tag>.csv",
        ],
        "cells": plan_cells,
        "inputs": _plan_inputs(),
    }


def plan_manifest(plan: dict) -> dict:
    plan_sha = hashlib.sha256(_json_text(plan).encode()).hexdigest()
    return {
        "schema": "vangja-covariance-evaluation-plan-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": "planned_not_run",
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "plan_sha256": plan_sha,
        "design_sha256": plan["design_sha256"],
        "stocks_config_sha256": plan["stocks_config_sha256"],
        "command": (
            "uv run python fixed_case_studies/stocks/13_covariance_comparison.py "
            "--plan --out <dir>"
        ),
        "counts": plan["counts"],
        "expected_counts": plan["expected_counts"],
        "expected_tables": plan["expected_tables"],
        "planned_artifacts_per_cell": plan["planned_artifacts_per_cell"],
        "cells": [
            {
                "marginal_tag": c["marginal_tag"],
                "joint_tag": c["joint_tag"],
                "origin": c["origin"],
                "joint_config": c["joint_config"],
                "marginal_config": c["marginal_config"],
                "seed": c["seed"],
                "source_seed": c["source_seed"],
                "source_stem": c["source_stem"],
                "source_pkl_sha256": c["source_pkl_sha256"],
                "joint_units_sha256": c["joint_units_sha256"],
                "joint_prior_sha256": c["joint_prior_sha256"],
            }
            for c in plan["cells"]
        ],
        "inputs": plan["inputs"],
        "non_claims": plan["non_claims"],
        "does_not": [
            "fit any model or read any dataset/market data",
            "fetch data or touch the network",
            "select, rank or re-score a configuration",
            "write the frozen T-021/T-012/T-009 results trees or a sealed bundle",
        ],
    }


def write_plan(out_dir: Path | None = None) -> dict:
    plan = build_plan()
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


# ---------------------------------------------------------------------------
# Source-cache gate and cell validation
# ---------------------------------------------------------------------------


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


def _prepare_source_cache(frozen_cache: Path, root: Path, entries: dict) -> dict:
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


def cell_paths(root: Path, tag: str) -> dict[str, Path]:
    return {
        "manifest": root / f"manifest_{tag}.json",
        "units": root / f"units_{tag}.csv",
        "forecasts": root / f"forecasts_{tag}.csv",
        "transferred_prior": root / f"transferred_prior_{tag}.json",
        "source_posterior": root / f"source_posterior_{tag}.nc",
        "predictive_draws": root / f"predictive_draws_{tag}.npz",
        "per_horizon_errors": root / f"per_horizon_errors_{tag}.csv",
    }


def _cell_present(root: Path, cell: dict) -> bool:
    paths = cell_paths(Path(root), cell["marginal_tag"])
    return bool(paths["manifest"].exists() and paths["units"].exists())


def _refuse_frozen_results_root(root: Path, *, joint_results_dir: Path | None = None) -> None:
    resolved = Path(root).resolve()
    forbidden = [
        CONFIRMATION_DIR.resolve(),
        SECTION11_DIR.resolve(),
        COVARIANCE_TASK_DIR.resolve(),
        T021_CONFIRMATION_DIR.resolve(),
        T021_TREE.resolve(),
    ]
    if joint_results_dir is not None:
        forbidden.append(Path(joint_results_dir).resolve())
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
        COVARIANCE_TASK_DIR.resolve(),
        PROTOCOL_DIR.resolve(),
        DATA_DIR.resolve(),
        T021_CONFIRMATION_DIR.resolve(),
        T021_TREE.resolve(),
    ] + [(FIXED_DIR / name).resolve() for name in SEALED_BUNDLES]
    for path in frozen_paths:
        if resolved == path or path in resolved.parents or resolved in path.parents:
            raise SystemExit(
                f"Refusing bundle under a frozen/sealed tree: {bundle} overlaps {path}"
            )


def _map_optimizer_row(
    cell_type: str,
    tag: str,
    origin: str,
    config: str,
    seed: int,
    manifest: dict,
) -> dict:
    fit_info = manifest.get("fit_info") or {}
    diag = fit_info.get("map_diagnostics") or {}
    if fit_info.get("method") not in common.MAP_METHODS:
        raise SystemExit(
            f"MAP optimizer diagnostics for {cell_type} cell {tag}: fit_info.method "
            f"{fit_info.get('method')!r} is not MAP"
        )
    if not isinstance(diag, dict) or not diag:
        raise SystemExit(
            f"MAP optimizer diagnostics missing for {cell_type} cell {tag}"
        )
    return {
        "cell_type": cell_type,
        "tag": tag,
        "origin": origin,
        "config": config,
        "seed": int(seed),
        "stage": manifest.get("stage", ""),
        "method": fit_info.get("method"),
        "termination_status": diag.get("status"),
        "termination_message": diag.get("message", ""),
        "objective": diag.get("fun"),
        "gradient_norm": diag.get("jac_l2"),
        "l2_param_norm": diag.get("x_l2"),
        "nit": diag.get("nit"),
        "nfev": diag.get("nfev"),
        "njev": diag.get("njev"),
        "success": bool(diag.get("success")),
    }


def _load_transferred_prior(path: Path, tag: str) -> dict:
    if not path.exists():
        raise SystemExit(f"cell {tag}: missing transferred_prior {path.name}")
    payload = common.load_json(path)
    if payload.get("label") != "parametric_mean_sd":
        raise SystemExit(
            f"cell {tag}: transferred_prior label {payload.get('label')!r} != "
            "'parametric_mean_sd'"
        )
    if payload.get("transfer_mode") != "marginal":
        raise SystemExit(
            f"cell {tag}: transferred_prior transfer_mode "
            f"{payload.get('transfer_mode')!r} != 'marginal'"
        )
    if payload.get("joint_covariance_used") is not False:
        raise SystemExit(
            f"cell {tag}: transferred_prior joint_covariance_used "
            f"{payload.get('joint_covariance_used')!r} is not false"
        )
    if "joint" in payload:
        raise SystemExit(f"cell {tag}: marginal transferred_prior carries a joint block")
    gaps = payload.get("structural_gaps") or []
    if "joint_covariance_not_used" not in gaps:
        raise SystemExit(
            f"cell {tag}: marginal transferred_prior lacks structural gap "
            "'joint_covariance_not_used'"
        )
    if not payload.get("source_draws_sha256"):
        raise SystemExit(f"cell {tag}: marginal transferred_prior lacks source_draws_sha256")
    return payload


def _validate_marginal_cell(
    root: Path,
    cell: dict,
    *,
    joint_prior: dict | None = None,
    failures_by_cell: dict | None = None,
) -> dict:
    root = Path(root)
    tag = cell["marginal_tag"]
    twin = cell["marginal_config"]
    paths = cell_paths(root, tag)
    for role, path in paths.items():
        if not path.exists():
            raise SystemExit(f"marginal cell {tag}: missing {role} file {path.name}")
    manifest = common.load_json(paths["manifest"])
    if manifest.get("stage") != STAGE:
        raise SystemExit(
            f"cell {tag}: manifest stage {manifest.get('stage')!r} != {STAGE!r}"
        )
    if manifest.get("study") != STUDY:
        raise SystemExit(f"cell {tag}: manifest study {manifest.get('study')!r} != {STUDY!r}")
    if manifest.get("origin") != cell["origin"]:
        raise SystemExit(
            f"cell {tag}: manifest origin {manifest.get('origin')!r} != {cell['origin']!r}"
        )
    if manifest.get("config") != twin:
        raise SystemExit(
            f"cell {tag}: manifest config {manifest.get('config')!r} != {twin!r}"
        )
    if int(manifest.get("seed", -1)) != int(cell["seed"]):
        raise SystemExit(
            f"cell {tag}: manifest seed {manifest.get('seed')!r} != {cell['seed']!r}"
        )
    fit_method = (manifest.get("fit_info") or {}).get("method")
    if fit_method not in common.MAP_METHODS:
        raise SystemExit(
            f"cell {tag}: target fit_info.method {fit_method!r} is not MAP "
            f"({sorted(common.MAP_METHODS)})"
        )
    block = manifest.get("uncertainty")
    try:
        common.verify_uncertainty_block(block, root)
    except common.UncertaintyArtifactError as err:
        raise SystemExit(f"cell {tag}: uncertainty block invalid: {err}") from err
    if block.get("posterior_predictive_label") != "map_residual_heuristic":
        raise SystemExit(
            f"cell {tag}: posterior_predictive_label "
            f"{block.get('posterior_predictive_label')!r} != 'map_residual_heuristic'"
        )
    files = block.get("files") or {}
    for role in ("source_posterior", "transferred_prior", "predictive_draws", "per_horizon_errors"):
        if role not in files:
            raise SystemExit(f"cell {tag}: uncertainty block lacks role {role}")
    tp_entry = files["transferred_prior"]
    if tp_entry.get("label") != "parametric_mean_sd":
        raise SystemExit(
            f"cell {tag}: uncertainty transferred_prior label "
            f"{tp_entry.get('label')!r} != 'parametric_mean_sd'"
        )
    if tp_entry.get("transfer_mode") != "marginal":
        raise SystemExit(
            f"cell {tag}: uncertainty transferred_prior transfer_mode "
            f"{tp_entry.get('transfer_mode')!r} != 'marginal'"
        )
    if tp_entry.get("joint_covariance_used") is not False:
        raise SystemExit(
            f"cell {tag}: uncertainty transferred_prior joint_covariance_used is not false"
        )
    payload = _load_transferred_prior(paths["transferred_prior"], tag)
    if joint_prior is not None:
        expected_draws = joint_prior.get("source_draws_sha256")
        if payload.get("source_draws_sha256") != expected_draws:
            raise SystemExit(
                f"cell {tag}: source_draws_sha256 {payload.get('source_draws_sha256')} "
                f"!= joint comparator {expected_draws}"
            )
    if payload.get("transfer_mode") != "marginal" or payload.get("joint_covariance_used") is not False:
        raise SystemExit(f"cell {tag}: transferred_prior label/schema mismatch")

    frame = pd.read_csv(paths["units"])
    try:
        compare.validate_units_frame(frame, label=tag)
    except ValueError as err:
        raise SystemExit(f"cell {tag}: {err}") from err
    if frame.empty:
        raise SystemExit(f"cell {tag}: units frame is empty")
    if set(frame["origin"].astype(str)) != {cell["origin"]}:
        raise SystemExit(f"cell {tag}: units origin mismatch")
    if set(frame["config"].astype(str)) != {twin}:
        raise SystemExit(f"cell {tag}: units config mismatch")
    if set(frame["seed"].astype(int)) != {int(cell["seed"])}:
        raise SystemExit(f"cell {tag}: units seed mismatch")
    if frame["series"].duplicated().any():
        dups = sorted(set(frame.loc[frame["series"].duplicated(), "series"]))[:5]
        raise SystemExit(f"cell {tag}: duplicate series rows in units: {dups}")
    excluded = frame["excluded"].astype(bool)
    agg = common.aggregate_rel_mae(frame)
    n_failures = int((failures_by_cell or {}).get((cell["origin"], twin), 0))
    digests = {
        role: _sha256(path) for role, path in paths.items()
    }
    return {
        "cell": cell,
        "units": frame,
        "manifest": manifest,
        "prior": payload,
        "digests": digests,
        "n_units": len(frame),
        "n_excluded": int(excluded.sum()),
        "n_failures": n_failures,
        "median_rel_mae": agg["median"],
        "label": payload.get("label"),
        "transfer_mode": payload.get("transfer_mode"),
        "joint_covariance_used": payload.get("joint_covariance_used"),
        "structural_gaps": payload.get("structural_gaps") or [],
        "source_draws_sha256": payload.get("source_draws_sha256"),
        "fit_run_commit": manifest.get("commit"),
    }


# ---------------------------------------------------------------------------
# Run / resume
# ---------------------------------------------------------------------------


def run(
    results_root: Path | None = None,
    *,
    origins: list[str] | None = None,
    max_new_cells: int | None = None,
    progress_file: Path | None = None,
    progressbar: bool = False,
    joint_results_dir: Path | None = None,
    frozen_source_cache_dir: Path | None = None,
) -> int:
    root = Path(results_root) if results_root is not None else _default_results_root()
    joint_root = (
        Path(joint_results_dir)
        if joint_results_dir is not None
        else _default_joint_results_root()
    )
    frozen_cache = (
        Path(frozen_source_cache_dir)
        if frozen_source_cache_dir is not None
        else T021_SOURCE_CACHE_DIR
    )
    _refuse_frozen_results_root(root, joint_results_dir=joint_root)
    root.mkdir(parents=True, exist_ok=True)
    design_digest()
    plan = build_plan()
    entries = plan["inputs"]["source_cache"]["entries"]
    if len(entries) != FROZEN_SOURCE_CACHE_FILES:
        raise SystemExit(f"plan source cache entries {len(entries)} != {FROZEN_SOURCE_CACHE_FILES}")
    # Verify frozen data/source/joint metadata before the first fit; do not
    # check active experiments here (this queued job is the active experiment).
    _verify_frozen_inputs(
        check_sealed=True,
        check_data=True,
        check_source_cache=True,
        check_joint=True,
        check_disk=False,
        check_active=False,
        source_cache_dir=frozen_cache,
        joint_results_dir=joint_root,
    )
    all_origins = list(plan["origins"])
    selected_origins = list(origins) if origins else list(all_origins)
    unknown = sorted(set(selected_origins) - set(all_origins))
    if unknown:
        raise SystemExit(f"Refusing to run: origins not in frozen origins: {unknown}")
    cells = [c for c in plan["cells"] if c["origin"] in selected_origins]
    expected_cells = len(cells)
    pre_snapshot = _prepare_source_cache(frozen_cache, root, entries)
    _verify_source_cache_ready(root / "source_cache", entries)
    run_context = {
        "argv": list(sys.argv),
        "commit_sha": _commit_sha_or_unknown(),
        "stage": STAGE,
        "source_method": "nuts",
        "target_inference": "mapx",
        "results_root": str(root),
        "selected_origins": selected_origins,
        "expected_cells": expected_cells,
        "command": (
            "cd <worktree> && uv run python "
            "fixed_case_studies/stocks/13_covariance_comparison.py --run --resume"
        ),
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
    completed_before = sum(1 for c in cells if _cell_present(root, c))
    print(
        f"[covariance_evaluation] run dir {root} | {expected_cells} cells selected "
        f"({len(set(selected_origins))} origins x {EXPECTED_TWINS} marginal twins) | "
        f"{completed_before} already complete",
        flush=True,
    )
    # Load the joint comparator prior payloads read-only (schema/digests were
    # verified above; no joint cell is ever refitted or re-derived).
    joint_priors = {}
    for cell in cells:
        prior_path = joint_root / f"transferred_prior_{cell['joint_tag']}.json"
        joint_priors[cell["joint_tag"]] = common.load_json(prior_path)
    failures_path = root / "failures.csv"
    failures_by_cell: dict[tuple[str, str], int] = {}
    if failures_path.exists():
        for row in _read_csv_rows(failures_path):
            key = (row.get("origin"), row.get("config"))
            failures_by_cell[key] = failures_by_cell.get(key, 0) + 1
    new_cells = 0
    failed = 0
    _STOP_REQUESTED["value"] = False
    try:
        signal.signal(signal.SIGUSR1, _on_sigusr1)
    except ValueError:
        pass
    for cell in cells:
        tag = cell["marginal_tag"]
        if _cell_present(root, cell):
            _validate_marginal_cell(
                root,
                cell,
                joint_prior=joint_priors.get(cell["joint_tag"]),
                failures_by_cell=failures_by_cell,
            )
            common.progress_tick(tag, cached=True)
            continue
        if max_new_cells is not None and new_cells >= max_new_cells:
            break
        _verify_source_cache_ready(root / "source_cache", entries)
        universe = runner.get_universe_for_origin(cell["origin"], require_frozen=True)
        cfg = cov_config.MARGINAL_CONFIGS[cell["joint_config"]]
        if cfg.tune_method != "parametric":
            raise SystemExit(f"twin {cfg.name} tune_method {cfg.tune_method!r} != 'parametric'")
        started = time.time()
        with offline_loader_guard() as yf:
            if not getattr(yf.download, "_vangja_offline_stub", False):
                raise SystemExit("Refusing to run: offline loader guard was not active")
            try:
                runner.run_cell(
                    cfg,
                    cell["origin"],
                    STAGE,
                    universe,
                    seed=int(cell["seed"]),
                    source_method="nuts",
                    out_dir=root,
                    max_stocks=None,
                    progressbar=progressbar,
                    horizon_days=None,
                    save_uncertainty=True,
                )
            except Exception as err:
                failed += 1
                common.progress_finish("failed", failed_cell=tag)
                print(
                    f"[covariance_evaluation] FAILED {cfg.name} :: {cell['origin']} :: "
                    f"seed {cell['seed']}: {type(err).__name__}: {err}",
                    flush=True,
                )
                raise SystemExit(
                    f"Refusing to continue: marginal cell {tag} failed "
                    f"({type(err).__name__}: {err}); predeclared stop rule"
                ) from err
        failed_now = {}
        if failures_path.exists():
            for row in _read_csv_rows(failures_path):
                key = (row.get("origin"), row.get("config"))
                failed_now[key] = failed_now.get(key, 0) + 1
            failures_by_cell = failed_now
        loaded = _validate_marginal_cell(
            root,
            cell,
            joint_prior=joint_priors.get(cell["joint_tag"]),
            failures_by_cell=failures_by_cell,
        )
        new_cells += 1
        print(
            f"[covariance_evaluation] {cfg.name} :: {cell['origin']} :: "
            f"seed {cell['seed']} :: {time.time() - started:.1f}s :: "
            f"n_units={loaded['n_units']} excluded={loaded['n_excluded']}",
            flush=True,
        )
        common.release_fit_memory()
        if _STOP_REQUESTED["value"]:
            _verify_source_cache_post(root, entries, pre_snapshot)
            common.progress_finish("interrupted", exit_code=99)
            print("[covariance_evaluation] interrupted after a checkpointed cell", flush=True)
            return 99
    _verify_source_cache_post(root, entries, pre_snapshot)
    if max_new_cells is not None and new_cells >= max_new_cells:
        common.progress_finish("finished", stopped_after_max_new_cells=True)
        print(
            f"[covariance_evaluation] stopped after {new_cells} new cell(s) "
            "(--max-new-cells); checkpointed cells are reused by --resume",
            flush=True,
        )
        return 0
    missing = [
        f"{cell['marginal_config']}::{cell['origin']}::seed{cell['seed']} ({cell['marginal_tag']})"
        for cell in cells
        if not _cell_present(root, cell)
    ]
    if missing:
        common.progress_finish("failed", missing=len(missing))
        print(f"[covariance_evaluation] {len(missing)} cell(s) not complete:", flush=True)
        for item in missing[:20]:
            print(f"  - {item}", flush=True)
        return 1
    common.progress_finish("finished")
    print(
        f"[covariance_evaluation] all {expected_cells} selected cells complete "
        f"({new_cells} fit in this invocation, {failed} failed, "
        f"{expected_cells - new_cells} cached/skipped)",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Collect (thin bundle)
# ---------------------------------------------------------------------------


def _failures_rows(root: Path) -> list[dict]:
    path = Path(root) / "failures.csv"
    if not path.exists():
        return []
    return _read_csv_rows(path)


def _failures_by_cell(rows: list[dict]) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (row.get("origin"), row.get("config"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _sign_aware_wording(
    summary: dict, practical_gain: bool, aggregate_sign_disagreement: list[str]
) -> str:
    if summary.get("sign_disagreement_across_twins"):
        return "the two twins disagree in sign; no coherent point-forecast direction"
    if practical_gain and not aggregate_sign_disagreement:
        return (
            "the point-forecast median difference favours the joint arm on these "
            "frozen origins; not attributed to covariance"
        )
    if aggregate_sign_disagreement:
        return (
            "the paired median and the difference of per-arm medians disagree in "
            f"sign for {sorted(aggregate_sign_disagreement)}; no practical-gain wording"
        )
    twin_medians = [
        float(block["median_diff_rel_mae"]) for block in summary["by_twin"].values()
    ]
    if twin_medians and all(value <= 0 for value in twin_medians):
        return "no practical gain over marginal transfer (median difference negative)"
    return (
        "no practical gain over marginal transfer (paired median difference not "
        "positive in both twins)"
    )


def _outcome_wording(
    key: str, *, n_sources_usable: int, n_origins: int
) -> str:
    if key == "no_empirical_claim":
        if n_sources_usable == 0:
            return ATTEMPTED_NO_SOURCE_WORDING
        return (
            f"attempted; {n_sources_usable} of {n_origins} sources pass the strict "
            "usability gate (below the 75% threshold), so no covariance evidence "
            "exists"
        )
    return compare.CLASSIFICATION_LABELS[key]


def _paired_row(
    scope: str,
    kind: str,
    block: dict,
    *,
    twin: str = "",
    origin: str = "",
    sign_disagreement: bool,
    practical_gain: bool,
    wording: str,
) -> dict:
    bootstrap = block.get("bootstrap") or {}
    return {
        "scope": scope,
        "kind": kind,
        "twin": twin,
        "origin": origin,
        "n_units": block["n_units"],
        "median_joint_rel_mae_paired": block["median_joint_rel_mae_paired"],
        "median_marginal_rel_mae_paired": block["median_marginal_rel_mae_paired"],
        "aggregate_diff_paired_rel_mae": block["aggregate_diff_paired_rel_mae"],
        "median_diff_rel_mae": block["median_diff_rel_mae"],
        "mean_diff_rel_mae": block["mean_diff_rel_mae"],
        "q1_diff_rel_mae": block["q1_diff_rel_mae"],
        "q3_diff_rel_mae": block["q3_diff_rel_mae"],
        "prop_diff_gt_0": block["prop_diff_gt_0"],
        "prop_abs_diff_gt_1e_3": block["prop_abs_diff_gt_1e_3"],
        "sign_agreement_paired_vs_aggregate": block["sign_agreement_paired_vs_aggregate"],
        "bootstrap_n_iter": bootstrap.get("n_iter"),
        "bootstrap_median_diff": bootstrap.get("median_diff"),
        "bootstrap_ci_2p5": bootstrap.get("ci_2p5"),
        "bootstrap_ci_97p5": bootstrap.get("ci_97p5"),
        "bootstrap_prop_diff_lt_0": bootstrap.get("prop_diff_lt_0"),
        "sign_disagreement_across_twins": bool(sign_disagreement),
        "practical_gain": bool(practical_gain),
        "sign_aware_wording": wording,
    }


def _aggregate_accounting(
    scope: str, counts_list: list[dict]
) -> dict:
    keys = [
        "n_joint_rows",
        "n_marginal_rows",
        "n_joint_excluded",
        "n_marginal_excluded",
        "n_joint_non_finite",
        "n_marginal_non_finite",
        "n_paired",
        "n_joint_only",
        "n_marginal_only",
        "n_unexplained_unpaired",
    ]
    row = {"scope": scope, "n_cells": len(counts_list)}
    for key in keys:
        row[key] = int(sum(int(c.get(key, 0)) for c in counts_list))
    if row["n_unexplained_unpaired"] != 0:
        raise SystemExit(
            f"accounting failure for scope {scope}: n_unexplained_unpaired="
            f"{row['n_unexplained_unpaired']} (must be 0)"
        )
    return row


def build_bundle_tables(
    results_root: Path,
    cells: list[dict],
    *,
    joint_results_dir: Path,
    confirmation_dir: Path,
    section11_dir: Path,
    diagnostics_path: Path | None = None,
    failures_path: Path | None = None,
) -> dict:
    root = Path(results_root)
    joint_root = Path(joint_results_dir)
    conf = Path(confirmation_dir)
    sec = Path(section11_dir)

    conf_rows = {}
    for row in _read_csv_rows(conf / "cells.csv"):
        conf_rows[(row["config"], row["origin"], int(row["seed"]))] = row
    sec_prior_rows = {}
    for row in _read_csv_rows(sec / "index.csv"):
        if row.get("role") == "transferred_prior":
            sec_prior_rows[row["tag"]] = row
    diag_path = Path(diagnostics_path) if diagnostics_path is not None else (sec / "diagnostics.csv")
    diagnostics_rows = _read_csv_rows(diag_path)
    if len(diagnostics_rows) != EXPECTED_SECTION11_DIAGNOSTICS_ROWS:
        raise SystemExit(
            f"covariance diagnostics rows {len(diagnostics_rows)} != "
            f"{EXPECTED_SECTION11_DIAGNOSTICS_ROWS}"
        )
    diagnostics_by_origin = {
        row["origin"]: {
            "max_r_hat": float(row["max_r_hat"]),
            "min_ess_bulk": float(row["min_ess_bulk"]),
            "min_ess_tail": float(row["min_ess_tail"]),
            "min_bfmi": float(row["min_bfmi"]),
            "n_divergences": int(row["n_divergences"]),
            "n_max_tree_depth_hits": int(row["n_max_tree_depth_hits"]),
        }
        for row in diagnostics_rows
    }

    # Joint comparator digests: 48 units + 48 priors (24 unique per origin).
    joint_payloads: dict[str, dict] = {}
    joint_units_frames: dict[str, pd.DataFrame] = {}
    joint_verification_rows: list[dict] = []
    map_optimizer_rows: list[dict] = []
    for cell in cells:
        key = (cell["joint_config"], cell["origin"], int(cell["seed"]))
        if key not in conf_rows:
            raise SystemExit(
                f"joint comparator cell {key} missing from confirmation/cells.csv"
            )
        row = conf_rows[key]
        units_path = joint_root / f"units_{cell['joint_tag']}.csv"
        if not units_path.exists():
            raise SystemExit(f"joint comparator units missing for {cell['joint_tag']}")
        actual_units = _sha256(units_path)
        frozen_units = row["units_sha256"]
        if actual_units != frozen_units:
            raise SystemExit(
                f"joint comparator units sha256 mismatch for {cell['joint_tag']}: "
                f"{actual_units} != {frozen_units}"
            )
        frame = pd.read_csv(units_path)
        compare.validate_units_frame(frame, label=cell["joint_tag"])
        if set(frame["origin"].astype(str)) != {cell["origin"]}:
            raise SystemExit(f"joint comparator {cell['joint_tag']}: origin mismatch")
        if set(frame["config"].astype(str)) != {cell["joint_config"]}:
            raise SystemExit(f"joint comparator {cell['joint_tag']}: config mismatch")
        if set(frame["seed"].astype(int)) != {int(cell["seed"])}:
            raise SystemExit(f"joint comparator {cell['joint_tag']}: seed mismatch")
        joint_units_frames[cell["joint_tag"]] = frame
        joint_verification_rows.append(
            {
                "role": "joint_units",
                "origin": cell["origin"],
                "config": cell["joint_config"],
                "tag": cell["joint_tag"],
                "seed": int(cell["seed"]),
                "path": units_path.name,
                "frozen_sha256": frozen_units,
                "actual_sha256": actual_units,
                "frozen_bytes": "",
                "actual_bytes": units_path.stat().st_size,
                "match": True,
                "source": "confirmation/cells.csv",
                "note": "joint comparator unit panel digest verified",
            }
        )
        if cell["joint_tag"] not in sec_prior_rows:
            raise SystemExit(
                f"joint comparator prior {cell['joint_tag']} missing from section11/index.csv"
            )
        prior_row = sec_prior_rows[cell["joint_tag"]]
        prior_path = joint_root / prior_row["path"]
        if not prior_path.exists():
            raise SystemExit(f"joint comparator prior missing for {cell['joint_tag']}")
        actual_prior = _sha256(prior_path)
        frozen_prior = prior_row["sha256"]
        if actual_prior != frozen_prior:
            raise SystemExit(
                f"joint comparator prior sha256 mismatch for {cell['joint_tag']}: "
                f"{actual_prior} != {frozen_prior}"
            )
        payload = common.load_json(prior_path)
        if payload.get("label") != "prior_from_idata_mvn":
            raise SystemExit(
                f"joint prior {cell['joint_tag']} label {payload.get('label')!r} != "
                "prior_from_idata_mvn"
            )
        if "correlation" not in (payload.get("joint") or {}):
            raise SystemExit(
                f"joint prior {cell['joint_tag']} lacks joint.correlation"
            )
        for name, spec in (payload.get("variables") or {}).items():
            if "correlation" not in spec:
                raise SystemExit(
                    f"joint prior {cell['joint_tag']} variable {name!r} lacks correlation"
                )
        joint_payloads[cell["joint_tag"]] = payload
        joint_manifest_path = joint_root / f"manifest_{cell['joint_tag']}.json"
        if not joint_manifest_path.exists():
            raise SystemExit(
                f"joint comparator manifest missing for {cell['joint_tag']}"
            )
        joint_manifest = common.load_json(joint_manifest_path)
        map_optimizer_rows.append(
            _map_optimizer_row(
                "joint",
                cell["joint_tag"],
                cell["origin"],
                cell["joint_config"],
                int(cell["seed"]),
                joint_manifest,
            )
        )

    # 24 unique prior rows (canonical seasonal_reg_on per origin) and the
    # cross-twin identity check at each origin.
    seen_units_count = len(joint_verification_rows)
    for origin in cov_config.origins():
        origin_cells = [c for c in cells if c["origin"] == origin]
        canon = next(c for c in origin_cells if c["joint_config"] == "seasonal_reg_on")
        other = next(c for c in origin_cells if c["joint_config"] == "transfer_only")
        a = joint_payloads[canon["joint_tag"]]
        b = joint_payloads[other["joint_tag"]]
        for key in ("mapping", "joint", "variables"):
            if a.get(key) != b.get(key):
                raise SystemExit(
                    f"joint priors for {origin} differ between finalists on {key!r}"
                )
        if a.get("source_draws_sha256") != b.get("source_draws_sha256"):
            raise SystemExit(
                f"joint priors for {origin} differ in source_draws_sha256"
            )
        prior_row = sec_prior_rows[canon["joint_tag"]]
        prior_path = joint_root / prior_row["path"]
        joint_verification_rows.append(
            {
                "role": "joint_prior",
                "origin": origin,
                "config": "seasonal_reg_on",
                "tag": canon["joint_tag"],
                "seed": int(canon["seed"]),
                "path": prior_path.name,
                "frozen_sha256": prior_row["sha256"],
                "actual_sha256": _sha256(prior_path),
                "frozen_bytes": int(prior_row["bytes"]),
                "actual_bytes": prior_path.stat().st_size,
                "match": True,
                "source": "section11/index.csv",
                "note": (
                    "one unique joint prior per origin; both finalists' joint "
                    "matrices are identical at this origin"
                ),
            }
        )
    if seen_units_count != len(cells):
        raise SystemExit("joint comparator units row count mismatch")

    # Marginal cells + pairing.
    failure_rows = _failures_rows(root) if failures_path is None else _read_csv_rows(Path(failures_path))
    failures_count = _failures_by_cell(failure_rows)
    cells_rows: list[dict] = []
    paired_frames: list[pd.DataFrame] = []
    pair_counts_by_twin: dict[str, list[dict]] = {}
    payload_digests: dict[str, dict] = {}
    fit_commits: set[str] = set()
    joint_payloads_by_origin: dict[str, dict] = {}
    for cell in cells:
        joint_prior = joint_payloads.get(cell["joint_tag"])
        loaded = _validate_marginal_cell(
            root,
            cell,
            joint_prior=joint_prior,
            failures_by_cell=failures_count,
        )
        if loaded["fit_run_commit"]:
            fit_commits.add(str(loaded["fit_run_commit"]))
        joint_units = joint_units_frames[cell["joint_tag"]]
        # pair_arms requires the same origin + target seed on both frames.
        map_optimizer_rows.append(
            _map_optimizer_row(
                "marginal",
                cell["marginal_tag"],
                cell["origin"],
                cell["marginal_config"],
                int(cell["seed"]),
                loaded["manifest"],
            )
        )
        paired, counts = compare.pair_arms(joint_units, loaded["units"])
        if counts["n_unexplained_unpaired"] != 0:
            raise SystemExit(
                f"accounting failure for cell {cell['marginal_tag']}: "
                f"n_unexplained_unpaired={counts['n_unexplained_unpaired']}"
            )
        paired_frames.append(paired)
        pair_counts_by_twin.setdefault(cell["marginal_config"], []).append(counts)
        d = loaded["digests"]
        cells_rows.append(
            {
                "origin": cell["origin"],
                "twin": cell["marginal_config"],
                "joint_config": cell["joint_config"],
                "joint_tag": cell["joint_tag"],
                "marginal_tag": cell["marginal_tag"],
                "seed": int(cell["seed"]),
                "source_seed": int(cell.get("source_seed", cell["source_stem"].rsplit("seed", 1)[1])),
                "source_stem": cell["source_stem"],
                "n_units": loaded["n_units"],
                "n_excluded": loaded["n_excluded"],
                "n_failures": loaded["n_failures"],
                "median_rel_mae": loaded["median_rel_mae"],
                "label": loaded["label"],
                "transfer_mode": loaded["transfer_mode"],
                "joint_covariance_used": loaded["joint_covariance_used"],
                "structural_gaps": ";".join(loaded["structural_gaps"]),
                "source_draws_sha256": loaded["source_draws_sha256"],
                "units_sha256": d["units"],
                "manifest_sha256": d["manifest"],
                "transferred_prior_sha256": d["transferred_prior"],
                "source_posterior_sha256": d["source_posterior"],
                "predictive_draws_sha256": d["predictive_draws"],
                "per_horizon_errors_sha256": d["per_horizon_errors"],
                "forecasts_sha256": d["forecasts"],
                "fit_run_commit": loaded["fit_run_commit"],
            }
        )
        payload_digests[cell["marginal_tag"]] = {
            **{f"{role}_sha256": digest for role, digest in sorted(d.items())},
            "source_draws_sha256": loaded["source_draws_sha256"],
        }
        joint_payloads_by_origin.setdefault(cell["origin"], joint_prior)

    # Pairing accounting: per twin and pooled.
    accounting_rows = []
    for twin in sorted(pair_counts_by_twin):
        accounting_rows.append(
            _aggregate_accounting(twin, pair_counts_by_twin[twin])
        )
    all_counts = [c for rows in pair_counts_by_twin.values() for c in rows]
    accounting_rows.append(_aggregate_accounting("pooled", all_counts))

    # Paired summary.
    paired_all = pd.concat(paired_frames, ignore_index=True)
    summary = compare.summarize_pairs(
        paired_all,
        n_iter=compare.BOOTSTRAP_ITERATIONS,
        seed=compare.BOOTSTRAP_SEED,
    )
    practical_gain = compare.practical_forecasting_gain(summary)
    aggregate_sign_disagreement = [
        twin
        for twin, block in sorted(summary["by_twin"].items())
        if not block.get("sign_agreement_paired_vs_aggregate", True)
    ]
    wording = _sign_aware_wording(
        summary, practical_gain, aggregate_sign_disagreement
    )
    summary["practical_gain"] = bool(practical_gain)
    summary["practical_gain_definition"] = (
        "both per-twin paired medians > 0; descriptive only; never lifts the "
        "PROTOCOL §8 outcome and never attributed to covariance"
    )
    summary["sign_disagreement_across_twins"] = bool(
        summary.get("sign_disagreement_across_twins")
    )
    summary["aggregate_sign_disagreement_twins"] = aggregate_sign_disagreement
    summary["sign_aware_wording"] = wording
    summary["no_nominal_significance"] = (
        "bootstrap interval is descriptive; no p-value or significance claim"
    )
    summary_rows = [
        _paired_row(
            "pooled",
            "pooled",
            summary["pooled"],
            sign_disagreement=summary["sign_disagreement_across_twins"],
            practical_gain=practical_gain,
            wording=wording,
        )
    ]
    for twin, block in sorted(summary["by_twin"].items()):
        summary_rows.append(
            _paired_row(
                f"twin:{twin}",
                "twin",
                block,
                twin=twin,
                sign_disagreement=summary["sign_disagreement_across_twins"],
                practical_gain=practical_gain,
                wording=wording,
            )
        )
    for origin, block in sorted(summary["by_origin"].items()):
        summary_rows.append(
            _paired_row(
                f"origin:{origin}",
                "origin",
                block,
                origin=origin,
                sign_disagreement=summary["sign_disagreement_across_twins"],
                practical_gain=practical_gain,
                wording=wording,
            )
        )

    # Covariance summary (one unique joint prior per origin, frozen 24 denominator).
    payloads_by_origin = {
        origin: joint_payloads_by_origin[origin]
        for origin in cov_config.origins()
    }
    covariance = compare.per_origin_covariance(
        payloads_by_origin, diagnostics_by_origin
    )
    pooled_prior_quantiles = compare.prior_correlation_quantiles(
        [payloads_by_origin[o] for o in sorted(payloads_by_origin)]
    )
    # The trend slope block is 1x1 by construction and has no off-diagonal pairs.
    slope_vars = [
        name for name in pooled_prior_quantiles["per_variable"] if "slope" in name
    ]
    covariance["pooled_prior_quantiles"] = pooled_prior_quantiles
    covariance["per_variable_notes"] = {
        "slope_block": (
            "the trend slope block is 1x1 by construction and has no off-diagonal "
            f"pairs (variables: {slope_vars})"
        )
    }
    covariance["covariance_usable"] = bool(covariance["covariance_usable"])
    covariance["covariance_meaningful"] = bool(covariance["covariance_meaningful"])
    cov_origin_rows = []
    for origin in sorted(covariance["per_origin"]):
        block = covariance["per_origin"][origin]
        diag = diagnostics_by_origin.get(origin, {})
        cov_origin_rows.append(
            {
                "origin": origin,
                "source_usable": block["source_usable"],
                "max_abs_offdiag": block["max_abs_offdiag"],
                "median_abs_offdiag": block["median_abs_offdiag"],
                "n_pairs": block["n_pairs"],
                "correlation_rule_holds": block["per_origin_rule_holds"],
                "counts_toward_covariance": block["counts_toward_covariance"],
                "max_r_hat": diag.get("max_r_hat"),
                "min_ess_bulk": diag.get("min_ess_bulk"),
                "min_ess_tail": diag.get("min_ess_tail"),
                "min_bfmi": diag.get("min_bfmi"),
                "n_divergences": diag.get("n_divergences"),
                "n_max_tree_depth_hits": diag.get("n_max_tree_depth_hits"),
            }
        )
    # Make the exposed field names match their actual semantics: the frozen
    # compare helper's per_origin_rule_holds is the correlation-threshold rule
    # alone, while counts_toward_covariance is the DESIGN.md §6 combined rule
    # (source usable AND correlation thresholds). Keep compare.py untouched.
    covariance["per_origin"] = {
        origin: {
            ("correlation_rule_holds" if key == "per_origin_rule_holds" else key): value
            for key, value in block.items()
        }
        for origin, block in covariance["per_origin"].items()
    }
    covariance["column_semantics"] = {
        "correlation_rule_holds": (
            "max_abs_offdiag >= 0.30 and median_abs_offdiag >= 0.10 "
            "(correlation thresholds only)"
        ),
        "counts_toward_covariance": (
            "source_usable AND correlation_rule_holds (DESIGN.md §6 combined "
            "per-origin rule); 0/24 sources usable so 0/24 origins count"
        ),
    }
    outcome_key = compare.classify(
        comparison_performed=True,
        covariance_usable=covariance["covariance_usable"],
        covariance_meaningful=covariance["covariance_meaningful"],
    )
    outcome_wording = _outcome_wording(
        outcome_key,
        n_sources_usable=int(covariance["n_sources_usable"]),
        n_origins=int(covariance["n_origins"]),
    )
    twin_names = sorted(summary["by_twin"])
    twin_medians = {
        twin: float(summary["by_twin"][twin]["median_diff_rel_mae"])
        for twin in twin_names
    }
    pooled_median = float(summary["pooled"]["median_diff_rel_mae"])
    class_block = {
        "outcome_key": outcome_key,
        "outcome_label": compare.CLASSIFICATION_LABELS[outcome_key],
        "protocol_wording": PROTOCOL_CLASSIFICATION_WORDING[outcome_key],
        "outcome_wording": outcome_wording,
        "covariance_usable": covariance["covariance_usable"],
        "covariance_meaningful": covariance["covariance_meaningful"],
        "n_origins": int(covariance["n_origins"]),
        "n_sources_usable": int(covariance["n_sources_usable"]),
        "n_origins_meaningful": int(covariance["n_origins_meaningful"]),
        "practical_gain": practical_gain,
        "twin_median_diff_rel_mae": twin_medians,
        "pooled_median_diff_rel_mae": pooled_median,
        "sign_disagreement_across_twins": bool(
            summary.get("sign_disagreement_across_twins")
        ),
        "sign_aware_wording": wording,
        "main_reachable": False,
        "all_four_rows_reported": True,
    }
    covariance["classification"] = class_block
    covariance["practical_gain"] = practical_gain
    covariance["sign_disagreement_across_twins"] = bool(
        summary.get("sign_disagreement_across_twins")
    )
    covariance["sign_aware_wording"] = wording

    classification_rows = []
    for key in ("main", "secondary", "package_capability_only", "no_empirical_claim"):
        selected = key == outcome_key
        if key == "main":
            reachable = False
            notes = (
                "unreachable in P1-3: MAP-only targets leave calibration and "
                "robustness untested and the individual-pooling twin carries a "
                "prior-width confound; compare.classify was not passed "
                "main_supported=True"
            )
        elif key == "secondary":
            reachable = True
            notes = "requires covariance_usable=true and covariance_meaningful=true"
        elif key == "package_capability_only":
            reachable = True
            notes = "requires covariance_usable=true and covariance_meaningful=false"
        else:
            reachable = True
            notes = (
                "selected when the covariance leg is not usable; the comparison "
                "was attempted, never omitted or suppressed"
            )
        evidence = (
            f"covariance_usable={covariance['covariance_usable']}; "
            f"covariance_meaningful={covariance['covariance_meaningful']}; "
            f"n_sources_usable={covariance['n_sources_usable']}/{covariance['n_origins']}; "
            f"n_origins_meaningful={covariance['n_origins_meaningful']}/{covariance['n_origins']}; "
            f"practical_gain={practical_gain}; "
            f"median_diff(seasonal_reg_on_marginal)="
            f"{twin_medians.get('seasonal_reg_on_marginal')}; "
            f"median_diff(transfer_only_marginal)="
            f"{twin_medians.get('transfer_only_marginal')}; "
            f"pooled_median_diff={pooled_median}; "
            f"sign_disagreement_across_twins="
            f"{bool(summary.get('sign_disagreement_across_twins'))}"
        )
        classification_rows.append(
            {
                "key": key,
                "label": compare.CLASSIFICATION_LABELS[key],
                "protocol_wording": PROTOCOL_CLASSIFICATION_WORDING[key],
                "selected": selected,
                "outcome_wording": outcome_wording if selected else "",
                "reachable": reachable,
                "n_origins": int(covariance["n_origins"]),
                "n_sources_usable": int(covariance["n_sources_usable"]),
                "n_origins_meaningful": int(covariance["n_origins_meaningful"]),
                "covariance_usable": covariance["covariance_usable"],
                "covariance_meaningful": covariance["covariance_meaningful"],
                "practical_gain": practical_gain,
                "paired_median_diff_seasonal_reg_on_marginal": twin_medians.get(
                    "seasonal_reg_on_marginal"
                ),
                "paired_median_diff_transfer_only_marginal": twin_medians.get(
                    "transfer_only_marginal"
                ),
                "pooled_median_diff_rel_mae": pooled_median,
                "sign_disagreement_across_twins": bool(
                    summary.get("sign_disagreement_across_twins")
                ),
                "sign_aware_wording": wording,
                "evidence": evidence,
                "notes": notes,
            }
        )

    protocol_gaps_rows = [
        {
            "item": "source_posterior_draws",
            "requirement": "source posterior draws",
            "status": "met",
            "evidence": (
                "24 unique cached NUTS source posteriors verified against "
                "section11/MANIFEST.json digests; all 48 marginal cells emit and "
                "record source_posterior_<tag>.nc (source_posterior_sha256 in "
                "cells.csv)"
            ),
            "reason": (
                "reused read-only from T-021; no source refit; sources are "
                "under-mixed (0/24 pass the strict usability gate)"
            ),
        },
        {
            "item": "inference_diagnostics",
            "requirement": "inference diagnostics",
            "status": "met",
            "evidence": (
                "section11/diagnostics.csv (24 source rows) verified 0/24 passing "
                "the strict gate; each marginal manifest records fit_info.method="
                "mapx and map_diagnostics"
            ),
            "reason": (
                "source diagnostics are the frozen committed diagnostics; target "
                "diagnostics are MAP optimizer diagnostics, not MCMC diagnostics"
            ),
        },
        {
            "item": "covariance_and_correlation_matrices",
            "requirement": "estimated covariance and correlation matrices",
            "status": "met",
            "evidence": (
                "24 unique joint prior payloads (label prior_from_idata_mvn) carry "
                "joint and per-variable covariance/correlation matrices; "
                "covariance_summary.json and covariance_per_origin.csv summarize "
                "them; per-origin joint matrices identical across twins"
            ),
            "reason": (
                "these are properties of the transferred joint prior the target "
                "fit received, not covariance-preservation evidence"
            ),
        },
        {
            "item": "transferred_prior_covariance",
            "requirement": "transferred-prior covariance",
            "status": "met",
            "evidence": (
                "joint transferred-prior covariance present for the 24 unique joint "
                "priors; the marginal arm is independent mean/sd by construction "
                "and records structural_gaps=joint_covariance_not_used in every "
                "transferred_prior_<marginal_tag>.json"
            ),
            "reason": (
                "the marginal twin carries no joint covariance by definition; the "
                "structural gap is explicit, not omitted"
            ),
        },
        {
            "item": "forecasting_results",
            "requirement": "forecasting results",
            "status": "met",
            "evidence": (
                "48 marginal MAP cells (units + forecasts + manifests) paired with "
                "the 48 frozen joint comparator unit panels; paired_summary.json/"
                "csv report per-twin, per-origin and pooled medians with the "
                "descriptive block-bootstrap interval"
            ),
            "reason": (
                "descriptive point-forecast contrast only; no significance, "
                "selection or re-scoring claim"
            ),
        },
        {
            "item": "calibration_and_uncertainty_results",
            "requirement": "calibration and uncertainty results",
            "status": "unmet",
            "evidence": (
                "every target fit is MAP (fit_info.method=mapx); predictive_draws "
                "are labelled map_residual_heuristic, not posterior predictives; "
                "no coverage, CRPS, PIT, sharpness or interval-validity result"
            ),
            "reason": (
                "PROTOCOL §8 calibration and uncertainty save item is unmet because "
                "targets are MAP (DESIGN.md §8 non-claim 8); the §11 uncertainty "
                "files were emitted but are not posterior-predictive evidence"
            ),
        },
        {
            "item": "classification",
            "requirement": "paper-contribution classification",
            "status": "met",
            "evidence": (
                f"classification.csv reports all four PROTOCOL §8 options; selected "
                f"{outcome_key}: {outcome_wording}"
            ),
            "reason": (
                "pre-declared outcome before any marginal fit; all four rows "
                "reported with numbers including the descriptive forecast contrast "
                "(file-drawer condition)"
            ),
        },
    ]

    def _opt_summary(rows: list[dict]) -> dict:
        statuses: dict[str, int] = {}
        for row in rows:
            key = str(row.get("termination_status"))
            statuses[key] = statuses.get(key, 0) + 1
        objs = [float(r["objective"]) for r in rows if r.get("objective") is not None]
        grads = [
            float(r["gradient_norm"])
            for r in rows
            if r.get("gradient_norm") is not None
        ]
        return {
            "n_cells": len(rows),
            "n_success": int(sum(1 for r in rows if r.get("success") is True)),
            "termination_status_counts": statuses,
            "objective_min": min(objs) if objs else None,
            "objective_max": max(objs) if objs else None,
            "gradient_norm_min": min(grads) if grads else None,
            "gradient_norm_max": max(grads) if grads else None,
        }

    opt_marginal = [r for r in map_optimizer_rows if r["cell_type"] == "marginal"]
    opt_joint = [r for r in map_optimizer_rows if r["cell_type"] == "joint"]
    map_optimizer_summary = {
        "marginal": _opt_summary(opt_marginal),
        "joint": _opt_summary(opt_joint),
        "n_rows": len(map_optimizer_rows),
        "note": (
            "MAP optimizer diagnostics (termination status, objective, gradient "
            "norm) for all 48 marginal and all 48 joint comparator cells; the arms "
            "start from different initvals (the joint slope is a Deterministic), so "
            "any systematic arm difference in termination is a limitation and caps "
            "covariance-attributable wording"
        ),
    }
    # Order the optimizer table marginal-first then joint (each in cell order).
    map_optimizer_rows = opt_marginal + opt_joint
    return {
        "cells": cells_rows,
        "joint_verification": joint_verification_rows,
        "map_optimizer_diagnostics": map_optimizer_rows,
        "map_optimizer_summary": map_optimizer_summary,
        "pairing_accounting": accounting_rows,
        "paired_summary": summary,
        "paired_summary_rows": summary_rows,
        "covariance_per_origin": cov_origin_rows,
        "covariance_summary": covariance,
        "classification": classification_rows,
        "protocol_gaps": protocol_gaps_rows,
        "failures": failure_rows,
        "payload_digests": payload_digests,
        "fit_commits": sorted(fit_commits),
        "classification_block": class_block,
        "practical_gain": practical_gain,
        "outcome_key": outcome_key,
        "outcome_wording": outcome_wording,
    }


def _minimal_input_digests(
    *,
    config_path: Path,
    protocol_dir: Path,
    confirmation_dir: Path,
    section11_dir: Path,
    joint_results_dir: Path,
    cells: list[dict],
    design_sha: str,
) -> dict:
    def entry(path: Path) -> dict:
        return {"sha256": _sha256(path), "bytes": path.stat().st_size}

    conf_cells = confirmation_dir / "cells.csv"
    sec_index = section11_dir / "index.csv"
    sec_diag = section11_dir / "diagnostics.csv"
    joint_digests = {}
    joint_priors = {}
    for cell in cells:
        units = joint_results_dir / f"units_{cell['joint_tag']}.csv"
        prior_path = joint_results_dir / f"transferred_prior_{cell['joint_tag']}.json"
        joint_digests[cell["joint_tag"]] = (
            _sha256(units) if units.exists() else None
        )
        joint_priors[cell["joint_tag"]] = (
            _sha256(prior_path) if prior_path.exists() else None
        )
    return {
        "design": {"sha256": design_sha},
        "stocks_config": entry(config_path) if config_path.exists() else None,
        "confirmation_origins_csv": (
            entry(protocol_dir / "CONFIRMATION_ORIGINS.csv")
            if (protocol_dir / "CONFIRMATION_ORIGINS.csv").exists()
            else None
        ),
        "confirmation_cells_csv": entry(conf_cells) if conf_cells.exists() else None,
        "section11_index_csv": entry(sec_index) if sec_index.exists() else None,
        "section11_diagnostics_csv": entry(sec_diag) if sec_diag.exists() else None,
        "joint_joint_units": joint_digests,
        "joint_joint_priors": joint_priors,
    }


def _input_digests_for_bundle(
    *,
    verify_frozen: bool,
    config_path: Path,
    protocol_dir: Path,
    confirmation_dir: Path,
    section11_dir: Path,
    data_dir: Path,
    joint_results_dir: Path,
    cells: list[dict],
) -> dict:
    if verify_frozen:
        info = _verify_frozen_inputs(
            check_sealed=True,
            check_data=True,
            check_source_cache=True,
            check_joint=True,
            check_disk=True,
            check_active=False,
            config_path=config_path,
            protocol_dir=protocol_dir,
            confirmation_dir=confirmation_dir,
            section11_dir=section11_dir,
            data_dir=data_dir,
            joint_results_dir=joint_results_dir,
        )
        return {
            "design": {"path": DESIGN_PATH_REL, "sha256": info["design_sha256"]},
            "stocks_config": {
                "path": _display_path(config_path),
                "sha256": info["config_sha256"],
            },
            "confirmation_origins_csv": {
                "sha256": info["origins"]["sha256"],
                "rows": info["origins"]["rows"],
            },
            "confirmation_manifest_json": {
                "sha256": info["confirmation"]["manifest_sha256"],
            },
            "confirmation_cells_csv": {
                "sha256": info["confirmation"]["cells_sha256"],
                "rows": info["confirmation"]["cells_rows"],
            },
            "section11_manifest_json": {
                "sha256": info["section11"]["manifest_sha256"],
            },
            "section11_index_csv": {
                "sha256": info["section11"]["index_sha256"],
                "rows": info["section11"]["index_rows"],
                "transferred_prior_rows": info["section11"]["transferred_prior_rows"],
            },
            "section11_diagnostics_csv": {
                "sha256": _sha256(section11_dir / "diagnostics.csv"),
                "rows": info["section11"]["diagnostics_rows"],
                "n_sources_passing_gate": info["section11"]["n_sources_passing_gate"],
            },
            "data_tree": info["data_tree"],
            "source_cache": {
                "files": info["source_cache"]["files"],
                "triples": info["source_cache"]["triples"],
                "digest": info["source_cache"]["digest"],
                "entries": info["source_cache"]["entries"],
                "fit_info_matches": info["source_cache"]["fit_info_matches"],
                "pkl_bytes_matched": info["source_cache"]["pkl_bytes_matched"],
                "path_label": (
                    "T-021/fixed_case_studies/stocks/results/confirmation/source_cache"
                ),
            },
            "joint_tree": {
                "counts": info["joint_tree"]["counts"],
                "units_matched": info["joint_tree"]["units_matched"],
                "priors_matched": info["joint_tree"]["priors_matched"],
                "unique_priors_verified": info["joint_tree"]["unique_priors_verified"],
                "prior_schema_ok": info["joint_tree"]["prior_schema_ok"],
                "path_label": (
                    "T-021/fixed_case_studies/stocks/results/confirmation"
                ),
            },
            "sealed_bundles": _sealed_record(info["sealed_bundles"]),
            "sealed_bundles_policy": (
                "SHA256SUMS of every sealed bundle (including reaudit/) are verified "
                "green at collect/check time; MANIFEST records their stable file "
                "counts/ok but not the reaudit sums digest, because the disclosed "
                "re-audit reseal after the README edit changes reaudit/** after "
                "--collect"
            ),
            "uv_lock": {"sha256": _sha256(REPO_ROOT / "uv.lock")},
        }
    return _minimal_input_digests(
        config_path=config_path,
        protocol_dir=protocol_dir,
        confirmation_dir=confirmation_dir,
        section11_dir=section11_dir,
        joint_results_dir=joint_results_dir,
        cells=cells,
        design_sha=design_digest(),
    )


def _readme_text(manifest: dict, tables: dict, manifest_sha: str) -> str:
    classification = manifest["classification"]
    counts = manifest["counts"]
    accounting = tables["pairing_accounting"]
    pooled_acc = next(r for r in accounting if r["scope"] == "pooled")
    cov = tables["covariance_summary"]
    cov_origin = cov.get("per_origin") or {}
    n_corr_rule = sum(
        1 for block in cov_origin.values() if block.get("correlation_rule_holds")
    )
    n_count_cov = sum(
        1 for block in cov_origin.values() if block.get("counts_toward_covariance")
    )
    lines = [
        "# Joint-vs-marginal covariance-transfer evaluation (T-034 / P1-3)",
        "",
        f"- **Task:** {manifest['task_id']} (PLAN P1-3, PROTOCOL §8).",
        f"- **Frozen design:** `fixed_case_studies/covariance_comparison/DESIGN.md` "
        f"(sha256 `{manifest['design_sha256']}`, committed at T-023 before any "
        "marginal fit; no amendment).",
        f"- **Bundle MANIFEST sha256:** `{manifest_sha}` (`MANIFEST.json`).",
        f"- **Stage:** `fixed_case_studies/stocks/13_covariance_comparison.py` "
        f"(stage label `{STAGE}`, tests `tests/test_covariance_evaluation.py`).",
        f"- **Base sha:** `{manifest['base_sha']}`; branch `{manifest['branch']}`; "
        f"fit-run commit `{manifest['fit_run_commit']}`.",
        "",
        "## What was run",
        "",
        f"Exactly the {counts['marginal_cells']} frozen marginal MAP target cells = "
        f"{counts['origins']} frozen confirmation origins x {counts['twins']} marginal "
        "twins (`seasonal_reg_on_marginal`, `transfer_only_marginal`; "
        "`tune_method='parametric'`), with the frozen joint-comparator target seeds "
        "(`seed_for(oi,0)=42+100*oi`, `seed_for(oi,2)=44+100*oi`), the 24 cached "
        "NUTS `^GSPC` source triples reused read-only (no source refit), "
        "`save_uncertainty=True` emitting the §11 set per cell, and a separate "
        "gitignored results tree (`fixed_case_studies/stocks/results/"
        "covariance_evaluation/`). No joint comparator was refitted or re-derived "
        f"(48/48 joint units match `confirmation/cells.csv` and 48/48 joint priors "
        "match `section11/index.csv`; 24 unique priors verified identical at each "
        "origin); no confirmation re-scoring, no selection/ranking/re-scoring, no "
        "data fetch, no network, no GPU/HPC, no paper edit.",
        "",
        "## Pre-declared classification",
        "",
        f"**Selected outcome: `{classification['outcome_key']}` — "
        f"{classification['outcome_label']}.** `classification.csv` reports all "
        "four PROTOCOL §8 options with numbers, including the descriptive forecast "
        "contrast (file-drawer condition). The fourth-row qualifier is:",
        "",
        f"> {classification['outcome_wording']}",
        "",
        f"- Pre-declared gate evidence: {classification['n_sources_usable']} of "
        f"{classification['n_origins']} reused sources pass the strict usability "
        "gate (max R-hat < 1.01, min ESS-bulk/tail > 400, min BFMI > 0.3, 0 "
        "divergences, 0 tree-depth hits), so `covariance_usable=false` and "
        f"`covariance_meaningful=false`; {n_corr_rule} of "
        f"{classification['n_origins']} origins pass the per-origin correlation "
        "thresholds (max |rho| >= 0.30 and median |rho| >= 0.10), but "
        f"{n_count_cov} of {classification['n_origins']} count toward the "
        "covariance leg / satisfy the combined per-origin rule (requires a "
        "usable source). `main` is unreachable in this MAP-only design "
        "(calibration and robustness untested; `transfer_only` carries a "
        "prior-width confound).",
        "",
        "## Descriptive point-forecast contrast (not a covariance or significance claim)",
        "",
        f"Difference definition: `rel_mae(marginal) - rel_mae(joint)`; positive "
        "favours the joint arm. Paired units: "
        f"{pooled_acc['n_paired']} (exclusions: joint "
        f"{pooled_acc['n_joint_excluded']}, marginal {pooled_acc['n_marginal_excluded']}; "
        f"non-finite: joint {pooled_acc['n_joint_non_finite']}, marginal "
        f"{pooled_acc['n_marginal_non_finite']}; joint-only "
        f"{pooled_acc['n_joint_only']}, marginal-only {pooled_acc['n_marginal_only']}; "
        f"unexplained unpaired {pooled_acc['n_unexplained_unpaired']}). Drop-down "
        "table `paired_summary.csv` / `paired_summary.json`:",
        "",
        "| scope | n_units | median joint Rel-MAE | median marginal Rel-MAE | median diff | IQR (q1, q3) | prop diff>0 | prop |diff|>1e-3 | bootstrap 95% (descriptive) | sign agreement |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in tables["paired_summary"]:
        if row["kind"] not in ("pooled", "twin"):
            continue
        lines.append(
            f"| {row['scope']} | {row['n_units']} | "
            f"{row['median_joint_rel_mae_paired']} | "
            f"{row['median_marginal_rel_mae_paired']} | "
            f"{row['median_diff_rel_mae']} | "
            f"({row['q1_diff_rel_mae']}, {row['q3_diff_rel_mae']}) | "
            f"{row['prop_diff_gt_0']} | {row['prop_abs_diff_gt_1e_3']} | "
            f"[{row['bootstrap_ci_2p5']}, {row['bootstrap_ci_97p5']}] "
            f"(n_iter {row['bootstrap_n_iter']}, seed {compare.BOOTSTRAP_SEED}, "
            f"block_by {compare.BOOTSTRAP_BLOCK_BY}) | "
            f"{row['sign_agreement_paired_vs_aggregate']} |"
        )
    lines += [
        "",
        f"- `practical_gain` (both per-twin paired medians > 0) = "
        f"**{classification['practical_gain']}** — descriptive Boolean only; it "
        "does not change the classification and is never attributed to covariance.",
        f"- `sign_disagreement_across_twins` = "
        f"**{classification['sign_disagreement_across_twins']}**.",
        f"- Pre-declared sign-aware wording: *{classification['sign_aware_wording']}*.",
        "- The two-way block bootstrap resamples series and half-year origin blocks "
        "as sets (15 distinct non-empty block subsets); the interval is descriptive, "
        "not a nominal confidence interval or p-value. Per-origin medians are in "
        "`paired_summary.csv` (`kind=origin`) so a single origin cannot drive the "
        "pooled number unnoticed. The twin-pooled median double-counts each series x "
        "origin across the two twins and is descriptive only. No seed averaging is "
        "formed.",
        "",
        "## Covariance summary (24 unique joint priors)",
        "",
        "Pooled joint off-diagonal |rho| quantiles: "
        f"{json.dumps(cov['pooled_joint_quantiles'], sort_keys=True)} "
        "(`covariance_summary.json`). Per-variable blocks are in "
        "`covariance_summary.json` (`pooled_prior_quantiles.per_variable`); the "
        "trend slope block is 1x1 and has no off-diagonal pairs by construction. "
        f"`covariance_per_origin.csv` lists all 24 origins: {n_corr_rule}/24 pass "
        "the correlation thresholds and "
        f"{n_count_cov}/24 count toward the covariance leg "
        "(`correlation_rule_holds` = correlation thresholds only; "
        "`counts_toward_covariance` = `source_usable` AND `correlation_rule_holds`, "
        "the DESIGN.md §6 combined rule; plus the source diagnostics). This "
        "describes the joint *prior* each target fit received, not covariance "
        "preservation in the target posterior.",
        "",
        "## Protocol §8 save items and gaps",
        "",
        "| item | status | evidence / reason |",
        "|---|---|---|",
    ]
    for row in tables["protocol_gaps"]:
        lines.append(
            f"| {row['item']} | {row['status']} | {row['evidence']}. {row['reason']} |"
        )
    opt = manifest.get("map_optimizer_diagnostics") or {}
    lines += [
        "",
        "## MAP optimizer diagnostics",
        "",
        f"`map_optimizer_diagnostics.csv` reports termination status, objective and "
        f"gradient norm for all 48 marginal and all 48 joint comparator cells "
        f"({opt.get('n_rows', 0)} rows; marginal success "
        f"{opt.get('marginal', {}).get('n_success')}/48, joint success "
        f"{opt.get('joint', {}).get('n_success')}/48). The arms start from different "
        "initvals (the joint slope is a `Deterministic`), so any systematic arm "
        "difference in termination is a limitation and caps covariance-attributable "
        "wording.",
        "",
        "## Limitations and non-claims",
        "",
    ]
    for item in manifest["limitations"]:
        lines.append(f"- {item}")
    for item in manifest["non_claims"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "## Files and reproduction",
        "",
        "| file | sha256 |",
        "|---|---|",
    ]
    for name in sorted(manifest["tables"]):
        lines.append(f"| `{name}` | `{manifest['tables'][name]}` |")
    lines += [
        f"| `MANIFEST.json` | `{manifest_sha}` |",
        "",
        "Raw units/forecasts/uncertainty payloads are gitignored and machine-local "
        "under `fixed_case_studies/stocks/results/covariance_evaluation/`; this "
        "bundle commits only the thin tables, MANIFEST and SHA256SUMS. Reproduce:",
        "",
        "```bash",
        "uv run python fixed_case_studies/stocks/13_covariance_comparison.py --preflight",
        "uv run python fixed_case_studies/stocks/13_covariance_comparison.py --plan",
        "uv run python fixed_case_studies/stocks/13_covariance_comparison.py --run --resume --progress-file fixed_case_studies/stocks/results/covariance_evaluation/progress.json",
        "uv run python fixed_case_studies/stocks/13_covariance_comparison.py --collect",
        "uv run python fixed_case_studies/stocks/13_covariance_comparison.py --check",
        "```",
        "",
        "`--check` verifies the frozen DESIGN sha, frozen input hashes, accounting, "
        "deterministic byte-identical table recomputation when the machine-local "
        "results tree is present, and the MANIFEST/SHA256SUMS fixed point "
        "(`MANIFEST.json` + `SHA256SUMS` are the only self-excluded files; a "
        "coordinated rewrite of all tables+MANIFEST+README+SHA256SUMS has the same "
        "disclosed fixed-point ceiling as other frozen bundles).",
        "",
    ]
    return "\n".join(lines)


def collect(
    results_root: Path | None = None,
    bundle_dir: Path | None = None,
    *,
    joint_results_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    protocol_dir: Path | None = None,
    config_path: Path | None = None,
    data_dir: Path | None = None,
    verify_inputs: bool = True,
    check_sealed: bool = True,
    run_command: str | None = None,
) -> dict:
    root = Path(results_root) if results_root is not None else _default_results_root()
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    joint_root = (
        Path(joint_results_dir)
        if joint_results_dir is not None
        else _default_joint_results_root()
    )
    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    sec = Path(section11_dir) if section11_dir is not None else SECTION11_DIR
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    cfg = Path(config_path) if config_path is not None else CONFIG_PATH
    ddir = Path(data_dir) if data_dir is not None else DATA_DIR
    _refuse_frozen_results_root(root, joint_results_dir=joint_root)
    _refuse_frozen_bundle_dir(bundle)
    design_sha = design_digest()
    cells = cov_config.expected_cells()
    inputs = _input_digests_for_bundle(
        verify_frozen=verify_inputs,
        config_path=cfg,
        protocol_dir=proto,
        confirmation_dir=conf,
        section11_dir=sec,
        data_dir=ddir,
        joint_results_dir=joint_root,
        cells=cells,
    )
    tables = build_bundle_tables(
        root,
        cells,
        joint_results_dir=joint_root,
        confirmation_dir=conf,
        section11_dir=sec,
    )
    fit_commits = tables["fit_commits"]
    if len(fit_commits) != 1:
        raise SystemExit(
            f"collect failed: expected one fit-run commit across 48 cell manifests, "
            f"got {fit_commits}"
        )
    fit_run_commit = fit_commits[0]
    run_context_path = root / "run_context.json"
    run_context = common.load_json(run_context_path) if run_context_path.exists() else {}
    bundle.mkdir(parents=True, exist_ok=True)
    table_files = {
        "cells.csv": ("cells", CELL_COLUMNS),
        "joint_verification.csv": ("joint_verification", JOINT_VERIFICATION_COLUMNS),
        "pairing_accounting.csv": ("pairing_accounting", PAIRING_ACCOUNTING_COLUMNS),
        "paired_summary.csv": ("paired_summary_rows", PAIRED_SUMMARY_COLUMNS),
        "covariance_per_origin.csv": ("covariance_per_origin", COVARIANCE_PER_ORIGIN_COLUMNS),
        "classification.csv": ("classification", CLASSIFICATION_COLUMNS),
        "protocol_gaps.csv": ("protocol_gaps", PROTOCOL_GAPS_COLUMNS),
        "failures.csv": ("failures", FAILURE_COLUMNS),
        "map_optimizer_diagnostics.csv": (
            "map_optimizer_diagnostics",
            MAP_OPTIMIZER_COLUMNS,
        ),
    }
    for name, (key, columns) in table_files.items():
        _atomic_write_csv(bundle / name, tables[key], columns)
    _atomic_write_json(bundle / "paired_summary.json", tables["paired_summary"])
    _atomic_write_json(bundle / "covariance_summary.json", tables["covariance_summary"])
    table_digests = {
        name: _sha256(bundle / name)
        for name in BUNDLE_TABLES
    }
    counts_table = {
        "origins": EXPECTED_ORIGINS,
        "twins": EXPECTED_TWINS,
        "marginal_cells": len(tables["cells"]),
        "joint_units_verified": sum(
            1 for r in tables["joint_verification"] if r["role"] == "joint_units"
        ),
        "joint_unique_priors_verified": sum(
            1 for r in tables["joint_verification"] if r["role"] == "joint_prior"
        ),
        "joint_priors_verified": sum(
            1 for r in tables["cells"] if r["joint_tag"]
        ),
        "n_paired": sum(r["n_paired"] for r in tables["pairing_accounting"] if r["scope"] == "pooled"),
        "n_joint_excluded": sum(
            r["n_joint_excluded"] for r in tables["pairing_accounting"] if r["scope"] == "pooled"
        ),
        "n_marginal_excluded": sum(
            r["n_marginal_excluded"] for r in tables["pairing_accounting"] if r["scope"] == "pooled"
        ),
        "n_unexplained_unpaired": sum(
            r["n_unexplained_unpaired"] for r in tables["pairing_accounting"] if r["scope"] == "pooled"
        ),
        "failures": len(tables["failures"]),
        "classification_rows": len(tables["classification"]),
        "covariance_per_origin_rows": len(tables["covariance_per_origin"]),
    }
    seeds_payload = {
        "base_seed": common.BASE_SEED,
        "target_seed_rule": (
            "twin reuses comparator seed_for(origin_index, config_index): "
            "seasonal_reg_on_marginal = seed_for(oi, 0); "
            "transfer_only_marginal = seed_for(oi, 2)"
        ),
        "source_seed_rule": "source_seed_for(origin) constant across configs of an origin",
        "target_seeds": [
            {
                "origin": c["origin"],
                "twin": c["marginal_config"],
                "seed": int(c["seed"]),
            }
            for c in cells
        ],
        "source_seeds": sorted(
            {
                (c["origin"], int(c["source_stem"].rsplit("seed", 1)[1]))
                for c in cells
            }
        ),
        "no_seed_averaging": True,
    }
    manifest = {
        "schema": "vangja-covariance-evaluation-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "study": STUDY,
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "fit_run_commit": fit_run_commit,
        "design": {"path": DESIGN_PATH_REL, "sha256": design_sha},
        "design_sha256": design_sha,
        "commands": {
            "preflight": (
                "uv run python fixed_case_studies/stocks/13_covariance_comparison.py "
                "--preflight"
            ),
            "plan": (
                "uv run python fixed_case_studies/stocks/13_covariance_comparison.py "
                "--plan --out .pi/artifacts/tasks/T-034/plan"
            ),
            "run": run_command
            or run_context.get("command", CANONICAL_RUN_COMMAND),
            "run_argv": run_context.get("argv"),
            "collect": (
                "uv run python fixed_case_studies/stocks/13_covariance_comparison.py "
                "--collect"
            ),
            "check": (
                "uv run python fixed_case_studies/stocks/13_covariance_comparison.py "
                "--check"
            ),
            "run_env": run_context.get("env", {}),
        },
        "seeds": seeds_payload,
        "inputs": inputs,
        "tables": table_digests,
        "payload_digests": tables["payload_digests"],
        "counts": counts_table,
        "classification": tables["classification_block"],
        "protocol_gaps_unmet": [
            r["item"] for r in tables["protocol_gaps"] if r["status"] == "unmet"
        ],
        "map_optimizer_diagnostics": tables["map_optimizer_summary"],
        "non_claims": list(NON_CLAIMS),
        "limitations": list(LIMITATIONS),
        "fixed_point": (
            "MANIFEST.json + SHA256SUMS are the only self-excluded files; every "
            "other file in this directory is listed in SHA256SUMS and MANIFEST "
            "table digests; --check verifies frozen DESIGN sha, input hashes, "
            "accounting, deterministic byte-identical table recomputation when "
            "the machine-local results tree is present, and this fixed point; a "
            "coordinated rewrite of all tables+MANIFEST+README+SHA256SUMS has the "
            "same fixed-point ceiling as other frozen bundles"
        ),
        "raw_payloads_committed": False,
        "note": (
            "Thin bundle only: no raw units, forecasts, source posteriors, "
            "predictive draws, transferred-prior payloads or checkpoints are "
            "committed; those stay in the gitignored machine-local results tree."
        ),
    }
    _atomic_write_json(bundle / "MANIFEST.json", manifest)
    manifest_sha = _sha256(bundle / "MANIFEST.json")
    readme = _readme_text(
        manifest,
        {
            "pairing_accounting": tables["pairing_accounting"],
            "paired_summary": tables["paired_summary_rows"],
            "covariance_summary": tables["covariance_summary"],
            "protocol_gaps": tables["protocol_gaps"],
        },
        manifest_sha,
    )
    _atomic_write_text(bundle / "README.md", readme)
    lines = []
    for path in sorted(bundle.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha256(path)}  {path.name}")
    _atomic_write_text(bundle / "SHA256SUMS", "\n".join(lines) + "\n")
    print(
        f"[collect] bundle {bundle} | MANIFEST sha256 {manifest_sha} | "
        f"{counts_table['marginal_cells']} marginal cells | "
        f"outcome {tables['outcome_key']}"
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
    bundle: Path, tables: dict[str, list[dict[str, str]]], manifest: dict
) -> list[str]:
    errors: list[str] = []
    cells = tables.get("cells.csv", [])
    if len(cells) != EXPECTED_MARGINAL_CELLS:
        errors.append(f"cells.csv rows {len(cells)} != {EXPECTED_MARGINAL_CELLS}")
    seen_cells = set()
    for row in cells:
        key = (row.get("origin"), row.get("twin"))
        if key in seen_cells:
            errors.append(f"cells.csv duplicate row {key}")
        seen_cells.add(key)
        if row.get("label") != "parametric_mean_sd":
            errors.append(f"cells.csv row {key}: label {row.get('label')!r} != parametric_mean_sd")
        if row.get("transfer_mode") != "marginal":
            errors.append(f"cells.csv row {key}: transfer_mode {row.get('transfer_mode')!r} != marginal")
        if str(row.get("joint_covariance_used")) != "False":
            errors.append(f"cells.csv row {key}: joint_covariance_used != False")
        if "joint_covariance_not_used" not in str(row.get("structural_gaps", "")):
            errors.append(f"cells.csv row {key}: structural gap joint_covariance_not_used missing")
    if tables.get("joint_verification.csv"):
        jv = tables["joint_verification.csv"]
        n_units = sum(1 for r in jv if r.get("role") == "joint_units")
        n_prior = sum(1 for r in jv if r.get("role") == "joint_prior")
        if n_units != EXPECTED_JOINT_UNITS:
            errors.append(f"joint_verification.csv joint_units rows {n_units} != {EXPECTED_JOINT_UNITS}")
        if n_prior != EXPECTED_JOINT_UNIQUE_PRIORS:
            errors.append(f"joint_verification.csv joint_prior rows {n_prior} != {EXPECTED_JOINT_UNIQUE_PRIORS}")
        for r in jv:
            if str(r.get("match")) != "True":
                errors.append(
                    f"joint_verification.csv row {(r.get('role'), r.get('tag'))}: match != True"
                )
    for row in tables.get("pairing_accounting.csv", []):
        if int(float(row.get("n_unexplained_unpaired", 0))) != 0:
            errors.append(
                f"pairing_accounting.csv row {row.get('scope')}: "
                "n_unexplained_unpaired != 0"
            )
    cls_rows = tables.get("classification.csv", [])
    if len(cls_rows) != 4:
        errors.append(f"classification.csv rows {len(cls_rows)} != 4")
    selected = [r for r in cls_rows if str(r.get("selected")) == "True"]
    if len(selected) != 1:
        errors.append(f"classification.csv selected rows {len(selected)} != 1")
    else:
        sel = selected[0]
        if sel.get("key") != "no_empirical_claim":
            errors.append(
                f"classification.csv selected row {sel.get('key')!r} != no_empirical_claim"
            )
        if sel.get("outcome_wording") != ATTEMPTED_NO_SOURCE_WORDING:
            errors.append(
                f"classification.csv row {sel.get('key')}: outcome_wording "
                f"{sel.get('outcome_wording')!r} != {ATTEMPTED_NO_SOURCE_WORDING!r}"
            )
        if str(sel.get("n_sources_usable")) != "0":
            errors.append(
                f"classification.csv row {sel.get('key')}: n_sources_usable "
                f"{sel.get('n_sources_usable')!r} != 0"
            )
    keys = [r.get("key") for r in cls_rows]
    if keys != ["main", "secondary", "package_capability_only", "no_empirical_claim"]:
        errors.append(f"classification.csv keys {keys} != four PROTOCOL §8 options")
    for row in cls_rows:
        if row.get("key") == "main" and str(row.get("reachable")) != "False":
            errors.append("classification.csv row main: reachable != False")
        for col in (
            "n_origins",
            "n_sources_usable",
            "n_origins_meaningful",
            "covariance_usable",
            "covariance_meaningful",
            "practical_gain",
            "paired_median_diff_seasonal_reg_on_marginal",
            "paired_median_diff_transfer_only_marginal",
            "pooled_median_diff_rel_mae",
        ):
            if row.get(col, "") == "":
                errors.append(f"classification.csv row {row.get('key')}: {col} empty")
    cov_rows = tables.get("covariance_per_origin.csv", [])
    if len(cov_rows) != EXPECTED_ORIGINS:
        errors.append(
            f"covariance_per_origin.csv rows {len(cov_rows)} != {EXPECTED_ORIGINS}"
        )
    if sum(1 for r in cov_rows if str(r.get("source_usable")) == "True") != 0:
        errors.append("covariance_per_origin.csv: source_usable true but expected 0/24")
    if sum(1 for r in cov_rows if str(r.get("correlation_rule_holds")) == "True") != EXPECTED_ORIGINS:
        errors.append(
            "covariance_per_origin.csv: expected 24/24 origins passing the "
            "correlation thresholds"
        )
    if sum(1 for r in cov_rows if str(r.get("counts_toward_covariance")) == "True") != 0:
        errors.append(
            "covariance_per_origin.csv: expected 0/24 origins counting toward "
            "the covariance leg (0/24 usable sources)"
        )
    opt_rows = tables.get("map_optimizer_diagnostics.csv", [])
    if opt_rows:
        n_marg = sum(1 for r in opt_rows if r.get("cell_type") == "marginal")
        n_joint = sum(1 for r in opt_rows if r.get("cell_type") == "joint")
        if n_marg != EXPECTED_MARGINAL_CELLS or n_joint != EXPECTED_JOINT_UNITS:
            errors.append(
                "map_optimizer_diagnostics.csv counts "
                f"marginal={n_marg} joint={n_joint} != 48/48"
            )
        for r in opt_rows:
            if r.get("objective", "") == "" or r.get("gradient_norm", "") == "":
                errors.append(
                    f"map_optimizer_diagnostics.csv row {(r.get('cell_type'), r.get('tag'))}: "
                    "objective/gradient_norm empty"
                )
    gaps = {r.get("item"): r for r in tables.get("protocol_gaps.csv", [])}
    if gaps.get("calibration_and_uncertainty_results", {}).get("status") != "unmet":
        errors.append(
            "protocol_gaps.csv: calibration_and_uncertainty_results must be unmet (MAP targets)"
        )
    manifest_cls = manifest.get("classification") or {}
    if manifest_cls.get("outcome_key") != "no_empirical_claim":
        errors.append(
            f"MANIFEST.json classification.outcome_key "
            f"{manifest_cls.get('outcome_key')!r} != no_empirical_claim"
        )
    if manifest_cls.get("outcome_wording") != ATTEMPTED_NO_SOURCE_WORDING:
        errors.append("MANIFEST.json classification outcome wording mismatch")
    if sorted(manifest.get("tables", {})) != sorted(BUNDLE_TABLES):
        errors.append(
            f"MANIFEST.json tables {sorted(manifest.get('tables', {}))} != {sorted(BUNDLE_TABLES)}"
        )
    # Payload digests recorded in MANIFEST match cells.csv.
    payload = manifest.get("payload_digests") or {}
    if len(payload) != EXPECTED_MARGINAL_CELLS:
        errors.append(
            f"MANIFEST.json payload_digests entries {len(payload)} != {EXPECTED_MARGINAL_CELLS}"
        )
    for row in cells:
        tag = row.get("marginal_tag")
        entry = payload.get(tag)
        if not entry:
            errors.append(f"MANIFEST.json payload_digests missing cell {tag}")
            continue
        for col, key in (
            ("units_sha256", "units_sha256"),
            ("manifest_sha256", "manifest_sha256"),
            ("transferred_prior_sha256", "transferred_prior_sha256"),
        ):
            if row.get(col) != entry.get(key):
                errors.append(
                    f"cells.csv row {tag}: {col} differs from MANIFEST payload_digests"
                )
    return errors


def check(
    bundle_dir: Path | None = None,
    results_root: Path | None = None,
    *,
    verify_frozen: bool = True,
    joint_results_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    protocol_dir: Path | None = None,
    config_path: Path | None = None,
    data_dir: Path | None = None,
) -> dict:
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    root = Path(results_root) if results_root is not None else _default_results_root()
    joint_root = (
        Path(joint_results_dir)
        if joint_results_dir is not None
        else _default_joint_results_root()
    )
    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    sec = Path(section11_dir) if section11_dir is not None else SECTION11_DIR
    proto = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    cfg = Path(config_path) if config_path is not None else CONFIG_PATH
    ddir = Path(data_dir) if data_dir is not None else DATA_DIR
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
    if manifest.get("schema") != "vangja-covariance-evaluation-manifest-1.0":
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
    design_sha = design_digest()
    if (manifest.get("design") or {}).get("sha256") != design_sha:
        errors.append(
            f"MANIFEST.json design.sha256 {(manifest.get('design') or {}).get('sha256')!r} "
            f"!= DESIGN.md {design_sha!r}"
        )
    # Table digests recorded in MANIFEST and recomputation from disk.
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
        "joint_verification.csv": JOINT_VERIFICATION_COLUMNS,
        "pairing_accounting.csv": PAIRING_ACCOUNTING_COLUMNS,
        "paired_summary.csv": PAIRED_SUMMARY_COLUMNS,
        "covariance_per_origin.csv": COVARIANCE_PER_ORIGIN_COLUMNS,
        "classification.csv": CLASSIFICATION_COLUMNS,
        "protocol_gaps.csv": PROTOCOL_GAPS_COLUMNS,
        "failures.csv": FAILURE_COLUMNS,
        "map_optimizer_diagnostics.csv": MAP_OPTIMIZER_COLUMNS,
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
    for name in ("paired_summary.json", "covariance_summary.json"):
        path = bundle / name
        if not path.exists():
            errors.append(f"bundle table missing: {name}")
    if errors:
        raise SystemExit("check failed: " + "; ".join(errors[:20]))
    tables["paired_summary.json"] = common.load_json(bundle / "paired_summary.json")
    tables["covariance_summary.json"] = common.load_json(bundle / "covariance_summary.json")

    # Frozen / recomputed input hashes.
    cells_plan = cov_config.expected_cells()
    try:
        inputs = _input_digests_for_bundle(
            verify_frozen=verify_frozen,
            config_path=cfg,
            protocol_dir=proto,
            confirmation_dir=conf,
            section11_dir=sec,
            data_dir=ddir,
            joint_results_dir=joint_root,
            cells=cells_plan,
        )
    except SystemExit as err:
        raise SystemExit(f"check failed: {err}") from err
    recorded_inputs = manifest.get("inputs") or {}
    if recorded_inputs != inputs:
        # Name the first differing key.
        diff_key = ""
        for key in sorted(set(inputs) | set(recorded_inputs)):
            if inputs.get(key) != recorded_inputs.get(key):
                diff_key = key
                break
        raise SystemExit(
            f"check failed: MANIFEST.json input digest mismatch for {diff_key}"
        )

    # Accounting/labels/classification semantic checks on committed tables.
    errors = _validate_committed_tables(bundle, tables, manifest)
    if errors:
        raise SystemExit("check failed: " + "; ".join(errors[:20]))

    # Deterministic byte-identical table recomputation (when the machine-local
    # results tree is present).
    from_results = False
    results_tree_present = root.is_dir() and any(
        (root / f"manifest_{c['marginal_tag']}.json").exists() for c in cells_plan
    )
    if results_tree_present:
        recomputed = build_bundle_tables(
            root,
            cells_plan,
            joint_results_dir=joint_root,
            confirmation_dir=conf,
            section11_dir=sec,
        )
        key_map = {
            "cells.csv": ("origin", "twin"),
            "joint_verification.csv": ("role", "tag"),
            "pairing_accounting.csv": ("scope",),
            "paired_summary.csv": ("scope",),
            "covariance_per_origin.csv": ("origin",),
            "classification.csv": ("key",),
            "protocol_gaps.csv": ("item",),
            "failures.csv": ("origin", "config"),
            "map_optimizer_diagnostics.csv": ("cell_type", "tag"),
        }
        recomputed_rows = {
            "cells.csv": recomputed["cells"],
            "joint_verification.csv": recomputed["joint_verification"],
            "pairing_accounting.csv": recomputed["pairing_accounting"],
            "paired_summary.csv": recomputed["paired_summary_rows"],
            "covariance_per_origin.csv": recomputed["covariance_per_origin"],
            "classification.csv": recomputed["classification"],
            "protocol_gaps.csv": recomputed["protocol_gaps"],
            "failures.csv": recomputed["failures"],
            "map_optimizer_diagnostics.csv": recomputed["map_optimizer_diagnostics"],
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
                raise SystemExit(f"check failed: {msg or name + ' differs from recomputation'}")
        for name, payload in (
            ("paired_summary.json", recomputed["paired_summary"]),
            ("covariance_summary.json", recomputed["covariance_summary"]),
        ):
            if _json_text(payload) != (bundle / name).read_text(encoding="utf-8"):
                raise SystemExit(
                    f"check failed: {name} differs from deterministic recomputation"
                )
        from_results = True
    # README must match the manifest sha / table values it cites.
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    expected_readme = _readme_text(
        manifest,
        {
            "pairing_accounting": tables["pairing_accounting.csv"],
            "paired_summary": tables["paired_summary.csv"],
            "covariance_summary": tables["covariance_summary.json"],
            "protocol_gaps": tables["protocol_gaps.csv"],
        },
        manifest_sha,
    )
    if readme != expected_readme:
        raise SystemExit(
            "check failed: README.md differs from deterministic regeneration "
            f"for MANIFEST.json sha256 {manifest_sha}"
        )
    return {
        "ok": True,
        "manifest_sha256": manifest_sha,
        "results_tree_present": bool(results_tree_present),
        "tables_recomputed_from_results": bool(from_results),
        "cells_checked": len(tables["cells.csv"]),
        "classification_rows": len(tables["classification.csv"]),
        "covariance_rows": len(tables["covariance_per_origin.csv"]),
        "accounting_rows": len(tables["pairing_accounting.csv"]),
        "failures_rows": len(tables["failures.csv"]),
        "joint_verification_rows": len(tables["joint_verification.csv"]),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="verify frozen inputs and gates")
    mode.add_argument("--plan", action="store_true", help="write deterministic plan JSON + manifest")
    mode.add_argument("--run", action="store_true", help="fit the 48 marginal cells (resumable)")
    mode.add_argument("--collect", action="store_true", help="write the thin covariance-evaluation bundle")
    mode.add_argument("--check", action="store_true", help="verify the committed bundle")
    ap.add_argument("--resume", action="store_true", help="skip complete cells (default)")
    ap.add_argument("--plan-dir", type=Path, default=None)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--joint-results-root", type=Path, default=None)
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
            joint_results_dir=args.joint_results_root,
        )
        if code != 0:
            raise SystemExit(code)
        return
    if args.collect:
        collect(
            results_root=args.results_root,
            bundle_dir=args.bundle_dir,
            joint_results_dir=args.joint_results_root,
            run_command=args.run_command,
        )
        return
    if args.check:
        result = check(
            bundle_dir=args.bundle_dir,
            results_root=args.results_root,
            joint_results_dir=args.joint_results_root,
        )
        print(
            f"[check] ok manifest_sha256={result['manifest_sha256']} "
            f"results_tree_present={result['results_tree_present']} "
            f"tables_recomputed={result['tables_recomputed_from_results']} "
            f"cells_checked={result['cells_checked']} "
            f"joint_verification_rows={result['joint_verification_rows']} "
            f"accounting_rows={result['accounting_rows']} "
            f"covariance_rows={result['covariance_rows']} "
            f"classification_rows={result['classification_rows']} "
            f"failures_rows={result['failures_rows']}"
        )
        return


if __name__ == "__main__":  # pragma: no cover
    main()
