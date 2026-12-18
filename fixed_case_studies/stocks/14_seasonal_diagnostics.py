# ruff: noqa: N999, ISC004
"""Seasonal-potential diagnostic stage for PLAN P1-8 (T-035).

    python fixed_case_studies/stocks/14_seasonal_diagnostics.py --preflight
    python fixed_case_studies/stocks/14_seasonal_diagnostics.py --plan
    python fixed_case_studies/stocks/14_seasonal_diagnostics.py --run --resume
    python fixed_case_studies/stocks/14_seasonal_diagnostics.py --collect
    python fixed_case_studies/stocks/14_seasonal_diagnostics.py --check

Pre-registered D-051 repair design: ``fixed_case_studies/seasonal_diagnostics/DESIGN.md``
+ ``DESIGN.sha256`` (sha256 bdb6a687...; sidecar 6ab3662c...).  The preserved v1
``failure_requires_amendment`` evidence lives untouched in
``fixed_case_studies/seasonal_diagnostics/failure_evidence_v1/`` (v1 DESIGN
d47f6b8b..., MANIFEST 0db74ef6...).  Ten fixed mean-field ADVI diagnostic cells
mirror T-031's frozen panel: four stocks CONFIRMATION_CONFIGS at origin
2023-01-01 (seeds 42/43/44/45, cached ^GSPC NUTS source seed 120042) and six
smart-home cells (main/no_transfer x primary/origin_apr/origin_jul, seed 42,
cached temperature traces).  The repair keeps the v1 ELBO tail window 200 and
relative tolerance 0.05 unchanged, but starts from the exact 2000-iteration
``pm.fit`` block, continues the same ADVI state with 2000-iteration
``refine`` blocks up to 30 blocks / 60000 iterations, and stops at the first
block endpoint >=2 where the unchanged criterion passes at two consecutive
checkpoints.  It captures the full per-iteration ELBO trace from the actual
optimization via tested local wrappers without editing src and computes
pre-registered cap-boundary statistics for every Fourier component/group.
Diagnostic only: no scoring, selection, ranking, re-scoring,
predict/forecast/units/predictive emission, source/temp refit, network, GPU,
HPC, smoothing or paper edit.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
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
from fixed_case_studies.smart_home import config as smart_config
from fixed_case_studies.smart_home import runner as smart_runner
from fixed_case_studies.stocks import config as stock_config
from fixed_case_studies.stocks import runner

STAGE = "seasonal_diagnostics"
STUDY = "stocks+smart_home"
TASK_ID = "T-035"
BASE_SHA = "12f70d08f011482e0b7ba78bb865402d412d1951"
BRANCH = "work/T-035-p18-seasonal-diagnostics"
TAG_SUFFIX = "__seasonal_diagnostics"
DESIGN_PATH_REL = "fixed_case_studies/seasonal_diagnostics/DESIGN.md"
V1_EVIDENCE_DIR_NAME = "failure_evidence_v1"

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCKS_DIR = Path(__file__).resolve().parent
FIXED_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = STOCKS_DIR / "data"
PROTOCOL_DIR = FIXED_DIR / "protocol"
CONFIRMATION_DIR = FIXED_DIR / "confirmation"
SECTION11_DIR = FIXED_DIR / "section11"
SECTION11_SMART_HOME_DIR = FIXED_DIR / "section11_smart_home"
MECHANISM_DIR = FIXED_DIR / "mechanism" / "summary"
MAP_MULTISTART_DIR = FIXED_DIR / "map_multistart"
POSTERIOR_PREDICTIVE_DIR = FIXED_DIR / "posterior_predictive"
COVARIANCE_EVALUATION_DIR = FIXED_DIR / "covariance_evaluation"
COVARIANCE_COMPARISON_DIR = FIXED_DIR / "covariance_comparison"
BUNDLE_DIR = FIXED_DIR / "seasonal_diagnostics"
DESIGN_PATH = BUNDLE_DIR / "DESIGN.md"
DESIGN_SIDECAR = BUNDLE_DIR / "DESIGN.sha256"
RESULTS_ROOT = STOCKS_DIR / "results" / "seasonal_diagnostics_v2"
V1_EVIDENCE_DIR = BUNDLE_DIR / V1_EVIDENCE_DIR_NAME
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
T022_DATA_DIR = (
    MAIN_WORKTREE / ".pi" / "state" / "worktrees" / "T-022"
    / "fixed_case_studies" / "smart_home" / "data"
)
T022_TEMP_CACHE_DIR = (
    MAIN_WORKTREE / ".pi" / "state" / "worktrees" / "T-022"
    / "fixed_case_studies" / "smart_home" / "results" / "main" / "temp_cache"
)
T021_SOURCE_CACHE_DIR = (
    MAIN_WORKTREE / ".pi" / "state" / "worktrees" / "T-021"
    / "fixed_case_studies" / "stocks" / "results" / "confirmation" / "source_cache"
)
ARTIFACT_DIR = MAIN_WORKTREE / ".pi" / "artifacts" / "tasks" / TASK_ID
LEDGER_EXPERIMENTS_PATH = MAIN_WORKTREE / ".pi" / "state" / "EXPERIMENTS.jsonl"

FROZEN_DESIGN_SHA = "bdb6a687ad09deec85ed1296723a2ad1b5a4332d64eeddc6a05aa64f46996ca4"
FROZEN_DESIGN_SIDECAR_SHA = "6ab3662c7308de4e2bb7f3522b865e1deec93b6048a683f94fb726349f9b8c6f"
V1_DESIGN_SHA = "d47f6b8ba7d09b33b3f8dbdf2c37832c955295719a55f6d73b92d6f30c4228dd"
V1_DESIGN_SIDECAR_SHA = "70e05039603188b44ffb4f9f22da7b1ce9513302389dd25d7e3411cb5059a47f"
V1_MANIFEST_SHA = "0db74ef6b9208d438ce123d0ae01d6e4e46070228aad3158d6199b9c81134d45"
V1_SUMS_ENTRIES = 13
V1_ARCHIVE_FILES = 14
FROZEN_CONFIG_SHA = "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52"
FROZEN_ORIGINS_SHA = "ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0"
FROZEN_CONFIRMATION_MANIFEST_SHA = (
    "8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5"
)
FROZEN_CONFIRMATION_CELLS_SHA = (
    "ef13c1ce94310831dafe4da39e040798509fbb35021706fba59cff7729158562"
)
FROZEN_SECTION11_MANIFEST_SHA = (
    "c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc"
)
FROZEN_SECTION11_DIAG_SHA = (
    "40beb725b93426d662283d4042ec46444f6a206953cea8c2026cbf3a9e75d34b"
)
FROZEN_SECTION11_SMART_HOME_MANIFEST_SHA = (
    "a4134ece9292c981933cde21ac5848ada4e02891a2d25d669d66f2ba45b480df"
)
FROZEN_SECTION11_SMART_HOME_DIAG_SHA = (
    "d1e9e1455f0f22dbf99d3d4547b84e83a5be0d316ace340ec1107de20c90b08c"
)
FROZEN_MECHANISM_MANIFEST_SHA = (
    "28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77"
)
FROZEN_MECHANISM_DIAG_SHA = (
    "afcfdea2a7bfb6311413800ef5fa6e318016333b2322eeb34108f588c36c080a"
)
FROZEN_MECHANISM_REPORT_SHA = (
    "56398c17d823d1b7a4aa09474fb2dede01b6b5988e53eefddf880c2f00415dd7"
)
FROZEN_MAP_MANIFEST_SHA = (
    "64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3"
)
FROZEN_MAP_DIAG_SHA = (
    "cd8ed5f8d753af92a2918b58ba66217ab449b7d15a11d1f36e554d6431047840"
)
FROZEN_MAP_ANOMALIES_SHA = (
    "e4114f58beed3be5cab5706046a7fd87820e27489a9325a5ebd10593e4abf8a9"
)
FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SHA = (
    "4581f3c71bf9067f307789d7396b77510edece2d03d8af6894eb8275f1549632"
)
FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SIDECAR_SHA = (
    "17b01aad4820b09be9ee5721874eb4d2d8e1372583e0af8b3dca713ff51b3339"
)
FROZEN_POSTERIOR_PREDICTIVE_MANIFEST_SHA = (
    "3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476"
)
FROZEN_COVARIANCE_EVALUATION_MANIFEST_SHA = (
    "3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f"
)
FROZEN_COVARIANCE_DESIGN_SHA = (
    "3d6d30d0f129a2dc360538287e8944fbb4df408d4df79ec3f95327ab9450ba11"
)
FROZEN_DATA_FILES = 614
FROZEN_DATA_BYTES = 565242193
FROZEN_DATA_DIGEST = (
    "177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5"
)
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
FROZEN_SOURCE_STEM = "source__2023-01-01__nuts__seed120042"
FROZEN_SOURCE_DIGESTS = {
    f"{FROZEN_SOURCE_STEM}.pkl": (
        "ed5d36b1d11b8c1aa10a45c480e81c6828962bd065e2ba5097e43f622cf701a3"
    ),
    f"{FROZEN_SOURCE_STEM}.json": (
        "854d421df565a94dfd68e9dd6f45758363ee7e0270e5b8a67719cdab9c1c17f1"
    ),
    f"{FROZEN_SOURCE_STEM}.fit_info.json": (
        "3b420c0ab181e0a2fdd440c0b6d2c30568c866e2839f1f53c4709888f6dbf5e3"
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
FROZEN_REAUDIT_FILES = 46
MIN_FREE_BYTES = 3 * 1024**3

STOCKS_CONFIGS = tuple(CONFIRMATION_CONFIGS)
STOCK_ORIGIN = "2023-01-01"
STOCK_ORIGIN_INDEX = 0
STOCK_SOURCE_SEED = 120042
STOCK_SEEDS = tuple(
    int(runner.seed_for(STOCK_ORIGIN_INDEX, idx))
    for idx in range(len(STOCKS_CONFIGS))
)
SMART_HOME_CONFIGS = ("main", "no_transfer")
SMART_HOME_SPLITS = ("primary", "origin_apr", "origin_jul")
SMART_HOME_SEED = int(common.FINALIST_SEEDS[0])
SMART_HOME_SOURCE_SEED = int(common.BASE_SEED)
SMART_HOME_SERIES = tuple(smart_config.SMART_HOME_COLUMNS)

ADVI_INITIAL_N = 2000
ADVI_BLOCK_SIZE = 2000
ADVI_MAX_BLOCKS = 30
ADVI_MAX_N = ADVI_BLOCK_SIZE * ADVI_MAX_BLOCKS
ADVI_SETTLE_CONSECUTIVE = 2
ADVI_MIN_N = ADVI_BLOCK_SIZE * ADVI_SETTLE_CONSECUTIVE
ADVI_SAMPLES = 200
CORES = 1
EXPECTED_INFERENCE_METHOD = "advi"
EXPECTED_INFERENCE_CLASS = "vi_meanfield"
PLANNED_CELLS = len(STOCKS_CONFIGS) + len(SMART_HOME_CONFIGS) * len(SMART_HOME_SPLITS)
EXPECTED_BOUNDARY_ROWS = PLANNED_CELLS * 2
EXPECTED_CAP_ACTIVE_ROWS = 1
EXPECTED_CAP_INACTIVE_ROWS = EXPECTED_BOUNDARY_ROWS - EXPECTED_CAP_ACTIVE_ROWS

BOUNDARY_PRIMARY_TOL = 0.01
BOUNDARY_SECONDARY_TOLS = (0.005, 0.02)
ELBO_TAIL_WINDOW = 200
ELBO_TAIL_REL_TOL = 0.05
BOUNDARY_CONCENTRATION_FRAC = 0.50
ELBO_CHECKPOINT_STRIDE = 100


def elbo_checkpoint_indices(n_iterations: int) -> tuple[int, ...]:
    n = int(n_iterations)
    if n <= 0:
        return ()
    return tuple(sorted(set(range(0, n, ELBO_CHECKPOINT_STRIDE)) | {n - 1}))


EXPECTED_ELBO_TRACE_ROWS_MIN = PLANNED_CELLS * len(elbo_checkpoint_indices(ADVI_MIN_N))
EXPECTED_ELBO_TRACE_ROWS_MAX = PLANNED_CELLS * len(elbo_checkpoint_indices(ADVI_MAX_N))

SEALED_BUNDLES = (
    "confirmation",
    "section11",
    "section11_smart_home",
    "map_multistart",
    "historical" + "_provenance",
    "negative_control",
    "repeated_seeds",
    "posterior_predictive",
    "negative_transfer",
    "four_arm",
    "covariance_evaluation",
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
    "--splits",
    "--studies",
    "--origins",
    "--confirmation",
)
FORBIDDEN_LABELS = ("selection", "ranking", "rescore", "re-score", "confirmation")

NON_CLAIMS = [
    "This D-051 repair design changes only the pre-registered ADVI iteration schedule/completion rule; the v1 DESIGN/thresholds/decision rule and bundle are preserved byte-identical under failure_evidence_v1/ as failure_requires_amendment evidence and are never edited. No smoothing, seasonal-potential model change, protocol amendment, frozen/sealed-bundle edit or src/config edit was made.",
    "No configuration is selected, ranked or re-scored; SELECTED_CONFIG remains seasonal_reg_on; frozen confirmation numbers are unchanged; these 10 cells are a separate seasonal_diagnostics panel, never pooled with, substituted for or compared as confirmation or posterior-predictive panels.",
    "No new confirmation claim or paper/CLAIMS.json edit.",
    "Existing sealed NUTS diagnostics are all cap-inactive (24 ^GSPC sources under-mixed 0/24 usable; 2 distinct temperature source fits well mixed; 8 synthetic target cells cap-inactive 0/8 usable); no cap-active real-target NUTS fit exists and no cap-attributable NUTS mixing claim is made.",
    "Mean-field diagonal ADVI is an approximation, not a NUTS posterior; no convergence, posterior-validity, covariance-preservation or interval-validity claim; converged_flag is a mechanical ELBO block-settling flag only, and the reported final tail_rel_change is conditioned on the sequential stopping rule (two consecutive passing checkpoints over up to 29 block endpoints), which reduces but does not eliminate optional-stopping/selection bias and is not an unbiased convergence estimate.",
    "No calibration/coverage/CRPS/PIT/sharpness/interval-validity/covariance/accuracy/significance/selection/causal/seed-distribution/section-11/new-confirmation claim; one fixed origin/split panel, no full-panel claim.",
    "No smoothing is applied and no compared smoothed-model run is performed; smoothing_not_required means only that the unchanged pre-registered rule did not trigger under the repair protocol on this fixed panel, not that the piecewise potential is validated or that smoothing is never needed.",
]

CAP_ACTIVE_NUTS_GAP = (
    "no cap-active real-target NUTS fit exists; full NUTS target refit "
    "(9,962-21,725 parameters per cell) is out of budget "
    "(posterior_predictive/DESIGN.md section 3)"
)

BUNDLE_TABLES = (
    "cells.csv",
    "elbo_summary.csv",
    "elbo_trace.csv",
    "boundary_summary.csv",
    "map_gradient_summary.csv",
    "nuts_diagnostics_summary.csv",
    "smoothing_decision.json",
    "protocol_gaps.csv",
    "failures.csv",
)

CELLS_COLUMNS = [
    "cell_index", "study", "origin_or_split", "config", "target_seed",
    "source_seed", "source_stem", "source_pkl_sha256", "source_json_sha256",
    "source_fit_info_sha256", "temp_stem", "temp_pkl_sha256", "temp_json_sha256",
    "tag", "inference_method", "inference_class", "n_draws", "n_iterations",
    "cap_active_components", "cap_active_groups", "cap_inactive_components",
    "cap_inactive_reasons", "elbo_n_iterations", "elbo_n_blocks", "elbo_final",
    "elbo_tail_rel_change", "elbo_finite", "elbo_converged_flag",
    "boundary_frac_active_max", "boundary_frac_near_boundary_max",
    "boundary_margin_status", "manifest_sha256", "diagnostics_sha256",
    "fit_run_commit",
]
ELBO_SUMMARY_COLUMNS = [
    "study", "origin_or_split", "config", "target_seed", "tag",
    "n_iterations", "n_blocks", "block_size", "max_blocks",
    "settle_consecutive", "initial_elbo", "final_elbo", "min_elbo",
    "max_elbo", "monotonicity_fraction", "finite", "tail_window",
    "tail_prev_mean", "tail_last_mean", "tail_rel_change", "tail_rel_tol",
    "converged_flag", "settled_flag", "first_settled_block",
    "first_settled_iteration", "settle_checkpoint_history", "elbo_flag",
    "diagnostics_sha256", "manifest_sha256",
]
ELBO_TRACE_COLUMNS = [
    "study", "origin_or_split", "config", "target_seed", "tag",
    "iteration", "elbo",
]
BOUNDARY_COLUMNS = [
    "study", "origin_or_split", "config", "target_seed", "tag", "component",
    "model_idx", "period", "series_order", "pool_type", "tune_method",
    "loss_factor", "n_t", "lam_min", "lam_max", "n_groups",
    "n_groups_lam_active", "n_draws", "cap_active", "cap_status",
    "cap_inactive_reason", "margin_status", "n_group_draw_pairs",
    "frac_active", "frac_near_boundary", "frac_near_boundary_tol0p005",
    "frac_near_boundary_tol0p02", "frac_active_strict", "frac_inactive",
    "frac_inactive_strict", "margin_mean", "margin_min", "margin_q01",
    "margin_q05", "margin_q50", "margin_q95", "margin_q99", "margin_max",
    "n_groups_any_active", "n_groups_any_near_boundary",
    "potential_total_mean", "potential_total_min", "potential_total_max",
]
MAP_GRADIENT_COLUMNS = [
    "config", "config_index", "cells", "starts", "selected_starts",
    "success_starts", "success_fraction", "status_counts",
    "selected_jac_l2_n", "selected_jac_l2_min", "selected_jac_l2_q25",
    "selected_jac_l2_q50", "selected_jac_l2_q75", "selected_jac_l2_max",
    "converged_jac_l2_n", "converged_jac_l2_min", "converged_jac_l2_q25",
    "converged_jac_l2_q50", "converged_jac_l2_q75", "converged_jac_l2_max",
    "all_jac_l2_n", "all_jac_l2_min", "all_jac_l2_q25", "all_jac_l2_q50",
    "all_jac_l2_q75", "all_jac_l2_max", "n_at_transform_boundary",
    "n_nonfinite_jac_l2", "cap_active_config", "source_table",
    "source_table_sha256", "source_manifest_sha256",
]
NUTS_COLUMNS = [
    "group", "study", "origin_or_split", "labels", "config", "arm",
    "source_seed", "source_method", "n_chains", "n_draws", "n_params",
    "max_r_hat", "min_ess_bulk", "min_ess_tail", "min_bfmi",
    "n_divergences", "n_max_tree_depth_hits", "target_accept",
    "strict_gate_usable", "mixing_verdict", "cap_active",
    "cap_inactive_reason", "cap_active_nuts_gap", "bundle_path",
    "bundle_manifest_sha256", "diagnostics_sha256", "fit_info_sha256",
    "source_posterior_files", "source_posterior_sha256s",
]
FAILURE_COLUMNS = [
    "study", "stage", "origin", "config", "seed", "error", "message",
    "traceback", "at", "superseded",
]
GAPS_COLUMNS = ["gap_id", "item", "status", "reason", "evidence"]


# ---------------------------------------------------------------------------
# Basic helpers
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


def _cell_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return repr(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        if math.isnan(v):
            return ""
        return repr(v)
    if isinstance(value, (np.integer,)):
        return str(int(value))
    if isinstance(value, (np.bool_, bool)):
        return "True" if bool(value) else "False"
    return str(value)


def _csv_text(rows: list[dict], columns: list[str]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=columns, lineterminator="\n", extrasaction="ignore"
    )
    writer.writeheader()
    for row in rows:
        norm = {col: _cell_str(row.get(col, "")) for col in columns}
        writer.writerow(norm)
    return buf.getvalue()


def _atomic_write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    _atomic_write_text(path, _csv_text(rows, columns))


def _read_csv_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    return _read_csv_table(path)[1]


def _display_path(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def _default_artifact_dir() -> Path:
    return ARTIFACT_DIR


def _default_results_root() -> Path:
    return RESULTS_ROOT


def _thread_env() -> dict:
    keys = (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "JAX_PLATFORMS", "XLA_FLAGS",
        "PYTHONUNBUFFERED",
    )
    return {key: os.environ.get(key) for key in keys}


def _commit_sha_or_unknown() -> str:
    return common.commit_sha(REPO_ROOT)


def _parse_sha256sums(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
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


def _verify_sums_dir(directory: Path, label: str) -> dict:
    directory = Path(directory)
    sums_path = directory / "SHA256SUMS"
    if not sums_path.exists():
        raise SystemExit(f"sealed bundle {label}: missing SHA256SUMS at {sums_path}")
    proc = subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode != 0:
        raise SystemExit(
            f"sealed bundle {label}: SHA256SUMS verification failed: "
            f"{proc.stderr.strip()[-300:]}"
        )
    sums = _parse_sha256sums(sums_path)
    return {
        "ok": True,
        "files": len(sums),
        "checks": len(lines),
        "sums_sha256": _sha256(sums_path),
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
    for line in Path(path).read_text(encoding="utf-8").splitlines():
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


# ---------------------------------------------------------------------------
# Frozen input verification
# ---------------------------------------------------------------------------


def design_digest(design_path: Path | None = None, sidecar_path: Path | None = None) -> str:
    design = Path(design_path) if design_path is not None else DESIGN_PATH
    sidecar = Path(sidecar_path) if sidecar_path is not None else DESIGN_SIDECAR
    if not design.exists() or not sidecar.exists():
        raise SystemExit(
            "Refusing to run: the pre-registered design is missing "
            f"({design} / {sidecar}). Commit it before any real fit."
        )
    actual = _sha256(design)
    text = sidecar.read_text(encoding="utf-8").strip()
    stored = text.split()[0] if text else ""
    if actual != stored:
        raise SystemExit(
            "Refusing to run: DESIGN.md does not match DESIGN.sha256 "
            f"({actual} != {stored})."
        )
    if actual != FROZEN_DESIGN_SHA:
        raise SystemExit(
            f"Refusing to run: DESIGN.md sha256 {actual} != frozen T-035 repair design "
            f"{FROZEN_DESIGN_SHA}"
        )
    sidecar_sha = _sha256(sidecar)
    if sidecar_sha != FROZEN_DESIGN_SIDECAR_SHA:
        raise SystemExit(
            f"Refusing to run: DESIGN.sha256 sha256 {sidecar_sha} != frozen "
            f"{FROZEN_DESIGN_SIDECAR_SHA}"
        )
    return actual


def _verify_v1_evidence(bundle_dir: Path | None = None) -> dict:
    """Verify the preserved v1 failure_requires_amendment evidence archive."""
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    archive = bundle / V1_EVIDENCE_DIR_NAME
    if not archive.is_dir():
        raise SystemExit(
            f"v1 failure evidence directory missing: {archive} "
            f"(expected preserved v1 bundle {V1_EVIDENCE_DIR_NAME}/)"
        )
    design = archive / "DESIGN.md"
    sidecar = archive / "DESIGN.sha256"
    manifest = archive / "MANIFEST.json"
    sums_path = archive / "SHA256SUMS"
    for path in (design, sidecar, manifest, sums_path):
        if not path.exists():
            raise SystemExit(f"v1 failure evidence missing required file: {path}")
    design_sha = _sha256(design)
    if design_sha != V1_DESIGN_SHA:
        raise SystemExit(
            f"v1 failure evidence DESIGN.md sha256 {design_sha} != pinned "
            f"{V1_DESIGN_SHA} (preserved v1 design must not be edited)"
        )
    sidecar_text = sidecar.read_text(encoding="utf-8").strip()
    sidecar_stored = sidecar_text.split()[0] if sidecar_text else ""
    if sidecar_stored != V1_DESIGN_SHA:
        raise SystemExit(
            "v1 failure evidence DESIGN.sha256 does not pin preserved v1 DESIGN.md "
            f"({sidecar_stored!r} != {V1_DESIGN_SHA})"
        )
    sidecar_sha = _sha256(sidecar)
    if sidecar_sha != V1_DESIGN_SIDECAR_SHA:
        raise SystemExit(
            f"v1 failure evidence DESIGN.sha256 sha256 {sidecar_sha} != pinned "
            f"{V1_DESIGN_SIDECAR_SHA}"
        )
    manifest_sha = _sha256(manifest)
    if manifest_sha != V1_MANIFEST_SHA:
        raise SystemExit(
            f"v1 failure evidence MANIFEST.json sha256 {manifest_sha} != pinned "
            f"{V1_MANIFEST_SHA} (preserved v1 bundle must not be edited)"
        )
    sums = _parse_sha256sums(sums_path)
    if len(sums) != V1_SUMS_ENTRIES:
        raise SystemExit(
            f"v1 failure evidence SHA256SUMS entries {len(sums)} != pinned "
            f"{V1_SUMS_ENTRIES}"
        )
    actual_names = {p.name for p in archive.iterdir() if p.is_file()}
    expected_names = set(sums) | {"SHA256SUMS"}
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise SystemExit(
            "v1 failure evidence file set mismatch"
            + (f"; missing={missing}" if missing else "")
            + (f"; extra={extra}" if extra else "")
        )
    if len(actual_names) != V1_ARCHIVE_FILES:
        raise SystemExit(
            f"v1 failure evidence file count {len(actual_names)} != pinned "
            f"{V1_ARCHIVE_FILES}"
        )
    for name, expected in sorted(sums.items()):
        actual = _sha256(archive / name)
        if actual != expected:
            raise SystemExit(
                f"v1 failure evidence SHA256SUMS mismatch for {name} "
                f"({actual} != {expected})"
            )
    return {
        "path": f"fixed_case_studies/seasonal_diagnostics/{V1_EVIDENCE_DIR_NAME}",
        "design_path": f"{V1_EVIDENCE_DIR_NAME}/DESIGN.md",
        "design_sha256": design_sha,
        "sidecar_sha256": sidecar_sha,
        "manifest_sha256": manifest_sha,
        "sums_sha256": _sha256(sums_path),
        "files": len(actual_names),
        "sums_entries": len(sums),
        "v1_decision": "failure_requires_amendment",
        "v1_trigger": "elbo_tail_not_settled",
        "status": "preserved_read_only_verified",
    }


def _verify_frozen_config(config_path: Path | None = None) -> str:
    path = Path(config_path) if config_path is not None else CONFIG_PATH
    if not path.exists():
        raise SystemExit(f"Refusing to run: frozen stocks/config.py missing {path}")
    digest = _sha256(path)
    if digest != FROZEN_CONFIG_SHA:
        raise SystemExit(
            f"Refusing to run: fixed_case_studies/stocks/config.py sha256 {digest} "
            f"!= frozen {FROZEN_CONFIG_SHA}"
        )
    return digest


def frozen_origins(protocol_dir: Path | None = None) -> dict:
    directory = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    path = directory / "CONFIRMATION_ORIGINS.csv"
    sidecar_path = directory / "CONFIRMATION_ORIGINS.sha256"
    if not path.exists() or not sidecar_path.exists():
        raise SystemExit(f"Refusing to run: frozen origins/sidecar missing in {directory}")
    digest = _sha256(path)
    sidecar = sidecar_path.read_text(encoding="utf-8").strip()
    expected = sidecar.split()[0] if sidecar else ""
    if digest != FROZEN_ORIGINS_SHA or expected != FROZEN_ORIGINS_SHA:
        raise SystemExit(
            "Refusing to run: frozen CONFIRMATION_ORIGINS.csv sha256/sidecar "
            f"{digest}/{expected} != frozen {FROZEN_ORIGINS_SHA}"
        )
    frame = pd.read_csv(path)
    if "origin" not in frame.columns:
        raise SystemExit("Refusing to run: CONFIRMATION_ORIGINS.csv lacks origin column")
    origins = pd.to_datetime(frame["origin"]).dt.strftime("%Y-%m-%d").tolist()
    if len(origins) != 24 or origins[0] != STOCK_ORIGIN:
        raise SystemExit(
            f"Refusing to run: expected 24 frozen origins starting {STOCK_ORIGIN}, "
            f"got {len(origins)} starting {origins[0] if origins else None}"
        )
    return {
        "path": "fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv",
        "sha256": digest,
        "sidecar_sha256": _sha256(sidecar_path),
        "rows": len(origins),
        "origins": origins,
    }


def _verify_confirmation(conf_dir: Path | None = None) -> dict:
    directory = Path(conf_dir) if conf_dir is not None else CONFIRMATION_DIR
    manifest_path = directory / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(f"frozen confirmation MANIFEST.json missing: {manifest_path}")
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != FROZEN_CONFIRMATION_MANIFEST_SHA:
        raise SystemExit(
            f"frozen confirmation MANIFEST.json sha256 mismatch: {manifest_sha} != "
            f"{FROZEN_CONFIRMATION_MANIFEST_SHA}"
        )
    sums = _verify_sums_dir(directory, "confirmation")
    cells_path = directory / "cells.csv"
    if not cells_path.exists():
        raise SystemExit(f"frozen confirmation cells.csv missing: {cells_path}")
    cells_sha = _sha256(cells_path)
    if cells_sha != FROZEN_CONFIRMATION_CELLS_SHA:
        raise SystemExit(
            f"frozen confirmation cells.csv sha256 mismatch: {cells_sha} != "
            f"{FROZEN_CONFIRMATION_CELLS_SHA}"
        )
    manifest = common.load_json(manifest_path)
    recorded = manifest.get("files", {}).get("cells.csv")
    if recorded != cells_sha:
        raise SystemExit(
            f"confirmation MANIFEST cells.csv digest {recorded} != actual {cells_sha}"
        )
    rows = _read_csv_rows(cells_path)
    if len(rows) != 96:
        raise SystemExit(f"confirmation cells.csv rows {len(rows)} != 96")
    source_fits = manifest.get("source_fits", {}).get("origins", [])
    origin_fits = {row["origin"]: row for row in source_fits if "origin" in row}
    if "2023-01-01" not in origin_fits:
        raise SystemExit("confirmation MANIFEST source_fits lacks origin 2023-01-01")
    return {
        "manifest_sha256": manifest_sha,
        "cells_sha256": cells_sha,
        "cells_rows": len(rows),
        "source_fits": origin_fits,
        "sums": sums,
    }


def _verify_section11(sec_dir: Path | None = None) -> dict:
    directory = Path(sec_dir) if sec_dir is not None else SECTION11_DIR
    manifest_path = directory / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(f"frozen section11 MANIFEST.json missing: {manifest_path}")
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != FROZEN_SECTION11_MANIFEST_SHA:
        raise SystemExit(
            f"frozen section11 MANIFEST.json sha256 mismatch: {manifest_sha} != "
            f"{FROZEN_SECTION11_MANIFEST_SHA}"
        )
    sums = _verify_sums_dir(directory, "section11")
    diag_path = directory / "diagnostics.csv"
    if not diag_path.exists():
        raise SystemExit(f"frozen section11 diagnostics.csv missing: {diag_path}")
    diag_sha = _sha256(diag_path)
    if diag_sha != FROZEN_SECTION11_DIAG_SHA:
        raise SystemExit(
            f"frozen section11 diagnostics.csv sha256 mismatch: {diag_sha} != "
            f"{FROZEN_SECTION11_DIAG_SHA}"
        )
    rows = _read_csv_rows(diag_path)
    if len(rows) != 24:
        raise SystemExit(f"section11 diagnostics.csv rows {len(rows)} != 24")
    index_path = directory / "index.csv"
    index_rows = len(_read_csv_rows(index_path)) if index_path.exists() else 0
    return {
        "manifest_sha256": manifest_sha,
        "diagnostics_sha256": diag_sha,
        "diagnostics_rows": len(rows),
        "index_rows": index_rows,
        "sums": sums,
    }


def _verify_section11_smart_home(ss_dir: Path | None = None) -> dict:
    directory = Path(ss_dir) if ss_dir is not None else SECTION11_SMART_HOME_DIR
    manifest_path = directory / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"frozen section11_smart_home MANIFEST.json missing: {manifest_path}"
        )
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != FROZEN_SECTION11_SMART_HOME_MANIFEST_SHA:
        raise SystemExit(
            "frozen section11_smart_home MANIFEST.json sha256 mismatch: "
            f"{manifest_sha} != {FROZEN_SECTION11_SMART_HOME_MANIFEST_SHA}"
        )
    sums = _verify_sums_dir(directory, "section11_smart_home")
    diag_path = directory / "diagnostics.csv"
    if not diag_path.exists():
        raise SystemExit(
            f"frozen section11_smart_home diagnostics.csv missing: {diag_path}"
        )
    diag_sha = _sha256(diag_path)
    if diag_sha != FROZEN_SECTION11_SMART_HOME_DIAG_SHA:
        raise SystemExit(
            "frozen section11_smart_home diagnostics.csv sha256 mismatch: "
            f"{diag_sha} != {FROZEN_SECTION11_SMART_HOME_DIAG_SHA}"
        )
    rows = _read_csv_rows(diag_path)
    if len(rows) != 3:
        raise SystemExit(f"section11_smart_home diagnostics.csv rows {len(rows)} != 3")
    distinct = len(
        {
            (row.get("max_r_hat"), row.get("min_ess_bulk"), row.get("min_ess_tail"))
            for row in rows
        }
    )
    if distinct != 2:
        raise SystemExit(
            f"section11_smart_home distinct temperature fits {distinct} != 2"
        )
    return {
        "manifest_sha256": manifest_sha,
        "diagnostics_sha256": diag_sha,
        "diagnostics_rows": len(rows),
        "distinct_source_fits": distinct,
        "sums": sums,
    }


def _verify_mechanism(mech_dir: Path | None = None) -> dict:
    directory = Path(mech_dir) if mech_dir is not None else MECHANISM_DIR
    manifest_path = directory / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(f"frozen mechanism MANIFEST.json missing: {manifest_path}")
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != FROZEN_MECHANISM_MANIFEST_SHA:
        raise SystemExit(
            f"frozen mechanism MANIFEST.json sha256 mismatch: {manifest_sha} != "
            f"{FROZEN_MECHANISM_MANIFEST_SHA}"
        )
    sums_path = directory / "SHA256SUMS"
    if not sums_path.exists():
        raise SystemExit(f"frozen mechanism SHA256SUMS missing: {sums_path}")
    proc = subprocess.run(
        ["sha256sum", "-c", "fixed_case_studies/mechanism/summary/SHA256SUMS"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(
            "frozen mechanism_summary SHA256SUMS verification failed: "
            f"{proc.stderr.strip()[-300:]}"
        )
    sums_entries = _parse_sha256sums(sums_path)
    sums = {
        "ok": True,
        "files": len(sums_entries),
        "checks": len(
            [line for line in proc.stdout.splitlines() if line.strip()]
        ),
        "sums_sha256": _sha256(sums_path),
    }
    diag_path = directory / "diagnostics.csv"
    report_path = directory / "REPORT.md"
    if not diag_path.exists() or not report_path.exists():
        raise SystemExit(f"frozen mechanism diagnostics/REPORT missing in {directory}")
    diag_sha = _sha256(diag_path)
    report_sha = _sha256(report_path)
    if diag_sha != FROZEN_MECHANISM_DIAG_SHA:
        raise SystemExit(
            f"frozen mechanism diagnostics.csv sha256 mismatch: {diag_sha}"
        )
    if report_sha != FROZEN_MECHANISM_REPORT_SHA:
        raise SystemExit(f"frozen mechanism REPORT.md sha256 mismatch: {report_sha}")
    rows = _read_csv_rows(diag_path)
    target_rows = [row for row in rows if row.get("kind") == "target_nuts"]
    if len(target_rows) != 8:
        raise SystemExit(
            f"mechanism target_nuts rows {len(target_rows)} != 8"
        )
    return {
        "manifest_sha256": manifest_sha,
        "diagnostics_sha256": diag_sha,
        "report_sha256": report_sha,
        "diagnostics_rows": len(rows),
        "target_nuts_rows": len(target_rows),
        "sums": sums,
    }


def _verify_map_multistart(map_dir: Path | None = None) -> dict:
    directory = Path(map_dir) if map_dir is not None else MAP_MULTISTART_DIR
    manifest_path = directory / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(f"frozen map_multistart MANIFEST.json missing: {manifest_path}")
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != FROZEN_MAP_MANIFEST_SHA:
        raise SystemExit(
            f"frozen map_multistart MANIFEST.json sha256 mismatch: {manifest_sha} != "
            f"{FROZEN_MAP_MANIFEST_SHA}"
        )
    sums = _verify_sums_dir(directory, "map_multistart")
    diag_path = directory / "start_diagnostics.csv"
    anomalies_path = directory / "anomalies.csv"
    if not diag_path.exists() or not anomalies_path.exists():
        raise SystemExit(f"frozen map_multistart tables missing in {directory}")
    diag_sha = _sha256(diag_path)
    anomalies_sha = _sha256(anomalies_path)
    if diag_sha != FROZEN_MAP_DIAG_SHA:
        raise SystemExit(
            f"frozen map_multistart start_diagnostics.csv sha256 mismatch: {diag_sha}"
        )
    if anomalies_sha != FROZEN_MAP_ANOMALIES_SHA:
        raise SystemExit(
            f"frozen map_multistart anomalies.csv sha256 mismatch: {anomalies_sha}"
        )
    rows = _read_csv_rows(diag_path)
    if len(rows) != 480:
        raise SystemExit(f"map_multistart start_diagnostics rows {len(rows)} != 480")
    return {
        "manifest_sha256": manifest_sha,
        "start_diagnostics_sha256": diag_sha,
        "anomalies_sha256": anomalies_sha,
        "start_diagnostics_rows": len(rows),
        "sums": sums,
    }


def _verify_posterior_predictive(pp_dir: Path | None = None) -> dict:
    directory = Path(pp_dir) if pp_dir is not None else POSTERIOR_PREDICTIVE_DIR
    design = directory / "DESIGN.md"
    sidecar = directory / "DESIGN.sha256"
    manifest_path = directory / "MANIFEST.json"
    if not design.exists() or not sidecar.exists() or not manifest_path.exists():
        raise SystemExit(
            f"frozen posterior_predictive DESIGN/SIDECAR/MANIFEST missing in {directory}"
        )
    design_sha = _sha256(design)
    sidecar_sha = _sha256(sidecar)
    if design_sha != FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SHA:
        raise SystemExit(
            f"frozen posterior_predictive DESIGN.md sha256 mismatch: {design_sha}"
        )
    if sidecar_sha != FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SIDECAR_SHA:
        raise SystemExit(
            f"frozen posterior_predictive DESIGN.sha256 sha256 mismatch: {sidecar_sha}"
        )
    stored = sidecar.read_text(encoding="utf-8").strip().split()[0]
    if stored != design_sha:
        raise SystemExit("posterior_predictive DESIGN.sha256 does not match DESIGN.md")
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != FROZEN_POSTERIOR_PREDICTIVE_MANIFEST_SHA:
        raise SystemExit(
            "frozen posterior_predictive MANIFEST.json sha256 mismatch: "
            f"{manifest_sha}"
        )
    return {
        "design_sha256": design_sha,
        "design_sidecar_sha256": sidecar_sha,
        "manifest_sha256": manifest_sha,
    }


def _verify_covariance_inputs(
    cov_eval_dir: Path | None = None,
    cov_design_dir: Path | None = None,
) -> dict:
    eval_dir = (
        Path(cov_eval_dir) if cov_eval_dir is not None else COVARIANCE_EVALUATION_DIR
    )
    design_dir = (
        Path(cov_design_dir)
        if cov_design_dir is not None
        else COVARIANCE_COMPARISON_DIR
    )
    manifest_path = eval_dir / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"frozen covariance_evaluation MANIFEST.json missing: {manifest_path}"
        )
    manifest_sha = _sha256(manifest_path)
    if manifest_sha != FROZEN_COVARIANCE_EVALUATION_MANIFEST_SHA:
        raise SystemExit(
            "frozen covariance_evaluation MANIFEST.json sha256 mismatch: "
            f"{manifest_sha}"
        )
    design = design_dir / "DESIGN.md"
    sidecar = design_dir / "DESIGN.sha256"
    if not design.exists() or not sidecar.exists():
        raise SystemExit(f"frozen covariance_comparison DESIGN missing in {design_dir}")
    design_sha = _sha256(design)
    if design_sha != FROZEN_COVARIANCE_DESIGN_SHA:
        raise SystemExit(
            f"frozen covariance_comparison DESIGN.md sha256 mismatch: {design_sha}"
        )
    stored = sidecar.read_text(encoding="utf-8").strip().split()[0]
    if stored != design_sha:
        raise SystemExit(
            "covariance_comparison DESIGN.sha256 does not match DESIGN.md"
        )
    return {
        "covariance_evaluation_manifest_sha256": manifest_sha,
        "covariance_comparison_design_sha256": design_sha,
    }


def _sealed_bundles() -> dict:
    base = FIXED_DIR
    out: dict[str, dict] = {}
    for name in SEALED_BUNDLES:
        directory = base / name
        if name == "reaudit":
            proc = subprocess.run(
                ["sha256sum", "-c", "fixed_case_studies/reaudit/SHA256SUMS"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise SystemExit(
                    f"sealed bundle red: reaudit SHA256SUMS verification failed: "
                    f"{proc.stderr.strip()[-300:]}"
                )
            sums = _parse_sha256sums(directory / "SHA256SUMS")
            if len(sums) != FROZEN_REAUDIT_FILES:
                raise SystemExit(
                    f"sealed bundle red: reaudit SHA256SUMS entries {len(sums)} != "
                    f"{FROZEN_REAUDIT_FILES}"
                )
            status = common.load_json(directory / "FINDING_STATUS.json")
            expected_counts = {
                "fixed": 15, "still-open": 12, "refuted": 0, "retired": 0,
            }
            if status.get("status_counts") != expected_counts:
                raise SystemExit(
                    "sealed bundle red: reaudit status_counts "
                    f"{status.get('status_counts')} != {expected_counts}"
                )
            rows = status.get("rows", status.get("findings", []))
            if len(rows) != 27:
                raise SystemExit(f"sealed bundle red: reaudit rows {len(rows)} != 27")
            audit_manifest = common.load_json(directory / "MANIFEST.json")
            if len(audit_manifest.get("logs", [])) != 44:
                raise SystemExit(
                    "sealed bundle red: reaudit MANIFEST.logs "
                    f"{len(audit_manifest.get('logs', []))} != 44"
                )
            out[name] = {
                "ok": True,
                "files": len(sums),
                "checks": len(sums),
                "sums_sha256": _sha256(directory / "SHA256SUMS"),
            }
        else:
            out[name] = _verify_sums_dir(directory, name)
    return out


def _sealed_record(sealed: dict) -> dict:
    return {
        name: {"ok": item["ok"], "files": item["files"]}
        for name, item in sealed.items()
    }


def _data_tree_digest(data_dir: Path) -> dict:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise SystemExit(f"Refusing to run: stocks data tree missing {data_dir}")
    files = [p for p in sorted(data_dir.rglob("*")) if p.is_file()]
    lines = []
    total_bytes = 0
    digest_map = {}
    for path in files:
        rel = path.relative_to(data_dir).as_posix()
        h = _sha256(path)
        lines.append(f"{rel} {h}")
        digest_map[rel] = h
        total_bytes += path.stat().st_size
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return {
        "files": len(files),
        "bytes": total_bytes,
        "digest": digest,
        "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
        "file_digests": digest_map,
    }


def _verify_data_tree(
    data_dir: Path | None = None,
    *,
    confirmation_cells_rows: list[dict] | None = None,
) -> dict:
    directory = Path(data_dir) if data_dir is not None else DATA_DIR
    tree = _data_tree_digest(directory)
    if tree["files"] != FROZEN_DATA_FILES:
        raise SystemExit(
            f"stocks data tree files {tree['files']} != frozen {FROZEN_DATA_FILES}"
        )
    if tree["bytes"] != FROZEN_DATA_BYTES:
        raise SystemExit(
            f"stocks data tree bytes {tree['bytes']} != frozen {FROZEN_DATA_BYTES}"
        )
    if tree["digest"] != FROZEN_DATA_DIGEST:
        raise SystemExit(
            f"stocks data tree digest {tree['digest']} != frozen {FROZEN_DATA_DIGEST}"
        )
    universe = directory / "universe" / f"universe_{STOCK_ORIGIN}.csv"
    if not universe.exists():
        raise SystemExit(f"Refusing to run: frozen universe missing for {STOCK_ORIGIN}")
    universe_sha = _sha256(universe)
    if confirmation_cells_rows is not None:
        matched = [
            row for row in confirmation_cells_rows
            if row.get("origin") == STOCK_ORIGIN
            and row.get("config") == "seasonal_reg_on"
        ]
        if matched and matched[0].get("universe_sha256") != universe_sha:
            raise SystemExit(
                f"stocks universe cross-check mismatch for {STOCK_ORIGIN}: "
                f"{universe_sha} != {matched[0].get('universe_sha256')}"
            )
    return {
        "files": tree["files"],
        "bytes": tree["bytes"],
        "digest": tree["digest"],
        "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
        "universe_file": f"universe/universe_{STOCK_ORIGIN}.csv",
        "universe_sha256": universe_sha,
        "universe_files": len(list((directory / "universe").glob("universe_*.csv"))),
    }


def _smart_home_data_tree(data_dir: Path | None = None) -> dict:
    directory = Path(data_dir) if data_dir is not None else T022_DATA_DIR
    if not directory.exists():
        raise SystemExit(f"Refusing to run: T-022 smart-home data missing {directory}")
    files = [p for p in sorted(directory.rglob("*")) if p.is_file()]
    names = sorted(p.relative_to(directory).as_posix() for p in files)
    if names != sorted(FROZEN_T022_DATA_HASHES):
        raise SystemExit(
            f"T-022 smart-home data file set {names} != "
            f"{sorted(FROZEN_T022_DATA_HASHES)}"
        )
    lines = []
    total_bytes = 0
    digests = {}
    for path in files:
        rel = path.relative_to(directory).as_posix()
        h = _sha256(path)
        expected = FROZEN_T022_DATA_HASHES.get(rel)
        if h != expected:
            raise SystemExit(
                f"T-022 smart-home data hash mismatch for {rel}: {h} != {expected}"
            )
        lines.append(f"{rel} {h}")
        digests[rel] = h
        total_bytes += path.stat().st_size
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    if (
        len(files) != FROZEN_T022_DATA_FILES
        or total_bytes != FROZEN_T022_DATA_BYTES
        or digest != FROZEN_T022_DATA_DIGEST
    ):
        raise SystemExit(
            "T-022 smart-home data tree digest/size mismatch: "
            f"{len(files)} files / {total_bytes} B / {digest}"
        )
    return {
        "dir": _display_path(directory),
        "files": len(files),
        "bytes": total_bytes,
        "digest": digest,
        "file_digests": digests,
    }


def _verify_source_frozen_dir(directory: Path | None = None) -> dict:
    source_dir = Path(directory) if directory is not None else T021_SOURCE_CACHE_DIR
    entries = {}
    for name, expected in FROZEN_SOURCE_DIGESTS.items():
        path = source_dir / name
        if not path.exists():
            raise SystemExit(
                f"Refusing to run: missing frozen source triple file {path}"
            )
        digest = _sha256(path)
        if digest != expected:
            raise SystemExit(
                f"Refusing to run: frozen source triple {name} digest {digest} != "
                f"{expected}"
            )
        entries[name] = {"sha256": digest, "bytes": path.stat().st_size}
    return {
        "dir": _display_path(source_dir),
        "entries": entries,
        "files": {name: entry["sha256"] for name, entry in entries.items()},
    }


def _verify_temp_frozen_dir(directory: Path | None = None) -> dict:
    temp_dir = Path(directory) if directory is not None else T022_TEMP_CACHE_DIR
    entries = {}
    for name, expected in FROZEN_TEMP_DIGESTS.items():
        path = temp_dir / name
        if not path.exists():
            raise SystemExit(
                f"Refusing to run: missing T-022 temperature trace {path}"
            )
        digest = _sha256(path)
        if digest != expected:
            raise SystemExit(
                f"Refusing to run: T-022 temperature trace {name} digest {digest} != "
                f"{expected}"
            )
        entries[name] = {"sha256": digest, "bytes": path.stat().st_size}
    return {
        "dir": _display_path(temp_dir),
        "entries": entries,
        "files": {name: entry["sha256"] for name, entry in entries.items()},
    }


def _verify_exact_entries(
    directory: Path,
    expected: dict[str, str],
    *,
    label: str,
    require_read_only: bool = True,
) -> dict:
    directory = Path(directory)
    if not directory.exists():
        raise SystemExit(f"Refusing to run: {label} directory missing {directory}")
    entries = [p for p in sorted(directory.iterdir())]
    names = sorted(p.name for p in entries)
    expected_names = sorted(expected)
    if any(p.is_dir() for p in entries):
        raise SystemExit(f"Refusing to run: {label} has unexpected subdirectory")
    stray = sorted(set(names) - set(expected_names))
    missing = sorted(set(expected_names) - set(names))
    if stray:
        raise SystemExit(f"Refusing to run: {label} has stray file(s): {stray}")
    if missing:
        raise SystemExit(f"Refusing to run: {label} missing file(s): {missing}")
    file_map = {}
    for name in expected_names:
        path = directory / name
        digest = _sha256(path)
        if digest != expected[name]:
            raise SystemExit(
                f"Refusing to run: {label} file {name} hash {digest} != "
                f"expected {expected[name]}"
            )
        if require_read_only and (path.stat().st_mode & 0o222):
            raise SystemExit(
                f"Refusing to run: {label} file {name} is writable; must be read-only"
            )
        file_map[name] = {
            "sha256": digest,
            "bytes": path.stat().st_size,
        }
    lines = [f"{name} {expected[name]}" for name in expected_names]
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return {
        "dir": _display_path(directory),
        "files": len(names),
        "bytes": sum(entry["bytes"] for entry in file_map.values()),
        "digest": digest,
        "entries": file_map,
    }


def _verify_source_cache_dir(
    cache_dir: Path | None = None, *, require_read_only: bool = True
) -> dict:
    directory = (
        Path(cache_dir) if cache_dir is not None else _default_results_root() / "source_cache"
    )
    return _verify_exact_entries(
        directory,
        FROZEN_SOURCE_DIGESTS,
        label="source_cache",
        require_read_only=require_read_only,
    )


def _verify_temp_cache_dir(
    cache_dir: Path | None = None, *, require_read_only: bool = True
) -> dict:
    directory = (
        Path(cache_dir) if cache_dir is not None else _default_results_root() / "temp_cache"
    )
    return _verify_exact_entries(
        directory,
        FROZEN_TEMP_DIGESTS,
        label="temp_cache",
        require_read_only=require_read_only,
    )


def _prepare_caches(
    root: Path,
    *,
    source_src: Path | None = None,
    temp_src: Path | None = None,
) -> dict:
    root = Path(root)
    source_frozen = Path(source_src) if source_src is not None else T021_SOURCE_CACHE_DIR
    temp_frozen = Path(temp_src) if temp_src is not None else T022_TEMP_CACHE_DIR
    # Verify the frozen originals first.
    for name, expected in FROZEN_SOURCE_DIGESTS.items():
        src = source_frozen / name
        if not src.exists():
            raise SystemExit(f"Refusing to run: missing frozen source triple file {src}")
        if _sha256(src) != expected:
            raise SystemExit(
                f"Refusing to run: frozen source cache differs for {name}"
            )
    for name, expected in FROZEN_TEMP_DIGESTS.items():
        src = temp_frozen / name
        if not src.exists():
            raise SystemExit(f"Refusing to run: missing frozen temperature trace {src}")
        if _sha256(src) != expected:
            raise SystemExit(
                f"Refusing to run: frozen temperature trace differs for {name}"
            )
    for target_name, frozen, expected in (
        ("source_cache", source_frozen, FROZEN_SOURCE_DIGESTS),
        ("temp_cache", temp_frozen, FROZEN_TEMP_DIGESTS),
    ):
        target = root / target_name
        target.mkdir(parents=True, exist_ok=True)
        existing = sorted(p.name for p in target.iterdir())
        allowed = sorted(expected)
        stray = sorted(set(existing) - set(allowed))
        if stray:
            raise SystemExit(
                f"Refusing to run: target {target_name} has stray file(s): {stray}"
            )
        for name in allowed:
            src = frozen / name
            dst = target / name
            if dst.exists():
                if _sha256(dst) != expected[name]:
                    raise SystemExit(
                        f"Refusing to run: target {target_name} file {name} mismatch"
                    )
                dst.chmod(0o444)
            else:
                shutil.copyfile(src, dst)
                dst.chmod(0o444)
    source_info = _verify_source_cache_dir(root / "source_cache")
    temp_info = _verify_temp_cache_dir(root / "temp_cache")
    return {"source_cache": source_info, "temp_cache": temp_info}


def _verify_caches_ready(root: Path) -> dict:
    return {
        "source_cache": _verify_source_cache_dir(Path(root) / "source_cache"),
        "temp_cache": _verify_temp_cache_dir(Path(root) / "temp_cache"),
    }


def _input_snapshots(root: Path) -> dict:
    root = Path(root)
    source = _verify_source_cache_dir(root / "source_cache")
    temp = _verify_temp_cache_dir(root / "temp_cache")
    t022 = _smart_home_data_tree()
    frozen_source = {
        name: _sha256(Path(T021_SOURCE_CACHE_DIR) / name)
        for name in sorted(FROZEN_SOURCE_DIGESTS)
        if (Path(T021_SOURCE_CACHE_DIR) / name).exists()
    }
    frozen_temp = {
        name: _sha256(Path(T022_TEMP_CACHE_DIR) / name)
        for name in sorted(FROZEN_TEMP_DIGESTS)
        if (Path(T022_TEMP_CACHE_DIR) / name).exists()
    }
    return {
        "source_cache": {
            "entries": source["entries"],
            "digest": source["digest"],
            "files": source["files"],
        },
        "temp_cache": {
            "entries": temp["entries"],
            "digest": temp["digest"],
            "files": temp["files"],
        },
        "smart_home_data": t022["file_digests"],
        "t021_source_originals": frozen_source,
        "t022_temp_originals": frozen_temp,
    }


def _verify_inputs_unchanged(root: Path, pre: dict) -> dict:
    post = _input_snapshots(root)
    if post != pre:
        changed = [section for section in sorted(pre) if post.get(section) != pre.get(section)]
        raise SystemExit(
            "Refusing to continue: frozen read-only inputs changed during run "
            f"({', '.join(changed)}); no source/temp refit or new source/temp file allowed"
        )
    _atomic_write_json(Path(root) / "input_snapshots_post.json", post)
    return post


def _verify_frozen_inputs(
    *,
    check_sealed: bool = True,
    check_data: bool = True,
    check_source: bool = True,
    check_temp: bool = True,
    check_t022: bool = True,
    check_disk: bool = True,
    check_active: bool = False,
    config_path: Path | None = None,
    protocol_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    section11_smart_home_dir: Path | None = None,
    mechanism_dir: Path | None = None,
    map_dir: Path | None = None,
    posterior_predictive_dir: Path | None = None,
    covariance_eval_dir: Path | None = None,
    covariance_design_dir: Path | None = None,
    data_dir: Path | None = None,
    source_dir: Path | None = None,
    temp_dir: Path | None = None,
    t022_data_dir: Path | None = None,
) -> dict:
    design_sha = design_digest()
    config_sha = _verify_frozen_config(config_path)
    origins = frozen_origins(protocol_dir)
    confirmation = _verify_confirmation(confirmation_dir)
    section11 = _verify_section11(section11_dir)
    section11_sh = _verify_section11_smart_home(section11_smart_home_dir)
    mechanism = _verify_mechanism(mechanism_dir)
    map_info = _verify_map_multistart(map_dir)
    pp_info = _verify_posterior_predictive(posterior_predictive_dir)
    cov_info = _verify_covariance_inputs(covariance_eval_dir, covariance_design_dir)
    sealed = _sealed_bundles() if check_sealed else {}
    disk = _check_disk_free() if check_disk else {}
    data_info = None
    if check_data:
        conf_rows = None
        conf_dir = Path(confirmation_dir) if confirmation_dir else CONFIRMATION_DIR
        cells_path = conf_dir / "cells.csv"
        if cells_path.exists():
            conf_rows = _read_csv_rows(cells_path)
        data_info = _verify_data_tree(data_dir, confirmation_cells_rows=conf_rows)
    source_info = None
    if check_source:
        source_info = _verify_source_frozen_dir(source_dir)
    temp_info = None
    if check_temp:
        temp_info = _verify_temp_frozen_dir(temp_dir)
    t022_info = None
    if check_t022:
        t022_info = _smart_home_data_tree(t022_data_dir)
    active = _active_experiments()
    if check_active and active:
        raise SystemExit(
            "preflight failed: active experiment(s) present: "
            + ", ".join(f"{item['id']}({item['status']})" for item in active)
        )
    return {
        "design": {
            "path": DESIGN_PATH_REL,
            "sha256": design_sha,
            "sidecar_sha256": FROZEN_DESIGN_SIDECAR_SHA,
        },
        "config_sha256": config_sha,
        "origins": origins,
        "confirmation": confirmation,
        "section11": section11,
        "section11_smart_home": section11_sh,
        "mechanism": mechanism,
        "map_multistart": map_info,
        "posterior_predictive": pp_info,
        "covariance": cov_info,
        "sealed_bundles": sealed,
        "disk": disk,
        "data_tree": data_info,
        "source_triple": source_info,
        "temp_traces": temp_info,
        "t022_data": t022_info,
        "active_experiments": active,
    }


def run_preflight(
    out_path: Path | None = None,
    *,
    write: bool = True,
    **overrides,
) -> dict:
    info = _verify_frozen_inputs(check_active=True, **overrides)
    origin_fit = info["confirmation"]["source_fits"][STOCK_ORIGIN]
    if int(origin_fit.get("seed", -1)) != STOCK_SOURCE_SEED:
        raise SystemExit(
            f"confirmation source seed for {STOCK_ORIGIN} "
            f"{origin_fit.get('seed')} != {STOCK_SOURCE_SEED}"
        )
    if origin_fit.get("fit_info_sha256") != FROZEN_SOURCE_DIGESTS[
        f"{FROZEN_SOURCE_STEM}.fit_info.json"
    ]:
        raise SystemExit(
            f"origin {STOCK_ORIGIN} fit_info sha256 {origin_fit.get('fit_info_sha256')} "
            "!= frozen source triple fit_info"
        )
    v1_evidence = _verify_v1_evidence()
    payload = {
        "schema": "vangja-seasonal-diagnostics-preflight-2.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "status": "ok",
        "design": info["design"],
        "v1_failure_evidence": v1_evidence,
        "protocol": {
            "n_initial": ADVI_INITIAL_N,
            "block_size": ADVI_BLOCK_SIZE,
            "max_blocks": ADVI_MAX_BLOCKS,
            "n_max": ADVI_MAX_N,
            "min_stop_n": ADVI_MIN_N,
            "settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
            "elbo_tail_window": ELBO_TAIL_WINDOW,
            "elbo_tail_rel_tol": ELBO_TAIL_REL_TOL,
            "results_root": _display_path(_default_results_root()),
        },
        "inputs": {
            "stocks_config": {
                "path": _display_path(CONFIG_PATH),
                "sha256": info["config_sha256"],
            },
            "confirmation_origins_csv": info["origins"],
            "confirmation": {
                "manifest_sha256": info["confirmation"]["manifest_sha256"],
                "cells_sha256": info["confirmation"]["cells_sha256"],
                "cells_rows": info["confirmation"]["cells_rows"],
                "source_fits_origin_2023_01_01": origin_fit,
                "sums": info["confirmation"]["sums"],
            },
            "section11": info["section11"],
            "section11_smart_home": info["section11_smart_home"],
            "mechanism": info["mechanism"],
            "map_multistart": info["map_multistart"],
            "posterior_predictive": info["posterior_predictive"],
            "covariance": info["covariance"],
            "sealed_bundles": info["sealed_bundles"],
            "data_tree": info["data_tree"],
            "source_triple": info["source_triple"],
            "temp_traces": info["temp_traces"],
            "t022_data": info["t022_data"],
            "uv_lock": {
                "path": "uv.lock",
                "sha256": _sha256(REPO_ROOT / "uv.lock"),
            },
        },
        "disk": info["disk"],
        "active_experiments": {
            "active": info["active_experiments"],
            "count": len(info["active_experiments"]),
        },
        "counts": {
            "planned_cells": PLANNED_CELLS,
            "stocks_cells": len(STOCKS_CONFIGS),
            "smart_home_cells": len(SMART_HOME_CONFIGS) * len(SMART_HOME_SPLITS),
            "source_triple_files": 3,
            "temp_trace_files": 6,
            "t022_data_files": 3,
            "confirmation_cells": 96,
            "section11_diagnostics_rows": 24,
            "section11_smart_home_rows": 3,
            "section11_smart_home_distinct_fits": 2,
            "mechanism_target_nuts_rows": 8,
            "map_multistart_start_rows": 480,
        },
    }
    if write:
        target = Path(out_path) if out_path is not None else (
            _default_artifact_dir() / "preflight.json"
        )
        _atomic_write_json(target, payload)
    return payload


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


def _fourier_components_from_model(model) -> list[dict]:
    components = []
    for leaf in model._get_leaf_components():
        if not hasattr(leaf, "period") or not hasattr(leaf, "series_order"):
            continue
        components.append(
            {
                "component": f"fs_{int(leaf.model_idx)}",
                "model_idx": int(leaf.model_idx),
                "period": float(leaf.period),
                "series_order": int(leaf.series_order),
                "pool_type": str(leaf.pool_type),
                "tune_method": leaf.tune_method,
                "loss_factor": float(getattr(leaf, "loss_factor_for_tune", 0.0) or 0.0),
            }
        )
    components.sort(key=lambda row: row["model_idx"])
    return components


def _confirmation_n_units(confirmation_dir: Path | None = None) -> dict[tuple[str, str, int], int]:
    directory = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    cells_path = directory / "cells.csv"
    if not cells_path.exists():
        raise SystemExit(f"Refusing to plan: missing confirmation cells.csv {cells_path}")
    out = {}
    for row in _read_csv_rows(cells_path):
        seed = int(float(row["seed"])) if row.get("seed") not in (None, "") else -1
        out[(row["config"], row["origin"], seed)] = int(float(row["n_units"]))
    return out


def _planned_components(cell: dict, n_units_map: dict) -> list[dict]:
    if cell["study"] == "stocks":
        cfg = stock_config.CONFIGS[cell["config"]]
        model = runner.build_target_model(cfg)
        n_groups = n_units_map.get(
            (cell["config"], cell["origin_or_split"], int(cell["target_seed"]))
        )
        if n_groups is None:
            raise SystemExit(
                f"Refusing to plan: confirmation cells.csv lacks n_units for "
                f"{cell['config']}/{cell['origin_or_split']}/seed{cell['target_seed']}"
            )
        # All available groups have >= MIN_TRAIN_OBS=50 trading-day rows in a
        # 91-calendar-day window (upper bound 91 < 365.25/2), so the yearly
        # period gate is active for all groups and the weekly 7 > 2*50 gate is 0.
        n_obs_for_yearly = int(stock_config.TARGET_WINDOW_DAYS)
        n_obs_for_weekly = int(stock_config.MIN_TRAIN_OBS)
    else:
        cfg = smart_config.CONFIGS[cell["config"]]
        model = smart_runner.build_target_model(cfg)
        n_groups = len(SMART_HOME_SERIES)
        n_obs_for_yearly = 91
        n_obs_for_weekly = 91
    model._assign_model_idx({})
    components = []
    for comp in _fourier_components_from_model(model):
        n_t = math.ceil(comp["period"])
        if comp["pool_type"] == "complete":
            lam_active = 1.0 / n_t if comp["period"] > 2 * n_obs_for_yearly else 0.0
            lam_min = lam_max = lam_active
            n_lam = n_groups if lam_active > 0 else 0
        else:
            n_obs_g = n_obs_for_yearly if comp["period"] > 100 else n_obs_for_weekly
            lam_active = 1.0 / n_t if comp["period"] > 2 * n_obs_g else 0.0
            lam_min = lam_max = lam_active
            n_lam = n_groups if lam_active > 0 else 0
        reasons = []
        if comp["tune_method"] is None:
            reasons.append("tune_method_none")
        if comp["loss_factor"] == 0.0:
            reasons.append("loss_factor_zero")
        if lam_max == 0.0:
            reasons.append("period_gate_lam_zero")
        comp.update(
            {
                "n_t": n_t,
                "lam_min": lam_min,
                "lam_max": lam_max,
                "n_groups": int(n_groups),
                "n_groups_lam_active": int(n_lam),
                "cap_active": len(reasons) == 0,
                "cap_inactive_reasons": reasons,
            }
        )
        components.append(comp)
    return components


def _build_cells(root: Path, n_units_map: dict | None = None) -> list[dict]:
    if n_units_map is None:
        n_units_map = _confirmation_n_units()
    cells = []
    cell_index = 0
    source_seed = int(runner.source_seed_for(STOCK_ORIGIN))
    for config_index, config in enumerate(STOCKS_CONFIGS):
        seed = int(STOCK_SEEDS[config_index])
        tag = cell_tag(config, STOCK_ORIGIN, seed)
        cell = {
            "cell_index": cell_index,
            "study": "stocks",
            "config": config,
            "origin_or_split": STOCK_ORIGIN,
            "origin": STOCK_ORIGIN,
            "split": "",
            "origin_index": STOCK_ORIGIN_INDEX,
            "config_index": config_index,
            "target_seed": seed,
            "source_seed": source_seed,
            "source_stem": FROZEN_SOURCE_STEM,
            "source_pkl_sha256": FROZEN_SOURCE_DIGESTS[f"{FROZEN_SOURCE_STEM}.pkl"],
            "source_json_sha256": FROZEN_SOURCE_DIGESTS[f"{FROZEN_SOURCE_STEM}.json"],
            "source_fit_info_sha256": FROZEN_SOURCE_DIGESTS[
                f"{FROZEN_SOURCE_STEM}.fit_info.json"
            ],
            "temp_stem": "",
            "temp_pkl_sha256": "",
            "temp_json_sha256": "",
            "tag": tag,
            "context": stock_config.CONTEXT_TICKER,
        }
        cell["components"] = _planned_components(cell, n_units_map)
        cells.append(cell)
        cell_index += 1
    splits = _smart_home_splits()
    split_by_label = {split["label"]: split for split in splits}
    for config in SMART_HOME_CONFIGS:
        for split_label in SMART_HOME_SPLITS:
            split = split_by_label[split_label]
            seed = SMART_HOME_SEED
            tag = cell_tag(config, split_label, seed)
            temp_stem = f"temp__{split_label}__seed{SMART_HOME_SOURCE_SEED}"
            cell = {
                "cell_index": cell_index,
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
                "source_stem": "",
                "source_pkl_sha256": "",
                "source_json_sha256": "",
                "source_fit_info_sha256": "",
                "temp_stem": temp_stem,
                "temp_pkl_sha256": FROZEN_TEMP_DIGESTS[f"{temp_stem}.pkl"],
                "temp_json_sha256": FROZEN_TEMP_DIGESTS[f"{temp_stem}.json"],
                "tag": tag,
                "context": smart_config.TEMP_CITY,
            }
            cell["components"] = _planned_components(cell, n_units_map)
            cells.append(cell)
            cell_index += 1
    if len(cells) != PLANNED_CELLS:
        raise SystemExit(
            f"Refusing to plan: enumerated {len(cells)} cells, expected {PLANNED_CELLS}"
        )
    tags = [cell["tag"] for cell in cells]
    if len(set(tags)) != len(tags):
        raise SystemExit("Refusing to plan: planned tags are not unique")
    # Disjointness against frozen committed tag sets.
    existing_tags: set[str] = set()
    conf_cells = CONFIRMATION_DIR / "cells.csv"
    if conf_cells.exists():
        existing_tags |= {
            f"{row['config']}__{row['origin']}__seed{int(float(row['seed']))}"
            for row in _read_csv_rows(conf_cells)
        }
    pp_index = POSTERIOR_PREDICTIVE_DIR / "index.csv"
    if pp_index.exists():
        existing_tags |= {row["tag"] for row in _read_csv_rows(pp_index)}
    rs_cells = FIXED_DIR / "repeated_seeds" / "cells.csv"
    if rs_cells.exists():
        for row in _read_csv_rows(rs_cells):
            existing_tags.add(
                f"{row['config']}__{row['origin']}__seed{row['seed']}"
            )
    collisions = sorted(set(tags) & existing_tags)
    if collisions:
        raise SystemExit(f"Refusing to plan: planned tags collide: {collisions}")
    return cells


def _plan_inputs() -> dict:
    origins = frozen_origins()
    confirmation = _verify_confirmation()
    section11 = _verify_section11()
    section11_sh = _verify_section11_smart_home()
    mechanism = _verify_mechanism()
    map_info = _verify_map_multistart()
    pp_info = _verify_posterior_predictive()
    cov_info = _verify_covariance_inputs()
    sealed = _sealed_bundles()
    return {
        "design": {
            "path": DESIGN_PATH_REL,
            "sha256": design_digest(),
            "sidecar_sha256": FROZEN_DESIGN_SIDECAR_SHA,
        },
        "stocks_config": {
            "path": _display_path(CONFIG_PATH),
            "sha256": _verify_frozen_config(),
        },
        "confirmation_origins_csv": origins,
        "confirmation": {
            "manifest_sha256": confirmation["manifest_sha256"],
            "cells_sha256": confirmation["cells_sha256"],
            "cells_rows": confirmation["cells_rows"],
        },
        "section11": section11,
        "section11_smart_home": section11_sh,
        "mechanism": mechanism,
        "map_multistart": map_info,
        "posterior_predictive": pp_info,
        "covariance": cov_info,
        "sealed_bundles": _sealed_record(sealed),
        "data_tree": {
            "files": FROZEN_DATA_FILES,
            "bytes": FROZEN_DATA_BYTES,
            "digest": FROZEN_DATA_DIGEST,
            "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
        },
        "source_triple": {
            "stem": FROZEN_SOURCE_STEM,
            "origin": STOCK_ORIGIN,
            "seed": STOCK_SOURCE_SEED,
            "files": dict(FROZEN_SOURCE_DIGESTS),
        },
        "temp_traces": {
            "files": dict(FROZEN_TEMP_DIGESTS),
        },
        "t022_data": {
            "files": FROZEN_T022_DATA_FILES,
            "bytes": FROZEN_T022_DATA_BYTES,
            "digest": FROZEN_T022_DATA_DIGEST,
            "file_digests": dict(FROZEN_T022_DATA_HASHES),
        },
        "uv_lock": {
            "path": "uv.lock",
            "sha256": _sha256(REPO_ROOT / "uv.lock"),
        },
    }


def build_plan() -> dict:
    design_sha = design_digest()
    config_sha = _verify_frozen_config()
    cells = _build_cells(Path(_default_results_root()))
    plan_cells = []
    for cell in cells:
        cap_active = [c for c in cell["components"] if c["cap_active"]]
        cap_inactive = [c for c in cell["components"] if not c["cap_active"]]
        plan_cells.append(
            {
                **cell,
                "cap_active_components": [c["component"] for c in cap_active],
                "cap_active_groups": int(
                    sum(c["n_groups_lam_active"] for c in cap_active)
                ),
                "cap_inactive_components": [c["component"] for c in cap_inactive],
                "cap_inactive_reasons": [
                    f"{c['component']}:{';'.join(c['cap_inactive_reasons'])}"
                    for c in cap_inactive
                ],
                "expected_outputs": {
                    "manifest": f"manifest_{cell['tag']}.json",
                    "diagnostics": f"diagnostics_{cell['tag']}.json",
                },
                "expected_n_draws": ADVI_SAMPLES,
                "expected_n_iterations": {
                    "initial_n": ADVI_INITIAL_N,
                    "block_size": ADVI_BLOCK_SIZE,
                    "max_blocks": ADVI_MAX_BLOCKS,
                    "n_max": ADVI_MAX_N,
                    "min_stop_n": ADVI_MIN_N,
                    "settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
                },
                "inference_method": EXPECTED_INFERENCE_METHOD,
                "inference_class": EXPECTED_INFERENCE_CLASS,
                "save_uncertainty": False,
            }
        )
    cap_active_rows = sum(
        1 for cell in cells for comp in cell["components"] if comp["cap_active"]
    )
    if cap_active_rows != EXPECTED_CAP_ACTIVE_ROWS:
        raise SystemExit(
            f"Refusing to plan: cap-active component rows {cap_active_rows} != "
            f"{EXPECTED_CAP_ACTIVE_ROWS}"
        )
    return {
        "schema": "vangja-seasonal-diagnostics-plan-2.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": "planned_not_run",
        "design_sha256": design_sha,
        "stocks_config_sha256": config_sha,
        "counts": {
            "cells": len(plan_cells),
            "stocks_cells": len(STOCKS_CONFIGS),
            "smart_home_cells": len(SMART_HOME_CONFIGS) * len(SMART_HOME_SPLITS),
            "boundary_rows": EXPECTED_BOUNDARY_ROWS,
            "cap_active_rows": EXPECTED_CAP_ACTIVE_ROWS,
            "cap_inactive_rows": EXPECTED_CAP_INACTIVE_ROWS,
            "elbo_summary_rows": PLANNED_CELLS,
            "elbo_trace_rows_min": EXPECTED_ELBO_TRACE_ROWS_MIN,
            "elbo_trace_rows_max": EXPECTED_ELBO_TRACE_ROWS_MAX,
            "map_gradient_rows": len(STOCKS_CONFIGS),
            "nuts_rows": 24 + 2 + 8,
        },
        "seed_policy": {
            "base_seed": int(common.BASE_SEED),
            "stocks_target_seed": (
                "runner.seed_for(0, config_index) = 42 + config_index in frozen "
                "CONFIRMATION_CONFIGS order: 42, 43, 44, 45"
            ),
            "stocks_source_seed": "runner.source_seed_for('2023-01-01') = 120042",
            "smart_home_target_seed": "FINALIST_SEEDS[0] = 42",
            "smart_home_source_seed": "BASE_SEED = 42 (frozen temperature trace)",
            "panel_separate_from_confirmation": True,
        },
        "settings": {
            "method": EXPECTED_INFERENCE_METHOD,
            "n_initial": ADVI_INITIAL_N,
            "block_size": ADVI_BLOCK_SIZE,
            "max_blocks": ADVI_MAX_BLOCKS,
            "n_max": ADVI_MAX_N,
            "min_stop_n": ADVI_MIN_N,
            "settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
            "samples": ADVI_SAMPLES,
            "cores": CORES,
            "save_uncertainty": False,
            "predict": False,
            "elbo_capture": "tested local wrappers on pymc.fit + ADVI.fit reading approx.hist and continuing ADVI.refine(2000) on the same optimizer state; no src edit",
            "elbo_checkpoint_grid": "sorted(set(range(0, n, 100)) | {n-1}) for recorded per-cell n_iterations",
            "elbo_checkpoint_stride": ELBO_CHECKPOINT_STRIDE,
            "elbo_tail_window": ELBO_TAIL_WINDOW,
            "elbo_tail_rel_tol": ELBO_TAIL_REL_TOL,
            "boundary_primary_tol": BOUNDARY_PRIMARY_TOL,
            "boundary_secondary_tols": list(BOUNDARY_SECONDARY_TOLS),
            "boundary_concentration_frac": BOUNDARY_CONCENTRATION_FRAC,
        },
        "cells": plan_cells,
        "inputs": _plan_inputs(),
        "expected_tables": list(BUNDLE_TABLES),
        "non_claims": list(NON_CLAIMS),
    }


def plan_manifest(plan: dict) -> dict:
    plan_sha = hashlib.sha256(_json_text(plan).encode("utf-8")).hexdigest()
    return {
        "schema": "vangja-seasonal-diagnostics-plan-manifest-2.0",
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
            "uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py "
            "--plan --plan-dir <dir>"
        ),
        "counts": plan["counts"],
        "expected_tables": plan["expected_tables"],
        "cells": [
            {
                "tag": c["tag"],
                "study": c["study"],
                "origin_or_split": c["origin_or_split"],
                "config": c["config"],
                "target_seed": c["target_seed"],
                "source_seed": c["source_seed"],
                "source_stem": c["source_stem"],
                "temp_stem": c["temp_stem"],
                "cap_active_components": c["cap_active_components"],
                "cap_active_groups": c["cap_active_groups"],
                "cap_inactive_components": c["cap_inactive_components"],
                "expected_outputs": c["expected_outputs"],
            }
            for c in plan["cells"]
        ],
        "inputs": plan["inputs"],
        "non_claims": plan["non_claims"],
        "does_not": [
            "fit any model or compute any diagnostic result",
            "read or fetch market/smart-home data",
            "select, rank or re-score a configuration",
            "write the frozen results trees or a sealed bundle",
        ],
    }


def write_plan(out_dir: Path | None = None) -> dict:
    plan = build_plan()
    manifest = plan_manifest(plan)
    directory = Path(out_dir) if out_dir is not None else (_default_artifact_dir() / "plan")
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
# ELBO capture and boundary-mass computation
# ---------------------------------------------------------------------------


def _elbo_checkpoint_record(prefix: np.ndarray, block: int) -> dict:
    """Evaluate the unchanged tail criterion on one block-endpoint prefix."""
    arr = np.asarray(prefix, dtype=float).ravel()
    finite = bool(arr.size > 0 and np.all(np.isfinite(arr)))
    prev = last = rel = None
    passed = False
    if finite and arr.size >= 2 * ELBO_TAIL_WINDOW:
        prev = float(np.mean(arr[-2 * ELBO_TAIL_WINDOW : -ELBO_TAIL_WINDOW]))
        last = float(np.mean(arr[-ELBO_TAIL_WINDOW:]))
        rel = abs(last - prev) / max(abs(last), 1e-12)
        passed = bool(rel <= ELBO_TAIL_REL_TOL)
    return {
        "block": int(block),
        "n": int(arr.size),
        "tail_prev_mean": prev,
        "tail_last_mean": last,
        "tail_rel_change": rel,
        "finite": finite,
        "passed": passed,
    }


def elbo_checkpoint_history(hist: np.ndarray) -> list[dict]:
    arr = np.asarray(hist, dtype=float).ravel()
    blocks = min(arr.size // ADVI_BLOCK_SIZE, ADVI_MAX_BLOCKS)
    return [
        _elbo_checkpoint_record(arr[: ADVI_BLOCK_SIZE * k], k)
        for k in range(1, blocks + 1)
    ]


@contextlib.contextmanager
def capture_elbo(target=None, advi_cls=None):
    """Capture ``approx.hist`` and extend ADVI to the pre-registered protocol.

    Two local wrappers are installed for the duration of one ``model.fit`` call
    and restored in ``finally`` even on exception:

    * ``target.fit`` (default ``pymc.fit``) forwards every argument/keyword to
      the original, returns the exact ``approx`` object, and records the
      received call (``n``, ``method``, ``random_seed``, ``progressbar``).
    * ``advi_cls.fit`` (default ``pymc.variational.inference.ADVI.fit``) calls
      the original ``fit`` with exactly the received arguments for the initial
      2000-iteration block, then continues the same ADVI instance/state with
      ``self.refine(2000, progressbar=False)`` until the unchanged tail
      criterion (window 200, rel <= 0.05) passes at two consecutive block
      endpoints or 30 blocks are reached.  It sets ``self.approx.hist`` to the
      full concatenated trace and returns the exact ``approx`` object.
    Tests pass small fake objects/classes.
    """
    if target is None:
        import pymc as pm

        target = pm
    if advi_cls is None:
        from pymc.variational import inference as pvi

        advi_cls = pvi.ADVI
    pm_original = target.fit
    advi_original = advi_cls.fit
    captured = {
        "hist": None,
        "blocks": None,
        "checkpoint_history": [],
        "settled": False,
        "first_settled_block": None,
        "calls": [],
        "advi_calls": 0,
        "refine_calls": 0,
        "advi_received_n": None,
        "advi_initial_progressbar": None,
    }

    def pm_wrapper(*args, **kwargs):
        approx = pm_original(*args, **kwargs)
        captured["calls"].append(
            {
                "n": int(args[0]) if args else kwargs.get("n"),
                "method": kwargs.get("method"),
                "random_seed": kwargs.get("random_seed"),
                "progressbar": kwargs.get("progressbar"),
            }
        )
        if captured["advi_calls"] == 0:
            hist = getattr(approx, "hist", None)
            captured["hist"] = (
                None if hist is None else np.asarray(hist, dtype=float).ravel()
            )
        return approx

    def advi_wrapper(self, *args, **kwargs):
        captured["advi_calls"] += 1
        n_received = int(args[0]) if args else int(kwargs.get("n", -1))
        captured["advi_received_n"] = n_received
        captured["advi_initial_progressbar"] = kwargs.get("progressbar")
        if n_received != ADVI_INITIAL_N:
            raise RuntimeError(
                f"ADVI.fit initial n {n_received} != pre-registered "
                f"ADVI_INITIAL_N {ADVI_INITIAL_N}"
            )
        approx = advi_original(self, *args, **kwargs)
        hist = np.asarray(self.hist, dtype=float).ravel()
        if len(hist) != ADVI_BLOCK_SIZE:
            raise RuntimeError(
                f"ADVI initial block length {len(hist)} != {ADVI_BLOCK_SIZE}"
            )
        blocks = 1
        records = [_elbo_checkpoint_record(hist, blocks)]
        prev_pass = bool(records[-1]["passed"])
        settled = False
        first_block = None
        while blocks < ADVI_MAX_BLOCKS and not settled:
            self.refine(ADVI_BLOCK_SIZE, progressbar=False)
            captured["refine_calls"] += 1
            blocks += 1
            hist = np.asarray(self.hist, dtype=float).ravel()
            if len(hist) != blocks * ADVI_BLOCK_SIZE:
                raise RuntimeError(
                    f"ADVI trace length {len(hist)} != "
                    f"{blocks * ADVI_BLOCK_SIZE} after refine block {blocks}"
                )
            rec = _elbo_checkpoint_record(hist, blocks)
            records.append(rec)
            passed = bool(rec["passed"])
            if prev_pass and passed:
                settled = True
                first_block = blocks
            prev_pass = passed
            if not rec["finite"]:
                break
        self.approx.hist = hist.copy()
        captured.update(
            {
                "hist": hist,
                "blocks": blocks,
                "checkpoint_history": records,
                "settled": settled,
                "first_settled_block": first_block if settled else None,
            }
        )
        return approx

    target.fit = pm_wrapper
    advi_cls.fit = advi_wrapper
    try:
        yield captured
    finally:
        target.fit = pm_original
        advi_cls.fit = advi_original


def _fit_with_elbo(model, data: pd.DataFrame, kwargs: dict) -> dict:
    if kwargs.get("n") != ADVI_INITIAL_N:
        raise RuntimeError(
            f"fit kwargs n {kwargs.get('n')!r} != pre-registered "
            f"ADVI_INITIAL_N {ADVI_INITIAL_N}"
        )
    with capture_elbo() as cap:
        model.fit(data, **kwargs)
    if cap.get("advi_calls") != 1:
        raise RuntimeError(
            f"ADVI.fit wrapper observed {cap.get('advi_calls')} calls; expected 1"
        )
    if not cap.get("calls"):
        raise RuntimeError("ELBO wrapper did not observe the pm.fit call")
    if len(cap["calls"]) != 1:
        raise RuntimeError(
            f"pm.fit wrapper observed {len(cap['calls'])} calls; expected 1"
        )
    call = cap["calls"][-1]
    if call.get("method") != EXPECTED_INFERENCE_METHOD:
        raise RuntimeError(
            f"pm.fit method {call.get('method')!r} != {EXPECTED_INFERENCE_METHOD!r}"
        )
    if call.get("n") != ADVI_INITIAL_N:
        raise RuntimeError(
            f"pm.fit n {call.get('n')!r} != {ADVI_INITIAL_N}"
        )
    if call.get("random_seed") != kwargs.get("random_seed"):
        raise RuntimeError(
            f"pm.fit random_seed {call.get('random_seed')!r} != "
            f"{kwargs.get('random_seed')!r}"
        )
    if call.get("progressbar") != kwargs.get("progressbar", False):
        raise RuntimeError(
            f"pm.fit progressbar {call.get('progressbar')!r} != "
            f"{kwargs.get('progressbar', False)!r}"
        )
    if cap.get("advi_initial_progressbar") != kwargs.get("progressbar", False):
        raise RuntimeError("ADVI.fit initial progressbar mismatch")
    hist = cap.get("hist")
    if hist is None:
        raise RuntimeError("pm.fit returned no approx.hist; ELBO trace unavailable")
    blocks = int(cap.get("blocks") or 0)
    if blocks < ADVI_SETTLE_CONSECUTIVE or blocks > ADVI_MAX_BLOCKS:
        raise RuntimeError(
            f"ADVI blocks {blocks} outside pre-registered "
            f"[{ADVI_SETTLE_CONSECUTIVE}, {ADVI_MAX_BLOCKS}]"
        )
    if len(hist) != blocks * ADVI_BLOCK_SIZE:
        raise RuntimeError(
            f"ELBO trace length {len(hist)} != {blocks * ADVI_BLOCK_SIZE}"
        )
    if not np.all(np.isfinite(hist)):
        raise RuntimeError("ELBO trace contains non-finite values")
    if int(cap.get("refine_calls") or 0) != blocks - 1:
        raise RuntimeError(
            f"ADVI refine calls {cap.get('refine_calls')} != blocks - 1 "
            f"{blocks - 1}"
        )
    summary = elbo_summary_from_hist(hist)
    if summary["n_blocks"] != blocks:
        raise RuntimeError(
            f"ELBO summary n_blocks {summary['n_blocks']} != {blocks}"
        )
    if bool(summary["settled_flag"]) != bool(cap.get("settled")):
        raise RuntimeError(
            f"ELBO settled_flag {summary['settled_flag']} != wrapper "
            f"{cap.get('settled')}"
        )
    history = cap.get("checkpoint_history") or []
    if len(history) != blocks or len(summary["settle_checkpoint_history"]) != blocks:
        raise RuntimeError(
            f"checkpoint history length {len(history)} != blocks {blocks}"
        )
    for left, right in zip(history, summary["settle_checkpoint_history"]):
        if (
            int(left["block"]) != int(right["block"])
            or int(left["n"]) != int(right["n"])
            or bool(left["passed"]) != bool(right["passed"])
            or bool(left["finite"]) != bool(right["finite"])
        ):
            raise RuntimeError(
                "wrapper checkpoint history disagrees with elbo_summary_from_hist "
                f"at block {right.get('block')}"
            )
    return {
        "hist": hist,
        "blocks": blocks,
        "checkpoint_history": history,
        "settled": bool(cap.get("settled")),
        "first_settled_block": cap.get("first_settled_block"),
        "summary": summary,
        "calls": cap["calls"],
        "call": call,
        "refine_calls": int(cap.get("refine_calls") or 0),
    }


def elbo_summary_from_hist(hist: np.ndarray) -> dict:
    arr = np.asarray(hist, dtype=float).ravel()
    n = len(arr)
    if n == 0:
        return {
            "n_iterations": 0,
            "n_blocks": 0,
            "block_size": ADVI_BLOCK_SIZE,
            "max_blocks": ADVI_MAX_BLOCKS,
            "settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
            "initial_elbo": None,
            "final_elbo": None,
            "min_elbo": None,
            "max_elbo": None,
            "monotonicity_fraction": None,
            "finite": False,
            "tail_window": ELBO_TAIL_WINDOW,
            "tail_prev_mean": None,
            "tail_last_mean": None,
            "tail_rel_change": None,
            "tail_rel_tol": ELBO_TAIL_REL_TOL,
            "converged_flag": False,
            "settled_flag": False,
            "first_settled_block": None,
            "first_settled_iteration": None,
            "settle_checkpoint_history": [],
            "elbo_flag": "length_mismatch",
        }
    finite = bool(np.all(np.isfinite(arr)))
    block_multiple = n % ADVI_BLOCK_SIZE == 0
    n_blocks = int(n // ADVI_BLOCK_SIZE)
    if not finite:
        elbo_flag = "nonfinite"
    elif not block_multiple or n < ADVI_MIN_N or n > ADVI_MAX_N:
        elbo_flag = "length_mismatch"
    else:
        elbo_flag = "ok"
    records = elbo_checkpoint_history(arr)
    first_stop_block = None
    for k in range(2, len(records) + 1):
        if records[k - 2]["passed"] and records[k - 1]["passed"]:
            first_stop_block = k
            break
    settled_flag = bool(
        first_stop_block is not None
        and block_multiple
        and n >= ADVI_MIN_N
        and n <= ADVI_MAX_N
        and first_stop_block == n_blocks
    )
    converged = bool(finite and elbo_flag == "ok" and settled_flag)
    monotonic = (
        float(np.mean(np.diff(arr) >= 0)) if n > 1 and finite else None
    )
    if n >= 2 * ELBO_TAIL_WINDOW and finite:
        prev = float(np.mean(arr[-2 * ELBO_TAIL_WINDOW : -ELBO_TAIL_WINDOW]))
        last = float(np.mean(arr[-ELBO_TAIL_WINDOW:]))
        rel = abs(last - prev) / max(abs(last), 1e-12)
    else:
        prev = last = rel = None
    return {
        "n_iterations": n,
        "n_blocks": n_blocks,
        "block_size": ADVI_BLOCK_SIZE,
        "max_blocks": ADVI_MAX_BLOCKS,
        "settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
        "initial_elbo": float(arr[0]) if finite else None,
        "final_elbo": float(arr[-1]) if finite else None,
        "min_elbo": float(np.min(arr)) if finite else None,
        "max_elbo": float(np.max(arr)) if finite else None,
        "monotonicity_fraction": monotonic,
        "finite": finite,
        "tail_window": ELBO_TAIL_WINDOW,
        "tail_prev_mean": prev,
        "tail_last_mean": last,
        "tail_rel_change": rel,
        "tail_rel_tol": ELBO_TAIL_REL_TOL,
        "converged_flag": converged,
        "settled_flag": settled_flag,
        "first_settled_block": first_stop_block if settled_flag else None,
        "first_settled_iteration": (
            first_stop_block * ADVI_BLOCK_SIZE
            if settled_flag and first_stop_block
            else None
        ),
        "settle_checkpoint_history": records,
        "elbo_flag": elbo_flag,
    }


def classify_margins(margins: np.ndarray, tolerance: float = BOUNDARY_PRIMARY_TOL) -> dict:
    """Pre-registered boundary-mass classification over a margin array."""
    m = np.asarray(margins, dtype=float).ravel()
    n = int(m.size)
    if n == 0:
        return {
            "n": 0,
            "frac_active": None,
            "frac_near_boundary": None,
            "frac_active_strict": None,
            "frac_inactive": None,
            "frac_inactive_strict": None,
            "frac_near_boundary_tol0p005": None,
            "frac_near_boundary_tol0p02": None,
        }
    finite = np.isfinite(m)
    if not np.all(finite):
        m = m[finite]
        if m.size == 0:
            return {
                "n": n,
                "frac_active": None,
                "frac_near_boundary": None,
                "frac_active_strict": None,
                "frac_inactive": None,
                "frac_inactive_strict": None,
                "frac_near_boundary_tol0p005": None,
                "frac_near_boundary_tol0p02": None,
            }
    return {
        "n": n,
        "frac_active": float(np.mean(m > 0.0)),
        "frac_near_boundary": float(np.mean(np.abs(m) <= tolerance)),
        "frac_active_strict": float(np.mean(m > tolerance)),
        "frac_inactive": float(np.mean(m < 0.0)),
        "frac_inactive_strict": float(np.mean(m < -tolerance)),
        "frac_near_boundary_tol0p005": float(
            np.mean(np.abs(m) <= BOUNDARY_SECONDARY_TOLS[0])
        ),
        "frac_near_boundary_tol0p02": float(
            np.mean(np.abs(m) <= BOUNDARY_SECONDARY_TOLS[1])
        ),
    }


def boundary_margin_stats(
    beta_draws: np.ndarray,
    beta_mean: np.ndarray,
    reg_x: np.ndarray,
) -> dict:
    """Exact pre-registered margin/potential computation.

    ``beta_draws`` is shape ``(n_draws, n_groups, n_beta)`` (a complete-pooling
    trace is promoted to one group); ``beta_mean`` shape ``(n_beta,)``;
    ``reg_x`` shape ``(n_t, n_beta)``.  Returns a JSON-python dict with
    ``margin_status``, pooled margin statistics and the ``margins`` array
    (caller handles per-draw potential with lam/loss).
    """
    beta_draws = np.asarray(beta_draws, dtype=float)
    if beta_draws.ndim == 2:
        beta_draws = beta_draws[:, None, :]
    beta_mean = np.asarray(beta_mean, dtype=float).ravel()
    reg_x = np.asarray(reg_x, dtype=float)
    n_draws, n_groups, _n_beta = beta_draws.shape
    gram = reg_x.T @ reg_x
    old = reg_x @ beta_mean
    e_old = float(old @ old)
    e_new = np.einsum("dgb,bc,dgc->dg", beta_draws, gram, beta_draws)
    if not np.isfinite(e_old) or e_old <= 0.0:
        return {
            "margin_status": "undefined_zero_E_old",
            "E_old": e_old if np.isfinite(e_old) else None,
            "E_new": e_new if np.all(np.isfinite(e_new)) else None,
            "margins": None,
            "n_draws": int(n_draws),
            "n_groups": int(n_groups),
        }
    margins = (e_new - e_old) / e_old
    if not np.all(np.isfinite(margins)):
        return {
            "margin_status": "nonfinite_margin",
            "E_old": e_old,
            "E_new": e_new,
            "margins": None,
            "n_draws": int(n_draws),
            "n_groups": int(n_groups),
        }
    return {
        "margin_status": "ok",
        "E_old": e_old,
        "E_new": e_new,
        "margins": margins,
        "n_draws": int(n_draws),
        "n_groups": int(n_groups),
    }


def _summarize_margins(
    margins: np.ndarray | None,
    *,
    n_groups: int,
    n_draws: int,
    e_old: float | None,
    e_new: np.ndarray | None,
    lam: np.ndarray,
    loss_factor: float,
) -> dict:
    lam_arr = np.asarray(lam, dtype=float)
    if lam_arr.ndim == 0:
        lam_arr = np.full(n_groups, float(lam_arr))
    if e_new is not None and e_old is not None:
        potential = loss_factor * lam_arr[None, :] * np.minimum(
            0.0, e_old - e_new
        )
        potential_total = potential.sum(axis=1)
        p_mean = float(np.mean(potential_total))
        p_min = float(np.min(potential_total))
        p_max = float(np.max(potential_total))
    else:
        p_mean = p_min = p_max = 0.0
    if margins is None:
        return {
            "margin_status": "unavailable",
            "n_group_draw_pairs": 0,
            "frac_active": None,
            "frac_near_boundary": None,
            "frac_near_boundary_tol0p005": None,
            "frac_near_boundary_tol0p02": None,
            "frac_active_strict": None,
            "frac_inactive": None,
            "frac_inactive_strict": None,
            "margin_mean": None,
            "margin_min": None,
            "margin_q01": None,
            "margin_q05": None,
            "margin_q50": None,
            "margin_q95": None,
            "margin_q99": None,
            "margin_max": None,
            "n_groups_any_active": 0,
            "n_groups_any_near_boundary": 0,
            "potential_total_mean": p_mean,
            "potential_total_min": p_min,
            "potential_total_max": p_max,
        }
    cats = classify_margins(margins)
    q = np.quantile(
        margins, [0.01, 0.05, 0.5, 0.95, 0.99]
    )
    return {
        "margin_status": "ok",
        "n_group_draw_pairs": int(margins.size),
        "frac_active": cats["frac_active"],
        "frac_near_boundary": cats["frac_near_boundary"],
        "frac_near_boundary_tol0p005": cats["frac_near_boundary_tol0p005"],
        "frac_near_boundary_tol0p02": cats["frac_near_boundary_tol0p02"],
        "frac_active_strict": cats["frac_active_strict"],
        "frac_inactive": cats["frac_inactive"],
        "frac_inactive_strict": cats["frac_inactive_strict"],
        "margin_mean": float(np.mean(margins)),
        "margin_min": float(np.min(margins)),
        "margin_q01": float(q[0]),
        "margin_q05": float(q[1]),
        "margin_q50": float(q[2]),
        "margin_q95": float(q[3]),
        "margin_q99": float(q[4]),
        "margin_max": float(np.max(margins)),
        "n_groups_any_active": int(np.sum(np.any(margins > 0.0, axis=0))),
        "n_groups_any_near_boundary": int(
            np.sum(np.any(np.abs(margins) <= BOUNDARY_PRIMARY_TOL, axis=0))
        ),
        "potential_total_mean": p_mean,
        "potential_total_min": p_min,
        "potential_total_max": p_max,
    }


def _component_boundary_rows(
    cell: dict,
    model,
    train_df: pd.DataFrame,
    source_trace,
) -> list[dict]:
    rows = []
    # Re-derive leaf metadata/group assignment from the already-fitted model.
    leaves = [
        leaf
        for leaf in model._get_leaf_components()
        if hasattr(leaf, "period") and hasattr(leaf, "series_order")
    ]
    leaves.sort(key=lambda leaf: int(leaf.model_idx))
    for leaf in leaves:
        comp_idx = int(leaf.model_idx)
        period = float(leaf.period)
        n_t = math.ceil(period)
        pool_type = str(leaf.pool_type)
        tune_method = leaf.tune_method
        loss_factor = float(getattr(leaf, "loss_factor_for_tune", 0.0) or 0.0)
        n_groups = int(leaf.n_groups)
        group_codes = np.asarray(leaf.group)
        if pool_type == "complete":
            n_obs_min = int(train_df.groupby("series").size().min())
            lam_value = 1.0 / n_t if period > 2 * n_obs_min else 0.0
            lam = np.full(n_groups, lam_value, dtype=float)
            n_obs_g = np.array([n_obs_min], dtype=float)
        else:
            n_obs_g = np.array(
                [
                    int(np.sum(group_codes == code))
                    for code in range(n_groups)
                ],
                dtype=float,
            )
            lam = np.array(
                [
                    1.0 / n_t if period > 2 * n_obs_g[code] else 0.0
                    for code in range(n_groups)
                ],
                dtype=float,
            )
        reasons = []
        if tune_method is None:
            reasons.append("tune_method_none")
        if loss_factor == 0.0:
            reasons.append("loss_factor_zero")
        if float(np.max(lam)) == 0.0:
            reasons.append("period_gate_lam_zero")
        cap_active = len(reasons) == 0
        n_lam_active = int(np.sum(lam > 0.0))

        reg_ds = pd.DataFrame(
            {
                "ds": pd.date_range(
                    "2000-01-01", periods=n_t, freq="D"
                )
            }
        )
        reg_x = np.asarray(leaf._fourier_series(reg_ds), dtype=float)

        if tune_method is None:
            margin_status = "not_applicable_no_transfer"
            summary = _summarize_margins(
                None,
                n_groups=n_groups,
                n_draws=0,
                e_old=None,
                e_new=None,
                lam=lam,
                loss_factor=loss_factor,
            )
            summary["margin_status"] = margin_status
            n_draws = 0
        else:
            source_var = f"fs_{comp_idx} - beta"
            if source_trace is None or source_var not in source_trace.posterior:
                raise RuntimeError(
                    f"source trace lacks {source_var} for cell {cell['tag']}"
                )
            beta_mean = (
                source_trace.posterior[source_var]
                .to_numpy()
                .mean(axis=(1, 0))
            )
            beta_mean = np.asarray(beta_mean, dtype=float).ravel()
            target_var = f"fs_{comp_idx} - beta"
            if target_var not in model.trace.posterior:
                raise RuntimeError(
                    f"target trace lacks {target_var} for cell {cell['tag']}"
                )
            raw = np.asarray(
                model.trace.posterior[target_var].to_numpy(), dtype=float
            )
            # Drop chain dimension by flattening chain*draw (ADVI chain=1).
            if raw.ndim == 4:
                n_draws = int(raw.shape[0] * raw.shape[1])
                draws = raw.reshape(n_draws, raw.shape[2], raw.shape[3])
            elif raw.ndim == 3:
                n_draws = int(raw.shape[0] * raw.shape[1])
                draws = raw.reshape(n_draws, 1, raw.shape[2])
            elif raw.ndim == 2:
                n_draws = int(raw.shape[0])
                draws = raw.reshape(n_draws, 1, raw.shape[1])
            else:
                raise RuntimeError(
                    f"unexpected target beta shape {raw.shape} for {target_var}"
                )
            if draws.shape[1] != n_groups:
                raise RuntimeError(
                    f"{target_var} group dim {draws.shape[1]} != model n_groups "
                    f"{n_groups}"
                )
            stats = boundary_margin_stats(draws, beta_mean, reg_x)
            summary = _summarize_margins(
                stats["margins"],
                n_groups=n_groups,
                n_draws=n_draws,
                e_old=stats["E_old"],
                e_new=stats["E_new"],
                lam=lam,
                loss_factor=loss_factor,
            )
            summary["margin_status"] = stats["margin_status"]
            n_draws = int(n_draws)
        row = {
            "study": cell["study"],
            "origin_or_split": cell["origin_or_split"],
            "config": cell["config"],
            "target_seed": int(cell["target_seed"]),
            "tag": cell["tag"],
            "component": f"fs_{comp_idx}",
            "model_idx": comp_idx,
            "period": period,
            "series_order": int(leaf.series_order),
            "pool_type": pool_type,
            "tune_method": tune_method,
            "loss_factor": loss_factor,
            "n_t": n_t,
            "lam_min": float(np.min(lam)) if lam.size else 0.0,
            "lam_max": float(np.max(lam)) if lam.size else 0.0,
            "n_groups": n_groups,
            "n_groups_lam_active": n_lam_active,
            "n_draws": int(n_draws),
            "cap_active": bool(cap_active),
            "cap_status": "active" if cap_active else "structurally_inactive",
            "cap_inactive_reason": ";".join(reasons),
            **summary,
        }
        rows.append(row)
    return rows


def _load_smart_home_split(split: dict, t022_data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = Path(t022_data_dir) if t022_data_dir is not None else T022_DATA_DIR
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


@contextlib.contextmanager
def offline_loader_guard():
    """Force the cache-only stock loader path (no yfinance network call)."""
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


def _fit_cell(cell: dict, root: Path, design_sha: str) -> dict:
    root = Path(root)
    tag = cell["tag"]
    paths = cell_paths(root, tag)
    seed = int(cell["target_seed"])
    if cell["study"] == "stocks":
        cfg = stock_config.CONFIGS[cell["config"]]
        origin = cell["origin_or_split"]
        universe = runner.get_universe_for_origin(origin, require_frozen=True)
        with offline_loader_guard() as yf:
            if not getattr(yf.download, "_vangja_offline_stub", False):
                raise SystemExit("Refusing to run: offline loader guard was not active")
            smp_train, _smp_test, stocks_train, _stocks_test, availability = (
                runner.load_origin_data(
                    origin,
                    universe,
                    negative_control=cfg.negative_control,
                    max_stocks=None,
                    seed=seed,
                    horizon_days=None,
                )
            )
        stocks_train, _stocks_test = runner.rescale_dataset(
            smp_train, stocks_train, _stocks_test
        )
        source_model = runner.load_or_fit_source(
            smp_train,
            origin=origin,
            method="nuts",
            seed=int(cell["source_seed"]),
            cache_dir=root / "source_cache",
            progressbar=False,
        )
        model = runner.build_target_model(cfg)
        kwargs = {
            "scaler": "maxabs",
            "method": EXPECTED_INFERENCE_METHOD,
            "scale_mode": "complete",
            "sigma_pool_type": "individual",
            "t_scale_params": source_model.t_scale_params,
            "random_seed": seed,
            "progressbar": False,
            "n": ADVI_INITIAL_N,
            "samples": ADVI_SAMPLES,
        }
        if cfg.tune_method is not None:
            kwargs["idata"] = source_model.trace
        if cfg.include_context_group:
            kwargs["include_source_in_target"] = True
            kwargs["source_data"] = smp_train
        train_df = stocks_train
        source_trace = source_model.trace
        source_fit_info = getattr(source_model, "fit_info", {})
        extra = {
            "availability": availability,
            "source_method": "nuts",
            "source_fit_info": source_fit_info,
            "context": stock_config.CONTEXT_TICKER,
        }
    else:
        cfg = smart_config.CONFIGS[cell["config"]]
        split = {
            "label": cell["origin_or_split"],
            "train_start": cell["train_start"],
            "train_end": cell["train_end"],
            "horizon": int(cell["horizon"]),
        }
        train, _test, temp_train = _load_smart_home_split(split)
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
            "method": EXPECTED_INFERENCE_METHOD,
            "scale_mode": "individual",
            "sigma_pool_type": "individual",
            "t_scale_params": temp_model.t_scale_params,
            "random_seed": seed,
            "progressbar": False,
            "n": ADVI_INITIAL_N,
            "samples": ADVI_SAMPLES,
        }
        if cfg.tune_method is not None:
            kwargs["idata"] = temp_model.trace
        if cfg.include_context_group:
            kwargs["include_source_in_target"] = True
            kwargs["source_data"] = temp_train
        train_df = train
        source_trace = temp_model.trace
        source_fit_info = getattr(temp_model, "fit_info", {})
        extra = {
            "split": split,
            "temp_context_end": temp_train["ds"].max().strftime("%Y-%m-%d"),
            "horizon": int(split["horizon"]),
            "source_fit_info": source_fit_info,
            "context": smart_config.TEMP_CITY,
        }

    captured = _fit_with_elbo(model, train_df, kwargs)
    hist = captured["hist"]
    elbo_summary = elbo_summary_from_hist(hist)
    boundary_rows = _component_boundary_rows(cell, model, train_df, source_trace)
    # Verify the boundary rows match the pre-registered component designation.
    expected_components = [
        c["component"] for c in cell["components"]
    ]
    actual_components = [row["component"] for row in boundary_rows]
    if actual_components != expected_components:
        raise RuntimeError(
            f"cell {tag}: fitted components {actual_components} != planned "
            f"{expected_components}"
        )
    for row, planned in zip(boundary_rows, cell["components"]):
        if bool(row["cap_active"]) != bool(planned["cap_active"]):
            raise RuntimeError(
                f"cell {tag} component {row['component']}: cap_active "
                f"{row['cap_active']} != planned {planned['cap_active']}"
            )
    diagnostics = {
        "schema": "vangja-seasonal-diagnostics-cell-2.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "design_sha256": design_sha,
        "fit_run_commit": _commit_sha_or_unknown(),
        "study": cell["study"],
        "origin_or_split": cell["origin_or_split"],
        "config": cell["config"],
        "target_seed": seed,
        "source_seed": int(cell["source_seed"]),
        "tag": tag,
        "source_stem": cell["source_stem"],
        "temp_stem": cell["temp_stem"],
        "source_pkl_sha256": cell["source_pkl_sha256"] or None,
        "source_json_sha256": cell["source_json_sha256"] or None,
        "source_fit_info_sha256": cell["source_fit_info_sha256"] or None,
        "temp_pkl_sha256": cell["temp_pkl_sha256"] or None,
        "temp_json_sha256": cell["temp_json_sha256"] or None,
        "inference_method": EXPECTED_INFERENCE_METHOD,
        "inference_class": EXPECTED_INFERENCE_CLASS,
        "settings": {
            "method": EXPECTED_INFERENCE_METHOD,
            "n_initial": ADVI_INITIAL_N,
            "block_size": ADVI_BLOCK_SIZE,
            "max_blocks": ADVI_MAX_BLOCKS,
            "n_max": ADVI_MAX_N,
            "settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
            "samples": ADVI_SAMPLES,
            "cores": CORES,
            "save_uncertainty": False,
            "predict": False,
            **kwargs_without_objects(kwargs),
        },
        "elbo": [float(v) for v in hist],
        "elbo_summary": elbo_summary,
        "n_iterations": len(hist),
        "n_blocks": captured["blocks"],
        "elbo_fit_call": {
            **captured["call"],
            "n_initial": ADVI_INITIAL_N,
            "block_size": ADVI_BLOCK_SIZE,
            "max_blocks": ADVI_MAX_BLOCKS,
            "n_max": ADVI_MAX_N,
            "settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
            "refine_calls": captured["refine_calls"],
            "n_blocks": captured["blocks"],
            "settled": captured["settled"],
            "first_settled_block": captured["first_settled_block"],
            "checkpoint_history": captured["checkpoint_history"],
        },
        "boundary": boundary_rows,
        "environment": common.environment_info(),
        "fit_info": getattr(model, "fit_info", {}),
        "non_claims": list(NON_CLAIMS),
        **{k: v for k, v in extra.items() if k != "source_fit_info"},
    }
    _atomic_write_json(paths["diagnostics"], diagnostics)
    diagnostics_sha = _sha256(paths["diagnostics"])
    manifest = {
        "schema": "vangja-seasonal-diagnostics-manifest-2.0",
        "artifact_schema": "vangja-fixed-case-studies-1.1",
        "task_id": TASK_ID,
        "stage": STAGE,
        "design_sha256": design_sha,
        "commit": _commit_sha_or_unknown(),
        "study": cell["study"],
        "origin": cell["origin_or_split"],
        "config": cell["config"],
        "seed": seed,
        "tag": tag,
        "source_seed": int(cell["source_seed"]),
        "inference_method": EXPECTED_INFERENCE_METHOD,
        "inference_class": EXPECTED_INFERENCE_CLASS,
        "save_uncertainty": False,
        "predict_called": False,
        "n_draws": ADVI_SAMPLES,
        "n_iterations": len(hist),
        "n_blocks": captured["blocks"],
        "elbo_summary": elbo_summary,
        "cap_active_components": [
            row["component"] for row in boundary_rows if row["cap_active"]
        ],
        "cap_inactive_components": [
            row["component"] for row in boundary_rows if not row["cap_active"]
        ],
        "boundary_rows": len(boundary_rows),
        "diagnostics_path": paths["diagnostics"].name,
        "diagnostics_sha256": diagnostics_sha,
        "source_stem": cell["source_stem"],
        "temp_stem": cell["temp_stem"],
        "extra": extra,
        "environment": common.environment_info(),
        "fit_info": getattr(model, "fit_info", {}),
        "files": {
            "diagnostics": paths["diagnostics"].name,
        },
        "non_claims": list(NON_CLAIMS),
    }
    _atomic_write_json(paths["manifest"], manifest)
    return manifest


def kwargs_without_objects(kwargs: dict) -> dict:
    out = {}
    for key, value in kwargs.items():
        if key in ("idata", "t_scale_params", "source_data"):
            out[key] = key if key != "idata" else "frozen_source_trace"
        else:
            out[key] = value
    return out


def cell_paths(root: Path, tag: str) -> dict[str, Path]:
    root = Path(root)
    return {
        "manifest": root / f"manifest_{tag}.json",
        "diagnostics": root / f"diagnostics_{tag}.json",
    }


def _validate_manifest_identity(manifest: dict, cell: dict) -> None:
    expected = {
        "study": cell["study"],
        "stage": STAGE,
        "origin": cell["origin_or_split"],
        "config": cell["config"],
        "seed": int(cell["target_seed"]),
        "tag": cell["tag"],
    }
    errors = [
        f"{key}={manifest.get(key)!r} != {value!r}"
        for key, value in expected.items()
        if manifest.get(key) != value
    ]
    if errors:
        raise SystemExit(
            f"Manifest validation failed for {cell['tag']}: " + "; ".join(errors)
        )


def _validate_cell(root: Path, cell: dict) -> dict:
    paths = cell_paths(root, cell["tag"])
    if not paths["manifest"].exists() or not paths["diagnostics"].exists():
        raise SystemExit(f"cell {cell['tag']}: missing manifest or diagnostics")
    manifest = common.load_json(paths["manifest"])
    _validate_manifest_identity(manifest, cell)
    diag_path = paths["diagnostics"]
    if _sha256(diag_path) != manifest.get("diagnostics_sha256"):
        raise SystemExit(
            f"cell {cell['tag']}: diagnostics sha256 mismatch against manifest"
        )
    diagnostics = common.load_json(diag_path)
    for key in ("study", "origin_or_split", "config", "target_seed", "tag"):
        if str(diagnostics.get(key)) != str(cell.get(key)):
            raise SystemExit(
                f"cell {cell['tag']}: diagnostics {key} mismatch "
                f"{diagnostics.get(key)!r} != {cell.get(key)!r}"
            )
    if diagnostics.get("stage") != STAGE:
        raise SystemExit(f"cell {cell['tag']}: diagnostics stage != {STAGE}")
    if diagnostics.get("schema") != "vangja-seasonal-diagnostics-cell-2.0":
        raise SystemExit(
            f"cell {cell['tag']}: diagnostics schema "
            f"{diagnostics.get('schema')!r} != v2 cell schema"
        )
    if manifest.get("design_sha256") != FROZEN_DESIGN_SHA:
        raise SystemExit(
            f"cell {cell['tag']}: manifest design sha "
            f"{manifest.get('design_sha256')!r} != {FROZEN_DESIGN_SHA}"
        )
    if diagnostics.get("design_sha256") != manifest.get("design_sha256"):
        raise SystemExit(f"cell {cell['tag']}: design sha mismatch")
    elbo = diagnostics.get("elbo")
    if not isinstance(elbo, list):
        raise SystemExit(f"cell {cell['tag']}: ELBO trace missing")
    if len(elbo) != manifest.get("n_iterations") or len(elbo) != diagnostics.get("n_iterations"):
        raise SystemExit(
            f"cell {cell['tag']}: ELBO trace length {len(elbo)} != recorded "
            f"n_iterations manifest={manifest.get('n_iterations')!r} "
            f"diagnostics={diagnostics.get('n_iterations')!r}"
        )
    if not np.all(np.isfinite(np.asarray(elbo, dtype=float))):
        raise SystemExit(f"cell {cell['tag']}: ELBO trace non-finite")
    summary = elbo_summary_from_hist(np.asarray(elbo, dtype=float))
    if summary["elbo_flag"] != "ok":
        raise SystemExit(
            f"cell {cell['tag']}: ELBO summary flag {summary['elbo_flag']!r} != ok "
            f"(n_iterations={summary['n_iterations']})"
        )
    for label, stored in (
        ("manifest", manifest.get("elbo_summary")),
        ("diagnostics", diagnostics.get("elbo_summary")),
    ):
        if stored != summary:
            raise SystemExit(
                f"cell {cell['tag']}: {label} elbo_summary != recomputed summary"
            )
    if int(manifest.get("n_blocks", -1)) != int(summary["n_blocks"]):
        raise SystemExit(
            f"cell {cell['tag']}: manifest n_blocks {manifest.get('n_blocks')!r} "
            f"!= {summary['n_blocks']}"
        )
    if int(diagnostics.get("n_blocks", -1)) != int(summary["n_blocks"]):
        raise SystemExit(
            f"cell {cell['tag']}: diagnostics n_blocks "
            f"{diagnostics.get('n_blocks')!r} != {summary['n_blocks']}"
        )
    boundary = diagnostics.get("boundary")
    if not isinstance(boundary, list) or len(boundary) != 2:
        raise SystemExit(
            f"cell {cell['tag']}: boundary rows "
            f"{len(boundary) if isinstance(boundary, list) else None} != 2"
        )
    for row in boundary:
        if row.get("margin_status") in (None, ""):
            raise SystemExit(
                f"cell {cell['tag']} component {row.get('component')}: "
                "margin_status missing"
            )
    return {
        "manifest": manifest,
        "diagnostics": diagnostics,
        "manifest_path": paths["manifest"],
        "diagnostics_path": diag_path,
    }


def cell_complete(root: Path, cell: dict) -> bool:
    paths = cell_paths(root, cell["tag"])
    if not paths["manifest"].exists() or not paths["diagnostics"].exists():
        return False
    try:
        _validate_cell(root, cell)
        return True
    except (Exception, SystemExit):  # noqa: BLE001 - invalid checkpoint = incomplete
        return False


# ---------------------------------------------------------------------------
# Run / resume
# ---------------------------------------------------------------------------


_STOP_REQUESTED = {"value": False}


def _on_sigusr1(signum, frame):  # pragma: no cover - smoke/requeue path
    _STOP_REQUESTED["value"] = True


def _refuse_frozen_results_root(root: Path) -> None:
    resolved = Path(root).resolve()
    forbidden = [
        (CONFIRMATION_DIR).resolve(),
        (POSTERIOR_PREDICTIVE_DIR).resolve(),
        (FIXED_DIR / "section11").resolve(),
        (FIXED_DIR / "section11_smart_home").resolve(),
        (FIXED_DIR / "map_multistart").resolve(),
        (FIXED_DIR / "repeated_seeds").resolve(),
        (FIXED_DIR / "covariance_evaluation").resolve(),
        (FIXED_DIR / "four_arm").resolve(),
        (FIXED_DIR / "negative_transfer").resolve(),
    ]
    for path in forbidden:
        if resolved == path or path in resolved.parents:
            raise SystemExit(
                f"Refusing to write frozen results/bundle tree {resolved}"
            )


def run(
    results_root: Path | None = None,
    *,
    tags: list[str] | None = None,
    max_new_cells: int | None = None,
    progress_file: Path | None = None,
    progressbar: bool = False,
    source_cache_src: Path | None = None,
    temp_cache_src: Path | None = None,
    t022_data_dir: Path | None = None,
) -> int:
    root = Path(results_root) if results_root is not None else _default_results_root()
    _refuse_frozen_results_root(root)
    root.mkdir(parents=True, exist_ok=True)
    design_sha = design_digest()
    # Verify frozen inputs before the first fit; do not check active here
    # (the queued job is itself the active experiment).
    _verify_frozen_inputs(
        check_sealed=True,
        check_data=True,
        check_source=True,
        check_temp=True,
        check_t022=True,
        check_disk=False,
        check_active=False,
    )
    plan = build_plan()
    _prepare_caches(
        root, source_src=source_cache_src, temp_src=temp_cache_src
    )
    pre = _input_snapshots(root)
    _atomic_write_json(root / "input_snapshots_pre.json", pre)
    run_context = {
        "argv": list(sys.argv),
        "thread_env": _thread_env(),
        "commit_sha": _commit_sha_or_unknown(),
        "started_stage": STAGE,
        "design_sha256": design_sha,
        "results_root": str(root),
        "selected_tags": list(tags) if tags else None,
        "expected_cells": None,
        "command": (
            "cd <worktree> && uv run python "
            "fixed_case_studies/stocks/14_seasonal_diagnostics.py --run --resume"
        ),
        "env": _thread_env(),
    }
    cells = list(plan["cells"])
    if tags:
        wanted = set(tags)
        unknown = sorted(wanted - {c["tag"] for c in plan["cells"]})
        if unknown:
            raise SystemExit(f"Refusing to run: unknown cell tag(s): {unknown}")
        cells = [c for c in cells if c["tag"] in wanted]
    expected_cells = len(cells)
    run_context["expected_cells"] = expected_cells
    _atomic_write_json(root / "run_context.json", run_context)
    if progress_file is not None:
        os.environ["VANGJA_PROGRESS_FILE"] = str(progress_file)
        os.environ["VANGJA_PROGRESS_TOTAL"] = str(expected_cells)
        common.progress_start(STAGE, expected_cells)
    completed_before = sum(1 for c in cells if cell_complete(root, c))
    print(
        f"[seasonal_diagnostics] run dir {root} | {expected_cells} cells selected "
        f"| {completed_before} already complete",
        flush=True,
    )
    new_cells = 0
    failed = 0
    _STOP_REQUESTED["value"] = False
    try:
        signal.signal(signal.SIGUSR1, _on_sigusr1)
    except ValueError:
        pass
    for cell in cells:
        tag = cell["tag"]
        if cell_complete(root, cell):
            common.progress_tick(tag, cached=True)
            continue
        paths = cell_paths(root, tag)
        if paths["manifest"].exists() or paths["diagnostics"].exists():
            raise SystemExit(
                "Refusing to run: partial checkpoint artifacts for "
                f"{cell['config']} / {cell['origin_or_split']} / seed "
                f"{cell['target_seed']} ({tag}); remove the incomplete checkpoint "
                "explicitly before resuming"
            )
        if max_new_cells is not None and new_cells >= max_new_cells:
            break
        _verify_caches_ready(root)
        started = time.time()
        try:
            _fit_cell(cell, root, design_sha)
        except Exception as err:  # noqa: BLE001 - recorded, never hidden
            failed += 1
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
            common.progress_tick(tag, last_error=type(err).__name__)
            print(
                f"[seasonal_diagnostics] FAILED {cell['study']} / {cell['config']} / "
                f"{cell['origin_or_split']} / seed {cell['target_seed']}: "
                f"{type(err).__name__}: {err}",
                flush=True,
            )
        else:
            if not cell_complete(root, cell):
                raise SystemExit(
                    f"Refusing to run: artifacts incomplete after fit for {tag}"
                )
            common.progress_tick(tag)
            new_cells += 1
            print(
                f"[seasonal_diagnostics] {cell['study']} / {cell['config']} / "
                f"{cell['origin_or_split']} / seed {cell['target_seed']} :: "
                f"{time.time() - started:.1f}s",
                flush=True,
            )
        finally:
            common.release_fit_memory()
        if _STOP_REQUESTED["value"]:
            _verify_inputs_unchanged(root, pre)
            common.progress_finish("interrupted", exit_code=99)
            print("[seasonal_diagnostics] interrupted after a checkpointed cell", flush=True)
            return 99
    _verify_inputs_unchanged(root, pre)
    if max_new_cells is not None and new_cells >= max_new_cells:
        common.progress_finish("finished", stopped_after_max_new_cells=True)
        print(
            f"[seasonal_diagnostics] stopped after {new_cells} new cell(s) "
            "(--max-new-cells); checkpointed cells are reused by --resume",
            flush=True,
        )
        return 0
    missing = [cell["tag"] for cell in cells if not cell_complete(root, cell)]
    if missing:
        common.progress_finish("failed", missing=len(missing))
        print(
            f"[seasonal_diagnostics] {len(missing)} cell(s) not complete:", flush=True
        )
        for item in missing[:20]:
            print(f"  - {item}", flush=True)
        return 1
    common.progress_finish("finished")
    print(
        f"[seasonal_diagnostics] all {expected_cells} selected cells complete "
        f"({new_cells} fit in this invocation, {failed} failed, "
        f"{expected_cells - new_cells} cached/skipped)",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Summary builders (pure helpers used by collect and tests)
# ---------------------------------------------------------------------------


def _quantile_fields(prefix: str, values: list[float]) -> dict:
    vals = [float(v) for v in values if np.isfinite(float(v))]
    out = {f"{prefix}_n": len(vals)}
    if not vals:
        for suffix in ("min", "q25", "q50", "q75", "max"):
            out[f"{prefix}_{suffix}"] = None
        return out
    arr = np.asarray(vals, dtype=float)
    q = np.quantile(arr, [0.0, 0.25, 0.5, 0.75, 1.0])
    out[f"{prefix}_min"] = float(q[0])
    out[f"{prefix}_q25"] = float(q[1])
    out[f"{prefix}_q50"] = float(q[2])
    out[f"{prefix}_q75"] = float(q[3])
    out[f"{prefix}_max"] = float(q[4])
    return out


def build_map_gradient_summary_rows(
    start_rows: list[dict],
    *,
    source_table: str = "fixed_case_studies/map_multistart/start_diagnostics.csv",
    source_table_sha256: str = FROZEN_MAP_DIAG_SHA,
    source_manifest_sha256: str = FROZEN_MAP_MANIFEST_SHA,
) -> list[dict]:
    rows = []
    cap_active_configs = {
        cell["config"]
        for cell in _build_cells(Path(_default_results_root()))
        if cell["study"] == "stocks"
        and any(c["cap_active"] for c in cell["components"])
    }
    for config_index, config in enumerate(STOCKS_CONFIGS):
        subset = [row for row in start_rows if row.get("config") == config]
        if not subset:
            raise SystemExit(f"MAP summary: no rows for config {config}")
        starts = len(subset)
        cells = len({row.get("origin") for row in subset})
        selected = [row for row in subset if str(row.get("selected")).lower() == "true"]
        success = [
            row
            for row in subset
            if row.get("success") not in (None, "")
            and float(row.get("success")) == 1.0
        ]
        status_counts: dict[str, int] = {}
        for row in subset:
            key = str(row.get("status", ""))
            status_counts[key] = status_counts.get(key, 0) + 1
        jac_values = []
        n_nonfinite = 0
        boundary_sum = 0
        for row in subset:
            raw = row.get("jac_l2")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                n_nonfinite += 1
                continue
            if not np.isfinite(value):
                n_nonfinite += 1
                continue
            jac_values.append((row, value))
            try:
                boundary_sum += int(float(row.get("n_at_transform_boundary", 0) or 0))
            except (TypeError, ValueError):
                boundary_sum += 1
        selected_vals = [
            value for row, value in jac_values
            if str(row.get("selected")).lower() == "true"
        ]
        converged_vals = [
            value for row, value in jac_values
            if row.get("success") not in (None, "")
            and float(row.get("success")) == 1.0
        ]
        all_vals = [value for _row, value in jac_values]
        row_out = {
            "config": config,
            "config_index": config_index,
            "cells": cells,
            "starts": starts,
            "selected_starts": len(selected),
            "success_starts": len(success),
            "success_fraction": (len(success) / starts) if starts else None,
            "status_counts": json.dumps(
                {str(k): int(v) for k, v in sorted(status_counts.items())},
                sort_keys=True,
                separators=(",", ":"),
            ),
            "n_at_transform_boundary": boundary_sum,
            "n_nonfinite_jac_l2": n_nonfinite,
            "cap_active_config": config in cap_active_configs,
            "source_table": source_table,
            "source_table_sha256": source_table_sha256,
            "source_manifest_sha256": source_manifest_sha256,
        }
        row_out.update(_quantile_fields("selected_jac_l2", selected_vals))
        row_out.update(_quantile_fields("converged_jac_l2", converged_vals))
        row_out.update(_quantile_fields("all_jac_l2", all_vals))
        rows.append(row_out)
    return rows


def _float_or_none(value):
    if value is None or str(value).strip() == "" or str(value).lower() == "nan":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _int_or_none(value):
    out = _float_or_none(value)
    return int(out) if out is not None else None


def _strict_gate_usable(row: dict) -> tuple[bool, str]:
    r_hat = _float_or_none(row.get("max_r_hat"))
    ess_b = _float_or_none(row.get("min_ess_bulk"))
    ess_t = _float_or_none(row.get("min_ess_tail"))
    bfmi = _float_or_none(row.get("min_bfmi"))
    div = _int_or_none(row.get("n_divergences"))
    tree_hits = _int_or_none(row.get("n_max_tree_depth_hits"))
    missing = []
    if r_hat is None:
        missing.append("max_r_hat")
    if ess_b is None:
        missing.append("min_ess_bulk")
    if ess_t is None:
        missing.append("min_ess_tail")
    if bfmi is None:
        missing.append("min_bfmi")
    if div is None:
        missing.append("n_divergences")
    if tree_hits is None:
        missing.append("n_max_tree_depth_hits")
    if missing:
        return False, "missing_threshold_fields:" + ",".join(missing)
    ok = (
        r_hat < 1.01
        and ess_b > 400.0
        and ess_t > 400.0
        and bfmi > 0.3
        and div == 0
        and tree_hits == 0
    )
    return bool(ok), "strict_gate_pass" if ok else "strict_gate_fail"


def build_nuts_diagnostics_summary_rows(
    section11_rows: list[dict],
    smart_rows: list[dict],
    mechanism_rows: list[dict],
    *,
    section11_manifest_sha: str = FROZEN_SECTION11_MANIFEST_SHA,
    section11_diag_sha: str = FROZEN_SECTION11_DIAG_SHA,
    smart_manifest_sha: str = FROZEN_SECTION11_SMART_HOME_MANIFEST_SHA,
    smart_diag_sha: str = FROZEN_SECTION11_SMART_HOME_DIAG_SHA,
    mechanism_manifest_sha: str = FROZEN_MECHANISM_MANIFEST_SHA,
    mechanism_diag_sha: str = FROZEN_MECHANISM_DIAG_SHA,
) -> list[dict]:
    rows: list[dict] = []
    for row in section11_rows:
        usable, verdict = _strict_gate_usable(row)
        rows.append(
            {
                "group": "gsps_source_nuts",
                "study": "stocks",
                "origin_or_split": row.get("origin", ""),
                "labels": row.get("origin", ""),
                "config": "source",
                "arm": "source",
                "source_seed": _int_or_none(row.get("source_seed")),
                "source_method": row.get("source_method", "nuts"),
                "n_chains": _int_or_none(row.get("n_chains")),
                "n_draws": _int_or_none(row.get("n_draws")),
                "n_params": _int_or_none(row.get("n_params")),
                "max_r_hat": _float_or_none(row.get("max_r_hat")),
                "min_ess_bulk": _float_or_none(row.get("min_ess_bulk")),
                "min_ess_tail": _float_or_none(row.get("min_ess_tail")),
                "min_bfmi": _float_or_none(row.get("min_bfmi")),
                "n_divergences": _int_or_none(row.get("n_divergences")),
                "n_max_tree_depth_hits": _int_or_none(
                    row.get("n_max_tree_depth_hits")
                ),
                "target_accept": _float_or_none(row.get("target_accept")),
                "strict_gate_usable": usable,
                "mixing_verdict": row.get("mixing_note", verdict),
                "cap_active": False,
                "cap_inactive_reason": "source_context_fit_no_target_seasonal_cap",
                "cap_active_nuts_gap": CAP_ACTIVE_NUTS_GAP,
                "bundle_path": "fixed_case_studies/section11/diagnostics.csv",
                "bundle_manifest_sha256": section11_manifest_sha,
                "diagnostics_sha256": section11_diag_sha,
                "fit_info_sha256": row.get("fit_info_sha256"),
                "source_posterior_files": "",
                "source_posterior_sha256s": "",
            }
        )
    # Deduplicate temperature rows by diagnostic signature: primary and
    # origin_apr are the same training window (same diagnostics).
    grouped: dict[tuple, dict] = {}
    order = []
    for row in smart_rows:
        key = (
            row.get("max_r_hat"), row.get("min_ess_bulk"),
            row.get("min_ess_tail"), row.get("min_bfmi"),
            row.get("n_divergences"), row.get("n_max_tree_depth_hits"),
            row.get("n_draws"), row.get("n_params"),
        )
        if key not in grouped:
            grouped[key] = {"rows": [], "order_index": len(order)}
            order.append(key)
        grouped[key]["rows"].append(row)
    for key in order:
        group = grouped[key]
        members = sorted(group["rows"], key=lambda r: str(r.get("origin", "")))
        rep = members[0]
        labels = ";".join(str(r.get("origin", "")) for r in members)
        usable, verdict = _strict_gate_usable(rep)
        rows.append(
            {
                "group": "temperature_source_nuts",
                "study": "smart_home",
                "origin_or_split": labels,
                "labels": labels,
                "config": "source",
                "arm": "source",
                "source_seed": _int_or_none(rep.get("source_seed")),
                "source_method": rep.get("source_method", "nuts"),
                "n_chains": _int_or_none(rep.get("n_chains")),
                "n_draws": _int_or_none(rep.get("n_draws")),
                "n_params": _int_or_none(rep.get("n_params")),
                "max_r_hat": _float_or_none(rep.get("max_r_hat")),
                "min_ess_bulk": _float_or_none(rep.get("min_ess_bulk")),
                "min_ess_tail": _float_or_none(rep.get("min_ess_tail")),
                "min_bfmi": _float_or_none(rep.get("min_bfmi")),
                "n_divergences": _int_or_none(rep.get("n_divergences")),
                "n_max_tree_depth_hits": _int_or_none(
                    rep.get("n_max_tree_depth_hits")
                ),
                "target_accept": _float_or_none(rep.get("target_accept")),
                "strict_gate_usable": usable,
                "mixing_verdict": rep.get("mixing_verdict", verdict),
                "cap_active": False,
                "cap_inactive_reason": "temperature_source_context_fit_no_target_seasonal_cap",
                "cap_active_nuts_gap": CAP_ACTIVE_NUTS_GAP,
                "bundle_path": "fixed_case_studies/section11_smart_home/diagnostics.csv",
                "bundle_manifest_sha256": smart_manifest_sha,
                "diagnostics_sha256": smart_diag_sha,
                "fit_info_sha256": "",
                "source_posterior_files": ";".join(
                    str(r.get("source_posterior", "")) for r in members
                ),
                "source_posterior_sha256s": ";".join(
                    str(r.get("source_posterior_sha256", "")) for r in members
                ),
            }
        )
    for row in mechanism_rows:
        if row.get("kind") != "target_nuts":
            continue
        usable, verdict = _strict_gate_usable(row)
        rows.append(
            {
                "group": "mechanism_target_nuts",
                "study": "mechanism",
                "origin_or_split": row.get("cell_id", ""),
                "labels": row.get("cell_id", ""),
                "config": row.get("arm", ""),
                "arm": row.get("arm", ""),
                "source_seed": _int_or_none(row.get("seed")),
                "source_method": "nuts",
                "n_chains": None,
                "n_draws": None,
                "n_params": None,
                "max_r_hat": _float_or_none(row.get("max_r_hat")),
                "min_ess_bulk": _float_or_none(row.get("min_ess_bulk")),
                "min_ess_tail": _float_or_none(row.get("min_ess_tail")),
                "min_bfmi": _float_or_none(row.get("min_bfmi")),
                "n_divergences": _int_or_none(row.get("n_divergences")),
                "n_max_tree_depth_hits": _int_or_none(
                    row.get("n_max_tree_depth_hits")
                ),
                "target_accept": None,
                "strict_gate_usable": usable,
                "mixing_verdict": verdict,
                "cap_active": False,
                "cap_inactive_reason": "period_7_le_2_min_group_size_no_yearly_cap",
                "cap_active_nuts_gap": CAP_ACTIVE_NUTS_GAP,
                "bundle_path": "fixed_case_studies/mechanism/summary/diagnostics.csv",
                "bundle_manifest_sha256": mechanism_manifest_sha,
                "diagnostics_sha256": mechanism_diag_sha,
                "fit_info_sha256": "",
                "source_posterior_files": "",
                "source_posterior_sha256s": "",
            }
        )
    return rows


def _protocol_gaps_rows() -> list[dict]:
    return [
        {
            "gap_id": "g1_elbo_history_previously_unrecorded",
            "item": "ADVI ELBO trajectory",
            "status": "addressed_in_this_stage",
            "reason": (
                "T-031 fit() discarded approx.hist; v1 (E-0021) captured the "
                "actual 2000-iteration pm.fit approx.hist and fired the "
                "diagnostic-validity trigger elbo_tail_not_settled (preserved "
                "in failure_evidence_v1/); this D-051 repair captures the full "
                "extended ADVI trace (initial pm.fit block + refine blocks) "
                "through tested local wrappers without editing src, seed, "
                "initvals, settings or posterior draws."
            ),
            "evidence": "elbo_summary.csv; elbo_trace.csv; diagnostics_<tag>.json",
        },
        {
            "gap_id": "g2_no_cap_active_real_target_nuts_fit",
            "item": "cap-active real-target NUTS diagnostics",
            "status": "unmet_out_of_budget",
            "reason": CAP_ACTIVE_NUTS_GAP,
            "evidence": "nuts_diagnostics_summary.csv; section11/; section11_smart_home/; mechanism/summary/",
        },
        {
            "gap_id": "g3_no_smoothing_comparison_run",
            "item": "compared smoothed-model change",
            "status": "not_run_no_smoothing_applied",
            "reason": (
                "Baseline is unsmoothed; smoothing is a compared model change "
                "requiring a separate amendment/task; never silently applied."
            ),
            "evidence": "smoothing_decision.json",
        },
        {
            "gap_id": "g4_no_predictive_payload_emitted",
            "item": "predictions/units/forecasts/uncertainty payloads",
            "status": "intentionally_absent",
            "reason": (
                "Diagnostic-only scope: save_uncertainty=False, no predict(), "
                "no scoring/forecast/units/predictive-draw emission; T-031 "
                "payloads unchanged."
            ),
            "evidence": "cells.csv; manifest_<tag>.json",
        },
        {
            "gap_id": "g5_smart_home_main_loss_factor_zero",
            "item": "smart-home cap-active diagnosis",
            "status": "structurally_inactive_in_fixed_panel",
            "reason": (
                "Frozen smart_home/config.py:82 sets main.loss_factor=0.0 "
                "(the task brief's 1.0 refers to regularised, config.py:147-155, "
                "which is not in the fixed T-031 panel); frozen config unchanged."
            ),
            "evidence": "boundary_summary.csv; DESIGN.md section 4.1",
        },
        {
            "gap_id": "g6_smart_home_regularised_absent",
            "item": "smart-home regularised (loss_factor=1.0) diagnostic",
            "status": "absent_from_fixed_panel",
            "reason": (
                "The fixed panel mirrors T-031's main/no_transfer finalists; "
                "regularised is not one of them and adding it would change the "
                "frozen panel, so no smart-home cap-active diagnosis exists."
            ),
            "evidence": "cells.csv; DESIGN.md section 4.1",
        },
        {
            "gap_id": "g7_mean_field_advi_only",
            "item": "NUTS target diagnostics on the active cap",
            "status": "not_run_out_of_budget",
            "reason": (
                "Mean-field diagonal ADVI is a deliberately approximate "
                "variational posterior, not a NUTS posterior; no calibration/"
                "coverage/CRPS/PIT/sharpness/interval-validity/covariance claim."
            ),
            "evidence": "elbo_summary.csv; boundary_summary.csv; nuts_diagnostics_summary.csv",
        },
        {
            "gap_id": "g8_v1_failure_evidence_preserved",
            "item": "v1 diagnostic-validity failure and D-051 repair",
            "status": "preserved_and_repaired_pre_registered",
            "reason": (
                "The v1 pre-registered design and bundle remain byte-identical "
                "in failure_evidence_v1/ as failure_requires_amendment evidence "
                "(trigger elbo_tail_not_settled, 8/10 cells at fixed n=2000). "
                "D-051 Option 1 authorized this new pre-registered design, which "
                "keeps the v1 thresholds/window/formula unchanged and extends the "
                "same ADVI optimization with 2000-iteration refine blocks up to 30 "
                "blocks, stopping at the first block >=2 where the unchanged "
                "criterion passes at two consecutive checkpoints; no post-hoc "
                "threshold change and no smoothing/model change."
            ),
            "evidence": "failure_evidence_v1/; DESIGN.md sections 1 and 4",
        },
    ]


def evaluate_smoothing_decision(
    cells: list[dict],
    elbo_summary: list[dict],
    boundary: list[dict],
    map_rows: list[dict],
    nuts_rows: list[dict],
) -> dict:
    """Apply the pre-registered mechanical smoothing decision rule."""
    triggers: list[dict] = []

    def add(name: str, cls: str, detail: str) -> None:
        triggers.append({"name": name, "class": cls, "detail": detail})

    if len(cells) != PLANNED_CELLS or len(elbo_summary) != PLANNED_CELLS or len(boundary) != EXPECTED_BOUNDARY_ROWS:
        add(
            "decision_table_mismatch",
            "diagnostic_validity",
            f"rows cells={len(cells)} elbo={len(elbo_summary)} boundary={len(boundary)}",
        )
    if len(map_rows) != len(STOCKS_CONFIGS):
        add(
            "decision_table_mismatch",
            "diagnostic_validity",
            f"map_gradient rows {len(map_rows)} != {len(STOCKS_CONFIGS)}",
        )
    if len(nuts_rows) != 24 + 2 + 8:
        add(
            "decision_table_mismatch",
            "diagnostic_validity",
            f"nuts rows {len(nuts_rows)} != 34",
        )

    elbo_max_tail = None
    nonfinite_or_len = []
    tail_not_settled = []
    cells_n_iterations = {}
    cells_n_blocks = {}
    for row in elbo_summary:
        tag = row.get("tag", "?")
        finite = str(row.get("finite")).lower() == "true"
        n_iter = _int_or_none(row.get("n_iterations"))
        n_blocks = _int_or_none(row.get("n_blocks"))
        elbo_flag = str(row.get("elbo_flag", ""))
        settled = str(row.get("settled_flag")).lower() == "true"
        converged = str(row.get("converged_flag")).lower() == "true"
        rel = _float_or_none(row.get("tail_rel_change"))
        cells_n_iterations[tag] = n_iter
        cells_n_blocks[tag] = n_blocks
        valid_length = bool(
            n_iter is not None
            and ADVI_MIN_N <= n_iter <= ADVI_MAX_N
            and n_iter % ADVI_BLOCK_SIZE == 0
            and n_blocks is not None
            and n_blocks == n_iter // ADVI_BLOCK_SIZE
        )
        if not finite or not valid_length or elbo_flag != "ok":
            nonfinite_or_len.append(tag)
        if rel is not None and (elbo_max_tail is None or rel > elbo_max_tail):
            elbo_max_tail = rel
        if not converged or not settled or not valid_length or not finite:
            tail_not_settled.append(tag)
    if nonfinite_or_len:
        add(
            "elbo_nonfinite_or_length",
            "diagnostic_validity",
            f"cells={nonfinite_or_len}",
        )
    if tail_not_settled:
        add(
            "elbo_tail_not_settled",
            "diagnostic_validity",
            f"cells={tail_not_settled}",
        )

    undefined_margin = []
    near_kink = []
    cap_active_rows = []
    max_frac_active = None
    max_frac_near = None
    for row in boundary:
        if str(row.get("cap_active")).lower() != "true":
            continue
        cap_active_rows.append(row)
        tag = row.get("tag", "?")
        comp = row.get("component", "?")
        if row.get("margin_status") != "ok":
            undefined_margin.append(f"{tag}:{comp}:{row.get('margin_status')}")
        fa = _float_or_none(row.get("frac_active"))
        fn = _float_or_none(row.get("frac_near_boundary"))
        if fa is not None and (max_frac_active is None or fa > max_frac_active):
            max_frac_active = fa
        if fn is not None and (max_frac_near is None or fn > max_frac_near):
            max_frac_near = fn
        if (
            fa is not None
            and fn is not None
            and fa >= BOUNDARY_CONCENTRATION_FRAC
            and fn >= BOUNDARY_CONCENTRATION_FRAC
        ):
            near_kink.append(
                f"{tag}:{comp}:frac_active={fa}:frac_near_boundary={fn}"
            )
    if undefined_margin:
        add(
            "boundary_margin_undefined",
            "potential_specific",
            f"rows={undefined_margin}",
        )
    if near_kink:
        add(
            "boundary_near_kink_concentration",
            "potential_specific",
            f"rows={near_kink}",
        )

    map_boundary_total = 0
    map_nonfinite_total = 0
    map_cap_configs = []
    for row in map_rows:
        if str(row.get("cap_active_config")).lower() != "true":
            continue
        map_cap_configs.append(row.get("config", "?"))
        map_boundary_total += _int_or_none(row.get("n_at_transform_boundary")) or 0
        map_nonfinite_total += _int_or_none(row.get("n_nonfinite_jac_l2")) or 0
    if map_cap_configs and (map_boundary_total > 0 or map_nonfinite_total > 0):
        add(
            "map_gradient_failure",
            "potential_specific",
            f"configs={map_cap_configs} n_at_transform_boundary={map_boundary_total} "
            f"n_nonfinite_jac_l2={map_nonfinite_total}",
        )

    nuts_cap_active = [
        str(row.get("group", "")) + ":" + str(row.get("labels", row.get("origin_or_split", "")))
        for row in nuts_rows
        if str(row.get("cap_active")).lower() == "true"
    ]
    if nuts_cap_active:
        add(
            "nuts_cap_active_row_present",
            "diagnostic_validity",
            f"rows={nuts_cap_active[:5]}",
        )

    trigger_names = [t["name"] for t in triggers]
    classes = sorted({t["class"] for t in triggers})
    potential_specific = [
        t for t in triggers if t["class"] == "potential_specific"
    ]
    diagnostic_validity = [
        t for t in triggers if t["class"] == "diagnostic_validity"
    ]
    smallest_decisions = []
    if potential_specific:
        smallest_decisions.append(
            "authorise a separate compared smoothed-model amendment/task"
        )
    if diagnostic_validity:
        smallest_decisions.append(
            "repair/rerun the diagnostic before interpreting the smoothing rule"
        )
    decision = "failure_requires_amendment" if triggers else "smoothing_not_required"

    evidence = {
        "elbo_cells": len(elbo_summary),
        "elbo_max_tail_rel_change": elbo_max_tail,
        "elbo_tail_window": ELBO_TAIL_WINDOW,
        "elbo_tail_rel_tol": ELBO_TAIL_REL_TOL,
        "elbo_block_size": ADVI_BLOCK_SIZE,
        "elbo_max_blocks": ADVI_MAX_BLOCKS,
        "elbo_settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
        "elbo_min_n": ADVI_MIN_N,
        "elbo_max_n": ADVI_MAX_N,
        "elbo_cells_n_iterations": cells_n_iterations,
        "elbo_cells_n_blocks": cells_n_blocks,
        "elbo_nonfinite_or_length_cells": nonfinite_or_len,
        "elbo_tail_not_settled_cells": tail_not_settled,
        "boundary_rows": len(boundary),
        "cap_active_boundary_rows": len(cap_active_rows),
        "cap_active_max_frac_active": max_frac_active,
        "cap_active_max_frac_near_boundary": max_frac_near,
        "boundary_primary_tol": BOUNDARY_PRIMARY_TOL,
        "boundary_concentration_frac": BOUNDARY_CONCENTRATION_FRAC,
        "boundary_undefined_cap_active_rows": undefined_margin,
        "map_cap_active_configs": map_cap_configs,
        "map_n_at_transform_boundary": map_boundary_total,
        "map_nonfinite_jac_l2": map_nonfinite_total,
        "nuts_rows": len(nuts_rows),
        "nuts_cap_active_rows": len(nuts_cap_active),
    }
    if triggers:
        rationale = (
            "Pre-registered failure trigger(s) fired: "
            + ", ".join(trigger_names)
            + ". Smoothing is NOT applied; the task STOPs BLOCKED with the "
            "trigger-specific smallest decision recorded below."
        )
    else:
        ns = [
            value
            for value in cells_n_iterations.values()
            if isinstance(value, int)
        ]
        rationale = (
            f"Pre-registered repair rule not triggered on the fixed 10-cell panel: "
            f"all {len(elbo_summary)} ELBO traces finite, valid block lengths and "
            f"settled under the unchanged tail criterion (window {ELBO_TAIL_WINDOW}, "
            f"tol {ELBO_TAIL_REL_TOL}) at two consecutive block endpoints within "
            f"{ADVI_MAX_BLOCKS} blocks "
            f"(n_iterations range {min(ns) if ns else None}-{max(ns) if ns else None}; "
            f"max final tail_rel_change {elbo_max_tail} <= {ELBO_TAIL_REL_TOL}); "
            f"{len(cap_active_rows)} cap-active boundary row(s) have "
            f"margin_status=ok with max frac_active {max_frac_active} and max "
            f"frac_near_boundary {max_frac_near} (not both >= "
            f"{BOUNDARY_CONCENTRATION_FRAC}); cap-active MAP summary has "
            f"n_at_transform_boundary={map_boundary_total} and "
            f"n_nonfinite_jac_l2={map_nonfinite_total}; all {len(nuts_rows)} "
            "sealed NUTS rows are cap-inactive. Baseline remains unsmoothed; "
            "no src/config/model smoothing was applied and no smoothing "
            "comparison was run."
        )
    return {
        "schema": "vangja-seasonal-diagnostics-decision-2.0",
        "task_id": TASK_ID,
        "decision": decision,
        "smoothing_applied": False,
        "model_change_applied": False,
        "trigger_class": classes,
        "triggers": triggers,
        "trigger_names": trigger_names,
        "smallest_decision": smallest_decisions,
        "rule": {
            "baseline": "unsmoothed model; smoothing is a compared model change requiring a separate amendment/task and is never silently applied",
            "boundary_primary_tol": BOUNDARY_PRIMARY_TOL,
            "boundary_secondary_tols": list(BOUNDARY_SECONDARY_TOLS),
            "boundary_concentration_frac": BOUNDARY_CONCENTRATION_FRAC,
            "elbo_tail_window": ELBO_TAIL_WINDOW,
            "elbo_tail_rel_tol": ELBO_TAIL_REL_TOL,
            "elbo_block_size": ADVI_BLOCK_SIZE,
            "elbo_max_blocks": ADVI_MAX_BLOCKS,
            "elbo_settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
            "elbo_min_n": ADVI_MIN_N,
            "elbo_max_n": ADVI_MAX_N,
            "map_critical_fields": [
                "n_at_transform_boundary",
                "n_nonfinite_jac_l2",
            ],
            "triggers": [
                {
                    "name": "elbo_nonfinite_or_length",
                    "class": "diagnostic_validity",
                    "condition": (
                        f"any cell ELBO not finite, elbo_flag != ok, or n_iterations "
                        f"not a multiple of {ADVI_BLOCK_SIZE} in [{ADVI_MIN_N}, {ADVI_MAX_N}]"
                    ),
                },
                {
                    "name": "elbo_tail_not_settled",
                    "class": "diagnostic_validity",
                    "condition": (
                        f"any cell does not satisfy the unchanged tail criterion "
                        f"(window {ELBO_TAIL_WINDOW}, rel <= {ELBO_TAIL_REL_TOL}) at two "
                        f"consecutive block endpoints (converged_flag/settled_flag false) "
                        f"at its recorded stop within {ADVI_MAX_BLOCKS} blocks"
                    ),
                },
                {
                    "name": "boundary_margin_undefined",
                    "class": "potential_specific",
                    "condition": "any cap-active boundary row margin_status != ok",
                },
                {
                    "name": "boundary_near_kink_concentration",
                    "class": "potential_specific",
                    "condition": (
                        "any cap-active boundary row frac_active >= "
                        f"{BOUNDARY_CONCENTRATION_FRAC} AND frac_near_boundary >= "
                        f"{BOUNDARY_CONCENTRATION_FRAC} at |m| <= "
                        f"{BOUNDARY_PRIMARY_TOL}"
                    ),
                },
                {
                    "name": "map_gradient_failure",
                    "class": "potential_specific",
                    "condition": (
                        "cap-active stocks config MAP summary n_at_transform_boundary > 0 "
                        "or n_nonfinite_jac_l2 > 0"
                    ),
                },
                {
                    "name": "nuts_cap_active_row_present",
                    "class": "diagnostic_validity",
                    "condition": "any sealed NUTS summary row cap_active=true",
                },
                {
                    "name": "decision_table_mismatch",
                    "class": "diagnostic_validity",
                    "condition": "missing/inconsistent 10-cell, 20-boundary, 4-MAP, 34-NUTS accounting",
                },
            ],
        },
        "evidence": evidence,
        "rationale": rationale,
        "residual_risk": [
            "Mean-field diagonal ADVI is an approximation, not a NUTS posterior; boundary fractions describe the variational posterior on one fixed panel only.",
            "No cap-active real-target NUTS fit exists; existing 24 ^GSPC + 2 distinct temperature NUTS sources and 8 synthetic target NUTS cells are all cap-inactive, so no cap-attributable NUTS mixing claim is possible.",
            "One fixed origin/split panel (4 stocks cells at 2023-01-01, 6 smart-home cells seed 42); no full-panel or seed-distribution claim.",
            (
                "No compared smoothed-model run; the pre-registered rule triggered "
                "(failure_requires_amendment, see triggers/smallest_decision), so no "
                "smoothing conclusion is drawn and this does not validate the potential."
                if decision == "failure_requires_amendment"
                else "No compared smoothed-model run; smoothing_not_required means only that the pre-registered rule did not trigger on this fixed panel, not that the potential is validated or smoothing never needed."
            ),
            "Cells and pooled draw x group pairs are dependent (shared source/origin/data, primary==origin_apr training window, hierarchical parameters); descriptive only, no CI/SE/significance.",
            "The reported final tail_rel_change is conditioned on the sequential stopping rule (two consecutive passing checkpoints over up to 29 block endpoints); stopping reduces but does not eliminate optional-stopping/selection bias and is not an unbiased convergence estimate. The mechanical flag is a diagnostic gate only, not a posterior-validity claim.",
        ],
        "non_claims": list(NON_CLAIMS),
        "statement": (
            "No src/config/model smoothing was applied; smoothing_applied=false "
            "and model_change_applied=false."
        ),
    }


# ---------------------------------------------------------------------------
# Collect (thin bundle)
# ---------------------------------------------------------------------------


def build_tables(
    root: Path,
    plan: dict,
    *,
    map_start_rows: list[dict] | None = None,
    section11_rows: list[dict] | None = None,
    smart_rows: list[dict] | None = None,
    mechanism_rows: list[dict] | None = None,
) -> dict:
    root = Path(root)
    missing = [cell["tag"] for cell in plan["cells"] if not cell_complete(root, cell)]
    if missing:
        raise SystemExit(
            "Refusing to collect: missing/incomplete planned cell(s): "
            + ", ".join(missing[:10])
        )
    cells_rows = []
    elbo_rows = []
    trace_rows = []
    boundary_rows = []
    cells_data = {}
    for cell in plan["cells"]:
        loaded = _validate_cell(root, cell)
        manifest = loaded["manifest"]
        diagnostics = loaded["diagnostics"]
        tag = cell["tag"]
        cells_data[tag] = loaded
        hist = np.asarray(diagnostics["elbo"], dtype=float)
        elbo_summary = elbo_summary_from_hist(hist)
        for idx in elbo_checkpoint_indices(elbo_summary["n_iterations"]):
            trace_rows.append(
                {
                    "study": cell["study"],
                    "origin_or_split": cell["origin_or_split"],
                    "config": cell["config"],
                    "target_seed": int(cell["target_seed"]),
                    "tag": tag,
                    "iteration": int(idx),
                    "elbo": float(hist[idx]),
                }
            )
        elbo_csv = {
            key: value
            for key, value in elbo_summary.items()
            if key != "settle_checkpoint_history"
        }
        elbo_csv["settle_checkpoint_history"] = json.dumps(
            elbo_summary["settle_checkpoint_history"],
            sort_keys=True,
            separators=(",", ":"),
        )
        elbo_rows.append(
            {
                "study": cell["study"],
                "origin_or_split": cell["origin_or_split"],
                "config": cell["config"],
                "target_seed": int(cell["target_seed"]),
                "tag": tag,
                **elbo_csv,
                "diagnostics_sha256": _sha256(loaded["diagnostics_path"]),
                "manifest_sha256": _sha256(loaded["manifest_path"]),
            }
        )
        # Normalise boundary rows to the committed schema.
        for row in diagnostics["boundary"]:
            boundary_rows.append(
                {
                    **{col: row.get(col) for col in BOUNDARY_COLUMNS},
                }
            )
        cell_boundary = [
            row for row in diagnostics["boundary"]
        ]
        cap_active_comps = [
            row["component"] for row in cell_boundary if row["cap_active"]
        ]
        cap_inactive_comps = [
            row["component"] for row in cell_boundary if not row["cap_active"]
        ]
        cap_inactive_reasons = [
            f"{row['component']}:{row['cap_inactive_reason']}"
            for row in cell_boundary
            if not row["cap_active"]
        ]
        active_fracs = [
            row["frac_active"]
            for row in cell_boundary
            if row["cap_active"] and row["frac_active"] is not None
        ]
        active_near = [
            row["frac_near_boundary"]
            for row in cell_boundary
            if row["cap_active"] and row["frac_near_boundary"] is not None
        ]
        margin_statuses = ";".join(
            f"{row['component']}:{row['margin_status']}" for row in cell_boundary
        )
        cells_rows.append(
            {
                "cell_index": int(cell["cell_index"]),
                "study": cell["study"],
                "origin_or_split": cell["origin_or_split"],
                "config": cell["config"],
                "target_seed": int(cell["target_seed"]),
                "source_seed": int(cell["source_seed"]),
                "source_stem": cell["source_stem"],
                "source_pkl_sha256": cell["source_pkl_sha256"],
                "source_json_sha256": cell["source_json_sha256"],
                "source_fit_info_sha256": cell["source_fit_info_sha256"],
                "temp_stem": cell["temp_stem"],
                "temp_pkl_sha256": cell["temp_pkl_sha256"],
                "temp_json_sha256": cell["temp_json_sha256"],
                "tag": tag,
                "inference_method": EXPECTED_INFERENCE_METHOD,
                "inference_class": EXPECTED_INFERENCE_CLASS,
                "n_draws": ADVI_SAMPLES,
                "n_iterations": elbo_summary["n_iterations"],
                "cap_active_components": ";".join(cap_active_comps),
                "cap_active_groups": int(
                    sum(
                        row["n_groups_lam_active"]
                        for row in cell_boundary
                        if row["cap_active"]
                    )
                ),
                "cap_inactive_components": ";".join(cap_inactive_comps),
                "cap_inactive_reasons": ";".join(cap_inactive_reasons),
                "elbo_n_iterations": elbo_summary["n_iterations"],
                "elbo_n_blocks": elbo_summary["n_blocks"],
                "elbo_final": elbo_summary["final_elbo"],
                "elbo_tail_rel_change": elbo_summary["tail_rel_change"],
                "elbo_finite": elbo_summary["finite"],
                "elbo_converged_flag": elbo_summary["converged_flag"],
                "boundary_frac_active_max": (
                    max(active_fracs) if active_fracs else None
                ),
                "boundary_frac_near_boundary_max": (
                    max(active_near) if active_near else None
                ),
                "boundary_margin_status": margin_statuses,
                "manifest_sha256": _sha256(loaded["manifest_path"]),
                "diagnostics_sha256": _sha256(loaded["diagnostics_path"]),
                "fit_run_commit": manifest.get("commit", "unknown"),
            }
        )

    if map_start_rows is None:
        map_start_rows = _read_csv_rows(MAP_MULTISTART_DIR / "start_diagnostics.csv")
    map_rows = build_map_gradient_summary_rows(map_start_rows)
    if section11_rows is None:
        section11_rows = _read_csv_rows(SECTION11_DIR / "diagnostics.csv")
    if smart_rows is None:
        smart_rows = _read_csv_rows(SECTION11_SMART_HOME_DIR / "diagnostics.csv")
    if mechanism_rows is None:
        mechanism_rows = _read_csv_rows(MECHANISM_DIR / "diagnostics.csv")
    nuts_rows = build_nuts_diagnostics_summary_rows(
        section11_rows, smart_rows, mechanism_rows
    )
    decision = evaluate_smoothing_decision(
        cells_rows, elbo_rows, boundary_rows, map_rows, nuts_rows
    )
    gaps_rows = _protocol_gaps_rows()
    failures_rows = _failure_rows(root)
    return {
        "cells": cells_rows,
        "elbo_summary": elbo_rows,
        "elbo_trace": trace_rows,
        "boundary": boundary_rows,
        "map_gradient": map_rows,
        "nuts": nuts_rows,
        "decision": decision,
        "gaps": gaps_rows,
        "failures": failures_rows,
        "cells_data": cells_data,
    }


def _failure_rows(root: Path) -> list[dict]:
    path = Path(root) / "failures.csv"
    if not path.exists():
        return []
    rows = []
    for row in _read_csv_rows(path):
        rows.append({**row, "superseded": row.get("superseded", "False")})
    return rows


def _bundle_file_digests(bundle: Path) -> dict:
    files = {}
    for name in list(BUNDLE_TABLES) + ["DESIGN.md", "DESIGN.sha256"]:
        path = bundle / name
        if path.exists():
            files[name] = _sha256(path)
    return files


def _manifest_payload(
    root: Path,
    bundle: Path,
    plan: dict,
    tables: dict,
    design_sha: str,
    *,
    verify_frozen: bool,
) -> dict:
    cells_data = tables["cells_data"]
    fit_commits = sorted(
        {
            str(info["manifest"].get("commit", "unknown"))
            for info in cells_data.values()
        }
    )
    if verify_frozen:
        v1_evidence = _verify_v1_evidence(bundle)
    else:
        v1_evidence = {
            "path": f"fixed_case_studies/seasonal_diagnostics/{V1_EVIDENCE_DIR_NAME}",
            "design_path": f"{V1_EVIDENCE_DIR_NAME}/DESIGN.md",
            "design_sha256": V1_DESIGN_SHA,
            "sidecar_sha256": V1_DESIGN_SIDECAR_SHA,
            "manifest_sha256": V1_MANIFEST_SHA,
            "sums_sha256": None,
            "files": V1_ARCHIVE_FILES,
            "sums_entries": V1_SUMS_ENTRIES,
            "v1_decision": "failure_requires_amendment",
            "v1_trigger": "elbo_tail_not_settled",
            "status": "pinned_record_synthetic",
        }
    if verify_frozen:
        info = _verify_frozen_inputs(
            check_sealed=True,
            check_data=True,
            check_source=True,
            check_temp=True,
            check_t022=True,
            check_disk=False,
            check_active=False,
        )
        inputs = {
            "design": {
                "path": DESIGN_PATH_REL,
                "sha256": design_sha,
                "sidecar_sha256": FROZEN_DESIGN_SIDECAR_SHA,
            },
            "stocks_config": {
                "path": _display_path(CONFIG_PATH),
                "sha256": info["config_sha256"],
            },
            "confirmation_origins_csv": {
                "path": "fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv",
                "sha256": info["origins"]["sha256"],
                "sidecar_sha256": info["origins"]["sidecar_sha256"],
                "rows": info["origins"]["rows"],
            },
            "confirmation_manifest_json": {
                "path": "fixed_case_studies/confirmation/MANIFEST.json",
                "sha256": info["confirmation"]["manifest_sha256"],
            },
            "confirmation_cells_csv": {
                "path": "fixed_case_studies/confirmation/cells.csv",
                "sha256": info["confirmation"]["cells_sha256"],
                "rows": info["confirmation"]["cells_rows"],
            },
            "section11_manifest_json": {
                "path": "fixed_case_studies/section11/MANIFEST.json",
                "sha256": info["section11"]["manifest_sha256"],
            },
            "section11_diagnostics_csv": {
                "path": "fixed_case_studies/section11/diagnostics.csv",
                "sha256": info["section11"]["diagnostics_sha256"],
                "rows": info["section11"]["diagnostics_rows"],
            },
            "section11_smart_home_manifest_json": {
                "path": "fixed_case_studies/section11_smart_home/MANIFEST.json",
                "sha256": info["section11_smart_home"]["manifest_sha256"],
            },
            "section11_smart_home_diagnostics_csv": {
                "path": "fixed_case_studies/section11_smart_home/diagnostics.csv",
                "sha256": info["section11_smart_home"]["diagnostics_sha256"],
                "rows": info["section11_smart_home"]["diagnostics_rows"],
                "distinct_source_fits": info["section11_smart_home"]["distinct_source_fits"],
            },
            "mechanism_manifest_json": {
                "path": "fixed_case_studies/mechanism/summary/MANIFEST.json",
                "sha256": info["mechanism"]["manifest_sha256"],
            },
            "mechanism_diagnostics_csv": {
                "path": "fixed_case_studies/mechanism/summary/diagnostics.csv",
                "sha256": info["mechanism"]["diagnostics_sha256"],
                "rows": info["mechanism"]["diagnostics_rows"],
                "target_nuts_rows": info["mechanism"]["target_nuts_rows"],
            },
            "mechanism_report_md": {
                "path": "fixed_case_studies/mechanism/summary/REPORT.md",
                "sha256": info["mechanism"]["report_sha256"],
            },
            "map_multistart_manifest_json": {
                "path": "fixed_case_studies/map_multistart/MANIFEST.json",
                "sha256": info["map_multistart"]["manifest_sha256"],
            },
            "map_multistart_start_diagnostics_csv": {
                "path": "fixed_case_studies/map_multistart/start_diagnostics.csv",
                "sha256": info["map_multistart"]["start_diagnostics_sha256"],
                "rows": info["map_multistart"]["start_diagnostics_rows"],
            },
            "map_multistart_anomalies_csv": {
                "path": "fixed_case_studies/map_multistart/anomalies.csv",
                "sha256": info["map_multistart"]["anomalies_sha256"],
            },
            "posterior_predictive_design_md": {
                "path": "fixed_case_studies/posterior_predictive/DESIGN.md",
                "sha256": info["posterior_predictive"]["design_sha256"],
                "sidecar_sha256": info["posterior_predictive"]["design_sidecar_sha256"],
            },
            "posterior_predictive_manifest_json": {
                "path": "fixed_case_studies/posterior_predictive/MANIFEST.json",
                "sha256": info["posterior_predictive"]["manifest_sha256"],
            },
            "covariance_evaluation_manifest_json": {
                "path": "fixed_case_studies/covariance_evaluation/MANIFEST.json",
                "sha256": info["covariance"]["covariance_evaluation_manifest_sha256"],
            },
            "covariance_comparison_design_md": {
                "path": "fixed_case_studies/covariance_comparison/DESIGN.md",
                "sha256": info["covariance"]["covariance_comparison_design_sha256"],
            },
            "data_tree": info["data_tree"],
            "source_triple": info["source_triple"],
            "temp_traces": info["temp_traces"],
            "t022_data": info["t022_data"],
            "sealed_bundles": _sealed_record(info["sealed_bundles"]),
            "sealed_bundles_policy": (
                "SHA256SUMS of every sealed bundle (including reaudit/) verified "
                "green at collect/check time; MANIFEST records stable ok/files "
                "counts but not the reaudit sums digest because the disclosed "
                "re-audit reseal can change reaudit/** after --collect"
            ),
            "uv_lock": {
                "path": "uv.lock",
                "sha256": _sha256(REPO_ROOT / "uv.lock"),
            },
        }
    else:
        inputs = {
            "design": {"path": DESIGN_PATH_REL, "sha256": design_sha},
            "stocks_config": {"path": _display_path(CONFIG_PATH), "sha256": _verify_frozen_config()},
            "confirmation_origins_csv": {
                "path": "fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv",
                "sha256": FROZEN_ORIGINS_SHA,
            },
            "confirmation_manifest_json": {"sha256": FROZEN_CONFIRMATION_MANIFEST_SHA},
            "confirmation_cells_csv": {"sha256": FROZEN_CONFIRMATION_CELLS_SHA},
            "section11_manifest_json": {"sha256": FROZEN_SECTION11_MANIFEST_SHA},
            "section11_diagnostics_csv": {"sha256": FROZEN_SECTION11_DIAG_SHA},
            "section11_smart_home_manifest_json": {
                "sha256": FROZEN_SECTION11_SMART_HOME_MANIFEST_SHA
            },
            "section11_smart_home_diagnostics_csv": {
                "sha256": FROZEN_SECTION11_SMART_HOME_DIAG_SHA
            },
            "mechanism_manifest_json": {"sha256": FROZEN_MECHANISM_MANIFEST_SHA},
            "mechanism_diagnostics_csv": {"sha256": FROZEN_MECHANISM_DIAG_SHA},
            "mechanism_report_md": {"sha256": FROZEN_MECHANISM_REPORT_SHA},
            "map_multistart_manifest_json": {"sha256": FROZEN_MAP_MANIFEST_SHA},
            "map_multistart_start_diagnostics_csv": {"sha256": FROZEN_MAP_DIAG_SHA},
            "map_multistart_anomalies_csv": {"sha256": FROZEN_MAP_ANOMALIES_SHA},
            "posterior_predictive_design_md": {
                "sha256": FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SHA,
                "sidecar_sha256": FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SIDECAR_SHA,
            },
            "posterior_predictive_manifest_json": {
                "sha256": FROZEN_POSTERIOR_PREDICTIVE_MANIFEST_SHA
            },
            "covariance_evaluation_manifest_json": {
                "sha256": FROZEN_COVARIANCE_EVALUATION_MANIFEST_SHA
            },
            "covariance_comparison_design_md": {"sha256": FROZEN_COVARIANCE_DESIGN_SHA},
            "data_tree": {
                "files": FROZEN_DATA_FILES,
                "bytes": FROZEN_DATA_BYTES,
                "digest": FROZEN_DATA_DIGEST,
                "digest_recipe": FROZEN_DATA_DIGEST_RECIPE,
            },
            "source_triple": {
                "stem": FROZEN_SOURCE_STEM,
                "files": dict(FROZEN_SOURCE_DIGESTS),
            },
            "temp_traces": {"files": dict(FROZEN_TEMP_DIGESTS)},
            "t022_data": {
                "files": FROZEN_T022_DATA_FILES,
                "bytes": FROZEN_T022_DATA_BYTES,
                "digest": FROZEN_T022_DATA_DIGEST,
                "file_digests": dict(FROZEN_T022_DATA_HASHES),
            },
            "sealed_bundles": {},
            "uv_lock": {"sha256": _sha256(REPO_ROOT / "uv.lock")},
        }
    decision = tables["decision"]
    failures_rows = tables["failures"]
    counts = {
        "cells_expected": PLANNED_CELLS,
        "cells_complete": len(tables["cells"]),
        "cells_failed": 0,
        "stocks_cells": len(STOCKS_CONFIGS),
        "smart_home_cells": len(SMART_HOME_CONFIGS) * len(SMART_HOME_SPLITS),
        "elbo_summary_rows": len(tables["elbo_summary"]),
        "elbo_trace_rows": len(tables["elbo_trace"]),
        "boundary_rows": len(tables["boundary"]),
        "cap_active_boundary_rows": sum(
            1 for row in tables["boundary"] if str(row.get("cap_active")).lower() == "true"
        ),
        "cap_inactive_boundary_rows": sum(
            1 for row in tables["boundary"] if str(row.get("cap_active")).lower() != "true"
        ),
        "map_gradient_rows": len(tables["map_gradient"]),
        "nuts_rows": len(tables["nuts"]),
        "nuts_cap_active_rows": sum(
            1 for row in tables["nuts"] if str(row.get("cap_active")).lower() == "true"
        ),
        "protocol_gaps_rows": len(tables["gaps"]),
        "settled_cells": sum(
            1
            for row in tables["elbo_summary"]
            if str(row.get("converged_flag")).lower() == "true"
        ),
        "unsettled_cells": sum(
            1
            for row in tables["elbo_summary"]
            if str(row.get("converged_flag")).lower() != "true"
        ),
        "observed_n_iterations_min": min(
            (
                int(row.get("n_iterations"))
                for row in tables["elbo_summary"]
                if _int_or_none(row.get("n_iterations")) is not None
            ),
            default=None,
        ),
        "observed_n_iterations_max": max(
            (
                int(row.get("n_iterations"))
                for row in tables["elbo_summary"]
                if _int_or_none(row.get("n_iterations")) is not None
            ),
            default=None,
        ),
        "failures_rows_raw": len(failures_rows),
        "superseded_failure_rows": sum(
            1
            for row in failures_rows
            if str(row.get("superseded", "")).lower() == "true"
        ),
    }
    return {
        "schema": "vangja-seasonal-diagnostics-manifest-2.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "study": STUDY,
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "fit_run_commits": fit_commits,
        "design": {
            "path": DESIGN_PATH_REL,
            "sha256": design_sha,
            "sidecar_sha256": FROZEN_DESIGN_SIDECAR_SHA,
        },
        "v1_failure_evidence": v1_evidence,
        "inference": {
            "method": EXPECTED_INFERENCE_METHOD,
            "n_initial": ADVI_INITIAL_N,
            "block_size": ADVI_BLOCK_SIZE,
            "max_blocks": ADVI_MAX_BLOCKS,
            "n_max": ADVI_MAX_N,
            "min_stop_n": ADVI_MIN_N,
            "settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
            "samples": ADVI_SAMPLES,
            "cores": CORES,
            "save_uncertainty": False,
            "predict_called": False,
            "label_role": "diagnostic_only_not_posterior_predictive",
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
        "seed_cells": [
            {
                "study": cell["study"],
                "origin_or_split": cell["origin_or_split"],
                "config": cell["config"],
                "target_seed": int(cell["target_seed"]),
                "source_seed": int(cell["source_seed"]),
                "tag": cell["tag"],
            }
            for cell in plan["cells"]
        ],
        "settings": plan["settings"],
        "inputs": inputs,
        "counts": counts,
        "decision": decision,
        "cells": tables["cells"],
        "elbo_summary": tables["elbo_summary"],
        "boundary": tables["boundary"],
        "map_gradient": tables["map_gradient"],
        "nuts": tables["nuts"],
        "protocol_gaps": tables["gaps"],
        "failures": {
            "rows": failures_rows,
            "raw_rows": len(failures_rows),
            "cells_failed": counts["cells_failed"],
        },
        "non_claims": list(NON_CLAIMS),
        "fixed_point": (
            "Top-level MANIFEST.json + SHA256SUMS. MANIFEST.json hashes every "
            "top-level committed file except README.md (which cites this MANIFEST "
            "sha256), MANIFEST.json itself and SHA256SUMS. SHA256SUMS hashes every "
            "top-level file except itself. The preserved failure_evidence_v1/ "
            "directory is outside the top-level flat fixed point and is pinned by "
            "its v1 MANIFEST/DESIGN/DESIGN.sha256 shas and its own SHA256SUMS "
            "(13/13), all verified by --check. --check verifies flat checksums, "
            "fixed point, DESIGN sidecar, v1 failure-evidence pins, frozen input "
            "hashes, counts/accounting, deterministic table recomputation when the "
            "results tree is present, decision rule/threshold/stopping wiring, "
            "forbidden labels/flags, and exits non-zero naming the row/cell on "
            "mismatch; it never writes the results tree."
        ),
        "files": _bundle_file_digests(bundle),
    }


def _readme_text(manifest: dict, tables: dict, manifest_sha: str) -> str:
    decision = tables["decision"]
    counts = manifest["counts"]
    elbo = tables["elbo_summary"]
    boundary = tables["boundary"]
    map_rows = tables["map_gradient"]
    ev = decision["evidence"]
    fit_commits = ", ".join(f"`{c}`" for c in manifest.get("fit_run_commits", []))
    v1 = manifest.get("v1_failure_evidence", {})
    lines = [
        "# Seasonal-potential diagnostics (T-035 / PLAN P1-8) — D-051 repair bundle",
        "",
        "- **Task:** T-035 (PLAN P1-8, seasonal-potential diagnostic verification).",
        f"- **Pre-registered repair design:** `fixed_case_studies/seasonal_diagnostics/DESIGN.md` (sha256 `{manifest['design']['sha256']}`, `DESIGN.sha256` sidecar `{manifest['design']['sidecar_sha256']}`), committed before any new fit and confirmed by the methodologist with no protocol amendment (D-051 Option 1).",
        f"- **Preserved v1 failure evidence:** `failure_evidence_v1/` (complete, never-edited v1 bundle; v1 DESIGN.md sha256 `{v1.get('design_sha256')}`, v1 DESIGN.sha256 sha256 `{v1.get('sidecar_sha256')}`, v1 MANIFEST.json sha256 `{v1.get('manifest_sha256')}`, 14 files, `SHA256SUMS` {v1.get('sums_entries')}/13; v1 result remains `failure_requires_amendment` on `elbo_tail_not_settled`).",
        f"- **Bundle MANIFEST sha256:** `{manifest_sha}` (`MANIFEST.json`).",
        "- **Stage:** `fixed_case_studies/stocks/14_seasonal_diagnostics.py` (stage label `seasonal_diagnostics`, tests `tests/test_seasonal_diagnostics.py`).",
        f"- **Base sha:** `{manifest['base_sha']}`; branch `{manifest['branch']}`; fit-run commit(s) {fit_commits}.",
        "",
        "## What was run",
        "",
        f"Exactly {counts['cells_complete']}/{counts['cells_expected']} fixed mean-field ADVI diagnostic cells mirroring T-031's frozen panel: "
        f"{counts['stocks_cells']} stocks frozen CONFIRMATION_CONFIGS at origin `2023-01-01` (target seeds 42/43/44/45, cached ^GSPC NUTS source seed 120042) "
        f"and {counts['smart_home_cells']} smart-home finalist cells (`main`/`no_transfer` x `primary`/`origin_apr`/`origin_jul`, seed 42, cached temperature traces seed 42). "
        "Frozen model/preprocessing/transfer/data were reused read-only; stage label `seasonal_diagnostics`; separate gitignored results tree "
        "`stocks/results/seasonal_diagnostics_v2/`; no source/temp refit; save_uncertainty=False; no predict/forecast/units/predictive-draw emission; "
        "no scoring/selection/ranking/re-scoring; method=advi, samples=200, cores=1.",
        "",
        "**D-051 repair protocol (thresholds unchanged from v1):** the initial block is the exact frozen `pm.fit(n=2000, method=\"advi\", ...)` path "
        "(same seed/initvals/model/data/transfer/kwargs), then the same ADVI optimizer state is continued with `ADVI.refine(2000)` blocks up to 30 blocks "
        "(60000 iterations). At each block endpoint `n=2000*k` the unchanged tail criterion (`tail_window=200`, `tail_rel_tol=0.05`) is evaluated on the "
        "prefix; the fit stops at the first `k>=2` where the criterion passed at both `k-1` and `k` (two consecutive block endpoints). If no such stop is "
        "reached by block 30, the cell records `settled_flag=false`/`converged_flag=false` and trigger 2 fires (diagnostic validity). The full per-iteration "
        "ELBO trace and per-block checkpoint history were captured from the actual optimization via tested local wrappers on `pymc.fit` and `ADVI.fit` "
        "with no src edit; only the first 2000-iteration optimization prefix is identical to v1/T-031, and posterior draws at the stopped approximation are new.",
        f"Observed stopping iterations: {counts.get('observed_n_iterations_min')}-{counts.get('observed_n_iterations_max')} per cell; settled cells {counts.get('settled_cells')}/{counts['cells_complete']}; "
        "`elbo_trace.csv` contains the deterministic per-cell grid `sorted(set(range(0, n, 100)) | {n-1})` for each recorded stopping `n`.",
        "",
        "## Pre-registered smoothing decision",
        "",
        f"- **Decision:** `{decision['decision']}`; `smoothing_applied={str(decision['smoothing_applied']).lower()}`; `model_change_applied={str(decision['model_change_applied']).lower()}`.",
        f"- **Triggers:** `{', '.join(decision['trigger_names']) if decision['trigger_names'] else 'none'}`; trigger_class `{', '.join(decision['trigger_class']) if decision['trigger_class'] else 'none'}`.",
        f"- **Rule thresholds:** boundary primary tolerance `{ev['boundary_primary_tol']}` (`|m|<=tol` near boundary), concentration `{ev['boundary_concentration_frac']}`, "
        f"ELBO tail window `{decision['rule']['elbo_tail_window']}` / relative tolerance `{ev['elbo_tail_rel_tol']}` / block size `{ev['elbo_block_size']}` / max blocks `{ev['elbo_max_blocks']}` / two consecutive checkpoints `{ev['elbo_settle_consecutive']}` (n range `{ev['elbo_min_n']}-{ev['elbo_max_n']}`).",
        f"- **Evidence:** {ev['elbo_cells']} ELBO cells, max final tail_rel_change `{ev['elbo_max_tail_rel_change']}`, nonfinite/length failures `{ev['elbo_nonfinite_or_length_cells']}`, unsettled cells `{ev['elbo_tail_not_settled_cells']}`; "
        f"{ev['boundary_rows']} boundary rows, {ev['cap_active_boundary_rows']} cap-active row(s), max frac_active `{ev['cap_active_max_frac_active']}`, max frac_near_boundary `{ev['cap_active_max_frac_near_boundary']}`; "
        f"MAP cap-active configs `{ev['map_cap_active_configs']}` with n_at_transform_boundary `{ev['map_n_at_transform_boundary']}` and n_nonfinite_jac_l2 `{ev['map_nonfinite_jac_l2']}`; "
        f"{ev['nuts_rows']} sealed NUTS rows, {ev['nuts_cap_active_rows']} cap-active.",
        f"- **Rationale:** {decision['rationale']}",
        "- **Explicit statement:** no src/config/model smoothing was applied; smoothing is a compared model change requiring a separate amendment/task.",
        "",
        "## Cap-active vs structurally cap-inactive components",
        "",
        f"- Cap-active boundary rows: {counts['cap_active_boundary_rows']} (stocks `seasonal_reg_on` yearly `fs_0`, 472 groups, `lam=1/366`); cap-inactive structural rows: {counts['cap_inactive_boundary_rows']} with explicit reasons (`cap_inactive_reason`).",
        "- Frozen-config note: `smart_home/config.py:82` sets `main.loss_factor=0.0`, so smart-home `main` is structurally cap-inactive (the brief's 1.0 refers to `regularised`, which is not in the fixed panel); no config edit.",
        "",
        "## Boundary summary (20 rows)",
        "",
        "| tag | component | cap_active | margin_status | frac_active | frac_near_boundary | n_groups | n_draws |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in boundary:
        lines.append(
            f"| `{_cell_str(row['tag'])}` | `{_cell_str(row['component'])}` | "
            f"`{_cell_str(row['cap_active'])}` | `{_cell_str(row['margin_status'])}` | "
            f"`{_cell_str(row['frac_active'])}` | "
            f"`{_cell_str(row['frac_near_boundary'])}` | "
            f"`{_cell_str(row['n_groups'])}` | `{_cell_str(row['n_draws'])}` |"
        )
    lines += [
        "",
        "## ELBO summary (10 rows)",
        "",
        "| tag | n_iterations | n_blocks | first_settled_block | final_elbo | monotonicity_fraction | tail_rel_change | finite | settled_flag | converged_flag | elbo_flag |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in elbo:
        lines.append(
            f"| `{_cell_str(row['tag'])}` | `{_cell_str(row['n_iterations'])}` | "
            f"`{_cell_str(row['n_blocks'])}` | `{_cell_str(row['first_settled_block'])}` | "
            f"`{_cell_str(row['final_elbo'])}` | "
            f"`{_cell_str(row['monotonicity_fraction'])}` | "
            f"`{_cell_str(row['tail_rel_change'])}` | "
            f"`{_cell_str(row['finite'])}` | `{_cell_str(row['settled_flag'])}` | "
            f"`{_cell_str(row['converged_flag'])}` | `{_cell_str(row['elbo_flag'])}` |"
        )
    lines += [
        "",
        "## NUTS diagnostics summary (34 rows: 24 ^GSPC sources + 2 distinct temperature sources + 8 synthetic target cells)",
        "",
        "All sealed NUTS rows are **cap-inactive** (`cap_active=false`) with explicit reasons; 24/24 ^GSPC sources are under-mixed (0 usable under the strict gate), "
        "the 2 distinct temperature sources are well mixed on the thresholds, and 8/8 synthetic target cells are cap-inactive and not usable under the strict gate. "
        "No cap-active real-target NUTS fit exists; a full NUTS target refit (9,962-21,725 parameters per cell) is out of budget. "
        "`cap_active_nuts_gap` is recorded on every row.",
        "",
        "## MAP-gradient summary (4 config rows, sealed T-024 map_multistart; no new MAP fits)",
        "",
        "| config | cells | starts | selected jac_l2 q50 | converged jac_l2 q50 | all jac_l2 q50 | n_at_transform_boundary | n_nonfinite_jac_l2 | cap_active_config |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in map_rows:
        lines.append(
            f"| `{_cell_str(row['config'])}` | `{_cell_str(row['cells'])}` | "
            f"`{_cell_str(row['starts'])}` | "
            f"`{_cell_str(row['selected_jac_l2_q50'])}` | "
            f"`{_cell_str(row['converged_jac_l2_q50'])}` | "
            f"`{_cell_str(row['all_jac_l2_q50'])}` | "
            f"`{_cell_str(row['n_at_transform_boundary'])}` | "
            f"`{_cell_str(row['n_nonfinite_jac_l2'])}` | "
            f"`{_cell_str(row['cap_active_config'])}` |"
        )
    lines += [
        "",
        "## Gaps and limitations",
        "",
        "- Existing NUTS diagnostics are cap-inactive (no cap-active real-target NUTS fit; no cap-attributable NUTS mixing claim).",
        "- Mean-field diagonal ADVI is an approximation, not a NUTS posterior; `converged_flag` is a mechanical ELBO block-settling flag only. The reported final `tail_rel_change` is conditioned on the sequential stopping rule (two consecutive passing checkpoints over up to 29 block endpoints); stopping reduces but does not eliminate optional-stopping/selection bias and is not an unbiased convergence estimate.",
        "- One fixed origin/split panel; cells and pooled draw x group pairs are dependent and descriptive only; no full-panel, seed-distribution or significance claim.",
        "- The v1 bundle in `failure_evidence_v1/` remains `failure_requires_amendment` on `elbo_tail_not_settled`; this repair changes only the pre-registered ADVI iteration schedule/completion rule and keeps the v1 thresholds/window/formula unchanged. No smoothing or seasonal-potential model change was applied or compared.",
        (
            "- No smoothing comparison was run; the pre-registered rule triggered (`failure_requires_amendment`), so no smoothing conclusion is drawn, no smoothing was applied, and this does not validate the piecewise potential."
            if decision["decision"] == "failure_requires_amendment"
            else "- No smoothing comparison was run; `smoothing_not_required` means the unchanged pre-registered rule did not trigger under the repair protocol on this fixed panel, not that the piecewise potential is validated or that smoothing is never needed."
        ),
        "- No calibration/coverage/CRPS/PIT/sharpness/interval-validity/covariance/accuracy/significance/selection/causal/section-11/new-confirmation/paper claim is made; raw payloads/results trees are gitignored/machine-local.",
        "",
        "## Files and reproduction",
        "",
        "| file | sha256 |",
        "|---|---|",
    ]
    for name, digest in sorted(manifest["files"].items()):
        if name in ("DESIGN.md", "DESIGN.sha256") or name in BUNDLE_TABLES:
            lines.append(f"| `{name}` | `{digest}` |")
    lines += [
        f"| `MANIFEST.json` | `{manifest_sha}` |",
        "| `failure_evidence_v1/` | preserved v1 bundle (pinned: v1 DESIGN `d47f6b8b…`, v1 MANIFEST `0db74ef6…`, 14 files, v1 `SHA256SUMS` 13/13) |",
        "",
        "```bash",
        "uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --preflight",
        "uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --plan",
        "uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --run --resume",
        "uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --collect",
        "uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --check",
        "```",
        "",
        "`--check` verifies the DESIGN sidecar, preserved v1 failure-evidence pins, frozen input hashes, counts/accounting, deterministic table recomputation when the results tree is present, "
        "decision rule/threshold/stopping wiring, and the MANIFEST/SHA256SUMS fixed point; it exits non-zero naming the row/cell on mismatch and never writes the results tree.",
        "",
    ]
    return "\n".join(lines)


def collect(
    results_root: Path | None = None,
    bundle_dir: Path | None = None,
    *,
    run_command: str | None = None,
    preflight_path: Path | None = None,
    verify_frozen: bool = True,
) -> dict:
    root = Path(results_root) if results_root is not None else _default_results_root()
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    if verify_frozen:
        design_sha = design_digest()
        _verify_v1_evidence(bundle)
        _verify_frozen_inputs(
            check_sealed=True,
            check_data=True,
            check_source=True,
            check_temp=True,
            check_t022=True,
            check_disk=False,
            check_active=False,
        )
        # Verify the task results caches/snapshots if present.
        if (root / "source_cache").exists() or (root / "temp_cache").exists():
            _verify_caches_ready(root)
        pre_path = root / "input_snapshots_pre.json"
        post_path = root / "input_snapshots_post.json"
        if pre_path.exists() and post_path.exists():
            pre = common.load_json(pre_path)
            post = common.load_json(post_path)
            if pre != post:
                raise SystemExit("Refusing to collect: input snapshots pre/post differ")
            current = _input_snapshots(root)
            if current != pre:
                raise SystemExit(
                    "Refusing to collect: frozen read-only inputs changed vs snapshot"
                )
    else:
        design_sha = design_digest()
    plan = build_plan()
    tables = build_tables(root, plan)
    bundle.mkdir(parents=True, exist_ok=True)
    for name in ("DESIGN.md", "DESIGN.sha256"):
        if not (bundle / name).exists():
            src = BUNDLE_DIR / name
            if src.resolve() != (bundle / name).resolve() and src.exists():
                shutil.copyfile(src, bundle / name)
    _atomic_write_csv(bundle / "cells.csv", tables["cells"], CELLS_COLUMNS)
    _atomic_write_csv(bundle / "elbo_summary.csv", tables["elbo_summary"], ELBO_SUMMARY_COLUMNS)
    _atomic_write_csv(bundle / "elbo_trace.csv", tables["elbo_trace"], ELBO_TRACE_COLUMNS)
    _atomic_write_csv(bundle / "boundary_summary.csv", tables["boundary"], BOUNDARY_COLUMNS)
    _atomic_write_csv(bundle / "map_gradient_summary.csv", tables["map_gradient"], MAP_GRADIENT_COLUMNS)
    _atomic_write_csv(bundle / "nuts_diagnostics_summary.csv", tables["nuts"], NUTS_COLUMNS)
    _atomic_write_json(bundle / "smoothing_decision.json", tables["decision"])
    _atomic_write_csv(bundle / "protocol_gaps.csv", tables["gaps"], GAPS_COLUMNS)
    _atomic_write_csv(bundle / "failures.csv", tables["failures"], FAILURE_COLUMNS)
    if run_command:
        context_path = root / "run_context.json"
        context = common.load_json(context_path) if context_path.exists() else {}
        context["command"] = run_command
        _atomic_write_json(context_path, context)
    manifest = _manifest_payload(
        root, bundle, plan, tables, design_sha, verify_frozen=verify_frozen
    )
    if run_command:
        manifest["command"] = run_command
    _atomic_write_json(bundle / "MANIFEST.json", manifest)
    manifest_sha = _sha256(bundle / "MANIFEST.json")
    readme = _readme_text(manifest, tables, manifest_sha)
    (bundle / "README.md").write_text(readme, encoding="utf-8")
    lines = []
    for path in sorted(bundle.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha256(path)}  {path.name}")
    (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[collect] bundle {bundle} | decision {tables['decision']['decision']} | "
        f"MANIFEST sha256 {manifest_sha}"
    )
    if tables["decision"]["decision"] != "smoothing_not_required":
        raise SystemExit(
            "STOP BLOCKED: smoothing decision "
            f"{tables['decision']['decision']} triggers="
            f"{tables['decision']['trigger_names']} smallest_decision="
            f"{tables['decision']['smallest_decision']}"
        )
    return manifest


# ---------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------


def _compare_table_rows(
    committed: list[dict],
    fresh: list[dict],
    *,
    table: str,
    key_fields: tuple[str, ...],
    errors: list[str],
) -> None:
    def key(row):
        return tuple(str(row.get(field, "")) for field in key_fields)

    committed_by_key = {key(row): row for row in committed}
    fresh_by_key = {key(row): row for row in fresh}
    if set(committed_by_key) != set(fresh_by_key):
        missing = sorted(set(fresh_by_key) - set(committed_by_key))
        extra = sorted(set(committed_by_key) - set(fresh_by_key))
        if missing:
            errors.append(f"{table} missing row(s): {missing[:5]}")
        if extra:
            errors.append(f"{table} unexpected row(s): {extra[:5]}")
    for k in sorted(set(committed_by_key) & set(fresh_by_key)):
        left = committed_by_key[k]
        right = fresh_by_key[k]
        for column in sorted(set(left) | set(right)):
            if _cell_str(left.get(column, "")) != _cell_str(right.get(column, "")):
                errors.append(
                    f"{table} row {k}: {column} {left.get(column)!r} != "
                    f"{right.get(column)!r}"
                )
                break


def _validate_committed_tables(
    manifest: dict,
    tables: dict,
    plan: dict,
    errors: list[str],
) -> None:
    expected_tags = [cell["tag"] for cell in plan["cells"]]
    cells = tables["cells"]
    if [row.get("tag") for row in cells] != expected_tags:
        errors.append(
            f"cells.csv tag order/set differs from planned cells: "
            f"{[row.get('tag') for row in cells][:3]} != {expected_tags[:3]}"
        )
    for cell, row in zip(plan["cells"], cells):
        tag = cell["tag"]
        if row.get("tag") != tag:
            continue
        for field in ("inference_method", "inference_class"):
            val = str(row.get(field, "")).lower()
            if any(forbidden in val for forbidden in FORBIDDEN_LABELS):
                errors.append(
                    f"cells.csv row {tag}: forbidden label in {field}={val!r}"
                )
        for field, value in (
            ("study", cell["study"]),
            ("origin_or_split", cell["origin_or_split"]),
            ("config", cell["config"]),
            ("target_seed", str(cell["target_seed"])),
            ("source_seed", str(cell["source_seed"])),
            ("source_stem", cell["source_stem"]),
            ("temp_stem", cell["temp_stem"]),
            ("inference_method", EXPECTED_INFERENCE_METHOD),
            ("inference_class", EXPECTED_INFERENCE_CLASS),
            ("n_draws", str(ADVI_SAMPLES)),
        ):
            if str(row.get(field)) != str(value):
                errors.append(
                    f"cells.csv row {tag}: {field} {row.get(field)!r} != {value!r}"
                )
                break
        expected_active = ";".join(cell["cap_active_components"])
        if str(row.get("cap_active_components", "")) != expected_active:
            errors.append(
                f"cells.csv row {tag}: cap_active_components "
                f"{row.get('cap_active_components')!r} != {expected_active!r}"
            )
        expected_groups = str(cell["cap_active_groups"])
        if str(row.get("cap_active_groups", "")) != expected_groups:
            errors.append(
                f"cells.csv row {tag}: cap_active_groups "
                f"{row.get('cap_active_groups')!r} != {expected_groups!r}"
            )
        for field in ("manifest_sha256", "diagnostics_sha256"):
            val = str(row.get(field, ""))
            if len(val) != 64 or any(ch not in "0123456789abcdef" for ch in val):
                errors.append(f"cells.csv row {tag}: invalid {field}")

    elbo = tables["elbo_summary"]
    if [row.get("tag") for row in elbo] != expected_tags:
        errors.append("elbo_summary.csv tag order/set differs from planned cells")
    elbo_by_tag: dict[str, dict] = {}
    for row in elbo:
        tag = row.get("tag", "?")
        elbo_by_tag[tag] = row
        n_iter = _int_or_none(row.get("n_iterations"))
        n_blocks = _int_or_none(row.get("n_blocks"))
        block_size = _int_or_none(row.get("block_size"))
        max_blocks = _int_or_none(row.get("max_blocks"))
        settle_consecutive = _int_or_none(row.get("settle_consecutive"))
        valid_n = bool(
            n_iter is not None
            and ADVI_MIN_N <= n_iter <= ADVI_MAX_N
            and n_iter % ADVI_BLOCK_SIZE == 0
        )
        if not valid_n:
            errors.append(
                f"elbo_summary.csv row {tag}: n_iterations "
                f"{row.get('n_iterations')!r} not a valid multiple of "
                f"{ADVI_BLOCK_SIZE} in [{ADVI_MIN_N}, {ADVI_MAX_N}]"
            )
        if n_iter is not None and n_blocks != n_iter // ADVI_BLOCK_SIZE:
            errors.append(
                f"elbo_summary.csv row {tag}: n_blocks {row.get('n_blocks')!r} "
                f"!= n_iterations // {ADVI_BLOCK_SIZE}"
            )
        if block_size != ADVI_BLOCK_SIZE:
            errors.append(
                f"elbo_summary.csv row {tag}: block_size "
                f"{row.get('block_size')!r} != {ADVI_BLOCK_SIZE}"
            )
        if max_blocks != ADVI_MAX_BLOCKS:
            errors.append(
                f"elbo_summary.csv row {tag}: max_blocks "
                f"{row.get('max_blocks')!r} != {ADVI_MAX_BLOCKS}"
            )
        if settle_consecutive != ADVI_SETTLE_CONSECUTIVE:
            errors.append(
                f"elbo_summary.csv row {tag}: settle_consecutive "
                f"{row.get('settle_consecutive')!r} != {ADVI_SETTLE_CONSECUTIVE}"
            )
        if str(row.get("tail_rel_tol")) != repr(ELBO_TAIL_REL_TOL) and str(
            row.get("tail_rel_tol")
        ) != str(ELBO_TAIL_REL_TOL):
            errors.append(
                f"elbo_summary.csv row {tag}: tail_rel_tol "
                f"{row.get('tail_rel_tol')!r} != {ELBO_TAIL_REL_TOL!r}"
            )
        if str(row.get("tail_window")) != str(ELBO_TAIL_WINDOW):
            errors.append(
                f"elbo_summary.csv row {tag}: tail_window "
                f"{row.get('tail_window')!r} != {ELBO_TAIL_WINDOW}"
            )
        finite_val = str(row.get("finite")).lower()
        if finite_val not in ("true", "false"):
            errors.append(f"elbo_summary.csv row {tag}: invalid finite flag")
        finite = finite_val == "true"
        elbo_flag = str(row.get("elbo_flag", ""))
        expected_flag = (
            "nonfinite" if not finite
            else ("length_mismatch" if not valid_n else "ok")
        )
        if elbo_flag != expected_flag:
            errors.append(
                f"elbo_summary.csv row {tag}: elbo_flag {elbo_flag!r} != "
                f"expected {expected_flag!r}"
            )
        settled_flag = str(row.get("settled_flag")).lower() == "true"
        converged_flag = str(row.get("converged_flag")).lower() == "true"
        try:
            history = json.loads(row.get("settle_checkpoint_history", ""))
        except Exception:  # noqa: BLE001
            history = None
        if not isinstance(history, list):
            errors.append(
                f"elbo_summary.csv row {tag}: settle_checkpoint_history not a JSON list"
            )
            history = []
        if n_blocks is not None and len(history) != n_blocks:
            errors.append(
                f"elbo_summary.csv row {tag}: checkpoint history length "
                f"{len(history)} != n_blocks {n_blocks}"
            )
        first_stop_block = None
        for idx, rec in enumerate(history, start=1):
            if not isinstance(rec, dict) or int(rec.get("block", -1)) != idx:
                errors.append(
                    f"elbo_summary.csv row {tag}: checkpoint history block "
                    f"{idx} malformed"
                )
                break
            rec_rel = _float_or_none(rec.get("tail_rel_change"))
            rec_finite = bool(rec.get("finite"))
            rec_passed = bool(rec.get("passed"))
            expected_passed = bool(
                rec_finite and rec_rel is not None and rec_rel <= ELBO_TAIL_REL_TOL
            )
            if rec_passed != expected_passed:
                errors.append(
                    f"elbo_summary.csv row {tag}: checkpoint block {idx} passed "
                    f"{rec_passed} != expected {expected_passed}"
                )
            if (
                idx >= 2
                and history[idx - 2].get("passed")
                and history[idx - 1].get("passed")
                and first_stop_block is None
            ):
                first_stop_block = idx
        expected_settled = bool(
            valid_n
            and first_stop_block is not None
            and n_blocks is not None
            and first_stop_block == n_blocks
        )
        if settled_flag != expected_settled:
            errors.append(
                f"elbo_summary.csv row {tag}: settled_flag {settled_flag} != "
                f"expected {expected_settled} (first stop block {first_stop_block})"
            )
        expected_converged = bool(finite and elbo_flag == "ok" and settled_flag)
        if converged_flag != expected_converged:
            errors.append(
                f"elbo_summary.csv row {tag}: converged_flag {converged_flag} != "
                f"expected {expected_converged}"
            )
        if settled_flag:
            if _int_or_none(row.get("first_settled_block")) != first_stop_block:
                errors.append(
                    f"elbo_summary.csv row {tag}: first_settled_block "
                    f"{row.get('first_settled_block')!r} != {first_stop_block}"
                )
            if (
                _int_or_none(row.get("first_settled_iteration"))
                != (first_stop_block or 0) * ADVI_BLOCK_SIZE
            ):
                errors.append(
                    f"elbo_summary.csv row {tag}: first_settled_iteration mismatch"
                )
        else:
            if str(row.get("first_settled_block", "")).strip() not in ("", "None"):
                errors.append(
                    f"elbo_summary.csv row {tag}: first_settled_block must be blank "
                    "when unsettled"
                )
            if str(row.get("first_settled_iteration", "")).strip() not in ("", "None"):
                errors.append(
                    f"elbo_summary.csv row {tag}: first_settled_iteration must be blank "
                    "when unsettled"
                )
        if history:
            last_rel = _float_or_none(history[-1].get("tail_rel_change"))
            row_rel = _float_or_none(row.get("tail_rel_change"))
            if (
                last_rel is not None
                and row_rel is not None
                and not math.isclose(last_rel, row_rel, rel_tol=1e-12, abs_tol=1e-15)
            ):
                errors.append(
                    f"elbo_summary.csv row {tag}: tail_rel_change {row_rel!r} "
                    f"!= last checkpoint {last_rel!r}"
                )

    traces = tables["elbo_trace"]
    expected_trace_keys: list[tuple[str, str]] = []
    for tag in expected_tags:
        row = elbo_by_tag.get(tag, {})
        n_iter = _int_or_none(row.get("n_iterations"))
        if n_iter is not None and n_iter > 0:
            for idx in elbo_checkpoint_indices(n_iter):
                expected_trace_keys.append((tag, str(idx)))
    trace_keys = [(row.get("tag"), row.get("iteration")) for row in traces]
    if trace_keys != expected_trace_keys:
        for i, (left, right) in enumerate(zip(trace_keys, expected_trace_keys)):
            if left != right:
                errors.append(
                    f"elbo_trace.csv row {i}: {left} != expected {right}"
                )
                break
        else:
            extra = trace_keys[len(expected_trace_keys):]
            if extra:
                errors.append(
                    f"elbo_trace.csv unexpected row(s) e.g. {extra[:3]}"
                )
            else:
                errors.append(
                    f"elbo_trace.csv row count/order mismatch ({len(trace_keys)} "
                    f"vs {len(expected_trace_keys)})"
                )

    for cell, cell_row in zip(plan["cells"], cells):
        tag = cell["tag"]
        if cell_row.get("tag") != tag:
            continue
        elbo_row = elbo_by_tag.get(tag, {})
        if _int_or_none(cell_row.get("n_iterations")) != _int_or_none(
            elbo_row.get("n_iterations")
        ):
            errors.append(
                f"cells.csv row {tag}: n_iterations does not match elbo_summary.csv"
            )
        if _int_or_none(cell_row.get("elbo_n_iterations")) != _int_or_none(
            elbo_row.get("n_iterations")
        ):
            errors.append(
                f"cells.csv row {tag}: elbo_n_iterations does not match elbo_summary.csv"
            )
        if _int_or_none(cell_row.get("elbo_n_blocks")) != _int_or_none(
            elbo_row.get("n_blocks")
        ):
            errors.append(
                f"cells.csv row {tag}: elbo_n_blocks does not match elbo_summary.csv"
            )
        if _float_or_none(cell_row.get("elbo_final")) != _float_or_none(
            elbo_row.get("final_elbo")
        ):
            errors.append(
                f"cells.csv row {tag}: elbo_final does not match elbo_summary.csv"
            )
        if _float_or_none(cell_row.get("elbo_tail_rel_change")) != _float_or_none(
            elbo_row.get("tail_rel_change")
        ):
            errors.append(
                f"cells.csv row {tag}: elbo_tail_rel_change does not match elbo_summary.csv"
            )
        for cfield, efield in (
            ("elbo_finite", "finite"),
            ("elbo_converged_flag", "converged_flag"),
        ):
            if str(cell_row.get(cfield)).lower() != str(elbo_row.get(efield)).lower():
                errors.append(
                    f"cells.csv row {tag}: {cfield} does not match elbo_summary.csv"
                )

    boundary = tables["boundary"]
    if len(boundary) != EXPECTED_BOUNDARY_ROWS:
        errors.append(
            f"boundary_summary.csv rows {len(boundary)} != {EXPECTED_BOUNDARY_ROWS}"
        )
    expected_boundary_keys = [
        (cell["tag"], comp["component"])
        for cell in plan["cells"]
        for comp in cell["components"]
    ]
    actual_boundary_keys = [
        (row.get("tag"), row.get("component")) for row in boundary
    ]
    if actual_boundary_keys != expected_boundary_keys:
        for i, (left, right) in enumerate(
            zip(actual_boundary_keys, expected_boundary_keys)
        ):
            if left != right:
                errors.append(
                    f"boundary_summary.csv row {i}: cell/component {left} != {right}"
                )
                break
        else:
            errors.append("boundary_summary.csv tag/component order mismatch")
    for row in boundary:
        tag = row.get("tag", "?")
        comp = row.get("component", "?")
        cap_active = str(row.get("cap_active")).lower() == "true"
        if cap_active and row.get("margin_status") != "ok":
            errors.append(
                f"boundary_summary.csv row {tag}:{comp}: cap-active margin_status "
                f"{row.get('margin_status')!r} != 'ok'"
            )
        if str(row.get("margin_status")) in ("", "None", "nan"):
            errors.append(
                f"boundary_summary.csv row {tag}:{comp}: missing margin_status"
            )
        for flag in ("cap_active",):
            if str(row.get(flag)).lower() not in ("true", "false"):
                errors.append(
                    f"boundary_summary.csv row {tag}:{comp}: invalid {flag}"
                )

    map_rows = tables["map_gradient"]
    if [row.get("config") for row in map_rows] != list(STOCKS_CONFIGS):
        errors.append("map_gradient_summary.csv config order/set mismatch")
    for row in map_rows:
        config = row.get("config", "?")
        if str(row.get("source_table_sha256")) != FROZEN_MAP_DIAG_SHA:
            errors.append(
                f"map_gradient_summary.csv row {config}: source_table_sha256 mismatch"
            )
        if str(row.get("source_manifest_sha256")) != FROZEN_MAP_MANIFEST_SHA:
            errors.append(
                f"map_gradient_summary.csv row {config}: source_manifest_sha256 mismatch"
            )

    nuts_rows = tables["nuts"]
    if len(nuts_rows) != 24 + 2 + 8:
        errors.append(
            f"nuts_diagnostics_summary.csv rows {len(nuts_rows)} != 34"
        )
    group_counts = {}
    for row in nuts_rows:
        group_counts[row.get("group")] = group_counts.get(row.get("group"), 0) + 1
        key = row.get("group", "?") + ":" + str(
            row.get("labels", row.get("origin_or_split", "?"))
        )
        if str(row.get("cap_active")).lower() != "false":
            errors.append(
                f"nuts_diagnostics_summary.csv row {key}: cap_active must be false"
            )
        if not str(row.get("cap_active_nuts_gap", "")).strip():
            errors.append(
                f"nuts_diagnostics_summary.csv row {key}: cap_active_nuts_gap missing"
            )
        if str(row.get("cap_inactive_reason", "")).strip() in ("", "None"):
            errors.append(
                f"nuts_diagnostics_summary.csv row {key}: cap_inactive_reason missing"
            )
    if group_counts.get("gsps_source_nuts") != 24:
        errors.append(
            f"nuts_diagnostics_summary.csv gsps_source_nuts rows "
            f"{group_counts.get('gsps_source_nuts')} != 24"
        )
    if group_counts.get("temperature_source_nuts") != 2:
        errors.append(
            f"nuts_diagnostics_summary.csv temperature_source_nuts rows "
            f"{group_counts.get('temperature_source_nuts')} != 2"
        )
    if group_counts.get("mechanism_target_nuts") != 8:
        errors.append(
            f"nuts_diagnostics_summary.csv mechanism_target_nuts rows "
            f"{group_counts.get('mechanism_target_nuts')} != 8"
        )

    # Decision wiring/threshold check: recompute from committed tables.
    decision = tables["decision"]
    expected_rule = {
        "boundary_primary_tol": BOUNDARY_PRIMARY_TOL,
        "boundary_concentration_frac": BOUNDARY_CONCENTRATION_FRAC,
        "elbo_tail_window": ELBO_TAIL_WINDOW,
        "elbo_tail_rel_tol": ELBO_TAIL_REL_TOL,
        "elbo_block_size": ADVI_BLOCK_SIZE,
        "elbo_max_blocks": ADVI_MAX_BLOCKS,
        "elbo_settle_consecutive": ADVI_SETTLE_CONSECUTIVE,
        "elbo_min_n": ADVI_MIN_N,
        "elbo_max_n": ADVI_MAX_N,
    }
    rule = decision.get("rule", {})
    for key, expected in expected_rule.items():
        recorded = rule.get(key)
        if recorded != expected:
            errors.append(
                f"smoothing_decision.json rule.{key} {recorded!r} != "
                f"pre-registered {expected!r}"
            )
    if decision.get("smoothing_applied") is not False:
        errors.append("smoothing_decision.json smoothing_applied must be false")
    if decision.get("model_change_applied") is not False:
        errors.append(
            "smoothing_decision.json model_change_applied must be false"
        )
    if decision.get("decision") not in (
        "smoothing_not_required",
        "failure_requires_amendment",
    ):
        errors.append(
            f"smoothing_decision.json decision {decision.get('decision')!r} invalid"
        )
    recomputed = evaluate_smoothing_decision(
        cells, elbo, boundary, map_rows, nuts_rows
    )
    if recomputed["decision"] != decision.get("decision"):
        errors.append(
            f"smoothing_decision.json decision {decision.get('decision')!r} != "
            f"recomputed {recomputed['decision']!r}"
        )
    if recomputed["trigger_names"] != decision.get("trigger_names"):
        errors.append(
            "smoothing_decision.json trigger_names differ from recomputed rule"
        )
    for key in (
        "elbo_max_tail_rel_change",
        "cap_active_max_frac_active",
        "cap_active_max_frac_near_boundary",
        "map_n_at_transform_boundary",
        "map_nonfinite_jac_l2",
        "nuts_cap_active_rows",
        "elbo_cells_n_iterations",
        "elbo_cells_n_blocks",
    ):
        if decision.get("evidence", {}).get(key) != recomputed["evidence"].get(key):
            errors.append(
                f"smoothing_decision.json evidence.{key} differs from recomputed "
                "evidence (threshold/decision wiring mismatch)"
            )
    expected_trace_total = len(expected_trace_keys)
    if manifest.get("counts", {}).get("cells_complete") != PLANNED_CELLS:
        errors.append("MANIFEST.json counts.cells_complete mismatch")
    if manifest.get("counts", {}).get("boundary_rows") != EXPECTED_BOUNDARY_ROWS:
        errors.append("MANIFEST.json counts.boundary_rows mismatch")
    if manifest.get("counts", {}).get("elbo_trace_rows") != expected_trace_total:
        errors.append(
            f"MANIFEST.json counts.elbo_trace_rows "
            f"{manifest.get('counts', {}).get('elbo_trace_rows')} != {expected_trace_total}"
        )
    if manifest.get("counts", {}).get("nuts_rows") != 34:
        errors.append("MANIFEST.json counts.nuts_rows mismatch")
    if manifest.get("counts", {}).get("cap_active_boundary_rows") != EXPECTED_CAP_ACTIVE_ROWS:
        errors.append("MANIFEST.json counts.cap_active_boundary_rows mismatch")
    if len(manifest.get("seed_cells", [])) != PLANNED_CELLS:
        errors.append("MANIFEST.json seed_cells count mismatch")
    if not manifest.get("non_claims"):
        errors.append("MANIFEST.json non_claims missing")


def check(
    bundle_dir: Path | None = None,
    results_root: Path | None = None,
    *,
    verify_frozen: bool = True,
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
        errors.append(
            "SHA256SUMS file list mismatch"
            + (f"; unlisted={missing}" if missing else "")
            + (f"; missing={extra}" if extra else "")
        )
    for name, expected in sorted(sums.items()):
        path = bundle / name
        if not path.exists():
            errors.append(f"SHA256SUMS file missing: {name}")
            continue
        actual = _sha256(path)
        if actual != expected:
            errors.append(
                f"SHA256SUMS mismatch for {name} ({actual} != {expected})"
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
    design_file = bundle / "DESIGN.md"
    sidecar_file = bundle / "DESIGN.sha256"
    if not design_file.exists() or not sidecar_file.exists():
        errors.append("bundle DESIGN.md or DESIGN.sha256 missing")
    else:
        actual_design = _sha256(design_file)
        stored = sidecar_file.read_text(encoding="utf-8").strip().split()[0]
        if actual_design != stored:
            errors.append(
                f"bundle DESIGN.md does not match DESIGN.sha256 "
                f"({actual_design} != {stored})"
            )
        if manifest.get("design", {}).get("sha256") != actual_design:
            errors.append("MANIFEST.json design.sha256 mismatch")
        if actual_design != FROZEN_DESIGN_SHA:
            errors.append(
                f"bundle DESIGN.md sha256 {actual_design} != frozen {FROZEN_DESIGN_SHA}"
            )
        actual_sidecar = _sha256(sidecar_file)
        if actual_sidecar != FROZEN_DESIGN_SIDECAR_SHA:
            errors.append(
                f"bundle DESIGN.sha256 sha256 {actual_sidecar} != frozen "
                f"{FROZEN_DESIGN_SIDECAR_SHA}"
            )
    archive = bundle / V1_EVIDENCE_DIR_NAME
    v1_info = None
    if verify_frozen or archive.exists():
        try:
            v1_info = _verify_v1_evidence(bundle)
        except SystemExit as exc:
            errors.append(str(exc))
    if verify_frozen and v1_info is not None:
        recorded_v1 = manifest.get("v1_failure_evidence", {})
        for key in (
            "path", "design_sha256", "sidecar_sha256", "manifest_sha256",
            "sums_sha256", "files", "sums_entries", "v1_decision", "v1_trigger",
        ):
            if recorded_v1.get(key) != v1_info.get(key):
                errors.append(
                    f"MANIFEST.json v1_failure_evidence.{key} "
                    f"{recorded_v1.get(key)!r} != verified {v1_info.get(key)!r}"
                )
    if verify_frozen:
        design_digest()
        info = _verify_frozen_inputs(
            check_sealed=True,
            check_data=True,
            check_source=True,
            check_temp=True,
            check_t022=True,
            check_disk=False,
            check_active=False,
        )
        inputs = manifest.get("inputs", {})
        expected_inputs = [
            ("stocks_config", "sha256", info["config_sha256"]),
            (
                "confirmation_origins_csv",
                "sha256",
                info["origins"]["sha256"],
            ),
            (
                "confirmation_manifest_json",
                "sha256",
                info["confirmation"]["manifest_sha256"],
            ),
            (
                "confirmation_cells_csv",
                "sha256",
                info["confirmation"]["cells_sha256"],
            ),
            (
                "section11_manifest_json",
                "sha256",
                info["section11"]["manifest_sha256"],
            ),
            (
                "section11_diagnostics_csv",
                "sha256",
                info["section11"]["diagnostics_sha256"],
            ),
            (
                "section11_smart_home_manifest_json",
                "sha256",
                info["section11_smart_home"]["manifest_sha256"],
            ),
            (
                "section11_smart_home_diagnostics_csv",
                "sha256",
                info["section11_smart_home"]["diagnostics_sha256"],
            ),
            (
                "mechanism_manifest_json",
                "sha256",
                info["mechanism"]["manifest_sha256"],
            ),
            (
                "mechanism_diagnostics_csv",
                "sha256",
                info["mechanism"]["diagnostics_sha256"],
            ),
            ("mechanism_report_md", "sha256", info["mechanism"]["report_sha256"]),
            (
                "map_multistart_manifest_json",
                "sha256",
                info["map_multistart"]["manifest_sha256"],
            ),
            (
                "map_multistart_start_diagnostics_csv",
                "sha256",
                info["map_multistart"]["start_diagnostics_sha256"],
            ),
            (
                "map_multistart_anomalies_csv",
                "sha256",
                info["map_multistart"]["anomalies_sha256"],
            ),
            (
                "posterior_predictive_design_md",
                "sha256",
                info["posterior_predictive"]["design_sha256"],
            ),
            (
                "posterior_predictive_manifest_json",
                "sha256",
                info["posterior_predictive"]["manifest_sha256"],
            ),
            (
                "covariance_evaluation_manifest_json",
                "sha256",
                info["covariance"]["covariance_evaluation_manifest_sha256"],
            ),
            (
                "covariance_comparison_design_md",
                "sha256",
                info["covariance"]["covariance_comparison_design_sha256"],
            ),
            ("data_tree", "digest", info["data_tree"]["digest"]),
            (
                "t022_data",
                "digest",
                info["t022_data"]["digest"],
            ),
        ]
        for section, field, expected in expected_inputs:
            recorded = inputs.get(section, {}).get(field)
            if recorded != expected:
                errors.append(
                    f"MANIFEST.json inputs.{section}.{field} {recorded!r} != "
                    f"actual frozen {expected!r}"
                )
        if inputs.get("design", {}).get("sha256") != info["design"]["sha256"]:
            errors.append("MANIFEST.json inputs.design.sha256 mismatch")
        if inputs.get("source_triple", {}).get("files") != FROZEN_SOURCE_DIGESTS:
            errors.append("MANIFEST.json inputs.source_triple.files mismatch")
        if inputs.get("temp_traces", {}).get("files") != FROZEN_TEMP_DIGESTS:
            errors.append("MANIFEST.json inputs.temp_traces.files mismatch")
    else:
        expected_constants = [
            ("design", "sha256", FROZEN_DESIGN_SHA),
            ("stocks_config", "sha256", FROZEN_CONFIG_SHA),
            ("confirmation_origins_csv", "sha256", FROZEN_ORIGINS_SHA),
            ("confirmation_manifest_json", "sha256", FROZEN_CONFIRMATION_MANIFEST_SHA),
            ("confirmation_cells_csv", "sha256", FROZEN_CONFIRMATION_CELLS_SHA),
            ("section11_manifest_json", "sha256", FROZEN_SECTION11_MANIFEST_SHA),
            ("section11_diagnostics_csv", "sha256", FROZEN_SECTION11_DIAG_SHA),
            ("section11_smart_home_manifest_json", "sha256", FROZEN_SECTION11_SMART_HOME_MANIFEST_SHA),
            ("section11_smart_home_diagnostics_csv", "sha256", FROZEN_SECTION11_SMART_HOME_DIAG_SHA),
            ("mechanism_manifest_json", "sha256", FROZEN_MECHANISM_MANIFEST_SHA),
            ("mechanism_diagnostics_csv", "sha256", FROZEN_MECHANISM_DIAG_SHA),
            ("mechanism_report_md", "sha256", FROZEN_MECHANISM_REPORT_SHA),
            ("map_multistart_manifest_json", "sha256", FROZEN_MAP_MANIFEST_SHA),
            ("map_multistart_start_diagnostics_csv", "sha256", FROZEN_MAP_DIAG_SHA),
            ("map_multistart_anomalies_csv", "sha256", FROZEN_MAP_ANOMALIES_SHA),
            ("posterior_predictive_design_md", "sha256", FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SHA),
            ("posterior_predictive_manifest_json", "sha256", FROZEN_POSTERIOR_PREDICTIVE_MANIFEST_SHA),
            ("covariance_evaluation_manifest_json", "sha256", FROZEN_COVARIANCE_EVALUATION_MANIFEST_SHA),
            ("covariance_comparison_design_md", "sha256", FROZEN_COVARIANCE_DESIGN_SHA),
            ("data_tree", "digest", FROZEN_DATA_DIGEST),
            ("t022_data", "digest", FROZEN_T022_DATA_DIGEST),
        ]
        for section, field, expected in expected_constants:
            recorded = manifest.get("inputs", {}).get(section, {}).get(field)
            if recorded is None:
                errors.append(
                    f"MANIFEST.json inputs missing {section}.{field}"
                )
            elif recorded != expected:
                errors.append(
                    f"MANIFEST.json inputs.{section}.{field} {recorded!r} != "
                    f"frozen {expected!r}"
                )
        if manifest.get("design", {}).get("sidecar_sha256") != FROZEN_DESIGN_SIDECAR_SHA:
            errors.append("MANIFEST.json design.sidecar_sha256 mismatch")
    try:
        tables = {
            "cells": _read_csv_rows(bundle / "cells.csv"),
            "elbo_summary": _read_csv_rows(bundle / "elbo_summary.csv"),
            "elbo_trace": _read_csv_rows(bundle / "elbo_trace.csv"),
            "boundary": _read_csv_rows(bundle / "boundary_summary.csv"),
            "map_gradient": _read_csv_rows(bundle / "map_gradient_summary.csv"),
            "nuts": _read_csv_rows(bundle / "nuts_diagnostics_summary.csv"),
            "decision": common.load_json(bundle / "smoothing_decision.json"),
            "gaps": _read_csv_rows(bundle / "protocol_gaps.csv"),
            "failures": _read_csv_rows(bundle / "failures.csv"),
        }
    except Exception as exc:  # noqa: BLE001 - report unreadable bundle
        raise SystemExit(f"check failed: cannot read committed tables: {exc}")
    # Header checks for failures.csv.
    failures_header, _ = _read_csv_table(bundle / "failures.csv")
    if failures_header != FAILURE_COLUMNS:
        errors.append(
            f"failures.csv header {failures_header} != {FAILURE_COLUMNS}"
        )
    plan = build_plan()
    _validate_committed_tables(manifest, tables, plan, errors)
    readme_path = bundle / "README.md"
    if not readme_path.exists():
        errors.append("README.md missing")
    else:
        expected_readme = _readme_text(manifest, tables, manifest_sha)
        if readme_path.read_text(encoding="utf-8") != expected_readme:
            errors.append("README.md differs from regenerated text")
    results_tree_present = root.exists() and any(
        cell_paths(root, cell["tag"])["manifest"].exists() for cell in plan["cells"]
    )
    cells_checked = 0
    recomputed = False
    if results_tree_present:
        try:
            fresh = build_tables(root, plan)
            recomputed = True
        except Exception as exc:  # noqa: BLE001 - record recomputation failure
            errors.append(str(exc))
            fresh = None
        if fresh is not None:
            _compare_table_rows(
                tables["cells"], fresh["cells"], table="cells.csv",
                key_fields=("tag",), errors=errors,
            )
            _compare_table_rows(
                tables["elbo_summary"], fresh["elbo_summary"],
                table="elbo_summary.csv", key_fields=("tag",), errors=errors,
            )
            _compare_table_rows(
                tables["elbo_trace"], fresh["elbo_trace"],
                table="elbo_trace.csv", key_fields=("tag", "iteration"),
                errors=errors,
            )
            _compare_table_rows(
                tables["boundary"], fresh["boundary"],
                table="boundary_summary.csv",
                key_fields=("tag", "component"), errors=errors,
            )
            _compare_table_rows(
                tables["map_gradient"], fresh["map_gradient"],
                table="map_gradient_summary.csv", key_fields=("config",),
                errors=errors,
            )
            _compare_table_rows(
                tables["nuts"], fresh["nuts"],
                table="nuts_diagnostics_summary.csv",
                key_fields=("group", "labels"), errors=errors,
            )
            _compare_table_rows(
                tables["gaps"], fresh["gaps"], table="protocol_gaps.csv",
                key_fields=("gap_id",), errors=errors,
            )
            if fresh["decision"] != tables["decision"]:
                errors.append(
                    "smoothing_decision.json differs from recomputed decision "
                    f"(decision={tables['decision'].get('decision')!r})"
                )
            for cell in plan["cells"]:
                tag = cell["tag"]
                if not cell_complete(root, cell):
                    errors.append(f"results tree missing/incomplete cell {tag}")
                    continue
                cells_checked += 1
            pre_path = root / "input_snapshots_pre.json"
            post_path = root / "input_snapshots_post.json"
            if pre_path.exists() and post_path.exists():
                pre = common.load_json(pre_path)
                post = common.load_json(post_path)
                if pre != post:
                    errors.append("input_snapshots_pre/post differ")
                if verify_frozen:
                    current = _input_snapshots(root)
                    if current != pre:
                        errors.append("frozen read-only inputs changed vs snapshot")
            if manifest.get("counts", {}).get("cells_complete") != cells_checked:
                errors.append(
                    f"MANIFEST.json counts.cells_complete "
                    f"{manifest.get('counts', {}).get('cells_complete')} != "
                    f"{cells_checked}"
                )
    if errors:
        raise SystemExit("check failed: " + "; ".join(errors[:20]))
    return {
        "ok": True,
        "manifest_sha256": manifest_sha,
        "results_tree_present": bool(results_tree_present),
        "tables_recomputed_from_results": bool(recomputed),
        "cells_checked": cells_checked,
        "elbo_summary_rows": len(tables["elbo_summary"]),
        "elbo_trace_rows": len(tables["elbo_trace"]),
        "boundary_rows": len(tables["boundary"]),
        "map_gradient_rows": len(tables["map_gradient"]),
        "nuts_rows": len(tables["nuts"]),
        "decision": tables["decision"].get("decision"),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="verify frozen inputs and gates")
    mode.add_argument("--plan", action="store_true", help="write deterministic plan JSON + manifest")
    mode.add_argument("--run", action="store_true", help="fit the 10 diagnostic cells (resumable)")
    mode.add_argument("--collect", action="store_true", help="write the thin seasonal_diagnostics bundle")
    mode.add_argument("--check", action="store_true", help="verify the committed bundle")
    ap.add_argument("--resume", action="store_true", help="skip complete cells (default)")
    ap.add_argument("--plan-dir", type=Path, default=None)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--preflight-out", type=Path, default=None)
    ap.add_argument("--run-command", type=str, default=None)
    ap.add_argument("--tags", nargs="*", default=None, help="planned-cell subset for pilot/smoke only")
    ap.add_argument("--max-new-cells", type=int, default=None)
    ap.add_argument("--progress-file", type=Path, default=None)
    ap.add_argument("--progressbar", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.preflight:
        out = args.preflight_out or (_default_artifact_dir() / "preflight.json")
        payload = run_preflight(out_path=out)
        print(f"[preflight] {payload['status']} -> {out}")
        return
    if args.plan:
        write_plan(out_dir=args.plan_dir)
        return
    if args.run:
        code = run(
            results_root=args.results_root,
            tags=args.tags,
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
            f"tables_recomputed={result['tables_recomputed_from_results']} "
            f"cells_checked={result['cells_checked']} "
            f"decision={result['decision']}"
        )
        return


if __name__ == "__main__":
    main()
