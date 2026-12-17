# ruff: noqa: N999
"""Calibration and uncertainty diagnostic stage (T-037 / PLAN P2-1, PROTOCOL §12).

    python fixed_case_studies/stocks/16_calibration.py --preflight
    python fixed_case_studies/stocks/16_calibration.py --plan
    python fixed_case_studies/stocks/16_calibration.py --build
    python fixed_case_studies/stocks/16_calibration.py --collect
    python fixed_case_studies/stocks/16_calibration.py --check

Pre-registered diagnostic-only design:
``fixed_case_studies/calibration/DESIGN.md`` + ``DESIGN.sha256``.
Post-hoc stored-artifact analysis only: no fit, sampler (ADVI/MAP/NUTS),
source/target refit, alternative approximation, data fetch, network, GPU/HPC,
results-tree write or model/src/config/frozen/protocol edit.  Only the
pre-registered 10-cell mean-field ADVI ``posterior_predictive`` panel is
scored with proper probabilistic scores; the 114 ``map_residual_heuristic``
MAP payloads are verified and accounted but never scored, per the sealed
section11 non-claims.  See DESIGN.md for every frozen formula, threshold,
guard, stratum, contrast and non-claim.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

STAGE = "calibration"
ANALYSIS_ID = "calibration_analysis"
STUDY = "stocks+smart_home"
TASK_ID = "T-037"
BASE_SHA = "32bdaadc1a474ee92df0a2462778abf8a98a07ff"
BRANCH = "work/T-037-p21-calibration"
DESIGN_PATH_REL = "fixed_case_studies/calibration/DESIGN.md"
DESIGN_SIDECAR_REL = "fixed_case_studies/calibration/DESIGN.sha256"

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCKS_DIR = Path(__file__).resolve().parent
FIXED_DIR = Path(__file__).resolve().parents[1]
STAGE_PATH = Path(__file__).resolve()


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
DEFAULT_STOCKS_RESULTS_ROOT = (
    MAIN_WORKTREE / ".pi" / "state" / "worktrees" / "T-021"
    / "fixed_case_studies" / "stocks" / "results" / "confirmation"
)
DEFAULT_SMART_HOME_RESULTS_ROOT = (
    MAIN_WORKTREE / ".pi" / "state" / "worktrees" / "T-022"
    / "fixed_case_studies" / "smart_home" / "results" / "main"
)
DEFAULT_POSTERIOR_RESULTS_ROOT = (
    MAIN_WORKTREE / ".pi" / "state" / "worktrees" / "T-031"
    / "fixed_case_studies" / "stocks" / "results" / "posterior_predictive"
)
DEFAULT_COVARIANCE_RESULTS_ROOT = (
    MAIN_WORKTREE / ".pi" / "state" / "worktrees" / "T-034"
    / "fixed_case_studies" / "stocks" / "results" / "covariance_evaluation"
)
ARTIFACT_DIR = MAIN_WORKTREE / ".pi" / "artifacts" / "tasks" / TASK_ID
LEDGER_EXPERIMENTS_PATH = MAIN_WORKTREE / ".pi" / "state" / "EXPERIMENTS.jsonl"

# Pre-registered design pins (frozen before any statistic).
FROZEN_DESIGN_SHA = "875c1dfbd3f39b3fa9b2a422e43fece627cabc4d0475e6b171eac06ff83dead8"
FROZEN_DESIGN_SIDECAR_SHA = (
    "89ccff147f9cec2510a8cf4c68fcd29d4478780a250309908d63788e6c52dca6"
)

# Frozen input pins (fixed_case_studies-relative keys; task brief / sealed bundles).
FROZEN_PINS = {
    "stocks/config.py": "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52",
    "protocol/CONFIRMATION_ORIGINS.csv": "ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0",
    "protocol/CONFIRMATION_ORIGINS.sha256": "3e447a982a614ddb37e4b9716f96bc7f9c651dbe06a3adf59c0a506ff636329d",
    "confirmation/MANIFEST.json": "8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5",
    "confirmation/cells.csv": "ef13c1ce94310831dafe4da39e040798509fbb35021706fba59cff7729158562",
    "section11/MANIFEST.json": "c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc",
    "section11/index.csv": "132ef476a855ca4cff511693b6a179fac73101f80b9d974e6f7f827d39398752",
    "section11/diagnostics.csv": "40beb725b93426d662283d4042ec46444f6a206953cea8c2026cbf3a9e75d34b",
    "section11/requirements.csv": "03390d6796aa15c0e00173533028d8021e9c88816dfe7b0dcc673891921df597",
    "section11_smart_home/MANIFEST.json": "a4134ece9292c981933cde21ac5848ada4e02891a2d25d669d66f2ba45b480df",
    "section11_smart_home/index.csv": "465ce7ffb2411d02da7ff13db39d9480a39108edbef53de8161d82eaf1d2a8bf",
    "section11_smart_home/diagnostics.csv": "d1e9e1455f0f22dbf99d3d4547b84e83a5be0d316ace340ec1107de20c90b08c",
    "posterior_predictive/MANIFEST.json": "3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476",
    "posterior_predictive/DESIGN.md": "4581f3c71bf9067f307789d7396b77510edece2d03d8af6894eb8275f1549632",
    "posterior_predictive/DESIGN.sha256": "17b01aad4820b09be9ee5721874eb4d2d8e1372583e0af8b3dca713ff51b3339",
    "posterior_predictive/index.csv": "72b60f0a68152c53f75654f66d458f418ac5a43f2af25ce114e64d118f235fe2",
    "repeated_seeds/MANIFEST.json": "f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3",
    "repeated_seeds/DESIGN.md": "10f0996772771fbc880e85c86c3ddf8512af53431ab65987275403fc62638c3b",
    "covariance_evaluation/MANIFEST.json": "3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f",
    "covariance_comparison/DESIGN.md": "3d6d30d0f129a2dc360538287e8944fbb4df408d4df79ec3f95327ab9450ba11",
    "covariance_comparison/DESIGN.sha256": "caeb17349b72bd666356b55e81acb99f8a3d886ad19df09591f0445af25b50e5",
    "mechanism/summary/MANIFEST.json": "28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77",
    "map_multistart/MANIFEST.json": "64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3",
    "negative_control/MANIFEST.json": "5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d",
    "negative_transfer/MANIFEST.json": "0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3",
    "four_arm/MANIFEST.json": "a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1",
    "seasonal_diagnostics/MANIFEST.json": "14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238",
    "parametric_sensitivity/MANIFEST.json": "0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb",
}

COMMITTED_OPTIONAL_FILES = (
    "confirmation/paired_confirmation.csv",
    "confirmation/paired_confirmation__transfer_only__target_only.csv",
    "covariance_evaluation/cells.csv",
    "covariance_evaluation/classification.csv",
    "covariance_evaluation/paired_summary.csv",
    "covariance_evaluation/paired_summary.json",
    "covariance_evaluation/protocol_gaps.csv",
    "repeated_seeds/summary_by_config.csv",
    "repeated_seeds/per_origin_summary.csv",
    "repeated_seeds/smart_home_seed_variability.csv",
)

SEALED_BUNDLE_SPECS = (
    ("confirmation", 11),
    ("section11", 8),
    ("section11_smart_home", 9),
    ("map_multistart", 16),
    ("historical" + "_provenance", 21),
    ("negative_control", 14),
    ("repeated_seeds", 9),
    ("posterior_predictive", 8),
    ("negative_transfer", 11),
    ("four_arm", 9),
    ("covariance_evaluation", 13),
    ("seasonal_diagnostics", 13),
    ("parametric_sensitivity", 11),
    ("reaudit", 46),
)

LEVELS = (0.50, 0.80, 0.90, 0.95)
PRIMARY_LEVEL = 0.95
HORIZON_BINS = (
    ("1-30", 1, 30),
    ("31-90", 31, 90),
    ("91-180", 91, 180),
    ("181-365", 181, 365),
)
PIT_BUCKETS = 10
PIT_EXPECTED = 1.0 / PIT_BUCKETS
MIN_DRAWS = 2
MIN_N_POINTS = 10
MIN_PAIRED_UNITS = 2
KDE_BANDWIDTH_CONST = 1.06
KDE_MIN_BANDWIDTH = 1e-9
KDE_MIN_DENSITY = 1e-12
ZERO_TOLERANCE = 0.0
MIN_FREE_BYTES = 3 * 1024**3
ACTIVE_EXPERIMENT_STATUSES = ("queued", "running", "collecting", "requeue_requested")

EXPECTED_STOCKS_SECTION11 = 96
EXPECTED_SMART_HOME_SECTION11 = 18
EXPECTED_POSTERIOR_PREDICTIVE = 10
EXPECTED_CELLS = 124
EXPECTED_FILES = 248
EXPECTED_CANONICAL = 116
EXPECTED_SCORED_CELLS = 10
EXPECTED_SCORED_CANONICAL = 8
EXPECTED_NOT_SCORED = 114
EXPECTED_DUPLICATES = 8
EXPECTED_OPTIONAL_COVARIANCE_CELLS = 48
EXPECTED_OPTIONAL_REPEATED_SEED_CELLS = 288

STOCKS_CONFIGS = ("seasonal_reg_on", "no_transfer", "transfer_only", "target_only")
SMART_HOME_CONFIGS = ("main", "no_transfer")
SMART_HOME_SPLITS = ("primary", "origin_apr", "origin_jul")
SMART_HOME_SEEDS = ("42", "20240816", "7")
TRANSFER_CONFIGS = {"seasonal_reg_on", "transfer_only", "main"}
FINALIST_PAIRS = (
    ("seasonal_reg_on", "no_transfer"),
    ("transfer_only", "target_only"),
)
SMART_HOME_PAIR = ("main", "no_transfer")

REQUIRED_PROTOCOL_GAPS = (
    "map_heuristic_non_scoring_resolution",
    "map_heuristic_interval_calibration",
    "category_3_probabilistic_baseline_absent",
    "category_6_covariance_capable_source_absent",
    "posterior_predictive_partial_panel",
    "mean_field_advi_no_convergence",
    "no_nuts_target_posterior",
    "primary_origin_apr_duplicate",
    "interval_seed_replicates",
    "negative_transfer_other_origins",
    "source_approximation_interval",
    "calibration_scope",
    "no_paper_claims",
)

FORMULAS = {
    "interval": (
        "equal-tailed predictive interval: q_low=quantile(x,(1-level)/2), "
        "q_high=quantile(x,1-(1-level)/2), numpy method='linear'; "
        "covered = q_low <= y <= q_high inclusive; width = q_high - q_low"
    ),
    "coverage": (
        "empirical_coverage = mean(covered indicator) over defined points; "
        "overconfidence_delta = nominal_level - empirical_coverage "
        "(positive = overconfident)"
    ),
    "sharpness": (
        "width distribution over defined points: mean, median, q25, q75 "
        "(numpy method='linear')"
    ),
    "crps": (
        "sorted x_(1)<=...<=x_(M): CRPS = (1/M)*sum_i |x_i-y| - "
        "(1/M^2)*sum_i (2*i-M-1)*x_(i), i=1..M"
    ),
    "log_score": (
        "Gaussian KDE, bw=max(1.06*sd(x,ddof=1)*M^(-1/5),1e-12); "
        "f(y)=(1/M)*sum_i phi((y-x_i)/bw)/bw; log_score=ln f(y)"
    ),
    "pit": (
        "mid-rank PIT u=(#{x_i<y}+0.5*#{x_i==y})/M; 10 equal-width buckets "
        "k=min(floor(u*10),9); descriptive bucket proportions and "
        "max/mean absolute deviation from 0.1; no p-value"
    ),
    "negative_transfer_delta": (
        "delta_metric = metric(negative-transfer stratum pooled points) - "
        "metric(non-negative stratum pooled points)"
    ),
    "paired_transfer_contrast": (
        "per-series metric difference d_s = metric_transfer(s) - "
        "metric_comparator(s); report mean/median/q25/q75 and sign counts"
    ),
}

THRESHOLDS = {
    "nominal_levels": list(LEVELS),
    "primary_level": PRIMARY_LEVEL,
    "horizon_bins": [{"label": label, "lo": lo, "hi": hi} for label, lo, hi in HORIZON_BINS],
    "pit_buckets": PIT_BUCKETS,
    "min_draws": MIN_DRAWS,
    "min_n_points": MIN_N_POINTS,
    "min_paired_units": MIN_PAIRED_UNITS,
    "kde_bandwidth_constant": KDE_BANDWIDTH_CONST,
    "kde_min_bandwidth": KDE_MIN_BANDWIDTH,
    "kde_min_density": KDE_MIN_DENSITY,
    "zero_variance_tolerance": ZERO_TOLERANCE,
    "expected_cells": EXPECTED_CELLS,
    "expected_files": EXPECTED_FILES,
    "expected_canonical_distinct_sets": EXPECTED_CANONICAL,
    "expected_scored_cells": EXPECTED_SCORED_CELLS,
    "expected_scored_canonical_sets": EXPECTED_SCORED_CANONICAL,
    "expected_not_scored_cells": EXPECTED_NOT_SCORED,
    "expected_duplicate_cells": EXPECTED_DUPLICATES,
}

GUARDS = {
    "point": (
        "nonfinite (any draw/truth) -> all undefined + excluded; "
        "insufficient_draws (M<2) -> undefined + excluded; "
        "zero_variance (max-min==0) -> flag, coverage/width/CRPS/PIT defined, "
        "log score undefined; horizon_out_of_range (h not in 1..365) -> "
        "excluded; alignment_mismatch -> excluded + counted"
    ),
    "log_score": (
        "undefined (blank+flagged) when sd<=0 (zero_variance), "
        "bw<1e-9 (bandwidth_below_threshold), non-finite density/truth "
        "(nonfinite), f(y)<1e-12 (density_below_threshold), or M<2"
    ),
    "crps": (
        "undefined (blank+flagged) when M<2 or non-finite; zero variance "
        "defined CRPS=|x-y|; CRPS<-1e-12 flagged negative_crps and blank"
    ),
    "aggregate": (
        "MIN_N_POINTS=10 defined points per aggregate stratum; "
        "MIN_PAIRED_UNITS=2 for paired/negative-transfer contrasts; below "
        "the minimum metrics are blank and flagged insufficient_n, counts "
        "always reported; no imputation"
    ),
    "class_gate": (
        "only posterior_predictive / vi_meanfield / "
        "usable_for_interval_scores=true / includes_observation_noise=true "
        "cells are scored; map_residual_heuristic / map_point / "
        "usable_for_interval_scores=false cells are refused for scoring and "
        "recorded as accounted_not_scored_artifact_class"
    ),
}

DEPENDENCE_NOTE = (
    "descriptive only; points share one fitted model and overlapping "
    "horizons/dates; series are dependent; no independence assumption, "
    "CI, significance or multiplicity claim"
)

NON_CLAIMS = [
    "no full-panel posterior-predictive calibration",
    "descriptive only; no calibrated-interval validity claim",
    "no NUTS-posterior or VI-convergence claim; mean-field diagonal ADVI approximation",
    "MAP map_residual_heuristic draws are not posterior predictives and are not scored",
    "no covariance or joint-vs-marginal claim (T-034 no_empirical_claim)",
    "no probabilistic baseline claim (category 3 absent)",
    "no covariance-capable source claim (category 6 absent; 0/24 usable NUTS stock sources)",
    "no accuracy, significance, multiplicity, causal, selection, ranking, re-scoring, seed-distribution, new-confirmation, paper or CLAIMS.json claim",
    "smart-home results are retrospective/illustrative",
]


class CalibrationError(RuntimeError):
    """A frozen input, artifact-class gate or bundle check failed."""


def _fail(message: str):
    raise SystemExit(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if math.isnan(v):
            return ""
        if v == 0.0:
            return "0.0"
        return repr(v)
    return str(value)


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_fmt(row.get(col, "")) for col in columns])


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _commit_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or "unknown"


def _disk_free_bytes(path: Path) -> int:
    target = path if path.exists() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    return int(shutil.disk_usage(target).free)


def _active_experiments(ledger_path: Path) -> list[tuple[str, str]]:
    if not ledger_path.exists():
        return []
    latest: dict[str, dict] = {}
    with ledger_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("kind") == "experiment" and rec.get("id"):
                latest[rec["id"]] = rec
    return sorted(
        (eid, str(rec.get("status")))
        for eid, rec in latest.items()
        if rec.get("status") in ACTIVE_EXPERIMENT_STATUSES
    )


# ---------------------------------------------------------------------------
# Paths and frozen input verification
# ---------------------------------------------------------------------------


def _paths(
    *,
    fixed_dir: Path | None = None,
    config_path: Path | None = None,
    origins_path: Path | None = None,
    origins_sidecar: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    section11_smart_home_dir: Path | None = None,
    posterior_predictive_dir: Path | None = None,
    repeated_seeds_dir: Path | None = None,
    covariance_evaluation_dir: Path | None = None,
    covariance_comparison_dir: Path | None = None,
    mechanism_dir: Path | None = None,
    stocks_results_root: Path | None = None,
    smart_home_results_root: Path | None = None,
    posterior_results_root: Path | None = None,
    covariance_results_root: Path | None = None,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
    bundle_dir: Path | None = None,
    artifact_dir: Path | None = None,
    plan_dir: Path | None = None,
    experiments_path: Path | None = None,
) -> dict:
    fd = Path(fixed_dir) if fixed_dir is not None else FIXED_DIR
    art = Path(artifact_dir) if artifact_dir is not None else ARTIFACT_DIR
    d = {
        "fixed_dir": fd,
        "config_path": Path(config_path) if config_path is not None else fd / "stocks" / "config.py",
        "origins_path": Path(origins_path) if origins_path is not None else fd / "protocol" / "CONFIRMATION_ORIGINS.csv",
        "origins_sidecar": Path(origins_sidecar) if origins_sidecar is not None else fd / "protocol" / "CONFIRMATION_ORIGINS.sha256",
        "confirmation_dir": Path(confirmation_dir) if confirmation_dir is not None else fd / "confirmation",
        "section11_dir": Path(section11_dir) if section11_dir is not None else fd / "section11",
        "section11_smart_home_dir": Path(section11_smart_home_dir) if section11_smart_home_dir is not None else fd / "section11_smart_home",
        "posterior_predictive_dir": Path(posterior_predictive_dir) if posterior_predictive_dir is not None else fd / "posterior_predictive",
        "repeated_seeds_dir": Path(repeated_seeds_dir) if repeated_seeds_dir is not None else fd / "repeated_seeds",
        "covariance_evaluation_dir": Path(covariance_evaluation_dir) if covariance_evaluation_dir is not None else fd / "covariance_evaluation",
        "covariance_comparison_dir": Path(covariance_comparison_dir) if covariance_comparison_dir is not None else fd / "covariance_comparison",
        "mechanism_dir": Path(mechanism_dir) if mechanism_dir is not None else fd / "mechanism" / "summary",
        "stocks_results_root": Path(stocks_results_root) if stocks_results_root is not None else DEFAULT_STOCKS_RESULTS_ROOT,
        "smart_home_results_root": Path(smart_home_results_root) if smart_home_results_root is not None else DEFAULT_SMART_HOME_RESULTS_ROOT,
        "posterior_results_root": Path(posterior_results_root) if posterior_results_root is not None else DEFAULT_POSTERIOR_RESULTS_ROOT,
        "covariance_results_root": Path(covariance_results_root) if covariance_results_root is not None else DEFAULT_COVARIANCE_RESULTS_ROOT,
        "design_path": Path(design_path) if design_path is not None else fd / "calibration" / "DESIGN.md",
        "design_sidecar": Path(design_sidecar) if design_sidecar is not None else fd / "calibration" / "DESIGN.sha256",
        "bundle_dir": Path(bundle_dir) if bundle_dir is not None else fd / "calibration",
        "artifact_dir": art,
        "plan_dir": Path(plan_dir) if plan_dir is not None else art / "plan",
        "experiments_path": Path(experiments_path) if experiments_path is not None else LEDGER_EXPERIMENTS_PATH,
    }
    return d


def _pin_path(paths: dict, key: str) -> Path:
    return paths["fixed_dir"] / key


def verify_design(paths: dict) -> tuple[str, str]:
    design = paths["design_path"]
    sidecar = paths["design_sidecar"]
    if not design.is_file():
        _fail(f"DESIGN missing: {design}")
    if not sidecar.is_file():
        _fail(f"DESIGN sidecar missing: {sidecar}")
    design_sha = sha256_file(design)
    sidecar_text = sidecar.read_text(encoding="utf-8").strip()
    parts = sidecar_text.split()
    if not parts:
        _fail(f"DESIGN sidecar empty: {sidecar}")
    if parts[0] != design_sha:
        _fail(
            "DESIGN.sha256 mismatch: sidecar says "
            f"{parts[0]} but {design} is {design_sha}"
        )
    if design_sha != FROZEN_DESIGN_SHA:
        _fail(
            f"DESIGN sha mismatch: expected frozen {FROZEN_DESIGN_SHA}, got {design_sha}"
        )
    sidecar_sha = sha256_file(sidecar)
    if sidecar_sha != FROZEN_DESIGN_SIDECAR_SHA:
        _fail(
            "DESIGN.sha256 sidecar sha mismatch: expected "
            f"{FROZEN_DESIGN_SIDECAR_SHA}, got {sidecar_sha}"
        )
    return design_sha, sidecar_sha


def verify_pins(paths: dict, verify_frozen: bool = True, pins: dict | None = None) -> dict:
    expected = dict(FROZEN_PINS if pins is None else pins)
    observed = {}
    for key, want in expected.items():
        path = _pin_path(paths, key)
        if not path.is_file():
            _fail(f"frozen input missing: {key} ({path})")
        digest = sha256_file(path)
        observed[key] = digest
        if verify_frozen and digest != want:
            _fail(f"frozen input sha mismatch: {key} expected {want}, got {digest}")
    origins = paths["origins_path"]
    oside = paths["origins_sidecar"]
    if not origins.is_file() or not oside.is_file():
        _fail("CONFIRMATION_ORIGINS.csv or its .sha256 sidecar missing")
    os_first = oside.read_text(encoding="utf-8").strip().split()
    if not os_first or os_first[0] != sha256_file(origins):
        _fail("CONFIRMATION_ORIGINS.sha256 does not match CONFIRMATION_ORIGINS.csv")
    ppd = paths["posterior_predictive_dir"]
    if not (ppd / "DESIGN.md").is_file() or not (ppd / "DESIGN.sha256").is_file():
        _fail("posterior_predictive/DESIGN.md or sidecar missing")
    sp = (ppd / "DESIGN.sha256").read_text(encoding="utf-8").strip().split()
    if not sp or sp[0] != sha256_file(ppd / "DESIGN.md"):
        _fail("posterior_predictive/DESIGN.sha256 does not match DESIGN.md")
    ccd = paths["covariance_comparison_dir"]
    if not (ccd / "DESIGN.md").is_file() or not (ccd / "DESIGN.sha256").is_file():
        _fail("covariance_comparison/DESIGN.md or sidecar missing")
    sp = (ccd / "DESIGN.sha256").read_text(encoding="utf-8").strip().split()
    if not sp or sp[0] != sha256_file(ccd / "DESIGN.md"):
        _fail("covariance_comparison/DESIGN.sha256 does not match DESIGN.md")
    return observed


def _bundle_dir_for(paths: dict, name: str) -> Path:
    if name == "mechanism/summary":
        return paths["mechanism_dir"]
    if name == "reaudit":
        return paths["fixed_dir"] / "reaudit"
    return paths["fixed_dir"] / name


def verify_sealed_bundles(
    paths: dict,
    specs: tuple[tuple[str, int], ...] | None = None,
    sealed_bundle_dirs: dict[str, Path] | None = None,
) -> dict:
    specs = SEALED_BUNDLE_SPECS if specs is None else specs
    out = {}
    for name, expected_count in specs:
        bdir = (
            Path(sealed_bundle_dirs[name])
            if sealed_bundle_dirs is not None and name in sealed_bundle_dirs
            else _bundle_dir_for(paths, name)
        )
        sums = bdir / "SHA256SUMS"
        if not sums.is_file():
            _fail(f"sealed bundle {name}: missing SHA256SUMS ({sums})")
        entries = []
        for line in sums.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if "  " not in line:
                _fail(f"sealed bundle {name}: malformed SHA256SUMS line {line!r}")
            want, rel = line.split("  ", 1)
            entries.append((want, rel))
        if len(entries) != expected_count:
            _fail(
                f"sealed bundle {name}: SHA256SUMS entry count {len(entries)} "
                f"!= expected {expected_count}"
            )
        for want, rel in entries:
            candidates = [bdir / rel, paths["fixed_dir"].parent / rel, paths["fixed_dir"] / rel]
            target = next((c for c in candidates if c.is_file()), None)
            if target is None:
                _fail(f"sealed bundle {name}: listed file missing: {rel}")
            got = sha256_file(target)
            if got != want:
                _fail(
                    f"sealed bundle {name}: sha mismatch for {rel}: "
                    f"expected {want}, got {got}"
                )
        out[name] = {"entries": len(entries), "dir": str(bdir)}
    return out


# ---------------------------------------------------------------------------
# Cell census loading and retained payload verification
# ---------------------------------------------------------------------------


def _parse_shape(text: str) -> list[int]:
    if not text:
        return []
    try:
        val = json.loads(text)
    except json.JSONDecodeError:
        val = eval(text, {"__builtins__": {}}, {})  # trusted bundle format
    return [int(x) for x in val]


def _class_a_flags(cell: dict) -> bool:
    return (
        cell["label"] == "posterior_predictive"
        and cell["inference_class"] == "vi_meanfield"
        and cell["inference_method"] == "advi"
        and cell["usable_for_interval_scores"] is True
        and cell["includes_observation_noise"] is True
    )


def load_cells(paths: dict) -> list[dict]:
    """Build the 124-cell census from committed index rows (no statistic)."""
    cells: list[dict] = []

    sec11_index = paths["section11_dir"] / "index.csv"
    if not sec11_index.is_file():
        _fail("section11/index.csv missing")
    _, s11_rows = _read_csv(sec11_index)
    if len(s11_rows) != 336:
        _fail(f"section11/index.csv rows {len(s11_rows)} != 336")
    by_role: dict[str, list[dict]] = {}
    for r in s11_rows:
        by_role.setdefault(r["role"], []).append(r)
    if {k: len(v) for k, v in by_role.items()} != {
        "per_horizon_errors": 96,
        "predictive_draws": 96,
        "source_posterior": 96,
        "transferred_prior": 48,
    }:
        _fail("section11/index.csv role census mismatch")
    ph_by_tag = {r["tag"]: r for r in by_role["per_horizon_errors"]}
    pd_by_tag = {r["tag"]: r for r in by_role["predictive_draws"]}
    if set(ph_by_tag) != set(pd_by_tag):
        _fail("section11/index.csv predictive/per_horizon tag sets differ")
    if len({r["origin"] for r in by_role["predictive_draws"]}) != 24:
        _fail("section11/index.csv expected 24 origins")
    if {r["config"] for r in by_role["predictive_draws"]} != set(STOCKS_CONFIGS):
        _fail("section11/index.csv config set mismatch")
    origins_rows = _read_csv(paths["origins_path"])[1]
    if len(origins_rows) != 24:
        _fail("CONFIRMATION_ORIGINS.csv expected 24 origins")
    expected_origins = {r["origin"] for r in origins_rows if "origin" in r}
    actual_origins = {r["origin"] for r in by_role["predictive_draws"]}
    if len(expected_origins) != 24 or actual_origins != expected_origins:
        _fail("section11 origins differ from CONFIRMATION_ORIGINS.csv")
    for pd in by_role["predictive_draws"]:
        tag = pd["tag"]
        ph = ph_by_tag[tag]
        if pd["label"] != "map_residual_heuristic" or pd["inference_class"] != "map_point":
            _fail(f"section11 cell {tag} is not labelled map_residual_heuristic/map_point")
        cells.append(
            {
                "cell_id": tag, "tag": tag, "panel": "section11_stocks",
                "source_bundle": "section11", "study": "stocks",
                "artifact_class": "map_residual_heuristic",
                "origin_or_split": pd["origin"], "config": pd["config"],
                "target_seed": pd["target_seed"], "source_seed": pd["source_seed"],
                "label": pd["label"], "inference_method": "mapx",
                "inference_class": pd["inference_class"],
                "usable_for_interval_scores": False,
                "includes_observation_noise": False,
                "n_draws": int(pd["draws"] or _parse_shape(pd["shape"])[0]),
                "shape": _parse_shape(pd["shape"]),
                "predictive_draws_path": paths["stocks_results_root"] / pd["path"],
                "per_horizon_errors_path": paths["stocks_results_root"] / ph["path"],
                "predictive_draws_sha256": pd["sha256"],
                "per_horizon_errors_sha256": ph["sha256"],
                "per_horizon_rows": int(_parse_shape(ph["shape"])[0]) if _parse_shape(ph["shape"]) else 0,
                "is_canonical": True, "duplicate_of": "", "canonical_cell_id": tag,
                "role": "canonical", "status": "accounted_not_scored_artifact_class",
            }
        )

    sh_index = paths["section11_smart_home_dir"] / "index.csv"
    if not sh_index.is_file():
        _fail("section11_smart_home/index.csv missing")
    _, sh_rows = _read_csv(sh_index)
    if len(sh_rows) != 63:
        _fail(f"section11_smart_home/index.csv rows {len(sh_rows)} != 63")
    sh_role: dict[str, list[dict]] = {}
    for r in sh_rows:
        sh_role.setdefault(r["role"], []).append(r)
    if {k: len(v) for k, v in sh_role.items()} != {
        "per_horizon_errors": 18, "predictive_draws": 18,
        "source_posterior": 18, "transferred_prior": 9,
    }:
        _fail("section11_smart_home/index.csv role census mismatch")
    sh_ph = {r["tag"]: r for r in sh_role["per_horizon_errors"]}
    sh_pd = {r["tag"]: r for r in sh_role["predictive_draws"]}
    if set(sh_ph) != set(sh_pd):
        _fail("section11_smart_home/index.csv predictive/per_horizon tag sets differ")
    sh_expected = {
        (c, s, seed) for c in SMART_HOME_CONFIGS
        for s in SMART_HOME_SPLITS for seed in SMART_HOME_SEEDS
    }
    sh_actual = {(r["config"], r["origin"], r["target_seed"]) for r in sh_role["predictive_draws"]}
    if sh_actual != sh_expected:
        _fail("section11_smart_home/index.csv cell grid mismatch")
    sh_by_key = {(r["config"], r["origin"], r["target_seed"]): r for r in sh_role["predictive_draws"]}
    sh_ph_by_key = {(r["config"], r["origin"], r["target_seed"]): r for r in sh_role["per_horizon_errors"]}
    for config in SMART_HOME_CONFIGS:
        for seed in SMART_HOME_SEEDS:
            p = sh_by_key[(config, "primary", seed)]
            a = sh_by_key[(config, "origin_apr", seed)]
            if p["sha256"] != a["sha256"]:
                _fail(f"primary/origin_apr predictive_draws digest mismatch for {config} seed {seed}")
            pp = sh_ph_by_key[(config, "primary", seed)]
            pa = sh_ph_by_key[(config, "origin_apr", seed)]
            if pp["sha256"] != pa["sha256"]:
                _fail(f"primary/origin_apr per_horizon_errors digest mismatch for {config} seed {seed}")
    for pd in sh_role["predictive_draws"]:
        tag = pd["tag"]
        ph = sh_ph[tag]
        if pd["label"] != "map_residual_heuristic" or pd["inference_class"] != "map_point":
            _fail(f"section11_smart_home cell {tag} is not map_residual_heuristic/map_point")
        is_dup = pd["origin"] == "origin_apr"
        canonical_tag = f"{pd['config']}__primary__seed{pd['target_seed']}" if is_dup else tag
        cells.append(
            {
                "cell_id": tag, "tag": tag, "panel": "section11_smart_home",
                "source_bundle": "section11_smart_home", "study": "smart_home",
                "artifact_class": "map_residual_heuristic",
                "origin_or_split": pd["origin"], "config": pd["config"],
                "target_seed": pd["target_seed"], "source_seed": pd["source_seed"],
                "label": pd["label"], "inference_method": "mapx",
                "inference_class": pd["inference_class"],
                "usable_for_interval_scores": False,
                "includes_observation_noise": False,
                "n_draws": int(pd["draws"] or _parse_shape(pd["shape"])[0]),
                "shape": _parse_shape(pd["shape"]),
                "predictive_draws_path": paths["smart_home_results_root"] / pd["path"],
                "per_horizon_errors_path": paths["smart_home_results_root"] / ph["path"],
                "predictive_draws_sha256": pd["sha256"],
                "per_horizon_errors_sha256": ph["sha256"],
                "per_horizon_rows": int(_parse_shape(ph["shape"])[0]) if _parse_shape(ph["shape"]) else 0,
                "is_canonical": not is_dup,
                "duplicate_of": canonical_tag if is_dup else "",
                "canonical_cell_id": canonical_tag,
                "role": "duplicate" if is_dup else "canonical",
                "status": "accounted_not_scored_artifact_class",
            }
        )

    pp_index = paths["posterior_predictive_dir"] / "index.csv"
    pp_manifest_path = paths["posterior_predictive_dir"] / "MANIFEST.json"
    if not pp_index.is_file() or not pp_manifest_path.is_file():
        _fail("posterior_predictive index.csv or MANIFEST.json missing")
    _, pp_rows = _read_csv(pp_index)
    if len(pp_rows) != 10:
        _fail(f"posterior_predictive/index.csv rows {len(pp_rows)} != 10")
    pp_manifest = json.loads(pp_manifest_path.read_text(encoding="utf-8"))
    payloads = pp_manifest.get("payloads") or {}
    if len(payloads) != 10:
        _fail(f"posterior_predictive/MANIFEST.json payloads {len(payloads)} != 10")
    pp_expected = {
        "seasonal_reg_on__2023-01-01__seed42__posterior_predictive",
        "no_transfer__2023-01-01__seed43__posterior_predictive",
        "transfer_only__2023-01-01__seed44__posterior_predictive",
        "target_only__2023-01-01__seed45__posterior_predictive",
        "main__primary__seed42__posterior_predictive",
        "main__origin_apr__seed42__posterior_predictive",
        "main__origin_jul__seed42__posterior_predictive",
        "no_transfer__primary__seed42__posterior_predictive",
        "no_transfer__origin_apr__seed42__posterior_predictive",
        "no_transfer__origin_jul__seed42__posterior_predictive",
    }
    if {r["tag"] for r in pp_rows} != pp_expected:
        _fail("posterior_predictive/index.csv cell set mismatch")
    if set(payloads) != pp_expected:
        _fail("posterior_predictive/MANIFEST.json payload tag set mismatch")
    pp_by_tag = {r["tag"]: r for r in pp_rows}
    for config in SMART_HOME_CONFIGS:
        p = pp_by_tag[f"{config}__primary__seed42__posterior_predictive"]
        a = pp_by_tag[f"{config}__origin_apr__seed42__posterior_predictive"]
        if p["sha256"] != a["sha256"]:
            _fail(f"posterior_predictive primary/origin_apr digest mismatch for {config}")
        pph = payloads[p["tag"]]["files"]["per_horizon_errors"]["sha256"]
        pah = payloads[a["tag"]]["files"]["per_horizon_errors"]["sha256"]
        if pph != pah:
            _fail(f"posterior_predictive primary/origin_apr per_horizon digest mismatch for {config}")
    pp_prior_present = 0
    for row in pp_rows:
        tag = row["tag"]
        payload = payloads[tag]
        files = payload.get("files") or {}
        pd_sha = row["sha256"]
        if files.get("predictive_draws", {}).get("sha256") != pd_sha:
            _fail(f"posterior_predictive MANIFEST payload predictive_draws sha mismatch for {tag}")
        ph_entry = files.get("per_horizon_errors") or {}
        if not ph_entry.get("sha256") or not ph_entry.get("path"):
            _fail(f"posterior_predictive MANIFEST payload missing per_horizon_errors for {tag}")
        if row.get("source_posterior_sha256") and files.get("source_posterior", {}).get("sha256") != row["source_posterior_sha256"]:
            _fail(f"posterior_predictive source_posterior sha mismatch between index and MANIFEST for {tag}")
        if row.get("manifest_sha256") and payload.get("manifest_sha256") != row["manifest_sha256"]:
            _fail(f"posterior_predictive manifest sha mismatch between index and payload for {tag}")
        prior_path = row.get("transferred_prior_path") or ""
        if prior_path:
            pp_prior_present += 1
            if files.get("transferred_prior", {}).get("sha256") != row["transferred_prior_sha256"]:
                _fail(f"posterior_predictive transferred_prior sha mismatch for {tag}")
        else:
            if "transferred_prior" in files:
                _fail(f"posterior_predictive structural no-transfer cell {tag} unexpectedly lists a transferred_prior payload")
        if row["inference_method"] != "advi" or row["inference_class"] != "vi_meanfield":
            _fail(f"posterior_predictive cell {tag} wrong inference method/class")
        if row["label"] != "posterior_predictive":
            _fail(f"posterior_predictive cell {tag} wrong label")
        if row["usable_for_interval_scores"] != "True" or row["includes_observation_noise"] != "True":
            _fail(f"posterior_predictive cell {tag} not usable_for_interval_scores/include observation noise")
        is_dup = "_origin_apr__" in tag
        canonical_tag = tag.replace("__origin_apr__", "__primary__") if is_dup else tag
        cells.append(
            {
                "cell_id": tag, "tag": tag,
                "panel": f"posterior_predictive_{row['study']}",
                "source_bundle": "posterior_predictive", "study": row["study"],
                "artifact_class": "posterior_predictive",
                "origin_or_split": row["origin_or_split"], "config": row["config"],
                "target_seed": row["target_seed"], "source_seed": row["source_seed"],
                "label": row["label"], "inference_method": row["inference_method"],
                "inference_class": row["inference_class"],
                "usable_for_interval_scores": row["usable_for_interval_scores"] == "True",
                "includes_observation_noise": row["includes_observation_noise"] == "True",
                "n_draws": int(row["n_draws"]), "shape": _parse_shape(row["shape"]),
                "predictive_draws_path": paths["posterior_results_root"] / row["path"],
                "per_horizon_errors_path": paths["posterior_results_root"] / ph_entry["path"],
                "predictive_draws_sha256": pd_sha,
                "per_horizon_errors_sha256": ph_entry["sha256"],
                "is_canonical": not is_dup,
                "duplicate_of": canonical_tag if is_dup else "",
                "canonical_cell_id": canonical_tag,
                "role": "duplicate" if is_dup else "canonical",
                "status": "scored",
                "manifest_path": paths["posterior_results_root"] / row["manifest_path"],
                "manifest_sha256": row["manifest_sha256"],
                "source_posterior_path": paths["posterior_results_root"] / row["source_posterior_path"],
                "source_posterior_sha256": row["source_posterior_sha256"],
                "transferred_prior_path": paths["posterior_results_root"] / prior_path if prior_path else "",
                "transferred_prior_sha256": row.get("transferred_prior_sha256") or "",
                "per_horizon_rows": 0,
            }
        )
    if pp_prior_present != 5:
        _fail(f"posterior_predictive expected 5 transferred_prior payloads, got {pp_prior_present}")
    if len(cells) != EXPECTED_CELLS:
        _fail(f"cell census {len(cells)} != expected {EXPECTED_CELLS}")
    if len({c["cell_id"] for c in cells}) != len(cells):
        _fail("duplicate cell_id in census")
    n_dup = sum(1 for c in cells if not c["is_canonical"])
    if n_dup != EXPECTED_DUPLICATES:
        _fail(f"duplicate cell count {n_dup} != expected {EXPECTED_DUPLICATES}")
    n_canon = sum(1 for c in cells if c["is_canonical"])
    if n_canon != EXPECTED_CANONICAL:
        _fail(f"canonical distinct prediction sets {n_canon} != expected {EXPECTED_CANONICAL}")
    n_scored_cells = sum(1 for c in cells if _class_a_flags(c))
    n_scored_canon = sum(1 for c in cells if _class_a_flags(c) and c["is_canonical"])
    n_not = sum(1 for c in cells if not _class_a_flags(c))
    if n_scored_cells != EXPECTED_SCORED_CELLS:
        _fail(f"Class A cells {n_scored_cells} != expected {EXPECTED_SCORED_CELLS}")
    if n_scored_canon != EXPECTED_SCORED_CANONICAL:
        _fail(f"Class A canonical distinct sets {n_scored_canon} != expected {EXPECTED_SCORED_CANONICAL}")
    if n_not != EXPECTED_NOT_SCORED:
        _fail(f"Class B accounted-not-scored cells {n_not} != expected {EXPECTED_NOT_SCORED}")
    return cells


def _file_list_for_snapshot(paths: dict, cells: list[dict]) -> list[Path]:
    files: list[Path] = []
    for key in FROZEN_PINS:
        p = _pin_path(paths, key)
        if p.is_file():
            files.append(p)
    for rel in COMMITTED_OPTIONAL_FILES:
        p = paths["fixed_dir"] / rel
        if p.is_file():
            files.append(p)
    for cell in cells:
        files.append(cell["predictive_draws_path"])
        files.append(cell["per_horizon_errors_path"])
        if cell["source_bundle"] == "posterior_predictive":
            for k in ("manifest_path", "source_posterior_path", "transferred_prior_path"):
                p = cell.get(k)
                if p:
                    files.append(Path(p))
    files.extend([paths["design_path"], paths["design_sidecar"]])
    uniq = {str(Path(p).resolve()): Path(p) for p in files}
    return [uniq[k] for k in sorted(uniq)]


def snapshot_inputs(paths: dict, cells: list[dict]) -> dict:
    snap = {}
    for p in _file_list_for_snapshot(paths, cells):
        if not p.is_file():
            _fail(f"input file missing during snapshot: {p}")
        st = p.stat()
        snap[p.as_posix()] = {"sha256": sha256_file(p), "bytes": int(st.st_size)}
    return snap


def verify_retained_payloads(
    paths: dict, cells: list[dict], snapshot: dict, *, verify_optional_tree: bool = False
) -> dict:
    """Verify every retained input file against its index/bundle record."""
    verified = {"main_files": 0, "pp_extra_files": 0, "optional_tree": None}
    for cell in cells:
        pd_path = Path(cell["predictive_draws_path"])
        ph_path = Path(cell["per_horizon_errors_path"])
        for p, want, role in (
            (pd_path, cell["predictive_draws_sha256"], "predictive_draws"),
            (ph_path, cell["per_horizon_errors_sha256"], "per_horizon_errors"),
        ):
            if not p.is_file():
                _fail(f"retained {role} missing for cell {cell['cell_id']}: {p}")
            got = snapshot[p.as_posix()]["sha256"]
            if got != want:
                _fail(
                    f"retained {role} sha mismatch for cell {cell['cell_id']}: "
                    f"index says {want}, file {p} is {got}"
                )
            verified["main_files"] += 1
        try:
            with np.load(pd_path, allow_pickle=True) as z:
                label = str(np.asarray(z["label"]).item())
                inf_class = str(np.asarray(z["inference_class"]).item())
                inf_method = str(np.asarray(z["inference_method"]).item())
                usable = bool(np.asarray(z["usable_for_interval_scores"]).item())
                includes_noise = bool(np.asarray(z["includes_observation_noise"]).item())
                draw_shape = [int(x) for x in z["draws"].shape]
        except (OSError, ValueError, KeyError, EOFError) as exc:
            _fail(f"unreadable predictive_draws for cell {cell['cell_id']}: {exc}")
        if label != cell["label"]:
            _fail(f"cell {cell['cell_id']}: npz label {label!r} != {cell['label']!r}")
        if inf_class != cell["inference_class"]:
            _fail(f"cell {cell['cell_id']}: npz inference_class {inf_class!r} != {cell['inference_class']!r}")
        if inf_method != cell["inference_method"]:
            _fail(f"cell {cell['cell_id']}: npz inference_method {inf_method!r} != {cell['inference_method']!r}")
        if usable != cell["usable_for_interval_scores"]:
            _fail(f"cell {cell['cell_id']}: npz usable_for_interval_scores {usable} != {cell['usable_for_interval_scores']}")
        if includes_noise != cell["includes_observation_noise"]:
            _fail(f"cell {cell['cell_id']}: npz includes_observation_noise {includes_noise} != {cell['includes_observation_noise']}")
        if draw_shape != cell["shape"]:
            _fail(f"cell {cell['cell_id']}: npz shape {draw_shape} != index {cell['shape']}")
        if draw_shape[0] != cell["n_draws"]:
            _fail(f"cell {cell['cell_id']}: npz n_draws {draw_shape[0]} != {cell['n_draws']}")
        if cell["label"] == "posterior_predictive":
            if not (usable and includes_noise and inf_class == "vi_meanfield" and inf_method == "advi"):
                _fail(f"cell {cell['cell_id']}: posterior_predictive cell fails class gate")
        else:
            if usable or includes_noise or cell["label"] != "map_residual_heuristic" or inf_class != "map_point":
                _fail(f"cell {cell['cell_id']}: Class B cell fails non-scoring gate")
        if cell["source_bundle"] == "posterior_predictive":
            for key, sha_key, role in (
                ("manifest_path", "manifest_sha256", "manifest"),
                ("source_posterior_path", "source_posterior_sha256", "source_posterior"),
                ("transferred_prior_path", "transferred_prior_sha256", "transferred_prior"),
            ):
                p = cell.get(key)
                if not p:
                    if role == "transferred_prior":
                        continue
                    _fail(f"posterior_predictive cell {cell['cell_id']} missing {role} path")
                if not Path(p).is_file():
                    _fail(f"posterior_predictive {role} missing for cell {cell['cell_id']}: {p}")
                got = snapshot[Path(p).as_posix()]["sha256"]
                if got != cell[sha_key]:
                    _fail(
                        f"posterior_predictive {role} sha mismatch for cell "
                        f"{cell['cell_id']}: index says {cell[sha_key]}, file is {got}"
                    )
                verified["pp_extra_files"] += 1
            manifest = json.loads(Path(cell["manifest_path"]).read_text(encoding="utf-8"))
            unc = manifest.get("uncertainty") or {}
            block_files = unc.get("files") or {}
            if block_files.get("predictive_draws", {}).get("sha256") != cell["predictive_draws_sha256"]:
                _fail(f"cell {cell['cell_id']}: manifest predictive_draws sha mismatch")
            if block_files.get("per_horizon_errors", {}).get("sha256") != cell["per_horizon_errors_sha256"]:
                _fail(f"cell {cell['cell_id']}: manifest per_horizon_errors sha mismatch")
            if block_files.get("per_horizon_errors", {}).get("label") != "point_forecast":
                _fail(f"cell {cell['cell_id']}: per_horizon label mismatch in manifest")
    for root, prefix, expected in (
        (
            paths["stocks_results_root"], "section11",
            {Path(c["predictive_draws_path"]).name for c in cells if c["source_bundle"] == "section11"}
            | {Path(c["per_horizon_errors_path"]).name for c in cells if c["source_bundle"] == "section11"},
        ),
        (
            paths["smart_home_results_root"], "section11_smart_home",
            {Path(c["predictive_draws_path"]).name for c in cells if c["source_bundle"] == "section11_smart_home"}
            | {Path(c["per_horizon_errors_path"]).name for c in cells if c["source_bundle"] == "section11_smart_home"},
        ),
        (
            paths["posterior_results_root"], "posterior_predictive",
            {Path(c["predictive_draws_path"]).name for c in cells if c["source_bundle"] == "posterior_predictive"}
            | {Path(c["per_horizon_errors_path"]).name for c in cells if c["source_bundle"] == "posterior_predictive"},
        ),
    ):
        if not root.is_dir():
            _fail(f"retained results root missing: {root}")
        present = {
            p.name for p in root.iterdir()
            if p.is_file() and (
                p.name.startswith("predictive_draws_")
                or p.name.startswith("per_horizon_errors_")
            )
        }
        extra = sorted(present - expected)
        missing = sorted(expected - present)
        if extra:
            _fail(f"stray source file in {prefix} results root {root}: {extra[0]}")
        if missing:
            _fail(f"missing retained file in {prefix} results root {root}: {missing[0]}")
    if verify_optional_tree:
        cov_root = paths["covariance_results_root"]
        cov_cells = paths["covariance_evaluation_dir"] / "cells.csv"
        if cov_root.is_dir() and cov_cells.is_file():
            _, crows = _read_csv(cov_cells)
            if len(crows) != EXPECTED_OPTIONAL_COVARIANCE_CELLS:
                _fail(f"covariance_evaluation/cells.csv rows {len(crows)} != {EXPECTED_OPTIONAL_COVARIANCE_CELLS}")
            checked = 0
            for r in crows:
                for sha_key, pref, ext in (
                    ("predictive_draws_sha256", "predictive_draws_", ".npz"),
                    ("per_horizon_errors_sha256", "per_horizon_errors_", ".csv"),
                ):
                    tag = r["marginal_tag"]
                    p = cov_root / f"{pref}{tag}{ext}"
                    want = r[sha_key]
                    if not p.is_file():
                        _fail(f"optional covariance_evaluation file missing: {p}")
                    got = sha256_file(p)
                    if got != want:
                        _fail(f"optional covariance_evaluation sha mismatch for {p.name}: expected {want}, got {got}")
                    checked += 1
            verified["optional_tree"] = {"status": "verified", "files": checked}
        else:
            verified["optional_tree"] = {"status": "not_present", "files": 0}
    return verified


def _check_experiments(experiments_path: Path) -> list[tuple[str, str]]:
    active = _active_experiments(experiments_path)
    if active:
        known = ", ".join(f"{eid}={status}" for eid, status in active)
        _fail(f"active experiment present (single-active-job rule): {known}")
    return active


# ---------------------------------------------------------------------------
# Preflight / plan
# ---------------------------------------------------------------------------


def run_preflight(
    *,
    write: bool = True,
    out_path: Path | None = None,
    verify_frozen: bool = True,
    pins: dict | None = None,
    sealed_specs: tuple[tuple[str, int], ...] | None = None,
    sealed_bundle_dirs: dict[str, Path] | None = None,
    verify_optional_tree: bool = True,
    **path_kwargs,
) -> dict:
    paths = _paths(**path_kwargs)
    design_sha, sidecar_sha = verify_design(paths)
    pins_obs = verify_pins(paths, verify_frozen=verify_frozen, pins=pins)
    sealed = verify_sealed_bundles(paths, specs=sealed_specs, sealed_bundle_dirs=sealed_bundle_dirs)
    cells = load_cells(paths)
    snap_pre = snapshot_inputs(paths, cells)
    retained = verify_retained_payloads(
        paths, cells, snap_pre, verify_optional_tree=verify_optional_tree
    )
    snap_post = snapshot_inputs(paths, cells)
    if snap_pre != snap_post:
        changed = sorted(set(snap_pre) ^ set(snap_post)) or [
            k for k in snap_pre if snap_pre[k] != snap_post[k]
        ]
        _fail(f"input file changed during preflight read-only verification: {changed[0]}")
    free = _disk_free_bytes(paths["artifact_dir"])
    if free < MIN_FREE_BYTES:
        _fail(f"low disk: {free} bytes free < required {MIN_FREE_BYTES}")
    active = _check_experiments(paths["experiments_path"])
    counts = {
        "cells": len(cells),
        "predictive_files": len(cells) * 2,
        "canonical_distinct_sets": sum(1 for c in cells if c["is_canonical"]),
        "scored_cells": sum(1 for c in cells if _class_a_flags(c)),
        "scored_canonical_sets": sum(1 for c in cells if _class_a_flags(c) and c["is_canonical"]),
        "accounted_not_scored_cells": sum(1 for c in cells if not _class_a_flags(c)),
        "duplicate_cells": sum(1 for c in cells if not c["is_canonical"]),
        "stocks_section11_cells": sum(1 for c in cells if c["source_bundle"] == "section11"),
        "smart_home_section11_cells": sum(1 for c in cells if c["source_bundle"] == "section11_smart_home"),
        "posterior_predictive_cells": sum(1 for c in cells if c["source_bundle"] == "posterior_predictive"),
    }
    payload = {
        "schema": "vangja-calibration-preflight/1",
        "task_id": TASK_ID,
        "stage": STAGE,
        "status": "ok",
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "head_sha": _commit_sha(),
        "design_sha256": design_sha,
        "design_sidecar_sha256": sidecar_sha,
        "pins": pins_obs,
        "sealed_bundles": sealed,
        "census": counts,
        "retained": retained,
        "input_files": len(snap_pre),
        "disk_free_bytes": free,
        "min_free_bytes": MIN_FREE_BYTES,
        "active_experiments": active,
        "optional_covariance_tree": retained.get("optional_tree"),
    }
    if write:
        adir = paths["artifact_dir"]
        adir.mkdir(parents=True, exist_ok=True)
        _write_json(adir / "input_snapshots_pre.json", snap_pre)
        _write_json(adir / "input_snapshots_post.json", snap_post)
        target = Path(out_path) if out_path is not None else adir / "preflight.json"
        _write_json(target, payload)
    return payload


def _input_digests_for_plan(paths: dict, cells: list[dict], pins_obs: dict) -> dict:
    digests = {"frozen_pins": pins_obs}
    for rel in COMMITTED_OPTIONAL_FILES:
        p = paths["fixed_dir"] / rel
        if p.is_file():
            digests[rel] = sha256_file(p)
    digests["design_path"] = paths["design_path"].as_posix()
    digests["design_sha256"] = FROZEN_DESIGN_SHA
    digests["main_census"] = [
        {
            "cell_id": c["cell_id"],
            "predictive_draws_path": c["predictive_draws_path"].as_posix(),
            "predictive_draws_sha256": c["predictive_draws_sha256"],
            "per_horizon_errors_path": c["per_horizon_errors_path"].as_posix(),
            "per_horizon_errors_sha256": c["per_horizon_errors_sha256"],
        }
        for c in cells
    ]
    return digests


def write_plan(
    plan_dir: Path | None = None,
    *,
    verify_frozen: bool = True,
    pins: dict | None = None,
    sealed_specs: tuple[tuple[str, int], ...] | None = None,
    sealed_bundle_dirs: dict[str, Path] | None = None,
    **path_kwargs,
) -> dict:
    if plan_dir is not None:
        path_kwargs["plan_dir"] = plan_dir
    paths = _paths(**path_kwargs)
    design_sha, sidecar_sha = verify_design(paths)
    pins_obs = verify_pins(paths, verify_frozen=verify_frozen, pins=pins)
    verify_sealed_bundles(paths, specs=sealed_specs, sealed_bundle_dirs=sealed_bundle_dirs)
    cells = load_cells(paths)
    for c in cells:
        for k in ("predictive_draws_path", "per_horizon_errors_path"):
            if not Path(c[k]).is_file():
                _fail(f"plan input missing for cell {c['cell_id']}: {c[k]}")
    expected_outputs = [
        "DESIGN.md", "DESIGN.sha256", "README.md", "cells.csv",
        "coverage_summary.csv", "sharpness_summary.csv", "crps_summary.csv",
        "log_score_summary.csv", "pit_summary.csv", "horizon_calibration.csv",
        "target_calibration.csv", "transfer_contrast.csv",
        "negative_transfer_uncertainty.csv", "seed_source_sensitivity.csv",
        "accounting.csv", "protocol_gaps.csv", "failures.csv",
        "MANIFEST.json", "SHA256SUMS",
    ]
    plan_cells = []
    for c in cells:
        plan_cells.append(
            {
                "cell_id": c["cell_id"], "study": c["study"], "panel": c["panel"],
                "artifact_class": c["artifact_class"], "source_bundle": c["source_bundle"],
                "origin_or_split": c["origin_or_split"], "config": c["config"],
                "target_seed": c["target_seed"], "source_seed": c["source_seed"],
                "label": c["label"], "inference_class": c["inference_class"],
                "usable_for_interval_scores": c["usable_for_interval_scores"],
                "scoring_role": "proper_probabilistic" if _class_a_flags(c) else "accounted_not_scored_artifact_class",
                "is_canonical": c["is_canonical"], "duplicate_of": c["duplicate_of"],
                "n_draws": c["n_draws"], "shape": c["shape"],
                "predictive_draws_path": c["predictive_draws_path"].as_posix(),
                "predictive_draws_sha256": c["predictive_draws_sha256"],
                "per_horizon_errors_path": c["per_horizon_errors_path"].as_posix(),
                "per_horizon_errors_sha256": c["per_horizon_errors_sha256"],
            }
        )
    plan = {
        "schema": "vangja-calibration-plan/1",
        "task_id": TASK_ID, "stage": STAGE, "analysis_id": ANALYSIS_ID,
        "design_sha256": design_sha, "design_sidecar_sha256": sidecar_sha,
        "base_sha": BASE_SHA, "branch": BRANCH,
        "code_head_sha": _commit_sha(),
        "expected_outputs": expected_outputs, "expected_counts": THRESHOLDS,
        "formulas": FORMULAS, "guards": GUARDS, "non_claims": NON_CLAIMS,
        "cells": plan_cells,
        "input_digests": _input_digests_for_plan(paths, cells, pins_obs),
        "statistics_computed": False,
    }
    plan_manifest = {
        "schema": "vangja-calibration-plan-manifest/1",
        "task_id": TASK_ID, "stage": STAGE, "analysis_id": ANALYSIS_ID,
        "design_sha256": design_sha, "design_sidecar_sha256": sidecar_sha,
        "base_sha": BASE_SHA, "branch": BRANCH,
        "code_head_sha": plan["code_head_sha"],
        "commands": {
            "preflight": "uv run python fixed_case_studies/stocks/16_calibration.py --preflight",
            "plan": "uv run python fixed_case_studies/stocks/16_calibration.py --plan",
            "build": "uv run python fixed_case_studies/stocks/16_calibration.py --build",
            "collect": "uv run python fixed_case_studies/stocks/16_calibration.py --collect",
            "check": "uv run python fixed_case_studies/stocks/16_calibration.py --check",
        },
        "expected_outputs": expected_outputs,
        "counts": {k: v for k, v in THRESHOLDS.items() if k.startswith("expected_")},
        "formulas": FORMULAS, "thresholds": THRESHOLDS, "guards": GUARDS,
        "non_claims": NON_CLAIMS, "statistics_computed": False,
        "gate": {
            "type": "calibration_analysis", "task_id": TASK_ID,
            "design_sha256": design_sha, "expected_outputs": expected_outputs,
            "cells": len(cells), "predictive_files": len(cells) * 2,
        },
    }
    pdir = paths["plan_dir"]
    pdir.mkdir(parents=True, exist_ok=True)
    plan_path = pdir / "plan.json"
    manifest_path = pdir / "plan_manifest.json"
    _write_json(plan_path, plan)
    _write_json(manifest_path, plan_manifest)
    return {
        "plan_path": str(plan_path),
        "plan_sha256": sha256_file(plan_path),
        "plan_manifest_path": str(manifest_path),
        "plan_manifest_sha256": sha256_file(manifest_path),
        "cells": len(cells),
        "statistics_computed": False,
    }


# ---------------------------------------------------------------------------
# Pure scoring formulas (pre-registered)
# ---------------------------------------------------------------------------


def interval_bounds(draws: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 < float(level) < 1.0):
        raise ValueError(f"invalid nominal level: {level}")
    alpha = 1.0 - float(level)
    lo = np.quantile(draws, alpha / 2.0, axis=1, method="linear")
    hi = np.quantile(draws, 1.0 - alpha / 2.0, axis=1, method="linear")
    return lo, hi


def crps_empirical(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact empirical/quantile CRPS for draws shape (N, M), y shape (N,)."""
    x = np.sort(np.asarray(draws, dtype=np.float64), axis=1)
    _, m = x.shape
    idx = np.arange(1, m + 1, dtype=np.float64)
    term1 = np.abs(x - np.asarray(y, dtype=np.float64)[:, None]).mean(axis=1)
    term2 = (x * (2.0 * idx - m - 1.0)).sum(axis=1) / (m * m)
    return term1 - term2


def log_score_kde(draws: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian KDE log score with Silverman bandwidth and stability guards.

    flag_code: 0 defined, 1 zero_variance, 2 bandwidth_below_threshold,
    3 nonfinite, 4 density_below_threshold, 5 insufficient_draws.
    """
    x = np.asarray(draws, dtype=np.float64)
    n, m = x.shape
    yy = np.asarray(y, dtype=np.float64)
    if m < MIN_DRAWS:
        return np.full(n, np.nan), np.full(n, 5, dtype=np.int8)
    finite = np.isfinite(x).all(axis=1) & np.isfinite(yy)
    if m > 1:
        sd = x.std(axis=1, ddof=1)
    else:
        sd = np.zeros(n)
    bw = np.maximum(KDE_BANDWIDTH_CONST * sd * (m ** (-0.2)), 1e-12)
    out = np.full(n, np.nan)
    flags = np.zeros(n, dtype=np.int8)
    for i in range(n):
        if not finite[i]:
            flags[i] = 3
            continue
        if sd[i] <= 0.0 or (x[i].max() - x[i].min()) <= ZERO_TOLERANCE:
            flags[i] = 1
            continue
        if bw[i] < KDE_MIN_BANDWIDTH:
            flags[i] = 2
            continue
        z = (yy[i] - x[i]) / bw[i]
        dens = float(np.exp(-0.5 * z * z).sum() / (m * bw[i] * math.sqrt(2.0 * math.pi)))
        if not math.isfinite(dens):
            flags[i] = 3
            continue
        if dens < KDE_MIN_DENSITY:
            flags[i] = 4
            continue
        out[i] = math.log(dens)
    return out, flags


def pit_values(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(draws, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    m = x.shape[1]
    less = (x < yy[:, None]).sum(axis=1)
    equal = (x == yy[:, None]).sum(axis=1)
    return (less + 0.5 * equal) / float(m)


def _quantile_summary(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"mean": None, "median": None, "q25": None, "q75": None, "n": 0}
    return {
        "mean": float(v.mean()),
        "median": float(np.quantile(v, 0.5, method="linear")),
        "q25": float(np.quantile(v, 0.25, method="linear")),
        "q75": float(np.quantile(v, 0.75, method="linear")),
        "n": int(v.size),
    }


def _horizon_bin(h: int) -> str | None:
    for label, lo, hi in HORIZON_BINS:
        if lo <= h <= hi:
            return label
    return None


def _date_day(value) -> str:
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if isinstance(value, np.datetime64):
        return str(value.astype("datetime64[D]"))
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value)
    return str(np.datetime64(text[:10], "D"))


def score_cell(cell: dict) -> dict:
    """Score one Class A cell; refuses any Class B cell (artifact-class gate)."""
    if not _class_a_flags(cell):
        raise CalibrationError(
            "artifact-class gate refuses to score non-posterior-predictive cell "
            f"{cell['cell_id']} (label={cell['label']}, "
            f"inference_class={cell['inference_class']}, "
            f"usable_for_interval_scores={cell['usable_for_interval_scores']})"
        )
    pd_path = Path(cell["predictive_draws_path"])
    ph_path = Path(cell["per_horizon_errors_path"])
    with np.load(pd_path, allow_pickle=True) as z:
        draws = np.asarray(z["draws"], dtype=np.float64)
        z_series = [str(s) for s in z["series"].tolist()]
        z_codes = [int(c) for c in z["group_codes"].tolist()]
        z_ds = [_date_day(x) for x in z["ds"].tolist()]
        label = str(np.asarray(z["label"]).item())
        usable = bool(np.asarray(z["usable_for_interval_scores"]).item())
        includes_noise = bool(np.asarray(z["includes_observation_noise"]).item())
        inf_class = str(np.asarray(z["inference_class"]).item())
    if not (
        label == "posterior_predictive"
        and inf_class == "vi_meanfield"
        and usable
        and includes_noise
    ):
        raise CalibrationError(
            f"artifact-class gate refuses cell {cell['cell_id']} after npz read"
        )
    m_draws, n_units, n_horizon = draws.shape
    if m_draws != cell["n_draws"]:
        raise CalibrationError(
            f"cell {cell['cell_id']}: npz n_draws {m_draws} != census {cell['n_draws']}"
        )
    if list(draws.shape) != list(cell["shape"]):
        raise CalibrationError(
            f"cell {cell['cell_id']}: npz shape {list(draws.shape)} != census {cell['shape']}"
        )
    series_to_g = {s: i for i, s in enumerate(z_series)}
    code_to_g = {c: i for i, c in enumerate(z_codes)}
    _, rows = _read_csv(ph_path)
    n_rows = len(rows)
    aligned_pairs = []
    excluded_flags = []
    for row in rows:
        s = row["series"]
        try:
            h = int(float(row["h"]))
        except (TypeError, ValueError):
            aligned_pairs.append(None)
            excluded_flags.append("alignment_mismatch")
            continue
        try:
            y = float(row["y"])
        except (TypeError, ValueError):
            aligned_pairs.append(None)
            excluded_flags.append("nonfinite")
            continue
        g = series_to_g.get(s)
        if g is None:
            aligned_pairs.append(None)
            excluded_flags.append("alignment_mismatch")
            continue
        try:
            code = int(float(row["group_code"]))
        except (TypeError, ValueError):
            code = None
        if code is not None and code_to_g.get(code) != g:
            aligned_pairs.append(None)
            excluded_flags.append("alignment_mismatch")
            continue
        if h < 1 or h > n_horizon or h > 365:
            aligned_pairs.append(None)
            excluded_flags.append("horizon_out_of_range")
            continue
        j = h - 1
        if _date_day(row["ds"]) != z_ds[j]:
            aligned_pairs.append(None)
            excluded_flags.append("alignment_mismatch")
            continue
        aligned_pairs.append((s, h, y, g, j, _date_day(row["ds"])))
        excluded_flags.append("")
    n = n_rows
    cov = {float(level): np.full(n, np.nan) for level in LEVELS}
    width = {float(level): np.full(n, np.nan) for level in LEVELS}
    crps = np.full(n, np.nan)
    logsc = np.full(n, np.nan)
    pit = np.full(n, np.nan)
    guard_flags = ["" for _ in range(n)]
    valid_indices = [i for i, p in enumerate(aligned_pairs) if p is not None]
    if m_draws < MIN_DRAWS:
        for i in range(n):
            guard_flags[i] = "insufficient_draws"
            if excluded_flags[i]:
                guard_flags[i] = excluded_flags[i] + ";insufficient_draws"
    elif valid_indices:
        g_idx = np.asarray([aligned_pairs[i][3] for i in valid_indices], dtype=int)
        j_idx = np.asarray([aligned_pairs[i][4] for i in valid_indices], dtype=int)
        y_vec = np.asarray([aligned_pairs[i][2] for i in valid_indices], dtype=np.float64)
        nv = len(valid_indices)
        chunk = 20000
        for start in range(0, nv, chunk):
            stop = min(start + chunk, nv)
            ix = valid_indices[start:stop]
            V = np.asarray(draws[:, g_idx[start:stop], j_idx[start:stop]], dtype=np.float64).T
            y = y_vec[start:stop]
            finite = np.isfinite(V).all(axis=1) & np.isfinite(y)
            zvar = (V.max(axis=1) - V.min(axis=1)) <= ZERO_TOLERANCE
            local_valid = finite & (m_draws >= MIN_DRAWS)
            if local_valid.any():
                Vv = V[local_valid]
                yv = y[local_valid]
                for level in LEVELS:
                    lo = np.quantile(Vv, (1.0 - level) / 2.0, axis=1, method="linear")
                    hi = np.quantile(Vv, 1.0 - (1.0 - level) / 2.0, axis=1, method="linear")
                    cov_arr = ((lo <= yv) & (yv <= hi)).astype(float)
                    wid_arr = hi - lo
                    tmp_cov = np.full(stop - start, np.nan)
                    tmp_wid = np.full(stop - start, np.nan)
                    tmp_cov[local_valid] = cov_arr
                    tmp_wid[local_valid] = wid_arr
                    cov[float(level)][ix] = tmp_cov
                    width[float(level)][ix] = tmp_wid
                crps_v = crps_empirical(Vv, yv)
                tmp_crps = np.full(stop - start, np.nan)
                loc_true = np.flatnonzero(local_valid)
                crps_neg = np.zeros(stop - start, dtype=bool)
                for kk, val in enumerate(crps_v):
                    if val < -1e-12:
                        crps_neg[loc_true[kk]] = True
                        tmp_crps[loc_true[kk]] = np.nan
                    else:
                        tmp_crps[loc_true[kk]] = max(float(val), 0.0)
                crps[ix] = tmp_crps
                pit_v = pit_values(Vv, yv)
                tmp_pit = np.full(stop - start, np.nan)
                tmp_pit[local_valid] = pit_v
                pit[ix] = tmp_pit
                ls_full, ls_flags = log_score_kde(V, y)
                logsc[ix] = ls_full
                for local_i, row_i in enumerate(ix):
                    fl = []
                    if not finite[local_i]:
                        fl.append("nonfinite")
                    else:
                        if m_draws < MIN_DRAWS:
                            fl.append("insufficient_draws")
                        if crps_neg[local_i]:
                            fl.append("negative_crps")
                        if zvar[local_i]:
                            fl.append("zero_variance")
                        if (not zvar[local_i]) and ls_flags[local_i] == 2:
                            fl.append("bandwidth_below_threshold")
                        if (not zvar[local_i]) and ls_flags[local_i] == 4:
                            fl.append("density_below_threshold")
                        if ls_flags[local_i] == 3:
                            fl.append("nonfinite")
                    if not finite[local_i]:
                        for level in LEVELS:
                            cov[float(level)][row_i] = np.nan
                            width[float(level)][row_i] = np.nan
                        crps[row_i] = np.nan
                        pit[row_i] = np.nan
                        logsc[row_i] = np.nan
                    guard_flags[row_i] = ";".join(dict.fromkeys(fl))
    for i, fl in enumerate(excluded_flags):
        if fl and not guard_flags[i]:
            guard_flags[i] = fl
        elif fl and guard_flags[i] and not guard_flags[i].startswith(fl):
            guard_flags[i] = fl + ";" + guard_flags[i]
    series_arr = np.asarray([p[0] if p is not None else "" for p in aligned_pairs], dtype=object)
    h_arr = np.asarray([p[1] if p is not None else -1 for p in aligned_pairs], dtype=int)
    ds_arr = np.asarray([p[5] if p is not None else "" for p in aligned_pairs], dtype=object)
    y_arr = np.asarray([p[2] if p is not None else np.nan for p in aligned_pairs], dtype=float)
    hbin_arr = np.asarray(
        [(_horizon_bin(int(h)) or "") if h > 0 else "" for h in h_arr], dtype=object
    )
    valid_mask = np.zeros(n, dtype=bool)
    zero_var_mask = np.zeros(n, dtype=bool)
    for i in valid_indices:
        if m_draws >= MIN_DRAWS and np.isfinite(y_arr[i]) and np.isfinite(cov[float(PRIMARY_LEVEL)][i]):
            valid_mask[i] = True
            g, j = aligned_pairs[i][3], aligned_pairs[i][4]
            if (draws[:, g, j].max() - draws[:, g, j].min()) <= ZERO_TOLERANCE:
                zero_var_mask[i] = True
    excluded_total = int(n - valid_mask.sum())
    nscored = int(valid_mask.sum())
    def _count_token(token):
        return int(sum(1 for i in range(n) if token in str(guard_flags[i]).split(";")))
    guard_counts = {
        "alignment_mismatch": _count_token("alignment_mismatch"),
        "nonfinite": _count_token("nonfinite"),
        "horizon_out_of_range": _count_token("horizon_out_of_range"),
        "insufficient_draws": _count_token("insufficient_draws"),
        "negative_crps": _count_token("negative_crps"),
        "zero_variance": int(zero_var_mask.sum()),
        "density_below_threshold": _count_token("density_below_threshold"),
        "bandwidth_below_threshold": _count_token("bandwidth_below_threshold"),
    }
    return {
        "cell": cell, "n_rows": n, "n_units": n_units,
        "n_scored": nscored, "n_excluded": excluded_total,
        "guard_counts": guard_counts, "valid_mask": valid_mask,
        "zero_var_mask": zero_var_mask, "series": series_arr, "h": h_arr,
        "ds": ds_arr, "y": y_arr, "hbin": hbin_arr, "cov": cov,
        "width": width, "crps": crps, "log_score": logsc, "pit": pit,
        "guard_flags": np.asarray(guard_flags, dtype=object),
        "draws_shape": [int(m_draws), int(n_units), int(n_horizon)],
    }


# ---------------------------------------------------------------------------
# Table columns and aggregation
# ---------------------------------------------------------------------------

CELLS_COLUMNS = [
    "cell_id", "tag", "panel", "study", "source_bundle", "artifact_class",
    "origin_or_split", "config", "target_seed", "source_seed", "label",
    "inference_method", "inference_class", "usable_for_interval_scores",
    "includes_observation_noise", "n_draws", "shape", "n_units", "n_rows",
    "n_scored", "n_excluded", "n_undefined", "guard_counts", "status", "role",
    "is_canonical", "duplicate_of", "canonical_cell_id",
    "predictive_draws_path", "per_horizon_errors_path",
    "predictive_draws_sha256", "per_horizon_errors_sha256",
]

COVERAGE_COLUMNS = [
    "study", "origin_or_split", "artifact_class", "config", "prior_regime",
    "nominal_level", "horizon_bin", "n_cells", "n_points", "n_intervals",
    "n_undefined", "n_excluded", "n_insufficient_n", "empirical_coverage",
    "overconfidence_delta", "flags", "dependence_note",
]

SHARPNESS_COLUMNS = [
    "study", "origin_or_split", "artifact_class", "config", "prior_regime",
    "nominal_level", "horizon_bin", "n_cells", "n_points", "n_intervals",
    "n_undefined", "n_excluded", "n_insufficient_n", "width_mean",
    "width_median", "width_q25", "width_q75", "flags", "dependence_note",
]

CRPS_COLUMNS = [
    "study", "origin_or_split", "artifact_class", "config", "prior_regime",
    "horizon_bin", "n_cells", "n_points", "n_defined", "n_undefined",
    "n_excluded", "n_insufficient_n", "crps_mean", "crps_median", "crps_q25",
    "crps_q75", "flags", "dependence_note",
]

LOG_SCORE_COLUMNS = [
    "study", "origin_or_split", "artifact_class", "config", "prior_regime",
    "horizon_bin", "n_cells", "n_points", "n_defined", "n_undefined",
    "n_undefined_zero_variance", "n_undefined_density", "n_excluded",
    "n_insufficient_n", "log_score_mean", "log_score_median",
    "log_score_q25", "log_score_q75", "flags", "dependence_note",
]

PIT_COLUMNS = (
    [
        "study", "origin_or_split", "artifact_class", "config", "prior_regime",
        "horizon_bin", "n_cells", "n_defined", "n_undefined", "n_excluded",
        "n_insufficient_n", "pit_mean", "pit_median", "pit_q10", "pit_q90",
    ]
    + [f"bin_{k}_count" for k in range(PIT_BUCKETS)]
    + [f"bin_{k}_prop" for k in range(PIT_BUCKETS)]
    + ["max_bin_deviation", "mean_abs_deviation", "flags", "note"]
)

HORIZON_COLUMNS = [
    "study", "origin_or_split", "artifact_class", "config", "prior_regime",
    "h", "n_cells", "n_points", "n_scored", "n_insufficient_n",
    "coverage_95", "overconfidence_delta_95", "width_mean", "crps_mean",
    "log_score_mean", "flags",
]

TARGET_COLUMNS = [
    "study", "origin_or_split", "artifact_class", "config", "cell_id",
    "target_series", "n_points", "n_scored", "n_excluded", "n_insufficient_n",
    "coverage_95", "overconfidence_delta_95", "width_mean", "width_median",
    "crps_mean", "crps_median", "log_score_mean", "pit_mean", "flags",
]

TRANSFER_COLUMNS = [
    "contrast_id", "study", "origin_or_split", "pair_id", "transfer_config",
    "comparator_config", "prior_regime_transfer", "prior_regime_comparator",
    "statistic", "n_series_transfer", "n_series_comparator", "n_paired_units",
    "n_unpaired", "n_insufficient_n", "mean_diff", "median_diff", "q25_diff",
    "q75_diff", "n_positive_diff", "n_negative_diff", "n_zero_diff", "flags",
    "dependence_note",
]

NEG_TRANSFER_COLUMNS = [
    "row_type", "study", "origin_or_split", "pair_id", "config", "stratum",
    "source_file", "source_file_sha256", "n_units", "n_series", "n_origins",
    "n_origin_blocks", "n_points", "n_scored", "n_insufficient_n",
    "negative_transfer_rate", "diff_rel_mae_mean", "diff_rel_mae_median",
    "diff_rel_mae_q25", "diff_rel_mae_q75", "coverage_95",
    "overconfidence_delta_95", "width_mean", "crps_mean", "log_score_mean",
    "delta_coverage_95", "delta_overconfidence_delta_95", "delta_width_mean",
    "delta_crps_mean", "delta_log_score_mean", "flags", "notes",
]

SEED_SOURCE_COLUMNS = [
    "component", "source_bundle", "source_file", "source_file_sha256",
    "scope", "config", "origin_or_split", "seed", "metric", "n", "value",
    "unit", "status", "note",
]

ACCOUNTING_COLUMNS = [
    "scope", "item", "table_or_bundle", "expected", "observed", "n_cells",
    "n_scored", "n_excluded", "n_undefined", "status", "note",
]

PROTOCOL_GAP_COLUMNS = [
    "gap_id", "protocol_item", "status", "reason", "evidence", "source_file",
    "source_file_sha256",
]

FAILURE_COLUMNS = [
    "failure_id", "stage", "study", "cell_id", "role", "reason", "detail",
]


def _prior_regime(config: str) -> str:
    return "transferred_prior" if config in TRANSFER_CONFIGS else "no_transfer_prior"


def _aggregate_scored(cell_results: list[dict]) -> dict:
    """Assemble every summary table from canonical Class A cell results."""
    canonical = [r for r in cell_results if r["cell"]["is_canonical"] and _class_a_flags(r["cell"])]
    cells_rows = []
    for r in cell_results:
        c = r["cell"]
        if _class_a_flags(c):
            g = r["guard_counts"]
            guard_text = ";".join(f"{k}={g[k]}" for k in sorted(g))
            n_undef = int(
                sum(1 for i in range(r["n_rows"]) if r["valid_mask"][i] and np.isnan(r["log_score"][i]))
            )
            cells_rows.append(
                {**c, "n_units": r["n_units"], "n_rows": r["n_rows"],
                 "n_scored": r["n_scored"], "n_excluded": r["n_excluded"],
                 "n_undefined": n_undef, "guard_counts": guard_text,
                 "shape": json.dumps(c["shape"])}
            )
        else:
            shp = c["shape"]
            n_rows = int(c.get("per_horizon_rows") or 0)
            n_units = int(shp[1]) if len(shp) >= 2 else 0
            cells_rows.append(
                {**c, "n_units": n_units, "n_rows": n_rows, "n_scored": 0,
                 "n_excluded": 0, "n_undefined": 0,
                 "guard_counts": "not_scored_artifact_class",
                 "shape": json.dumps(shp)}
            )
    cells_rows.sort(key=lambda x: (x["study"], x["source_bundle"], x["cell_id"]))
    for row in cells_rows:
        row["predictive_draws_path"] = Path(row["predictive_draws_path"]).name
        row["per_horizon_errors_path"] = Path(row["per_horizon_errors_path"]).name

    records = []
    for r in canonical:
        c = r["cell"]
        for i in range(r["n_rows"]):
            if not r["valid_mask"][i]:
                continue
            records.append(
                {
                    "study": c["study"], "origin_or_split": c["origin_or_split"],
                    "artifact_class": c["artifact_class"], "config": c["config"],
                    "prior_regime": _prior_regime(c["config"]),
                    "series": str(r["series"][i]), "h": int(r["h"][i]),
                    "hbin": str(r["hbin"][i]), "cell_id": c["cell_id"],
                    "cov": {float(lv): float(r["cov"][float(lv)][i]) for lv in LEVELS},
                    "width": {float(lv): float(r["width"][float(lv)][i]) for lv in LEVELS},
                    "crps": float(r["crps"][i]) if not np.isnan(r["crps"][i]) else None,
                    "log_score": float(r["log_score"][i]) if not np.isnan(r["log_score"][i]) else None,
                    "pit": float(r["pit"][i]) if not np.isnan(r["pit"][i]) else None,
                    "zero_variance": bool(r["zero_var_mask"][i]),
                    "log_flag": str(r["guard_flags"][i]),
                }
            )
    n_excluded_by_group: dict[tuple, int] = {}
    for r in canonical:
        c = r["cell"]
        for i in range(r["n_rows"]):
            if r["valid_mask"][i]:
                continue
            h = int(r["h"][i])
            hb = _horizon_bin(h) if h > 0 else None
            for bin_label in (hb, "all"):
                if bin_label is None:
                    continue
                key = (c["study"], c["origin_or_split"], c["artifact_class"],
                       c["config"], _prior_regime(c["config"]), bin_label)
                n_excluded_by_group[key] = n_excluded_by_group.get(key, 0) + 1

    cov_groups: dict[tuple, list[dict]] = {}
    for rec in records:
        for bin_label in (rec["hbin"], "all"):
            if not bin_label:
                continue
            key = (rec["study"], rec["origin_or_split"], rec["artifact_class"],
                   rec["config"], rec["prior_regime"], bin_label)
            cov_groups.setdefault(key, []).append(rec)
    coverage_rows, sharpness_rows = [], []
    for key in sorted(cov_groups, key=lambda t: tuple(str(x) for x in t)):
        study, origin, aclass, config, prior, bin_label = key
        recs = cov_groups[key]
        n_points = len(recs)
        n_excl = n_excluded_by_group.get(key, 0)
        n_cells = len({x["cell_id"] for x in recs})
        for level in LEVELS:
            vals = [x["cov"][float(level)] for x in recs if not math.isnan(x["cov"][float(level)])]
            n_int = len(vals)
            n_undef = n_points - n_int
            insufficient = 1 if n_int < MIN_N_POINTS else 0
            emp = sum(vals) / n_int if n_int else None
            coverage_rows.append(
                {
                    "study": study, "origin_or_split": origin,
                    "artifact_class": aclass, "config": config,
                    "prior_regime": prior, "nominal_level": float(level),
                    "horizon_bin": bin_label, "n_cells": n_cells,
                    "n_points": n_points, "n_intervals": n_int,
                    "n_undefined": n_undef, "n_excluded": n_excl,
                    "n_insufficient_n": insufficient, "empirical_coverage": emp,
                    "overconfidence_delta": (float(level) - emp) if emp is not None else None,
                    "flags": "insufficient_n" if insufficient else "",
                    "dependence_note": DEPENDENCE_NOTE,
                }
            )
            widths = [x["width"][float(level)] for x in recs if not math.isnan(x["width"][float(level)])]
            q = _quantile_summary(np.asarray(widths))
            w_insuff = 1 if q["n"] < MIN_N_POINTS else 0
            sharpness_rows.append(
                {
                    "study": study, "origin_or_split": origin,
                    "artifact_class": aclass, "config": config,
                    "prior_regime": prior, "nominal_level": float(level),
                    "horizon_bin": bin_label, "n_cells": n_cells,
                    "n_points": n_points, "n_intervals": q["n"],
                    "n_undefined": n_points - q["n"], "n_excluded": n_excl,
                    "n_insufficient_n": w_insuff,
                    "width_mean": q["mean"] if not w_insuff else None,
                    "width_median": q["median"] if not w_insuff else None,
                    "width_q25": q["q25"] if not w_insuff else None,
                    "width_q75": q["q75"] if not w_insuff else None,
                    "flags": "insufficient_n" if w_insuff else "",
                    "dependence_note": DEPENDENCE_NOTE,
                }
            )
    crps_groups: dict[tuple, list[dict]] = {}
    for rec in records:
        for bin_label in (rec["hbin"], "all"):
            if not bin_label:
                continue
            key = (rec["study"], rec["origin_or_split"], rec["artifact_class"],
                   rec["config"], rec["prior_regime"], bin_label)
            crps_groups.setdefault(key, []).append(rec)
    crps_rows, log_rows, pit_rows = [], [], []
    for key in sorted(crps_groups, key=lambda t: tuple(str(x) for x in t)):
        study, origin, aclass, config, prior, bin_label = key
        recs = crps_groups[key]
        n_points = len(recs)
        n_excl = n_excluded_by_group.get(key, 0)
        n_cells = len({x["cell_id"] for x in recs})
        cvals = np.asarray([x["crps"] for x in recs if x["crps"] is not None], dtype=float)
        cq = _quantile_summary(cvals)
        insuff = 1 if cq["n"] < MIN_N_POINTS else 0
        crps_rows.append(
            {
                "study": study, "origin_or_split": origin,
                "artifact_class": aclass, "config": config,
                "prior_regime": prior, "horizon_bin": bin_label,
                "n_cells": n_cells, "n_points": n_points, "n_defined": cq["n"],
                "n_undefined": n_points - cq["n"], "n_excluded": n_excl,
                "n_insufficient_n": insuff,
                "crps_mean": cq["mean"] if not insuff else None,
                "crps_median": cq["median"] if not insuff else None,
                "crps_q25": cq["q25"] if not insuff else None,
                "crps_q75": cq["q75"] if not insuff else None,
                "flags": "insufficient_n" if insuff else "",
                "dependence_note": DEPENDENCE_NOTE,
            }
        )
        lvals = np.asarray([x["log_score"] for x in recs if x["log_score"] is not None], dtype=float)
        lq = _quantile_summary(lvals)
        l_insuff = 1 if lq["n"] < MIN_N_POINTS else 0
        n_zv = sum(1 for x in recs if x["zero_variance"])
        n_dens = sum(1 for x in recs if "density_below_threshold" in x["log_flag"].split(";"))
        log_rows.append(
            {
                "study": study, "origin_or_split": origin,
                "artifact_class": aclass, "config": config,
                "prior_regime": prior, "horizon_bin": bin_label,
                "n_cells": n_cells, "n_points": n_points, "n_defined": lq["n"],
                "n_undefined": n_points - lq["n"],
                "n_undefined_zero_variance": n_zv,
                "n_undefined_density": n_dens, "n_excluded": n_excl,
                "n_insufficient_n": l_insuff,
                "log_score_mean": lq["mean"] if not l_insuff else None,
                "log_score_median": lq["median"] if not l_insuff else None,
                "log_score_q25": lq["q25"] if not l_insuff else None,
                "log_score_q75": lq["q75"] if not l_insuff else None,
                "flags": "insufficient_n" if l_insuff else "",
                "dependence_note": DEPENDENCE_NOTE,
            }
        )
        if bin_label == "all":
            pvals = np.asarray([x["pit"] for x in recs if x["pit"] is not None], dtype=float)
            n_p = int(pvals.size)
            p_insuff = 1 if n_p < MIN_N_POINTS else 0
            if n_p:
                buckets = np.minimum(np.floor(pvals * PIT_BUCKETS).astype(int), PIT_BUCKETS - 1)
                counts = [int((buckets == k).sum()) for k in range(PIT_BUCKETS)]
                props = [c / n_p for c in counts]
            else:
                counts = [0] * PIT_BUCKETS
                props = [0.0] * PIT_BUCKETS
            maxdev = max(abs(p - PIT_EXPECTED) for p in props) if n_p else None
            meandev = (sum(abs(p - PIT_EXPECTED) for p in props) / PIT_BUCKETS) if n_p else None
            row = {
                "study": study, "origin_or_split": origin,
                "artifact_class": aclass, "config": config,
                "prior_regime": prior, "horizon_bin": "all",
                "n_cells": n_cells, "n_defined": n_p,
                "n_undefined": n_points - n_p, "n_excluded": n_excl,
                "n_insufficient_n": p_insuff,
                "pit_mean": float(pvals.mean()) if not p_insuff else None,
                "pit_median": float(np.quantile(pvals, 0.5, method="linear")) if not p_insuff else None,
                "pit_q10": float(np.quantile(pvals, 0.10, method="linear")) if not p_insuff else None,
                "pit_q90": float(np.quantile(pvals, 0.90, method="linear")) if not p_insuff else None,
                "max_bin_deviation": maxdev if not p_insuff else None,
                "mean_abs_deviation": meandev if not p_insuff else None,
                "flags": "insufficient_n" if p_insuff else "",
                "note": "descriptive PIT histogram only; no p-value/uniformity/calibrated-validity claim",
            }
            for k in range(PIT_BUCKETS):
                row[f"bin_{k}_count"] = counts[k]
                row[f"bin_{k}_prop"] = props[k]
            pit_rows.append(row)
    horizon_rows = []
    h_groups: dict[tuple, list[dict]] = {}
    for rec in records:
        key = (rec["study"], rec["origin_or_split"], rec["artifact_class"],
               rec["config"], rec["prior_regime"], rec["h"])
        h_groups.setdefault(key, []).append(rec)
    for key in sorted(h_groups, key=lambda t: tuple(str(x) for x in t)):
        study, origin, aclass, config, prior, h = key
        recs = h_groups[key]
        n_points = len(recs)
        n_scored = sum(1 for x in recs if not math.isnan(x["cov"][float(PRIMARY_LEVEL)]))
        insuff = 1 if n_scored < MIN_N_POINTS else 0
        h_cov = np.asarray([x["cov"][float(PRIMARY_LEVEL)] for x in recs], dtype=float)
        h_wid = np.asarray([x["width"][float(PRIMARY_LEVEL)] for x in recs], dtype=float)
        h_crps = np.asarray([x["crps"] for x in recs if x["crps"] is not None], dtype=float)
        h_ls = np.asarray([x["log_score"] for x in recs if x["log_score"] is not None], dtype=float)
        emp = float(h_cov.mean()) if (n_scored and not insuff) else None
        horizon_rows.append(
            {
                "study": study, "origin_or_split": origin,
                "artifact_class": aclass, "config": config,
                "prior_regime": prior, "h": int(h),
                "n_cells": len({x["cell_id"] for x in recs}),
                "n_points": n_points, "n_scored": n_scored,
                "n_insufficient_n": insuff, "coverage_95": emp,
                "overconfidence_delta_95": (PRIMARY_LEVEL - emp) if emp is not None else None,
                "width_mean": float(h_wid.mean()) if not insuff else None,
                "crps_mean": float(h_crps.mean()) if (not insuff and h_crps.size) else None,
                "log_score_mean": float(h_ls.mean()) if (not insuff and h_ls.size) else None,
                "flags": "insufficient_n" if insuff else "",
            }
        )
    target_rows = []
    t_groups: dict[tuple, list[dict]] = {}
    for rec in records:
        key = (rec["study"], rec["origin_or_split"], rec["artifact_class"],
               rec["config"], rec["prior_regime"], rec["cell_id"], rec["series"])
        t_groups.setdefault(key, []).append(rec)
    for key in sorted(t_groups, key=lambda t: tuple(str(x) for x in t)):
        study, origin, aclass, config, prior, cell_id, series = key
        recs = t_groups[key]
        n_points = len(recs)
        cv = np.asarray([x["cov"][float(PRIMARY_LEVEL)] for x in recs], dtype=float)
        wv = np.asarray([x["width"][float(PRIMARY_LEVEL)] for x in recs], dtype=float)
        cr = np.asarray([x["crps"] for x in recs if x["crps"] is not None], dtype=float)
        la = np.asarray([x["log_score"] for x in recs if x["log_score"] is not None], dtype=float)
        pv = np.asarray([x["pit"] for x in recs if x["pit"] is not None], dtype=float)
        insuff = 1 if n_points < MIN_N_POINTS else 0
        emp = float(cv.mean()) if (n_points and not insuff) else None
        target_rows.append(
            {
                "study": study, "origin_or_split": origin,
                "artifact_class": aclass, "config": config, "cell_id": cell_id,
                "target_series": series, "n_points": n_points,
                "n_scored": n_points, "n_excluded": 0,
                "n_insufficient_n": insuff, "coverage_95": emp,
                "overconfidence_delta_95": (PRIMARY_LEVEL - emp) if emp is not None else None,
                "width_mean": float(wv.mean()) if not insuff else None,
                "width_median": float(np.quantile(wv, 0.5, method="linear")) if not insuff else None,
                "crps_mean": float(cr.mean()) if (not insuff and cr.size) else None,
                "crps_median": float(np.quantile(cr, 0.5, method="linear")) if (not insuff and cr.size) else None,
                "log_score_mean": float(la.mean()) if (not insuff and la.size) else None,
                "pit_mean": float(pv.mean()) if (not insuff and pv.size) else None,
                "flags": "insufficient_n" if insuff else "",
            }
        )
    transfer_rows = []
    cell_series_metrics: dict[tuple[str, str], dict] = {}
    for key, recs in t_groups.items():
        study, origin, aclass, config, prior, cell_id, series = key
        cv = np.asarray([x["cov"][float(PRIMARY_LEVEL)] for x in recs], dtype=float)
        wv = np.asarray([x["width"][float(PRIMARY_LEVEL)] for x in recs], dtype=float)
        cr = np.asarray([x["crps"] for x in recs if x["crps"] is not None], dtype=float)
        insuff = 1 if len(recs) < MIN_N_POINTS else 0
        cov_mean = float(cv.mean()) if not insuff else None
        cell_series_metrics[(cell_id, series)] = {
            "coverage_95": cov_mean,
            "overconfidence_delta_95": (PRIMARY_LEVEL - cov_mean) if cov_mean is not None else None,
            "width_mean": float(wv.mean()) if not insuff else None,
            "crps_mean": float(cr.mean()) if (not insuff and cr.size) else None,
        }
    cell_lookup = {
        (c["cell"]["study"], c["cell"]["origin_or_split"], c["cell"]["config"]): c["cell"]["cell_id"]
        for c in canonical
    }
    contrast_specs = [
        ("stocks", "2023-01-01", tc, cc, f"{tc}_vs_{cc}") for tc, cc in FINALIST_PAIRS
    ] + [
        ("smart_home", split, SMART_HOME_PAIR[0], SMART_HOME_PAIR[1], "main_vs_no_transfer")
        for split in ("primary", "origin_jul")
    ]
    for study, origin, tc, cc, pair_id in contrast_specs:
        t_cell = cell_lookup.get((study, origin, tc))
        c_cell = cell_lookup.get((study, origin, cc))
        if t_cell is None or c_cell is None:
            continue
        t_series = {s for (cid, s) in cell_series_metrics if cid == t_cell}
        c_series = {s for (cid, s) in cell_series_metrics if cid == c_cell}
        common = sorted(t_series & c_series)
        unpaired = sorted(t_series ^ c_series)
        for stat in ("coverage_95", "width_mean", "crps_mean", "overconfidence_delta_95"):
            diffs = []
            excl = 0
            for s in common:
                a = cell_series_metrics[(t_cell, s)][stat]
                b = cell_series_metrics[(c_cell, s)][stat]
                if a is None or b is None:
                    excl += 1
                    continue
                diffs.append(float(a) - float(b))
            diffs_arr = np.asarray(diffs, dtype=float)
            insuff = 1 if diffs_arr.size < MIN_PAIRED_UNITS else 0
            transfer_rows.append(
                {
                    "contrast_id": f"{study}:{origin}:{pair_id}:{stat}",
                    "study": study, "origin_or_split": origin, "pair_id": pair_id,
                    "transfer_config": tc, "comparator_config": cc,
                    "prior_regime_transfer": _prior_regime(tc),
                    "prior_regime_comparator": _prior_regime(cc),
                    "statistic": stat, "n_series_transfer": len(t_series),
                    "n_series_comparator": len(c_series),
                    "n_paired_units": int(diffs_arr.size),
                    "n_unpaired": len(unpaired) + excl,
                    "n_insufficient_n": insuff,
                    "mean_diff": float(diffs_arr.mean()) if not insuff else None,
                    "median_diff": float(np.quantile(diffs_arr, 0.5, method="linear")) if not insuff else None,
                    "q25_diff": float(np.quantile(diffs_arr, 0.25, method="linear")) if not insuff else None,
                    "q75_diff": float(np.quantile(diffs_arr, 0.75, method="linear")) if not insuff else None,
                    "n_positive_diff": int((diffs_arr > 0).sum()),
                    "n_negative_diff": int((diffs_arr < 0).sum()),
                    "n_zero_diff": int((diffs_arr == 0).sum()),
                    "flags": "insufficient_n" if insuff else "",
                    "dependence_note": DEPENDENCE_NOTE,
                }
            )
    return {
        "cells_rows": cells_rows, "coverage_rows": coverage_rows,
        "sharpness_rows": sharpness_rows, "crps_rows": crps_rows,
        "log_score_rows": log_rows, "pit_rows": pit_rows,
        "horizon_rows": horizon_rows, "target_rows": target_rows,
        "transfer_rows": transfer_rows, "canonical_cell_results": canonical,
    }


def _stratum_delta(neg: dict, nonneg: dict, key: str, ok: bool):
    if not ok:
        return None
    a, b = neg.get(key), nonneg.get(key)
    if a is None or b is None:
        return None
    return float(a) - float(b)


def _negative_transfer_tables(
    paths: dict, pins_obs: dict, scored_agg: dict, accounting: list[dict]
) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    pair_files = (
        ("seasonal_reg_on_vs_no_transfer", "confirmation/paired_confirmation.csv",
         "seasonal_reg_on", "no_transfer"),
        ("transfer_only_vs_target_only",
         "confirmation/paired_confirmation__transfer_only__target_only.csv",
         "transfer_only", "target_only"),
    )
    pair_strata: dict[tuple[str, str], object] = {}
    for pair_id, rel, tc, cc in pair_files:
        fpath = paths["fixed_dir"] / rel
        if not fpath.is_file():
            _fail(f"missing committed paired confirmation file: {rel}")
        _, rws = _read_csv(fpath)
        fsha = sha256_file(fpath)
        diffs_all = np.asarray([float(r["diff_rel_mae"]) for r in rws], dtype=float)
        origins = {r["origin"] for r in rws}
        blocks = {r["origin_block"] for r in rws}
        for stratum, mask in (
            ("negative_transfer", diffs_all > 0.0),
            ("non_negative", diffs_all <= 0.0),
            ("all", np.ones_like(diffs_all, dtype=bool)),
        ):
            vals = diffs_all[mask]
            q = _quantile_summary(vals)
            rows.append(
                {
                    "row_type": "pair_stratum_summary", "study": "stocks",
                    "origin_or_split": "2023-01-01..2024-12-01",
                    "pair_id": pair_id, "config": tc, "stratum": stratum,
                    "source_file": rel, "source_file_sha256": fsha,
                    "n_units": int(vals.size),
                    "n_series": len({r["series"] for r in rws}),
                    "n_origins": len(origins), "n_origin_blocks": len(blocks),
                    "negative_transfer_rate": float((diffs_all > 0.0).mean()),
                    "diff_rel_mae_mean": q["mean"],
                    "diff_rel_mae_median": q["median"],
                    "diff_rel_mae_q25": q["q25"],
                    "diff_rel_mae_q75": q["q75"],
                    "notes": "descriptive post-hoc confirmation paired outcomes; no CI/significance claim",
                }
            )
        labels = {
            r["series"]: ("negative_transfer" if float(r["diff_rel_mae"]) > 0.0 else "non_negative")
            for r in rws if r["origin"] == "2023-01-01"
        }
        pair_strata[(pair_id, "labels_2023-01-01")] = labels
        pair_strata[(pair_id, "file_sha")] = fsha
        pair_strata[(pair_id, "file_rel")] = rel
    canonical = scored_agg["canonical_cell_results"]
    for r in canonical:
        c = r["cell"]
        if c["study"] != "stocks" or c["origin_or_split"] != "2023-01-01":
            continue
        if c["config"] not in ("seasonal_reg_on", "transfer_only"):
            continue
        pair_id = (
            "seasonal_reg_on_vs_no_transfer" if c["config"] == "seasonal_reg_on"
            else "transfer_only_vs_target_only"
        )
        labels = pair_strata[(pair_id, "labels_2023-01-01")]
        strata = np.asarray([labels.get(str(s), "unmatched") for s in r["series"]], dtype=object)
        valid = r["valid_mask"]
        stratum_stats = {}
        for stratum in ("negative_transfer", "non_negative", "unmatched"):
            smask = valid & (strata == stratum)
            n_points = int(smask.sum())
            n_series = len({str(r["series"][i]) for i in range(r["n_rows"]) if smask[i]})
            if n_points:
                cov = float(np.nanmean(r["cov"][float(PRIMARY_LEVEL)][smask]))
                width = float(np.nanmean(r["width"][float(PRIMARY_LEVEL)][smask]))
                cmask = smask & ~np.isnan(r["crps"])
                crps = float(np.nanmean(r["crps"][cmask])) if cmask.any() else None
                lmask = smask & ~np.isnan(r["log_score"])
                ls = float(np.nanmean(r["log_score"][lmask])) if lmask.any() else None
            else:
                cov = width = crps = ls = None
            insuff = 1 if (n_points < MIN_N_POINTS or n_series < MIN_PAIRED_UNITS) else 0
            stratum_stats[stratum] = {
                "n_series": n_series, "n_points": n_points, "insufficient": insuff,
                "coverage_95": cov if not insuff else None,
                "overconfidence_delta_95": (PRIMARY_LEVEL - cov) if (cov is not None and not insuff) else None,
                "width_mean": width if not insuff else None,
                "crps_mean": crps if not insuff else None,
                "log_score_mean": ls if not insuff else None,
            }
            rows.append(
                {
                    "row_type": "advi_cell_stratum", "study": "stocks",
                    "origin_or_split": "2023-01-01", "pair_id": pair_id,
                    "config": c["config"], "stratum": stratum,
                    "source_file": pair_strata[(pair_id, "file_rel")],
                    "source_file_sha256": pair_strata[(pair_id, "file_sha")],
                    "n_units": n_series, "n_series": n_series,
                    "n_origins": 1, "n_origin_blocks": 1,
                    "n_points": n_points, "n_scored": n_points,
                    "n_insufficient_n": insuff,
                    "coverage_95": stratum_stats[stratum]["coverage_95"],
                    "overconfidence_delta_95": stratum_stats[stratum]["overconfidence_delta_95"],
                    "width_mean": stratum_stats[stratum]["width_mean"],
                    "crps_mean": stratum_stats[stratum]["crps_mean"],
                    "log_score_mean": stratum_stats[stratum]["log_score_mean"],
                    "flags": "insufficient_n" if insuff else "",
                    "notes": (
                        "Class A ADVI draws stratified by frozen MAP confirmation paired "
                        "outcome at 2023-01-01 (mixed provenance, post-hoc descriptive; "
                        "no calibration-validity or confirmatory claim)"
                    ),
                }
            )
        neg = stratum_stats["negative_transfer"]
        nonneg = stratum_stats["non_negative"]
        delta_ok = (
            neg["insufficient"] == 0 and nonneg["insufficient"] == 0
            and neg["n_series"] >= MIN_PAIRED_UNITS
            and nonneg["n_series"] >= MIN_PAIRED_UNITS
        )
        delta_insuff = 0 if delta_ok else 1
        delta_cov = _stratum_delta(neg, nonneg, "coverage_95", delta_ok)
        delta_oc = _stratum_delta(neg, nonneg, "overconfidence_delta_95", delta_ok)
        delta_w = _stratum_delta(neg, nonneg, "width_mean", delta_ok)
        delta_c = _stratum_delta(neg, nonneg, "crps_mean", delta_ok)
        delta_l = _stratum_delta(neg, nonneg, "log_score_mean", delta_ok)
        rows.append(
            {
                "row_type": "advi_stratum_delta", "study": "stocks",
                "origin_or_split": "2023-01-01", "pair_id": pair_id,
                "config": c["config"], "stratum": "negative_minus_non_negative",
                "source_file": pair_strata[(pair_id, "file_rel")],
                "source_file_sha256": pair_strata[(pair_id, "file_sha")],
                "n_units": neg["n_series"] + nonneg["n_series"],
                "n_series": neg["n_series"] + nonneg["n_series"],
                "n_origins": 1, "n_origin_blocks": 1,
                "n_points": neg["n_points"] + nonneg["n_points"],
                "n_scored": neg["n_points"] + nonneg["n_points"],
                "n_insufficient_n": delta_insuff,
                "delta_coverage_95": delta_cov,
                "delta_overconfidence_delta_95": delta_oc,
                "delta_width_mean": delta_w,
                "delta_crps_mean": delta_c,
                "delta_log_score_mean": delta_l,
                "flags": "insufficient_n" if delta_insuff else "",
                "notes": (
                    "pooled point-level delta_metric = metric(negative pooled points) "
                    "- metric(non-negative pooled points); >=10 scored points and >=2 "
                    "series per stratum guard; unmatched counted separately; descriptive only"
                ),
            }
        )
        unmatched_n = stratum_stats["unmatched"]["n_series"]
        accounting.append(
            {
                "scope": f"negative_transfer:{c['config']}:2023-01-01",
                "item": "unmatched_series_join",
                "table_or_bundle": "confirmation/paired_confirmation*.csv",
                "expected": 0, "observed": unmatched_n, "n_cells": 1,
                "n_scored": neg["n_points"] + nonneg["n_points"],
                "n_excluded": unmatched_n, "n_undefined": 0,
                "status": "ok" if unmatched_n == 0 else "unmatched_series_accounted",
                "note": "series in ADVI cell with no matching paired-confirmation label; counted, not dropped",
            }
        )
    rows.sort(key=lambda r: (
        str(r["row_type"]), str(r["pair_id"]), str(r["config"]), str(r["stratum"])
    ))
    return rows, []


def _seed_source_rows(paths: dict) -> list[dict]:
    rows: list[dict] = []
    summary_path = paths["repeated_seeds_dir"] / "summary_by_config.csv"
    per_origin_path = paths["repeated_seeds_dir"] / "per_origin_summary.csv"
    sh_path = paths["repeated_seeds_dir"] / "smart_home_seed_variability.csv"
    for p in (summary_path, per_origin_path, sh_path):
        if not p.is_file():
            _fail(f"committed repeated_seeds summary missing: {p}")
    _, summary = _read_csv(summary_path)
    _, per_origin = _read_csv(per_origin_path)
    _, sh_rows = _read_csv(sh_path)
    sha_summary = sha256_file(summary_path)
    sha_per = sha256_file(per_origin_path)
    sha_sh = sha256_file(sh_path)
    max_cfg_range = 0.0
    max_unit_range = 0.0
    for r in summary:
        v = float(r["config_median_rel_mae_range"])
        max_cfg_range = max(max_cfg_range, v)
        u = float(r["config_unit_range_max"])
        max_unit_range = max(max_unit_range, u)
        rows.append(
            {
                "component": "seed_sensitivity", "source_bundle": "repeated_seeds",
                "source_file": "summary_by_config.csv",
                "source_file_sha256": sha_summary, "scope": "config_seed_summary",
                "config": r["config"], "origin_or_split": "", "seed": r["seed"],
                "metric": "config_median_rel_mae_range",
                "n": r["n_cells_complete"], "value": v,
                "unit": "relative_mae_range", "status": "computed",
                "note": (
                    "MAP determinism/plumbing; zero across-seed variability is not "
                    "a seed-distribution or uncertainty estimate"
                ),
            }
        )
    rows.extend(
        [
            {
                "component": "seed_sensitivity", "source_bundle": "repeated_seeds",
                "source_file": "summary_by_config.csv", "source_file_sha256": sha_summary,
                "scope": "overall_summary", "config": "all", "origin_or_split": "",
                "seed": "", "metric": "max_config_median_rel_mae_range", "n": len(summary),
                "value": max_cfg_range, "unit": "relative_mae_range", "status": "computed",
                "note": "observed across-seed range maximum; zero by MAP determinism/plumbing",
            },
            {
                "component": "seed_sensitivity", "source_bundle": "repeated_seeds",
                "source_file": "summary_by_config.csv", "source_file_sha256": sha_summary,
                "scope": "overall_summary", "config": "all", "origin_or_split": "",
                "seed": "", "metric": "max_config_unit_range_max", "n": len(summary),
                "value": max_unit_range, "unit": "relative_mae_range", "status": "computed",
                "note": "observed across-seed per-unit range maximum; zero by MAP determinism/plumbing",
            },
        ]
    )
    max_origin_range = max(
        (float(r["median_rel_mae_range"]) for r in per_origin
         if r.get("median_rel_mae_range") not in ("", None)), default=0.0
    )
    max_origin_unit = max(
        (float(r["unit_range_max"]) for r in per_origin
         if r.get("unit_range_max") not in ("", None)), default=0.0
    )
    rows.extend(
        [
            {
                "component": "seed_sensitivity", "source_bundle": "repeated_seeds",
                "source_file": "per_origin_summary.csv", "source_file_sha256": sha_per,
                "scope": "per_origin_summary", "config": "all",
                "origin_or_split": "all", "seed": "", "metric": "max_median_rel_mae_range",
                "n": len(per_origin), "value": max_origin_range, "unit": "relative_mae_range",
                "status": "computed",
                "note": "T-030 repeated-seed MAP panel; zero ranges are determinism/plumbing, no interval seed replicates",
            },
            {
                "component": "seed_sensitivity", "source_bundle": "repeated_seeds",
                "source_file": "per_origin_summary.csv", "source_file_sha256": sha_per,
                "scope": "per_origin_summary", "config": "all",
                "origin_or_split": "all", "seed": "", "metric": "max_unit_range_max",
                "n": len(per_origin), "value": max_origin_unit, "unit": "relative_mae_range",
                "status": "computed",
                "note": "T-030 repeated-seed MAP panel; zero ranges are determinism/plumbing",
            },
        ]
    )
    max_sh_range = 0.0
    max_sh_cell = 0.0
    n_sh_series = 0
    n_sh_cells = 0
    for r in sh_rows:
        if r.get("row_type") == "series_range" and r.get("range_rel_mae") not in ("", None):
            n_sh_series += 1
            max_sh_range = max(max_sh_range, float(r["range_rel_mae"]))
        if r.get("row_type") == "config_split" and r.get("cell_median_range") not in ("", None):
            n_sh_cells += 1
            max_sh_cell = max(max_sh_cell, float(r["cell_median_range"]))
    rows.extend(
        [
            {
                "component": "seed_sensitivity", "source_bundle": "repeated_seeds",
                "source_file": "smart_home_seed_variability.csv",
                "source_file_sha256": sha_sh, "scope": "smart_home_seed_variability",
                "config": "all", "origin_or_split": "all", "seed": "",
                "metric": "max_range_rel_mae", "n": n_sh_series, "value": max_sh_range,
                "unit": "relative_mae_range", "status": "computed",
                "note": "smart-home MAP panel; observed across-seed ranges 0.0 by determinism/plumbing",
            },
            {
                "component": "seed_sensitivity", "source_bundle": "repeated_seeds",
                "source_file": "smart_home_seed_variability.csv",
                "source_file_sha256": sha_sh, "scope": "smart_home_seed_variability",
                "config": "all", "origin_or_split": "all", "seed": "",
                "metric": "max_cell_median_range", "n": n_sh_cells,
                "value": max_sh_cell, "unit": "relative_mae_range", "status": "computed",
                "note": "smart-home MAP panel across-seed config/split cell-median ranges (row_type=config_split); zero by determinism/plumbing",
            },
        ]
    )
    cov_dir = paths["covariance_evaluation_dir"]
    paired_csv = cov_dir / "paired_summary.csv"
    paired_json = cov_dir / "paired_summary.json"
    class_csv = cov_dir / "classification.csv"
    if not (paired_csv.is_file() and paired_json.is_file() and class_csv.is_file()):
        _fail("covariance_evaluation committed summaries missing")
    _, paired_rows = _read_csv(paired_csv)
    sha_paired = sha256_file(paired_csv)
    sha_class = sha256_file(class_csv)
    for r in paired_rows:
        raw_scope = r["scope"]
        kind = r["kind"]
        scope = (
            f"map_point_accuracy:{raw_scope}"
            if raw_scope.startswith(f"{kind}:")
            else f"map_point_accuracy:{kind}:{raw_scope}"
        )
        for metric in (
            "aggregate_diff_paired_rel_mae", "median_diff_rel_mae",
            "prop_diff_gt_0", "n_units",
        ):
            val = r.get(metric)
            if val in ("", None):
                continue
            try:
                num = float(val)
            except ValueError:
                continue
            rows.append(
                {
                    "component": "source_approximation_sensitivity",
                    "source_bundle": "covariance_evaluation",
                    "source_file": "paired_summary.csv",
                    "source_file_sha256": sha_paired, "scope": scope,
                    "config": r.get("twin", ""), "origin_or_split": r.get("origin", ""),
                    "seed": "", "metric": metric, "n": r.get("n_units", ""),
                    "value": num, "unit": "relative_mae_or_prop",
                    "status": "map_point_accuracy_only_no_empirical_claim",
                    "note": (
                        "T-034 MAP point-accuracy joint-vs-marginal contrast; not interval "
                        "uncertainty/coverage/CRPS; no covariance or joint-vs-marginal "
                        "empirical claim (no_empirical_claim, 0/24 usable sources); "
                        "interval-level source-approximation sensitivity is a protocol gap"
                    ),
                }
            )
    cls_rows = _read_csv(class_csv)[1]
    selected = next(
        (r for r in cls_rows if r.get("key") == "no_empirical_claim" and r.get("outcome_wording")),
        None,
    )
    outcome = selected.get("outcome_wording") if selected else "no_empirical_claim"
    n_origins = selected.get("n_origins") if selected else ""
    n_usable = selected.get("n_sources_usable") if selected else "0"
    rows.append(
        {
            "component": "source_approximation_sensitivity",
            "source_bundle": "covariance_evaluation",
            "source_file": "classification.csv",
            "source_file_sha256": sha_class, "scope": "classification:no_empirical_claim",
            "config": "selected_outcome", "origin_or_split": "", "seed": "",
            "metric": "no_empirical_claim", "n": n_origins,
            "value": float(n_usable or 0.0), "unit": "usable_sources_count",
            "status": "map_point_accuracy_only_no_empirical_claim",
            "note": f"T-034 selected outcome=no_empirical_claim: {outcome}; 0/{n_origins} usable sources; coverage/interval-level source-approximation sensitivity not computable",
        }
    )
    rows.sort(key=lambda r: (
        r["component"], r["source_file"], r["scope"], str(r["config"]),
        str(r["origin_or_split"]), str(r["seed"]), r["metric"], str(r["n"]),
    ))
    return rows


def _protocol_gaps(paths: dict, pins_obs: dict, input_sha: dict[str, str]) -> list[dict]:
    def sha_of(rel: str) -> str:
        if rel == "fixed_case_studies/calibration/MANIFEST.json":
            return ""
        p = paths["fixed_dir"] / rel
        return input_sha.get(p.as_posix()) or (sha256_file(p) if p.is_file() else "")

    gaps = {
        "map_heuristic_non_scoring_resolution": (
            "MAP residual-heuristic interval scoring", "resolved_by_nonscoring",
            "section11/section11_smart_home sealed non-claims state the MAP residual-calibrated heuristic draws are not posterior predictives and must not be scored as intervals (no CRPS/PIT/coverage/sharpness); Class B cells are accounted_not_scored_artifact_class and no heuristic-only score is computed.",
            "section11/MANIFEST.json + index.csv labels map_residual_heuristic/map_point; section11_smart_home/MANIFEST.json; cells.csv 114 Class B rows; accounting.csv",
            "section11/index.csv",
        ),
        "map_heuristic_interval_calibration": (
            "delivered MAP-heuristic interval calibration", "not_computable_from_stored_artifacts",
            "Delivered MAP residual-heuristic intervals (96+18 Class B cells) cannot be validated as calibrated intervals from stored artifacts without new posterior-predictive/NUTS target fits; no fit/refit is performed.",
            "cells.csv 114 Class B accounted_not_scored_artifact_class; section11/index.csv 96; section11_smart_home/index.csv 18",
            "section11/MANIFEST.json",
        ),
        "category_3_probabilistic_baseline_absent": (
            "PROTOCOL §11 category 3 probabilistic baseline", "absent",
            "No probabilistic baseline exists in the frozen stored artifacts (baselines are point forecasts); category 3 remains absent, no baseline added.",
            "posterior_predictive/MANIFEST.json categories; index.csv 10 cells all Vangja configs",
            "posterior_predictive/MANIFEST.json",
        ),
        "category_6_covariance_capable_source_absent": (
            "PROTOCOL §11 category 6 covariance-capable source", "absent",
            "0/24 stocks NUTS sources pass the strict usability gate (under-mixed); covariance_comparison/evaluation pre-declared no_empirical_claim; no covariance-capable source or covariance evidence exists.",
            "section11/diagnostics.csv 24 rows 0/24 usable; covariance_evaluation/paired_summary.json classification no_empirical_claim",
            "section11/diagnostics.csv",
        ),
        "posterior_predictive_partial_panel": (
            "full-panel posterior-predictive calibration", "partial_panel_only",
            "Class A stored posterior_predictive draws cover only the pre-registered 10-cell mean-field ADVI panel (4 stocks at 2023-01-01 + 6 smart-home grid cells = 8 distinct prediction sets); 23/24 stocks origins and 2/3 smart-home seeds remain MAP-only.",
            "posterior_predictive/index.csv 10 rows; posterior_predictive/DESIGN.md; cells.csv; accounting.csv",
            "posterior_predictive/index.csv",
        ),
        "mean_field_advi_no_convergence": (
            "VI convergence/uncertainty validity", "not_computable_from_stored_artifacts",
            "Target posterior_predictive draws are mean-field diagonal ADVI (n=2000, 200 draws); fit() retains no ELBO/convergence trace and no convergence diagnostic exists; diagonal variational approximation is not covariance-preserving.",
            "posterior_predictive/index.csv sampling_settings method=advi n=2000; cell manifests uncertainty gaps inference_diagnostics",
            "posterior_predictive/MANIFEST.json",
        ),
        "no_nuts_target_posterior": (
            "NUTS target posterior", "absent",
            "No NUTS target posterior draws exist in stored artifacts; Class A draws are mean-field ADVI, Class B are MAP residual heuristics; no NUTS-posterior or calibrated-interval validity claim is made.",
            "posterior_predictive/index.csv inference_method=advi; cells.csv; section11/index.csv map_point",
            "posterior_predictive/DESIGN.md",
        ),
        "primary_origin_apr_duplicate": (
            "smart-home split duplicate handling", "deduped",
            "primary and origin_apr are the identical frozen smart-home split; predictive_draws and per_horizon_errors sha256 are byte-identical per (config, seed) pair (6 section11_smart_home + 2 posterior_predictive pairs); the 8 duplicate cells are marked duplicate_of/is_canonical=false and excluded from all aggregates (116 canonical distinct sets).",
            "cells.csv is_canonical/duplicate_of; section11_smart_home/index.csv shas; posterior_predictive/index.csv shas; accounting.csv duplicate_cells=8",
            "section11_smart_home/index.csv",
        ),
        "interval_seed_replicates": (
            "seed sensitivity of interval scores", "not_computable_from_stored_artifacts",
            "No retained posterior-predictive interval seed replicates exist (Class A stocks one target seed per config; smart-home seed 42 only). T-030 committed repeated-seed summaries show zero across-seed ranges by MAP determinism/plumbing, not a seed distribution or uncertainty estimate.",
            "repeated_seeds/summary_by_config.csv, per_origin_summary.csv, smart_home_seed_variability.csv; seed_source_sensitivity.csv component=seed_sensitivity; posterior_predictive/index.csv single-seed Class A",
            "repeated_seeds/summary_by_config.csv",
        ),
        "negative_transfer_other_origins": (
            "negative-transfer uncertainty at other origins", "not_computable_from_stored_artifacts",
            "Negative-transfer stratification uses frozen MAP confirmation paired outcomes at 2023-01-01 joined to the single stored ADVI origin; 23/24 stock origins have no posterior-predictive draws so interval-level negative-transfer uncertainty there cannot be computed without new fits.",
            "confirmation/paired_confirmation*.csv; negative_transfer_uncertainty.csv rows; posterior_predictive/index.csv stocks only 2023-01-01",
            "confirmation/paired_confirmation.csv",
        ),
        "source_approximation_interval": (
            "source-approximation sensitivity of interval scores", "not_computable_from_stored_artifacts",
            "All Class A cells use the stored joint prior_from_idata_mvn transfer or no transfer; no marginal-transfer posterior-predictive draws exist and no new fit/alternative approximation is allowed. T-034 covariance_evaluation provides MAP point-accuracy evidence only (no_empirical_claim, 0/24 usable sources), not interval sensitivity; no covariance/joint-vs-marginal claim.",
            "posterior_predictive cell manifests transfer_mode=joint; covariance_evaluation/paired_summary.csv + paired_summary.json; seed_source_sensitivity.csv component=source_approximation_sensitivity",
            "covariance_evaluation/paired_summary.csv",
        ),
        "calibration_scope": (
            "calibration scope", "descriptive_only",
            "Coverage/sharpness/CRPS/log-score/PIT are descriptive diagnostics on the 10-cell mean-field-ADVI panel (8 canonical sets) with dependent points; no calibrated-interval validity claim, no full-panel claim, no significance/CI/multiplicity claim.",
            "coverage_summary.csv, sharpness_summary.csv, crps_summary.csv, log_score_summary.csv, pit_summary.csv, horizon_calibration.csv, target_calibration.csv, transfer_contrast.csv; DESIGN.md §5",
            "posterior_predictive/DESIGN.md",
        ),
        "no_paper_claims": (
            "paper/CLAIMS.json", "out_of_scope",
            "No paper/** or CLAIMS.json edit; P2-1 analysis only, paper revision remains P2-3/PAPER state; every number cited in the bundle README/fixed_case_studies README has a bundle file + MANIFEST sha citation.",
            "PR diff confined to stage/calibration bundle/README/reaudit/tests; no paper edit",
            "fixed_case_studies/calibration/MANIFEST.json",
        ),
    }
    out = []
    for gap_id in REQUIRED_PROTOCOL_GAPS:
        protocol_item, status, reason, evidence, rel = gaps[gap_id]
        out.append(
            {
                "gap_id": gap_id, "protocol_item": protocol_item,
                "status": status, "reason": reason, "evidence": evidence,
                "source_file": rel, "source_file_sha256": sha_of(rel),
            }
        )
    return out


def _manifest_payload(data: dict, table_hashes: dict[str, str], code_head: str) -> dict:
    files = {
        "DESIGN.md": FROZEN_DESIGN_SHA,
        "DESIGN.sha256": FROZEN_DESIGN_SIDECAR_SHA,
        **table_hashes,
    }
    return {
        "schema": "vangja-calibration-manifest/1",
        "task_id": TASK_ID, "stage": STAGE, "analysis_id": ANALYSIS_ID,
        "study": STUDY, "base_sha": BASE_SHA, "branch": BRANCH,
        "code_head_sha": code_head,
        "stage_code_sha256": data["stage_code_sha256"],
        "design": {
            "path": DESIGN_PATH_REL, "sha256": data["design_sha256"],
            "sidecar": DESIGN_SIDECAR_REL,
            "sidecar_sha256": data["design_sidecar_sha256"],
        },
        "commands": {
            "preflight": "uv run python fixed_case_studies/stocks/16_calibration.py --preflight",
            "plan": "uv run python fixed_case_studies/stocks/16_calibration.py --plan",
            "build": "uv run python fixed_case_studies/stocks/16_calibration.py --build",
            "collect": "uv run python fixed_case_studies/stocks/16_calibration.py --collect",
            "check": "uv run python fixed_case_studies/stocks/16_calibration.py --check",
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": sys.platform,
        },
        "seeds": {
            "stocks_section11_rule": "runner.seed_for(origin_index, config_index) + one source seed per origin (unchanged frozen values indexed in cells.csv)",
            "smart_home_rule": "FINALIST_SEEDS=(42,20240816,7) target / BASE_SEED=42 source (unchanged frozen values indexed in cells.csv)",
            "posterior_predictive_stocks_target_seeds": [42, 43, 44, 45],
            "posterior_predictive_smart_home_target_seed": 42,
            "posterior_predictive_stocks_source_seed": 120042,
            "posterior_predictive_smart_home_source_seed": 42,
            "no_new_seed_or_fit": True,
        },
        "formulas": FORMULAS, "thresholds": THRESHOLDS, "guards": GUARDS,
        "counts": data["counts"], "table_rows": data["table_rows"],
        "inputs": data["input_digests"],
        "sealed_bundles": {k: v["entries"] for k, v in sorted(data["sealed"].items())},
        "protocol_gaps": list(REQUIRED_PROTOCOL_GAPS),
        "non_claims": NON_CLAIMS, "dependence_note": DEPENDENCE_NOTE,
        "no_fit": True, "no_sampler": True, "no_alternative_approximation": True,
        "no_protocol_amendment": True, "no_results_tree_write": True,
        "stage_label": STAGE, "analysis_label": ANALYSIS_ID,
        "fixed_point": (
            "MANIFEST.json and SHA256SUMS are the only self-excluded files; "
            "MANIFEST.files covers DESIGN + every table (README.md and "
            "MANIFEST.json are covered by SHA256SUMS); SHA256SUMS covers every "
            "bundle file except SHA256SUMS. --check recomputes every table "
            "byte-identically from the read-only retained inputs when present "
            "and verifies the fixed point; a clone can verify committed index "
            "hashes, tables and the fixed point but cannot read gitignored "
            "retained draws."
        ),
        "files": files,
    }


def _manifest_readme(data: dict, manifest_sha: str, table_hashes: dict[str, str]) -> str:
    counts = data["counts"]
    tm = data["table_rows"]
    lines = [
        "# Calibration and uncertainty analysis — diagnostic bundle (T-037 / PLAN P2-1)",
        "",
        "- **Task:** T-037, PLAN P2-1 (`Vangja-project/REVIEW/PLAN.md:320-327`) and PROTOCOL §12 (`PROTOCOL.md:299-308`).",
        f"- **Pre-registered design:** `fixed_case_studies/calibration/DESIGN.md` (sha256 `{data['design_sha256']}`, sidecar `{data['design_sidecar_sha256']}`), methodologist-confirmed before any statistic with no protocol amendment.",
        f"- **Bundle MANIFEST sha256:** `{manifest_sha}` (`MANIFEST.json`).",
        "- **Stage:** `fixed_case_studies/stocks/16_calibration.py` (stage label `calibration`, analysis id `calibration_analysis`; tests `tests/test_calibration.py`).",
        f"- **Base sha:** `{BASE_SHA}`; branch `work/T-037-p21-calibration`; code head sha `{data['manifest_code_head']}`.",
        "- **Diagnostic only:** no new fit, sampler (ADVI/MAP/NUTS), source/target refit, alternative approximation, data fetch, network, GPU/HPC, results-tree write, model/src/config/frozen/protocol/paper edit.",
        "",
        "## What was analyzed (retained stored artifacts, read-only)",
        "",
        f"- Main predictive census: **{counts['cells']} cells / {counts['predictive_and_per_horizon_files']} files** = 96 stocks section11 (24 origins x 4 configs) + 18 smart-home section11_smart_home (2 configs x 3 splits x 3 seeds) + 10 posterior_predictive cells (4 stocks at 2023-01-01 + 6 smart-home seed 42). All files verified by sha256 against the sealed index/MANIFEST records (`cells.csv`, `accounting.csv`).",
        f"- Dedupe: {counts['duplicate_cells']} duplicate `origin_apr` cells (identical frozen split, byte-identical files) marked `is_canonical=false`; aggregates use **{counts['canonical_distinct_sets']} canonical distinct sets**.",
        "- **Artifact-class separation:** the 10 `posterior_predictive`/`vi_meanfield`/`usable_for_interval_scores=true`/`includes_observation_noise=true` cells (8 canonical distinct sets) are the **only** properly scored draws (coverage, sharpness, CRPS, log score, PIT). The 114 `map_residual_heuristic`/`map_point`/`usable_for_interval_scores=false` MAP cells (96+18) are verified/accounted but **never scored** (no CRPS/PIT/coverage/sharpness), per the sealed section11/section11_smart_home non-claims and `protocol_gaps.csv` (`map_heuristic_non_scoring_resolution`, `map_heuristic_interval_calibration`).",
        f"- Scored evaluation points (all 10 Class A cells computed; aggregates canonical only): {counts['class_a_evaluation_rows']} rows, {counts['class_a_rows_scored']} scored, {counts['class_a_rows_excluded']} excluded, CRPS undefined {counts['class_a_crps_undefined']}, log-score undefined {counts['class_a_log_score_undefined']}; **0 silent drops**.",
        "- Optional stored tables: `covariance_evaluation/` (48 MAP cells, T-034 `no_empirical_claim`, 0/24 usable sources) and `repeated_seeds/` (288 MAP cells, T-030 zero ranges) used only for the pre-declared source-approximation and seed-sensitivity operationalizations; never interval-scored.",
        "",
        "## Pre-registered formulas and guards (see DESIGN.md)",
        "",
        "- Coverage: equal-tailed `quantile(x, (1-level)/2)` / `quantile(x, 1-(1-level)/2)` (`method='linear'`), inclusive; **overconfidence delta = nominal - empirical** (positive = overconfident). Levels 0.50/0.80/0.90/0.95 (primary 0.95).",
        "- Sharpness: interval width mean/median/q25/q75. CRPS: exact empirical/quantile formula `(1/M) sum|x_i-y| - (1/M^2) sum (2i-M-1) x_(i)` on sorted draws. Log score: Gaussian KDE with Silverman bandwidth, stability guards `f(y)>=1e-12`, `bw>=1e-9`, non-zero variance.",
        "- PIT: mid-rank `u=(#{x_i<y}+0.5*#{x_i==y})/M`, 10 equal-width buckets, descriptive histogram/deviation only (no p-value/uniformity/validity claim).",
        "- Horizon bins: `1-30`, `31-90`, `91-180`, `181-365`, plus `all`; `horizon_calibration.csv` gives the daily `h` axis at 0.95. `target_calibration.csv` gives per-target rows. Minimum-n guard `MIN_N_POINTS=10`, paired-unit guard `MIN_PAIRED_UNITS=2`; undefined/guarded cells are blank+flagged+counted, never imputed.",
        "- Against the earlier `pending P2-1` wording: the delivered MAP residual-heuristic intervals are **not scored** as probabilistic intervals; that calibration gap is named in `protocol_gaps.csv` (`map_heuristic_interval_calibration`) and would need new posterior-predictive/NUTS target fits.",
        "",
        "## PROTOCOL §12 item-by-item reporting",
        "",
        "| §12 item | bundle file | how reported / gap |",
        "|---|---|---|",
        "| predictive-interval coverage | `coverage_summary.csv` | Class A proper coverage per study/origin_or_split/config/prior_regime/level/horizon bin incl. overconfidence delta and flags |",
        "| interval width and sharpness | `sharpness_summary.csv` | Class A width mean/median/q25/q75 by the same strata |",
        "| CRPS | `crps_summary.csv` | Class A proper CRPS mean/median/q25/q75/n with undefined guard counts |",
        "| log predictive score where stable | `log_score_summary.csv` | Class A Gaussian KDE log score with density/bandwidth/variance guards (values conditional on f(y)>=1e-12; all rows carry undefined counts) |",
        "| calibration by horizon | `horizon_calibration.csv`, `coverage_summary.csv` | daily h axis at 0.95 plus pre-declared horizon bins incl. all levels |",
        "| calibration by target | `target_calibration.csv` | per-target series coverage/width/CRPS/log-score/PIT at 0.95 with small-n guards |",
        "| transfer-vs-no-transfer uncertainty | `transfer_contrast.csv` | paired frozen FINALIST_PAIRS (stocks) + main/no_transfer (smart home); per-series paired differences; descriptive only; differing seeds/regularisation/sources disclosed; no significance/CI claim |",
        "| overconfidence from transferred priors | `coverage_summary.csv`, `transfer_contrast.csv` | `overconfidence_delta = nominal - empirical` positive=overconfident; paired overconfidence contrast transfer minus comparator |",
        "| negative-transfer uncertainty | `negative_transfer_uncertainty.csv` | pair stratum summaries from committed paired_confirmation*.csv; pooled point-level stratified deltas at stored 2023-01-01 origin (MAP labels vs ADVI draws disclosed); other 23 origins gap |",
        "| seed sensitivity | `seed_source_sensitivity.csv` | T-030 committed repeated-seed summaries; observed zero ranges are MAP determinism/plumbing, not seed-distribution/uncertainty; no interval seed replicates gap |",
        "| source-approximation sensitivity | `seed_source_sensitivity.csv`, `protocol_gaps.csv` | interval-level joint-vs-marginal gap (no marginal posterior-predictive draws); related T-034 MAP point-accuracy evidence only, `no_empirical_claim`; no covariance claim |",
        "",
        f"Every unavailable/unscored §12 component is a row in `protocol_gaps.csv` (13 pinned `gap_id`s) and `failures.csv` is header-only ({tm['failures.csv']} rows). Table row counts: `cells.csv` {tm['cells.csv']}, `coverage_summary.csv` {tm['coverage_summary.csv']}, `sharpness_summary.csv` {tm['sharpness_summary.csv']}, `crps_summary.csv` {tm['crps_summary.csv']}, `log_score_summary.csv` {tm['log_score_summary.csv']}, `pit_summary.csv` {tm['pit_summary.csv']}, `horizon_calibration.csv` {tm['horizon_calibration.csv']}, `target_calibration.csv` {tm['target_calibration.csv']}, `transfer_contrast.csv` {tm['transfer_contrast.csv']}, `negative_transfer_uncertainty.csv` {tm['negative_transfer_uncertainty.csv']}, `seed_source_sensitivity.csv` {tm['seed_source_sensitivity.csv']}, `accounting.csv` {tm['accounting.csv']}, `protocol_gaps.csv` {tm['protocol_gaps.csv']}.",
        "",
        "## Limits and non-claims",
        "",
        "- Mean-field diagonal ADVI is an approximation, not a NUTS posterior; `fit()` retains no ELBO/convergence trace; no convergence or calibrated-interval validity claim.",
        "- The scored panel is the partial 10-cell ADVI panel (8 canonical sets); 23/24 stocks origins and 2/3 smart-home seeds remain MAP-only; 0/24 stock NUTS sources usable; category 3 and category 6 absent.",
        "- MAP residual-heuristic draws are not posterior predictives and are not scored as probabilistic intervals or as any heuristic-only calibration.",
        "- `primary==origin_apr` is the identical smart-home split; duplicates are deduped and not independent replicates. Seed variability zero is MAP determinism/plumbing.",
        "- Points within a cell share one fitted model, overlapping horizons/dates and dependent series; every contrast is descriptive only — no independence assumption, CI, significance or multiplicity claim.",
        "- No covariance/joint-vs-marginal claim (T-034 `no_empirical_claim`), no accuracy/selection/ranking/re-scoring/causal/new-confirmation/seed-distribution/paper/CLAIMS.json claim. Smart-home results are retrospective/illustrative.",
        "- Stored scaled units: stocks are on the rescaled S&P training-range scale, smart home in kW; log-score/CRPS/width magnitudes are not comparable across studies.",
        "",
        "## Reproduce / verify",
        "",
        "```bash",
        "uv run python fixed_case_studies/stocks/16_calibration.py --preflight",
        "uv run python fixed_case_studies/stocks/16_calibration.py --plan",
        "uv run python fixed_case_studies/stocks/16_calibration.py --build",
        "uv run python fixed_case_studies/stocks/16_calibration.py --check",
        "```",
        "",
        "`--check` verifies the DESIGN sha/sidecar, frozen input hashes, sealed bundles, accounting/counts, deterministic byte-identical table recomputation when the read-only retained inputs are present, and the MANIFEST/SHA256SUMS fixed point; a clean clone cannot read the gitignored retained draws, so clone verification is limited to committed index hashes, tables and the fixed point. Bundle file digests: `MANIFEST.json:files`; `SHA256SUMS` covers every bundle file except itself (including `README.md` and `MANIFEST.json`).",
        "",
    ]
    return "\n".join(lines)


def _readme_bytes(data: dict, manifest_sha: str, table_hashes: dict[str, str]) -> bytes:
    return _manifest_readme(data, manifest_sha, table_hashes).encode("utf-8")


TABLE_SPECS = (
    ("cells.csv", CELLS_COLUMNS),
    ("coverage_summary.csv", COVERAGE_COLUMNS),
    ("sharpness_summary.csv", SHARPNESS_COLUMNS),
    ("crps_summary.csv", CRPS_COLUMNS),
    ("log_score_summary.csv", LOG_SCORE_COLUMNS),
    ("pit_summary.csv", PIT_COLUMNS),
    ("horizon_calibration.csv", HORIZON_COLUMNS),
    ("target_calibration.csv", TARGET_COLUMNS),
    ("transfer_contrast.csv", TRANSFER_COLUMNS),
    ("negative_transfer_uncertainty.csv", NEG_TRANSFER_COLUMNS),
    ("seed_source_sensitivity.csv", SEED_SOURCE_COLUMNS),
    ("accounting.csv", ACCOUNTING_COLUMNS),
    ("protocol_gaps.csv", PROTOCOL_GAP_COLUMNS),
    ("failures.csv", FAILURE_COLUMNS),
)

TABLE_KEY_COLUMNS = {
    "cells.csv": ("cell_id",),
    "coverage_summary.csv": ("study", "origin_or_split", "artifact_class", "config", "prior_regime", "nominal_level", "horizon_bin"),
    "sharpness_summary.csv": ("study", "origin_or_split", "artifact_class", "config", "prior_regime", "nominal_level", "horizon_bin"),
    "crps_summary.csv": ("study", "origin_or_split", "artifact_class", "config", "prior_regime", "horizon_bin"),
    "log_score_summary.csv": ("study", "origin_or_split", "artifact_class", "config", "prior_regime", "horizon_bin"),
    "pit_summary.csv": ("study", "origin_or_split", "artifact_class", "config", "prior_regime", "horizon_bin"),
    "horizon_calibration.csv": ("study", "origin_or_split", "artifact_class", "config", "prior_regime", "h"),
    "target_calibration.csv": ("study", "origin_or_split", "artifact_class", "config", "cell_id", "target_series"),
    "transfer_contrast.csv": ("contrast_id",),
    "negative_transfer_uncertainty.csv": ("row_type", "pair_id", "config", "stratum"),
    "seed_source_sensitivity.csv": ("component", "source_file", "scope", "config", "origin_or_split", "seed", "metric", "n"),
    "accounting.csv": ("scope", "item"),
    "protocol_gaps.csv": ("gap_id",),
    "failures.csv": ("failure_id",),
}

ROWS_KEYS = {
    "cells.csv": "cells_rows",
    "coverage_summary.csv": "coverage_rows",
    "sharpness_summary.csv": "sharpness_rows",
    "crps_summary.csv": "crps_rows",
    "log_score_summary.csv": "log_score_rows",
    "pit_summary.csv": "pit_rows",
    "horizon_calibration.csv": "horizon_rows",
    "target_calibration.csv": "target_rows",
    "transfer_contrast.csv": "transfer_rows",
    "negative_transfer_uncertainty.csv": "neg_transfer_rows",
    "seed_source_sensitivity.csv": "seed_source_rows",
    "accounting.csv": "accounting_rows",
    "protocol_gaps.csv": "protocol_gap_rows",
    "failures.csv": "failures_rows",
}


def _table_bytes(columns: list[str], rows: list[dict]) -> bytes:
    import io
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_fmt(row.get(col, "")) for col in columns])
    return buf.getvalue().encode("utf-8")


def compute_bundle_data(
    paths: dict,
    *,
    verify_frozen: bool = True,
    pins: dict | None = None,
    sealed_specs: tuple[tuple[str, int], ...] | None = None,
    sealed_bundle_dirs: dict[str, Path] | None = None,
    manifest_code_head: str | None = None,
) -> dict:
    """Verify inputs, score Class A only, assemble every table in memory."""
    design_sha, sidecar_sha = verify_design(paths)
    pins_obs = verify_pins(paths, verify_frozen=verify_frozen, pins=pins)
    sealed = verify_sealed_bundles(paths, specs=sealed_specs, sealed_bundle_dirs=sealed_bundle_dirs)
    cells = load_cells(paths)
    snap_pre = snapshot_inputs(paths, cells)
    retained = verify_retained_payloads(paths, cells, snap_pre, verify_optional_tree=False)
    cell_results = []
    failures: list[dict] = []
    for cell in cells:
        if _class_a_flags(cell):
            cell_results.append(score_cell(cell))
        else:
            cell_results.append(
                {
                    "cell": cell,
                    "n_rows": int(cell.get("per_horizon_rows") or 0),
                    "n_units": int(cell["shape"][1]) if len(cell["shape"]) >= 2 else 0,
                    "n_scored": 0, "n_excluded": 0, "guard_counts": {},
                    "valid_mask": np.zeros(0, dtype=bool),
                    "zero_var_mask": np.zeros(0, dtype=bool),
                    "guard_flags": np.zeros(0, dtype=object),
                }
            )
    agg = _aggregate_scored(cell_results)
    accounting: list[dict] = []
    n_cells = len(cells)
    n_files = sum(
        1 for c in cells
        for _ in (c["predictive_draws_path"], c["per_horizon_errors_path"])
    )
    accounting.extend(
        [
            {"scope": "main_census", "item": "predictive_cells", "table_or_bundle": "section11+section11_smart_home+posterior_predictive", "expected": EXPECTED_CELLS, "observed": n_cells, "n_cells": n_cells, "n_scored": EXPECTED_SCORED_CELLS, "n_excluded": 0, "n_undefined": 0, "status": "ok" if n_cells == EXPECTED_CELLS else "mismatch", "note": "96+18+10 = 124 predictive payload cells"},
            {"scope": "main_census", "item": "predictive_and_per_horizon_files", "table_or_bundle": "section11+section11_smart_home+posterior_predictive", "expected": EXPECTED_FILES, "observed": n_files, "n_cells": n_cells, "n_scored": "", "n_excluded": "", "n_undefined": "", "status": "ok" if n_files == EXPECTED_FILES else "mismatch", "note": "124 predictive_draws + 124 per_horizon_errors"},
            {"scope": "main_census", "item": "canonical_distinct_sets", "table_or_bundle": "cells.csv", "expected": EXPECTED_CANONICAL, "observed": sum(1 for c in cells if c["is_canonical"]), "n_cells": n_cells, "n_scored": "", "n_excluded": "", "n_undefined": "", "status": "ok", "note": "124 cells - 8 origin_apr duplicates = 116 distinct prediction sets"},
            {"scope": "main_census", "item": "duplicate_cells", "table_or_bundle": "cells.csv", "expected": EXPECTED_DUPLICATES, "observed": sum(1 for c in cells if not c["is_canonical"]), "n_cells": n_cells, "n_scored": "", "n_excluded": "", "n_undefined": "", "status": "ok", "note": "primary==origin_apr identical split; 6 section11_smart_home + 2 posterior_predictive duplicates"},
            {"scope": "artifact_class", "item": "class_a_scored_cells", "table_or_bundle": "posterior_predictive", "expected": EXPECTED_SCORED_CELLS, "observed": sum(1 for c in cells if _class_a_flags(c)), "n_cells": EXPECTED_SCORED_CELLS, "n_scored": EXPECTED_SCORED_CANONICAL, "n_excluded": 0, "n_undefined": 0, "status": "ok", "note": "posterior_predictive/vi_meanfield/usable_for_interval_scores=true; 8 canonical distinct scored sets"},
            {"scope": "artifact_class", "item": "class_b_accounted_not_scored", "table_or_bundle": "section11+section11_smart_home", "expected": EXPECTED_NOT_SCORED, "observed": sum(1 for c in cells if not _class_a_flags(c)), "n_cells": EXPECTED_NOT_SCORED, "n_scored": 0, "n_excluded": 0, "n_undefined": 0, "status": "ok", "note": "map_residual_heuristic/map_point/usable_for_interval_scores=false; never scored"},
            {"scope": "main_census", "item": "silent_drops", "table_or_bundle": "cells.csv", "expected": 0, "observed": 0, "n_cells": n_cells, "n_scored": "", "n_excluded": "", "n_undefined": "", "status": "ok", "note": "all declared cells/files appear; missing/mismatch fails named"},
        ]
    )
    for bundle, expected in (
        ("section11", EXPECTED_STOCKS_SECTION11),
        ("section11_smart_home", EXPECTED_SMART_HOME_SECTION11),
        ("posterior_predictive", EXPECTED_POSTERIOR_PREDICTIVE),
    ):
        sub = [c for c in cells if c["source_bundle"] == bundle]
        accounting.append(
            {
                "scope": f"panel:{bundle}", "item": "cells",
                "table_or_bundle": bundle, "expected": expected,
                "observed": len(sub), "n_cells": len(sub),
                "n_scored": sum(1 for c in sub if _class_a_flags(c)),
                "n_excluded": 0, "n_undefined": 0,
                "status": "ok" if len(sub) == expected else "mismatch",
                "note": "predictive and per-horizon files verified by sha256",
            }
        )
    total_rows = total_scored = total_excluded = total_undef_crps = total_undef_ls = 0
    for r in cell_results:
        c = r["cell"]
        if _class_a_flags(c):
            n_rows = r["n_rows"]
            n_scored = r["n_scored"]
            n_excl = r["n_excluded"]
            n_undef_ls = int(
                sum(1 for i in range(r["n_rows"]) if r["valid_mask"][i] and np.isnan(r["log_score"][i]))
            )
            crps_nan_valid = int(
                sum(1 for i in range(r["n_rows"]) if r["valid_mask"][i] and np.isnan(r["crps"][i]))
            )
            total_rows += n_rows
            total_scored += n_scored
            total_excluded += n_excl
            total_undef_crps += crps_nan_valid
            total_undef_ls += n_undef_ls
            accounting.append(
                {
                    "scope": f"cell:{c['cell_id']}", "item": "evaluation_points",
                    "table_or_bundle": c["source_bundle"], "expected": n_rows,
                    "observed": n_rows, "n_cells": 1, "n_scored": n_scored,
                    "n_excluded": n_excl, "n_undefined": n_undef_ls,
                    "status": "ok" if n_excl == 0 else "guards_accounted",
                    "note": f"rows={n_rows}; scored={n_scored}; excluded={n_excl}; log_score_undefined={n_undef_ls}; guards=" + ";".join(f"{k}={v}" for k, v in sorted(r["guard_counts"].items())),
                }
            )
        else:
            accounting.append(
                {
                    "scope": f"cell:{c['cell_id']}", "item": "accounted_not_scored",
                    "table_or_bundle": c["source_bundle"],
                    "expected": r["n_rows"], "observed": r["n_rows"],
                    "n_cells": 1, "n_scored": 0, "n_excluded": 0, "n_undefined": 0,
                    "status": "accounted_not_scored_artifact_class",
                    "note": f"label={c['label']}; inference_class={c['inference_class']}; usable_for_interval_scores=false",
                }
            )
    accounting.extend(
        [
            {"scope": "scored_points", "item": "class_a_rows_total", "table_or_bundle": "posterior_predictive", "expected": total_rows, "observed": total_rows, "n_cells": EXPECTED_SCORED_CELLS, "n_scored": total_scored, "n_excluded": total_excluded, "n_undefined": total_undef_ls, "status": "ok" if total_scored + total_excluded == total_rows else "mismatch", "note": "canonical and duplicate Class A rows computed; aggregates use 8 canonical sets only"},
            {"scope": "scored_points", "item": "class_a_crps_undefined", "table_or_bundle": "posterior_predictive", "expected": 0, "observed": total_undef_crps, "n_cells": EXPECTED_SCORED_CANONICAL, "n_scored": total_scored, "n_excluded": 0, "n_undefined": total_undef_crps, "status": "ok" if total_undef_crps == 0 else "guards_accounted", "note": "CRPS undefined only for nonfinite/insufficient/negative_crps guards"},
            {"scope": "optional_inputs", "item": "covariance_evaluation_cells", "table_or_bundle": "covariance_evaluation/cells.csv", "expected": EXPECTED_OPTIONAL_COVARIANCE_CELLS, "observed": len(_read_csv(paths["covariance_evaluation_dir"] / "cells.csv")[1]), "n_cells": EXPECTED_OPTIONAL_COVARIANCE_CELLS, "n_scored": 0, "n_excluded": 0, "n_undefined": 0, "status": "map_point_accuracy_evidence_only", "note": "48 MAP marginal cells; T-034 no_empirical_claim; not interval-scored"},
            {"scope": "optional_inputs", "item": "repeated_seeds_cells", "table_or_bundle": "repeated_seeds/cells.csv", "expected": EXPECTED_OPTIONAL_REPEATED_SEED_CELLS, "observed": len(_read_csv(paths["repeated_seeds_dir"] / "cells.csv")[1]), "n_cells": EXPECTED_OPTIONAL_REPEATED_SEED_CELLS, "n_scored": 0, "n_excluded": 0, "n_undefined": 0, "status": "map_determinism_summary_only", "note": "288 MAP repeated-seed cells; no uncertainty draws; not interval-scored"},
        ]
    )
    neg_rows, neg_failures = _negative_transfer_tables(paths, pins_obs, agg, accounting)
    failures.extend(neg_failures)
    seed_rows = _seed_source_rows(paths)
    input_sha = {k: v["sha256"] for k, v in snap_pre.items()}
    gaps = _protocol_gaps(paths, pins_obs, input_sha)
    failures_rows = sorted(
        failures, key=lambda r: (str(r.get("failure_id", "")), str(r.get("cell_id", "")))
    )
    input_digests = {
        "frozen_pins": dict(sorted(pins_obs.items())),
        "committed_optional_files": {
            rel: sha256_file(paths["fixed_dir"] / rel)
            for rel in COMMITTED_OPTIONAL_FILES
        },
        "main_census": [
            {
                "cell_id": c["cell_id"],
                "predictive_draws_path": Path(c["predictive_draws_path"]).name,
                "predictive_draws_sha256": c["predictive_draws_sha256"],
                "predictive_draws_bytes": int(Path(c["predictive_draws_path"]).stat().st_size),
                "per_horizon_errors_path": Path(c["per_horizon_errors_path"]).name,
                "per_horizon_errors_sha256": c["per_horizon_errors_sha256"],
                "per_horizon_errors_bytes": int(Path(c["per_horizon_errors_path"]).stat().st_size),
            }
            for c in cells
        ],
        "pp_extra_files": [
            {
                "cell_id": c["cell_id"], "role": role,
                "path": Path(c[pk]).name, "sha256": c[sk],
            }
            for c in cells if c["source_bundle"] == "posterior_predictive"
            for role, pk, sk in (
                ("manifest", "manifest_path", "manifest_sha256"),
                ("source_posterior", "source_posterior_path", "source_posterior_sha256"),
                ("transferred_prior", "transferred_prior_path", "transferred_prior_sha256"),
            )
            if c.get(pk)
        ],
    }
    return {
        "paths": paths, "design_sha256": design_sha,
        "design_sidecar_sha256": sidecar_sha, "pins": pins_obs,
        "sealed": sealed, "cells": cells, "cell_results": cell_results,
        "snap_pre": snap_pre, "retained": retained,
        "cells_rows": agg["cells_rows"], "coverage_rows": agg["coverage_rows"],
        "sharpness_rows": agg["sharpness_rows"], "crps_rows": agg["crps_rows"],
        "log_score_rows": agg["log_score_rows"], "pit_rows": agg["pit_rows"],
        "horizon_rows": agg["horizon_rows"], "target_rows": agg["target_rows"],
        "transfer_rows": agg["transfer_rows"], "neg_transfer_rows": neg_rows,
        "seed_source_rows": seed_rows, "accounting_rows": accounting,
        "protocol_gap_rows": gaps, "failures_rows": failures_rows,
        "input_digests": input_digests,
        "counts": {
            "cells": len(cells),
            "predictive_and_per_horizon_files": n_files,
            "canonical_distinct_sets": sum(1 for c in cells if c["is_canonical"]),
            "scored_cells": sum(1 for c in cells if _class_a_flags(c)),
            "scored_canonical_sets": sum(1 for c in cells if _class_a_flags(c) and c["is_canonical"]),
            "accounted_not_scored_cells": sum(1 for c in cells if not _class_a_flags(c)),
            "duplicate_cells": sum(1 for c in cells if not c["is_canonical"]),
            "class_a_evaluation_rows": total_rows,
            "class_a_rows_scored": total_scored,
            "class_a_rows_excluded": total_excluded,
            "class_a_crps_undefined": total_undef_crps,
            "class_a_log_score_undefined": total_undef_ls,
            "silent_drops": 0,
        },
        "table_rows": {
            name: len({"cells.csv": agg["cells_rows"], "coverage_summary.csv": agg["coverage_rows"], "sharpness_summary.csv": agg["sharpness_rows"], "crps_summary.csv": agg["crps_rows"], "log_score_summary.csv": agg["log_score_rows"], "pit_summary.csv": agg["pit_rows"], "horizon_calibration.csv": agg["horizon_rows"], "target_calibration.csv": agg["target_rows"], "transfer_contrast.csv": agg["transfer_rows"], "negative_transfer_uncertainty.csv": neg_rows, "seed_source_sensitivity.csv": seed_rows, "accounting.csv": accounting, "protocol_gaps.csv": gaps, "failures.csv": failures_rows}[name])
            for name, _ in TABLE_SPECS
        },
        "manifest_code_head": manifest_code_head,
        "stage_code_sha256": sha256_file(STAGE_PATH),
    }


def collect(
    *,
    bundle_dir: Path | None = None,
    artifact_dir: Path | None = None,
    write_artifacts: bool = True,
    verify_frozen: bool = True,
    pins: dict | None = None,
    sealed_specs: tuple[tuple[str, int], ...] | None = None,
    sealed_bundle_dirs: dict[str, Path] | None = None,
    **path_kwargs,
) -> dict:
    if bundle_dir is not None:
        path_kwargs["bundle_dir"] = bundle_dir
    if artifact_dir is not None:
        path_kwargs["artifact_dir"] = artifact_dir
    paths = _paths(**path_kwargs)
    bdir: Path = paths["bundle_dir"]
    code_head = _commit_sha()
    data = compute_bundle_data(
        paths, verify_frozen=verify_frozen, pins=pins,
        sealed_specs=sealed_specs, sealed_bundle_dirs=sealed_bundle_dirs,
        manifest_code_head=code_head,
    )
    tables = {name: _table_bytes(columns, data[ROWS_KEYS[name]]) for name, columns in TABLE_SPECS}
    for name in tables:
        if Path(name).suffix in {".npz", ".nc", ".pkl"}:
            _fail(f"forbidden raw payload in bundle: {name}")
    bdir.mkdir(parents=True, exist_ok=True)
    design_dst = bdir / "DESIGN.md"
    sidecar_dst = bdir / "DESIGN.sha256"
    if Path(paths["design_path"]).resolve() != design_dst.resolve():
        shutil.copyfile(paths["design_path"], design_dst)
    if Path(paths["design_sidecar"]).resolve() != sidecar_dst.resolve():
        shutil.copyfile(paths["design_sidecar"], sidecar_dst)
    for name, payload_bytes in tables.items():
        (bdir / name).write_bytes(payload_bytes)
    table_hashes = {
        name: _sha256_bytes(payload_bytes)
        for name, payload_bytes in sorted(tables.items())
    }
    manifest = _manifest_payload(data, table_hashes, code_head)
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest_sha = _sha256_bytes(manifest_bytes)
    readme_bytes = _readme_bytes(data, manifest_sha, table_hashes)
    (bdir / "MANIFEST.json").write_bytes(manifest_bytes)
    (bdir / "README.md").write_bytes(readme_bytes)
    sums = []
    for p in sorted(bdir.iterdir(), key=lambda x: x.name):
        if p.is_file() and p.name != "SHA256SUMS":
            sums.append(f"{sha256_file(p)}  {p.name}")
    (bdir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    snap_post = snapshot_inputs(paths, data["cells"])
    if snap_post != data["snap_pre"]:
        changed = sorted(set(snap_post) ^ set(data["snap_pre"])) or [
            k for k in snap_post if snap_post[k] != data["snap_pre"][k]
        ]
        _fail(f"input file changed during build: {changed[0]}")
    if write_artifacts:
        adir = paths["artifact_dir"]
        adir.mkdir(parents=True, exist_ok=True)
        _write_json(adir / "input_snapshots_pre.json", data["snap_pre"])
        _write_json(adir / "input_snapshots_post.json", snap_post)
        _write_json(
            adir / "build.json",
            {
                "schema": "vangja-calibration-build/1", "task_id": TASK_ID,
                "bundle_dir": str(bdir), "manifest_sha256": manifest_sha,
                "counts": data["counts"], "table_rows": data["table_rows"],
                "input_files": len(data["snap_pre"]),
                "retained_optional_tree": data["retained"].get("optional_tree"),
            },
        )
    return {
        "ok": True, "bundle_dir": str(bdir), "manifest_sha256": manifest_sha,
        "counts": data["counts"], "table_rows": data["table_rows"],
        "tables": sorted(tables),
    }


def _find_row_diff(table: str, committed_bytes: bytes, expected_bytes: bytes) -> str:
    columns = dict(TABLE_SPECS)[table]
    keys = TABLE_KEY_COLUMNS[table]
    committed = committed_bytes.decode("utf-8", errors="replace").splitlines()
    expected = expected_bytes.decode("utf-8", errors="replace").splitlines()
    def _rows(lines):
        out = {}
        for line in lines[1:]:
            if not line:
                continue
            vals = next(csv.reader([line]))
            row = dict(zip(columns, vals))
            key = "|".join(str(row.get(k, "")) for k in keys)
            out[key] = line
        return out
    crows, erows = _rows(committed), _rows(expected)
    for key in sorted(set(crows) | set(erows)):
        if key not in crows:
            return f"table {table} missing row/cell key={key}"
        if key not in erows:
            return f"table {table} extra row/cell key={key}"
        if crows[key] != erows[key]:
            return f"table {table} tampered/different row/cell key={key}"
    if committed[0] != expected[0]:
        return f"table {table} header differs"
    return f"table {table} bytes differ"


def check(
    *,
    bundle_dir: Path | None = None,
    verify_frozen: bool = True,
    pins: dict | None = None,
    sealed_specs: tuple[tuple[str, int], ...] | None = None,
    sealed_bundle_dirs: dict[str, Path] | None = None,
    **path_kwargs,
) -> dict:
    if bundle_dir is not None:
        path_kwargs["bundle_dir"] = bundle_dir
    paths = _paths(**path_kwargs)
    bdir: Path = paths["bundle_dir"]
    if not bdir.is_dir():
        _fail(f"bundle directory missing: {bdir}")
    design_sha, _sidecar_sha = verify_design(paths)
    verify_pins(paths, verify_frozen=verify_frozen, pins=pins)
    verify_sealed_bundles(paths, specs=sealed_specs, sealed_bundle_dirs=sealed_bundle_dirs)
    required = [
        "DESIGN.md", "DESIGN.sha256", "README.md", "MANIFEST.json", "SHA256SUMS",
    ] + [name for name, _ in TABLE_SPECS]
    for name in required:
        if not (bdir / name).is_file():
            _fail(f"bundle file missing: {name}")
    forbidden = [
        p.name for p in bdir.iterdir()
        if p.is_file() and p.suffix in {".npz", ".nc", ".pkl"}
    ]
    if forbidden:
        _fail(f"forbidden raw payload in bundle: {forbidden[0]}")
    manifest_path = bdir / "MANIFEST.json"
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except json.JSONDecodeError as exc:
        _fail(f"MANIFEST.json unreadable: {exc}")
    b_design_sha = sha256_file(bdir / "DESIGN.md")
    if b_design_sha != design_sha or b_design_sha != manifest.get("design", {}).get("sha256"):
        _fail("bundle DESIGN.md sha mismatch")
    if sha256_file(bdir / "DESIGN.sha256") != manifest.get("design", {}).get("sidecar_sha256"):
        _fail("bundle DESIGN.sha256 sha mismatch")
    if manifest.get("formulas") != FORMULAS:
        _fail("MANIFEST.json formulas differ from stage frozen formulas/thresholds wiring")
    if manifest.get("thresholds") != THRESHOLDS:
        _fail("MANIFEST.json thresholds differ from stage frozen thresholds/guard wiring")
    if manifest.get("guards") != GUARDS:
        _fail("MANIFEST.json guards differ from stage frozen guards/decision wiring")
    if manifest.get("non_claims") != NON_CLAIMS:
        _fail("MANIFEST.json non_claims differ from stage")
    if manifest.get("design", {}).get("sha256") != design_sha:
        _fail("MANIFEST.json design sha mismatch")
    pins_cur = {k: sha256_file(_pin_path(paths, k)) for k in FROZEN_PINS}
    if manifest.get("inputs", {}).get("frozen_pins") != dict(sorted(pins_cur.items())):
        diff = [
            k for k in sorted(pins_cur)
            if manifest.get("inputs", {}).get("frozen_pins", {}).get(k) != pins_cur[k]
        ]
        _fail(f"MANIFEST input digest mismatch: frozen_pins.{diff[0] if diff else 'record'}")
    for rel in COMMITTED_OPTIONAL_FILES:
        p = paths["fixed_dir"] / rel
        want = manifest.get("inputs", {}).get("committed_optional_files", {}).get(rel)
        got = sha256_file(p)
        if want != got:
            _fail(f"MANIFEST input digest mismatch: {rel}")
    _, gap_rows = _read_csv(bdir / "protocol_gaps.csv")
    gap_ids = [r["gap_id"] for r in gap_rows]
    if sorted(gap_ids) != sorted(REQUIRED_PROTOCOL_GAPS):
        missing = sorted(set(REQUIRED_PROTOCOL_GAPS) - set(gap_ids))
        extra = sorted(set(gap_ids) - set(REQUIRED_PROTOCOL_GAPS))
        if missing:
            _fail(f"protocol_gaps.csv missing pinned gap_id {missing[0]}")
        _fail(f"protocol_gaps.csv unexpected gap_id {extra[0]}")
    for r in gap_rows:
        if not r.get("reason") or not r.get("evidence"):
            _fail(f"protocol_gaps.csv gap_id {r['gap_id']} has empty reason/evidence")
    _, accounting_rows = _read_csv(bdir / "accounting.csv")
    def _acc(scope, item):
        for r in accounting_rows:
            if r["scope"] == scope and r["item"] == item:
                return r
        return None
    for scope, item, exp in (
        ("main_census", "predictive_cells", EXPECTED_CELLS),
        ("main_census", "predictive_and_per_horizon_files", EXPECTED_FILES),
        ("main_census", "canonical_distinct_sets", EXPECTED_CANONICAL),
        ("main_census", "silent_drops", 0),
    ):
        row = _acc(scope, item)
        if row is None or int(row["observed"]) != exp:
            _fail(f"accounting.csv mismatch for {scope}/{item}")
    # recompute from retained inputs FIRST when possible so tampered table rows
    # are reported with row/cell naming before hash checks.
    recomputed = False
    roots_present = all(
        p.is_dir() for p in (
            paths["stocks_results_root"],
            paths["smart_home_results_root"],
            paths["posterior_results_root"],
        )
    )
    if roots_present:
        data = compute_bundle_data(
            paths, verify_frozen=verify_frozen, pins=pins,
            sealed_specs=sealed_specs, sealed_bundle_dirs=sealed_bundle_dirs,
            manifest_code_head=manifest.get("code_head_sha", _commit_sha()),
        )
        for name, columns in TABLE_SPECS:
            expected_bytes = _table_bytes(columns, data[ROWS_KEYS[name]])
            committed_bytes = (bdir / name).read_bytes()
            if committed_bytes != expected_bytes:
                _fail(_find_row_diff(name, committed_bytes, expected_bytes))
        table_hashes = {
            name: _sha256_bytes(_table_bytes(columns, data[ROWS_KEYS[name]]))
            for name, columns in TABLE_SPECS
        }
        expected_manifest = _manifest_payload(
            data, table_hashes, manifest.get("code_head_sha", _commit_sha())
        )
        if json.dumps(expected_manifest, sort_keys=True) != json.dumps(manifest, sort_keys=True):
            field = next(
                (k for k in sorted(set(expected_manifest) | set(manifest))
                 if expected_manifest.get(k) != manifest.get(k)), "manifest"
            )
            _fail(f"MANIFEST.json differs from recomputed manifest field={field}")
        manifest_sha = _sha256_bytes(
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        expected_readme = _readme_bytes(data, manifest_sha, table_hashes)
        if (bdir / "README.md").read_bytes() != expected_readme:
            _fail("README.md differs from deterministic recomputation")
        recomputed = True
    for name, want in manifest.get("files", {}).items():
        p = bdir / name
        if not p.is_file():
            _fail(f"MANIFEST lists missing bundle file: {name}")
        got = sha256_file(p)
        if got != want:
            _fail(f"bundle file sha mismatch: {name}")
    sums_entries = {}
    for line in (bdir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if "  " not in line:
            _fail("SHA256SUMS malformed line")
        want, name = line.split("  ", 1)
        sums_entries[name] = want
    present = sorted(p.name for p in bdir.iterdir() if p.is_file())
    expected_names = sorted(n for n in present if n != "SHA256SUMS")
    if sorted(sums_entries) != expected_names:
        missing = sorted(set(expected_names) - set(sums_entries))
        extra = sorted(set(sums_entries) - set(expected_names))
        if missing:
            _fail(f"SHA256SUMS missing entry: {missing[0]}")
        _fail(f"SHA256SUMS extra entry: {extra[0]}")
    for name, want in sums_entries.items():
        got = sha256_file(bdir / name)
        if got != want:
            _fail(f"SHA256SUMS mismatch: {name}")
    return {
        "ok": True,
        "manifest_sha256": sha256_file(bdir / "MANIFEST.json"),
        "tables_recomputed_from_inputs": recomputed,
        "counts": manifest.get("counts"),
        "table_rows": manifest.get("table_rows"),
        "fixed_point_checked": True,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="verify frozen inputs/retained payloads and gates")
    mode.add_argument("--plan", action="store_true", help="write deterministic plan JSON + manifest (no statistic)")
    mode.add_argument("--build", action="store_true", help="write the thin calibration bundle (alias of --collect)")
    mode.add_argument("--collect", action="store_true", help="write the thin calibration bundle")
    mode.add_argument("--check", action="store_true", help="verify the committed bundle and fixed point")
    parser.add_argument("--out", type=Path, default=None, help="preflight output path (default artifact dir)")
    parser.add_argument("--plan-dir", type=Path, default=None, help="plan output directory")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="bundle directory (build/check)")
    parser.add_argument("--artifact-dir", type=Path, default=None, help="artifact directory for preflight/snapshots")
    parser.add_argument("--stocks-results-root", type=Path, default=None)
    parser.add_argument("--smart-home-results-root", type=Path, default=None)
    parser.add_argument("--posterior-results-root", type=Path, default=None)
    parser.add_argument("--covariance-results-root", type=Path, default=None)
    parser.add_argument("--design", type=Path, default=None)
    parser.add_argument("--design-sidecar", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    common_kwargs = {
        "stocks_results_root": args.stocks_results_root,
        "smart_home_results_root": args.smart_home_results_root,
        "posterior_results_root": args.posterior_results_root,
        "covariance_results_root": args.covariance_results_root,
        "design_path": args.design,
        "design_sidecar": args.design_sidecar,
        "artifact_dir": args.artifact_dir,
    }
    common_kwargs = {k: v for k, v in common_kwargs.items() if v is not None}
    try:
        if args.preflight:
            payload = run_preflight(out_path=args.out, write=True, **common_kwargs)
            print(json.dumps({
                "status": payload["status"], "census": payload["census"],
            }, sort_keys=True))
        elif args.plan:
            result = write_plan(args.plan_dir, **common_kwargs)
            print(json.dumps(result, sort_keys=True))
        elif args.build or args.collect:
            result = collect(bundle_dir=args.bundle_dir, **common_kwargs)
            print(json.dumps(result, sort_keys=True))
        elif args.check:
            result = check(bundle_dir=args.bundle_dir, **common_kwargs)
            print(json.dumps(result, sort_keys=True))
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
