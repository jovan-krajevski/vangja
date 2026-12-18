# ruff: noqa: N999
"""Parametric-transfer sensitivity diagnostic stage (T-036 / PLAN P1-11).

    python fixed_case_studies/stocks/15_parametric_sensitivity.py --preflight
    python fixed_case_studies/stocks/15_parametric_sensitivity.py --plan
    python fixed_case_studies/stocks/15_parametric_sensitivity.py --build
    python fixed_case_studies/stocks/15_parametric_sensitivity.py --check

Pre-registered diagnostic-only design:
``fixed_case_studies/parametric_sensitivity/DESIGN.md`` + ``DESIGN.sha256``.
It inspects the retained source-posterior draws for the frozen model-declared
transferred variables of the stocks confirmation sources (24 distinct origins,
``lt_0 - slope`` size 1 + ``fs_0 - beta`` size 12 = 13 scalars each = 312) and
the 2 distinct smart-home temperature source draw sets (``fs_0 - beta`` size 10
each = 20), total 26 distinct source draw sets and 332 scalar rows.  No model
is fitted, no sampler/ADVI/MAP/NUTS is run, no data is fetched, no network/GPU/
HPC is used, no results tree is written and no model/config/src/frozen file is
changed.  Shape statistics are pre-registered adjusted Fisher-Pearson
skewness (``|g1| >= 1.0``) and Sarle's bimodality coefficient
(``BC = (g1^2+1)/(g2+3) >= 5/9``); the mechanical decision applies to the
strict-gate evidence-eligible sources only (the 2 well-mixed smart-home draw
sets); under-mixed stocks sources are descriptive-only and never enter the
trigger.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

STAGE = "parametric_sensitivity"
STUDY = "stocks+smart_home"
TASK_ID = "T-036"
BASE_SHA = "f86934c4d54b6fe5117619a2644f229162c8df3c"
BRANCH = "work/T-036-p111-parametric-sensitivity"
DESIGN_PATH_REL = "fixed_case_studies/parametric_sensitivity/DESIGN.md"
DESIGN_SIDECAR_REL = "fixed_case_studies/parametric_sensitivity/DESIGN.sha256"

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCKS_DIR = Path(__file__).resolve().parent
FIXED_DIR = Path(__file__).resolve().parents[1]
STAGE_PATH = Path(__file__).resolve()
PROTOCOL_DIR = FIXED_DIR / "protocol"
CONFIRMATION_DIR = FIXED_DIR / "confirmation"
SECTION11_DIR = FIXED_DIR / "section11"
SECTION11_SMART_HOME_DIR = FIXED_DIR / "section11_smart_home"
COVARIANCE_EVALUATION_DIR = FIXED_DIR / "covariance_evaluation"
COVARIANCE_COMPARISON_DIR = FIXED_DIR / "covariance_comparison"
POSTERIOR_PREDICTIVE_DIR = FIXED_DIR / "posterior_predictive"
MAP_MULTISTART_DIR = FIXED_DIR / "map_multistart"
MECHANISM_DIR = FIXED_DIR / "mechanism" / "summary"
SEASONAL_DIAGNOSTICS_DIR = FIXED_DIR / "seasonal_diagnostics"
BUNDLE_DIR = FIXED_DIR / "parametric_sensitivity"
DESIGN_PATH = BUNDLE_DIR / "DESIGN.md"
DESIGN_SIDECAR = BUNDLE_DIR / "DESIGN.sha256"
CONFIG_PATH = STOCKS_DIR / "config.py"
ORIGINS_PATH = PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv"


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
    MAIN_WORKTREE
    / ".pi"
    / "state"
    / "worktrees"
    / "T-021"
    / "fixed_case_studies"
    / "stocks"
    / "results"
    / "confirmation"
)
DEFAULT_SMART_HOME_RESULTS_ROOT = (
    MAIN_WORKTREE
    / ".pi"
    / "state"
    / "worktrees"
    / "T-022"
    / "fixed_case_studies"
    / "smart_home"
    / "results"
    / "main"
)
ARTIFACT_DIR = MAIN_WORKTREE / ".pi" / "artifacts" / "tasks" / TASK_ID
LEDGER_EXPERIMENTS_PATH = MAIN_WORKTREE / ".pi" / "state" / "EXPERIMENTS.jsonl"
UV_LOCK_PATH = REPO_ROOT / "uv.lock"

# Pre-registered frozen design pins (updated only before any statistic).
FROZEN_DESIGN_SHA = "cb82813864ea77e95e03ee1aebdf89aa6f4aa170bde1142fd9cda77afbc62d99"
FROZEN_DESIGN_SIDECAR_SHA = (
    "9751716d7ad66c0f99f7ac8b40613812abe5dfea2ccf1c84a6e062a6f281d32d"
)

# Frozen input pins (from the task brief / sealed bundles).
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
FROZEN_SECTION11_MANIFEST_SHA = (
    "c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc"
)
FROZEN_SECTION11_INDEX_SHA = (
    "132ef476a855ca4cff511693b6a179fac73101f80b9d974e6f7f827d39398752"
)
FROZEN_SECTION11_DIAG_SHA = (
    "40beb725b93426d662283d4042ec46444f6a206953cea8c2026cbf3a9e75d34b"
)
FROZEN_SECTION11_SMART_HOME_MANIFEST_SHA = (
    "a4134ece9292c981933cde21ac5848ada4e02891a2d25d669d66f2ba45b480df"
)
FROZEN_SECTION11_SMART_HOME_INDEX_SHA = (
    "465ce7ffb2411d02da7ff13db39d9480a39108edbef53de8161d82eaf1d2a8bf"
)
FROZEN_SECTION11_SMART_HOME_DIAG_SHA = (
    "d1e9e1455f0f22dbf99d3d4547b84e83a5be0d316ace340ec1107de20c90b08c"
)
FROZEN_COVARIANCE_EVAL_MANIFEST_SHA = (
    "3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f"
)
FROZEN_COVARIANCE_DESIGN_SHA = (
    "3d6d30d0f129a2dc360538287e8944fbb4df408d4df79ec3f95327ab9450ba11"
)
FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SHA = (
    "4581f3c71bf9067f307789d7396b77510edece2d03d8af6894eb8275f1549632"
)
FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SIDECAR_SHA = (
    "17b01aad4820b09be9ee5721874eb4d2d8e1372583e0af8b3dca713ff51b3339"
)
FROZEN_MAP_MANIFEST_SHA = (
    "64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3"
)
FROZEN_MECHANISM_MANIFEST_SHA = (
    "28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77"
)
FROZEN_SEASONAL_MANIFEST_SHA = (
    "14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238"
)

# Frozen census / accounting / thresholds / guards.
EXPECTED_ORIGINS = 24
STOCK_SOURCE_COPIES_PER_ORIGIN = 4
STOCK_TRANSFERRED_PRIOR_ROWS_PER_ORIGIN = 2
SMART_HOME_LABELS = ("primary", "origin_apr", "origin_jul")
SMART_HOME_SHARED_LABELS = ("origin_apr", "primary")
SMART_HOME_DISTINCT_LABELS = ("origin_jul",)
SMART_HOME_SOURCE_FILES = 18
SMART_HOME_TRANSFERRED_PRIOR_ROWS = 9
SMART_HOME_DRAWS = 2000
STOCK_DRAWS = 1000
STOCKS_DECLARED = (("lt_0 - slope", 1), ("fs_0 - beta", 12))
SMART_HOME_DECLARED = (("fs_0 - beta", 10),)
EXPECTED_STOCK_SOURCES = 24
EXPECTED_SMART_HOME_SOURCES = 2
EXPECTED_TOTAL_SOURCES = 26
EXPECTED_STOCK_SCALARS = 312
EXPECTED_SMART_HOME_SCALARS = 20
EXPECTED_TOTAL_SCALARS = 332
EXPECTED_ACCOUNTING = {
    ("stocks", "lt_0 - slope"): (24, 24),
    ("stocks", "fs_0 - beta"): (24, 288),
    ("smart_home", "fs_0 - beta"): (2, 20),
    ("total", "all"): (26, 332),
}

SKEWNESS_THRESHOLD = 1.0
BIMODALITY_THRESHOLD = 5.0 / 9.0
BIMODALITY_THRESHOLD_FRACTION = "5/9"
SOURCE_USABILITY_THRESHOLDS = {
    "max_r_hat": 1.01,
    "min_ess_bulk": 400.0,
    "min_ess_tail": 400.0,
    "min_bfmi": 0.3,
    "max_divergences": 0,
    "max_tree_depth_hits": 0,
}
MIN_FREE_BYTES = 3 * 1024**3
ACTIVE_EXPERIMENT_STATUSES = ("queued", "running", "collecting", "requeue_requested")

FORMULAS = {
    "mean": "mean = (1/n) * sum_i x_i",
    "sd": "sd = sqrt((1/(n-1)) * sum_i (x_i - mean)^2) (ddof=1)",
    "central_moments": "m_k = (1/n) * sum_i (x_i - mean)^k for k=2,3,4",
    "skewness": "g1 = sqrt(n*(n-1))/(n-2) * m3 / m2^(3/2) (adjusted Fisher-Pearson)",
    "excess_kurtosis": (
        "g2 = ((n-1)/((n-2)*(n-3))) * ((n+1)*(m4/m2^2 - 3) + 6) "
        "(bias-corrected Fisher excess kurtosis)"
    ),
    "bimodality": "BC = (g1^2 + 1) / (g2 + 3) (Sarle bimodality coefficient, heuristic only)",
    "flags": (
        "strong_skew = defined(g1) and |g1| >= 1.0; "
        "bimodal = defined(BC) and BC >= 5/9; flagged = strong_skew or bimodal"
    ),
    "guards": (
        "n<3 -> g1 null insufficient_n; n<4 -> g2/BC null insufficient_n; "
        "m2<=0 -> zero_variance; non-finite -> null nonfinite; "
        "g2+3<=0 -> BC null nonpositive_denominator"
    ),
    "flattening": (
        "posterior[var].stack(__sample__=['chain','draw']).transpose('__sample__', ...)"
        " -> reshape(n_draws, -1); concatenate declared variables in declaration order; "
        "sha256(contiguous float64 bytes) = source_draws_sha256"
    ),
}

RULE_TEXT = (
    "Every declared transferred scalar coordinate enters the per-source rule with no "
    "selection or re-weighting and no cross-source pooling. Evidence-eligible sources "
    "are those passing the strict source usability gate (max R-hat < 1.01, min ESS-bulk "
    "> 400, min ESS-tail > 400, min BFMI > 0.3, 0 divergences, 0 max-tree-depth hits). "
    "If n_evidence_eligible_sources == 0 or any evidence-eligible scalar has undefined "
    "g1 or BC -> inconclusive; else if any evidence-eligible source has a flagged scalar "
    "(|g1| >= 1.0 or BC >= 5/9) -> sensitivity_required; else -> sensitivity_not_required. "
    "Under-mixed stocks sources are descriptive-only and never enter the trigger."
)

NON_CLAIMS = [
    "No new fit, refit, sampler (ADVI/MAP/NUTS) or target/source fit was performed.",
    "No data fetch, network, GPU or HPC was used; no protocol/frozen/config/src/model change was made.",
    "No alternative approximation or compared model was run; moment matching is not validated and future sensitivity need is not ruled out.",
    "No posterior-validity or absence-of-skewness/multimodality claim is made for the 24 under-mixed stocks sources; their shape statistics are descriptive-only.",
    "Sarle BC is a moment-based heuristic, not a multimodality test, not calibrated for these posteriors, and can be driven by skewness or heavy tails.",
    "Inspection is marginal-only; joint dependence, joint multimodality and covariance structure are not tested; shape point estimates use autocorrelated MCMC draws with no uncertainty intervals.",
    "Decision scope is the 2 usable smart-home temperature draw sets (same model/seed, overlapping context windows; not independent studies/populations).",
    "No covariance or joint-vs-marginal transfer claim (T-034 no_empirical_claim).",
    "No calibration, coverage, CRPS, PIT, sharpness or interval-validity claim (P2-1).",
    "No seasonal-potential claim (P1-8); no forecast accuracy, significance, multiplicity, causal or seed-distribution claim.",
    "No configuration selection, ranking or re-scoring; no section-11 or new-confirmation claim; no paper/** or CLAIMS.json edit.",
    "One frozen source panel only (24 stock origins / 2 smart-home draw sets); no cross-source pooling.",
]

RESIDUAL_RISKS = [
    "24/24 stocks sources are under-mixed (0 usable under the strict gate); stock shape statistics are descriptive draws only with no posterior-validity claim and do not establish absence of skewness/multimodality for stock transfer.",
    "Only 2 distinct smart-home temperature source draw sets exist over 3 split labels (primary and origin_apr share one set, origin_jul is distinct); both are from the same temperature model and seed 42 with overlapping context windows, not independent studies or populations.",
    "Inspection is marginal-only; joint dependence and joint multimodal structure were not tested; shape point estimates use autocorrelated MCMC draws with no uncertainty intervals.",
    "Smart-home diagnostics are recomputed from retained draws with fit_info_sha256=null (no fit-info sidecar).",
    "Sarle BC is a moment-based heuristic not calibrated for these posteriors and can be driven by skewness or heavy tails.",
    "No alternative approximation or compared model was run; no fit/model/src/config change occurred; one frozen source panel only.",
    "No covariance, calibration, coverage, CRPS, PIT, sharpness, interval-validity, accuracy, significance, causal, selection, ranking, re-scoring, seed-distribution, section-11, new-confirmation or paper claim.",
    "Retained source draws are machine-local and gitignored; clean-clone verification is limited to committed index hashes, tables, frozen inputs and the fixed point; coordinated bundle rewrites have the documented fixed-point ceiling.",
]

SMALLEST_DECISION_REQUIRED = (
    "Authorize a separate pre-registered compared alternative-approximation sensitivity/"
    "model change for the flagged transferred variables/sources (no fit or model/src/"
    "config change in this task; P1-11 remains open)."
)
SMALLEST_DECISION_INCONCLUSIVE = (
    "Authorize a source refit / valid usable source panel, or accept that the inspection "
    "cannot decide (no fit or model/src/config change in this task; P1-11 remains open)."
)

SOURCE_INVENTORY_COLUMNS = [
    "source_id",
    "study",
    "labels",
    "origin_or_split_labels",
    "source_method",
    "source_inference_class",
    "source_seed",
    "n_chains",
    "n_draws_per_chain",
    "n_draws",
    "n_params",
    "max_r_hat",
    "min_ess_bulk",
    "min_ess_tail",
    "min_bfmi",
    "n_divergences",
    "n_max_tree_depth_hits",
    "target_accept",
    "fit_info_sha256",
    "source_usable",
    "usability_verdict",
    "gate_failures",
    "descriptive_only",
    "evidence_eligible",
    "n_source_posterior_files",
    "source_posterior_files",
    "source_posterior_sha256s",
    "source_posterior_file",
    "source_posterior_file_sha256",
    "n_transferred_prior_rows",
    "transferred_prior_files",
    "transferred_prior_sha256s",
    "transferred_prior_source_draws_sha256",
    "declared_variables",
    "declared_sizes",
    "n_declared_scalars",
    "source_draws_sha256",
]
PARAMETER_SHAPE_COLUMNS = [
    "source_id",
    "study",
    "labels",
    "variable",
    "scalar_index",
    "n",
    "mean",
    "sd",
    "skewness",
    "abs_skewness",
    "excess_kurtosis",
    "bimodality_coefficient",
    "skewness_threshold",
    "bimodality_threshold",
    "strong_skew",
    "bimodal",
    "flagged",
    "skew_reason",
    "kurtosis_reason",
    "bc_reason",
    "source_usable",
    "evidence_eligible",
    "descriptive_only",
]
SUMMARY_BY_SOURCE_COLUMNS = [
    "source_id",
    "study",
    "labels",
    "n_declared_scalars",
    "n_scalars_with_defined_skewness",
    "n_scalars_with_defined_bimodality",
    "n_undefined_skewness",
    "n_undefined_bimodality",
    "strong_skew_count",
    "bimodal_count",
    "flagged_count",
    "frac_strong_skew",
    "frac_bimodal",
    "frac_flagged",
    "max_abs_skewness",
    "max_bimodality_coefficient",
    "source_usable",
    "evidence_eligible",
    "descriptive_only",
    "source_flagged",
    "counts_toward_decision",
]
ACCOUNTING_COLUMNS = [
    "scope",
    "study",
    "variable",
    "expected_sources",
    "accounted_sources",
    "expected_scalars",
    "accounted_scalars",
    "dropped_scalars",
    "counts_ok",
    "strong_skew_count",
    "bimodal_count",
    "flagged_count",
    "frac_strong_skew",
    "frac_bimodal",
    "frac_flagged",
    "max_abs_skewness",
    "max_bimodality_coefficient",
    "eligible_sources",
    "eligible_scalars",
    "eligible_flagged_scalars",
    "descriptive_only_sources",
    "descriptive_only_scalars",
    "descriptive_only_flagged_scalars",
    "thresholds_match",
]
PROTOCOL_GAPS_COLUMNS = ["gap_id", "study", "gap", "consequence", "non_claim"]
FAILURE_COLUMNS = ["failure_id", "source_id", "study", "stage", "error"]

BUNDLE_TABLE_FILES = (
    "source_inventory.csv",
    "parameter_shape_summary.csv",
    "summary_by_source.csv",
    "accounting.csv",
    "sensitivity_decision.json",
    "protocol_gaps.csv",
    "failures.csv",
)

HISTORICAL_PROVENANCE_BUNDLE = "historical" + "_provenance"

SEALED_BUNDLE_NAMES = (
    "confirmation",
    "section11",
    "section11_smart_home",
    "map_multistart",
    HISTORICAL_PROVENANCE_BUNDLE,
    "negative_control",
    "repeated_seeds",
    "posterior_predictive",
    "negative_transfer",
    "four_arm",
    "covariance_evaluation",
    "seasonal_diagnostics",
    "reaudit",
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_json(payload) -> str:
    return _sha256_text(_json_text(payload))


def _json_text(payload) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload) -> None:
    _atomic_write_text(path, _json_text(payload))


def _cell_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (float, np.floating)):
        val = float(value)
        return repr(val) if math.isfinite(val) else ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def _csv_text(rows: list[dict], columns: list[str]) -> str:
    buf = []
    from io import StringIO

    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_cell_value(row.get(col)) for col in columns])
    buf.append(out.getvalue())
    return "".join(buf)


def _atomic_write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    _atomic_write_text(path, _csv_text(rows, columns))


def _read_csv_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        rows = [{k: (v if v is not None else "") for k, v in row.items()} for row in reader]
    return header, rows


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    return _read_csv_table(path)[1]


def _display_path(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def _normalise_retained_roots(record: dict | None) -> dict | None:
    """Canonicalise host-absolute retained-source roots to repo-relative ones.

    The frozen T-036 manifest recorded two roots as absolute paths because
    they lived outside that task worktree.  A checkout at any other path must
    still verify the same bundle (audit R-006); normalize the recorded strings
    for comparison without editing the sealed manifest.
    """
    if not isinstance(record, dict):
        return record
    out = dict(record)
    for key in ("stocks_results_root", "smart_home_results_root"):
        value = out.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute():
            continue
        candidate = Path(value)
        try:
            out[key] = candidate.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            marker = "/.pi/"
            if marker in value:
                out[key] = ".pi/" + value.split(marker, 1)[1]
    return out


def _commit_sha_or_unknown() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "unknown"


def _environment() -> dict:
    from importlib import metadata

    names = (
        "vangja",
        "pymc",
        "arviz",
        "numpy",
        "pandas",
        "xarray",
        "h5netcdf",
        "h5py",
        "pytensor",
        "scikit-learn",
    )
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    versions["python"] = sys.version.split()[0]
    return versions


def _thread_env() -> dict:
    keys = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "JAX_PLATFORMS",
        "XLA_FLAGS",
        "PYTHONUNBUFFERED",
    )
    return {key: os.environ.get(key) for key in keys}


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


def _verify_sums_dir(directory: Path, label: str, *, root_relative: bool = False) -> dict:
    directory = Path(directory)
    sums_path = directory / "SHA256SUMS"
    if not sums_path.exists():
        raise SystemExit(f"sealed bundle {label}: missing SHA256SUMS at {sums_path}")
    cwd = REPO_ROOT if root_relative else directory
    proc = subprocess.run(
        ["sha256sum", "-c", str(sums_path)] if root_relative else ["sha256sum", "-c", "SHA256SUMS"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(
            f"sealed bundle {label}: SHA256SUMS verification failed: "
            f"{(proc.stderr or proc.stdout).strip()[-400:]}"
        )
    sums = _parse_sha256sums(sums_path)
    return {
        "ok": True,
        "files": len(sums),
        "checks": len([line for line in proc.stdout.splitlines() if line.strip()]),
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
            f"preflight failed: disk free {usage.free} bytes < required {required_bytes} bytes"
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
# Design / frozen input verification
# ---------------------------------------------------------------------------


def design_info(
    design_path: Path | None = None,
    sidecar_path: Path | None = None,
    *,
    verify_frozen: bool = True,
) -> dict:
    design = Path(design_path) if design_path is not None else DESIGN_PATH
    sidecar = Path(sidecar_path) if sidecar_path is not None else DESIGN_SIDECAR
    if not design.exists() or not sidecar.exists():
        raise SystemExit(
            "preflight failed: pre-registered DESIGN.md/DESIGN.sha256 missing "
            f"({design} / {sidecar}); commit them before any statistic."
        )
    actual = _sha256(design)
    text = sidecar.read_text(encoding="utf-8").strip()
    stored = text.split()[0] if text else ""
    if actual != stored:
        raise SystemExit(
            f"preflight failed: DESIGN.md does not match DESIGN.sha256 ({actual} != {stored})"
        )
    if verify_frozen and actual != FROZEN_DESIGN_SHA:
        raise SystemExit(
            f"preflight failed: DESIGN.md sha256 {actual} != frozen T-036 design {FROZEN_DESIGN_SHA}"
        )
    sidecar_sha = _sha256(sidecar)
    if verify_frozen and sidecar_sha != FROZEN_DESIGN_SIDECAR_SHA:
        raise SystemExit(
            "preflight failed: DESIGN.sha256 sha256 "
            f"{sidecar_sha} != frozen {FROZEN_DESIGN_SIDECAR_SHA}"
        )
    return {
        "path": _display_path(design),
        "sha256": actual,
        "sidecar_path": _display_path(sidecar),
        "sidecar_sha256": sidecar_sha,
    }


def _verify_sha_file(path: Path, expected: str, label: str) -> str:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"preflight failed: missing {label}: {path}")
    actual = _sha256(path)
    if actual != expected:
        raise SystemExit(
            f"preflight failed: {label} sha256 mismatch: {path} {actual} != {expected}"
        )
    return actual


def _load_origins(protocol_dir: Path | None = None, *, verify_frozen: bool = True) -> dict:
    pdir = Path(protocol_dir) if protocol_dir is not None else PROTOCOL_DIR
    csv_path = pdir / "CONFIRMATION_ORIGINS.csv"
    sidecar = pdir / "CONFIRMATION_ORIGINS.sha256"
    if not csv_path.exists() or not sidecar.exists():
        raise SystemExit(
            f"preflight failed: missing confirmation origins or sidecar ({csv_path} / {sidecar})"
        )
    actual = _sha256(csv_path)
    if verify_frozen and actual != FROZEN_ORIGINS_SHA:
        raise SystemExit(
            "preflight failed: CONFIRMATION_ORIGINS.csv sha256 mismatch: "
            f"{actual} != {FROZEN_ORIGINS_SHA}"
        )
    sidecar_text = sidecar.read_text(encoding="utf-8").strip()
    stored = sidecar_text.split()[0] if sidecar_text else ""
    if stored != actual:
        raise SystemExit(
            f"preflight failed: CONFIRMATION_ORIGINS.csv sha256 {actual} != sidecar {stored}"
        )
    sidecar_sha = _sha256(sidecar)
    if verify_frozen and sidecar_sha != FROZEN_ORIGINS_SIDECAR_SHA:
        raise SystemExit(
            f"preflight failed: CONFIRMATION_ORIGINS.sha256 sha256 {sidecar_sha} != frozen "
            f"{FROZEN_ORIGINS_SIDECAR_SHA}"
        )
    rows = _read_csv_rows(csv_path)
    origins = [row.get("origin", "") for row in rows]
    if len(origins) != EXPECTED_ORIGINS or len(set(origins)) != EXPECTED_ORIGINS:
        raise SystemExit(
            f"preflight failed: expected {EXPECTED_ORIGINS} distinct origins, got "
            f"{len(origins)} rows / {len(set(origins))} distinct"
        )
    if any(not origin for origin in origins):
        raise SystemExit("preflight failed: CONFIRMATION_ORIGINS.csv has empty origin")
    return {
        "path": _display_path(csv_path),
        "sha256": actual,
        "sidecar_path": _display_path(sidecar),
        "sidecar_sha256": sidecar_sha,
        "rows": len(origins),
        "origins": origins,
    }


def _verify_frozen_files(
    *,
    config_path: Path | None = None,
    protocol_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    section11_smart_home_dir: Path | None = None,
    covariance_eval_dir: Path | None = None,
    covariance_design_dir: Path | None = None,
    posterior_predictive_dir: Path | None = None,
    map_dir: Path | None = None,
    mechanism_dir: Path | None = None,
    seasonal_dir: Path | None = None,
    uv_lock_path: Path | None = None,
    sealed_bundle_dirs: dict[str, Path] | None = None,
) -> dict:
    cfg = Path(config_path) if config_path is not None else CONFIG_PATH
    config_sha = _verify_sha_file(cfg, FROZEN_CONFIG_SHA, "stocks/config.py")
    origins = _load_origins(protocol_dir, verify_frozen=True)

    conf = Path(confirmation_dir) if confirmation_dir is not None else CONFIRMATION_DIR
    conf_manifest = _verify_sha_file(
        conf / "MANIFEST.json", FROZEN_CONFIRMATION_MANIFEST_SHA, "confirmation/MANIFEST.json"
    )
    conf_sums = _verify_sums_dir(conf, "confirmation")
    conf_cells = _verify_sha_file(
        conf / "cells.csv", FROZEN_CONFIRMATION_CELLS_SHA, "confirmation/cells.csv"
    )
    conf_cells_rows = len(_read_csv_rows(conf / "cells.csv"))
    if conf_cells_rows != 96:
        raise SystemExit(
            f"preflight failed: confirmation/cells.csv rows {conf_cells_rows} != 96"
        )

    s11 = Path(section11_dir) if section11_dir is not None else SECTION11_DIR
    s11_manifest = _verify_sha_file(
        s11 / "MANIFEST.json", FROZEN_SECTION11_MANIFEST_SHA, "section11/MANIFEST.json"
    )
    s11_sums = _verify_sums_dir(s11, "section11")
    s11_index = _verify_sha_file(
        s11 / "index.csv", FROZEN_SECTION11_INDEX_SHA, "section11/index.csv"
    )
    s11_diag = _verify_sha_file(
        s11 / "diagnostics.csv", FROZEN_SECTION11_DIAG_SHA, "section11/diagnostics.csv"
    )

    sh = Path(section11_smart_home_dir) if section11_smart_home_dir is not None else SECTION11_SMART_HOME_DIR
    sh_manifest = _verify_sha_file(
        sh / "MANIFEST.json",
        FROZEN_SECTION11_SMART_HOME_MANIFEST_SHA,
        "section11_smart_home/MANIFEST.json",
    )
    sh_sums = _verify_sums_dir(sh, "section11_smart_home")
    sh_index = _verify_sha_file(
        sh / "index.csv", FROZEN_SECTION11_SMART_HOME_INDEX_SHA, "section11_smart_home/index.csv"
    )
    sh_diag = _verify_sha_file(
        sh / "diagnostics.csv",
        FROZEN_SECTION11_SMART_HOME_DIAG_SHA,
        "section11_smart_home/diagnostics.csv",
    )

    cov_eval = Path(covariance_eval_dir) if covariance_eval_dir is not None else COVARIANCE_EVALUATION_DIR
    cov_eval_manifest = _verify_sha_file(
        cov_eval / "MANIFEST.json",
        FROZEN_COVARIANCE_EVAL_MANIFEST_SHA,
        "covariance_evaluation/MANIFEST.json",
    )
    cov_design = Path(covariance_design_dir) if covariance_design_dir is not None else COVARIANCE_COMPARISON_DIR
    cov_design_sha = _verify_sha_file(
        cov_design / "DESIGN.md",
        FROZEN_COVARIANCE_DESIGN_SHA,
        "covariance_comparison/DESIGN.md",
    )
    cov_design_sidecar = cov_design / "DESIGN.sha256"
    if not cov_design_sidecar.exists():
        raise SystemExit(f"preflight failed: missing {cov_design_sidecar}")
    cov_sidecar_text = cov_design_sidecar.read_text(encoding="utf-8").strip()
    if not cov_sidecar_text or cov_sidecar_text.split()[0] != cov_design_sha:
        raise SystemExit(
            "preflight failed: covariance_comparison/DESIGN.sha256 does not match DESIGN.md"
        )

    pp = Path(posterior_predictive_dir) if posterior_predictive_dir is not None else POSTERIOR_PREDICTIVE_DIR
    pp_design = _verify_sha_file(
        pp / "DESIGN.md",
        FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SHA,
        "posterior_predictive/DESIGN.md",
    )
    pp_sidecar_sha = _verify_sha_file(
        pp / "DESIGN.sha256",
        FROZEN_POSTERIOR_PREDICTIVE_DESIGN_SIDECAR_SHA,
        "posterior_predictive/DESIGN.sha256",
    )
    pp_sidecar_text = (pp / "DESIGN.sha256").read_text(encoding="utf-8").strip()
    if not pp_sidecar_text or pp_sidecar_text.split()[0] != pp_design:
        raise SystemExit(
            "preflight failed: posterior_predictive/DESIGN.sha256 does not match DESIGN.md"
        )

    mp = Path(map_dir) if map_dir is not None else MAP_MULTISTART_DIR
    map_manifest = _verify_sha_file(
        mp / "MANIFEST.json", FROZEN_MAP_MANIFEST_SHA, "map_multistart/MANIFEST.json"
    )
    mech = Path(mechanism_dir) if mechanism_dir is not None else MECHANISM_DIR
    mech_manifest = _verify_sha_file(
        mech / "MANIFEST.json",
        FROZEN_MECHANISM_MANIFEST_SHA,
        "mechanism/summary/MANIFEST.json",
    )
    seas = Path(seasonal_dir) if seasonal_dir is not None else SEASONAL_DIAGNOSTICS_DIR
    seas_manifest = _verify_sha_file(
        seas / "MANIFEST.json",
        FROZEN_SEASONAL_MANIFEST_SHA,
        "seasonal_diagnostics/MANIFEST.json",
    )

    if sealed_bundle_dirs is not None:
        bundle_dirs = {name: Path(path) for name, path in sealed_bundle_dirs.items()}
    else:
        bundle_dirs = {
            "confirmation": conf,
            "section11": s11,
            "section11_smart_home": sh,
            "map_multistart": mp,
            HISTORICAL_PROVENANCE_BUNDLE: FIXED_DIR / HISTORICAL_PROVENANCE_BUNDLE,
            "negative_control": FIXED_DIR / "negative_control",
            "repeated_seeds": FIXED_DIR / "repeated_seeds",
            "posterior_predictive": pp,
            "negative_transfer": FIXED_DIR / "negative_transfer",
            "four_arm": FIXED_DIR / "four_arm",
            "covariance_evaluation": cov_eval,
            "seasonal_diagnostics": seas,
            "reaudit": FIXED_DIR / "reaudit",
        }
    sealed = {}
    for name in SEALED_BUNDLE_NAMES:
        if name not in bundle_dirs:
            raise SystemExit(f"preflight failed: missing sealed bundle directory '{name}'")
        sealed[name] = _verify_sums_dir(
            bundle_dirs[name], name, root_relative=(name == "reaudit")
        )

    lock_path = Path(uv_lock_path) if uv_lock_path is not None else UV_LOCK_PATH
    if not lock_path.exists():
        raise SystemExit(f"preflight failed: missing uv.lock at {lock_path}")

    return {
        "stocks_config": {"path": _display_path(cfg), "sha256": config_sha},
        "confirmation_origins_csv": {**origins},
        "confirmation_manifest_json": {
            "path": _display_path(conf / "MANIFEST.json"),
            "sha256": conf_manifest,
        },
        "confirmation_cells_csv": {
            "path": _display_path(conf / "cells.csv"),
            "sha256": conf_cells,
            "rows": conf_cells_rows,
        },
        "confirmation_sums": conf_sums,
        "section11_manifest_json": {
            "path": _display_path(s11 / "MANIFEST.json"),
            "sha256": s11_manifest,
        },
        "section11_index_csv": {
            "path": _display_path(s11 / "index.csv"),
            "sha256": s11_index,
        },
        "section11_diagnostics_csv": {
            "path": _display_path(s11 / "diagnostics.csv"),
            "sha256": s11_diag,
        },
        "section11_sums": s11_sums,
        "section11_smart_home_manifest_json": {
            "path": _display_path(sh / "MANIFEST.json"),
            "sha256": sh_manifest,
        },
        "section11_smart_home_index_csv": {
            "path": _display_path(sh / "index.csv"),
            "sha256": sh_index,
        },
        "section11_smart_home_diagnostics_csv": {
            "path": _display_path(sh / "diagnostics.csv"),
            "sha256": sh_diag,
        },
        "section11_smart_home_sums": sh_sums,
        "covariance_evaluation_manifest_json": {
            "path": _display_path(cov_eval / "MANIFEST.json"),
            "sha256": cov_eval_manifest,
        },
        "covariance_comparison_design_md": {
            "path": _display_path(cov_design / "DESIGN.md"),
            "sha256": cov_design_sha,
            "sidecar_sha256": _sha256(cov_design_sidecar),
        },
        "posterior_predictive_design_md": {
            "path": _display_path(pp / "DESIGN.md"),
            "sha256": pp_design,
            "sidecar_sha256": pp_sidecar_sha,
        },
        "map_multistart_manifest_json": {
            "path": _display_path(mp / "MANIFEST.json"),
            "sha256": map_manifest,
        },
        "mechanism_summary_manifest_json": {
            "path": _display_path(mech / "MANIFEST.json"),
            "sha256": mech_manifest,
        },
        "seasonal_diagnostics_manifest_json": {
            "path": _display_path(seas / "MANIFEST.json"),
            "sha256": seas_manifest,
        },
        "sealed_bundles": sealed,
        "uv_lock": {
            "path": _display_path(lock_path),
            "sha256": _sha256(lock_path),
        },
    }


# ---------------------------------------------------------------------------
# Shape statistics and decision rule
# ---------------------------------------------------------------------------


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and bool(
        math.isfinite(float(value))
    )


def shape_statistics(values) -> dict:
    """Pre-registered unitless shape statistics with frozen guards.

    Exact formulas:
      g1 = sqrt(n*(n-1))/(n-2) * m3 / m2^(3/2)
      g2 = ((n-1)/((n-2)*(n-3))) * ((n+1)*(m4/m2^2 - 3) + 6)
      BC = (g1^2 + 1) / (g2 + 3)
    """
    arr = np.asarray(values, dtype=float).ravel()
    n = int(arr.size)
    result = {
        "n": n,
        "mean": None,
        "sd": None,
        "skewness": None,
        "excess_kurtosis": None,
        "bimodality_coefficient": None,
        "skew_reason": "",
        "kurtosis_reason": "",
        "bc_reason": "",
    }
    if n == 0:
        result["skew_reason"] = result["kurtosis_reason"] = result["bc_reason"] = "insufficient_n"
        return result
    if not bool(np.all(np.isfinite(arr))):
        finite = arr[np.isfinite(arr)]
        if finite.size:
            result["mean"] = float(np.mean(finite))
            if finite.size >= 2:
                result["sd"] = float(np.std(finite, ddof=1))
        result["skew_reason"] = result["kurtosis_reason"] = result["bc_reason"] = "nonfinite"
        return result
    mean = float(np.mean(arr))
    result["mean"] = mean
    centered = arr - mean
    sumsq = float(np.sum(centered**2))
    m2 = sumsq / n
    if n >= 2:
        result["sd"] = float(math.sqrt(sumsq / (n - 1)))
    # Small-n guards take precedence over zero-variance for undefined statistics.
    if n >= 3 and m2 > 0.0:
        m3 = float(np.mean(centered**3))
        g1 = float(math.sqrt(n * (n - 1)) / (n - 2) * m3 / (m2**1.5))
        if math.isfinite(g1):
            result["skewness"] = g1
        else:
            result["skew_reason"] = "nonfinite"
    else:
        if n < 3:
            result["skew_reason"] = "insufficient_n"
        else:
            result["skew_reason"] = "zero_variance"
    if n >= 4 and m2 > 0.0:
        m4 = float(np.mean(centered**4))
        kurt = float(
            ((n - 1) / ((n - 2) * (n - 3)))
            * ((n + 1) * (m4 / (m2**2) - 3.0) + 6.0)
        )
        if math.isfinite(kurt):
            result["excess_kurtosis"] = kurt
        else:
            result["kurtosis_reason"] = "nonfinite"
    else:
        if n < 4:
            result["kurtosis_reason"] = "insufficient_n"
        else:
            result["kurtosis_reason"] = "zero_variance"
    g1 = result["skewness"]
    g2 = result["excess_kurtosis"]
    if g1 is None or g2 is None:
        if result["skew_reason"] == "nonfinite" or result["kurtosis_reason"] == "nonfinite":
            result["bc_reason"] = "nonfinite"
        elif "insufficient_n" in (result["skew_reason"], result["kurtosis_reason"]):
            result["bc_reason"] = "insufficient_n"
        else:
            result["bc_reason"] = result["skew_reason"] or result["kurtosis_reason"]
        return result
    denom = g2 + 3.0
    if not math.isfinite(denom) or denom <= 0.0:
        result["bc_reason"] = "nonpositive_denominator"
        return result
    bc = float((g1 * g1 + 1.0) / denom)
    if math.isfinite(bc):
        result["bimodality_coefficient"] = bc
    else:
        result["bc_reason"] = "nonfinite"
    return result


def _shape_flags(stats: dict) -> dict:
    g1 = stats.get("skewness")
    bc = stats.get("bimodality_coefficient")
    abs_g1 = abs(float(g1)) if _is_finite_number(g1) else None
    strong_skew = bool(abs_g1 is not None and abs_g1 >= SKEWNESS_THRESHOLD)
    bimodal = bool(
        _is_finite_number(bc) and float(bc) >= BIMODALITY_THRESHOLD
    )
    return {
        "abs_skewness": abs_g1,
        "strong_skew": strong_skew,
        "bimodal": bimodal,
        "flagged": bool(strong_skew or bimodal),
    }


def _bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def _float_or_none(value):
    if value in (None, ""):
        return None
    return float(value)


def _int_or_none(value):
    if value in (None, ""):
        return None
    return int(value)


def _max_or_none(values):
    clean = [float(v) for v in values if _is_finite_number(v)]
    return max(clean) if clean else None


def apply_decision_rule(sources_meta: list[dict], scalar_rows: list[dict]) -> dict:
    """Apply the frozen mechanical decision rule to typed source/scalar rows."""
    eligible_ids = sorted(
        s["source_id"] for s in sources_meta if _bool(s.get("evidence_eligible", False))
    )
    descriptive_ids = sorted(
        s["source_id"]
        for s in sources_meta
        if _bool(s.get("descriptive_only", False))
    )
    def _evidence(rows):
        flagged_scalar_ids = sorted(
            f"{r['source_id']}::{r['variable']}::{r['scalar_index']}"
            for r in rows
            if _bool(r.get("flagged", False))
        )
        flagged_source_ids = sorted({r["source_id"] for r in rows if _bool(r.get("flagged", False))})
        undef_skew = sum(1 for r in rows if r.get("skewness") is None)
        undef_bc = sum(1 for r in rows if r.get("bimodality_coefficient") is None)
        return {
            "source_ids": sorted({r["source_id"] for r in rows}),
            "n_sources": len({r["source_id"] for r in rows}),
            "n_scalars": len(rows),
            "strong_skew_count": sum(1 for r in rows if _bool(r.get("strong_skew", False))),
            "bimodal_count": sum(1 for r in rows if _bool(r.get("bimodal", False))),
            "flagged_count": len(flagged_scalar_ids),
            "flagged_scalar_ids": flagged_scalar_ids,
            "flagged_source_ids": flagged_source_ids,
            "max_abs_skewness": _max_or_none(r.get("abs_skewness") for r in rows),
            "max_bimodality_coefficient": _max_or_none(
                r.get("bimodality_coefficient") for r in rows
            ),
            "n_undefined_skewness": undef_skew,
            "n_undefined_bimodality": undef_bc,
        }

    eligible_scalar_rows = [
        r for r in scalar_rows if _bool(r.get("evidence_eligible", False))
    ]
    descriptive_scalar_rows = [
        r for r in scalar_rows if _bool(r.get("descriptive_only", False))
    ]
    eligible_ev = _evidence(eligible_scalar_rows)
    descriptive_ev = _evidence(descriptive_scalar_rows)
    all_ev = _evidence(scalar_rows)
    eligible_ev["source_ids"] = eligible_ids
    eligible_ev["n_sources"] = len(eligible_ids)
    descriptive_ev["source_ids"] = descriptive_ids
    descriptive_ev["n_sources"] = len(descriptive_ids)
    descriptive_ev["note"] = (
        "under-mixed sources: shape statistics are descriptive diagnostics on "
        "retained draws, not posterior skewness/multimodality evidence, and do "
        "not enter the mechanical trigger"
    )

    undefined_eligible = bool(
        len(eligible_ids) == 0
        or eligible_ev["n_undefined_skewness"] > 0
        or eligible_ev["n_undefined_bimodality"] > 0
    )
    if undefined_eligible:
        decision = "inconclusive"
        decision_label = (
            "inconclusive: no evidence-eligible source or undefined shape statistic "
            "on an evidence-eligible source"
        )
        rationale = (
            f"No decision is supported: {len(eligible_ids)} evidence-eligible source(s) "
            f"(undefined g1={eligible_ev['n_undefined_skewness']}, undefined BC="
            f"{eligible_ev['n_undefined_bimodality']}) out of {len(sources_meta)} sources."
        )
        smallest = SMALLEST_DECISION_INCONCLUSIVE
    elif eligible_ev["flagged_count"] > 0:
        decision = "sensitivity_required"
        decision_label = (
            "sensitivity required: evidence-eligible source shows strong skewness "
            "(|g1| >= 1.0) or Sarle BC >= 5/9"
        )
        rationale = (
            f"Pre-registered rule triggered on {eligible_ev['flagged_count']}/"
            f"{eligible_ev['n_scalars']} declared scalar cells in "
            f"{len(eligible_ev['flagged_source_ids'])}/{len(eligible_ids)} evidence-eligible "
            f"source(s): {', '.join(eligible_ev['flagged_scalar_ids'])}."
        )
        smallest = SMALLEST_DECISION_REQUIRED
    else:
        decision = "sensitivity_not_required"
        decision_label = (
            "parametric-transfer sensitivity not required by the pre-registered rule "
            "on evidence-eligible sources"
        )
        rationale = (
            f"Pre-registered rule not triggered: 0/{eligible_ev['n_scalars']} declared "
            f"scalar cells flagged in {len(eligible_ids)} evidence-eligible source(s) "
            f"(no |g1| >= 1.0 and no BC >= 5/9; max |g1|={eligible_ev['max_abs_skewness']}, "
            f"max BC={eligible_ev['max_bimodality_coefficient']}); "
            f"{len(descriptive_ids)} under-mixed source(s) ({descriptive_ev['n_scalars']} "
            f"scalar cells, {descriptive_ev['flagged_count']} descriptive-only flagged) "
            "are descriptive only and do not enter the trigger. Outcome is scoped to the "
            "2 usable smart-home temperature draw sets; stock shape statistics are "
            "descriptive-only and no alternative approximation was run."
        )
        smallest = None

    return {
        "schema": "vangja-parametric-sensitivity-decision-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "base_sha": BASE_SHA,
        "design_sha256": FROZEN_DESIGN_SHA,
        "thresholds": {
            "skewness_abs": SKEWNESS_THRESHOLD,
            "bimodality_coefficient": BIMODALITY_THRESHOLD,
            "bimodality_fraction": BIMODALITY_THRESHOLD_FRACTION,
            "source_usability": dict(SOURCE_USABILITY_THRESHOLDS),
        },
        "formulas": dict(FORMULAS),
        "rule": RULE_TEXT,
        "evidence": {
            "eligible_sources": eligible_ev,
            "descriptive_only_sources": descriptive_ev,
            "all_sources": all_ev,
        },
        "decision": decision,
        "decision_label": decision_label,
        "rationale": rationale,
        "residual_risk": list(RESIDUAL_RISKS),
        "smallest_decision": smallest,
        "no_alternative_approximation_run": True,
        "no_fit": True,
        "model_change_applied": False,
        "protocol_amendment": False,
        "non_claims": list(NON_CLAIMS),
    }


def _derive_from_scalar_rows(sources_meta: list[dict], scalar_rows: list[dict]) -> dict:
    """Derive summary_by_source, accounting, decision and protocol_gaps."""
    errors: list[str] = []
    meta_by_id = {s["source_id"]: s for s in sources_meta}
    rows_by_source: dict[str, list[dict]] = {s["source_id"]: [] for s in sources_meta}
    seen_cells: set[tuple[str, str, int]] = set()
    for row in scalar_rows:
        sid = row["source_id"]
        if sid not in meta_by_id:
            errors.append(f"scalar row refers to unknown source_id {sid!r}")
            continue
        key = (sid, row["variable"], int(row["scalar_index"]))
        if key in seen_cells:
            errors.append(f"duplicate scalar cell {key}")
        seen_cells.add(key)
        rows_by_source[sid].append(row)

    # Required declared variable shapes per study, recovered from the source record
    # when available or from the fixed frozen declaration.
    def _declared(sid: str) -> tuple[tuple[str, int], ...]:
        study = meta_by_id[sid]["study"]
        if study == "stocks":
            return STOCKS_DECLARED
        if study == "smart_home":
            return SMART_HOME_DECLARED
        raise SystemExit(f"check failed: unknown study {study!r} for {sid}")

    for sid in meta_by_id:
        rows = rows_by_source[sid]
        declared = _declared(sid)
        expected_keys = {
            (sid, var, idx)
            for var, size in declared
            for idx in range(size)
        }
        actual_keys = {(sid, r["variable"], int(r["scalar_index"])) for r in rows}
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        if missing:
            errors.append(f"source {sid}: missing declared scalar cells {missing[:3]}")
        if extra:
            errors.append(f"source {sid}: extra undeclared scalar cells {extra[:3]}")

    summary_rows: list[dict] = []
    for source in sources_meta:
        sid = source["source_id"]
        rows = rows_by_source.get(sid, [])
        n = len(rows)
        defined_g1 = sum(1 for r in rows if r.get("skewness") is not None)
        defined_bc = sum(1 for r in rows if r.get("bimodality_coefficient") is not None)
        strong = sum(1 for r in rows if _bool(r.get("strong_skew", False)))
        bimodal = sum(1 for r in rows if _bool(r.get("bimodal", False)))
        flagged = sum(1 for r in rows if _bool(r.get("flagged", False)))
        summary_rows.append(
            {
                "source_id": sid,
                "study": source["study"],
                "labels": source["labels"],
                "n_declared_scalars": n,
                "n_scalars_with_defined_skewness": defined_g1,
                "n_scalars_with_defined_bimodality": defined_bc,
                "n_undefined_skewness": n - defined_g1,
                "n_undefined_bimodality": n - defined_bc,
                "strong_skew_count": strong,
                "bimodal_count": bimodal,
                "flagged_count": flagged,
                "frac_strong_skew": (strong / n) if n else None,
                "frac_bimodal": (bimodal / n) if n else None,
                "frac_flagged": (flagged / n) if n else None,
                "max_abs_skewness": _max_or_none(r.get("abs_skewness") for r in rows),
                "max_bimodality_coefficient": _max_or_none(
                    r.get("bimodality_coefficient") for r in rows
                ),
                "source_usable": _bool(source.get("source_usable", False)),
                "evidence_eligible": _bool(source.get("evidence_eligible", False)),
                "descriptive_only": _bool(source.get("descriptive_only", False)),
                "source_flagged": bool(flagged > 0),
                "counts_toward_decision": _bool(source.get("evidence_eligible", False)),
            }
        )

    accounting_rows: list[dict] = []
    scopes = [
        ("stocks", "lt_0 - slope"),
        ("stocks", "fs_0 - beta"),
        ("smart_home", "fs_0 - beta"),
        ("total", "all"),
    ]
    for study_scope, variable in scopes:
        if study_scope == "total":
            scoped = list(scalar_rows)
            expected_sources, expected_scalars = EXPECTED_ACCOUNTING[("total", "all")]
            scope_label = "total::all"
            study_name = STUDY
        else:
            scoped = [
                r
                for r in scalar_rows
                if meta_by_id.get(r["source_id"], {}).get("study") == study_scope
                and r["variable"] == variable
            ]
            expected_sources, expected_scalars = EXPECTED_ACCOUNTING[(study_scope, variable)]
            scope_label = f"{study_scope}::{variable}"
            study_name = study_scope
        accounted_sources = len({r["source_id"] for r in scoped})
        accounted_scalars = len(scoped)
        n = len(scoped)
        strong = sum(1 for r in scoped if _bool(r.get("strong_skew", False)))
        bimodal = sum(1 for r in scoped if _bool(r.get("bimodal", False)))
        flagged = sum(1 for r in scoped if _bool(r.get("flagged", False)))
        eligible_rows = [r for r in scoped if _bool(r.get("evidence_eligible", False))]
        descriptive_rows = [r for r in scoped if _bool(r.get("descriptive_only", False))]
        thresholds_match = all(
            r.get("skewness_threshold") == SKEWNESS_THRESHOLD
            and r.get("bimodality_threshold") == BIMODALITY_THRESHOLD
            for r in scoped
        )
        accounting_rows.append(
            {
                "scope": scope_label,
                "study": study_name,
                "variable": variable,
                "expected_sources": expected_sources,
                "accounted_sources": accounted_sources,
                "expected_scalars": expected_scalars,
                "accounted_scalars": accounted_scalars,
                "dropped_scalars": expected_scalars - accounted_scalars,
                "counts_ok": bool(
                    accounted_sources == expected_sources
                    and accounted_scalars == expected_scalars
                ),
                "strong_skew_count": strong,
                "bimodal_count": bimodal,
                "flagged_count": flagged,
                "frac_strong_skew": (strong / n) if n else None,
                "frac_bimodal": (bimodal / n) if n else None,
                "frac_flagged": (flagged / n) if n else None,
                "max_abs_skewness": _max_or_none(r.get("abs_skewness") for r in scoped),
                "max_bimodality_coefficient": _max_or_none(
                    r.get("bimodality_coefficient") for r in scoped
                ),
                "eligible_sources": len({r["source_id"] for r in eligible_rows}),
                "eligible_scalars": len(eligible_rows),
                "eligible_flagged_scalars": sum(
                    1 for r in eligible_rows if _bool(r.get("flagged", False))
                ),
                "descriptive_only_sources": len({r["source_id"] for r in descriptive_rows}),
                "descriptive_only_scalars": len(descriptive_rows),
                "descriptive_only_flagged_scalars": sum(
                    1 for r in descriptive_rows if _bool(r.get("flagged", False))
                ),
                "thresholds_match": thresholds_match,
            }
        )

    decision = apply_decision_rule(sources_meta, scalar_rows)
    gaps = _protocol_gap_rows()
    if errors:
        raise SystemExit("derivation failed: " + "; ".join(errors[:20]))
    return {
        "summary_by_source": summary_rows,
        "accounting": accounting_rows,
        "decision": decision,
        "protocol_gaps": gaps,
    }


def _protocol_gap_rows() -> list[dict]:
    gaps = [
        (
            "G-01",
            "stocks",
            "24/24 stocks sources fail the strict usability gate (under-mixed; 0 usable)",
            "stock shape statistics are computed on retained under-mixed draws and cannot be read as posterior skewness/multimodality evidence; they do not enter the mechanical trigger",
            "no posterior-validity, skewness/multimodality-absence or stock-transfer shape claim",
        ),
        (
            "G-02",
            "smart_home",
            "Only 2 distinct smart-home temperature source draw sets over 3 split labels (primary and origin_apr share one; origin_jul distinct); same model/seed 42, overlapping context windows",
            "the mechanical decision is scoped to the 2 usable smart-home draw sets, not independent studies or populations",
            "no population, generalisation or independence claim",
        ),
        (
            "G-03",
            "stocks+smart_home",
            "Marginal-only inspection of each declared transferred scalar coordinate",
            "joint dependence, joint multimodality and covariance structure are not tested",
            "no joint, covariance or joint-vs-marginal transfer claim",
        ),
        (
            "G-04",
            "stocks+smart_home",
            "Shape point estimates from autocorrelated MCMC draws without uncertainty intervals",
            "no interval, multiplicity-adjusted or significance interpretation",
            "no coverage/calibration/significance/interval-validity claim",
        ),
        (
            "G-05",
            "smart_home",
            "Smart-home diagnostics recomputed from retained draws with fit_info_sha256=null",
            "no fit-info sidecar; usability is recomputed from retained posterior/sample_stats draws",
            "no claim about the original fit_info record",
        ),
        (
            "G-06",
            "stocks+smart_home",
            "Sarle BC is a moment-based heuristic not calibrated for these posteriors",
            "BC >= 5/9 can be driven by skewness or heavy tails rather than a true second mode",
            "bimodal means only the pre-registered Sarle flag, not a multimodality test",
        ),
        (
            "G-07",
            "stocks+smart_home",
            "One frozen source panel only (24 stock origins / 2 smart-home draw sets); no cross-source pooling",
            "no full-panel, other-study, seed-distribution or cross-source posterior claim",
            "no pooled posterior or new-confirmation claim",
        ),
        (
            "G-08",
            "stocks+smart_home",
            "Diagnostic-only inspection; no new fit, sampler, alternative approximation or compared model run",
            "moment matching is not validated and future sensitivity need is not ruled out",
            "no model/src/config/transfer-estimator change",
        ),
        (
            "G-09",
            "stocks+smart_home",
            "No calibration/coverage/CRPS/PIT/sharpness/interval-validity, accuracy, significance, causal, selection, ranking, re-scoring, section-11 or new-confirmation analysis",
            "out of scope of this diagnostic bundle",
            "no paper/** or CLAIMS.json edit; no covariance/joint-vs-marginal claim (T-034 no_empirical_claim)",
        ),
        (
            "G-10",
            "stocks+smart_home",
            "Retained source draws are machine-local and gitignored",
            "clean-clone verification is limited to committed index hashes, tables, frozen inputs and the fixed point; coordinated bundle rewrites have the documented fixed-point ceiling",
            "no raw .nc/.npz/.pkl/posterior draws committed",
        ),
        (
            "G-11",
            "stocks+smart_home",
            "Frozen finalist transfers use tune_method='prior_from_idata' (joint MVN moment matching); parametric is the independent mean/sd path over the same declared source variables",
            "the inspection targets source-marginal shape feeding moment-matching transfer; no estimator is fitted and no config is changed",
            "no comparison of estimators and no estimator change",
        ),
    ]
    return [
        {
            "gap_id": gid,
            "study": study,
            "gap": gap,
            "consequence": consequence,
            "non_claim": non_claim,
        }
        for gid, study, gap, consequence, non_claim in gaps
    ]


# ---------------------------------------------------------------------------
# Retained source panel loading
# ---------------------------------------------------------------------------


def _parse_diagnostics_row(row: dict) -> dict:
    required = (
        "origin",
        "source_seed",
        "source_method",
        "n_chains",
        "n_draws_per_chain",
        "n_draws",
        "n_params",
        "max_r_hat",
        "min_ess_bulk",
        "min_ess_tail",
        "min_bfmi",
        "n_divergences",
        "n_max_tree_depth_hits",
    )
    missing = [key for key in required if key not in row]
    if missing:
        raise SystemExit(f"diagnostics row missing columns {missing}: {row.get('origin')}")
    try:
        metrics = {
            "max_r_hat": float(row["max_r_hat"]),
            "min_ess_bulk": float(row["min_ess_bulk"]),
            "min_ess_tail": float(row["min_ess_tail"]),
            "min_bfmi": float(row["min_bfmi"]),
            "n_divergences": int(float(row["n_divergences"])),
            "n_max_tree_depth_hits": int(float(row["n_max_tree_depth_hits"])),
        }
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"diagnostics row non-numeric for {row.get('origin')}: {exc}")
    return {
        "origin": row["origin"],
        "source_seed": int(float(row["source_seed"])),
        "source_method": row["source_method"],
        "n_chains": int(float(row["n_chains"])),
        "n_draws_per_chain": int(float(row["n_draws_per_chain"])),
        "n_draws": int(float(row["n_draws"])),
        "n_params": int(float(row["n_params"])),
        "target_accept": row.get("target_accept", ""),
        "fit_info_sha256": row.get("fit_info_sha256", "") or "",
        "mixing_note": row.get("mixing_note", "") or row.get("note", "") or "",
        "mixing_verdict": row.get("mixing_verdict", "") or "",
        "metrics": metrics,
    }


def source_usability(metrics: dict) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if metrics["max_r_hat"] >= SOURCE_USABILITY_THRESHOLDS["max_r_hat"]:
        failures.append(
            f"max_r_hat={metrics['max_r_hat']} >= {SOURCE_USABILITY_THRESHOLDS['max_r_hat']}"
        )
    if metrics["min_ess_bulk"] <= SOURCE_USABILITY_THRESHOLDS["min_ess_bulk"]:
        failures.append(
            f"min_ess_bulk={metrics['min_ess_bulk']} <= {SOURCE_USABILITY_THRESHOLDS['min_ess_bulk']}"
        )
    if metrics["min_ess_tail"] <= SOURCE_USABILITY_THRESHOLDS["min_ess_tail"]:
        failures.append(
            f"min_ess_tail={metrics['min_ess_tail']} <= {SOURCE_USABILITY_THRESHOLDS['min_ess_tail']}"
        )
    if metrics["min_bfmi"] <= SOURCE_USABILITY_THRESHOLDS["min_bfmi"]:
        failures.append(
            f"min_bfmi={metrics['min_bfmi']} <= {SOURCE_USABILITY_THRESHOLDS['min_bfmi']}"
        )
    if metrics["n_divergences"] > SOURCE_USABILITY_THRESHOLDS["max_divergences"]:
        failures.append(
            f"n_divergences={metrics['n_divergences']} > {SOURCE_USABILITY_THRESHOLDS['max_divergences']}"
        )
    if metrics["n_max_tree_depth_hits"] > SOURCE_USABILITY_THRESHOLDS["max_tree_depth_hits"]:
        failures.append(
            "n_max_tree_depth_hits="
            f"{metrics['n_max_tree_depth_hits']} > {SOURCE_USABILITY_THRESHOLDS['max_tree_depth_hits']}"
        )
    return (len(failures) == 0), failures


def _flatten_source_file(path: Path, declared: tuple[tuple[str, int], ...], *, expected_n: int) -> tuple[np.ndarray, str]:
    try:
        import xarray as xr

        dt = xr.open_datatree(path)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"source gate failed: cannot open source file {path}: {exc}")
    try:
        if "posterior" not in dt.children:
            raise SystemExit(f"source gate failed: {path} has no posterior group")
        posterior = dt["posterior"]
        blocks = []
        for var, size in declared:
            if var not in posterior:
                raise SystemExit(
                    f"source gate failed: {path} lacks declared variable {var!r}"
                )
            da = posterior[var]
            if "chain" not in da.dims or "draw" not in da.dims:
                raise SystemExit(
                    f"source gate failed: {path} variable {var!r} lacks chain/draw dims: {da.dims}"
                )
            stacked = da.stack(__sample__=["chain", "draw"]).transpose("__sample__", ...)
            block = np.asarray(stacked.values, dtype=np.float64).reshape(
                int(stacked.sizes["__sample__"]), -1
            )
            if block.shape[1] != size:
                raise SystemExit(
                    f"source gate failed: {path} variable {var!r} size {block.shape[1]} != {size}"
                )
            blocks.append(block)
        joint = np.concatenate(blocks, axis=1)
        if joint.shape[0] != expected_n:
            raise SystemExit(
                f"source gate failed: {path} draws {joint.shape[0]} != expected {expected_n}"
            )
        if not bool(np.all(np.isfinite(joint))):
            raise SystemExit(f"source gate failed: {path} has non-finite declared draws")
        digest = hashlib.sha256(
            np.ascontiguousarray(joint, dtype=np.float64).tobytes()
        ).hexdigest()
        return joint, digest
    finally:
        close = getattr(dt, "close", None)
        if callable(close):
            close()


def _verify_indexed_file(results_root: Path, row: dict, *, study: str) -> Path:
    rel = row.get("path", "")
    if not rel or Path(rel).name != rel:
        raise SystemExit(
            f"source gate failed: {study} index row has unsafe/missing path {rel!r}"
        )
    path = Path(results_root) / rel
    if not path.exists():
        raise SystemExit(f"source gate failed: missing indexed source file {path}")
    expected_sha = row.get("sha256", "")
    actual = _sha256(path)
    if actual != expected_sha:
        raise SystemExit(
            f"source gate failed: indexed file sha256 mismatch for {path}: "
            f"{actual} != {expected_sha}"
        )
    expected_bytes = row.get("bytes")
    if expected_bytes not in (None, ""):
        actual_bytes = path.stat().st_size
        if actual_bytes != int(float(expected_bytes)):
            raise SystemExit(
                f"source gate failed: indexed file bytes mismatch for {path}: "
                f"{actual_bytes} != {expected_bytes}"
            )
    return path


def _parse_transferred_prior(path: Path, *, declared: tuple[tuple[str, int], ...], n_draws: int, digest: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"source gate failed: cannot parse transferred prior {path}: {exc}")
    expected_names = [name for name, _ in declared]
    if payload.get("declared") != expected_names:
        raise SystemExit(
            f"source gate failed: {path} declared {payload.get('declared')} != {expected_names}"
        )
    if payload.get("dropped") not in ([], None):
        raise SystemExit(f"source gate failed: {path} reports dropped={payload.get('dropped')}")
    if int(payload.get("n_draws", -1)) != n_draws:
        raise SystemExit(
            f"source gate failed: {path} n_draws {payload.get('n_draws')} != {n_draws}"
        )
    if payload.get("source_draws_sha256") != digest:
        raise SystemExit(
            f"source gate failed: {path} source_draws_sha256 "
            f"{payload.get('source_draws_sha256')} != recomputed {digest}"
        )
    variables = payload.get("variables", {})
    for var, size in declared:
        spec = variables.get(var)
        if not isinstance(spec, dict):
            raise SystemExit(f"source gate failed: {path} lacks variable metadata {var!r}")
        if int(spec.get("size", -1)) != size:
            raise SystemExit(
                f"source gate failed: {path} variable {var!r} size {spec.get('size')} != {size}"
            )
        shape = spec.get("shape")
        expected_shape = [] if size == 1 else [size]
        if list(shape or []) != expected_shape:
            raise SystemExit(
                f"source gate failed: {path} variable {var!r} shape {shape} != {expected_shape}"
            )
    return payload


def _load_index_directory(
    directory: Path,
    study: str,
    *,
    verify_frozen: bool,
    expected_manifest_sha: str | None,
    expected_index_sha: str | None,
    expected_diag_sha: str | None,
    expected_total_rows: int,
    expected_roles: dict[str, int],
) -> dict:
    directory = Path(directory)
    manifest_path = directory / "MANIFEST.json"
    index_path = directory / "index.csv"
    diag_path = directory / "diagnostics.csv"
    if verify_frozen:
        if expected_manifest_sha:
            _verify_sha_file(manifest_path, expected_manifest_sha, f"{study} MANIFEST.json")
        elif not manifest_path.exists():
            raise SystemExit(f"preflight failed: missing {manifest_path}")
        if expected_index_sha:
            _verify_sha_file(index_path, expected_index_sha, f"{study} index.csv")
        elif not index_path.exists():
            raise SystemExit(f"preflight failed: missing {index_path}")
        if expected_diag_sha:
            _verify_sha_file(diag_path, expected_diag_sha, f"{study} diagnostics.csv")
        elif not diag_path.exists():
            raise SystemExit(f"preflight failed: missing {diag_path}")
        sums = _verify_sums_dir(directory, study)
    else:
        for path in (index_path, diag_path):
            if not path.exists():
                raise SystemExit(f"preflight failed: missing {path}")
        sums = {"ok": None, "files": None, "checks": None, "sums_sha256": None}
    index_rows = _read_csv_rows(index_path)
    diag_rows = _read_csv_rows(diag_path)
    role_counts: dict[str, int] = {}
    for row in index_rows:
        role = row.get("role", "")
        role_counts[role] = role_counts.get(role, 0) + 1
    if len(index_rows) != expected_total_rows:
        raise SystemExit(
            f"preflight failed: {study} index.csv rows {len(index_rows)} != {expected_total_rows}"
        )
    if role_counts != expected_roles:
        raise SystemExit(
            f"preflight failed: {study} index.csv role counts {role_counts} != {expected_roles}"
        )
    return {
        "directory": directory,
        "manifest_path": manifest_path,
        "index_path": index_path,
        "diag_path": diag_path,
        "index_rows": index_rows,
        "diag_rows": diag_rows,
        "counts": {
            "rows": len(index_rows),
            "role_counts": dict(sorted(role_counts.items())),
        },
        "files": {
            "manifest_json": {
                "path": _display_path(manifest_path),
                "sha256": _sha256(manifest_path) if manifest_path.exists() else None,
            },
            "index_csv": {
                "path": _display_path(index_path),
                "sha256": _sha256(index_path),
                "rows": len(index_rows),
            },
            "diagnostics_csv": {
                "path": _display_path(diag_path),
                "sha256": _sha256(diag_path),
                "rows": len(diag_rows),
            },
        },
        "sums": sums,
    }


def _stray_files_check(results_root: Path, index_rows: list[dict], study: str) -> None:
    indexed_source = {
        row["path"] for row in index_rows if row.get("role") == "source_posterior"
    }
    indexed_tp = {
        row["path"] for row in index_rows if row.get("role") == "transferred_prior"
    }
    actual_source = {p.name for p in Path(results_root).glob("source_posterior_*.nc")}
    actual_tp = {p.name for p in Path(results_root).glob("transferred_prior_*.json")}
    stray_source = sorted(actual_source - indexed_source)
    stray_tp = sorted(actual_tp - indexed_tp)
    if stray_source or stray_tp:
        parts = []
        if stray_source:
            parts.append(f"stray source_posterior files {stray_source}")
        if stray_tp:
            parts.append(f"stray transferred_prior files {stray_tp}")
        raise SystemExit(
            f"source gate failed: {study} results root {results_root}: " + "; ".join(parts)
        )


def _source_record(
    *,
    source_id: str,
    study: str,
    labels: list[str],
    diag: dict,
    source_files: list[tuple[str, str]],
    tp_files: list[tuple[str, str]],
    declared: tuple[tuple[str, int], ...],
    digest: str,
    array: np.ndarray,
) -> tuple[dict, dict]:
    metrics = diag["metrics"]
    usable, failures = source_usability(metrics)
    verdict = "well_mixed" if usable else "under_mixed"
    source_files = sorted(source_files)
    tp_files = sorted(tp_files)
    canonical_file, canonical_sha = source_files[0]
    record = {
        "source_id": source_id,
        "study": study,
        "labels": "+".join(labels),
        "origin_or_split_labels": ";".join(labels),
        "source_method": diag["source_method"],
        "source_inference_class": "mcmc",
        "source_seed": diag["source_seed"],
        "n_chains": diag["n_chains"],
        "n_draws_per_chain": diag["n_draws_per_chain"],
        "n_draws": diag["n_draws"],
        "n_params": diag["n_params"],
        "max_r_hat": metrics["max_r_hat"],
        "min_ess_bulk": metrics["min_ess_bulk"],
        "min_ess_tail": metrics["min_ess_tail"],
        "min_bfmi": metrics["min_bfmi"],
        "n_divergences": metrics["n_divergences"],
        "n_max_tree_depth_hits": metrics["n_max_tree_depth_hits"],
        "target_accept": diag["target_accept"],
        "fit_info_sha256": diag["fit_info_sha256"],
        "source_usable": usable,
        "usability_verdict": verdict,
        "gate_failures": "; ".join(failures),
        "descriptive_only": not usable,
        "evidence_eligible": usable,
        "n_source_posterior_files": len(source_files),
        "source_posterior_files": ";".join(name for name, _ in source_files),
        "source_posterior_sha256s": ";".join(sha for _, sha in source_files),
        "source_posterior_file": canonical_file,
        "source_posterior_file_sha256": canonical_sha,
        "n_transferred_prior_rows": len(tp_files),
        "transferred_prior_files": ";".join(name for name, _ in tp_files),
        "transferred_prior_sha256s": ";".join(sha for _, sha in tp_files),
        "transferred_prior_source_draws_sha256": digest,
        "declared_variables": ";".join(name for name, _ in declared),
        "declared_sizes": ";".join(str(size) for _, size in declared),
        "n_declared_scalars": int(sum(size for _, size in declared)),
        "source_draws_sha256": digest,
    }
    aux = {
        "source_id": source_id,
        "study": study,
        "labels": labels,
        "source_files": source_files,
        "tp_files": tp_files,
        "declared": declared,
        "digest": digest,
        "diagnostics": diag,
        "array": array,
    }
    return record, aux


def _load_panel(
    *,
    protocol_dir: Path | None = None,
    section11_dir: Path | None = None,
    section11_smart_home_dir: Path | None = None,
    stocks_results_root: Path | None = None,
    smart_home_results_root: Path | None = None,
    verify_frozen: bool = True,
) -> dict:
    origins_info = _load_origins(protocol_dir, verify_frozen=verify_frozen)
    origins = origins_info["origins"]
    s11 = _load_index_directory(
        Path(section11_dir) if section11_dir is not None else SECTION11_DIR,
        "stocks",
        verify_frozen=verify_frozen,
        expected_manifest_sha=FROZEN_SECTION11_MANIFEST_SHA,
        expected_index_sha=FROZEN_SECTION11_INDEX_SHA,
        expected_diag_sha=FROZEN_SECTION11_DIAG_SHA,
        expected_total_rows=336,
        expected_roles={
            "per_horizon_errors": 96,
            "predictive_draws": 96,
            "source_posterior": 96,
            "transferred_prior": 48,
        },
    )
    sh = _load_index_directory(
        Path(section11_smart_home_dir)
        if section11_smart_home_dir is not None
        else SECTION11_SMART_HOME_DIR,
        "smart_home",
        verify_frozen=verify_frozen,
        expected_manifest_sha=FROZEN_SECTION11_SMART_HOME_MANIFEST_SHA,
        expected_index_sha=FROZEN_SECTION11_SMART_HOME_INDEX_SHA,
        expected_diag_sha=FROZEN_SECTION11_SMART_HOME_DIAG_SHA,
        expected_total_rows=63,
        expected_roles={
            "per_horizon_errors": 18,
            "predictive_draws": 18,
            "source_posterior": 18,
            "transferred_prior": 9,
        },
    )
    stocks_root = (
        Path(stocks_results_root)
        if stocks_results_root is not None
        else DEFAULT_STOCKS_RESULTS_ROOT
    )
    smart_root = (
        Path(smart_home_results_root)
        if smart_home_results_root is not None
        else DEFAULT_SMART_HOME_RESULTS_ROOT
    )
    for root, label in ((stocks_root, "stocks"), (smart_root, "smart_home")):
        if not root.exists():
            raise SystemExit(f"source gate failed: missing {label} results root {root}")
    _stray_files_check(stocks_root, s11["index_rows"], "stocks")
    _stray_files_check(smart_root, sh["index_rows"], "smart_home")

    # Diagnostics maps.
    stock_diag_rows = [_parse_diagnostics_row(r) for r in s11["diag_rows"]]
    stock_diag = {}
    for row in stock_diag_rows:
        if row["origin"] in stock_diag:
            raise SystemExit(f"preflight failed: duplicate stocks diagnostics origin {row['origin']}")
        stock_diag[row["origin"]] = row
    if set(stock_diag) != set(origins):
        raise SystemExit(
            "preflight failed: stocks diagnostics origins do not match confirmation origins: "
            f"missing={sorted(set(origins) - set(stock_diag))} "
            f"extra={sorted(set(stock_diag) - set(origins))}"
        )
    sh_diag_rows = [_parse_diagnostics_row(r) for r in sh["diag_rows"]]
    sh_diag = {}
    for row in sh_diag_rows:
        if row["origin"] in sh_diag:
            raise SystemExit(
                f"preflight failed: duplicate smart_home diagnostics label {row['origin']}"
            )
        sh_diag[row["origin"]] = row
    if set(sh_diag) != set(SMART_HOME_LABELS):
        raise SystemExit(
            "preflight failed: smart_home diagnostics labels "
            f"{sorted(sh_diag)} != {sorted(SMART_HOME_LABELS)}"
        )

    # Source file maps.
    stock_source_rows = [r for r in s11["index_rows"] if r.get("role") == "source_posterior"]
    stock_tp_rows = [r for r in s11["index_rows"] if r.get("role") == "transferred_prior"]
    sh_source_rows = [r for r in sh["index_rows"] if r.get("role") == "source_posterior"]
    sh_tp_rows = [r for r in sh["index_rows"] if r.get("role") == "transferred_prior"]

    sources_meta: list[dict] = []
    aux_sources: list[dict] = []
    source_files_map: dict[str, dict[str, dict[str, str]]] = {
        "stocks": {"source_posterior": {}, "transferred_prior": {}},
        "smart_home": {"source_posterior": {}, "transferred_prior": {}},
    }

    # Pre-pass: verify every indexed retained file exists with matching bytes and
    # SHA-256 before opening any NetCDF draw file.  A missing/mismatched/stray
    # source fails here, naming the file, with no statistic computed.
    for study_name, results_root, rows, index_rows in (
        ("stocks", stocks_root, stock_source_rows, s11["index_rows"]),
        ("stocks", stocks_root, stock_tp_rows, s11["index_rows"]),
        ("smart_home", smart_root, sh_source_rows, sh["index_rows"]),
        ("smart_home", smart_root, sh_tp_rows, sh["index_rows"]),
    ):
        del index_rows
        for row in rows:
            _verify_indexed_file(results_root, row, study=study_name)

    # --- Stocks ----------------------------------------------------------
    stock_by_origin: dict[str, list[dict]] = {}
    for row in stock_source_rows:
        stock_by_origin.setdefault(row["origin"], []).append(row)
    stock_tp_by_origin: dict[str, list[dict]] = {}
    for row in stock_tp_rows:
        stock_tp_by_origin.setdefault(row["origin"], []).append(row)
    if set(stock_by_origin) != set(origins):
        raise SystemExit(
            "source gate failed: stocks source_posterior origins "
            f"missing={sorted(set(origins) - set(stock_by_origin))} "
            f"extra={sorted(set(stock_by_origin) - set(origins))}"
        )
    if set(stock_tp_by_origin) != set(origins):
        raise SystemExit(
            "source gate failed: stocks transferred_prior origins "
            f"missing={sorted(set(origins) - set(stock_tp_by_origin))} "
            f"extra={sorted(set(stock_tp_by_origin) - set(origins))}"
        )
    stock_digests: dict[str, str] = {}
    for orig_idx, origin in enumerate(origins):
        rows_s = sorted(stock_by_origin[origin], key=lambda r: r["path"])
        if len(rows_s) != STOCK_SOURCE_COPIES_PER_ORIGIN:
            raise SystemExit(
                f"source gate failed: stocks origin {origin} has {len(rows_s)} "
                f"source_posterior rows, expected {STOCK_SOURCE_COPIES_PER_ORIGIN}"
            )
        digests = []
        arrays = []
        files = []
        for row in rows_s:
            path = _verify_indexed_file(stocks_root, row, study="stocks")
            joint, digest = _flatten_source_file(
                path, STOCKS_DECLARED, expected_n=STOCK_DRAWS
            )
            if int(float(row.get("draws", "nan"))) != STOCK_DRAWS:
                raise SystemExit(
                    f"source gate failed: stocks index draws {row.get('draws')} != {STOCK_DRAWS} for {row['path']}"
                )
            digests.append(digest)
            arrays.append(joint)
            files.append((row["path"], row["sha256"]))
            source_files_map["stocks"]["source_posterior"][row["path"]] = {
                "sha256": row["sha256"],
                "bytes": row.get("bytes", ""),
            }
        if len(set(digests)) != 1:
            raise SystemExit(
                f"source gate failed: stocks origin {origin} config copies have differing "
                f"recomputed source_draws_sha256: {sorted(set(digests))}"
            )
        digest = digests[0]
        stock_digests[origin] = digest
        rows_tp = sorted(stock_tp_by_origin[origin], key=lambda r: r["path"])
        if len(rows_tp) != STOCK_TRANSFERRED_PRIOR_ROWS_PER_ORIGIN:
            raise SystemExit(
                f"source gate failed: stocks origin {origin} has {len(rows_tp)} "
                f"transferred_prior rows, expected {STOCK_TRANSFERRED_PRIOR_ROWS_PER_ORIGIN}"
            )
        tp_files = []
        tp_digests = set()
        for row in rows_tp:
            path = _verify_indexed_file(stocks_root, row, study="stocks")
            payload = _parse_transferred_prior(
                path, declared=STOCKS_DECLARED, n_draws=STOCK_DRAWS, digest=digest
            )
            if row.get("source_draws_sha256") != digest:
                raise SystemExit(
                    f"source gate failed: stocks index transferred_prior row {row['path']} "
                    f"source_draws_sha256 {row.get('source_draws_sha256')} != recomputed {digest}"
                )
            if payload.get("source_draws_sha256") != row.get("source_draws_sha256"):
                raise SystemExit(
                    f"source gate failed: stocks transferred_prior {row['path']} JSON "
                    "source_draws_sha256 does not match committed index"
                )
            tp_digests.add(payload["source_draws_sha256"])
            tp_files.append((row["path"], row["sha256"]))
            source_files_map["stocks"]["transferred_prior"][row["path"]] = {
                "sha256": row["sha256"],
                "bytes": row.get("bytes", ""),
            }
        if tp_digests != {digest}:
            raise SystemExit(
                f"source gate failed: stocks origin {origin} transferred_prior source_draws_sha256 "
                f"values {sorted(tp_digests)} != recomputed {digest}"
            )
        source_id = f"stocks::{origin}"
        record, aux = _source_record(
            source_id=source_id,
            study="stocks",
            labels=[origin],
            diag=stock_diag[origin],
            source_files=files,
            tp_files=tp_files,
            declared=STOCKS_DECLARED,
            digest=digest,
            array=arrays[0],
        )
        sources_meta.append(record)
        aux_sources.append(aux)

    if len(set(stock_digests.values())) != EXPECTED_STOCK_SOURCES:
        raise SystemExit(
            f"source gate failed: stocks distinct source_draws_sha256 "
            f"{len(set(stock_digests.values()))} != expected {EXPECTED_STOCK_SOURCES}"
        )

    # --- Smart home ------------------------------------------------------
    sh_by_label: dict[str, list[dict]] = {}
    for row in sh_source_rows:
        sh_by_label.setdefault(row["origin"], []).append(row)
    if set(sh_by_label) != set(SMART_HOME_LABELS):
        raise SystemExit(
            f"source gate failed: smart_home source labels {sorted(sh_by_label)} != "
            f"{sorted(SMART_HOME_LABELS)}"
        )
    sh_tp_by_label: dict[str, list[dict]] = {}
    for row in sh_tp_rows:
        sh_tp_by_label.setdefault(row["origin"], []).append(row)
    if set(sh_tp_by_label) != set(SMART_HOME_LABELS):
        raise SystemExit(
            f"source gate failed: smart_home transferred_prior labels {sorted(sh_tp_by_label)} != "
            f"{sorted(SMART_HOME_LABELS)}"
        )
    label_entries: dict[str, dict] = {}
    for label in SMART_HOME_LABELS:
        rows_s = sorted(sh_by_label[label], key=lambda r: r["path"])
        if len(rows_s) != 6:
            raise SystemExit(
                f"source gate failed: smart_home label {label} has {len(rows_s)} "
                "source_posterior rows, expected 6"
            )
        digests = []
        files = []
        arrays = []
        for row in rows_s:
            path = _verify_indexed_file(smart_root, row, study="smart_home")
            joint, digest = _flatten_source_file(
                path, SMART_HOME_DECLARED, expected_n=SMART_HOME_DRAWS
            )
            if int(float(row.get("draws", "nan"))) != SMART_HOME_DRAWS:
                raise SystemExit(
                    f"source gate failed: smart_home index draws {row.get('draws')} != "
                    f"{SMART_HOME_DRAWS} for {row['path']}"
                )
            digests.append(digest)
            files.append((row["path"], row["sha256"]))
            arrays.append(joint)
            source_files_map["smart_home"]["source_posterior"][row["path"]] = {
                "sha256": row["sha256"],
                "bytes": row.get("bytes", ""),
            }
        if len(set(digests)) != 1:
            raise SystemExit(
                f"source gate failed: smart_home label {label} source files have differing "
                f"recomputed digests: {sorted(set(digests))}"
            )
        label_entries[label] = {
            "digest": digests[0],
            "files": files,
            "array": arrays[0],
        }
    groups: dict[str, list[str]] = {}
    for label, entry in label_entries.items():
        groups.setdefault(entry["digest"], []).append(label)
    if len(groups) != EXPECTED_SMART_HOME_SOURCES:
        raise SystemExit(
            f"source gate failed: smart_home distinct source_draws_sha256 {len(groups)} != "
            f"expected {EXPECTED_SMART_HOME_SOURCES}"
        )
    group_label_sets = {tuple(sorted(labels_)) for labels_ in groups.values()}
    expected_label_sets = {
        tuple(sorted(SMART_HOME_SHARED_LABELS)),
        tuple(sorted(SMART_HOME_DISTINCT_LABELS)),
    }
    if group_label_sets != expected_label_sets:
        raise SystemExit(
            f"source gate failed: smart_home label equivalence groups {sorted(group_label_sets)} != "
            f"expected {sorted(expected_label_sets)}"
        )
    # Diagnostics must agree within a shared-digest label group.
    for digest, labels_ in sorted(groups.items()):
        diags_ = [sh_diag[label] for label in sorted(labels_)]
        first = diags_[0]
        for other in diags_[1:]:
            if other["metrics"] != first["metrics"] or other["source_seed"] != first["source_seed"]:
                raise SystemExit(
                    f"source gate failed: smart_home labels {sorted(labels_)} share a draw set "
                    "but have differing diagnostics metrics/seed"
                )
    for digest, labels_ in sorted(groups.items(), key=lambda kv: "+".join(sorted(kv[1]))):
        labels_sorted = sorted(labels_)
        source_id = "smart_home::" + "+".join(labels_sorted)
        all_files = []
        for label in labels_sorted:
            all_files.extend(label_entries[label]["files"])
        rows_tp = []
        for label in labels_sorted:
            rows_tp.extend(sorted(sh_tp_by_label[label], key=lambda r: r["path"]))
        tp_files = []
        tp_digests = set()
        for row in rows_tp:
            path = _verify_indexed_file(smart_root, row, study="smart_home")
            payload = _parse_transferred_prior(
                path,
                declared=SMART_HOME_DECLARED,
                n_draws=SMART_HOME_DRAWS,
                digest=digest,
            )
            if row.get("source_draws_sha256") != digest:
                raise SystemExit(
                    f"source gate failed: smart_home index transferred_prior row {row['path']} "
                    f"source_draws_sha256 {row.get('source_draws_sha256')} != recomputed {digest}"
                )
            if payload.get("source_draws_sha256") != row.get("source_draws_sha256"):
                raise SystemExit(
                    f"source gate failed: smart_home transferred_prior {row['path']} JSON "
                    "source_draws_sha256 does not match committed index"
                )
            tp_digests.add(payload["source_draws_sha256"])
            tp_files.append((row["path"], row["sha256"]))
            source_files_map["smart_home"]["transferred_prior"][row["path"]] = {
                "sha256": row["sha256"],
                "bytes": row.get("bytes", ""),
            }
        if tp_digests != {digest}:
            raise SystemExit(
                f"source gate failed: smart_home group {source_id} transferred_prior "
                f"source_draws_sha256 values {sorted(tp_digests)} != {digest}"
            )
        expected_tp = 6 if labels_sorted == sorted(SMART_HOME_SHARED_LABELS) else 3
        if len(tp_files) != expected_tp:
            raise SystemExit(
                f"source gate failed: smart_home group {source_id} has {len(tp_files)} "
                f"transferred_prior rows, expected {expected_tp}"
            )
        record, aux = _source_record(
            source_id=source_id,
            study="smart_home",
            labels=labels_sorted,
            diag=sh_diag[labels_sorted[0]],
            source_files=all_files,
            tp_files=tp_files,
            declared=SMART_HOME_DECLARED,
            digest=digest,
            array=label_entries[labels_sorted[0]]["array"],
        )
        sources_meta.append(record)
        aux_sources.append(aux)

    if len(sources_meta) != EXPECTED_TOTAL_SOURCES:
        raise SystemExit(
            f"source gate failed: total distinct sources {len(sources_meta)} != "
            f"{EXPECTED_TOTAL_SOURCES}"
        )
    total_scalars = sum(int(s["n_declared_scalars"]) for s in sources_meta)
    if total_scalars != EXPECTED_TOTAL_SCALARS:
        raise SystemExit(
            f"source gate failed: total declared scalars {total_scalars} != "
            f"{EXPECTED_TOTAL_SCALARS}"
        )
    stocks_usable = sum(
        1 for s in sources_meta if s["study"] == "stocks" and s["source_usable"]
    )
    smart_home_usable = sum(
        1 for s in sources_meta if s["study"] == "smart_home" and s["source_usable"]
    )

    return {
        "origins": origins_info,
        "stocks_index": {
            **s11["files"],
            "counts": s11["counts"],
            "diagnostics_rows": len(s11["diag_rows"]),
            "distinct_source_draws_sha256": len(set(stock_digests.values())),
            "transferred_prior_rows": len(stock_tp_rows),
            "source_rows": len(stock_source_rows),
        },
        "smart_home_index": {
            **sh["files"],
            "counts": sh["counts"],
            "diagnostics_rows": len(sh["diag_rows"]),
            "distinct_source_draws_sha256": len(groups),
            "transferred_prior_rows": len(sh_tp_rows),
            "source_rows": len(sh_source_rows),
        },
        "stocks_root": stocks_root,
        "smart_home_root": smart_root,
        "sources": sources_meta,
        "aux_sources": aux_sources,
        "source_files": source_files_map,
        "counts": {
            "source_draw_sets": len(sources_meta),
            "stock_sources": EXPECTED_STOCK_SOURCES,
            "smart_home_sources": EXPECTED_SMART_HOME_SOURCES,
            "scalar_rows": total_scalars,
            "stock_scalar_rows": EXPECTED_STOCK_SCALARS,
            "smart_home_scalar_rows": EXPECTED_SMART_HOME_SCALARS,
            "stock_source_posterior_files": len(stock_source_rows),
            "stock_transferred_prior_files": len(stock_tp_rows),
            "smart_home_source_posterior_files": len(sh_source_rows),
            "smart_home_transferred_prior_files": len(sh_tp_rows),
            "distinct_source_draws_sha256_stocks": len(set(stock_digests.values())),
            "distinct_source_draws_sha256_smart_home": len(groups),
            "stocks_usable": stocks_usable,
            "stocks_under_mixed": EXPECTED_STOCK_SOURCES - stocks_usable,
            "smart_home_usable": smart_home_usable,
            "smart_home_under_mixed": EXPECTED_SMART_HOME_SOURCES - smart_home_usable,
            "drops": 0,
        },
    }


# ---------------------------------------------------------------------------
# Input snapshots
# ---------------------------------------------------------------------------


def _snapshot_roots(stocks_root: Path, smart_home_root: Path) -> dict:
    snap = {}
    for key, root in (("stocks", Path(stocks_root)), ("smart_home", Path(smart_home_root))):
        files = {}
        for pattern in ("source_posterior_*.nc", "transferred_prior_*.json"):
            for path in sorted(root.glob(pattern)):
                files[path.name] = {
                    "sha256": _sha256(path),
                    "bytes": path.stat().st_size,
                }
        snap[key] = files
    return snap


def _snapshot_digest(snapshot: dict) -> str:
    return _sha256_json(snapshot)


def _compare_snapshots(before: dict, after: dict) -> list[str]:
    errors = []
    for study in ("stocks", "smart_home"):
        b = before.get(study, {})
        a = after.get(study, {})
        missing = sorted(set(b) - set(a))
        new = sorted(set(a) - set(b))
        changed = sorted(
            name for name in set(b) & set(a) if b[name] != a[name]
        )
        if missing:
            errors.append(f"{study} input files disappeared: {missing}")
        if new:
            errors.append(f"{study} new input files appeared: {new}")
        if changed:
            errors.append(f"{study} input files changed: {changed}")
    return errors


# ---------------------------------------------------------------------------
# Table construction from panel
# ---------------------------------------------------------------------------


def build_tables(panel: dict) -> dict:
    sources = panel["sources"]
    aux_by_id = {a["source_id"]: a for a in panel["aux_sources"]}
    scalar_rows: list[dict] = []
    for source in sources:
        aux = aux_by_id[source["source_id"]]
        array = aux["array"]
        col = 0
        for variable, size in aux["declared"]:
            for idx in range(size):
                values = array[:, col]
                stats = shape_statistics(values)
                flags = _shape_flags(stats)
                scalar_rows.append(
                    {
                        "source_id": source["source_id"],
                        "study": source["study"],
                        "labels": source["labels"],
                        "variable": variable,
                        "scalar_index": idx,
                        "n": stats["n"],
                        "mean": stats["mean"],
                        "sd": stats["sd"],
                        "skewness": stats["skewness"],
                        "abs_skewness": flags["abs_skewness"],
                        "excess_kurtosis": stats["excess_kurtosis"],
                        "bimodality_coefficient": stats["bimodality_coefficient"],
                        "skewness_threshold": SKEWNESS_THRESHOLD,
                        "bimodality_threshold": BIMODALITY_THRESHOLD,
                        "strong_skew": flags["strong_skew"],
                        "bimodal": flags["bimodal"],
                        "flagged": flags["flagged"],
                        "skew_reason": stats["skew_reason"],
                        "kurtosis_reason": stats["kurtosis_reason"],
                        "bc_reason": stats["bc_reason"],
                        "source_usable": source["source_usable"],
                        "evidence_eligible": source["evidence_eligible"],
                        "descriptive_only": source["descriptive_only"],
                    }
                )
                col += 1
    derived = _derive_from_scalar_rows(sources, scalar_rows)
    failures: list[dict] = []
    return {
        "source_inventory": sources,
        "parameter_shape_summary": scalar_rows,
        "summary_by_source": derived["summary_by_source"],
        "accounting": derived["accounting"],
        "decision": derived["decision"],
        "protocol_gaps": derived["protocol_gaps"],
        "failures": failures,
    }


def _parse_scalar_rows_from_csv(rows: list[dict[str, str]]) -> list[dict]:
    parsed = []
    for row in rows:
        parsed.append(
            {
                "source_id": row["source_id"],
                "study": row["study"],
                "labels": row["labels"],
                "variable": row["variable"],
                "scalar_index": int(row["scalar_index"]),
                "n": int(row["n"]),
                "mean": _float_or_none(row["mean"]),
                "sd": _float_or_none(row["sd"]),
                "skewness": _float_or_none(row["skewness"]),
                "abs_skewness": _float_or_none(row["abs_skewness"]),
                "excess_kurtosis": _float_or_none(row["excess_kurtosis"]),
                "bimodality_coefficient": _float_or_none(row["bimodality_coefficient"]),
                "skewness_threshold": _float_or_none(row["skewness_threshold"]),
                "bimodality_threshold": _float_or_none(row["bimodality_threshold"]),
                "strong_skew": _bool(row["strong_skew"]),
                "bimodal": _bool(row["bimodal"]),
                "flagged": _bool(row["flagged"]),
                "skew_reason": row["skew_reason"],
                "kurtosis_reason": row["kurtosis_reason"],
                "bc_reason": row["bc_reason"],
                "source_usable": _bool(row["source_usable"]),
                "evidence_eligible": _bool(row["evidence_eligible"]),
                "descriptive_only": _bool(row["descriptive_only"]),
            }
        )
    return parsed


def _sources_meta_from_inventory(rows: list[dict[str, str]]) -> list[dict]:
    return [
        {
            "source_id": row["source_id"],
            "study": row["study"],
            "labels": row["labels"],
            "source_usable": _bool(row["source_usable"]),
            "evidence_eligible": _bool(row["evidence_eligible"]),
            "descriptive_only": _bool(row["descriptive_only"]),
        }
        for row in rows
    ]


# ---------------------------------------------------------------------------
# Preflight / plan / collect / check
# ---------------------------------------------------------------------------


def _source_snapshot_artifact_paths(artifact_dir: Path) -> tuple[Path, Path]:
    return (
        Path(artifact_dir) / "input_snapshots_pre.json",
        Path(artifact_dir) / "input_snapshots_post.json",
    )


def _retained_inputs_record(panel: dict, snapshots: dict | None = None, post_snapshots: dict | None = None) -> dict:
    rec = {
        "stocks_results_root": _display_path(panel["stocks_root"]),
        "smart_home_results_root": _display_path(panel["smart_home_root"]),
        "source_posterior": panel["source_files"]["stocks"]["source_posterior"]
        | panel["source_files"]["smart_home"]["source_posterior"],
        "transferred_prior": panel["source_files"]["stocks"]["transferred_prior"]
        | panel["source_files"]["smart_home"]["transferred_prior"],
        "source_draws_sha256": {
            s["source_id"]: s["source_draws_sha256"] for s in panel["sources"]
        },
    }
    if snapshots is not None:
        rec["input_snapshot"] = {
            "pre_sha256": _snapshot_digest(snapshots),
            "post_sha256": _snapshot_digest(post_snapshots if post_snapshots is not None else snapshots),
            "equal": bool((post_snapshots if post_snapshots is not None else snapshots) == snapshots),
            "files_count": sum(len(v) for v in snapshots.values()),
            "files_before": snapshots,
            "files_after": post_snapshots if post_snapshots is not None else snapshots,
        }
    return rec


def run_preflight(
    out_path: Path | None = None,
    *,
    write: bool = True,
    verify_frozen: bool = True,
    config_path: Path | None = None,
    protocol_dir: Path | None = None,
    confirmation_dir: Path | None = None,
    section11_dir: Path | None = None,
    section11_smart_home_dir: Path | None = None,
    covariance_eval_dir: Path | None = None,
    covariance_design_dir: Path | None = None,
    posterior_predictive_dir: Path | None = None,
    map_dir: Path | None = None,
    mechanism_dir: Path | None = None,
    seasonal_dir: Path | None = None,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
    stocks_results_root: Path | None = None,
    smart_home_results_root: Path | None = None,
    artifact_dir: Path | None = None,
    sealed_bundle_dirs: dict[str, Path] | None = None,
) -> dict:
    design = design_info(design_path, design_sidecar, verify_frozen=verify_frozen)
    frozen = None
    if verify_frozen:
        frozen = _verify_frozen_files(
            config_path=config_path,
            protocol_dir=protocol_dir,
            confirmation_dir=confirmation_dir,
            section11_dir=section11_dir,
            section11_smart_home_dir=section11_smart_home_dir,
            covariance_eval_dir=covariance_eval_dir,
            covariance_design_dir=covariance_design_dir,
            posterior_predictive_dir=posterior_predictive_dir,
            map_dir=map_dir,
            mechanism_dir=mechanism_dir,
            seasonal_dir=seasonal_dir,
            sealed_bundle_dirs=sealed_bundle_dirs,
        )
    panel = _load_panel(
        protocol_dir=protocol_dir,
        section11_dir=section11_dir,
        section11_smart_home_dir=section11_smart_home_dir,
        stocks_results_root=stocks_results_root,
        smart_home_results_root=smart_home_results_root,
        verify_frozen=verify_frozen,
    )
    disk = _check_disk_free()
    active = _active_experiments()
    if active:
        raise SystemExit(
            "preflight failed: active experiment(s) present: "
            + ", ".join(f"{item['id']}({item['status']})" for item in active)
        )
    snapshot = _snapshot_roots(panel["stocks_root"], panel["smart_home_root"])
    usable_stock = sum(1 for s in panel["sources"] if s["study"] == "stocks" and s["source_usable"])
    usable_sh = sum(
        1 for s in panel["sources"] if s["study"] == "smart_home" and s["source_usable"]
    )
    payload = {
        "schema": "vangja-parametric-sensitivity-preflight-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "status": "ok",
        "design": design,
        "inputs": {
            "design": design,
            "frozen": frozen,
            "retained_sources": _retained_inputs_record(panel),
            "input_snapshot": {
                "sha256": _snapshot_digest(snapshot),
                "files": snapshot,
            },
        },
        "census": {
            "counts": panel["counts"],
            "indices": {
                "stocks": panel["stocks_index"],
                "smart_home": panel["smart_home_index"],
            },
            "source_usability": {
                "stocks_usable": usable_stock,
                "stocks_under_mixed": EXPECTED_STOCK_SOURCES - usable_stock,
                "smart_home_usable": usable_sh,
                "smart_home_under_mixed": EXPECTED_SMART_HOME_SOURCES - usable_sh,
                "thresholds": dict(SOURCE_USABILITY_THRESHOLDS),
            },
            "sources": [
                {
                    "source_id": s["source_id"],
                    "study": s["study"],
                    "labels": s["labels"],
                    "source_draws_sha256": s["source_draws_sha256"],
                    "source_usable": s["source_usable"],
                    "usability_verdict": s["usability_verdict"],
                    "gate_failures": s["gate_failures"],
                    "n_declared_scalars": s["n_declared_scalars"],
                    "declared_variables": s["declared_variables"],
                    "declared_sizes": s["declared_sizes"],
                    "n_source_posterior_files": s["n_source_posterior_files"],
                    "n_transferred_prior_rows": s["n_transferred_prior_rows"],
                    "source_posterior_file": s["source_posterior_file"],
                    "source_posterior_file_sha256": s["source_posterior_file_sha256"],
                }
                for s in panel["sources"]
            ],
        },
        "thresholds": {
            "skewness_abs": SKEWNESS_THRESHOLD,
            "bimodality_coefficient": BIMODALITY_THRESHOLD,
            "bimodality_fraction": BIMODALITY_THRESHOLD_FRACTION,
            "source_usability": dict(SOURCE_USABILITY_THRESHOLDS),
        },
        "formulas": dict(FORMULAS),
        "disk": disk,
        "active_experiments": {"active": active, "count": len(active)},
        "no_fit": True,
        "no_alternative_approximation_run": True,
        "non_claims": list(NON_CLAIMS),
    }
    if write:
        target = Path(out_path) if out_path is not None else (
            Path(artifact_dir) / "preflight.json"
            if artifact_dir is not None
            else ARTIFACT_DIR / "preflight.json"
        )
        _atomic_write_json(target, payload)
    return payload


def build_plan(
    *,
    verify_frozen: bool = True,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
    protocol_dir: Path | None = None,
    section11_dir: Path | None = None,
    section11_smart_home_dir: Path | None = None,
    stocks_results_root: Path | None = None,
    smart_home_results_root: Path | None = None,
    frozen_files: dict | None = None,
    panel: dict | None = None,
) -> dict:
    design = design_info(design_path, design_sidecar, verify_frozen=verify_frozen)
    frozen = frozen_files
    if verify_frozen and frozen is None:
        frozen = _verify_frozen_files(
            protocol_dir=protocol_dir,
            section11_dir=section11_dir,
            section11_smart_home_dir=section11_smart_home_dir,
        )
    if panel is None:
        panel = _load_panel(
            protocol_dir=protocol_dir,
            section11_dir=section11_dir,
            section11_smart_home_dir=section11_smart_home_dir,
            stocks_results_root=stocks_results_root,
            smart_home_results_root=smart_home_results_root,
            verify_frozen=verify_frozen,
        )
    sources_plan = []
    scalar_ids = []
    for source in panel["sources"]:
        aux = next(a for a in panel["aux_sources"] if a["source_id"] == source["source_id"])
        declared_vars = []
        for var, size in aux["declared"]:
            declared_vars.append(
                {
                    "name": var,
                    "size": size,
                    "scalar_indices": list(range(size)),
                    "scalar_ids": [
                        f"{source['source_id']}::{var}::{idx}" for idx in range(size)
                    ],
                }
            )
            scalar_ids.extend(f"{source['source_id']}::{var}::{idx}" for idx in range(size))
        sources_plan.append(
            {
                "source_id": source["source_id"],
                "study": source["study"],
                "labels": source["labels"],
                "origin_or_split_labels": source["origin_or_split_labels"],
                "source_method": source["source_method"],
                "source_seed": source["source_seed"],
                "n_chains": source["n_chains"],
                "n_draws_per_chain": source["n_draws_per_chain"],
                "n_draws": source["n_draws"],
                "n_params": source["n_params"],
                "source_usable": source["source_usable"],
                "usability_verdict": source["usability_verdict"],
                "gate_failures": source["gate_failures"],
                "evidence_eligible": source["evidence_eligible"],
                "descriptive_only": source["descriptive_only"],
                "source_draws_sha256": source["source_draws_sha256"],
                "source_posterior_files": source["source_posterior_files"].split(";"),
                "source_posterior_sha256s": source["source_posterior_sha256s"].split(";"),
                "transferred_prior_files": source["transferred_prior_files"].split(";"),
                "transferred_prior_sha256s": source["transferred_prior_sha256s"].split(";"),
                "declared_variables": declared_vars,
                "n_declared_scalars": source["n_declared_scalars"],
            }
        )
    if len(scalar_ids) != EXPECTED_TOTAL_SCALARS:
        raise SystemExit(
            f"plan failed: scalar id count {len(scalar_ids)} != {EXPECTED_TOTAL_SCALARS}"
        )
    if len(set(scalar_ids)) != len(scalar_ids):
        raise SystemExit("plan failed: scalar ids are not unique")
    inputs_record = {
        "design": design,
        "origins": panel["origins"],
        "section11": panel["stocks_index"],
        "section11_smart_home": panel["smart_home_index"],
        "retained_sources": _retained_inputs_record(panel),
        "frozen": frozen,
    }
    plan = {
        "schema": "vangja-parametric-sensitivity-plan-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "design": design,
        "thresholds": {
            "skewness_abs": SKEWNESS_THRESHOLD,
            "bimodality_coefficient": BIMODALITY_THRESHOLD,
            "bimodality_fraction": BIMODALITY_THRESHOLD_FRACTION,
            "source_usability": dict(SOURCE_USABILITY_THRESHOLDS),
        },
        "formulas": dict(FORMULAS),
        "rule": RULE_TEXT,
        "expected": {
            "source_draw_sets": EXPECTED_TOTAL_SOURCES,
            "stock_sources": EXPECTED_STOCK_SOURCES,
            "smart_home_sources": EXPECTED_SMART_HOME_SOURCES,
            "scalar_rows": EXPECTED_TOTAL_SCALARS,
            "stock_scalar_rows": EXPECTED_STOCK_SCALARS,
            "smart_home_scalar_rows": EXPECTED_SMART_HOME_SCALARS,
            "drops": 0,
            "outputs": {
                "source_inventory.csv": EXPECTED_TOTAL_SOURCES,
                "parameter_shape_summary.csv": EXPECTED_TOTAL_SCALARS,
                "summary_by_source.csv": EXPECTED_TOTAL_SOURCES,
                "accounting.csv": len(EXPECTED_ACCOUNTING),
                "sensitivity_decision.json": 1,
                "protocol_gaps.csv": 11,
                "failures.csv": 0,
            },
            "columns": {
                "source_inventory.csv": SOURCE_INVENTORY_COLUMNS,
                "parameter_shape_summary.csv": PARAMETER_SHAPE_COLUMNS,
                "summary_by_source.csv": SUMMARY_BY_SOURCE_COLUMNS,
                "accounting.csv": ACCOUNTING_COLUMNS,
                "protocol_gaps.csv": PROTOCOL_GAPS_COLUMNS,
                "failures.csv": FAILURE_COLUMNS,
            },
        },
        "inputs": inputs_record,
        "sources": sources_plan,
        "scalar_ids": scalar_ids,
        "no_statistic_computed": True,
    }
    plan_text = _json_text(plan)
    plan_manifest = {
        "schema": "vangja-parametric-sensitivity-plan-manifest-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "design": design,
        "counts": {
            "source_draw_sets": len(sources_plan),
            "scalar_rows": len(scalar_ids),
            "stock_sources": EXPECTED_STOCK_SOURCES,
            "smart_home_sources": EXPECTED_SMART_HOME_SOURCES,
            "stock_scalar_rows": EXPECTED_STOCK_SCALARS,
            "smart_home_scalar_rows": EXPECTED_SMART_HOME_SCALARS,
            "drops": 0,
        },
        "expected_outputs": plan["expected"]["outputs"],
        "thresholds": plan["thresholds"],
        "formulas": plan["formulas"],
        "inputs": inputs_record,
        "plan_file": "plan.json",
        "plan_sha256": _sha256_text(plan_text),
        "no_statistic_computed": True,
    }
    return {"plan": plan, "plan_manifest": plan_manifest}


def write_plan(out_dir: Path | None = None, **kwargs) -> dict:
    payload = build_plan(**kwargs)
    target = Path(out_dir) if out_dir is not None else ARTIFACT_DIR / "plan"
    target.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(target / "plan.json", payload["plan"])
    _atomic_write_json(target / "plan_manifest.json", payload["plan_manifest"])
    return {
        "out_dir": str(target),
        "plan_sha256": _sha256(target / "plan.json"),
        "plan_manifest_sha256": _sha256(target / "plan_manifest.json"),
        **payload,
    }


def _stable_frozen_record(frozen: dict | None) -> dict | None:
    """Manifest-facing frozen record with stable sealed-bundle ok/files only.

    The re-audit bundle (and only it) is disclosed-resealed after collect; its
    SHA256SUMS digest changes across reseals, while the sealed file counts and
    green status are stable.  Other frozen input hashes stay byte-pinned.
    """
    if frozen is None:
        return None
    record = dict(frozen)
    sealed = frozen.get("sealed_bundles")
    if isinstance(sealed, dict):
        record["sealed_bundles"] = {
            name: {"ok": bool(item.get("ok")), "files": int(item.get("files", 0))}
            for name, item in sorted(sealed.items())
        }
        record["sealed_bundles_policy"] = (
            "SHA256SUMS of every sealed bundle (including reaudit/) verified green "
            "at collect/check time; MANIFEST records stable ok/files counts but not "
            "the reaudit sums digest because the disclosed re-audit reseal can change "
            "reaudit/** after --collect"
        )
    return record


def _manifest_payload(
    *,
    design: dict,
    panel: dict,
    tables: dict,
    frozen: dict | None,
    snapshots: dict,
    post_snapshots: dict,
    bundle_files_digests: dict[str, str],
) -> dict:
    decision = tables["decision"]
    structures = {
        "schema": "vangja-parametric-sensitivity-1.0",
        "task_id": TASK_ID,
        "stage": STAGE,
        "study": STUDY,
        "origin": "REVIEW:P1-11",
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": _commit_sha_or_unknown(),
        "status": "ok",
        "design": design,
        "commands": {
            "preflight": "uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --preflight",
            "plan": "uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --plan",
            "build": "uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --build",
            "collect": "uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --collect",
            "check": "uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --check",
        },
        "environment": _environment(),
        "command_environment": _thread_env(),
        "seeds": {
            "used": False,
            "base_seed": 42,
            "note": (
                "No model is fitted and no random number is drawn; frozen base seed 42 "
                "is unchanged and unused. No new seed is chosen."
            ),
        },
        "thresholds": {
            "skewness_abs": SKEWNESS_THRESHOLD,
            "bimodality_coefficient": BIMODALITY_THRESHOLD,
            "bimodality_fraction": BIMODALITY_THRESHOLD_FRACTION,
            "source_usability": dict(SOURCE_USABILITY_THRESHOLDS),
        },
        "formulas": dict(FORMULAS),
        "rule": RULE_TEXT,
        "inputs": {
            "design": design,
            "origins": panel["origins"],
            "section11": panel["stocks_index"],
            "section11_smart_home": panel["smart_home_index"],
            "retained_sources": _retained_inputs_record(panel, snapshots, post_snapshots),
            "frozen": _stable_frozen_record(frozen),
        },
        "counts": {
            **panel["counts"],
            "source_inventory_rows": len(tables["source_inventory"]),
            "parameter_shape_rows": len(tables["parameter_shape_summary"]),
            "summary_by_source_rows": len(tables["summary_by_source"]),
            "accounting_rows": len(tables["accounting"]),
            "protocol_gaps_rows": len(tables["protocol_gaps"]),
            "failures_rows": len(tables["failures"]),
            "evidence_eligible_sources": decision["evidence"]["eligible_sources"]["n_sources"],
            "descriptive_only_sources": decision["evidence"]["descriptive_only_sources"]["n_sources"],
            "eligible_scalars": decision["evidence"]["eligible_sources"]["n_scalars"],
            "descriptive_only_scalars": decision["evidence"]["descriptive_only_sources"]["n_scalars"],
            "flagged_scalars_eligible": decision["evidence"]["eligible_sources"]["flagged_count"],
            "flagged_scalars_descriptive_only": decision["evidence"]["descriptive_only_sources"]["flagged_count"],
        },
        "decision": {
            "decision": decision["decision"],
            "decision_label": decision["decision_label"],
            "smallest_decision": decision["smallest_decision"],
            "rationale": decision["rationale"],
            "evidence": decision["evidence"],
            "thresholds": decision["thresholds"],
            "rule": decision["rule"],
            "no_alternative_approximation_run": True,
            "no_fit": True,
            "model_change_applied": False,
            "protocol_amendment": False,
        },
        "non_claims": list(NON_CLAIMS),
        "residual_risk": list(RESIDUAL_RISKS),
        "files": dict(sorted(bundle_files_digests.items())),
        "fixed_point": (
            "MANIFEST.json + SHA256SUMS are the only self-excluded files; every other "
            "bundle file is listed in SHA256SUMS and MANIFEST.json files; --check "
            "verifies DESIGN sha/sidecar, frozen input hashes, sealed-bundle SHA256SUMS, "
            "accounting/counts, thresholds/decision wiring, deterministic byte-identical "
            "table recomputation when the machine-local retained source trees are "
            "present, and this fixed point; a coordinated rewrite of all tables + "
            "MANIFEST + README + SHA256SUMS has the documented fixed-point ceiling"
        ),
        "no_fit": True,
        "no_alternative_approximation_run": True,
        "model_change_applied": False,
        "protocol_amendment": False,
    }
    return structures


def _cell_str(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _readme_text(manifest: dict, tables: dict, manifest_sha: str) -> str:
    decision = tables["decision"]
    counts = manifest["counts"]
    ev = decision["evidence"]
    elig = ev["eligible_sources"]
    desc = ev["descriptive_only_sources"]
    lines = [
        "# Parametric-transfer sensitivity inspection (T-036 / PLAN P1-11) — diagnostic bundle",
        "",
        "- **Task:** T-036 (PLAN P1-11; `Vangja-project/REVIEW/PLAN.md:308-314`): compare the posterior mean with alternative approximations only if important transferred parameters show strong skewness or multimodality; done when either the sensitivity is run or inspection shows it is not needed (with rationale).",
        f"- **Pre-registered design:** `fixed_case_studies/parametric_sensitivity/DESIGN.md` (sha256 `{manifest['design']['sha256']}`, `DESIGN.sha256` sidecar sha256 `{manifest['design']['sidecar_sha256']}`), committed before any shape statistic; methodologist confirmed the design with no protocol amendment.",
        f"- **Bundle MANIFEST sha256:** `{manifest_sha}` (`MANIFEST.json`).",
        "- **Stage:** `fixed_case_studies/stocks/15_parametric_sensitivity.py` (stage label `parametric_sensitivity`, tests `tests/test_parametric_sensitivity.py`).",
        f"- **Base sha:** `{manifest['base_sha']}`; branch `{manifest['branch']}`; code head sha `{manifest['code_head_sha']}`.",
        "- **Diagnostic only:** no new fit, sampler (ADVI/MAP/NUTS), source/temp refit, alternative approximation, compared model, data fetch, network, GPU/HPC, results-tree write, or model/src/config/frozen/protocol edit.",
        "",
        "## What was inspected",
        "",
        (
            "Retained source-posterior draws read-only from the T-021 stock confirmation tree and T-022 smart-home main tree, "
            "cross-checked against the sealed committed `section11/` and `section11_smart_home/` indices and diagnostics: "
            f"{counts['source_draw_sets']} distinct source draw sets = {counts['stock_sources']} stocks origins "
            "(96 `source_posterior` rows = 24 origins × 4 config copies collapsed by recomputed declared-variable "
            "`source_draws_sha256`; 48 `transferred_prior` rows = 2 transfer configs per origin, 24 distinct digests) + "
            f"{counts['smart_home_sources']} smart-home temperature draw sets (18 `source_posterior` rows over 3 split labels "
            "× 3 target seeds × 2 finalist configs collapsed to 2 distinct draw sets: `primary` and `origin_apr` share one, "
            "`origin_jul` distinct; 9 `transferred_prior` rows, 6 shared + 3 `origin_jul`). "
            f"Declared transferred variables only: stocks `lt_0 - slope` (size 1) + `fs_0 - beta` (size 12) = 13 scalars × 24 origins = "
            f"{counts['stock_scalar_rows']} scalar rows; smart home `fs_0 - beta` (size 10) × 2 draw sets = "
            f"{counts['smart_home_scalar_rows']} scalar rows; total **{counts['scalar_rows']} scalar rows with 0 drops** "
            "(`accounting.csv`). No raw payloads, `.nc`, `.npz`, `.pkl`, posterior draws, units or forecasts are committed."
        ),
        "",
        "## Source usability gate (reused from covariance_comparison/compare.py:52-60)",
        "",
        "- Strict thresholds: max R-hat < 1.01, min ESS-bulk > 400, min ESS-tail > 400, min BFMI > 0.3, 0 divergences, 0 max-tree-depth hits.",
        f"- **Stocks:** {counts['stocks_under_mixed']}/24 sources are under-mixed / {counts['stocks_usable']} usable; their shape statistics are **descriptive-only** on retained draws, not posterior skewness/multimodality evidence, and do not enter the mechanical trigger (`parameter_shape_summary.csv`, `protocol_gaps.csv` G-01).",
        f"- **Smart home:** {counts['smart_home_usable']}/{counts['smart_home_sources']} distinct temperature source draw sets are well mixed on these thresholds (`primary` = `origin_apr`; `origin_jul` distinct); diagnostics were recomputed from retained draws with `fit_info_sha256=null` (`protocol_gaps.csv` G-05).",
        "",
        "## Pre-registered formulas, thresholds and mechanical rule",
        "",
        "- Unitless adjusted Fisher-Pearson skewness `g1 = sqrt(n(n-1))/(n-2) * m3 / m2^(3/2)`; bias-corrected Fisher excess kurtosis `g2 = ((n-1)/((n-2)(n-3))) * ((n+1)(m4/m2^2 - 3) + 6)`; Sarle bimodality coefficient `BC = (g1^2 + 1)/(g2 + 3)`.",
        f"- Thresholds: `|g1| >= {SKEWNESS_THRESHOLD}` strong skewness; `BC >= {BIMODALITY_THRESHOLD_FRACTION}` bimodality heuristic; `flagged = strong_skew or bimodal`. Guards: n<3/n<4 -> insufficient_n; zero variance -> zero_variance; non-finite -> nonfinite; g2+3<=0 -> nonpositive_denominator (never divide).",
        f"- Rule: {decision['rule']}",
        "",
        "## Mechanical decision",
        "",
        f"- **Decision:** `{decision['decision']}` — {decision['decision_label']}.",
        f"- **Evidence-eligible sources:** {elig['n_sources']} source(s), {elig['n_scalars']} scalar cells; strong-skew flags {elig['strong_skew_count']}, BC flags {elig['bimodal_count']}, either-flagged {elig['flagged_count']}; max |g1| `{_cell_str(elig['max_abs_skewness'])}`, max BC `{_cell_str(elig['max_bimodality_coefficient'])}`; undefined g1/BC {elig['n_undefined_skewness']}/{elig['n_undefined_bimodality']}.",
        f"- **Descriptive-only (under-mixed stocks) sources:** {desc['n_sources']} source(s), {desc['n_scalars']} scalar cells; descriptive flags {desc['flagged_count']} (strong-skew {desc['strong_skew_count']}, BC {desc['bimodal_count']}); max |g1| `{_cell_str(desc['max_abs_skewness'])}`, max BC `{_cell_str(desc['max_bimodality_coefficient'])}`; not evidence of posterior skewness/multimodality and not in the trigger.",
        f"- **Rationale:** {decision['rationale']}",
        f"- **Smallest decision (when required/inconclusive):** `{_cell_str(decision['smallest_decision'])}`.",
        "- **Explicit no-change statement:** `no_fit=true`, `no_alternative_approximation_run=true`, `model_change_applied=false`, `protocol_amendment=false`; no alternative approximation or compared model was run.",
        "",
        "## Residual risk and limits",
        "",
    ]
    for risk in decision["residual_risk"]:
        lines.append(f"- {risk}")
    lines += [
        "",
        "## Explicit non-claims",
        "",
    ]
    for claim in decision["non_claims"]:
        lines.append(f"- {claim}")
    lines += [
        "",
        "## Files and reproduction",
        "",
        "| file | sha256 |",
        "|---|---|",
    ]
    for name, digest in sorted(manifest["files"].items()):
        lines.append(f"| `{name}` | `{digest}` |")
    lines.append(f"| `MANIFEST.json` | `{manifest_sha}` |")
    lines += [
        "",
        "```bash",
        "uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --preflight",
        "uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --plan",
        "uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --build",
        "uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --collect",
        "uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --check",
        "```",
        "",
        "`--check` verifies DESIGN sha/sidecar, frozen input hashes, sealed-bundle `SHA256SUMS`, input digests, accounting/counts, thresholds/decision wiring, deterministic byte-identical table recomputation when the machine-local retained source trees are present, and the MANIFEST/SHA256SUMS fixed point; it exits non-zero naming the row/cell/source/field on mismatch and never writes the bundle or results tree. A clean clone cannot read the gitignored retained draws, so clone verification is limited to committed index hashes, tables, frozen inputs and the fixed point; a coordinated rewrite of all tables + MANIFEST + README + SHA256SUMS has the documented fixed-point ceiling.",
        "",
    ]
    return "\n".join(lines)


def collect(
    bundle_dir: Path | None = None,
    *,
    verify_frozen: bool = True,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
    protocol_dir: Path | None = None,
    section11_dir: Path | None = None,
    section11_smart_home_dir: Path | None = None,
    stocks_results_root: Path | None = None,
    smart_home_results_root: Path | None = None,
    artifact_dir: Path | None = None,
    frozen_files: dict | None = None,
    panel: dict | None = None,
) -> dict:
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    art_dir = Path(artifact_dir) if artifact_dir is not None else ARTIFACT_DIR
    design = design_info(design_path, design_sidecar, verify_frozen=verify_frozen)
    frozen = frozen_files
    if verify_frozen and frozen is None:
        frozen = _verify_frozen_files(
            protocol_dir=protocol_dir,
            section11_dir=section11_dir,
            section11_smart_home_dir=section11_smart_home_dir,
        )
    if panel is None:
        panel = _load_panel(
            protocol_dir=protocol_dir,
            section11_dir=section11_dir,
            section11_smart_home_dir=section11_smart_home_dir,
            stocks_results_root=stocks_results_root,
            smart_home_results_root=smart_home_results_root,
            verify_frozen=verify_frozen,
        )
    pre_snapshot = _snapshot_roots(panel["stocks_root"], panel["smart_home_root"])
    pre_path, post_path = _source_snapshot_artifact_paths(art_dir)
    _atomic_write_json(pre_path, pre_snapshot)
    tables = build_tables(panel)
    post_snapshot = _snapshot_roots(panel["stocks_root"], panel["smart_home_root"])
    _atomic_write_json(post_path, post_snapshot)
    diffs = _compare_snapshots(pre_snapshot, post_snapshot)
    if diffs:
        raise SystemExit(
            "collect failed: retained inputs changed during read-only build: "
            + "; ".join(diffs)
        )
    if pre_snapshot != post_snapshot or _sha256(pre_path) != _sha256(post_path):
        raise SystemExit("collect failed: pre/post input snapshots differ")
    bundle.mkdir(parents=True, exist_ok=True)
    # Ensure DESIGN files exist in the bundle if a synthetic bundle dir is used.
    for name in ("DESIGN.md", "DESIGN.sha256"):
        dest = bundle / name
        src = Path(design_path or DESIGN_PATH) if name == "DESIGN.md" else Path(design_sidecar or DESIGN_SIDECAR)
        if not dest.exists() and src.exists() and src.resolve() != dest.resolve():
            shutil.copyfile(src, dest)
    _atomic_write_csv(bundle / "source_inventory.csv", tables["source_inventory"], SOURCE_INVENTORY_COLUMNS)
    _atomic_write_csv(bundle / "parameter_shape_summary.csv", tables["parameter_shape_summary"], PARAMETER_SHAPE_COLUMNS)
    _atomic_write_csv(bundle / "summary_by_source.csv", tables["summary_by_source"], SUMMARY_BY_SOURCE_COLUMNS)
    _atomic_write_csv(bundle / "accounting.csv", tables["accounting"], ACCOUNTING_COLUMNS)
    _atomic_write_json(bundle / "sensitivity_decision.json", tables["decision"])
    _atomic_write_csv(bundle / "protocol_gaps.csv", tables["protocol_gaps"], PROTOCOL_GAPS_COLUMNS)
    _atomic_write_csv(bundle / "failures.csv", tables["failures"], FAILURE_COLUMNS)
    # Manifest includes digests of DESIGN + table files (not README/MANIFEST/SHA256SUMS).
    file_digests = {}
    for name in ("DESIGN.md", "DESIGN.sha256", *BUNDLE_TABLE_FILES):
        path = bundle / name
        file_digests[name] = _sha256(path)
    manifest = _manifest_payload(
        design=design,
        panel=panel,
        tables=tables,
        frozen=frozen,
        snapshots=pre_snapshot,
        post_snapshots=post_snapshot,
        bundle_files_digests=file_digests,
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
        f"[collect] bundle {bundle} | decision {tables['decision']['decision']} | "
        f"MANIFEST sha256 {manifest_sha}"
    )
    if tables["decision"]["decision"] != "sensitivity_not_required":
        raise SystemExit(
            "BLOCKED: pre-registered mechanical rule mapped to "
            f"{tables['decision']['decision']}; evidence recorded in {bundle}, "
            f"smallest decision: {tables['decision']['smallest_decision']}"
        )
    return {
        "bundle_dir": str(bundle),
        "manifest_sha256": manifest_sha,
        "decision": tables["decision"]["decision"],
        "snapshot_pre_path": str(pre_path),
        "snapshot_post_path": str(post_path),
        "snapshot_pre_sha256": _sha256(pre_path),
        "snapshot_post_sha256": _sha256(post_path),
    }


def _rows_to_strings(rows: list[dict], columns: list[str]) -> list[dict[str, str]]:
    return [
        {col: _cell_value(row.get(col)) for col in columns}
        for row in rows
    ]


def _first_difference(actual, expected, *, prefix: str = "") -> str | None:
    if type(actual) is not type(expected):
        if (
            isinstance(actual, (int, float))
            and isinstance(expected, (int, float))
            and float(actual) == float(expected)
        ):
            return None
        return f"{prefix or '<root>'}: actual={actual!r} expected={expected!r}"
    if isinstance(expected, dict):
        keys_a = set(actual)
        keys_e = set(expected)
        missing = sorted(keys_e - keys_a)
        extra = sorted(keys_a - keys_e)
        if missing:
            return f"{prefix}.{missing[0]}: missing key"
        if extra:
            return f"{prefix}.{extra[0]}: unexpected key"
        for key in sorted(expected):
            sub = f"{prefix}.{key}" if prefix else str(key)
            diff = _first_difference(actual[key], expected[key], prefix=sub)
            if diff:
                return diff
        return None
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return f"{prefix or '<root>'}: length {len(actual)} != {len(expected)}"
        for idx, (a, e) in enumerate(zip(actual, expected)):
            diff = _first_difference(a, e, prefix=f"{prefix}[{idx}]")
            if diff:
                return diff
        return None
    if actual != expected:
        return f"{prefix or '<root>'}: actual={actual!r} expected={expected!r}"
    return None


def _compare_row_sets(
    committed_rows: list[dict[str, str]],
    recomputed_rows: list[dict[str, str]],
    *,
    key_fields: tuple[str, ...],
    columns: list[str],
    table: str,
    errors: list[str],
) -> None:
    def _key(row: dict) -> tuple[str, ...]:
        return tuple(str(row.get(field, "")) for field in key_fields)

    committed = {}
    for row in committed_rows:
        key = _key(row)
        if key in committed:
            errors.append(f"{table}: duplicate committed row {key}")
        committed[key] = row
    recomputed = {}
    for row in recomputed_rows:
        key = _key(row)
        if key in recomputed:
            errors.append(f"{table}: duplicate recomputed row {key}")
        recomputed[key] = row
    for key in sorted(set(committed) - set(recomputed)):
        errors.append(f"{table}: extra committed row for {key_fields}={key} (not in recomputed)")
    for key in sorted(set(recomputed) - set(committed)):
        errors.append(f"{table}: missing committed row for {key_fields}={key} (recomputed)")
    for key in sorted(set(committed) & set(recomputed)):
        c = committed[key]
        r = recomputed[key]
        for col in columns:
            if str(c.get(col, "")) != str(r.get(col, "")):
                errors.append(
                    f"{table}: row {key_fields}={key} column {col} differs: "
                    f"committed={c.get(col, '')!r} recomputed={r.get(col, '')!r}"
                )


def check(
    bundle_dir: Path | None = None,
    *,
    verify_frozen: bool = True,
    design_path: Path | None = None,
    design_sidecar: Path | None = None,
    protocol_dir: Path | None = None,
    section11_dir: Path | None = None,
    section11_smart_home_dir: Path | None = None,
    stocks_results_root: Path | None = None,
    smart_home_results_root: Path | None = None,
    frozen_files: dict | None = None,
    sealed_bundle_dirs: dict[str, Path] | None = None,
    panel: dict | None = None,
) -> dict:
    bundle = Path(bundle_dir) if bundle_dir is not None else BUNDLE_DIR
    if not bundle.exists():
        raise SystemExit(f"check failed: bundle directory missing {bundle}")
    errors: list[str] = []
    expected_files = sorted(
        {
            "DESIGN.md",
            "DESIGN.sha256",
            "README.md",
            "MANIFEST.json",
            "SHA256SUMS",
            *BUNDLE_TABLE_FILES,
        }
    )
    actual_files = sorted(p.name for p in bundle.iterdir() if p.is_file())
    extra_files = sorted(set(actual_files) - set(expected_files))
    missing_files = sorted(set(expected_files) - set(actual_files))
    if extra_files:
        errors.append(f"bundle has unexpected files: {extra_files}")
    if missing_files:
        errors.append(f"bundle missing files: {missing_files}")

    sums_path = bundle / "SHA256SUMS"
    sums: dict[str, str] = {}
    if not sums_path.exists():
        errors.append("SHA256SUMS missing")
    else:
        try:
            sums = _parse_sha256sums(sums_path)
        except SystemExit as exc:
            errors.append(str(exc))
        expected_sum_names = set(expected_files) - {"SHA256SUMS"}
        if set(sums) != expected_sum_names:
            errors.append(
                "SHA256SUMS file list mismatch: missing="
                f"{sorted(expected_sum_names - set(sums))} extra={sorted(set(sums) - expected_sum_names)}"
            )
        for name, expected in sorted(sums.items()):
            path = bundle / name
            if not path.exists():
                errors.append(f"SHA256SUMS listed file missing: {name}")
                continue
            actual = _sha256(path)
            if actual != expected:
                errors.append(
                    f"SHA256SUMS mismatch for {name}: actual={actual} expected={expected}"
                )

    manifest_path = bundle / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit("check failed: MANIFEST.json missing")
    manifest_sha = _sha256(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"check failed: cannot parse MANIFEST.json: {exc}")
    expected_manifest_files = set(expected_files) - {
        "README.md",
        "MANIFEST.json",
        "SHA256SUMS",
    }
    recorded_files = manifest.get("files", {}) if isinstance(manifest, dict) else {}
    if set(recorded_files) != expected_manifest_files:
        errors.append(
            "MANIFEST.json files set mismatch: missing="
            f"{sorted(expected_manifest_files - set(recorded_files))} "
            f"extra={sorted(set(recorded_files) - expected_manifest_files)}"
        )
    for name, expected in sorted(recorded_files.items()):
        path = bundle / name
        if not path.exists():
            errors.append(f"MANIFEST.json file missing: {name}")
            continue
        actual = _sha256(path)
        if actual != expected:
            errors.append(f"MANIFEST.json digest mismatch for {name}: {actual} != {expected}")

    if manifest.get("schema") != "vangja-parametric-sensitivity-1.0":
        errors.append("MANIFEST.json schema mismatch")
    if manifest.get("task_id") != TASK_ID or manifest.get("stage") != STAGE:
        errors.append("MANIFEST.json task_id/stage mismatch")

    design_actual = None
    try:
        design_actual = design_info(
            design_path, design_sidecar, verify_frozen=verify_frozen
        )
    except SystemExit as exc:
        errors.append(str(exc))
    if design_actual is not None:
        if _sha256(bundle / "DESIGN.md") != design_actual["sha256"]:
            errors.append("bundle DESIGN.md does not match design sha")
        if _sha256(bundle / "DESIGN.sha256") != _sha256(
            Path(design_sidecar) if design_sidecar is not None else DESIGN_SIDECAR
        ):
            errors.append("bundle DESIGN.sha256 differs from frozen sidecar")
        diff = _first_difference(manifest.get("design"), design_actual, prefix="design")
        if diff:
            errors.append(f"MANIFEST.json design mismatch: {diff}")
    else:
        if manifest.get("design", {}).get("sha256") != FROZEN_DESIGN_SHA:
            errors.append("MANIFEST.json design.sha256 mismatch")

    expected_thresholds = {
        "skewness_abs": SKEWNESS_THRESHOLD,
        "bimodality_coefficient": BIMODALITY_THRESHOLD,
        "bimodality_fraction": BIMODALITY_THRESHOLD_FRACTION,
        "source_usability": dict(SOURCE_USABILITY_THRESHOLDS),
    }
    diff = _first_difference(manifest.get("thresholds"), expected_thresholds, prefix="thresholds")
    if diff:
        errors.append(f"MANIFEST.json thresholds mismatch: {diff}")
    diff = _first_difference(manifest.get("formulas"), FORMULAS, prefix="formulas")
    if diff:
        errors.append(f"MANIFEST.json formulas mismatch: {diff}")
    if manifest.get("rule") != RULE_TEXT:
        errors.append("MANIFEST.json rule mismatch")
    for flag, expected in (
        ("no_fit", True),
        ("no_alternative_approximation_run", True),
        ("model_change_applied", False),
        ("protocol_amendment", False),
    ):
        if manifest.get(flag) is not expected:
            errors.append(f"MANIFEST.json {flag} mismatch: {manifest.get(flag)!r} != {expected!r}")

    columns_by_file = {
        "source_inventory.csv": (SOURCE_INVENTORY_COLUMNS, "source_inventory"),
        "parameter_shape_summary.csv": (PARAMETER_SHAPE_COLUMNS, "parameter_shape"),
        "summary_by_source.csv": (SUMMARY_BY_SOURCE_COLUMNS, "summary_by_source"),
        "accounting.csv": (ACCOUNTING_COLUMNS, "accounting"),
        "protocol_gaps.csv": (PROTOCOL_GAPS_COLUMNS, "protocol_gaps"),
        "failures.csv": (FAILURE_COLUMNS, "failures"),
    }
    csv_rows: dict[str, list[dict[str, str]]] = {}
    for filename, (columns, _key) in columns_by_file.items():
        path = bundle / filename
        if not path.exists():
            errors.append(f"missing table {filename}")
            continue
        try:
            header, rows = _read_csv_table(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"cannot read {filename}: {exc}")
            continue
        if header != columns:
            errors.append(f"{filename} header mismatch: {header} != {columns}")
        csv_rows[filename] = rows

    decision_path = bundle / "sensitivity_decision.json"
    committed_decision = None
    if not decision_path.exists():
        errors.append("missing table sensitivity_decision.json")
    else:
        try:
            committed_decision = json.loads(decision_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"cannot parse sensitivity_decision.json: {exc}")

    if csv_rows.get("failures.csv"):
        errors.append(f"failures.csv must be header-only when 0 failures, got {len(csv_rows['failures.csv'])} rows")
    if "source_inventory.csv" in csv_rows and len(csv_rows["source_inventory.csv"]) != EXPECTED_TOTAL_SOURCES:
        errors.append(
            f"source_inventory.csv rows {len(csv_rows['source_inventory.csv'])} != {EXPECTED_TOTAL_SOURCES}"
        )
    if "parameter_shape_summary.csv" in csv_rows and len(csv_rows["parameter_shape_summary.csv"]) != EXPECTED_TOTAL_SCALARS:
        errors.append(
            "parameter_shape_summary.csv rows "
            f"{len(csv_rows['parameter_shape_summary.csv'])} != {EXPECTED_TOTAL_SCALARS}"
        )
    if "summary_by_source.csv" in csv_rows and len(csv_rows["summary_by_source.csv"]) != EXPECTED_TOTAL_SOURCES:
        errors.append(
            f"summary_by_source.csv rows {len(csv_rows['summary_by_source.csv'])} != {EXPECTED_TOTAL_SOURCES}"
        )
    if "accounting.csv" in csv_rows and len(csv_rows["accounting.csv"]) != len(EXPECTED_ACCOUNTING):
        errors.append(
            f"accounting.csv rows {len(csv_rows['accounting.csv'])} != {len(EXPECTED_ACCOUNTING)}"
        )
    if "protocol_gaps.csv" in csv_rows and len(csv_rows["protocol_gaps.csv"]) != 11:
        errors.append(f"protocol_gaps.csv rows {len(csv_rows['protocol_gaps.csv'])} != 11")

    derived_committed = None
    try:
        inv_rows = csv_rows.get("source_inventory.csv", [])
        # Inventory internal checks.
        ids = [r.get("source_id", "") for r in inv_rows]
        if len(ids) != len(set(ids)):
            errors.append("source_inventory.csv has duplicate source_id")
        stock_rows = [r for r in inv_rows if r.get("study") == "stocks"]
        sh_rows = [r for r in inv_rows if r.get("study") == "smart_home"]
        if len(stock_rows) != EXPECTED_STOCK_SOURCES or len(sh_rows) != EXPECTED_SMART_HOME_SOURCES:
            errors.append(
                f"source_inventory.csv study counts stocks={len(stock_rows)} smart_home={len(sh_rows)} "
                f"!= {EXPECTED_STOCK_SOURCES}/{EXPECTED_SMART_HOME_SOURCES}"
            )
        for row in inv_rows:
            sid = row.get("source_id", "")
            usable = _bool(row.get("source_usable", ""))
            eligible = _bool(row.get("evidence_eligible", ""))
            descriptive = _bool(row.get("descriptive_only", ""))
            if usable != eligible or descriptive == usable:
                errors.append(
                    f"source_inventory.csv row {sid}: inconsistent usability/eligible/descriptive flags"
                )
            declared_sizes = [
                int(x) for x in row.get("declared_sizes", "").split(";") if x != ""
            ]
            if sum(declared_sizes) != int(row.get("n_declared_scalars", "-1")):
                errors.append(
                    f"source_inventory.csv row {sid}: declared sizes do not sum to n_declared_scalars"
                )
            if row.get("source_draws_sha256", "") != row.get("transferred_prior_source_draws_sha256", ""):
                errors.append(
                    f"source_inventory.csv row {sid}: source_draws_sha256 mismatch with transferred_prior column"
                )
        if len({r.get("source_draws_sha256", "") for r in stock_rows}) != EXPECTED_STOCK_SOURCES:
            errors.append("source_inventory.csv stocks source_draws_sha256 distinct count mismatch")
        if len({r.get("source_draws_sha256", "") for r in sh_rows}) != EXPECTED_SMART_HOME_SOURCES:
            errors.append("source_inventory.csv smart_home source_draws_sha256 distinct count mismatch")
        scalar_parsed = _parse_scalar_rows_from_csv(
            csv_rows.get("parameter_shape_summary.csv", [])
        )
        for row in scalar_parsed:
            label = f"{row['source_id']}::{row['variable']}::{row['scalar_index']}"
            if row.get("skewness_threshold") != SKEWNESS_THRESHOLD:
                errors.append(f"parameter_shape_summary.csv cell {label}: skewness_threshold mismatch")
            if row.get("bimodality_threshold") != BIMODALITY_THRESHOLD:
                errors.append(f"parameter_shape_summary.csv cell {label}: bimodality_threshold mismatch")
            flags = _shape_flags(
                {
                    "skewness": row.get("skewness"),
                    "bimodality_coefficient": row.get("bimodality_coefficient"),
                }
            )
            for field in ("strong_skew", "bimodal", "flagged"):
                if bool(row.get(field)) != bool(flags[field]):
                    errors.append(
                        f"parameter_shape_summary.csv cell {label}: {field} disagrees with pre-registered threshold wiring"
                    )
            abs_expected = flags["abs_skewness"]
            if row.get("abs_skewness") != abs_expected:
                errors.append(
                    f"parameter_shape_summary.csv cell {label}: abs_skewness disagrees with skewness"
                )
        sources_meta = _sources_meta_from_inventory(inv_rows)
        derived_committed = _derive_from_scalar_rows(sources_meta, scalar_parsed)
        # Compare derived tables against committed tables.
        for filename, (columns, key) in columns_by_file.items():
            if filename not in csv_rows:
                continue
            if filename in ("failures.csv", "parameter_shape_summary.csv", "source_inventory.csv"):
                continue
            derived_rows = derived_committed[key]
            _compare_row_sets(
                csv_rows[filename],
                _rows_to_strings(derived_rows, columns),
                key_fields=(key_by_file[filename],),
                columns=columns,
                table=filename,
                errors=errors,
            )
        if committed_decision is not None:
            diff = _first_difference(
                committed_decision,
                derived_committed["decision"],
                prefix="sensitivity_decision.json",
            )
            if diff:
                errors.append(f"decision differs from recomputed rule: {diff}")
            diff = _first_difference(
                committed_decision.get("thresholds"),
                expected_thresholds,
                prefix="decision.thresholds",
            )
            if diff:
                errors.append(f"decision thresholds mismatch: {diff}")
            for flag in (
                "no_fit",
                "no_alternative_approximation_run",
                "model_change_applied",
                "protocol_amendment",
            ):
                expected_flag = flag != "model_change_applied" and flag != "protocol_amendment"
                if committed_decision.get(flag) is not expected_flag:
                    errors.append(
                        f"decision.{flag} mismatch: {committed_decision.get(flag)!r} != {expected_flag!r}"
                    )
            if manifest.get("decision", {}).get("decision") != committed_decision.get("decision"):
                errors.append("MANIFEST.json decision.decision disagrees with sensitivity_decision.json")
            diff = _first_difference(
                manifest.get("decision", {}).get("evidence"),
                committed_decision.get("evidence"),
                prefix="manifest.decision.evidence",
            )
            if diff:
                errors.append(f"MANIFEST.json decision evidence mismatch: {diff}")
        # README must be byte-identical to deterministic regenerated text.
        if "README.md" in actual_files:
            regenerated = _readme_text(
                manifest, {"decision": derived_committed["decision"]}, manifest_sha
            )
            if (bundle / "README.md").read_text(encoding="utf-8") != regenerated:
                errors.append("README.md differs from regenerated deterministic text")
    except SystemExit as exc:
        errors.append(str(exc))
    except KeyError as exc:
        errors.append(f"malformed committed tables: missing key {exc}")

    # Frozen inputs and retained sources.
    frozen_actual = frozen_files
    if verify_frozen and frozen_actual is None:
        try:
            frozen_actual = _verify_frozen_files(
                protocol_dir=protocol_dir,
                section11_dir=section11_dir,
                section11_smart_home_dir=section11_smart_home_dir,
                sealed_bundle_dirs=sealed_bundle_dirs,
            )
        except SystemExit as exc:
            errors.append(str(exc))
    stocks_root = (
        Path(stocks_results_root)
        if stocks_results_root is not None
        else DEFAULT_STOCKS_RESULTS_ROOT
    )
    smart_root = (
        Path(smart_home_results_root)
        if smart_home_results_root is not None
        else DEFAULT_SMART_HOME_RESULTS_ROOT
    )
    roots_present = stocks_root.exists() and smart_root.exists()
    panel_provided = panel is not None
    if panel is None and roots_present:
        try:
            panel = _load_panel(
                protocol_dir=protocol_dir,
                section11_dir=section11_dir,
                section11_smart_home_dir=section11_smart_home_dir,
                stocks_results_root=stocks_root,
                smart_home_results_root=smart_root,
                verify_frozen=verify_frozen,
            )
        except SystemExit as exc:
            errors.append(str(exc))
    if panel is not None:
        for key in ("origins", "section11", "section11_smart_home"):
            actual_value = (
                panel["origins"]
                if key == "origins"
                else panel["stocks_index"]
                if key == "section11"
                else panel["smart_home_index"]
            )
            diff = _first_difference(
                manifest.get("inputs", {}).get(key),
                actual_value,
                prefix=f"inputs.{key}",
            )
            if diff:
                errors.append(f"MANIFEST.json input digest mismatch: {diff}")
        actual_snapshot = _snapshot_roots(stocks_root, smart_root)
        rec = _retained_inputs_record(panel, actual_snapshot, actual_snapshot)
        diff = _first_difference(
            _normalise_retained_roots(
                manifest.get("inputs", {}).get("retained_sources")
            ),
            _normalise_retained_roots(rec),
            prefix="inputs.retained_sources",
        )
        if diff:
            errors.append(f"MANIFEST.json retained-source digest mismatch: {diff}")
        if frozen_actual is not None:
            diff = _first_difference(
                manifest.get("inputs", {}).get("frozen"),
                _stable_frozen_record(frozen_actual),
                prefix="inputs.frozen",
            )
            if diff:
                errors.append(f"MANIFEST.json frozen input digest mismatch: {diff}")
        try:
            fresh = build_tables(panel)
        except SystemExit as exc:
            errors.append(str(exc))
            fresh = None
        if fresh is not None:
            fresh_strings = {
                "source_inventory.csv": _rows_to_strings(
                    fresh["source_inventory"], SOURCE_INVENTORY_COLUMNS
                ),
                "parameter_shape_summary.csv": _rows_to_strings(
                    fresh["parameter_shape_summary"], PARAMETER_SHAPE_COLUMNS
                ),
                "summary_by_source.csv": _rows_to_strings(
                    fresh["summary_by_source"], SUMMARY_BY_SOURCE_COLUMNS
                ),
                "accounting.csv": _rows_to_strings(
                    fresh["accounting"], ACCOUNTING_COLUMNS
                ),
                "protocol_gaps.csv": _rows_to_strings(
                    fresh["protocol_gaps"], PROTOCOL_GAPS_COLUMNS
                ),
                "failures.csv": _rows_to_strings(
                    fresh["failures"], FAILURE_COLUMNS
                ),
            }
            keys_by_table = {
                "source_inventory.csv": ("source_id",),
                "parameter_shape_summary.csv": ("source_id", "variable", "scalar_index"),
                "summary_by_source.csv": ("source_id",),
                "accounting.csv": ("scope",),
                "protocol_gaps.csv": ("gap_id",),
                "failures.csv": ("failure_id",),
            }
            for filename, (columns, _key) in columns_by_file.items():
                if filename not in csv_rows or filename not in fresh_strings:
                    continue
                _compare_row_sets(
                    csv_rows[filename],
                    fresh_strings[filename],
                    key_fields=keys_by_table[filename],
                    columns=columns,
                    table=filename,
                    errors=errors,
                )
            if committed_decision is not None:
                diff = _first_difference(
                    committed_decision, fresh["decision"], prefix="sensitivity_decision.json"
                )
                if diff:
                    errors.append(f"decision differs from recomputed sources: {diff}")
            # Manifest counts must match recomputed counts.
            expected_counts = {
                **panel["counts"],
                "source_inventory_rows": len(fresh["source_inventory"]),
                "parameter_shape_rows": len(fresh["parameter_shape_summary"]),
                "summary_by_source_rows": len(fresh["summary_by_source"]),
                "accounting_rows": len(fresh["accounting"]),
                "protocol_gaps_rows": len(fresh["protocol_gaps"]),
                "failures_rows": len(fresh["failures"]),
                "evidence_eligible_sources": fresh["decision"]["evidence"]["eligible_sources"]["n_sources"],
                "descriptive_only_sources": fresh["decision"]["evidence"]["descriptive_only_sources"]["n_sources"],
                "eligible_scalars": fresh["decision"]["evidence"]["eligible_sources"]["n_scalars"],
                "descriptive_only_scalars": fresh["decision"]["evidence"]["descriptive_only_sources"]["n_scalars"],
                "flagged_scalars_eligible": fresh["decision"]["evidence"]["eligible_sources"]["flagged_count"],
                "flagged_scalars_descriptive_only": fresh["decision"]["evidence"]["descriptive_only_sources"]["flagged_count"],
            }
            diff = _first_difference(manifest.get("counts"), expected_counts, prefix="counts")
            if diff:
                errors.append(f"MANIFEST.json counts mismatch: {diff}")
    else:
        if frozen_actual is not None and not roots_present:
            diff = _first_difference(
                manifest.get("inputs", {}).get("frozen"),
                _stable_frozen_record(frozen_actual),
                prefix="inputs.frozen",
            )
            if diff:
                errors.append(f"MANIFEST.json frozen input digest mismatch: {diff}")

    if errors:
        raise SystemExit("check failed: " + "; ".join(errors[:20]))
    return {
        "ok": True,
        "manifest_sha256": manifest_sha,
        "sources_checked": len(manifest.get("inputs", {}).get("retained_sources", {}).get("source_draws_sha256", {})),
        "tables_recomputed_from_sources": bool(panel is not None and (panel_provided or roots_present)),
        "retained_sources_present": roots_present,
        "parameter_shape_rows": len(csv_rows.get("parameter_shape_summary.csv", [])),
        "decision": committed_decision.get("decision") if committed_decision else None,
    }


# Column key map used by check.
key_by_file = {
    "source_inventory.csv": "source_id",
    "summary_by_source.csv": "source_id",
    "accounting.csv": "scope",
    "protocol_gaps.csv": "gap_id",
    "failures.csv": "failure_id",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="verify frozen inputs/sources and gates")
    mode.add_argument("--plan", action="store_true", help="write deterministic plan JSON + manifest (no statistic)")
    mode.add_argument("--build", action="store_true", help="write the thin diagnostic bundle (alias of --collect)")
    mode.add_argument("--collect", action="store_true", help="write the thin diagnostic bundle")
    mode.add_argument("--check", action="store_true", help="verify the committed bundle and fixed point")
    parser.add_argument("--out", type=Path, default=None, help="preflight output path")
    parser.add_argument("--plan-dir", type=Path, default=None, help="plan output directory")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="bundle directory (build/check)")
    parser.add_argument("--artifact-dir", type=Path, default=None, help="artifact directory for preflight/snapshots")
    parser.add_argument("--stocks-results-root", type=Path, default=None)
    parser.add_argument("--smart-home-results-root", type=Path, default=None)
    parser.add_argument("--design", type=Path, default=None)
    parser.add_argument("--design-sidecar", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        if args.preflight:
            payload = run_preflight(
                out_path=args.out,
                artifact_dir=args.artifact_dir,
                design_path=args.design,
                design_sidecar=args.design_sidecar,
                stocks_results_root=args.stocks_results_root,
                smart_home_results_root=args.smart_home_results_root,
            )
            print(
                json.dumps(
                    {"status": payload["status"], "census": payload["census"]["counts"]},
                    sort_keys=True,
                )
            )
        elif args.plan:
            result = write_plan(
                args.plan_dir,
                design_path=args.design,
                design_sidecar=args.design_sidecar,
                stocks_results_root=args.stocks_results_root,
                smart_home_results_root=args.smart_home_results_root,
            )
            print(json.dumps({"plan_sha256": result["plan_sha256"], "plan_manifest_sha256": result["plan_manifest_sha256"]}, sort_keys=True))
        elif args.build or args.collect:
            result = collect(
                bundle_dir=args.bundle_dir,
                artifact_dir=args.artifact_dir,
                design_path=args.design,
                design_sidecar=args.design_sidecar,
                stocks_results_root=args.stocks_results_root,
                smart_home_results_root=args.smart_home_results_root,
            )
            print(json.dumps(result, sort_keys=True))
        elif args.check:
            result = check(
                bundle_dir=args.bundle_dir,
                design_path=args.design,
                design_sidecar=args.design_sidecar,
                stocks_results_root=args.stocks_results_root,
                smart_home_results_root=args.smart_home_results_root,
            )
            print(json.dumps(result, sort_keys=True))
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
