"""Build, verify and check the PROTOCOL §11 retention index for T-021.

The run (``run_pipeline.py --stages confirmation``) writes, per frozen stocks
confirmation cell, a ``manifest_<tag>.json`` with an ``artifact_schema 1.1``
``uncertainty`` block naming four §11 files (source posterior, transferred
prior, labelled predictive draws, per-horizon errors).  Those files are large
(tens of MB to ~120 MB per cell) and live under the gitignored results tree;
this module freezes an *index* of them: path, sha256, byte size, shape and
draw count per file, plus the reproduction proof against the frozen
confirmation bundle, the source-fit diagnostics and a PROTOCOL §11
requirements table.

    uv run python fixed_case_studies/section11/build_index.py --verify-run \
        --run-id t021-section11
    uv run python fixed_case_studies/section11/build_index.py --write \
        --run-id t021-section11
    uv run python fixed_case_studies/section11/build_index.py --check

``--write`` refuses to freeze anything unless the reproduction proof passes
for all 96 cells: the run is void if any cell's ``units_<tag>.csv`` digest
differs from the frozen ``confirmation/cells.csv`` digest.  The frozen bundle
and every frozen config/origin/seed are read-only here.

Fixed point: ``MANIFEST.json`` + ``SHA256SUMS`` are the two files that cannot
hash themselves; every other bundle file (README.md, index.csv,
reproduction.csv, diagnostics.csv, requirements.csv, manifest.json) is listed
in both.  A coordinated rewrite of MANIFEST.json and SHA256SUMS is detectable
only by re-running ``--write``/``--check``.

No §11 data file is committed: only path + sha256 + shape enter the index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TASK_ID = "T-021"
BASE_SHA = "5e8a8717fff653679c0d80ff884e6dcef6862313"  # PR-036 merge, the T-021 base
BRANCH = "work/T-021-p015b-section11-retention"
RUN_ID = "t021-section11"

RESULTS_REL = Path("fixed_case_studies/stocks/results/confirmation")
CONFIRMATION_REL = Path("fixed_case_studies/confirmation")
BUNDLE_REL = Path("fixed_case_studies/section11")
PROTOCOL_REL = Path("fixed_case_studies/protocol")
PROVENANCE_REL = Path("fixed_case_studies/stocks/provenance/universe_sha256.json")

EXPECTED_LABEL = "map_residual_heuristic"
EXPECTED_DISTRIBUTION = "student_t_residual_calibrated"
EXPECTED_N_CELLS = 96
EXPECTED_SOURCE_FITS = 24
SOURCE_POSTERIOR_MIN_DRAWS = 1000

# The only gap a cell may carry, by frozen configuration.  ``no_transfer`` and
# ``target_only`` have ``tune_method=None``: no prior is transferred, so the
# transferred-prior artifact is *structurally* absent.  Every other gap (a VI
# inference-diagnostics gap, a dropped transfer variable, a failed emission) is
# unexpected for this run.
GAP_RULES: dict[str, frozenset[str]] = {
    "seasonal_reg_on": frozenset(),
    "transfer_only": frozenset(),
    "no_transfer": frozenset({"transferred_prior"}),
    "target_only": frozenset({"transferred_prior"}),
}
TRANSFER_CONFIGS = frozenset({"seasonal_reg_on", "transfer_only"})

NON_CLAIMS = [
    "Every target predictive draw in this run is the MAP residual-calibrated "
    "heuristic labelled map_residual_heuristic: it is not a posterior "
    "predictive and is not usable for interval scores (CRPS, PIT, coverage, "
    "sharpness).",
    "No calibration, coverage, CRPS, PIT, sharpness, covariance-preservation "
    "or seed-variability claim is made or supported by this bundle. The label "
    "distribution=student_t_residual_calibrated means residual-scaled (the "
    "scale is estimated from residuals); it is not a probabilistic "
    "calibration claim.",
    "The six PROTOCOL §11 categories are met only for what the MAP + cached "
    "NUTS-source design can support; categories 1 and 2 are partial, and "
    "categories 3 (no probabilistic baseline exists in the frozen design), "
    "4 and 5 (no representative-case selection: the outcomes were already "
    "observed, so no outcome-blind rule can now be pre-registered) and 6 "
    "(joint-vs-marginal, P0-17) are ABSENT; the posterior-predictive parts "
    "(P1-4), repeated-seed finalists (P1-10) and the smart-home retention set "
    "(B-15c) are absent too. See requirements.csv for the row-by-row verdicts.",
    "P0-15 is PARTIAL after this task, never closed.",
    "The 24 NUTS source fits are reused byte-identically from the frozen "
    "confirmation run; they are not re-estimated here, so this is a "
    "reproduction of the frozen stage under the same seeds, not a new sample.",
    "The source fits are badly under-mixed (diagnostics.csv: min ESS-bulk "
    "4.35, 41-44 of 46 parameters below ESS 400, 974-992 of 1000 draws "
    "hitting max tree depth). The chains are not sampling the posterior, so "
    "transferred_prior_*.json documents THE PRIOR THE TARGET FIT WAS GIVEN, "
    "not a stable estimate of the source posterior; it must not be used for "
    "covariance-preservation, transfer-strength or interval evidence.",
    "The reproduction veto (all 96 units_<tag>.csv digests equal the frozen "
    "cells.csv) certifies the scored panel only. No frozen digest exists for "
    "the §11 payloads, so their reproduction is checked by the writer's "
    "recorded digests, not by a frozen counterpart.",
    "The §11 data files are not committed: they live under the gitignored, "
    "machine-local results tree, so re-hashing index.csv requires that tree. "
    "Only the path + sha256 + shape + draw count are committed.",
]

# PROTOCOL.md:280-284 (the per-run retention list) and :286-292 (the six rich
# output categories), quoted verbatim.  ``verdict`` is one of met|partial|
# absent and every row states why.
REQUIREMENTS: list[dict] = [
    {
        "ref": "PROTOCOL.md:281",
        "requirement": "configurations",
        "quote": "configurations",
        "verdict": "met",
        "artifacts": "index.csv (config per row); MANIFEST.json seeds.cells; manifest_<tag>.json config",
        "reason": "each of the 4 frozen CONFIRMATION_CONFIGS appears on exactly 24 cells (96 cells total, one config per cell manifest)",
    },
    {
        "ref": "PROTOCOL.md:281",
        "requirement": "splits and origins",
        "quote": "splits and origins",
        "verdict": "met",
        "artifacts": "MANIFEST.json seeds.cells; manifest_<tag>.json origin; protocol/CONFIRMATION_ORIGINS.csv (frozen, hash-verified)",
        "reason": "the 24 frozen confirmation origins, one 365-day horizon and the frozen stocks split (frozen in stocks/config.py, unchanged) are recorded per cell",
    },
    {
        "ref": "PROTOCOL.md:281",
        "requirement": "seeds",
        "quote": "seeds",
        "verdict": "met",
        "artifacts": "MANIFEST.json seeds (rule + per-cell target and source seed); manifest_<tag>.json seed; diagnostics.csv source_seed",
        "reason": "target seed = 42 + 100*origin_index + config_index and source seed = 42 + 1000*(year-2013)*12 + (month-1) are recorded for all 96 cells and 24 sources",
    },
    {
        "ref": "PROTOCOL.md:281",
        "requirement": "environment (branch, commit, package versions)",
        "quote": "environment (branch, commit, package versions)",
        "verdict": "met",
        "artifacts": "manifest.json environment; MANIFEST.json environment/code_head_sha/branch; each cell manifest environment+commit",
        "reason": "branch, code head SHA, package versions and the exact command are recorded; the data, uv.lock, universe and frozen-bundle digests are recorded too. The run spans two commits: 94 cells were written at 0060320 and 2 at 5fe1638 (replayed from the resume-smoke checkpoint); MANIFEST.json provenance.cell_commits records the split and the diff between the two commits touches only build_index.py",
    },
    {
        "ref": "PROTOCOL.md:282",
        "requirement": "aligned observations and forecasts",
        "quote": "aligned observations and forecasts",
        "verdict": "met",
        "artifacts": "per_horizon_errors_<tag>.csv (index.csv role per_horizon_errors); the writer's aligned_with_forecasts=true check",
        "reason": "the run writes forecast rows aligned to the test frame, and per_horizon_errors carries h/draw_index/days_ahead/y/yhat/error for every aligned observation; the writer refuses an unaligned draw frame. forecasts_<tag>.csv itself is not a §11 file and is not indexed; alignment is evidenced by the per-horizon frame the writer checked",
    },
    {
        "ref": "PROTOCOL.md:282",
        "requirement": "source draws",
        "quote": "source draws",
        "verdict": "met",
        "artifacts": "source_posterior_<tag>.nc (index.csv role source_posterior; 1000 draws per cell)",
        "reason": "each of the 96 cells carries the cached NUTS source posterior (posterior + sample_stats groups, self-describing attrs) the target was (or would have been) transferred from. The 96 files are the 24 distinct source posteriors written once per config of the origin (4 cells with the same cached draws but distinct tags/attrs and therefore distinct file sha256); inference_class=mcmc is a class label, not a validity statement (see diagnostics.csv)",
    },
    {
        "ref": "PROTOCOL.md:283",
        "requirement": "transferred prior parameters and covariance",
        "quote": "transferred prior parameters and covariance",
        "verdict": "partial",
        "artifacts": "transferred_prior_<tag>.json (index.csv role transferred_prior) for the 48 seasonal_reg_on/transfer_only cells",
        "reason": "the 48 transfer cells carry the source-var -> prior-name mapping plus per-variable and joint mean/sd/covariance/correlation from the same transfer_prior() path the fit used; the 48 no_transfer/target_only cells have no transferred prior by design (tune_method=None) and record the structural gap. The moments document the prior the target fit was given, not a stable posterior estimate (the 24 source chains are under-mixed; see diagnostics.csv)",
    },
    {
        "ref": "PROTOCOL.md:283",
        "requirement": "MAP/ADVI/NUTS diagnostics",
        "quote": "MAP/ADVI/NUTS diagnostics",
        "verdict": "met",
        "artifacts": "diagnostics.csv (24 source NUTS fits); manifest_<tag>.json fit_info (target MAP)",
        "reason": (
            "source R-hat/ESS/divergences/tree-depth/energy diagnostics are "
            "indexed per origin and restated under-mixed: the diagnostics FAIL "
            "conventional thresholds (min ESS-bulk 4.35, 41-44/46 parameters "
            "below ESS 400, 974-992/1000 max-tree-depth hits), so the source "
            "chains are not sampling the posterior and the transferred prior "
            "is the prior the target fit was given, not a stable posterior "
            "estimate. Target MAP diagnostics are the recorded fit_info (MAP "
            "has no sampler diagnostics to report)."
        ),
    },
    {
        "ref": "PROTOCOL.md:283",
        "requirement": "posterior-predictive draws for finalists",
        "quote": "posterior-predictive draws for finalists",
        "verdict": "absent",
        "artifacts": "predictive_draws_<tag>.npz are labelled map_residual_heuristic, usable_for_interval_scores=false",
        "reason": "the frozen targets are MAP point fits (stocks/runner.py fit_target method='mapx'), so no target posterior exists; real posterior-predictive draws need NUTS target refits (P1-4). The labelled heuristic draws are retained but are not counted as meeting this item",
    },
    {
        "ref": "PROTOCOL.md:284",
        "requirement": "per-horizon errors",
        "quote": "per-horizon errors",
        "verdict": "met",
        "artifacts": "per_horizon_errors_<tag>.csv (index.csv role per_horizon_errors)",
        "reason": "one file per cell with per-series, per-horizon error columns on the same daily draw axis the predictive draws use",
    },
    {
        "ref": "PROTOCOL.md:284",
        "requirement": "warnings and failures",
        "quote": "warnings and failures",
        "verdict": "met",
        "artifacts": "manifest.json failures census (pipeline exit code + 96/96 completion + per-cell warning lists); manifest_<tag>.json uncertainty.warnings; confirmation/failures_by_cell.csv (frozen bundle)",
        "reason": "a failed cell raises and aborts the stage before a manifest is written, so the 96/96 manifest census with exit code 0 is the run's failure census; it is recorded in manifest.json failures, not asserted. Captured emission warnings are recorded per cell (none in this run), and the frozen bundle's failures_by_cell.csv is the frozen counterpart",
    },
    {
        "ref": "PROTOCOL.md:287",
        "requirement": "1. the selected transfer model",
        "quote": "1. the selected transfer model;",
        "verdict": "partial",
        "artifacts": "24 seasonal_reg_on cells: source_posterior + transferred_prior + labelled predictive_draws + per_horizon_errors",
        "reason": "source draws, prior moments, labelled draws and errors exist; the posterior-predictive part of the category does not (MAP targets, P1-4)",
    },
    {
        "ref": "PROTOCOL.md:288",
        "requirement": "2. the selected non-transfer Vangja model",
        "quote": "2. the selected non-transfer Vangja model;",
        "verdict": "partial",
        "artifacts": "24 no_transfer cells: source_posterior + labelled predictive_draws + per_horizon_errors",
        "reason": "same as category 1 plus the structural absence of a transferred prior; the posterior-predictive part does not exist for this MAP arm either",
    },
    {
        "ref": "PROTOCOL.md:289",
        "requirement": "3. the main probabilistic baseline (where available)",
        "quote": "3. the main probabilistic baseline (where available);",
        "verdict": "absent",
        "artifacts": "none",
        "reason": "the frozen baselines are classical point forecasts (persistence, drift, seasonal naive, ARIMA, Holt-Winters); no probabilistic baseline exists in the frozen design and none was added (that would be a protocol amendment)",
    },
    {
        "ref": "PROTOCOL.md:290",
        "requirement": "4. representative successful-transfer cases",
        "quote": "4. representative successful-transfer cases;",
        "verdict": "absent",
        "artifacts": "none (all 96 cells are retained; no case selection)",
        "reason": "no representative-case selection is made: the confirmation outcomes were already observed at T-012, so no outcome-blind selection rule can now be pre-registered, and choosing cases by their confirmation outcome would be selection on the test horizon. The full panel is retained instead (a superset substitute, not the category). A fixed non-outcome rule — e.g. earliest/latest origin or development-defined transfer rank — is the P1-4 option",
    },
    {
        "ref": "PROTOCOL.md:291",
        "requirement": "5. representative negative-transfer cases",
        "quote": "5. representative negative-transfer cases;",
        "verdict": "absent",
        "artifacts": "none (all 96 cells are retained; no case selection)",
        "reason": "same: the outcomes were already observed at T-012, so no outcome-blind negative-transfer rule can now be pre-registered; selecting negative-transfer cases from the confirmation panel would condition on the scored outcome. The full panel is the superset substitute; a development-defined rule is the P1-4 option",
    },
    {
        "ref": "PROTOCOL.md:292",
        "requirement": "6. a representative covariance-capable source comparison",
        "quote": "6. a representative covariance-capable source comparison.",
        "verdict": "absent",
        "artifacts": "none",
        "reason": "the joint-vs-marginal (covariance-capable) comparison needs the frozen parametric arm (P0-17), which this task is forbidden to add; the source posteriors themselves are covariance-capable and indexed for when that arm exists",
    },
]


class Section11Error(RuntimeError):
    """A named index/verification failure."""

    def __init__(self, check: str, message: str) -> None:
        self.check = check
        super().__init__(f"{check}: {message}")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def read_csv(path: Path) -> list[dict]:
    import csv

    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def frozen_cells(confirmation_dir: Path) -> dict[tuple[str, str, int], dict]:
    rows = read_csv(Path(confirmation_dir) / "cells.csv")
    return {(r["config"], r["origin"], int(r["seed"])): r for r in rows}


def frozen_origins(protocol_dir: Path) -> list[str]:
    import pandas as pd

    from fixed_case_studies import common

    frame = common.load_confirmation_origins(Path(protocol_dir))
    return frame["origin"].dt.strftime("%Y-%m-%d").tolist()


def expected_cell_table(protocol_dir: Path, configs: list[str] | None = None) -> list[dict]:
    """The frozen 96 (origin, config, seed, tag) rows in pipeline order."""
    from fixed_case_studies import common
    from fixed_case_studies.run_pipeline import CONFIRMATION_CONFIGS
    from fixed_case_studies.stocks.runner import seed_for, source_seed_for

    configs = list(CONFIRMATION_CONFIGS if configs is None else configs)
    cells = []
    for oi, origin in enumerate(frozen_origins(protocol_dir)):
        for ci, config in enumerate(configs):
            seed = seed_for(oi, ci, base=common.BASE_SEED)
            cells.append(
                {
                    "origin_index": oi,
                    "config_index": ci,
                    "origin": origin,
                    "config": config,
                    "seed": seed,
                    "source_seed": source_seed_for(origin),
                    "tag": common.uncertainty_tag(config=config, origin=origin, seed=seed),
                }
            )
    if len(cells) != EXPECTED_N_CELLS:
        raise Section11Error(
            "counts_mismatch",
            f"enumerated {len(cells)} cells from the frozen protocol, expected {EXPECTED_N_CELLS}",
        )
    return cells


def _csv_shape(shape) -> str:
    if shape is None:
        return ""
    return json.dumps([int(v) for v in shape], separators=(",", ":"))


def _parse_shape(text: str):
    if text in ("", None):
        return None
    return json.loads(text)


# ---------------------------------------------------------------------------
# Verification of one cell
# ---------------------------------------------------------------------------


def _check_transferred_prior(
    path: Path, entry: dict, source_posterior_sha256: str | None
) -> tuple[list[str], str]:
    errors = []
    payload = load_json(path)
    for key in ("mapping", "variables", "joint", "source_draws_sha256"):
        if key not in payload:
            errors.append(f"transferred_prior missing {key}")
    if payload.get("source_covariance_capable") is not True:
        errors.append("transferred_prior source_covariance_capable is not true")
    if payload.get("mean_field") is not False:
        errors.append("transferred_prior mean_field is not false")
    if payload.get("fit_mapping_matches") is not True:
        errors.append("transferred_prior fit_mapping_matches is not true")
    if payload.get("finite") is not True:
        errors.append("transferred_prior moments are not finite")
    if payload.get("dropped"):
        errors.append(f"transferred_prior dropped variable(s): {payload.get('dropped')}")
    digest = str(payload.get("source_draws_sha256") or "")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        errors.append("transferred_prior source_draws_sha256 is not a sha256 hex digest")
    recorded_source = payload.get("source_posterior_sha256")
    if source_posterior_sha256 and recorded_source != source_posterior_sha256:
        errors.append(
            "transferred_prior source_posterior_sha256 "
            f"{recorded_source!r} != indexed source posterior {source_posterior_sha256!r}"
        )
    joint = payload.get("joint") or {}
    for key in ("mean", "sd", "covariance", "correlation"):
        if key not in joint:
            errors.append(f"transferred_prior joint has no {key}")
    if int(joint.get("size", -1)) != int(entry.get("joint_size", -2)):
        errors.append(
            f"transferred_prior joint size {joint.get('size')} != manifest {entry.get('joint_size')}"
        )
    return errors, digest


def _check_per_horizon_errors(path: Path, entry: dict) -> list[str]:
    import pandas as pd

    frame = pd.read_csv(path)
    errors = []
    if list(frame.shape) != list(entry.get("shape") or []):
        errors.append(f"per_horizon_errors shape {list(frame.shape)} != manifest {entry.get('shape')}")
    required = {"series", "h", "draw_index", "days_ahead", "error"}
    missing = required - set(frame.columns)
    if missing:
        errors.append(f"per_horizon_errors lacks column(s) {sorted(missing)}")
    declared = set(entry.get("columns") or [])
    if declared and declared != set(frame.columns):
        errors.append("per_horizon_errors columns differ from the manifest's declaration")
    return errors


def _check_predictive_npz(path: Path, entry: dict) -> list[str]:
    import numpy as np

    errors = []
    with np.load(path) as payload:
        if str(payload["label"]) != EXPECTED_LABEL:
            errors.append(
                f"predictive_draws label {str(payload['label'])!r} != {EXPECTED_LABEL!r}"
            )
        if str(payload["distribution"]) != EXPECTED_DISTRIBUTION:
            errors.append(
                f"predictive_draws distribution {str(payload['distribution'])!r} != {EXPECTED_DISTRIBUTION!r}"
            )
        if bool(payload["includes_observation_noise"]):
            errors.append("predictive_draws claims to include observation noise")
        if bool(payload["usable_for_interval_scores"]):
            errors.append("predictive_draws claims usability_for_interval_scores")
        if not bool(payload["aligned_with_forecasts"]):
            errors.append("predictive_draws is not aligned with the forecast frame")
        shape = list(payload["draws"].shape)
        if shape != list(entry.get("shape") or []):
            errors.append(f"predictive_draws shape {shape} != manifest {entry.get('shape')}")
    return errors


def _check_source_posterior(path: Path) -> list[str]:
    import xarray as xr

    errors = []
    tree = xr.open_datatree(path, engine=None)
    try:
        children = set(tree.children)
        for group in ("posterior", "sample_stats"):
            if group not in children:
                errors.append(f"source_posterior has no {group} group")
        for key in ("tag", "study", "stage", "origin", "config", "commit"):
            if key not in tree.attrs:
                errors.append(f"source_posterior attrs missing {key}")
    finally:
        tree.close()
    return errors


def verify_cell(
    cell: dict,
    manifest: dict,
    results_root: Path,
    frozen_row: dict,
    *,
    check_contents: bool = True,
) -> dict:
    """Verify one written cell against its frozen row; return its index rows.

    Raises :class:`Section11Error` with the first named failure class.  Classes:
    ``wrong_label``, ``unexpected_gap``, ``missing_structural_gap``,
    ``missing_artifact``, ``artifact_integrity_mismatch``,
    ``units_digest_mismatch``, ``counts_mismatch``, ``source_cache_mismatch``.
    """
    results_root = Path(results_root)
    tag = cell["tag"]
    config = cell["config"]
    if manifest.get("artifact_schema") != "vangja-fixed-case-studies-1.1":
        raise Section11Error(
            "artifact_schema",
            f"{tag}: artifact_schema {manifest.get('artifact_schema')!r} != 'vangja-fixed-case-studies-1.1'",
        )
    block = manifest.get("uncertainty")
    if not isinstance(block, dict):
        raise Section11Error(
            "missing_artifact", f"{tag}: manifest has no uncertainty block (§11 set absent)"
        )
    label = block.get("posterior_predictive_label")
    if label != EXPECTED_LABEL:
        raise Section11Error(
            "wrong_label", f"{tag}: posterior_predictive_label {label!r} != {EXPECTED_LABEL!r}"
        )
    if int(manifest.get("seed", -1)) != int(cell["seed"]):
        raise Section11Error(
            "counts_mismatch",
            f"{tag}: manifest seed {manifest.get('seed')} != expected {cell['seed']}",
        )
    if manifest.get("origin") != cell["origin"] or manifest.get("config") != config:
        raise Section11Error(
            "counts_mismatch",
            f"{tag}: manifest origin/config {manifest.get('origin')}/{manifest.get('config')} "
            f"!= {cell['origin']}/{config}",
        )
    gap_components = [g.get("component") for g in block.get("gaps") or []]
    unexpected = set(gap_components) - GAP_RULES[config]
    if unexpected:
        raise Section11Error(
            "unexpected_gap", f"{tag}: unexpected uncertainty gap(s) {sorted(unexpected)}"
        )
    missing = GAP_RULES[config] - set(gap_components)
    if missing:
        raise Section11Error(
            "missing_structural_gap",
            f"{tag}: expected structural gap(s) {sorted(missing)} are not recorded",
        )
    files = block.get("files") or {}
    expected_roles = {"source_posterior", "predictive_draws", "per_horizon_errors"}
    if config in TRANSFER_CONFIGS:
        expected_roles.add("transferred_prior")
    missing_roles = expected_roles - set(files)
    if missing_roles:
        raise Section11Error(
            "missing_artifact", f"{tag}: uncertainty block lacks role(s) {sorted(missing_roles)}"
        )
    rows = []
    source_posterior_sha = (files.get("source_posterior") or {}).get("sha256")
    for role, entry in sorted(files.items()):
        path = results_root / entry["path"]
        if not path.exists():
            raise Section11Error(
                "missing_artifact", f"{tag}: {role} file is missing: {entry['path']}"
            )
        digest = sha256_file(path)
        if digest != entry.get("sha256"):
            raise Section11Error(
                "artifact_integrity_mismatch",
                f"{tag}: {role} sha256 {digest} != manifest {entry.get('sha256')}",
            )
        size = int(path.stat().st_size)
        if size != int(entry.get("bytes", -1)):
            raise Section11Error(
                "artifact_integrity_mismatch",
                f"{tag}: {role} bytes {size} != manifest {entry.get('bytes')}",
            )
        source_draws_sha256 = ""
        if check_contents:
            if role == "predictive_draws":
                problems = _check_predictive_npz(path, entry)
            elif role == "transferred_prior":
                problems, source_draws_sha256 = _check_transferred_prior(
                    path, entry, source_posterior_sha
                )
            elif role == "source_posterior":
                problems = _check_source_posterior(path)
            elif role == "per_horizon_errors":
                problems = _check_per_horizon_errors(path, entry)
            else:
                problems = []
            if problems:
                raise Section11Error(
                    "artifact_integrity_mismatch", f"{tag}: {role}: " + "; ".join(problems)
                )
        rows.append(
            {
                "tag": tag,
                "origin": cell["origin"],
                "config": config,
                "target_seed": int(cell["seed"]),
                "source_seed": int(cell["source_seed"]),
                "role": role,
                "label": entry.get("label", ""),
                "inference_class": (
                    block.get("source_inference_class")
                    if role in ("source_posterior", "transferred_prior")
                    else block.get("inference_class")
                ),
                "path": entry["path"],
                "sha256": digest,
                "bytes": size,
                "shape": _csv_shape(entry.get("shape")),
                "draws": "" if entry.get("draws") is None else int(entry["draws"]),
                "source_draws_sha256": source_draws_sha256,
            }
        )
    units_path = results_root / f"units_{tag}.csv"
    if not units_path.exists():
        raise Section11Error(
            "missing_artifact", f"{tag}: units_{tag}.csv is missing (cannot prove reproduction)"
        )
    units_digest = sha256_file(units_path)
    if units_digest != frozen_row["units_sha256"]:
        raise Section11Error(
            "units_digest_mismatch",
            f"{tag}: run units sha256 {units_digest} != frozen {frozen_row['units_sha256']}",
        )
    import pandas as pd

    units = pd.read_csv(units_path)
    n_units = int(len(units))
    n_excluded = int(units["excluded"].sum()) if "excluded" in units else 0
    median = float(units["rel_mae"].dropna().median())
    if n_units != int(frozen_row["n_units"]) or n_excluded != int(frozen_row["n_excluded"]):
        raise Section11Error(
            "counts_mismatch",
            f"{tag}: n_units/n_excluded {n_units}/{n_excluded} != frozen "
            f"{frozen_row['n_units']}/{frozen_row['n_excluded']}",
        )
    # The frozen cells.csv prints the median with six decimals; compare at that
    # precision and keep the exact delta in reproduction.csv.  The exact proof
    # of reproduction is the units digest above; this is its consistency check.
    frozen_median = float(frozen_row["median_rel_mae"])
    if round(median, 6) != round(frozen_median, 6):
        raise Section11Error(
            "counts_mismatch",
            f"{tag}: median {median!r} != frozen {frozen_median!r}",
        )
    return {
        "rows": rows,
        "units_sha256": units_digest,
        "n_units": n_units,
        "n_excluded": n_excluded,
        "median": median,
    }


# ---------------------------------------------------------------------------
# Source cache, run-level verification
# ---------------------------------------------------------------------------


def source_cache_digests(source_cache_dir: Path) -> list[dict]:
    cache_dir = Path(source_cache_dir)
    rows = []
    for pkl in sorted(cache_dir.glob("source__*__nuts__seed*.pkl")):
        stem = pkl.name[: -len(".pkl")]
        fit_info = cache_dir / f"{stem}.fit_info.json"
        tscale = cache_dir / f"{stem}.json"
        rows.append(
            {
                "stem": stem,
                "pkl_sha256": sha256_file(pkl),
                "fit_info_sha256": sha256_file(fit_info) if fit_info.exists() else None,
                "t_scale_sha256": sha256_file(tscale) if tscale.exists() else None,
                "bytes": int(pkl.stat().st_size),
            }
        )
    return rows


def verify_source_cache(source_cache_dir: Path, preflight: dict | None) -> dict:
    """No source refit: the 24 cached .pkl files must be byte-identical."""
    current = source_cache_digests(source_cache_dir)
    if len(current) != EXPECTED_SOURCE_FITS:
        raise Section11Error(
            "source_cache_mismatch",
            f"found {len(current)} cached source .pkl files, expected {EXPECTED_SOURCE_FITS}",
        )
    if preflight is None:
        return {"files": current, "verified": False, "note": "no preflight.json supplied"}
    rows = next(
        (c["detail"]["files"] for c in preflight["checks"] if c["name"] == "source_cache"), []
    )
    before = {row["stem"]: row for row in rows}
    for row in current:
        prior = before.get(row["stem"])
        if prior is None:
            raise Section11Error(
                "source_cache_mismatch", f"new source cache file appeared: {row['stem']}"
            )
        if prior["pkl_sha256"] != row["pkl_sha256"]:
            raise Section11Error(
                "source_cache_mismatch",
                f"{row['stem']}: pkl sha256 {row['pkl_sha256']} != preflight "
                f"{prior['pkl_sha256']} (a source refit happened)",
            )
        if prior["fit_info_sha256"] != row["fit_info_sha256"]:
            raise Section11Error(
                "source_cache_mismatch", f"{row['stem']}: fit_info changed"
            )
    if set(before) != {row["stem"] for row in current}:
        raise Section11Error("source_cache_mismatch", "the source cache file set changed")
    return {"files": current, "verified": True, "count": len(current)}


def verify_run(
    results_root: Path,
    confirmation_dir: Path,
    cells: list[dict],
    *,
    source_cache_dir: Path | None = None,
    preflight: dict | None = None,
    check_contents: bool = True,
    run_failures: int = 0,
) -> dict:
    """The AC-4 reproduction proof plus §11 artifact integrity for every cell.

    Returns a dict with the index rows, the per-cell reproduction rows and the
    source-cache relation.  Raises :class:`Section11Error` naming the first
    failing cell and its class; a partial freeze is never possible.
    """
    results_root = Path(results_root)
    frozen = frozen_cells(confirmation_dir)
    expected_tags = {cell["tag"] for cell in cells}
    present_tags = {
        path.name[len("manifest_"):-len(".json")]
        for path in results_root.glob("manifest_*.json")
    }
    unexpected = sorted(present_tags - expected_tags)
    if unexpected:
        raise Section11Error(
            "unexpected_cell",
            f"{len(unexpected)} manifest(s) do not belong to the frozen 96 cells: {unexpected[:5]}",
        )
    missing = sorted(expected_tags - present_tags)
    if missing:
        raise Section11Error(
            "missing_cell", f"{len(missing)} frozen cell(s) have no manifest: {missing[:5]}"
        )
    rows: list[dict] = []
    reproduction: list[dict] = []
    for cell in cells:
        key = (cell["config"], cell["origin"], int(cell["seed"]))
        if key not in frozen:
            raise Section11Error(
                "counts_mismatch",
                f"{cell['tag']}: no frozen cells.csv row for {key}",
            )
        manifest = load_json(results_root / f"manifest_{cell['tag']}.json")
        result = verify_cell(
            cell, manifest, results_root, frozen[key], check_contents=check_contents
        )
        rows.extend(result["rows"])
        reproduction.append(
            {
                "config": cell["config"],
                "origin": cell["origin"],
                "seed": int(cell["seed"]),
                "frozen_units_sha256": frozen[key]["units_sha256"],
                "run_units_sha256": result["units_sha256"],
                "units_match": result["units_sha256"] == frozen[key]["units_sha256"],
                "frozen_n_units": int(frozen[key]["n_units"]),
                "run_n_units": result["n_units"],
                "frozen_n_excluded": int(frozen[key]["n_excluded"]),
                "run_n_excluded": result["n_excluded"],
                "frozen_n_failures": int(frozen[key]["n_failures"]),
                "run_n_failures": int(run_failures),
                "frozen_median_rel_mae": float(frozen[key]["median_rel_mae"]),
                "run_median_rel_mae": result["median"],
                "median_delta": result["median"] - float(frozen[key]["median_rel_mae"]),
            }
        )
    matched = sum(1 for row in reproduction if row["units_match"])
    summary = {
        "config": "__summary__",
        "origin": "",
        "seed": "",
        "frozen_units_sha256": "",
        "run_units_sha256": "",
        "units_match": matched == len(cells),
        "frozen_n_units": sum(row["frozen_n_units"] for row in reproduction),
        "run_n_units": sum(row["run_n_units"] for row in reproduction),
        "frozen_n_excluded": sum(row["frozen_n_excluded"] for row in reproduction),
        "run_n_excluded": sum(row["run_n_excluded"] for row in reproduction),
        "frozen_n_failures": sum(row["frozen_n_failures"] for row in reproduction),
        "run_n_failures": sum(row["run_n_failures"] for row in reproduction),
        "frozen_median_rel_mae": "",
        "run_median_rel_mae": "",
        "median_delta": "",
        "cells_matched": f"{matched}/{len(cells)}",
        "max_abs_median_delta": max(abs(row["median_delta"]) for row in reproduction),
    }
    cache = (
        verify_source_cache(source_cache_dir, preflight)
        if source_cache_dir is not None
        else {"verified": False}
    )
    return {
        "index_rows": rows,
        "reproduction_rows": reproduction + [summary],
        "reproduction": {
            "cells": len(cells),
            "matched": matched,
            "failed": len(cells) - matched,
            "max_abs_median_delta": summary["max_abs_median_delta"],
        },
        "source_cache": cache,
    }


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def diagnostics_rows(
    source_cache_dir: Path, confirmation_dir: Path, cells: list[dict]
) -> list[dict]:
    """One row per source fit: the run's cached fit_info vs the frozen MANIFEST."""
    frozen = load_json(Path(confirmation_dir) / "MANIFEST.json").get("source_fits", {})
    frozen_by_origin = {row["origin"]: row for row in frozen.get("origins") or []}
    note = (
        "under-mixed: the frozen design passes this posterior moment summary into "
        "the target prior, so the scored numbers measure accuracy with those priors, "
        "not transfer strength or its uncertainty"
    )
    cache_dir = Path(source_cache_dir)
    sources: dict[str, dict] = {}
    for cell in cells:
        sources.setdefault(cell["origin"], cell)
    rows = []
    for origin in sorted(sources):
        cell = sources[origin]
        stem = f"source__{origin}__nuts__seed{cell['source_seed']}"
        fit_info = load_json(cache_dir / f"{stem}.fit_info.json")
        diag = fit_info.get("mcmc_diagnostics") or {}
        frozen_row = frozen_by_origin.get(origin, {})
        rows.append(
            {
                "origin": origin,
                "source_seed": int(cell["source_seed"]),
                "source_method": fit_info.get("method", ""),
                "n_chains": int(diag.get("n_chains", 0)),
                "n_draws_per_chain": int(diag.get("n_draws", 0)),
                "n_draws": int(diag.get("n_chains", 0)) * int(diag.get("n_draws", 0)),
                "n_params": int(diag.get("n_params", 0)),
                "max_r_hat": diag.get("max_r_hat"),
                "min_ess_bulk": diag.get("min_ess_bulk"),
                "min_ess_tail": diag.get("min_ess_tail"),
                "min_bfmi": diag.get("min_bfmi"),
                "n_divergences": int(diag.get("n_divergences", 0)),
                "n_max_tree_depth_hits": int(diag.get("n_max_tree_depth_hits", 0)),
                "n_params_r_hat_above_1.01": int(diag.get("n_params_r_hat_above_1.01", 0)),
                "n_params_ess_bulk_below_400": int(diag.get("n_params_ess_bulk_below_400", 0)),
                "target_accept": fit_info.get("target_accept"),
                "fit_info_sha256": sha256_file(cache_dir / f"{stem}.fit_info.json"),
                "frozen_fit_info_sha256": frozen_row.get("fit_info_sha256", ""),
                "matches_frozen": sha256_file(cache_dir / f"{stem}.fit_info.json")
                == frozen_row.get("fit_info_sha256"),
                "mixing_note": note,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Bundle build / check
# ---------------------------------------------------------------------------


BUNDLE_FILES = [
    "README.md",
    "index.csv",
    "reproduction.csv",
    "diagnostics.csv",
    "requirements.csv",
    "manifest.json",
    "build_index.py",
    "prepare_run.py",
]
FIXED_POINT = (
    "MANIFEST.json + SHA256SUMS are the only self-excluded files (a file cannot "
    "hash itself). Every other file in this directory, including the builder "
    "code build_index.py and prepare_run.py, is listed in both; re-running "
    "build_index.py --check (or --write) is the only way to detect a "
    "coordinated rewrite of the two self-excluded files, and any edit to the "
    "builder reds --check until the bundle is resealed."
)


def _run_meta(repo_root: Path, run_id: str) -> dict:
    path = Path(repo_root) / "fixed_case_studies/results/pipeline" / run_id / "manifest.json"
    if not path.exists():
        raise Section11Error(
            "run_meta",
            f"pipeline manifest is missing: {path} (pass --run-id of the executed run)",
        )
    payload = load_json(path)
    stage = next(
        (
            entry
            for entry in payload.get("stages", [])
            if entry.get("study") == "stocks" and entry.get("stage") == "confirmation"
        ),
        None,
    )
    if stage is None:
        raise Section11Error("run_meta", f"no stocks/confirmation stage recorded in {path}")
    return {"pipeline_manifest": str(path), "commit": payload.get("commit"), "stage": stage, "environment": payload.get("environment")}


def run_failure_census(
    results_root: Path, repo_root: Path, run_id: str, cells: list[dict]
) -> dict:
    """Derive the run's failure census instead of asserting zero.

    A failed cell raises inside ``run_cell`` and aborts the stage before a
    manifest is written, so a results tree with one manifest per frozen cell
    plus a zero exit code *is* the census.  The value is read from the run's
    pipeline manifest and the per-cell warning lists; it is never a literal.
    """
    results_root = Path(results_root)
    warnings = 0
    present = 0
    for cell in cells:
        path = results_root / f"manifest_{cell['tag']}.json"
        if not path.exists():
            continue
        present += 1
        block = load_json(path).get("uncertainty") or {}
        if block.get("warnings"):
            warnings += 1
    pipeline = Path(repo_root) / "fixed_case_studies/results/pipeline" / run_id / "manifest.json"
    progress = (
        Path(repo_root)
        / "fixed_case_studies/results/pipeline"
        / run_id
        / "stocks/confirmation/progress.json"
    )
    census: dict = {
        "source": (
            "a failed cell raises and aborts the stage before a manifest is written; "
            "the census is the pipeline stage exit code + completed/total progress + "
            "the per-cell warning lists"
        ),
        "pipeline_manifest": str(pipeline),
        "exit_code": None,
        "status": None,
        "completed": None,
        "total_units": len(cells),
        "cells_with_manifest": present,
        "cells_with_warnings": warnings,
        "failed_cells": 0 if present == len(cells) else len(cells) - present,
    }
    if pipeline.exists():
        payload = load_json(pipeline)
        stage = next(
            (
                entry
                for entry in payload.get("stages", [])
                if entry.get("study") == "stocks" and entry.get("stage") == "confirmation"
            ),
            None,
        )
        if stage is not None:
            census["exit_code"] = stage.get("exit_code")
            census["status"] = stage.get("status")
            census["total_units"] = int(stage.get("total_units", len(cells)))
    if progress.exists():
        census["completed"] = int(load_json(progress).get("completed", 0))
    if census["exit_code"] not in (None, 0) or (
        census["completed"] is not None and census["completed"] != len(cells)
    ):
        census["failed_cells"] = max(census["failed_cells"], 1)
    return census


def cell_commit_census(results_root: Path, cells: list[dict]) -> dict:
    """Count cell manifests by the code commit they recorded."""
    counts: dict[str, int] = {}
    for cell in cells:
        path = Path(results_root) / f"manifest_{cell['tag']}.json"
        if not path.exists():
            continue
        commit = str(load_json(path).get("commit") or "")
        counts[commit] = counts.get(commit, 0) + 1
    return {
        "by_commit": dict(sorted(counts.items())),
        "note": (
            "cell manifests record the commit that wrote them; a replay from an "
            "atomic per-cell checkpoint keeps the original commit"
        ),
    }


def build_bundle(
    results_root: Path,
    confirmation_dir: Path,
    protocol_dir: Path,
    bundle_dir: Path,
    *,
    repo_root: Path,
    run_id: str,
    preflight_path: Path | None = None,
    command: str | None = None,
    code_head_sha: str | None = None,
    env: dict | None = None,
    write: bool = False,
) -> dict:
    """Verify the run, then (``write=True``) write the index bundle."""
    repo_root = Path(repo_root)
    confirmation_dir = Path(confirmation_dir)
    cells = expected_cell_table(Path(protocol_dir))
    if write and preflight_path is None:
        raise Section11Error(
            "preflight",
            "--write requires the preparer's preflight.json: the no-refit and "
            "frozen-input proofs must be recorded in the bundle",
        )
    preflight = load_json(preflight_path) if preflight_path is not None else None
    if preflight is not None and preflight.get("status") != "ok":
        raise Section11Error("preflight", "preflight.json is not a passing preflight")
    failures = run_failure_census(Path(results_root), repo_root, run_id, cells)
    if write:
        # The failure census must be a *pass*, not a missing record: --write is
        # the freeze step and may not seal a tree whose stage failed or never
        # reported completion.
        if failures["exit_code"] != 0:
            raise Section11Error(
                "failures",
                f"pipeline stage exit code {failures['exit_code']!r} != 0 "
                "(a failed cell aborts the stage; do not freeze)",
            )
        if failures["completed"] != len(cells) or failures["total_units"] != len(cells):
            raise Section11Error(
                "failures",
                f"pipeline progress {failures['completed']}/{failures['total_units']} "
                f"!= {len(cells)} frozen cells (do not freeze an incomplete run)",
            )
    run = verify_run(
        results_root,
        confirmation_dir,
        cells,
        source_cache_dir=Path(results_root) / "source_cache",
        preflight=preflight,
        run_failures=int(failures["failed_cells"]),
    )
    if run["reproduction"]["failed"]:
        raise Section11Error(
            "units_digest_mismatch",
            f"{run['reproduction']['failed']} cell(s) did not reproduce the frozen units digest",
        )
    diagnostics = diagnostics_rows(Path(results_root) / "source_cache", confirmation_dir, cells)
    if not all(row["matches_frozen"] for row in diagnostics):
        raise Section11Error(
            "source_cache_mismatch",
            "at least one cached source fit_info differs from the frozen confirmation MANIFEST",
        )
    requirements = [dict(row) for row in REQUIREMENTS]
    label_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}
    gap_counts: dict[str, int] = {"transferred_prior": 0}
    for row in run["index_rows"]:
        role_counts[row["role"]] = role_counts.get(row["role"], 0) + 1
        if row["role"] == "predictive_draws":
            label_counts[row["label"]] = label_counts.get(row["label"], 0) + 1
    for cell in cells:
        manifest = load_json(Path(results_root) / f"manifest_{cell['tag']}.json")
        for gap in manifest["uncertainty"].get("gaps") or []:
            gap_counts[gap["component"]] = gap_counts.get(gap["component"], 0) + 1
    meta = None
    if command is None or code_head_sha is None or env is None:
        meta = _run_meta(repo_root, run_id)
    command = command if command is not None else meta["stage"]["command"]
    code_head_sha = code_head_sha if code_head_sha is not None else meta["commit"]
    env = env if env is not None else meta["environment"]
    environment = {
        **(env or {}),
        "python": sys.version.split()[0],
        "netcdf_engine": _netcdf_engine(),
    }
    data_digest, data_files, data_bytes = _data_digests(repo_root)
    frozen_manifest_digest = sha256_file(confirmation_dir / "MANIFEST.json")
    cells_digest = sha256_file(confirmation_dir / "cells.csv")
    universe_digest = sha256_file(repo_root / PROVENANCE_REL)
    uv_lock_digest = sha256_file(repo_root / "uv.lock")
    dev_summary_digest = sha256_file(
        Path(results_root) / ".." / "development" / "summary_by_config.csv"
    )
    preflight_checks = (
        {check["name"]: check["status"] for check in preflight["checks"]}
        if preflight is not None
        else {}
    )
    timestamps = {
        "built_at": datetime.now().isoformat(),
        "run_started_at": (meta or {}).get("stage", {}).get("started_at", ""),
        "run_finished_at": (meta or {}).get("stage", {}).get("finished_at", ""),
    }
    counts = {
        "cells": len(cells),
        "index_rows": len(run["index_rows"]),
        "reproduction_rows": len(run["reproduction_rows"]) - 1,
        "diagnostics_rows": len(diagnostics),
        "requirements_rows": len(requirements),
        "source_fits": len(diagnostics),
        "artifacts": len(run["index_rows"]),
        "failed_cells": int(failures["failed_cells"]),
        "cells_with_warnings": int(failures["cells_with_warnings"]),
    }
    seeds = {
        "base_seed": 42,
        "cell_seed_rule": "seed_for(oi, ci) = 42 + 100*oi + ci (oi = frozen-origin index 0..23 in protocol/CONFIRMATION_ORIGINS.csv order, ci = run_pipeline.CONFIRMATION_CONFIGS index 0..3)",
        "source_seed_rule": "source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1); constant across the four configs of an origin",
        "n_cells": len(cells),
        "cells": [
            {
                "origin": cell["origin"],
                "config": cell["config"],
                "seed": cell["seed"],
                "source_seed": cell["source_seed"],
                "tag": cell["tag"],
            }
            for cell in cells
        ],
    }
    gate_manifest = {
        "schema": "vangja-section11-gate-manifest-1.0",
        "task_id": TASK_ID,
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "commit_sha": code_head_sha,
        "code_head_sha": code_head_sha,
        "run_id": run_id,
        "reproduction_command": command,
        "environment": environment,
        "seeds": seeds,
        "counts": counts,
        "reproduction": run["reproduction"],
        "non_claims": NON_CLAIMS,
    }
    manifest = {
        "schema": "vangja-section11-retention-1.0",
        "task_id": TASK_ID,
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "code_head_sha": code_head_sha,
        "run_id": run_id,
        "command": command,
        "environment": environment,
        "timestamps": timestamps,
        "seeds": seeds,
        "inputs": {
            "data": {
                "digest": data_digest,
                "files": data_files,
                "bytes": data_bytes,
                "digest_recipe": "sha256 over sorted '<relpath> <sha256>' lines relative to the stocks data root, no trailing newline",
            },
            "universe_sha256": {
                "path": str(PROVENANCE_REL),
                "sha256": universe_digest,
            },
            "development_summary_sha256": dev_summary_digest,
            "uv_lock_sha256": uv_lock_digest,
            "frozen_confirmation": {
                "manifest_sha256": frozen_manifest_digest,
                "cells_sha256": cells_digest,
                "failures_by_cell_sha256": sha256_file(
                    confirmation_dir / "failures_by_cell.csv"
                ),
                "sha256sums_verified": 11,
            },
            "source_cache": run["source_cache"],
            "preflight": {
                "path": str(preflight_path) if preflight_path is not None else None,
                "sha256": sha256_file(preflight_path) if preflight_path is not None else None,
                "status": (preflight or {}).get("status"),
                "checks": preflight_checks,
            },
        },
        "counts": counts,
        "failures": failures,
        "provenance": {
            "cell_commits": cell_commit_census(results_root, cells),
            "reproduction_veto": (
                "freezing is refused unless all 96 units_<tag>.csv sha256 equal the "
                "frozen confirmation/cells.csv units_sha256; that veto certifies the "
                "scored panel, not the §11 payloads"
            ),
        },
        "labels": {
            "posterior_predictive_label": label_counts,
            "expected_label": EXPECTED_LABEL,
            "interpretation": "every target predictive draw is the MAP residual-calibrated heuristic; none is a posterior predictive",
        },
        "roles": role_counts,
        "gaps": gap_counts,
        "reproduction": run["reproduction"],
        "diagnostics": {"rows": len(diagnostics), "note": diagnostics[0]["mixing_note"] if diagnostics else ""},
        "requirements": {
            "rows": len(requirements),
            "verdicts": {
                verdict: sum(1 for row in requirements if row["verdict"] == verdict)
                for verdict in ("met", "partial", "absent")
            },
        },
        "p0_15_status": "PARTIAL",
        "non_claims": NON_CLAIMS,
        "fixed_point": FIXED_POINT,
    }
    if not write:
        return {
            "gate_manifest": gate_manifest,
            "manifest": manifest,
            "index_rows": run["index_rows"],
            "reproduction_rows": run["reproduction_rows"],
            "diagnostics": diagnostics,
            "requirements": requirements,
            "verified": True,
        }
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    index_columns = [
        "tag", "origin", "config", "target_seed", "source_seed", "role", "label",
        "inference_class", "path", "sha256", "bytes", "shape", "draws",
        "source_draws_sha256",
    ]
    reproduction_columns = [
        "config", "origin", "seed", "frozen_units_sha256", "run_units_sha256",
        "units_match", "frozen_n_units", "run_n_units", "frozen_n_excluded",
        "run_n_excluded", "frozen_n_failures", "run_n_failures",
        "frozen_median_rel_mae", "run_median_rel_mae", "median_delta",
        "cells_matched", "max_abs_median_delta",
    ]
    diagnostics_columns = list(diagnostics[0]) if diagnostics else []
    requirements_columns = ["ref", "requirement", "quote", "verdict", "artifacts", "reason"]
    write_csv(bundle_dir / "index.csv", run["index_rows"], index_columns)
    write_csv(bundle_dir / "reproduction.csv", run["reproduction_rows"], reproduction_columns)
    write_csv(bundle_dir / "diagnostics.csv", diagnostics, diagnostics_columns)
    write_csv(bundle_dir / "requirements.csv", requirements, requirements_columns)
    write_json(bundle_dir / "manifest.json", gate_manifest)
    files = {}
    for name in BUNDLE_FILES:
        path = bundle_dir / name
        if not path.exists():
            raise Section11Error("missing_artifact", f"bundle file {name} is missing (README.md is hand-written)")
        files[name] = sha256_file(path)
    manifest["files"] = files
    write_json(bundle_dir / "MANIFEST.json", manifest)
    _write_sha256sums(bundle_dir, BUNDLE_FILES)
    return {"written": str(bundle_dir), "files": files, **{k: manifest[k] for k in ("counts", "reproduction", "labels", "gaps")}}


def _write_sha256sums(bundle_dir: Path, names: list[str]) -> None:
    lines = [f"{sha256_file(bundle_dir / name)}  {name}" for name in names]
    (bundle_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _netcdf_engine() -> str:
    try:
        import h5netcdf  # noqa: F401
        import h5py  # noqa: F401

        return "h5netcdf"
    except ImportError:
        try:
            import netCDF4  # noqa: F401

            return "netCDF4"
        except ImportError:
            return "missing"


def _data_digests(repo_root: Path) -> tuple[str, int, int]:
    data_dir = Path(repo_root) / "fixed_case_studies/stocks/data"
    files = sorted(p for p in data_dir.rglob("*") if p.is_file())
    lines = [f"{p.relative_to(data_dir).as_posix()} {sha256_file(p)}" for p in files]
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return digest, len(files), int(sum(p.stat().st_size for p in files))


def check_bundle(bundle_dir: Path, results_root: Path | None = None) -> dict:
    """Verify the committed bundle; optionally re-hash every referenced artifact."""
    bundle_dir = Path(bundle_dir)
    sums_path = bundle_dir / "SHA256SUMS"
    if not sums_path.exists():
        raise Section11Error("bundle_integrity", f"SHA256SUMS is missing: {sums_path}")
    verified = 0
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        path = bundle_dir / name
        if not path.exists():
            raise Section11Error("missing_artifact", f"bundle file is missing: {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise Section11Error(
                "bundle_integrity", f"{name}: sha256 {actual} != SHA256SUMS {expected}"
            )
        verified += 1
    manifest = load_json(bundle_dir / "MANIFEST.json")
    listed = {name: digest for digest, name in _parse_sums(sums_path)}
    if manifest.get("files") != listed:
        raise Section11Error(
            "bundle_integrity",
            "MANIFEST.json files map does not equal SHA256SUMS (the fixed point is broken)",
        )
    if "fixed_point" not in manifest:
        raise Section11Error("bundle_integrity", "MANIFEST.json does not state its fixed point")
    gate = load_json(bundle_dir / "manifest.json")
    for key in ("commit_sha", "seeds", "environment", "reproduction_command"):
        if key not in gate:
            raise Section11Error(
                "bundle_integrity", f"manifest.json has no {key} (not gate-shaped)"
            )
    index_rows = read_csv(bundle_dir / "index.csv")
    reproduction = read_csv(bundle_dir / "reproduction.csv")
    diagnostics = read_csv(bundle_dir / "diagnostics.csv")
    requirements = read_csv(bundle_dir / "requirements.csv")
    counts = manifest.get("counts") or {}
    if len(index_rows) != int(counts.get("index_rows", -1)):
        raise Section11Error(
            "bundle_integrity",
            f"index.csv rows {len(index_rows)} != MANIFEST {counts.get('index_rows')}",
        )
    if len(reproduction) != int(counts.get("reproduction_rows", -1)) + 1:
        raise Section11Error(
            "bundle_integrity",
            f"reproduction.csv rows {len(reproduction)} != MANIFEST "
            f"{counts.get('reproduction_rows')} + summary",
        )
    if len(diagnostics) != int(counts.get("diagnostics_rows", -1)):
        raise Section11Error(
            "bundle_integrity",
            f"diagnostics.csv rows {len(diagnostics)} != MANIFEST {counts.get('diagnostics_rows')}",
        )
    if len(requirements) != int(counts.get("requirements_rows", -1)):
        raise Section11Error(
            "bundle_integrity",
            f"requirements.csv rows {len(requirements)} != MANIFEST {counts.get('requirements_rows')}",
        )
    summary = next((row for row in reproduction if row["config"] == "__summary__"), None)
    if summary is None or not summary.get("units_match") in (True, "True"):
        raise Section11Error(
            "units_digest_mismatch", "reproduction.csv has no matching summary line"
        )
    rehashed = 0
    if results_root is not None and Path(results_root).exists():
        results_root = Path(results_root)
        for row in index_rows:
            path = results_root / row["path"]
            if not path.exists():
                raise Section11Error(
                    "missing_artifact", f"referenced artifact is missing: {row['path']}"
                )
            digest = sha256_file(path)
            if digest != row["sha256"]:
                raise Section11Error(
                    "artifact_integrity_mismatch",
                    f"{row['role']} {row['path']}: sha256 {digest} != index {row['sha256']}",
                )
            if int(path.stat().st_size) != int(row["bytes"]):
                raise Section11Error(
                    "artifact_integrity_mismatch",
                    f"{row['role']} {row['path']}: byte size changed",
                )
            rehashed += 1
    return {
        "verified": verified,
        "index_rows": len(index_rows),
        "reproduction_rows": len(reproduction),
        "diagnostics_rows": len(diagnostics),
        "requirements_rows": len(requirements),
        "rehashed_artifacts": rehashed,
        "cells_matched": (summary or {}).get("cells_matched"),
    }


def _parse_sums(path: Path) -> list[tuple[str, str]]:
    pairs = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        pairs.append((digest, name))
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument(
        "--preflight",
        type=Path,
        default=None,
        help="preflight.json written by prepare_run.py (enables the source-cache no-refit proof)",
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--verify-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--command", default=None)
    parser.add_argument("--code-head-sha", default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = args.repo_root
    results_root = args.results_root or repo_root / RESULTS_REL
    bundle_dir = args.bundle_dir or repo_root / BUNDLE_REL
    try:
        if args.check:
            payload = check_bundle(bundle_dir, results_root)
            print(
                f"bundle ok: {payload['verified']} files, {payload['index_rows']} index rows, "
                f"{payload['reproduction_rows'] - 1} reproduction rows, "
                f"{payload['rehashed_artifacts']} artifacts re-hashed, "
                f"{payload['cells_matched']} cells matched"
            )
            if args.json_out:
                write_json(args.json_out, payload)
            return 0
        payload = build_bundle(
            results_root,
            repo_root / CONFIRMATION_REL,
            repo_root / PROTOCOL_REL,
            bundle_dir,
            repo_root=repo_root,
            run_id=args.run_id,
            preflight_path=args.preflight,
            command=args.command,
            code_head_sha=args.code_head_sha,
            write=args.write,
        )
    except Section11Error as err:
        print(f"SECTION11 FAILED: {err}", file=sys.stderr)
        return 1
    if args.json_out:
        write_json(args.json_out, {k: v for k, v in payload.items() if k != "index_rows"})
    if args.write:
        print(json.dumps({k: payload[k] for k in ("files", "counts", "reproduction", "gaps")}, indent=1))
    else:
        print(
            f"verify-run ok: {payload['verified']}, "
            f"{payload['manifest']['counts']['cells']} cells, "
            f"{len(payload['index_rows'])} index rows, "
            f"{payload['reproduction_rows'][-1]['cells_matched']} matched"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
