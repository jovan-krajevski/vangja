"""Build, verify and check the PROTOCOL §11 retention index for T-022.

The run (``run_pipeline.py --study smart_home --profile full --stages main``)
writes, per frozen smart-home cell, a ``manifest_<tag>.json``.  The 18
finalist cells (``main``/``no_transfer`` x 3 split labels x 3 repeated seeds)
carry an ``artifact_schema 1.1`` ``uncertainty`` block naming the §11 files
(source posterior, transferred prior, labelled predictive draws, per-horizon
errors); the 15 non-finalist cells carry no uncertainty block and that is by
design (``03_run_main.py`` turns the writer on for the frozen finalists only).

This module freezes an *index* of the emitted files (path, sha256, byte size,
shape, draw count), the reproduction proof against the frozen T-009 baseline,
the source-fit diagnostics recomputed from the reused temperature traces, and a
PROTOCOL §11 requirements table.

    uv run python fixed_case_studies/section11_smart_home/build_index.py \
        --verify-run --run-id t022-section11-smart-home \
        --preflight .pi/artifacts/tasks/T-022/preflight.json
    uv run python fixed_case_studies/section11_smart_home/build_index.py \
        --write --run-id t022-section11-smart-home \
        --preflight .pi/artifacts/tasks/T-022/preflight.json
    uv run python fixed_case_studies/section11_smart_home/build_index.py --check

``--write`` refuses to freeze anything unless the reproduction veto passes for
all 33 cells: the run is void if any cell's ``units_<tag>.csv`` digest differs
from the frozen baseline digest.  The frozen configs, splits, seeds, data tree
and the reused temperature traces are read-only here.

Fixed point: ``MANIFEST.json`` + ``SHA256SUMS`` are the two files that cannot
hash themselves; every other bundle file (README.md, index.csv,
reproduction.csv, diagnostics.csv, requirements.csv, manifest.json,
prepare_run.py, build_index.py) is listed in both.  A coordinated rewrite of
MANIFEST.json and SHA256SUMS is detectable only by re-running
``--write``/``--check``.

No §11 data file is committed: only path + sha256 + shape enter the index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TASK_ID = "T-022"
BASE_SHA = "045f47c78c15c6c153c54c4225c1b2aad5f92940"  # PR-037 merge, the T-022 base
BRANCH = "work/T-022-p015c-smart-home-retention"
RUN_ID = "t022-section11-smart-home"

RESULTS_REL = Path("fixed_case_studies/smart_home/results/main")
BUNDLE_REL = Path("fixed_case_studies/section11_smart_home")
DATA_REL = Path("fixed_case_studies/smart_home/data")
PROGRESS_REL = Path("PROGRESS.md")

EXPECTED_LABEL = "map_residual_heuristic"
EXPECTED_DISTRIBUTION = "student_t_residual_calibrated"
EXPECTED_N_CELLS = 33
EXPECTED_FINALIST_CELLS = 18
EXPECTED_ARTIFACTS = 63
EXPECTED_SOURCE_FITS = 3
SOURCE_POSTERIOR_MIN_DRAWS = 1000
EXPECTED_CELLS_PER_CONFIG = 12
FROZEN_BASELINE_COMMIT = "258a39155ce51a9ac00bf0a77677d4f0c97934a8"
SEED_COLLAPSE_RECIPE = (
    "drop excluded rows; take the mean rel_mae across seeds per "
    "(config, series, origin); take the median over the resulting 12 units"
)
DATA_TREE_SHA256 = "dfafc804259f369e65478fc698400e9e6e1c6038828ebb2b57934c662245db3e"
DATA_FILES = 3
DATA_BYTES = 154364
TEMP_TRACES = {
    "primary": "1ab17b3bb6e24ab837926fc7d9743787bf748c2b4f20c6bfc388e616f8f77c8b",
    "origin_apr": "460c291e83b8602f5f0627ae8f5e7b7e39d4b0d1b034fe1754b9fd77cb2428ed",
    "origin_jul": "d1cfd9e169bc9b402b40d8fa44729fef65fff2957af4576d4504c6cdffda8620",
}
PROGRESS_MEDIANS_3DP = {
    "main": 0.851,
    "regularised": 0.854,
    "shrinkage_10": 0.974,
    "context_group": 1.263,
    "no_transfer": 1.263,
    "uniform_constant_off": 1.341,
    "target_only": 1.976,
}

FINALIST_CONFIGS = frozenset({"main", "no_transfer"})
TRANSFER_CONFIGS = frozenset({"main"})
# The only §11 role gap a cell may carry, by frozen configuration.  Every
# non-finalist cell has no uncertainty block at all (checked separately).
GAP_RULES: dict[str, frozenset[str]] = {
    "main": frozenset(),
    "no_transfer": frozenset({"transferred_prior"}),
}

NON_CLAIMS = [
    "Every target predictive draw in this run is the MAP residual-calibrated "
    "heuristic labelled map_residual_heuristic: it is not a posterior "
    "predictive and is not usable for interval scores (CRPS, PIT, coverage, "
    "sharpness).",
    "No calibration, coverage, CRPS, PIT, sharpness, covariance-preservation "
    "or seed-variability claim is made or supported by this bundle. The label "
    "distribution=student_t_residual_calibrated means residual-scaled (the "
    "scale is estimated from residuals); it is not a probabilistic "
    "calibration claim, and the three repeated seeds are a reproducibility "
    "device, not a seed-variability estimate.",
    "The smart-home study is retrospective development (PROTOCOL §3): it has "
    "no confirmation stage, so nothing here is a confirmatory result. "
    "PROGRESS.md and the frozen baseline are development evidence.",
    "P0-15 is PARTIAL after this task, never closed: P1-4 (six-category "
    "finalist posterior predictives), P0-17 / §11 category 6 "
    "(joint-vs-marginal covariance comparison), P1-10 (repeated-seed stocks "
    "finalists) and §11 categories 3/4/5 remain absent.",
    "The three Boston-temperature source traces are reused byte-identically "
    "from the T-009 run (commit 258a391) under the frozen split seeds; there "
    "is no temperature refit in this task. They have no .fit_info.json "
    "sidecar (the T-009 runner predates it), so diagnostics.csv recomputes the "
    "source diagnostics from the retained posterior/sample_stats draws and "
    "records fit_info_sha256=null with that reason.",
    "The frozen study runner loads its datasets through the package loaders, "
    "which resolve the Kaggle dataset version over api.kaggle.com even when "
    "the payload is cached (kagglehub 1.0.2). No data was fetched, the fetch "
    "stage was not selected, and the frozen data tree digest is identical "
    "before and after the run; the metadata request is disclosed rather than "
    "hidden.",
    "primary and origin_apr share train_start 2016-01-01 and train_end "
    "2016-04-01 (smart_home/config.py:36-45; 03_run_main.py:46-61 gives both "
    "the same 260-day horizon), so the frozen matrix has three split labels "
    "but two distinct training windows: the 18 finalist cells hold 12 "
    "distinct predictive_draws files because the two labels produce the same "
    "targets. That is recorded, not changed.",
    "The reproduction veto (all 33 units_<tag>.csv digests equal the frozen "
    "T-009 baseline) certifies the scored panel only. No frozen digest exists "
    "for the §11 payloads, so their integrity rests on the writer's recorded "
    "digests plus the index re-hash. The seven per-config medians are a "
    "seed-collapse rounding consistency check, not independent evidence.",
    "The §11 data files are not committed: they live under the gitignored, "
    "machine-local results tree, so re-hashing index.csv requires that tree. "
    "Only the path + sha256 + shape + draw count are committed.",
]

# PROTOCOL.md:280-284 (the per-run retention list) and :286-292 (the six rich
# output categories), quoted verbatim.  ``verdict`` is one of met|partial|
# absent and every row states why.  Verdicts are scoped to what exists for
# *this* study; the stocks bundle (fixed_case_studies/section11) answers the
# same table for the confirmation panel.
REQUIREMENTS: list[dict] = [
    {
        "ref": "PROTOCOL.md:281",
        "requirement": "configurations",
        "quote": "configurations",
        "verdict": "met",
        "artifacts": "index.csv (config per row); MANIFEST.json seeds.cells; manifest_<tag>.json config",
        "reason": "each of the 7 frozen MAIN_MATRIX configurations appears on 3 split labels (33 cells; finalists on 9 cells each because of the repeated seeds), one config per cell manifest",
    },
    {
        "ref": "PROTOCOL.md:281",
        "requirement": "splits and origins",
        "quote": "splits and origins",
        "verdict": "met",
        "artifacts": "MANIFEST.json seeds.cells; manifest_<tag>.json origin/extra.split; smart_home/config.py:36-45 (frozen)",
        "reason": "the three frozen split labels (primary, origin_apr, origin_jul) with their train_start/train_end and horizon are recorded per cell; primary and origin_apr share train_start 2016-01-01 and train_end 2016-04-01 and therefore the same 260-day horizon (03_run_main.py:46-61), which is recorded as two distinct training windows rather than three",
    },
    {
        "ref": "PROTOCOL.md:281",
        "requirement": "seeds",
        "quote": "seeds",
        "verdict": "met",
        "artifacts": "MANIFEST.json seeds (rule + all 33 per-cell target seeds and the source seed); manifest_<tag>.json seed; diagnostics.csv source_seed",
        "reason": "target seed = 42 + 100*split_index + config_index for the five non-finalists and FINALIST_SEEDS = (42, 20240816, 7) for the two finalists, in pipeline order; the temperature source seed is the frozen BASE_SEED 42 for every split",
    },
    {
        "ref": "PROTOCOL.md:281",
        "requirement": "environment (branch, commit, package versions)",
        "quote": "environment (branch, commit, package versions)",
        "verdict": "met",
        "artifacts": "manifest.json environment; MANIFEST.json environment/code_head_sha/branch; each cell manifest environment+commit",
        "reason": "branch, code head SHA, package versions, the exact command, the uv.lock digest, the data-tree digest, the three temperature-trace digests and the 33 baseline units digests are recorded; the build records which commit wrote each cell",
    },
    {
        "ref": "PROTOCOL.md:282",
        "requirement": "aligned observations and forecasts",
        "quote": "aligned observations and forecasts",
        "verdict": "met",
        "artifacts": "per_horizon_errors_<tag>.csv (index.csv role per_horizon_errors); forecasts_<tag>.csv alignment check in verify_cell",
        "reason": "per_horizon_errors carries series/group_code/ds/h/draw_index/days_ahead/y/yhat/error/abs_error/squared_error for every aligned observation, the builder re-derives error = y - yhat and joins every (series, ds) row back to the cell's forecast frame; the writer refuses an unaligned draw frame",
    },
    {
        "ref": "PROTOCOL.md:282",
        "requirement": "source draws",
        "quote": "source draws",
        "verdict": "met",
        "artifacts": "source_posterior_<tag>.nc (index.csv role source_posterior; 2000 draws per cell)",
        "reason": "each of the 18 finalist cells carries the cached NUTS temperature posterior (posterior + sample_stats groups, self-describing attrs) the target was transferred from; the 18 files are the 3 cached .pkl traces and 2 distinct source draw sets (primary and origin_apr are the same fit) written once per finalist cell, hence distinct tags/attrs and 18 distinct file sha256. inference_class=mcmc is a class label, not a validity statement (see diagnostics.csv)",
    },
    {
        "ref": "PROTOCOL.md:283",
        "requirement": "transferred prior parameters and covariance",
        "quote": "transferred prior parameters and covariance",
        "verdict": "partial",
        "artifacts": "transferred_prior_<tag>.json (index.csv role transferred_prior) for the 9 main cells",
        "reason": "the 9 main cells carry the source-var -> prior-name mapping plus per-variable and joint mean/sd/covariance/correlation from the same transfer_prior() path the fit used; the 9 no_transfer cells have no transferred prior by design (tune_method=None) and record exactly one structural gap. The 9 files hold 2 distinct source draw sets (primary and origin_apr share a fit). The moments document the prior the target fit was given, not an independent posterior estimate",
    },
    {
        "ref": "PROTOCOL.md:283",
        "requirement": "MAP/ADVI/NUTS diagnostics",
        "quote": "MAP/ADVI/NUTS diagnostics",
        "verdict": "met",
        "artifacts": "diagnostics.csv (3 source-label rows, 2 distinct reused source fits); map_diagnostics.csv (all 33 target MAP fits); manifest_<tag>.json fit_info",
        "reason": "source R-hat/ESS/divergences/tree-depth/BFMI are recomputed from the retained posterior/sample_stats draws and reported with fit_info_sha256=null (no sidecar on the reused traces) and a mixing verdict; the 33 target MAP fits record fun/jac_l2/x_l2/nit/nfev/status/message in map_diagnostics.csv. This is a retention verdict: the diagnostics are recorded. Honest limits: one L-BFGS-B start (no multi-start); status=0 is the relative function reduction, not a gradient test; jac_l2 is 0.020-41.80 (median 0.131), above the 1e-2 map_gradient_norm_max reference in .pi/skills/bayesian-workflow/scripts/diagnose_idata.py:27, but that reference is keyed to a different field (gradient_norm) and is a skill-script default, not a protocol gate; the non-smooth one-sided transfer potentials are a plausible but unverified explanation for a non-zero subgradient, and no optimality certificate exists (this is not a diagnosis of a bad optimum)",
    },
    {
        "ref": "PROTOCOL.md:283",
        "requirement": "posterior-predictive draws for finalists",
        "quote": "posterior-predictive draws for finalists",
        "verdict": "absent",
        "artifacts": "predictive_draws_<tag>.npz are labelled map_residual_heuristic, usable_for_interval_scores=false",
        "reason": "the frozen targets are MAP point fits (smart_home/runner.py:170-183 method='mapx'), so no target posterior exists; real posterior-predictive draws need NUTS target refits (P1-4). The labelled heuristic draws are retained for the 18 finalist cells but are not counted as meeting this item. The 18 cells are emitted on FINALIST_SEEDS, but every numeric result is seed-invariant (identical forecasts and per-horizon errors, objective/gradient, medians and npz draw arrays across the three seeds); only seed labels and file-identity metadata differ (the units' seed column, the npz fit_seed field, and per-cell tag/filename, timestamps and pointer hashes), so this is a plumbing/reproducibility check, not replication or a variance estimate",
    },
    {
        "ref": "PROTOCOL.md:284",
        "requirement": "per-horizon errors",
        "quote": "per-horizon errors",
        "verdict": "met",
        "artifacts": "per_horizon_errors_<tag>.csv (index.csv role per_horizon_errors)",
        "reason": "one file per finalist cell with per-series, per-horizon error columns on the same daily draw axis the predictive draws use; the replacement histograms are not computed (P2-1)",
    },
    {
        "ref": "PROTOCOL.md:284",
        "requirement": "warnings and failures",
        "quote": "warnings and failures",
        "verdict": "met",
        "artifacts": "manifest.json failures census (pipeline exit code + 33/33 completion + per-cell warning lists); manifest_<tag>.json uncertainty.warnings",
        "reason": "a failed cell raises and aborts the stage before a manifest is written, so the 33/33 manifest census with exit code 0 is the run's failure census; it is read from the pipeline manifest and progress file, never asserted, and captured emission warnings are recorded per cell",
    },
    {
        "ref": "PROTOCOL.md:287",
        "requirement": "1. the selected transfer model",
        "quote": "1. the selected transfer model;",
        "verdict": "partial",
        "artifacts": "9 main cells: source_posterior + transferred_prior + labelled predictive_draws + per_horizon_errors",
        "reason": "source draws, prior moments, labelled draws and errors exist for the transfer arm (main) across two distinct training windows (three split labels) and three repeated seeds; the posterior-predictive part of the category does not (MAP targets, P1-4)",
    },
    {
        "ref": "PROTOCOL.md:288",
        "requirement": "2. the selected non-transfer Vangja model",
        "quote": "2. the selected non-transfer Vangja model;",
        "verdict": "partial",
        "artifacts": "9 no_transfer cells: source_posterior + labelled predictive_draws + per_horizon_errors",
        "reason": "same as category 1 plus the structural absence of a transferred prior; the posterior-predictive part does not exist for this MAP arm either",
    },
    {
        "ref": "PROTOCOL.md:289",
        "requirement": "3. the main probabilistic baseline (where available)",
        "quote": "3. the main probabilistic baseline (where available);",
        "verdict": "absent",
        "artifacts": "none",
        "reason": "the frozen smart-home baseline artifacts are point forecasts only (persistence, drift, seasonal naive, rolling/global mean, ARIMA/Holt-Winters point forecasts); producing predictive distributions now would be a new analysis outside the frozen design, not a retention item",
    },
    {
        "ref": "PROTOCOL.md:290",
        "requirement": "4. representative successful-transfer cases",
        "quote": "4. representative successful-transfer cases;",
        "verdict": "absent",
        "artifacts": "none (all 33 cells are retained; no case selection)",
        "reason": "no representative-case selection is made: the 2016 outcomes were already observed in the original study (PROTOCOL §3, retrospective), so any rule written now would be written after the panel's outcomes were observed and could not be established as outcome-blind; choosing cases by their outcome would be selection on the evaluation horizon. The full panel is retained instead (a superset substitute, not the category)",
    },
    {
        "ref": "PROTOCOL.md:291",
        "requirement": "5. representative negative-transfer cases",
        "quote": "5. representative negative-transfer cases;",
        "verdict": "absent",
        "artifacts": "none (all 33 cells are retained; no case selection)",
        "reason": "same: the outcomes were already observed, so a rule written now could not be established as outcome-blind; selecting negative-transfer units from the scored panel would condition on the outcome. The full panel is the superset substitute",
    },
    {
        "ref": "PROTOCOL.md:292",
        "requirement": "6. a representative covariance-capable source comparison",
        "quote": "6. a representative covariance-capable source comparison.",
        "verdict": "absent",
        "artifacts": "none",
        "reason": "the joint-vs-marginal (covariance-capable) comparison needs the frozen parametric arm (P0-17), which this task is forbidden to add; the 3 source posteriors are covariance-capable and indexed for when that arm exists",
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


def expected_cell_table() -> list[dict]:
    """The frozen 33 (origin, config, seed, tag) rows in pipeline order."""
    sys.path.insert(0, str(ROOT))
    from fixed_case_studies.section11_smart_home import prepare_run

    cells = prepare_run.expected_cells()
    if len(cells) != EXPECTED_N_CELLS:
        raise Section11Error(
            "counts_mismatch",
            f"enumerated {len(cells)} cells from the frozen matrix, expected {EXPECTED_N_CELLS}",
        )
    return cells


def _csv_shape(shape) -> str:
    if shape is None:
        return ""
    return json.dumps([int(v) for v in shape], separators=(",", ":"))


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


def _check_per_horizon_errors(
    path: Path, entry: dict, forecasts_path: Path | None
) -> list[str]:
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(path)
    errors = []
    if list(frame.shape) != list(entry.get("shape") or []):
        errors.append(
            f"per_horizon_errors shape {list(frame.shape)} != manifest {entry.get('shape')}"
        )
    required = {
        "series",
        "group_code",
        "ds",
        "h",
        "draw_index",
        "days_ahead",
        "y",
        "yhat",
        "error",
        "abs_error",
        "squared_error",
    }
    missing = required - set(frame.columns)
    if missing:
        errors.append(f"per_horizon_errors lacks column(s) {sorted(missing)}")
        return errors
    declared = set(entry.get("columns") or [])
    if declared and declared != set(frame.columns):
        errors.append("per_horizon_errors columns differ from the manifest's declaration")
    if frame.empty:
        errors.append("per_horizon_errors is empty")
        return errors
    # The error column must be the point-forecast error, recomputed here.
    recomputed = frame["y"].to_numpy(dtype=float) - frame["yhat"].to_numpy(dtype=float)
    if not np.allclose(recomputed, frame["error"].to_numpy(dtype=float), rtol=0, atol=1e-12):
        errors.append("per_horizon_errors error column is not y - yhat")
    if not np.allclose(
        frame["abs_error"].to_numpy(dtype=float), np.abs(recomputed), rtol=0, atol=1e-12
    ):
        errors.append("per_horizon_errors abs_error is not |y - yhat|")
    if (frame["draw_index"] != frame["h"] - 1).any():
        errors.append("per_horizon_errors draw_index is not h - 1")
    if forecasts_path is not None:
        if not forecasts_path.exists():
            errors.append(f"aligned forecast frame is missing: {forecasts_path.name}")
        else:
            forecasts = pd.read_csv(forecasts_path, parse_dates=["ds"])
            joined = frame.copy()
            joined["ds"] = pd.to_datetime(joined["ds"])
            joined = joined.merge(
                forecasts,
                on="ds",
                how="left",
                validate="many_to_one",
            )
            if joined[f"yhat_{int(frame['group_code'].iloc[0])}"].isna().any():
                errors.append(
                    "per_horizon_errors row(s) do not exist in the cell's forecast frame"
                )
            yhat_columns = [f"yhat_{int(code)}" for code in frame["group_code"].unique()]
            missing_columns = [name for name in yhat_columns if name not in joined]
            if missing_columns:
                errors.append(f"forecast frame lacks {missing_columns}")
            else:
                matched = 0
                for code in frame["group_code"].unique():
                    column = f"yhat_{int(code)}"
                    mask = (frame["group_code"] == code).to_numpy()
                    if not np.allclose(
                        joined.loc[mask, "yhat"].to_numpy(dtype=float),
                        joined.loc[mask, column].to_numpy(dtype=float),
                        rtol=0,
                        atol=1e-12,
                    ):
                        errors.append(
                            "per_horizon_errors yhat does not equal the forecast "
                            f"frame's {column}"
                        )
                        break
                    matched += int(mask.sum())
                if matched != len(frame):
                    errors.append("per_horizon_errors rows do not align with the forecast frame")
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
                f"predictive_draws distribution {str(payload['distribution'])!r} "
                f"!= {EXPECTED_DISTRIBUTION!r}"
            )
        if bool(payload["includes_observation_noise"]):
            errors.append("predictive_draws claims to include observation noise")
        if bool(payload["usable_for_interval_scores"]):
            errors.append("predictive_draws claims usability_for_interval_scores")
        if not bool(payload["aligned_with_forecasts"]):
            errors.append("predictive_draws is not aligned with the forecast frame")
        shape = list(payload["draws"].shape)
        if shape != list(entry.get("shape") or []):
            errors.append(
                f"predictive_draws shape {shape} != manifest {entry.get('shape')}"
            )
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
        posterior = tree["posterior"] if "posterior" in children else None
        if posterior is not None:
            draws = (
                int(posterior.sizes.get("chain", 0))
                * int(posterior.sizes.get("draw", 0))
            )
            if draws < SOURCE_POSTERIOR_MIN_DRAWS:
                errors.append(
                    f"source_posterior has {draws} draws, expected >= {SOURCE_POSTERIOR_MIN_DRAWS}"
                )
    finally:
        tree.close()
    return errors


def verify_cell(
    cell: dict,
    manifest: dict,
    results_root: Path,
    baseline_row: dict,
    *,
    check_contents: bool = True,
) -> dict:
    """Verify one written cell against the frozen baseline; return its index rows.

    Raises :class:`Section11Error` with the first named failure class.  Classes:
    ``artifact_schema``, ``unexpected_uncertainty``, ``missing_artifact``,
    ``wrong_label``, ``unexpected_gap``, ``missing_structural_gap``,
    ``artifact_integrity_mismatch``, ``units_digest_mismatch``,
    ``counts_mismatch``.
    """
    results_root = Path(results_root)
    tag = cell["tag"]
    config = cell["config"]
    if manifest.get("artifact_schema") != "vangja-fixed-case-studies-1.1":
        raise Section11Error(
            "artifact_schema",
            f"{tag}: artifact_schema {manifest.get('artifact_schema')!r} != "
            "'vangja-fixed-case-studies-1.1'",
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
    block = manifest.get("uncertainty")
    if config not in FINALIST_CONFIGS:
        # By design: the writer is enabled for the frozen finalists only.
        if isinstance(block, dict):
            raise Section11Error(
                "unexpected_uncertainty",
                f"{tag}: non-finalist cell carries an uncertainty block "
                "(the frozen run enables the §11 writer for finalists only)",
            )
        for prefix, suffix in (
            ("source_posterior", "nc"),
            ("predictive_draws", "npz"),
            ("per_horizon_errors", "csv"),
            ("transferred_prior", "json"),
        ):
            if (results_root / f"{prefix}_{tag}.{suffix}").exists():
                raise Section11Error(
                    "unexpected_uncertainty",
                    f"{tag}: non-finalist cell wrote {prefix}_{tag}.{suffix}",
                )
    else:
        if not isinstance(block, dict):
            raise Section11Error(
                "missing_artifact",
                f"{tag}: finalist manifest has no uncertainty block (§11 set absent)",
            )
        label = block.get("posterior_predictive_label")
        if label != EXPECTED_LABEL:
            raise Section11Error(
                "wrong_label",
                f"{tag}: posterior_predictive_label {label!r} != {EXPECTED_LABEL!r}",
            )
    rows: list[dict] = []
    if isinstance(block, dict):
        gap_components = [g.get("component") for g in block.get("gaps") or []]
        rule = GAP_RULES[config]
        unexpected = set(gap_components) - rule
        if unexpected:
            raise Section11Error(
                "unexpected_gap",
                f"{tag}: unexpected uncertainty gap(s) {sorted(unexpected)}",
            )
        missing = rule - set(gap_components)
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
                "missing_artifact",
                f"{tag}: uncertainty block lacks role(s) {sorted(missing_roles)}",
            )
        extra_roles = set(files) - expected_roles
        if extra_roles:
            raise Section11Error(
                "unexpected_uncertainty",
                f"{tag}: uncertainty block carries unexpected role(s) {sorted(extra_roles)}",
            )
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
                    problems = _check_per_horizon_errors(
                        path, entry, results_root / f"forecasts_{tag}.csv"
                    )
                else:
                    problems = []
                if problems:
                    raise Section11Error(
                        "artifact_integrity_mismatch",
                        f"{tag}: {role}: " + "; ".join(problems),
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
            "missing_artifact",
            f"{tag}: units_{tag}.csv is missing (cannot prove reproduction)",
        )
    units_digest = sha256_file(units_path)
    if units_digest != baseline_row["sha256"]:
        raise Section11Error(
            "units_digest_mismatch",
            f"{tag}: run units sha256 {units_digest} != baseline {baseline_row['sha256']}",
        )
    import pandas as pd

    units = pd.read_csv(units_path)
    n_units = int(len(units))
    n_excluded = int(units["excluded"].sum()) if "excluded" in units else 0
    median = float(units["rel_mae"].dropna().median())
    if n_units != int(baseline_row["n_units"]) or n_excluded != int(
        baseline_row["n_excluded"]
    ):
        raise Section11Error(
            "counts_mismatch",
            f"{tag}: n_units/n_excluded {n_units}/{n_excluded} != baseline "
            f"{baseline_row['n_units']}/{baseline_row['n_excluded']}",
        )
    frozen_median = float(baseline_row["median_rel_mae"])
    if round(median, 6) != round(frozen_median, 6):
        raise Section11Error(
            "counts_mismatch", f"{tag}: median {median!r} != baseline {frozen_median!r}"
        )
    return {
        "rows": rows,
        "units_sha256": units_digest,
        "n_units": n_units,
        "n_excluded": n_excluded,
        "median": median,
    }


# ---------------------------------------------------------------------------
# Run-level verification
# ---------------------------------------------------------------------------


def config_medians(units_rows: list[dict]) -> dict:
    """The documented seed-collapse recipe over the run's per-cell medians.

    Rebuilds the per-unit frame from the run's units files so the seven
    medians are recomputed, not averaged from per-cell medians.
    """
    import pandas as pd

    frames = []
    for row in units_rows:
        frames.append(pd.read_csv(row["units_path"]))
    if not frames:
        raise Section11Error("counts_mismatch", "no units files to aggregate")
    allf = pd.concat(frames, ignore_index=True)
    kept = allf[~allf["excluded"].astype(bool)]
    collapsed = kept.groupby(["config", "series", "origin"], as_index=False)[
        "rel_mae"
    ].mean()
    counts = collapsed.groupby("config").size().to_dict()
    for config, count in counts.items():
        if int(count) != EXPECTED_CELLS_PER_CONFIG:
            raise Section11Error(
                "counts_mismatch",
                f"{config}: {count} collapsed units, expected {EXPECTED_CELLS_PER_CONFIG}",
            )
    return {
        str(name): float(value)
        for name, value in collapsed.groupby("config")["rel_mae"].median().items()
    }


def verify_temp_cache(cache_dir: Path, preflight: dict | None) -> dict:
    """No temperature refit: the three cached .pkl files must be unchanged."""
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        raise Section11Error("temp_cache_mismatch", f"temperature cache is missing: {cache_dir}")
    pkls = sorted(cache_dir.glob("*.pkl"))
    if len(pkls) != EXPECTED_SOURCE_FITS:
        raise Section11Error(
            "temp_cache_mismatch",
            f"found {len(pkls)} cached .pkl files, expected {EXPECTED_SOURCE_FITS}",
        )
    rows = []
    for pkl in pkls:
        stem = pkl.name[: -len(".pkl")]
        rows.append(
            {
                "stem": stem,
                "pkl_sha256": sha256_file(pkl),
                "pkl_bytes": int(pkl.stat().st_size),
            }
        )
    by_stem = {row["stem"]: row for row in rows}
    for split, expected in sorted(TEMP_TRACES.items()):
        stem = f"temp__{split}__seed42"
        row = by_stem.get(stem)
        if row is None:
            raise Section11Error("temp_cache_mismatch", f"cached trace is missing: {stem}.pkl")
        if row["pkl_sha256"] != expected:
            raise Section11Error(
                "temp_cache_mismatch",
                f"{stem}: pkl sha256 {row['pkl_sha256']} != frozen {expected} (a temperature refit happened)",
            )
    if preflight is None:
        return {"files": rows, "verified": False, "note": "no preflight.json supplied"}
    before = next(
        (c["detail"]["files"] for c in preflight["checks"] if c["name"] == "temp_cache"),
        [],
    )
    prior = {row["stem"]: row for row in before}
    if set(prior) != set(by_stem):
        raise Section11Error("temp_cache_mismatch", "the temperature cache file set changed")
    for stem, row in by_stem.items():
        if prior[stem]["pkl_sha256"] != row["pkl_sha256"]:
            raise Section11Error(
                "temp_cache_mismatch",
                f"{stem}: pkl sha256 {row['pkl_sha256']} != preflight {prior[stem]['pkl_sha256']}",
            )
    return {"files": rows, "verified": True, "count": len(rows)}


def verify_data_tree(data_dir: Path, preflight: dict | None) -> dict:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise Section11Error("data_tree_mismatch", f"data tree is missing: {data_dir}")
    files = sorted(p for p in data_dir.rglob("*") if p.is_file())
    lines = [f"{p.relative_to(data_dir).as_posix()} {sha256_file(p)}" for p in files]
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    record = {
        "digest": digest,
        "files": len(files),
        "bytes": int(sum(p.stat().st_size for p in files)),
        "digest_recipe": "sha256 over sorted '<relpath> <sha256>' lines, no trailing newline",
    }
    if record["digest"] != DATA_TREE_SHA256:
        raise Section11Error(
            "data_tree_mismatch",
            f"data digest {record['digest']} != frozen {DATA_TREE_SHA256}",
        )
    if record["files"] != DATA_FILES or record["bytes"] != DATA_BYTES:
        raise Section11Error(
            "data_tree_mismatch",
            f"data tree {record['files']} files / {record['bytes']} B != frozen "
            f"{DATA_FILES}/{DATA_BYTES}",
        )
    if preflight is not None:
        before = next(
            (c["detail"] for c in preflight["checks"] if c["name"] == "data_tree"), None
        )
        if before is None or before.get("digest") != digest:
            raise Section11Error(
                "data_tree_mismatch", "the data tree changed between preflight and the run"
            )
    return record


def verify_run(
    results_root: Path,
    data_dir: Path,
    cells: list[dict],
    *,
    preflight: dict,
    check_contents: bool = True,
    run_failures: int = 0,
) -> dict:
    """The AC-4 reproduction proof plus §11 artifact integrity for every cell."""
    results_root = Path(results_root)
    baseline_rows = next(
        (c["detail"]["files"] for c in preflight["checks"] if c["name"] == "baseline_units"),
        [],
    )
    baseline_detail = next(
        (c["detail"] for c in preflight["checks"] if c["name"] == "baseline_units"),
        {},
    )
    baseline_medians = baseline_detail.get("medians_6dp") or {}
    baseline_failures = int(baseline_detail.get("n_failures", 0))
    baseline = {row["tag"]: row for row in baseline_rows}
    if len(baseline) != len(cells):
        raise Section11Error(
            "counts_mismatch",
            f"preflight carries {len(baseline)} baseline rows, expected {len(cells)}",
        )
    expected_tags = {cell["tag"] for cell in cells}
    present_tags = {
        path.name[len("manifest_") : -len(".json")]
        for path in results_root.glob("manifest_*.json")
    }
    unexpected = sorted(present_tags - expected_tags)
    if unexpected:
        raise Section11Error(
            "unexpected_cell",
            f"{len(unexpected)} manifest(s) do not belong to the frozen 33 cells: {unexpected[:5]}",
        )
    missing = sorted(expected_tags - present_tags)
    if missing:
        raise Section11Error(
            "missing_cell",
            f"{len(missing)} frozen cell(s) have no manifest: {missing[:5]}",
        )
    rows: list[dict] = []
    reproduction: list[dict] = []
    units_rows: list[dict] = []
    for cell in cells:
        tag = cell["tag"]
        if tag not in baseline:
            raise Section11Error(
                "counts_mismatch", f"{tag}: no baseline row in the preflight"
            )
        manifest = load_json(results_root / f"manifest_{tag}.json")
        result = verify_cell(
            cell, manifest, results_root, baseline[tag], check_contents=check_contents
        )
        rows.extend(result["rows"])
        units_rows.append(
            {"units_path": results_root / f"units_{tag}.csv", "tag": tag}
        )
        reproduction.append(
            {
                "config": cell["config"],
                "origin": cell["origin"],
                "seed": int(cell["seed"]),
                "baseline_units_sha256": baseline[tag]["sha256"],
                "run_units_sha256": result["units_sha256"],
                "units_match": result["units_sha256"] == baseline[tag]["sha256"],
                "baseline_n_units": int(baseline[tag]["n_units"]),
                "run_n_units": result["n_units"],
                "baseline_n_excluded": int(baseline[tag]["n_excluded"]),
                "run_n_excluded": result["n_excluded"],
                "baseline_n_failures": baseline_failures,
                "run_n_failures": int(run_failures),
                "baseline_median_rel_mae": float(baseline[tag]["median_rel_mae"]),
                "run_median_rel_mae": result["median"],
                "median_delta": result["median"] - float(baseline[tag]["median_rel_mae"]),
            }
        )
    # The §11 file set itself: exactly 63 files, no strays.  Checked after the
    # per-cell loop so a *missing* referenced file is named precisely, while an
    # unreferenced stray still reds here.
    emitted = sorted(
        path.name
        for prefix in (
            "source_posterior_*.nc",
            "predictive_draws_*.npz",
            "per_horizon_errors_*.csv",
            "transferred_prior_*.json",
        )
        for path in results_root.glob(prefix)
    )
    if len(emitted) != EXPECTED_ARTIFACTS:
        raise Section11Error(
            "counts_mismatch",
            f"the results tree holds {len(emitted)} §11 files, expected {EXPECTED_ARTIFACTS}",
        )
    matched = sum(1 for row in reproduction if row["units_match"])
    summary = {
        "config": "__summary__",
        "origin": "",
        "seed": "",
        "baseline_units_sha256": "",
        "run_units_sha256": "",
        "units_match": matched == len(cells),
        "baseline_n_units": sum(row["baseline_n_units"] for row in reproduction),
        "run_n_units": sum(row["run_n_units"] for row in reproduction),
        "baseline_n_excluded": sum(row["baseline_n_excluded"] for row in reproduction),
        "run_n_excluded": sum(row["run_n_excluded"] for row in reproduction),
        "baseline_n_failures": sum(row["baseline_n_failures"] for row in reproduction),
        "run_n_failures": sum(row["run_n_failures"] for row in reproduction),
        "baseline_median_rel_mae": "",
        "run_median_rel_mae": "",
        "median_delta": "",
        "cells_matched": f"{matched}/{len(cells)}",
        "max_abs_median_delta": max(abs(row["median_delta"]) for row in reproduction),
    }
    medians = config_medians(units_rows)
    median_checks = []
    for config, median in sorted(medians.items()):
        if config not in baseline_medians:
            raise Section11Error(
                "counts_mismatch", f"{config}: no baseline median in the preflight"
            )
        baseline_6dp = round(float(baseline_medians[config]), 6)
        run_6dp = round(median, 6)
        progress_3dp = PROGRESS_MEDIANS_3DP[config]
        if run_6dp != baseline_6dp:
            raise Section11Error(
                "counts_mismatch",
                f"{config}: run median {run_6dp} != baseline {baseline_6dp}",
            )
        if abs(run_6dp - progress_3dp) > 5e-4:
            raise Section11Error(
                "counts_mismatch",
                f"{config}: run median {run_6dp} does not round to PROGRESS.md {progress_3dp}",
            )
        median_checks.append(
            {
                "config": config,
                "run_median_6dp": run_6dp,
                "baseline_median_6dp": baseline_6dp,
                "progress_median_3dp": progress_3dp,
                "delta": run_6dp - baseline_6dp,
            }
        )
    cache = verify_temp_cache(results_root / "temp_cache", preflight)
    data = verify_data_tree(data_dir, preflight)
    return {
        "index_rows": rows,
        "reproduction_rows": reproduction + [summary],
        "reproduction": {
            "cells": len(cells),
            "matched": matched,
            "failed": len(cells) - matched,
            "max_abs_median_delta": summary["max_abs_median_delta"],
        },
        "medians": median_checks,
        "temp_cache": cache,
        "data": data,
    }


# ---------------------------------------------------------------------------
# Diagnostics recomputed from the retained source draws
# ---------------------------------------------------------------------------


def _source_diagnostics(path: Path) -> dict:
    """Recompute the source-fit diagnostics from the retained posterior draws.

    The reused T-009 traces have no ``.fit_info.json`` sidecar, so nothing can
    be copied; the aggregation mirrors ``vangja.time_series._mcmc_diagnostics``
    (the same thresholds the study manifests use).
    """
    import arviz as az
    import numpy as np
    import xarray as xr

    from vangja.time_series import ESS_BULK_LIMIT, R_HAT_LIMIT

    tree = xr.open_datatree(path, engine=None)
    try:
        groups = {name: tree[name].to_dataset() for name in tree.children}
        idata = az.InferenceData(
            xr.Dataset(), children={name: xr.DataTree(ds) for name, ds in groups.items()}
        )
        out: dict = {
            "n_chains": int(idata.posterior.sizes["chain"]),
            "n_draws": int(idata.posterior.sizes["draw"]),
            "n_params": int(len(az.summary(idata))),
            "max_r_hat": None,
            "min_ess_bulk": None,
            "min_ess_tail": None,
            "n_params_r_hat_above_1.01": None,
            "n_params_ess_bulk_below_400": None,
            "n_divergences": None,
            "max_tree_depth": None,
            "n_max_tree_depth_hits": None,
            "min_bfmi": None,
        }
        summary = az.summary(idata)
        for source, target in (
            ("r_hat", "max_r_hat"),
            ("ess_bulk", "min_ess_bulk"),
            ("ess_tail", "min_ess_tail"),
        ):
            if source not in summary:
                continue
            values = summary[source].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if not finite.size:
                continue
            out[target] = float(finite.max() if target == "max_r_hat" else finite.min())
            if target == "max_r_hat":
                out["n_params_r_hat_above_1.01"] = int((finite > R_HAT_LIMIT).sum())
            elif target == "min_ess_bulk":
                out["n_params_ess_bulk_below_400"] = int(
                    (finite < ESS_BULK_LIMIT).sum()
                )
        stats = idata.sample_stats
        if "diverging" in stats:
            out["n_divergences"] = int(np.asarray(stats["diverging"]).sum())
        for depth_key in ("tree_depth", "depth"):
            if depth_key in stats:
                out["max_tree_depth"] = int(np.asarray(stats[depth_key]).max())
                break
        if "maxdepth_reached" in stats:
            out["n_max_tree_depth_hits"] = int(
                np.asarray(stats["maxdepth_reached"]).sum()
            )
        if "energy" in stats:
            bfmi = np.asarray(az.bfmi(idata)["energy"].values, dtype=float)
            finite = bfmi[np.isfinite(bfmi)]
            if finite.size:
                out["min_bfmi"] = float(finite.min())
    finally:
        tree.close()
    return out


def _mixing_verdict(diag: dict) -> str:
    problems = []
    if diag.get("max_r_hat") is not None and diag["max_r_hat"] > 1.01:
        problems.append(f"max R-hat {diag['max_r_hat']:.4f} > 1.01")
    if diag.get("min_ess_bulk") is not None and diag["min_ess_bulk"] < 400:
        problems.append(f"min ESS-bulk {diag['min_ess_bulk']:.1f} < 400")
    if diag.get("min_bfmi") is not None and diag["min_bfmi"] < 0.3:
        problems.append(f"min BFMI {diag['min_bfmi']:.3f} < 0.3")
    if diag.get("n_divergences"):
        problems.append(f"{diag['n_divergences']} divergence(s)")
    return "under-mixed: " + "; ".join(problems) if problems else "well mixed on these thresholds"


def diagnostics_rows(results_root: Path, cells: list[dict]) -> list[dict]:
    """One row per reused temperature source fit (3 rows)."""
    results_root = Path(results_root)
    sources: dict[str, dict] = {}
    for cell in cells:
        if cell["finalist"]:
            sources.setdefault(cell["origin"], cell)
    rows = []
    note = (
        "fit_info_sha256=null: the reused trace has no .fit_info.json sidecar; "
        "diagnostics are recomputed from the retained posterior/sample_stats "
        "draws, so the target prior is the prior the fit was given, not a "
        "stable posterior estimate for covariance or transfer-strength claims"
    )
    for origin in sorted(sources):
        cell = sources[origin]
        path = results_root / f"source_posterior_{cell['tag']}.nc"
        if not path.exists():
            raise Section11Error(
                "missing_artifact", f"source posterior is missing for {origin}: {path.name}"
            )
        diag = _source_diagnostics(path)
        rows.append(
            {
                "origin": origin,
                "source_seed": int(cell["source_seed"]),
                "source_method": "nuts",
                "source_posterior": path.name,
                "source_posterior_sha256": sha256_file(path),
                "n_chains": diag["n_chains"],
                "n_draws_per_chain": diag["n_draws"],
                "n_draws": diag["n_chains"] * diag["n_draws"],
                "n_params": diag["n_params"],
                "max_r_hat": diag["max_r_hat"],
                "min_ess_bulk": diag["min_ess_bulk"],
                "min_ess_tail": diag["min_ess_tail"],
                "min_bfmi": diag["min_bfmi"],
                "n_divergences": diag["n_divergences"],
                "max_tree_depth": diag["max_tree_depth"],
                "n_max_tree_depth_hits": diag["n_max_tree_depth_hits"],
                "n_params_r_hat_above_1.01": diag["n_params_r_hat_above_1.01"],
                "n_params_ess_bulk_below_400": diag["n_params_ess_bulk_below_400"],
                "target_accept": "null",
                "fit_info_sha256": "null",
                "mixing_verdict": _mixing_verdict(diag),
                "note": note,
            }
        )
    if len(rows) != EXPECTED_SOURCE_FITS:
        raise Section11Error(
            "counts_mismatch",
            f"{len(rows)} source-fit rows, expected {EXPECTED_SOURCE_FITS}",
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
    "map_diagnostics.csv",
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


def map_diagnostics_rows(results_root: Path, cells: list[dict]) -> list[dict]:
    """One row per target MAP fit, read from the cell manifest's ``fit_info``.

    The frozen targets are L-BFGS-B MAP fits (``method='mapx'``); the retained
    ``fit_info.map_diagnostics`` is the target-side diagnostic this run can
    record.  It is a single start, so the row states the optimizer evidence and
    the bundle README records the multi-start/gradient caveat.
    """
    results_root = Path(results_root)
    rows = []
    for cell in cells:
        manifest = load_json(results_root / f"manifest_{cell['tag']}.json")
        fit_info = manifest.get("fit_info") or {}
        diag = fit_info.get("map_diagnostics") or {}
        jac_shape = diag.get("jac_shape") or []
        rows.append(
            {
                "tag": cell["tag"],
                "origin": cell["origin"],
                "config": cell["config"],
                "seed": int(cell["seed"]),
                "method": diag.get("method", ""),
                "fun": diag.get("fun", ""),
                "jac_l2": diag.get("jac_l2", ""),
                "n_params": int(jac_shape[0]) if jac_shape else "",
                "x_l2": diag.get("x_l2", ""),
                "nit": diag.get("nit", ""),
                "nfev": diag.get("nfev", ""),
                "njev": diag.get("njev", ""),
                "status": diag.get("status", ""),
                "success": diag.get("success", ""),
                "message": diag.get("message", ""),
            }
        )
    if len(rows) != EXPECTED_N_CELLS:
        raise Section11Error(
            "counts_mismatch",
            f"{len(rows)} target MAP diagnostic rows, expected {EXPECTED_N_CELLS}",
        )
    return rows


def _map_diagnostics_summary(rows: list[dict]) -> dict:
    jac = [float(row["jac_l2"]) for row in rows if row["jac_l2"] != ""]
    jac.sort()
    return {
        "rows": len(rows),
        "cells_with_map_diagnostics": sum(1 for row in rows if row["jac_l2"] != ""),
        "single_start": True,
        "multi_start": False,
        "jac_l2_min": jac[0] if jac else None,
        "jac_l2_median": jac[len(jac) // 2] if jac else None,
        "jac_l2_max": jac[-1] if jac else None,
        "n_cells_above_1e_2": sum(1 for value in jac if value > 1e-2),
        "caveat": (
            "single L-BFGS-B start, no multi-start; status=0 is the relative "
            "function reduction, not a gradient test. jac_l2 is the L2 norm "
            "of the objective gradient at the reported optimum; it exceeds "
            "the 1e-2 map_gradient_norm_max reference in "
            ".pi/skills/bayesian-workflow/scripts/diagnose_idata.py:27 in "
            "every cell, but that reference is keyed to a different field "
            "(gradient_norm) and is a skill-script default, not a protocol "
            "gate. The non-smooth one-sided transfer potentials are a plausible "
            "but unverified explanation for a non-zero subgradient; the operative "
            "limit is that no optimality certificate exists, and this is not a "
            "diagnosis."
        ),
    }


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
            if entry.get("study") == "smart_home" and entry.get("stage") == "main"
        ),
        None,
    )
    if stage is None:
        raise Section11Error(
            "run_meta", f"no smart_home/main stage recorded in {path}"
        )
    return {
        "pipeline_manifest": str(path),
        "commit": payload.get("commit"),
        "stage": stage,
        "environment": payload.get("environment"),
    }


def run_failure_census(
    results_root: Path, repo_root: Path, run_id: str, cells: list[dict]
) -> dict:
    """Derive the run's failure census instead of asserting zero."""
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
    pipeline = (
        Path(repo_root) / "fixed_case_studies/results/pipeline" / run_id / "manifest.json"
    )
    progress = (
        Path(repo_root)
        / "fixed_case_studies/results/pipeline"
        / run_id
        / "smart_home/main/progress.json"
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
        "failures_csv_present": (results_root / "failures.csv").exists(),
    }
    if pipeline.exists():
        payload = load_json(pipeline)
        stage = next(
            (
                entry
                for entry in payload.get("stages", [])
                if entry.get("study") == "smart_home" and entry.get("stage") == "main"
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


def _package_versions() -> dict:
    versions = {}
    for name in (
        "pymc",
        "pytensor",
        "arviz",
        "xarray",
        "h5netcdf",
        "h5py",
        "numpy",
        "pandas",
        "vangja",
    ):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[name] = "missing"
    return versions


def build_bundle(
    results_root: Path,
    bundle_dir: Path,
    *,
    repo_root: Path,
    run_id: str,
    preflight_path: Path,
    command: str | None = None,
    code_head_sha: str | None = None,
    env: dict | None = None,
    write: bool = False,
) -> dict:
    """Verify the run, then (``write=True``) write the index bundle."""
    repo_root = Path(repo_root)
    cells = expected_cell_table()
    if preflight_path is None:
        raise Section11Error(
            "preflight",
            "--write requires the preparer's preflight.json: the no-refit and "
            "frozen-input proofs must be recorded in the bundle",
        )
    preflight = load_json(Path(preflight_path))
    if preflight.get("status") != "ok":
        raise Section11Error("preflight", "preflight.json is not a passing preflight")
    failures = run_failure_census(Path(results_root), repo_root, run_id, cells)
    if write:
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
        Path(results_root),
        Path(repo_root) / DATA_REL,
        cells,
        preflight=preflight,
        run_failures=int(failures["failed_cells"]),
    )
    if run["reproduction"]["failed"]:
        raise Section11Error(
            "units_digest_mismatch",
            f"{run['reproduction']['failed']} cell(s) did not reproduce the baseline units digest",
        )
    diagnostics = diagnostics_rows(Path(results_root), cells)
    map_diagnostics = map_diagnostics_rows(Path(results_root), cells)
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
        for gap in (manifest.get("uncertainty") or {}).get("gaps") or []:
            gap_counts[gap["component"]] = gap_counts.get(gap["component"], 0) + 1
    meta = _run_meta(repo_root, run_id)
    command = command if command is not None else meta["stage"]["command"]
    code_head_sha = code_head_sha if code_head_sha is not None else meta["commit"]
    environment = {
        **(meta.get("environment") or {}),
        **(env or {}),
        "python": sys.version.split()[0],
        "netcdf_engine": _netcdf_engine(),
        "packages": _package_versions(),
    }
    writer = next(
        (c["detail"] for c in preflight["checks"] if c["name"] == "writer_code"), {}
    )
    temp_rows = next(
        (c["detail"]["files"] for c in preflight["checks"] if c["name"] == "temp_cache"),
        [],
    )
    baseline_check = next(
        (c["detail"] for c in preflight["checks"] if c["name"] == "baseline_units"),
        {},
    )
    progress_check = next(
        (c["detail"] for c in preflight["checks"] if c["name"] == "progress_medians"),
        {},
    )
    timestamps = {
        "built_at": datetime.now().isoformat(),
        "run_started_at": (meta or {}).get("stage", {}).get("started_at", ""),
        "run_finished_at": (meta or {}).get("stage", {}).get("finished_at", ""),
    }
    counts = {
        "cells": len(cells),
        "finalist_cells": sum(1 for cell in cells if cell["finalist"]),
        "non_finalist_cells": sum(1 for cell in cells if not cell["finalist"]),
        "index_rows": len(run["index_rows"]),
        "reproduction_rows": len(run["reproduction_rows"]) - 1,
        "diagnostics_rows": len(diagnostics),
        "map_diagnostics_rows": len(map_diagnostics),
        "requirements_rows": len(requirements),
        "artifacts": len(run["index_rows"]),
        "failed_cells": int(failures["failed_cells"]),
        "cells_with_warnings": int(failures["cells_with_warnings"]),
        "baseline_units_files": len(baseline_check.get("files") or []),
    }
    seeds = {
        "base_seed": 42,
        "cell_seed_rule": (
            "42 + 100*split_index + config_index for the five non-finalist "
            "configurations (split_index in smart_home_splits() order, "
            "config_index in cfg.MAIN_MATRIX order); FINALIST_SEEDS = "
            "(42, 20240816, 7) for the two frozen finalists"
        ),
        "source_seed_rule": (
            "the cached temperature trace is keyed temp__<split>__seed42 "
            "(common.BASE_SEED); one trace per split, shared by every config"
        ),
        "finalist_seeds": [42, 20240816, 7],
        "n_cells": len(cells),
        "cells": [
            {
                "origin": cell["origin"],
                "config": cell["config"],
                "seed": cell["seed"],
                "source_seed": cell["source_seed"],
                "finalist": cell["finalist"],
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
        "run_id": run_id,
        "commit_sha": code_head_sha,
        "code_head_sha": code_head_sha,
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
            "data": run["data"],
            "uv_lock_sha256": sha256_file(repo_root / "uv.lock"),
            "writer_code": writer,
            "temperature_traces": {
                "files": temp_rows,
                "reuse_note": (
                    "copied byte-identically from "
                    f"{preflight.get('source_root')} (T-009, commit {FROZEN_BASELINE_COMMIT}); "
                    "no temperature refit, no .fit_info.json sidecar exists, source "
                    "diagnostics are recomputed from the retained draws"
                ),
            },
            "baseline": {
                "source_commit": FROZEN_BASELINE_COMMIT,
                "dir": preflight.get("baseline_dir"),
                "files": baseline_check.get("files") or [],
                "medians_6dp": baseline_check.get("medians_6dp") or {},
                "recipe": SEED_COLLAPSE_RECIPE,
                "progress_md": {
                    "path": progress_check.get("path"),
                    "sha256": progress_check.get("sha256"),
                    "medians_3dp": PROGRESS_MEDIANS_3DP,
                },
            },
            "preflight": {
                "path": str(preflight_path),
                "sha256": sha256_file(Path(preflight_path)),
                "status": preflight.get("status"),
                "checks": {
                    check["name"]: check["status"] for check in preflight["checks"]
                },
                "loader_egress": preflight.get("loader_egress"),
            },
        },
        "counts": counts,
        "failures": failures,
        "provenance": {
            "cell_commits": cell_commit_census(Path(results_root), cells),
            "reproduction_veto": (
                "freezing is refused unless all 33 units_<tag>.csv sha256 equal the "
                "frozen T-009 baseline digests; that veto certifies the scored panel, "
                "not the §11 payloads"
            ),
        },
        "labels": {
            "posterior_predictive_label": label_counts,
            "expected_label": EXPECTED_LABEL,
            "interpretation": (
                "every target predictive draw is the MAP residual-calibrated heuristic; "
                "none is a posterior predictive"
            ),
        },
        "roles": role_counts,
        "gaps": gap_counts,
        "reproduction": run["reproduction"],
        "medians": run["medians"],
        "diagnostics": {
            "rows": len(diagnostics),
            "source": "recomputed from the retained source posterior draws",
            "fit_info": (
                "absent on the reused traces (fit_info_sha256=null; no "
                ".fit_info.json sidecar exists)"
            ),
        },
        "map_diagnostics": _map_diagnostics_summary(map_diagnostics),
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
        "config", "origin", "seed", "baseline_units_sha256", "run_units_sha256",
        "units_match", "baseline_n_units", "run_n_units", "baseline_n_excluded",
        "run_n_excluded", "baseline_n_failures", "run_n_failures",
        "baseline_median_rel_mae", "run_median_rel_mae", "median_delta",
        "cells_matched", "max_abs_median_delta",
    ]
    diagnostics_columns = list(diagnostics[0]) if diagnostics else []
    map_diagnostics_columns = list(map_diagnostics[0]) if map_diagnostics else []
    requirements_columns = ["ref", "requirement", "quote", "verdict", "artifacts", "reason"]
    write_csv(bundle_dir / "index.csv", run["index_rows"], index_columns)
    write_csv(bundle_dir / "reproduction.csv", run["reproduction_rows"], reproduction_columns)
    write_csv(bundle_dir / "diagnostics.csv", diagnostics, diagnostics_columns)
    write_csv(
        bundle_dir / "map_diagnostics.csv", map_diagnostics, map_diagnostics_columns
    )
    write_csv(bundle_dir / "requirements.csv", requirements, requirements_columns)
    write_json(bundle_dir / "manifest.json", gate_manifest)
    files = {}
    for name in BUNDLE_FILES:
        path = bundle_dir / name
        if not path.exists():
            raise Section11Error(
                "missing_artifact",
                f"bundle file {name} is missing (README.md is hand-written)",
            )
        files[name] = sha256_file(path)
    manifest["files"] = files
    write_json(bundle_dir / "MANIFEST.json", manifest)
    _write_sha256sums(bundle_dir, BUNDLE_FILES)
    return {
        "written": str(bundle_dir),
        "files": files,
        **{k: manifest[k] for k in ("counts", "reproduction", "labels", "gaps")},
    }


def _write_sha256sums(bundle_dir: Path, names: list[str]) -> None:
    lines = [f"{sha256_file(bundle_dir / name)}  {name}" for name in names]
    (bundle_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    map_diagnostics = read_csv(bundle_dir / "map_diagnostics.csv")
    requirements = read_csv(bundle_dir / "requirements.csv")
    counts = manifest.get("counts") or {}
    expected = {
        "index_rows": (index_rows, counts.get("index_rows")),
        "diagnostics_rows": (diagnostics, counts.get("diagnostics_rows")),
        "map_diagnostics_rows": (
            map_diagnostics,
            counts.get("map_diagnostics_rows"),
        ),
        "requirements_rows": (requirements, counts.get("requirements_rows")),
    }
    for name, (rows, recorded) in expected.items():
        if len(rows) != int(recorded if recorded is not None else -1):
            raise Section11Error(
                "bundle_integrity", f"{name} {len(rows)} != MANIFEST {recorded}"
            )
    if len(reproduction) != int(counts.get("reproduction_rows", -1)) + 1:
        raise Section11Error(
            "bundle_integrity",
            f"reproduction.csv rows {len(reproduction)} != MANIFEST "
            f"{counts.get('reproduction_rows')} + summary",
        )
    summary = next((row for row in reproduction if row["config"] == "__summary__"), None)
    if summary is None or not summary.get("units_match") in (True, "True"):
        raise Section11Error(
            "units_digest_mismatch", "reproduction.csv has no matching summary line"
        )
    if len(index_rows) != EXPECTED_ARTIFACTS:
        raise Section11Error(
            "bundle_integrity",
            f"index.csv has {len(index_rows)} rows, expected {EXPECTED_ARTIFACTS}",
        )
    labelled = {row["label"] for row in index_rows if row["role"] == "predictive_draws"}
    if labelled != {EXPECTED_LABEL}:
        raise Section11Error(
            "wrong_label",
            f"index.csv carries predictive-draw labels {sorted(labelled)} != {EXPECTED_LABEL}",
        )
    rehashed = 0
    rehashed_units = 0
    units_verified = False
    baseline_by_tag = {
        entry.get("tag"): entry.get("sha256")
        for entry in (
            (manifest.get("inputs") or {}).get("baseline", {}).get("files") or []
        )
    }
    # Table-to-table veto check: reproduction.csv's run digests and the
    # committed baseline digests in MANIFEST.json must agree cell by cell even
    # when the results tree is absent (no bytes needed, both tables committed).
    for row in reproduction:
        if row.get("config") == "__summary__":
            continue
        tag = f"{row['config']}__{row['origin']}__seed{row['seed']}"
        baseline = baseline_by_tag.get(tag)
        if baseline is None:
            raise Section11Error(
                "bundle_integrity",
                f"reproduction.csv tag {tag} has no baseline digest in "
                "MANIFEST.inputs.baseline.files",
            )
        if row["run_units_sha256"] != baseline:
            raise Section11Error(
                "units_digest_mismatch",
                f"units_{tag}.csv: reproduction.csv run digest "
                f"{row['run_units_sha256']} != baseline {baseline}",
            )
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
        for row in reproduction:
            if row.get("config") == "__summary__":
                continue
            tag = f"{row['config']}__{row['origin']}__seed{row['seed']}"
            path = results_root / f"units_{tag}.csv"
            if not path.exists():
                raise Section11Error(
                    "missing_artifact",
                    f"referenced units file is missing: units_{tag}.csv",
                )
            digest = sha256_file(path)
            if digest != row["run_units_sha256"]:
                raise Section11Error(
                    "artifact_integrity_mismatch",
                    f"units_{tag}.csv: sha256 {digest} != reproduction.csv "
                    f"{row['run_units_sha256']}",
                )
            if digest != baseline_by_tag[tag]:
                raise Section11Error(
                    "units_digest_mismatch",
                    f"units_{tag}.csv: sha256 {digest} != baseline {baseline_by_tag[tag]}",
                )
            rehashed_units += 1
        units_verified = True
    return {
        "verified": verified,
        "index_rows": len(index_rows),
        "reproduction_rows": len(reproduction),
        "diagnostics_rows": len(diagnostics),
        "map_diagnostics_rows": len(map_diagnostics),
        "requirements_rows": len(requirements),
        "rehashed_artifacts": rehashed,
        "rehashed_units": rehashed_units,
        "units_verified": units_verified,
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
        help="preflight.json written by prepare_run.py (required for --write)",
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--verify-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--command", default=None)
    parser.add_argument("--code-head-sha", default=None)
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="JSON object of extra environment variables (e.g. the run's thread env)",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = args.repo_root
    results_root = args.results_root or repo_root / RESULTS_REL
    bundle_dir = args.bundle_dir or repo_root / BUNDLE_REL
    try:
        if args.check:
            payload = check_bundle(bundle_dir, results_root)
            units_note = (
                f"{payload['rehashed_units']} units re-hashed"
                if payload["units_verified"]
                else "units not re-hashed (results tree absent)"
            )
            print(
                f"bundle ok: {payload['verified']} files, {payload['index_rows']} index rows, "
                f"{payload['reproduction_rows'] - 1} reproduction rows, "
                f"{payload['rehashed_artifacts']} artifacts + {units_note}, "
                f"{payload['cells_matched']} cells matched"
            )
            if args.json_out:
                write_json(args.json_out, payload)
            return 0
        payload = build_bundle(
            results_root,
            bundle_dir,
            repo_root=repo_root,
            run_id=args.run_id,
            preflight_path=args.preflight,
            command=args.command,
            code_head_sha=args.code_head_sha,
            env=load_json(args.env_file) if args.env_file else None,
            write=args.write,
        )
    except Section11Error as err:
        print(f"SECTION11 FAILED: {err}", file=sys.stderr)
        return 1
    if args.json_out:
        write_json(args.json_out, {k: v for k, v in payload.items() if k != "index_rows"})
    if args.write:
        print(
            json.dumps(
                {k: payload[k] for k in ("files", "counts", "reproduction", "gaps")},
                indent=1,
            )
        )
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
