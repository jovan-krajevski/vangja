"""Dry-run planner for the frozen joint-vs-marginal comparison (P0-17).

``uv run python fixed_case_studies/covariance_comparison/run.py --plan``

enumerates the 48 marginal cells (24 frozen confirmation origins x 2 twins),
pins each cell's reused source-cache stem/digest and reused target seed, and
writes ``plan.json`` plus a gate-shaped ``plan_manifest.json`` under
``--out``.  It performs **no fit, no data fetch and no network access**, and
it cannot select or score a configuration: it never builds a model and never
reads a units or forecast file.

The 48 fits are the P1-3 experiment.  This module deliberately has no
``--run`` mode yet: that mode belongs to a queued experiment with a
checkpoint/resume record, not to a design task.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

if __package__ in (None, ""):
    # ``uv run python fixed_case_studies/covariance_comparison/run.py`` puts
    # only the script's directory on sys.path; add the repo root so the
    # documented command works exactly as written (sibling entry points do
    # the same).  Importing as a module takes the other branch.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fixed_case_studies import common
from fixed_case_studies.covariance_comparison import compare, config

SCHEMA = "vangja-covariance-comparison-plan-1.0"
TASK_ID = "T-023"
DEFAULT_OUT = (
    config.FIXED_CASE_STUDIES / "results" / "covariance_comparison" / "plan-0"
)


def _git(*args: str) -> str:
    import subprocess

    return subprocess.run(
        ["git", *args],
        cwd=config.FIXED_CASE_STUDIES.parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _file_entry(path: Path) -> dict:
    return {
        "path": str(path.relative_to(config.FIXED_CASE_STUDIES.parent)),
        "sha256": config.file_sha256(path),
        "bytes": int(path.stat().st_size),
    }


def frozen_inputs() -> dict:
    """Digest every frozen input the plan and the future run depend on."""
    root = config.FIXED_CASE_STUDIES.parent
    return {
        "design": {
            "path": "fixed_case_studies/covariance_comparison/DESIGN.md",
            "sha256": config.design_sha256(),
        },
        "stocks_config": {
            "path": "fixed_case_studies/stocks/config.py",
            "sha256": config.verify_frozen_registry(),
        },
        "confirmation_origins_csv": _file_entry(
            config.PROTOCOL_DIR / "CONFIRMATION_ORIGINS.csv"
        ),
        "confirmation_origins_sha256_file": _file_entry(
            config.PROTOCOL_DIR / "CONFIRMATION_ORIGINS.sha256"
        ),
        "confirmation_cells_csv": _file_entry(
            config.FIXED_CASE_STUDIES / "confirmation" / "cells.csv"
        ),
        "confirmation_manifest_json": _file_entry(
            config.FIXED_CASE_STUDIES / "confirmation" / "MANIFEST.json"
        ),
        "section11_manifest_json": _file_entry(
            config.SECTION11_DIR / "MANIFEST.json"
        ),
        "section11_index_csv": _file_entry(config.SECTION11_DIR / "index.csv"),
        "uv_lock": _file_entry(root / "uv.lock"),
    }


def diagnostics_summary() -> dict:
    """Recompute the committed source-gate outcome from diagnostics.csv.

    The plan states the measured ranges and the pass count rather than a
    hand-typed summary, so it cannot drift from the sealed diagnostics
    (critic S2).
    """
    import csv

    path = config.SECTION11_DIR / "diagnostics.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 24:
        raise ValueError(f"expected 24 source diagnostics rows, got {len(rows)}")
    r_hat = [float(row["max_r_hat"]) for row in rows]
    ess_bulk = [float(row["min_ess_bulk"]) for row in rows]
    ess_tail = [float(row["min_ess_tail"]) for row in rows]
    bfmi = [float(row["min_bfmi"]) for row in rows]
    tree = [int(row["n_max_tree_depth_hits"]) for row in rows]
    divergences = [int(row["n_divergences"]) for row in rows]
    passed = sum(
        1
        for row in rows
        if float(row["max_r_hat"]) < compare.SOURCE_USABILITY_THRESHOLDS["max_r_hat"]
        and float(row["min_ess_bulk"])
        > compare.SOURCE_USABILITY_THRESHOLDS["min_ess_bulk"]
        and float(row["min_ess_tail"])
        > compare.SOURCE_USABILITY_THRESHOLDS["min_ess_tail"]
        and float(row["min_bfmi"])
        > compare.SOURCE_USABILITY_THRESHOLDS["min_bfmi"]
        and int(row["n_divergences"])
        <= compare.SOURCE_USABILITY_THRESHOLDS["max_divergences"]
        and int(row["n_max_tree_depth_hits"])
        <= compare.SOURCE_USABILITY_THRESHOLDS["max_tree_depth_hits"]
    )
    return {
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


def build_plan() -> dict:
    """Enumerate the 48 cells and verify the frozen inputs they reuse."""
    cells = config.expected_cells()
    source_digests = config.source_cache_digests()
    joint_digests = config.joint_artifact_digests()
    section11_tags = {
        row["tag"] for row in config.section11_index()
    }
    marginal_tags = [cell["marginal_tag"] for cell in cells]
    if len(marginal_tags) != len(set(marginal_tags)):
        raise ValueError("marginal tags are not unique")
    collisions = sorted(set(marginal_tags) & section11_tags)
    if collisions:
        raise ValueError(
            f"marginal tags collide with sealed §11 tags: {collisions}"
        )
    if len(cells) != 48:
        raise ValueError(f"expected 48 marginal cells, enumerated {len(cells)}")

    for cell in cells:
        source = source_digests[cell["source_stem"]]
        joint = joint_digests[cell["joint_tag"]]
        cell["source_pkl_sha256"] = source["pkl_sha256"]
        cell["source_t_scale_sha256"] = source["t_scale_sha256"]
        cell["source_fit_info_sha256"] = source["fit_info_sha256"]
        cell["source_cache_bytes"] = source["bytes"]
        cell["joint_units_sha256"] = joint["units"]["sha256"]
        cell["joint_units_n_units"] = joint["units"]["n_units"]
        cell["joint_units_n_excluded"] = joint["units"]["n_excluded"]
        cell["joint_units_n_failures"] = joint["units"]["n_failures"]
        cell["joint_prior_sha256"] = joint["transferred_prior"]["sha256"]

    twins = {}
    for joint in config.JOINT_CONFIGS:
        twin = config.marginal_name(joint)
        comparator = stocks_config(joint)
        marginal = config.MARGINAL_CONFIGS[joint]
        twins[twin] = {
            "joint_config": joint,
            "confirmation_config_index": config.JOINT_CONFIG_INDEX[joint],
            "target_seed_rule": (
                "seed_for(origin_index, "
                f"{config.JOINT_CONFIG_INDEX[joint]})"
            ),
            "only_fields_changed": ["name", "description", "tune_method"],
            "joint_tune_method": comparator.tune_method,
            "marginal_tune_method": marginal.tune_method,
            "config_fields": _config_fields(marginal),
        }

    return {
        "schema": SCHEMA,
        "task_id": TASK_ID,
        "status": "planned_not_run",
        "design_sha256": config.design_sha256(),
        "protocol": "Vangja-project/REVIEW/PROTOCOL.md §8",
        "counts": {
            "origins": len(config.origins()),
            "joint_configs": len(config.JOINT_CONFIGS),
            "marginal_cells": len(cells),
        },
        "origins": config.origins(),
        "twins": twins,
        "endpoint": {
            "unit": "series x origin",
            "metric": "Relative MAE vs persistence (frozen definition)",
            "difference": compare.DIFF_COLUMN,
            "difference_definition": (
                "rel_mae(marginal) - rel_mae(joint); positive favours joint"
            ),
            "aggregate": "median over paired units (by twin, by origin, pooled)",
            "bootstrap": {
                "fn": "fixed_case_studies.common.two_way_block_bootstrap",
                "n_iter": compare.BOOTSTRAP_ITERATIONS,
                "seed": compare.BOOTSTRAP_SEED,
                "block_by": compare.BOOTSTRAP_BLOCK_BY,
                "resampling": (
                    "series and origin blocks resampled as SETS (isin), not "
                    "with multiplicity; with four half-year blocks only 15 "
                    "distinct non-empty block subsets exist, and 365-day "
                    "horizons still overlap across adjacent blocks"
                ),
                "inference": (
                    "descriptive interval only; prop_diff_lt_0 is a share, "
                    "never a p-value; no nominal significance claim"
                ),
            },
            "exclusions": (
                "units excluded in either arm (persistence denominator below "
                "REL_MAE_EPSILON) are dropped before pairing and counted"
            ),
        },
        "covariance_summary": {
            "source": (
                "one joint transferred_prior_<joint_tag>.json payload per "
                "origin (label prior_from_idata_mvn); the two finalists' joint "
                "matrices are identical at an origin, so using one per origin "
                "avoids double-counting the same posterior"
            ),
            "statistics": (
                "per-variable and joint off-diagonal |correlation| quantiles "
                "(q0/q25/q50/q75/q100, max, fraction >= 0.30) and a per-origin "
                "table, from compare.prior_correlation_quantiles and "
                "compare.per_origin_covariance"
            ),
            "source_usability_gate": {
                "thresholds": dict(compare.SOURCE_USABILITY_THRESHOLDS),
                "comparison": "strict: R-hat < 1.01, ESS-bulk/tail > 400, BFMI > 0.3, 0 divergences, 0 tree-depth hits",
                "source": "section11/diagnostics.csv (one row per origin)",
                "rule": (
                    "an origin contributes to the covariance leg only if its "
                    "source passes the gate; the covariance leg is usable when "
                    f">= {compare.MIN_SOURCES_USABLE_FRACTION:.0%} of the 24 "
                    "origins have a usable source"
                ),
                "committed_diagnostics": {
                    **diagnostics_summary(),
                    "note": (
                        "every recorded source fails the gate; covariance_usable "
                        "is therefore false and the classification is "
                        "no_empirical_claim before any marginal fit"
                    ),
                },
            },
            "meaningful_covariance_rule": {
                "expected_origins": len(config.origins()),
                "min_sources_usable_fraction": compare.MIN_SOURCES_USABLE_FRACTION,
                "min_meaningful_origin_fraction": compare.MIN_MEANINGFUL_ORIGIN_FRACTION,
                "max_abs_offdiag_at_least": compare.MEANINGFUL_MAX_ABS_OFFDIAG,
                "median_abs_offdiag_at_least": compare.MEANINGFUL_MEDIAN_ABS_OFFDIAG,
                "aggregation": (
                    "per origin (source usable AND rule holds); usable when "
                    f">= {compare.MIN_SOURCES_USABLE_FRACTION:.0%} of the 24 "
                    "origins have a usable source; established when "
                    f">= {compare.MIN_MEANINGFUL_ORIGIN_FRACTION:.0%} of the "
                    "24 origins satisfy the per-origin rule"
                ),
                "nature": (
                    "pre-declared descriptive rule, not a hypothesis test; "
                    "thresholds were fixed before any marginal fit and before "
                    "the correlation quantiles were computed for this design, "
                    "but the joint priors already existed and were computable "
                    "(post-hoc exposure recorded in DESIGN.md §6)"
                ),
            },
        },
        "classification": {
            "keys": list(compare.CLASSIFICATION_LABELS),
            "labels": compare.CLASSIFICATION_LABELS,
            "rule": (
                "comparison not performed, or <75% of the 24 sources usable -> "
                "no empirical covariance claim (recorded as 'attempted; no "
                "source meets the gate', not 'not performed'); usable and no "
                "meaningful covariance -> package capability only; usable and "
                "meaningful -> secondary (main is unreachable in this MAP-only "
                "design because calibration/robustness are untested and the "
                "individual-pooling twin has a prior-width confound)"
            ),
            "practical_gain_rule": (
                "both per-twin paired medians > 0; reported descriptively beside "
                "each arm's paired-subset median Relative MAE and the "
                "sign-disagreement flags; the twin-pooled median is descriptive "
                "only (it double-counts series x origin); it does not lift the "
                "outcome above secondary and is never attributed to covariance"
            ),
            "main_reachable": False,
        },
        "non_selection": (
            "This plan never selects or scores a configuration. The selected "
            "configuration stays seasonal_reg_on whatever the comparison "
            "shows; no twin is in stocks.CONFIGS, MAIN_MATRIX, TARGETED, "
            "run_pipeline.CONFIRMATION_CONFIGS or SELECTED_CONFIG."
        ),
        "non_claims": [
            "no calibration or posterior-predictive claim (every target fit is MAP)",
            "no covariance-preservation claim from point forecasts",
            "no nominal significance claim from the descriptive bootstrap",
            "no claim that the 24 reused NUTS source fits are well mixed; P0-15 owns that disclosure",
        ],
        "cells": cells,
    }


def stocks_config(joint: str):
    from fixed_case_studies.stocks import config as stocks

    return stocks.CONFIGS[joint]


def _config_fields(cfg) -> dict:
    import dataclasses

    return dataclasses.asdict(cfg)


def build_manifest(plan: dict) -> dict:
    return {
        "schema": SCHEMA,
        "task_id": TASK_ID,
        "status": "planned_not_run",
        "design_sha256": plan["design_sha256"],
        "code_head_sha": _git("rev-parse", "HEAD"),
        "base_sha": _git("merge-base", "HEAD", "vangja_loop_20261018"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "command": (
            "uv run python fixed_case_studies/covariance_comparison/run.py "
            "--plan --out <dir>"
        ),
        "generated_at": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "uv_lock_sha256": plan["inputs"]["uv_lock"]["sha256"]
            if "inputs" in plan
            else None,
        },
        "inputs": plan["inputs"],
        "counts": plan["counts"],
        "does_not": [
            "fit any model",
            "read data or fetch anything",
            "touch the network",
            "score or select a configuration",
        ],
        "planned_artifacts_per_cell": [
            "units_<marginal_tag>.csv",
            "manifest_<marginal_tag>.json (uncertainty block, marginal artifact)",
            "transferred_prior_<marginal_tag>.json (label parametric_mean_sd)",
            "source_posterior_<marginal_tag>.nc",
            "predictive_draws_<marginal_tag>.npz",
            "per_horizon_errors_<marginal_tag>.csv",
        ],
        "expected_output_counts": {
            "marginal_cells": plan["counts"]["marginal_cells"],
            "marginal_units_csv": plan["counts"]["marginal_cells"],
            "marginal_transferred_prior_json": plan["counts"]["marginal_cells"],
        },
    }


def write_plan(out_dir: Path) -> tuple[Path, Path]:
    """Write ``plan.json`` and ``plan_manifest.json``; nothing outside out_dir."""
    plan = build_plan()
    plan["inputs"] = frozen_inputs()
    manifest = build_manifest(plan)
    out_dir = Path(out_dir)
    plan_path = out_dir / "plan.json"
    manifest_path = out_dir / "plan_manifest.json"
    common.save_json(plan_path, plan)
    common.save_json(manifest_path, manifest)
    return plan_path, manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="enumerate the 48 marginal cells; no fit, no data, no network",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="directory for plan.json and plan_manifest.json",
    )
    args = parser.parse_args(argv)
    if not args.plan:
        parser.error(
            "only --plan is implemented (P0-17 is design only); the 48 "
            "marginal fits are the P1-3 experiment and need a queued "
            "experiment record with checkpoints"
        )
    plan_path, manifest_path = write_plan(args.out)
    plan = json.loads(plan_path.read_text())
    print(
        f"[covariance-comparison] planned {plan['counts']['marginal_cells']} "
        f"marginal cells over {plan['counts']['origins']} origins x "
        f"{plan['counts']['joint_configs']} twins; no fit performed"
    )
    print(f"[covariance-comparison] design sha256 {plan['design_sha256']}")
    print(f"[covariance-comparison] plan        {plan_path}")
    print(f"[covariance-comparison] manifest    {manifest_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
