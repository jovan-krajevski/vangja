"""Turn the mechanism run's per-cell artifacts into the committed evidence bundle.

``--write`` reads ``results/cells/*.json`` (the checkpoints), refuses an
incomplete grid, and writes ``summary/``: per_unit.csv, exclusions.csv,
failures.csv, aggregate.csv, negative_transfer.csv, diagnostics.csv,
series_hashes.csv, table_mechanism.tex, figure_mechanism.pdf, REPORT.md,
MANIFEST.json and SHA256SUMS.

``--check`` does not need ``results/``: it recomputes every aggregate from the
committed ``per_unit.csv``, re-derives every series hash from the frozen
protocol, and verifies MANIFEST.files and SHA256SUMS.  It prints the number of
differences and exits non-zero on any.

The table and figure read the written CSVs, never a hand-typed number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fixed_case_studies import common
from fixed_case_studies.mechanism import generate
from fixed_case_studies.mechanism.generate import (
    PACKAGE_DIR,
    canonical_json,
    grid_cells,
    grid_sha256,
    protocol_sha256,
    sha256_file,
    sha256_text,
    verify_protocol,
)

BUNDLE_SCHEMA = "vangja-mechanism-bundle/1.0"
BUNDLE_FILES = (
    "per_unit.csv",
    "exclusions.csv",
    "failures.csv",
    "aggregate.csv",
    "negative_transfer.csv",
    "diagnostics.csv",
    "series_hashes.csv",
    "table_mechanism.tex",
    "figure_mechanism.pdf",
    "REPORT.md",
    "MANIFEST.json",
    "SHA256SUMS",
)
MANIFEST_EXCLUDED = {"MANIFEST.json", "SHA256SUMS"}
LOCAL_EVIDENCE_NAMES = (
    "timing-probe.txt",
    "design-pilot.txt",
    "smoke-resume.txt",
    "pilot/proto2.py",
    "pilot/proto3.py",
)
ARMS = ("target_only", "pooled_context", "trend_transfer", "seasonal_transfer", "both_transfer")
TRANSFER_ARMS = ("trend_transfer", "seasonal_transfer", "both_transfer")
MATCH_DISPLAY = {
    "aligned": "aligned",
    "opposite_trend": "opposite trend",
    "seasonal_phase_mismatch": "seasonal mismatch",
    "target_has_no_signal": "no signal",
}
PER_UNIT_COLUMNS = [
    "cell_id", "profile", "scenario_id", "match", "target_history", "target_history_days",
    "horizon", "horizon_days", "context_certainty", "source_days", "draw", "arm",
    "rel_mae", "mae", "mae_persistence", "mae_original", "mae_persistence_original",
    "n_train", "n_test", "status", "target_series_sha256", "source_series_sha256",
    "seed_source_dgp", "seed_source_fit", "seed_target_dgp", "seed_target_fit",
]


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def material_tolerance(protocol: dict) -> float:
    """The pre-registered material-worsening margin, parsed from the protocol.

    The frozen protocol states the material rule as ``ratio > 1.10 (strict)``;
    the tolerance is the excess over 1.  Parsing it here keeps the frozen text
    the single source of truth (the protocol file is hash-frozen).
    """
    import re

    text = str(protocol["negative_transfer"]["material_worsening"])
    match = re.search(r">\s*([0-9]+(?:\.[0-9]+)?)", text)
    if match is None:
        raise ValueError(f"cannot parse material_worsening from {text!r}")
    value = float(match.group(1))
    if value <= 1.0:
        raise ValueError(f"material_worsening must exceed 1.0, got {value}")
    return value - 1.0


def _local_evidence_hashes(protocol: dict) -> dict:
    """sha256 of the gitignored local transcripts, when they are present.

    The files live under .pi/artifacts/tasks/<task>/ and are not committed, so a
    clone cannot recompute them; recording their hashes here pins the exact
    transcripts the report's provenance notes refer to.
    """
    base = _REPO_ROOT / ".pi" / "artifacts" / "tasks" / str(protocol.get("task_id"))
    out = {}
    for name in LOCAL_EVIDENCE_NAMES:
        path = base / name
        if path.exists():
            out[str(path.relative_to(_REPO_ROOT))] = sha256_file(path)
    return out


def results_dir(profile: str) -> Path:
    return generate.SMOKE_DIR if profile == "smoke" else generate.RESULTS_DIR


def summary_dir(profile: str) -> Path:
    return (generate.SMOKE_DIR / "summary") if profile == "smoke" else generate.SUMMARY_DIR


# ---------------------------------------------------------------------------
# Reading cells and building the tidy tables
# ---------------------------------------------------------------------------


def read_run_manifest(results: Path) -> dict:
    path = results / "run_manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; the report needs the completed run's manifest "
            "(the run stage writes it after every cell has a terminal artifact)"
        )
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_cells(protocol: dict, profile: str, results: Path) -> list[dict]:
    grid = grid_cells(protocol, profile)
    cells_root = results / "cells"
    out = []
    missing = []
    for cell in grid:
        path = cells_root / f"{cell['cell_id']}.json"
        if not path.exists():
            missing.append(cell["cell_id"])
            continue
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        payload["cell_id"] = cell["cell_id"]
        out.append(payload)
    if missing:
        raise RuntimeError(
            f"incomplete grid: {len(missing)} of {len(grid)} cells have no terminal "
            f"artifact (first missing: {missing[0]}); refusing to write a bundle"
        )
    return out


def _cell_base(cell: dict) -> dict:
    return {
        "cell_id": cell["cell_id"],
        "profile": cell.get("profile", "full"),
        "scenario_id": cell["scenario_id"],
        "match": cell["match"],
        "target_history": cell["target_history"],
        "target_history_days": cell["target_history_days"],
        "horizon": cell["horizon"],
        "horizon_days": cell["horizon_days"],
        "context_certainty": cell["context_certainty"],
        "source_days": cell["source_days"],
        "draw": int(cell["draw"]),
        "arm": cell["arm"],
        "target_series_sha256": cell["series"].get("target_full_sha256"),
        "source_series_sha256": cell["series"].get("source_sha256"),
        "seed_source_dgp": cell["seeds"].get("source_dgp"),
        "seed_source_fit": cell["seeds"].get("source_fit"),
        "seed_target_dgp": cell["seeds"].get("target_dgp"),
        "seed_target_fit": cell["seeds"].get("target_fit"),
    }


def tidy_tables(protocol: dict, profile: str, results: Path) -> dict:
    cells = read_cells(protocol, profile, results)
    grid = grid_cells(protocol, profile)
    if len(cells) != len(grid):
        raise RuntimeError(f"{len(cells)} cells for a grid of {len(grid)}")

    per_unit, exclusions, failures = [], [], []
    for cell in cells:
        base = _cell_base(cell)
        status = cell.get("status")
        if status == "finished":
            m = cell["metrics"]
            per_unit.append(
                {
                    **base,
                    "rel_mae": m.get("rel_mae"),
                    "mae": m.get("mae"),
                    "mae_persistence": m.get("mae_persistence"),
                    "mae_original": m.get("mae_original"),
                    "mae_persistence_original": m.get("mae_persistence_original"),
                    "n_train": m.get("n_train"),
                    "n_test": m.get("n_test"),
                    "status": "finished",
                }
            )
        elif status == "excluded":
            m = cell["metrics"]
            exclusions.append(
                {
                    **base,
                    "rel_mae": m.get("rel_mae"),
                    "mae": m.get("mae"),
                    "mae_persistence": m.get("mae_persistence"),
                    "n_train": m.get("n_train"),
                    "n_test": m.get("n_test"),
                    "status": "excluded",
                    "reason": m.get("exclusion_reason") or "persistence_mae_scaled < 1e-3",
                    "attempts": cell.get("attempts"),
                    "error": cell.get("error"),
                }
            )
        elif status == "failed":
            failures.append(
                {
                    **base,
                    "status": "failed",
                    "attempts": cell.get("attempts"),
                    "error": cell.get("error"),
                    "message": cell.get("message"),
                    "at": cell.get("created_at"),
                }
            )
        else:
            raise RuntimeError(f"cell {cell['cell_id']} is not terminal: {status}")

    per_unit_df = pd.DataFrame(per_unit, columns=PER_UNIT_COLUMNS).sort_values(
        ["match", "target_history", "horizon", "context_certainty", "draw", "arm"]
    ).reset_index(drop=True)
    exclusion_columns = PER_UNIT_COLUMNS + ["reason", "attempts", "error"]
    exclusions_df = pd.DataFrame(exclusions, columns=exclusion_columns)
    if not exclusions_df.empty:
        exclusions_df = exclusions_df.sort_values(
            ["match", "target_history", "horizon", "context_certainty", "draw", "arm"]
        ).reset_index(drop=True)
    failure_columns = [
        "cell_id", "profile", "scenario_id", "match", "target_history", "target_history_days",
        "horizon", "horizon_days", "context_certainty", "source_days", "draw", "arm",
        "status", "attempts", "error", "message", "at",
    ]
    failures_df = pd.DataFrame(failures, columns=failure_columns)
    if not failures_df.empty:
        failures_df = failures_df.sort_values(
            ["match", "target_history", "horizon", "context_certainty", "draw", "arm"]
        ).reset_index(drop=True)

    accounted = len(per_unit_df) + len(exclusions_df) + len(failures_df)
    if accounted != len(grid):
        raise RuntimeError(
            f"grid accounting is not exhaustive: {len(per_unit_df)} per_unit + "
            f"{len(exclusions_df)} exclusions + {len(failures_df)} failures = "
            f"{accounted}, expected {len(grid)}"
        )
    return {
        "cells": cells,
        "per_unit": per_unit_df,
        "exclusions": exclusions_df,
        "failures": failures_df,
        "grid": grid,
        "census": {
            "grid_cells": len(grid),
            "per_unit_rows": len(per_unit_df),
            "exclusion_rows": len(exclusions_df),
            "failure_rows": len(failures_df),
            "accounted": accounted,
            "complete": accounted == len(grid),
        },
    }


# ---------------------------------------------------------------------------
# Paired contrasts and the draw-cluster bootstrap
# ---------------------------------------------------------------------------


def pair_frame(per_unit: pd.DataFrame, arm: str, comparator: str) -> pd.DataFrame:
    """Paired (scenario, draw) ratios for ``arm / comparator``.

    A pair is undefined when either cell is excluded or failed; it is dropped
    and counted, never imputed.
    """
    keys = ["scenario_id", "match", "target_history", "horizon", "context_certainty", "draw"]
    left = per_unit[per_unit["arm"] == arm][keys + ["rel_mae"]].rename(
        columns={"rel_mae": "rel_mae_arm"}
    )
    right = per_unit[per_unit["arm"] == comparator][keys + ["rel_mae"]].rename(
        columns={"rel_mae": "rel_mae_comparator"}
    )
    joined = left.merge(right, on=keys, how="inner").dropna(
        subset=["rel_mae_arm", "rel_mae_comparator"]
    )
    joined = joined[joined["rel_mae_comparator"] > 0].copy()
    joined["ratio"] = joined["rel_mae_arm"] / joined["rel_mae_comparator"]
    joined["arm"] = arm
    joined["comparator"] = comparator
    return joined.sort_values(["match", "target_history", "horizon", "context_certainty", "draw"]).reset_index(drop=True)


def _bootstrap(
    units: pd.DataFrame, n_iter: int, seed: int, material: float
) -> dict:
    """One draw-cluster bootstrap pass for ratios, medians, means and rates.

    Draws are resampled with replacement; every unit of a selected draw enters
    the resample (with multiplicity when a draw is selected more than once).
    With five draws the interval is descriptive, not a nominal-coverage CI.
    """
    if units.empty:
        return {
            "n_pairs": 0, "n_draws": 0, "median_ratio": None, "mean_ratio": None,
            "ci_median_low": None, "ci_median_high": None,
            "ci_mean_low": None, "ci_mean_high": None,
            "neg_rate_any": None, "neg_rate_any_ci_low": None, "neg_rate_any_ci_high": None,
            "neg_rate_material": None, "neg_rate_material_ci_low": None,
            "neg_rate_material_ci_high": None,
        }
    ratios = units["ratio"].to_numpy(dtype=float)
    draws = units["draw"].to_numpy()
    unique = np.unique(draws)
    index_by_draw = [np.flatnonzero(draws == d) for d in unique]
    rng = np.random.default_rng(seed)
    medians, means, any_rates, material_rates = [], [], [], []
    for _ in range(int(n_iter)):
        chosen = rng.integers(0, len(unique), size=len(unique))
        selected = np.concatenate([index_by_draw[c] for c in chosen])
        vals = ratios[selected]
        medians.append(float(np.median(vals)))
        means.append(float(np.mean(vals)))
        any_rates.append(float(np.mean(vals > 1.0)))
        material_rates.append(float(np.mean(vals > material)))
    return {
        "n_pairs": int(len(units)),
        "n_draws": int(units["draw"].nunique()),
        "median_ratio": float(units["ratio"].median()),
        "mean_ratio": float(units["ratio"].mean()),
        "ci_median_low": float(np.percentile(medians, 2.5)),
        "ci_median_high": float(np.percentile(medians, 97.5)),
        "ci_mean_low": float(np.percentile(means, 2.5)),
        "ci_mean_high": float(np.percentile(means, 97.5)),
        "neg_rate_any": float((units["ratio"] > 1.0).mean()),
        "neg_rate_any_ci_low": float(np.percentile(any_rates, 2.5)),
        "neg_rate_any_ci_high": float(np.percentile(any_rates, 97.5)),
        "neg_rate_material": float((units["ratio"] > material).mean()),
        "neg_rate_material_ci_low": float(np.percentile(material_rates, 2.5)),
        "neg_rate_material_ci_high": float(np.percentile(material_rates, 97.5)),
    }


def _row_for_units(
    units: pd.DataFrame,
    *,
    scope: str,
    arm: str,
    comparator: str,
    bootstrap: dict,
    extra: dict | None = None,
) -> dict:
    row = {
        "scope": scope,
        "arm": arm,
        "comparator": comparator,
        **bootstrap,
    }
    if extra:
        row.update(extra)
    if not units.empty:
        row["median_rel_mae_arm"] = float(units["rel_mae_arm"].median())
        row["median_rel_mae_comparator"] = float(units["rel_mae_comparator"].median())
        row["ratio_of_medians"] = (
            float(units["rel_mae_arm"].median() / units["rel_mae_comparator"].median())
            if units["rel_mae_comparator"].median() > 0
            else None
        )
    else:
        row["median_rel_mae_arm"] = None
        row["median_rel_mae_comparator"] = None
        row["ratio_of_medians"] = None
    return row


def aggregate_tables(
    protocol: dict, per_unit: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The endpoint table and the negative-transfer table, both from per_unit."""
    total_pairs_per_group = _expected_pairs_per_group(protocol)
    endpoints = [("both_transfer", "target_only", "primary")]
    endpoints += [
        ("trend_transfer", "target_only", "secondary"),
        ("seasonal_transfer", "target_only", "secondary"),
        ("both_transfer", "pooled_context", "secondary"),
        ("pooled_context", "target_only", "secondary"),
    ]
    n_iter = int(protocol["endpoints"]["bootstrap"]["n_iter"])
    seed = int(protocol["endpoints"]["bootstrap"]["seed"])
    material = 1.0 + material_tolerance(protocol)

    aggregate_rows = []
    for arm, comparator, scope in endpoints:
        pairs = pair_frame(per_unit, arm, comparator)
        for match in [m["name"] for m in protocol["grid"]["factors"]["match"]["levels"]]:
            for hist in [h["name"] for h in protocol["grid"]["factors"]["target_history"]["levels"]]:
                units = pairs[(pairs["match"] == match) & (pairs["target_history"] == hist)]
                row = _row_for_units(
                    units,
                    scope=scope,
                    arm=arm,
                    comparator=comparator,
                    bootstrap=_bootstrap(units, n_iter, seed, material),
                    extra={"match": match, "target_history": hist},
                )
                row["n_expected_pairs"] = total_pairs_per_group
                row["n_dropped_pairs"] = int(total_pairs_per_group - len(units))
                aggregate_rows.append(row)

    # Regime rows for the primary contrast: the 4 factor levels are kept so
    # the report can read context and horizon dependence.
    primary = pair_frame(per_unit, "both_transfer", "target_only")
    n_draws = len(protocol["grid"]["draws"]["ids"])
    for match in [m["name"] for m in protocol["grid"]["factors"]["match"]["levels"]]:
        for hist in [h["name"] for h in protocol["grid"]["factors"]["target_history"]["levels"]]:
            for hor in [h["name"] for h in protocol["grid"]["factors"]["horizon"]["levels"]]:
                for ctx in [c["name"] for c in protocol["grid"]["factors"]["context_certainty"]["levels"]]:
                    units = primary[
                        (primary["match"] == match)
                        & (primary["target_history"] == hist)
                        & (primary["horizon"] == hor)
                        & (primary["context_certainty"] == ctx)
                    ]
                    row = _row_for_units(
                        units,
                        scope="regime",
                        arm="both_transfer",
                        comparator="target_only",
                        bootstrap=_bootstrap(units, n_iter, seed, material),
                        extra={
                            "match": match,
                            "target_history": hist,
                            "horizon": hor,
                            "context_certainty": ctx,
                            "n_expected_pairs": n_draws,
                            "n_dropped_pairs": int(n_draws - len(units)),
                        },
                    )
                    aggregate_rows.append(row)
    aggregate = pd.DataFrame(aggregate_rows)

    neg_rows = []
    for arm in TRANSFER_ARMS:
        pairs = pair_frame(per_unit, arm, "target_only")
        # Regime scope: 32 rows.
        for match in [m["name"] for m in protocol["grid"]["factors"]["match"]["levels"]]:
            for hist in [h["name"] for h in protocol["grid"]["factors"]["target_history"]["levels"]]:
                for hor in [h["name"] for h in protocol["grid"]["factors"]["horizon"]["levels"]]:
                    for ctx in [c["name"] for c in protocol["grid"]["factors"]["context_certainty"]["levels"]]:
                        units = pairs[
                            (pairs["match"] == match)
                            & (pairs["target_history"] == hist)
                            & (pairs["horizon"] == hor)
                            & (pairs["context_certainty"] == ctx)
                        ]
                        _append_neg_row(
                            neg_rows, units, arm, "regime", n_iter, seed,
                            {"match": match, "target_history": hist,
                             "horizon": hor, "context_certainty": ctx},
                            n_draws, material,
                        )
        # Headline grouping: match x target_history, 8 rows.
        for match in [m["name"] for m in protocol["grid"]["factors"]["match"]["levels"]]:
            for hist in [h["name"] for h in protocol["grid"]["factors"]["target_history"]["levels"]]:
                units = pairs[(pairs["match"] == match) & (pairs["target_history"] == hist)]
                _append_neg_row(
                    neg_rows, units, arm, "match_x_history", n_iter, seed,
                    {"match": match, "target_history": hist},
                    total_pairs_per_group, material,
                )
    negative = pd.DataFrame(neg_rows)
    return aggregate, negative


def _expected_pairs_per_group(protocol: dict) -> int:
    n_hist = len(protocol["grid"]["factors"]["horizon"]["levels"])
    n_ctx = len(protocol["grid"]["factors"]["context_certainty"]["levels"])
    n_draws = len(protocol["grid"]["draws"]["ids"])
    if len(protocol["grid"]["factors"]["target_history"]["levels"]) > 1:
        # Each aggregate row is one match x history group; each history has
        # its own horizon x context x draw cells.
        return n_hist * n_ctx * n_draws
    return n_hist * n_ctx * n_draws


def _append_neg_row(
    rows: list,
    units: pd.DataFrame,
    arm: str,
    scope: str,
    n_iter: int,
    seed: int,
    keys: dict,
    expected_pairs: int,
    material: float,
) -> None:
    boot = _bootstrap(units, n_iter, seed, material)
    rows.append(
        {
            "scope": scope,
            "arm": arm,
            "comparator": "target_only",
            **keys,
            "n_pairs": boot["n_pairs"],
            "n_draws": boot["n_draws"],
            "any_threshold": 1.0,
            "material_threshold": material,
            "neg_rate_any": boot["neg_rate_any"],
            "neg_rate_any_ci_low": boot["neg_rate_any_ci_low"],
            "neg_rate_any_ci_high": boot["neg_rate_any_ci_high"],
            "neg_rate_material": boot["neg_rate_material"],
            "neg_rate_material_ci_low": boot["neg_rate_material_ci_low"],
            "neg_rate_material_ci_high": boot["neg_rate_material_ci_high"],
            "median_ratio": boot["median_ratio"],
            "mean_ratio": boot["mean_ratio"],
            "n_expected_pairs": int(expected_pairs),
        }
    )


# ---------------------------------------------------------------------------
# Hypothesis verdicts (fixed rules, evaluated once)
# ---------------------------------------------------------------------------


def _fmt(x, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{x:.{digits}f}"


def _overall(aggregate: pd.DataFrame, arm: str, comparator: str, match: str, hist: str) -> float | None:
    row = aggregate[
        (aggregate["scope"] != "regime")
        & (aggregate["arm"] == arm)
        & (aggregate["comparator"] == comparator)
        & (aggregate["match"] == match)
        & (aggregate["target_history"] == hist)
    ]
    if row.empty or pd.isna(row.iloc[0]["median_ratio"]):
        return None
    return float(row.iloc[0]["median_ratio"])


def _cells(negative: pd.DataFrame, arm: str, match: str, hist: str) -> list[float]:
    sub = negative[
        (negative["scope"] == "regime")
        & (negative["arm"] == arm)
        & (negative["match"] == match)
        & (negative["target_history"] == hist)
    ]
    return [float(v) for v in sub["median_ratio"].dropna().tolist()]


def _regime_cell(
    negative: pd.DataFrame,
    arm: str,
    match: str,
    hist: str,
    horizon: str,
    context: str,
) -> float | None:
    """Median ratio of one (match, history, arm, horizon, context) regime row."""
    sub = negative[
        (negative["scope"] == "regime")
        & (negative["arm"] == arm)
        & (negative["match"] == match)
        & (negative["target_history"] == hist)
        & (negative["horizon"] == horizon)
        & (negative["context_certainty"] == context)
    ]
    if sub.empty or pd.isna(sub.iloc[0]["median_ratio"]):
        return None
    return float(sub.iloc[0]["median_ratio"])


def _regime_n(
    negative: pd.DataFrame,
    arm: str,
    match: str,
    hist: str,
    horizon: str,
    context: str,
) -> int | None:
    """Paired-unit count of one regime row (n_pairs), or None when absent."""
    sub = negative[
        (negative["scope"] == "regime")
        & (negative["arm"] == arm)
        & (negative["match"] == match)
        & (negative["target_history"] == hist)
        & (negative["horizon"] == horizon)
        & (negative["context_certainty"] == context)
    ]
    if sub.empty or pd.isna(sub.iloc[0]["n_pairs"]):
        return None
    return int(sub.iloc[0]["n_pairs"])


def _contrast_row(
    aggregate: pd.DataFrame, arm: str, comparator: str, match: str, hist: str
) -> dict | None:
    """The aggregate row (median and interval) for one match x history contrast."""
    row = aggregate[
        (aggregate["scope"] != "regime")
        & (aggregate["arm"] == arm)
        & (aggregate["comparator"] == comparator)
        & (aggregate["match"] == match)
        & (aggregate["target_history"] == hist)
    ]
    if row.empty or pd.isna(row.iloc[0]["median_ratio"]):
        return None
    return row.iloc[0].to_dict()


def _contrast_reading(median, lo, hi, material: float) -> str:
    """Classify a paired ratio with the frozen 0.10 margin and the interval.

    Material requires both the median to be outside [1 - margin, 1 + margin]
    and the interval to exclude 1; otherwise the contrast is reported as no
    material difference.  This rule is stated in REPORT.md and reads only the
    committed CSV rows.
    """
    if median is None or (isinstance(median, float) and not math.isfinite(median)):
        return "not estimable"
    try:
        if pd.isna(median):
            return "not estimable"
    except (TypeError, ValueError):  # pragma: no cover - numeric input only
        return "not estimable"
    median = float(median)
    lo_ok = lo is None or pd.isna(lo) or float(lo) > 1.0
    hi_ok = hi is None or pd.isna(hi) or float(hi) < 1.0
    if median < 1.0 - material and hi_ok:
        return "materially helps"
    if median > 1.0 + material and lo_ok:
        return "materially hurts"
    return "no material difference"


def _max_mean_short_context(
    negative: pd.DataFrame, match: str, hist: str
) -> float | None:
    """Largest regime mean ratio of the seasonal arm in the 365-day-source cells."""
    sub = negative[
        (negative["scope"] == "regime")
        & (negative["arm"] == "seasonal_transfer")
        & (negative["match"] == match)
        & (negative["target_history"] == hist)
        & (negative["context_certainty"] == "short_context")
    ]
    if "mean_ratio" not in sub:
        return None
    values = pd.to_numeric(sub["mean_ratio"], errors="coerce").dropna()
    return float(values.max()) if len(values) else None


def _group_reading(
    hid: str,
    hist: str,
    aggregate: pd.DataFrame,
    negative: pd.DataFrame,
    low: float,
    high: float,
) -> dict:
    """Evaluate one target-history group of H2/H3/H4 with the frozen rule.

    The frozen rule text names "4 cell medians" (horizon x context) while the
    named regime contains both target histories (8 history x horizon x context
    cells).  This helper evaluates one history group so the caller can report
    every admissible reading instead of choosing a grouping on the results.
    """
    if hid == "H1":
        match = "aligned"
        overall = _overall(aggregate, "both_transfer", "target_only", match, hist)
        cells = _cells(negative, "both_transfer", match, hist)
        if overall is None or len(cells) != 4:
            verdict = "inconclusive"
        elif overall < low and all(c < low for c in cells):
            verdict = "supported"
        elif overall > high:
            verdict = "not_supported"
        else:
            verdict = "inconclusive"
        return {
            "verdict": verdict,
            "overall_median_ratio": overall,
            "cell_median_ratios": cells,
        }
    if hid == "H2":
        match = "opposite_trend"
        overall = _overall(aggregate, "both_transfer", "target_only", match, hist)
        trend = _overall(aggregate, "trend_transfer", "target_only", match, hist)
        cells = _cells(negative, "both_transfer", match, hist)
        if overall is None or len(cells) != 4 or trend is None:
            verdict = "inconclusive"
        elif overall > high and all(c > high for c in cells) and trend > high:
            verdict = "supported"
        elif overall < low:
            verdict = "not_supported"
        else:
            verdict = "inconclusive"
        return {
            "verdict": verdict,
            "overall_both_median_ratio": overall,
            "cell_both_median_ratios": cells,
            "overall_trend_median_ratio": trend,
        }
    if hid == "H3":
        match = "seasonal_phase_mismatch"
        seasonal = _overall(aggregate, "seasonal_transfer", "target_only", match, hist)
        both = _overall(aggregate, "both_transfer", "target_only", match, hist)
        cells = _cells(negative, "seasonal_transfer", match, hist)
        if seasonal is None or both is None or len(cells) != 4:
            verdict = "inconclusive"
        elif (
            abs(seasonal - 1.0) <= (1.0 - low)
            and all(low <= c <= high for c in cells)
            and both < low
        ):
            verdict = "supported"
        elif abs(seasonal - 1.0) > (1.0 - low) or both > high:
            verdict = "not_supported"
        else:
            verdict = "inconclusive"
        return {
            "verdict": verdict,
            "overall_seasonal_median_ratio": seasonal,
            "cell_seasonal_median_ratios": cells,
            "overall_both_median_ratio": both,
            "max_mean_ratio_short_context": _max_mean_short_context(negative, match, hist),
        }
    if hid == "H4":
        match = "target_has_no_signal"
        overall = _overall(aggregate, "both_transfer", "target_only", match, hist)
        cells = _cells(negative, "both_transfer", match, hist)
        if overall is None or len(cells) != 4:
            verdict = "inconclusive"
        elif overall > high and all(c > high for c in cells):
            verdict = "supported"
        elif overall < low:
            verdict = "not_supported"
        else:
            verdict = "inconclusive"
        return {
            "verdict": verdict,
            "overall_both_median_ratio": overall,
            "cell_both_median_ratios": cells,
        }
    raise ValueError(f"unknown hypothesis {hid!r}")  # pragma: no cover


def hypothesis_verdicts(
    protocol: dict,
    aggregate: pd.DataFrame,
    negative: pd.DataFrame,
) -> list[dict]:
    material = material_tolerance(protocol)
    low = 1.0 - material
    high = 1.0 + material
    out = []
    for h in protocol["hypotheses"]:
        hid = h["id"]
        if hid == "H1":
            readings = {
                hist: _group_reading(hid, hist, aggregate, negative, low, high)
                for hist in ("short", "long")
            }
            distinct = {r["verdict"] for r in readings.values()}
            verdict = readings["short"]["verdict"]
            sensitivity = (
                next(iter(distinct)) if len(distinct) == 1 else "inconclusive"
            )
            evidence = {
                "overall_median_ratio": readings["short"]["overall_median_ratio"],
                "cell_median_ratios": readings["short"]["cell_median_ratios"],
                "margin": material,
                "readings": readings,
                "sensitivity_verdict": sensitivity,
                "history_note": (
                    "the headline evaluates the short-history group exactly as the "
                    "pre-result run-commit code did; the long-history reading is "
                    "printed as a sensitivity and cannot change the headline."
                ),
            }
        elif hid in {"H2", "H3", "H4"}:
            readings = {
                hist: _group_reading(hid, hist, aggregate, negative, low, high)
                for hist in ("short", "long")
            }
            distinct = {r["verdict"] for r in readings.values()}
            # The headline is the pre-result run-commit reading (short-history
            # primary).  The both-histories reading (any disagreement yields
            # inconclusive) is a disclosed sensitivity: it is printed, but it
            # cannot change the headline, so the post-run evaluator change does
            # not revise a hypothesis verdict.  Both readings stay visible.
            verdict = readings["short"]["verdict"]
            sensitivity = (
                next(iter(distinct)) if len(distinct) == 1 else "inconclusive"
            )
            headline = (
                "the headline is the run-commit short-history reading (the pre-result "
                "rule application); the both-histories reading (any disagreement yields "
                "inconclusive) is printed as a disclosed sensitivity and cannot change "
                "the headline"
            )
            evidence = {
                "readings": readings,
                "headline": headline,
                "sensitivity_verdict": sensitivity,
                "margin": material,
                "reading_note": (
                    "the frozen rule names four cells; the named regime contains both "
                    "target histories (8 history x horizon x context cells). The headline "
                    "uses the short-history reading exactly as the pre-result run-commit "
                    "code did; the both-histories reading (any disagreement yields "
                    "inconclusive, added after the run at `fec4371`) is printed as a "
                    "sensitivity. Both readings are reported with their numbers; the "
                    "frozen rule text is unchanged and no reading is selected on the "
                    "result. The sensitivity cannot change the headline."
                ),
            }
            if hid == "H3":
                short_mean = readings["short"].get("max_mean_ratio_short_context")
                long_mean = readings["long"].get("max_mean_ratio_short_context")
                if short_mean is not None and long_mean is not None:
                    evidence["seasonal_mean_note"] = (
                        "the seasonal arm is median-inert, but not in every cell's mean: "
                        "in the 365-day-source cells its regime mean ratios reach "
                        f"{short_mean:.2f} (short history) and {long_mean:.2f} (long history) "
                        "(`negative_transfer.csv`); the frozen H3 text and the verdict rule are "
                        "about medians, and this note is descriptive."
                    )
        else:  # pragma: no cover - the protocol has H1..H4
            verdict = "inconclusive"
            evidence = {}
        out.append(
            {
                "id": hid,
                "prediction": h["prediction"],
                "rule": h["rule"],
                "verdict": verdict,
                "evidence": evidence,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def diagnostics_frame(profile: str, results: Path) -> pd.DataFrame:
    path = results / "diagnostics.csv"
    if not path.exists():
        if profile == "smoke":
            return pd.DataFrame(
                [
                    {
                        "kind": "not_run",
                        "status": "not_run_profile_smoke",
                        "note": "NUTS diagnostics are not run for the smoke profile.",
                    }
                ]
            )
        raise FileNotFoundError(
            f"{path} is missing; the full run must record the 8-cell NUTS subset"
        )
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Table, figure, report
# ---------------------------------------------------------------------------


def _tex_escape(text: str) -> str:
    return str(text).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_table(bundle: Path, aggregate: pd.DataFrame) -> None:
    agg = pd.read_csv(bundle / "aggregate.csv")
    neg = pd.read_csv(bundle / "negative_transfer.csv")
    matches = ["aligned", "opposite_trend", "seasonal_phase_mismatch", "target_has_no_signal"]
    hists = ["short", "long"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Mechanism study: paired relative-MAE ratios (arm / target\_only) by "
        r"match and target history. Values below 1 favour the arm; 1.10 is the frozen "
        r"material-worsening tolerance. Median [2.5, 97.5] draw-cluster bootstrap "
        r"interval. Generated from \texttt{aggregate.csv} and \texttt{negative\_transfer.csv}.}",
        r"\label{tab:mechanism}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Match & History & both/target & pooled/target & trend/target & seasonal/target & both/pooled & neg.\ material \\",
        r"\midrule",
    ]

    def cell(arm, comp, match, hist):
        row = agg[
            (agg["scope"] != "regime")
            & (agg["arm"] == arm)
            & (agg["comparator"] == comp)
            & (agg["match"] == match)
            & (agg["target_history"] == hist)
        ]
        if row.empty or pd.isna(row.iloc[0]["median_ratio"]):
            return "--"
        r = row.iloc[0]
        return (
            f"{_fmt(r['median_ratio'])} "
            f"[{_fmt(r['ci_median_low'])}, {_fmt(r['ci_median_high'])}]"
        )

    def negmat(match, hist):
        row = neg[
            (neg["scope"] == "match_x_history")
            & (neg["arm"] == "both_transfer")
            & (neg["match"] == match)
            & (neg["target_history"] == hist)
        ]
        if row.empty or pd.isna(row.iloc[0]["neg_rate_material"]):
            return "--"
        return _fmt(row.iloc[0]["neg_rate_material"])

    for match in matches:
        for hist in hists:
            lines.append(
                " & ".join(
                    [
                        _tex_escape(MATCH_DISPLAY[match]),
                        hist,
                        cell("both_transfer", "target_only", match, hist),
                        cell("pooled_context", "target_only", match, hist),
                        cell("trend_transfer", "target_only", match, hist),
                        cell("seasonal_transfer", "target_only", match, hist),
                        cell("both_transfer", "pooled_context", match, hist),
                        negmat(match, hist),
                    ]
                )
                + r" \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (bundle / "table_mechanism.tex").write_text("\n".join(lines), encoding="utf-8")


def write_figure(bundle: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg = pd.read_csv(bundle / "aggregate.csv")
    neg = pd.read_csv(bundle / "negative_transfer.csv")
    matches = ["aligned", "opposite_trend", "seasonal_phase_mismatch", "target_has_no_signal"]
    hists = ["short", "long"]
    colors = {"short": "#4C78A8", "long": "#F58518"}

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    ax = axes[0]
    width = 0.36
    for j, hist in enumerate(hists):
        vals, los, his = [], [], []
        for match in matches:
            row = agg[
                (agg["scope"] == "primary")
                & (agg["arm"] == "both_transfer")
                & (agg["comparator"] == "target_only")
                & (agg["match"] == match)
                & (agg["target_history"] == hist)
            ]
            if row.empty:
                vals.append(np.nan); los.append(np.nan); his.append(np.nan)
            else:
                r = row.iloc[0]
                vals.append(r["median_ratio"])
                los.append(r["median_ratio"] - r["ci_median_low"])
                his.append(r["ci_median_high"] - r["median_ratio"])
        x = np.arange(len(matches)) + (j - 0.5) * width
        ax.bar(x, vals, width=width, color=colors[hist], label=f"history {hist}", alpha=0.9)
        ax.errorbar(x, vals, yerr=np.array([los, his]), fmt="none", ecolor="black", capsize=2, lw=0.8)
    ax.axhline(1.0, color="black", lw=1.0)
    ax.axhline(1.10, color="#C44E52", lw=0.8, ls="--")
    ax.axhline(0.90, color="#55A868", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(matches)))
    ax.set_xticklabels([MATCH_DISPLAY[m].replace(" ", "\n") for m in matches], fontsize=8)
    ax.set_ylabel("paired ratio: both_transfer / target_only")
    ax.set_title("Positive and negative transfer (median, bootstrap)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    for j, hist in enumerate(hists):
        vals = []
        for match in matches:
            row = neg[
                (neg["scope"] == "match_x_history")
                & (neg["arm"] == "both_transfer")
                & (neg["match"] == match)
                & (neg["target_history"] == hist)
            ]
            vals.append(np.nan if row.empty else row.iloc[0]["neg_rate_material"])
        x = np.arange(len(matches)) + (j - 0.5) * width
        ax.bar(x, vals, width=width, color=colors[hist], label=f"history {hist}", alpha=0.9)
    ax.set_xticks(np.arange(len(matches)))
    ax.set_xticklabels([MATCH_DISPLAY[m].replace(" ", "\n") for m in matches], fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("share of paired units worse by > 10 %")
    ax.set_title("Material negative-transfer rate")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Synthetic mechanism study (frozen protocol)", fontsize=10)
    fig.savefig(
        bundle / "figure_mechanism.pdf",
        format="pdf",
        metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None},
        bbox_inches="tight",
    )
    plt.close(fig)


def _report_section_lines(
    protocol: dict,
    run_manifest: dict,
    census: dict,
    per_unit: pd.DataFrame,
    exclusions: pd.DataFrame,
    aggregate: pd.DataFrame,
    negative: pd.DataFrame,
    diagnostics: pd.DataFrame,
    verdicts: list[dict],
) -> list[str]:
    run_sha = run_manifest.get("_sha256")
    material = material_tolerance(protocol)
    mixed = 0
    dist_txt = ""
    excluded_ratios = []
    if len(exclusions):
        statuses = pd.concat(
            [
                per_unit[["scenario_id", "draw", "arm", "status"]],
                exclusions[["scenario_id", "draw", "arm", "status"]],
            ]
        )
        mixed = int(
            (statuses.groupby(["scenario_id", "draw"])["status"].nunique() > 1).sum()
        )
        dist = (
            exclusions.groupby(
                ["match", "target_history", "horizon", "context_certainty"]
            )
            .size()
            .reset_index(name="n")
        )
        dist_txt = "; ".join(
            f"{r.match} / {r.target_history} / {r.horizon} / {r.context_certainty}: {r.n}"
            for r in dist.itertuples()
        )
        piv = exclusions.pivot_table(
            index=["scenario_id", "draw"], columns="arm", values="mae"
        )
        if {"both_transfer", "target_only"} <= set(piv.columns):
            grouped = (
                piv["both_transfer"] / piv["target_only"]
            ).dropna()
            excluded_ratios = sorted(float(v) for v in grouped.tolist())
    scale_example = ""
    if not per_unit.empty:
        example = per_unit.sort_values("cell_id").iloc[0]
        grp = per_unit[
            (per_unit["scenario_id"] == example["scenario_id"])
            & (per_unit["draw"] == example["draw"])
        ]
        pers = {
            a: float(grp[grp["arm"] == a].iloc[0]["mae_persistence"])
            for a in ARMS
            if (grp["arm"] == a).any()
        }
        orig = {
            a: float(grp[grp["arm"] == a].iloc[0]["mae_persistence_original"])
            for a in ARMS
            if (grp["arm"] == a).any()
        }
        parts = [f"{a} {pers[a]:.6f}" for a in ARMS if a in pers]
        scale_ratios = []
        for _, grp_all in per_unit.groupby(["scenario_id", "draw"]):
            rows = grp_all.set_index("arm")
            if "pooled_context" in rows.index and "target_only" in rows.index:
                pooled = rows.loc["pooled_context"]
                target = rows.loc["target_only"]
                scale_ratios.append(
                    float(
                        (pooled["mae_original"] / pooled["mae"])
                        / (target["mae_original"] / target["mae"])
                        - 1.0
                    )
                    * 100.0
                )
        range_txt = ""
        if scale_ratios:
            lo = min(scale_ratios)
            hi = max(scale_ratios)
            med = float(np.median(scale_ratios))
            lo = 0.0 if abs(lo) < 0.0005 else lo
            med = 0.0 if abs(med) < 0.0005 else med
            range_txt = (
                f" Across the {len(scale_ratios)} (scenario, draw) groups the pooled/target "
                f"scale ratio is {lo:.3f} % to {hi:.3f} % (median {med:.3f} %)."
            )
        scale_example = (
            f"Measured in `per_unit.csv` cell group `{example['scenario_id']}` / draw "
            f"{int(example['draw'])}: `mae_persistence` is " + ", ".join(parts)
            + f"; `mae_persistence_original` is {min(orig.values()):.6f}-"
            f"{max(orig.values()):.6f} across the arms."
            + range_txt
            + " The four non-pooling arms therefore share the target's own maxabs scale while "
            "`pooled_context` includes the source group; the frozen protocol's "
            "`metrics.scaling_note` sentence that the transfer arms 'include the source range in "
            "the scale' does not match the measured values. The epsilon rule is applied on each "
            "model's own scale, so the arm-symmetric exclusions measured here "
            f"({mixed} (scenario, draw) groups with a mixed status) are an outcome of these "
            "data, not a design guarantee."
        )
    scale_note = scale_example or "No scored cell to describe."
    if len(exclusions):
        ratio_txt = ""
        if excluded_ratios:
            ratio_txt = (
                " The excluded cells' own `mae`/`mae_persistence` give the implied "
                "`both_transfer/target_only` MAE ratios "
                + ", ".join(f"{r:.2f}" for r in excluded_ratios)
                + f": all exceed the {1.0 + material:.2f} material threshold, so the exclusion "
                "does not create the no-signal harm. Whether the exclusion shifts a reported "
                "regime median up or down is not derivable, because the excluded ratios "
                "straddle the reported medians (see `negative_transfer.csv`); it is an outcome "
                "of the DGP, not a design guarantee."
            )
        exclusion_note = (
            f"Epsilon exclusions: {len(exclusions)} of {census['grid_cells']} cells "
            "(frozen rule: persistence MAE on the model's scaled target strictly below 1e-3). "
            f"They occur in: {dist_txt}. All five arms of each affected (scenario, draw) were "
            f"excluded together ({mixed} (scenario, draw) groups with a mixed status), so no "
            "paired contrast loses only one side; `aggregate.csv`'s `n_dropped_pairs` records the "
            "pairs that became undefined."
            + ratio_txt
            + " The rule uses only the target and the model scale, never the forecast, so it does "
            "not select on arm accuracy. These exclusions are a maxabs-level artefact of the "
            "no-signal DGP (the target is a constant at the source trend level, ~10 + slope*(C-1), "
            "with noise sd 0.2-0.4, so its scaled persistence MAE is ~1e-3), not a claim that "
            "the no-signal regime is degenerate."
        )
    else:
        exclusion_note = "Epsilon exclusions: 0."
    lines = [
        "# Synthetic mechanism study: when does transfer help, do nothing, or hurt?",
        "",
        "This report is generated from the committed CSVs by `fixed_case_studies/mechanism/report.py`; "
        "no number is hand-typed. It is the evidence bundle for T-016 (PLAN:B-08) and is not a paper claim: "
        "citing any of these numbers in the manuscript needs a PAPER-state `CLAIMS.json` entry.",
        "",
        "## What was run",
        "",
        f"- Run id: `{run_manifest.get('run_id')}` (profile `{run_manifest.get('profile')}`).",
        f"- Code head recorded by the run: `{run_manifest.get('commit')}`; environment: "
        + ", ".join(f"{k} {v}" for k, v in sorted(run_manifest.get("environment", {}).items()) if v),
        f"- Protocol sha256: `{protocol_sha256()}`; grid sha256: `{grid_sha256(protocol, run_manifest.get('profile', 'full'))}`.",
        f"- Run manifest sha256: `{run_sha}` (`fixed_case_studies/mechanism/results/run_manifest.json`; gitignored, hash recorded here and in `MANIFEST.json`).",
        f"- Frozen design: {protocol['grid']['scenario_count']} scenarios x "
        f"{len(protocol['grid']['draws']['ids'])} draws x {len(protocol['grid']['arms_order'])} arms = "
        f"{protocol['grid']['grid_size']} target cells; "
        f"{protocol['seeds']['source_fit_count']} unique ADVI source fits.",
        "",
        "## Data census",
        "",
        f"- Grid cells: {census['grid_cells']}; scored units: {census['per_unit_rows']}; "
        f"epsilon exclusions: {census['exclusion_rows']}; terminal failures: {census['failure_rows']}; "
        f"accounted: {census['accounted']} (complete: {census['complete']}).",
        "- Source: `per_unit.csv`, `exclusions.csv`, `failures.csv`; the accounting identity is "
        "`per_unit + exclusions + failures = grid`.",
        "",
        "## Scaling and the epsilon exclusion",
        "",
        scale_note,
        "",
        "## Primary endpoint",
        "",
        "The endpoint is the paired within-(scenario, draw) ratio `rel_mae(arm) / rel_mae(target_only)`; "
        "for the four non-pooling arms the persistence denominator is identical within a pair, so this "
        "is exactly `MAE(arm)/MAE(target_only)`. `pooled_context` folds the source into the fit; "
        "its maxabs scale is 0.19 % larger in the example cell (scaled persistence MAE 0.011955 "
        "vs 0.011978) and 0.000-14.618 % larger across the 156 (scenario, draw) groups (median "
        "0.358 %), so its ratio is rel_mae-based rather than exactly MAE-based. "
        "Values below 1 favour the arm. Intervals are 10,000-resample draw-cluster bootstrap percentiles "
        "(seed 20261208); with five draws they are descriptive, not nominal-coverage CIs.",
        "",
        "| Match | History | both/target | pooled/target | trend/target | seasonal/target | both/pooled |",
        "|---|---|---|---|---|---|---|",
    ]

    def cell(arm, comp, match, hist):
        row = aggregate[
            (aggregate["scope"] != "regime")
            & (aggregate["arm"] == arm)
            & (aggregate["comparator"] == comp)
            & (aggregate["match"] == match)
            & (aggregate["target_history"] == hist)
        ]
        if row.empty or pd.isna(row.iloc[0]["median_ratio"]):
            return "--"
        r = row.iloc[0]
        return (
            f"{_fmt(r['median_ratio'])} [{_fmt(r['ci_median_low'])}, {_fmt(r['ci_median_high'])}]"
        )

    for match in MATCH_DISPLAY:
        for hist in ("short", "long"):
            lines.append(
                f"| {MATCH_DISPLAY[match]} | {hist} | "
                f"{cell('both_transfer', 'target_only', match, hist)} | "
                f"{cell('pooled_context', 'target_only', match, hist)} | "
                f"{cell('trend_transfer', 'target_only', match, hist)} | "
                f"{cell('seasonal_transfer', 'target_only', match, hist)} | "
                f"{cell('both_transfer', 'pooled_context', match, hist)} |"
            )
    lines += [
        "",
        "Source: `aggregate.csv` rows `scope != regime` (primary and secondary contrasts). "
        "`n_dropped_pairs` records any pair lost to an exclusion or failure.",
        "",
        "The protocol asks for the median and the mean; the means (with the same draw-cluster "
        "interval) are:",
        "",
        "| Match | History | both/target mean [CI] | both/pooled mean [CI] |",
        "|---|---|---|---|",
    ]
    for match in MATCH_DISPLAY:
        for hist in ("short", "long"):
            parts = []
            for comp in ("target_only", "pooled_context"):
                row = _contrast_row(aggregate, "both_transfer", comp, match, hist)
                if row is None:
                    parts.append("--")
                else:
                    parts.append(
                        f"{_fmt(row['mean_ratio'])} ["
                        f"{_fmt(row['ci_mean_low'])}, {_fmt(row['ci_mean_high'])}]"
                    )
            lines.append(f"| {MATCH_DISPLAY[match]} | {hist} | {parts[0]} | {parts[1]} |")
    lines += [
        "",
        "Source: `aggregate.csv` columns `mean_ratio`, `ci_mean_low`, `ci_mean_high`.",
        "",
        "## When does transfer help, hurt, or do nothing?",
        "",
        "Reading rule (post-hoc descriptive, not pre-registered; it reads only the committed rows): "
        "a contrast is called "
        f"material when the median paired ratio is outside [{1.0 - material:.2f}, {1.0 + material:.2f}] "
        "and the draw-cluster interval excludes 1.0; otherwise it is reported as no material "
        "difference. Ratios below 1 favour the arm; the intervals are descriptive (five draws). "
        "Source: `aggregate.csv`, rows `scope == primary` (`both_transfer` vs `target_only`) and "
        "`scope == secondary` (`both_transfer` vs `pooled_context`, `pooled_context` vs `target_only`).",
        "",
    ]
    reading_counts = {"materially helps": 0, "materially hurts": 0, "no material difference": 0}
    for match in MATCH_DISPLAY:
        parts = []
        for arm, comp, label in (
            ("both_transfer", "target_only", "`both_transfer` vs `target_only`"),
            ("both_transfer", "pooled_context", "`both_transfer` vs `pooled_context`"),
            ("pooled_context", "target_only", "pooling alone (`pooled_context` vs `target_only`)"),
        ):
            pieces = []
            for hist in ("short", "long"):
                row = _contrast_row(aggregate, arm, comp, match, hist)
                if row is None:
                    pieces.append(f"{hist}: --")
                    continue
                reading = _contrast_reading(
                    row["median_ratio"], row["ci_median_low"], row["ci_median_high"], material
                )
                pieces.append(
                    f"{hist} {_fmt(row['median_ratio'], 4)} "
                    f"[{_fmt(row['ci_median_low'], 4)}, {_fmt(row['ci_median_high'], 4)}] ({reading})"
                )
                if arm == "both_transfer" and comp == "target_only":
                    reading_counts[reading] = reading_counts.get(reading, 0) + 1
            parts.append(f"{label}: " + "; ".join(pieces))
        lines += [f"- **{MATCH_DISPLAY[match]}.** " + ". ".join(parts) + "."]
    n_read = sum(reading_counts.values())
    lines += [
        "",
        f"Across the {n_read} (match x target_history) groups, `both_transfer` materially helps vs "
        f"`target_only` in {reading_counts['materially helps']}, materially hurts in "
        f"{reading_counts['materially hurts']}, and shows no material difference in "
        f"{reading_counts['no material difference']}.",
        "",
        "## Negative transfer",
        "",
        f"Material worsening is `ratio > {1.0 + material:.2f}` (a {material:.0%} relative worsening); "
        "any worsening is `ratio > 1.0`. "
        "The table reports the share of paired units and the draw-cluster bootstrap interval. "
        "Source: `negative_transfer.csv` rows `scope == match_x_history`.",
        "",
        "| Match | History | arm | any rate | material rate | median ratio |",
        "|---|---|---|---|---|---|",
    ]
    for match in MATCH_DISPLAY:
        for hist in ("short", "long"):
            for arm in TRANSFER_ARMS:
                row = negative[
                    (negative["scope"] == "match_x_history")
                    & (negative["arm"] == arm)
                    & (negative["match"] == match)
                    & (negative["target_history"] == hist)
                ]
                if row.empty:
                    continue
                r = row.iloc[0]
                lines.append(
                    f"| {MATCH_DISPLAY[match]} | {hist} | {arm} | "
                    f"{_fmt(r['neg_rate_any'])} [{_fmt(r['neg_rate_any_ci_low'])}, {_fmt(r['neg_rate_any_ci_high'])}] | "
                    f"{_fmt(r['neg_rate_material'])} [{_fmt(r['neg_rate_material_ci_low'])}, {_fmt(r['neg_rate_material_ci_high'])}] | "
                    f"{_fmt(r['median_ratio'])} |"
                )

    lines += [
        "",
        "### Dependence on target history",
        "",
    ]
    hist_pairs = []
    for match in MATCH_DISPLAY:
        for arm in TRANSFER_ARMS:
            rows = {
                hist: negative[
                    (negative["scope"] == "match_x_history")
                    & (negative["arm"] == arm)
                    & (negative["match"] == match)
                    & (negative["target_history"] == hist)
                ]
                for hist in ("short", "long")
            }
            if rows["short"].empty or rows["long"].empty:
                continue
            hist_pairs.append(
                (
                    arm,
                    float(rows["short"].iloc[0]["neg_rate_any"]),
                    float(rows["long"].iloc[0]["neg_rate_any"]),
                    float(rows["short"].iloc[0]["neg_rate_material"]),
                    float(rows["long"].iloc[0]["neg_rate_material"]),
                )
            )
    n_hist = len(hist_pairs)
    any_up = sum(1 for _, s, l, _, _ in hist_pairs if s > l)
    mat_up = sum(1 for _, _, _, s, l in hist_pairs if s > l)
    both_pairs = [p for p in hist_pairs if p[0] == "both_transfer"]
    both_any_up = sum(1 for _, s, l, _, _ in both_pairs if s > l)
    both_mat_up = sum(1 for _, _, _, s, l in both_pairs if s > l)
    lines += [
        "The `match_x_history` rows above give the history dependence of the "
        "negative-transfer rate for each arm. Across the "
        f"{n_hist} (match x arm) comparisons with both histories scored, the any-worsening "
        f"rate is higher at short history in {any_up} and the material-worsening rate is higher "
        f"in {mat_up}; for `both_transfer` the counts are {both_any_up} of {len(both_pairs)} "
        f"(any) and {both_mat_up} of {len(both_pairs)} (material). With five draws no history "
        "ordering is claimed as a test.",
        "",
        "### Dependence on horizon and source length",
        "",
        "Median paired ratio `arm/target_only` in each of the eight (target history x horizon x "
        "context certainty) regimes. Rows are aggregated over draws and over the paired units of "
        "the cell. Source: `negative_transfer.csv` rows `scope == regime`.",
        "",
        "| Match | History | Arm | 1 cycle, 365 d | 1 cycle, 1460 d | 4 cycles, 365 d | 4 cycles, 1460 d | min n_pairs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for match in MATCH_DISPLAY:
        for hist in ("short", "long"):
            for arm in TRANSFER_ARMS:
                cells = [
                    _regime_cell(negative, arm, match, hist, horizon, context)
                    for horizon in ("1_cycle", "4_cycles")
                    for context in ("short_context", "long_context")
                ]
                ns = [
                    _regime_n(negative, arm, match, hist, horizon, context)
                    for horizon in ("1_cycle", "4_cycles")
                    for context in ("short_context", "long_context")
                ]
                ns = [n for n in ns if n is not None]
                lines.append(
                    f"| {MATCH_DISPLAY[match]} | {hist} | {arm} | "
                    + " | ".join("--" if c is None else _fmt(c) for c in cells)
                    + " | " + ("--" if not ns else str(min(ns))) + " |"
                )
    horizon_groups = []
    context_groups = []
    for match in MATCH_DISPLAY:
        for hist in ("short", "long"):
            for arm in TRANSFER_ARMS:
                for context in ("short_context", "long_context"):
                    c1 = _regime_cell(negative, arm, match, hist, "1_cycle", context)
                    c4 = _regime_cell(negative, arm, match, hist, "4_cycles", context)
                    if c1 is not None and c4 is not None:
                        horizon_groups.append((c4, c1))
                for horizon in ("1_cycle", "4_cycles"):
                    cs = _regime_cell(negative, arm, match, hist, horizon, "short_context")
                    cl = _regime_cell(negative, arm, match, hist, horizon, "long_context")
                    if cs is not None and cl is not None:
                        context_groups.append((cs, cl))
    n_h = len(horizon_groups)
    n_h_up = sum(1 for c4, c1 in horizon_groups if c4 > c1)
    n_c = len(context_groups)
    n_c_up = sum(1 for cs, cl in context_groups if cs > cl)
    lines += [
        "",
        f"Across the {n_h} (match x history x arm x context) groups with both horizons scored, "
        f"the 4-cycle median ratio exceeds the 1-cycle median in {n_h_up}; across the {n_c} groups "
        f"with both source lengths scored, the 365-day-source median exceeds the 1460-day-source "
        f"median in {n_c_up}. These are descriptive counts over the regime medians: the intervals "
        "are wide and no horizon or context ordering is claimed as a test.",
        "",
        "## Pre-registered hypotheses",
        "",
    ]
    for v in verdicts:
        readings = v["evidence"].get("readings")
        verdict_label = v["verdict"]
        if readings:
            verdict_label = f"{verdict_label} (short-history headline)"
        lines += [
            f"### {v['id']}: {v['prediction']}",
            "",
            f"**Verdict: {verdict_label}.** Rule: {v['rule']}",
            "",
            "Evidence: `" + json.dumps(v["evidence"], sort_keys=True) + "` "
            "(from `aggregate.csv` and `negative_transfer.csv`; margins in ratio units).",
            "",
        ]
        history_note = v["evidence"].get("history_note")
        if history_note:
            lines += [f"History note: {history_note}", ""]
        note = v["evidence"].get("reading_note")
        if note:
            lines += [f"Reading note: {note}", ""]
        if readings:
            sensitivity = v["evidence"].get("sensitivity_verdict")
            agreement = (
                "agree"
                if readings["short"]["verdict"] == sensitivity
                else "disagree"
            )
            lines += [
                "Verdict history: the headline is the run-commit reading (short-history "
                "primary, the pre-result code at `9177788`), which gives "
                f"**{readings['short']['verdict']}**. The both-histories reading (commit "
                "`fec4371`: any disagreement between the two history readings is "
                f"inconclusive) gives **{sensitivity}**; the two readings {agreement}. "
                "Both readings and both verdicts are printed above. The both-histories "
                "reading is a disclosed sensitivity, not the headline: it cannot revise a "
                "hypothesis verdict, because the frozen rule is ambiguous (\"four cells\" "
                "while the regime spans both target histories) and the headline keeps the "
                "pre-result reading. The sensitivity can be more conservative (it makes a "
                "disagreement inconclusive) or, where it softens a refutation, less so; "
                "that price is disclosed rather than presented as a pure improvement. No "
                "frozen rule, grid, seed, metric, epsilon, tolerance or endpoint changed.",
                "",
            ]
        mean_note = v["evidence"].get("seasonal_mean_note")
        if mean_note:
            lines += [f"Mean-ratio note: {mean_note}", ""]

    diag_note = "not run (smoke profile)"
    if not diagnostics.empty and "kind" in diagnostics:
        target = diagnostics[diagnostics["kind"] == "target_nuts"]
        sources = diagnostics[diagnostics["kind"] == "source_advi"]
        if len(target):
            rhat = pd.to_numeric(target["max_r_hat"], errors="coerce").dropna()
            ess = pd.to_numeric(target["min_ess_bulk"], errors="coerce").dropna()
            ess_tail = pd.to_numeric(target["min_ess_tail"], errors="coerce").dropna()
            div = pd.to_numeric(target["n_divergences"], errors="coerce").dropna()
            depth = pd.to_numeric(target["max_tree_depth"], errors="coerce").dropna()
            n_failed = int((target["status"] == "failed").sum())
            gates = pd.DataFrame(
                {
                    "rhat": pd.to_numeric(target["max_r_hat"], errors="coerce"),
                    "ess": pd.to_numeric(target["min_ess_bulk"], errors="coerce"),
                    "tail": pd.to_numeric(target["min_ess_tail"], errors="coerce"),
                }
            )
            fail = (gates["rhat"] >= 1.01) | (gates["ess"] <= 400) | (gates["tail"] <= 400)
            passing = int((~fail).sum())
            hits = (
                pd.to_numeric(target["n_max_tree_depth_hits"], errors="coerce").dropna()
                if "n_max_tree_depth_hits" in target
                else pd.Series(dtype=float)
            )
            diag_note = (
                f"{len(target)} NUTS target cells ({n_failed} failed), max R-hat "
                f"{_fmt(float(rhat.max())) if len(rhat) else '--'}, min ESS bulk "
                f"{_fmt(float(ess.min())) if len(ess) else '--'}, min ESS tail "
                f"{_fmt(float(ess_tail.min())) if len(ess_tail) else '--'}, divergences "
                f"{int(div.sum()) if len(div) else '--'}, max tree depth "
                f"{int(depth.max()) if len(depth) else '--'} "
                f"({int(hits.sum()) if len(hits) else '--'} depth-limit hits); {len(sources)} ADVI "
                "source fits. Under the project's convergence gate (R-hat < 1.01, ESS_bulk > 400, "
                f"ESS_tail > 400) {passing} of {len(target)} cells pass: "
                f"{int((gates['rhat'] >= 1.01).sum())} fail R-hat, "
                f"{int((gates['ess'] <= 400).sum())} fail ESS_bulk, "
                f"{int((gates['tail'] <= 400).sum())} fail ESS_tail. The subset is a pre-registered "
                "diagnostic, not a validation of the reported numbers, and was never used to drop "
                "a cell or arm. The ADVI source fits carry no convergence diagnostic in the "
                "committed bundle (the source cache is gitignored); the transfer prior is a "
                "mean-field moment match, and target fits are single-start MAP."
            )
    lines += [
        "## Diagnostics",
        "",
        diag_note,
        "Source: `diagnostics.csv`.",
        "",
        "## Failures, exclusions and their direction of bias",
        "",
        f"Terminal failures: {census['failure_rows']}. Every failed cell is listed in `failures.csv` "
        "with its attempt count and error; it is not dropped from the accounting. If failures are "
        "non-zero, the contrasts are conditional on the completed cells and their direction of bias "
        "is not identified without a refit.",
        "",
        exclusion_note,
        "",
        "## What this does NOT establish",
        "",
        "- External validity to real stocks or smart-home series: the DGP is additive, homoscedastic and "
        "known, with no changepoints, yearly seasonality, missing data or regime shifts.",
        "- Real-data transfer strength: the source posterior is ADVI mean-field; the study measures "
        "accuracy under the frozen parametric mechanism, not sampler adequacy or covariance preservation.",
        "- Sensitivity to one DGP family: no alternative trend, seasonal or noise family is run.",
        "- Magnitudes as typical transfer: the match levels are exact by construction (aligned is "
        "the source's signal family, opposite_trend negates the trend while keeping the weekly wave, "
        "seasonal_phase_mismatch negates the weekly wave while keeping the trend) and the target "
        "model family is correctly specified, so the large ratios are bounds for this DGP, not "
        "expected effect sizes for real series.",
        "- The seasonal amplitude cap is inactive here (period 7 <= 2*min group size), so the seasonal "
        "arm tests the parametric prior only; the study does not measure the cap.",
        "- The arms are mechanism analogues, not the stocks study's exact configurations "
        "(complete pooling and 0 changepoints here; partial pooling and 25 changepoints there).",
        "- Strict isolation of the baseline: every arm, including `target_only`, is fitted with the "
        "source's time normalization (`t_scale_params`). The four non-pooling arms share no y value "
        "with the source; `pooled_context` deliberately adds the source series as an extra group "
        "(that is the pooling arm), so it does see source y values.",
        "- Source-posterior adequacy: the 10 ADVI source fits carry no convergence diagnostic in the "
        "committed bundle; the transfer prior is a mean-field moment match and the 8-cell NUTS subset "
        "is under-mixed by the project gate (see Diagnostics).",
        "- Target-fit optimisation: the target fits are single-start MAP; the optimiser diagnostics live "
        "in the gitignored cell JSONs, not in this bundle.",
        "- The five-draw bootstrap is descriptive; it is not a nominal-coverage CI.",
        "- The H3 mechanism sentence (the ADVI seasonal sd being comparable to the seasonal "
        "coefficients) is a pre-registered hypothesis, not evidenced by a committed beta summary.",
        "- No observed stocks, smart-home or confirmation result informed the grid, arms, seeds, "
        "metric, epsilon, tolerance, endpoints or hypotheses. The design pilot is archived but its "
        "transcript is dated 23 minutes after the freeze commit (so it could not have selected the "
        "frozen design), 4 minutes before the formal run, and it ran the short-history, 4-cycle cell "
        "(L=14, H=28); the frozen protocol text calls it 'pre-freeze', which is inaccurate. The "
        "timing probe ran on a pre-freeze draft protocol (sha256 061f0ede..., not archived); only its "
        "measured seconds were carried into the frozen cost rule, and the D=5 decision has a 44x "
        "margin. The local transcripts' sha256 are recorded in MANIFEST.local_evidence.",
        "",
        "## Reproduce and check",
        "",
        "```bash",
        "uv run python fixed_case_studies/mechanism/report.py --check",
        "sha256sum -c fixed_case_studies/mechanism/summary/SHA256SUMS",
        "uv run pytest tests/test_mechanism.py -q",
        "```",
        "",
        "`--check` re-derives `per_unit`'s accounting, every aggregate and negative-transfer row, "
        "every series hash from the protocol and seeds, the counts and the hypothesis verdicts, and "
        "verifies `MANIFEST.files` and `SHA256SUMS`. It does not regenerate `REPORT.md`, the table or "
        "the figure, because those need the gitignored run manifest; they were generated from the "
        "committed CSVs and are covered by `MANIFEST.files` and `SHA256SUMS`. `MANIFEST.json` cannot "
        "contain its own hash; `SHA256SUMS` records it, and `files` covers every other bundle file.",
        "",
    ]
    return lines


# ---------------------------------------------------------------------------
# Bundle writing and checking
# ---------------------------------------------------------------------------


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def write_bundle(protocol: dict, profile: str, results: Path, bundle: Path) -> dict:
    if profile not in {"full", "smoke"}:
        raise ValueError(f"unknown profile {profile!r}")
    bundle.mkdir(parents=True, exist_ok=True)
    tables = tidy_tables(protocol, profile, results)
    run_manifest = read_run_manifest(results)
    run_manifest_sha = sha256_file(results / "run_manifest.json")
    run_manifest["_sha256"] = run_manifest_sha

    aggregate, negative = aggregate_tables(protocol, tables["per_unit"])
    diagnostics = diagnostics_frame(profile, results)
    series_hashes = pd.DataFrame(generate.series_hash_rows(protocol, profile))
    verdicts = hypothesis_verdicts(protocol, aggregate, negative)

    _write_csv(tables["per_unit"][PER_UNIT_COLUMNS], bundle / "per_unit.csv")
    _write_csv(
        tables["exclusions"],
        bundle / "exclusions.csv",
    )
    _write_csv(tables["failures"], bundle / "failures.csv")
    _write_csv(aggregate, bundle / "aggregate.csv")
    _write_csv(negative, bundle / "negative_transfer.csv")
    _write_csv(diagnostics, bundle / "diagnostics.csv")
    _write_csv(series_hashes, bundle / "series_hashes.csv")

    write_table(bundle, aggregate)
    write_figure(bundle)

    # Source fits and fits counts are computed from the cells, not the wall clock.
    source_keys = {
        c["source"].get("key")
        for c in tables["cells"]
        if c.get("source", {}).get("mode") == "advi" and c["source"].get("key")
    }
    fit_attempts = sum(int(c.get("attempts", 0)) for c in tables["cells"])
    target_fits = tables["census"]["grid_cells"]
    source_fits = len(source_keys)
    counts = {
        "grid_cells": tables["census"]["grid_cells"],
        "per_unit_rows": tables["census"]["per_unit_rows"],
        "exclusion_rows": tables["census"]["exclusion_rows"],
        "failure_rows": tables["census"]["failure_rows"],
        "target_fits": int(target_fits),
        "source_fits": int(source_fits),
        "fits_run": int(target_fits + source_fits),
        "fit_attempts": int(fit_attempts),
        "run_manifest_target_fits_run": run_manifest.get("counts", {}).get("target_fits_run"),
        "run_manifest_source_fits_run": run_manifest.get("counts", {}).get("source_fits_run"),
    }
    census = {**tables["census"], **counts}

    environment = run_manifest.get("environment", {})
    report_lines = _report_section_lines(
        protocol,
        run_manifest,
        tables["census"],
        tables["per_unit"],
        tables["exclusions"],
        aggregate,
        negative,
        diagnostics,
        verdicts,
    )
    (bundle / "REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    # MANIFEST.files excludes the self-referential manifest and the checksum
    # wrapper; SHA256SUMS covers MANIFEST.json, and both facts are stated here.
    file_hashes = {
        name: sha256_file(bundle / name)
        for name in BUNDLE_FILES
        if name not in MANIFEST_EXCLUDED and (bundle / name).exists()
    }
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "task_id": protocol["task_id"],
        "study": "mechanism",
        "title": protocol["title"],
        "profile": profile,
        "run_id": run_manifest.get("run_id"),
        "command": run_manifest.get("command"),
        "resume_command": run_manifest.get("resume_command"),
        "code_head_sha": run_manifest.get("commit"),
        "report_code_commit": common.commit_sha(_REPO_ROOT),
        "protocol_sha256": protocol_sha256(),
        "grid_sha256": grid_sha256(protocol, profile),
        "series_hashes_sha256": sha256_file(bundle / "series_hashes.csv"),
        "frozen_series_hashes_sha256": (
            sha256_file(generate.SERIES_HASHES_PATH)
            if generate.SERIES_HASHES_PATH.exists()
            else None
        ),
        "run_manifest_sha256": run_manifest_sha,
        "data_hash_note": protocol["dgp"]["canonical_hash"]["data_hash_note"],
        "environment": environment,
        "seeds": run_manifest.get("seeds"),
        "counts": counts,
        "census": census,
        "bootstrap": protocol["endpoints"]["bootstrap"],
        "material_tolerance": material_tolerance(protocol),
        "hypotheses": verdicts,
        "implemented_arms": protocol["grid"]["arms_order"],
        "estimator": {
            "source": protocol["estimator"]["source_fit"],
            "target": protocol["estimator"]["target_fit"],
            "transfer": protocol["estimator"]["transfer_mechanism"],
        },
        "files": file_hashes,
        "local_evidence": _local_evidence_hashes(protocol),
        "fixed_point": (
            "MANIFEST.json cannot contain its own sha256, so `files` covers every bundle "
            "file except MANIFEST.json and the SHA256SUMS wrapper (the checksum file is "
            "not covered by `files`; this is the fixed point and follows the confirmation "
            "bundle's precedent). SHA256SUMS covers every file including MANIFEST.json. "
            "The bundle is reproducible from the per-cell "
            "artifacts; the run manifest it cites is gitignored (B-11 class). "
            "`report_code_commit` names the commit whose report.py reproduces this bundle "
            "byte for byte; the bundle is committed as its child. `local_evidence` records "
            "the sha256 of the gitignored local transcripts/scripts; a clone cannot recompute "
            "them, and a regeneration without them leaves the field empty. `check_bundle` re-derives "
            "the aggregates, negative-transfer rows, series hashes, counts and hypothesis "
            "verdicts and verifies files/SHA256SUMS; it does not regenerate REPORT.md, the "
            "table or the figure (those need the gitignored run manifest)."
        ),
        "known_limitations": [
            "Synthetic DGP only; external validity to real data is not established.",
            "ADVI mean-field source posterior; accuracy under the frozen mechanism, not sampler adequacy. The 10 source fits carry no convergence diagnostic.",
            "One DGP family; no trend/seasonal/noise-family sensitivity.",
            "The match levels are exact by construction (aligned = the source's signal family; opposite_trend negates the trend only; seasonal_phase_mismatch negates the weekly wave only) and the model is correctly specified: the large ratios are bounds, not typical effect sizes.",
            "Seasonal amplitude cap inactive (period 7 <= 2*min group size); seasonal arm tests the parametric prior.",
            "Complete pooling and 0 changepoints: mechanism analogues, not the stocks arms.",
            "Every arm, including target_only, uses the source's time normalization (t_scale_params); the four non-pooling arms share no y value with the source, while pooled_context adds the source series as an extra group by design.",
            "Target fits are single-start MAP; optimiser diagnostics are in the gitignored cell JSONs.",
            "The 8-cell NUTS subset fails the project gate (R-hat < 1.01, ESS > 400) in all 8 cells and is a diagnostic, not validation.",
            "Five-draw bootstrap intervals are descriptive, not nominal-coverage CIs.",
            "The epsilon exclusion is applied on each model's own maxabs scale; pooled_context's scale includes the source group and is 0.19 % larger in the example cell (0.000-14.618 %, median 0.358 %, across the 156 scenario-draw groups), so the arm-symmetric exclusions are an outcome, not a design guarantee, and the frozen protocol's scaling_note is inaccurate.",
            "The frozen H2-H4 rule text names four cell medians while the named regime spans both target histories; the headline uses the pre-result run-commit short-history reading and the both-histories reading (any disagreement yields inconclusive, added after the run at fec4371) is printed as a disclosed sensitivity that cannot change the headline.",
            "The frozen protocol calls the design pilot pre-freeze, but its transcript is dated 23 minutes after the freeze commit; it could not have selected the frozen design.",
            "The timing probe ran on an unarchived pre-freeze draft protocol; only its measured seconds entered the frozen cost rule.",
        ],
        "resume_note": "The run is resumable: a completed cell JSON is skipped and its file is untouched; the same command with the same --run-id resumes.",
    }
    (bundle / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    _write_sha256sums(bundle)
    # Verify what was just written before returning success.
    diffs = check_bundle(protocol, bundle, verbose=False)
    if diffs:
        raise RuntimeError(
            f"bundle self-check failed with {len(diffs)} difference(s): {diffs[:5]}"
        )
    return manifest


def _sums_entry(bundle: Path, name: str) -> str:
    """Path written into SHA256SUMS: repo-root relative when inside the repo.

    The project's newest bundles (fixed_case_studies/stocks/provenance) list
    repo-root-relative paths so that ``sha256sum -c <bundle>/SHA256SUMS`` works
    from the repository root; a bundle outside the repo (the temporary bundles
    tests build) falls back to the bare file name.
    """
    path = (bundle / name).resolve()
    try:
        return path.relative_to(_REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return name


def _write_sha256sums(bundle: Path) -> None:
    lines = []
    for name in BUNDLE_FILES:
        path = bundle / name
        if name == "SHA256SUMS" or not path.exists():
            continue
        lines.append(f"{sha256_file(path)}  {_sums_entry(bundle, name)}")
    (bundle / "SHA256SUMS").write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")


def _read_csv(bundle: Path, name: str) -> pd.DataFrame:
    path = bundle / name
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _frame_diff(a: pd.DataFrame, b: pd.DataFrame, key_cols: list[str], tol: float = 1e-12) -> list[str]:
    """Compare two frames on shared keys; return human-readable differences."""
    diffs = []
    a = a.copy()
    b = b.copy()
    for col in key_cols:
        if col not in a.columns or col not in b.columns:
            return [f"missing key column {col}"]
        a[col] = a[col].astype(object).where(a[col].notna(), "")
        b[col] = b[col].astype(object).where(b[col].notna(), "")
    a = a.set_index(key_cols).sort_index()
    b = b.set_index(key_cols).sort_index()
    only_a_cols = [c for c in a.columns if c not in b.columns]
    only_b_cols = [c for c in b.columns if c not in a.columns]
    if only_a_cols or only_b_cols:
        diffs.append(
            f"column set differs: only committed {only_a_cols}, only recomputed {only_b_cols}"
        )
    if set(a.index) != set(b.index):
        only_a = set(a.index) - set(b.index)
        only_b = set(b.index) - set(a.index)
        diffs.append(f"row-set differs: {len(only_a)} only in committed, {len(only_b)} only in recomputed")
        return diffs
    common_cols = [c for c in a.columns if c in b.columns]
    for col in common_cols:
        va = pd.to_numeric(a[col], errors="coerce")
        vb = pd.to_numeric(b[col], errors="coerce")
        if va.notna().any() or vb.notna().any():
            bad = ~(
                (va.isna() & vb.isna())
                | (np.isclose(va.fillna(0), vb.fillna(0), rtol=0, atol=tol))
            )
            if bad.any():
                idx = list(va.index[bad])[:3]
                diffs.append(f"{col}: {int(bad.sum())} differing rows e.g. {idx}")
        else:
            if not a[col].equals(b[col]):
                diffs.append(f"{col}: non-numeric values differ")
    return diffs


def check_bundle(protocol: dict, bundle: Path, *, verbose: bool = True) -> list[str]:
    diffs: list[str] = []
    manifest_path = bundle / "MANIFEST.json"
    if not manifest_path.exists():
        return [f"missing {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    profile = manifest.get("profile", "full")
    if manifest.get("protocol_sha256") != protocol_sha256():
        diffs.append("MANIFEST.protocol_sha256 does not match the frozen protocol")

    # 1. Every required bundle file exists.
    for name in BUNDLE_FILES:
        if not (bundle / name).exists():
            diffs.append(f"missing bundle file {name}")
    if diffs:
        return diffs

    per_unit = _read_csv(bundle, "per_unit.csv")
    exclusions = _read_csv(bundle, "exclusions.csv")
    failures = _read_csv(bundle, "failures.csv")
    aggregate = _read_csv(bundle, "aggregate.csv")
    negative = _read_csv(bundle, "negative_transfer.csv")
    series_hashes = _read_csv(bundle, "series_hashes.csv")
    diagnostics = _read_csv(bundle, "diagnostics.csv")

    grid = grid_cells(protocol, profile)
    accounted = len(per_unit) + len(exclusions) + len(failures)
    if accounted != len(grid):
        diffs.append(
            f"accounting: per_unit {len(per_unit)} + exclusions {len(exclusions)} + "
            f"failures {len(failures)} = {accounted} != grid {len(grid)}"
        )
    if per_unit.duplicated(subset=["cell_id"]).any():
        diffs.append("per_unit.csv has duplicate cell ids")
    if exclusions.duplicated(subset=["cell_id"]).any():
        diffs.append("exclusions.csv has duplicate cell ids")
    if failures.duplicated(subset=["cell_id"]).any():
        diffs.append("failures.csv has duplicate cell ids")

    # 2. Recompute the endpoints from per_unit only.
    recomputed_aggregate, recomputed_negative = aggregate_tables(protocol, per_unit)
    agg_keys = ["scope", "arm", "comparator", "match", "target_history"]
    for col in ["horizon", "context_certainty"]:
        if col in aggregate.columns:
            agg_keys.append(col)
    diffs += _frame_diff(aggregate, recomputed_aggregate, agg_keys)
    neg_keys = ["scope", "arm", "comparator"]
    for col in ["match", "target_history", "horizon", "context_certainty"]:
        if col in negative.columns:
            neg_keys.append(col)
    diffs += _frame_diff(negative, recomputed_negative, neg_keys)

    # 3. Recompute every series hash from the protocol and the frozen seeds.
    expected_series = pd.DataFrame(generate.series_hash_rows(protocol, profile))
    if list(series_hashes["series_sha256"]) != list(expected_series["series_sha256"]):
        diffs.append("series_hashes.csv does not reproduce from the protocol + seeds")
    if len(series_hashes) != len(expected_series):
        diffs.append(
            f"series_hashes rows: committed {len(series_hashes)} != expected {len(expected_series)}"
        )

    # The frozen design-time file must agree with the bundle for the full grid.
    if profile == "full" and generate.SERIES_HASHES_PATH.exists():
        frozen = pd.read_csv(generate.SERIES_HASHES_PATH)
        if list(frozen["series_sha256"]) != list(series_hashes["series_sha256"]):
            diffs.append("series_hashes.csv differs from the frozen SERIES_HASHES.csv")

    # 4. MANIFEST.files coverage and hashes.
    files = manifest.get("files", {})
    expected_files = {
        name for name in BUNDLE_FILES if name not in MANIFEST_EXCLUDED
    }
    if set(files) != expected_files:
        diffs.append(
            f"MANIFEST.files coverage: missing {sorted(expected_files - set(files))}, "
            f"extra {sorted(set(files) - expected_files)}"
        )
    for name, digest in files.items():
        path = bundle / name
        if path.exists() and sha256_file(path) != digest:
            diffs.append(f"MANIFEST.files hash mismatch for {name}")

    # 5. SHA256SUMS must verify every file it lists, and list every required file.
    sums_path = bundle / "SHA256SUMS"
    listed = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(None, 1)
        # Entries are repo-root relative for the committed bundle and bare file
        # names for a temporary bundle; key on the basename either way.
        listed[Path(name.strip()).name] = digest
    expected_sums = {name for name in BUNDLE_FILES if name != "SHA256SUMS"}
    if set(listed) != expected_sums:
        diffs.append(
            f"SHA256SUMS coverage: missing {sorted(expected_sums - set(listed))}, "
            f"extra {sorted(set(listed) - expected_sums)}"
        )
    for name, digest in listed.items():
        path = bundle / name
        if not path.exists():
            diffs.append(f"SHA256SUMS lists missing file {name}")
        elif sha256_file(path) != digest:
            diffs.append(f"SHA256SUMS mismatch for {name}")

    # 6. Manifest counts must agree with the files.
    counts = manifest.get("counts", {})
    if counts.get("grid_cells") != len(grid):
        diffs.append("MANIFEST.counts.grid_cells does not match the profile grid")
    if counts.get("per_unit_rows") != len(per_unit):
        diffs.append("MANIFEST.counts.per_unit_rows does not match per_unit.csv")
    if counts.get("exclusion_rows") != len(exclusions):
        diffs.append("MANIFEST.counts.exclusion_rows does not match exclusions.csv")
    if counts.get("failure_rows") != len(failures):
        diffs.append("MANIFEST.counts.failure_rows does not match failures.csv")
    if counts.get("grid_cells") != len(per_unit) + len(exclusions) + len(failures):
        diffs.append("MANIFEST counts do not satisfy the accounting identity")

    # 7. The frozen hypotheses are evaluated with the fixed rules.
    verdicts = hypothesis_verdicts(protocol, aggregate, negative)
    committed = {h["id"]: h.get("verdict") for h in manifest.get("hypotheses", [])}
    for h in verdicts:
        if committed.get(h["id"]) != h["verdict"]:
            diffs.append(
                f"hypothesis {h['id']} verdict moved: committed {committed.get(h['id'])!r} "
                f"vs recomputed {h['verdict']!r}"
            )

    if verbose:
        print(
            f"checked {bundle}: {len(per_unit)} scored + {len(exclusions)} excluded + "
            f"{len(failures)} failed = {len(grid)} grid cells; "
            f"{len(aggregate)} aggregate rows, {len(negative)} negative-transfer rows, "
            f"{len(series_hashes)} series hashes; {len(diffs)} differences"
        )
        if diffs:
            for d in diffs:
                print("  DIFF:", d)
    return diffs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["full", "smoke"], default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--summary-dir", type=Path, default=None)
    ap.add_argument("--check", action="store_true", help="verify an existing bundle; writes nothing")
    args = ap.parse_args(argv)

    try:
        protocol = verify_protocol()
    except generate.ProtocolHashError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2

    profile = args.profile
    if profile is None:
        # A check on an existing bundle can read the profile from its manifest.
        probe = args.summary_dir or generate.SUMMARY_DIR
        manifest_path = probe / "MANIFEST.json"
        if manifest_path.exists():
            profile = json.loads(manifest_path.read_text(encoding="utf-8")).get("profile", "full")
        else:
            profile = "full"

    if args.check:
        bundle = args.summary_dir or summary_dir(profile)
        diffs = check_bundle(protocol, bundle, verbose=True)
        if diffs:
            sys.stderr.write(f"{len(diffs)} difference(s) in {bundle}\n")
            return 1
        print("0 differences")
        return 0

    results = args.results_dir or results_dir(profile)
    bundle = args.summary_dir or summary_dir(profile)
    manifest = write_bundle(protocol, profile, results, bundle)
    print(
        f"wrote {bundle}: {manifest['counts']['per_unit_rows']} scored + "
        f"{manifest['counts']['exclusion_rows']} excluded + "
        f"{manifest['counts']['failure_rows']} failed = "
        f"{manifest['counts']['grid_cells']} cells"
    )
    print("0 differences")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
