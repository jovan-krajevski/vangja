"""Pre-declared pairing, aggregation and covariance summary (PROTOCOL §8).

Nothing here fits or scores a model.  ``run.py --plan`` is the only executable
entry point in P0-17; the 48 marginal-cell fits are the P1-3 experiment, which
will call these functions on:

* the marginal cells' ``units_<marginal_tag>.csv`` and
  ``transferred_prior_<marginal_tag>.json``;
* the frozen joint comparators' ``units_<joint_tag>.csv`` (digest verified
  against ``confirmation/cells.csv``) and
  ``transferred_prior_<joint_tag>.json`` (digest verified against
  ``section11/index.csv``).

The endpoint is the per-unit Relative MAE difference (marginal minus joint),
aggregated by median and by the existing two-way block bootstrap
(``common.two_way_block_bootstrap``, 2000 iterations, series and origin-block
resampling).  The bootstrap interval is descriptive; the classification in
``DESIGN.md`` deliberately does not use a nominal significance test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fixed_case_studies import common

#: Frozen bootstrap settings from the design (not tunable after the run).
BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 0
BOOTSTRAP_BLOCK_BY = "half_year"

UNIT_KEYS = ("series", "origin")
DIFF_COLUMN = "diff_rel_mae"

#: Pre-declared "meaningful covariance" rule (DESIGN.md §7).  Descriptive
#: thresholds, frozen before any marginal fit.
MEANINGFUL_MAX_ABS_OFFDIAG = 0.30
MEANINGFUL_MEDIAN_ABS_OFFDIAG = 0.10

#: The four PROTOCOL §8 outcomes, verbatim in DESIGN.md §8.
CLASSIFICATION_LABELS = {
    "main": "main contribution",
    "secondary": "secondary contribution",
    "package_capability_only": "package capability only",
    "no_empirical_claim": "no empirical covariance claim",
}

UNITS_REQUIRED_COLUMNS = (
    "series",
    "origin",
    "config",
    "rel_mae",
    "excluded",
    "seed",
)


def validate_units_frame(frame: pd.DataFrame, *, label: str) -> pd.DataFrame:
    """Check a units CSV has the columns the pairing depends on."""
    missing = [column for column in UNITS_REQUIRED_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"{label} units frame lacks columns {missing}")
    origins = frame["origin"].astype(str).unique()
    if len(origins) != 1:
        raise ValueError(
            f"{label} units frame must hold one origin per cell, got {origins}"
        )
    return frame


def pair_arms(
    joint_units: pd.DataFrame,
    marginal_units: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Pair one joint cell with its marginal twin on ``series x origin``.

    Excluded units (persistence denominator below ``REL_MAE_EPSILON``) and
    non-finite Relative MAE are dropped **before** pairing; the counts are
    returned so the P1-3 report can show them instead of hiding them.  The
    difference is ``marginal - joint``: positive means the joint transfer was
    more accurate on that unit.
    """
    joint = validate_units_frame(joint_units.copy(), label="joint")
    marginal = validate_units_frame(marginal_units.copy(), label="marginal")
    joint_origin = str(joint["origin"].iloc[0])
    marginal_origin = str(marginal["origin"].iloc[0])
    if joint_origin != marginal_origin:
        raise ValueError(
            f"cannot pair different origins: {joint_origin} != {marginal_origin}"
        )
    if int(joint["seed"].iloc[0]) != int(marginal["seed"].iloc[0]):
        raise ValueError(
            "the twin must reuse the joint comparator's target seed: "
            f"{int(joint['seed'].iloc[0])} != {int(marginal['seed'].iloc[0])}"
        )

    def _usable(frame: pd.DataFrame) -> pd.DataFrame:
        keep = (~frame["excluded"].astype(bool)) & np.isfinite(
            frame["rel_mae"].astype(float)
        )
        return frame.loc[keep, ["series", "origin", "rel_mae", "config", "seed"]]

    joint_usable = _usable(joint)
    marginal_usable = _usable(marginal)
    paired = joint_usable.merge(
        marginal_usable,
        on=["series", "origin", "seed"],
        suffixes=("_joint", "_marginal"),
        how="inner",
    )
    paired[DIFF_COLUMN] = (
        paired["rel_mae_marginal"].astype(float)
        - paired["rel_mae_joint"].astype(float)
    )
    paired = common.add_origin_block(paired, block_by=BOOTSTRAP_BLOCK_BY)
    counts = {
        "origin": joint_origin,
        "seed": int(joint["seed"].iloc[0]),
        "n_joint_rows": int(len(joint)),
        "n_marginal_rows": int(len(marginal)),
        "n_joint_excluded": int(joint["excluded"].astype(bool).sum()),
        "n_marginal_excluded": int(marginal["excluded"].astype(bool).sum()),
        "n_paired": int(len(paired)),
        "n_joint_only": int(len(set(joint_usable["series"]) - set(marginal_usable["series"]))),
        "n_marginal_only": int(len(set(marginal_usable["series"]) - set(joint_usable["series"]))),
    }
    return paired, counts


def _median_block(paired: pd.DataFrame) -> dict:
    values = paired[DIFF_COLUMN].astype(float)
    return {
        "n_units": int(len(values)),
        "median_diff_rel_mae": float(values.median()),
        "mean_diff_rel_mae": float(values.mean()),
        "q1_diff_rel_mae": float(values.quantile(0.25)),
        "q3_diff_rel_mae": float(values.quantile(0.75)),
        "prop_diff_gt_0": float((values > 0).mean()),
    }


def summarize_pairs(
    paired: pd.DataFrame,
    *,
    n_iter: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Median differences and the descriptive two-way block bootstrap.

    ``pooled`` uses every paired unit; ``by_twin`` uses the marginal config
    name; ``by_origin`` is a per-origin median for the drift table.  The
    bootstrap is the existing ``common.two_way_block_bootstrap`` and is
    reported as a descriptive interval, not a significance test.
    """
    if paired.empty:
        raise ValueError("no paired units; cannot summarise the comparison")
    pooled = _median_block(paired)
    pooled["bootstrap"] = common.two_way_block_bootstrap(
        paired,
        diff_col=DIFF_COLUMN,
        n_iter=n_iter,
        seed=seed,
    )
    by_twin = {}
    for twin, block in paired.groupby("config_marginal", sort=True):
        by_twin[str(twin)] = _median_block(block)
        by_twin[str(twin)]["bootstrap"] = common.two_way_block_bootstrap(
            block,
            diff_col=DIFF_COLUMN,
            n_iter=n_iter,
            seed=seed,
        )
    by_origin = {
        str(origin): _median_block(block)
        for origin, block in paired.groupby("origin", sort=True)
    }
    return {
        "diff_definition": "rel_mae(marginal) - rel_mae(joint); positive favours joint",
        "n_iter": int(n_iter),
        "seed": int(seed),
        "block_by": BOOTSTRAP_BLOCK_BY,
        "pooled": pooled,
        "by_twin": by_twin,
        "by_origin": by_origin,
    }


def practical_forecasting_gain(summary: dict) -> bool:
    """Pre-declared descriptive rule: pooled median > 0 and both twins > 0.

    This is not a significance test and says nothing about calibration or
    robustness; it only decides which PROTOCOL §8 row to present.  The size
    and the descriptive interval are always reported alongside.
    """
    pooled = float(summary["pooled"]["median_diff_rel_mae"])
    twins = [
        float(block["median_diff_rel_mae"])
        for block in summary["by_twin"].values()
    ]
    return bool(pooled > 0 and twins and all(value > 0 for value in twins))


def _offdiag_abs(correlation) -> np.ndarray:
    matrix = np.atleast_2d(np.asarray(correlation, dtype=float))
    if matrix.shape[0] < 2:
        return np.empty(0)
    values: list[float] = []
    for row in range(matrix.shape[0]):
        for column in range(row + 1, matrix.shape[1]):
            values.append(abs(float(matrix[row, column])))
    return np.asarray(values)


def _quantiles(values: np.ndarray) -> dict:
    if values.size == 0:
        return {
            "n_pairs": 0,
            "max_abs_offdiag": None,
            "median_abs_offdiag": None,
            "quantiles_abs_offdiag": None,
            "prop_abs_offdiag_ge_0p30": None,
        }
    return {
        "n_pairs": int(values.size),
        "max_abs_offdiag": float(values.max()),
        "median_abs_offdiag": float(np.median(values)),
        "quantiles_abs_offdiag": {
            "q0": float(np.quantile(values, 0.0)),
            "q25": float(np.quantile(values, 0.25)),
            "q50": float(np.quantile(values, 0.50)),
            "q75": float(np.quantile(values, 0.75)),
            "q100": float(np.quantile(values, 1.0)),
        },
        "prop_abs_offdiag_ge_0p30": float((values >= 0.30).mean()),
    }


def prior_correlation_quantiles(payloads: list[dict]) -> dict:
    """Per-variable and joint ``|correlation|`` quantiles from prior JSONs.

    Only ``prior_from_idata_mvn`` payloads are accepted: a marginal artifact
    carries no covariance and must never be pooled into this summary.  The
    per-variable blocks and the joint matrix are kept separate, so a reader
    can see whether the joint dependence is within or across variables.
    """
    joint_values: list[np.ndarray] = []
    per_variable: dict[str, list[np.ndarray]] = {}
    for payload in payloads:
        label = payload.get("label")
        if label != "prior_from_idata_mvn":
            raise ValueError(
                "covariance summary requires prior_from_idata_mvn payloads; "
                f"got label {label!r}"
            )
        joint_values.append(_offdiag_abs(payload["joint"]["correlation"]))
        for name, spec in payload.get("variables", {}).items():
            per_variable.setdefault(name, []).append(
                _offdiag_abs(spec.get("correlation"))
            )
    joint_all = (
        np.concatenate(joint_values) if joint_values else np.empty(0)
    )
    return {
        "n_priors": int(len(payloads)),
        "joint": _quantiles(joint_all),
        "per_variable": {
            name: _quantiles(np.concatenate(blocks) if blocks else np.empty(0))
            for name, blocks in sorted(per_variable.items())
        },
    }


def meaningful_covariance(quantiles: dict) -> bool:
    """The pre-declared descriptive "meaningful covariance" rule.

    Frozen before any marginal fit (DESIGN.md §7): the joint prior must have
    at least one off-diagonal ``|rho| >= 0.30`` **and** a median off-diagonal
    ``|rho| >= 0.10``.  Descriptive only; it is not a test and it remains
    conditional on the source NUTS fit being a usable covariance estimate.
    """
    joint = quantiles.get("joint") or {}
    maximum = joint.get("max_abs_offdiag")
    median = joint.get("median_abs_offdiag")
    if maximum is None or median is None:
        return False
    return bool(
        maximum >= MEANINGFUL_MAX_ABS_OFFDIAG
        and median >= MEANINGFUL_MEDIAN_ABS_OFFDIAG
    )


def classify(
    covariance_meaningful: bool | None, practical_gain: bool | None
) -> str:
    """Map the two pre-declared bits to a PROTOCOL §8 outcome.

    ``None`` for either bit means the comparison was not performed, which is
    the protocol's own fourth option.  The returned string is the canonical
    key; ``CLASSIFICATION_LABELS[key]`` is the paper-facing wording quoted in
    DESIGN.md §8.
    """
    if covariance_meaningful is None or practical_gain is None:
        return "no_empirical_claim"
    if covariance_meaningful and practical_gain:
        return "main"
    if covariance_meaningful:
        return "secondary"
    return "package_capability_only"
