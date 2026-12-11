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

#: Pre-declared "meaningful covariance" rule (DESIGN.md §6).  Descriptive
#: thresholds, frozen before any marginal fit.
MEANINGFUL_MAX_ABS_OFFDIAG = 0.30
MEANINGFUL_MEDIAN_ABS_OFFDIAG = 0.10
#: At least half of the 24 origins must satisfy the per-origin rule for the
#: covariance leg to count as established; the full per-origin table is always
#: reported so a reader can apply another rule.
MIN_MEANINGFUL_ORIGIN_FRACTION = 0.5
#: Claiming *absence* of meaningful covariance ("package capability only") is
#: a stronger statement than claiming presence, so it needs most origins to
#: have a usable source (DESIGN.md §6).
MIN_SOURCES_USABLE_FRACTION = 0.75

#: The project's NUTS convergence gate (bayesian-workflow skill).  A source
#: whose posterior fails it is not a usable covariance estimate; its origin
#: cannot contribute to the covariance leg (DESIGN.md §6).
SOURCE_USABILITY_THRESHOLDS = {
    "max_r_hat": 1.01,
    "min_ess_bulk": 400.0,
    "min_ess_tail": 400.0,
    "min_bfmi": 0.3,
    "max_divergences": 0,
    "max_tree_depth_hits": 0,
}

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
    jointly_usable = set(joint_usable["series"]) & set(marginal_usable["series"])
    counts = {
        "origin": joint_origin,
        "seed": int(joint["seed"].iloc[0]),
        "n_joint_rows": len(joint),
        "n_marginal_rows": len(marginal),
        "n_joint_excluded": int(joint["excluded"].astype(bool).sum()),
        "n_marginal_excluded": int(marginal["excluded"].astype(bool).sum()),
        "n_joint_non_finite": int(
            (~np.isfinite(joint["rel_mae"].astype(float))).sum()
        ),
        "n_marginal_non_finite": int(
            (~np.isfinite(marginal["rel_mae"].astype(float))).sum()
        ),
        "n_paired": len(paired),
        "n_joint_only": len(set(joint_usable["series"]) - set(marginal_usable["series"])),
        "n_marginal_only": len(set(marginal_usable["series"]) - set(joint_usable["series"])),
        # A series usable in both arms that still did not pair would be a
        # join bug; the P1-3 report requires this to be 0 explicitly.
        "n_unexplained_unpaired": len(jointly_usable - set(paired["series"])),
    }
    return paired, counts


def _median_block(paired: pd.DataFrame) -> dict:
    values = paired[DIFF_COLUMN].astype(float)
    joint_median = float(paired["rel_mae_joint"].astype(float).median())
    marginal_median = float(paired["rel_mae_marginal"].astype(float).median())
    paired_median = float(values.median())
    return {
        "n_units": len(values),
        # The paired median difference and each arm's median Relative MAE (the
        # paper's primary aggregate) are both reported: median-of-differences
        # is not difference-of-medians, and the P1-3 text must not conflate
        # them (DESIGN.md §5).
        "median_joint_rel_mae_paired": joint_median,
        "median_marginal_rel_mae_paired": marginal_median,
        "aggregate_diff_paired_rel_mae": marginal_median - joint_median,
        "sign_agreement_paired_vs_aggregate": bool(
            np.sign(paired_median) == np.sign(marginal_median - joint_median)
        ),
        "median_diff_rel_mae": paired_median,
        "mean_diff_rel_mae": float(values.mean()),
        "q1_diff_rel_mae": float(values.quantile(0.25)),
        "q3_diff_rel_mae": float(values.quantile(0.75)),
        "prop_diff_gt_0": float((values > 0).mean()),
        "prop_abs_diff_gt_1e_3": float((values.abs() > 1e-3).mean()),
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
    bootstrap is the existing ``common.two_way_block_bootstrap``.  That
    function resamples **series and origin blocks as sets** (``isin``), not
    with multiplicity: with four half-year blocks only 15 distinct non-empty
    block subsets exist, and 365-day horizons still overlap across adjacent
    blocks.  The interval is therefore descriptive; ``prop_diff_lt_0`` is a
    share, never a p-value (DESIGN.md §5).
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
    twin_signs = {
        str(twin): float(np.sign(block["median_diff_rel_mae"]))
        for twin, block in by_twin.items()
    }
    nonzero_signs = {int(sign) for sign in twin_signs.values() if sign != 0}
    return {
        "diff_definition": "rel_mae(marginal) - rel_mae(joint); positive favours joint",
        "n_iter": int(n_iter),
        "seed": int(seed),
        "block_by": BOOTSTRAP_BLOCK_BY,
        "pooled": pooled,
        "by_twin": by_twin,
        "by_origin": by_origin,
        "twin_median_signs": twin_signs,
        "sign_disagreement_across_twins": bool(
            -1 in nonzero_signs and 1 in nonzero_signs
        ),
    }


def practical_forecasting_gain(summary: dict) -> bool:
    """Pre-declared descriptive rule: both per-twin paired medians > 0.

    This is not a significance test, it says nothing about calibration or
    robustness, and it does **not** change the PROTOCOL §8 outcome (DESIGN.md
    §7).  It only drives the descriptive wording; the size, the descriptive
    interval and the twin-pooled median (which double-counts each
    series x origin across the two twins) are reported beside it.
    """
    twins = [
        float(block["median_diff_rel_mae"])
        for block in summary["by_twin"].values()
    ]
    return bool(len(twins) == 2 and all(value > 0 for value in twins))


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
        "n_priors": len(payloads),
        "joint": _quantiles(joint_all),
        "per_variable": {
            name: _quantiles(np.concatenate(blocks) if blocks else np.empty(0))
            for name, blocks in sorted(per_variable.items())
        },
    }


def meaningful_covariance(quantiles: dict) -> bool:
    """The pre-declared per-origin descriptive "meaningful covariance" rule.

    Frozen before any marginal fit (DESIGN.md §6): the joint prior must have
    at least one off-diagonal ``|rho| >= 0.30`` **and** a median off-diagonal
    ``|rho| >= 0.10``.  Descriptive only; it is not a test, it is computed
    per origin, and it is gated on the source's convergence in
    :func:`per_origin_covariance`.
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


def source_is_usable(metrics: dict | None) -> bool:
    """The project's NUTS gate for a source posterior usable as covariance.

    Thresholds are the bayesian-workflow skill's: R-hat <= 1.01, ESS-bulk
    and ESS-tail >= 400, BFMI >= 0.3, zero divergences, zero max-tree-depth
    hits.  Missing diagnostics mean "not usable" rather than "pass".
    """
    if not metrics:
        return False
    try:
        return bool(
            float(metrics["max_r_hat"]) < SOURCE_USABILITY_THRESHOLDS["max_r_hat"]
            and float(metrics["min_ess_bulk"])
            > SOURCE_USABILITY_THRESHOLDS["min_ess_bulk"]
            and float(metrics["min_ess_tail"])
            > SOURCE_USABILITY_THRESHOLDS["min_ess_tail"]
            and float(metrics["min_bfmi"])
            > SOURCE_USABILITY_THRESHOLDS["min_bfmi"]
            and int(metrics["n_divergences"])
            <= SOURCE_USABILITY_THRESHOLDS["max_divergences"]
            and int(metrics["n_max_tree_depth_hits"])
            <= SOURCE_USABILITY_THRESHOLDS["max_tree_depth_hits"]
        )
    except (KeyError, TypeError, ValueError):
        return False


def per_origin_covariance(
    payloads_by_origin: dict[str, dict],
    diagnostics_by_origin: dict[str, dict | None],
    *,
    expected_origins: list[str] | None = None,
) -> dict:
    """Per-origin covariance evidence and the pre-declared aggregate rule.

    One payload per origin is required: the two finalists transfer the same
    source variables from the same cached source, so their joint prior
    matrices are identical at an origin (the design verifies this); using one
    per origin avoids double-counting the same posterior.  An origin counts
    as meaningful only if the source passes the convergence gate **and** the
    per-origin correlation rule holds.  The covariance leg is established
    when at least ``MIN_MEANINGFUL_ORIGIN_FRACTION`` of origins qualify; the
    full per-origin table is returned either way.
    """
    if expected_origins is None:
        # The frozen denominator is the 24 confirmation origins.  A caller
        # cannot shrink it by passing fewer payloads: the rule is "12 of the
        # 24", not "half of whatever was found" (DESIGN.md §6; critic N1).
        from fixed_case_studies.covariance_comparison import config as _config

        expected_origins = _config.origins()
    expected = list(dict.fromkeys(expected_origins))
    missing = sorted(set(expected) - set(payloads_by_origin))
    extra = sorted(set(payloads_by_origin) - set(expected))
    if missing or extra:
        raise ValueError(
            "covariance summary must use the frozen origin set: "
            f"missing={missing} extra={extra}"
        )
    origins = sorted(expected)
    per_origin: dict[str, dict] = {}
    usable_count = 0
    meaningful_count = 0
    for origin in origins:
        quantiles = prior_correlation_quantiles([payloads_by_origin[origin]])
        usable = source_is_usable(diagnostics_by_origin.get(origin))
        rule = meaningful_covariance(quantiles)
        usable_count += int(usable)
        meaningful_count += int(usable and rule)
        joint = quantiles["joint"]
        per_origin[origin] = {
            "source_usable": usable,
            "max_abs_offdiag": joint["max_abs_offdiag"],
            "median_abs_offdiag": joint["median_abs_offdiag"],
            "n_pairs": joint["n_pairs"],
            "per_origin_rule_holds": rule,
            "counts_toward_covariance": bool(usable and rule),
        }
    n_origins = len(origins)
    pooled = prior_correlation_quantiles(
        [payloads_by_origin[origin] for origin in origins]
    )["joint"]
    fraction_usable = usable_count / n_origins
    fraction_meaningful = meaningful_count / n_origins
    return {
        "expected_origins": origins,
        "n_origins": n_origins,
        "n_sources_usable": int(usable_count),
        "n_origins_meaningful": int(meaningful_count),
        "fraction_sources_usable": float(fraction_usable),
        "fraction_origins_meaningful": float(fraction_meaningful),
        "min_sources_usable_fraction": float(MIN_SOURCES_USABLE_FRACTION),
        "min_meaningful_origin_fraction": float(MIN_MEANINGFUL_ORIGIN_FRACTION),
        "covariance_usable": bool(
            fraction_usable >= MIN_SOURCES_USABLE_FRACTION
        ),
        # A meaningful-correlation bit cannot be true when the leg is not
        # usable: the absence/presence claims both need a usable source set.
        "covariance_meaningful": bool(
            fraction_usable >= MIN_SOURCES_USABLE_FRACTION
            and fraction_meaningful >= MIN_MEANINGFUL_ORIGIN_FRACTION
        ),
        "pooled_joint_quantiles": pooled,
        "per_origin": per_origin,
        "source_usability_thresholds": dict(SOURCE_USABILITY_THRESHOLDS),
        "rule": (
            "per origin: source passes R-hat/ESS/BFMI/divergence/tree-depth "
            "gate AND joint prior has max |rho| >= 0.30 AND median |rho| >= "
            "0.10; usable when >= 75% of the 24 origins have a usable source; "
            "meaningful when >= 50% satisfy the per-origin rule; descriptive, "
            "not a hypothesis test"
        ),
    }


def classify(
    *,
    comparison_performed: bool = True,
    covariance_usable: bool | None = None,
    covariance_meaningful: bool | None = None,
    main_supported: bool = False,
) -> str:
    """Map the pre-declared evidence bits to a PROTOCOL §8 outcome.

    This run cannot reach **main**: it has MAP targets only, so calibration
    and robustness are untested, and the individual-pooling twin carries a
    prior-width confound that prevents attributing a point-forecast gain to
    covariance alone.  ``main_supported=True`` is reserved for a future
    design that isolates covariance and supplies calibration/robustness
    evidence; P1-3 must not pass it.

    The covariance leg is mandatory for any covariance row: if the sources
    fail the convergence gate the outcome is ``no_empirical_claim`` (the
    comparison was performed but no covariance claim is made), not
    "package capability only" (which would assert that covariance adds no
    value).  The returned string is the canonical key;
    ``CLASSIFICATION_LABELS[key]`` is the paper-facing wording quoted in
    DESIGN.md §7.
    """
    if not comparison_performed:
        return "no_empirical_claim"
    if covariance_usable is None or covariance_meaningful is None:
        return "no_empirical_claim"
    if not covariance_usable:
        return "no_empirical_claim"
    if not covariance_meaningful:
        return "package_capability_only"
    if main_supported:
        return "main"
    return "secondary"
