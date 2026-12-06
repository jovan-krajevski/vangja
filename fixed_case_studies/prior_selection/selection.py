"""The selection logic shared by the prior-selection driver and its tests.

The driver does the fitting; this module owns the *decisions* so they can be
unit-tested with fake tables (no sampling):

1. the prior-predictive **veto** (README step 2, ``utils`` documented
   thresholds: below 5 % coverage is too wide, above 95 % too tight; the
   30-60 % band is a diagnostic target, not a veto);
2. the **top-two** values taken from the screening table
   (``bayesian.top_values_from_table``), never the grid's first/last entry;
3. small-NUTS verification of the top two **plus the current anchor**, so the
   conservative 1-dse keep-current rule can actually be evaluated on the
   verification table;
4. the recommendation: NUTS table when it is non-empty, else the screening
   table with the fallback disclosed (``bayesian.recommend``); the threshold
   is measured in ``dse`` (standard errors of the elpd difference), not in
   raw elpd units;
5. the per-parameter Markdown report (``bayesian.write_selection_report``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fixed_case_studies.hyperparams import bayesian

# README step 2 (and ``utils.prior_predictive_coverage``'s docstring): a
# candidate whose prior predictive is almost entirely outside the plausible
# window is too wide; one that is almost entirely inside is too tight.  The
# 30-60 % band is a target, not a veto -- the multiplicative stocks model
# cannot reach it: the tables show the level prior drives coverage
# (intercept_sd 10->1 moves it 0.047->0.144) while delta_sd/slope_sd barely
# move it, so the veto cannot screen those two (REPORT.md, RV-011 item 4).
#
# Monte-Carlo precision (RV-009, methodologist item 3): ``coverage`` is a mean
# over ``bayesian.PPC_SAMPLES`` (400) prior-predictive draws, so its standard
# error at the 5 % floor is sqrt(p(1-p)/n) ~= 0.011.  A value within ~1 MC SE
# of a threshold is "at the threshold", not a precise rejection: the recorded
# stocks intercept_sd=10.0 coverage of 0.0473 is 0.0027 below COVERAGE_HARD_LOW
# (< 0.25 MC SE), so the veto there is a rounding-level call and the REPORT
# must say so.  The veto is never the decision source: a vetoed candidate is
# simply not fitted, and the small-NUTS table decides among the survivors.
COVERAGE_HARD_LOW = 0.05
COVERAGE_HARD_HIGH = 0.95
COVERAGE_TARGET = (0.30, 0.60)
COVERAGE_MC_SAMPLES = 400
COVERAGE_MC_SE_AT_FLOOR = 0.011


def coverage_veto(coverage: float) -> tuple[bool, str]:
    """Return ``(vetoed, reason)`` for one prior-predictive coverage value."""
    if not np.isfinite(coverage):
        return True, "coverage is not finite"
    if coverage < COVERAGE_HARD_LOW:
        return (
            True,
            f"prior predictive coverage {coverage:.3f} < 0.05: prior too wide",
        )
    if coverage > COVERAGE_HARD_HIGH:
        return (
            True,
            f"prior predictive coverage {coverage:.3f} > 0.95: prior too tight",
        )
    if coverage < COVERAGE_TARGET[0]:
        return False, f"coverage {coverage:.3f} below the 0.30-0.60 target (wide, not vetoed)"
    if coverage > COVERAGE_TARGET[1]:
        return False, f"coverage {coverage:.3f} above the 0.30-0.60 target (tight, not vetoed)"
    return False, f"coverage {coverage:.3f} inside the 0.30-0.60 target"


def annotate_coverage(table: pd.DataFrame, param: str) -> pd.DataFrame:
    """Add ``veto``/``veto_reason`` columns to a prior-predictive table."""
    out = table.copy()
    vetoes = [coverage_veto(float(c)) for c in out["coverage"]]
    out["veto"] = [v for v, _ in vetoes]
    out["veto_reason"] = [r for _, r in vetoes]
    # Keep the parameter column first for readability.
    cols = [param] + [c for c in out.columns if c != param]
    return out[cols]


def eligible_candidates(coverage_table: pd.DataFrame, param: str) -> list[float]:
    """Candidate values that survived the prior-predictive veto."""
    kept = coverage_table[~coverage_table["veto"]]
    return [float(v) for v in kept[param]]


def publish_table(table: pd.DataFrame) -> pd.DataFrame:
    """Drop the pseudo-BMA ``weight`` column from a cited LOO table.

    ``scoring.loo_table`` adds a pseudo-BMA weight whose Bayesian bootstrap
    treats every *pointwise* elpd entry as an independent observation.  The
    prior-selection screening concatenates pointwise elpd from overlapping
    monthly-origin windows on the same series, so those entries are
    pseudo-replicated; the weight is not used by any decision (the rule uses
    ``elpd``/``elpd_diff``/``dse`` only) and must not be published as if it
    were (RV-009 F4, methodologist item 4).

    Returns a copy without the column; a table that has no ``weight`` column
    is returned unchanged.
    """
    if "weight" not in table.columns:
        return table.copy()
    return table.drop(columns=["weight"]).copy()


def _same(a, b) -> bool:
    return bool(np.isclose(float(a), float(b)))


def verification_values(
    screening_table: pd.DataFrame,
    evidence: dict[str, bayesian.CandidateEvidence],
    current: float,
    eligible: list[float],
    k: int = 2,
) -> list[float]:
    """Top-``k`` from the screening table + the current value as an anchor.

    The top two are the candidates the workflow verifies with NUTS
    (``top_values_from_table`` keeps their original type).  The current value
    is appended when it is eligible and not already in the top two, because
    the conservative rule ("keep the current value unless the best beats it by
    more than 1 dse") can only be applied on a table that contains it.
    """
    values = [float(v) for v in bayesian.top_values_from_table(screening_table, evidence, k=k)]
    if any(_same(current, e) for e in eligible) and not any(
        _same(current, v) for v in values
    ):
        values.append(float(current))
    return values


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, (str, int)):
        return value
    return str(value)


def table_records(table: pd.DataFrame | None) -> list[dict] | None:
    if table is None:
        return None
    return [_jsonable(r) for r in table.to_dict(orient="records")]


@dataclass
class ParameterSelection:
    """One parameter's evidence plus the decision taken from it."""

    study: str
    param: str
    current: float
    recommended: float
    justification: str
    source_table: str  # "nuts_verification" | "advi_screening"
    top_values: list[float]
    verify_values: list[float]
    screening: pd.DataFrame
    verification: pd.DataFrame | None
    coverage: pd.DataFrame
    report_path: Path
    verification_error: str | None = None
    n_origins: int = 0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return _jsonable(
            {
                "param": self.param,
                "current": self.current,
                "recommended": self.recommended,
                "source_table": self.source_table,
                "top_values": self.top_values,
                "verify_values": self.verify_values,
                "justification": self.justification,
                "verification_error": self.verification_error,
                "n_origins": self.n_origins,
                "coverage": table_records(self.coverage),
                "screening": table_records(self.screening),
                "verification": table_records(self.verification),
                "report": str(self.report_path),
                **self.extra,
            }
        )


def select_parameter(
    *,
    study: str,
    param: str,
    current: float,
    coverage_table: pd.DataFrame,
    screening_table: pd.DataFrame,
    evidence: dict[str, bayesian.CandidateEvidence],
    verification_table: pd.DataFrame | None,
    verification_error: str | None,
    report_dir: Path,
    n_origins: int = 0,
    extra: dict | None = None,
) -> ParameterSelection:
    """Apply the frozen selection rule to one parameter's fitted tables.

    ``verification_table`` is preferred whenever it has rows; a failed/empty
    verification falls back to the ADVI screening table and the fallback is
    written into the justification, the per-parameter report and the
    machine-readable result (``source_table == "advi_screening"``).
    """
    if screening_table is None or screening_table.empty:
        raise RuntimeError(
            f"{study}:{param}: the ADVI screening table is empty; refusing to "
            "make a recommendation without a screening result"
        )
    top2 = [float(v) for v in bayesian.top_values_from_table(screening_table, evidence, k=2)]
    eligible = eligible_candidates(coverage_table, param)
    verify_values = verification_values(screening_table, evidence, current, eligible)

    verification = (
        verification_table
        if verification_table is not None and not verification_table.empty
        else None
    )
    if verification is not None:
        table = verification
        source = "nuts_verification"
        justification_extra = ""
    else:
        table = screening_table
        source = "advi_screening"
        reason = verification_error or "verification table was empty"
        justification_extra = (
            " [fallback: small-NUTS verification unavailable "
            f"({reason}); recommendation taken from the ADVI screening table]"
        )

    recommended, justification = bayesian.recommend(table, param, current)
    justification = justification + justification_extra

    extra_notes = {
        "source_table": source,
        "top_two_from_screening": top2,
        "verified_values": verify_values,
        "coverage_veto_rule": (
            f"veto only if coverage < {COVERAGE_HARD_LOW} or > "
            f"{COVERAGE_HARD_HIGH}; 0.30-0.60 is a diagnostic target"
        ),
        **(extra or {}),
    }
    report_path = bayesian.write_selection_report(
        report_dir,
        study=study,
        param=param,
        ppc_table=coverage_table,
        screening_table=screening_table,
        verification_table=verification,
        recommended=recommended,
        current=current,
        justification=justification,
        extra=extra_notes,
    )

    return ParameterSelection(
        study=study,
        param=param,
        current=float(current),
        recommended=float(recommended) if not isinstance(recommended, int) else recommended,
        justification=justification,
        source_table=source,
        top_values=top2,
        verify_values=verify_values,
        screening=screening_table,
        verification=verification,
        coverage=coverage_table,
        report_path=report_path,
        verification_error=verification_error,
        n_origins=n_origins,
        extra=extra_notes,
    )
