"""Fit-free dataset suitability gate for the next_loop benchmark.

The agent records these fields after screening an accepted/rejected candidate
dataset. This module is deterministic so the acceptance rule is consistent
across datasets and auditable in ``next_loop/results/<slug>/screening.json``.
No outcome/result information is accepted here by design.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MIN_UNITS = 30
MIN_ORIGINS_PER_UNIT = 2
MIN_CONTEXT_YEARS = 5.0
MIN_COVERAGE = 0.8

REQUIRED_BOOL_FIELDS = [
    "access_public",
    "licence_verified",
    "pair_semantics_ok",
    "multiple_origins_non_overlapping",
]

DEFAULT_THRESHOLDS = {
    "min_units": MIN_UNITS,
    "min_origins_per_unit": MIN_ORIGINS_PER_UNIT,
    "min_context_years": MIN_CONTEXT_YEARS,
    "min_coverage": MIN_COVERAGE,
}


def evaluate_suitability(record: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered fit-free gate to a screening record.

    Expected evidence fields (missing fields reject loudly):
      access_public: bool, licence_verified: bool, pair_semantics_ok: bool,
      multiple_origins_non_overlapping: bool, context_years: number,
      units_eligible: int, min_origins_per_unit: int, coverage: float [0,1].
    Optional ``budget_ok`` and ``structural_signal_ok`` default true.
    """
    reasons: list[str] = []
    warnings: list[str] = []

    for field in REQUIRED_BOOL_FIELDS:
        value = record.get(field)
        if value is not True:
            reasons.append(f"{field} is not true ({value!r})")
    for field in ("budget_ok", "structural_signal_ok"):
        if field in record and record.get(field) is not True:
            reasons.append(f"{field} is false ({record.get(field)!r})")

    context_years = record.get("context_years")
    if not isinstance(context_years, (int, float)) or isinstance(context_years, bool):
        reasons.append("context_years missing/non-numeric")
    elif float(context_years) < MIN_CONTEXT_YEARS:
        reasons.append(f"context_years {context_years} < {MIN_CONTEXT_YEARS}")

    units = record.get("units_eligible")
    if not isinstance(units, int) or isinstance(units, bool):
        reasons.append("units_eligible missing/non-integer")
    elif units < MIN_UNITS:
        reasons.append(f"units_eligible {units} < {MIN_UNITS}")

    origins = record.get("min_origins_per_unit")
    if not isinstance(origins, int) or isinstance(origins, bool):
        reasons.append("min_origins_per_unit missing/non-integer")
    elif origins < MIN_ORIGINS_PER_UNIT:
        reasons.append(f"min_origins_per_unit {origins} < {MIN_ORIGINS_PER_UNIT}")

    coverage = record.get("coverage")
    if not isinstance(coverage, (int, float)) or isinstance(coverage, bool):
        reasons.append("coverage missing/non-numeric")
    elif not (0.0 <= float(coverage) <= 1.0):
        reasons.append(f"coverage {coverage} outside [0,1]")
    elif float(coverage) < MIN_COVERAGE:
        reasons.append(f"coverage {coverage} < {MIN_COVERAGE}")

    # Descriptor evidence is optional but must be recorded for accepted datasets.
    descriptors = record.get("descriptors")
    if descriptors is None:
        warnings.append("descriptors not provided yet; record model-free descriptors before the first Vangja fit")
    elif not isinstance(descriptors, dict):
        reasons.append("descriptors must be an object if provided")

    rejected = bool(reasons)
    return {
        "accepted": not rejected,
        "reasons": reasons,
        "warnings": warnings,
        "thresholds": dict(DEFAULT_THRESHOLDS),
        "checked_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a fit-free dataset suitability record")
    parser.add_argument("record", help="path to screening JSON, or '-' for stdin")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    if args.record == "-":
        record = json.load(sys.stdin)
    else:
        record = json.loads(Path(args.record).read_text(encoding="utf-8"))
    result = evaluate_suitability(record)
    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        print("ACCEPTED" if result["accepted"] else "REJECTED")
        for reason in result["reasons"]:
            print(f"- {reason}")
        for warning in result["warnings"]:
            print(f"! {warning}")
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
