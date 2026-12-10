"""Coverage guard for ``fixed_case_studies/READINESS_AUDIT.md`` (T-019 / B-09).

The audit is a committed document, so this test is its machine-checkable
coverage pin: every P0/P1 plan item, the eight §5.3 readiness branches and the
S0/S1 finding set must appear exactly once, with a legal status, a non-empty
evidence cell and (for an open/partial row) a non-empty next action.

The S0/S1 ids below are literals on purpose.  ``.pi/state/`` is gitignored and
absent from a clone, so the test cannot re-read the ledger at test time.  The
set was observed at base ``78439e4efd5315a2236203ec8020dbb64940d182`` in
``.pi/state/FINDINGS.jsonl`` (30 records; six distinct S0/S1 ids across nine
records, because F-006 is recorded four times).  A clone can still run this
test: it only reads the committed report.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "fixed_case_studies" / "READINESS_AUDIT.md"

BASE_SHA = "78439e4efd5315a2236203ec8020dbb64940d182"

P0_IDS = [f"P0-{i}" for i in range(1, 19)]
P1_IDS = [f"P1-{i}" for i in range(1, 12)]

# The eight branch ids are the ids in .pi/rubrics/readiness.json, which is the
# machine form of plan/02_ARCHITECTURE.md §5.3.
RUBRIC_BRANCHES = {
    "findings_closed": "S0/S1",
    "plan_items_closed": "P0/P1",
    "confirmation_complete": "Confirmation",
    "baselines_identical": "Baselines",
    "uncertainty": "calibration",
    "reproducibility": "make verify",
    "environment": "Environment",
    "limitations": "limitation",
}

# Observed at BASE_SHA in .pi/state/FINDINGS.jsonl; see the module docstring.
S0_S1_IDS = ["F-001", "F-003", "F-005", "F-006", "F-007", "F-013"]

LANE_D_BUNDLES = [
    "fixed_case_studies/confirmation/",
    "fixed_case_studies/mechanism/",
    "fixed_case_studies/prior_selection/",
    "PROGRESS.md",
    "fixed_case_studies/DEVICE_BENCHMARK.md",
]


def _cells(line: str) -> list[str]:
    """Split a Markdown table row into stripped cells (no embedded pipes)."""
    stripped = line.strip()
    assert stripped.startswith("|") and stripped.endswith("|"), line
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _read() -> str:
    assert AUDIT.exists(), f"missing audit document: {AUDIT}"
    return AUDIT.read_text(encoding="utf-8")


def _rows(text: str, ids: set[str], width: int) -> dict[str, list[str]]:
    """Return the unique table row for each id in ``ids``."""
    found: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = _cells(line)
        row_id = cells[0].strip().strip("`")
        if len(cells) != width or row_id not in ids:
            continue
        assert row_id not in found, f"duplicate row for {row_id}"
        found[row_id] = cells
    missing = sorted(ids - set(found))
    assert not missing, f"missing rows: {missing}"
    unexpected = sorted(set(found) - ids)
    assert not unexpected, f"unexpected rows: {unexpected}"
    return found


def _status_rows(rows: dict[str, list[str]], status_col: int = 2) -> dict[str, str]:
    statuses: dict[str, str] = {}
    for row_id, cells in rows.items():
        status = cells[status_col].strip().lower()
        assert status in {"closed", "partial", "open"}, (
            f"{row_id} has illegal status {cells[status_col]!r}"
        )
        assert cells[3].strip(), f"{row_id} has an empty evidence cell"
        next_action = cells[-1].strip()
        assert next_action, f"{row_id} has an empty next-action cell"
        if status != "closed":
            assert next_action.lower() not in {"", "-", "--", "—", "none", "n/a"}, (
                f"{row_id} is {status} but has no next action"
            )
        statuses[row_id] = status
    return statuses


def _count(statuses: dict[str, str]) -> str:
    return "/".join(
        str(sum(1 for value in statuses.values() if value == key))
        for key in ("closed", "partial", "open")
    )


def test_p0_rows_cover_all_eighteen_items() -> None:
    text = _read()
    rows = _rows(text, set(P0_IDS), width=5)
    statuses = _status_rows(rows)
    assert len(rows) == 18
    assert _count(statuses) == "14/4/0"


def test_p1_rows_cover_all_eleven_items() -> None:
    text = _read()
    rows = _rows(text, set(P1_IDS), width=6)
    statuses = _status_rows(rows)
    assert len(rows) == 11
    assert _count(statuses) == "1/8/2"


def test_rubric_rows_cover_the_eight_branches() -> None:
    text = _read()
    rows = _rows(text, set(RUBRIC_BRANCHES), width=5)
    statuses = _status_rows(rows)
    assert len(rows) == 8
    assert _count(statuses) == "0/4/4"
    for branch, keyword in RUBRIC_BRANCHES.items():
        assert keyword in rows[branch][1], (
            f"{branch} branch text does not contain {keyword!r}"
        )


def test_s0_s1_rows_are_pinned_and_have_closure_evidence() -> None:
    text = _read()
    rows = _rows(text, set(S0_S1_IDS), width=6)
    assert len(rows) == 6
    for finding_id, cells in rows.items():
        severity = cells[1].upper()
        assert severity in {"S0", "S1"}, f"{finding_id} has severity {severity!r}"
        closure = cells[3].strip().lower()
        assert closure in {"closed", "partial", "open"}, (
            f"{finding_id} has illegal closure status {cells[3]!r}"
        )
        assert cells[4].strip(), f"{finding_id} has no closing evidence"
        waiver = cells[5].strip().lower()
        assert waiver.startswith(("yes", "no", "unknown")), (
            f"{finding_id} has an ambiguous waiver cell {cells[5]!r}"
        )
    statuses = {row_id: cells[3].lower() for row_id, cells in rows.items()}
    assert _count(statuses) == "4/2/0"


def test_lane_d_maps_the_five_committed_bundles() -> None:
    text = _read()
    rows = _rows(text, set(LANE_D_BUNDLES), width=4)
    assert len(rows) == 5
    for bundle, cells in rows.items():
        assert cells[1].strip(), f"{bundle} has no manifest/sha cell"
        assert cells[2].strip(), f"{bundle} has no supported-claims cell"
        assert cells[3].strip(), f"{bundle} has no cannot-support cell"
    assert "paper/" in text
    assert "not a claims registry" in text.lower()


def test_header_counts_match_the_tables_and_f026_is_cited() -> None:
    text = _read()
    flat = " ".join(text.split())
    assert BASE_SHA in text
    assert "Read-only" in text or "read-only" in text
    assert "F-026" in text
    assert "Human decisions required" in text
    assert "Lane A" in text and "Lane B" in text and "Lane C" in text and "Lane D" in text
    # The header's counts must be the counts the tables actually have.
    assert (
        "P0 18 = 14 closed / 4 partial / 0 open; "
        "P1 11 = 1 / 8 / 2; "
        "rubric 8 = 0 / 4 / 4; "
        "S0/S1 6 = 4 / 2 / 0; Lane D 5 bundles."
    ) in flat
    # Guard against a stray non-breaking or double-space drift in the header.
    assert re.search(r"P0 18 = \d+ closed / \d+ partial / \d+ open", flat)
