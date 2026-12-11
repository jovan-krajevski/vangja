"""Re-audit (B-03 / T-010) regression tests for the historical S1 findings.

The re-audit bundle lives in ``fixed_case_studies/reaudit/``.  Every fixed row
of ``FINDING_STATUS.json`` cites a test node that is executed at the PR head;
this module contains the targeted tests added for rows that had no
discriminating test before, plus the structural check that keeps the table and
the evidence cover exact.

The structural test intentionally fails if a row is dropped: the 27 master S1
IDs of ``Vangja-project/audit/FINDINGS.md`` §A.1 are listed here literally.
"""

from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "fixed_case_studies" / "reaudit"

MASTER_S1_IDS = [
    "WS-M-001",
    "WS-M-002",
    "WS-M-003",
    "WS-M-004",
    "WS-M-005",
    "WS-M-006",
    "WS-M-007",
    "WS-S-001",
    "WS-S-002",
    "WS-S-003",
    "WS-S-005",
    "WS-S-006",
    "WS-S-007",
    "WS-S-008",
    "WS-S-010",
    "WS-S-012",
    "WS-D-001",
    "WS-I-002",
    "WS-I-011",
    "WS-R-001",
    "WS-R-003",
    "WS-R-004",
    "WS-R-005",
    "WS-R-009",
    "WS-R-014",
    "WS-R-015",
    "WS-H-001",
]
FIX_CLAIM_IDS = [
    "F-4",
    "F-5",
    "F-6",
    "F-7",
    "F-9",
    "F-11",
    "P0-10",
    "P0-13",
    "P0-16",
]
STATUSES = {"fixed", "still-open", "refuted", "retired"}
# Routed rows are explicit out-of-scope residues; every one needs a waiver.
DISPOSITIONS = {
    "closed:T-010",
    "routed:B-05",
    "routed:B-07",
    "routed:B-10",
    "human-gate",
}


def _status_table() -> dict:
    path = BUNDLE / "FINDING_STATUS.json"
    assert path.exists(), f"missing re-audit bundle table: {path}"
    return json.loads(path.read_text())


def _fix_claims() -> dict:
    path = BUNDLE / "FIX_CLAIMS.json"
    assert path.exists(), f"missing re-audit fix-claims table: {path}"
    return json.loads(path.read_text())


def _test_node_exists(node: str) -> bool:
    """Return True when ``path::Class::name`` exists in the test file."""
    node = re.sub(r"\[.*\]$", "", node.strip())
    parts = node.split("::")
    path, names = ROOT / parts[0], parts[1:]
    if not path.exists():
        return False
    tree = ast.parse(path.read_text())
    body = tree.body
    if len(names) == 1:
        return any(
            (
                isinstance(item, ast.FunctionDef)
                or isinstance(item, ast.ClassDef)
            )
            and item.name == names[0]
            for item in body
        )
    if len(names) == 2:
        for item in body:
            if isinstance(item, ast.ClassDef) and item.name == names[0]:
                return any(
                    isinstance(sub, ast.FunctionDef) and sub.name == names[1]
                    for sub in item.body
                )
    return False


def test_status_table_covers_every_master_s1():
    """Exactly the 27 master S1 IDs, one row each, with complete evidence."""
    table = _status_table()
    rows = table["findings"]
    ids = [row["id"] for row in rows]

    assert len(ids) == 27, f"expected 27 rows, got {len(ids)}"
    assert len(set(ids)) == 27, "duplicate finding id in the status table"
    assert set(ids) == set(MASTER_S1_IDS), (
        f"missing={sorted(set(MASTER_S1_IDS) - set(ids))} "
        f"extra={sorted(set(ids) - set(MASTER_S1_IDS))}"
    )

    for row in rows:
        for field in (
            "id",
            "title",
            "status",
            "command",
            "output_file",
            "test",
            "disposition",
            "notes",
        ):
            assert field in row, f"{row.get('id')}: missing field {field}"
        assert row["status"] in STATUSES, row["id"]
        assert row["disposition"] in DISPOSITIONS, row["id"]
        assert str(row["command"]).strip(), row["id"]
        assert str(row["disposition"]).strip(), row["id"]
        assert str(row["title"]).strip(), row["id"]
        assert str(row["notes"]).strip(), row["id"]

        evidence = BUNDLE / row["output_file"]
        assert evidence.exists(), f"{row['id']}: missing {evidence}"
        assert evidence.stat().st_size > 0, f"{row['id']}: empty {evidence}"
        text = evidence.read_text()
        assert text.startswith("# finding:"), row["id"]
        assert "# command:" in text, f"{row['id']}: evidence has no command header"
        assert "# exit_code:" in text, f"{row['id']}: evidence has no exit code"

        if row["status"] == "fixed":
            assert row["test"].strip(), f"{row['id']}: fixed row has no test"
            assert _test_node_exists(row["test"]), (
                f"{row['id']}: cited test does not exist: {row['test']}"
            )
            assert row.get("fix_commit", "").strip(), (
                f"{row['id']}: fixed row has no fix commit"
            )
            assert row.get("historical_line", "").strip(), (
                f"{row['id']}: fixed row has no historical line"
            )
            assert row.get("fix_command", "").strip(), (
                f"{row['id']}: fixed row has no git log -S derivation"
            )
            assert row.get("discrimination", "").strip(), (
                f"{row['id']}: fixed row does not say how the test discriminates"
            )
            assert "git log -S" in row["fix_command"], row["id"]
            assert "# exit_code: 0" in text, (
                f"{row['id']}: fixed-row command did not exit 0"
            )
            # RV-012 R2: the raw git log -S output is in the evidence and the
            # recorded fix commit is one of the commits it returns.
            assert "# --- fix derivation (git log -S) ---" in text, (
                f"{row['id']}: evidence has no fix derivation block"
            )
            derivation = text.split("# --- fix derivation (git log -S) ---", 1)[1]
            assert row["fix_commit"] in derivation, (
                f"{row['id']}: fix commit {row['fix_commit']} is not in the "
                f"git log -S output"
            )


def test_fix_claims_table_covers_all_nine_rows():
    """The secondary README §2 table covers all nine claims with evidence."""
    table = _fix_claims()
    rows = table["claims"]
    ids = [row["id"] for row in rows]
    assert len(ids) == 9, f"expected 9 rows, got {len(ids)}"
    assert set(ids) == set(FIX_CLAIM_IDS)
    for row in rows:
        assert row["verdict"] in {"supported", "corrected"}
        assert str(row["command"]).strip(), row["id"]
        assert str(row["observed"]).strip(), row["id"]
        assert row.get("fix_command", "").strip(), (
            f"{row['id']}: fix claim has no git log -S derivation"
        )
        assert row.get("fix_commit", "").strip(), row["id"]
        evidence = BUNDLE / row["output_file"]
        assert evidence.exists(), f"{row['id']}: missing {evidence}"
        assert evidence.stat().st_size > 0, f"{row['id']}: empty {evidence}"
        text = evidence.read_text()
        assert "# --- fix derivation (git log -S) ---" in text, row["id"]
        assert row["fix_commit"] in text.split(
            "# --- fix derivation (git log -S) ---", 1
        )[1], row["id"]
        if row["verdict"] == "supported" and row.get("test"):
            assert _test_node_exists(row["test"]), row["id"]


def test_census_matches_the_rows_and_has_no_unaccounted_entry():
    """The census is derived from the rows and leaves nothing unaccounted."""
    table = _status_table()
    rows = table["findings"]
    counts = {status: 0 for status in STATUSES}
    for row in rows:
        counts[row["status"]] += 1
    assert table["status_counts"] == counts
    assert table["unaccounted"] == 0
    # RV-012 R1: WS-R-015's price half is not fixed; the reviewed census is
    # 15 fixed + 0 refuted + 0 retired + 12 still-open, 13 routed.
    assert counts == {
        "fixed": 15,
        "refuted": 0,
        "retired": 0,
        "still-open": 12,
    }, counts
    assert table["routed_count"] == 13


def test_r015_is_still_open_because_prices_are_not_archived():
    """WS-R-015: the Wikipedia half is fixed, the yfinance half is still open.

    RV-012 R1: no price snapshot is committed, so a fresh clone refetches live
    data and the revisable-snapshot defect recurs at HEAD.  This test fails if
    the row is re-labelled fixed without an archival price snapshot.
    """
    import subprocess

    table = _status_table()
    row = next(item for item in table["findings"] if item["id"] == "WS-R-015")
    assert row["status"] == "still-open", row["status"]
    assert row["disposition"] == "routed:B-07"
    assert "price" in row["notes"].lower()
    tree = subprocess.run(
        ["git", "ls-tree", "HEAD", "fixed_case_studies/stocks/data/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert tree.returncode == 0
    assert tree.stdout.strip() == "", (
        "a committed stock price snapshot now exists; WS-R-015 no longer has "
        "an open price half and the row must be re-audited"
    )
    ignored = subprocess.run(
        ["git", "check-ignore", "fixed_case_studies/stocks/data/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert ignored.returncode == 0, "stocks/data/ is no longer gitignored"


def test_audited_code_is_unchanged_since_generation():
    """Freshness is per cited path now, not a global file-touch pin (F-013).

    Still covered here:

    * ``CITATIONS.json`` declares every one of the 27 rows and 9 fix claims,
      names the same audited head as ``MANIFEST.json``, and is sealed into
      ``MANIFEST.files`` and ``SHA256SUMS`` (the bundle's fixed point);
    * ``test_cited_paths_are_unchanged_since_generation`` compares every
      recorded digest with the current bytes without running a command;
    * ``run_audit.py --check`` still replays every row command at the head and
      compares the recorded output window (opt-in: the ~95 s replay is
      deliberately not part of this suite).  A row whose command truncates its
      own output (e.g. ``| head -20``) is covered by the citation pin over that
      row's search space, not by the truncated replay window.  WS-I-011 no
      longer truncates: its command keeps the full ``LC_ALL=C sort``ed match
      set so the replay window does not depend on readdir order (RV-032-F2).

    Deliberately NOT covered:

    * a path that no row cites and that changes without changing any replayed
      command's output window.  Such a path is caught only by the opt-in
      replay, and only when it does change a window.  ``tests/conftest.py``
      was exactly that case and is now cited by every id whose command runs
      pytest (ADR D-026).  The previous global ``git diff --name-only <audited_sha>..HEAD``
      pin was retired because it forced a mechanical 43-file regeneration on
      every PR that edited any non-reaudit path (F-013; ADR D-019/D-020
      supersedes D-015's regeneration convention only for future PRs that
      touch no cited path).
    """
    citations = json.loads((BUNDLE / "CITATIONS.json").read_text())
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    expected = set(MASTER_S1_IDS) | set(FIX_CLAIM_IDS)
    assert citations["schema"] == "vangja-reaudit-citations/1"
    assert citations["audited_sha"] == manifest["head_sha"]
    assert set(citations["citations"]) == expected
    assert all(paths for paths in citations["citations"].values())
    manifest_files = {item["path"] for item in manifest["files"]}
    assert "fixed_case_studies/reaudit/CITATIONS.json" in manifest_files
    sums = (BUNDLE / "SHA256SUMS").read_text()
    assert "  fixed_case_studies/reaudit/CITATIONS.json" in sums


def test_cited_paths_are_unchanged_since_generation():
    """Every cited row/claim path still has the bytes recorded at generation.

    This is the F-013 replacement for the global file-touch pin.  It hashes the
    exact paths declared in ``run_audit.py`` and recorded in ``CITATIONS.json``,
    with no audit command executed.  A one-byte change in any cited path reds
    it; uncited paths are deliberately excluded (see the ADR).
    """
    import hashlib

    payload = json.loads((BUNDLE / "CITATIONS.json").read_text())
    expected = set(MASTER_S1_IDS) | set(FIX_CLAIM_IDS)
    assert set(payload["citations"]) == expected
    checked = 0
    for finding_id, paths in payload["citations"].items():
        assert paths, f"{finding_id}: no cited paths"
        for rel, recorded in paths.items():
            path = ROOT / rel
            assert path.is_file(), f"{finding_id}: cited path is missing: {rel}"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == recorded, (
                f"{finding_id}: cited path changed since generation: {rel}"
            )
            checked += 1
    assert checked > 0


def test_pytest_rows_cite_the_conftest_wrapper():
    """Every id whose command runs pytest also cites ``tests/conftest.py``.

    An autouse fixture or a warning filter in conftest changes the captured
    pytest window without touching the named test file, so it is an input of
    those commands and belongs in the pin (RV-032 critic round 3).
    """
    module = _run_audit_module()
    payload = json.loads((BUNDLE / "CITATIONS.json").read_text())
    ids = {
        row["id"] for row in module.ROWS if "pytest" in row["command"]
    } | {
        claim["id"]
        for claim in module.FIX_CLAIMS
        if "pytest" in claim["command"]
    }
    assert len(ids) >= 30
    for finding_id in ids:
        assert "tests/conftest.py" in module.CITATIONS[finding_id], finding_id
        assert "tests/conftest.py" in payload["citations"][finding_id], finding_id
    # The file really exists and is pinned by digest, not only by name.
    assert (ROOT / "tests" / "conftest.py").is_file()


def test_citations_cover_every_row_and_fix_claim():
    """All 36 ids are present and run_audit.CITATIONS matches the JSON."""
    payload = json.loads((BUNDLE / "CITATIONS.json").read_text())
    expected = set(MASTER_S1_IDS) | set(FIX_CLAIM_IDS)
    assert set(payload["citations"]) == expected
    module = _run_audit_module()
    assert set(module.CITATIONS) == expected
    for finding_id, paths in payload["citations"].items():
        assert set(module.CITATIONS[finding_id]) == set(paths), finding_id
    counts = {
        finding_id: len(paths)
        for finding_id, paths in payload["citations"].items()
    }
    assert len(counts) == 36
    assert all(count > 0 for count in counts.values())
    print(json.dumps(counts, indent=2, sort_keys=True))


def test_i011_citations_cover_the_negative_search_space():
    """WS-I-011's citation set covers the search space its row command scans.

    The row's grep scans the roots/include/exclude constants in run_audit.py;
    the citation set must cover that whole space, and adding or removing a
    study ``.py`` file must red this test until the bundle is regenerated.  A
    green result proves the pinned bytes are unchanged since adjudication; it
    does not re-prove the semantic absence of a Prophet benchmark.  No audit
    command is run.
    """
    module = _run_audit_module()
    # Freeze the search-space width independently of the shared constants: a
    # future narrowing of the constants must red this test, not silently
    # shrink the pin and the command together.
    assert module.I011_SEARCH_ROOTS == ("fixed_case_studies", "case_studies")
    assert module.I011_SEARCH_INCLUDE == "*.py"
    assert module.I011_SEARCH_EXCLUDE == "reaudit"
    # The replay window must not depend on readdir order (RV-032-F2): the row
    # command sorts its complete match set instead of truncating it, so the
    # recorded window is the same in every checkout of the same commit.
    command = next(
        row["command"] for row in module.ROWS if row["id"] == "WS-I-011"
    )
    search = next(
        segment
        for segment in command.split("echo '---'")
        if "perf_counter" in segment
    )
    assert search.rstrip().endswith("| LC_ALL=C sort;")
    assert "head" not in search
    payload = json.loads((BUNDLE / "CITATIONS.json").read_text())
    cited = set(payload["citations"]["WS-I-011"])
    scanned = {
        path.relative_to(ROOT).as_posix()
        for root_name in module.I011_SEARCH_ROOTS
        for path in (ROOT / root_name).rglob(module.I011_SEARCH_INCLUDE)
        if module.I011_SEARCH_EXCLUDE not in path.parts
    }
    assert "README.md" in cited
    assert cited - {"README.md"} == scanned
    assert len(scanned) > 0


def _run_audit_module():
    """Load ``fixed_case_studies/reaudit/run_audit.py`` without running it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "reaudit_run_audit_for_tests", BUNDLE / "run_audit.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_replay_normalization_is_symmetric_and_keeps_substance():
    """Volatile-only differences normalize away; substantive ones do not."""
    module = _run_audit_module()
    roots = (
        "/home/author/.pi/state/worktrees/T-017",
        "/home/checkout/.pi/state/worktrees/T-018",
    )
    recorded = (
        "rootdir: /home/author/.pi/state/worktrees/T-017\n"
        "platform linux -- Python 3.14.7, pytest-9.1.1, pluggy-1.6.0\n"
        "plugins: cov-7.1.0, zarr-3.3.0\n"
        "============================== 1 passed in 9.32s ==============================\n"
        "  /home/author/.pi/state/worktrees/T-017/.venv/lib/python3.14/"
        "site-packages/arviz_stats/base/diagnostics.py:313: RuntimeWarning: invalid value\n"
        "70:def _mcmc_diagnostics(trace: az.InferenceData) -> dict:\n"
        "generated_at: 2026-12-09T13:00:00+00:00\n"
        "branch: work/T-017-b11-provenance-gate\n"
    )
    live = (
        "rootdir: /home/checkout/.pi/state/worktrees/T-018\n"
        "platform linux -- Python 3.13.4, pytest-9.1.1, pluggy-1.6.0\n"
        "plugins: zarr-3.3.0, cov-7.1.0\n"
        "============================== 1 passed in 10.02s ==============================\n"
        "  /home/checkout/.pi/state/worktrees/T-018/.venv/lib/python3.13/"
        "site-packages/arviz_stats/base/diagnostics.py:313: RuntimeWarning: invalid value\n"
        "70:def _mcmc_diagnostics(trace: az.InferenceData) -> dict:\n"
        "generated_at: 2026-12-10T01:02:03+00:00\n"
        "branch: work/T-018-reaudit-freshness\n"
    )
    # (i) a volatile-only change does not differentiate, in either direction.
    assert module._normalize(recorded, roots) == module._normalize(live, roots)
    assert module._normalize(live, roots) == module._normalize(recorded, roots)
    # (ii) a changed substantive token (text or number) still differences.
    changed_text = live.replace("70:def", "71:def")
    assert module._normalize(recorded, roots) != module._normalize(
        changed_text, roots
    )
    changed_number = live.replace("313:", "314:")
    assert module._normalize(recorded, roots) != module._normalize(
        changed_number, roots
    )
    # A changed pytest/pluggy version is substance, not a volatile token.
    assert module._normalize(recorded, roots) != module._normalize(
        live.replace("pytest-9.1.1", "pytest-9.2.0"), roots
    )
    # A plugin whose version changed, or that is added/removed, is substance.
    assert module._normalize(recorded, roots) != module._normalize(
        live.replace("zarr-3.3.0", "zarr-3.4.0"), roots
    )
    assert module._normalize(recorded, roots) != module._normalize(
        live.replace("plugins: zarr-3.3.0, cov-7.1.0", "plugins: zarr-3.3.0"), roots
    )
    assert module._normalize(recorded, roots) != module._normalize(
        live.replace(
            "plugins: zarr-3.3.0, cov-7.1.0",
            "plugins: cov-7.1.0, zarr-3.3.0, anyio-4.9.0",
        ),
        roots,
    )


def test_replay_normalization_sorts_the_pytest_plugin_line_symmetrically():
    """Only plugin order is normalized; the token set and versions are substance.

    pytest prints ``plugins:`` in entry-point registration order, which follows
    the environment's install/readdir order and differs between two
    independently created virtualenvs of the same commit (RV-032-F1).  The
    normalization sorts the tokens on the recorded and the live side alike.
    """
    module = _run_audit_module()
    a = "plugins: cov-7.1.0, zarr-3.3.0\n"
    b = "plugins: zarr-3.3.0, cov-7.1.0\n"
    assert module._normalize(a) == module._normalize(b)
    assert module._normalize(a) == module._normalize(a)
    # Symmetric: sorting is the same transformation from either direction.
    assert module._normalize(b) == module._normalize(a)
    # Added, removed or upgraded plugin => still a DIFF.
    assert module._normalize(a) != module._normalize(
        "plugins: cov-7.1.0, zarr-3.3.0, numpyro-0.19.0\n"
    )
    assert module._normalize(a) != module._normalize("plugins: cov-7.1.0\n")
    assert module._normalize(a) != module._normalize(
        "plugins: cov-7.2.0, zarr-3.3.0\n"
    )
    # A single plugin is already sorted and keeps its bytes.
    assert module._normalize("plugins: cov-7.1.0") == "plugins: cov-7.1.0"
    # The bundle's own plugin line normalizes to the sorted form.  This asserts
    # the property, not the environment's plugin list: a regeneration from a
    # differently ordered virtualenv must not red this test (the previous
    # version pinned `cov, zarr` and did exactly that).
    real = (BUNDLE / "evidence" / "WS-M-001.txt").read_text()
    line = next(
        item for item in real.splitlines() if item.startswith("plugins: ")
    )
    normalized = module._normalize(line)
    tokens = normalized[len("plugins: ") :].split(", ")
    assert tokens == sorted(tokens)
    assert sorted(module._plugins_of(line)) == tokens


def test_replay_normalization_on_a_real_row():
    """The recorded WS-S-007 row replays across checkouts; a line change differs."""
    module = _run_audit_module()
    text = (BUNDLE / "evidence" / "WS-S-007.txt").read_text()
    recorded_cwd = module._recorded_cwd(text)
    assert recorded_cwd
    body = module._evidence_body(text)
    roots = (recorded_cwd, str(ROOT))
    live = body.replace(recorded_cwd, str(ROOT))
    live = re.sub(r"in \d+\.\d+s", "in 10.02s", live)
    # Simulate an independently created virtualenv of the same commit, which
    # prints the same plugins in a different registration order.
    plugin_line = next(
        item for item in live.splitlines() if item.startswith("plugins: ")
    )
    reordered = "plugins: " + ", ".join(reversed(module._plugins_of(plugin_line)))
    live = live.replace(plugin_line, reordered)
    assert module._normalize(body, roots) == module._normalize(live, roots)
    # Removing the plugin-token sort must red this real-row comparison.
    original = module._sorted_plugin_tokens
    module._sorted_plugin_tokens = lambda match: match.group(0)
    try:
        assert module._normalize(body, roots) != module._normalize(live, roots)
    finally:
        module._sorted_plugin_tokens = original
    # Take the cited line number from the current bundle instead of pinning
    # one: an authorized regeneration (T-020/AC 12) moves the excerpt when the
    # cited file changes above it, and the assertion is that *any* cited line
    # change survives normalization, not that the line is 70.
    match = re.search(r"^(\d+):def _mcmc_diagnostics", body, re.MULTILINE)
    assert match, "the WS-S-007 evidence must cite def _mcmc_diagnostics"
    cited = match.group(0)
    mutated = live.replace(cited, f"{int(match.group(1)) + 1}:def _mcmc_diagnostics")
    assert module._normalize(body, roots) != module._normalize(mutated, roots)


def test_replay_normalization_does_not_swallow_ordinary_text():
    """Each pattern matches its own token shape, not prose with numbers/paths."""
    module = _run_audit_module()
    text = (
        "the study ran in 2.5s without a pytest summary line\n"
        "a prose sentence with the number 3 in 4 places\n"
        "see /home/jovan/data/raw.csv for the input\n"
        "generated_at is a key, not a line: the audit ran on 2026-12-09\n"
        "the branch: main is mentioned mid-sentence\n"
        "a venv launcher /opt/v/.venv/bin/python is not a traceback path\n"
        "313: the line number alone is not a path\n"
        "the plugins: line is only a header in prose\n"
    )
    assert module._normalize(text, (str(ROOT),)) == text
    # Each volatile pattern still fires on its own token shape; deleting one
    # from _normalize must red this test.
    assert "<REPO>" in module._normalize(
        "/home/a/.pi/state/worktrees/T-017/file.py", ()
    )
    assert "<VENV>" in module._normalize(
        "/opt/v/.venv/lib/python3.14/site-packages/x.py", ()
    )
    assert "<BRANCH>" in module._normalize("branch: main", ())
    assert "<GENERATED_AT>" in module._normalize(
        "generated_at: 2026-12-09", ()
    )
    assert module._normalize("plugins: b-2, a-1") == "plugins: a-1, b-2"
    # A prose sentence is not pytest's header: the pattern requires column-0
    # ``plugins:`` and space-free comma-separated tokens.
    assert (
        module._normalize("plugins: this line is prose, not a header")
        == "plugins: this line is prose, not a header"
    )
    assert (
        module._normalize("  plugins: b-2, a-1")
        == "  plugins: b-2, a-1"
    )
    platform_header = "platform linux -- Python 3.14.7, pytest-9.1.1, pluggy-1.6.0"
    assert module._normalize(platform_header) == (
        "platform <PLATFORM> -- Python <PY>, pytest-9.1.1, pluggy-1.6.0"
    )
    # The platform pattern is line-anchored: a sentence containing the same
    # tokens mid-line is untouched.
    prose = "it printed platform linux -- Python 3.14.7, pytest-9.1.1, pluggy-1.6.0"
    assert module._normalize(prose) == prose


def test_command_env_is_pinned(monkeypatch):
    """Row commands run under a fixed environment, never the caller's.

    ``COLUMNS``, ``PY_COLORS``, ``PYTEST_ADDOPTS`` and git's abbreviation/colour
    settings all change a recorded window without changing any adjudicated fact
    (RV-032 critic probes: ``COLUMNS=40`` and ``PY_COLORS=1`` each redded 30
    rows).  ``_run`` must pin them and must not start a login shell that could
    read the user's profile back in.
    """
    module = _run_audit_module()
    monkeypatch.setenv("COLUMNS", "37")
    monkeypatch.setenv("PY_COLORS", "1")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-vv")
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/not-the-project-env")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "4")
    env = module._command_env()
    assert env["COLUMNS"] == "80"
    assert env["PY_COLORS"] == "0"
    assert env["PYTEST_ADDOPTS"] == ""
    assert "VIRTUAL_ENV" not in env
    assert env["GIT_CONFIG_COUNT"] == "3"
    assert env["GIT_CONFIG_KEY_0"] == "core.abbrev"
    assert env["GIT_CONFIG_VALUE_0"] == "7"
    assert env["GIT_CONFIG_KEY_1"] == "color.ui"
    assert env["GIT_CONFIG_VALUE_1"] == "never"
    assert env["GIT_CONFIG_KEY_2"] == "log.decorate"
    assert env["GIT_CONFIG_VALUE_2"] == "no"
    assert env["TERM"] == "dumb"
    # The child really sees the pinned values and is not a login shell.
    _code, out = module._run(
        "echo COLUMNS=$COLUMNS PY_COLORS=$PY_COLORS; shopt -q login_shell; echo login=$?"
    )
    assert "COLUMNS=80 PY_COLORS=0" in out
    assert "login=1" in out
    # git honours the pinned config even when a global file says otherwise.
    _code, out = module._run("git config --get core.abbrev; git config --get color.ui")
    assert out.split()[:2] == ["7", "never"]


def test_manifests_record_the_pinned_command_environment():
    """The bundle names the environment its evidence was produced in (D-025)."""
    module = _run_audit_module()
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    provenance = json.loads((BUNDLE / "manifest.json").read_text())
    assert manifest["command_environment"] == module.COMMAND_ENVIRONMENT
    assert provenance["command_environment"] == module.COMMAND_ENVIRONMENT
    for payload in (manifest, provenance):
        assert payload["command_environment"]["COLUMNS"] == "80"
        assert payload["command_environment"]["PY_COLORS"] == "0"
        assert payload["command_environment"]["PYTEST_ADDOPTS"] == ""


def test_bundle_readme_describes_the_current_pin():
    """The sealed README must not re-state the retired global file-touch pin."""
    text = (BUNDLE / "README.md").read_text()
    assert "git diff audited_sha..HEAD` is confined" not in text
    assert "CITATIONS.json" in text
    assert "test_cited_paths_are_unchanged_since_generation" in text


def test_fix_derivations_resolve_at_head():
    """Every fixed row's git log -S command returns its recorded fix commit."""
    import subprocess

    table = _status_table()
    for row in table["findings"]:
        if row["status"] != "fixed":
            continue
        proc = subprocess.run(
            row["fix_command"], shell=True, cwd=ROOT, capture_output=True, text=True
        )
        assert proc.returncode == 0, (row["id"], proc.stderr)
        assert row["fix_commit"] in proc.stdout, (
            f"{row['id']}: {row['fix_command']} returned no {row['fix_commit']}"
        )


# ---------------------------------------------------------------------------
# Targeted regression tests for rows that had no discriminating test before.
# ---------------------------------------------------------------------------


def _confirmation_module():
    """Import the numbered stocks confirmation script as a module."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "stocks_confirmation_script",
        ROOT / "fixed_case_studies/stocks/03_run_confirmation.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_m001_no_test_horizon_selection(monkeypatch):
    """WS-M-001: the study registry is frozen; confirmation may not re-select.

    Behavioural, not prose: the confirmation entry point refuses to score
    without the approval flag, and its default config set is exactly
    ``[SELECTED_CONFIG]`` (never a grid, never a per-series best).
    """
    import argparse
    import sys

    from fixed_case_studies.stocks import config as cfg

    module = _confirmation_module()
    monkeypatch.setattr(sys, "argv", ["03_run_confirmation.py"])
    with pytest.raises(SystemExit) as excinfo:
        module.main()
    assert "refusing to score confirmation" in str(excinfo.value).lower()
    assert module.resolve_configs(argparse.Namespace(configs=None)) == [
        cfg.SELECTED_CONFIG
    ]
    assert module.resolve_configs(argparse.Namespace(configs=["explicit"])) == [
        "explicit"
    ]
    assert cfg.SELECTED_CONFIG in cfg.CONFIGS


def test_m002_baselines_are_not_vangja_arms():
    """WS-M-002: the new baselines are classical packages, not Vangja arms."""
    text = (ROOT / "fixed_case_studies/baselines.py").read_text()
    assert "from vangja" not in text
    assert "import vangja" not in text
    assert "from statsmodels.tsa.arima.model import ARIMA" in text
    assert "from statsmodels.tsa.holtwinters import ExponentialSmoothing" in text
    descriptions = (ROOT / "fixed_case_studies/baselines.py").read_text()
    assert "Random-walk persistence" in descriptions
    assert "'prophet'" not in descriptions.lower()
    assert "'timeseers'" not in descriptions.lower()


def test_m004_one_frozen_config_per_study():
    """WS-M-004/WS-H-001: one frozen config per study, never a per-series best."""
    from fixed_case_studies.smart_home import config as home_config
    from fixed_case_studies.stocks import config as stock_config

    assert len(stock_config.MAIN_MATRIX) <= 8
    assert stock_config.SELECTED_CONFIG in stock_config.MAIN_MATRIX
    assert stock_config.SELECTED_CONFIG in stock_config.CONFIGS
    assert len(home_config.MAIN_MATRIX) <= 8
    # The registry and the run matrix are the same object: every config spans
    # all four appliances and no per-appliance name can be selected.
    assert list(home_config.CONFIGS.keys()) == home_config.MAIN_MATRIX
    assert all("Furnace" not in name for name in home_config.MAIN_MATRIX)
    assert all("Fridge" not in name for name in home_config.MAIN_MATRIX)


def test_s006_map_estimates_are_labelled():
    """WS-S-006: the study says MAP is a point estimate and records it."""
    readme = (ROOT / "fixed_case_studies/README.md").read_text()
    assert "MAP is a point estimate" in readme
    runner = (ROOT / "fixed_case_studies/stocks/runner.py").read_text()
    assert 'method: str = "mapx"' in runner
    common = (ROOT / "fixed_case_studies/common.py").read_text()
    assert '"fit_info": getattr(model, "fit_info", {})' in common


def test_s008_confirmation_uses_nuts_source():
    """WS-S-008: confirmation fits the context with NUTS, not mean-field ADVI."""
    confirmation = (
        ROOT / "fixed_case_studies/stocks/03_run_confirmation.py"
    ).read_text()
    assert 'choices=["advi", "nuts"], default="nuts"' in confirmation
    runner = (ROOT / "fixed_case_studies/stocks/runner.py").read_text()
    assert 'method="nuts"' in runner
    assert 'nuts_sampler="nutpie"' in runner
    assert 'method="advi"' in runner  # development screening only
    assert "development screening only" in runner


def test_r001_pymc_is_a_declared_dependency():
    """WS-R-001: PyMC is a declared, bounded runtime dependency."""
    with open(ROOT / "pyproject.toml", "rb") as handle:
        pyproject = tomllib.load(handle)
    deps = pyproject["project"]["dependencies"]
    assert any("pymc" in dep for dep in deps), deps
    assert any("pymc[nutpie]~=6.4" == dep for dep in deps), deps
    assert (ROOT / "uv.lock").exists()


def test_r005_slurm_pipeline_scripts_exist():
    """WS-R-005: every SLURM pipeline points at a script that exists."""
    text = (ROOT / "case_studies/submit_ablation.slurm").read_text()
    scripts = set(re.findall(r'SCRIPT="([^"]+)"', text))
    assert scripts, "no SCRIPT mapping found in submit_ablation.slurm"
    # The historical broken names must be gone.
    assert "ablation_fast.py" not in scripts
    assert "ablation_full.py" not in scripts
    assert "classical_baselines.py" not in scripts
    for script in scripts:
        locations = list((ROOT / "case_studies").glob(f"*/{script}"))
        assert locations, f"{script} is referenced but does not exist"
    assert 'PIPELINE="' in text


def test_r009_study_code_lives_in_the_repository():
    """WS-R-009: the study entry point and the library ship together."""
    assert (ROOT / "fixed_case_studies/run_pipeline.py").exists()
    assert (ROOT / "src/vangja/time_series.py").exists()
    assert (ROOT / "fixed_case_studies/stocks/config.py").exists()
    # The old un-named branch is no longer the source of truth for the study.
    slurm = (ROOT / "case_studies/submit_ablation.slurm").read_text()
    assert "stocks_use_case" not in slurm


def test_r015_wikipedia_revision_is_frozen():
    """WS-R-015: the S&P 500 universe is reconstructed from a frozen revision."""
    from vangja.datasets.stocks import _SP500_WIKI_URL

    assert "oldid=" in _SP500_WIKI_URL
    assert "2025-08-25" in (ROOT / "src/vangja/datasets/stocks.py").read_text()


def test_s007_source_fit_info_survives_the_cache(tmp_path, monkeypatch):
    """WS-S-007: the cached context fit must carry its own diagnostics.

    The stocks runner caches the context trace separately from the target MAP
    fit; ``fit_info`` (including ``mcmc_diagnostics``) must be persisted with
    it, otherwise the cell manifest still has no context diagnostics.
    """
    from fixed_case_studies.stocks import runner as stock_runner

    class _Source:
        trace = {"posterior": {}}
        t_scale_params = {
            "ds_min": __import__("pandas").Timestamp("2012-01-01"),
            "ds_max": __import__("pandas").Timestamp("2013-12-31"),
        }
        fit_info = {
            "method": "nuts",
            "mcmc_diagnostics": {"max_r_hat": 1.004, "min_bfmi": 0.62},
        }

    monkeypatch.setattr(stock_runner, "fit_source", lambda *a, **k: _Source())
    first = stock_runner.load_or_fit_source(
        __import__("pandas").DataFrame(),
        origin="2013-01-01",
        method="nuts",
        seed=42,
        cache_dir=tmp_path / "cache",
    )
    second = stock_runner.load_or_fit_source(
        __import__("pandas").DataFrame(),
        origin="2013-01-01",
        method="nuts",
        seed=42,
        cache_dir=tmp_path / "cache",
    )
    assert first.fit_info["mcmc_diagnostics"]["max_r_hat"] == 1.004
    assert second.fit_info == first.fit_info


def test_s007_smart_home_temp_fit_info_survives_the_cache(tmp_path, monkeypatch):
    """The smart-home temperature cache must persist fit_info too (WS-S-007)."""
    import pandas as pd

    from fixed_case_studies.smart_home import runner as home_runner

    class _Temp:
        trace = {"posterior": {}}
        t_scale_params = {
            "ds_min": pd.Timestamp("2015-01-01"),
            "ds_max": pd.Timestamp("2016-03-31"),
        }
        fit_info = {
            "method": "nuts",
            "mcmc_diagnostics": {"max_r_hat": 1.002, "min_bfmi": 0.71},
        }

    monkeypatch.setattr(home_runner, "fit_temp_model", lambda *a, **k: _Temp())
    first = home_runner.load_or_fit_temp_model(
        pd.DataFrame(),
        split_label="primary",
        scaler="minmax",
        seed=42,
        cache_dir=tmp_path / "temp_cache",
    )
    second = home_runner.load_or_fit_temp_model(
        pd.DataFrame(),
        split_label="primary",
        scaler="minmax",
        seed=42,
        cache_dir=tmp_path / "temp_cache",
    )
    assert first.fit_info["mcmc_diagnostics"]["max_r_hat"] == 1.002
    assert second.fit_info == first.fit_info


def test_fixed_rows_name_a_resolvable_historical_line():
    """Every fixed row's `sha:path:line` must resolve in the local snapshot."""
    import subprocess

    table = _status_table()
    for row in table["findings"]:
        if row["status"] != "fixed":
            continue
        match = re.match(
            r"^(8028c51|74962f7):([^:]+):(\d+)", row["historical_line"]
        )
        assert match, f"{row['id']}: unparseable historical_line {row['historical_line']!r}"
        sha, path, line = match.group(1), match.group(2), int(match.group(3))
        proc = subprocess.run(
            ["git", "show", f"{sha}:{path}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{row['id']}: {sha}:{path} does not exist"
        lines = proc.stdout.splitlines()
        assert 1 <= line <= len(lines), (
            f"{row['id']}: {sha}:{path}:{line} is outside the file "
            f"({len(lines)} lines)"
        )
        # If the row quotes a single token, it must be on that line: this is
        # what catches an off-by-N citation (the first version of this test
        # only checked the line was in range).
        quoted = re.search(r"`([^`]+)`", row["historical_line"])
        if quoted and path.endswith(".py"):
            token = quoted.group(1).replace(" ...", "").strip()
            if token and "+" not in token:
                assert token in lines[line - 1], (
                    f"{row['id']}: {sha}:{path}:{line} does not contain "
                    f"{token!r}: {lines[line - 1]!r}"
                )
