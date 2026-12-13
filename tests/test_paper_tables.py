"""Tests for the committed-artifact paper table builder (B-05 WORK half, T-026).

The builder must be clone-reproducible: these tests prove determinism, the
input registry (tracked and not gitignored), claim re-derivation, red-before
behaviour on a tampered artifact, and that a build never writes under ``paper``.
No existing test is modified.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies.paper_tables import build as pt  # noqa: E402

BUILD = REPO_ROOT / "fixed_case_studies" / "paper_tables" / "build.py"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _claims(out_dir: Path) -> list[dict]:
    return json.loads((out_dir / "claims_draft.json").read_text(encoding="utf-8"))["claims"]


def _tokens(text: str) -> list[str]:
    return pt.normalise_tokens(text)


def _archive_extract(tmp_path: Path) -> Path:
    dest = tmp_path / "extract"
    dest.mkdir()
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tf:
        tf.extractall(dest, filter="tar")
    return dest


def _run_check(cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(cwd / "fixed_case_studies" / "paper_tables" / "build.py"), "--check"],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# (a) determinism
# ---------------------------------------------------------------------------


def test_two_independent_builds_are_byte_identical(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    pt.build(first)
    pt.build(second)

    files_first = sorted(p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file())
    files_second = sorted(p.relative_to(second).as_posix() for p in second.rglob("*") if p.is_file())
    assert files_first == files_second
    assert len(files_first) == len(pt.TABLE_FILES) + 4  # 7 tables + claims/prose/gaps/unbacked

    for relpath in files_first:
        assert (first / relpath).read_bytes() == (second / relpath).read_bytes(), relpath


def test_no_table_is_a_pending_placeholder(tmp_path):
    out = tmp_path / "out"
    pt.build(out)
    for relpath in pt.TABLE_FILES:
        text = (out / relpath).read_text(encoding="utf-8")
        assert "pending" not in text.lower(), relpath
        assert "not derivable" not in text or relpath.endswith("table_map_multistart.tex")


# ---------------------------------------------------------------------------
# (b) clone reproducibility: committed-only extract, gitignored result trees absent
# ---------------------------------------------------------------------------


def test_git_archive_extract_builds_and_checks_green(tmp_path):
    extract = _archive_extract(tmp_path)
    package = extract / "fixed_case_studies" / "paper_tables"
    assert (package / "build.py").is_file()
    assert (package / "generated" / "claims_draft.json").is_file()
    # The gitignored per-unit trees are the inputs the old generator needed;
    # they must be absent from a committed-only extract, and the build must not
    # need them (negative probes only).
    assert not (extract / "fixed_case_studies" / "stocks" / "results").exists()
    assert not (extract / "fixed_case_studies" / "smart_home" / "results").exists()
    assert not list((extract / "fixed_case_studies").rglob("units_*.csv"))
    assert not list((extract / "fixed_case_studies").rglob("loo_*.csv"))

    out = tmp_path / "archive_out"
    built = subprocess.run(
        [sys.executable, str(package / "build.py"), "--out-dir", str(out), "--json"],
        cwd=extract,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    payload = json.loads(built.stdout)
    assert payload["tables"] == list(pt.TABLE_FILES)
    assert payload["claims"] == len(json.loads((out / "claims_draft.json").read_text(encoding="utf-8"))["claims"])
    assert all("pending" not in (out / relpath).read_text(encoding="utf-8").lower() for relpath in pt.TABLE_FILES)

    checked = _run_check(extract)
    assert checked.returncode == 0, checked.stderr
    assert "CHECK OK" in checked.stdout


# ---------------------------------------------------------------------------
# (c) the input registry is tracked and not ignored
# ---------------------------------------------------------------------------


def test_input_registry_is_tracked_and_not_ignored():
    manifests = {}
    for relpath, bundle in pt.INPUTS.items():
        path = REPO_ROOT / relpath
        assert path.is_file(), relpath

        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", relpath],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert tracked.returncode == 0, f"{relpath}: {tracked.stderr}"
        assert relpath in tracked.stdout

        ignored = subprocess.run(
            ["git", "check-ignore", "-v", "--", relpath],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert ignored.returncode == 1, f"{relpath} is ignored: {ignored.stdout}"
        assert ignored.stdout == ""

        if bundle not in manifests:
            manifests[bundle] = json.loads((REPO_ROOT / bundle).read_text(encoding="utf-8"))
        assert pt.sha256_file(REPO_ROOT / bundle) == pt.EXPECTED_MANIFEST_SHA[bundle]
        recorded = pt.recorded_sha(manifests[bundle], relpath)
        if recorded is not None:
            assert recorded == pt.sha256_file(path), relpath


def test_an_extract_inside_an_enclosing_repo_is_not_treated_as_tracked(tmp_path):
    outer = tmp_path / "outer"
    outer.mkdir()
    subprocess.run(["git", "init", "-q", str(outer)], check=True, capture_output=True)
    extract = outer / "extract"
    extract.mkdir()
    assert pt.is_git_worktree(extract) is False
    assert pt.is_git_worktree(REPO_ROOT) is True


def test_registry_covers_the_brief_named_bundles():
    bundles = set(pt.INPUTS.values())
    assert bundles == set(pt.EXPECTED_MANIFEST_SHA)
    assert "fixed_case_studies/confirmation/MANIFEST.json" in bundles
    assert "fixed_case_studies/mechanism/summary/MANIFEST.json" in bundles
    assert "fixed_case_studies/map_multistart/MANIFEST.json" in bundles
    assert "fixed_case_studies/prior_selection/MANIFEST.json" in bundles
    assert "fixed_case_studies/section11/MANIFEST.json" in bundles


# ---------------------------------------------------------------------------
# (d) claim re-derivation and set equality with the printed table decimals
# ---------------------------------------------------------------------------


def test_every_claim_re_derives_and_names_its_artifact(tmp_path):
    out = tmp_path / "out"
    result = pt.build(out)
    claims = _claims(out)
    rebuilt = {claim["id"]: claim for claim in result.claims}
    assert len(claims) == len(rebuilt)
    assert {c["id"] for c in claims} == set(rebuilt)

    for claim in claims:
        assert set(claim) == {
            "id",
            "paper",
            "value",
            "text",
            "artifact",
            "manifest_sha",
            "config",
            "seed",
        }, claim["id"]
        assert claim["paper"] == "main"
        assert claim["artifact"] in pt.INPUTS, claim["artifact"]
        assert claim["manifest_sha"] == pt.EXPECTED_MANIFEST_SHA[pt.INPUTS[claim["artifact"]]]
        assert claim["value"] == rebuilt[claim["id"]]["value"], claim["id"]
        bundle = pt.INPUTS[claim["artifact"]]
        assert pt.sha256_file(REPO_ROOT / bundle) == claim["manifest_sha"]

    prose = [c for c in claims if c["id"].startswith("C-P")]
    assert len(prose) == 7
    by_id = {spec["id"]: spec for spec in pt.PROSE_NUMBERS}
    for claim in prose:
        spec = by_id[claim["id"]]
        value = pt.recompute_prose(REPO_ROOT, spec)
        assert claim["value"] == pt.prose_value_formatted(spec, value), claim["id"]


def test_table_decimals_equal_claim_multiset(tmp_path):
    out = tmp_path / "out"
    pt.build(out)
    claims = [c for c in _claims(out) if not c["id"].startswith("C-P")]

    printed: Counter[str] = Counter()
    for relpath in pt.TABLE_FILES:
        text = (out / relpath).read_text(encoding="utf-8")
        tokens = _tokens(text)
        assert tokens, relpath
        printed.update(tokens)
    claimed = Counter(claim["value"] for claim in claims)
    assert printed == claimed

    # Every table claim's id names its table, row and column, and its value is
    # printed in that table.
    for claim in claims:
        table = claim["id"].split(":", 1)[0]
        assert table in pt.TABLE_FILES
        assert claim["id"].startswith(table + ":")
        assert claim["value"] in set(_tokens((out / table).read_text(encoding="utf-8")))


def test_each_table_has_claims_and_gaps_are_explicit(tmp_path):
    out = tmp_path / "out"
    pt.build(out)
    claims = _claims(out)
    by_table = Counter(claim["id"].split(":", 1)[0] for claim in claims if not claim["id"].startswith("C-P"))
    assert set(by_table) == set(pt.TABLE_FILES)
    assert all(by_table[table] > 0 for table in pt.TABLE_FILES)

    with (out / "gaps.csv").open(encoding="utf-8") as fh:
        gaps = list(csv.DictReader(fh))
    map_text = (out / pt.TABLE_FILES[4]).read_text(encoding="utf-8")
    assert "not derivable" in map_text
    assert len(gaps) == 2
    assert {g["row"] for g in gaps} == {"no_transfer"}
    assert all(g["missing_artifact"] for g in gaps)


def test_every_seed_null_claim_cites_a_documented_rule(tmp_path):
    out = tmp_path / "out"
    pt.build(out)
    rule_markers = ("seed_for", "bootstrap", "progress_md", "map_start_seed", "draw-cluster")
    for claim in _claims(out):
        assert "seed=" in claim["text"], claim["id"]
        if claim["seed"] is None:
            assert any(marker in claim["text"] for marker in rule_markers), claim["id"]


def test_non_finite_cell_is_refused():
    table = pt.Table(path="main/x.tex")
    with pytest.raises(pt.BuildError, match="non-finite"):
        pt._cell(table, "a.csv", "a/MANIFEST.json", "row", "col", float("nan"), 3, "text")
    with pytest.raises(pt.BuildError, match="non-finite"):
        pt._cell(table, "a.csv", "a/MANIFEST.json", "row", "col", float("inf"), 3, "text")


def test_a_smart_home_row_cannot_vanish_silently(tmp_path):
    text = (REPO_ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    row_index = next(
        i for i, line in enumerate(lines) if line.startswith("| `main` | 0.851 | 12 |")
    )
    lines[row_index] = lines[row_index].replace("0.851", "--")
    (tmp_path / "PROGRESS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(pt.BuildError, match="smart-home rows"):
        pt.parse_progress(tmp_path)


def test_unbacked_is_empty_and_prose_covers_the_lane_d_numbers(tmp_path):
    out = tmp_path / "out"
    pt.build(out)
    with (out / "unbacked.csv").open(encoding="utf-8") as fh:
        unbacked = list(csv.DictReader(fh))
    assert unbacked == []
    with (out / "prose_numbers.csv").open(encoding="utf-8") as fh:
        prose = {row["id"]: row for row in csv.DictReader(fh)}
    assert len(prose) == 7
    printed = {row["printed"] for row in prose.values()}
    assert {"1.553", "1.334", "0.9994", "-1.196", "+0.717", "0.0896", "0.7940"} <= printed
    for row in prose.values():
        assert row["full_precision"] and row["artifact"] and row["manifest_sha"] and row["source"]
    # The CSV-cell full_precision is the artifact's own committed text; pandas
    # parses this cell one ULP below repr(float(...)) (RV-047-F5).
    assert prose["C-P03"]["full_precision"] == "0.9994390788890457"


# ---------------------------------------------------------------------------
# (e) red-before probes in a committed-only extract
# ---------------------------------------------------------------------------


def test_check_reds_on_a_tampered_aggregate_and_a_tampered_manifest(tmp_path, capsys):
    extract = _archive_extract(tmp_path)
    green = _run_check(extract)
    assert green.returncode == 0, green.stderr

    aggregate = extract / "fixed_case_studies" / "confirmation" / "aggregate_by_config.csv"
    original = aggregate.read_bytes()
    lines = original.decode(encoding="utf-8").splitlines()
    row_index = next(i for i, line in enumerate(lines) if line.startswith("confirmation,drift,"))
    fields = lines[row_index].split(",")
    assert fields[2].startswith("1.583")
    fields[2] = "1.593" + fields[2][5:]
    lines[row_index] = ",".join(fields)
    aggregate.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tampered = _run_check(extract)
    print("TAMPERED AGGREGATE TRANSCRIPT")
    print(tampered.stdout)
    print(tampered.stderr)
    assert tampered.returncode != 0
    combined = tampered.stdout + tampered.stderr
    assert "drift" in combined
    assert "1.593" in combined

    aggregate.write_bytes(original)
    assert _run_check(extract).returncode == 0

    manifest = extract / "fixed_case_studies" / "confirmation" / "MANIFEST.json"
    manifest_original = manifest.read_bytes()
    payload = json.loads(manifest_original)
    payload["generated_at"] = str(payload.get("generated_at", "")) + "tampered"
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    tampered_manifest = _run_check(extract)
    print("TAMPERED MANIFEST TRANSCRIPT")
    print(tampered_manifest.stdout)
    print(tampered_manifest.stderr)
    assert tampered_manifest.returncode != 0
    mall = tampered_manifest.stdout + tampered_manifest.stderr
    assert "fixed_case_studies/confirmation/MANIFEST.json" in mall
    assert "sha256" in mall

    manifest.write_bytes(manifest_original)
    assert _run_check(extract).returncode == 0

    results = extract / "fixed_case_studies" / "confirmation" / "RESULTS.md"
    results_original = results.read_bytes()
    results.unlink()
    missing_input = _run_check(extract)
    print("MISSING INPUT TRANSCRIPT")
    print(missing_input.stdout)
    print(missing_input.stderr)
    assert missing_input.returncode != 0
    assert "fixed_case_studies/confirmation/RESULTS.md" in (missing_input.stdout + missing_input.stderr)
    assert "Traceback" not in (missing_input.stdout + missing_input.stderr)
    results.write_bytes(results_original)
    assert _run_check(extract).returncode == 0


# ---------------------------------------------------------------------------
# (f) a build never writes under paper/
# ---------------------------------------------------------------------------


def test_prior_selection_note_states_the_recorded_dse_range(tmp_path):
    """RC4: the note must print the 1.2-1.5 dse band and call the cut a convention.

    The band comes from REPORT.md prose (the elpd tables behind it are
    gitignored), so the builder parses the committed sentence; a report edit
    that removes it reds the build instead of dropping the range silently.
    """
    out = tmp_path / "out"
    pt.build(out)
    text = (out / pt.TABLE_FILES[6]).read_text(encoding="utf-8")
    assert "$1.2$--$1.5$ dse band" in text
    assert "$1.19$ dse on REPORT.md's own rescaling, favouring the superseded value" in text
    assert "cut is a convention" in text
    assert "coverage veto" in text
    claims = {c["id"].rsplit(":", 1)[-1]: c for c in _claims(out) if "table_prior_selection" in c["id"]}
    for col, printed in (
        ("margin_low", "1.2"),
        ("margin_high", "1.5"),
        ("anchor_z", "1.19"),
    ):
        claim = claims[col]
        assert claim["value"] == printed
        assert claim["artifact"] == "fixed_case_studies/prior_selection/REPORT.md"
        assert "transcribed" in claim["text"]


def test_build_never_writes_under_paper(tmp_path):
    paper = REPO_ROOT / "paper"
    existed_before = paper.exists()
    before = (
        {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in paper.rglob("*") if p.is_file()}
        if existed_before
        else {}
    )
    pt.build(tmp_path / "out")
    # paper/ is gitignored, so `git status -- paper` is empty even if the builder
    # wrote there; the existence and mtime snapshots are the real assertion.
    assert paper.exists() == existed_before
    after = (
        {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in paper.rglob("*") if p.is_file()}
        if paper.exists()
        else {}
    )
    assert before == after
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", "paper"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert status.returncode == 0
    assert status.stdout == ""


# ---------------------------------------------------------------------------
# Head-level acceptance: the committed outputs are green against committed inputs
# ---------------------------------------------------------------------------


def test_committed_check_is_green_at_head():
    checked = subprocess.run(
        [sys.executable, str(BUILD), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0, checked.stderr
    assert "CHECK OK" in checked.stdout
    assert "7 tables" in checked.stdout
    assert "0 unbacked" in checked.stdout


def test_package_manifest_and_sha256sums_are_consistent():
    manifest = json.loads((REPO_ROOT / "fixed_case_studies" / "paper_tables" / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["task_id"] == "T-026"
    assert manifest["claims"]["count"] == 154
    assert manifest["code_head_semantics"]
    # The pre-merge provenance gate reads code_head_sha|commit_sha plus seeds
    # (gates.ts inspectManifest); code_head alone is not recognised.
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["code_head_sha"]), manifest["code_head_sha"]
    assert manifest["code_head"] == manifest["code_head_sha"]
    assert isinstance(manifest["seeds"], dict) and manifest["seeds"]["fits_run_by_this_package"] == 0
    assert "seed_for" in manifest["seeds"]["confirmation"]
    package = REPO_ROOT / "fixed_case_studies" / "paper_tables"
    assert manifest["code"]["build.py"] == _sha(package / "build.py")
    assert manifest["code"]["__init__.py"] == _sha(package / "__init__.py")
    assert len(manifest["inputs"]) == len(pt.INPUTS)
    for relpath, recorded in manifest["outputs"].items():
        assert _sha(REPO_ROOT / relpath) == recorded, relpath
    for relpath, recorded in manifest["tables"].items():
        assert _sha(REPO_ROOT / relpath) == recorded["sha256"], relpath

    sums = (REPO_ROOT / "fixed_case_studies" / "paper_tables" / "SHA256SUMS").read_text(encoding="utf-8")
    listed = {}
    for line in sums.splitlines():
        digest, relpath = line.split("  ", 1)
        listed[relpath] = digest
    assert "MANIFEST.json" in listed
    for relpath, digest in listed.items():
        assert _sha(REPO_ROOT / "fixed_case_studies" / "paper_tables" / relpath) == digest, relpath
