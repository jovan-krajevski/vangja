"""Tests for the P2-3 manuscript-evidence refresh (WORK half, T-038).

Offline, tmp_path-only and fit-free: determinism, the input registry, the nine
tables and claims draft, re-derivation, fixed point, clone reproducibility and
red-before tamper probes.  No existing test is modified.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies.p2_3_evidence import build as p23

BUILD = REPO_ROOT / "fixed_case_studies" / "p2_3_evidence" / "build.py"
PACKAGE = REPO_ROOT / "fixed_case_studies" / "p2_3_evidence"

EXPECTED_DECIMALS = {
    "main/table_posterior_predictive.tex": 0,
    "main/table_calibration.tex": 96,
    "main/table_four_arm.tex": 55,
    "main/table_negative_transfer.tex": 94,
    "main/table_negative_control.tex": 35,
    "main/table_repeated_seeds.tex": 44,
    "main/table_covariance_evaluation.tex": 12,
    "main/table_seasonal_diagnostics.tex": 27,
    "main/table_parametric_sensitivity.tex": 8,
}
EXPECTED_CLAIMS = 371
EXPECTED_GAPS = 2


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _claims(out_dir: Path) -> list[dict]:
    payload = json.loads((out_dir / "claims_draft_p2_3.json").read_text(encoding="utf-8"))
    assert payload["schema"] == "vangja-claims/1"
    assert payload["paper"] == "main"
    return payload["claims"]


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
        [sys.executable, str(cwd / "fixed_case_studies" / "p2_3_evidence" / "build.py"), "--check"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# (a) determinism, counts and no pending placeholders
# ---------------------------------------------------------------------------


def test_two_independent_builds_are_byte_identical(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    p23.build(first)
    p23.build(second)

    files_first = sorted(p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file())
    files_second = sorted(p.relative_to(second).as_posix() for p in second.rglob("*") if p.is_file())
    assert files_first == files_second
    assert len(files_first) == len(p23.TABLE_FILES) + 2  # 9 tables + claims + gaps
    for relpath in files_first:
        assert (first / relpath).read_bytes() == (second / relpath).read_bytes(), relpath


def test_nine_tables_no_pending_and_expected_counts(tmp_path):
    out = tmp_path / "out"
    p23.build(out)
    for relpath in p23.TABLE_FILES:
        text = (out / relpath).read_text(encoding="utf-8")
        assert "pending" not in text.lower(), relpath
        assert "% label: tab:" in text, relpath
        assert len(p23.pt.normalise_tokens(text)) == EXPECTED_DECIMALS[relpath], relpath
    assert sum(EXPECTED_DECIMALS.values()) == EXPECTED_CLAIMS
    assert len(_claims(out)) == EXPECTED_CLAIMS
    with (out / "gaps.csv").open(encoding="utf-8") as fh:
        gaps = list(csv.DictReader(fh))
    assert len(gaps) == EXPECTED_GAPS
    assert {g["row"] for g in gaps} == {"category_1", "category_2"}
    assert all(g["missing_artifact"] for g in gaps)
    pp_text = (out / "main" / "table_posterior_predictive.tex").read_text(encoding="utf-8")
    assert pp_text.count("not derivable: categories.csv (blank)") == EXPECTED_GAPS
    # Every table carries its committed ceiling in the printed notes/header.
    required = {
        "main/table_posterior_predictive.tex": ("23/24", "MAP-only", "Mean-field diagonal ADVI", "no full-panel"),
        "main/table_calibration.tex": ("124 cells", "248 files", "114 MAP", "13 protocol gaps", "not a NUTS posterior"),
        "main/table_four_arm.tex": ("non-factorial", "dependent", "no confirmation, causal, interaction or significance"),
        "main/table_negative_transfer.tex": ("dependent", "non-point-in-time", "No significance test"),
        "main/table_negative_control.tex": ("48 cells", "288 paired units", "descriptive interval", "approximate, non-point-in-time"),
        "main/table_repeated_seeds.tex": ("zero across-seed range", "MAP determinism/plumbing", "retrospective/illustrative"),
        "main/table_covariance_evaluation.tex": ("no_empirical_claim", "0/24 usable sources", "not covariance-preservation"),
        "main/table_seasonal_diagnostics.tex": ("smoothing_not_required", "Mean-field diagonal ADVI is an approximation, not a NUTS posterior", "no cap-active real-target NUTS fit exists"),
        "main/table_parametric_sensitivity.tex": ("sensitivity_not_required", "0/24 stock sources usable", "not a multimodality test"),
    }
    for relpath, needles in required.items():
        text = (out / relpath).read_text(encoding="utf-8").replace("\\_", "_")
        for needle in needles:
            assert needle in text, (relpath, needle)


def test_claims_re_derive_and_table_decimals_equal_claim_multiset(tmp_path):
    out = tmp_path / "out"
    result = p23.build(out)
    claims = _claims(out)
    assert len(claims) == len({c["id"] for c in claims})
    assert {c["id"] for c in claims} == {c["id"] for c in result.claims}
    rebuilt = {c["id"]: c for c in result.claims}
    assert set(claims[0]) == {"id", "paper", "value", "text", "artifact", "manifest_sha", "config", "seed"}
    rule_markers = (
        "seed_for",
        "FINALIST_SEEDS",
        "seed_policy",
        "seed_cells",
        "seeds.used=false",
        "no random number",
        "bootstrap seed",
        "dev_arm_seeds",
        "no model is fitted",
        "aggregate over",
    )
    for claim in claims:
        assert claim["id"].startswith("p2_3/main/table_"), claim["id"]
        assert claim["paper"] == "main"
        assert claim["artifact"] in p23.INPUTS, claim["id"]
        bundle = p23.INPUTS[claim["artifact"]]
        pin = p23.EXPECTED_MANIFEST_SHA.get(bundle) or p23.EXPLICIT_FILE_PIN.get(bundle)
        assert claim["manifest_sha"] == pin, claim["id"]
        assert _sha(REPO_ROOT / bundle) == claim["manifest_sha"], claim["id"]
        assert claim["value"] == rebuilt[claim["id"]]["value"], claim["id"]
        assert claim["text"] == rebuilt[claim["id"]]["text"], claim["id"]
        if claim["seed"] is None:
            assert any(marker in claim["text"] for marker in rule_markers), claim["id"]

    printed: Counter[str] = Counter()
    claimed_by_table: Counter[str] = Counter()
    for relpath in p23.TABLE_FILES:
        text = (out / relpath).read_text(encoding="utf-8")
        tokens = p23.pt.normalise_tokens(text)
        printed.update(tokens)
        claimed_by_table.update(
            c["value"] for c in claims if c["id"].startswith(f"p2_3/{relpath}:")
        )
        assert Counter(tokens) == Counter(
            c["value"] for c in claims if c["id"].startswith(f"p2_3/{relpath}:")
        ), relpath
        for claim in claims:
            if claim["id"].startswith(f"p2_3/{relpath}:"):
                assert claim["value"] in tokens, claim["id"]
    assert printed == Counter(c["value"] for c in claims)
    assert printed == claimed_by_table

    ok, errors, summary = p23.check(out)
    assert ok, errors
    assert summary["tables"] == 9
    assert summary["claims"] == EXPECTED_CLAIMS
    assert summary["table_decimals"] == EXPECTED_CLAIMS
    assert summary["gaps"] == EXPECTED_GAPS


# ---------------------------------------------------------------------------
# (b) input registry: tracked, not ignored, pinned; untracked/ignored detection
# ---------------------------------------------------------------------------


def test_input_registry_is_tracked_not_ignored_and_pinned():
    forbidden = ("paper/", ".pi/artifacts/")
    for relpath, bundle in p23.INPUTS.items():
        assert not relpath.startswith(forbidden), relpath
        assert "/results/" not in relpath and not Path(relpath).name.startswith(("units_", "loo_"))
        path = REPO_ROOT / relpath
        assert path.is_file(), relpath
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", relpath],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert tracked.returncode == 0, f"{relpath}: {tracked.stderr}"
        assert relpath in tracked.stdout
        ignored = subprocess.run(
            ["git", "check-ignore", "-v", "--", relpath],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ignored.returncode == 1, f"{relpath} is ignored: {ignored.stdout}"
        assert ignored.stdout == ""
        if bundle in p23.EXPECTED_MANIFEST_SHA:
            assert _sha(REPO_ROOT / bundle) == p23.EXPECTED_MANIFEST_SHA[bundle]
        elif bundle in p23.EXPLICIT_FILE_PIN:
            assert _sha(REPO_ROOT / relpath) == p23.EXPLICIT_FILE_PIN[bundle]
        else:
            raise AssertionError(f"{relpath}: no pin rule for {bundle}")
    bundles = set(p23.INPUTS.values()) - set(p23.EXPLICIT_FILE_PIN)
    assert bundles == set(p23.EXPECTED_MANIFEST_SHA)
    assert len(bundles) == 13


def test_untracked_and_ignored_inputs_are_detected(tmp_path, monkeypatch):
    repo = tmp_path / "mini"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    (repo / "input.txt").write_text("a,b\n1,2\n", encoding="utf-8")
    (repo / "ignored.txt").write_text("x\n", encoding="utf-8")
    (repo / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    monkeypatch.setattr(p23, "INPUTS", {"input.txt": "input.txt", "ignored.txt": "ignored.txt"})
    monkeypatch.setattr(p23, "EXPECTED_MANIFEST_SHA", {})
    monkeypatch.setattr(
        p23,
        "EXPLICIT_FILE_PIN",
        {
            "input.txt": _sha(repo / "input.txt"),
            "ignored.txt": _sha(repo / "ignored.txt"),
        },
    )
    _facts, problems = p23.validate_inputs(repo, strict=False)
    assert any("input.txt: not tracked by git" in p for p in problems), problems
    assert any("ignored.txt: not tracked by git" in p for p in problems), problems
    assert any("ignored.txt: gitignored" in p for p in problems), problems

    # A tracked file passes both probes; a changed file under its explicit pin
    # is reported by name.
    subprocess.run(["git", "add", "input.txt"], cwd=repo, check=True, capture_output=True)
    monkeypatch.setattr(p23, "INPUTS", {"input.txt": "input.txt"})
    monkeypatch.setattr(p23, "EXPLICIT_FILE_PIN", {"input.txt": _sha(repo / "input.txt")})
    facts, problems = p23.validate_inputs(repo, strict=False)
    assert problems == []
    assert facts[0].tracked is True and facts[0].ignored is False
    (repo / "input.txt").write_text("a,b\n1,3\n", encoding="utf-8")
    _facts, problems = p23.validate_inputs(repo, strict=False)
    assert any("input.txt: sha256" in p and "explicit pin" in p for p in problems), problems


# ---------------------------------------------------------------------------
# (c) committed-only git archive extract
# ---------------------------------------------------------------------------


def test_git_archive_extract_builds_and_checks_green(tmp_path):
    extract = _archive_extract(tmp_path)
    package = extract / "fixed_case_studies" / "p2_3_evidence"
    assert (package / "build.py").is_file()
    assert (package / "generated" / "claims_draft_p2_3.json").is_file()
    assert (package / "MANIFEST.json").is_file()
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
        check=False,
    )
    assert built.returncode == 0, built.stderr
    payload = json.loads(built.stdout)
    assert payload["tables"] == list(p23.TABLE_FILES)
    assert payload["tables_count"] == 9
    assert payload["claims"] == EXPECTED_CLAIMS
    assert payload["table_decimals"] == EXPECTED_CLAIMS
    assert len(payload["gaps"]) == EXPECTED_GAPS
    assert all("pending" not in (out / relpath).read_text(encoding="utf-8").lower() for relpath in p23.TABLE_FILES)

    checked = _run_check(extract)
    assert checked.returncode == 0, checked.stderr
    assert "CHECK OK" in checked.stdout
    assert "9 tables" in checked.stdout
    assert f"{EXPECTED_CLAIMS} claims" in checked.stdout


# ---------------------------------------------------------------------------
# (d) no paper write; T-026/T-027 packages untouched; G1 pin
# ---------------------------------------------------------------------------


def test_build_never_writes_under_paper(tmp_path):
    paper = REPO_ROOT / "paper"
    existed_before = paper.exists()
    before = (
        {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in paper.rglob("*") if p.is_file()}
        if existed_before
        else {}
    )
    p23.build(tmp_path / "out")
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
        check=False,
    )
    assert status.returncode == 0
    assert status.stdout == ""


def test_t026_t027_checks_green_and_packages_unchanged():
    for rel, args in (
        ("fixed_case_studies/paper_tables/build.py", ["--check"]),
        ("fixed_case_studies/jss_paper/build.py", ["--check"]),
    ):
        checked = subprocess.run(
            [sys.executable, rel, *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert checked.returncode == 0, (rel, checked.stderr)
    diff = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            p23.BASE_SHA,
            "--",
            "fixed_case_studies/paper_tables",
            "fixed_case_studies/jss_paper",
            "tests/test_paper_tables.py",
            "tests/test_jss_paper.py",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if diff.returncode == 0:
        # T-039 audit R-002 explicitly refreshed the JSS package manifest so it
        # pins the current manuscript hash (and its builder verifies the local
        # manuscript). Those three files are allowed to differ from the T-026/
        # T-027 base; paper_tables and both test files must remain untouched.
        allowed = {
            "fixed_case_studies/jss_paper/MANIFEST.json",
            "fixed_case_studies/jss_paper/SHA256SUMS",
            "fixed_case_studies/jss_paper/build.py",
        }
        changed = {line.strip() for line in diff.stdout.splitlines() if line.strip()}
        assert changed <= allowed, changed - allowed


def test_g1_pin_still_six_commands():
    checked = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "fixed_case_studies" / "confirmation_readiness" / "check.py"),
            "--only",
            "G1",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert checked.stdout.count("README.md §5.1 -> python") == 6
    assert "missing=[]" in checked.stdout


# ---------------------------------------------------------------------------
# (e) red-before probes: tampered source, manifest, table decimal, claim label
# ---------------------------------------------------------------------------


def test_check_reds_on_tampered_source_and_manifest(tmp_path):
    extract = _archive_extract(tmp_path)
    green = _run_check(extract)
    assert green.returncode == 0, green.stderr

    arm = extract / "fixed_case_studies" / "four_arm" / "arm_summary.csv"
    original = arm.read_bytes()
    lines = original.decode(encoding="utf-8").splitlines()
    row_index = next(i for i, line in enumerate(lines) if line.startswith("1,target_only,"))
    fields = lines[row_index].split(",")
    assert fields[3].startswith("1.304893")
    fields[3] = "1.404893" + fields[3][len("1.304893"):]
    lines[row_index] = ",".join(fields)
    arm.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tampered = _run_check(extract)
    print("TAMPERED SOURCE TRANSCRIPT")
    print(tampered.stdout)
    print(tampered.stderr)
    assert tampered.returncode != 0
    combined = tampered.stdout + tampered.stderr
    assert "fixed_case_studies/four_arm/arm_summary.csv" in combined
    assert "p2_3/main/table_four_arm.tex:arm/1_target_only:median" in combined
    assert "1.405" in combined
    arm.write_bytes(original)
    assert _run_check(extract).returncode == 0

    manifest = extract / "fixed_case_studies" / "four_arm" / "MANIFEST.json"
    manifest_original = manifest.read_bytes()
    payload = json.loads(manifest_original)
    payload["tampered"] = True
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tampered_manifest = _run_check(extract)
    print("TAMPERED MANIFEST TRANSCRIPT")
    print(tampered_manifest.stdout)
    print(tampered_manifest.stderr)
    assert tampered_manifest.returncode != 0
    mall = tampered_manifest.stdout + tampered_manifest.stderr
    assert "fixed_case_studies/four_arm/MANIFEST.json" in mall
    assert "pinned bundle manifest changed" in mall
    assert "affected row" in mall
    assert "p2_3/main/table_four_arm.tex:" in mall
    manifest.write_bytes(manifest_original)
    assert _run_check(extract).returncode == 0

    # A missing registered input fails naming the path without a traceback.
    missing_target = extract / "fixed_case_studies" / "four_arm" / "arm_summary.csv"
    missing_original = missing_target.read_bytes()
    missing_target.unlink()
    missing = _run_check(extract)
    assert missing.returncode != 0
    mout = missing.stdout + missing.stderr
    assert "missing input fixed_case_studies/four_arm/arm_summary.csv" in mout
    assert "Traceback" not in mout
    missing_target.write_bytes(missing_original)
    assert _run_check(extract).returncode == 0


def test_tampered_table_decimal_claim_and_ceiling_red_naming_row(tmp_path):
    out = tmp_path / "out"
    p23.build(out)
    ok, errors, _ = p23.check(out)
    assert ok, errors

    table_path = out / "main" / "table_negative_control.tex"
    original_table = table_path.read_text(encoding="utf-8")
    assert "1.3942" in original_table
    table_path.write_text(original_table.replace("1.3942", "1.4942", 1), encoding="utf-8")
    ok, errors, _ = p23.check(out)
    assert not ok
    joined = "\n".join(errors)
    assert "1.4942" in joined
    assert "p2_3/main/table_negative_control.tex:arm/transfer_gold:median" in joined or "claim value 1.3942 is not printed" in joined
    table_path.write_text(original_table, encoding="utf-8")
    assert p23.check(out)[0]

    # Dropping a printed decimal must name the claim row.
    table_path.write_text(original_table.replace("0.0825", "", 1), encoding="utf-8")
    ok, errors, _ = p23.check(out)
    assert not ok
    joined = "\n".join(errors)
    assert "p2_3/main/table_negative_control.tex:paired/gold_vs_smp:median_paired_diff" in joined
    table_path.write_text(original_table, encoding="utf-8")
    assert p23.check(out)[0]

    # A changed claim value or seed label must name the claim row.
    claims_path = out / "claims_draft_p2_3.json"
    original_claims = claims_path.read_text(encoding="utf-8")
    claims_payload = json.loads(original_claims)
    target_claim = next(c for c in claims_payload["claims"] if c["id"].endswith("table_calibration.tex:calibration/stocks/2023-01-01/seasonal_reg_on:empirical_coverage"))
    target_claim["value"] = "0.9999"
    claims_path.write_text(json.dumps(claims_payload, indent=2) + "\n", encoding="utf-8")
    ok, errors, _ = p23.check(out)
    assert not ok
    joined = "\n".join(errors)
    assert target_claim["id"] in joined
    assert "committed value" in joined

    # A seed-rule suffix dropped from a null-seed aggregate claim names the row.
    claims_payload = json.loads(original_claims)
    null_claim = next(c for c in claims_payload["claims"] if c["seed"] is None)
    null_claim["text"] = "P2-3 aggregate without the documented seed rule"
    claims_path.write_text(json.dumps(claims_payload, indent=2) + "\n", encoding="utf-8")
    ok, errors, _ = p23.check(out)
    assert not ok
    assert null_claim["id"] in "\n".join(errors)
    claims_path.write_text(original_claims, encoding="utf-8")
    assert p23.check(out)[0]

    # A changed ceiling/caveat label in a table must red the table comparison.
    ceiling_path = out / "main" / "table_negative_control.tex"
    ceiling_original = ceiling_path.read_text(encoding="utf-8")
    assert "no significance, selection, ranking" in ceiling_original
    ceiling_path.write_text(
        ceiling_original.replace("no significance, selection, ranking", "significant, selection, ranking", 1),
        encoding="utf-8",
    )
    ok, errors, _ = p23.check(out)
    assert not ok
    assert any("committed table differs from the rebuilt table" in e for e in errors)
    ceiling_path.write_text(ceiling_original, encoding="utf-8")
    assert p23.check(out)[0]


# ---------------------------------------------------------------------------
# (f) package fixed point, manifest and documentation
# ---------------------------------------------------------------------------


def test_committed_check_is_green_at_head():
    checked = subprocess.run(
        [sys.executable, str(BUILD), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr
    assert "CHECK OK" in checked.stdout
    assert "9 tables" in checked.stdout
    assert f"{EXPECTED_CLAIMS} claims" in checked.stdout
    assert f"{EXPECTED_GAPS} gaps" in checked.stdout


def test_package_manifest_and_sha256sums_consistent():
    package = PACKAGE
    manifest = json.loads((package / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["task_id"] == "T-038"
    assert manifest["base_sha"] == p23.BASE_SHA
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["code_head_sha"])
    assert manifest["code_head"] == manifest["code_head_sha"]
    assert manifest["code_head_semantics"]
    assert manifest["seeds"]["fits_run_by_this_package"] == 0
    assert manifest["claims"]["count"] == EXPECTED_CLAIMS
    assert manifest["claims"]["table_decimals"] == EXPECTED_CLAIMS
    assert manifest["claims"]["table_decimals_by_table"] == EXPECTED_DECIMALS
    assert manifest["tables_count"] == 9
    assert manifest["gaps"]["count"] == EXPECTED_GAPS
    assert len(manifest["inputs"]) == len(p23.INPUTS)
    assert manifest["code"]["build.py"] == _sha(package / "build.py")
    assert manifest["code"]["__init__.py"] == _sha(package / "__init__.py")
    assert manifest["docs"]["README.md"] == _sha(package / "README.md")
    assert manifest["docs"]["DISCLOSURES.md"] == _sha(package / "DISCLOSURES.md")
    for relpath, recorded in manifest["outputs"].items():
        assert _sha(REPO_ROOT / relpath) == recorded, relpath
    for relpath, recorded in manifest["tables"].items():
        assert _sha(REPO_ROOT / relpath) == recorded["sha256"], relpath
    for relpath, entry in manifest["inputs"].items():
        assert _sha(REPO_ROOT / relpath) == entry["sha256"], relpath
        assert entry["tracked"] is True and entry["ignored"] is False, relpath
    for bundle, pin in p23.EXPECTED_MANIFEST_SHA.items():
        assert manifest["bundle_manifests"][bundle] == pin
    assert manifest["sha256sums"]["manifest_inside_sums"] is True
    assert manifest["sha256sums"]["readme_inside_sums"] is True

    sums = (package / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    listed = {}
    for line in sums:
        digest, relpath = line.split("  ", 1)
        assert relpath.startswith("fixed_case_studies/p2_3_evidence/"), relpath
        listed[relpath] = digest
    assert "fixed_case_studies/p2_3_evidence/MANIFEST.json" in listed
    assert "fixed_case_studies/p2_3_evidence/README.md" in listed
    assert "fixed_case_studies/p2_3_evidence/DISCLOSURES.md" in listed
    expected = {
        p.relative_to(REPO_ROOT).as_posix()
        for p in package.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }
    assert set(listed) == expected
    for relpath, digest in listed.items():
        assert _sha(REPO_ROOT / relpath) == digest, relpath
    assert "MANIFEST_SHA" not in manifest


def test_disclosures_readme_and_repo_readme_are_refreshed():
    disclosures = (PACKAGE / "DISCLOSURES.md").read_text(encoding="utf-8")
    assert "supersede" in disclosures
    assert "NOT complete" in disclosures
    for marker in (
        "## (i)", "## (ii)", "## (iii)", "## (iv)", "## (v)", "## (vi)",
        "P2-3 action-item evidence checklist", "37", "22", "B-07", "27/96",
        "114", "13", "0/24", "approximate", "not point-in-time",
        "smoothing_not_required", "sensitivity_not_required", "no_empirical_claim",
    ):
        assert marker in disclosures, marker
    readme = (PACKAGE / "README.md").read_text(encoding="utf-8")
    for relpath in p23.TABLE_FILES:
        assert Path(relpath).name in readme
    for needle in ("--check", "--json", "--freeze-manifest", "fixed point", "NOT complete"):
        assert needle in readme
    for bundle, pin in p23.EXPECTED_MANIFEST_SHA.items():
        assert pin in disclosures, bundle
        assert pin in readme, bundle
    package_manifest_sha = _sha(PACKAGE / "MANIFEST.json")
    repo_readme = (REPO_ROOT / "fixed_case_studies" / "README.md").read_text(encoding="utf-8")
    assert "### 3.17" in repo_readme
    assert "fixed_case_studies/p2_3_evidence" in repo_readme
    assert package_manifest_sha in repo_readme
    assert "P2-3/B-05/B-06" in repo_readme or "P2-3, B-05 and B-06" in repo_readme
