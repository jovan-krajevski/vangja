"""Tests for the JSS benchmark/computational-details builder (T-027, B-06 WORK half).

The builder must be clone-reproducible: these tests prove that it reuses the
T-026 input registry, reads only tracked non-gitignored bundle files, re-derives
every JSS claim from the committed artifacts, agrees with the main-manuscript
claims on the shared cells, snapshots the frozen environment without hand-typed
versions, is byte-deterministic, and that a build never writes under ``paper``.

Four red-before probes run in a minimal copy of the tree: a tampered committed
aggregate (``--check`` must name the claim row), a perturbed recorded
environment version (``--check`` must name the environment field), a dropped
BLOCKS entry and a moved API citation (the last two live with the examples in
``tests/test_jss_examples.py``).  No existing test is modified.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies.jss_paper import build as jss
from fixed_case_studies.paper_tables import build as pt

BUILD = REPO_ROOT / "fixed_case_studies" / "jss_paper" / "build.py"
PACKAGE = REPO_ROOT / "fixed_case_studies" / "jss_paper"
GENERATED = PACKAGE / "generated"
BLOCKS = REPO_ROOT / "examples" / "jss" / "BLOCKS.json"
JSS_TABLES = {
    "jss/table_jss_stocks_confirmation.tex": "main/table_stocks_confirmation.tex",
    "jss/table_jss_smart_home_development.tex": "main/table_smart_home_development.tex",
}
CLAIM_FIELDS = {"id", "paper", "value", "text", "artifact", "manifest_sha", "config", "seed"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_file(relative: str, destination: Path) -> None:
    source = REPO_ROOT / relative
    assert source.is_file(), relative
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())


def make_minimal_tree(destination: Path) -> Path:
    """Copy only the registered inputs and the code the builder needs."""
    required = [
        "pyproject.toml",
        "uv.lock",
        "PROGRESS.md",
        "fixed_case_studies/__init__.py",
        "fixed_case_studies/paper_tables/__init__.py",
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/jss_paper/build.py",
        "fixed_case_studies/jss_paper/environment.json",
        "examples/jss/BLOCKS.json",
    ]
    required.extend(sorted(pt.INPUTS))
    for relative in required:
        _copy_file(relative, destination)
    for path in GENERATED.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            relative = path.relative_to(REPO_ROOT).as_posix()
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    return destination


def _run_check(tree: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, str(tree / "fixed_case_studies" / "jss_paper" / "build.py"), "--check"],
        cwd=tree,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_builder_reuses_the_t026_registry():
    from fixed_case_studies.paper_tables import build as reference

    assert jss.pt is reference
    assert set(jss.SOURCE_TABLES) <= set(pt.TABLE_FILES)
    source = BUILD.read_text(encoding="utf-8")
    assert "results/" not in source
    assert "units_" not in source
    assert "paper_tables" in source
    claims = _load(GENERATED / "claims_draft_jss.json")["claims"]
    assert claims
    for claim in claims:
        assert claim["artifact"] in pt.INPUTS, claim["artifact"]


def test_registered_inputs_are_tracked_and_not_gitignored():
    if not (REPO_ROOT / ".git").exists():
        # Documented fallback for a committed-only extract: the git probes cannot
        # run, so validate_inputs records tracked=null and still checks every sha.
        facts, _problems = pt.validate_inputs(REPO_ROOT)
        assert facts and set(facts[0].__dict__) >= {"path", "sha256", "tracked"}
        assert all(fact.tracked is None for fact in facts)
        assert all(len(fact.sha256) == 64 for fact in facts)
        return
    for relative in pt.INPUTS:
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", relative],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
            text=True,
        )
        assert tracked.returncode == 0, f"{relative} is not tracked: {tracked.stderr}"
        ignored = subprocess.run(
            ["git", "check-ignore", "-v", "--", relative],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
            text=True,
        )
        assert ignored.returncode == 1, f"{relative} is gitignored: {ignored.stdout}"


def test_claim_schema_and_one_per_printed_decimal():
    payload = _load(GENERATED / "claims_draft_jss.json")
    assert payload["schema"] == "vangja-claims/1"
    assert payload["paper"] == "jss"
    claims = payload["claims"]
    assert len(claims) == 50
    ids = [claim["id"] for claim in claims]
    assert len(set(ids)) == len(ids)
    for claim in claims:
        assert set(claim) == CLAIM_FIELDS, claim["id"]
        assert claim["paper"] == "jss"
        assert claim["id"].startswith("jss:")
        assert claim["artifact"] in pt.INPUTS
        assert len(claim["manifest_sha"]) == 64
        assert claim["text"]
    printed = 0
    for relpath in JSS_TABLES:
        text = (GENERATED / relpath).read_text(encoding="utf-8")
        tokens = pt.normalise_tokens(text)
        printed += len(tokens)
    assert printed == len(claims) == 50
    assert sorted(claim["value"] for claim in claims) == sorted(
        token
        for relpath in JSS_TABLES
        for token in pt.normalise_tokens((GENERATED / relpath).read_text(encoding="utf-8"))
    )


def test_jss_and_main_claims_agree_on_shared_cells():
    jss_claims = {claim["id"]: claim for claim in _load(GENERATED / "claims_draft_jss.json")["claims"]}
    main_claims = {
        claim["id"]: claim
        for claim in _load(REPO_ROOT / "fixed_case_studies" / "paper_tables" / "generated" / "claims_draft.json")[
            "claims"
        ]
    }
    shared = 0
    for jss_id, jss_claim in jss_claims.items():
        main_id = jss_id.removeprefix("jss:")
        assert main_id in main_claims, jss_id
        main = main_claims[main_id]
        for key in ("value", "artifact", "manifest_sha", "config", "seed", "text"):
            assert jss_claim[key] == main[key], f"{jss_id}: {key} diverges from the main claim"
        shared += 1
    assert shared == 50
    for jss_relpath, main_relpath in JSS_TABLES.items():
        jss_text = (GENERATED / jss_relpath).read_text(encoding="utf-8")
        main_text = (
            REPO_ROOT / "fixed_case_studies" / "paper_tables" / "generated" / main_relpath
        ).read_text(encoding="utf-8")
        assert pt.normalise_tokens(jss_text) == pt.normalise_tokens(main_text)
        assert main_text in jss_text


def test_t026_outputs_are_byte_identical_to_their_manifest():
    ok, errors, summary = pt.check()
    assert ok, errors
    assert summary["tables"] == 7
    manifest = _load(REPO_ROOT / "fixed_case_studies" / "paper_tables" / "MANIFEST.json")
    for relative, digest in manifest["outputs"].items():
        assert _sha(REPO_ROOT / relative) == digest, relative
    if (REPO_ROOT / ".git").exists():
        base = subprocess.run(
            ["git", "merge-base", "HEAD", "vangja_loop_20261018"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        assert len(base) == 40, "cannot resolve the vangja_loop_20261018 merge base"
        diff = subprocess.run(
            [
                "git",
                "diff",
                "--quiet",
                base,
                "HEAD",
                "--",
                "fixed_case_studies/paper_tables",
                "tests/test_paper_tables.py",
            ],
            cwd=REPO_ROOT,
            check=False,
        )
        assert diff.returncode == 0, "the T-026 package or its test changed since the branch base"


def test_two_builds_are_byte_identical():
    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        jss.build(first)
        jss.build(second)
        left = {
            path.relative_to(first).as_posix(): _sha(path)
            for path in Path(first).rglob("*")
            if path.is_file()
        }
        right = {
            path.relative_to(second).as_posix(): _sha(path)
            for path in Path(second).rglob("*")
            if path.is_file()
        }
        assert left == right
        assert set(left) == {
            "jss/table_jss_stocks_confirmation.tex",
            "jss/table_jss_smart_home_development.tex",
            "jss/computational_details.tex",
            "claims_draft_jss.json",
            "computational_details.json",
            "gaps.csv",
        }


def test_check_is_green_and_counts_match():
    ok, errors, summary = jss.check()
    assert ok, errors
    assert summary["tables"] == 2
    assert summary["claims"] == 50
    assert summary["table_decimals"] == 50
    assert summary["gaps"] == 1
    assert summary["paper_sha256"] == _load(BLOCKS)["paper_sha256"]


def test_local_manuscript_hash_mismatch_is_rejected(tmp_path, monkeypatch):
    blocks = tmp_path / "examples" / "jss" / "BLOCKS.json"
    blocks.parent.mkdir(parents=True)
    paper = tmp_path / "paper" / "jss" / "paper.tex"
    paper.parent.mkdir(parents=True)
    paper.write_text("local manuscript\n", encoding="utf-8")
    blocks.write_text(json.dumps({"paper_sha256": "0" * 64}), encoding="utf-8")
    monkeypatch.setattr(jss, "ROOT", tmp_path)
    monkeypatch.setattr(jss, "BLOCKS_PATH", blocks)
    with pytest.raises(jss.BuildError, match="paper/jss/paper.tex sha256"):
        jss._paper_sha256()
    # A clean clone without the local manuscript trusts the committed registry.
    paper.unlink()
    assert jss._paper_sha256() == "0" * 64
    # A matching local manuscript is accepted.
    paper.write_text("local manuscript\n", encoding="utf-8")
    matching = hashlib.sha256(paper.read_bytes()).hexdigest()
    blocks.write_text(json.dumps({"paper_sha256": matching}), encoding="utf-8")
    assert jss._paper_sha256() == matching


def test_environment_snapshot_matches_the_frozen_install():
    committed = _load(PACKAGE / "environment.json")
    live = jss.snapshot_environment(REPO_ROOT)
    assert jss.drift_view(committed) == jss.drift_view(live)
    assert committed["python"]["version"]
    assert live["python"]["version"]
    assert committed["python"]["implementation"] == live["python"]["implementation"]
    assert committed["schema"] == jss.ENV_SCHEMA
    assert committed["distributions"]["pymc"]["lock"] == "6.4.0"
    assert committed["distributions"]["numpyro"]["lock"] == "0.22.0"
    assert committed["blackjax"]["installed"] is False
    assert committed["blackjax"]["in_lock"] is False
    assert len(committed["uv_lock"]["sha256"]) == 64
    assert committed["seeds"]["examples"] == 42
    assert "seed_for(oi, ci)" in committed["seeds"]["confirmation_seed_rule"]["cell_seed"]
    assert committed["timing"]["claimed"] is False


def test_computational_details_are_generated_from_environment_json():
    environment = _load(PACKAGE / "environment.json")
    payload = _load(GENERATED / "computational_details.json")
    text = (GENERATED / "jss" / "computational_details.tex").read_text(encoding="utf-8")
    assert payload["schema"] == jss.DETAILS_SCHEMA
    assert payload["source"] == "environment.json"
    for name in jss.DISTRIBUTIONS:
        assert payload["distributions"][name] == environment["distributions"][name]
        assert environment["distributions"][name]["lock"]
        assert f"\\texttt{{{environment['distributions'][name]['lock']}}}" in text
    assert payload["python_version"] == environment["python"]["version"]
    assert payload["uv_lock_sha256"] == environment["uv_lock"]["sha256"]
    assert payload["uv_lock_sha256"] in text
    assert payload["example_seed"] == 42
    assert payload["confirmation_seed_rule"] == environment["seeds"]["confirmation_seed_rule"]
    formula = environment["seeds"]["confirmation_seed_rule"]["cell_seed"].split(" (")[0].strip()
    assert formula.replace("_", "\\_") in text
    assert payload["blackjax_installed"] is False
    assert "not installed" in text
    assert payload["timing_claimed"] is False
    assert "elapsed" not in text.lower()
    assert "seconds" not in text.lower()


def test_gaps_has_only_the_named_timing_gap():
    with open(GENERATED / "gaps.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    row = rows[0]
    assert row["table"] == "jss/benchmark"
    assert row["row"] == "jss/timing"
    assert "DEVICE_BENCHMARK.md" in row["reason"]
    assert "manifest" in row["reason"]
    assert "freeze a device/timing benchmark" in row["reason"]
    assert "omit timing" in row["reason"]
    assert "manifest" in row["missing_artifact"]


def test_build_writes_only_under_generated():
    def paper_snapshot():
        paper = REPO_ROOT / "paper"
        if not paper.exists():
            return None
        return {
            path.relative_to(REPO_ROOT).as_posix(): _sha(path)
            for path in paper.rglob("*")
            if path.is_file()
        }

    before_paper = paper_snapshot()
    before = {
        path.relative_to(REPO_ROOT).as_posix(): _sha(path)
        for path in PACKAGE.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    with tempfile.TemporaryDirectory() as tmp:
        result = jss.build(tmp)
        written = {
            path.relative_to(tmp).as_posix()
            for path in Path(tmp).rglob("*")
            if path.is_file()
        }
        assert written == {
            "jss/table_jss_stocks_confirmation.tex",
            "jss/table_jss_smart_home_development.tex",
            "jss/computational_details.tex",
            "claims_draft_jss.json",
            "computational_details.json",
            "gaps.csv",
        }
        assert set(result.tables) == set(JSS_TABLES)
    after = {
        path.relative_to(REPO_ROOT).as_posix(): _sha(path)
        for path in PACKAGE.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    assert before == after
    assert paper_snapshot() == before_paper
    assert not (REPO_ROOT / "paper").exists() or (REPO_ROOT / "paper").is_dir()


def test_tampered_aggregate_fails_check_and_names_the_row():
    """Red-before: one altered committed aggregate value must name the claim row."""
    with tempfile.TemporaryDirectory() as tmp:
        tree = make_minimal_tree(Path(tmp))
        assert _run_check(tree).returncode == 0
        progress = tree / "PROGRESS.md"
        text = progress.read_text(encoding="utf-8")
        assert "| `main` | 0.851 | 12 | 100% | 0 |" in text
        progress.write_text(
            text.replace("| `main` | 0.851 | 12 | 100% | 0 |", "| `main` | 0.999 | 12 | 100% | 0 |", 1),
            encoding="utf-8",
        )
        completed = _run_check(tree)
    assert completed.returncode != 0
    output = completed.stderr + completed.stdout
    assert "jss:main/table_smart_home_development.tex:main:median" in output
    assert "0.851" in output and "0.999" in output


def test_environment_version_drift_fails_check():
    """Red-before: a perturbed recorded version must name the environment field."""
    with tempfile.TemporaryDirectory() as tmp:
        tree = make_minimal_tree(Path(tmp))
        environment_path = tree / "fixed_case_studies" / "jss_paper" / "environment.json"
        environment = _load(environment_path)
        environment["distributions"]["pymc"]["lock"] = "0.0.1"
        environment_path.write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
        completed = _run_check(tree)
    assert completed.returncode != 0
    output = completed.stderr + completed.stdout
    assert "environment.json.distributions.pymc.lock" in output


def test_git_archive_head_extract_builds():
    if not (REPO_ROOT / ".git").exists():
        # This tree is itself the committed-only extract the test describes, so
        # assert the documented fallback directly instead of skipping.
        assert not (REPO_ROOT / "paper").exists()
        assert not (REPO_ROOT / "fixed_case_studies" / "stocks" / "results").exists()
        completed = _run_check(REPO_ROOT)
        assert completed.returncode == 0, completed.stderr[-3000:]
        return
    archive = subprocess.run(
        ["git", "archive", "HEAD"], cwd=REPO_ROOT, capture_output=True, check=True
    ).stdout
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(archive)) as handle:
            handle.extractall(tree, filter="tar")
        assert (tree / "fixed_case_studies" / "jss_paper" / "build.py").is_file(), (
            "the JSS package must be committed at HEAD"
        )
        assert not (tree / "paper").exists()
        assert not (tree / "fixed_case_studies" / "stocks" / "results").exists()
        completed = _run_check(tree)
    assert completed.returncode == 0, completed.stderr[-3000:]


def test_package_manifest():
    path = PACKAGE / "MANIFEST.json"
    assert path.is_file(), "MANIFEST.json must be frozen and committed at HEAD"
    manifest = _load(path)
    assert manifest["task_id"] == "T-027"
    assert manifest["paper"]["sha256"] == _load(BLOCKS)["paper_sha256"]
    assert len(manifest["code_head_sha"]) == 40
    assert "the commit whose tree contains" in manifest["code_head_semantics"]
    assert manifest["claims"]["count"] == 50
    assert manifest["claims"]["paper"] == "jss"
    assert manifest["claims"]["id_prefix"] == "jss:"
    for relative, digest in manifest["outputs"].items():
        assert _sha(REPO_ROOT / relative) == digest, relative
    environment = manifest["environment"]
    assert _sha(REPO_ROOT / environment["path"]) == environment["sha256"]
    assert _sha(PACKAGE / "build.py") == manifest["code"]["build.py"]
    assert manifest["gaps"][0]["row"] == "jss/timing"
    sums = (PACKAGE / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert len(sums) == 10
    for line in sums:
        digest, relative = line.split("  ", 1)
        assert relative.startswith("fixed_case_studies/jss_paper/"), relative
        assert _sha(REPO_ROOT / relative) == digest, relative
