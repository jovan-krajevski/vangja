"""Tests for the T-028 provenance freeze and the historical reproduction attempt.

The test file is intentionally self-contained and offline: it resolves the
historical anchors with local git objects, recomputes every quoted sha256,
runs the attempt harness into ``tmp_path`` directories and re-checks the
committed bundle. It runs no fit, no data fetch and no network call.
"""

from __future__ import annotations

import ast
import collections
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE = REPO_ROOT / "fixed_case_studies" / "historical_provenance"
ATTEMPT = BUNDLE / "attempt_reproduction.py"
PROVENANCE = REPO_ROOT / "PROVENANCE.md"
STABLE_FILES = ("anchors.json", "comparison.csv", "discrepancies.csv")
VERDICTS = {"definitional_mismatch", "not_comparable", "exact_match"}
CATEGORIES = {
    "environment",
    "dependency",
    "data",
    "api",
    "metric",
    "branch",
    "release-artifact",
}
FORBIDDEN_COLUMNS = ("delta", "improvement", "worse", "rank", "better_by")
# WS-H-001's command greps for these three alternatives over
# fixed_case_studies/ with only reaudit/ excluded, so any literal occurrence in
# this bundle's own text would stale that row's recorded (empty) match section.
WS_H_001_TOKENS = ("best per-series", "per-series best", "ablation reference")
HISTORICAL_PATH = re.compile(r"(?<!fixed_)case_studies/")
HEX40 = re.compile(r"\b[0-9a-f]{40}\b")
HEX64 = re.compile(r"\b[0-9a-f]{64}\b")
CITATION = re.compile(
    r"((?:[\w.-]+/)+[\w.-]+\.(?:py|md|json|csv|toml|lock|tex|cfg))"
    r":(\d+)(?:-(\d+))?"
)


def git(*args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr}"
    return proc.stdout


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def blob(commit: str, path: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", f"{commit}:{path}"],
        capture_output=True,
        check=True,
        timeout=120,
    ).stdout


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def git_returncode(*args: str) -> int:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    ).returncode


@pytest.fixture(scope="module")
def anchors_doc() -> dict:
    return load_json(BUNDLE / "anchors.json")


@pytest.fixture(scope="module")
def manifest() -> dict:
    return load_json(BUNDLE / "MANIFEST.json")


@pytest.fixture(scope="module")
def discrepancies() -> list[dict]:
    return load_csv(BUNDLE / "discrepancies.csv")


@pytest.fixture(scope="module")
def comparison() -> list[dict]:
    return load_csv(BUNDLE / "comparison.csv")


@pytest.fixture(scope="module")
def sha256sums() -> dict:
    entries = {}
    for line in (BUNDLE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, _, relpath = line.partition("  ")
        assert relpath, f"malformed SHA256SUMS line: {line!r}"
        entries[relpath] = digest
    return entries


@pytest.fixture(scope="module")
def provenance_lines() -> list[str]:
    return PROVENANCE.read_text(encoding="utf-8").splitlines()


@pytest.fixture(scope="module")
def provenance_sections(provenance_lines) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current = "preamble"
    for line in provenance_lines:
        match = re.match(r"^## (\d+)\.", line)
        if match:
            current = match.group(1)
            sections[current] = []
            continue
        sections.setdefault(current, []).append(line)
    return sections


@pytest.fixture(scope="session")
def attempt_runs(tmp_path_factory):
    out_a = tmp_path_factory.mktemp("attempt-a")
    out_b = tmp_path_factory.mktemp("attempt-b")
    before = git("status", "--porcelain")
    runs = []
    for out in (out_a, out_b):
        proc = subprocess.run(
            [sys.executable, str(ATTEMPT), "--out", str(out)],
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        runs.append(proc)
    after = git("status", "--porcelain")
    return out_a, out_b, runs, before, after


# ---------------------------------------------------------------------------
# Anchors
# ---------------------------------------------------------------------------


def test_anchor_schema_and_resolution(anchors_doc):
    anchors = anchors_doc["anchors"]
    assert anchors_doc["task_id"] == "T-028"
    assert anchors_doc["plan_item"] == "P0-1"
    assert len(anchors) == 4
    refs = {anchor["ref"] for anchor in anchors}
    assert refs == {"8028c51", "74962f7", "0.2.4", "d7937e1"}
    anchor_log = (BUNDLE / "attempt" / "01_anchor_resolution.log").read_text(
        encoding="utf-8"
    )
    for anchor in anchors:
        for key in (
            "id",
            "dataset",
            "kind",
            "dataset_ref",
            "ref",
            "resolved_commit",
            "resolve_command",
            "object_command",
            "commit_metadata",
            "containment",
            "tree_inventory",
            "network_loaders",
            "produced",
            "outputs_today",
            "note",
        ):
            assert key in anchor, f"{anchor.get('id')}: missing {key}"
        assert anchor["kind"] in {"branch", "tag", "commit", "release"}
        resolved = git("rev-parse", f"{anchor['ref']}^{{commit}}").strip()
        assert resolved == anchor["resolved_commit"], anchor["id"]
        git("cat-file", "-e", anchor["resolved_commit"])
        containment = anchor["containment"]
        # The containment record is deliberately clone-independent: the live
        # per-ref enumeration depends on which refs exist in the checkout (a
        # clone has no refs/heads/main and need not carry
        # origin/stocks_use_case), so only the frozen classification and the
        # live transcript are stable. See README.md 'Prerequisites'.
        assert set(containment) == {
            "checked_with",
            "classification",
            "remote_tracking_only",
            "local_ref",
            "remote_ref",
            "recorded_in",
            "live_refs_log",
            "reproduce_requires",
        }, anchor["id"]
        assert containment["classification"] in {
            "local_branch",
            "remote_tracking_only",
        }, anchor["id"]
        assert containment["remote_tracking_only"] == (
            containment["classification"] == "remote_tracking_only"
        ), anchor["id"]
        assert containment["live_refs_log"] == (
            "attempt/01_anchor_resolution.log"
        ), anchor["id"]
        assert containment["reproduce_requires"] == [
            ref
            for ref in (containment["local_ref"], containment["remote_ref"])
            if ref
        ], anchor["id"]
        for key in ("local_ref", "remote_ref"):
            ref = containment[key]
            if ref is None:
                continue
            assert ref.startswith(("refs/heads/", "refs/remotes/")), ref
            # The committed transcript records one live observation per
            # recorded ref: present-and-contains, absent-in-this-checkout, or
            # present-with-a-different-value. That line is the documented
            # fallback when a clone does not carry the ref.
            assert f"{key}={ref}:" in anchor_log, (anchor["id"], key, ref)
        # Re-derive the classification from the live refs where they exist:
        # the frozen value must still describe the checkout that has them.
        local_ref, remote_ref = containment["local_ref"], containment["remote_ref"]
        local_live = (
            local_ref is not None
            and git_returncode("rev-parse", "--verify", "--quiet", local_ref) == 0
            and git_returncode(
                "merge-base", "--is-ancestor", anchor["resolved_commit"], local_ref
            )
            == 0
        )
        remote_live = (
            remote_ref is not None
            and git_returncode("rev-parse", "--verify", "--quiet", remote_ref) == 0
            and git_returncode(
                "merge-base", "--is-ancestor", anchor["resolved_commit"], remote_ref
            )
            == 0
        )
        if local_live:
            assert containment["classification"] == "local_branch", anchor["id"]
        elif local_ref is None and remote_live:
            assert containment["classification"] == "remote_tracking_only", (
                anchor["id"]
            )
        # Otherwise the recorded local ref is absent in this checkout (a clone
        # has no refs/heads/main while origin/main still contains the commit),
        # so the live ref graph cannot falsify the record; the transcript line
        # asserted above is the documented fallback.
        for entry in anchor["tree_inventory"]:
            listing = git(
                "ls-tree", "-r", "--name-only", anchor["resolved_commit"],
                "--", entry["path"],
            )
            assert entry["entries"] == len(
                [line for line in listing.splitlines() if line]
            ), (anchor["id"], entry["path"])
        assert (
            f"git for-each-ref --contains {anchor['resolved_commit']}"
            in anchor_log
        ), anchor["id"]
        assert (
            f"recorded_classification={containment['classification']}"
            in anchor_log
        ), anchor["id"]
        if anchor["id"] in {"smart_home-main", "stocks-stocks_use_case"}:
            loaders = anchor["network_loaders"]
            assert loaders["path"] == "src/vangja/datasets/loaders.py", anchor["id"]
            assert loaders["requires_network_call"] is True, anchor["id"]
            calls = loaders["dataset_download_calls"]
            assert calls, anchor["id"]
            assert {call["function"] for call in calls} == {
                "load_kaggle_temperature",
                "load_smart_home_readings",
            }, anchor["id"]
            assert all(
                call["call"] == "kagglehub.dataset_download" for call in calls
            ), anchor["id"]
            assert sha256_bytes(
                blob(anchor["resolved_commit"], loaders["path"])
            ) == loaders["blob_sha256"], anchor["id"]
    manifest = anchors_doc["data_manifest"]
    assert manifest["path"] == "fixed_case_studies/smart_home/data_sha256.json"
    for key in ("head", "evidence"):
        entry = manifest[key]
        commit = entry.get("commit", "HEAD")
        payload = blob(commit, manifest["path"])
        assert sha256_bytes(payload) == entry["blob_sha256"], key
        assert {
            name: value
            for name, value in json.loads(payload.decode("utf-8"))["files"].items()
        } == entry["file_sha256"], key
    assert manifest["identical_file_shas"] is (
        manifest["head"]["file_sha256"] == manifest["evidence"]["file_sha256"]
    )
    assert manifest["payloads_in_git"] is False


def test_anchors_match_provenance_rows(anchors_doc, provenance_sections):
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in provenance_sections["1"]:
        if line.startswith("|"):
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    assert blocks, "no markdown table in section 1"
    table = [
        line
        for line in blocks[0]
        if not line.startswith("| anchor") and not line.startswith("|---")
    ]
    assert len(table) == len(anchors_doc["anchors"])
    for anchor in anchors_doc["anchors"]:
        rows = [line for line in table if anchor["dataset_ref"] in line]
        assert len(rows) == 1, anchor["dataset_ref"]
        assert anchor["resolved_commit"] in rows[0]
        assert anchor["resolve_command"] in rows[0]
    listed = {
        commit
        for line in table
        for commit in HEX40.findall(line)
    }
    assert listed == {anchor["resolved_commit"] for anchor in anchors_doc["anchors"]}


def test_historical_output_shas_recompute(anchors_doc, provenance_lines):
    quoted = [line for line in provenance_lines if HISTORICAL_PATH.search(line)]
    assert quoted, "PROVENANCE.md quotes no historical path"
    for line in quoted:
        assert HEX40.search(line), line
        assert HEX64.search(line), line
        paths = re.findall(r"`(case_studies/[^`]+)`", line)
        assert len(paths) == 1, line
        commit = HEX40.search(line).group(0)
        digest = HEX64.search(line).group(0)
        assert sha256_bytes(blob(commit, paths[0])) == digest
    for anchor in anchors_doc["anchors"]:
        for output in anchor["outputs_today"]:
            assert (
                sha256_bytes(
                    blob(anchor["resolved_commit"], output["path"])
                )
                == output["blob_sha256"]
            )
            assert any(
                output["path"] in line and output["blob_sha256"] in line
                for line in provenance_lines
            )


# ---------------------------------------------------------------------------
# Current-number anchors
# ---------------------------------------------------------------------------


def test_current_artifact_shas_recompute(anchors_doc, provenance_lines):
    for artifact_id, entry in anchors_doc["current_artifacts"].items():
        assert sha256_file(REPO_ROOT / entry["path"]) == entry["sha256"], artifact_id
        matches = [
            line for line in provenance_lines if f"`{entry['path']}`" in line
        ]
        assert matches, artifact_id
        assert any(entry["sha256"] in line for line in matches), artifact_id
    confirmation = anchors_doc["current_artifacts"]["confirmation_bundle"]
    confirmation_manifest = load_json(REPO_ROOT / confirmation["path"])
    assert confirmation["run_commit_sha"] == confirmation_manifest["git"][
        "run_commit_sha"
    ]
    assert confirmation_manifest["census"]["cells_found"] == 96
    assert confirmation_manifest["census"]["cells_expected"] == 96
    assert set(confirmation["units_per_config"].values()) == {11421}
    assert (
        confirmation_manifest["progress_md"]["sha256"]
        == anchors_doc["current_artifacts"]["progress_md"]["sha256"]
    )


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def test_comparison_is_definitionally_honest(comparison, manifest):
    assert comparison, "comparison.csv is empty"
    header = list(comparison[0].keys())
    for column in header:
        for forbidden in FORBIDDEN_COLUMNS:
            assert forbidden not in column.lower(), column
    for row in comparison:
        assert row["verdict"] in VERDICTS, row["id"]
        assert re.fullmatch(r"[0-9a-f]{40}", row["source_commit"]), row["id"]
        assert (
            sha256_bytes(blob(row["source_commit"], row["source_path"]))
            == row["source_sha256"]
        ), row["id"]
        if row["definition_source_path"]:
            assert (
                sha256_bytes(
                    blob(row["source_commit"], row["definition_source_path"])
                )
                == row["definition_source_sha256"]
            ), row["id"]
        for pair in filter(None, row["current_artifacts"].split(";")):
            path, _, digest = pair.partition("=")
            assert sha256_file(REPO_ROOT / path) == digest, (row["id"], path)
    verdicts = collections.Counter(row["verdict"] for row in comparison)
    assert set(verdicts) <= VERDICTS
    assert verdicts["exact_match"] == 0
    assert verdicts["definitional_mismatch"] == 7
    assert verdicts["not_comparable"] == 2
    assert manifest["counts"]["comparison_verdicts"] == {
        verdict: verdicts.get(verdict, 0) for verdict in VERDICTS
    }
    kinds = {row["kind"] for row in comparison}
    assert kinds == {"metric_definition", "evaluation_stratum", "hyperparameter_match"}
    nearest = [
        row for row in comparison if row["kind"] == "hyperparameter_match"
    ]
    assert len(nearest) == 1
    assert "beta_sd" in nearest[0]["configuration_difference"]
    assert nearest[0]["historical_record"].startswith("15 rows")


# ---------------------------------------------------------------------------
# Discrepancies and bundle integrity
# ---------------------------------------------------------------------------


def test_discrepancies_are_evidenced(
    discrepancies, manifest, sha256sums, provenance_lines
):
    assert len(discrepancies) == 10
    assert {row["category"] for row in discrepancies} == CATEGORIES
    ids = [row["id"] for row in discrepancies]
    assert len(ids) == len(set(ids))
    bundle_files = dict(manifest["files"])
    bundle_files.update(manifest["logs"])
    for row in discrepancies:
        path = BUNDLE / row["evidence_path"]
        assert path.is_file(), f"{row['id']}: {row['evidence_path']}"
        digest = sha256_file(path)
        assert row["evidence_sha256"] == digest
        assert bundle_files[row["evidence_path"]]["sha256"] == digest
        assert sha256sums[row["evidence_path"]] == digest
        line = next(
            line for line in provenance_lines if line.startswith(f"| {row['id']} ")
        )
        assert row["evidence_path"] in line
        assert digest in line
        assert row["category"] in line
    counts = collections.Counter(row["category"] for row in discrepancies)
    assert manifest["counts"]["discrepancies_by_category"] == dict(counts)
    assert manifest["counts"]["discrepancies"] == len(discrepancies)


def test_bundle_manifest_and_sha256sums(manifest, sha256sums):
    assert manifest["schema"] == "vangja-historical-provenance-manifest/1"
    assert manifest["task_id"] == "T-028"
    assert manifest["origin"] == "REVIEW:P0-1"
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["base_sha"])
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["code_head"])
    git("cat-file", "-e", manifest["code_head"])
    git("merge-base", "--is-ancestor", manifest["base_sha"], manifest["code_head"])
    recorded = dict(manifest["files"])
    recorded.update(manifest["logs"])
    on_disk = {
        path.relative_to(BUNDLE).as_posix(): path
        for path in BUNDLE.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.name not in {"MANIFEST.json", "SHA256SUMS"}
    }
    assert set(recorded) == set(on_disk), (
        set(recorded) ^ set(on_disk)
    )
    for relpath, entry in recorded.items():
        assert sha256_file(on_disk[relpath]) == entry["sha256"], relpath
        assert on_disk[relpath].stat().st_size == entry["bytes"], relpath
        head_blob = blob(
            manifest["code_head"],
            f"fixed_case_studies/historical_provenance/{relpath}",
        )
        assert sha256_bytes(head_blob) == entry["sha256"], relpath
    assert set(sha256sums) == set(on_disk) | {"MANIFEST.json"}
    for relpath, digest in sha256sums.items():
        assert sha256_file(BUNDLE / relpath) == digest, relpath
    anchors_doc = load_json(BUNDLE / "anchors.json")
    assert manifest["non_claims"] == anchors_doc["non_claims"]


def test_provenance_reads_as_p0_1_record(
    anchors_doc, discrepancies, provenance_lines
):
    text = PROVENANCE.read_text(encoding="utf-8")
    anchors_section = "\n".join(
        line
        for line in provenance_lines
        if line.startswith(("| H", "| anchor"))
    )
    for needle in (
        "main@8028c51",
        "stocks_use_case@74962f7",
        "release 0.2.4",
        "smart-home evidence@d7937e1",
        "unverifiable offline",
        "pip download",
        "no delta",
        "P0-6",
        "P0-15",
        "P0-17",
        "readiness",
    ):
        assert needle in text, needle
    assert "smart_home" in anchors_section and "stocks" in anchors_section
    for claim in anchors_doc["non_claims"]:
        normalised = " ".join(claim.split())
        assert normalised in " ".join(text.split()), claim
    for row in discrepancies:
        assert row["evidence_path"] in text
        assert row["evidence_sha256"] in text


def test_provenance_file_line_citations_resolve(provenance_lines):
    citations = 0
    for line in provenance_lines:
        for match in CITATION.finditer(line):
            path, start, end = match.groups()
            target = REPO_ROOT / path
            assert target.exists(), f"missing cited file: {path}"
            line_count = len(target.read_text(encoding="utf-8").splitlines())
            first = int(start)
            last = int(end) if end else first
            assert 1 <= first <= last <= line_count, (path, first, last, line_count)
            citations += 1
    assert citations >= 10


def test_no_study_module_imports_the_bundle():
    """The historical reproduction stays out of the study pipeline.

    The one permitted non-test textual reference is the WS-I-011 citation path
    in the re-audit bundle: adding a ``*.py`` under ``fixed_case_studies/``
    forces that citation (see ``test_reaudit_reseal_is_evidence_preserving``),
    and a path in a citation tuple is not an import or a call.
    """
    import_line = re.compile(
        r"^\s*(?:from|import)\s+\S*(?:historical_provenance|attempt_reproduction)",
        re.MULTILINE,
    )
    mentions = []
    scanned = 0
    for root in (REPO_ROOT / "src", REPO_ROOT / "fixed_case_studies"):
        for path in root.rglob("*.py"):
            if BUNDLE in path.parents or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            assert not import_line.search(text), path
            if "historical_provenance" in text or "attempt_reproduction" in text:
                mentions.append(path.relative_to(REPO_ROOT).as_posix())
            scanned += 1
    assert scanned > 50
    assert mentions == ["fixed_case_studies/reaudit/run_audit.py"], mentions


def test_historical_sweep_is_not_a_selection_input():
    """Nothing in the study pipeline reads the historical smart-home CSVs.

    The one permitted mention outside this bundle is the re-audit bundle's
    citation/probe text, which names the historical paths to pin them; it is
    not a study read. The frozen smart-home configuration has no reference to
    the historical case-study tree at all.
    """
    needles = (
        "case_studies/smart_home/metrics.csv",
        "case_studies/smart_home/results_classical",
    )
    readers = []
    for root in (REPO_ROOT / "src", REPO_ROOT / "fixed_case_studies"):
        for path in root.rglob("*.py"):
            if BUNDLE in path.parents or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            if any(needle in text for needle in needles):
                readers.append(path.relative_to(REPO_ROOT).as_posix())
    assert readers == ["fixed_case_studies/reaudit/run_audit.py"], readers
    historical_path = re.compile(r"(?<![\w])case_studies/smart_home")
    for name in ("config.py", "runner.py"):
        path = REPO_ROOT / "fixed_case_studies" / "smart_home" / name
        text = path.read_text(encoding="utf-8")
        assert not historical_path.search(text), name


def test_reaudit_reseal_is_evidence_preserving():
    """The T-028 reseal changes one citation, not the audit's substance.

    A new ``*.py`` under ``fixed_case_studies/`` reds the pre-existing WS-I-011
    search-space pin until the re-audit bundle cites it, so this task resealed
    five files under ``fixed_case_studies/reaudit/`` (the D-038/D-039 pattern).
    The audited code, the finding status and the replayed grep windows must not
    move. WS-I-011 and WS-M-004 scan Python files, so the harness holds none of
    their match tokens; WS-H-001 scans ``fixed_case_studies/`` with only
    ``reaudit/`` excluded, so no file of this bundle outside that directory may
    contain any of its three grep alternatives either, or the recorded empty
    match section stops reproducing. Both properties are pinned here.
    """
    reaudit = REPO_ROOT / "fixed_case_studies" / "reaudit"
    reaudit_manifest = load_json(reaudit / "MANIFEST.json")
    citations = load_json(reaudit / "CITATIONS.json")
    status = load_json(reaudit / "FINDING_STATUS.json")
    assert reaudit_manifest["audited_sha"] == status["audited_sha"]
    assert citations["audited_sha"] == status["audited_sha"]
    recorded = next(
        item
        for item in reaudit_manifest["files"]
        if item["path"].endswith("FINDING_STATUS.json")
    )
    assert sha256_file(reaudit / "FINDING_STATUS.json") == recorded["sha256"]
    relpath = ATTEMPT.relative_to(REPO_ROOT).as_posix()
    assert citations["citations"]["WS-I-011"][relpath] == sha256_file(ATTEMPT)
    assert not re.search(
        r"perf_counter|timeit|elapsed|import prophet",
        ATTEMPT.read_text(encoding="utf-8"),
    )
    offenders = []
    for path in (REPO_ROOT / "fixed_case_studies").rglob("*"):
        if (
            not path.is_file()
            or "__pycache__" in path.parts
            or path.suffix == ".pyc"
        ):
            continue
        relative = path.relative_to(REPO_ROOT)
        if len(relative.parts) > 1 and relative.parts[1] == "reaudit":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in WS_H_001_TOKENS:
            if token in text:
                offenders.append(f"{relative.as_posix()}: {token!r}")
    assert not offenders, offenders


def test_sealed_bundle_sha256sums_are_green():
    for name in ("confirmation", "section11", "section11_smart_home", "map_multistart"):
        bundle = REPO_ROOT / "fixed_case_studies" / name
        lines = (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        assert lines, name
        for line in lines:
            digest, _, relpath = line.partition("  ")
            assert sha256_file(bundle / relpath) == digest, (name, relpath)


# ---------------------------------------------------------------------------
# The harness: offline, deterministic, non-invasive, green --check
# ---------------------------------------------------------------------------


def test_attempt_runs_offline_and_is_deterministic(attempt_runs, manifest):
    out_a, out_b, runs, before, after = attempt_runs
    for proc in runs:
        assert proc.returncode == 0, proc.stderr
    assert before == after, "the attempt changed git status"
    for name in STABLE_FILES:
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes(), name
        assert (out_a / name).read_bytes() == (BUNDLE / name).read_bytes(), name
        text = (out_a / name).read_text(encoding="utf-8")
        assert str(REPO_ROOT) not in text
        assert "/home/" not in text
    logs_a = sorted(p.name for p in (out_a / "attempt").glob("*.log"))
    logs_b = sorted(p.name for p in (out_b / "attempt").glob("*.log"))
    committed = sorted(p.name for p in (BUNDLE / "attempt").glob("*.log"))
    assert logs_a == logs_b == committed
    assert len(logs_a) == 15
    summary = runs[0].stdout + runs[0].stderr
    marker = "by category "
    assert marker in summary, summary
    printed = ast.literal_eval(summary.split(marker, 1)[1].splitlines()[0])
    assert printed == manifest["counts"]["discrepancies_by_category"]


def test_missing_anchor_object_stops_with_a_named_prerequisite(tmp_path):
    """A checkout without the anchor objects must fail loudly, not write a bundle.

    A network clone of this branch alone does not carry the two commits that
    live only on remote-tracking refs; the harness then stops with the
    documented prerequisite instead of writing a partial record.
    """
    empty = tmp_path / "empty-objects"
    empty.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "GIT_ALTERNATE_OBJECT_DIRECTORIES"
    }
    env["GIT_OBJECT_DIRECTORY"] = str(empty)
    proc = subprocess.run(
        [sys.executable, str(ATTEMPT), "--check"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
        cwd=str(REPO_ROOT),
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode != 0, combined
    assert "cannot resolve" in combined, combined
    assert "prerequisite" in combined, combined
    assert "8028c51" in combined, combined
    assert not (BUNDLE / "anchors.json.tmp").exists()


def test_check_is_green_at_this_head():
    proc = subprocess.run(
        [sys.executable, str(ATTEMPT), "--check"],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK:" in proc.stdout
