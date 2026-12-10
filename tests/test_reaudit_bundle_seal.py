"""Seal-level checks for the B-03 re-audit bundle (F-013 / RV-033 R1).

``fixed_case_studies/reaudit/MANIFEST.json`` cannot contain its own hash, so
``files`` deliberately covers every bundle file except ``MANIFEST.json`` and
``SHA256SUMS``, while ``SHA256SUMS`` covers every file including
``MANIFEST.json``.  That exclusion is the bundle's fixed point.  The first test
here reads the statement from the manifest and verifies that the coverage it
describes is true against the files on disk; the README previously claimed the
manifest hashed "every file in the directory", which is false at the fixed
point.

This module is deliberately separate from ``test_reaudit_findings.py``: that
file is cited by nine re-audit rows (their discriminating tests live there and
``CITATIONS.json`` pins its bytes), so adding a seal-level test to it would
change a pinned input and force an unrelated re-generation of the bundle.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "fixed_case_studies" / "reaudit"


def _manifest() -> dict:
    return json.loads((BUNDLE / "MANIFEST.json").read_text())


def _bundle_files() -> set[str]:
    return {
        path.relative_to(ROOT).as_posix()
        for path in BUNDLE.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    }


def test_manifest_states_the_fixed_point():
    """The manifest states the two files the fixed point excludes."""
    fixed_point = _manifest()["fixed_point"]
    assert isinstance(fixed_point, str) and fixed_point.strip()
    assert "MANIFEST.json" in fixed_point
    assert "SHA256SUMS" in fixed_point
    assert "files" in fixed_point
    assert "same branch" in fixed_point


def test_manifest_files_cover_every_non_fixed_point_file():
    """``MANIFEST.files`` covers exactly the bundle files it can hash."""
    manifest = _manifest()
    fixed_point_files = {
        "fixed_case_studies/reaudit/MANIFEST.json",
        "fixed_case_studies/reaudit/SHA256SUMS",
    }
    assert _bundle_files() - fixed_point_files == {
        item["path"] for item in manifest["files"]
    }, "MANIFEST.files must cover exactly the non-fixed-point bundle files"
    assert manifest["n_files"] == len(manifest["files"])
    for item in manifest["files"]:
        digest = hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest()
        assert digest == item["sha256"], item["path"]


def test_sha256sums_cover_every_bundle_file_including_the_manifest():
    """``SHA256SUMS`` covers every bundle file except itself."""
    sums: dict[str, str] = {}
    for line in (BUNDLE / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, rel = line.split(None, 1)
            sums[rel.strip()] = digest
    assert set(sums) == _bundle_files() - {
        "fixed_case_studies/reaudit/SHA256SUMS"
    }, "SHA256SUMS must cover every bundle file except itself"
    assert sums["fixed_case_studies/reaudit/MANIFEST.json"] == hashlib.sha256(
        (BUNDLE / "MANIFEST.json").read_bytes()
    ).hexdigest()


def test_readme_does_not_claim_more_than_the_fixed_point_hashes():
    """The sealed README states the fixed point instead of 'every file'."""
    readme = (BUNDLE / "README.md").read_text()
    assert "hashes every file in the directory" not in readme
    assert "fixed point" in readme
