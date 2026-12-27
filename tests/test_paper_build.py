"""Tests for the PAPER-phase deterministic paper builder.

These tests never require the gitignored ``paper/`` manuscript sources: they
exercise table escaping/balancing on synthetic input and the in-memory
regeneration of generated tables, results prose and the claims registry from
the committed artifact bundles. They also pin the claim -> manifest SHA
relationship so a stale claims registry fails loudly.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_build import build


def test_fit_tables_escapes_specials_and_balances_multicolumn():
    sample = (
        "% comment & S&P stays untouched\n"
        r"\begin{tabular}{lr}" "\n"
        r"\hline" "\n"
        r"S&P & 100% \\" "\n"
        r"\multicolumn{2}{l}{\emph{panel origin_apr.} \\" "\n"
        r"\hline" "\n"
        r"\end{tabular}" "\n"
    )
    out = build.fit_tables(sample)
    assert "% comment & S&P stays untouched" in out
    assert r"S\&P & 100\% \\" in out
    assert r"panel origin\_apr" in out
    # the missing brace is repaired before the row separator
    assert r"origin\_apr.}} \\" in out
    body = "\n".join(line for line in out.splitlines() if not line.lstrip().startswith("%"))
    assert body.count("{") == body.count("}")
    # Tables must remain natural-width for the /paper layout pass (landscape /
    # readable font selection); the old resizebox shrink is retired.
    assert r"\resizebox" not in out
    assert out.count(r"\begin{tabular}") == 1


def test_build_payload_is_deterministic_and_claims_pin_artifacts():
    head = build.head_sha()
    outputs_a, extra_a, _ = build.build_payload(head)
    outputs_b, extra_b, _ = build.build_payload(head)
    assert outputs_a == outputs_b
    assert extra_a["claims"] == extra_b["claims"]
    assert extra_a["manifest_body"] == extra_b["manifest_body"]
    assert len(outputs_a) == 22
    claims = extra_a["claims"]["claims"]
    assert len(claims) >= 650
    manifest_sha = hashlib.sha256(extra_a["manifest_body"].encode("utf-8")).hexdigest()
    for claim in claims:
        assert claim["id"] and claim["status"] == "verified"
        assert claim["number"] == build.numeric(claim["value"])
        artifact = ROOT / claim["artifact"]
        if claim["id"].startswith("structural/"):
            assert claim["manifest_sha"] == manifest_sha
            continue
        assert artifact.is_file(), claim["artifact"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == claim["manifest_sha"]
        assert claim["sha"] == claim["commit"]
        assert claim["sha"]
    # no generated table still carries a pending placeholder
    for rel, text in outputs_a.items():
        assert "pending" not in text.lower(), rel
    assert "Headline results" in outputs_a["main/results_section.tex"]
    assert "main/table_scaling_sensitivity.tex" in outputs_a
    assert "jss/computational_details.tex" in outputs_a


def test_payload_never_writes_under_paper(tmp_path):
    before = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for base in (ROOT / "paper",)
        if base.is_dir()
        for p in base.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    build.build_payload(build.head_sha())
    after = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for base in (ROOT / "paper",)
        if base.is_dir()
        for p in base.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    assert before == after


def test_structural_claims_are_attributed_to_each_paper_where_they_occur():
    head = build.head_sha()
    _, _, structural = build.build_payload(head)
    by_id = {claim["id"]: claim for claim in structural}
    assert len(by_id) == len(structural)
    for token in ("0.9", "2.6", "6.4"):
        assert by_id[f"structural/jss/{token}"]["paper"] == "jss"
        assert f"structural/main/{token}" not in by_id
    for token in ("0.05", "2.4", "365.25"):
        assert by_id[f"structural/main/{token}"]["paper"] == "main"
        assert by_id[f"structural/jss/{token}"]["paper"] == "jss"
    assert by_id["structural/main/3.2"]["paper"] == "main"
    assert "structural/jss/3.2" not in by_id
    for claim in structural:
        assert claim["paper"] in ("main", "jss")
        assert claim["id"].startswith(f"structural/{claim['paper']}/")


def test_next_loop_claims_merge_nested_dataset_ids_and_skip_backups(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "ROOT", tmp_path)
    artifact = tmp_path / "next_loop" / "work" / "dev" / "example" / "methodology" / "summary.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("{}\n", encoding="utf-8")
    manifest = artifact.parent / "manifest.json"
    manifest.write_text('{"schema": "test"}\n', encoding="utf-8")
    manifest_sha = build.sha256_file(manifest)

    def _sidecar(path: Path, dataset_id: str, value: str):
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "claims": [
                        {
                            "id": f"NL-{dataset_id}-001",
                            "paper": "main",
                            "value": value,
                            "text": "synthetic claim",
                            "artifact": artifact.relative_to(tmp_path).as_posix(),
                            "manifest_sha": manifest_sha,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

    nested = tmp_path / "next_loop" / "work" / "dev" / "example" / "paper" / "claims.json"
    top = tmp_path / "next_loop" / "work" / "top" / "paper" / "claims.json"
    _sidecar(nested, "dev/example", "0.5000")
    _sidecar(top, "top", "0.6000")
    backup = tmp_path / "next_loop" / "work" / "dev" / "example" / "paper" / "backups" / "old" / "paper" / "claims.json"
    backup.parent.mkdir(parents=True)
    backup.write_text("not json", encoding="utf-8")

    claims, sources = build.build_next_loop_claims("abc123")
    assert sources == [
        "next_loop/work/dev/example/paper/claims.json",
        "next_loop/work/top/paper/claims.json",
    ]
    assert [claim["id"] for claim in claims] == ["NL-dev/example-001", "NL-top-001"]
    assert all(claim["commit"] == "abc123" for claim in claims)
    assert claims[0]["artifact"] == "next_loop/work/dev/example/methodology/manifest.json"


def test_next_loop_claims_skip_archived_experiment_sidecars(tmp_path, monkeypatch):
    """Archived experiment snapshots must never be merged as live claims.

    ``paper_update`` archives prior paper snapshots under
    ``next_loop/work/<dataset>/experiments/.../paper/claims.json``.  Those
    sidecars pin old methodology manifests; merging them makes a live
    ``paper_build`` fail on a stale manifest SHA (or duplicate the dataset's
    claims).  Only active dataset sidecars (and the live paper_story sidecar)
    participate in the registry.
    """
    monkeypatch.setattr(build, "ROOT", tmp_path)
    artifact = tmp_path / "next_loop" / "work" / "dev" / "example" / "methodology" / "summary.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("{}\n", encoding="utf-8")
    manifest = artifact.parent / "manifest.json"
    manifest.write_text('{"schema": "live"}\n', encoding="utf-8")
    manifest_sha = build.sha256_file(manifest)

    active = tmp_path / "next_loop" / "work" / "dev" / "example" / "paper" / "claims.json"
    active.parent.mkdir(parents=True)
    active.write_text(
        json.dumps(
            {
                "claims": [
                    {
                        "id": "NL-dev/example-001",
                        "paper": "main",
                        "value": "0.5000",
                        "text": "synthetic claim",
                        "artifact": artifact.relative_to(tmp_path).as_posix(),
                        "manifest_sha": manifest_sha,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    archive = (
        tmp_path
        / "next_loop"
        / "work"
        / "dev"
        / "example"
        / "experiments"
        / "phase1_flat_maxabs_cap_off"
        / "paper"
        / "claims.json"
    )
    archive.parent.mkdir(parents=True)
    archive.write_text(
        json.dumps(
            {
                "claims": [
                    {
                        "id": "NL-dev/example-001",
                        "paper": "main",
                        "value": "0.9999",
                        "text": "stale archived claim",
                        "artifact": artifact.relative_to(tmp_path).as_posix(),
                        "manifest_sha": "0" * 64,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    claims, sources = build.build_next_loop_claims("abc123")
    assert sources == ["next_loop/work/dev/example/paper/claims.json"]
    assert [claim["id"] for claim in claims] == ["NL-dev/example-001"]
    assert all(claim["value"] == "0.5000" for claim in claims)
