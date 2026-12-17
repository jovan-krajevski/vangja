"""Tests for the PAPER-phase deterministic paper builder.

These tests never require the gitignored ``paper/`` manuscript sources: they
exercise table escaping/balancing on synthetic input and the in-memory
regeneration of generated tables, results prose and the claims registry from
the committed artifact bundles. They also pin the claim -> manifest SHA
relationship so a stale claims registry fails loudly.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_build import build  # noqa: E402


def test_fit_tables_escapes_specials_and_balances_multicolumn():
    sample = "\n".join(
        [
            "% comment & S&P stays untouched",
            r"\begin{tabular}{lr}",
            r"\hline",
            r"S&P & 100% \\",
            r"\multicolumn{2}{l}{\emph{panel origin_apr.} \\",
            r"\hline",
            r"\end{tabular}",
            "",
        ]
    )
    out = build.fit_tables(sample)
    assert "% comment & S&P stays untouched" in out
    assert r"S\&P & 100\% \\" in out
    assert r"panel origin\_apr" in out
    # the missing brace is repaired before the row separator
    assert r"origin\_apr.}} \\" in out
    body = "\n".join(line for line in out.splitlines() if not line.lstrip().startswith("%"))
    assert body.count("{") == body.count("}")
    assert out.count(r"\resizebox{\textwidth}{!}{\begin{tabular}") == 1
    assert out.count(r"\end{tabular}}") == 1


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
