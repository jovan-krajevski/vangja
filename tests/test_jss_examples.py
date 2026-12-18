"""Tests for the JSS software-paper examples (B-06 WORK half, T-027).

These tests are deliberately clone-only: they never need ``paper/jss/paper.tex``
(the manuscript is local-only and gitignored).  They prove the block registry's
shape and statuses, the corrected scripts' ``--fast`` path, the API fact sheet's
citations (file exists, line range valid, symbol present), that no manuscript
LaTeX is copied into the repository, and three red-before probes: a dropped
registry entry, a moved citation, and a tampered aggregate value in a minimal
copy of the tree (the last one belongs to ``test_jss_paper.py``).

No existing test is modified.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples" / "jss"
VERIFIER_PATH = EXAMPLES / "verify_examples.py"
REGISTRY_PATH = EXAMPLES / "BLOCKS.json"
API_PATH = EXAMPLES / "API_CONFORMANCE.md"
CITATION_RE = re.compile(r"^(?P<path>[^:]+):(?P<start>\d+)(?:-(?P<end>\d+))?$")
VALID_VERDICTS = {"ok", "wrong", "stale", "unverifiable"}


def _load_verifier():
    spec = importlib.util.spec_from_file_location("jss_verify_examples", VERIFIER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _registry() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def _table_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in text.splitlines():
        if not line.startswith("| "):
            continue
        if line.startswith("|---"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


def parse_api_conformance(text: str) -> list[dict]:
    """Parse the six-column fact sheet; every row keeps its raw locator text."""
    rows = _table_rows(text)
    if not rows:
        return []
    header = rows[0]
    assert header == [
        "#",
        "paper locator",
        "citation",
        "symbol",
        "verdict",
        "corrected wording",
    ], header
    parsed = []
    for cells in rows[1:]:
        assert len(cells) == 6, f"row is not six columns: {cells!r}"
        citation = cells[2].strip("`")
        symbol = cells[3].strip("`")
        parsed.append(
            {
                "ordinal": cells[0],
                "locator": cells[1],
                "citation": citation,
                "symbol": symbol,
                "verdict": cells[4],
                "wording": cells[5],
            }
        )
    return parsed


def validate_citations(rows: list[dict]) -> list[str]:
    errors: list[str] = []
    for row in rows:
        match = CITATION_RE.match(row["citation"])
        if match is None:
            errors.append(f"row {row['ordinal']}: citation is not path:line: {row['citation']!r}")
            continue
        path = REPO_ROOT / match.group("path")
        if not path.is_file():
            errors.append(f"row {row['ordinal']}: cited file does not exist: {match.group('path')}")
            continue
        start = int(match.group("start"))
        end = int(match.group("end") or start)
        lines = path.read_text(encoding="utf-8").splitlines()
        if start < 1 or end < start or end > len(lines):
            errors.append(f"row {row['ordinal']}: invalid line range {start}-{end} for {path.name}")
            continue
        if not row["symbol"]:
            errors.append(f"row {row['ordinal']}: empty symbol")
            continue
        window = "\n".join(lines[start - 1 : end])
        if row["symbol"] not in window:
            errors.append(
                f"row {row['ordinal']}: symbol {row['symbol']!r} is not in "
                f"{match.group('path')}:{start}-{end}"
            )
    return errors


def verifier_scripts() -> tuple[str, ...]:
    return _load_verifier().SCRIPTS


def _run_script(path: Path, cwd: Path, *args: str, timeout: float = 180.0) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # The corrected scripts read the sha256-pinned fixtures; an unroutable
    # proxy proves the fast path makes no network request.
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = env["ALL_PROXY"] = "http://127.0.0.1:9"
    env["NO_PROXY"] = ""
    return subprocess.run(
        [sys.executable, str(path), *args],
        cwd=cwd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_registry_shape_and_coverage():
    verifier = _load_verifier()
    registry = _registry()
    assert registry["schema"] == verifier.REGISTRY_SCHEMA
    assert registry["n_blocks"] == 6
    assert len(registry["blocks"]) == 6
    # Pinned to the current local manuscript hash; regenerate with
    # examples/jss/verify_examples.py --paper paper/jss/paper.tex --write-registry
    # whenever the manuscript changes (audit R-002).
    assert registry["paper_sha256"] == "59a6e7219639b0304693fc63700a8aa0618ba7315ea7c3fbcdb094121a5384ff"
    assert re.fullmatch(r"[0-9a-f]{64}", registry["paper_sha256"])
    assert verifier.validate_registry(registry) == []
    ordinals = [block["ordinal"] for block in registry["blocks"]]
    assert ordinals == list(range(1, 7))
    starts = [block["line_start"] for block in registry["blocks"]]
    ends = [block["line_end"] for block in registry["blocks"]]
    assert starts == sorted(starts)
    assert all(end > start for start, end in zip(starts, ends))
    assert all(starts[i] > ends[i - 1] for i in range(1, len(starts)))
    statuses = [block["as_printed_status"] for block in registry["blocks"]]
    assert statuses == ["runs", "fragment", "fails", "runs", "fails", "fails"]
    scripts = [block["script"] for block in registry["blocks"] if block["script"] is not None]
    assert set(scripts) <= set(verifier.SCRIPTS)
    assert all((REPO_ROOT / script).is_file() for script in scripts)
    assert len(scripts) >= 4
    assert registry["blocks"][1]["script"] is None
    assert all(
        block["error_signature"] for block in registry["blocks"] if block["as_printed_status"] == "fails"
    )


def test_extractor_reads_a_fixture():
    verifier = _load_verifier()
    fixture = """
\\section{First section}\\label{sec:first}
prose
\\begin{CodeInput}
import vangja
print("first")
\\end{CodeInput}
more prose
\\subsection{Second part}
\\begin{CodeInput}
x = 1
y = 2
\\end{CodeInput}
""".lstrip()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fixture.tex"
        path.write_text(fixture, encoding="utf-8")
        blocks = verifier.extract_blocks(path)
    assert len(blocks) == 2
    assert [block.ordinal for block in blocks] == [1, 2]
    assert blocks[0].section == "sec:first"
    assert blocks[1].section == "second-part"
    assert blocks[0].line_start == 3
    assert blocks[0].line_end == 6
    assert blocks[1].line_start == 9
    assert blocks[1].line_end == 12
    assert blocks[0].code_sha256 == hashlib.sha256(blocks[0].code.encode()).hexdigest()
    assert blocks[0].line_end > blocks[0].line_start


def test_dropped_registry_entry_is_rejected():
    """Red-before: dropping one BLOCKS entry must fail the structural check."""
    verifier = _load_verifier()
    registry = _registry()
    registry["blocks"].pop()
    errors = verifier.validate_registry(registry)
    assert errors
    assert any("n_blocks" in message or "missing" in message or "ordinal" in message for message in errors)


def test_registry_rejects_overlapping_ranges_and_bad_status():
    verifier = _load_verifier()
    registry = _registry()
    registry["blocks"][2]["line_start"] = registry["blocks"][1]["line_start"]
    registry["blocks"][0]["as_printed_status"] = "maybe"
    errors = verifier.validate_registry(registry)
    assert any("overlaps" in message or "not increasing" in message for message in errors)
    assert any("status" in message for message in errors)


def test_api_conformance_rows_and_citations():
    text = API_PATH.read_text(encoding="utf-8")
    rows = parse_api_conformance(text)
    assert len(rows) >= 20
    assert all(row["verdict"] in VALID_VERDICTS for row in rows)
    assert all(row["wording"] for row in rows)
    errors = validate_citations(rows)
    assert errors == [], "\n".join(errors)
    combined = "\n".join(row["locator"] + " " + row["symbol"] + " " + row["wording"] for row in rows)
    required = {
        "fit signature": "def fit(" in combined,
        "Method values": "demetropolisz" in combined,
        "NutsSampler values": "NutsSampler" in combined,
        "blackjax rejection": "blackjax" in combined.lower(),
        "pool types": "PoolType" in combined,
        "tune_method values": "TuneMethod" in combined,
        "parametric mean/sd": "posterior mean" in combined,
        "prior_from_idata draws": "prior_from_idata" in combined,
        "predict": "def predict(" in combined,
        "predict_uncertainty": "def predict_uncertainty(" in combined,
        "plot clipping": "clip_to_data" in combined,
        "trace type": "DataTree" in combined,
        "transfer workflow": "three steps" in combined,
        "Fourier period units": "period of the seasonal pattern in days" in combined,
    }
    missing = [name for name, present in required.items() if not present]
    assert not missing, f"fact sheet misses: {missing}"
    verdicts = {row["verdict"] for row in rows}
    assert "wrong" in verdicts and "ok" in verdicts and "stale" in verdicts


def test_moved_citation_is_rejected():
    """Red-before: a citation pointed at the wrong line must fail the parser."""
    text = API_PATH.read_text(encoding="utf-8")
    rows = parse_api_conformance(text)
    target = rows[0]
    broken = text.replace(target["citation"], "src/vangja/time_series.py:1-1", 1)
    mutated = parse_api_conformance(broken)
    errors = validate_citations(mutated)
    assert errors
    assert any("symbol" in message for message in errors)


def test_no_manuscript_latex_is_copied():
    offenders = []
    for root in (REPO_ROOT / "examples", REPO_ROOT / "fixed_case_studies" / "jss_paper"):
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix not in {".md", ".json", ".py", ".tex", ".csv", ".txt", ".toml"}:
                continue
            body = path.read_text(encoding="utf-8", errors="ignore")
            if "\\begin{CodeInput}" in body or "\\end{CodeInput}" in body:
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []
    readme = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    assert "\\begin{CodeInput}" not in readme


def test_corrected_scripts_run_fast_and_write_nothing_in_the_repo():
    before = {
        path.relative_to(REPO_ROOT).as_posix(): _sha(path)
        for root in (EXAMPLES, REPO_ROOT / "fixed_case_studies" / "jss_paper")
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    verifier = _load_verifier()
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        for relpath in verifier.SCRIPTS:
            completed = _run_script(REPO_ROOT / relpath, tmpdir, "--fast", timeout=180)
            assert completed.returncode == 0, f"{relpath} failed:\n{completed.stderr[-2000:]}"
            lines = [line for line in completed.stdout.splitlines() if line.strip()]
            assert lines and lines[-1].startswith("{"), f"{relpath} printed no JSON summary"
            summary = json.loads(lines[-1])
            assert summary["seed"] == 42
            assert summary["n_obs"] > 0
            assert summary["n_groups"] >= 1
            assert summary["horizon"] > 0
            assert summary["forecast_columns"]
    after = {
        path.relative_to(REPO_ROOT).as_posix(): _sha(path)
        for root in (EXAMPLES, REPO_ROOT / "fixed_case_studies" / "jss_paper")
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    assert before == after, "an example script wrote inside the repository"


def test_examples_are_seeded_and_never_use_blackjax():
    verifier = _load_verifier()
    for relpath in verifier.SCRIPTS:
        source = (REPO_ROOT / relpath).read_text(encoding="utf-8")
        tree = ast.parse(source)
        assert 'nuts_sampler="blackjax"' not in source
        assert "nuts_sampler='blackjax'" not in source
        assert "import blackjax" not in source
        assert "random_seed=SEED" in source
        assert "if __name__" in source
        # The script and its helpers must parse; no bare manuscript snippet.
        assert any(isinstance(node, ast.FunctionDef) for node in tree.body)
    transfer = (REPO_ROOT / "examples/jss/04_transfer_bike_sales.py").read_text(encoding="utf-8")
    assert 'nuts_sampler="nutpie"' in transfer
    assert "target_accept=TARGET_ACCEPT" in transfer
    assert "samples=1000" in transfer and "chains=4" in transfer


def test_the_examples_read_the_offline_fixtures():
    data = json.loads((EXAMPLES / "DATA.json").read_text(encoding="utf-8"))
    assert data["schema"] == "vangja-jss-data/1"
    assert set(data["files"]) == {
        "air_passengers.csv",
        "citi_bike_sales.csv",
        "nyc_temperature_daily.csv",
    }
    for name, facts in data["files"].items():
        path = EXAMPLES / "fixtures" / name
        assert path.is_file()
        assert _sha(path) == facts["sha256"]
        assert facts["rows"] > 0
        assert facts["source_url"].startswith("https://")
        assert facts["loader"].startswith("vangja.datasets.load_")
    helper = (EXAMPLES / "_data.py").read_text(encoding="utf-8")
    assert "urllib" not in helper and "requests" not in helper and "http" not in helper.lower()
    for relpath in verifier_scripts():
        source = (REPO_ROOT / relpath).read_text(encoding="utf-8")
        assert "from vangja.datasets import load_" not in source
        if "multi_store" not in relpath:  # 03 uses the offline synthetic generator
            assert "from _data import load_" in source


def test_verifier_cli_structural_mode_is_green():
    completed = subprocess.run(
        [sys.executable, str(VERIFIER_PATH), "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert len(payload["blocks"]) == 6


@pytest.mark.parametrize("relpath", ["MANIFEST.json", "SHA256SUMS"])
def test_examples_manifest(relpath: str):
    path = EXAMPLES / relpath
    assert path.is_file(), f"{relpath} must be frozen and committed at HEAD"
    if relpath == "MANIFEST.json":
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for key in ("code_head", "code_head_sha"):
            assert re.fullmatch(r"[0-9a-f]{40}", manifest[key]), key
        assert manifest["code_head"] == manifest["code_head_sha"]
        assert manifest["seeds"]["examples"] == 42
        assert "the commit whose tree contains" in manifest["code_head_semantics"]
        assert manifest["paper_sha256"] == _registry()["paper_sha256"]
        for relative, digest in manifest["files"].items():
            assert _sha(REPO_ROOT / relative) == digest, relative
    else:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) >= 5
        for line in lines:
            digest, relative = line.split("  ", 1)
            assert _sha(REPO_ROOT / relative) == digest, relative
