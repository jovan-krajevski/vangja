"""Offline tests for the ``/loop/paper`` LLM check + improve pipeline.

All LLM calls and paper verification are injected fakes; no network, model,
fit or LaTeX compilation happens in these tests.
"""

from __future__ import annotations

import json
from pathlib import Path

from next_loop.cli import main as cli_main
from next_loop.paper_checks import (
    PAPER_CHECKS,
    PaperCheckError,
    collect_appendix_gaps,
    collect_appendix_inventory,
    list_checks,
    parse_json_object,
    run_paper_checks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_toy_paper(root: Path) -> Path:
    main = root / "paper" / "main"
    main.mkdir(parents=True, exist_ok=True)
    paper = main / "paper.tex"
    paper.write_text(
        "\\section{Introduction}\n"
        "\\subsection{Pre-registered benchmark and audit protocol}\n"
        "Text before methodology.\n\n"
        "\\section{Formal definition}\n"
        "Define Vangja and the hierarchical model here.\n\n"
        "\\begin{abstract}\n"
        "Old abstract with 0.1234 and TimeSeers.\n"
        "\\newline\n"
        "\\noindent \\textit{Keywords.} Bayesian inference, time series\n"
        "\\end{abstract}\n\n"
        "\\section{Methodology and experimental design}\\label{ch_methodology}\n"
        "% BEGIN next-loop story:methodology\n"
        "Old methodology body about an audit.\n"
        "% END next-loop story:methodology\n\n"
        "\\section{Results}\\label{ch_results}\n"
        "% BEGIN next-loop story:results\n"
        "Old results body for one dataset.\n"
        "% END next-loop story:results\n\n"
        "\\section{Limitations}\\label{ch_limitations}\n"
        "% BEGIN next-loop story:limitations\n"
        "Old limitations.\n"
        "% END next-loop story:limitations\n\n"
        "\\section{Conclusion}\\label{ch_conclusion}\n"
        "% BEGIN next-loop story:conclusion\n"
        "Old conclusion.\n"
        "% END next-loop story:conclusion\n",
        encoding="utf-8",
    )
    (main / "dataset_appendix_opsd_load.tex").write_text(
        "\\section{Dataset appendix 1: OPSD (\\texttt{A2\\_opsd})}\n"
        "\\subsection*{Results and model comparison}\nOld appendix text.\n",
        encoding="utf-8",
    )
    (main / "dataset_appendix_melbourne_pedestrian.tex").write_text(
        "\\section{Dataset appendix 2: Melbourne (\\texttt{A7\\_pedestrian})}\n"
        "\\subsection*{Results and model comparison}\nOld appendix text.\n",
        encoding="utf-8",
    )
    return paper


def _ok_verify(_root: Path) -> dict:
    return {"claims_check": {"returncode": 0, "output_tail": "ok"}}


def test_check_registry_is_listable_and_extensible():
    keys = [c.key for c in PAPER_CHECKS]
    assert keys == ["abstract", "methodology", "results", "appendices", "terminology", "visual"]
    listed = list_checks()
    assert [item["key"] for item in listed] == keys
    assert all(item["description"] for item in listed)


def test_loop_paper_command_is_registered_in_pi_extension():
    text = (REPO_ROOT / ".pi" / "extensions" / "next-loop" / "index.ts").read_text()
    assert 'PAPER_COMMAND = "loop/paper"' in text
    assert 'backendArgs: ["paper_checks"]' in text


def test_abstract_check_and_improve_replaces_abstract(tmp_path: Path):
    paper = _write_toy_paper(tmp_path)
    responses = [
        json.dumps(
            {
                "passed": False,
                "summary": "abstract uses TimeSeers and has an unsupported number",
                "issues": [
                    {
                        "severity": "high",
                        "location": "abstract",
                        "problem": "uses TimeSeers and raw number",
                        "suggested_fix": "remove TimeSeers, keep concise",
                    }
                ],
                "missing_analyses": [],
            }
        ),
        json.dumps(
            {
                "summary": "rewrote abstract",
                "content": "Vangja with partial pooling and transfer beats the hierarchical no-transfer model.",
                "edits": [],
                "missing_analyses": [],
            }
        ),
    ]
    calls: list[str] = []

    def runner(prompt: str, _root: Path) -> str:
        calls.append(prompt)
        return responses.pop(0)

    message, report = run_paper_checks(
        tmp_path,
        checks=["abstract"],
        llm_runner=runner,
        verify_fn=_ok_verify,
    )
    assert len(calls) == 2
    assert "CHECK KEY: abstract" in calls[0]
    assert "REVISING A LATEX MANUSCRIPT" in calls[1].upper()
    text = paper.read_text()
    assert "Vangja with partial pooling and transfer beats the hierarchical no-transfer model." in text
    assert "Old abstract with 0.1234 and TimeSeers." not in text
    # keywords line is preserved
    assert "\\textit{Keywords.}" in text
    assert report["checks"][0]["check"]["passed"] is False
    assert report["checks"][0]["improve"]["summary"] == "rewrote abstract"
    assert any(c["check"] == "abstract" and c["kind"] == "replace_abstract" for c in report["changes"])
    assert "paper checks complete" in message
    assert (tmp_path / "next_loop" / "work" / "paper_checks" / "report.json").is_file()
    assert (tmp_path / "paper" / "MISSING_ANALYSES.md").is_file()


def test_marker_and_terminology_edits_are_applied(tmp_path: Path):
    paper = _write_toy_paper(tmp_path)
    responses = [
        # methodology check
        json.dumps({"passed": False, "summary": "audit wording", "issues": [], "missing_analyses": []}),
        # methodology improve: replace marker content + edit earlier audit heading
        json.dumps(
            {
                "summary": "removed audit wording",
                "content": "New methodology body with plain analysis description.",
                "edits": [
                    {
                        "file": "paper/main/paper.tex",
                        "old_text": "\\subsection{Pre-registered benchmark and audit protocol}",
                        "new_text": "\\subsection{Pre-registered benchmark and evaluation protocol}",
                    }
                ],
                "missing_analyses": [],
            }
        ),
        # terminology check
        json.dumps({"passed": False, "summary": "alias in appendix", "issues": [], "missing_analyses": []}),
        # terminology improve: exact edit in appendix
        json.dumps(
            {
                "summary": "renamed alias",
                "edits": [
                    {
                        "file": "paper/main/dataset_appendix_melbourne_pedestrian.tex",
                        "old_text": "Old appendix text.",
                        "new_text": "Consistent appendix text.",
                    }
                ],
                "missing_analyses": [],
            }
        ),
    ]
    calls: list[str] = []

    def runner(prompt: str, _root: Path) -> str:
        calls.append(prompt)
        return responses.pop(0)

    _message, report = run_paper_checks(
        tmp_path,
        checks=["methodology", "terminology"],
        llm_runner=runner,
        verify_fn=_ok_verify,
    )
    assert len(calls) == 4
    text = paper.read_text()
    assert "New methodology body with plain analysis description." in text
    assert "Old methodology body about an audit." not in text
    assert "Pre-registered benchmark and evaluation protocol" in text
    assert "audit protocol" not in text
    appendix = (tmp_path / "paper" / "main" / "dataset_appendix_melbourne_pedestrian.tex").read_text()
    assert "Consistent appendix text." in appendix
    assert report["skipped_edits"] == []


def test_check_only_and_deterministic_missing_analyses_report(tmp_path: Path):
    _write_toy_paper(tmp_path)
    audit_fail = tmp_path / "next_loop" / "work" / "A7_pedestrian" / "run" / "audit"
    audit_fail.mkdir(parents=True)
    (audit_fail / "failures.csv").write_text(
        "origin,series,stage,method,horizon,reason\n2018-01-01,T1,target_nuts_calibration,nuts,,ValueError: shape\n",
        encoding="utf-8",
    )
    responses = [
        json.dumps(
            {
                "passed": False,
                "summary": "missing calibration",
                "issues": [],
                "missing_analyses": [{"dataset": "A7_pedestrian", "analysis": "calibration", "reason": "needs rerun"}],
            }
        )
    ]
    calls: list[str] = []
    original = (tmp_path / "paper" / "main" / "paper.tex").read_text()

    def runner(prompt: str, _root: Path) -> str:
        calls.append(prompt)
        return responses.pop(0)

    message, report = run_paper_checks(
        tmp_path,
        checks=["appendices"],
        check_only=True,
        llm_runner=runner,
        verify_fn=_ok_verify,
    )
    assert len(calls) == 1  # check-only: no improve call
    assert (tmp_path / "paper" / "main" / "paper.tex").read_text() == original
    assert report["check_only"] is True
    md = (tmp_path / "paper" / "MISSING_ANALYSES.md").read_text()
    assert "A7_pedestrian" in md and "target_nuts_calibration" in md
    assert "needs rerun" in md
    assert "check-only" in message or "0 applied change" in message


def test_verification_failure_rolls_back_manuscript_edits(tmp_path: Path):
    paper = _write_toy_paper(tmp_path)
    original = paper.read_text()
    responses = [
        json.dumps({"passed": False, "summary": "bad", "issues": [], "missing_analyses": []}),
        json.dumps({"summary": "rewrote", "content": "BROKEN NEW ABSTRACT", "edits": [], "missing_analyses": []}),
    ]

    def runner(_prompt: str, _root: Path) -> str:
        return responses.pop(0)

    def failing_verify(_root: Path) -> dict:
        return {"claims_check": {"returncode": 1, "output_tail": "unbacked decimal"}}

    message, report = run_paper_checks(
        tmp_path,
        checks=["abstract"],
        llm_runner=runner,
        verify_fn=failing_verify,
    )
    assert paper.read_text() == original
    assert report["rolled_back"] is True
    assert "rolled back" in message




def test_visual_check_runs_parallel_one_png_per_page_and_records_findings(tmp_path: Path, monkeypatch):
    import threading
    import time

    import next_loop.paper_checks as pc

    _write_toy_paper(tmp_path)
    pdf = tmp_path / "paper" / "main" / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    monkeypatch.setattr(pc, "_pdf_page_count", lambda _p: 3)

    def fake_render(_pdf_path: Path, page: int, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / f"page_{page:03d}-1.png"
        png.write_bytes(b"png")
        return png

    monkeypatch.setattr(pc, "_render_pdf_page", fake_render)

    lock = threading.Lock()
    active = 0
    max_active = 0
    calls: list[tuple[str, str]] = []

    def page_runner(_root: Path, png: Path, prompt: str):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            calls.append((png.name, prompt))
        time.sleep(0.05)
        with lock:
            active -= 1
        page = int(png.name.split("_")[1].split("-")[0])
        if page == 2:
            return (
                0,
                json.dumps(
                    {
                        "page": 2,
                        "passed": False,
                        "summary": "table overflows margin",
                        "issues": [
                            {
                                "category": "overflow",
                                "severity": "high",
                                "location": "table at top",
                                "problem": "table spills into right margin",
                                "suggested_fix": "wrap columns or resize table",
                            }
                        ],
                    }
                ),
                "",
            )
        return 0, json.dumps({"page": page, "passed": True, "summary": "clean", "issues": []}), ""

    improve_prompts: list[str] = []

    def text_runner(prompt: str, _root: Path) -> str:
        improve_prompts.append(prompt)
        return json.dumps({"summary": "visual fixes noted", "edits": [], "missing_analyses": []})

    message, report = pc.run_paper_checks(
        tmp_path,
        checks=["visual"],
        llm_runner=text_runner,
        page_runner=page_runner,
        verify_fn=_ok_verify,
        visual_workers=3,
        compile_paper=False,
    )
    assert len(calls) == 3
    assert len({name for name, _ in calls}) == 3
    assert max_active >= 2  # page subagents run in parallel
    assert all("ONE rendered PDF page" in prompt for _, prompt in calls)
    assert any("texttt" in prompt for _, prompt in calls)
    assert len(improve_prompts) == 1  # one improvement call after all page checks
    visual_entry = report["checks"][0]
    assert visual_entry["key"] == "visual"
    assert visual_entry["check"]["passed"] is False
    assert len(visual_entry["check"]["pages"]) == 3
    assert any("table spills into right margin" in i["problem"] for i in visual_entry["check"]["issues"])
    assert visual_entry["improve"]["summary"] == "visual fixes noted"
    assert "3 page(s)" in message or "Visual check" in json.dumps(report)


def test_parse_json_object_handles_fences_and_text():
    assert parse_json_object('```json\n{"passed": true}\n```') == {"passed": True}
    assert parse_json_object('prefix {"a": 1} suffix') == {"a": 1}
    try:
        parse_json_object("no json")
    except PaperCheckError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected PaperCheckError")


def test_cli_lists_checks(tmp_path: Path, capsys):
    rc = cli_main(["--root", str(tmp_path), "paper_checks", "--list-checks"])
    out = capsys.readouterr().out
    assert rc == 0
    for key in ("abstract", "methodology", "results", "appendices", "terminology", "visual"):
        assert key in out


def test_appendix_inventory_and_gaps_helpers(tmp_path: Path):
    _write_toy_paper(tmp_path)
    inventory, texts = collect_appendix_inventory(tmp_path)
    by_slug = {item["slug"]: item for item in inventory}
    assert by_slug["opsd_load"]["exists"] is True
    assert by_slug["opsd_load"]["n_tables"] == 0
    assert "dataset_appendix_opsd_load.tex" in texts
    assert by_slug["melbourne_pedestrian"]["dataset_id"] == "A7_pedestrian"
    gaps = collect_appendix_gaps(tmp_path)
    assert gaps == []


def test_unbalanced_latex_environment_edit_is_skipped(tmp_path: Path):
    paper = _write_toy_paper(tmp_path)
    # Insert a complete table then propose an unmatched \end{adjustbox} edit.
    paper.write_text(
        paper.read_text()
        + "\n\\begin{table}\n\\begin{tabular}{l}\nx \\\\\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )
    old = paper.read_text()
    paper.write_text(
        old.replace(
            "\\end{tabular}\n\\end{table}\n",
            "\\end{tabular}\n\\end{table}\n",
        ),
        encoding="utf-8",
    )
    from next_loop.paper_checks import _apply_edits

    applied, skipped = _apply_edits(
        tmp_path,
        [
            {
                "file": "paper/main/paper.tex",
                "old_text": "\\end{tabular}\n\\end{table}\n",
                "new_text": "\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n",
            }
        ],
        allowed_decimals=set(),
    )
    assert applied == []
    assert skipped and "unbalanced LaTeX environment" in skipped[0]["reason"]
    assert "\\end{adjustbox}" not in paper.read_text()
