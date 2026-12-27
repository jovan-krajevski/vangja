"""``/loop/paper`` — LLM-driven whole-paper checks and targeted improvements.

The command is intentionally a small, extensible pipeline:

1. Every check in :data:`PAPER_CHECKS` gets one LLM *check* call that reports
   concrete issues (and any analyses that would need a new run).
2. Unless ``check_only`` is set, the same check gets one LLM *improve* call
   that proposes edits against the current local manuscript.
3. Improvements are applied deterministically (exact unique edits or a
   full-block replacement for the abstract / methodology / results blocks);
   the LLM never edits files or runs commands directly.
4. A post-pass verifies the local paper (claims-check, paper-build check and
   optionally LaTeX compilation).  If verification fails, manuscript changes
   are rolled back and the failure is recorded.

Adding a check later is a one-place edit: append a :class:`PaperCheck` entry to
:data:`PAPER_CHECKS` with a context selector, check/improve instructions and an
apply mode (``abstract``, ``marker`` or ``edits``).  The generic LLM calls,
JSON parsing, edit application, rollback, missing-analyses report and report
file are all shared.
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .common import utc_now
from .paper_appendices import DATASET_APPENDIX_ORDER, appendix_filename
from .visual_qa import _model_config
from .registry import all_datasets, benchmark_datasets, get_dataset
from .runtime import CommandError

REPORT_SCHEMA = "vangja-paper-checks/1"
REPORT_REL = "next_loop/work/paper_checks/report.json"
MISSING_ANALYSES_REL = "paper/MISSING_ANALYSES.md"
BACKUP_REL = "next_loop/work/paper_checks/backups"

LLMRunner = Callable[[str, Path], str]
VerifyFn = Callable[[Path], dict[str, Any]]


class PaperCheckError(CommandError):
    """Raised when a paper check cannot produce a valid result."""


# ---------------------------------------------------------------------------
# Context extraction
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _extract_abstract(text: str) -> str:
    m = re.search(r"\\begin\{abstract\}\s*\n(.*?)(?=\n\\newline|\n\\end\{abstract\})", text, re.S)
    return m.group(1).strip() if m else ""


def _marker_bounds(text: str, name: str) -> tuple[int, int]:
    begin = f"% BEGIN next-loop story:{name}"
    end = f"% END next-loop story:{name}"
    i = text.find(begin)
    j = text.find(end, i + 1 if i >= 0 else 0)
    if i < 0 or j < 0 or j < i:
        raise PaperCheckError(f"marker block next-loop story:{name} not found in paper/main/paper.tex")
    return i + len(begin), j


def _extract_marker(text: str, name: str) -> str:
    start, end = _marker_bounds(text, name)
    return text[start:end].strip()


def collect_dataset_facts(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (evaluated_facts, pending_specs, all_specs) for the current workspace."""
    evaluated: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    all_specs: list[dict[str, Any]] = []

    for spec in benchmark_datasets():
        work = root / "next_loop" / "work" / spec.dataset_id
        state = _read_json(work / "state.json") or {}
        stages = state.get("stages", {}) if isinstance(state.get("stages"), dict) else {}
        run_done = (stages.get("run") or {}).get("status") == "done" or (work / "run" / "summary.json").is_file()
        summary = _read_json(work / "methodology" / "summary.json")
        train_summary = _read_json(work / "train_eval" / "summary.json") or {}

        spec_payload = {
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "title": spec.title,
            "status": "evaluated" if run_done else "pending",
            "frequency": spec.frequency,
            "short_length": spec.short_length,
            "horizons": spec.horizons,
            "units": spec.units,
            "origins": spec.origins,
            "context": spec.context,
            "target": spec.target,
            "pooling_regime": spec.pooling_regime,
            "scaling": spec.scaling,
            "transform": spec.transform,
            "description": spec.description,
            "context_model_components": train_summary.get("context_model_components"),
            "target_model_components": train_summary.get("target_model_components"),
            "design_relpath": spec.design_relpath,
        }
        all_specs.append(spec_payload)
        if not run_done:
            pending.append(spec_payload)
            continue

        horizons: dict[str, Any] = {}
        if isinstance(summary, dict):
            rows = summary.get("comparison_table") or []
            by_h: dict[str, dict[str, Any]] = {}
            for row in rows:
                if not isinstance(row, dict):
                    continue
                h = str(row.get("horizon") or "")
                model = str(row.get("model") or "")
                if h and model and model not in by_h.setdefault(h, {}):
                    by_h[h][model] = row
            for h, models in sorted(by_h.items()):
                def val(model: str) -> float | None:
                    r = models.get(model)
                    if not isinstance(r, dict) or r.get("median_rel_mae") is None:
                        return None
                    try:
                        return float(r["median_rel_mae"])
                    except (TypeError, ValueError):
                        return None

                def entry(model: str) -> dict[str, Any] | None:
                    r = models.get(model)
                    if not isinstance(r, dict):
                        return None
                    return {
                        "model": model,
                        "median_rel_mae": r.get("median_rel_mae"),
                        "n_units": r.get("n_units"),
                        "n_excluded": r.get("n_excluded"),
                        "n_failures": r.get("n_failures"),
                    }

                headline = val("vangja_transfer")
                notransfer = val("vangja_notransfer")
                target_only = val("vangja_target_only")
                baselines = [
                    (val(m), m)
                    for m in models
                    if not m.startswith("vangja_") and val(m) is not None
                ]
                best_baseline = min(baselines, key=lambda t: (t[0], t[1])) if baselines else None
                horizons[h] = {
                    "vangja_transfer": entry("vangja_transfer"),
                    "vangja_notransfer": entry("vangja_notransfer"),
                    "vangja_target_only": entry("vangja_target_only"),
                    "best_baseline": entry(best_baseline[1]) if best_baseline else None,
                    "beats_notransfer": bool(headline is not None and notransfer is not None and headline < notransfer),
                    "beats_target_only": bool(headline is not None and target_only is not None and headline < target_only),
                    "beats_best_baseline": bool(headline is not None and best_baseline is not None and headline < best_baseline[0]),
                }

        paired = []
        if isinstance(summary, dict):
            for row in (summary.get("paired_contrasts") or []):
                if not isinstance(row, dict):
                    continue
                paired.append(
                    {
                        "horizon": row.get("horizon"),
                        "contrast": row.get("contrast"),
                        "n_paired_units": row.get("n_paired_units"),
                        "median_diff_a_minus_b": row.get("median_diff_a_minus_b"),
                        "ci_2p5": row.get("ci_2p5"),
                        "ci_97p5": row.get("ci_97p5"),
                    }
                )

        evaluated.append(
            {
                **spec_payload,
                "status": "evaluated",
                "methodology_present": isinstance(summary, dict),
                "target_transform": (summary or {}).get("target_transform"),
                "horizons": {} if not isinstance(summary, dict) else horizons,
                "paired_contrasts": paired,
                "gaps": (summary or {}).get("gaps") or [],
                "context_model_components": train_summary.get("context_model_components"),
                "target_model_components": train_summary.get("target_model_components"),
            }
        )
    return evaluated, pending, all_specs


def _internal_wording_occurrences(text: str) -> list[dict[str, Any]]:
    """Visible prose occurrences of internal audit wording (never source paths/markers)."""
    pattern = re.compile(r"\b(audits?|audited|auditing)\b", re.I)
    skip_line = re.compile(r"^\s*\\(?:includegraphics|input|label|ref|cite|url|bibliography)\b")
    rows: list[dict[str, Any]] = []
    current_section = ""
    for idx, line in enumerate(text.splitlines(), start=1):
        sec = re.match(r"^\s*\\(?:sub)*section\*?\{([^}]*)\}", line)
        if sec:
            current_section = sec.group(1)
        stripped = line.lstrip()
        if stripped.startswith("%") or skip_line.match(stripped):
            continue
        if pattern.search(line):
            rows.append({"line": idx, "section": current_section, "text": line.strip()})
    return rows


def _time_seers_occurrences(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        if re.search(r"time\s*seers", line, re.I):
            rows.append({"line": idx, "text": line.strip()})
    return rows


def collect_appendix_inventory(root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    paper_dir = root / "paper" / "main"
    inventory: list[dict[str, Any]] = []
    texts: dict[str, str] = {}
    for slug in DATASET_APPENDIX_ORDER:
        fname = appendix_filename(slug)
        path = paper_dir / fname
        if not path.is_file():
            inventory.append({"slug": slug, "file": fname, "exists": False})
            continue
        text = path.read_text(encoding="utf-8")
        texts[fname] = text
        try:
            dataset_id = get_dataset(slug).dataset_id
        except Exception:
            dataset_id = None
        headings = re.findall(r"\\(?:sub)*section\*?\{([^}]*)\}", text)
        inventory.append(
            {
                "slug": slug,
                "dataset_id": dataset_id,
                "file": fname,
                "exists": True,
                "chars": len(text),
                "headings": headings,
                "n_tables": len(re.findall(r"\\begin\{table\*?\}", text)),
                "n_figures": len(re.findall(r"\\begin\{figure\*?\}", text)),
                "n_includegraphics": len(re.findall(r"\\includegraphics", text)),
                "placeholder": "Placeholder" in text,
                "labels": re.findall(r"\\label\{([^}]*)\}", text),
            }
        )
    return inventory, texts


def collect_appendix_gaps(root: Path) -> list[dict[str, Any]]:
    """Deterministic gaps that appendices/papers may need to disclose."""
    rows: list[dict[str, Any]] = []
    for spec in all_datasets():
        work = root / "next_loop" / "work" / spec.dataset_id
        summary = _read_json(work / "methodology" / "summary.json")
        if isinstance(summary, dict):
            for gap in summary.get("gaps") or []:
                rows.append(
                    {
                        "dataset_id": spec.dataset_id,
                        "analysis": str(gap.get("analysis") or gap.get("item") or "methodology gap") if isinstance(gap, dict) else "methodology gap",
                        "reason": json.dumps(gap, ensure_ascii=False) if isinstance(gap, (dict, list)) else str(gap),
                        "source": "methodology/gaps",
                    }
                )
        audit_failures = work / "run" / "audit" / "failures.csv"
        if audit_failures.is_file():
            try:
                with audit_failures.open(encoding="utf-8", newline="") as handle:
                    for row in csv.DictReader(handle):
                        rows.append(
                            {
                                "dataset_id": spec.dataset_id,
                                "analysis": str(row.get("stage") or row.get("method") or "audit failure"),
                                "reason": str(row.get("reason") or ""),
                                "source": "run/audit/failures.csv",
                                "origin": row.get("origin"),
                                "series": row.get("series"),
                                "horizon": row.get("horizon"),
                            }
                        )
            except Exception:
                pass
    return rows


def build_paper_context(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    paper_main = root / "paper" / "main"
    paper_tex_path = paper_main / "paper.tex"
    if not paper_tex_path.is_file():
        raise PaperCheckError(f"missing {paper_tex_path}")
    paper_text = paper_tex_path.read_text(encoding="utf-8")
    evaluated, pending, all_specs = collect_dataset_facts(root)
    inventory, appendix_texts = collect_appendix_inventory(root)
    appendix_gaps = collect_appendix_gaps(root)
    abstract = _extract_abstract(paper_text)
    blocks: dict[str, str] = {}
    for name in ("methodology", "results", "limitations", "conclusion"):
        try:
            blocks[name] = _extract_marker(paper_text, name)
        except PaperCheckError:
            blocks[name] = ""
    prefix = paper_text[: paper_text.find("\\section{Methodology and experimental design}")] if "\\section{Methodology and experimental design}" in paper_text else paper_text
    formal_start = paper_text.find("\\section{Formal definition}")
    terminology_reference = (
        paper_text[formal_start : paper_text.find("\\section{Methodology and experimental design}")]
        if formal_start >= 0 and "\\section{Methodology and experimental design}" in paper_text
        else prefix
    )
    return {
        "root": str(root),
        "paper_tex": "paper/main/paper.tex",
        "paper_text": paper_text,
        "paper_chars": len(paper_text),
        "abstract": abstract,
        "methodology_block": blocks.get("methodology", ""),
        "results_block": blocks.get("results", ""),
        "limitations_block": blocks.get("limitations", ""),
        "conclusion_block": blocks.get("conclusion", ""),
        "paper_prefix": prefix,
        "terminology_reference": terminology_reference,
        "section_headings": re.findall(r"^\s*\\(?:sub)*section\*?\{([^}]*)\}", paper_text, re.M),
        "evaluated_datasets": evaluated,
        "pending_datasets": pending,
        "all_dataset_specs": all_specs,
        "appendix_inventory": inventory,
        "appendix_texts": appendix_texts,
        "appendix_gaps": appendix_gaps,
        "internal_wording": _internal_wording_occurrences(paper_text),
        "time_seers_occurrences": _time_seers_occurrences(paper_text),
    }


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _check_schema() -> str:
    return (
        '{"passed": bool, "summary": str, "issues": [{"severity": "high|medium|low", '
        '"location": str, "problem": str, "suggested_fix": str}], '
        '"missing_analyses": [{"dataset": str, "analysis": str, "reason": str}]}'
    )


def _improve_schema(mode: str) -> str:
    if mode in {"abstract", "marker"}:
        return (
            '{"summary": str, "content": str, "edits": [{"file": str, "old_text": str, '
            '"new_text": str}], "missing_analyses": [{"dataset": str, "analysis": str, "reason": str}]}'
        )
    return (
        '{"summary": str, "edits": [{"file": str, "old_text": str, "new_text": str}], '
        '"missing_analyses": [{"dataset": str, "analysis": str, "reason": str}]}'
    )


def _check_prompt(check: "PaperCheck", payload: dict[str, Any]) -> str:
    return (
        "You are an expert scientific manuscript checker for a LaTeX paper on Bayesian transfer "
        "learning for time series. This is a READ-ONLY check: do not edit files; report findings only. "
        "Use only the supplied materials. Never invent empirical numbers or claim a result that the "
        "supplied facts do not support.\n\n"
        f"CHECK KEY: {check.key}\nCHECK TITLE: {check.title}\n\n"
        f"{check.check_instructions}\n\n"
        "Standing rules for this manuscript: the main eight benchmark datasets are the real test set; "
        "the smart-home dataset was used to develop Vangja and neither confirms nor denies the idea; "
        "stocks is a just-for-fun negative/boundary example expected to be hard because Vangja has no "
        "autoregressive components; the abstract and paper should not use the word 'TimeSeers' as a "
        "model name (use hierarchical / hierarchical no-transfer wording instead); do not expose internal "
        "workflow jargon such as 'audit', 'loop' or 'next_loop' in the paper.\n\n"
        "Respond with EXACTLY ONE JSON object and no other text, matching this schema:\n"
        f"{_check_schema()}\n\n"
        "MATERIALS (JSON):\n"
        + json.dumps(payload, indent=1, ensure_ascii=False)
    )


def _improve_prompt(check: "PaperCheck", payload: dict[str, Any], check_result: dict[str, Any]) -> str:
    if check.apply_mode == "abstract":
        target = "the abstract body in paper/main/paper.tex (return the full replacement abstract body in 'content'; do not include \\begin{abstract}, \\newline or keywords)"
    elif check.apply_mode == "marker":
        target = (
            f"the `% BEGIN next-loop story:{check.marker}` body in paper/main/paper.tex "
            "(return the full replacement body in 'content'; do not include the marker lines or the surrounding section heading)"
        )
    else:
        target = "the manuscript LaTeX files via exact unique 'edits' (paper/main/paper.tex or paper/main/dataset_appendix_*.tex only)"
    return (
        "You are an expert editor revising a LaTeX manuscript based on the findings of a previous check. "
        "Only make changes needed to resolve the findings and standing rules. Preserve every empirical "
        "number, LaTeX label, ref, cite, table and figure reference unless a finding explicitly requires "
        "changing it; do NOT invent or change empirical numbers or add new unbacked decimals (in particular "
        "do not introduce any new decimal literals such as prior constants 0.5 or 0.3; keep all existing "
        "numeric literals verbatim). Never modify "
        "LaTeX comments (`%...`), the `% BEGIN/END next-loop story:...` structural markers, `\\includegraphics` "
        "or `\\input` paths/lines, or source artifact paths; such edits are rejected. If a finding "
        "cannot be fixed without new data/analysis, include it in 'missing_analyses' instead of guessing. "
        "Never use the word 'TimeSeers' as a model name in the abstract or main paper; use hierarchical / "
        "hierarchical no-transfer wording. Do not mention internal 'audit', 'loop' or 'next_loop' jargon "
        "in the paper; state what is done and why in plain terms. Preserve LaTeX validity.\n\n"
        f"CHECK KEY: {check.key}\nTARGET: {target}\n\n"
        f"{check.improve_instructions}\n\n"
        "Allowed edit files: paper/main/paper.tex and paper/main/dataset_appendix_*.tex only. "
        "For edits, old_text must occur exactly once in the named file; keep each old/new snippet small "
        "and exact. If no change is needed, return empty edits (and for abstract/marker return the "
        "unchanged body as content).\n\n"
        "Respond with EXACTLY ONE JSON object and no other text, matching this schema:\n"
        f"{_improve_schema(check.apply_mode)}\n\n"
        "CHECK FINDINGS:\n"
        + json.dumps(check_result, indent=1, ensure_ascii=False)
        + "\n\nMATERIALS (JSON):\n"
        + json.dumps(payload, indent=1, ensure_ascii=False)
    )


# ---------------------------------------------------------------------------
# Check definitions (append a new PaperCheck here to add a check)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PaperCheck:
    key: str
    title: str
    description: str
    apply_mode: str  # "abstract" | "marker" | "edits"
    context_builder: Callable[[dict[str, Any]], dict[str, Any]]
    check_instructions: str
    improve_instructions: str
    marker: str | None = None
    custom_check: Callable[[Path, dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None


def _ctx_abstract(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_tex": ctx["paper_tex"],
        "abstract": ctx["abstract"],
        "evaluated_datasets": ctx["evaluated_datasets"],
        "pending_datasets": [d["dataset_id"] for d in ctx["pending_datasets"]],
        "time_seers_occurrences": ctx["time_seers_occurrences"],
    }


def _ctx_methodology(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_tex": ctx["paper_tex"],
        "methodology_block": ctx["methodology_block"],
        "evaluated_datasets": ctx["evaluated_datasets"],
        "pending_datasets": [d["dataset_id"] for d in ctx["pending_datasets"]],
        "internal_wording_occurrences": ctx["internal_wording"],
    }


def _ctx_results(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_tex": ctx["paper_tex"],
        "results_block": ctx["results_block"],
        "evaluated_datasets": ctx["evaluated_datasets"],
        "pending_datasets": [d["dataset_id"] for d in ctx["pending_datasets"]],
        "appendix_inventory": ctx["appendix_inventory"],
        "special_appendix_excerpts": {
            name: ctx["appendix_texts"].get(name, "")
            for name in ("dataset_appendix_smart_home.tex", "dataset_appendix_stocks.tex")
        },
        "time_seers_occurrences": ctx["time_seers_occurrences"],
    }


def _ctx_appendices(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "evaluated_datasets": ctx["evaluated_datasets"],
        "pending_datasets": ctx["pending_datasets"],
        "appendix_inventory": ctx["appendix_inventory"],
        "appendix_texts": ctx["appendix_texts"],
        "appendix_gaps": ctx["appendix_gaps"],
    }


def _ctx_terminology(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_tex": ctx["paper_tex"],
        "section_headings": ctx["section_headings"],
        "terminology_reference": ctx["terminology_reference"],
        "abstract": ctx["abstract"],
        "methodology_block": ctx["methodology_block"],
        "results_block": ctx["results_block"],
        "appendix_inventory": ctx["appendix_inventory"],
        "appendix_texts": ctx["appendix_texts"],
        "internal_wording_occurrences": ctx["internal_wording"],
        "time_seers_occurrences": ctx["time_seers_occurrences"],
    }


def _ctx_visual(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_tex": ctx["paper_tex"],
        "paper_text": ctx["paper_text"],
        "appendix_inventory": ctx["appendix_inventory"],
        "appendix_texts": ctx["appendix_texts"],
        "pdfs": ["paper/main/paper.pdf", "paper/jss/paper.pdf"],
        "layout_rules": {
            "floats": "Tables/figures must fit inside the text block/page margins; no clipped or off-page content, no overlap with text or captions; table captions above tables and figure captions below figures; floats should be near their first textual reference, preferably top/bottom of a page, and must not strand captions, create avoidable blank half-pages, or interrupt section flow badly.",
            "paragraphs": "No paragraph line or long unbreakable token (e.g. a long \\texttt{...} path or identifier) may exceed the page/column margins or be clipped; avoid bad hyphenation, rivers or overlapping text.",
            "glyphs": "Every character must render: no question marks/exclamation marks replacing characters, no missing-glyph boxes/tofu, no garbled accents or math symbols, no wrong/missing subscripts or superscripts, no unresolved ?? references.",
            "page_composition": "Avoid orphaned section headings at page bottoms, widowed captions, inconsistent margins/headers/footers, overlapping page numbers, uneven spacing, unreadably small table fonts, or awkward large gaps caused by float barriers/placement.",
        },
    }


PAPER_CHECKS: list[PaperCheck] = [
    PaperCheck(
        key="abstract",
        title="Abstract check",
        description="Checks that the abstract reflects the paper idea, major storyline and key results without overloading on numbers.",
        apply_mode="abstract",
        context_builder=_ctx_abstract,
        check_instructions=(
            "Check the abstract against the supplied evaluated dataset facts. Verify: "
            "(1) the paper idea is reflected correctly (Bayesian transfer learning: a posterior inferred "
            "from a relevant long context series informs the priors of a short-series model; hierarchical / "
            "partial pooling; explicit transfer regularisation); "
            "(2) it states the major storyline accurately for the five Vangja comparators: the headline "
            "model combines hierarchical partial pooling over the long context group and short target "
            "group(s) with Stage-1 posterior-to-prior transfer; the other comparators are transfer only, "
            "hierarchical pooling without transfer, target-only without transfer, and the full-history "
            "reference; do NOT allow the word "
            "'TimeSeers' or 'TimeSeers-like' in the abstract — readers may not know that model, so use "
            "hierarchical / no-transfer wording; "
            "(3) it contains the important results from the evaluated datasets (without falsely claiming "
            "wins where the supplied facts show the best classical baseline is better); "
            "(4) it is not too long, not overwhelming, and not overloaded with raw numbers (keep only "
            "headline values and the qualitative story). Report every concrete problem with location and "
            "a suggested fix."
        ),
        improve_instructions=(
            "Rewrite the abstract body so it passes the abstract check. Keep it concise (about 150-250 "
            "words), preserve the key idea, the five-comparator structure (transfer+hierarchical headline, "
            "transfer only, hierarchical no-transfer, target-only, full-history reference) and only the most "
            "important headline results honestly. Do not use "
            "'TimeSeers' anywhere in the abstract. Do not introduce or alter empirical numbers: reuse only "
            "numbers already present in the supplied facts/abstract. Keep LaTeX valid. Return the full "
            "replacement abstract body in 'content'."
        ),
    ),
    PaperCheck(
        key="methodology",
        title="Methodology check",
        description="Checks dataset/model descriptions for all evaluated datasets and removes internal audit jargon.",
        apply_mode="marker",
        marker="methodology",
        context_builder=_ctx_methodology,
        check_instructions=(
            "Check the methodology block and the supplied evaluated dataset specs. Verify: "
            "(1) every already-evaluated/run dataset has the required dataset description (what data/units, "
            "frequency, context, target, origins, horizons, scaling/transform) and model description "
            "(Stage-1 context model; Stage-2 joint hierarchical model containing the context series as a "
            "group with the target series and partial pooling; transfer prior/regularisation; the five "
            "comparators are transfer+hierarchical, transfer only, hierarchical no-transfer, target-only, "
            "and full-history reference; priors/regularization); "
            "(2) the paper does NOT talk about an 'audit' or internal verification workflow — this is "
            "something done internally, not a concept to present to readers; the paper should simply state "
            "what analyses are done and explain why in plain terms. Flag every occurrence of 'audit', "
            "'audit-driven', 'audited', 'next-loop' or internal workflow jargon, including headings and "
            "other main-text occurrences supplied in internal_wording_occurrences; "
            "(3) pending datasets are clearly placeholders and not described as evaluated. Be precise "
            "and cite locations; do not invent missing component details."
        ),
        improve_instructions=(
            "Rewrite the methodology block to cover every evaluated dataset with its required dataset and "
            "model description, written in plain scientific language. Remove every mention of 'audit' / "
            "'audit-driven' / internal workflow jargon from the methodology and use small exact 'edits' "
            "for any remaining occurrences elsewhere in paper/main/paper.tex (such as Contributions or "
            "Limitations). State analyses directly and explain why they are done, without referring to "
            "an internal audit process. Do not change empirical numbers, labels or refs. Return the full "
            "replacement methodology body in 'content' plus any needed outside edits in 'edits'."
        ),
    ),
    PaperCheck(
        key="results",
        title="Results check",
        description="Checks complete, equal, appendix-deferring results reporting and the benchmark storyline.",
        apply_mode="marker",
        marker="results",
        context_builder=_ctx_results,
        check_instructions=(
            "Check the Results section against the supplied evaluated dataset facts and appendix inventory. "
            "Verify: (1) all important results are reported; (2) the reader is clearly deferred to the "
            "appendices for detailed tables/analyses; (3) every evaluated dataset gets equal treatment in "
            "this section (each dataset has its headline comparison against hierarchical no-transfer, "
            "Prophet-like and best classical baseline; tables/figures are dataset-labelled and not "
            "silently mixed or omitted); (4) the major story is accurate and checks out against the "
            "supplied numbers: the main eight loop datasets are the real test set; smart-home was used to "
            "develop Vangja and its results neither deny nor confirm the idea; stocks is a just-for-fun "
            "example expected to be difficult because Vangja has no autoregressive components, yet frame "
            "it as somewhat of a win only where the facts support it; check whether the evaluated datasets "
            "perform better or worse than baselines and flag any false generic claims (e.g. claiming a "
            "win over the best baseline where the median is worse). Also flag 'TimeSeers' usage. Report "
            "concrete issues and suggest specific fixes without inventing numbers."
        ),
        improve_instructions=(
            "Rewrite the Results section to satisfy the results check: give every evaluated dataset equal, "
            "clearly labelled treatment; report the important headline results honestly; defer detailed "
            "tables/analyses to the dataset appendices; keep the main eight loop datasets as the real test "
            "set; describe smart-home as the development showcase whose results neither deny nor confirm the "
            "idea; describe stocks as the just-for-fun negative example expected to be hard because Vangja "
            "has no autoregressive components (portray any positive aspect only if the supplied facts "
            "support it). Base all win/loss statements on the supplied facts, not generic boilerplate. "
            "Avoid 'TimeSeers' model naming. Do not alter empirical numbers, labels, refs or tables; return "
            "the full replacement results body in 'content'."
        ),
    ),
    PaperCheck(
        key="appendices",
        title="Appendices check",
        description="Checks equal treatment and uniform analyses across all dataset appendices; records missing analyses.",
        apply_mode="edits",
        context_builder=_ctx_appendices,
        check_instructions=(
            "Check all dataset appendices against each other and against the evaluated datasets. Verify: "
            "(1) all datasets are treated equally in the appendices and have the same analysis sections "
            "(dataset/setup, scaling, model rationale/transfer regularisation, Bayesian workflow/prior "
            "selection, results/model comparison, paired contrasts/negative transfer/descriptors, "
            "supplemental analyses, failures/availability/gaps/limitations, provenance/reproducibility); "
            "(2) completed datasets have real analyses rather than avoidable placeholders; pending "
            "datasets have uniform explicit placeholders; (3) any analysis that is missing for a completed "
            "dataset is identified precisely. If something is missing and can be supplied from existing "
            "artifacts, say which appendix edit adds it; if it needs a new analysis run, put it in "
            "'missing_analyses' with dataset, analysis and reason. Use the supplied appendix_gaps and "
            "appendix inventory as evidence; do not fabricate results."
        ),
        improve_instructions=(
            "Improve the appendices where safe using exact unique 'edits' on paper/main/dataset_appendix_*.tex: "
            "add missing structural/placeholder content, align section wording and ensure completed datasets "
            "do not lack analyses that already exist in their methodology artifacts. Never fabricate numbers "
            "or results. Anything that would require a new analysis run belongs in 'missing_analyses' with "
            "dataset, analysis and reason; the command will write those to paper/MISSING_ANALYSES.md."
        ),
    ),
    PaperCheck(
        key="terminology",
        title="Terminology consistency check",
        description="Checks terminology and model naming consistency across methodology, results and appendices.",
        apply_mode="edits",
        context_builder=_ctx_terminology,
        check_instructions=(
            "Check terminology consistency across the methodology, results and appendices against the "
            "earlier terminology reference sections supplied here. Verify: (1) the same concepts, model "
            "names, component names and axis/metric names are used consistently; the reader who read the "
            "earlier sections should not encounter unexplained aliases or wonder what a term means; "
            "(2) abbreviations are introduced once and reused consistently; (3) model naming does not "
            "drift between synonyms (e.g. Vangja + partial pooling + transfer should match the defined "
            "name; the five Vangja comparators should be named consistently in plain English (transfer + "
            "hierarchical; transfer only; hierarchical without transfer; target-only; full-history "
            "reference) and no letter-coded arms; avoid unexplained "
            "'TimeSeers' names in the abstract/main text); (4) results and appendices do not contradict "
            "definitions established in earlier sections. Report concrete locations and suggested exact "
            "terminology replacements; do not invent new terms."
        ),
        improve_instructions=(
            "Apply exact unique terminology fixes via 'edits' across paper/main/paper.tex and "
            "paper/main/dataset_appendix_*.tex so methodology, results and appendices use the same terms "
            "as the earlier sections. Prefer the established terminology from the supplied reference; do "
            "not rename concepts arbitrarily or change empirical numbers, labels, refs or cites. If a "
            "term is ambiguous and needs a human decision, explain it in summary rather than guessing."
        ),
    ),
    PaperCheck(
        key="visual",
        title="Visual layout check",
        description=(
            "Renders every page of each manuscript PDF to one PNG and launches parallel page subagents "
            "to find overflow, clipping, broken glyphs, bad float placement and other journal layout problems."
        ),
        apply_mode="edits",
        context_builder=_ctx_visual,
        custom_check=lambda root, payload, options: _run_visual_check(root, payload, options),
        check_instructions=(
            "Visual layout check: compile/find manuscript PDFs, render each page separately to one PNG, "
            "and launch one visual subagent per page in parallel. Each subagent inspects only its page "
            "for overflow/clipping of tables or figures, overflowing paragraphs and long \\texttt paths, "
            "missing/garbled glyphs and sub/superscripts, bad float placement/page composition, and "
            "general journal/conference layout norms."
        ),
        improve_instructions=(
            "Fix the visual/layout problems reported in the visual check findings using exact unique edits "
            "in paper/main/paper.tex or paper/main/dataset_appendix_*.tex. You may adjust LaTeX layout "
            "commands/packages usage, column widths, table/figure float placement, captions, line breaking "
            "or texttt path breaking (e.g. \\allowbreak or reflow), and escape/character fixes, but never "
            "change empirical numbers, labels, refs, cites or meaning. If a layout problem can only be fixed "
            "by regenerating a generated table or artifact, report it clearly in summary instead of editing "
            "generated files."
        ),
    ),
]

CHECKS_BY_KEY: dict[str, PaperCheck] = {check.key: check for check in PAPER_CHECKS}


# ---------------------------------------------------------------------------
# Parsing and applying LLM results
# ---------------------------------------------------------------------------

def parse_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        raise PaperCheckError("empty LLM response where JSON was required")
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            data, _end = decoder.raw_decode(text[match.start() :])
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    raise PaperCheckError(f"could not parse JSON object from LLM response: {raw[:400]!r}")


def _coerce_check(data: dict[str, Any]) -> dict[str, Any]:
    issues = data.get("issues")
    if not isinstance(issues, list):
        issues = []
    cleaned_issues = []
    for item in issues:
        if isinstance(item, dict):
            cleaned_issue = {
                "severity": str(item.get("severity", "medium")),
                "location": str(item.get("location", "")),
                "problem": str(item.get("problem", "")),
                "suggested_fix": str(item.get("suggested_fix", "")),
            }
            if item.get("category") is not None:
                cleaned_issue["category"] = str(item.get("category"))
            cleaned_issues.append(cleaned_issue)
    missing = data.get("missing_analyses")
    if not isinstance(missing, list):
        missing = []
    cleaned_missing = []
    for item in missing:
        if isinstance(item, dict):
            cleaned_missing.append(
                {
                    "dataset": str(item.get("dataset", "")),
                    "analysis": str(item.get("analysis", "")),
                    "reason": str(item.get("reason", "")),
                }
            )
    raw_passed = data.get("passed")
    if isinstance(raw_passed, str):
        passed = raw_passed.strip().lower() in {"true", "1", "yes"}
    else:
        passed = bool(raw_passed)
    out = {
        "passed": passed,
        "summary": str(data.get("summary", "")),
        "issues": cleaned_issues,
        "missing_analyses": cleaned_missing,
    }
    for extra_key in ("pages", "documents", "compile"):
        if extra_key in data:
            out[extra_key] = data[extra_key]
    return out


def _coerce_improve(data: dict[str, Any]) -> dict[str, Any]:
    edits = data.get("edits")
    if not isinstance(edits, list):
        edits = []
    cleaner_edits = []
    for item in edits:
        if isinstance(item, dict) and item.get("file") and isinstance(item.get("old_text"), str) and isinstance(item.get("new_text"), str):
            cleaner_edits.append(
                {"file": str(item["file"]), "old_text": item["old_text"], "new_text": item["new_text"]}
            )
    missing = data.get("missing_analyses")
    if not isinstance(missing, list):
        missing = []
    cleaner_missing = []
    for item in missing:
        if isinstance(item, dict):
            cleaner_missing.append(
                {
                    "dataset": str(item.get("dataset", "")),
                    "analysis": str(item.get("analysis", "")),
                    "reason": str(item.get("reason", "")),
                }
            )
    out = {
        "summary": str(data.get("summary", "")),
        "edits": cleaner_edits,
        "missing_analyses": cleaner_missing,
    }
    if isinstance(data.get("content"), str):
        out["content"] = data["content"]
    return out


def _replace_abstract_body(text: str, content: str) -> str:
    m = re.search(r"(\\begin\{abstract\}\s*\n)(.*?)(?=\n\\newline|\n\\end\{abstract\})", text, re.S)
    if not m:
        raise PaperCheckError("abstract environment not found in paper/main/paper.tex")
    body = re.sub(r"\n\s*\n+", "\n", content.strip())
    return text[: m.start(2)] + body + text[m.end(2) :]


def _replace_marker_body(text: str, name: str, content: str) -> str:
    start, end = _marker_bounds(text, name)
    return text[:start] + "\n" + content.strip() + "\n" + text[end:]


_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?\d+\.\d+)(?![\d.])")


def _load_allowed_decimals(root: Path) -> set[float]:
    claims_path = root / "paper" / "CLAIMS.json"
    allowed: set[float] = set()
    if not claims_path.is_file():
        return allowed
    try:
        payload = json.loads(claims_path.read_text(encoding="utf-8"))
    except Exception:
        return allowed
    for claim in payload.get("claims", []) if isinstance(payload, dict) else []:
        raw = str(claim.get("value", "")).replace("%", "").replace(",", "").strip()
        try:
            allowed.add(round(float(raw), 10))
        except (TypeError, ValueError):
            pass
    for value in payload.get("ignore", []) if isinstance(payload, dict) else []:
        try:
            allowed.add(round(float(value), 10))
        except (TypeError, ValueError):
            pass
    return allowed


_STRIP_COMMANDS = [
    "cite", "citep", "citet", "ref", "eqref", "label", "input", "include",
    "bibliography", "bibliographystyle", "url", "href", "includegraphics",
    "usepackage", "documentclass", "begin", "end", "newcommand", "renewcommand",
    "setlength", "hspace", "vspace", "cline", "multicolumn", "texttt", "parbox", "fbox",
]


def _strip_tex_for_decimals(text: str) -> str:
    cleaned = re.sub(r"(?<!\\)%.*", "", text)
    cleaned = cleaned.replace("$-$", "-")
    for command in _STRIP_COMMANDS:
        cleaned = re.sub(r"\\" + command + r"\*?(?:\[[^\]]*\])?\{[^{}]*\}", " ", cleaned)
    return cleaned


def _unbacked_decimals(text: str, allowed: set[float]) -> list[float]:
    cleaned = _strip_tex_for_decimals(text)
    found: set[float] = set()
    for match in _DECIMAL_RE.finditer(cleaned):
        value = round(float(match.group(1)), 10)
        if value not in allowed:
            found.add(value)
    return sorted(found)


def _allowed_edit_path(root: Path, rel: str) -> Path:
    try:
        path = (root / rel).resolve()
        path.relative_to((root / "paper" / "main").resolve())
    except Exception as exc:
        raise PaperCheckError(f"edit path outside paper/main: {rel!r}") from exc
    if path.suffix != ".tex" or "generated" in path.parts:
        raise PaperCheckError(f"edits limited to paper/main/*.tex (not generated): {rel!r}")
    if not path.is_file():
        raise PaperCheckError(f"edit target does not exist: {rel!r}")
    return path


_ENV_RE = re.compile(r"\\(begin|end)\{([^{}]+)\}")


def _environment_imbalances(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for match in _ENV_RE.finditer(text):
        env = match.group(2)
        counts[env] = counts.get(env, 0) + (1 if match.group(1) == "begin" else -1)
    return {env: value for env, value in counts.items() if value != 0}


def _apply_edits(
    root: Path,
    edits: list[dict[str, Any]],
    allowed_decimals: set[float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    if allowed_decimals is None:
        allowed_decimals = _load_allowed_decimals(root)
    for edit in edits:
        try:
            path = _allowed_edit_path(root, edit["file"])
        except PaperCheckError as exc:
            skipped.append({"file": edit.get("file"), "reason": str(exc)})
            continue
        old = edit["old_text"]
        new = edit["new_text"]
        if old == new:
            continue
        protected_tokens = ("next-loop story", "% BEGIN", "% END", "\\includegraphics", "\\input{")
        if any(tok in old or tok in new for tok in protected_tokens):
            skipped.append({"file": edit.get("file"), "reason": "edit touches a protected marker/input/figure path"})
            continue
        new_decimals = _unbacked_decimals(new, allowed_decimals)
        if new_decimals:
            skipped.append({"file": edit.get("file"), "reason": f"edit introduces unbacked decimal(s): {new_decimals}"})
            continue
        text = path.read_text(encoding="utf-8")
        count = text.count(old)
        if count != 1:
            skipped.append({"file": edit.get("file"), "reason": f"old_text occurs {count} times (need exactly 1)"})
            continue
        candidate = text.replace(old, new, 1)
        imbalances = _environment_imbalances(candidate)
        if imbalances:
            skipped.append({
                "file": edit.get("file"),
                "reason": f"edit would leave unbalanced LaTeX environment(s): {imbalances}",
            })
            continue
        path.write_text(candidate, encoding="utf-8", newline="\n")
        applied.append({"file": edit["file"], "old_chars": len(old), "new_chars": len(new)})
    return applied, skipped


def _apply_improvement(
    root: Path,
    check: PaperCheck,
    improvement: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    changes: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    paper_path = root / "paper" / "main" / "paper.tex"
    text = paper_path.read_text(encoding="utf-8")
    allowed_decimals = _load_allowed_decimals(root)

    def content_ok(content: str) -> tuple[bool, list[float]]:
        if "next-loop story" in content or "% BEGIN" in content or "% END" in content:
            return False, []
        return (not _unbacked_decimals(content, allowed_decimals)), _unbacked_decimals(content, allowed_decimals)

    if check.apply_mode == "abstract":
        content = improvement.get("content")
        if isinstance(content, str) and content.strip():
            ok, bad = content_ok(content)
            if not ok:
                reason = (
                    f"abstract replacement introduces unbacked decimal(s): {bad}"
                    if bad
                    else "abstract replacement contains protected story markers"
                )
                skipped.append({"file": "paper/main/paper.tex", "reason": reason})
            else:
                new_text = _replace_abstract_body(text, content)
                if new_text != text:
                    paper_path.write_text(new_text, encoding="utf-8", newline="\n")
                    changes.append({"kind": "replace_abstract", "file": "paper/main/paper.tex"})
                    text = new_text
        elif improvement.get("edits"):
            skipped.append({"file": "paper/main/paper.tex", "reason": "abstract improvement had edits but no content"})
    elif check.apply_mode == "marker":
        content = improvement.get("content")
        marker = check.marker or ""
        if isinstance(content, str) and content.strip():
            ok, bad = content_ok(content)
            if not ok:
                reason = (
                    f"marker replacement introduces unbacked decimal(s): {bad}"
                    if bad
                    else "marker replacement contains protected story markers"
                )
                skipped.append({"file": "paper/main/paper.tex", "reason": reason})
            else:
                new_text = _replace_marker_body(text, marker, content)
                if new_text != text:
                    paper_path.write_text(new_text, encoding="utf-8", newline="\n")
                    changes.append({"kind": f"replace_marker:{marker}", "file": "paper/main/paper.tex"})
                    text = new_text
    applied, skipped_edits = _apply_edits(root, improvement.get("edits") or [], allowed_decimals)
    changes.extend([{"kind": "edit", **item} for item in applied])
    skipped.extend(skipped_edits)
    return changes, skipped


# ---------------------------------------------------------------------------
# Visual layout check (parallel one-page-per-subagent inspection)
# ---------------------------------------------------------------------------

PageRunner = Callable[[Path, Path, str], tuple[int, str, str]]

VISUAL_PROMPT_TEMPLATE = r"""You are a strict journal/conference layout reviewer inspecting ONE rendered PDF page image (one page per subagent). Look ONLY at the attached image: do not speculate about other pages or unseen content.

Document: {document}
Page: {page} of {total_pages}
PNG: {png}

Check this page carefully for ALL of the following:
1. Tables and figures: every table/figure/illustration fits completely inside the page/text block; no clipped, off-page or overflowing columns/rows; no overlapping text or captions; readable font sizes; captions are complete, not colliding, and placed on the journal-standard side (table caption above table, figure caption below figure); no table/figure separated from its caption.
2. Paragraphs and text: no line runs outside the margins/columns; no overflow/clipping/overlap; long unbreakable tokens such as \texttt{{...}} paths/identifiers/URLs must not run off the edge or get clipped; justification/hyphenation is acceptable; no text hidden behind floats.
3. Glyphs and typography: every character renders properly; no question marks, exclamation marks, empty boxes/tofu or other characters replacing intended glyphs; accents/diacritics, math symbols, subscripts and superscripts are correct; no unresolved ?? references; no garbled/missing characters.
4. Float placement and page composition: floats are near their first reference where visible, preferably top/bottom of page or on a reasonable float page; avoid awkward half-empty pages or large text gaps caused by float placement/barriers; avoid floats interrupting headings or sections badly; no orphaned/widowed section headings; no stranded/separated captions; headers/footers/page numbers do not overlap content.
5. General journal/conference layout norms: consistent margins and spacing; tables not crowded/tiny; figures clear and not distorted; captions readable; clean, professional page composition.

Report only concrete visual defects visible in this image (do not report style preferences as defects if the page is clean). For each issue give:
- category: one of overflow | clip | glyph | float_placement | spacing | typography | caption | other
- severity: high (unreadable/clipped/missing content) | medium (clear layout defect) | low (minor cosmetic)
- location: short description of where on the page
- problem: what is wrong
- suggested_fix: concrete LaTeX/text fix suggestion

Return EXACTLY ONE JSON object and no other text:
{{"page": {page}, "passed": bool, "summary": str, "issues": [{{"category": str, "severity": "high|medium|low", "location": str, "problem": str, "suggested_fix": str}}]}}
If this page is clean: {{"page": {page}, "passed": true, "summary": "page is clean", "issues": []}}.
"""


def _pdf_page_count(pdf_path: Path) -> int:
    info = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=True)
    m = re.search(r"Pages:\s+(\d+)", info.stdout)
    if not m:
        raise PaperCheckError(f"could not determine page count of {pdf_path}")
    return int(m.group(1))


def _render_pdf_page(pdf_path: Path, page: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"page_{page:03d}-*.png"):
        old.unlink()
    prefix = out_dir / f"page_{page:03d}"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "120", "-f", str(page), "-l", str(page), str(pdf_path), str(prefix)],
        capture_output=True,
        text=True,
        check=True,
    )
    matches = sorted(out_dir.glob(f"page_{page:03d}-*.png"))
    if not matches:
        raise PaperCheckError(f"pdftoppm produced no PNG for {pdf_path} page {page}")
    return matches[0]


def default_page_runner(
    root: Path,
    png: Path,
    prompt: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    timeout: int = 300,
) -> tuple[int, str, str]:
    cfg_provider, cfg_model = _model_config(Path(root))
    provider = provider or cfg_provider
    model = model or cfg_model
    cmd = [
        "pi",
        "-p",
        "--no-session",
        "--no-extensions",
        "--no-context-files",
        "--no-skills",
        "--no-prompt-templates",
        "--no-tools",
        "--provider",
        provider,
        "--model",
        model,
        f"@{png}",
        prompt,
    ]
    proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=timeout)
    return int(proc.returncode), (proc.stdout or "").strip(), (proc.stderr or "").strip()


def _normalise_visual_issues(raw_issues: Any) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if not isinstance(raw_issues, list):
        return issues
    for item in raw_issues:
        if not isinstance(item, dict):
            continue
        issues.append(
            {
                "category": str(item.get("category", "other")),
                "severity": str(item.get("severity", "medium")).lower(),
                "location": str(item.get("location", "")),
                "problem": str(item.get("problem", "")),
                "suggested_fix": str(item.get("suggested_fix", "")),
            }
        )
    return issues


def _parse_visual_page_response(raw: str, *, document: str, page: int) -> tuple[bool, list[dict[str, Any]], str]:
    try:
        data = parse_json_object(raw)
    except PaperCheckError:
        text = (raw or "").strip()
        first = next((line.strip() for line in text.splitlines() if line.strip()), "")
        if first.upper().startswith("PASS"):
            return True, [], first[:500]
        if first.upper().startswith("FAIL"):
            return False, [{
                "category": "other",
                "severity": "high",
                "location": f"{document} p.{page}",
                "problem": first[:1000],
                "suggested_fix": "Inspect the rendered page and fix the reported defect.",
            }], first[:500]
        return False, [{
            "category": "other",
            "severity": "medium",
            "location": f"{document} p.{page}",
            "problem": f"visual subagent did not return parsable JSON: {text[:500]}",
            "suggested_fix": "Inspect the page manually or rerun the visual check.",
        }], "unparseable visual response"
    issues = _normalise_visual_issues(data.get("issues"))
    summary = str(data.get("summary", ""))
    raw_passed = data.get("passed")
    if isinstance(raw_passed, str):
        passed = raw_passed.strip().lower() in {"true", "1", "yes"}
    else:
        passed = bool(raw_passed)
    if issues:
        passed = False
    return passed, issues, summary


def _run_visual_check(root: Path, payload: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    root = Path(root).resolve()
    provider = options.get("provider")
    model = options.get("model")
    compile_paper = bool(options.get("compile_paper", True))
    workers = max(1, int(options.get("visual_workers") or 6))
    page_runner = options.get("page_runner")

    setup_issues: list[dict[str, Any]] = []
    compile_result: dict[str, Any] | None = None
    paper_make = root / "paper" / "Makefile"
    if compile_paper and paper_make.is_file():
        compile_result = _run_subprocess(root, ["make", "-C", "paper", "all"], timeout=1800)
        if int(compile_result.get("returncode", 1)) != 0:
            setup_issues.append(
                {
                    "category": "other",
                    "severity": "high",
                    "location": "paper build",
                    "problem": f"LaTeX compilation failed before visual check: {compile_result.get('output_tail', '')[-1000:]}",
                    "suggested_fix": "Fix the LaTeX compilation error, then rerun the visual check.",
                }
            )
            return {
                "passed": False,
                "summary": "Visual check skipped page rendering because LaTeX compilation failed.",
                "issues": setup_issues,
                "missing_analyses": [],
                "pages": [],
                "documents": [],
                "compile": compile_result,
            }

    pdfs = [
        (root / "paper" / "main" / "paper.pdf", "paper/main/paper.pdf"),
        (root / "paper" / "jss" / "paper.pdf", "paper/jss/paper.pdf"),
    ]
    pdfs = [(path, rel) for path, rel in pdfs if path.is_file()]
    if not pdfs:
        setup_issues.append(
            {
                "category": "other",
                "severity": "high",
                "location": "paper/main/paper.pdf, paper/jss/paper.pdf",
                "problem": "No compiled manuscript PDF found for visual inspection.",
                "suggested_fix": "Compile the manuscripts (make -C paper all) and rerun the visual check.",
            }
        )
        return {
            "passed": False,
            "summary": "Visual check could not find any manuscript PDF to inspect.",
            "issues": setup_issues,
            "missing_analyses": [],
            "pages": [],
            "documents": [],
            "compile": compile_result,
        }

    visual_root = root / "next_loop" / "work" / "paper_checks" / "visual"
    tasks: list[dict[str, Any]] = []
    render_issues: list[dict[str, Any]] = []
    for pdf_path, pdf_rel in pdfs:
        doc_slug = pdf_path.parent.name
        try:
            n_pages = _pdf_page_count(pdf_path)
        except Exception as exc:  # noqa: BLE001
            setup_issues.append(
                {
                    "category": "other",
                    "severity": "high",
                    "location": pdf_rel,
                    "problem": f"Could not determine page count: {type(exc).__name__}: {exc}",
                    "suggested_fix": "Ensure the PDF is valid and poppler-utils (pdfinfo) is installed.",
                }
            )
            continue
        for page in range(1, n_pages + 1):
            try:
                png = _render_pdf_page(pdf_path, page, visual_root / doc_slug)
            except Exception as exc:  # noqa: BLE001
                render_issues.append(
                    {
                        "category": "other",
                        "severity": "high",
                        "location": f"{pdf_rel} p.{page}",
                        "problem": f"Could not render page PNG: {type(exc).__name__}: {exc}",
                        "suggested_fix": "Ensure the PDF page is valid and pdftoppm is installed.",
                    }
                )
                continue
            tasks.append(
                {
                    "pdf_rel": pdf_rel,
                    "page": page,
                    "total_pages": n_pages,
                    "png": png,
                }
            )

    runner_fn = page_runner or (
        lambda r, png, prompt: default_page_runner(r, png, prompt, provider=provider, model=model)
    )

    def inspect_one(task: dict[str, Any]) -> dict[str, Any]:
        pdf_rel = task["pdf_rel"]
        page = int(task["page"])
        png = Path(task["png"])
        prompt = VISUAL_PROMPT_TEMPLATE.format(
            document=pdf_rel,
            page=page,
            total_pages=task["total_pages"],
            png=png.relative_to(root).as_posix() if png.is_relative_to(root) else str(png),
        )
        try:
            code, stdout, stderr = runner_fn(root, png, prompt)
            if int(code) != 0:
                issues = [{
                    "category": "other",
                    "severity": "high",
                    "location": f"{pdf_rel} p.{page}",
                    "problem": f"visual subagent failed (exit {code}): {stderr[-500:]}",
                    "suggested_fix": "Rerun the visual check; if persistent, inspect the page manually.",
                }]
                return {
                    "pdf": pdf_rel,
                    "page": page,
                    "png": png.relative_to(root).as_posix() if png.is_relative_to(root) else str(png),
                    "passed": False,
                    "summary": "visual subagent failed",
                    "issues": issues,
                    "returncode": int(code),
                }
            passed, issues, summary = _parse_visual_page_response(stdout, document=pdf_rel, page=page)
            for issue in issues:
                if pdf_rel not in issue.get("location", ""):
                    issue["location"] = f"{pdf_rel} p.{page}: {issue.get('location', '')}".rstrip(": ")
            return {
                "pdf": pdf_rel,
                "page": page,
                "png": png.relative_to(root).as_posix() if png.is_relative_to(root) else str(png),
                "passed": passed,
                "summary": summary,
                "issues": issues,
                "returncode": int(code),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "pdf": pdf_rel,
                "page": page,
                "png": png.relative_to(root).as_posix() if png.is_relative_to(root) else str(png),
                "passed": False,
                "summary": "visual subagent error",
                "issues": [{
                    "category": "other",
                    "severity": "high",
                    "location": f"{pdf_rel} p.{page}",
                    "problem": f"visual subagent error: {type(exc).__name__}: {exc}",
                    "suggested_fix": "Rerun the visual check or inspect the page manually.",
                }],
                "returncode": -1,
            }

    pages_out: list[dict[str, Any]] = []
    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            pages_out = list(pool.map(inspect_one, tasks))

    all_issues: list[dict[str, Any]] = []
    for issue in setup_issues + render_issues:
        all_issues.append(issue)
    for page_entry in pages_out:
        all_issues.extend(page_entry.get("issues") or [])

    passed = (
        not setup_issues
        and not render_issues
        and bool(pages_out)
        and all(bool(p.get("passed")) for p in pages_out)
    )
    pages_failed = sum(1 for p in pages_out if not p.get("passed"))
    summary = (
        f"Visual check reviewed {len(pages_out)} page(s) across {len(pdfs)} PDF(s): "
        f"{len(pages_out) - pages_failed} page(s) clean, {pages_failed} page(s) with issues."
    )
    if setup_issues or render_issues:
        summary += f" {len(setup_issues) + len(render_issues)} setup/render issue(s)."
    return {
        "passed": passed,
        "summary": summary,
        "issues": all_issues,
        "missing_analyses": [],
        "pages": pages_out,
        "documents": [rel for _, rel in pdfs],
        "compile": compile_result,
    }


# ---------------------------------------------------------------------------
# LLM runner and verification
# ---------------------------------------------------------------------------

def default_llm_runner(
    prompt: str,
    root: Path,
    *,
    provider: str | None = None,
    model: str | None = None,
    timeout: int = 2400,
) -> str:
    cfg_provider, cfg_model = _model_config(Path(root))
    provider = provider or cfg_provider
    model = model or cfg_model
    cmd = [
        "pi",
        "-p",
        "--no-session",
        "--no-extensions",
        "--no-context-files",
        "--no-skills",
        "--no-prompt-templates",
        "--no-tools",
        "--provider",
        provider,
        "--model",
        model,
    ]
    try:
        # pi reads the prompt from stdin in non-interactive mode; this avoids
        # Linux's per-argument size limit for the large manuscript contexts.
        proc = subprocess.run(cmd, input=prompt, cwd=str(root), capture_output=True, text=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        raise PaperCheckError(f"LLM invocation failed: {type(exc).__name__}: {exc}") from exc
    if proc.returncode != 0:
        raise PaperCheckError(f"LLM invocation failed (exit {proc.returncode}): {proc.stderr[-1000:]}")
    if not proc.stdout.strip():
        raise PaperCheckError("LLM invocation returned empty output")
    return proc.stdout.strip()


def _run_subprocess(root: Path, argv: list[str], *, timeout: int) -> dict[str, Any]:
    try:
        proc = subprocess.run(argv, cwd=str(root), capture_output=True, text=True, timeout=timeout)
        return {
            "command": argv,
            "returncode": int(proc.returncode),
            "output_tail": (proc.stdout or proc.stderr or "")[-2000:],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "command": argv,
            "returncode": -1,
            "output_tail": f"{type(exc).__name__}: {exc}",
        }


def default_verify(root: Path, *, compile_paper: bool = True) -> dict[str, Any]:
    root = Path(root).resolve()
    results: dict[str, Any] = {}
    commands: list[tuple[str, list[str], int]] = []
    if (root / "paper_build" / "build.py").is_file():
        commands.append(("paper_build_build", ["uv", "run", "python", "paper_build/build.py"], 600))
        commands.append(("paper_build_check", ["uv", "run", "python", "paper_build/build.py", "--check"], 600))
    if (root / "paper" / "claims_check.py").is_file():
        commands.append(("claims_check", ["uv", "run", "python", "paper/claims_check.py"], 300))
    if compile_paper and (root / "paper" / "Makefile").is_file():
        commands.append(("compile", ["make", "-C", "paper", "all"], 1800))
    for name, argv, timeout in commands:
        results[name] = _run_subprocess(root, argv, timeout=timeout)
    return results


def _verification_ok(results: dict[str, Any]) -> bool:
    return all(int(v.get("returncode", 1)) == 0 for v in results.values() if isinstance(v, dict))


# ---------------------------------------------------------------------------
# Missing analyses report
# ---------------------------------------------------------------------------

def _write_missing_analyses(
    root: Path,
    context: dict[str, Any],
    report_checks: list[dict[str, Any]],
    deterministic_gaps: list[dict[str, Any]],
) -> Path:
    path = root / MISSING_ANALYSES_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Missing analyses — `/loop/paper` checks", "", f"Generated: {utc_now()}", ""]
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def add(item: dict[str, Any], source: str) -> None:
        dataset = str(item.get("dataset") or item.get("dataset_id") or "").strip()
        analysis = str(item.get("analysis") or item.get("item") or "").strip()
        reason = str(item.get("reason") or "").strip()
        key = (dataset, analysis, reason)
        if key in seen:
            return
        seen.add(key)
        merged.append({"dataset": dataset, "analysis": analysis, "reason": reason, "source": source})

    for gap in deterministic_gaps:
        add(gap, str(gap.get("source") or "deterministic"))
    for entry in report_checks:
        for item in (entry.get("check") or {}).get("missing_analyses") or []:
            add(item, f"{entry['key']}/check")
        for item in (entry.get("improve") or {}).get("missing_analyses") or []:
            add(item, f"{entry['key']}/improve")

    if merged:
        lines += ["## Missing analyses / runs needed", ""]
        for item in merged:
            ds = item["dataset"] or "(unspecified dataset)"
            lines.append(f"- **{ds}** — {item['analysis'] or '(unspecified analysis)'}: {item['reason']} _{item['source']}_")
    else:
        lines += ["## Missing analyses / runs needed", "", "No missing analyses reported by the deterministic inventory or the LLM checks."]

    pending = context.get("pending_datasets") or []
    if pending:
        lines += ["", "## Pending datasets (placeholders, not yet evaluated)", ""]
        for p in pending:
            lines.append(f"- `{p.get('dataset_id')}` ({p.get('slug')}) — {p.get('title')}")

    lines += ["", "## Check summaries", ""]
    for entry in report_checks:
        check = entry.get("check", {})
        lines.append(
            f"- **{entry['key']}** ({entry['title']}): "
            f"{'passed' if check.get('passed') else 'issues found'} — {check.get('summary', '')}"
        )
        for issue in check.get("issues") or []:
            lines.append(f"  - [{issue.get('severity')}] {issue.get('location')}: {issue.get('problem')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def _snapshot_editable_files(root: Path, backup_dir: Path) -> dict[str, bytes]:
    backup_dir.mkdir(parents=True, exist_ok=True)
    snapshot: dict[str, bytes] = {}
    main = root / "paper" / "main"
    candidates = [main / "paper.tex"] + sorted(main.glob("dataset_appendix_*.tex"))
    for path in candidates:
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            snapshot[rel] = path.read_bytes()
            dest = backup_dir / path.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(snapshot[rel])
    return snapshot


def _restore_snapshot(root: Path, snapshot: dict[str, bytes]) -> None:
    for rel, data in snapshot.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def _validate_paper_structure(root: Path) -> None:
    paper = root / "paper" / "main" / "paper.tex"
    text = paper.read_text(encoding="utf-8")
    if not _extract_abstract(text):
        raise PaperCheckError("paper/main/paper.tex abstract is missing after improvement")
    for name in ("methodology", "results", "limitations", "conclusion"):
        _marker_bounds(text, name)


def run_paper_checks(
    root: Path,
    *,
    checks: list[str] | None = None,
    check_only: bool = False,
    llm_runner: LLMRunner | None = None,
    page_runner: PageRunner | None = None,
    visual_workers: int = 6,
    verify_fn: VerifyFn | None = None,
    compile_paper: bool = True,
    provider: str | None = None,
    model: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run registered paper checks and (unless check_only) improve the paper.

    ``llm_runner(prompt, root)`` is injectable for offline tests.
    """
    root = Path(root).resolve()
    context = build_paper_context(root)
    selected_keys = [c.strip() for c in (checks or []) if str(c).strip()] or [c.key for c in PAPER_CHECKS]
    unknown = [k for k in selected_keys if k not in CHECKS_BY_KEY]
    if unknown:
        raise PaperCheckError(f"unknown paper check(s): {', '.join(unknown)}; available: {', '.join(CHECKS_BY_KEY)}")
    selected = [CHECKS_BY_KEY[key] for key in selected_keys]

    runner: LLMRunner = llm_runner or (lambda prompt, r: default_llm_runner(prompt, r, provider=provider, model=model))
    stamp = utc_now().replace(":", "").replace("-", "").replace(".", "")
    work_dir = root / "next_loop" / "work" / "paper_checks"
    work_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = root / BACKUP_REL / stamp
    snapshot: dict[str, bytes] = {}
    if not check_only:
        snapshot = _snapshot_editable_files(root, backup_dir)

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "created_at": utc_now(),
        "root": str(root),
        "check_only": bool(check_only),
        "checks_requested": selected_keys,
        "checks": [],
        "changes": [],
        "skipped_edits": [],
        "verification": {},
        "rolled_back": False,
        "backup": backup_dir.relative_to(root).as_posix() if not check_only else None,
    }
    options = {
        "provider": provider,
        "model": model,
        "compile_paper": compile_paper,
        "page_runner": page_runner,
        "visual_workers": visual_workers,
    }
    try:
        for check in selected:
            if not check_only:
                context = build_paper_context(root)
            payload = check.context_builder(context)
            if check.custom_check is not None:
                check_result = _coerce_check(check.custom_check(root, payload, options))
            else:
                raw_check = runner(_check_prompt(check, payload), root)
                check_result = _coerce_check(parse_json_object(raw_check))
            entry: dict[str, Any] = {
                "key": check.key,
                "title": check.title,
                "description": check.description,
                "check": check_result,
                "improve": None,
                "changes": [],
                "skipped": [],
            }
            report["checks"].append(entry)
            if check_only:
                continue
            raw_improve = runner(_improve_prompt(check, payload, check_result), root)
            improve_result = _coerce_improve(parse_json_object(raw_improve))
            entry["improve"] = improve_result
            changes, skipped = _apply_improvement(root, check, improve_result)
            _validate_paper_structure(root)
            entry["changes"] = changes
            entry["skipped"] = skipped
            report["changes"].extend({"check": check.key, **c} for c in changes)
            report["skipped_edits"].extend({"check": check.key, **s} for s in skipped)
            report["checks"][-1] = entry
    except Exception as exc:  # noqa: BLE001
        if not check_only and snapshot:
            _restore_snapshot(root, snapshot)
        report["rolled_back"] = True
        report["error"] = f"{type(exc).__name__}: {exc}"
        try:
            _write_missing_analyses(root, context, report["checks"], context.get("appendix_gaps") or [])
            report["missing_analyses_md"] = MISSING_ANALYSES_REL
        except Exception:
            pass
        report_path = root / REPORT_REL
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        raise PaperCheckError(f"paper check pipeline failed: {type(exc).__name__}: {exc}") from exc

    missing_path = _write_missing_analyses(root, context, report["checks"], context.get("appendix_gaps") or [])
    report["missing_analyses_md"] = MISSING_ANALYSES_REL

    if not check_only:
        verifier = verify_fn or (lambda r: default_verify(r, compile_paper=compile_paper))
        try:
            verification = verifier(root)
        except Exception as exc:  # noqa: BLE001
            verification = {"verify": {"returncode": -1, "output_tail": f"{type(exc).__name__}: {exc}"}}
        report["verification"] = verification
        if isinstance(verification, dict) and verification and not _verification_ok(verification):
            _restore_snapshot(root, snapshot)
            report["rolled_back"] = True
            report["rollback_reason"] = "post-improvement verification failed"
        elif snapshot and not report["changes"]:
            pass

    report_path = root / REPORT_REL
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        f"paper checks complete — {len(report['checks'])} check(s), "
        f"{sum(1 for c in report['checks'] if c.get('improve') is not None)} improvement call(s), "
        f"{len(report['changes'])} applied change(s)"
    ]
    lines.append(f"report: {REPORT_REL}")
    lines.append(f"missing analyses: {MISSING_ANALYSES_REL}")
    if report["rolled_back"]:
        lines.append("WARNING: verification failed after improvements; all manuscript edits were rolled back.")
    elif report["verification"]:
        parts = []
        for name, res in report["verification"].items():
            if isinstance(res, dict):
                parts.append(f"{name}={res.get('returncode', '?')}")
        if parts:
            lines.append("verification: " + ", ".join(parts))
    if report["skipped_edits"]:
        lines.append(f"skipped edits: {len(report['skipped_edits'])} (see {REPORT_REL})")
    return "\n".join(lines) + "\n", report


def list_checks() -> list[dict[str, str]]:
    return [
        {"key": c.key, "title": c.title, "description": c.description, "apply_mode": c.apply_mode}
        for c in PAPER_CHECKS
    ]


__all__ = [
    "PAPER_CHECKS",
    "CHECKS_BY_KEY",
    "PaperCheck",
    "PaperCheckError",
    "build_paper_context",
    "collect_dataset_facts",
    "collect_appendix_inventory",
    "collect_appendix_gaps",
    "parse_json_object",
    "default_llm_runner",
    "default_page_runner",
    "default_verify",
    "run_paper_checks",
    "list_checks",
]
