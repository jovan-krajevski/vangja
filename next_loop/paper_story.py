"""Whole-manuscript story updater for ``/loop/dataset/{ID}/paper``.

The old paper was built around the stocks and smart-home case studies.  This
module deterministically restructures the main manuscript so the new benchmark
datasets are the main evidence:

* replaces the abstract with a story generated from persisted methodology
  artifacts (all decimals claimed);
* adds a new-benchmark methodology paragraph and a new main Results section
  with a cross-dataset table;
* moves the old Results body (stocks/smart-home tables) into an appendix so
  the main results are no longer stocks-heavy;
* adds new-limitations and conclusion paragraphs;
* preserves old claims/qualifications and uses idempotent marker blocks so
  repeated ``/paper`` calls update rather than duplicate text.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from .common import utc_now


class StoryClaimBuilder:
    def __init__(self, dataset_id: str, artifact_path: str, manifest_sha: str):
        self.dataset_id = dataset_id
        self.artifact_path = artifact_path
        self.manifest_sha = manifest_sha
        self.claims: list[dict[str, Any]] = []
        self.counter = 0

    def fmt(self, value: Any, digits: int, text: str) -> tuple[str, Any]:
        if value is None:
            return "NA", None
        try:
            f = float(value)
        except (TypeError, ValueError):
            return "NA", None
        if not pd.notna(f):
            return "NA", None
        raw = f"{f:.{digits}f}"
        latex = "$-$" + raw[1:] if raw.startswith("-") else raw
        self.counter += 1
        self.claims.append(
            {
                "id": f"NS-{self.dataset_id}-{self.counter:03d}",
                "paper": "main",
                "value": raw,
                "text": text,
                "artifact": self.artifact_path,
                "manifest_sha": self.manifest_sha,
            }
        )
        return latex, f


def _model_medians(summary: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in summary.get("comparison_table", []) or []:
        h = str(row.get("horizon"))
        m = str(row.get("model"))
        out[(h, m)] = row
    return out


def _best_baseline(summary: dict[str, Any], horizon: str) -> dict[str, Any] | None:
    rows = [
        r
        for r in summary.get("comparison_table", []) or []
        if str(r.get("horizon")) == str(horizon)
        and not str(r.get("model", "")).startswith("vangja_")
        and pd.notna(r.get("median_rel_mae"))
    ]
    if not rows:
        return None
    return min(rows, key=lambda r: float(r["median_rel_mae"]))


def _escape_tex(text: Any) -> str:
    s = str(text)
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )


def _marker(name: str) -> tuple[str, str]:
    return f"% BEGIN next-loop story:{name}", f"% END next-loop story:{name}"


def _replace_marker_block(text: str, name: str, block: str) -> str:
    begin, end = _marker(name)
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    wrapped = f"{begin}\n{block.rstrip()}\n{end}"
    if pattern.search(text):
        return pattern.sub(lambda _m: wrapped, text, count=1)
    return text


def _insert_marker_after_heading(text: str, heading_re: str, name: str, block: str) -> str:
    begin, end = _marker(name)
    wrapped = f"{begin}\n{block.rstrip()}\n{end}"
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    if pattern.search(text):
        return pattern.sub(lambda _m: wrapped, text, count=1)
    m = re.search(heading_re, text)
    if not m:
        return text
    pos = m.end()
    return text[:pos] + "\n" + wrapped + "\n" + text[pos:]


def build_story_payload(records: list[dict[str, Any]]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Build narrative blocks and claims from completed dataset summaries.

    Each record is ``{spec, summary, summary_rel, manifest_sha}``.  Only
    records with a persisted methodology summary should be supplied.
    """
    claims: list[dict[str, Any]] = []
    builders: dict[str, StoryClaimBuilder] = {}
    for rec in records:
        spec = rec["spec"]
        b = StoryClaimBuilder(spec.dataset_id, rec["summary_rel"], rec["manifest_sha"])
        builders[spec.dataset_id] = b
        claims.extend(b.claims)  # placeholder; refreshed after formatting below

    # Rebuild claims in deterministic formatting order: we create builders
    # again and collect claims as values are formatted.
    builders = {}
    claims = []

    def get_builder(rec):
        did = rec["spec"].dataset_id
        if did not in builders:
            builders[did] = StoryClaimBuilder(did, rec["summary_rel"], rec["manifest_sha"])
        return builders[did]

    # ---- abstract ----
    abstract_parts = [
        "This paper studies Bayesian transfer learning within a generalised additive model: a posterior inferred from a related long context time series informs the priors of a structurally identical short-series model, combined with hierarchical pooling and explicit transfer-regularisation potentials, implemented in the open-source Python package Vangja."
    ]
    new_dataset_names = ", ".join(rec["spec"].title for rec in records)
    if records:
        abstract_parts.append(
            f"The main empirical evidence is a new multi-dataset benchmark ({_escape_tex(new_dataset_names)}), evaluated with pre-registered designs, multiple origins and both planned horizons."
        )
    for rec in records:
        spec = rec["spec"]
        summary = rec["summary"]
        b = get_builder(rec)
        vals = _model_medians(summary)
        t1 = vals.get(("T1", "vangja_transfer"))
        t1_nt = vals.get(("T1", "vangja_notransfer"))
        t1_po = vals.get(("T1", "vangja_target_only"))
        best = _best_baseline(summary, "T1")
        if t1:
            v_t, _ = b.fmt(t1.get("median_rel_mae"), 4, f"abstract T1 median Relative MAE for {spec.dataset_id} vangja_transfer")
            sentence = f"On {_escape_tex(spec.title)} ({_escape_tex(spec.dataset_id)}), the headline Vangja + partial pooling + transfer model attains a T1 median Relative MAE against persistence of {v_t}"
            if t1_nt:
                v_nt, _ = b.fmt(t1_nt.get("median_rel_mae"), 4, f"abstract T1 median Relative MAE for {spec.dataset_id} vangja_notransfer")
                sentence += f", compared with {v_nt} for the TimeSeers-like hierarchical no-transfer model"
            if t1_po:
                v_po, _ = b.fmt(t1_po.get("median_rel_mae"), 4, f"abstract T1 median Relative MAE for {spec.dataset_id} vangja_target_only")
                sentence += f" and {v_po} for the Prophet-like target-only model"
            if best:
                v_b, _ = b.fmt(best.get("median_rel_mae"), 4, f"abstract T1 median Relative MAE for {spec.dataset_id} best baseline {best.get('model')}")
                sentence += f"; the best baseline is {_escape_tex(best.get('model'))} at {v_b}"
            sentence += "."
            abstract_parts.append(sentence)
        t2 = vals.get(("T2", "vangja_transfer"))
        if t2:
            v_t2, _ = b.fmt(t2.get("median_rel_mae"), 4, f"abstract T2 median Relative MAE for {spec.dataset_id} vangja_transfer")
            t2_nt = vals.get(("T2", "vangja_notransfer"))
            sentence = f"At the longer horizon, the same model attains {v_t2}"
            if t2_nt:
                v_nt2, _ = b.fmt(t2_nt.get("median_rel_mae"), 4, f"abstract T2 median Relative MAE for {spec.dataset_id} vangja_notransfer")
                sentence += f" versus {v_nt2} for TimeSeers-like no-transfer"
            sentence += "."
            abstract_parts.append(sentence)
    abstract_parts.append(
        "The smart-home study is retained only as a development showcase, and the stocks study is retained as an exploratory just-for-fun negative boundary case rather than as confirmation evidence."
    )
    abstract_parts.append(
        "The new benchmark results are reported honestly with their limitations: the core grid uses MAP point forecasts, target NUTS calibration is evaluated on a pre-registered representative panel, and the supplemental audit suite records context arms, sensitivity, multi-start and mechanism analyses on their pre-registered scopes."
    )
    abstract = " ".join(abstract_parts)

    # ---- main results table and prose ----
    table_lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{New benchmark datasets: median Relative MAE vs persistence for the core Vangja arms and best baseline on the planned horizons. Lower is better; values are dataset-level medians over eligible unit$\times$origin cells.}",
        r"\label{tab:next_loop_main}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrrrr}",
        r"\hline",
        r"Dataset & Horizon & Vangja+PP+transfer & TimeSeers-like & Prophet-like & Best baseline & n units \\",
        r"\hline",
    ]
    result_paragraphs: list[str] = []
    for rec in records:
        spec = rec["spec"]
        summary = rec["summary"]
        b = get_builder(rec)
        vals = _model_medians(summary)
        for hkey in summary.get("horizons", []) or []:
            t = vals.get((hkey, "vangja_transfer"))
            nt = vals.get((hkey, "vangja_notransfer"))
            po = vals.get((hkey, "vangja_target_only"))
            best = _best_baseline(summary, hkey)
            if not t:
                continue
            def fmt_or_na(row, text):
                if not row:
                    return "NA"
                return b.fmt(row.get("median_rel_mae"), 4, text)[0]
            t_v = fmt_or_na(t, f"main table {spec.dataset_id} {hkey} vangja_transfer")
            nt_v = fmt_or_na(nt, f"main table {spec.dataset_id} {hkey} vangja_notransfer")
            po_v = fmt_or_na(po, f"main table {spec.dataset_id} {hkey} vangja_target_only")
            best_v = fmt_or_na(best, f"main table {spec.dataset_id} {hkey} best baseline {best.get('model') if best else 'NA'}")
            best_label = _escape_tex(best.get("model")) if best else "NA"
            n_units = int(t.get("n_units", 0) or 0)
            table_lines.append(
                f"{_escape_tex(spec.title)} & {hkey} & {t_v} & {nt_v} & {po_v} & {best_v} ({best_label}) & {n_units} \\\\"
            )
        # narrative paragraph for this dataset
        t1 = vals.get(("T1", "vangja_transfer"))
        if t1:
            t1_nt = vals.get(("T1", "vangja_notransfer"))
            t1_po = vals.get(("T1", "vangja_target_only"))
            best1 = _best_baseline(summary, "T1")
            vt, _ = b.fmt(t1.get("median_rel_mae"), 4, f"results T1 median Relative MAE for {spec.dataset_id} vangja_transfer")
            para = f"For {_escape_tex(spec.title)} ({_escape_tex(spec.dataset_id)}), the headline Vangja + partial pooling + transfer model obtains T1 median Relative MAE {vt}"
            if t1_nt:
                vnt, _ = b.fmt(t1_nt.get("median_rel_mae"), 4, f"results T1 median Relative MAE for {spec.dataset_id} vangja_notransfer")
                para += f", compared with {vnt} for the TimeSeers-like no-transfer arm"
            if t1_po:
                vpo, _ = b.fmt(t1_po.get("median_rel_mae"), 4, f"results T1 median Relative MAE for {spec.dataset_id} vangja_target_only")
                para += f" and {vpo} for the Prophet-like target-only arm"
            if best1:
                vb, _ = b.fmt(best1.get("median_rel_mae"), 4, f"results T1 median Relative MAE for {spec.dataset_id} best baseline {best1.get('model')}")
                para += f"; the best baseline is {_escape_tex(best1.get('model'))} at {vb}"
            para += ". The full core comparison, paired descriptive contrasts, negative-transfer analysis and supplemental audit tables are reported in the dataset appendix."
            result_paragraphs.append(para)
    table_lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    results_block = (
        "\\subsection{New benchmark datasets}\n"
        + "\n\n".join(result_paragraphs)
        + "\n\n"
        + "\n".join(table_lines)
        + "\n\n"
        + "The legacy smart-home development showcase and the stocks negative boundary-case results are retained in Appendix~\\ref{app:legacy_results}; they are not the main confirmation evidence.\n"
    )

    # ---- methodology block ----
    methodology_block = (
        "\\subsection{New multi-dataset benchmark protocol}\\label{subch_new_benchmark}\n"
        "The new benchmark treats each dataset as a pre-registered transfer task: a long context model is fitted with NUTS, its posterior informs the short target model's priors, and target forecasts are compared against TimeSeers-like (partial pooling without transfer), Prophet-like (target-only) and mandatory classical baselines on identical eligible unit$\\times$origin cells. Designs, scaling justifications, pooling regimes, origins and evaluation rules are approved before test evaluation; no cross-validation or test-horizon selection is used. The supplemental audit suite records context-type arms, negative-transfer breakdowns, target NUTS calibration on a pre-registered representative panel, covariance and parametric-transfer comparisons, scaling sensitivity, repeated seeds, MAP multi-start diagnostics, seasonal diagnostics/cap ablation, and a synthetic mechanism probe without refitting the core results.\n"
    )

    # ---- introduction block ----
    intro_block = (
        "\\paragraph{New benchmark evidence.} "
        "The primary empirical evidence in this version of the paper comes from the new multi-dataset benchmark. "
        "The smart-home study is retained as a development showcase, while the stocks study is retained as an exploratory just-for-fun negative boundary case. "
        "The new benchmark protocol, results and limitations are reported in Sections~\\ref{subch_new_benchmark}--\\ref{ch_limitations}, with full dataset-specific analyses in the appendices.\n"
    )

    # ---- limitations block ----
    limitations_block = (
        "\\paragraph{Scope of the new benchmark evidence.} "
        "The core new-benchmark grid uses MAP point forecasts for the three Vangja arms, oracle and context-group controls and mandatory baselines. "
        "Target posterior-predictive calibration (coverage, CRPS, PIT and log score) is evaluated with target NUTS on a pre-registered representative panel, while the remaining cells are explicitly point-only. "
        "Context-type arms, scaling-transform sensitivity and MAP multi-start diagnostics are evaluated on a pre-registered representative panel; parametric-transfer and seasonal-cap-off ablations, repeated-seed MAP checks, covariance summaries, descriptor breakdowns and the synthetic mechanism probe are saved separately in the dataset audit artifacts. "
        "No mean-field ADVI covariance-preservation claim is made, and dependence-aware intervals remain descriptive rather than nominal significance tests.\n"
    )

    # ---- conclusion block ----
    conclusion_parts = [
        "Across the new benchmark evidence, the Vangja + partial pooling + transfer model is evaluated against TimeSeers-like, Prophet-like and classical baselines under the approved pre-registered designs."
    ]
    for rec in records:
        spec = rec["spec"]
        summary = rec["summary"]
        b = get_builder(rec)
        vals = _model_medians(summary)
        t1 = vals.get(("T1", "vangja_transfer"))
        t2 = vals.get(("T2", "vangja_transfer"))
        if t1:
            v, _ = b.fmt(t1.get("median_rel_mae"), 4, f"conclusion T1 median Relative MAE for {spec.dataset_id}")
            conclusion_parts.append(f"For {_escape_tex(spec.dataset_id)}, the T1 median Relative MAE is {v}")
        if t2:
            v2, _ = b.fmt(t2.get("median_rel_mae"), 4, f"conclusion T2 median Relative MAE for {spec.dataset_id}")
            conclusion_parts.append(f"and the T2 median Relative MAE is {v2}")
    conclusion_block = (
        "\\paragraph{New benchmark summary.} "
        + " ".join(conclusion_parts)
        + " Smart home remains a development showcase and stocks a just-for-fun negative boundary case; the dataset appendices provide the complete methodology, audit and limitation record.\n"
    )

    for b in builders.values():
        claims.extend(b.claims)
    payload = {
        "abstract": abstract,
        "intro_block": intro_block,
        "methodology_block": methodology_block,
        "results_block": results_block,
        "limitations_block": limitations_block,
        "conclusion_block": conclusion_block,
        "created_at": utc_now(),
    }
    return payload, claims


def _replace_abstract(text: str, abstract: str) -> str:
    m = re.search(r"(\\begin\{abstract\}\n)(.*?)(\\newline\b.*?\\end\{abstract\})", text, re.DOTALL)
    if m:
        return text[: m.start(2)] + abstract + "\n" + text[m.start(3) :]
    m = re.search(r"(\\begin\{abstract\}\n)(.*?)(\n\\end\{abstract\})", text, re.DOTALL)
    if not m:
        return text
    return text[: m.start(2)] + abstract + text[m.start(3) :]


def _bibliography_pos(text: str) -> int | None:
    positions = [text.find(x) for x in (r"\bibliographystyle", r"\bibliography{", r"\begin{thebibliography}", r"\printbibliography") if text.find(x) >= 0]
    return min(positions) if positions else None


def apply_paper_story(text: str, story: dict[str, str]) -> tuple[str, dict[str, Any]]:
    """Apply story blocks to the main manuscript idempotently."""
    info: dict[str, Any] = {"moved_legacy_results": False}
    # 1. Abstract
    text = _replace_abstract(text, story["abstract"])

    # 2. Introduction block
    text = _insert_marker_after_heading(
        text, r"\\section\{Introduction\}(?:\\label\{[^}]*\})?", "intro", story["intro_block"]
    )

    # 3. Results: replace old Results body and move it to the legacy appendix.
    begin_r, end_r = _marker("results")
    if begin_r in text:
        text = _replace_marker_block(text, "results", story["results_block"])
    else:
        m = re.search(
            r"(\\section\{Results\}\\label\{ch_results\}\n)(.*?)(?=\n\\section\{Limitations\})",
            text,
            re.DOTALL,
        )
        if m:
            old_body = m.group(2).strip()
            new_block = (
                "\\section{Results}\\label{ch_results}\n"
                + begin_r
                + "\n"
                + story["results_block"].rstrip()
                + "\n"
                + end_r
                + "\n"
            )
            text = text[: m.start()] + new_block + text[m.end() :]
            if old_body:
                legacy_heading = "\\section{Legacy case studies: smart-home development and stocks negative boundary case}\\label{app:legacy_results}\n"
                legacy_marker_begin, legacy_marker_end = _marker("legacy-results")
                legacy_block = (
                    legacy_heading
                    + legacy_marker_begin
                    + "\n"
                    + old_body
                    + "\n"
                    + legacy_marker_end
                    + "\n"
                )
                bib = _bibliography_pos(text)
                if bib is None:
                    end_doc = text.rfind(r"\end{document}")
                    bib = end_doc if end_doc >= 0 else len(text)
                # Remove any old legacy marker block if present, then append.
                legacy_pat = re.compile(
                    re.escape(legacy_heading.strip()) + r".*?" + re.escape(legacy_marker_end),
                    re.DOTALL,
                )
                text = legacy_pat.sub("", text)
                bib = _bibliography_pos(text)
                if bib is None:
                    bib = text.rfind(r"\end{document}")
                text = text[:bib].rstrip() + "\n\n" + legacy_block + "\n" + text[bib:]
                info["moved_legacy_results"] = True
    # 4. Methodology block before Results heading.
    begin_m, end_m = _marker("methodology")
    if begin_m in text:
        text = _replace_marker_block(text, "methodology", story["methodology_block"])
    else:
        res_idx = text.find(r"\section{Results}")
        if res_idx >= 0:
            wrapped = f"{begin_m}\n{story['methodology_block'].rstrip()}\n{end_m}\n\n"
            text = text[:res_idx] + wrapped + text[res_idx:]

    # 5. Limitations block after heading.
    text = _insert_marker_after_heading(
        text, r"\\section\{Limitations\}(?:\\label\{[^}]*\})?", "limitations", story["limitations_block"]
    )
    # 6. Conclusion block after heading.
    text = _insert_marker_after_heading(
        text, r"\\section\{Conclusion\}(?:\\label\{[^}]*\})?", "conclusion", story["conclusion_block"]
    )
    return text, info


__all__ = ["build_story_payload", "apply_paper_story"]
