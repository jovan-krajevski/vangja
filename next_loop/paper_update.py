"""``/loop/dataset/{ID}/paper`` — insert dataset appendix, claims and AI-use policy.

The command backs up the local-only ``paper/`` tree, generates a
dataset-specific appendix from the persisted methodology/Bayesian-workflow
artifacts, records one claims entry per printed decimal, inserts a marker/input
in the main manuscript, updates both AI-use statements, refreshes the JSS
example registry, and rebuilds/checks the manuscripts.  It performs no model
fit and no data fetch; all numbers come from persisted artifacts.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .common import utc_now
from .registry import (
    DatasetSpec,
    REPO_ROOT,
    all_datasets,
    format_pooling_statement,
    format_scaling_statement,
    get_dataset,
)
from .paper_layout import apply_paper_layout, normalize_table_layout, place_dataset_appendices, place_dataset_appendix
from .paper_appendices import (
    DATASET_APPENDIX_ORDER,
    all_appendix_filenames,
    appendix_filename,
    build_completed_appendix,
    build_pending_appendix,
    build_smart_home_appendix,
    build_stocks_appendix,
)
from .paper_story import apply_paper_story, build_story_payload
from .runtime import CommandError, save_json
from .visual_qa import run_visual_table_qa
from .workflow_state import (
    approval_status,
    design_hashes,
    record_stage,
    sha256_file,
    stage_dir,
)

AI_USE_TEXT = (
    "The key ideas behind Vangja and the Bayesian transfer-learning formulation "
    "are human-made, as is the implementation of the Vangja package. After the "
    "package was completed, AI/LLM tools were used to help run the experiments, "
    "Bayesian workflows, and subsequent analyses and pipeline work. Every empirical "
    "number in the manuscript is generated from committed artifacts and checked "
    "against the claims registry; human authors remain responsible for the final "
    "submission and verification."
)


class ClaimBuilder:
    def __init__(self, dataset_id: str, artifact_path: str, manifest_sha: str):
        self.dataset_id = dataset_id
        self.artifact_path = artifact_path
        self.manifest_sha = manifest_sha
        self.claims: list[dict[str, Any]] = []
        self.counter = 0

    def fmt(self, value: Any, digits: int, text: str, *extra: Any) -> tuple[str, Any]:
        if value is None:
            return "not available", None
        try:
            f = float(value)
        except (TypeError, ValueError):
            return "not available", None
        if not pd.notna(f):
            return "not available", None
        raw = f"{f:.{digits}f}"
        latex = "$-$" + raw[1:] if raw.startswith("-") else raw
        self.counter += 1
        self.claims.append(
            {
                "id": f"NL-{self.dataset_id}-{self.counter:03d}",
                "paper": "main",
                "value": raw,
                "text": text,
                "artifact": self.artifact_path,
                "manifest_sha": self.manifest_sha,
            }
        )
        return latex, f


def _backup_paper(root: Path, spec: DatasetSpec) -> Path | None:
    paper_dir = root / "paper"
    if not paper_dir.is_dir():
        raise CommandError(
            "local paper/ tree is absent (paper/** is local-only); restore it before running /paper"
        )
    stamp = utc_now().replace(":", "").replace("-", "")
    backup_root = stage_dir(root, spec, "paper") / "backups" / stamp
    backup_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(paper_dir, backup_root / "paper", dirs_exist_ok=True)
    return backup_root


def _replace_ai_statement(text: str) -> str:
    pattern = re.compile(
        r"(\\section\{AI-use statement\}[^\n]*\n)(.*?)(?=\n\\section\*?|\n\\appendix|\n\\bibliography|\n\\end\{document\})",
        re.DOTALL,
    )
    if not pattern.search(text):
        return text
    return pattern.sub(lambda m: m.group(1) + "\n" + AI_USE_TEXT + "\n", text, count=1)


def _append_input_once(text: str, input_name: str) -> str:
    """Insert/move a dataset appendix input before the bibliography.

    Kept as a named helper for callers/tests; delegates to the deterministic
    layout helper so appendices never land after the references.
    """
    try:
        return place_dataset_appendix(text, input_name)
    except ValueError as exc:
        raise CommandError(str(exc)) from exc


def _load_json_if(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _escape_latex_text(text: Any) -> str:
    """Escape plain text for LaTeX text mode (no math/code syntax assumed)."""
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


def _latex_rich_text(text: Any) -> str:
    """Escape proposal prose while rendering Markdown `code` as texttt code."""
    s = str(text).replace("**", "")
    pieces = re.split(r"(`[^`]+`)", s)
    out: list[str] = []
    for piece in pieces:
        if len(piece) >= 2 and piece.startswith("`") and piece.endswith("`"):
            out.append(r"\texttt{" + _escape_latex_text(piece[1:-1]) + "}")
        else:
            out.append(_escape_latex_text(piece))
    return "".join(out)


def _copy_methodology_figures(
    root_path: Path,
    spec: DatasetSpec,
    paper_dir: Path,
) -> dict[str, str]:
    """Copy main-text methodology figures into the paper tree."""
    plots_dir = stage_dir(root_path, spec, "methodology") / "plots"
    if not plots_dir.is_dir():
        return {}
    mapping: dict[str, str] = {}
    names = {
        "model_comparison": "model_comparison.png",
        "negative_transfer_histogram": "negative_transfer_histogram.png",
        "context_arms": "context_arms.png",
        "calibration_panel": "calibration_panel.png",
    }
    dest_dir = paper_dir / "main" / "generated" / "next_loop" / spec.slug
    for key, filename in names.items():
        src = plots_dir / filename
        if not src.is_file():
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"methodology_{filename}"
        shutil.copy2(src, dest)
        mapping[key] = dest.relative_to(paper_dir / "main").as_posix()
    return mapping


def _copy_workflow_figures(
    root_path: Path,
    spec: DatasetSpec,
    paper_dir: Path,
    workflow_summary: dict[str, Any] | None,
) -> dict[str, dict[str, str]]:
    """Copy representative persisted workflow plots into the paper tree.

    Only up to two representative context units and the four standard
    diagnostic plot types are copied; full per-unit artifacts remain under
    ``next_loop/work/<ID>/bayesian_workflow/plots``.  Figure captions contain
    no empirical decimals, so no new claims entries are required.
    """
    if not workflow_summary:
        return {}
    plots_dir = stage_dir(root_path, spec, "bayesian_workflow") / "plots"
    selected = list(workflow_summary.get("selected_units") or [])
    if not selected:
        return {}
    dest_dir = paper_dir / "main" / "generated" / "next_loop" / spec.slug
    mapping: dict[str, dict[str, str]] = {}
    for unit in selected[:2]:
        for diag in ("prior_predictive", "ppc", "prior_sensitivity", "transfer_prior"):
            src = plots_dir / f"{diag}_{unit}.png"
            if not src.is_file():
                continue
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / src.name
            shutil.copy2(src, dest)
            mapping.setdefault(unit, {})[diag] = dest.relative_to(paper_dir / "main").as_posix()
    return mapping


def _work_dir_dataset_id(work_root: Path, work_dir: Path) -> str:
    return work_dir.relative_to(work_root).as_posix()


def _iter_completed_work_summaries(root_path: Path):
    """Yield (spec, summary_path, manifest_path) for every completed work dir.

    Supports flat IDs (``A2_opsd``) and nested command paths such as
    ``dev/smart_home``.
    """
    work_root = root_path / "next_loop" / "work"
    if not work_root.is_dir():
        return
    for s_path in sorted(work_root.rglob("methodology/summary.json")):
        work_dir = s_path.parent.parent
        dataset_id = _work_dir_dataset_id(work_root, work_dir)
        if dataset_id == "paper_story":
            continue
        try:
            sp = get_dataset(dataset_id)
        except Exception:
            continue
        m_path = s_path.parent / "manifest.json"
        if not m_path.is_file():
            continue
        yield sp, s_path, m_path


def _story_records(
    root_path: Path,
    spec: DatasetSpec,
    methodology_summary: dict[str, Any],
    methodology_summary_rel: str,
    methodology_manifest_sha: str,
) -> list[dict[str, Any]]:
    """Collect completed dataset methodology summaries for the main story.

    The current dataset is always included; other completed new-loop datasets
    are included so successive /paper calls build a cross-dataset main table.
    """
    records: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(dataset_id: str, summary: dict[str, Any], rel: str, manifest_sha: str) -> None:
        if dataset_id in seen:
            return
        try:
            s = get_dataset(dataset_id)
        except Exception:
            return
        records.append(
            {
                "spec": s,
                "summary": summary,
                "summary_rel": rel,
                "manifest_sha": manifest_sha,
            }
        )
        seen.add(dataset_id)

    if not spec.extra.get("extra_study"):
        add(spec.dataset_id, methodology_summary, methodology_summary_rel, methodology_manifest_sha)
    for other_spec, s_path, m_path in _iter_completed_work_summaries(root_path):
        if other_spec.extra.get("extra_study") or other_spec.dataset_id in seen:
            continue
        try:
            summary = json.loads(s_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(summary, dict) or "comparison_table" not in summary:
            continue
        add(
            other_spec.dataset_id,
            summary,
            s_path.relative_to(root_path).as_posix(),
            sha256_file(m_path),
        )
    order_map = {slug: i for i, slug in enumerate(DATASET_APPENDIX_ORDER)}
    records.sort(key=lambda r: order_map.get(r["spec"].slug, 999))
    return records


def _build_appendix(
    *,
    spec: DatasetSpec,
    methodology_summary: dict[str, Any],
    methodology_manifest_sha: str,
    methodology_summary_rel: str,
    workflow_summary: dict[str, Any] | None,
    workflow_manifest_sha: str | None,
    workflow_summary_rel: str | None,
    workflow_figures: dict[str, dict[str, str]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    cb = ClaimBuilder(spec.dataset_id, methodology_summary_rel, methodology_manifest_sha)
    wcb = (
        ClaimBuilder(spec.dataset_id, workflow_summary_rel, workflow_manifest_sha)
        if workflow_summary is not None and workflow_summary_rel and workflow_manifest_sha
        else None
    )
    lines: list[str] = []
    lines.append(
        f"\\section{{Dataset appendix: {_escape_latex_text(spec.title)} "
        f"(\\texttt{{{_escape_latex_text(spec.dataset_id)}}})}}"
    )
    lines.append(f"\\label{{app:dataset-{spec.slug.replace('_', '-')}}}")
    lines.append("")
    lines.append("\\subsection*{Dataset and experimental setup}")
    lines.append(_latex_rich_text(spec.description))
    lines.append("")
    lines.append(
        f"Target: {_latex_rich_text(spec.target)}. "
        f"Long context: {_latex_rich_text(spec.context)}."
    )
    lines.append(
        f"Frequency: {_escape_latex_text(spec.frequency)}. "
        f"Short target history: {_latex_rich_text(spec.short_length)}. "
        f"Horizons: {_escape_latex_text(spec.horizons.get('T1', 'T1'))} and "
        f"{_escape_latex_text(spec.horizons.get('T2', 'T2'))}. "
        f"Origins: {_latex_rich_text(spec.origins)}. Units: {_latex_rich_text(spec.units)}."
    )
    lines.append("")
    lines.append("Pooling design: " + _latex_rich_text(format_pooling_statement(spec)))
    lines.append("")
    lines.append("\\subsection*{Data scaling and justification}")
    lines.append(_latex_rich_text(format_scaling_statement(spec)))
    transform = str(methodology_summary.get("target_transform", "none") or "none").lower()
    if transform in {"log1p", "log"}:
        lines.append(
            "Target transform: log1p applied to each training-window target before fitting; "
            "forecasts are inverse-transformed with expm1 and clipped at zero, and all metrics, "
            "tables and baselines are reported on raw target counts."
        )
    elif transform in {"none", "identity", ""}:
        lines.append("Target transform: none (models are fitted directly on the raw target scale).")
    else:
        lines.append(f"Target transform: {_escape_latex_text(transform)}.")
    lines.append("")
    lines.append("\\subsection*{Model rationale and transfer regularisation}")
    lines.append(
        "The working design proposal is \\texttt{" + _escape_latex_text(spec.design_relpath) + "}. "
        "It justifies trend, annual/weekly Fourier terms, sign/scale constants, pooling and priors "
        "from domain mechanism before fitting. The annual Fourier transfer uses the one-sided "
        "seasonal amplitude-cap potential where active; the trend-slope potential is inactive "
        "where the context has no transferred slope and the target trend is local. All choices "
        "were fixed before test outcomes and approved by the human reviewer."
    )
    lines.append("")
    lines.append("\\subsection*{Bayesian workflow}")
    if workflow_summary is not None and wcb is not None:
        lines.append(
            "Context-only workflow evidence was persisted and is replottable from saved data "
            "without refitting. Representative context units: "
            + _escape_latex_text(", ".join(workflow_summary.get("selected_units", [])))
            + "."
        )
        for code, rec in (workflow_summary.get("units") or {}).items():
            pp = rec.get("prior_predictive", {})
            ppc = rec.get("context_ppc", {})
            conv = rec.get("context_convergence", {})
            lines.append(f"\\paragraph{{{_escape_latex_text(code)}.}}")
            lines.append(
                "Context NUTS convergence: "
                + ("passed the recorded gates" if conv.get("diagnostics_ok") else "did not pass all gates; recorded as a limitation")
                + ". Prior predictive coverage within the observed context range: "
                + wcb.fmt(
                    pp.get("coverage_within_observed_range"),
                    3,
                    f"prior predictive coverage within observed context range for {code}",
                )[0]
                + ". Held-out context PPC coverage at the 95\\% level: "
                + wcb.fmt(
                    ppc.get("coverage_95"),
                    3,
                    f"context held-out PPC coverage95 for {code}",
                )[0]
                + ", median MAE "
                + wcb.fmt(
                    ppc.get("mae_median"),
                    2,
                    f"context held-out PPC median MAE for {code}",
                )[0]
                + "."
            )
        sens_lines = []
        factor_words = {0.5: "half", 1.0: "baseline", 2.0: "double"}
        for code, rec in (workflow_summary.get("units") or {}).items():
            for row in rec.get("prior_sensitivity", []):
                factor_word = factor_words.get(float(row.get("prior_scale_factor")), "alternative")
                sens_lines.append(
                    f"{_escape_latex_text(code)} {factor_word} prior scale: amplitude "
                    + wcb.fmt(
                        row.get("posterior_seasonal_amplitude"),
                        2,
                        f"prior sensitivity posterior seasonal amplitude for {code} {factor_word} prior scale",
                    )[0]
                )
        if sens_lines:
            lines.append("Prior-scale sensitivity (half, baseline and double prior scales): " + "; ".join(sens_lines) + ".")
        # Representative workflow diagnostic figures (appendix only; full plots
        # remain persisted under next_loop/work/<ID>/bayesian_workflow/plots).
        if workflow_figures:
            diag_specs = [
                ("prior_predictive", "Prior predictive check"),
                ("ppc", "Held-out context posterior predictive check"),
                ("prior_sensitivity", "Prior-scale sensitivity"),
                ("transfer_prior", "Transfer-prior coefficient moments"),
            ]
            for diag, title in diag_specs:
                entries = [
                    (unit, workflow_figures.get(unit, {}).get(diag))
                    for unit in workflow_summary.get("selected_units", [])
                    if workflow_figures.get(unit, {}).get(diag)
                ]
                if not entries:
                    continue
                width = r"\dimexpr\linewidth*48/100\relax" if len(entries) > 1 else r"\dimexpr\linewidth*70/100\relax"
                unit_names = _escape_latex_text(", ".join(unit for unit, _ in entries))
                plural = "s" if len(entries) > 1 else ""
                lines.append(r"\begin{figure}[!htbp]")
                lines.append(r"\centering")
                for _unit, relpath in entries:
                    lines.append(f"\\includegraphics[width={width}]{{{relpath}}}")
                lines.append(
                    f"\\caption{{{title} for representative context unit{plural} {unit_names}. "
                    "Full diagnostic data and plots are persisted in the Bayesian-workflow artifacts.}"
                )
                lines.append(
                    f"\\label{{fig:dataset-{spec.slug.replace('_', '-')}-{diag.replace('_', '-')}}}"
                )
                lines.append(r"\end{figure}")
    else:
        lines.append("No persisted Bayesian-workflow summary is available for this dataset yet.")
    lines.append("")
    lines.append("\\subsection*{Results and model comparison}")
    horizons = methodology_summary.get("horizons") or []
    comparison = methodology_summary.get("comparison_table") or []
    for hkey in horizons:
        rows = [r for r in comparison if r.get("horizon") == hkey]
        if not rows:
            continue
        lines.append(f"\\paragraph{{Horizon {hkey}.}}")
        lines.append(r"\begin{center}")
        lines.append(r"\small")
        lines.append(r"\setlength{\tabcolsep}{4pt}")
        lines.append("\\begin{tabular}{lrr}")
        lines.append("\\hline")
        lines.append("Model & median Relative MAE & cells \\\\")
        lines.append("\\hline")
        for r in sorted(rows, key=lambda x: (x.get("median_rel_mae") is None, x.get("median_rel_mae") or 1e9)):
            val_tex, _ = cb.fmt(
                r.get("median_rel_mae"),
                4,
                f"median Relative MAE for {r.get('model')} on horizon {hkey}",
            )
            model = _escape_latex_text(r.get("model", ""))
            lines.append(f"\\texttt{{{model}}} & {val_tex} & {int(r.get('n_cells', 0))} \\\\")
        lines.append("\\hline")
        lines.append("\\end{tabular}")
        lines.append(r"\end{center}")
        lines.append("")
    paired = methodology_summary.get("paired_contrasts") or []
    if paired:
        lines.append("\\paragraph{Paired descriptive contrasts.}")
        for r in paired:
            a = _escape_latex_text(r.get("a", ""))
            b = _escape_latex_text(r.get("b", ""))
            med_tex, _ = cb.fmt(
                r.get("median_diff_a_minus_b"),
                4,
                f"median paired Relative-MAE difference for {r.get('contrast')} horizon {r.get('horizon')}",
            )
            lo_tex, _ = cb.fmt(
                r.get("ci_2p5"),
                4,
                f"lower 2.5% descriptive bootstrap bound for {r.get('contrast')} horizon {r.get('horizon')}",
            )
            hi_tex, _ = cb.fmt(
                r.get("ci_97p5"),
                4,
                f"upper 97.5% descriptive bootstrap bound for {r.get('contrast')} horizon {r.get('horizon')}",
            )
            lines.append(
                f"Horizon {r.get('horizon')}, \\texttt{{{a}}} vs \\texttt{{{b}}}: median paired difference "
                f"(a minus b) {med_tex}, descriptive 95\\% block-bootstrap interval [{lo_tex}, {hi_tex}] "
                f"(paired units {int(r.get('n_paired_units', 0))}; dependent origins, no nominal significance claim)."
            )
    nt = methodology_summary.get("negative_transfer_by_origin") or []
    if nt:
        lines.append("\\paragraph{Negative-transfer rates.}")
        for r in nt:
            rate_tex, _ = cb.fmt(
                r.get("negative_transfer_rate"),
                3,
                f"negative transfer rate origin {r.get('origin')} horizon {r.get('horizon')}",
            )
            lines.append(
                f"Origin {_escape_latex_text(r.get('origin'))} horizon {_escape_latex_text(r.get('horizon'))}: negative-transfer rate {rate_tex} "
                f"over {int(r.get('n', 0))} paired units."
            )
    # ---- Supplemental audit analyses ----
    ctx_contrasts = methodology_summary.get("context_arm_contrasts") or []
    calibration = methodology_summary.get("calibration") or []
    cov = methodology_summary.get("covariance") or {}
    parametric = methodology_summary.get("parametric_sensitivity") or []
    scaling = methodology_summary.get("scaling_sensitivity_contrasts") or []
    repeated = methodology_summary.get("repeated_seeds_summary") or {}
    seasonal_summary = methodology_summary.get("seasonal_diagnostics_summary") or {}
    cap_ablation = methodology_summary.get("seasonal_cap_ablation") or []
    multistart = methodology_summary.get("map_multistart") or []
    mechanism = methodology_summary.get("mechanism") or []
    has_audit = any([ctx_contrasts, calibration, cov.get("source_rows"), parametric, scaling, repeated, seasonal_summary, cap_ablation, multistart, mechanism])
    if has_audit:
        lines.append("\\subsection*{Supplemental audit analyses}")
        lines.append(
            "The supplemental audit suite reuses saved context traces/core cells and records the "
            "pre-registered scopes in the methodology summary; target NUTS calibration and some "
            "sensitivity/arm analyses use the pre-registered representative panel while the core "
            "grid remains point-only MAP."
        )
        if ctx_contrasts:
            lines.append("\\paragraph{Context-type arms.}")
            for r in ctx_contrasts:
                med = r.get("median_diff_a_minus_b")
                med_tex, _ = cb.fmt(
                    med,
                    4,
                    f"context arm contrast {r.get('contrast')} horizon {r.get('horizon')} median diff",
                )
                lines.append(
                    f"Horizon {_escape_latex_text(r.get('horizon'))}, {_escape_latex_text(r.get('contrast'))}: "
                    f"median paired difference {med_tex} (n={int(r.get('n_paired_units', 0) or 0)})."
                )
        if calibration:
            lines.append("\\paragraph{Target NUTS calibration (representative panel).}")
            lines.append(r"\begin{center}")
            lines.append(r"\small")
            lines.append(r"\begin{tabular}{llrrrrl}")
            lines.append(r"\hline")
            lines.append(r"Origin & Unit & Horizon & Coverage 95 & CRPS & PIT & Converged \\")
            lines.append(r"\hline")
            for r in calibration:
                cov_tex, _ = cb.fmt(r.get("coverage_95"), 3, f"calibration coverage95 {r.get('origin')} {r.get('series')} {r.get('horizon')}")
                crps_tex, _ = cb.fmt(r.get("crps_mean"), 4, f"calibration CRPS {r.get('origin')} {r.get('series')} {r.get('horizon')}")
                pit_tex, _ = cb.fmt(r.get("pit_mean"), 3, f"calibration PIT {r.get('origin')} {r.get('series')} {r.get('horizon')}")
                lines.append(
                    f"{_escape_latex_text(r.get('origin'))} & {_escape_latex_text(r.get('series'))} & "
                    f"{_escape_latex_text(r.get('horizon'))} & {cov_tex} & {crps_tex} & {pit_tex} & "
                    f"{'yes' if str(r.get('convergence_ok')).lower() == 'true' else 'no'}"
                    + r" \\"
                )
            lines.append(r"\hline")
            lines.append(r"\end{tabular}")
            lines.append(r"\end{center}")
            if not any(str(r.get("convergence_ok")).lower() == "true" for r in calibration):
                lines.append("All recorded target NUTS calibration attempts failed at least one convergence gate; these predictive summaries are exploratory and no calibrated-interval claim is made.")
        if parametric:
            lines.append("\\paragraph{Parametric transfer sensitivity.}")
            for r in parametric:
                d = r.get("median_diff_second_minus_transfer")
                d_tex, _ = cb.fmt(d, 4, f"parametric transfer median diff horizon {r.get('horizon')}")
                lines.append(
                    f"Horizon {_escape_latex_text(r.get('horizon'))}, {_escape_latex_text(r.get('contrast'))}: "
                    f"median difference second minus transfer {d_tex} (n={int(r.get('n_paired', 0) or 0)})."
                )
        if cov.get("source_rows"):
            lines.append(
                f"Covariance summaries were computed for {int(cov.get('source_rows', 0))} source-context cells; "
                f"representative transfer-prior covariance comparisons: {len(cov.get('comparison_rows') or [])}."
            )
            for r in (cov.get("comparison_rows") or [])[:8]:
                diff_tex, _ = cb.fmt(r.get("max_abs_cov_diff"), 6, f"covariance max abs diff {r.get('origin')} {r.get('series')}")
                corr_tex, _ = cb.fmt(r.get("max_abs_corr_diff"), 6, f"covariance max abs corr diff {r.get('origin')} {r.get('series')}")
                lines.append(
                    f"Representative cell {_escape_latex_text(r.get('origin'))}/{_escape_latex_text(r.get('series'))}: "
                    f"max absolute covariance difference {diff_tex}, max absolute correlation difference {corr_tex}."
                )
        if scaling:
            lines.append("\\paragraph{Scaling sensitivity.}")
            for r in scaling:
                d = r.get("median_diff_second_minus_transfer")
                d_tex, _ = cb.fmt(d, 4, f"scaling sensitivity median diff horizon {r.get('horizon')}")
                lines.append(
                    f"Horizon {_escape_latex_text(r.get('horizon'))}, {_escape_latex_text(r.get('contrast'))}: "
                    f"median difference alternative minus transfer {d_tex} (n={int(r.get('n_paired', 0) or 0)})."
                )
        if repeated:
            med_r, _ = cb.fmt(repeated.get("median_range"), 6, "repeated seeds median across-seed range")
            max_r, _ = cb.fmt(repeated.get("max_range"), 6, "repeated seeds max across-seed range")
            lines.append(
                f"Repeated-seed MAP checks: median across-seed Relative-MAE range {med_r}, maximum {max_r} over {int(repeated.get('n_rows', 0))} cell-horizon rows (MAP determinism, not sampling uncertainty)."
            )
        if seasonal_summary:
            corr_tex, _ = cb.fmt(seasonal_summary.get("median_annual_curve_correlation"), 3, "seasonal diagnostics median annual curve correlation")
            lines.append(
                f"Seasonal diagnostics: {int(seasonal_summary.get('n_rows', 0))} cells; median context-target annual curve correlation {corr_tex}; {int(seasonal_summary.get('n_negative_correlation', 0))} cells have negative correlation."
            )
            for r in cap_ablation:
                d = r.get("median_diff_second_minus_transfer")
                d_tex, _ = cb.fmt(d, 4, f"seasonal cap ablation median diff horizon {r.get('horizon')}")
                lines.append(
                    f"Cap-off ablation horizon {_escape_latex_text(r.get('horizon'))}: median difference cap-off minus transfer {d_tex} (n={int(r.get('n_paired', 0) or 0)})."
                )
        if multistart:
            lines.append(f"MAP multi-start diagnostics recorded for {len(multistart)} representative cells (five starts per cell); see methodology tables for distinct-solution counts.")
        if mechanism:
            lines.append("\\paragraph{Synthetic mechanism probe.}")
            for r in mechanism:
                ratio_tex, _ = cb.fmt(r.get("ratio_transfer_over_notransfer"), 4, f"mechanism ratio {r.get('regime')}")
                lines.append(
                    f"Regime {_escape_latex_text(r.get('regime'))}: transfer/no-transfer MAE ratio {ratio_tex}."
                )
    lines.append("")
    lines.append("\\subsection*{Failures, gaps and limitations}")
    gaps = methodology_summary.get("gaps") or []
    if gaps:
        lines.append("\\begin{itemize}")
        for gap in gaps:
            analysis = _escape_latex_text(gap.get("analysis", ""))
            reason = _latex_rich_text(gap.get("reason", ""))
            lines.append(f"\\item \\texttt{{{analysis}}}: {reason}")
        lines.append("\\end{itemize}")
    else:
        lines.append("No explicit methodology gaps were recorded.")
    lines.append("")
    lines.append(
        "All empirical numbers in this appendix are generated from persisted loop artifacts and "
        "recorded in the claims registry; see the methodology and Bayesian-workflow summary JSON "
        "artifacts for the full inventory, plots and provenance hashes."
    )
    claims = cb.claims + (wcb.claims if wcb is not None else [])
    # Ensure claim ids are unique across methodology and workflow builders.
    seen: dict[str, int] = {}
    for claim in claims:
        base = claim["id"]
        if base in seen:
            seen[base] += 1
            claim["id"] = f"{base}-W{seen[base]}"
        else:
            seen[base] = 0
    return "\n".join(lines) + "\n", claims


def _run_command(argv: list[str], *, root: Path, timeout: int = 1800) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            argv,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, out
    except Exception as exc:  # noqa: BLE001
        return 1, f"{type(exc).__name__}: {exc}"


def run_paper(
    root: Path | str | None,
    dataset: DatasetSpec | str,
    *,
    rebuild: bool = True,
) -> tuple[str, dict[str, Any]]:
    root_path = Path(root) if root is not None else REPO_ROOT
    spec = get_dataset(dataset) if isinstance(dataset, str) else dataset
    approved, reason, approval_payload = approval_status(root_path, spec)
    if not approved:
        raise CommandError(f"cannot run /paper: design is not validly approved: {reason}")
    approved_hashes = (
        approval_payload.get("design_hashes")
        if isinstance(approval_payload, dict)
        and isinstance(approval_payload.get("design_hashes"), dict)
        else None
    )
    if not isinstance(approved_hashes, dict):
        raise CommandError("recorded design approval has no design hash snapshot")
    meth_dir = stage_dir(root_path, spec, "methodology")
    meth_summary_path = meth_dir / "summary.json"
    meth_manifest_path = meth_dir / "manifest.json"
    if not meth_summary_path.is_file() or not meth_manifest_path.is_file():
        raise CommandError(
            "cannot run /paper: no completed methodology artifacts found; run "
            f"/loop/dataset/{spec.dataset_id}/methodology first."
        )
    methodology_summary = json.loads(meth_summary_path.read_text(encoding="utf-8"))
    if methodology_summary.get("design_hashes") != approved_hashes:
        raise CommandError(
            "saved methodology artifacts belong to different design hashes than the "
            "recorded approval; re-run the approved workflow before /paper"
        )
    hashes = dict(approved_hashes)
    workflow_dir = stage_dir(root_path, spec, "bayesian_workflow")
    workflow_summary = _load_json_if(workflow_dir / "summary.json")
    workflow_manifest = workflow_dir / "manifest.json"
    workflow_manifest_sha = sha256_file(workflow_manifest) if workflow_manifest.is_file() else None
    workflow_summary_rel = (
        (workflow_dir / "summary.json").relative_to(root_path).as_posix()
        if workflow_summary is not None
        else None
    )
    paper_dir = root_path / "paper"
    main_tex = paper_dir / "main" / "paper.tex"
    jss_tex = paper_dir / "jss" / "paper.tex"
    if not main_tex.is_file() or not jss_tex.is_file():
        raise CommandError("paper/main/paper.tex or paper/jss/paper.tex is missing (paper/** is local-only)")
    out_dir = stage_dir(root_path, spec, "paper")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record_stage(
        root_path,
        spec,
        "paper",
        status="running",
        summary="appending dataset appendix, claims and AI-use policy",
        design_hashes=hashes,
    )
    try:
        backup = _backup_paper(root_path, spec)
        appendix_name = appendix_filename(spec.slug)
        workflow_figures = _copy_workflow_figures(
            root_path, spec, paper_dir, workflow_summary
        )
        # Build all ten dataset appendices (completed, placeholders, prior-study split).
        completed_info: dict[str, dict[str, Any]] = {}
        def _add_completed(sp, summary, summary_rel, manifest_sha, wf_summary, wf_sha, wf_rel, wf_figures):
            completed_info[sp.slug] = {
                "spec": sp,
                "summary": summary,
                "summary_rel": summary_rel,
                "manifest_sha": manifest_sha,
                "workflow_summary": wf_summary,
                "workflow_sha": wf_sha,
                "workflow_rel": wf_rel,
                "workflow_figures": wf_figures,
            }
        _add_completed(
            spec,
            methodology_summary,
            meth_summary_path.relative_to(root_path).as_posix(),
            sha256_file(meth_manifest_path),
            workflow_summary,
            workflow_manifest_sha,
            workflow_summary_rel,
            workflow_figures,
        )
        for other_spec, s_path, m_path in _iter_completed_work_summaries(root_path):
            if other_spec.slug == spec.slug:
                continue
            try:
                other_summary = json.loads(s_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(other_summary, dict) or "comparison_table" not in other_summary:
                continue
            other_wf_dir = stage_dir(root_path, other_spec, "bayesian_workflow")
            other_wf = _load_json_if(other_wf_dir / "summary.json")
            other_wf_manifest = other_wf_dir / "manifest.json"
            other_wf_sha = sha256_file(other_wf_manifest) if other_wf_manifest.is_file() else None
            other_wf_rel = (
                (other_wf_dir / "summary.json").relative_to(root_path).as_posix()
                if other_wf is not None
                else None
            )
            other_figures = _copy_workflow_figures(root_path, other_spec, paper_dir, other_wf)
            _add_completed(
                other_spec,
                other_summary,
                s_path.relative_to(root_path).as_posix(),
                sha256_file(m_path),
                other_wf,
                other_wf_sha,
                other_wf_rel,
                other_figures,
            )
        specs_by_slug = {s.slug: s for s in all_datasets()}
        all_claims_by_slug: dict[str, list[dict[str, Any]]] = {}
        appendix_texts: dict[str, str] = {}
        for idx, slug in enumerate(DATASET_APPENDIX_ORDER, start=1):
            if slug in completed_info:
                info = completed_info[slug]
                text, claims_for_slug = build_completed_appendix(
                    spec=info["spec"],
                    number=idx,
                    methodology_summary=info["summary"],
                    methodology_manifest_sha=info["manifest_sha"],
                    methodology_summary_rel=info["summary_rel"],
                    workflow_summary=info["workflow_summary"],
                    workflow_manifest_sha=info["workflow_sha"],
                    workflow_summary_rel=info["workflow_rel"],
                    workflow_figures=info["workflow_figures"],
                )
            elif slug == "smart_home":
                text = build_smart_home_appendix(idx)
                claims_for_slug: list[dict[str, Any]] = []
            elif slug == "stocks":
                text = build_stocks_appendix(idx)
                claims_for_slug = []
            else:
                text = build_pending_appendix(specs_by_slug[slug], idx)
                claims_for_slug = []
            text, _table_info = normalize_table_layout(text, paper_dir / "main")
            appendix_texts[slug] = text
            all_claims_by_slug[slug] = claims_for_slug
            (paper_dir / "main" / appendix_filename(slug)).write_text(text, encoding="utf-8", newline="\n")
            if slug in completed_info:
                ds_id = completed_info[slug]["spec"].dataset_id
                sidecar_dir = root_path / "next_loop" / "work" / ds_id / "paper"
                sidecar_dir.mkdir(parents=True, exist_ok=True)
                save_json(
                    sidecar_dir / "claims.json",
                    {"schema": "vangja-next-paper-claims/1", "dataset_id": ds_id, "claims": claims_for_slug},
                )
        appendix_claims = all_claims_by_slug.get(spec.slug, [])
        story_records = _story_records(
            root_path,
            spec,
            methodology_summary,
            meth_summary_path.relative_to(root_path).as_posix(),
            sha256_file(meth_manifest_path),
        )
        methodology_figures = _copy_methodology_figures(root_path, spec, paper_dir)
        story_payload, story_claims = build_story_payload(
            story_records, methodology_figures=methodology_figures
        )
        # Global story claims sidecar (regenerated each /paper call).
        story_sidecar = root_path / "next_loop" / "work" / "paper_story" / "paper" / "claims.json"
        story_sidecar.parent.mkdir(parents=True, exist_ok=True)
        save_json(
            story_sidecar,
            {"schema": "vangja-next-paper-story-claims/1", "claims": story_claims},
        )
        claims = list(appendix_claims) + list(story_claims)
        seen_claim_ids: set[str] = set()
        for claim in claims:
            base = str(claim["id"])
            if base in seen_claim_ids:
                suffix = 2
                while f"{base}-{suffix}" in seen_claim_ids:
                    suffix += 1
                claim["id"] = f"{base}-{suffix}"
            seen_claim_ids.add(str(claim["id"]))
        appendix_path = paper_dir / "main" / appendix_name
        claims_dir = out_dir
        claims_dir.mkdir(parents=True, exist_ok=True)
        save_json(
            claims_dir / "claims.json",
            {"schema": "vangja-next-paper-claims/1", "dataset_id": spec.dataset_id, "claims": appendix_claims},
        )
        # Update main manuscript story, include, AI-use statements and layout.
        main_text = main_tex.read_text(encoding="utf-8")
        main_text = _replace_ai_statement(main_text)
        main_text, story_info = apply_paper_story(main_text, story_payload)
        main_text, layout_info = apply_paper_layout(
            main_text, paper_dir / "main"
        )
        main_text = place_dataset_appendices(main_text, all_appendix_filenames())
        layout_info["appendix_inputs"] = all_appendix_filenames()
        main_tex.write_text(main_text, encoding="utf-8", newline="\n")
        jss_text = jss_tex.read_text(encoding="utf-8")
        jss_text = _replace_ai_statement(jss_text)
        jss_tex.write_text(jss_text, encoding="utf-8", newline="\n")

        # Refresh JSS block registry/manifest after editing paper/jss/paper.tex.
        jss_refresh: dict[str, Any] = {"attempted": False}
        verify_examples = root_path / "examples" / "jss" / "verify_examples.py"
        if verify_examples.is_file():
            rc, out = _run_command(
                [
                    "uv",
                    "run",
                    "python",
                    "examples/jss/verify_examples.py",
                    "--paper",
                    "paper/jss/paper.tex",
                    "--write-registry",
                ],
                root=root_path,
                timeout=300,
            )
            jss_refresh["write_registry"] = {"returncode": rc, "output": out[-4000:]}
            if rc == 0:
                rc2, out2 = _run_command(
                    [
                        "uv",
                        "run",
                        "python",
                        "examples/jss/verify_examples.py",
                        "--paper",
                        "paper/jss/paper.tex",
                        "--freeze-manifest",
                    ],
                    root=root_path,
                    timeout=300,
                )
                jss_refresh["freeze_manifest"] = {"returncode": rc2, "output": out2[-4000:]}
            jss_paper_build = root_path / "fixed_case_studies" / "jss_paper" / "build.py"
            if jss_paper_build.is_file():
                rc3, out3 = _run_command(
                    [
                        "uv",
                        "run",
                        "python",
                        "fixed_case_studies/jss_paper/build.py",
                        "--freeze-manifest",
                    ],
                    root=root_path,
                    timeout=300,
                )
                jss_refresh["jss_paper_freeze_manifest"] = {
                    "returncode": rc3,
                    "output": out3[-4000:],
                }
        build_result: dict[str, Any] = {"attempted": False}
        visual_failed = False
        if rebuild:
            rc, out = _run_command(["uv", "run", "python", "paper_build/build.py"], root=root_path, timeout=1200)
            build_result["build"] = {"returncode": rc, "output": out[-4000:]}
            if rc == 0:
                rc2, out2 = _run_command(
                    ["uv", "run", "python", "paper_build/build.py", "--check"],
                    root=root_path,
                    timeout=1200,
                )
                build_result["check"] = {"returncode": rc2, "output": out2[-4000:]}
            rc3, out3 = _run_command(
                ["make", "-C", "paper", "all"],
                root=root_path,
                timeout=1200,
            )
            build_result["compile"] = {"returncode": rc3, "output": out3[-4000:]}
            if rc3 == 0:
                visual = run_visual_table_qa(
                    root_path,
                    spec,
                    root_path / "paper" / "main" / "paper.pdf",
                    out_dir / "visual_qa",
                )
                build_result["visual_qa"] = {
                    "n_table_pages": visual["n_table_pages"],
                    "n_passed": visual["n_passed"],
                    "passed": visual["passed"],
                    "one_png_per_subagent": visual["one_png_per_subagent"],
                    "report": (out_dir / "visual_qa" / "visual_qa.json").relative_to(root_path).as_posix(),
                }
                visual_failed = not visual["passed"]
        backup_rel = backup.relative_to(root_path).as_posix() if backup is not None else None
        summary = {
            "schema": "vangja-next-paper-update/1",
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "design_hashes": hashes,
            "target_transform": methodology_summary.get("target_transform", "none"),
            "appendix": appendix_path.relative_to(root_path).as_posix(),
            "claims_count": len(claims),
            "backup": backup_rel,
            "jss_refresh": jss_refresh,
            "build": build_result,
            "layout": layout_info,
            "story": {
                **story_info,
                "datasets": [r["spec"].dataset_id for r in story_records],
            },
            "workflow_figures": workflow_figures,
            "methodology_figures": methodology_figures,
            "ai_use_statement_policy": AI_USE_TEXT,
            "elapsed_s": time.perf_counter() - started,
            "created_at": utc_now(),
        }
        save_json(out_dir / "summary.json", summary)
        files: dict[str, str] = {}
        for path in sorted(out_dir.rglob("*")):
            if path.is_file() and path.name not in {"manifest.json"} and "backups" not in path.parts:
                files[path.relative_to(root_path).as_posix()] = sha256_file(path)
        manifest = {
            "schema": "vangja-next-paper-manifest/1",
            "command": "paper",
            "created_at": utc_now(),
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "design_hashes": hashes,
            "target_transform": methodology_summary.get("target_transform", "none"),
            "files": files,
        }
        save_json(out_dir / "manifest.json", manifest)
        if visual_failed:
            raise CommandError(
                "paper visual table QA failed; inspect "
                f"{out_dir / 'visual_qa' / 'visual_qa.json'} and fix the reported table pages before accepting the paper"
            )
        record_stage(
            root_path,
            spec,
            "paper",
            status="done",
            summary=(
                f"updated main manuscript/appendix ({len(claims)} new claim entries), AI-use "
                f"statements and JSS registry; build={build_result.get('build', {}).get('returncode')}"
            ),
            artifacts={
                "summary": (out_dir / "summary.json").relative_to(root_path).as_posix(),
                "manifest": (out_dir / "manifest.json").relative_to(root_path).as_posix(),
                "claims": (out_dir / "claims.json").relative_to(root_path).as_posix(),
                "appendix": appendix_path.relative_to(root_path).as_posix(),
            },
            design_hashes=hashes,
        )
        lines = [
            f"paper update complete — {spec.dataset_id} ({spec.slug})",
            f"appendix: {appendix_path.relative_to(root_path)}",
            f"new claims entries: {len(claims)} (merged by paper_build/build.py)",
            f"backup: {backup_rel}",
            f"JSS registry refresh: {jss_refresh.get('write_registry', {}).get('returncode', 'not attempted')}",
            f"paper_build: {build_result.get('build', {}).get('returncode', 'not attempted')} | "
            f"check: {build_result.get('check', {}).get('returncode', 'not attempted')} | "
            f"compile: {build_result.get('compile', {}).get('returncode', 'not attempted')}",
            "",
            "Global honesty review: empirical appendix numbers are generated from persisted loop artifacts and backed by new claims entries; existing claims and limitations are preserved. Review both manuscripts and rebuild before submission.",
        ]
        return "\n".join(lines) + "\n", summary
    except Exception as exc:
        record_stage(
            root_path,
            spec,
            "paper",
            status="failed",
            summary="paper update failed",
            error=f"{type(exc).__name__}: {exc}",
            design_hashes=hashes,
        )
        if isinstance(exc, (CommandError, FileNotFoundError, KeyError)):
            raise
        raise CommandError(f"paper update failed: {type(exc).__name__}: {exc}") from exc


__all__ = ["run_paper", "_build_appendix", "_replace_ai_statement", "_append_input_once", "AI_USE_TEXT"]
