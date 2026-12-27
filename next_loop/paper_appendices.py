"""Unified dataset appendices for the new-loop manuscript.

Every one of the ten datasets gets the same top-level appendix structure:
setup, scaling, model rationale/regularisation, Bayesian workflow and prior
selection, results/model comparison, paired/negative/descriptor analyses,
supplemental audit analyses, and failures/availability/limitations/provenance.
Completed new-loop datasets are built from persisted artifacts; the seven
not-yet-evaluated benchmark datasets are explicit placeholders; smart home and
stocks are split into two separate prior-study appendices.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .registry import all_datasets, get_dataset

DATASET_APPENDIX_ORDER = [
    "opsd_load",
    "melbourne_pedestrian",
    "epa_ozone",
    "eurostat_mortality",
    "monash_solar",
    "buildingsbench",
    "bike_share",
    "camels_streamflow",
    "smart_home",
    "stocks",
]


def appendix_filename(slug: str) -> str:
    return f"dataset_appendix_{slug}.tex"


def all_appendix_filenames() -> list[str]:
    return [appendix_filename(slug) for slug in DATASET_APPENDIX_ORDER]


MODEL_DISPLAY_NAMES = {
    "vangja_transfer": "Vangja: transfer + hierarchical",
    "vangja_transfer_only": "Vangja: transfer only",
    "vangja_notransfer": "Hierarchical Vangja (no transfer)",
    "vangja_target_only": "Target-only Vangja (no transfer)",
    "vangja_oracle": "Full-history reference",
    "vangja_transfer_parametric": "Transfer + hierarchical (marginal priors)",
    "vangja_transfer_cap_off": "Transfer + hierarchical (no seasonal cap)",
    "vangja_transfer_trend_off": "Transfer + hierarchical (no trend penalty)",
    "scaling_minmax": "Min-max scaling sensitivity",
    "context_X": "Primary context",
    "context_P": "Peer context",
    "context_A": "Aggregate context",
    "context_N": "Phase-shifted null context",
    "context_S": "Temporal-self upper-bound context",
    "map_multistart": "Multi-start MAP diagnostic",
}


def display_model_name(name: Any) -> str:
    return MODEL_DISPLAY_NAMES.get(str(name), str(name))


def display_contrast(text: Any) -> str:
    out = str(text)
    for key, label in sorted(MODEL_DISPLAY_NAMES.items(), key=lambda item: -len(item[0])):
        out = out.replace(key, label)
    return out


class ClaimBuilder:
    def __init__(self, dataset_id: str, artifact_path: str, manifest_sha: str, prefix: str = "NL"):
        self.dataset_id = dataset_id
        self.artifact_path = artifact_path
        self.manifest_sha = manifest_sha
        self.prefix = prefix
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
                "id": f"{self.prefix}-{self.dataset_id}-{self.counter:03d}",
                "paper": "main",
                "value": raw,
                "text": text,
                "artifact": self.artifact_path,
                "manifest_sha": self.manifest_sha,
            }
        )
        return latex, f


def _esc(text: Any) -> str:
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


def _breakable(text: Any) -> str:
    s = _esc(text)
    return (
        s.replace(r"\_", r"\_\allowbreak{}")
        .replace("/", r"/\allowbreak{}")
        .replace("+", r"+\allowbreak{}")
        .replace(";", r";\allowbreak{}")
    )


def _heading(spec, number: int) -> list[str]:
    return [
        f"\\section{{Dataset appendix {number}: {_esc(spec.title)} "
        f"(\\texttt{{{_esc(spec.dataset_id)}}})}}",
        f"\\label{{app:dataset-{spec.slug.replace('_', '-')}}}",
        "",
    ]


def _pending_facts(slug: str) -> tuple[str, str, str, str, str, str]:
    """Static pending-dataset facts with no decimal numbers."""
    data = {
        "opsd_load": (
            "OPSD country electricity load",
            "daily",
            "local capital daily temperature over a trailing five-year window ending at origin minus one day",
            "country daily mean load; 91-day target history",
            "horizons 91 days and 365 days",
            "four quarterly origins; local country-context pairs with no cross-country pooling",
        ),
        "melbourne_pedestrian": (
            "Melbourne pedestrian counts",
            "daily",
            "one shared Melbourne daily mean temperature (T2M) context from 1981 onward, truncated at origin minus one day",
            "66 pedestrian sensors before eligibility; 91-day target history",
            "horizons 91 days and 365 days",
            "four quarterly origins where each sensor supports them; shared-context partial pooling across sensors",
        ),
        "epa_ozone": (
            "EPA AQS daily ozone (MDA8)",
            "daily",
            "site-coordinate daily temperature context from 1981 onward, truncated at origin minus one day",
            "monitoring-site short series; 91-day target history",
            "horizons 91 days and 365 days",
            "four quarterly origins including summer and winter heterogeneity; local site-context pairs with no cross-site pooling",
        ),
        "eurostat_mortality": (
            "Eurostat NUTS3 weekly mortality",
            "weekly",
            "peer-region weekly-death context in the same country, truncated at origin",
            "NUTS3 region short series; 13-week target history",
            "horizons 13 weeks and 52 weeks",
            "13-week-spaced origins excluding the COVID period; local peer-region pairs with no cross-region pooling",
        ),
        "monash_solar": (
            "Monash solar PV stations",
            "daily",
            "one shared NASA irradiance context from 1981 onward, truncated at origin minus one day",
            "137 PV stations before eligibility; 91-day target history",
            "horizon 91 days, with a 365-day sensitivity where the one-year record supports it",
            "two non-overlapping origins per station; shared-context partial pooling across stations",
        ),
        "buildingsbench": (
            "BuildingsBench 200-building subset",
            "daily",
            "building-location daily temperature context from 1981 onward, truncated at origin minus one day",
            "200 buildings before eligibility; 91-day target history",
            "horizons 91 days and 365 days where the building span supports them",
            "four origins where supported; local building-context pairs with no cross-building pooling",
        ),
        "bike_share": (
            "Bike-share daily rides",
            "daily",
            "city daily temperature context from 1981 onward, truncated at origin minus one day",
            "station or system short series depending on the approved scope; 91-day target history",
            "horizons 91 days and 365 days",
            "four quarterly origins excluding the 2020 collapse; shared-city or local-city pooling conditional on scope",
        ),
        "camels_streamflow": (
            "CAMELS daily streamflow",
            "daily",
            "peer-basin daily streamflow context in the same hydro-climatic region, truncated at origin",
            "basin short series; 91-day target history",
            "horizons 91 days and 365 days",
            "four quarterly origins where supported; local peer-basin pairs with no cross-basin pooling; proposed log transform flagged for approval",
        ),
    }
    return data[slug]


def _placeholder_table() -> list[str]:
    return [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Placeholder benchmark summary for this dataset. Values and tables will be filled after the dataset run and methodology analysis.}",
        r"\label{tab:pending-dataset-summary}",
        r"\small",
        r"\begin{tabular}{llrrrr}",
        r"\hline",
        r"Horizon & Status & Transfer + hierarchical & Hierarchical no transfer & Target only & Best baseline \\",
        r"\hline",
        r"T1 & pending & -- & -- & -- & -- \\",
        r"T2 & pending & -- & -- & -- & -- \\",
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ]


def build_pending_appendix(spec, number: int) -> str:
    title, frequency, context, short, horizons, origins = _pending_facts(spec.slug)
    lines = _heading(spec, number)
    lines += [
        "\\subsection*{Dataset and experimental setup}",
        f"{_esc(spec.description)}",
        "",
        f"Target: {_breakable(spec.target)}. Long context: {context}. Frequency: {frequency}. Short target history: {short}. Horizons: {horizons}. Origins: {origins}. Units: {_breakable(spec.units)}.",
        "",
        "\\emph{Placeholder: this dataset has not yet been evaluated. The finalized sample size, unit counts, evaluated origins and dataset-specific results will be filled after the runs.}",
        "",
        "\\subsection*{Data scaling and justification}",
        f"{_esc(spec.scaling)}. Transform: {_esc(spec.transform)}. Training-only scaling is used so no test-horizon value enters the fit.",
        "",
        "\\subsection*{Model rationale and transfer regularisation}",
        f"The working design proposal is \\texttt{{{_esc(spec.design_relpath)}}}. The model components, priors, pooling regime and transfer potentials are fixed before fitting and are summarized in the design document.",
        "",
        "\\subsection*{Bayesian workflow and prior selection}",
        "\\emph{Placeholder: context-only prior predictive checks, prior-scale sensitivity, NUTS convergence gates, held-out context posterior predictive checks and transfer-prior sanity checks will be filled after the workflow run.}",
        "",
        "\\subsection*{Results and model comparison}",
        "\\emph{Placeholder: the core comparison table and per-horizon results will be filled after the dataset run.}",
        "",
    ]
    lines += _placeholder_table()
    lines += [
        "",
        "\\subsection*{Paired contrasts, negative transfer and descriptors}",
        "\\emph{Placeholder: paired descriptive contrasts, oracle-gap closure, negative-transfer rates and training-only descriptor breakdowns will be filled after the methodology analysis.}",
        "",
        "\\subsection*{Supplemental audit analyses}",
        "\\emph{Placeholder: context-type arms, target NUTS calibration, covariance comparison, parametric and scaling sensitivity, repeated seeds, seasonal diagnostics and cap ablation, MAP multi-start, mechanism probe, posterior-predictive category coverage, arm/ablation summary, failures and availability accounting, retention inventory and audit flags will be filled after the audit and methodology runs.}",
        "",
        "\\subsection*{Failures, availability, gaps and limitations}",
        "\\emph{Placeholder: failures, exclusions, availability accounting, explicit gaps and dataset-specific limitations will be recorded after the runs; no failed fit or excluded unit will be silently dropped.}",
        "",
        "\\subsection*{Provenance and reproducibility}",
        "The cache, source licences, SHA-256 hashes, design hashes, seeds and environment will be recorded in the dataset run/manifest artifacts before any result is reported.",
        "",
    ]
    return "\n".join(lines) + "\n"


def _append_table(lines: list[str], caption: str, label: str, headers: list[str], rows: list[list[str]], align: str | None = None) -> None:
    align = align or ("l" * len(headers))
    lines += [
        r"\begin{table}[!htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\footnotesize",
        f"\\begin{{tabular}}{{{align}}}",
        r"\hline",
        " & ".join(headers) + r" \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]


def _completed_transform_statement(spec, methodology_summary: dict[str, Any]) -> str:
    """Human-readable target transform statement for completed appendices."""
    transform = str(methodology_summary.get("target_transform", "none") or "none").lower()
    if transform in {"log1p", "log"}:
        return (
            "Target transform: log1p applied to each training-window target before fitting; "
            "forecasts are inverse-transformed with expm1 and clipped at zero, and all "
            "metrics, tables and baselines are reported on raw target counts."
        )
    if transform in {"none", "identity", ""}:
        return "Target transform: none (models are fitted directly on the raw target scale)."
    return f"Target transform: {_esc(transform)}."


def build_completed_appendix(
    *,
    spec,
    number: int,
    methodology_summary: dict[str, Any],
    methodology_manifest_sha: str,
    methodology_summary_rel: str,
    workflow_summary: dict[str, Any] | None,
    workflow_manifest_sha: str | None,
    workflow_summary_rel: str | None,
    workflow_figures: dict[str, dict[str, str]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    cb = ClaimBuilder(spec.dataset_id, methodology_summary_rel, methodology_manifest_sha, prefix="NL")
    wcb = (
        ClaimBuilder(spec.dataset_id, workflow_summary_rel, workflow_manifest_sha, prefix="NW")
        if workflow_summary is not None and workflow_summary_rel and workflow_manifest_sha
        else None
    )
    lines = _heading(spec, number)
    lines += [
        "\\subsection*{Dataset and experimental setup}",
        _esc(spec.description),
        "",
        f"Target: {_breakable(spec.target)}. Long context: {_breakable(spec.context)}. Frequency: {_esc(spec.frequency)}. Short target history: {_breakable(spec.short_length)}. Horizons: {_esc(spec.horizons.get('T1', 'T1'))} and {_esc(spec.horizons.get('T2', 'T2'))}. Origins: {_breakable(spec.origins)}. Units: {_breakable(spec.units)}.",
        "",
    ]
    _role = spec.extra.get("paper_role")
    if _role == "development_showcase":
        lines += [
            "\\emph{Development showcase only: Vangja was developed and heavily tested on this dataset; these results are retrospective and illustrative, are not confirmation evidence, and must not be counted among the benchmark test results.}",
            "",
        ]
    elif _role == "negative_result":
        lines += [
            "\\emph{Intentional negative result / boundary case: this dataset is reported honestly to show where Vangja can fail and is not counted as positive confirmation evidence.}",
            "",
        ]
    lines += [
        "Pooling design: " + _esc(
            "Shared long-context panel with partial pooling across short series and transfer."
            if spec.pooling_regime == "shared"
            else "Local long-context pairs only; no cross-unit pooling across short series; partial pooling only between the local long and local short series."
        ),
        "",
        "\\subsection*{Data scaling and justification}",
        _esc(spec.scaling),
        "",
        _completed_transform_statement(spec, methodology_summary),
        "",
        "\\subsection*{Model rationale and transfer regularisation}",
        f"The approved design is \\texttt{{{_breakable(spec.design_relpath)}}}. "
        + (
            "The selected target model uses an individual flat trend plus a raw-product anchored partial-pooling UniformConstant on $[-2,2]$ with a fixed nonzero shared anchor multiplying the annual Fourier order 5 transferred from the context posterior with annual shrinkage strength 10 and the seasonal amplitude cap off, plus a target-only partial-pooling weekly Fourier order 2 with shrinkage strength 1; maxabs/individual scaling and single-start MAP are used. "
            if spec.slug == "smart_home"
            else ""
        )
        + "The annual Fourier transfer uses the one-sided seasonal amplitude-cap potential where active; the trend-slope potential is inactive where the context has no transferred slope and the target trend is local. All choices were fixed before test outcomes and approved by the human reviewer.",
        "",
        "\\subsection*{Bayesian workflow and prior selection}",
    ]
    if workflow_summary is not None and wcb is not None:
        lines.append(
            "Context-only workflow evidence was persisted and is replottable from saved data without refitting. Prior selection uses prior predictive calibration, PSIS-LOO on context training windows and NUTS verification before target-horizon evaluation. Representative context units: "
            + _esc(", ".join(workflow_summary.get("selected_units", [])))
            + "."
        )
        ps_rows = []
        for code, rec in (workflow_summary.get("units") or {}).items():
            pp = rec.get("prior_predictive", {})
            ppc = rec.get("context_ppc", {})
            conv = rec.get("context_convergence", {})
            cov_obs = wcb.fmt(pp.get("coverage_within_observed_range"), 3, f"prior predictive coverage for {code}")[0]
            ppc_cov = wcb.fmt(ppc.get("coverage_95"), 3, f"context PPC coverage for {code}")[0]
            ppc_mae = wcb.fmt(ppc.get("mae_median"), 2, f"context PPC median MAE for {code}")[0]
            lines.append(
                f"\\paragraph{{{_esc(code)}}} Context NUTS convergence: "
                + ("passed the recorded gates" if conv.get("diagnostics_ok") else "did not pass all gates; recorded as a limitation")
                + f". Prior predictive coverage within observed context range: {cov_obs}. Held-out context PPC coverage at the 95\\% level: {ppc_cov}, median MAE {ppc_mae}."
            )
            ps_rows.append([_esc(code), "yes" if conv.get("diagnostics_ok") else "no", cov_obs, ppc_cov, ppc_mae])
        if ps_rows:
            _append_table(lines, "Context-only prior selection and workflow checks for representative units.", "tab:workflow-prior-selection", ["Unit", "Context converged", "Prior coverage", "PPC coverage 95", "PPC median MAE"], ps_rows)
        sens_lines = []
        for code, rec in (workflow_summary.get("units") or {}).items():
            for row in rec.get("prior_sensitivity", []):
                factor_word = {0.5: "half", 1.0: "baseline", 2.0: "double"}.get(float(row.get("prior_scale_factor")), "alternative")
                amp = wcb.fmt(row.get("posterior_seasonal_amplitude"), 2, f"prior sensitivity amplitude {code} {factor_word}")[0]
                sens_lines.append(f"{_esc(code)} {factor_word} prior scale: amplitude {amp}")
        if sens_lines:
            lines.append("Prior-scale sensitivity (half, baseline and double prior scales): " + "; ".join(sens_lines) + ".")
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
                unit_names = _esc(", ".join(unit for unit, _ in entries))
                plural = "s" if len(entries) > 1 else ""
                lines += [
                    r"\begin{figure}[!htbp]",
                    r"\centering",
                ]
                for _unit, relpath in entries:
                    lines.append(f"\\includegraphics[width={width}]{{{relpath}}}")
                lines += [
                    f"\\caption{{{title} for representative context unit{plural} {unit_names}. Full diagnostic data and plots are persisted in the Bayesian-workflow artifacts.}}",
                    f"\\label{{fig:dataset-{spec.slug.replace('_', '-')}-{diag.replace('_', '-')}}}",
                    r"\end{figure}",
                ]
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
        table_rows = []
        for r in sorted(rows, key=lambda x: (x.get("median_rel_mae") is None, x.get("median_rel_mae") or 1e9)):
            val_tex, _ = cb.fmt(r.get("median_rel_mae"), 4, f"median Relative MAE for {r.get('model')} on horizon {hkey}")
            table_rows.append([_esc(display_model_name(r.get("model", ""))), val_tex, str(int(r.get("n_cells", 0)))])
        _append_table(lines, f"Full model comparison for horizon {hkey}.", f"tab:dataset-{spec.slug.replace('_', '-')}-comparison-{hkey.lower()}", ["Model", "Median Relative MAE", "Cells"], table_rows)
        lines.append("")
    paired = methodology_summary.get("paired_contrasts") or []
    if paired:
        lines.append("\\paragraph{Paired descriptive contrasts.}")
        for r in paired:
            med = cb.fmt(r.get("median_diff_a_minus_b"), 4, f"paired median diff {r.get('contrast')} {r.get('horizon')}")[0]
            lo = cb.fmt(r.get("ci_2p5"), 4, f"paired lower bound {r.get('contrast')} {r.get('horizon')}")[0]
            hi = cb.fmt(r.get("ci_97p5"), 4, f"paired upper bound {r.get('contrast')} {r.get('horizon')}")[0]
            lines.append(
                f"Horizon {_esc(r.get('horizon'))}, \\texttt{{{_esc(r.get('a', ''))}}} vs \\texttt{{{_esc(r.get('b', ''))}}}: median paired difference {med}, descriptive 95\\% block-bootstrap interval [{lo}, {hi}] over {int(r.get('n_paired_units', 0))} paired units."
            )
    lines.append("")
    lines.append("\\subsection*{Paired contrasts, negative transfer and descriptors}")
    nt = methodology_summary.get("negative_transfer_by_origin") or []
    if nt:
        nt_rows = []
        for r in nt:
            rate = cb.fmt(r.get("negative_transfer_rate"), 3, f"negative transfer rate {r.get('origin')} {r.get('horizon')}")[0]
            nt_rows.append([_esc(r.get("origin")), _esc(r.get("horizon")), rate, str(int(r.get("n", 0)))])
        _append_table(lines, "Negative-transfer rates by origin and horizon.", f"tab:dataset-{spec.slug.replace('_', '-')}-negative-transfer", ["Origin", "Horizon", "Negative-transfer rate", "Paired units"], nt_rows)
    else:
        lines.append("No negative-transfer rates were available.")
    desc_summary = methodology_summary.get("descriptors_summary") or []
    if desc_summary:
        rows = []
        for r in desc_summary:
            mean_v = cb.fmt(r.get("mean"), 3, f"descriptor mean {r.get('descriptor')}")[0]
            med_v = cb.fmt(r.get("median"), 3, f"descriptor median {r.get('descriptor')}")[0]
            rows.append([f"\\texttt{{{_esc(r.get('descriptor'))}}}", str(int(r.get("n", 0))), mean_v, med_v])
        _append_table(lines, "Training-only descriptor summary over core cells.", f"tab:dataset-{spec.slug.replace('_', '-')}-descriptors", ["Descriptor", "n", "Mean", "Median"], rows)
    else:
        lines.append("No descriptor summary was available.")
    lines.append("")
    lines.append("\\subsection*{Supplemental audit analyses}")
    arm_ablation = methodology_summary.get("arm_ablation_summary") or []
    if arm_ablation:
        rows = []
        for r in arm_ablation:
            val = cb.fmt(r.get("median_rel_mae"), 4, f"arm ablation median {r.get('arm')} {r.get('horizon')}")[0]
            rows.append([_esc(r.get("horizon")), _esc(r.get("kind")), _esc(display_model_name(r.get("arm"))), val, str(int(r.get("n_units", 0)))])
        _append_table(lines, "Arm and negative-control summary by horizon.", f"tab:dataset-{spec.slug.replace('_', '-')}-arms", ["Horizon", "Kind", "Arm", "Median Relative MAE", "n units"], rows)
    ctx_contrasts = methodology_summary.get("context_arm_contrasts") or []
    if ctx_contrasts:
        lines.append("\\paragraph{Context-type arms.}")
        for r in ctx_contrasts:
            med = cb.fmt(r.get("median_diff_a_minus_b"), 4, f"context arm {r.get('contrast')} {r.get('horizon')}")[0]
            lines.append(f"Horizon {_esc(r.get('horizon'))}, {_esc(display_contrast(r.get('contrast')))}: median paired difference {med} (n={int(r.get('n_paired_units', 0) or 0)}).")
    pp_categories = methodology_summary.get("posterior_predictive_categories") or []
    if pp_categories:
        rows = [[str(int(r.get("category", 0))), _breakable(r.get("requirement", "")), _breakable(r.get("status", "")), str(int(r.get("cells", 0) or 0)), str(int(r.get("cases", 0) or 0))] for r in pp_categories]
        _append_table(lines, "Posterior-predictive protocol category coverage for this dataset.", f"tab:dataset-{spec.slug.replace('_', '-')}-pp-categories", ["Category", "Requirement", "Status", "Cells", "Cases"], rows, align="l p{3cm} p{5cm} r r")
    calibration = methodology_summary.get("calibration") or []
    if calibration:
        rows = []
        for r in calibration:
            cov_tex = cb.fmt(r.get("coverage_95"), 3, f"calibration coverage {r.get('origin')} {r.get('series')} {r.get('horizon')}")[0]
            crps_tex = cb.fmt(r.get("crps_mean"), 4, f"calibration CRPS {r.get('origin')} {r.get('series')} {r.get('horizon')}")[0]
            pit_tex = cb.fmt(r.get("pit_mean"), 3, f"calibration PIT {r.get('origin')} {r.get('series')} {r.get('horizon')}")[0]
            rows.append([_esc(r.get("origin")), _esc(r.get("series")), _esc(r.get("horizon")), cov_tex, crps_tex, pit_tex, "yes" if str(r.get("convergence_ok")).lower() == "true" else "no"])
        _append_table(lines, "Target NUTS calibration on the pre-registered representative panel; all recorded attempts failed at least one convergence gate where the converged column is no.", f"tab:dataset-{spec.slug.replace('_', '-')}-calibration", ["Origin", "Unit", "Horizon", "Coverage 95", "CRPS", "PIT", "Converged"], rows)
    cov = methodology_summary.get("covariance") or {}
    if cov.get("source_rows"):
        lines.append(f"Covariance summaries cover {int(cov.get('source_rows', 0))} source-context cells; representative transfer-prior covariance comparisons: {len(cov.get('comparison_rows') or [])}.")
        rows = []
        for r in (cov.get("comparison_rows") or [])[:8]:
            diff = cb.fmt(r.get("max_abs_cov_diff"), 6, f"covariance max abs diff {r.get('origin')} {r.get('series')}")[0]
            corr = cb.fmt(r.get("max_abs_corr_diff"), 6, f"covariance max abs corr diff {r.get('origin')} {r.get('series')}")[0]
            rows.append([_esc(r.get("origin")), _esc(r.get("series")), diff, corr])
        if rows:
            _append_table(lines, "Representative transfer-prior covariance comparison.", f"tab:dataset-{spec.slug.replace('_', '-')}-covariance", ["Origin", "Unit", "Max abs covariance difference", "Max abs correlation difference"], rows)
    parametric = methodology_summary.get("parametric_sensitivity") or []
    if parametric:
        rows = []
        for r in parametric:
            d = cb.fmt(r.get("median_diff_second_minus_transfer"), 4, f"parametric median diff {r.get('horizon')}")[0]
            rows.append([_esc(r.get("horizon")), _esc(display_contrast(r.get("contrast"))), d, str(int(r.get("n_paired", 0) or 0))])
        _append_table(lines, "Parametric-transfer sensitivity.", f"tab:dataset-{spec.slug.replace('_', '-')}-parametric", ["Horizon", "Contrast", "Median difference", "n paired"], rows)
    scaling = methodology_summary.get("scaling_sensitivity_contrasts") or []
    if scaling:
        rows = []
        for r in scaling:
            d = cb.fmt(r.get("median_diff_second_minus_transfer"), 4, f"scaling median diff {r.get('horizon')}")[0]
            rows.append([_esc(r.get("horizon")), _esc(display_contrast(r.get("contrast"))), d, str(int(r.get("n_paired", 0) or 0))])
        _append_table(lines, "Scaling-transform sensitivity.", f"tab:dataset-{spec.slug.replace('_', '-')}-scaling", ["Horizon", "Contrast", "Median difference", "n paired"], rows)
    repeated = methodology_summary.get("repeated_seeds_summary") or {}
    if repeated:
        med_r = cb.fmt(repeated.get("median_range"), 6, "repeated seeds median range")[0]
        max_r = cb.fmt(repeated.get("max_range"), 6, "repeated seeds max range")[0]
        lines.append(f"Repeated-seed MAP checks: median across-seed Relative-MAE range {med_r}, maximum {max_r} over {int(repeated.get('n_rows', 0))} cell-horizon rows (MAP determinism, not sampling uncertainty).")
    seasonal_summary = methodology_summary.get("seasonal_diagnostics_summary") or {}
    if seasonal_summary:
        corr_tex = cb.fmt(seasonal_summary.get("median_annual_curve_correlation"), 3, "seasonal diagnostics median correlation")[0]
        lines.append(f"Seasonal diagnostics: {int(seasonal_summary.get('n_rows', 0))} cells; median context-target annual curve correlation {corr_tex}; {int(seasonal_summary.get('n_negative_correlation', 0))} cells have negative correlation.")
    cap_ablation = methodology_summary.get("seasonal_cap_ablation") or []
    if cap_ablation:
        rows = []
        for r in cap_ablation:
            d = cb.fmt(r.get("median_diff_second_minus_transfer"), 4, f"cap-off median diff {r.get('horizon')}")[0]
            rows.append([_esc(r.get("horizon")), d, str(int(r.get("n_paired", 0) or 0))])
        _append_table(lines, "Seasonal-cap-off ablation.", f"tab:dataset-{spec.slug.replace('_', '-')}-cap-off", ["Horizon", "Median difference", "n paired"], rows)
    trend_off_ablation = methodology_summary.get("trend_off_ablation") or []
    if trend_off_ablation:
        rows = []
        for r in trend_off_ablation:
            d = cb.fmt(r.get("median_diff_second_minus_transfer"), 4, f"trend-off median diff {r.get('horizon')}")[0]
            rows.append([_esc(r.get("horizon")), d, str(int(r.get("n_paired", 0) or 0))])
        _append_table(lines, "Trend-transfer-regularisation-off ablation.", f"tab:dataset-{spec.slug.replace('_', '-')}-trend-off", ["Horizon", "Median difference", "n paired"], rows)
    multistart = methodology_summary.get("map_multistart") or []
    if multistart:
        distinct = [r.get("distinct_solutions") for r in multistart if r.get("distinct_solutions") is not None]
        lines.append(f"MAP multi-start diagnostics recorded for {len(multistart)} representative cells with five starts each; distinct-solution counts are recorded in the methodology tables.")
    mechanism = methodology_summary.get("mechanism") or []
    if mechanism:
        rows = []
        for r in mechanism:
            ratio = cb.fmt(r.get("ratio_transfer_over_notransfer"), 4, f"mechanism ratio {r.get('regime')}")[0]
            rows.append([_esc(r.get("regime")), ratio])
        _append_table(lines, "Synthetic mechanism probe: transfer/no-transfer MAE ratio.", f"tab:dataset-{spec.slug.replace('_', '-')}-mechanism", ["Regime", "Ratio"], rows)
    # Prior selection table (if workflow rows present) is above; retention/QA/audit flags below.
    retention = methodology_summary.get("section11_retention") or []
    if retention:
        rows = [[_breakable(r.get('item')), "yes" if str(r.get("present")).lower() == "true" else "no", _breakable(r.get("evidence", ""))] for r in retention]
        _append_table(lines, "Section-11 retention inventory.", f"tab:dataset-{spec.slug.replace('_', '-')}-retention", ["Item", "Present", "Evidence"], rows, align="p{4cm} l p{6cm}")
    qa = methodology_summary.get("qa_rows") or []
    if qa:
        rows = [[_breakable(r.get("check")), "yes" if str(r.get("ok")).lower() == "true" else "no", _breakable(r.get("evidence", ""))] for r in qa]
        _append_table(lines, "Reproducibility and provenance QA checks.", f"tab:dataset-{spec.slug.replace('_', '-')}-qa", ["Check", "OK", "Evidence"], rows, align="p{4cm} l p{6cm}")
    lines.append("")
    lines.append("\\subsection*{Failures, availability, gaps and limitations}")
    failures_summary = methodology_summary.get("failures_summary") or []
    if failures_summary:
        rows = [[_esc(r.get("stage", "")), _esc(r.get("method", "")), _esc(r.get("horizon", "")), str(int(r.get("count", 0)))] for r in failures_summary]
        _append_table(lines, "Failure and exclusion accounting by stage, method and horizon.", f"tab:dataset-{spec.slug.replace('_', '-')}-failures", ["Stage", "Method", "Horizon", "Count"], rows)
    availability_summary = methodology_summary.get("availability_summary") or []
    if availability_summary:
        rows = [[_esc(r.get("decision", "")), _esc(r.get("horizon", "")), str(int(r.get("count", 0)))] for r in availability_summary]
        _append_table(lines, "Availability accounting by decision and horizon.", f"tab:dataset-{spec.slug.replace('_', '-')}-availability", ["Decision", "Horizon", "Count"], rows)
    gaps = methodology_summary.get("gaps") or []
    if gaps:
        lines.append("\\begin{itemize}")
        for gap in gaps:
            lines.append(f"\\item \\texttt{{{_esc(gap.get('analysis', ''))}}}: {_esc(gap.get('reason', ''))}")
        lines.append("\\end{itemize}")
    else:
        lines.append("No explicit methodology gaps were recorded.")
    limitations = methodology_summary.get("limitations") or []
    if limitations:
        lines.append("\\begin{itemize}")
        for lim in limitations:
            lines.append(f"\\item {_esc(lim)}")
        lines.append("\\end{itemize}")
    audit_flags = methodology_summary.get("audit_flags") or []
    if audit_flags:
        rows = [[_breakable(r.get('flag')), _breakable(r.get("status", "")), _breakable(r.get("evidence", ""))] for r in audit_flags]
        _append_table(lines, "Audit-flags checklist.", f"tab:dataset-{spec.slug.replace('_', '-')}-audit-flags", ["Flag", "Status", "Evidence"], rows, align="p{4cm} p{2cm} p{6cm}")
    lines += [
        "",
        "\\subsection*{Provenance and reproducibility}",
        "All empirical numbers in this appendix are generated from persisted loop artifacts and recorded in the claims registry; the methodology and Bayesian-workflow summary/manifest JSON files pin the design hashes, seeds, environment and provenance hashes. No analysis in this appendix required a refit at methodology or paper time.",
        "",
    ]
    claims = cb.claims + (wcb.claims if wcb is not None else [])
    seen: dict[str, int] = {}
    for claim in claims:
        base = claim["id"]
        if base in seen:
            seen[base] += 1
            claim["id"] = f"{base}-{seen[base]}"
        else:
            seen[base] = 0
    return "\n".join(lines) + "\n", claims


def _prior_study_table(lines: list[str], caption: str, label: str, rel: str) -> None:
    lines += [
        r"\begin{table}[!htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\input{generated/" + rel + "}",
        r"\end{table}",
    ]


def build_smart_home_appendix(number: int) -> str:
    lines = [
        "\\section{Dataset appendix 9: Smart-home development showcase}",
        "\\label{app:dataset-smart-home}",
        "",
        "\\subsection*{Dataset and experimental setup}",
        "The smart-home study uses four appliance-level daily-average series (Furnace 1, Furnace 2, Fridge, Wine cellar) derived from one-minute readings and daily-average Boston temperature as the long context series. The context is truncated at the end of each target training window. The primary split uses a 91-day training window (2016-01-01 to 2016-03-31) and a 260-day forecast horizon (2016-04-01 to 2016-12-16); rolling-origin entries are documented in the earlier methodology. Frequency: daily. The study was used to develop and heavily test Vangja, so its results are probably overfitted to development choices and are not claimed as confirmation evidence.",
        "",
        "\\subsection*{Data scaling and justification}",
        "Target scaling is maxabs/individual on each training window; the target combines a flat trend, yearly Fourier order 5 transferred from the temperature posterior, weekly Fourier order 2 target-only, and an anchored raw-product partial-pooling uniform constant on [-2,2] with a fixed nonzero shared anchor multiplying the yearly component. Partial pooling uses shrinkage strength 1 for the uniform constant and weekly term and 10 for the annual Fourier term. Single-start MAP is used in the core retrospective grid. The seasonal amplitude cap is disabled in the primary configuration and enabled in the regularised ablation.",
        "",
        "\\subsection*{Model rationale and transfer regularisation}",
        "The smart-home design is the prior development configuration documented in the earlier methodology appendix. Its prior selection was context-only, using prior predictive calibration, PSIS-LOO on context training windows and NUTS verification; the prior-selection table is retained below for provenance. The seasonal amplitude cap is the transfer potential of interest in this design.",
        "",
        "\\subsection*{Bayesian workflow and prior selection}",
        "The earlier workflow used context-only prior predictive checks and held-out context posterior predictive checks, with a partial mean-field ADVI target calibration panel. Mean-field ADVI is not a NUTS posterior; the panel is descriptive only and no calibrated-interval or full-panel claim is made.",
        "",
        "\\subsection*{Results and model comparison}",
    ]
    _prior_study_table(lines, "Smart-home retrospective development evidence (2016; 12 units). Committed aggregate at three decimal places; retrospective and illustrative only, not a confirmation result.", "tab:prior-study-smart-home-development", "table_smart_home_development.tex")
    lines += [
        "",
        "\\subsection*{Paired contrasts, negative transfer and descriptors}",
        "The prior smart-home grid has no independent confirmation panel and no paired negative-transfer analysis; it is a development showcase only. The new loop applies paired contrasts and descriptor analyses to every benchmark dataset.",
        "",
        "\\subsection*{Supplemental audit analyses}",
        "Additional smart-home diagnostics are retained below: repeated seeds, seasonal diagnostics, parametric sensitivity, posterior predictive category coverage, calibration, mechanism and prior selection. Scaling sensitivity, covariance evaluation and multi-start diagnostics were not precomputed for this prior development study; the new loop applies them to every benchmark dataset.",
    ]
    _prior_study_table(lines, "Repeated-seed robustness table (stocks and smart-home rows; zero across-seed range is MAP determinism, not seed uncertainty).", "tab:prior-study-smart-home-repeated-seeds", "table_repeated_seeds.tex")
    _prior_study_table(lines, "Seasonal-potential diagnostics (partial mean-field ADVI panel; descriptive only).", "tab:prior-study-smart-home-seasonal", "table_seasonal_diagnostics.tex")
    _prior_study_table(lines, "Parametric-transfer sensitivity inspection.", "tab:prior-study-smart-home-parametric", "table_parametric_sensitivity.tex")
    _prior_study_table(lines, "Posterior-predictive six-category coverage (partial panel).", "tab:prior-study-smart-home-pp", "table_posterior_predictive.tex")
    _prior_study_table(lines, "Descriptive calibration on the partial mean-field ADVI panel.", "tab:prior-study-smart-home-calibration", "table_calibration.tex")
    _prior_study_table(lines, "Synthetic mechanism study.", "tab:prior-study-smart-home-mechanism", "table_mechanism.tex")
    _prior_study_table(lines, "Prior-selection decisions.", "tab:prior-study-smart-home-prior-selection", "table_prior_selection.tex")
    lines += [
        "",
        "\\subsection*{Failures, availability, gaps and limitations}",
        "The smart-home study has no independent confirmation data; every result is retrospective and illustrative. Earlier split residuals, prior-selection cutoff overlap and frozen artifact qualifications are retained in the earlier methodology notes. No smart-home result is confirmatory, and no calibrated-interval or covariance-preservation claim is made.",
        "",
        "\\subsection*{Provenance and reproducibility}",
        "The smart-home archived artifacts are retained in the sealed old-loop bundles and generated tables; all empirical decimals are recorded in the claims registry.",
        "",
    ]
    return "\n".join(lines) + "\n"


def build_stocks_appendix(number: int) -> str:
    lines = [
        "\\section{Dataset appendix 10: Stocks intentional negative result}",
        "\\label{app:dataset-stocks}",
        "",
        "\\subsection*{Dataset and experimental setup}",
        "The stocks study uses the S\\&P 500 index as long context over a 1460-day window ending at the target training cutoff, with S\\&P 500 constituents as short series reconstructed from a frozen index-membership snapshot. Frequency: daily trading days. The corrected new-loop confirmation origins are 24 monthly origins from January 2015 to December 2016; the legacy 2013--2014 development and 2023--2024 evaluation origins are archived exploratory only because those outcomes were already inspected. The target training window is 91 days (about 63 trading days), the forecast horizon is 365 days (about 252 trading days), and the minimum is 50 training observations. This study is an intentional negative result showing where Vangja can fail; legacy tables below are retained for archive provenance only and are not confirmation evidence.",
        "",
        "\\subsection*{Data scaling and justification}",
        "The context model is a multiplicative Vangja model with a piecewise-linear trend (25 changepoints, right-oriented slope, complete pooling), yearly Fourier order 6 and weekly Fourier order 3, fitted with NUTS using the nutpie backend. Target models use the same structure with partial or individual pooling by frozen arm and shrinkage strength 100 where partial pooling applies. Targets are rescaled into the context training range with a complete-pooling maxabs scaler and fitted with single-start MAP.",
        "",
        "\\subsection*{Model rationale and transfer regularisation}",
        "The selected configuration uses posterior-to-prior transfer with the trend regularisation potential active and the seasonal amplitude cap enabled; the transfer-only arm uses transfer without the seasonal cap; the target-only arm uses individual pooling without transfer; the hierarchical no-transfer arm uses partial pooling without transfer. The prior-selection decisions are retained below for provenance.",
        "",
        "\\subsection*{Bayesian workflow and prior selection}",
        "The earlier workflow used context NUTS source fits and a partial mean-field ADVI target calibration panel. Mean-field ADVI is not a NUTS posterior; the calibration panel is descriptive only, with no calibrated-interval or full-panel claim. Prior selection used context-only prior predictive calibration, PSIS-LOO and NUTS verification.",
        "",
        "\\subsection*{Results and model comparison}",
    ]
    _prior_study_table(lines, "Legacy archived stocks evaluation panel (exploratory only): median Relative MAE vs persistence over target-by-origin units (11,421 units per row). No configuration is selected on this evidence.", "tab:prior-study-stocks-confirmation", "table_stocks_confirmation.tex")
    _prior_study_table(lines, "Stocks development reference from the frozen PROGRESS.md row set (8,925 units per row); reported for transparency only.", "tab:prior-study-stocks-development", "table_stocks_development.tex")
    lines += [
        "",
        "\\subsection*{Paired contrasts, negative transfer and descriptors}",
        "The selected stocks configuration does not beat persistence or the best classical baseline and is worse than the target-only Prophet-like arm; within the Vangja family it improves over the hierarchical no-transfer comparator. The pairs are confounded by seasonal-cap and trend-regularisation differences, so they do not identify a transfer-by-pooling interaction.",
    ]
    _prior_study_table(lines, "Paired confirmation contrasts (11,421 paired units per pair); descriptive intervals, not nominal confidence intervals.", "tab:prior-study-stocks-paired", "table_paired_confirmation.tex")
    _prior_study_table(lines, "Frozen confirmation finalist pairs and outcome-blind regime strata: descriptive negative-transfer rates.", "tab:prior-study-stocks-negative-transfer", "table_negative_transfer.tex")
    lines += [
        "",
        "\\subsection*{Supplemental audit analyses}",
        "Additional stocks diagnostics are retained below: scaling sensitivity, broader-sensitivity scope decisions, S\\&P-overlap negative-control sensitivity, four-arm retrospective ablation, repeated seeds, seasonal diagnostics, parametric sensitivity, covariance evaluation, posterior predictive coverage, calibration, mechanism, MAP multi-start and prior selection.",
    ]
    _prior_study_table(lines, "Post-hoc descriptive scaling-transform sensitivity.", "tab:prior-study-stocks-scaling", "table_scaling_sensitivity.tex")
    _prior_study_table(lines, "P2-4 broader-sensitivity scope decisions.", "tab:prior-study-stocks-scaling-scope", "table_scaling_scope.tex")
    _prior_study_table(lines, "S\\&P-overlap negative-control sensitivity.", "tab:prior-study-stocks-negative-control", "table_negative_control.tex")
    _prior_study_table(lines, "Four-arm post-hoc retrospective development ablation.", "tab:prior-study-stocks-four-arm", "table_four_arm.tex")
    _prior_study_table(lines, "Repeated-seed robustness table (stocks and smart-home rows).", "tab:prior-study-stocks-repeated-seeds", "table_repeated_seeds.tex")
    _prior_study_table(lines, "Seasonal-potential diagnostics.", "tab:prior-study-stocks-seasonal", "table_seasonal_diagnostics.tex")
    _prior_study_table(lines, "Parametric-transfer sensitivity inspection.", "tab:prior-study-stocks-parametric", "table_parametric_sensitivity.tex")
    _prior_study_table(lines, "Covariance-transfer evaluation.", "tab:prior-study-stocks-covariance", "table_covariance_evaluation.tex")
    _prior_study_table(lines, "Posterior-predictive six-category coverage (partial panel).", "tab:prior-study-stocks-pp", "table_posterior_predictive.tex")
    _prior_study_table(lines, "Descriptive calibration on the partial mean-field ADVI panel.", "tab:prior-study-stocks-calibration", "table_calibration.tex")
    _prior_study_table(lines, "Synthetic mechanism study.", "tab:prior-study-stocks-mechanism", "table_mechanism.tex")
    _prior_study_table(lines, "MAP multi-start diagnostics.", "tab:prior-study-stocks-map-multistart", "table_map_multistart.tex")
    _prior_study_table(lines, "Prior-selection decisions.", "tab:prior-study-stocks-prior-selection", "table_prior_selection.tex")
    lines += [
        "",
        "\\subsection*{Failures, availability, gaps and limitations}",
        "This is an intentional negative result: the selected stocks configuration loses to the target-only Prophet-like arm and the best classical baseline, the pairs are confounded, the high-weight list is an approximate non-point-in-time proxy, and the cached sources are under-mixed. No significance, ranking, calibration, covariance-preservation or confirmation claim is made from these tables.",
        "",
        "\\subsection*{Provenance and reproducibility}",
        "The stocks archived artifacts are retained in the sealed old-loop bundles and generated tables; all empirical decimals are recorded in the claims registry.",
        "",
    ]
    return "\n".join(lines) + "\n"


def build_all_appendices(
    *,
    completed_builders: dict[str, Any] | None = None,
    write_dir: Path | None = None,
) -> dict[str, str]:
    """Return slug -> appendix TeX for all ten datasets.

    ``completed_builders`` maps slug to a callable returning ``(text, claims)``
    for a completed new-loop dataset.  Pending datasets receive placeholders.
    """
    completed_builders = completed_builders or {}
    specs_by_slug = {spec.slug: spec for spec in all_datasets()}
    result: dict[str, str] = {}
    for idx, slug in enumerate(DATASET_APPENDIX_ORDER, start=1):
        if slug in completed_builders:
            text, _claims = completed_builders[slug]()
        elif slug == "smart_home":
            text = build_smart_home_appendix(idx)
        elif slug == "stocks":
            text = build_stocks_appendix(idx)
        else:
            spec = specs_by_slug[slug]
            text = build_pending_appendix(spec, idx)
        result[slug] = text
        if write_dir is not None:
            write_dir.mkdir(parents=True, exist_ok=True)
            (write_dir / appendix_filename(slug)).write_text(text, encoding="utf-8", newline="\n")
    return result


__all__ = [
    "DATASET_APPENDIX_ORDER",
    "appendix_filename",
    "all_appendix_filenames",
    "ClaimBuilder",
    "build_pending_appendix",
    "build_completed_appendix",
    "build_smart_home_appendix",
    "build_stocks_appendix",
    "build_all_appendices",
]
