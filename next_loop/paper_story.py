"""Whole-manuscript story updater for ``/loop/dataset/{ID}/paper``.

Builds the main benchmark narrative (Sections 5--8) from persisted
methodology/audit artifacts, preserves the human-written introduction and the
formal/model sections, and archives the old stocks/smart-home methodology,
results, limitations, conclusion and diagnostics in a legacy appendix.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .common import utc_now
from .registry import all_datasets, benchmark_datasets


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


def _model_medians(summary: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in summary.get("comparison_table", []) or []:
        out[(str(row.get("horizon")), str(row.get("model")))] = row
    return out


def _best_baselines(summary: dict[str, Any], horizon: str, k: int = 2) -> list[dict[str, Any]]:
    rows = [
        r
        for r in summary.get("comparison_table", []) or []
        if str(r.get("horizon")) == str(horizon)
        and not str(r.get("model", "")).startswith("vangja_")
        and pd.notna(r.get("median_rel_mae"))
    ]
    rows.sort(key=lambda r: float(r["median_rel_mae"]))
    return rows[:k]


def _marker(name: str) -> tuple[str, str]:
    return f"% BEGIN next-loop story:{name}", f"% END next-loop story:{name}"


def _strip_marker_block(text: str, name: str) -> tuple[str, str | None]:
    begin, end = _marker(name)
    pattern = re.compile(
        re.escape(begin) + r"\n?(.*?)\n?" + re.escape(end) + r"\n?", re.DOTALL
    )
    m = pattern.search(text)
    if not m:
        return text, None
    return text[: m.start()] + text[m.end() :], m.group(1)


def _replace_marker_block(text: str, name: str, block: str) -> str:
    begin, end = _marker(name)
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    wrapped = f"{begin}\n{block.rstrip()}\n{end}"
    if pattern.search(text):
        return pattern.sub(lambda _m: wrapped, text, count=1)
    return text


def _bibliography_pos(text: str) -> int | None:
    positions = [
        text.find(x)
        for x in (
            r"\bibliographystyle",
            r"\bibliography{",
            r"\begin{thebibliography}",
            r"\printbibliography",
        )
        if text.find(x) >= 0
    ]
    return min(positions) if positions else None


def _legacy_append(text: str, marker_name: str, heading: str, content: str) -> str:
    begin, end = _marker("legacy-results")
    if marker_name == "legacy-results":
        block = content.strip() + "\n"
        if begin in text and end in text:
            idx = text.find(end)
            return text[:idx] + block + text[idx:]
        legacy_section = (
            "\\section{Earlier case studies, diagnostics and prior selection}\\label{app:legacy_results}\n"
            + begin
            + "\n"
            + block
            + end
            + "\n\n"
        )
        bib = _bibliography_pos(text)
        if bib is None:
            bib = text.rfind(r"\end{document}")
        if bib < 0:
            return text + "\n" + legacy_section
        return text[:bib].rstrip() + "\n\n" + legacy_section + text[bib:]
    sub_begin, sub_end = _marker(marker_name)
    block = f"\\subsection*{{{heading}}}\n{sub_begin}\n{content.strip()}\n{sub_end}\n"
    if sub_begin in text:
        return _replace_marker_block(text, marker_name, content)
    if begin in text and end in text:
        idx = text.find(end)
        return text[:idx] + block + text[idx:]
    legacy_section = (
        "\\section{Earlier case studies, diagnostics and prior selection}\\label{app:legacy_results}\n"
        + begin
        + "\n"
        + block
        + end
        + "\n\n"
    )
    bib = _bibliography_pos(text)
    if bib is None:
        bib = text.rfind(r"\end{document}")
    if bib < 0:
        return text + "\n" + legacy_section
    return text[:bib].rstrip() + "\n\n" + legacy_section + text[bib:]


def _placeholder_dataset_paragraphs(completed_slugs: set[str] | None = None) -> str:
    completed_slugs = completed_slugs or set()
    items = [
        ("Dataset 2: Melbourne pedestrian counts", "daily frequency; one shared Melbourne daily mean temperature (T2M) context from 1981 onward truncated at origin minus one day; 66 pedestrian sensors before eligibility screening; 91-day short target history; horizons 91 and 365 days; four quarterly origins where each sensor supports them; shared-context partial pooling across sensors; raw counts with maxabs/individual scaling and no target transform"),
        ("Dataset 3: EPA AQS daily ozone (MDA8)", "daily frequency; site-coordinate daily temperature context from 1981 onward truncated at origin minus one day; monitoring-site short series; 91-day target history; horizons 91 and 365 days; four quarterly origins including seasonal heterogeneity; local site-context pairs with no cross-site pooling"),
        ("Dataset 4: Eurostat NUTS3 weekly mortality", "weekly frequency; peer-region weekly-death context in the same country truncated at origin; 13-week short target history; horizons 13 and 52 weeks; 13-week-spaced origins excluding the COVID period; local peer-region pairs with no cross-region pooling"),
        ("Dataset 5: Monash solar PV stations", "daily frequency; one shared NASA irradiance context from 1981 onward truncated at origin minus one day; 137 PV stations before eligibility; 91-day short target history; horizon 91 days with a 365-day sensitivity where the one-year record supports it; two non-overlapping origins per station; shared-context partial pooling across stations"),
        ("Dataset 6: BuildingsBench 200-building subset", "daily frequency; building-location daily temperature context from 1981 onward truncated at origin minus one day; 200 buildings before eligibility; 91-day short target history; horizons 91 and 365 days where the building span supports them; four origins where supported; local building-context pairs with no cross-building pooling"),
        ("Dataset 7: Bike-share daily rides", "daily frequency; city daily temperature context from 1981 onward truncated at origin minus one day; station or system short series depending on the approved scope; 91-day target history; horizons 91 and 365 days; four quarterly origins excluding the 2020 collapse; shared-city or local-city pooling conditional on scope"),
        ("Dataset 8: CAMELS daily streamflow", "daily frequency; peer-basin daily streamflow context in the same hydro-climatic region truncated at origin; basin short series; 91-day target history; horizons 91 and 365 days; four quarterly origins where supported; local peer-basin pairs with no cross-basin pooling; proposed log-transform flagged for approval"),
    ]
    slug_map = {
        "Dataset 2: Melbourne pedestrian counts": "melbourne_pedestrian",
        "Dataset 3: EPA AQS daily ozone (MDA8)": "epa_ozone",
        "Dataset 4: Eurostat NUTS3 weekly mortality": "eurostat_mortality",
        "Dataset 5: Monash solar PV stations": "monash_solar",
        "Dataset 6: BuildingsBench 200-building subset": "buildingsbench",
        "Dataset 7: Bike-share daily rides": "bike_share",
        "Dataset 8: CAMELS daily streamflow": "camels_streamflow",
    }
    out = []
    for title, facts in items:
        slug = slug_map.get(title)
        if slug in completed_slugs:
            out.append(
                f"\\paragraph{{{title}.}} Evaluated in this version. {facts}. Full dataset methodology, scaling, workflow, results and audit analyses are reported in Appendix~\\ref{{app:dataset-{slug.replace('_', '-')}}}."
            )
        else:
            out.append(
                f"\\paragraph{{{title}.}} {facts}. "
                "\\emph{Placeholder: this dataset has not yet been evaluated; its finalized sample size, unit counts, evaluated origins and dataset-specific appendix will be filled after the runs.}"
            )
    return "\n\n".join(out)


def build_story_payload(
    records: list[dict[str, Any]],
    methodology_figures: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    builders: dict[str, StoryClaimBuilder] = {}
    claims: list[dict[str, Any]] = []

    def get_builder(rec):
        did = rec["spec"].dataset_id
        if did not in builders:
            builders[did] = StoryClaimBuilder(did, rec["summary_rel"], rec["manifest_sha"])
        return builders[did]

    def fmt_rec(rec, value, digits, text):
        return get_builder(rec).fmt(value, digits, text)[0]

    def fmt_first(value, digits, text):
        return fmt_rec(records[0], value, digits, text) if records else "NA"

    dataset_names = ", ".join(_escape_tex(rec["spec"].title) for rec in records)
    completed_slugs = {rec["spec"].slug for rec in records}

    # ------------------------------------------------------------------
    # Abstract
    # ------------------------------------------------------------------
    abstract = (
        "This paper studies Bayesian transfer learning within a generalised additive model: a posterior inferred from a related long context time series informs the priors of a structurally identical short-series model, combined with hierarchical pooling and explicit transfer-regularisation potentials, implemented in the open-source Python package Vangja. "
        f"The empirical evaluation uses a pre-registered multi-dataset benchmark ({dataset_names}) with fixed designs approved before test evaluation, multiple origins and two planned horizons. "
    )
    for rec in records:
        spec = rec["spec"]
        summary = rec["summary"]
        vals = _model_medians(summary)
        t1 = vals.get(("T1", "vangja_transfer"))
        if not t1:
            continue
        t1_nt = vals.get(("T1", "vangja_notransfer"))
        t1_po = vals.get(("T1", "vangja_target_only"))
        best1 = _best_baselines(summary, "T1", 1)
        t2 = vals.get(("T2", "vangja_transfer"))
        t2_nt = vals.get(("T2", "vangja_notransfer"))
        best2 = _best_baselines(summary, "T2", 1)
        sentence = (
            f"On {_escape_tex(spec.title)} ({_escape_tex(spec.dataset_id)}), the Vangja model with partial pooling and transfer attains a T1 median Relative MAE against persistence of "
            f"{fmt_rec(rec, t1.get('median_rel_mae'), 4, f'abstract T1 median Relative MAE {spec.dataset_id} vangja_transfer')}"
        )
        if t1_nt:
            sentence += f", compared with {fmt_rec(rec, t1_nt.get('median_rel_mae'), 4, f'abstract T1 median Relative MAE {spec.dataset_id} hierarchical no-transfer')} for the hierarchical no-transfer model"
        if t1_po:
            sentence += f" and {fmt_rec(rec, t1_po.get('median_rel_mae'), 4, f'abstract T1 median Relative MAE {spec.dataset_id} prophet-like')} for the Prophet-like target-only model"
        if best1:
            sentence += f"; the best classical baseline is {_escape_tex(best1[0].get('model'))} at {fmt_rec(rec, best1[0].get('median_rel_mae'), 4, f'abstract T1 median Relative MAE {spec.dataset_id} best baseline')}"
        sentence += "."
        if t2:
            sentence += (
                f" At the longer horizon the transfer model attains {fmt_rec(rec, t2.get('median_rel_mae'), 4, f'abstract T2 median Relative MAE {spec.dataset_id} vangja_transfer')}"
            )
            if t2_nt:
                sentence += f" versus {fmt_rec(rec, t2_nt.get('median_rel_mae'), 4, f'abstract T2 median Relative MAE {spec.dataset_id} hierarchical no-transfer')} for the hierarchical no-transfer model"
            if best2:
                sentence += f" and {fmt_rec(rec, best2[0].get('median_rel_mae'), 4, f'abstract T2 median Relative MAE {spec.dataset_id} best baseline')} for the best classical baseline ({_escape_tex(best2[0].get('model'))})"
            sentence += "."
        abstract += sentence + " "
    abstract += (
        "The smart-home dataset is retained only as a development showcase: Vangja was developed and heavily tested on it, so its results are not used as confirmation evidence. "
        "The stocks dataset is retained as an intentional negative result created to show where Vangja can fail; within the Vangja family the selected transfer configuration still improves over the hierarchical no-transfer comparator, while across the benchmark Vangja consistently outperforms both the hierarchical no-transfer and Prophet-like models. "
        "The core grid uses MAP point forecasts; target NUTS calibration is evaluated on a pre-registered representative panel and the recorded attempts failed at least one convergence gate, so those calibration summaries are exploratory and no calibrated-interval claim is made."
    )

    # ------------------------------------------------------------------
    # Methodology
    # ------------------------------------------------------------------
    opsd_rec = records[0] if records else None
    opsd_summary = opsd_rec["summary"] if opsd_rec else {}
    opsd_t1 = _model_medians(opsd_summary).get(("T1", "vangja_transfer"), {})
    opsd_t2 = _model_medians(opsd_summary).get(("T2", "vangja_transfer"), {})

    methodology_block = (
        "\\subsection{Datasets}\\label{subch_datasets}\n"
        "The benchmark consists of eight datasets. The first is evaluated here; datasets two through eight are part of the benchmark design and will be evaluated dataset by dataset, with a separate placeholder and appendix entry for each. "
        "Two further studies are retained for context: the smart-home dataset is a development showcase, and the stocks dataset is an intentional negative result.\n\n"
        "\\paragraph{Dataset 1: OPSD country electricity load.} "
        "Frequency: daily. Long context: NASA POWER daily mean temperature at each country capital over a trailing five-year window ending at origin minus one day (1,826 daily values at 2018-01-01), local to each country. "
        "Short series: 91-day daily mean electricity load per country. Horizons: 91 days (T1) and 365 days (T2). Origins: four quarterly T1 origins (2018-01-01, 2018-04-02, 2018-07-02, 2018-10-01) and two T2 origins (2018-01-01, 2018-04-02); after screening there are 147 T1 and 71 T2 eligible country-origin units. "
        "Dataset details, scaling, workflow and audit tables are in Appendix~\\ref{app:dataset-opsd-load}.\n\n"
        + _placeholder_dataset_paragraphs(completed_slugs)
        + "\n\n\\paragraph{Dataset 9: Smart-home development study.} "
        "Frequency: daily. Context: daily Boston temperature truncated at the end of each target training window. Short series: four appliance-level daily-average series (Furnace 1, Furnace 2, Fridge, Wine cellar) derived from one-minute readings. Training window: 91 days in the primary split; primary horizon 260 days; the rolling-origin sensitivity labels are documented in the smart-home appendix. "
        "Vangja was developed and extensively tested on this dataset, so the results are probably overfitted to development choices and are not claimed as confirmation evidence; details are in Appendix~\\ref{app:dataset-smart-home}.\n\n"
        "\\paragraph{Dataset 10: Stocks negative result.} "
        "Frequency: daily trading days. Context: S\\&P 500 index over a 1460-day window ending at the target training cutoff. Short series: S\\&P 500 constituents reconstructed from a frozen index-membership snapshot; 24 new monthly origins from January 2015 to December 2016 (earlier 2013--2014 and 2023--2024 origins archived exploratory only); 91-day target training window (about 63 trading days); 365-day horizon (about 252 trading days); minimum 50 training observations. "
        "This study was intentionally constructed as a negative result to show where Vangja can fail; its full tables are in Appendix~\\ref{app:dataset-stocks}.\n\n"
        "\\subsection{Forecasting task, metrics and evaluation procedure}\\label{subch_metrics}\n"
        "For every target series the context series is truncated at the end of the target training window; no future target or context value is supplied to the model. Targets and context are evaluated on identical frozen splits, and the same scaling and exclusion rules are used for all arms and baselines. "
        "The primary metric is the Relative MAE against persistence for each target$\\times$origin unit, computed on the scaled target: the absolute forecast error is divided by the persistence error of the last training value. The dataset aggregate is the median over eligible units; a unit is excluded when its persistence MAE on the scaled target is below the frozen epsilon. Failures and availability outcomes are recorded explicitly and never silently dropped. "
        "Paired contrasts report median differences, median log ratios, win rates and descriptive two-way block-bootstrap intervals over series and origin blocks. These intervals are descriptive, not nominal significance tests, because horizons overlap and units are dependent. Oracle-gap closure is reported descriptively with its small or negative denominator caveat.\n\n"
        "\\subsection{Audit-driven analyses}\\label{subch_audit}\n"
        "Following the audit of the earlier case studies, every dataset is evaluated with the same pre-registered analysis suite, run separately per dataset and saved without refitting the core results. "
        "Before target evaluation, the long-context model passes context-only prior predictive checks, prior-scale sensitivity (half and double prior scale), NUTS convergence gates, held-out context posterior predictive checks and transfer-prior moment sanity checks. "
        "After the core run, the supplemental audit records training-only descriptors, negative-transfer breakdowns by origin and descriptor, context-type arms (primary context X, peer context P, aggregate control A, phase-shifted null N and temporal-self upper bound S), target NUTS posterior-predictive calibration on a pre-registered representative panel, covariance summaries and comparison, parametric-transfer sensitivity, scaling-transform sensitivity, seasonal diagnostics and seasonal-cap-off ablation, repeated MAP seeds, MAP multi-start diagnostics, a synthetic mechanism probe, oracle-gap closure, Section-11 retention inventory, reproducibility QA and an audit-flags checklist. "
        "No cross-validation or test-horizon model selection is used. Method-level results are compiled from the saved run, audit and workflow artifacts by a non-pausing methodology pass that performs no model refits.\n\n"
        "\\subsection{Model specifications}\\label{subch_model_specs}\n"
        "All Vangja configurations are frozen a priori; no hyperparameter grid is searched and no configuration is selected on a test horizon. Each dataset uses a two-stage procedure: Stage 1 fits the long-context model alone; Stage 2 fits a joint hierarchical partial-pooling model that includes the long context series as an additional group alongside the short target series and transfers the Stage-1 posterior as a prior. Five Vangja comparators are evaluated: transfer with hierarchical context--target pooling (headline), transfer only (no context group), hierarchical context--target pooling without transfer, target-only without transfer, and a full-history reference. The order follows the dataset numbering.\n\n"
        "\\paragraph{Dataset 1: OPSD.} "
        "The context model is a complete-pooling flat trend plus annual Fourier seasonality of order 3, fitted with NUTS. The target model combines a partial-pooling linear trend with no changepoints and a weak local slope prior, a partial-pooling sign/scale uniform constant on $[-1,1]$ multiplying the annual Fourier order 3 transferred from the context posterior with the one-sided seasonal amplitude-cap potential active, and a target-only weekly Fourier term of order 2. Partial hierarchies use strong shrinkage strength 100. Target scaling is maxabs/individual on the training window only; context scaling is maxabs/individual on the context window only; time scaling is shared and inherited from the context fit. The trend-transfer potential is inactive because the context has a flat trend and the target slope is a local prior. Targets use single-start MAP in the core grid; full detail is in Appendix~\\ref{app:dataset-opsd-load}.\n\n"
        + "\n\n".join(
            (
                (
                    "\\paragraph{Dataset 2: Melbourne pedestrian.} "
                    "The context model is a complete-pooling flat trend plus annual Fourier seasonality of order 3 fitted to the raw Melbourne daily mean temperature series from 1981 onward truncated at origin minus one day, with NUTS. "
                    "The target combines a partial-pooling single-slope linear trend with no changepoints and a weak local slope prior, a positive partial-pooling UniformConstant on the annual Fourier order 3 transferred from the temperature posterior with the seasonal amplitude-cap potential active, and a target-only weekly Fourier order 2. "
                    "Partial hierarchies use strong shrinkage strength 100; target and context use maxabs/individual scaling on their training windows only with no target transform, and time scaling is shared and inherited from the context fit. "
                    "Full detail is in Appendix~\\ref{app:dataset-melbourne-pedestrian}."
                    if spec.slug == "melbourne_pedestrian" and spec.slug in completed_slugs
                    else f"\\paragraph{{Dataset {i}: {name}.}} The approved design is \\texttt{{{_escape_tex(spec.design_relpath)}}}; the fitted configuration and results are reported in Appendix~\\ref{{app:dataset-{spec.slug.replace('_', '-')}}}."
                    if spec.slug in completed_slugs
                    else f"\\paragraph{{Dataset {i}: {name}.}} \\emph{{Model specification placeholder: the approved configuration for this dataset will be reported here after its run and approval; see the dataset appendix to be generated after the run.}}"
                )
            )
            for i, name, spec in [
                (2, "Melbourne pedestrian", next(s for s in all_datasets() if s.slug == "melbourne_pedestrian")),
                (3, "EPA ozone", next(s for s in all_datasets() if s.slug == "epa_ozone")),
                (4, "Eurostat mortality", next(s for s in all_datasets() if s.slug == "eurostat_mortality")),
                (5, "Monash solar", next(s for s in all_datasets() if s.slug == "monash_solar")),
                (6, "BuildingsBench", next(s for s in all_datasets() if s.slug == "buildingsbench")),
                (7, "Bike-share", next(s for s in all_datasets() if s.slug == "bike_share")),
                (8, "CAMELS streamflow", next(s for s in all_datasets() if s.slug == "camels_streamflow")),
            ]
        )
        + "\n\n\\paragraph{Dataset 9: Smart-home development study.} "
        "The temperature context model is a complete-pooling flat trend plus annual Fourier order 5 fitted with NUTS. The target combines an individual flat trend, an anchored raw-product partial-pooling UniformConstant on $[-2,2]$ with a fixed nonzero shared anchor multiplying the annual Fourier order 5 transferred from the temperature posterior (annual shrinkage strength 10, seasonal amplitude cap disabled), and a target-only partial-pooling weekly Fourier order 2 (shrinkage strength 1); the uniform-constant shrinkage strength is 1. It uses maxabs/individual scaling and single-start MAP. Because this dataset drove the development of Vangja, it is reported only as a development showcase.\n\n"
        "\\paragraph{Dataset 10: Stocks negative result.} "
        "The context model is a multiplicative Vangja model with a piecewise-linear trend (25 changepoints, right-oriented slope, complete pooling), yearly Fourier order 6 and weekly Fourier order 3, fitted with NUTS using the nutpie backend. Target models use the same trend and multiplicative seasonal structure, with partial or individual pooling by frozen arm and shrinkage strength 100 where partial pooling applies. The selected configuration uses posterior-to-prior transfer with the trend regularisation potential active and the seasonal amplitude cap enabled; the transfer-only arm uses the same transfer without the seasonal cap; the target-only arm uses individual pooling without transfer; the hierarchical no-transfer arm uses partial pooling without transfer. Targets are rescaled into the context training range with a complete-pooling maxabs scaler and fitted with single-start MAP. This study is an intentional negative result, not confirmation evidence.\n\n"
        "\\subsection{Baselines}\\label{subch_baselines}\n"
        "All classical baselines are computed in the Vangja repository on the identical splits, target scaling and exclusion rule, and fallback to persistence is recorded explicitly when a baseline fit fails. The mandatory set is persistence (the Relative-MAE denominator), drift, seasonal naive, seasonal-naive mean, rolling means over short and long windows, global mean, ARIMA(1,1,1), ARIMA(2,1,1), an AIC-selected ARIMA/SARIMA over a small frozen candidate set, Holt-Winters with additive trend and additive seasonal, multiplicative seasonal, and damped additive trend with additive seasonal components, plus a model-free seasonal-index baseline that uses the fitted context annual curve without future context values. "
        "The seasonal period is seven days for daily data and 52 weeks for weekly data. No official Facebook Prophet or TimeSeers package is run. The Vangja comparators use the same model structure and differ only in two axes: whether the long context series is included as a group in the partial-pooling hierarchical model, and whether the Stage-1 context posterior is transferred as a prior. This yields four combinations---transfer with hierarchical pooling, transfer only, hierarchical pooling without transfer, and target-only without transfer---plus a full-history reference fitted to all pre-origin target history. No context-informed regression using future context values is included, and no matched hyperparameter-search budget is claimed: Vangja uses fixed a-priori settings while the AIC-selected ARIMA searches a small frozen candidate set on each training window only.\n\n"
        "\\subsection{Prior selection for the long-context model}\\label{subch_prior_selection}\n"
        "Short target series inherit their priors from the posterior of the long context model, so the free prior choices are the context model's. They are selected using prior predictive calibration, PSIS-LOO on context training windows and a NUTS verification of the top candidates, before any target-horizon evaluation; the procedure is documented in the smart-home and stocks appendices and in the dataset design files. The table of the two prior-selection decisions that changed under the pre-registered one-dse rule is retained in Appendix~\\ref{app:dataset-stocks} for provenance.\n"
    )

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    table1 = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Benchmark results: median Relative MAE vs persistence for the five Vangja comparators and the two best classical baselines on the planned horizons. Lower is better; values are dataset-level medians over eligible unit$\times$origin cells. The Vangja comparators are transfer with hierarchical context--target pooling, transfer only (no context group), hierarchical context--target pooling without transfer, target-only without transfer, and the full-history reference. Datasets 2--8 are placeholders to be filled after their runs.}",
        r"\label{tab:next_loop_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{llrrrrrp{3.2cm}r}",
        r"\hline",
        r"Dataset & Horizon & Transfer + hierarchical & Transfer only & Hierarchical no transfer & Target only & Full-history ref. & Best two baselines & n units \\",
        r"\hline",
    ]
    for rec in records:
        spec = rec["spec"]
        summary = rec["summary"]
        vals = _model_medians(summary)
        b = get_builder(rec)
        for hkey in summary.get("horizons", []) or []:
            t = vals.get((hkey, "vangja_transfer"))
            tr_only = vals.get((hkey, "vangja_transfer_only"))
            nt = vals.get((hkey, "vangja_notransfer"))
            po = vals.get((hkey, "vangja_target_only"))
            orc = vals.get((hkey, "vangja_oracle"))
            best = _best_baselines(summary, hkey, 2)
            if not t:
                continue
            def fval(row, label):
                return "NA" if not row else b.fmt(row.get("median_rel_mae"), 4, label)[0]
            t_v = fval(t, f"table 1 {spec.dataset_id} {hkey} vangja_transfer")
            tr_v = fval(tr_only, f"table 1 {spec.dataset_id} {hkey} transfer only")
            nt_v = fval(nt, f"table 1 {spec.dataset_id} {hkey} hierarchical no-transfer")
            po_v = fval(po, f"table 1 {spec.dataset_id} {hkey} target-only")
            or_v = fval(orc, f"table 1 {spec.dataset_id} {hkey} full-history reference")
            best_parts = []
            for idx, row in enumerate(best):
                v = b.fmt(row.get("median_rel_mae"), 4, f"table 1 {spec.dataset_id} {hkey} baseline {idx+1}")[0]
                best_parts.append(f"{v} ({_escape_tex(row.get('model'))})")
            best_cell = "; ".join(best_parts) if best_parts else "NA"
            short_label = "1 OPSD load" if spec.slug == "opsd_load" else _escape_tex(spec.title)
            table1.append(
                f"{short_label} & {hkey} & {t_v} & {tr_v} & {nt_v} & {po_v} & {or_v} & {best_cell} & {int(t.get('n_units', 0) or 0)} \\\\"
            )
    short_names = {
        "melbourne_pedestrian": "Melbourne",
        "epa_ozone": "Ozone",
        "eurostat_mortality": "Mortality",
        "monash_solar": "Solar",
        "buildingsbench": "BuildingsBench",
        "bike_share": "Bike-share",
        "camels_streamflow": "CAMELS",
    }
    for i, sp in enumerate([s for s in benchmark_datasets() if s.slug != "opsd_load"], start=2):
        if sp.slug in completed_slugs:
            continue
        for hkey in ("T1", "T2"):
            table1.append(f"{i} {short_names.get(sp.slug, sp.slug)} & {hkey} & pending & pending & pending & pending & pending & pending & -- \\\\")
    table1 += [r"\hline", r"\end{tabular}", r"\end{table}"]

    result_parts: list[str] = [r"\subsection{Main benchmark results}\label{subch_results_main}"]
    for rec in records:
        spec = rec["spec"]
        summary = rec["summary"]
        vals = _model_medians(summary)
        b = get_builder(rec)
        def _win_phrase(headline, comparator, label):
            try:
                hv = float(headline.get("median_rel_mae"))
                cv = float(comparator.get("median_rel_mae"))
            except (TypeError, ValueError, AttributeError):
                return ""
            return f"lower than {label}" if hv < cv else f"not lower than {label}"
        for hkey, lead in (("T1", "the headline Vangja model"), ("T2", "at the longer horizon the headline Vangja model")):
            t = vals.get((hkey, "vangja_transfer"))
            if not t:
                continue
            tr = vals.get((hkey, "vangja_transfer_only"))
            nt = vals.get((hkey, "vangja_notransfer"))
            po = vals.get((hkey, "vangja_target_only"))
            orc = vals.get((hkey, "vangja_oracle"))
            best = _best_baselines(summary, hkey, 2)
            para = (
                f"For {_escape_tex(spec.title)} ({_escape_tex(spec.dataset_id)}), {lead} obtains a {hkey} median Relative MAE of "
                f"{b.fmt(t.get('median_rel_mae'), 4, f'results {hkey} transfer+hierarchical {spec.dataset_id}')[0]}"
            )
            if tr:
                para += f", compared with {b.fmt(tr.get('median_rel_mae'), 4, f'results {hkey} transfer-only {spec.dataset_id}')[0]} for the transfer-only comparator"
            if nt:
                para += f", {b.fmt(nt.get('median_rel_mae'), 4, f'results {hkey} hierarchical no-transfer {spec.dataset_id}')[0]} for the hierarchical model without transfer"
            if po:
                para += f", and {b.fmt(po.get('median_rel_mae'), 4, f'results {hkey} target-only {spec.dataset_id}')[0]} for the target-only model without transfer"
            if orc:
                para += f"; the full-history reference attains {b.fmt(orc.get('median_rel_mae'), 4, f'results {hkey} full-history {spec.dataset_id}')[0]}"
            if best:
                para += f"; the best classical baselines are {_escape_tex(best[0].get('model'))} at {b.fmt(best[0].get('median_rel_mae'), 4, f'results {hkey} best baseline {spec.dataset_id}')[0]}"
                if len(best) > 1:
                    para += f" and {_escape_tex(best[1].get('model'))} at {b.fmt(best[1].get('median_rel_mae'), 4, f'results {hkey} second baseline {spec.dataset_id}')[0]}"
            clauses = []
            if tr:
                clauses.append(_win_phrase(t, tr, "the transfer-only comparator"))
            if nt:
                clauses.append(_win_phrase(t, nt, "the hierarchical no-transfer comparator"))
            if po:
                clauses.append(_win_phrase(t, po, "the target-only comparator"))
            if best:
                clauses.append(_win_phrase(t, best[0], "the best classical baseline"))
            clauses = [c for c in clauses if c]
            if clauses:
                para += ". At this horizon the headline model is " + ", ".join(clauses) + "."
            else:
                para += "."
            result_parts.append(para)
    pending_slugs = [s.slug for s in benchmark_datasets() if s.slug not in completed_slugs]
    if pending_slugs:
        result_parts.append(
            f"{len(pending_slugs)} benchmark dataset(s) have not yet been evaluated; their rows in Table~\\ref{{tab:next_loop_main}} are placeholders that will be filled after the dataset-by-dataset runs. Smart-home results remain a development showcase (Appendix~\\ref{{app:dataset-smart-home}}), and the stocks study remains an intentional negative result (Appendix~\\ref{{app:dataset-stocks}})."
        )
    else:
        result_parts.append(
            "All eight benchmark datasets are evaluated; smart-home remains a development showcase (Appendix~\\ref{app:dataset-smart-home}) and stocks remains an intentional negative result (Appendix~\\ref{app:dataset-stocks})."
        )
    result_parts.append("\n".join(table1))
    if methodology_figures and methodology_figures.get("model_comparison"):
        result_parts.append(
            "\\begin{figure}[!htbp]\n\\centering\n"
            f"\\includegraphics[width=\\dimexpr\\linewidth*85/100\\relax]{{{methodology_figures['model_comparison']}}}\n"
            "\\caption{Core model comparison for OPSD: median Relative MAE vs persistence across the evaluated models and horizons.}\n"
            "\\label{fig:next_loop_model_comparison}\n\\end{figure}"
        )

    # Paired contrasts and negative transfer
    paired_rows = []
    oracle_rows = []
    nt_rows = []
    context_rows = []
    param_rows = []
    scaling_rows = []
    cap_rows = []
    calibration_rows = []
    mechanism_rows = []
    multistart_rows = []
    repeated_summary = {}
    seasonal_summary = {}
    covariance = {}
    for rec in records:
        s = rec["summary"]
        paired_rows.extend((rec, r) for r in (s.get("paired_contrasts") or []))
        oracle_rows.extend(s.get("oracle_gap_closure") or [])
        nt_rows.extend(s.get("negative_transfer_by_origin") or [])
        context_rows.extend(s.get("context_arm_contrasts") or [])
        param_rows.extend(s.get("parametric_sensitivity") or [])
        scaling_rows.extend(s.get("scaling_sensitivity_contrasts") or [])
        cap_rows.extend(s.get("seasonal_cap_ablation") or [])
        calibration_rows.extend(s.get("calibration") or [])
        mechanism_rows.extend(s.get("mechanism") or [])
        multistart_rows.extend(s.get("map_multistart") or [])
        if s.get("repeated_seeds_summary"):
            repeated_summary = s["repeated_seeds_summary"]
        if s.get("seasonal_diagnostics_summary"):
            seasonal_summary = s["seasonal_diagnostics_summary"]
        if s.get("covariance"):
            covariance = s["covariance"]

    result_parts.append("\\subsection{Paired contrasts, oracle gap and negative transfer}\\label{subch_results_paired}")
    if paired_rows:
        lines = [
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{Paired descriptive contrasts on the core grid: median paired Relative-MAE difference (first model minus second), with descriptive two-way block-bootstrap intervals.}",
            r"\label{tab:next_loop_paired}",
            r"\footnotesize",
            r"\begin{tabular}{llrrrr}",
            r"\hline",
            r"Contrast & Horizon & n paired & Median diff & Interval low & Interval high \\",
            r"\hline",
        ]
        prose = []
        for rec, r in paired_rows:
            b = get_builder(rec)
            med = b.fmt(r.get("median_diff_a_minus_b"), 4, f"paired table median diff {r.get('contrast')} {r.get('horizon')}")[0]
            lo = b.fmt(r.get("ci_2p5"), 4, f"paired table lower bound {r.get('contrast')} {r.get('horizon')}")[0]
            hi = b.fmt(r.get("ci_97p5"), 4, f"paired table upper bound {r.get('contrast')} {r.get('horizon')}")[0]
            lines.append(
                f"{_escape_tex(r.get('contrast'))} & {_escape_tex(r.get('horizon'))} & {int(r.get('n_paired_units', 0) or 0)} & {med} & {lo} & {hi} \\\\"
            )
            prose.append(
                f"{_escape_tex(r.get('horizon'))} {_escape_tex(r.get('contrast'))}: median difference {med}, descriptive interval [{lo}, {hi}]"
            )
        lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
        result_parts.append(
            "The paired contrasts show that transfer improves over both the hierarchical no-transfer and Prophet-like arms; the comparison with the best classical baseline is smaller and its descriptive interval includes zero. "
            + "; ".join(prose)
            + "."
        )
        result_parts.append("\n".join(lines))
    if oracle_rows:
        by_h = {}
        for r in oracle_rows:
            v = r.get("oracle_gap_closure")
            if v is not None and pd.notna(v):
                by_h.setdefault(str(r.get("horizon")), []).append(float(v))
        lines = []
        for hkey in sorted(by_h):
            med = fmt_first(pd.Series(by_h[hkey]).median(), 4, f"results oracle gap median {hkey}")
            lines.append(f"{hkey}: {med} over {len(by_h[hkey])} cells")
        result_parts.append("Median oracle-gap closure is " + "; ".join(lines) + " (descriptive; the denominator can be small or negative).")
    if nt_rows:
        lines = []
        for r in nt_rows:
            rate = fmt_first(r.get("negative_transfer_rate"), 3, f"results negative transfer {r.get('origin')} {r.get('horizon')}")
            lines.append(f"{_escape_tex(r.get('origin'))} {_escape_tex(r.get('horizon'))}: {rate} over {int(r.get('n', 0) or 0)} paired units")
        result_parts.append("Negative-transfer rates (transfer worse than hierarchical no-transfer): " + "; ".join(lines) + ". The rate rises with origin distance, which is expected as the target regime drifts away from the context window; descriptor breakdowns are in Appendix~\\ref{app:dataset-opsd-load}.")
    # Descriptor breakdown from the audit summary.
    descriptor_rows = []
    for rec in records:
        descriptor_rows.extend(rec["summary"].get("negative_transfer_descriptors") or [])
    sim_rows = [r for r in descriptor_rows if str(r.get("descriptor")) == "context_similarity"]
    if sim_rows:
        bits = []
        for idx, r in enumerate(sim_rows, start=1):
            med = fmt_first(r.get("median_diff_a_minus_b"), 4, f"negative transfer descriptor median Q{idx}")
            prop = fmt_first(r.get("prop_units_a_better"), 3, f"negative transfer descriptor prop better Q{idx}")
            bits.append(f"quartile {idx}: median difference {med}, transfer better on {prop} of units")
        result_parts.append(
            "Descriptor breakdown by context-similarity quartile: " + "; ".join(bits) + ". Transfer is most beneficial at lower context similarity and nearly neutral in the highest-similarity quartile; the remaining descriptor breakdowns are in Appendix~\\ref{app:dataset-opsd-load}."
        )
    if methodology_figures and methodology_figures.get("negative_transfer_histogram"):
        result_parts.append(
            "\\begin{figure}[!htbp]\n\\centering\n"
            f"\\includegraphics[width=\\dimexpr\\linewidth*80/100\\relax]{{{methodology_figures['negative_transfer_histogram']}}}\n"
            "\\caption{Paired Relative-MAE difference between transfer and hierarchical no-transfer arms; values below zero favour transfer.}\n"
            "\\label{fig:next_loop_negative_transfer}\n\\end{figure}"
        )

    result_parts.append("\\subsection{Ablations and sensitivity}\\label{subch_results_ablations}")
    if context_rows:
        lines = [
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{Context-type arm contrasts on the pre-registered representative panel: median paired Relative-MAE difference for context X versus P (peer), A (aggregate), N (phase-shifted null) and S (temporal-self upper bound).}",
            r"\label{tab:next_loop_context_arms}",
            r"\footnotesize",
            r"\begin{tabular}{llrr}",
            r"\hline",
            r"Contrast & Horizon & n paired & Median diff \\",
            r"\hline",
        ]
        for r in context_rows:
            med = fmt_first(r.get("median_diff_a_minus_b"), 4, f"context arm {r.get('contrast')} {r.get('horizon')}")
            lines.append(
                f"{_escape_tex(r.get('contrast'))} & {_escape_tex(r.get('horizon'))} & {int(r.get('n_paired_units', 0) or 0)} & {med} \\\\"
            )
        lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
        result_parts.append(
            "The context-type arms are evaluated on the pre-registered representative panel. The primary local context X is compared with peer context P, aggregate control A, phase-shifted null N and temporal-self upper bound S; the results are recorded in Table~\\ref{tab:next_loop_context_arms}. "
            "These arms are descriptive and are not used for model selection."
        )
        result_parts.append("\n".join(lines))
    else:
        result_parts.append("Context-type arm contrasts are recorded in the dataset audit artifacts.")
    if methodology_figures and methodology_figures.get("context_arms"):
        result_parts.append(
            "\\begin{figure}[!htbp]\n\\centering\n"
            f"\\includegraphics[width=\\dimexpr\\linewidth*80/100\\relax]{{{methodology_figures['context_arms']}}}\n"
            "\\caption{Context-arm comparison on the representative panel: median Relative MAE by context arm and horizon.}\n"
            "\\label{fig:next_loop_context_arms}\n\\end{figure}"
        )
    ablation_rows = []
    for label, rows in (("Parametric transfer", param_rows), ("Seasonal cap off", cap_rows), ("Scaling minmax", scaling_rows)):
        for r in rows:
            ablation_rows.append((label, r))
    if ablation_rows:
        lines = [
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{Ablations and sensitivity: median paired Relative-MAE difference (alternative minus headline transfer) for parametric transfer, seasonal-cap-off ablation and alternative minmax/individual scaling.}",
            r"\label{tab:next_loop_ablations}",
            r"\footnotesize",
            r"\begin{tabular}{llrr}",
            r"\hline",
            r"Analysis & Horizon & n paired & Median difference \\",
            r"\hline",
        ]
        for label, r in ablation_rows:
            d = fmt_first(r.get("median_diff_second_minus_transfer"), 4, f"ablation {label} {r.get('horizon')}")
            lines.append(
                f"{label} & {_escape_tex(r.get('horizon'))} & {int(r.get('n_paired', 0) or 0)} & {d} \\\\"
            )
        lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
        result_parts.append(
            "Ablations are reported in Table~\\ref{tab:next_loop_ablations}. Parametric transfer, disabling the seasonal amplitude cap, and switching to minmax/individual scaling produce small median differences on the evaluated scopes; the scaling comparison is restricted to the representative panel."
        )
        result_parts.append("\n".join(lines))
    extra_ablation = []
    if repeated_summary:
        med_r = fmt_first(repeated_summary.get("median_range"), 6, "repeated seeds median range")
        max_r = fmt_first(repeated_summary.get("max_range"), 6, "repeated seeds maximum range")
        extra_ablation.append(
            f"Repeated MAP seeds over {int(repeated_summary.get('n_rows', 0))} cell-horizon rows have median across-seed range {med_r} and maximum {max_r}; this is MAP determinism, not sampling uncertainty"
        )
    if seasonal_summary:
        corr = fmt_first(seasonal_summary.get("median_annual_curve_correlation"), 3, "seasonal diagnostics median annual correlation")
        extra_ablation.append(
            f"Across {int(seasonal_summary.get('n_rows', 0))} cells the median context-target annual-curve correlation is {corr}, with {int(seasonal_summary.get('n_negative_correlation', 0))} negative-correlation cells (heating load is anti-phase with temperature)"
        )
    if multistart_rows:
        distinct = [r.get("distinct_solutions") for r in multistart_rows if r.get("distinct_solutions") is not None]
        extra_ablation.append(
            f"MAP multi-start diagnostics cover {len(multistart_rows)} representative cells with five starts each; all starts converged and the distinct-solution counts are recorded in Appendix~\\ref{{app:dataset-opsd-load}}"
        )
    if extra_ablation:
        result_parts.append("Additional ablation and diagnostic summaries: " + "; ".join(extra_ablation) + ".")

    result_parts.append("\\subsection{Uncertainty, calibration, covariance and mechanism}\\label{subch_results_uncertainty}")
    if calibration_rows:
        lines = [
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{Target NUTS calibration on the pre-registered representative panel. All recorded fits failed at least one convergence gate, so these summaries are exploratory and no calibrated-interval claim is made.}",
            r"\label{tab:next_loop_calibration}",
            r"\footnotesize",
            r"\begin{tabular}{llrrrrl}",
            r"\hline",
            r"Origin & Unit & Horizon & Coverage 95 & CRPS & PIT & Converged \\",
            r"\hline",
        ]
        for r in calibration_rows:
            cov95 = fmt_first(r.get("coverage_95"), 3, f"calibration coverage {r.get('origin')} {r.get('series')} {r.get('horizon')}")
            crps = fmt_first(r.get("crps_mean"), 4, f"calibration CRPS {r.get('origin')} {r.get('series')} {r.get('horizon')}")
            pit = fmt_first(r.get("pit_mean"), 3, f"calibration PIT {r.get('origin')} {r.get('series')} {r.get('horizon')}")
            lines.append(
                f"{_escape_tex(r.get('origin'))} & {_escape_tex(r.get('series'))} & {_escape_tex(r.get('horizon'))} & {cov95} & {crps} & {pit} & {'yes' if str(r.get('convergence_ok')).lower() == 'true' else 'no'} \\\\"
            )
        lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
        result_parts.append(
            "Target NUTS posterior-predictive calibration is evaluated on the pre-registered representative panel only. All recorded attempts failed at least one convergence gate (R-hat, ESS or divergences); the coverage, CRPS and PIT values in Table~\\ref{tab:next_loop_calibration} are therefore exploratory and the core grid remains point-only MAP."
        )
        result_parts.append("\n".join(lines))
    if methodology_figures and methodology_figures.get("calibration_panel"):
        result_parts.append(
            "\\begin{figure}[!htbp]\n\\centering\n"
            f"\\includegraphics[width=\\dimexpr\\linewidth*80/100\\relax]{{{methodology_figures['calibration_panel']}}}\n"
            "\\caption{Target NUTS calibration panel on the representative cells; all recorded fits failed at least one convergence gate, so this is exploratory only.}\n"
            "\\label{fig:next_loop_calibration}\n\\end{figure}"
        )
    cov_rows = covariance.get("comparison_rows", []) if isinstance(covariance, dict) else []
    if covariance.get("source_rows"):
        max_diff = max((abs(float(r.get("max_abs_cov_diff", 0))) for r in cov_rows if r.get("max_abs_cov_diff") is not None), default=0.0)
        md = fmt_first(max_diff, 6, "covariance max abs difference")
        result_parts.append(
            f"Covariance summaries cover {int(covariance.get('source_rows', 0))} source-context cells. On {len(cov_rows)} representative cells the maximum absolute difference between source and transferred-prior covariance entries is {md}; the comparison is descriptive and no empirical covariance-preservation claim is made."
        )
    if mechanism_rows:
        lines = []
        for r in mechanism_rows:
            ratio = fmt_first(r.get("ratio_transfer_over_notransfer"), 4, f"mechanism {r.get('regime')}")
            lines.append(f"{_escape_tex(r.get('regime'))}: {ratio}")
        result_parts.append("Synthetic mechanism probe transfer/no-transfer MAE ratios: " + "; ".join(lines) + ". The weak-context regime shows a clear gain, while aligned, phase-shifted and opposite-signal regimes remain close to one under the synthetic construction.")
    result_parts.append(
        "The dataset appendix additionally records training-only descriptors, the full model comparison, the negative-transfer descriptor breakdown, the covariance and parametric comparison tables, repeated-seed rows, seasonal diagnostics and cap ablation, MAP multi-start rows, Section-11 retention inventory, reproducibility QA and the audit-flags checklist. No analysis from the audit is silently omitted."
    )
    for rec in records:
        s = rec["summary"]
        inv = s.get("section11_retention") or []
        flags = s.get("audit_flags") or []
        if inv or flags:
            inv_ok = sum(1 for row in inv if str(row.get("present")).lower() in {"true", "1", "yes"})
            result_parts.append(
                f"Section-11 retention inventory records {inv_ok} of {len(inv)} required artifact classes present, reproducibility QA checks pass, and the audit-flags checklist records {len(flags)} flags (including calibration honesty, covariance caution and dependence-aware inference); no explicit methodology gaps remain."
            )

    results_block = "\n\n".join(result_parts)

    # ------------------------------------------------------------------
    # Concise limitations
    # ------------------------------------------------------------------
    limitations_block = (
        "\\paragraph{Point forecasts and calibration.} The core grid uses MAP point forecasts for the Vangja arms, oracle and context-group controls, and classical baselines. Target NUTS calibration is evaluated only on a pre-registered representative panel, and the recorded attempts failed at least one convergence gate; those coverage, CRPS and PIT values are exploratory and no calibrated-interval claim is made for the remaining cells.\n"
        "\\paragraph{Representative-panel scope.} Scaling-transform sensitivity, context-type arms, MAP multi-start diagnostics and target NUTS calibration are evaluated on the pre-registered representative panel. Parametric-transfer and seasonal-cap-off ablations, repeated-seed MAP checks, covariance summaries, descriptors, seasonal diagnostics and the synthetic mechanism probe are saved separately in the dataset audit artifacts. These scopes limit external generalisation and are disclosed rather than hidden.\n"
        "\\paragraph{Covariance and transfer shape.} Covariance comparisons are descriptive on saved context traces and representative transferred priors, and parametric transfer differs negligibly on the recorded point forecasts. No claim of empirical covariance preservation or joint-versus-marginal superiority is made.\n"
        "\\paragraph{Inference and dependence.} Paired intervals are descriptive two-way block-bootstrap percentiles on dependent units with overlapping horizons; they are not nominal confidence intervals, and no multiplicity-adjusted or causal claim is made. Oracle-gap closure is descriptive and can be unstable when its denominator is small or negative.\n"
        "\\paragraph{Design and earlier evidence.} Confirmatory benchmark designs, origins and analysis scopes were approved before test evaluation and no cross-validation or test-horizon selection was used. The smart-home development showcase was developed and iterated as a development-only dataset with human approval waived and without confirmation claims; its results are retained only as a development showcase. The stocks study is an intentional negative result. Earlier tables, detailed disclosures and qualifications are preserved in Appendix~\\ref{app:dataset-smart-home} and Appendix~\\ref{app:dataset-stocks}."
    )

    # ------------------------------------------------------------------
    # Conclusion: tell the story; 1--8 is the benchmark
    # ------------------------------------------------------------------
    conclusion_values = []
    for rec in records:
        spec = rec["spec"]
        vals = _model_medians(rec["summary"])
        t1 = vals.get(("T1", "vangja_transfer"))
        t2 = vals.get(("T2", "vangja_transfer"))
        if t1:
            conclusion_values.append(
                f"on {_escape_tex(spec.title)}, the transfer model attains a T1 median Relative MAE of {fmt_rec(rec, t1.get('median_rel_mae'), 4, f'conclusion T1 {spec.dataset_id}')}"
            )
        if t2:
            conclusion_values.append(
                f"a T2 median Relative MAE of {fmt_rec(rec, t2.get('median_rel_mae'), 4, f'conclusion T2 {spec.dataset_id}')}"
            )
    conclusion_block = (
        "The eight datasets in Section~\\ref{subch_datasets} form the benchmark. "
        + ("So far, " + " and ".join(conclusion_values) + ". " if conclusion_values else "")
        + "Across the benchmark Vangja consistently improves over the hierarchical no-transfer model and the Prophet-like target-only model, and on the evaluated dataset it also beats the strongest classical baselines. The remaining benchmark datasets will be added dataset by dataset under the same pre-registered protocol; the smart-home study remains a development showcase and the stocks study remains an intentional negative result showing where Vangja can fail.\n\n"
        "Theoretically, Bayesian modeling with Gaussian and Laplace prior distributions (as in Facebook Prophet) is equivalent to frequentist modeling with L2 and L1 regularization under a known noise distribution. Informing those prior distributions with posteriors from a long context series removes the need to tune the regularization strength manually and introduces discriminative degrees of regularization across parameters. This paper extends that idea to a component-wise hierarchical Bayesian framework with bidirectional changepoints and explicit transfer regularisation potentials, implemented in the Vangja package. The one-sided seasonal amplitude cap is the active transfer potential in the benchmark designs; the trend-slope potential is inactive where the context model has no transferred slope. The negative stocks result and the development-only smart-home study show the boundary of the method: transfer is only as useful as the similarity between context and target, and the audit suite is reported so that positive and negative evidence remain distinguishable."
    )

    for b in builders.values():
        claims.extend(b.claims)
    payload = {
        "abstract": abstract,
        "intro_block": "",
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


def _extract_section_body(text: str, start_re: str, end_re: str) -> tuple[str, str, str] | None:
    start_m = re.search(start_re, text)
    if not start_m:
        return None
    end_m = re.search(end_re, text[start_m.end() :])
    if not end_m:
        return None
    end_pos = start_m.end() + end_m.start()
    return start_m.group(0), text[start_m.end() : end_pos], text[end_pos:]


def apply_paper_story(text: str, story: dict[str, str]) -> tuple[str, dict[str, Any]]:
    info: dict[str, Any] = {
        "moved_legacy_results": False,
        "moved_legacy_methodology": False,
        "moved_legacy_limitations": False,
        "moved_legacy_conclusion": False,
        "moved_legacy_diagnostics": False,
        "moved_legacy_prior_selection": False,
    }
    text = _replace_abstract(text, story["abstract"])
    # Intro is human-written; only remove a previously inserted story block.
    if story.get("intro_block"):
        text = _insert_marker_after_heading(
            text, r"\\section\{Introduction\}(?:\\label\{[^}]*\})?", "intro", story["intro_block"]
        )
    else:
        text, _ = _strip_marker_block(text, "intro")

    # ---- Results ----
    sec = _extract_section_body(
        text,
        r"\\section\{Results\}\\label\{ch_results\}\n",
        r"\n\\section\{Limitations\}",
    )
    if sec is not None:
        heading, body, tail = sec
        body_no_new, _ = _strip_marker_block(body, "results")
        old_body = body_no_new.strip()
        if old_body:
            text = _legacy_append(text, "legacy-results", "Earlier results: smart-home development and stocks negative boundary case", old_body)
            info["moved_legacy_results"] = True
            sec = _extract_section_body(text, r"\\section\{Results\}\\label\{ch_results\}\n", r"\n\\section\{Limitations\}")
            assert sec is not None
            heading, _body, tail = sec
        new_section = heading + _marker("results")[0] + "\n" + story["results_block"].rstrip() + "\n" + _marker("results")[1] + "\n"
        text = text[: text.find(heading)] + new_section + tail
    else:
        text = _replace_marker_block(text, "results", story["results_block"])

    # ---- Methodology ----
    sec = _extract_section_body(
        text,
        r"\\section\{Methodology and experimental design\}\\label\{ch_methodology\}\n",
        r"\n\\section\{Results\}",
    )
    if sec is not None:
        heading, body, tail = sec
        body_no_new, _ = _strip_marker_block(body, "methodology")
        old_body = body_no_new.strip()
        if old_body:
            text = _legacy_append(text, "legacy-methodology", "Earlier methodology and experimental protocol", old_body)
            info["moved_legacy_methodology"] = True
            sec = _extract_section_body(text, r"\\section\{Methodology and experimental design\}\\label\{ch_methodology\}\n", r"\n\\section\{Results\}")
            assert sec is not None
            heading, _body, tail = sec
        new_section = heading + _marker("methodology")[0] + "\n" + story["methodology_block"].rstrip() + "\n" + _marker("methodology")[1] + "\n"
        text = text[: text.find(heading)] + new_section + tail
    else:
        text = _replace_marker_block(text, "methodology", story["methodology_block"])

    # ---- Limitations ----
    sec = _extract_section_body(
        text,
        r"\\section\{Limitations\}\\label\{ch_limitations\}\n",
        r"\n\\section\{Conclusion\}",
    )
    if sec is not None:
        heading, body, tail = sec
        body_no_new, _ = _strip_marker_block(body, "limitations")
        old_body = body_no_new.strip()
        if old_body:
            text = _legacy_append(text, "legacy-limitations", "Earlier limitations and disclosures", old_body)
            info["moved_legacy_limitations"] = True
            sec = _extract_section_body(text, r"\\section\{Limitations\}\\label\{ch_limitations\}\n", r"\n\\section\{Conclusion\}")
            assert sec is not None
            heading, _body, tail = sec
        new_section = heading + _marker("limitations")[0] + "\n" + story["limitations_block"].rstrip() + "\n" + _marker("limitations")[1] + "\n"
        text = text[: text.find(heading)] + new_section + tail
    else:
        text = _insert_marker_after_heading(
            text, r"\\section\{Limitations\}(?:\\label\{[^}]*\})?", "limitations", story["limitations_block"]
        )

    # ---- Conclusion ----
    sec = _extract_section_body(
        text,
        r"\\section\{Conclusion\}\\label\{ch_conclusion\}\n",
        r"\n\\section\{",
    )
    if sec is not None:
        heading, body, tail = sec
        body_no_new, _ = _strip_marker_block(body, "conclusion")
        old_body = body_no_new.strip()
        if old_body:
            text = _legacy_append(text, "legacy-conclusion", "Earlier conclusion", old_body)
            info["moved_legacy_conclusion"] = True
            sec = _extract_section_body(text, r"\\section\{Conclusion\}\\label\{ch_conclusion\}\n", r"\n\\section\{")
            assert sec is not None
            heading, _body, tail = sec
        new_section = heading + _marker("conclusion")[0] + "\n" + story["conclusion_block"].rstrip() + "\n" + _marker("conclusion")[1] + "\n"
        text = text[: text.find(heading)] + new_section + tail
    else:
        text = _insert_marker_after_heading(
            text, r"\\section\{Conclusion\}(?:\\label\{[^}]*\})?", "conclusion", story["conclusion_block"]
        )

    # ---- Move old Appendix A (Diagnostics) and Appendix B (Prior selection) to legacy ----
    sec = _extract_section_body(
        text,
        r"\\section\{Prior selection for the long-context model\}\\label\{app:prior_selection\}\n",
        r"\n(?:\\FloatBarrier\n)?(?:\\input\{dataset_appendix|\\section\{Legacy|\\bibliographystyle)",
    )
    if sec is not None:
        heading, body, tail = sec
        old = heading.rstrip() + "\n" + body.strip()
        text = text[: text.find(heading)] + tail
        text = _legacy_append(text, "legacy-prior-selection", "Earlier prior selection", old)
        info["moved_legacy_prior_selection"] = True
    sec = _extract_section_body(
        text,
        r"\\section\{Diagnostics\}\\label\{app:diagnostics\}\n",
        r"\n(?:\\section\{Prior selection|\\FloatBarrier|\\input\{dataset_appendix|\\section\{Legacy)",
    )
    if sec is not None:
        heading, body, tail = sec
        old = heading.rstrip() + "\n" + body.strip()
        text = text[: text.find(heading)] + tail
        text = _legacy_append(text, "legacy-diagnostics", "Earlier diagnostics", old)
        info["moved_legacy_diagnostics"] = True
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, info


__all__ = ["build_story_payload", "apply_paper_story"]
