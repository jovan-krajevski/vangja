"""Generate the paper tables and the results section from committed artifacts.

The only writer of ``paper/main/generated/`` and ``paper/jss/generated/``.
Reads the per-unit CSVs from the frozen study runs (never the legacy tables),
applies the protocol metric, and emits LaTeX. When the artifacts are absent it
writes an explicit "pending" placeholder instead of an invented number.

Usage:
    uv run python paper/generate_tables.py
    uv run python paper/generate_tables.py --check   # exit 1 if anything is pending
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SMART = ROOT / "fixed_case_studies" / "smart_home" / "results"
STOCKS = ROOT / "fixed_case_studies" / "stocks" / "results"


def load_units(result_dir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in result_dir.rglob("units_*.csv")]
    if not frames:
        return pd.DataFrame()
    units = pd.concat(frames, ignore_index=True)
    if "seed" in units.columns and units["seed"].nunique() > 1:
        keep = [c for c in ["series", "origin", "config", "stage", "excluded"] if c in units.columns]
        mean_cols = [c for c in ["mae", "rmse", "mape", "mae_scaled", "persistence_mae_scaled"] if c in units.columns]
        units = units.groupby(keep, as_index=False, dropna=False)[mean_cols].mean()
        units["rel_mae"] = units["mae_scaled"] / units["persistence_mae_scaled"]
        units.loc[units["excluded"], "rel_mae"] = np.nan
    return units


def summarise(units: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if units.empty:
        return pd.DataFrame()
    for config, g in units.groupby("config"):
        vals = g["rel_mae"].dropna()
        if vals.empty:
            continue
        rows.append(
            {
                "model": config,
                "median": float(vals.median()),
                "mean": float(vals.mean()),
                "q1": float(vals.quantile(0.25)),
                "q3": float(vals.quantile(0.75)),
                "prop_below_1": float((vals < 1).mean()),
                "units": int(len(vals)),
            }
        )
    return pd.DataFrame(rows).sort_values("median")


def latex_table(summary: pd.DataFrame, caption: str, label: str) -> str:
    if summary.empty:
        return "%s\n" % pending(caption, "no verified artifacts yet")
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\hline",
        "Model & Median & Mean & IQR & share $<1$ \\\\",
        "\\hline",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"\\texttt{{{r['model']}}} & {r['median']:.3f} & {r['mean']:.3f} & "
            f"[{r['q1']:.3f}, {r['q3']:.3f}] & {r['prop_below_1']:.0%} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def pending(name: str, reason: str) -> str:
    return "\\begin{tabular}{l}\n\\hline\n\\emph{%s: pending. %s} \\\\\n\\hline\n\\end{tabular}\n" % (name, reason)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 when a generated file is still pending")
    args = ap.parse_args()

    out_main = ROOT / "paper" / "main" / "generated"
    out_jss = ROOT / "paper" / "jss" / "generated"
    out_main.mkdir(parents=True, exist_ok=True)
    out_jss.mkdir(parents=True, exist_ok=True)

    smart = load_units(SMART)
    stocks = load_units(STOCKS)
    smart_summary = summarise(smart)
    stocks_dev = summarise(stocks[stocks["stage"] == "development"]) if not stocks.empty else pd.DataFrame()
    stocks_conf = summarise(stocks[stocks["stage"] == "confirmation"]) if not stocks.empty else pd.DataFrame()
    pending_any = smart_summary.empty and stocks_dev.empty and stocks_conf.empty

    (out_main / "smart_home_best.tex").write_text(
        latex_table(smart_summary, "smart-home median Relative MAE", "tab:smart_home_best")
    )
    (out_main / "stocks_best.tex").write_text(
        latex_table(stocks_conf if not stocks_conf.empty else stocks_dev, "stocks median Relative MAE", "tab:stocks_best")
    )
    (out_main / "stocks_development.tex").write_text(
        latex_table(stocks_dev, "stocks development median Relative MAE", "tab:stocks_dev")
    )
    for name in ["smart_home_ablation.tex", "smart_home_ablation_impact.tex", "stocks_ablation.tex", "stocks_ablation_impact.tex"]:
        (out_main / name).write_text(
            pending(name, "the ablation matrix is generated once the full study matrix runs")
            if pending_any
            else latex_table(pd.DataFrame(), name, name)
        )

    section = []
    if pending_any:
        section.append(
            "\\begin{quote}\\emph{Results pending.} Run the pipeline full profile, then "
            "\\texttt{uv run python paper/generate\\_tables.py}.\\end{quote}"
        )
    else:
        if not smart_summary.empty:
            section += [
                "\\paragraph{Smart home.} Median Relative MAE vs persistence (retrospective development data).",
                "\\input{generated/smart_home_best.tex}",
                "",
            ]
        if not stocks_dev.empty or not stocks_conf.empty:
            stage = "confirmation" if not stocks_conf.empty else "development"
            section += [
                f"\\paragraph{{Stocks ({stage}).}} Median Relative MAE vs persistence.",
                "\\input{generated/stocks_best.tex}",
                "",
            ]
    (out_main / "results_section.tex").write_text("\n".join(section).strip() + "\n")

    benchmark = []
    if smart_summary.empty and stocks_conf.empty:
        benchmark.append("\\begin{quote}\\emph{Benchmark pending.}\\end{quote}")
    else:
        if not smart_summary.empty:
            (out_jss / "smart_home_table.tex").write_text(
                latex_table(smart_summary, "smart-home benchmark", "tab:jss_smart")
            )
            benchmark.append("\\input{generated/smart_home_table.tex}")
        if not stocks_conf.empty:
            (out_jss / "stocks_table.tex").write_text(
                latex_table(stocks_conf, "stocks benchmark", "tab:jss_stocks")
            )
            benchmark.append("\\input{generated/stocks_table.tex}")
    (out_jss / "jss_benchmark.tex").write_text("\n".join(benchmark) + "\n")

    prior_dir = ROOT / "fixed_case_studies" / "prior_selection" / "results_prior_selection"
    prior_lines = []
    for csv in sorted(prior_dir.glob("loo_*.csv")):
        try:
            table = pd.read_csv(csv)
        except Exception:
            continue
        if table.empty:
            continue
        best = table.sort_values("elpd", ascending=False).iloc[0]
        param = csv.stem.replace("loo_", "")
        prior_lines.append(
            f"\\texttt{{{param}}} & \\texttt{{{best['name']}}} & {best['elpd']:.1f} & {best.get('dse', float('nan')):.1f} \\\\"
        )
    if prior_lines:
        prior_tex = [
            "\\begin{tabular}{llrr}",
            "\\hline",
            "Context hyperparameter & selected candidate & elpd & dse \\\\",
            "\\hline",
            *prior_lines,
            "\\hline",
            "\\end{tabular}",
        ]
    else:
        prior_tex = [
            "\\emph{Prior-selection evidence pending. Run "
            "\\texttt{fixed\\_case\\_studies/prior\\_selection/run.py}.}"
        ]
    (out_main / "prior_selection.tex").write_text("\n".join(prior_tex) + "\n")

    print(f"smart_home: {len(smart_summary)} models; stocks dev: {len(stocks_dev)}; stocks confirmation: {len(stocks_conf)}")
    if args.check and pending_any:
        raise SystemExit("generated tables are still pending: run the pipeline first")


if __name__ == "__main__":
    main()
