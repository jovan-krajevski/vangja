"""Report for the stocks case study.

    python fixed_case_studies/stocks/05_report.py

Aggregates every artifact bundle written by ``02_run_development.py``,
``03_run_confirmation.py`` and ``04_run_baselines.py``:

* the primary aggregate — median Relative MAE vs persistence across
  target x origin units — per stage and configuration;
* mean, IQR, proportion of units below 1, exclusions and failed fits;
* the frozen finalist comparison (``SELECTED_CONFIG`` vs ``no_transfer``)
  with the two-way block bootstrap of protocol §9;
* the selected configuration against the best classical baseline on the
  same stage.

Context series never enter an aggregate (asserted, protocol P0-12).
Development and confirmation are reported separately and never pooled.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from fixed_case_studies import baselines, common
from fixed_case_studies.stocks import config as cfg
from fixed_case_studies.stocks.runner import RESULTS_ROOT


def markdown_table(df: pd.DataFrame) -> str:
    """Tiny markdown table writer (avoids the optional `tabulate` dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def describe(name: str) -> str:
    if name in cfg.CONFIGS:
        return cfg.CONFIGS[name].description
    return baselines.BASELINE_DESCRIPTIONS.get(name, "")


def collect_units(root: Path) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in root.rglob("units_*.csv")]
    if not frames:
        raise SystemExit("No unit CSVs found; run the pipeline first.")
    units = pd.concat(frames, ignore_index=True)
    # Average repeated seeds per unit before forming Relative MAE.
    keep = ["series", "origin", "config", "stage", "excluded"]
    mean_cols = ["mae", "rmse", "mape", "mae_scaled", "persistence_mae_scaled"]
    mean_cols = [c for c in mean_cols if c in units.columns]
    if "seed" in units.columns and units["seed"].nunique() > 1:
        units = units.groupby(keep, as_index=False, dropna=False)[mean_cols].mean()
        units["rel_mae"] = units["mae_scaled"] / units["persistence_mae_scaled"]
        units.loc[units["excluded"], "rel_mae"] = np.nan
    return units


def failure_counts(root: Path) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in root.rglob("failures.csv")]
    if not frames:
        return pd.DataFrame(columns=["stage", "origin", "config", "n_failures"])
    f = pd.concat(frames, ignore_index=True)
    return (
        f.groupby(["stage", "origin", "config"], as_index=False)
        .size()
        .rename(columns={"size": "n_failures"})
    )


def main() -> None:
    out_dir = RESULTS_ROOT / "report"
    out_dir.mkdir(parents=True, exist_ok=True)

    units = collect_units(RESULTS_ROOT)
    context_leaks = set(units["series"]) & common.CONTEXT_SERIES
    if context_leaks:
        raise SystemExit(f"Context series found in target aggregates: {context_leaks}")

    failures = failure_counts(RESULTS_ROOT)

    rows = []
    for (stage, config_name), g in units.groupby(["stage", "config"]):
        agg = common.aggregate_rel_mae(g)
        frows = failures[
            (failures["stage"] == stage) & (failures["config"] == config_name)
        ]
        rows.append(
            {
                "stage": stage,
                "config": config_name,
                **agg,
                "n_failures": int(frows["n_failures"].sum()) if not frows.empty else 0,
                "description": describe(config_name),
            }
        )
    aggregates = pd.DataFrame(rows).sort_values(["stage", "median"])
    units.to_csv(out_dir / "units_all.csv", index=False)
    aggregates.to_csv(out_dir / "aggregate_by_config.csv", index=False)
    failures.to_csv(out_dir / "failures_by_cell.csv", index=False)

    for stage in ["development", "confirmation"]:
        stage_units = units[units["stage"] == stage]
        if stage_units.empty:
            continue
        paired, summary = common.paired_transfer_comparison(
            stage_units, cfg.SELECTED_CONFIG, "no_transfer"
        )
        paired.to_csv(out_dir / f"paired_{stage}.csv", index=False)
        common.save_json(out_dir / f"paired_{stage}.json", summary)

    # Selected configuration vs best classical baseline, per stage.
    lines = []
    for stage in ["development", "confirmation"]:
        s = aggregates[aggregates["stage"] == stage]
        if s.empty:
            continue
        baselines_rows = s[~s["config"].isin(cfg.CONFIGS)]
        selected = s[s["config"] == cfg.SELECTED_CONFIG]
        best_base = (
            baselines_rows.sort_values("median").iloc[0] if not baselines_rows.empty else None
        )
        lines.append(f"## {stage}")
        if selected.empty:
            lines.append(f"- {cfg.SELECTED_CONFIG}: no units yet")
        else:
            row = selected.iloc[0]
            lines.append(
                f"- {cfg.SELECTED_CONFIG}: median Relative MAE {row['median']:.3f} "
                f"(n={int(row['n_units'])}, below 1: {row['prop_below_1']:.0%}, "
                f"failures={int(row['n_failures'])})"
            )
        if best_base is not None:
            lines.append(
                f"- best classical baseline: {best_base['config']} "
                f"({best_base['median']:.3f})"
            )
        else:
            lines.append("- classical baselines: not run yet")

    report_md = "\n".join(
        [
            "# Stocks — quick report",
            "",
            "Primary metric: median Relative MAE vs persistence across target x origin",
            "units (< 1 beats persistence). Development and confirmation are separate",
            "and never pooled. Full tables: `aggregate_by_config.csv`.",
            "",
            *lines,
            "",
            "## All configurations",
            "",
            markdown_table(
                aggregates[
                    [
                        "stage",
                        "config",
                        "median",
                        "mean",
                        "q1",
                        "q3",
                        "prop_below_1",
                        "n_units",
                        "n_excluded",
                        "n_failures",
                    ]
                ]
            ),
            "",
        ]
    )
    (out_dir / "SUMMARY.md").write_text(report_md)
    print(report_md)
    print(f"\nReport written to {out_dir}")


if __name__ == "__main__":
    main()
