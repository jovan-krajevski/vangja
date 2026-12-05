"""One-number-per-model dashboard: PROGRESS.md.

The paper will report a full evaluation section; while the study is running we
still want a single glance at "is vangja beating the classical baselines?".
This script scans the frozen-result directories of both case studies and writes
one markdown table per study with **one metric per model** — the primary
protocol metric, median Relative MAE vs persistence across target x origin
units (< 1 beats persistence).

It is generated, never hand-edited: run it after every pipeline stage.

    uv run python fixed_case_studies/leaderboard.py            # writes PROGRESS.md
    uv run python fixed_case_studies/leaderboard.py --out /tmp/p.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fixed_case_studies import common  # noqa: E402
SMART_HOME_RESULTS = ROOT / "fixed_case_studies" / "smart_home" / "results"
STOCKS_RESULTS = ROOT / "fixed_case_studies" / "stocks" / "results"


def load_units(result_dir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in result_dir.rglob("units_*.csv")]
    if not frames:
        return pd.DataFrame()
    units = pd.concat(frames, ignore_index=True)
    if "seed" in units.columns and units["seed"].nunique() > 1:
        keep = ["series", "origin", "config", "stage", "excluded"]
        keep = [c for c in keep if c in units.columns]
        mean_cols = [
            "mae", "rmse", "mape", "mae_scaled", "persistence_mae_scaled"
        ]
        mean_cols = [c for c in mean_cols if c in units.columns]
        units = units.groupby(keep, as_index=False, dropna=False)[mean_cols].mean()
        units["rel_mae"] = units["mae_scaled"] / units["persistence_mae_scaled"]
        units.loc[units["excluded"], "rel_mae"] = np.nan
    return units


def failure_counts(result_dir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in result_dir.rglob("failures.csv")]
    if not frames:
        return pd.DataFrame(columns=["origin", "config", "n_failures"])
    f = pd.concat(frames, ignore_index=True)
    return (
        f.groupby(["stage", "origin", "config"], as_index=False)
        .size()
        .rename(columns={"size": "n_failures"})
    )


def table_for(units: pd.DataFrame, failures: pd.DataFrame, label: str) -> list[str]:
    if units.empty:
        return [f"_{label}: no results yet._", ""]
    rows = []
    for config, g in units.groupby("config"):
        agg = common.aggregate_rel_mae(g)
        failures_n = int(
            failures.loc[failures["config"] == config, "n_failures"].sum()
        ) if not failures.empty else 0
        rows.append(
            {
                "model": config,
                "median_rel_mae": agg["median"],
                "units": agg["n_units"],
                "below_1": agg["prop_below_1"],
                "failures": failures_n,
            }
        )
    table = pd.DataFrame(rows).sort_values("median_rel_mae")
    lines = [
        f"**{label}**",
        "",
        "| model | median Rel. MAE vs persistence | units | share < 1 | failed cells |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| `{r['model']}` | {r['median_rel_mae']:.3f} | {int(r['units'])} | "
            f"{r['below_1']:.0%} | {int(r['failures'])} |"
        )
    lines.append("")
    return lines


def is_evidence_manifest(payload: object) -> bool:
    """Whether a pipeline manifest proves that stages actually ran.

    ``--dry-run`` manifests are plans: the runner records them with
    ``dry_run: true`` and ``ok: false``, so they are never evidence. Manifests
    written before that rule (2026-12-05) instead claim ``ok: true`` with an
    empty ``outputs`` map and every stage status ``dry-run``; they are refused
    on the stage statuses as well, so the historical false greens cannot come
    back through the dashboard.
    """
    if not isinstance(payload, dict):
        return False
    if payload.get("dry_run") is True or payload.get("status") == "dry_run":
        return False
    if payload.get("ok") is not True:
        return False
    stages = payload.get("stages")
    if not isinstance(stages, list) or not stages:
        return False
    if all(isinstance(s, dict) and s.get("status") == "dry-run" for s in stages):
        return False
    return True


def last_pipeline_lines() -> list[str]:
    """Progress from the newest *evidence* pipeline manifest.

    ``--dry-run`` plans are skipped: PROGRESS.md must never advertise a plan as
    the last green run. Manifests that fail to parse are skipped too, and the
    dashboard says when newer plans were ignored.
    """
    runs = sorted((ROOT / "fixed_case_studies" / "results" / "pipeline").glob("*/manifest.json"))
    if not runs:
        return ["_No pipeline run yet. Start with `run_pipeline.py --study all --profile full`._", ""]
    parsed: list[tuple[Path, dict]] = []
    for path in runs:
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            parsed.append((path, payload))
    evidence = [(path, payload) for path, payload in parsed if is_evidence_manifest(payload)]
    if not evidence:
        return [
            "_No real pipeline run yet. `--dry-run` plans are recorded but are never "
            "evidence. Start with `run_pipeline.py --study all --profile full`._",
            "",
        ]
    path, payload = evidence[-1]
    selected = path
    newer_non_evidence = [
        candidate for candidate, candidate_payload in parsed
        if candidate > selected and not is_evidence_manifest(candidate_payload)
    ]
    lines = [
        f"**Last pipeline run** `{payload.get('run_id', path.parent.name)}` "
        f"(profile `{payload.get('profile')}`, commit `{str(payload.get('commit', ''))[:12]}`, "
        f"ok={payload.get('ok')})",
        "",
        "| study | stage | status | exit | elapsed s |",
        "|---|---|---|---:|---:|",
    ]
    for stage in payload.get("stages", []):
        lines.append(
            f"| {stage.get('study')} | `{stage.get('stage')}` | {stage.get('status')} | "
            f"{stage.get('exit_code', '—')} | {stage.get('elapsed_seconds', '—')} |"
        )
    if newer_non_evidence:
        lines += [
            "",
            "_Newer non-evidence manifests (`--dry-run` plans) are ignored: a plan is "
            "not evidence that a stage ran._",
        ]
    lines.append("")
    return lines


def data_hash_line() -> str:
    bits = []
    for name, path in [
        ("smart_home", ROOT / "fixed_case_studies" / "smart_home" / "data_sha256.json"),
        ("stocks", ROOT / "fixed_case_studies" / "stocks" / "data_sha256.json"),
    ]:
        if path.exists():
            payload = json.loads(path.read_text())
            digest = common.sha256_bytes(json.dumps(payload.get("files", {}), sort_keys=True).encode())
            bits.append(f"{name} data manifest `{digest[:12]}…`")
        else:
            bits.append(f"{name} data: **not fetched**")
    return "; ".join(bits)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "PROGRESS.md")
    args = ap.parse_args()

    smart = load_units(SMART_HOME_RESULTS)
    stocks = load_units(STOCKS_RESULTS)
    smart_failures = failure_counts(SMART_HOME_RESULTS)
    stocks_failures = failure_counts(STOCKS_RESULTS)

    lines = [
        "# Vangja — progress dashboard",
        "",
        "> Generated by `fixed_case_studies/leaderboard.py`; do not hand-edit.",
        "> One number per model: **median Relative MAE vs persistence** across",
        "> target x origin units. `< 1` beats persistence; `< best baseline` is the",
        "> claim the paper will have to defend with the full tables.",
        "",
        f"- generated: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- commit: `{common.commit_sha(ROOT)}`",
        f"- data: {data_hash_line()}",
        "",
        *last_pipeline_lines(),
        "## Smart home (retrospective 2016; development evidence only)",
        "",
    ]
    lines += table_for(smart, smart_failures, "all configurations and baselines")

    lines += [
        "## Stocks",
        "",
        "| stage | model | median Rel. MAE | units | share < 1 | failed cells |",
        "|---|---|---:|---:|---:|---:|",
    ]
    if stocks.empty:
        lines.append("| — | _no results yet_ | — | — | — | — |")
    else:
        for (stage, config), g in stocks.groupby(["stage", "config"]):
            agg = common.aggregate_rel_mae(g)
            failures_n = int(
                stocks_failures.loc[
                    (stocks_failures["config"] == config)
                    & (stocks_failures["stage"] == stage),
                    "n_failures",
                ].sum()
            ) if not stocks_failures.empty else 0
            lines.append(
                f"| {stage} | `{config}` | {agg['median']:.3f} | {agg['n_units']} | "
                f"{agg['prop_below_1']:.0%} | {failures_n} |"
            )
    lines += [
        "",
        "## Where the detailed tables live",
        "",
        "- Smart home: `fixed_case_studies/smart_home/results/report/`",
        "- Stocks: `fixed_case_studies/stocks/results/report/SUMMARY.md`",
        "- Pipeline runs and manifests: `.pi/artifacts/` and `fixed_case_studies/results/`",
        "",
    ]
    args.out.write_text("\n".join(lines))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
