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


def is_dry_run_manifest(payload: object) -> bool:
    """Whether a pipeline manifest is a ``--dry-run`` plan, not a run.

    New manifests say so directly (``dry_run: true`` / ``status: "dry_run"``).
    Manifests written before that rule (2026-12-05) omitted both but recorded
    every stage as ``dry-run``; with a warm ``pipeline_state.json`` they can
    also contain ``finished`` records marked ``skipped``. Any manifest whose
    stages include a dry-run and executed nothing is a plan.
    """
    if not isinstance(payload, dict):
        return False
    if payload.get("dry_run") is True or payload.get("status") == "dry_run":
        return True
    stages = payload.get("stages")
    if not isinstance(stages, list) or not stages or not all(isinstance(s, dict) for s in stages):
        return False
    return any(s.get("status") == "dry-run" for s in stages) and all(
        s.get("status") == "dry-run" or s.get("skipped") is True for s in stages
    )


def executed_any_stage(payload: object) -> bool:
    """Whether at least one stage actually ran in this invocation.

    A resume whose every stage was already finished has records with
    ``skipped: true``; it is a legitimate manifest but not evidence that this
    invocation did any work, so the dashboard must not present it as the last
    run.
    """
    if not isinstance(payload, dict):
        return False
    stages = payload.get("stages")
    if not isinstance(stages, list):
        return False
    return any(
        isinstance(stage, dict)
        and stage.get("skipped") is not True
        and stage.get("status") in {"finished", "failed", "timed_out"}
        for stage in stages
    )


def is_evidence_manifest(payload: object) -> bool:
    """Whether a manifest proves that a real run executed and succeeded.

    ``--dry-run`` plans and no-op resumes are never evidence; a failed real run
    is a real run but not evidence of success. Consumers that want "the last
    real invocation" (including a failure) should use :func:`is_dry_run_manifest`
    and :func:`executed_any_stage` directly.
    """
    return (
        isinstance(payload, dict)
        and not is_dry_run_manifest(payload)
        and executed_any_stage(payload)
        and payload.get("ok") is True
    )


def run_recency(item: tuple[Path, dict]) -> tuple[str, str]:
    """Ordering key for pipeline runs: manifest time first, run id as a tie-break.

    A run id is free text, so the directory name is not chronology. B-04b ran
    the prerequisite fetch (``t012-fetch``, started 2026-12-08T00:44) before the
    96-cell confirmation (``t012-confirmation``, 03:11); sorting by name put the
    fetch last, so the dashboard advertised it as "the last pipeline run" and
    never showed the confirmation stages. Manifests already record when they
    ran, so order by that. A manifest without a timestamp (an older runner, a
    hand-written plan) keys as ``""`` and therefore sorts before timestamped
    runs; among manifests that all lack timestamps the historical name order is
    preserved.
    """
    path, payload = item
    stamp = payload.get("finished_at") or payload.get("started_at")
    if not isinstance(stamp, str):
        stamp = ""
    return (stamp, path.name)


def last_pipeline_lines() -> list[str]:
    """Progress from the newest real pipeline invocation.

    A ``--dry-run`` plan or a no-op resume executes no stage and never replaces
    the last real invocation. A newer *failed* real run is shown as failed
    rather than hidden behind an older green; unreadable manifests are named.
    """
    runs = sorted((ROOT / "fixed_case_studies" / "results" / "pipeline").glob("*/manifest.json"))
    if not runs:
        return ["_No pipeline run yet. Start with `run_pipeline.py --study all --profile full`._", ""]
    parsed: list[tuple[Path, dict]] = []
    unreadable: list[Path] = []
    for path in runs:
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            unreadable.append(path)
            continue
        stages = payload.get("stages") if isinstance(payload, dict) else None
        if isinstance(stages, list) and all(isinstance(stage, dict) for stage in stages):
            parsed.append((path, payload))
        else:
            # No stage list, or a stage that is not an object: fail closed and
            # disclose it instead of rendering a partially malformed manifest.
            unreadable.append(path)
    ordered = sorted(parsed, key=run_recency)
    real = [
        (position, path, payload)
        for position, (path, payload) in enumerate(ordered)
        if not is_dry_run_manifest(payload) and executed_any_stage(payload)
    ]
    if not real:
        return [
            "_No real pipeline run yet. `--dry-run` plans and no-op resumes execute "
            "nothing and are never evidence. Start with `run_pipeline.py --study "
            "all --profile full`._",
            "",
        ]
    position, path, payload = real[-1]
    selected = path
    newer_plans = [
        candidate for candidate, candidate_payload in ordered[position + 1:]
        if is_dry_run_manifest(candidate_payload)
    ]
    newer_noops = [
        candidate for candidate, candidate_payload in ordered[position + 1:]
        if not is_dry_run_manifest(candidate_payload)
        and not executed_any_stage(candidate_payload)
    ]
    newer_unreadable = [candidate for candidate in unreadable if candidate > selected]
    lines = [
        f"**Last pipeline run** `{payload.get('run_id', path.parent.name)}` "
        f"(profile `{payload.get('profile')}`, commit `{str(payload.get('commit', ''))[:12]}`, "
        f"ok={payload.get('ok')})",
        "",
        "| study | stage | status | exit | elapsed s |",
        "|---|---|---|---:|---:|",
    ]
    for stage in payload.get("stages", []):
        skipped = stage.get("skipped") is True
        status = "skipped" if skipped else stage.get("status")
        exit_code = "—" if skipped else stage.get("exit_code", "—")
        elapsed = "—" if skipped else stage.get("elapsed_seconds", "—")
        lines.append(
            f"| {stage.get('study')} | `{stage.get('stage')}` | {status} | "
            f"{exit_code} | {elapsed} |"
        )
    if newer_plans or newer_noops:
        lines += [
            "",
            "_Newer runs that executed no stage are ignored: a `--dry-run` plan, "
            "a resume with every stage already finished, or a `--stages` filter that "
            "matched no stage is not evidence that a stage ran._",
        ]
    if newer_unreadable:
        names = ", ".join(f"`{candidate.parent.name}`" for candidate in newer_unreadable)
        lines += ["", f"_Unreadable newer manifest(s) ignored: {names}._"]
    lines.append("")
    return lines


def data_hash_line() -> str:
    bits = []
    # ``common.record_sidecars(TICKERS_PATH)`` writes the stocks manifest next
    # to the tickers directory, the same rule the smart-home fetch uses for
    # its data directory. Looking one level too high printed "not fetched"
    # for a fully fetched study.
    for name, path in [
        ("smart_home", ROOT / "fixed_case_studies" / "smart_home" / "data_sha256.json"),
        ("stocks", ROOT / "fixed_case_studies" / "stocks" / "data" / "data_sha256.json"),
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
