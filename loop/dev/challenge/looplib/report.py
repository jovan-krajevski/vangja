"""Standalone report generation for challenge specs and runs."""

from __future__ import annotations

import datetime as _dt
from typing import Any

from .artifacts import (
    load_top_state,
    write_json,
    write_reports,
    write_summary_markdown,
)
from .paths import REPORTS, relative_to_root
from .specs import discover_specs, spec_summary


def _timestamp() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")


def generate_status_report(area: str | None = None) -> dict[str, Any]:
    specs = discover_specs()
    if area:
        specs = [s for s in specs if s.area == area]
    run_id = f"report-{_timestamp()}"
    report_path = REPORTS / f"challenge_report_{run_id}.md"
    lines = [
        "# Challenge status report",
        "",
        f"- **created:** {_dt.datetime.now(_dt.UTC).isoformat()}",
        f"- **area filter:** {area or 'all'}",
        "- **git policy:** read-only report; no commit and no push",
        "",
        "## Specs",
        "",
        "| spec_id | title | status | rev | manual | probes | validation |",
        "|---|---|---|---:|---|---:|---|",
    ]
    summary_items = []
    for spec in specs:
        meta = spec_summary(spec)
        summary_items.append(meta)
        validation = (
            "ok"
            if not meta["validation_findings"]
            else "; ".join(meta["validation_findings"]).replace("|", "/")
        )
        lines.append(
            f"| `{spec.spec_id}` | {spec.title.replace('|', '/')} | "
            f"{spec.status} | {spec.revision} | "
            f"{'yes' if spec.manual else 'no'} | {len(spec.probes)} | {validation} |"
        )
    lines.extend(
        [
            "",
            "## Manual dataset/model queue",
            "",
            "- Dataset steps are started individually with `/loop/dev/challenge/dataset <dataset-id>`.",
            "- Model cases are started individually with `/loop/dev/challenge/model <case-id> [--full]`.",
            "- `run_all` never invokes these cases.",
            "",
        ]
    )
    top = load_top_state()
    if top:
        lines.extend(
            [
                "## Latest run",
                "",
                f"- run_id: `{top.get('run_id')}`",
                f"- mode: `{top.get('mode')}`",
                f"- status: `{top.get('status')}`",
                f"- report: `{top.get('report_path')}`",
                f"- summary: `{top.get('summary_path')}`",
                "",
            ]
        )
        for item in top.get("queue", []):
            lines.append(
                f"- `{item.get('spec_id')}`: {item.get('status')} "
                f"(attempts={item.get('attempts', 0)})"
            )
    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "report_path": relative_to_root(report_path),
        "area": area,
        "spec_count": len(specs),
        "specs": summary_items,
        "latest_run": top or None,
        "no_git_commit_or_push": True,
    }
    summary_path = REPORTS / f"summary_{run_id}.json"
    write_json(summary_path, payload)
    return {
        "report_path": relative_to_root(report_path),
        "summary_path": relative_to_root(summary_path),
        "payload": payload,
    }


def finalize_run(run_id: str, state: dict[str, Any]) -> dict[str, Any]:
    write_summary_markdown(run_id, state)
    report_path, summary_path = write_reports(run_id, state)
    return {
        "report_path": relative_to_root(report_path),
        "summary_path": relative_to_root(summary_path),
    }
