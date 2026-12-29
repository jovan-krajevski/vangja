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
            "## Development campaign",
            "",
            "- `/loop/dev/challenge/run_all` runs the full autonomous development campaign: all four model families on their development datasets, structural probes, hypothesis backlog and candidate experiments.",
            "- Isolated `/loop/dev/challenge/dataset` and `/loop/dev/challenge/model` commands rerun one development case/check on demand.",
            "- All results on current datasets are development-only; final benchmark/test datasets are separate future work.",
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


def _short_metrics(metrics: dict[str, Any], limit: int = 4) -> str:
    if not metrics:
        return "—"
    preferred = []
    for key in sorted(metrics):
        if any(
            key == wanted or key.endswith("." + wanted) or ("." + wanted + ".") in key
            for wanted in (
                "mse",
                "rmse",
                "mae",
                "mape",
                "mean_rmse",
                "mean_mae",
                "relative_mae",
            )
        ):
            preferred.append((key, metrics[key]))
    items = preferred or sorted(metrics.items())
    parts = []
    for key, value in items[:limit]:
        if isinstance(value, (int, float)):
            parts.append(f"`{key}`={value:.6g}")
        else:
            parts.append(f"`{key}`={value}")
    if len(items) > limit:
        parts.append(f"… (+{len(items) - limit})")
    return "; ".join(parts)


def write_campaign_report(campaign: dict[str, Any]) -> tuple[str, str]:
    """Write the development-only campaign report and summary JSON."""
    from .artifacts import read_json, write_json
    from .models import MODEL_CASES
    from .paths import INDEX_MD

    campaign_id = campaign["campaign_id"]
    campaign_dir = REPORTS.parent / "campaigns" / campaign_id
    report_path = REPORTS / f"challenge_report_{campaign_id}.md"
    summary_path = REPORTS / f"summary_{campaign_id}.json"
    reports_dir = REPORTS
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated = _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat()
    hypotheses = campaign.get("hypotheses", [])
    experiments = campaign.get("experiments", [])
    decisions = campaign.get("decisions", [])
    best = (campaign.get("best_metrics") or {}).get("cases", {})
    baseline = (campaign.get("baselines") or {}).get("cases", {})

    lines = [
        f"# Challenge development campaign report — {campaign_id}",
        "",
        f"- **campaign id:** `{campaign_id}`",
        f"- **generated:** {generated}",
        f"- **status:** `{campaign.get('status')}`",
        f"- **stage:** `{campaign.get('stage')}`",
        f"- **finish reason:** {campaign.get('finish_reason', 'n/a')}",
        f"- **started:** {campaign.get('started_at')}",
        f"- **finished:** {campaign.get('finished_at')}",
        f"- **experiments completed:** {campaign.get('experiments_completed', 0)}",
        f"- **accepted experiments:** {campaign.get('accepted_experiments', 0)}",
        "- **git policy:** no commit, no push, no tag, no amend; working-tree changes only",
        "",
        "> **Development-only notice:** all metrics below were computed on the",
        "> development datasets and may inspect their development evaluation windows",
        "> for debugging/model development. They are **not** final benchmark or",
        "> test-set results. Final benchmark datasets are future work.",
        "",
        "## Four-family development coverage matrix",
        "",
        "| case | family | datasets | baseline status | best status | baseline metrics | accepted-best metrics | accepted by |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for case_id, case in MODEL_CASES.items():
        b = baseline.get(case_id, {})
        m = best.get(case_id, {})
        lines.append(
            f"| `{case_id}` | {case.family} | {', '.join(case.datasets)} | "
            f"{b.get('status', 'missing')} | {m.get('status', 'missing')} | "
            f"{_short_metrics(b.get('metrics', {}))} | "
            f"{_short_metrics(m.get('metrics', {}))} | "
            f"{m.get('accepted_by', '—')} |"
        )
    lines.extend(
        [
            "",
            "## Hypothesis backlog",
            "",
            "| id | title | priority | status | decision reason |",
            "|---|---|---:|---|---|",
        ]
    )
    for hyp in sorted(
        hypotheses, key=lambda h: (-int(h.get("priority", 0)), str(h.get("id")))
    ):
        lines.append(
            f"| `{hyp.get('id')}` | {str(hyp.get('title', '')).replace('|', '/')[:120]} | "
            f"{hyp.get('priority', 0)} | {hyp.get('status')} | "
            f"{str(hyp.get('decision_reason', '')).replace('|', '/').replace(chr(10), ' ')[:160]} |"
        )
    lines.extend(
        [
            "",
            "## Experiment decisions",
            "",
            "| experiment | hypothesis | decision | reason |",
            "|---|---|---|---|",
        ]
    )
    if not decisions:
        lines.append(
            "| — | — | none yet | campaign paused before experiment completion |"
        )
    else:
        for dec in decisions:
            lines.append(
                f"| `{dec.get('experiment_id')}` | `{dec.get('hypothesis_id')}` | "
                f"{dec.get('decision')} | "
                f"{str(dec.get('reason', '')).replace('|', '/').replace(chr(10), ' ')[:180]} |"
            )
    lines.extend(
        [
            "",
            "## Accepted / rejected experiment evidence",
            "",
        ]
    )
    for exp_id in experiments:
        exp_dir = campaign_dir / "experiments" / str(exp_id)
        dec_path = exp_dir / "decision.json"
        dec = read_json(dec_path, {}) or {}
        lines.append(
            f"- **`{exp_id}`** — {dec.get('decision', 'pending')}: "
            f"`{relative_to_root(exp_dir)}`"
        )
        for name in (
            "targeted_comparison.json",
            "guardrail_comparison.json",
            "decision.json",
        ):
            path = exp_dir / name
            if path.exists():
                lines.append(f"  - `{relative_to_root(path)}`")
    lines.extend(["", "## Findings and development-only metrics", ""])
    findings = campaign.get("findings", [])
    if not findings:
        lines.append("No findings recorded.")
    else:
        for finding in findings:
            lines.append(
                f"- **{finding.get('severity', 'info')}** `{finding.get('spec_id', '?')}`: "
                f"{finding.get('message', '')}"
            )
    lines.extend(["", "## Structural baseline", ""])
    probes = campaign.get("probes") or []
    failed_probes = [p for p in probes if not p.get("passed")]
    lines.append(
        f"- Probe specs executed: **{len(probes)}**; failed: **{len(failed_probes)}**"
    )
    if failed_probes:
        lines.append(
            "- Failed probe specs: "
            + ", ".join(f"`{p.get('spec_id')}`" for p in failed_probes)
        )
    baseline_tests = campaign.get("baseline_tests") or {}
    if baseline_tests:
        lines.append(
            f"- Baseline pytest: returncode={baseline_tests.get('returncode')}, "
            f"log=`{baseline_tests.get('log_path')}`"
        )
    if campaign.get("final_tests"):
        ft = campaign["final_tests"]
        lines.append(
            f"- Final pytest: returncode={ft.get('returncode')}, log=`{ft.get('log_path')}`"
        )
    lines.extend(
        [
            "",
            "## Reversions and rollback evidence",
            "",
        ]
    )
    reversions = campaign.get("reversions", [])
    if not reversions:
        lines.append("No rejected-candidate rollbacks recorded.")
    else:
        for rev in reversions:
            lines.append(
                f"- `{rev.get('experiment_id')}`: {rev.get('reason')} "
                f"({len(rev.get('restored_files', []))} files restored from backup)"
            )
    lines.extend(["", "## Open / human-review items", ""])
    open_h = [
        h
        for h in hypotheses
        if h.get("status") in {"pending", "needs_human_review", "in_progress"}
    ]
    if not open_h:
        lines.append("None.")
    else:
        for hyp in open_h:
            lines.append(
                f"- `{hyp.get('id')}` [{hyp.get('status')}]: {hyp.get('title')}"
            )
    lines.extend(["", "## Changed files (working tree)", ""])
    changed = sorted(set(campaign.get("changed_files", [])) | set(_git_changed_files()))
    if changed:
        for path in changed:
            lines.append(f"- `{path}`")
    else:
        lines.append("None recorded.")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "schema_version": "challenge-loop-campaign-summary-1",
        "campaign_id": campaign_id,
        "run_id": campaign_id,
        "status": campaign.get("status"),
        "stage": campaign.get("stage"),
        "finish_reason": campaign.get("finish_reason"),
        "started_at": campaign.get("started_at"),
        "finished_at": campaign.get("finished_at"),
        "report_path": relative_to_root(report_path),
        "summary_path": relative_to_root(summary_path),
        "development_only": True,
        "not_final_benchmark_test_results": True,
        "experiments_completed": campaign.get("experiments_completed", 0),
        "accepted_experiments": campaign.get("accepted_experiments", 0),
        "coverage_matrix": {
            case_id: {
                "family": case.family,
                "datasets": list(case.datasets),
                "baseline": baseline.get(case_id),
                "best": best.get(case_id),
            }
            for case_id, case in MODEL_CASES.items()
        },
        "hypotheses": hypotheses,
        "decisions": decisions,
        "findings": findings,
        "reversions": reversions,
        "changed_files": changed,
        "no_git_commit_or_push": True,
    }
    write_json(summary_path, payload)
    campaign["report_path"] = relative_to_root(report_path)
    campaign["summary_path"] = relative_to_root(summary_path)
    # Update compact index.
    index_lines = [
        "# Challenge loop index",
        "",
        "Generated status overview. The loop never commits or pushes.",
        "",
        "## Latest campaign",
        "",
        f"- campaign_id: `{campaign_id}`",
        f"- status: `{campaign.get('status')}`",
        f"- report: `{campaign.get('report_path')}`",
        f"- summary: `{campaign.get('summary_path')}`",
        "",
    ]
    try:
        INDEX_MD.write_text("\n".join(index_lines), encoding="utf-8")
    except OSError as exc:
        index_lines.append(f"- index write warning: {exc}")
    return relative_to_root(report_path), relative_to_root(summary_path)


def _git_changed_files() -> list[str]:
    import subprocess

    from .paths import ROOT

    proc = subprocess.run(
        ["git", "status", "--porcelain=v1"],
        check=False,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )
    if proc.returncode != 0:
        return []
    return sorted(
        {line[3:].strip() for line in proc.stdout.splitlines() if len(line) >= 4}
    )
