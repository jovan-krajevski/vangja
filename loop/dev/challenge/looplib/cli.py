"""Command-line interface for the Vangja challenge loop.

This module is the single implementation behind the Pi slash-command family
``/loop/dev/challenge/...`` and can also be run directly:

::

    uv run python loop/dev/challenge/cli.py list
    uv run python loop/dev/challenge/cli.py show components/linear-trend
    uv run python loop/dev/challenge/cli.py check components/linear-trend
    uv run python loop/dev/challenge/cli.py run_all

No command ever commits, pushes, tags or amends git history.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .artifacts import json_default, load_top_state
from .campaign import (
    campaign_step,
    initialize_campaign,
    pause_campaign,
    submit_campaign_result,
)
from .fixtures import (
    DATASET_IDS,
    fixture_status_table,
    prepare_fixture,
    verify_all_fixtures,
    verify_fixture,
)
from .models import model_case_registry
from .orchestrator import (
    dataset_step,
    model_step,
    record_spec_update,
    run_all,
    run_single_spec,
)
from .report import generate_status_report
from .specs import (
    SpecError,
    discover_specs,
    list_specs_text,
    show_spec_text,
    spec_summary,
    validate_all_specs,
)


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=json_default))


def _emit(text: str) -> None:
    print(text)


def cmd_list(args: argparse.Namespace) -> int:
    specs = discover_specs()
    if args.json:
        payload = [
            spec_summary(spec)
            for spec in specs
            if not args.area or spec.area == args.area
        ]
        _print_json(payload)
    else:
        _emit(list_specs_text(args.area))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    from .specs import resolve_spec

    spec = resolve_spec(args.spec_id)
    if args.json:
        _print_json(
            {
                "summary": spec_summary(spec),
                "fields": spec.fields,
                "body": spec.body,
            }
        )
    else:
        _emit(show_spec_text(spec))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    probe_ids = [args.probe_id] if args.probe_id else None
    payload = run_single_spec(
        args.spec_id,
        probe_ids=probe_ids,
        run_id=args.run_id,
        mode="run",
    )
    state = payload["state"]
    if args.json:
        _print_json(
            {
                "run_id": payload["run_id"],
                "passed": payload["passed"],
                "status": state.get("status"),
                "report_path": state.get("report_path"),
                "summary_path": state.get("summary_path"),
                "probes": payload["probes"],
            }
        )
    else:
        _emit(
            f"run {payload['run_id']}: {'PASS' if payload['passed'] else 'FAIL'} — "
            f"{state.get('report_path')}"
        )
        for probe in payload["probes"]:
            _emit(
                f"  {probe.get('probe_id')}: {probe.get('status')} — {probe.get('summary')}"
            )
    return 0 if payload["passed"] else 1


def cmd_run_all(args: argparse.Namespace) -> int:
    state = run_all(
        run_id=args.run_id,
        resume=not args.fresh,
        max_attempts=args.max_attempts,
        hours=args.hours,
        until=args.until,
        max_experiments=args.max_experiments,
        fresh=args.fresh,
    )
    payload = {
        "run_id": state.get("run_id") or state.get("campaign_id"),
        "campaign_id": state.get("campaign_id") or state.get("run_id"),
        "status": state.get("status"),
        "stage": state.get("stage"),
        "report_path": state.get("report_path"),
        "summary_path": state.get("summary_path"),
        "finish_reason": state.get("finish_reason"),
        "experiments_completed": state.get("experiments_completed", 0),
        "accepted_experiments": state.get("accepted_experiments", 0),
        "hypotheses_pending": state.get(
            "hypotheses_pending", state.get("pending_hypotheses", 0)
        ),
        "needs_human_review": state.get("needs_human_review", 0),
        "findings": state.get("findings", []),
        "changed_files": state.get("changed_files", []),
        "queue": [
            {
                "spec_id": item.get("spec_id"),
                "status": item.get("status"),
                "attempts": item.get("attempts", 0),
                "note": item.get("note", ""),
            }
            for item in state.get("queue", [])
        ],
    }
    if args.json:
        _print_json(payload)
    else:
        _emit(
            f"run_all {payload['campaign_id']}: {payload['status']}\n"
            f"report: {payload['report_path']}\n"
            f"summary: {payload['summary_path']}"
        )
    if state.get("status") in {
        "completed",
        "completed_with_blocked",
        "paused_budget",
        "paused_checkpoint",
    }:
        return 0
    if state.get("status") == "failed_preflight":
        return 2
    return 1


def cmd_campaign_init(args: argparse.Namespace) -> int:
    campaign = initialize_campaign(
        args.run_id,
        fresh=args.fresh,
        hours=args.hours,
        until=args.until,
        max_experiments=args.max_experiments,
        max_attempts=args.max_attempts,
    )
    payload = {
        "campaign_id": campaign.get("campaign_id"),
        "run_id": campaign.get("campaign_id"),
        "status": campaign.get("status"),
        "stage": campaign.get("stage"),
        "budget": campaign.get("budget"),
        "experiments_completed": campaign.get("experiments_completed", 0),
        "accepted_experiments": campaign.get("accepted_experiments", 0),
        "report_path": campaign.get("report_path"),
        "summary_path": campaign.get("summary_path"),
    }
    if args.json:
        _print_json(payload)
    else:
        _emit(
            f"campaign {payload['campaign_id']}: {payload['status']} ({payload['stage']})"
        )
    return 0


def cmd_campaign_step(args: argparse.Namespace) -> int:
    payload = campaign_step(args.run_id)
    if args.json:
        _print_json(payload)
    else:
        action = payload.get("action")
        if action == "done":
            _emit(
                f"campaign {payload.get('campaign_id')}: {payload.get('status')} — {payload.get('report_path')}"
            )
        elif action in {"worker", "analyst"}:
            _emit(
                f"action={action} experiment={payload.get('experiment_id')} "
                f"prompt={payload.get('prompt_path')} result={payload.get('result_path')}"
            )
        else:
            _emit(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def cmd_campaign_pause(args: argparse.Namespace) -> int:
    campaign = pause_campaign(args.run_id, args.reason)
    payload = {
        "campaign_id": campaign.get("campaign_id"),
        "run_id": campaign.get("campaign_id"),
        "status": campaign.get("status"),
        "stage": campaign.get("stage"),
        "paused_reason": campaign.get("paused_reason"),
        "report_path": campaign.get("report_path"),
        "summary_path": campaign.get("summary_path"),
    }
    if args.json:
        _print_json(payload)
    else:
        _emit(
            f"campaign {payload['campaign_id']}: {payload['status']} — "
            f"{payload.get('paused_reason') or ''}"
        )
    return 0


def cmd_campaign_submit(args: argparse.Namespace) -> int:
    campaign = submit_campaign_result(
        args.run_id,
        args.experiment_id,
        args.role,
        args.result_path,
        status=args.status,
    )
    payload = {
        "campaign_id": campaign.get("campaign_id"),
        "run_id": campaign.get("campaign_id"),
        "status": campaign.get("status"),
        "stage": campaign.get("stage"),
        "experiment_id": args.experiment_id,
        "role": args.role,
    }
    if args.json:
        _print_json(payload)
    else:
        _emit(f"submitted {args.role} for {args.experiment_id}")
    return 0


def cmd_dataset(args: argparse.Namespace) -> int:
    payload = dataset_step(args.dataset_id, probe_id=args.probe_id)
    result = payload["result"]
    if args.json:
        _print_json(payload)
    else:
        _emit(
            f"dataset {args.dataset_id}: {result.get('status')}\n"
            f"artifact: {result.get('artifact_path')}\n"
            f"report: {payload['state'].get('report_path')}"
        )
        if result.get("error"):
            _emit(f"error: {result['error']}")
        if result.get("availability_error"):
            _emit(f"availability: {result['availability_error']}")
    return 0 if result.get("status") == "completed" else 1


def cmd_model(args: argparse.Namespace) -> int:
    payload = model_step(args.case_id, full=args.full)
    result = payload["result"]
    if args.json:
        _print_json(payload)
    else:
        _emit(
            f"model {args.case_id} ({'full' if args.full else 'fast'}): "
            f"{result.get('status')}\n"
            f"artifact: {result.get('artifact_path')}\n"
            f"report: {payload['state'].get('report_path')}"
        )
        if result.get("error"):
            _emit(f"error: {result['error']}")
        if result.get("gate"):
            _emit(f"gate: {json.dumps(result['gate'], sort_keys=True)}")
    return 0 if result.get("status") == "passed" else 1


def cmd_record(args: argparse.Namespace) -> int:
    payload = record_spec_update(
        args.spec_id,
        decision=args.decision,
        observed=args.observed,
        status=args.status,
        changes=args.changes,
    )
    _print_json(payload)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    payload = run_single_spec(
        args.spec_id,
        probe_ids=[args.probe_id] if args.probe_id else None,
        run_id=args.run_id,
        mode="check",
    )
    state = payload["state"]
    if args.json:
        _print_json(
            {
                "run_id": payload["run_id"],
                "passed": payload["passed"],
                "status": state.get("status"),
                "report_path": state.get("report_path"),
                "probes": payload["probes"],
                "related_tests": state.get("related_tests"),
            }
        )
    else:
        _emit(
            f"check {args.spec_id}: {'PASS' if payload['passed'] else 'FAIL'} — "
            f"{state.get('report_path')}"
        )
        for probe in payload["probes"]:
            _emit(
                f"  {probe.get('probe_id')}: {probe.get('status')} — {probe.get('summary')}"
            )
        tests = state.get("related_tests") or {}
        if tests:
            _emit(
                f"  tests: returncode={tests.get('returncode')} log={tests.get('log_path')}"
            )
    return 0 if payload["passed"] else 1


def cmd_report(args: argparse.Namespace) -> int:
    payload = generate_status_report(args.area)
    if args.json:
        _print_json(payload)
    else:
        _emit(f"report: {payload['report_path']}\nsummary: {payload['summary_path']}")
    return 0


def cmd_fixtures(args: argparse.Namespace) -> int:
    if args.prepare:
        results = {}
        for dataset_id in args.prepare:
            try:
                manifest = prepare_fixture(dataset_id, force=args.force)
                results[dataset_id] = {
                    "status": "prepared",
                    "manifest": manifest,
                    "verification": verify_fixture(dataset_id),
                }
            except Exception as exc:  # noqa: BLE001
                results[dataset_id] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
        if args.json:
            _print_json(results)
        else:
            for dataset_id, result in results.items():
                _emit(f"{dataset_id}: {result['status']}")
                if result.get("error"):
                    _emit(f"  {result['error']}")
        return 0 if all(r["status"] == "prepared" for r in results.values()) else 1
    if args.json:
        _print_json(verify_all_fixtures(require_data=False))
    else:
        _emit(fixture_status_table())
    return 0


def cmd_state(args: argparse.Namespace) -> int:
    top = load_top_state()
    if args.json:
        _print_json(top)
    else:
        _emit(json.dumps(top, indent=2, sort_keys=True))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    validation = validate_all_specs()
    bad = {k: v for k, v in validation.items() if v}
    if args.json:
        _print_json({"spec_count": len(validation), "invalid": bad})
    else:
        _emit(
            f"{len(validation)} specs; "
            f"{'all valid' if not bad else f'{len(bad)} invalid'}"
        )
        for spec_id, findings in bad.items():
            _emit(f"  {spec_id}: {'; '.join(findings)}")
    return 0 if not bad else 1


def cmd_cases(_args: argparse.Namespace) -> int:
    _print_json(model_case_registry())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="challenge-loop",
        description="Vangja challenge loop CLI (never commits or pushes).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="List specs and statuses")
    p.add_argument("area", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("show", help="Show one spec")
    p.add_argument("spec_id")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("run", help="Run probes for one spec")
    p.add_argument("spec_id")
    p.add_argument("probe_id", nargs="?")
    p.add_argument("--run-id", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser(
        "run_all",
        aliases=["run-all"],
        help="Autonomous development campaign",
    )
    p.add_argument("--run-id", default=None)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--until", default=None)
    p.add_argument("--max-experiments", type=int, default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_run_all)

    p = sub.add_parser(
        "campaign-init",
        help="Initialize or resume the autonomous development campaign",
    )
    p.add_argument("--run-id", default=None)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--until", default=None)
    p.add_argument("--max-experiments", type=int, default=None)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_campaign_init)

    p = sub.add_parser(
        "campaign-step",
        help="Execute deterministic campaign work until the next worker/analyst/done action",
    )
    p.add_argument("--run-id", required=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_campaign_step)

    p = sub.add_parser(
        "campaign-pause",
        help="Persist a resumable paused_checkpoint without rejecting the current experiment",
    )
    p.add_argument("--run-id", required=True)
    p.add_argument("--reason", default="checkpoint pause")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_campaign_pause)

    p = sub.add_parser(
        "campaign-submit",
        help="Record a serial worker/analyst result file and advance the campaign",
    )
    p.add_argument("--run-id", required=True)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--role", choices=["worker", "analyst"], required=True)
    p.add_argument("--result-path", required=True)
    p.add_argument("--status", default="completed")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_campaign_submit)

    p = sub.add_parser("dataset", help="Manually start one dataset fixture step")
    p.add_argument("dataset_id")
    p.add_argument("probe_id", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("model", help="Manually start one model case")
    p.add_argument("case_id")
    p.add_argument("--full", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_model)

    p = sub.add_parser("record", help="Append an approved challenge-log entry")
    p.add_argument("spec_id")
    p.add_argument("--decision", default="accept current")
    p.add_argument("--observed", default="manual record")
    p.add_argument("--status", default=None)
    p.add_argument("--changes", default="recorded by /loop/dev/challenge/record")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("check", help="Run spec regression gates without edits")
    p.add_argument("spec_id")
    p.add_argument("probe_id", nargs="?")
    p.add_argument("--run-id", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("report", help="Generate human-readable status report")
    p.add_argument("area", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("fixtures", help="Verify or prepare canonical fixtures")
    p.add_argument("--prepare", nargs="*", choices=DATASET_IDS)
    p.add_argument("--force", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_fixtures)

    p = sub.add_parser("state", help="Show durable top-level state")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_state)

    p = sub.add_parser("validate", help="Validate all spec files")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("cases", help="List canonical model cases as JSON")
    p.set_defaults(func=cmd_cases)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except SpecError as exc:
        print(f"spec error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
