"""Derived status for the next_loop benchmark and the pi status bar."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .common import STATUS_SCHEMA, read_json, resolve_root, utc_now, write_json_atomic

TERMINAL = {"done", "rejected", "blocked"}
COMPLETED = {"done", "rejected"}


def load_tasks_data(root: Path) -> dict[str, Any]:
    path = root / "next_loop" / "tasks.json"
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
        raise ValueError(f"missing or invalid task queue: {path}")
    return data


def compute_status(tasks_data: dict[str, Any]) -> dict[str, Any]:
    """Derive the status bar counts from the dataset tasks.

    ``done`` and ``rejected`` count terminal dataset decisions; ``left`` is the
    remainder (queued/active/blocked) so ``done + rejected + left == total``.
    Only fully evaluated datasets count towards ``vangja_wins``.
    """
    tasks = tasks_data.get("tasks", [])
    datasets = [task for task in tasks if task.get("kind") == "dataset"]
    total = len(datasets)
    done_tasks = [task for task in datasets if task.get("status") == "done"]
    rejected_tasks = [task for task in datasets if task.get("status") == "rejected"]
    done = len(done_tasks)
    rejected = len(rejected_tasks)
    left = total - done - rejected
    if left < 0 or done + rejected + left != total:
        raise ValueError("inconsistent dataset status counts")
    wins = sum(1 for task in done_tasks if task.get("win") is True)
    active = next((task.get("id") for task in tasks if task.get("status") == "active"), None)
    rows = []
    for task in datasets:
        rows.append(
            {
                "id": task.get("id"),
                "dataset_id": task.get("dataset_id"),
                "slug": task.get("slug"),
                "title": task.get("title"),
                "status": task.get("status"),
                "win": task.get("win"),
                "summary": task.get("summary", ""),
                "reason": task.get("reason", ""),
            }
        )
    return {
        "schema": STATUS_SCHEMA,
        "total": total,
        "done": done,
        "rejected": rejected,
        "left": left,
        "vangja_wins": wins,
        "active": active,
        "datasets": rows,
        "updated_at": utc_now(),
    }


def sync_status(root: Path | str | None = None) -> dict[str, Any]:
    root_path = resolve_root(root)
    snapshot = compute_status(load_tasks_data(root_path))
    write_json_atomic(root_path / "next_loop" / "STATUS.json", snapshot)
    return snapshot


def read_status(root: Path | str | None = None) -> dict[str, Any] | None:
    root_path = resolve_root(root)
    data = read_json(root_path / "next_loop" / "STATUS.json")
    if not isinstance(data, dict):
        return None
    return data


def format_status_line(snapshot: dict[str, Any] | None) -> str:
    if not snapshot:
        return "DATASETS unavailable"
    return (
        f"DATASETS done={snapshot.get('done', 0)}/{snapshot.get('total', 0)}"
        f" · wins={snapshot.get('vangja_wins', 0)}"
        f" · rejected={snapshot.get('rejected', 0)}"
        f" · left={snapshot.get('left', 0)}"
    )


def format_widget_lines(snapshot: dict[str, Any] | None) -> list[str]:
    if not snapshot:
        return ["next_loop: no STATUS.json yet"]
    lines = [format_status_line(snapshot)]
    active = snapshot.get("active")
    if active:
        lines.append(f"active task: {active}")
    parts = []
    for row in snapshot.get("datasets", []):
        status = row.get("status", "?")
        mark = status
        if status == "done":
            mark = "done:WIN" if row.get("win") is True else "done:no-win"
        parts.append(f"{row.get('dataset_id')}={mark}")
    if parts:
        lines.append(" · ".join(parts))
    if snapshot.get("updated_at"):
        lines.append(f"updated {snapshot['updated_at']}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show/sync the derived next_loop dataset status")
    parser.add_argument("--root", default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("show", "sync"):
        subparser = sub.add_parser(command)
        subparser.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    root = resolve_root(args.root)
    if args.command == "sync":
        snapshot = sync_status(root)
    else:
        snapshot = read_status(root)
    if args.as_json:
        print(json.dumps(snapshot, indent=2))
    else:
        print(format_status_line(snapshot))
        for line in format_widget_lines(snapshot)[1:]:
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
