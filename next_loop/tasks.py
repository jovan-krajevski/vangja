"""Durable task queue for the next_loop benchmark.

The queue is a single JSON file (``next_loop/tasks.json``) with one record per
global, dataset, and final task. It is intentionally lightweight: no ledger,
no gates, no human review states. Workers terminalize a task through this CLI
so required artifacts are checked and ``next_loop/STATUS.json`` stays in sync.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import status
from .common import (
    TASKS_SCHEMA,
    append_csv_row,
    read_json,
    resolve_root,
    utc_now,
    write_json_atomic,
)

TERMINAL = {"done", "rejected", "blocked"}
REJECTION_HEADER = ["task_id", "dataset_id", "slug", "reason", "decided_at"]


class TaskError(RuntimeError):
    pass


def tasks_path(root: Path) -> Path:
    return root / "next_loop" / "tasks.json"


def load_tasks(root: Path) -> dict[str, Any]:
    path = tasks_path(root)
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
        raise TaskError(f"missing or invalid task queue: {path}")
    if data.get("schema") != TASKS_SCHEMA:
        raise TaskError(f"unsupported task queue schema in {path}: {data.get('schema')!r}")
    return data


def save_tasks(root: Path, data: dict[str, Any]) -> dict[str, Any]:
    data["updated_at"] = utc_now()
    write_json_atomic(tasks_path(root), data)
    # Imported lazily to keep the status module dependency direction obvious.
    status.sync_status(root)
    return data


def find_task(data: dict[str, Any], task_id: str) -> dict[str, Any]:
    for task in data["tasks"]:
        if task.get("id") == task_id:
            return task
    raise TaskError(f"unknown task id: {task_id}")


def _history(task: dict[str, Any], event: str, **fields: Any) -> None:
    entry = {"ts": utc_now(), "event": event, **fields}
    task.setdefault("history", []).append(entry)


def dependency_status(task: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> list[str]:
    unmet: list[str] = []
    deps = task.get("depends_on") or []
    strict_done = task.get("kind") == "dataset"
    for dep_id in deps:
        dep = by_id.get(dep_id)
        if dep is None:
            unmet.append(f"{dep_id}(missing)")
            continue
        dep_status = dep.get("status")
        if strict_done:
            if dep_status != "done":
                unmet.append(f"{dep_id}={dep_status}")
        elif dep_status not in TERMINAL:
            unmet.append(f"{dep_id}={dep_status}")
    return unmet


def select_next_task(data: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first queued task whose dependencies are satisfied."""
    by_id = {task["id"]: task for task in data["tasks"]}
    for task in data["tasks"]:
        if task.get("status") != "queued":
            continue
        if not dependency_status(task, by_id):
            return task
    return None


def missing_outputs(root: Path, task: dict[str, Any]) -> list[str]:
    missing = []
    for rel in task.get("required_outputs") or []:
        if not (root / rel).exists():
            missing.append(rel)
    return missing


def claim_task(root: Path, task_id: str, *, allow_requeue_active: bool = False) -> dict[str, Any]:
    data = load_tasks(root)
    task = find_task(data, task_id)
    if task["status"] != "queued" and not (allow_requeue_active and task["status"] == "active"):
        raise TaskError(f"task {task_id} is {task['status']}, expected queued")
    active = [t["id"] for t in data["tasks"] if t.get("status") == "active" and t.get("id") != task_id]
    if active:
        raise TaskError(f"another task is already active: {', '.join(active)}")
    task["status"] = "active"
    task["attempts"] = int(task.get("attempts", 0)) + 1
    task["started_at"] = utc_now()
    task["finished_at"] = None
    _history(task, "claimed", attempt=task["attempts"])
    save_tasks(root, data)
    return task


def complete_task(
    root: Path,
    task_id: str,
    *,
    summary: str,
    win: bool | None = None,
) -> dict[str, Any]:
    data = load_tasks(root)
    task = find_task(data, task_id)
    if task["status"] != "active":
        raise TaskError(f"task {task_id} is {task['status']}, expected active")
    kind = task.get("kind")
    if kind == "dataset":
        if win is None:
            raise TaskError(f"dataset task {task_id} requires --win yes|no")
    elif win is not None:
        raise TaskError(f"--win is only valid for dataset tasks, not {kind}")
    missing = missing_outputs(root, task)
    if missing:
        raise TaskError("cannot complete; missing required output(s): " + ", ".join(missing))
    task["status"] = "done"
    task["win"] = bool(win) if kind == "dataset" else None
    task["summary"] = summary.strip()
    task["reason"] = ""
    task["finished_at"] = utc_now()
    task["last_error"] = None
    _history(task, "completed", summary=summary.strip(), win=task["win"])
    save_tasks(root, data)
    return task


def reject_task(root: Path, task_id: str, *, reason: str) -> dict[str, Any]:
    if not reason.strip():
        raise TaskError("--reason must not be empty")
    data = load_tasks(root)
    task = find_task(data, task_id)
    if task["status"] not in ("active", "queued"):
        raise TaskError(f"task {task_id} is {task['status']}, expected active or queued")
    task["status"] = "rejected"
    task["win"] = None
    task["summary"] = reason.strip()
    task["reason"] = reason.strip()
    task["finished_at"] = utc_now()
    _history(task, "rejected", reason=reason.strip())
    save_tasks(root, data)
    # Durable rejection evidence outside the task record as well.
    append_csv_row(
        root / "next_loop" / "rejections.csv",
        REJECTION_HEADER,
        [task_id, task.get("dataset_id") or "", task.get("slug") or "", reason.strip(), task["finished_at"]],
    )
    write_json_atomic(
        root / "next_loop" / "rejections" / f"{task_id}.json",
        {
            "task_id": task_id,
            "dataset_id": task.get("dataset_id"),
            "slug": task.get("slug"),
            "reason": reason.strip(),
            "decided_at": task["finished_at"],
        },
    )
    return task


def block_task(root: Path, task_id: str, *, reason: str, summary: str = "") -> dict[str, Any]:
    if not reason.strip():
        raise TaskError("--reason must not be empty")
    data = load_tasks(root)
    task = find_task(data, task_id)
    if task["status"] not in ("active", "queued"):
        raise TaskError(f"task {task_id} is {task['status']}, expected active or queued")
    task["status"] = "blocked"
    task["win"] = None
    task["summary"] = summary.strip()
    task["reason"] = reason.strip()
    task["finished_at"] = utc_now()
    task["last_error"] = reason.strip()
    _history(task, "blocked", reason=reason.strip())
    save_tasks(root, data)
    return task


def retry_task(root: Path, task_id: str, *, error: str) -> dict[str, Any]:
    data = load_tasks(root)
    task = find_task(data, task_id)
    if task["status"] != "active":
        raise TaskError(f"task {task_id} is {task['status']}, expected active")
    task["status"] = "queued"
    task["started_at"] = None
    task["last_error"] = error
    _history(task, "requeued", error=error)
    save_tasks(root, data)
    return task


def recover_stale_active(root: Path) -> list[str]:
    """Requeue active tasks left behind by a dead/interrupted driver."""
    data = load_tasks(root)
    recovered: list[str] = []
    for task in data["tasks"]:
        if task.get("status") == "active":
            task["status"] = "queued"
            task["started_at"] = None
            task["last_error"] = "recovered stale active task from an interrupted driver"
            _history(task, "recovered_stale_active")
            recovered.append(task["id"])
    if recovered:
        save_tasks(root, data)
    return recovered


def requeue_blocked(root: Path) -> list[str]:
    data = load_tasks(root)
    requeued: list[str] = []
    for task in data["tasks"]:
        if task.get("status") == "blocked":
            task["status"] = "queued"
            task["started_at"] = None
            _history(task, "retry_blocked")
            requeued.append(task["id"])
    if requeued:
        save_tasks(root, data)
    return requeued


def add_dataset_task(
    root: Path,
    *,
    task_id: str,
    dataset_id: str,
    slug: str,
    title: str,
    brief: str,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Add a replacement dataset task before the final task and sync status."""
    data = load_tasks(root)
    if any(t.get("id") == task_id for t in data["tasks"]):
        raise TaskError(f"task id already exists: {task_id}")
    if not (root / brief).exists():
        raise TaskError(f"brief does not exist: {brief}")
    task = {
        "id": task_id,
        "kind": "dataset",
        "dataset_id": dataset_id,
        "slug": slug,
        "title": title,
        "status": "queued",
        "brief": brief,
        "depends_on": ["T00_protocol_freeze", "D01_design_proposals"],
        "requires_design_approval": True,
        "required_outputs": [
            f"fixed_case_studies/{slug}/README.md",
            f"fixed_case_studies/{slug}/PROTOCOL.md",
            f"fixed_case_studies/{slug}/BAYESIAN_WORKFLOW.md",
            f"src/vangja/datasets/{slug}.py",
            f"tests/test_{slug}_dataset.py",
            f"next_loop/results/{slug}/summary.json",
        ],
        "acceptance_criteria": [
            "fit-free suitability screening recorded",
            "loader + tests + study folder + artifacts present",
            "Bayesian context workflow and diagnostics recorded",
            "arms + all required baselines evaluated identically",
            "report/status/paper updated honestly",
        ],
        "attempts": 0,
        "max_attempts": max_attempts,
        "win": None,
        "summary": "",
        "reason": "",
        "started_at": None,
        "finished_at": None,
        "last_error": None,
        "history": [],
    }
    insert_at = next((i for i, t in enumerate(data["tasks"]) if t.get("kind") == "final"), len(data["tasks"]))
    data["tasks"].insert(insert_at, task)
    save_tasks(root, data)
    return task


def list_tasks(root: Path) -> list[dict[str, Any]]:
    return load_tasks(root)["tasks"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage the next_loop task queue")
    parser.add_argument("--root", default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list").add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS)
    sub.add_parser("next")
    sub.add_parser("reset-active")
    sub.add_parser("retry-blocked")
    for cmd in ("complete", "reject", "block"):
        p = sub.add_parser(cmd)
        p.add_argument("task_id")
        if cmd == "complete":
            p.add_argument("--summary", required=True)
            p.add_argument("--win", choices=["yes", "no"], default=None)
        else:
            p.add_argument("--reason", required=True)
            if cmd == "block":
                p.add_argument("--summary", default="")
    p_add = sub.add_parser("add-dataset")
    p_add.add_argument("--id", required=True, dest="task_id")
    p_add.add_argument("--dataset-id", required=True, dest="dataset_id")
    p_add.add_argument("--slug", required=True)
    p_add.add_argument("--title", required=True)
    p_add.add_argument("--brief", required=True)
    p_add.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    root = resolve_root(args.root)
    try:
        if args.command == "list":
            rows = list_tasks(root)
            if args.as_json:
                print(json.dumps(rows, indent=2))
            else:
                for t in rows:
                    extra = f" win={t.get('win')}" if t.get("kind") == "dataset" and t.get("status") == "done" else ""
                    print(f"{t['id']:28s} {t.get('kind','?'):8s} {t['status']:8s}{extra}  {t.get('title','')}")
            return 0
        if args.command == "next":
            data = load_tasks(root)
            task = select_next_task(data)
            if task is None:
                queued = [t["id"] for t in data["tasks"] if t.get("status") == "queued"]
                if queued:
                    by_id = {t["id"]: t for t in data["tasks"]}
                    print("no selectable queued task; waiting on dependencies:", file=sys.stderr)
                    for tid in queued:
                        print(f"  {tid}: {', '.join(dependency_status(by_id[tid], by_id))}", file=sys.stderr)
                    return 2
                print("no queued tasks", file=sys.stderr)
                return 1
            print(task["id"])
            return 0
        if args.command == "complete":
            win = None if args.win is None else args.win == "yes"
            task = complete_task(root, args.task_id, summary=args.summary, win=win)
            print(f"completed {task['id']} (status={task['status']}, win={task.get('win')})")
            print(status.format_status_line(status.read_status(root)))
            return 0
        if args.command == "reject":
            task = reject_task(root, args.task_id, reason=args.reason)
            print(f"rejected {task['id']}: {task['reason']}")
            print(status.format_status_line(status.read_status(root)))
            return 0
        if args.command == "block":
            task = block_task(root, args.task_id, reason=args.reason, summary=args.summary)
            print(f"blocked {task['id']}: {task['reason']}")
            print(status.format_status_line(status.read_status(root)))
            return 0
        if args.command == "reset-active":
            recovered = recover_stale_active(root)
            print("requeued active: " + (", ".join(recovered) if recovered else "none"))
            return 0
        if args.command == "retry-blocked":
            requeued = requeue_blocked(root)
            print("requeued blocked: " + (", ".join(requeued) if requeued else "none"))
            return 0
        if args.command == "add-dataset":
            task = add_dataset_task(
                root,
                task_id=args.task_id,
                dataset_id=args.dataset_id,
                slug=args.slug,
                title=args.title,
                brief=args.brief,
                max_attempts=args.max_attempts,
            )
            print(f"added {task['id']} ({task['title']})")
            print(status.format_status_line(status.read_status(root)))
            return 0
    except TaskError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
