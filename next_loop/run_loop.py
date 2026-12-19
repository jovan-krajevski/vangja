"""Headless autonomous driver for the next_loop benchmark.

Each run claims the next queued task, launches a fresh pi worker in
non-interactive print mode (``--approve --no-extensions --no-mcp`` so the old
loop's guards/ledger/orchestrator are not loaded), waits for the worker to
terminalize the task through ``next_loop.tasks``, retries transient failures,
and continues to the next task without any human gate.

Usage:
    uv run python -m next_loop.run_loop
    uv run python -m next_loop.run_loop --max-steps 1 --dry-run
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import design, status, tasks
from .common import append_jsonl, resolve_root, utc_now, write_text_atomic


def find_new_loop_prompt(root: Path) -> Path:
    for name in ("NEW_LOOP.MD", "NEW_LOOP.md"):
        candidate = root / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"NEW_LOOP.MD not found under {root}")


def read_brief(root: Path, task: dict[str, Any]) -> str:
    rel = task.get("brief")
    if not rel:
        raise FileNotFoundError(f"task {task['id']} has no brief path")
    path = root / rel
    if not path.exists():
        raise FileNotFoundError(f"task brief missing: {path}")
    return path.read_text(encoding="utf-8")


def build_worker_prompt(root: Path, task: dict[str, Any]) -> str:
    prompt_doc = find_new_loop_prompt(root).read_text(encoding="utf-8")
    brief = read_brief(root, task)
    win_flag = "--win yes|no" if task.get("kind") == "dataset" else ""
    required = "\n".join(f"- `{p}`" for p in (task.get("required_outputs") or [])) or "- (none)"
    brief_rel = task.get("brief")
    return "\n".join(
        [
            prompt_doc.rstrip(),
            "",
            "---",
            "",
            "## DRIVER ASSIGNMENT — execute ONLY this task now",
            "",
            f"- **Task id:** `{task['id']}`",
            f"- **Kind:** `{task.get('kind')}`",
            f"- **Title:** {task.get('title', '')}",
            f"- **Dataset id:** `{task.get('dataset_id') or 'n/a'}`",
            f"- **Slug:** `{task.get('slug') or 'n/a'}`",
            f"- **Attempt:** {int(task.get('attempts', 0)) + 1} of max {task.get('max_attempts', 3)}",
            f"- **Task brief:** `{brief_rel}` (also included below)",
            "",
            "The driver has marked this task `active`. You are a fresh worker session; use the files on disk and the task brief as memory. Do not start any other task, and do not pause for human confirmation. Work autonomously until this task is complete or genuinely rejected.",
            "",
            "Required output paths checked by `complete` (accepted datasets/final tasks):",
            required,
            "",
            "### Recording the terminal state (required before you exit)",
            "",
            "Use these exact helper commands from the repository root:",
            "",
            "```bash",
            f"uv run python -m next_loop.tasks complete {task['id']} --summary \"...\" {win_flag}".rstrip(),
            f"uv run python -m next_loop.tasks reject {task['id']} --reason \"...\"",
            f"uv run python -m next_loop.tasks block {task['id']} --reason \"...\"   # only for a genuine essential blocker",
            "```",
            "",
            "- `complete` validates the required outputs; dataset tasks require `--win yes|no` for the headline Vangja arm vs strongest baseline.",
            "- `reject` is for permanently unsuitable/unavailable datasets (or fit-free rejection); it records the reason and the driver moves to the next task.",
            "- `block` only when an essential blocker cannot be resolved from the report/repo/defaults; the driver retries only un-terminalized tasks.",
            "- Update `next_loop/PROGRESS.md`, `next_loop/DECISIONS.md`, `next_loop/availability.csv`/rejections as the brief requires. `next_loop/STATUS.json` is synced automatically by the task CLI.",
            "- Do not touch the old `.pi/state`, ledgers, worktrees, gates, waivers, audit files, or old frozen studies. Do not use old loop ledger tools. Do not touch `.pi/state` or `.git` internals.",
            "- Keep paper/** local-only and never commit raw data. Follow the paper/AI-use/table-quality rules in NEW_LOOP.MD.",
            "- When the task is terminal, exit normally; the driver launches the next task in a fresh context.",
            "",
            "---",
            "",
            "## TASK BRIEF",
            "",
            brief.rstrip(),
            "",
        ]
    )


def worker_env(root: Path, task_id: str) -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("PI_LOOP_") or key in {
            "PI_SESSION_FILE",
            "PI_SESSION_ID",
            "PI_PROVIDER",
            "PI_MODEL",
            "PI_REASONING_LEVEL",
        }:
            env.pop(key, None)
    env["NEXT_LOOP_ROOT"] = str(root)
    env["NEXT_LOOP_TASK"] = task_id
    env["PYTHONUNBUFFERED"] = "1"
    # Keep one local job deterministic and avoid oversubscribing the CPU.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(key, "1")
    return env


def kill_process_group(proc: subprocess.Popen[bytes], sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.send_signal(sig)
        except OSError:
            pass


def run_attempt(root: Path, args: argparse.Namespace, task: dict[str, Any]) -> str:
    """Claim and execute one task attempt using a fresh pi worker.

    Returns the task's resulting status (done/rejected/blocked/queued).
    """
    task_id = task["id"]
    task = tasks.claim_task(root, task_id)
    attempt = int(task["attempts"])
    prompt = build_worker_prompt(root, task)

    logs_dir = root / "next_loop" / "logs"
    sessions_dir = root / "next_loop" / "sessions"
    logs_dir.mkdir(parents=True, exist_ok=True)
    sessions_dir.mkdir(parents=True, exist_ok=True)
    stamp = utc_now().replace(":", "").replace("-", "")
    log_path = logs_dir / f"{task_id}_attempt{attempt}_{stamp}.log"
    prompt_path = logs_dir / f"{task_id}_attempt{attempt}_{stamp}.prompt.md"
    write_text_atomic(prompt_path, prompt)
    rel_log = log_path.relative_to(root) if log_path.is_relative_to(root) else log_path

    argv = [
        args.pi_command,
        "--print",
        "--approve",
        "--no-extensions",
        "--no-mcp",
        "--session-dir",
        str(sessions_dir),
        "--name",
        f"next-loop-{task_id}-a{attempt}",
    ]
    if args.model:
        argv += ["--model", args.model]
    if args.thinking:
        argv += ["--thinking", args.thinking]
    argv.append("Execute the assigned next_loop task autonomously and record its terminal status.")

    started = time.time()
    timed_out = False
    returncode: int | None = None
    parse_error: str | None = None
    print(f"[next_loop] task {task_id} attempt {attempt}: starting {args.pi_command} (log: {rel_log})", flush=True)
    try:
        with log_path.open("wb") as log_handle:
            proc = subprocess.Popen(
                argv,
                cwd=str(root),
                env=worker_env(root, task_id),
                stdin=subprocess.PIPE,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            timeout = None
            if args.attempt_timeout_minutes and args.attempt_timeout_minutes > 0:
                timeout = args.attempt_timeout_minutes * 60
            try:
                proc.communicate(input=prompt.encode("utf-8"), timeout=timeout)
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_process_group(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    kill_process_group(proc, signal.SIGKILL)
                    proc.wait()
                returncode = proc.returncode
    except FileNotFoundError as exc:
        parse_error = f"pi command not found: {argv[0]} ({exc})"
    except OSError as exc:
        parse_error = f"failed to start pi command: {exc}"

    elapsed = round(time.time() - started, 2)
    data = tasks.load_tasks(root)
    current = tasks.find_task(data, task_id)
    record = {
        "ts": utc_now(),
        "task_id": task_id,
        "attempt": attempt,
        "argv": argv,
        "pi_command": args.pi_command,
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_s": elapsed,
        "log": str(rel_log),
        "prompt": str(prompt_path.relative_to(root)),
        "status_after": current["status"],
        "error": parse_error,
    }
    append_jsonl(logs_dir / "driver.jsonl", record)

    if current["status"] in ("done", "rejected", "blocked"):
        detail = current.get("win")
        print(
            f"[next_loop] task {task_id} attempt {attempt}: status={current['status']}"
            f"{'' if detail is None else f' win={detail}'} in {elapsed}s",
            flush=True,
        )
        return current["status"]

    error = parse_error or (
        f"worker exited with code {returncode} without terminalizing task; log: {rel_log}"
    )
    if timed_out:
        error = f"worker timed out after {args.attempt_timeout_minutes} min; log: {rel_log}"
    if current["status"] == "active":
        if int(current.get("attempts", 0)) >= int(current.get("max_attempts", 3)):
            tasks.block_task(root, task_id, reason=error, summary="max attempts exhausted")
            print(f"[next_loop] task {task_id} attempt {attempt}: blocked ({error})", flush=True)
            return "blocked"
        tasks.retry_task(root, task_id, error=error)
        print(f"[next_loop] task {task_id} attempt {attempt}: requeued ({error})", flush=True)
        return "queued"
    return current["status"]


def write_driver_report(root: Path, attempts: int, started_at: str, exit_reason: str) -> None:
    data = tasks.load_tasks(root)
    snapshot = status.read_status(root) or status.compute_status(data)
    lines = [
        "# next_loop driver report",
        "",
        f"- started: {started_at}",
        f"- finished: {utc_now()}",
        f"- attempts this invocation: {attempts}",
        f"- exit reason: {exit_reason}",
        f"- status: {status.format_status_line(snapshot)}",
        "",
        "| task | kind | status | attempts | win | title |",
        "|---|---|---|---:|---|---|",
    ]
    for task in data["tasks"]:
        lines.append(
            f"| {task['id']} | {task.get('kind')} | {task.get('status')} | {task.get('attempts', 0)} | "
            f"{task.get('win') if task.get('win') is not None else ''} | {task.get('title', '')} |"
        )
    lines += ["", "Logs: `next_loop/logs/` · verified with `uv run python -m next_loop.tasks list`", ""]
    write_text_atomic(root / "next_loop" / "DRIVER_REPORT.md", "\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous next_loop driver")
    parser.add_argument("--root", default=None)
    parser.add_argument("--pi-command", default=os.environ.get("NEXT_LOOP_PI", "pi"))
    parser.add_argument("--model", default=None, help="optional --model override for pi workers")
    parser.add_argument("--thinking", default=None, help="optional pi thinking level override")
    parser.add_argument("--max-steps", type=int, default=0, help="0 = run until no runnable task remains")
    parser.add_argument("--once", action="store_true", help="run at most one task attempt")
    parser.add_argument("--dry-run", action="store_true", help="print the next task without talking to pi")
    parser.add_argument("--retry-blocked", action="store_true", help="requeue blocked tasks before starting")
    parser.add_argument(
        "--attempt-timeout-minutes",
        type=float,
        default=0.0,
        help="per-worker timeout in minutes; 0 = unbounded",
    )
    parser.add_argument("--retry-delay-seconds", type=float, default=2.0)
    parser.add_argument("--max-steps-override", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    root = resolve_root(args.root)
    try:
        lock_path = root / "next_loop" / ".driver.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_handle = lock_path.open("w", encoding="utf-8")
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"error: another next_loop driver holds {lock_path}", file=sys.stderr)
            return 2
        lock_handle.write(str(os.getpid()) + "\n")
        lock_handle.flush()

        if args.dry_run:
            data = tasks.load_tasks(root)
            task = tasks.select_next_task(data)
            if task is None:
                print("no selectable queued task")
                return 0
            if task.get("requires_design_approval"):
                approved, why = design.is_approved(root)
                if not approved:
                    print(f"paused awaiting human design approval before {task['id']}: {why}")
                    return 0
            print(f"would run {task['id']} attempt {int(task.get('attempts', 0)) + 1}: {task.get('title', '')}")
            return 0

        recovered = tasks.recover_stale_active(root)
        if recovered:
            print(f"[next_loop] recovered stale active task(s): {', '.join(recovered)}", flush=True)
        if args.retry_blocked:
            requeued = tasks.requeue_blocked(root)
            if requeued:
                print(f"[next_loop] requeued blocked task(s): {', '.join(requeued)}", flush=True)

        started_at = utc_now()
        attempts = 0
        exit_reason = "completed"
        exit_code = 0
        logs_dir = root / "next_loop" / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        while True:
            if args.max_steps and attempts >= args.max_steps:
                exit_reason = "max-steps reached"
                break
            data = tasks.load_tasks(root)
            task = tasks.select_next_task(data)
            if task is None:
                queued = [t for t in data["tasks"] if t.get("status") == "queued"]
                if queued:
                    by_id = {t["id"]: t for t in data["tasks"]}
                    print("[next_loop] no runnable queued task; waiting on dependencies:", flush=True)
                    for item in queued:
                        print(
                            f"  {item['id']} <- {', '.join(tasks.dependency_status(item, by_id))}",
                            flush=True,
                        )
                    exit_reason = "dependency deadlock"
                    exit_code = 2
                else:
                    print("[next_loop] no queued tasks remain", flush=True)
                break

            # Hard human approval gate: no dataset evaluation/experiment task
            # may be claimed until the human approves the exact design files.
            if task.get("requires_design_approval"):
                approved, why = design.is_approved(root)
                if not approved:
                    print(f"[next_loop] PAUSED awaiting human design approval before {task['id']}: {why}", flush=True)
                    exit_reason = "awaiting design approval"
                    exit_code = 0
                    break

            result = run_attempt(root, args, task)
            attempts += 1
            if result == "queued" and args.retry_delay_seconds > 0:
                time.sleep(args.retry_delay_seconds)
            if args.once:
                exit_reason = "once"
                break

            # If the prerequisite protocol task ended blocked/rejected, queued
            # dataset tasks cannot satisfy dependencies; stop loudly rather
            # than wasting worker sessions.
            if task["id"] == "T00_protocol_freeze" and result in ("blocked", "rejected"):
                data = tasks.load_tasks(root)
                if tasks.select_next_task(data) is None:
                    print(
                        "[next_loop] protocol prerequisite did not complete; stopping with queued tasks waiting",
                        flush=True,
                    )
                    exit_reason = "protocol prerequisite failed"
                    exit_code = 2
                    break

        snapshot = status.read_status(root)
        print(status.format_status_line(snapshot), flush=True)
        write_driver_report(root, attempts, started_at, exit_reason)
        return exit_code
    except (tasks.TaskError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
