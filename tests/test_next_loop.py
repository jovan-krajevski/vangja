"""Offline tests for the lightweight next_loop orchestrator."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from next_loop import design, gate, run_loop, status, tasks
from next_loop.common import TASKS_SCHEMA, read_json, utc_now, write_json_atomic

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tasks_payload(items: list[dict]) -> dict:
    return {"schema": TASKS_SCHEMA, "created_at": utc_now(), "updated_at": utc_now(), "tasks": items}


def _dataset(task_id: str, slug: str, *, deps: list[str] | None = None, required: list[str] | None = None, max_attempts: int = 1) -> dict:
    return {
        "id": task_id,
        "kind": "dataset",
        "dataset_id": f"X_{slug}",
        "slug": slug,
        "title": f"Dataset {slug}",
        "status": "queued",
        "brief": "next_loop/tasks/brief.md",
        "depends_on": deps or [],
        "required_outputs": required or [],
        "acceptance_criteria": ["screened and reported"],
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


def _global(task_id: str, *, deps: list[str] | None = None, required: list[str] | None = None, max_attempts: int = 1) -> dict:
    return {
        "id": task_id,
        "kind": "global",
        "dataset_id": None,
        "slug": None,
        "title": f"Global {task_id}",
        "status": "queued",
        "brief": "next_loop/tasks/brief.md",
        "depends_on": deps or [],
        "required_outputs": required or [],
        "acceptance_criteria": ["done"],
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


def _write_tasks(root: Path, items: list[dict]) -> None:
    (root / "next_loop").mkdir(parents=True, exist_ok=True)
    write_json_atomic(root / "next_loop" / "tasks.json", _tasks_payload(items))
    status.sync_status(root)


def test_gate_accepts_valid_record_and_rejects_threshold_failures():
    good = {
        "access_public": True,
        "licence_verified": True,
        "pair_semantics_ok": True,
        "multiple_origins_non_overlapping": True,
        "context_years": 10,
        "units_eligible": 30,
        "min_origins_per_unit": 2,
        "coverage": 0.8,
        "descriptors": {"annual_r2": 0.2, "oracle_gap": 1.4},
    }
    result = gate.evaluate_suitability(good)
    assert result["accepted"] is True
    assert result["reasons"] == []

    bad = dict(good)
    bad.update(
        {
            "access_public": False,
            "licence_verified": False,
            "context_years": 4.9,
            "units_eligible": 29,
            "min_origins_per_unit": 1,
            "coverage": 0.79,
            "multiple_origins_non_overlapping": False,
        }
    )
    result = gate.evaluate_suitability(bad)
    assert result["accepted"] is False
    joined = "\n".join(result["reasons"])
    for token in ("access_public", "licence_verified", "context_years", "units_eligible", "min_origins_per_unit", "coverage", "multiple_origins_non_overlapping"):
        assert token in joined

    missing = gate.evaluate_suitability({})
    assert missing["accepted"] is False
    assert len(missing["reasons"]) >= 8


def test_task_lifecycle_status_counts_and_rejection_evidence(tmp_path: Path):
    _write_tasks(
        tmp_path,
        [
            _global("T00_protocol_freeze"),
            _dataset("T01_opsd_load", "opsd_load", deps=["T00_protocol_freeze"], required=["fixed_case_studies/opsd_load/README.md"]),
            _dataset("T02_melbourne_pedestrian", "melbourne_pedestrian", deps=["T00_protocol_freeze"]),
            _global("T09_finalize_papers", deps=["T00_protocol_freeze", "T01_opsd_load", "T02_melbourne_pedestrian"]),
        ],
    )
    initial = status.read_status(tmp_path)
    assert initial["total"] == 2 and initial["done"] == 0 and initial["rejected"] == 0 and initial["left"] == 2
    assert status.format_status_line(initial) == "DATASETS done=0/2 · wins=0 · rejected=0 · left=2"

    data = tasks.load_tasks(tmp_path)
    assert tasks.select_next_task(data)["id"] == "T00_protocol_freeze"
    tasks.claim_task(tmp_path, "T00_protocol_freeze")
    tasks.complete_task(tmp_path, "T00_protocol_freeze", summary="protocol frozen")

    data = tasks.load_tasks(tmp_path)
    assert tasks.select_next_task(data)["id"] == "T01_opsd_load"
    tasks.claim_task(tmp_path, "T01_opsd_load")
    with pytest.raises(tasks.TaskError, match="missing required output"):
        tasks.complete_task(tmp_path, "T01_opsd_load", summary="missing", win=True)
    required_file = tmp_path / "fixed_case_studies" / "opsd_load" / "README.md"
    required_file.parent.mkdir(parents=True, exist_ok=True)
    required_file.write_text("# done\n")
    with pytest.raises(tasks.TaskError, match="requires --win"):
        tasks.complete_task(tmp_path, "T01_opsd_load", summary="no win")
    tasks.complete_task(tmp_path, "T01_opsd_load", summary="accepted and win", win=True)
    snap = status.read_status(tmp_path)
    assert (snap["done"], snap["rejected"], snap["left"], snap["vangja_wins"]) == (1, 0, 1, 1)

    tasks.claim_task(tmp_path, "T02_melbourne_pedestrian")
    tasks.reject_task(tmp_path, "T02_melbourne_pedestrian", reason="licence unverified")
    snap = status.read_status(tmp_path)
    assert (snap["done"], snap["rejected"], snap["left"], snap["vangja_wins"]) == (1, 1, 0, 1)
    assert status.format_status_line(snap) == "DATASETS done=1/2 · wins=1 · rejected=1 · left=0"
    csv_text = (tmp_path / "next_loop" / "rejections.csv").read_text()
    assert "T02_melbourne_pedestrian" in csv_text and "licence unverified" in csv_text
    assert (tmp_path / "next_loop" / "rejections" / "T02_melbourne_pedestrian.json").exists()

    data = tasks.load_tasks(tmp_path)
    assert tasks.select_next_task(data)["id"] == "T09_finalize_papers"
    tasks.claim_task(tmp_path, "T09_finalize_papers")
    tasks.complete_task(tmp_path, "T09_finalize_papers", summary="final")
    final = tasks.load_tasks(tmp_path)
    assert tasks.select_next_task(final) is None


def test_stale_active_recovery_and_retry_blocked(tmp_path: Path):
    _write_tasks(tmp_path, [_global("T00_protocol_freeze", max_attempts=2)])
    tasks.claim_task(tmp_path, "T00_protocol_freeze")
    assert tasks.load_tasks(tmp_path)["tasks"][0]["status"] == "active"
    recovered = tasks.recover_stale_active(tmp_path)
    assert recovered == ["T00_protocol_freeze"]
    assert tasks.load_tasks(tmp_path)["tasks"][0]["status"] == "queued"
    tasks.claim_task(tmp_path, "T00_protocol_freeze")
    tasks.block_task(tmp_path, "T00_protocol_freeze", reason="transient")
    assert tasks.load_tasks(tmp_path)["tasks"][0]["status"] == "blocked"
    assert tasks.requeue_blocked(tmp_path) == ["T00_protocol_freeze"]
    assert tasks.load_tasks(tmp_path)["tasks"][0]["status"] == "queued"


def test_driver_runs_fresh_worker_stub_and_updates_status(tmp_path: Path, monkeypatch):
    (tmp_path / "NEW_LOOP.MD").write_text("# test prompt\nFollow the contract.\n")
    (tmp_path / "next_loop" / "tasks").mkdir(parents=True)
    (tmp_path / "next_loop" / "tasks" / "brief.md").write_text("# brief\nDo the thing.\n")
    items = [
        _global("T00_protocol_freeze"),
        _dataset("T01_opsd_load", "opsd_load", deps=["T00_protocol_freeze"], required=["fixed_case_studies/opsd_load/README.md"]),
    ]
    _write_tasks(tmp_path, items)

    stub = tmp_path / "stub_pi.py"
    stub.write_text(
        "#!" + sys.executable + "\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from next_loop import tasks\n"
        "root = Path(os.environ['NEXT_LOOP_ROOT'])\n"
        "task = os.environ['NEXT_LOOP_TASK']\n"
        "prompt = sys.stdin.read()\n"
        "assert 'DRIVER ASSIGNMENT' in prompt and task in prompt\n"
        "out = root / 'fixed_case_studies' / 'opsd_load' / 'README.md'\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text('# stub dataset\\n')\n"
        "if task == 'T00_protocol_freeze':\n"
        "    tasks.complete_task(root, task, summary='protocol frozen by stub')\n"
        "elif task == 'T01_opsd_load':\n"
        "    tasks.complete_task(root, task, summary='dataset done by stub', win=True)\n"
        "print('stub done')\n"
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)

    rc = run_loop.main(["--root", str(tmp_path), "--pi-command", str(stub), "--retry-delay-seconds", "0"])
    assert rc == 0
    data = tasks.load_tasks(tmp_path)
    assert [t["status"] for t in data["tasks"]] == ["done", "done"]
    assert data["tasks"][1]["win"] is True
    snap = status.read_status(tmp_path)
    assert snap["done"] == 1 and snap["total"] == 1 and snap["vangja_wins"] == 1 and snap["left"] == 0
    assert (tmp_path / "next_loop" / "logs" / "driver.jsonl").exists()
    assert (tmp_path / "next_loop" / "DRIVER_REPORT.md").exists()
    logs = list((tmp_path / "next_loop" / "logs").glob("T01_opsd_load_attempt1_*.log"))
    assert logs and "stub done" in logs[0].read_text()
    # Worker command must disable the old extensions/guards.
    driver_log = [json.loads(line) for line in (tmp_path / "next_loop" / "logs" / "driver.jsonl").read_text().splitlines()]
    argv = driver_log[0]["argv"]
    assert "--print" in argv and "--approve" in argv and "--no-extensions" in argv and "--no-mcp" in argv


def test_driver_blocks_after_exhausted_attempts(tmp_path: Path):
    (tmp_path / "NEW_LOOP.MD").write_text("# test prompt\n")
    (tmp_path / "next_loop" / "tasks").mkdir(parents=True)
    (tmp_path / "next_loop" / "tasks" / "brief.md").write_text("# brief\n")
    _write_tasks(tmp_path, [_global("T00_protocol_freeze", max_attempts=1), _dataset("T01_opsd_load", "opsd_load", deps=["T00_protocol_freeze"])])
    stub = tmp_path / "stub_fail.py"
    stub.write_text("#!" + sys.executable + "\nimport sys\nprint('nope', file=sys.stderr)\nsys.exit(7)\n")
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    rc = run_loop.main(["--root", str(tmp_path), "--pi-command", str(stub), "--retry-delay-seconds", "0"])
    assert rc == 2  # dataset task remains queued behind blocked protocol prerequisite
    data = tasks.load_tasks(tmp_path)
    assert data["tasks"][0]["status"] == "blocked"
    assert data["tasks"][1]["status"] == "queued"
    driver_log = [json.loads(line) for line in (tmp_path / "next_loop" / "logs" / "driver.jsonl").read_text().splitlines()]
    assert driver_log[0]["returncode"] == 7
    assert driver_log[0]["status_after"] == "active"  # recorded when the worker exited, before the driver blocked it


def test_design_approval_hashes_and_invalidation(tmp_path: Path):
    (tmp_path / "next_loop" / "design").mkdir(parents=True)
    (tmp_path / "next_loop" / "tasks.json").write_text(
        json.dumps(
            _tasks_payload([_dataset("T01_opsd_load", "opsd_load")])
        )
    )
    summary = tmp_path / "next_loop" / "design" / "DESIGN_SUMMARY.md"
    common = tmp_path / "next_loop" / "design" / "DESIGN_COMMON.md"
    proposal = tmp_path / "next_loop" / "design" / "opsd_load_DESIGN.md"
    common.write_text("# common\n")
    summary.write_text("# summary\n")
    proposal.write_text("# design\n")

    approved, reason = design.is_approved(tmp_path)
    assert approved is False and "no recorded design approval" in reason
    design.approve(tmp_path, note="test approval")
    approved, reason = design.is_approved(tmp_path)
    assert approved is True and "hashes match" in reason
    proposal.write_text("# changed design\n")
    approved, reason = design.is_approved(tmp_path)
    assert approved is False and "design documents changed after approval" in reason
    design.revoke(tmp_path)
    approved, reason = design.is_approved(tmp_path)
    assert approved is False and "no recorded design approval" in reason


def test_driver_pauses_for_design_approval_and_resumes_after_approve(tmp_path: Path):
    (tmp_path / "NEW_LOOP.MD").write_text("# test prompt\n")
    (tmp_path / "next_loop" / "tasks").mkdir(parents=True)
    (tmp_path / "next_loop" / "design").mkdir(parents=True)
    (tmp_path / "next_loop" / "tasks" / "brief.md").write_text("# brief\n")
    t00 = _global("T00_protocol_freeze")
    d01 = _global("D01_design_proposals")
    d01["kind"] = "design"
    d01["depends_on"] = ["T00_protocol_freeze"]
    d01["required_outputs"] = [
        "next_loop/design/DESIGN_COMMON.md",
        "next_loop/design/DESIGN_SUMMARY.md",
        "next_loop/design/opsd_load_DESIGN.md",
    ]
    t01 = _dataset("T01_opsd_load", "opsd_load", deps=["T00_protocol_freeze", "D01_design_proposals"])
    t01["requires_design_approval"] = True
    _write_tasks(tmp_path, [t00, d01, t01])

    stub = tmp_path / "stub_design.py"
    stub.write_text(
        "#!" + sys.executable + "\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from next_loop import tasks\n"
        "root = Path(os.environ['NEXT_LOOP_ROOT'])\n"
        "task = os.environ['NEXT_LOOP_TASK']\n"
        "prompt = sys.stdin.read()\n"
        "with (root / 'next_loop' / 'calls.txt').open('a') as f: f.write(task + '\\n')\n"
        "if task == 'D01_design_proposals':\n"
        "    (root / 'next_loop' / 'design' / 'DESIGN_SUMMARY.md').write_text('# summary\\n')\n"
        "    (root / 'next_loop' / 'design' / 'DESIGN_COMMON.md').write_text('# common\\n')\n"
        "    (root / 'next_loop' / 'design' / 'opsd_load_DESIGN.md').write_text('# opsd design\\n')\n"
        "if task == 'T01_opsd_load':\n"
        "    tasks.complete_task(root, task, summary='dataset done after approval', win=True)\n"
        "else:\n"
        "    tasks.complete_task(root, task, summary='done by stub')\n"
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)

    rc = run_loop.main(["--root", str(tmp_path), "--pi-command", str(stub), "--retry-delay-seconds", "0"])
    assert rc == 0
    data = tasks.load_tasks(tmp_path)
    statuses = {t["id"]: t["status"] for t in data["tasks"]}
    assert statuses == {"T00_protocol_freeze": "done", "D01_design_proposals": "done", "T01_opsd_load": "queued"}
    calls = (tmp_path / "next_loop" / "calls.txt").read_text().splitlines()
    assert calls == ["T00_protocol_freeze", "D01_design_proposals"]
    report = (tmp_path / "next_loop" / "DRIVER_REPORT.md").read_text()
    assert "awaiting design approval" in report
    # dry-run also reports the pause and does not run anything
    assert run_loop.main(["--root", str(tmp_path), "--pi-command", str(stub), "--dry-run"]) == 0

    design.approve(tmp_path, note="approved after review")
    rc = run_loop.main(["--root", str(tmp_path), "--pi-command", str(stub), "--retry-delay-seconds", "0"])
    assert rc == 0
    data = tasks.load_tasks(tmp_path)
    assert {t["id"]: t["status"] for t in data["tasks"]} == {
        "T00_protocol_freeze": "done",
        "D01_design_proposals": "done",
        "T01_opsd_load": "done",
    }
    snap = status.read_status(tmp_path)
    assert snap["done"] == 1 and snap["vangja_wins"] == 1 and snap["left"] == 0
    calls = (tmp_path / "next_loop" / "calls.txt").read_text().splitlines()
    assert calls[-1] == "T01_opsd_load"

