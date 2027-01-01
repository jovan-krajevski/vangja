"""Autonomous development-campaign engine for the Vangja challenge loop.

The engine is a serial, resumable state machine.  It performs preflight,
fixture verification, structural probes, the full four-family development
baseline, seeds a hypothesis backlog, and evaluates candidate experiments one
at a time.  Candidate implementation and analysis are delegated by the Pi
extension to serial fresh subagents; this module prepares prompts and consumes
their structured result files.  It never commits, pushes, tags or amends git.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import models as models_mod
from .artifacts import (
    attach_manifest_data_hashes,
    environment_fingerprint,
    git_metadata,
    initialize_run,
    load_run_state,
    load_top_state,
    new_run_id,
    now_iso,
    preflight_checks,
    read_json,
    relative_to_root,
    sha256_file,
    write_json,
    write_run_state,
)
from .fixtures import (
    DATASET_IDS,
    fixture_dir,
    prepare_fixture,
    verify_fixture,
)
from .models import MODEL_CASES
from .paths import (
    BEHAVIOR_CHANGE_LEDGER,
    BEHAVIOR_CHANGE_LEDGER_REL,
    CAMPAIGN_PAUSED_STATUSES,
    CAMPAIGN_TERMINAL_STATUSES,
    CAMPAIGNS,
    DEFAULT_CAMPAIGN_HOURS,
    IMPROVEMENT_MARGIN,
    ROOT,
    ensure_directories,
)
from .probes import run_spec_probes
from .specs import SpecError, append_challenge_log, discover_specs, resolve_spec

CAMPAIGN_SCHEMA = "challenge-campaign-1"
BACKUP_ROOTS = (
    "src/vangja",
    "tests",
    "loop/dev/challenge/specs",
    BEHAVIOR_CHANGE_LEDGER_REL,
)
METRIC_KEYS = {
    "mse",
    "rmse",
    "mae",
    "mape",
    "mean_rmse",
    "mean_mae",
    "relative_mae",
    "interval_midpoint_mae",
    "interval_coverage_error_95",
    "interval_score_95",
}
SKIP_RECURSE_KEYS = {
    "fit_info",
    "fit_config",
    "source_fit_config",
    "gate",
    "environment",
    "manifest",
    "data",
}
MODEL_CASE_ORDER = list(MODEL_CASES.keys())
LEDGER_TARGET_CASES = {
    "A1": ["M2-PARTIAL", "M2-RADKTE-HIER", "M3-RADKTE"],
    "A16": ["M2-UNIFORM"],
    "A17": ["M2-NORMAL", "M2-BETA"],
    "A18": ["M2-NORMAL"],
    "A19": ["M3-STOCKS", "M4-STOCKS"],
    "A20": ["M4-SYNTHETIC"],
    "A21": ["M3-STOCKS", "M4-STOCKS"],
    "CORE-18": ["M1-AIR-INFER"],
    "CORE-19": ["M1-AIR-ADD", "M1-AIR-MULT"],
    "CORE-20": ["M1-AIR-ADD", "M1-AIR-MULT"],
    "CORE-21": ["M1-AIR-ADD", "M1-AIR-MULT", "M1-AIR-INFER"],
    "UTIL-8": ["M1-AIR-ADD", "M1-AIR-MULT", "M1-AIR-INFER"],
}


# ---------------------------------------------------------------------------
# Basic paths and durable state
# ---------------------------------------------------------------------------


def campaign_dir(campaign_id: str) -> Path:
    return CAMPAIGNS / campaign_id


def campaign_file(campaign_id: str, name: str) -> Path:
    return campaign_dir(campaign_id) / name


def load_campaign(campaign_id: str) -> dict[str, Any]:
    return read_json(campaign_file(campaign_id, "campaign.json"), {}) or {}


def _latest_resumable_campaign_id() -> str | None:
    """Find the newest still-active/paused campaign if top state is stale."""
    if not CAMPAIGNS.exists():
        return None
    candidates: list[tuple[str, str]] = []
    for path in CAMPAIGNS.glob("*/campaign.json"):
        data = read_json(path, {}) or {}
        if data.get("status") in ({"running"} | CAMPAIGN_PAUSED_STATUSES):
            campaign_id = data.get("campaign_id") or path.parent.name
            candidates.append((str(data.get("updated_at") or ""), campaign_id))
    if not candidates:
        return None
    candidates.sort()
    return candidates[-1][1]


def _now_utc() -> _dt.datetime:
    return _dt.datetime.now(_dt.UTC)


def _parse_until(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = _dt.datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"invalid --until timestamp {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.UTC)
    return parsed.astimezone(_dt.UTC).replace(microsecond=0).isoformat()


def _deadline_for(hours: float | None, until: str | None) -> str | None:
    parsed_until = _parse_until(until)
    if parsed_until:
        return parsed_until
    if hours is not None and float(hours) == 0.0:
        return None
    effective = DEFAULT_CAMPAIGN_HOURS if hours is None else float(hours)
    if effective <= 0:
        return None
    return (
        (_now_utc() + _dt.timedelta(hours=effective)).replace(microsecond=0).isoformat()
    )


def _deadline_passed(campaign: dict[str, Any]) -> bool:
    deadline = (campaign.get("budget") or {}).get("deadline")
    if not deadline:
        return False
    try:
        parsed = _dt.datetime.fromisoformat(str(deadline))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_dt.UTC)
        return _now_utc() >= parsed
    except ValueError:
        return False


def _budget_exhausted(campaign: dict[str, Any]) -> tuple[bool, str]:
    if _deadline_passed(campaign):
        return True, "deadline"
    limit = (campaign.get("budget") or {}).get("max_experiments")
    if limit is not None and int(campaign.get("experiments_completed", 0)) >= int(
        limit
    ):
        return True, "max_experiments"
    return False, ""


def _pending_hypotheses(campaign: dict[str, Any]) -> list[dict[str, Any]]:
    return [h for h in campaign.get("hypotheses", []) if h.get("status") == "pending"]


def _sync_run_state(campaign: dict[str, Any]) -> None:
    campaign_id = campaign["campaign_id"]
    run_state = load_run_state(campaign_id)
    if not run_state:
        _, run_state = initialize_run(
            run_id=campaign_id,
            mode="run_all",
            command="run_all",
            args=campaign.get("args") or {},
        )
    run_state["mode"] = "run_all"
    run_state["command"] = "run_all"
    run_state["campaign_id"] = campaign_id
    run_state["campaign_path"] = relative_to_root(campaign_dir(campaign_id))
    run_state["campaign_status"] = campaign.get("status")
    run_state["status"] = campaign.get("status")
    run_state["finished_at"] = campaign.get("finished_at")
    run_state["started_at"] = campaign.get("started_at")
    run_state["updated_at"] = now_iso()
    run_state["experiments_completed"] = campaign.get("experiments_completed", 0)
    run_state["accepted_experiments"] = campaign.get("accepted_experiments", 0)
    run_state["pending_hypotheses"] = len(_pending_hypotheses(campaign))
    run_state["needs_human_review"] = sum(
        1
        for h in campaign.get("hypotheses", [])
        if h.get("status") == "needs_human_review"
    )
    run_state["findings"] = campaign.get("findings", [])
    run_state["changed_files"] = _relative_changed_files()
    run_state["reversions"] = campaign.get("reversions", [])
    run_state["report_path"] = campaign.get("report_path")
    run_state["summary_path"] = campaign.get("summary_path")
    run_state["pending_manual_commands"] = []
    run_state["queue"] = [
        {
            "spec_id": h.get("id"),
            "title": h.get("title"),
            "status": h.get("status"),
            "attempts": h.get("attempts", 0),
            "note": h.get("decision_reason", ""),
        }
        for h in campaign.get("hypotheses", [])
    ]
    # Strip large nested experiment payloads from run state before writing it.
    campaign_summary = {
        "campaign_id": campaign_id,
        "status": campaign.get("status"),
        "stage": campaign.get("stage"),
        "experiments_completed": campaign.get("experiments_completed", 0),
        "accepted_experiments": campaign.get("accepted_experiments", 0),
        "hypotheses_total": len(campaign.get("hypotheses", [])),
        "hypotheses_pending": len(_pending_hypotheses(campaign)),
        "coverage_cases": len(campaign.get("best_metrics", {}).get("cases", {})),
    }
    run_state["campaign"] = campaign_summary
    write_run_state(campaign_id, run_state)


def save_campaign(campaign: dict[str, Any], *, touch: bool = True) -> None:
    if touch:
        campaign["updated_at"] = now_iso()
    write_json(campaign_file(campaign["campaign_id"], "campaign.json"), campaign)
    _sync_run_state(campaign)


def initialize_campaign(
    run_id: str | None = None,
    *,
    fresh: bool = False,
    hours: float | None = None,
    until: str | None = None,
    max_experiments: int | None = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    ensure_directories()
    if fresh:
        campaign_id = run_id or new_run_id("challenge")
    else:
        top = load_top_state()
        campaign_id = run_id or (
            top.get("run_id") if top.get("mode") == "run_all" else None
        )
        if (
            not campaign_id
            or not (campaign_dir(campaign_id) / "campaign.json").exists()
        ):
            campaign_id = _latest_resumable_campaign_id()
        campaign_id = campaign_id or new_run_id("challenge")
    existing = load_campaign(campaign_id) if not fresh else {}
    if existing:
        status = existing.get("status")
        if status in CAMPAIGN_TERMINAL_STATUSES:
            return existing
        # Resume from a paused checkpoint; extend the invocation deadline unless
        # an explicit budget was supplied.
        if status in CAMPAIGN_PAUSED_STATUSES:
            existing["status"] = "running"
            existing["finished_at"] = None
            existing["finish_reason"] = None
            if existing.get("paused_reason"):
                existing["last_paused_reason"] = existing.pop("paused_reason")
            existing["resumed_at"] = now_iso()
            if until is not None or hours is not None:
                existing["budget"]["deadline"] = _deadline_for(hours, until)
            elif existing.get("budget", {}).get("deadline"):
                stored_hours = existing["budget"].get("hours", DEFAULT_CAMPAIGN_HOURS)
                existing["budget"]["deadline"] = _deadline_for(stored_hours, None)
            if max_experiments is not None:
                existing["budget"]["max_experiments"] = int(max_experiments)
            existing["resumed_count"] = int(existing.get("resumed_count", 0)) + 1
        elif hours is not None or until is not None:
            existing["budget"]["deadline"] = _deadline_for(hours, until)
        if max_attempts:
            existing["budget"]["max_attempts"] = int(max_attempts)
        existing["args"] = {
            **(existing.get("args") or {}),
            "hours": hours,
            "until": until,
            "max_experiments": max_experiments,
        }
        save_campaign(existing)
        return existing

    initialize_run(
        run_id=campaign_id,
        mode="run_all",
        command="run_all",
        args={
            "hours": hours,
            "until": until,
            "max_experiments": max_experiments,
        },
        resume=False,
    )
    git = git_metadata()
    env = environment_fingerprint()
    campaign: dict[str, Any] = {
        "schema_version": CAMPAIGN_SCHEMA,
        "campaign_id": campaign_id,
        "run_id": campaign_id,
        "started_at": now_iso(),
        "updated_at": now_iso(),
        "finished_at": None,
        "status": "running",
        "stage": "preflight",
        "args": {"hours": hours, "until": until, "max_experiments": max_experiments},
        "budget": {
            "hours": DEFAULT_CAMPAIGN_HOURS if hours is None else float(hours),
            "deadline": _deadline_for(hours, until),
            "max_experiments": max_experiments,
            "max_attempts": max(1, int(max_attempts)),
            "improvement_margin": IMPROVEMENT_MARGIN,
        },
        "working_tree_start": git,
        "environment_fingerprint": hashlib.sha256(
            json.dumps(env, sort_keys=True).encode()
        ).hexdigest(),
        "preflight": None,
        "fixtures": None,
        "probes": None,
        "baseline_tests": None,
        "baseline_cases": {},
        "baseline_cursor": 0,
        "baselines": {"cases": {}},
        "best_metrics": {"cases": {}},
        "hypotheses": [],
        "hypotheses_seeded": False,
        "experiments_completed": 0,
        "accepted_experiments": 0,
        "experiment_sequence": 0,
        "current_experiment_id": None,
        "experiments": [],
        "decisions": [],
        "reversions": [],
        "findings": [],
        "final_tests": None,
        "final_coverage_source": None,
        "report_path": None,
        "summary_path": None,
        "resumed_count": 0,
    }
    directory = campaign_dir(campaign_id)
    for child in ("experiments", "checkpoints", "artifacts"):
        (directory / child).mkdir(parents=True, exist_ok=True)
    save_campaign(campaign)
    return campaign


def pause_campaign(campaign_id: str, reason: str) -> dict[str, Any]:
    """Persist a resumable checkpoint pause without rejecting the experiment."""
    campaign = load_campaign(campaign_id)
    if not campaign:
        raise ValueError(f"unknown campaign {campaign_id!r}")
    if campaign.get("status") in CAMPAIGN_TERMINAL_STATUSES:
        return campaign
    campaign["status"] = "paused_checkpoint"
    campaign["paused_reason"] = str(reason)
    campaign["finished_at"] = None
    campaign["finish_reason"] = None
    save_campaign(campaign)
    _write_checkpoint(campaign, "paused_checkpoint")
    return campaign


# ---------------------------------------------------------------------------
# File snapshots, rollback and metric comparison helpers
# ---------------------------------------------------------------------------


def _relative_changed_files() -> list[str]:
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
    paths = []
    for line in proc.stdout.splitlines():
        if len(line) >= 4:
            paths.append(line[3:].strip())
    return sorted(set(paths))


def _iter_backup_files() -> list[Path]:
    files: list[Path] = []
    for rel in BACKUP_ROOTS:
        path = ROOT / rel
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if not child.is_file():
                    continue
                if "__pycache__" in child.parts or child.suffix in {".pyc", ".pyo"}:
                    continue
                files.append(child)
    return files


def _rel_to_campaign_root(path: Path) -> Path:
    try:
        return Path(path).resolve().relative_to(ROOT.resolve())
    except ValueError:
        return Path(relative_to_root(path))


def _backup_workspace(experiment_dir: Path) -> dict[str, str]:
    backup_root = experiment_dir / "backups"
    if backup_root.exists():
        shutil.rmtree(backup_root)
    manifest: dict[str, str] = {}
    for path in _iter_backup_files():
        rel = _rel_to_campaign_root(path)
        target = backup_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest[str(rel)] = sha256_file(path)
    write_json(experiment_dir / "backup_manifest.json", manifest)
    return manifest


def _changed_since_backup(manifest: dict[str, str]) -> list[dict[str, str]]:
    current: dict[str, str] = {}
    for path in _iter_backup_files():
        rel = _rel_to_campaign_root(path)
        current[str(rel)] = sha256_file(path)
    changes: list[dict[str, str]] = []
    for rel, digest in sorted(current.items()):
        if rel not in manifest:
            changes.append({"path": rel, "change": "added"})
        elif manifest[rel] != digest:
            changes.append({"path": rel, "change": "modified"})
    for rel in sorted(manifest):
        if rel not in current:
            changes.append({"path": rel, "change": "deleted"})
    return changes


def _restore_backup(experiment_dir: Path, manifest: dict[str, str]) -> list[str]:
    backup_root = experiment_dir / "backups"
    restored: list[str] = []
    # Restore missing/modified baseline files.
    for rel in sorted(manifest):
        src = backup_root / rel
        dst = ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        restored.append(rel)
    # Remove files added since the snapshot inside the covered roots.
    for path in list(_iter_backup_files()):
        rel = str(_rel_to_campaign_root(path))
        if rel not in manifest:
            path.unlink()
            restored.append(rel)
    return sorted(set(restored))


def _patch_text() -> str:
    proc = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        check=False,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )
    return proc.stdout


def _run_log(
    cmd: list[str],
    *,
    log_path: Path,
    timeout: int = 3600,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    started = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    merged_env = os.environ.copy()
    merged_env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env:
        merged_env.update(env)
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=merged_env,
        )
        stdout, stderr, code, timed_out = (
            proc.stdout,
            proc.stderr,
            proc.returncode,
            False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = (exc.stderr or "") + f"\ncommand timed out after {timeout}s"
        code = 124
        timed_out = True
    duration = round(time.time() - started, 3)
    log_path.write_text(
        f"$ {' '.join(cmd)}\n\n--- STDOUT ---\n{stdout}\n\n--- STDERR ---\n{stderr}\n",
        encoding="utf-8",
    )
    return {
        "cmd": cmd,
        "returncode": code,
        "timed_out": timed_out,
        "duration_s": duration,
        "log_path": relative_to_root(log_path),
        "stdout_tail": stdout[-3000:],
        "stderr_tail": stderr[-3000:],
    }


def _extract_metrics(result: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}

    def walk(obj: Any, prefix: list[str], depth: int = 0) -> None:
        if depth > 10:
            return
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in SKIP_RECURSE_KEYS:
                    continue
                if (
                    key in METRIC_KEYS
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ):
                    val = float(value)
                    if math.isfinite(val):
                        metrics[".".join(prefix + [str(key)])] = val
                elif isinstance(value, (dict, list)):
                    walk(value, prefix + [str(key)], depth + 1)
        elif isinstance(obj, list):
            for index, item in enumerate(obj):
                if isinstance(item, (dict, list)):
                    walk(item, prefix + [str(index)], depth + 1)

    walk(result, [])
    return {key.removeprefix("metrics."): value for key, value in metrics.items()}


def _compare_metrics(
    baseline_cases: dict[str, Any],
    candidate_results: dict[str, dict[str, Any]],
    case_ids: list[str],
    *,
    improvement_margin: float = IMPROVEMENT_MARGIN,
) -> dict[str, Any]:
    improvements: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    missing: list[str] = []
    per_case: dict[str, Any] = {}
    for case_id in case_ids:
        base = baseline_cases.get(case_id) or {}
        base_metrics = base.get("metrics") or _extract_metrics(base.get("result") or {})
        base_status = base.get("status", "unknown")
        cand_raw = candidate_results.get(case_id)
        if cand_raw is None:
            missing.append(case_id)
            per_case[case_id] = {"status": "missing"}
            continue
        # Always flatten candidate metrics through the same extractor as the
        # baseline.  Some model cases expose top-level ``metrics`` as a nested
        # per-series mapping (Model 2 / Model 4), while others expose flat
        # metrics (Model 1) or nested variant/arm mappings.  Taking
        # ``cand_raw["metrics"]`` raw would compare nested keys against the
        # baseline's flattened dot-path keys and falsely report every metric
        # as "candidate metric missing".
        cand_metrics = _extract_metrics(cand_raw)
        cand_status = cand_raw.get("status", "unknown")
        tolerance = (
            float(MODEL_CASES[case_id].tolerance) if case_id in MODEL_CASES else 0.05
        )
        case_info: dict[str, Any] = {
            "baseline_status": base_status,
            "candidate_status": cand_status,
            "baseline_metrics": base_metrics,
            "candidate_metrics": cand_metrics,
            "improvements": [],
            "regressions": [],
        }
        if cand_status == "failed" and base_status != "failed":
            regressions.append(
                {
                    "case_id": case_id,
                    "metric": "status",
                    "reason": "candidate failed while baseline passed",
                }
            )
            case_info["regressions"].append("status:failed")
        for metric, base_value in base_metrics.items():
            if metric not in cand_metrics:
                regressions.append(
                    {
                        "case_id": case_id,
                        "metric": metric,
                        "reason": "candidate metric missing",
                    }
                )
                case_info["regressions"].append(f"{metric}:missing")
                continue
            cand_value = cand_metrics[metric]
            limit_hi = base_value * (1.0 + tolerance)
            limit_lo = base_value * (1.0 - improvement_margin)
            # Allow tiny absolute slack around zero.
            slack = 1e-12
            if cand_value > limit_hi + slack:
                entry = {
                    "case_id": case_id,
                    "metric": metric,
                    "baseline": base_value,
                    "candidate": cand_value,
                    "delta_pct": (
                        (cand_value - base_value) / abs(base_value) * 100.0
                        if base_value
                        else None
                    ),
                }
                regressions.append(entry)
                case_info["regressions"].append(metric)
            elif cand_value < limit_lo - slack:
                entry = {
                    "case_id": case_id,
                    "metric": metric,
                    "baseline": base_value,
                    "candidate": cand_value,
                    "delta_pct": (
                        (cand_value - base_value) / abs(base_value) * 100.0
                        if base_value
                        else None
                    ),
                }
                improvements.append(entry)
                case_info["improvements"].append(metric)
        per_case[case_id] = case_info
    return {
        "case_ids": case_ids,
        "improvements": improvements,
        "regressions": regressions,
        "missing": missing,
        "has_improvement": bool(improvements),
        "has_regression": bool(regressions) or bool(missing),
        "per_case": per_case,
        "improvement_margin": improvement_margin,
    }


def _parse_json_response(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    candidates = [raw]
    if "```" in raw:
        chunks = raw.split("```")
        for chunk in chunks:
            body = chunk.strip()
            if body.startswith("json"):
                body = body[4:].strip()
            if body.startswith("{") and body.endswith("}"):
                candidates.append(body)
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


# ---------------------------------------------------------------------------
# Hypothesis backlog seeding
# ---------------------------------------------------------------------------


def _default_hypotheses() -> list[dict[str, Any]]:
    def hyp(
        hid: str,
        title: str,
        area: str,
        spec_id: str,
        target_cases: list[str],
        prompt_focus: str,
        source: str,
        priority: int,
    ) -> dict[str, Any]:
        return {
            "id": hid,
            "title": title,
            "area": area,
            "spec_id": spec_id,
            "target_cases": target_cases,
            "guardrail_cases": list(MODEL_CASE_ORDER),
            "expected_direction": "improve",
            "prompt_focus": prompt_focus,
            "source": source,
            "priority": priority,
            "status": "pending",
            "attempts": 0,
        }

    return [
        hyp(
            "H-001-uniform-shared-anchor",
            "Challenge UniformConstant shared_anchor usage and partial-pooling benefit",
            "components",
            "components/uniform-constant-shared-anchor",
            ["M2-UNIFORM", "M4-SMARTHOME"],
            "Inspect UniformConstant.shared_anchor, pooling and prediction. Test whether fixing/using it improves partial-pooled TimeSeers and smart-home results while preserving identifiability.",
            "loop/02-challenge-loop-guide.md §0.1.7.1(2); loop/BEHAVIOR_CHANGE_LEDGER.md A7/A9",
            100,
        ),
        hyp(
            "H-002-constant-operator-vs-anchor",
            "Compare Uniform/Normal/BetaConstant ** versus * and anchor semantics",
            "components",
            "components/constants-operator-conventions",
            ["M2-UNIFORM", "M2-NORMAL", "M2-BETA", "M3-SMARTHOME", "M4-SMARTHOME"],
            "Inspect the centered `**` versus raw `*` operator semantics for constants, including NormalConstant/BetaConstant anchors and transfer. Implement the best mathematically defensible convention and measure it on development cases.",
            "loop/02-challenge-loop-guide.md §0.1.7.1(1,3); specs/components/constants-operator-conventions.md",
            95,
        ),
        hyp(
            "H-003-linear-trend-delta-prior",
            "Challenge LinearTrend partial-parametric delta_shared Normal versus matched-variance Laplace",
            "components",
            "components/linear-trend-partial-parametric-delta-prior",
            ["M2-PARTIAL", "M2-RADTKE-HIER", "M3-RADTKE"],
            "Compare Laplace (std/sqrt(2)) against old Normal and matched-variance Normal (sigma=std) for partial-pooling parametric delta_shared. Keep the variant that improves development accuracy/identifiability without guardrail regression.",
            "loop/BEHAVIOR_CHANGE_LEDGER.md A1 (EMPIRICAL DECISION NEEDED)",
            90,
        ),
        hyp(
            "H-004-fourier-shift-for-tune",
            "Challenge FourierSeasonality shift_for_tune transfer behavior",
            "components",
            "components/fourier-shift-for-tune",
            ["M3-RADTKE", "M3-SMARTHOME", "M4-RADTKE"],
            "Inspect shift_for_tune training/prediction and seasonal phase transfer. Test whether shift handling improves transferred seasonal fits and retains phase-invariant regularization.",
            "loop/BEHAVIOR_CHANGE_LEDGER.md A4 (EMPIRICAL DECISION NEEDED)",
            85,
        ),
        hyp(
            "H-005-uniform-transfer-anchor",
            "Challenge UniformConstant parametric/prior_from_idata transfer and clipping",
            "components",
            "components/uniform-constant",
            ["M3-SMARTHOME", "M4-SMARTHOME"],
            "Inspect source-moment transfer, c_sigma scale, bounds clipping and anchored singleton behavior for UniformConstant; improve transfer stability and downstream metrics.",
            "loop/BEHAVIOR_CHANGE_LEDGER.md A7/A9/A10; specs/components/uniform-constant.md",
            80,
        ),
        hyp(
            "H-006-normal-beta-constants",
            "Challenge NormalConstant and BetaConstant transfer/anchors and operator behavior",
            "components",
            "components/normal-constant",
            ["M2-NORMAL", "M2-BETA", "M3-SMARTHOME"],
            "Investigate NormalConstant/BetaConstant moments, Beta-space hierarchy/transfer, support clipping and whether anchor parameters are needed; improve development results where justified.",
            "loop/02-challenge-loop-guide.md §0.1.7.1(3); components specs",
            75,
        ),
        hyp(
            "H-007-transfer-regularization",
            "Challenge trend/seasonality transfer regularization gates and scales",
            "core",
            "core/transfer-regularization-potentials",
            ["M3-RADTKE", "M3-SMARTHOME", "M3-STOCKS", "M4-RADTKE"],
            "Inspect transfer potential signs, gates, loss scaling and n_obs normalization; test mathematically justified adjustments on transfer development cases.",
            "specs/core/transfer-regularization-potentials.md; loop/BEHAVIOR_CHANGE_LEDGER.md regularization notes",
            70,
        ),
        hyp(
            "H-008-prediction-scaling-uncertainty",
            "Challenge inverse scaling, component columns and MAP uncertainty behavior",
            "core",
            "core/prediction-inverse-scaling-uncertainty",
            ["M1-AIR-ADD", "M1-AIR-MULT", "M2-PARTIAL"],
            "Inspect component/yhat scaling, future grid and MAP uncertainty calibration; improve forecast accuracy or interval behavior without changing unrelated contracts.",
            "specs/core/prediction-inverse-scaling-uncertainty.md",
            65,
        ),
    ]


def _ledger_status_text(section: str) -> str:
    """Extract the **Status:** block of one ledger entry as plain text."""
    import re

    match = re.search(
        r"\*\*Status:\*\*(.*?)(?=\n\s*-\s*\*\*|\n\s*\n|\Z)",
        section,
        flags=re.DOTALL,
    )
    if not match:
        return ""
    return " ".join(match.group(1).replace("*", " ").split()).lower()


def _ledger_target_cases(ledger_id: str, title: str, section: str) -> list[str]:
    """Choose measurable development cases for a ledger empirical entry."""
    if ledger_id in LEDGER_TARGET_CASES:
        return [case for case in LEDGER_TARGET_CASES[ledger_id] if case in MODEL_CASES]
    text = f"{title} {section}".lower()
    if (
        "uniformconstant" in text
        or "uniform constant" in text
        or "shared_anchor" in text
    ):
        return ["M2-UNIFORM"]
    if "normalconstant" in text or "normal constant" in text:
        return ["M2-NORMAL"]
    if "betaconstant" in text or "beta constant" in text:
        return ["M2-BETA"]
    if any(token in text for token in ("transfer", "stock", "seasonal", "fourier")):
        return [
            case
            for case in (
                "M3-RADKTE",
                "M4-RADKTE",
                "M3-STOCKS",
                "M4-STOCKS",
                "M3-SMARTHOME",
                "M4-SMARTHOME",
                "M3-SYNTHETIC",
                "M4-SYNTHETIC",
            )
            if case in MODEL_CASES
        ]
    if any(
        token in text for token in ("lineartrend", "linear trend", "delta", "trend")
    ):
        return [
            case
            for case in ("M2-PARTIAL", "M2-RADKTE-HIER", "M3-RADKTE")
            if case in MODEL_CASES
        ]
    return list(MODEL_CASE_ORDER)


def _seed_hypotheses(campaign: dict[str, Any]) -> list[dict[str, Any]]:
    hypotheses = _default_hypotheses()
    # Add any empirical decision markers in the ledger that are not already
    # represented by an explicit seeded hypothesis.
    ledger = BEHAVIOR_CHANGE_LEDGER
    existing_sources = " ".join(str(h.get("source", "")) for h in hypotheses)
    if ledger.exists():
        text = ledger.read_text(encoding="utf-8")
        import re

        for match in re.finditer(
            r"^##\s+([A-Z]+[0-9]+)\.\s+(.+?)$", text, flags=re.MULTILINE
        ):
            ledger_id, title = match.group(1), match.group(2).strip()
            section_end = text.find("\n## ", match.end())
            section = text[
                match.end() : section_end if section_end != -1 else len(text)
            ]
            status_text = _ledger_status_text(section)
            # Only genuinely open empirical decision items seed hypotheses.
            # Accepted/implemented/applied/candidate entries (A16-A20, A4,
            # A21, CORE-21, DATA-1, ...) are already handled and must not be
            # recreated as duplicate no-op hypotheses every campaign.
            if "decision needed" not in status_text:
                continue
            if ledger_id in existing_sources:
                continue
            target_cases = _ledger_target_cases(ledger_id, title, section)
            if not target_cases:
                continue
            hypotheses.append(
                {
                    "id": f"H-LEDGER-{ledger_id}",
                    "title": f"Challenge {ledger_id}: {title}",
                    "area": "core",
                    "spec_id": "",
                    "target_cases": target_cases,
                    "guardrail_cases": list(MODEL_CASE_ORDER),
                    "expected_direction": "improve",
                    "prompt_focus": (
                        f"Investigate loop/BEHAVIOR_CHANGE_LEDGER.md entry {ledger_id} "
                        f"({title}) empirically on the mapped development cases "
                        f"({', '.join(target_cases)}) and implement an improvement "
                        "if the evidence supports it."
                    ),
                    "source": f"loop/BEHAVIOR_CHANGE_LEDGER.md {ledger_id}",
                    "priority": 60,
                    "status": "pending",
                    "attempts": 0,
                }
            )
    # Any failed baseline case becomes an explicit remediation hypothesis so
    # the campaign cannot simply exhaust an unrelated backlog and mark itself
    # complete while known baseline failures remain unresolved.
    baseline_cases = campaign.get("baselines", {}).get("cases", {})
    for case_id in MODEL_CASE_ORDER:
        record = baseline_cases.get(case_id) or {}
        if record.get("status") == "passed":
            continue
        case = MODEL_CASES.get(case_id)
        family = case.family if case is not None else "unknown"
        spec_id = case.spec_id if case is not None else ""
        error = record.get("error")
        artifact = record.get("artifact_path") or "(baseline artifact)"
        hypotheses.append(
            {
                "id": f"H-BASELINE-{case_id.lower()}",
                "title": f"Resolve failed baseline case {case_id} ({family})",
                "area": family,
                "spec_id": spec_id,
                "target_cases": [case_id],
                "guardrail_cases": list(MODEL_CASE_ORDER),
                "expected_direction": "improve",
                "prompt_focus": (
                    f"Investigate and fix the failed development baseline case "
                    f"{case_id}. Baseline artifact: {artifact}. Error/gate: "
                    f"{error or 'see artifact status/gate/metrics'}. Determine "
                    "whether this is a model-case bug, a library/model bug, a "
                    "calibration issue, or a genuine modelling limitation; "
                    "implement only a defensible, reversible fix with tests and "
                    "record the evidence in the spec/ledger. Do not just widen "
                    "a threshold without justification. Results are "
                    "development-only."
                ),
                "source": (
                    f"failed baseline case {case_id} in campaign "
                    f"{campaign.get('campaign_id', 'unknown')}"
                ),
                "priority": 110,
                "status": "pending",
                "attempts": 0,
                "kind": "baseline_remediation",
            }
        )
    return hypotheses


# ---------------------------------------------------------------------------
# Prompts and experiment artifacts
# ---------------------------------------------------------------------------


def _spec_path_for(spec_id: str) -> str:
    if not spec_id:
        return "(no dedicated spec; inspect related specs and ledger)"
    try:
        spec = resolve_spec(spec_id)
        return relative_to_root(spec.path)
    except SpecError:
        return spec_id


def _worker_prompt(
    campaign: dict[str, Any], hypothesis: dict[str, Any], exp_id: str
) -> str:
    directory = campaign_dir(campaign["campaign_id"]) / "experiments" / exp_id
    ledger_note = (
        f"- **Spec:** `{_spec_path_for(hypothesis.get('spec_id', ''))}`"
        if hypothesis.get("spec_id")
        else "- **Spec:** no dedicated spec; cite related specs/ledger"
    )
    targets = ", ".join(hypothesis.get("target_cases") or [])
    guardrail = ", ".join(hypothesis.get("guardrail_cases") or [])
    return f"""# Challenge experiment {exp_id} — worker task

You are the single serial implementation worker for a Vangja development
experiment. No git commit, push, tag, or amend is allowed.

## Hypothesis

- **ID:** {hypothesis.get('id')}
- **Title:** {hypothesis.get('title')}
- **Area:** {hypothesis.get('area')}
- **Source:** {hypothesis.get('source')}
{ledger_note}
- **Target development cases:** {targets}
- **Guardrail cases (run by the engine, not you):** {guardrail}
- **Expected direction:** {hypothesis.get('expected_direction', 'improve')}

## Focus

{hypothesis.get('prompt_focus', '')}

## Instructions

1. Read the relevant source files, the spec/ledger, and recent campaign
   baseline metrics (`{relative_to_root(campaign_file(campaign['campaign_id'], 'baselines.json'))}`).
2. Implement the smallest mathematically and empirically justified candidate
   change (including required tests and documentation/spec updates) that can
   improve the target development cases. Preserve unrelated user edits.
3. You may edit only: `src/vangja/**`, `tests/**`,
   `loop/dev/challenge/specs/**`, and `loop/BEHAVIOR_CHANGE_LEDGER.md`. Do not edit
   the challenge loop engine, extension, fixtures, probes, notebooks, or
   unrelated files.
4. Run focused unit/probe tests and lightweight diagnostics. Do not run the
   full 22-case guardrail matrix; the campaign engine runs targeted and
   guardrail development model cases serially after you finish. If you produce
   plots/tables or seasonality/component diagnostics, save them under
   `{relative_to_root(directory / 'worker_artifacts')}/`.
5. Update the relevant spec sections and `loop/BEHAVIOR_CHANGE_LEDGER.md` with
   old/new behaviour and exact reversal instructions for the candidate. If the
   candidate is later rejected, the engine restores the pre-experiment backup.
6. Never commit or push. Never introduce test weakening or hidden result
   filters. Do not call `contact_supervisor` or any subagent tools: this is a
   non-interactive serial experiment. If you need a human/supervisor decision,
   cannot make the target measurable, or are otherwise blocked, stop without
   editing and return the blocked/needs_human_review JSON directly.
7. Return ONLY one compact JSON object (no Markdown) with this shape:
   {{"status":"completed","summary":"...","changed_files":["..."],
   "tests_run":["..."],"tests_passed":true,"diagnostics_notes":"..."}}
   If you are blocked, return `{{"status":"blocked","summary":"...","reason":"..."}}`.
"""


def _analyst_prompt(
    campaign: dict[str, Any],
    hypothesis: dict[str, Any],
    experiment: dict[str, Any],
    exp_dir: Path,
) -> str:
    return f"""# Challenge experiment {experiment['experiment_id']} — analyst/evaluator task

You are a read-only analyst for a development experiment. Inspect the evidence
below, compare the candidate with the stored baseline, and decide whether the
candidate should be accepted. Do not edit any files and do not run git commits.

## Hypothesis

- **ID:** {hypothesis.get('id')}
- **Title:** {hypothesis.get('title')}
- **Focus:** {hypothesis.get('prompt_focus', '')}
- **Target cases:** {', '.join(hypothesis.get('target_cases') or [])}
- **Guardrail cases:** all 22 cases across Models 1–4

## Evidence paths (relative to repository root)

- Target comparison: `{relative_to_root(exp_dir / 'targeted_comparison.json')}`
- Guardrail comparison: `{relative_to_root(exp_dir / 'guardrail_comparison.json')}`
- Worker response: `{relative_to_root(exp_dir / 'worker_response.txt')}`
- Structural tests: `{relative_to_root(exp_dir / 'structural_tests.json')}`
- Worker artifacts (if any): `{relative_to_root(exp_dir / 'worker_artifacts')}`
- Spec: `{_spec_path_for(hypothesis.get('spec_id', ''))}`
- Ledger diff/evidence: `{relative_to_root(experiment.get('patch_candidate_path'))}`
- Baseline metrics: `{relative_to_root(campaign_file(campaign['campaign_id'], 'baselines.json'))}`

## Decision policy

- The mechanical gate has already checked target improvement and full
  four-family guardrail no-regression; your job is to inspect whether the
  improvement is coherent, robust, mathematically/statistically defensible, and
  not driven by font/scale/sign/identifiability/convergence artifacts.
- Consider metrics, fit diagnostics, failure records, parameter/prior
  identifiability, component contributions, seasonality shape/amplitude, and
  whether further follow-up hypotheses are warranted.
- All numbers are development-only, never final benchmark test-set claims.
- Do not call `contact_supervisor` or subagent tools; return the verdict JSON
  directly (use `needs_human_review` if a human decision is genuinely needed).
- Valid verdicts: `accept`, `reject`, `refine`, `needs_human_review`.
- Return ONLY one compact JSON object (no Markdown):
  {{"verdict":"accept|reject|refine|needs_human_review",
    "rationale":"...",
    "metrics_summary":"...",
    "seasonality_diagnostics":"...",
    "identifiability_notes":"...",
    "robustness_notes":"...",
    "follow_up_hypotheses":[{{"title":"...","area":"...","spec_id":"...",
    "target_cases":["..."],"prompt_focus":"...","expected_direction":"improve"}}]}}
"""


def _new_experiment(
    campaign: dict[str, Any], hypothesis: dict[str, Any]
) -> tuple[dict[str, Any], Path, dict[str, str]]:
    campaign["experiment_sequence"] = int(campaign.get("experiment_sequence", 0)) + 1
    seq = campaign["experiment_sequence"]
    slug = hypothesis["id"].lower().replace("_", "-")
    exp_id = f"E-{seq:04d}-{slug}"
    exp_dir = campaign_dir(campaign["campaign_id"]) / "experiments" / exp_id
    for child in (
        "backups",
        "baseline_cache",
        "targeted",
        "guardrail",
        "worker_artifacts",
    ):
        (exp_dir / child).mkdir(parents=True, exist_ok=True)
    manifest = _backup_workspace(exp_dir)
    (exp_dir / "patch_before.diff").write_text(_patch_text(), encoding="utf-8")
    experiment = {
        "experiment_id": exp_id,
        "campaign_id": campaign["campaign_id"],
        "hypothesis_id": hypothesis["id"],
        "hypothesis": hypothesis,
        "started_at": now_iso(),
        "finished_at": None,
        "status": "prepared",
        "stage": "worker_pending",
        "backup_manifest_path": relative_to_root(exp_dir / "backup_manifest.json"),
        "worker_prompt_path": relative_to_root(exp_dir / "prompt_worker.md"),
        "worker_response_path": relative_to_root(exp_dir / "worker_response.txt"),
        "analyst_prompt_path": relative_to_root(exp_dir / "prompt_analyst.md"),
        "analyst_response_path": relative_to_root(exp_dir / "analyst_response.txt"),
        "changed_files": [],
        "decision": None,
        "decision_reason": None,
        "metrics": {},
        "worker": None,
        "analyst": None,
        "baseline_metrics": {},
        "targeted": {},
        "guardrail": {},
        "structural_tests": None,
    }
    write_json(exp_dir / "experiment.json", experiment)
    # Keep the manifest in memory temporarily; it is returned to the caller.
    return experiment, exp_dir, manifest


def _write_experiment(exp_dir: Path, experiment: dict[str, Any]) -> None:
    write_json(exp_dir / "experiment.json", experiment)


# ---------------------------------------------------------------------------
# Baseline and experiment execution
# ---------------------------------------------------------------------------


def _run_case(
    case_id: str, output_path: Path, *, baseline_run_id: str | None = None
) -> dict[str, Any]:
    try:
        result = models_mod.run_model_case(case_id, full=False, run_id=baseline_run_id)
    except Exception as exc:  # noqa: BLE001
        result = {
            "case_id": case_id,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    write_json(output_path, result)
    return result


def _case_record(
    result: dict[str, Any], artifact_path: Path | None = None
) -> dict[str, Any]:
    return {
        "status": result.get("status", "failed"),
        "metrics": _extract_metrics(result),
        "error": result.get("error"),
        "artifact_path": relative_to_root(artifact_path) if artifact_path else None,
        "recorded_at": now_iso(),
    }


def _baseline_stage(campaign: dict[str, Any]) -> dict[str, Any] | None:
    run_id = campaign["campaign_id"]
    cases = campaign.setdefault("baseline_cases", {})
    baselines = campaign.setdefault("baselines", {"cases": {}})
    best = campaign.setdefault("best_metrics", {"cases": {}})
    cursor = int(campaign.get("baseline_cursor", 0))
    for index in range(cursor, len(MODEL_CASE_ORDER)):
        # Pause between cases at a deadline, leaving the baseline resumable.
        if _deadline_passed(campaign):
            campaign["baseline_cursor"] = index
            return {"paused": "deadline"}
        case_id = MODEL_CASE_ORDER[index]
        if case_id not in cases:
            artifact = campaign_dir(run_id) / "artifacts" / f"baseline_{case_id}.json"
            result = _run_case(case_id, artifact, baseline_run_id=run_id)
            record = _case_record(result, artifact)
            cases[case_id] = record
            baselines["cases"][case_id] = {
                "status": record["status"],
                "metrics": record["metrics"],
                "artifact_path": record["artifact_path"],
                "created_at": now_iso(),
            }
            best["cases"][case_id] = {
                **record,
                "accepted_at": now_iso(),
                "accepted_by": "baseline",
            }
            write_json(campaign_file(run_id, "baselines.json"), baselines)
            write_json(campaign_file(run_id, "best_metrics.json"), best)
            save_campaign(campaign)
            _write_checkpoint(campaign, f"baseline__{case_id}")
        campaign["baseline_cursor"] = index + 1
        save_campaign(campaign)
    # Refresh data hashes for the run manifest from frozen fixture manifests.
    hashes: dict[str, Any] = {}
    for dataset_id in DATASET_IDS:
        manifest = (
            read_json(fixture_dir(dataset_id) / "fixture_manifest.json", {}) or {}
        )
        hashes[dataset_id] = {
            name: meta.get("sha256")
            for name, meta in (manifest.get("files") or {}).items()
        }
    try:
        attach_manifest_data_hashes(run_id, hashes)
    except Exception as exc:  # noqa: BLE001
        campaign.setdefault("findings", []).append(
            {
                "severity": "metadata",
                "spec_id": "campaign/manifest",
                "message": f"could not attach fixture hashes: {exc}",
                "created_at": now_iso(),
            }
        )
    return None


def _write_checkpoint(campaign: dict[str, Any], label: str) -> dict[str, Any]:
    directory = campaign_dir(campaign["campaign_id"]) / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
    record = {
        "label": label,
        "created_at": now_iso(),
        "status": campaign.get("status"),
        "stage": campaign.get("stage"),
        "experiments_completed": campaign.get("experiments_completed", 0),
        "accepted_experiments": campaign.get("accepted_experiments", 0),
        "pending_hypotheses": len(_pending_hypotheses(campaign)),
        "working_tree_hash": git_metadata().get("working_tree_hash"),
    }
    write_json(directory / f"{safe}.json", record)
    campaign.setdefault("checkpoints", []).append(record)
    return record


def _structural_checks(
    campaign: dict[str, Any], hypothesis: dict[str, Any], exp_dir: Path
) -> dict[str, Any]:
    files: list[str] = []
    if hypothesis.get("spec_id"):
        try:
            spec = resolve_spec(hypothesis["spec_id"])
            for entry in spec.related_tests:
                node = entry.split("::", 1)[0]
                if (ROOT / node).exists() and node not in files:
                    files.append(node)
        except SpecError:
            pass
    # Always run the campaign/extension contract tests; they are fast and guard
    # against obvious breakage without running the entire multi-minute suite.
    if (ROOT / "tests/test_challenge_loop.py").exists():
        files.append("tests/test_challenge_loop.py")
    if not files:
        cmd = [sys.executable, "-m", "compileall", "-q", "src/vangja"]
    else:
        cmd = [sys.executable, "-m", "pytest", "-q", *files]
    result = _run_log(
        cmd,
        log_path=exp_dir / "logs" / "structural_tests.log",
        timeout=1200,
        env={"PYTHONDONTWRITEBYTECODE": "1"},
    )
    result["test_files"] = files
    write_json(exp_dir / "structural_tests.json", result)
    return result


def _run_case_set(
    campaign: dict[str, Any],
    case_ids: list[str],
    out_dir: Path,
    *,
    existing: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    results = dict(existing or {})
    out_dir.mkdir(parents=True, exist_ok=True)
    for case_id in case_ids:
        if case_id in results and (out_dir / f"{case_id}.json").exists():
            continue
        path = out_dir / f"{case_id}.json"
        result = _run_case(case_id, path, baseline_run_id=None)
        results[case_id] = result
    return results


def _prepare_worker_action(
    campaign: dict[str, Any], hypothesis: dict[str, Any]
) -> dict[str, Any]:
    experiment, exp_dir, manifest = _new_experiment(campaign, hypothesis)
    write_json(exp_dir / "backup_manifest.json", manifest)
    prompt = _worker_prompt(campaign, hypothesis, experiment["experiment_id"])
    (exp_dir / "prompt_worker.md").write_text(prompt, encoding="utf-8")
    campaign["current_experiment_id"] = experiment["experiment_id"]
    campaign["stage"] = "experiment_worker_pending"
    hypothesis["status"] = "in_progress"
    hypothesis["attempts"] = int(hypothesis.get("attempts", 0)) + 1
    campaign.setdefault("experiments", []).append(experiment["experiment_id"])
    write_json(exp_dir / "experiment.json", experiment)
    save_campaign(campaign)
    _write_checkpoint(campaign, f"{experiment['experiment_id']}__prepared")
    return {
        "action": "worker",
        "campaign_id": campaign["campaign_id"],
        "run_id": campaign["campaign_id"],
        "experiment_id": experiment["experiment_id"],
        "hypothesis_id": hypothesis["id"],
        "prompt": prompt,
        "prompt_path": experiment["worker_prompt_path"],
        "result_path": experiment["worker_response_path"],
        "timeout_ms": 2 * 60 * 60 * 1000,
    }


def _evaluate_worker_stage(campaign: dict[str, Any]) -> dict[str, Any] | None:
    """Evaluate candidate worker edits and model cases.

    Returns an analyst action when the candidate passes the mechanical target
    and guardrail gates; otherwise rejects, rolls back and returns None.
    """
    campaign_id = campaign["campaign_id"]
    exp_id = campaign.get("current_experiment_id")
    if not exp_id:
        campaign["stage"] = "experiment_prepare"
        return None
    exp_dir = campaign_dir(campaign_id) / "experiments" / exp_id
    experiment = read_json(exp_dir / "experiment.json", {}) or {}
    hypothesis = experiment.get("hypothesis") or next(
        (
            h
            for h in campaign.get("hypotheses", [])
            if h.get("id") == experiment.get("hypothesis_id")
        ),
        {},
    )
    worker_result = read_json(exp_dir / "worker_result.json", {}) or {}
    worker_text = ""
    resp_path = ROOT / experiment.get("worker_response_path", "")
    if resp_path.exists():
        worker_text = resp_path.read_text(encoding="utf-8", errors="replace")
    parsed = _parse_json_response(worker_text) or {}
    worker_status = str(
        worker_result.get("status") or parsed.get("status") or "completed"
    ).lower()
    parsed_status = str(parsed.get("status") or "").lower()
    if worker_status in {"blocked", "needs_human_review"} or parsed_status in {
        "blocked",
        "needs_human_review",
    }:
        return _mark_needs_review(
            campaign,
            experiment,
            exp_dir,
            reason=(
                f"worker {parsed_status or worker_status}: "
                f"{parsed.get('reason') or parsed.get('summary') or worker_result.get('error') or ''}"
            ),
        )
    if worker_status not in {"completed", "ok", "success"}:
        _reject_experiment(
            campaign,
            experiment,
            exp_dir,
            reason=f"worker {worker_status}: {parsed.get('summary') or worker_result.get('error') or ''}",
            observed="worker failed/blocked",
        )
        return None

    manifest = read_json(exp_dir / "backup_manifest.json", {}) or {}
    changes = _changed_since_backup(manifest)
    experiment["changed_files"] = changes
    outside_allowed = [
        c["path"]
        for c in changes
        if not any(
            c["path"] == root or c["path"].startswith(root + "/")
            for root in BACKUP_ROOTS
        )
    ]
    if outside_allowed:
        # We cannot restore paths outside the backup roots; abort safely and
        # ask for human review without accepting.
        return _mark_needs_review(
            campaign,
            experiment,
            exp_dir,
            reason="worker changed files outside backup roots: "
            + ", ".join(outside_allowed),
        )
    if not changes:
        _reject_experiment(
            campaign,
            experiment,
            exp_dir,
            reason="worker made no reversible file changes",
            observed="no candidate patch",
        )
        return None

    # Store candidate patch for evidence.
    candidate_patch = _patch_text()
    (exp_dir / "patch.diff").write_text(candidate_patch, encoding="utf-8")
    experiment["patch_candidate_path"] = relative_to_root(exp_dir / "patch.diff")

    structural = _structural_checks(campaign, hypothesis, exp_dir)
    experiment["structural_tests"] = {
        "returncode": structural.get("returncode"),
        "log_path": structural.get("log_path"),
        "test_files": structural.get("test_files", []),
    }
    if structural.get("returncode", 1) != 0:
        _reject_experiment(
            campaign,
            experiment,
            exp_dir,
            reason="structural tests failed after candidate patch",
            observed=(structural.get("stdout_tail") or "")[-1000:],
        )
        return None

    baseline_cases = campaign.get("baselines", {}).get("cases", {})
    target_cases = [
        c for c in (hypothesis.get("target_cases") or []) if c in MODEL_CASES
    ]
    if not target_cases:
        target_cases = list(MODEL_CASE_ORDER[:1])
    targeted_results = _run_case_set(
        campaign,
        target_cases,
        exp_dir / "targeted",
        existing=experiment.get("targeted_results"),
    )
    experiment["targeted_results"] = {
        cid: _case_record(res, exp_dir / "targeted" / f"{cid}.json")
        for cid, res in targeted_results.items()
    }
    targeted_cmp = _compare_metrics(
        baseline_cases,
        {cid: res for cid, res in targeted_results.items()},
        target_cases,
        improvement_margin=campaign["budget"].get(
            "improvement_margin", IMPROVEMENT_MARGIN
        ),
    )
    write_json(exp_dir / "targeted_comparison.json", targeted_cmp)
    experiment["targeted"] = {
        "case_ids": target_cases,
        "improvements": targeted_cmp["improvements"],
        "regressions": targeted_cmp["regressions"],
        "has_improvement": targeted_cmp["has_improvement"],
        "has_regression": targeted_cmp["has_regression"],
    }
    _write_experiment(exp_dir, experiment)
    save_campaign(campaign)
    if targeted_cmp["has_regression"] or not targeted_cmp["has_improvement"]:
        _reject_experiment(
            campaign,
            experiment,
            exp_dir,
            reason=("targeted candidate regressed or produced no clear improvement"),
            observed=json.dumps(
                {
                    "improvements": len(targeted_cmp["improvements"]),
                    "regressions": len(targeted_cmp["regressions"]),
                }
            ),
            comparison={"targeted": targeted_cmp},
        )
        return None

    # Full four-family guardrail battery. Reuse the already-run targeted case
    # results; run every remaining case matching the baseline matrix.
    guardrail_results = _run_case_set(
        campaign,
        list(MODEL_CASE_ORDER),
        exp_dir / "guardrail",
        existing={
            cid: res
            for cid, res in targeted_results.items()
            if not (exp_dir / "guardrail" / f"{cid}.json").exists()
        },
    )
    for cid, res in guardrail_results.items():
        target_path = exp_dir / "guardrail" / f"{cid}.json"
        if not target_path.exists():
            write_json(target_path, res)
    guardrail_cmp = _compare_metrics(
        baseline_cases,
        guardrail_results,
        list(MODEL_CASE_ORDER),
        improvement_margin=campaign["budget"].get(
            "improvement_margin", IMPROVEMENT_MARGIN
        ),
    )
    write_json(exp_dir / "guardrail_comparison.json", guardrail_cmp)
    experiment["guardrail"] = {
        "case_count": len(guardrail_results),
        "improvements": guardrail_cmp["improvements"],
        "regressions": guardrail_cmp["regressions"],
        "missing": guardrail_cmp["missing"],
        "has_improvement": guardrail_cmp["has_improvement"],
        "has_regression": guardrail_cmp["has_regression"],
    }
    experiment["guardrail_results"] = {
        cid: _case_record(res, exp_dir / "guardrail" / f"{cid}.json")
        for cid, res in guardrail_results.items()
    }
    _write_experiment(exp_dir, experiment)
    save_campaign(campaign)
    if guardrail_cmp["has_regression"]:
        _reject_experiment(
            campaign,
            experiment,
            exp_dir,
            reason="full four-family guardrail regression",
            observed=json.dumps(guardrail_cmp["regressions"][:10]),
            comparison={"targeted": targeted_cmp, "guardrail": guardrail_cmp},
        )
        return None

    # Mechanical gates passed: request serial analyst/evaluator inspection.
    prompt = _analyst_prompt(campaign, hypothesis, experiment, exp_dir)
    (exp_dir / "prompt_analyst.md").write_text(prompt, encoding="utf-8")
    experiment["stage"] = "analyst_pending"
    _write_experiment(exp_dir, experiment)
    campaign["stage"] = "experiment_analyst_pending"
    save_campaign(campaign)
    _write_checkpoint(campaign, f"{exp_id}__awaiting_analyst")
    return {
        "action": "analyst",
        "campaign_id": campaign["campaign_id"],
        "run_id": campaign["campaign_id"],
        "experiment_id": exp_id,
        "hypothesis_id": hypothesis.get("id"),
        "prompt": prompt,
        "prompt_path": experiment["analyst_prompt_path"],
        "result_path": experiment["analyst_response_path"],
        "timeout_ms": 30 * 60 * 1000,
    }


def _reject_experiment(
    campaign: dict[str, Any],
    experiment: dict[str, Any],
    exp_dir: Path,
    *,
    reason: str,
    observed: str = "",
    comparison: dict[str, Any] | None = None,
) -> None:
    manifest = read_json(exp_dir / "backup_manifest.json", {}) or {}
    restored = _restore_backup(exp_dir, manifest)
    decision = {
        "experiment_id": experiment["experiment_id"],
        "hypothesis_id": experiment.get("hypothesis_id"),
        "decision": "reject",
        "reason": reason,
        "observed": observed,
        "restored_files": restored,
        "created_at": now_iso(),
    }
    if comparison:
        decision["comparison_summary"] = {
            "targeted_improvements": len(
                comparison.get("targeted", {}).get("improvements", [])
            ),
            "targeted_regressions": len(
                comparison.get("targeted", {}).get("regressions", [])
            ),
            "guardrail_regressions": len(
                comparison.get("guardrail", {}).get("regressions", [])
            ),
        }
    write_json(exp_dir / "decision.json", decision)
    experiment["status"] = "rejected"
    experiment["stage"] = "closed"
    experiment["decision"] = "reject"
    experiment["decision_reason"] = reason
    experiment["finished_at"] = now_iso()
    experiment["restored_files"] = restored
    _write_experiment(exp_dir, experiment)
    campaign.setdefault("decisions", []).append(decision)
    campaign.setdefault("reversions", []).append(
        {
            "experiment_id": experiment["experiment_id"],
            "restored_files": restored,
            "reason": reason,
            "created_at": now_iso(),
        }
    )
    for hypothesis in campaign.get("hypotheses", []):
        if hypothesis.get("id") == experiment.get("hypothesis_id"):
            hypothesis["status"] = "rejected"
            hypothesis["decision_reason"] = reason
            hypothesis["finished_at"] = now_iso()
            break
    campaign["experiments_completed"] = (
        int(campaign.get("experiments_completed", 0)) + 1
    )
    campaign["current_experiment_id"] = None
    campaign["stage"] = "experiment_prepare"
    _append_spec_log_for_experiment(
        campaign,
        experiment,
        decision_text="reject candidate",
        observed=observed or reason,
    )
    save_campaign(campaign)
    _write_checkpoint(campaign, f"{experiment['experiment_id']}__rejected")


def _mark_needs_review(
    campaign: dict[str, Any],
    experiment: dict[str, Any],
    exp_dir: Path,
    *,
    reason: str,
) -> dict[str, Any]:
    # Restore changes inside covered roots; leave outside-root edits visible
    # only as a risk finding (never silently accepted).
    manifest = read_json(exp_dir / "backup_manifest.json", {}) or {}
    restored = _restore_backup(exp_dir, manifest)
    decision = {
        "experiment_id": experiment["experiment_id"],
        "hypothesis_id": experiment.get("hypothesis_id"),
        "decision": "needs_human_review",
        "reason": reason,
        "restored_files": restored,
        "created_at": now_iso(),
    }
    write_json(exp_dir / "decision.json", decision)
    experiment["status"] = "needs_human_review"
    experiment["stage"] = "closed"
    experiment["decision"] = "needs_human_review"
    experiment["decision_reason"] = reason
    experiment["finished_at"] = now_iso()
    _write_experiment(exp_dir, experiment)
    campaign.setdefault("decisions", []).append(decision)
    for hypothesis in campaign.get("hypotheses", []):
        if hypothesis.get("id") == experiment.get("hypothesis_id"):
            hypothesis["status"] = "needs_human_review"
            hypothesis["decision_reason"] = reason
            hypothesis["finished_at"] = now_iso()
            break
    campaign["experiments_completed"] = (
        int(campaign.get("experiments_completed", 0)) + 1
    )
    campaign["current_experiment_id"] = None
    campaign["stage"] = "experiment_prepare"
    save_campaign(campaign)
    return {
        "action": "continue",
        "campaign_id": campaign["campaign_id"],
        "status": "needs_human_review",
        "reason": reason,
    }


def _append_spec_log_for_experiment(
    campaign: dict[str, Any],
    experiment: dict[str, Any],
    *,
    decision_text: str,
    observed: str,
    new_status: str | None = None,
) -> None:
    hypothesis = experiment.get("hypothesis") or {}
    spec_id = hypothesis.get("spec_id")
    if not spec_id:
        return
    try:
        spec = resolve_spec(spec_id)
    except SpecError:
        return
    entry = {
        "run_id": campaign["campaign_id"],
        "actor": "challenge-loop/campaign",
        "working_tree_hash": git_metadata().get("working_tree_hash"),
        "environment_fingerprint": campaign.get("environment_fingerprint"),
        "hypothesis": f"{hypothesis.get('id')}: {hypothesis.get('title')}",
        "observed": observed[:4000],
        "decision": decision_text,
        "changes": ", ".join(
            f"{c.get('change')} `{c.get('path')}`"
            for c in experiment.get("changed_files", [])[:12]
        )
        or "none (rollback/rejection)",
        "follow_up": "see campaign report and experiment artifacts",
    }
    try:
        append_challenge_log(
            spec,
            entry,
            bump_revision=True,
            new_status=new_status,
        )
    except Exception as exc:  # noqa: BLE001
        campaign.setdefault("findings", []).append(
            {
                "severity": "spec_log",
                "spec_id": spec.spec_id,
                "message": f"could not append challenge log: {exc}",
                "created_at": now_iso(),
            }
        )


def _decide_experiment(campaign: dict[str, Any]) -> None:
    campaign_id = campaign["campaign_id"]
    exp_id = campaign.get("current_experiment_id")
    if not exp_id:
        campaign["stage"] = "experiment_prepare"
        return
    exp_dir = campaign_dir(campaign_id) / "experiments" / exp_id
    experiment = read_json(exp_dir / "experiment.json", {}) or {}
    hypothesis = experiment.get("hypothesis") or next(
        (
            h
            for h in campaign.get("hypotheses", [])
            if h.get("id") == experiment.get("hypothesis_id")
        ),
        {},
    )
    analyst_text = ""
    resp_path = ROOT / experiment.get("analyst_response_path", "")
    if resp_path.exists():
        analyst_text = resp_path.read_text(encoding="utf-8", errors="replace")
    parsed = _parse_json_response(analyst_text) or {}
    verdict = str(parsed.get("verdict") or "reject").lower()
    rationale = str(parsed.get("rationale") or "analyst response missing/invalid")
    experiment["analyst"] = {
        "raw_path": experiment.get("analyst_response_path"),
        "parsed": parsed,
        "verdict": verdict,
    }
    if verdict not in {"accept", "reject", "refine", "needs_human_review"}:
        verdict = "reject"
        rationale = f"invalid analyst verdict; default reject ({rationale})"
    if verdict == "needs_human_review":
        _mark_needs_review(campaign, experiment, exp_dir, reason=rationale)
        return
    if verdict in {"reject", "refine"}:
        _reject_experiment(
            campaign,
            experiment,
            exp_dir,
            reason=f"analyst {verdict}: {rationale}",
            observed=json.dumps(parsed)[:2000],
        )
        if verdict == "refine":
            for follow in parsed.get("follow_up_hypotheses") or []:
                _append_follow_up(campaign, follow, parent=hypothesis.get("id"))
        return

    # accept: metadata gate has passed; the analyst has now accepted too.
    manifest = read_json(exp_dir / "backup_manifest.json", {}) or {}
    changes = _changed_since_backup(manifest)
    experiment["changed_files"] = changes
    candidate_path = exp_dir / "patch.diff"
    if candidate_path.exists():
        experiment["patch_candidate_path"] = relative_to_root(candidate_path)
    guardrail_records = experiment.get("guardrail_results") or {}
    # Best metrics update from the full candidate guardrail matrix.
    best = campaign.setdefault("best_metrics", {"cases": {}})
    baseline = campaign.setdefault("baselines", {"cases": {}})
    for case_id, record in guardrail_records.items():
        best["cases"][case_id] = {
            **record,
            "accepted_at": now_iso(),
            "accepted_by": exp_id,
        }
        baseline["cases"][case_id] = {
            "status": record.get("status"),
            "metrics": record.get("metrics", {}),
            "artifact_path": record.get("artifact_path"),
            "updated_at": now_iso(),
            "updated_by": exp_id,
        }
    write_json(campaign_file(campaign_id, "best_metrics.json"), best)
    write_json(campaign_file(campaign_id, "baselines.json"), baseline)
    experiment["status"] = "accepted"
    experiment["stage"] = "closed"
    experiment["decision"] = "accept"
    experiment["decision_reason"] = rationale
    experiment["finished_at"] = now_iso()
    decision = {
        "experiment_id": exp_id,
        "hypothesis_id": hypothesis.get("id"),
        "decision": "accept",
        "reason": rationale,
        "metrics_summary": parsed,
        "changed_files": changes,
        "created_at": now_iso(),
    }
    write_json(exp_dir / "decision.json", decision)
    _write_experiment(exp_dir, experiment)
    campaign.setdefault("decisions", []).append(decision)
    campaign["experiments_completed"] = (
        int(campaign.get("experiments_completed", 0)) + 1
    )
    campaign["accepted_experiments"] = int(campaign.get("accepted_experiments", 0)) + 1
    campaign["current_experiment_id"] = None
    hypothesis_obj = next(
        (
            h
            for h in campaign.get("hypotheses", [])
            if h.get("id") == experiment.get("hypothesis_id")
        ),
        None,
    )
    if hypothesis_obj:
        hypothesis_obj["status"] = "accepted"
        hypothesis_obj["decision_reason"] = rationale
        hypothesis_obj["finished_at"] = now_iso()
    _ensure_ledger_entry(campaign, experiment, hypothesis, rationale)
    _append_spec_log_for_experiment(
        campaign,
        experiment,
        decision_text="accept candidate improvement",
        observed=rationale[:2000],
        new_status=(
            "verified"
            if hypothesis.get("spec_id")
            and (
                resolve_spec(hypothesis["spec_id"]).status
                if _spec_exists(hypothesis["spec_id"])
                else ""
            )
            in {"draft", "active", "change-proposed"}
            else None
        ),
    )
    for follow in parsed.get("follow_up_hypotheses") or []:
        _append_follow_up(campaign, follow, parent=hypothesis.get("id"))
    campaign["stage"] = "experiment_prepare"
    save_campaign(campaign)
    _write_checkpoint(campaign, f"{exp_id}__accepted")


def _spec_exists(spec_id: str) -> bool:
    try:
        resolve_spec(spec_id)
        return True
    except SpecError:
        return False


def _ensure_ledger_entry(
    campaign: dict[str, Any],
    experiment: dict[str, Any],
    hypothesis: dict[str, Any],
    rationale: str,
) -> None:
    manifest = (
        read_json(
            campaign_dir(campaign["campaign_id"])
            / "experiments"
            / experiment["experiment_id"]
            / "backup_manifest.json",
            {},
        )
        or {}
    )
    changes = _changed_since_backup(manifest)
    ledger_changed = any(c.get("path") == BEHAVIOR_CHANGE_LEDGER_REL for c in changes)
    if ledger_changed:
        return
    ledger = BEHAVIOR_CHANGE_LEDGER
    if not ledger.exists():
        return
    exp_dir = (
        campaign_dir(campaign["campaign_id"])
        / "experiments"
        / experiment["experiment_id"]
    )
    text = ledger.read_text(encoding="utf-8")
    section = f"""

## CAMPAIGN-{experiment['experiment_id']}. {hypothesis.get('title', 'Accepted candidate')}

**Status:** accepted by autonomous development campaign `{campaign['campaign_id']}`; development-only evidence (not a final benchmark/test-set result).

- **Hypothesis:** {hypothesis.get('id')} — {hypothesis.get('title')}
- **Analyst rationale:** {rationale.replace(chr(10), ' ')}
- **Changed files:** {', '.join(c['path'] for c in changes[:20]) or 'none'}
- **Evidence:** `{relative_to_root(exp_dir / 'targeted_comparison.json')}`, `{relative_to_root(exp_dir / 'guardrail_comparison.json')}`, `{relative_to_root(exp_dir / 'decision.json')}`
- **Reversal:** restore the pre-experiment backups under `{relative_to_root(exp_dir / 'backups')}` (manifest `{relative_to_root(exp_dir / 'backup_manifest.json')}`) or apply the inverse of `{relative_to_root(exp_dir / 'patch.diff')}`; update related tests/specs together.
"""
    ledger.write_text(text.rstrip("\n") + section, encoding="utf-8")


def _append_follow_up(
    campaign: dict[str, Any], follow: Any, *, parent: str | None = None
) -> None:
    if isinstance(follow, str):
        follow = {"title": follow, "prompt_focus": follow}
    if not isinstance(follow, dict):
        return
    title = str(follow.get("title") or follow.get("prompt_focus") or "").strip()
    if not title:
        return
    existing = {h.get("id") for h in campaign.get("hypotheses", [])}
    titles = {str(h.get("title", "")).lower() for h in campaign.get("hypotheses", [])}
    if title.lower() in titles:
        return
    seq = len(campaign.get("hypotheses", [])) + 1
    hid = f"H-FOLLOW-{seq:03d}"
    while hid in existing:
        seq += 1
        hid = f"H-FOLLOW-{seq:03d}"
    campaign.setdefault("hypotheses", []).append(
        {
            "id": hid,
            "title": title,
            "area": follow.get("area", "core"),
            "spec_id": follow.get("spec_id", ""),
            "target_cases": follow.get("target_cases") or list(MODEL_CASE_ORDER[:4]),
            "guardrail_cases": list(MODEL_CASE_ORDER),
            "expected_direction": follow.get("expected_direction", "improve"),
            "prompt_focus": follow.get("prompt_focus") or title,
            "source": (
                f"analyst follow-up from {parent}" if parent else "analyst follow-up"
            ),
            "priority": 50,
            "status": "pending",
            "attempts": 0,
        }
    )


# ---------------------------------------------------------------------------
# Submit worker/analyst results and main step/loop API
# ---------------------------------------------------------------------------


def submit_campaign_result(
    campaign_id: str,
    experiment_id: str,
    role: str,
    result_path: str,
    *,
    status: str = "completed",
) -> dict[str, Any]:
    campaign = load_campaign(campaign_id)
    if not campaign:
        raise ValueError(f"unknown campaign {campaign_id!r}")
    exp_dir = campaign_dir(campaign_id) / "experiments" / experiment_id
    experiment = read_json(exp_dir / "experiment.json", {}) or {}
    path = Path(result_path)
    if not path.is_absolute():
        path = ROOT / path
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    parsed = _parse_json_response(text) or {}
    payload = {
        "role": role,
        "status": status,
        "result_path": relative_to_root(path) if path.exists() else result_path,
        "parsed": parsed,
        "submitted_at": now_iso(),
        "bytes": len(text.encode("utf-8")),
    }
    if role == "worker":
        write_json(exp_dir / "worker_result.json", payload)
        experiment["worker"] = payload
        experiment["stage"] = "evaluate_worker"
        campaign["stage"] = "experiment_evaluate"
    elif role == "analyst":
        write_json(exp_dir / "analyst_result.json", payload)
        experiment["analyst"] = payload
        experiment["stage"] = "decide"
        campaign["stage"] = "experiment_decide"
    else:
        raise ValueError(f"unknown role {role!r}; expected worker or analyst")
    _write_experiment(exp_dir, experiment)
    save_campaign(campaign)
    _write_checkpoint(campaign, f"{experiment_id}__{role}_submitted")
    return campaign


def _finish_campaign(
    campaign: dict[str, Any], status: str, reason: str
) -> dict[str, Any]:
    campaign["status"] = status
    campaign["stage"] = "done"
    campaign["finished_at"] = now_iso()
    campaign["finish_reason"] = reason
    if status == "completed" and (
        campaign.get("accepted_experiments", 0) > 0 or not campaign.get("final_tests")
    ):
        # Final structural verification of any accepted working tree changes.
        log_path = campaign_dir(campaign["campaign_id"]) / "final_pytest.log"
        result = _run_log(
            [sys.executable, "-m", "pytest", "-q"],
            log_path=log_path,
            timeout=1800,
        )
        campaign["final_tests"] = result
        if result.get("returncode") != 0:
            status = "completed_with_blocked"
            campaign["status"] = status
            campaign.setdefault("findings", []).append(
                {
                    "severity": "final_validation",
                    "spec_id": "final/pytest",
                    "message": "final pytest failed after campaign changes",
                    "evidence": result.get("log_path"),
                    "created_at": now_iso(),
                }
            )
    campaign["final_coverage_source"] = (
        "accepted_guardrail_matrix"
        if campaign.get("accepted_experiments", 0) > 0
        else "baseline_matrix"
    )
    save_campaign(campaign)
    from .report import write_campaign_report

    report_path, summary_path = write_campaign_report(campaign)
    campaign["report_path"] = report_path
    campaign["summary_path"] = summary_path
    save_campaign(campaign)
    return _done_payload(campaign)


def _done_payload(campaign: dict[str, Any]) -> dict[str, Any]:
    campaign_id = campaign["campaign_id"]
    hypotheses = campaign.get("hypotheses", [])
    run_state = load_run_state(campaign_id)
    return {
        "action": "done",
        "run_id": campaign_id,
        "campaign_id": campaign_id,
        "status": campaign.get("status"),
        "report_path": campaign.get("report_path") or run_state.get("report_path"),
        "summary_path": campaign.get("summary_path") or run_state.get("summary_path"),
        "finish_reason": campaign.get("finish_reason"),
        "experiments_completed": campaign.get("experiments_completed", 0),
        "accepted_experiments": campaign.get("accepted_experiments", 0),
        "hypotheses_total": len(hypotheses),
        "hypotheses_pending": len(_pending_hypotheses(campaign)),
        "needs_human_review": sum(
            1 for h in hypotheses if h.get("status") == "needs_human_review"
        ),
        "findings": campaign.get("findings", []),
        "changed_files": _relative_changed_files(),
    }


def campaign_step(campaign_id: str) -> dict[str, Any]:
    campaign = load_campaign(campaign_id)
    if not campaign:
        raise ValueError(f"unknown campaign {campaign_id!r}")
    if campaign.get("status") in CAMPAIGN_TERMINAL_STATUSES | CAMPAIGN_PAUSED_STATUSES:
        return _done_payload(campaign)
    campaign["status"] = "running"
    max_attempts = int(campaign.get("budget", {}).get("max_attempts", 3))

    while True:
        stage = campaign.get("stage")
        if stage == "preflight":
            checks = preflight_checks()
            write_json(campaign_dir(campaign_id) / "preflight.json", checks)
            campaign["preflight"] = checks
            if not checks.get("all_ok"):
                campaign.setdefault("findings", []).append(
                    {
                        "severity": "blocking",
                        "spec_id": "preflight",
                        "message": "preflight checks failed",
                        "evidence": relative_to_root(
                            campaign_dir(campaign_id) / "preflight.json"
                        ),
                        "created_at": now_iso(),
                    }
                )
                return _finish_campaign(
                    campaign, "failed_preflight", "preflight failed"
                )
            campaign["stage"] = "fixtures"
            save_campaign(campaign)
            continue

        if stage == "fixtures":
            results = []
            for dataset_id in DATASET_IDS:
                check = verify_fixture(dataset_id, require_data=True)
                if not check.get("ok"):
                    try:
                        prepare_fixture(dataset_id)
                        check = verify_fixture(dataset_id, require_data=True)
                    except Exception as exc:  # noqa: BLE001
                        check = {
                            "dataset_id": dataset_id,
                            "ok": False,
                            "issues": [f"{type(exc).__name__}: {exc}"],
                        }
                results.append(check)
                if not check.get("ok"):
                    campaign.setdefault("findings", []).append(
                        {
                            "severity": "availability",
                            "spec_id": f"datasets/{dataset_id}",
                            "message": "; ".join(check.get("issues", [])),
                            "created_at": now_iso(),
                        }
                    )
            campaign["fixtures"] = results
            write_json(
                campaign_dir(campaign_id) / "fixtures.json", {"datasets": results}
            )
            campaign["stage"] = "probes"
            save_campaign(campaign)
            continue

        if stage == "probes":
            # Baseline pytest run.
            pytest_log = campaign_dir(campaign_id) / "baseline_pytest.log"
            baseline_tests = _run_log(
                [sys.executable, "-m", "pytest", "-q"],
                log_path=pytest_log,
                timeout=1800,
            )
            campaign["baseline_tests"] = baseline_tests
            probe_records = []
            for spec in discover_specs():
                if not spec.probes:
                    continue
                # Probe execution is read-only; spec/challenge-log updates happen
                # only on accepted campaign experiments or remediations.
                probes = run_spec_probes(spec, run_id=campaign_id)
                passed = bool(probes) and all(
                    p.get("status") == "passed" for p in probes
                )
                if not passed and max_attempts > 0:
                    # Bounded remediation via the serial hook if configured.
                    attempts = 0
                    while attempts < max_attempts and not passed:
                        attempts += 1
                        hook = os.environ.get("CHALLENGE_FIX_WORKER_CMD", "").strip()
                        if not hook:
                            break
                        failure = "; ".join(
                            f"{p.get('probe_id')}: {p.get('summary')}"
                            for p in probes
                            if p.get("status") != "passed"
                        )
                        _run_log(
                            hook.split(),
                            log_path=campaign_dir(campaign_id)
                            / "logs"
                            / f"probe_fix__{spec.slug}__{attempts}.log",
                            env={
                                "CHALLENGE_RUN_ID": campaign_id,
                                "CHALLENGE_SPEC_ID": spec.spec_id,
                                "CHALLENGE_SPEC_PATH": relative_to_root(spec.path),
                                "CHALLENGE_FAILURE_SUMMARY": failure[:8000],
                                "CHALLENGE_ATTEMPT": str(attempts),
                                "CHALLENGE_READ_ONLY_GIT": "1",
                                "CHALLENGE_NO_COMMIT": "1",
                            },
                        )
                        probes = run_spec_probes(spec, run_id=campaign_id)
                        passed = bool(probes) and all(
                            p.get("status") == "passed" for p in probes
                        )
                record = {
                    "spec_id": spec.spec_id,
                    "passed": passed,
                    "probes": [
                        {
                            "probe_id": p.get("probe_id"),
                            "status": p.get("status"),
                            "summary": p.get("summary"),
                        }
                        for p in probes
                    ],
                }
                probe_records.append(record)
                if not passed:
                    campaign.setdefault("findings", []).append(
                        {
                            "severity": "structural_probe",
                            "spec_id": spec.spec_id,
                            "message": "; ".join(
                                f"{p.get('probe_id')}: {p.get('summary')}"
                                for p in probes
                                if p.get("status") != "passed"
                            ),
                            "created_at": now_iso(),
                        }
                    )
            campaign["probes"] = probe_records
            write_json(
                campaign_dir(campaign_id) / "probe_results.json",
                probe_records,
            )
            campaign["stage"] = "baseline"
            save_campaign(campaign)
            continue

        if stage == "baseline":
            paused = _baseline_stage(campaign)
            if paused:
                return _finish_campaign(
                    campaign, "paused_budget", "deadline during baseline"
                )
            campaign["stage"] = "hypotheses"
            save_campaign(campaign)
            continue

        if stage == "hypotheses":
            if not campaign.get("hypotheses_seeded"):
                campaign["hypotheses"] = _seed_hypotheses(campaign)
                campaign["hypotheses_seeded"] = True
                write_json(
                    campaign_file(campaign_id, "hypotheses.json"),
                    campaign["hypotheses"],
                )
            campaign["stage"] = "experiment_prepare"
            save_campaign(campaign)
            continue

        if stage == "experiment_prepare":
            pending = _pending_hypotheses(campaign)
            if not pending:
                failed_baseline = [
                    case_id
                    for case_id in MODEL_CASE_ORDER
                    if (
                        campaign.get("baselines", {}).get("cases", {}).get(case_id)
                        or {}
                    ).get("status")
                    != "passed"
                ]
                if failed_baseline:
                    campaign.setdefault("findings", []).append(
                        {
                            "severity": "baseline_unresolved",
                            "spec_id": "campaign/baseline",
                            "message": (
                                "pending backlog exhausted with unresolved failed "
                                "baseline cases: " + ", ".join(failed_baseline)
                            ),
                            "created_at": now_iso(),
                        }
                    )
                    return _finish_campaign(
                        campaign,
                        "completed_with_blocked",
                        "unresolved baseline failures: " + ", ".join(failed_baseline),
                    )
                return _finish_campaign(
                    campaign, "completed", "productive backlog exhausted"
                )
            exhausted, why = _budget_exhausted(campaign)
            if exhausted:
                return _finish_campaign(campaign, "paused_budget", why)
            hypothesis = min(
                pending, key=lambda h: (-int(h.get("priority", 0)), h.get("id", ""))
            )
            return _prepare_worker_action(campaign, hypothesis)

        if stage == "experiment_worker_pending":
            # A step called before the worker submitted returns the same action.
            exp_id = campaign.get("current_experiment_id")
            exp_dir = campaign_dir(campaign_id) / "experiments" / str(exp_id)
            experiment = read_json(exp_dir / "experiment.json", {}) or {}
            if (exp_dir / "worker_result.json").exists():
                campaign["stage"] = "experiment_evaluate"
                save_campaign(campaign)
                continue
            worker_resp = ROOT / str(
                experiment.get("worker_response_path")
                or relative_to_root(exp_dir / "worker_response.txt")
            )
            if worker_resp.exists() and worker_resp.is_file():
                # The previous orchestrator may have saved the response but
                # crashed before campaign-submit; ingest only a parseable JSON
                # response on resume. A truncated/corrupt file is discarded and
                # the experiment retried from its backup.
                raw_response = worker_resp.read_text(encoding="utf-8", errors="replace")
                if _parse_json_response(raw_response) is not None:
                    submit_campaign_result(
                        campaign_id,
                        exp_id,
                        "worker",
                        str(experiment.get("worker_response_path") or worker_resp),
                        status="completed",
                    )
                    campaign = load_campaign(campaign_id)
                    continue
                try:
                    worker_resp.unlink()
                except OSError:
                    pass
            # A killed worker may have left partial unbacked edits. Restore the
            # pre-experiment snapshot before retrying the same experiment.
            manifest = read_json(exp_dir / "backup_manifest.json", {}) or {}
            if manifest and _changed_since_backup(manifest):
                restored = _restore_backup(exp_dir, manifest)
                experiment["recovered_worker_restore"] = restored
                _write_experiment(exp_dir, experiment)
                campaign.setdefault("findings", []).append(
                    {
                        "severity": "checkpoint_recovery",
                        "spec_id": f"campaign/{campaign_id}",
                        "message": (
                            f"restored {len(restored)} partial worker file(s) after "
                            f"interruption before retrying {exp_id}"
                        ),
                        "created_at": now_iso(),
                    }
                )
                save_campaign(campaign)
                _write_checkpoint(campaign, f"{exp_id}__worker_restore")
            prompt_path = exp_dir / "prompt_worker.md"
            return {
                "action": "worker",
                "campaign_id": campaign_id,
                "run_id": campaign_id,
                "experiment_id": exp_id,
                "hypothesis_id": experiment.get("hypothesis_id"),
                "prompt": (
                    prompt_path.read_text(encoding="utf-8")
                    if prompt_path.exists()
                    else ""
                ),
                "prompt_path": experiment.get("worker_prompt_path"),
                "result_path": experiment.get("worker_response_path"),
                "timeout_ms": 2 * 60 * 60 * 1000,
            }

        if stage == "experiment_evaluate":
            action = _evaluate_worker_stage(campaign)
            if action is not None:
                if action.get("action") == "continue":
                    campaign = load_campaign(campaign_id)
                    continue
                return action
            # rejected/needs review: loop to prepare next hypothesis.
            campaign = load_campaign(campaign_id)
            continue

        if stage == "experiment_analyst_pending":
            exp_id = campaign.get("current_experiment_id")
            exp_dir = campaign_dir(campaign_id) / "experiments" / str(exp_id)
            experiment = read_json(exp_dir / "experiment.json", {}) or {}
            if (exp_dir / "analyst_result.json").exists():
                campaign["stage"] = "experiment_decide"
                save_campaign(campaign)
                continue
            analyst_resp = ROOT / str(
                experiment.get("analyst_response_path")
                or relative_to_root(exp_dir / "analyst_response.txt")
            )
            if analyst_resp.exists() and analyst_resp.is_file():
                raw_response = analyst_resp.read_text(
                    encoding="utf-8", errors="replace"
                )
                if _parse_json_response(raw_response) is not None:
                    submit_campaign_result(
                        campaign_id,
                        exp_id,
                        "analyst",
                        str(experiment.get("analyst_response_path") or analyst_resp),
                        status="completed",
                    )
                    campaign = load_campaign(campaign_id)
                    continue
                try:
                    analyst_resp.unlink()
                except OSError:
                    pass
            prompt_path = exp_dir / "prompt_analyst.md"
            return {
                "action": "analyst",
                "campaign_id": campaign_id,
                "run_id": campaign_id,
                "experiment_id": exp_id,
                "hypothesis_id": experiment.get("hypothesis_id"),
                "prompt": (
                    prompt_path.read_text(encoding="utf-8")
                    if prompt_path.exists()
                    else ""
                ),
                "prompt_path": experiment.get("analyst_prompt_path"),
                "result_path": experiment.get("analyst_response_path"),
                "timeout_ms": 30 * 60 * 1000,
            }

        if stage == "experiment_decide":
            _decide_experiment(campaign)
            campaign = load_campaign(campaign_id)
            if (
                campaign.get("status")
                in CAMPAIGN_TERMINAL_STATUSES | CAMPAIGN_PAUSED_STATUSES
            ):
                return _done_payload(campaign)
            continue

        raise ValueError(f"unknown campaign stage {stage!r}")


def drive_campaign_without_subagents(
    campaign_id: str,
    *,
    worker_cmd: str | None = None,
    analyst_cmd: str | None = None,
) -> dict[str, Any]:
    """Drive a campaign with optional external serial worker/analyst hooks.

    Used by the direct CLI fallback when the Pi subagents extension is not
    available.  Missing hooks mark the experiment blocked/needs review and the
    campaign continues through the backlog rather than hanging.
    """
    worker_cmd = worker_cmd or os.environ.get("CHALLENGE_EXPERIMENT_WORKER_CMD", "")
    analyst_cmd = analyst_cmd or os.environ.get("CHALLENGE_ANALYST_CMD", "")
    while True:
        action = campaign_step(campaign_id)
        if action.get("action") == "done":
            return action
        if action.get("action") == "worker":
            role = "worker"
            cmd_template = worker_cmd
            env_extra = {
                "CHALLENGE_CAMPAIGN_ID": campaign_id,
                "CHALLENGE_EXPERIMENT_ID": action["experiment_id"],
                "CHALLENGE_PROMPT_PATH": action["prompt_path"],
                "CHALLENGE_PROMPT": action["prompt"],
                "CHALLENGE_NO_COMMIT": "1",
            }
        elif action.get("action") == "analyst":
            role = "analyst"
            cmd_template = analyst_cmd
            env_extra = {
                "CHALLENGE_CAMPAIGN_ID": campaign_id,
                "CHALLENGE_EXPERIMENT_ID": action["experiment_id"],
                "CHALLENGE_PROMPT_PATH": action["prompt_path"],
                "CHALLENGE_PROMPT": action["prompt"],
                "CHALLENGE_NO_COMMIT": "1",
            }
        else:
            continue
        exp_dir = campaign_dir(campaign_id) / "experiments" / action["experiment_id"]
        if not cmd_template:
            # No worker/analyst available: mark this experiment needs review and
            # continue with the rest of the backlog.
            exp_dir.mkdir(parents=True, exist_ok=True)
            result_path = ROOT / action["result_path"]
            result_path.write_text(
                json.dumps(
                    {
                        "status": "blocked",
                        "verdict": "needs_human_review",
                        "summary": "no serial worker/analyst hook configured",
                        "rationale": "no serial worker/analyst hook configured",
                    }
                ),
                encoding="utf-8",
            )
            submit_campaign_result(
                campaign_id,
                action["experiment_id"],
                role,
                action["result_path"],
                status="blocked",
            )
            continue
        result_path = ROOT / action["result_path"]
        env = os.environ.copy()
        env.update({**env_extra, "CHALLENGE_RESULT_PATH": str(result_path)})
        proc = subprocess.run(
            cmd_template.split(),
            check=False,
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=7200,
            env=env,
        )
        log_path = exp_dir / f"{role}_hook.log"
        log_path.write_text(
            f"$ {cmd_template}\n\n--- STDOUT ---\n{proc.stdout}\n\n--- STDERR ---\n{proc.stderr}\n",
            encoding="utf-8",
        )
        if not result_path.exists():
            result_path.write_text(proc.stdout or proc.stderr, encoding="utf-8")
        submit_campaign_result(
            campaign_id,
            action["experiment_id"],
            role,
            action["result_path"],
            status="completed" if proc.returncode == 0 else "failed",
        )


def run_all(
    *,
    run_id: str | None = None,
    resume: bool = True,
    max_attempts: int = 3,
    hours: float | None = None,
    until: str | None = None,
    max_experiments: int | None = None,
    fresh: bool = False,
) -> dict[str, Any]:
    campaign = initialize_campaign(
        run_id,
        fresh=(fresh or not resume),
        hours=hours,
        until=until,
        max_experiments=max_experiments,
        max_attempts=max_attempts,
    )
    if campaign.get("status") in CAMPAIGN_TERMINAL_STATUSES | CAMPAIGN_PAUSED_STATUSES:
        return load_run_state(campaign["campaign_id"]) or campaign
    drive_campaign_without_subagents(campaign["campaign_id"])
    return load_run_state(campaign["campaign_id"]) or load_campaign(
        campaign["campaign_id"]
    )
