"""Autonomous run_all state machine and manual-step handlers (no git writes)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .artifacts import (
    attach_manifest_data_hashes,
    environment_fingerprint,
    git_metadata,
    initialize_run,
    load_run_state,
    load_top_state,
    now_iso,
    preflight_checks,
    read_json,
    run_dir_for,
    sha256_file,
    update_run_artifacts,
    write_json,
    write_run_state,
)
from .fixtures import (
    DATASET_IDS,
    fixture_dir,
    fixture_splits,
    prepare_fixture,
    verify_all_fixtures,
    verify_fixture,
)
from .models import (
    MANUAL_DATASET_COMMANDS,
    MANUAL_MODEL_COMMANDS,
    MODEL_CASES,
    run_model_case,
)
from .paths import CHALLENGE, ROOT, relative_to_root
from .probes import run_spec_probes
from .report import finalize_run
from .specs import (
    append_challenge_log,
    discover_specs,
    resolve_spec,
    validate_all_specs,
)

MAX_ATTEMPTS = 3


def _relative_files_from_git() -> list[str]:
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
    changed = []
    for line in proc.stdout.splitlines():
        if len(line) >= 4:
            changed.append(line[3:].strip())
    return sorted(set(changed))


def _run_subprocess_log(
    cmd: list[str],
    *,
    log_path: Path,
    timeout: int = 1800,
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
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
        timed_out = False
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
        "stdout_tail": stdout[-4000:],
        "stderr_tail": stderr[-4000:],
    }


def _add_finding(
    state: dict[str, Any],
    *,
    severity: str,
    spec_id: str,
    message: str,
    evidence: str | None = None,
) -> None:
    state.setdefault("findings", []).append(
        {
            "severity": severity,
            "spec_id": spec_id,
            "message": message,
            "evidence": evidence,
            "created_at": now_iso(),
        }
    )


def _checkpoint_working_tree(state: dict[str, Any], label: str) -> dict[str, Any]:
    """Record a working-tree patch/hash checkpoint without git writes."""
    run_id = state["run_id"]
    directory = run_dir_for(run_id) / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    git = git_metadata()
    diff_proc = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        check=False,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )
    patch_path = directory / f"{label}.patch"
    patch_path.write_text(diff_proc.stdout, encoding="utf-8")
    record = {
        "label": label,
        "created_at": now_iso(),
        "working_tree_hash": git.get("working_tree_hash"),
        "diff_hash": git.get("diff_hash"),
        "patch_path": relative_to_root(patch_path),
        "patch_sha256": sha256_file(patch_path),
        "changed_files": _relative_files_from_git(),
    }
    write_json(directory / f"{label}.json", record)
    state.setdefault("checkpoints", []).append(record)
    write_run_state(run_id, state)
    return record


def _preflight_stage(run_id: str, state: dict[str, Any]) -> dict[str, Any]:
    checks = preflight_checks()
    directory = run_dir_for(run_id)
    write_json(directory / "preflight.json", checks)
    state["preflight"] = checks
    if not checks.get("all_ok"):
        _add_finding(
            state,
            severity="blocking",
            spec_id="preflight",
            message="preflight checks failed",
            evidence=relative_to_root(directory / "preflight.json"),
        )
        state["status"] = "failed_preflight"
        state["finished_at"] = now_iso()
        state["cursor"] = 0
        update_run_artifacts(run_id, state)
        finalize_run(run_id, state)
        return state
    state["status"] = "running"
    update_run_artifacts(run_id, state)
    return state


def _fixture_stage(run_id: str, state: dict[str, Any]) -> dict[str, Any]:
    verifications = verify_all_fixtures(require_data=False)
    state["fixture_verification"] = verifications
    pending_dataset = []
    hashes: dict[str, Any] = {}
    for check in verifications:
        dataset_id = check["dataset_id"]
        if (
            not check.get("manifest_path")
            or not (fixture_dir(dataset_id) / "fixture_manifest.json").exists()
        ):
            pending_dataset.append(dataset_id)
        elif not check.get("ok"):
            _add_finding(
                state,
                severity="S1",
                spec_id="datasets/canonical-fixtures",
                message=f"fixture {dataset_id} failed verification: {'; '.join(check.get('issues', []))}",
                evidence=check.get("manifest_path"),
            )
        else:
            manifest = read_json(fixture_dir(dataset_id) / "fixture_manifest.json", {})
            hashes[dataset_id] = {
                name: meta.get("sha256")
                for name, meta in (manifest.get("files") or {}).items()
            }
    attach_manifest_data_hashes(run_id, hashes)
    commands = list(MANUAL_DATASET_COMMANDS) + list(MANUAL_MODEL_COMMANDS)
    state["manual_queue"] = [
        {"dataset_id": dataset_id, "status": "pending_manual"}
        for dataset_id in DATASET_IDS
    ]
    state["pending_manual_commands"] = commands
    state["pending_dataset_fixtures"] = pending_dataset
    write_json(
        run_dir_for(run_id) / "fixture_verification.json",
        {
            "datasets": verifications,
            "pending_dataset_fixtures": pending_dataset,
            "manual_queue": state["manual_queue"],
        },
    )
    update_run_artifacts(run_id, state)
    return state


def _baseline_tests_stage(run_id: str, state: dict[str, Any]) -> dict[str, Any]:
    log_path = run_dir_for(run_id) / "logs" / "baseline_pytest.log"
    result = _run_subprocess_log(
        [sys.executable, "-m", "pytest", "-q"],
        log_path=log_path,
        timeout=1800,
    )
    state["baseline_tests"] = result
    if result["returncode"] != 0:
        _add_finding(
            state,
            severity="baseline_failure",
            spec_id="preflight/baseline-tests",
            message="full pytest baseline failed; recorded as remediation input",
            evidence=result["log_path"],
        )
    write_json(run_dir_for(run_id) / "baseline_tests.json", result)
    update_run_artifacts(run_id, state)
    return state


def _run_related_tests(run_id: str, spec: Any, label: str) -> dict[str, Any]:
    if not spec.related_tests:
        return {"returncode": 0, "cmd": [], "skipped": True}
    log_path = run_dir_for(run_id) / "logs" / f"tests__{spec.slug}__{label}.log"
    existing = []
    for entry in spec.related_tests:
        node = entry.split("::", 1)[0]
        if (ROOT / node).exists() or (ROOT / entry).exists():
            existing.append(entry)
    if not existing:
        return {
            "returncode": 0,
            "cmd": [],
            "skipped": True,
            "note": "no existing test files",
        }
    return _run_subprocess_log(
        [sys.executable, "-m", "pytest", "-q", *existing],
        log_path=log_path,
        timeout=1800,
    )


def _try_external_fix_worker(
    run_id: str, spec: Any, failure_summary: str, attempt: int
) -> dict[str, Any]:
    """Optional serial fix-worker hook.

    Environment ``CHALLENGE_FIX_WORKER_CMD`` may point to an executable/script
    that receives ``CHALLENGE_*`` context variables and performs one bounded
    remediation attempt.  Absent this hook, no automated code edit is attempted
    and the attempt is recorded as blocked evidence.
    """
    cmd_template = os.environ.get("CHALLENGE_FIX_WORKER_CMD", "").strip()
    if not cmd_template:
        return {"configured": False, "attempted": False}
    log_path = run_dir_for(run_id) / "logs" / f"fix__{spec.slug}__attempt{attempt}.log"
    env = {
        "CHALLENGE_RUN_ID": run_id,
        "CHALLENGE_SPEC_ID": spec.spec_id,
        "CHALLENGE_SPEC_PATH": relative_to_root(spec.path),
        "CHALLENGE_FAILURE_SUMMARY": failure_summary[:8000],
        "CHALLENGE_ATTEMPT": str(attempt),
        "CHALLENGE_READ_ONLY_GIT": "1",
        "CHALLENGE_NO_COMMIT": "1",
    }
    cmd = cmd_template.split()
    result = _run_subprocess_log(cmd, log_path=log_path, timeout=1800, env=env)
    result["configured"] = True
    result["attempted"] = True
    return result


def _record_spec_outcome(
    spec: Any,
    *,
    run_id: str,
    state: dict[str, Any],
    probes: list[dict[str, Any]],
    decision: str,
    observed: str,
    new_status: str | None,
    changes: str,
    follow_up: str = "none",
) -> None:
    entry = {
        "run_id": run_id,
        "actor": "challenge-loop/run_all",
        "working_tree_hash": state.get("working_tree", {}).get(
            "working_tree_hash", "unknown"
        ),
        "environment_fingerprint": state.get("environment_fingerprint", "unknown"),
        "hypothesis": ", ".join(p.get("probe_id", "?") for p in probes) or spec.spec_id,
        "observed": observed,
        "decision": decision,
        "changes": changes,
        "follow_up": follow_up,
    }
    append_challenge_log(
        spec,
        entry,
        bump_revision=True,
        new_status=new_status,
    )


def _spec_stage(run_id: str, state: dict[str, Any]) -> dict[str, Any]:
    specs = [spec for spec in discover_specs() if not spec.manual]
    validation = validate_all_specs(discover_specs())
    for spec_id, findings in validation.items():
        if findings:
            _add_finding(
                state,
                severity="spec_validation",
                spec_id=spec_id,
                message="; ".join(findings),
            )
    if not state.get("queue"):
        state["queue"] = [
            {
                "spec_id": spec.spec_id,
                "title": spec.title,
                "area": spec.area,
                "status": "pending",
                "attempts": 0,
                "probe_count": len(spec.probes),
                "note": "",
                "probe_results": [],
            }
            for spec in specs
        ]
        state["cursor"] = 0
        update_run_artifacts(run_id, state)
    {item["spec_id"]: item for item in state["queue"]}
    for index, item in enumerate(state["queue"]):
        if item.get("status") in {"verified", "blocked", "passed", "failed"}:
            continue
        spec = resolve_spec(item["spec_id"], specs)
        state["cursor"] = index
        state["current_step"] = {
            "kind": "spec_probe",
            "spec_id": spec.spec_id,
            "started_at": now_iso(),
        }
        write_run_state(run_id, state)
        probes = run_spec_probes(spec, run_id=run_id)
        all_probe_results = state.setdefault("probe_results", [])
        all_probe_results.extend(probes)
        for result in probes:
            if result.get("status") == "passed":
                continue
        passed = bool(probes) and all(p.get("status") == "passed" for p in probes)
        item["probe_results"] = [
            {
                "probe_id": p.get("probe_id"),
                "status": p.get("status"),
                "summary": p.get("summary"),
                "log_path": p.get("log_path"),
            }
            for p in probes
        ]
        if passed:
            item["status"] = "verified"
            item["attempts"] = 0
            item["note"] = "all probes passed"
            # Record the clean verification in the spec challenge log.
            _record_spec_outcome(
                spec,
                run_id=run_id,
                state=state,
                probes=probes,
                decision="accept current",
                observed="; ".join(
                    f"{p.get('probe_id')}: {p.get('summary')}" for p in probes
                ),
                new_status="verified",
                changes="none (spec/challenge-log verification only)",
            )
        else:
            failure_summary = "; ".join(
                f"{p.get('probe_id')} [{p.get('status')}]: {p.get('summary')}"
                for p in probes
                if p.get("status") != "passed"
            )
            attempts = 0
            fixed = False
            while attempts < MAX_ATTEMPTS:
                attempts += 1
                item["attempts"] = attempts
                _checkpoint_working_tree(state, f"{spec.slug}__attempt{attempts}")
                fix_receipt = _try_external_fix_worker(
                    run_id, spec, failure_summary, attempts
                )
                state.setdefault("workers", []).append(
                    {
                        "kind": "fix_attempt",
                        "spec_id": spec.spec_id,
                        "attempt": attempts,
                        "receipt": fix_receipt,
                    }
                )
                if not fix_receipt.get("configured"):
                    item["note"] = (
                        "probe failure requires a serial worker remediation; "
                        "no CHALLENGE_FIX_WORKER_CMD configured"
                    )
                    _add_finding(
                        state,
                        severity="remediation_unavailable",
                        spec_id=spec.spec_id,
                        message=failure_summary,
                        evidence=probes[0].get("log_path") if probes else None,
                    )
                    break
                # Re-run probes and related tests after the fix worker.
                verify_probes = run_spec_probes(spec, run_id=run_id)
                all_probe_results.extend(verify_probes)
                tests_receipt = _run_related_tests(run_id, spec, f"attempt{attempts}")
                state.setdefault("workers", []).append(
                    {
                        "kind": "verify_attempt",
                        "spec_id": spec.spec_id,
                        "attempt": attempts,
                        "probes": [
                            {
                                "probe_id": p.get("probe_id"),
                                "status": p.get("status"),
                                "summary": p.get("summary"),
                            }
                            for p in verify_probes
                        ],
                        "tests": tests_receipt,
                    }
                )
                if (
                    all(p.get("status") == "passed" for p in verify_probes)
                    and tests_receipt.get("returncode", 0) == 0
                ):
                    fixed = True
                    probes = verify_probes
                    item["status"] = "verified"
                    item["note"] = f"remediated on attempt {attempts}"
                    break
                failure_summary = (
                    "; ".join(
                        f"{p.get('probe_id')} [{p.get('status')}]: {p.get('summary')}"
                        for p in verify_probes
                        if p.get("status") != "passed"
                    )
                    or failure_summary
                )
            if fixed:
                _record_spec_outcome(
                    spec,
                    run_id=run_id,
                    state=state,
                    probes=probes,
                    decision="modify",
                    observed="; ".join(
                        f"{p.get('probe_id')}: {p.get('summary')}" for p in probes
                    ),
                    new_status="verified",
                    changes="applied by serial remediation worker; see run checkpoints and logs",
                    follow_up=f"re-run affected manual model command(s): {', '.join(MANUAL_MODEL_COMMANDS[:3])} ...",
                )
                state.setdefault("changed_files", [])
                state["changed_files"] = _relative_files_from_git()
                state.setdefault("pending_manual_commands", [])
                for command in MANUAL_MODEL_COMMANDS:
                    if command not in state["pending_manual_commands"]:
                        state["pending_manual_commands"].append(command)
            else:
                item["status"] = "blocked"
                item["note"] = item.get("note") or f"failed after {attempts} attempt(s)"
                _add_finding(
                    state,
                    severity="blocked",
                    spec_id=spec.spec_id,
                    message=item["note"] + ": " + failure_summary,
                    evidence=probes[0].get("log_path") if probes else None,
                )
                _record_spec_outcome(
                    spec,
                    run_id=run_id,
                    state=state,
                    probes=probes,
                    decision="defer",
                    observed=failure_summary,
                    new_status="blocked",
                    changes="none accepted; evidence saved under run directory",
                    follow_up="manual remediation review required",
                )
        update_run_artifacts(run_id, state)
    state["cursor"] = len(state["queue"])
    state["current_step"] = None
    update_run_artifacts(run_id, state)
    return state


def _final_stage(run_id: str, state: dict[str, Any]) -> dict[str, Any]:
    # Re-validate the whole test suite after any remediation is complete.
    log_path = run_dir_for(run_id) / "logs" / "final_pytest.log"
    result = _run_subprocess_log(
        [sys.executable, "-m", "pytest", "-q"],
        log_path=log_path,
        timeout=1800,
    )
    state["final_tests"] = result
    if result["returncode"] != 0:
        _add_finding(
            state,
            severity="final_validation",
            spec_id="final/pytest",
            message="final pytest run failed",
            evidence=result["log_path"],
        )
    # Re-run all changed automated spec probes if any spec is still verified.
    all_probes = state.get("probe_results", [])
    failed_probes = [
        p for p in all_probes if p.get("status") not in {"passed", "blocked"}
    ]
    state["changed_files"] = _relative_files_from_git()
    blocked = [
        item for item in state.get("queue", []) if item.get("status") == "blocked"
    ]
    if result["returncode"] != 0 or failed_probes or blocked:
        status = "completed_with_blocked"
    else:
        status = "completed"
    state["status"] = status
    state["finished_at"] = now_iso()
    state["current_step"] = None
    update_run_artifacts(run_id, state)
    finalize_run(run_id, state)
    return state


def run_all(
    *,
    run_id: str | None = None,
    resume: bool = True,
    max_attempts: int = MAX_ATTEMPTS,
) -> dict[str, Any]:
    global MAX_ATTEMPTS
    MAX_ATTEMPTS = max(1, int(max_attempts))
    if run_id and resume:
        existing = load_run_state(run_id)
        if (
            existing
            and existing.get("status")
            not in {
                "completed",
                "completed_with_blocked",
                "failed_preflight",
            }
            or existing
        ):
            state = existing
        else:
            _, state = initialize_run(run_id=run_id, mode="run_all", command="run_all")
    else:
        # Reuse an unfinished active run from top-level state for idempotency.
        top = load_top_state()
        active = top.get("run_id")
        active_state = load_run_state(active) if active else {}
        if (
            resume
            and active_state
            and active_state.get("mode") == "run_all"
            and active_state.get("status")
            not in {"completed", "completed_with_blocked", "failed_preflight"}
        ):
            run_id, state = active, active_state
        else:
            run_id, state = initialize_run(
                run_id=run_id,
                mode="run_all",
                command="run_all",
                resume=False,
            )
    assert run_id is not None
    state["run_id"] = run_id
    # If preflight previously failed, resume can retry preflight only on a fresh
    # run; a completed report is returned as-is.
    if state.get("status") in {
        "completed",
        "completed_with_blocked",
        "failed_preflight",
    } and state.get("report_path"):
        return state
    state["status"] = "running"
    update_run_artifacts(run_id, state)
    _preflight_stage(run_id, state)
    if state.get("status") == "failed_preflight":
        return state
    if not state.get("fixture_verification"):
        _fixture_stage(run_id, state)
    if not state.get("baseline_tests"):
        _baseline_tests_stage(run_id, state)
    _spec_stage(run_id, state)
    _final_stage(run_id, state)
    return state


def run_single_spec(
    spec_id: str,
    *,
    probe_ids: list[str] | None = None,
    run_id: str | None = None,
    mode: str = "run",
) -> dict[str, Any]:
    specs = discover_specs()
    spec = resolve_spec(spec_id, specs)
    run_id, state = initialize_run(
        run_id=run_id,
        mode=mode,
        command=mode,
        args={"spec_id": spec.spec_id, "probe_ids": probe_ids or []},
        spec_ids=[spec.spec_id],
        probe_ids=probe_ids or [],
    )
    state["status"] = "running"
    state["working_tree"] = git_metadata()
    probes = run_spec_probes(spec, run_id=run_id, selected=probe_ids)
    state["probe_results"] = probes
    if mode == "check":
        tests_receipt = _run_related_tests(run_id, spec, "check")
        state["related_tests"] = tests_receipt
        passed = (
            bool(probes)
            and all(p.get("status") == "passed" for p in probes)
            and tests_receipt.get("returncode", 0) == 0
        )
    else:
        passed = bool(probes) and all(p.get("status") == "passed" for p in probes)
    state["queue"] = [
        {
            "spec_id": spec.spec_id,
            "status": "verified" if passed else "blocked",
            "attempts": 0,
            "probe_count": len(spec.probes),
            "note": (
                "all selected probes passed"
                if passed
                else "probe/check failure recorded; no source edits made"
            ),
            "probe_results": [
                {
                    "probe_id": p.get("probe_id"),
                    "status": p.get("status"),
                    "summary": p.get("summary"),
                    "log_path": p.get("log_path"),
                }
                for p in probes
            ],
        }
    ]
    state["changed_files"] = _relative_files_from_git()
    state["status"] = "completed" if passed else "completed_with_blocked"
    state["finished_at"] = now_iso()
    update_run_artifacts(run_id, state)
    finalize_run(run_id, state)
    return {"run_id": run_id, "state": state, "probes": probes, "passed": passed}


def record_spec_update(
    spec_id: str,
    *,
    decision: str = "accept current",
    observed: str = "manual record",
    status: str | None = None,
    changes: str = "recorded by /loop/dev/challenge/record",
) -> dict[str, Any]:
    spec = resolve_spec(spec_id)
    git = git_metadata()
    env = environment_fingerprint()
    import hashlib

    entry = {
        "actor": "human/record-command",
        "working_tree_hash": git.get("working_tree_hash"),
        "environment_fingerprint": hashlib.sha256(
            json.dumps(env, sort_keys=True).encode()
        ).hexdigest(),
        "hypothesis": "human-recorded decision",
        "observed": observed,
        "decision": decision,
        "changes": changes,
        "follow_up": "none",
    }
    append_challenge_log(spec, entry, bump_revision=True, new_status=status)
    return {
        "spec_id": spec.spec_id,
        "status": spec.status,
        "revision": spec.revision,
        "path": relative_to_root(spec.path),
    }


def dataset_step(dataset_id: str, *, probe_id: str | None = None) -> dict[str, Any]:
    if dataset_id not in DATASET_IDS:
        raise ValueError(
            f"unknown dataset id {dataset_id!r}; valid: {', '.join(DATASET_IDS)}"
        )
    run_id, state = initialize_run(
        mode="dataset",
        command="dataset",
        args={"dataset_id": dataset_id, "probe_id": probe_id},
        dataset_id=dataset_id,
        probe_ids=[probe_id] if probe_id else [],
    )
    result: dict[str, Any] = {
        "dataset_id": dataset_id,
        "started_at": now_iso(),
        "fast_policy": {
            "one_split_or_origin": True,
            "stock_subset": "STOCKS_CHALLENGE_TICKERS",
            "seed": 42,
            "manual_only": True,
        },
    }
    try:
        # Manual dataset step may prepare or verify its own fixture; no model fit.
        try:
            manifest = prepare_fixture(dataset_id)
            verify = verify_fixture(dataset_id, require_data=True)
        except Exception as prepare_exc:  # noqa: BLE001
            manifest = None
            verify = {
                "dataset_id": dataset_id,
                "ok": False,
                "issues": [f"{type(prepare_exc).__name__}: {prepare_exc}"],
                "manifest_path": relative_to_root(
                    fixture_dir(dataset_id) / "fixture_manifest.json"
                ),
            }
            result["availability_error"] = (
                f"{type(prepare_exc).__name__}: {prepare_exc}"
            )
        result["manifest"] = manifest
        result["verification"] = verify
        if manifest:
            result["split_summary"] = _dataset_split_summary(dataset_id)
        if probe_id:
            # Dataset probe scripts follow probes/datasets/<id>/probe_*.py when present.
            probe_dir = CHALLENGE / "probes" / "datasets" / dataset_id
            matches = (
                sorted(probe_dir.glob(f"*{probe_id}*.py")) if probe_dir.exists() else []
            )
            if matches:
                from .probes import run_probe_script

                result["probes"] = [
                    run_probe_script(
                        script,
                        run_id=run_id,
                        spec_id=f"datasets/{dataset_id}",
                    )
                    for script in matches
                ]
            else:
                result["probe_note"] = (
                    f"no dedicated probe script matching {probe_id!r}; fixture verification completed"
                )
        ok = bool(verify.get("ok"))
        result["status"] = "completed" if ok else "failed"
        if not ok:
            state.setdefault("findings", []).append(
                {
                    "severity": "availability",
                    "spec_id": f"datasets/{dataset_id}",
                    "message": "; ".join(verify.get("issues", [])),
                    "created_at": now_iso(),
                }
            )
    except Exception as exc:  # noqa: BLE001
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        state.setdefault("findings", []).append(
            {
                "severity": "error",
                "spec_id": f"datasets/{dataset_id}",
                "message": result["error"],
                "created_at": now_iso(),
            }
        )
    result["finished_at"] = now_iso()
    directory = run_dir_for(run_id)
    artifact_path = directory / "artifacts" / f"dataset_{dataset_id}.json"
    write_json(artifact_path, result)
    result["artifact_path"] = relative_to_root(artifact_path)
    state["dataset_result"] = result
    state["queue"] = [
        {
            "spec_id": f"datasets/{dataset_id}",
            "status": "verified" if result.get("status") == "completed" else "blocked",
            "attempts": 0,
            "probe_count": len(result.get("probes", [])),
            "note": result.get("error")
            or result.get("availability_error")
            or "fixture verified and manifest recorded",
        }
    ]
    state["changed_files"] = _relative_files_from_git()
    state["status"] = (
        "completed" if result.get("status") == "completed" else "completed_with_blocked"
    )
    state["finished_at"] = now_iso()
    update_run_artifacts(run_id, state)
    finalize_run(run_id, state)
    return {"run_id": run_id, "state": state, "result": result}


def _dataset_split_summary(dataset_id: str) -> dict[str, Any]:
    try:
        splits = fixture_splits(dataset_id)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    out: dict[str, Any] = {}
    for key, value in splits.items():
        if hasattr(value, "shape"):
            part = {
                "rows": int(value.shape[0]),
                "columns": list(value.columns),
            }
            if "series" in value.columns and len(value):
                part["series"] = sorted(str(s) for s in value["series"].unique())
                part["rows_by_series"] = {
                    str(k): int(v)
                    for k, v in value["series"].value_counts().sort_index().items()
                }
            if "ds" in value.columns and len(value):
                part["date_min"] = str(value["ds"].min().date())
                part["date_max"] = str(value["ds"].max().date())
            out[key] = part
        else:
            out[key] = str(value)
    return out


def model_step(case_id: str, *, full: bool = False) -> dict[str, Any]:
    if case_id not in MODEL_CASES:
        raise ValueError(
            f"unknown model case {case_id!r}; valid: {', '.join(MODEL_CASES)}"
        )
    case = MODEL_CASES[case_id]
    run_id, state = initialize_run(
        mode="model",
        command="model",
        args={"case_id": case_id, "full": bool(full)},
        case_id=case_id,
    )
    state["status"] = "running"
    update_run_artifacts(run_id, state)
    result = run_model_case(case_id, full=full, run_id=run_id)
    state["model_result"] = result
    state["queue"] = [
        {
            "spec_id": case.spec_id,
            "status": "verified" if result.get("status") == "passed" else "blocked",
            "attempts": 1 if result.get("status") != "passed" else 0,
            "probe_count": 1,
            "note": result.get("error")
            or (
                "model case passed fast/full gate"
                if result.get("status") == "passed"
                else "model case failed gate"
            ),
        }
    ]
    if result.get("status") != "passed":
        state.setdefault("findings", []).append(
            {
                "severity": "model_failure",
                "spec_id": case.spec_id,
                "message": result.get("error") or "model gate failed",
                "created_at": now_iso(),
            }
        )
    state["changed_files"] = _relative_files_from_git()
    state["status"] = (
        "completed" if result.get("status") == "passed" else "completed_with_blocked"
    )
    state["finished_at"] = now_iso()
    update_run_artifacts(run_id, state)
    finalize_run(run_id, state)
    return {"run_id": run_id, "state": state, "result": result}


# ---------------------------------------------------------------------------
# Step protocol for a bounded-context orchestrator subagent
# ---------------------------------------------------------------------------


def next_step(run_id: str | None = None) -> dict[str, Any]:
    """Return one compact orchestrator step without running the work."""
    state = load_run_state(run_id) if run_id else load_top_state()
    if not state:
        return {
            "done": False,
            "kind": "initialize",
            "instruction": "Run `uv run python loop/dev/challenge/cli.py run-all --run-id <id>`.",
        }
    if state.get("status") in {
        "completed",
        "completed_with_blocked",
        "failed_preflight",
    }:
        return {
            "done": True,
            "run_id": state.get("run_id"),
            "status": state.get("status"),
            "report_path": state.get("report_path"),
            "summary_path": state.get("summary_path"),
        }
    cursor = state.get("cursor", 0)
    queue = state.get("queue", [])
    if cursor < len(queue):
        item = queue[cursor]
        return {
            "done": False,
            "run_id": state.get("run_id"),
            "kind": "spec",
            "spec_id": item.get("spec_id"),
            "instruction": (
                "Run serial worker command: `uv run python loop/dev/challenge/cli.py "
                f"run {item.get('spec_id')} --run-id {state.get('run_id')}`. "
                "Never dispatch parallel workers and never commit or push."
            ),
        }
    return {
        "done": False,
        "run_id": state.get("run_id"),
        "kind": "finalize",
        "instruction": (
            "Run `uv run python loop/dev/challenge/cli.py run-all "
            f"--run-id {state.get('run_id')}` to finish and write the report."
        ),
    }


def worker_command_template(run_id: str) -> str:
    directory = run_dir_for(run_id)
    template = {
        "run_id": run_id,
        "no_git_commit_or_push": True,
        "serial_rule": "dispatch at most one worker at a time and wait",
        "steps": [
            "preflight: verify environment and state via cli.py preflight --run-id <id>",
            "execute: run cli.py run-all --run-id <id> (autonomous, zero prompts)",
            "verify: check report exists and state.status is terminal",
        ],
    }
    path = directory / "worker_command_template.json"
    write_json(path, template)
    return relative_to_root(path)
