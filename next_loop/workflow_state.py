"""Per-dataset state and human design-approval records for the new loop.

Each dataset has its own directory ``next_loop/work/<dataset_id>/`` containing
``state.json``, ``approval.json`` and one folder per command stage.  There is
no automatic driver: every transition is initiated by an explicit pi command
(``/loop/dataset/<ID>/<COMMAND>``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .common import read_json, utc_now, write_json_atomic
from .registry import DatasetSpec, REPO_ROOT, get_dataset, is_development_only

STATE_SCHEMA = "vangja-next-dataset-state/1"
APPROVAL_SCHEMA = "vangja-next-design-approval/1"
STAGES = ("train_eval", "bayesian_workflow", "run", "methodology", "paper")
APPROVAL_FILES = (
    "next_loop/design/DESIGN_COMMON.md",
    "next_loop/design/DESIGN_SUMMARY.md",
)


def work_dir(root: Path, spec: DatasetSpec | str) -> Path:
    if isinstance(spec, str):
        spec = get_dataset(spec)
    return Path(root) / "next_loop" / "work" / spec.dataset_id


def stage_dir(root: Path, spec: DatasetSpec | str, stage: str) -> Path:
    return work_dir(root, spec) / stage


def state_path(root: Path, spec: DatasetSpec | str) -> Path:
    return work_dir(root, spec) / "state.json"


def approval_path(root: Path, spec: DatasetSpec | str) -> Path:
    return work_dir(root, spec) / "approval.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_state(spec: DatasetSpec) -> dict[str, Any]:
    return {
        "schema": STATE_SCHEMA,
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "title": spec.title,
        "stages": {stage: {"status": "not_run"} for stage in STAGES},
        "approval": {
            "approved": False,
            "stale": False,
            "approved_at": None,
            "note": "",
            "approval_file": str(approval_path(REPO_ROOT, spec).relative_to(REPO_ROOT)),
        },
        "updated_at": utc_now(),
    }


def load_state(root: Path, spec: DatasetSpec | str) -> dict[str, Any]:
    if isinstance(spec, str):
        spec = get_dataset(spec)
    payload = read_json(state_path(root, spec))
    if not isinstance(payload, dict):
        return default_state(spec)
    # Ensure a complete stage map when an older state file is encountered.
    state = default_state(spec)
    state.update({k: v for k, v in payload.items() if k not in {"stages", "approval"}})
    stages = payload.get("stages")
    if isinstance(stages, dict):
        for stage in STAGES:
            if stage in stages:
                state["stages"][stage] = stages[stage]
    approval = payload.get("approval")
    if isinstance(approval, dict):
        state["approval"].update(approval)
    return state


def save_state(root: Path, spec: DatasetSpec | str, state: dict[str, Any]) -> dict[str, Any]:
    if isinstance(spec, str):
        spec = get_dataset(spec)
    state["schema"] = STATE_SCHEMA
    state["dataset_id"] = spec.dataset_id
    state["slug"] = spec.slug
    state["title"] = spec.title
    state["updated_at"] = utc_now()
    write_json_atomic(state_path(root, spec), state)
    return state


def record_stage(
    root: Path,
    spec: DatasetSpec | str,
    stage: str,
    *,
    status: str,
    summary: str = "",
    artifacts: dict[str, Any] | None = None,
    error: str | None = None,
    design_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    if isinstance(spec, str):
        spec = get_dataset(spec)
    state = load_state(root, spec)
    now = utc_now()
    current = dict(state["stages"].get(stage) or {})
    current.setdefault("started_at", now)
    current.update(
        {
            "status": status,
            "updated_at": now,
            "summary": summary,
            "error": error,
            "artifacts": artifacts or {},
            "design_hashes": design_hashes or {},
        }
    )
    if status == "done":
        current["completed_at"] = now
    state["stages"][stage] = current
    refresh_approval_state(root, spec, state)
    save_state(root, spec, state)
    return state


def design_files(root: Path, spec: DatasetSpec) -> list[Path]:
    paths = [root / rel for rel in APPROVAL_FILES]
    paths.append(spec.design_path(root))
    return paths


def design_hashes(root: Path, spec: DatasetSpec | str) -> dict[str, str]:
    if isinstance(spec, str):
        spec = get_dataset(spec)
    hashes: dict[str, str] = {}
    for path in design_files(root, spec):
        if not path.exists():
            rel = path.relative_to(root) if path.is_relative_to(root) else path
            raise FileNotFoundError(f"missing required design file: {rel}")
        hashes[path.relative_to(root).as_posix()] = sha256_file(path)
    return hashes


def _development_waiver(root: Path, spec: DatasetSpec) -> dict[str, Any]:
    """Live approval record for a development-only dataset.

    The human explicitly waived design approval for development-only
    datasets. The current design hashes are still recorded and propagated so
    methodology/paper checks continue to match the exact design that was run.
    """
    hashes = design_hashes(root, spec)
    return {
        "schema": APPROVAL_SCHEMA,
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "approved": True,
        "approved_by": "development_only_waiver",
        "approved_at": None,
        "note": "Development-only dataset: human approval waived; current design hashes tracked live.",
        "design_hashes": hashes,
        "development_only": True,
    }


def _latest_stage_artifact(root: Path, spec: DatasetSpec, stage: str) -> dict[str, Any]:
    state = load_state(root, spec)
    stage_state = state.get("stages", {}).get(stage, {})
    artifacts = stage_state.get("artifacts") if isinstance(stage_state, dict) else {}
    if not isinstance(artifacts, dict):
        return {}
    out = dict(artifacts)
    manifest_rel = out.get("manifest")
    if isinstance(manifest_rel, str) and (root / manifest_rel).is_file():
        out["manifest_sha256"] = sha256_file(root / manifest_rel)
    return out


def approve_design(
    root: Path,
    spec: DatasetSpec | str,
    *,
    note: str,
    approved_by: str = "human",
) -> dict[str, Any]:
    if isinstance(spec, str):
        spec = get_dataset(spec)
    if not str(note).strip():
        raise ValueError("--note must not be empty: record what the human reviewed")
    hashes = design_hashes(root, spec)
    payload: dict[str, Any] = {
        "schema": APPROVAL_SCHEMA,
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "approved": True,
        "approved_by": approved_by,
        "approved_at": utc_now(),
        "note": str(note).strip(),
        "design_hashes": hashes,
        "evidence": {
            "train_eval": _latest_stage_artifact(root, spec, "train_eval"),
            "bayesian_workflow": _latest_stage_artifact(root, spec, "bayesian_workflow"),
        },
    }
    write_json_atomic(approval_path(root, spec), payload)
    state = load_state(root, spec)
    state["approval"] = {
        "approved": True,
        "stale": False,
        "approved_at": payload["approved_at"],
        "note": payload["note"],
        "approval_file": approval_path(root, spec).relative_to(root).as_posix(),
        "design_hashes": hashes,
    }
    save_state(root, spec, state)
    return payload


def revoke_design(root: Path, spec: DatasetSpec | str) -> bool:
    if isinstance(spec, str):
        spec = get_dataset(spec)
    path = approval_path(root, spec)
    removed = False
    if path.exists():
        path.unlink()
        removed = True
    state = load_state(root, spec)
    state["approval"] = {
        "approved": False,
        "stale": False,
        "approved_at": None,
        "note": "",
        "approval_file": path.relative_to(root).as_posix(),
    }
    save_state(root, spec, state)
    return removed


def _locked_run_hashes(
    root: Path, spec: DatasetSpec, payload: dict[str, Any]
) -> dict[str, str] | None:
    """Return the frozen approval hashes for an already-completed run.

    A finished /run is a locked artifact: later edits to shared design documents
    for future datasets must not invalidate its historical approval.  New
    experiment executions still require current hashes (``allow_locked=False``).
    """
    if payload.get("schema") != APPROVAL_SCHEMA or payload.get("approved") is not True:
        return None
    recorded = payload.get("design_hashes")
    if not isinstance(recorded, dict) or not recorded:
        return None
    state = load_state(root, spec)
    run_stage = state.get("stages", {}).get("run", {})
    if not isinstance(run_stage, dict) or run_stage.get("status") != "done":
        return None
    run_dir = stage_dir(root, spec, "run")
    run_summary = read_json(run_dir / "summary.json")
    run_manifest = read_json(run_dir / "manifest.json")
    if not isinstance(run_summary, dict) or not isinstance(run_manifest, dict):
        return None
    if run_summary.get("design_hashes") != recorded:
        return None
    if run_manifest.get("design_hashes") != recorded:
        return None
    stage_hashes = run_stage.get("design_hashes")
    if isinstance(stage_hashes, dict) and stage_hashes and stage_hashes != recorded:
        return None
    approval_sha = sha256_file(approval_path(root, spec))
    if run_manifest.get("approval_hash") and run_manifest.get("approval_hash") != approval_sha:
        return None
    return dict(recorded)


def approval_status(
    root: Path, spec: DatasetSpec | str, *, allow_locked: bool = True
) -> tuple[bool, str, dict[str, Any] | None]:
    if isinstance(spec, str):
        spec = get_dataset(spec)
    if is_development_only(spec):
        try:
            payload = _development_waiver(root, spec)
        except FileNotFoundError as exc:
            return False, str(exc), None
        return (
            True,
            "development-only dataset: human approval waived; current design hashes tracked live",
            payload,
        )
    path = approval_path(root, spec)
    payload = read_json(path)
    if not isinstance(payload, dict):
        return (
            False,
            "no design approval recorded for this dataset; run "
            f"/loop/dataset/{spec.dataset_id}/approve_design after reviewing the design",
            None,
        )
    if payload.get("schema") != APPROVAL_SCHEMA or payload.get("approved") is not True:
        return False, "design approval record is not valid", payload
    try:
        current = design_hashes(root, spec)
    except FileNotFoundError as exc:
        return False, str(exc), payload
    recorded = payload.get("design_hashes")
    if not isinstance(recorded, dict):
        return False, "design approval has no design_hashes", payload
    changed = sorted(
        rel
        for rel in sorted(set(recorded) | set(current))
        if recorded.get(rel) != current.get(rel)
    )
    if changed:
        if allow_locked and _locked_run_hashes(root, spec, payload) is not None:
            return (
                True,
                "locked completed run: persisted approval and /run design hashes match; "
                "shared design documents changed only for future datasets ("
                + ", ".join(changed)
                + ")",
                payload,
            )
        return (
            False,
            "design documents changed after approval: "
            + ", ".join(changed)
            + "; re-approve before running the experiment",
            payload,
        )
    return True, "design approved and hashes match", payload


def refresh_approval_state(root: Path, spec: DatasetSpec, state: dict[str, Any]) -> None:
    """Update the cached approval flags in ``state`` without writing state."""
    path = approval_path(root, spec)
    if is_development_only(spec):
        approval = state.get("approval") if isinstance(state.get("approval"), dict) else {}
        try:
            payload = _development_waiver(root, spec)
        except FileNotFoundError as exc:
            approval.update({"approved": False, "stale": False, "note": str(exc)})
            state["approval"] = approval
            return
        approval.update(
            {
                "approved": True,
                "stale": False,
                "locked": False,
                "approved_at": None,
                "note": payload["note"],
                "approval_file": None,
                "design_hashes": dict(payload["design_hashes"]),
                "development_only": True,
                "approved_by": "development_only_waiver",
            }
        )
        state["approval"] = approval
        return
    payload = read_json(path)
    approval = state.get("approval") if isinstance(state.get("approval"), dict) else {}
    if not isinstance(payload, dict):
        approval.update({"approved": False, "stale": False})
        state["approval"] = approval
        return
    approved, _reason, status_payload = approval_status(root, spec, allow_locked=True)
    try:
        current = design_hashes(root, spec)
        recorded = (
            status_payload.get("design_hashes")
            if isinstance(status_payload, dict)
            and isinstance(status_payload.get("design_hashes"), dict)
            else {}
        )
        mismatch = any(recorded.get(rel) != current.get(rel) for rel in set(recorded) | set(current))
        locked = bool(approved and mismatch)
    except FileNotFoundError:
        mismatch, locked = False, False
    stale = bool(mismatch and not approved)
    approval.update(
        {
            "approved": bool(approved),
            "stale": stale,
            "locked": locked,
            "approved_at": payload.get("approved_at"),
            "note": payload.get("note", ""),
            "approval_file": path.relative_to(root).as_posix(),
        }
    )
    state["approval"] = approval


def state_with_approval(root: Path, spec: DatasetSpec | str) -> dict[str, Any]:
    if isinstance(spec, str):
        spec = get_dataset(spec)
    state = load_state(root, spec)
    refresh_approval_state(root, spec, state)
    return state


def require_approval(root: Path, spec: DatasetSpec | str) -> dict[str, Any]:
    # A new/continued /run must match current design files; locked historical
    # approval is valid only for already-frozen artifacts, not new executions.
    approved, reason, payload = approval_status(root, spec, allow_locked=False)
    if not approved:
        if isinstance(spec, str):
            spec = get_dataset(spec)
        raise PermissionError(
            f"dataset {spec.dataset_id} is not approved for experiment runs: {reason}"
        )
    return payload or {}


__all__ = [
    "STATE_SCHEMA",
    "APPROVAL_SCHEMA",
    "STAGES",
    "work_dir",
    "stage_dir",
    "state_path",
    "approval_path",
    "load_state",
    "save_state",
    "record_stage",
    "design_files",
    "design_hashes",
    "approve_design",
    "revoke_design",
    "approval_status",
    "state_with_approval",
    "require_approval",
    "sha256_file",
]
