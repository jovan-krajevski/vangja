"""Human approval gate for pre-fit dataset model designs.

The design phase writes one ``next_loop/design/<slug>_DESIGN.md`` per queued
dataset plus ``next_loop/design/DESIGN_SUMMARY.md``. No evaluation task may be
claimed by the driver until the human has explicitly approved the exact design
files. Any subsequent edit to a design file invalidates the approval hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .common import read_json, resolve_root, utc_now, write_json_atomic

DESIGN_DIR = "next_loop/design"
SUMMARY_FILE = "DESIGN_SUMMARY.md"
COMMON_FILE = "DESIGN_COMMON.md"
APPROVAL_FILE = "APPROVAL.json"
APPROVAL_SCHEMA = "vangja-next-design-approval/1"


class DesignError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_slugs(root: Path) -> list[str]:
    """Return dataset slugs from the task queue in queue order."""
    tasks_path = root / "next_loop" / "tasks.json"
    data = read_json(tasks_path)
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
        raise DesignError(f"missing or invalid task queue: {tasks_path}")
    slugs: list[str] = []
    for task in data["tasks"]:
        if task.get("kind") == "dataset":
            slug = task.get("slug")
            if not slug:
                raise DesignError(f"dataset task {task.get('id')} has no slug")
            if slug not in slugs:
                slugs.append(str(slug))
    return slugs


def design_paths(root: Path, slugs: list[str] | None = None) -> list[Path]:
    slugs = slugs if slugs is not None else dataset_slugs(root)
    paths = [root / DESIGN_DIR / COMMON_FILE, root / DESIGN_DIR / SUMMARY_FILE]
    paths.extend(root / DESIGN_DIR / f"{slug}_DESIGN.md" for slug in slugs)
    return paths


def design_hashes(root: Path, slugs: list[str] | None = None) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in design_paths(root, slugs):
        rel = str(path.relative_to(root))
        if not path.exists():
            raise DesignError(f"missing required design document: {rel}")
        hashes[rel] = _sha256(path)
    return hashes


def approval_path(root: Path) -> Path:
    return root / DESIGN_DIR / APPROVAL_FILE


def is_approved(root: Path) -> tuple[bool, str]:
    """Validate that a human approval exists and matches the current designs."""
    try:
        current = design_hashes(root)
    except DesignError as exc:
        return False, str(exc)
    path = approval_path(root)
    payload = read_json(path)
    if not isinstance(payload, dict):
        return False, f"no recorded design approval at {path.relative_to(root)}; run `uv run python -m next_loop.design approve --note \"...\"` after reviewing the design documents"
    if payload.get("schema") != APPROVAL_SCHEMA or payload.get("approved") is not True:
        return False, f"design approval at {path.relative_to(root)} is not approved"
    recorded = payload.get("design_hashes")
    if not isinstance(recorded, dict):
        return False, "design approval has no design_hashes"
    changed = sorted(
        rel
        for rel in sorted(set(recorded) | set(current))
        if recorded.get(rel) != current.get(rel)
    )
    if changed:
        return False, "design documents changed after approval: " + ", ".join(changed) + "; re-approve before experiments"
    return True, "designs approved and hashes match"


def status(root: Path) -> dict[str, Any]:
    try:
        current = design_hashes(root)
        missing: list[str] = []
        design_error = None
    except DesignError as exc:
        current = {}
        missing = [str(exc)]
        design_error = str(exc)
    payload = read_json(approval_path(root))
    approved, reason = is_approved(root)
    return {
        "schema": "vangja-next-design-status/1",
        "design_dir": DESIGN_DIR,
        "design_files": sorted(current),
        "missing_or_error": missing,
        "design_error": design_error,
        "approval_file": str(approval_path(root).relative_to(root)),
        "approved": approved,
        "reason": reason,
        "approval": payload if isinstance(payload, dict) else None,
        "updated_at": utc_now(),
    }


def approve(root: Path, *, note: str, approved_by: str = "human") -> dict[str, Any]:
    if not note.strip():
        raise DesignError("--note must not be empty: record what the human reviewed/approved")
    hashes = design_hashes(root)
    payload = {
        "schema": APPROVAL_SCHEMA,
        "approved": True,
        "approved_by": approved_by,
        "approved_at": utc_now(),
        "note": note.strip(),
        "design_hashes": hashes,
    }
    path = approval_path(root)
    write_json_atomic(path, payload)
    return payload


def revoke(root: Path) -> bool:
    path = approval_path(root)
    if path.exists():
        path.unlink()
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Design-document approval gate for next_loop")
    parser.add_argument("--root", default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    p_approve = sub.add_parser("approve")
    p_approve.add_argument("--note", required=True, help="human approval note / what was reviewed")
    p_approve.add_argument("--by", default="human", help="approver label (default: human)")
    sub.add_parser("revoke")
    args = parser.parse_args(argv)
    root = resolve_root(args.root)
    try:
        if args.command == "status":
            payload = status(root)
            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"design approval: {'APPROVED' if payload['approved'] else 'PENDING'}")
                print(f"reason: {payload['reason']}")
                if payload["design_files"]:
                    print("design files:")
                    for rel in payload["design_files"]:
                        print(f"  - {rel}")
                if payload.get("approval") and payload["approval"].get("approved_at"):
                    print(f"approved_at: {payload['approval']['approved_at']}")
                    print(f"note: {payload['approval'].get('note', '')}")
            return 0
        if args.command == "approve":
            payload = approve(root, note=args.note, approved_by=args.by)
            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"design approved at {payload['approved_at']} by {payload['approved_by']}: {len(payload['design_hashes'])} file(s) hashed")
            return 0
        if args.command == "revoke":
            removed = revoke(root)
            print("design approval revoked" if removed else "no design approval to revoke")
            return 0
    except DesignError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
