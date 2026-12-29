"""Run directories, manifests, environment fingerprints and state files."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .paths import (
    INDEX_MD,
    REPORTS,
    ROOT,
    RUNS,
    STATE_JSON,
    ensure_directories,
    relative_to_root,
)


def now_iso() -> str:
    return _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat()


def json_default(value: Any) -> Any:
    """Convert common scientific-Python objects into JSON-safe summaries.

    Challenge artifacts deliberately embed fit configs and diagnostics.  Some
    legitimately reference in-memory objects such as an ArviZ DataTree passed
    as ``idata`` or a pandas DataFrame passed as ``source_data``.  Those objects
    must never break artifact persistence; replace them with compact,
    self-describing metadata rather than silently dropping the field.
    """
    module = type(value).__module__
    name = type(value).__name__
    if module.startswith("numpy"):
        if hasattr(value, "item"):
            try:
                return value.item()
            except (TypeError, ValueError):
                pass
        if hasattr(value, "tolist"):
            try:
                return value.tolist()
            except (TypeError, ValueError):
                pass
    if module.startswith("pandas"):
        if name == "DataFrame":
            desc: dict[str, Any] = {
                "__type__": "pandas.DataFrame",
                "shape": [int(dim) for dim in value.shape],
                "columns": [str(col) for col in value.columns],
            }
            if "series" in value.columns:
                try:
                    desc["series"] = sorted(
                        str(item) for item in value["series"].unique()
                    )
                except Exception:  # noqa: BLE001
                    desc["series_error"] = "unavailable"
            return desc
        if name == "Series":
            return {
                "__type__": "pandas.Series",
                "length": len(value),
                "name": str(getattr(value, "name", None)),
            }
        if hasattr(value, "isoformat"):
            try:
                return value.isoformat()
            except Exception:  # noqa: BLE001
                return str(value)
    if module.startswith("xarray") or name in {"DataTree", "Dataset", "DataArray"}:
        desc = {"__type__": f"{module}.{name}"}
        groups = getattr(value, "groups", None)
        if groups is not None:
            try:
                desc["groups"] = [str(group) for group in groups]
            except Exception:  # noqa: BLE001
                desc["groups_error"] = "unavailable"
        return desc
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return [json_default(item) for item in sorted(value, key=str)]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:  # noqa: BLE001
            return str(value)
    try:
        rendered = repr(value)
    except Exception:  # noqa: BLE001
        rendered = "<unrepr-able>"
    return {
        "__type__": f"{module}.{name}",
        "repr": rendered[:500],
    }


def sanitize_json_value(value: Any) -> Any:
    """Return a recursively JSON-safe representation of ``value``."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(item) for item in value]
    return sanitize_json_value(json_default(value))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=json_default) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _run_git(
    args: list[str], *, check: bool = False
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=check,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(
            ["git", *args], 127, "", f"{type(exc).__name__}: {exc}"
        )


def git_metadata() -> dict[str, Any]:
    head = _run_git(["rev-parse", "HEAD"])
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    status = _run_git(["status", "--porcelain=v1"])
    diff = _run_git(["diff", "--binary", "HEAD"])
    untracked: list[dict[str, str]] = []
    if status.returncode == 0:
        for line in status.stdout.splitlines():
            if line.startswith("?? "):
                rel = line[3:].strip()
                candidate = ROOT / rel
                if candidate.is_file():
                    untracked.append({"path": rel, "sha256": sha256_file(candidate)})
                elif candidate.is_dir():
                    # Hash files in untracked directories deterministically, but
                    # exclude generated run/report/cache artifacts and pycache so
                    # the working-tree hash is stable while the loop writes its
                    # own evidence.
                    volatile_roots = {
                        "runs",
                        "campaigns",
                        "reports",
                        "cache",
                        "__pycache__",
                        ".pytest_cache",
                    }
                    for child in sorted(candidate.rglob("*")):
                        rel_parts = child.relative_to(ROOT).parts
                        if child.is_file() and ".git" not in child.parts:
                            if any(part in volatile_roots for part in rel_parts):
                                continue
                            if child.suffix in {".pyc", ".pyo", ".tmp"}:
                                continue
                            if rel_parts[-1] in {"state.json", ".orchestrator.lock"}:
                                continue
                            if child.stat().st_size <= 2 * 1024 * 1024:
                                untracked.append(
                                    {
                                        "path": relative_to_root(child),
                                        "sha256": sha256_file(child),
                                    }
                                )
    tree_hash = hashlib.sha256()
    tree_hash.update(head.stdout.strip().encode())
    tree_hash.update(branch.stdout.strip().encode())
    tree_hash.update(status.stdout.encode())
    tree_hash.update(diff.stdout.encode(errors="replace"))
    for entry in untracked:
        tree_hash.update(entry["path"].encode())
        tree_hash.update(entry["sha256"].encode())
    return {
        "head": head.stdout.strip() or "unknown",
        "branch": branch.stdout.strip() or "unknown",
        "dirty": bool(status.stdout.strip()),
        "porcelain": status.stdout.splitlines(),
        "diff_hash": sha256_bytes(diff.stdout.encode(errors="replace")),
        "working_tree_hash": tree_hash.hexdigest(),
        "untracked_count": len(untracked),
        "untracked_digest": sha256_bytes(
            json.dumps(untracked, sort_keys=True).encode()
        ),
    }


def _version(module_name: str) -> str:
    try:
        from importlib.metadata import version

        return version(module_name)
    except Exception:  # noqa: BLE001
        return "unknown"


def environment_fingerprint() -> dict[str, Any]:
    packages = [
        "vangja",
        "pymc",
        "pytensor",
        "arviz",
        "numpy",
        "pandas",
        "numba",
        "jax",
        "numpyro",
        "pymc-extras",
        "scikit-learn",
        "scipy",
    ]
    lock = ROOT / "uv.lock"
    pyproject = ROOT / "pyproject.toml"
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {name: _version(name) for name in packages},
        "uv_lock_sha256": sha256_file(lock) if lock.exists() else None,
        "pyproject_sha256": sha256_file(pyproject) if pyproject.exists() else None,
        "cwd": str(Path.cwd()),
        "read_only_git": True,
    }


def _command_exists(executable: str) -> bool:
    return any(
        (Path(directory) / executable).exists()
        for directory in os.environ.get("PATH", "").split(os.pathsep)
        if directory
    )


def preflight_checks() -> dict[str, Any]:
    """Run non-mutating preflight checks used by run_all/check."""
    checks: dict[str, Any] = {}

    lock_check = subprocess.run(
        ["uv", "lock", "--check"],
        check=False,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )
    checks["uv_lock_check"] = {
        "ok": lock_check.returncode == 0,
        "returncode": lock_check.returncode,
        "stdout": lock_check.stdout.strip()[-2000:],
        "stderr": lock_check.stderr.strip()[-2000:],
    }

    import_check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import pytensor.link.numba.dispatch; "
                "import vangja, pymc, arviz, numpy, pandas; "
                "print('ok')"
            ),
        ],
        check=False,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    checks["import_check"] = {
        "ok": import_check.returncode == 0,
        "returncode": import_check.returncode,
        "stdout": import_check.stdout.strip()[-2000:],
        "stderr": import_check.stderr.strip()[-2000:],
    }

    syntax = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import ast, pathlib; "
                "roots=[pathlib.Path('src/vangja'), pathlib.Path('loop/dev/challenge')]; "
                "files=[p for root in roots for p in root.rglob('*.py') if '__pycache__' not in p.parts]; "
                "[ast.parse(p.read_text(encoding='utf-8'), filename=str(p)) for p in files]; "
                "print(len(files))"
            ),
        ],
        check=False,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    checks["syntax_check"] = {
        "ok": syntax.returncode == 0,
        "returncode": syntax.returncode,
        "stdout": syntax.stdout.strip()[-1000:],
        "stderr": syntax.stderr.strip()[-2000:],
    }

    docs_formula = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from vangja import LinearTrend, FourierSeasonality, UniformConstant, "
                "NormalConstant, BetaConstant; "
                "import vangja.datasets; "
                "print('exports-ok')"
            ),
        ],
        check=False,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    checks["public_imports"] = {
        "ok": docs_formula.returncode == 0,
        "returncode": docs_formula.returncode,
        "stdout": docs_formula.stdout.strip()[-1000:],
        "stderr": docs_formula.stderr.strip()[-2000:],
    }
    checks["all_ok"] = all(item.get("ok") for item in checks.values())
    checks["checked_at"] = now_iso()
    return checks


def new_run_id(prefix: str = "challenge") -> str:
    stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{os.getpid()}"


def run_dir_for(run_id: str) -> Path:
    return RUNS / run_id


def load_top_state() -> dict[str, Any]:
    return read_json(STATE_JSON, {}) or {}


def save_top_state(state: dict[str, Any]) -> None:
    ensure_directories()
    write_json(STATE_JSON, state)


def write_run_state(run_id: str, state: dict[str, Any]) -> None:
    directory = run_dir_for(run_id)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "state.json", state)
    # Keep the top-level state.json in sync as a compact durable pointer/mirror.
    top = {
        "schema_version": state.get("schema_version", "challenge-loop-state-1"),
        "run_id": run_id,
        "run_dir": relative_to_root(directory),
        "mode": state.get("mode"),
        "status": state.get("status"),
        "started_at": state.get("started_at"),
        "updated_at": state.get("updated_at"),
        "finished_at": state.get("finished_at"),
        "queue": state.get("queue", []),
        "manual_queue": state.get("manual_queue", []),
        "pending_manual_commands": state.get("pending_manual_commands", []),
        "changed_files": state.get("changed_files", []),
        "reversions": state.get("reversions", []),
        "findings": state.get("findings", []),
        "report_path": state.get("report_path"),
        "summary_path": state.get("summary_path"),
        "campaign_id": state.get("campaign_id"),
        "campaign_path": state.get("campaign_path"),
        "campaign_status": state.get("campaign_status"),
        "experiments_completed": state.get("experiments_completed", 0),
        "accepted_experiments": state.get("accepted_experiments", 0),
        "pending_hypotheses": state.get("pending_hypotheses", 0),
        "needs_human_review": state.get("needs_human_review", 0),
    }
    write_json(STATE_JSON, top)


def load_run_state(run_id: str) -> dict[str, Any]:
    return read_json(run_dir_for(run_id) / "state.json", {}) or {}


def initialize_run(
    *,
    run_id: str | None = None,
    mode: str = "run_all",
    command: str = "",
    args: dict[str, Any] | None = None,
    spec_ids: list[str] | None = None,
    probe_ids: list[str] | None = None,
    dataset_id: str | None = None,
    case_id: str | None = None,
    resume: bool = False,
) -> tuple[str, dict[str, Any]]:
    ensure_directories()
    if resume and run_id:
        state = load_run_state(run_id)
        if state:
            state["updated_at"] = now_iso()
            write_run_state(run_id, state)
            return run_id, state
    if resume and not run_id:
        top = load_top_state()
        active = top.get("run_id")
        if active and top.get("status") not in {
            "completed",
            "completed_with_blocked",
            "failed_preflight",
        }:
            state = load_run_state(active)
            if state:
                state["updated_at"] = now_iso()
                write_run_state(active, state)
                return active, state
    run_id = run_id or new_run_id(
        mode if mode in {"dataset", "model", "check", "run"} else "challenge"
    )
    directory = run_dir_for(run_id)
    for child in ("logs", "artifacts", "checkpoints"):
        (directory / child).mkdir(parents=True, exist_ok=True)
    git = git_metadata()
    env = environment_fingerprint()
    state = {
        "schema_version": "challenge-loop-state-1",
        "run_id": run_id,
        "mode": mode,
        "command": command,
        "args": args or {},
        "started_at": now_iso(),
        "updated_at": now_iso(),
        "finished_at": None,
        "status": "running",
        "working_tree": git,
        "environment_fingerprint": hashlib.sha256(
            json.dumps(env, sort_keys=True).encode()
        ).hexdigest(),
        "environment": env,
        "seeds": [42],
        "spec_ids": spec_ids or [],
        "probe_ids": probe_ids or [],
        "dataset_id": dataset_id,
        "case_id": case_id,
        "queue": [],
        "cursor": 0,
        "current_step": None,
        "manual_queue": [],
        "pending_manual_commands": [],
        "campaign_id": run_id if mode == "run_all" else None,
        "campaign_path": None,
        "campaign_status": None,
        "experiments_completed": 0,
        "accepted_experiments": 0,
        "pending_hypotheses": 0,
        "needs_human_review": 0,
        "changed_files": [],
        "reversions": [],
        "findings": [],
        "workers": [],
        "probe_results": [],
        "checkpoints": [],
        "report_path": None,
        "summary_path": None,
    }
    manifest = {
        "schema_version": "challenge-loop-manifest-1",
        "run_id": run_id,
        "mode": mode,
        "command": command,
        "args": args or {},
        "started_at": state["started_at"],
        "working_tree": git,
        "environment": env,
        "seeds": [42],
        "uv_lock_sha256": env.get("uv_lock_sha256"),
        "data_hashes": {},
        "status": "running",
        "no_git_commit_or_push": True,
    }
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "environment.json", env)
    write_json(directory / "fit_info.json", {})
    write_json(directory / "probe_results.json", [])
    write_run_state(run_id, state)
    return run_id, state


def update_run_artifacts(run_id: str, state: dict[str, Any]) -> None:
    directory = run_dir_for(run_id)
    state["updated_at"] = now_iso()
    manifest = read_json(directory / "manifest.json", {}) or {}
    manifest.update(
        {
            "status": state.get("status"),
            "finished_at": state.get("finished_at"),
            "working_tree_end": git_metadata(),
            "changed_files": state.get("changed_files", []),
            "reversions": state.get("reversions", []),
            "findings": state.get("findings", []),
            "pending_manual_commands": state.get("pending_manual_commands", []),
        }
    )
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "probe_results.json", state.get("probe_results", []))
    write_run_state(run_id, state)


def record_fit_info(
    run_id: str,
    key: str,
    fit_info: Any,
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    directory = run_dir_for(run_id)
    path = directory / "fit_info.json"
    data = read_json(path, {}) or {}
    if not isinstance(data, dict):
        data = {}
    entry: dict[str, Any] = {"fit_info": fit_info, "recorded_at": now_iso()}
    if extra:
        entry.update(extra)
    data[key] = entry
    write_json(path, data)


def attach_manifest_data_hashes(run_id: str, hashes: dict[str, Any]) -> None:
    directory = run_dir_for(run_id)
    manifest = read_json(directory / "manifest.json", {}) or {}
    manifest.setdefault("data_hashes", {}).update(hashes)
    write_json(directory / "manifest.json", manifest)


def write_summary_markdown(run_id: str, state: dict[str, Any]) -> Path:
    directory = run_dir_for(run_id)
    lines = [
        f"# Challenge run summary — {run_id}",
        "",
        f"- **mode:** {state.get('mode')}",
        f"- **status:** {state.get('status')}",
        f"- **started:** {state.get('started_at')}",
        f"- **finished:** {state.get('finished_at')}",
        f"- **working-tree hash:** `{(state.get('working_tree') or {}).get('working_tree_hash', 'unknown')}`",
        f"- **environment fingerprint:** `{state.get('environment_fingerprint', 'unknown')}`",
        "- **git policy:** no commit and no push; working-tree changes only",
        "",
        "## Spec results",
        "",
        "| spec | status | attempts | probes | note |",
        "|---|---|---:|---:|---|",
    ]
    for item in state.get("queue", []):
        lines.append(
            f"| `{item.get('spec_id')}` | {item.get('status')} | "
            f"{item.get('attempts', 0)} | {item.get('probe_count', 0)} | "
            f"{str(item.get('note', '')).replace('|', '/')[:180]} |"
        )
    lines.extend(["", "## Findings", ""])
    findings = state.get("findings", [])
    if not findings:
        lines.append("No findings recorded.")
    else:
        for finding in findings:
            lines.append(
                f"- **{finding.get('severity', 'info')}** `{finding.get('spec_id', '?')}`: "
                f"{finding.get('message', '')}"
            )
    lines.extend(["", "## Dataset/model development steps", ""])
    pending = state.get("pending_manual_commands", [])
    if not pending:
        lines.append("None recorded.")
    else:
        for command in pending:
            lines.append(f"- `{command}`")
    lines.extend(["", "## Changed files", ""])
    changed = state.get("changed_files", [])
    if not changed:
        lines.append("None recorded by the loop.")
    else:
        for path in changed:
            lines.append(f"- `{path}`")
    lines.append("")
    path = directory / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_reports(run_id: str, state: dict[str, Any]) -> tuple[Path, Path]:
    reports_dir = REPORTS
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"challenge_report_{run_id}.md"
    summary_path = reports_dir / f"summary_{run_id}.json"
    report_text = (run_dir_for(run_id) / "summary.md").read_text(encoding="utf-8")
    # Add pending/verification detail without ever mutating source or committing.
    report_path.write_text(report_text + "\n", encoding="utf-8")
    payload = {
        "schema_version": "challenge-loop-summary-1",
        "run_id": run_id,
        "mode": state.get("mode"),
        "status": state.get("status"),
        "started_at": state.get("started_at"),
        "finished_at": state.get("finished_at"),
        "report_path": relative_to_root(report_path),
        "run_dir": relative_to_root(run_dir_for(run_id)),
        "working_tree": state.get("working_tree", {}),
        "environment_fingerprint": state.get("environment_fingerprint"),
        "seeds": state.get("seeds", [42]),
        "queue": state.get("queue", []),
        "findings": state.get("findings", []),
        "changed_files": state.get("changed_files", []),
        "reversions": state.get("reversions", []),
        "pending_manual_commands": state.get("pending_manual_commands", []),
        "manual_queue": state.get("manual_queue", []),
        "no_git_commit_or_push": True,
    }
    write_json(summary_path, payload)
    state["report_path"] = relative_to_root(report_path)
    state["summary_path"] = relative_to_root(summary_path)
    write_run_state(run_id, state)
    # Update top-level human-readable index.
    index_lines = [
        "# Challenge loop index",
        "",
        "This index is generated from `loop/dev/challenge/specs/` and is safe to",
        "read as a compact status overview.  The loop never commits or pushes.",
        "",
        "## Specs",
        "",
        "| spec_id | status | rev | manual | probes | validation |",
        "|---|---|---:|---|---:|---|",
    ]
    from .specs import discover_specs, spec_summary

    for spec in discover_specs():
        summary = spec_summary(spec)
        validation = (
            "ok"
            if not summary["validation_findings"]
            else "; ".join(summary["validation_findings"]).replace("|", "/")
        )
        index_lines.append(
            f"| `{spec.spec_id}` | {spec.status} | {spec.revision} | "
            f"{'yes' if spec.manual else 'no'} | {len(spec.probes)} | {validation} |"
        )
    index_lines.extend(
        [
            "",
            "## Latest run",
            "",
            f"- run_id: `{run_id}`",
            f"- status: `{state.get('status')}`",
            f"- report: `{state.get('report_path')}`",
            f"- summary: `{state.get('summary_path')}`",
            "",
            "## Upstream lineage",
            "",
            "- `transcripts/pymcon_2020_hierarchical_time_series_with_prophet_and_pymc.md`",
            "- `transcripts/pydata_jeddah_bayesian_hierarchical_time_series_with_prophet_and_pymc3.md`",
            "",
        ]
    )
    INDEX_MD.write_text("\n".join(index_lines), encoding="utf-8")
    return report_path, summary_path
