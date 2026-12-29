"""Probe discovery and serial subprocess execution.

A probe is a standalone Python script under
``loop/dev/challenge/probes/<area>/<slug>/probe_*.py``.  It prints a final
single-line JSON receipt on stdout:

::

    {"probe_id": "P-...", "status": "passed", "summary": "...", ...}

The runner captures stdout/stderr to ``runs/<run-id>/logs/`` and parses the
last JSON object.  Exit code and JSON status must both agree for a pass.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .artifacts import now_iso, run_dir_for, sha256_file
from .paths import CHALLENGE, PROBES, ROOT, relative_to_root
from .specs import Spec


def probe_paths(spec: Spec) -> list[Path]:
    paths: list[Path] = []
    for entry in spec.probes:
        candidate = (
            (ROOT / entry).resolve() if not Path(entry).is_absolute() else Path(entry)
        )
        if candidate.is_dir():
            paths.extend(sorted(candidate.glob("probe_*.py")))
        elif candidate.exists():
            paths.append(candidate)
        else:
            # Front matter may list just a probe id/name; search the spec folder.
            folder = PROBES / spec.area / spec.slug
            matches = sorted(folder.glob(f"*{entry}*.py")) if folder.exists() else []
            paths.extend(matches)
    if not paths:
        folder = PROBES / spec.area / spec.slug
        if folder.exists():
            paths.extend(sorted(folder.glob("probe_*.py")))
    # De-duplicate while preserving order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def probe_id_from_path(path: Path) -> str:
    return path.stem


def parse_probe_output(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "status" in payload:
            return payload
    return None


def run_probe_script(
    script: Path,
    *,
    run_id: str | None = None,
    spec_id: str | None = None,
    timeout: int = 900,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    started = time.time()
    env = os.environ.copy()
    # Make looplib importable from standalone probe scripts.
    pythonpath = str(CHALLENGE)
    env["PYTHONPATH"] = (
        pythonpath + os.pathsep + env.get("PYTHONPATH", "")
        if env.get("PYTHONPATH")
        else pythonpath
    )
    env["CHALLENGE_SPEC_ID"] = spec_id or env.get("CHALLENGE_SPEC_ID", "")
    env["CHALLENGE_RUN_ID"] = run_id or env.get("CHALLENGE_RUN_ID", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)
    try:
        proc = subprocess.run(
            [sys.executable, str(script)],
            check=False,
            cwd=ROOT,
            text=True,
            capture_output=True,
            env=env,
            timeout=timeout,
        )
        stdout = proc.stdout
        stderr = proc.stderr
        returncode = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = (exc.stderr or "") + f"\nprobe timed out after {timeout}s"
        returncode = 124
        timed_out = True
    duration = round(time.time() - started, 3)
    payload = parse_probe_output(stdout)
    if payload is None:
        status = "passed" if returncode == 0 else "failed"
        payload = {
            "probe_id": probe_id_from_path(script),
            "status": status,
            "summary": (
                "probe emitted no JSON receipt; inferred from exit code"
                if returncode == 0
                else f"probe failed with exit code {returncode} and no JSON receipt"
            ),
            "checks": [],
            "metrics": {},
        }
    else:
        payload_status = str(payload.get("status", "failed"))
        if returncode != 0 and payload_status == "passed":
            payload["status"] = "failed"
            payload["summary"] = (
                str(payload.get("summary", "")) + f" (non-zero exit code {returncode})"
            ).strip()
        elif returncode == 0 and payload_status not in {"passed", "failed", "blocked"}:
            payload["status"] = "failed"

    result = {
        "spec_id": spec_id,
        "probe_id": str(payload.get("probe_id") or probe_id_from_path(script)),
        "script": relative_to_root(script),
        "status": str(payload.get("status", "failed")),
        "summary": str(payload.get("summary", "")),
        "checks": payload.get("checks", []),
        "metrics": payload.get("metrics", {}),
        "returncode": returncode,
        "timed_out": timed_out,
        "duration_s": duration,
        "started_at": now_iso(),
        "finished_at": now_iso(),
        "stdout_tail": stdout[-4000:],
        "stderr_tail": stderr[-4000:],
        "script_sha256": sha256_file(script),
    }
    if run_id:
        log_dir = run_dir_for(run_id) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        safe_spec = (spec_id or "unknown").replace("/", "__")
        log_path = log_dir / f"{safe_spec}__{result['probe_id']}.log"
        log_path.write_text(
            f"$ {sys.executable} {script}\n\n--- STDOUT ---\n{stdout}\n\n--- STDERR ---\n{stderr}\n",
            encoding="utf-8",
        )
        result["log_path"] = relative_to_root(log_path)
    return result


def run_spec_probes(
    spec: Spec,
    *,
    run_id: str | None = None,
    selected: list[str] | None = None,
    timeout: int = 900,
) -> list[dict[str, Any]]:
    scripts = probe_paths(spec)
    if not scripts:
        return [
            {
                "spec_id": spec.spec_id,
                "probe_id": "P-NONE",
                "script": None,
                "status": "blocked",
                "summary": "spec has no probe script",
                "returncode": None,
                "duration_s": 0.0,
            }
        ]
    if selected:
        wanted = set(selected)
        filtered = []
        for script in scripts:
            pid = probe_id_from_path(script)
            if pid in wanted or script.name in wanted or any(w in pid for w in wanted):
                filtered.append(script)
        if not filtered:
            return [
                {
                    "spec_id": spec.spec_id,
                    "probe_id": ",".join(selected),
                    "script": None,
                    "status": "blocked",
                    "summary": f"no probe matched {selected!r}",
                    "returncode": None,
                    "duration_s": 0.0,
                }
            ]
        scripts = filtered
    results: list[dict[str, Any]] = []
    for script in scripts:
        results.append(
            run_probe_script(
                script,
                run_id=run_id,
                spec_id=spec.spec_id,
                timeout=timeout,
            )
        )
    return results
