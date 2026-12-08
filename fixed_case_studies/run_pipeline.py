"""The one entry point for producing study artifacts.

    uv run python fixed_case_studies/run_pipeline.py --study all --profile full

Why one script: the result must be reproducible from a single command on this
machine (no containers, no cluster scheduler).  The script:

* runs the stages in a fixed order for each study;
* checkpoints at two levels — every study cell has its own manifest and is
  skipped on re-run, and the pipeline records completed stages in
  ``fixed_case_studies/results/pipeline_state.json``;
* writes a live ``progress.json`` for the loop watchdog after every completed
  cell (the runners call ``common.progress_tick``);
* hashes every produced output and writes a run manifest with the commit,
  package versions, seeds, data hashes and stage timings; a ``--dry-run``
  manifest is marked ``dry_run: true`` with ``ok: false``, because a plan is
  never evidence that a stage ran; a real invocation that executes no stage
  is likewise marked ``status: "no_op"`` with ``ok: false``;
* refuses the confirmation stage unless it is requested explicitly, and the
  study script re-verifies the frozen-origin hash.

Stages
------
smart_home:  fetch -> main -> baselines -> report -> leaderboard
stocks:      fetch -> development -> baselines -> report -> leaderboard
             (confirmation is opt-in with ``--allow-confirmation``)
mechanism:   run -> diagnostics -> report  (synthetic; never part of --study all)

Profiles
--------
full   the frozen matrices as committed.
smoke  one origin/config and a short horizon for stocks; one config and the
       primary split for smart home.  Recorded as ``profile=smoke`` in every
       stage record so smoke numbers can never be mistaken for the study.

Examples
--------
    # Full study, resume-friendly
    uv run python fixed_case_studies/run_pipeline.py --study all --profile full

    # Fast end-to-end check
    uv run python fixed_case_studies/run_pipeline.py --study smart_home --profile smoke

    # Confirmation, after the human gate (--allow-confirmation is required:
    # without it the four confirmation stages are never added to the plan)
    uv run python fixed_case_studies/run_pipeline.py --study stocks --allow-confirmation --stages confirmation

    # Show what would run, without running anything (the manifest is a plan,
    # not evidence)
    uv run python fixed_case_studies/run_pipeline.py --study all --dry-run

A real invocation that executes no stage (a resume with every stage already
finished, or a ``--stages`` name that matches nothing) is marked
``status: "no_op"`` / ``ok: false`` with ``outputs: {}``, for the same reason.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "fixed_case_studies" / "results"
STATE_FILE = RESULTS / "pipeline_state.json"
PYTHON = sys.executable

sys.path.insert(0, str(ROOT))


@dataclass
class Stage:
    name: str
    script: str
    args: list[str] = field(default_factory=list)
    total: int = 1
    needs_approval: bool = False


# The four configurations the stocks confirmation stage scores.  Fixed by
# human gate G-009 (approved 2026-12-07T23:25:13Z, .pi/state/GATES.jsonl seq
# 20) and decision D-012 (option 2c): the two pre-registered FINALIST_PAIRS
# in ``stocks/config.py``.  ``seasonal_reg_on`` remains the only primary /
# selected model; ``no_transfer``, ``transfer_only`` and ``target_only`` are
# pre-registered comparisons, NEVER a confirmation-stage selection input.
# The order is part of the contract: it fixes ``seed_for(oi, ci)`` for the
# confirmation cells (ci is the index in this tuple).
CONFIRMATION_CONFIGS = (
    "seasonal_reg_on",
    "no_transfer",
    "transfer_only",
    "target_only",
)


def smart_home_splits() -> list[dict]:
    from fixed_case_studies.smart_home import config as cfg

    data_end = __import__("pandas").Timestamp(cfg.DATA_END)
    splits = [
        {"label": "primary", "train_end": cfg.PRIMARY_TRAIN_CUTOFF, "horizon": cfg.HORIZON_DAYS}
    ]
    for r in cfg.ROLLING_ORIGINS:
        splits.append(
            {
                **r,
                "horizon": int((data_end - __import__("pandas").Timestamp(r["train_end"])).days) + 1,
            }
        )
    return splits


def smart_home_stages(profile: str) -> list[Stage]:
    from fixed_case_studies import common
    from fixed_case_studies.smart_home import config as cfg

    splits = smart_home_splits()
    if profile == "smoke":
        configs = ["main"]
        split_count = 1
    else:
        configs = list(cfg.MAIN_MATRIX)
        split_count = len(splits)

    seeds = 0
    for name in configs:
        seeds += len(common.FINALIST_SEEDS) if name in {"main", "no_transfer"} else 1

    stages = [
        Stage("fetch", "fixed_case_studies/smart_home/01_fetch_data.py", total=1),
        Stage(
            "main",
            "fixed_case_studies/smart_home/03_run_main.py",
            args=["--configs", *configs, *(["--splits", "primary"] if profile == "smoke" else [])],
            total=split_count * seeds,
        ),
        Stage(
            "baselines",
            "fixed_case_studies/smart_home/04_run_baselines.py",
            args=["--splits", "primary"] if profile == "smoke" else [],
            total=split_count,
        ),
        Stage("report", "fixed_case_studies/smart_home/05_report.py", total=1),
        Stage("leaderboard", "fixed_case_studies/leaderboard.py", total=1),
    ]
    return stages


def _confirmation_origins() -> list[str]:
    """The 24 frozen confirmation origins, hash-verified, in file order."""
    from fixed_case_studies import common

    frozen = common.load_confirmation_origins(
        ROOT / "fixed_case_studies" / "protocol"
    )
    return frozen["origin"].dt.strftime("%Y-%m-%d").tolist()


def stocks_stages(profile: str, allow_confirmation: bool) -> list[Stage]:
    from fixed_case_studies.stocks import config as cfg

    if profile == "smoke":
        dev_origins = [cfg.DEV_ORIGINS[0]]
        configs = ["target_only", "transfer_only"]
        max_stocks = ["--max-stocks", "8", "--horizon-days", "30"]
    else:
        dev_origins = list(cfg.DEV_ORIGINS)
        configs = list(cfg.MAIN_MATRIX)
        max_stocks = []

    # The confirmation run needs the 24 frozen 2023-2024 universes on disk
    # (03_run_confirmation.py scores an availability gap, not a cell, when a
    # universe file is missing).  Only a confirmation plan fetches them: the
    # development plan must stay byte-identical to the archived one.
    fetch_origins = list(dev_origins)
    if allow_confirmation:
        frozen = _confirmation_origins()
        fetch_origins = list(dict.fromkeys([*dev_origins, *frozen]))

    stages = [
        Stage(
            "fetch",
            "fixed_case_studies/stocks/01_fetch_data.py",
            args=["--origins", *fetch_origins],
            total=len(fetch_origins),
        ),
        Stage(
            "development",
            "fixed_case_studies/stocks/02_run_development.py",
            args=["--origins", *dev_origins, "--configs", *configs, *max_stocks],
            total=len(dev_origins) * len(configs),
        ),
        Stage(
            "baselines",
            "fixed_case_studies/stocks/04_run_baselines.py",
            args=["--stage", "development", "--origins", *dev_origins, *max_stocks],
            total=len(dev_origins),
        ),
        Stage("report", "fixed_case_studies/stocks/05_report.py", total=1),
        Stage("leaderboard", "fixed_case_studies/leaderboard.py", total=1),
    ]
    if allow_confirmation:
        origins = _confirmation_origins()
        stages += [
            Stage(
                "confirmation",
                "fixed_case_studies/stocks/03_run_confirmation.py",
                args=["--confirmation-approved", "--configs", *CONFIRMATION_CONFIGS],
                total=len(origins) * len(CONFIRMATION_CONFIGS),
                needs_approval=True,
            ),
            Stage(
                "baselines_confirmation",
                "fixed_case_studies/stocks/04_run_baselines.py",
                args=["--stage", "confirmation", "--confirmation-approved"],
                total=len(origins),
                needs_approval=True,
            ),
            Stage("report_confirmation", "fixed_case_studies/stocks/05_report.py", total=1),
            Stage("leaderboard_confirmation", "fixed_case_studies/leaderboard.py", total=1),
        ]
    return stages


def mechanism_stages(profile: str) -> list[Stage]:
    """The synthetic mechanism study: run -> diagnostics -> report.

    It is deliberately not part of ``--study all``: it is a separate,
    synthetic study with its own frozen protocol and its own results tree.
    The profile smoke grid is one scenario x five arms x one draw (five target
    cells), which is the minimum that proves the kill/resume path while
    touching every arm.
    """
    from fixed_case_studies.mechanism import generate

    protocol = generate.verify_protocol()
    grid = generate.grid_cells(protocol, profile)
    stages = [
        Stage(
            "run",
            "fixed_case_studies/mechanism/runner.py",
            args=["--profile", profile, "--stage", "run"],
            total=len(grid),
        )
    ]
    if profile == "full":
        stages.append(
            Stage(
                "diagnostics",
                "fixed_case_studies/mechanism/runner.py",
                args=["--profile", profile, "--stage", "diagnostics"],
                total=len(protocol["diagnostics"]["cells"]),
            )
        )
    stages.append(
        Stage(
            "report",
            "fixed_case_studies/mechanism/report.py",
            args=["--profile", profile],
            total=1,
        )
    )
    return stages


def run_id() -> str:
    sha = "nogit"
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        pass
    return f"{datetime.now().strftime('%Y%m%dT%H%M%S')}-{sha}"


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            return {}
    return {}


def save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    tmp.replace(STATE_FILE)


def stage_key(study: str, stage: Stage, profile: str) -> str:
    return f"{study}:{stage.name}:{profile}:{' '.join(stage.args)}"


def stream_command(cmd: list[str], *, stage: str, progress_file: Path, total: int, timeout_min: float) -> int:
    """Run ``cmd`` with a live progress file and a hard timeout.

    On timeout the whole process group is terminated, the progress file is
    marked ``timed_out``, and the exit code is 124 (the same convention the
    local runner classifies).
    """
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "VANGJA_PROGRESS_FILE": str(progress_file),
            "VANGJA_PROGRESS_TOTAL": str(total),
            "VANGJA_STAGE": stage,
            "VANGJA_PROFILE": os.environ.get("VANGJA_PROFILE", "full"),
            # Default to CPU everywhere; an explicit JAX_PLATFORMS in the
            # caller's environment wins (see DEVICE_BENCHMARK.md).
            "JAX_PLATFORMS": env.get("JAX_PLATFORMS", "cpu"),
            "XLA_PYTHON_CLIENT_PREALLOCATE": env.get("XLA_PYTHON_CLIENT_PREALLOCATE", "false"),
            "PYTHONUNBUFFERED": "1",
        }
    )
    started = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    log_path = progress_file.parent / "stage.log"
    with open(log_path, "a", encoding="utf-8") as log:
        header = f"\n===== {datetime.now().isoformat()} :: {shlex.join(cmd)}\n"
        sys.stdout.write(header)
        log.write(header)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
                log.flush()
                if timeout_min and (time.time() - started) > timeout_min * 60:
                    raise TimeoutError
            rc = proc.wait()
        except TimeoutError:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                rc = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                rc = 124
            rc = 124
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
    if rc == 0:
        _mark_progress(progress_file, "finished", started)
    else:
        _mark_progress(progress_file, "failed" if rc != 124 else "timed_out", started, exit_code=rc)
    return rc


def _mark_progress(path: Path, status: str, started: float, **extra) -> None:
    try:
        payload = json.loads(path.read_text())
    except Exception:
        payload = {}
    payload.update(
        {
            "status": status,
            "updated_at": datetime.now().isoformat(),
            "finished_at": datetime.now().isoformat(),
            "elapsed_seconds": round(time.time() - started, 1),
            **extra,
        }
    )
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def hash_outputs(paths: list[Path]) -> dict[str, str]:
    from fixed_case_studies import common

    def key(p: Path) -> str:
        try:
            # Repo-relative is what every committed manifest uses, but
            # ``--out-root`` may point outside the checkout (see the stage
            # record above); record the absolute path there instead of
            # crashing on the first produced file.
            return str(p.relative_to(ROOT))
        except ValueError:
            return str(p)

    out: dict[str, str] = {}
    for p in paths:
        if p.is_file():
            out[key(p)] = common.sha256_file(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    out[key(f)] = common.sha256_file(f)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--study", choices=["smart_home", "stocks", "mechanism", "all"], default="all"
    )
    ap.add_argument("--profile", choices=["full", "smoke"], default="full")
    ap.add_argument("--stages", nargs="*", default=None, help="run only these stage names")
    ap.add_argument("--allow-confirmation", action="store_true")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="record the planned stages only; the manifest is marked dry_run and is not evidence",
    )
    ap.add_argument(
        "--run-id",
        default=None,
        help="explicit run directory name (default: timestamp-commit); the local "
        "experiment watchdog needs a stable, pre-declarable progress path",
    )
    ap.add_argument("--force", action="store_true", help="re-run stages recorded as finished")
    ap.add_argument("--stage-timeout-minutes", type=float, default=0.0)
    ap.add_argument("--out-root", type=Path, default=RESULTS / "pipeline")
    args = ap.parse_args()

    from fixed_case_studies import common

    studies = ["smart_home", "stocks"] if args.study == "all" else [args.study]
    if args.study == "stocks" and args.allow_confirmation and args.profile == "smoke":
        raise SystemExit("refusing confirmation with profile=smoke")

    os.environ["VANGJA_PROFILE"] = args.profile
    if args.run_id is not None:
        # A caller-chosen run id makes the checkpoint paths (progress files,
        # stage logs) knowable before the job starts, which is what the local
        # runner's watchdog and the experiment record require. Keep it a plain
        # directory name: no separators, no traversal.
        if not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_id) or args.run_id in {".", ".."}:
            raise SystemExit(
                f"invalid --run-id {args.run_id!r}: use only letters, digits, '.', '_' and '-' "
                "(no path separators or traversal)"
            )
        rid = args.run_id
    else:
        rid = run_id()
    os.environ["VANGJA_RUN_ID"] = rid
    run_dir = args.out_root / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    state = load_state()
    manifest: dict = {
        "schema": "vangja-pipeline/1.0",
        "run_id": rid,
        "started_at": datetime.now().isoformat(),
        "commit": common.commit_sha(ROOT),
        "environment": common.environment_info(),
        "profile": args.profile,
        "study": args.study,
        "dry_run": bool(args.dry_run),
        "stages": [],
    }
    rc_total = 0
    for study in studies:
        if study == "smart_home":
            stages = smart_home_stages(args.profile)
        elif study == "mechanism":
            stages = mechanism_stages(args.profile)
        else:
            stages = stocks_stages(args.profile, args.allow_confirmation)
        if args.stages:
            allow = set(args.stages)
            stages = [s for s in stages if s.name in allow]
        for stage in stages:
            key = stage_key(study, stage, args.profile)
            if study == "mechanism":
                # The mechanism experiment is pre-declared with a stable run id;
                # a *new* run id must not inherit a previous run's finished
                # state, while the same run id resumes normally.
                key = f"{key}:run={rid}"
            if state.get(key, {}).get("status") == "finished" and not args.force:
                print(f"[skip] {key} (finished; use --force to re-run)")
                manifest["stages"].append({"study": study, **state[key], "skipped": True})
                continue
            cmd = [PYTHON, str(ROOT / stage.script), *stage.args]
            progress_file = run_dir / study / stage.name / "progress.json"
            try:
                # A repo-relative path is what every committed record uses, but
                # ``--out-root`` may legitimately point outside the checkout (a
                # scratch disk, a tmp dir for a write-free dry-run). Record the
                # absolute path there instead of crashing on relative_to.
                progress_rel = str(progress_file.relative_to(ROOT))
            except ValueError:
                progress_rel = str(progress_file)
            record = {
                "study": study,
                "stage": stage.name,
                "command": shlex.join(cmd[1:]),
                "cwd": str(ROOT),
                "profile": args.profile,
                "total_units": stage.total,
                "started_at": datetime.now().isoformat(),
                "progress_file": progress_rel,
            }
            print(f"\n>>> {key}\n    {shlex.join(cmd)}")
            if args.dry_run:
                record["status"] = "dry-run"
                manifest["stages"].append(record)
                continue
            started = time.time()
            rc = stream_command(
                cmd,
                stage=f"{study}:{stage.name}",
                progress_file=progress_file,
                total=stage.total,
                timeout_min=args.stage_timeout_minutes,
            )
            record.update(
                {
                    "finished_at": datetime.now().isoformat(),
                    "elapsed_seconds": round(time.time() - started, 1),
                    "exit_code": rc,
                    "status": "finished" if rc == 0 else ("timed_out" if rc == 124 else "failed"),
                }
            )
            manifest["stages"].append(record)
            state[key] = record
            save_state(state)
            if rc != 0:
                rc_total = rc
                break
        if rc_total != 0:
            break

    manifest["finished_at"] = datetime.now().isoformat()
    # Two real invocations execute nothing and must never read as evidence:
    # an all-skipped resume, and a ``--stages`` filter that matches no stage.
    # Before this rule both published ``ok: true`` with ``outputs: {}``, so an
    # ``ok``-only consumer could not tell them from a finished study. Keep the
    # dry-run shape distinct from a real no-op and keep ``ok`` false for both.
    executed = [
        stage
        for stage in manifest["stages"]
        if stage.get("skipped") is not True
        and stage.get("status") in {"finished", "failed", "timed_out"}
    ]
    zero_executed = not args.dry_run and not executed
    if args.dry_run:
        manifest["status"] = "dry_run"
    elif zero_executed:
        manifest["status"] = "no_op"
    else:
        manifest["status"] = "finished" if rc_total == 0 else "failed"
    manifest["executed_stages"] = len(executed)
    manifest["ok"] = (not args.dry_run) and not zero_executed and rc_total == 0
    if args.dry_run:
        manifest["not_evidence_reason"] = "dry-run: no stage was executed"
    elif zero_executed and manifest["stages"]:
        manifest["not_evidence_reason"] = (
            "no-op resume: every requested stage was already finished, so nothing "
            "was executed"
        )
    elif zero_executed:
        manifest["not_evidence_reason"] = (
            "empty stage filter: --stages matched no stage, so nothing was executed"
        )
    # A no-op produces no outputs; never attribute leftovers from a colliding
    # run directory to it.
    manifest["outputs"] = (
        {} if (args.dry_run or zero_executed) else hash_outputs([run_dir])
    )
    manifest_path = run_dir / "manifest.json"
    tmp_path = manifest_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    tmp_path.replace(manifest_path)
    print(f"\npipeline manifest: {manifest_path}")
    if zero_executed:
        print(
            "[no-op] no stage was executed; manifest is not evidence "
            "(status=no_op, ok=false)"
        )
    raise SystemExit(rc_total)


if __name__ == "__main__":
    main()
