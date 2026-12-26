"""Command-line entry points behind the pi ``/loop/dataset/...`` menu commands.

The pi extension calls this module for every explicit human command.  It also
works directly for debugging, e.g.::

    uv run python -m next_loop.cli list
    uv run python -m next_loop.cli explain A2_opsd
    uv run python -m next_loop.cli train_eval A2_opsd
    uv run python -m next_loop.cli approve_design A2_opsd --note "..."
    uv run python -m next_loop.cli run A2_opsd
    uv run python -m next_loop.cli methodology A2_opsd
    uv run python -m next_loop.cli paper A2_opsd
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .bayesian_workflow import regenerate_workflow_plots, run_bayesian_workflow
from .common import resolve_root, utc_now
from .explain import render_explain
from .listing import render_list
from .methodology import run_methodology
from .paper_checks import list_checks, run_paper_checks
from .paper_update import run_paper
from .registry import get_dataset
from .run_experiment import run_experiment
from .runtime import MemoryRestartRequired
from .train_eval import run_train_eval
from .workflow_state import (
    approval_status,
    approve_design,
    revoke_design,
    state_with_approval,
)


def _print_approval(root: Path, dataset: str) -> None:
    spec = get_dataset(dataset)
    approved, reason, payload = approval_status(root, spec)
    print(f"design approval for {spec.dataset_id} ({spec.slug}): {'APPROVED' if approved else 'PENDING'}")
    print(f"reason: {reason}")
    if isinstance(payload, dict) and payload.get("approved"):
        print(f"approved_at: {payload.get('approved_at')} by {payload.get('approved_by')}")
        print(f"note: {payload.get('note', '')}")
        for rel, sha in sorted((payload.get("design_hashes") or {}).items()):
            print(f"  {rel}: {sha}")
    else:
        print("Run the human-only `/loop/dataset/{}/approve_design` command after reviewing the design files.".format(spec.dataset_id))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Human-driven Vangja next_loop commands")
    parser.add_argument("--root", default=None, help="repository root (defaults to this checkout)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list datasets and current metrics for both horizons")

    p_explain = sub.add_parser("explain", help="plain-language dataset/model/scaling/pooling explanation")
    p_explain.add_argument("dataset")

    p_train = sub.add_parser("train_eval", help="training-only plots and diagnostics (never loads test truth)")
    p_train.add_argument("dataset")
    p_train.add_argument("--origin", default=None)
    p_train.add_argument("--units", nargs="*", default=None)
    p_train.add_argument("--seed", type=int, default=42)

    p_bayes = sub.add_parser("bayesian_workflow", help="persisted Bayesian workflow evidence for appendixes")
    p_bayes.add_argument("dataset")
    p_bayes.add_argument("--origin", default=None)
    p_bayes.add_argument("--units", nargs="*", default=None)
    p_bayes.add_argument("--seed", type=int, default=42)
    p_bayes.add_argument("--prior-predictive-samples", type=int, default=1000)
    p_bayes.add_argument("--holdout-days", type=int, default=91)

    p_replot = sub.add_parser("replot_workflow", help="regenerate workflow plots from saved data without refitting")
    p_replot.add_argument("dataset")

    p_approve = sub.add_parser("approve_design", help="human-only: approve the current dataset design hashes")
    p_approve.add_argument("dataset")
    p_approve.add_argument("--note", default=None)
    p_approve.add_argument("--by", default="human")

    p_status = sub.add_parser("approval_status", help="show dataset visual design approval state")
    p_status.add_argument("dataset")

    p_revoke = sub.add_parser("revoke_design", help="human-only: remove a dataset design approval")
    p_revoke.add_argument("dataset")

    p_run = sub.add_parser("run", help="full approved multi-origin experiment with all arms and baselines")
    p_run.add_argument("dataset")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--no-resume", action="store_true")

    p_meth = sub.add_parser("methodology", help="non-pause methodology analysis over saved artifacts (no refits)")
    p_meth.add_argument("dataset")
    p_meth.add_argument("--n-bootstrap", type=int, default=2000)

    p_paper = sub.add_parser("paper", help="update manuscripts/appendix/claims/AI-use statement for dataset")
    p_paper.add_argument("dataset")
    p_paper.add_argument("--no-rebuild", action="store_true")

    p_pchecks = sub.add_parser("paper_checks", help="LLM checks + improvements for the whole paper (/loop/paper)")
    p_pchecks.add_argument("--only", default=None, help="comma-separated check keys (default: all)")
    p_pchecks.add_argument("--check-only", action="store_true", help="run check LLM calls only; do not edit paper")
    p_pchecks.add_argument("--no-verify", action="store_true", help="skip post-improvement paper verification")
    p_pchecks.add_argument("--no-compile", action="store_true", help="skip LaTeX compilation in verification")
    p_pchecks.add_argument("--list-checks", action="store_true", help="list registered checks and exit")
    p_pchecks.add_argument("--provider", default=None, help="LLM provider override for pi -p")
    p_pchecks.add_argument("--model", default=None, help="LLM model override for pi -p")
    p_pchecks.add_argument("--visual-workers", type=int, default=6, help="parallel page subagents for the visual check (default: 6)")

    p_state = sub.add_parser("state", help="show workflow state for a dataset")
    p_state.add_argument("dataset")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    invocation = list(argv) if argv is not None else list(sys.argv[1:])
    root = resolve_root(args.root)
    try:
        if args.command == "list":
            print(render_list(root), end="")
            return 0
        if args.command == "explain":
            spec = get_dataset(args.dataset)
            print(render_explain(root, spec), end="")
            return 0
        if args.command == "approval_status":
            _print_approval(root, args.dataset)
            return 0
        if args.command == "state":
            spec = get_dataset(args.dataset)
            print(json.dumps(state_with_approval(root, spec), indent=2))
            return 0
        if args.command == "approve_design":
            spec = get_dataset(args.dataset)
            note = args.note or f"Human approved current design via /loop/dataset/{spec.dataset_id}/approve_design at {utc_now()}"
            payload = approve_design(root, spec, note=note, approved_by=args.by)
            print(f"approved design for {spec.dataset_id} ({spec.slug}) at {payload['approved_at']}")
            print(f"note: {payload['note']}")
            for rel, sha in sorted(payload["design_hashes"].items()):
                print(f"  {rel}: {sha}")
            return 0
        if args.command == "revoke_design":
            spec = get_dataset(args.dataset)
            removed = revoke_design(root, spec)
            print("design approval revoked" if removed else "no design approval to revoke")
            return 0
        if args.command == "train_eval":
            message, _ = run_train_eval(
                root,
                args.dataset,
                origin=args.origin,
                units=args.units,
                seed=args.seed,
            )
            print(message, end="")
            return 0
        if args.command == "bayesian_workflow":
            message, _ = run_bayesian_workflow(
                root,
                args.dataset,
                origin=args.origin,
                units=args.units,
                seed=args.seed,
                prior_predictive_samples=args.prior_predictive_samples,
                holdout_days=args.holdout_days,
            )
            print(message, end="")
            return 0
        if args.command == "replot_workflow":
            plots = regenerate_workflow_plots(root, args.dataset)
            print(f"regenerated {len(plots)} workflow plot(s) from saved data without refitting:")
            for rel in plots:
                print(f"  - {rel}")
            return 0
        if args.command == "run":
            message, _ = run_experiment(
                root,
                args.dataset,
                seed=args.seed,
                resume=not args.no_resume,
            )
            print(message, end="")
            return 0
        if args.command == "methodology":
            message, _ = run_methodology(
                root,
                args.dataset,
                n_bootstrap=args.n_bootstrap,
            )
            print(message, end="")
            return 0
        if args.command == "paper":
            message, _ = run_paper(root, args.dataset, rebuild=not args.no_rebuild)
            print(message, end="")
            return 0
        if args.command == "paper_checks":
            if args.list_checks:
                for item in list_checks():
                    print(f"{item['key']}: {item['title']} — {item['description']}")
                return 0
            keys = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
            message, _ = run_paper_checks(
                root,
                checks=keys,
                check_only=args.check_only,
                compile_paper=not args.no_compile,
                provider=args.provider,
                model=args.model,
                visual_workers=args.visual_workers,
                verify_fn=(lambda r: {}) if args.no_verify else None,
            )
            print(message, end="")
            return 0
    except MemoryRestartRequired as exc:
        count = int(os.environ.get("NEXT_LOOP_RESTART_COUNT", "0")) + 1
        if count > 200:
            print(
                f"error: MemoryRestartRequired: {exc} (restart cap exceeded)",
                file=sys.stderr,
            )
            return 2
        os.environ["NEXT_LOOP_RESTART_COUNT"] = str(count)
        print(f"[loop] memory restart {count}: {exc}", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(
            sys.executable,
            [sys.executable, "-m", "next_loop.cli", *invocation],
        )
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
