"""Confirmation run for the stocks case study.

    python fixed_case_studies/stocks/03_run_confirmation.py --confirmation-approved

This is the **only** script that scores the frozen confirmation origins.
Guards, in order (protocol §2.2 / P0-9):

1. ``--confirmation-approved`` must be passed explicitly.  The conductor
   records this as the ``confirmation`` human gate; the flag is the
   machine-readable trace of that approval.
2. ``CONFIRMATION_ORIGINS.csv`` is re-hashed and must match its committed
   ``.sha256`` sidecar; a modified file aborts before any fit.
3. Every requested origin must appear in the frozen confirmation file; an
   unknown origin aborts rather than being scored.
4. A development summary must exist: the configuration was frozen on
   development evidence, so confirmation cannot run first.
5. Only ``config.SELECTED_CONFIG`` runs by default.  The origin universe is
   the frozen per-origin CSV from ``01_fetch_data.py`` (never a live scrape).

Every cell is checkpointed; re-running resumes after the last completed cell.
Results are labelled ``confirmation`` everywhere.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse

import pandas as pd

from fixed_case_studies import common
from fixed_case_studies.stocks import config as cfg
from fixed_case_studies.stocks.runner import RESULTS_ROOT, get_universe_for_origin, run_cell, seed_for

PROTOCOL_DIR = Path(__file__).resolve().parents[1] / "protocol"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--confirmation-approved", action="store_true")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--origins", nargs="*", default=None)
    ap.add_argument("--max-stocks", type=int, default=None)
    ap.add_argument("--horizon-days", type=int, default=None, help="fast-iteration override only")
    ap.add_argument("--source-method", choices=["advi", "nuts"], default="nuts")
    ap.add_argument("--seed", type=int, default=common.BASE_SEED)
    ap.add_argument(
        "--save-uncertainty",
        dest="save_uncertainty",
        action="store_true",
        default=True,
        help=(
            "write the PROTOCOL §11 uncertainty set for every confirmation "
            "cell (default)"
        ),
    )
    ap.add_argument(
        "--no-save-uncertainty",
        dest="save_uncertainty",
        action="store_false",
        help="skip the PROTOCOL §11 uncertainty set (fast-iteration override only)",
    )
    ap.add_argument("--progressbar", action="store_true")
    return ap.parse_args()


def resolve_configs(args: argparse.Namespace) -> list[str]:
    """Only the frozen SELECTED_CONFIG runs unless the caller names configs.

    Kept as a function so the WS-M-001 invariant (no re-selection on the
    confirmation data) is testable behaviourally, not by grepping prose.
    """
    return args.configs or [cfg.SELECTED_CONFIG]


def main() -> None:
    args = parse_args()
    if not args.confirmation_approved:
        raise SystemExit(
            "Refusing to score confirmation without --confirmation-approved. "
            "Record the human 'confirmation' gate first; see .pi/state/GATES.jsonl."
        )

    frozen = common.load_confirmation_origins(PROTOCOL_DIR)
    origins = args.origins or frozen["origin"].dt.strftime("%Y-%m-%d").tolist()
    unknown = set(origins) - set(frozen["origin"].dt.strftime("%Y-%m-%d"))
    if unknown:
        raise SystemExit(f"Origins not in the frozen confirmation file: {sorted(unknown)}")

    development_summary = RESULTS_ROOT / "development" / "summary_by_config.csv"
    if not development_summary.exists():
        raise SystemExit(
            f"Missing development summary {development_summary}. The configuration "
            "must be frozen on development evidence before confirmation is scored."
        )

    configs = resolve_configs(args)
    out_dir = RESULTS_ROOT / "confirmation"
    if args.save_uncertainty:
        # Fail before the first expensive source+target fit, not after it.
        engine = common.require_netcdf_engine()
        print(f"[confirmation] §11 source-posterior engine: {engine}", flush=True)
    frames = []
    for oi, origin in enumerate(origins):
        try:
            universe = get_universe_for_origin(origin, require_frozen=True)
        except FileNotFoundError as err:
            # A missing universe is an availability outcome, not a silent skip.
            common.save_json(
                out_dir / "availability_gaps.json",
                {**(common.load_json(out_dir / "availability_gaps.json") if (out_dir / "availability_gaps.json").exists() else {}), origin: str(err)},
            )
            print(f"[confirmation] {origin}: SKIPPED — {err}", flush=True)
            continue
        for ci, name in enumerate(configs):
            cell_cfg = cfg.CONFIGS[name]
            seed = seed_for(oi, ci, base=args.seed)
            print(f"[confirmation] {origin} :: {name} :: seed {seed}", flush=True)
            frames.append(
                run_cell(
                    cell_cfg,
                    origin,
                    "confirmation",
                    universe,
                    seed=seed,
                    source_method=args.source_method,
                    out_dir=out_dir,
                    max_stocks=args.max_stocks,
                    progressbar=args.progressbar,
                    horizon_days=args.horizon_days,
                    save_uncertainty=args.save_uncertainty,
                )
            )
            if not args.save_uncertainty:
                common.record_uncertainty_gap(
                    out_dir,
                    tag=common.uncertainty_tag(
                        config=name, origin=origin, seed=seed
                    ),
                    reason=(
                        "--no-save-uncertainty: the operator disabled the "
                        "PROTOCOL §11 set for this cell"
                    ),
                )

    if frames:
        units = pd.concat(frames, ignore_index=True)
        summary = (
            units.groupby("config")["rel_mae"]
            .agg(["median", "mean", "count"])
            .sort_values("median")
        )
        summary.to_csv(out_dir / "summary_by_config.csv")
        print("\n[confirmation] median Relative MAE (scored once, frozen config)")
        print(summary.round(3).to_string())
    print("Confirmation run finished. Results in", out_dir)


if __name__ == "__main__":
    main()
