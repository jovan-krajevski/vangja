"""Development run for the stocks case study (retrospective origins).

    python fixed_case_studies/stocks/02_run_development.py

Runs the frozen configuration matrix on the **24 retrospective development
origins** (2013-01 .. 2014-12).  These origins were already evaluated in the
original study, so every output is labelled ``development`` and no number
computed here is presented as confirmation (protocol §1-§3).

No selection happens in this script: the selected configuration is frozen in
``config.SELECTED_CONFIG`` on the strength of the development evidence, and
the confirmation run (``03_run_confirmation.py``) may only run that frozen
choice.

Every cell is checkpointed by :func:`runner.run_cell` (manifest + units CSV),
so re-running the same command resumes after the last completed cell.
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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--origins", nargs="*", default=None)
    ap.add_argument("--max-stocks", type=int, default=None)
    ap.add_argument("--horizon-days", type=int, default=None, help="fast-iteration override only")
    ap.add_argument("--source-method", choices=["advi", "nuts"], default="advi")
    ap.add_argument("--seed", type=int, default=common.BASE_SEED)
    ap.add_argument("--progressbar", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    configs = args.configs or cfg.MAIN_MATRIX
    origins = args.origins or cfg.DEV_ORIGINS
    out_dir = RESULTS_ROOT / "development"

    frames = []
    for oi, origin in enumerate(origins):
        universe = get_universe_for_origin(origin)
        for ci, name in enumerate(configs):
            cell_cfg = cfg.CONFIGS[name]
            seed = seed_for(oi, ci, base=args.seed)
            print(f"[development] {origin} :: {name} :: seed {seed}", flush=True)
            unit_df = run_cell(
                cell_cfg,
                origin,
                "development",
                universe,
                seed=seed,
                source_method=args.source_method,
                out_dir=out_dir,
                max_stocks=args.max_stocks,
                progressbar=args.progressbar,
                horizon_days=args.horizon_days,
            )
            frames.append(unit_df)

    if frames:
        units = pd.concat(frames, ignore_index=True)
        summary = (
            units.groupby("config")["rel_mae"]
            .agg(["median", "mean", "count"])
            .sort_values("median")
        )
        summary.to_csv(out_dir / "summary_by_config.csv")
        print("\n[development] median Relative MAE (retrospective, not confirmation)")
        print(summary.round(3).to_string())
    print("Development run finished. Results in", out_dir)


if __name__ == "__main__":
    main()
