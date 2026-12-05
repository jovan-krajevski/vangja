"""Prior selection for the long-context model (appendix activity).

See ``README.md`` for the procedure and the selection rule. The script is
checkpointed per (parameter, candidate, origin) and writes a live progress file
for the loop watchdog. It never reads a test horizon: the context model is
scored with PSIS-LOO on its own training window.

    uv run python fixed_case_studies/prior_selection/run.py --study stocks
    uv run python fixed_case_studies/prior_selection/run.py --study smart_home --smoke
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json

import pandas as pd

from fixed_case_studies import common
from fixed_case_studies.hyperparams.bayesian import (
    prior_predictive_sweep,
    recommend,
    run_loo_selection,
    verify_top_k,
)
from vangja import FourierSeasonality, LinearTrend
from vangja.datasets import load_kaggle_temperature, load_stock_data

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_prior_selection"

STOCKS_CACHE = Path(__file__).resolve().parents[1] / "stocks" / "data" / "tickers"
DEV_ORIGINS = ["2013-01-01", "2013-07-01", "2014-01-01"]
CONTEXT_WINDOW_DAYS = 1460
SMART_HOME_CUTOFFS = ["2016-04-01", "2016-07-01"]


def stock_model(slope_sd: float = 5.0, intercept_sd: float = 5.0, beta_sd: float = 5.0):
    trend = LinearTrend(
        n_changepoints=25,
        slope_sd=slope_sd,
        intercept_sd=intercept_sd,
        delta_side="right",
        pool_type="complete",
        delta_pool_type="complete",
        tune_method=None,
        delta_tune_method=None,
    )
    yearly = FourierSeasonality(
        period=365.25, series_order=6, beta_sd=beta_sd, pool_type="complete", tune_method=None
    )
    weekly = FourierSeasonality(
        period=7, series_order=3, beta_sd=beta_sd, pool_type="complete", tune_method=None
    )
    return trend ** (yearly + weekly)


def temperature_model(slope_sd: float = 5.0, intercept_sd: float = 5.0, beta_sd: float = 5.0):
    trend = LinearTrend(
        n_changepoints=25,
        slope_sd=slope_sd,
        intercept_sd=intercept_sd,
        delta_side="right",
        pool_type="complete",
        delta_pool_type="complete",
        tune_method=None,
        delta_tune_method=None,
    )
    yearly = FourierSeasonality(
        period=365.25, series_order=5, beta_sd=beta_sd, pool_type="complete", tune_method=None
    )
    return trend + yearly


def stock_frames() -> list[tuple[str, pd.DataFrame]]:
    frames = []
    for origin in DEV_ORIGINS:
        train, _test = load_stock_data(
            ["^GSPC"],
            split_date=origin,
            window_size=CONTEXT_WINDOW_DAYS,
            horizon_size=365,
            cache_path=STOCKS_CACHE,
            interpolate=False,
        )
        frames.append((origin, train))
    return frames


def temperature_frames() -> list[tuple[str, pd.DataFrame]]:
    frames = []
    for cutoff in SMART_HOME_CUTOFFS:
        end = pd.Timestamp(cutoff) - pd.Timedelta(days=1)
        train = load_kaggle_temperature(
            city="Boston", start_date="2013-01-01", end_date=end, freq="D"
        )
        frames.append((cutoff, train))
    return frames


PARAMS = {
    "slope_sd": [0.5, 1.0, 5.0],
    "intercept_sd": [0.5, 1.0, 5.0],
    "beta_sd": [0.5, 1.0, 5.0, 10.0],
}
SMOKE_PARAMS = {"slope_sd": [1.0, 5.0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", choices=["stocks", "smart_home"], required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=common.BASE_SEED)
    args = ap.parse_args()

    if args.smoke:
        os.environ["VANGJA_PROFILE"] = "smoke"
    out = common.results_dir(OUT)
    out.mkdir(parents=True, exist_ok=True)
    frames = stock_frames() if args.study == "stocks" else temperature_frames()
    factory = stock_model if args.study == "stocks" else temperature_model
    params = SMOKE_PARAMS if args.smoke else PARAMS
    total = sum(len(v) for v in params.values())
    common.progress_start(f"prior_selection:{args.study}", total)

    recommendation = {}
    for param, candidates in params.items():
        print(f"== {param}: {candidates}", flush=True)
        coverage = prior_predictive_sweep(factory, frames[0][1], param, candidates, seed=args.seed)
        coverage.to_csv(out / f"coverage_{param}.csv", index=False)
        print(coverage.to_string(index=False))

        table, _evidence = run_loo_selection(
            factory,
            frames,
            param,
            candidates,
            fit_kwargs={"method": "advi", "n": 3000, "samples": 1000, "progressbar": False},
            seed=args.seed,
            cache_dir=out / "cache",
            cache_tag=args.study,
        )
        table.to_csv(out / f"loo_{param}.csv", index=False)
        print(table[["name", "elpd", "dse", "wall_time_s"]].to_string(index=False))

        top_values = [candidates[0], candidates[-1]]
        try:
            nuts = verify_top_k(
                factory,
                frames,
                param,
                top_values,
                fit_kwargs={
                    "method": "nuts",
                    "samples": 300,
                    "tune": 300,
                    "chains": 2,
                    "cores": 2,
                    "nuts_sampler": "nutpie",
                    "target_accept": 0.9,
                    "progressbar": False,
                },
                seed=args.seed,
            )
            nuts.to_csv(out / f"nuts_{param}.csv", index=False)
        except Exception as err:
            print(f"  NUTS verification unavailable: {err}")
        common.progress_tick(param)

    (out / "recommendation.json").write_text(
        json.dumps(
            {
                "study": args.study,
                "seed": args.seed,
                "smoke": args.smoke,
                "note": "selection is taken from the NUTS table when present; see README.md",
                "files": sorted(p.name for p in out.glob("*.csv")),
            },
            indent=2,
        )
    )
    common.progress_finish()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
