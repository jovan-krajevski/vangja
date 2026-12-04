"""Classical baselines for the stocks case study.

    python fixed_case_studies/stocks/04_run_baselines.py

Runs the frozen model-free / classical baselines on the **identical frozen
splits** used by the vangja arms: trading-day data only (no interpolation),
the same per-origin universe, the same training-window-only rescaling, and
the same ``maxabs_complete`` scaled space.  The context series is never
included (protocol P0-12).

Baselines: persistence (the Relative-MAE denominator), drift, seasonal naive
(5 trading days), seasonal-naive mean, rolling means, global mean, ARIMA,
and Holt-Winters.  A baseline that fails for one series falls back to
persistence and is counted as a fallback (never silently dropped).

Requires ``statsmodels`` (``uv sync --extra reproducibility``).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse

import pandas as pd

from fixed_case_studies import baselines, common
from fixed_case_studies.stocks import config as cfg
from fixed_case_studies.stocks.runner import (
    RESULTS_ROOT,
    get_universe_for_origin,
    load_origin_data,
    rescale_dataset,
)

PERIOD = 5  # trading days in a week


def baseline_specs() -> list[tuple[str, str, object]]:
    f = baselines
    p = PERIOD
    return [
        ("persistence", "Persistence (random walk)", f.persistence),
        ("drift", "Drift", f.drift),
        ("snaive_5", "Seasonal naive (5d)", lambda y, h: f.seasonal_naive(y, h, p)),
        ("snaive_mean_5", "Seasonal naive mean (5d)", lambda y, h: f.seasonal_naive_mean(y, h, p)),
        ("rolling_5", "Rolling mean (5d)", lambda y, h: f.rolling_mean(y, h, p)),
        ("rolling_20", "Rolling mean (20d)", lambda y, h: f.rolling_mean(y, h, 20)),
        ("global_mean", "Global mean", f.global_mean),
        ("arima_111", "ARIMA(1,1,1)", lambda y, h: f.fit_arima(y, h, order=(1, 1, 1))),
        ("arima_best", "ARIMA (AIC)", lambda y, h: f.fit_arima_best(y, h, seasonal_period=p)),
        ("hw_aa_5", "Holt-Winters (A,A,5d)", lambda y, h: f.fit_holt_winters(y, h, p)),
        ("hw_da_5", "Holt-Winters damped (A,A,5d)", lambda y, h: f.fit_holt_winters(y, h, p, damped_trend=True)),
    ]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["development", "confirmation"], default="development")
    ap.add_argument("--confirmation-approved", action="store_true")
    ap.add_argument("--origins", nargs="*", default=None)
    ap.add_argument("--max-stocks", type=int, default=None)
    ap.add_argument("--horizon-days", type=int, default=None)
    ap.add_argument("--seed", type=int, default=common.BASE_SEED)
    ap.add_argument("--force", action="store_true", help="ignore cached baseline bundles")
    return ap.parse_args()


def _require_statsmodels() -> None:
    try:
        import statsmodels  # noqa: F401
    except ImportError as err:  # pragma: no cover - environment error
        raise SystemExit(
            "statsmodels is required for the classical baselines; run "
            "`uv sync --extra reproducibility` and retry."
        ) from err


def main() -> None:
    _require_statsmodels()
    args = parse_args()
    _require_statsmodels()
    if args.stage == "confirmation" and not args.confirmation_approved:
        raise SystemExit("Refusing confirmation baselines without --confirmation-approved (protocol §2.2).")

    if args.origins:
        origins = args.origins
    elif args.stage == "confirmation":
        frozen = common.load_confirmation_origins(Path(__file__).resolve().parents[1] / "protocol")
        origins = frozen["origin"].dt.strftime("%Y-%m-%d").tolist()
    else:
        origins = cfg.DEV_ORIGINS

    specs = baseline_specs()
    out_dir = RESULTS_ROOT / f"baselines_{args.stage}"
    frames = []
    for origin in origins:
        universe = get_universe_for_origin(origin, require_frozen=args.stage == "confirmation")
        smp_train, _smp_test, stocks_train, stocks_test, availability = load_origin_data(
            origin,
            universe,
            max_stocks=args.max_stocks,
            horizon_days=args.horizon_days,
        )
        stocks_train, stocks_test = rescale_dataset(smp_train, stocks_train, stocks_test)
        print(f"[baselines:{args.stage}] {origin} ({len(stocks_train['series'].unique())} series)", flush=True)
        frames.append(
            baselines.run_baselines_origin(
                stocks_train,
                stocks_test,
                specs,
                origin=origin,
                stage=args.stage,
                scale_mode="maxabs_complete",
                study="stocks",
                out_dir=out_dir,
                seed=args.seed,
                exclude_series=set(),
                force=args.force,
            )
        )
        common.save_json(out_dir / "availability" / f"{origin}.json", availability)

    if frames:
        units = pd.concat(frames, ignore_index=True)
        summary = (
            units.groupby("config")["rel_mae"]
            .agg(["median", "mean", "count"])
            .sort_values("median")
        )
        summary.to_csv(out_dir / "summary_by_baseline.csv")
        print("\n[baselines] median Relative MAE (trading days, maxabs_complete)")
        print(summary.round(3).to_string())
    print("Baseline run finished. Results in", out_dir)


if __name__ == "__main__":
    main()
