"""JSS Example 3 -- corrected transfer-learning workflow.

Corrected from the manuscript's transfer-learning blocks (paper/jss/paper.tex,
block ordinals 3 and 6; see ``BLOCKS.json``).  As printed, both blocks fail:
a bare script that starts a multi-chain PyMC sampler without an
``if __name__ == "__main__"`` guard trips the multiprocessing bootstrapping
check (``RuntimeError: An attempt has been made to start a new process before
the current process has finished its bootstrapping phase``).  The corrected
script wraps the work in ``main()``.

Further corrections, each recorded in ``API_CONFORMANCE.md``:

1. The long-context fit passes ``random_seed`` and ``target_accept`` (the
   project reproducibility rule) and a supported sampler backend
   (``nuts_sampler="nutpie"``; ``blackjax`` is rejected by ``fit``).
2. The public loaders fetch their CSVs over the network; the corrected script
   reads sha256-pinned offline copies of the same frames
   (``examples/jss/fixtures/``, see ``DATA.json``).
3. The short-series fit uses the 91-day training slice of the worked example
   and reports a held-out horizon instead of fitting the whole short series.
4. ``the only additional argument is idata`` is not the whole transfer
   workflow: every component must also declare ``tune_method``.

``--fast`` replaces the long-context NUTS fit with mean-field ADVI (CPU-only)
and a smaller draw count.  ADVI gives a diagonal prior, so the fast path is a
runnable smoke test of the workflow, not evidence about covariance
preservation (see ``AGENTS.md``).

Usage
-----
    uv run python examples/jss/04_transfer_bike_sales.py
    uv run python examples/jss/04_transfer_bike_sales.py --fast

The last stdout line is one JSON object.
"""

from __future__ import annotations

import argparse
import json
import sys

# A paper example must not leave a bytecode cache in the repository.
sys.dont_write_bytecode = True

SEED = 42
TARGET_ACCEPT = 0.9
TRAIN_DAYS = 91


def build_model():
    from vangja import FourierSeasonality, LinearTrend

    return LinearTrend(tune_method="prior_from_idata") + FourierSeasonality(
        period=365.25, series_order=10, tune_method="prior_from_idata"
    )


def run(fast: bool) -> dict:
    from _data import load_citi_bike_sales, load_nyc_temperature

    context = load_nyc_temperature()
    base = build_model()
    if fast:
        base.fit(
            context,
            method="advi",
            n=2000,
            samples=200,
            random_seed=SEED,
        )
        backend = "advi"
    else:
        base.fit(
            context,
            method="nuts",
            nuts_sampler="nutpie",
            samples=1000,
            tune=1000,
            chains=4,
            cores=4,
            random_seed=SEED,
            target_accept=TARGET_ACCEPT,
        )
        backend = "nuts/nutpie"

    short = load_citi_bike_sales()
    train = short.iloc[:TRAIN_DAYS]
    test = short.iloc[TRAIN_DAYS:]

    target = build_model()
    target.fit(train, idata=base.trace, method="mapx", random_seed=SEED)

    future = target.predict(horizon=len(test))
    out_of_sample = future[future["ds"] > train["ds"].max()]

    return {
        "example": "04_transfer_bike_sales",
        "fast": fast,
        "seed": SEED,
        "target_accept": None if fast else TARGET_ACCEPT,
        "source_backend": backend,
        "source_trace_type": type(base.trace).__name__,
        "n_obs": len(train),
        "n_source_obs": len(context),
        "n_groups": len(target.groups_),
        "horizon": len(test),
        "horizon_unit": "days",
        "n_out_of_sample_rows": len(out_of_sample),
        "forecast_columns": sorted(set(future.columns) - {"ds", "t"}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", action="store_true", help="mean-field ADVI source fit instead of NUTS")
    args = parser.parse_args()
    print(json.dumps(run(args.fast), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
