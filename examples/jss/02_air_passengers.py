"""JSS Example 1 (worked examples) -- corrected Air Passengers model.

Corrected from the manuscript's Example 1 block (paper/jss/paper.tex, block
ordinal 4; see ``BLOCKS.json``).  Corrections, each recorded in
``API_CONFORMANCE.md``:

1. ``FourierSeasonality(12, 5)`` is wrong for monthly data: the component's
   ``period`` is documented in **days**
   (``src/vangja/components/fourier_seasonality.py:33-40``), so ``12`` asks for
   a twelve-day cycle on observations that are one month apart.  The yearly
   cycle the example intends is ``365.25`` days, the same value the canonical
   session uses on this dataset.
2. The public loader fetches its CSV over the network; the corrected script
   reads the sha256-pinned offline copy of the same frame
   (``examples/jss/fixtures/``, see ``DATA.json``).
3. ``fit`` is seeded (``random_seed=SEED``).
4. ``predict(horizon=24, freq="MS")`` is replaced by a daily grid plus a
   slice of the out-of-sample first-of-month rows: ``freq`` is a pandas
   Timedelta unit, not a datetime frequency.

Usage
-----
    uv run python examples/jss/02_air_passengers.py
    uv run python examples/jss/02_air_passengers.py --fast

``--fast`` skips the optional figure.  The last stdout line is one JSON object.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

# A paper example must not leave a bytecode cache in the repository.
sys.dont_write_bytecode = True

SEED = 42
YEARLY_PERIOD_DAYS = 365.25
HORIZON_MONTHS = 24
FORECAST_DAYS = 731  # covers 24 monthly first-of-month points


def run(fast: bool) -> dict:
    from _data import load_air_passengers

    from vangja import FourierSeasonality, LinearTrend

    data = load_air_passengers()
    train = data[:-HORIZON_MONTHS]
    test = data[-HORIZON_MONTHS:]

    # period is in days; 365.25 is the yearly cycle, not 12.
    model = LinearTrend(n_changepoints=10) ** FourierSeasonality(
        period=YEARLY_PERIOD_DAYS, series_order=5
    )
    model.fit(train, method="mapx", random_seed=SEED)

    future = model.predict(horizon=FORECAST_DAYS, freq="D")
    out_of_sample = future[future["ds"] > train["ds"].max()]
    monthly = out_of_sample[out_of_sample["ds"].dt.day == 1].head(HORIZON_MONTHS)

    if not fast:
        figures = Path(tempfile.mkdtemp(prefix="vangja_jss_02_"))
        model.plot(future, clip_to_data=False, file_path=figures / "02_air_passengers.png")

    return {
        "example": "02_air_passengers",
        "fast": fast,
        "seed": SEED,
        "n_obs": len(train),
        "n_groups": len(model.groups_),
        "horizon": HORIZON_MONTHS,
        "horizon_unit": "months",
        "fourier_period_days": YEARLY_PERIOD_DAYS,
        "n_out_of_sample_rows": len(out_of_sample),
        "n_monthly_forecast_rows": len(monthly),
        "forecast_columns": sorted(set(future.columns) - {"ds", "t"}),
        "n_test_rows": len(test),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", action="store_true", help="skip the optional figure")
    args = parser.parse_args()
    print(json.dumps(run(args.fast), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
