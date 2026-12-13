"""JSS Example 1 -- corrected canonical Vangja session.

Corrected from the manuscript's API-overview block (paper/jss/paper.tex, block
ordinal 1; see ``BLOCKS.json``).  The three corrections, each recorded in
``API_CONFORMANCE.md``:

1. ``fit`` is seeded (``random_seed=SEED``): the project seed policy requires
   an explicit seed for every fit.
2. The public ``load_air_passengers`` loader fetches its CSV over the network;
   the corrected script reads the sha256-pinned offline copy of the same frame
   (``examples/jss/fixtures/``, see ``DATA.json``), so the run is offline.
3. ``predict(horizon=12, freq="MS")`` does not produce twelve future months:
   ``_make_future_df`` interprets ``freq`` as a pandas *Timedelta unit*, so
   ``"MS"`` means twelve milliseconds.  The corrected call asks for a daily
   grid long enough to cover the horizon and slices the out-of-sample rows.
4. ``plot(future)`` clips to the training date range by default
   (``clip_to_data=True``), so the as-printed call draws no forecast.  The
   corrected call passes ``clip_to_data=False`` and writes the figure to a
   temporary directory, never inside the repository.

Usage
-----
    uv run python examples/jss/01_canonical_session.py
    uv run python examples/jss/01_canonical_session.py --fast

``--fast`` skips the (optional) figure; the fit itself is already cheap on the
144 monthly observations.  The last stdout line is one JSON object.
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
# 366 daily steps cover twelve monthly points from the first of the month.
FORECAST_DAYS = 366


def run(fast: bool) -> dict:
    from _data import load_air_passengers

    from vangja import FourierSeasonality, LinearTrend

    data = load_air_passengers()
    train = data[:-12]
    test = data[-12:]

    model = LinearTrend() ** FourierSeasonality(period=365.25, series_order=10)
    model.fit(train, method="mapx", random_seed=SEED)

    future = model.predict(horizon=FORECAST_DAYS, freq="D")
    out_of_sample = future[future["ds"] > train["ds"].max()]
    monthly = out_of_sample[out_of_sample["ds"].dt.day == 1].head(12)

    if not fast:
        figures = Path(tempfile.mkdtemp(prefix="vangja_jss_01_"))
        model.plot(future, clip_to_data=False, file_path=figures / "01_canonical.png")

    forecast_columns = sorted(set(future.columns) - {"ds", "t"})
    return {
        "example": "01_canonical_session",
        "fast": fast,
        "seed": SEED,
        "n_obs": len(train),
        "n_groups": len(model.groups_),
        "horizon": 12,
        "horizon_unit": "months",
        "n_out_of_sample_rows": len(out_of_sample),
        "n_monthly_forecast_rows": len(monthly),
        "forecast_columns": forecast_columns,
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
