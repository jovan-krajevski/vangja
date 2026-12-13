"""JSS Example 2 -- corrected multi-store pooling model.

Corrected from the manuscript's Example 2 block (paper/jss/paper.tex, block
ordinal 5; see ``BLOCKS.json``).  Corrections, each recorded in
``API_CONFORMANCE.md``:

1. ``generate_multi_store_data()`` returns ``(DataFrame, list[dict])``
   (``src/vangja/datasets/synthetic.py:34-39``); the as-printed block assigns
   the tuple to ``data`` and fails with
   ``AttributeError: 'tuple' object has no attribute 'reset_index'``.  The
   corrected script unpacks the tuple.
2. ``fit`` is seeded (``random_seed=SEED``).
3. ``predict(horizon=90)`` returns the dense daily grid from the first
   training date to 90 days past the last one; the script slices the
   out-of-sample rows before summarising them.

``--fast`` fits two of the five stores over a shorter history so the smoke
path stays well under the suite budget; the default path fits all five stores
exactly as the manuscript describes.

Usage
-----
    uv run python examples/jss/03_multi_store.py
    uv run python examples/jss/03_multi_store.py --fast

The last stdout line is one JSON object.
"""

from __future__ import annotations

import argparse
import json
import sys

# A paper example must not leave a bytecode cache in the repository.
sys.dont_write_bytecode = True

SEED = 42
FORECAST_DAYS = 90
FAST_STORES = ("store_north", "store_south")
FAST_START = "2018-01-01"


def run(fast: bool) -> dict:
    from vangja import FourierSeasonality, LinearTrend
    from vangja.datasets import generate_multi_store_data

    data, store_params = generate_multi_store_data(seed=SEED)
    if fast:
        data = data[
            data["series"].isin(FAST_STORES) & (data["ds"] >= FAST_START)
        ].reset_index(drop=True)

    model = (
        LinearTrend(pool_type="partial", shrinkage_strength=10)
        ** FourierSeasonality(
            period=365.25,
            series_order=10,
            pool_type="partial",
            shrinkage_strength=10,
        )
        + FourierSeasonality(period=7, series_order=3, pool_type="complete")
    )
    model.fit(data, method="mapx", random_seed=SEED)

    future = model.predict(horizon=FORECAST_DAYS)
    out_of_sample = future[future["ds"] > data["ds"].max()]

    return {
        "example": "03_multi_store",
        "fast": fast,
        "seed": SEED,
        "n_obs": len(data),
        "n_groups": len(model.groups_),
        "horizon": FORECAST_DAYS,
        "horizon_unit": "days",
        "n_stores_generated": len(store_params),
        "n_out_of_sample_rows": len(out_of_sample),
        "forecast_columns": sorted(set(future.columns) - {"ds", "t"}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", action="store_true", help="fit two stores over 2018-2019 only")
    args = parser.parse_args()
    print(json.dumps(run(args.fast), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
