"""CPU vs GPU benchmark for the fits the study actually performs.

The study runs three inference methods: MAP (``mapx``), ADVI, and NUTS
(``nutpie`` on CPU; ``numpyro`` if a GPU backend is wanted).  This script
measures each on a representative model size so the machine choice is an
observed fact rather than a guess:

* ``--case source``: the S&P 500 context model (~1,100 daily observations,
  25 changepoints, yearly + weekly Fourier seasonality).
* ``--case target``: a 30-stock, 91-day target model (partial pooling).

Run it before a long experiment; the numbers in
``fixed_case_studies/DEVICE_BENCHMARK.md`` were produced with the commands
recorded there.  Results are printed as one JSON line and can be appended to
a file with ``--json-out``.

Examples
--------
    # CPU
    JAX_PLATFORMS=cpu uv run python fixed_case_studies/device_benchmark.py \
        --case source --method mapx --device cpu --repeats 2

    # GPU (needs `uv sync --extra gpu` and the CUDA plugin)
    JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
        uv run python fixed_case_studies/device_benchmark.py \
        --case source --method mapx --device gpu --repeats 2

Notes
-----
* ``JAX_PLATFORMS`` takes ``cpu`` or ``cuda`` (``gpu`` is not a JAX platform
  name).
* JAX pre-allocates 75 % of the GPU by default; on a 4 GB card that alone can
  make a fit fail.  Always set ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` for GPU
  runs.
* ADVI is not benchmarked on GPU: PyTensor's JAX linker cannot compile the
  symbolic ``size`` of ADVI's random variables, so the method is CPU-only.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd


def make_data(n_days: int, n_series: int, seed: int = 7) -> pd.DataFrame:
    """Synthetic daily series with trend, yearly and weekly seasonality."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2013-01-01", periods=n_days, freq="D")
    rows = []
    t = np.arange(n_days)
    for s in range(n_series):
        trend = 0.0004 * t + 0.15 * np.sin(2 * np.pi * t / 365.25 + s) * 0.1
        yearly = 0.3 * np.sin(2 * np.pi * t / 365.25 + 0.4 * s)
        weekly = 0.08 * np.sin(2 * np.pi * t / 7 + 0.2 * s)
        noise = rng.normal(0, 0.03, n_days)
        rows.append(pd.DataFrame({"ds": dates, "y": trend + yearly + weekly + noise, "series": f"s{s}"}))
    return pd.concat(rows, ignore_index=True)


def build_source():
    """The S&P 500 context model from ``fixed_case_studies/stocks/runner.py``."""
    from vangja import FourierSeasonality, LinearTrend

    trend = LinearTrend(
        n_changepoints=25,
        slope_sd=5.0,
        intercept_sd=5.0,
        delta_side="right",
        pool_type="complete",
        delta_pool_type="complete",
        tune_method=None,
        delta_tune_method=None,
    )
    yearly = FourierSeasonality(
        period=365.25, series_order=6, beta_sd=5.0, pool_type="complete", tune_method=None
    )
    weekly = FourierSeasonality(
        period=7, series_order=3, beta_sd=5.0, pool_type="complete", tune_method=None
    )
    return trend ** (yearly + weekly)


def build_target():
    """A 30-group target model with partial pooling (the study's main arm)."""
    from vangja import FourierSeasonality, LinearTrend

    trend = LinearTrend(
        n_changepoints=25,
        slope_sd=5.0,
        intercept_sd=5.0,
        delta_side="right",
        pool_type="partial",
        delta_pool_type="complete",
        tune_method=None,
        delta_tune_method=None,
        shrinkage_strength=100,
    )
    yearly = FourierSeasonality(
        period=365.25,
        series_order=6,
        beta_sd=5.0,
        pool_type="partial",
        tune_method=None,
        shrinkage_strength=100,
    )
    weekly = FourierSeasonality(
        period=7, series_order=3, beta_sd=5.0, pool_type="individual", tune_method=None
    )
    return trend ** (yearly + weekly)


SAMPLERS = {
    "nuts_pymc": "pymc",
    "nuts_nutpie": "nutpie",
    "nuts_numpyro": "numpyro",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["source", "target"], default="source")
    ap.add_argument(
        "--method",
        choices=["mapx", "advi", "nuts_pymc", "nuts_nutpie", "nuts_numpyro"],
        default="mapx",
    )
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--n", type=int, default=2000, help="ADVI iterations")
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--tune", type=int, default=300)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    if args.device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    else:
        os.environ.setdefault("JAX_PLATFORMS", "cuda")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import jax

    if args.case == "source":
        df = make_data(1100, 1)
    else:
        df = make_data(91, 30)

    fit_kwargs: dict = {
        "scaler": "maxabs",
        "sigma_pool_type": "individual",
        "progressbar": False,
        "random_seed": 11,
    }
    if args.method == "mapx":
        fit_kwargs.update(method="mapx", maxiter=20000)
    elif args.method == "advi":
        fit_kwargs.update(method="advi", n=args.n, samples=1000)
    else:
        fit_kwargs.update(
            method="nuts",
            samples=args.samples,
            tune=args.tune,
            chains=args.chains,
            cores=args.chains,
            nuts_sampler=SAMPLERS[args.method],
            target_accept=0.9,
        )

    seconds: list[float] = []
    model = None
    for _ in range(args.repeats):
        model = build_source() if args.case == "source" else build_target()
        started = time.perf_counter()
        model.fit(df, **fit_kwargs)
        seconds.append(time.perf_counter() - started)

    record = {
        "case": args.case,
        "method": args.method,
        "device": args.device,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(d) for d in jax.devices()],
        "seconds": seconds,
        "best_seconds": min(seconds),
        "jax_version": jax.__version__,
    }
    line = json.dumps(record)
    print(line)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


if __name__ == "__main__":
    main()
