"""Canonical challenge datasets and frozen fixture manifests.

Fixtures are materialised once under ``loop/dev/challenge/fixtures/<ID>/`` and
verified by SHA-256 before any model run.  Synthetic datasets use the legacy
notebook-era generators (copied verbatim into this module) so that notebook
reference metrics remain meaningful despite the current generator drift.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .artifacts import now_iso, read_json, sha256_file, write_json
from .paths import CACHE, FIXTURES, ensure_directories, relative_to_root

STOCKS_CHALLENGE_TICKERS = [
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "META",
    "BRK-B",
    "JPM",
    "XOM",
]
STOCK_CONTEXT = "^GSPC"
STOCK_NEGATIVE_CONTEXT = "GC=F"
SPLIT_DATE = "2013-01-01"
CONTEXT_WINDOW = 1460
STOCK_HORIZON = 365
STOCK_TARGET_WINDOW = 91

DATASET_IDS = [
    "D-AIR",
    "D-PEYTON",
    "D-MULTISTORE",
    "D-TIMESEERS",
    "D-RADTKE",
    "D-SMARTHOME",
    "D-STOCKS",
]

DATASET_METADATA: dict[str, dict[str, Any]] = {
    "D-AIR": {
        "title": "Air Passengers monthly totals",
        "recipe": "vangja.datasets.load_air_passengers() frozen snapshot",
        "columns": ["ds", "y"],
        "split": "train first 132 rows, test last 12 rows (1960)",
        "used_by": ["M1-AIR-ADD", "M1-AIR-MULT", "M1-AIR-INFER"],
    },
    "D-PEYTON": {
        "title": "Peyton Manning daily Wikipedia page views",
        "recipe": "vangja.datasets.load_peyton_manning() frozen snapshot",
        "columns": ["ds", "y"],
        "split": "train [:-365] (2540), test last 365 days",
        "used_by": ["M1-PEYTON", "M1-CAVEAT"],
    },
    "D-MULTISTORE": {
        "title": "Five-store synthetic series (legacy generator)",
        "recipe": (
            "legacy notebook-era generate_multi_store_data(seed=42) copied into "
            "looplib.fixtures; current generator tested separately"
        ),
        "columns": ["ds", "y", "series"],
        "split": "per series train [:-365] (1461), test last 365 days",
        "used_by": ["M1-MULTI-SEQ", "M1-MULTI-SIM"],
    },
    "D-TIMESEERS": {
        "title": "Six hierarchical products with legacy random gaps",
        "recipe": (
            "legacy generate_hierarchical_products(seed=42, include_all_year=True) "
            "+ legacy remove_random_gaps recipe: np.random.seed(42), n_gaps=4, "
            "gap_fraction=0.2, except all_year"
        ),
        "columns": ["ds", "y", "series"],
        "split": (
            "in-sample/gap evaluation uses full fixture; transfer split origin "
            "2019-01-01, context all_year rows < origin, target train rows from "
            "gapped fixture < origin, test clean rows >= origin"
        ),
        "used_by": [
            "M2-INDIVIDUAL",
            "M2-PARTIAL",
            "M2-UNIFORM",
            "M2-NORMAL",
            "M2-BETA",
            "M2-TREND",
            "M3-SYNTHETIC",
            "M4-SYNTHETIC",
        ],
    },
    "D-RADTKE": {
        "title": "NYC temperature + Citi Bike station 360 sales",
        "recipe": (
            "load_nyc_temperature() clipped to load_citi_bike_sales() range + "
            "load_citi_bike_sales(); temperature remains Kelvin (loader contract)"
        ),
        "columns": ["ds", "y", "series"],
        "split": (
            "sales train ds < 2013-10-15 (106), test ds >= 2013-10-15 (716); "
            "temperature full 822-day notebook-parity context (strict-cutoff variant "
            "recorded separately)"
        ),
        "used_by": [
            "M2-RADTKE-HIER",
            "M3-RADTKE",
            "M4-RADTKE",
        ],
    },
    "D-SMARTHOME": {
        "title": "Boston temperature and smart-home appliance readings",
        "recipe": (
            "load_kaggle_temperature(city='Boston', start_date='2014-01-01', "
            "end_date='2016-03-31', freq='D') plus test temperature 2016-04-01..2016-12-16; "
            "load_smart_home_readings(column=['Furnace 1 [kW]','Furnace 2 [kW]',"
            "'Fridge [kW]','Wine cellar [kW]'], freq='D')"
        ),
        "columns": ["ds", "y", "series"],
        "split": (
            "appliance train ds < 2016-04-01 (91 days/series), test ds >= 2016-04-01 "
            "(260 days/series); Boston temp train ends 2016-03-31"
        ),
        "used_by": [
            "M3-SMARTHOME",
            "M4-SMARTHOME",
        ],
    },
    "D-STOCKS": {
        "title": "S&P 500 context and challenge stock subset",
        "recipe": (
            "get_sp500_tickers_for_range('2012-09-01','2015-01-01', cache_path=...) "
            "availability record; load_stock_data with split_date='2013-01-01', "
            "context ^GSPC window=1460 horizon=365, targets window=91 horizon=365, "
            "interpolate=False; model subset STOCKS_CHALLENGE_TICKERS filtered by "
            "availability/min 50 train observations; optional negative control GC=F"
        ),
        "columns": ["ds", "y", "series"],
        "split": "train <= 2013-01-01, test next 365 calendar days; trading-day default",
        "used_by": [
            "M3-STOCKS",
            "M4-STOCKS",
        ],
    },
}


class FixtureUnavailable(RuntimeError):
    """Raised when a fixture cannot be materialised from its loader."""


# ---------------------------------------------------------------------------
# Legacy notebook-era generators (from commit f869796 / pre-DATA-1 behaviour)
# ---------------------------------------------------------------------------


def _legacy_fourier_series(
    t: np.ndarray, period: float, n_components: int
) -> np.ndarray:
    x = 2 * np.pi * (np.arange(n_components) + 1) * t[:, None] / period
    return np.concatenate((np.cos(x), np.sin(x)), axis=1)


def legacy_generate_multi_store_data(
    start_date: str = "2015-01-01",
    end_date: str = "2019-12-31",
    freq: str = "D",
    seed: int | None = 42,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    if seed is not None:
        np.random.seed(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq=freq)
    store_params = [
        {
            "name": "store_north",
            "trend_slope": 20,
            "trend_intercept": 100,
            "yearly_amplitude": 30,
            "weekly_amplitude": 5,
            "noise_std": 8,
        },
        {
            "name": "store_south",
            "trend_slope": 15,
            "trend_intercept": 80,
            "yearly_amplitude": 25,
            "weekly_amplitude": 8,
            "noise_std": 6,
        },
        {
            "name": "store_east",
            "trend_slope": 25,
            "trend_intercept": 120,
            "yearly_amplitude": 40,
            "weekly_amplitude": 6,
            "noise_std": 10,
        },
        {
            "name": "store_west",
            "trend_slope": 10,
            "trend_intercept": 90,
            "yearly_amplitude": 20,
            "weekly_amplitude": 4,
            "noise_std": 5,
        },
        {
            "name": "store_central",
            "trend_slope": 30,
            "trend_intercept": 150,
            "yearly_amplitude": 50,
            "weekly_amplitude": 10,
            "noise_std": 12,
        },
    ]
    all_series = []
    for params in store_params:
        n = len(dates)
        t = np.arange(n)
        trend = params["trend_intercept"] + params["trend_slope"] * t / 365
        yearly = params["yearly_amplitude"] * np.sin(2 * np.pi * t / 365.25)
        weekly = params["weekly_amplitude"] * np.sin(2 * np.pi * t / 7)
        noise = np.random.randn(n) * params["noise_std"]
        y = trend + yearly + weekly + noise
        all_series.append(pd.DataFrame({"ds": dates, "y": y, "series": params["name"]}))
    return pd.concat(all_series, ignore_index=True), store_params


def legacy_generate_hierarchical_products(
    start_date: str = "2018-01-01",
    end_date: str = "2019-12-31",
    freq: str = "D",
    n_changepoints: int = 8,
    seed: int | None = 42,
    include_all_year: bool = False,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    if seed is not None:
        np.random.seed(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq=freq)
    len(dates)
    changepoint_times = np.linspace(0, 0.8, n_changepoints)
    yearly_summer_beta = np.array([2.0, 0.5, 0.2, 0.8, 0.3, 0.1]) * 1000
    yearly_winter_beta = -yearly_summer_beta
    weekly_base_beta = np.array([0.3, 0.1, 0.15, 0.05]) * 200
    product_params: dict[str, dict[str, Any]] = {
        "summer_1": {
            "k": 0.5,
            "m": 5000,
            "delta": np.random.laplace(0, 0.3, n_changepoints) * 2,
            "yearly_beta": yearly_summer_beta * (1.0 + np.random.randn(6) * 0.1),
            "weekly_beta": weekly_base_beta * 1.2,
            "noise_std": 150,
            "group": "summer",
        },
        "summer_2": {
            "k": 0.3,
            "m": 3000,
            "delta": np.random.laplace(0, 0.3, n_changepoints) * 1.5,
            "yearly_beta": yearly_summer_beta * (1.1 + np.random.randn(6) * 0.1),
            "weekly_beta": weekly_base_beta * 0.8,
            "noise_std": 100,
            "group": "summer",
        },
        "summer_3": {
            "k": 0.8,
            "m": 7000,
            "delta": np.random.laplace(0, 0.3, n_changepoints) * 2.5,
            "yearly_beta": yearly_summer_beta * (0.9 + np.random.randn(6) * 0.1),
            "weekly_beta": weekly_base_beta * 1.0,
            "noise_std": 200,
            "group": "summer",
        },
        "winter_1": {
            "k": 0.4,
            "m": 4000,
            "delta": np.random.laplace(0, 0.3, n_changepoints) * 1.8,
            "yearly_beta": yearly_winter_beta * (1.0 + np.random.randn(6) * 0.1),
            "weekly_beta": weekly_base_beta * 0.9,
            "noise_std": 120,
            "group": "winter",
        },
        "winter_2": {
            "k": 0.6,
            "m": 6000,
            "delta": np.random.laplace(0, 0.3, n_changepoints) * 2.2,
            "yearly_beta": yearly_winter_beta * (0.95 + np.random.randn(6) * 0.1),
            "weekly_beta": weekly_base_beta * 1.1,
            "noise_std": 180,
            "group": "winter",
        },
    }
    if include_all_year:
        product_params["all_year"] = {
            "k": 0.5,
            "m": 4500,
            "delta": np.random.laplace(0, 0.3, n_changepoints) * 1.5,
            "yearly_beta": yearly_summer_beta * 0.1,
            "weekly_beta": weekly_base_beta * 1.0,
            "noise_std": 100,
            "group": "all_year",
        }

    def _generate_single(
        name: str,
        k: float,
        m: float,
        delta: np.ndarray,
        yearly_beta: np.ndarray,
        weekly_beta: np.ndarray,
        noise_std: float,
        **kwargs: Any,
    ) -> pd.DataFrame:
        n = len(dates)
        t = np.linspace(0, 1, n)
        A = (t[:, None] > changepoint_times) * 1
        growth = k + A @ delta
        gamma = -changepoint_times * delta
        offset = m + A @ gamma
        trend = growth * t + offset
        n_yearly = len(yearly_beta) // 2
        yearly = _legacy_fourier_series(t, 365.25 / n, n_yearly) @ yearly_beta
        n_weekly = len(weekly_beta) // 2
        weekly = _legacy_fourier_series(t, 7 / n, n_weekly) @ weekly_beta
        y = trend + yearly + weekly + np.random.randn(n) * noise_std
        return pd.DataFrame({"ds": dates, "y": y, "series": name})

    all_series = []
    for name, params in product_params.items():
        all_series.append(_generate_single(name=name, **params))
    return pd.concat(all_series, ignore_index=True), product_params


def legacy_remove_random_gaps(
    df: pd.DataFrame, n_gaps: int = 4, gap_fraction: float = 0.2
) -> pd.DataFrame:
    """Old greedy gap placement (UTIL-3 old behaviour)."""
    n = len(df)
    gap_size = int(n * gap_fraction)
    total_gap_size = n_gaps * gap_size
    if total_gap_size >= n:
        raise ValueError(
            f"Cannot remove {n_gaps} gaps of {gap_fraction * 100}% each from data"
        )
    available_indices = list(range(n - gap_size))
    gap_starts: list[int] = []
    for _ in range(n_gaps):
        if not available_indices:
            break
        start = np.random.choice(available_indices)
        gap_starts.append(int(start))
        available_indices = [
            idx
            for idx in available_indices
            if idx >= start + gap_size or idx + gap_size <= start
        ]
    keep_mask = np.ones(n, dtype=bool)
    for start in gap_starts:
        keep_mask[start : start + gap_size] = False
    return df[keep_mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# CSV / manifest helpers
# ---------------------------------------------------------------------------


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if "ds" in out.columns:
        out["ds"] = pd.to_datetime(out["ds"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False, lineterminator="\n")


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "ds" in df.columns:
        df["ds"] = pd.to_datetime(df["ds"])
    return df


def fixture_dir(dataset_id: str) -> Path:
    return FIXTURES / dataset_id


def _dataset_summary(
    dataset_id: str,
    frames: dict[str, pd.DataFrame],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    files = {}
    for name, frame in frames.items():
        path = fixture_dir(dataset_id) / name
        files[name] = {
            "path": relative_to_root(path),
            "sha256": sha256_file(path),
            "rows": len(frame),
            "columns": list(frame.columns),
        }
        if "series" in frame.columns and len(frame):
            files[name]["series"] = sorted(str(x) for x in frame["series"].unique())
            files[name]["rows_by_series"] = {
                str(k): int(v)
                for k, v in frame["series"].value_counts().sort_index().items()
            }
        if "ds" in frame.columns and len(frame):
            files[name]["date_min"] = str(frame["ds"].min().date())
            files[name]["date_max"] = str(frame["ds"].max().date())
    manifest = {
        "schema_version": "challenge-fixture-1",
        "dataset_id": dataset_id,
        "metadata": DATASET_METADATA[dataset_id],
        "prepared_at": now_iso(),
        "files": files,
        "seeds": [42],
        "source": DATASET_METADATA[dataset_id]["recipe"],
    }
    if extra:
        manifest["extra"] = extra
    return manifest


def _prepare_air() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    from vangja.datasets import load_air_passengers

    df = load_air_passengers()[["ds", "y"]].copy()
    _write_csv(df, fixture_dir("D-AIR") / "data.csv")
    return {"data.csv": df}, {}


def _prepare_peyton() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    from vangja.datasets import load_peyton_manning

    df = load_peyton_manning()[["ds", "y"]].copy()
    _write_csv(df, fixture_dir("D-PEYTON") / "data.csv")
    return {"data.csv": df}, {}


def _prepare_multistore() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    df, _params = legacy_generate_multi_store_data(seed=42)
    df = df[["ds", "y", "series"]]
    _write_csv(df, fixture_dir("D-MULTISTORE") / "data.csv")
    return {"data.csv": df}, {"legacy_generator": "generate_multi_store_data"}


def _prepare_timeseers() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    clean, params = legacy_generate_hierarchical_products(
        seed=42, include_all_year=True
    )
    # Legacy notebook recipe: reset global RNG before gap removal, remove from
    # all products except all_year.
    np.random.seed(42)
    parts = []
    for name, meta in params.items():
        series_data = clean[clean["series"] == name].copy()
        if meta["group"] != "all_year":
            series_data = legacy_remove_random_gaps(
                series_data, n_gaps=4, gap_fraction=0.2
            )
        parts.append(series_data)
    gapped = pd.concat(parts, ignore_index=True)
    _write_csv(clean, fixture_dir("D-TIMESEERS") / "data_clean.csv")
    _write_csv(gapped, fixture_dir("D-TIMESEERS") / "data.csv")
    return (
        {"data.csv": gapped, "data_clean.csv": clean},
        {
            "legacy_generator": "generate_hierarchical_products",
            "legacy_gap_recipe": "greedy remove_random_gaps with global np.random.seed(42)",
            "gapped_rows_by_series": {
                str(k): int(v)
                for k, v in gapped["series"].value_counts().sort_index().items()
            },
            "clean_rows_by_series": {
                str(k): int(v)
                for k, v in clean["series"].value_counts().sort_index().items()
            },
        },
    )


def _prepare_radtke() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    from vangja.datasets import load_citi_bike_sales, load_nyc_temperature

    sales = load_citi_bike_sales()[["ds", "y"]].copy()
    temp = load_nyc_temperature()[["ds", "y"]].copy()
    temp = temp[
        (temp["ds"] >= sales["ds"].min()) & (temp["ds"] <= sales["ds"].max())
    ].copy()
    temp["series"] = "temperature"
    sales["series"] = "bike_sales"
    combined = pd.concat([temp, sales], ignore_index=True)[["ds", "y", "series"]]
    _write_csv(combined, fixture_dir("D-RADTKE") / "data.csv")
    return (
        {"data.csv": combined},
        {
            "temperature_values_unit": "Kelvin",
            "notebook_context_rows": len(temp),
            "sales_rows": len(sales),
            "strict_cutoff_context_rows": int((temp["ds"] < "2013-10-15").sum()),
        },
    )


def _prepare_smarthome() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    try:
        from vangja.datasets import load_kaggle_temperature, load_smart_home_readings
    except Exception as exc:  # pragma: no cover - import failure
        raise FixtureUnavailable(str(exc)) from exc
    try:
        train_temp = load_kaggle_temperature(
            city="Boston",
            start_date="2014-01-01",
            end_date="2016-03-31",
            freq="D",
        )
        test_temp = load_kaggle_temperature(
            city="Boston",
            start_date="2016-04-01",
            end_date="2016-12-16",
            freq="D",
        )
        appliances = load_smart_home_readings(
            column=[
                "Furnace 1 [kW]",
                "Furnace 2 [kW]",
                "Fridge [kW]",
                "Wine cellar [kW]",
            ],
            freq="D",
        )
    except Exception as exc:
        raise FixtureUnavailable(f"Kaggle loader unavailable: {exc}") from exc
    train_temp = train_temp[["ds", "y", "series"]].copy()
    test_temp = test_temp[["ds", "y", "series"]].copy()
    appliances = appliances[["ds", "y", "series"]].copy()
    _write_csv(train_temp, fixture_dir("D-SMARTHOME") / "temperature_train.csv")
    _write_csv(test_temp, fixture_dir("D-SMARTHOME") / "temperature_test.csv")
    _write_csv(appliances, fixture_dir("D-SMARTHOME") / "appliances.csv")
    return (
        {
            "temperature_train.csv": train_temp,
            "temperature_test.csv": test_temp,
            "appliances.csv": appliances,
        },
        {
            "unit_note": "appliance kW; Boston temperature converted to Celsius by loader"
        },
    )


def _prepare_stocks() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    from vangja.datasets import get_sp500_tickers_for_range, load_stock_data

    cache_path = CACHE / "stocks"
    cache_path.mkdir(parents=True, exist_ok=True)
    universe: list[str] = []
    universe_error: str | None = None
    try:
        universe = list(
            get_sp500_tickers_for_range(
                "2012-09-01", "2015-01-01", cache_path=cache_path
            )
        )
    except Exception as exc:  # noqa: BLE001
        universe_error = f"{type(exc).__name__}: {exc}"

    # Canonical trading-day target data; deterministic subset first, then record
    # availability/drops without silently hiding them.
    tickers = list(STOCKS_CHALLENGE_TICKERS) + [STOCK_NEGATIVE_CONTEXT]
    try:
        context_train, context_test = load_stock_data(
            [STOCK_CONTEXT],
            split_date=SPLIT_DATE,
            window_size=CONTEXT_WINDOW,
            horizon_size=STOCK_HORIZON,
            cache_path=cache_path,
            interpolate=False,
        )
        targets_train, targets_test = load_stock_data(
            tickers,
            split_date=SPLIT_DATE,
            window_size=STOCK_TARGET_WINDOW,
            horizon_size=STOCK_HORIZON,
            cache_path=cache_path,
            interpolate=False,
        )
    except Exception as exc:
        raise FixtureUnavailable(f"stock loader unavailable: {exc}") from exc

    # Filter target tickers by availability and min 50 train observations.
    available = sorted(
        set(targets_train["series"].unique()).intersection(
            set(targets_test["series"].unique())
        )
    )
    rows_per_ticker = targets_train.groupby("series").size().to_dict()
    kept = sorted(
        ticker
        for ticker in available
        if ticker in STOCKS_CHALLENGE_TICKERS and rows_per_ticker.get(ticker, 0) >= 50
    )
    dropped_availability = sorted(set(STOCKS_CHALLENGE_TICKERS) - set(kept))
    neg_kept = (
        STOCK_NEGATIVE_CONTEXT in available
        and rows_per_ticker.get(STOCK_NEGATIVE_CONTEXT, 0) >= 50
    )
    all_kept = kept + ([STOCK_NEGATIVE_CONTEXT] if neg_kept else [])
    targets_train = targets_train[targets_train["series"].isin(all_kept)].copy()
    targets_test = targets_test[targets_test["series"].isin(all_kept)].copy()

    files = {
        "context_train.csv": context_train[["ds", "y", "series"]],
        "context_test.csv": context_test[["ds", "y", "series"]],
        "targets_train.csv": targets_train[["ds", "y", "series"]],
        "targets_test.csv": targets_test[["ds", "y", "series"]],
    }
    for name, frame in files.items():
        _write_csv(frame, fixture_dir("D-STOCKS") / name)
    extra = {
        "universe_tickers_count": len(universe),
        "universe_error": universe_error,
        "challenge_tickers": STOCKS_CHALLENGE_TICKERS,
        "kept_target_tickers": kept,
        "dropped_target_tickers": dropped_availability,
        "negative_control": STOCK_NEGATIVE_CONTEXT if neg_kept else None,
        "loader_dropped_series": {
            "context": list(context_train.attrs.get("dropped_series", [])),
            "targets": list(targets_train.attrs.get("dropped_series", [])),
        },
        "interpolate": False,
        "availability": {
            "tickers_requested": STOCKS_CHALLENGE_TICKERS,
            "tickers_available": kept,
            "tickers_dropped": dropped_availability,
            "rows_per_ticker_train": rows_per_ticker,
        },
    }
    return files, extra


_PREPARERS: dict[str, Callable[[], tuple[dict[str, pd.DataFrame], dict[str, Any]]]] = {
    "D-AIR": _prepare_air,
    "D-PEYTON": _prepare_peyton,
    "D-MULTISTORE": _prepare_multistore,
    "D-TIMESEERS": _prepare_timeseers,
    "D-RADTKE": _prepare_radtke,
    "D-SMARTHOME": _prepare_smarthome,
    "D-STOCKS": _prepare_stocks,
}

_FRAME_CACHE: dict[str, dict[str, pd.DataFrame]] = {}


def prepare_fixture(dataset_id: str, *, force: bool = False) -> dict[str, Any]:
    if dataset_id not in _PREPARERS:
        raise ValueError(f"unknown canonical dataset {dataset_id!r}")
    ensure_directories()
    target = fixture_dir(dataset_id)
    manifest_path = target / "fixture_manifest.json"
    if manifest_path.exists() and not force:
        verification = verify_fixture(dataset_id)
        if verification["ok"]:
            return read_json(manifest_path)
    target.mkdir(parents=True, exist_ok=True)
    frames, extra = _PREPARERS[dataset_id]()
    manifest = _dataset_summary(dataset_id, frames, extra=extra)
    write_json(manifest_path, manifest)
    return manifest


def verify_fixture(dataset_id: str, *, require_data: bool = True) -> dict[str, Any]:
    target = fixture_dir(dataset_id)
    manifest_path = target / "fixture_manifest.json"
    issues: list[str] = []
    if dataset_id not in DATASET_METADATA:
        return {
            "dataset_id": dataset_id,
            "ok": False,
            "issues": [f"unknown dataset id {dataset_id!r}"],
            "manifest_path": relative_to_root(manifest_path),
        }
    manifest = read_json(manifest_path)
    if manifest is None:
        return {
            "dataset_id": dataset_id,
            "ok": False,
            "issues": ["fixture_manifest.json missing"],
            "manifest_path": relative_to_root(manifest_path),
        }
    files = manifest.get("files") or {}
    if require_data and not files:
        issues.append("manifest has no files")
    for name, meta in files.items():
        path = target / name
        if not path.exists():
            issues.append(f"missing fixture file {name}")
            continue
        actual = sha256_file(path)
        if actual != meta.get("sha256"):
            issues.append(
                f"sha256 mismatch for {name}: manifest={meta.get('sha256')} actual={actual}"
            )
    return {
        "dataset_id": dataset_id,
        "ok": not issues,
        "issues": issues,
        "manifest_path": relative_to_root(manifest_path),
        "files": list(files),
    }


def verify_all_fixtures(*, require_data: bool = False) -> list[dict[str, Any]]:
    return [
        verify_fixture(dataset_id, require_data=require_data)
        for dataset_id in DATASET_IDS
    ]


def load_fixture_frames(
    dataset_id: str, *, verify: bool = True
) -> dict[str, pd.DataFrame]:
    if dataset_id in _FRAME_CACHE:
        return _FRAME_CACHE[dataset_id]
    if verify:
        check = verify_fixture(dataset_id)
        if not check["ok"]:
            raise FixtureUnavailable(
                f"fixture {dataset_id} failed verification: {'; '.join(check['issues'])}"
            )
    target = fixture_dir(dataset_id)
    manifest = read_json(target / "fixture_manifest.json", {}) or {}
    frames: dict[str, pd.DataFrame] = {}
    for name in manifest.get("files") or {}:
        frames[name] = _read_csv(target / name)
    _FRAME_CACHE[dataset_id] = frames
    return frames


def fixture_splits(dataset_id: str) -> dict[str, Any]:
    """Return canonical train/test frames and metadata for one dataset."""
    frames = load_fixture_frames(dataset_id)
    if dataset_id == "D-AIR":
        df = frames["data.csv"]
        return {
            "full": df,
            "train": df.iloc[:-12].copy(),
            "test": df.iloc[-12:].copy(),
        }
    if dataset_id == "D-PEYTON":
        df = frames["data.csv"]
        return {
            "full": df,
            "train": df.iloc[:-365].copy(),
            "test": df.iloc[-365:].copy(),
        }
    if dataset_id == "D-MULTISTORE":
        df = frames["data.csv"].sort_values(["series", "ds"])
        train_parts = []
        test_parts = []
        for _, part in df.groupby("series", sort=True):
            train_parts.append(part.iloc[:-365].copy())
            test_parts.append(part.iloc[-365:].copy())
        return {
            "full": df,
            "train": pd.concat(train_parts, ignore_index=True),
            "test": pd.concat(test_parts, ignore_index=True),
        }
    if dataset_id == "D-TIMESEERS":
        gapped = frames["data.csv"]
        clean = frames["data_clean.csv"]
        origin = pd.Timestamp("2019-01-01")
        all_year_train = clean[
            (clean["series"] == "all_year") & (clean["ds"] < origin)
        ].copy()
        target_train = gapped[
            (gapped["series"] != "all_year") & (gapped["ds"] < origin)
        ].copy()
        target_test = clean[
            (clean["series"] != "all_year") & (clean["ds"] >= origin)
        ].copy()
        return {
            "full": gapped,
            "clean": clean,
            "origin": origin,
            "all_year_train": all_year_train,
            "target_train": target_train,
            "target_test": target_test,
        }
    if dataset_id == "D-RADTKE":
        df = frames["data.csv"]
        temp = df[df["series"] == "temperature"].reset_index(drop=True)
        sales = df[df["series"] == "bike_sales"].reset_index(drop=True)
        cutoff = pd.Timestamp("2013-10-15")
        return {
            "full": df,
            "temperature": temp,
            "sales": sales,
            "sales_train": sales[sales["ds"] < cutoff].reset_index(drop=True),
            "sales_test": sales[sales["ds"] >= cutoff].reset_index(drop=True),
            "temperature_strict_train": temp[temp["ds"] < cutoff].reset_index(
                drop=True
            ),
        }
    if dataset_id == "D-SMARTHOME":
        temp_train = frames["temperature_train.csv"]
        temp_test = frames["temperature_test.csv"]
        appliances = frames["appliances.csv"]
        cutoff = pd.Timestamp("2016-04-01")
        return {
            "temperature_train": temp_train,
            "temperature_test": temp_test,
            "appliances": appliances,
            "appliances_train": appliances[appliances["ds"] < cutoff].reset_index(
                drop=True
            ),
            "appliances_test": appliances[appliances["ds"] >= cutoff].reset_index(
                drop=True
            ),
        }
    if dataset_id == "D-STOCKS":
        return {
            "context_train": frames["context_train.csv"],
            "context_test": frames["context_test.csv"],
            "targets_train": frames["targets_train.csv"],
            "targets_test": frames["targets_test.csv"],
        }
    raise ValueError(f"unknown dataset id {dataset_id!r}")


def fixture_status_table() -> str:
    lines = [
        "| dataset | manifest | verification | files |",
        "|---|---|---|---|",
    ]
    for dataset_id in DATASET_IDS:
        verification = verify_fixture(dataset_id, require_data=True)
        manifest_exists = (fixture_dir(dataset_id) / "fixture_manifest.json").exists()
        lines.append(
            f"| `{dataset_id}` | {'yes' if manifest_exists else 'no'} | "
            f"{'ok' if verification['ok'] else 'FAILED: ' + '; '.join(verification['issues'])} | "
            f"{len(verification.get('files', []))} |"
        )
    return "\n".join(lines)
