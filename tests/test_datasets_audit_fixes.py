"""Regression tests for dataset loader/cache/synthetic audit fixes."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import types
import zipfile
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from vangja.datasets import generic_cache
from vangja.datasets.generic_cache import (
    load_context,
    load_contexts,
    load_targets,
    load_training_targets,
)
from vangja.datasets.loaders import (
    load_citi_bike_sales,
    load_kaggle_temperature,
    load_nyc_temperature,
    load_smart_home_readings,
    load_stock_data,
)
from vangja.datasets.melbourne_pedestrian import (
    PRIMARY_START,
    aggregate_daily_counts,
    build_normalized_cache,
    comfort_index,
)
from vangja.datasets.stocks import _download_stock_data, _safe_ticker_filename
from vangja.datasets.synthetic import (
    generate_hierarchical_products,
    generate_multi_store_data,
)

# ---------------------------------------------------------------------------
# Melbourne pedestrian
# ---------------------------------------------------------------------------


def _write_melbourne_raw(tmp_path):
    zip_path = tmp_path / "pedestrian_counts_dataset.zip"
    values1 = list(range(1, 73))  # 72 hours: Apr 30, May 1, May 2
    line1 = "T1:2009-04-30 00-00-00:" + ",".join(str(v) for v in values1)
    # Only 12 valid hours on May 1 -> below the 18-hour threshold.
    line2 = "T2:2009-05-01 00-00-00:" + ",".join(["1"] * 12)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("pedestrian_counts_dataset.tsf", line1 + "\n" + line2)

    nasa_path = tmp_path / "nasa.json"
    payload = {
        "properties": {
            "parameter": {
                "T2M": {
                    "2009-05-01": 10.0,
                    "2009-05-02": 20.0,
                    "2009-05-03": -999.0,
                }
            }
        }
    }
    nasa_path.write_text(json.dumps(payload), encoding="utf-8")
    return zip_path, nasa_path


def test_melbourne_default_cache_metadata_and_start_cutoff(tmp_path):
    zip_path, nasa_path = _write_melbourne_raw(tmp_path)
    cache = tmp_path / "cache"
    provenance = build_normalized_cache(zip_path, nasa_path, cache)

    targets = pd.read_csv(cache / "targets.csv")
    assert list(targets.columns) == ["series", "ds", "y"]
    t1 = targets[targets["series"] == "T1"]
    # Apr 30 is before PRIMARY_START and excluded; T2 has too few valid hours.
    assert t1["ds"].tolist() == ["2009-05-01", "2009-05-02"]
    assert t1["y"].tolist() == pytest.approx([876.0, 1452.0])
    assert "T2" not in set(targets["series"])

    context = pd.read_csv(cache / "context.csv")
    assert context["y"].tolist() == [10.0, 20.0]

    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["target_transform"] == "none"
    assert metadata["context_transform"] == {"name": "none"}
    assert metadata["aggregation"]["primary_start"] == PRIMARY_START == "2009-05-01"
    assert metadata["aggregation"]["primary_end"] == "2019-12-31"

    assert provenance["target_transform"] == "none"
    assert provenance["context_transform"] == {"name": "none"}
    assert (
        provenance["normalized_sha256"]["targets.csv"]
        == hashlib.sha256((cache / "targets.csv").read_bytes()).hexdigest()
    )
    assert (
        provenance["normalized_sha256"]["context.csv"]
        == hashlib.sha256((cache / "context.csv").read_bytes()).hexdigest()
    )


def test_melbourne_transforms_are_applied_before_writing(tmp_path):
    zip_path, nasa_path = _write_melbourne_raw(tmp_path)
    cache = tmp_path / "cache_transformed"
    provenance = build_normalized_cache(
        zip_path,
        nasa_path,
        cache,
        context_transform="comfort_gaussian",
        target_transform="log1p",
    )

    targets = pd.read_csv(cache / "targets.csv")
    assert targets["y"].tolist() == pytest.approx(np.log1p([876.0, 1452.0]))
    context = pd.read_csv(cache / "context.csv")
    assert context["y"].tolist() == pytest.approx(comfort_index(np.array([10.0, 20.0])))

    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["target_transform"] == "log1p"
    assert metadata["context_transform"] == {
        "name": "comfort_gaussian",
        "center_c": 20.0,
        "width_c": 5.0,
    }
    assert provenance["target_transform"] == "log1p"
    assert provenance["context_transform"] == metadata["context_transform"]
    assert (
        provenance["normalized_sha256"]["targets.csv"]
        == hashlib.sha256((cache / "targets.csv").read_bytes()).hexdigest()
    )


def test_melbourne_rejects_unknown_transforms(tmp_path):
    zip_path, nasa_path = _write_melbourne_raw(tmp_path)
    cache = tmp_path / "cache_bad"
    with pytest.raises(ValueError, match="target_transform"):
        build_normalized_cache(zip_path, nasa_path, cache, target_transform="sqrt")
    with pytest.raises(ValueError, match="context_transform"):
        build_normalized_cache(zip_path, nasa_path, cache, context_transform="unknown")


def test_melbourne_start_bound_and_min_valid_hours():
    dates = pd.date_range("2009-04-30 00:00", periods=72, freq="h")
    values = pd.Series(np.ones(72))

    default = aggregate_daily_counts(dates[0], values)
    assert default["ds"].tolist() == ["2009-05-01", "2009-05-02"]
    assert default["y"].tolist() == [24.0, 24.0]

    with_april = aggregate_daily_counts(dates[0], values, start_bound="2009-04-30")
    assert with_april["ds"].tolist() == [
        "2009-04-30",
        "2009-05-01",
        "2009-05-02",
    ]

    partial = pd.Series([1.0] * 10)
    assert aggregate_daily_counts(pd.Timestamp("2009-05-01"), partial).empty
    assert aggregate_daily_counts(
        pd.Timestamp("2009-05-01"), partial, min_valid_hours=10
    )["y"].tolist() == [10.0]


def test_melbourne_custom_start_bound_in_metadata(tmp_path):
    zip_path, nasa_path = _write_melbourne_raw(tmp_path)
    cache = tmp_path / "cache_custom_start"
    build_normalized_cache(zip_path, nasa_path, cache, start_bound="2009-04-30")
    targets = pd.read_csv(cache / "targets.csv")
    assert targets[targets["series"] == "T1"]["ds"].tolist() == [
        "2009-04-30",
        "2009-05-01",
        "2009-05-02",
    ]
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["aggregation"]["primary_start"] == "2009-04-30"


# ---------------------------------------------------------------------------
# generic_cache
# ---------------------------------------------------------------------------


def test_generic_cache_rejects_header_only_files(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "targets.csv").write_text("series,ds,y\n", encoding="utf-8")
    with pytest.raises((FileNotFoundError, ValueError)) as exc:
        load_targets("slug", cache)
    assert str(cache / "targets.csv") in str(exc.value)

    (cache / "targets.csv").unlink()
    (cache / "context.csv").write_text("ds,y\n", encoding="utf-8")
    with pytest.raises((FileNotFoundError, ValueError)) as exc:
        load_contexts("slug", cache)
    assert str(cache / "context.csv") in str(exc.value)


def test_generic_cache_rejects_malformed_per_unit_files(tmp_path):
    cache = tmp_path / "cache"
    tdir = cache / "targets"
    tdir.mkdir(parents=True)
    pd.DataFrame({"ds": ["2020-01-01"], "y": [1.0]}).to_csv(
        tdir / "good.csv", index=False
    )
    pd.DataFrame({"ds": ["2020-01-01"]}).to_csv(tdir / "bad.csv", index=False)
    with pytest.raises(ValueError, match="bad.csv"):
        load_targets("slug", cache)

    (tdir / "bad.csv").unlink()
    (tdir / "empty.csv").write_text("ds,y\n", encoding="utf-8")
    with pytest.raises((FileNotFoundError, ValueError), match="empty.csv"):
        load_targets("slug", cache)

    cdir = cache / "contexts"
    cdir.mkdir()
    pd.DataFrame({"ds": ["2020-01-01"]}).to_csv(cdir / "bad_ctx.csv", index=False)
    with pytest.raises(ValueError, match="bad_ctx.csv"):
        load_contexts("slug", cache)


def test_generic_cache_shared_false_never_falls_back_to_shared(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=5, freq="D").astype(str),
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    ).to_csv(cache / "context.csv", index=False)

    with pytest.raises(KeyError):
        load_context("slug", "ANY", "2020-01-04", shared=False, cache_dir=cache)

    shared = load_context("slug", "ANY", "2020-01-04", shared=True, cache_dir=cache)
    assert shared["ds"].max() == pd.Timestamp("2020-01-03")


def test_generic_cache_training_targets_filters_chunked_future_rows(
    tmp_path, monkeypatch
):
    cache = tmp_path / "cache"
    cache.mkdir()
    dates = pd.date_range("2020-01-01", periods=15, freq="D")
    rows = []
    for code in ("A", "B"):
        for idx, date in enumerate(dates):
            rows.append(
                {
                    "series": code,
                    "ds": date.strftime("%Y-%m-%d"),
                    "y": float(idx),
                }
            )
    # A future-only unit must be retained as an empty frame, not dropped and
    # never leak rows dated after the cutoff.
    for idx, date in enumerate(pd.date_range("2020-01-20", periods=3, freq="D")):
        rows.append(
            {
                "series": "FUTURE",
                "ds": date.strftime("%Y-%m-%d"),
                "y": float(idx),
            }
        )
    pd.DataFrame(rows).to_csv(cache / "targets.csv", index=False)

    monkeypatch.setattr(generic_cache, "_CSV_CHUNK_SIZE", 3)
    result = load_training_targets("slug", "2020-01-06", train_days=5, cache_dir=cache)
    cutoff = pd.Timestamp("2020-01-05")
    for code in ("A", "B"):
        assert result[code]["ds"].min() == pd.Timestamp("2020-01-01")
        assert result[code]["ds"].max() == cutoff
        assert len(result[code]) == 5
        assert (result[code]["ds"] <= cutoff).all()
    assert "FUTURE" in result
    assert result["FUTURE"].empty


def test_generic_cache_context_filters_future_rows(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    dates = pd.date_range("2020-01-01", periods=15, freq="D")
    pd.DataFrame(
        {"ds": dates.astype(str), "y": np.arange(len(dates), dtype=float)}
    ).to_csv(cache / "context.csv", index=False)

    monkeypatch.setattr(generic_cache, "_CSV_CHUNK_SIZE", 4)
    ctx = load_context("slug", "ANY", "2020-01-06", shared=True, cache_dir=cache)
    assert ctx["ds"].max() == pd.Timestamp("2020-01-05")
    assert len(ctx) == 5
    assert (ctx["ds"] <= pd.Timestamp("2020-01-05")).all()


# ---------------------------------------------------------------------------
# Kaggle + NYC loaders
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_kagglehub():
    mock = MagicMock()
    with patch.dict(sys.modules, {"kagglehub": mock}):
        yield mock


def _temperature_raw(city="New York", hours=48):
    dates = pd.date_range("2015-01-01", periods=hours, freq="h")
    return pd.DataFrame(
        {
            "datetime": dates.astype(str),
            city: 273.15 + np.arange(hours, dtype=float),
        }
    )


def _home_raw(columns=("use [kW]",), minutes=1440):
    rng = np.random.default_rng(0)
    data = {col: rng.uniform(0.1, 2.0, size=minutes) for col in columns}
    return pd.DataFrame(data)


def test_nyc_temperature_docstring_matches_body():
    raw = pd.DataFrame(
        {
            "datetime": [
                "2015-01-01 00:00:00",
                "2015-01-01 12:00:00",
                "2015-01-02 00:00:00",
            ],
            "New York": [270.0, 280.0, 260.0],
        }
    )
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw):
        daily = load_nyc_temperature()
    assert daily["y"].tolist() == pytest.approx([275.0, 260.0])

    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw):
        hourly = load_nyc_temperature(return_daily_average=False)
    assert hourly["y"].tolist() == pytest.approx([270.0, 280.0, 260.0])

    doc = load_nyc_temperature.__doc__.lower()
    assert "kelvin" in doc
    assert "daily mean" in doc
    assert "fahrenheit" not in doc
    assert "maximum" not in doc


def test_kaggle_temperature_date_only_end_is_inclusive(mock_kagglehub, tmp_path):
    mock_kagglehub.dataset_download.return_value = str(tmp_path)
    raw = _temperature_raw()
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw):
        hourly = load_kaggle_temperature(
            "New York",
            start_date="2015-01-01",
            end_date="2015-01-01",
            freq="h",
        )
    assert len(hourly) == 24
    assert hourly["ds"].min() == pd.Timestamp("2015-01-01 00:00:00")
    assert hourly["ds"].max() == pd.Timestamp("2015-01-01 23:00:00")

    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw):
        daily = load_kaggle_temperature(
            "New York",
            start_date="2015-01-01",
            end_date="2015-01-01",
            freq="D",
        )
    assert len(daily) == 1
    assert daily["y"].iloc[0] == pytest.approx(np.arange(24, dtype=float).mean())


def test_kaggle_temperature_validates_range_and_handles_empty(mock_kagglehub, tmp_path):
    mock_kagglehub.dataset_download.return_value = str(tmp_path)
    raw = _temperature_raw()

    with pytest.raises(ValueError, match="must be on or before"):
        load_kaggle_temperature(
            "New York",
            start_date="2015-01-02",
            end_date="2015-01-01",
        )

    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw):
        out = load_kaggle_temperature(
            "New York",
            start_date="2015-02-01",
            end_date="2015-02-02",
            freq="h",
        )
    assert out.empty
    assert list(out.columns) == ["ds", "y", "series"]
    assert pd.api.types.is_datetime64_any_dtype(out["ds"])
    assert pd.api.types.is_float_dtype(out["y"])

    all_nan = raw.copy()
    all_nan["New York"] = np.nan
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=all_nan):
        out = load_kaggle_temperature("New York", freq="D")
    assert out.empty
    assert list(out.columns) == ["ds", "y", "series"]

    empty = pd.DataFrame(columns=["datetime", "New York"])
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=empty):
        out = load_kaggle_temperature("New York", freq="h")
    assert out.empty
    assert list(out.columns) == ["ds", "y", "series"]


def test_smart_home_date_only_end_and_validation(mock_kagglehub, tmp_path):
    mock_kagglehub.dataset_download.return_value = str(tmp_path)
    raw = _home_raw()
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw):
        hourly = load_smart_home_readings(
            "use [kW]",
            start_date="2016-01-01",
            end_date="2016-01-01",
            freq="h",
        )
    assert len(hourly) == 19  # 05:00 through 23:00 inclusive
    assert hourly["ds"].min() == pd.Timestamp("2016-01-01 05:00:00")
    assert hourly["ds"].max() == pd.Timestamp("2016-01-01 23:00:00")

    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw):
        daily = load_smart_home_readings(
            "use [kW]",
            start_date="2016-01-01",
            end_date="2016-01-01",
            freq="D",
        )
    assert len(daily) == 1

    with pytest.raises(ValueError, match="must be on or before"):
        load_smart_home_readings(
            "use [kW]",
            start_date="2016-01-02",
            end_date="2016-01-01",
        )


def test_smart_home_empty_and_all_nan_ranges(mock_kagglehub, tmp_path):
    mock_kagglehub.dataset_download.return_value = str(tmp_path)
    raw = _home_raw()
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw):
        out = load_smart_home_readings(
            "use [kW]",
            start_date="2017-01-01",
            end_date="2017-01-01",
            freq="D",
        )
    assert out.empty
    assert list(out.columns) == ["ds", "y"]

    raw_multi = _home_raw(("use [kW]", "Fridge [kW]"))
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw_multi):
        multi = load_smart_home_readings(
            ["use [kW]", "Fridge [kW]"],
            start_date="2017-01-01",
            end_date="2017-01-01",
            freq="h",
        )
    assert multi.empty
    assert list(multi.columns) == ["ds", "y", "series"]

    all_nan = pd.DataFrame(
        {
            "use [kW]": [np.nan] * 10,
            "Fridge [kW]": [np.nan] * 10,
        }
    )
    all_nan_single = pd.DataFrame({"use [kW]": [np.nan] * 10})
    for freq in (None, "D", "h"):
        with patch("vangja.datasets.loaders.pd.read_csv", return_value=all_nan_single):
            out = load_smart_home_readings("use [kW]", freq=freq)
        assert out.empty
        assert list(out.columns) == ["ds", "y"]
        with patch("vangja.datasets.loaders.pd.read_csv", return_value=all_nan):
            multi = load_smart_home_readings(["use [kW]", "Fridge [kW]"], freq=freq)
        assert multi.empty
        assert list(multi.columns) == ["ds", "y", "series"]

    empty = pd.DataFrame(columns=["use [kW]"])
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=empty):
        out = load_smart_home_readings("use [kW]", freq="D")
    assert out.empty
    assert list(out.columns) == ["ds", "y"]


def test_smart_home_repairs_sequential_second_homec_timestamps(
    mock_kagglehub, tmp_path
):
    """HomeC.csv has start-epoch timestamps incrementing by 1s per minute row."""
    mock_kagglehub.dataset_download.return_value = str(tmp_path)
    start = pd.Timestamp("2016-01-01 05:00:00")
    raw = pd.DataFrame(
        {
            "time": [str(int(start.timestamp()) + offset) for offset in range(5)],
            "use [kW]": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw):
        out = load_smart_home_readings("use [kW]", freq=None)
    expected = pd.date_range(start, periods=5, freq="min")
    assert out["ds"].tolist() == expected.tolist()


def test_smart_home_uses_time_column_and_drops_malformed_rows(mock_kagglehub, tmp_path):
    mock_kagglehub.dataset_download.return_value = str(tmp_path)
    times = pd.date_range("2016-02-01 06:00", periods=5, freq="min")
    raw = pd.DataFrame(
        {
            "time": [int(t.timestamp()) for t in times] + ["not-a-time"],
            "use [kW]": [1.0, 2.0, "\\", 4.0, 5.0, 6.0],
        }
    )
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw):
        out = load_smart_home_readings("use [kW]", freq=None)
    assert out["ds"].tolist() == [
        times[0],
        times[1],
        times[3],
        times[4],
    ]
    assert out["y"].tolist() == [1.0, 2.0, 4.0, 5.0]

    raw_str = pd.DataFrame(
        {
            "timestamp": times.astype(str),
            "Fridge [kW]": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    with patch("vangja.datasets.loaders.pd.read_csv", return_value=raw_str):
        out_str = load_smart_home_readings("Fridge [kW]", freq=None)
    assert out_str["ds"].tolist() == list(times)


# ---------------------------------------------------------------------------
# Citi Bike
# ---------------------------------------------------------------------------


def test_load_citi_bike_sales_mocked_offline():
    raw = pd.DataFrame(
        {
            "date": ["2014-01-01", "2015-09-30", "2015-10-01", "2014-02-01"],
            "rides": [1.0, 2.0, 3.0, np.nan],
        }
    )
    read_paths = []
    fake_pyreadr = types.ModuleType("pyreadr")

    def fake_read_r(path):
        read_paths.append(path)
        return {None: raw.copy()}

    fake_pyreadr.read_r = fake_read_r

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"fake-rds-bytes"

    with (
        patch.dict(sys.modules, {"pyreadr": fake_pyreadr}),
        patch("vangja.datasets.loaders.urlopen", return_value=_FakeResponse()),
    ):
        df = load_citi_bike_sales()

    assert read_paths
    assert list(df.columns) == ["ds", "y"]
    assert df["ds"].tolist() == [
        pd.Timestamp("2014-01-01"),
        pd.Timestamp("2015-09-30"),
    ]
    assert df["y"].tolist() == [1.0, 2.0]


# ---------------------------------------------------------------------------
# Stocks
# ---------------------------------------------------------------------------


def _stock_frame(ticker, dates, start=100.0):
    dates = pd.DatetimeIndex(dates)
    return pd.DataFrame(
        {
            "ds": dates,
            "ticker": ticker,
            "typical_price": np.arange(len(dates), dtype=float) + start,
        }
    )


def test_stock_window_semantics_are_inclusive_calendar_days():
    dates = pd.date_range("2020-01-01", "2020-02-15", freq="D")
    data = _stock_frame("AAPL", dates)
    with patch("vangja.datasets.stocks._download_stock_data", return_value=data):
        train, test = load_stock_data(
            ["AAPL"],
            split_date="2020-01-20",
            window_size=10,
            horizon_size=5,
        )
    assert len(train) == 10
    assert train["ds"].min() == pd.Timestamp("2020-01-11")
    assert train["ds"].max() == pd.Timestamp("2020-01-20")
    assert (train["ds"].max() - train["ds"].min()).days + 1 == 10
    assert len(test) == 5
    assert test["ds"].min() == pd.Timestamp("2020-01-21")
    assert test["ds"].max() == pd.Timestamp("2020-01-25")


def test_stock_dropped_tickers_are_surfaced(caplog):
    dates = pd.date_range("2020-01-01", "2020-02-15", freq="D")
    split = pd.Timestamp("2020-01-20")
    data = pd.concat(
        [
            _stock_frame("AAPL", dates),
            _stock_frame("DELIST", dates[dates < split]),
            _stock_frame("LATE", dates[dates > split]),
        ],
        ignore_index=True,
    )
    with (
        caplog.at_level(logging.WARNING, logger="vangja.datasets.loaders"),
        patch("vangja.datasets.stocks._download_stock_data", return_value=data),
    ):
        train, test = load_stock_data(
            ["AAPL", "DELIST", "LATE"],
            split_date=split,
            window_size=10,
            horizon_size=5,
        )
    assert set(train["series"]) == {"AAPL"}
    assert set(test["series"]) == {"AAPL"}
    assert train.attrs["dropped_series"] == ["DELIST", "LATE"]
    assert test.attrs["dropped_series"] == ["DELIST", "LATE"]
    assert "DELIST" in caplog.text
    assert "LATE" in caplog.text


def test_stock_cache_filename_collision_is_rejected_before_download(tmp_path):
    assert _safe_ticker_filename("BRK.B") == "BRK_B"
    assert _safe_ticker_filename("BRK/B") == "BRK_B"
    with pytest.raises(ValueError, match="collision"):
        _download_stock_data(["BRK.B", "BRK/B"], cache_path=tmp_path)


# ---------------------------------------------------------------------------
# Synthetic generators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "generator", [generate_multi_store_data, generate_hierarchical_products]
)
def test_synthetic_generators_do_not_mutate_global_rng(generator):
    np.random.seed(0)
    expected = np.random.rand()
    np.random.seed(0)
    generator(seed=42)
    assert np.random.rand() == expected


def test_synthetic_generators_do_not_mutate_global_rng_when_seed_none():
    np.random.seed(0)
    expected = np.random.rand()
    np.random.seed(0)
    generate_multi_store_data(seed=None)
    generate_hierarchical_products(seed=None)
    assert np.random.rand() == expected


def test_multi_store_weekly_uses_calendar_day_periods():
    df, params = generate_multi_store_data(freq="W", seed=42)
    p = next(param for param in params if param["name"] == "store_central")
    frame = df[df["series"] == p["name"]].reset_index(drop=True)
    t_days = ((frame["ds"] - frame["ds"].iloc[0]) / pd.Timedelta(days=1)).to_numpy()
    residual = frame["y"].to_numpy() - (
        p["trend_intercept"] + p["trend_slope"] * t_days / 365.0
    )
    residual = residual - residual.mean()
    corr_year = np.corrcoef(residual[:-52], residual[52:])[0, 1]
    corr_half = np.corrcoef(residual[:-26], residual[26:])[0, 1]
    assert corr_year > 0.8
    assert corr_half < -0.5


def test_hierarchical_weekly_uses_calendar_day_periods():
    df, params = generate_hierarchical_products(freq="W", seed=42)
    name = "summer_1"
    p = params[name]
    frame = df[df["series"] == name].reset_index(drop=True)
    t_days = ((frame["ds"] - frame["ds"].iloc[0]) / pd.Timedelta(days=1)).to_numpy()
    t = t_days / t_days[-1]
    changepoints = np.linspace(0, 0.8, len(p["delta"]))
    A = (t[:, None] > changepoints).astype(float)
    growth = p["k"] + A @ p["delta"]
    gamma = -changepoints * p["delta"]
    offset = p["m"] + A @ gamma
    trend = growth * t + offset
    residual = frame["y"].to_numpy() - trend
    residual = residual - residual.mean()
    corr_year = np.corrcoef(residual[:-52], residual[52:])[0, 1]
    corr_half = np.corrcoef(residual[:-26], residual[26:])[0, 1]
    assert corr_year > 0.8
    assert corr_half < -0.5
