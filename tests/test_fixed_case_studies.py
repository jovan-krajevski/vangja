"""Tests for the fixed_case_studies infrastructure.

Covers the pieces of the revised protocol implemented in
``fixed_case_studies/common.py`` and the two study runners:

- primary metric (Relative MAE vs persistence) and its aggregate;
- context-series exclusion from target metrics;
- denominator-threshold handling;
- two-way block bootstrap for the paired comparison;
- freeze check on the confirmation origins file;
- one end-to-end stocks cell with a synthetic offline cache;
- one end-to-end smart-home cell with mocked loaders.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies import baselines, common  # noqa: E402
from fixed_case_studies.stocks import config as stock_cfg  # noqa: E402
from fixed_case_studies.smart_home import config as home_cfg  # noqa: E402


# ---------------------------------------------------------------------------
# common.py
# ---------------------------------------------------------------------------


class TestRelativeMAEAggregation:
    def _unit_df(self):
        return pd.DataFrame(
            {
                "series": ["A", "B", "C", "D"],
                "origin": ["o1"] * 4,
                "config": "main",
                "stage": "confirmation",
                "rel_mae": [0.8, 1.2, 0.9, np.nan],
                "excluded": [False, False, False, True],
                "mae": [1.0, 2.0, 3.0, 4.0],
            }
        )

    def test_aggregate_median_and_prop_below_1(self):
        agg = common.aggregate_rel_mae(self._unit_df())
        assert agg["median"] == pytest.approx(0.9)
        assert agg["mean"] == pytest.approx((0.8 + 1.2 + 0.9) / 3)
        assert agg["prop_below_1"] == pytest.approx(2 / 3)
        assert agg["n_units"] == 3
        assert agg["n_excluded"] == 1

    def test_aggregate_all_excluded(self):
        df = self._unit_df()
        df["rel_mae"] = np.nan
        df["excluded"] = True
        agg = common.aggregate_rel_mae(df)
        assert agg["median"] is None
        assert agg["n_units"] == 0


class TestPairedComparison:
    def _paired(self, rng):
        n_series, n_origins = 6, 8
        origins = pd.date_range("2023-01-01", periods=n_origins, freq="MS")
        rows = []
        for s in range(n_series):
            for o in origins:
                base = rng.normal(1.0, 0.1)
                rows.append(
                    {
                        "series": f"S{s}",
                        "origin": o.strftime("%Y-%m-%d"),
                        "rel_mae": base - 0.1,
                        "config": "main",
                    }
                )
                rows.append(
                    {
                        "series": f"S{s}",
                        "origin": o.strftime("%Y-%m-%d"),
                        "rel_mae": base,
                        "config": "no_transfer",
                    }
                )
        return pd.DataFrame(rows)

    def test_paired_differences_and_bootstrap(self):
        rng = np.random.default_rng(0)
        units = self._paired(rng)
        paired, summary = common.paired_transfer_comparison(
            units, "main", "no_transfer"
        )
        assert len(paired) == 48
        assert np.allclose(paired["diff_rel_mae"], -0.1)
        assert summary["n_paired_units"] == 48
        assert summary["prop_units_transfer_better"] == pytest.approx(1.0)
        assert summary["negative_transfer_rate"] == pytest.approx(0.0)
        assert "ci_2p5" in summary and "ci_97p5" in summary

    def test_missing_config_handled(self):
        units = pd.DataFrame(
            {"series": ["A"], "origin": ["o1"], "config": ["main"], "rel_mae": [1.0]}
        )
        paired, summary = common.paired_transfer_comparison(
            units, "main", "no_transfer"
        )
        assert paired.empty
        assert summary["n_paired_units"] == 0


class TestFreezeCheck:
    def test_ok_and_tampered(self, tmp_path):
        proto = tmp_path / "protocol"
        proto.mkdir()
        csv = proto / "CONFIRMATION_ORIGINS.csv"
        csv.write_text("origin,horizon_days\n2023-01-01,365\n")
        (proto / "CONFIRMATION_ORIGINS.sha256").write_text(
            common.sha256_bytes(csv.read_text().encode()) + "\n"
        )
        df = common.load_confirmation_origins(proto)
        assert len(df) == 1

        csv.write_text("origin,horizon_days\n2023-02-01,365\n")
        with pytest.raises(RuntimeError, match="hash mismatch"):
            common.load_confirmation_origins(proto)


class TestContextExclusion:
    def test_context_series_not_scored(self, tmp_path):
        # Build a minimal fake model object with the attributes unit_metrics
        # needs, including a context series as a group.
        class FakeModel:
            y_scale_params = {"scaler": "maxabs", "y_min": 0.0, "y_max": 10.0}
            groups_ = {0: "AAPL", 1: "^GSPC"}
            data = pd.DataFrame(
                {
                    "series": ["AAPL"] * 3 + ["^GSPC"] * 3,
                    "y": [0.5, 0.6, 0.7, 0.5, 0.5, 0.5],
                }
            )

        test = pd.DataFrame(
            {
                "ds": pd.date_range("2020-01-01", periods=3).tolist() * 2,
                "y": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
                "series": ["AAPL"] * 3 + ["^GSPC"] * 3,
            }
        )
        future = pd.DataFrame(
            {
                "ds": pd.date_range("2020-01-01", periods=3).tolist() * 2,
                "yhat_0": [1.1, 2.1, 3.1, 11.0, 21.0, 31.0],
                "yhat_1": [11.0, 21.0, 31.0, 11.0, 21.0, 31.0],
            }
        )
        units = common.unit_metrics(
            FakeModel(), test, future, origin="o", config="main", stage="s"
        )
        assert set(units["series"]) == {"AAPL"}
        assert "^GSPC" not in set(units["series"])


class TestDenominatorRule:
    def test_near_zero_persistence_excluded(self, tmp_path):
        class FakeModel:
            y_scale_params = {"scaler": "maxabs", "y_min": 0.0, "y_max": 1.0}
            groups_ = {0: "A"}
            data = pd.DataFrame({"series": ["A"] * 4, "y": [0.0, 0.0, 0.0, 1e-4]})

        test = pd.DataFrame(
            {
                "ds": pd.date_range("2020-01-01", periods=4),
                "y": [1e-6, -1e-6, 0.0, 1e-4],
                "series": "A",
            }
        )
        future = pd.DataFrame(
            {
                "ds": pd.date_range("2020-01-01", periods=4),
                "yhat_0": [2e-6, 2e-6, 2e-6, 2e-4],
            }
        )
        units = common.unit_metrics(
            FakeModel(), test, future, origin="o", config="main", stage="s"
        )
        assert len(units) == 1
        assert bool(units["excluded"].iloc[0]) is True
        assert np.isnan(units["rel_mae"].iloc[0])


# ---------------------------------------------------------------------------
# Stocks runner: one offline end-to-end cell
# ---------------------------------------------------------------------------


def _synthetic_ticker_cache(cache: Path, tickers, start="2012-10-01", periods=120):
    rng = np.random.default_rng(0)
    frames = []
    for t in tickers:
        dates = pd.bdate_range(start, periods=periods)
        base = {"^GSPC": 1500.0}.get(t, 100.0)
        y = base + 0.1 * np.arange(periods) + rng.normal(0, 1, periods)
        frames.append(
            pd.DataFrame(
                {
                    "ds": dates,
                    "ticker": t,
                    "Open": y,
                    "High": y + 1,
                    "Low": y - 1,
                    "Close": y + 0.2,
                    "Volume": 1e6,
                    "typical_price": (y + y + 1 + y - 1 + y + 0.2) / 4,
                }
            )
        )
    for df in frames:
        t = df["ticker"].iloc[0]
        df.to_csv(cache / f"{t.replace('^', '_')}.csv", index=False)


def test_stocks_run_cell_offline(monkeypatch, tmp_path):
    """One development cell runs end-to-end with a synthetic offline cache."""
    from fixed_case_studies.stocks import runner as stock_runner

    cache = tmp_path / "tickers"
    cache.mkdir()
    tickers = ["AAA", "BBB", "CCC"]
    _synthetic_ticker_cache(cache, tickers + ["^GSPC"], periods=400)
    monkeypatch.setattr(stock_runner, "TICKERS_PATH", cache)
    monkeypatch.setattr(stock_runner, "RESULTS_ROOT", tmp_path / "results")

    unit_df = stock_runner.run_cell(
        stock_cfg.CONFIGS["main"],
        "2013-01-01",
        "development",
        tickers,
        seed=42,
        source_method="advi",
        out_dir=tmp_path / "results" / "development",
    )
    assert set(unit_df["series"]) == set(tickers)
    assert {"rel_mae", "mae", "mape", "excluded"} <= set(unit_df.columns)
    assert (tmp_path / "results" / "development").glob("manifest_*.json")
    assert (tmp_path / "results" / "development").glob("units_*.csv")
    assert (tmp_path / "results" / "development").glob("forecasts_*.csv")


def test_stocks_run_cell_does_not_materialize_dense_inverse_hessian(
    monkeypatch, tmp_path
):
    """The individual-pooling MAP fit keeps the optimizer diagnostics small.

    Before the fix, pymc_extras converted L-BFGS-B's n-by-n LinearOperator
    ``hess_inv`` into a dense matrix; at the full-universe parameter count
    (n ~ 18k) that conversion is >5 GB and OOM-killed the run.
    """
    import json

    from fixed_case_studies.stocks import runner as stock_runner

    cache = tmp_path / "tickers"
    cache.mkdir()
    tickers = ["AAA", "BBB", "CCC"]
    _synthetic_ticker_cache(cache, tickers + ["^GSPC"], periods=400)
    monkeypatch.setattr(stock_runner, "TICKERS_PATH", cache)
    monkeypatch.setattr(stock_runner, "RESULTS_ROOT", tmp_path / "results")

    out_dir = tmp_path / "results" / "development"
    stock_runner.run_cell(
        stock_cfg.CONFIGS["transfer_only"],
        "2013-01-01",
        "development",
        tickers,
        seed=42,
        source_method="advi",
        out_dir=out_dir,
    )

    manifest = json.loads(next(out_dir.glob("manifest_*.json")).read_text())
    diagnostics = manifest["fit_info"]["map_diagnostics"]
    assert diagnostics is not None
    assert "hess_inv_shape" not in diagnostics
    assert "hess_inv_l2" not in diagnostics
    # The convergence diagnostics that remain are the meaningful ones.
    assert diagnostics["x_shape"][0] > 0
    assert "jac_l2" in diagnostics
    assert "success" in diagnostics


def test_release_fit_memory_calls_gc_jax_and_trim(monkeypatch):
    """The release hook drops Python garbage, JAX executables and arenas."""
    import gc

    calls: list[str] = []
    monkeypatch.setattr(gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(
        common, "_clear_jax_caches", lambda: calls.append("jax")
    )
    monkeypatch.setattr(common, "_malloc_trim", lambda: calls.append("trim"))

    common.release_fit_memory()

    assert calls == ["gc", "jax", "trim"]


def _fake_cell_dependencies(monkeypatch, *, fail_fit: bool):
    """Replace the expensive parts of a stocks cell with fakes."""
    from types import SimpleNamespace

    from fixed_case_studies.stocks import runner as stock_runner

    frames = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    monkeypatch.setattr(
        stock_runner, "load_origin_data", lambda *a, **k: (*frames, {})
    )
    monkeypatch.setattr(
        stock_runner, "rescale_dataset", lambda train, test_a, test_b: (test_a, test_b)
    )
    monkeypatch.setattr(
        stock_runner,
        "load_or_fit_source",
        lambda *a, **k: SimpleNamespace(trace=None, t_scale_params={}),
    )

    class _Model:
        random_seed = 42
        fit_info: dict = {}

        def predict(self, horizon):
            return pd.DataFrame()

    def _fit_target(*a, **k):
        if fail_fit:
            raise RuntimeError("fit exploded")
        return _Model()

    monkeypatch.setattr(stock_runner, "fit_target", _fit_target)
    monkeypatch.setattr(
        common, "unit_metrics", lambda *a, **k: pd.DataFrame({"series": ["AAA"]})
    )
    monkeypatch.setattr(common, "record_artifact", lambda *a, **k: {})
    monkeypatch.setattr(common, "record_failure", lambda *a, **k: None)
    monkeypatch.setattr(common, "progress_tick", lambda *a, **k: 1)
    return stock_runner


def test_stocks_run_cell_releases_fit_memory(monkeypatch, tmp_path):
    """Every fitted stocks cell releases the previous fit's memory."""
    runner = _fake_cell_dependencies(monkeypatch, fail_fit=False)
    calls: list[str] = []
    monkeypatch.setattr(common, "release_fit_memory", lambda: calls.append("x"))

    runner.run_cell(
        stock_cfg.CONFIGS["main"],
        "2013-01-01",
        "development",
        ["AAA"],
        seed=42,
        source_method="advi",
        out_dir=tmp_path / "development",
    )

    assert calls == ["x"]


def test_stocks_run_cell_releases_memory_after_failed_fit(monkeypatch, tmp_path):
    """A failed fit must not leak its partial model into the next cell."""
    runner = _fake_cell_dependencies(monkeypatch, fail_fit=True)
    calls: list[str] = []
    monkeypatch.setattr(common, "release_fit_memory", lambda: calls.append("x"))

    with pytest.raises(RuntimeError, match="fit exploded"):
        runner.run_cell(
            stock_cfg.CONFIGS["main"],
            "2013-01-01",
            "development",
            ["AAA"],
            seed=42,
            source_method="advi",
            out_dir=tmp_path / "development",
        )

    assert calls == ["x"]


def test_stocks_universe_rule_is_members_at_origin(tmp_path):
    """The frozen universe rule for confirmation origins (config-level)."""
    assert stock_cfg.CONFIGS["main"].name == "main"
    assert stock_cfg.MAIN_MATRIX[0] == "main"
    assert "no_transfer" in stock_cfg.MAIN_MATRIX
    assert "target_only" in stock_cfg.MAIN_MATRIX
    # The ablation list stays small by design (no grid).
    assert len(stock_cfg.MAIN_MATRIX) <= 8


# ---------------------------------------------------------------------------
# Smart-home runner: one offline end-to-end cell
# ---------------------------------------------------------------------------


def test_smart_home_run_cell_offline(monkeypatch, tmp_path):
    """One retrospective smart-home cell with mocked loaders and a fast
    ADVI temperature fit."""
    from fixed_case_studies.smart_home import runner as home_runner
    from fixed_case_studies.smart_home import config as home_config

    rng = np.random.default_rng(0)
    dates = pd.date_range("2016-01-01", "2016-12-16")
    sh = pd.concat(
        [
            pd.DataFrame(
                {
                    "ds": dates,
                    "y": 1.0
                    + 0.5 * np.sin(2 * np.pi * np.arange(len(dates)) / 7)
                    + 0.05 * rng.standard_normal(len(dates)),
                    "series": name,
                }
            )
            for name in home_cfg.SMART_HOME_COLUMNS
        ],
        ignore_index=True,
    )
    temp_dates = pd.date_range("2013-01-01", "2016-03-31")
    temp = pd.DataFrame(
        {
            "ds": temp_dates,
            "y": 10 + 12 * np.sin(2 * np.pi * np.arange(len(temp_dates)) / 365.25),
            "series": home_cfg.TEMP_CITY,
        }
    )

    monkeypatch.setattr(
        "vangja.datasets.load_smart_home_readings",
        lambda column=None, freq=None: sh.copy(),
    )
    monkeypatch.setattr(
        "vangja.datasets.load_kaggle_temperature",
        lambda city=None, start_date=None, end_date=None, freq=None: temp[
            (temp["ds"] >= pd.Timestamp(start_date))
            & (temp["ds"] <= pd.Timestamp(end_date))
        ].copy(),
    )
    monkeypatch.setattr(home_runner, "RESULTS_ROOT", tmp_path / "results")

    # Fast temperature fit for the test (the real pipeline uses NUTS).
    def fast_temp_fit(temp_train, scaler, seed, progressbar):
        from vangja import FlatTrend, FourierSeasonality

        m = FlatTrend(intercept_mean=0.5, intercept_sd=0.1) + FourierSeasonality(
            period=365.25, series_order=5, beta_sd=1.5
        )
        m.fit(
            temp_train,
            scaler=scaler,
            method="advi",
            n=200,
            samples=200,
            random_seed=seed,
            progressbar=False,
        )
        return m

    monkeypatch.setattr(home_runner, "fit_temp_model", fast_temp_fit)

    split = {
        "train_start": "2016-01-01",
        "train_end": home_cfg.PRIMARY_TRAIN_CUTOFF,
        "label": "primary",
        "horizon": home_cfg.HORIZON_DAYS,
    }
    unit_df = home_runner.run_cell(
        home_cfg.CONFIGS["main"],
        split,
        seed=42,
        out_dir=tmp_path / "results" / "main",
    )
    assert set(unit_df["series"]) == set(home_cfg.SMART_HOME_COLUMNS)
    assert set(unit_df["origin"]) == {"primary"}
    assert {"rel_mae", "excluded"} <= set(unit_df.columns)


# ---------------------------------------------------------------------------
# Classical baselines (fixed_case_studies/baselines.py)
# ---------------------------------------------------------------------------


class TestBaselineModels:
    def _series(self, n=40, trend=0.1, period=7, seed=0):
        rng = np.random.default_rng(seed)
        t = np.arange(n)
        y = 5 + trend * t + np.sin(2 * np.pi * t / period) + rng.normal(0, 0.1, n)
        return y

    def test_persistence_and_drift_shapes(self):
        y = self._series()
        assert baselines.persistence(y, 10).shape == (10,)
        assert np.allclose(baselines.persistence(y, 10), y[-1])
        d = baselines.drift(y, 10)
        assert d.shape == (10,)
        slope = (y[-1] - y[0]) / (len(y) - 1)
        assert d[0] == pytest.approx(y[-1] + slope)
        # Short-series guards never raise.
        assert np.all(np.isfinite(baselines.drift(np.array([3.0]), 5)))
        # Empty series -> NaN persistence (defensive; callers skip empties).
        assert np.all(np.isnan(baselines.persistence(np.array([]), 3)))

    def test_seasonal_naive(self):
        y = self._series(period=7)
        f = baselines.seasonal_naive(y, 20, 7)
        assert f.shape == (20,)
        assert np.allclose(f[:7], y[-7:])
        assert np.allclose(f[7:14], y[-7:])
        # Too-short series falls back to persistence (last of the *given* window).
        assert np.allclose(baselines.seasonal_naive(y[:3], 5, 7), y[2])

    def test_rolling_and_global_mean(self):
        y = self._series()
        r = baselines.rolling_mean(y, 8, 7)
        assert np.allclose(r, y[-7:].mean())
        g = baselines.global_mean(y, 8)
        assert np.allclose(g, y.mean())

    def test_arima_and_hw_forecast(self):
        if baselines.ARIMA is None:
            pytest.skip("statsmodels not installed")
        y = self._series(n=60, period=7)
        for f in (
            baselines.fit_arima(y, 10, order=(1, 1, 1)),
            baselines.fit_arima_best(y, 10, seasonal_period=7),
            baselines.fit_holt_winters(y, 10, seasonal_periods=7),
            baselines.fit_holt_winters(y, 10, seasonal_periods=7, seasonal="mul"),
        ):
            assert f.shape == (10,)
            assert np.all(np.isfinite(f))


class TestBaselineUnitMetrics:
    def _frames(self, n_train=30, n_test=7):
        ds = pd.date_range("2020-01-01", periods=n_train + n_test, freq="D")
        train = pd.DataFrame(
            {"ds": ds[:n_train], "y": np.arange(n_train, dtype=float), "series": "s"}
        )
        test = pd.DataFrame(
            {
                "ds": ds[n_train:],
                "y": np.arange(n_train, n_train + n_test, dtype=float),
                "series": "s",
            }
        )
        # persistence forecast: last training value on the test dates
        yhat = pd.DataFrame(
            {"ds": test["ds"], "series": "s", "yhat": float(train["y"].iloc[-1])}
        )
        return train, test, yhat

    def test_schema_matches_unit_metrics(self):
        train, test, yhat = self._frames()
        df = common.baseline_unit_metrics(
            train,
            test,
            yhat,
            origin="o1",
            baseline="persistence",
            stage="retrospective",
            scale_mode="minmax_individual",
        )
        assert set(df.columns) == {
            "series",
            "origin",
            "config",
            "stage",
            "n",
            "mae",
            "rmse",
            "mape",
            "mae_scaled",
            "persistence_mae_scaled",
            "rel_mae",
            "excluded",
            "seed",
        }
        assert len(df) == 1
        assert df["config"].iloc[0] == "persistence"
        # Persistence baseline -> relative MAE exactly 1 in scaled space.
        assert df["rel_mae"].iloc[0] == pytest.approx(1.0, abs=1e-9)
        assert not df["excluded"].iloc[0]

    def test_excludes_context_series(self):
        train, test, yhat = self._frames()
        train = pd.concat([train, train.assign(series="source")], ignore_index=True)
        test = pd.concat([test, test.assign(series="source")], ignore_index=True)
        yhat = pd.concat([yhat, yhat.assign(series="source")], ignore_index=True)
        df = common.baseline_unit_metrics(
            train,
            test,
            yhat,
            origin="o1",
            baseline="p",
            stage="retrospective",
            scale_mode="minmax_individual",
        )
        assert set(df["series"]) == {"s"}

    def test_near_zero_persistence_excluded(self):
        train, test, yhat = self._frames()
        # Make the series flat -> persistence MAE in scaled space ~ 0 < eps.
        train["y"] = 1.0
        test["y"] = 1.0 + 1e-9
        yhat["yhat"] = 1.0
        df = common.baseline_unit_metrics(
            train,
            test,
            yhat,
            origin="o1",
            baseline="p",
            stage="retrospective",
            scale_mode="minmax_individual",
        )
        assert df["excluded"].iloc[0]
        assert np.isnan(df["rel_mae"].iloc[0])

    def test_maxabs_complete_scale_mode(self):
        train, test, yhat = self._frames()
        df = common.baseline_unit_metrics(
            train,
            test,
            yhat,
            origin="o1",
            baseline="p",
            stage="confirmation",
            scale_mode="maxabs_complete",
        )
        y_max = float(np.abs(train["y"]).max())
        # yhat == persistence in scaled space -> rel MAE == 1.
        assert df["rel_mae"].iloc[0] == pytest.approx(1.0, abs=1e-9)
        assert df["mae_scaled"].iloc[0] == pytest.approx(
            np.abs(test["y"].values - train["y"].iloc[-1]).mean() / y_max
        )


class TestBaselineEvaluate:
    def test_evaluate_baselines_and_checkpoint(self, tmp_path):
        n_train, n_test = 30, 7
        ds = pd.date_range("2020-01-01", periods=n_train + n_test, freq="D")
        train = pd.DataFrame(
            {"ds": ds[:n_train], "y": np.arange(n_train, dtype=float), "series": "s"}
        )
        test = pd.DataFrame(
            {
                "ds": ds[n_train:],
                "y": np.arange(n_train, n_train + n_test, dtype=float),
                "series": "s",
            }
        )
        specs = [
            ("persistence", "Persistence", baselines.persistence),
            ("drift", "Drift", baselines.drift),
            (
                "snaive_7",
                "Seasonal naive (7d)",
                lambda y, h: baselines.seasonal_naive(y, h, 7),
            ),
        ]
        unit_df, forecasts_df, elapsed = baselines.evaluate_baselines(
            train,
            test,
            specs,
            origin="o1",
            stage="retrospective",
            scale_mode="minmax_individual",
        )
        assert len(unit_df) == 3  # 3 baselines x 1 series
        assert set(unit_df["config"]) == {"persistence", "drift", "snaive_7"}
        assert set(forecasts_df["baseline"]) == {"persistence", "drift", "snaive_7"}
        assert set(elapsed) == {"persistence", "drift", "snaive_7"}

        # Checkpointing: second call loads instead of recomputing.
        unit2 = baselines.run_baselines_origin(
            train,
            test,
            specs,
            origin="o1",
            stage="retrospective",
            scale_mode="minmax_individual",
            study="test",
            out_dir=tmp_path,
        )
        assert len(unit2) == 3
        manifest = common.load_json(tmp_path / "manifest_baselines__o1__seed42.json")
        assert manifest["study"] == "test"
        assert manifest["n_units"] == 3


def test_record_artifact_appends_the_horizon_tag_suffix(tmp_path):
    """The artifact tag must carry ``__h<horizon>`` so the cell cache can find it.

    Red before the fix: ``run_cell`` looked for ``manifest_<tag>__h30.json``
    while ``record_artifact`` wrote ``manifest_<tag>.json``, so a
    ``--horizon-days`` smoke cell was refit on every resume.
    """

    class _Model:
        random_seed = 42

    units = pd.DataFrame(
        [
            {
                "series": "AAA",
                "origin": "2023-01-01",
                "config": "seasonal_reg_on",
                "stage": "confirmation",
                "rel_mae": 1.0,
                "excluded": False,
            }
        ]
    )
    common.record_artifact(
        tmp_path,
        study="stocks",
        stage="confirmation",
        origin="2023-01-01",
        config="seasonal_reg_on",
        model=_Model(),
        unit_df=units,
        future_df=pd.DataFrame({"ds": [1], "yhat": [1.0]}),
        tag_suffix="__h30",
    )

    for name in (
        "manifest_seasonal_reg_on__2023-01-01__seed42__h30.json",
        "units_seasonal_reg_on__2023-01-01__seed42__h30.csv",
        "forecasts_seasonal_reg_on__2023-01-01__seed42__h30.csv",
    ):
        assert (tmp_path / name).exists(), name


def test_stocks_run_cell_reuses_a_horizon_tagged_cell(monkeypatch, tmp_path):
    """A second --horizon-days run must return the cached cell, never refit."""
    from fixed_case_studies.stocks import runner as stock_runner

    out = tmp_path / "confirmation"
    out.mkdir()
    tag = "seasonal_reg_on__2023-01-01__seed42__h30"
    pd.DataFrame(
        [
            {
                "series": "AAA",
                "origin": "2023-01-01",
                "config": "seasonal_reg_on",
                "stage": "confirmation",
                "rel_mae": 1.25,
            }
        ]
    ).to_csv(out / f"units_{tag}.csv", index=False)
    (out / f"manifest_{tag}.json").write_text("{}")

    def _must_not_fit(*args, **kwargs):
        raise AssertionError("a fully cached horizon-tagged cell must not refit")

    monkeypatch.setattr(stock_runner, "load_origin_data", _must_not_fit)
    got = stock_runner.run_cell(
        stock_cfg.CONFIGS["seasonal_reg_on"],
        "2023-01-01",
        "confirmation",
        ["AAA"],
        seed=42,
        source_method="nuts",
        out_dir=out,
        horizon_days=30,
    )

    assert got["rel_mae"].tolist() == [1.25]


def test_map_multistart_plan_covers_the_frozen_panel():
    """P1-2 (T-024): the diagnostics plan is the frozen 4 x 24 x 5 panel.

    Planning only — no cell is fitted here and no configuration is ranked.
    """
    import importlib

    stage = importlib.import_module("fixed_case_studies.stocks.08_map_multistart")
    plan = stage.build_plan(starts=5)

    assert plan["n_cells"] == 96
    assert plan["configs"] == list(stage.CONFIRMATION_CONFIGS)
    assert {cell["config"] for cell in plan["cells"]} == set(stage.CONFIRMATION_CONFIGS)
    assert len({cell["origin"] for cell in plan["cells"]}) == 24
    assert all(len(cell["starts"]) == 5 for cell in plan["cells"])
