"""Regression tests for the core time_series/types audit fixes."""

from __future__ import annotations

import warnings
from typing import get_args

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from vangja import FlatTrend, FourierSeasonality, LinearTrend
from vangja.types import FreqStr


def _daily_data(n=30, y=None):
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    if y is None:
        y = np.linspace(1.0, 5.0, n)
    return pd.DataFrame({"ds": dates, "y": y, "series": "s"})


def _fake_trace():
    return az.from_dict(
        {
            "posterior": {
                "ft_0 - intercept": np.ones((1, 4)) * 0.5,
                "sigma": np.ones((1, 4)) * 0.2,
            }
        }
    )


class TestMakeFutureFrame:
    @pytest.mark.parametrize(
        "freq, expected_delta",
        [
            ("D", pd.Timedelta(days=1)),
            ("h", pd.Timedelta(hours=1)),
            ("W", pd.Timedelta(days=7)),
        ],
    )
    def test_future_steps_follow_frequency(self, freq, expected_delta):
        model = FlatTrend()
        model.fit(_daily_data(), method="mapx", random_seed=1, progressbar=False)
        future = model._make_future_df(3, freq=freq)
        ds_max = pd.Timestamp(model.t_scale_params["ds_max"])
        after = future[future["ds"] > ds_max]["ds"].tolist()
        assert len(after) == 3
        deltas = pd.Series(after).diff().dropna().tolist()
        assert all(d == expected_delta for d in deltas)

    def test_business_day_frequency_skips_weekends(self):
        model = FlatTrend()
        model.fit(_daily_data(), method="mapx", random_seed=1, progressbar=False)
        future = model._make_future_df(3, freq="B")
        ds_max = pd.Timestamp(model.t_scale_params["ds_max"])
        after = future[future["ds"] > ds_max]["ds"]
        assert len(after) == 3
        assert all(ts.weekday() < 5 for ts in after)

    def test_month_end_frequency_returns_future_months(self):
        model = FlatTrend()
        model.fit(_daily_data(), method="mapx", random_seed=1, progressbar=False)
        future = model._make_future_df(2, freq="ME")
        ds_max = pd.Timestamp(model.t_scale_params["ds_max"])
        assert (future["ds"] > ds_max).sum() == 2

    def test_invalid_frequency_raises_clear_value_error(self):
        model = FlatTrend()
        model.fit(_daily_data(), method="mapx", random_seed=1, progressbar=False)
        with pytest.raises(ValueError, match="Unsupported pandas frequency"):
            model._make_future_df(2, freq="not-a-freq")

    def test_horizon_validation(self):
        model = FlatTrend()
        model.fit(_daily_data(), method="mapx", random_seed=1, progressbar=False)
        with pytest.raises(ValueError, match="horizon"):
            model._make_future_df(-1)
        with pytest.raises(TypeError, match="integer"):
            model._make_future_df(1.5)

    def test_daily_historical_grid_fills_disjoint_series_gap(self):
        d1 = pd.date_range("2020-01-01", periods=10, freq="D")
        d2 = pd.date_range("2020-02-01", periods=10, freq="D")
        data = pd.concat(
            [
                pd.DataFrame({"ds": d1, "y": np.arange(10.0), "series": "a"}),
                pd.DataFrame({"ds": d2, "y": np.arange(10.0), "series": "b"}),
            ],
            ignore_index=True,
        )
        model = FlatTrend(pool_type="individual")
        model.fit(data, method="mapx", random_seed=1, progressbar=False)
        future = model._make_future_df(0, freq="D")
        dates = pd.DatetimeIndex(future["ds"])
        assert pd.Timestamp("2020-01-15") in dates
        assert len(dates) == 41

    def test_all_freqstr_members_construct_future(self):
        model = FlatTrend()
        model.fit(_daily_data(), method="mapx", random_seed=1, progressbar=False)
        for freq in get_args(FreqStr):
            future = model._make_future_df(1, freq=freq)
            assert len(future) > 1


class TestPredictComponentColumns:
    def test_component_columns_consistent_scaled_units(self):
        data = _daily_data(60, y=100.0 + 5.0 * np.sin(np.arange(60) / 5.0))
        model = FlatTrend() + FourierSeasonality(7, 1)
        model.fit(data, method="mapx", random_seed=1, progressbar=False)
        future = model.predict(horizon=7)
        scale = model.y_scale_params["y_max"] - model.y_scale_params["y_min"]
        # yhat is inverse scaled to original units; leaf columns stay scaled.
        assert future["yhat_0"].max() > 50
        for col in future.columns:
            if col.startswith(("ft_", "fs_", "lt_", "uc_", "nc_", "bc_")):
                assert np.nanmax(np.abs(future[col])) <= 2 * scale

    def test_predict_uncertainty_component_columns_match_scaled_contract(self):
        data = _daily_data(40, y=100.0 + np.sin(np.arange(40) / 4.0))
        model = FlatTrend() + FourierSeasonality(7, 1)
        model.fit(data, method="mapx", random_seed=1, progressbar=False)
        future = model.predict_uncertainty(horizon=5, random_seed=1)
        scale = model.y_scale_params["y_max"] - model.y_scale_params["y_min"]
        ft_col = "ft_0_0"
        assert ft_col in future
        assert np.nanmax(np.abs(future[ft_col])) <= 2 * scale
        assert future["yhat_0"].max() > 50


class TestFitSeedingAndMetadata:
    def test_generator_seed_is_resolved_and_reproducible_mapx(self):
        data = _daily_data()
        model_a = FlatTrend()
        returned_a = model_a.fit(
            data,
            method="mapx",
            random_seed=np.random.default_rng(42),
            progressbar=False,
        )
        assert returned_a is model_a.fit_info
        seed = model_a.fit_info["random_seed"]
        assert isinstance(seed, int)
        model_b = FlatTrend()
        model_b.fit(data, method="mapx", random_seed=seed, progressbar=False)
        for key in model_a.map_approx:
            np.testing.assert_allclose(
                np.asarray(model_a.map_approx[key]),
                np.asarray(model_b.map_approx[key]),
                rtol=1e-6,
                atol=1e-6,
            )

    def test_generator_seed_works_for_advi(self):
        model = FlatTrend()
        model.fit(
            _daily_data(),
            method="advi",
            n=200,
            samples=50,
            random_seed=np.random.default_rng(7),
            progressbar=False,
        )
        assert isinstance(model.fit_info["random_seed"], int)
        assert model.trace is not None

    def test_generator_seed_passed_as_int_to_sampler(self):
        trace = _fake_trace()
        with pytest.MonkeyPatch.context() as mp:
            captured = {}

            def fake_sample(*args, **kwargs):
                captured.update(kwargs)
                return trace

            mp.setattr("vangja.time_series.pm.sample", fake_sample)
            model = FlatTrend()
            model.fit(
                _daily_data(),
                method="nuts",
                samples=4,
                tune=4,
                chains=1,
                cores=1,
                random_seed=np.random.default_rng(123),
                progressbar=False,
            )
        assert isinstance(model.fit_info["random_seed"], int)
        assert captured["random_seed"] == model.fit_info["random_seed"]

    def test_fit_info_records_reproduction_settings(self):
        model = FlatTrend()
        model.fit(_daily_data(), method="mapx", random_seed=3, progressbar=False)
        info = model.fit_info
        for key in (
            "scaler",
            "scale_mode",
            "t_scale_params",
            "optimization_method",
            "maxiter",
            "samples",
            "tune",
            "chains",
            "nuts_sampler",
            "sigma_sd",
            "sigma_pool_type",
            "sigma_shrinkage_strength",
            "n_dropped_rows",
            "fit_started_at",
        ):
            assert key in info
        assert info["fit_started_at"].endswith("+00:00")

    def test_method_map_returns_inferencedata_and_diagnostics_without_warning(self):
        model = FlatTrend()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            returned = model.fit(
                _daily_data(), method="map", random_seed=5, progressbar=False
            )
        assert returned is model.fit_info
        assert "ft_0 - intercept" in model.map_approx
        assert "sigma_log__" not in model.map_approx
        assert model.fit_info["map_diagnostics"] is not None
        assert not any(
            issubclass(w.category, FutureWarning) and "find_MAP" in str(w.message)
            for w in caught
        )


class TestInputValidation:
    def test_source_name_collision_raises(self):
        target = _daily_data()
        target["series"] = "source"
        source = _daily_data()[["ds", "y"]]
        model = FlatTrend()
        with pytest.raises(ValueError, match="reserves the series name"):
            model.fit(
                target,
                include_source_in_target=True,
                source_data=source,
                method="mapx",
                progressbar=False,
            )

    def test_source_missing_columns_raises(self):
        model = FlatTrend()
        with pytest.raises(ValueError, match="ds.*y|source_data"):
            model.fit(
                _daily_data(),
                include_source_in_target=True,
                source_data=pd.DataFrame(
                    {"ds": pd.date_range("2020-01-01", periods=3)}
                ),
                method="mapx",
                progressbar=False,
            )

    def test_zero_maxabs_raises_clear_error(self):
        model = FlatTrend()
        with pytest.raises(ValueError, match="maxabs scaling requires"):
            model.fit(_daily_data(y=np.zeros(30)), method="mapx", progressbar=False)

    def test_constant_minmax_raises_clear_error(self):
        model = FlatTrend()
        with pytest.raises(ValueError, match="minmax scaling requires"):
            model.fit(
                _daily_data(y=np.ones(30)),
                scaler="minmax",
                method="mapx",
                progressbar=False,
            )

    def test_all_nan_input_raises_clear_error(self):
        model = FlatTrend()
        with pytest.raises(ValueError, match="No valid rows"):
            model.fit(_daily_data(y=[np.nan] * 30), method="mapx", progressbar=False)

    def test_single_row_raises_clear_error(self):
        model = FlatTrend()
        with pytest.raises(ValueError, match="distinct timestamps"):
            model.fit(_daily_data(n=1), method="mapx", progressbar=False)

    def test_extra_nan_column_does_not_drop_rows(self):
        data = _daily_data()
        data["extra"] = np.nan
        model = FlatTrend()
        model.fit(data, method="mapx", random_seed=1, progressbar=False)
        assert len(model.data) == 30
        assert model.fit_info["n_dropped_rows"] == 0

    def test_invalid_scaler_scale_mode_sigma_pool_type(self):
        with pytest.raises(ValueError, match="scaler"):
            FlatTrend().fit(_daily_data(), scaler="bogus", method="mapx")
        with pytest.raises(ValueError, match="scale_mode"):
            FlatTrend().fit(_daily_data(), scale_mode="bogus", method="mapx")
        with pytest.raises(ValueError, match="sigma_pool_type"):
            FlatTrend().fit(_daily_data(), sigma_pool_type="bogus", method="mapx")

    def test_single_point_group_initvals_finite(self):
        data = pd.concat(
            [
                _daily_data(10),
                pd.DataFrame(
                    {
                        "ds": [pd.Timestamp("2020-01-05")],
                        "y": [3.0],
                        "series": ["short"],
                    }
                ),
            ],
            ignore_index=True,
        )
        model = LinearTrend()
        model._process_data(data, "maxabs", "individual", None)
        initvals = model._get_model_initvals()
        for key, value in initvals.items():
            assert np.isfinite(value), key


class TestUncertaintyFixes:
    def test_mcmc_uncertainty_seed_reproducible_and_seed_sensitive(self):
        data = _daily_data(20)
        model = FlatTrend()
        model.fit(data, method="mapx", random_seed=1, progressbar=False)
        model.method = "nuts"
        model.map_approx = None
        model.trace = _fake_trace()
        a = model.predict_uncertainty(horizon=3, random_seed=11)
        b = model.predict_uncertainty(horizon=3, random_seed=11)
        c = model.predict_uncertainty(horizon=3, random_seed=99)
        pd.testing.assert_frame_equal(
            a[["yhat_lower_0", "yhat_upper_0"]], b[["yhat_lower_0", "yhat_upper_0"]]
        )
        assert not np.allclose(a["yhat_lower_0"], c["yhat_lower_0"])

    def test_map_mean_parameter_count_excludes_noise_sigma(self):
        model = LinearTrend(n_changepoints=2) + FourierSeasonality(7, 1)
        model.fit(_daily_data(30), method="mapx", random_seed=1, progressbar=False)
        # slope + intercept + 2 changepoint deltas + 2 Fourier betas
        assert model._map_mean_parameter_count() == pytest.approx(6.0)

    def test_map_residual_dof_scale_allocates_parameters_by_group_share(self):
        dof, scale = LinearTrend._map_residual_dof_scale(100, 200, 20.0)
        assert dof == pytest.approx(90.0)
        assert scale == pytest.approx(np.sqrt(100.0 / 90.0))
        fallback_dof, fallback_scale = LinearTrend._map_residual_dof_scale(10, 10, None)
        assert fallback_dof == pytest.approx(8.0)
        assert fallback_scale == 1.0
        min_dof, min_scale = LinearTrend._map_residual_dof_scale(5, 5, 100.0)
        assert min_dof == pytest.approx(1.0)
        assert min_scale == pytest.approx(np.sqrt(5.0))

    def test_map_uncertainty_uses_residual_dof_calibration(self, monkeypatch):
        from scipy import stats

        data = _daily_data(30)
        model = LinearTrend(n_changepoints=2) + FourierSeasonality(7, 1)
        model.fit(data, method="mapx", random_seed=1, progressbar=False)
        monkeypatch.setattr(
            model, "_compute_residual_stds", lambda is_individual: {0: 5.0}
        )
        future = model.predict_uncertainty(horizon=2, interval_width=0.95)
        future_rows = future[
            future["ds"] > pd.Timestamp(model.data["ds"].max())
        ].reset_index(drop=True)
        assert len(future_rows) == 2
        group_ds_max = pd.Timestamp(model.data["ds"].max())
        scale = model.y_scale_params["y_max"] - model.y_scale_params["y_min"]
        n_train = len(model.data)
        p_mean = model._map_mean_parameter_count()
        dof = n_train - p_mean
        dof_scale = np.sqrt(n_train / dof)
        z = stats.t.ppf(0.975, dof)
        h_days = (future_rows["ds"] - group_ds_max).dt.days.to_numpy(float)
        expected_half = (
            z
            * max(float(np.asarray(model._get_map_sigma()).reshape(-1)[0]), 5.0)
            * dof_scale
            * np.sqrt(1.0 + h_days / n_train)
            * scale
        )
        observed_half = (future_rows["yhat_upper_0"] - future_rows["yhat_0"]).to_numpy(
            float
        )
        np.testing.assert_allclose(observed_half, expected_half, rtol=1e-10)
        # The residual-dof correction widens the interval relative to the
        # historical n-2 dof / unit-scale formula.
        old_half = (
            stats.t.ppf(0.975, n_train - 2)
            * 5.0
            * np.sqrt(1.0 + h_days / n_train)
            * scale
        )
        assert np.all(observed_half > old_half * 1.05)

    def test_map_residual_failure_warns_and_falls_back_to_group_sigma(
        self, monkeypatch
    ):
        data = pd.concat(
            [
                pd.DataFrame(
                    {
                        "ds": pd.date_range("2020-01-01", periods=20),
                        "y": np.linspace(1, 2, 20),
                        "series": "a",
                    }
                ),
                pd.DataFrame(
                    {
                        "ds": pd.date_range("2020-01-10", periods=10),
                        "y": np.linspace(3, 4, 10),
                        "series": "b",
                    }
                ),
            ],
            ignore_index=True,
        )
        model = FlatTrend(pool_type="individual")
        model.fit(
            data,
            scale_mode="individual",
            method="mapx",
            random_seed=1,
            progressbar=False,
        )
        monkeypatch.setattr(
            model,
            "_compute_residual_stds",
            lambda is_individual: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        with pytest.warns(RuntimeWarning, match="residual calibration failed"):
            future = model.predict_uncertainty(horizon=2)
        assert {"yhat_lower_0", "yhat_lower_1"} <= set(future.columns)


class TestMapResidualPersistenceCorrection:
    def test_ar1_residual_persistence_requires_positive_autocorrelation(self):
        short = LinearTrend._ar1_residual_persistence(np.array([1.0, 2.0]))
        assert short is None
        constant = LinearTrend._ar1_residual_persistence(np.ones(10))
        assert constant is None
        alternating = LinearTrend._ar1_residual_persistence(np.array([1.0, -1.0] * 6))
        assert alternating is None
        residuals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        rho, last = LinearTrend._ar1_residual_persistence(residuals)
        centered = residuals - residuals.mean()
        expected_rho = np.dot(centered[:-1], centered[1:]) / np.sqrt(
            np.dot(centered[:-1], centered[:-1]) * np.dot(centered[1:], centered[1:])
        )
        assert rho == pytest.approx(expected_rho)
        assert last == pytest.approx(centered[-1])

    def test_ar1_residual_persistence_caps_extreme_autocorrelation(self):
        residuals = np.arange(20, dtype=float) ** 2
        rho, _ = LinearTrend._ar1_residual_persistence(residuals)
        assert rho <= 0.95

    def test_training_step_days_uses_median_cadence(self):
        daily = pd.date_range("2020-01-01", periods=5, freq="D")
        assert LinearTrend._training_step_days(daily) == pytest.approx(1.0)
        monthly = pd.date_range("2020-01-01", periods=5, freq="MS")
        assert LinearTrend._training_step_days(monthly) > 27.0

    def test_map_residual_persistence_applies_only_to_future_rows(self, monkeypatch):
        model = FlatTrend()
        model.fit(
            _daily_data(10),
            method="mapx",
            random_seed=1,
            progressbar=False,
        )
        monkeypatch.setattr(
            model,
            "_ar1_residual_persistence",
            lambda residuals: (0.8, 2.0),
        )
        future = model._make_future_df(5, freq="D")
        forecasts = np.zeros((1, len(future)))
        corrected = model._apply_map_residual_persistence_correction(forecasts, future)
        group_max = pd.Timestamp(model.data["ds"].max())
        future_rows = (future["ds"] > group_max).to_numpy()
        expected = np.zeros(len(future))
        # Endpoint attenuation rho**2 at h=1, AR(1) propagation rho**h thereafter,
        # bounded to the 3-step persistence horizon (h=4, 5 are zero).
        expected[future_rows] = [
            2.0 * 0.8 ** (h + 1) if h <= 3 else 0.0 for h in range(1, 6)
        ]
        np.testing.assert_allclose(corrected[0], expected)
        np.testing.assert_allclose(corrected[0, ~future_rows], 0.0)

    def test_map_residual_persistence_extends_ar1_decay_below_old_gate(
        self, monkeypatch
    ):
        model = FlatTrend()
        model.fit(
            _daily_data(10),
            method="mapx",
            random_seed=1,
            progressbar=False,
        )
        future = model._make_future_df(5, freq="D")
        forecasts = np.zeros((1, len(future)))
        group_max = pd.Timestamp(model.data["ds"].max())
        future_rows = (future["ds"] > group_max).to_numpy()
        # rho=0.6 was below the old rho>=0.707 half-life activation gate but
        # must still get a continuous, nonzero AR(1) correction through h=3.
        monkeypatch.setattr(
            model, "_ar1_residual_persistence", lambda residuals: (0.6, 2.0)
        )
        corrected = model._apply_map_residual_persistence_correction(forecasts, future)
        expected = np.zeros(len(future))
        expected[future_rows] = [
            2.0 * 0.6 ** (h + 1) if h <= 3 else 0.0 for h in range(1, 6)
        ]
        np.testing.assert_allclose(corrected[0], expected)
        assert np.all(corrected[0, future_rows][:3] > 0.0)
        assert np.all(corrected[0, future_rows][3:] == 0.0)

    def test_map_residual_persistence_skips_non_map_methods(self, monkeypatch):
        model = FlatTrend()
        model.fit(
            _daily_data(10),
            method="mapx",
            random_seed=1,
            progressbar=False,
        )
        model.method = "nuts"
        future = model._make_future_df(3, freq="D")
        forecasts = np.ones((1, len(future)))
        corrected = model._apply_map_residual_persistence_correction(forecasts, future)
        np.testing.assert_array_equal(corrected, forecasts)

    def test_map_residual_persistence_no_future_rows_returns_unchanged(self):
        model = FlatTrend()
        model.fit(
            _daily_data(10),
            method="mapx",
            random_seed=1,
            progressbar=False,
        )
        future = model._make_future_df(0, freq="D")
        forecasts = np.ones((1, len(future)))
        corrected = model._apply_map_residual_persistence_correction(forecasts, future)
        np.testing.assert_array_equal(corrected, forecasts)


class TestWaicSummaryPlotting:
    def _trace_with_ll(self, values):
        ll = np.asarray(values, dtype=float).reshape(1, 6, 4)
        posterior = xr.Dataset(
            {"mu": (["chain", "draw"], np.zeros((1, 6)))},
            coords={"chain": [0], "draw": np.arange(6)},
        )
        log_lik = xr.Dataset(
            {
                "obs": (
                    ["chain", "draw", "obs_dim_0"],
                    ll,
                )
            },
            coords={
                "chain": [0],
                "draw": np.arange(6),
                "obs_dim_0": np.arange(4),
            },
        )
        return az.InferenceData(
            xr.Dataset(),
            children={
                "posterior": xr.DataTree(posterior),
                "log_likelihood": xr.DataTree(log_lik),
            },
        )

    def test_waic_finite_for_large_negative_log_likelihood(self):
        model = FlatTrend()
        model.trace = self._trace_with_ll(np.full((6, 4), -1000.0))
        result = model.waic()
        assert np.isfinite(result.waic)
        assert np.isfinite(result.elpd_waic)
        assert np.isfinite(result.p_waic)

    def test_waic_sums_multiple_log_likelihood_variables(self):
        trace = self._trace_with_ll(np.full((6, 4), -1000.0))
        extra = xr.Dataset(
            {
                "obs2": (
                    ["chain", "draw", "obs_dim_0"],
                    np.full((1, 6, 4), -1000.0),
                )
            },
            coords=trace.log_likelihood.coords,
        )
        trace.log_likelihood["obs2"] = extra["obs2"]
        model = FlatTrend()
        model.trace = trace
        res_two = model.waic()
        assert res_two.elpd_waic == pytest.approx(2 * (-1000.0 * 4) + 0.0, rel=1e-6)

    def test_summary_map_scalar_keys_and_no_transformed_variables(self):
        model = FlatTrend()
        model.fit(_daily_data(), method="mapx", random_seed=1, progressbar=False)
        table = model.summary()
        assert "ft_0 - intercept" in table.index
        assert "sigma" in table.index
        assert not any("[0]" in idx for idx in table.index)
        assert not any("sigma_log__" in idx for idx in table.index)

    def test_plot_posterior_uses_arviz_plot_dist(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        model = FlatTrend()
        model.trace = _fake_trace()
        axes = model.plot_posterior()
        assert axes is not None
        plt.close("all")

    def test_predict_uncertainty_validates_arguments(self):
        model = FlatTrend()
        model.fit(_daily_data(), method="mapx", random_seed=1, progressbar=False)
        with pytest.raises(ValueError, match="interval_width"):
            model.predict_uncertainty(horizon=2, interval_width=1.0)
        with pytest.raises(ValueError, match="uncertainty_samples"):
            model.predict_uncertainty(horizon=2, uncertainty_samples=0)


class TestMarginalTransferDigest:
    def _idata(self, slope, delta):
        from tests.test_regularization import _make_idata

        return _make_idata(
            {
                "lt_0 - slope": np.asarray(slope, dtype=float),
                "lt_0 - delta": np.asarray(delta, dtype=float),
            }
        )

    def test_left_side_parametric_digest_depends_on_delta(self):
        slope = np.array([[0.1, 0.2, 0.3, 0.4]])
        delta_a = np.zeros((1, 4, 2))
        delta_b = np.ones((1, 4, 2)) * 3.0
        lt = LinearTrend(
            n_changepoints=2,
            delta_side="left",
            tune_method="parametric",
        )
        lt.model_idx = 0
        summary_a = lt.marginal_transfer_prior(self._idata(slope, delta_a))
        summary_b = lt.marginal_transfer_prior(self._idata(slope, delta_b))
        assert "lt_0 - delta" in summary_a.get("digest_variables", [])
        assert summary_a["source_draws_sha256"] != summary_b["source_draws_sha256"]
        assert summary_a["variables"]["lt_0 - slope"]["mean"] != pytest.approx(
            summary_b["variables"]["lt_0 - slope"]["mean"]
        )
