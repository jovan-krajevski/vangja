"""Regression tests for the verified ``vangja.utils`` audit fixes.

Covers findings 1, 2, 8, 9, 10, 11, 12, 18 and 20 from the utils audit:
metrics alignment/pooling, numerically stable WAIC, compare_models error
propagation, plotting selection/filtering, remove_random_gaps guarantees,
get_group_definition non-mutation, prior_sensitivity_analysis pass-through,
and plot_prior_posterior validation.
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

matplotlib.use("Agg")

import arviz as az

import vangja.utils as utils_module
from vangja.utils import (
    _compare_waic_table,
    compare_models,
    get_group_definition,
    metrics,
    plot_posterior_predictive,
    plot_prior_posterior,
    plot_prior_predictive,
    prior_predictive_coverage,
    prior_sensitivity_analysis,
    remove_random_gaps,
)


def _make_predictive(
    obs, dims=("chain", "draw", "obs_dim_0"), group="prior_predictive"
):
    coords = {dim: np.arange(obs.shape[i]) for i, dim in enumerate(dims)}
    dataset = xr.Dataset({"obs": (list(dims), obs)}, coords=coords)
    return az.InferenceData(xr.Dataset(), children={group: xr.DataTree(dataset)})


def _make_ll_idata(ll_vars, obs_dim="obs_dim_0"):
    first = next(iter(ll_vars.values()))
    chain, draw, n_obs = first.shape
    dataset = xr.Dataset(
        {
            name: (["chain", "draw", obs_dim], values)
            for name, values in ll_vars.items()
        },
        coords={
            "chain": np.arange(chain),
            "draw": np.arange(draw),
            obs_dim: np.arange(n_obs),
        },
    )
    return az.InferenceData(
        xr.Dataset(), children={"log_likelihood": xr.DataTree(dataset)}
    )


def _make_trace(var_values):
    first = next(iter(var_values.values()))
    n_chain, n_draw = first.shape
    dataset = xr.Dataset(
        {name: (["chain", "draw"], values) for name, values in var_values.items()},
        coords={"chain": np.arange(n_chain), "draw": np.arange(n_draw)},
    )
    return az.InferenceData(xr.Dataset(), children={"posterior": xr.DataTree(dataset)})


# ---------------------------------------------------------------------------
# Finding 1: metrics alignment and pooling
# ---------------------------------------------------------------------------


class TestMetricsAlignmentFixes:
    def test_subset_series_with_explicit_mapping_scores_correct_column(self):
        dates = pd.date_range("2020-01-01", periods=4, freq="D")
        truth_b = pd.DataFrame({"ds": dates, "y": np.full(4, 1000.0), "series": "B"})
        future = pd.DataFrame(
            {
                "ds": dates,
                "yhat_0": np.zeros(4),
                "yhat_1": np.full(4, 1000.0),
            }
        )

        result = metrics(
            truth_b,
            future,
            pool_type="partial",
            group_mapping={0: "A", 1: "B"},
        )

        assert list(result.index) == ["B"]
        assert result.loc["B", "mae"] == pytest.approx(0.0)

    def test_non_contiguous_group_mapping(self):
        dates = pd.date_range("2020-01-01", periods=3, freq="D")
        truth_b = pd.DataFrame({"ds": dates, "y": [5.0, 6.0, 7.0], "series": "B"})
        future = pd.DataFrame({"ds": dates, "yhat_7": [5.0, 6.0, 7.0]})

        result = metrics(truth_b, future, pool_type="partial", group_mapping={7: "B"})

        assert list(result.index) == ["B"]
        assert result.loc["B", "mae"] == pytest.approx(0.0)

    def test_partial_column_count_mismatch_raises_clear_error(self):
        dates = pd.date_range("2020-01-01", periods=3, freq="D")
        truth = pd.DataFrame(
            {
                "ds": list(dates) * 2,
                "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "series": ["A"] * 3 + ["B"] * 3,
            }
        )
        future = pd.DataFrame({"ds": dates, "yhat_0": [1.0, 2.0, 3.0]})

        with pytest.raises(ValueError, match="does not match"):
            metrics(truth, future, pool_type="partial")

    def test_complete_multi_series_returns_one_row_per_series(self):
        dates = pd.date_range("2020-01-01", periods=3, freq="D")
        truth = pd.DataFrame(
            {
                "ds": list(dates) * 2,
                "y": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
                "series": ["A"] * 3 + ["B"] * 3,
            }
        )
        future = pd.DataFrame({"ds": dates, "yhat_0": [2.0, 3.0, 4.0]})

        result = metrics(truth, future, pool_type="complete")

        assert len(result) == 2
        assert set(result.index) == {"A", "B"}
        assert result.loc["A", "mae"] == pytest.approx(1.0)
        assert result.loc["B", "mae"] == pytest.approx(17.0)


# ---------------------------------------------------------------------------
# Findings 2 & 8: numerically stable WAIC and compare_models propagation
# ---------------------------------------------------------------------------


class TestWaicFixes:
    def test_large_negative_log_likelihood_gives_finite_table(self):
        rng = np.random.default_rng(0)
        ll_best = -1000.0 + rng.normal(0.0, 1.0, (1, 50, 20))
        ll_worse = -2000.0 + rng.normal(0.0, 1.0, (1, 50, 20))

        table = compare_models(
            {
                "best": _make_ll_idata({"obs": ll_best}),
                "worse": _make_ll_idata({"obs": ll_worse}),
            },
            ic="waic",
        )

        columns = ["elpd_waic", "p_waic", "waic", "d_waic", "weight"]
        assert np.isfinite(table[columns].to_numpy()).all()
        assert table["weight"].sum() == pytest.approx(1.0)
        assert table.index[0] == "best"

    def test_multiple_log_likelihood_variables_are_summed(self):
        rng = np.random.default_rng(1)
        ll1 = -1000.0 + rng.normal(0.0, 1.0, (1, 20, 5))
        ll2 = -50.0 + rng.normal(0.0, 1.0, (1, 20, 5))

        multi = _make_ll_idata({"obs1": ll1, "obs2": ll2})
        single = _make_ll_idata({"obs": ll1 + ll2})

        table_multi = _compare_waic_table({"m": multi})
        table_single = _compare_waic_table({"m": single})

        assert table_multi.loc["m", "waic"] == pytest.approx(
            table_single.loc["m", "waic"]
        )
        assert table_multi.loc["m", "p_waic"] == pytest.approx(
            table_single.loc["m", "p_waic"]
        )

    def test_incompatible_log_likelihood_shapes_raise(self):
        dataset = xr.Dataset(
            {
                "a": (("chain", "draw", "obs_a"), np.zeros((1, 5, 4))),
                "b": (("chain", "draw", "obs_b"), np.zeros((1, 5, 6))),
            }
        )
        idata = az.InferenceData(
            xr.Dataset(), children={"log_likelihood": xr.DataTree(dataset)}
        )

        with pytest.raises(ValueError, match="incompatible pointwise shapes"):
            _compare_waic_table({"m": idata})

    def test_single_draw_raises_clear_error(self):
        ll = np.zeros((1, 1, 5))
        idata = _make_ll_idata({"obs": ll})

        with pytest.raises(ValueError, match="at least 2 draws"):
            compare_models({"m": idata}, ic="waic")

    def test_observation_dim_identified_by_name_not_position(self):
        rng = np.random.default_rng(2)
        values = rng.normal(-100.0, 1.0, (1, 4, 15))
        dataset = xr.Dataset(
            {
                "obs": (("chain", "obs_dim_0", "draw"), values),
            }
        )
        idata = az.InferenceData(
            xr.Dataset(), children={"log_likelihood": xr.DataTree(dataset)}
        )
        standard = _make_ll_idata({"obs": np.transpose(values, (0, 2, 1))})

        table = _compare_waic_table({"m": idata})
        expected = _compare_waic_table({"m": standard})

        assert table.loc["m", "waic"] == pytest.approx(expected.loc["m", "waic"])

    @pytest.mark.parametrize("ic", ["loo", "waic"])
    def test_internal_typeerror_from_az_compare_propagates(self, monkeypatch, ic):
        idata = _make_ll_idata({"obs": np.zeros((1, 10, 4))})

        def boom(compare_dict, *args, **kwargs):
            raise TypeError("internal arviz failure")

        monkeypatch.setattr(utils_module.az, "compare", boom)

        with pytest.raises(TypeError, match="internal arviz failure"):
            compare_models({"m": idata}, ic=ic)


# ---------------------------------------------------------------------------
# Findings 9 & 10: plotting helpers and coverage selection
# ---------------------------------------------------------------------------


class TestPlottingSelectionFixes:
    def test_full_length_t_with_group_is_subset(self):
        rng = np.random.default_rng(0)
        obs = rng.normal(size=(1, 10, 6))
        idata = _make_predictive(obs, group="prior_predictive")
        group = np.array([0, 0, 0, 1, 1, 1])
        t = np.linspace(0.0, 1.0, 6)
        data = pd.DataFrame({"y": np.arange(6, dtype=float)})

        try:
            ax = plot_prior_predictive(
                idata,
                series_idx=1,
                group=group,
                data=data,
                t=t,
                n_samples=3,
                show_hdi=True,
            )
            observed = [
                line for line in ax.get_lines() if line.get_label() == "Observed data"
            ]
            assert len(observed) == 1
            np.testing.assert_allclose(observed[0].get_xdata(), t[3:])
            np.testing.assert_allclose(observed[0].get_ydata(), data["y"].values[3:])

            ax_post = plot_posterior_predictive(
                _make_predictive(obs, group="posterior_predictive"),
                series_idx=1,
                group=group,
                data=data,
                t=t,
                n_samples=3,
                show_hdi=True,
            )
            observed_post = [
                line
                for line in ax_post.get_lines()
                if line.get_label() == "Observed data"
            ]
            np.testing.assert_allclose(observed_post[0].get_xdata(), t[3:])
            np.testing.assert_allclose(
                observed_post[0].get_ydata(), data["y"].values[3:]
            )
        finally:
            plt.close("all")

    def test_already_filtered_t_and_data_are_accepted(self):
        rng = np.random.default_rng(0)
        idata = _make_predictive(rng.normal(size=(1, 10, 6)))
        group = np.array([0, 0, 0, 1, 1, 1])
        t = np.linspace(0.0, 1.0, 6)[3:]
        data = pd.DataFrame({"y": [3.0, 4.0, 5.0]})

        try:
            ax = plot_prior_predictive(
                idata, series_idx=1, group=group, data=data, t=t, n_samples=2
            )
            observed = [
                line for line in ax.get_lines() if line.get_label() == "Observed data"
            ]
            np.testing.assert_allclose(observed[0].get_xdata(), t)
        finally:
            plt.close("all")

    def test_invalid_t_length_raises_clear_error(self):
        rng = np.random.default_rng(0)
        idata = _make_predictive(rng.normal(size=(1, 10, 6)))
        group = np.array([0, 0, 0, 1, 1, 1])

        try:
            with pytest.raises(ValueError, match="t has length"):
                plot_prior_predictive(
                    idata, series_idx=1, group=group, t=np.arange(2), n_samples=1
                )
        finally:
            plt.close("all")

    def test_ambiguous_dimension_sizes_use_obs_dim_name(self):
        obs = np.zeros((2, 5, 5))
        obs[:, :, 2:] = 10.0
        idata = _make_predictive(obs)
        group = np.array([0, 0, 1, 1, 1])

        coverage = prior_predictive_coverage(
            idata, low=-1.0, high=1.0, series_idx=1, group=group
        )
        assert coverage == pytest.approx(0.0)

        try:
            ax = plot_prior_predictive(
                idata,
                series_idx=1,
                group=group,
                t=np.linspace(0.0, 1.0, 5),
                n_samples=2,
            )
            # Every plotted trace uses the 3 selected observations, not 5.
            assert all(len(line.get_xdata()) == 3 for line in ax.get_lines())
        finally:
            plt.close("all")

    def test_partial_selection_arguments_raise_for_all_helpers(self):
        rng = np.random.default_rng(0)
        obs = rng.normal(size=(1, 10, 5))
        group = np.array([0, 0, 1, 1, 1])
        for group_name, plot_fn in [
            ("prior_predictive", plot_prior_predictive),
            ("posterior_predictive", plot_posterior_predictive),
        ]:
            idata = _make_predictive(obs, group=group_name)
            with pytest.raises(ValueError, match="provided together"):
                plot_fn(idata, series_idx=1)
            with pytest.raises(ValueError, match="provided together"):
                plot_fn(idata, group=group)
            plt.close("all")

        idata = _make_predictive(obs, group="prior_predictive")
        with pytest.raises(ValueError, match="provided together"):
            prior_predictive_coverage(idata, series_idx=1)
        with pytest.raises(ValueError, match="provided together"):
            prior_predictive_coverage(idata, group=group)

    def test_missing_series_idx_raises_clear_error(self):
        rng = np.random.default_rng(0)
        obs = rng.normal(size=(1, 10, 5))
        group = np.array([0, 0, 1, 1, 1])

        for group_name, plot_fn in [
            ("prior_predictive", plot_prior_predictive),
            ("posterior_predictive", plot_posterior_predictive),
        ]:
            idata = _make_predictive(obs, group=group_name)
            with pytest.raises(ValueError, match="not present"):
                plot_fn(idata, series_idx=9, group=group)
            plt.close("all")

        idata = _make_predictive(obs, group="prior_predictive")
        with pytest.raises(ValueError, match="not present"):
            prior_predictive_coverage(idata, series_idx=9, group=group)


# ---------------------------------------------------------------------------
# Finding 11: remove_random_gaps exactness
# ---------------------------------------------------------------------------


def _count_missing_runs(original_y, kept_y):
    missing = ~np.isin(original_y, kept_y)
    runs = 0
    previous = False
    for flag in missing:
        if flag and not previous:
            runs += 1
        previous = bool(flag)
    return int(missing.sum()), runs


class TestRemoveRandomGapsFixes:
    def test_seed_sweep_removes_exact_count_and_number_of_gaps(self):
        n = 200
        df = pd.DataFrame(
            {
                "ds": pd.date_range("2020-01-01", periods=n),
                "y": np.arange(n, dtype=float),
            }
        )
        for seed in range(30):
            result = remove_random_gaps(
                df, n_gaps=4, gap_fraction=0.2, random_state=seed
            )
            removed, runs = _count_missing_runs(df["y"].values, result["y"].values)
            assert len(result) == n - 4 * int(n * 0.2)
            assert removed == 4 * int(n * 0.2)
            assert runs == 4

    def test_too_small_gap_fraction_raises(self):
        df = pd.DataFrame(
            {"ds": pd.date_range("2020-01-01", periods=10), "y": np.arange(10.0)}
        )
        with pytest.raises(ValueError, match="Cannot remove"):
            remove_random_gaps(df, n_gaps=1, gap_fraction=0.05)

    def test_random_state_reproducible_without_mutating_global_rng(self):
        df = pd.DataFrame(
            {"ds": pd.date_range("2020-01-01", periods=100), "y": np.arange(100.0)}
        )
        first = remove_random_gaps(df, random_state=7)
        second = remove_random_gaps(df, random_state=7)
        pd.testing.assert_frame_equal(first, second)

        np.random.seed(0)
        expected_draw = np.random.rand()
        np.random.seed(0)
        remove_random_gaps(df, random_state=7)
        actual_draw = np.random.rand()
        assert actual_draw == expected_draw


# ---------------------------------------------------------------------------
# Finding 12: get_group_definition non-mutation and empty data
# ---------------------------------------------------------------------------


class TestGetGroupDefinitionFixes:
    def test_input_dataframe_dtype_and_values_unchanged(self):
        df = pd.DataFrame(
            {
                "ds": pd.date_range("2020-01-01", periods=4),
                "y": [1.0, 2.0, 3.0, 4.0],
                "series": pd.Series(["B", "A", "B", "A"], dtype="string"),
            }
        )
        before = df.copy(deep=True)
        dtypes_before = df.dtypes.copy()

        group, n_groups, mapping = get_group_definition(df, "partial")

        pd.testing.assert_frame_equal(df, before)
        pd.testing.assert_series_equal(df.dtypes, dtypes_before)
        assert n_groups == 2
        assert mapping == {0: "A", 1: "B"}
        np.testing.assert_array_equal(group, np.array([1, 0, 1, 0]))

    @pytest.mark.parametrize("pool_type", ["complete", "partial", "individual"])
    def test_empty_dataframe_raises_valueerror(self, pool_type):
        empty = pd.DataFrame({"ds": [], "y": [], "series": []})
        with pytest.raises(ValueError, match="empty DataFrame"):
            get_group_definition(empty, pool_type)


# ---------------------------------------------------------------------------
# Finding 18: prior_sensitivity_analysis pass-through and error propagation
# ---------------------------------------------------------------------------


class _RecordingModel:
    def __init__(self, calls, **kwargs):
        self.calls = calls
        self.kwargs = kwargs

    def fit(self, data, **kwargs):
        return self

    def predict(self, horizon=0, freq="D"):
        self.calls.append({"horizon": horizon, "freq": freq})
        dates = pd.date_range("2020-01-01", periods=3, freq="D")
        return pd.DataFrame({"ds": dates, "yhat_0": [1.0, 2.0, 3.0]})


class _MismatchedDatesModel:
    def fit(self, data, **kwargs):
        return self

    def predict(self, horizon=0, freq="D"):
        dates = pd.date_range("2030-01-01", periods=3, freq="D")
        return pd.DataFrame({"ds": dates, "yhat_0": [1.0, 2.0, 3.0]})


class TestPriorSensitivityAnalysisFixes:
    def test_freq_and_pool_type_forwarded_to_predict_and_metrics(self, monkeypatch):
        predict_calls = []
        metric_calls = []

        def factory(beta_sd):
            return _RecordingModel(predict_calls, beta_sd=beta_sd)

        def spy_metrics(y_true, future, pool_type="complete", group_mapping=None):
            metric_calls.append(
                {
                    "y_true": y_true,
                    "future": future,
                    "pool_type": pool_type,
                    "group_mapping": group_mapping,
                }
            )
            return pd.DataFrame(
                {"mse": [0.1], "rmse": [0.2], "mae": [0.3], "mape": [0.4]}
            )

        monkeypatch.setattr(utils_module, "metrics", spy_metrics)

        train = pd.DataFrame(
            {"ds": pd.date_range("2020-01-01", periods=3), "y": [1.0, 2.0, 3.0]}
        )
        metric_data = pd.DataFrame(
            {"ds": pd.date_range("2021-01-01", periods=3), "y": [1.0, 2.0, 3.0]}
        )

        result = prior_sensitivity_analysis(
            factory,
            data=train,
            param_grid={"beta_sd": [1, 2]},
            metric_data=metric_data,
            horizon=5,
            freq="W",
            pool_type="individual",
        )

        assert len(result) == 2
        assert list(result["beta_sd"]) == [1, 2]
        assert all(call["freq"] == "W" for call in predict_calls)
        assert all(call["horizon"] == 5 for call in predict_calls)
        assert len(metric_calls) == 2
        assert all(call["pool_type"] == "individual" for call in metric_calls)
        assert list(result["mae"]) == pytest.approx([0.3, 0.3])

    def test_metric_failure_propagates_instead_of_nan(self):
        train = pd.DataFrame(
            {"ds": pd.date_range("2020-01-01", periods=3), "y": [1.0, 2.0, 3.0]}
        )
        metric_data = pd.DataFrame(
            {"ds": pd.date_range("2021-01-01", periods=3), "y": [1.0, 2.0, 3.0]}
        )

        with pytest.raises(ValueError, match="No matching dates"):
            prior_sensitivity_analysis(
                lambda beta_sd: _MismatchedDatesModel(),
                data=train,
                param_grid={"beta_sd": [1]},
                metric_data=metric_data,
                horizon=0,
            )


# ---------------------------------------------------------------------------
# Finding 20: plot_prior_posterior validation and non-finite samples
# ---------------------------------------------------------------------------


class TestPlotPriorPosteriorFixes:
    def test_empty_var_names_raises(self):
        trace = _make_trace({"slope": np.random.default_rng(0).normal(size=(1, 50))})
        with pytest.raises(ValueError, match="var_names"):
            plot_prior_posterior(
                trace,
                {"slope": {"dist": "normal", "mu": 0, "sigma": 1}},
                var_names=[],
            )
        plt.close("all")

    def test_empty_prior_params_raises(self):
        trace = _make_trace({"slope": np.random.default_rng(0).normal(size=(1, 50))})
        with pytest.raises(ValueError, match="prior_params"):
            plot_prior_posterior(trace, {})
        plt.close("all")

    def test_unsupported_dist_raises(self):
        trace = _make_trace({"x": np.random.default_rng(0).normal(size=(1, 50))})
        with pytest.raises(ValueError, match="Unsupported prior distribution"):
            plot_prior_posterior(trace, {"x": {"dist": "bogus"}})
        plt.close("all")

    def test_non_finite_samples_are_filtered_safely(self):
        samples = np.random.default_rng(0).normal(size=(1, 100))
        samples[0, :5] = np.nan
        samples[0, 5:8] = np.inf
        trace = _make_trace({"x": samples})
        fig = plot_prior_posterior(
            trace, {"x": {"dist": "normal", "mu": 0, "sigma": 1}}
        )
        assert isinstance(fig, plt.Figure)
        plt.close("all")

    def test_all_non_finite_samples_raise(self):
        trace = _make_trace({"x": np.full((1, 20), np.nan)})
        with pytest.raises(ValueError, match="no finite values"):
            plot_prior_posterior(trace, {"x": {"dist": "normal", "mu": 0, "sigma": 1}})
        plt.close("all")
