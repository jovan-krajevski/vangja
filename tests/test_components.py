"""Tests for vangja.components module."""

import re

import numpy as np
import pymc as pm
import pytest

from vangja.components import (
    BetaConstant,
    FlatTrend,
    FourierSeasonality,
    LinearTrend,
    NormalConstant,
    UniformConstant,
)


class TestLinearTrendInit:
    """Tests for LinearTrend initialization."""

    def test_default_initialization(self):
        """Test LinearTrend with default parameters."""
        lt = LinearTrend()

        assert lt.n_changepoints == 25
        assert lt.changepoint_range == 0.8
        assert lt.slope_mean == 0
        assert lt.slope_sd == 5
        assert lt.intercept_mean == 0
        assert lt.intercept_sd == 5
        assert lt.delta_mean == 0
        assert lt.delta_sd == 0.05
        assert lt.delta_side == "left"
        assert lt.pool_type == "complete"

    def test_custom_initialization(self):
        """Test LinearTrend with custom parameters."""
        lt = LinearTrend(
            n_changepoints=10,
            changepoint_range=0.9,
            slope_mean=1.0,
            slope_sd=2.0,
            intercept_mean=5.0,
            intercept_sd=10.0,
            delta_mean=0.1,
            delta_sd=0.1,
            delta_side="right",
            pool_type="partial",
        )

        assert lt.n_changepoints == 10
        assert lt.changepoint_range == 0.9
        assert lt.slope_mean == 1.0
        assert lt.slope_sd == 2.0
        assert lt.intercept_mean == 5.0
        assert lt.intercept_sd == 10.0
        assert lt.delta_mean == 0.1
        assert lt.delta_sd == 0.1
        assert lt.delta_side == "right"
        assert lt.pool_type == "partial"

    def test_tune_parameters(self):
        """Test LinearTrend tune method parameters."""
        lt = LinearTrend(
            tune_method="parametric",
            delta_tune_method="prior_from_idata",
            shrinkage_strength=50,
            loss_factor_for_tune=0.5,
        )

        assert lt.tune_method == "parametric"
        assert lt.delta_tune_method == "prior_from_idata"
        assert lt.shrinkage_strength == 50
        assert lt.loss_factor_for_tune == 0.5


def test_linear_trend_zero_changepoints_partial_creates_no_delta_parameters(
    multi_series_data,
):
    """Zero changepoints must not create delta/tau model parameters in any pooling mode."""
    data = multi_series_data.copy()
    span = (data["ds"].max() - data["ds"].min()).days
    data["t"] = (data["ds"] - data["ds"].min()).dt.days / span
    for pool_type in ("complete", "partial", "individual"):
        for delta_pool_type in ("complete", "partial", "individual"):
            lt = LinearTrend(
                n_changepoints=0,
                pool_type=pool_type,
                delta_pool_type=delta_pool_type,
                delta_side="right",
                delta_sd=None,
            )
            with pm.Model() as model:
                lt.definition(model, data, {}, None, None)
                names = set(model.named_vars)
                assert not any("delta" in name for name in names), (
                    pool_type,
                    delta_pool_type,
                    names,
                )
                assert not any(name.endswith(" - tau") for name in names), (
                    pool_type,
                    delta_pool_type,
                    names,
                )
                assert "lt_0 - slope" in names and "lt_0 - intercept" in names

    # A model with changepoints still builds the shared/delta parameters.
    lt = LinearTrend(n_changepoints=2, pool_type="partial", delta_pool_type="partial")
    with pm.Model() as model:
        lt.definition(model, data, {}, None, None)
        assert "lt_0 - delta_shared" in model.named_vars
        assert "lt_0 - delta_sigma" in model.named_vars
        assert "lt_0 - delta" in model.named_vars


class TestFourierSeasonalityInit:
    """Tests for FourierSeasonality initialization."""

    def test_weekly_seasonality(self):
        """Test FourierSeasonality for weekly pattern."""
        fs = FourierSeasonality(period=7, series_order=3)

        assert fs.period == 7
        assert fs.series_order == 3
        assert fs.beta_mean == 0
        assert fs.beta_sd == 10
        assert fs.pool_type == "complete"

    def test_yearly_seasonality(self):
        """Test FourierSeasonality for yearly pattern."""
        fs = FourierSeasonality(period=365.25, series_order=10)

        assert fs.period == 365.25
        assert fs.series_order == 10

    def test_custom_parameters(self):
        """Test FourierSeasonality with custom parameters."""
        fs = FourierSeasonality(
            period=30,
            series_order=5,
            beta_mean=1.0,
            beta_sd=5.0,
            pool_type="complete",
            tune_method="prior_from_idata",
            shrinkage_strength=2.0,
            shift_for_tune=True,
            loss_factor_for_tune=0.5,
        )

        assert fs.period == 30
        assert fs.series_order == 5
        assert fs.beta_mean == 1.0
        assert fs.beta_sd == 5.0
        assert fs.pool_type == "complete"
        assert fs.tune_method == "prior_from_idata"
        assert fs.shrinkage_strength == 2.0
        assert fs.shift_for_tune is True
        assert fs.loss_factor_for_tune == 0.5


class TestUniformConstantInit:
    """Tests for UniformConstant initialization."""

    def test_basic_initialization(self):
        """Test UniformConstant with basic parameters."""
        uc = UniformConstant(lower=0, upper=10)

        assert uc.lower == 0
        assert uc.upper == 10
        assert uc.tune_method is None

    def test_with_tune_enabled(self):
        """Test UniformConstant with tuning enabled."""
        uc = UniformConstant(lower=-5, upper=5, tune_method="parametric")

        assert uc.lower == -5
        assert uc.upper == 5
        assert uc.tune_method == "parametric"

    def test_str_representation(self):
        """Test string representation of UniformConstant."""
        uc = UniformConstant(lower=0, upper=1)

        assert "UniformConstant" in str(uc)
        assert "lower=0" in str(uc)
        assert "upper=1" in str(uc)
        assert "pool=complete" in str(uc)
        assert "tune=None" in str(uc)


class TestNormalConstantInit:
    """Tests for NormalConstant initialization."""

    def test_default_initialization(self):
        """Test NormalConstant with default parameters."""
        nc = NormalConstant()

        assert nc.mu == 0
        assert nc.sd == 1
        assert nc.tune_method is None

    def test_custom_initialization(self):
        """Test NormalConstant with custom parameters."""
        nc = NormalConstant(mu=5, sd=2, tune_method="parametric")

        assert nc.mu == 5
        assert nc.sd == 2
        assert nc.tune_method == "parametric"

    def test_str_representation(self):
        """Test string representation of NormalConstant."""
        nc = NormalConstant(mu=10, sd=3, tune_method="parametric")

        assert "NormalConstant" in str(nc)
        assert "mu=10" in str(nc)
        assert "sd=3" in str(nc)
        assert "tune=parametric" in str(nc)


class TestBetaConstantInit:
    """Tests for BetaConstant initialization."""

    def test_basic_initialization(self):
        """Test BetaConstant with basic parameters."""
        bc = BetaConstant(lower=0, upper=1)

        assert bc.lower == 0
        assert bc.upper == 1
        assert bc.alpha == 0.5
        assert bc.beta == 0.5

    def test_custom_alpha_beta(self):
        """Test BetaConstant with custom alpha and beta."""
        bc = BetaConstant(lower=0, upper=100, alpha=2, beta=5)

        assert bc.lower == 0
        assert bc.upper == 100
        assert bc.alpha == 2
        assert bc.beta == 5

    def test_pool_type_settings(self):
        """Test BetaConstant pool_type settings."""
        bc = BetaConstant(lower=0, upper=1, pool_type="partial")

        assert bc.pool_type == "partial"


class TestComponentOperators:
    """Tests for component operator overloading."""

    def test_addition_operator(self):
        """Test addition of two components."""
        lt = LinearTrend()
        fs = FourierSeasonality(period=7, series_order=3)

        combined = lt + fs

        assert hasattr(combined, "left")
        assert hasattr(combined, "right")
        assert combined.left is lt
        assert combined.right is fs

    def test_addition_with_number(self):
        """Test addition of component with number."""
        lt = LinearTrend()

        combined = lt + 5

        assert combined.left is lt
        assert combined.right == 5

    def test_radd_with_number(self):
        """Test reverse addition with number."""
        lt = LinearTrend()

        combined = 5 + lt

        assert combined.left == 5
        assert combined.right is lt

    def test_power_operator(self):
        """Test multiplicative combination with power operator."""
        lt = LinearTrend()
        fs = FourierSeasonality(period=7, series_order=3)

        combined = lt**fs

        assert hasattr(combined, "left")
        assert hasattr(combined, "right")

    def test_multiplication_operator(self):
        """Test simple multiplication."""
        lt = LinearTrend()
        uc = UniformConstant(lower=0, upper=1)

        combined = lt * uc

        assert hasattr(combined, "left")
        assert hasattr(combined, "right")

    def test_complex_combination(self):
        """Test complex combination of multiple components."""
        lt = LinearTrend()
        fs_weekly = FourierSeasonality(period=7, series_order=3)
        fs_yearly = FourierSeasonality(period=365.25, series_order=10)

        combined = lt + fs_weekly + fs_yearly

        # Should create nested AdditiveTimeSeries
        assert hasattr(combined, "left")
        assert hasattr(combined, "right")

    def test_str_representation_additive(self):
        """Test string representation of additive combination."""
        lt = LinearTrend()
        nc = NormalConstant()

        combined = lt + nc

        # AdditiveTimeSeries should have __str__ that shows the combination
        result = str(combined)
        assert "+" in result

    def test_str_representation_multiplicative(self):
        """Test string representation of multiplicative combination."""
        lt = LinearTrend()
        fs = FourierSeasonality(period=7, series_order=3)

        combined = lt**fs

        result = str(combined)
        assert "(1 +" in result


class TestComponentPoolType:
    """Tests for component pool_type settings."""

    def test_linear_trend_complete_pooling(self):
        """Test LinearTrend with complete pooling."""
        lt = LinearTrend(pool_type="complete")
        assert lt.pool_type == "complete"
        assert lt.is_individual() is False

    def test_linear_trend_individual_pooling(self):
        """Test LinearTrend with individual pooling."""
        lt = LinearTrend(pool_type="individual")
        assert lt.pool_type == "individual"
        assert lt.is_individual() is True

    def test_fourier_seasonality_partial_pooling(self):
        """Test FourierSeasonality with partial pooling (default)."""
        fs = FourierSeasonality(period=7, series_order=3, pool_type="partial")
        assert fs.pool_type == "partial"


class TestFlatTrendInit:
    """Tests for FlatTrend initialization."""

    def test_default_initialization(self):
        """Test FlatTrend with default parameters."""
        ft = FlatTrend()

        assert ft.intercept_mean == 0
        assert ft.intercept_sd == 5
        assert ft.pool_type == "complete"
        assert ft.tune_method is None
        assert ft.shrinkage_strength == 100

    def test_custom_initialization(self):
        """Test FlatTrend with custom parameters."""
        ft = FlatTrend(
            intercept_mean=10,
            intercept_sd=2,
            pool_type="partial",
            tune_method="parametric",
            shrinkage_strength=50,
        )

        assert ft.intercept_mean == 10
        assert ft.intercept_sd == 2
        assert ft.pool_type == "partial"
        assert ft.tune_method == "parametric"
        assert ft.shrinkage_strength == 50

    def test_individual_pooling(self):
        """Test FlatTrend with individual pooling."""
        ft = FlatTrend(pool_type="individual")
        assert ft.pool_type == "individual"
        assert ft.is_individual() is True

    def test_complete_pooling_is_individual_false(self):
        """Test that complete pooling returns is_individual=False."""
        ft = FlatTrend(pool_type="complete")
        assert ft.is_individual() is False

    def test_needs_priors_false_by_default(self):
        """Test that FlatTrend does not need priors by default."""
        ft = FlatTrend()
        assert ft.needs_priors() is False

    def test_needs_priors_true_with_prior_from_idata(self):
        """Test that FlatTrend needs priors with prior_from_idata."""
        ft = FlatTrend(tune_method="prior_from_idata")
        assert ft.needs_priors() is True

    def test_str_representation(self):
        """Test string representation of FlatTrend."""
        ft = FlatTrend()
        result = str(ft)
        assert "FlatTrend" in result
        assert "pool=complete" in result

    def test_combined_with_seasonality(self):
        """Test FlatTrend combined with FourierSeasonality."""
        ft = FlatTrend()
        fs = FourierSeasonality(period=365.25, series_order=10)

        combined = ft + fs

        assert hasattr(combined, "left")
        assert hasattr(combined, "right")
        assert combined.left is ft
        assert combined.right is fs
        assert "+" in str(combined)

    def test_multiplicative_with_seasonality(self):
        """Test FlatTrend with multiplicative seasonality."""
        ft = FlatTrend()
        fs = FourierSeasonality(period=7, series_order=3)

        combined = ft**fs

        assert hasattr(combined, "left")
        assert hasattr(combined, "right")


class TestVariableNameSafety:
    """PyMC variable names must be safe for every sampler backend.

    nutpie parses variable names as dimension specs (splitting on `,`, `.`,
    `[`, `]`), so names like ``fs_0 - beta(p=365.25,n=5)`` crash arviz with
    "more dims (N) given than existing ones". All vangja variable names must
    follow ``{type}_{idx} - {param}`` and must never embed configuration
    values (period, order, prior hyperparameters, bounds).
    """

    UNSAFE = re.compile(r"[,.[\]]")

    def _assert_safe_names(self, model):
        names = [v.name for v in model.free_RVs]
        names += [d.name for d in model.deterministics]
        assert names, "model defines no random variables"
        for name in names:
            assert not self.UNSAFE.search(name), f"unsafe variable name: {name!r}"

    @pytest.mark.parametrize(
        "component",
        [
            lambda: FourierSeasonality(30.4375, 3),
            lambda: FourierSeasonality(7, 2),
            lambda: NormalConstant(mu=0, sd=1),
            lambda: UniformConstant(-1, 1),
            lambda: BetaConstant(0.5, 1.5, alpha=2, beta=2),
            lambda: FlatTrend(),
            lambda: LinearTrend(n_changepoints=3),
        ],
        ids=["fs_yearly", "fs_weekly", "nc", "uc", "bc", "ft", "lt"],
    )
    def test_leaf_component_names_are_safe(self, sample_data, component):
        data = sample_data.copy()
        data["t"] = (data["ds"] - data["ds"].min()) / (
            data["ds"].max() - data["ds"].min()
        )
        model = pm.Model()
        with model:
            component().definition(model, data, {}, None, None)
        self._assert_safe_names(model)

    def test_partial_pooling_names_are_safe(self, multi_series_data):
        model = pm.Model()
        with model:
            model_idxs: dict[str, int] = {}
            (
                FlatTrend(pool_type="partial")
                + FourierSeasonality(30.4375, 2, pool_type="partial")
                + NormalConstant(pool_type="partial")
                + UniformConstant(-1, 1, pool_type="partial")
                + BetaConstant(0.5, 1.5, pool_type="partial")
            ).definition(model, multi_series_data, model_idxs, None, None)
        self._assert_safe_names(model)

    def test_multiple_fourier_components_get_distinct_names(self, sample_data):
        model = pm.Model()
        with model:
            model_idxs: dict[str, int] = {}
            (FourierSeasonality(365.25, 3) + FourierSeasonality(7, 2)).definition(
                model, sample_data, model_idxs, None, None
            )
        names = [v.name for v in model.free_RVs]
        assert "fs_0 - beta" in names
        assert "fs_1 - beta" in names
        assert len(set(names)) == len(names)


class TestSingleSeriesNonCompletePooling:
    """Regression: individual/partial pooling with a single series must
    produce correctly-shaped initvals and predictions.

    The old code special-cased ``n_groups == 1`` and passed scalar initvals
    for shape-(1,) variables, which broke ADVI (TypeError in
    ``_prepare_start``), and skipped per-group indexing in ``_predict_map``,
    which produced 2-D prediction columns that broke
    ``predict_uncertainty``'s DataFrame assembly.
    """

    def test_advi_fit_individual_pooling_single_series(self, sample_data):
        model = FlatTrend(pool_type="individual") + FourierSeasonality(
            30.4375, 2, pool_type="individual"
        )
        model.fit(
            sample_data,
            scaler="minmax",
            method="advi",
            n=2000,
            samples=300,
            random_seed=1,
            progressbar=False,
        )
        assert model.trace is not None
        assert "ft_0 - intercept" in model.trace.posterior.data_vars

    def test_advi_fit_linear_trend_partial_single_series(self, sample_data):
        data = sample_data.copy()
        model = LinearTrend(n_changepoints=2, pool_type="partial")
        model.fit(
            data,
            scaler="maxabs",
            method="advi",
            n=2000,
            samples=300,
            random_seed=1,
            progressbar=False,
        )
        assert model.trace is not None

    def test_predict_uncertainty_individual_pooling_single_series(self, sample_data):
        model = FlatTrend(pool_type="individual") + FourierSeasonality(
            30.4375, 2, pool_type="individual"
        )
        model.fit(
            sample_data,
            scaler="minmax",
            method="advi",
            n=2000,
            samples=300,
            random_seed=1,
            progressbar=False,
        )
        future = model.predict_uncertainty(horizon=7, uncertainty_samples=50)
        assert {"yhat_0", "yhat_lower_0", "yhat_upper_0"} <= set(future.columns)


class TestSingletonMapPrediction:
    """MAP outputs are squeezed for n_groups == 1; singleton partial/individual
    fits must predict without caller-side reshaping (pilot OPSD target bug)."""

    def _future(self):
        import pandas as pd

        return pd.DataFrame(
            {"ds": pd.date_range("2020-01-01", periods=3), "t": [0.0, 1.0, 2.0]}
        )

    def test_flat_trend_partial_single_group_scalar(self):
        ft = FlatTrend(pool_type="partial")
        ft.model_idx = 0
        ft.groups_ = {0: "s"}
        ft.n_groups = 1
        out = ft._predict_map(self._future(), {"ft_0 - intercept": np.array(2.5)})
        np.testing.assert_allclose(out, np.full((1, 3), 2.5))

    def test_uniform_constant_partial_single_group_scalar(self):
        uc = UniformConstant(-1, 1, pool_type="partial")
        uc.model_idx = 0
        uc.groups_ = {0: "s"}
        uc.n_groups = 1
        out = uc._predict_map(self._future(), {"uc_0 - c": np.array(-0.25)})
        np.testing.assert_allclose(out, np.full((1, 3), -0.25))

    def test_fourier_partial_single_group_squeezed_beta(self):
        fs = FourierSeasonality(period=4, series_order=1, pool_type="partial")
        fs.model_idx = 0
        fs.groups_ = {0: "s"}
        fs.n_groups = 1
        beta = np.array([1.0, 0.5])
        out = fs._predict_map(self._future(), {"fs_0 - beta": beta})
        expected = fs._fourier_series(self._future()) @ beta
        np.testing.assert_allclose(out[0], expected)

    def test_linear_trend_partial_single_group_squeezed_scalars(self):
        lt = LinearTrend(n_changepoints=0, pool_type="partial")
        lt.model_idx = 0
        lt.groups_ = {0: "s"}
        lt.n_groups = 1
        future = self._future()
        out = lt._predict_map(
            future,
            {"lt_0 - slope": np.array(0.25), "lt_0 - intercept": np.array(1.0)},
        )
        np.testing.assert_allclose(out[0], 0.25 * future["t"].to_numpy() + 1.0)

    def test_linear_trend_partial_single_group_squeezed_delta(self):
        lt = LinearTrend(
            n_changepoints=2,
            delta_side="right",
            pool_type="partial",
            delta_pool_type="partial",
        )
        lt.model_idx = 0
        lt.groups_ = {0: "s"}
        lt.n_groups = 1
        lt.s = np.array([0.5, 0.8])
        future = self._future()
        delta = np.array([0.1, 0.2])
        out = lt._predict_map(
            future,
            {
                "lt_0 - slope": np.array(0.25),
                "lt_0 - intercept": np.array(1.0),
                "lt_0 - delta": delta,
            },
        )
        A = (future["t"].to_numpy()[:, None] <= lt.s) * 1
        expected = (0.25 + A @ delta) * future["t"].to_numpy() + (
            1.0 + A @ (-lt.s * delta)
        )
        np.testing.assert_allclose(out[0], expected)
