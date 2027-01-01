"""Tests for transfer-learning regularization and transfer dispatch.

Covers the review findings:

- P0-2: trend regularisation potential must be a *negative quadratic* in all
  pooling modes (manuscript: ``-phi * (w - w_MAP)^2``).
- P0-3: seasonal regularisation scale must be the same per-grid-point
  normalization in all pooling modes, independent of sample size.
- P0-4: changepoint-transfer dispatch must read ``delta_tune_method`` (not
  ``tune_method``) in every pooling mode.
- P0-5: the transferred slope quantity is the end-of-history slope of the
  source model (``slope + sum(delta)`` under ``delta_side="left"``; the raw
  ``slope`` under ``delta_side="right"``).

All model-graph tests compile the Potential expression directly with
``pytensor.function`` so no sampling is required; they are fast and
deterministic.
"""

import hashlib
import itertools
import math

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest

from vangja.components.fourier_seasonality import FourierSeasonality
from vangja.components.linear_trend import LinearTrend

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_idata(posterior: dict[str, np.ndarray]) -> az.InferenceData:
    """Build a synthetic InferenceData from a nested dict (arviz >= 1.x)."""
    return az.from_dict({"posterior": posterior})


def _slope_idata(mu: float = 0.5, n_draws: int = 10) -> az.InferenceData:
    """Synthetic posterior containing only ``lt_0 - slope`` with a known mean."""
    return _make_idata({"lt_0 - slope": np.full((1, n_draws), mu)})


def _single_data(n: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=n),
            "y": np.zeros(n),
            "t": np.linspace(0, 1, n),
            "series": "s",
        }
    )


def _multi_data(n_per_series: int = 20, n_series: int = 2) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_per_series)
    frames = []
    for i in range(n_series):
        frames.append(
            pd.DataFrame(
                {
                    "ds": dates,
                    "y": np.zeros(n_per_series),
                    "t": np.linspace(0, 1, n_per_series),
                    "series": f"s{i}",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _compile_potential(component, data, model, loss_name: str, param_name: str):
    """Compile the named Potential as a pytensor function of the parameter RV."""
    component.definition(model, data, {}, priors=None, idata=_slope_idata())
    param = model.named_vars[param_name]
    loss = model.named_vars[loss_name]
    return pytensor.function([param], loss)


# ---------------------------------------------------------------------------
# P0-2: trend regularisation potential — sign and form
# ---------------------------------------------------------------------------


class TestTrendRegularization:
    """The trend potential must be ``-loss * sum((slope - mu)^2)`` everywhere."""

    @pytest.mark.parametrize("pool_type", ["complete", "partial", "individual"])
    def test_zero_penalty_at_equality(self, pool_type):
        data = _single_data() if pool_type == "complete" else _multi_data()
        lt = LinearTrend(
            tune_method="parametric",
            loss_factor_for_tune=1.0,
            n_changepoints=0,
            pool_type=pool_type,
        )
        with pm.Model() as model:
            f = _compile_potential(
                lt, data, model, "lt_0 - slope - loss", "lt_0 - slope"
            )
            if pool_type == "complete":
                value = f(0.5)
            else:
                value = f(np.full(lt.n_groups, 0.5))
        assert value == pytest.approx(0.0, abs=1e-6)

    def test_complete_negative_quadratic_sign_and_form(self):
        lt = LinearTrend(
            tune_method="parametric",
            loss_factor_for_tune=1.0,
            n_changepoints=0,
        )
        with pm.Model() as model:
            f = _compile_potential(
                lt, _single_data(), model, "lt_0 - slope - loss", "lt_0 - slope"
            )
            at_mu = f(0.5)
            at_d1 = f(1.5)
            at_d2 = f(2.5)
            at_md1 = f(-0.5)

        # Negative quadratic: -(1)^2 = -1, -(2)^2 = -4
        assert at_mu == pytest.approx(0.0, abs=1e-6)
        assert at_d1 == pytest.approx(-1.0)
        assert at_d2 == pytest.approx(-4.0)
        # Symmetric around the transferred mean
        assert at_md1 == pytest.approx(at_d1)

    def test_complete_increasingly_negative_with_distance(self):
        """Penalty must decrease (become more negative) as the slope departs."""
        lt = LinearTrend(
            tune_method="parametric",
            loss_factor_for_tune=1.0,
            n_changepoints=0,
        )
        with pm.Model() as model:
            f = _compile_potential(
                lt, _single_data(), model, "lt_0 - slope - loss", "lt_0 - slope"
            )
            values = [f(0.5 + d) for d in (0.0, 1.0, 2.0, 3.0)]
        assert values[0] == pytest.approx(0.0, abs=1e-6)
        for closer, farther in itertools.pairwise(values):
            assert farther < closer

    def test_complete_correct_gradient_direction(self):
        """A regulariser must *penalise* deviation, not reward it."""
        lt = LinearTrend(
            tune_method="parametric",
            loss_factor_for_tune=1.0,
            n_changepoints=0,
        )
        with pm.Model() as model:
            f = _compile_potential(
                lt, _single_data(), model, "lt_0 - slope - loss", "lt_0 - slope"
            )
        # Moving away from mu must decrease the potential (negative gradient)
        assert f(1.5) < f(0.5)
        assert f(-0.5) < f(0.5)

    def test_individual_sums_groups(self):
        lt = LinearTrend(
            tune_method="parametric",
            loss_factor_for_tune=1.0,
            n_changepoints=0,
            pool_type="individual",
        )
        with pm.Model() as model:
            f = _compile_potential(
                lt, _multi_data(), model, "lt_0 - slope - loss", "lt_0 - slope"
            )
            value = f(np.array([1.5, 2.5]))  # deviations 1 and 2
        assert value == pytest.approx(-(1.0 + 4.0))

    def test_partial_negative_quadratic(self):
        lt = LinearTrend(
            tune_method="parametric",
            loss_factor_for_tune=1.0,
            n_changepoints=0,
            pool_type="partial",
        )
        with pm.Model() as model:
            f = _compile_potential(
                lt, _multi_data(), model, "lt_0 - slope - loss", "lt_0 - slope"
            )
            at_mu = f(np.array([0.5, 0.5]))
            at_d = f(np.array([1.5, 2.5]))
        assert at_mu == pytest.approx(0.0, abs=1e-6)
        assert at_d == pytest.approx(-5.0)

    def test_loss_factor_scales_penalty(self):
        lt = LinearTrend(
            tune_method="parametric",
            loss_factor_for_tune=3.0,
            n_changepoints=0,
        )
        with pm.Model() as model:
            f = _compile_potential(
                lt, _single_data(), model, "lt_0 - slope - loss", "lt_0 - slope"
            )
            value = f(1.5)
        assert value == pytest.approx(-3.0)

    def test_zero_loss_factor_disables_potential(self):
        lt = LinearTrend(
            tune_method="parametric",
            loss_factor_for_tune=0.0,
            n_changepoints=0,
        )
        with pm.Model() as model:
            f = _compile_potential(
                lt, _single_data(), model, "lt_0 - slope - loss", "lt_0 - slope"
            )
        assert f(2.5) == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# P0-3: seasonal regularisation scale
# ---------------------------------------------------------------------------


class TestSeasonalRegularizationScale:
    """The seasonal potential must use the same per-grid-point scale in all modes."""

    PERIOD = 60
    ORDER = 2
    BETA_MEAN = np.array([0.3, -0.2, 0.1, 0.4])

    @pytest.fixture()
    def fs_idata(self):
        beta_key = "fs_0 - beta"
        samples = np.tile(self.BETA_MEAN, (1, 10, 1))
        return _make_idata({beta_key: samples})

    def _expected_penalty(self, component, new_beta, n_groups=1, loss_factor=1.0):
        """Expected value: loss * (1/n_t) * sum_g min(0, ||old||^2 - ||new_g||^2)."""
        reg_ds = pd.DataFrame(
            {
                "ds": pd.date_range(
                    "2000-01-01", periods=math.ceil(self.PERIOD), freq="D"
                )
            }
        )
        reg_x = component._fourier_series(reg_ds)
        n_t = len(reg_ds)
        old = reg_x @ self.BETA_MEAN
        old_energy = float(old @ old)
        new = reg_x @ np.asarray(new_beta)
        new_energy = float(np.sum(new * new))
        return loss_factor * (1.0 / n_t) * min(0.0, old_energy - new_energy) * n_groups

    def _compile(self, pool_type, data, idata=None, tune_method="parametric"):
        fs = FourierSeasonality(
            period=self.PERIOD,
            series_order=self.ORDER,
            tune_method=tune_method,
            loss_factor_for_tune=1.0,
            pool_type=pool_type,
        )
        beta_key = "fs_0 - beta"
        if idata is None:
            idata = _make_idata({beta_key: np.tile(self.BETA_MEAN, (1, 10, 1))})
        priors = None
        if tune_method == "prior_from_idata":
            fs._assign_model_idx({})
            priors, _ = fs.transfer_prior(idata)
        model = pm.Model()
        with model:
            fs.definition(model, data, {}, priors=priors, idata=idata)
            beta = model.named_vars[beta_key]
            loss = model.named_vars[f"{beta_key} - loss"]
            f = pytensor.function([beta], loss)
        return fs, f

    def _idata_with_source_sd(self, source_sd):
        """Source posterior with mean BETA_MEAN and the given coefficient sds."""
        beta_key = "fs_0 - beta"
        source_sd = np.asarray(source_sd, dtype=float)
        rng = np.random.default_rng(0)
        noise = rng.normal(size=(2, 10, len(self.BETA_MEAN)))
        noise = noise - noise.mean(axis=(0, 1), keepdims=True)
        noise = noise / noise.std(axis=(0, 1), keepdims=True)
        samples = self.BETA_MEAN[None, None, :] + source_sd[None, None, :] * noise
        return _make_idata({beta_key: samples})

    @pytest.mark.parametrize("pool_type", ["complete", "partial", "individual"])
    def test_exact_scale(self, pool_type):
        data = _single_data() if pool_type == "complete" else _multi_data()
        fs, f = self._compile(pool_type, data)
        new_beta = 2.0 * self.BETA_MEAN  # 4x the energy -> penalty active
        if pool_type == "complete":
            value = f(new_beta)
            expected = self._expected_penalty(fs, new_beta, n_groups=1)
        else:
            value = f(np.stack([new_beta] * 2))
            expected = self._expected_penalty(fs, new_beta, n_groups=2)
        assert value == pytest.approx(expected)

    @pytest.mark.parametrize("pool_type", ["complete", "partial", "individual"])
    def test_zero_penalty_when_new_energy_not_larger(self, pool_type):
        data = _single_data() if pool_type == "complete" else _multi_data()
        _, f = self._compile(pool_type, data)
        smaller = 0.5 * self.BETA_MEAN  # lower energy -> penalty clamped at 0
        if pool_type == "complete":
            value = f(smaller)
        else:
            value = f(np.stack([smaller] * 2))
        assert value == pytest.approx(0.0, abs=1e-6)

    def test_consistency_across_pooling_modes(self):
        """Proportional amplitude rescaling -> identical penalty in all modes."""
        new_beta = 2.0 * self.BETA_MEAN
        values = {}
        for pool_type in ["complete", "partial", "individual"]:
            data = (
                _single_data() if pool_type == "complete" else _multi_data(n_series=1)
            )
            _, f = self._compile(pool_type, data)
            values[pool_type] = (
                f(new_beta) if pool_type == "complete" else f(new_beta[None, :])
            )
        assert values["partial"] == pytest.approx(values["complete"])
        assert values["individual"] == pytest.approx(values["complete"])

    def test_gate_inactive_when_history_covers_half_period(self):
        """No penalty when every series has at least half a period of data."""
        _fs, f = self._compile("complete", _single_data(n=40))  # 60 <= 2*40
        new_beta = 2.0 * self.BETA_MEAN
        assert f(new_beta) == pytest.approx(0.0, abs=1e-6)

    def test_scale_independent_of_sample_size(self):
        """Same penalty for different training sizes (both below the gate)."""
        fs_small, f_small = self._compile("complete", _single_data(n=10))
        _fs_large, f_large = self._compile("complete", _single_data(n=25))
        new_beta = 2.0 * self.BETA_MEAN
        assert f_small(new_beta) == pytest.approx(f_large(new_beta))
        assert f_small(new_beta) == pytest.approx(
            self._expected_penalty(fs_small, new_beta)
        )

    def _expected_individual_coefficient_penalty(
        self,
        component,
        new_beta,
        n_groups=1,
        loss_factor=1.0,
        source_mu=None,
        source_sd=None,
    ):
        """Individual cap with optional source posterior variance scaling."""
        reg_ds = pd.DataFrame(
            {
                "ds": pd.date_range(
                    "2000-01-01", periods=math.ceil(self.PERIOD), freq="D"
                )
            }
        )
        reg_x = component._fourier_series(reg_ds)
        n_t = len(reg_ds)
        coef_energy = np.sum(reg_x**2, axis=0)
        old_beta = (
            self.BETA_MEAN if source_mu is None else np.asarray(source_mu, dtype=float)
        )
        excess = np.minimum(
            0.0,
            old_beta**2 - np.asarray(new_beta, dtype=float) ** 2,
        )
        if source_sd is not None and np.any(np.asarray(source_sd, dtype=float) > 1e-12):
            sd = np.asarray(source_sd, dtype=float)
            excess = excess / (2.0 * np.maximum(sd**2, 1e-12))
        return loss_factor * (1.0 / n_t) * float(coef_energy @ excess) * n_groups

    def test_individual_caps_each_coefficient_at_transferred_energy(self):
        """Individual pooling penalizes a coefficient above its source energy."""
        data = _multi_data(n_series=2)
        fs, f_individual = self._compile("individual", data)
        # Total energy falls (0.30 -> 0.19) but coefficient 0 grows
        # (0.09 -> 0.16), so the aggregate cap is zero while the
        # per-coefficient cap is active.
        new_beta = np.array([0.4, 0.1, 0.1, 0.1])
        stacked = np.stack([new_beta, new_beta])
        expected = self._expected_individual_coefficient_penalty(
            fs, new_beta, n_groups=2
        )
        assert f_individual(stacked) == pytest.approx(expected)
        assert expected < 0.0

        _, f_partial = self._compile("partial", data)
        assert f_partial(stacked) == pytest.approx(0.0, abs=1e-6)

    def test_individual_penalizes_equal_energy_shape_redistribution(self):
        """Equal total energy but a different shape is penalized individually."""
        data = _multi_data(n_series=2)
        fs, f_individual = self._compile("individual", data)
        # Same total squared coefficient energy (0.09+0.04+0.01+0.16 = 0.30)
        # redistributed across coefficients; aggregate cap is exactly zero.
        new_beta = np.array([0.2, 0.3, 0.4, 0.1])
        stacked = np.stack([new_beta, new_beta])
        expected = self._expected_individual_coefficient_penalty(
            fs, new_beta, n_groups=2
        )
        assert f_individual(stacked) == pytest.approx(expected)
        assert expected < 0.0

        _, f_complete = self._compile("complete", _single_data())
        _, f_partial = self._compile("partial", data)
        assert f_complete(new_beta) == pytest.approx(0.0, abs=1e-6)
        assert f_partial(stacked) == pytest.approx(0.0, abs=1e-6)

    def test_individual_cap_respects_half_period_gate(self):
        """Per-coefficient redistribution cap stays off when history is long."""
        _, f_individual = self._compile("individual", _multi_data(n_per_series=40))
        new_beta = np.array([0.2, 0.3, 0.4, 0.1])
        assert f_individual(np.stack([new_beta, new_beta])) == pytest.approx(
            0.0, abs=1e-6
        )

    @pytest.mark.parametrize("tune_method", ["parametric", "prior_from_idata"])
    def test_individual_standardizes_cap_by_source_variance(self, tune_method):
        """Individual cap divides the energy excess by 2*source_sd^2."""
        data = _multi_data(n_series=2)
        idata = self._idata_with_source_sd([0.05, 0.10, 0.02, 0.08])
        fs, f_individual = self._compile(
            "individual", data, idata=idata, tune_method=tune_method
        )
        new_beta = 2.0 * self.BETA_MEAN
        stacked = np.stack([new_beta, new_beta])
        samples = idata["posterior"]["fs_0 - beta"].to_numpy()
        source_mu = samples.mean(axis=(1, 0))
        source_sd = samples.std(axis=(1, 0))
        expected = self._expected_individual_coefficient_penalty(
            fs,
            new_beta,
            n_groups=2,
            source_mu=source_mu,
            source_sd=source_sd,
        )
        assert f_individual(stacked) == pytest.approx(expected)
        unstandardized = self._expected_individual_coefficient_penalty(
            fs, new_beta, n_groups=2, source_mu=source_mu
        )
        assert f_individual(stacked) < unstandardized

    def test_individual_standardized_cap_respects_half_period_gate(self):
        """Variance-standardized cap still obeys the half-period gate."""
        data = _multi_data(n_per_series=40)
        idata = self._idata_with_source_sd([0.05, 0.10, 0.02, 0.08])
        _, f_individual = self._compile("individual", data, idata=idata)
        new_beta = 2.0 * self.BETA_MEAN
        assert f_individual(np.stack([new_beta, new_beta])) == pytest.approx(
            0.0, abs=1e-6
        )

    def test_individual_degenerate_source_sd_uses_unstandardized_cap(self):
        """A zero-spread source keeps the unstandardized energy cap."""
        data = _multi_data(n_series=2)
        fs, f_individual = self._compile("individual", data)
        new_beta = 2.0 * self.BETA_MEAN
        stacked = np.stack([new_beta, new_beta])
        expected = self._expected_individual_coefficient_penalty(
            fs, new_beta, n_groups=2
        )
        assert f_individual(stacked) == pytest.approx(expected)

    def test_individual_standardized_cap_gradient_matches_finite_difference(self):
        """The variance-standardized cap's symbolic gradient matches numerics."""
        data = _multi_data(n_series=1)
        idata = self._idata_with_source_sd([0.05, 0.10, 0.02, 0.08])
        fs = FourierSeasonality(
            period=self.PERIOD,
            series_order=self.ORDER,
            tune_method="parametric",
            loss_factor_for_tune=1.0,
            pool_type="individual",
        )
        beta_key = "fs_0 - beta"
        model = pm.Model()
        with model:
            fs.definition(model, data, {}, priors=None, idata=idata)
            beta = model.named_vars[beta_key]
            loss = model.named_vars[f"{beta_key} - loss"]
            fn = pytensor.function([beta], loss)
            grad_fn = pytensor.function([beta], pt.grad(loss, beta))
        point = np.stack([1.5 * self.BETA_MEAN])
        symbolic = np.asarray(grad_fn(point), dtype=float)
        eps = 1e-5
        numeric = np.zeros_like(point)
        for idx in np.ndindex(point.shape):
            plus = point.copy()
            minus = point.copy()
            plus[idx] += eps
            minus[idx] -= eps
            numeric[idx] = (float(fn(plus)) - float(fn(minus))) / (2.0 * eps)
        np.testing.assert_allclose(symbolic, numeric, rtol=1e-4, atol=1e-5)

    def test_phase_invariant_regularization_with_shift_for_tune(self):
        """Auto-enabled shift must not alter the seasonal energy penalty."""
        long_group = _single_data(n=40)
        short_group = _single_data(n=20).assign(series="s1")
        data = pd.concat([long_group, short_group], ignore_index=True)
        fs = FourierSeasonality(
            period=self.PERIOD,
            series_order=self.ORDER,
            tune_method="parametric",
            loss_factor_for_tune=1.0,
            pool_type="partial",
        )
        beta_key = "fs_0 - beta"
        model = pm.Model()
        with model:
            fs.definition(
                model,
                data,
                {},
                priors=None,
                idata=_make_idata({beta_key: np.tile(self.BETA_MEAN, (1, 10, 1))}),
            )
            shift = model.named_vars["fs_0 - shift"]
            beta = model.named_vars[beta_key]
            loss = model.named_vars[f"{beta_key} - loss"]
            fn = pytensor.function([beta, shift], loss, on_unused_input="ignore")
        new_beta = np.stack([2.0 * self.BETA_MEAN] * 2)
        value_zero = float(fn(new_beta, np.zeros(2)))
        value_shifted = float(fn(new_beta, np.array([0.0, 2.5])))
        assert value_zero == pytest.approx(value_shifted)
        # Only the short group is below the half-period gate.
        expected = self._expected_penalty(fs, 2.0 * self.BETA_MEAN, n_groups=1)
        assert value_zero == pytest.approx(expected)

    def test_phase_invariant_regularization_with_complete_auto_shift(self):
        """Complete under-covered auto shift keeps the phase-invariant cap."""
        fs = FourierSeasonality(
            period=self.PERIOD,
            series_order=self.ORDER,
            tune_method="parametric",
            loss_factor_for_tune=1.0,
            pool_type="complete",
        )
        data = _single_data(n=25)  # span 24 days: quarter <= span < half period
        beta_key = "fs_0 - beta"
        model = pm.Model()
        with model:
            fs.definition(
                model,
                data,
                {},
                priors=None,
                idata=_make_idata({beta_key: np.tile(self.BETA_MEAN, (1, 10, 1))}),
            )
            shift = model.named_vars["fs_0 - shift"]
            beta = model.named_vars[beta_key]
            loss = model.named_vars[f"{beta_key} - loss"]
            fn = pytensor.function([beta, shift], loss, on_unused_input="ignore")
        new_beta = 2.0 * self.BETA_MEAN
        value_zero = float(fn(new_beta, 0.0))
        value_shifted = float(fn(new_beta, 2.5))
        assert value_zero == pytest.approx(value_shifted)
        assert value_zero == pytest.approx(
            self._expected_penalty(fs, new_beta, n_groups=1)
        )
        # The full-period curve energy itself is invariant to the phase shift.
        reg_ds = pd.DataFrame(
            {
                "ds": pd.date_range(
                    "2000-01-01", periods=math.ceil(self.PERIOD), freq="D"
                )
            }
        )
        curve_zero = fs._fourier_series(reg_ds, 0.0) @ new_beta
        curve_shifted = fs._fourier_series(reg_ds, 2.5) @ new_beta
        assert float(curve_shifted @ curve_shifted) == pytest.approx(
            float(curve_zero @ curve_zero), rel=1e-9
        )


# ---------------------------------------------------------------------------
# P0-4: changepoint-transfer dispatch
# ---------------------------------------------------------------------------


class TestChangepointTransferDispatch:
    """Changepoint transfer must be governed by ``delta_tune_method`` only."""

    def _make_lt_idata(self):
        return _make_idata(
            {
                "lt_0 - slope": np.full((1, 10), 0.5),
                "lt_0 - delta": np.full((1, 10, 3), 0.1),
            }
        )

    def _priors(self):
        return {
            "prior_lt_0 - slope": pt.as_tensor(0.5),
            "prior_lt_0 - delta": pt.as_tensor(np.zeros(3)),
        }

    def _build_delta(self, pool_type, delta_tune_method):
        idata = self._make_lt_idata()
        priors = self._priors()
        data = _single_data() if pool_type == "complete" else _multi_data()
        lt = LinearTrend(
            tune_method="prior_from_idata",
            delta_tune_method=delta_tune_method,
            n_changepoints=3,
            pool_type=pool_type,
        )
        with pm.Model() as model:
            lt.definition(model, data, {}, priors=priors, idata=idata)
            delta = model.named_vars["lt_0 - delta"]
        return model, delta

    @pytest.mark.parametrize(
        "pool_type",
        ["complete", "partial", "individual"],
    )
    def test_none_disables_transfer(self, pool_type):
        """delta_tune_method=None -> no changepoint transfer, free Laplace RV."""
        model, delta = self._build_delta(pool_type, None)
        assert delta in model.free_RVs

    @pytest.mark.parametrize("pool_type", ["complete", "partial"])
    def test_prior_from_idata_transfers(self, pool_type):
        """delta_tune_method='prior_from_idata' -> delta fixed to the prior."""
        model, delta = self._build_delta(pool_type, "prior_from_idata")
        assert delta not in model.free_RVs

    def test_individual_prior_from_idata_free_laplace(self):
        """Individual pooling: free per-group Laplace centered at the prior."""
        model, delta = self._build_delta("individual", "prior_from_idata")
        assert delta in model.free_RVs
        assert isinstance(delta.owner.op, pm.Laplace)

    @pytest.mark.parametrize(
        "pool_type",
        ["complete", "partial", "individual"],
    )
    def test_parametric_transfers_params(self, pool_type):
        """delta_tune_method='parametric' -> free Laplace with transferred params."""
        model, delta = self._build_delta(pool_type, "parametric")
        assert delta in model.free_RVs
        assert isinstance(delta.owner.op, pm.Laplace)

    @pytest.mark.parametrize(
        "pool_type",
        ["complete", "partial", "individual"],
    )
    def test_tune_method_differs_from_delta_tune_method(self, pool_type):
        """tune_method='prior_from_idata' but delta_tune_method=None -> no
        changepoint transfer, regardless of what the slope does."""
        lt = LinearTrend(
            tune_method="prior_from_idata",
            delta_tune_method=None,
            n_changepoints=3,
            pool_type=pool_type,
        )
        idxs: dict[str, int] = {}
        lt._assign_model_idx(idxs)
        names = lt._get_prior_var_names()
        assert names == ["lt_0 - slope"]


# ---------------------------------------------------------------------------
# P0-5: slope-transfer definition
# ---------------------------------------------------------------------------


class TestSlopeTransferDefinition:
    """The transferred quantity is the end-of-history slope of the source."""

    SLOPE = np.array([[0.1, 0.2, 0.3, 0.4]])  # (1 chain, 4 draws)
    DELTA = np.array(
        [
            [
                [0.05, 0.1, -0.2],
                [0.0, 0.1, 0.1],
                [-0.1, 0.2, 0.3],
                [0.2, -0.05, 0.0],
            ]
        ]
    )  # (1, 4, 3)

    def _make_idata_with_delta(self):
        return _make_idata(
            {
                "lt_0 - slope": self.SLOPE,
                "lt_0 - delta": self.DELTA,
            }
        )

    def test_left_side_transfers_end_of_history_slope(self):
        """delta_side='left': end slope = slope + sum(delta) (all changepoints
        precede the end of history)."""
        lt = LinearTrend(n_changepoints=3, delta_side="left")
        lt.model_idx = 0
        slope_mean, slope_sd = lt._get_slope_params_from_idata(
            self._make_idata_with_delta()
        )
        end_slopes = self.SLOPE + self.DELTA.sum(axis=-1)
        assert slope_mean == pytest.approx(end_slopes.mean())
        assert slope_sd == pytest.approx(end_slopes.std())

    def test_right_side_transfers_base_slope(self):
        """delta_side='right': the slope parameter already is the end slope."""
        lt = LinearTrend(n_changepoints=3, delta_side="right")
        lt.model_idx = 0
        slope_mean, slope_sd = lt._get_slope_params_from_idata(
            self._make_idata_with_delta()
        )
        assert slope_mean == pytest.approx(self.SLOPE.mean())
        assert slope_sd == pytest.approx(self.SLOPE.std())

    def test_missing_delta_posterior_leaves_slope_unchanged(self):
        """If the posterior has no delta variable, the raw slope is used."""
        lt = LinearTrend(n_changepoints=3, delta_side="left")
        lt.model_idx = 0
        slope_mean, slope_sd = lt._get_slope_params_from_idata(_slope_idata(mu=0.5))
        assert slope_mean == pytest.approx(0.5)
        assert slope_sd == pytest.approx(0.0, abs=1e-6)

    def test_override_mean_skips_adjustment(self):
        lt = LinearTrend(
            n_changepoints=3,
            delta_side="left",
            override_slope_mean_for_tune=np.array(7.0),
        )
        lt.model_idx = 0
        slope_mean, _ = lt._get_slope_params_from_idata(self._make_idata_with_delta())
        assert slope_mean == pytest.approx(7.0)


# ---------------------------------------------------------------------------
# Left-side prior_from_idata joint-prior slope transfer
# ---------------------------------------------------------------------------


class TestPriorFromIdataLeftSlopeTransfer:
    """The joint ``prior_from_idata`` path must transfer ``slope + sum(delta)``.

    ``transfer_prior`` is the single derivation used by ``fit()`` and the
    artifact writer, so its per-variable moments and draw digest must reflect
    the transformed source draws (and stay raw ``slope`` on ``delta_side=
    'right'``).
    """

    N_DRAWS = 40

    @staticmethod
    def _source():
        rng = np.random.default_rng(1234)
        slope = rng.normal(0.4, 0.1, (2, TestPriorFromIdataLeftSlopeTransfer.N_DRAWS))
        delta = rng.normal(
            0.05, 0.03, (2, TestPriorFromIdataLeftSlopeTransfer.N_DRAWS, 3)
        )
        idata = _make_idata({"lt_0 - slope": slope, "lt_0 - delta": delta})
        return idata, slope, delta

    @staticmethod
    def _expected_digest(blocks):
        flat = [
            np.asarray(block, dtype=float).reshape(block.shape[0] * block.shape[1], -1)
            for block in blocks
        ]
        joint = np.concatenate(flat, axis=1)
        return hashlib.sha256(
            np.ascontiguousarray(joint, dtype=np.float64).tobytes()
        ).hexdigest()

    @pytest.mark.parametrize("delta_tune_method", [None, "prior_from_idata"])
    def test_left_side_uses_slope_plus_sum_delta(self, delta_tune_method):
        idata, slope, delta = self._source()
        lt = LinearTrend(
            tune_method="prior_from_idata",
            delta_tune_method=delta_tune_method,
            n_changepoints=3,
            delta_side="left",
        )
        _, summary = lt.transfer_prior(idata)
        expected_slope = slope + delta.sum(axis=-1)
        flat = expected_slope.reshape(-1)

        slope_moments = summary["variables"]["lt_0 - slope"]
        assert np.asarray(slope_moments["mean"])[0] == pytest.approx(flat.mean())
        assert np.asarray(slope_moments["sd"])[0] == pytest.approx(
            np.sqrt(np.var(flat, ddof=1))
        )
        # The transformed mean really differs from the raw source slope.
        assert not np.isclose(flat.mean(), slope.mean())

        expected_keys = ["lt_0 - slope"]
        blocks = [expected_slope]
        if delta_tune_method == "prior_from_idata":
            expected_keys.append("lt_0 - delta")
            blocks.append(delta)
        assert summary["mapping"] == {var: f"prior_{var}" for var in expected_keys}
        assert summary["source_draws_sha256"] == self._expected_digest(blocks)
        # The caller's source posterior is not mutated.
        assert np.array_equal(idata["posterior"]["lt_0 - slope"].to_numpy(), slope)
        assert np.array_equal(idata["posterior"]["lt_0 - delta"].to_numpy(), delta)

    @pytest.mark.parametrize("delta_tune_method", [None, "prior_from_idata"])
    def test_right_side_keeps_raw_slope_draws(self, delta_tune_method):
        idata, slope, delta = self._source()
        lt = LinearTrend(
            tune_method="prior_from_idata",
            delta_tune_method=delta_tune_method,
            n_changepoints=3,
            delta_side="right",
        )
        _, summary = lt.transfer_prior(idata)
        flat = slope.reshape(-1)
        slope_moments = summary["variables"]["lt_0 - slope"]
        assert np.asarray(slope_moments["mean"])[0] == pytest.approx(flat.mean())
        assert np.asarray(slope_moments["sd"])[0] == pytest.approx(
            np.sqrt(np.var(flat, ddof=1))
        )
        blocks = [slope]
        if delta_tune_method == "prior_from_idata":
            blocks.append(delta)
        assert summary["source_draws_sha256"] == self._expected_digest(blocks)

    def test_prior_node_draws_use_transformed_source(self):
        """The built MVN prior itself (not just its summary) uses the sum."""
        idata, slope, delta = self._source()
        expected = (slope + delta.sum(axis=-1)).reshape(-1)
        lt = LinearTrend(
            tune_method="prior_from_idata",
            n_changepoints=3,
            delta_side="left",
        )
        with pm.Model() as model:
            priors = lt.transfer_prior(idata, model=model)[0]
            draws = pm.draw(
                priors["prior_lt_0 - slope"],
                draws=4000,
                random_seed=7,
            )
        draws = np.asarray(draws, dtype=float).reshape(-1)
        # 4000 normal draws: sampling error is well within these tolerances.
        assert draws.mean() == pytest.approx(expected.mean(), abs=0.02)
        assert draws.std() == pytest.approx(expected.std(ddof=1), abs=0.02)
        assert not np.isclose(draws.mean(), slope.mean(), atol=0.02)

    def test_fit_records_the_same_left_side_prior_summary(self):
        idata, slope, delta = self._source()
        n = 40
        data = pd.DataFrame(
            {
                "ds": pd.date_range("2020-01-01", periods=n, freq="D"),
                "y": 5.0 + 0.4 * np.arange(n) / n,
                "series": "target",
            }
        )
        target = LinearTrend(
            tune_method="prior_from_idata",
            delta_tune_method="prior_from_idata",
            n_changepoints=3,
            delta_side="left",
        )
        target.fit(
            data,
            method="map",
            idata=idata,
            random_seed=42,
            progressbar=False,
        )
        recorded = target.transfer_prior_info
        expected_slope = (slope + delta.sum(axis=-1)).reshape(-1)
        rec_slope = recorded["variables"]["lt_0 - slope"]
        assert np.asarray(rec_slope["mean"])[0] == pytest.approx(expected_slope.mean())
        assert np.asarray(rec_slope["sd"])[0] == pytest.approx(
            np.sqrt(np.var(expected_slope, ddof=1))
        )
        assert recorded["source_draws_sha256"] == self._expected_digest(
            [slope + delta.sum(axis=-1), delta]
        )
        # Re-deriving through the public helper matches the fit's record.
        fresh = LinearTrend(
            tune_method="prior_from_idata",
            delta_tune_method="prior_from_idata",
            n_changepoints=3,
            delta_side="left",
        )
        _, rederived = fresh.transfer_prior(idata)
        assert rederived["source_draws_sha256"] == recorded["source_draws_sha256"]
        assert rederived["mapping"] == recorded["mapping"]
        assert rederived["variables"]["lt_0 - slope"] == rec_slope


# ---------------------------------------------------------------------------
# Missing transfer source variables must not leave potential locals unbound
# ---------------------------------------------------------------------------


class TestMissingTransferSourceVariables:
    """Dropped source variables must fall back cleanly, never raise UnboundLocal."""

    @pytest.mark.parametrize("pool_type", ["complete", "partial", "individual"])
    def test_missing_source_slope_with_prior_from_idata(self, pool_type):
        data = _single_data() if pool_type == "complete" else _multi_data()
        idata = _make_idata({"unrelated": np.zeros((1, 4))})
        lt = LinearTrend(
            tune_method="prior_from_idata",
            loss_factor_for_tune=1.0,
            n_changepoints=0,
            pool_type=pool_type,
        )
        with pm.Model() as model:
            lt.definition(model, data, {}, priors=None, idata=idata)
            slope_name = (
                "lt_0 - slope_shared" if pool_type == "partial" else "lt_0 - slope"
            )
            assert model.named_vars[slope_name] in model.free_RVs
            assert "lt_0 - slope - loss" not in model.named_vars

    @pytest.mark.parametrize("pool_type", ["complete", "partial", "individual"])
    def test_missing_slope_key_with_nonempty_priors(self, pool_type):
        data = _single_data() if pool_type == "complete" else _multi_data()
        idata = _make_idata({"unrelated": np.zeros((1, 4))})
        priors = {"prior_unrelated": pt.as_tensor(1.0)}
        lt = LinearTrend(
            tune_method="prior_from_idata",
            loss_factor_for_tune=1.0,
            n_changepoints=0,
            pool_type=pool_type,
        )
        with pm.Model() as model:
            lt.definition(model, data, {}, priors=priors, idata=idata)
            slope_name = (
                "lt_0 - slope_shared" if pool_type == "partial" else "lt_0 - slope"
            )
            assert model.named_vars[slope_name] in model.free_RVs
            assert "lt_0 - slope - loss" not in model.named_vars

    @pytest.mark.parametrize("pool_type", ["complete", "partial", "individual"])
    def test_missing_delta_key_with_slope_prior(self, pool_type):
        data = _single_data() if pool_type == "complete" else _multi_data()
        idata = _make_idata({"lt_0 - slope": np.full((1, 6), 0.5)})
        priors = {"prior_lt_0 - slope": pt.as_tensor(0.5)}
        lt = LinearTrend(
            tune_method="prior_from_idata",
            delta_tune_method="prior_from_idata",
            n_changepoints=2,
            pool_type=pool_type,
        )
        with pm.Model() as model:
            lt.definition(model, data, {}, priors=priors, idata=idata)
            delta = model.named_vars["lt_0 - delta"]
            assert delta in model.free_RVs

    @pytest.mark.parametrize("pool_type", ["complete", "partial", "individual"])
    def test_missing_source_slope_with_parametric(self, pool_type):
        data = _single_data() if pool_type == "complete" else _multi_data()
        idata = _make_idata({"unrelated": np.zeros((1, 4))})
        lt = LinearTrend(
            tune_method="parametric",
            loss_factor_for_tune=1.0,
            n_changepoints=0,
            pool_type=pool_type,
        )
        with pm.Model() as model:
            lt.definition(model, data, {}, priors=None, idata=idata)
            slope_name = (
                "lt_0 - slope_shared" if pool_type == "partial" else "lt_0 - slope"
            )
            assert model.named_vars[slope_name] in model.free_RVs
            assert "lt_0 - slope - loss" not in model.named_vars


class TestMissingTransferSourceVariablesOtherComponents:
    """The same dropped-source guards hold for Fourier and constant leaves."""

    @pytest.mark.parametrize("pool_type", ["complete", "partial", "individual"])
    def test_fourier_missing_source_beta_skips_potential(self, pool_type):
        data = _single_data() if pool_type == "complete" else _multi_data()
        idata = _make_idata({"unrelated": np.zeros((1, 4))})
        fs = FourierSeasonality(
            period=7,
            series_order=2,
            tune_method="prior_from_idata",
            loss_factor_for_tune=1.0,
            pool_type=pool_type,
        )
        with pm.Model() as model:
            fs.definition(model, data, {}, priors=None, idata=idata)
            rv_name = "fs_0 - beta_shared" if pool_type == "partial" else "fs_0 - beta"
            assert model.named_vars[rv_name] in model.free_RVs
            assert "fs_0 - beta - loss" not in model.named_vars

    def test_missing_prior_key_with_other_component_prior(self):
        from vangja.components import (
            BetaConstant,
            FlatTrend,
            NormalConstant,
            UniformConstant,
        )

        components = [
            FlatTrend(tune_method="prior_from_idata"),
            NormalConstant(mu=0, sd=1, tune_method="prior_from_idata"),
            UniformConstant(lower=0, upper=1, tune_method="prior_from_idata"),
            BetaConstant(lower=0, upper=1, tune_method="prior_from_idata"),
            FourierSeasonality(7, 2, tune_method="prior_from_idata"),
            LinearTrend(tune_method="prior_from_idata", n_changepoints=0),
        ]
        idata = _make_idata({"unrelated": np.zeros((1, 4))})
        priors = {"prior_something_else": pt.as_tensor(1.0)}
        for component in components:
            with pm.Model() as model:
                component.definition(
                    model, _single_data(), {}, priors=priors, idata=idata
                )
                assert model.named_vars
