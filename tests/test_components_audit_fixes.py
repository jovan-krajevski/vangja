"""Regression tests for the component audit fixes (F1-F12 and provenance hooks)."""

from __future__ import annotations

import re

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest

from vangja.components import (
    BetaConstant,
    FlatTrend,
    FourierSeasonality,
    LinearTrend,
    NormalConstant,
    UniformConstant,
)

UNSAFE_NAME = re.compile(r"[,.[\]]")


def _idata(posterior: dict[str, np.ndarray]) -> az.InferenceData:
    return az.from_dict({"posterior": posterior})


def _single_data(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": np.zeros(n),
            "t": np.linspace(0.0, 1.0, n),
            "series": "s",
        }
    )


def _multi_data(n: int = 30, n_groups: int = 2) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    frames = []
    for idx in range(n_groups):
        frames.append(
            pd.DataFrame(
                {
                    "ds": dates,
                    "y": np.zeros(n),
                    "t": np.linspace(0.0, 1.0, n),
                    "series": f"s{idx}",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _fit_data(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": 0.75 + rng.normal(0.0, 0.03, n),
            "series": "s",
        }
    )


def _future(n: int = 6) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ds": pd.date_range("2020-02-01", periods=n, freq="D"),
            "t": np.linspace(0.0, 1.0, n),
        }
    )


def _rv_scale(var) -> float:
    """Last input of a scalar-scale PyMC distribution RV (e.g. HalfNormal)."""
    return float(np.asarray(var.owner.inputs[-1].eval()))


# ---------------------------------------------------------------------------
# F1: squeeze-tolerant MAP/MCMC prediction for NormalConstant/BetaConstant
# ---------------------------------------------------------------------------


class TestConstantSqueezedPrediction:
    @pytest.mark.parametrize(
        "factory, key",
        [
            (lambda pool: NormalConstant(pool_type=pool), "nc_0 - c"),
            (lambda pool: BetaConstant(0, 1, pool_type=pool), "bc_0 - c"),
        ],
    )
    @pytest.mark.parametrize("pool_type", ["partial", "individual"])
    def test_predict_map_squeezed_scalar(self, factory, key, pool_type):
        component = factory(pool_type)
        component.model_idx = 0
        component.groups_ = {0: "s"}
        component.n_groups = 1
        out = component._predict_map(_future(), {key: np.array(0.4)})
        np.testing.assert_allclose(out, np.full((1, 6), 0.4))

    @pytest.mark.parametrize(
        "factory, key",
        [
            (lambda pool: NormalConstant(pool_type=pool), "nc_0 - c"),
            (lambda pool: BetaConstant(0, 1, pool_type=pool), "bc_0 - c"),
        ],
    )
    @pytest.mark.parametrize("pool_type", ["partial", "individual"])
    def test_predict_mcmc_squeezed_scalar(self, factory, key, pool_type):
        component = factory(pool_type)
        component.model_idx = 0
        component.groups_ = {0: "s"}
        component.n_groups = 1
        # Squeezed to (chain, draw), no explicit group axis.
        trace = _idata({key: np.full((2, 3), 0.4)})
        out = component._predict_mcmc(_future(), trace)
        np.testing.assert_allclose(out, np.full((1, 6), 0.4))

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: NormalConstant(pool_type="partial"),
            lambda: NormalConstant(pool_type="individual"),
            lambda: BetaConstant(0, 1, pool_type="partial"),
            lambda: BetaConstant(0, 1, pool_type="individual"),
        ],
        ids=["nc_partial", "nc_individual", "bc_partial", "bc_individual"],
    )
    def test_mapx_single_series_fit_predict(self, factory):
        component = factory()
        component.fit(
            _fit_data(),
            method="mapx",
            scaler="minmax",
            random_seed=1,
            progressbar=False,
        )
        pred = component.predict(horizon=5)
        assert "yhat_0" in pred.columns
        assert np.all(np.isfinite(pred["yhat_0"].to_numpy(dtype=float)))


# ---------------------------------------------------------------------------
# F2: delta-only prior_from_idata transfer declaration
# ---------------------------------------------------------------------------


class TestLinearTrendDeltaOnlyPriorTransfer:
    @pytest.mark.parametrize("pool_type", ["complete", "partial"])
    def test_delta_only_declared_and_deterministic(self, pool_type):
        lt = LinearTrend(
            n_changepoints=2,
            tune_method=None,
            delta_tune_method="prior_from_idata",
            pool_type=pool_type,
        )
        assert lt.needs_priors() is True
        idxs: dict[str, int] = {}
        lt._assign_model_idx(idxs)
        assert lt._get_prior_var_names() == ["lt_0 - delta"]

        source = _idata(
            {"lt_0 - delta": np.random.default_rng(0).normal(0.0, 0.1, (1, 20, 2))}
        )
        priors, summary = lt.transfer_prior(source)
        assert summary["mapping"] == {"lt_0 - delta": "prior_lt_0 - delta"}
        data = _single_data() if pool_type == "complete" else _multi_data()
        with pm.Model() as model:
            lt.definition(model, data, {}, priors, source)
            delta = model.named_vars["lt_0 - delta"]
        assert delta not in model.free_RVs

    def test_delta_only_individual_is_free_laplace(self):
        lt = LinearTrend(
            n_changepoints=2,
            tune_method=None,
            delta_tune_method="prior_from_idata",
            pool_type="individual",
        )
        source = _idata(
            {"lt_0 - delta": np.random.default_rng(1).normal(0.0, 0.1, (1, 20, 2))}
        )
        priors, _ = lt.transfer_prior(source)
        with pm.Model() as model:
            lt.definition(model, _multi_data(), {}, priors, source)
            delta = model.named_vars["lt_0 - delta"]
        assert delta in model.free_RVs
        assert isinstance(delta.owner.op, pm.Laplace)

    def test_needs_priors_false_without_changepoints(self):
        lt = LinearTrend(
            n_changepoints=0,
            tune_method=None,
            delta_tune_method="prior_from_idata",
        )
        assert lt.needs_priors() is False
        idxs: dict[str, int] = {}
        lt._assign_model_idx(idxs)
        assert lt._get_prior_var_names() == []

    def test_prior_source_overrides_empty_for_delta_only(self):
        lt = LinearTrend(
            n_changepoints=2,
            tune_method=None,
            delta_tune_method="prior_from_idata",
            delta_side="left",
        )
        idxs: dict[str, int] = {}
        lt._assign_model_idx(idxs)
        source = _idata(
            {
                "lt_0 - slope": np.zeros((1, 5)),
                "lt_0 - delta": np.zeros((1, 5, 2)),
            }
        )
        assert lt._prior_source_overrides(source) == {}

    def test_prior_var_names_slope_then_delta(self):
        lt = LinearTrend(
            n_changepoints=2,
            tune_method="prior_from_idata",
            delta_tune_method="prior_from_idata",
        )
        idxs: dict[str, int] = {}
        lt._assign_model_idx(idxs)
        assert lt._get_prior_var_names() == ["lt_0 - slope", "lt_0 - delta"]


# ---------------------------------------------------------------------------
# F3: partial + individual delta pool + prior_from_idata shape
# ---------------------------------------------------------------------------


def test_partial_individual_delta_prior_from_idata_shapes():
    lt = LinearTrend(
        n_changepoints=3,
        pool_type="partial",
        delta_pool_type="individual",
        tune_method="prior_from_idata",
        delta_tune_method="prior_from_idata",
    )
    source = _idata(
        {"lt_0 - delta": np.random.default_rng(2).normal(0.0, 0.1, (1, 20, 3))}
    )
    priors, _ = lt.transfer_prior(source)
    data = _multi_data()
    with pm.Model() as model:
        out = lt.definition(model, data, {}, priors, source)
        delta = model.named_vars["lt_0 - delta"]
    assert delta.type.shape == (2, 3)
    assert isinstance(delta.owner.op, pm.Laplace)
    assert out.type.shape == (len(data),)


# ---------------------------------------------------------------------------
# F4: FourierSeasonality.shift_for_tune
# ---------------------------------------------------------------------------


class TestFourierShiftForTune:
    @pytest.mark.parametrize("pool_type", ["complete", "partial", "individual"])
    def test_shift_var_created_under_transfer(self, pool_type):
        data = _single_data() if pool_type == "complete" else _multi_data()
        fs = FourierSeasonality(
            period=20,
            series_order=2,
            pool_type=pool_type,
            tune_method="parametric",
            shift_for_tune=True,
        )
        source = _idata(
            {"fs_0 - beta": np.random.default_rng(3).normal(0.5, 0.2, (1, 10, 4))}
        )
        with pm.Model() as model:
            fs.definition(model, data, {}, None, source)
            shift = model.named_vars["fs_0 - shift"]
            names = [v.name for v in model.free_RVs] + [
                d.name for d in model.deterministics
            ]
        assert shift in model.free_RVs
        assert isinstance(shift.owner.op, pm.Normal)
        if pool_type == "complete":
            assert shift.type.shape == ()
        else:
            assert shift.type.shape == (2,)
        assert all(not UNSAFE_NAME.search(name) for name in names)

    def test_no_shift_var_without_transfer(self):
        fs = FourierSeasonality(period=20, series_order=2, shift_for_tune=True)
        with pm.Model() as model:
            fs.definition(model, _single_data(), {}, None, None)
        assert "fs_0 - shift" not in model.named_vars

        source = _idata(
            {"fs_0 - beta": np.random.default_rng(4).normal(0.5, 0.2, (1, 10, 4))}
        )
        fs_no_shift = FourierSeasonality(
            period=20,
            series_order=2,
            tune_method="parametric",
            shift_for_tune=False,
        )
        with pm.Model() as model:
            fs_no_shift.definition(model, _single_data(), {}, None, source)
        assert "fs_0 - shift" not in model.named_vars

    def test_symbolic_basis_order_matches_numpy(self):
        fs = FourierSeasonality(period=10, series_order=3)
        data = _single_data(5)
        x_numpy = fs._fourier_series(data)
        shift = pt.scalar("shift")
        x_symbolic = fs._fourier_series(data, shift)
        fn = pytensor.function([shift], x_symbolic)
        assert x_numpy.shape == (5, 6)
        assert fn(0.0).shape == (5, 6)
        np.testing.assert_allclose(fn(0.0), x_numpy)
        assert not np.allclose(fn(3.0), x_numpy)

    def test_predict_map_uses_shift_and_changes_predictions(self):
        fs = FourierSeasonality(period=10, series_order=2, shift_for_tune=True)
        fs.model_idx = 0
        fs.groups_ = {0: "s"}
        fs.n_groups = 1
        future = _future()
        beta = np.array([1.0, -0.5, 0.2, 0.3])
        no_shift = fs._predict_map(future, {"fs_0 - beta": beta})
        shifted = fs._predict_map(
            future, {"fs_0 - beta": beta, "fs_0 - shift": np.array(2.5)}
        )
        assert not np.allclose(shifted, no_shift)
        expected = fs._fourier_series(future, 2.5) @ beta
        np.testing.assert_allclose(shifted[0], expected)

    def test_predict_map_partial_selects_group_shift_and_tolerates_squeeze(self):
        fs = FourierSeasonality(
            period=10, series_order=2, pool_type="partial", shift_for_tune=True
        )
        fs.model_idx = 0
        fs.groups_ = {0: "a", 1: "b"}
        fs.n_groups = 2
        future = _future()
        beta = np.array([[1.0, 0.5, 0.2, 0.1], [0.5, -0.2, 0.3, 0.0]])
        out = fs._predict_map(
            future,
            {"fs_0 - beta": beta, "fs_0 - shift": np.array([0.0, 2.5])},
        )
        np.testing.assert_allclose(out[0], fs._fourier_series(future, 0.0) @ beta[0])
        np.testing.assert_allclose(out[1], fs._fourier_series(future, 2.5) @ beta[1])

        # Singleton group with squeezed scalar shift and coefficient vector.
        fs.groups_ = {0: "a"}
        fs.n_groups = 1
        squeezed = fs._predict_map(
            future,
            {"fs_0 - beta": beta[0], "fs_0 - shift": np.array(2.5)},
        )
        np.testing.assert_allclose(
            squeezed[0], fs._fourier_series(future, 2.5) @ beta[0]
        )

    def test_predict_mcmc_uses_per_group_shift(self):
        fs = FourierSeasonality(
            period=10, series_order=2, pool_type="partial", shift_for_tune=True
        )
        fs.model_idx = 0
        fs.groups_ = {0: "a", 1: "b"}
        fs.n_groups = 2
        future = _future()
        beta = np.array([[1.0, 0.5, 0.2, 0.1], [0.5, -0.2, 0.3, 0.0]])
        trace = _idata(
            {
                "fs_0 - beta": beta[None, None, :, :],
                "fs_0 - shift": np.array([[[0.0, 2.5]]]),
            }
        )
        out = fs._predict_mcmc(future, trace)
        np.testing.assert_allclose(out[0], fs._fourier_series(future, 0.0) @ beta[0])
        np.testing.assert_allclose(out[1], fs._fourier_series(future, 2.5) @ beta[1])

    def test_auto_shift_disabled_for_complete_and_homogeneous_coverage(self):
        source = _idata(
            {"fs_0 - beta": np.random.default_rng(11).normal(0.5, 0.2, (1, 10, 4))}
        )
        # Complete pooling with a long history (>= half a period) identifies
        # phase on its own and keeps the shift disabled.
        complete = FourierSeasonality(
            period=365.25, series_order=2, tune_method="parametric"
        )
        with pm.Model() as model:
            complete.definition(model, _single_data(400), {}, None, source)
        assert "fs_0 - shift" not in model.named_vars

        # Complete pooling with a too-short history (< quarter period) refuses
        # the shift as well.
        complete_short = FourierSeasonality(
            period=365.25, series_order=2, tune_method="parametric"
        )
        with pm.Model() as model:
            complete_short.definition(model, _single_data(80), {}, None, source)
        assert "fs_0 - shift" not in model.named_vars

        # Partial/individual transfer components enable per-group shifts for
        # homogeneous long, homogeneous under-covered and mixed coverage
        # (H-FOLLOW-025 measurement policy).
        for case_data in (
            _multi_data(400, 2),
            _multi_data(91, 2),
            pd.concat(
                [_multi_data(400, 1), _multi_data(100, 1).assign(series="s1")],
                ignore_index=True,
            ),
        ):
            fs = FourierSeasonality(
                period=365.25,
                series_order=2,
                pool_type="partial",
                tune_method="parametric",
            )
            with pm.Model() as model:
                fs.definition(model, case_data, {}, None, source)
            assert "fs_0 - shift" in model.named_vars

        # Partial pooling with a too-short group (< period / 8) refuses the shift.
        too_short = FourierSeasonality(
            period=365.25,
            series_order=2,
            pool_type="partial",
            tune_method="parametric",
        )
        with pm.Model() as model:
            mixed_short = _multi_data(20, 1)
            long_group = _multi_data(400, 1).assign(series="s1")
            too_short.definition(
                model,
                pd.concat([mixed_short, long_group], ignore_index=True),
                {},
                None,
                source,
            )
        assert "fs_0 - shift" not in model.named_vars

    def test_auto_shift_enabled_for_mixed_coverage_with_scaled_prior(self):
        source = _idata(
            {"fs_0 - beta": np.random.default_rng(12).normal(0.5, 0.2, (1, 10, 4))}
        )
        long_group = _multi_data(400, 1)
        short_group = _multi_data(100, 1).assign(series="s1")
        data = pd.concat([long_group, short_group], ignore_index=True)
        fs = FourierSeasonality(
            period=365.25,
            series_order=2,
            pool_type="partial",
            tune_method="parametric",
        )
        assert fs.shift_for_tune is None
        with pm.Model() as model:
            fs.definition(model, data, {}, None, source)
            shift = model.named_vars["fs_0 - shift"]
            location = np.asarray(shift.owner.inputs[-2].eval(), dtype=float)
            scale = np.asarray(shift.owner.inputs[-1].eval(), dtype=float)
        assert shift in model.free_RVs
        np.testing.assert_allclose(location, [0.0, 0.0])
        np.testing.assert_allclose(scale, [365.25 / (2 * 399), 365.25 / (2 * 99)])

    def test_auto_shift_enabled_for_undercovered_complete_transfer(self):
        source = _idata(
            {"fs_0 - beta": np.random.default_rng(15).normal(0.5, 0.2, (1, 10, 4))}
        )
        fs = FourierSeasonality(period=365.25, series_order=2, tune_method="parametric")
        assert fs.shift_for_tune is None
        with pm.Model() as model:
            fs.definition(model, _single_data(120), {}, None, source)
            shift = model.named_vars["fs_0 - shift"]
            location = float(np.asarray(shift.owner.inputs[-2].eval(), dtype=float))
            scale = float(np.asarray(shift.owner.inputs[-1].eval(), dtype=float))
        assert shift in model.free_RVs
        assert shift.type.shape == ()
        assert location == pytest.approx(0.0)
        assert scale == pytest.approx(365.25 / (2 * 119))

    def test_explicit_false_disables_auto_shift(self):
        source = _idata(
            {"fs_0 - beta": np.random.default_rng(13).normal(0.5, 0.2, (1, 10, 4))}
        )
        long_group = _multi_data(400, 1)
        short_group = _multi_data(100, 1).assign(series="s1")
        data = pd.concat([long_group, short_group], ignore_index=True)
        fs = FourierSeasonality(
            period=365.25,
            series_order=2,
            pool_type="partial",
            tune_method="parametric",
            shift_for_tune=False,
        )
        with pm.Model() as model:
            fs.definition(model, data, {}, None, source)
        assert "fs_0 - shift" not in model.named_vars

    def test_explicit_shift_prior_scale_uses_calendar_span(self):
        fs = FourierSeasonality(
            period=20,
            series_order=2,
            tune_method="parametric",
            shift_for_tune=True,
        )
        source = _idata(
            {"fs_0 - beta": np.random.default_rng(14).normal(0.5, 0.2, (1, 10, 4))}
        )
        data = _single_data(10)
        with pm.Model() as model:
            fs.definition(model, data, {}, None, source)
            shift = model.named_vars["fs_0 - shift"]
            scale = float(np.asarray(shift.owner.inputs[-1].eval()))
        assert shift in model.free_RVs
        assert scale == pytest.approx(20 / (2 * 9))

    def test_shift_prior_scale_uses_calendar_span_not_row_count(self):
        fs = FourierSeasonality(
            period=60,
            series_order=2,
            tune_method="parametric",
            shift_for_tune=True,
        )
        source = _idata(
            {"fs_0 - beta": np.random.default_rng(16).normal(0.5, 0.2, (1, 10, 4))}
        )
        # 10 rows spread over 54 days: span-based resolution, not 10-row count.
        data = pd.DataFrame(
            {
                "ds": pd.date_range("2020-01-01", periods=10, freq="6D"),
                "y": np.zeros(10),
                "series": "s",
            }
        )
        with pm.Model() as model:
            fs.definition(model, data, {}, None, source)
            shift = model.named_vars["fs_0 - shift"]
            scale = float(np.asarray(shift.owner.inputs[-1].eval()))
        assert shift in model.free_RVs
        assert scale == pytest.approx(60 / (2 * 54))

    def test_shift_prior_location_measures_source_target_phase_offset(self):
        period = 7.0
        series_order = 2
        true_shift = 1.5
        beta = np.array([1.0, 0.5, 0.2, -0.1])
        dates = pd.date_range("2020-01-01", periods=21, freq="D")
        t_days = (dates - pd.Timestamp("1970-01-01")).days.to_numpy(dtype=float)
        columns = []
        for harmonic in range(1, series_order + 1):
            angle = 2 * np.pi * harmonic * (t_days + true_shift) / period
            columns.extend([np.sin(angle), np.cos(angle)])
        y = np.column_stack(columns) @ beta + 0.05 * np.arange(len(dates))
        data = pd.DataFrame(
            {"ds": dates, "y": y, "t": np.linspace(0.0, 1.0, len(dates)), "series": "s"}
        )
        fs = FourierSeasonality(
            period=period,
            series_order=series_order,
            tune_method="parametric",
            shift_for_tune=True,
        )
        fs.groups_ = {0: "s"}
        fs.n_groups = 1
        fs.group = np.zeros(len(data), dtype=int)
        assert fs._shift_prior_location(data, beta) == pytest.approx(
            true_shift, abs=0.05
        )
        source = _idata({"fs_0 - beta": np.tile(beta, (1, 10, 1))})
        with pm.Model() as model:
            fs.definition(model, data, {}, None, source)
            shift = model.named_vars["fs_0 - shift"]
            location = float(np.asarray(shift.owner.inputs[-2].eval()))
            scale = float(np.asarray(shift.owner.inputs[-1].eval()))
        assert location == pytest.approx(true_shift, abs=0.05)
        assert scale == pytest.approx(period / (2 * 20))

    def test_shift_prior_location_falls_back_to_zero_without_information(self):
        fs = FourierSeasonality(
            period=20,
            series_order=2,
            tune_method="parametric",
            shift_for_tune=True,
        )
        beta = np.array([1.0, 0.5, 0.2, -0.1])
        data = _single_data(30)
        fs.groups_ = {0: "s"}
        fs.n_groups = 1
        fs.group = np.zeros(len(data), dtype=int)
        assert fs._shift_prior_location(data, beta) == 0.0


# ---------------------------------------------------------------------------
# Fourier partial co-learning hierarchy scale (A20)
# ---------------------------------------------------------------------------


class TestFourierCoLearningHierarchyScale:
    def _data(self, *, include_flag: bool) -> pd.DataFrame:
        data = _multi_data(n=30, n_groups=2)
        source_rows = data[data["series"] == "s0"].copy()
        source_rows["series"] = "source"
        data = pd.concat([data, source_rows], ignore_index=True)
        data.attrs["include_source_in_target"] = include_flag
        return data

    def test_co_learning_scale_uses_source_sd_without_double_shrinkage(self):
        rng = np.random.default_rng(7)
        samples = rng.normal(0.0, 0.008, (1, 500, 4))
        source = _idata({"fs_0 - beta": samples})
        expected = samples.std(axis=(1, 0))

        def scale_for(
            *, include_flag: bool, loss: float, shrinkage: float
        ) -> np.ndarray:
            fs = FourierSeasonality(
                365.25,
                2,
                pool_type="partial",
                tune_method="parametric",
                shrinkage_strength=shrinkage,
                loss_factor_for_tune=loss,
            )
            with pm.Model() as model:
                fs.definition(
                    model, self._data(include_flag=include_flag), {}, None, source
                )
                var = model.named_vars["fs_0 - beta_sigma"]
                return np.asarray(var.owner.inputs[-1].eval(), dtype=float).reshape(-1)

        # Co-learning unregularized: source_sd itself (no second shrinkage).
        np.testing.assert_allclose(
            scale_for(include_flag=True, loss=0.0, shrinkage=10.0),
            expected,
            rtol=0.05,
        )
        # Transfer-only: original source_sd / shrinkage_strength.
        np.testing.assert_allclose(
            scale_for(include_flag=False, loss=0.0, shrinkage=10.0),
            expected / 10.0,
            rtol=0.05,
        )
        # Amplitude-capped co-learning keeps the shrinkage division.
        np.testing.assert_allclose(
            scale_for(include_flag=True, loss=1.0, shrinkage=10.0),
            expected / 10.0,
            rtol=0.05,
        )
        # shrinkage_strength < 1 still widens in co-learning.
        np.testing.assert_allclose(
            scale_for(include_flag=True, loss=0.0, shrinkage=0.5),
            expected / 0.5,
            rtol=0.05,
        )


# ---------------------------------------------------------------------------
# F5: UniformConstant partial transfer group scale
# ---------------------------------------------------------------------------


class TestUniformConstantPartialTransferScale:
    @pytest.mark.parametrize("tune_method", ["parametric", "prior_from_idata"])
    def test_c_sigma_scale_uses_source_sd(self, tune_method):
        rng = np.random.default_rng(5)
        shapes = {
            "narrow": rng.normal(0.5, 0.05, (1, 500)),
            "wide": rng.normal(0.5, 0.20, (1, 500)),
        }
        scales = {}
        for name, samples in shapes.items():
            uc = UniformConstant(
                0,
                1,
                pool_type="partial",
                tune_method=tune_method,
                shrinkage_strength=2,
            )
            source = _idata({"uc_0 - c": samples})
            priors = (
                {"prior_uc_0 - c": pt.as_tensor(0.5)}
                if tune_method == "prior_from_idata"
                else None
            )
            with pm.Model() as model:
                uc.definition(model, _multi_data(), {}, priors, source)
                scale = _rv_scale(model.named_vars["uc_0 - c_sigma"])
            scales[name] = scale
            assert scale == pytest.approx(float(np.std(samples)) / 2, rel=0.05)
        assert scales["narrow"] != scales["wide"]

    def test_zero_source_sd_gets_positive_floor(self):
        uc = UniformConstant(0, 1, pool_type="partial", tune_method="parametric")
        source = _idata({"uc_0 - c": np.full((1, 100), 0.5)})
        with pm.Model() as model:
            uc.definition(model, _multi_data(), {}, None, source)
            scale = _rv_scale(model.named_vars["uc_0 - c_sigma"])
        assert scale > 0.0
        assert scale == pytest.approx(1e-6)

    def test_untuned_fallback_is_range_heuristic(self):
        uc = UniformConstant(0, 2, pool_type="partial", shrinkage_strength=1)
        with pm.Model() as model:
            uc.definition(model, _multi_data(), {}, None, None)
            scale = _rv_scale(model.named_vars["uc_0 - c_sigma"])
        assert scale == pytest.approx((2.0 - 0.0) / 4 / 1)

    def test_anchored_partial_c_sigma_has_tenth_range_floor(self):
        uc = UniformConstant(
            -1,
            1,
            pool_type="partial",
            shared_anchor=0.5,
            shrinkage_strength=1000,
        )
        with pm.Model() as model:
            uc.definition(model, _multi_data(), {}, None, None)
            scale = _rv_scale(model.named_vars["uc_0 - c_sigma"])
        assert scale == pytest.approx((1.0 - (-1.0)) / 10)

        # Ordinary shrinkage above the floor still follows range/4/shrinkage.
        uc = UniformConstant(
            -1,
            1,
            pool_type="partial",
            shared_anchor=0.5,
            shrinkage_strength=2,
        )
        with pm.Model() as model:
            uc.definition(model, _multi_data(), {}, None, None)
            scale = _rv_scale(model.named_vars["uc_0 - c_sigma"])
        assert scale == pytest.approx((1.0 - (-1.0)) / 4 / 2)

        # Unanchored partial pooling keeps the old extreme-shrinkage scale.
        uc = UniformConstant(-1, 1, pool_type="partial", shrinkage_strength=1000)
        with pm.Model() as model:
            uc.definition(model, _multi_data(), {}, None, None)
            scale = _rv_scale(model.named_vars["uc_0 - c_sigma"])
        assert scale == pytest.approx((1.0 - (-1.0)) / 4 / 1000)


# ---------------------------------------------------------------------------
# F6: bounded constant prior_from_idata respects support
# ---------------------------------------------------------------------------


class TestBoundedConstantsPriorSupport:
    @pytest.mark.parametrize("pool_type", ["complete", "partial"])
    @pytest.mark.parametrize("prior_value, clipped", [(2.0, 1.0), (-1.0, 0.0)])
    def test_uniform_prior_from_idata_clipped(self, pool_type, prior_value, clipped):
        uc = UniformConstant(0, 1, pool_type=pool_type, tune_method="prior_from_idata")
        data = _single_data() if pool_type == "complete" else _multi_data()
        with pm.Model() as model:
            uc.definition(
                model,
                data,
                {},
                {"prior_uc_0 - c": pt.as_tensor(prior_value)},
                None,
            )
            if pool_type == "complete":
                value = float(np.asarray(model.named_vars["uc_0 - c"].eval()))
                assert value == pytest.approx(clipped)
            else:
                shared = float(np.asarray(model.named_vars["uc_0 - c_shared"].eval()))
                assert shared == pytest.approx(clipped)
                draws = np.asarray(
                    pm.draw(
                        model.named_vars["uc_0 - c"],
                        draws=50,
                        random_seed=0,
                    ),
                    dtype=float,
                )
                assert draws.min() >= 0.0
                assert draws.max() <= 1.0

    @pytest.mark.parametrize("pool_type", ["complete", "partial"])
    @pytest.mark.parametrize("prior_value, clipped", [(2.0, 0.999), (-1.0, 0.001)])
    def test_beta_prior_from_idata_clipped(self, pool_type, prior_value, clipped):
        bc = BetaConstant(0, 1, pool_type=pool_type, tune_method="prior_from_idata")
        data = _single_data() if pool_type == "complete" else _multi_data()
        with pm.Model() as model:
            bc.definition(
                model,
                data,
                {},
                {"prior_bc_0 - c": pt.as_tensor(prior_value)},
                None,
            )
            if pool_type == "complete":
                beta_value = float(np.asarray(model.named_vars["bc_0 - beta"].eval()))
                c_value = float(np.asarray(model.named_vars["bc_0 - c"].eval()))
                assert beta_value == pytest.approx(clipped)
                assert 0.0 <= c_value <= 1.0
            else:
                mu_beta = float(np.asarray(model.named_vars["bc_0 - mu_beta"].eval()))
                assert mu_beta == pytest.approx(clipped)
                beta_draws = np.asarray(
                    pm.draw(model.named_vars["bc_0 - beta"], draws=50, random_seed=0),
                    dtype=float,
                )
                c_draws = np.asarray(
                    pm.draw(model.named_vars["bc_0 - c"], draws=50, random_seed=0),
                    dtype=float,
                )
                assert beta_draws.min() >= 0.001
                assert beta_draws.max() <= 0.999
                assert c_draws.min() >= 0.0
                assert c_draws.max() <= 1.0


# ---------------------------------------------------------------------------
# F7: partial delta pool parametric shared delta uses Laplace
# ---------------------------------------------------------------------------


def test_partial_delta_pool_parametric_uses_laplace():
    source = _idata(
        {
            "lt_0 - slope": np.full((1, 20), 0.2),
            "lt_0 - delta": np.random.default_rng(6).normal(0.0, 0.1, (1, 20, 3)),
        }
    )
    lt = LinearTrend(
        n_changepoints=3,
        pool_type="partial",
        delta_pool_type="partial",
        delta_tune_method="parametric",
    )
    with pm.Model() as model:
        lt.definition(model, _multi_data(), {}, None, source)
        shared = model.named_vars["lt_0 - delta_shared"]
    assert shared in model.free_RVs
    assert isinstance(shared.owner.op, pm.Laplace)
    assert shared.type.shape == (3,)


# ---------------------------------------------------------------------------
# F8: no orphan tau when transferred partial deltas have delta_sd=None
# ---------------------------------------------------------------------------


class TestNoOrphanTau:
    @pytest.mark.parametrize("delta_pool_type", ["complete", "partial", "individual"])
    def test_partial_parametric_delta_sd_none_has_no_tau(self, delta_pool_type):
        source = _idata(
            {
                "lt_0 - slope": np.full((1, 20), 0.2),
                "lt_0 - delta": np.random.default_rng(7).normal(0.0, 0.1, (1, 20, 3)),
            }
        )
        lt = LinearTrend(
            n_changepoints=3,
            pool_type="partial",
            delta_pool_type=delta_pool_type,
            delta_tune_method="parametric",
            delta_sd=None,
        )
        with pm.Model() as model:
            lt.definition(model, _multi_data(), {}, None, source)
        assert "lt_0 - tau" not in model.named_vars
        assert all(var.name != "lt_0 - tau" for var in model.free_RVs)

    @pytest.mark.parametrize("delta_pool_type", ["complete", "partial", "individual"])
    def test_partial_prior_from_idata_delta_sd_none_has_no_tau(self, delta_pool_type):
        source = _idata(
            {"lt_0 - delta": np.random.default_rng(8).normal(0.0, 0.1, (1, 20, 3))}
        )
        lt = LinearTrend(
            n_changepoints=3,
            pool_type="partial",
            delta_pool_type=delta_pool_type,
            tune_method=None,
            delta_tune_method="prior_from_idata",
            delta_sd=None,
        )
        priors, _ = lt.transfer_prior(source)
        with pm.Model() as model:
            lt.definition(model, _multi_data(), {}, priors, source)
        assert "lt_0 - tau" not in model.named_vars
        assert all(var.name != "lt_0 - tau" for var in model.free_RVs)

    def test_untuned_partial_still_creates_tau(self):
        lt = LinearTrend(
            n_changepoints=3,
            pool_type="partial",
            delta_pool_type="partial",
            delta_sd=None,
        )
        with pm.Model() as model:
            lt.definition(model, _multi_data(), {}, None, None)
            tau = model.named_vars["lt_0 - tau"]
        assert tau in model.free_RVs


# ---------------------------------------------------------------------------
# F9: complete-pooling changepoint grid from one representative series
# ---------------------------------------------------------------------------


def test_complete_pooling_changepoint_grid_monotonic_from_first_series():
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    rows = []
    for i in range(30):
        for name in ("a", "b"):
            rows.append(
                {
                    "ds": dates[i],
                    "y": 0.0,
                    "t": i / 29.0,
                    "series": name,
                }
            )
    data = pd.DataFrame(rows)
    lt = LinearTrend(n_changepoints=4, pool_type="complete", changepoint_range=0.8)
    with pm.Model() as model:
        lt.definition(model, data, {}, None, None)
    first = data[data["series"] == data["series"].iloc[0]]
    hist_size = int(np.floor(first.shape[0] * 0.8))
    idx = np.linspace(0, hist_size - 1, 5).round().astype(int)
    expected = np.array(first.iloc[idx]["t"].tail(-1))
    assert np.all(np.diff(lt.s) > 0)
    np.testing.assert_allclose(lt.s, expected)


# ---------------------------------------------------------------------------
# F10: anchored partial UniformConstant with a single group can deviate
# ---------------------------------------------------------------------------


class TestAnchoredPartialSingleGroup:
    def test_single_group_offset_affects_c(self):
        uc = UniformConstant(
            -2, 2, pool_type="partial", shared_anchor=1.0, shrinkage_strength=1
        )
        with pm.Model() as model:
            uc.definition(model, _single_data(), {}, None, None)
            c_offset = model.named_vars["uc_0 - c_offset"]
            c_sigma = model.named_vars["uc_0 - c_sigma"]
            c = model.named_vars["uc_0 - c"]
            fn = pytensor.function([c_offset, c_sigma], c)
            at_zero = fn(np.array([0.0]), 0.5)
            at_half = fn(np.array([0.5]), 0.5)
        assert np.isclose(float(np.asarray(at_zero).ravel()[0]), 1.0)
        assert np.isclose(float(np.asarray(at_half).ravel()[0]), 1.25)
        assert not np.allclose(at_zero, at_half)

    def test_multi_group_offsets_still_mean_centered(self):
        uc = UniformConstant(
            -2, 2, pool_type="partial", shared_anchor=1.0, shrinkage_strength=1
        )
        data = _multi_data(n_groups=2)
        with pm.Model() as model:
            uc.definition(model, data, {}, None, None)
            c_offset = model.named_vars["uc_0 - c_offset"]
            c_sigma = model.named_vars["uc_0 - c_sigma"]
            c = model.named_vars["uc_0 - c"]
            fn = pytensor.function([c_offset, c_sigma], c)
            centered = fn(np.array([0.5, 0.5]), 0.5)
        np.testing.assert_allclose(centered, np.ones(2))


# ---------------------------------------------------------------------------
# F11: BetaConstant bounds validation and Beta-space hierarchical scale
# ---------------------------------------------------------------------------


class TestBetaConstantValidationAndScale:
    @pytest.mark.parametrize(
        "lower, upper",
        [
            (1.0, 1.0),
            (2.0, 1.0),
            (np.nan, 1.0),
            (0.0, np.inf),
        ],
    )
    def test_invalid_bounds_raise(self, lower, upper):
        with pytest.raises(ValueError, match="lower < upper"):
            BetaConstant(lower, upper)

    def test_partial_scale_uses_beta_prior_spread(self):
        scales = {}
        for alpha, beta in [(0.5, 0.5), (20.0, 20.0)]:
            bc = BetaConstant(0, 1, alpha=alpha, beta=beta, pool_type="partial")
            with pm.Model() as model:
                bc.definition(model, _multi_data(), {}, None, None)
                scale = _rv_scale(model.named_vars["bc_0 - beta_sigma"])
            expected = float(
                np.sqrt(alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1.0)))
            )
            assert scale == pytest.approx(expected, rel=0.05)
            scales[(alpha, beta)] = scale
        assert scales[(0.5, 0.5)] != scales[(20.0, 20.0)]

    @pytest.mark.parametrize("tune_method", ["parametric", "prior_from_idata"])
    def test_partial_scale_uses_source_beta_space_sd(self, tune_method):
        rng = np.random.default_rng(9)
        shapes = {
            "narrow": np.clip(rng.normal(0.5, 0.03, (1, 500)), 0.01, 0.99),
            "wide": np.clip(rng.normal(0.5, 0.15, (1, 500)), 0.01, 0.99),
        }
        scales = {}
        for name, samples in shapes.items():
            bc = BetaConstant(
                0,
                1,
                pool_type="partial",
                tune_method=tune_method,
                shrinkage_strength=1,
            )
            source = _idata({"bc_0 - c": samples})
            priors = (
                {"prior_bc_0 - c": pt.as_tensor(0.5)}
                if tune_method == "prior_from_idata"
                else None
            )
            with pm.Model() as model:
                bc.definition(model, _multi_data(), {}, priors, source)
                scale = _rv_scale(model.named_vars["bc_0 - beta_sigma"])
            scales[name] = scale
            assert scale == pytest.approx(float(np.std(samples)), rel=0.05)
        assert scales["narrow"] != scales["wide"]

    def test_zero_source_spread_floor_positive(self):
        bc = BetaConstant(0, 1, pool_type="partial", tune_method="parametric")
        source = _idata({"bc_0 - c": np.full((1, 100), 0.5)})
        with pm.Model() as model:
            bc.definition(model, _multi_data(), {}, None, source)
            scale = _rv_scale(model.named_vars["bc_0 - beta_sigma"])
        assert scale > 0.0


# ---------------------------------------------------------------------------
# F12: direct definition(priors, idata=None) falls back cleanly
# ---------------------------------------------------------------------------


def test_definition_with_priors_and_no_idata_does_not_dereference_idata():
    cases = [
        (
            "nc_partial",
            NormalConstant(
                mu=0, sd=1, pool_type="partial", tune_method="prior_from_idata"
            ),
            _multi_data(),
            {"prior_nc_0 - c": pt.as_tensor(0.5)},
        ),
        (
            "fs_complete",
            FourierSeasonality(7, 2, tune_method="prior_from_idata"),
            _single_data(),
            {"prior_fs_0 - beta": pt.as_tensor(np.zeros(4))},
        ),
        (
            "fs_partial",
            FourierSeasonality(
                7, 2, pool_type="partial", tune_method="prior_from_idata"
            ),
            _multi_data(),
            {"prior_fs_0 - beta": pt.as_tensor(np.zeros(4))},
        ),
        (
            "lt_complete",
            LinearTrend(n_changepoints=2, tune_method="prior_from_idata"),
            _single_data(),
            {
                "prior_lt_0 - slope": pt.as_tensor(0.1),
                "prior_lt_0 - delta": pt.as_tensor(np.zeros(2)),
            },
        ),
        (
            "lt_partial",
            LinearTrend(
                n_changepoints=2,
                pool_type="partial",
                tune_method="prior_from_idata",
            ),
            _multi_data(),
            {
                "prior_lt_0 - slope": pt.as_tensor(0.1),
                "prior_lt_0 - delta": pt.as_tensor(np.zeros(2)),
            },
        ),
        (
            "uc_partial",
            UniformConstant(0, 1, pool_type="partial", tune_method="prior_from_idata"),
            _multi_data(),
            {"prior_uc_0 - c": pt.as_tensor(0.5)},
        ),
        (
            "bc_partial",
            BetaConstant(0, 1, pool_type="partial", tune_method="prior_from_idata"),
            _multi_data(),
            {"prior_bc_0 - c": pt.as_tensor(0.5)},
        ),
    ]
    for name, component, data, priors in cases:
        with pm.Model() as model:
            component.definition(model, data.copy(), {}, priors, None)
        assert model.named_vars, name


# ---------------------------------------------------------------------------
# F13: interior nonzero starts for signed Normal/Beta constants
# ---------------------------------------------------------------------------


class TestSignedConstantInteriorInitval:
    def test_normal_constant_native_initvals_break_zero_saddle(self):
        single = _single_data()
        multi = _multi_data()
        expectations = {
            "complete": ("nc_0 - c", 0.1, ()),
            "partial": ("nc_0 - c_shared", 0.1, ()),
            "individual": ("nc_0 - c", np.full(2, 0.1), (2,)),
        }
        for pool_type, (name, expected, shape) in expectations.items():
            nc = NormalConstant(mu=0.0, sd=1.0, pool_type=pool_type)
            data = single if pool_type == "complete" else multi
            with pm.Model() as model:
                nc.definition(model, data, {}, None, None)
                out = nc._get_raw_product_initval({}, model)
                default_init = nc._get_initval({}, model)
            assert set(out) == {name}, pool_type
            assert np.shape(out[name]) == shape, pool_type
            np.testing.assert_allclose(out[name], expected)
            # The A17 location hook is raw-product-only; the only non-raw
            # Normal start added is the partial group-scale init (A18), never
            # the free location variable itself.
            if pool_type == "partial":
                assert set(default_init) == {"nc_0 - c_sigma"}
                assert default_init["nc_0 - c_sigma"] == pytest.approx(1.0)
            else:
                assert default_init == {}

    def test_normal_constant_nonzero_mu_is_kept(self):
        nc = NormalConstant(mu=2.0, sd=0.5, pool_type="complete")
        with pm.Model() as model:
            nc.definition(model, _single_data(), {}, None, None)
            out = nc._get_raw_product_initval({}, model)
        np.testing.assert_allclose(out["nc_0 - c"], 2.0)

    @pytest.mark.parametrize("tune_method", ["parametric", "prior_from_idata"])
    def test_normal_constant_transfer_branches_keep_own_start(self, tune_method):
        rng = np.random.default_rng(4)
        source = _idata({"nc_0 - c": rng.normal(0.4, 0.1, (1, 100))})
        nc = NormalConstant(
            mu=0.0, sd=1.0, pool_type="partial", tune_method=tune_method
        )
        priors = (
            {"prior_nc_0 - c": pt.as_tensor(0.4)}
            if tune_method == "prior_from_idata"
            else None
        )
        with pm.Model() as model:
            nc.definition(model, _multi_data(), {}, priors, source)
            assert nc._get_raw_product_initval({}, model) == {}

    def test_beta_constant_native_initvals_break_zero_saddle(self):
        single = _single_data()
        multi = _multi_data()
        expectations = {
            "complete": ("bc_0 - beta", 0.55, ()),
            "partial": ("bc_0 - mu_beta", 0.55, ()),
            "individual": ("bc_0 - beta", np.full(2, 0.55), (2,)),
        }
        for pool_type, (name, expected, shape) in expectations.items():
            bc = BetaConstant(-1, 1, 1, 1, pool_type=pool_type)
            data = single if pool_type == "complete" else multi
            with pm.Model() as model:
                bc.definition(model, data, {}, None, None)
                out = bc._get_raw_product_initval({}, model)
                assert bc._get_initval({}, model) == {}
            assert set(out) == {name}, pool_type
            assert np.shape(out[name]) == shape, pool_type
            np.testing.assert_allclose(out[name], expected)

    def test_beta_constant_nonzero_spanning_intervals_use_midpoint(self):
        for lower, upper in ((0.0, 1.0), (0.5, 1.5), (-2.0, -1.0)):
            bc = BetaConstant(lower, upper, 1, 1, pool_type="complete")
            with pm.Model() as model:
                bc.definition(model, _single_data(), {}, None, None)
                out = bc._get_raw_product_initval({}, model)
            np.testing.assert_allclose(out["bc_0 - beta"], 0.5)

    def test_beta_constant_asymmetric_zero_spanning_interval(self):
        bc = BetaConstant(-1.0, 2.0, 1, 1, pool_type="complete")
        with pm.Model() as model:
            bc.definition(model, _single_data(), {}, None, None)
            out = bc._get_raw_product_initval({}, model)
        # c_seed = 0.1 * farthest_bound = 0.2 -> beta = (0.2 + 1) / 3.
        np.testing.assert_allclose(out["bc_0 - beta"], 0.4)

    @pytest.mark.parametrize("tune_method", ["parametric", "prior_from_idata"])
    def test_beta_constant_transfer_branches_keep_own_start(self, tune_method):
        rng = np.random.default_rng(5)
        source = _idata(
            {"bc_0 - c": np.clip(rng.normal(0.4, 0.1, (1, 200)), -0.9, 0.9)}
        )
        bc = BetaConstant(-1, 1, 1, 1, pool_type="partial", tune_method=tune_method)
        priors = (
            {"prior_bc_0 - c": pt.as_tensor(0.4)}
            if tune_method == "prior_from_idata"
            else None
        )
        with pm.Model() as model:
            bc.definition(model, _multi_data(), {}, priors, source)
            assert bc._get_raw_product_initval({}, model) == {}

    def test_centered_product_keeps_default_normal_beta_starts(self):
        single = _single_data()
        for constant, expected_key in (
            (NormalConstant(0.0, 1.0, pool_type="complete"), "nc_0 - c"),
            (BetaConstant(-1, 1, 1, 1, pool_type="complete"), "bc_0 - beta"),
        ):
            centered = FlatTrend(
                intercept_mean=0.5, intercept_sd=0.1, pool_type="complete"
            ) + constant ** FourierSeasonality(
                30.0, 2, beta_mean=0.0, beta_sd=0.5, pool_type="complete"
            )
            raw = FlatTrend(
                intercept_mean=0.5, intercept_sd=0.1, pool_type="complete"
            ) + constant * FourierSeasonality(
                30.0, 2, beta_mean=0.0, beta_sd=0.5, pool_type="complete"
            )
            with pm.Model() as centered_model:
                centered.definition(
                    centered_model,
                    single.copy(),
                    {"ft": 0, "fs": 0, "nc": 0, "bc": 0},
                    None,
                    None,
                )
                assert expected_key not in centered._get_initval({}, centered_model)
            with pm.Model() as raw_model:
                raw.definition(
                    raw_model,
                    single.copy(),
                    {"ft": 0, "fs": 0, "nc": 0, "bc": 0},
                    None,
                    None,
                )
                assert expected_key in raw._get_initval({}, raw_model)

    @pytest.mark.parametrize(
        "factory, c_key, beta_key, beta_prefix",
        [
            (
                lambda: NormalConstant(0.0, 1.0, pool_type="complete"),
                "nc_0 - c",
                "fs_0 - beta",
                "nc_",
            ),
            (
                lambda: BetaConstant(-1, 1, 1, 1, pool_type="complete"),
                "bc_0 - c",
                "fs_0 - beta",
                "bc_",
            ),
        ],
        ids=["normal", "beta"],
    )
    def test_raw_product_constant_does_not_stay_at_zero_saddle(
        self, factory, c_key, beta_key, beta_prefix
    ):
        rng = np.random.default_rng(0)
        dates = pd.date_range("2020-01-01", periods=180, freq="D")
        t = np.arange(len(dates))
        y = 2.0 + 0.4 * np.sin(2 * np.pi * t / 30.0) + rng.normal(0, 0.02, len(dates))
        data = pd.DataFrame({"ds": dates, "y": y, "series": "a"})
        model = FlatTrend(
            intercept_mean=0.5, intercept_sd=0.1, pool_type="complete"
        ) + factory() * FourierSeasonality(
            30.0,
            2,
            beta_mean=0.0,
            beta_sd=0.5,
            pool_type="complete",
            shrinkage_strength=1,
        )
        model.fit(
            data,
            scaler="maxabs",
            scale_mode="complete",
            method="mapx",
            random_seed=42,
            progressbar=False,
        )
        c_value = float(np.asarray(model.map_approx[c_key]).reshape(-1)[0])
        beta = np.asarray(model.map_approx[beta_key], dtype=float).reshape(-1)
        assert abs(c_value) > 0.05
        assert np.max(np.abs(beta)) > 1e-3
        future = model.predict(horizon=10)
        assert np.all(np.isfinite(future["yhat_0"].to_numpy(dtype=float)))


class TestNormalConstantPartialHierarchy:
    @pytest.mark.parametrize(
        "shrinkage, expected",
        [(1.0, 1.0), (5.0, 0.2), (10.0, 0.1), (100.0, 0.1), (1000.0, 0.1)],
    )
    def test_partial_c_sigma_init_has_tenth_sd_floor(self, shrinkage, expected):
        nc = NormalConstant(
            mu=0.0, sd=1.0, pool_type="partial", shrinkage_strength=shrinkage
        )
        with pm.Model() as model:
            nc.definition(model, _multi_data(), {}, None, None)
            init = nc._get_initval({}, model)
        assert set(init) == {"nc_0 - c_sigma"}
        assert init["nc_0 - c_sigma"] == pytest.approx(expected)

    def test_partial_c_sigma_init_uses_source_sd_when_transferred(self):
        source = _idata({"nc_0 - c": np.full((1, 10), 0.4)})
        nc = NormalConstant(
            mu=0.0,
            sd=1.0,
            pool_type="partial",
            tune_method="parametric",
            override_sd_for_tune=0.05,
            shrinkage_strength=1000,
        )
        with pm.Model() as model:
            nc.definition(model, _multi_data(), {}, None, source)
            init = nc._get_initval({}, model)
        assert init["nc_0 - c_sigma"] == pytest.approx(0.005)

    def test_partial_multi_group_offsets_are_mean_centered(self):
        nc = NormalConstant(
            mu=0.0, sd=1.0, pool_type="partial", shrinkage_strength=1000
        )
        with pm.Model() as model:
            nc.definition(model, _multi_data(), {}, None, None)
            c_shared = model.named_vars["nc_0 - c_shared"]
            c_offset = model.named_vars["nc_0 - c_offset"]
            c_sigma = model.named_vars["nc_0 - c_sigma"]
            c = model.named_vars["nc_0 - c"]
            fn = pytensor.function([c_shared, c_offset, c_sigma], c)
            values = fn(0.25, np.array([1.5, -0.5]), 0.4)
            shifted = fn(0.25, np.array([3.5, 1.5]), 0.4)
        np.testing.assert_allclose(values, [0.65, -0.15])
        np.testing.assert_allclose(values, shifted)
        assert float(np.mean(values)) == pytest.approx(0.25)

    def test_partial_single_group_offset_is_not_centered_away(self):
        nc = NormalConstant(
            mu=0.0, sd=1.0, pool_type="partial", shrinkage_strength=1000
        )
        with pm.Model() as model:
            nc.definition(model, _single_data(), {}, None, None)
            c_shared = model.named_vars["nc_0 - c_shared"]
            c_offset = model.named_vars["nc_0 - c_offset"]
            c_sigma = model.named_vars["nc_0 - c_sigma"]
            c = model.named_vars["nc_0 - c"]
            fn = pytensor.function([c_shared, c_offset, c_sigma], c)
            values = fn(0.25, np.array([0.5]), 0.4)
        np.testing.assert_allclose(values, [0.45])


# ---------------------------------------------------------------------------
# Initval keys are strings and reach the optimizer
# ---------------------------------------------------------------------------


class TestInitvalStringNames:
    def test_flat_trend_initval_keys_are_strings_and_keep_shapes(self):
        ft = FlatTrend()
        with pm.Model() as model:
            ft.definition(model, _single_data(), {}, None, None)
        result = ft._get_initval({"intercept_0": 3.5}, model)
        assert set(result) == {"ft_0 - intercept"}
        assert all(isinstance(key, str) for key in result)
        assert result["ft_0 - intercept"] == pytest.approx(3.5)

        ft_individual = FlatTrend(pool_type="individual")
        with pm.Model() as model:
            ft_individual.definition(model, _multi_data(), {}, None, None)
        result = ft_individual._get_initval(
            {"intercept_0": 1.5, "intercept_1": 2.5}, model
        )
        assert set(result) == {"ft_0 - intercept"}
        assert all(isinstance(key, str) for key in result)
        np.testing.assert_allclose(result["ft_0 - intercept"], [1.5, 2.5])

    def test_linear_trend_initval_keys_are_strings_and_keep_shapes(self):
        lt = LinearTrend(n_changepoints=0)
        with pm.Model() as model:
            lt.definition(model, _single_data(), {}, None, None)
        result = lt._get_initval({"slope_0": 0.4, "intercept_0": 1.2}, model)
        assert set(result) == {"lt_0 - slope", "lt_0 - intercept"}
        assert all(isinstance(key, str) for key in result)
        assert result["lt_0 - slope"] == pytest.approx(0.4)
        assert result["lt_0 - intercept"] == pytest.approx(1.2)

        lt_partial = LinearTrend(n_changepoints=0, pool_type="partial")
        with pm.Model() as model:
            lt_partial.definition(model, _multi_data(), {}, None, None)
        result = lt_partial._get_initval(
            {"slope_0": 0.1, "slope_1": 0.2, "intercept_0": 1.0, "intercept_1": 2.0},
            model,
        )
        assert set(result) == {"lt_0 - intercept"}
        np.testing.assert_allclose(result["lt_0 - intercept"], [1.0, 2.0])

        lt_individual = LinearTrend(n_changepoints=0, pool_type="individual")
        with pm.Model() as model:
            lt_individual.definition(model, _multi_data(), {}, None, None)
        result = lt_individual._get_initval(
            {"slope_0": 0.1, "slope_1": 0.2, "intercept_0": 1.0, "intercept_1": 2.0},
            model,
        )
        assert set(result) == {"lt_0 - slope", "lt_0 - intercept"}
        np.testing.assert_allclose(result["lt_0 - slope"], [0.1, 0.2])
        np.testing.assert_allclose(result["lt_0 - intercept"], [1.0, 2.0])

    @pytest.mark.parametrize(
        "component, expected_names",
        [
            (FlatTrend(), {"ft_0 - intercept"}),
            (LinearTrend(n_changepoints=0), {"lt_0 - slope", "lt_0 - intercept"}),
        ],
        ids=["flat_trend", "linear_trend"],
    )
    def test_initval_names_reach_find_map(self, monkeypatch, component, expected_names):
        captured = []

        class _StopAfterMap(Exception):
            pass

        def spy(**kwargs):
            captured.append(kwargs)
            raise _StopAfterMap()

        monkeypatch.setattr("vangja.time_series.pm.find_MAP", spy)
        with pytest.raises(_StopAfterMap):
            component.fit(
                _fit_data(),
                method="mapx",
                random_seed=7,
                progressbar=False,
            )
        assert len(captured) == 1
        initvals = captured[0]["initvals"]
        assert expected_names <= set(initvals)
        assert all(isinstance(key, str) for key in initvals)


# ---------------------------------------------------------------------------
# Marginal-transfer provenance hooks and LinearTrend digest source hook
# ---------------------------------------------------------------------------


class TestMarginalTransferHooks:
    def test_flat_trend_marginal_hook(self):
        rng = np.random.default_rng(10)
        source = rng.normal(1.0, 0.5, (1, 200))
        ft = FlatTrend(tune_method="parametric")
        idxs: dict[str, int] = {}
        ft._assign_model_idx(idxs)
        assert ft._get_marginal_prior_vars() == ["ft_0 - intercept"]
        spec = ft._get_marginal_prior_params(_idata({"ft_0 - intercept": source}))[
            "ft_0 - intercept"
        ]
        assert spec["prior_family"] == "normal"
        assert spec["mean"] == pytest.approx(float(source.mean()))
        assert spec["sd"] == pytest.approx(float(source.std()))

        ft_none = FlatTrend(tune_method=None)
        idxs = {}
        ft_none._assign_model_idx(idxs)
        assert ft_none._get_marginal_prior_vars() == []
        assert (
            ft_none._get_marginal_prior_params(_idata({"ft_0 - intercept": source}))
            == {}
        )

    def test_uniform_constant_marginal_hook_truncated_normal(self):
        rng = np.random.default_rng(11)
        source = rng.normal(0.4, 0.1, (1, 200))
        uc = UniformConstant(-1, 1, tune_method="parametric")
        idxs: dict[str, int] = {}
        uc._assign_model_idx(idxs)
        assert uc._get_marginal_prior_vars() == ["uc_0 - c"]
        spec = uc._get_marginal_prior_params(_idata({"uc_0 - c": source}))["uc_0 - c"]
        assert spec["prior_family"] == "truncated_normal"
        assert spec["mean"] == pytest.approx(float(source.mean()))
        assert spec["sd"] == pytest.approx(float(source.std()))
        assert spec["lower"] == -1
        assert spec["upper"] == 1

    def test_normal_constant_marginal_hook_includes_overrides(self):
        rng = np.random.default_rng(12)
        source = rng.normal(1.0, 0.5, (1, 200))
        nc = NormalConstant(tune_method="parametric", override_mu_for_tune=5.0)
        idxs: dict[str, int] = {}
        nc._assign_model_idx(idxs)
        assert nc._get_marginal_prior_vars() == ["nc_0 - c"]
        spec = nc._get_marginal_prior_params(_idata({"nc_0 - c": source}))["nc_0 - c"]
        assert spec["prior_family"] == "normal"
        assert spec["mean"] == pytest.approx(5.0)
        assert spec["sd"] == pytest.approx(float(source.std()))
        assert spec["override_applied"] is True
        assert spec["override_fields"] == ["override_mu_for_tune"]

    def test_beta_constant_marginal_hook_beta_moments(self):
        rng = np.random.default_rng(13)
        source = np.clip(rng.normal(0.5, 0.1, (1, 500)), 0.01, 0.99)
        bc = BetaConstant(0, 1, tune_method="parametric")
        idxs: dict[str, int] = {}
        bc._assign_model_idx(idxs)
        assert bc._get_marginal_prior_vars() == ["bc_0 - c"]
        spec = bc._get_marginal_prior_params(_idata({"bc_0 - c": source}))["bc_0 - c"]
        assert spec["prior_family"] == "beta"
        assert spec["alpha"] > 0 and spec["beta"] > 0
        assert spec["mean"] == pytest.approx(
            spec["alpha"] / (spec["alpha"] + spec["beta"])
        )
        assert spec["mean"] == pytest.approx(float(source.mean()), rel=0.05)
        assert spec["sd"] > 0

    def test_linear_trend_marginal_digest_source_vars(self):
        source = _idata(
            {
                "lt_0 - slope": np.zeros((1, 5)),
                "lt_0 - delta": np.zeros((1, 5, 2)),
            }
        )

        def digest_vars(**kwargs):
            lt = LinearTrend(**kwargs)
            idxs: dict[str, int] = {}
            lt._assign_model_idx(idxs)
            return lt._get_marginal_digest_source_vars(source)

        # Left-side parametric slope transform reads slope and delta.
        assert digest_vars(
            n_changepoints=2,
            tune_method="parametric",
            delta_side="left",
        ) == ["lt_0 - slope", "lt_0 - delta"]
        # Right-side slope does not use delta unless delta itself is parametric.
        assert digest_vars(
            n_changepoints=2,
            tune_method="parametric",
            delta_side="right",
        ) == ["lt_0 - slope"]
        assert digest_vars(
            n_changepoints=2,
            tune_method="parametric",
            delta_side="right",
            delta_tune_method="parametric",
        ) == ["lt_0 - slope", "lt_0 - delta"]
        # Delta-only parametric transfer reads delta.
        assert digest_vars(
            n_changepoints=2,
            tune_method=None,
            delta_tune_method="parametric",
        ) == ["lt_0 - delta"]
        # No parametric transfer reads nothing.
        assert digest_vars(n_changepoints=2) == []

        no_delta_source = _idata({"lt_0 - slope": np.zeros((1, 5))})
        lt = LinearTrend(
            n_changepoints=2,
            tune_method="parametric",
            delta_side="left",
        )
        idxs = {}
        lt._assign_model_idx(idxs)
        assert lt._get_marginal_digest_source_vars(no_delta_source) == ["lt_0 - slope"]
        assert lt._get_marginal_digest_source_vars(None) == []
