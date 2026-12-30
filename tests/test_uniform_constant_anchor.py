"""Tests for the anchored hierarchical UniformConstant option and nonzero starts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm
import pytest

from vangja import FlatTrend, FourierSeasonality, UniformConstant


def _panel(n_days: int = 20, n_groups: int = 2) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    rows = []
    for idx in range(n_groups):
        rows.append(
            pd.DataFrame(
                {
                    "ds": dates,
                    "y": np.linspace(1.0 + idx, 2.0 + idx, n_days),
                    "series": f"s{idx}",
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


class TestUniformConstantAnchorValidation:
    def test_bounds_must_be_finite_and_ordered(self):
        with pytest.raises(ValueError, match="lower < upper"):
            UniformConstant(lower=1.0, upper=1.0)
        with pytest.raises(ValueError, match="lower < upper"):
            UniformConstant(lower=2.0, upper=1.0)

    def test_shared_anchor_requires_partial_pooling(self):
        for pool_type in ("complete", "individual"):
            with pytest.raises(ValueError, match="pool_type='partial'"):
                UniformConstant(-1, 1, pool_type=pool_type, shared_anchor=1.0)

    def test_shared_anchor_cannot_combine_with_transfer_tune(self):
        with pytest.raises(ValueError, match="cannot be combined with tune_method"):
            UniformConstant(
                -1,
                1,
                pool_type="partial",
                tune_method="parametric",
                shared_anchor=1.0,
            )

    def test_shared_anchor_must_be_finite_nonzero_and_in_bounds(self):
        with pytest.raises(ValueError, match="nonzero"):
            UniformConstant(-1, 1, pool_type="partial", shared_anchor=0.0)
        with pytest.raises(ValueError, match="nonzero"):
            UniformConstant(-1, 1, pool_type="partial", shared_anchor=float("nan"))
        with pytest.raises(ValueError, match="must lie within"):
            UniformConstant(-1, 1, pool_type="partial", shared_anchor=1.5)

    def test_initial_value_must_lie_in_bounds(self):
        with pytest.raises(ValueError, match="initial_value"):
            UniformConstant(-1, 1, initial_value=1.5)
        uc = UniformConstant(-1, 1, initial_value=0.25)
        assert uc.initial_value == 0.25


class TestUniformConstantInitialization:
    def test_nonzero_interior_starts_for_free_uniforms(self):
        data = _panel(n_groups=2)
        expectations = {
            "complete": ("uc_0 - c", 0.5),
            "partial": ("uc_0 - c_shared", 0.5),
            "individual": ("uc_0 - c", np.full(2, 0.5)),
        }
        for pool_type, (name, expected) in expectations.items():
            uc = UniformConstant(-1, 1, pool_type=pool_type)
            with pm.Model() as model:
                uc.definition(model, data, {}, None, None)
                initvals = uc._get_initval({}, model)
            assert set(initvals) == {name}, pool_type
            np.testing.assert_allclose(initvals[name], expected)

    def test_initial_value_override_and_interval_rules(self):
        data = _panel(n_groups=1)
        uc = UniformConstant(0.5, 1.5, pool_type="partial")
        with pm.Model() as model:
            uc.definition(model, data, {}, None, None)
            assert np.isclose(uc._get_initval({}, model)["uc_0 - c_shared"], 1.0)
        uc = UniformConstant(-1, 1, pool_type="partial", initial_value=0.25)
        with pm.Model() as model:
            uc.definition(model, data, {}, None, None)
            assert np.isclose(uc._get_initval({}, model)["uc_0 - c_shared"], 0.25)

    def test_anchored_partial_has_deterministic_shared_and_no_init_key(self):
        data = _panel(n_groups=2)
        uc = UniformConstant(
            -2, 2, pool_type="partial", shared_anchor=1.0, shrinkage_strength=1
        )
        with pm.Model() as model:
            uc.definition(model, data, {}, None, None)
            assert uc._get_initval({}, model) == {}
            assert "uc_0 - c_shared" in model.named_vars
            assert model.named_vars["uc_0 - c_shared"] in model.deterministics
            assert model.named_vars["uc_0 - c_shared"] not in model.free_RVs
            anchor_value = model.named_vars["uc_0 - c_shared"].eval()
        assert np.isclose(float(anchor_value), 1.0)
        assert "uc_0 - c_offset" in model.named_vars
        assert model.named_vars["uc_0 - c_offset"] in model.free_RVs


class TestUniformConstantAnchoredFits:
    def _seasonal_panel(self) -> pd.DataFrame:
        rng = np.random.default_rng(1)
        dates = pd.date_range("2020-01-01", periods=366, freq="D")
        t = np.arange(len(dates))
        curve = np.sin(2 * np.pi * t / 365.25)
        rows = []
        for name, sign, level in (("a", 1.0, 5.0), ("b", -1.0, 10.0), ("c", 0.5, 2.0)):
            y = level + sign * 0.3 * curve + rng.normal(0, 0.02, len(dates))
            rows.append(pd.DataFrame({"ds": dates, "y": y, "series": name}))
        return pd.concat(rows, ignore_index=True)

    def test_default_nonzero_init_breaks_raw_product_collapse(self):
        rng = np.random.default_rng(0)
        dates = pd.date_range("2020-01-01", periods=180, freq="D")
        t = np.arange(len(dates))
        y = 2.0 + 0.3 * np.sin(2 * np.pi * t / 365.25) + rng.normal(0, 0.02, len(dates))
        data = pd.DataFrame({"ds": dates, "y": y, "series": "a"})
        model = FlatTrend(
            intercept_mean=0.5, intercept_sd=0.1, pool_type="complete"
        ) + UniformConstant(
            -1, 1, pool_type="partial", shrinkage_strength=1
        ) * FourierSeasonality(
            365.25,
            2,
            beta_mean=0.0,
            beta_sd=0.5,
            pool_type="partial",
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
        c_shared = float(np.asarray(model.map_approx["uc_0 - c_shared"]).reshape(-1)[0])
        beta = np.asarray(model.map_approx["fs_0 - beta"], dtype=float)
        assert abs(c_shared) > 0.05
        assert np.max(np.abs(beta)) > 1e-3

    def test_shared_anchor_allows_opposite_group_directions(self):
        data = self._seasonal_panel()
        model = FlatTrend(
            intercept_mean=0.5, intercept_sd=0.1, pool_type="partial"
        ) + UniformConstant(
            -2,
            2,
            pool_type="partial",
            shrinkage_strength=1,
            shared_anchor=1.0,
        ) * FourierSeasonality(
            365.25,
            2,
            beta_mean=0.0,
            beta_sd=0.5,
            pool_type="partial",
            shrinkage_strength=100,
        )
        model.fit(
            data,
            scaler="maxabs",
            scale_mode="individual",
            method="mapx",
            random_seed=42,
            progressbar=False,
        )
        c_shared = float(np.asarray(model.map_approx["uc_0 - c_shared"]).reshape(-1)[0])
        c_groups = np.asarray(model.map_approx["uc_0 - c"], dtype=float).reshape(-1)
        beta_shared = np.asarray(model.map_approx["fs_0 - beta_shared"], dtype=float)
        assert np.isclose(c_shared, 1.0)
        assert np.max(np.abs(beta_shared)) > 1e-3
        assert np.any(c_groups < 0) and np.any(c_groups > 0)
        pred = model.predict(horizon=30)
        assert np.all(np.isfinite(pred["yhat_0"].to_numpy(dtype=float)))
