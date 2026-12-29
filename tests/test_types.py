"""Tests for vangja.types module."""

from typing import get_args

import pandas as pd

from vangja.types import (
    FreqStr,
    Method,
    NutsSampler,
    OptimizationMethod,
    PoolType,
    ScaleMode,
    Scaler,
    TScaleParams,
    TuneMethod,
    YScaleParams,
)


class TestTypedDicts:
    """Tests for TypedDict definitions."""

    def test_y_scale_params_structure(self):
        params: YScaleParams = {
            "scaler": "maxabs",
            "y_min": 0.0,
            "y_max": 100.0,
        }
        assert params["scaler"] == "maxabs"
        assert params["y_min"] == 0.0
        assert params["y_max"] == 100.0

    def test_y_scale_params_minmax_scaler(self):
        params: YScaleParams = {
            "scaler": "minmax",
            "y_min": -10.0,
            "y_max": 50.0,
        }
        assert params["scaler"] == "minmax"
        assert params["y_min"] == -10.0

    def test_t_scale_params_structure(self):
        params: TScaleParams = {
            "ds_min": pd.Timestamp("2020-01-01"),
            "ds_max": pd.Timestamp("2021-01-01"),
        }
        assert params["ds_min"] == pd.Timestamp("2020-01-01")
        assert params["ds_max"] == pd.Timestamp("2021-01-01")


class TestLiteralTypes:
    """Tests for Literal type definitions (inspect the real aliases)."""

    def test_scaler_values(self):
        assert set(get_args(Scaler)) == {"maxabs", "minmax"}

    def test_scale_mode_values(self):
        assert set(get_args(ScaleMode)) == {"individual", "complete"}

    def test_method_values(self):
        assert set(get_args(Method)) == {
            "mapx",
            "map",
            "fullrank_advi",
            "advi",
            "svgd",
            "asvgd",
            "nuts",
            "metropolis",
            "demetropolisz",
        }

    def test_nuts_sampler_values(self):
        assert set(get_args(NutsSampler)) == {"pymc", "nutpie", "numpyro"}

    def test_freq_str_values_are_valid_pandas_frequencies(self):
        args = get_args(FreqStr)
        assert args
        for freq in args:
            result = pd.date_range("2020-01-01", periods=2, freq=freq)
            assert len(result) == 2

    def test_optimization_method_values(self):
        assert set(get_args(OptimizationMethod)) == {
            "nelder-mead",
            "powell",
            "CG",
            "BFGS",
            "Newton-CG",
            "L-BFGS-B",
            "TNC",
            "COBYLA",
            "SLSQP",
            "trust-constr",
            "dogleg",
            "trust-ncg",
            "trust-exact",
            "trust-krylov",
        }

    def test_tune_method_values(self):
        assert set(get_args(TuneMethod)) == {"parametric", "prior_from_idata"}

    def test_pool_type_values(self):
        assert set(get_args(PoolType)) == {"partial", "complete", "individual"}
