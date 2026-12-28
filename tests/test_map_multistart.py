"""Tests for opt-in multi-start MAP (library contract).

The library contract (``fit(..., map_starts=N)``):

- ``N == 1`` is today's single-start behaviour, byte-for-byte: one
  ``pmx.find_MAP`` call with the analytic initvals and the caller's seed, a
  ``map_diagnostics`` block with the same keys/values, and **no**
  ``map_multistart`` key;
- ``N > 1`` runs exactly ``N`` deterministic seeded starts, records every
  start, and delivers the start with the lowest finite final objective;
- no sampler is invoked by a MAP fit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

from vangja.components import FlatTrend
from vangja.time_series import (
    MAP_MULTISTART_ADD_SD,
    _default_initvals,
    map_parameter_vector,
    map_start_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Fake optimizer results (no JAX, no sampling, no compilation)
# ---------------------------------------------------------------------------


def _posterior_variable(value) -> xr.DataArray:
    array = np.asarray(value, dtype=float)
    dims = ("chain", "draw") + tuple(f"d{i}" for i in range(array.ndim))
    return xr.DataArray(array.reshape((1, 1) + array.shape), dims=dims)


def _optimizer_dataset(
    *,
    fun: float,
    x: np.ndarray,
    status: float = 0.0,
    success: float = 1.0,
    message: str = "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
    nit: float = 5.0,
    nfev: float = 6.0,
    njev: float = 6.0,
) -> xr.Dataset:
    return xr.Dataset(
        {
            "fun": xr.DataArray(float(fun)),
            "status": xr.DataArray(float(status)),
            "success": xr.DataArray(float(success)),
            "message": xr.DataArray(str(message)),
            "nit": xr.DataArray(float(nit)),
            "nfev": xr.DataArray(float(nfev)),
            "njev": xr.DataArray(float(njev)),
            "x": xr.DataArray(np.asarray(x, dtype=float)),
        }
    )


class _FakeMapResult:
    """Minimal stand-in for the pymc_extras ``find_MAP`` DataTree."""

    def __init__(self, posterior: dict, optimizer: xr.Dataset):
        self.posterior = xr.Dataset(
            {name: _posterior_variable(value) for name, value in posterior.items()}
        )
        self._optimizer = optimizer

    def __getitem__(self, key):
        if key != "optimizer_result":
            raise KeyError(key)
        return self._optimizer


def _fake_result(
    fun: float,
    intercept: float = 0.0,
    sigma: float = 1.0,
    x_override=None,
    **kwargs,
) -> _FakeMapResult:
    x = (
        np.asarray(x_override, dtype=float)
        if x_override is not None
        else np.asarray([intercept, sigma], dtype=float)
    )
    return _FakeMapResult(
        {"ft_0 - intercept": np.asarray(intercept), "sigma": np.asarray(sigma)},
        _optimizer_dataset(fun=fun, x=x, **kwargs),
    )


def _install_fake_find_map(monkeypatch, results: list[_FakeMapResult]) -> list[dict]:
    calls: list[dict] = []

    def fake_find_map(**kwargs):
        calls.append(kwargs)
        return results[len(calls) - 1]

    monkeypatch.setattr("vangja.time_series.pmx.find_MAP", fake_find_map)
    return calls


def _small_data() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=30)
    y = np.sin(2 * np.pi * np.arange(30) / 7)
    return pd.DataFrame({"ds": dates, "y": y, "series": "s"})


# ---------------------------------------------------------------------------
# Library: single-start behaviour is unchanged
# ---------------------------------------------------------------------------


class TestSingleStartUnchanged:
    def test_map_starts_one_runs_one_call_and_adds_no_multistart(self, monkeypatch):
        calls = _install_fake_find_map(monkeypatch, [_fake_result(3.5)])
        model = FlatTrend()
        model.fit(_small_data(), method="mapx", random_seed=42, progressbar=False)
        assert len(calls) == 1
        assert calls[0]["random_seed"] == 42
        assert "map_multistart" not in model.fit_info
        assert "map_starts" not in model.fit_info
        assert model.map_starts_approx is None
        assert model.fit_info["map_diagnostics"]["fun"] == pytest.approx(3.5)

    def test_single_start_does_not_swallow_warnings(self, monkeypatch):
        import warnings

        def fake_find_map(**kwargs):
            warnings.warn("caller must see this", UserWarning)
            return _fake_result(1.0)

        monkeypatch.setattr("vangja.time_series.pmx.find_MAP", fake_find_map)
        with pytest.warns(UserWarning, match="caller must see this"):
            FlatTrend().fit(
                _small_data(), method="mapx", random_seed=1, progressbar=False
            )

    def test_map_starts_one_matches_default_exactly(self, monkeypatch):
        _install_fake_find_map(monkeypatch, [_fake_result(1.25), _fake_result(1.25)])
        data = _small_data()
        default = FlatTrend()
        default.fit(data, method="mapx", random_seed=7, progressbar=False)
        explicit = FlatTrend()
        explicit.fit(
            data, method="mapx", random_seed=7, map_starts=1, progressbar=False
        )
        assert (
            default.fit_info["map_diagnostics"] == explicit.fit_info["map_diagnostics"]
        )
        assert "map_multistart" not in explicit.fit_info

    def test_default_is_map_starts_one(self, monkeypatch):
        calls = _install_fake_find_map(monkeypatch, [_fake_result(2.0)])
        FlatTrend().fit(_small_data(), method="mapx", random_seed=1, progressbar=False)
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# Library: multi-start contract
# ---------------------------------------------------------------------------


class TestMultiStart:
    def test_runs_exactly_n_starts_with_deterministic_seeds(self, monkeypatch):
        calls = _install_fake_find_map(
            monkeypatch,
            [_fake_result(9.0, 0.1), _fake_result(4.0, 0.2), _fake_result(7.0, 0.3)],
        )
        model = FlatTrend()
        model.fit(
            _small_data(),
            method="mapx",
            random_seed=42,
            map_starts=3,
            progressbar=False,
        )
        assert len(calls) == 3
        assert [call["random_seed"] for call in calls] == [
            42,
            map_start_seed(42, 1),
            map_start_seed(42, 2),
        ]
        records = model.fit_info["map_multistart"]
        assert [record["start_index"] for record in records] == [0, 1, 2]
        assert [record["seed"] for record in records] == [
            42,
            map_start_seed(42, 1),
            map_start_seed(42, 2),
        ]
        required = {
            "start_index",
            "seed",
            "initval_digest",
            "initval_summary",
            "status",
            "fun",
            "jac_l2",
            "nit",
            "nfev",
            "njev",
            "message",
            "x_l2",
            "x_digest",
            "n_params",
            "x_abs_max",
            "n_at_transform_boundary",
            "x_has_nonfinite",
            "warnings",
        }
        assert required <= set(records[0])
        assert records[0]["initval_origin"] == "frozen_analytic_dict"
        assert records[1]["initval_origin"] == "default_point_perturbed"

    def test_selects_best_finite_objective_and_records_each_point(self, monkeypatch):
        _install_fake_find_map(
            monkeypatch,
            [
                _fake_result(9.0, intercept=0.9, sigma=0.9),
                _fake_result(4.0, intercept=0.4, sigma=0.4),
                _fake_result(7.0, intercept=0.7, sigma=0.7),
            ],
        )
        model = FlatTrend()
        model.fit(
            _small_data(),
            method="mapx",
            random_seed=11,
            map_starts=3,
            progressbar=False,
        )
        assert model.fit_info["map_selected_start"] == 1
        assert model.fit_info["map_diagnostics"]["fun"] == pytest.approx(4.0)
        # The delivered point is the selected start's point.
        assert float(model.map_approx["ft_0 - intercept"]) == pytest.approx(0.4)
        assert len(model.map_starts_approx) == 3
        digests = [record["x_digest"] for record in model.fit_info["map_multistart"]]
        assert len(set(digests)) == 3

    def test_non_finite_start_is_never_selected(self, monkeypatch):
        results = [
            _fake_result(5.0, intercept=0.5),
            _FakeMapResult(
                {"ft_0 - intercept": np.asarray(0.1), "sigma": np.asarray(0.1)},
                _optimizer_dataset(fun=float("nan"), x=np.asarray([0.1, 0.1])),
            ),
            _fake_result(6.0, intercept=0.6),
        ]
        _install_fake_find_map(monkeypatch, results)
        model = FlatTrend()
        model.fit(
            _small_data(),
            method="mapx",
            random_seed=3,
            map_starts=3,
            progressbar=False,
        )
        assert model.fit_info["map_selected_start"] == 0
        assert model.fit_info["map_multistart"][1]["fun"] is None or not np.isfinite(
            model.fit_info["map_multistart"][1]["fun"]
        )

    def test_all_non_finite_starts_raise(self, monkeypatch):
        nan = float("nan")
        nan_result = _FakeMapResult(
            {"ft_0 - intercept": np.asarray(0.1), "sigma": np.asarray(0.1)},
            _optimizer_dataset(fun=nan, x=np.asarray([0.1, 0.1])),
        )
        _install_fake_find_map(monkeypatch, [nan_result, nan_result])
        with pytest.raises(RuntimeError, match="non-finite final objective"):
            FlatTrend().fit(
                _small_data(),
                method="mapx",
                random_seed=1,
                map_starts=2,
                progressbar=False,
            )

    def test_perturbation_is_declared_and_reproducible(self, monkeypatch):
        captured = []

        def spy(**kwargs):
            captured.append(
                {
                    "initvals": kwargs["initvals"],
                    "default": _default_initvals(pm.modelcontext(None)),
                }
            )
            return _fake_result(1.0)

        monkeypatch.setattr("vangja.time_series.pmx.find_MAP", spy)
        FlatTrend().fit(
            _small_data(), method="mapx", random_seed=8, map_starts=3, progressbar=False
        )
        assert len(captured) == 3
        base = captured[0]["default"]
        perturbed_1 = captured[1]["initvals"]
        perturbed_2 = captured[2]["initvals"]
        # Starts 1..N perturb the effective (default) start-0 point and are
        # name-keyed so the perturbation survives freeze_dims_and_data.
        assert set(perturbed_1) == set(base)
        assert all(isinstance(key, str) for key in perturbed_1)
        for name, value in base.items():
            got = float(np.asarray(perturbed_1[name]))
            # 6 sd is far beyond any plausible draw; guards a broken rule.
            assert (
                abs(got - float(np.asarray(value))) < 6 * MAP_MULTISTART_ADD_SD + 1e-9
            )
        assert not np.allclose(
            [float(np.asarray(v)) for v in perturbed_1.values()],
            [float(np.asarray(v)) for v in perturbed_2.values()],
        )

    def test_starts_actually_reach_the_optimizer_initial_point(self, monkeypatch):
        """Regression: RV-keyed perturbed initvals used to be dropped.

        pmx.find_MAP freezes/clones the model before building the initial
        point, so a dict keyed by RV objects of the unfrozen model is silently
        ignored. This reproduces the exact freeze + initial-point call inside
        find_MAP and asserts that start 0 and start 1 produce different
        initial vectors (without paying for a real optimization).
        """
        import pymc as pm
        from pymc.model.transform.optimization import freeze_dims_and_data
        from pymc_extras.inference.laplace_approx.find_map import _make_initial_point

        initial_points = []

        def spy(**kwargs):
            frozen = freeze_dims_and_data(pm.modelcontext(None))
            point = _make_initial_point(
                frozen, kwargs["initvals"], kwargs["random_seed"], set()
            )
            initial_points.append(np.asarray(point.data, dtype=float))
            return _fake_result(1.0)

        monkeypatch.setattr("vangja.time_series.pmx.find_MAP", spy)
        FlatTrend().fit(
            _small_data(),
            method="mapx",
            random_seed=42,
            map_starts=3,
            progressbar=False,
        )
        assert len(initial_points) == 3
        assert initial_points[0].shape == initial_points[1].shape
        assert not np.allclose(initial_points[0], initial_points[1])
        assert not np.allclose(initial_points[1], initial_points[2])

    def test_determinism_under_fixed_seed(self, monkeypatch):
        records = []
        for _ in range(2):
            _install_fake_find_map(
                monkeypatch,
                [
                    _fake_result(3.0, 0.1),
                    _fake_result(2.0, 0.2),
                    _fake_result(2.5, 0.3),
                ],
            )
            model = FlatTrend()
            model.fit(
                _small_data(),
                method="mapx",
                random_seed=99,
                map_starts=3,
                progressbar=False,
            )
            records.append(json.dumps(model.fit_info["map_multistart"], sort_keys=True))
        assert records[0] == records[1]

    def test_warnings_are_captured(self, monkeypatch):
        import warnings

        def fake_find_map(**kwargs):
            warnings.warn("optimizer grumbled", RuntimeWarning)
            return _fake_result(1.0)

        monkeypatch.setattr("vangja.time_series.pmx.find_MAP", fake_find_map)
        model = FlatTrend()
        model.fit(
            _small_data(), method="mapx", random_seed=1, map_starts=2, progressbar=False
        )
        assert model.fit_info["map_multistart"][0]["warnings"]
        assert (
            "optimizer grumbled" in model.fit_info["map_multistart"][0]["warnings"][0]
        )

    def test_boundary_flag_counts_saturated_transformed_coordinates(self, monkeypatch):
        _install_fake_find_map(
            monkeypatch,
            [
                _fake_result(1.0, intercept=0.0, sigma=1.0, x_override=[0.5, 1.0]),
                _fake_result(
                    2.0, intercept=40.0, sigma=1e-20, x_override=[40.0, -31.0]
                ),
            ],
        )
        model = FlatTrend()
        model.fit(
            _small_data(), method="mapx", random_seed=1, map_starts=2, progressbar=False
        )
        # The flag is on the optimizer's transformed coordinates (|x| >= 30),
        # never on the untransformed posterior point.
        assert model.fit_info["map_multistart"][0]["n_at_transform_boundary"] == 0
        assert model.fit_info["map_multistart"][1]["n_at_transform_boundary"] == 2

    def test_no_sampler_is_invoked(self, monkeypatch):
        def boom(*args, **kwargs):  # pragma: no cover - must never run
            raise AssertionError("a MAP fit must not invoke a sampler")

        monkeypatch.setattr("vangja.time_series.pm.sample", boom)
        monkeypatch.setattr("vangja.time_series.pm.fit", boom)
        model = FlatTrend()
        model.fit(
            _small_data(),
            method="mapx",
            random_seed=42,
            map_starts=2,
            progressbar=False,
        )
        assert model.fit_info["map_starts"] == 2

    def test_invalid_map_starts_are_rejected(self):
        model = FlatTrend()
        with pytest.raises(ValueError, match=">= 1"):
            model.fit(_small_data(), method="mapx", map_starts=0)
        with pytest.raises(TypeError, match="integer"):
            model.fit(_small_data(), method="mapx", map_starts=2.5)
        with pytest.raises(ValueError, match="mapx"):
            model.fit(_small_data(), method="nuts", map_starts=3)
        with pytest.raises(ValueError, match="random_seed"):
            model.fit(_small_data(), method="mapx", map_starts=2)


# ---------------------------------------------------------------------------
# Library: real tiny fits (no mocks) — start 0 reproduces the single start
# ---------------------------------------------------------------------------


class TestRealTinyFits:
    def test_start_zero_reproduces_single_start_exactly(self):
        data = _small_data()
        single = FlatTrend()
        single.fit(data, method="mapx", random_seed=42, progressbar=False)
        multi = FlatTrend()
        multi.fit(data, method="mapx", random_seed=42, map_starts=3, progressbar=False)
        start0 = multi.fit_info["map_multistart"][0]
        single_diag = single.fit_info["map_diagnostics"]
        assert start0["fun"] == pytest.approx(single_diag["fun"], rel=1e-12)
        assert start0["x_digest"] == _digest_of(single.map_approx)
        assert start0["status"] == single_diag["status"]
        assert start0["jac_l2"] == pytest.approx(single_diag["jac_l2"], rel=1e-12)

    def test_two_real_multistart_fits_are_identical(self):
        data = _small_data()
        records = []
        for _ in range(2):
            model = FlatTrend()
            model.fit(
                data, method="mapx", random_seed=5, map_starts=3, progressbar=False
            )
            records.append(json.dumps(model.fit_info["map_multistart"], sort_keys=True))
        assert records[0] == records[1]


def _digest_of(approx: dict) -> str:
    import hashlib

    vector = map_parameter_vector(approx)
    return hashlib.sha256(
        np.ascontiguousarray(vector, dtype="<f8").tobytes()
    ).hexdigest()
