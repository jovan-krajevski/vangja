"""Tests for opt-in multi-start MAP and the P1-2 diagnostics stage (T-024).

The library contract (``fit(..., map_starts=N)``):

- ``N == 1`` is today's single-start behaviour, byte-for-byte: one
  ``pmx.find_MAP`` call with the analytic initvals and the caller's seed, a
  ``map_diagnostics`` block with the same keys/values, and **no**
  ``map_multistart`` key;
- ``N > 1`` runs exactly ``N`` deterministic seeded starts, records every
  start, and delivers the start with the lowest finite final objective;
- no sampler is invoked by a MAP fit.

The stage contract (``fixed_case_studies/stocks/08_map_multistart.py``): the
plan is the frozen 4 x 24 x 5 panel, the run is resumable per cell, and the
collector refuses a partial run.  These tests never fit a confirmation or
development origin and never touch the network.
"""

from __future__ import annotations

import importlib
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

STAGE = importlib.import_module("fixed_case_studies.stocks.08_map_multistart")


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


# ---------------------------------------------------------------------------
# Stage: plan, distinctness, resume, collect, reproduction
# ---------------------------------------------------------------------------


class TestPlan:
    def test_plan_is_the_frozen_4x24x5_panel(self):
        plan = STAGE.build_plan(5)
        assert plan["n_cells"] == 96
        assert plan["n_configs"] == 4
        assert plan["n_origins"] == 24
        assert plan["configs"] == list(STAGE.CONFIRMATION_CONFIGS)
        assert len(plan["cells"]) == 96
        cells_csv = pd.read_csv(STAGE.CELLS_CSV)
        for cell in plan["cells"]:
            row = cells_csv[
                (cells_csv["config"] == cell["config"])
                & (cells_csv["origin"] == cell["origin"])
            ]
            assert len(row) == 1
            assert int(row.iloc[0]["seed"]) == cell["seed"]
            assert [spec["start_index"] for spec in cell["starts"]] == [0, 1, 2, 3, 4]
            assert cell["starts"][0]["seed"] == cell["seed"]
            assert [spec["seed"] for spec in cell["starts"][1:]] == [
                map_start_seed(cell["seed"], k) for k in range(1, 5)
            ]

    def test_plan_never_selects_or_ranks(self):
        plan = STAGE.build_plan(5)
        assert plan["configs"] == list(STAGE.CONFIRMATION_CONFIGS)
        assert "SELECTED_CONFIG" not in json.dumps(plan)
        assert plan["stage"] == "map_multistart"

    def test_stage_cannot_reach_a_source_fit(self):
        source = Path(STAGE.__file__).read_text()
        assert "load_or_fit_source(" not in source
        assert "fit_source(" not in source


class TestDistinctness:
    def test_identical_vectors_are_one_solution(self):
        vectors = [np.zeros(10), np.zeros(10), np.full(10, 1e-9)]
        stats = STAGE.cluster_solutions(vectors)
        assert stats["n_distinct"] == 1
        assert stats["cluster_ids"] == [0, 0, 0]
        assert stats["max_pairwise_rel_dist"] <= STAGE.DISTINCT_REL_TOL

    def test_materially_different_vectors_are_distinct(self):
        a = np.zeros(10)
        b = np.zeros(10)
        b[0] = 0.1
        stats = STAGE.cluster_solutions([a, b, a.copy()])
        assert stats["n_distinct"] == 2
        assert stats["cluster_ids"] == [0, 1, 0]
        assert stats["max_pairwise_rel_dist"] > STAGE.DISTINCT_REL_TOL

    def test_unusable_starts_are_excluded_from_the_count(self):
        a = np.zeros(10)
        b = np.zeros(10)
        b[0] = 0.1
        stats = STAGE.cluster_solutions([a, b, a.copy()], usable=[True, True, False])
        assert stats["n_distinct"] == 2
        assert stats["cluster_ids"] == [0, 1, None]
        assert stats["n_starts_usable"] == 2
        # Fewer than two usable starts -> no evidence, never a fake count.
        stats = STAGE.cluster_solutions([a, b], usable=[True, False])
        assert stats["n_distinct"] is None
        assert stats["max_pairwise_rel_dist"] is None

    def test_relative_solution_distance_matches_the_declared_formula(self):
        a = np.append(np.zeros(9), 1.0)
        b = np.append(np.zeros(9), 1.1)
        # d = ||a-b|| / (1 + max(||a||, ||b||)); the +1 regularises near zero.
        assert STAGE.relative_solution_distance(a, b) == pytest.approx(
            0.1 / (1.0 + 1.1)
        )
        assert STAGE.relative_solution_distance(
            a * 1000.0, b * 1000.0
        ) == pytest.approx(100.0 / (1.0 + 1100.0))


class TestCheckpointContract:
    def test_cell_complete_requires_ok_payload_and_units(self, tmp_path):
        tag = "seasonal_reg_on__2023-01-01__seed42__starts5"
        paths = STAGE.cell_paths(tmp_path, tag)
        paths["json"].parent.mkdir(parents=True)
        assert not STAGE.cell_complete(tmp_path, tag, 5)
        paths["json"].write_text(json.dumps({"status": "ok", "n_starts": 5}))
        assert not STAGE.cell_complete(tmp_path, tag, 5)
        paths["starts"].write_text("start_index\n0\n")
        assert not STAGE.cell_complete(tmp_path, tag, 5)
        paths["units"].write_text("series\nA\n")
        assert STAGE.cell_complete(tmp_path, tag, 5)
        assert not STAGE.cell_complete(tmp_path, tag, 4)

    def test_collect_requires_the_frozen_results_tree(self, tmp_path):
        with pytest.raises(SystemExit, match="frozen-results"):
            STAGE.collect(tmp_path / "run", tmp_path / "bundle", None)

    def test_collect_refuses_a_partial_run(self, tmp_path):
        frozen = tmp_path / "frozen"
        frozen.mkdir()
        with pytest.raises(SystemExit, match="expected 96"):
            STAGE.collect(tmp_path / "run", tmp_path / "bundle", frozen)


class TestAnomalyClassification:
    def _payload(self, **overrides):
        payload = {
            "n_nonfinite_fun": 0,
            "n_at_transform_boundary_total": 0,
            "distinct_solutions": {"n_distinct": 1},
            "_start_rows": [
                {"start_index": k, "status": 0.0, "x_has_nonfinite": False}
                for k in range(5)
            ],
        }
        payload.update(overrides)
        return payload

    def test_no_reason_is_an_empty_list(self):
        assert STAGE.cell_anomaly_reasons(self._payload()) == []

    def test_failure_reasons_are_pre_declared(self):
        reasons = STAGE.cell_anomaly_reasons(
            self._payload(
                n_nonfinite_fun=1,
                _start_rows=[
                    {"start_index": 0, "status": 0.0, "x_has_nonfinite": True},
                    {"start_index": 1, "status": 1.0, "x_has_nonfinite": False},
                ],
            )
        )
        assert reasons == ["nonfinite_fun", "nonfinite_x", "abnormal_status"]

    def test_distinct_and_boundary_are_anomalies_not_failures(self):
        reasons = STAGE.cell_anomaly_reasons(
            self._payload(
                n_at_transform_boundary_total=2,
                distinct_solutions={"n_distinct": 3},
            )
        )
        assert reasons == ["distinct_solutions", "transform_boundary"]
        assert not any(reason in STAGE.FAILURE_REASONS for reason in reasons)


class TestPreflightDataIntegrity:
    def test_preflight_verifies_every_recorded_data_file(self, tmp_path, monkeypatch):
        data_dir = tmp_path / "data"
        (data_dir / "tickers").mkdir(parents=True)
        (data_dir / "data_sha256.json").write_text(
            json.dumps({"files": {"A.csv": "0" * 64, "B.csv": "1" * 64}})
        )
        monkeypatch.setattr(STAGE, "_data_dir", lambda: data_dir)
        monkeypatch.setattr(
            STAGE,
            "data_digest",
            lambda: {
                "digest": STAGE.FROZEN_DATA_DIGEST,
                "n_files": 2,
                "sha256_sidecar": "x",
            },
        )
        with pytest.raises(SystemExit, match="incomplete or modified"):
            STAGE.preflight(tmp_path / "cache")


class TestReadmeWriter:
    def test_readme_states_no_evidence_and_non_claims(self, tmp_path):
        reproduction = pd.DataFrame(
            [
                {
                    "config": "seasonal_reg_on",
                    "origin": "2023-01-01",
                    "comparison": "fun",
                    "observed": -100.0,
                    "frozen": -100.0,
                    "tolerance": 1e-6,
                    "tolerance_mode": "rel",
                    "status": "match",
                    "frozen_source": "manifest_x.json",
                    "frozen_source_sha256": "0" * 64,
                },
                {
                    "config": "seasonal_reg_on",
                    "origin": "2023-01-01",
                    "comparison": "unit_rel_mae_max_abs",
                    "observed": None,
                    "frozen": None,
                    "tolerance": 1e-6,
                    "tolerance_mode": "abs",
                    "status": "not_reachable",
                    "frozen_source": None,
                    "frozen_source_sha256": None,
                },
            ]
        )
        STAGE._write_readme(
            tmp_path,
            payloads=[
                {
                    "config": "seasonal_reg_on",
                    "config_index": 0,
                    "forecast_variability": {
                        "n_units_scored": 10,
                        "n_units_rel_mae_changed": 0,
                        "forecast_abs_range_unit_median_scaled": 0.0,
                    },
                }
            ],
            summary_rows=[
                {
                    "config": "seasonal_reg_on",
                    "n_cells": 1,
                    "n_cells_all_starts_converged": 1,
                    "n_cells_all_starts_same_solution": 1,
                    "n_starts_usable_total": 5,
                    "n_starts_total": 5,
                    "median_n_distinct": 1.0,
                    "max_n_distinct": 1,
                    "median_objective_gap_start0_minus_best": 0.0,
                    "max_objective_gap_start0_minus_best": 0.0,
                    "median_rel_mae_range_unit_max": 0.0,
                    "max_rel_mae_range_unit_max": 0.0,
                }
            ],
            anomaly_rows=[],
            failure_rows=[],
            reproduction=reproduction,
            frozen_dir=tmp_path / "frozen",
        )
        text = (tmp_path / "README.md").read_text()
        assert "Diagnostics only" in text
        assert "No evidence" in text
        assert "not reachable (no evidence): 1" in text
        assert "no anomalies recorded" in text
        assert "Non-claims" in text
        # No hand-typed timestamp: the README is generated from the rows.
        assert "20" + "26-" not in text

    def _payload(self):
        return {
            "config": "seasonal_reg_on",
            "config_index": 0,
            "forecast_variability": {
                "n_units_scored": 10,
                "n_units_rel_mae_changed": 0,
                "forecast_abs_range_unit_median_scaled": 0.0,
            },
        }

    def _write(self, tmp_path, reproduction, anomaly_rows=None, provenance=None):
        STAGE._write_readme(
            tmp_path,
            payloads=[self._payload()],
            summary_rows=[],
            anomaly_rows=anomaly_rows or [],
            failure_rows=[],
            reproduction=reproduction,
            frozen_dir=tmp_path / "frozen",
            provenance=provenance,
        )
        return (tmp_path / "README.md").read_text()

    def test_readme_reports_recorded_rel_diff_not_exactness(self, tmp_path):
        """RV-042-F1: zero and non-zero rel_diff rows are both reported."""
        reproduction = pd.DataFrame(
            [
                {
                    "comparison": "fun",
                    "status": "match",
                    "rel_diff": 0.0,
                    "abs_diff": 0.0,
                },
                {
                    "comparison": "median_rel_mae",
                    "status": "match",
                    "rel_diff": 2.5e-7,
                    "abs_diff": 4.9e-7,
                },
                {
                    "comparison": "jac_l2",
                    "status": "match",
                    "rel_diff": 1.2e-16,
                    "abs_diff": 1.0e-12,
                },
                {
                    "comparison": "x_l2",
                    "status": "match",
                    "rel_diff": 0.0,
                    "abs_diff": 0.0,
                },
            ]
        )
        text = self._write(tmp_path, reproduction)
        # The old false claim ("rel_diff 0") must not be generated from rows
        # whose recorded rel_diff is non-zero.
        assert "`rel_diff` 0 in" not in text
        assert "`rel_diff` = 0 in 2/4 reachable comparisons" in text
        assert "the 2 non-zero rows are jac_l2 1, median_rel_mae 1" in text
        assert "max 2.5e-07" in text
        assert "`fun` is identical (abs_diff 0) in all 1 cells" in text
        assert "far below the distinctness floor" in text

    def test_readme_anomaly_reasons_are_counted_not_assumed(self, tmp_path):
        """RV-042-F2: observed reasons are counted; absent ones are named."""
        anomaly_rows = [
            {
                "config": "seasonal_reg_on",
                "origin": "2023-01-01",
                "reasons": "distinct_solutions abnormal_status",
                "n_distinct": 5.0,
                "fun_best": -1.0,
            },
            {
                "config": "seasonal_reg_on",
                "origin": "2023-02-01",
                "reasons": "distinct_solutions",
                "n_distinct": 5.0,
                "fun_best": -1.0,
            },
            {
                "config": "no_transfer",
                "origin": "2023-01-01",
                "reasons": "not_enough_converged_starts",
                "n_distinct": None,
                "fun_best": -1.0,
            },
        ]
        reproduction = pd.DataFrame(
            [{"comparison": "fun", "status": "match"}]
        )
        text = self._write(tmp_path, reproduction, anomaly_rows=anomaly_rows)
        assert "abnormal_status 1" in text
        assert "distinct_solutions 2" in text
        assert "not_enough_converged_starts 1" in text
        assert (
            "declared but not observed: nonfinite_fun, nonfinite_x, "
            "transform_boundary"
        ) in text

    def test_readme_states_reproduction_reference_provenance(self, tmp_path):
        """RV-042-F3: the post-seal rewrite of the compared manifests is stated."""
        reproduction = pd.DataFrame(
            [{"comparison": "fun", "status": "match", "rel_diff": 0.0}]
        )
        provenance = {
            "manifests_compared": 96,
            "manifests_equal_sealed": 0,
            "manifests_differ_sealed": 96,
            "units_compared": 96,
            "units_equal_sealed": 96,
            "commits": {"a" * 40: 94, "b" * 40: 2},
            "fit_started_at": [
                "2026-12-11T03:44:49",
                "2026-12-11T06:23:21",
            ],
            "sealed_created_at": "2026-12-08T03:12:12",
            "example": {
                "config": "seasonal_reg_on",
                "origin": "2023-01-01",
                "current": "c" * 64,
                "sealed": "d" * 64,
            },
            "sealed_cells_comparisons": 288,
        }
        text = self._write(tmp_path, reproduction, provenance=provenance)
        assert "### Provenance of the compared artifacts" in text
        assert "96/96 current manifest digests differ" in text
        assert "current `cccccccc...` vs sealed `dddddddd...`" in text
        assert "94 at `aaaaaaaa...`, 2 at `bbbbbbbb...`" in text
        assert "latest `created_at` 2026-12-08T03:12:12" in text
        assert "96/96 cells" in text
        assert "288 `median_rel_mae`/`n_units`/`n_units_excluded`" in text

    def test_readme_omits_provenance_when_manifests_are_sealed(self, tmp_path):
        reproduction = pd.DataFrame(
            [{"comparison": "fun", "status": "match", "rel_diff": 0.0}]
        )
        provenance = {
            "manifests_compared": 96,
            "manifests_equal_sealed": 96,
            "manifests_differ_sealed": 0,
            "units_compared": 96,
            "units_equal_sealed": 96,
            "commits": {},
            "fit_started_at": [],
            "sealed_created_at": None,
            "example": None,
            "sealed_cells_comparisons": 288,
        }
        text = self._write(tmp_path, reproduction, provenance=provenance)
        assert "Provenance of the compared artifacts" not in text


class TestProgressMarker:
    def test_run_writes_the_watchdog_progress_marker(self, monkeypatch, tmp_path):
        monkeypatch.setattr(STAGE, "preflight", lambda cache: {})
        monkeypatch.setattr(
            STAGE,
            "build_plan",
            lambda starts=5: {"origins": [], "configs": [], "cells": []},
        )
        progress = tmp_path / "run" / "progress.json"
        code = STAGE.run(tmp_path / "cache", tmp_path / "run", progress_file=progress)
        assert code == 0
        payload = json.loads(progress.read_text())
        assert payload["total"] == 0
        assert payload["status"] == "finished"
        assert payload["stage"] == STAGE.STAGE


class TestReproductionCheck:
    def _payload(self):
        return {
            "config": "seasonal_reg_on",
            "origin": "2023-01-01",
            "seed": 42,
            "starts": 5,
            "tag": "seasonal_reg_on__2023-01-01__seed42__starts5",
            "fun_start0": -100.0,
            "start_summary": {"rel_mae_median_start0": 1.25},
            "forecast_variability": {
                "n_units_total": 100,
                "n_units_start0": 98,
                "n_units_scored": 98,
                "n_units_excluded": 2,
            },
            "files": {"units": "units_x.csv", "starts": "starts_x.csv"},
            "_start_rows": [
                {
                    "start_index": 0,
                    "x_l2": 10.0,
                    "jac_l2": 0.5,
                }
            ],
        }

    def test_match_and_tolerances_are_recorded(self, tmp_path, monkeypatch):
        frozen_dir = tmp_path / "frozen"
        frozen_dir.mkdir()
        (frozen_dir / "manifest_seasonal_reg_on__2023-01-01__seed42.json").write_text(
            json.dumps(
                {
                    "fit_info": {
                        "map_diagnostics": {
                            "fun": -100.0,
                            "x_l2": 10.0,
                            "jac_l2": 0.5,
                        }
                    }
                }
            )
        )
        cells_csv = tmp_path / "cells.csv"
        pd.DataFrame(
            [
                {
                    "config": "seasonal_reg_on",
                    "origin": "2023-01-01",
                    "median_rel_mae": 1.25,
                    "n_units": 98,
                    "n_excluded": 2,
                }
            ]
        ).to_csv(cells_csv, index=False)
        monkeypatch.setattr(STAGE, "CELLS_CSV", cells_csv)
        rows = STAGE._reproduction_rows([self._payload()], frozen_dir, tmp_path)
        reachable = rows[~rows["comparison"].str.startswith("unit_rel_mae")]
        assert set(reachable["status"]) == {"match"}
        # The per-unit comparison needs the frozen units table; here it is
        # explicitly reported as having no evidence, never silently dropped.
        unit_rows = rows[rows["comparison"].str.startswith("unit_rel_mae")]
        assert set(unit_rows["status"]) == {"not_reachable"}
        assert set(rows["tolerance_mode"]) == {"rel", "abs"}

    def test_unit_rel_mae_compared_when_frozen_units_exist(self, tmp_path, monkeypatch):
        frozen_dir = tmp_path / "frozen"
        frozen_dir.mkdir()
        (frozen_dir / "manifest_seasonal_reg_on__2023-01-01__seed42.json").write_text(
            json.dumps(
                {
                    "fit_info": {
                        "map_diagnostics": {
                            "fun": -100.0,
                            "x_l2": 10.0,
                            "jac_l2": 0.5,
                        }
                    }
                }
            )
        )
        pd.DataFrame({"series": ["A", "B"], "rel_mae": [1.0, 2.0]}).to_csv(
            frozen_dir / "units_seasonal_reg_on__2023-01-01__seed42.csv", index=False
        )
        run_dir = tmp_path / "run"
        (run_dir / "cells").mkdir(parents=True)
        pd.DataFrame(
            {
                "series": ["A", "B"],
                "start_index": [0, 0],
                "rel_mae": [1.0, 2.0 + 5e-7],
            }
        ).to_csv(run_dir / "cells" / "units_x.csv", index=False)
        cells_csv = tmp_path / "cells.csv"
        pd.DataFrame(
            [
                {
                    "config": "seasonal_reg_on",
                    "origin": "2023-01-01",
                    "median_rel_mae": 1.25,
                    "n_units": 100,
                    "n_excluded": 2,
                }
            ]
        ).to_csv(cells_csv, index=False)
        monkeypatch.setattr(STAGE, "CELLS_CSV", cells_csv)
        rows = STAGE._reproduction_rows([self._payload()], frozen_dir, run_dir)
        by_name = rows.set_index("comparison")
        assert by_name.loc["unit_rel_mae_max_abs", "status"] == "match"
        assert by_name.loc["unit_rel_mae_max_abs", "observed"] == pytest.approx(5e-7)
        assert by_name.loc["unit_rel_mae_exclusion_mismatches", "status"] == "match"

    def test_mismatch_is_reported_not_repaired(self, tmp_path, monkeypatch):
        frozen_dir = tmp_path / "frozen"
        frozen_dir.mkdir()
        (frozen_dir / "manifest_seasonal_reg_on__2023-01-01__seed42.json").write_text(
            json.dumps(
                {
                    "fit_info": {
                        "map_diagnostics": {
                            "fun": -101.0,
                            "x_l2": 10.0,
                            "jac_l2": 0.5,
                        }
                    }
                }
            )
        )
        cells_csv = tmp_path / "cells.csv"
        pd.DataFrame(
            [
                {
                    "config": "seasonal_reg_on",
                    "origin": "2023-01-01",
                    "median_rel_mae": 9.0,
                    "n_units": 97,
                    "n_excluded": 2,
                }
            ]
        ).to_csv(cells_csv, index=False)
        monkeypatch.setattr(STAGE, "CELLS_CSV", cells_csv)
        rows = STAGE._reproduction_rows([self._payload()], frozen_dir, tmp_path)
        mismatches = set(rows.loc[rows["status"] == "mismatch", "comparison"])
        assert mismatches == {"fun", "median_rel_mae", "n_units"}
        # The recorded tolerance is the pre-declared one.
        assert set(rows["tolerance"]) == {
            0.0,  # exact count / exclusion-status comparisons
            STAGE.REPRO_FUN_REL_TOL,
            STAGE.REPRO_X_L2_REL_TOL,
            STAGE.REPRO_JAC_L2_REL_TOL,
            STAGE.REPRO_MEDIAN_ABS_TOL,
        }

    def test_reference_records_a_post_seal_manifest_rewrite(
        self, tmp_path, monkeypatch
    ):
        """RV-042-F3: a current manifest that differs from cells.csv is named."""
        frozen_dir = tmp_path / "frozen"
        frozen_dir.mkdir()
        manifest_path = (
            frozen_dir / "manifest_seasonal_reg_on__2023-01-01__seed42.json"
        )
        manifest_path.write_text(
            json.dumps(
                {
                    "commit": "5fe16387" + "0" * 32,
                    "fit_info": {
                        "fit_started_at": "2026-12-11T03:44:49",
                        "map_diagnostics": {
                            "fun": -100.0,
                            "x_l2": 10.0,
                            "jac_l2": 0.5,
                        },
                    },
                }
            )
        )
        units_path = (
            frozen_dir / "units_seasonal_reg_on__2023-01-01__seed42.csv"
        )
        pd.DataFrame({"series": ["A"], "rel_mae": [1.0]}).to_csv(
            units_path, index=False
        )
        cells_csv = tmp_path / "cells.csv"
        pd.DataFrame(
            [
                {
                    "config": "seasonal_reg_on",
                    "origin": "2023-01-01",
                    "seed": 42,
                    "manifest_sha256": "e" * 64,
                    "units_sha256": STAGE._sha256(units_path),
                    "created_at": "2026-12-08T03:12:12",
                }
            ]
        ).to_csv(cells_csv, index=False)
        monkeypatch.setattr(STAGE, "CELLS_CSV", cells_csv)
        reproduction = pd.DataFrame(
            [
                {"comparison": name}
                for name in (
                    "fun",
                    "x_l2",
                    "jac_l2",
                    "median_rel_mae",
                    "n_units",
                    "n_units_excluded",
                )
            ]
        )
        reference = STAGE._reproduction_reference(
            [self._payload()], reproduction, frozen_dir
        )
        assert reference["manifests_compared"] == 1
        assert reference["manifests_equal_sealed"] == 0
        assert reference["manifests_differ_sealed"] == 1
        assert reference["units_compared"] == 1
        assert reference["units_equal_sealed"] == 1
        assert reference["commits"] == {"5fe16387" + "0" * 32: 1}
        assert reference["example"]["current"] == STAGE._sha256(manifest_path)
        assert reference["sealed_cells_comparisons"] == 3
        note = STAGE._provenance_note(reference)
        assert "1/1 differ from the sealed" in note
        assert "1/1 cells" in note
        assert "3 median_rel_mae/n_units/n_units_excluded" in note
        # A sealed (unchanged) manifest produces the base note only.
        sealed_reference = dict(
            reference,
            manifests_equal_sealed=1,
            manifests_differ_sealed=0,
            commits={},
            example=None,
        )
        assert STAGE._provenance_note(sealed_reference) == (
            "payloads were fitted at run_commit_shas; the committed tables were "
            "regenerated by the collector at code_head_sha from those payloads "
            "(the two commits differ by design). tables_digest pins every "
            "generated table; --seal refuses a table that changed after collect."
        )


class TestSealGuard:
    """``--seal`` must not bless a table that no longer matches the manifest."""

    def _bundle(self, tmp_path):
        tables = {
            "start_diagnostics.csv": pd.DataFrame(
                [{"config": "c", "start_index": 0}, {"config": "c", "start_index": 1}]
            ),
            "distinct_solutions.csv": pd.DataFrame([{"config": "c", "n_distinct": 1}]),
            "summary_by_config.csv": pd.DataFrame(
                [{"config": "c", "max_fun_best": -1.0}]
            ),
            "forecast_variability.csv": pd.DataFrame(
                [{"config": "c", "n_units_scored": 3}]
            ),
            "anomalies.csv": pd.DataFrame(columns=["config", "reasons"]),
            "failures.csv": pd.DataFrame(columns=["config", "error"]),
            "representative_failures.csv": pd.DataFrame(columns=["config", "reasons"]),
            "pairwise_distances.csv": pd.DataFrame(columns=["config", "d_0_1"]),
            "reproduction_check.csv": pd.DataFrame(
                [{"comparison": "fun", "status": "match"}]
            ),
            "index.csv": pd.DataFrame(columns=["path", "sha256"]),
        }
        for name, frame in tables.items():
            frame.to_csv(tmp_path / name, index=False)
        (tmp_path / "README.md").write_text("# bundle\n")
        manifest = {
            "counts": {
                "start_rows": 2,
                "distinct_solution_rows": 1,
                "forecast_variability_rows": 1,
                "representative_failures": 0,
                "failures": 0,
                "reproduction_mismatches": 0,
            },
            "tables_digest": STAGE._tables_digest(tmp_path),
        }
        (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest))
        return manifest

    def test_matching_tables_seal_and_record_the_manifest(self, tmp_path):
        self._bundle(tmp_path)
        STAGE._seal(tmp_path)
        sums = (tmp_path / "SHA256SUMS").read_text().strip().splitlines()
        assert sums[-1].endswith("  MANIFEST.json")
        assert (tmp_path / "MANIFEST.json").exists()

    def test_edited_row_count_is_refused_instead_of_blessed(self, tmp_path):
        self._bundle(tmp_path)
        with open(tmp_path / "start_diagnostics.csv", "a") as handle:
            handle.write("c,2\n")
        assert STAGE._seal_count_mismatches(
            tmp_path, json.loads((tmp_path / "MANIFEST.json").read_text())
        )
        with pytest.raises(SystemExit, match="Refusing to seal"):
            STAGE._seal(tmp_path)

    def test_edited_table_value_is_refused_instead_of_blessed(self, tmp_path):
        self._bundle(tmp_path)
        pd.DataFrame([{"config": "c", "max_fun_best": 1e6}]).to_csv(
            tmp_path / "summary_by_config.csv", index=False
        )
        with pytest.raises(SystemExit, match="generated table changed"):
            STAGE._seal(tmp_path)
