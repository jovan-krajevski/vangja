"""Regression tests for the human-ordered audit triage (D-065, T-039).

Covers the confirmed S0/S1 code findings fixed after the frozen artifacts:
S-001 (partial pooling shared locations), S-002 (individual prior_from_idata
doubling variance), S-003 (left-side end-of-history slope potential), P-002
(predict_uncertainty observation noise), P-004 (ts_cv CRPS units/alignment),
I-001 (bootstrap multiplicity), I-003/E-003 (baseline fallback accounting),
D-001/M-003 (forecast horizon coverage + no silent missing dates), M-001/M-002
(smart-home split train_start and pre-test selection cutoffs), and R-006
(host-absolute retained-source roots in the parametric-sensitivity check).

All tests are offline, use tiny synthetic frames under tmp_path and never
write a results tree or touch a frozen bundle.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytest
import xarray as xr

from fixed_case_studies import baselines, common
from vangja import FlatTrend, FourierSeasonality, LinearTrend
from vangja.components import NormalConstant, UniformConstant


def _frame(n: int = 20, series: str = "s", t: np.ndarray | None = None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": np.zeros(n),
            "t": np.linspace(0, 1, n) if t is None else t,
            "series": series,
        }
    )


def _multi_data(n_per_series: int = 20, n_series: int = 2) -> pd.DataFrame:
    return pd.concat(
        [_frame(n_per_series, series=f"s{i}") for i in range(n_series)],
        ignore_index=True,
    )


def _idata(posterior: dict[str, np.ndarray]) -> az.InferenceData:
    return az.from_dict({"posterior": posterior})


# ---------------------------------------------------------------------------
# S-001: partial pooling without transfer has free shared locations
# ---------------------------------------------------------------------------


def test_s001_partial_pooling_shared_slope_and_delta_are_free_rvs():
    data = _multi_data()
    lt = LinearTrend(
        n_changepoints=2,
        pool_type="partial",
        delta_pool_type="partial",
        tune_method=None,
    )
    with pm.Model() as model:
        lt.definition(model, data, {}, priors=None, idata=None)
        shared_slope = model.named_vars["lt_0 - slope_shared"]
        shared_delta = model.named_vars["lt_0 - delta_shared"]
        assert shared_slope in model.free_RVs
        assert shared_delta in model.free_RVs
        assert isinstance(shared_slope.owner.op, pm.Normal)
        assert isinstance(shared_delta.owner.op, pm.Laplace)
        # The group slopes are offsets around the learned shared location.
        assert model.named_vars["lt_0 - slope"] not in model.free_RVs
        assert model.named_vars["lt_0 - delta"] not in model.free_RVs


# ---------------------------------------------------------------------------
# S-002: individual prior_from_idata uses the source marginal, not extra noise
# ---------------------------------------------------------------------------


def test_s002_individual_prior_from_idata_uses_marginal_mean_and_sd():
    data = _multi_data()
    source = np.linspace(0.4, 0.6, 10)[None, :]
    idata = _idata({"lt_0 - slope": source})
    lt = LinearTrend(tune_method="prior_from_idata", pool_type="individual", n_changepoints=0)
    with pm.Model() as model:
        # A sentinel prior draw different from the posterior mean proves the
        # shared MVN draw is not used as an extra Normal location.
        lt.definition(
            model,
            data,
            {},
            priors={"prior_lt_0 - slope": pytensor.tensor.as_tensor(999.0)},
            idata=idata,
        )
        slope = model.named_vars["lt_0 - slope"]
        assert slope in model.free_RVs
        mu = float(np.asarray(slope.owner.inputs[2].eval()).ravel()[0])
        sd = float(np.asarray(slope.owner.inputs[3].eval()).ravel()[0])
        assert mu == pytest.approx(float(source.mean()))
        assert sd == pytest.approx(float(source.std()))
        assert mu != pytest.approx(999.0)


def test_jss_local_manuscript_hash_mismatch_is_rejected(tmp_path, monkeypatch):
    from fixed_case_studies.jss_paper import build as jss

    blocks = tmp_path / "examples" / "jss" / "BLOCKS.json"
    blocks.parent.mkdir(parents=True)
    paper = tmp_path / "paper" / "jss" / "paper.tex"
    paper.parent.mkdir(parents=True)
    paper.write_text("local manuscript\n", encoding="utf-8")
    blocks.write_text(json.dumps({"paper_sha256": "0" * 64}), encoding="utf-8")
    monkeypatch.setattr(jss, "ROOT", tmp_path)
    monkeypatch.setattr(jss, "BLOCKS_PATH", blocks)
    with pytest.raises(jss.BuildError, match="paper/jss/paper.tex sha256"):
        jss._paper_sha256()
    # A clean clone without the local manuscript trusts the committed registry.
    paper.unlink()
    assert jss._paper_sha256() == "0" * 64
    # A matching local manuscript is accepted.
    paper.write_text("local manuscript\n", encoding="utf-8")
    matching = hashlib.sha256(paper.read_bytes()).hexdigest()
    blocks.write_text(json.dumps({"paper_sha256": matching}), encoding="utf-8")
    assert jss._paper_sha256() == matching


def test_s002_fourier_individual_prior_from_idata_matches_source_moments():
    data = _multi_data()
    beta = np.arange(4, dtype=float)[None, None, :] + np.linspace(
        0.1, 0.8, 8
    )[None, :, None]
    source = beta.reshape(1, 8, 4)
    idata = _idata({"fs_0 - beta": source})
    fs = FourierSeasonality(
        period=60, series_order=2, tune_method="prior_from_idata", pool_type="individual"
    )
    with pm.Model() as model:
        fs.definition(
            model,
            data,
            {},
            priors={"prior_fs_0 - beta": pytensor.tensor.as_tensor(np.zeros((1, 4)))},
            idata=idata,
        )
        beta_var = model.named_vars["fs_0 - beta"]
        assert beta_var in model.free_RVs
        # Independent N(mu, sd) with the source marginal moments, broadcast per group.
        assert isinstance(beta_var.owner.op, pm.Normal)
        assert beta_var.type.shape == (2, 4)
        mu = np.asarray(beta_var.owner.inputs[2].eval()).ravel()
        sd = np.asarray(beta_var.owner.inputs[3].eval()).ravel()
        assert np.allclose(mu, source.mean(axis=(1, 0)))
        assert np.allclose(sd, source.std(axis=(1, 0)))
        assert np.all(sd > 0)
        assert not np.allclose(mu, 0.0)


def test_s002_individual_delta_prior_from_idata_uses_marginal_laplace_moments():
    data = _multi_data()
    rng = np.random.default_rng(0)
    slope = np.linspace(0.4, 0.6, 10)[None, :]
    delta = 0.1 + rng.normal(0.0, 0.02, size=(1, 10, 2))
    idata = _idata({"lt_0 - slope": slope, "lt_0 - delta": delta})
    lt = LinearTrend(
        n_changepoints=2,
        tune_method="prior_from_idata",
        delta_tune_method="prior_from_idata",
        pool_type="individual",
    )
    with pm.Model() as model:
        lt.definition(
            model,
            data,
            {},
            priors={
                "prior_lt_0 - slope": pytensor.tensor.as_tensor(999.0),
                "prior_lt_0 - delta": pytensor.tensor.as_tensor(
                    np.array([999.0, 999.0])
                ),
            },
            idata=idata,
        )
        delta_var = model.named_vars["lt_0 - delta"]
        assert delta_var in model.free_RVs
        assert isinstance(delta_var.owner.op, pm.Laplace)
        assert delta_var.type.shape == (2, 2)
        mu = np.asarray(delta_var.owner.inputs[2].eval()).ravel()
        scale = np.asarray(delta_var.owner.inputs[3].eval()).ravel()
        assert np.allclose(mu, delta.mean(axis=(0, 1)))
        assert np.allclose(scale, delta.std(axis=(0, 1)) / np.sqrt(2))
        assert np.all(scale > 0)
        assert not np.allclose(mu, 999.0)


@pytest.mark.parametrize(
    ("component_factory", "key", "expected_op"),
    [
        (
            lambda: FlatTrend(tune_method="prior_from_idata", pool_type="individual"),
            "ft_0 - intercept",
            pm.Normal,
        ),
        (
            lambda: NormalConstant(
                tune_method="prior_from_idata", pool_type="individual"
            ),
            "nc_0 - c",
            pm.Normal,
        ),
        (
            lambda: UniformConstant(
                -5,
                5,
                tune_method="prior_from_idata",
                pool_type="individual",
            ),
            "uc_0 - c",
            pm.TruncatedNormal,
        ),
    ],
    ids=["flat_trend", "normal_constant", "uniform_constant"],
)
def test_s002_other_components_individual_prior_from_idata_use_marginal_moments(
    component_factory, key, expected_op
):
    data = _multi_data()
    source = np.linspace(0.4, 0.6, 10)[None, :]
    idata = _idata({key: source})
    component = component_factory()
    with pm.Model() as model:
        component.definition(
            model,
            data,
            {},
            priors={"prior_sentinel": pytensor.tensor.as_tensor(999.0)},
            idata=idata,
        )
        var = model.named_vars[key]
        assert var in model.free_RVs
        assert isinstance(var.owner.op, expected_op)
        assert var.type.shape == (2,)
        mu = float(np.asarray(var.owner.inputs[2].eval()).ravel()[0])
        sd = float(np.asarray(var.owner.inputs[3].eval()).ravel()[0])
        assert mu == pytest.approx(float(source.mean()))
        assert sd == pytest.approx(float(source.std()))
        assert mu != pytest.approx(999.0)


# ---------------------------------------------------------------------------
# S-003: left-side trend potential uses the end-of-history slope
# ---------------------------------------------------------------------------


def test_individual_prior_from_idata_section11_writer_fails_closed(tmp_path):
    from fixed_case_studies import common

    model = FlatTrend(tune_method="prior_from_idata", pool_type="individual")
    idxs: dict[str, int] = {}
    model._assign_model_idx(idxs)
    model.transfer_prior_info = {
        "mapping": {"ft_0 - intercept": "prior_ft_0 - intercept"}
    }
    model.transfer_marginal_info = None
    model.random_seed = 42
    model.method = "map"
    model.trace = None
    out = tmp_path / "individual"
    with pytest.raises(
        common.UncertaintyArtifactError,
        match="individual-pooling prior_from_idata",
    ):
        common.save_uncertainty_artifacts(
            out,
            study="test",
            stage="test",
            origin="2020-01-01",
            config="transfer_only",
            model=model,
            future_df=pd.DataFrame(),
            horizon=5,
            source_idata=SimpleNamespace(),
            seed=42,
        )
    assert not out.exists() or not any(out.iterdir())


def test_s003_left_side_potential_zero_at_matching_end_of_history_slope():
    data = _frame()
    slope_samples = np.linspace(0.4, 0.6, 10)[None, :]
    delta_samples = np.tile(np.array([0.1, 0.2])[None, None, :], (1, 10, 1))
    idata = _idata({"lt_0 - slope": slope_samples, "lt_0 - delta": delta_samples})
    lt = LinearTrend(
        n_changepoints=2,
        delta_side="left",
        pool_type="complete",
        tune_method="parametric",
        delta_tune_method="parametric",
        loss_factor_for_tune=1.0,
    )
    with pm.Model() as model:
        lt.definition(model, data, {}, priors=None, idata=idata)
        slope = model.named_vars["lt_0 - slope"]
        delta = model.named_vars["lt_0 - delta"]
        loss = model.named_vars["lt_0 - slope - loss"]
        f = pytensor.function([slope, delta], loss)
    end_mean = float(np.mean(slope_samples + delta_samples.sum(axis=-1)))
    # slope + sum(delta) == end_mean -> zero potential.
    at_match = f(np.asarray(end_mean - 0.3), np.asarray([0.1, 0.2]))
    assert at_match == pytest.approx(0.0, abs=1e-6)
    away = f(np.asarray(end_mean - 0.3 + 0.5), np.asarray([0.1, 0.2]))
    assert away == pytest.approx(-0.25)


# ---------------------------------------------------------------------------
# P-002: predict_uncertainty MCMC/VI intervals include observation noise
# ---------------------------------------------------------------------------


def test_p002_predict_uncertainty_adds_observation_noise():
    rng = np.random.default_rng(0)
    n = 40
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": 0.5 + rng.normal(0, 0.2, n),
            "series": "s",
        }
    )
    model = FlatTrend(intercept_mean=0.5, intercept_sd=0.2)
    model.fit(
        data,
        scaler="minmax",
        scale_mode="individual",
        sigma_pool_type="individual",
        method="advi",
        n=100,
        samples=40,
        random_seed=42,
        progressbar=False,
    )
    out = model.predict_uncertainty(horizon=5, uncertainty_samples=40, interval_width=0.95)
    width = (out["yhat_upper_0"] - out["yhat_lower_0"]).to_numpy()
    assert np.all(np.isfinite(width))
    # Observation sigma is in the data; the predictive interval must be wider
    # than a zero-noise interval (which would collapse to the tiny intercept
    # spread for this flat model).
    assert float(width.mean()) > 0.05


# ---------------------------------------------------------------------------
# P-004: ts_cv CRPS units + multi-series alignment + observation noise
# ---------------------------------------------------------------------------


class _FakeTraceModel:
    def __init__(self, groups, scales, predictions, sigma=0.0, draws=4):
        self.groups_ = {code: name for code, name in enumerate(groups)}
        self.y_scale_params = {
            code: {"y_min": float(scales[name][0]), "y_max": float(scales[name][1])}
            for code, name in self.groups_.items()
        }
        self._per_series_scales = scales
        self._predictions = predictions  # dict series -> scaled array over T
        self.t_scale_params = {
            "ds_min": pd.Timestamp("2020-01-01"),
            "ds_max": pd.Timestamp("2020-01-31"),
        }
        # posterior: chain=1, draw=draws; scalars are fine because _predict
        # ignores parameter values in this fake model.
        self.trace = SimpleNamespace(
            posterior=xr.Dataset(
                {
                    "sigma": (("chain", "draw"), np.full((1, draws), float(sigma))),
                }
            )
        )

    def _predict(self, future, mode, draw, trace):
        cols = []
        for code in sorted(self.groups_):
            series = self.groups_[code]
            cols.append(self._predictions[series])
        return np.vstack(cols)


def test_p004_score_fold_aligns_scaled_truth_for_multi_series():
    from fixed_case_studies.hyperparams import ts_cv

    dates = pd.date_range("2020-02-01", periods=4, freq="D")
    # Raw values on very different scales; the fake model predicts in scaled
    # space with the model's per-series minmax maps.
    scales = {"A": (0.0, 100.0), "B": (1000.0, 2000.0)}
    preds = {
        "A": np.array([0.1, 0.2, 0.3, 0.4]),
        "B": np.array([0.5, 0.4, 0.3, 0.2]),
    }
    model = _FakeTraceModel(["A", "B"], scales, preds, sigma=0.0)
    held = pd.concat(
        [
            pd.DataFrame(
                {
                    "ds": dates,
                    "series": "A",
                    "y": 0.0 + np.array([0.1, 0.2, 0.3, 0.4]) * 100.0,
                }
            ),
            pd.DataFrame(
                {
                    "ds": dates,
                    "series": "B",
                    "y": 1000.0 + np.array([0.5, 0.4, 0.3, 0.2]) * 1000.0,
                }
            ),
        ],
        ignore_index=True,
    )
    score = ts_cv.score_fold(model, held, n_samples=4, seed=0)
    assert score["n_groups"] == 2
    assert score["n_points"] == 8
    assert score["crps"] == pytest.approx(0.0, abs=1e-9)
    assert score["mae"] == pytest.approx(0.0, abs=1e-9)


def test_p004_predictive_draws_include_observation_noise():
    from fixed_case_studies.hyperparams import ts_cv

    model = _FakeTraceModel(
        ["A"], {"A": (0.0, 1.0)}, {"A": np.zeros(3)}, sigma=0.5, draws=1000
    )
    future = pd.DataFrame({"ds": pd.date_range("2020-02-01", periods=3), "t": [0.0, 0.1, 0.2]})
    draws = ts_cv.predictive_draws(model, future, n_samples=1000, seed=0)
    assert draws.shape == (1000, 1, 3)
    # Zero-mean predictions plus N(0, 0.5) observation noise (3000 draws).
    assert float(np.std(draws)) == pytest.approx(0.5, abs=0.03)


# ---------------------------------------------------------------------------
# I-001: two-way block bootstrap keeps resample multiplicities
# ---------------------------------------------------------------------------


def _manual_bootstrap_with_multiplicity(df, n_iter, seed):
    rng = np.random.default_rng(seed)
    series_choices = df["series"].unique()
    block_choices = df["origin_block"].unique()
    medians = []
    for _ in range(n_iter):
        s = rng.choice(series_choices, size=len(series_choices), replace=True)
        b = rng.choice(block_choices, size=len(block_choices), replace=True)
        s_counts = pd.Series(s).value_counts()
        b_counts = pd.Series(b).value_counts()
        mult = (
            df["series"].map(s_counts).fillna(0).astype(int).to_numpy()
            * df["origin_block"].map(b_counts).fillna(0).astype(int).to_numpy()
        )
        sub = df.loc[np.repeat(df.index.to_numpy(), mult)]
        medians.append(float(sub["diff_rel_mae"].median()))
    return np.asarray(medians)


def test_i001_bootstrap_preserves_duplicate_resamples():
    rows = []
    values = {
        ("A", "X"): 1.0,
        ("A", "Y"): 2.0,
        ("B", "X"): 4.0,
        ("B", "Y"): 8.0,
        ("C", "X"): 16.0,
        ("C", "Y"): 32.0,
    }
    for (series, block), value in values.items():
        rows.append({"series": series, "origin_block": block, "diff_rel_mae": value})
    paired = pd.DataFrame(rows)
    summary = common.two_way_block_bootstrap(paired, n_iter=37, seed=3)
    medians = _manual_bootstrap_with_multiplicity(paired, 37, 3)
    assert summary["n_iter"] == 37
    assert summary["median_diff"] == pytest.approx(float(np.median(medians)))
    assert summary["ci_2p5"] == pytest.approx(float(np.percentile(medians, 2.5)))
    assert summary["ci_97p5"] == pytest.approx(float(np.percentile(medians, 97.5)))

    # And the old isin-collapsed mask would give a visibly different spread.
    rng = np.random.default_rng(3)
    collapsed = []
    for _ in range(37):
        s = rng.choice(paired["series"].unique(), size=3, replace=True)
        b = rng.choice(paired["origin_block"].unique(), size=2, replace=True)
        sub = paired[paired["series"].isin(s) & paired["origin_block"].isin(b)]
        collapsed.append(float(sub["diff_rel_mae"].median()))
    assert summary["ci_97p5"] != pytest.approx(float(np.percentile(collapsed, 97.5)))


# ---------------------------------------------------------------------------
# I-003/E-003: baseline fallbacks are recorded, never silent
# ---------------------------------------------------------------------------


def test_i003_failing_baseline_records_fallback_columns_and_manifest(tmp_path):
    n_train, n_test = 20, 5
    dates = pd.date_range("2020-01-01", periods=n_train + n_test, freq="D")
    train = pd.DataFrame(
        {"ds": dates[:n_train], "y": np.arange(n_train, dtype=float), "series": "s"}
    )
    test = pd.DataFrame(
        {
            "ds": dates[n_train:],
            "y": np.arange(n_train, n_train + n_test, dtype=float),
            "series": "s",
        }
    )

    def broken(y, h):
        raise RuntimeError("fit exploded")

    log: list[dict] = []
    unit, forecasts, _elapsed = baselines.evaluate_baselines(
        train,
        test,
        [("broken", "Broken", broken), ("persistence", "Persistence", baselines.persistence)],
        origin="o1",
        stage="retrospective",
        scale_mode="minmax_individual",
        fallback_log=log,
    )
    broken_units = unit[unit["config"] == "broken"]
    assert len(broken_units) == 1
    assert bool(broken_units["fallback"].iloc[0]) is True
    assert "fit exploded" in broken_units["fallback_reason"].iloc[0]
    assert bool(forecasts.loc[forecasts["baseline"] == "broken", "fallback"].iloc[0]) is True
    assert log[0]["baseline"] == "broken" and log[0]["n_fallbacks"] == 1
    assert log[1]["baseline"] == "persistence" and log[1]["n_fallbacks"] == 0

    out_dir = tmp_path / "baselines"
    unit2 = baselines.run_baselines_origin(
        train,
        test,
        [("broken", "Broken", broken)],
        origin="o1",
        stage="retrospective",
        scale_mode="minmax_individual",
        study="test",
        out_dir=out_dir,
    )
    manifest = common.load_json(out_dir / "manifest_baselines__o1__seed42.json")
    assert manifest["baseline_fallbacks_total"] == 1
    assert manifest["baselines"]["broken"]["n_fallbacks"] == 1
    assert manifest["baseline_fallbacks"]["broken"]["fallbacks"][0]["series"] == "s"
    assert len(unit2) == 1


# ---------------------------------------------------------------------------
# D-001/M-003: forecast horizon covers the frozen split window
# ---------------------------------------------------------------------------


def test_d001_forecast_horizon_extends_to_split_date_and_rejects_missing_dates():
    from fixed_case_studies.stocks import runner

    class _Model:
        t_scale_params: ClassVar[dict] = {
            "ds_max": pd.Timestamp("2023-09-29")
        }  # Friday before Sunday origin

    assert runner.forecast_horizon("2023-10-01", 365, _Model()) == 367
    assert runner.forecast_horizon("2023-10-02", 365, _Model()) == 368
    assert runner.forecast_horizon("2023-10-02", 10, SimpleNamespace()) == 10

    class _SameDayModel:
        t_scale_params: ClassVar[dict] = {"ds_max": pd.Timestamp("2023-10-02")}

    assert runner.forecast_horizon("2023-10-02", 365, _SameDayModel()) == 365

    class _MetricModel:
        y_scale_params: ClassVar[dict] = {
            "scaler": "maxabs",
            "y_min": 0.0,
            "y_max": 1.0,
        }
        groups_: ClassVar[dict] = {0: "A"}
        data: ClassVar[pd.DataFrame] = pd.DataFrame(
            {"series": ["A"] * 2, "y": [0.0, 1.0]}
        )

    test = pd.DataFrame(
        {"ds": pd.to_datetime(["2023-09-30", "2023-10-01"]), "y": [1.0, 2.0], "series": "A"}
    )
    future = pd.DataFrame(
        {"ds": pd.to_datetime(["2023-09-30"]), "yhat_0": [1.5]}
    )
    with pytest.raises(ValueError, match="missing 1 test date.*A"):
        common.unit_metrics(_MetricModel(), test, future, origin="o", config="c", stage="s")


# ---------------------------------------------------------------------------
# M-001/M-002: smart-home split honors train_start and selection stays pre-test
# ---------------------------------------------------------------------------


def test_m001_train_test_for_split_honors_train_start(monkeypatch):
    from fixed_case_studies.smart_home import config as home_cfg

    dates = pd.date_range("2016-01-01", "2016-12-16", freq="D")
    sh = pd.DataFrame(
        {
            "ds": dates,
            **{col: np.zeros(len(dates)) for col in home_cfg.SMART_HOME_COLUMNS},
        }
    )
    temp = pd.DataFrame(
        {
            "ds": dates,
            "y": np.zeros(len(dates)),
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
    train, test, temp_train = home_cfg.train_test_for_split(
        "2016-07-01", train_start="2016-04-01"
    )
    assert train["ds"].min() == pd.Timestamp("2016-04-01")
    assert train["ds"].max() == pd.Timestamp("2016-06-30")
    assert train["ds"].nunique() == 91
    assert test["ds"].min() == pd.Timestamp("2016-07-01")
    assert temp_train["ds"].max() == pd.Timestamp("2016-06-30")


def test_m002_selection_cutoffs_end_before_primary_test_start():
    from fixed_case_studies.prior_selection import grids

    assert "2016-07-01" not in grids.SMART_HOME_SELECTION_CUTOFFS
    for cutoff in grids.SMART_HOME_SELECTION_CUTOFFS:
        assert pd.Timestamp(cutoff) <= pd.Timestamp("2016-04-01")


# ---------------------------------------------------------------------------
# R-006: host-absolute recorded retained-source roots compare canonically
# ---------------------------------------------------------------------------


def test_r006_normalise_retained_roots_maps_host_absolute_paths():
    import importlib

    stage = importlib.import_module("fixed_case_studies.stocks.15_parametric_sensitivity")
    root = Path.cwd()
    absolute = str(root / ".pi" / "state" / "worktrees" / "T-022" / "fixed_case_studies" / "smart_home" / "results" / "main")
    record = {
        "stocks_results_root": ".pi/state/worktrees/T-021/fixed_case_studies/stocks/results/confirmation",
        "smart_home_results_root": absolute,
        "other": 1,
    }
    normal = stage._normalise_retained_roots(record)
    assert normal["smart_home_results_root"] == ".pi/state/worktrees/T-022/fixed_case_studies/smart_home/results/main"
    assert normal["stocks_results_root"] == record["stocks_results_root"]
    assert normal["other"] == 1


# ---------------------------------------------------------------------------
# C-004: Fourier partial-pooling scale prior is HalfNormal (paper now matches)
# ---------------------------------------------------------------------------


def test_c004_fourier_partial_scale_is_halfnormal_and_trend_is_halfcauchy():
    data = _multi_data()
    lt = LinearTrend(n_changepoints=0, pool_type="partial", tune_method=None)
    fs = FourierSeasonality(period=60, series_order=2, pool_type="partial", tune_method=None)
    with pm.Model() as model:
        lt.definition(model, data, {}, priors=None, idata=None)
        fs.definition(model, data, {}, priors=None, idata=None)
        assert isinstance(model.named_vars["lt_0 - slope_sigma"].owner.op, pm.HalfCauchy)
        assert isinstance(model.named_vars["fs_0 - beta_sigma"].owner.op, pm.HalfNormal)
