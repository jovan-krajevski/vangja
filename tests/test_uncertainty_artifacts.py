"""PROTOCOL §11 uncertainty artifacts (T-020 / P0-15a).

The tests here exercise **emission and labelling only** — no study cell, no
fetch, no HPC, and no NUTS sampling.  The posterior-predictive path uses a
small ADVI fit (a variational posterior, labelled with its inference method)
and the MAP path a small synthetic two-series MAP fit; the fabricated ArviZ
DataTree fixture exercises the NetCDF and transferred-prior paths without any
sampling.

The anti-overclaim rule (AC 4) is pinned in two ways: the label classifier is
unit-tested for MAP, posterior and unknown models, and a forced
``posterior_predictive`` label on the MAP path must raise.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fixed_case_studies import common

ROOT = Path(__file__).resolve().parents[1]
LABELS = set(common.POSTERIOR_PREDICTIVE_LABELS)


# ---------------------------------------------------------------------------
# Fixtures: fabricated source posterior + two small synthetic target fits
# ---------------------------------------------------------------------------


def _source_idata(seed: int = 7, draws: int = 40):
    """A fabricated two-group source posterior (no sampling)."""
    rng = np.random.default_rng(seed)
    posterior = xr.Dataset(
        {
            "ft_0 - intercept": (
                ("chain", "draw"),
                rng.normal(0.5, 0.05, (2, draws)),
            ),
            "fs_0 - beta": (
                ("chain", "draw", "beta_dim"),
                rng.normal(0.1, 0.02, (2, draws, 4)),
            ),
            # Present in the posterior but not declared by any component: it
            # must never be transferred or saved as a prior.
            "unused - variable": (
                ("chain", "draw"),
                rng.normal(0.0, 1.0, (2, draws)),
            ),
        }
    )
    sample_stats = xr.Dataset(
        {"lp": (("chain", "draw"), rng.normal(-10.0, 1.0, (2, draws)))}
    )
    return xr.DataTree(
        dataset=xr.Dataset(),
        children={
            "posterior": xr.DataTree(posterior),
            "sample_stats": xr.DataTree(sample_stats),
        },
    )


def _toy_frames(series=("s1", "s2"), n_train: int = 60, horizon: int = 14):
    rng = np.random.default_rng(11)
    dates = pd.date_range("2020-01-01", periods=n_train, freq="D")
    t = np.arange(n_train)
    train_rows, test_rows = [], []
    for offset, name in enumerate(series):
        base = 0.5 + 0.05 * offset
        y = base + 0.001 * t + 0.05 * np.sin(2 * np.pi * t / 7)
        y = y + rng.normal(0.0, 0.01, n_train)
        train_rows.append(pd.DataFrame({"ds": dates, "y": y, "series": name}))
        future_dates = pd.date_range(
            dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
        )
        holdout = base + 0.001 * (n_train + np.arange(horizon)) + 0.05 * np.sin(
            2 * np.pi * (n_train + np.arange(horizon)) / 7
        )
        test_rows.append(
            pd.DataFrame({"ds": future_dates, "y": holdout, "series": name})
        )
    return pd.concat(train_rows, ignore_index=True), pd.concat(
        test_rows, ignore_index=True
    )


def _transfer_target():
    from vangja import FlatTrend, FourierSeasonality

    return FlatTrend(
        tune_method="prior_from_idata", pool_type="individual"
    ) + FourierSeasonality(
        period=7,
        series_order=2,
        tune_method="prior_from_idata",
        pool_type="individual",
    )


@pytest.fixture(scope="module")
def map_cell():
    """One toy two-series MAP fit with a real transferred prior."""
    source = _source_idata()
    train, test = _toy_frames()
    model = _transfer_target()
    model.fit(
        train,
        scaler="minmax",
        scale_mode="individual",
        sigma_pool_type="individual",
        method="map",
        idata=source,
        random_seed=42,
        progressbar=False,
    )
    horizon = 14
    yhat = model.predict(horizon=horizon)
    return SimpleNamespace(
        model=model,
        source=source,
        train=train,
        test=test,
        yhat=yhat,
        horizon=horizon,
    )


@pytest.fixture(scope="module")
def posterior_cell():
    """One toy two-series ADVI fit: a genuine (variational) posterior trace."""
    source = _source_idata()
    train, test = _toy_frames()
    model = _transfer_target()
    model.fit(
        train,
        scaler="minmax",
        scale_mode="individual",
        sigma_pool_type="individual",
        method="advi",
        n=3000,
        samples=60,
        idata=source,
        random_seed=42,
        progressbar=False,
    )
    horizon = 14
    yhat = model.predict(horizon=horizon)
    return SimpleNamespace(
        model=model,
        source=source,
        train=train,
        test=test,
        yhat=yhat,
        horizon=horizon,
    )


# ---------------------------------------------------------------------------
# AC 2: one transfer-prior derivation, two callers
# ---------------------------------------------------------------------------


def test_transfer_prior_matches_prior_from_idata_derivation():
    """The helper's moments are the MVN ``prior_from_idata`` actually builds.

    ``prior_from_idata`` returns deterministic variables, so the equality is
    proved on its own flattened ``chain x draw`` matrix
    (``pymc_extras.utils.prior._flatten``, the private helper the public call
    uses) and on the variable names it returns.  If pymc-extras changes the
    flattening, this test reds instead of the saved covariance silently
    drifting.
    """
    from pymc_extras.utils.prior import _flatten, _parse_args, prior_from_idata

    import pymc as pm

    idata = _source_idata()
    model = _transfer_target()
    priors, summary = model.transfer_prior(idata)

    assert summary["mapping"] == {
        "ft_0 - intercept": "prior_ft_0 - intercept",
        "fs_0 - beta": "prior_fs_0 - beta",
    }
    assert "unused - variable" not in summary["mapping"]
    assert list(priors) == list(summary["mapping"].values())

    flat = _flatten(idata, **_parse_args([], **summary["mapping"]))
    joint_cov = np.atleast_2d(np.cov(flat["data"], rowvar=False))
    joint_mean = flat["data"].mean(axis=0)
    assert np.array_equal(np.asarray(summary["joint"]["covariance"]), joint_cov)
    assert np.array_equal(np.asarray(summary["joint"]["mean"]), joint_mean)
    assert np.array_equal(
        np.asarray(summary["joint"]["sd"]), np.sqrt(np.diag(joint_cov))
    )
    assert summary["joint"]["size"] == 5
    assert summary["n_draws"] == 80

    # Per-variable blocks sit in mapping order in the same flat matrix.
    intercept = np.asarray(summary["variables"]["ft_0 - intercept"]["covariance"])
    beta = np.asarray(summary["variables"]["fs_0 - beta"]["covariance"])
    flat_intercept = np.atleast_2d(np.cov(flat["data"][:, :1], rowvar=False))
    flat_beta = np.atleast_2d(np.cov(flat["data"][:, 1:], rowvar=False))
    assert np.array_equal(intercept, flat_intercept)
    assert np.array_equal(beta, flat_beta)
    # The joint matrix's diagonal blocks agree up to last-bit rounding.
    assert np.allclose(intercept, np.atleast_2d(joint_cov[:1, :1]))
    assert np.allclose(beta, np.atleast_2d(joint_cov[1:, 1:]))

    with pm.Model():
        direct = prior_from_idata(idata, name="priors", **summary["mapping"])
    assert list(direct) == list(priors)
    assert [v.name for v in direct.values()] == [v.name for v in priors.values()]


def test_fit_and_artifact_writer_share_the_transfer_derivation(map_cell):
    """``fit()`` records the mapping the model actually used; re-deriving it
    from the same source posterior through the same helper reproduces it and
    does not touch the fitted graph."""
    model = map_cell.model
    recorded = model.transfer_prior_info
    assert recorded["mapping"] == {
        "ft_0 - intercept": "prior_ft_0 - intercept",
        "fs_0 - beta": "prior_fs_0 - beta",
    }
    for prior_name in recorded["mapping"].values():
        assert prior_name in model.model.named_vars

    before = sorted(model.model.named_vars)
    priors, summary = model.transfer_prior(map_cell.source)
    assert summary["mapping"] == recorded["mapping"]
    assert np.array_equal(
        np.asarray(summary["joint"]["covariance"]),
        np.asarray(recorded["joint"]["covariance"]),
    )
    assert sorted(model.model.named_vars) == before
    assert list(priors) == list(recorded["mapping"].values())


# ---------------------------------------------------------------------------
# AC 3/4/9: file set, label integrity and sha256 re-verification
# ---------------------------------------------------------------------------


def _write_bundle(cell, out_dir: Path, **overrides) -> dict:
    kwargs = dict(
        study="stocks",
        stage="confirmation",
        origin="2020-03-01",
        config="main",
        model=cell.model,
        future_df=cell.yhat,
        test_df=cell.test,
        horizon=cell.horizon,
        source_idata=cell.source,
        source_fit_info={"method": "nuts", "mcmc_diagnostics": {"max_r_hat": 1.01}},
        source_method="nuts",
        n_predictive_draws=25,
        seed=42,
    )
    kwargs.update(overrides)
    return common.save_uncertainty_artifacts(out_dir, **kwargs)


def test_map_bundle_is_labelled_and_every_hash_reverifies(map_cell, tmp_path):
    out = tmp_path / "confirmation"
    block = _write_bundle(map_cell, out)

    assert set(block["files"]) == {
        "source_posterior",
        "transferred_prior",
        "predictive_draws",
        "per_horizon_errors",
    }
    assert block["gaps"] == []
    assert block["posterior_predictive_label"] == "map_residual_heuristic"
    assert block["posterior_predictive_label"] in LABELS

    # Manifests record path + sha256 + bytes + shape + draws + label.  Each
    # file carries its own role label; the predictive file's label is the
    # block-level posterior-predictive label.
    role_labels = {
        "source_posterior": "source_posterior_draws",
        "transferred_prior": "prior_from_idata_mvn",
        "predictive_draws": block["posterior_predictive_label"],
        "per_horizon_errors": "point_forecast",
    }
    for role, entry in block["files"].items():
        path = out / entry["path"]
        assert path.exists(), role
        assert common.sha256_file(path) == entry["sha256"], role
        assert int(path.stat().st_size) == entry["bytes"], role
        assert entry["label"] == role_labels[role], role
        assert entry["shape"] is not None, role
    assert block["files"]["predictive_draws"]["label"] == (
        block["posterior_predictive_label"]
    )
    predictive = block["files"]["predictive_draws"]
    assert predictive["shape"] == [25, 2, map_cell.horizon]
    assert predictive["draws"] == 25
    assert block["n_predictive_draws"] == 25

    # The .nc is a self-describing DataTree file with diagnostics.
    import arviz as az

    source = az.from_netcdf(out / block["files"]["source_posterior"]["path"])
    assert source.attrs["artifact"] == "source_posterior"
    assert source.attrs["study"] == "stocks"
    assert {"posterior", "sample_stats"} <= set(source.children)
    assert block["files"]["source_posterior"]["format"] == "netcdf4-datatree"

    # The transferred prior JSON carries the mapping and square matrices.
    prior = common.load_json(out / block["files"]["transferred_prior"]["path"])
    assert prior["fit_mapping_matches"] is True
    assert prior["mapping"]["fs_0 - beta"] == "prior_fs_0 - beta"
    beta_cov = np.asarray(prior["variables"]["fs_0 - beta"]["covariance"])
    beta_corr = np.asarray(prior["variables"]["fs_0 - beta"]["correlation"])
    assert beta_cov.shape == (4, 4)
    assert beta_corr.shape == (4, 4)
    assert np.allclose(np.diag(beta_corr), 1.0)
    assert prior["source_posterior_sha256"] == block["files"]["source_posterior"][
        "sha256"
    ]

    # The predictive file says, in its own metadata, what it is not.
    with np.load(out / predictive["path"]) as draws:
        assert str(draws["label"]) == "map_residual_heuristic"
        description = str(draws["label_description"])
        assert "Residual-calibrated heuristic" in description
        assert "NOT a posterior predictive" in description
        assert draws["draws"].shape == (25, 2, map_cell.horizon)
        assert np.isfinite(draws["draws"]).all()

    errors = pd.read_csv(out / block["files"]["per_horizon_errors"]["path"])
    assert len(errors) == 2 * map_cell.horizon
    assert list(errors.columns) == [
        "series",
        "group_code",
        "ds",
        "h",
        "days_ahead",
        "y",
        "yhat",
        "error",
        "abs_error",
        "squared_error",
    ]
    assert errors.groupby("series")["h"].min().eq(1).all()
    assert (errors["days_ahead"] > 0).all()
    assert np.allclose(errors["error"], errors["y"] - errors["yhat"])

    # The manifest embeds the block, and re-verification is green.
    manifest = common.record_artifact(
        out,
        study="stocks",
        stage="confirmation",
        origin="2020-03-01",
        config="main",
        model=map_cell.model,
        unit_df=pd.DataFrame([{"series": "s1", "rel_mae": 1.0}]),
        future_df=map_cell.yhat,
        uncertainty=block,
    )
    assert manifest["artifact_schema"] == "vangja-fixed-case-studies-1.1"
    on_disk = common.load_json(
        out / "manifest_main__2020-03-01__seed42.json"
    )
    assert on_disk["uncertainty"]["posterior_predictive_label"] == (
        "map_residual_heuristic"
    )
    assert common.verify_uncertainty_block(on_disk["uncertainty"], out)


def test_posterior_model_writes_posterior_predictive(posterior_cell, tmp_path):
    out = tmp_path / "confirmation"
    block = _write_bundle(posterior_cell, out)
    assert block["posterior_predictive_label"] == "posterior_predictive"
    assert block["posterior_predictive_label"] in LABELS
    assert block["inference_method"] == "advi"
    with np.load(out / block["files"]["predictive_draws"]["path"]) as draws:
        assert str(draws["label"]) == "posterior_predictive"
        assert str(draws["inference_method"]) == "advi"
        assert "Posterior predictive draws" in str(draws["label_description"])
        assert draws["draws"].shape[0] == block["files"]["predictive_draws"]["draws"]


def test_label_classifier_and_forced_map_label(map_cell, monkeypatch, tmp_path):
    class _Duck:
        random_seed = 1

    class _MethodOnly:
        random_seed = 1
        method = "nuts"

    assert common.posterior_predictive_label(_Duck()) == "not_available"
    assert common.posterior_predictive_label(_MethodOnly()) == "not_available"
    assert common.posterior_predictive_label(map_cell.model) == "map_residual_heuristic"
    assert common.posterior_predictive_label(
        SimpleNamespace(method="nuts", trace=object())
    ) == "posterior_predictive"

    # Mutation-style guard: forcing the posterior-predictive label onto the
    # MAP path must red rather than write an overclaiming artifact.
    monkeypatch.setattr(
        common, "posterior_predictive_label", lambda model: "posterior_predictive"
    )
    with pytest.raises(
        common.UncertaintyArtifactError, match="without a posterior"
    ):
        _write_bundle(map_cell, tmp_path / "mutated")


def test_verify_uncertainty_block_names_deletions_and_tampering(map_cell, tmp_path):
    out = tmp_path / "confirmation"
    block = _write_bundle(map_cell, out)
    assert common.verify_uncertainty_block(block, out)

    with pytest.raises(
        common.UncertaintyArtifactError, match="uncertainty block missing"
    ):
        common.verify_uncertainty_block(None, out)

    dropped = copy.deepcopy(block)
    del dropped["files"]["predictive_draws"]
    with pytest.raises(
        common.UncertaintyArtifactError, match="uncertainty block has no files"
    ):
        common.verify_uncertainty_block({**dropped, "files": {}}, out)

    missing = copy.deepcopy(block)
    victim = out / missing["files"]["per_horizon_errors"]["path"]
    victim.unlink()
    with pytest.raises(
        common.UncertaintyArtifactError, match="uncertainty file missing"
    ):
        common.verify_uncertainty_block(missing, out)

    tampered = copy.deepcopy(block)
    target = out / tampered["files"]["transferred_prior"]["path"]
    target.write_text(target.read_text() + " ")
    with pytest.raises(
        common.UncertaintyArtifactError, match="sha256 mismatch"
    ):
        common.verify_uncertainty_block(tampered, out)


# ---------------------------------------------------------------------------
# AC 5/6/7: schema compatibility, CLI default and cache honesty
# ---------------------------------------------------------------------------


def _load_module(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_1_0_manifest_without_uncertainty_still_loads_in_consumers(tmp_path):
    from fixed_case_studies import leaderboard

    root = tmp_path / "stocks_results"
    cell = root / "development"
    cell.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "series": "AAA",
                "origin": "2023-01-01",
                "config": "main",
                "stage": "development",
                "mae_scaled": 1.0,
                "persistence_mae_scaled": 2.0,
                "rel_mae": 0.5,
                "excluded": False,
            }
        ]
    ).to_csv(cell / "units_main__2023-01-01__seed42.csv", index=False)
    common.save_json(
        cell / "manifest_main__2023-01-01__seed42.json",
        {
            "artifact_schema": "vangja-fixed-case-studies-1.0",
            "study": "stocks",
            "stage": "development",
            "origin": "2023-01-01",
            "config": "main",
            "seed": 42,
            "files": {"forecasts": "x", "units": "y"},
            "fit_info": {},
        },
    )
    assert len(leaderboard.load_units(root)) == 1
    report = _load_module("fixed_case_studies/stocks/05_report.py", "stocks_report")
    assert len(report.collect_units(root)) == 1
    loaded = common.load_json(cell / "manifest_main__2023-01-01__seed42.json")
    assert loaded["artifact_schema"] == "vangja-fixed-case-studies-1.0"
    assert "uncertainty" not in loaded


def test_confirmation_cli_saves_uncertainty_by_default(monkeypatch):
    module = _load_module(
        "fixed_case_studies/stocks/03_run_confirmation.py", "stocks_confirmation"
    )
    monkeypatch.setattr(sys, "argv", ["03_run_confirmation.py"])
    assert module.parse_args().save_uncertainty is True
    monkeypatch.setattr(
        sys, "argv", ["03_run_confirmation.py", "--no-save-uncertainty"]
    )
    assert module.parse_args().save_uncertainty is False
    # The frozen selection behaviour stays untouched.
    import argparse

    from fixed_case_studies.stocks import config as cfg

    assert module.resolve_configs(argparse.Namespace(configs=None)) == [
        cfg.SELECTED_CONFIG
    ]


def test_cached_cell_without_uncertainty_is_reused_and_recorded(monkeypatch, tmp_path):
    from fixed_case_studies.stocks import config as stock_cfg
    from fixed_case_studies.stocks import runner as stock_runner

    out = tmp_path / "confirmation"
    out.mkdir()
    tag = "seasonal_reg_on__2023-01-01__seed42__h30"
    pd.DataFrame(
        [
            {
                "series": "AAA",
                "origin": "2023-01-01",
                "config": "seasonal_reg_on",
                "stage": "confirmation",
                "rel_mae": 1.25,
            }
        ]
    ).to_csv(out / f"units_{tag}.csv", index=False)
    common.save_json(
        out / f"manifest_{tag}.json",
        {
            "artifact_schema": "vangja-fixed-case-studies-1.0",
            "study": "stocks",
            "stage": "confirmation",
            "origin": "2023-01-01",
            "config": "seasonal_reg_on",
            "seed": 42,
            "files": {"forecasts": "x", "units": "y"},
            "fit_info": {},
        },
    )

    def _must_not_fit(*args, **kwargs):
        raise AssertionError("a cached 1.0 cell must be reused without a refit")

    monkeypatch.setattr(stock_runner, "load_origin_data", _must_not_fit)
    for _ in range(2):  # idempotent: one row per cell, never duplicates
        got = stock_runner.run_cell(
            stock_cfg.CONFIGS["seasonal_reg_on"],
            "2023-01-01",
            "confirmation",
            ["AAA"],
            seed=42,
            source_method="nuts",
            out_dir=out,
            horizon_days=30,
            save_uncertainty=True,
        )
        assert got["rel_mae"].tolist() == [1.25]

    gaps = common.load_json(out / "uncertainty_gaps.json")["gaps"]
    assert len(gaps) == 1
    assert gaps[0]["tag"] == tag
    assert "no uncertainty block" in gaps[0]["reason"]


# ---------------------------------------------------------------------------
# AC 8: the smart-home retrospective finalist call shape
# ---------------------------------------------------------------------------


def test_smart_home_finalist_call_shape_emits_the_same_set(map_cell, tmp_path):
    from fixed_case_studies.smart_home import config as home_config
    from fixed_case_studies.smart_home import runner as home_runner

    import inspect

    assert "save_uncertainty" in inspect.signature(home_runner.run_cell).parameters
    finalists = {name for pair in home_config.FINALIST_PAIRS for name in pair}
    assert finalists == {"main", "no_transfer"}
    main_text = (ROOT / "fixed_case_studies/smart_home/03_run_main.py").read_text()
    assert "save_uncertainty=name in finalists" in main_text

    out = tmp_path / "main"
    block = common.save_uncertainty_artifacts(
        out,
        study="smart_home",
        stage="retrospective",
        origin="primary",
        config="main",
        model=map_cell.model,
        future_df=map_cell.yhat,
        test_df=map_cell.test,
        horizon=map_cell.horizon,
        source_idata=map_cell.source,
        source_fit_info={"method": "nuts"},
        source_method="nuts",
        n_predictive_draws=10,
        seed=42,
    )
    assert block["study"] == "smart_home"
    assert block["stage"] == "retrospective"
    assert block["origin"] == "primary"
    assert block["posterior_predictive_label"] == "map_residual_heuristic"
    assert set(block["files"]) == {
        "source_posterior",
        "transferred_prior",
        "predictive_draws",
        "per_horizon_errors",
    }
    assert common.verify_uncertainty_block(block, out)
