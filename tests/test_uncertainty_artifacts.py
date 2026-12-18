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
import hashlib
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
    """Two-group target whose prior_from_idata path uses the joint MVN.

    After the audit S-002 fix, individual pooling uses independent marginal
    priors instead of the joint MVN; partial pooling keeps the two-group
    geometry while exercising the joint MVN path these tests cover.
    """
    from vangja import FlatTrend, FourierSeasonality

    return FlatTrend(
        tune_method="prior_from_idata", pool_type="partial"
    ) + FourierSeasonality(
        period=7,
        series_order=2,
        tune_method="prior_from_idata",
        pool_type="partial",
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
    assert summary["declared"] == ["ft_0 - intercept", "fs_0 - beta"]
    assert summary["dropped"] == []
    assert summary["finite"] is True
    assert len(summary["source_draws_sha256"]) == 64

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
    assert summary["source_draws_sha256"] == recorded["source_draws_sha256"]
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
    assert block["inference_class"] == "map_point"
    assert block["source_inference_class"] == "mcmc"
    assert block["source_covariance_capable"] is True
    assert block["includes_observation_noise"] is False
    assert block["usable_for_interval_scores"] is False
    assert block["aligned_with_forecasts"] is True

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
    assert predictive["aligned_with_forecasts"] is True
    assert predictive["usable_for_interval_scores"] is False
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
        assert "not usable" in description
        assert draws["draws"].shape == (25, 2, map_cell.horizon)
        assert np.isfinite(draws["draws"]).all()
        assert str(draws["inference_class"]) == "map_point"
        assert bool(draws["includes_observation_noise"]) is False
        assert bool(draws["usable_for_interval_scores"]) is False
        assert bool(draws["aligned_with_forecasts"]) is True
        assert int(draws["dof"]) == max(len(map_cell.model.data) - 2, 1)
        assert "predict_uncertainty" in str(draws["dof_basis"])
        assert "predict_uncertainty" in str(draws["noise_source"])

    errors = pd.read_csv(out / block["files"]["per_horizon_errors"]["path"])
    assert len(errors) == 2 * map_cell.horizon
    assert list(errors.columns) == [
        "series",
        "group_code",
        "ds",
        "h",
        "draw_index",
        "days_ahead",
        "y",
        "yhat",
        "error",
        "abs_error",
        "squared_error",
    ]
    assert errors.groupby("series")["h"].min().eq(1).all()
    assert (errors["days_ahead"] > 0).all()
    anchor = pd.Timestamp(map_cell.model.t_scale_params["ds_max"])
    expected_h = (pd.to_datetime(errors["ds"]) - anchor).dt.days
    assert (errors["h"] == expected_h).all()
    assert (errors["draw_index"] == errors["h"] - 1).all()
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
    assert block["inference_class"] == "vi_meanfield"
    assert block["includes_observation_noise"] is True
    assert block["usable_for_interval_scores"] is True
    assert "inference_diagnostics" in {gap["component"] for gap in block["gaps"]}
    with np.load(out / block["files"]["predictive_draws"]["path"]) as draws:
        assert str(draws["label"]) == "posterior_predictive"
        assert str(draws["inference_method"]) == "advi"
        assert str(draws["distribution"]) == (
            "posterior_draws_with_observation_noise"
        )
        assert "Posterior predictive draws" in str(draws["label_description"])
        assert "vi_meanfield" in str(draws["label_description"])
        assert bool(draws["includes_observation_noise"]) is True
        assert draws["draws"].shape[0] == block["files"]["predictive_draws"]["draws"]
        posterior = posterior_cell.model.trace.posterior
        available = int(posterior.sizes["chain"] * posterior.sizes["draw"])
        assert int(draws["n_available_draws"]) == available
        assert bool(draws["draws_subsampled"]) is (available > 25)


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

    # A relabelled predictive file must not pass even when the manifest is
    # updated to the new hash/byte size: the file's own metadata is checked.
    relabelled = copy.deepcopy(block)
    draw_path = out / relabelled["files"]["predictive_draws"]["path"]
    with np.load(draw_path) as payload:
        arrays = {key: payload[key] for key in payload.files}
    arrays["label"] = np.asarray("posterior_predictive")
    np.savez_compressed(draw_path, **arrays)
    relabelled["files"]["predictive_draws"]["sha256"] = common.sha256_file(draw_path)
    relabelled["files"]["predictive_draws"]["bytes"] = int(
        draw_path.stat().st_size
    )
    with pytest.raises(
        common.UncertaintyArtifactError, match="label mismatch"
    ):
        common.verify_uncertainty_block(relabelled, out)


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


# ---------------------------------------------------------------------------
# Reviewer-driven regressions: divergence, alignment, gaps and wiring
# ---------------------------------------------------------------------------


def test_prior_source_draw_digest_mismatch_is_refused(map_cell, tmp_path):
    """The writer must not save moments from a different trace than fit used.

    Same variable names, same shapes, different draws: only the digest can
    tell them apart, and AC 2 asks that the saved prior cannot diverge from
    the prior the fit used.
    """
    other_source = _source_idata(seed=99)
    with pytest.raises(
        common.UncertaintyArtifactError, match="source draws differ"
    ):
        _write_bundle(
            map_cell,
            tmp_path / "digest",
            source_idata=other_source,
        )


def test_declared_but_absent_transfer_variables_are_reported():
    """A declared transfer variable missing from the source is not silent."""
    idata = _source_idata()
    del idata["posterior"]["fs_0 - beta"]
    model = _transfer_target()
    priors, summary = model.transfer_prior(idata)
    assert summary["declared"] == ["ft_0 - intercept", "fs_0 - beta"]
    assert summary["dropped"] == ["fs_0 - beta"]
    assert summary["mapping"] == {"ft_0 - intercept": "prior_ft_0 - intercept"}
    assert list(priors) == ["prior_ft_0 - intercept"]


def test_gapped_test_rows_align_to_the_draw_axis(map_cell):
    """``h``/``draw_index`` are calendar-day steps, not matched-row counters.

    The stocks study scores trading days, so dropping a weekend must leave a
    gap in ``h`` that indexes the daily draw axis exactly.
    """
    anchor = pd.Timestamp(map_cell.model.t_scale_params["ds_max"])
    gapped = map_cell.test[
        pd.to_datetime(map_cell.test["ds"]).isin(
            pd.to_datetime(
                ["2020-03-01", "2020-03-04", "2020-03-09", "2020-03-14"]
            )
        )
    ]
    errors = common.per_horizon_errors(map_cell.model, gapped, map_cell.yhat)
    assert not errors.empty
    expected_h = (pd.to_datetime(errors["ds"]) - anchor).dt.days
    assert (errors["h"] == expected_h).all()
    assert (errors["draw_index"] == errors["h"] - 1).all()
    # Matched-row counting would give 1,2,3,4; the calendar steps are 1,4,9,14.
    assert sorted(errors["h"].unique()) == [1, 4, 9, 14]


def test_no_aligned_test_rows_is_recorded_as_a_gap(map_cell, tmp_path):
    out = tmp_path / "unaligned"
    far_away = map_cell.test.copy()
    far_away["ds"] = far_away["ds"] + pd.Timedelta(days=3650)
    block = _write_bundle(map_cell, out, test_df=far_away)
    reasons = {gap["component"] for gap in block["gaps"]}
    assert "per_horizon_errors" in reasons
    assert block["files"]["per_horizon_errors"]["shape"] == [0, 11]


def test_fit_without_recorded_mapping_is_not_claimed_as_matching(
    map_cell, monkeypatch, tmp_path
):
    monkeypatch.setattr(map_cell.model, "transfer_prior_info", None)
    out = tmp_path / "no-record"
    block = _write_bundle(map_cell, out)
    prior = common.load_json(out / block["files"]["transferred_prior"]["path"])
    assert prior["fit_mapping_matches"] is None
    reasons = [gap["component"] for gap in block["gaps"]]
    assert "transferred_prior" in reasons


def test_stocks_run_cell_emits_the_block_from_the_cached_source(
    map_cell, monkeypatch, tmp_path
):
    """The runner wiring, not just the helper: one source reference, one block."""
    from fixed_case_studies.stocks import config as stock_cfg
    from fixed_case_studies.stocks import runner as stock_runner

    calls = {"source": 0}

    def _load_origin_data(*args, **kwargs):
        return (
            map_cell.train,
            map_cell.test,
            map_cell.train,
            map_cell.test,
            {"n_used": 2},
        )

    def _source(*args, **kwargs):
        calls["source"] += 1
        return stock_runner.SourceRef(
            trace=map_cell.source,
            t_scale_params=map_cell.model.t_scale_params,
            fit_info={"method": "nuts", "mcmc_diagnostics": {"max_r_hat": 1.01}},
        )

    monkeypatch.setattr(stock_runner, "load_origin_data", _load_origin_data)
    monkeypatch.setattr(stock_runner, "rescale_dataset", lambda a, b, c: (b, c))
    monkeypatch.setattr(stock_runner, "load_or_fit_source", _source)
    monkeypatch.setattr(stock_runner, "fit_target", lambda *a, **k: map_cell.model)

    out = tmp_path / "confirmation"
    stock_runner.run_cell(
        stock_cfg.CONFIGS["main"],
        "2020-03-01",
        "confirmation",
        ["AAA", "BBB"],
        seed=42,
        source_method="nuts",
        out_dir=out,
        horizon_days=14,
        save_uncertainty=True,
    )
    assert calls["source"] == 1  # the cached source ref is reused, never refit
    manifest = common.load_json(
        out / "manifest_main__2020-03-01__seed42__h14.json"
    )
    assert manifest["artifact_schema"] == "vangja-fixed-case-studies-1.1"
    assert manifest["uncertainty"]["source_method"] == "nuts"
    assert manifest["uncertainty"]["gaps"] == []
    assert set(manifest["uncertainty"]["files"]) == {
        "source_posterior",
        "transferred_prior",
        "predictive_draws",
        "per_horizon_errors",
    }
    assert common.verify_uncertainty_block(manifest["uncertainty"], out)


def test_smart_home_run_cell_emits_the_block(map_cell, monkeypatch, tmp_path):
    from fixed_case_studies.smart_home import config as home_cfg
    from fixed_case_studies.smart_home import runner as home_runner

    monkeypatch.setattr(
        home_runner,
        "train_test_for_split",
        lambda train_end: (map_cell.train, map_cell.test, map_cell.train),
    )
    monkeypatch.setattr(
        home_runner,
        "load_or_fit_temp_model",
        lambda *a, **k: SimpleNamespace(
            trace=map_cell.source,
            t_scale_params=map_cell.model.t_scale_params,
            fit_info={"method": "nuts"},
        ),
    )
    monkeypatch.setattr(home_runner, "fit_target", lambda *a, **k: map_cell.model)

    out = tmp_path / "main"
    home_runner.run_cell(
        home_cfg.CONFIGS["main"],
        {"label": "primary", "train_end": "2020-02-29", "horizon": 14},
        seed=42,
        out_dir=out,
        save_uncertainty=True,
    )
    manifest = common.load_json(out / "manifest_main__primary__seed42.json")
    block = manifest["uncertainty"]
    assert block["study"] == "smart_home"
    assert block["stage"] == "retrospective"
    assert block["posterior_predictive_label"] == "map_residual_heuristic"
    assert block["gaps"] == []
    assert common.verify_uncertainty_block(block, out)


def test_netcdf_engine_preflight():
    """The §11 writer's engine requirement is checkable before a long run."""
    assert common.require_netcdf_engine() in {"h5netcdf", "netCDF4"}


# ---------------------------------------------------------------------------
# T-023 / P0-17: truthful marginal (parametric mean/sd) transfer artifacts
# ---------------------------------------------------------------------------


def _marginal_source_idata(seed: int = 5, draws: int = 30):
    """A fabricated source posterior with a slope, changepoint deltas and
    Fourier coefficients (no sampling).  The slope and delta blocks exercise
    the left-sided end-of-history sum the parametric branch applies."""
    rng = np.random.default_rng(seed)
    posterior = xr.Dataset(
        {
            "lt_0 - slope": (
                ("chain", "draw"),
                rng.normal(0.02, 0.01, (2, draws)),
            ),
            "lt_0 - delta": (
                ("chain", "draw", "cp"),
                rng.normal(0.0, 0.004, (2, draws, 3)),
            ),
            "fs_0 - beta": (
                ("chain", "draw", "beta_dim"),
                rng.normal(0.1, 0.02, (2, draws, 4)),
            ),
            # Present but undeclared: must never be transferred or hashed.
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


def _marginal_target():
    """Trend + yearly seasonality both on the marginal transfer path.

    ``delta_side='left'`` and a parametric delta make the slope summary the
    end-of-history quantity the definition actually uses.
    """
    from vangja import FourierSeasonality, LinearTrend

    return LinearTrend(
        n_changepoints=3,
        slope_sd=5.0,
        intercept_sd=5.0,
        delta_side="left",
        pool_type="individual",
        delta_pool_type="complete",
        tune_method="parametric",
        delta_tune_method="parametric",
        loss_factor_for_tune=1.0,
        shrinkage_strength=100,
    ) ** (
        FourierSeasonality(
            period=365.25,
            series_order=2,
            beta_sd=5.0,
            pool_type="individual",
            tune_method="parametric",
            loss_factor_for_tune=0.0,
            shrinkage_strength=100,
        )
        + FourierSeasonality(
            period=7,
            series_order=3,
            beta_sd=5.0,
            pool_type="individual",
            tune_method=None,
        )
    )


@pytest.fixture(scope="module")
def marginal_cell():
    """One toy two-series MAP fit whose transfer is marginal only."""
    source = _marginal_source_idata()
    train, test = _toy_frames()
    model = _marginal_target()
    model.fit(
        train,
        scaler="maxabs",
        scale_mode="complete",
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


def test_marginal_summary_matches_the_parametric_helpers(marginal_cell):
    """The recorded marginal moments are the helpers' arrays, not a
    re-derivation: slope (left-sided end-of-history sum), Laplace delta and
    Fourier coefficients all compare element-wise."""
    model = marginal_cell.model
    source = marginal_cell.source
    info = model.transfer_marginal_info

    assert info is not None
    assert info["mode"] == "marginal"
    assert info["joint_covariance_used"] is False
    assert info["structural_gaps"] == ["joint_covariance_not_used"]
    assert info["declared"] == ["lt_0 - slope", "lt_0 - delta", "fs_0 - beta"]
    assert info["dropped"] == []
    assert info["n_draws"] == 60
    assert len(info["source_draws_sha256"]) == 64
    # A parametric-only fit records no joint mapping.
    assert model.transfer_prior_info is None

    trend = model.left
    slope_mean, slope_sd = trend._get_slope_params_from_idata(source)
    recorded_slope = info["variables"]["lt_0 - slope"]
    assert recorded_slope["shape"] == []
    assert np.array_equal(np.asarray(recorded_slope["mean"]), slope_mean)
    assert np.array_equal(np.asarray(recorded_slope["sd"]), slope_sd)
    assert "sum(delta)" in recorded_slope["transform"]
    # The left-sided sum is really applied: the transferred slope mean differs
    # from the raw slope posterior mean.
    raw_slope = source["posterior"]["lt_0 - slope"].to_numpy()
    assert not np.isclose(slope_mean, raw_slope.mean())

    delta_loc, delta_scale = trend._get_delta_params_from_idata(source)
    recorded_delta = info["variables"]["lt_0 - delta"]
    assert recorded_delta["prior_family"] == "laplace"
    assert recorded_delta["shape"] == [3]
    assert np.array_equal(np.asarray(recorded_delta["mean"]), delta_loc)
    assert np.array_equal(np.asarray(recorded_delta["sd"]), delta_scale)

    season = model.right.left
    beta_mean, beta_sd = season._get_beta_params_from_idata(source)
    recorded_beta = info["variables"]["fs_0 - beta"]
    assert recorded_beta["shape"] == [4]
    assert np.array_equal(np.asarray(recorded_beta["mean"]), beta_mean)
    assert np.array_equal(np.asarray(recorded_beta["sd"]), beta_sd)

    # The weekly component has tune_method=None and must not be declared.
    assert "fs_1 - beta" not in info["variables"]
    assert "unused - variable" not in info["declared"]

    blocks = []
    for var in info["declared"]:
        values = np.asarray(source["posterior"][var].values, dtype=float)
        blocks.append(values.reshape(values.shape[0] * values.shape[1], -1))
    expected = hashlib.sha256(
        np.ascontiguousarray(np.concatenate(blocks, axis=1), dtype=np.float64).tobytes()
    ).hexdigest()
    assert info["source_draws_sha256"] == expected

    # A fresh re-derivation through the same public method is identical.
    rederived = model.marginal_transfer_prior(source)
    assert rederived["source_draws_sha256"] == info["source_draws_sha256"]
    assert rederived["variables"] == info["variables"]
    assert common._marginal_summaries_match(info, rederived) == []


def test_prior_from_idata_fit_records_no_marginal_summary(map_cell):
    """The joint path is unchanged: no marginal summary is recorded and the
    fit-time transfer_prior_info still carries the MVN mapping."""
    assert map_cell.model.transfer_marginal_info is None
    assert map_cell.model.transfer_prior_info["mapping"] == {
        "ft_0 - intercept": "prior_ft_0 - intercept",
        "fs_0 - beta": "prior_fs_0 - beta",
    }


def test_no_source_fit_records_no_marginal_summary():
    """Without a source posterior no transfer happened, so nothing is
    recorded and a later writer sees a structural gap, not a prior."""
    train, _ = _toy_frames()
    model = _marginal_target()
    model.fit(
        train,
        scaler="maxabs",
        scale_mode="complete",
        sigma_pool_type="individual",
        method="map",
        random_seed=42,
        progressbar=False,
    )
    assert model.transfer_marginal_info is None
    assert model.transfer_prior_info is None


def test_marginal_bundle_is_truthful_and_reverifies(marginal_cell, tmp_path):
    """A parametric cell writes a marginal artifact: no joint covariance,
    no joint label, an explicit structural gap and a source-draw digest."""
    out = tmp_path / "marginal"
    block = _write_bundle(
        marginal_cell,
        out,
        config="seasonal_reg_on_marginal",
        origin="2023-01-01",
    )

    entry = block["files"]["transferred_prior"]
    assert entry["label"] == "parametric_mean_sd"
    assert entry["transfer_mode"] == "marginal"
    assert entry["joint_covariance_used"] is False
    assert entry["variables"] == ["lt_0 - slope", "lt_0 - delta", "fs_0 - beta"]
    assert entry["parameter_size"] == 8
    assert block["transfer_mode"] == "marginal"
    assert block["joint_covariance_used"] is False
    assert block["source_covariance_used"] is False
    assert any(
        gap.get("reason", "").startswith("joint_covariance_not_used")
        for gap in block["gaps"]
    )

    payload = common.load_json(out / entry["path"])
    assert payload["label"] == "parametric_mean_sd"
    assert payload["transfer_mode"] == "marginal"
    assert payload["joint_covariance_used"] is False
    assert payload["source_covariance_used"] is False
    assert payload["source_covariance_capable"] is True
    assert payload["structural_gaps"] == ["joint_covariance_not_used"]
    assert "joint" not in payload
    assert "covariance" not in payload
    assert payload["fit_marginal_info_matches"] is True
    assert payload["source_draws_sha256"] == marginal_cell.model.transfer_marginal_info[
        "source_draws_sha256"
    ]
    for name, spec in payload["variables"].items():
        assert set(spec) >= {"mean", "sd", "shape", "transform"}, name
        assert len(np.asarray(spec["mean"]).ravel()) == (
            int(np.prod(spec["shape"])) if spec["shape"] else 1
        ), name
    assert common.verify_uncertainty_block(block, out) is True


def test_joint_bundle_artifact_is_unchanged(map_cell, tmp_path):
    """The prior_from_idata artifact keeps its joint label, matrices and
    covariance-capable flags; the marginal keys are not attached to it."""
    out = tmp_path / "joint"
    block = _write_bundle(map_cell, out)
    entry = block["files"]["transferred_prior"]
    assert entry["label"] == "prior_from_idata_mvn"
    assert block["transfer_mode"] == "joint"
    assert block["joint_covariance_used"] is True
    assert block["source_covariance_used"] is True
    payload = common.load_json(out / entry["path"])
    assert payload["label"] == "prior_from_idata_mvn"
    assert payload["source_covariance_capable"] is True
    assert "joint_covariance_used" not in payload
    assert "variables" in payload
    assert "covariance" in payload["joint"]
    assert "correlation" in payload["joint"]
    assert common.verify_uncertainty_block(block, out) is True


def test_marginal_source_draw_mismatch_is_refused(marginal_cell, tmp_path):
    """Handing the writer a different source posterior with the same
    variable names must fail, not relabel the moments."""
    other = _marginal_source_idata(seed=99)
    with pytest.raises(common.UncertaintyArtifactError) as excinfo:
        _write_bundle(
            marginal_cell,
            tmp_path / "mismatch",
            config="seasonal_reg_on_marginal",
            source_idata=other,
        )
    assert "differs from what the fit recorded" in str(excinfo.value)
    assert not list((tmp_path / "mismatch").glob("transferred_prior_*.json"))


def test_no_transfer_cell_records_the_transfer_gap(tmp_path):
    """A no-transfer fit with a source posterior still records a structural
    transferred-prior gap and writes no prior file."""
    from vangja import FlatTrend

    train, test = _toy_frames()
    source = _marginal_source_idata()
    model = FlatTrend(pool_type="individual")
    model.fit(
        train,
        scaler="minmax",
        scale_mode="individual",
        sigma_pool_type="individual",
        method="map",
        random_seed=42,
        progressbar=False,
    )
    yhat = model.predict(horizon=14)
    cell = SimpleNamespace(
        model=model, source=source, train=train, test=test, yhat=yhat, horizon=14
    )
    out = tmp_path / "none"
    block = _write_bundle(cell, out, config="target_only")
    assert "transferred_prior" not in block["files"]
    assert block["transfer_mode"] == "none"
    assert block["joint_covariance_used"] is False
    assert block["source_covariance_used"] is False
    assert any(
        gap.get("component") == "transferred_prior"
        and "no prior_from_idata transfer variables" in gap.get("reason", "")
        for gap in block["gaps"]
    )
    assert not list(out.glob("transferred_prior_*.json"))


def test_mixed_transfer_modes_are_refused(tmp_path):
    """A fit that used a joint MVN for one component and marginal mean/sd for
    another cannot be labelled as either; the writer raises before writing."""
    from vangja import FlatTrend, FourierSeasonality

    train, test = _toy_frames()
    source = _source_idata()
    model = FlatTrend(
        tune_method="prior_from_idata", pool_type="individual"
    ) + FourierSeasonality(
        period=7,
        series_order=2,
        tune_method="parametric",
        pool_type="individual",
    )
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
    assert model.transfer_prior_info["mapping"] == {
        "ft_0 - intercept": "prior_ft_0 - intercept"
    }
    assert list(model.transfer_marginal_info["variables"]) == ["fs_0 - beta"]
    yhat = model.predict(horizon=14)
    cell = SimpleNamespace(
        model=model, source=source, train=train, test=test, yhat=yhat, horizon=14
    )
    out = tmp_path / "mixed"
    with pytest.raises(common.UncertaintyArtifactError) as excinfo:
        _write_bundle(cell, out)
    message = str(excinfo.value)
    assert "mixed transfer modes" in message
    assert "fs_0 - beta" in message and "ft_0 - intercept" in message
    # Raised before any §11 file was written: no half-labelled bundle.
    assert not [path for path in out.glob("*") if path.is_file()]


def test_verify_rejects_a_relabelled_marginal_artifact(marginal_cell, tmp_path):
    """The verifier re-reads a marginal artifact and rejects one that claims
    a joint covariance or flips the joint_covariance_used flag."""
    out = tmp_path / "tamper"
    block = _write_bundle(
        marginal_cell, out, config="seasonal_reg_on_marginal"
    )
    path = out / block["files"]["transferred_prior"]["path"]
    payload = common.load_json(path)
    payload["joint"] = {"size": 1, "covariance": [[1.0]], "correlation": [[1.0]]}
    common.save_json(path, payload)
    entry = block["files"]["transferred_prior"]
    entry["sha256"] = common.sha256_file(path)
    entry["bytes"] = int(path.stat().st_size)
    with pytest.raises(common.UncertaintyArtifactError) as excinfo:
        common.verify_uncertainty_block(block, out)
    assert "joint covariance/correlation block" in str(excinfo.value)

    payload.pop("joint")
    payload["joint_covariance_used"] = True
    common.save_json(path, payload)
    entry["sha256"] = common.sha256_file(path)
    entry["bytes"] = int(path.stat().st_size)
    with pytest.raises(common.UncertaintyArtifactError) as excinfo:
        common.verify_uncertainty_block(block, out)
    assert "claims a joint covariance" in str(excinfo.value)


def test_marginal_broadcast_flags_follow_the_pooling_axes():
    """Slope/beta geometry follows ``pool_type``; delta geometry follows
    ``delta_pool_type``.  The shipped summary must not use the wrong axis
    (critic R5): with partial pooling and a complete delta the delta prior is
    per-changepoint, not per-group."""
    from vangja import LinearTrend

    source = _marginal_source_idata()

    partial_complete = LinearTrend(
        n_changepoints=3,
        pool_type="partial",
        delta_pool_type="complete",
        tune_method="parametric",
        delta_tune_method="parametric",
    )
    idxs: dict[str, int] = {}
    partial_complete._assign_model_idx(idxs)
    params = partial_complete._get_marginal_prior_params(source)
    assert params["lt_0 - slope"]["broadcast_over_groups"] is True
    assert params["lt_0 - delta"]["broadcast_over_groups"] is False
    assert "target_prior_variable" not in params["lt_0 - slope"]

    partial_partial = LinearTrend(
        n_changepoints=3,
        pool_type="partial",
        delta_pool_type="partial",
        tune_method="parametric",
        delta_tune_method="parametric",
    )
    idxs = {}
    partial_partial._assign_model_idx(idxs)
    params = partial_partial._get_marginal_prior_params(source)
    assert params["lt_0 - delta"]["broadcast_over_groups"] is True
    assert len(np.asarray(params["lt_0 - delta"]["mean"])) == 3
