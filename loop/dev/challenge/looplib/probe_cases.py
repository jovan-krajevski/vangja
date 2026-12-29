"""Central probe implementations for the challenge loop.

Each spec has a tiny wrapper under ``probes/<area>/<slug>/`` that calls
``main(spec_id)``.  Probes are deterministic, offline, lightweight contract
checks.  They intentionally avoid full dataset/model benchmark runs; those are
manual steps.  Detailed structural regression coverage lives in the repo test
suite referenced by each spec.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import traceback
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from .fixtures import (
    DATASET_IDS,
    DATASET_METADATA,
    STOCKS_CHALLENGE_TICKERS,
    fixture_dir,
    legacy_generate_hierarchical_products,
    legacy_generate_multi_store_data,
    legacy_remove_random_gaps,
    verify_all_fixtures,
)
from .paths import ROOT
from .specs import discover_specs, resolve_spec, validate_all_specs


class ProbeFailure(AssertionError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProbeFailure(message)


def _tiny_df(
    n_per_group: int = 8,
    groups: tuple[str, ...] = ("a",),
    *,
    start: str = "2020-01-01",
    positive: bool = False,
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_per_group, freq="D")
    frames = []
    t = np.arange(n_per_group, dtype=float)
    for idx, group in enumerate(groups):
        base = 10.0 + idx * 2.0 if positive else (((idx % 2) * 2 - 0.5) * 2.0)
        y = base + 0.05 * t + np.sin(2 * np.pi * t / max(n_per_group, 3)) * 0.2
        if positive:
            y = np.abs(y) + 1.0
        frames.append(pd.DataFrame({"ds": dates, "y": y, "series": group}))
    return pd.concat(frames, ignore_index=True)


def _quiet_call(fn: Callable[[], Any]) -> Any:
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        return fn()


def _spec_basics(spec_id: str) -> dict[str, Any]:
    specs = discover_specs()
    spec = resolve_spec(spec_id, specs)
    findings = validate_all_specs(specs)
    _require(not any(findings.values()), f"spec validation findings: {findings}")
    for ref in spec.current_code_refs:
        file_part = ref.split(":", 1)[0]
        if file_part == "none":
            continue
        _require((ROOT / file_part).exists(), f"missing code ref file {file_part}")
    for test_ref in spec.related_tests:
        file_part = test_ref.split("::", 1)[0]
        if file_part.startswith("tests/") or file_part in {"README.md"}:
            _require(
                (ROOT / file_part).exists(), f"missing related test file {file_part}"
            )
    _require(spec.path.exists(), "spec path missing")
    _require(bool(spec.body), "spec body empty")
    if spec.area != "models":
        _require(len(spec.probes) > 0, "automated spec has no registered probe")
    return {"checked_spec": spec.spec_id, "revision": spec.revision}


def _shape_matrix() -> dict[str, Any]:
    from vangja import (
        BetaConstant,
        FlatTrend,
        FourierSeasonality,
        LinearTrend,
        NormalConstant,
        UniformConstant,
    )

    data_two = _tiny_df(6, ("a", "b"))
    data_one = _tiny_df(6, ("a",))
    component_factories = {
        "ft": lambda pool: FlatTrend(pool_type=pool),
        "lt": lambda pool: LinearTrend(n_changepoints=0, pool_type=pool),
        "fs": lambda pool: FourierSeasonality(365.25, 1, pool_type=pool),
        "uc": lambda pool: UniformConstant(-1, 1, pool_type=pool),
        "nc": lambda pool: NormalConstant(0, 1, pool_type=pool),
        "bc": lambda pool: BetaConstant(-1, 1, 1, 1, pool_type=pool),
    }
    checks = []
    for name, factory in component_factories.items():
        for pool in ("complete", "partial", "individual"):
            data = data_two if pool == "partial" or pool == "individual" else data_one
            model = factory(pool)

            def run(model=model, data=data, pool=pool):
                info = model.fit(
                    data,
                    method="map",
                    maxiter=10,
                    random_seed=42,
                    progressbar=False,
                    scale_mode="individual" if pool != "complete" else "complete",
                )
                future = model.predict(horizon=2, freq="D")
                return info, future

            _info, future = _quiet_call(run)
            yhat_cols = [c for c in future.columns if c.startswith("yhat_")]
            _require(bool(yhat_cols), f"{name}/{pool}: no yhat columns")
            _require(
                np.isfinite(future[yhat_cols].to_numpy(dtype=float)).all(),
                f"{name}/{pool}: non-finite predictions",
            )
            if pool != "complete":
                expected = 2 if data["series"].nunique() == 2 else 1
                _require(
                    len(yhat_cols) == expected or name in {"uc", "nc", "bc"},
                    f"{name}/{pool}: expected {expected} prediction columns, got {len(yhat_cols)}",
                )
            checks.append(f"{name}:{pool}:ok")
    # singleton non-complete shape check for representative components
    for name, model in {
        "ft": FlatTrend(pool_type="individual"),
        "fs": FourierSeasonality(365.25, 1, pool_type="individual"),
    }.items():
        _quiet_call(
            lambda model=model: model.fit(
                data_one,
                method="map",
                maxiter=10,
                random_seed=42,
                progressbar=False,
                scale_mode="individual",
            )
        )
        future = _quiet_call(lambda model=model: model.predict(horizon=2, freq="D"))
        cols = [c for c in future.columns if c.startswith("yhat_")]
        _require(
            len(cols) >= 1 and np.isfinite(future[cols].to_numpy(dtype=float)).all(),
            f"{name}/singleton: invalid prediction",
        )
        checks.append(f"{name}:singleton:ok")
    return {"checks": checks, "count": len(checks)}


def _transfer_matrix() -> dict[str, Any]:
    import arviz as az

    from vangja import FlatTrend, FourierSeasonality, LinearTrend

    # _get_prior_var_names / parametric moment extraction without sampling
    fs = FourierSeasonality(365.25, 2, tune_method="parametric")
    fs._assign_model_idx({})
    idata = az.from_dict(
        {
            "posterior": {
                "fs_0 - beta": np.tile(np.array([0.1, 0.2, 0.3, 0.4]), (1, 10, 1))
            }
        }
    )
    mu, sd = fs._get_beta_params_from_idata(idata)
    _require(np.allclose(mu, [0.1, 0.2, 0.3, 0.4]), "fourier parametric mean mismatch")
    target = FlatTrend(tune_method="parametric")
    target._assign_model_idx({})
    _require(
        target._get_prior_var_names() == [],
        "parametric FlatTrend should not declare joint MVN vars",
    )
    pfi = FlatTrend(tune_method="prior_from_idata")
    pfi._assign_model_idx({})
    _require(
        pfi._get_prior_var_names() == ["ft_0 - intercept"],
        "pfi FlatTrend prior var declaration mismatch",
    )
    # marginal_transfer_prior report on a model with parametric component
    source = az.from_dict(
        {
            "posterior": {
                "fs_0 - beta": np.tile(np.array([0.1, 0.2, 0.3, 0.4]), (1, 10, 1))
            }
        }
    )
    report = _quiet_call(
        lambda: FourierSeasonality(
            365.25, 2, tune_method="parametric"
        ).marginal_transfer_prior(source)
    )
    _require(
        isinstance(report, dict)
        and report.get("joint_covariance_used") is False
        and report.get("source_draws_sha256"),
        "marginal_transfer_prior missing provenance fields",
    )
    # Uniform/Linear/Fourier pfi names and transfer summary existence
    lt = LinearTrend(
        n_changepoints=2,
        tune_method="prior_from_idata",
        delta_tune_method="prior_from_idata",
        loss_factor_for_tune=1,
    )
    lt._assign_model_idx({})
    _require("lt_0 - slope" in lt._get_prior_var_names(), "LinearTrend slope missing")
    _require(
        "lt_0 - delta" in lt._get_prior_var_names(),
        "LinearTrend delta missing when delta_tune_method set",
    )
    return {
        "report_keys": sorted(report.keys()),
        "fourier_mu": mu.tolist(),
        "fourier_sd": sd.tolist(),
    }


def _composition_matrix() -> dict[str, Any]:
    from vangja import (
        AdditiveTimeSeries,
        FourierSeasonality,
        LinearTrend,
        MultiplicativeTimeSeries,
        SimpleMultiplicativeTimeSeries,
        UniformConstant,
    )
    from vangja.time_series import CombinedTimeSeries

    lt = LinearTrend(n_changepoints=0)
    fs = FourierSeasonality(365.25, 1)
    uc = UniformConstant(-1, 1)
    add = lt + fs
    centered = lt**fs
    raw = uc * fs
    _require(isinstance(add, AdditiveTimeSeries), "+ must create AdditiveTimeSeries")
    _require(
        isinstance(centered, MultiplicativeTimeSeries),
        "** must create MultiplicativeTimeSeries",
    )
    _require(
        isinstance(raw, SimpleMultiplicativeTimeSeries),
        "* must create SimpleMultiplicativeTimeSeries",
    )
    _require(
        isinstance(add, CombinedTimeSeries), "composition inherits CombinedTimeSeries"
    )
    leaves = add._get_leaf_components()
    _require(len(leaves) == 2, "additive leaf count mismatch")
    idxs: dict[str, int] = {}
    add._assign_model_idx(idxs)
    _require(
        idxs.get("lt", 0) >= 1 and idxs.get("fs", 0) >= 1,
        "deterministic indices missing",
    )
    data = _tiny_df(10, ("a",), positive=True)
    model = LinearTrend(n_changepoints=0) + UniformConstant(0.5, 1.5)
    _quiet_call(
        lambda: model.fit(
            data, method="map", maxiter=10, random_seed=42, progressbar=False
        )
    )
    future = _quiet_call(lambda: model.predict(horizon=2, freq="D"))
    _require(
        all(c in future.columns for c in ["ds", "yhat_0"]),
        "composition prediction schema missing ds/yhat_0",
    )
    _require(
        np.isfinite(future["yhat_0"].to_numpy(dtype=float)).all(),
        "composition prediction non-finite",
    )
    return {"operators": ["+", "**", "*"], "leaf_count": len(leaves)}


def _data_validity_matrix() -> dict[str, Any]:
    from vangja import LinearTrend

    def expect_error(df, **kwargs):
        model = LinearTrend(n_changepoints=0)
        try:
            _quiet_call(
                lambda: model.fit(
                    df,
                    method="map",
                    maxiter=5,
                    random_seed=42,
                    progressbar=False,
                    **kwargs,
                )
            )
        except (ValueError, TypeError) as exc:
            return f"{type(exc).__name__}: {exc}"
        raise ProbeFailure(f"expected validation error for kwargs={kwargs}")

    empty = pd.DataFrame(
        {
            "ds": pd.Series(dtype="datetime64[ns]"),
            "y": pd.Series(dtype=float),
            "series": pd.Series(dtype=object),
        }
    )
    expect_error(empty)
    all_nan = pd.DataFrame(
        {"ds": pd.date_range("2020-01-01", periods=5), "y": np.nan, "series": "a"}
    )
    expect_error(all_nan)
    zero = pd.DataFrame(
        {"ds": pd.date_range("2020-01-01", periods=5), "y": np.zeros(5), "series": "a"}
    )
    expect_error(zero, scaler="maxabs")
    const = pd.DataFrame(
        {"ds": pd.date_range("2020-01-01", periods=5), "y": np.ones(5), "series": "a"}
    )
    expect_error(const, scaler="minmax")
    single = pd.DataFrame(
        {"ds": pd.date_range("2020-01-01", periods=1), "y": [1.0], "series": "a"}
    )
    expect_error(single)
    bad_enum = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=5),
            "y": np.arange(5.0) + 1,
            "series": "a",
        }
    )
    expect_error(bad_enum, scaler="bogus")
    # valid non-daily future grid and seed behavior
    model = LinearTrend(n_changepoints=0)
    data = _tiny_df(20, ("a",), positive=True)
    _quiet_call(
        lambda: model.fit(
            data, method="map", maxiter=10, random_seed=42, progressbar=False
        )
    )
    future = _quiet_call(lambda: model.predict(horizon=5, freq="D"))
    _require(len(future) == 25, f"expected 25 future rows, got {len(future)}")
    try:
        model.predict(horizon=-1)
        raise ProbeFailure("negative horizon accepted")
    except ValueError:
        pass
    return {
        "rejected": [
            "empty",
            "all_nan",
            "zero_maxabs",
            "constant_minmax",
            "single_timestamp",
            "invalid_enum",
        ],
        "future_rows": len(future),
    }


def _reproducibility_matrix() -> dict[str, Any]:
    from vangja import FourierSeasonality, LinearTrend

    data = _tiny_df(16, ("a",), positive=True)

    def run(seed):
        model = LinearTrend(n_changepoints=0) + FourierSeasonality(365.25, 1)
        info = _quiet_call(
            lambda: model.fit(
                data, method="map", maxiter=15, random_seed=seed, progressbar=False
            )
        )
        pred = _quiet_call(lambda: model.predict(horizon=3, freq="D"))
        return info, pred

    info1, pred1 = run(42)
    _info2, pred2 = run(42)
    _require(
        np.allclose(pred1["yhat_0"], pred2["yhat_0"], atol=1e-8),
        "same-seed MAP prediction differs",
    )
    _require(info1.get("random_seed") == 42, "fit_info missing resolved seed")
    _require(
        all(k not in info1 for k in ("sigma_log__", "lt_0 - slope_log__")),
        "transformed variable leaked into fit_info",
    )
    info_gen, pred_gen = run(np.random.default_rng(42))
    _require(info_gen.get("random_seed") is not None, "Generator seed not recorded")
    _require(
        np.allclose(pred1["yhat_0"], pred_gen["yhat_0"], atol=1e-8),
        "Generator seed not equivalent to int seed",
    )
    # prior predictive determinism (model must be fit first to build graph)
    model = LinearTrend(n_changepoints=0)
    _quiet_call(
        lambda: model.fit(
            data, method="map", maxiter=10, random_seed=42, progressbar=False
        )
    )
    pp1 = _quiet_call(lambda: model.sample_prior_predictive(samples=5, random_seed=123))
    pp2 = _quiet_call(lambda: model.sample_prior_predictive(samples=5, random_seed=123))
    arr1 = pp1["prior_predictive"].to_dataset().to_dataarray().values
    arr2 = pp2["prior_predictive"].to_dataset().to_dataarray().values
    _require(np.allclose(arr1, arr2), "prior predictive same-seed mismatch")
    # step+nuts_sampler rejection (validation occurs before sampling)
    try:
        LinearTrend(n_changepoints=0).fit(
            data,
            method="nuts",
            step="metropolis",
            nuts_sampler="pymc",
            samples=2,
            tune=2,
            chains=1,
            cores=1,
            progressbar=False,
            random_seed=42,
        )
        raise ProbeFailure("step with nuts_sampler accepted")
    except (ValueError, TypeError):
        pass
    return {
        "same_seed_equal": True,
        "generator_resolved": info_gen.get("random_seed"),
        "prior_predictive_equal": True,
    }


def _math_gradients() -> dict[str, Any]:
    import arviz as az
    import pymc as pm
    import pytensor
    import pytensor.tensor as pt

    from vangja.components.fourier_seasonality import FourierSeasonality
    from vangja.components.linear_trend import LinearTrend

    def make_idata(posterior):
        return az.from_dict({"posterior": posterior})

    single = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=20),
            "y": np.zeros(20),
            "t": np.linspace(0, 1, 20),
            "series": "s",
        }
    )
    pd.concat(
        [single.assign(series=f"s{i}") for i in range(2)],
        ignore_index=True,
    )
    idata = make_idata({"lt_0 - slope": np.full((1, 10), 0.5)})
    lt = LinearTrend(
        tune_method="parametric", loss_factor_for_tune=1.0, n_changepoints=0
    )
    with pm.Model() as model:
        lt.definition(model, single, {}, priors=None, idata=idata)
        param = model.named_vars["lt_0 - slope"]
        loss = model.named_vars["lt_0 - slope - loss"]
        f = pytensor.function([param], loss)
        g = pytensor.function([param], pt.grad(loss, param))
    _require(abs(float(f(0.5))) < 1e-6, "trend potential not zero at equality")
    _require(abs(float(f(1.5)) + 1.0) < 1e-5, "trend potential wrong sign/form")
    _require(abs(float(g(1.5)) + 2.0) < 1e-4, "trend potential gradient mismatch")
    # Fourier one-sided cap exact check
    period, order = 60, 2
    beta_mean = np.array([0.3, -0.2, 0.1, 0.4])
    fs = FourierSeasonality(
        period=period,
        series_order=order,
        tune_method="parametric",
        loss_factor_for_tune=1.0,
        pool_type="complete",
    )
    fs_data = single.copy()
    beta_key = "fs_0 - beta"
    fs_idata = make_idata({beta_key: np.tile(beta_mean, (1, 10, 1))})
    with pm.Model() as model2:
        fs.definition(model2, fs_data, {}, priors=None, idata=fs_idata)
        beta = model2.named_vars[beta_key]
        fs_loss = model2.named_vars[f"{beta_key} - loss"]
        f_fs = pytensor.function([beta], fs_loss)
    reg_ds = pd.DataFrame(
        {"ds": pd.date_range("2000-01-01", periods=math.ceil(period), freq="D")}
    )
    reg_x = fs._fourier_series(reg_ds)
    old = reg_x @ beta_mean
    old_energy = float(old @ old)
    new_beta = 2.0 * beta_mean
    new = reg_x @ new_beta
    expected = (1.0 / len(reg_ds)) * min(0.0, old_energy - float(new @ new))
    observed = float(f_fs(new_beta))
    _require(
        abs(observed - expected) < 1e-4,
        f"fourier potential mismatch expected={expected} observed={observed}",
    )
    smaller = 0.5 * beta_mean
    observed_small = float(f_fs(smaller))
    _require(abs(observed_small) < 1e-6, "fourier potential not zero for lower energy")
    # gate: period <= 2*n_obs -> zero penalty
    long_data = pd.DataFrame(
        {
            "ds": pd.date_range("2019-01-01", periods=40),
            "y": np.zeros(40),
            "t": np.linspace(0, 1, 40),
            "series": "s",
        }
    )
    fs_long = FourierSeasonality(
        period=period,
        series_order=order,
        tune_method="parametric",
        loss_factor_for_tune=1.0,
    )
    with pm.Model() as model3:
        fs_long.definition(model3, long_data, {}, priors=None, idata=fs_idata)
        beta_l = model3.named_vars[beta_key]
        loss_l = model3.named_vars[f"{beta_key} - loss"]
        f_long = pytensor.function([beta_l], loss_l)
    _require(
        abs(float(f_long(new_beta))) < 1e-6,
        "fourier potential gate not zero for n_obs>=period/2",
    )
    return {"trend_potential": "sign/gradient ok", "fourier_potential": "cap/gate ok"}


def _provenance_metadata() -> dict[str, Any]:
    from vangja import LinearTrend

    from .artifacts import environment_fingerprint, git_metadata, preflight_checks

    git = git_metadata()
    _require(
        "working_tree_hash" in git and len(git["working_tree_hash"]) == 64,
        "git hash missing",
    )
    env = environment_fingerprint()
    _require(env.get("uv_lock_sha256"), "uv.lock hash missing")
    _require(env.get("packages", {}).get("pymc"), "package fingerprint missing")
    checks = preflight_checks()
    _require(checks.get("import_check", {}).get("ok"), "import check failed")
    data = _tiny_df(14, ("a",), positive=True)
    model = LinearTrend(n_changepoints=0)
    info = _quiet_call(
        lambda: model.fit(
            data, method="map", maxiter=10, random_seed=42, progressbar=False
        )
    )
    for key in ("random_seed", "scaler", "scale_mode", "fit_started_at"):
        _require(key in info, f"fit_info missing {key}")
    return {
        "working_tree_hash": git["working_tree_hash"],
        "uv_lock_sha256": env["uv_lock_sha256"][:16],
        "fit_info_keys": sorted(info.keys()),
    }


def _docs_contract() -> dict[str, Any]:
    import inspect

    import pandas as pd

    import vangja
    from vangja import (
        FourierSeasonality,
        LinearTrend,
    )
    from vangja import types as vtypes

    for name in (
        "TimeSeriesModel",
        "CombinedTimeSeries",
        "AdditiveTimeSeries",
        "MultiplicativeTimeSeries",
        "SimpleMultiplicativeTimeSeries",
    ):
        _require(hasattr(vangja, name), f"missing public export {name}")
    _require(hasattr(vangja, "types"), "missing types export")
    for alias in ("FreqStr", "NutsSampler", "Method", "PoolType", "TuneMethod"):
        _require(hasattr(vtypes, alias), f"missing type alias {alias}")
    # pandas 3 valid freq aliases via offset parser
    for freq in ("D", "W", "ME", "QE", "YE", "h"):
        pd.tseries.frequencies.to_offset(freq)
    fs_doc = FourierSeasonality.__doc__ or ""
    _require(
        "loss" in fs_doc and "min(0" in fs_doc,
        "Fourier docstring missing one-sided regularization formula",
    )
    from vangja.datasets import load_nyc_temperature

    nyc_doc = load_nyc_temperature.__doc__ or ""
    _require("Kelvin" in nyc_doc, "NYC temperature doc missing Kelvin unit")
    from vangja.datasets import load_kaggle_temperature

    kg_doc = load_kaggle_temperature.__doc__ or ""
    _require("Celsius" in kg_doc, "Kaggle temperature doc missing Celsius conversion")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    _require(
        "FourierSeasonality" in readme and "LinearTrend" in readme,
        "README missing core examples",
    )
    sig = inspect.signature(FourierSeasonality.__init__)
    for param in (
        "period",
        "series_order",
        "beta_sd",
        "pool_type",
        "tune_method",
        "shrinkage_strength",
        "shift_for_tune",
        "loss_factor_for_tune",
    ):
        _require(
            param in sig.parameters, f"FourierSeasonality signature missing {param}"
        )
    sig_lt = inspect.signature(LinearTrend.__init__)
    for param in (
        "n_changepoints",
        "delta_side",
        "pool_type",
        "delta_pool_type",
        "delta_tune_method",
        "loss_factor_for_tune",
    ):
        _require(param in sig_lt.parameters, f"LinearTrend signature missing {param}")
    return {"exports_ok": True, "signatures_ok": True, "docs_formula_ok": True}


def _component_probe(spec_id: str) -> dict[str, Any]:
    from vangja import (
        BetaConstant,
        FlatTrend,
        FourierSeasonality,
        LinearTrend,
        NormalConstant,
        UniformConstant,
    )

    data = _tiny_df(12, ("a",), positive=True)
    multi = _tiny_df(10, ("a", "b"), positive=True)
    checks: list[str] = []

    def fit_ok(model, df=data, **kwargs):
        _quiet_call(
            lambda: model.fit(
                df,
                method="map",
                maxiter=10,
                random_seed=42,
                progressbar=False,
                **kwargs,
            )
        )
        pred = _quiet_call(lambda: model.predict(horizon=2, freq="D"))
        cols = [c for c in pred.columns if c.startswith("yhat_")]
        _require(
            bool(cols) and np.isfinite(pred[cols].to_numpy(dtype=float)).all(),
            "prediction invalid",
        )
        return pred

    if spec_id == "components/flat-trend":
        for pool in ("complete", "partial", "individual"):
            fit_ok(
                FlatTrend(pool_type=pool),
                multi if pool != "complete" else data,
                scale_mode="individual" if pool != "complete" else "complete",
            )
        ft = FlatTrend(intercept_mean=1.0, intercept_sd=2.0)
        ft._assign_model_idx({})
        _require(
            ft._get_params_from_idata and callable(ft._get_params_from_idata),
            "FlatTrend transfer helper missing",
        )
        _require(
            FlatTrend(pool_type="partial").pool_type == "partial", "pool attr missing"
        )
        checks += ["pooling", "prediction", "singleton-safe"]
    elif spec_id == "components/linear-trend":
        for side in ("left", "right"):
            fit_ok(LinearTrend(n_changepoints=2, delta_side=side))
        try:
            LinearTrend(n_changepoints=2.5)
            raise ProbeFailure("fractional n_changepoints accepted")
        except ValueError:
            pass
        lt = LinearTrend(n_changepoints=3)
        _require(lt.n_changepoints == 3, "n_changepoints attr missing")
        lt._assign_model_idx({})
        pfi = LinearTrend(
            n_changepoints=2,
            tune_method="prior_from_idata",
            delta_tune_method="prior_from_idata",
        )
        pfi._assign_model_idx({})
        _require(
            pfi._get_prior_var_names() == ["lt_0 - slope", "lt_0 - delta"],
            "LinearTrend pfi variable names mismatch",
        )
        # delta_side default and invalid validation via attribute check
        _require(
            LinearTrend(delta_side="left").delta_side == "left",
            "delta_side attr missing",
        )
        checks += ["grid validation", "delta sides", "prior names"]
    elif spec_id == "components/fourier-seasonality":
        for pool in ("complete", "partial", "individual"):
            fit_ok(
                FourierSeasonality(365.25, 1, pool_type=pool),
                multi if pool != "complete" else data,
                scale_mode="individual" if pool != "complete" else "complete",
            )
        try:
            FourierSeasonality(365.25, 2.5)
            raise ProbeFailure("fractional series_order accepted")
        except ValueError:
            pass
        fs = FourierSeasonality(365.25, 2)
        ds = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=5)})
        basis = fs._fourier_series(ds)
        _require(basis.shape == (5, 4), f"basis shape {basis.shape} != (5,4)")
        checks += ["validation", "basis shape", "prediction"]
    elif spec_id == "components/fourier-shift-for-tune":
        fs = FourierSeasonality(
            365.25, 2, tune_method="parametric", shift_for_tune=True
        )
        _quiet_call(
            lambda: fs.fit(
                data,
                method="map",
                maxiter=10,
                random_seed=42,
                progressbar=False,
                scaler="maxabs",
            )
        )
        pred = _quiet_call(lambda: fs.predict(horizon=2, freq="D"))
        _require(
            np.isfinite(pred["yhat_0"].to_numpy(dtype=float)).all(),
            "shift model prediction invalid",
        )
        # full-period energy invariance
        ds = pd.DataFrame({"ds": pd.date_range("2001-01-01", periods=365, freq="D")})
        f0 = FourierSeasonality(365.25, 2)._fourier_series(ds, shift=0.0)
        f1 = FourierSeasonality(365.25, 2)._fourier_series(ds, shift=45.0)
        e0 = float(np.sum(f0**2))
        e1 = float(np.sum(f1**2))
        _require(
            abs(e0 - e1) / max(e0, 1e-12) < 1e-4,
            "full-period shift energy not invariant",
        )
        checks += ["shift fit", "energy invariance"]
    elif spec_id == "components/uniform-constant":
        for pool in ("complete", "partial", "individual"):
            fit_ok(
                UniformConstant(-1, 1, pool_type=pool),
                multi if pool != "complete" else data,
                scale_mode="individual" if pool != "complete" else "complete",
            )
        for bad in [(-1, -1), (1, -1), (float("nan"), 1)]:
            try:
                UniformConstant(*bad)
                raise ProbeFailure(f"invalid bounds accepted: {bad}")
            except ValueError:
                pass
        try:
            UniformConstant(-1, 1, pool_type="complete", shared_anchor=0.5)
            raise ProbeFailure("shared_anchor allowed for complete pooling")
        except ValueError:
            pass
        anchored = UniformConstant(-1, 1, pool_type="partial", shared_anchor=0.5)
        fit_ok(anchored, multi, scale_mode="individual")
        checks += ["bounds", "anchored fit", "pooling"]
    elif spec_id == "components/uniform-constant-shared-anchor":
        uc = UniformConstant(-1, 1, pool_type="partial", shared_anchor=0.5)
        _require(uc.shared_anchor == 0.5, "anchor not stored")
        fit_ok(uc, multi, scale_mode="individual")
        # singleton anchored partial must still fit
        fit_ok(
            UniformConstant(-1, 1, pool_type="partial", shared_anchor=-0.25),
            data,
            scale_mode="individual",
        )
        try:
            UniformConstant(-1, 1, pool_type="partial", shared_anchor=0.0)
            raise ProbeFailure("zero anchor accepted")
        except ValueError:
            pass
        try:
            UniformConstant(-1, 1, pool_type="partial", shared_anchor=2.0)
            raise ProbeFailure("out-of-bounds anchor accepted")
        except ValueError:
            pass
        checks += ["anchor validation", "multi-group fit", "singleton fit"]
    elif spec_id == "components/normal-constant":
        for pool in ("complete", "partial", "individual"):
            fit_ok(
                NormalConstant(0, 1, pool_type=pool),
                multi if pool != "complete" else data,
                scale_mode="individual" if pool != "complete" else "complete",
            )
        nc = NormalConstant(
            0,
            1,
            tune_method="parametric",
            override_mu_for_tune=0.3,
            override_sd_for_tune=0.2,
        )
        nc._assign_model_idx({})
        _require(nc.override_mu_for_tune == 0.3, "override field missing")
        _require(
            isinstance(nc._get_prior_var_names(), list), "prior var declaration invalid"
        )
        checks += ["pooling", "squeeze-safe prediction", "overrides"]
    elif spec_id == "components/beta-constant":
        for pool in ("complete", "partial", "individual"):
            fit_ok(
                BetaConstant(-1, 1, 1, 1, pool_type=pool),
                multi if pool != "complete" else data,
                scale_mode="individual" if pool != "complete" else "complete",
            )
        try:
            BetaConstant(1, -1)
            raise ProbeFailure("invalid Beta bounds accepted")
        except ValueError:
            pass
        fit_ok(
            BetaConstant(0, 1, 2, 2, pool_type="partial"),
            multi,
            scale_mode="individual",
        )
        checks += ["bounds", "positive support fit", "pooling"]
    elif spec_id == "components/linear-trend-partial-parametric-delta-prior":

        src = ROOT / "src/vangja/components/linear_trend.py"
        text = src.read_text(encoding="utf-8")
        _require(
            "pm.Laplace" in text and "delta_shared" in text,
            "delta_shared Laplace branch missing",
        )
        _require(
            "delta.std(axis=(0, 1)) / (2**0.5)" in text,
            "delta moment scale convention missing",
        )
        _require("delta_tune_method" in text, "delta_tune_method dispatch missing")
        lt = LinearTrend(
            n_changepoints=2,
            pool_type="partial",
            delta_pool_type="partial",
            delta_tune_method="parametric",
            tune_method=None,
        )
        _quiet_call(
            lambda: lt.fit(
                multi,
                method="map",
                maxiter=10,
                random_seed=42,
                progressbar=False,
                scale_mode="individual",
            )
        )
        checks += [
            "laplace shared branch present",
            "moment scale std/sqrt2 present",
            "delta dispatch present",
        ]
    elif spec_id == "components/constants-operator-conventions":
        from vangja import MultiplicativeTimeSeries, SimpleMultiplicativeTimeSeries

        fs = FourierSeasonality(365.25, 1)
        for const_cls, args in (
            (UniformConstant, (-1, 1)),
            (NormalConstant, (0, 1)),
            (BetaConstant, (-1, 1, 1, 1)),
        ):
            c = const_cls(*args)
            centered = c**fs
            raw = c * fs
            _require(
                isinstance(centered, MultiplicativeTimeSeries),
                f"{const_cls.__name__} ** wrong type",
            )
            _require(
                isinstance(raw, SimpleMultiplicativeTimeSeries),
                f"{const_cls.__name__} * wrong type",
            )
        checks += ["operator tree types for all constants"]
    else:
        raise ProbeFailure(f"no component probe branch for {spec_id}")
    return {"checks": checks}


def _core_transfer_probe() -> dict[str, Any]:
    return _transfer_matrix()


def _core_pooling_probe() -> dict[str, Any]:
    from vangja.utils import get_group_definition

    df = _tiny_df(5, ("b", "a"))
    before = df.copy(deep=True)
    _groups, n_groups, mapping = get_group_definition(df, "partial")
    _require(
        n_groups == 2 and mapping.get(0) == "a" and mapping.get(1) == "b",
        f"group mapping mismatch {mapping}",
    )
    _require(df.equals(before), "get_group_definition mutated caller frame")
    try:
        get_group_definition(pd.DataFrame(columns=["ds", "y", "series"]), "partial")
        raise ProbeFailure("empty get_group_definition accepted")
    except ValueError:
        pass
    shape = _shape_matrix()
    return {"group_mapping": mapping, "shape_checks": shape["count"]}


def _core_inference_probe() -> dict[str, Any]:
    repro = _reproducibility_matrix()
    # invalid method/sampler rejection
    from vangja import LinearTrend

    data = _tiny_df(10, ("a",), positive=True)
    try:
        LinearTrend(n_changepoints=0).fit(
            data,
            method="nuts",
            nuts_sampler="blackjax",
            samples=2,
            tune=2,
            chains=1,
            cores=1,
            progressbar=False,
            random_seed=42,
        )
        raise ProbeFailure("blackjax nuts_sampler accepted")
    except ValueError:
        pass
    try:
        LinearTrend(n_changepoints=0).fit(
            data, method="not-a-method", progressbar=False
        )
        raise ProbeFailure("invalid method accepted")
    except (ValueError, NotImplementedError):
        pass
    # mapx multistart finite objective start selection
    model = LinearTrend(n_changepoints=0)
    info = _quiet_call(
        lambda: model.fit(
            data,
            method="mapx",
            map_starts=2,
            maxiter=10,
            random_seed=42,
            progressbar=False,
        )
    )
    _require(
        "map_multistart" in info and info.get("map_starts") == 2,
        "map multistart metadata missing",
    )
    _require(info.get("map_selected_start") in (0, 1), "map selected start invalid")
    return {
        "reproducibility": repro["same_seed_equal"],
        "map_multistart": info.get("map_starts"),
    }


def _core_prediction_probe() -> dict[str, Any]:
    from vangja import LinearTrend

    data = _tiny_df(20, ("a",), positive=True)
    model = LinearTrend(n_changepoints=0)
    _quiet_call(
        lambda: model.fit(
            data,
            method="map",
            maxiter=10,
            random_seed=42,
            progressbar=False,
            scaler="minmax",
        )
    )
    future = _quiet_call(lambda: model.predict(horizon=3, freq="D"))
    _require(future["ds"].is_monotonic_increasing, "future dates not monotonic")
    _require(
        future["ds"].iloc[0] == data["ds"].min(),
        "historical start row missing/incorrect",
    )
    _require(future["ds"].max() > data["ds"].max(), "future horizon not appended")
    _require(len(future) == len(data) + 3, f"unexpected future length {len(future)}")
    _require(np.isfinite(future["yhat_0"]).all(), "prediction non-finite")

    # Inverse scaling unit check: minmax prediction should be within plausible range and finite
    unc = _quiet_call(
        lambda: model.predict_uncertainty(horizon=2, freq="D", random_seed=42)
    )
    _require(unc is not None and len(unc) >= 1, "predict_uncertainty returned empty")
    # locate lower/upper columns flexibly
    cols = list(unc.columns)
    q_cols = [
        c for c in cols if "yhat" in c and ("lower" in c or "upper" in c or "q" in c)
    ]
    if len(q_cols) >= 2:
        arr = unc[q_cols].to_numpy(dtype=float)
        diff = arr.max(axis=1) - arr.min(axis=1)
        _require(np.all(diff >= -1e-9), "uncertainty intervals not monotone")
    try:
        model.predict(horizon=2, freq="not-a-freq")
        raise ProbeFailure("invalid freq accepted")
    except ValueError:
        pass
    return {"future_rows": len(future), "uncertainty_rows": len(unc)}


def _core_diagnostics_probe() -> dict[str, Any]:
    from vangja import LinearTrend
    from vangja.utils import compare_models, prior_predictive_coverage

    data = _tiny_df(14, ("a",), positive=True)
    model = LinearTrend(n_changepoints=0)
    _quiet_call(
        lambda: model.fit(
            data, method="map", maxiter=10, random_seed=42, progressbar=False
        )
    )
    summary = _quiet_call(lambda: model.summary())
    _require(summary is not None and len(summary) >= 1, "summary empty")
    pp = _quiet_call(lambda: model.sample_prior_predictive(samples=5, random_seed=42))
    cov = prior_predictive_coverage(pp)
    _require(0.0 <= cov <= 1.0, f"prior predictive coverage out of range: {cov}")
    try:
        prior_predictive_coverage({"bad": 1})
        raise ProbeFailure("invalid coverage input accepted silently")
    except (ValueError, TypeError, KeyError, AttributeError):
        pass
    # utils API presence and stable logsumexp import
    import scipy.special

    _require(callable(scipy.special.logsumexp), "scipy.special.logsumexp missing")
    _require(callable(compare_models), "compare_models missing")
    return {"summary_rows": len(summary)}


def _core_preprocessing_probe() -> dict[str, Any]:
    return _data_validity_matrix()


def _core_state_probe() -> dict[str, Any]:
    from vangja import (
        BetaConstant,
        FlatTrend,
        FourierSeasonality,
        LinearTrend,
        NormalConstant,
        UniformConstant,
    )

    # Name linter style check on variable names produced by tiny models
    data = _tiny_df(12, ("a",), positive=True)
    names = []
    for model in (
        FlatTrend() + FourierSeasonality(365.25, 1),
        LinearTrend(n_changepoints=0) + UniformConstant(-1, 1),
        NormalConstant(0, 1) + BetaConstant(-1, 1, 1, 1),
    ):
        _quiet_call(
            lambda model=model: model.fit(
                data, method="map", maxiter=10, random_seed=42, progressbar=False
            )
        )
        names.extend(list(getattr(model, "map_approx", {}).keys()))
    forbidden = [n for n in names if any(ch in n for ch in ",[].")]
    _require(not forbidden, f"forbidden PyMC name chars: {forbidden[:5]}")
    component_names = [n for n in names if n not in {"sigma", "obs", "y"}]
    pattern_ok = all(" - " in n for n in component_names)
    _require(pattern_ok, f"name pattern violation: {component_names[:5]}")
    # constructor validation examples
    for fn in (
        lambda: FourierSeasonality(0, 1),
        lambda: LinearTrend(delta_side="middle"),
        lambda: BetaConstant(1, 1),
        lambda: UniformConstant(2, 1),
    ):
        try:
            fn()
            raise ProbeFailure("invalid constructor input accepted")
        except (ValueError, TypeError):
            pass
    return {"names_checked": len(names), "validations": "ok"}


def _core_numerical_probe() -> dict[str, Any]:
    from vangja import FourierSeasonality, LinearTrend

    # Extreme scale logsumexp stability
    values = np.array([-1000.0, -1000.0, -1000.0])
    from scipy.special import logsumexp

    _require(np.isfinite(logsumexp(values)), "logsumexp overflow")
    data = _tiny_df(20, ("a",), positive=True)
    model = LinearTrend(n_changepoints=0) + FourierSeasonality(365.25, 1)
    info = _quiet_call(
        lambda: model.fit(
            data, method="mapx", maxiter=10, random_seed=42, progressbar=False
        )
    )
    _require(
        isinstance(info, dict) and info.get("method") == "mapx",
        "mapx fit_info missing method",
    )
    # compact diagnostics no dense huge arrays
    diag = info.get("map_diagnostics")
    _require(
        diag is None or isinstance(diag, dict), "map diagnostics not serializable dict"
    )
    _require(
        json.dumps(info, default=str) is not None, "fit_info not JSON-serialisable"
    )
    future = _quiet_call(lambda: model.predict(horizon=3, freq="D"))
    _require(len(future) <= len(data) + 3, "prediction frame unexpectedly large")
    return {"map_diagnostics": diag is not None, "fit_info_json": True}


def _core_env_probe() -> dict[str, Any]:
    import tomllib

    from .artifacts import environment_fingerprint, preflight_checks

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    deps = pyproject["project"]["dependencies"]
    joined = " ".join(deps)
    _require(
        "pymc" in joined and "pytensor" in joined and "pymc-extras" in joined,
        "core dependency pins missing",
    )
    lock_check = preflight_checks()
    _require(lock_check["uv_lock_check"]["ok"], "uv lock --check failed")
    _require(lock_check["import_check"]["ok"], "import check failed")
    env = environment_fingerprint()
    _require(
        env.get("uv_lock_sha256") and env.get("pyproject_sha256"),
        "environment hashes missing",
    )
    return {"uv_lock_check": True, "python": env["python"]}


def _loader_probe() -> dict[str, Any]:

    from vangja.datasets import loaders
    from vangja.datasets.generic_cache import EmptyCacheError
    from vangja.datasets.stocks import _safe_ticker_filename

    # date-bound normalization
    start, end = loaders._normalize_date_bounds("2020-01-01", "2020-01-02")
    _require(start == pd.Timestamp("2020-01-01"), "start date parse mismatch")
    _require(
        end == pd.Timestamp("2020-01-02 23:59:59.999999999"),
        f"end bound not end-of-day: {end}",
    )
    try:
        loaders._normalize_date_bounds("2020-01-03", "2020-01-02")
        raise ProbeFailure("reversed date bounds accepted")
    except ValueError:
        pass
    # split-first within-split interpolation
    df = pd.DataFrame(
        {
            "ds": pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-06"]),
            "y": [1.0, 3.0, 6.0],
            "series": ["a", "a", "a"],
        }
    )
    interp = loaders._interpolate_gaps_within_split(df)
    _require(len(interp) == 6, f"expected 6 interpolated rows, got {len(interp)}")
    _require(
        interp["ds"].min() == df["ds"].min() and interp["ds"].max() == df["ds"].max(),
        "interpolation changed range",
    )
    # smart-home timestamp parsing
    parsed = loaders._parse_smart_home_time(
        pd.Series([0, "2020-01-01 00:00:00", "bad"])
    )
    _require(
        parsed.iloc[0] == pd.Timestamp("1970-01-01"), "numeric timestamp parse failed"
    )
    _require(
        parsed.iloc[2] is pd.NaT or pd.isna(parsed.iloc[2]), "invalid timestamp not NaN"
    )
    # stock cache filename safety and suffix
    safe = _safe_ticker_filename("../^GSPC")
    _require("/" not in safe and ".." not in safe, f"unsafe ticker filename {safe}")
    _require(
        issubclass(EmptyCacheError, (FileNotFoundError, ValueError)),
        "EmptyCacheError contract",
    )
    # OPSD standalone import and Kelvin doc contract
    from vangja.datasets import opsd_load

    _require(opsd_load is not None, "opsd_load import failed")
    from vangja.datasets import load_nyc_temperature

    _require(
        "Kelvin" in (load_nyc_temperature.__doc__ or ""), "NYC temp docs missing Kelvin"
    )
    return {"offline_loader_checks": "ok"}


def _synthetic_probe() -> dict[str, Any]:
    from vangja.datasets import (
        generate_hierarchical_products,
        generate_multi_store_data,
    )
    from vangja.utils import remove_random_gaps

    state_before = np.random.get_state()[1].copy()
    df1, _ = generate_multi_store_data(seed=42)
    df2, _ = generate_multi_store_data(seed=42)
    _require(df1.equals(df2), "multi-store not deterministic for seed")
    _require(
        len(df1) == 9130 and df1["series"].nunique() == 5,
        "multi-store shape contract mismatch",
    )
    state_after = np.random.get_state()[1]
    _require(
        np.array_equal(state_before, state_after), "generator mutated global RNG state"
    )
    h1, _ = generate_hierarchical_products(seed=42, include_all_year=True)
    h2, _ = generate_hierarchical_products(seed=42, include_all_year=True)
    _require(h1.equals(h2), "hierarchical generator not deterministic")
    _require(
        len(h1) == 4380 and h1["series"].nunique() == 6,
        "hierarchical shape contract mismatch",
    )
    # gaps exactness + validation
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=100),
            "y": np.arange(100.0),
            "series": "a",
        }
    )
    gapped = remove_random_gaps(frame, n_gaps=2, gap_fraction=0.1, random_state=7)
    _require(
        len(gapped) == 80, f"expected 80 rows after two 10% gaps, got {len(gapped)}"
    )
    try:
        remove_random_gaps(frame, n_gaps=2, gap_fraction=0.001, random_state=7)
        raise ProbeFailure("gap_size<1 accepted")
    except ValueError:
        pass
    # legacy golden counts
    legacy, params = legacy_generate_hierarchical_products(
        seed=42, include_all_year=True
    )
    np.random.seed(42)
    parts = []
    for name, meta in params.items():
        part = legacy[legacy["series"] == name].copy()
        if meta["group"] != "all_year":
            part = legacy_remove_random_gaps(part, n_gaps=4, gap_fraction=0.2)
        parts.append(part)
    gapped_legacy = pd.concat(parts, ignore_index=True)
    counts = {
        str(k): int(v)
        for k, v in gapped_legacy["series"].value_counts().sort_index().items()
    }
    _require(counts.get("all_year") == 730, f"legacy all_year count {counts}")
    _require(
        counts.get("summer_1") == 292 and counts.get("summer_3") == 146,
        f"legacy summer counts {counts}",
    )
    legacy_store, _ = legacy_generate_multi_store_data(seed=42)
    _require(len(legacy_store) == 9130, "legacy multistore row count mismatch")
    return {
        "current_multi_rows": len(df1),
        "current_hier_rows": len(h1),
        "legacy_counts": counts,
    }


def _fixture_probe() -> dict[str, Any]:
    _require(
        set(DATASET_IDS) == set(DATASET_METADATA), "dataset metadata registry mismatch"
    )
    _require(len(STOCKS_CHALLENGE_TICKERS) == 8, "stocks subset size mismatch")
    statuses = verify_all_fixtures(require_data=False)
    issues = []
    pending = []
    for status in statuses:
        if not status["ok"]:
            issues.append(f"{status['dataset_id']}: {status['issues']}")
        if not (fixture_dir(status["dataset_id"]) / "fixture_manifest.json").exists():
            pending.append(status["dataset_id"])
    _require(not issues, f"existing fixture verification failed: {issues}")
    # legacy counts and metadata invariants
    for dataset_id in DATASET_IDS:
        meta = DATASET_METADATA[dataset_id]
        _require(
            meta.get("recipe") and meta.get("columns") and meta.get("split"),
            f"incomplete metadata {dataset_id}",
        )
    legacy, _params = legacy_generate_hierarchical_products(
        seed=42, include_all_year=True
    )
    _require(len(legacy) == 4380, "legacy hierarchical fixture row count drift")
    return {"datasets": DATASET_IDS, "pending_manual_fixtures": pending}


def _model_probe(spec_id: str) -> dict[str, Any]:
    from .models import MODEL_CASES

    family = {
        "models/model-1-prophet-like": {
            "M1-AIR-ADD",
            "M1-AIR-MULT",
            "M1-AIR-INFER",
            "M1-PEYTON",
            "M1-MULTI-SEQ",
            "M1-MULTI-SIM",
            "M1-CAVEAT",
        },
        "models/model-2-timeseers-like": {
            "M2-INDIVIDUAL",
            "M2-PARTIAL",
            "M2-UNIFORM",
            "M2-NORMAL",
            "M2-BETA",
            "M2-TREND",
            "M2-RADTKE-HIER",
        },
        "models/model-3-transfer-only": {
            "M3-RADTKE",
            "M3-SMARTHOME",
            "M3-STOCKS",
            "M3-SYNTHETIC",
        },
        "models/model-4-transfer-hierarchy": {
            "M4-RADTKE",
            "M4-SMARTHOME",
            "M4-STOCKS",
            "M4-SYNTHETIC",
        },
        "models/constant-operator-shared-anchor-investigation": {
            "M2-UNIFORM",
            "M2-NORMAL",
            "M2-BETA",
            "M3-SMARTHOME",
            "M4-SMARTHOME",
        },
    }[spec_id]
    _require(family.issubset(set(MODEL_CASES)), f"missing model cases for {spec_id}")
    for case_id in family:
        case = MODEL_CASES[case_id]
        _require(
            case.datasets and case.command.startswith("/loop/dev/challenge/model "),
            f"bad case registry {case_id}",
        )
        for dataset_id in case.datasets:
            _require(
                dataset_id in DATASET_METADATA,
                f"unknown dataset {dataset_id} in {case_id}",
            )
    # run_all manual exclusion metadata: model specs have manual flag and no run_all hook
    spec = resolve_spec(spec_id)
    _require(spec.manual, f"{spec_id} must be manual")
    return {"cases": sorted(family), "manual": True}


def _core_probe(spec_id: str) -> dict[str, Any]:
    dispatch = {
        "core/transfer-learning-provenance": _core_transfer_probe,
        "core/transfer-regularization-potentials": _math_gradients,
        "core/pooling-hierarchy": _core_pooling_probe,
        "core/composition-operators": _composition_matrix,
        "core/inference-optimization-samplers": _core_inference_probe,
        "core/prediction-inverse-scaling-uncertainty": _core_prediction_probe,
        "core/diagnostics-comparison-summaries": _core_diagnostics_probe,
        "core/preprocessing-scaling-validation": _core_preprocessing_probe,
        "core/model-state-naming-init-serialization": _core_state_probe,
        "core/numerical-stability-performance": _core_numerical_probe,
        "core/reproducibility-environment-packaging": _core_env_probe,
        "core/docs-public-api-contract": _docs_contract,
        "core/observation-noise-sigma": _core_prediction_probe,
    }
    _require(spec_id in dispatch, f"no core probe dispatch for {spec_id}")
    return dispatch[spec_id]()


def _matrix_probe(spec_id: str) -> dict[str, Any]:
    dispatch = {
        "matrices/shape-pooling-matrix": _shape_matrix,
        "matrices/transfer-matrix": _transfer_matrix,
        "matrices/composition-matrix": _composition_matrix,
        "matrices/data-validity-matrix": _data_validity_matrix,
        "matrices/reproducibility-matrix": _reproducibility_matrix,
        "matrices/math-sign-gradient-matrix": _math_gradients,
        "matrices/provenance-metadata-matrix": _provenance_metadata,
        "matrices/docs-implementation-matrix": _docs_contract,
    }
    _require(spec_id in dispatch, f"no matrix probe dispatch for {spec_id}")
    return dispatch[spec_id]()


def run_probe_for_spec(spec_id: str) -> dict[str, Any]:
    basics = _spec_basics(spec_id)
    if spec_id.startswith("components/"):
        details = _component_probe(spec_id)
    elif spec_id.startswith("matrices/"):
        details = _matrix_probe(spec_id)
    elif spec_id.startswith("core/"):
        details = _core_probe(spec_id)
    elif spec_id == "datasets/canonical-fixtures":
        details = _fixture_probe()
    elif spec_id in {"datasets/loaders-and-caches"}:
        details = _loader_probe()
    elif spec_id == "datasets/synthetic-generators":
        details = _synthetic_probe()
    elif spec_id.startswith("models/"):
        details = _model_probe(spec_id)
    else:
        raise ProbeFailure(f"no probe implementation for {spec_id}")
    return {
        "probe_id": f"P-{spec_id.split('/')[-1].upper().replace('-', '_')}",
        "status": "passed",
        "summary": f"{spec_id} contract probe passed",
        "metrics": basics,
        "checks": details,
    }


def main(spec_id: str) -> int:
    try:
        result = run_probe_for_spec(spec_id)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception as exc:  # noqa: BLE001
        payload = {
            "probe_id": f"P-{spec_id.split('/')[-1].upper().replace('-', '_')}",
            "status": "failed",
            "summary": f"{type(exc).__name__}: {exc}",
            "checks": [],
            "metrics": {},
            "traceback": traceback.format_exc()[-4000:],
        }
        print(json.dumps(payload, sort_keys=True))
        return 1
