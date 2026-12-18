"""Shared fitting/evaluation pipeline for the smart-home case study.

The study is **retrospective** (PROTOCOL.md §3): the 2016 period was already
evaluated in the original study, so every output is labelled
"retrospective" and no confirmatory claims are made from it.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import pandas as pd

from vangja import FlatTrend, FourierSeasonality, UniformConstant

from fixed_case_studies import common
from fixed_case_studies.smart_home.config import (
    HORIZON_DAYS,
    SmartHomeConfig,
    train_test_for_split,
)

RESULTS_ROOT = common.results_dir(Path(__file__).resolve().parent / "results")
DATA_DIR = Path(__file__).resolve().parent / "data"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def build_temp_model(*, intercept_sd: float = 0.1, beta_sd: float = 1.0):
    """Boston temperature context model (flat trend + yearly seasonality).

    The keyword priors are the context priors selected by the appendix
    workflow (``fixed_case_studies/prior_selection/``); the defaults are the
    frozen study values and a test fails if they drift from
    ``prior_selection/RECOMMENDATION.json``.  ``beta_sd=1.0`` is the B-02
    recommendation under the pre-registered 1-dse rule (the frozen 1.5 is
    4.01 dse behind it; review RV-009 / finding F-003), which supersedes the
    T-008 development run.  Evidence:
    ``prior_selection/REPORT.md`` and the manifest
    ``prior_selection/MANIFEST.json`` (sha256
    ``45c5beea494bd42f7454b9404997c1062fdfa7c6a3be8d0213bfdabe8c9d4a58``),
    grids pre-registered at commit ``ebcd4d6e63de4d4cc69422a5a162d11313af5b40``.
    """
    return FlatTrend(intercept_mean=0.5, intercept_sd=intercept_sd) + FourierSeasonality(
        period=365.25, series_order=5, beta_sd=beta_sd
    )


def fit_temp_model(temp_train: pd.DataFrame, scaler: str, seed: int, progressbar: bool):
    model = build_temp_model()
    model.fit(
        temp_train,
        scaler=scaler,
        method="nuts",
        samples=1000,
        tune=1000,
        chains=2,
        cores=2,
        nuts_sampler="nutpie",
        target_accept=0.9,
        random_seed=seed,
        progressbar=progressbar,
    )
    return model


def load_or_fit_temp_model(
    temp_train: pd.DataFrame,
    *,
    split_label: str,
    scaler: str,
    seed: int,
    cache_dir: Path,
    progressbar: bool = False,
):
    """Cached temperature fit (NUTS), keyed by split x seed.

    All configs of one split transfer the identical temperature posterior.
    """
    import json
    import pickle

    def _dump(params: dict) -> str:
        out = dict(params)
        for k in ("ds_min", "ds_max"):
            if k in out and hasattr(out[k], "isoformat"):
                out[k] = out[k].isoformat()
        return json.dumps(out)

    def _load(text: str) -> dict:
        out = json.loads(text)
        for k in ("ds_min", "ds_max"):
            if k in out:
                out[k] = pd.Timestamp(out[k])
        return out

    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"temp__{split_label}__seed{seed}"
    pkl_path = cache_dir / f"{tag}.pkl"
    json_path = cache_dir / f"{tag}.json"
    fit_info_path = cache_dir / f"{tag}.fit_info.json"
    if pkl_path.exists() and json_path.exists():
        model = build_temp_model()
        # Rehydrate only the attributes the target fit consumes.
        with open(pkl_path, "rb") as fh:
            model.trace = pickle.load(fh)
        model.t_scale_params = _load(json_path.read_text())
        model.fit_info = (
            common.load_json(fit_info_path) if fit_info_path.exists() else {}
        )
        return model
    model = fit_temp_model(
        temp_train, scaler=scaler, seed=seed, progressbar=progressbar
    )
    with open(pkl_path, "wb") as fh:
        pickle.dump(model.trace, fh)
    json_path.write_text(_dump(model.t_scale_params))
    common.save_json(fit_info_path, getattr(model, "fit_info", {}))
    return model


def build_target_model(cfg: SmartHomeConfig):
    trend = FlatTrend(
        intercept_mean=0.5, intercept_sd=cfg.intercept_sd, pool_type="individual"
    )
    yearly = FourierSeasonality(
        period=365.25,
        series_order=cfg.yearly_order,
        beta_sd=cfg.beta_sd,
        pool_type=cfg.yearly_pool,
        tune_method=cfg.tune_method,
        loss_factor_for_tune=cfg.loss_factor,
        shrinkage_strength=cfg.shrinkage,
    )
    weekly = FourierSeasonality(
        period=7,
        series_order=cfg.weekly_order,
        beta_sd=cfg.beta_sd,
        pool_type=cfg.weekly_pool,
        shrinkage_strength=cfg.shrinkage,
    )
    constant = UniformConstant(
        lower=-1,
        upper=1,
        pool_type=cfg.yearly_pool,
        shrinkage_strength=cfg.shrinkage,
    )
    if cfg.uniform_constant:
        return trend + constant * yearly + weekly
    return trend + yearly + weekly


def fit_target(
    cfg: SmartHomeConfig,
    train_df: pd.DataFrame,
    temp_model,
    temp_train_df: pd.DataFrame,
    *,
    seed: int,
    progressbar: bool = False,
):
    model = build_target_model(cfg)
    kwargs = dict(
        scaler="minmax",
        method="mapx",
        scale_mode="individual",
        sigma_pool_type="individual",
        t_scale_params=temp_model.t_scale_params,
        random_seed=seed,
        progressbar=progressbar,
    )
    if cfg.tune_method is not None:
        kwargs["idata"] = temp_model.trace
    if cfg.include_context_group:
        kwargs["include_source_in_target"] = True
        kwargs["source_data"] = temp_train_df
    model.fit(train_df, **kwargs)
    return model


# ---------------------------------------------------------------------------
# One origin x config cell
# ---------------------------------------------------------------------------


def run_cell(
    cfg: SmartHomeConfig,
    split: dict,
    *,
    seed: int,
    out_dir: Path,
    progressbar: bool = False,
    save_uncertainty: bool = False,
) -> pd.DataFrame:
    """Fit temperature + target for one (origin, config) cell and record
    the full artifact bundle. Returns the per-unit metric rows.

    ``save_uncertainty`` additionally writes the PROTOCOL §11 uncertainty set
    for this cell from the already-cached temperature fit (the retrospective
    finalists); it never triggers a second source fit.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = common.uncertainty_tag(
        config=cfg.name, origin=split["label"], seed=seed
    )
    manifest_path = out_dir / f"manifest_{tag}.json"
    if manifest_path.exists():
        units_path = out_dir / f"units_{tag}.csv"
        if units_path.exists():
            if save_uncertainty:
                cached = common.load_json(manifest_path)
                if "uncertainty" not in cached:
                    common.record_uncertainty_gap(
                        out_dir,
                        tag=tag,
                        reason=(
                            "cached manifest (artifact_schema "
                            f"{cached.get('artifact_schema', 'unknown')}) has no "
                            "uncertainty block; cell reused without a refit"
                        ),
                    )
            # A resumed run still counts the cached cell so that, when the
            # stage ends, completed == total.
            common.progress_tick(tag, cached=True)
            return pd.read_csv(units_path)

    if split.get("train_start") is not None:
        train, test, temp_train = train_test_for_split(
            split["train_end"], train_start=split["train_start"]
        )
    else:
        train, test, temp_train = train_test_for_split(split["train_end"])

    try:
        temp_model = load_or_fit_temp_model(
            temp_train,
            split_label=split["label"],
            scaler="minmax",
            seed=common.BASE_SEED,
            cache_dir=out_dir / "temp_cache",
            progressbar=progressbar,
        )
        model = fit_target(
            cfg,
            train,
            temp_model,
            temp_train,
            seed=seed,
            progressbar=progressbar,
        )
        horizon = split.get("horizon", HORIZON_DAYS)
        yhat = model.predict(horizon=horizon)
        unit_df = common.unit_metrics(
            model,
            test,
            yhat,
            origin=split["label"],
            config=cfg.name,
            stage="retrospective",
        )
        unit_df["seed"] = seed
        uncertainty = None
        if save_uncertainty:
            try:
                uncertainty = common.save_uncertainty_artifacts(
                    out_dir,
                    study="smart_home",
                    stage="retrospective",
                    origin=split["label"],
                    config=cfg.name,
                    model=model,
                    future_df=yhat,
                    test_df=test,
                    horizon=horizon,
                    source_idata=temp_model.trace,
                    source_fit_info=getattr(temp_model, "fit_info", {}),
                    source_method="nuts",
                )
            except Exception as err:
                common.record_uncertainty_gap(
                    out_dir,
                    tag=tag,
                    reason=(
                        "uncertainty artifact emission failed: "
                        f"{type(err).__name__}: {err}"
                    ),
                )
                raise
        common.record_artifact(
            out_dir,
            study="smart_home",
            stage="retrospective",
            origin=split["label"],
            config=cfg.name,
            model=model,
            unit_df=unit_df,
            future_df=yhat,
            uncertainty=uncertainty,
            extra={
                "split": split,
                "temp_context_end": temp_train["ds"].max().strftime("%Y-%m-%d"),
                "horizon": horizon,
                "source_fit_info": getattr(temp_model, "fit_info", {}),
            },
        )
        common.progress_tick(tag)
        return unit_df
    except Exception as err:
        common.progress_tick(tag, last_error=type(err).__name__)
        common.record_failure(
            out_dir,
            study="smart_home",
            stage="retrospective",
            origin=split["label"],
            config=cfg.name,
            seed=seed,
            error=err,
            traceback_text=traceback.format_exc(),
        )
        raise


def seed_for(origin_index: int, config_index: int, base: int = common.BASE_SEED) -> int:
    return base + origin_index * 100 + config_index
