"""Shared fitting/evaluation pipeline for the stocks case study.

The pipeline is deliberately small: one frozen configuration per arm, no
grid search, no test-horizon selection.  Everything is seeded and every
artifact records its provenance (see ``fixed_case_studies/common.py``).
"""

from __future__ import annotations

import json
import pickle
import traceback
from dataclasses import dataclass
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from vangja import FourierSeasonality, LinearTrend
from vangja.datasets import load_stock_data

from fixed_case_studies import common
from fixed_case_studies.stocks.config import (
    CONTEXT_TICKER,
    CONTEXT_WINDOW_DAYS,
    HORIZON_DAYS,
    MIN_TRAIN_OBS,
    NEGATIVE_CONTROL_TICKER,
    TARGET_WINDOW_DAYS,
    StockConfig,
)

RESULTS_ROOT = common.results_dir(Path(__file__).resolve().parent / "results")
TICKERS_PATH = Path(__file__).resolve().parent / "data" / "tickers"
CT_PATH = Path(__file__).resolve().parent / "data" / "sp500_constituents"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_origin_data(
    origin: str,
    tickers: list[str],
    *,
    negative_control: bool = False,
    max_stocks: int | None = None,
    seed: int = common.BASE_SEED,
    horizon_days: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load context + targets for one origin on trading days (no
    interpolation; review F-9/P0-7).

    ``horizon_days`` overrides the frozen 365-day horizon (used by the fast
    iteration harness only; the frozen study always uses 365).

    Returns ``(smp_train, smp_test, stocks_train, stocks_test, availability)``.
    ``availability`` records the universe rule outcome for provenance.
    """
    horizon = HORIZON_DAYS if horizon_days is None else horizon_days
    context_ticker = NEGATIVE_CONTROL_TICKER if negative_control else CONTEXT_TICKER

    smp_train, smp_test = load_stock_data(
        [context_ticker],
        split_date=origin,
        window_size=CONTEXT_WINDOW_DAYS,
        horizon_size=horizon,
        cache_path=TICKERS_PATH,
        interpolate=False,
    )

    stocks_train, stocks_test = load_stock_data(
        tickers,
        split_date=origin,
        window_size=TARGET_WINDOW_DAYS,
        horizon_size=horizon,
        cache_path=TICKERS_PATH,
        interpolate=False,
    )

    counts = stocks_train.groupby("series").size()
    in_test = set(stocks_test["series"].unique())
    valid = sorted(
        [t for t in counts.index if counts[t] >= MIN_TRAIN_OBS and t in in_test]
    )
    requested = len(set(tickers))
    availability = {
        "universe_rule": "members_at_origin",
        "n_requested": requested,
        "n_available_train_and_test": len(valid),
        "missing_from_train_or_test": sorted(set(tickers) - set(valid)),
        "min_train_obs": MIN_TRAIN_OBS,
    }

    if max_stocks is not None and len(valid) > max_stocks:
        rng = np.random.default_rng(seed)
        valid = sorted(rng.choice(valid, size=max_stocks, replace=False))
        availability["n_used"] = len(valid)
        availability["subset_seed"] = seed
    else:
        availability["n_used"] = len(valid)

    stocks_train = stocks_train[stocks_train["series"].isin(valid)].reset_index(drop=True)
    stocks_test = stocks_test[stocks_test["series"].isin(valid)].reset_index(drop=True)
    return smp_train, smp_test, stocks_train, stocks_test, availability


def rescale_dataset(
    smp_train: pd.DataFrame,
    stocks_train: pd.DataFrame,
    stocks_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rescale each target series into the S&P 500 training range.

    This preprocessing (inherited from the original study) makes the target
    scales comparable before the global maxabs scaling of the joint model.
    The rescaling uses **training data only**.
    """
    smp_min, smp_max = smp_train["y"].min(), smp_train["y"].max()
    for series in stocks_train["series"].unique():
        mask = stocks_train["series"] == series
        s_min, s_max = (
            stocks_train.loc[mask, "y"].min(),
            stocks_train.loc[mask, "y"].max(),
        )
        if s_max <= s_min:
            continue
        stocks_train.loc[mask, "y"] = (
            (stocks_train.loc[mask, "y"] - s_min) / (s_max - s_min)
        ) * (smp_max - smp_min) + smp_min

        mask = stocks_test["series"] == series
        stocks_test.loc[mask, "y"] = (
            (stocks_test.loc[mask, "y"] - s_min) / (s_max - s_min)
        ) * (smp_max - smp_min) + smp_min
    return stocks_train, stocks_test


# ---------------------------------------------------------------------------
# Source (context) model
# ---------------------------------------------------------------------------


def build_source_model(
    *,
    slope_sd: float = 5.0,
    intercept_sd: float = 2.5,
    delta_sd: float = 0.05,
    yearly_beta_sd: float = 5.0,
    weekly_beta_sd: float = 5.0,
):
    """The S&P 500 context model: piecewise trend + yearly + weekly
    seasonality (multiplicative), complete pooling, no transfer.

    The keyword priors are the context priors selected by the appendix
    workflow (``fixed_case_studies/prior_selection/``); the defaults are the
    frozen study values and a test fails if they drift from
    ``prior_selection/RECOMMENDATION.json``.  ``intercept_sd=2.5`` is the
    B-02 recommendation under the pre-registered 1-dse rule (the frozen 5.0
    is 1.46 dse behind it; review RV-009 / finding F-003), which supersedes
    the T-008 development run.  Evidence:
    ``prior_selection/REPORT.md`` and the manifest
    ``prior_selection/MANIFEST.json`` (sha256
    ``45c5beea494bd42f7454b9404997c1062fdfa7c6a3be8d0213bfdabe8c9d4a58``),
    grids pre-registered at commit ``ebcd4d6e63de4d4cc69422a5a162d11313af5b40``.
    """
    trend = LinearTrend(
        n_changepoints=25,
        slope_sd=slope_sd,
        intercept_sd=intercept_sd,
        delta_sd=delta_sd,
        delta_side="right",
        pool_type="complete",
        delta_pool_type="complete",
        tune_method=None,
        delta_tune_method=None,
    )
    yearly = FourierSeasonality(
        period=365.25, series_order=6, beta_sd=yearly_beta_sd,
        pool_type="complete", tune_method=None,
    )
    weekly = FourierSeasonality(
        period=7, series_order=3, beta_sd=weekly_beta_sd,
        pool_type="complete", tune_method=None,
    )
    return trend ** (yearly + weekly)


def fit_source(
    smp_train: pd.DataFrame,
    *,
    method: str,
    seed: int,
    target_accept: float = 0.9,
    progressbar: bool = False,
):
    """Fit the context model.

    ``method="advi"`` is used for development screening only; confirmation
    runs use ``method="nuts"`` so that the transferred posterior carries
    real covariance (review F-8 / PLAN P0-17).
    """
    model = build_source_model()
    if method == "advi":
        model.fit(
            smp_train,
            scaler="maxabs",
            scale_mode="complete",
            sigma_pool_type="individual",
            method="advi",
            n=20000,
            samples=2000,
            random_seed=seed,
            progressbar=progressbar,
        )
    else:
        model.fit(
            smp_train,
            scaler="maxabs",
            scale_mode="complete",
            sigma_pool_type="individual",
            method="nuts",
            samples=500,
            tune=500,
            chains=2,
            cores=2,
            nuts_sampler="nutpie",
            target_accept=target_accept,
            random_seed=seed,
            progressbar=progressbar,
        )
    return model


# ---------------------------------------------------------------------------
# Target model
# ---------------------------------------------------------------------------


def build_target_model(cfg: StockConfig):
    trend = LinearTrend(
        n_changepoints=cfg.n_changepoints,
        slope_sd=5.0,
        intercept_sd=5.0,
        delta_side="right",
        pool_type=cfg.lt_pool,
        delta_pool_type="complete",
        tune_method=cfg.tune_method,
        delta_tune_method=None,
        loss_factor_for_tune=cfg.lt_loss_factor,
        shrinkage_strength=cfg.lt_shrinkage,
    )
    yearly = FourierSeasonality(
        period=365.25,
        series_order=6,
        beta_sd=5.0,
        pool_type=cfg.fs_pool,
        tune_method=cfg.tune_method,
        loss_factor_for_tune=cfg.fs_loss_factor,
        shrinkage_strength=cfg.fs_shrinkage,
    )
    weekly = FourierSeasonality(
        period=7, series_order=3, beta_sd=5.0,
        pool_type="individual", tune_method=None,
    )
    return trend ** (yearly + weekly)


def fit_target(
    cfg: StockConfig,
    train_df: pd.DataFrame,
    source_model,
    source_train_df: pd.DataFrame,
    *,
    seed: int,
    method: str = "mapx",
    progressbar: bool = False,
):
    """Fit one target configuration and return the fitted model."""
    model = build_target_model(cfg)
    kwargs = dict(
        scaler="maxabs",
        method=method,
        scale_mode="complete",
        sigma_pool_type="individual",
        t_scale_params=source_model.t_scale_params,
        random_seed=seed,
        progressbar=progressbar,
    )
    if cfg.tune_method is not None:
        kwargs["idata"] = source_model.trace
    if cfg.include_context_group:
        kwargs["include_source_in_target"] = True
        kwargs["source_data"] = source_train_df
    model.fit(train_df, **kwargs)
    return model


# ---------------------------------------------------------------------------
# One origin x config cell
# ---------------------------------------------------------------------------


def run_cell(
    cfg: StockConfig,
    origin: str,
    stage: str,
    tickers: list[str],
    *,
    seed: int,
    source_method: str,
    out_dir: Path,
    max_stocks: int | None = None,
    progressbar: bool = False,
    horizon_days: int | None = None,
    save_uncertainty: bool = False,
) -> pd.DataFrame:
    """Fit source + target for one (origin, config) cell and record the
    full artifact bundle. Returns the per-unit metric rows.

    ``horizon_days`` overrides the frozen horizon (fast iteration only).
    ``save_uncertainty`` additionally writes the PROTOCOL §11 uncertainty set
    (source posterior, transferred prior moments, labelled predictive draws,
    per-horizon errors) from the already-cached source fit; it never triggers
    a second source fit.
    """
    horizon = HORIZON_DAYS if horizon_days is None else horizon_days
    out_dir.mkdir(parents=True, exist_ok=True)
    htag = f"__h{horizon}" if horizon_days is not None else ""
    tag = common.uncertainty_tag(
        config=cfg.name, origin=origin, seed=seed, tag_suffix=htag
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
            common.progress_tick(tag, cached=True)
            return pd.read_csv(units_path)

    smp_train, smp_test, stocks_train, stocks_test, availability = load_origin_data(
        origin,
        tickers,
        negative_control=cfg.negative_control,
        max_stocks=max_stocks,
        seed=seed,
        horizon_days=horizon,
    )
    stocks_train, stocks_test = rescale_dataset(smp_train, stocks_train, stocks_test)

    try:
        source_model = load_or_fit_source(
            smp_train,
            origin=origin,
            method=source_method,
            seed=source_seed_for(origin),
            cache_dir=out_dir / "source_cache",
            progressbar=progressbar,
        )
        model = fit_target(
            cfg, stocks_train, source_model, smp_train, seed=seed,
            progressbar=progressbar,
        )
        pred_horizon = forecast_horizon(origin, horizon, model)
        yhat = model.predict(horizon=pred_horizon)
        unit_df = common.unit_metrics(
            model, stocks_test, yhat, origin=origin, config=cfg.name, stage=stage
        )
        unit_df["seed"] = seed
        uncertainty = None
        if save_uncertainty:
            try:
                uncertainty = common.save_uncertainty_artifacts(
                    out_dir,
                    study="stocks",
                    stage=stage,
                    origin=origin,
                    config=cfg.name,
                    model=model,
                    future_df=yhat,
                    test_df=stocks_test,
                    horizon=pred_horizon,
                    source_idata=source_model.trace,
                    source_fit_info=getattr(source_model, "fit_info", {}),
                    source_method=source_method,
                    tag_suffix=htag,
                )
            except Exception as err:
                # Never hide a missing §11 artifact: record it, then fail the
                # cell (a silently incomplete bundle is what P0-15 fixes).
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
            study="stocks",
            stage=stage,
            origin=origin,
            config=cfg.name,
            model=model,
            unit_df=unit_df,
            future_df=yhat,
            tag_suffix=htag,
            uncertainty=uncertainty,
            extra={
                "availability": availability,
                "source_method": source_method,
                "source_fit_info": getattr(source_model, "fit_info", {}),
                "context": (
                    NEGATIVE_CONTROL_TICKER
                    if cfg.negative_control
                    else CONTEXT_TICKER
                ),
            },
        )
        common.progress_tick(tag)
        return unit_df
    except Exception as err:  # failed fit -> recorded, unit excluded
        common.progress_tick(tag, last_error=type(err).__name__)
        common.record_failure(
            out_dir,
            study="stocks",
            stage=stage,
            origin=origin,
            config=cfg.name,
            seed=seed,
            error=err,
            traceback_text=traceback.format_exc(),
        )
        raise
    finally:
        # JAX caches executables per graph shape; a 192-cell development
        # stage would otherwise accumulate them and be OOM-killed on the
        # memory-limited local host (see common.release_fit_memory).
        common.release_fit_memory()


def forecast_horizon(origin: str, horizon: int, model) -> int:
    """Calendar days needed for ``predict`` to cover ``(origin, origin+horizon]``.

    ``TimeSeriesModel.predict(horizon=H)`` forecasts H days after the last
    *training* observation (``ds_max``).  When the split date is a weekend or
    holiday, ``ds_max`` is earlier than ``origin`` and forecasting only H days
    stops 1-2 trading days before the frozen test window ends (audit D-001 /
    M-003).  Add the gap between ``origin`` and ``ds_max`` so the forecast grid
    covers the same frozen window the baselines are scored on.
    """
    t_scale_params = getattr(model, "t_scale_params", None)
    if not isinstance(t_scale_params, dict) or "ds_max" not in t_scale_params:
        return int(horizon)
    ds_max = pd.Timestamp(t_scale_params["ds_max"])
    split = pd.Timestamp(origin)
    gap = max(0, int((split - ds_max).days))
    return int(horizon + gap)


def get_universe_for_origin(origin: str, require_frozen: bool = False) -> list[str]:
    """Load the frozen universe for an origin (membership at origin date).

    Reads the per-origin universe CSV written by ``01_fetch_data.py``.
    With ``require_frozen=True`` (used by the confirmation runs) a missing
    frozen universe is an error — confirmation must never silently fall
    back to a live scrape.
    """
    universe_dir = Path(__file__).resolve().parent / "data" / "universe"
    path = universe_dir / f"universe_{origin}.csv"
    if path.exists():
        return pd.read_csv(path)["ticker"].tolist()
    if require_frozen:
        raise FileNotFoundError(
            f"Frozen universe missing for {origin}; run 01_fetch_data.py first "
            f"(expected {path})."
        )
    # Fallback: reconstruct live (still deterministic per origin).
    from vangja.datasets import get_sp500_tickers_at_date

    return get_sp500_tickers_at_date(origin, cache_path=CT_PATH)


def source_seed_for(origin: str, base: int = common.BASE_SEED) -> int:
    """Seed for the context fit, constant across configs of one origin so
    every configuration of an origin transfers the identical source posterior
    (config differences are then purely target-model changes)."""
    ts = pd.Timestamp(origin)
    return base + 1000 * (ts.year - 2013) * 12 + (ts.month - 1)


def seed_for(origin_index: int, config_index: int, base: int = common.BASE_SEED) -> int:
    """Deterministic per-cell seed (recorded in every artifact)."""
    return base + origin_index * 100 + config_index


# ---------------------------------------------------------------------------
# Source-fit caching (the NUTS context fit is expensive; refit per origin
# only, keyed by origin x method x seed)
# ---------------------------------------------------------------------------


def _dump_t_scale(params: dict) -> str:
    """Serialize t_scale_params: Timestamps become ISO strings."""
    out = dict(params)
    for k in ("ds_min", "ds_max"):
        if k in out and hasattr(out[k], "isoformat"):
            out[k] = out[k].isoformat()
    return json.dumps(out)


def _load_t_scale(text: str) -> dict:
    """Deserialize t_scale_params: ISO strings become Timestamps."""
    out = json.loads(text)
    for k in ("ds_min", "ds_max"):
        if k in out:
            out[k] = pd.Timestamp(out[k])
    return out


@dataclass
class SourceRef:
    """Lightweight handle to a cached source fit.

    ``fit_info`` carries the source model's provenance and (for NUTS) the
    ``mcmc_diagnostics`` block, so the cell manifest can report the context
    convergence even though the context fit is cached separately from the
    target MAP fit (review WS-S-007).
    """

    trace: az.InferenceData
    t_scale_params: dict
    fit_info: dict


def load_or_fit_source(
    smp_train: pd.DataFrame,
    *,
    origin: str,
    method: str,
    seed: int,
    cache_dir: Path,
    progressbar: bool = False,
) -> SourceRef:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"source__{origin}__{method}__seed{seed}".replace("/", "_")
    pkl_path = cache_dir / f"{tag}.pkl"
    json_path = cache_dir / f"{tag}.json"
    fit_info_path = cache_dir / f"{tag}.fit_info.json"
    if pkl_path.exists() and json_path.exists():
        with open(pkl_path, "rb") as fh:
            trace = pickle.load(fh)
        fit_info = (
            common.load_json(fit_info_path) if fit_info_path.exists() else {}
        )
        return SourceRef(
            trace=trace,
            t_scale_params=_load_t_scale(json_path.read_text()),
            fit_info=fit_info,
        )
    model = fit_source(
        smp_train, method=method, seed=seed, progressbar=progressbar
    )
    with open(pkl_path, "wb") as fh:
        pickle.dump(model.trace, fh)
    json_path.write_text(_dump_t_scale(model.t_scale_params))
    common.save_json(fit_info_path, getattr(model, "fit_info", {}))
    return SourceRef(
        trace=model.trace,
        t_scale_params=model.t_scale_params,
        fit_info=getattr(model, "fit_info", {}),
    )
