"""Strategy B — leave-future-out time-series CV with CRPS.

HYPERPARAMETER_SELECTION.md §3.1.  PSIS-LOO is optimistic for autocorrelated
time series; this strategy evaluates candidates by **expanding-window
forecasts inside the training window**: train on the first ``k`` days,
predict the next ``h`` days, score the full posterior-predictive ensemble
with the proper scoring rule CRPS, extend the window, repeat.  The test
horizon is never used: the held-out blocks are segments of the training
window itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fixed_case_studies.hyperparams.scoring import crps_ensemble


def expanding_folds(
    train: pd.DataFrame, n_initial: int, step: int, horizon: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Expanding-window (train_block, held_out_block) folds, split by date.

    Splits on the **unique dates** of ``train`` (multi-series data has one
    row per series per date), so every fold contains all series for the
    training/held-out dates.

    Parameters
    ----------
    train : pd.DataFrame
        Training data with a ``ds`` column.
    n_initial : int
        Number of **dates** in the first training block.
    step : int
        Number of dates added between folds.
    horizon : int
        Number of held-out **dates** scored per fold.

    Returns
    -------
    list[tuple[pd.DataFrame, pd.DataFrame]]
        ``(train_block, held_out_block)`` pairs; the last block is dropped if
        it would be shorter than ``horizon``.
    """
    dates = pd.to_datetime(train["ds"]).sort_values().unique()
    folds = []
    k = n_initial
    while k + horizon <= len(dates):
        tr_dates = dates[:k]
        hold_dates = dates[k : k + horizon]
        folds.append(
            (
                train[pd.to_datetime(train["ds"]).isin(tr_dates)],
                train[pd.to_datetime(train["ds"]).isin(hold_dates)],
            )
        )
        k += step
    return folds


def predictive_draws(model, future: pd.DataFrame, n_samples: int = 200, seed: int = 42):
    """Draw a posterior-predictive ensemble in the model's scaled y space.

    Each sampled posterior draw is propagated through the model and then
    observed with the draw's own observation noise ``sigma``
    (``y_new = mu_draw + sigma_draw * eps``), in the same model-scaled units
    as ``mu_draw``.  This is a posterior-predictive ensemble, not a
    conditional-mean ensemble; the audit P-004 fix adds the missing noise.

    Parameters
    ----------
    model : TimeSeriesModel
        A fitted model with ``model.trace`` (MCMC, VI or MAP+ADVI trace).
    future : pd.DataFrame
        Future frame with ``ds`` and ``t`` columns.
    n_samples : int
        Maximum number of posterior draws to propagate.
    seed : int
        Seed for the draw subsampling; observation-noise draws use seed + 1.

    Returns
    -------
    np.ndarray
        ``(n_samples, n_groups, n_timesteps)`` predictive ensemble in the
        same scaled units used to fit ``model``.
    """
    posterior = model.trace.posterior
    n_chains = posterior.sizes["chain"]
    n_draws = posterior.sizes["draw"]
    total = int(n_chains * n_draws)
    n_out = min(int(n_samples), total)
    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng(seed + 1)
    flat = rng.choice(total, size=n_out, replace=False)
    sigma_values = (
        posterior["sigma"].values if "sigma" in posterior.data_vars else None
    )
    outs = []
    for f in flat:
        ci, di = int(f % n_chains), int(f // n_chains)
        draw = {var: posterior[var].values[ci, di] for var in posterior.data_vars}
        pred = np.asarray(
            model._predict(future[["ds", "t"]], "mapx", draw, None), dtype=float
        ).copy()
        if sigma_values is not None:
            sigma_draw = np.atleast_1d(
                np.asarray(sigma_values[ci, di], dtype=float)
            )
            for g in range(pred.shape[0]):
                sigma_g = float(
                    sigma_draw[g] if sigma_draw.size > 1 else sigma_draw[0]
                )
                pred[g, :] += sigma_g * noise_rng.standard_normal(pred.shape[1])
        outs.append(pred)
    return np.stack(outs)


def fold_future(model, held_out: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Future frame for a held-out block on the fitted model's time scale.

    ``t`` is computed on ``model.t_scale_params`` (which for the stocks study
    is the *context* time scale — the same scale the study forecasts on), so
    the exact held-out ``ds`` values are mapped to the model's ``t`` without
    positional slicing.
    """
    ds_min = pd.Timestamp(model.t_scale_params["ds_min"])
    ds_max = pd.Timestamp(model.t_scale_params["ds_max"])
    t = (pd.to_datetime(held_out["ds"]) - ds_min) / (ds_max - ds_min)
    return pd.DataFrame({"ds": pd.to_datetime(held_out["ds"]).values, "t": t.values})


def score_fold(
    model,
    held_out: pd.DataFrame,
    *,
    n_samples: int = 200,
    seed: int = 42,
    freq: str = "D",
) -> dict:
    """Score one fold: mean CRPS + MAE of the predictive mean (scaled space).

    The held-out observations are rescaled with the model's own per-series
    ``y_scale_params`` before scoring, so the truth and the posterior-predictive
    ensemble are in the same units.  Multi-series held-out blocks are aligned
    per group to that group's own series/date rows (audit P-004).

    Returns
    -------
    dict with keys ``crps``, ``mae``, ``n_groups``, ``n_points``.
    """
    from fixed_case_studies import common

    has_series = "series" in held_out.columns
    dates = pd.to_datetime(held_out["ds"]).drop_duplicates().sort_values()
    future = fold_future(model, pd.DataFrame({"ds": dates}), freq=freq)
    future = future.drop_duplicates("ds").set_index("ds")
    held_dates = set(pd.to_datetime(held_out["ds"]))
    common_idx = future.index.intersection(pd.DatetimeIndex(sorted(held_dates)))
    if len(common_idx) == 0:
        return {"crps": float("nan"), "mae": float("nan"), "n_groups": 0, "n_points": 0}
    ens = predictive_draws(
        model,
        future.loc[common_idx].rename_axis("ds").reset_index(),
        n_samples=n_samples,
        seed=seed,
    )
    scales = common.per_series_scale_params(model)

    crps_vals, mae_vals = [], []
    considered_groups = 0
    for g in range(ens.shape[1]):
        series_name = model.groups_.get(g, g)
        if has_series:
            rows = held_out[held_out["series"] == series_name]
        else:
            rows = held_out
        if rows.empty:
            continue
        held_g = (
            rows.assign(ds=pd.to_datetime(rows["ds"]))
            .drop_duplicates("ds")
            .set_index("ds")
            .reindex(common_idx)
        )
        if series_name not in scales:
            continue
        y_min, y_max = scales[series_name]
        y_raw = held_g["y"].to_numpy(dtype=float)
        y = common.scale_y(y_raw, y_min, y_max)
        group_points = 0
        for j in range(ens.shape[2]):
            if not np.isfinite(y[j]):
                continue
            crps_vals.append(crps_ensemble(ens[:, g, j], float(y[j])))
            mae_vals.append(abs(float(np.mean(ens[:, g, j])) - float(y[j])))
            group_points += 1
        if group_points:
            considered_groups += 1
    if not crps_vals:
        return {
            "crps": float("nan"),
            "mae": float("nan"),
            "n_groups": considered_groups,
            "n_points": 0,
        }
    return {
        "crps": float(np.mean(crps_vals)),
        "mae": float(np.mean(mae_vals)),
        "n_groups": int(considered_groups),
        "n_points": int(len(crps_vals)),
    }


def run_ts_cv(
    model_factory,
    train: pd.DataFrame,
    param: str,
    candidates: list[float],
    *,
    fit_kwargs: dict,
    n_initial_frac: float = 0.6,
    step: int = 7,
    horizon: int = 14,
    n_samples: int = 150,
    seed: int = 42,
    progressbar: bool = False,
    name_fn=None,
) -> pd.DataFrame:
    """Leave-future-out CRPS comparison of candidate values.

    Parameters
    ----------
    model_factory : callable
        ``model_factory(**{param: value}) -> TimeSeriesModel``.
    train : pd.DataFrame
        Training window only (columns ``ds``, ``y``, optionally ``series``).
    param : str
        Hyperparameter name.
    candidates : list[float]
        Candidate values.
    fit_kwargs : dict
        Forwarded to ``model.fit``; must include ``method`` (ADVI for speed).
    n_initial_frac : float
        Fraction of the training window in the first fold's training block.
    step : int
        Observations added per fold.
    horizon : int
        Held-out horizon per fold (in observations).
    n_samples : int
        Posterior draws propagated per fold.

    Returns
    -------
    pd.DataFrame
        One row per candidate: ``[param, crps, mae, n_folds, wall_time_s]``.
    """
    name_fn = name_fn or (lambda p, v: f"{p}={v}")
    n_initial = max(10, int(pd.to_datetime(train["ds"]).nunique() * n_initial_frac))
    folds = expanding_folds(train, n_initial, step, horizon)
    if not folds:
        raise ValueError(
            f"training window of {len(train)} obs is too short for folds "
            f"(n_initial={n_initial}, horizon={horizon})"
        )
    freq = "B" if pd.Series(train["ds"]).diff().dropna().dt.days.median() < 7 else "D"

    rows = []
    for value in candidates:
        name = name_fn(param, value)
        crps_list, mae_list = [], []
        import time

        t0 = time.perf_counter()
        for train_block, held_out in folds:
            model = model_factory(**{param: value})
            kwargs = dict(fit_kwargs)
            kwargs.setdefault("random_seed", seed)
            kwargs.setdefault("progressbar", progressbar)
            model.fit(train_block, **kwargs)
            score = score_fold(
                model, held_out, n_samples=n_samples, seed=seed, freq=freq
            )
            if np.isfinite(score["crps"]):
                crps_list.append(score["crps"])
                mae_list.append(score["mae"])
        wall = time.perf_counter() - t0
        rows.append(
            {
                "name": name,
                param: value,
                "crps": float(np.mean(crps_list)) if crps_list else float("nan"),
                "mae": float(np.mean(mae_list)) if mae_list else float("nan"),
                "n_folds": len(folds),
                "wall_time_s": wall,
            }
        )
    return pd.DataFrame(rows).sort_values("crps").reset_index(drop=True)
