"""``/loop/dataset/{ID}/bayesian_workflow`` — persisted, refit-free appendix evidence.

Runs the Bayesian workflow for the current design's representative context
units: prior predictive checks, prior-scale sensitivity, NUTS convergence
diagnostics, context-only held-out posterior predictive check, and transfer
sanity/prior-moment checks.  Every plot is rendered from persisted arrays/JSON
so it can be regenerated later without refitting.  No target test horizon is
loaded or used.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .adapters import get_adapter
from .common import utc_now
from .model_spec import (
    DesignModelError,
    clone_model,
    describe_model_components,
    parse_design_models,
    scale_component_priors,
)
from .registry import DatasetSpec, REPO_ROOT, get_dataset, min_context_obs, min_train_obs, train_days
from .runtime import (
    CommandError,
    annual_component_raw,
    fit_context_model,
    mcmc_diagnostics_ok,
    save_json,
    save_trace_npz,
    trace_summary,
    training_fit_dataframe,
    training_metrics,
)
from .train_eval import UNITS_BY_SLUG
from .target_transform import normalize_target_transform
from .workflow_state import (
    design_hashes,
    record_stage,
    sha256_file,
    stage_dir,
)


def _context_raw_scale(model) -> tuple[float, float]:
    yp = model.y_scale_params
    if isinstance(yp, dict) and "scaler" not in yp:
        yp = yp[0]
    return float(yp["y_min"]), float(yp["y_max"]) - float(yp["y_min"])


def _ppc_actual_raw(holdout_part: pd.DataFrame) -> np.ndarray:
    """Return held-out actuals in their raw original units.

    ``context_frame`` comes from the data adapter already in original units
    (e.g. degrees C).  Applying the fitted model's maxabs scale here would
    double-scale the actuals and falsely collapse PPC coverage.
    """
    return holdout_part["y"].to_numpy(dtype=float)


def _predict_from_draw(model, future: pd.DataFrame, draw_dict: dict[str, Any]) -> np.ndarray:
    """Evaluate one posterior draw's deterministic mean (scaled, group 0)."""
    pred = model._predict(future[["ds", "t"]].copy(), "mapx", draw_dict, None)
    arr = np.asarray(pred, dtype=float)
    if arr.ndim == 1:
        return arr
    return arr[0]


def _posterior_predictive_samples(
    model,
    holdout_dates: pd.DatetimeIndex,
    *,
    n_draws: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Return raw-unit posterior predictive draws shape (n_draws, n_holdout)."""
    if model.trace is None:
        raise CommandError("context model has no trace for posterior predictive check")
    posterior = model.trace.posterior
    n_chains = int(posterior.sizes["chain"])
    n_saved = int(posterior.sizes["draw"])
    total = n_chains * n_saved
    rng = np.random.default_rng(int(seed))
    n_use = min(int(n_draws), total)
    flat = rng.choice(total, size=n_use, replace=False)
    ds_min = pd.Timestamp(model.t_scale_params["ds_min"])
    ds_max = pd.Timestamp(model.t_scale_params["ds_max"])
    future = pd.DataFrame({"ds": pd.to_datetime(holdout_dates)})
    future["t"] = (future["ds"] - ds_min) / (ds_max - ds_min)
    y_min, scale = _context_raw_scale(model)
    sigma_values = (
        posterior["sigma"].values if "sigma" in posterior.data_vars else None
    )
    noise_rng = np.random.default_rng(int(seed) + 1)
    out = np.empty((n_use, len(future)), dtype=float)
    for j, flat_idx in enumerate(flat):
        ci, di = divmod(int(flat_idx), n_saved)
        draw_dict = {var: posterior[var].values[ci, di] for var in posterior.data_vars}
        mu_scaled = _predict_from_draw(model, future, draw_dict)
        mu_raw = mu_scaled * scale + y_min
        if sigma_values is not None:
            sigma_draw = np.asarray(sigma_values[ci, di], dtype=float)
            sigma_g = float(sigma_draw.reshape(-1)[0]) if sigma_draw.size else 0.0
            out[j] = mu_raw + sigma_g * scale * noise_rng.standard_normal(len(future))
        else:
            out[j] = mu_raw
    return out


def _regenerate_workflow_plots(out_dir: Path) -> list[str]:
    """Render all workflow plots from persisted JSON/NPZ/CSV only (no fitting)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    units = sorted(p.name for p in (out_dir / "data").glob("*_prior_predictive.npz")) if (out_dir / "data").is_dir() else []
    unit_codes = [name[: -len("_prior_predictive.npz")] for name in units]
    for code in unit_codes:
        # Prior predictive plot from saved quantile/sample arrays.
        pp = np.load(out_dir / "data" / f"{code}_prior_predictive.npz", allow_pickle=False)
        dates = pd.to_datetime(pp["ds"])
        fig, ax = plt.subplots(figsize=(14, 4.6))
        ax.fill_between(dates, pp["q05"], pp["q95"], color="#2b6cb0", alpha=0.2, label="prior predictive 5–95%")
        ax.plot(dates, pp["median"], color="#2b6cb0", lw=1.6, label="prior predictive median")
        samples = pp["samples"] if "samples" in pp.files else None
        if samples is not None:
            for row in np.asarray(samples)[:40]:
                ax.plot(dates, row, color="#2b6cb0", lw=0.35, alpha=0.08)
        ax.plot(dates, pp["obs_raw"], color="#c05621", lw=1.2, label="observed context (training)")
        ax.set_title(f"{code} — prior predictive check (context-only; training data)", loc="left", fontsize=10.8)
        ax.set_ylabel(str(pp["context_unit"].item()) if "context_unit" in pp.files else "context units")
        ax.grid(True, alpha=0.22)
        ax.legend(loc="upper left", fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        target = plots_dir / f"prior_predictive_{code}.png"
        fig.savefig(target, dpi=160)
        plt.close(fig)
        written.append(target.relative_to(out_dir).as_posix())

        # Held-out context posterior predictive plot.
        ppc_path = out_dir / "data" / f"{code}_ppc.npz"
        if ppc_path.is_file():
            ppc = np.load(ppc_path, allow_pickle=False)
            d = pd.to_datetime(ppc["ds"])
            fig, ax = plt.subplots(figsize=(14, 4.5))
            ax.fill_between(d, ppc["q025"], ppc["q975"], color="#2b6cb0", alpha=0.25, label="posterior predictive 95%")
            ax.plot(d, ppc["median"], color="#2b6cb0", lw=1.5, label="posterior predictive median")
            ax.plot(d, ppc["actual"], color="#c05621", lw=1.5, label="held-out context truth")
            meta = json.loads((out_dir / "data" / f"{code}_ppc_summary.json").read_text())
            ax.set_title(
                f"{code} — held-out context PPC (last {len(d)} days; coverage95={meta.get('coverage_95', float('nan')):.3f}, MAE={meta.get('mae', float('nan')):.2f})",
                loc="left",
                fontsize=10.5,
            )
            ax.set_ylabel(str(meta.get("context_unit", "context units")))
            ax.grid(True, alpha=0.22)
            ax.legend(loc="upper left", fontsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            fig.tight_layout()
            target = plots_dir / f"ppc_{code}.png"
            fig.savefig(target, dpi=160)
            plt.close(fig)
            written.append(target.relative_to(out_dir).as_posix())

        # Prior sensitivity summary plot.
        sens_path = out_dir / "data" / f"{code}_prior_sensitivity.csv"
        if sens_path.is_file():
            summary = pd.read_csv(sens_path)
            if len(summary):
                fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
                ax0, ax1 = axes
                factors = [str(x) for x in summary["prior_scale_factor"]]
                ax0.bar(factors, summary["posterior_seasonal_amplitude"].to_numpy(dtype=float), color="#2b6cb0")
                ax0.set_title("Posterior seasonal amplitude", loc="left", fontsize=10)
                ax0.set_xlabel("prior scale factor")
                ax0.grid(True, axis="y", alpha=0.2)
                rhat = summary["max_r_hat"].to_numpy(dtype=float) if "max_r_hat" in summary else np.full(len(summary), np.nan)
                ax1.plot(factors, rhat, marker="o", color="#c05621")
                if np.isfinite(rhat).any():
                    ax1.axhline(1.01, color="grey", ls="--", lw=1)
                ax1.set_title("Max R-hat", loc="left", fontsize=10)
                ax1.set_xlabel("prior scale factor")
                ax1.grid(True, alpha=0.2)
                for ax in axes:
                    for side in ("top", "right"):
                        ax.spines[side].set_visible(False)
                fig.suptitle(f"{code} — prior-scale sensitivity (context-only)", fontsize=11)
                fig.tight_layout()
                target = plots_dir / f"prior_sensitivity_{code}.png"
                fig.savefig(target, dpi=160)
                plt.close(fig)
                written.append(target.relative_to(out_dir).as_posix())

        # Convergence summary/trace density plot from saved parameter summaries.
        fit_json = out_dir / "data" / f"{code}_context_fit.json"
        if fit_json.is_file():
            fit_meta = json.loads(fit_json.read_text())
            records = []
            for attempt in fit_meta.get("attempts", []):
                d = attempt.get("mcmc_diagnostics") or {}
                records.append(
                    {
                        "attempt": attempt.get("attempt"),
                        "samples": attempt.get("samples"),
                        "max_r_hat": d.get("max_r_hat"),
                        "min_ess_bulk": d.get("min_ess_bulk"),
                        "min_ess_tail": d.get("min_ess_tail"),
                        "n_divergences": d.get("n_divergences"),
                        "min_bfmi": d.get("min_bfmi"),
                        "n_max_tree_depth_hits": d.get("n_max_tree_depth_hits"),
                        "ok": attempt.get("diagnostics_ok"),
                    }
                )
            if records:
                pd.DataFrame(records).to_csv(out_dir / "data" / f"{code}_convergence.csv", index=False)

        # Transfer prior coefficient moments plot.
        moments_path = out_dir / "data" / f"{code}_transfer_prior_moments.csv"
        if moments_path.is_file():
            moments = pd.read_csv(moments_path)
            if len(moments):
                fig, ax = plt.subplots(figsize=(9, 3.8))
                x = np.arange(len(moments))
                ax.bar(x, moments["mean"], yerr=moments["sd"], capsize=3, color="#2b6cb0", alpha=0.85)
                ax.set_xticks(x)
                ax.set_xticklabels(moments["coefficient"].tolist(), rotation=0)
                ax.axhline(0, color="grey", lw=0.8)
                ax.set_title(f"{code} — transferred prior moments for annual Fourier coefficients", loc="left", fontsize=10.5)
                ax.set_ylabel("posterior mean ± sd (scaled units)")
                ax.grid(True, axis="y", alpha=0.2)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                fig.tight_layout()
                target = plots_dir / f"transfer_prior_{code}.png"
                fig.savefig(target, dpi=160)
                plt.close(fig)
                written.append(target.relative_to(out_dir).as_posix())
    return written


def regenerate_workflow_plots(root: Path | str | None, dataset: DatasetSpec | str) -> list[str]:
    root_path = Path(root) if root is not None else REPO_ROOT
    spec = get_dataset(dataset) if isinstance(dataset, str) else dataset
    out_dir = stage_dir(root_path, spec, "bayesian_workflow")
    if not out_dir.is_dir():
        raise CommandError(f"no bayesian_workflow artifacts for {spec.dataset_id} under {out_dir}")
    return _regenerate_workflow_plots(out_dir)


def run_bayesian_workflow(
    root: Path | str | None,
    dataset: DatasetSpec | str,
    *,
    origin: str | None = None,
    units: list[str] | None = None,
    seed: int = 42,
    prior_predictive_samples: int = 1000,
    sensitivity_factors: tuple[float, ...] = (0.5, 1.0, 2.0),
    holdout_days: int = 91,
) -> tuple[str, dict[str, Any]]:
    root_path = Path(root) if root is not None else REPO_ROOT
    spec = get_dataset(dataset) if isinstance(dataset, str) else dataset
    adapter = get_adapter(root_path, spec)
    target_transform = normalize_target_transform(getattr(adapter, "target_transform", "none"))
    if not getattr(adapter, "implemented", False):
        raise NotImplementedError(
            f"the data/fitting adapter for {spec.dataset_id} ({spec.slug}) is not implemented in this checkout yet"
        )
    design_path = spec.design_path(root_path)
    if not design_path.is_file():
        raise CommandError(f"design proposal missing: {spec.design_relpath}")
    try:
        context_template, target_template = parse_design_models(design_path)
    except DesignModelError as exc:
        raise CommandError(f"cannot parse model code blocks from {spec.design_relpath}: {exc}") from exc
    hashes = design_hashes(root_path, spec)
    out_dir = stage_dir(root_path, spec, "bayesian_workflow")
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    if origin is None:
        if not spec.default_t1_origins:
            raise CommandError(f"no default origin for {spec.dataset_id}")
        origin = spec.default_t1_origins[0]
    origin_ts = pd.Timestamp(origin)
    cutoff = origin_ts - pd.Timedelta(days=1)
    context_unit, target_unit = UNITS_BY_SLUG.get(spec.slug, ("context units", "target units"))
    started = time.perf_counter()

    record_stage(
        root_path,
        spec,
        "bayesian_workflow",
        status="running",
        design_hashes=hashes,
        summary=f"Bayesian workflow at origin {origin_ts.date()}",
    )
    try:
        targets, sources = adapter.load_training_targets(
            origin_ts, train_days=train_days(spec), units=list(units) if units else None
        )
        eligible, excluded = adapter.unit_eligibility(targets, min_train_days=min_train_obs(spec))
        requested = list(units) if units else list(spec.default_representative_units)
        selected = [u for u in requested if u in eligible]
        for code in sorted(eligible):
            if len(selected) >= 2:
                break
            if code not in selected:
                selected.append(code)
        if not selected:
            raise CommandError(
                f"no eligible context units at origin {origin_ts.date()}: {excluded}"
            )
        # Target training truth is not needed beyond its dates/keys; we only
        # need the context, but confirm target adapter path is available.
        del targets

        workflow_summary: dict[str, Any] = {
            "schema": "vangja-next-bayesian-workflow/1",
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "origin": origin_ts.strftime("%Y-%m-%d"),
            "target_truth_used": False,
            "test_truth_used": False,
            "target_transform": target_transform,
            "selected_units": selected,
            "excluded_units": excluded,
            "context_unit": context_unit,
            "target_unit": target_unit,
            "design_hashes": hashes,
            "context_model_components": describe_model_components(context_template),
            "target_model_components": describe_model_components(target_template),
            "stage2_includes_context_group": True,
            "core_comparators": [
                "Vangja with transfer and hierarchical pooling",
                "Vangja with transfer only",
                "Hierarchical Vangja without transfer",
                "Target-only Vangja without transfer",
                "Full-history reference",
            ],
            "prior_scale_factors": list(sensitivity_factors),
            "prior_predictive_samples": int(prior_predictive_samples),
            "holdout_days": int(holdout_days),
            "units": {},
            "created_at": utc_now(),
        }

        for code in selected:
            print(f"[bayesian_workflow] {spec.dataset_id}: context workflow for {code}", flush=True)
            context_frame = adapter.load_context(code, origin_ts)
            if context_frame.empty or pd.Timestamp(context_frame["ds"].max()) > cutoff:
                raise CommandError("context frame missing or beyond cutoff")
            if len(context_frame) < min_context_obs(spec):
                raise CommandError(f"context_n={len(context_frame)} (<{min_context_obs(spec)})")
            fit_result = fit_context_model(context_template, context_frame, seed=seed)
            model = fit_result.model
            trace_info = save_trace_npz(
                model, data_dir / f"{code}_context_trace_posterior.npz"
            )
            fit_meta = {
                "attempts": fit_result.attempts,
                "diagnostics_ok": fit_result.diagnostics_ok,
                "diagnostics_reason": fit_result.diagnostics_reason,
                "trace": trace_info,
                "params_summary": trace_summary(model),
            }
            save_json(data_dir / f"{code}_context_fit.json", fit_meta)

            # In-sample context fit diagnostic (training context only).
            fit_frame = training_fit_dataframe(model)
            fit_metrics = training_metrics(fit_frame)
            ctx_fit_metrics = fit_metrics.iloc[0].to_dict() if not fit_metrics.empty else {}
            ctx_fit_metrics.pop("series", None)

            # ---- Prior predictive (>=1000 draws by default) ----
            pp = model.sample_prior_predictive(
                samples=int(prior_predictive_samples), random_seed=int(seed)
            )
            pp_obs = np.asarray(pp.prior_predictive["obs"].values, dtype=float)
            pp_draws = pp_obs.reshape(-1, pp_obs.shape[-1])
            y_min, scale = _context_raw_scale(model)
            pp_draws_raw = pp_draws * scale + y_min
            obs_scaled = model.data["y"].to_numpy(dtype=float)
            obs_raw = obs_scaled * scale + y_min
            pp_median = np.median(pp_draws_raw, axis=0)
            pp_q05 = np.percentile(pp_draws_raw, 5, axis=0)
            pp_q95 = np.percentile(pp_draws_raw, 95, axis=0)
            coverage_obs_range = float(
                np.mean((pp_draws_raw >= obs_raw.min()) & (pp_draws_raw <= obs_raw.max()))
            )
            pp_summary = {
                "unit": code,
                "n_draws": int(pp_draws_raw.shape[0]),
                "n_obs": int(pp_draws_raw.shape[1]),
                "coverage_within_observed_range": coverage_obs_range,
                "prior_median_of_obs_median": float(np.median(pp_draws_raw)),
                "prior_q05_of_obs_median": float(np.percentile(pp_draws_raw, 5)),
                "prior_q95_of_obs_median": float(np.percentile(pp_draws_raw, 95)),
                "observed_min": float(obs_raw.min()),
                "observed_max": float(obs_raw.max()),
                "context_unit": context_unit,
                "seed": int(seed),
            }
            save_json(data_dir / f"{code}_prior_predictive_summary.json", pp_summary)
            dates_iso = model.data["ds"].dt.strftime("%Y-%m-%d").tolist()
            samples_for_plot = pp_draws_raw[: min(100, len(pp_draws_raw)), :]
            np.savez_compressed(
                data_dir / f"{code}_prior_predictive.npz",
                ds=np.asarray(dates_iso),
                obs_raw=obs_raw,
                median=pp_median,
                q05=pp_q05,
                q95=pp_q95,
                samples=samples_for_plot,
                context_unit=np.asarray(context_unit),
            )

            # ---- Prior-scale sensitivity ----
            sensitivity_rows: list[dict[str, Any]] = []
            factor_models: dict[str, Any] = {}
            grid_dates = pd.date_range(
                f"{pd.Timestamp(context_frame['ds'].max()).year}-01-01",
                f"{pd.Timestamp(context_frame['ds'].max()).year}-12-31",
                freq="D",
            )
            for factor in sensitivity_factors:
                if float(factor) == 1.0:
                    fac_model = model
                    fac_fit = fit_result
                    changed: dict[str, float] = {"baseline": 1.0}
                else:
                    scaled_template = clone_model(context_template)
                    changed = scale_component_priors(scaled_template, float(factor))
                    fac_fit = fit_context_model(scaled_template, context_frame, seed=seed)
                    fac_model = fac_fit.model
                curve, meta = annual_component_raw(
                    fac_model, grid_dates, group_code=0, is_context=True
                )
                diag = fac_fit.model.fit_info.get("mcmc_diagnostics", {})
                sensitivity_rows.append(
                    {
                        "unit": code,
                        "prior_scale_factor": float(factor),
                        "changed_priors": json.dumps(changed, sort_keys=True),
                        "posterior_seasonal_amplitude": float(meta["amplitude"]),
                        "posterior_peak_date": meta["peak_date"],
                        "posterior_trough_date": meta["trough_date"],
                        "posterior_seasonal_mean": float(np.mean(curve)),
                        "diagnostics_ok": bool(fac_fit.diagnostics_ok),
                        "diagnostics_reason": fac_fit.diagnostics_reason,
                        "max_r_hat": diag.get("max_r_hat"),
                        "min_ess_bulk": diag.get("min_ess_bulk"),
                        "min_ess_tail": diag.get("min_ess_tail"),
                        "n_divergences": diag.get("n_divergences"),
                        "min_bfmi": diag.get("min_bfmi"),
                        "samples": int(fac_fit.attempts[-1]["samples"]),
                        "tune": int(fac_fit.attempts[-1]["tune"]),
                    }
                )
                factor_models[str(factor)] = fac_model
            sens_df = pd.DataFrame(sensitivity_rows)
            sens_df.drop(columns=["changed_priors"]).to_csv(
                data_dir / f"{code}_prior_sensitivity.csv", index=False
            )
            save_json(
                data_dir / f"{code}_prior_sensitivity.json",
                {"unit": code, "factors": sensitivity_rows},
            )

            # ---- Context-only held-out posterior predictive check ----
            holdout_steps = int(holdout_days) if spec.freq_alias == "D" else max(8, int(round(int(holdout_days) / 7)))
            holdout_n = min(holdout_steps, max(1, len(context_frame) // 4))
            train_part = context_frame.iloc[:-holdout_n].copy()
            holdout_part = context_frame.iloc[-holdout_n:].copy()
            ppc_fit = fit_context_model(context_template, train_part, seed=seed)
            ppc_model = ppc_fit.model
            holdout_dates = pd.DatetimeIndex(pd.to_datetime(holdout_part["ds"]))
            ppc_draws = _posterior_predictive_samples(
                ppc_model, holdout_dates, n_draws=200, seed=seed
            )
            actual = _ppc_actual_raw(holdout_part)
            q025 = np.percentile(ppc_draws, 2.5, axis=0)
            q975 = np.percentile(ppc_draws, 97.5, axis=0)
            q50 = np.median(ppc_draws, axis=0)
            coverage95 = float(np.mean((actual >= q025) & (actual <= q975)))
            ppc_summary = {
                "unit": code,
                "n_holdout": int(holdout_n),
                "holdout_start": holdout_dates[0].strftime("%Y-%m-%d"),
                "holdout_end": holdout_dates[-1].strftime("%Y-%m-%d"),
                "n_draws": int(ppc_draws.shape[0]),
                "coverage_95": coverage95,
                "mean_interval_width_95": float(np.mean(q975 - q025)),
                "mae_median": float(np.mean(np.abs(actual - q50))),
                "rmse_median": float(np.sqrt(np.mean((actual - q50) ** 2))),
                "diagnostics_ok": bool(ppc_fit.diagnostics_ok),
                "diagnostics_reason": ppc_fit.diagnostics_reason,
                "context_unit": context_unit,
            }
            save_json(data_dir / f"{code}_ppc_summary.json", ppc_summary)
            np.savez_compressed(
                data_dir / f"{code}_ppc.npz",
                ds=np.asarray(list(holdout_dates.strftime("%Y-%m-%d")), dtype="U10"),
                actual=actual,
                median=q50,
                q025=q025,
                q975=q975,
                samples=ppc_draws[: min(200, len(ppc_draws)), :],
            )
            ppc_fit_meta = {
                "attempts": ppc_fit.attempts,
                "diagnostics_ok": ppc_fit.diagnostics_ok,
                "diagnostics_reason": ppc_fit.diagnostics_reason,
                "holdout_start": holdout_dates[0].strftime("%Y-%m-%d"),
                "holdout_end": holdout_dates[-1].strftime("%Y-%m-%d"),
            }
            save_json(data_dir / f"{code}_ppc_fit.json", ppc_fit_meta)

            # ---- Transfer sanity / prior moments from context posterior ----
            target_for_sanity = clone_model(target_template)
            target_for_sanity._assign_model_idx({})
            required_vars = target_for_sanity._get_prior_var_names()
            available = sorted(model.trace.posterior.data_vars)
            transfer_summary: dict[str, Any]
            try:
                priors, prior_summary = target_for_sanity.transfer_prior(model.trace)
                transfer_summary = {
                    "unit": code,
                    "required_prior_vars": required_vars,
                    "available_context_posterior_vars": available,
                    "mapping": prior_summary.get("mapping", {}),
                    "declared": prior_summary.get("declared", []),
                    "dropped": prior_summary.get("dropped", []),
                    "n_draws": prior_summary.get("n_draws"),
                    "finite": prior_summary.get("finite"),
                    "source_draws_sha256": prior_summary.get("source_draws_sha256"),
                    "joint": prior_summary.get("joint"),
                    "variables": prior_summary.get("variables", {}),
                }
                # Save coefficient moment CSV/arrays for plots and appendix.
                moment_rows: list[dict[str, Any]] = []
                for var, info in prior_summary.get("variables", {}).items():
                    means = info.get("mean") or []
                    sds = info.get("sd") or []
                    if isinstance(means, (int, float)):
                        means = [means]
                    if isinstance(sds, (int, float)):
                        sds = [sds]
                    for idx, (mu, sd) in enumerate(zip(means, sds)):
                        moment_rows.append(
                            {
                                "unit": code,
                                "variable": var,
                                "coefficient": f"{var}[{idx}]",
                                "mean": float(mu),
                                "sd": float(sd),
                            }
                        )
                if moment_rows:
                    pd.DataFrame(moment_rows).to_csv(
                        data_dir / f"{code}_transfer_prior_moments.csv", index=False
                    )
                    # Coefficient plot uses the same moment CSV.
                    # (generated by _regenerate_workflow_plots after saving)
                # Save compact JSON without huge covariance matrices (also keep
                # full prior summary separately for methodology/no-refit use).
                save_json(data_dir / f"{code}_transfer_prior_full.json", prior_summary)
                save_json(data_dir / f"{code}_transfer_sanity.json", transfer_summary)
                transfer_ok = bool(prior_summary.get("mapping")) and not prior_summary.get("dropped")
            except Exception as exc:
                transfer_ok = False
                save_json(
                    data_dir / f"{code}_transfer_sanity.json",
                    {
                        "unit": code,
                        "required_prior_vars": required_vars,
                        "available_context_posterior_vars": available,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                transfer_summary = {"unit": code, "error": f"{type(exc).__name__}: {exc}"}

            workflow_summary["units"][code] = {
                "context_fit_metrics": ctx_fit_metrics,
                "context_convergence": {
                    "diagnostics_ok": fit_result.diagnostics_ok,
                    "diagnostics_reason": fit_result.diagnostics_reason,
                    "attempts": fit_result.attempts,
                    "trace": trace_info,
                },
                "prior_predictive": pp_summary,
                "prior_sensitivity": sensitivity_rows,
                "context_ppc": ppc_summary,
                "context_ppc_convergence": {
                    "diagnostics_ok": ppc_fit.diagnostics_ok,
                    "diagnostics_reason": ppc_fit.diagnostics_reason,
                },
                "transfer_sanity": {
                    "ok": transfer_ok,
                    "required_prior_vars": required_vars,
                    "mapping": transfer_summary.get("mapping", {}) if isinstance(transfer_summary, dict) else {},
                    "dropped": transfer_summary.get("dropped", []) if isinstance(transfer_summary, dict) else [],
                    "error": transfer_summary.get("error") if isinstance(transfer_summary, dict) else None,
                    "source_draws_sha256": transfer_summary.get("source_draws_sha256") if isinstance(transfer_summary, dict) else None,
                },
            }

        # Render every plot from persisted data only (same code later replottable).
        plots = _regenerate_workflow_plots(out_dir)
        workflow_summary["plots"] = plots
        workflow_summary["elapsed_s"] = time.perf_counter() - started
        save_json(out_dir / "summary.json", workflow_summary)

        files: dict[str, str] = {}
        for path in sorted(out_dir.rglob("*")):
            if path.is_file() and path.name not in {"manifest.json"}:
                files[path.relative_to(root_path).as_posix()] = sha256_file(path)
        manifest = {
            "schema": "vangja-next-bayesian-workflow-manifest/1",
            "command": "bayesian_workflow",
            "created_at": utc_now(),
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "origin": origin_ts.strftime("%Y-%m-%d"),
            "design_hashes": hashes,
            "target_truth_used": False,
            "test_truth_used": False,
            "target_transform": target_transform,
            "replot_function": "next_loop.bayesian_workflow.regenerate_workflow_plots",
            "files": files,
        }
        save_json(out_dir / "manifest.json", manifest)
        record_stage(
            root_path,
            spec,
            "bayesian_workflow",
            status="done",
            summary=(
                f"Bayesian workflow persisted for {len(selected)} representative context unit(s) "
                f"at origin {origin_ts.date()}; plots replottable without refitting"
            ),
            artifacts={
                "summary": (out_dir / "summary.json").relative_to(root_path).as_posix(),
                "manifest": (out_dir / "manifest.json").relative_to(root_path).as_posix(),
                "plots_dir": plots_dir.relative_to(root_path).as_posix(),
            },
            design_hashes=hashes,
        )
        lines = [
            f"bayesian_workflow complete — {spec.dataset_id} ({spec.slug})",
            f"origin: {origin_ts.date()} | context-only workflow; no target/test truth used",
            f"selected units: {', '.join(selected)} | excluded (screened): {len(excluded)}",
            "",
        ]
        for code in selected:
            rec = workflow_summary["units"][code]
            lines.append(f"## {code}")
            lines.append(
                f"- context convergence: ok={rec['context_convergence']['diagnostics_ok']} "
                f"({rec['context_convergence']['diagnostics_reason']})"
            )
            pp = rec["prior_predictive"]
            lines.append(
                f"- prior predictive: {pp['n_draws']} draws; coverage within observed range="
                f"{pp['coverage_within_observed_range']:.3f}"
            )
            sens = rec["prior_sensitivity"]
            lines.append(
                "- prior-scale sensitivity (0.5×/1×/2×) posterior annual amplitudes: "
                + ", ".join(
                    f"{r['prior_scale_factor']}×={r['posterior_seasonal_amplitude']:.2f}"
                    for r in sens
                )
            )
            ppc = rec["context_ppc"]
            lines.append(
                f"- context holdout PPC ({ppc['holdout_start']}..{ppc['holdout_end']}): "
                f"coverage95={ppc['coverage_95']:.3f}, MAE={ppc['mae_median']:.2f}, "
                f"convergence_ok={ppc['diagnostics_ok']}"
            )
            ts = rec["transfer_sanity"]
            lines.append(
                f"- transfer sanity: ok={ts['ok']}, mapping={ts['mapping']}, dropped={ts['dropped']}"
            )
            lines.append("")
        lines.append(
            "Stage-2 model: joint hierarchical partial pooling over the long context group and the short target group(s), with the Stage-1 posterior transferred as prior."
        )
        lines.append("")
        lines.append(f"Artifacts: {out_dir.relative_to(root_path)} (all plots replottable from data/ with no refit)")
        return "\n".join(lines) + "\n", workflow_summary
    except Exception as exc:
        record_stage(
            root_path,
            spec,
            "bayesian_workflow",
            status="failed",
            summary="Bayesian workflow failed",
            error=f"{type(exc).__name__}: {exc}",
            design_hashes=hashes,
        )
        if isinstance(exc, (CommandError, NotImplementedError, FileNotFoundError, KeyError)):
            raise
        raise CommandError(f"bayesian_workflow failed: {type(exc).__name__}: {exc}") from exc


__all__ = [
    "run_bayesian_workflow",
    "regenerate_workflow_plots",
    "_regenerate_workflow_plots",
]
