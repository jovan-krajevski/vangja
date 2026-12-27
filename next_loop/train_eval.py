"""``/loop/dataset/{ID}/train_eval`` — training-only model inspection.

Fits the current proposed design on long context + short *training* windows
only, produces the three-panel context/target plots, in-sample fit and
seasonality-transfer plots, and no-test-truth future prediction plots.  Test
truth is never loaded by the OPSD adapter's training-only path.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .adapters import get_adapter
from .common import utc_now, write_text_atomic
from .model_spec import (
    DesignModelError,
    clone_model,
    describe_model_components,
    parse_design_models,
)
from .plots import (
    no_truth_forecast_frame,
    plot_no_truth_forecast,
    plot_seasonality_transfer,
    plot_three_panel,
    plot_train_fit,
)
from .registry import DatasetSpec, REPO_ROOT, get_dataset, min_context_obs, min_train_obs, train_days
from .runtime import (
    CommandError,
    fit_context_model,
    fit_target_map,
    map_approx_json,
    map_params_summary,
    predict_scaled,
    save_json,
    save_trace_npz,
    trace_summary,
    training_fit_dataframe,
    training_metrics,
)
from .target_transform import (
    inverse_fit_frame,
    inverse_forecast_frame,
    normalize_target_transform,
    transform_target_frame,
    update_forecast_summary_after_inverse,
)
from .workflow_state import (
    design_hashes,
    record_stage,
    sha256_file,
    stage_dir,
    state_with_approval,
)

UNITS_BY_SLUG: dict[str, tuple[str, str]] = {
    "opsd_load": ("°C", "MW"),
    "melbourne_pedestrian": ("°C", "pedestrian count"),
    "epa_ozone": ("°C", "ppm MDA8"),
    "eurostat_mortality": ("weekly deaths", "weekly deaths"),
    "monash_solar": ("kWh/m²/day", "kWh/day"),
    "buildingsbench": ("°C", "kWh"),
    "bike_share": ("°C", "daily rides"),
    "camels_streamflow": ("mm/day", "mm/day"),
    "smart_home": ("°C", "kW"),
}


def horizon_steps(label: str) -> int:
    match = re.search(r"(\d+)", str(label))
    if not match:
        raise CommandError(f"cannot parse horizon length from {label!r}")
    return int(match.group(1))


def _single_series_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    m = training_metrics(frame)
    if m.empty:
        return {}
    row = m.iloc[0].to_dict()
    row.pop("series", None)
    return row


def _fit_context_for_unit(
    context_template,
    context_frame: pd.DataFrame,
    *,
    code: str,
    seed: int,
    context_plots_dir: Path,
    fit_artifacts_dir: Path,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    result = fit_context_model(context_template, context_frame, seed=seed)
    model = result.model
    fit_dir = fit_artifacts_dir / code
    fit_dir.mkdir(parents=True, exist_ok=True)
    trace_info = save_trace_npz(model, fit_dir / "context_trace_posterior.npz")
    summary = trace_summary(model)
    fit_info = {
        "fit_info": model.fit_info,
        "attempts": result.attempts,
        "diagnostics_ok": result.diagnostics_ok,
        "diagnostics_reason": result.diagnostics_reason,
        "trace": trace_info,
        "params_summary": summary,
    }
    save_json(fit_dir / "context_fit.json", fit_info)
    fit_frame = training_fit_dataframe(model)
    metrics = training_metrics(fit_frame)
    context_metrics = metrics.iloc[0].to_dict() if not metrics.empty else {}
    context_metrics.pop("series", None)
    context_metrics["context_convergence_ok"] = bool(result.diagnostics_ok)
    context_metrics["context_diagnostics_reason"] = result.diagnostics_reason
    context_metrics["context_samples"] = int(result.attempts[-1]["samples"])
    context_metrics["context_tune"] = int(result.attempts[-1]["tune"])
    return model, context_metrics, {
        "fit_info": fit_info,
        "context_frame": context_frame,
        "trace_info": trace_info,
    }


def run_train_eval(
    root: Path | str | None,
    dataset: DatasetSpec | str,
    *,
    origin: str | None = None,
    units: list[str] | None = None,
    seed: int = 42,
    progressbar: bool = False,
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
    out_dir = stage_dir(root_path, spec, "train_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    fit_dir = out_dir / "fit_artifacts"
    fit_dir.mkdir(parents=True, exist_ok=True)

    if origin is None:
        if spec.default_t1_origins:
            origin = spec.default_t1_origins[0]
        else:
            raise CommandError(
                f"no default training origin is defined for {spec.dataset_id}; "
                "specify the approved training origin in the design/registry"
            )
    origin_ts = pd.Timestamp(origin)
    cutoff = origin_ts - pd.Timedelta(days=1)

    started = time.perf_counter()
    record_stage(
        root_path,
        spec,
        "train_eval",
        status="running",
        design_hashes=hashes,
        summary=f"training-only inspection at origin {origin_ts.date()}",
    )
    try:
        # OPSD/local-pair adapter path.  Requesting an explicit unit list lets
        # us avoid loading any target columns not needed for inspection.
        requested = list(units) if units else list(spec.default_representative_units)
        # Load once: explicit units if requested, otherwise the full training
        # panel so an ineligible preferred unit can fall back deterministically.
        all_targets, all_sources = adapter.load_training_targets(
            origin_ts,
            train_days=train_days(spec),
            units=requested if units else None,
        )
        if not requested:
            if getattr(adapter, "shared_context", False):
                # A shared-context panel needs every eligible short series in
                # one joint fit; the shared context is loaded once below.
                requested = sorted(all_targets)
            else:
                # Local long–short pairs are fitted independently: for a
                # training-only inspection, fall back to the first two
                # deterministically eligible units rather than fitting the
                # whole panel as hundreds of separate NUTS runs.
                requested = []
        # If a preferred representative unit is absent/too short, fall back to
        # deterministic eligible units and record the exclusion.
        eligible_all, excluded_all = adapter.unit_eligibility(all_targets, min_train_days=min_train_obs(spec))
        selected = [u for u in requested if u in eligible_all]
        for code in requested:
            if code not in selected and code not in excluded_all:
                excluded_all[code] = "no OPSD load column"
        for code in sorted(eligible_all):
            if len(selected) >= 2:
                break
            if code not in selected:
                selected.append(code)
        if not selected:
            raise CommandError(
                f"no eligible target units in the training window ending {cutoff.date()}; "
                f"exclusions: {excluded_all}"
            )
        # Keep only selected target/context frames; target frames are strictly
        # <= origin-1 by adapter construction.
        for code in selected:
            frame = all_targets[code]
            if not frame.empty and pd.Timestamp(frame["ds"].max()) > cutoff:
                raise CommandError(
                    f"training-only guard failed: {code} has target rows after {cutoff.date()}"
                )

        ctx_metrics: list[dict[str, Any]] = []
        target_metrics: list[dict[str, Any]] = []
        prediction_frames: list[pd.DataFrame] = []
        seasonality_summaries: list[dict[str, Any]] = []
        seasonality_curves: list[pd.DataFrame] = []
        forecast_rows: list[pd.DataFrame] = []
        forecast_summaries: list[dict[str, Any]] = []
        per_unit: dict[str, Any] = {}
        target_unit = UNITS_BY_SLUG.get(spec.slug, ("context", "target"))[1]
        context_unit = UNITS_BY_SLUG.get(spec.slug, ("context", "target"))[0]
        seasonality_target_unit = f"log1p {target_unit}" if target_transform == "log1p" else target_unit

        if getattr(adapter, "shared_context", False):
            # Shared-context datasets fit ONE context model and ONE joint target
            # panel with partial pooling across all selected short series.
            code0 = selected[0]
            context_frame = adapter.load_context(code0, origin_ts)
            if len(context_frame) < min_context_obs(spec):
                raise CommandError(f"context_n={len(context_frame)} (<{min_context_obs(spec)})")
            context_model, c_metrics, c_extra = _fit_context_for_unit(
                context_template,
                context_frame,
                code="shared",
                seed=seed,
                context_plots_dir=plots_dir,
                fit_artifacts_dir=fit_dir,
            )
            c_metrics["series"] = "shared"
            c_metrics["unit"] = "shared"
            ctx_metrics.append(c_metrics)
            panel_parts = []
            selected_frames = {}
            for code in selected:
                frame = all_targets[code].copy()
                if frame.empty:
                    continue
                if pd.Timestamp(frame["ds"].max()) > cutoff:
                    raise CommandError(f"training-only guard failed: {code} has target rows after {cutoff.date()}")
                selected_frames[code] = frame
                fit_unit_frame = transform_target_frame(frame, target_transform)
                panel_parts.append(fit_unit_frame.assign(series=code))
            if not panel_parts:
                raise CommandError("no target frames available for shared panel fit")
            panel_frame = pd.concat(panel_parts, ignore_index=True).sort_values(["series", "ds"]).reset_index(drop=True)
            t_start = time.perf_counter()
            context_for_target = transform_target_frame(context_frame[["ds", "y"]].copy(), target_transform)
            target_model = fit_target_map(
                target_template,
                panel_frame,
                context_model=context_model,
                context_frame=context_for_target,
                include_context_group=True,
                use_transfer=True,
                seed=seed,
                progressbar=False,
            )
            target_fit_s = time.perf_counter() - t_start
            fit_frame_all = training_fit_dataframe(target_model)
            panel_fit_dir = fit_dir / "shared_panel"
            panel_fit_dir.mkdir(parents=True, exist_ok=True)
            save_json(
                panel_fit_dir / "target_fit.json",
                {
                    "fit_info": target_model.fit_info,
                    "map_approx": map_approx_json(target_model),
                    "map_summary": map_params_summary(target_model),
                    "components": describe_model_components(target_model).splitlines(),
                    "model_str": str(target_model),
                    "groups": {str(k): str(v) for k, v in getattr(target_model, "groups_", {}).items()},
                },
            )
            for idx, code in enumerate(selected, start=1):
                if code not in selected_frames:
                    excluded_all[code] = "no target rows in training window"
                    continue
                target_frame = selected_frames[code]
                train_start = target_frame["ds"].min()
                train_end = target_frame["ds"].max()
                fit_frame = fit_frame_all[fit_frame_all["series"].astype(str) == str(code)].copy()
                fit_frame = inverse_fit_frame(fit_frame, target_transform)
                t_metrics = _single_series_metrics(fit_frame)
                t_metrics.update(
                    {
                        "series": code,
                        "unit": code,
                        "context_source": "shared_context",
                        "n_target_train": int(len(target_frame)),
                        "target_train_start": train_start.strftime("%Y-%m-%d"),
                        "target_train_end": train_end.strftime("%Y-%m-%d"),
                        "target_fit_seconds": target_fit_s / max(1, len(selected)),
                    }
                )
                target_metrics.append(t_metrics)
                prediction_frames.append(fit_frame.assign(unit=code))
                fit_unit_dir = fit_dir / code
                fit_unit_dir.mkdir(parents=True, exist_ok=True)
                save_json(
                    fit_unit_dir / "target_fit.json",
                    {
                        "fit_info": target_model.fit_info,
                        "map_approx": map_approx_json(target_model),
                        "map_summary": map_params_summary(target_model),
                        "components": describe_model_components(target_model).splitlines(),
                        "model_str": str(target_model),
                        "groups": {str(k): str(v) for k, v in getattr(target_model, "groups_", {}).items()},
                    },
                )
                three_meta = plot_three_panel(
                    context=context_frame,
                    target=target_frame,
                    origin=origin_ts,
                    unit_label=code,
                    context_label=spec.context,
                    target_label=spec.target,
                    output=plots_dir / f"three_panel_{code}_{origin_ts.date()}.png",
                    context_unit=context_unit,
                    target_unit=target_unit,
                )
                train_fit_path = plot_train_fit(
                    fit_frame=fit_frame,
                    unit_label=code,
                    metrics=t_metrics,
                    output=plots_dir / f"train_fit_{code}_{origin_ts.date()}.png",
                    target_unit=target_unit,
                )
                grid_year = pd.Timestamp(train_end).year
                grid_dates = pd.date_range(f"{grid_year}-01-01", f"{grid_year}-12-31", freq="D")
                from .run_experiment import _group_code_for_series
                gcode = _group_code_for_series(target_model, code)
                season_summary, season_curve = plot_seasonality_transfer(
                    context_model=context_model,
                    target_model=target_model,
                    unit_label=code,
                    grid_dates=grid_dates,
                    output=plots_dir / f"seasonality_transfer_{code}_{origin_ts.date()}.png",
                    context_unit=context_unit,
                    target_unit=seasonality_target_unit,
                    group_code=gcode,
                    context_group_code=0,
                )
                season_summary["origin"] = origin_ts.strftime("%Y-%m-%d")
                seasonality_summaries.append(season_summary)
                seasonality_curves.append(season_curve)
                no_truth_unit_summary = {}
                for hkey in ("T1", "T2"):
                    hlabel = spec.horizons.get(hkey)
                    if not hlabel:
                        continue
                    steps = horizon_steps(hlabel)
                    forecast_df, fsummary = no_truth_forecast_frame(
                        target_model,
                        origin=origin_ts,
                        horizon=steps,
                        freq=spec.freq_alias,
                        group_code=gcode,
                    )
                    if target_transform != "none":
                        forecast_df = inverse_forecast_frame(forecast_df, target_transform)
                        fsummary = update_forecast_summary_after_inverse(fsummary, forecast_df, target_transform)
                    fsummary.update({"unit": code, "horizon_key": hkey, "horizon_label": hlabel})
                    fcsv = out_dir / f"forecast_{code}_{hkey}_{steps}_no_truth.csv"
                    forecast_df.to_csv(fcsv, index=False)
                    fsummary["csv"] = fcsv.relative_to(root_path).as_posix()
                    fsummary["plot"] = plot_no_truth_forecast(
                        forecast=forecast_df,
                        summary=fsummary,
                        unit_label=code,
                        horizon_label=f"{hkey} ({steps} steps)",
                        output=plots_dir / f"forecast_{code}_{hkey}_{steps}_no_truth.png",
                        target_unit=target_unit,
                        annual_secondary=(target_transform == "log1p"),
                        annual_label="annual log1p component" if target_transform == "log1p" else "annual seasonal component",
                    )
                    fsummary["plot"] = str(Path(fsummary["plot"]).relative_to(root_path)) if Path(fsummary["plot"]).is_relative_to(root_path) else fsummary["plot"]
                    forecast_rows.append(forecast_df.assign(unit=code, horizon_key=hkey, horizon_steps=steps))
                    forecast_summaries.append(fsummary)
                    no_truth_unit_summary[hkey] = fsummary
                per_unit[code] = {
                    "three_panel": {
                        **three_meta,
                        "path": str(Path(three_meta["path"]).relative_to(root_path))
                        if Path(three_meta["path"]).is_relative_to(root_path)
                        else three_meta["path"],
                    },
                    "train_fit_plot": str(Path(train_fit_path).relative_to(root_path))
                    if Path(train_fit_path).is_relative_to(root_path)
                    else train_fit_path,
                    "seasonality_transfer": season_summary,
                    "no_truth_forecasts": no_truth_unit_summary,
                    "target_training_metrics": t_metrics,
                    "context_training_metrics": c_metrics,
                }
                print(
                    f"[train_eval] {code}: context R2={c_metrics.get('train_r2', float('nan')):.3f} "
                    f"target train R2={t_metrics.get('train_r2', float('nan')):.3f} "
                    f"MAE={t_metrics.get('train_mae', float('nan')):.1f} {target_unit} "
                    f"({target_fit_s:.2f}s target MAP)",
                    flush=True,
                )
            # jump to persistence code by skipping the local loop via a flag
            selected = [c for c in selected if c in selected_frames]
            local_loop_needed = False
        else:
            local_loop_needed = True

        for idx, code in enumerate(selected, start=1) if local_loop_needed else []:

            print(f"[train_eval] {spec.dataset_id}: fitting {idx}/{len(selected)} {code} (training-only origin {origin_ts.date()})", flush=True)
            context_frame = adapter.load_context(code, origin_ts)
            if len(context_frame) < min_context_obs(spec):
                excluded_all[code] = f"context_n={len(context_frame)} (<{min_context_obs(spec)})"
                continue
            target_frame = all_targets[code].copy()
            train_start = target_frame["ds"].min()
            train_end = target_frame["ds"].max()
            assert train_end <= cutoff
            context_model, c_metrics, c_extra = _fit_context_for_unit(
                context_template,
                context_frame,
                code=code,
                seed=seed,
                context_plots_dir=plots_dir,
                fit_artifacts_dir=fit_dir,
            )
            c_metrics["series"] = code
            c_metrics["unit"] = code
            ctx_metrics.append(c_metrics)

            target_frame_fit = transform_target_frame(target_frame, target_transform)
            target_frame_fit["series"] = code
            t_start = time.perf_counter()
            context_for_target = transform_target_frame(context_frame[["ds", "y"]].copy(), target_transform)
            target_model = fit_target_map(
                target_template,
                target_frame_fit,
                context_model=context_model,
                context_frame=context_for_target,
                include_context_group=True,
                use_transfer=True,
                seed=seed,
                progressbar=False,
            )
            target_fit_s = time.perf_counter() - t_start
            fit_frame = training_fit_dataframe(target_model, selected_units=[code])
            fit_frame = inverse_fit_frame(fit_frame, target_transform)
            t_metrics = _single_series_metrics(fit_frame)
            t_metrics.update(
                {
                    "series": code,
                    "unit": code,
                    "context_source": all_sources.get(code, ""),
                    "n_target_train": int(len(target_frame)),
                    "target_train_start": train_start.strftime("%Y-%m-%d"),
                    "target_train_end": train_end.strftime("%Y-%m-%d"),
                    "target_fit_seconds": target_fit_s,
                }
            )
            target_metrics.append(t_metrics)
            prediction_frames.append(fit_frame.assign(unit=code))

            fit_unit_dir = fit_dir / code
            fit_unit_dir.mkdir(parents=True, exist_ok=True)
            save_json(
                fit_unit_dir / "target_fit.json",
                {
                    "fit_info": target_model.fit_info,
                    "map_approx": map_approx_json(target_model),
                    "map_summary": map_params_summary(target_model),
                    "components": describe_model_components(target_model).splitlines(),
                    "model_str": str(target_model),
                    "signature_components": [
                        {
                            "class": type(leaf).__name__,
                            "period": getattr(leaf, "period", None),
                            "pool_type": getattr(leaf, "pool_type", None),
                            "tune_method": getattr(leaf, "tune_method", None),
                            "loss_factor_for_tune": getattr(leaf, "loss_factor_for_tune", None),
                        }
                        for leaf in target_model._get_leaf_components()
                    ],
                },
            )

            # 1) Three-panel context/target plot.
            three_meta = plot_three_panel(
                context=context_frame,
                target=target_frame,
                origin=origin_ts,
                unit_label=code,
                context_label=spec.context,
                target_label=spec.target,
                output=plots_dir / f"three_panel_{code}_{origin_ts.date()}.png",
                context_unit=context_unit,
                target_unit=target_unit,
            )
            # 2) In-sample fit plot.
            train_fit_path = plot_train_fit(
                fit_frame=fit_frame,
                unit_label=code,
                metrics=t_metrics,
                output=plots_dir / f"train_fit_{code}_{origin_ts.date()}.png",
                target_unit=target_unit,
            )
            # 3) Seasonality-transfer plot on a full calendar-year grid.
            grid_year = pd.Timestamp(train_end).year
            grid_dates = pd.date_range(
                f"{grid_year}-01-01", f"{grid_year}-12-31", freq="D"
            )
            from .run_experiment import _group_code_for_series
            gcode = _group_code_for_series(target_model, code)
            season_summary, season_curve = plot_seasonality_transfer(
                context_model=context_model,
                target_model=target_model,
                unit_label=code,
                grid_dates=grid_dates,
                output=plots_dir / f"seasonality_transfer_{code}_{origin_ts.date()}.png",
                context_unit=context_unit,
                target_unit=seasonality_target_unit,
                group_code=gcode,
                context_group_code=0,
            )
            season_summary["origin"] = origin_ts.strftime("%Y-%m-%d")
            seasonality_summaries.append(season_summary)
            seasonality_curves.append(season_curve)

            # 4) No-test-truth future predictions for each planned horizon.
            no_truth_unit_summary: dict[str, Any] = {}
            for hkey in ("T1", "T2"):
                hlabel = spec.horizons.get(hkey)
                if not hlabel:
                    continue
                steps = horizon_steps(hlabel)
                forecast_df, fsummary = no_truth_forecast_frame(
                    target_model,
                    origin=origin_ts,
                    horizon=steps,
                    freq=spec.freq_alias,
                    group_code=gcode,
                )
                if target_transform != "none":
                    forecast_df = inverse_forecast_frame(forecast_df, target_transform)
                    fsummary = update_forecast_summary_after_inverse(fsummary, forecast_df, target_transform)
                fsummary.update({"unit": code, "horizon_key": hkey, "horizon_label": hlabel})
                fcsv = out_dir / f"forecast_{code}_{hkey}_{steps}_no_truth.csv"
                forecast_df.to_csv(fcsv, index=False)
                fsummary["csv"] = fcsv.relative_to(root_path).as_posix()
                fsummary["plot"] = plot_no_truth_forecast(
                    forecast=forecast_df,
                    summary=fsummary,
                    unit_label=code,
                    horizon_label=f"{hkey} ({steps} steps)",
                    output=plots_dir / f"forecast_{code}_{hkey}_{steps}_no_truth.png",
                    target_unit=target_unit,
                    annual_secondary=(target_transform == "log1p"),
                    annual_label="annual log1p component" if target_transform == "log1p" else "annual seasonal component",
                )
                fsummary["plot"] = str(Path(fsummary["plot"]).relative_to(root_path)) if Path(fsummary["plot"]).is_relative_to(root_path) else fsummary["plot"]
                forecast_rows.append(forecast_df.assign(unit=code, horizon_key=hkey, horizon_steps=steps))
                forecast_summaries.append(fsummary)
                no_truth_unit_summary[hkey] = fsummary
            per_unit[code] = {
                "three_panel": {
                    **three_meta,
                    "path": str(Path(three_meta["path"]).relative_to(root_path))
                    if Path(three_meta["path"]).is_relative_to(root_path)
                    else three_meta["path"],
                },
                "train_fit_plot": str(Path(train_fit_path).relative_to(root_path))
                if Path(train_fit_path).is_relative_to(root_path)
                else train_fit_path,
                "seasonality_transfer": season_summary,
                "no_truth_forecasts": no_truth_unit_summary,
                "target_training_metrics": t_metrics,
                "context_training_metrics": c_metrics,
            }
            print(
                f"[train_eval] {code}: context R2={c_metrics.get('train_r2', float('nan')):.3f} "
                f"target train R2={t_metrics.get('train_r2', float('nan')):.3f} "
                f"MAE={t_metrics.get('train_mae', float('nan')):.1f} {target_unit} "
                f"({target_fit_s:.2f}s target MAP)",
                flush=True,
            )

        if not target_metrics:
            raise CommandError("no target unit could be fitted in the training-only inspection")

        metrics_df = pd.DataFrame(target_metrics)
        context_df = pd.DataFrame(ctx_metrics)
        predictions_df = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
        metrics_df.to_csv(out_dir / "train_metrics.csv", index=False)
        context_df.to_csv(out_dir / "context_metrics.csv", index=False)
        predictions_df.to_csv(out_dir / "train_predictions.csv", index=False)
        if seasonality_curves:
            pd.concat(seasonality_curves, ignore_index=True).to_csv(
                out_dir / "seasonality_curves.csv", index=False
            )
        save_json(
            out_dir / "seasonality_summary.json",
            {"units": seasonality_summaries},
        )
        if forecast_rows:
            pd.concat(forecast_rows, ignore_index=True).to_csv(
                out_dir / "no_truth_forecasts.csv", index=False
            )
        save_json(
            out_dir / "no_truth_forecast_summary.json",
            {"forecasts": forecast_summaries},
        )
        summary = {
            "schema": "vangja-next-train-eval/1",
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "origin": origin_ts.strftime("%Y-%m-%d"),
            "training_only": True,
            "test_truth_used": False,
            "target_transform": target_transform,
            "selected_units": selected,
            "excluded_units": excluded_all,
            "target_units": target_unit,
            "context_units": context_unit,
            "design_hashes": hashes,
            "provenance": adapter.provenance_snapshot(),
            "context_model_components": describe_model_components(context_template),
            "target_model_components": describe_model_components(target_template),
            "per_unit": per_unit,
            "elapsed_s": time.perf_counter() - started,
            "created_at": utc_now(),
        }
        save_json(out_dir / "summary.json", summary)
        files: dict[str, str] = {}
        for path in sorted(out_dir.rglob("*")):
            if path.is_file() and path.name not in {"manifest.json"}:
                files[path.relative_to(root_path).as_posix()] = sha256_file(path)
        manifest = {
            "schema": "vangja-next-train-eval-manifest/1",
            "command": "train_eval",
            "created_at": utc_now(),
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "origin": origin_ts.strftime("%Y-%m-%d"),
            "design_hashes": hashes,
            "training_only": True,
            "test_truth_used": False,
            "files": files,
        }
        save_json(out_dir / "manifest.json", manifest)
        record_stage(
            root_path,
            spec,
            "train_eval",
            status="done",
            summary=(
                f"training-only inspection at origin {origin_ts.date()} for "
                f"{len(selected)} unit(s); no test truth used"
            ),
            artifacts={
                "summary": (out_dir / "summary.json").relative_to(root_path).as_posix(),
                "manifest": (out_dir / "manifest.json").relative_to(root_path).as_posix(),
                "plots_dir": (plots_dir).relative_to(root_path).as_posix(),
            },
            design_hashes=hashes,
        )
        # Console summary is concise; full details live in artifacts and /explain.
        lines = [
            f"train_eval complete — {spec.dataset_id} ({spec.slug})",
            f"origin: {origin_ts.date()} | training-only (no test truth loaded)",
            f"selected units: {', '.join(selected)}",
            f"excluded units ({len(excluded_all)}): " + (", ".join(f"{k}: {v}" for k, v in sorted(excluded_all.items())) or "none"),
            "",
            "Training-only diagnostics:",
            metrics_df[
                [c for c in ["unit", "n_target_train", "train_r2", "train_mae", "train_rmse", "target_fit_seconds"] if c in metrics_df.columns]
            ].to_string(index=False),
            "",
            "Context diagnostics:",
            context_df[
                [c for c in ["unit", "n_train", "train_r2", "train_mae", "train_rmse", "context_convergence_ok", "context_diagnostics_reason", "context_samples"] if c in context_df.columns]
            ].to_string(index=False),
            "",
            "No-test-truth future forecasts (prediction grid only; actual test values never loaded):",
        ]
        for fs in forecast_summaries:
            lines.append(
                f"- {fs['unit']} {fs['horizon_key']}: {fs['horizon_start']}..{fs['horizon_end']} "
                f"pred total range {fs['predicted_total_min']:.1f}..{fs['predicted_total_max']:.1f} {target_unit}"
            )
        lines.append("")
        lines.append(f"Artifacts: {out_dir.relative_to(root_path)} (summary.json, plots/, fit_artifacts/)")
        return "\n".join(lines) + "\n", summary
    except Exception as exc:
        record_stage(
            root_path,
            spec,
            "train_eval",
            status="failed",
            summary="training-only inspection failed",
            error=f"{type(exc).__name__}: {exc}",
            design_hashes=hashes,
        )
        if isinstance(exc, (CommandError, NotImplementedError, FileNotFoundError, KeyError)):
            raise
        raise CommandError(f"train_eval failed: {type(exc).__name__}: {exc}") from exc


__all__ = ["run_train_eval", "horizon_steps"]
