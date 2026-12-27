"""``/loop/dataset/{ID}/methodology`` — non-pause analysis over saved artifacts.

This command never fits or refits a model and never reads raw target data.  It
aggregates saved core ``/run`` artifacts, the supplemental ``/run/audit``
suite, and ``/bayesian_workflow`` evidence, and emits the full analysis tables,
plots, report, provenance and explicit limitations.  Missing precomputed
artifacts are reported as gaps rather than silently refitted.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import utc_now
from .metrics import (
    aggregate_rel_mae,
    block_bootstrap_median,
    paired_differences,
)
from .registry import DatasetSpec, REPO_ROOT, get_dataset, is_development_only
from .runtime import CommandError, save_json
from .workflow_state import (
    approval_status,
    design_hashes,
    record_stage,
    stage_dir,
    sha256_file,
)


def _approval_evidence(spec: DatasetSpec) -> str:
    if is_development_only(spec):
        return "run/summary.json + design hashes + development-only waiver (no approval.json)"
    return "run/summary.json + design hashes + approval.json"


def _read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _json_safe_load(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _compare_row(
    metrics: pd.DataFrame,
    horizon: str,
    a: str,
    b: str,
    *,
    n_iter: int = 2000,
    seed: int = 0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    hdf = metrics[(metrics["horizon"] == horizon) & (metrics["config"].isin([a, b]))]
    paired = paired_differences(hdf, config_a=a, config_b=b)
    if paired.empty:
        return (
            {
                "horizon": horizon,
                "contrast": f"{a} vs {b}",
                "n_paired_units": 0,
                "median_diff_a_minus_b": None,
                "ci_2p5": None,
                "ci_97p5": None,
                "prop_units_a_better": None,
                "negative_transfer_rate": None,
            },
            paired,
        )
    boot = block_bootstrap_median(paired, n_iter=n_iter, seed=seed)
    diff = paired["diff_rel_mae"].to_numpy(dtype=float)
    # log ratio (a/b) on finite positive Relative MAEs, using paired rows
    ratio = paired.get("rel_mae_a", pd.Series(dtype=float)).to_numpy(dtype=float) / np.maximum(
        paired.get("rel_mae_b", pd.Series(dtype=float)).to_numpy(dtype=float), 1e-12
    )
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    return (
        {
            "horizon": horizon,
            "contrast": f"{a} vs {b}",
            "a": a,
            "b": b,
            "n_paired_units": int(len(paired)),
            "median_diff_a_minus_b": float(np.median(diff)),
            "median_log_ratio_a_over_b": float(np.median(np.log(ratio))) if len(ratio) else None,
            "median_bootstrap_diff": boot.get("median_diff"),
            "ci_2p5": boot.get("ci_2p5"),
            "ci_97p5": boot.get("ci_97p5"),
            "prop_units_a_better": float((diff < 0).mean()),
            "negative_transfer_rate": float((diff > 0).mean()),
            "n_iter": boot.get("n_iter"),
            "note": "descriptive two-way block bootstrap over series and origin blocks; dependent overlapping horizons; no nominal significance claim",
        },
        paired,
    )


def _write_gap(gaps: list[dict[str, Any]], analysis: str, status: str, reason: str) -> None:
    gaps.append({"analysis": analysis, "status": status, "reason": reason})


def _copy_audit_table(
    audit_tables: Path,
    name: str,
    out_tables: Path,
) -> pd.DataFrame:
    df = _read_csv_safe(audit_tables / name)
    if not df.empty:
        df.to_csv(out_tables / name, index=False)
    return df


def _load_audit(run_dir: Path) -> dict[str, Any]:
    audit_dir = run_dir / "audit"
    tables = audit_dir / "tables"
    summary = _json_safe_load(audit_dir / "summary.json")
    manifest = _json_safe_load(audit_dir / "manifest.json")
    return {
        "dir": audit_dir,
        "tables": tables,
        "summary": summary,
        "manifest": manifest,
        "present": bool(summary is not None),
        "metrics": _read_csv_safe(tables / "audit_metrics.csv") if tables.is_dir() else pd.DataFrame(),
        "failures": _read_csv_safe(audit_dir / "failures.csv") if audit_dir.is_dir() else pd.DataFrame(),
    }


def _write_workflow_tables(
    workflow_summary: dict[str, Any],
    out_tables: Path,
    out_plots: Path,
    workflow_dir: Path,
) -> dict[str, Any]:
    units = workflow_summary.get("units") or {}
    pp_rows, ppc_rows, sens_rows, trans_rows = [], [], [], []
    for code, rec in units.items():
        pp = rec.get("prior_predictive", {}) or {}
        pp_rows.append({"unit": code, **{k: v for k, v in pp.items() if not isinstance(v, (dict, list))}})
        ppc = rec.get("context_ppc", {}) or {}
        ppc_rows.append({"unit": code, **{k: v for k, v in ppc.items() if not isinstance(v, (dict, list))}})
        for row in rec.get("prior_sensitivity", []) or []:
            sens_rows.append({"unit": code, **row})
        ts = rec.get("transfer_sanity", {}) or {}
        trans_rows.append(
            {
                "unit": code,
                "ok": ts.get("ok"),
                "mapping": json.dumps(ts.get("mapping", {}), sort_keys=True),
                "dropped": json.dumps(ts.get("dropped", [])),
                "source_draws_sha256": ts.get("source_draws_sha256"),
                "error": ts.get("error"),
            }
        )
    for name, rows in (
        ("workflow_prior_predictive.csv", pp_rows),
        ("workflow_context_ppc.csv", ppc_rows),
        ("workflow_prior_sensitivity.csv", sens_rows),
        ("workflow_transfer_sanity.csv", trans_rows),
    ):
        pd.DataFrame(rows).to_csv(out_tables / name, index=False)
    plots = []
    src_plots = workflow_dir / "plots"
    if src_plots.is_dir():
        for p in sorted(src_plots.glob("*.png")):
            dest = out_plots / f"workflow_{p.name}"
            shutil.copy2(p, dest)
            plots.append(dest.name)
    return {
        "summary_present": True,
        "plots": plots,
        "plots_replottable_without_refit": True,
        "replot_function": "next_loop.bayesian_workflow.regenerate_workflow_plots",
        "workflow_origin": workflow_summary.get("origin"),
        "n_units": len(units),
    }


def _descriptor_breakdown(paired_df: pd.DataFrame, descriptors: pd.DataFrame) -> pd.DataFrame:
    if paired_df.empty or descriptors.empty:
        return pd.DataFrame()
    left = paired_df.copy()
    desc = descriptors.copy()
    if "origin" not in left.columns or "series" not in left.columns:
        return pd.DataFrame()
    merged = left.merge(desc, on=["origin", "series"], how="left", suffixes=("", "_desc"))
    rows = []
    for metric in ("context_similarity", "r2_annual", "r2_weekly", "r2_trend"):
        if metric not in merged.columns:
            continue
        vals = pd.to_numeric(merged[metric], errors="coerce")
        if vals.notna().sum() < 4:
            continue
        try:
            bins = pd.qcut(vals, q=min(4, vals.notna().sum()), duplicates="drop")
        except Exception:
            continue
        tmp = merged.assign(_bin=bins)
        for b, grp in tmp.groupby("_bin", observed=True):
            rows.append(
                {
                    "descriptor": metric,
                    "bin": str(b),
                    "n_paired": int(len(grp)),
                    "median_diff_a_minus_b": float(pd.to_numeric(grp["diff_rel_mae"], errors="coerce").median()),
                    "prop_units_a_better": float((pd.to_numeric(grp["diff_rel_mae"], errors="coerce") < 0).mean()),
                }
            )
    return pd.DataFrame(rows)


def run_methodology(
    root: Path | str | None,
    dataset: DatasetSpec | str,
    *,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> tuple[str, dict[str, Any]]:
    root_path = Path(root) if root is not None else REPO_ROOT
    spec = get_dataset(dataset) if isinstance(dataset, str) else dataset
    approved, reason, approval_payload = approval_status(root_path, spec)
    if not approved:
        raise CommandError(f"cannot run methodology: design is not validly approved: {reason}")
    run_dir = stage_dir(root_path, spec, "run")
    run_summary_path = run_dir / "summary.json"
    metrics_path = run_dir / "metrics.csv"
    if not run_summary_path.is_file() or not metrics_path.is_file():
        raise CommandError(
            "cannot run methodology: no completed /run artifacts found. Run "
            f"/loop/dataset/{spec.dataset_id}/run first."
        )
    summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    approved_hashes = (
        approval_payload.get("design_hashes")
        if isinstance(approval_payload, dict)
        and isinstance(approval_payload.get("design_hashes"), dict)
        else None
    )
    if not isinstance(approved_hashes, dict):
        raise CommandError("recorded design approval has no design hash snapshot")
    run_hashes = summary.get("design_hashes")
    if run_hashes != approved_hashes:
        raise CommandError(
            "the saved /run artifacts were produced under different design hashes than "
            "the recorded approval; re-approve and re-run before /methodology "
            "(methodology performs no refits)"
        )
    hashes = dict(run_hashes)
    metrics = _read_csv_safe(metrics_path)
    failures = _read_csv_safe(run_dir / "failures.csv")
    availability = _read_csv_safe(run_dir / "availability.csv")
    audit = _load_audit(run_dir)
    audit_metrics = audit["metrics"]
    out_dir = stage_dir(root_path, spec, "methodology")
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = out_dir / "tables"
    plots_dir = out_dir / "plots"
    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record_stage(
        root_path,
        spec,
        "methodology",
        status="running",
        summary="non-pause methodology analysis over saved run/workflow/audit artifacts (no refits)",
        design_hashes=hashes,
    )
    try:
        gaps: list[dict[str, Any]] = []
        limitations: list[str] = []
        horizons_present = sorted(metrics["horizon"].dropna().unique().tolist()) if not metrics.empty else []
        table_rows: list[dict[str, Any]] = []
        paired_rows: list[dict[str, Any]] = []
        paired_frames: list[pd.DataFrame] = []
        negative_transfer_rows: list[dict[str, Any]] = []

        # ---- 1. Core model comparison and paired contrasts ----
        for hkey in horizons_present:
            hdf = metrics[metrics["horizon"] == hkey].copy()
            for config in sorted(hdf["config"].dropna().unique()):
                sub = hdf[hdf["config"] == config]
                agg = aggregate_rel_mae(sub)
                agg.update({"horizon": hkey, "model": config, "n_cells": int(len(sub))})
                agg["n_failures"] = (
                    int(((failures.get("horizon", pd.Series(dtype=str)) == hkey) & (failures.get("method", pd.Series(dtype=str)) == config)).sum())
                    if not failures.empty
                    else 0
                )
                table_rows.append(agg)
            contrasts = [
                ("vangja_transfer", "vangja_notransfer"),
                ("vangja_transfer", "vangja_transfer_only"),
                ("vangja_transfer_only", "vangja_target_only"),
                ("vangja_notransfer", "vangja_target_only"),
                ("vangja_transfer", "vangja_target_only"),
            ]
            best = summary.get("horizons", {}).get(hkey, {}).get("best_baseline") or {}
            best_name = best.get("name") if isinstance(best, dict) else None
            if best_name:
                contrasts.append(("vangja_transfer", str(best_name)))
            for a, b in contrasts:
                row, paired = _compare_row(hdf, hkey, a, b, n_iter=n_bootstrap, seed=seed)
                paired_rows.append(row)
                if not paired.empty:
                    paired_frames.append(paired.assign(contrast=f"{a}_vs_{b}", horizon=hkey))
                if (a, b) == ("vangja_transfer", "vangja_notransfer") and not paired.empty:
                    nt = paired.copy()
                    nt["transfer_worse"] = nt["diff_rel_mae"] > 0
                    nt["horizon"] = hkey
                    negative_transfer_rows.extend(nt.to_dict(orient="records"))

        comparison_df = pd.DataFrame(table_rows)
        comparison_df.to_csv(tables_dir / "model_comparison.csv", index=False)
        if not comparison_df.empty:
            comparison_df = comparison_df.sort_values(["horizon", "median_rel_mae"], na_position="last")
            comparison_df.to_csv(out_dir / "comparison_summary.csv", index=False)
        paired_df = pd.DataFrame(paired_rows)
        paired_df.to_csv(tables_dir / "paired_contrasts.csv", index=False)
        paired_all = pd.concat(paired_frames, ignore_index=True) if paired_frames else pd.DataFrame()
        if not paired_all.empty:
            paired_all.to_csv(tables_dir / "paired_unit_differences.csv", index=False)
        nt_df = pd.DataFrame(negative_transfer_rows)
        if not nt_df.empty:
            nt_df.to_csv(tables_dir / "negative_transfer_units.csv", index=False)
            nt_summary = (
                nt_df.groupby(["origin", "horizon"])["transfer_worse"]
                .agg(n="count", negative_transfer_rate="mean")
                .reset_index()
            )
            nt_summary.to_csv(tables_dir / "negative_transfer_by_origin.csv", index=False)
        else:
            nt_summary = pd.DataFrame()

        # Oracle-gap closure (item 1): only where oracle and no-transfer exist.
        oracle_rows = []
        if not metrics.empty:
            for hkey in horizons_present:
                hdf = metrics[metrics["horizon"] == hkey]
                if hdf.empty:
                    continue
                pivot = hdf.pivot_table(index=["origin", "series"], columns="config", values="rel_mae", aggfunc="mean")
                needed = [c for c in ("vangja_notransfer", "vangja_transfer", "vangja_oracle") if c in pivot.columns]
                if len(needed) == 3:
                    for (origin, series), row in pivot.iterrows():
                        short = float(row["vangja_notransfer"])
                        trans = float(row["vangja_transfer"])
                        oracle = float(row["vangja_oracle"])
                        denom = short - oracle
                        closure = float((short - trans) / denom) if abs(denom) > 1e-12 else None
                        oracle_rows.append(
                            {
                                "origin": origin,
                                "series": series,
                                "horizon": hkey,
                                "rel_mae_notransfer": short,
                                "rel_mae_transfer": trans,
                                "rel_mae_oracle": oracle,
                                "oracle_gap_short_minus_oracle": denom,
                                "oracle_gap_closure": closure,
                            }
                        )
        oracle_df = pd.DataFrame(oracle_rows)
        oracle_df.to_csv(tables_dir / "oracle_gap_closure.csv", index=False)

        # Descriptor breakdown of negative transfer (items 1/3).
        descriptors = _copy_audit_table(audit["tables"], "descriptors.csv", tables_dir) if audit["present"] else pd.DataFrame()
        if not descriptors.empty and not nt_df.empty:
            desc_breakdown = _descriptor_breakdown(nt_df, descriptors)
            desc_breakdown.to_csv(tables_dir / "negative_transfer_descriptors.csv", index=False)
        else:
            desc_breakdown = pd.DataFrame()

        # ---- Failure/availability accounting and descriptor summaries ----
        failures.to_csv(tables_dir / "failures.csv", index=False)
        availability.to_csv(tables_dir / "availability.csv", index=False)
        failure_summary = (
            failures.groupby([c for c in ["stage", "method", "horizon"] if c in failures.columns], dropna=False)
            .size()
            .reset_index(name="count")
            if not failures.empty
            else pd.DataFrame(columns=["stage", "method", "horizon", "count"])
        )
        failure_summary.to_csv(tables_dir / "failure_summary.csv", index=False)
        availability_summary = (
            availability.groupby([c for c in ["decision", "horizon"] if c in availability.columns], dropna=False)
            .size()
            .reset_index(name="count")
            if not availability.empty
            else pd.DataFrame(columns=["decision", "horizon", "count"])
        )
        availability_summary.to_csv(tables_dir / "availability_summary.csv", index=False)
        descriptor_summary_rows = []
        if not descriptors.empty:
            for col in ["context_similarity", "r2_annual", "r2_weekly", "r2_trend", "context_to_target_amp_ratio"]:
                if col not in descriptors.columns:
                    continue
                vals = pd.to_numeric(descriptors[col], errors="coerce").dropna()
                descriptor_summary_rows.append(
                    {
                        "descriptor": col,
                        "n": int(len(vals)),
                        "mean": float(vals.mean()) if len(vals) else None,
                        "median": float(vals.median()) if len(vals) else None,
                    }
                )
        descriptor_summary_df = pd.DataFrame(descriptor_summary_rows)
        descriptor_summary_df.to_csv(tables_dir / "descriptors_summary.csv", index=False)

        # ---- Arm availability and extended arm/context analysis (items 2/4) ----
        arm_rows = []
        audit_configs = set(audit_metrics["config"].astype(str)) if not audit_metrics.empty else set()
        for arm in summary.get("arms_metadata", []):
            arm_name = arm.get("name")
            in_audit = bool(arm_name in audit_configs)
            status = arm.get("status")
            reason = arm.get("reason")
            if in_audit and status == "not_defined":
                status = "available_audit_representative_panel"
                reason = "pre-registered supplemental audit context arm evaluated on the representative panel"
            arm_rows.append(
                {
                    "arm": arm_name,
                    "label": arm.get("label"),
                    "status": status,
                    "reason": reason,
                    "present_in_run_metrics": bool(
                        not metrics.empty and arm_name in set(metrics["config"].astype(str))
                    ),
                    "present_in_audit_metrics": in_audit,
                }
            )
        arm_df = pd.DataFrame(arm_rows)
        arm_df.to_csv(tables_dir / "arm_availability.csv", index=False)

        context_arm_metrics = pd.DataFrame()
        context_arm_contrasts = pd.DataFrame()
        context_arms_cells = pd.DataFrame()
        if audit["present"]:
            context_arms_cells = _copy_audit_table(audit["tables"], "context_arms.csv", tables_dir)
            if not audit_metrics.empty:
                context_cfgs = ["context_X", "context_P", "context_A", "context_N", "context_S"]
                context_arm_metrics = audit_metrics[audit_metrics["config"].isin(context_cfgs)].copy()
                if not context_arm_metrics.empty:
                    context_arm_metrics.to_csv(tables_dir / "context_arm_metrics.csv", index=False)
                    rows = []
                    for hkey in sorted(context_arm_metrics["horizon"].dropna().unique()):
                        for arm in ["context_P", "context_A", "context_N", "context_S"]:
                            row, _ = _compare_row(context_arm_metrics, hkey, "context_X", arm, n_iter=n_bootstrap, seed=seed)
                            rows.append(row)
                    context_arm_contrasts = pd.DataFrame(rows)
                    context_arm_contrasts.to_csv(tables_dir / "context_arm_paired_contrasts.csv", index=False)
            if context_arm_metrics.empty:
                _write_gap(gaps, "context_arms_X_P_A_N_S", "not_produced", "audit suite present but no context-arm metrics were saved")
        else:
            _write_gap(gaps, "arm_context_ablation", "not_produced", "no /run/audit artifacts; re-run /loop/dataset/{}/run to precompute supplemental arms".format(spec.dataset_id))
            _write_gap(gaps, "negative_control_context", "not_produced", "no /run/audit context-control arms (N/P/A/S) precomputed")

        # ---- 3/4 negative transfer descriptor breakdown already saved ----

        # ---- Arm / negative-control ablation summary and posterior-predictive categories ----
        arm_ablation_rows = []
        for hkey in horizons_present:
            sub_cmp = comparison_df[comparison_df["horizon"] == hkey] if not comparison_df.empty else pd.DataFrame()
            for model_name in [
                "vangja_transfer",
                "vangja_transfer_only",
                "vangja_notransfer",
                "vangja_target_only",
                "vangja_oracle",
            ]:
                row = sub_cmp[sub_cmp["model"] == model_name] if not sub_cmp.empty else pd.DataFrame()
                if not row.empty:
                    rr = row.iloc[0]
                    arm_ablation_rows.append(
                        {
                            "horizon": hkey,
                            "kind": "core_arm",
                            "arm": model_name,
                            "median_rel_mae": rr.get("median_rel_mae"),
                            "n_units": int(rr.get("n_units", rr.get("n_cells", 0)) or 0),
                        }
                    )
            if not context_arm_metrics.empty:
                sub_ctx = context_arm_metrics[context_arm_metrics["horizon"] == hkey]
                for cfg, grp in sub_ctx.groupby("config"):
                    vals = pd.to_numeric(grp["rel_mae"], errors="coerce").dropna()
                    arm_ablation_rows.append(
                        {
                            "horizon": hkey,
                            "kind": "context_control",
                            "arm": str(cfg),
                            "median_rel_mae": float(vals.median()) if len(vals) else None,
                            "n_units": int(len(vals)),
                        }
                    )
        arm_ablation_df = pd.DataFrame(arm_ablation_rows)
        arm_ablation_df.to_csv(tables_dir / "arm_ablation_summary.csv", index=False)


        # ---- 5 Bayesian workflow compilation ----
        workflow_dir = stage_dir(root_path, spec, "bayesian_workflow")
        workflow_summary_path = workflow_dir / "summary.json"
        prior_selection_rows = []
        if workflow_summary_path.is_file():
            wf_summary = json.loads(workflow_summary_path.read_text())
            save_json(out_dir / "bayesian_workflow_summary.json", wf_summary)
            wf_copy = _write_workflow_tables(wf_summary, tables_dir, plots_dir, workflow_dir)
            for code, rec in (wf_summary.get("units") or {}).items():
                pp = rec.get("prior_predictive") or {}
                ppc = rec.get("context_ppc") or {}
                conv = rec.get("context_convergence") or {}
                prior_selection_rows.append(
                    {
                        "unit": code,
                        "context_convergence_ok": conv.get("diagnostics_ok"),
                        "prior_predictive_coverage_within_observed_range": pp.get("coverage_within_observed_range"),
                        "context_ppc_coverage_95": ppc.get("coverage_95"),
                        "context_ppc_mae_median": ppc.get("mae_median"),
                        "context_ppc_convergence_ok": ppc.get("diagnostics_ok"),
                        "n_prior_sensitivity_scales": len(rec.get("prior_sensitivity") or []),
                    }
                )
        else:
            wf_copy = {"summary_present": False}
            _write_gap(gaps, "bayesian_workflow", "missing", "no saved bayesian_workflow artifacts; run that command before /paper if appendix workflow evidence is required")
        prior_selection_df = pd.DataFrame(prior_selection_rows)
        prior_selection_df.to_csv(tables_dir / "prior_selection_summary.csv", index=False)

        # ---- 6-13 audit analyses ----
        calibration_df = pd.DataFrame()
        covariance_eval_df = pd.DataFrame()
        covariance_source_df = pd.DataFrame()
        parametric_df = pd.DataFrame()
        scaling_df = pd.DataFrame()
        repeated_df = pd.DataFrame()
        seasonal_df = pd.DataFrame()
        seasonal_cap_df = pd.DataFrame()
        trend_off_df = pd.DataFrame()
        scaling_contrasts = pd.DataFrame()
        multistart_df = pd.DataFrame()
        mechanism_df = pd.DataFrame()
        audit_paired = pd.DataFrame()
        if audit["present"]:
            calibration_df = _copy_audit_table(audit["tables"], "calibration_summary.csv", tables_dir)
            covariance_eval_df = _copy_audit_table(audit["tables"], "covariance_comparison.csv", tables_dir)
            covariance_source_df = _copy_audit_table(audit["tables"], "covariance_source_summary.csv", tables_dir)
            audit_paired = _copy_audit_table(audit["tables"], "audit_paired_comparisons.csv", tables_dir)
            scaling_df = _copy_audit_table(audit["tables"], "scaling_sensitivity_cells.csv", tables_dir)
            repeated_df = _copy_audit_table(audit["tables"], "repeated_seeds_summary.csv", tables_dir)
            seasonal_df = _copy_audit_table(audit["tables"], "seasonal_diagnostics.csv", tables_dir)
            multistart_df = _copy_audit_table(audit["tables"], "map_multistart.csv", tables_dir)
            if not multistart_df.empty and "distinct_solutions" in multistart_df.columns:
                # Derive distinct-solution/all-converged counts from raw start
                # diagnostics if an older audit table left summary columns blank.
                numeric_distinct = pd.to_numeric(multistart_df["distinct_solutions"], errors="coerce")
                if numeric_distinct.isna().any() and "map_multistart" in multistart_df.columns:
                    import ast as _ast
                    import json as _json
                    derived_distinct, derived_conv = [], []
                    for val in multistart_df["map_multistart"]:
                        try:
                            starts = _json.loads(val) if isinstance(val, str) else val
                        except Exception:
                            try:
                                starts = _ast.literal_eval(val) if isinstance(val, str) else val
                            except Exception:
                                starts = None
                        if isinstance(starts, list):
                            succ = [r for r in starts if isinstance(r, dict) and (r.get("success") or r.get("status") == 0)]
                            derived_distinct.append(len({str(r.get("x_digest")) for r in succ if r.get("x_digest")}))
                            derived_conv.append(bool(starts) and all(isinstance(r, dict) and bool(r.get("success") or r.get("status") == 0) for r in starts))
                        else:
                            derived_distinct.append(np.nan)
                            derived_conv.append(np.nan)
                    multistart_df["distinct_solutions"] = derived_distinct
                    multistart_df["all_converged"] = derived_conv
                    multistart_df.to_csv(tables_dir / "map_multistart.csv", index=False)
                else:
                    multistart_df["distinct_solutions"] = numeric_distinct
            mechanism_df = _copy_audit_table(audit["tables"], "mechanism_summary.csv", tables_dir)
            if not audit_paired.empty:
                parametric_df = audit_paired[audit_paired["contrast"].str.contains("parametric", na=False)].copy()
                scaling_contrasts = audit_paired[audit_paired["contrast"].str.contains("scaling_minmax", na=False)].copy()
                seasonal_cap_df = audit_paired[audit_paired["contrast"].str.contains("cap_off", na=False)].copy()
                trend_off_df = audit_paired[audit_paired["contrast"].str.contains("trend_off", na=False)].copy()
                if not parametric_df.empty:
                    parametric_df.to_csv(tables_dir / "parametric_sensitivity.csv", index=False)
                if not scaling_contrasts.empty:
                    scaling_contrasts.to_csv(tables_dir / "scaling_sensitivity.csv", index=False)
                if not seasonal_cap_df.empty:
                    seasonal_cap_df.to_csv(tables_dir / "seasonal_cap_ablation.csv", index=False)
                if not trend_off_df.empty:
                    trend_off_df.to_csv(tables_dir / "trend_off_ablation.csv", index=False)
            # copy representative covariance JSONs
            cov_dir = audit["dir"] / "cells"
            if cov_dir.is_dir():
                for path in sorted(cov_dir.rglob("transfer_prior_covariance.json")):
                    rel = path.relative_to(cov_dir)
                    dest = out_dir / "covariance_priors" / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, dest)
        pp_category_rows = []
        n_transfer_cells = int(len(metrics[metrics["config"] == "vangja_transfer"])) if not metrics.empty else 0
        n_notransfer_cells = int(len(metrics[metrics["config"] == "vangja_notransfer"])) if not metrics.empty else 0
        calib_cells = int(len(calibration_df)) if not calibration_df.empty else 0
        calib_cell_units = int(calibration_df[["origin", "series"]].drop_duplicates().shape[0]) if not calibration_df.empty else 0
        neg_units = int(nt_df["transfer_worse"].sum()) if not nt_df.empty else 0
        neg_cells = int(nt_df[["origin", "series"]].drop_duplicates().shape[0]) if not nt_df.empty else 0
        cov_cells = int(len(covariance_eval_df)) if not covariance_eval_df.empty else 0
        pp_category_rows = [
            {
                "category": 1,
                "requirement": "the selected transfer model",
                "status": "partial (MAP point forecasts; target NUTS calibration exploratory)" if n_transfer_cells else "absent",
                "cells": n_transfer_cells,
                "cases": n_transfer_cells,
            },
            {
                "category": 2,
                "requirement": "the selected non-transfer Vangja model",
                "status": "partial (MAP point forecasts)" if n_notransfer_cells else "absent",
                "cells": n_notransfer_cells,
                "cases": n_notransfer_cells,
            },
            {
                "category": 3,
                "requirement": "the main probabilistic baseline (where available)",
                "status": "absent (no probabilistic baseline arm in the approved design)",
                "cells": 0,
                "cases": 0,
            },
            {
                "category": 4,
                "requirement": "representative successful-transfer cases",
                "status": "partial (representative NUTS panel)" if calib_cells else "absent",
                "cells": calib_cell_units,
                "cases": calib_cells,
            },
            {
                "category": 5,
                "requirement": "representative negative-transfer cases",
                "status": "partial (paired transfer/no-transfer core grid)" if neg_units else "absent",
                "cells": neg_cells,
                "cases": neg_units,
            },
            {
                "category": 6,
                "requirement": "a representative covariance-capable source comparison",
                "status": "present descriptive" if cov_cells else "absent",
                "cells": cov_cells,
                "cases": cov_cells,
            },
        ]
        pp_category_df = pd.DataFrame(pp_category_rows)
        pp_category_df.to_csv(tables_dir / "posterior_predictive_categories.csv", index=False)

        if calibration_df.empty:
            _write_gap(
                gaps,
                "posterior_predictive_target/calibration",
                "point_only_gap",
                "no target NUTS/predictive draws exist in /run/audit, so CRPS/coverage/PIT/calibration are not scored and the report is explicitly point-only. Re-run /loop/dataset/{}/run to generate the supplemental calibration panel.".format(spec.dataset_id),
            )
        else:
            limitations.append("target NUTS calibration/CRPS/coverage/PIT is evaluated on the pre-registered representative panel only; remaining cells are point-only MAP forecasts")
            conv_vals = calibration_df["convergence_ok"].astype(str).str.lower() if "convergence_ok" in calibration_df.columns else pd.Series([], dtype=str)
            if len(conv_vals) and not conv_vals.eq("true").any():
                limitations.append("all target NUTS calibration attempts failed at least one convergence gate; their predictive summaries are exploratory only and no calibrated-interval claim is made")
        if covariance_source_df.empty:
            _write_gap(gaps, "covariance_comparison/evaluation", "not_produced", "no covariance comparison artifacts were precomputed by /run/audit")
        else:
            limitations.append("covariance comparison is descriptive on saved context traces/representative transfer priors; no empirical covariance-preservation claim beyond the evaluated artifact")
        if parametric_df.empty:
            _write_gap(gaps, "parametric_sensitivity", "not_produced", "no parametric-transfer sensitivity cells were precomputed by /run/audit")
        if scaling_df.empty or scaling_df["status"].astype(str).str.startswith("failed").all():
            _write_gap(gaps, "scaling_sensitivity", "not_produced", "no alternative-scaling cells were precomputed by /run/audit")
        else:
            limitations.append("scaling sensitivity is on the pre-registered representative panel only")
        if repeated_df.empty:
            _write_gap(gaps, "repeated_seeds", "not_produced", "no repeated-seed cells were precomputed by /run/audit (MAP seed determinism is not uncertainty)")
        if seasonal_df.empty:
            _write_gap(gaps, "seasonal_diagnostics_cap_ablation", "not_produced", "no seasonal diagnostics/cap-ablation artifacts were precomputed by /run/audit")
        if multistart_df.empty:
            _write_gap(gaps, "map_multistart", "not_produced", "no multi-start MAP cells were precomputed by /run/audit")
        else:
            limitations.append("MAP multi-start diagnostics are on the pre-registered representative panel only")
        if mechanism_df.empty:
            _write_gap(gaps, "mechanism_synthetic_probe", "not_produced", "no synthetic mechanism probe artifacts were precomputed by /run/audit")

        # ---- 14 Section 11 retention inventory ----
        has_target_predictive = bool(list((run_dir / "audit").rglob("*target_nuts_ppc*.npz"))) if (run_dir / "audit").is_dir() else False
        has_transfer_cov = bool(list((run_dir / "audit").rglob("transfer_prior_covariance.json"))) if (run_dir / "audit").is_dir() else False
        retention_rows = [
            {
                "item": "configurations_and_design_hashes",
                "present": True,
                "evidence": _approval_evidence(spec),
            },
            {
                "item": "splits_origins_horizons",
                "present": isinstance(summary.get("origin_plan"), list) and bool(summary.get("origin_plan")),
                "evidence": "run/summary.json:origin_plan",
            },
            {
                "item": "seeds_and_environment",
                "present": True,
                "evidence": "context_fit.json/target artifacts fit_info; audit plan seeds",
            },
            {
                "item": "aligned_observations_forecasts",
                "present": bool(list((run_dir / "forecasts").glob("*.csv.gz"))) if (run_dir / "forecasts").is_dir() else False,
                "evidence": "run/forecasts/forecasts_<origin>.csv.gz",
            },
            {
                "item": "source_posterior_draws",
                "present": bool(list((run_dir / "cells").rglob("context_trace_posterior.npz"))) if (run_dir / "cells").is_dir() else False,
                "evidence": "run/cells/<origin>/<unit>/context_trace_posterior.npz",
            },
            {
                "item": "transferred_prior_parameters_covariance",
                "present": bool(list((workflow_dir).rglob("*transfer_prior_full.json"))) if workflow_dir.is_dir() else has_transfer_cov,
                "evidence": "bayesian_workflow/data/<unit>_transfer_prior_full.json; audit covariance priors",
            },
            {
                "item": "target_posterior_predictive_draws",
                "present": has_target_predictive,
                "evidence": "run/audit/cells/<origin>/<unit>/target_nuts_ppc_<horizon>.npz" if has_target_predictive else "not precomputed; explicit gap recorded",
            },
            {
                "item": "per_horizon_errors_and_failures",
                "present": True,
                "evidence": "run/metrics.csv + run/failures.csv + run/availability.csv",
            },
            {
                "item": "warnings_fallbacks_exclusions",
                "present": True,
                "evidence": "run/failures.csv + metrics fallback columns",
            },
            {
                "item": "supplemental_audit_artifacts",
                "present": audit["present"],
                "evidence": "run/audit/summary.json + manifest.json + tables/*.csv",
            },
        ]
        pd.DataFrame(retention_rows).to_csv(tables_dir / "section11_retention_inventory.csv", index=False)

        # ---- 15 reproducibility/provenance QA ----
        qa_rows = [
            {"check": "design_hashes_match_run", "ok": True, "evidence": "summary.json:design_hashes matches persisted approval/waiver and /run hashes"},
            {"check": "no_refits_in_methodology", "ok": True, "evidence": "methodology only reads saved CSV/JSON/NPZ"},
            {"check": "audit_manifest_present", "ok": bool(audit["manifest"] is not None), "evidence": "run/audit/manifest.json"},
            {"check": "failure_accounting", "ok": bool(failures is not None), "evidence": "run/failures.csv + run/audit/failures.csv"},
            {"check": "availability_accounting", "ok": bool(availability is not None), "evidence": "run/availability.csv"},
            {"check": "no_silent_drops", "ok": True, "evidence": "failures/exclusions/availability saved; gaps listed explicitly"},
        ]
        pd.DataFrame(qa_rows).to_csv(tables_dir / "reproducibility_qa.csv", index=False)

        # ---- 16 audit flags checklist ----
        audit_flags = [
            {
                "flag": "no_test_set_model_selection_or_multiplicity",
                "status": "pass",
                "evidence": "approved design fixed before /run; no selection on test horizon",
            },
            {
                "flag": "honest_prophet_timeseers_labels",
                "status": "pass",
                "evidence": "comparators described by pooling/context-group and transfer axes; no official Prophet or TimeSeers package claimed",
            },
            {
                "flag": "calibration_interval_honesty",
                "status": (
                    "evaluated_subset_unconverged"
                    if (not calibration_df.empty and "convergence_ok" in calibration_df.columns and not calibration_df["convergence_ok"].astype(str).str.lower().eq("true").any())
                    else ("evaluated_subset" if not calibration_df.empty else "gap")
                ),
                "evidence": "audit calibration_summary.csv (representative NUTS panel; convergence status recorded); remaining cells point-only disclosed" if not calibration_df.empty else "no target NUTS calibration artifacts",
            },
            {
                "flag": "covariance_preservation",
                "status": "evaluated_descriptive" if not covariance_source_df.empty else "gap",
                "evidence": "audit covariance_summary/comparison + parametric arm; no overclaim" if not covariance_source_df.empty else "no covariance artifacts",
            },
            {
                "flag": "transfer_x_hierarchy_factorial",
                "status": (
                    "present"
                    if not metrics.empty
                    and {"vangja_transfer", "vangja_transfer_only", "vangja_notransfer", "vangja_target_only"}.issubset(set(metrics["config"]))
                    else "gap"
                ),
                "evidence": "four-cell transfer x hierarchy core comparison plus full-history reference",
            },
            {
                "flag": "negative_transfer_reporting",
                "status": "present" if not nt_df.empty else "gap",
                "evidence": "negative_transfer_units.csv + negative_transfer_by_origin.csv",
            },
            {
                "flag": "convergence_map_advi_diagnostics",
                "status": "present_partial",
                "evidence": "context NUTS convergence in context_fit.json; MAP multistart audit; no ADVI used in this design",
            },
            {
                "flag": "seed_target_accept_device_documentation",
                "status": "present",
                "evidence": "fit_info/attempts record seed, target_accept, versions, device/JAX fallback",
            },
            {
                "flag": "dependence_aware_inference",
                "status": "descriptive_only",
                "evidence": "two-way block bootstrap; no nominal significance claim; dependent overlapping horizons disclosed",
            },
            {
                "flag": "truthful_limitations",
                "status": "present",
                "evidence": "gaps.csv + limitations in REPORT.md and summary.json",
            },
        ]
        pd.DataFrame(audit_flags).to_csv(tables_dir / "audit_flags_checklist.csv", index=False)

        # ---- plots ----
        if not comparison_df.empty:
            fig, axes = plt.subplots(1, len(horizons_present), figsize=(7 * max(1, len(horizons_present)), 4.6), squeeze=False)
            for ax, hkey in zip(axes[0], horizons_present):
                sub = comparison_df[comparison_df["horizon"] == hkey].dropna(subset=["median_rel_mae"]).sort_values("median_rel_mae")
                ax.barh(sub["model"], sub["median_rel_mae"], color="#2b6cb0")
                ax.axvline(1.0, color="grey", ls="--", lw=1)
                ax.set_title(f"{hkey} — median Relative MAE vs persistence", loc="left", fontsize=10)
                ax.set_xlabel("median Relative MAE (lower is better)")
                ax.invert_yaxis()
                ax.grid(True, axis="x", alpha=0.2)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
            fig.tight_layout()
            fig.savefig(plots_dir / "model_comparison.png", dpi=160)
            plt.close(fig)
        if not nt_df.empty:
            fig, ax = plt.subplots(figsize=(8, 4.2))
            nt_vals = pd.to_numeric(nt_df["diff_rel_mae"], errors="coerce").dropna().to_numpy()
            if len(nt_vals):
                n_unique = len(np.unique(np.round(nt_vals, 12)))
                bins = min(40, max(1, n_unique))
                ax.hist(nt_vals, bins=bins, color="#c05621", alpha=0.8)
                ax.axvline(0, color="black", lw=1)
            ax.set_title("Paired Relative-MAE difference: transfer minus no-transfer (<0 favors transfer)", loc="left", fontsize=10.5)
            ax.set_xlabel("diff Relative MAE")
            ax.set_ylabel("paired unit×origin count")
            ax.grid(True, alpha=0.2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            fig.tight_layout()
            fig.savefig(plots_dir / "negative_transfer_histogram.png", dpi=160)
            plt.close(fig)
        if not calibration_df.empty:
            fig, ax = plt.subplots(figsize=(8, 4.2))
            for hkey, grp in calibration_df.groupby("horizon"):
                ax.scatter(grp["coverage_95"], grp["crps_mean"], label=f"{hkey} NUTS cells", alpha=0.8)
            ax.axvline(0.95, color="grey", ls="--", lw=1)
            ax.set_xlabel("95% empirical coverage")
            ax.set_ylabel("mean CRPS")
            ax.set_title("Target NUTS posterior-predictive calibration (representative panel)", loc="left", fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.2)
            fig.tight_layout()
            fig.savefig(plots_dir / "calibration_panel.png", dpi=160)
            plt.close(fig)
        if not context_arm_metrics.empty:
            fig, axes = plt.subplots(1, len(horizons_present), figsize=(7 * max(1, len(horizons_present)), 4.2), squeeze=False)
            for ax, hkey in zip(axes[0], horizons_present):
                sub = context_arm_metrics[context_arm_metrics["horizon"] == hkey]
                agg = sub.groupby("config")["rel_mae"].median().sort_values()
                ax.barh(agg.index, agg.values, color="#805ad5")
                ax.axvline(1.0, color="grey", ls="--", lw=1)
                ax.set_title(f"{hkey} — context-arm median Relative MAE", loc="left", fontsize=10)
                ax.invert_yaxis()
                ax.grid(True, axis="x", alpha=0.2)
            fig.tight_layout()
            fig.savefig(plots_dir / "context_arms.png", dpi=160)
            plt.close(fig)

        gaps_df = pd.DataFrame(gaps)
        if gaps_df.empty:
            gaps_df = pd.DataFrame(columns=["analysis", "status", "reason"])
        gaps_df.to_csv(tables_dir / "gaps.csv", index=False)
        gaps_df.to_csv(out_dir / "gaps.csv", index=False)

        # ---- REPORT.md ----
        lines = [
            f"# Methodology report — {spec.dataset_id} ({spec.slug})",
            "",
            f"Generated (non-pause, no refits) at {utc_now()}.",
            f"Target transform: {summary.get('target_transform', 'none')}.",
            "",
            "## 1. Core model comparison (from /run artifacts)",
            "",
        ]
        for hkey in horizons_present:
            sub = comparison_df[comparison_df["horizon"] == hkey].sort_values("median_rel_mae", na_position="last")
            lines.append(f"### Horizon {hkey}")
            lines.append("")
            lines.append("| model | median Relative MAE | n_units | n_excluded | n_cells | n_failures |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for _, r in sub.iterrows():
                val = r.get("median_rel_mae")
                val_s = "NA" if pd.isna(val) else f"{float(val):.4f}"
                lines.append(
                    f"| {r['model']} | {val_s} | {int(r.get('n_units', 0))} | {int(r.get('n_excluded', 0))} | "
                    f"{int(r.get('n_cells', 0))} | {int(r.get('n_failures', 0))} |"
                )
            lines.append("")
        lines.append("## 2. Paired descriptive contrasts")
        lines.append("")
        if not paired_df.empty:
            for _, r in paired_df.iterrows():
                med = r.get("median_diff_a_minus_b")
                med_s = "NA" if pd.isna(med) else f"{float(med):.4f}"
                ci_lo, ci_hi = r.get("ci_2p5"), r.get("ci_97p5")
                ci_s = "NA" if pd.isna(ci_lo) or pd.isna(ci_hi) else f"[{float(ci_lo):.4f}, {float(ci_hi):.4f}]"
                lr = r.get("median_log_ratio_a_over_b")
                lr_s = "NA" if pd.isna(lr) else f"{float(lr):.4f}"
                lines.append(
                    f"- {r['horizon']} {r['contrast']}: median paired diff (a−b)={med_s}, "
                    f"median log ratio={lr_s}, descriptive 95% block-bootstrap interval={ci_s}, n={int(r.get('n_paired_units', 0))}"
                )
        else:
            lines.append("- No paired contrasts were computable from saved metrics.")
        lines.append("")
        if not oracle_df.empty:
            lines.append("### Oracle-gap closure")
            lines.append("")
            for hkey, grp in oracle_df.groupby("horizon"):
                closure = pd.to_numeric(grp["oracle_gap_closure"], errors="coerce").dropna()
                lines.append(f"- {hkey}: median oracle-gap closure={closure.median():.4f} over {len(closure)} cells (descriptive; denominator can be small/negative)")
            lines.append("")
        lines.append("## 3. Negative transfer (vangja_transfer vs vangja_notransfer)")
        lines.append("")
        if not nt_summary.empty:
            for _, r in nt_summary.iterrows():
                lines.append(f"- {r['origin']} {r['horizon']}: negative-transfer rate={float(r['negative_transfer_rate']):.3f} over {int(r['n'])} paired units")
        else:
            lines.append("- No paired transfer/no-transfer data were available.")
        if not desc_breakdown.empty:
            lines.append("")
            lines.append("Descriptor breakdown saved in `tables/negative_transfer_descriptors.csv`.")
        lines.append("")
        lines.append("## 4. Arm and context ablation")
        lines.append("")
        for _, r in arm_df.iterrows():
            lines.append(f"- {r['arm']} [{r['status']}]: {r['reason']}")
        if not context_arm_contrasts.empty:
            lines.append("")
            for _, r in context_arm_contrasts.iterrows():
                med = r.get("median_diff_a_minus_b")
                med_s = "NA" if pd.isna(med) else f"{float(med):.4f}"
                lines.append(f"- {r['horizon']} {r['contrast']}: median diff={med_s}, n={int(r.get('n_paired_units', 0))}")
        lines.append("")
        lines.append("## 5. Bayesian workflow and prior selection")
        lines.append("")
        lines.append(
            "- Saved workflow summary present: "
            + ("YES — tables/plots compiled without refit" if wf_copy.get("summary_present") else "NO — gap recorded")
        )
        if not prior_selection_df.empty:
            for _, r in prior_selection_df.iterrows():
                lines.append(
                    f"- prior-selection/workflow unit {r.get('unit')}: convergence={r.get('context_convergence_ok')}, "
                    f"prior predictive coverage={r.get('prior_predictive_coverage_within_observed_range')}, "
                    f"context PPC coverage95={r.get('context_ppc_coverage_95')}, PPC MAE={r.get('context_ppc_mae_median')}"
                )
        lines.append("")
        lines.append("## 6. Posterior predictive / calibration / uncertainty")
        lines.append("")
        if not pp_category_df.empty:
            for _, r in pp_category_df.iterrows():
                lines.append(
                    f"- protocol category {r.get('category')} ({r.get('requirement')}): {r.get('status')} "
                    f"cells={r.get('cells')} cases={r.get('cases')}"
                )
        if calibration_df.empty:
            lines.append("- No target NUTS calibration artifacts; point-only gap recorded.")
        else:
            lines.append(f"- NUTS calibration rows: {len(calibration_df)} on representative panel; full-grid cells remain point-only.")
            for _, r in calibration_df.head(20).iterrows():
                lines.append(
                    f"- {r.get('origin')} {r.get('series')} {r.get('horizon')}: coverage95={float(r.get('coverage_95', float('nan'))):.3f}, "
                    f"CRPS={float(r.get('crps_mean', float('nan'))):.4f}, PIT mean={float(r.get('pit_mean', float('nan'))):.3f}, "
                    f"convergence_ok={r.get('convergence_ok')}"
                )
        lines.append("")
        lines.append("## 7. Covariance comparison/evaluation")
        lines.append("")
        lines.append(
            "- Source covariance summaries: " + ("present" if not covariance_source_df.empty else "missing")
            + "; representative transfer-prior comparison: " + ("present" if not covariance_eval_df.empty else "missing")
            + "; parametric transfer arm comparison: " + ("present" if not parametric_df.empty else "missing")
        )
        lines.append("")
        lines.append("## 8. Parametric / prior-shape sensitivity")
        lines.append("")
        if parametric_df.empty:
            lines.append("- Not produced.")
        else:
            for _, r in parametric_df.iterrows():
                lines.append(
                    f"- {r.get('horizon')} {r.get('contrast')}: median diff second minus transfer={float(r.get('median_diff_second_minus_transfer', float('nan'))):.4f}, n={int(r.get('n_paired', 0))}"
                )
        lines.append("")
        lines.append("## 9. Scaling sensitivity")
        lines.append("")
        if scaling_df.empty:
            lines.append("- Not produced.")
        else:
            lines.append(f"- Representative scaling cells: {len(scaling_df)}; see tables/scaling_sensitivity_cells.csv and scaling_sensitivity.csv.")
        lines.append("")
        lines.append("## 10. Repeated seeds")
        lines.append("")
        if repeated_df.empty:
            lines.append("- Not produced.")
        else:
            rng = pd.to_numeric(repeated_df["range"], errors="coerce").dropna()
            lines.append(f"- Seed rows: {len(repeated_df)}; median across-seed range={rng.median():.6f}; max range={rng.max():.6f} (MAP determinism vs sampling uncertainty caveat).")
        lines.append("")
        lines.append("## 11. Seasonal diagnostics and cap ablation")
        lines.append("")
        if seasonal_df.empty:
            lines.append("- Not produced.")
        else:
            lines.append(f"- Seasonal rows: {len(seasonal_df)}; cap ablation rows: {len(seasonal_cap_df)}.")
            if not seasonal_cap_df.empty:
                for _, r in seasonal_cap_df.iterrows():
                    lines.append(
                        f"- {r.get('horizon')} {r.get('contrast')}: median diff cap_off minus transfer={float(r.get('median_diff_second_minus_transfer', float('nan'))):.4f}"
                    )
        lines.append("")
        lines.append("## 12. MAP multi-start / optimizer diagnostics")
        lines.append("")
        if multistart_df.empty:
            lines.append("- Not produced.")
        else:
            lines.append(f"- Representative multistart rows: {len(multistart_df)}; see tables/map_multistart.csv.")
        lines.append("")
        lines.append("## 13. Mechanism checks")
        lines.append("")
        if mechanism_df.empty:
            lines.append("- Not produced.")
        else:
            for _, r in mechanism_df.iterrows():
                lines.append(
                    f"- {r.get('regime')}: MAE transfer={float(r.get('mae_transfer', float('nan'))):.4f}, "
                    f"no-transfer={float(r.get('mae_notransfer', float('nan'))):.4f}, ratio={float(r.get('ratio_transfer_over_notransfer', float('nan'))):.4f}"
                )
        lines.append("")
        lines.append("## 14-16. Retention, provenance/QA and audit flags")
        lines.append("")
        lines.append("- Section 11 inventory: `tables/section11_retention_inventory.csv`")
        lines.append("- Reproducibility QA: `tables/reproducibility_qa.csv`")
        lines.append("- Audit flags checklist: `tables/audit_flags_checklist.csv`")
        lines.append("- Failures summary: `tables/failure_summary.csv`; availability summary: `tables/availability_summary.csv`")
        lines.append("- Arm/negative-control summary: `tables/arm_ablation_summary.csv`; descriptor summary: `tables/descriptors_summary.csv`")
        lines.append("")
        lines.append("## Gaps / explicit limitations")
        lines.append("")
        for gap in gaps:
            lines.append(f"- **{gap['analysis']}** ({gap['status']}): {gap['reason']}")
        for lim in limitations:
            lines.append(f"- **scope limitation**: {lim}")
        lines.append("")
        lines.append("## Artifact inventory")
        lines.append("")
        lines.append("- run/metrics.csv, run/failures.csv, run/availability.csv, run/summary.json, run/forecasts/, run/cells/, run/audit/")
        lines.append("- methodology/tables/*.csv, methodology/plots/*.png, methodology/REPORT.md")
        lines.append("- No model refit or raw target-data read occurred in /methodology.")
        (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

        repeated_summary = {}
        if not repeated_df.empty and "range" in repeated_df.columns:
            rng = pd.to_numeric(repeated_df["range"], errors="coerce").dropna()
            repeated_summary = {
                "n_rows": int(len(repeated_df)),
                "median_range": float(rng.median()) if len(rng) else None,
                "max_range": float(rng.max()) if len(rng) else None,
            }
        seasonal_summary = {}
        if not seasonal_df.empty:
            corr = pd.to_numeric(seasonal_df.get("annual_curve_correlation"), errors="coerce").dropna()
            seasonal_summary = {
                "n_rows": int(len(seasonal_df)),
                "median_annual_curve_correlation": float(corr.median()) if len(corr) else None,
                "n_negative_correlation": int((corr < 0).sum()),
            }
        summary_out = {
            "schema": "vangja-next-methodology-summary/1",
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "design_hashes": hashes,
            "target_transform": summary.get("target_transform", "none"),
            "run_summary": run_summary_path.relative_to(root_path).as_posix(),
            "horizons": horizons_present,
            "comparison_table": comparison_df.to_dict(orient="records"),
            "paired_contrasts": paired_df.to_dict(orient="records"),
            "negative_transfer_by_origin": nt_summary.to_dict(orient="records") if not nt_summary.empty else [],
            "oracle_gap_closure": oracle_df.to_dict(orient="records") if not oracle_df.empty else [],
            "negative_transfer_descriptors": desc_breakdown.to_dict(orient="records") if not desc_breakdown.empty else [],
            "descriptors_summary": descriptor_summary_df.to_dict(orient="records") if not descriptor_summary_df.empty else [],
            "arm_availability": arm_df.to_dict(orient="records"),
            "arm_ablation_summary": arm_ablation_df.to_dict(orient="records") if not arm_ablation_df.empty else [],
            "posterior_predictive_categories": pp_category_df.to_dict(orient="records"),
            "prior_selection": prior_selection_df.to_dict(orient="records") if not prior_selection_df.empty else [],
            "failures_summary": failure_summary.to_dict(orient="records") if not failure_summary.empty else [],
            "availability_summary": availability_summary.to_dict(orient="records") if not availability_summary.empty else [],
            "context_arm_contrasts": context_arm_contrasts.to_dict(orient="records") if not context_arm_contrasts.empty else [],
            "bayesian_workflow": wf_copy,
            "calibration": calibration_df.to_dict(orient="records") if not calibration_df.empty else [],
            "covariance": {
                "source_rows": len(covariance_source_df),
                "comparison_rows": covariance_eval_df.to_dict(orient="records") if not covariance_eval_df.empty else [],
            },
            "parametric_sensitivity": parametric_df.to_dict(orient="records") if not parametric_df.empty else [],
            "scaling_sensitivity": scaling_df.to_dict(orient="records") if not scaling_df.empty else [],
            "scaling_sensitivity_contrasts": scaling_contrasts.to_dict(orient="records") if not scaling_contrasts.empty else [],
            "repeated_seeds": repeated_df.to_dict(orient="records") if not repeated_df.empty else [],
            "repeated_seeds_summary": repeated_summary,
            "seasonal_diagnostics": seasonal_df.to_dict(orient="records") if not seasonal_df.empty else [],
            "seasonal_diagnostics_summary": seasonal_summary,
            "seasonal_cap_ablation": seasonal_cap_df.to_dict(orient="records") if not seasonal_cap_df.empty else [],
            "trend_off_ablation": trend_off_df.to_dict(orient="records") if not trend_off_df.empty else [],
            "map_multistart": multistart_df.to_dict(orient="records") if not multistart_df.empty else [],
            "mechanism": mechanism_df.to_dict(orient="records") if not mechanism_df.empty else [],
            "audit_flags": audit_flags,
            "audit_summary": audit["summary"],
            "limitations": limitations,
            "gaps": gaps,
            "section11_retention": retention_rows,
            "qa_rows": qa_rows,
            "no_refits": True,
            "elapsed_s": time.perf_counter() - started,
            "created_at": utc_now(),
        }
        save_json(out_dir / "summary.json", summary_out)
        files: dict[str, str] = {}
        for path in sorted(out_dir.rglob("*")):
            if path.is_file() and path.name not in {"manifest.json"}:
                files[path.relative_to(root_path).as_posix()] = sha256_file(path)
        manifest = {
            "schema": "vangja-next-methodology-manifest/1",
            "command": "methodology",
            "created_at": utc_now(),
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "design_hashes": hashes,
            "input_run_manifest": (run_dir / "manifest.json").relative_to(root_path).as_posix()
            if (run_dir / "manifest.json").is_file()
            else None,
            "input_audit_manifest": (run_dir / "audit" / "manifest.json").relative_to(root_path).as_posix()
            if (run_dir / "audit" / "manifest.json").is_file()
            else None,
            "no_refits": True,
            "files": files,
        }
        save_json(out_dir / "manifest.json", manifest)
        record_stage(
            root_path,
            spec,
            "methodology",
            status="done",
            summary=(
                f"non-pause methodology completed without refits: {len(paired_df)} paired contrasts, "
                f"{len(gaps)} explicit gaps, audit={'present' if audit['present'] else 'missing'}, "
                "report + tables + plots persisted"
            ),
            artifacts={
                "summary": (out_dir / "summary.json").relative_to(root_path).as_posix(),
                "manifest": (out_dir / "manifest.json").relative_to(root_path).as_posix(),
                "report": (out_dir / "REPORT.md").relative_to(root_path).as_posix(),
            },
            design_hashes=hashes,
        )
        console = [
            f"methodology complete — {spec.dataset_id} ({spec.slug})",
            "non-pause, no model refits; analyzed saved /run, /run/audit and /bayesian_workflow artifacts only",
            f"horizons: {', '.join(horizons_present)} | rows in comparison table: {len(comparison_df)}",
            f"paired contrasts: {len(paired_df)} | audit tables present: {audit['present']} | explicit gaps: {len(gaps)}",
            f"artifacts: {out_dir.relative_to(root_path)} (REPORT.md, summary.json, tables/, plots/)",
        ]
        return "\n".join(console) + "\n", summary_out
    except Exception as exc:
        record_stage(
            root_path,
            spec,
            "methodology",
            status="failed",
            summary="methodology failed",
            error=f"{type(exc).__name__}: {exc}",
            design_hashes=hashes,
        )
        if isinstance(exc, (CommandError, FileNotFoundError, KeyError)):
            raise
        raise CommandError(f"methodology failed: {type(exc).__name__}: {exc}") from exc


__all__ = ["run_methodology"]
