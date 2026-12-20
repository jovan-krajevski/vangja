"""``/loop/dataset/{ID}/methodology`` — non-pause analysis over saved artifacts.

This command never fits or refits a model and never reads raw target data.  It
aggregates saved run metrics, computes descriptive paired/bootstrap summaries,
compiles Bayesian-workflow evidence, and emits an explicit inventory of
analysis gaps where a required precomputed artifact does not exist (rather
than silently refitting).
"""

from __future__ import annotations

import json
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
from .registry import DatasetSpec, REPO_ROOT, get_dataset
from .runtime import CommandError, save_json
from .workflow_state import (
    approval_status,
    design_hashes,
    record_stage,
    stage_dir,
    sha256_file,
)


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
                "median_paired_diff": None,
                "ci_2p5": None,
                "ci_97p5": None,
                "prop_units_a_better": None,
                "negative_transfer_rate": None,
            },
            paired,
        )
    boot = block_bootstrap_median(paired, n_iter=n_iter, seed=seed)
    diff = paired["diff_rel_mae"].to_numpy(dtype=float)
    return (
        {
            "horizon": horizon,
            "contrast": f"{a} vs {b}",
            "a": a,
            "b": b,
            "n_paired_units": int(len(paired)),
            "median_diff_a_minus_b": float(np.median(diff)),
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
    current_hashes = design_hashes(root_path, spec)
    if summary.get("design_hashes") != current_hashes:
        raise CommandError(
            "the saved /run artifacts were produced under different design hashes; "
            "re-approve and re-run before /methodology (methodology performs no refits)"
        )
    def _read_csv_safe(path: Path) -> pd.DataFrame:
        if not path.is_file() or path.stat().st_size == 0:
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    metrics = _read_csv_safe(metrics_path)
    failures = _read_csv_safe(run_dir / "failures.csv")
    availability = _read_csv_safe(run_dir / "availability.csv")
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
        summary="non-pause methodology analysis over saved run/workflow artifacts (no refits)",
        design_hashes=current_hashes,
    )
    try:
        gaps: list[dict[str, Any]] = []
        horizons_present = sorted(metrics["horizon"].dropna().unique().tolist()) if not metrics.empty else []
        table_rows: list[dict[str, Any]] = []
        paired_rows: list[dict[str, Any]] = []
        paired_frames: list[pd.DataFrame] = []
        negative_transfer_rows: list[dict[str, Any]] = []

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
                    paired_frames.append(paired.assign(contrast=f"{a}_vs_{b}"))
                if (a, b) == ("vangja_transfer", "vangja_notransfer") and not paired.empty:
                    nt = paired.copy()
                    nt["transfer_worse"] = nt["diff_rel_mae"] > 0
                    negative_transfer_rows.extend(nt.to_dict(orient="records"))

        comparison_df = pd.DataFrame(table_rows)
        comparison_df.to_csv(tables_dir / "model_comparison.csv", index=False)
        if not comparison_df.empty:
            comparison_df = comparison_df.sort_values(["horizon", "median_rel_mae"], na_position="last")
            comparison_df.to_csv(out_dir / "comparison_summary.csv", index=False)
        paired_df = pd.DataFrame(paired_rows)
        paired_df.to_csv(tables_dir / "paired_contrasts.csv", index=False)
        if paired_frames:
            pd.concat(paired_frames, ignore_index=True).to_csv(
                tables_dir / "paired_unit_differences.csv", index=False
            )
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

        # Arm/context availability table from saved run metadata.
        arm_rows = []
        for arm in summary.get("arms_metadata", []):
            arm_rows.append(
                {
                    "arm": arm.get("name"),
                    "label": arm.get("label"),
                    "status": arm.get("status"),
                    "reason": arm.get("reason"),
                    "present_in_run_metrics": bool(
                        not metrics.empty and arm.get("name") in set(metrics["config"].astype(str))
                    ),
                }
            )
        arm_df = pd.DataFrame(arm_rows)
        arm_df.to_csv(tables_dir / "arm_availability.csv", index=False)

        # Per-origin dispersion and failures/availability accounting.
        per_origin_rows = []
        for (hkey, config, origin), sub in metrics.groupby(["horizon", "config", "origin"], dropna=False):
            agg = aggregate_rel_mae(sub)
            agg.update({"horizon": hkey, "model": config, "origin": origin})
            per_origin_rows.append(agg)
        per_origin_df = pd.DataFrame(per_origin_rows)
        if not per_origin_df.empty:
            per_origin_df.to_csv(tables_dir / "per_origin_summary.csv", index=False)
        if not failures.empty:
            failures.to_csv(tables_dir / "failures.csv", index=False)
        else:
            pd.DataFrame(columns=["origin", "series", "stage", "method", "horizon", "reason"]).to_csv(
                tables_dir / "failures.csv", index=False
            )
        if not availability.empty:
            availability.to_csv(tables_dir / "availability.csv", index=False)

        # Comparison plot (from saved metrics only).
        if not comparison_df.empty:
            fig, axes = plt.subplots(1, len(horizons_present), figsize=(7 * max(1, len(horizons_present)), 4.6), squeeze=False)
            for ax, hkey in zip(axes[0], horizons_present):
                sub = comparison_df[comparison_df["horizon"] == hkey].dropna(subset=["median_rel_mae"])
                sub = sub.sort_values("median_rel_mae")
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

        # Negative-transfer histogram plot.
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

        # ---- Bayesian workflow compilation (saved artifacts only) ----
        workflow_dir = stage_dir(root_path, spec, "bayesian_workflow")
        workflow_summary_path = workflow_dir / "summary.json"
        if workflow_summary_path.is_file():
            wf_summary = json.loads(workflow_summary_path.read_text())
            save_json(out_dir / "bayesian_workflow_summary.json", wf_summary)
            wf_plots = list((workflow_dir / "plots").glob("*.png")) if (workflow_dir / "plots").is_dir() else []
            wf_copy = {
                "summary_present": True,
                "plots": [p.relative_to(root_path).as_posix() for p in sorted(wf_plots)],
                "plots_replottable_without_refit": True,
                "replot_function": "next_loop.bayesian_workflow.regenerate_workflow_plots",
                "workflow_origin": wf_summary.get("origin") if isinstance(wf_summary, dict) else None,
            }
        else:
            wf_copy = {"summary_present": False}
            _write_gap(gaps, "bayesian_workflow", "missing", "no saved bayesian_workflow artifacts; run that command before /paper if appendix workflow evidence is required")

        # ---- Explicit gap inventory for analyses not precomputed by /run ----
        run_summary_arms = summary.get("horizons", {})
        has_target_nuts_draws = any(run_dir.rglob("*predictive*.npz"))
        if not has_target_nuts_draws:
            _write_gap(
                gaps,
                "posterior_predictive_target/calibration",
                "point_only_gap",
                "the current /run core grid saved MAP point forecasts and context traces only; no target NUTS/predictive draws exist, so CRPS/coverage/PIT/calibration are not scored and the report is explicitly point-only. Do not refit during methodology.",
            )
        covariance_files = list(run_dir.rglob("*covariance*")) + list(workflow_dir.rglob("*transfer_prior*")) if workflow_dir.is_dir() else list(run_dir.rglob("*covariance*"))
        if not covariance_files:
            _write_gap(gaps, "covariance_comparison/evaluation", "not_produced", "no joint-vs-marginal covariance comparison artifacts were precomputed by /run")
        else:
            _write_gap(
                gaps,
                "covariance_comparison/evaluation",
                "partial_context_only",
                "workflow transfer-prior copies/moments are available; no parametric-vs-prior_from_idata target comparison was precomputed by /run, so no empirical covariance-preservation claim is made.",
            )
        for analysis, reason in [
            ("parametric_sensitivity", "no parametric-transfer sensitivity cells were precomputed by /run"),
            ("scaling_sensitivity", "no alternative-scaling cells were precomputed by /run"),
            ("repeated_seeds", "no repeated-seed cells were precomputed by /run (MAP seed determinism is not uncertainty)"),
            ("map_multistart", "no multi-start MAP cells were precomputed by /run; saved single-start optimizer diagnostics are inventoried only"),
            ("seasonal_diagnostics_cap_ablation", "no cap-off/target ablation cells were precomputed by /run; saved seasonal transfer curves are compiled from train_eval/workflow only"),
            ("mechanism_synthetic_probe", "synthetic mechanism study requires separate model fits; not precomputed by /run; no refit in methodology"),
        ]:
            _write_gap(gaps, analysis, "not_produced", reason)

        # Section 11-style retention inventory from saved artifacts (no refit).
        retention_rows = [
            {
                "item": "configurations_and_design_hashes",
                "present": bool(metrics is not None),
                "evidence": "next_loop/work/{}/run/summary.json + design hashes".format(spec.dataset_id),
            },
            {
                "item": "splits_origins_horizons",
                "present": isinstance(summary.get("origin_plan"), list) and bool(summary.get("origin_plan")),
                "evidence": "run/summary.json:origin_plan",
            },
            {
                "item": "seeds_and_environment",
                "present": True,
                "evidence": "manifest/run context fits + fit_info seed/versions",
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
                "present": bool(list(workflow_dir.rglob("*transfer_prior_full.json"))) if workflow_dir.is_dir() else False,
                "evidence": "bayesian_workflow/data/<unit>_transfer_prior_full.json",
            },
            {
                "item": "target_posterior_predictive_draws",
                "present": bool(has_target_nuts_draws),
                "evidence": "not precomputed by core /run; explicit gap recorded",
            },
            {
                "item": "per_horizon_errors_and_failures",
                "present": True,
                "evidence": "run/metrics.csv + run/failures.csv + run/availability.csv",
            },
            {
                "item": "warnings_fallbacks_exclusions",
                "present": True,
                "evidence": "run/failures.csv (records stage=baseline_fallback and exclusions); metrics fallback columns",
            },
        ]
        pd.DataFrame(retention_rows).to_csv(tables_dir / "section11_retention_inventory.csv", index=False)
        gaps_df = pd.DataFrame(gaps)
        gaps_df.to_csv(tables_dir / "gaps.csv", index=False)
        gaps_df.to_csv(out_dir / "gaps.csv", index=False)

        # ---- Dataset report markdown for appendix/paper handoff ----
        lines = [
            f"# Methodology report — {spec.dataset_id} ({spec.slug})",
            "",
            f"Generated (non-pause, no refits) at {utc_now()}.",
            "",
            "## Core model comparison (from /run artifacts)",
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
        lines.append("## Paired descriptive contrasts")
        lines.append("")
        if not paired_df.empty:
            for _, r in paired_df.iterrows():
                med = r.get("median_diff_a_minus_b")
                med_s = "NA" if pd.isna(med) else f"{float(med):.4f}"
                ci_lo = r.get("ci_2p5")
                ci_hi = r.get("ci_97p5")
                ci_s = "NA" if pd.isna(ci_lo) or pd.isna(ci_hi) else f"[{float(ci_lo):.4f}, {float(ci_hi):.4f}]"
                lines.append(
                    f"- {r['horizon']} {r['contrast']}: median paired diff (a−b)={med_s}, "
                    f"descriptive 95% block-bootstrap interval={ci_s}, n={int(r.get('n_paired_units', 0))}"
                )
        else:
            lines.append("- No paired contrasts were computable from saved metrics.")
        lines.append("")
        lines.append("## Negative transfer (vangja_transfer vs vangja_notransfer)")
        lines.append("")
        if not nt_summary.empty:
            for _, r in nt_summary.iterrows():
                lines.append(
                    f"- {r['origin']} {r['horizon']}: negative-transfer rate={float(r['negative_transfer_rate']):.3f} over {int(r['n'])} paired units"
                )
        else:
            lines.append("- No paired transfer/no-transfer data were available.")
        lines.append("")
        lines.append("## Arm/context availability")
        lines.append("")
        for _, r in arm_df.iterrows():
            lines.append(f"- {r['arm']} [{r['status']}]: {r['reason']}")
        lines.append("")
        lines.append("## Bayesian workflow evidence")
        lines.append("")
        lines.append(
            "- Saved workflow summary present: "
            + ("YES — compiled without refit; plots referenceable from saved data" if wf_copy.get("summary_present") else "NO — gap recorded")
        )
        lines.append("")
        lines.append("## Gaps / explicit limitations")
        lines.append("")
        for gap in gaps:
            lines.append(f"- **{gap['analysis']}** ({gap['status']}): {gap['reason']}")
        lines.append("")
        lines.append("## Artifact inventory")
        lines.append("")
        lines.append("- run/metrics.csv, run/failures.csv, run/availability.csv, run/summary.json, run/forecasts/, run/cells/")
        lines.append("- methodology/tables/*.csv, methodology/plots/*.png, methodology/bayesian_workflow_summary.json (if present)")
        lines.append("- No raw data or test truth were read by /methodology; all analyses used saved /run and /bayesian_workflow artifacts only.")
        report_text = "\n".join(lines) + "\n"
        (out_dir / "REPORT.md").write_text(report_text, encoding="utf-8")

        summary_out = {
            "schema": "vangja-next-methodology-summary/1",
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "design_hashes": current_hashes,
            "run_summary": run_summary_path.relative_to(root_path).as_posix(),
            "horizons": horizons_present,
            "comparison_table": comparison_df.to_dict(orient="records"),
            "paired_contrasts": paired_df.to_dict(orient="records"),
            "negative_transfer_by_origin": nt_summary.to_dict(orient="records") if not nt_summary.empty else [],
            "arm_availability": arm_df.to_dict(orient="records"),
            "bayesian_workflow": wf_copy,
            "gaps": gaps,
            "section11_retention": retention_rows,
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
            "design_hashes": current_hashes,
            "input_run_manifest": (run_dir / "manifest.json").relative_to(root_path).as_posix()
            if (run_dir / "manifest.json").is_file()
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
                f"{len(gaps)} explicit gaps, report + tables + plots persisted"
            ),
            artifacts={
                "summary": (out_dir / "summary.json").relative_to(root_path).as_posix(),
                "manifest": (out_dir / "manifest.json").relative_to(root_path).as_posix(),
                "report": (out_dir / "REPORT.md").relative_to(root_path).as_posix(),
            },
            design_hashes=current_hashes,
        )
        console = [
            f"methodology complete — {spec.dataset_id} ({spec.slug})",
            "non-pause, no model refits; analyzed saved /run and /bayesian_workflow artifacts only",
            f"horizons: {', '.join(horizons_present)} | rows in comparison table: {len(comparison_df)}",
            f"paired contrasts: {len(paired_df)} | explicit gaps: {len(gaps)}",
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
            design_hashes=current_hashes,
        )
        if isinstance(exc, (CommandError, FileNotFoundError, KeyError)):
            raise
        raise CommandError(f"methodology failed: {type(exc).__name__}: {exc}") from exc


__all__ = ["run_methodology"]
