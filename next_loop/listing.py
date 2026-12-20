"""Format ``/loop/dataset/list`` from persisted workflow state and run results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import read_json
from .registry import DatasetSpec, REPO_ROOT, all_datasets
from .workflow_state import approval_status, stage_dir, state_with_approval


MODEL_LABELS = (
    ("vangja_transfer", "Vangja+PP+transfer"),
    ("vangja_notransfer", "TimeSeers-like (PP,no transfer)"),
    ("vangja_target_only", "Prophet-like (target-only)"),
)


def extract_horizon_metrics(summary: dict[str, Any] | None, horizon: str) -> dict[str, Any] | None:
    if not isinstance(summary, dict):
        return None
    horizons = summary.get("horizons")
    if isinstance(horizons, dict):
        h = horizons.get(horizon) or horizons.get(horizon.upper())
        if isinstance(h, dict):
            return h
    # Also accept a direct ``metrics`` map keyed by horizon.
    metrics = summary.get("metrics")
    if isinstance(metrics, dict):
        h = metrics.get(horizon) or metrics.get(horizon.upper())
        if isinstance(h, dict):
            return h
    return None


def _metric_value(entry: Any) -> float | None:
    if isinstance(entry, (int, float)) and not isinstance(entry, bool):
        return float(entry)
    if isinstance(entry, dict):
        for key in ("median_rel_mae", "median", "value", "median_relative_mae"):
            value = entry.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
    return None


def _format_metric(entry: Any) -> str:
    value = _metric_value(entry)
    if value is None:
        return "pending"
    return f"{value:.4f}"


def _format_best_baseline(entry: Any) -> str:
    if not isinstance(entry, dict):
        value = _metric_value(entry)
        return "pending" if value is None else f"{value:.4f}"
    value = _metric_value(entry)
    name = entry.get("name") or entry.get("baseline") or entry.get("baseline_name") or "best baseline"
    if value is None:
        return "pending"
    return f"{value:.4f} ({name})"


def format_dataset_block(
    root: Path,
    spec: DatasetSpec,
    *,
    state: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
) -> str:
    if state is None:
        state = state_with_approval(root, spec)
    if summary is None:
        run_summary_path = stage_dir(root, spec, "run") / "summary.json"
        summary = read_json(run_summary_path)
    approved, _, _ = approval_status(root, spec)
    run_state = state.get("stages", {}).get("run", {})
    run_status = run_state.get("status") if isinstance(run_state, dict) else "not_run"
    design_status = "approved" if approved else ("stale" if state.get("approval", {}).get("stale") else "pending")
    lines = [
        f"- **{spec.dataset_id} / {spec.slug}** — {spec.title} "
        f"[design: {design_status}; run: {run_status}]",
    ]
    for hkey, hlabel in (("T1", "T1 91d-equiv"), ("T2", "T2 365d-equiv")):
        hdata = extract_horizon_metrics(summary, hkey)
        # Use dataset-specific horizon labels if present in summary.
        if isinstance(summary, dict) and isinstance(summary.get("horizon_labels"), dict):
            hlabel = summary["horizon_labels"].get(hkey, hlabel)
        parts = []
        if isinstance(hdata, dict):
            for key, label in MODEL_LABELS:
                parts.append(f"{label}={_format_metric(hdata.get(key))}")
            parts.append(f"best baseline={_format_best_baseline(hdata.get('best_baseline'))}")
        else:
            for _key, label in MODEL_LABELS:
                parts.append(f"{label}=pending")
            parts.append("best baseline=pending")
        lines.append(f"  - **{hlabel}:** " + " | ".join(parts))
    return "\n".join(lines)


def render_list(root: Path | str | None = None) -> str:
    root_path = Path(root) if root is not None else REPO_ROOT
    lines = [
        "# Datasets — current status and metrics",
        "",
        "Metrics shown when a dataset has completed `/run`: dataset-level median Relative MAE vs persistence (lower is better) on both planned horizons for Vangja + partial pooling + transfer, the TimeSeers-like model (Vangja + partial pooling, no transfer), the Prophet-like model (target-only), and the best mandatory baseline. Pending means no test results exist yet.",
        "",
    ]
    for spec in all_datasets():
        lines.append(format_dataset_block(root_path, spec))
    lines.append("")
    lines.append(
        "Managed only by explicit `/loop/dataset/{ID}/{COMMAND}` commands; no dataset is advanced automatically. Use `/loop/dataset/{ID}/explain` for the dataset/model/scaling/pooling explanation."
    )
    return "\n".join(lines) + "\n"


__all__ = ["render_list", "format_dataset_block", "extract_horizon_metrics"]
