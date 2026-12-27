"""Regression tests for audit plan fingerprints and stale-artifact resume.

A changed design/plan or core input must archive the previous ``run/audit``
tree and run fresh; a matching fingerprint preserves the existing per-artifact
resume behaviour.  No model is fitted and no dataset is loaded: the audit
heavyweights are monkeypatched to fail if unexpectedly invoked during resume.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from next_loop import audit as A
from next_loop.registry import get_dataset

ORIGIN = "2016-04-01"
CODE = "Fridge [kW]"
ORIGIN_PLAN = [(pd.Timestamp(ORIGIN), [("T1", 260)])]
DESIGN_HASHES_A = {
    "next_loop/design/DESIGN_COMMON.md": "a" * 64,
    "next_loop/design/DESIGN_SUMMARY.md": "b" * 64,
    "next_loop/design/smart_home_DESIGN.md": "c" * 64,
}
DESIGN_HASHES_B = {**DESIGN_HASHES_A, "next_loop/design/smart_home_DESIGN.md": "d" * 64}


class _FakeAdapter:
    shared_context = True
    target_transform = "none"

    def __init__(self, provenance=None):
        self._provenance = {"files": {}} if provenance is None else provenance

    def load_context(self, code, origin):
        origin = pd.Timestamp(origin)
        dates = pd.date_range(
            origin - pd.Timedelta(days=150), origin - pd.Timedelta(days=1), freq="D"
        )
        return pd.DataFrame(
            {
                "ds": dates,
                "y": 10.0 + 3.0 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25),
            }
        )

    def context_arm_frame(self, arm, code, origin, ctx_frame, all_targets, eligible_codes):
        return ctx_frame.copy()

    def provenance_snapshot(self):
        return self._provenance


def _targets():
    dates = pd.date_range("2015-12-01", "2016-12-31", freq="D")
    return {
        CODE: pd.DataFrame(
            {
                "ds": dates,
                "y": 2.0 + 0.01 * np.arange(len(dates)),
            }
        )
    }


def _templates():
    from vangja import FourierSeasonality, LinearTrend

    context = LinearTrend(n_changepoints=0) + FourierSeasonality(365.25, 2)
    target = LinearTrend(n_changepoints=0) + FourierSeasonality(365.25, 3)
    return context, target


def _write_core_cell(out_dir: Path, trace_bytes: bytes = b"trace-v1") -> Path:
    cell_dir = out_dir / "cells" / ORIGIN / CODE
    cell_dir.mkdir(parents=True, exist_ok=True)
    (cell_dir / "context_trace_posterior.npz").write_bytes(trace_bytes)
    (cell_dir / "target_vangja_transfer.json").write_text(
        json.dumps({"map_approx": {}, "groups": {"0": CODE}}), encoding="utf-8"
    )
    return cell_dir


def _scale_artifact(rel_mae: float) -> dict:
    return {
        "metrics": [
            {
                "series": CODE,
                "origin": ORIGIN,
                "horizon": "T1",
                "config": "scaling_minmax",
                "rel_mae": rel_mae,
            }
        ],
        "context_diagnostics_ok": True,
        "context_diagnostics_reason": "synthetic",
    }


def _patch_heavy(monkeypatch, calls: list[str]) -> None:
    def refuse(name):
        def _inner(*args, **kwargs):
            calls.append(name)
            raise RuntimeError(f"{name} unexpectedly invoked")

        return _inner

    monkeypatch.setattr(A, "_synthetic_mechanism_probe", lambda *a, **k: [])
    monkeypatch.setattr(A, "load_trace_npz", lambda path: SimpleNamespace(path=str(path)))
    monkeypatch.setattr(A, "fit_context_model", refuse("fit_context_model"))
    monkeypatch.setattr(A, "fit_target_map", refuse("fit_target_map"))
    monkeypatch.setattr(A, "fit_target_nuts", refuse("fit_target_nuts"))
    monkeypatch.setattr(
        A,
        "annual_component_raw",
        lambda *a, **k: (
            np.zeros(3),
            {"amplitude": 0.0, "peak_date": "2017-01-01", "trough_date": "2017-07-01"},
        ),
    )
    monkeypatch.setattr(A, "release_fit_memory", lambda: None)
    monkeypatch.setattr(A, "maybe_restart_for_memory", lambda: None)


def _fingerprint(out_dir: Path, design_hashes: dict[str, str], adapter):
    spec = get_dataset("dev/smart_home")
    context_template, target_template = _templates()
    all_cells = A._core_cells(out_dir, ORIGIN_PLAN, spec)
    rep_cells = A._representative_cells(all_cells, spec)
    return A.audit_plan_fingerprint(
        spec=spec,
        design_hashes=design_hashes,
        target_transform="none",
        seed=42,
        origin_plan=ORIGIN_PLAN,
        all_cells=all_cells,
        rep_cells=rep_cells,
        context_template=context_template,
        target_template=target_template,
        all_targets=_targets(),
        adapter=adapter,
        out_dir=out_dir,
    )


def _write_matching_plan(audit_dir: Path, fingerprint: dict, design_hashes: dict) -> None:
    spec = get_dataset("dev/smart_home")
    audit_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "schema": A.AUDIT_SCHEMA,
        "plan_version": A.AUDIT_PLAN_VERSION,
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "design_hashes": design_hashes,
        "target_transform": "none",
        "seed": 42,
        "plan_fingerprint": fingerprint,
        "plan_fingerprint_sha256": A._fingerprint_sha256(fingerprint),
    }
    (audit_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")


def test_audit_plan_fingerprint_is_deterministic_and_tracks_inputs(tmp_path, monkeypatch):
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    cell_dir = _write_core_cell(out_dir)
    adapter = _FakeAdapter()
    base = _fingerprint(out_dir, DESIGN_HASHES_A, adapter)
    assert base == _fingerprint(out_dir, DESIGN_HASHES_A, adapter)
    assert A._fingerprint_sha256(base) == A._fingerprint_sha256(
        _fingerprint(out_dir, DESIGN_HASHES_A, adapter)
    )

    # Design change.
    assert _fingerprint(out_dir, DESIGN_HASHES_B, adapter) != base

    # Origin / cell horizon-case changes.
    spec = get_dataset("dev/smart_home")
    ctx_t, tgt_t = _templates()
    cells = A._core_cells(out_dir, ORIGIN_PLAN, spec)
    rep_cells = A._representative_cells(cells, spec)
    changed_horizon_plan = [(pd.Timestamp(ORIGIN), [("T1", 169)])]
    changed_horizon = A.audit_plan_fingerprint(
        spec=spec,
        design_hashes=DESIGN_HASHES_A,
        target_transform="none",
        seed=42,
        origin_plan=changed_horizon_plan,
        all_cells=A._core_cells(out_dir, changed_horizon_plan, spec),
        rep_cells=rep_cells,
        context_template=ctx_t,
        target_template=tgt_t,
        all_targets=_targets(),
        adapter=adapter,
        out_dir=out_dir,
    )
    assert changed_horizon != base
    changed_seed = A.audit_plan_fingerprint(
        spec=spec,
        design_hashes=DESIGN_HASHES_A,
        target_transform="none",
        seed=7,
        origin_plan=ORIGIN_PLAN,
        all_cells=cells,
        rep_cells=rep_cells,
        context_template=ctx_t,
        target_template=tgt_t,
        all_targets=_targets(),
        adapter=adapter,
        out_dir=out_dir,
    )
    assert changed_seed != base
    changed_transform = A.audit_plan_fingerprint(
        spec=spec,
        design_hashes=DESIGN_HASHES_A,
        target_transform="log1p",
        seed=42,
        origin_plan=ORIGIN_PLAN,
        all_cells=cells,
        rep_cells=rep_cells,
        context_template=ctx_t,
        target_template=tgt_t,
        all_targets=_targets(),
        adapter=adapter,
        out_dir=out_dir,
    )
    assert changed_transform != base

    # Repeated seeds / multistart constants.
    monkeypatch.setattr(A, "REPEATED_SEEDS", (42, 7))
    assert _fingerprint(out_dir, DESIGN_HASHES_A, adapter) != base
    monkeypatch.setattr(A, "REPEATED_SEEDS", (42, 20240816, 7))
    monkeypatch.setattr(A, "MULTISTART_STARTS", 3)
    assert _fingerprint(out_dir, DESIGN_HASHES_A, adapter) != base
    monkeypatch.setattr(A, "MULTISTART_STARTS", 5)

    # Core trace hash, target data and template changes.
    (cell_dir / "context_trace_posterior.npz").write_bytes(b"trace-v2")
    assert _fingerprint(out_dir, DESIGN_HASHES_A, adapter) != base
    (cell_dir / "context_trace_posterior.npz").write_bytes(b"trace-v1")
    changed_targets = _targets()
    changed_targets[CODE].loc[0, "y"] = 999.0
    changed_targets_fp = A.audit_plan_fingerprint(
        spec=spec,
        design_hashes=DESIGN_HASHES_A,
        target_transform="none",
        seed=42,
        origin_plan=ORIGIN_PLAN,
        all_cells=cells,
        rep_cells=rep_cells,
        context_template=ctx_t,
        target_template=tgt_t,
        all_targets=changed_targets,
        adapter=adapter,
        out_dir=out_dir,
    )
    assert changed_targets_fp != base
    from vangja import FourierSeasonality, LinearTrend

    changed_template = LinearTrend(n_changepoints=1) + FourierSeasonality(365.25, 3)
    changed_template_fp = A.audit_plan_fingerprint(
        spec=spec,
        design_hashes=DESIGN_HASHES_A,
        target_transform="none",
        seed=42,
        origin_plan=ORIGIN_PLAN,
        all_cells=cells,
        rep_cells=rep_cells,
        context_template=ctx_t,
        target_template=changed_template,
        all_targets=_targets(),
        adapter=adapter,
        out_dir=out_dir,
    )
    assert changed_template_fp != base
    # Sanity: restoring the inputs restores the fingerprint.
    assert _fingerprint(out_dir, DESIGN_HASHES_A, adapter) == base


def test_stale_audit_is_archived_and_not_reused(tmp_path, monkeypatch):
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    _write_core_cell(out_dir)
    audit_dir = out_dir / "audit"
    old_cell_dir = audit_dir / "cells" / ORIGIN / CODE
    old_cell_dir.mkdir(parents=True)
    (audit_dir / "old_marker.txt").write_text("stale evidence", encoding="utf-8")
    old_metrics_path = old_cell_dir / "scaling_minmax_metrics.json"
    old_metrics_path.write_text(json.dumps(_scale_artifact(99.9)), encoding="utf-8")
    spec = get_dataset("dev/smart_home")
    ctx_t, tgt_t = _templates()
    adapter = _FakeAdapter()
    old_fp = _fingerprint(out_dir, DESIGN_HASHES_A, adapter)
    _write_matching_plan(audit_dir, old_fp, DESIGN_HASHES_A)

    calls: list[str] = []
    _patch_heavy(monkeypatch, calls)
    summary = A.run_audit_suite(
        root_path=tmp_path,
        spec=spec,
        out_dir=out_dir,
        origin_plan=ORIGIN_PLAN,
        context_template=ctx_t,
        target_template=tgt_t,
        all_targets=_targets(),
        adapter=adapter,
        design_hashes=DESIGN_HASHES_B,
        seed=42,
        resume=True,
    )

    # Old audit tree was moved intact to the archive, never left in audit/.
    assert summary["archived_stale_audit"] is not None
    archive_path = out_dir / summary["archived_stale_audit"]
    assert (archive_path / "old_marker.txt").read_text(encoding="utf-8") == "stale evidence"
    assert json.loads(
        (archive_path / "cells" / ORIGIN / CODE / "scaling_minmax_metrics.json").read_text(
            encoding="utf-8"
        )
    ) == _scale_artifact(99.9)
    assert not (audit_dir / "old_marker.txt").exists()
    assert json.loads((audit_dir / "plan.json").read_text(encoding="utf-8"))[
        "plan_fingerprint"
    ] != old_fp

    # Fresh audit attempted the scaling fit instead of reusing stale sentinel.
    assert "fit_context_model" in calls
    metrics_text = (audit_dir / "tables" / "audit_metrics.csv").read_text(encoding="utf-8")
    assert "99.9" not in metrics_text
    new_plan = json.loads((audit_dir / "plan.json").read_text(encoding="utf-8"))
    assert new_plan["design_hashes"] == DESIGN_HASHES_B
    assert new_plan["plan_version"] == A.AUDIT_PLAN_VERSION
    assert new_plan["plan_fingerprint"] == summary["plan_fingerprint"]
    assert new_plan["plan_fingerprint_sha256"] == summary["plan_fingerprint_sha256"]


def test_matching_fingerprint_keeps_resume_behaviour(tmp_path, monkeypatch):
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    _write_core_cell(out_dir)
    audit_dir = out_dir / "audit"
    cell_out = audit_dir / "cells" / ORIGIN / CODE
    cell_out.mkdir(parents=True)
    (audit_dir / "resume_marker.txt").write_text("keep me", encoding="utf-8")
    sentinel_artifact = _scale_artifact(12.375)
    (cell_out / "scaling_minmax_metrics.json").write_text(
        json.dumps(sentinel_artifact), encoding="utf-8"
    )
    spec = get_dataset("dev/smart_home")
    ctx_t, tgt_t = _templates()
    adapter = _FakeAdapter()
    fp = _fingerprint(out_dir, DESIGN_HASHES_A, adapter)
    _write_matching_plan(audit_dir, fp, DESIGN_HASHES_A)

    calls: list[str] = []
    _patch_heavy(monkeypatch, calls)
    summary = A.run_audit_suite(
        root_path=tmp_path,
        spec=spec,
        out_dir=out_dir,
        origin_plan=ORIGIN_PLAN,
        context_template=ctx_t,
        target_template=tgt_t,
        all_targets=_targets(),
        adapter=adapter,
        design_hashes=DESIGN_HASHES_A,
        seed=42,
        resume=True,
    )

    assert summary["archived_stale_audit"] is None
    assert not (out_dir / "audit_archive").exists()
    assert (audit_dir / "resume_marker.txt").read_text(encoding="utf-8") == "keep me"
    assert summary["plan_fingerprint"] == fp
    # The saved scaling metrics were reused verbatim and appended to the table.
    metrics_text = (audit_dir / "tables" / "audit_metrics.csv").read_text(encoding="utf-8")
    assert "12.375" in metrics_text
    failures = pd.read_csv(audit_dir / "failures.csv")
    assert "scaling_sensitivity" not in set(failures.get("stage", []))
    # Context-arm / other absent artifacts are allowed to attempt fresh fits.
    assert "fit_context_model" in calls
