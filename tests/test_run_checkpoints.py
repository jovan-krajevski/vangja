"""Resume behaviour of the /run checkpoint hierarchy (origin, context, target arm, unit)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from next_loop import run_experiment as R
from next_loop.registry import get_dataset
from next_loop.runtime import FitResult
from next_loop.workflow_state import approve_design, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def _copy_design(root: Path) -> None:
    shutil.copytree(REPO_ROOT / "next_loop" / "design", root / "next_loop" / "design")


class FakeLocalAdapter:
    implemented = True
    shared_context = False
    target_transform = "none"

    def __init__(self, units=("DE", "FR")):
        self.units = list(units)

    def load_full_daily_targets(self):
        dates = pd.date_range("2015-01-01", "2018-06-30", freq="D")
        frames = {}
        for idx, code in enumerate(self.units):
            y = 100.0 + 5.0 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25 + idx)
            frames[code] = pd.DataFrame({"ds": dates, "y": y})
        return frames, {code: "fake" for code in self.units}

    def load_context(self, code, origin):
        origin = pd.Timestamp(origin)
        dates = pd.date_range(
            origin - pd.DateOffset(years=5), origin - pd.Timedelta(days=1), freq="D"
        )
        frame = pd.DataFrame(
            {"ds": dates, "y": 10.0 + 4.0 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)}
        )
        frame.attrs["unit"] = code
        return frame

    def provenance_snapshot(self):
        return {"files": {}}


class FakeSharedAdapter(FakeLocalAdapter):
    shared_context = True


@pytest.fixture()
def fake_run_env(tmp_path: Path, monkeypatch):
    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    approve_design(tmp_path, spec, note="checkpoint test")
    state = {
        "context_calls": 0,
        "target_calls": {},
        "arm_calls": [],
        "crash": None,
    }

    def fake_save_trace(model, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub-trace")
        return {
            "path": str(path),
            "variables": [],
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    def fake_load_trace(path):
        return SimpleNamespace(path=str(path))

    def fake_trace_summary(model):
        return {"available": False}

    def fake_fit_context(template, frame, **kwargs):
        state["context_calls"] += 1
        code = str(frame.attrs.get("unit", "unit"))
        model = SimpleNamespace(
            trace=SimpleNamespace(),
            fit_info={"method": "nuts", "random_seed": kwargs.get("seed", 42)},
            groups_={0: code},
            n_groups=1,
            y_scale_params={0: {"scaler": "maxabs", "y_min": 0.0, "y_max": 20.0}},
            t_scale_params={
                "ds_min": pd.Timestamp(frame["ds"].min()),
                "ds_max": pd.Timestamp(frame["ds"].max()),
            },
        )
        return FitResult(
            model=model,
            attempts=[{"attempt": 1, "samples": 1000, "tune": 1000}],
            diagnostics_ok=True,
            diagnostics_reason="mocked ok",
        )

    def fake_target_model(frame, code, context_model=None):
        return SimpleNamespace(
            trace=None,
            map_approx={"a": np.array([1.0])},
            fit_info={"method": "mapx", "random_seed": 42},
            groups_={0: code},
            n_groups=1,
            y_scale_params={0: {"scaler": "maxabs", "y_min": 0.0, "y_max": 1.0}},
            t_scale_params=(
                context_model.t_scale_params
                if context_model is not None
                else {"ds_min": frame["ds"].min(), "ds_max": frame["ds"].max()}
            ),
        )

    def fake_fit_target(template, frame, **kwargs):
        code = str(frame["series"].iloc[0])
        state["target_calls"][code] = state["target_calls"].get(code, 0) + 1
        state["arm_calls"].append({
            "code": code,
            "include_context_group": bool(kwargs.get("include_context_group", False)),
            "context_frame": kwargs.get("context_frame") is not None,
            "use_transfer": bool(kwargs.get("use_transfer", True)),
            "pool_types": [
                getattr(leaf, "pool_type", None)
                for leaf in getattr(template, "_get_leaf_components", lambda: [])()
            ],
        })
        if state["crash"] == (code, state["target_calls"][code]):
            raise SystemExit(f"simulated crash for {code} call {state['target_calls'][code]}")
        return fake_target_model(frame, code, kwargs.get("context_model"))

    def fake_forecast(model, *, origin, horizon, freq, series_name, target_transform="none"):
        dates = pd.date_range(origin, periods=int(horizon), freq=freq)
        return pd.Series(np.full(len(dates), 100.0), index=dates), 0

    def fake_annual(model, dates, **kwargs):
        return np.zeros(len(dates)), {}

    def fake_audit(**kwargs):
        return {"n_audit_metric_rows": 0, "n_failures": 0, "n_calibration_rows": 0}

    monkeypatch.setattr(R, "get_adapter", lambda root, dataset_spec: FakeLocalAdapter())
    monkeypatch.setattr(R, "run_audit_suite", fake_audit)
    monkeypatch.setattr(R, "fit_context_model", fake_fit_context)
    monkeypatch.setattr(R, "fit_target_map", fake_fit_target)
    monkeypatch.setattr(R, "save_trace_npz", fake_save_trace)
    monkeypatch.setattr(R, "load_trace_npz", fake_load_trace)
    monkeypatch.setattr(R, "trace_summary", fake_trace_summary)
    monkeypatch.setattr(R, "_model_forecast_raw", fake_forecast)
    monkeypatch.setattr(R, "annual_component_raw", fake_annual)
    monkeypatch.setattr(
        R,
        "_origin_plan",
        lambda spec: [(pd.Timestamp("2018-01-01"), [("T1", 91)])],
    )
    monkeypatch.setattr(R, "release_fit_memory", lambda: None)
    monkeypatch.setattr(R, "maybe_restart_for_memory", lambda: None)
    return tmp_path, spec, state


def test_local_run_resumes_origin_context_arm_and_unit_checkpoints(fake_run_env, monkeypatch):
    tmp_path, spec, state = fake_run_env
    state["crash"] = ("FR", 2)

    with pytest.raises(SystemExit, match="simulated crash"):
        R.run_experiment(tmp_path, spec, seed=42, resume=True)

    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    # DE completed fully (five comparator models); FR has context + transfer arm,
    # then crashed on the transfer-only arm, with no unit-completion marker yet.
    assert (run_dir / "checkpoints" / "2018-01-01" / "DE" / "unit.json").is_file()
    assert (run_dir / "checkpoints" / "2018-01-01" / "FR" / "context.json").is_file()
    assert (run_dir / "checkpoints" / "2018-01-01" / "FR" / "target_vangja_transfer.json").is_file()
    assert not (run_dir / "checkpoints" / "2018-01-01" / "FR" / "target_vangja_transfer_only.json").exists()
    assert not (run_dir / "checkpoints" / "2018-01-01" / "FR" / "unit.json").exists()
    assert not (run_dir / "checkpoints" / "2018-01-01.json").exists()
    counts_after_crash = json.loads(json.dumps(state))
    assert state["context_calls"] == 2
    assert state["target_calls"] == {"DE": 5, "FR": 2}
    de_calls = [c for c in state["arm_calls"] if c["code"] == "DE"]
    assert [(c["use_transfer"], c["include_context_group"]) for c in de_calls] == [
        (True, True),
        (True, False),
        (False, True),
        (False, False),
        (False, False),
    ]
    assert de_calls[0]["context_frame"] and de_calls[2]["context_frame"]
    assert not de_calls[1]["context_frame"] and not de_calls[3]["context_frame"]

    state["crash"] = None
    _, summary = R.run_experiment(tmp_path, spec, seed=42, resume=True)

    # No context refits, DE not refit at all, FR does not refit the saved
    # transfer arm; the crashed transfer-only arm and remaining arms complete.
    assert state["context_calls"] == counts_after_crash["context_calls"]
    assert state["target_calls"]["DE"] == 5
    assert state["target_calls"]["FR"] == 6
    assert summary["total_metric_rows"] > 0
    assert summary["total_failures"] == 0
    assert (run_dir / "checkpoints" / "2018-01-01.json").is_file()

    # A third resume skips the completed origin and does no fits.
    before = json.loads(json.dumps(state))
    _, summary3 = R.run_experiment(tmp_path, spec, seed=42, resume=True)
    assert state == before
    assert summary3["total_metric_rows"] == summary["total_metric_rows"]


def test_failed_target_arm_checkpoint_is_preserved_and_not_retried(tmp_path, monkeypatch):
    # Reuse the standard fixture but make the second target arm fail with an
    # ordinary exception (caught by the runner) so a failed-arm checkpoint is
    # written; then invalidate the unit/origin markers and resume.
    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    approve_design(tmp_path, spec, note="checkpoint failure test")
    state = {"context_calls": 0, "target_calls": {}}

    def fake_fit_context(template, frame, **kwargs):
        state["context_calls"] += 1
        code = str(frame.attrs.get("unit", "unit"))
        model = SimpleNamespace(
            trace=SimpleNamespace(),
            fit_info={"method": "nuts"},
            groups_={0: code},
            n_groups=1,
            y_scale_params={0: {"scaler": "maxabs", "y_min": 0.0, "y_max": 20.0}},
            t_scale_params={"ds_min": frame["ds"].min(), "ds_max": frame["ds"].max()},
        )
        return FitResult(model, [{"attempt": 1}], True, "ok")

    def fake_save_trace(model, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub-trace-2")
        return {"path": str(path), "variables": [], "bytes": 13, "sha256": sha256_file(path)}

    def fake_target_model(frame, code, context_model=None):
        return SimpleNamespace(
            trace=None,
            map_approx={"a": np.array([1.0])},
            fit_info={"method": "mapx"},
            groups_={0: code},
            n_groups=1,
            y_scale_params={0: {"scaler": "maxabs", "y_min": 0.0, "y_max": 1.0}},
            t_scale_params=(context_model.t_scale_params if context_model else {"ds_min": frame["ds"].min(), "ds_max": frame["ds"].max()}),
        )

    def fake_fit_target(template, frame, **kwargs):
        code = str(frame["series"].iloc[0])
        state["target_calls"][code] = state["target_calls"].get(code, 0) + 1
        if state.get("fail_second") and code == "FR" and state["target_calls"][code] == 3:
            raise ValueError("mocked target arm failure")
        return fake_target_model(frame, code, kwargs.get("context_model"))

    def fake_forecast(model, *, origin, horizon, freq, series_name, target_transform="none"):
        dates = pd.date_range(origin, periods=int(horizon), freq=freq)
        return pd.Series(np.full(len(dates), 100.0), index=dates), 0

    monkeypatch.setattr(R, "get_adapter", lambda root, dataset_spec: FakeLocalAdapter())
    monkeypatch.setattr(R, "run_audit_suite", lambda **kwargs: {"n_audit_metric_rows": 0, "n_failures": 0, "n_calibration_rows": 0})
    monkeypatch.setattr(R, "fit_context_model", fake_fit_context)
    monkeypatch.setattr(R, "fit_target_map", fake_fit_target)
    monkeypatch.setattr(R, "save_trace_npz", fake_save_trace)
    monkeypatch.setattr(R, "load_trace_npz", lambda path: SimpleNamespace(path=str(path)))
    monkeypatch.setattr(R, "trace_summary", lambda model: {"available": False})
    monkeypatch.setattr(R, "_model_forecast_raw", fake_forecast)
    monkeypatch.setattr(R, "annual_component_raw", lambda model, dates, **kw: (np.zeros(len(dates)), {}))
    monkeypatch.setattr(R, "_origin_plan", lambda spec_: [(pd.Timestamp("2018-01-01"), [("T1", 91)])])
    monkeypatch.setattr(R, "release_fit_memory", lambda: None)
    monkeypatch.setattr(R, "maybe_restart_for_memory", lambda: None)

    state["fail_second"] = True
    _, first = R.run_experiment(tmp_path, spec, seed=42, resume=True)
    assert first["total_failures"] >= 1
    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    failed = json.loads((run_dir / "checkpoints" / "2018-01-01" / "FR" / "target_vangja_notransfer.json").read_text())
    assert failed["status"] == "failed"
    counts_before = json.loads(json.dumps(state))
    # Remove coarse/unit markers so resume must consult arm checkpoints.
    (run_dir / "checkpoints" / "2018-01-01.json").unlink()
    (run_dir / "checkpoints" / "2018-01-01" / "FR" / "unit.json").unlink()
    state["fail_second"] = False
    _, second = R.run_experiment(tmp_path, spec, seed=42, resume=True)
    assert state["context_calls"] == counts_before["context_calls"]
    assert state["target_calls"] == counts_before["target_calls"]
    assert second["total_failures"] == first["total_failures"]


def test_corrupt_context_file_invalidates_only_affected_stage(fake_run_env):
    tmp_path, spec, state = fake_run_env
    _, summary = R.run_experiment(tmp_path, spec, seed=42, resume=True)
    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    trace = run_dir / "cells" / "2018-01-01" / "DE" / "context_trace_posterior.npz"
    trace.write_bytes(b"corrupted")
    # Remove the completed-origin marker so the resume path re-enters the
    # origin and validates the finer unit/context checkpoints.
    (run_dir / "checkpoints" / "2018-01-01.json").unlink()

    before_context = state["context_calls"]
    before_target = dict(state["target_calls"])
    _, summary2 = R.run_experiment(tmp_path, spec, seed=42, resume=True)

    # The corrupted trace invalidates DE's unit and context checkpoints, but the
    # deterministic replacement trace matches the saved target-arm fingerprints,
    # so only the context fit is redone.
    assert state["context_calls"] == before_context + 1
    assert state["target_calls"] == before_target
    assert summary2["total_metric_rows"] == summary["total_metric_rows"]


def test_origin_checkpoint_rejects_seed_change_and_legacy_schema(fake_run_env):
    tmp_path, spec, state = fake_run_env
    R.run_experiment(tmp_path, spec, seed=42, resume=True)
    origin_ckpt = tmp_path / "next_loop" / "work" / "A2_opsd" / "run" / "checkpoints" / "2018-01-01.json"
    payload = json.loads(origin_ckpt.read_text())
    assert payload["schema"] == "vangja-next-run-origin-checkpoint/2"

    # A changed seed must not reuse the origin checkpoint.
    before = state["context_calls"]
    R.run_experiment(tmp_path, spec, seed=7, resume=True)
    assert state["context_calls"] > before

    # A legacy un-fingerprinted checkpoint is ignored too; the per-unit
    # checkpoints are still valid for the same seed, so no fits are redone.
    payload = json.loads(origin_ckpt.read_text())
    payload["schema"] = "vangja-next-run-origin-checkpoint/1"
    origin_ckpt.write_text(json.dumps(payload))
    before = state["context_calls"]
    R.run_experiment(tmp_path, spec, seed=7, resume=True)
    assert state["context_calls"] == before
    assert json.loads(origin_ckpt.read_text())["schema"] == "vangja-next-run-origin-checkpoint/2"


def test_shared_context_run_resumes_context_and_panel_arms(tmp_path, monkeypatch):
    _copy_design(tmp_path)
    spec = get_dataset("A7_pedestrian")
    approve_design(tmp_path, spec, note="checkpoint shared test")
    adapter = FakeSharedAdapter(units=("S1", "S2"))
    state = {"context": 0, "target": 0, "crash_on": 2}
    crash_context = {"enabled": True}

    def fake_fit_context(template, frame, **kwargs):
        state["context"] += 1
        model = SimpleNamespace(
            trace=SimpleNamespace(),
            fit_info={"method": "nuts"},
            groups_={0: "shared"},
            n_groups=1,
            y_scale_params={0: {"scaler": "maxabs", "y_min": 0.0, "y_max": 20.0}},
            t_scale_params={"ds_min": frame["ds"].min(), "ds_max": frame["ds"].max()},
        )
        return FitResult(model, [{"attempt": 1}], True, "ok")

    def fake_save_trace(model, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"shared-trace")
        return {"path": str(path), "variables": [], "bytes": 12, "sha256": sha256_file(path)}

    def fake_fit_target(template, frame, **kwargs):
        state["target"] += 1
        if crash_context["enabled"] and state["target"] == 2:
            raise SystemExit("shared crash")
        codes = sorted(frame["series"].astype(str).unique())
        groups = {i: code for i, code in enumerate(codes)}
        return SimpleNamespace(
            trace=None,
            map_approx={"a": np.array([1.0])},
            fit_info={"method": "mapx"},
            groups_=groups,
            n_groups=len(groups),
            y_scale_params={i: {"scaler": "maxabs", "y_min": 0.0, "y_max": 1.0} for i in groups},
            t_scale_params=kwargs["context_model"].t_scale_params,
        )

    def fake_forecast(model, *, origin, horizon, freq, series_name, target_transform="none"):
        dates = pd.date_range(origin, periods=int(horizon), freq=freq)
        return pd.Series(np.full(len(dates), 100.0), index=dates), 0

    monkeypatch.setattr(R, "get_adapter", lambda root, spec_: adapter)
    monkeypatch.setattr(R, "run_audit_suite", lambda **kwargs: {"n_audit_metric_rows": 0, "n_failures": 0, "n_calibration_rows": 0})
    monkeypatch.setattr(R, "fit_context_model", fake_fit_context)
    monkeypatch.setattr(R, "fit_target_map", fake_fit_target)
    monkeypatch.setattr(R, "save_trace_npz", fake_save_trace)
    monkeypatch.setattr(R, "load_trace_npz", lambda path: SimpleNamespace(path=str(path)))
    monkeypatch.setattr(R, "trace_summary", lambda model: {"available": False})
    monkeypatch.setattr(R, "_model_forecast_raw", fake_forecast)
    monkeypatch.setattr(R, "annual_component_raw", lambda model, dates, **kw: (np.zeros(len(dates)), {}))
    monkeypatch.setattr(R, "_origin_plan", lambda spec_: [(pd.Timestamp("2018-01-01"), [("T1", 91)])])
    monkeypatch.setattr(R, "release_fit_memory", lambda: None)
    monkeypatch.setattr(R, "maybe_restart_for_memory", lambda: None)

    with pytest.raises(SystemExit, match="shared crash"):
        R.run_experiment(tmp_path, spec, seed=42, resume=True)
    assert state == {"context": 1, "target": 2, "crash_on": 2}
    crash_context["enabled"] = False
    _, summary = R.run_experiment(tmp_path, spec, seed=42, resume=True)
    # Context fit and the first target arm are reused; only the remaining arms
    # (notransfer, target_only, oracle, context_group) run.
    assert state["context"] == 1
    assert state["target"] == 2 + 4
    assert summary["total_metric_rows"] > 0


def test_save_trace_npz_is_atomic_on_failure(tmp_path, monkeypatch):
    from next_loop import runtime

    target = tmp_path / "trace.npz"
    target.write_bytes(b"old-good-trace")

    def fail_savez(*args, **kwargs):
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(runtime.np, "savez_compressed", fail_savez)
    with pytest.raises(RuntimeError, match="simulated write failure"):
        runtime.save_trace_npz(SimpleNamespace(trace=None), target)
    assert target.read_bytes() == b"old-good-trace"
    assert not list(tmp_path.glob(".trace.npz.*.tmp"))


def test_release_fit_memory_clears_jax_cache(monkeypatch):
    import sys
    import types

    from next_loop import runtime

    calls = []
    fake_jax = types.SimpleNamespace(clear_caches=lambda: calls.append("cleared"))
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    runtime.release_fit_memory()
    assert calls == ["cleared"]


def test_memory_restart_guard_threshold_and_disable(monkeypatch):
    from next_loop import runtime

    monkeypatch.setattr(runtime, "current_rss_mb", lambda: 6500.0)
    monkeypatch.setenv("NEXT_LOOP_MEMORY_RESTART_MB", "6000")
    with pytest.raises(runtime.MemoryRestartRequired, match="restart mark"):
        runtime.maybe_restart_for_memory()
    monkeypatch.setenv("NEXT_LOOP_MEMORY_RESTART_MB", "0")
    runtime.maybe_restart_for_memory()


def test_local_run_memory_restart_preserves_unit_checkpoint_and_resumes(fake_run_env, monkeypatch):
    from next_loop.runtime import MemoryRestartRequired

    tmp_path, spec, state = fake_run_env
    guard = {"calls": 0}

    def raise_after_first_unit():
        guard["calls"] += 1
        if guard["calls"] == 1:
            raise MemoryRestartRequired("simulated memory mark")

    monkeypatch.setattr(R, "maybe_restart_for_memory", raise_after_first_unit)
    with pytest.raises(MemoryRestartRequired, match="simulated memory mark"):
        R.run_experiment(tmp_path, spec, seed=42, resume=True)

    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    assert (run_dir / "checkpoints" / "2018-01-01" / "DE" / "unit.json").is_file()
    assert not (run_dir / "checkpoints" / "2018-01-01" / "FR" / "unit.json").exists()
    assert not (run_dir / "checkpoints" / "2018-01-01.json").exists()
    assert state["context_calls"] == 1
    assert state["target_calls"] == {"DE": 5}

    monkeypatch.setattr(R, "maybe_restart_for_memory", lambda: None)
    _, summary = R.run_experiment(tmp_path, spec, seed=42, resume=True)
    assert state["context_calls"] == 2
    assert state["target_calls"]["DE"] == 5
    assert state["target_calls"]["FR"] == 5
    assert summary["total_metric_rows"] > 0
    assert (run_dir / "checkpoints" / "2018-01-01.json").is_file()


def test_cli_memory_restart_reexecs_same_command(monkeypatch):
    from next_loop import cli

    def fake_run(*args, **kwargs):
        raise cli.MemoryRestartRequired("simulated")

    monkeypatch.setattr(cli, "run_experiment", fake_run)
    monkeypatch.setenv("NEXT_LOOP_RESTART_COUNT", "0")
    calls = {}
    monkeypatch.setattr(
        cli.os,
        "execv",
        lambda exe, argv: calls.update({"exe": exe, "argv": list(argv)}),
    )
    rc = cli.main(["run", "A5_ozone"])
    assert rc == 2
    assert calls["argv"][1:] == ["-m", "next_loop.cli", "run", "A5_ozone"]
    assert os.environ["NEXT_LOOP_RESTART_COUNT"] == "1"


def test_core_arm_roster_marks_context_groups_and_pooling():
    assert R.CORE_VANGJA_ARMS == (
        "vangja_transfer",
        "vangja_transfer_only",
        "vangja_notransfer",
        "vangja_target_only",
        "vangja_oracle",
    )
    assert R._arm_includes_context_group("vangja_transfer")
    assert R._arm_includes_context_group("vangja_notransfer")
    assert not R._arm_includes_context_group("vangja_transfer_only")
    assert not R._arm_includes_context_group("vangja_target_only")
    assert not R._arm_includes_context_group("vangja_oracle")
    assert R._arm_uses_transfer("vangja_transfer")
    assert R._arm_uses_transfer("vangja_transfer_only")
    assert not R._arm_uses_transfer("vangja_notransfer")
    assert not R._arm_uses_transfer("vangja_target_only")


def test_fit_target_map_context_group_adds_source_and_restores(tmp_path):
    from types import SimpleNamespace

    from vangja import LinearTrend
    from next_loop.runtime import fit_target_map, json_safe, predict_scaled
    from next_loop.run_checkpoints import restore_target_model, target_model_payload

    origin = pd.Timestamp("2016-01-01")
    ctx_dates = pd.date_range(origin - pd.DateOffset(years=2), origin - pd.Timedelta(days=1), freq="D")
    tr_dates = pd.date_range(origin - pd.Timedelta(days=91), origin - pd.Timedelta(days=1), freq="D")
    ctx = pd.DataFrame({"ds": ctx_dates, "y": 10.0 + np.sin(np.arange(len(ctx_dates)) / 30.0)})
    tr = pd.DataFrame({"ds": tr_dates, "y": 100.0 + np.arange(len(tr_dates)), "series": "T1"})
    template = LinearTrend(n_changepoints=0, pool_type="partial", tune_method=None, shrinkage_strength=100)
    ctx_model = SimpleNamespace(
        t_scale_params={"ds_min": ctx["ds"].min(), "ds_max": ctx["ds"].max()},
        trace=None,
    )
    model = fit_target_map(
        template,
        tr,
        context_model=ctx_model,
        context_frame=ctx,
        include_context_group=True,
        use_transfer=False,
        seed=42,
    )
    assert set(model.groups_.values()) == {"T1", "source"}
    assert model.fit_info.get("include_source_in_target") is True
    assert len(model.groups_) == 2

    payload = json_safe(
        target_model_payload(
            model,
            arm="vangja_transfer",
            code="T1",
            origin="2016-01-01",
            design_hashes_value={},
        )
    )
    restored = restore_target_model(template, "T1", tr, origin, payload)
    future = pd.DataFrame({"ds": pd.date_range(origin, periods=5, freq="D")})
    future["t"] = (future["ds"] - ctx["ds"].min()) / (ctx["ds"].max() - ctx["ds"].min())
    group = R._group_code_for_series(model, "T1")
    assert group == R._group_code_for_series(restored, "T1")
    np.testing.assert_allclose(
        predict_scaled(model, future)[group],
        predict_scaled(restored, future)[group],
        rtol=0,
        atol=1e-10,
    )
