"""Offline tests for the human-driven next_loop commands and helpers.

No model fit, baseline forecast, network call or full test-truth load is
performed by these tests.  OPSD adapter filtering is exercised on a tiny local
fixture with extreme sentinel values in future rows to prove training-only
paths never inspect them.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from next_loop import baselines, metrics
from next_loop.adapters.opsd import OPSDAdapter
from next_loop.cli import main as cli_main
from next_loop.explain import render_explain
from next_loop.listing import render_list
from next_loop.model_spec import (
    DesignModelError,
    models_from_code_block,
    parse_design_models,
)
from next_loop.paper_update import (
    _append_input_once,
    _build_appendix,
    _replace_ai_statement,
)
from next_loop.registry import all_datasets, get_dataset
from next_loop.run_experiment import run_experiment
from next_loop.train_eval import run_train_eval
from next_loop.workflow_state import (
    approval_status,
    approve_design,
    design_hashes,
    load_state,
    record_stage,
    require_approval,
    revoke_design,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _copy_design(root: Path) -> None:
    shutil.copytree(REPO_ROOT / "next_loop" / "design", root / "next_loop" / "design")
    (root / "next_loop" / "protocol").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        REPO_ROOT / "next_loop" / "protocol" / "datasets.csv",
        root / "next_loop" / "protocol" / "datasets.csv",
    )


def test_list_explain_all_datasets_without_experiments(tmp_path: Path):
    _copy_design(tmp_path)
    listing = render_list(tmp_path)
    for spec in all_datasets():
        assert spec.dataset_id in listing
        assert spec.slug in listing
    assert listing.count("T1 —") == 10
    assert listing.count("T2 —") == 9
    assert "Vangja with transfer and hierarchical pooling=pending" in listing
    assert "Hierarchical Vangja without transfer=pending" in listing
    assert "Target-only Vangja without transfer=pending" in listing
    assert "best baseline=pending" in listing
    assert "DATASETS done=" not in listing

    for spec in all_datasets():
        text = render_explain(tmp_path, spec)
        assert "Data scaling and justification" in text
        assert "Transfer regularization" in text
        assert "Partial pooling" in text
        assert "Proposed model" in text
        assert spec.design_relpath in text
    opsd = render_explain(tmp_path, "A2_opsd")
    assert "NOT APPLICABLE" in opsd
    assert "local long time series and the local short time series" in opsd
    assert "5-year" in opsd
    assert "UniformConstant" in opsd
    assert "test" in opsd.lower() and "never" in opsd.lower()
    ozone = render_explain(tmp_path, "A5_ozone")
    assert "trailing 10-year window" in ozone
    assert get_dataset("A5_ozone").extra.get("context_years") == 10


def test_list_shows_four_models_once_run_summary_exists(tmp_path: Path):
    _copy_design(tmp_path)
    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    run_dir.mkdir(parents=True)
    summary = {
        "schema": "vangja-next-run-summary/1",
        "horizons": {
            "T1": {
                "vangja_transfer": {"median_rel_mae": 0.8123, "n_units": 36},
                "vangja_notransfer": {"median_rel_mae": 0.9234, "n_units": 36},
                "vangja_target_only": {"median_rel_mae": 1.1234, "n_units": 36},
                "best_baseline": {"name": "arima_111", "median_rel_mae": 0.9912, "n_units": 36},
            },
            "T2": {
                "vangja_transfer": {"median_rel_mae": 0.9123, "n_units": 36},
                "vangja_notransfer": {"median_rel_mae": 0.9999, "n_units": 36},
                "vangja_target_only": {"median_rel_mae": 1.2000, "n_units": 36},
                "best_baseline": {"name": "persistence", "median_rel_mae": 1.0000, "n_units": 36},
            },
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary))
    listing = render_list(tmp_path)
    block = listing.split("- **A2_opsd")[1].split("- **A7_pedestrian")[0]
    assert "Vangja with transfer and hierarchical pooling=0.8123" in block
    assert "Hierarchical Vangja without transfer=0.9234" in block
    assert "Target-only Vangja without transfer=1.1234" in block
    assert "best baseline=0.9912 (arima_111)" in block
    assert "T2 —" in block and "0.9123" in block and "1.0000 (persistence)" in block


def test_approval_hash_invalidation_revoke_and_run_gate(tmp_path: Path):
    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    assert approval_status(tmp_path, spec)[0] is False
    with pytest.raises(PermissionError):
        require_approval(tmp_path, spec)
    with pytest.raises(PermissionError):
        run_experiment(tmp_path, spec)
    payload = approve_design(tmp_path, spec, note="reviewed proposal")
    assert payload["schema"] == "vangja-next-design-approval/1"
    assert set(payload["design_hashes"]) == {
        "next_loop/design/DESIGN_COMMON.md",
        "next_loop/design/DESIGN_SUMMARY.md",
        "next_loop/design/opsd_load_DESIGN.md",
    }
    ok, reason, _ = approval_status(tmp_path, spec)
    assert ok and "hashes match" in reason
    require_approval(tmp_path, spec)
    # Editing any design file invalidates approval.
    with spec.design_path(tmp_path).open("a", encoding="utf-8") as handle:
        handle.write("\n<!-- reviewed edit -->\n")
    ok, reason, _ = approval_status(tmp_path, spec)
    assert ok is False and "changed after approval" in reason
    with pytest.raises(PermissionError):
        require_approval(tmp_path, spec)
    assert revoke_design(tmp_path, spec) is True
    assert approval_status(tmp_path, spec)[0] is False
    record_stage(tmp_path, spec, "train_eval", status="done", summary="diagnostic")
    state = load_state(tmp_path, spec)
    assert state["stages"]["train_eval"]["status"] == "done"
    assert design_hashes(tmp_path, spec)


def test_development_only_waiver_tracks_current_design_without_approval_file(tmp_path: Path):
    from next_loop.workflow_state import approval_path, state_with_approval

    _copy_design(tmp_path)
    smart = get_dataset("dev/smart_home")
    assert not approval_path(tmp_path, smart).exists()

    ok, reason, payload = approval_status(tmp_path, smart)
    assert ok is True
    assert "development-only" in reason
    assert payload is not None
    assert payload["development_only"] is True
    assert payload["approved_by"] == "development_only_waiver"
    assert payload["design_hashes"] == design_hashes(tmp_path, smart)
    assert require_approval(tmp_path, smart)["design_hashes"] == payload["design_hashes"]
    assert not approval_path(tmp_path, smart).exists()

    state = state_with_approval(tmp_path, smart)
    assert state["approval"]["approved"] is True
    assert state["approval"]["development_only"] is True
    assert state["approval"]["approved_by"] == "development_only_waiver"
    assert state["approval"]["design_hashes"] == design_hashes(tmp_path, smart)

    old_hashes = dict(payload["design_hashes"])
    with smart.design_path(tmp_path).open("a", encoding="utf-8") as handle:
        handle.write("\n<!-- development design edit -->\n")
    new_hashes = design_hashes(tmp_path, smart)
    assert new_hashes != old_hashes

    ok, reason, payload = approval_status(tmp_path, smart)
    assert ok is True
    assert "development-only" in reason
    assert payload["design_hashes"] == new_hashes
    require_approval(tmp_path, smart)
    state = state_with_approval(tmp_path, smart)
    assert state["approval"]["approved"] is True
    assert state["approval"]["design_hashes"] == new_hashes
    assert not approval_path(tmp_path, smart).exists()


def test_development_only_waiver_does_not_leak_to_other_datasets(tmp_path: Path):
    from next_loop.registry import all_datasets, is_development_only

    _copy_design(tmp_path)
    smart = get_dataset("dev/smart_home")
    assert is_development_only(smart) is True
    assert approval_status(tmp_path, smart)[0] is True

    others = [spec for spec in all_datasets() if spec.dataset_id != smart.dataset_id]
    assert others
    for spec in others:
        assert is_development_only(spec) is False
        ok, reason, _ = approval_status(tmp_path, spec)
        assert ok is False
        assert "no design approval recorded" in reason
        with pytest.raises(PermissionError):
            require_approval(tmp_path, spec)


def test_cli_approve_list_explain_and_unimplemented_dataset(tmp_path: Path, capsys):
    _copy_design(tmp_path)
    assert cli_main(["--root", str(tmp_path), "approve_design", "A7_pedestrian", "--note", "human ok"]) == 0
    out = capsys.readouterr().out
    assert "approved design for A7_pedestrian" in out
    assert cli_main(["--root", str(tmp_path), "list"]) == 0
    out = capsys.readouterr().out
    assert "A7_pedestrian" in out and "pending" in out
    assert cli_main(["--root", str(tmp_path), "explain", "A7_pedestrian"]) == 0
    out = capsys.readouterr().out
    assert "Data scaling and justification" in out
    # The A7 adapter is wired but its normalized cache is absent: train_eval
    # must fail clearly with a cache hint and must not create results.
    assert cli_main(["--root", str(tmp_path), "train_eval", "A7_pedestrian"]) == 2
    err = capsys.readouterr().err
    assert "target cache" in err and "not found" in err
    assert not (tmp_path / "next_loop" / "work" / "A7_pedestrian" / "run").exists()


def test_locked_completed_run_keeps_historical_approval(tmp_path: Path):
    from next_loop.workflow_state import approval_path, sha256_file, state_with_approval

    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    approve_design(tmp_path, spec, note="approved before run")
    hashes = design_hashes(tmp_path, spec)
    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(json.dumps({
        "schema": "vangja-next-run-summary/1", "dataset_id": "A2_opsd",
        "slug": "opsd_load", "design_hashes": hashes,
    }))
    (run_dir / "manifest.json").write_text(json.dumps({
        "schema": "vangja-next-run-manifest/1", "dataset_id": "A2_opsd",
        "slug": "opsd_load", "design_hashes": hashes,
        "approval_hash": sha256_file(approval_path(tmp_path, spec)),
    }))
    record_stage(tmp_path, spec, "run", status="done", design_hashes=hashes,
                 artifacts={"summary": "next_loop/work/A2_opsd/run/summary.json",
                            "manifest": "next_loop/work/A2_opsd/run/manifest.json"})

    # Later shared-design edits for future datasets must not invalidate a locked run.
    with (tmp_path / "next_loop" / "design" / "DESIGN_COMMON.md").open("a", encoding="utf-8") as handle:
        handle.write("\n<!-- future-dataset convention update -->\n")
    ok, reason, payload = approval_status(tmp_path, spec)
    assert ok and "locked completed run" in reason
    assert payload and payload["design_hashes"] == hashes
    # Starting a new/continued run still requires fresh current-hash approval.
    with pytest.raises(PermissionError):
        require_approval(tmp_path, spec)
    state = state_with_approval(tmp_path, spec)
    assert state["approval"]["approved"] is True
    assert state["approval"]["stale"] is False
    assert state["approval"]["locked"] is True


def test_design_model_parser_uses_current_markdown_and_rejects_unsafe_code(tmp_path: Path):
    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    context, target = parse_design_models(spec.design_path(tmp_path))
    context_leaves = context._get_leaf_components()
    target_leaves = target._get_leaf_components()
    assert [type(x).__name__ for x in context_leaves] == ["FlatTrend", "FourierSeasonality"]
    assert [type(x).__name__ for x in target_leaves] == [
        "LinearTrend",
        "UniformConstant",
        "FourierSeasonality",
        "FourierSeasonality",
    ]
    annual = [x for x in target_leaves if getattr(x, "period", None) == 365.25][0]
    assert annual.tune_method == "prior_from_idata"
    assert annual.loss_factor_for_tune == 1.0
    linear = [x for x in target_leaves if type(x).__name__ == "LinearTrend"][0]
    assert linear.n_changepoints == 0 and linear.tune_method is None
    uniform = [x for x in target_leaves if type(x).__name__ == "UniformConstant"][0]
    assert (uniform.lower, uniform.upper) == (-1.0, 1.0)
    # Target partial components use strong TimeSeers-style shrinkage; complete
    # context proposal lines omit the inert shrinkage parameter.
    for leaf in target_leaves:
        assert getattr(leaf, "shrinkage_strength", None) == 100
    context_text = spec.design_path(tmp_path).read_text().split("```python")[1].split("```")[0]
    assert "shrinkage_strength" not in context_text

    # Edit the working markdown model code block and ensure parsing follows it.
    path = spec.design_path(tmp_path)
    text = path.read_text()
    text = text.replace("series_order=3, beta_mean=0.0, beta_sd=0.25", "series_order=4, beta_mean=0.0, beta_sd=0.25", 1)
    path.write_text(text)
    _, target2 = parse_design_models(path)
    assert any(getattr(x, "series_order", None) == 4 for x in target2._get_leaf_components())

    with pytest.raises(DesignModelError):
        models_from_code_block("__import__('os').system('echo bad')")


def test_metrics_relative_mae_and_baseline_fallbacks():
    train = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([5.0, 4.0, 3.0])
    yhat = np.array([4.5, 4.0, 2.5])
    row = metrics.compute_unit_metrics(y, yhat, train, series="s", origin="2020-01-01", horizon="T1", method="m")
    assert row["rel_mae"] < 1.0
    assert row["excluded"] is False
    assert row["mae"] == pytest.approx(1.0 / 3.0)
    # persistence MAE on scaled target below 1e-3 -> excluded
    flat = metrics.compute_unit_metrics(
        np.array([2.0, 2.0, 2.0]), np.array([2.0, 2.0, 2.0]), np.array([2.0, 2.0]), series="s", origin="o", horizon="T1", method="m"
    )
    assert flat["excluded"] is True and np.isnan(flat["rel_mae"])
    assert baselines.persistence(np.array([1.0, 2.0]), 3).tolist() == [2.0, 2.0, 2.0]
    assert baselines.drift(np.array([1.0, 2.0, 3.0]), 2).shape == (2,)
    assert baselines.seasonal_naive(np.arange(14, dtype=float), 4, 7).shape == (4,)
    assert baselines.seasonal_naive_mean(np.arange(14, dtype=float), 4, 7).shape == (4,)
    specs = baselines.make_baseline_specs(train_y=train, horizon=3, freq="D", seasonal_period=7)
    codes = [s.code for s in specs]
    assert "persistence" in codes and "arima_111" in codes and "hw_aa" in codes
    assert "seasonal_index_baseline" in baselines.MANDATORY_BASELINES
    notes: list[str] = []
    fb = baselines.fit_holt_winters(train, 3, fallback_notes=notes)
    assert fb.shape == (3,)
    old = baselines.ExponentialSmoothing
    baselines.ExponentialSmoothing = None
    try:
        notes.clear()
        fb2 = baselines.fit_holt_winters(train, 3, fallback_notes=notes)
        assert fb2.tolist() == [4.0, 4.0, 4.0]
        assert "statsmodels_missing" in notes
    finally:
        baselines.ExponentialSmoothing = old
    si = baselines.seasonal_index_forecast(
        pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=8), "y": np.arange(8, dtype=float)}),
        pd.date_range("2020-01-09", periods=3),
        context_curve_train=np.sin(np.arange(8) / 3.0),
        context_curve_future=np.sin(np.arange(3) / 3.0),
    )
    assert si.shape == (3,) and np.all(np.isfinite(si))


def test_opsd_training_loader_never_reads_post_origin_target_rows(tmp_path: Path, monkeypatch):
    # Build a tiny hourly CSV with 91 days ending 2019-12-31 (origin
    # 2020-01-01) and labels future rows with absurd sentinel values.
    origin = pd.Timestamp("2020-01-01")
    start = origin - pd.Timedelta(days=91)
    dates = pd.date_range(start, "2020-01-05", freq="h")
    frame = pd.DataFrame(
        {
            "cet_cest_timestamp": dates.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "DE_load_actual_entsoe_transparency": np.arange(len(dates), dtype=float),
        }
    )
    future_mask = dates >= origin
    frame.loc[future_mask, "DE_load_actual_entsoe_transparency"] = -9999999.0
    # Drop one training day below the 18-hour aggregation threshold.
    drop_day = (start + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    keep = ~((dates.strftime("%Y-%m-%d") == drop_day) & (dates.hour >= 10))
    frame = frame.loc[keep].reset_index(drop=True)
    csv_path = tmp_path / "opsd_fixture.csv"
    frame.to_csv(csv_path, index=False)
    monkeypatch.setenv("NEXT_LOOP_OPSD_CSV", str(csv_path))
    spec = get_dataset("A2_opsd")
    adapter = OPSDAdapter(tmp_path, spec)
    targets, sources = adapter.load_training_targets(origin, train_days=91, units=["DE"])
    tr = targets["DE"]
    assert sources["DE"] == "transparency"
    assert len(tr) == 90  # one day excluded by >=18-hour rule
    assert pd.Timestamp(tr["ds"].max()) <= origin - pd.Timedelta(days=1)
    assert (tr["y"] > -1000).all(), "future sentinel values leaked into training-only load"
    assert pd.Timestamp(tr["ds"].min()) >= start

    # NASA parser filters to requested dates and handles missing sentinel.
    nasa_path = tmp_path / "DE.csv"
    header = "\n".join(
        ["-BEGIN HEADER-"]
        + [f"line {i}" for i in range(7)]
        + ["-END HEADER-", "YEAR,MO,DY,T2M"]
    )
    nasa_path.write_text(header + "\n2020,1,1,5.0\n2020,1,2,-999\n2020,1,3,7.0\n")
    parsed = OPSDAdapter._parse_nasa_csv(
        nasa_path, pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")
    )
    assert parsed["y"].tolist() == [5.0]
    # Non-OPSD adapters are wired and fail clearly when their cache is absent;
    # no experiment side effects are created.
    from next_loop.adapters import get_adapter
    with pytest.raises(FileNotFoundError, match="cache"):
        get_adapter(tmp_path, get_dataset("A7_pedestrian")).load_training_targets(origin, units=["S1"])


def test_paper_appendix_claims_ai_statement_and_markers():
    spec = get_dataset("A2_opsd")
    methodology_summary = {
        "horizons": ["T1", "T2"],
        "comparison_table": [
            {"horizon": "T1", "model": "vangja_transfer", "median_rel_mae": 0.95, "n_cells": 4},
            {"horizon": "T1", "model": "arima_111", "median_rel_mae": 0.99, "n_cells": 4},
        ],
        "paired_contrasts": [
            {
                "horizon": "T1",
                "contrast": "vangja_transfer vs arima_111",
                "a": "vangja_transfer",
                "b": "arima_111",
                "median_diff_a_minus_b": -0.03,
                "ci_2p5": -0.04,
                "ci_97p5": 0.01,
                "n_paired_units": 4,
            }
        ],
        "negative_transfer_by_origin": [
            {"origin": "2018-01-01", "horizon": "T1", "negative_transfer_rate": 0.25, "n": 4}
        ],
        "gaps": [{"analysis": "calibration", "status": "point_only_gap", "reason": "no target predictive draws (point-only)."}],
    }
    workflow_summary = {
        "selected_units": ["DE"],
        "units": {
            "DE": {
                "prior_predictive": {"coverage_within_observed_range": 0.95},
                "context_ppc": {"coverage_95": 0.9, "mae_median": 1.2},
                "context_convergence": {"diagnostics_ok": True},
                "prior_sensitivity": [
                    {"prior_scale_factor": 0.5, "posterior_seasonal_amplitude": 3.1},
                    {"prior_scale_factor": 1.0, "posterior_seasonal_amplitude": 3.2},
                ],
            }
        },
    }
    text, claims = _build_appendix(
        spec=spec,
        methodology_summary=methodology_summary,
        methodology_manifest_sha="a" * 64,
        methodology_summary_rel="next_loop/work/A2_opsd/methodology/summary.json",
        workflow_summary=workflow_summary,
        workflow_manifest_sha="b" * 64,
        workflow_summary_rel="next_loop/work/A2_opsd/bayesian_workflow/summary.json",
    )
    assert "Dataset appendix: OPSD country electricity load" in text
    assert "\\texttt{A2\\_opsd}" in text
    assert "\\label{app:dataset-opsd-load}" in text
    assert "`" not in text
    assert "Data scaling and justification" in text
    assert "Bayesian workflow" in text
    assert "point-only" in text
    assert len(claims) > 5
    # Every printed decimal token (after the project's $-$ -> - convention)
    # must be backed by a sidecar claim.
    DECIMAL = re.compile(r"(?<![A-Za-z0-9_.])-?\d+\.\d+(?![\d.])")
    stripped = text.replace("$-$", "-")
    claimed = {round(float(c["value"]), 10) for c in claims}
    for token in DECIMAL.findall(stripped):
        assert round(float(token), 10) in claimed, f"unbacked decimal {token}"
    assert all(c["artifact"] and c["manifest_sha"] and c["paper"] == "main" for c in claims)
    assert all(c["id"].startswith("NL-A2_opsd-") for c in claims)

    old = "\\section{AI-use statement}\\label{sec:aiuse}\nOld AI text.\n\n\\section{Conclusion}\nKeep."
    updated = _replace_ai_statement(old)
    assert "human-made" in updated and "AI/LLM tools" in updated
    assert "Old AI text" not in updated and "\\section{Conclusion}" in updated
    doc = "\\begin{document}\ntext\n\\end{document}\n"
    once = _append_input_once(doc, "dataset_appendix_opsd_load.tex")
    assert once.count("\\input{dataset_appendix_opsd_load.tex}") == 1
    assert _append_input_once(once, "dataset_appendix_opsd_load.tex") == once
    with_bib = (
        "\\begin{document}\n\\appendix\n\\section{A}\n"
        "\\bibliographystyle{amsplain}\n\\bibliography{refs}\n"
        "\\input{dataset_appendix_opsd_load.tex}\n\\end{document}\n"
    )
    moved = _append_input_once(with_bib, "dataset_appendix_opsd_load.tex")
    assert moved.index("\\input{dataset_appendix_opsd_load.tex}") < moved.index("\\bibliographystyle")
    assert moved.count("\\input{dataset_appendix_opsd_load.tex}") == 1
    assert "\\FloatBarrier" in moved
    assert _append_input_once(moved, "dataset_appendix_opsd_load.tex") == moved


def test_train_eval_orchestration_training_only_with_mocked_fits(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from next_loop import train_eval
    from next_loop.runtime import FitResult

    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    origin = pd.Timestamp(spec.default_t1_origins[0])
    train_dates = pd.date_range(origin - pd.Timedelta(days=91), periods=91, freq="D")

    class FakeAdapter:
        implemented = True

        def load_training_targets(self, origin_arg, train_days=91, units=None):
            o = pd.Timestamp(origin_arg)
            dates = pd.date_range(o - pd.Timedelta(days=91), periods=91, freq="D")
            frame = pd.DataFrame({"ds": dates, "y": np.linspace(100.0, 200.0, len(dates))})
            return {"DE": frame.copy(), "FR": frame.copy()}, {"DE": "transparency", "FR": "transparency"}

        def unit_eligibility(self, targets, min_train_days=73):
            return sorted(targets), {}

        def load_context(self, code, origin_arg):
            dates = pd.date_range(pd.Timestamp(origin_arg) - pd.DateOffset(years=5), pd.Timestamp(origin_arg) - pd.Timedelta(days=1), freq="D")
            return pd.DataFrame({"ds": dates, "y": 10.0 + 8.0 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)})

        def provenance_snapshot(self):
            return {"fake_adapter": True}

    def fake_fit_context(template, frame, **kwargs):
        model = SimpleNamespace(trace=None, fit_info={"mcmc_diagnostics": {"ok": True}}, groups_={0: "DE"}, n_groups=1)
        return FitResult(model=model, attempts=[{"samples": 1000, "tune": 1000}], diagnostics_ok=True, diagnostics_reason="mocked ok")

    def fake_fit_target(template, frame, **kwargs):
        return SimpleNamespace(
            trace=None,
            map_approx={},
            fit_info={"map_diagnostics": {"success": True}},
            groups_={0: "DE"},
            n_groups=1,
            t_scale_params={"ds_min": origin - pd.Timedelta(days=1826), "ds_max": origin - pd.Timedelta(days=1)},
            y_scale_params={0: {"scaler": "maxabs", "y_min": 0.0, "y_max": 1.0}},
            method="mapx",
            data=frame.copy(),
            group=np.zeros(len(frame), dtype=int),
            _get_leaf_components=lambda: [],
        )

    def fake_training_frame(model, selected_units=None):
        ds = pd.date_range(origin - pd.Timedelta(days=91), periods=91, freq="D")
        return pd.DataFrame(
            {
                "series": "DE",
                "ds": ds,
                "y_actual": np.linspace(1.0, 2.0, len(ds)),
                "y_fit": np.linspace(1.0, 2.0, len(ds)),
                "residual": np.zeros(len(ds)),
            }
        )

    def fake_seasonality(**kwargs):
        class FakeModel:  # not used by plotting because this function is mocked
            pass

        output = kwargs["output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"fake-png")
        grid = pd.DataFrame(
            {
                "unit": kwargs["unit_label"],
                "ds": pd.to_datetime(kwargs["grid_dates"]),
                "context_annual": np.zeros(len(kwargs["grid_dates"])),
                "target_annual": np.zeros(len(kwargs["grid_dates"])),
            }
        )
        return {
            "unit": kwargs["unit_label"],
            "correlation_context_vs_target_annual": 0.5,
            "context_amplitude": 1.0,
            "target_annual_amplitude": 2.0,
            "context_peak": "Jul 01",
            "target_peak": "Jan 01",
            "target_meta": {"uniform_constant": 0.5},
        }, grid

    def fake_no_truth(model, **kwargs):
        dates = pd.date_range(pd.Timestamp(kwargs["origin"]), periods=kwargs["horizon"], freq="D")
        frame = pd.DataFrame(
            {
                "ds": dates,
                "t": np.linspace(1.0, 2.0, len(dates)),
                "yhat_total": np.full(len(dates), 150.0),
                "yhat_total_7d_mean": np.full(len(dates), 150.0),
                "annual_component": np.zeros(len(dates)),
            }
        )
        return frame, {
            "origin": kwargs["origin"],
            "horizon_steps": kwargs["horizon"],
            "freq": "D",
            "horizon_start": dates[0].strftime("%Y-%m-%d"),
            "horizon_end": dates[-1].strftime("%Y-%m-%d"),
            "n_days": len(dates),
            "test_truth_used": False,
            "annual_component": {"uniform_constant": 0.5},
            "predicted_total_min": 150.0,
            "predicted_total_max": 150.0,
            "predicted_total_7d_min": 150.0,
            "predicted_total_7d_max": 150.0,
            "predicted_total_7d_min_date": dates[0].strftime("%Y-%m-%d"),
            "predicted_total_7d_max_date": dates[-1].strftime("%Y-%m-%d"),
        }

    def fake_no_truth_plot(*args, **kwargs):
        output = kwargs["output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"fake-png")
        return str(output)

    monkeypatch.setattr(train_eval, "get_adapter", lambda root, spec: FakeAdapter())
    monkeypatch.setattr(train_eval, "fit_context_model", fake_fit_context)
    monkeypatch.setattr(train_eval, "fit_target_map", fake_fit_target)
    monkeypatch.setattr(train_eval, "training_fit_dataframe", fake_training_frame)
    monkeypatch.setattr(train_eval, "plot_seasonality_transfer", fake_seasonality)
    monkeypatch.setattr(train_eval, "no_truth_forecast_frame", fake_no_truth)
    monkeypatch.setattr(train_eval, "plot_no_truth_forecast", fake_no_truth_plot)
    message, summary = train_eval.run_train_eval(tmp_path, spec)
    assert "training-only" in message
    assert summary["training_only"] is True and summary["test_truth_used"] is False
    assert summary["selected_units"] == ["DE", "FR"]
    out_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "train_eval"
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "train_metrics.csv").is_file()
    assert (out_dir / "no_truth_forecasts.csv").is_file()
    assert (out_dir / "plots" / f"three_panel_DE_{origin:%Y-%m-%d}.png").is_file()
    assert (out_dir / "plots" / "forecast_DE_T2_365_no_truth.png").is_file()
    assert load_state(tmp_path, spec)["stages"]["train_eval"]["status"] == "done"


def test_train_eval_local_dataset_without_default_representatives_uses_two_units(tmp_path: Path):
    from types import SimpleNamespace

    from next_loop import train_eval
    from next_loop.runtime import FitResult

    _copy_design(tmp_path)
    spec = get_dataset("A5_ozone")
    origin = pd.Timestamp(spec.default_t1_origins[0])
    train_dates = pd.date_range(origin - pd.Timedelta(days=91), periods=91, freq="D")

    class FakeAdapter:
        implemented = True
        shared_context = False

        def load_training_targets(self, origin_arg, train_days=91, units=None):
            o = pd.Timestamp(origin_arg)
            dates = pd.date_range(o - pd.Timedelta(days=91), periods=91, freq="D")
            frame = pd.DataFrame({"ds": dates, "y": np.linspace(0.02, 0.05, len(dates))})
            return {code: frame.copy() for code in ["SITE_A", "SITE_B", "SITE_C"]}, {code: "cache" for code in ["SITE_A", "SITE_B", "SITE_C"]}

        def unit_eligibility(self, targets, min_train_days=73):
            return sorted(targets), {}

        def load_context(self, code, origin_arg):
            dates = pd.date_range(pd.Timestamp(origin_arg) - pd.DateOffset(years=1), pd.Timestamp(origin_arg) - pd.Timedelta(days=1), freq="D")
            return pd.DataFrame({"ds": dates, "y": 10.0 + 8.0 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)})

        def provenance_snapshot(self):
            return {"fake_adapter": True}

    def fake_fit_context(template, frame, **kwargs):
        model = SimpleNamespace(trace=None, fit_info={"mcmc_diagnostics": {"ok": True}}, groups_={0: "SITE_A"}, n_groups=1)
        return FitResult(model=model, attempts=[{"samples": 1000, "tune": 1000}], diagnostics_ok=True, diagnostics_reason="mocked ok")

    def fake_fit_target(template, frame, **kwargs):
        return SimpleNamespace(
            trace=None, map_approx={}, fit_info={"map_diagnostics": {"success": True}},
            groups_={0: "SITE_A"}, n_groups=1,
            t_scale_params={"ds_min": origin - pd.Timedelta(days=365), "ds_max": origin - pd.Timedelta(days=1)},
            y_scale_params={0: {"scaler": "maxabs", "y_min": 0.0, "y_max": 1.0}},
            method="mapx", data=frame.copy(), group=np.zeros(len(frame), dtype=int),
            _get_leaf_components=lambda: [],
        )

    def fake_training_frame(model, selected_units=None):
        return pd.DataFrame({"series": "SITE_A", "ds": train_dates[:2], "y_actual": [1.0, 2.0], "y_fit": [1.0, 2.0], "residual": [0.0, 0.0]})

    def fake_plot(**kwargs):
        out = kwargs["output"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"fake")
        if "grid_dates" in kwargs:
            grid = pd.DataFrame({"unit": kwargs["unit_label"], "ds": pd.to_datetime(kwargs["grid_dates"]), "context_annual": 0.0, "target_annual": 0.0})
            return {"unit": kwargs["unit_label"], "target_meta": {}}, grid
        return str(out)

    def fake_no_truth(model, **kwargs):
        dates = pd.date_range(pd.Timestamp(kwargs["origin"]), periods=kwargs["horizon"], freq="D")
        frame = pd.DataFrame({"ds": dates, "t": np.linspace(1.0, 2.0, len(dates)), "yhat_total": 0.03, "yhat_total_7d_mean": 0.03, "annual_component": 0.0})
        return frame, {"origin": kwargs["origin"], "horizon_steps": kwargs["horizon"], "freq": "D", "horizon_start": dates[0].strftime("%Y-%m-%d"), "horizon_end": dates[-1].strftime("%Y-%m-%d"), "n_days": len(dates), "test_truth_used": False, "annual_component": {}, "predicted_total_min": 0.03, "predicted_total_max": 0.03, "predicted_total_7d_min": 0.03, "predicted_total_7d_max": 0.03, "predicted_total_7d_min_date": dates[0].strftime("%Y-%m-%d"), "predicted_total_7d_max_date": dates[-1].strftime("%Y-%m-%d")}

    monkeypatch = __import__("pytest").MonkeyPatch()
    monkeypatch.setattr(train_eval, "get_adapter", lambda root, spec: FakeAdapter())
    monkeypatch.setattr(train_eval, "fit_context_model", fake_fit_context)
    monkeypatch.setattr(train_eval, "fit_target_map", fake_fit_target)
    monkeypatch.setattr(train_eval, "training_fit_dataframe", fake_training_frame)
    monkeypatch.setattr(train_eval, "plot_seasonality_transfer", fake_plot)
    monkeypatch.setattr(train_eval, "plot_three_panel", lambda **kw: {"path": str(kw["output"])})
    monkeypatch.setattr(train_eval, "plot_train_fit", lambda **kw: str(kw["output"]))
    monkeypatch.setattr(train_eval, "no_truth_forecast_frame", fake_no_truth)
    monkeypatch.setattr(train_eval, "plot_no_truth_forecast", fake_plot)
    try:
        _message, summary = train_eval.run_train_eval(tmp_path, spec)
    finally:
        monkeypatch.undo()
    assert summary["selected_units"] == ["SITE_A", "SITE_B"]


def test_methodology_runs_nonpause_without_refits_and_records_gaps(tmp_path: Path):
    from next_loop.methodology import run_methodology

    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    approve_design(tmp_path, spec, note="approved")
    hashes = design_hashes(tmp_path, spec)
    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    run_dir.mkdir(parents=True)
    rows = []
    for method, base in [
        ("vangja_transfer", 0.9),
        ("vangja_notransfer", 1.0),
        ("vangja_target_only", 1.2),
        ("arima_111", 1.05),
    ]:
        for i, origin in enumerate(["2018-01-01", "2018-04-02"]):
            for series in ["DE", "FR"]:
                rows.append(
                    {
                        "series": series,
                        "origin": origin,
                        "horizon": "T1",
                        "config": method,
                        "n": 91,
                        "mae": 1.0,
                        "rmse": 1.0,
                        "mape": 0.1,
                        "mae_scaled": base + 0.01 * i,
                        "persistence_mae_scaled": 1.0,
                        "rel_mae": base + 0.05 * i,
                        "excluded": False,
                        "target_scale": 100.0,
                        "fallback": False,
                        "fallback_reason": "",
                    }
                )
    pd.DataFrame(rows).to_csv(run_dir / "metrics.csv", index=False)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "schema": "vangja-next-run-summary/1",
                "dataset_id": "A2_opsd",
                "slug": "opsd_load",
                "design_hashes": hashes,
                "horizons": {
                    "T1": {
                        "vangja_transfer": {"median_rel_mae": 0.95},
                        "best_baseline": {"name": "arima_111", "median_rel_mae": 1.05},
                    }
                },
                "arms_metadata": [
                    {"name": "vangja_transfer", "label": "headline", "status": "available", "reason": "design"},
                    {"name": "vangja_transfer_trend", "label": "trend", "status": "unavailable", "reason": "no slope"},
                ],
            }
        )
    )
    from next_loop.workflow_state import approval_path, sha256_file
    (run_dir / "manifest.json").write_text(json.dumps({
        "schema": "vangja-next-run-manifest/1",
        "dataset_id": "A2_opsd",
        "slug": "opsd_load",
        "design_hashes": hashes,
        "approval_hash": sha256_file(approval_path(tmp_path, spec)),
    }))
    record_stage(tmp_path, spec, "run", status="done", design_hashes=hashes,
                 artifacts={"summary": "next_loop/work/A2_opsd/run/summary.json",
                            "manifest": "next_loop/work/A2_opsd/run/manifest.json"})
    with (tmp_path / "next_loop" / "design" / "DESIGN_COMMON.md").open("a", encoding="utf-8") as handle:
        handle.write("\n<!-- future-dataset convention update -->\n")
    message, summary = run_methodology(tmp_path, spec, n_bootstrap=20)
    assert "non-pause" in message and "no model refits" in message
    assert summary["no_refits"] is True
    assert summary["horizons"] == ["T1"]
    assert len(summary["paired_contrasts"]) >= 2
    assert any(g["analysis"] == "posterior_predictive_target/calibration" for g in summary["gaps"])
    meth_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "methodology"
    assert (meth_dir / "REPORT.md").is_file()
    assert (meth_dir / "tables" / "gaps.csv").is_file()
    assert (meth_dir / "tables" / "section11_retention_inventory.csv").is_file()
    assert load_state(tmp_path, spec)["stages"]["methodology"]["status"] == "done"


def test_ppc_actual_raw_keeps_adapter_units():
    from next_loop.bayesian_workflow import _ppc_actual_raw

    frame = pd.DataFrame({"y": np.array([10.0, 12.5, -1.5])})
    np.testing.assert_allclose(_ppc_actual_raw(frame), np.array([10.0, 12.5, -1.5]))


def test_paper_appendix_includes_workflow_figures_and_layout_fixes(tmp_path: Path):
    from next_loop.paper_layout import apply_paper_layout
    from next_loop.paper_update import _copy_workflow_figures

    spec = get_dataset("A2_opsd")
    # Figure copy helper uses persisted workflow plots and a paper-relative path.
    plots = tmp_path / "next_loop" / "work" / "A2_opsd" / "bayesian_workflow" / "plots"
    plots.mkdir(parents=True)
    for name in ("prior_predictive_DE.png", "ppc_DE.png", "prior_sensitivity_DE.png", "transfer_prior_DE.png"):
        (plots / name).write_bytes(b"fake-png")
    paper_dir = tmp_path / "paper"
    (paper_dir / "main").mkdir(parents=True)
    figures = _copy_workflow_figures(
        tmp_path,
        spec,
        paper_dir,
        {"selected_units": ["DE"]},
    )
    assert set(figures["DE"]) == {"prior_predictive", "ppc", "prior_sensitivity", "transfer_prior"}
    assert (paper_dir / "main" / figures["DE"]["ppc"]).is_file()

    method = {
        "horizons": ["T1"],
        "comparison_table": [{"horizon": "T1", "model": "vangja_transfer", "median_rel_mae": 0.5, "n_cells": 4}],
        "paired_contrasts": [],
        "negative_transfer_by_origin": [],
        "gaps": [],
    }
    wf = {
        "selected_units": ["DE"],
        "units": {
            "DE": {
                "prior_predictive": {"coverage_within_observed_range": 0.6},
                "context_ppc": {"coverage_95": 0.95, "mae_median": 2.0},
                "context_convergence": {"diagnostics_ok": True},
                "prior_sensitivity": [],
            }
        },
    }
    text, _ = _build_appendix(
        spec=spec,
        methodology_summary=method,
        methodology_manifest_sha="a" * 64,
        methodology_summary_rel="next_loop/work/A2_opsd/methodology/summary.json",
        workflow_summary=wf,
        workflow_manifest_sha="b" * 64,
        workflow_summary_rel="next_loop/work/A2_opsd/bayesian_workflow/summary.json",
        workflow_figures=figures,
    )
    assert r"\includegraphics" in text
    assert r"\label{fig:dataset-opsd-load-ppc}" in text
    assert r"\caption{Prior predictive check for representative context unit DE" in text

    gen = paper_dir / "main" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    (gen / "wide.tex").write_text(
        "% generated\n\\begin{tabular}{lrrrrrrrrrr}\n\\hline\na & b & c & d & e & f & g & h & i & j \\\\\n\\hline\n\\end{tabular}\n"
    )
    (gen / "narrow.tex").write_text(
        "% generated\n\\begin{tabular}{lrr}\n\\hline\na & 1 & 2 \\\\\n\\hline\n\\end{tabular}\n"
    )
    doc = (
        "\\documentclass{article}\n\\usepackage{hyperref}\n\\begin{document}\n"
        "\\section{Results}\n"
        "\\begin{table}[p]\n\\centering\n\\caption{Wide.}\n\\label{tab:wide}\n"
        "\\scriptsize\n\\input{generated/wide.tex}\n\\end{table}\n"
        "\\begin{table}[p]\n\\centering\n\\caption{Narrow.}\n\\label{tab:narrow}\n"
        "\\input{generated/narrow.tex}\n\\end{table}\n"
        "\\appendix\n\\section{Diagnostics}\n"
        "\\bibliographystyle{amsplain}\n\\bibliography{refs}\n"
        "\\input{dataset_appendix_opsd_load.tex}\n\\end{document}\n"
    )
    fixed, info = apply_paper_layout(doc, paper_dir / "main", appendix_input="dataset_appendix_opsd_load.tex")
    assert "\\usepackage{rotating}" in fixed
    assert "\\usepackage[section]{placeins}" in fixed
    assert fixed.index("\\input{dataset_appendix_opsd_load.tex}") < fixed.index("\\bibliographystyle")
    assert fixed.index("\\FloatBarrier") < fixed.index("\\appendix")
    assert "\\begin{sidewaystable}[!htbp]" in fixed
    assert "\\begin{table}[!htbp]" in fixed
    assert "\\footnotesize" in fixed and "\\small" in fixed
    assert "\\resizebox" not in fixed
    assert info["table_layout"]["tables"] == 2
    assert info["table_layout"]["landscape"] == 1
    again, _ = apply_paper_layout(fixed, paper_dir / "main", appendix_input="dataset_appendix_opsd_load.tex")
    assert again == fixed


def test_paper_story_rewrites_main_story_and_moves_legacy_results(tmp_path: Path):
    from next_loop.paper_layout import apply_paper_layout
    from next_loop.paper_story import apply_paper_story, build_story_payload

    spec = get_dataset("A2_opsd")
    summary = {
        "horizons": ["T1", "T2"],
        "comparison_table": [
            {"horizon": "T1", "model": "vangja_transfer", "median_rel_mae": 0.5002, "n_units": 147},
            {"horizon": "T1", "model": "vangja_notransfer", "median_rel_mae": 0.6903, "n_units": 147},
            {"horizon": "T1", "model": "vangja_target_only", "median_rel_mae": 0.6903, "n_units": 147},
            {"horizon": "T1", "model": "hw_da", "median_rel_mae": 0.5255, "n_units": 147},
            {"horizon": "T2", "model": "vangja_transfer", "median_rel_mae": 0.5743, "n_units": 71},
            {"horizon": "T2", "model": "vangja_notransfer", "median_rel_mae": 0.8800, "n_units": 71},
            {"horizon": "T2", "model": "vangja_target_only", "median_rel_mae": 0.8799, "n_units": 71},
            {"horizon": "T2", "model": "seasonal_naive_mean", "median_rel_mae": 0.8925, "n_units": 71},
        ],
    }
    payload, claims = build_story_payload(
        [{"spec": spec, "summary": summary, "summary_rel": "next_loop/work/A2_opsd/methodology/summary.json", "manifest_sha": "a" * 64}]
    )
    assert claims and all(c["id"].startswith("NS-A2_opsd-") for c in claims)
    assert "0.5002" in payload["abstract"]
    assert "Vangja model with partial pooling and transfer" in payload["abstract"]
    assert "smart-home" in payload["abstract"]
    assert "intentional negative result" in payload["abstract"]
    assert "just-for-fun" not in payload["abstract"]
    assert "TimeSeers" not in payload["abstract"]
    assert "hierarchical no-transfer" in payload["abstract"]
    assert "maxabs/individual scaling and single-start MAP" in payload["methodology_block"]
    assert "minmax/individual scaling and single-start MAP" not in payload["methodology_block"]
    assert "anchored raw-product partial-pooling UniformConstant on $[-2,2]$" in payload["methodology_block"]
    assert "sign-flipping uniform constant on $[-1,1]$" not in payload["methodology_block"]
    assert "tab:next_loop_main" in payload["results_block"]
    doc = (
        "\\documentclass{amsart}\n\\begin{document}\n\\begin{abstract}\nOld stocks abstract.\n\\newline\n\\noindent \\textit{Keywords.} Bayesian\n\\end{abstract}\n"
        "\\section{Introduction}\nOld intro.\n"
        "\\section{Methodology and experimental design}\\label{ch_methodology}\nOld methods.\n"
        "\\section{Results}\\label{ch_results}\n\\input{generated/results_section.tex}\nOld stocks results.\n"
        "\\section{Limitations}\\label{ch_limitations}\nOld limitations.\n"
        "\\section{Conclusion}\\label{ch_conclusion}\nOld conclusion.\n"
        "\\appendix\n\\section{Diagnostics}\\label{app:diagnostics}\nOld appendix.\n"
        "\\bibliographystyle{amsplain}\n\\bibliography{refs}\n\\end{document}\n"
    )
    story_text, info = apply_paper_story(doc, payload)
    assert info["moved_legacy_results"] is True
    assert "Old stocks abstract" not in story_text
    assert "Old stocks results" in story_text
    assert "\\label{app:legacy_results}" in story_text
    assert story_text.index("\\label{app:legacy_results}") < story_text.index("\\bibliographystyle")
    assert "subch_datasets" in story_text
    assert "tab:next_loop_main" in story_text
    assert "Old limitations" in story_text and "Point forecasts and calibration" in story_text
    assert "The eight datasets in Section" in story_text
    again, _ = apply_paper_story(story_text, payload)
    assert again == story_text
    # layout places dataset appendix before legacy appendix and bibliography
    layout_text, layout_info = apply_paper_layout(
        again, tmp_path / "main", appendix_input="dataset_appendix_opsd_load.tex"
    )
    assert layout_text.index("\\input{dataset_appendix_opsd_load.tex}") < layout_text.index("\\label{app:legacy_results}")
    assert layout_text.index("\\label{app:legacy_results}") < layout_text.index("\\bibliographystyle")
    assert layout_info["table_layout"]["tables"] >= 1


def test_methodology_consumes_audit_tables_without_gaps(tmp_path: Path):
    from next_loop.methodology import run_methodology

    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    approve_design(tmp_path, spec, note="approved")
    hashes = design_hashes(tmp_path, spec)
    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    run_dir.mkdir(parents=True)
    rows = []
    for config, base in [("vangja_transfer", 0.9), ("vangja_notransfer", 1.0), ("vangja_target_only", 1.2), ("vangja_oracle", 0.8), ("hw_da", 1.05)]:
        for origin in ["2018-01-01", "2018-04-02"]:
            for series in ["DE", "FR"]:
                rows.append({"series": series, "origin": origin, "horizon": "T1", "config": config, "n": 91, "mae": 1.0, "rmse": 1.0, "mape": 0.1, "mae_scaled": base, "persistence_mae_scaled": 1.0, "rel_mae": base, "excluded": False, "target_scale": 100.0, "fallback": False, "fallback_reason": ""})
    pd.DataFrame(rows).to_csv(run_dir / "metrics.csv", index=False)
    (run_dir / "summary.json").write_text(json.dumps({"schema": "vangja-next-run-summary/1", "dataset_id": "A2_opsd", "slug": "opsd_load", "design_hashes": hashes, "horizons": {"T1": {"vangja_transfer": {"median_rel_mae": 0.9}, "best_baseline": {"name": "hw_da", "median_rel_mae": 1.05}}}, "arms_metadata": []}))
    (run_dir / "manifest.json").write_text(json.dumps({"schema": "vangja-next-run-manifest/1"}))
    audit = run_dir / "audit"
    tables = audit / "tables"
    tables.mkdir(parents=True)
    (audit / "summary.json").write_text(json.dumps({"schema": "vangja-next-audit/1"}))
    (audit / "manifest.json").write_text(json.dumps({"schema": "vangja-next-audit-manifest/1"}))
    pd.DataFrame([{"origin": "2018-01-01", "series": "DE", "context_similarity": 0.2}]).to_csv(tables / "descriptors.csv", index=False)
    pd.DataFrame([{"origin": "2018-01-01", "series": "DE", "horizon": "T1", "coverage_95": 0.9, "crps_mean": 1.0, "pit_mean": 0.5, "convergence_ok": False}]).to_csv(tables / "calibration_summary.csv", index=False)
    pd.DataFrame([{"origin": "2018-01-01", "series": "DE", "arm": "context_N", "status": "done"}]).to_csv(tables / "context_arms.csv", index=False)
    pd.DataFrame([{"origin": "2018-01-01", "series": "DE", "variable": "fs_0 - beta", "cov_condition_number": 2.0}]).to_csv(tables / "covariance_source_summary.csv", index=False)
    pd.DataFrame([{"origin": "2018-01-01", "series": "DE", "max_abs_cov_diff": 0.001}]).to_csv(tables / "covariance_comparison.csv", index=False)
    pd.DataFrame([{"contrast": "vangja_transfer vs vangja_transfer_parametric", "horizon": "T1", "n_paired": 2, "median_diff_second_minus_transfer": 0.01}]).to_csv(tables / "audit_paired_comparisons.csv", index=False)
    pd.DataFrame([{"origin": "2018-01-01", "series": "DE", "status": "done"}]).to_csv(tables / "scaling_sensitivity_cells.csv", index=False)
    pd.DataFrame([{"origin": "2018-01-01", "series": "DE", "horizon": "T1", "range": 0.0}]).to_csv(tables / "repeated_seeds_summary.csv", index=False)
    pd.DataFrame([{"origin": "2018-01-01", "series": "DE", "annual_curve_correlation": 0.5}]).to_csv(tables / "seasonal_diagnostics.csv", index=False)
    pd.DataFrame([{"origin": "2018-01-01", "series": "DE", "distinct_solutions": 1}]).to_csv(tables / "map_multistart.csv", index=False)
    pd.DataFrame([{"regime": "aligned_shared", "ratio_transfer_over_notransfer": 1.0}]).to_csv(tables / "mechanism_summary.csv", index=False)
    pd.DataFrame([{"origin": "2018-01-01", "series": "DE", "horizon": "T1", "config": "context_X", "rel_mae": 0.9, "n": 91, "mae": 1.0, "rmse": 1.0, "mape": 0.1, "mae_scaled": 0.9, "persistence_mae_scaled": 1.0, "excluded": False, "target_scale": 100.0, "fallback": False, "fallback_reason": ""}, {"origin": "2018-01-01", "series": "DE", "horizon": "T1", "config": "context_N", "rel_mae": 1.1, "n": 91, "mae": 1.0, "rmse": 1.0, "mape": 0.1, "mae_scaled": 1.1, "persistence_mae_scaled": 1.0, "excluded": False, "target_scale": 100.0, "fallback": False, "fallback_reason": ""}]).to_csv(tables / "audit_metrics.csv", index=False)
    pd.DataFrame().to_csv(audit / "failures.csv", index=False)
    message, summary = run_methodology(tmp_path, spec, n_bootstrap=20)
    assert "audit tables present: True" in message
    assert summary["calibration"] and summary["parametric_sensitivity"] and summary["mechanism"]
    assert summary["posterior_predictive_categories"] and summary["arm_ablation_summary"]
    assert summary["qa_rows"] and "failures_summary" in summary
    assert not any(g["analysis"] == "posterior_predictive_target/calibration" for g in summary["gaps"])
    assert any("failed at least one convergence gate" in x for x in summary["limitations"])
    assert (tmp_path / "next_loop" / "work" / "A2_opsd" / "methodology" / "tables" / "calibration_summary.csv").is_file()


def test_run_resume_preserves_failures_and_calls_audit(tmp_path: Path, monkeypatch):
    from next_loop import run_experiment as R

    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    approve_design(tmp_path, spec, note="approved")
    hashes = design_hashes(tmp_path, spec)
    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    cells_dir = run_dir / "cells"
    cells_dir.mkdir(parents=True)
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "forecasts").mkdir(parents=True)
    from next_loop.run_checkpoints import SCHEMA_ORIGIN
    for origin_ts, horizon_cases in R._origin_plan(spec):
        origin = origin_ts.strftime("%Y-%m-%d")
        fingerprint = R._origin_fingerprint(spec, hashes, "none", 42, origin, horizon_cases)
        (run_dir / "checkpoints" / f"{origin}.json").write_text(
            json.dumps({"schema": SCHEMA_ORIGIN, "fingerprint": fingerprint, "source_files": {}, "summary": {"n_metric_rows": 1, "n_failures": 1}})
        )
        metric_rows = []
        for config, rel_mae in (
            ("vangja_transfer", 1.0),
            ("vangja_transfer_only", 0.8),
            ("vangja_notransfer", 1.1),
            ("vangja_target_only", 1.2),
            ("vangja_oracle", 0.9),
            ("hw_da", 1.05),
        ):
            metric_rows.append(
                {
                    "series": "DE", "origin": origin, "horizon": "T1", "config": config,
                    "n": 91, "mae": 1.0, "rmse": 1.0, "mape": 0.1, "mae_scaled": rel_mae,
                    "persistence_mae_scaled": 1.0, "rel_mae": rel_mae, "excluded": False,
                    "target_scale": 100.0, "fallback": False, "fallback_reason": "",
                }
            )
        pd.DataFrame(metric_rows).to_csv(run_dir / "metrics" / f"metrics_{origin}.csv", index=False)
        pd.DataFrame([{"origin": origin, "series": "CS", "stage": "eligibility_train", "method": "", "horizon": "", "reason": "n_train=0 (<73)"}]).to_csv(run_dir / "metrics" / f"failures_{origin}.csv", index=False)
    pd.DataFrame([{"dataset_id": "A2_opsd", "origin": spec.default_t1_origins[0], "series": "CS", "horizon": "", "decision": "excluded", "reason": "n_train=0 (<73)"}]).to_csv(run_dir / "availability.csv", index=False)

    class FakeAdapter:
        implemented = True

        def load_full_daily_targets(self):
            dates = pd.date_range("2015-01-01", "2019-04-30", freq="D")
            return {"DE": pd.DataFrame({"ds": dates, "y": np.ones(len(dates)) * 100.0})}, {"DE": "transparency"}

    called = {}

    def fake_audit(**kwargs):
        called.update(kwargs)
        return {"n_audit_metric_rows": 0, "n_failures": 0, "n_calibration_rows": 0}

    monkeypatch.setattr(R, "get_adapter", lambda root, spec: FakeAdapter())
    monkeypatch.setattr(R, "run_audit_suite", fake_audit)
    message, summary = R.run_experiment(tmp_path, spec, resume=True)
    assert called
    assert "Audit suite:" in message
    failures = pd.read_csv(run_dir / "failures.csv")
    availability = pd.read_csv(run_dir / "availability.csv")
    assert len(failures) == 4 and len(availability) == 1
    assert summary["audit"]["n_audit_metric_rows"] == 0
    t1 = summary["horizons"]["T1"]
    assert t1["vangja_transfer_only"]["median_rel_mae"] == pytest.approx(0.8)
    assert t1["vangja_oracle"]["median_rel_mae"] == pytest.approx(0.9)
    assert "Vangja: transfer only: 0.8000" in message
    assert "Full-history reference: 0.9000" in message


def test_run_paper_integration_applies_story_layout_and_claims(tmp_path: Path):
    from next_loop.paper_update import run_paper

    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    approve_design(tmp_path, spec, note="approved")
    hashes = design_hashes(tmp_path, spec)
    meth = tmp_path / "next_loop" / "work" / "A2_opsd" / "methodology"
    meth.mkdir(parents=True)
    summary = {
        "schema": "vangja-next-methodology-summary/1",
        "dataset_id": "A2_opsd",
        "slug": "opsd_load",
        "design_hashes": hashes,
        "horizons": ["T1"],
        "comparison_table": [
            {"horizon": "T1", "model": "vangja_transfer", "median_rel_mae": 0.5002, "n_units": 147},
            {"horizon": "T1", "model": "vangja_notransfer", "median_rel_mae": 0.6903, "n_units": 147},
            {"horizon": "T1", "model": "vangja_target_only", "median_rel_mae": 0.6903, "n_units": 147},
            {"horizon": "T1", "model": "hw_da", "median_rel_mae": 0.5255, "n_units": 147},
        ],
        "paired_contrasts": [],
        "negative_transfer_by_origin": [],
        "gaps": [],
    }
    (meth / "summary.json").write_text(json.dumps(summary))
    (meth / "manifest.json").write_text(json.dumps({"schema": "vangja-next-methodology-manifest/1"}))
    from next_loop.workflow_state import approval_path, sha256_file
    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(json.dumps({
        "schema": "vangja-next-run-summary/1", "dataset_id": "A2_opsd",
        "slug": "opsd_load", "design_hashes": hashes,
    }))
    (run_dir / "manifest.json").write_text(json.dumps({
        "schema": "vangja-next-run-manifest/1", "dataset_id": "A2_opsd",
        "slug": "opsd_load", "design_hashes": hashes,
        "approval_hash": sha256_file(approval_path(tmp_path, spec)),
    }))
    record_stage(tmp_path, spec, "run", status="done", design_hashes=hashes,
                 artifacts={"summary": "next_loop/work/A2_opsd/run/summary.json",
                            "manifest": "next_loop/work/A2_opsd/run/manifest.json"})
    with (tmp_path / "next_loop" / "design" / "DESIGN_COMMON.md").open("a", encoding="utf-8") as handle:
        handle.write("\n<!-- future-dataset convention update -->\n")
    (tmp_path / "paper" / "main").mkdir(parents=True)
    (tmp_path / "paper" / "jss").mkdir(parents=True)
    (tmp_path / "paper" / "main" / "paper.tex").write_text(
        "\\documentclass{amsart}\n\\begin{document}\n\\begin{abstract}\nOld abstract.\n\\newline\n\\noindent \\textit{Keywords.} test\n\\end{abstract}\n"
        "\\section{Introduction}\nIntro.\n\\section{Methodology and experimental design}\\label{ch_methodology}\nMethods.\n"
        "\\section{Results}\\label{ch_results}\n\\input{generated/results_section.tex}\nOld stocks results.\n"
        "\\section{Limitations}\\label{ch_limitations}\nOld limits.\n\\section{Conclusion}\\label{ch_conclusion}\nOld conclusion.\n"
        "\\section{AI-use statement}\\label{ch_ai_use}\nOld AI.\n\\appendix\n\\section{Diagnostics}\\label{app:diagnostics}\nOld appendix.\n"
        "\\bibliographystyle{amsplain}\n\\bibliography{refs}\n\\end{document}\n"
    )
    (tmp_path / "paper" / "jss" / "paper.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\n\\section{AI-use statement}\\label{sec:aiuse}\nOld JSS AI.\n\\section{Conclusion}\nEnd.\n\\end{document}\n"
    )
    message, info = run_paper(tmp_path, spec, rebuild=False)
    assert "paper update complete" in message
    main = (tmp_path / "paper" / "main" / "paper.tex").read_text()
    assert "Old stocks results" not in main
    assert "\\label{tab:next_loop_main}" in main
    assert "\\usepackage{rotating}" in main
    assert "\\input{dataset_appendix_opsd_load.tex}" in main
    assert "\\input{dataset_appendix_smart_home.tex}" in main
    assert "\\input{dataset_appendix_stocks.tex}" in main
    assert main.index("\\input{dataset_appendix_opsd_load.tex}") < main.index("\\bibliographystyle")
    assert main.index("\\input{dataset_appendix_smart_home.tex}") < main.index("\\input{dataset_appendix_stocks.tex}")
    assert main.index("\\input{dataset_appendix_stocks.tex}") < main.index("\\bibliographystyle")
    # all ten appendices exist, including the seven placeholders
    for slug in ["opsd_load", "melbourne_pedestrian", "epa_ozone", "eurostat_mortality", "monash_solar", "buildingsbench", "bike_share", "camels_streamflow", "smart_home", "stocks"]:
        path = tmp_path / "paper" / "main" / f"dataset_appendix_{slug}.tex"
        assert path.is_file(), slug
    assert "Placeholder" in (tmp_path / "paper" / "main" / "dataset_appendix_melbourne_pedestrian.tex").read_text()
    assert "\\label{app:dataset-smart-home}" in (tmp_path / "paper" / "main" / "dataset_appendix_smart_home.tex").read_text()
    assert "\\label{app:dataset-stocks}" in (tmp_path / "paper" / "main" / "dataset_appendix_stocks.tex").read_text()
    appendix_claims = json.loads((tmp_path / "next_loop" / "work" / "A2_opsd" / "paper" / "claims.json").read_text())["claims"]
    assert any(c["id"].startswith("NL-A2_opsd-") for c in appendix_claims)
    story_claims = json.loads((tmp_path / "next_loop" / "work" / "paper_story" / "paper" / "claims.json").read_text())["claims"]
    assert any(c["id"].startswith("NS-A2_opsd-") for c in story_claims)


def test_run_paper_fills_previous_placeholder_and_revises_story_after_new_dataset(tmp_path: Path):
    from next_loop.paper_update import run_paper

    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    approve_design(tmp_path, spec, note="approved")
    hashes = design_hashes(tmp_path, spec)
    a2 = tmp_path / "next_loop" / "work" / "A2_opsd" / "methodology"
    a2.mkdir(parents=True)
    (a2 / "summary.json").write_text(json.dumps({
        "schema": "x", "dataset_id": "A2_opsd", "slug": "opsd_load", "design_hashes": hashes,
        "horizons": ["T1"],
        "comparison_table": [
            {"horizon": "T1", "model": "vangja_transfer", "median_rel_mae": 0.5002, "n_units": 147},
            {"horizon": "T1", "model": "vangja_notransfer", "median_rel_mae": 0.6903, "n_units": 147},
            {"horizon": "T1", "model": "vangja_target_only", "median_rel_mae": 0.6903, "n_units": 147},
            {"horizon": "T1", "model": "hw_da", "median_rel_mae": 0.5255, "n_units": 147},
        ],
        "paired_contrasts": [], "negative_transfer_by_origin": [], "gaps": [],
    }))
    (a2 / "manifest.json").write_text("{}")
    a7 = tmp_path / "next_loop" / "work" / "A7_pedestrian" / "methodology"
    a7.mkdir(parents=True)
    (a7 / "summary.json").write_text(json.dumps({
        "schema": "x", "dataset_id": "A7_pedestrian", "slug": "melbourne_pedestrian",
        "design_hashes": {}, "horizons": ["T1"],
        "comparison_table": [
            {"horizon": "T1", "model": "vangja_transfer", "median_rel_mae": 0.8000, "n_units": 10},
            {"horizon": "T1", "model": "vangja_notransfer", "median_rel_mae": 0.9000, "n_units": 10},
            {"horizon": "T1", "model": "vangja_target_only", "median_rel_mae": 0.9500, "n_units": 10},
            {"horizon": "T1", "model": "arima_111", "median_rel_mae": 0.8500, "n_units": 10},
        ],
        "paired_contrasts": [], "negative_transfer_by_origin": [], "gaps": [],
    }))
    (a7 / "manifest.json").write_text("{}")
    (tmp_path / "paper" / "main").mkdir(parents=True)
    (tmp_path / "paper" / "jss").mkdir(parents=True)
    (tmp_path / "paper" / "main" / "paper.tex").write_text(
        "\\documentclass{amsart}\n\\begin{document}\n\\begin{abstract}\nOld.\n\\newline\n\\noindent \\textit{Keywords.} x\n\\end{abstract}\n"
        "\\section{Introduction}\nIntro.\n\\section{Methodology and experimental design}\\label{ch_methodology}\nMethods.\n"
        "\\section{Results}\\label{ch_results}\nOld results.\n\\section{Limitations}\\label{ch_limitations}\nOld limits.\n"
        "\\section{Conclusion}\\label{ch_conclusion}\nOld conclusion.\n\\section{AI-use statement}\\label{ch_ai_use}\nOld AI.\n"
        "\\appendix\n\\bibliographystyle{amsplain}\n\\bibliography{refs}\n\\end{document}\n"
    )
    (tmp_path / "paper" / "jss" / "paper.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\n\\section{AI-use statement}\\label{sec:aiuse}\nOld.\n\\section{Conclusion}\nEnd.\n\\end{document}\n"
    )
    message, info = run_paper(tmp_path, spec, rebuild=False)
    assert "paper update complete" in message
    main = (tmp_path / "paper" / "main" / "paper.tex").read_text()
    assert "0.8000" in main  # new completed dataset appears in main results table/story
    assert "Melbourne" in main
    mel_app = (tmp_path / "paper" / "main" / "dataset_appendix_melbourne_pedestrian.tex").read_text()
    assert "Placeholder" not in mel_app
    assert "\\label{app:dataset-melbourne-pedestrian}" in mel_app
    # Both completed datasets have appendix claims; global story claims include both.
    a2_claims = json.loads((tmp_path / "next_loop" / "work" / "A2_opsd" / "paper" / "claims.json").read_text())["claims"]
    a7_claims = json.loads((tmp_path / "next_loop" / "work" / "A7_pedestrian" / "paper" / "claims.json").read_text())["claims"]
    assert any(c["id"].startswith("NL-A2_opsd-") for c in a2_claims)
    assert any(c["id"].startswith("NL-A7_pedestrian-") for c in a7_claims)
    story_claims = json.loads((tmp_path / "next_loop" / "work" / "paper_story" / "paper" / "claims.json").read_text())["claims"]
    assert any(c["id"].startswith("NS-A2_opsd-") for c in story_claims)
    assert any(c["id"].startswith("NS-A7_pedestrian-") for c in story_claims)
    assert set(info["story"]["datasets"]) == {"A2_opsd", "A7_pedestrian"}


def test_run_records_target_transform_and_resumes_matching_checkpoints(tmp_path: Path, monkeypatch):
    from next_loop import run_experiment as R

    _copy_design(tmp_path)
    spec = get_dataset("A2_opsd")
    approve_design(tmp_path, spec, note="approved")
    hashes = design_hashes(tmp_path, spec)
    run_dir = tmp_path / "next_loop" / "work" / "A2_opsd" / "run"
    for sub in ("cells", "metrics", "checkpoints", "forecasts"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    from next_loop.run_checkpoints import SCHEMA_ORIGIN
    for origin_ts, horizon_cases in R._origin_plan(spec):
        origin = origin_ts.strftime("%Y-%m-%d")
        fingerprint = R._origin_fingerprint(spec, hashes, "log1p", 42, origin, horizon_cases)
        (run_dir / "checkpoints" / f"{origin}.json").write_text(json.dumps({
            "schema": SCHEMA_ORIGIN, "fingerprint": fingerprint, "source_files": {},
            "summary": {"n_metric_rows": 1, "n_failures": 0},
        }))
        pd.DataFrame([{"series": "DE", "origin": origin, "horizon": "T1", "config": "vangja_transfer", "n": 91, "mae": 1.0, "rmse": 1.0, "mape": 0.1, "mae_scaled": 1.0, "persistence_mae_scaled": 1.0, "rel_mae": 1.0, "excluded": False, "target_scale": 100.0, "fallback": False, "fallback_reason": ""}]).to_csv(run_dir / "metrics" / f"metrics_{origin}.csv", index=False)
        pd.DataFrame(columns=["origin", "series", "stage", "method", "horizon", "reason"]).to_csv(run_dir / "metrics" / f"failures_{origin}.csv", index=False)
    pd.DataFrame(columns=["dataset_id", "origin", "series", "horizon", "decision", "reason"]).to_csv(run_dir / "availability.csv", index=False)

    class FakeAdapter:
        implemented = True
        target_transform = "log1p"

        def load_full_daily_targets(self):
            dates = pd.date_range("2015-01-01", "2019-04-30", freq="D")
            return {"DE": pd.DataFrame({"ds": dates, "y": np.ones(len(dates)) * 100.0})}, {"DE": "cache"}

    def fake_audit(**kwargs):
        return {"n_audit_metric_rows": 0, "n_failures": 0, "n_calibration_rows": 0}

    monkeypatch.setattr(R, "get_adapter", lambda root, spec: FakeAdapter())
    monkeypatch.setattr(R, "run_audit_suite", fake_audit)
    _, summary = R.run_experiment(tmp_path, spec, resume=True)
    assert summary["target_transform"] == "log1p"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["target_transform"] == "log1p"


def test_smart_home_and_stocks_commands_registry_designs_and_origins(tmp_path: Path):
    from next_loop.adapters import get_adapter
    from next_loop.registry import benchmark_datasets, min_horizon_obs

    assert len(benchmark_datasets()) == 8
    smart = get_dataset("dev/smart_home")
    stocks = get_dataset("stocks")
    assert smart.slug == "smart_home"
    assert smart.extra.get("paper_role") == "development_showcase"
    assert smart.pooling_regime == "shared"
    assert smart.default_t1_origins == ("2016-04-01",)
    assert smart.default_t2_origins == ("2016-07-01",)
    assert stocks.slug == "stocks"
    assert stocks.extra.get("paper_role") == "negative_result"
    assert len(stocks.default_t1_origins) == 24
    assert stocks.default_t1_origins[0] == "2015-01-01"
    assert stocks.default_t1_origins[-1] == "2016-12-01"
    assert "2013-01-01" not in stocks.default_t1_origins
    assert "2023-01-01" not in stocks.default_t1_origins
    assert stocks.default_t2_origins == ()
    assert min_horizon_obs(stocks, 365) == 201
    assert min_horizon_obs(smart, 260) == 208

    # Draft designs are parseable and present for explain/approval.
    for spec in (smart, stocks):
        design = REPO_ROOT / spec.design_relpath
        assert design.is_file()
        ctx_model, target_model = parse_design_models(design)
        assert ctx_model is not None and target_model is not None

    extension = (REPO_ROOT / ".pi" / "extensions" / "next-loop" / "index.ts").read_text()
    assert '"dev/smart_home"' in extension
    assert '"stocks"' in extension

    # Missing cache under a clean root must fail loudly, never silently create results.
    for spec in (smart, stocks):
        adapter = get_adapter(tmp_path, spec)
        assert adapter.implemented is True
        with pytest.raises(FileNotFoundError, match="cache"):
            adapter.load_training_targets("2016-04-01")


def test_smart_home_and_stocks_local_caches_when_present():
    from next_loop.adapters import get_adapter

    root = REPO_ROOT
    smart = get_dataset("dev/smart_home")
    smart_adapter = get_adapter(root, smart)
    if (root / "next_loop" / "cache" / "smart_home" / "targets.csv").is_file():
        targets, _ = smart_adapter.load_training_targets("2016-04-01", train_days=91)
        assert len(targets) == 4 and all(len(df) == 91 for df in targets.values())
        ctx = smart_adapter.load_context("Fridge [kW]", "2016-07-01")
        assert pd.Timestamp(ctx["ds"].max()) <= pd.Timestamp("2016-06-30")

    stocks = get_dataset("stocks")
    stock_adapter = get_adapter(root, stocks)
    cache_dir = root / "next_loop" / "cache" / "stocks"
    if (cache_dir / "metadata.json").is_file():
        units = stock_adapter.eligible_units_for_origin("2015-01-01")
        assert len(units) >= 300
        targets, _ = stock_adapter.load_training_targets(
            "2015-01-01", train_days=91, units=["AAPL", "MSFT"]
        )
        assert all(len(df) >= 50 for df in targets.values())
        ctx = stock_adapter.load_context("AAPL", "2015-01-01")
        assert len(ctx) >= 365
        assert pd.Timestamp(ctx["ds"].max()) <= pd.Timestamp("2014-12-31")


def test_paper_update_discovers_nested_development_dataset_and_marks_dev_only(tmp_path: Path):
    from next_loop.paper_appendices import build_completed_appendix
    from next_loop.paper_update import _iter_completed_work_summaries, _story_records

    spec = get_dataset("dev/smart_home")
    meth = tmp_path / "next_loop" / "work" / "dev" / "smart_home" / "methodology"
    meth.mkdir(parents=True)
    summary = {
        "design_hashes": {},
        "target_transform": "none",
        "horizons": ["T1", "T2"],
        "comparison_table": [],
        "paired_contrasts": [],
        "gaps": [],
    }
    (meth / "summary.json").write_text(json.dumps(summary))
    (meth / "manifest.json").write_text(json.dumps({"schema": "manifest"}))

    found = list(_iter_completed_work_summaries(tmp_path))
    assert [(s.dataset_id, sp) for s, sp, _ in found] == [("dev/smart_home", meth / "summary.json")]
    # Extra studies must not enter the main benchmark story records.
    assert _story_records(tmp_path, spec, summary, "summary.json", "0" * 64) == []

    text, claims = build_completed_appendix(
        spec=spec,
        number=9,
        methodology_summary=summary,
        methodology_manifest_sha="0" * 64,
        methodology_summary_rel="summary.json",
        workflow_summary=None,
        workflow_manifest_sha=None,
        workflow_summary_rel=None,
    )
    assert "Development showcase only" in text
    assert "app:dataset-smart-home" in text
    assert claims == []


def test_completed_appendix_breaks_long_path_like_target_fields():
    from next_loop.paper_appendices import build_completed_appendix

    spec = get_dataset("dev/smart_home")
    summary = {
        "design_hashes": {},
        "target_transform": "none",
        "horizons": ["T1", "T2"],
        "comparison_table": [],
        "paired_contrasts": [],
        "gaps": [],
    }
    text, claims = build_completed_appendix(
        spec=spec,
        number=9,
        methodology_summary=summary,
        methodology_manifest_sha="0" * 64,
        methodology_summary_rel="summary.json",
        workflow_summary=None,
        workflow_manifest_sha=None,
        workflow_summary_rel=None,
    )
    assert claims == []
    # Long path-like target prose must expose LaTeX break points so it cannot
    # overflow the page margin (visual-QA regression on the smart-home target).
    marker = (
        r"fixed\_\allowbreak{}case\_\allowbreak{}studies/\allowbreak{}"
        r"smart\_\allowbreak{}home/\allowbreak{}data/\allowbreak{}"
        r"smart\_\allowbreak{}home\_\allowbreak{}daily.csv"
    )
    assert marker in text
    assert "anchored partial-pooling UniformConstant on $[-2,2]$" in text
    assert "sign-flipping uniform constant on [-1,1]$" not in text


def test_methodology_approval_evidence_names_development_only_waiver():
    from next_loop.methodology import _approval_evidence
    from next_loop.registry import get_dataset

    dev = _approval_evidence(get_dataset("dev/smart_home"))
    assert "development-only waiver" in dev and "no approval.json" in dev
    normal = _approval_evidence(get_dataset("A2_opsd"))
    assert normal.endswith("approval.json")
