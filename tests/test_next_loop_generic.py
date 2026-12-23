from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

from next_loop.adapters import get_adapter
from next_loop.paper_appendices import (
    DATASET_APPENDIX_ORDER,
    all_appendix_filenames,
    build_all_appendices,
    build_pending_appendix,
)
from next_loop.paper_story import build_story_payload
from next_loop.registry import all_datasets, get_dataset, horizon_steps, min_context_obs, min_train_obs
from next_loop.run_experiment import _obs_for_horizon


def _write_shared_melbourne_cache(root: Path) -> None:
    cache = root / "next_loop" / "cache" / "melbourne_pedestrian"
    cache.mkdir(parents=True)
    dates = pd.date_range("2016-01-01", "2019-12-31", freq="D")
    rows = []
    for code in ("S1", "S2", "S3"):
        for i, d in enumerate(dates):
            rows.append(
                {
                    "series": code,
                    "ds": d.strftime("%Y-%m-%d"),
                    "y": 100.0 + (10 + i % 5) * np.sin(2 * np.pi * d.dayofyear / 365.25) + (1 if code == "S1" else 0),
                }
            )
    pd.DataFrame(rows).to_csv(cache / "targets.csv", index=False)
    pd.DataFrame(
        {
            "ds": dates.strftime("%Y-%m-%d"),
            "y": 20.0 + 10.0 * np.sin(2 * np.pi * dates.dayofyear / 365.25),
        }
    ).to_csv(cache / "context.csv", index=False)


def _write_local_mortality_cache(root: Path) -> None:
    cache = root / "next_loop" / "cache" / "eurostat_mortality"
    cache.mkdir(parents=True)
    dates = pd.date_range("2016-01-03", "2019-12-29", freq="W")
    rows = []
    ctx_rows = []
    for idx, code in enumerate(("R1", "R2", "R3")):
        for d in dates:
            y = 50.0 + 5.0 * np.sin(2 * np.pi * d.dayofyear / 365.25) + idx
            rows.append({"series": code, "ds": d.strftime("%Y-%m-%d"), "y": y})
            ctx_rows.append({"unit": code, "ds": d.strftime("%Y-%m-%d"), "y": y + 1.0})
    pd.DataFrame(rows).to_csv(cache / "targets.csv", index=False)
    pd.DataFrame(ctx_rows).to_csv(cache / "contexts.csv", index=False)


def test_all_seven_non_opsd_adapters_are_wired_and_cache_guarded(tmp_path: Path):
    for spec in all_datasets():
        adapter = get_adapter(tmp_path, spec)
        assert getattr(adapter, "implemented", False) is True
        if spec.slug != "opsd_load":
            with pytest.raises(FileNotFoundError, match="cache"):
                adapter.load_training_targets("2018-10-01")
    assert min_train_obs(get_dataset("A4_mortality")) == 10
    assert min_context_obs(get_dataset("A4_mortality")) == 104
    assert horizon_steps(get_dataset("A4_mortality").horizons["T1"]) == 13
    assert horizon_steps(get_dataset("A4_mortality").horizons["T2"]) == 52


def test_generic_shared_context_adapter_and_weekly_frequency(tmp_path: Path):
    _write_shared_melbourne_cache(tmp_path)
    spec = get_dataset("A7_pedestrian")
    adapter = get_adapter(tmp_path, spec)
    assert adapter.shared_context is True
    targets, sources = adapter.load_training_targets("2018-10-01", train_days=91)
    assert sorted(targets) == ["S1", "S2", "S3"]
    assert len(targets["S1"]) == 91
    assert pd.Timestamp(targets["S1"]["ds"].max()) <= pd.Timestamp("2018-09-30")
    full, _ = adapter.load_full_daily_targets()
    assert len(full["S1"]) == len(pd.date_range("2016-01-01", "2019-12-31", freq="D"))
    ctx = adapter.load_context("S1", "2018-10-01")
    assert len(ctx) >= 365
    eligible, excluded = adapter.unit_eligibility(targets)
    assert eligible == ["S1", "S2", "S3"] and excluded == {}
    for arm in ("context_X", "context_N", "context_S", "context_P", "context_A"):
        frame = adapter.context_arm_frame(
            arm, "S1", pd.Timestamp("2018-10-01"), ctx, full, sorted(full)
        )
        assert not frame.empty and {"ds", "y"}.issubset(frame.columns)
    # Weekly local dataset: 91 calendar days = 13 weekly observations; 13-week horizon = 13 weekly dates.
    _write_local_mortality_cache(tmp_path)
    mspec = get_dataset("A4_mortality")
    mad = get_adapter(tmp_path, mspec)
    assert mad.shared_context is False
    mtargets, _ = mad.load_training_targets("2018-10-01", train_days=91)
    assert len(mtargets["R1"]) == 13
    full_weekly, _ = mad.load_full_daily_targets()
    obs = _obs_for_horizon(full_weekly["R1"], pd.Timestamp("2018-10-01"), 13, "W")
    assert len(obs) == 13
    future_dates = pd.date_range("2018-10-01", periods=13, freq="W")
    assert future_dates[-1] == pd.Timestamp(obs["ds"].max())


def test_build_all_ten_appendices_including_placeholders_and_split_legacy(tmp_path: Path):
    texts = build_all_appendices(write_dir=tmp_path)
    assert list(texts) == DATASET_APPENDIX_ORDER
    assert len(all_appendix_filenames()) == 10
    for name in all_appendix_filenames():
        assert (tmp_path / name).is_file()
    # Pending placeholders share the same structural headings and contain no evaluated values.
    mel = texts["melbourne_pedestrian"]
    for heading in (
        "Dataset and experimental setup",
        "Data scaling and justification",
        "Model rationale and transfer regularisation",
        "Bayesian workflow and prior selection",
        "Results and model comparison",
        "Paired contrasts, negative transfer and descriptors",
        "Supplemental audit analyses",
        "Failures, availability, gaps and limitations",
        "Provenance and reproducibility",
    ):
        assert heading in mel
    assert "Placeholder" in mel
    assert "\\label{app:dataset-melbourne-pedestrian}" in mel
    assert "\\label{app:dataset-smart-home}" in texts["smart_home"]
    assert "\\label{app:dataset-stocks}" in texts["stocks"]
    assert "S\\&P" in texts["stocks"] or "S&amp;P" in texts["stocks"] or "S\\&P" in texts["stocks"]
    assert "\\section{Dataset appendix 9" in texts["smart_home"]
    assert "\\section{Dataset appendix 10" in texts["stocks"]


def test_story_payload_dynamically_fills_completed_datasets(tmp_path: Path):
    opsd = get_dataset("A2_opsd")
    mel = get_dataset("A7_pedestrian")
    s_opsd = {
        "horizons": ["T1", "T2"],
        "comparison_table": [
            {"horizon": "T1", "model": "vangja_transfer", "median_rel_mae": 0.5002, "n_units": 147},
            {"horizon": "T1", "model": "vangja_notransfer", "median_rel_mae": 0.6903, "n_units": 147},
            {"horizon": "T1", "model": "vangja_target_only", "median_rel_mae": 0.6903, "n_units": 147},
            {"horizon": "T1", "model": "hw_da", "median_rel_mae": 0.5255, "n_units": 147},
        ],
    }
    s_mel = {
        "horizons": ["T1"],
        "comparison_table": [
            {"horizon": "T1", "model": "vangja_transfer", "median_rel_mae": 0.8000, "n_units": 10},
            {"horizon": "T1", "model": "vangja_notransfer", "median_rel_mae": 0.9000, "n_units": 10},
            {"horizon": "T1", "model": "vangja_target_only", "median_rel_mae": 0.9500, "n_units": 10},
            {"horizon": "T1", "model": "arima_111", "median_rel_mae": 0.8500, "n_units": 10},
        ],
    }
    payload, claims = build_story_payload(
        [
            {"spec": opsd, "summary": s_opsd, "summary_rel": "a.json", "manifest_sha": "a" * 64},
            {"spec": mel, "summary": s_mel, "summary_rel": "b.json", "manifest_sha": "b" * 64},
        ]
    )
    assert "0.8000" in payload["results_block"]
    assert "1 Melbourne" not in payload["results_block"]
    assert "Evaluated in this version" in payload["methodology_block"]
    assert "Dataset 2: Melbourne pedestrian counts.} Evaluated" in payload["methodology_block"]
    assert "0.8000" in payload["abstract"]
    assert "0.8000" in payload["conclusion_block"]
    assert any(c["id"].startswith("NS-A7_pedestrian-") for c in claims)


def test_visual_qa_one_png_per_subagent(tmp_path: Path, monkeypatch):
    from next_loop import visual_qa

    pdf = tmp_path / "fake.pdf"
    pdf.write_text("pdf")
    out = tmp_path / "visual_qa"
    calls = []

    def fake_find(pdf_path):
        return [1, 2]

    def fake_render(pdf_path, page, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / f"table_page_{page:03d}-1.png"
        png.write_bytes(b"png")
        return png

    def fake_runner(root, png, prompt):
        calls.append((root, png, prompt))
        return 0, "PASS: readable", ""

    monkeypatch.setattr(visual_qa, "find_table_pages", fake_find)
    monkeypatch.setattr(visual_qa, "render_page_png", fake_render)
    summary = visual_qa.run_visual_table_qa(
        tmp_path, get_dataset("A2_opsd"), pdf, out, run_subagent=fake_runner
    )
    assert summary["passed"] is True
    assert summary["n_table_pages"] == 2
    assert summary["one_png_per_subagent"] is True
    assert len(calls) == 2
    assert len({c[1] for c in calls}) == 2  # one distinct PNG per subagent call
    assert all("ONE rendered PDF page PNG" in c[2] for c in calls)
    assert visual_qa.parse_verdict("FAIL: clipped") == "FAIL"
    assert visual_qa.parse_verdict("PASS: okay") == "PASS"


def test_melbourne_build_normalized_cache_canonical_raw_defaults(tmp_path: Path):
    import zipfile
    from vangja.datasets.melbourne_pedestrian import build_normalized_cache

    raw = tmp_path / "raw"
    raw.mkdir()
    zip_path = raw / "pedestrian.zip"
    vals = ",".join(str(float(i % 5 + 1)) for i in range(48))
    line = f"T1:2009-05-01 00-00-00:{vals}\n"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("pedestrian_counts_dataset.tsf", line)
    nasa = raw / "T2M.json"
    nasa.write_text(json.dumps({
        "properties": {"parameter": {"T2M": {"20090501": 10.0, "20090502": 12.0}}}
    }))
    cache = tmp_path / "cache"
    prov = build_normalized_cache(zip_path, nasa, cache, context_variable="T2M", target_transform="none")
    meta = json.loads((cache / "metadata.json").read_text())
    assert meta["context_transform"] == {"name": "none"}
    assert meta["target_transform"] == "none"
    assert prov["context_variable"] == "T2M"
    assert prov["context_transform"] == {"name": "none"}
    ctx = pd.read_csv(cache / "context.csv")
    assert ctx["y"].tolist() == [10.0, 12.0]


def test_melbourne_gaussian_comfort_context_transform(tmp_path: Path):
    from vangja.datasets.melbourne_pedestrian import comfort_index

    vals = comfort_index(np.array([10.0, 15.0, 20.0, 25.0, 30.0]))
    np.testing.assert_allclose(vals, np.exp(-0.5 * ((np.array([10.0, 15.0, 20.0, 25.0, 30.0]) - 20.0) / 5.0) ** 2))
    assert vals[2] == 1.0 and vals[0] == vals[4] and vals[1] == vals[3]

    cache = tmp_path / "next_loop" / "cache" / "melbourne_pedestrian"
    cache.mkdir(parents=True)
    dates = pd.date_range("2015-01-01", periods=5, freq="D")
    pd.DataFrame({"ds": dates.strftime("%Y-%m-%d"), "y": [10.0, 15.0, 20.0, 25.0, 30.0]}).to_csv(cache / "context.csv", index=False)
    (cache / "metadata.json").write_text(json.dumps({
        "shared_context": True,
        "context_transform": {"name": "comfort_gaussian", "center_c": 20.0, "width_c": 5.0},
    }))
    ad = get_adapter(tmp_path, get_dataset("A7_pedestrian"))
    ctx = ad.load_context("S1", "2015-01-06")
    assert len(ctx) == 5
    np.testing.assert_allclose(ctx["y"].to_numpy(), vals)
    snap = ad.provenance_snapshot()
    assert snap["context_transform"]["name"] == "comfort_gaussian"
    assert "next_loop/cache/melbourne_pedestrian/metadata.json" in snap["files"]


def test_target_transform_log1p_roundtrip_and_forecast_inverse():
    from next_loop.target_transform import (
        inverse_fit_frame,
        inverse_forecast_frame,
        inverse_target_series,
        transform_target_frame,
        transform_target_series,
        update_forecast_summary_after_inverse,
    )

    raw = np.array([0.0, 1.0, 10.0, 250.0])
    transformed = transform_target_series(raw, "log1p")
    np.testing.assert_allclose(transformed, np.log1p(raw))
    np.testing.assert_allclose(inverse_target_series(transformed, "log1p"), raw)
    assert np.all(inverse_target_series(np.array([-5.0, -0.1, 0.0]), "log1p") >= 0)

    frame = pd.DataFrame({"ds": pd.date_range("2018-01-01", periods=3, freq="D"), "y": [0.0, 10.0, 100.0]})
    tf = transform_target_frame(frame, "log1p")
    np.testing.assert_allclose(tf["y"].to_numpy(), np.log1p(frame["y"].to_numpy()))
    fit = pd.DataFrame({
        "series": ["A"] * 3,
        "ds": frame["ds"],
        "y_actual": np.log1p([0.0, 10.0, 100.0]),
        "y_fit": np.log1p([1.0, 12.0, 95.0]),
        "residual": np.log1p([1.0, 12.0, 95.0]) - np.log1p([0.0, 10.0, 100.0]),
    })
    inv = inverse_fit_frame(fit, "log1p")
    np.testing.assert_allclose(inv["y_actual"].to_numpy(), [0.0, 10.0, 100.0])
    np.testing.assert_allclose(inv["y_fit"].to_numpy(), [1.0, 12.0, 95.0])
    np.testing.assert_allclose(inv["residual"].to_numpy(), inv["y_fit"].to_numpy() - inv["y_actual"].to_numpy())

    fc = pd.DataFrame({
        "ds": pd.date_range("2018-01-01", periods=8, freq="D"),
        "t": np.linspace(0, 1, 8),
        "yhat_total": np.log1p(np.arange(1, 9, dtype=float)),
        "yhat_total_7d_mean": np.log1p(np.arange(1, 9, dtype=float)),
        "annual_component": np.linspace(-0.2, 0.2, 8),
    })
    inv_fc = inverse_forecast_frame(fc, "log1p")
    np.testing.assert_allclose(inv_fc["yhat_total"].to_numpy(), np.arange(1, 9, dtype=float))
    assert np.all(inv_fc["yhat_total_7d_mean"].to_numpy() >= 0)
    summ = update_forecast_summary_after_inverse({"predicted_total_min": 0, "predicted_total_max": 0}, inv_fc, "log1p")
    assert summ["target_transform"] == "log1p"
    assert np.isclose(summ["predicted_total_min"], 1.0) and np.isclose(summ["predicted_total_max"], 8.0)


def test_cached_adapter_reports_target_transform(tmp_path: Path):
    cache = tmp_path / "next_loop" / "cache" / "melbourne_pedestrian"
    cache.mkdir(parents=True)
    (cache / "metadata.json").write_text(json.dumps({"shared_context": True, "target_transform": "log1p"}))
    pd.DataFrame({"series": ["S1"], "ds": ["2017-01-01"], "y": [10.0]}).to_csv(cache / "targets.csv", index=False)
    pd.DataFrame({"ds": ["2017-01-01"], "y": [20.0]}).to_csv(cache / "context.csv", index=False)
    ad = get_adapter(tmp_path, get_dataset("A7_pedestrian"))
    assert ad.target_transform == "log1p"
    assert ad.provenance_snapshot()["target_transform"] == "log1p"


def test_run_experiment_model_forecast_inverts_log1p(monkeypatch):
    from next_loop import run_experiment as R

    class FakeModel:
        groups_ = {0: "X"}
        t_scale_params = {"ds_min": pd.Timestamp("2017-01-01"), "ds_max": pd.Timestamp("2017-12-31")}

    monkeypatch.setattr(R, "predict_scaled", lambda model, future: np.array([[np.log1p(10.0)] * len(future)]))
    monkeypatch.setattr(R, "unscale_values", lambda model, group_code, vals: np.asarray(vals, dtype=float))
    forecast, group_code = R._model_forecast_raw(
        FakeModel(), origin=pd.Timestamp("2018-01-01"), horizon=3, freq="D", series_name="X", target_transform="log1p"
    )
    assert group_code == 0
    np.testing.assert_allclose(forecast.to_numpy(), 10.0)


def test_audit_evaluate_model_inverts_log1p_before_metrics(monkeypatch):
    from next_loop import audit as A

    class FakeModel:
        groups_ = {0: "X"}

    full_target = pd.DataFrame({"ds": pd.date_range("2018-01-01", periods=3, freq="D"), "y": [9.0, 10.0, 11.0]})
    train_frame = pd.DataFrame({"ds": pd.date_range("2017-12-29", periods=3, freq="D"), "y": [8.0, 9.0, 10.0]})
    monkeypatch.setattr(A, "_future_frame_for_model", lambda model, origin, steps, freq: pd.DataFrame({"ds": pd.date_range(origin, periods=steps, freq=freq)}))
    monkeypatch.setattr(A, "_group_code_for_series", lambda model, code: 0)
    monkeypatch.setattr(A, "predict_scaled", lambda model, future: np.array([[np.log1p(10.0)] * len(future)]))
    monkeypatch.setattr(A, "unscale_values", lambda model, group_code, vals: np.asarray(vals, dtype=float))
    rows, failures = [], []
    A._evaluate_model(
        FakeModel(), full_target, pd.Timestamp("2018-01-01"), [("T1", 3)], "X", "arm", train_frame,
        "D", rows, failures, target_transform="log1p",
    )
    assert not failures and len(rows) == 1
    # raw-scale forecast is 10, raw actual 9,10,11 => MAE 0.666..., not log-scale MAE
    assert np.isclose(rows[0]["mae"], 2.0 / 3.0)


def test_paper_completed_transform_statement_is_log1p_aware():
    from next_loop.paper_appendices import _completed_transform_statement
    from next_loop.registry import get_dataset

    spec = get_dataset("A7_pedestrian")
    text = _completed_transform_statement(spec, {"target_transform": "log1p"})
    assert "Target transform: log1p" in text and "raw target counts" in text
    assert "Target transform: none" in _completed_transform_statement(spec, {})
