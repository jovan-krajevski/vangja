"""Tests for the B-02 prior-selection workflow (appendix activity).

Pure logic with fake tables (no sampling) for the selection rule, plus
structural tests for the single-source-of-truth factories, the
pre-registered grids, and the training-window bounds.  The evidence
integrity tests skip when the (gitignored) raw artifacts are absent.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fixed_case_studies.hyperparams import bayesian
from fixed_case_studies.prior_selection import grids, selection
from fixed_case_studies.smart_home import runner as smart_runner
from fixed_case_studies.smart_home.config import PRIMARY_TRAIN_CUTOFF, ROLLING_ORIGINS
from fixed_case_studies.stocks import runner as stock_runner
from fixed_case_studies.stocks.config import (
    CONTEXT_TICKER,
    CONTEXT_WINDOW_DAYS,
    DEV_ORIGINS,
)

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "fixed_case_studies" / "prior_selection"


# ---------------------------------------------------------------------------
# Fake tables
# ---------------------------------------------------------------------------


def _evidence(values):
    return {
        f"p={v}": bayesian.CandidateEvidence(value=v, pointwise=np.zeros(10))
        for v in values
    }


def _evidence_from(table, param="p"):
    values = [float(str(n).split("=")[-1]) for n in table["name"]]
    return {
        f"{param}={v}": bayesian.CandidateEvidence(value=v, pointwise=np.zeros(10))
        for v in values
    }


def _table(ranked, param="p", dse=1.0):
    """``ranked``: [(value, elpd), ...] in ranked order (best first)."""
    best = max(e for _, e in ranked)
    return pd.DataFrame(
        {
            "name": [f"{param}={v}" for v, _ in ranked],
            "elpd": [e for _, e in ranked],
            "se": [1.0] * len(ranked),
            "elpd_diff": [e - best for _, e in ranked],
            "dse": [0.0] + [dse] * (len(ranked) - 1),
            "weight": [1.0 / len(ranked)] * len(ranked),
            "wall_time_s": [1.0] * len(ranked),
            "n_params": [10] * len(ranked),
        }
    )


def _coverage(values, coverage, param="p"):
    return pd.DataFrame(
        {param: values, "coverage": coverage, "verdict": ["target"] * len(values)}
    ).assign(veto=False, veto_reason="")


def _select(tmp_path, *, param="p", current=5.0, screening=None, nuts=None, error=None):
    values = [0.5, 1.0, 2.5, 5.0]
    screening = screening if screening is not None else _table(
        [(1.0, 10.0), (2.5, 9.0), (5.0, 5.0), (0.5, 0.0)], param
    )
    evidence = _evidence_from(screening, param)
    screen_values = sorted(float(str(n).split("=")[-1]) for n in screening["name"])
    return selection.select_parameter(
        study="stocks",
        param=param,
        current=current,
        coverage_table=_coverage(screen_values, [0.4] * len(screen_values), param),
        screening_table=screening,
        evidence=evidence,
        verification_table=nuts,
        verification_error=error,
        report_dir=tmp_path,
        n_origins=24,
    )


# ---------------------------------------------------------------------------
# Top-two + current anchor
# ---------------------------------------------------------------------------


def test_top_two_come_from_the_screening_table_not_the_grid_ends():
    """Regression for the old ``[candidates[0], candidates[-1]]`` defect."""
    values = [0.5, 1.0, 2.5, 5.0]
    table = _table([(1.0, 10.0), (2.5, 9.0), (5.0, 5.0), (0.5, 0.0)])

    chosen = selection.verification_values(
        table, _evidence(values), current=5.0, eligible=values
    )

    # Top two by LOO, not the first and last grid entry.
    assert chosen[:2] == [1.0, 2.5]
    assert chosen[:2] != [values[0], values[-1]]
    # The current value is retained as the anchor for the 1-dse rule.
    assert 5.0 in chosen


def test_current_anchor_not_duplicated_when_already_top_two():
    values = [1.0, 2.5, 5.0]
    table = _table([(5.0, 10.0), (2.5, 9.0), (1.0, 8.0)])
    chosen = selection.verification_values(
        table, _evidence(values), current=5.0, eligible=values
    )
    assert chosen == [5.0, 2.5]


def test_current_anchor_skipped_when_current_was_vetoed():
    values = [1.0, 2.5, 5.0]
    table = _table([(1.0, 10.0), (2.5, 9.0)])
    chosen = selection.verification_values(
        table, _evidence(values), current=5.0, eligible=[1.0, 2.5]
    )
    assert 5.0 not in chosen


# ---------------------------------------------------------------------------
# NUTS preference / ADVI fallback
# ---------------------------------------------------------------------------


def test_nuts_table_is_preferred_when_present(tmp_path):
    screening = _table([(10.0, 100.0), (5.0, 90.0)], param="p")
    # NUTS flips the ranking: the frozen 5.0 is best and within 1 dse.
    nuts = _table([(5.0, 2.0), (10.0, 1.6)], param="p", dse=1.0)
    result = _select(
        tmp_path, screening=screening, nuts=nuts, current=5.0
    )
    assert result.source_table == "nuts_verification"
    assert result.recommended == 5.0
    assert "no evidence to change" in result.justification
    # Provenance: the top two still come from the *screening* table.
    assert result.top_values == [10.0, 5.0]


def test_advi_fallback_is_used_and_disclosed(tmp_path):
    screening = _table([(10.0, 100.0), (5.0, 90.0)], param="p")
    result = _select(
        tmp_path,
        screening=screening,
        nuts=None,
        error="RuntimeError: nutpie diverged",
        current=5.0,
    )
    assert result.source_table == "advi_screening"
    assert result.recommended == 10.0
    assert "fallback" in result.justification
    assert "nutpie diverged" in result.justification
    report = result.report_path.read_text()
    assert "fallback" in report
    assert "ADVI screening table" in report


# ---------------------------------------------------------------------------
# The 1-dse keep-current rule on the verification table
# ---------------------------------------------------------------------------


def test_one_dse_rule_keeps_current_on_verification_table(tmp_path):
    screening = _table([(2.5, 10.0), (5.0, 9.9), (1.0, 1.0)], param="p")
    nuts = _table([(2.5, 10.0), (5.0, 9.4)], param="p", dse=1.0)
    result = _select(tmp_path, screening=screening, nuts=nuts, current=5.0)
    assert result.recommended == 5.0
    assert "within 1.0 dse" in result.justification


def test_one_dse_rule_changes_when_current_is_far_behind(tmp_path):
    screening = _table([(2.5, 10.0), (5.0, 7.0)], param="p")
    nuts = _table([(2.5, 10.0), (5.0, 8.0)], param="p", dse=1.0)
    result = _select(tmp_path, screening=screening, nuts=nuts, current=5.0)
    assert result.recommended == 2.5
    assert result.recommended != 5.0


# ---------------------------------------------------------------------------
# Report + coverage veto
# ---------------------------------------------------------------------------


def test_report_file_is_written_with_the_decision(tmp_path):
    result = _select(tmp_path)
    assert result.report_path.exists()
    text = result.report_path.read_text()
    assert f"**Recommended value:** `{result.recommended}`" in text
    assert "Evidence computed on training windows only" in text


@pytest.mark.parametrize(
    "coverage,vetoed",
    [(0.01, True), (0.049, True), (0.05, False), (0.08, False), (0.5, False), (0.95, False), (0.96, True)],
)
def test_coverage_veto_thresholds(coverage, vetoed):
    assert selection.coverage_veto(coverage)[0] is vetoed


def test_coverage_annotation_marks_wide_but_does_not_veto_stocks_model():
    """The multiplicative stocks prior predictive is ~8 %, above the 5 % veto."""
    table = pd.DataFrame({"slope_sd": [1.0, 5.0], "coverage": [0.08, 0.08], "verdict": ["too wide", "too wide"]})
    annotated = selection.annotate_coverage(table, "slope_sd")
    assert not annotated["veto"].any()
    assert selection.eligible_candidates(annotated, "slope_sd") == [1.0, 5.0]


# ---------------------------------------------------------------------------
# Factories: single source of truth, graph shape, frozen values
# ---------------------------------------------------------------------------


class _Recorder:
    def __init__(self, component, kwargs):
        self.component = component
        self.kwargs = dict(kwargs)

    def __add__(self, other):
        return _Recorder("add", {"left": self, "right": other})

    def __radd__(self, other):
        return _Recorder("add", {"left": other, "right": self})

    def __pow__(self, other):
        return _Recorder("**", {"left": self, "right": other})


def test_temperature_factory_is_flat_trend_plus_yearly_fourier(monkeypatch):
    calls = []

    def fake_flat(**kwargs):
        calls.append(("FlatTrend", kwargs))
        return _Recorder("FlatTrend", kwargs)

    def fake_fourier(**kwargs):
        calls.append(("FourierSeasonality", kwargs))
        return _Recorder("FourierSeasonality", kwargs)

    monkeypatch.setattr(smart_runner, "FlatTrend", fake_flat)
    monkeypatch.setattr(smart_runner, "FourierSeasonality", fake_fourier)
    smart_runner.build_temp_model(intercept_sd=0.2, beta_sd=3.0)

    names = [name for name, _ in calls]
    assert names == ["FlatTrend", "FourierSeasonality"]
    assert "LinearTrend" not in names
    flat = calls[0][1]
    fourier = calls[1][1]
    assert flat["intercept_sd"] == 0.2
    assert flat["intercept_mean"] == 0.5
    assert fourier["period"] == 365.25
    assert fourier["series_order"] == 5
    assert fourier["beta_sd"] == 3.0


def test_stocks_factory_routes_the_two_fourier_priors_separately(monkeypatch):
    calls = []

    def rec(name):
        def build(**kwargs):
            calls.append((name, kwargs))
            return _Recorder(name, kwargs)

        return build

    monkeypatch.setattr(stock_runner, "LinearTrend", rec("LinearTrend"))
    monkeypatch.setattr(stock_runner, "FourierSeasonality", rec("FourierSeasonality"))
    stock_runner.build_source_model(
        slope_sd=1.0, intercept_sd=2.0, delta_sd=0.1, yearly_beta_sd=3.0, weekly_beta_sd=4.0
    )
    trend = [kw for name, kw in calls if name == "LinearTrend"][0]
    assert trend["slope_sd"] == 1.0
    assert trend["intercept_sd"] == 2.0
    assert trend["delta_sd"] == 0.1
    fourier = {kw["period"]: kw["beta_sd"] for name, kw in calls if name == "FourierSeasonality"}
    assert fourier == {365.25: 3.0, 7: 4.0}


def test_grids_anchor_the_frozen_value_with_both_directions():
    for study, factory in (
        ("stocks", stock_runner.build_source_model),
        ("smart_home", smart_runner.build_temp_model),
    ):
        params = inspect.signature(factory).parameters
        grid = grids.GRIDS[study]
        for param, values in grid.items():
            current = params[param].default
            assert current in values, f"{study}:{param} missing frozen {current}"
            assert any(v < current for v in values), f"{study}:{param} has no smaller value"
            assert any(v > current for v in values), f"{study}:{param} has no larger value"
            assert values == sorted(values)
            assert len(values) <= 4


def test_run_module_imports_the_shared_study_constants():
    from fixed_case_studies.prior_selection import run as run_module

    assert run_module.DEV_ORIGINS is DEV_ORIGINS
    assert run_module.CONTEXT_WINDOW_DAYS == CONTEXT_WINDOW_DAYS
    assert run_module.CONTEXT_TICKER == CONTEXT_TICKER
    # No fresh Kaggle download in the selection driver.
    source = Path(run_module.__file__).read_text()
    assert "load_kaggle_temperature" not in source


def test_factory_defaults_match_recommendation():
    rec_path = PRIOR / "RECOMMENDATION.json"
    manifest_path = PRIOR / "MANIFEST.json"
    if not rec_path.exists():
        if manifest_path.exists():
            pytest.fail("MANIFEST.json exists but RECOMMENDATION.json is missing")
        pytest.skip("prior selection not finalized yet (grid-commit stage)")
    rec = json.loads(rec_path.read_text())
    for study, factory in (
        ("stocks", stock_runner.build_source_model),
        ("smart_home", smart_runner.build_temp_model),
    ):
        params = inspect.signature(factory).parameters
        frozen = rec["studies"][study]["params"]
        for param, payload in frozen.items():
            assert params[param].default == payload["recommended"], (
                f"{study}:{param} factory default {params[param].default} drifted "
                f"from RECOMMENDATION.json {payload['recommended']}"
            )


# ---------------------------------------------------------------------------
# Training-window bounds (no test horizon)
# ---------------------------------------------------------------------------


def test_stock_frames_end_strictly_before_each_origin(monkeypatch, tmp_path):
    from fixed_case_studies.prior_selection import run as run_module

    cache = tmp_path / "tickers"
    cache.mkdir()
    (cache / "_GSPC.csv").write_text("ds,Open,High,Low,Close,Volume,ticker,typical_price\n")

    def fake_loader(tickers, split_date, **kwargs):
        split = pd.Timestamp(split_date)
        ds = pd.date_range(split - pd.Timedelta(days=10), split, freq="D")
        train = pd.DataFrame({"ds": ds, "y": 1.0, "series": "^GSPC"})
        return train, train

    monkeypatch.setattr(run_module, "STOCKS_CACHE", cache)
    monkeypatch.setattr(run_module, "load_stock_data", fake_loader)
    frames, meta = run_module.stock_frames(limit=2)
    for origin, frame in frames:
        assert frame["ds"].max() < pd.Timestamp(origin)
    for row in meta:
        assert pd.Timestamp(row["max_ds"]) < pd.Timestamp(row["origin"])
        assert len(row["source_sha256"]) == 64


def test_temperature_frames_come_from_frozen_csvs_not_kaggle(monkeypatch, tmp_path):
    from fixed_case_studies.prior_selection import run as run_module

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for cutoff in grids.SMART_HOME_CUTOFFS:
        tag = cutoff.replace("-", "")
        ds = pd.date_range("2013-01-01", pd.Timestamp(cutoff) - pd.Timedelta(days=1), freq="D")
        pd.DataFrame({"ds": ds, "y": np.zeros(len(ds)), "series": "Boston"}).to_csv(
            data_dir / f"boston_temp_until_{tag}.csv", index=False
        )

    import vangja.datasets as datasets

    def boom(*args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("selection must not download data")

    monkeypatch.setattr(datasets, "load_kaggle_temperature", boom)
    monkeypatch.setattr(run_module, "SMART_HOME_DATA", data_dir)
    frames, meta = run_module.temperature_frames()
    for cutoff, frame in frames:
        assert frame["ds"].max() < pd.Timestamp(cutoff)
        assert meta[0]["source"].endswith("boston_temp_until_20160401.csv")
    assert {row["cutoff"] for row in meta} == set(grids.SMART_HOME_CUTOFFS)
    assert {r["bound"] for r in meta} == {"cutoff"}


def test_frozen_cutoffs_match_the_study_configuration():
    expected = list(
        dict.fromkeys(
            [PRIMARY_TRAIN_CUTOFF] + [r["train_end"] for r in ROLLING_ORIGINS]
        )
    )
    assert grids.SMART_HOME_CUTOFFS == expected


# ---------------------------------------------------------------------------
# Cache identity and evidence integrity
# ---------------------------------------------------------------------------


def test_cache_fingerprint_includes_target_values():
    ds = pd.date_range("2020-01-01", periods=30, freq="D")
    a = pd.DataFrame({"ds": ds, "y": np.arange(30.0), "series": "s"})
    b = a.assign(y=a["y"] + 1.0)
    assert bayesian._data_fingerprint([("x", a)]) == bayesian._data_fingerprint(
        [("x", a)]
    )
    assert bayesian._data_fingerprint([("x", a)]) != bayesian._data_fingerprint(
        [("x", b)]
    )


def test_manifest_hashes_every_listed_artifact():
    manifest_path = PRIOR / "MANIFEST.json"
    if not manifest_path.exists():
        pytest.skip("evidence bundle not finalized yet")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["n_artifacts"] == len(manifest["artifacts"])
    for item in manifest["artifacts"]:
        path = ROOT / item["path"]
        if not path.exists():
            pytest.skip(f"raw artifact {path} is not present (gitignored)")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]


def test_recommendation_cites_the_manifest_hash():
    rec_path = PRIOR / "RECOMMENDATION.json"
    manifest_path = PRIOR / "MANIFEST.json"
    if not rec_path.exists() or not manifest_path.exists():
        pytest.skip("evidence bundle not finalized yet")
    rec = json.loads(rec_path.read_text())
    assert rec["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert rec["grid_commit"]
    assert set(rec["studies"]) == {"stocks", "smart_home"}
