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
# Fit-loop memory release (B-02/E-0005 OOM regression)
# ---------------------------------------------------------------------------


def _record_release(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        bayesian.common, "release_fit_memory", lambda: calls.append("release")
    )
    return calls


def test_run_loo_selection_releases_memory_after_every_fit(monkeypatch, tmp_path):
    """One long sweep fitting a new graph per origin must release each fit."""
    calls = _record_release(monkeypatch)
    fitted = []

    def fake_fit_once(factory, df, param, value, kwargs, seed, progressbar):
        fitted.append((param, value, df["origin"].iloc[0]))
        return object(), 0.5, 10

    monkeypatch.setattr(bayesian, "_fit_once", fake_fit_once)
    monkeypatch.setattr(bayesian, "loo_elpd_i", lambda model: np.zeros(4))

    frames = [
        ("o1", pd.DataFrame({"origin": ["o1"]})),
        ("o2", pd.DataFrame({"origin": ["o2"]})),
    ]
    table, evidence = bayesian.run_loo_selection(
        lambda **kw: None,
        frames,
        "slope_sd",
        [1.0, 5.0],
        fit_kwargs={"method": "advi"},
    )

    assert len(fitted) == 4
    # One release per (candidate, origin), after the model is dropped.
    assert calls == ["release"] * 4
    assert len(table) == 2
    assert evidence["slope_sd=1.0"].fitted


def test_run_loo_selection_releases_memory_after_a_failed_fit(monkeypatch):
    """A failed fit must not leave its partial graph in the next cell."""
    calls = _record_release(monkeypatch)

    def fake_fit_once(factory, df, param, value, kwargs, seed, progressbar):
        if value == 1.0 and df["origin"].iloc[0] == "o2":
            raise RuntimeError("advi exploded")
        return object(), 0.5, 10

    monkeypatch.setattr(bayesian, "_fit_once", fake_fit_once)
    monkeypatch.setattr(bayesian, "loo_elpd_i", lambda model: np.zeros(4))

    frames = [
        ("o1", pd.DataFrame({"origin": ["o1"]})),
        ("o2", pd.DataFrame({"origin": ["o2"]})),
    ]
    table, evidence = bayesian.run_loo_selection(
        lambda **kw: None,
        frames,
        "slope_sd",
        [1.0, 5.0],
        fit_kwargs={"method": "advi"},
    )

    # Both the successful and the failed fits released memory.
    assert calls == ["release"] * 4
    # The candidate with a failed origin is excluded (its evidence says so);
    # the complete candidate still yields a table row.
    assert evidence["slope_sd=1.0"].fitted is False
    assert "advi exploded" in evidence["slope_sd=1.0"].error
    assert list(table["name"]) == ["slope_sd=5.0"]


def test_prior_predictive_sweep_releases_memory_per_candidate(monkeypatch):
    """The coverage sweep holds one fit at a time, then releases it."""
    calls = _record_release(monkeypatch)

    class _Model:
        def fit(self, data, **kwargs):
            return None

        def sample_prior_predictive(self, samples, random_seed):
            return object()

    monkeypatch.setattr(bayesian, "prior_predictive_coverage", lambda ppc, a, b: 0.4)

    table = bayesian.prior_predictive_sweep(
        lambda **kw: _Model(),
        pd.DataFrame({"ds": [pd.Timestamp("2020-01-01")], "y": [1.0]}),
        "slope_sd",
        [1.0, 2.5, 5.0],
    )

    assert calls == ["release"] * 3
    assert list(table["coverage"]) == [0.4, 0.4, 0.4]


# ---------------------------------------------------------------------------
# Resident-memory guard (a release cannot unload the native compile cache)
# ---------------------------------------------------------------------------


def test_memory_guard_raises_at_the_mark():
    import fixed_case_studies.common as common

    assert common.maybe_restart_for_memory(None) is None
    # The helper reads the live RSS; pin it so the assertion is exact.
    original = common.current_rss_mb
    try:
        common.current_rss_mb = lambda: 1600.0
        with pytest.raises(common.MemoryRestartRequired, match="restart mark"):
            common.maybe_restart_for_memory(1500)
        common.current_rss_mb = lambda: 1499.9
        assert common.maybe_restart_for_memory(1500) is None
    finally:
        common.current_rss_mb = original
    assert (common.current_rss_mb() or 0) > 0


def test_memory_restart_limit_env_parsing(monkeypatch):
    from fixed_case_studies.prior_selection import run as run_module

    monkeypatch.delenv("VANGJA_MEMORY_RESTART_MB", raising=False)
    assert run_module.memory_limit_mb() == run_module.MEMORY_RESTART_MB
    monkeypatch.setenv("VANGJA_MEMORY_RESTART_MB", "2000")
    assert run_module.memory_limit_mb() == 2000
    monkeypatch.setenv("VANGJA_MEMORY_RESTART_MB", "0")
    assert run_module.memory_limit_mb() is None
    monkeypatch.setenv("VANGJA_MEMORY_RESTART_MB", "not-a-number")
    assert run_module.memory_limit_mb() == run_module.MEMORY_RESTART_MB


def test_run_loo_selection_restarts_at_the_mark_and_resumes_from_cache(
    monkeypatch, tmp_path
):
    """The cache is written before the mark check, so a re-exec loses no fit."""
    import fixed_case_studies.common as common

    fitted: list[tuple[float, str]] = []

    def fake_fit_once(factory, df, param, value, kwargs, seed, progressbar):
        fitted.append((value, df["origin"].iloc[0]))
        return object(), 0.5, 10

    monkeypatch.setattr(bayesian, "_fit_once", fake_fit_once)
    monkeypatch.setattr(bayesian, "loo_elpd_i", lambda model: np.zeros(4))

    cache = tmp_path / "cache"
    # The cache fingerprint needs the real data columns (ds/y/series).
    frames = [
        (
            label,
            pd.DataFrame(
                {
                    "ds": pd.date_range("2020-01-01", periods=3),
                    "y": [1.0, 2.0, 3.0],
                    "series": "s",
                    "origin": [label] * 3,
                }
            ),
        )
        for label in ("o1", "o2")
    ]
    kwargs = dict(
        frames=frames,
        param="slope_sd",
        candidates=[1.0, 5.0],
        fit_kwargs={"method": "advi"},
        cache_dir=cache,
        cache_tag="t-test",
        memory_limit_mb=1500,
    )

    # First fit writes the cache, then the mark stops the process.
    monkeypatch.setattr(common, "current_rss_mb", lambda: 1600.0)
    with pytest.raises(common.MemoryRestartRequired):
        bayesian.run_loo_selection(lambda **kw: None, **kwargs)
    assert fitted == [(1.0, "o1")]

    # The re-exec recomputes the same command: the cached cell is not refit
    # and the remaining three fits complete the table.
    monkeypatch.setattr(common, "current_rss_mb", lambda: 700.0)
    table, evidence = bayesian.run_loo_selection(lambda **kw: None, **kwargs)
    assert fitted == [(1.0, "o1"), (1.0, "o2"), (5.0, "o1"), (5.0, "o2")]
    assert sorted(table["name"]) == ["slope_sd=1.0", "slope_sd=5.0"]
    assert evidence["slope_sd=1.0"].pointwise.size == 8


def test_memory_mark_is_never_reported_as_a_nuts_failure(monkeypatch):
    """The driver re-execs instead of silently falling back to ADVI."""
    from fixed_case_studies import common
    from fixed_case_studies.prior_selection import run as run_module

    restarted: list[str] = []
    monkeypatch.setattr(run_module, "_restart_process", restarted.append)

    def boom(**kwargs):
        raise common.MemoryRestartRequired("1600 MB >= 1500 MB")

    with pytest.raises(common.MemoryRestartRequired):
        run_module._guarded(boom, study="stocks")
    assert restarted == ["1600 MB >= 1500 MB"]


def test_truncated_cache_entry_is_refitted_not_fatal(monkeypatch, tmp_path):
    """A writer killed mid-save (E-0005 OOM) must not crash the resume."""
    fitted: list[str] = []

    def fake_fit_once(factory, df, param, value, kwargs, seed, progressbar):
        fitted.append(df["origin"].iloc[0])
        return object(), 0.5, 10

    monkeypatch.setattr(bayesian, "_fit_once", fake_fit_once)
    monkeypatch.setattr(bayesian, "loo_elpd_i", lambda model: np.zeros(4))

    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=3),
            "y": [1.0, 2.0, 3.0],
            "series": "s",
            "origin": ["o1"] * 3,
        }
    )
    cache = tmp_path / "cache"
    kwargs = dict(
        frames=[("o1", frame)],
        param="slope_sd",
        candidates=[5.0],
        fit_kwargs={"method": "advi"},
        cache_dir=cache,
        cache_tag="t-broken",
    )
    bayesian.run_loo_selection(lambda **kw: None, **kwargs)
    metas = list(cache.glob("meta_*.json"))
    assert len(metas) == 1
    assert fitted == ["o1"]

    # Simulate a kill between the npz and the sidecar write.
    metas[0].write_text('{"wall_time": 0.5')
    fitted.clear()
    table, _ = bayesian.run_loo_selection(lambda **kw: None, **kwargs)

    assert fitted == ["o1"], "the truncated cell must be refitted, not trusted"
    assert table["elpd"].notna().all()
    # The refit replaced the broken entry with a complete one.
    assert json.loads(metas[0].read_text())["fitted"] is True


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


def test_recommendation_discloses_the_rule_reading_and_origin_counts():
    """The bundle discloses the documented-vs-implemented rule mismatch.

    ``bayesian.recommend`` compares ``elpd_diff`` with 1.0 in raw elpd units,
    while the frozen rule text says 1 dse.  This test pins the disclosure
    that makes the mismatch auditable and fails if ``finalize.py`` stops
    emitting it.  It does not bless the mismatch: every parameter whose
    retention depends on the unit difference must be listed in
    ``reading_flips``.
    """
    rec_path = PRIOR / "RECOMMENDATION.json"
    if not rec_path.exists():
        pytest.skip("evidence bundle not finalized yet")
    rec = json.loads(rec_path.read_text())
    assert rec["rule"]["documented_units"] == "dse"
    assert "elpd" in rec["rule"]["implemented_units"]
    assert rec["rule"]["decision_changed_in_this_pr"] is False

    flips = set()
    n = 0
    for study, payload in rec["studies"].items():
        for param, p in payload["params"].items():
            n += 1
            rr = p["rule_reading"]
            assert rr["table"].endswith(f"{study}_{param}.csv")
            assert p["screening_origins"] == p["n_origins"]
            expected_origins = 1 if p["source_table"] == "nuts_verification" else 0
            assert p["verification_origins"] == expected_origins
            if rr["best"] is None:
                continue
            # The documented dse reading keeps the current value only when it
            # is within 1 dse of the best; otherwise it takes the best (or the
            # smallest value within 1 dse).
            flips_here = (
                float(p["recommended"]) == float(p["current"])
                and float(rr["best"]) != float(p["current"])
                and rr["current_z"] > 1.0
            )
            assert rr["flips_under_documented_rule"] is flips_here
            if flips_here:
                flips.add(f"{study}:{param}")
    assert n == 7
    assert set(rec["reading_flips"]) == flips
