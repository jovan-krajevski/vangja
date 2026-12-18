"""Tests for the B-02 prior-selection workflow (appendix activity).

Pure logic with fake tables (no sampling) for the selection rule, plus
structural tests for the single-source-of-truth factories, the
pre-registered grids, and the training-window bounds.  The evidence
integrity tests always run: the committed bundle (MANIFEST.json +
SHA256SUMS + RECOMMENDATION.json + REPORT.md) must verify in a fresh
clone, and every raw artifact that *is* present must hash to its manifest
entry (the raw tables are gitignored, so their absence is declared by the
manifest rather than skipped over silently).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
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


def _table_dse(rows, param="p"):
    """``rows``: [(value, elpd, dse), ...] in ranked order (best first).

    Unlike :func:`_table`, every row carries its own *standard error of the
    elpd difference*, so a test can make the elpd gap and the dse disagree.
    The best row has ``dse == 0`` by construction (``scoring.loo_table``),
    which is exactly the case the threshold must not divide by.
    """
    best = max(e for _, e, _ in rows)
    return pd.DataFrame(
        {
            "name": [f"{param}={v}" for v, _, _ in rows],
            "elpd": [e for _, e, _ in rows],
            "se": [1.0] * len(rows),
            "elpd_diff": [e - best for _, e, _ in rows],
            "dse": [d for _, _, d in rows],
            "weight": [1.0 / len(rows)] * len(rows),
            "wall_time_s": [1.0] * len(rows),
            "n_params": [10] * len(rows),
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
    # The justification must state the distance in dse, not only the verdict.
    assert "inside the 1.0 dse threshold" in result.justification
    assert "z=" in result.justification


def test_one_dse_rule_changes_when_current_is_far_behind(tmp_path):
    screening = _table([(2.5, 10.0), (5.0, 7.0)], param="p")
    nuts = _table([(2.5, 10.0), (5.0, 8.0)], param="p", dse=1.0)
    result = _select(tmp_path, screening=screening, nuts=nuts, current=5.0)
    assert result.recommended == 2.5
    assert result.recommended != 5.0


def test_one_dse_rule_is_measured_in_standard_errors_not_elpd_units():
    """RV-009 F2: the threshold must divide by ``dse``, not compare raw elpd.

    ``HYPERPARAMETER_SELECTION.md`` §2.2 and ``prior_selection/README.md``
    step 5 define the rule as *1 dse*, i.e. one standard error of the elpd
    difference.  Fixtures whose ``dse`` is 1.0 cannot tell that reading
    apart from a raw 1.0-elpd threshold, so these two cases make the gap and
    the dse disagree in both directions.
    """
    # 0.8 elpd gap with dse 0.5 -> 1.6 dse: beyond the threshold, so the
    # frozen value is NOT kept even though the raw gap is below 1.0 elpd.
    decision, why = bayesian.recommend(
        _table_dse([(2.5, 10.0, 0.0), (5.0, 9.2, 0.5)]), "p", 5.0
    )
    assert decision == 2.5, why
    assert "1.6" in why, why

    # 2.0 elpd gap with dse 4.0 -> 0.5 dse: inside the threshold, so the
    # frozen value is kept even though the raw gap is 2.0 elpd.
    decision, why = bayesian.recommend(
        _table_dse([(2.5, 10.0, 0.0), (5.0, 8.0, 4.0)]), "p", 5.0
    )
    assert decision == 5.0, why
    assert "0.5" in why, why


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
    """The grids were pre-registered around the values T-008 used.

    The anchor is the *T-008 frozen value* (recorded in
    ``RECOMMENDATION.json`` from the T-008 commit via git), not the current
    factory default: after the dse-rule correction the recommended value can
    legitimately become the smallest candidate, and the grid must not be
    re-touched after results were viewed.
    """
    rec = json.loads((PRIOR / "RECOMMENDATION.json").read_text())
    for study in ("stocks", "smart_home"):
        grid = grids.GRIDS[study]
        t008 = rec["t008_development_values"][study]
        for param, values in grid.items():
            current = t008[param]
            assert current in values, f"{study}:{param} missing anchored {current}"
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
    assert rec_path.exists(), "the evidence bundle must be committed with the freeze"
    assert manifest_path.exists(), "MANIFEST.json must be committed with the freeze"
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
    # Selection may only read cutoffs strictly before the primary test start;
    # the study's 2016-07-01 rolling-origin cutoff overlaps the 260-day test
    # horizon and is deliberately excluded from selection (audit M-002/E-001).
    assert {row["cutoff"] for row in meta} == set(grids.SMART_HOME_SELECTION_CUTOFFS)
    assert all(
        pd.Timestamp(row["cutoff"]) <= pd.Timestamp(PRIMARY_TRAIN_CUTOFF)
        for row in meta
    )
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
    """Hash every artifact the manifest lists, and account for the ones absent.

    The raw tables are gitignored (known B-11 provenance gap).  This test
    must never pass silently: in a fresh clone it asserts that the manifest
    *declares* the raw directory gitignored, and in the worktree it hashes
    every listed artifact and refuses a partial raw run.
    """
    manifest_path = PRIOR / "MANIFEST.json"
    assert manifest_path.exists(), "MANIFEST.json must be committed"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["n_artifacts"] == len(manifest["artifacts"])
    raw_dir = PRIOR / "results_prior_selection"
    present = 0
    for item in manifest["artifacts"]:
        path = ROOT / item["path"]
        if not path.exists():
            continue
        present += 1
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], item[
            "path"
        ]
    if not raw_dir.exists():
        assert present == 0, "raw artifacts present without a raw directory"
        assert "gitignored" in " ".join(manifest.get("notes", [])), (
            "a fresh clone has no raw tables; the manifest must declare that "
            "they are gitignored instead of leaving their absence unexplained"
        )
    else:
        assert present == len(manifest["artifacts"]), (
            f"only {present}/{len(manifest['artifacts'])} manifest artifacts are "
            "present; the raw run is incomplete and the bundle is stale"
        )


def test_recommendation_cites_the_manifest_hash():
    rec_path = PRIOR / "RECOMMENDATION.json"
    manifest_path = PRIOR / "MANIFEST.json"
    assert rec_path.exists() and manifest_path.exists(), "the bundle must be committed"
    rec = json.loads(rec_path.read_text())
    assert rec["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert rec["grid_commit"]
    assert set(rec["studies"]) == {"stocks", "smart_home"}


def test_recommendation_records_the_corrected_rule_and_supersession():
    """The frozen bundle states the dse rule and the T-008 supersession.

    RV-009 F1 / ledger finding F-003: the first pass compared raw elpd and
    kept two frozen values that the dse rule rejects.  This test pins the
    corrected state so the bundle cannot regress to the unit mismatch, and
    keeps the provenance the methodologist asked for (screening vs
    verification origins, the pre-fix readings, the changed decisions).
    """
    rec = json.loads((PRIOR / "RECOMMENDATION.json").read_text())
    rule = rec["rule"]
    assert rule["documented_units"] == "dse"
    assert rule["implemented_units"].startswith("dse")
    assert rule["decision_changed_in_this_pr"] is True
    history = rec["rule_history"]
    assert history["pre_fix_bundle_commit"] == "54b070e"
    assert history["changed_after_fix"] == [
        "smart_home:beta_sd",
        "stocks:intercept_sd",
    ]
    assert rec["reading_flips"] == []
    assert rec["supersedes_t008"] is True
    n = 0
    for study, payload in rec["studies"].items():
        for param, p in payload["params"].items():
            n += 1
            assert p["screening_origins"] == p["n_origins"]
            expected_origins = 1 if p["source_table"] == "nuts_verification" else 0
            assert p["verification_origins"] == expected_origins
            reading = p["rule_reading"]
            assert reading["table"].endswith(f"{study}_{param}.csv")
            assert not reading["flips_under_documented_rule"]
    assert n == 7


DASHBOARD_STOCKS_ROW = re.compile(
    r"\| (development|confirmation) \| `([^`]+)` \| (\d+\.\d{3}) "
    r"\| (\d+) \| (\d+)% \| (\d+) \|"
)
STOCKS_HEADER = "| stage | model | median Rel. MAE | units | share < 1 | failed cells |"
STOCKS_DIVIDER = "|---|---|---:|---:|---:|---:|"


def dashboard_stocks_rows(text: str) -> list[tuple[str, ...]]:
    """Parse the generated stocks table of ``PROGRESS.md`` into formatted cells.

    Every markdown line in the section must be the generated header, the
    divider or a canonical row: a row that does not match the generator's
    format (a 4-decimal median, an extra column) is a hand edit too, so it is
    rejected here rather than silently skipped by the parser.
    """
    lines = text.splitlines()
    if "## Stocks" not in lines:
        raise AssertionError("PROGRESS.md has no '## Stocks' section")
    section: list[str] = []
    for line in lines[lines.index("## Stocks") + 1 :]:
        if line.startswith("## "):
            break
        if line.strip():
            section.append(line)
    # GFM table rows may omit the outer pipes, so any non-blank line in the
    # section is potentially a rendered row: all of them must be the generated
    # header, the divider or a canonical row (critic pass-3 S1').
    assert section[:2] == [STOCKS_HEADER, STOCKS_DIVIDER], (
        "the stocks table header/divider is not the generated one"
    )
    rows: list[tuple[str, ...]] = []
    for line in section[2:]:
        match = DASHBOARD_STOCKS_ROW.fullmatch(line)
        assert match, f"unrecognised stocks table line: {line!r}"
        rows.append(match.groups())
    return rows


def committed_stocks_rows() -> list[tuple[str, ...]]:
    """Render the stocks rows from the committed confirmation aggregate.

    ``leaderboard.py`` writes one row per ``(stage, config)`` in sorted order
    with these exact formats, so the committed dashboard can be reproduced
    from the committed aggregate alone — no run directory is needed.
    """
    aggregate = pd.read_csv(
        ROOT / "fixed_case_studies" / "confirmation" / "aggregate_by_config.csv"
    ).sort_values(["stage", "config"])
    return [
        (
            row.stage,
            row.config,
            f"{row.median:.3f}",
            str(int(row.n_units)),
            f"{row.prop_below_1:.0%}".rstrip("%"),
            str(int(row.n_failures)),
        )
        for row in aggregate.itertuples()
    ]


def test_supersession_records_the_development_reruns():
    """The supersession is evidenced, not just asserted (AC5).

    AC5 requires either equality with the T-008 values or a completed
    development re-run with a new ``--run-id``, a regenerated ``PROGRESS.md``
    and the new run manifests cited.  Two priors changed under the dse rule,
    so the bundle must carry both run manifests by path + SHA-256, the
    executed stages, the finished progress and the regenerated leaderboard.
    No confirmation stage may appear.  In a fresh clone only the recorded
    fields exist, so the hashes are checked when the files are present.

    The recorded ``PROGRESS.md`` SHA-256 is a T-009-era historical fact, not a
    freeze on the dashboard: T-012 (B-04b) regenerated ``PROGRESS.md`` from the
    same ``leaderboard.py`` after the authorized confirmation run, which is
    exactly what the script is for.  The record is therefore checked against
    the file's git history (some commit reachable from HEAD must carry that
    blob) plus the generated-file marker.  The *current* content is bound to
    committed artifacts instead of to that stale hash: every stocks row must
    equal the row ``leaderboard.py`` renders from the committed
    ``fixed_case_studies/confirmation/aggregate_by_config.csv``, and the
    confirmation medians must equal ``summary_by_config.csv`` (RV-022-F1 — a
    marker alone would let a hand-edited or fabricated row through).
    """
    rec = json.loads((PRIOR / "RECOMMENDATION.json").read_text())
    assert rec["supersedes_t008"] is True
    supersession = rec["supersession"]
    assert supersession["equality_with_t008"] is False
    assert supersession["confirmation_stage_run"] is False
    assert supersession["changed_params"] == rec["changed_params"]
    runs = {run["study"]: run for run in supersession["runs"]}
    assert set(runs) == {"stocks", "smart_home"}
    for study, run in runs.items():
        assert run["run_id"].startswith("t009-supersede-")
        assert run["path"].endswith(f"{run['run_id']}/manifest.json")
        assert len(run["sha256"]) == 64
        assert run["commit"] and run["ok"] is True and run["status"] == "finished"
        assert run["confirmation_stage"] is False
        stages = {s["stage"]: s for s in run["stages"]}
        expected_stage = "development" if study == "stocks" else "main"
        assert stages[expected_stage]["status"] == "finished"
        assert stages[expected_stage]["exit"] == 0
        # No confirmation stage in the pipeline run, by name or by flag.
        assert "confirmation" not in stages
        assert all("confirm" not in name for name in stages)
        run_progress = run["progress"][expected_stage]
        assert run_progress["status"] == "finished"
        assert run_progress["completed"] == run_progress["total"]
        assert run_progress["total"] == (192 if study == "stocks" else 33)
        manifest = Path(run["path"])
        if manifest.exists():
            import hashlib as _hashlib

            assert _hashlib.sha256(manifest.read_bytes()).hexdigest() == run["sha256"]
    progress_md = supersession["progress_md"]
    assert progress_md["path"] == "PROGRESS.md"
    assert progress_md["generated_by"].endswith("leaderboard.py")
    assert len(progress_md["sha256"]) == 64
    present = ROOT / progress_md["path"]
    assert present.exists(), (
        "PROGRESS.md is a committed generated artifact; its absence is a red, "
        "not a reason to skip the dashboard guard"
    )
    if present.exists():
        import hashlib as _hashlib
        import subprocess

        text = present.read_text()
        assert text.startswith("# Vangja — progress dashboard"), (
            "PROGRESS.md must stay the generated dashboard"
        )
        assert "Generated by `fixed_case_studies/leaderboard.py`" in text
        # RV-022-F1: the recorded hash is history; the current numbers are
        # bound to the committed aggregate, row for row (including the order
        # leaderboard.py emits, so a fabricated or edited row cannot hide).
        assert dashboard_stocks_rows(text) == committed_stocks_rows(), (
            "PROGRESS.md stocks rows are not the rows rendered from "
            "fixed_case_studies/confirmation/aggregate_by_config.csv"
        )
        summary = pd.read_csv(
            ROOT / "fixed_case_studies" / "confirmation" / "summary_by_config.csv"
        ).set_index("config")
        aggregate = pd.read_csv(
            ROOT / "fixed_case_studies" / "confirmation" / "aggregate_by_config.csv"
        )
        confirmation = aggregate[aggregate["stage"] == "confirmation"]
        assert {
            "seasonal_reg_on",
            "no_transfer",
            "transfer_only",
            "target_only",
        } <= set(confirmation["config"])
        for config in ("seasonal_reg_on", "no_transfer", "transfer_only", "target_only"):
            median = float(confirmation.loc[confirmation["config"] == config, "median"].iloc[0])
            assert f"{median:.3f}" == f"{summary.loc[config, 'median']:.3f}", (
                f"{config}: the confirmation aggregate and summary disagree"
            )
        # The recorded blob must be a real, committed earlier version of the
        # file — not merely absent — so a rewritable working tree cannot
        # satisfy the record by accident.
        history = subprocess.run(
            ["git", "log", "--format=%H", "--", progress_md["path"]],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if history.returncode == 0 and history.stdout.strip():
            blobs = set()
            for commit in history.stdout.split():
                show = subprocess.run(
                    ["git", "show", f"{commit}:{progress_md['path']}"],
                    cwd=str(ROOT),
                    capture_output=True,
                )
                if show.returncode == 0:
                    blobs.add(_hashlib.sha256(show.stdout).hexdigest())
            assert progress_md["sha256"] in blobs, (
                "the recorded PROGRESS.md sha256 is not any committed version of "
                "the file; the supersession record does not match the history"
            )
        elif _hashlib.sha256(present.read_bytes()).hexdigest() != progress_md["sha256"]:
            pytest.fail(
                "no git history is available and the working-tree PROGRESS.md "
                "does not match the recorded supersession hash"
            )


def test_factory_docstrings_cite_the_current_manifest_sha():
    """The evidence comment names the manifest that exists at this head.

    RV-009/critic R2: the bundle was regenerated after the first freeze, and
    the two factory docstrings kept citing the previous MANIFEST sha256.
    A stale provenance comment is a false claim, so bind the two.
    """
    manifest = PRIOR / "MANIFEST.json"
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    for name, factory in (
        ("stocks/runner.py", stock_runner.build_source_model),
        ("smart_home/runner.py", smart_runner.build_temp_model),
    ):
        doc = factory.__doc__ or ""
        assert sha in doc, f"{name}: docstring does not cite the current manifest sha256 {sha}"
        assert "prior_selection/MANIFEST.json" in doc


def test_publish_table_drops_the_pseudo_bma_weight():
    """The cited LOO tables must not carry the pseudo-BMA weight (RV-009 F4)."""
    table = _table([(2.5, 10.0), (5.0, 9.9)])
    assert "weight" in table.columns
    published = selection.publish_table(table)
    assert "weight" not in published.columns
    assert list(published["elpd"]) == list(table["elpd"])
    assert list(published["dse"]) == list(table["dse"])
    # Idempotent: a table that already lacks the column is returned unchanged.
    assert "weight" not in selection.publish_table(published).columns


def test_coverage_monte_carlo_error_is_documented_at_the_veto():
    """The 5 % floor's Monte-Carlo standard error is recorded, not implied."""
    expected = np.sqrt(
        selection.COVERAGE_HARD_LOW
        * (1 - selection.COVERAGE_HARD_LOW)
        / selection.COVERAGE_MC_SAMPLES
    )
    assert abs(selection.COVERAGE_MC_SE_AT_FLOOR - expected) < 1e-3


def test_grid_values_survive_a_docstring_edit_but_a_value_change_fails():
    """The grid-commit guard compares values, not prose (RV-010 F6).

    A docstring fix after pre-registration is allowed when every grid value
    is byte-identical; changing a value must be detected, because that is a
    protocol amendment.
    """
    from fixed_case_studies.prior_selection import finalize

    source = (PRIOR / "grids.py").read_text()
    before = finalize._grid_values(source)
    edited = source.replace(
        'Design rules (checked by ``tests/test_prior_selection.py``):',
        'Design rules (checked by ``tests/test_prior_selection.py``) [EDIT]:',
    )
    assert edited != source
    assert finalize._grid_values(edited) == before
    changed = source.replace(
        '"slope_sd": [1.0, 2.5, 5.0, 10.0],', '"slope_sd": [1.0, 2.5, 6.0, 10.0],'
    )
    assert finalize._grid_values(changed) != before
    # A post-literal mutation is invisible to an AST-literal walk; the executed
    # module must catch it (critic RV-011 observation).
    late = source + '\nSTOCKS_GRIDS["slope_sd"] = [1.0, 2.5, 5.0, 8.0]\n'
    assert finalize._grid_values(late) != before


def test_grids_document_the_pre_registration_anchor():
    """The grid docstring names the T-008 pre-registration anchor (RV-010 F6).

    After the dse-rule freeze ``smart_home:beta_sd`` is 1.0, the grid
    minimum, so 'anchored on the current factory default' is false for the
    shipped default.  The docstring must say the anchor is the T-008 value
    at pre-registration, which is also what the grid test checks.
    """
    doc = grids.__doc__ or ""
    assert "pre-registration" in doc
    assert "64cd28f" in doc
    assert "current frozen value** (the factory" not in doc


def test_manifest_records_the_measured_inter_tick_gaps():
    """AC3/Objective: the 60-minute sweep grace is backed by a measurement.

    The completed sweeps reported their own max gap (stocks 193.3 s,
    smart_home 58.1 s); the aborted E-0005 run supplies the worst cold block
    (838.9 s).  The bundle's regenerated recommendation files only replay the
    fit cache and must not be read as the sweep measurement.
    """
    manifest = json.loads((PRIOR / "MANIFEST.json").read_text())
    watchdog = manifest["watchdog"]
    assert watchdog["no_progress_limit_minutes"] == 60
    assert watchdog["no_progress_limit_s"] == 3600
    for study, expected in (("stocks", 193.3), ("smart_home", 58.1)):
        entry = watchdog["completed_sweeps"][study]
        # The committed bundle must carry the live measurement, not the
        # recorded fallback (critic RV-011 observation).
        assert entry["measured_live"] is True
        assert entry["max_s"] == expected
        assert entry["run_id"] in {"E-0006", "E-0007"}
    assert watchdog["aborted_cold_block"]["run_id"] == "E-0005"
    assert watchdog["aborted_cold_block"]["measured_live"] is True
    cold = watchdog["aborted_cold_block"]["first_block_s"]
    assert cold == 838.9
    assert watchdog["worst_observed_s"] == 838.9
    assert watchdog["limit_over_worst"] >= 4.0
    # The cache-hit replay is disclosed, not used as the measurement.
    for study in ("stocks", "smart_home"):
        assert watchdog["in_band_regenerated"][study]["cache_hit_regeneration"] is True
    report = (PRIOR / "REPORT.md").read_text()
    assert "Watchdog grace (measured inter-tick gap)" in report
    assert "cache-hit" in report


def test_bundle_records_the_review_answer_set():
    """AC7: the reviewer requirements and their dispositions are durable.

    RV-010 F4: the methodologist's verdict was `changes_required` and the
    answers lived only in the PR body.  The committed bundle must carry the
    six items, the critic's top risks and the requested gate waivers.
    """
    manifest = json.loads((PRIOR / "MANIFEST.json").read_text())
    record = manifest["review_record"]
    for key in ("methodologist", "methodologist_latest"):
        items = record[key]["items"]
        assert [item["id"] for item in items] == [1, 2, 3, 4, 5, 6]
        assert all(item["answer"].strip() for item in items)
        assert all(item["disposition"] for item in items)
    risks = record["critic"]["top_risks"]
    assert [risk["id"] for risk in risks] == ["R1", "R2", "R3", "R4", "R5"]
    # A pass is not recorded as accepted unless the reviewer said so.
    assert "accepted" not in record["methodologist"]["verdict_at_answer"]
    assert "accepted" not in record["methodologist_latest"]["verdict_at_answer"]
    gates = {item["gate"] for item in record["gate"]["requested_waivers"]}
    assert gates == {"pre-merge:test-diff", "pre-merge:integrity"}
    report = (PRIOR / "REPORT.md").read_text()
    assert "Review record (answer set, AC7)" in report
    for key in ("methodologist", "methodologist_latest"):
        for item in record[key]["items"]:
            assert item["requirement"] in report


def test_report_states_the_measured_methodologist_corrections():
    """RV-011's textual corrections are pinned, not just claimed in the PR.

    The 1-dse arithmetic, the anchor-row non-reproducibility, the direction of
    risk, the measured coverage mechanism and the PSIS fallback are the
    methodologist's blocking items; a future edit must not quietly restore the
    old wording.
    """
    report = (PRIOR / "REPORT.md").read_text()
    assert "0.159 one-sided" in report
    assert "expected number of changes under a null is ~1.1 (0.317 per decision)" not in report
    assert "normal-theory restatement" in report
    assert "anchor row is not reproducible across tables" in report
    assert "1.2-1.5 dse" in report
    assert "no longer separated by more than 1 dse" not in report
    assert "0.644 nat (1.19 dse)" in report
    assert "direction of risk is not established" in report
    assert "cannot screen" in report and "delta_sd" in report and "slope_sd" in report
    assert "product of trend" not in report
    assert "reproducible only at run commit" in report
    assert "raw lppd fallback" in report
    assert "scoring.py:40-48" in report
