"""The prerequisite fetch must not turn a provider rate limit into data gaps.

``_download_stock_data`` sends every requested ticker in one yfinance
request.  The 2023-2024 confirmation universes add ~100 uncached constituents
per origin, and the observed T-012 fetch had that single request come back
empty (``YFRateLimitError``) for ~97 tickers per origin.  ``download_universe``
chunks the request and retries, and returns whatever is still uncached so the
caller can report it instead of silently scoring a subset of the frozen
universe.

No network here: ``_download_stock_data`` is replaced by a fake that writes
cache files as the loader would.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

FETCH_SCRIPT = REPO_ROOT / "fixed_case_studies" / "stocks" / "01_fetch_data.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fetch():
    return _load(FETCH_SCRIPT, "_test_01_fetch_data")


def _write_cache(cache_path: Path, tickers: list[str]) -> None:
    for ticker in tickers:
        # Same rule as vangja.datasets.stocks._safe_ticker_filename.
        name = ticker.replace("^", "_").replace("/", "_").replace(".", "_")
        (cache_path / f"{name}.csv").write_text("ds,ticker\n")


def test_download_universe_retries_only_the_uncached_tickers(fetch, monkeypatch, tmp_path):
    calls: list[list[str]] = []

    def fake_download(tickers, cache_path=None):
        calls.append(list(tickers))
        tickers = list(tickers)
        if len(calls) == 1:
            # The provider rate limit: only the first ticker of the batch lands.
            tickers = tickers[:1]
        _write_cache(cache_path, tickers)

    monkeypatch.setattr(fetch, "_download_stock_data", fake_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    pending = fetch.download_universe(
        ["AAA", "BBB", "CCC"], tmp_path, chunk_size=2, attempts=3
    )

    assert pending == []
    assert calls == [["AAA", "BBB"], ["CCC"], ["BBB"]]
    assert all(len(chunk) <= 2 for chunk in calls)


def test_download_universe_reports_tickers_that_never_arrive(fetch, monkeypatch, tmp_path):
    calls: list[list[str]] = []

    def failing_download(tickers, cache_path=None):
        calls.append(list(tickers))

    monkeypatch.setattr(fetch, "_download_stock_data", failing_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    pending = fetch.download_universe(
        ["AAA", "BBB"], tmp_path, chunk_size=8, attempts=2
    )

    assert pending == ["AAA", "BBB"]
    assert len(calls) == 2


def test_download_universe_skips_cached_tickers(fetch, monkeypatch, tmp_path):
    _write_cache(tmp_path, ["AAA"])
    calls: list[list[str]] = []

    def fake_download(tickers, cache_path=None):
        calls.append(list(tickers))
        _write_cache(cache_path, list(tickers))

    monkeypatch.setattr(fetch, "_download_stock_data", fake_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    pending = fetch.download_universe(["AAA"], tmp_path)

    assert pending == []
    assert calls == []


def test_download_universe_does_not_retry_known_missing_tickers(
    fetch, monkeypatch, tmp_path
):
    """Each origin asks for the same full history; report a no-data ticker once."""
    calls: list[list[str]] = []

    def failing_download(tickers, cache_path=None):
        calls.append(list(tickers))

    monkeypatch.setattr(fetch, "_download_stock_data", failing_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    first = fetch.download_universe(
        ["AAA", "BBB"], tmp_path, attempts=1, skip=set()
    )
    second = fetch.download_universe(
        ["AAA", "BBB", "CCC"], tmp_path, attempts=1, skip=set(first)
    )

    assert first == ["AAA", "BBB"]
    assert second == ["CCC"]
    assert calls == [["AAA"], ["BBB"], ["CCC"]]


def test_merge_availability_keeps_origins_not_fetched_this_time(fetch):
    """``--origins`` is a subset: the availability record is merged, not replaced."""
    existing = pd.DataFrame(
        {
            "n_requested": [500, 501],
            "n_available_train_and_test": [400, 401],
            "missing_from_train_or_test": ["['A']", "['B']"],
            "origin": ["2013-01-01", "2013-02-01"],
        }
    )
    rows = [
        {
            "n_requested": 503,
            "n_available_train_and_test": 405,
            "missing_from_train_or_test": "['C']",
            "origin": "2023-01-01",
        },
        {
            "n_requested": 501,
            "n_available_train_and_test": 999,
            "missing_from_train_or_test": "['D']",
            "origin": "2013-02-01",
        },
    ]

    merged = fetch.merge_availability(existing, rows)

    assert merged["origin"].tolist() == [
        "2013-01-01",
        "2013-02-01",
        "2023-01-01",
    ]
    assert merged.loc[merged["origin"] == "2013-01-01", "n_available_train_and_test"].item() == 400
    # The re-fetched origin replaces its own row instead of being duplicated.
    assert merged.loc[merged["origin"] == "2013-02-01", "n_available_train_and_test"].item() == 999
    assert len(merged) == 3
