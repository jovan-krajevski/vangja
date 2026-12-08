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


def test_empty_then_raised_is_provider_error(fetch, monkeypatch, tmp_path):
    """A raise on the final attempt wins over an earlier empty response.

    The last evidence is an error, not a completed empty request, so the
    ticker is retried at the next origin instead of joining the no-data skip
    set (critic T-015 S2).
    """
    calls: list[list[str]] = []

    def fake_download(tickers, cache_path=None):
        calls.append(list(tickers))
        if len(calls) == 2:
            raise FakeRateLimitError("429 Too Many Requests")
        # First attempt completes and writes nothing.

    monkeypatch.setattr(fetch, "_download_stock_data", fake_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    outcomes: list[dict] = []
    pending = fetch.download_universe(
        ["AAA"],
        tmp_path,
        chunk_size=1,
        attempts=2,
        origin="2023-01-01",
        outcomes=outcomes,
    )

    row = outcomes[0]
    assert pending == []
    assert row["reason"] == "provider_error"
    assert row["attempts"] == 2
    assert row["last_error_type"] == "FakeRateLimitError"

    # The next origin retries it.
    calls.clear()

    def recovering_download(tickers, cache_path=None):
        calls.append(list(tickers))
        _write_cache(cache_path, list(tickers))

    monkeypatch.setattr(fetch, "_download_stock_data", recovering_download)
    second = fetch.download_universe(
        ["AAA"], tmp_path, attempts=1, skip=set(pending), origin="2023-02-01"
    )
    assert second == []
    assert calls == [["AAA"]]
    assert (tmp_path / "AAA.csv").exists()


def test_merge_outcomes_keeps_origins_not_fetched_this_time(fetch):
    """A partial --origins run must not erase other origins' outcomes."""
    existing = pd.DataFrame(
        {
            "ticker": ["AAA", "AAA"],
            "origin": ["2013-01-01", "2013-02-01"],
            "attempts": [4, 4],
            "status": ["missing", "missing"],
            "reason": ["no_data_at_source", "provider_error"],
            "first_date": ["", ""],
            "last_date": ["", ""],
            "n_rows": [0, 0],
            "last_error_type": ["", "FakeRateLimitError"],
        }
    )
    rows = [
        {
            "ticker": "AAA",
            "origin": "2013-01-01",
            "attempts": 1,
            "status": "available",
            "reason": "recovered",
            "first_date": "2024-01-02",
            "last_date": "2024-01-03",
            "n_rows": 2,
            "last_error_type": "",
        },
        {
            "ticker": "BBB",
            "origin": "2013-03-01",
            "attempts": 4,
            "status": "missing",
            "reason": "no_data_at_source",
            "first_date": "",
            "last_date": "",
            "n_rows": 0,
            "last_error_type": "",
        },
    ]

    merged = fetch.merge_outcomes(existing, rows)

    assert merged["origin"].tolist() == ["2013-01-01", "2013-02-01", "2013-03-01"]
    row = merged[merged["origin"] == "2013-01-01"].iloc[0]
    assert row["reason"] == "recovered"
    assert row["n_rows"] == 2
    # The origin not fetched this time keeps its provider_error evidence.
    kept = merged[merged["origin"] == "2013-02-01"].iloc[0]
    assert kept["reason"] == "provider_error"
    assert kept["last_error_type"] == "FakeRateLimitError"
    assert len(merged) == 3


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


# ---------------------------------------------------------------------------
# B-07 / WS-R-015: a first observed failure must not become a permanent
# cross-origin "unavailable" judgement.  Only a chunk that *completed* and
# wrote nothing is evidence of no data at the source; a chunk that raised is a
# provider error and is retried at the next origin.
# ---------------------------------------------------------------------------


class FakeRateLimitError(Exception):
    """Stands in for yfinance's ``YFRateLimitError`` (no network in tests)."""


def test_provider_error_ticker_is_retried_at_next_origin(
    fetch, monkeypatch, tmp_path
):
    """Red at the base commit, green with the per-ticker classification.

    Origin A's chunk raises (rate limit).  The base implementation returned
    the still-uncached ticker, ``main`` added it to ``unavailable`` and origin
    B skipped it forever - the assertion on the cache file fails there.  With
    the fix a raising chunk is a ``provider_error``, the return value is empty
    and origin B retries it.
    """
    calls: list[list[str]] = []
    state = {"origin": "A"}

    def fake_download(tickers, cache_path=None):
        calls.append(list(tickers))
        if state["origin"] == "A":
            raise FakeRateLimitError("429 Too Many Requests")
        _write_cache(cache_path, list(tickers))

    monkeypatch.setattr(fetch, "_download_stock_data", fake_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    # Same two-origin flow as main(): origin A, then origin B with the
    # caller-supplied no-data skip set.  No new keywords, so this test is
    # runnable unchanged at the base commit.
    unavailable: set[str] = set()
    first = fetch.download_universe(["AAA"], tmp_path, attempts=1, skip=unavailable)
    unavailable.update(first)
    state["origin"] = "B"
    second = fetch.download_universe(["AAA"], tmp_path, attempts=1, skip=unavailable)

    assert (tmp_path / "AAA.csv").exists(), (
        "AAA was rate-limited at origin A and never retried at origin B: "
        "the first failure was treated as permanent unavailability"
    )
    assert first == []
    assert second == []
    assert calls == [["AAA"], ["AAA"]]


def test_failed_mixed_chunk_classifies_every_ticker_as_provider_error(
    fetch, monkeypatch, tmp_path
):
    """A raising chunk_size>1 request poisons every ticker in that chunk."""
    calls: list[list[str]] = []
    state = {"fail": True}

    def fake_download(tickers, cache_path=None):
        calls.append(list(tickers))
        if state["fail"]:
            raise FakeRateLimitError("429 Too Many Requests")
        _write_cache(cache_path, list(tickers))

    monkeypatch.setattr(fetch, "_download_stock_data", fake_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    outcomes_a: list[dict] = []
    pending_a = fetch.download_universe(
        ["AAA", "BBB", "CCC"],
        tmp_path,
        chunk_size=3,
        attempts=1,
        origin="2023-01-01",
        outcomes=outcomes_a,
    )

    # A provider error is not evidence of no data: nothing is returned for the
    # cross-origin skip set ...
    assert pending_a == []
    assert [row["ticker"] for row in outcomes_a] == ["AAA", "BBB", "CCC"]
    assert {row["reason"] for row in outcomes_a} == {"provider_error"}
    assert {row["status"] for row in outcomes_a} == {"missing"}
    assert {row["attempts"] for row in outcomes_a} == {1}
    assert {row["last_error_type"] for row in outcomes_a} == {"FakeRateLimitError"}

    # ... so the next origin retries the whole chunk and recovers it.
    state["fail"] = False
    outcomes_b: list[dict] = []
    pending_b = fetch.download_universe(
        ["AAA", "BBB", "CCC"],
        tmp_path,
        chunk_size=3,
        attempts=1,
        origin="2023-02-01",
        outcomes=outcomes_b,
    )
    assert pending_b == []
    assert {row["reason"] for row in outcomes_b} == {"recovered"}
    assert {row["status"] for row in outcomes_b} == {"available"}
    assert calls == [["AAA", "BBB", "CCC"], ["AAA", "BBB", "CCC"]]


def test_partial_chunk_write_marks_only_written_tickers_recovered(
    fetch, monkeypatch, tmp_path
):
    """A chunk may raise after writing some files; those are real recoveries."""

    def fake_download(tickers, cache_path=None):
        _write_cache(cache_path, [tickers[0]])
        raise FakeRateLimitError("429 Too Many Requests")

    monkeypatch.setattr(fetch, "_download_stock_data", fake_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    outcomes: list[dict] = []
    pending = fetch.download_universe(
        ["AAA", "BBB", "CCC"],
        tmp_path,
        chunk_size=3,
        attempts=1,
        outcomes=outcomes,
    )

    reasons = {row["ticker"]: row["reason"] for row in outcomes}
    assert reasons == {
        "AAA": "recovered",
        "BBB": "provider_error",
        "CCC": "provider_error",
    }
    assert pending == []


def test_empty_provider_response_is_no_data_at_source(fetch, monkeypatch, tmp_path):
    """A completed request that writes nothing is evidence of no data."""

    def empty_download(tickers, cache_path=None):
        return None

    monkeypatch.setattr(fetch, "_download_stock_data", empty_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    outcomes: list[dict] = []
    pending = fetch.download_universe(
        ["AAA", "BBB"],
        tmp_path,
        chunk_size=2,
        attempts=2,
        origin="2023-01-01",
        outcomes=outcomes,
    )

    assert pending == ["AAA", "BBB"]
    assert {row["reason"] for row in outcomes} == {"no_data_at_source"}
    assert {row["status"] for row in outcomes} == {"missing"}
    assert {row["attempts"] for row in outcomes} == {2}

    # A no-data ticker is reported once: the caller's skip set keeps it out of
    # the later origins (the existing test pins the same caller contract).
    calls: list[list[str]] = []

    def recording_download(tickers, cache_path=None):
        calls.append(list(tickers))
        return None

    monkeypatch.setattr(fetch, "_download_stock_data", recording_download)
    again = fetch.download_universe(
        ["AAA", "BBB", "CCC"],
        tmp_path,
        attempts=1,
        skip=set(pending),
        origin="2023-02-01",
    )
    assert again == ["CCC"]
    assert calls == [["CCC"]]


def test_transient_error_then_empty_response_is_no_data_at_source(
    fetch, monkeypatch, tmp_path
):
    """A retried ticker that then completes empty is no_data, not an error."""
    calls: list[list[str]] = []

    def fake_download(tickers, cache_path=None):
        calls.append(list(tickers))
        if len(calls) == 1:
            raise FakeRateLimitError("429 Too Many Requests")
        # Second attempt completes and returns no rows for these tickers.

    monkeypatch.setattr(fetch, "_download_stock_data", fake_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    outcomes: list[dict] = []
    pending = fetch.download_universe(
        ["AAA"],
        tmp_path,
        chunk_size=1,
        attempts=2,
        origin="2023-01-01",
        outcomes=outcomes,
    )

    row = outcomes[0]
    assert pending == ["AAA"]
    assert row["reason"] == "no_data_at_source"
    assert row["attempts"] == 2
    assert row["last_error_type"] == "FakeRateLimitError"


def test_recovered_outcome_records_rows_and_dates(fetch, monkeypatch, tmp_path):
    """A recovered ticker carries row count and first/last date as evidence."""

    def fake_download(tickers, cache_path=None):
        for ticker in tickers:
            (cache_path / f"{ticker}.csv").write_text(
                "ds,ticker\n2024-01-02,AAA\n2024-01-03,AAA\n"
            )

    monkeypatch.setattr(fetch, "_download_stock_data", fake_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    outcomes: list[dict] = []
    pending = fetch.download_universe(
        ["AAA"], tmp_path, attempts=1, origin="2024-12-01", outcomes=outcomes
    )

    assert pending == []
    row = outcomes[0]
    assert row["status"] == "available"
    assert row["reason"] == "recovered"
    assert row["n_rows"] == 2
    assert row["first_date"] == "2024-01-02"
    assert row["last_date"] == "2024-01-03"
    assert row["origin"] == "2024-12-01"


def test_break_down_missing_splits_by_reason(fetch, tmp_path):
    """availability.csv splits missing_from_train_or_test by reason, no unknown."""
    availability = {
        "missing_from_train_or_test": ["AAA", "BBB", "CCC", "DDD", "EEE"],
    }
    outcomes = [
        {"ticker": "AAA", "reason": "provider_error"},
        # A recovered ticker can still fail the frozen presence rule.
        {"ticker": "BBB", "reason": "recovered"},
    ]
    (tmp_path / "BBB.csv").write_text("ds,ticker\n2023-11-01,BBB\n")

    fetch._break_down_missing(availability, outcomes, {"CCC"}, tmp_path)

    assert availability["missing_provider_error"] == ["AAA"]
    assert availability["missing_no_data_at_source"] == ["CCC"]
    assert availability["missing_cached_insufficient_window"] == ["BBB"]
    # DDD/EEE have no cache file and were not attempted in this run (e.g. a
    # --tickers allowlist): that is a fourth explicit reason, never 'unknown'.
    assert availability["missing_uncached_not_attempted"] == ["DDD", "EEE"]
    assert availability["n_missing_provider_error"] == 1
    assert availability["n_missing_no_data_at_source"] == 1
    assert availability["n_missing_cached_insufficient_window"] == 1
    assert availability["n_missing_uncached_not_attempted"] == 2


def test_skipped_no_data_ticker_is_recorded_without_a_retry(
    fetch, monkeypatch, tmp_path
):
    """A carried no-data ticker gets an attempts=0 outcome, not a new request."""
    calls: list[list[str]] = []

    def recording_download(tickers, cache_path=None):
        calls.append(list(tickers))
        return None

    monkeypatch.setattr(fetch, "_download_stock_data", recording_download)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)

    outcomes: list[dict] = []
    pending = fetch.download_universe(
        ["AAA"],
        tmp_path,
        attempts=1,
        skip={"AAA"},
        origin="2023-02-01",
        outcomes=outcomes,
    )

    assert pending == []
    assert calls == []
    assert outcomes == [
        {
            "ticker": "AAA",
            "origin": "2023-02-01",
            "attempts": 0,
            "status": "missing",
            "reason": "no_data_at_source",
            "first_date": "",
            "last_date": "",
            "n_rows": 0,
            "last_error_type": "",
        }
    ]


def test_availability_loads_only_cached_tickers(fetch, monkeypatch, tmp_path):
    """The availability pass must never trigger an unclassified download."""
    _write_cache(tmp_path, ["AAA"])
    seen: dict = {}

    def fake_load(tickers, **kwargs):
        seen["tickers"] = list(tickers)
        seen["cache_path"] = kwargs.get("cache_path")
        train = pd.DataFrame(
            {
                "series": [t for t in tickers for _ in range(60)],
                "ds": pd.Timestamp("2024-01-01"),
            }
        )
        test = pd.DataFrame(
            {"series": list(tickers), "ds": pd.Timestamp("2024-02-01")}
        )
        return train, test

    monkeypatch.setattr("vangja.datasets.load_stock_data", fake_load)

    availability = fetch._availability(
        "2024-12-01", ["AAA", "BBB"], tmp_path
    )

    # BBB has no cached file: it is never handed to the loader (which would
    # download it outside download_universe's classification), so it stays
    # missing while the cached AAA passes the presence rule.
    assert seen["tickers"] == ["AAA"]
    assert seen["cache_path"] == tmp_path
    assert availability["n_requested"] == 2
    assert availability["n_available_train_and_test"] == 1
    assert availability["missing_from_train_or_test"] == ["BBB"]
