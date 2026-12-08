"""Fetch, provenance and freeze the stock universe and data.

Run once per machine / data refresh:

    python fixed_case_studies/stocks/01_fetch_data.py

What it does (PROTOCOL.md §13, PLAN P0-16):

1. For every origin (development 2013-01..2014-12; frozen confirmation
   2023-01..2024-12) reconstructs the S&P 500 membership **at the origin
   date** from the Wikipedia historical changes table
   (``get_sp500_tickers_at_date``). Membership is not conditioned on
   survival through the horizon; delisted/missing series are recorded as
   availability outcomes instead of being silently dropped.
2. Downloads the constituents, the S&P 500 index (``^GSPC``) and the
   negative-control context (gold futures ``GC=F``) through the package's
   cached yfinance loader. Only price history up to the data-provider
   cutoff is used; no confirmation *results* are produced or inspected
   here — only data availability is recorded.
3. Writes per-origin universe files (with membership dates where known),
   an availability record, a per-ticker outcome record, and SHA-256 sidecars
   of every cached file.

A ticker that is still uncached after its retries is classified per origin:
``no_data_at_source`` (a download chunk *completed* and wrote no cache file)
or ``provider_error`` (the chunk raised).  Only ``no_data_at_source`` may be
carried into the cross-origin ``unavailable`` set; a ``provider_error`` is
retried at the next origin.  The old code added every still-missing ticker to
the skip set, so a single rate limit made a ticker permanently unavailable
for all later origins (B-07 / WS-R-015).

Nothing in this script fits a model or looks at forecasts.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import time

import pandas as pd

from fixed_case_studies import common
from fixed_case_studies.stocks import config as cfg
from fixed_case_studies.stocks.runner import CT_PATH, TICKERS_PATH
from vangja.datasets.stocks import (
    _download_stock_data,
    _fetch_sp500_wiki_tables,
    _safe_ticker_filename,
    get_sp500_tickers_at_date,
)


OUTCOME_FIELDS = [
    "ticker",
    "origin",
    "attempts",
    "status",
    "reason",
    "first_date",
    "last_date",
    "n_rows",
    "last_error_type",
]
"""Columns of the per-(origin, ticker) outcome record (B-07)."""

REASON_CACHED = "cached"
REASON_RECOVERED = "recovered"
REASON_NO_DATA = "no_data_at_source"
REASON_PROVIDER_ERROR = "provider_error"


def _missing_tickers(tickers: list[str], cache_path: Path) -> list[str]:
    """Tickers with no cached CSV yet (the loader's own cache contract)."""
    return [
        ticker
        for ticker in tickers
        if not (cache_path / f"{_safe_ticker_filename(ticker)}.csv").exists()
    ]


def _cache_summary(cache_path: Path, ticker: str) -> dict:
    """Row count and first/last date of a cached ticker file.

    Used by the outcome record so a recovered ticker carries the evidence
    that it actually has rows, not just that a file appeared.
    """
    summary = {"n_rows": 0, "first_date": "", "last_date": ""}
    path = cache_path / f"{_safe_ticker_filename(ticker)}.csv"
    if not path.exists():
        return summary
    try:
        frame = pd.read_csv(path)
    except Exception:
        return summary
    summary["n_rows"] = int(len(frame))
    if frame.empty or "ds" not in frame.columns:
        return summary
    dates = pd.to_datetime(frame["ds"], errors="coerce").dropna()
    if not dates.empty:
        summary["first_date"] = dates.min().strftime("%Y-%m-%d")
        summary["last_date"] = dates.max().strftime("%Y-%m-%d")
    return summary


def download_universe(
    tickers: list[str],
    cache_path: Path,
    *,
    chunk_size: int = 1,
    attempts: int = 4,
    sleep_seconds: float = 12.0,
    skip: set[str] | None = None,
    origin: str = "",
    outcomes: list[dict] | None = None,
) -> list[str]:
    """Download the uncached tickers in small chunks with retries.

    ``_download_stock_data`` sends every requested ticker in one yfinance
    request.  The 2023-2024 confirmation universes add ~100 uncached
    constituents per origin; one such request is rate-limited and the whole
    batch comes back empty (observed on the T-012 prerequisite fetch:
    ``YFRateLimitError`` for ~97 of ~100 tickers per origin).  Small chunks
    plus a bounded exponential backoff keep the fetch complete instead of
    turning a provider limit into silent per-series availability gaps.

    Every ticker that was still uncached when the call started gets exactly
    one outcome (appended to ``outcomes`` when given): ``recovered`` if a
    cache file now exists, ``no_data_at_source`` if the **last** attempt for
    that ticker completed without raising and wrote nothing, otherwise
    ``provider_error`` (the last attempt raised).  ``status`` is ``available``
    for the first, ``missing`` for the other two.

    ``skip`` is the caller's explicit no-data set (from an earlier origin);
    a skipped ticker is never re-requested.  Only ``no_data_at_source``
    tickers are returned, because only they may be added to that cross-origin
    set: a ``provider_error`` ticker (rate limit, network, any exception) is
    not evidence that the provider has no data, so the next origin retries
    it.  The classification uses the **last** attempt: a ticker that once
    completed empty but raised on its final attempt is a ``provider_error``
    (the last evidence is an error), while a ticker that raised and then
    completed empty on the final attempt is ``no_data_at_source``.

    Returns
    -------
    list[str]
        Sorted tickers whose chunk completed and still produced no cache
        file (``no_data_at_source``).  Empty when every requested ticker is
        cached or every remaining failure was a ``provider_error``.
    """
    skip = set(skip or ())
    cached = set(tickers) - set(_missing_tickers(tickers, cache_path))
    skipped = [
        ticker
        for ticker in dict.fromkeys(tickers)
        if ticker in skip and ticker not in cached
    ]
    pending = [t for t in _missing_tickers(tickers, cache_path) if t not in skip]
    attempted = list(pending)
    n_attempts = {ticker: 0 for ticker in attempted}
    last_completed = {ticker: False for ticker in attempted}
    last_error = {ticker: "" for ticker in attempted}

    for attempt in range(attempts):
        if not pending:
            break
        if attempt:
            time.sleep(sleep_seconds * (2 ** (attempt - 1)))
        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            chunk_ok = True
            error_name = ""
            try:
                _download_stock_data(chunk, cache_path=cache_path)
            except Exception as err:  # keep going; the caller reports the rest
                chunk_ok = False
                error_name = type(err).__name__
                print(
                    f"  [fetch] chunk {start // chunk_size} failed "
                    f"({error_name}); will retry",
                    flush=True,
                )
            for ticker in chunk:
                n_attempts[ticker] += 1
                last_completed[ticker] = chunk_ok
                if not chunk_ok:
                    last_error[ticker] = error_name
            if start + chunk_size < len(pending):
                time.sleep(sleep_seconds)
        pending = _missing_tickers(pending, cache_path)
        if pending:
            print(
                f"  [fetch] attempt {attempt + 1}/{attempts}: "
                f"{len(pending)} ticker(s) still uncached",
                flush=True,
            )

    still_missing = set(_missing_tickers(pending, cache_path))
    no_data: list[str] = []
    # A ticker the caller already classified as no-data at an earlier origin is
    # still uncached here; record that (attempts=0) instead of pretending it
    # was never seen, and do not re-request it.
    for ticker in skipped:
        if outcomes is not None:
            outcomes.append(
                {
                    "ticker": ticker,
                    "origin": origin,
                    "attempts": 0,
                    "status": "missing",
                    "reason": REASON_NO_DATA,
                    "first_date": "",
                    "last_date": "",
                    "n_rows": 0,
                    "last_error_type": "",
                }
            )
    for ticker in attempted:
        empty = {"n_rows": 0, "first_date": "", "last_date": ""}
        if ticker not in still_missing:
            reason = REASON_RECOVERED
            status = "available"
            summary = _cache_summary(cache_path, ticker)
        elif last_completed[ticker]:
            reason = REASON_NO_DATA
            status = "missing"
            summary = empty
            no_data.append(ticker)
        else:
            reason = REASON_PROVIDER_ERROR
            status = "missing"
            summary = empty
        if outcomes is not None:
            outcomes.append(
                {
                    "ticker": ticker,
                    "origin": origin,
                    "attempts": n_attempts[ticker],
                    "status": status,
                    "reason": reason,
                    "first_date": summary["first_date"],
                    "last_date": summary["last_date"],
                    "n_rows": summary["n_rows"],
                    "last_error_type": last_error[ticker],
                }
            )
    return sorted(no_data)


def merge_availability(
    existing: pd.DataFrame | None, rows: list[dict]
) -> pd.DataFrame:
    """Merge freshly fetched availability rows into the committed record.

    ``--origins`` fetches a subset, so replacing the file would erase every
    origin that was not fetched this time (including the frozen development
    origins).  Rows are keyed by origin; a re-fetched origin replaces its own
    row and the others are kept, sorted by origin.
    """
    new = pd.DataFrame(rows)
    if new.empty:
        return existing if existing is not None else new
    if existing is None or existing.empty:
        merged = new
    else:
        kept = existing[
            ~existing["origin"].astype(str).isin(new["origin"].astype(str))
        ]
        merged = pd.concat([kept, new], ignore_index=True)
    return merged.sort_values("origin").reset_index(drop=True)


def merge_outcomes(
    existing: pd.DataFrame | None, rows: list[dict]
) -> pd.DataFrame:
    """Merge per-(origin, ticker) outcomes into the committed record.

    A partial ``--origins`` run must not erase the outcomes of origins it did
    not fetch.  Rows are keyed by (origin, ticker); a re-fetched origin
    replaces its own rows and the others are kept, sorted by origin/ticker.
    """
    new = pd.DataFrame(rows, columns=OUTCOME_FIELDS)
    if new.empty:
        return existing if existing is not None else new
    if existing is None or existing.empty:
        merged = new
    else:
        new_keys = set(zip(new["origin"].astype(str), new["ticker"].astype(str)))
        keep = [
            (str(origin), str(ticker)) not in new_keys
            for origin, ticker in zip(existing["origin"], existing["ticker"])
        ]
        merged = pd.concat([existing[keep], new], ignore_index=True)
    return merged.sort_values(["origin", "ticker"]).reset_index(drop=True)


def membership_dates(cache_path: Path) -> dict[str, str]:
    """date_added per ticker from the cached Wikipedia constituents table."""
    try:
        const_df, _ = _fetch_sp500_wiki_tables(cache_path)
        out = {}
        for _, row in const_df.iterrows():
            if pd.notna(row.get("date_added")):
                out[str(row["ticker"]).strip()] = str(row["date_added"])
        return out
    except Exception:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--origins",
        nargs="*",
        default=None,
        help="Subset of origins to fetch (default: all development + confirmation).",
    )
    ap.add_argument("--ticker-chunk-size", type=int, default=1)
    ap.add_argument("--ticker-sleep-seconds", type=float, default=12.0)
    ap.add_argument("--ticker-attempts", type=int, default=4)
    ap.add_argument(
        "--tickers",
        nargs="*",
        default=None,
        help=(
            "Only attempt these tickers (default: every uncached universe "
            "member). Used by the B-07 refetch to bound the fetch to the "
            "recorded 37; the per-origin universe and availability records "
            "still cover every origin."
        ),
    )
    ap.add_argument(
        "--cache-root",
        default=None,
        help=(
            "Ticker cache directory (default: fixed_case_studies/stocks/data/tickers). "
            "Use a separate root to refetch additively without touching the frozen "
            "tree (B-07)."
        ),
    )
    ap.add_argument(
        "--out-root",
        default=None,
        help=(
            "Directory for universe/, availability.csv and data_sha256.json "
            "(default: fixed_case_studies/stocks/data)."
        ),
    )
    ap.add_argument(
        "--constituents-root",
        default=None,
        help=(
            "Cached Wikipedia constituents/changes tables "
            "(default: data/sp500_constituents)."
        ),
    )
    args = ap.parse_args()

    confirmation = common.load_confirmation_origins(
        Path(__file__).resolve().parents[1] / "protocol"
    )
    all_origins = cfg.DEV_ORIGINS + [
        o.strftime("%Y-%m-%d") for o in confirmation["origin"]
    ]
    if args.origins:
        all_origins = [o for o in all_origins if o in args.origins]

    data_root = Path(__file__).resolve().parent / "data"
    cache_root = Path(args.cache_root) if args.cache_root else TICKERS_PATH
    out_root = Path(args.out_root) if args.out_root else data_root
    constituents_root = (
        Path(args.constituents_root) if args.constituents_root else CT_PATH
    )

    dates = membership_dates(constituents_root)
    only = set(args.tickers) if args.tickers else None

    universe_dir = out_root / "universe"
    universe_dir.mkdir(parents=True, exist_ok=True)

    availability_rows = []
    outcome_rows: list[dict] = []
    unavailable: set[str] = set()
    for origin in all_origins:
        print(f"=== origin {origin} ===")
        universe = get_sp500_tickers_at_date(origin, cache_path=constituents_root)
        universe_df = pd.DataFrame(
            {
                "ticker": universe,
                "origin": origin,
                "universe_rule": "members_at_origin",
                "date_added": [dates.get(t.replace("-", "."), "") for t in universe],
            }
        )
        universe_df.to_csv(universe_dir / f"universe_{origin}.csv", index=False)

        all_tickers = sorted(
            set(universe) | {cfg.CONTEXT_TICKER, cfg.NEGATIVE_CONTROL_TICKER}
        )
        attempt_tickers = (
            [t for t in all_tickers if t in only] if only is not None else all_tickers
        )
        origin_outcomes: list[dict] = []
        still_missing = download_universe(
            attempt_tickers,
            cache_root,
            chunk_size=args.ticker_chunk_size,
            attempts=args.ticker_attempts,
            sleep_seconds=args.ticker_sleep_seconds,
            skip=unavailable,
            origin=origin,
            outcomes=origin_outcomes,
        )
        # Only no_data_at_source tickers are returned; a provider_error is
        # retried at the next origin instead of becoming a permanent gap.
        unavailable.update(still_missing)
        outcome_rows.extend(origin_outcomes)
        recovered = [
            row["ticker"]
            for row in origin_outcomes
            if row["reason"] == REASON_RECOVERED
        ]
        provider_errors = [
            row["ticker"]
            for row in origin_outcomes
            if row["reason"] == REASON_PROVIDER_ERROR
        ]
        if recovered:
            print(
                f"  [fetch] {origin}: {len(recovered)} ticker(s) "
                f"recovered: {recovered}",
                flush=True,
            )
        if still_missing:
            print(
                f"  [fetch] {origin}: {len(still_missing)} ticker(s) have no "
                f"cached data after retries (no_data_at_source): {still_missing}",
                flush=True,
            )
        if provider_errors:
            print(
                f"  [fetch] {origin}: {len(provider_errors)} ticker(s) hit a "
                f"provider error and will be retried at the next origin: "
                f"{provider_errors}",
                flush=True,
            )

        # Availability: trading-day observations in the 91-day window before
        # the origin and presence in the 365-day horizon. Data *presence*
        # only — no model, no forecasts.
        availability = _availability(origin, universe, cache_root)
        availability.update({"origin": origin})
        _break_down_missing(availability, origin_outcomes, unavailable, cache_root)
        availability_rows.append(availability)
        print(
            f"  universe={len(universe)} "
            f"available={availability['n_available_train_and_test']} "
            f"missing(provider_error={availability['n_missing_provider_error']}, "
            f"no_data={availability['n_missing_no_data_at_source']}, "
            f"cached_insufficient="
            f"{availability['n_missing_cached_insufficient_window']}, "
            f"uncached_not_attempted="
            f"{availability['n_missing_uncached_not_attempted']})"
        )
        common.progress_tick(origin, universe=len(universe))

    avail_path = out_root / "availability.csv"
    existing = pd.read_csv(avail_path) if avail_path.exists() else None
    avail_df = merge_availability(existing, availability_rows)
    avail_df.to_csv(avail_path, index=False)

    if outcome_rows:
        outcomes_path = out_root / "outcomes.csv"
        existing_outcomes = (
            pd.read_csv(outcomes_path) if outcomes_path.exists() else None
        )
        merged_outcomes = merge_outcomes(existing_outcomes, outcome_rows)
        merged_outcomes.to_csv(outcomes_path, index=False)
        print(f"Wrote {len(merged_outcomes)} per-(origin, ticker) outcome rows:")
        print(outcomes_path)

    hashes = common.record_sidecars(cache_root)
    print(f"\nWrote {len(hashes)} data hash entries and availability record:")
    print(avail_path)


def _break_down_missing(
    availability: dict,
    origin_outcomes: list[dict],
    unavailable: set[str],
    cache_path: Path | None = None,
) -> None:
    """Split ``missing_from_train_or_test`` by why each ticker is missing.

    ``provider_error`` / ``no_data_at_source`` come from this origin's
    outcome record; a ticker in the cross-origin ``unavailable`` set with no
    outcome of its own was skipped as no-data.  A missing ticker with no
    cache file and no outcome was not attempted in this run (the ``--tickers``
    allowlist, used by the B-07 refetch); everything else was cached but
    failed the frozen presence rule (fewer than ``MIN_TRAIN_OBS`` trading days
    in the target window or absent from the horizon).
    """
    reasons = {row["ticker"]: row["reason"] for row in origin_outcomes}
    split = {
        "missing_provider_error": [],
        "missing_no_data_at_source": [],
        "missing_cached_insufficient_window": [],
        "missing_uncached_not_attempted": [],
    }
    for ticker in availability["missing_from_train_or_test"]:
        reason = reasons.get(ticker)
        if reason is None and ticker in unavailable:
            reason = REASON_NO_DATA
        if reason == REASON_PROVIDER_ERROR:
            split["missing_provider_error"].append(ticker)
        elif reason == REASON_NO_DATA:
            split["missing_no_data_at_source"].append(ticker)
        elif cache_path is not None and not (
            cache_path / f"{_safe_ticker_filename(ticker)}.csv"
        ).exists():
            split["missing_uncached_not_attempted"].append(ticker)
        else:
            split["missing_cached_insufficient_window"].append(ticker)
    availability.update(split)
    availability.update(
        {
            "n_missing_provider_error": len(split["missing_provider_error"]),
            "n_missing_no_data_at_source": len(split["missing_no_data_at_source"]),
            "n_missing_cached_insufficient_window": len(
                split["missing_cached_insufficient_window"]
            ),
            "n_missing_uncached_not_attempted": len(
                split["missing_uncached_not_attempted"]
            ),
        }
    )


def _availability(origin, universe, cache_path: Path = TICKERS_PATH) -> dict:
    """Data-presence check without producing any result values.

    Only cached tickers are handed to the loader: ``load_stock_data`` would
    otherwise batch-download every still-uncached universe member during the
    availability pass, outside the chunked/retried/classified download and
    beyond the ``--tickers`` allowlist (B-07).  An uncached ticker has no row
    in either frame, so it stays in ``missing_from_train_or_test`` exactly as
    if the provider had returned nothing.
    """
    from vangja.datasets import load_stock_data

    cached = [
        ticker
        for ticker in universe
        if (cache_path / f"{_safe_ticker_filename(ticker)}.csv").exists()
    ]
    stocks_train, stocks_test = load_stock_data(
        cached,
        split_date=origin,
        window_size=cfg.TARGET_WINDOW_DAYS,
        horizon_size=cfg.HORIZON_DAYS,
        cache_path=cache_path,
        interpolate=False,
    )
    counts = stocks_train.groupby("series").size()
    in_test = set(stocks_test["series"].unique())
    valid = sorted(
        [t for t in counts.index if counts[t] >= cfg.MIN_TRAIN_OBS and t in in_test]
    )
    return {
        "n_requested": len(set(universe)),
        "n_available_train_and_test": len(valid),
        "missing_from_train_or_test": sorted(set(universe) - set(valid)),
    }


if __name__ == "__main__":
    main()
