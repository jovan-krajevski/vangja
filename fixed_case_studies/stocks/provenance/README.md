# Stock data provenance record: 48 origins, 37 panel-missing tickers (B-07 / WS-R-015)

Task T-015, base `bc51dd5e2d89c3fde08444924968831bf203c8f2`.  This bundle is
additive evidence for the stock case study's data-availability record: it fixes
the fetch classification defect that turned a first yfinance failure into a
permanent cross-origin "unavailable" judgement, restores and digest-verifies
the frozen cache, and gives every one of the 37 tickers that the frozen
confirmation panel records as missing at some origin a final status with
evidence.  Of those 37, the 31 with no cached history were attempted; the 6
already present in the frozen cache are recorded as `cached`.

**The observed confirmation panel is not rescored.**  No forecast, metric,
aggregate or score is computed for any ticker here.  The corrected cache is for
a future, separately authorised run; the scored panel stays the frozen one
(`fixed_case_studies/confirmation/`, `PROGRESS.md` unchanged).

## 1. The defect and the fix

Before this task, `fixed_case_studies/stocks/01_fetch_data.py` kept one global
`unavailable` set across origins, added every ticker still uncached after the
retries (`unavailable.update(still_missing)`, line 204 at the base SHA), and
passed that set as `skip` to every later origin.  `download_universe` did not
distinguish a chunk that **raised** (rate limit / network / any exception from
`_download_stock_data`) from a chunk that **completed and wrote nothing**
(no data at the source).  One `YFRateLimitError` burst therefore made a ticker
permanently unavailable for all later origins, including origins where the
provider would have answered.

The fix classifies every ticker that was still uncached when a call starts:

* `recovered` - a cache file now exists (row count + first/last date recorded);
* `no_data_at_source` - the **last** attempt for that ticker completed without
  raising and wrote nothing; **only** these may enter the cross-origin skip set;
* `provider_error` - the **last** attempt raised; it is **not** returned to the
  caller's skip set and is retried at the next origin.

A caller-supplied `skip` keeps its meaning (an explicit no-data set is never
re-requested); `tests/test_fetch_data.py::test_download_universe_does_not_retry_known_missing_tickers`
passes unchanged.  Red-before at the base: `tests/test_fetch_data.py::test_provider_error_ticker_is_retried_at_next_origin`
fails on `(tmp_path / "AAA.csv").exists()` because origin B skips a ticker that
origin A rate-limited; the transcript is archived in
`.pi/artifacts/tasks/T-015/red_before_test_fetch_data.txt`.

## 2. Restored frozen cache (digest-verified)

The frozen tree was copied read-only from the T-012 worktree
(`.pi/state/worktrees/T-012/fixed_case_studies/stocks/data`) into
`fixed_case_studies/stocks/data` and re-hashed with the confirmation bundle's
recipe: sha256 over `\n`.join(f'{relpath} {sha256}' for sorted files), no
trailing newline.

| tree | files | bytes | digest |
|---|---|---|---|
| restored frozen (`fixed_case_studies/stocks/data`) | 614 | 565242193 | `177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5` |
| refetch seed at copy time | 614 | 565,242,193 | `177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5` |

The restored digest equals `fixed_case_studies/confirmation/MANIFEST.json:raw_artifacts.data`
(614 files / 565,242,193 B / `177107be...`).  The before/after per-file
comparison is archived: every one of the 614 pre-existing files is byte-identical
after the refetch (`changed=[]`, `added=[]`, `removed=[]` in
`.pi/artifacts/tasks/T-015/frozen_tree_before.json` vs `frozen_tree_after.json`),
and no pre-existing ticker file in the refetch seed changed either.

## 3. Additive refetch of the 37 panel-missing tickers

The refetch ran in a separate, gitignored tree seeded with the frozen files, so
the frozen tree stayed byte-identical.  A ticker already cached in the frozen
tree is not re-requested (the loader would only read the same file); the 6 such
tickers are recorded `cached` in the final status table below.  Command (also recorded in
`MANIFEST.json:fetch.command`):

```bash
uv run python fixed_case_studies/stocks/01_fetch_data.py --tickers AES AMTM ANSS ATVI AVB BK CMA CTLT CTRA DAY DFS DISH EA EQR FI FRC GEHC GEV HES HOLX IPG JNPR K KVUE MMC MRO PSKY PXD QRVO SBNY SEE SIVB SOLV TECH VLTO WBA WBD --cache-root .pi/artifacts/tasks/T-015/refetch/tickers --out-root .pi/artifacts/tasks/T-015/refetch --constituents-root .pi/artifacts/tasks/T-015/refetch/sp500_constituents --ticker-chunk-size 1 --ticker-sleep-seconds 12 --ticker-attempts 4
```

Result: **0 recovered of 37**.  Of the 37, 6
already had a cached history in the frozen tree (recorded as `cached` with row
counts and dates) and 31
had no cache file and were attempted: 31 ended
`no_data_at_source` and 0 `provider_error`.

**What `no_data_at_source` means here (operational definition).**  One symbol,
through the production loader path (`_download_stock_data`, fixed
1940-01-01 -> 2026-01-01 range), `--ticker-chunk-size 1`, 4 attempts at *the
first origin where the symbol is a universe member*, never retried after the
classification.  The yfinance call (yfinance 1.6.0) returned an
empty frame with a `Failed download` warning and wrote no cache file.  It is a
property of the provider snapshot, **not** evidence about the issuer:
16 of the 31 (AES, AVB, BK, CTRA, DAY, DFS, EA, EQR, FI, HES, IPG, JNPR, K, MMC, PSKY, WBA) are
ticker-level members of the universe at both 2013-01-01 and 2024-12-01.  Read
that as ticker-level, not issuer-level: the reconstruction maps current symbols
onto historical issuers (COG->CTRA, FISV->FI, VIA->PSKY, CDAY->DAY), so the
count mixes provider absence with symbol-rename reconstruction.

**Positive control (same snapshot, same code path, 3 requests).**  AAPL into an
empty cache root returned 11,355 rows and wrote a cache file; AVB returned 0
rows through the same production path, and 0 rows again with a clamped
2000-01-01 start.  The endpoint and the request range are therefore functional;
the empty responses are per-symbol.  Transcript:
`.pi/artifacts/tasks/T-015/positive_control/control.log`
(sha256 `9eb9ec1fc05b2db2b746e914c239eaad4ebe34b65e38d2144e050dc9b7453671`).

The corrected availability is unchanged (delta 0 on all 48 origins): the
first-failure skip was real, but on this provider snapshot it was not hiding
recoverable series.  A later snapshot that recovers any of the 31 would refute
this snapshot-bound statement and make adopting the corrected panel for an
observed result a protocol amendment.

Recovered and member of the 2024-12-01 universe: none.

### Per-ticker final status

| ticker | final status | evidence | provider message |
|---|---|---|---|
| AES | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_price_data |
| AMTM | cached | n_rows=319, first=2024-09-24, last=2025-12-31 | - |
| ANSS | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| ATVI | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| AVB | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| BK | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| CMA | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| CTLT | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| CTRA | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| DAY | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| DFS | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| DISH | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| EA | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| EQR | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| FI | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| FRC | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| GEHC | cached | n_rows=763, first=2022-12-15, last=2025-12-31 | - |
| GEV | cached | n_rows=443, first=2024-03-27, last=2025-12-31 | - |
| HES | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| HOLX | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| IPG | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_price_data |
| JNPR | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| K | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_price_data |
| KVUE | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| MMC | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| MRO | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| PSKY | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| PXD | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| QRVO | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| SBNY | cached | n_rows=346, first=2024-08-15, last=2025-12-31 | - |
| SEE | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |
| SIVB | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| SOLV | cached | n_rows=444, first=2024-03-26, last=2025-12-31 | - |
| TECH | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_price_data |
| VLTO | cached | n_rows=563, first=2023-10-04, last=2025-12-31 | - |
| WBA | no_data_at_source | attempts=4, last_error_type=none | possibly_delisted_no_timezone |
| WBD | no_data_at_source | attempts=4, last_error_type=none | data_does_not_exist_for_range |

`outcomes.csv` gives one row per (origin, ticker) for every ticker that was
still uncached, with `attempts`, `last_error_type`, `first_date`, `last_date`,
`n_rows`, `provider_message` and `reason` in
{cached, recovered, no_data_at_source, provider_error}.  A ticker carried as
no-data from an earlier origin has `attempts=0`; a ticker whose last attempt
raised has `provider_error` with the exception class.  The committed CSV adds
the 6 `cached` rows (one per already-cached ticker, at the
first origin where it is a universe member) and the provider-message class
parsed from the archived transcript, so the classification is auditable from
the committed file even though the transcript and cache are gitignored.

`status` is cache-level: `available` when a cache file exists (reason
`cached`/`recovered`), `missing` otherwise.  It is not the frozen presence
verdict: a cached ticker can still be absent at an origin under the presence
rule (SBNY at 2023-01-01 is `cached` in the final-status table and
`cached_insufficient_window` in `availability_48.csv`).

## 4. Availability for all 48 origins

`availability_48.csv` has one row per origin (24 development + 24 frozen
confirmation origins).  `*_frozen` reproduces the frozen
`fixed_case_studies/stocks/data/availability.csv`; `*_corrected` is recomputed
on the refetch cache.  For the 24 confirmation origins the frozen
`n_available` reproduces `fixed_case_studies/confirmation/MANIFEST.json:availability.per_origin`
exactly (471-479
of 503-504).

| stage | n_available frozen (min-max) | n_available corrected (min-max) | unscored share frozen | unscored share corrected | sum(delta) |
|---|---|---|---|---|---|
| development (24) | 363-379 | 363-379 | 25.10%-28.40% | 25.10%-28.40% | 0 |
| confirmation (24) | 471-479 | 471-479 | 4.77%-6.36% | 4.77%-6.36% | 0 |

The corrected run splits each origin's `missing_from_train_or_test` by reason
(`provider_error`, `no_data_at_source`, `cached_insufficient_window`,
`uncached_not_attempted`) and never reports `unknown`.  `no_data_at_source` is
further split into `*_measured_here` (attempts>0 at that origin) and
`*_carried` (the cross-origin skip set, attempts=0): at 2024-12-01 all
23
no-data rows are carried from earlier origins; only 2013-01-01, 2023-01-01 and
2023-09-01 measured any of the 31.  Development origins additionally carry
94-106
`uncached_not_attempted` tickers per origin (18.6%-20.9% of the 505-507-name
universe) that are outside the recorded 37: the refetch is deliberately
bounded to the 37, so the development unscored share (25.10%-28.40%) is **not**
explained by this bundle and those tickers are not classified as no-data.
Part of that share is current-symbol membership (COG->CTRA, FISV->FI, VIA->PSKY,
CDAY->DAY), so it mixes provider absence with symbol-rename reconstruction.

## 5. Protocol fence

* The observed confirmation panel is **not** rescored; no cell was re-run.
* No fit, study stage, confirmation stage or pipeline scoring command was run.
* `fixed_case_studies/confirmation/`, `PROGRESS.md`,
  `fixed_case_studies/stocks/config.py`, `fixed_case_studies/protocol/`,
  `paper/`, `Vangja-project/` and `AGENTS.md` are untouched.
* The universe rule (`members_at_origin`), `MIN_TRAIN_OBS=50`, the metric,
  splits, exclusions, origins, seeds and weights are unchanged.
* The corrected cache cannot select a configuration: no configuration was
  evaluated on it, and no recovered ticker appears in any result/units/
  aggregate/paired CSV.

## 6. Exact commands

```bash
# 1. restore the frozen cache and verify the recipe
cp -a .pi/state/worktrees/T-012/fixed_case_studies/stocks/data/. \
      fixed_case_studies/stocks/data
uv run python .pi/artifacts/tasks/T-015/snapshot_tree.py \
      fixed_case_studies/stocks/data .pi/artifacts/tasks/T-015/frozen_tree_before.json

# 2. seed the additive refetch tree (frozen files; the frozen tree is not written)
mkdir -p .pi/artifacts/tasks/T-015/refetch
cp -a fixed_case_studies/stocks/data/. .pi/artifacts/tasks/T-015/refetch/

# 3. bounded refetch: exactly the 37 recorded tickers, chunk 1, 12 s sleep, 4 attempts
uv run python fixed_case_studies/stocks/01_fetch_data.py --tickers AES AMTM ANSS ATVI AVB BK CMA CTLT CTRA DAY DFS DISH EA EQR FI FRC GEHC GEV HES HOLX IPG JNPR K KVUE MMC MRO PSKY PXD QRVO SBNY SEE SIVB SOLV TECH VLTO WBA WBD --cache-root .pi/artifacts/tasks/T-015/refetch/tickers --out-root .pi/artifacts/tasks/T-015/refetch --constituents-root .pi/artifacts/tasks/T-015/refetch/sp500_constituents --ticker-chunk-size 1 --ticker-sleep-seconds 12 --ticker-attempts 4

# 4. build this bundle and verify it
uv run python .pi/artifacts/tasks/T-015/build_provenance.py
sha256sum -c fixed_case_studies/stocks/provenance/SHA256SUMS
```

The fetch transcript is archived at `.pi/artifacts/tasks/T-015/refetch_fetch.log`
(sha256 `02ee315335a094f708f4a99cd8d6e7cf212f86398f06898ef2c9704dfbadf355`).

## 7. Verification

* `sha256sum -c fixed_case_studies/stocks/provenance/SHA256SUMS`: all OK.
* `check_sidecars.py --root fixed_case_studies/stocks/data/tickers`:
  PASS 562/562 verified, 0 error(s) (the sidecar lives in `data/`, is
  gitignored, and its keys are ticker filenames relative to `tickers/`).
* `universe_sha256.json` records all 48 `data/universe/universe_<origin>.csv`
  hashes; the 24 confirmation hashes match
  `fixed_case_studies/confirmation/MANIFEST.json:universe_sha256` and the
  refetch run regenerated all 48 universe files byte-identically.
* `CONFIRMATION_ORIGINS.csv` sha256
  `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0` (matches the frozen protocol).
* Frozen Wikipedia revision `oldid=1306326561` (`src/vangja/datasets/stocks.py:25`).
* The frozen ticker sidecar digest is recorded in `MANIFEST.json:sidecars`;
  the universe files are **not** covered by the ticker sidecar, which is why
  this bundle carries `universe_sha256.json` for them.

## 8. Limitations and residual uncertainty

* The provider snapshot is what it is: the 31 uncached tickers returned no
  rows, so the frozen panel's ~5-6% unscored share is unchanged and the bias
  direction remains untestable.  This bundle establishes each ticker's final
  status on this snapshot, not that the missing tickers would have changed any
  result.  A soft rate limit that returns an empty frame is indistinguishable
  from genuine absence at the yfinance layer; the positive control bounds that
  risk for a known-good symbol, not for each of the 31.
* Falsifier: re-run the recorded command on a later provider snapshot.  If any
  of the 31 yields a cache file, the snapshot-bound sentence is refuted, the
  corrected availability delta becomes non-zero, and adopting the corrected
  panel for any observed result would be a protocol amendment (not this task).
* Six of the 37 already had a cached history.  Their absence at specific
  origins is the frozen presence rule (fewer than 50 trading days in the
  91-day window, or no row in the 365-day horizon), not a failed fetch: AMTM,
  GEHC, GEV, SOLV and VLTO list mid-sample, and the cached SBNY series starts
  2024-08-15 (the ticker was reassigned after Signature Bank failed in 2023),
  so it never covers a 2023-2024 origin where SBNY is a member.  They are
  recorded as `cached` with row counts and dates, never as recovered.
* The raw price data, the refetch tree and the fetch transcript are gitignored
  (B-11): a clone can verify this bundle's hashes, outcomes and availability,
  and can recompute `universe_sha256.json`, but cannot re-download or re-fit
  from the repository alone.  The generator script is local evidence under
  `.pi/artifacts/tasks/T-015/`, not part of the bundle.
* No data file is committed here; only hashes, outcomes and the availability
  record.
