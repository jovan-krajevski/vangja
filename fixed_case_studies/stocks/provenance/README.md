# Stock data provenance for every origin (B-07 / WS-R-015)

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
* `no_data_at_source` - at least one chunk for that ticker completed without
  raising and wrote nothing; **only** these may enter the cross-origin skip set;
* `provider_error` - every chunk that contained it raised; it is **not**
  returned to the caller's skip set and is retried at the next origin.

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
already had a cached history in the frozen tree (recorded as `cached` with
row counts and dates) and 31
had no cache file and were attempted: 31 ended
`no_data_at_source` (the provider answered the chunk and wrote no rows) and
0 ended as `provider_error`.  The yfinance endpoint
(1.6.0, frozen Wikipedia universe) returned no price rows for
the 31 uncached symbols at every attempted origin, so the corrected
availability is unchanged: the first-failure skip was real, but on this
provider snapshot it was not hiding recoverable series.

Recovered and member of the 2024-12-01 universe: none.

### Per-ticker final status

| ticker | final status | evidence |
|---|---|---|
| AES | no_data_at_source | attempts=4, last_error_type=none |
| AMTM | cached | n_rows=319, first=2024-09-24, last=2025-12-31 |
| ANSS | no_data_at_source | attempts=4, last_error_type=none |
| ATVI | no_data_at_source | attempts=4, last_error_type=none |
| AVB | no_data_at_source | attempts=4, last_error_type=none |
| BK | no_data_at_source | attempts=4, last_error_type=none |
| CMA | no_data_at_source | attempts=4, last_error_type=none |
| CTLT | no_data_at_source | attempts=4, last_error_type=none |
| CTRA | no_data_at_source | attempts=4, last_error_type=none |
| DAY | no_data_at_source | attempts=4, last_error_type=none |
| DFS | no_data_at_source | attempts=4, last_error_type=none |
| DISH | no_data_at_source | attempts=4, last_error_type=none |
| EA | no_data_at_source | attempts=4, last_error_type=none |
| EQR | no_data_at_source | attempts=4, last_error_type=none |
| FI | no_data_at_source | attempts=4, last_error_type=none |
| FRC | no_data_at_source | attempts=4, last_error_type=none |
| GEHC | cached | n_rows=763, first=2022-12-15, last=2025-12-31 |
| GEV | cached | n_rows=443, first=2024-03-27, last=2025-12-31 |
| HES | no_data_at_source | attempts=4, last_error_type=none |
| HOLX | no_data_at_source | attempts=4, last_error_type=none |
| IPG | no_data_at_source | attempts=4, last_error_type=none |
| JNPR | no_data_at_source | attempts=4, last_error_type=none |
| K | no_data_at_source | attempts=4, last_error_type=none |
| KVUE | no_data_at_source | attempts=4, last_error_type=none |
| MMC | no_data_at_source | attempts=4, last_error_type=none |
| MRO | no_data_at_source | attempts=4, last_error_type=none |
| PSKY | no_data_at_source | attempts=4, last_error_type=none |
| PXD | no_data_at_source | attempts=4, last_error_type=none |
| QRVO | no_data_at_source | attempts=4, last_error_type=none |
| SBNY | cached | n_rows=346, first=2024-08-15, last=2025-12-31 |
| SEE | no_data_at_source | attempts=4, last_error_type=none |
| SIVB | no_data_at_source | attempts=4, last_error_type=none |
| SOLV | cached | n_rows=444, first=2024-03-26, last=2025-12-31 |
| TECH | no_data_at_source | attempts=4, last_error_type=none |
| VLTO | cached | n_rows=563, first=2023-10-04, last=2025-12-31 |
| WBA | no_data_at_source | attempts=4, last_error_type=none |
| WBD | no_data_at_source | attempts=4, last_error_type=none |

`outcomes.csv` gives one row per (origin, ticker) for every ticker that was
still uncached, with `attempts`, `last_error_type`, `first_date`, `last_date`,
`n_rows` and `reason` in {cached, recovered, no_data_at_source, provider_error}.
A ticker carried as no-data from an earlier origin has `attempts=0`; a ticker
whose chunk raised at one origin has `provider_error` with the exception class.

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
`uncached_not_attempted`) and never reports `unknown`.  Development origins
carry `uncached_not_attempted` tickers that are outside the recorded 37: the
refetch is deliberately bounded to the 37 and their absence is unchanged from
the frozen record.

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
  direction remains untestable.  This bundle establishes **why** each ticker is
  missing, not that the missing tickers would have changed any result.
* Six of the 37 already had a cached history.  Their absence at specific
  origins is the frozen presence rule (fewer than 50 trading days in the
  91-day window, or no row in the 365-day horizon), not a failed fetch: AMTM,
  GEHC, GEV, SOLV and VLTO list mid-sample, and the cached SBNY series starts
  2024-08-15 (the ticker was reassigned after Signature Bank failed in 2023),
  so it never covers a 2023-2024 origin where SBNY is a member.  They are
  recorded as `cached` with row counts and dates, never as recovered.
* The raw price data and the refetch tree are gitignored (B-11): a clone can
  verify this bundle's hashes and re-run the classification, but cannot re-fit
  from the repository alone.
* No data file is committed here; only hashes, outcomes and the availability
  record.
