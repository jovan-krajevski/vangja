# Stocks confirmation — results

Stage **confirmation** only. Development and confirmation are never pooled: the
development rows below are the frozen reference, reproduced from the staged
T-009 units, not a second look at the data.

Provenance for every number: `MANIFEST.json` (+ its `SHA256SUMS`),
`aggregate_by_config.csv`, `summary_by_config.csv`,
`paired_confirmation*.json`, `cells.csv`, `failures_by_cell.csv`. Metric:
**median Relative MAE vs persistence** across target × origin units; `< 1` beats
persistence. The aggregation, exclusion rule and bootstrap are the frozen ones
(`fixed_case_studies/common.py`).

## Headline

**On the frozen 2023-2024 confirmation universes the selected configuration does
not beat persistence and is not the best of the four pre-registered
configurations.** `seasonal_reg_on` scores a median Relative MAE of **1.553**
(n = 11 421 units, 16 % below 1); `target_only` — the arm that removes pooling
*and* transfer together — scores **1.334**; the best classical baseline
(`arima_111`) scores **0.999**. Pair 0 — transfer *plus* partial pooling *plus*
the seasonal cap — beats hierarchical-only pooling (`no_transfer` 2.873), and its
sign is stable (every origin block, 22 of the 24 origins). The clean
single-factor transfer contrast is pair 1, and there transfer loses:
`transfer_only` 2.207 is worse than `target_only` 1.334 (every block, 21 of 24
origins). The intervals below are descriptive, not nominal-coverage CIs — see
the bootstrap caveat.

No configuration is selected on this evidence. `seasonal_reg_on` remains the
frozen primary model by D-012; the confirmation result is reported as measured,
including the fact that it is worse than `target_only` on this horizon. The
stage is **not** a like-for-like reproduction of the development ordering: the
development cells used ADVI sources, these use NUTS (see limitations).

## Per-configuration confirmation table

| configuration | median | IQR | units | share < 1 | failed cells | failures | role |
|---|---:|---|---:|---:|---:|---:|---|
| `target_only` | 1.334 | 1.033 – 1.882 | 11 421 | 22 % | 0 | 0 | pre-registered pair 1 (arm 1: no transfer, individual pooling) |
| `seasonal_reg_on` | **1.553** | 1.151 – 2.222 | 11 421 | 16 % | 0 | 0 | **primary/selected** (D-012 D-1=1a) |
| `transfer_only` | 2.207 | 1.374 – 3.521 | 11 421 | 12 % | 0 | 0 | pre-registered pair 1 (arm 2: transfer prior, individual pooling) |
| `no_transfer` | 2.873 | 1.978 – 4.557 | 11 421 | 4 % | 0 | 0 | pre-registered pair 0 baseline (hierarchical pooling, no transfer) |

Source: `aggregate_by_config.csv` rows `stage=confirmation`; unit counts and
medians per cell are in `cells.csv`.

## Classical baselines on the same units

The eleven classical baselines and the four vangja configurations are in
`aggregate_by_config.csv`. Best per stage:

| stage | best baseline | median | selected config | median |
|---|---|---:|---|---:|
| confirmation | `arima_111` | 0.9994 | `seasonal_reg_on` | 1.5535 |
| development | `hw_da_5` | 0.9988 | `seasonal_reg_on` | 1.2511 |

Nine of the eleven confirmation baselines sit at 0.999–1.068 (`persistence` is
1.000 by construction); the two exceptions are `drift` 1.583 and `hw_aa_5` 1.823.
So `target_only` (1.334) and `seasonal_reg_on` (1.553) beat those two baselines
and lose to the other nine; `transfer_only` (2.207) and `no_transfer` (2.873)
lose to all eleven. `seasonal_reg_on` is 55 % worse than `arima_111`
(1.553 vs 0.999).

## Paired comparisons (both pre-registered pairs)

Per-target × origin paired differences with the two-way block bootstrap
(2 000 iterations, series × origin-block resampling, seed 0 — the frozen
implementation in `common.paired_transfer_comparison`). The columns are
**descriptive intervals**, not nominal 95 % CIs: the frozen bootstrap draws
units/blocks with replacement and then *subsets* with `isin`, so duplicate draws
collapse (an ≈63 % unique subsample, understating the spread) and there are only
four half-year blocks whose 365-day horizons overlap (`common.py:597-629`). The
`n_paired` units are dependent (≈476 series × 24 overlapping origins).

| pair | median paired diff | descriptive 95 % interval | replicates with diff < 0 | units where transfer better | n paired |
|---|---:|---|---:|---:|---:|
| 0: `seasonal_reg_on` − `no_transfer` | −1.196 | [−1.270, −1.124] | 1.00 | 91.0 % | 11 421 |
| 1: `transfer_only` − `target_only` | +0.717 | [0.530, 0.918] | 0.00 | 20.6 % | 11 421 |

Source: `paired_confirmation.json` (pair 0, historical schema), and
`paired_confirmation__transfer_only__target_only.json` (pair 1, same schema).
The per-unit rows behind them are `paired_confirmation*.csv`; `n_paired_units`
equals the inner join of the two configurations' scored units (11 421).

Sign stability (from the per-unit `paired_confirmation*.csv`): pair 0 block
medians are negative in all four blocks (−1.284, −1.114, −1.167, −1.234) and 22
of 24 origins; pair 1 block medians are positive in all four (+0.882, +0.312,
+0.938, +0.820) and 21 of 24 origins.

Reading: transfer beats hierarchical-only pooling (pair 0) on this horizon, but
the transfer arm loses to the no-transfer, no-pooling arm (pair 1). The two
transfer arms are not the same treatment: `seasonal_reg_on` also enables the
seasonal amplitude cap (`fs_loss_factor = 1.0`), `transfer_only` does not, so
pair 0 versus pair 1 is **not** an identified interaction between transfer and
pooling — it confounds pooling with the cap. `stocks/config.py`'s description of
`transfer_only` as the "pure effect of the informed prior" (line 103) is not
literally true and is frozen here, unedited.

## Development reference (frozen, reproduced — not re-scored)

| configuration | development median | confirmation median |
|---|---:|---:|
| `seasonal_reg_on` (**selected**) | 1.2511 | 1.5535 |
| `tight_fs_shrinkage` | 1.2005 | — (not in the D-012 set) |
| `main` (`fs_loss_factor 0`, ablation) | 1.2548 | — (not in the D-012 set) |
| `transfer_only` | 1.2260 | 2.2071 |
| `target_only` | 1.3049 | 1.3340 |
| `no_transfer` | 2.9369 | 2.8728 |
| best baseline `hw_da_5` | 0.9988 | (1.0021 on confirmation) |

The three development values quoted in the task (`seasonal_reg_on` 1.2511,
`tight_fs_shrinkage` 1.2005, `main` 1.2548) are reproduced exactly from the
staged T-009 `units_*.csv`, not from a development re-run: the verification
transcript compares them at full float precision. Development and confirmation
are never pooled in any number above.

## Accounting

- **Cells:** 96/96 manifest+units pairs (24 frozen origins × 4 configurations),
  all `stage="confirmation"`, `source_method="nuts"`, seed =
  `42 + 100·origin_index + config_index`, commit `a08c513`.
- **Source fits:** 24 NUTS fits, one per origin, shared by that origin's four
  configurations through the source cache (`source_cache/`).
- **Failures:** 0. `failures_by_cell.csv` is header-only; every cell's
  `n_failures` in `cells.csv` is 0; no fit was retried.
- **Exclusions:** 0 units (`n_excluded` column); the frozen persistence-MAE
  epsilon and presence rules excluded nothing beyond the availability gaps below.
- **Availability:** 0 origins unavailable, `availability_gaps.json` absent; per
  origin 471–479 of 503 members (504 at one origin) were scored (94–95 %). 37
  distinct tickers have no cached history; 28 of them are members of the
  2024-12-01 universe and 22 are missing at **all 24** origins
  (`MANIFEST.json:availability`). That pattern is not a pure delisting effect:
  the fetch transcripts show yfinance rate-limit errors in the chunked pass
  (`.pi/artifacts/tasks/T-012/fetch2-transcript.txt`, sha256 in
  `MANIFEST.json:raw_artifacts.fetch_transcripts.second_pass`), and
  `01_fetch_data.py:204` treats a first observed failure as permanently
  unavailable for the later origins (`unavailable.update`). Whether those symbols are genuinely absent or the fetch was
  defectively incomplete is unresolved and routed to **B-07**; the scored panel
  is the frozen, recorded one and no cell was re-run.
- **Units per configuration:** 11 421 (= Σ per-origin available members).

## Timings (measured, this run)

| stage | wall clock | notes |
|---|---:|---|
| fetch (D-3, prerequisite) | 910 s + 2 606 s | 157 new ticker CSVs cached (405 → 562); 24/24 universes written |
| confirmation | 5 297 s | 96 cells; mean 55.2 s/cell, median 60.4 s, **max 123.3 s** (longest inter-cell gap) |
| baselines_confirmation | 6 972 s | 24 origins, 11 baselines each |
| report_confirmation | 34.7 s | writes `aggregate_by_config.csv` + both paired pairs |
| leaderboard_confirmation | 2.8 s | regenerates `PROGRESS.md` |
| whole invocation | 12 307 s (3 h 25 min) | `03:11:02` → `06:36:09` on 2026-12-08, exit 0 |

## Limitations and disclosures

- **Single seed per cell** (frozen design). No seed-averaging for the stocks
  confirmation; the paired bootstrap resamples units, not fits. A different seed
  would move each cell's median; the direction of the two paired comparisons is
  not established as seed-independent by this run.
- **2023-2024 regime and panel composition.** The universes are 8-11 years
  after the development universes, with a different volatility regime and a
  different composition. Coverage also differs sharply: development kept
  363–379 of 505–507 members per origin (72–75 %), confirmation 471–479 of
  503–504 (94–95 %), so partial pooling runs over ≈370 versus ≈476 series.
- **Source-method confounder.** The development cells used **ADVI** sources
  (all 192 staged development manifests record `source_method: "advi"`); the
  confirmation cells use **NUTS** sources (`03_run_confirmation.py` default,
  every confirmation manifest `nuts`). Only the two transfer arms consume the
  source posterior; between stages they moved +0.302 (`seasonal_reg_on`) and
  +0.981 (`transfer_only`), while the source-independent arms moved +0.029
  (`target_only`) and −0.064 (`no_transfer`). The stage comparison therefore
  confounds regime, panel and source method: this run does **not** establish
  whether the development ordering reproduces.
- **Provider gaps.** 37 distinct tickers have no cached history: AES, AMTM,
  ANSS, ATVI, AVB, BK, CMA, CTLT, CTRA, DAY, DFS, DISH, EA, EQR, FI, FRC,
  GEHC, GEV, HES, HOLX, IPG, JNPR, K, KVUE, MMC, MRO, PSKY, PXD, QRVO, SBNY,
  SEE, SIVB, SOLV, TECH, VLTO, WBA, WBD. Development lost the same *class* but
  a larger share (363–379 of 505–507 members, 72–75 %, partly delisted members);
  its missing set is recorded the same way and has the same fetch-side
  ambiguity, which is why the B-07 routing covers both stages. Nothing is
  dropped silently.
- **NUTS source diagnostics.** All 24 source fits are under-mixed: per fit, max
  R-hat 1.074–1.459, min ESS_bulk 4.35–37.7, 974–992 of 2×500 draws hitting the
  max tree depth, 0 divergences (`MANIFEST.json:source_fits`; 2 chains, 500
  tune + 500 draws). The frozen mechanism passes the posterior moment summary
  into the target prior, so what is measured is the accuracy achieved *with
  those priors*; neither the location nor the scale of the transfer prior is
  established by these fits. The mechanism is T-009's; the source method is
  NUTS only in confirmation (see the confounder above).
- **Uninterpretable `mean` column.** `aggregate_by_config.csv` keeps the frozen
  `mean` summary, but it is dominated by pathological units (`arima_111` mean
  2.1e15, development `arima_best` 5.6e18). The primary metric is the median;
  the mean column carries no information and no claim uses it.
- **B-11 provenance.** Raw forecasts/posteriors are gitignored: 6.41 GB of
  confirmation forecasts + 1.37 GB of baseline forecasts + 13 MB of source
  pickles (7.82 GB with the 97 baseline manifests). The per-cell units,
  manifests and summaries also exist only in the gitignored results tree
  (present on disk in the task worktree, never committed); the committed bundle carries
  the derived CSVs. `MANIFEST.json:raw_artifacts` digests what exists locally.
