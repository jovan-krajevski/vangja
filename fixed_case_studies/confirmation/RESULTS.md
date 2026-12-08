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
(n = 11 421 units, 16 % below 1); `target_only`, its own
no-transfer/no-pooling ablation, scores **1.334**; the best classical baseline
(`arima_111`) scores **0.999**. The transfer prior
still helps against hierarchical-only pooling (`no_transfer` 2.873): pair 0 is
negative and its bootstrap CI excludes zero. Pair 1 goes the other way:
`transfer_only` 2.207 is worse than `target_only` 1.334, CI entirely positive.

No configuration is selected on this evidence. `seasonal_reg_on` remains the
frozen primary model by D-012; the confirmation result is reported as measured,
including the fact that it is worse than its ablation on this horizon.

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

The confirmation baselines all sit at 0.999–1.068; `persistence` is 1.000 by
construction. Every one of the four vangja configurations is above every one of
the eleven classical baselines on this stage; `seasonal_reg_on` is 55 % worse than
`arima_111` (1.553 vs 0.999).

## Paired comparisons (both pre-registered pairs)

Per-target × origin paired differences with the two-way block bootstrap
(2 000 iterations, series × origin-block resampling, seed 0 — the frozen
implementation in `common.paired_transfer_comparison`).

| pair | median paired diff | 95 % CI | bootstrap P(diff < 0) | units where transfer better | n paired |
|---|---:|---|---:|---:|---:|
| 0: `seasonal_reg_on` − `no_transfer` | −1.196 | [−1.270, −1.124] | 1.00 | 91.0 % | 11 421 |
| 1: `transfer_only` − `target_only` | +0.717 | [0.530, 0.918] | 0.00 | 20.6 % | 11 421 |

Source: `paired_confirmation.json` (pair 0, historical schema), and
`paired_confirmation__transfer_only__target_only.json` (pair 1, same schema).
The per-unit rows behind them are `paired_confirmation*.csv`; `n_paired_units`
equals the inner join of the two configurations' scored units (11 421).

Reading: transfer beats hierarchical-only pooling (pair 0) on this horizon, but
the transfer arm loses to the no-transfer, no-pooling arm (pair 1); the
selected configuration's advantage over `no_transfer` coexists with both being
far worse than every classical baseline.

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
  origin 471–479 of 503 members (504 at one origin) were available; 37
  distinct tickers are missing at the provider (delisted, renamed or
  2023-2024 spin-offs), recorded per origin in `MANIFEST.json:availability`.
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
- **2023-2024 regime.** The universes are 8-11 years after the development
  universes, with different composition (e.g. no SIVB/FRC after 2023) and a
  different volatility regime. The development medians above should not be read
  as a prediction of these numbers, nor these as a refutation of the development
  ordering.
- **Provider gaps.** 37 distinct tickers have no cached history: AES, AMTM,
  ANSS, ATVI, AVB, BK, CMA, CTLT, CTRA, DAY, DFS, DISH, EA, EQR, FI, FRC,
  GEHC, GEV, HES, HOLX, IPG, JNPR, K, KVUE, MMC, MRO, PSKY, PXD, QRVO, SBNY,
  SEE, SIVB, SOLV, TECH, VLTO, WBA, WBD. The same loader/window excluded the
  same class in development (363–379 of 507 members per 2013-2014 origin);
  nothing is dropped silently.
- **NUTS source diagnostics.** The 24 source fits are under-mixed on several
  parameters (worst fit: max R-hat 1.459, min ESS_bulk 4.35, tree-depth
  saturation; `MANIFEST.json:source_fits`); the
  frozen mechanism passes the posterior mean/sd to the target prior, so the
  transfer strength is measured, but its uncertainty is not trustworthy. This is
  the T-009 design, unchanged here and disclosed for the paper.
- **B-11 provenance.** Raw forecasts/posteriors (7.3 GB in this stage family)
  are gitignored; only units, manifests and summaries are committed or staged.
  `MANIFEST.json:raw_artifacts` hashes what exists locally.
