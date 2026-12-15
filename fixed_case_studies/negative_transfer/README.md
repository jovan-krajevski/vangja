# Negative-transfer regimes — frozen confirmation finalist pairs (T-032 / PLAN P1-6)

**Post-hoc descriptive analysis of already-observed frozen confirmation
outcomes (observed at T-012); definitions fixed before this task's
computation. No new fit, refit, re-scoring, selection or ranking.**

MANIFEST.json sha256: `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3`. Every number below is
recomputable from the committed CSV tables in this directory and cites its
source file; MANIFEST.json records their digests and the code/design/input
provenance. MANIFEST.json hashes the tables and not this README (this README
cites the MANIFEST sha); SHA256SUMS covers every file including this README
and MANIFEST.json; --check verifies the fixed point.

## Reproduce and verify

```bash
uv run python fixed_case_studies/stocks/11_negative_transfer.py --plan
uv run python fixed_case_studies/stocks/11_negative_transfer.py --build
uv run python fixed_case_studies/stocks/11_negative_transfer.py --check
```

`--plan` computes no regime result and writes a deterministic plan JSON +
plan manifest. `--build`/`--collect` recomputes all tables from the committed
frozen paired CSVs/JSONs, cells.csv, origins and registry after verifying
their sha256 and the DESIGN sidecar; it writes this thin bundle only (no raw
paired CSV/payload copy, no results tree, no network, no sampler, no fit).
`--check` re-verifies the design sidecar, frozen inputs, accounting/partition
joins, byte-identical table recomputation, definitions and MANIFEST/SHA256SUMS
fixed point, naming the row/cell on mismatch.

## What was run

- **Design:** post-hoc descriptive pre-declared outcome-blind regime rules,
  DESIGN.md sha256 `40e01a9bc904b0c5802d7d09675157f17cc980e867e2867225fb8b2a36964ed0` (committed before any regime table).
- **Pairs (fixed to `config.py:254-257` FINALIST_PAIRS):**
  `pair_0` = `seasonal_reg_on` (transfer) vs `no_transfer` (comparator);
  `pair_1` = `transfer_only` (transfer) vs `target_only` (comparator).
- **Inputs (read-only, sha256-verified):** committed
  `confirmation/paired_confirmation*.csv` (11,421 rows each; 498 series, 24
  origins, 4 half-year origin blocks), the two committed paired JSONs,
  `confirmation/cells.csv` (96 cells, 471-479 units per origin), frozen
  confirmation origins and frozen `stocks/config.py`.
- **Accounting:** 11,421 paired units per pair kept, 0 excluded, 0 dropped,
  0 ties, 0 duplicate keys, 0 missing values, 0 context rows; the joined
  rates reproduce both sealed JSONs to <=1e-12 (`summary_by_pair.csv`,
  `accounting.csv`). No raw paired CSV or payload is committed.
- **Failed rows:** 0; `failures.csv` is header-only.
- **Seeds:** none drawn or consumed (`MANIFEST.json` `seeds.used=false`,
  `base_seed=null`); deterministic offline aggregation only.
- **No new fit/refit/sampler, no data fetch, no network, no GPU/HPC, no
  experiment queue, no results tree, no frozen-file edit, no paper/** or
  CLAIMS.json edit.**

## Observed rates (source: `summary_by_pair.csv`)

| pair | transfer vs comparator | n units | n series | n origins | negative-transfer rate (diff>0) | transfer better (diff<0) | ties | transfer median Rel-MAE | comparator median Rel-MAE | diff median | diff mean (tail-sensitive) | diff Q25-Q75 (IQR) | sealed JSON n / rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `pair_0` | `seasonal_reg_on` vs `no_transfer` | 11421 | 498 | 24 | 0.089572 | 0.910428 | 0 | 1.5535 | 2.8728 | -1.1957 | -1.9767 | -2.3310 to -0.5378 (IQR 1.7932) | 11421 / 0.089572 |
| `pair_1` | `transfer_only` vs `target_only` | 11421 | 498 | 24 | 0.793976 | 0.206024 | 0 | 2.2071 | 1.3340 | 0.7168 | 1.1020 | 0.0918 to 1.6864 (IQR 1.5946) | 11421 / 0.793976 |

`summary_by_pair.csv` also records the absolute differences between
recomputed and sealed JSON `n_paired_units`, `negative_transfer_rate`,
`prop_units_transfer_better` and `median_paired_diff` (all <= `1e-12`; raw
`diff_median` is distinct from the frozen bootstrap JSON `median_diff`, which
is not recomputed or claimed). `n_negative_transfer + n_transfer_better +
n_ties = n_units` in every row; ties are neither negative nor better.

## Observed regimes (source: `regime_summary.csv`)

Three post-hoc outcome-blind dimensions fixed in DESIGN.md before this task's
computation: `origin_block` (4 frozen blocks), `coverage_stratum` (from
committed `cells.csv` per-origin n_units; even-n median 476 -> 11
`below_median` vs 13 `at_or_above_median` origins, origins at 476 group
above), and `high_weight_subgroup` (frozen 12-ticker HIGH_WEIGHT_STOCKS vs
complement).

| pair | dimension | level | n units | n origins | n series | negative-transfer rate | transfer better | diff median | diff Q25-Q75 | transfer median Rel-MAE | comparator median Rel-MAE |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `pair_0` | `origin_block` | `2023-H1` | 2838 | 6 | 477 | 0.027484 | 0.972516 | -1.2840 | -2.3632 to -0.6342 | 1.4741 | 2.8092 |
| `pair_0` | `origin_block` | `2023-H2` | 2852 | 6 | 480 | 0.017882 | 0.982118 | -1.1137 | -2.0728 to -0.5550 | 1.4660 | 2.6379 |
| `pair_0` | `origin_block` | `2024-H1` | 2859 | 6 | 480 | 0.174187 | 0.825813 | -1.1668 | -2.5155 to -0.4347 | 1.5627 | 2.9418 |
| `pair_0` | `origin_block` | `2024-H2` | 2872 | 6 | 483 | 0.137883 | 0.862117 | -1.2337 | -2.3670 to -0.4784 | 1.7695 | 3.1941 |
| `pair_0` | `coverage_stratum` | `below_median` | 5213 | 11 | 488 | 0.024362 | 0.975638 | -1.2157 | -2.3385 to -0.5810 | 1.4272 | 2.6942 |
| `pair_0` | `coverage_stratum` | `at_or_above_median` | 6208 | 13 | 496 | 0.144330 | 0.855670 | -1.1756 | -2.3198 to -0.4784 | 1.6982 | 3.0331 |
| `pair_0` | `high_weight_subgroup` | `high_weight` | 288 | 24 | 12 | 0.059028 | 0.940972 | -0.8439 | -1.9124 to -0.3806 | 1.7245 | 2.6215 |
| `pair_0` | `high_weight_subgroup` | `other` | 11133 | 24 | 486 | 0.090362 | 0.909638 | -1.2061 | -2.3426 to -0.5422 | 1.5493 | 2.8800 |
| `pair_1` | `origin_block` | `2023-H1` | 2838 | 6 | 477 | 0.866103 | 0.133897 | 0.8824 | 0.2523 to 1.9226 | 2.4351 | 1.3493 |
| `pair_1` | `origin_block` | `2023-H2` | 2852 | 6 | 480 | 0.707223 | 0.292777 | 0.3124 | -0.0494 to 0.9977 | 1.5800 | 1.1792 |
| `pair_1` | `origin_block` | `2024-H1` | 2859 | 6 | 480 | 0.835957 | 0.164043 | 0.9382 | 0.2590 to 2.1202 | 2.5750 | 1.4406 |
| `pair_1` | `origin_block` | `2024-H2` | 2872 | 6 | 483 | 0.767061 | 0.232939 | 0.8197 | 0.0591 to 1.7006 | 2.3381 | 1.3977 |
| `pair_1` | `coverage_stratum` | `below_median` | 5213 | 11 | 488 | 0.789181 | 0.210819 | 0.5755 | 0.0609 to 1.4896 | 1.9482 | 1.2287 |
| `pair_1` | `coverage_stratum` | `at_or_above_median` | 6208 | 13 | 496 | 0.798003 | 0.201997 | 0.8426 | 0.1434 to 1.8560 | 2.4042 | 1.4137 |
| `pair_1` | `high_weight_subgroup` | `high_weight` | 288 | 24 | 12 | 0.711806 | 0.288194 | 0.3056 | -0.0143 to 1.1749 | 1.6433 | 1.2621 |
| `pair_1` | `high_weight_subgroup` | `other` | 11133 | 24 | 486 | 0.796102 | 0.203898 | 0.7266 | 0.1007 to 1.7028 | 2.2228 | 1.3378 |

Regime highlights (same `regime_summary.csv`, displayed rounded):
- `pair_0` `origin_block` negative-transfer rate: `2023-H1` 0.027484 (n=2838); `2023-H2` 0.017882 (n=2852); `2024-H1` 0.174187 (n=2859); `2024-H2` 0.137883 (n=2872).
- `pair_0` `coverage_stratum` negative-transfer rate: `below_median` 0.024362 (n=5213); `at_or_above_median` 0.144330 (n=6208).
- `pair_0` `high_weight_subgroup` negative-transfer rate: `high_weight` 0.059028 (n=288); `other` 0.090362 (n=11133).
- `pair_1` `origin_block` negative-transfer rate: `2023-H1` 0.866103 (n=2838); `2023-H2` 0.707223 (n=2852); `2024-H1` 0.835957 (n=2859); `2024-H2` 0.767061 (n=2872).
- `pair_1` `coverage_stratum` negative-transfer rate: `below_median` 0.789181 (n=5213); `at_or_above_median` 0.798003 (n=6208).
- `pair_1` `high_weight_subgroup` negative-transfer rate: `high_weight` 0.711806 (n=288); `other` 0.796102 (n=11133).

Per-origin rows (24 origins x 2 pairs = 48 rows) are in
`per_origin_summary.csv`; high-weight membership/missing accounting per
pair x origin (48 rows) is in `high_weight_availability.csv`. Distinct
high-weight presence/missing is reported separately in
`subgroup_summary.csv` (observed units/series only; missing tickers never
added, imputed or dropped):

- `pair_0` `high_weight`: n_units=288, n_series=12, negative_transfer_rate=0.059028, prop_transfer_better=0.940972, diff_median=-0.8439; pair high-weight frozen=12, present distinct=12, absent distinct=0, missing slots=0, missing tickers=none.
- `pair_0` `other`: n_units=11133, n_series=486, negative_transfer_rate=0.090362, prop_transfer_better=0.909638, diff_median=-1.2061; pair high-weight frozen=12, present distinct=12, absent distinct=0, missing slots=0, missing tickers=none.
- `pair_1` `high_weight`: n_units=288, n_series=12, negative_transfer_rate=0.711806, prop_transfer_better=0.288194, diff_median=0.3056; pair high-weight frozen=12, present distinct=12, absent distinct=0, missing slots=0, missing tickers=none.
- `pair_1` `other`: n_units=11133, n_series=486, negative_transfer_rate=0.796102, prop_transfer_better=0.203898, diff_median=0.7266; pair high-weight frozen=12, present distinct=12, absent distinct=0, missing slots=0, missing tickers=none.

High-weight availability: 0 of 48 pair x
origin rows have a missing frozen high-weight ticker (recorded in
`high_weight_availability.csv`, never dropped/imputed; 37 frozen unavailable
tickers remain excluded from the scored panel and the unresolved B-07 cause
is not adjudicated here).

## Limits and explicit non-claims

- **Post-hoc, after outcomes observed:** the frozen confirmation outcomes
  were already observed at T-012 and the frozen `RESULTS.md` aggregate/block
  summary was already visible; this is not a pre-registration before
  confirmation results. Only the level rules fixed in DESIGN.md before this
  task's computation are outcome-blind. No new confirmation claim.
- **Dependence / descriptive only:** the 11,421 paired units per pair are
  dependent (498 repeated series, 24 monthly origins with overlapping
  365-day horizons, 4 half-year origin blocks). No significance test,
  nominal-coverage CI, multiplicity claim, causal regime claim,
  between-regime contrast, difference-in-rates or heterogeneity test is
  claimed; dependence-aware inference remains P1-7. `diff_mean` is
  tail-sensitive; median/IQR are primary.
- **Coverage stratum** is a coarse availability split from committed
  `cells.csv` n_units (471-479; median 476; 11 below vs 13 at-or-above),
  not a coverage gradient or outcome threshold.
- **High-weight list** is the frozen approximate, non-point-in-time
  12-ticker proxy; the subgroup contrast describes only that frozen
  approximation, is not a population overlap or causal effect, and
  missing tickers are reported separately (not added/imputed/dropped).
- **Confounded pair contrast:** pair_0 vs pair_1 confounds pooling with the
  seasonal amplitude cap (inherited frozen disclosure; not an identified
  interaction).
- **Out of scope / not touched:** no selection, ranking or re-scoring
  (SELECTED_CONFIG remains seasonal_reg_on); no calibration/coverage/CRPS/
  PIT/sharpness/interval-validity claim (P2-1); no covariance-preservation
  or joint-vs-marginal claim (P1-3); no seed-distribution/seed-variability
  or PROTOCOL section 11 claim; no new fit/refit/sampler/data fetch/network/
  GPU/HPC/experiment queue; no protocol amendment, frozen-file edit, sealed
  bundle edit, paper/** or CLAIMS.json edit; categories/claims untouched;
  failures.csv header-only (0 failed rows).

## Fixed point

MANIFEST.json + SHA256SUMS. MANIFEST.json hashes every committed bundle file except README.md (which cites this MANIFEST sha256), MANIFEST.json itself and SHA256SUMS. SHA256SUMS hashes every file in this directory except itself, including README.md and MANIFEST.json. A file cannot hash itself. --check verifies the DESIGN sidecar, frozen input digests, sealed-JSON/accounting joins, partition sums, byte-identical table recomputation from committed inputs, regime/pair definitions, MANIFEST/SHA256SUMS fixed point and README regeneration; any tamper or mismatch exits non-zero naming the row/cell. A coordinated rewrite of all tables + MANIFEST + SHA256SUMS + README has the same fixed-point ceiling; re-running --build and diffing is the control.
