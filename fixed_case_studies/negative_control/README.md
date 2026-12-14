# Negative-control sensitivity — stocks (T-029 / PLAN P1-9)

**Descriptive negative-control sensitivity; not a protocol amendment and
not a new confirmation scoring run.** Two frozen arms on the frozen
12-ticker high-weight subset at the 24 frozen confirmation origins:
`transfer_gold` (context `GC=F`, weakly-related/non-constituent) vs
`transfer_gold_smp` (context `^GSPC`, matched comparator). Both arms are
main-style configurations (`fs_loss_factor=0.0`), not the selected
`seasonal_reg_on` configuration (`fs_loss_factor=1.0`); nothing here is
evidence about the `seasonal_reg_on` confirmation headline. No
configuration is selected, ranked or re-scored; the frozen confirmation
numbers are unchanged.

MANIFEST.json sha256: `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d`. Every number below is recomputable from
the CSV/JSON tables in this directory and names its source file; the
manifest records their digests. Because `MANIFEST.json` hashes the tables
and not this README (this README cites the MANIFEST sha), `SHA256SUMS`
covers every file including this README and `MANIFEST.json`; `--check`
verifies the fixed point.

## Reproduce

From the repository root (the results tree under
`fixed_case_studies/stocks/results/negative_control/` is needed to fit or
recompute the tables; a clone verifies the committed tables, hashes and
counts):

```bash
uv run python fixed_case_studies/stocks/05_run_ablations.py --preflight
uv run python fixed_case_studies/stocks/05_run_ablations.py --plan
uv run python fixed_case_studies/stocks/05_run_ablations.py --run --resume
uv run python fixed_case_studies/stocks/05_run_ablations.py --collect
uv run python fixed_case_studies/stocks/05_run_ablations.py --check
```

## What was run

- 48 cells = 2 frozen arms x 24 frozen confirmation origins, 576 scored target units (576 unit rows, 0 excluded by the frozen epsilon rule).
- Targets: frozen `HIGH_WEIGHT_STOCKS` (12 tickers) intersected with each
  origin's frozen universe, sorted; expected 12/12 at every origin.
- Frozen 365-day horizon, 91-day target window, 1460-day context window,
  trading days only, `min_train_obs=50`; no horizon/target override.
- Source method `nuts` (2 chains, 500 tune + 500 draws, nutpie,
  `target_accept=0.9`, frozen runner defaults). `^GSPC` arm reuses the 24
  cached frozen NUTS sources read-only; `GC=F` arm fits 24 new NUTS
  sources in its own cache. Per-arm out/source-cache directories are
  disjoint; every cell manifest's `extra.context` is asserted.
- Context swap is the frozen pipeline with the context substituted: the
  context also changes target rescaling (`rescale_dataset` uses the
  context training min/max) and source time scaling; arm target MAP
  seeds also differ (`seed_for(origin_index, arm_index)`).
- Stage label `negative_control`; no PROTOCOL §11 uncertainty set was saved
  (`save_uncertainty=False`).
- Design sha256: `a6f9f69707c2969b131765f67005f96a75adb2463022056638ebfdf0fc3a169b` (`DESIGN.md`); code head: `1931d726551cd414caf47e5a94269b316fb01bca`.

## Primary endpoint (per arm)

Source: `summary_by_arm.csv`; per-cell medians/digests: `cells.csv`.

| arm | cells | units | excluded | failures | median Rel-MAE | mean | q1 | q3 | prop<1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `transfer_gold` | 24 | 288 | 0 | 0 | 1.394210 | 1.873851 | 1.109418 | 1.925670 | 0.149306 |
| `transfer_gold_smp` | 24 | 288 | 0 | 0 | 1.355077 | 1.643402 | 1.102563 | 1.738724 | 0.152778 |

## Primary contrast (paired gold minus S&P)

Source: `paired_gold_vs_smp.json` and `paired_gold_vs_smp.csv`.
`diff_rel_mae = transfer_gold - transfer_gold_smp`; negative means the
gold-context arm has lower Relative MAE. Two-way block bootstrap over
series and half-year origin blocks: 2000 iterations, seed 0, 4 origin blocks (2023-H1, 2023-H2, 2024-H1, 2024-H2). **Descriptive
only**: the helper draws with replacement then subsets via `.isin` so
duplicates collapse (~63% unique subsample); monthly origins within a
half-year block and across adjacent blocks share overlapping 365-day
forecast windows, so the 288 units are strongly dependent and the
interval is a descriptive summary only (no coverage or significance
interpretation); `ci_2p5`/`ci_97p5` are not nominal 95% CIs, and
`prop_diff_lt_0` is a replicate fraction, not a p-value. No formal
significance claim is made.

- `n_paired_units`: 288 (expected 288 if complete and no exclusions)
- `median_paired_diff`: 0.082479 (bootstrap `median_diff`: 0.082527)
- descriptive interval [`ci_2p5`, `ci_97p5`]: [-0.054014, 0.147611]
- `prop_units_transfer_better` (diff < 0, gold better): 0.364583
- `negative_transfer_rate` (diff > 0, gold worse): 0.635417
- `prop_diff_lt_0` (bootstrap replicate fraction): 0.066000
- `n_dropped_unpaired`: 0
- paired-subset arm medians: gold 1.394210, S&P 1.355077
- arm-level medians: gold 1.394210, S&P 1.355077
- per-arm accounting: {"dropped_unpaired_units": [], "n_dropped_unpaired": 0, "n_paired_units": 288, "paired_unit_rule": "inner join of scored (non-excluded) units in common.paired_transfer_comparison", "transfer_gold": {"median_rel_mae_arm_level": 1.394210051219198, "median_rel_mae_paired_subset": 1.394210051219198, "n_excluded": 0, "n_failures": 0, "n_units": 288, "n_units_present": 288}, "transfer_gold_smp": {"median_rel_mae_arm_level": 1.3550772408075455, "median_rel_mae_paired_subset": 1.3550772408075455, "n_excluded": 0, "n_failures": 0, "n_units": 288, "n_units_present": 288}}

Pre-registered reading: a large positive median paired diff with
`negative_transfer_rate` near 1 is consistent with S&P overlap
contributing; a median near 0 with `prop_units_transfer_better` near 0.5
and no systematic block direction means the overlap reading is not
supported; neither outcome proves or disproves the effect (descriptive
only).

Observed application of the pre-registered reading (computed from the tables above; the pre-registered thresholds are qualitative and were not retro-fitted after results): `median_paired_diff` = 0.082479 (a moderate positive shift, about 6.1% of the smaller arm median), `negative_transfer_rate` = 0.635417 (not near 1), `prop_units_transfer_better` = 0.364583 (not near 0.5), per-block medians: 3 positive and 1 negative (2023-H1: 0.121922, 2023-H2: -0.123540, 2024-H1: 0.113227, 2024-H2: 0.063020), and the descriptive interval [-0.054014, 0.147611] spans zero. Neither pre-registered branch is cleanly met: the sensitivity is descriptive and inconclusive and makes no S&P-overlap claim.

## Secondary descriptive cuts

All cuts use the same units, frozen epsilon rule and paired direction;
descriptive only, no multiplicity adjustment or significance claim.

### Per origin block (`per_origin_block_summary.csv`)

| origin_block | origins | paired | median gold | median S&P | median diff | prop gold better | negative-transfer rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2023-H1 | 6 | 72 | 1.514560 | 1.349178 | 0.121922 | 0.069444 | 0.930556 |
| 2023-H2 | 6 | 72 | 1.166289 | 1.313885 | -0.123540 | 0.625000 | 0.375000 |
| 2024-H1 | 6 | 72 | 1.471103 | 1.333092 | 0.113227 | 0.305556 | 0.694444 |
| 2024-H2 | 6 | 72 | 1.450812 | 1.465310 | 0.063020 | 0.458333 | 0.541667 |

### Per stock (`per_stock_summary.csv`)

| series | origins | paired | median gold | median S&P | median diff | prop gold better | negative-transfer rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| AAPL | 24 | 24 | 1.484324 | 1.286211 | 0.111097 | 0.291667 | 0.708333 |
| AMZN | 24 | 24 | 1.412481 | 1.518289 | 0.123587 | 0.416667 | 0.583333 |
| AVGO | 24 | 24 | 1.343177 | 1.253481 | 0.052854 | 0.416667 | 0.583333 |
| BRK-B | 24 | 24 | 1.587538 | 1.394255 | 0.049382 | 0.333333 | 0.666667 |
| GOOGL | 24 | 24 | 1.357669 | 1.406457 | 0.072386 | 0.416667 | 0.583333 |
| JPM | 24 | 24 | 1.488693 | 1.355538 | 0.148815 | 0.375000 | 0.625000 |
| LLY | 24 | 24 | 1.289494 | 1.352531 | 0.030684 | 0.375000 | 0.625000 |
| META | 24 | 24 | 1.402391 | 1.367909 | 0.040022 | 0.416667 | 0.583333 |
| MSFT | 24 | 24 | 1.382190 | 1.676781 | 0.043305 | 0.458333 | 0.541667 |
| NVDA | 24 | 24 | 1.338526 | 1.336411 | 0.016701 | 0.458333 | 0.541667 |
| TSLA | 24 | 24 | 1.350691 | 1.159911 | 0.237802 | 0.208333 | 0.791667 |
| XOM | 24 | 24 | 1.802989 | 1.133359 | 0.451024 | 0.208333 | 0.791667 |

### Per origin (`per_origin_summary.csv`)

| origin | block | paired | median gold | median S&P | median diff | negative-transfer rate |
|---|---|---:|---:|---:|---:|---:|
| 2023-01-01 | 2023-H1 | 12 | 1.314748 | 1.240128 | 0.073312 | 1.000000 |
| 2023-02-01 | 2023-H1 | 12 | 1.502585 | 1.425165 | 0.058238 | 0.916667 |
| 2023-03-01 | 2023-H1 | 12 | 1.170177 | 1.037803 | 0.115353 | 0.666667 |
| 2023-04-01 | 2023-H1 | 12 | 1.976560 | 1.302697 | 0.471422 | 1.000000 |
| 2023-05-01 | 2023-H1 | 12 | 1.499402 | 1.349873 | 0.118343 | 1.000000 |
| 2023-06-01 | 2023-H1 | 12 | 2.118745 | 1.656706 | 0.556462 | 1.000000 |
| 2023-07-01 | 2023-H2 | 12 | 1.489651 | 1.382630 | -0.039416 | 0.500000 |
| 2023-08-01 | 2023-H2 | 12 | 1.549907 | 1.358283 | 0.165721 | 0.916667 |
| 2023-09-01 | 2023-H2 | 12 | 1.051989 | 1.357041 | -0.445863 | 0.250000 |
| 2023-10-01 | 2023-H2 | 12 | 1.030947 | 1.038885 | -0.031264 | 0.416667 |
| 2023-11-01 | 2023-H2 | 12 | 0.947036 | 1.254435 | -0.383718 | 0.083333 |
| 2023-12-01 | 2023-H2 | 12 | 1.015880 | 1.338338 | -0.346478 | 0.083333 |
| 2024-01-01 | 2024-H1 | 12 | 1.091523 | 1.004134 | 0.047189 | 0.916667 |
| 2024-02-01 | 2024-H1 | 12 | 1.371961 | 1.020097 | 0.422610 | 1.000000 |
| 2024-03-01 | 2024-H1 | 12 | 2.204812 | 1.874552 | 0.156877 | 0.583333 |
| 2024-04-01 | 2024-H1 | 12 | 2.538930 | 2.359672 | 0.179258 | 1.000000 |
| 2024-05-01 | 2024-H1 | 12 | 1.298118 | 1.899745 | -0.703202 | 0.000000 |
| 2024-06-01 | 2024-H1 | 12 | 1.493571 | 1.359079 | 0.045260 | 0.666667 |
| 2024-07-01 | 2024-H2 | 12 | 1.410936 | 1.632424 | -0.154593 | 0.250000 |
| 2024-08-01 | 2024-H2 | 12 | 2.246708 | 1.710430 | 0.438566 | 0.500000 |
| 2024-09-01 | 2024-H2 | 12 | 1.341622 | 1.317443 | 0.073958 | 0.583333 |
| 2024-10-01 | 2024-H2 | 12 | 1.190302 | 1.235221 | -0.174481 | 0.416667 |
| 2024-11-01 | 2024-H2 | 12 | 3.297743 | 1.175915 | 1.674428 | 1.000000 |
| 2024-12-01 | 2024-H2 | 12 | 1.338886 | 1.440870 | 0.003407 | 0.500000 |

## Availability and failures

- `availability.csv`: 24 origins, universe sizes 503-504, high-weight in universe 12-12/12, used 12-12/12, missing from universe 0, missing from train/test 0; missing tickers are recorded, never dropped or replaced.
- `availability.csv` also records each origin/arm context training-window
  min/max (`context_train_min_*` / `context_train_max_*`) so the
  context-dependent rescaling is auditable.
- `failures.csv`: 0 failure row(s) (header-only when zero); failed fits are never repaired or dropped.

## Source diagnostics (under-mixing disclosed)

Source: `source_diagnostics.csv` (24 `^GSPC` + 24 `GC=F` source fits).
The frozen ^GSPC sources are under-mixed in `confirmation/MANIFEST.json`;
the new GC=F sources use the same frozen 2x500 settings and are likewise
not convergence-gated. No convergence, prior-uncertainty or
posterior-stability claim is made, and no source was refit or selected on
its diagnostics (no ^GSPC refit).

| arm | sources | n_params range | max R-hat range | min ESS-bulk range | tree-depth hits range | divergences total |
|---|---:|---|---|---|---|---:|
| `transfer_gold` | 24 | 46-46 | 1.080852-1.385573 | 4.610031-29.309302 | 967-995 | 0 |
| `transfer_gold_smp` | 24 | 46-46 | 1.073725-1.459462 | 4.354640-37.675851 | 974-992 | 0 |

## Sensitivity limits and non-claims

- Frozen 12-stock subset: an approximate high-index-weight list, not
  point-in-time weights (full-period mega-cap knowledge); its level and
  a population overlap effect are not interpretable — only the paired
  contrast within this subset.
- Single weakly-related/non-constituent context (`GC=F`), not proven
  unrelated; not exhaustive over alternative contexts.
- Only four half-year origin blocks; monthly origins within each block
  and across adjacent blocks share overlapping 365-day forecast windows,
  so the 288 units are strongly dependent; the collapsed-resampling
  two-way block bootstrap interval is a descriptive summary only (no
  coverage or significance interpretation).
- Targets are MAP point fits, single seed per arm, partial pooling over
  12 stocks; no posterior-predictive, calibration, coverage, PIT, CRPS,
  sharpness, covariance-preservation or uncertainty claim; no §11 set.
- Inherited and new NUTS sources are under-mixed and not
  convergence-gated; no convergence/prior-uncertainty claim.
- Context substitution also changes target rescaling/time scaling and arm
  cell seeds; the estimand is the frozen pipeline with context swapped.
- No selection, ranking or re-scoring; no new confirmation claim; no
  evidence about `seasonal_reg_on`; no paper/`CLAIMS.json` edit; no data
  fetch, network, GPU or HPC; no protocol amendment.

## Payloads and fixed point

Raw per-cell manifests, units, forecasts and source pickles stay in the
gitignored results tree under
`fixed_case_studies/stocks/results/negative_control/`; `MANIFEST.json`
records their payload digests. No raw payload is committed.
`MANIFEST.json` is the provenance/point-of-truth manifest and `SHA256SUMS`
is the flat checksum list; together they are the fixed point
(a file cannot hash itself). Verify with `--check` at the head; when the
results tree is present, `--check` recomputes every table from the
per-cell units/digests and fails naming the row on any mismatch.
