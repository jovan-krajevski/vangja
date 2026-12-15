# Negative-transfer regime analysis — pre-declared post-hoc outcome-blind regime rules (T-032 / PLAN P1-6)

- **Task:** T-032 (P1-6), plan item `Vangja-project/REVIEW/PLAN.md:275-279`
  ("Report the fraction of target-origin units where transfer worsens Relative
  MAE; characterise the regimes.") and origin `REVIEW:P1-6` / Lane B P1-6.
- **Base / branch:** base `f1956859c49fdaa2eb5fe6d1bed47036364ee400` (T-031/PR-058
  merge), branch `work/T-032-p16-negative-transfer`, worktree
  `.pi/state/worktrees/T-032`.
- **Design status:** this file and `DESIGN.sha256` are committed **before any
  regime table is computed** in this task. `--plan`, `--build`/`--collect` and
  `--check` verify the sidecar and refuse a mismatch. The definitions below are
  fixed now, before this task's computations, and are never changed after the
  tables are computed. Because the frozen confirmation outcomes were already
  observed at T-012, this is a **post-hoc descriptive analysis of already-
  observed outcomes**, not a pre-registration made before confirmation results.
  It is **not** a protocol amendment and **not** a new confirmation scoring run.
- **Pure offline, deterministic, fit-free analysis:** no model fit, no sampler,
  no refit/refit of any frozen cell, no re-scoring, no selection, no ranking, no
  data fetch/network, no GPU/HPC, no data tree and no results tree. It reads only
  the committed frozen CSVs/JSON/registry files listed in §2.

## 1. Question, estimand and claim

P1-6 asks for the fraction of target × origin units where transfer worsens
Relative MAE and a characterisation of the regimes in which that happens. The
frozen confirmation bundle already reports both pair rates and block sign
stability (`confirmation/RESULTS.md`), but no real-data regime characterisation;
the only existing regime table is for the synthetic mechanism study. This
analysis answers P1-6 with a **descriptive post-hoc characterisation of the two
frozen finalist pairs** from the committed paired CSVs.

- **Estimand (descriptive, finite panel):** for each frozen finalist pair, over
  the 11,421 paired target × origin units in the committed paired CSV, the
  empirical fraction with `diff_rel_mae > 0` (negative transfer), and the same
  empirical summary within pre-declared post-hoc outcome-blind regime levels
  (§3–§4). No super-population, causal, significance or uncertainty claim is
  attached.
- **Claim supported:** a finite-panel description of the observed frozen
  confirmation negative-transfer rate and its distribution across three fixed
  outcome-blind regime dimensions. Nothing about new data, model selection,
  calibration, covariance or the manuscript is claimed.

## 2. Frozen inputs (read-only; verified by hash on every stage)

| Input | Path | sha256 |
|---|---|---|
| Pair 0 CSV | `fixed_case_studies/confirmation/paired_confirmation.csv` | `ed0dea5dc1e8e026701c9968c781f5c9ad4b815fd4c990b99547e42d0ea7faa9` |
| Pair 0 JSON | `fixed_case_studies/confirmation/paired_confirmation.json` | `c1bcb8037d748fc7cbf5f8305f267c1f9167daf53010d6137b1cbd45aaa2c229` |
| Pair 1 CSV | `fixed_case_studies/confirmation/paired_confirmation__transfer_only__target_only.csv` | `dccaf14548b29806871937848400b662fd589c483bf6fc543ee635f0871e4fcf` |
| Pair 1 JSON | `fixed_case_studies/confirmation/paired_confirmation__transfer_only__target_only.json` | `3484e4516229994e5ff6f5b8212420dbb538e762b08f4d9eea325976bd64ad79` |
| Confirmation cells | `fixed_case_studies/confirmation/cells.csv` | `ef13c1ce94310831dafe4da39e040798509fbb35021706fba59cff7729158562` |
| Confirmation manifest | `fixed_case_studies/confirmation/MANIFEST.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` |
| Frozen origins | `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` | `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0` (matches `CONFIRMATION_ORIGINS.sha256`) |
| Frozen registry | `fixed_case_studies/stocks/config.py` | `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52` |

The confirmation bundle's `SHA256SUMS` must be green and sealed bundles
(`section11/`, `section11_smart_home/`, `map_multistart/`,
`historical_provenance/`, `negative_control/`, `repeated_seeds/`,
`covariance_comparison/DESIGN.sha256`, `reaudit/` 46/46) must stay green before
and after; any mismatch or missing input fails with a named error and STOPs.
No data tree, sampler, network, GPU, HPC, results tree or experiment queue is
needed or used.

## 3. Pairs, negative-transfer definition and summary statistics (fixed)

### 3.1 Pairs fixed to `FINALIST_PAIRS`

The pairs are exactly `fixed_case_studies/stocks/config.py:254-257`
`FINALIST_PAIRS`, in that frozen order, with comparator/transfer roles as
written there:

| pair_id | transfer config | comparator config | paired CSV / JSON |
|---|---|---|---|
| `pair_0` | `seasonal_reg_on` | `no_transfer` | `paired_confirmation.csv` / `paired_confirmation.json` |
| `pair_1` | `transfer_only` | `target_only` | `paired_confirmation__transfer_only__target_only.csv` / `paired_confirmation__transfer_only__target_only.json` |

In both committed CSVs the column `transfer_rel_mae` is the transfer arm and the
column `no_transfer_rel_mae` is the comparator arm (the legacy column name is
retained for pair 1 whose comparator is `target_only`). The stage verifies that
`pair_0`/`pair_1` match `config.FINALIST_PAIRS` exactly; any pair/config/tag
mismatch fails naming the cell. The frozen config is never edited, and
`SELECTED_CONFIG` remains `seasonal_reg_on`.

### 3.2 Negative-transfer definition and statistics (fixed)

Matching `fixed_case_studies/common.py:633-697`:

- `diff_rel_mae = transfer_rel_mae - comparator_rel_mae`; the stage verifies
  `diff_rel_mae == transfer_rel_mae - comparator_rel_mae` (abs tolerance
  `1e-12`) for every row.
- **Negative transfer unit:** `diff_rel_mae > 0`;
  `negative_transfer_rate = mean(diff_rel_mae > 0)`.
- **Transfer better unit:** `diff_rel_mae < 0`;
  `prop_transfer_better = mean(diff_rel_mae < 0)`.
- **Ties:** `diff_rel_mae == 0` is neither negative nor better (matching
  `common.paired_transfer_comparison:696`); `prop_tie = mean(diff == 0)` is
  reported and `negative_transfer_rate + prop_transfer_better + prop_tie = 1`.
- **Canonical-difference rule:** classification uses the stored
  `diff_rel_mae` with exact `> 0`, `< 0`, `== 0` comparisons (matching
  `common.py:694-696`). The `1e-12` tolerance is used only to validate that the
  stored `diff_rel_mae` equals `transfer_rel_mae - comparator_rel_mae`; it is
  never used to reclassify near-zero rows as ties or non-ties.
- **Frozen bootstrap outputs:** the sealed JSON fields `median_diff`, `ci_2p5`,
  `ci_97p5` and `prop_diff_lt_0` are frozen two-way block-bootstrap outputs and
  are neither recomputed nor claimed here. The join cross-checks are only
  `n_paired_units`, `negative_transfer_rate`, `prop_units_transfer_better` and
  `median_paired_diff`; the raw table column `diff_median` is kept distinct
  from the JSON bootstrap field `median_diff`.
- Summary statistics for every table row: `n_units`, `n_origins` (for regime
  and subgroup rows; distinct origins represented), `n_series` (distinct series
  represented), `n_negative_transfer`, `n_transfer_better`, `n_ties`,
  `negative_transfer_rate`, `prop_transfer_better`, `prop_tie`,
  `transfer_median_rel_mae` (median of transfer arm), `comparator_median_rel_mae`
  (median of comparator arm), `diff_median`, `diff_mean`, `diff_q25`, `diff_q75`
  and `diff_iqr = diff_q75 - diff_q25`. Quantiles use the default linear
  interpolation (pandas `quantile(0.25/0.75)`); mean/median are arithmetic.
  No trimming, winsorising or per-cell reweighting.

### 3.3 Accounting and join checks (hard gate either before or during build)

- **Counts:** 11,421 paired rows per pair, 498 distinct series, 24 distinct
  origins, 4 origin blocks, 0 exclusions, 0 drops, 0 duplicate `(series, origin)`
  keys, 0 missing values in the required columns.
- **Sealed-JSON cross-check:** the recomputed join must reproduce the committed
  pair JSON exactly to `1e-12`: pair 0 `n_paired_units = 11421`,
  `negative_transfer_rate = 0.08957184134489099`; pair 1
  `n_paired_units = 11421`, `negative_transfer_rate = 0.7939760091060327`.
  As additional join cross-checks the same tolerance applies to
  `prop_units_transfer_better` and `median_paired_diff` in each committed JSON
  (the JSON `median_diff`/`ci_2p5`/`ci_97p5`/`prop_diff_lt_0` bootstrap fields
  are frozen outputs, not recomputed or claimed here). **Any mismatch STOPS:
  fail with a named error and do not write tables/PR.**
- **Cells join:** `confirmation/cells.csv` has 96 rows = 24 origins × 4 configs;
  all four configs report the same `n_units` per origin (471–479); for every
  origin and pair, the paired CSV row count equals that origin's `n_units` for
  both arms; the 24 origin totals sum to 11,421 per config. `n_excluded` and
  `n_failures` are recorded (0 in the frozen cells).
- **Origin block consistency:** the committed `origin_block` values are exactly
  `2023-H1`, `2023-H2`, `2024-H1`, `2024-H2` and equal the deterministic mapping
  month 01–06 → H1, 07–12 → H2 for the committed origin dates; both pairs share
  identical `(series, origin)` keys and blocks.
- **Partition gate:** for each pair and each of the three dimensions in §4, the
  level `n_units` must sum to 11,421; in every table/level/row
  `n_negative_transfer + n_transfer_better + n_ties = n_units`; overall pair
  rows must equal the level sums; both pairs must share identical
  `(series, origin)` keys; and per-origin paired rows must equal `cells.csv`
  `n_units` for both arms. Any mismatch fails naming the row/cell. This turns
  the "exactly one level" rule into an enforced no-drop gate.
- **Context exclusion:** no context series (`^GSPC`, `source`, `GC=F`) may
  appear in the paired units; any occurrence fails naming the row.
- **No silent drops:** a missing/extra/tampered row, digest or JSON value fails
  naming the row/cell; `failures.csv` is header-only when there are zero
  failures. No row is dropped or substituted at any stage.

## 4. Pre-declared post-hoc outcome-blind regime dimensions (fixed before this task's computation)

Only the three dimensions below are used. Their levels, sources and rules are
fixed now and are not derived from outcome values (`diff_rel_mae`,
`rel_mae` or any arm performance). There are **no outcome-derived strata, no
post-hoc thresholds, no per-ticker cherry-picking, no selection/ranking/
re-scoring, no significance test, no nominal-coverage CI and no multiplicity
claim**. The 11,421 units per pair are dependent (498 repeated series; 24
monthly origins with overlapping 365-day horizons; 4 half-year origin blocks),
so every summary is descriptive.

### (a) `origin_block` — four frozen half-year blocks

- **Source:** `origin_block` column of each committed paired CSV, verified
  against the committed origin dates in `CONFIRMATION_ORIGINS.csv`.
- **Levels (fixed order):** `2023-H1`, `2023-H2`, `2024-H1`, `2024-H2`.
- **Rule:** each row takes the block of its origin; all 24 origins are
  represented across 4 blocks. No regrouping or merging.

### (b) `coverage_stratum` — below vs at/above the 24-origin median coverage

- **Source:** committed `fixed_case_studies/confirmation/cells.csv` `n_units`
  per origin (471–479 in the frozen confirmation panel). All four configs must
  report the same `n_units` for an origin; a disagreement fails naming the
  origin cell.
- **Pre-declared deterministic rule:** take the 24 per-origin `n_units` values,
  sort ascending, and compute the standard even-n median as the arithmetic mean
  of the 12th and 13th sorted values (`median_coverage`). Assign an origin to
  `below_median` if `n_units < median_coverage`, else to
  `at_or_above_median` (`n_units >= median_coverage`; any origin exactly at the
  median goes to `at_or_above_median`). With the committed `cells.csv` this
  median is a fixed function of coverage only; it is not an outcome threshold.
- **Levels (fixed order):** `below_median`, `at_or_above_median`.
- **Rule:** each paired row inherits its origin's stratum; every origin and row
  maps to exactly one level. This is a descriptive coverage stratum, not a
  performance or sample-selection criterion.

### (c) `high_weight_subgroup` — frozen high-weight tickers vs complement

- **Source:** frozen `HIGH_WEIGHT_STOCKS` (12 tickers, `stocks/config.py:41-45`):
  `AAPL, MSFT, AMZN, NVDA, GOOGL, META, BRK-B, TSLA, AVGO, LLY, JPM, XOM`.
- **Levels (fixed order):** `high_weight` (series ∈ frozen list) and `other`
  (all other series). No ticker outside that frozen list is promoted into the
  subgroup; no per-ticker cherry-picking.
- **Missing-ticker accounting:** for each pair × origin, record the sorted
  intersection of the 12 frozen tickers with the origin's paired series list
  and any frozen high-weight ticker absent at that origin (`missing_tickers`,
  recorded, never dropped or replaced), plus distinct present/missing counts in
  `subgroup_summary.csv` and `per_origin_summary.csv` with the full per-origin
  list in `high_weight_availability.csv`. A high-weight series absent from the
  paired panel stays counted in the missing accounting and is never imputed.
- **Fixed accounting schema/denominators:** per pair × origin
  `high_weight_availability.csv` records `n_high_weight_frozen` (12),
  `n_high_weight_present`, `n_high_weight_missing`, sorted `present_tickers`
  and sorted `missing_tickers`; `subgroup_summary.csv` records pair-level
  distinct present/absent counts and total missing origin × ticker slots
  (`n_high_weight_missing_slots`). `subgroup_summary.csv` high-weight
  `n_units`/`n_series` count only the observed units/series in the paired
  panel; missing tickers are reported separately and are never added, imputed
  or dropped. `high_weight_availability.csv` has 2 pairs × 24 origins = 48 rows
  (duplicated across pairs because the key sets are identical and each pair is
  checked independently).
- **Caveat:** the frozen 12-ticker list is an approximate, not point-in-time
  mega-cap membership proxy (historical index weights are unavailable); the
  subgroup contrast describes only this frozen approximation and is not a
  population overlap or causal effect.

## 5. Declared output bundle and tables (thin, no raw payloads)

Committed bundle `fixed_case_studies/negative_transfer/` (no raw paired CSVs,
no payload copies, no results tree):

1. `DESIGN.md`, `DESIGN.sha256` — this design + sidecar.
2. `summary_by_pair.csv` — 2 rows (`pair_0`, `pair_1`): rates, arm medians,
   diff median/mean/IQR, counts, n_units/origins/series, and the sealed-JSON
   cross-check values/differences.
3. `regime_summary.csv` — 16 rows = 2 pairs × (4 `origin_block` +
   2 `coverage_stratum` + 2 `high_weight_subgroup`) levels, with the §3.2
   summary statistics.
4. `per_origin_summary.csv` — 48 rows = 2 pairs × 24 origins (ascending origin
   order), with origin block, coverage stratum, §3.2 statistics, high-weight
   counts and missing high-weight tickers per origin.
5. `subgroup_summary.csv` — 4 rows = 2 pairs × (`high_weight`, `other`), with
   §3.2 statistics and the fixed missing-ticker accounting schema of §4(c)
   (pair-level distinct present/absent counts and total missing origin × ticker
   slots; observed units/series only; missing reported separately, never added/
   imputed/dropped).
6. `high_weight_availability.csv` — 48 rows = 2 pairs × 24 origins:
   `n_high_weight_frozen`, `n_high_weight_present`, `n_high_weight_missing`,
   sorted `present_tickers` and sorted `missing_tickers`.
7. `accounting.csv` — 2 rows (one per pair) documenting all §3.3 counts, join
   checks and exclusions/drops (`accounting_pass` must be true for each row).
8. `failures.csv` — declared header; header-only when zero rows.
9. `README.md` — reproduce commands, what was run, observed tables/rates with
   manifest citation, limits and non-claims.
10. `MANIFEST.json` + `SHA256SUMS` — input/digest/definition/counts fixed point.
    `MANIFEST.json` hashes every committed bundle file except `README.md`,
    `MANIFEST.json` and `SHA256SUMS`; `SHA256SUMS` hashes every file in the
    bundle except itself, including `README.md` and `MANIFEST.json`. A clone
    can recompute every table from the committed frozen inputs. `--check`
    verifies the design sidecar, frozen input digests, accounting, byte-identical
    table recomputation, MANIFEST/SHA256SUMS fixed point and exits non-zero
    naming the row/cell on tamper or mismatch.

The stage `fixed_case_studies/stocks/11_negative_transfer.py` implements
`--plan` (no regime results; deterministic `plan.json` +
`plan_manifest.json` enumerating the two pairs, three dimensions/levels, input
paths+sha256, expected tables and row counts), `--build`/`--collect` (verify
inputs, cross-check sealed JSONs, write deterministic bundle tables +
`MANIFEST.json` + `SHA256SUMS` + `README.md`) and `--check` (all gates above,
tamper rejection naming row/cell). There are no selection/ranking/re-scoring
flags, no `--max-stocks` or `--horizon-days` override, no fit/sampler/data-fetch
path and no results-tree write. Two build runs must be byte-identical.

## 6. Dependence, descriptive stance and explicit non-claims

- **Dependence and descriptive stance:** the 11,421 paired units per pair are
  dependent — 498 series repeated across 24 monthly origins whose 365-day
  forecast horizons overlap (four half-year blocks). No independence assumption
  is made; no standard error, p-value, confidence interval, significance test,
  multiplicity adjustment or causal regime claim is computed or implied. Every
  rate/median/IQR/mean is a finite-panel descriptive statistic only.
  **No between-regime contrast, difference-in-rates or heterogeneity test is
  claimed**; apparent regime differences are descriptive only and
  dependence-aware inference remains P1-7. Because the frozen diffs are
  heavy-tailed (for example the committed CSVs contain large outlying diffs),
  `diff_mean` is tail-sensitive; median/IQR are the primary description and
  `diff_mean` is labelled tail-sensitive.
- **Post-hoc scope:** confirmation outcomes were already observed at T-012 and
  the frozen confirmation `RESULTS.md` aggregate/block-stability summary was
  already visible; the three-dimension set follows the task brief and the level
  rules fixed in this file are outcome-blind. Definitions are fixed now, before
  this task's computations, and never changed after. No confirmatory or new
  confirmation claim is made.
- **Coverage stratum note:** from the committed `cells.csv` (`n_units` 471–479,
  sum 11,421 over 24 origins) the even-n median is 476, yielding 11
  `below_median` vs 13 `at_or_above_median` origins (origins at 476 group
  above). It is a coarse availability split, not a coverage gradient; the
  build output records and verifies the realized counts.
- **Availability/B-07 note:** the 37 unavailable tickers remain excluded from
  the frozen scored panel; this analysis records that frozen availability and
  does not adjudicate the unresolved B-07 cause.
- **Explicit non-claims:**
  - no new confirmation/accuracy claim, no model selection, ranking or
    re-scoring; frozen results and `SELECTED_CONFIG` unchanged;
  - no protocol amendment and no edit to any frozen config, origin, split,
    metric, exclusion, seed or sealed bundle;
  - no outcome-derived strata, post-hoc threshold, per-ticker cherry-picking or
    representative-case selection;
  - no significance test, nominal-coverage CI, multiplicity claim, causal
    regime claim, between-regime contrast, difference-in-rates or heterogeneity
    test;
  - no calibration, coverage, CRPS, PIT, sharpness or interval-validity claim
    (P2-1 out of scope);
  - no covariance-preservation or joint-vs-marginal claim (P1-3 out of scope);
  - no seed-distribution/seed-variability claim, no PROTOCOL §11 uncertainty
    claim, no paper/** or CLAIMS.json edit/claim;
  - the high-weight list is approximate and non-point-in-time; `pair_0` vs
    `pair_1` confounds pooling with the seasonal cap (inherited frozen
    disclosure, not an identified interaction);
  - no new fit/refit, sampler, data fetch, network, GPU, HPC or experiment
    queue; categories/claims and the 37 missing tickers' availability accounting
    are untouched.

## 7. Stop conditions

Stop BLOCKED (with the smallest decision/evidence) if: frozen/sealed bundle
check or `MANIFEST.json` sha differs; registry sha or origins sidecar differs;
any committed paired CSV/JSON/cells/config input is missing/mismatched; the
recomputed join fails to reproduce the sealed JSON `n_paired_units`/rate (or
the internal `prop`/`median` checks) within `1e-12`; accounting counts fail;
a methodologist-required change needs a protocol amendment, frozen file edit,
new fit or outcome-selected subgroup; tamper validation fails; or any re-audit
row status would flip. No criterion is weakened to pass.

## 8. Reproduce and verify

```bash
uv run python fixed_case_studies/stocks/11_negative_transfer.py --plan
uv run python fixed_case_studies/stocks/11_negative_transfer.py --build
uv run python fixed_case_studies/stocks/11_negative_transfer.py --check
```

`fixed_case_studies/README.md` documents the stage and cites the observed rates/
regimes by bundle file and `MANIFEST.json` sha256 while keeping the §5.1 G1 pin
at its six pinned commands and preserving all frozen files.
