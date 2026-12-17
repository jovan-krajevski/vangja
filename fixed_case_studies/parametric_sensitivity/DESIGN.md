# Parametric-transfer sensitivity inspection — pre-registered design (T-036 / PLAN P1-11)

- **Task:** T-036 (PLAN P1-11; `Vangja-project/REVIEW/PLAN.md:308-314`): "Moment
  matching may be inadequate for strongly skewed or multimodal posteriors.
  Compare the posterior mean with alternative approximations only if important
  transferred parameters show strong skewness or multimodality." Done-when:
  either the sensitivity is run, or inspection shows it is not needed (with
  rationale).
- **Origin:** `REVIEW:P1-11` (readiness audit Lane B P1-11 partial: no
  citable skewness/multimodality inspection of the transferred parameters
  existed; no task had claimed P1-11).
- **Base:** `f86934c4d54b6fe5117619a2644f229162c8df3c` (T-035/PR-064 merge);
  branch `work/T-036-p111-parametric-sensitivity`; worktree
  `.pi/state/worktrees/T-036`.
- **Status of this file:** new pre-registered **diagnostic-only** design. It is
  committed with `DESIGN.sha256` **before any diagnostic shape statistic is
  computed** and before the bundle build; the methodologist confirms it before
  any statistic is computed. After the first statistic no source, scalar
  coordinate, formula, threshold, guard, aggregation/trigger rule, decision
  mapping, output count or non-claim changes. Any pre-run design change is
  applied before any statistic with a new `DESIGN.md` sha and disclosed; any
  post-run change is forbidden.
- **No protocol amendment; no new fit.** This stage changes no frozen registry,
  origin, split, seed, metric, exclusion, config, data, model, transfer
  estimator or sealed bundle. It fits no model, runs no sampler/ADVI/MAP/NUTS,
  refits no source or target, fetches no data, uses no network/GPU/HPC,
  writes no results tree and edits no `paper/**` or `CLAIMS.json`.

## 1. Scope, question and why no new fit is needed

P1-11 asks whether the posterior-mean / posterior-sd **moment-matching
parametric transfer** is inadequate for any **important transferred
parameter** because its source posterior marginal is strongly skewed or
multimodal. Precisely: the frozen finalist transfers in this study use
`tune_method="prior_from_idata"` (joint multivariate-normal prior built from
source posterior moments; the committed `transferred_prior` rows are labelled
`prior_from_idata_mvn`), not the package's `tune_method="parametric"` path
(`stocks/config.py:89,105,165,178,193,207,222,238`;
`smart_home/config.py:81,154,168,182`). The package's `parametric` path is an
independent mean/sd approximation over the **same declared source variables**.
This inspection targets the source-marginal shape feeding moment-matching
transfer; both paths share the same declared variable sets below, and this
task changes no frozen config and fits no estimator.

The frozen transfer paths consume source posterior moments for exactly two
declared variable sets on the stocks panel and one on the smart-home panel:

- **Stocks** (`fixed_case_studies/stocks/runner.py`; `stocks/config.py`):
  `lt_0 - slope` (scalar, size 1) and `fs_0 - beta` (12 yearly Fourier
  coefficients), declared by
  `LinearTrend._get_prior_var_names` (`src/vangja/components/linear_trend.py:843-851`)
  and `FourierSeasonality._get_prior_var_names`
  (`src/vangja/components/fourier_seasonality.py:666-669`), and flattened by
  `TimeSeriesModel.transfer_prior` (`src/vangja/time_series.py:1876-1980`).
- **Smart home** (`fixed_case_studies/smart_home/runner.py`; `smart_home/config.py`):
  `fs_0 - beta` (10 yearly Fourier coefficients), declared by
  `FourierSeasonality._get_prior_var_names`
  (`src/vangja/components/fourier_seasonality.py:666-669`), flattened by the
  same `TimeSeriesModel.transfer_prior`.

The parametric-path declaration helpers
(`LinearTrend._get_marginal_prior_vars` at
`src/vangja/components/linear_trend.py:272-280`;
`FourierSeasonality._get_marginal_prior_vars` at
`src/vangja/components/fourier_seasonality.py:222-226`;
`TimeSeriesModel.marginal_transfer_prior` at
`src/vangja/time_series.py:2002-2045`) name the same variable coordinates.
This design inspects **only those frozen model-declared variables**; it creates
no new parameter set, no new transfer estimator and no compared alternative
approximation.

The raw source posterior draws already exist read-only in the machine-local
worktree results trees and are indexed by the sealed committed
`section11/` and `section11_smart_home/` bundles. This task is therefore a
pure offline deterministic inspection of retained draws, not an experiment.
If the pre-registered rule below requires sensitivity, this task records the
evidence and **STOPs BLOCKED** without fitting or changing anything; the
smallest human decision is to authorize a separate compared
alternative-approximation sensitivity/model change.

## 2. Frozen source census, dedupe and accounting

### 2.1 Frozen input pins

All are verified before any statistic and again by `--check`; any
absence/mismatch fails with a named error and STOPs BLOCKED (no fetch, no
refit, no results-tree write):

| Input | Frozen SHA-256 / census |
|---|---|
| `fixed_case_studies/stocks/config.py` | `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52` |
| `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` | `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0`, matching its `.sha256` sidecar; 24 origins |
| `fixed_case_studies/confirmation/MANIFEST.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5`; `SHA256SUMS` green; `cells.csv` 96 rows (24 origins x 4 configs) |
| `fixed_case_studies/section11/MANIFEST.json` | `c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc`; `SHA256SUMS` green; `index.csv` `132ef476a855ca4cff511693b6a179fac73101f80b9d974e6f7f827d39398752` (336 rows: 96 per_horizon_errors + 96 predictive_draws + 96 source_posterior + 48 transferred_prior); `diagnostics.csv` `40beb725b93426d662283d4042ec46444f6a206953cea8c2026cbf3a9e75d34b` (24 origin rows) |
| `fixed_case_studies/section11_smart_home/MANIFEST.json` | `a4134ece9292c981933cde21ac5848ada4e02891a2d25d669d66f2ba45b480df`; `SHA256SUMS` green; `index.csv` `465ce7ffb2411d02da7ff13db39d9480a39108edbef53de8161d82eaf1d2a8bf` (63 rows: 18 per_horizon_errors + 18 predictive_draws + 18 source_posterior + 9 transferred_prior); `diagnostics.csv` `d1e9e1455f0f22dbf99d3d4547b84e83a5be0d316ace340ec1107de20c90b08c` (3 split rows: `origin_apr`, `origin_jul`, `primary`) |
| `fixed_case_studies/covariance_evaluation/MANIFEST.json` | `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` |
| `fixed_case_studies/covariance_comparison/DESIGN.md` | `3d6d30d0f129a2dc360538287e8944fbb4df408d4df79ec3f95327ab9450ba11`, matching its `DESIGN.sha256` sidecar |
| `fixed_case_studies/posterior_predictive/DESIGN.md` | `4581f3c71bf9067f307789d7396b77510edece2d03d8af6894eb8275f1549632`, byte-identical to its sidecar pin; `DESIGN.sha256` file sha `17b01aad4820b09be9ee5721874eb4d2d8e1372583e0af8b3dca713ff51b3339` |
| `fixed_case_studies/map_multistart/MANIFEST.json` | `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3` |
| `fixed_case_studies/mechanism/summary/MANIFEST.json` | `28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77` |
| `fixed_case_studies/seasonal_diagnostics/MANIFEST.json` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` |
| Sealed bundles | `confirmation`, `section11`, `section11_smart_home`, `map_multistart`, `historical_provenance`, `negative_control`, `repeated_seeds`, `posterior_predictive`, `negative_transfer`, `four_arm`, `covariance_evaluation`, `seasonal_diagnostics` **and** `reaudit/` all `SHA256SUMS` green; `reaudit/` 46/46 entries from repo root |

`fixed_case_studies/stocks/config.py`, `protocol/CONFIRMATION_ORIGINS.csv` and
its sidecar, `posterior_predictive/DESIGN.md` and its sidecar,
`covariance_comparison/DESIGN.md` and its sidecar, and every sealed bundle stay
byte-identical.

### 2.2 Retained source files (machine-local, read-only)

Primary retained inputs are the NetCDF `source_posterior_*.nc` and
`transferred_prior_*.json` files indexed by the committed `index.csv` rows and
resident read-only in the T-021 stocks confirmation tree and T-022 smart-home
main tree:

- **Stocks (T-021 worktree):**
  `fixed_case_studies/stocks/results/confirmation/source_posterior_*.nc`
  (96 files, one for each `source_posterior` row of `section11/index.csv`) and
  `fixed_case_studies/stocks/results/confirmation/transferred_prior_*.json`
  (48 files, one for each `transferred_prior` row). Each file's SHA-256 must
  equal its committed `index.csv` `sha256`. Every `source_posterior_*.nc` file
  listed in the index must exist; no extra/unindexed `source_posterior_*.nc`
  or `transferred_prior_*.json` file may appear in that directory (stray-file
  gate). The cached source-cache triple
  `.pi/state/worktrees/T-021/fixed_case_studies/stocks/results/confirmation/source_cache/source__<origin>__nuts__seed<source_seed>.{pkl,json,fit_info.json}`
  is **not** used as a primary read for this stage; if present it is
  cross-checked only for `fit_info` SHA-256 against
  `confirmation/MANIFEST.json:source_fits.origins[*].fit_info_sha256` and
  recorded in preflight as an auxiliary consistency check.
- **Smart home (T-022 worktree, temperature source traces):**
  `fixed_case_studies/smart_home/results/main/source_posterior_*.nc` (18 files,
  one for each `source_posterior` row of `section11_smart_home/index.csv`) and
  `transferred_prior_*.json` (9 files, one for each `transferred_prior` row),
  each SHA-256 checked against its committed `index.csv` row; no extra
  unindexed `source_posterior_*.nc` or `transferred_prior_*.json` file may
  appear in that directory. The `temp_cache/temp__{primary,origin_apr,origin_jul}__seed42.{pkl,json}`
  files are the same retained source draw sets; they are not required as
  primary reads (the indexed `.nc` files above are the authoritative retained
  temperature source posteriors).

The retained results trees are read-only: the stage writes nothing there. The
bundle build records SHA-256+byte snapshots of every input file it reads before
and after, proves the two snapshots are equal and that no new source/result
file appeared, and records the snapshot digests in `MANIFEST.json`.

### 2.3 Declared variable order, shapes and digest recomputation

For each source posterior file the declared transferred variables are taken in
the frozen model declaration order:

- stocks: `["lt_0 - slope", "fs_0 - beta"]` with shapes `[]` (size 1) and
  `[12]` (size 12): **13 scalar coordinates** per distinct stock origin;
- smart home: `["fs_0 - beta"]` with shape `[10]` (size 10): **10 scalar
  coordinates** per distinct smart-home draw set.

The source draw block is flattened exactly as
`TimeSeriesModel.transfer_prior` (`src/vangja/time_series.py:1937-1980`):
for each declared variable in declaration order,
`posterior[var].stack(__sample__=["chain", "draw"]).transpose("__sample__", ...)`
then `np.asarray(..., dtype=float).reshape(n_draws, -1)`; concatenate blocks
along axis 1; compute `sha256(np.ascontiguousarray(joint, dtype=np.float64).tobytes())`.
This recomputed `source_draws_sha256` must equal the committed
transferred-prior metadata: `source_posterior` rows in
`section11/index.csv` / `section11_smart_home/index.csv` leave the
`source_draws_sha256` column blank, while the 48 stock + 9 smart-home
`transferred_prior` rows record the values. Every matching
`transferred_prior_*.json` must have `dropped == []`, the declared
variables/shapes, `n_draws`, and `source_draws_sha256` equal to the recomputed
digest, and the 24 / 2 distinct recomputed digests must equal the 24 / 2
distinct values recorded by those translated-prior rows.

### 2.4 Census, collapse and exact expected counts

Dedupe is by **recomputed `source_draws_sha256` equality**, never by filename
alone:

- **Stocks:** 24 distinct origins (`CONFIRMATION_ORIGINS.csv`, 2023-01-01
  through 2024-12-01). `section11/index.csv` has 96 `source_posterior` rows = 24
  origins x 4 config copies (`seasonal_reg_on`, `no_transfer`,
  `transfer_only`, `target_only`). For each origin the 4 copies must yield the
  identical recomputed declared-variable digest; the 24 origin digests must be
  distinct and equal the 24 distinct `source_draws_sha256` values recorded by
  the 48 `transferred_prior` rows (24 origins x 2 transfer configs, both
  configs agreeing per origin). Expected: **24 distinct stock source draw
  sets**; each has 4 source files and 2 transferred_prior rows.
- **Smart home:** 18 `source_posterior` rows = 3 split labels
  (`primary`, `origin_apr`, `origin_jul`) x 3 target seeds (42, 20240816, 7) x
  2 finalist configs (`main`, `no_transfer`). Dedupe by recomputed digest must
  collapse these to **exactly 2 distinct draw sets**: `primary` and
  `origin_apr` share one draw set (12 source files: 2 labels x 3 seeds x 2
  configs; its `transferred_prior` rows are 6 = 2 labels x 3 seeds of `main`);
  `origin_jul` is the other (6 source files; 3 transferred_prior rows of
  `main`). Expected distinct `source_draws_sha256` values among the 9
  `transferred_prior` rows: **exactly 2** (6 rows shared + 3 rows `origin_jul`).
  The 3 split rows of `section11_smart_home/diagnostics.csv` must collapse to
  those same 2 draw sets (`primary` and `origin_apr` identical diagnostic
  values; `origin_jul` distinct draw set).

Stable source ids:

- stocks: `stocks::<origin>` (e.g. `stocks::2023-01-01`);
- smart home: `smart_home::<labels joined by '+' in sorted order>` over all
  split labels sharing the recomputed digest (expected
  `smart_home::origin_apr+primary` and `smart_home::origin_jul`);
- scalar cell id: `<source_id>::<variable>::<scalar_index>` (for `lt_0 -
  slope::0` and `fs_0 - beta::0..11` / `::0..9`).

**Exact expected accounting (frozen):** 24 stock sources x 13 declared scalars
= **312 stock scalar rows**; 2 smart-home sources x 10 declared scalars = **20
smart-home scalar rows**; total **26 distinct source draw sets** and **332
scalar rows**. All declared variables/scalars must be present with **0 silent
drops**, no extra cells, no duplicates. Any missing/mismatched declared
variable, shape, source draw file, digest, count, index row or diagnostics row
fails with a named path/digest/cell error and STOPs BLOCKED.

## 3. Source usability gate (frozen thresholds)

The source posterior usability gate reuses
`fixed_case_studies/covariance_comparison/compare.py:52-60,352-377` exactly
(strict, missing = not usable):

- `max_r_hat < 1.01`
- `min_ess_bulk > 400.0`
- `min_ess_tail > 400.0`
- `min_bfmi > 0.3`
- `n_divergences <= 0`
- `n_max_tree_depth_hits <= 0`

Diagnostics come from the committed `section11/diagnostics.csv` (stocks, keyed
by origin) and `section11_smart_home/diagnostics.csv` (smart home, keyed by
split label). Committed expected verdicts: **24/24 stocks sources are
under-mixed / 0 usable** (max R-hat 1.0737-1.4595, min ESS-bulk 4.3546-37.6759,
974-992/1000 tree-depth hits, 0 divergences) and **2/2 distinct smart-home
temperature sources are well mixed on these thresholds** (max R-hat 1.0054,
min ESS-bulk 3801, 0 divergences; `primary` = `origin_apr` values).
Consequences pre-registered here:

- The **2 distinct smart-home sources** are `evidence_eligible=true`: their
  marginal shape statistics are descriptive posterior-shape diagnostics on
  retained draws from sources that pass the strict gate.
- The **24 stocks sources** are `evidence_eligible=false` and
  `descriptive_only=true`: their shape statistics are computed on retained
  under-mixed draws and reported descriptively only; they **cannot be read as
  posterior skewness/multimodality evidence** and do **not** enter the
  mechanical trigger in §5. Their flags are still reported per scalar/source
  and summarised as descriptive (never silently hidden).
- All sources' shape statistics are descriptive sample statistics on retained
  draws; no source is pooled with another source into a claimed posterior, and
  no cross-source pooling of draws is performed.

## 4. Pre-registered shape statistics (unitless, exact formulas)

For each declared scalar coordinate the input vector is the flattened
`chain x draw` sample `x = (x_1, ..., x_n)` in the same chain-then-draw order
used for `source_draws_sha256`; no thinning, no sub-sampling, no pooling across
sources or coordinates. Stocks have `n = 1000` (2 chains x 500 draws), smart
home has `n = 2000` (2 chains x 1000 draws). All inputs must be finite; any
non-finite declared draw fails the source-file gate with a named error before
statistics.

Define `mean = (1/n) sum_i x_i`, `sd = sqrt((1/(n-1)) sum_i (x_i - mean)^2)`
(sample standard deviation, `ddof=1`; matches the `transfer_prior` covariance
convention), and central moments `m_k = (1/n) sum_i (x_i - mean)^k` for
`k = 2, 3, 4`.

1. **Skewness (adjusted Fisher-Pearson sample skewness, unitless `g1`):**
   `g1 = sqrt(n*(n-1))/(n-2) * m3 / m2^(3/2)`.
   Defined iff `n >= 3` and `m2 > 0`.
2. **Excess kurtosis (bias-corrected Fisher sample excess kurtosis):**
   `g2 = ((n-1)/((n-2)*(n-3))) * ((n+1)*(m4/m2^2 - 3) + 6)`.
   Defined iff `n >= 4` and `m2 > 0`.
3. **Sarle bimodality coefficient (unitless `BC`):**
   `BC = (g1^2 + 1) / (g2 + 3)`.
   Defined iff both `g1` and `g2` are defined and `g2 + 3 > 0`.

**Operational definition and BC caveat.** `bimodal=true` means only that the
pre-registered Sarle coefficient using the stated bias-corrected `g1`/`g2`
is `>= 5/9`. Sarle's BC is a moment-based heuristic, **not a multimodality
test**, was not calibrated for these Vangja posteriors, and can be driven by
skewness or heavy tails rather than a true second mode. This limit is
recorded in `protocol_gaps.csv` and in the `non_claims` of
`sensitivity_decision.json`; the formula/threshold/mapping are unchanged.

**Guards (frozen before computation):**

- `n < 3`: `g1 = null`, `skew_reason = "insufficient_n"`; `n < 4`:
  `g2 = null`, `BC = null`, `bc_reason = "insufficient_n"`.
- `m2 <= 0` (zero variance; includes all-equal draws): `sd = 0`, `g1 = null`,
  `g2 = null`, `BC = null`, reasons `"zero_variance"`; no division is ever
  performed.
- Any non-finite `g1`, `g2` or `BC` is recorded as `null` with reason
  `"nonfinite"`.
- `g2 + 3 <= 0` (or non-finite denominator): `BC = null`, reason
  `"nonpositive_denominator"`.
- An undefined/guarded statistic has `strong_skew=false` / `bimodal=false`
  (never silently treated as evidence of strong skewness/bimodality); the
  guard reason is recorded on the row and counted in the summary
  (`n_undefined_skewness`, `n_undefined_bimodality`). The real panel has
  `n=1000/2000` and finite draws, so no guard is expected to fire; any guard
  firing on a declared usable-source scalar is disclosed, never hidden.

**Numeric thresholds (frozen before computation):**

- **Strong skewness:** `|g1| >= 1.0` (`SKEWNESS_THRESHOLD = 1.0`, inclusive).
- **Bimodality / multimodality:** `BC >= 5/9`
  (`BIMODALITY_THRESHOLD = 5/9 = 0.5555555555555556`, inclusive; Sarle's
  uniform reference value).
- A scalar is **flagged** iff (`g1` defined and `|g1| >= 1.0`) **or** (`BC`
  defined and `BC >= 5/9`). `strong_skew` and `bimodal` flags are recorded
  separately as well as `flagged`.

Thresholds are echoed in `MANIFEST.json`, `parameter_shape_summary.csv`,
`summary_by_source.csv`, `accounting.csv` and `sensitivity_decision.json`,
and `--check` fails if any recorded threshold or decision wiring differs from
these frozen constants.

## 5. Aggregation and mechanical decision rule (frozen)

No post-hoc scalar selection or cherry-picking: **every** declared scalar
coordinate of the frozen transferred variables enters the per-source rule, and
no coordinate is dropped or re-weighted. No pooling across sources into a
claimed posterior.

- Per source draw set: `source_flagged = true` iff at least one of its
  declared scalar coordinates has `flagged = true` (13 stock scalars; 10
  smart-home scalars). Counts/fractions and `max |g1|` / `max BC` are reported
  per source and per study x variable.
- **Evidence-eligible set:** sources with `source_usable = true` under §3.
  Under-mixed stocks sources are reported (`descriptive_only=true`) but do not
  enter the trigger.
- **Mechanical decision mapping** (applied mechanically to the computed
  evidence; no discretionary override after seeing values):
  1. If `n_evidence_eligible_sources == 0`, **or** any evidence-eligible
     source has an undefined `g1` or `BC` on any declared scalar (guard
     fired), -> **`inconclusive`**. Smallest human decision: authorize a
     source refit/valid source panel or accept that the inspection cannot
     decide; STOP BLOCKED.
  2. Else if any evidence-eligible source has `source_flagged = true` ->
     **`sensitivity_required`**. Record the triggering source ids, scalar
     cell ids, statistics/thresholds and evidence in
     `sensitivity_decision.json`; do not fit, do not change model/src/config,
     and **STOP BLOCKED** naming the smallest decision: authorize a separate
     pre-registered compared alternative-approximation sensitivity/model
     change for the flagged transferred variables/sources (no fit in this
     task; P1-11 remains open).
  3. Else (at least one evidence-eligible source, all defined, none flagged)
     -> **`sensitivity_not_required`**. Rationale: no evidence-eligible
     (well-mixed) source posterior has any declared transferred scalar with
     `|g1| >= 1.0` or `BC >= 5/9`; moment matching is not indicated by the
     pre-registered shape rule on the usable evidence. Residual risk is
     recorded explicitly: the outcome is scoped to the **2 usable smart-home
     temperature draw sets** (same temperature model, same seed 42,
     overlapping context windows; not independent studies or populations); 24/24 stocks
     sources are under-mixed (0 usable), so their shape statistics are
     descriptive-only on retained draws with no posterior-validity claim and
     do not establish absence of skewness/multimodality for stock transfer;
     only 2 distinct smart-home source draw sets exist over 3 split labels;
     the inspection is marginal-only (joint dependence/multimodal structure
     not tested); shape point estimates use autocorrelated MCMC draws with no
     uncertainty intervals; smart-home diagnostics are recomputed from
     retained draws with `fit_info_sha256=null`; no alternative approximation
     or compared model was run; neither moment matching nor the absence of
     any future sensitivity need is validated; one frozen source panel; no
     covariance, joint-vs-marginal, calibration, coverage, CRPS, PIT,
     sharpness, interval-validity, accuracy, significance, causal, selection,
     ranking, re-scoring, seed-distribution, §11 or new-confirmation claim.

The decision outcome does **not** authorize any fit or model/src/config
change. Only on `sensitivity_not_required` does this task proceed to a closure
PR; on `sensitivity_required` or `inconclusive` the evidence is recorded and
the task STOPs BLOCKED.

## 6. Thin deliverable bundle and fixed point

Committed bundle `fixed_case_studies/parametric_sensitivity/`:

| File | Expected content / rows |
|---|---|
| `DESIGN.md` | this pre-registered design |
| `DESIGN.sha256` | sha256 sidecar of `DESIGN.md` |
| `README.md` | deterministic rendered narrative citing bundle files + MANIFEST sha; limits and non-claims |
| `source_inventory.csv` | **26 rows** = 24 stock + 2 smart-home distinct source draw sets; study, labels, origin/split labels, source method/seed, n_chains/n_draws_per_chain/n_draws, diagnostics fields, strict usability verdict/gate failures, source file paths+sha256 (and count), transferred_prior row count/sha & `source_draws_sha256`, declared variables/sizes/scalars, evidence_eligible/descriptive_only |
| `parameter_shape_summary.csv` | **332 rows** = 312 stock + 20 smart-home scalar cells: source_id, study, labels, variable, scalar_index, n, mean, sd, skewness (`g1`), `|g1|`, excess_kurtosis (`g2`), bimodality_coefficient (`BC`), threshold columns, strong_skew/bimodal/flagged, guard reasons, source_usable/evidence_eligible/descriptive_only |
| `summary_by_source.csv` | **26 rows** per source: declared scalar count, counts/fractions flagged (strong skew, bimodal, either), max `|g1|`, max `BC`, usability/evidence-eligible/descriptive-only, source_flagged, counts_toward_decision |
| `accounting.csv` | **4 rows** (stocks `lt_0 - slope`, stocks `fs_0 - beta`, smart_home `fs_0 - beta`, `total`): expected/accounted sources and scalars, dropped scalars (=0), flagged counts/fractions, max `|g1|`/`BC`, eligible/descriptive counts, max tolerance checks; proves 24 x 13 + 2 x 10 = 332 scalar rows with 0 drops |
| `sensitivity_decision.json` | pre-registered rule/thresholds, counts, per-source/trigger evidence, `decision` in `sensitivity_not_required` / `sensitivity_required` / `inconclusive`, rationale, residual risk, smallest decision (when required/inconclusive), explicit no-fit/no-alternative-approximation/no-model-change/no-protocol-amendment flags and non-claims |
| `protocol_gaps.csv` | explicit gaps/limits: 0/24 stocks sources usable/under-mixed; stock shape statistics descriptive only; 3 smart-home split labels collapse to 2 draw sets; decision scope is only the 2 usable smart-home temperature draw sets (same model/seed, overlapping context windows; not independent studies/populations); marginal-only inspection (joint dependence not tested); autocorrelated MCMC draws with no uncertainty intervals; smart-home diagnostics recomputed from retained draws with `fit_info_sha256=null`; Sarle BC is a moment-based heuristic not a multimodality test/calibration; one frozen source panel; no new fit; no alternative approximation run; no full-panel/other-study claim; no paper/CLAIMS; machine-local retained draws + clone fixed-point ceiling |
| `failures.csv` | header-only (`failure_id,source_id,study,stage,error`) when 0 failures (normally 0; any failure aborts with named error, never silently dropped) |
| `MANIFEST.json` | schema, task_id, base_sha, code_head_sha, branch, stage, exact commands/environment, seeds (none drawn; frozen base seed 42 unused), DESIGN sha, frozen input digests incl every retained source/transferred prior digest and snapshot digests, source_draws_sha256 per source, counts, thresholds, decision summary, non-claims, bundle file digests, fixed-point statement |
| `SHA256SUMS` | sha256 of every bundle file except `SHA256SUMS` itself (and `MANIFEST.json` is included); fixed point = `MANIFEST.json` + `SHA256SUMS` |

No raw payloads, `.nc`, `.npz`, `.pkl`, posterior draws, units or forecasts are
committed. All reported numbers cite a committed bundle file plus the
`MANIFEST.json` sha256 and are recomputable from committed tables / frozen
sources.

**Fixed-point ceiling:** `--check` verifies DESIGN sha/sidecar, frozen input
hashes, sealed-bundle `SHA256SUMS`, accounting/counts, thresholds/decision
wiring, MANIFEST/SHA256SUMS fixed point and (when the machine-local retained
source trees are present) deterministic byte-identical table recomputation
from the retained sources; on mismatch it exits non-zero naming the
source/cell/row/field. A clean clone cannot read the gitignored machine-local
retained draws, so clone verification is limited to committed index hashes,
tables, frozen inputs and the fixed point; a coordinated rewrite of all
tables + MANIFEST + README + SHA256SUMS has the same fixed-point ceiling as
other frozen bundles.

## 7. Stage interface (`fixed_case_studies/stocks/15_parametric_sensitivity.py`)

- `--preflight`: verify base/frozen inputs/sealed bundles/indices/diagnostics/
  retained source draws/digest recomputation/dedupe/disk (>= 3 GB free) and
  active-experiment count == 0; write machine-readable
  `.pi/artifacts/tasks/T-036/preflight.json` with every input hash, census,
  source usability verdict and expected scalar count (332); any
  absence/mismatch fails named and STOPs BLOCKED (no fetch/refit/results-tree
  write).
- `--plan`: computes **no** shape statistic; writes a deterministic `plan.json`
  + gate-shaped `plan_manifest.json` enumerating the 24 stock + 2 smart-home
  source draw sets, declared variables/shapes/scalars and 332 stable cell ids,
  input paths+digests, `source_draws_sha256` cross-checks, pre-registered
  formulas/thresholds and expected output files/counts. Two runs are
  byte-identical.
- `--build` / `--collect` (aliases): verify DESIGN sha and every input hash;
  read retained source posteriors read-only (pre/post snapshots equal); compute
  the pre-registered statistics; apply the frozen decision rule mechanically;
  write the committed bundle + `MANIFEST.json` + `SHA256SUMS` deterministically
  (two runs byte-identical); no fit/network/results-tree write; no
  selection/ranking/re-scoring flag and no `--max-stocks`/`--horizon-days`
  override.
- `--check`: verify DESIGN sha/sidecar, frozen inputs, input digests,
  accounting/counts, deterministic byte-identical table recomputation when the
  retained source trees are present, thresholds/decision wiring,
  MANIFEST/SHA256SUMS fixed point; never writes the bundle or results tree;
  exits non-zero naming the row/cell/source/field on mismatch.

## 8. Explicit non-claims

No new fit/refit/sampler/ADVI/MAP/NUTS source or target fit; no data
fetch/network/GPU/HPC; no protocol/frozen/config/src/model/transfer-potential
change; no alternative-approximation or compared-model run; no claim that
moment matching is validated or that sensitivity is never needed; `bimodal`
means only the Sarle moment-ratio heuristic `BC >= 5/9`, not a statistical
test of multimodality or a calibrated posterior-shape classification;
inspection is marginal-only with autocorrelated draws and no uncertainty
intervals; the decision is scoped to the 2 usable smart-home temperature
draw sets (same model/seed, overlapping context windows, not independent
studies/populations); no posterior-validity claim for under-mixed stocks
sources; no covariance or
joint-vs-marginal transfer claim (T-034 `no_empirical_claim`); no
calibration/coverage/CRPS/PIT/sharpness/interval-validity claim (P2-1); no
seasonal-potential claim (P1-8); no forecast accuracy/significance/
seed-distribution/causal/multiplicity claim; no configuration selection,
ranking or re-scoring; no §11/new-confirmation claim; one frozen panel only
(24 stock origins / 2 distinct smart-home draw sets), no cross-source pooling;
no `paper/**` or `CLAIMS.json` edit.
