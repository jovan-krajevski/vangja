# Calibration and uncertainty analysis (T-037 / PLAN P2-1) — pre-registered design

- **Task:** T-037, `Vangja-project/REVIEW/PLAN.md:320-327` (P2-1) and
  `Vangja-project/REVIEW/PROTOCOL.md:299-308` (§12).
- **Base sha:** `32bdaadc1a474ee92df0a2462778abf8a98a07ff` (T-036 / PR-065 merge);
  branch `work/T-037-p21-calibration`.
- **Status:** pre-registered **before any diagnostic statistic is computed**.
  The sha256 of this file is committed as
  `fixed_case_studies/calibration/DESIGN.sha256`; `--preflight`, `--plan`,
  `--build`/`--collect` and `--check` verify the sidecar and refuse a mismatch.
  The design commit precedes the first computed statistic and the bundle
  build. Any pre-run correction is made before any statistic is computed, with
  a new DESIGN sha and disclosure; never after results.
- **Scope:** diagnostic-only **post-hoc** analysis of **retained stored
  artifacts**. Confirmation outcomes were already observed at T-012/T-008.
  No new fit, sampler, ADVI/MAP/NUTS run, source/temperature/target refit,
  alternative approximation, compared model, data fetch, network, GPU/HPC,
  results-tree write, or `src`/model/config/frozen/protocol/paper edit. No
  protocol amendment. No selection, ranking or re-scoring. The stage is
  `calibration`, the analysis id is `calibration_analysis`, and it is a
  results-tree-free analysis: it reads retained payloads read-only and writes
  only the committed thin bundle `fixed_case_studies/calibration/`.

## 1. Question and scope

PROTOCOL §12 asks, from stored artifacts, for: predictive-interval coverage;
interval width and sharpness; CRPS; log predictive score where stable;
calibration by horizon and by target; transfer-vs-no-transfer uncertainty;
overconfidence from transferred priors; negative-transfer uncertainty; seed
sensitivity; and source-approximation sensitivity. This design fixes the exact
census, artifact-class gate, formulas, thresholds, guards, strata and
accounting before any statistic is computed. Every §12 item is either reported
with the frozen formula and accounted rows, or listed in `protocol_gaps.csv`
with evidence; no silent omission.

## 2. Frozen inputs and preflight

All inputs are read-only; every path is sha256-verified and snapshotted before
and after a build (pre/post snapshot; any change fails named and STOPs).

### 2.1 Frozen pins

| input | sha256 |
|---|---|
| `fixed_case_studies/stocks/config.py` | `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52` |
| `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` + sidecar | `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0` |
| `confirmation/MANIFEST.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` |
| `confirmation/cells.csv` (96 rows) | `ef13c1ce94310831dafe4da39e040798509fbb35021706fba59cff7729158562` |
| `section11/MANIFEST.json` | `c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc` |
| `section11/index.csv` (336 rows: 96 per_horizon_errors, 96 predictive_draws, 96 source_posterior, 48 transferred_prior) | `132ef476a855ca4cff511693b6a179fac73101f80b9d974e6f7f827d39398752` |
| `section11/diagnostics.csv` (24 rows) | `40beb725b93426d662283d4042ec46444f6a206953cea8c2026cbf3a9e75d34b` |
| `section11/requirements.csv` | `03390d6796aa15c0e00173533028d8021e9c88816dfe7b0dcc673891921df597` |
| `section11_smart_home/MANIFEST.json` | `a4134ece9292c981933cde21ac5848ada4e02891a2d25d669d66f2ba45b480df` |
| `section11_smart_home/index.csv` (63 rows: 18/18/18/9) | `465ce7ffb2411d02da7ff13db39d9480a39108edbef53de8161d82eaf1d2a8bf` |
| `section11_smart_home/diagnostics.csv` | `d1e9e1455f0f22dbf99d3d4547b84e83a5be0d316ace340ec1107de20c90b08c` |
| `posterior_predictive/MANIFEST.json` | `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476` |
| `posterior_predictive/DESIGN.md` | `4581f3c71bf9067f307789d7396b77510edece2d03d8af6894eb8275f1549632` (sidecar sha `17b01aad4820b09be9ee5721874eb4d2d8e1372583e0af8b3dca713ff51b3339`, byte-identical) |
| `posterior_predictive/index.csv` (10 rows) | `72b60f0a68152c53f75654f66d458f418ac5a43f2af25ce114e64d118f235fe2` |
| `repeated_seeds/MANIFEST.json` | `f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3` |
| `repeated_seeds/DESIGN.md` | `10f0996772771fbc880e85c86c3ddf8512af53431ab65987275403fc62638c3b` |
| `covariance_evaluation/MANIFEST.json` | `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` |
| `covariance_comparison/DESIGN.md` (sha256 also recorded in its `DESIGN.sha256`, sidecar sha `caeb17349b72bd666356b55e81acb99f8a3d886ad19df09591f0445af25b50e5`; this directory is not in the `SHA256SUMS` bundle list) | `3d6d30d0f129a2dc360538287e8944fbb4df408d4df79ec3f95327ab9450ba11` |
| `mechanism/summary/MANIFEST.json` | `28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77` |
| `map_multistart/MANIFEST.json` | `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3` |
| `negative_control/MANIFEST.json` | `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d` |
| `negative_transfer/MANIFEST.json` | `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3` |
| `four_arm/MANIFEST.json` | `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1` |
| `seasonal_diagnostics/MANIFEST.json` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` |
| `parametric_sensitivity/MANIFEST.json` | `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` |

Sealed bundles `confirmation`, `section11`, `section11_smart_home`,
`map_multistart`, `historical_provenance`, `negative_control`,
`repeated_seeds`, `posterior_predictive`, `negative_transfer`, `four_arm`,
`covariance_evaluation`, `seasonal_diagnostics`, `parametric_sensitivity` and
`reaudit` must pass `sha256sum -c SHA256SUMS` (entry counts
11/8/9/16/21/14/9/8/11/9/13/13/11/46; `reaudit` from the repo root) before and
after.

### 2.2 Retained stored artifacts (machine-local, read-only)

- Stocks section11 results root (T-021 worktree
  `fixed_case_studies/stocks/results/confirmation/`): 96
  `predictive_draws_<tag>.npz` + 96 `per_horizon_errors_<tag>.csv`.
- Smart-home section11 results root (T-022 worktree
  `fixed_case_studies/smart_home/results/main/`): 18 + 18 files.
- Posterior-predictive results root (T-031 worktree
  `fixed_case_studies/stocks/results/posterior_predictive/`): 10
  `predictive_draws_*.npz` + 10 `per_horizon_errors_*.csv` (20 files), plus
  10 cell manifests and 10 `source_posterior_*.nc` named by
  `posterior_predictive/index.csv`, and **5** `transferred_prior_*.json`
  (stocks `seasonal_reg_on`, `transfer_only`; smart-home `main` × 3 splits).
  The other 5 cells (`no_transfer`, `target_only`, and `no_transfer`
  smart-home × 3 splits) have the structural no-transfer prior absence
  (`transferred_prior_path` blank) — that structural absence is expected and
  is not a missing-file STOP. `predictive_draws`, `source_posterior`, cell
  manifests and (where present) `transferred_prior` digests are verified from
  `posterior_predictive/index.csv` columns and `MANIFEST.json:payloads`;
  `posterior_predictive/index.csv` has no `per_horizon_errors` rows, so the
  10 per-horizon-errors digests are verified from
  `posterior_predictive/MANIFEST.json:payloads.<tag>.files.per_horizon_errors`
  (and cross-checked against the cell manifests). Every digest and payload
  shape/label must match.
- Optional chosen stored inputs: committed `covariance_evaluation/cells.csv`,
  `paired_summary.csv`, `paired_summary.json`, `protocol_gaps.csv`,
  `classification.csv` and `repeated_seeds/summary_by_config.csv`,
  `per_origin_summary.csv`, `smart_home_seed_variability.csv` (all verified
  through their sealed bundle `SHA256SUMS`); plus `confirmation/paired_confirmation.csv`
  and `confirmation/paired_confirmation__transfer_only__target_only.csv`.
  When the T-034 covariance-evaluation results tree is present on the machine,
  its 48 retained `predictive_draws_*` and 48 `per_horizon_errors_*` files are
  also sha256-verified against `covariance_evaluation/cells.csv`; absence of
  that optional results tree is recorded only in the gitignored
  preflight/work artifacts, never fetched, and never affects the committed
  bundle: two `--build` runs are byte-identical whether or not the optional
  results tree exists on the host.

Preflight fails with a named error and STOPs on any missing file, wrong
sha256, wrong index/manifest/diagnostics/requirements row count, wrong
inventory role counts, bad sealed-bundle sum, stray source `.py` file in the
census, free disk < 3 GB, or any active experiment (`queued|running|
collecting|requeue_requested`). It writes
`.pi/artifacts/tasks/T-037/preflight.json` before any computation.

### 2.3 Main predictive census and dedupe (pinned)

| panel | cells | distinct prediction sets | predictive + per-horizon files |
|---|---:|---:|---:|
| stocks section11 (24 origins × 4 configs: `seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only`) | 96 | 96 | 192 |
| smart_home section11_smart_home (2 configs `main`,`no_transfer` × 3 splits `primary`,`origin_apr`,`origin_jul` × 3 seeds 42/20240816/7) | 18 | 12 | 36 |
| posterior_predictive (4 stocks at 2023-01-01 configs `seasonal_reg_on` seed42, `no_transfer` seed43, `transfer_only` seed44, `target_only` seed45; 6 smart_home = 2 configs × 3 splits, seed 42) | 10 | 8 | 20 |
| **total** | **124** | **116** | **248** |

`primary` and `origin_apr` are the identical frozen smart-home split. For each
`(config, target_seed)` in section11_smart_home (6 pairs) and for each config
in the posterior_predictive smart-home panel (2 pairs) the predictive-draws
and per-horizon-errors files must be byte-identical by sha256 between
`primary` and `origin_apr`; a mismatch is a named STOP. Duplicate cells are
kept as rows in `cells.csv` (124 rows) with `duplicate_of` naming their
canonical (`primary`) tag and `is_canonical=false`; every aggregate table and
contrast uses only canonical distinct cells (12 smart-home section11 sets,
4 smart-home ADVI sets, 96 stocks section11 sets, 4 stocks ADVI sets = 116
distinct sets). The 114 MAP-heuristic cells (96 + 18) are never aggregated
with the 10 posterior-predictive cells. Zero silent drops: every declared cell
and both of its files appear in `cells.csv` and `accounting.csv`; absence is a
named failure, not a drop.

## 3. Artifact-class separation and sealed non-claim reconciliation

The sealed bundles and the writer distinguish two classes:

- **Class A — proper probabilistic scoring only:**
  `posterior_predictive` / `inference_class=vi_meanfield` /
  `usable_for_interval_scores=true` / `includes_observation_noise=true`
  (10 cells, 8 distinct prediction sets; mean-field ADVI, 200 draws, 2000 VI
  iterations, 10-cell partial panel). Only these draws are eligible for
  coverage, sharpness, CRPS, PIT and log predictive score.
- **Class B — not scored:**
  `map_residual_heuristic` / `inference_class=map_point` /
  `usable_for_interval_scores=false` (96 + 18 = 114 cells). These are **not**
  posterior predictives. The sealed `section11/README.md` and
  `section11_smart_home/README.md` non-claims state they are not usable for
  interval scores and "must not be scored as intervals (no CRPS, PIT,
  coverage, sharpness)".

**Resolution (pre-declared):** Class B draws are **not scored** — neither
probabilistically nor as a heuristic-only diagnostic. They are verified
(sha256, shape, label, inference class, `usable_for_interval_scores=false`,
finite) and accounted in `cells.csv`/`accounting.csv` with status
`accounted_not_scored_artifact_class`. Two `protocol_gaps.csv` rows record
this: `map_heuristic_non_scoring_resolution` (sealed non-claim; no
probabilistic score computed) and `map_heuristic_interval_calibration`
(delivered MAP-heuristic calibration cannot be validated without new
posterior-predictive/NUTS target fits; no refit is performed here).
`fixed_case_studies/README.md` §3.10's earlier "empirical coverage/width of
MAP intervals remains planned P2-1" is resolved by this non-scoring
reconciliation; the gap is named, not silently dropped.

Optional stored `covariance_evaluation` and `repeated_seeds` tables are
Class B/MAP or point-accuracy evidence; they are used only in the pre-declared
sensitivity operationalizations below and never enter coverage/CRPS/PIT/
sharpness. No pooling or blending across artifact classes or across the stocks
and smart_home panels.

**Mechanical class gate.** Before any score is computed the stage asserts, per
cell: `predictive_draws` (plus source/manifest/prior where present) sha256
matches its `posterior_predictive/index.csv` row and `MANIFEST.json:payloads`,
and `per_horizon_errors` sha256 matches
`MANIFEST.json:payloads.<tag>.files.per_horizon_errors`; npz
`label=="posterior_predictive"`,
`inference_class=="vi_meanfield"`,
`usable_for_interval_scores==True`,
`includes_observation_noise==True`; a `map_residual_heuristic` /
`map_point` / `usable_for_interval_scores=false` cell is refused for scoring
with a named error; `n_draws >= 2`. A Class B cell is never passed to any
scoring function.

## 4. Pre-registered operational definitions, formulas, thresholds, guards

All constants in this section are frozen before computation. `M = number of
predictive draws` (200 in the stored panel), `y` the stored truth in the
aligned per-horizon-errors row, `x_1..x_M` the stored predictive draws for the
same `(series, h)` point, in stored units (the stored npz draws and stored
`y` are on the same stored target scale; no rescaling, no model call, no
imputation).

### 4.1 Alignment and evaluation point

For each Class A cell: map each row of `per_horizon_errors_<tag>.csv` to
`draws[:, g, h-1]` where `g` is the index of the row's `series` in the npz
`series` array (and `group_codes[g] == row.group_code`), `h` the row's 1-based
calendar-day horizon, `1 <= h <= H` (`H = draws.shape[2]`), and
`ds[h-1] == row.ds` (date equality). Require `draws.shape[0] == n_draws`.
A failed alignment check excludes that point with guard `alignment_mismatch`
(blank statistic, counted in `accounting.csv`/`failures.csv`; expected 0). A
point is an evaluation point `(cell, series, h, ds)`.

### 4.2 Guards (per point, applied before any statistic)

- `nonfinite`: any `x_i` or `y` non-finite -> all statistics undefined, point
  excluded and counted.
- `insufficient_draws`: `M < 2` -> all statistics undefined.
- `zero_variance`: `max(x) - min(x) == 0.0` -> flag; coverage, width, CRPS and
  PIT are still defined (CRPS = `|x_1 - y|`, width = 0, interval point mass);
  log score is undefined `zero_variance`.
- `horizon_out_of_range`: `h` outside `1..365` -> excluded and counted.
- Probability invariant: nominal levels are strictly in `(0,1)` and quantile
  probabilities `(1-level)/2`, `1-(1-level)/2` in `(0,1)`; a violation is a
  named design/code error, never silently clamped.
- Minimum-n: `MIN_N_POINTS = 10` defined points per reported aggregate stratum
  (or `MIN_PAIRED_UNITS = 2` paired series for a contrast). If below the
  minimum, the aggregate metric is blank and flagged `insufficient_n`; counts
  are always reported. No imputation.
- Aggregates always report `n_points`, `n_scored` (defined), `n_excluded`,
  `n_undefined` and guard counts.

### 4.3 Nominal levels, coverage, overconfidence, sharpness

- `LEVELS = (0.50, 0.80, 0.90, 0.95)`; `PRIMARY_LEVEL = 0.95`.
- Equal-tailed predictive interval: `q_low = quantile(x, (1-level)/2)`,
  `q_high = quantile(x, 1-(1-level)/2)` using NumPy `method="linear"` on the
  unsorted/stored draw vector. Covered = `q_low <= y <= q_high` (inclusive).
- Point interval width `w = q_high - q_low`.
- Empirical coverage of a stratum = mean of the covered indicator over defined
  points. **Overconfidence delta = nominal_level − empirical_coverage**
  (positive = overconfident: nominal coverage exceeds empirical coverage).
- Sharpness = distribution of `w` over defined points: mean, median, 25%
  quantile (`q25`), 75% quantile (`q75`) with NumPy `method="linear"`.

### 4.4 CRPS (proper, exact empirical/quantile formula)

For the `M` predictive draws sorted ascending `x_(1) <= ... <= x_(M)`:

```
CRPS(P, y) = (1/M) * sum_{i=1..M} |x_i - y|
             - (1/M^2) * sum_{i=1..M} (2*i - M - 1) * x_(i)
```

Guards: `nonfinite` or `M < 2` -> undefined; `zero_variance` is defined
(CRPS = `|x_1 - y|`) and flagged; if the computed value is `< -1e-12` flag
`negative_crps` and leave blank (mathematically impossible; never clamp a
material negative). Aggregate: mean, median, q25, q75, n, undefined counts.

### 4.5 Log predictive score (where stable)

Gaussian KDE on the `M` draws with Silverman bandwidth
`bw = max(1.06 * sd(x, ddof=1) * M^(-1/5), 1e-12)`:

```
f(y) = (1/M) * sum_i (1/(bw*sqrt(2*pi))) * exp(-0.5*((y - x_i)/bw)^2)
log_score = ln f(y)
```

Stability guards: `sd <= 0` (`zero_variance`), `bw < 1e-9`
(`bandwidth_below_threshold`), non-finite density or `f(y) < 1e-12`
(`density_below_threshold` / `nonfinite`), `nonfinite` draws/truth,
`M < 2` (`insufficient_draws`) -> log score undefined (blank, flagged,
counted). Defined values are aggregated mean/median/q25/q75/n, **conditional on the
`f(y) >= 1e-12` density guard** (undefined counts reported in every row).
Reported in `log_score_summary.csv` (a required extra §12 table included in
`MANIFEST.json`, `SHA256SUMS`, `--check` and the bundle README) with the same
strata as CRPS. Log score, CRPS and width magnitudes are on the **stored
scaled units** (stocks rescaled to the S&P training range; smart home kW) and
are **not comparable across studies**.

### 4.6 PIT (descriptive only)

Mid-rank PIT `u = (#{x_i < y} + 0.5 * #{x_i == y}) / M` over defined draws.
`K = 10` equal-width buckets: bucket `k = min(floor(u*10), 9)`, `k=0..9`,
expected proportion `0.1` each. Pre-registered descriptive uniformity
diagnostic: for each stratum report the 10 bucket counts/proportions, max
absolute bin deviation `max_k |p_k - 0.1|`, mean absolute deviation
`(1/10) * sum_k |p_k - 0.1|`, mean/median/q10/q90 PIT, n. **No** p-value,
significance, or calibrated-validity claim; a PIT histogram is reported
descriptively only.

### 4.7 Strata, horizon bins, target rows, dependence

- Reported strata for coverage/sharpness:
  `(study, origin_or_split, artifact_class, config, prior_regime, nominal_level,
  horizon_bin)`; for CRPS/log score:
  `(study, origin_or_split, artifact_class, config, prior_regime,
  horizon_bin)`; for PIT: `(study, origin_or_split, class, config,
  prior_regime, horizon_bin='all')`. `origin_or_split` is `2023-01-01` for the
  stocks panel and the canonical split label (`primary` or `origin_jul`) for
  smart home, so the two smart-home canonical splits are never pooled across
  overlapping test dates. `prior_regime` is `transferred_prior` for configs
  with a transfer potential (`seasonal_reg_on`, `transfer_only`, `main`) and
  `no_transfer_prior` for `no_transfer`, `target_only`. Rows are produced for
  each horizon bin and an `all` row (`horizon_bin="all"`). Stocks and smart
  home are always separate; no cross-panel pooling.
- Horizon bins on the calendar-day step `h` (frozen):
  `1-30` (`1 <= h <= 30`), `31-90` (`31 <= h <= 90`), `91-180` (`91 <= h <= 180`),
  `181-365` (`181 <= h <= 365`), plus `all`.
- `horizon_calibration.csv`: daily `h` axis at `PRIMARY_LEVEL=0.95` per
  `(study, origin_or_split, config, h)`: `n_points`, `n_scored`,
  `coverage_95`, `overconfidence_delta_95`, `width_mean`, `crps_mean`,
  `log_score_mean`, flags. Aggregated over canonical distinct cells of
  Class A.
- `target_calibration.csv`: per `(study, canonical cell, config, target
  series)` at `PRIMARY_LEVEL=0.95`: `n_points`, `n_scored`, `n_excluded`,
  `coverage_95`, `overconfidence_delta_95`, `width_mean`, `width_median`,
  `crps_mean`, `crps_median`, `log_score_mean`, `pit_mean`, flags. Small-n
  guard `MIN_N_POINTS=10` blanks the metrics and flags `insufficient_n`.
- Aggregates use the 8 canonical distinct Class A prediction sets only (the
  two smart-home `origin_apr` duplicate cells are excluded via
  `is_canonical=false`), never duplicated rows. Points within a cell share
  one fitted model, overlapping horizons/dates, repeated series and (for
  stocks) co-moving market dates; series and origins/horizons are dependent.
  Every summary carries the dependence caveat: descriptive only, no
  independence assumption, no CI, significance or multiplicity claim.

### 4.8 Transfer-vs-no-transfer uncertainty and overconfidence from transferred priors

Pre-registered paired configs, matching frozen `FINALIST_PAIRS`
(`fixed_case_studies/stocks/config.py:254-257`) and the smart-home finalist
pair:

- stocks (origin 2023-01-01, Class A only):
  `pair_id=seasonal_reg_on_vs_no_transfer` (`seasonal_reg_on` transfer with a
  transferred joint prior vs `no_transfer` without transfer) and
  `pair_id=transfer_only_vs_target_only` (`transfer_only` vs `target_only`).
- smart_home (Class A canonical splits `primary` representing
  `primary==origin_apr`, and `origin_jul`): `pair_id=main_vs_no_transfer`.

Paired unit = target series within the same study/origin-or-split pair. For
each series first compute per-series metrics over its scored points:
`coverage_95`, `width_mean`, `crps_mean`, `overconfidence_delta_95`
(= `0.95 - coverage_95`). A series pairs only when both arms define the
metric (at least `MIN_N_POINTS=10` scored points each; otherwise excluded and
counted). Paired difference `d_s = metric_transfer(s) - metric_comparator(s)`
(so for `overconfidence_delta_95`, positive = transfer arm more overconfident
than its non-transfer comparator). Report per (study, origin/split, pair_id,
statistic): `n_paired_units`, mean/median/q25/q75 of `d_s`, counts positive/
negative/zero, guard counts, and the dependence caveat. `MIN_PAIRED_UNITS=2`;
below it metrics are blank and flagged `insufficient_n` (counts still
reported). **Descriptive only** — no significance, CI or multiplicity claim;
no claim that transfer is better/worse; overconfidence-from-transferred-priors
is the coverage-summary `overconfidence_delta` for `prior_regime=
transferred_prior` plus the paired overconfidence contrast, with the positive
sign convention above.

**Limitations of the contrast (pre-declared).** The two stocks arms use
different frozen target seeds (`seasonal_reg_on` 42 vs `no_transfer` 43;
`transfer_only` 44 vs `target_only` 45). The frozen pairs differ in active
regularisation potentials and/or pooling besides the transfer prior:
`seasonal_reg_on` vs `no_transfer` has `fs_loss_factor` 1 vs 0 (both
`lt_loss_factor` 1, both partial pooling); `transfer_only` vs `target_only`
has `lt_loss_factor` 1 vs 0 (both `fs_loss_factor` 0, both individual
pooling) (`fixed_case_studies/stocks/config.py:98-209`). The stock transfer
arms' priors come from the cached `^GSPC` NUTS sources that fail the strict
usability gate (0/24 usable, under-mixed). Therefore the contrast is between
the frozen configuration pairs, **not** a pure prior-only or seed-controlled
contrast.

### 4.9 Negative-transfer uncertainty (descriptive, post-hoc)

Committed `confirmation/paired_confirmation.csv` (seasonal_reg_on vs
no_transfer) and
`confirmation/paired_confirmation__transfer_only__target_only.csv`
(transfer_only vs target_only), each with columns `series, origin,
transfer_rel_mae, no_transfer_rel_mae, diff_rel_mae, origin_block`:
`diff_rel_mae = transfer_rel_mae - comparator_rel_mae`; the pre-declared
**negative-transfer stratum is `diff_rel_mae > 0`** (transfer worse than its
comparator), and **non-negative stratum is `diff_rel_mae <= 0`** (ties
included). Post-hoc descriptive use of already-observed confirmation outcomes;
no new confirmation claim.

`negative_transfer_uncertainty.csv` reports:
1. For each pair and each stratum across all 24 origins: n_units, n_origins,
   n_origin_blocks, negative rate overall, median/mean/q25/q75 `diff_rel_mae`,
   source file sha256. Descriptive dispersion only; no CI or significance.
2. For the Class A stocks transfer cells at the single stored origin
   `2023-01-01` (configs `seasonal_reg_on` with pair 1 and `transfer_only`
   with pair 2): join the per-series stratum label from the matching
   `(pair, origin=2023-01-01)` row and report, per stratum, `n_series`,
   `n_points`, `n_scored`, `coverage_95`, `overconfidence_delta_95`,
   `width_mean`, `crps_mean`, `log_score_mean`. The **pooled point-level
   descriptive delta** is pinned as `delta_metric = metric(negative stratum
   pooled points) − metric(non-negative stratum pooled points)` for
   `coverage_95`, `overconfidence_delta_95` (equivalently `-delta_coverage_95`),
   `width_mean`, `crps_mean`, `log_score_mean`; it is **not** a mean of
   per-series aggregates. Guard: each stratum must have `MIN_N_POINTS=10`
   scored points and at least `MIN_PAIRED_UNITS=2` distinct series, else the
   delta is blank and flagged `insufficient_n` (counts still reported).
   Series in the per-horizon file with no matching `(pair, origin=2023-01-01)`
   label (join miss) are counted under stratum `unmatched` in
   `accounting.csv`/`failures.csv`, not silently dropped. The stratum labels
   come from the frozen **MAP** confirmation paired outcomes at `2023-01-01`
   while the scored predictive draws are **ADVI** Class A draws — a
   mixed-provenance, post-hoc descriptive stratification on an
   already-observed outcome, which cannot support a calibration-validity or
   confirmatory negative-transfer claim.
3. Any interval/posterior-predictive negative-transfer analysis at the other
   23 origins is impossible from stored artifacts (MAP-only) and is recorded
   in `protocol_gaps.csv`.

No significance, CI, causal, selection, ranking or new-confirmation claim.

### 4.10 Seed sensitivity (no interval seed replicates)

From committed `repeated_seeds/` summaries only (T-030):
`summary_by_config.csv`, `per_origin_summary.csv`,
`smart_home_seed_variability.csv`, and the sealed `MANIFEST.json` non-claim.
Report observed across-seed ranges per config/seed (cell median range,
`config_median_rel_mae_range`, `config_unit_range_max`, smart-home
`range_rel_mae`, cell median range), their maximum, and the pre-declared
interpretation: the observed zero across-seed variability is **determinism/
plumbing** of the MAP path, **not** a seed-distribution, interval seed
sensitivity or uncertainty estimate. No retained interval seed replicates
exist (Class A stocks cells use one target seed per config; smart-home Class A
cells use seed 42 only; the 3 smart-home seeds are MAP Class B and the stocks
repeated-seed panel is MAP Class B). Recorded in
`seed_source_sensitivity.csv` (rows `component=seed_sensitivity`) and a
`protocol_gaps.csv` row `interval_seed_replicates`.

### 4.11 Source-approximation sensitivity (never invent a fit)

Pre-declared operationalization:
1. **Interval-level source-approximation sensitivity is a gap.** All 10 Class A
   cells use the stored joint `prior_from_idata_mvn` transfer (transfer arms)
   or no transfer; there are no stored marginal-transfer posterior-predictive
   draws and no second source approximation. No new fit/approximation is
   allowed, so interval-level joint-vs-marginal sensitivity cannot be computed
   -> `protocol_gaps.csv` row `source_approximation_interval`.
2. Related committed stored evidence (T-034 `covariance_evaluation/`, MAP
   Class B, no empirical covariance claim): copy/summarize the pooled and
   twin-level paired point-accuracy contrast from
   `covariance_evaluation/paired_summary.csv` (joint `prior_from_idata_mvn`
   vs marginal parametric mean/sd MAP fits) and the
   `classification.csv`/`paired_summary.json` outcome `no_empirical_claim`
   (0/24 usable sources). This is **point-accuracy** evidence, explicitly not
   an uncertainty/coverage/CRPS contrast and not a covariance/joint-vs-marginal
   empirical claim; recorded in `seed_source_sensitivity.csv` with
   `component=source_approximation_sensitivity`, `scope=map_point_accuracy`
   and the caveat.

### 4.12 Aggregation rules and mechanical completeness rule

- No post-hoc cell/scalar/config selection: every stored Class A cell enters;
  all pre-declared levels (0.50/0.80/0.90/0.95), bins (`1-30`, `31-90`,
  `91-180`, `181-365`, `all`) and pairs are reported; no configuration is
  dropped or re-ranked. No cross-panel or cross-class pooling.
- Mechanical completeness/guard rule: **no pass/fail calibration trigger**.
  `--build`/`--collect` verifies the expected counts (124 cells, 248 files,
  116 canonical distinct sets, 10 Class A cells / 8 distinct scored sets, 114
  Class B accounted-not-scored, 0 silent drops) and verifies every required
  table has its expected rows; `--check` recomputes all tables byte-identically
  and checks the fixed point. Any missing/extra/tampered row, cell, digest,
  design sha, threshold, guard mapping, label/class or forbidden flag exits
  non-zero naming the row/cell/field. Guards/undefined values are blank and
  flagged and counted in `accounting.csv`, never imputed or silently dropped.

**Pinned `protocol_gaps.csv` row set (verified mechanically; every row must be
present exactly once with non-empty reason and evidence).** Required
`gap_id`s: `map_heuristic_non_scoring_resolution`,
`map_heuristic_interval_calibration`,
`category_3_probabilistic_baseline_absent`,
`category_6_covariance_capable_source_absent` (0/24 usable stock NUTS
sources), `posterior_predictive_partial_panel` (10-cell mean-field ADVI panel;
23/24 stock origins and 2/3 smart-home seeds MAP-only),
`mean_field_advi_no_convergence` (diagonal mean-field ADVI, no ELBO trace),
`no_nuts_target_posterior`, `primary_origin_apr_duplicate` (identical split,
duplicate cells deduped), `interval_seed_replicates` (zero seed variability by
MAP determinism/plumbing), `negative_transfer_other_origins` (23/24 origins
MAP-only), `source_approximation_interval` (no marginal posterior-predictive
draws; T-034 point-accuracy evidence only, no covariance/joint-vs-marginal
claim), `calibration_scope` (descriptive only; no calibrated-interval validity
claim beyond the scored panel) and `no_paper_claims` (no paper/CLAIMS.json
edit). Additional rows are allowed only with the same non-empty fields.

## 5. Explicit non-claims

No full-panel posterior-predictive calibration; descriptive only — **no
calibrated-interval validity claim** (including beyond the scored 10-cell
mean-field-ADVI panel); no NUTS-posterior or VI-convergence claim (mean-field
diagonal ADVI, 2000 iterations, 200 draws, no ELBO convergence trace); no
claim that the MAP
residual-heuristic draws are posterior predictives or calibrated intervals;
no covariance or joint-vs-marginal claim (T-034 `no_empirical_claim`);
no probabilistic-baseline claim (category 3 absent); no covariance-capable
source claim (category 6 absent, 0/24 usable NUTS stock sources); no
accuracy, significance, multiplicity, causal, selection, ranking, re-scoring,
seed-distribution, new-confirmation, paper or `CLAIMS.json` claim; no claim
that intervals are validated beyond the computed evidence; no claim about
seasonal potential (P1-8) or parametric-transfer sensitivity (P1-11).
Smart-home results are retrospective/illustrative. All numbers cite the
bundle file + MANIFEST sha256 and are recomputable from committed tables.

## 6. Thin bundle, fixed point, determinism, `--check` contract

Committed thin bundle `fixed_case_studies/calibration/` (no raw payloads,
draws, units, forecasts, `.nc`, `.npz`, `.pkl`): `DESIGN.md`,
`DESIGN.sha256`, `README.md`, `cells.csv`, `coverage_summary.csv`,
`sharpness_summary.csv`, `crps_summary.csv`, `log_score_summary.csv`,
`pit_summary.csv`, `horizon_calibration.csv`, `target_calibration.csv`,
`transfer_contrast.csv`, `negative_transfer_uncertainty.csv`,
`seed_source_sensitivity.csv`, `accounting.csv`, `protocol_gaps.csv`,
`failures.csv` (header-only if zero), `MANIFEST.json`, `SHA256SUMS`.
`MANIFEST.json` records schema, task id, base/code head sha, exact commands and
environment, seeds, DESIGN sha, input digests (sealed manifests/index/
diagnostics/requirements and every retained input file digest), counts,
guards, formulas/thresholds, non-claims and the fixed point. `MANIFEST.json`
and `SHA256SUMS` are the only self-excluded files; `--check` verifies the
DESIGN sha/sidecar, all input hashes, accounting/counts, deterministic
byte-identical table recomputation from retained inputs (with the documented
clone limitation), MANIFEST/SHA256SUMS fixed point, threshold/guard wiring and
artifact-class separation; it exits non-zero naming row/cell on mismatch and
never writes the results tree. `--plan` computes no statistic: it writes a
deterministic plan JSON + gate-shaped manifest enumerating cells, payloads,
artifact classes, input paths+digests, frozen formulas/thresholds/guards from
this design, expected outputs/counts and stable unique cell ids. `--build`
and `--collect` are identical; two runs are byte-identical.

## 7. Stage CLI and reproducibility

`fixed_case_studies/stocks/16_calibration.py`:

```bash
uv run python fixed_case_studies/stocks/16_calibration.py --preflight
uv run python fixed_case_studies/stocks/16_calibration.py --plan
uv run python fixed_case_studies/stocks/16_calibration.py --build
uv run python fixed_case_studies/stocks/16_calibration.py --check
```

No `--max-stocks`, `--horizon-days`, selection/ranking/re-scoring flag exists.
Optional path arguments only point preflight/build/check at the read-only
results roots, artifact dir, plan dir or bundle dir (tests use `tmp_path`).
Offline, deterministic, no fit/model/src/config/frozen change, no network, no
GPU/HPC, no results-tree write. Tests in `tests/test_calibration.py` use
synthetic arrays and `tmp_path` only; the full suite must stay green.
