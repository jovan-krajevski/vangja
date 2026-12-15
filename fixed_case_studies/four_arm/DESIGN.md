# Four-arm transfer × hierarchy attribution — pre-registered analysis design (T-033 / PLAN P1-5)

- **Task:** T-033 (P1-5), plan item `Vangja-project/REVIEW/PLAN.md:271-275`
  (`Action: Run and interpret the four-arm design (PROTOCOL.md §7). Done when:
  The four arms are compared and the attribution is reported.`) and origin
  `REVIEW:P1-5` / Lane B P1-5.
- **Base / branch:** base `5d4063d5a715a76c8a0b0d0ba18a5c3921370a4c` (T-032/PR-060
  merge), branch `work/T-033-p15-four-arm`, worktree
  `.pi/state/worktrees/T-033`.
- **Design status:** this file and `DESIGN.sha256` are committed **before any
  combined-arm fit and before any four-arm result table is computed** in this
  task. Every stage command verifies the sidecar and refuses a mismatch. The
  definitions below are fixed now and are never changed after results are
  computed. The methodologist reviews this design before the first fit; any
  required change is applied to the design before computation (and a change
  that would need a protocol amendment, a frozen-config edit or a
  confirmation-origin fit stops the task `BLOCKED`).
- **Post-hoc retrospective development-only scope:** the 24 development origins
  (`stocks/config.py:24-28`, `2013-01-01`..`2014-12-01`) were already evaluated
  at T-008/T-009; their outcomes were observed long before this task. This is
  therefore a **post-hoc descriptive analysis of already-observed development
  outcomes**, not a pre-registration made before those outcomes and **not a
  confirmation claim**. It is not a protocol amendment, not a selection,
  ranking or re-scoring stage, and makes no new accuracy, significance,
  calibration, covariance, seed, §11 or paper claim.
- **One local experiment:** the missing `combined` arm is fitted on the 24
  frozen development origins (24 MAP target cells, ADVI sources reused
  read-only); arms 1-3 are reused read-only from the frozen T-009 development
  results tree. No confirmation-origin fit, no NUTS source fit, no data
  fetch/network, no GPU/HPC, no paper edit.

## 1. Question, estimand and claim

PROTOCOL §7 (`Vangja-project/REVIEW/PROTOCOL.md:187-202`) defines a reduced
2×2 design crossing (i) a transfer prior from the S&P 500 context posterior
with (ii) the context included as an additional hierarchical group:

| Arm | Transfer prior | Context included as a group | Frozen config |
|---:|---|---|---|
| 1 | No | No | `target_only` |
| 2 | Yes | No | `transfer_only` |
| 3 | No | Yes | `context_group` |
| 4 | Yes | Yes | `combined` |

PLAN P1-5 asks for the four arms to be compared and the attribution reported.
Before this task only three arms had data (development only) and `combined`
existed as a frozen config (`stocks/config.py:158-173`) but was in no matrix or
aggregate; no attribution report existed (Lane B P1-5). This task fits the
missing `combined` arm on the same 24 frozen development origins and reports
the four-arm comparison.

- **Primary unit:** target series × origin (a stock ticker in the frozen
  origin universe × one development origin month).
- **Primary metric (unchanged):** Relative MAE vs persistence,
  `relative_mae = mae_scaled / persistence_mae_scaled`, computed in the same
  scaled space as the fit; units whose scaled persistence MAE is `< 1e-3`
  (`common.REL_MAE_EPSILON`) are excluded from the aggregate, counted, and
  never dropped silently (`common.aggregate_rel_mae`,
  `common.py:546-569`). Aggregate = median over non-excluded units.
- **Estimand (descriptive, finite panel):** for each of the four frozen arms,
  the finite-panel distribution of Relative MAE over the 24 development
  origins (arm median/mean/IQR/`prop_below_1`, unit and cell counts), and the
  pre-declared paired per-unit contrasts in §3. No super-population, causal,
  interaction, significance or uncertainty claim is attached.
- **Claim supported:** a finite-panel descriptive comparison of the four frozen
  PROTOCOL §7 arms on the 24 retrospective development origins, completing the
  missing `combined` arm, with the frozen-config differences and dependence
  structure disclosed. Nothing about confirmation data, model selection,
  calibration, covariance or the manuscript is claimed.

## 2. Frozen arms (verbatim from `fixed_case_studies/stocks/config.py`) and disclosed field differences

The four arms are the frozen `CONFIGS` entries verbatim; `config.py` is never
edited. Exact frozen fields (all four have `fs_loss_factor = 0.0`,
`lt_shrinkage = 100`, `fs_shrinkage = 100`, `negative_control = False`,
`high_weight_subset = False`, `n_changepoints = 25`):

| Arm | config name | `tune_method` | `lt_loss_factor` | `lt_pool` | `fs_pool` | `include_context_group` | frozen description label |
|---:|---|---|---:|---|---|---|---|
| 1 | `target_only` | `None` | `0.0` | `individual` | `individual` | `False` | "Arm 1: no transfer, individual pooling, no context group…" |
| 2 | `transfer_only` | `prior_from_idata` | `1.0` | `individual` | `individual` | `False` | "Arm 2 (protocol): transfer prior from the S&P 500 posterior + individual pooling; no hierarchical pooling, no context group…" |
| 3 | `context_group` | `None` | `1.0` | `partial` | `partial` | `True` | "Arm 3: S&P 500 included as an additional hierarchical group (co-learning) but no transfer prior." |
| 4 | `combined` | `prior_from_idata` | `1.0` | `partial` | `partial` | `True` | "Arm 4: transfer prior AND S&P 500 as a hierarchical group (confounds the two contributions; only run to reproduce the former headline, not to attribute gains)." |

The frozen field differences **shape the estimand** and are disclosed rather
than "fixed". Field-level differences and effective-model differences are
distinguished:

1. **`lt_loss_factor` (frozen field vs effective model):** the frozen field is
   `0.0` for `target_only` (arm 1) and `1.0` for arms 2, 3 and 4. However the
   trend regularisation potential is built only when both `idata is not None`
   and `tune_method is not None` (`src/vangja/components/linear_trend.py:484,
   661,744`), and `fit_target` passes `idata` only when `cfg.tune_method is not
   None` (`stocks/runner.py:292-293`). Therefore `lt_loss_factor=1.0` is
   **inert** in arm 1 (`target_only`, `tune_method=None` → no `idata`) and in
   arm 3 (`context_group`, `tune_method=None` → no `idata`). The trend potential
   is active only in arms 2 (`transfer_only`) and 4 (`combined`), where
   `tune_method="prior_from_idata"` supplies `idata` and `lt_loss_factor=1.0`.
   In effective-model terms the trend potential is off in arms 1 and 3 and on
   in arms 2 and 4.
2. **Pooling:** `target_only`/`transfer_only` (arms 1-2) use `individual`
   pooling for both trend and seasonal components; `context_group`/`combined`
   (arms 3-4) use `partial` pooling (`delta_pool_type` stays `complete` and the
   weekly seasonal component stays `individual` in `build_target_model`,
   `stocks/runner.py:242-268`).
3. **Context group:** `include_context_group=True` only for arms 3-4.
4. **Transfer (`tune_method`):** `tune_method = "prior_from_idata"` only for
   arms 2 and 4 (arms 1 and 3 have `None`), so the transferred prior and the
   active trend potential are both toggled by `tune_method` across arms 1↔2 and
   3↔4.
5. **Only single frozen-field contrast:** arm 4 (`combined`) vs arm 3
   (`context_group`) differ in `tune_method` only, holding partial pooling,
   `include_context_group=True` and the frozen `lt_loss_factor=1.0` field fixed.
   Because `tune_method` also controls whether `idata` is passed, this contrast
   toggles **both** the transferred prior and the active trend potential
   (`lt_loss_factor=1.0`); it is the only single-frozen-field contrast, **not a
   prior-only contrast**. Every other arm contrast changes at least two frozen
   fields or effective-model components:
   - arm 2 − arm 1: transfer prior + active trend potential (`tune_method`
     on/off; frozen `lt_loss_factor` 0.0→1.0 is active only in arm 2);
   - arm 3 − arm 1: context-group inclusion + pooling (individual→partial);
     the trend potential is inactive in both arms (frozen `lt_loss_factor`
     differs 0.0→1.0 but is inert in both because `tune_method=None`);
   - arm 4 − arm 2: context-group inclusion + pooling (individual→partial);
     both arms have the transferred prior and the active trend potential
     (`lt_loss_factor=1.0`).

Consequently the four frozen arms are **not a clean full factorial**: the
"2×2" labels follow PROTOCOL §7, but the frozen configurations and their
effective models confound the transferred prior with the active trend
potential in arm 2 vs arm 1, and confound context/hierarchy with pooling in
arm 3 vs arm 1 and arm 4 vs arm 2. All four arms are reported descriptively;
no causal or pure-interaction interpretation is claimed.

### 2.1 Wording reconciliation (PROTOCOL §7, `config.py` labels, README §3.4)

- **Duplicate "Arm 3" label in `config.py`:** the frozen descriptions of
  `no_transfer` (`config.py:113-127`: "Arm 3: hierarchical pooling only, no
  transfer") and `context_group` (`config.py:143-157`: "Arm 3: S&P 500 included
  as an additional hierarchical group…") both say "Arm 3". The two descriptions
  are frozen and never edited. For this task's four-arm table the arm numbering
  follows **PROTOCOL §7 exactly**: arm 1 = `target_only`, arm 2 =
  `transfer_only`, arm 3 = `context_group`, arm 4 = `combined`. `no_transfer`
  is **not** one of the four §7 arms (it is a main-matrix config and the frozen
  comparator of `FINALIST_PAIRS` pair 0); it is never reported as "arm 3" here.
- **README §3.4 `combined` wording:** `fixed_case_studies/README.md:162-164`
  says `combined` is "development origins only — it reproduces the former
  headline design but, per F-16, is *not* used for attribution". F-16
  (`Vangja-project/REVIEW/FINDINGS.md:173-178`) required the reduced four-arm
  design precisely because the former headline design confounded transfer and
  hierarchical context inclusion. That README sentence described the
  pre-P1-5 state in which `combined` was only a `TARGETED` config with no
  attribution report. This task reconciles the wording by: (i) executing the
  missing arm 4 on the identical 24 development origins as arms 1-3 so the
  PROTOCOL §7 four-arm comparison and attribution report exist (P1-5); (ii)
  reporting the arm comparison and pre-declared contrasts **descriptively**
  while disclosing the frozen-config non-factorial differences in §2; and (iii)
  replacing the stale README §3.4/§5.1/§5.5 "combined not run / no attribution
  report" wording with the exact results and residual at the end of this task.
  `combined` is never used for selection, ranking or re-scoring, and no
  confirmation claim is made.
- **README/re-audit path (predeclared, explicit):** `fixed_case_studies/README.md`
  is digest-pinned in `fixed_case_studies/reaudit/CITATIONS.json` (WS-M-003,
  WS-S-001, WS-S-006, WS-S-010) and `tests/test_reaudit_findings.py` checks
  those pins. This task therefore follows the disclosed separate
  supervisor-authorised re-audit reseal path (precedents D-038/D-039/D-040/
  D-043/D-045/D-046/D-047): after the README edit, `run_audit.py --write` is run
  from this task worktree with
  `T010_LOGS_DIR=/home/jovan/repos/vangja/.pi/artifacts/tasks/T-010/logs`,
  adding `fixed_case_studies/stocks/12_four_arm.py` to the WS-I-011 citation
  set and a reseal note, then `run_audit.py --check` must be green and
  `sha256sum -c fixed_case_studies/reaudit/SHA256SUMS` 46/46. The reseal is a
  separate commit after the README edit and is **outside**
  `12_four_arm.py`; the stage never writes `fixed_case_studies/README.md`, any
  sealed bundle or `reaudit/**`. The 27-row FINDING_STATUS status/disposition
  columns, status_counts (15 fixed / 12 still-open / 0 refuted / 0 retired, 13
  routed) and `MANIFEST.logs` count 44 must remain identical; if any row status
  would flip, stop `BLOCKED` naming the rows. The reseal diff is disclosed in
  the PR for the supervisor's scoped decision.

## 3. Pre-declared estimands, statistics and contrasts

### 3.1 Recomputation rule for Relative MAE

The stage reproduces the exact `05_report.collect_units` aggregation path
(`stocks/05_report.py:60-78`): concatenate the arm's cell `units_*.csv` files
(single seed per cell), group by
`["series", "origin", "config", "stage", "excluded"]` with
`as_index=False, dropna=False`, take the mean of
`["mae", "rmse", "mape", "mae_scaled", "persistence_mae_scaled"]`,
then recompute

    rel_mae = mae_scaled / persistence_mae_scaled   (excluded == False)
    rel_mae = NaN                                   (excluded == True)

and summarize with `common.aggregate_rel_mae` (`common.py:546-569`). Excluded
rows are counted in `n_excluded` and excluded from all `rel_mae` summaries,
never deleted from the accounting. No trimming, winsorising, clipping or
reweighting is applied. Quantiles use pandas default linear interpolation
(`quantile(0.25/0.75)`); means/medians are arithmetic.
`prop_below_1 = mean(rel_mae < 1)` over non-excluded units.

For arms 1-3 this exact recomputation from the frozen T-009 development units
must reproduce the committed `confirmation/aggregate_by_config.csv` development
rows **at full precision** (`target_only` median `1.3048930413522781`,
`transfer_only` `1.225977662423527`, `context_group` `4.424018191761616`,
`n_units = 8925`, `n_excluded = 0`, `n_failures = 0` each) when the committed
CSV text is parsed with exact round-trip/Python-float semantics; a mismatch
fails with a named error and the tolerance is never loosened. `combined` uses
the identical rule on its 24 cells.

### 3.2 `arm_summary.csv` (4 rows, one per frozen arm in arm order 1-4)

Columns: `arm_id, config, n_units, median, mean, q1, q3, prop_below_1,
n_excluded, n_failures`. `n_units` is the number of non-excluded units in the
aggregate (matching `common.aggregate_rel_mae`); `n_excluded` is the number of
excluded units; `n_failures` is the number of failed cells for that arm over
the 24 origins (0 expected). Arms 1-3 must equal the committed development
rows at full precision; arm 4 is newly reported.

### 3.3 `per_origin_summary.csv` (96 rows = 24 origins × 4 arms)

One row per (origin, arm) in frozen `DEV_ORIGINS` order (chronological) then
arm order 1-4, with columns: `origin, arm_id, config, seed, n_units,
n_excluded, n_failures, median, mean, q1, q3, prop_below_1`. No origin/arm cell
is omitted or silently dropped; failures are recorded.

### 3.4 Pre-declared paired and 2×2 contrasts (`contrast_summary.csv`, 7 rows)

Let `m_a(u)` be the recomputed Relative MAE of arm `a ∈ {1,2,3,4}` on unit
`u = (series, origin)`, and let `diff(u)` be defined per contrast below with
sign convention **first arm/formula minus comparator**: positive means the
first arm has higher Relative MAE (worse). Each contrast is computed only on
units where every arm named in its formula is present and non-excluded
(intersection join on exact `(series, origin)`); all arms are expected to have
the identical 8,925 units (0 join loss), and the join size is reported. The
seven contrasts are fixed now:

| contrast_id | formula | interpretation / disclosed confound |
|---|---|---|
| `transfer_only_minus_target_only` | `m_2 - m_1` | transfer prior + active trend potential vs neither; **confounded** (tune_method switches transfer prior and active `lt_loss_factor=1.0` potential; frozen `lt_loss_factor` field 0.0→1.0 is inert in arm 1) |
| `context_group_minus_target_only` | `m_3 - m_1` | context-group inclusion + individual→partial pooling; trend potential inactive in both arms; **confounded** by pooling/context only |
| `combined_minus_context_group` | `m_4 - m_3` | transfer prior + active trend potential toggled by `tune_method`; **single frozen-field contrast** (partial pooling, context group, `lt_loss_factor=1.0` fixed) but **not prior-only** |
| `combined_minus_transfer_only` | `m_4 - m_2` | context-group inclusion + individual→partial pooling; both arms have transfer prior + active trend potential; **confounded** by context/pooling |
| `interaction_difference_in_differences` | `(m_4 - m_3) - (m_2 - m_1)` | descriptive 2×2 difference-in-differences; **not a pure interaction** because arms 2/4 have the transfer prior + active trend potential while arms 1/3 do not, and pooling differs across arms |
| `main_effect_transfer` | `((m_2 - m_1) + (m_4 - m_3)) / 2` | descriptive 2×2 average transfer contrast; inherits the confounds above (toggles transfer prior + active trend potential) |
| `main_effect_hierarchy` | `((m_3 - m_1) + (m_4 - m_2)) / 2` | descriptive 2×2 average hierarchy/context contrast; inherits the pooling/context confounds above |

`contrast_summary.csv` columns: `contrast_id, formula, n_paired_units,
n_origins, n_series, median_diff, mean_diff, q1_diff, q3_diff, iqr_diff,
n_diff_lt_0, n_diff_gt_0, n_diff_eq_0, prop_diff_lt_0, prop_diff_gt_0`, where
`iqr_diff = q3_diff - q1_diff`, `n_diff_lt_0` counts units where
`diff < 0` (first better), `n_diff_gt_0` counts `diff > 0` (first worse),
`n_diff_eq_0` counts exact ties, and the two proportions are over
`n_paired_units`. `n_origins` and `n_series` are the distinct origins and
distinct stock series represented in the paired units (development panel:
expected 24 origins and 386 distinct series over 8,925 paired units; the 386
is recomputed from the 8,925 development units and is not the 498-series
confirmation-panel count). **No nominal-confidence interval, standard error,
significance test, multiplicity adjustment or causal/interaction claim is
computed or reported.**

### 3.5 `accounting.csv` (96 rows = 24 origins × 4 arms) and `failures.csv`

`accounting.csv` columns: `origin, arm_id, config, seed, source_kind,
source_method, cell_complete, n_units, n_excluded, n_failures, n_join_units,
n_units_not_joined, units_sha256, manifest_sha256` in origin then arm order.
`source_kind` is `frozen_development_tree` for arms 1-3 and
`four_arm_results_tree` for arm 4; `source_method` is `advi` for all.
`n_join_units` is the count of `(origin, series)` units common to all four arms
at that origin (expected equal to that origin's `n_units`); `n_units_not_joined`
counts units of this arm absent from the four-arm intersection at that origin
(expected 0). Any difference is recorded, never hidden; the expected total is
8,925 joined units per arm across 24 origins.

`failures.csv` columns: `arm_id, config, origin, seed, stage, error_type,
error`; it is header-only if there are zero failed cells. Any failed fit is
recorded (never silently dropped) and named in the PR.

## 4. Frozen seed rule, inference and source reuse

- **Combined target seed rule (pre-declared, does not alter arms 1-3):** for
  origin index `i` in frozen `DEV_ORIGINS` order (`0..23`) and the next free
  config slot `COMBINED_CONFIG_INDEX = len(config.MAIN_MATRIX) = 8`,
  `target_seed(i) = runner.seed_for(i, 8) = BASE_SEED + 100*i + 8 = 42 + 100*i + 8`
  (i.e. `50, 150, 250, ..., 2350`). This is deterministic, distinct from all
  eight `MAIN_MATRIX` seeds (`42 + 100*i + 0..7`, including arms 1-3 seeds
  45/43/46 + `100*i`), and is applied only to the new `combined` cells. Arms
  1-3 keep their frozen T-009 seeds untouched.
- **Source seed (unchanged across configs of one origin):**
  `runner.source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1)`, the
  frozen `^GSPC` context seed used by the staged development cells.
- **Source method:** `source_method="advi"` for the combined cells, matching all
  192 staged development manifests (`extra.source_method == "advi"`). The 24
  frozen ADVI source triples (`source__<origin>__advi__seed<source_seed>.pkl` +
  `.json`, 48 files, frozen-tree snapshot digest
  `799652371c6f581749e9ea3c45fe00537485979e3e34202e5457bdcc92e7baf0`) are
  copied read-only into the four-arm results tree's `source_cache/` and
  hash-verified before/after; no source is refitted (no NUTS source fit).
  **Hard no-refit guard:** before each combined cell fit, all 24 cached
  `source__<origin>__advi__seed*.pkl` and `.json` files must exist and match
  the frozen snapshot digest; a missing/corrupt/mismatched source triple fails
  with a named error rather than allowing `load_or_fit_source`
  (`stocks/runner.py:545-557`) to fall into `fit_source`. No extra file (e.g. a
  `fit_info` sidecar) may appear in the source cache; pre/post snapshots must
  be identical and are recorded.
- **Target inference:** MAP (`method="mapx"`, as `runner.run_cell` default) on
  each combined cell; `source_method="advi"` matches the staged development
  cells; no `--source-method`/`--seed`/`--max-stocks`/`--horizon-days`
  override exists.
- **Context:** `^GSPC`; context forecasts are excluded from every target
  aggregate (`common.CONTEXT_SERIES` and `unit_metrics` exclude them);
  `GC=F` never enters this design.
- **Frozen model construction:** `runner.run_cell` -> `runner.build_target_model`
  and `runner.fit_target` with `cfg = config.CONFIGS["combined"]` verbatim,
  `include_source_in_target=True` and `source_data=smp_train`, data scaled by
  the frozen `maxabs`/`complete`/`sigma_pool_type="individual"` settings.

## 5. Frozen inputs, data, splits, metric rules

| Input | Path | sha256 / value |
|---|---|---|
| Frozen registry | `fixed_case_studies/stocks/config.py` | `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52` |
| Frozen origins file | `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` | `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0` (matches sidecar) |
| Confirmation manifest | `fixed_case_studies/confirmation/MANIFEST.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` |
| Confirmation aggregates | `fixed_case_studies/confirmation/aggregate_by_config.csv` | `dfcb1fa1513091b25c3777ad5bc6ad1cf9be4a5eda8e36c9d97b50c029c472d0` |
| Frozen development results tree | `.pi/state/worktrees/T-009/fixed_case_studies/stocks/results/development` | 192 manifests + 192 units (arms 1-3: 72 cells), summary sha256 `621c0ed3d7335df387a85b5e013b0bcbb1cbac40b086053088f033245c59b787` |
| Frozen development data tree | `fixed_case_studies/stocks/data` (this worktree, read-only copy) | 614 files / 565,242,193 B / digest `177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5` with 24 development universes |
| Frozen development source cache | T-009 development tree `source_cache/` | 48 files (24 origins × pkl+json), snapshot digest `799652371c6f581749e9ea3c45fe00537485979e3e34202e5457bdcc92e7baf0` |

Frozen rules unchanged from the study protocol: 24 development origins
`DEV_ORIGINS` (`2013-01-01`..`2014-12-01` monthly); per-origin universe
`members_at_origin` read directly from the frozen
`data/universe/universe_<origin>.csv` files (via `require_frozen=True`/direct
read, **never** the live-scrape fallback in `runner.get_universe_for_origin`,
`stocks/runner.py:456-476`); tickers on trading days only
(`load_stock_data(..., interpolate=False)`); target training window 91 calendar
days; context window 1460 days; horizon 365 days; `min_train_obs = 50`; no
`--max-stocks`/`--horizon-days`; no confirmation origins. Sealed bundles
(`confirmation/`, `section11/`,
`section11_smart_home/`, `map_multistart/`, `historical_provenance/`,
`negative_control/`, `repeated_seeds/`, `posterior_predictive/`,
`negative_transfer/`, `covariance_comparison/DESIGN.sha256`, `reaudit/` 46/46)
must be green before and after.

**No data fetch / network (hard per-cell guard):** the stage replaces the
`yfinance.download` network call with an empty-frame offline stub (cache-only
loader) via a context manager around every `runner.run_cell` call and asserts
the stub is active before each cell. Preflight verifies that this reproduces
the frozen development availability for all 24 origins (same `n_requested`,
`n_available_train_and_test` and missing-ticker sets as the frozen T-009
manifests), **and** after every combined cell the stage records that cell's
`availability` block and requires it to equal the frozen arm's availability
for the same origin (n_requested, n_available_train_and_test, missing set); a
mismatch fails naming the cell. No bytes are fetched or written to the
read-only data tree.

## 6. Accounting, joins, failures and hard gates

- **Expected census:** 4 arms × 24 origins = 96 cells; 96 manifests + 96 units
  read across the frozen T-009 development tree (72 cells for arms 1-3) and the
  new four-arm results tree (24 `combined` cells); 8,925 units per arm;
  8,925 common joined `(series, origin)` units across the four arms; 24
  origins; 386 distinct series; 0 exclusions and 0 failures in the frozen arms
  (recorded as committed `n_excluded = 0`, `n_failures = 0`).
- **Frozen combined exclusion/failure rule (predeclared before fitting):** any
  combined cell fit failure or any combined unit with `excluded == True`
  (scaled persistence MAE `< 1e-3`) is an unexpected result under the frozen
  design and **stops the task `BLOCKED`** with the failing cell/unit named,
  before any bundle table is written; no post-result exclusion/failure rule or
  arm-specific exclusion is chosen. Similarly any missing/mismatched frozen
  arm cell, any exclusion/failure in arms 1-3, any count other than 8,925 units
  per arm or 8,925 joined units, or any join/median mismatch against the
  committed development rows stops `BLOCKED` naming the cell/row. Thus a
  successfully written bundle always has 0 exclusions and 0 failures and
  header-only `failures.csv`; no silent drop is possible.
- **Frozen tree integrity:** every frozen arm 1-3 manifest and units file is
  hash-verified and recorded (sha256) in `accounting.csv`/MANIFEST; the stage
  never writes to the T-009/T-012 trees or to any sealed bundle. The combined
  results tree is separate (`fixed_case_studies/stocks/results/four_arm/`,
  gitignored) and never mixed into the frozen development tree. The
  `fixed_case_studies/README.md` edit and its separate disclosed re-audit
  reseal (§2.1) happen after `--collect`, outside `12_four_arm.py`; `reaudit/`
  stays green before and after and at the PR head.
- **No silent drops:** every failed or excluded unit/cell is counted and
  reported; no re-exclusion is performed after seeing arm differences; the
  unit set is defined by the frozen development cells before comparison.

## 7. Dependence caveat, descriptive stance and explicit non-claims

- **Dependence:** the 8,925 units per arm are dependent: 386 distinct stock
  series (recomputed from the 8,925 development units; arms 1-3 share the
  identical 386-series unit set) across 24 monthly origins whose 365-day test
  horizons overlap heavily, with shared market shocks (and the same universe
  rule/panels across arms; per-origin availability is 363-379 of 505-507
  tickers). The units are therefore not independent observations.
- **Descriptive only:** no population inference is drawn; no p-value,
  significance test, nominal-coverage interval, standard error, multiplicity
  adjustment, causal effect, pure interaction effect, ranking, selection or
  re-scoring is computed or claimed. Contrasts are finite-panel arithmetic
  summaries with full precision only.
- **Source-posterior caveat:** the reused `^GSPC` context posteriors are the
  saved mean-field ADVI source cache (`source_method="advi"`) from the frozen
  development staging; no MCMC/calibration/coverage/covariance claim is made
  and each combined cell's MAP `fit_info` is recorded in its manifest for
  traceability. Raw units/forecasts/results trees remain gitignored and
  machine-local; clone verification is limited to the committed tables, hashes
  and fixed point (disclosed fixed-point ceiling).
- **Explicit non-claims:** no new confirmation claim; no training/test-horizon
  selection; no re-scoring or best-arm selection; no claim that the frozen arms
  are a clean factorial or that any simple contrast isolates a single
  mechanism beyond the disclosed fields; no calibration/coverage/CRPS/PIT/
  sharpness/interval-validity claim (P2-1); no covariance/joint-vs-marginal or
  posterior-covariance-preservation claim (P1-3); no seed-distribution or
  seed-variability claim (P1-10); no §11 posterior-predictive claim (P1-4); no
  negative-transfer regime claim (P1-6); no seasonal-potential diagnostic
  claim (P1-8); no negative-control claim (P1-9); no parametric-transfer
  sensitivity claim (P1-11); no `paper/**` or `CLAIMS.json` edit; no merge or
  self-review.

## 8. Stage contract, bundle and fixed point

`fixed_case_studies/stocks/12_four_arm.py` implements:

- `--preflight`: verifies this design sidecar, all frozen input hashes, sealed
  bundles, data tree digest/24 universes, frozen development tree census (192
  manifests/units, 72 arm cells, availability homogeneity, frozen medians), the
  24 ADVI source triples, offline availability equivalence for all 24 origins,
  and active-experiment count 0; writes `.pi/artifacts/tasks/T-033/preflight.json`
  (or `--preflight-out`). Any mismatch fails with a named error (`BLOCKED`).
- `--plan`: computes nothing (no fit, no result table); writes deterministic
  `plan.json` + `plan_manifest.json` (or `--plan-dir`) enumerating the 24
  combined cells, four arms verbatim, seeds, input digests, expected tables,
  columns, row counts and expected units/cells; two runs are byte-identical.
- `--run` / `--resume`: fits only the `combined` arm on the selected planned
  origins (default all 24 `DEV_ORIGINS`) into the separate four-arm results
  tree via `runner.run_cell` (`stage="four_arm"`, `source_method="advi"`,
  source cache copied read-only from the frozen T-009 tree and verified
  unchanged before/after, universes read from the frozen per-origin CSVs only
  with `require_frozen=True`, the offline loader guard asserted active and the
  per-cell availability required to equal the frozen origin availability,
  per-cell manifest+units checkpoints, `progress.json` live ticks, SIGUSR1 trap
  exiting 99, idempotent skip of complete cells, refusal on partial/corrupt
  checkpoints).
- `--collect`: re-reads arms 1-3 from the hash-verified frozen T-009 units
  read-only and the 24 combined cells, validates all accounting/join/median
  gates, and writes the thin bundle `fixed_case_studies/four_arm/`:
  `DESIGN.md`, `DESIGN.sha256`, `README.md`, `arm_summary.csv`,
  `contrast_summary.csv`, `per_origin_summary.csv`, `accounting.csv`,
  `failures.csv` (header-only if zero), `MANIFEST.json`, `SHA256SUMS`. No raw
  payloads/units/forecasts are committed. Two `--collect` runs are
  byte-identical.
- `--check`: verifies `DESIGN.sha256`, input hashes, accounting counts, table
  schema/rows, deterministic byte-identical table recomputation (when the
  source result trees are present), `MANIFEST.json`/`SHA256SUMS` fixed point,
  and exits non-zero naming the row/cell/input on tamper or mismatch.
- No selection/ranking/re-scoring flags, no confirmation stage, no data fetch,
  no results-tree write from `--plan`/`--check`; the only subset flag
  (`--origins`) admits only frozen `DEV_ORIGINS` values for the smoke/pilot
  control flow and never changes config, metric, horizon, seed rule or stage.
- No stage command writes `fixed_case_studies/README.md`, `reaudit/**`, any
  sealed bundle or the frozen T-009/T-012 development tree; the README edit and
  disclosed re-audit reseal (§2.1) are separate post-collect steps.

Fixed point: `MANIFEST.json` hashes every committed bundle file except
`README.md` (which cites the MANIFEST sha), `MANIFEST.json` and `SHA256SUMS`;
`SHA256SUMS` hashes every file in the bundle except itself. `MANIFEST.json`
records the design sha, code/fit-free commit head, exact commands (when given),
input digests (config, origins, confirmation manifest/aggregate/cells, data
digest, frozen development summary, source-cache snapshot), per-cell
payload/digest chain (96 cell manifest/units sha256), counts, arms, seeds,
contrast definitions, non-claims and fixed point.

## 9. Stop conditions

STOP `BLOCKED` with the smallest decision/evidence if: any frozen-bundle check
is red; the registry/origins/confirmation/data/frozen-development digest or
census differs; a frozen development arm cell/unit is missing/mismatched; the
24 source triples are missing/changed; preflight fails; an experiment is active
at start (record the dependency and stop; never queue a second); the
methodologist requires a protocol amendment, frozen-config edit or
confirmation-origin fit; any re-audit row status would flip; tamper red-before
or `--check` fails; or any combined cell fails, any combined or frozen-arm unit
is excluded, any count differs from 8,925 units/arm or 8,925 joined units, or
any join/availability/median gate fails (the predeclared rule in §6 stops
`BLOCKED` naming the cell/unit/row before any bundle table is written). Never
weaken a criterion to pass.

## 10. Reproduce and verify

```bash
# 1. frozen inputs and design (no fit, no table)
uv run python fixed_case_studies/stocks/12_four_arm.py --preflight
uv run python fixed_case_studies/stocks/12_four_arm.py --plan

# 2. ONE local experiment: fit 24 combined cells (resumable, checkpoints)
uv run python fixed_case_studies/stocks/12_four_arm.py --run --resume \
  --progress-file fixed_case_studies/stocks/results/four_arm/progress.json

# 3. bundle + verification
uv run python fixed_case_studies/stocks/12_four_arm.py --collect
uv run python fixed_case_studies/stocks/12_four_arm.py --check
```
