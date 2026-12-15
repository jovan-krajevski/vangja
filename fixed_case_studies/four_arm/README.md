# Four-arm transfer × hierarchy attribution — T-033 / PLAN P1-5

**Post-hoc descriptive analysis on the 24 frozen retrospective development origins; not a confirmation run.**

MANIFEST.json sha256: `5eb52a8fdadfa3e5891559a4eb3e5102707b4e3c44f1b54adae86c4cda02dda1`. Every table below is committed in this bundle (`arm_summary.csv`, `contrast_summary.csv`, `per_origin_summary.csv`, `accounting.csv`, `failures.csv`); numbers are recomputable from those tables and cite this MANIFEST sha.

## What was run

- 96/96 cells = 4 frozen PROTOCOL §7 arms (arm 1 `target_only`, arm 2 `transfer_only`, arm 3 `context_group`, arm 4 `combined`) × 24 frozen `DEV_ORIGINS` (2013-01-01..2014-12-01). Arms 1-3 are the 72 frozen T-009 development cells reused read-only (hash-verified, never refitted); the missing arm 4 is 24 newly fitted combined cells in the separate `four_arm` results tree.
- 8925 target × origin units per arm, 386 distinct stock series, 8925 common joined units, 0 exclusions, 0 failures; frozen arms 1-3 reproduce the committed `confirmation/aggregate_by_config.csv` development rows at full precision.
- Combined cell target seed rule: `runner.seed_for(origin_index, 8) = 42 + 100*origin_index + 8` (`50, 150, ..., 2350`), distinct from arms 1-3; source seed `runner.source_seed_for(origin)`, `source_method=advi` reusing the 24 frozen ADVI source triples read-only; MAP target fits; offline cache-only loader guard; no data fetch/network, no NUTS source fit, no confirmation fits, no GPU/HPC.
- Design sha256 `23a3ce7ffb3cbe19ada55659f8c5b049918a1a4edea44069512ace2b72964aa9`; code head `7b2f1c9eac66982e8e4fd2fab06bb420eb7c2c95`; command `cd /home/jovan/repos/vangja/.pi/state/worktrees/T-033 && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" uv run python fixed_case_studies/stocks/12_four_arm.py --run --resume --progress-file fixed_case_studies/stocks/results/four_arm/progress.json`.

## Arm summary (`arm_summary.csv`)

| arm | config | n_units | median | mean | q1 | q3 | prop_below_1 | n_excluded | n_failures |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `target_only` | 8925 | 1.304893 | 1.625575 | 1.048066 | 1.798157 | 0.198431 | 0 | 0 |
| 2 | `transfer_only` | 8925 | 1.225978 | 1.664270 | 0.910740 | 1.840247 | 0.332661 | 0 | 0 |
| 3 | `context_group` | 8925 | 4.424018 | 6.486353 | 2.538048 | 7.950207 | 0.025098 | 0 | 0 |
| 4 | `combined` | 8925 | 1.251452 | 1.578340 | 0.990192 | 1.831992 | 0.260280 | 0 | 0 |

Full-precision values are in `arm_summary.csv`; arms 1-3 match the committed development rows in `confirmation/aggregate_by_config.csv` exactly.

## Pre-declared paired / 2×2 contrasts (`contrast_summary.csv`)

Sign convention: formula minus comparator; positive means the first arm/formula has higher Relative MAE (worse). Descriptive finite-panel arithmetic only; no significance test, nominal-CI, standard error, multiplicity or causal/interaction claim.

| contrast_id | formula | n_paired_units | median_diff | mean_diff | q1_diff | q3_diff | prop_diff_lt_0 | prop_diff_gt_0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `transfer_only_minus_target_only` | `m_2 - m_1` | 8925 | -0.057673 | 0.038696 | -0.363086 | 0.315263 | 0.540952 | 0.459048 |
| `context_group_minus_target_only` | `m_3 - m_1` | 8925 | 2.952572 | 4.860778 | 1.229918 | 6.199093 | 0.028459 | 0.971541 |
| `combined_minus_context_group` | `m_4 - m_3` | 8925 | -2.956960 | -4.908012 | -6.319674 | -1.219197 | 0.950812 | 0.049188 |
| `combined_minus_transfer_only` | `m_4 - m_2` | 8925 | -0.028839 | -0.085930 | -0.451611 | 0.391708 | 0.521569 | 0.478431 |
| `interaction_difference_in_differences` | `(m_4 - m_3) - (m_2 - m_1)` | 8925 | -2.882563 | -4.946708 | -6.370727 | -1.122257 | 0.936695 | 0.063305 |
| `main_effect_transfer` | `((m_2 - m_1) + (m_4 - m_3)) / 2` | 8925 | -1.509898 | -2.434658 | -3.151711 | -0.613187 | 0.936359 | 0.063641 |
| `main_effect_hierarchy` | `((m_3 - m_1) + (m_4 - m_2)) / 2` | 8925 | 1.508629 | 2.387424 | 0.590298 | 3.055658 | 0.047731 | 0.952269 |

## Attribution and disclosed limits

The four frozen arms are **not a clean factorial**: `target_only` has `lt_loss_factor=0.0` while arms 2-4 have `1.0`; arms 1-2 use individual pooling and arms 3-4 partial pooling; `include_context_group` is true only for arms 3-4; `tune_method=prior_from_idata` only for arms 2 and 4. Because `fit_target` passes `idata` only when `tune_method` is set and the trend potential is built only when `idata is not None` and `tune_method is not None`, `lt_loss_factor=1.0` is inert in arms 1 and 3 and active only in arms 2 and 4. Thus `combined_minus_context_group` (m_4 - m_3) is the only single frozen-field contrast, toggling `tune_method` — both the transferred prior and the active trend potential — so it is not prior-only; the other simple contrasts and the descriptive difference-in-differences/main-effect rows inherit the disclosed pooling/context/trend-potential confounds (`contrast_summary.csv`). No pure causal or interaction attribution is claimed.

Dependence: the 8925 units per arm are not independent — 386 repeated series across 24 monthly origins with overlapping 365-day horizons and shared market shocks; all summaries are descriptive. Outcomes were already observed at T-008/T-009, so this is post-hoc descriptive development analysis, never a confirmation claim; no selection, ranking or re-scoring.

Sources: `accounting.csv` (96 origin × arm rows, `n_join_units` and `n_units_not_joined`, manifest/units sha256) and `per_origin_summary.csv` (96 rows); `failures.csv` is header-only because 0 failures are allowed in a committed bundle (any failure/exclusion/count mismatch stops BLOCKED). Raw units/forecasts and the results trees are gitignored/machine-local; clone verification is limited to the committed tables, hashes, inputs and fixed point (disclosed fixed-point ceiling).

## Non-claims

- Post-hoc descriptive analysis of already-observed retrospective development outcomes (observed at T-008/T-009); not pre-registered before development outcomes and not a confirmation claim.
- No confirmation-origin fit, no confirmation scoring, no re-scoring, no selection or ranking; combined is never used to select or rank a configuration.
- The four frozen arms are not a clean factorial: target_only lt_loss_factor=0.0 vs 1.0 in arms 2-4, individual pooling (arms 1-2) vs partial (arms 3-4), context group only arms 3-4, tune_method only arms 2/4; lt_loss_factor is inert in arms 1 and 3 because tune_method=None suppresses idata and the trend potential; combined_minus_context_group toggles tune_method (transferred prior + active trend potential), single frozen-field but not prior-only; no pure causal/interaction attribution claim.
- The 8,925 units per arm are dependent: 386 distinct stock series across 24 monthly origins with overlapping 365-day horizons and shared market shocks; no significance test, p-value, nominal-confidence interval, standard error, multiplicity adjustment, population or causal claim.
- Reused ^GSPC context posteriors are the frozen T-009 mean-field ADVI source cache (source_method=advi); no MCMC, calibration, coverage, CRPS, PIT, sharpness, interval-validity or covariance/joint-transfer claim.
- No seed-distribution/seed-variability claim, no §11 posterior-predictive claim, no negative-transfer regime or seasonal-potential diagnostic claim, no negative-control or parametric-transfer sensitivity claim, no paper/** or CLAIMS.json edit, no merge or self-review.
- Raw units, forecasts and the results tree are gitignored/machine-local; clone verification is limited to the committed tables, hashes, inputs and fixed point (disclosed fixed-point ceiling for non-derivable metadata).

## Fixed point and commands

MANIFEST.json + SHA256SUMS. MANIFEST.json hashes DESIGN.md, DESIGN.sha256 and the five committed CSV tables, not README.md (which cites this MANIFEST sha256), MANIFEST.json itself or SHA256SUMS. SHA256SUMS hashes every file in this directory except itself. --check verifies the flat checksums, fixed point, DESIGN sidecar, frozen input hashes, sealed-bundle file-count/status match (SHA256SUMS verified live), accounting/row gates, byte-identical table recomputation when the source result trees are present, and README regeneration, naming the row/cell/input on mismatch.

```bash
uv run python fixed_case_studies/stocks/12_four_arm.py --preflight
uv run python fixed_case_studies/stocks/12_four_arm.py --plan
uv run python fixed_case_studies/stocks/12_four_arm.py --run --resume \
  --progress-file fixed_case_studies/stocks/results/four_arm/progress.json
uv run python fixed_case_studies/stocks/12_four_arm.py --collect
uv run python fixed_case_studies/stocks/12_four_arm.py --check
```
