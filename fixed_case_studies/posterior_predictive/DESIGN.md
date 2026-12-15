# Posterior-predictive finalist runs — PROTOCOL §11 six-category design (T-031 / PLAN P1-4)

- **Task:** T-031 (P1-4), plan item `Vangja-project/REVIEW/PLAN.md:262-266`
  ("Posterior-predictive draws are saved for all required categories.") and
  `PROTOCOL.md` §11 (`:278-295`). Base
  `09fc9f31bf77d85039682db9b2c0aa3cfb557d59` (T-030/PR-056 merge); branch
  `work/T-031-p14-posterior-predictive`; worktree
  `.pi/state/worktrees/T-031`.
- **Design status:** pre-registered **before any real posterior-predictive
  fit**. This file's sha256 is committed as
  `fixed_case_studies/posterior_predictive/DESIGN.sha256`; `--plan`, `--run`,
  `--collect` and `--check` verify the sidecar and refuse a mismatch. The
  design commit precedes the stage commit, the one-cell pilot, the experiment
  record and the single queued local run. After the run no tolerance, category
  rule, endpoint, seed or subset changes. The methodologist reviewed r1
  (`DESIGN_r1.md` sha256
  `075defdbcfbd961fd0effe0b1551ea331971a101cdfa3bf000c57d9afe1a894f`, verdict
  changes_required, 5 items, no protocol amendment) and the required changes
  are applied in this r2 text before the design commit.
- **No protocol amendment.** PROTOCOL §11 requires rich posterior and
  posterior-predictive output for at least the six categories and explicitly
  states "Full NUTS and full posterior-predictive sampling are not required
  for every development-grid configuration." This design uses only the
  frozen finalists, frozen origins/splits, frozen data and the 24 cached
  `^GSPC` NUTS source triples / 3 cached Boston-temperature traces read-only.
  It changes no frozen registry, origin, split, metric, exclusion, seed rule
  or config, adds no probabilistic baseline (category 3 remains absent), makes
  no covariance comparison (category 6 remains absent), and selects/ranks/
  re-scores nothing. The methodologist is asked to confirm or reject this
  reading; if an amendment is required, implementation stops BLOCKED.

## 1. Question and scope

P1-4 asks for posterior-predictive draws for the six categories required by
`PROTOCOL.md:286-292`. The frozen confirmation targets are MAP point fits
(`stocks/runner.py:271-303`, `smart_home/runner.py:157-181`), so all frozen
`predictive_draws_*.npz` are labelled `map_residual_heuristic` and are not
posterior predictives (`section11/README.md`, `section11_smart_home/README.md`).
The stocks target parameter vectors are 9,962-21,725 parameters
(`jac_shape`: `seasonal_reg_on` 9,963; `no_transfer` 9,962; `transfer_only`
21,725; `target_only` 21,712; T-021 cell manifests), so full NUTS target
refits on a panel are infeasible inside the 8 h local budget.

This design therefore pre-registers a **cost-bounded, pre-registered subset of
frozen-finalist cells** with a **justified approximate-VI target posterior**
(mean-field ADVI, §3), emits the full §11 uncertainty set per fitted cell via
the existing `common.save_uncertainty_artifacts` writer (which labels a
non-MAP trace with a real posterior as `posterior_predictive`, adds
observation noise and records `inference_class=vi_meanfield`), and freezes a
thin committed index bundle. It makes no calibration/coverage/CRPS/PIT,
covariance or new confirmation claim.

### Eight frozen inputs (read-only; preflight re-verifies every one)

1. **Stocks data tree** copied read-only into this worktree
   (`fixed_case_studies/stocks/data/`): 614 files, 565,242,193 bytes, digest
   `177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5`
   (`sha256` over sorted `'<relpath> <sha256>'` lines relative to the stocks
   data root, no trailing newline; recipe in
   `section11/MANIFEST.json:inputs.data`), with 48 universe files including
   all 24 frozen confirmation universes and 562 ticker CSVs.
2. **Stocks frozen registry**
   `fixed_case_studies/stocks/config.py` sha256
   `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52`.
3. **Frozen confirmation origins**
   `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` sha256
   `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0`
   (matches its `.sha256` sidecar), 24 origins 2023-01-01..2024-12-01.
4. **24 cached `^GSPC` NUTS source triples** copied read-only into
   `fixed_case_studies/stocks/results/posterior_predictive/source_cache/`
   (24 × `.pkl` + `.json` + `.fit_info.json` = 72 files, no stray file):
   every `fit_info` sha256 equals
   `confirmation/MANIFEST.json:source_fits.origins[*].fit_info_sha256`, and
   the source seed equals `runner.source_seed_for(origin)`.
5. **T-021 stocks results tree** (machine-local, read-only): 96/96 manifests,
   units, forecasts, `source_posterior_*.nc`, `predictive_draws_*.npz` and
   `per_horizon_errors_*.csv`, plus 48 `transferred_prior_*.json`; its
   96-cell `confirmation/MANIFEST.json` is the frozen reference.
6. **T-022 smart-home results tree** (machine-local, read-only): 33
   `units_*.csv` + 33 `manifest_*.json`, all 33 units sha256 equal
   `section11_smart_home/reproduction.csv` `run_units_sha256` (33/33); 3
   temperature traces `temp_cache/temp__{primary,origin_apr,origin_jul}__seed42.pkl`
   + `.json`; and 3 frozen data CSVs
   `fixed_case_studies/smart_home/data/{smart_home_daily,boston_temp_until_20160401,boston_temp_until_20160701}.csv`
   (3 files, 154,364 B, digest
   `dfafc804259f369e65478fc698400e9e6e1c6038828ebb2b57934c662245db3e` over
   sorted `'<relpath> <sha256>'` lines, matching
   `section11_smart_home/prepare_run.py:73-75`). The 3 temperature pkl+json
   files are copied read-only into
   `fixed_case_studies/stocks/results/posterior_predictive/temp_cache/`; the
   3 data CSVs are read directly from the T-022 worktree (never written).
   No smart-home data loader is called (no `kagglehub` network metadata
   egress); the frozen CSV copies are split with the exact
   `smart_home.config.train_test_for_split` rule in `--run`.
7. **Sealed bundles** `sha256sum -c SHA256SUMS` green before and after:
   `confirmation/`, `section11/`, `section11_smart_home/`, `map_multistart/`,
   `historical_provenance/`, `negative_control/`, `repeated_seeds/`,
   `covariance_comparison/DESIGN.sha256`, and `reaudit/` (46/46 from the repo
   root; the D-038/D-039/D-040/D-043/D-045 re-audit reseal is the only allowed
   change there, in attempt 2).
8. **Disk** free >= 3 GB (849 GB observed).

Any mismatch or missing input fails preflight/run with a named error and
STOPs; no fetch, no source refit, no smart-home data write.

## 2. Frozen panel: exact cells, tags, seeds

The frozen finalist universes are the four stocks
`run_pipeline.CONFIRMATION_CONFIGS = (seasonal_reg_on, no_transfer,
transfer_only, target_only)` on the 24 frozen confirmation origins, and the
smart-home finalist pair `smart_home/config.py:196 FINALIST_PAIRS =
[("main", "no_transfer")]` on the three frozen splits. Because full NUTS/VI
sampling is not required for every grid configuration, the pre-registered
P1-4 panel is the **fixed outcome-blind subset** below (10 cells = 4 stocks +
6 smart-home); the remaining 23 confirmation origins and the repeated seeds
are NOT run and no full-panel claim is made.

### 2.1 Stocks (4 cells)

- **Fixed origin:** `2023-01-01`, index 0 of the frozen
  `CONFIRMATION_ORIGINS.csv` (earliest frozen origin). This is a fixed
  origin-index rule, not an outcome or performance selection.
- **Configs:** all four frozen `CONFIRMATION_CONFIGS` in frozen order.
- **Target seed:** `runner.seed_for(0, ci) = 42 + 0*100 + ci` for config index
  `ci` in `CONFIRMATION_CONFIGS` order:
  `seasonal_reg_on=42`, `no_transfer=43`, `transfer_only=44`,
  `target_only=45`. (These are the frozen confirmation cell seeds for origin
  index 0; the method changes to ADVI, so this is a distinct
  `posterior_predictive` cell, never a re-score or replacement of the frozen
  MAP confirmation cell. It is not a `FINALIST_SEEDS` repeated-seed panel.)
- **Source seed:** `runner.source_seed_for("2023-01-01") = 120042` (one
  cached `^GSPC` NUTS source, reused read-only for all four cells).
- **Horizon/preprocessing (frozen, no override):** `HORIZON_DAYS=365`,
  `TARGET_WINDOW_DAYS=91`, `CONTEXT_WINDOW_DAYS=1460`, `MIN_TRAIN_OBS=50`,
  trading days only, `load_stock_data(..., interpolate=False)`, frozen
  per-origin universe from `data/universe/universe_2023-01-01.csv`, context
  `^GSPC`, `runner.load_origin_data` -> `runner.rescale_dataset` ->
  `runner.load_or_fit_source(..., method="nuts", seed=120042)` ->
  `runner.build_target_model` -> mirrored `runner.fit_target` kwargs (below).
  No `--max-stocks`, no `--horizon-days` option exists.
- **Tag:** `common.uncertainty_tag(config, origin, seed,
  tag_suffix="__posterior_predictive")` =
  `<config>__2023-01-01__seed<seed>__posterior_predictive`; all four tags are
  unique and disjoint from the frozen `confirmation`/`section11` tags.

### 2.2 Smart home (6 cells)

- **Configs:** frozen finalist pair `main`, `no_transfer` (`config.py:196`).
- **Splits:** the three frozen split labels in `smart_home/03_run_main.py`
  order: `primary`, `origin_apr`, `origin_jul` (definitions from
  `smart_home/config.py:38-45`; `primary` and `origin_apr` share the
  2016-01-01..2016-04-01 training window, recorded not changed).
- **Target seed:** `42` (`common.FINALIST_SEEDS[0]`) for every smart-home
  cell; one deterministic seed, no seed-variability claim.
- **Source seed:** `42` (`common.BASE_SEED`) for the copied Boston-temperature
  trace of each split (`temp__<split>__seed42`), no temperature refit.
- **Data/split construction:** the frozen T-022 CSVs are read read-only:
  `smart_home_daily.csv` filtered by the frozen `train_test_for_split` rule
  (`train = ds < train_end`, `test = train_end <= ds <= DATA_END`) and the
  matching `boston_temp_until_<cutoff>.csv` (`20160401` for `primary` and
  `origin_apr`, `20160701` for `origin_jul`), identical to the frozen CSVs
  `01_fetch_data.py` wrote. The target model uses
  `smart_home.runner.build_target_model(cfg)` and mirrored
  `smart_home.runner.fit_target` kwargs (below), with cached temperature
  trace loaded by `smart_home.runner.load_or_fit_temp_model` from the copied
  read-only `temp_cache` (which never refits because pkl+json are present).
- **Tag:** `<config>__<split>__seed42__posterior_predictive` (unique; disjoint
  from frozen smart-home tags).
- Smart-home outputs are **retrospective/illustrative** (PROTOCOL §3).

### 2.3 Stage label and output paths

- Stage label: `posterior_predictive` in every manifest (stocks and
  smart_home), distinct from `confirmation`, `seed_robustness` and
  `retrospective`. Never pooled with, substituted for, or compared as the
  frozen confirmation panel.
- One results root: `fixed_case_studies/stocks/results/posterior_predictive/`
  (gitignored), containing the four stocks cells, the six smart-home cells,
  `source_cache/` (24 read-only `^GSPC` triples), `temp_cache/` (3 read-only
  temperature pkl+json), pre/post snapshots and `progress.json`.
- Per-cell outputs (deterministic):
  `manifest_<tag>.json`, `units_<tag>.csv`, `forecasts_<tag>.csv`,
  `source_posterior_<tag>.nc`, `transferred_prior_<tag>.json` (transfer
  configs only: stocks `seasonal_reg_on`, `transfer_only`; smart_home `main`;
  the others record the structural `transferred_prior` gap),
  `predictive_draws_<tag>.npz`, `per_horizon_errors_<tag>.csv`.
- Failures go to `failures.csv` via `common.record_failure`; availability is
  recorded in each manifest `extra.availability` (stocks) and never dropped.

## 3. Target posterior-predictive inference method (frozen)

**Method: `advi` (PyMC mean-field automatic differentiation variational
inference) through the existing `TimeSeriesModel.fit` path**
(`src/vangja/time_series.py:1025-1032`: `pm.fit(n, method="advi",
start=initval_dict, random_seed=seed, progressbar=False)` then
`approx.sample(draws=samples, random_seed=seed)`). `TimeSeriesModel.fit`
supports `advi`, `fullrank_advi`, `svgd` and `asvgd`
(`src/vangja/time_series.py:1025-1032`), and `common.inference_class` maps
`advi`/`svgd` to `vi_meanfield` and `fullrank_advi` to `vi_fullrank`
(`fixed_case_studies/common.py:736-746`). **Mean-field (diagonal) ADVI is
chosen for cost**; full-rank ADVI, SVGD and NUTS are not run (full-rank on
9,962-21,725 parameters and NUTS on one CPU core are infeasible inside 8 h).
Mean-field ADVI produces a `model.trace` posterior and therefore the
writer-verified `posterior_predictive` label with
`inference_class=vi_meanfield` (`common.posterior_predictive_label`: trace
present and method not in `{map, mapx}`). `TimeSeriesModel.fit` discards any
ELBO history, so no convergence diagnostic exists; n=2000 iterations and 200
draws are a coarse fixed-budget approximation, not a converged posterior.

**Why not NUTS.** A full NUTS target refit on 9,962-21,725 parameters per cell
is infeasible on one CPU core within 8 h; the cached `^GSPC` NUTS sources are
themselves under-mixed (`section11/diagnostics.csv`: max R-hat 1.07-1.46,
min ESS-bulk 4.35-37.7, 974-992/1000 tree-depth hits, 0/24 usable) and are
reused only as frozen transfer inputs, not refit. Mean-field ADVI is a
deliberately approximate, diagonal variational posterior: it is not a
covariance-preserving inference and no convergence/uncertainty-validity claim
is made (P2-1 later).

**Frozen settings (identical for every cell):**

| setting | value |
|---|---|
| `method` | `"advi"` (mean-field) |
| `n` (VI iterations) | `2000` |
| `samples` (posterior draws kept) | `200` |
| `chains` / `tune` / `target_accept` / `nuts_sampler` | not applicable to VI; recorded blank/null in index/diagnostics |
| `cores` | 1 (single local process) |
| `random_seed` | per-cell target seed: stocks `42/43/44/45`, smart_home `42` |
| `n_predictive_draws` | `200` per cell (`save_uncertainty_artifacts`) |
| predictive draw-subsample seed | the cell target seed (`seed=cell_seed`) |
| observation noise | included by `common._posterior_ensemble` (`mu + sigma_draw * scale * epsilon`); writer records `distribution="posterior_draws_with_observation_noise"`, `includes_observation_noise=true`, `usable_for_interval_scores=true` (the writer's flag for observation-noise inclusion, **not** a calibration/validity claim) |
| label / inference class | `posterior_predictive` / `vi_meanfield` (never `map_residual_heuristic` for a claimed posterior predictive) |

**Frozen fit kwargs (mirroring the frozen runner, no config/scaling/transfer
change):**

- Stocks: `scaler="maxabs"`, `scale_mode="complete"`,
  `sigma_pool_type="individual"`, `t_scale_params=source_model.t_scale_params`,
  `random_seed=seed`, `progressbar=False`, plus `idata=source_model.trace` when
  `cfg.tune_method is not None` (and `include_source_in_target`/`source_data`
  if a config had `include_context_group`; the four frozen configs do not).
  The helper `runner.fit_target` is mirrored locally only to pass `n`/`samples`
  (it exposes `method` but not VI iteration/draw counts); model construction,
  preprocessing, source loading and transfer remain the frozen functions.
- Smart home: `scaler="minmax"`, `scale_mode="individual"`,
  `sigma_pool_type="individual"`, `t_scale_params=temp_model.t_scale_params`,
  `random_seed=42`, `progressbar=False`, `idata=temp_model.trace` when
  `cfg.tune_method is not None`; same local mirror for `n`/`samples`.

**Diagnostics rule.** For ADVI targets, MCMC diagnostics (R-hat, ESS-bulk,
ESS-tail, divergences, tree-depth hits, BFMI) are **not applicable** and are
written blank with `mcmc_diagnostics_applicable=false` and the note
"mean-field ADVI; diagonal variational posterior; no MCMC/R-hat diagnostics;
no convergence claim; `fit()` retains no ELBO/convergence trace" (matching
the writer's `inference_diagnostics` gap). `diagnostics.csv` records per
fitted cell: inference method/class, chain/draw/predictive-draw counts,
`fit_info` location + canonical sha256, warnings, availability gap count and
under-mixing notes, plus the cached **source** diagnostics where available
(`^GSPC` source max R-hat/min ESS-bulk/divergences/tree-depth hits from
`confirmation/MANIFEST.json`; Boston-temperature source diagnostics
recomputed from the copied trace; the `^GSPC` sources are stated under-mixed
and the temperature traces are stated as reused without a fit_info sidecar).
Under-mixed fits/sources are reported, never hidden, and no convergence claim
is made.

## 4. Six-category mapping (`PROTOCOL.md:286-292`)

Every one of the six categories gets an explicit row in the committed
`categories.csv` with verbatim quote, status in
`{satisfied, partial, absent}`, cell/case counts and reason/evidence pointer.
No category is claimed beyond evidence.

1. **The selected transfer model — `partial`.** Stocks
   `seasonal_reg_on` at `2023-01-01` seed 42 (the frozen `SELECTED_CONFIG`,
   `stocks/config.py:253`) plus the additional frozen transfer finalist
   `transfer_only` at `2023-01-01` seed 44; smart home `main` across
   `primary`/`origin_apr`/`origin_jul` seed 42. Posterior-predictive draws
   (`posterior_predictive`, `vi_meanfield`) plus source posterior/transferred
   prior/per-horizon errors are emitted for all these cells. **Coverage is
   partial:** 4/96 frozen stocks confirmation finalist cells (one fixed
   origin x all four configs; the other 23/24 origins remain MAP-only) and
   6/18 frozen smart-home finalist cells (seed 42 only; seeds 20240816 and 7
   remain MAP-only). No full-panel posterior-predictive claim is made.
2. **The selected non-transfer Vangja model — `partial`.** Stocks
   `no_transfer` at `2023-01-01` seed 43 (the frozen non-transfer finalist)
   plus `target_only` at `2023-01-01` seed 45; smart home `no_transfer`
   across the three frozen splits seed 42. Same artifact set (with the
   structural `transferred_prior` gap for `no_transfer`/`target_only`).
   **Coverage is partial** for the same reason: 4/96 stocks and 6/18
   smart-home finalist cells (one stocks origin, one smart-home seed); the
   remaining 23/24 origins and 2/3 smart-home seeds remain MAP-only.
3. **The main probabilistic baseline (where available) — `absent`.** The
   frozen baselines (persistence, drift, seasonal naive, ARIMA,
   Holt-Winters) are classical point forecasts; no probabilistic baseline
   exists in the frozen design. Adding one would be a protocol amendment and
   is not done.
4. **Representative successful-transfer cases — `partial` (pre-registered
   illustrative fixed-index cases).** Confirmation outcomes were already
   observed (T-012), so selecting cases by confirmation transfer outcome is
   prohibited. **Available target series** are defined exactly as the sorted
   included target groups used by the frozen cell (excluding context), i.e.
   the 472 available target tickers at `2023-01-01` in the frozen universe
   (`universe_2023-01-01.csv` minus the 31 missing tickers recorded in the
   cell manifest `extra.availability`). The fixed outcome-blind rule is:
   stocks cell `seasonal_reg_on`/`2023-01-01`/seed 42, cases = the first 3
   tickers in lexicographic order, pre-listed as **`A`, `AAL`, `AAP`**; smart
   home cell `main`/`primary`/seed 42, cases = the first 2 appliances in the
   frozen `SMART_HOME_COLUMNS` order, pre-listed as **`Furnace 1 [kW]`,
   `Furnace 2 [kW]`**. These are illustrative fixed-index cases whose
   posterior-predictive draws exist in the pre-registered payloads; because
   the confirmation outcomes were already observed at T-012, they are **not**
   claimed to be empirically successful-transfer cases and carry no
   success-transfer or transfer-strength claim.
5. **Representative negative-transfer cases — `partial` (pre-registered
   illustrative fixed-index cases).** Same prohibition and fixed-index rule
   over the same defined available target series: stocks cell
   `seasonal_reg_on`/`2023-01-01`/seed 42, cases = the last 3 tickers in
   lexicographic order, pre-listed as **`ZBRA`, `ZION`, `ZTS`**; smart home
   cell `main`/`primary`/seed 42, cases = the last 2 appliances in
   `SMART_HOME_COLUMNS` order, pre-listed as **`Fridge [kW]`,
   `Wine cellar [kW]`**. Again illustrative only; no outcome-based
   negative-transfer selection, no negative-transfer or transfer-strength
   claim.
6. **A representative covariance-capable source comparison — `absent`.**
   `covariance_comparison/DESIGN.md` §6-§7 pre-declares the usability gate
   and outcome `no_empirical_claim` (0/24 usable; max R-hat 1.074-1.459, min
   ESS-bulk 4.35-37.7, 974-992/1000 tree-depth hits;
   `section11/diagnostics.csv`) and §7 requires the wording **"attempted; no
   source posterior meets the usability gate, so no covariance evidence
   exists"** (never "the comparison was not performed"). P1-3's
   marginal/joint comparison is explicitly out of scope here. The cached-source
   `source_posterior_<tag>.nc` files for the fitted stocks cells are written
   among the cell artifacts, but no covariance-preservation or comparison
   claim is made.

## 5. Storage, index and fixed point

The committed thin bundle `fixed_case_studies/posterior_predictive/` contains
**no raw payload/pickle/units/forecasts**:

| file | contents |
|---|---|
| `DESIGN.md`, `DESIGN.sha256` | this pre-registered design + sha256 sidecar |
| `README.md` | truthful narrative with observed counts/results, citations and limits |
| `categories.csv` | exactly 6 rows (categories 1-6), columns `category, requirement, quote, status, cells_or_cases, reason, evidence` |
| `index.csv` | exactly 10 rows, one per fitted-cell posterior-predictive payload (`predictive_draws_<tag>.npz`): `category, study, origin_or_split, config, target_seed, source_seed, tag, inference_method, inference_class, label, distribution, includes_observation_noise, usable_for_interval_scores, n_draws, n_available_draws, draws_subsampled, sampling_settings, path, sha256, bytes, shape, manifest_path, manifest_sha256, source_posterior_path, source_posterior_sha256, transferred_prior_path, transferred_prior_sha256` (`path` is relative to the results root; `sampling_settings` is a deterministic JSON string `{"method":"advi","n":2000,"samples":200,"chains":null,"tune":null,"target_accept":null,"nuts_sampler":null,"cores":1,"n_predictive_draws":200,"draw_subsample_seed":<target seed>}`) |
| `diagnostics.csv` | exactly 10 rows (one per fitted cell) with inference method/class, draw counts, ADVI-not-applicable MCMC fields blank, `mcmc_diagnostics_applicable=false`, variability note, `fit_info` path/digest, warnings, availability note and cached source diagnostics/under-mixing note |
| `failures.csv` | `common.record_failure` columns (`study, stage, origin, config, seed, error, message, traceback, at`) plus `superseded`; header-only if zero |
| `MANIFEST.json` | schema, task, base/branch, code head, fit-run commit, exact command/env, design sha, seed policy + 10 cell seeds, input digests (stocks data, origins, config, 24 source-cache triples, T-022 data/temp/source digests), payload digests/counts, categories, labels, failures census, availability, non-claims, fixed point |
| `SHA256SUMS` | `sha256sum` of every bundle file except itself |

Fixed point: `MANIFEST.json` + `SHA256SUMS` are the self-excluded files.
`MANIFEST.json` hashes every committed bundle file except `README.md` (which
cites the MANIFEST sha), itself and `SHA256SUMS`; `SHA256SUMS` hashes every
file except itself. `--check` verifies the flat checksums, fixed point,
DESIGN sidecar, config/origins/data digests, six-category rows/statuses,
counts, labels/settings/seeds/tags, and — when the machine-local results root
is present — re-hashes every referenced payload against `index.csv`,
re-verifies each cell manifest/uncertainty block, and recomputes the expected
index/diagnostics/categories rows from the results tree, exiting non-zero and
naming the row/cell on any mismatch. In a clone without the results tree it
verifies the committed hashes/counts/fixed point/categories; a coordinated
rewrite of MANIFEST+SHA256SUMS+README is detectable by re-running `--collect`
and diffing (same fixed-point ceiling as the other frozen bundles).
`section11/**` and `section11_smart_home/**` stay sealed and untouched.

## 6. Source-cache / input isolation gate and resume

- Before the first fit, `--run` (and `--preflight`) verifies the design
  sidecar, frozen registry/origins/data, sealed bundles, disk, and:
  - `source_cache/` contains **exactly** the 24 expected `^GSPC` triples
    (72 files, no subdir, no stray, no missing), each `fit_info` sha256 equals
    `confirmation/MANIFEST.json`, source seed equals
    `runner.source_seed_for(origin)`, and all files are read-only;
  - `temp_cache/` contains **exactly** the 3 expected temperature traces
    (`temp__{primary,origin_apr,origin_jul}__seed42.{pkl,json}` = 6 files,
    no stray/missing), digests equal the T-022 originals, read-only;
  - the 3 T-022 smart-home data CSVs match their frozen sha256 digests.
  Missing, mismatched or stray files abort with a named error before any fit.
  `runner.load_or_fit_source` can only refit when a pkl/json is missing; the
  gate makes that impossible. Pre/post snapshots of all 72 source-cache files,
  6 temp-cache files and 3 data CSVs are compared; any change or new source/
  temp file fails the run and the bundle check.
- Per-cell checkpoint: a cell is complete iff `manifest_<tag>.json`,
  `units_<tag>.csv`, `forecasts_<tag>.csv` and an `uncertainty` block (all
  named files present, `common.verify_uncertainty_block` green) exist and
  validate. Resumed runs skip complete cells (`common.progress_tick(tag,
  cached=True)`), refuse partial checkpoints, and never duplicate rows.
- `--run` writes only under the gitignored results root, calls
  `common.progress_tick`, exposes a SIGUSR1 flush/exit-99 path, and has no
  `--max-stocks`/`--horizon-days` override. `--plan` fits nothing and writes a
  deterministic `plan.json` + `plan_manifest.json` enumerating the 10 cells
  with tags, seeds, source-cache stems/digests, output paths, expected payload
  files/draw counts and the six-category coverage map.
- Pilot/smoke subset flags (`--tags`/`--configs`/`--splits`/`--studies`) may
  select only planned cells for the measured pilot and SIGTERM+resume smoke;
  they cannot change targets, horizon, configs, seeds, method or settings.
  The queued job runs all 10 planned cells with no subset.

## 7. Cost model, pilot and pre-run amendment rule

- Budget: at most one local detached CPU job, 1 core, `wallClockHours=8`,
  `noProgressMinutes=60`, thread env `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`,
  `JAX_PLATFORMS=cpu`, `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false
  intra_op_parallelism_threads=1"`.
- Cost model: the one-cell pilot is the most representative selected transfer
  cell (`seasonal_reg_on`/2023-01-01/seed 42) measured end-to-end (load,
  ADVI fit n=2000/samples=200, uncertainty emission, checkpoint manifest).
  Remaining stocks cells are bounded conservatively at <= 2.5x the pilot
  elapsed (max parameter ratio 21,725/9,963 = 2.18); each smart-home cell is
  bounded at <= 0.25x the pilot elapsed (4 series vs 472). Projected wall time
  = pilot + 3*2.5*pilot + 6*0.25*pilot = 10.0x pilot; if that exceeds 6.4 h
  (80% of 8 h), the pre-run amendment rule below applies before any
  full-panel fit.
- **Pilot acceptance gate (before queueing):** the pilot must verify the
  emitted uncertainty block and NPZ/index fields exactly match the frozen
  contract: `label=posterior_predictive`, `inference_class=vi_meanfield`,
  `inference_method=advi`,
  `distribution=posterior_draws_with_observation_noise`,
  `includes_observation_noise=true`, `usable_for_interval_scores=true`,
  `n_draws=200`, all draws finite, `sigma` present in the posterior trace,
  and `sampling_settings` `{"method":"advi","n":2000,"samples":200,...}`.
  Any failure, missing `sigma`, non-finite draw or field mismatch stops or
  amends the design before the full run. The pilot is cost/label validation
  only, not evidence.
- **Pre-run amendment rule:** an amendment is allowed only before any
  full-panel fit (i.e. after the pilot, before the queued full run), with a
  new committed `DESIGN.md` + `DESIGN.sha256` and a disclosure in the PR; it
  must not change the six-category rules/statuses, inference method/label,
  seed policy, non-claims or frozen inputs. Only the cost-driven cell subset
  may shrink, to the minimum panel covering categories 1 and 2: stocks
  `seasonal_reg_on` + `no_transfer` at 2023-01-01 (seeds 42/43) and
  smart-home `main` + `no_transfer` on `primary` only (seed 42) — 4 cells
  total; categories 4/5 illustrative cases then reference those cells'
  fixed-index series. If even the minimum panel projects over 8 h, STOP
  BLOCKED with the measured pilot cost and the smallest decision (e.g.
  smaller `n`/samples or larger time budget) instead of queueing an unbounded
  job. Pilot payloads are discarded and re-run if the design changes.
- After the single run starts, nothing in this design (tolerance, category
  rule, endpoint, seed, subset) changes.

## 8. Non-claims

- No configuration is selected, ranked or re-scored; `SELECTED_CONFIG`
  remains `seasonal_reg_on`; the frozen confirmation MAP numbers are
  unchanged; these cells are a separate `posterior_predictive` panel, never
  pooled with, substituted for or compared as the confirmation panel.
- No new confirmation claim of any kind.
- No covariance-preservation or covariance-comparison claim: the 24 cached
  `^GSPC` NUTS sources are under-mixed and 0/24 meet the usability gate
  (`covariance_comparison/DESIGN.md` §6-§7 pre-declares
  `no_empirical_claim`); category 6 stays absent.
- No calibration, coverage, CRPS, PIT, sharpness, interval-validity or
  posterior-predictive goodness-of-fit claim is made from these draws
  (calibration/analysis is P2-1); `usable_for_interval_scores=true` is the
  writer's observation-noise-inclusion flag (`common.py:986-1041, 1249+`),
  not a calibration/interval-validity claim, and `posterior_predictive` here
  means a diagonal variational (mean-field ADVI) approximation, not a NUTS
  posterior; no covariance or uncertainty-validity claim.
- No convergence, R-hat/ESS/BFMI or optimality claim: ADVI has no MCMC
  diagnostics here (`fit()` retains no ELBO trace; the writer records the VI
  `inference_diagnostics` gap) and the inherited cached sources' under-mixing
  is disclosed, never hidden.
- No claim that posterior predictives change the frozen confirmation
  conclusions; no seed-distribution/variance-component claim (one deterministic
  seed per cell; stocks seeds are the frozen origin-0 confirmation seeds, not
  an independent repeated-seed panel); no claim over the other 23 origins or
  unrun configs/splits.
- Categories 3 and 6 remain absent; categories 4/5 are illustrative
  fixed-index cases with no outcome-based success/negative transfer selection
  and no transfer-strength claim.
- Smart home is retrospective/illustrative (PROTOCOL §3); `primary` and
  `origin_apr` share a training window; no confirmatory claim.
- No data fetch, network, GPU or HPC; no source refit; no smart-home refit or
  write to the T-022/T-021 worktrees; no `paper/**` or `CLAIMS.json` edit; no
  edit to `runner.py`, `common.py`, `config.py`, `run_pipeline.py`,
  `smart_home/**`, any sealed bundle, or any frozen protocol/config. The
  standalone stage `fixed_case_studies/stocks/10_posterior_predictive.py` is
  a targeted analysis like `05_run_ablations.py`, `08_map_multistart.py` and
  `09_repeated_seeds.py`; `run_pipeline.py` remains the single study entry
  point and is not edited.

## 9. Limits and residual uncertainty

- Mean-field ADVI on 9,962-21,725 target parameters is a coarse variational
  approximation; 2000 iterations are not claimed to converge, `fit()` retains
  no ELBO history, and the variational posterior is diagonal (no covariance).
  Draws are approximate posterior predictive draws, not NUTS posterior
  predictive draws; full-rank ADVI/SVGD/NUTS were not run.
- Only 10 pre-registered cells (4 stocks at one fixed origin + 6 smart-home
  cells across three frozen splits) are fitted; no full 24-origin or
  all-config posterior-predictive panel exists, and no generalisation beyond
  these cells is claimed.
- Categories 3 (no probabilistic baseline) and 6 (no usable covariance
  source comparison) are honestly absent under the frozen protocol;
  categories 4/5 are illustrative fixed-index cases, not outcome-selected
  successful/negative cases.
- The cached `^GSPC` sources are under-mixed under the frozen 2x500 settings
  and the Boston-temperature traces have no `fit_info` sidecar; the
  transferred prior is the prior the target fit received, not a stable source
  posterior estimate.
- Stocks availability gaps at 2023-01-01 match the frozen panel (503
  requested / 472 available / 31 missing tickers at that origin); missing
  tickers are recorded, never dropped or replaced. `target_only` has
  individual pooling (21,712 parameters) and `transfer_only` 21,725, so the
  ADVI cost is parameter-count dependent; the pilot measures the selected
  model and the amendment rule bounds the rest.
