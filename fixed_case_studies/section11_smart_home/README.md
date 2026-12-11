# PROTOCOL §11 retention set — frozen smart-home retrospective matrix (P0-15c / T-022)

This bundle is the committed **index** of the PROTOCOL §11 retention set for
the 33 frozen smart-home cells (`REVIEW/PLAN.md` P0-15, `PROTOCOL.md:278-292`,
`fixed_case_studies/section11/README.md:160` item B-15c). It was produced by
**one reproduction run** of the frozen smart-home retrospective matrix —
experiment `E-0013` (`.pi/state/EXPERIMENTS.jsonl`; collector manifest
`.pi/artifacts/E-0013/manifest.json`, 165 files) — executed at branch head
`0e516c4ae041a5bc66eb7217816e866b732cc8d5` on base
`045f47c78c15c6c153c54c4225c1b2aad5f92940` (PR-037 merge).

The smart-home study is **retrospective development** (`PROTOCOL.md` §3): it
has no confirmation stage
(`tests/test_confirmation_readiness.py::test_smart_home_has_no_confirmation_stage_and_is_retrospective`),
so no human confirmation gate applies and no protocol amendment is involved.
The run is a **reproduction**, not a second evaluation: every cell had to
reproduce its frozen T-009 `units_<tag>.csv` digest or the run would have been
void (`reproduction.csv`; `build_index.py --write` refuses otherwise).

No §11 data file is committed here. The artifacts (`source_posterior_*.nc`,
`transferred_prior_*.json`, `predictive_draws_*.npz`,
`per_horizon_errors_*.csv`) live under the gitignored run results tree; this
bundle records for each one its cell `tag`, `origin`, `config`, target/source
seeds, `role`, `label`, `inference_class`, path relative to the results root,
sha256, byte size, shape and draw count.

| file | what it is |
|---|---|
| `index.csv` | one row per emitted §11 artifact: 63 rows (18 source posterior, 9 transferred prior, 18 labelled predictive draws, 18 per-horizon errors); `source_draws_sha256` links each transferred prior to the flattened source draws the fit recorded |
| `reproduction.csv` | 33 frozen-vs-run `units_<tag>.csv` digests with `n_units`/`n_excluded`/`n_failures`/median per cell, plus one `__summary__` line (33/33 matched); `--check --results-root` re-hashes the 33 units against `run_units_sha256` and the committed baseline digests in `MANIFEST.json` |
| `diagnostics.csv` | one row per split label for the reused NUTS temperature source (3 rows, **2 distinct fits** because `primary` ≡ `origin_apr`): R-hat, ESS bulk/tail, BFMI, divergences, tree depth/hits, `target_accept` and `fit_info_sha256` marked `null` with the reason, mixing verdict |
| `map_diagnostics.csv` | one row per target MAP fit (33 rows) read from the cell manifest `fit_info.map_diagnostics`: `fun`, `jac_l2`, `n_params`, `x_l2`, `nit`, `nfev`, `njev`, `status`, `success`, `message`. `MANIFEST.json` `map_diagnostics` records the summary and the single-start/gradient caveat |
| `requirements.csv` | every retention item at `PROTOCOL.md:280-284` and each of the six categories at `:286-292`, quoted, with `met`/`partial`/`absent` and the reason |
| `manifest.json` | lowercase, gate-shaped provenance: `commit_sha`, `seeds`, `environment`, `reproduction_command` |
| `MANIFEST.json` | full provenance: schema, task, base/code-head SHA, run id, command, environment, seeds (rule + all 33 cells), input digests (data, `uv.lock`, writer code, temperature traces, baseline units, PROGRESS.md), counts, labels, gaps, reproduction summary, failures census, timestamps, fixed point, non-claims |
| `SHA256SUMS` | `sha256sum` of every bundle file except itself |
| `build_index.py` / `prepare_run.py` | the index builder and the frozen-input preparer; both are hashed in `MANIFEST.files` and `SHA256SUMS`, so an edit reds `--check` until the bundle is resealed |

**Fixed point.** `MANIFEST.json` + `SHA256SUMS` are the only self-excluded files
(a file cannot hash itself). Every other file in this directory, including the
builder code `build_index.py` and the preparer `prepare_run.py`, is listed in
both; an edit to either script reds `--check` until the bundle is resealed.
`build_index.py --check` re-verifies the hashes, the row counts, the gate
shape and — when the results tree is present — re-hashes every referenced
artifact against its `index.csv` entry. A coordinated rewrite of
`MANIFEST.json` and `SHA256SUMS` is detectable only by re-running
`--write`/`--check`.

## What the run executed

- Base `045f47c78c15c6c153c54c4225c1b2aad5f92940` (PR-037 merge); branch
  `work/T-022-p015c-smart-home-retention`; run head
  `0e516c4ae041a5bc66eb7217816e866b732cc8d5`; run id
  `t022-section11-smart-home`.
- Exactly the frozen cells: the 7 frozen `smart_home/config.py`
  `MAIN_MATRIX` configurations (`main`, `no_transfer`, `target_only`,
  `context_group`, `regularised`, `uniform_constant_off`, `shrinkage_10`) ×
  the 3 frozen split labels (`primary`, `origin_apr`, `origin_jul`) = **33
  cells**: 2 finalists × 3 repeated seeds × 3 splits (18) + 5 non-finalists ×
  1 seed × 3 splits (15). No `--force`, no extra config or split, no fetch
  stage.
- Seeds: finalists use `common.FINALIST_SEEDS = (42, 20240816, 7)`; the other
  five use `runner.seed_for(split_index, config_index) = 42 + 100*split_index
  + config_index` in `cfg.MAIN_MATRIX` order (44/45/46/47/48 on `primary`,
  144/145/146/147/148 on `origin_apr`, 244/245/246/247/248 on `origin_jul`).
  The temperature source seed is the frozen `BASE_SEED=42` for every split;
  the full 33-row table is `MANIFEST.json` `seeds.cells`.
- The three cached Boston-temperature NUTS traces were copied byte-identically
  from the T-009 run (commit `258a391`) and reused: `.pkl` sha256
  `1ab17b3b…` (primary), `460c291e…` (origin_apr), `d1cfd9e1…` (origin_jul);
  exactly three `.pkl` files before and after, so there was **no temperature
  refit**. The traces have no `.fit_info.json` sidecar (the T-009 runner
  predates it), so `diagnostics.csv` recomputes the source diagnostics from the
  retained `posterior`/`sample_stats` draws and records
  `fit_info_sha256=null` with that reason.
- Command (also in `manifest.json:reproduction_command` and
  `MANIFEST.json:command`; do not retype it from prose):

  ```bash
  cd /home/jovan/repos/vangja/.pi/state/worktrees/T-022 && \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
  uv run python fixed_case_studies/run_pipeline.py --study smart_home \
      --profile full --stages main --run-id t022-section11-smart-home
  ```

  `VANGJA_PROFILE=full` and `JAX_PLATFORMS=cpu` are set by the pipeline's
  `stream_command`; no GPU, HPC or second job was used.
- Two cells (`main__primary__seed42`, `main__primary__seed20240816`) were
  completed by the resume smoke at the same commit and were replayed from
  their atomic per-cell checkpoints, not refit; the remaining 31 were fitted
  by the run. All 33 cell manifests record the run head `0e516c4`
  (`MANIFEST.json` `provenance.cell_commits`: 33/33).
- Run elapsed 95.1 s for 33 cells, exit code 0
  (`fixed_case_studies/results/pipeline/t022-section11-smart-home/manifest.json`
  under the gitignored results tree). The stage log shows the three
  `§11 source-posterior engine: h5netcdf` lines (the two smoke starts plus the
  run) and the cell lines; it shows **no sampler output** — every target is a
  MAP fit (`method='mapx'`, `smart_home/runner.py:170-183`).
- Frozen inputs, recorded by `prepare_run.py` in
  `.pi/artifacts/tasks/T-022/preflight.json` (12/12 checks ok): data tree
  digest `dfafc804259f369e65478fc698400e9e6e1c6038828ebb2b57934c662245db3e`
  over 3 CSVs / 154,364 B (`'<relpath> <sha256>'` lines, sorted, no trailing
  newline), 3/3 file hashes equal to the committed `data_sha256.json`;
  `uv.lock` sha256 `5b314d92…`; NetCDF engine `h5netcdf` 1.8.3 + `h5py`
  3.16.0; ≥ 5 GiB free. The same data digest and file count were re-measured
  after the run (unchanged). The preflight's `cell_tags_absent` check was
  evaluated **before** the smoke; the archived preflight is the pre-run proof
  and is what `build_index.py` consumes.
- **Loader metadata egress is disclosed, not hidden.** The frozen runner
  loads its datasets through `src/vangja/datasets/loaders.py:452`
  (`load_kaggle_temperature`) and `:554` (`load_smart_home_readings`), which
  call `kagglehub.dataset_download()`; `kagglehub` 1.0.2 resolves the dataset
  *version* over `api.kaggle.com` even when the payload is cached
  (`DatasetHttpResolver._resolve` → `_get_current_version`). No bytes were
  downloaded, the fetch stage was not selected, and the frozen data tree
  digest is identical before and after. Same frozen-loader egress class as
  RV-037-F2.

## What the run wrote (and what it is not)

- **33/33 cells reproduced.** Every run `units_<tag>.csv` sha256 equals the
  frozen T-009 baseline digest; `n_units` = 4 per cell (132 total),
  `n_excluded` = 0 and `n_failures` = 0 in every cell; the maximum absolute
  cell-median difference is `0.0` (`reproduction.csv`). The seven per-config
  medians, recomputed with the frozen seed-collapse recipe (drop excluded
  rows; mean `rel_mae` across seeds per `(config, series, origin)`; median
  over the resulting 12 units), are:

  | config | run 6 dp | baseline 6 dp | PROGRESS.md 3 dp |
  |---|---|---|---|
  | `main` | 0.850589 | 0.850589 | 0.851 |
  | `regularised` | 0.853742 | 0.853742 | 0.854 |
  | `shrinkage_10` | 0.973836 | 0.973836 | 0.974 |
  | `context_group` | 1.263010 | 1.263010 | 1.263 |
  | `no_transfer` | 1.263025 | 1.263025 | 1.263 |
  | `uniform_constant_off` | 1.340797 | 1.340797 | 1.341 |
  | `target_only` | 1.976016 | 1.976016 | 1.976 |

  The 12 units per config are only **8 distinct `(series, window)`
  evaluations**, because `primary` and `origin_apr` are the same window; the
  frozen median therefore weights the April window twice. That is inherited
  from the frozen matrix, not changed here.

  The veto certifies the **scored panel** only. No frozen digest exists for
  the §11 payloads, whose integrity is the writer's recorded digest plus the
  re-hash in `--check`; the median comparison is a seed-collapse rounding
  consistency check (delta exactly 0 here because the units digests are
  equal), not independent evidence. **What a clone can and cannot verify:**
  the committed bundle hash chain, the PROGRESS.md 3-dp anchor and the
  recorded digests are verifiable from a clone; the committed
  `reproduction.csv` and `MANIFEST.inputs.baseline` digests are cross-checked
  cell-by-cell in both `--check` modes. What a clone without the results tree
  cannot do is re-hash the unit **bytes** or the §11 payloads; only the run
  tree (or re-running the stage) can do that. `--check --results-root` also
  re-hashes the 33 units against `reproduction.csv` and the committed baseline
  digests when the run tree is present.
- **63 §11 files** (exactly the expected set, no strays): 18
  `source_posterior_<tag>.nc`, 9 `transferred_prior_<tag>.json` (the 9 `main`
  cells; the 9 `no_transfer` cells record exactly one structural
  `transferred_prior` gap and nothing else), 18 `predictive_draws_<tag>.npz`,
  18 `per_horizon_errors_<tag>.csv`. 18 finalist cells carry an
  `artifact_schema 1.1` `uncertainty` block; the 15 non-finalist cells carry
  none, by design (`03_run_main.py:69,91` enables the writer for the frozen
  finalists only).
- `source_posterior_<tag>.nc` is a DataTree NetCDF with `posterior` +
  `sample_stats` groups and self-describing attrs; it is the cached NUTS
  temperature posterior the target was transferred from (2000 draws, 2
  chains × 1000). The 18 files are the 3 cached `.pkl` traces — **2 distinct
  source fits**, because `primary` and `origin_apr` are the same training
  window — written once per finalist cell (distinct tags/attrs, therefore
  distinct file sha256). The 18 finalist cells hold **12 distinct
  `predictive_draws` files and 4 distinct `per_horizon_errors` files**, for
  the same reason: the two labels produce identical targets.
- `transferred_prior_<tag>.json` carries the source-var → prior-name mapping,
  per-variable and joint mean/sd/covariance/correlation, the source package
  versions, `source_draws_sha256`, `source_posterior_sha256`,
  `source_covariance_capable=true`, `mean_field=false`,
  `fit_mapping_matches=true` and `source_method=nuts`. In the 9 `main` cells
  the transferred prior is one Fourier group (`fs_0 - beta`, 10 coefficients;
  `joint.size = 10`); the 9 files hold 2 distinct source draw sets. The
  index's `draws=2000` for this role is the **source** draw count the moments
  were computed from, not a per-prior draw count — the JSON holds moments.
- `predictive_draws_<tag>.npz` metadata for **all 18** finalist cells:
  `label=map_residual_heuristic`, `inference_method=mapx`,
  `inference_class=map_point`,
  `distribution=student_t_residual_calibrated`,
  `includes_observation_noise=false`, `usable_for_interval_scores=false`,
  `aligned_with_forecasts=true`, `draws` shape `(200, 4, horizon)`. The
  label description in the file itself says it is a residual-calibrated
  heuristic, **not** a posterior predictive and not usable for interval
  scores.
- `per_horizon_errors_<tag>.csv` carries `series`, `group_code`, `ds`, `h`,
  `draw_index`, `days_ahead`, `y`, `yhat`, `error`, `abs_error`,
  `squared_error` for every aligned test observation; the builder recomputes
  `error = y - yhat`, `abs_error`, `draw_index = h - 1` and joins every
  `(series, ds)` row back to the cell's forecast frame, requiring
  `yhat == yhat_<group_code>`.
- **Source diagnostics (3 rows, 2 distinct fits, `diagnostics.csv`).** The
  reused traces are well mixed on the project thresholds — max R-hat
  1.0044/1.0054, min ESS-bulk 3855.2/3801.2, min ESS-tail 1410.7/1464.2, min
  BFMI 1.1047/1.0299, 0 divergences, observed max tree depth 3, 0 depth-limit
  hits, 0/12 parameters below ESS 400 — unlike the under-mixed stocks
  sources. Two honest caveats: 2 chains is the minimum for R-hat, and the
  T-009 fits have no `.fit_info.json`, so `target_accept` and the sampler
  settings are unknowable (recorded as `null`); an ESS-bulk above the 2000
  draws is arviz's `tau ≥ 1/log10(N)` clamp, not 2000 independent draws.
  Even so, this only says the *source* draws are usable; the transferred
  prior is the prior each **MAP** target fit was given, not an independent
  posterior estimate, and no covariance-preservation claim rests on it.
  `primary` and `origin_apr` share train_start/train_end `2016-01-01` →
  `2016-04-01` and therefore the same source fit; their identical diagnostics
  values are expected, the shared `source_draws_sha256` proves it, and the
  two `.nc` digests differ only because the tag/attrs differ.
- **Target MAP diagnostics (33 rows, `map_diagnostics.csv`).** Every cell's
  `fit_info.map_diagnostics` is indexed: L-BFGS-B `fun`, `jac_l2`, `x_l2`,
  `nit`/`nfev`/`njev`, `status`/`success`, `message`. All 33 cells are a
  **single start** (no multi-start), `status=0` means the relative function
  reduction, and `jac_l2` runs 0.020–41.80 (median 0.131) — above the
  `1e-2` `map_gradient_norm_max` reference in
  `.pi/skills/bayesian-workflow/scripts/diagnose_idata.py:27` in every cell.
  That reference is keyed to a different field (`gradient_norm`) and is a
  skill-script default, not a protocol gate; the non-smooth one-sided
  transfer potentials are a plausible but unverified explanation for a
  non-zero subgradient, and no optimality certificate exists. It is disclosed
  as an optimizer limit, not a diagnosis and not evidence of a better or
  worse forecast.
- Failure census: 33/33 cell manifests present, pipeline exit code 0,
  progress 33/33, 0 cells with emission warnings, no `failures.csv`
  (`MANIFEST.json` `failures`; read from the pipeline manifest and progress
  file, never asserted).
- **Two split labels are the same window.**
  `smart_home/config.py:36-45` and `03_run_main.py:46-61` give `primary`
  and `origin_apr` the same train_start `2016-01-01`, train_end `2016-04-01`
  and the **same 260-day horizon**; `origin_jul` has train_end `2016-07-01`
  and a 169-day horizon. The frozen matrix has three split labels but **two
  distinct training windows** and two distinct horizons (260 and 169 days);
  that is recorded, not changed, and it is why the 18 finalist cells hold only
  12 distinct predictive-draw files.

### What it is not

- Every target predictive draw is the labelled **MAP heuristic**
  (`map_residual_heuristic`), not a posterior predictive; the file and manifest
  both mark it `usable_for_interval_scores=false`. No target interval may be
  scored (CRPS, PIT, coverage, sharpness) from these files.
- The repeated finalist seeds are a **reproducibility device** (they are
  themselves part of the frozen baseline), not a seed-variability estimate.
  Every numeric result is seed-invariant: the three seeds produce
  byte-identical `forecasts_<tag>.csv` and `per_horizon_errors_<tag>.csv`,
  identical objective/gradient and identical cell medians to 16 dp, and
  element-identical residual-heuristic `.npz` `draws` arrays. Only seed
  labels and file-identity metadata differ: the `seed` column in
  `units_*.csv`, the `.npz` `fit_seed` field, and per-cell tag/filename,
  timestamps and pointer hashes (e.g. `source_posterior_sha256`); hence the
  file sha256. So the 18 finalist cells are a plumbing/reproducibility check,
  not replication or variance.
- The three temperature traces were **reused**, not refit; there is no
  `.fit_info.json` sidecar for them, so `fit_info_sha256`/`target_accept` are
  `null` and the source diagnostics are recomputed from the retained draws.
- The `.npz` metadata carries `n_available_draws = -1`, a pre-existing writer
  sentinel meaning "not recorded" (not a draw count); a future interval-score
  script must not read it as a count.
- No calibration, coverage, CRPS, PIT, sharpness, covariance-preservation or
  seed-variability claim is made or supported by this bundle.
- The §11 data files are not committed: they live under the gitignored,
  machine-local results tree, so re-hashing `index.csv` requires that tree.
  Only path + sha256 + shape + draw count are committed.

## PROTOCOL §11 coverage

`requirements.csv` quotes every item and states the reason. The 17-row verdict
distribution is **9 met / 3 partial / 5 absent**:

- **met** — configurations; splits and origins; seeds; environment (branch,
  commit, package versions); aligned observations and forecasts; source draws;
  MAP/ADVI/NUTS diagnostics; per-horizon errors; warnings and failures.
- **partial** — transferred prior parameters and covariance (9 `main` cells
  have the moments and the 9 `no_transfer` cells the structural gap, but the
  moments document the prior given, not an independent estimate); category 1
  (selected transfer model) and category 2 (selected non-transfer Vangja
  model) — the source draws, prior moments where applicable, labelled draws
  and errors exist, the posterior-predictive part does not (MAP targets).
- **absent** — posterior-predictive draws for finalists (needs NUTS target
  refits, P1-4); category 3 (the main probabilistic baseline: the frozen
  baselines are classical point forecasts; adding one would be a protocol
  amendment); categories 4 and 5 (representative successful/negative-transfer
  cases: the 2016 outcomes were already observed in the original study, so no
  outcome-blind selection rule can now be pre-registered; the full 33-cell
  panel is retained as a superset substitute, not the category); category 6
  (joint-vs-marginal covariance comparison: needs the frozen parametric arm,
  P0-17).

**P0-15 stays PARTIAL.** Still absent: real posterior-predictive draws for the
six §11 categories (P1-4, NUTS target refits), category 6 /
joint-vs-marginal (P0-17), repeated-seed stocks finalists (P1-10), and §11
categories 3/4/5 as above. B-15c (this bundle) is now present.

`fixed_case_studies/section11/**` (the stocks bundle) is frozen and remains
byte-identical to the base: it is not resealed by this task. Its
"What remains absent" list still names B-15c as absent because that list
predates this run; read it together with this bundle.

## Reproduce / verify

```bash
cd .pi/state/worktrees/T-022

# verify the committed bundle; re-hash every referenced artifact when the
# gitignored results tree is present
uv run python fixed_case_studies/section11_smart_home/build_index.py --check
uv run python fixed_case_studies/section11_smart_home/build_index.py --check \
    --results-root fixed_case_studies/smart_home/results/main
sha256sum -c fixed_case_studies/section11_smart_home/SHA256SUMS

# prepare the frozen inputs in a fresh worktree (writes preflight.json; the
# run must not start unless it reports status ok)
uv run python fixed_case_studies/section11_smart_home/prepare_run.py \
    --source-root /home/jovan/repos/vangja/.pi/state/worktrees/T-009 \
    --data-root /home/jovan/repos/vangja \
    --baseline-dir /home/jovan/repos/vangja/.pi/artifacts/tasks/T-022/baseline \
    --out /home/jovan/repos/vangja/.pi/artifacts/tasks/T-022/preflight.json --copy

# rebuild this bundle from the run's results tree (refuses unless all 33 cells
# reproduce their baseline units digest and the stage exited 0 with 33/33)
uv run python fixed_case_studies/section11_smart_home/build_index.py --write \
    --run-id t022-section11-smart-home \
    --preflight /home/jovan/repos/vangja/.pi/artifacts/tasks/T-022/preflight.json \
    --command '<the exact command in manifest.json>' \
    --code-head-sha 0e516c4ae041a5bc66eb7217816e866b732cc8d5 \
    --env-file /home/jovan/repos/vangja/.pi/artifacts/tasks/T-022/run-env.json
```

`--check` is green in both modes (with and without the results tree) at the PR
head. With the tree it reports 63 §11 artifacts **and 33 units** re-hashed
(the units against `reproduction.csv` and the committed baseline digests);
without the tree it prints `units not re-hashed (results tree absent)` so the
`cells matched` string is not mistaken for a re-verified veto. The frozen
stocks bundle check `sha256sum -c fixed_case_studies/confirmation/SHA256SUMS`
stays 11/11 and `fixed_case_studies/section11/SHA256SUMS` is untouched.
