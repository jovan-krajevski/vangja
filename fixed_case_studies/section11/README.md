# PROTOCOL §11 retention set — frozen stocks confirmation (P0-15b / T-021)

This bundle is the committed **index** of the PROTOCOL §11 retention set for
the 96 frozen stocks confirmation cells (`REVIEW/PLAN.md` P0-15,
`PROTOCOL.md:278-295`). It was produced by **one authorized reproduction run**
of the frozen confirmation stage — experiment `E-0012`, under the standing
confirmation approval `G-009` / decision `D-012` — with the §11 emission writer
merged in PR-036 enabled by default. The run is a **reproduction**, not a
second evaluation: every cell had to reproduce its frozen units digest or the
run would have been void (`reproduction.csv`).

No §11 data file is committed here. The large artifacts (`source_posterior_*.nc`,
`transferred_prior_*.json`, `predictive_draws_*.npz`, `per_horizon_errors_*.csv`)
live under the gitignored run results tree; this bundle records for each one
its cell `tag`, `origin`, `config`, target/source seeds, `role`, `label`,
`inference_class`, path relative to the results root, sha256, bytes, shape and
draw count.

| file | what it is |
|---|---|
| `index.csv` | one row per emitted §11 artifact: 336 rows (96 source posterior, 48 transferred prior, 96 labelled predictive draws, 96 per-horizon errors); the `source_draws_sha256` column records the writer's sha256 of the flattened source draws each transferred prior was built from (the .nc file digest is a separate column) |
| `reproduction.csv` | 96 frozen-vs-run `units_<tag>.csv` digests with `n_units`/`n_excluded`/`n_failures`/median per cell, plus one `__summary__` line |
| `diagnostics.csv` | one row per cached NUTS source fit: R-hat, ESS bulk/tail, divergences, tree-depth hits, BFMI, `fit_info` sha256 vs the frozen MANIFEST, method, draws, under-mixing note |
| `requirements.csv` | every retention item at `PROTOCOL.md:280-284` and each of the six categories at `:286-292`, quoted, with `met`/`partial`/`absent` and the reason |
| `manifest.json` | lowercase, gate-shaped provenance: `commit_sha`, `seeds`, `environment`, `reproduction_command` |
| `MANIFEST.json` | full provenance: schema, task, base/code-head SHA, run id, command, environment, seeds (rule + all 96 cells), input digests, source-cache digests, frozen-bundle digests, counts, labels, gaps, reproduction summary, failures census, fixed point, non-claims |
| `SHA256SUMS` | `sha256sum` of every bundle file except itself |
| `build_index.py` / `prepare_run.py` | the builder and the frozen-input preparer; both are hashed in `MANIFEST.files` and `SHA256SUMS`, so an edit reds `--check` until the bundle is resealed |

**Fixed point.** `MANIFEST.json` + `SHA256SUMS` are the only self-excluded files
(a file cannot hash itself). Every other file in this directory, including the
builder code `build_index.py` and the preparer `prepare_run.py`, is listed in
both; an edit to either script reds `--check` until the bundle is resealed.
`build_index.py --check` re-verifies the hashes, the row counts, the gate shape
and — when the results tree is present — re-hashes every referenced artifact
against its `index.csv` entry. A coordinated rewrite of `MANIFEST.json` and
`SHA256SUMS` is detectable only by re-running `--write`/`--check`.

## What the run executed

- Base `5e8a8717fff653679c0d80ff884e6dcef6862313` (PR-036 merge); branch
  `work/T-021-p015b-section11-retention`.
- Exactly the frozen cells: the 24 origins of
  `protocol/CONFIRMATION_ORIGINS.csv` × the 4 frozen `CONFIRMATION_CONFIGS`
  (`seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only`) = 96
  cells, no `--max-stocks`, no `--horizon-days`, one stage
  (`stocks:confirmation`), the frozen 365-day horizon.
- Command (also in `manifest.json:reproduction_command` and
  `MANIFEST.json:command`): the `run_pipeline.py --study stocks --profile full
  --allow-confirmation --stages confirmation --run-id t021-section11` wrapper
  under the frozen T-012 thread environment (`OMP/OPENBLAS/MKL/NUMEXPR=1`,
  JAX CPU). The exact string is recorded there; do not retype it from prose.
- The 24 cached NUTS **source** fits were reused byte-identically
  (24 `.pkl` + 24 `.json` + 24 `.fit_info.json`, all sha256 equal to the
  preflight copy; no new cache file, no NUTS fit). This is a reproduction of
  the frozen stage under the same seeds, not a new source sample.
- 94 cells were written by the E-0012 process at the run head
  `0060320466…`; 2 cells (`seasonal_reg_on`/`no_transfer` at `2023-01-01`)
  were already complete from the resume smoke at `5fe16387aa…` and were
  replayed from their atomic per-cell checkpoint without a refit. The two
  manifests therefore record `5fe16387aa…`; `MANIFEST.json`
  `provenance.cell_commits` records the 94/2 split; the only code difference
  between the two commits is a comparison fix in `build_index.py`, not the
  fitted or emitted path. Both cells reproduce their frozen digests (AC 4)
  like the other 94.
- Run elapsed 9111.8 s (≈152 min) for 96 cells, exit code 0
  (`fixed_case_studies/results/pipeline/t021-section11/manifest.json` under the
  gitignored results tree, archived in `.pi/artifacts/tasks/T-021/`).

## What the run wrote (and what it is not)

- **96/96 cells reproduced.** Every run `units_<tag>.csv` sha256 equals the
  frozen `confirmation/cells.csv` `units_sha256`; `n_units`, `n_excluded` and
  `n_failures` equal the frozen row in every cell; the largest absolute
  difference in the cell median is `4.98e-07`, the six-decimal rounding of the
  frozen CSV. Given the digest equality this delta is bounded by `5e-7`
  arithmetically, so it is a rounding **consistency** check, not independent
  evidence. The veto certifies the **scored panel**; no frozen digest exists
  for the §11 payloads, whose integrity is the writer's recorded digest plus
  the re-hash in `--check`. See `reproduction.csv` and
  `MANIFEST.json:reproduction`.
- **Every target predictive draw is the MAP residual-calibrated heuristic.**
  The frozen targets are MAP fits (`stocks/runner.py`, `method='mapx'`), so all
  96 `predictive_draws_<tag>.npz` files are labelled `map_residual_heuristic`
  with `distribution=student_t_residual_calibrated` (residual-**scaled**: the
  scale is estimated from residuals, not a probabilistic calibration claim),
  `includes_observation_noise=false` and `usable_for_interval_scores=false`.
  None is a posterior predictive. They are retained because the label makes
  them safe to store; they must not be scored as intervals (no CRPS, PIT,
  coverage, sharpness).
- **Transferred prior.** The 48 `seasonal_reg_on`/`transfer_only` cells carry
  `transferred_prior_<tag>.json`: the source-variable → prior-name mapping,
  per-variable and joint mean/sd/covariance/correlation, the flattened
  source-draws sha256, `source_covariance_capable=true`, `mean_field=false`,
  `source_inference_class=mcmc`. The 48 `no_transfer`/`target_only` cells have
  no transferred prior by frozen design (`tune_method=None`) and record a
  `transferred_prior` **structural gap** — not an error. No other gap exists
  (48 gaps of exactly that one kind; `MANIFEST.json:gaps`).
- **Source posterior.** 96 `source_posterior_<tag>.nc` files, each a DataTree
  NetCDF with `posterior` + `sample_stats` groups, self-describing attrs, 1000
  draws (2 chains × 500), `source_inference_class=mcmc`. The 96 files are the
  24 distinct source posteriors written once per config of an origin: the same
  cached draws, but distinct tags/attrs and therefore distinct file sha256.
- **Per-horizon errors.** 96 `per_horizon_errors_<tag>.csv`, aligned with the
  cell's forecast frame (`series`, `group_code`, `ds`, `h`, `draw_index`,
  `days_ahead`, `y`, `yhat`, `error`, `abs_error`, `squared_error`).
- Seed rule: target `seed_for(oi, ci) = 42 + 100*oi + ci` over the frozen
  origin/config order; source `source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1)`.
  All 96 cells and 24 sources are listed in `MANIFEST.json:seeds`.

## PROTOCOL §11 requirements — verdicts

`requirements.csv` carries the verbatim quote per row. Summary:
**9 met, 3 partial, 5 absent** (17 rows).

- **Met:** configurations; splits and origins; seeds; environment; aligned
  observations and forecasts; source draws; MAP/ADVI/NUTS diagnostics;
  per-horizon errors; warnings and failures.
- **Partial:** transferred prior parameters and covariance (only the 48
  transfer cells; the other 48 are a structural no-transfer gap); category 1
  (selected transfer model) and category 2 (selected non-transfer model) — the
  source draws, prior moments, labelled draws and errors exist, but the
  posterior-predictive part does not (MAP targets).
- **Absent:** posterior-predictive draws for finalists (the npz files are the
  labelled MAP heuristic, not a posterior predictive); category 3 (the main
  probabilistic baseline — the frozen baselines are point forecasts); category
  4 (representative successful-transfer cases) and category 5 (representative
  negative-transfer cases) — no case is selected on the confirmation outcome,
  which would be selection on the test horizon; the full panel is retained
  instead; category 6 (a representative covariance-capable source comparison)
  — needs the frozen parametric arm (P0-17), which this task may not add.

## Source-fit diagnostics (not sampling the posterior)

`diagnostics.csv` re-states the 24 frozen NUTS source fits: `max_r_hat`
1.07–1.46 (median 1.15), `min_ess_bulk` 4.35–37.7, `min_ess_tail` 9.3–58.8,
0 divergences, 974–992 max-tree-depth hits out of 1000 draws, `min_bfmi`
0.87–1.11. Every row's `fit_info` sha256 equals the frozen confirmation
MANIFEST entry. **The diagnostics fail conventional thresholds**: the worst
origin has ESS-bulk 4.35, and across the 24 fits 41–44 of the 46 parameters are
below ESS 400 (974–992 of 1000 draws hit max tree depth). The chains are not
sampling the posterior. The frozen design passes this posterior moment summary
into the target prior, so `transferred_prior_*.json` documents **the prior the
target fit was given**, not a stable estimate of the source posterior; the
scored numbers measure accuracy with those priors, not transfer strength or
its uncertainty. No re-fit was performed here (that is not this task's
authority), and no covariance-preservation claim may rest on these files.

## What remains absent — P0-15 is PARTIAL, never closed

This run adds only the retention kinds the frozen MAP + cached-NUTS-source
design can support. Still absent:

- **P1-4** — real posterior-predictive draws for the six §11 categories (NUTS
  target refits). The `predictive_draws_*.npz` files here are labelled MAP
  heuristics and do not substitute.
- **P0-17 / category 6** — a joint-vs-marginal covariance comparison (needs
  the frozen parametric arm; a protocol/config change).
- **P1-10** — repeated-seed stocks finalist matrix (seed variability).
- **B-15c** — the smart-home §11 retention set.

No calibration, coverage, CRPS, PIT, sharpness, covariance-preservation or
seed-variability claim is made by this bundle or supported by its artifacts.

## Reproduce / verify

```bash
# verify the committed bundle (and re-hash every referenced artifact when the
# gitignored results tree is present)
uv run python fixed_case_studies/section11/build_index.py --check

# rebuild the bundle from the run's results tree (refuses unless 96/96 cells
# reproduce their frozen units digest)
uv run python fixed_case_studies/section11/build_index.py --write \
    --run-id t021-section11 \
    --preflight .pi/artifacts/tasks/T-021/preflight.json

sha256sum -c fixed_case_studies/section11/SHA256SUMS
sha256sum -c fixed_case_studies/confirmation/SHA256SUMS   # frozen bundle, 11/11
```

`prepare_run.py` is the preparer that copied the frozen inputs (data tree
`177107bef6…`, 614 files / 565,242,193 B; the 24 source-cache stems; the
development summary) into the task worktree and wrote `preflight.json`
(13/13 checks). The frozen confirmation bundle and the T-012 worktree were
read-only for this task; the data-tree digest and file count are identical
before and after the run. `--write` refuses without `--preflight`, refuses a
stage whose exit code is nonzero or whose progress is not 96/96, and
`MANIFEST.json` records the preflight's sha256. The preflight itself lives
under the gitignored `.pi/artifacts/` tree, so its recorded digest can be
re-checked only on the machine that produced it; it is an archived working
file, not a committed one.

## Note on the data path

The frozen loader still *attempts* `yfinance` for tickers absent from the
cached data (pre-existing frozen-run behaviour); every attempt fails, nothing
is written, the data-tree digest and file count are unchanged, and
`01_fetch_data.py` is never run. This run adds no data. The results tree is
machine-local: the §11 files are not committed and cannot be re-hashed from a
clone.

## Failures and warnings

A failed target cell raises and aborts the stage before its manifest is
written, so the run's failure census is structural: 96 manifests present, the
pipeline stage exit code 0 and `completed=96/96` in `progress.json`.
`MANIFEST.json:failures` records that census (source, exit code, completion,
cells with warnings) instead of asserting a zero; `counts.failed_cells` and
`counts.cells_with_warnings` are read from it. This run had no failed cell and
no emission warning.
