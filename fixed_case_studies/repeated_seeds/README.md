# Repeated-seed robustness — frozen finalists (T-030 / PLAN P1-10)

**Descriptive seed-variability panel; not a new confirmation scoring run.**
Stocks: 288 new target MAP cells = 4 frozen finalists (`seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only`) x 24
frozen confirmation origins x the 3 frozen `FINALIST_SEEDS` (42, 20240816, 7),
reusing the 24 cached `^GSPC` NUTS sources read-only (no source fit). Smart
home: the 18 existing finalist cells (2 configs x 3 splits x 3 seeds) from
the T-022 read-only results tree (no refit). No configuration is selected,
ranked or re-scored; the frozen confirmation numbers are unchanged.

MANIFEST.json sha256: `f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3`. Every number below is recomputable from
the CSV tables in this directory and names its source file; the manifest
records their digests. `MANIFEST.json` hashes the tables and not this README
(this README cites the MANIFEST sha); `SHA256SUMS` covers every file including
this README and `MANIFEST.json`; `--check` verifies the fixed point.

## Reproduce

From the repository root (the results tree under
`fixed_case_studies/stocks/results/repeated_seeds/` and the read-only T-022
smart-home tree are needed to fit or recompute tables; a clone verifies the
committed tables, hashes and counts):

```bash
uv run python fixed_case_studies/stocks/09_repeated_seeds.py --preflight
uv run python fixed_case_studies/stocks/09_repeated_seeds.py --plan
uv run python fixed_case_studies/stocks/09_repeated_seeds.py --run --resume
uv run python fixed_case_studies/stocks/09_repeated_seeds.py --collect
uv run python fixed_case_studies/stocks/09_repeated_seeds.py --check
```

## What was run

- Stocks: 288 planned cells, 288 complete, 0 failed; 137052 scored units, 0 excluded by the frozen epsilon rule (`common.REL_MAE_EPSILON`), 0 raw failure row(s).
- Frozen 365-day horizon, 91-day target window, 1460-day context window,
  trading days only, `min_train_obs=50`; context `^GSPC`; no target/horizon
  override. Stage label `seed_robustness`; `save_uncertainty=False` (no
  PROTOCOL section 11 uncertainty set).
- Target seed = `FINALIST_SEEDS` verbatim, NOT the confirmation `seed_for` rule;
  the two rules coincide only at `(seasonal_reg_on, 2023-01-01)` where
  `FINALIST_SEEDS[0] = seed_for(0,0) = 42`. The panels are separate descriptive
  panels, separated by stage label/out_dir/manifest checks and never pooled.
- Smart home: 18 existing T-022 finalist cells (`main`/`no_transfer` x
  `primary`/`origin_apr`/`origin_jul` x `FINALIST_SEEDS`), units digests
  verified against `section11_smart_home/reproduction.csv` (33/33); no refit,
  no write into the T-022 tree, and `05_report.py` is not edited.
- Source cache: one stage `source_cache/` with exactly the 24 read-only `^GSPC`
  triples; 24/24 `fit_info` digests equal `confirmation/MANIFEST.json`; pre/post
  snapshots identical and no new source file appeared (no source fit).
- Design sha256: `10f0996772771fbc880e85c86c3ddf8512af53431ab65987275403fc62638c3b` (`DESIGN.md`); code head: `77cc3583769f5c370eb5162aba9185e263c80671`.

## Primary stocks endpoints

Source: `summary_by_config.csv` (12 rows = 4 configs x 3 seeds; per-(config,
seed) aggregates pool all scored units over the 24 origins) and `cells.csv`.

| config | seed | complete | failed | units | excluded | median Rel-MAE | mean | q1 | q3 | prop<1 | config median range | unit-range median | unit-range max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `seasonal_reg_on` | 42 | 24 | 0 | 11421 | 0 | 1.553483 | 2.080591 | 1.150734 | 2.221664 | 0.161632 | 0.000000 | 0.000000 | 0.000000 |
| `seasonal_reg_on` | 20240816 | 24 | 0 | 11421 | 0 | 1.553483 | 2.080591 | 1.150734 | 2.221664 | 0.161632 | 0.000000 | 0.000000 | 0.000000 |
| `seasonal_reg_on` | 7 | 24 | 0 | 11421 | 0 | 1.553483 | 2.080591 | 1.150734 | 2.221664 | 0.161632 | 0.000000 | 0.000000 | 0.000000 |
| `no_transfer` | 42 | 24 | 0 | 11421 | 0 | 2.872770 | 4.057318 | 1.978428 | 4.556664 | 0.040627 | 0.000000 | 0.000000 | 0.000000 |
| `no_transfer` | 20240816 | 24 | 0 | 11421 | 0 | 2.872770 | 4.057318 | 1.978428 | 4.556664 | 0.040627 | 0.000000 | 0.000000 | 0.000000 |
| `no_transfer` | 7 | 24 | 0 | 11421 | 0 | 2.872770 | 4.057318 | 1.978428 | 4.556664 | 0.040627 | 0.000000 | 0.000000 | 0.000000 |
| `transfer_only` | 42 | 24 | 0 | 11421 | 0 | 2.207114 | 2.778157 | 1.373763 | 3.520966 | 0.124858 | 0.000000 | 0.000000 | 0.000000 |
| `transfer_only` | 20240816 | 24 | 0 | 11421 | 0 | 2.207114 | 2.778157 | 1.373763 | 3.520966 | 0.124858 | 0.000000 | 0.000000 | 0.000000 |
| `transfer_only` | 7 | 24 | 0 | 11421 | 0 | 2.207114 | 2.778157 | 1.373763 | 3.520966 | 0.124858 | 0.000000 | 0.000000 | 0.000000 |
| `target_only` | 42 | 24 | 0 | 11421 | 0 | 1.334001 | 1.676144 | 1.032700 | 1.882412 | 0.220646 | 0.000000 | 0.000000 | 0.000000 |
| `target_only` | 20240816 | 24 | 0 | 11421 | 0 | 1.334001 | 1.676144 | 1.032700 | 1.882412 | 0.220646 | 0.000000 | 0.000000 | 0.000000 |
| `target_only` | 7 | 24 | 0 | 11421 | 0 | 1.334001 | 1.676144 | 1.032700 | 1.882412 | 0.220646 | 0.000000 | 0.000000 | 0.000000 |

Across-seed per-unit range (`unit_range = max_seed rel_mae - min_seed rel_mae`)
is computed over units present and non-excluded in all three seeds on origins
where all three seed cells are complete (units excluded/missing are counted,
never silently dropped). Per-origin rows (96 = 4 configs x 24 origins) are in
`per_origin_summary.csv`; across-seed cell-median ranges and per-seed medians
are there and in `summary_by_config.csv`. The observed across-seed ranges in
this run are 0.0 because single-start MAP uses a deterministic,
seed-independent effective initial point: `get_initval` keys the analytic
initvals by PyMC RV objects and `pmx.find_MAP(freeze_model=True)` drops those
keys when it clones the model, so the effective start is
`model.initial_point()` and `random_seed` enters only the recorded
`fit_info`/tags (`src/vangja/time_series.py:113-140`;
`fixed_case_studies/map_multistart/MULTISTART.md:26-29`). The zero ranges are
therefore a determinism/plumbing result by construction (as for smart home),
not evidence on seed-dependent initialization, optimizer-path variability,
seed stability or seed distribution, and not model uncertainty. The
pre-registered `DESIGN.md` phrase 'seed-dependent default initial point' is
recorded as an erratum/limitation and the frozen design is not edited. The
frozen MAP optimizer behaviour (27/96 frozen confirmation cells not
optimizer-converged; `no_transfer` hits the evaluation cap) is inherited and no
convergence/optimality claim is made.

Smart-home seed variability source: `smart_home_seed_variability.csv` (125 rows = 18 cells + 72 series-seed + 24 series-range + 6 config-split + 2 config + 3 split).

| config | split | seed | units | excluded | median Rel-MAE | units sha256 |
|---|---|---:|---:|---:|---:|---|
| `main` | primary | 42 | 4 | 0 | 0.892182 | `51b7d6e208b99122...` |
| `main` | primary | 20240816 | 4 | 0 | 0.892182 | `fa3b9f67b0c66684...` |
| `main` | primary | 7 | 4 | 0 | 0.892182 | `bc947651df919e72...` |
| `main` | origin_apr | 42 | 4 | 0 | 0.892182 | `7dec48e00c356e46...` |
| `main` | origin_apr | 20240816 | 4 | 0 | 0.892182 | `ff2a054d3babcee7...` |
| `main` | origin_apr | 7 | 4 | 0 | 0.892182 | `7ca79d6bec858c15...` |
| `main` | origin_jul | 42 | 4 | 0 | 0.826495 | `796df7871d533a83...` |
| `main` | origin_jul | 20240816 | 4 | 0 | 0.826495 | `80aba49e3506fd5b...` |
| `main` | origin_jul | 7 | 4 | 0 | 0.826495 | `9f21883a43cad935...` |
| `no_transfer` | primary | 42 | 4 | 0 | 1.533393 | `e6c7834bf2a112f1...` |
| `no_transfer` | primary | 20240816 | 4 | 0 | 1.533393 | `794e1bef2372fcaa...` |
| `no_transfer` | primary | 7 | 4 | 0 | 1.533393 | `99e0b1df3d1f8920...` |
| `no_transfer` | origin_apr | 42 | 4 | 0 | 1.533393 | `a74c4e57e8c83629...` |
| `no_transfer` | origin_apr | 20240816 | 4 | 0 | 1.533393 | `8b7abaf8175a5bea...` |
| `no_transfer` | origin_apr | 7 | 4 | 0 | 1.533393 | `78c64f685ec8d46b...` |
| `no_transfer` | origin_jul | 42 | 4 | 0 | 1.121605 | `1e4e84e962a8bd40...` |
| `no_transfer` | origin_jul | 20240816 | 4 | 0 | 1.121605 | `b43df4dbfafe6b7e...` |
| `no_transfer` | origin_jul | 7 | 4 | 0 | 1.121605 | `31692e0237b82968...` |

Smart-home observed across-seed series range max = 0.000000 and per-config/split cell-median range max = 0.000000; all 18 finalist cells are reported verbatim above and in the CSV. Zero ranges are the frozen
README section 3.11 prediction (repeated seeds are a reproducibility device),
not a pass gate; any nonzero range would be reported as a contradiction.
CSV type note: blank-padded integer columns (`seed`, `n_units`,
`n_excluded`, `n_seeds`, `cells_n`) serialize as floats (e.g. `42.0`)
because blank rows in the same column force pandas float promotion; the
numeric values are unchanged.

## Availability and failures

- Availability: 24 origins; 37 distinct missing tickers across the 24 origins (22 absent at all origins), 24-32 per origin; `n_requested` 503/504, `n_available_train_and_test` 471-479. Recorded from the cell manifests in `MANIFEST.json:availability`, matched to `confirmation/MANIFEST.json:availability`; missing tickers are never dropped or replaced.
- Failures: 0 raw failure row(s), 0 failed cell(s), 0 superseded retry row(s); `failures.csv` has 0 row(s) (header-only when zero). Failed cells are never repaired or dropped.

## Non-claims and limits

- No configuration is selected, ranked or re-scored; SELECTED_CONFIG remains seasonal_reg_on and the frozen confirmation numbers are unchanged.
- This is not a new confirmation scoring run; the seed_robustness cells are a separate descriptive panel, never pooled with, joined to or substituted for the frozen confirmation seed_for cells (the target seed rule coincides with seed_for(0,0)=42 only at seasonal_reg_on / 2023-01-01).
- No posterior-predictive, calibration, coverage, PIT, CRPS, sharpness, covariance-preservation or PROTOCOL section 11 uncertainty claim is made; MAP target cells are point estimates, save_uncertainty=False and no section 11 uncertainty set is saved.
- No convergence, optimality, prior-uncertainty or posterior-stability claim is made about the inherited cached ^GSPC NUTS sources (under-mixed under the frozen 2x500 settings) or the new target MAP fits. Single-start MAP uses a deterministic, seed-independent effective initial point (the frozen analytic initvals are RV-keyed and dropped when find_MAP clones the model), so the observed zero across-seed range is a determinism/plumbing result by construction, not evidence on seed-dependent initialization, optimizer-path variability, seed stability or seed distribution, and not model uncertainty; the pre-registered DESIGN.md phrase 'seed-dependent default initial point' is recorded as an erratum/limitation and the frozen design is not edited.
- The smart-home table is retrospective/illustrative, reuses the 18 existing T-022 finalist cells read-only without refit, and its zero ranges are a prediction (contradicting the frozen section 3.11 invariance note if nonzero), not a pass gate.
- Only the three deterministic frozen seeds (42, 20240816, 7) are run; no seed-distribution, variance-component, replication-rate, stability or inferential seed claim is made.
- No data fetch, network, GPU or HPC is used; no source is refit; availability gaps are recorded and never dropped or replaced; no paper/CLAIMS.json edit.
- Three deterministic seeds only; no seed-distribution, variance-component or
  inferential claim. The stocks `seed_robustness` panel is not the frozen
  confirmation `seed_for` panel (coinciding only at one cell) and never replaces
  it; no paper/CLAIMS.json edit.
- Availability gaps match the frozen confirmation panel (37 distinct missing
  tickers across 24 origins, 22 absent at all origins); no substitution or
  imputation.

## Fixed point

MANIFEST.json + SHA256SUMS. MANIFEST.json hashes every committed file except README.md (which cites this MANIFEST's sha256), MANIFEST.json itself and SHA256SUMS. SHA256SUMS hashes every file in this directory except itself, including README.md and MANIFEST.json. A file cannot hash itself. --check verifies the flat checksums, DESIGN, config, origins, data input, labels, non-claims, seed policy and seed schedule, counts and, when the results trees are present, recomputes every table from the per-cell units and smart-home units and compares the MANIFEST payload and source-cache digests. --check also regenerates the README text from the committed tables and MANIFEST and rejects any line that disagrees, so tampering README.md alone (even with a re-signed SHA256SUMS) fails naming the README line. It does not independently validate arbitrary free-form metadata such as environment or command strings, and it cannot detect a coordinated rewrite of MANIFEST.json + SHA256SUMS + README.md plus every table; re-running --collect from the results tree and diffing is the check for that.
