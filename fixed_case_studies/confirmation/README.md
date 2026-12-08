# Stocks confirmation — evidence bundle

Task **T-012** (backlog B-04b), branch `work/T-012-b04-confirmation`, base
`efdf5e10fbbe1e74f17084d0db791556c652f983`, run commit
`a08c513604a58c5d59ed8465bc7338d0c3593bf0`.

This is the single confirmation run the project is allowed to score. Everything
else in `fixed_case_studies/stocks/results/` is development evidence, reused
here only to reproduce the frozen selection and the development medians.

## Authorization

- Human gate **G-009** approved at `2026-12-07T23:25:13.103Z`
  (`.pi/state/GATES.jsonl` seq 20).
- Decision **D-012** (`.pi/state/DECISIONS.jsonl`):
  - **D-1 = 1a** — `SELECTED_CONFIG` stays `seasonal_reg_on`: the seasonal
    amplitude cap stays on, `fs_loss_factor = 1.0`. `main` (`fs_loss_factor 0`)
    is the ablation the cap was enabled from, never re-selected here.
  - **D-2 = 2c** — the confirmation scores the four configurations of the two
    pre-registered `config.FINALIST_PAIRS`:
    `seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only`. Only
    `seasonal_reg_on` is the primary/selected model; the other three are
    pre-registered comparisons and are **never** a selection input.
  - **D-3 = 3a** — the 24 frozen 2023-2024 universes were fetched before the
    confirmation stage, in the same work unit.

No configuration, metric, split, exclusion, origin or seed was changed for this
run, and no result here was used to pick a configuration. The four-config set
and the seed rule were fixed before the first cell was fit (see
`MANIFEST.json:run.seed_rule` and the pre-run seed table it hashes).

## What was run

Fetch (D-3), one origin at a time, cache-idempotent, no development refresh:

```
uv run python fixed_case_studies/run_pipeline.py --study stocks --allow-confirmation --stages fetch --run-id t012-fetch
uv run python fixed_case_studies/stocks/01_fetch_data.py --origins <24 frozen origins> --ticker-chunk-size 1 --ticker-sleep-seconds 12 --ticker-attempts 4
```

The first pass fetched 30 of the 157 new tickers before the provider
rate-limited it; the second (chunked) pass completed the remaining tickers. The
run below reuses the cache and downloads nothing.

Confirmation, baselines, report and dashboard (the E-0010 command):

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
PYTHONUNBUFFERED=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
uv run python fixed_case_studies/run_pipeline.py --study stocks --profile full \
  --allow-confirmation \
  --stages confirmation baselines_confirmation report_confirmation leaderboard_confirmation \
  --run-id t012-confirmation
```

No `--max-stocks`, no `--horizon-days`, no origin or config subset. The pipeline
manifest (`MANIFEST.json:pipeline`) records one stage record per entry above with
`status: finished`, `exit_code: 0` and `elapsed_seconds`.

## What is in this bundle

| file | content |
|---|---|
| `RESULTS.md` | the human table: per-config medians, both paired comparisons, baselines, exclusions, limitations |
| `MANIFEST.json` | provenance: commits, versions, `uv.lock`, command, data hash, the 24 universe hashes, per-stage timings, the 96 per-cell rows, the census of the gitignored raw artifacts |
| `SHA256SUMS` | SHA-256 of every bundle file except itself |
| `cells.csv` | 96 rows: config, origin, seed, n_units, n_excluded, n_failures, manifest/units/universe SHA-256, elapsed, fit seconds, cell median |
| `aggregate_by_config.csv` | report aggregate for **both** stages (development and confirmation, never pooled) |
| `summary_by_config.csv` | the confirmation `03_run_confirmation.py` summary (4 rows) |
| `paired_confirmation.csv` / `.json` | pair 0: `seasonal_reg_on` vs `no_transfer` (historical names/schema) |
| `paired_confirmation__transfer_only__target_only.csv` / `.json` | pair 1 (same schema) |
| `failures_by_cell.csv` | failed fits per stage/origin/config — header only here, i.e. zero |

The development evidence this bundle cites (`1.2511`, `1.2005`, `1.2548`) lives
in `aggregate_by_config.csv:development` and, per unit, in the staged T-009
`results/development/units_*.csv` (hashed in `MANIFEST.json:staged_evidence`).

## Reproduction loop

1. From the run commit, `uv sync --extra test --extra datasets --extra
   reproducibility` (the environment in `MANIFEST.json:environment`).
2. Re-verify the frozen origins: `sha256sum fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv`
   must equal the sidecar and `MANIFEST.json:origins.sha256`.
3. Re-verify each cell: `cells.csv` carries the SHA-256 of every
   `manifest_<config>__<origin>__seed<seed>.json` and `units_*.csv`; the pipeline
   caches a cell when both exist, so a rerun of the command above reuses all 96
   cells (`cached: true`, no refit) and reproduces `summary_by_config.csv`,
   `paired_confirmation*` and `aggregate_by_config.csv` bit for bit.
4. Regenerate the dashboard with `uv run python fixed_case_studies/leaderboard.py`
   and compare its SHA-256 with `MANIFEST.json:progress_md_sha256`. The
   `- generated:` line and (by convention) the `- commit:` line change; every
   table row is reproduced.
5. Verify the bundle: `cd fixed_case_studies/confirmation && sha256sum -c
   SHA256SUMS`.

The raw artifacts behind the numbers (6.0 GB of `forecasts_*.csv`, 13 MB of
source posterior pickles, 1.3 GB of baseline forecasts) are **gitignored and not
committed**: `fixed_case_studies/**/results/` and `**/data/` are excluded by
`.gitignore` (the B-11 gap). `MANIFEST.json:raw_artifacts` records their paths,
file counts, byte sizes and a SHA-256 over their sorted `path sha256` lines, so a
clone can name what is missing and verify it if a copy exists, but cannot
recompute a forecast from this bundle alone. The committed `units_*.csv`
(7.6 MB) and manifests (384 KB) are sufficient to recompute every number in
`RESULTS.md`.

`MANIFEST.json` cannot contain its own SHA-256. `content_commit_sha` names the
commit that holds every other bundle file; the commit that adds
`MANIFEST.json`/`SHA256SUMS` is the fixed point — regenerating at that tip moves
only the self-referential manifest line (the same caveat T-011 disclosed).

## Two defects found while producing this bundle

1. **Report self-ingestion.** `05_report.py:collect_units` globbed
   `units_*.csv` under the results root, which includes its own
   `report/units_all.csv`. A second report run therefore averaged every unit
   with itself (last-bit drift in the paired CSVs) and would double-count when a
   stage has one seed. Fixed in the same commit as the bundle, with a
   regression test; all twelve existing report outputs are byte-identical
   before and after the fix.
2. **Dashboard run order.** `leaderboard.py` selected "the last pipeline run" by
   run-directory name, so `t012-fetch` (00:44) was reported as later than
   `t012-confirmation` (03:11) and the confirmation stage table disappeared.
   The same defect mislabels the archived T-009 dashboard (it names
   `t009-supersede-stocks` although `t009-supersede-smart-home` finished four
   hours later). Fixed with a regression test; `PROGRESS.md` is regenerated from
   the fixed script.

Neither fix touches the metric, the split, the exclusions, the origins, the seeds
or `config.py`.

## Known limitations (see `RESULTS.md`)

- Single seed per (origin, config): the frozen design draws one MAP fit per cell;
  the reported differences are not seed-averaged. Repeated seeds are a
  smart-home facility only.
- The 2023-2024 universes are 8-11 years after the 2013-2014 development
  universes; the regime is not the development regime.
- 37 distinct 2023-2024 constituent tickers have no price history at the
  provider (delisted, renamed or 2023-2024 spin-offs); they are recorded per
  origin in `MANIFEST.json:availability` and excluded by the frozen presence
  rule, never scored.
- The NUTS source fits (24, one per origin) mix poorly on several parameters
  (worst fit: max R-hat 1.459, min ESS_bulk 4.35; `MANIFEST.json:source_fits`);
  the transfer prior is the posterior moment summary, which is the frozen
  mechanism, but its uncertainty is not representative.
