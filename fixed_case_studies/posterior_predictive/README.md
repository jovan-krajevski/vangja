# Posterior-predictive finalist runs — PROTOCOL §11 (T-031 / PLAN P1-4)

**Approximate mean-field ADVI posterior predictives for a fixed, pre-registered 10-cell subset; partial §11 coverage, not a new confirmation run.**

MANIFEST.json sha256: `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476`. Numbers in the committed CSV tables below are recomputable from those tables and name their source file; `MANIFEST.json`-recorded per-cell aggregate medians are recomputable from the machine-local results tree when it is present. `MANIFEST.json` hashes the tables and not this README (this README cites the MANIFEST sha); `SHA256SUMS` covers every file including this README and `MANIFEST.json`; `--check` verifies the fixed point.

## Reproduce

From the repository root (the machine-local results tree under `fixed_case_studies/stocks/results/posterior_predictive/` is needed to fit or recompute payloads; a clone verifies the committed tables, hashes and counts):

```bash
uv run python fixed_case_studies/stocks/10_posterior_predictive.py --preflight
uv run python fixed_case_studies/stocks/10_posterior_predictive.py --plan
uv run python fixed_case_studies/stocks/10_posterior_predictive.py --run --resume
uv run python fixed_case_studies/stocks/10_posterior_predictive.py --collect
uv run python fixed_case_studies/stocks/10_posterior_predictive.py --check
```

## What was run

- 10/10 planned cells complete (4 stocks + 6 smart-home), 10 posterior-predictive payload row(s), 0 raw failure row(s), 1912 unit row(s) (1912 scored / 0 excluded).
- Stocks: frozen `CONFIRMATION_CONFIGS` = seasonal_reg_on, no_transfer, transfer_only, target_only at fixed frozen confirmation origin `2023-01-01` with target seeds [42, 43, 44, 45] (frozen `runner.seed_for(0, ci)`), cached `^GSPC` NUTS source seed `120042` reused read-only; frozen 365-day horizon, 91-day target window, 1460-day context window, trading days only, `min_train_obs=50`; no `--max-stocks`/`--horizon-days` override.
- Smart home: frozen finalist pair main, no_transfer x frozen splits primary, origin_apr, origin_jul, target seed `42` and reused temperature source seed `42`; retrospective/illustrative; `primary` and `origin_apr` are the identical frozen split (same 2016-04-01 train cutoff, same 2016-04-01..2016-12-16 test window and 260-day horizon), so their payloads are byte-identical per config (see `index.csv`) and the six smart-home grid cells are four distinct data/config prediction sets, not six independent replicates; `6/18` counts frozen-grid cells with no independence or replication claim.
- Target inference: `method=advi` (mean-field ADVI), n=2000, samples=200, cores=1, n_predictive_draws=200, no chains/tune/target_accept (not applicable to VI). Each cell carries `label=posterior_predictive`, `inference_class=vi_meanfield`, `distribution=posterior_draws_with_observation_noise`, `includes_observation_noise=True`, `usable_for_interval_scores=True` — the last is the writer's observation-noise-inclusion flag, not a calibration claim, and `posterior_predictive` here means a diagonal variational approximation.
- Stage label `posterior_predictive` in every cell manifest (distinct from `confirmation`/`seed_robustness`/`retrospective`); separate results tree; the 24 `^GSPC` source triples and 3 temperature traces were copied read-only and gated before the first fit (no source/temperature refit; no new source file); no intentional data fetch or network (the frozen loader attempts yfinance for the 31 missing tickers as in T-021/T-030; no bytes are written and the read-only data digest is unchanged); no GPU or HPC.
- Design sha256: `4581f3c71bf9067f307789d7396b77510edece2d03d8af6894eb8275f1549632`; code head: `4fc3f4ae8617dd7db7f89afefe1ae1072e2b9eea`; fit-run commits: 71bfc5a63d27c70094a66200a4a4cd74b932d3e1.

## Observed tables and counts

`categories.csv` (six PROTOCOL §11 categories; status counts: satisfied 0, partial 4, absent 2):

| category | status | cells | cases | reason |
|---:|---|---:|---:|---|
| 1 | partial | 5 |  | Posterior-predictive draws (posterior_predictive, vi_meanfield, mean-field ADVI) are emitted for 4/96 frozen stocks finalist cells (one fixed origin x all four configs; 23/24 origins remain MAP-only) and 6/18 smart-home frozen-grid cells (seed 42 only; seeds 20240816 and 7 remain MAP-only; primary and origin_apr are the identical frozen split, so the six grid cells are four distinct data/config prediction sets, not independent replicates). No full-panel claim; no convergence/calibration claim. |
| 2 | partial | 5 |  | Posterior-predictive draws are emitted for 4/96 frozen stocks finalist cells and 6/18 smart-home frozen-grid cells (same coverage as category 1; primary and origin_apr are the identical frozen split, so the six grid cells are four distinct data/config prediction sets, not independent replicates; structural transferred_prior gap for no_transfer/target_only). 23/24 stocks origins and 2/3 smart-home finalist seeds remain MAP-only. |
| 3 | absent | 0 | 0 | The frozen baselines (persistence, drift, seasonal naive, ARIMA, Holt-Winters) are classical point forecasts; no probabilistic baseline exists in the frozen design and adding one would be a protocol amendment, so none was added. |
| 4 | partial | 2 | 5 | illustrative fixed-index outcome-blind cases over the frozen cell's available target series (sorted included target groups excluding context; first 3 stocks tickers A/AAL/AAP and first 2 smart-home appliances Furnace 1 [kW]/Furnace 2 [kW]). Confirmation outcomes were already observed at T-012, so these are NOT outcome-selected successful-transfer cases and carry no success-transfer or transfer-strength claim. |
| 5 | partial | 2 | 5 | illustrative fixed-index outcome-blind cases over the same defined available target series (last 3 stocks tickers ZBRA/ZION/ZTS and last 2 smart-home appliances Fridge [kW]/Wine cellar [kW]). Confirmation outcomes were already observed at T-012, so these are NOT outcome-selected negative-transfer cases and carry no negative-transfer or transfer-strength claim. |
| 6 | absent | 0 | 0 | attempted; no source posterior meets the usability gate, so no covariance evidence exists (covariance_comparison/DESIGN.md sections 6-7: 0/24 usable sources; max R-hat 1.074-1.459, min ESS-bulk 4.35-37.7, 974-992/1000 tree-depth hits; pre-declared no_empirical_claim). P1-3 joint-vs-marginal comparison is out of scope and no covariance-preservation claim is made. |

`categories.csv` keeps the seven frozen DESIGN §5 fields (`category, requirement, quote, status, cells_or_cases, reason, evidence`) and adds two reporting count columns: `n_cells` = pre-registered posterior-predictive cells assigned to the category (5 each for categories 1/2 = 2 stocks config cells + 3 smart-home config cells; 2 each for categories 4/5 = the pinned-case cells `seasonal_reg_on__2023-01-01__seed42` and `main__primary__seed42`; 0 for absent categories 3/6), and `n_cases` = pinned illustrative series cases (5 each for categories 4/5 = 3 stock tickers + 2 smart-home appliances; blank for categories 1-2; 0 for absent categories 3/6). The additive columns change no status, rule or category mapping.

`index.csv` (one row per posterior-predictive payload; 10 rows):

| study | origin/split | config | target seed | source seed | draws | bytes | shape | sha256 (short) |
|---|---|---|---:|---:|---:|---:|---|---|
| stocks | 2023-01-01 | seasonal_reg_on | 42 | 120042 | 200 | 128609642 | `[200,472,365]` | `e3f3458a38cb...` |
| stocks | 2023-01-01 | no_transfer | 43 | 120042 | 200 | 128506980 | `[200,472,365]` | `22257a6ac345...` |
| stocks | 2023-01-01 | transfer_only | 44 | 120042 | 200 | 128493846 | `[200,472,365]` | `d8e2e0f845e4...` |
| stocks | 2023-01-01 | target_only | 45 | 120042 | 200 | 128394214 | `[200,472,365]` | `ebe067856a1b...` |
| smart_home | primary | main | 42 | 42 | 200 | 772706 | `[200,4,260]` | `3ff12ea8b663...` |
| smart_home | origin_apr | main | 42 | 42 | 200 | 772706 | `[200,4,260]` | `3ff12ea8b663...` |
| smart_home | origin_jul | main | 42 | 42 | 200 | 508835 | `[200,4,169]` | `8262fd6be7c2...` |
| smart_home | primary | no_transfer | 42 | 42 | 200 | 774179 | `[200,4,260]` | `4267faa67171...` |
| smart_home | origin_apr | no_transfer | 42 | 42 | 200 | 774179 | `[200,4,260]` | `4267faa67171...` |
| smart_home | origin_jul | no_transfer | 42 | 42 | 200 | 509164 | `[200,4,169]` | `3ec0cbde4303...` |

`diagnostics.csv` (one row per fitted cell; target ADVI has no MCMC diagnostics):

| study | origin/split | config | target seed | inference | posterior chains x draws | predictive draws | source note |
|---|---|---|---:|---|---:|---:|---|
| stocks | 2023-01-01 | seasonal_reg_on | 42 | advi/vi_meanfield | 1 x 200 | 200 | cached ^GSPC NUTS source reused read-only; under-mixed at frozen 2x500 settings (0/24 usable in section11/diagnostics.csv); prior moments are not a stable posterior estimate |
| stocks | 2023-01-01 | no_transfer | 43 | advi/vi_meanfield | 1 x 200 | 200 | cached ^GSPC NUTS source reused read-only; under-mixed at frozen 2x500 settings (0/24 usable in section11/diagnostics.csv); prior moments are not a stable posterior estimate |
| stocks | 2023-01-01 | transfer_only | 44 | advi/vi_meanfield | 1 x 200 | 200 | cached ^GSPC NUTS source reused read-only; under-mixed at frozen 2x500 settings (0/24 usable in section11/diagnostics.csv); prior moments are not a stable posterior estimate |
| stocks | 2023-01-01 | target_only | 45 | advi/vi_meanfield | 1 x 200 | 200 | cached ^GSPC NUTS source reused read-only; under-mixed at frozen 2x500 settings (0/24 usable in section11/diagnostics.csv); prior moments are not a stable posterior estimate |
| smart_home | primary | main | 42 | advi/vi_meanfield | 1 x 200 | 200 | cached Boston-temperature NUTS trace reused read-only (no fit_info sidecar; diagnostics recomputed from the trace if available); smart-home study is retrospective/illustrative |
| smart_home | origin_apr | main | 42 | advi/vi_meanfield | 1 x 200 | 200 | cached Boston-temperature NUTS trace reused read-only (no fit_info sidecar; diagnostics recomputed from the trace if available); smart-home study is retrospective/illustrative |
| smart_home | origin_jul | main | 42 | advi/vi_meanfield | 1 x 200 | 200 | cached Boston-temperature NUTS trace reused read-only (no fit_info sidecar; diagnostics recomputed from the trace if available); smart-home study is retrospective/illustrative |
| smart_home | primary | no_transfer | 42 | advi/vi_meanfield | 1 x 200 | 200 | cached Boston-temperature NUTS trace reused read-only (no fit_info sidecar; diagnostics recomputed from the trace if available); smart-home study is retrospective/illustrative |
| smart_home | origin_apr | no_transfer | 42 | advi/vi_meanfield | 1 x 200 | 200 | cached Boston-temperature NUTS trace reused read-only (no fit_info sidecar; diagnostics recomputed from the trace if available); smart-home study is retrospective/illustrative |
| smart_home | origin_jul | no_transfer | 42 | advi/vi_meanfield | 1 x 200 | 200 | cached Boston-temperature NUTS trace reused read-only (no fit_info sidecar; diagnostics recomputed from the trace if available); smart-home study is retrospective/illustrative |

`MANIFEST.json:payloads.*.aggregate` records the cell point-forecast median Relative MAE of the ADVI posterior mean: stocks `seasonal_reg_on/2023-01-01` 13.548954, `no_transfer/2023-01-01` 11.996351, `transfer_only/2023-01-01` 3.051408, `target_only/2023-01-01` 1.552144; smart-home `main/primary` 16.899991, `main/origin_apr` 16.899991, `main/origin_jul` 10.994598, `no_transfer/primary` 16.510499, `no_transfer/origin_apr` 16.510499, `no_transfer/origin_jul` 10.713984. These are point-forecast errors of the coarse ADVI mean (descriptive contrast only with the frozen confirmation MAP cell medians in `confirmation/cells.csv`; not posterior-predictive scores, calibration evidence or accuracy/ranking evidence), excluded from any cross-cell accuracy or ranking comparison or re-scoring.

Availability: stocks origin `2023-01-01` requested 503 tickers, available 472, missing 31 recorded (never dropped or replaced); smart-home series: Furnace 1 [kW], Furnace 2 [kW], Fridge [kW], Wine cellar [kW]. Failures: 0 raw failure row(s), 0 failed cell(s), 0 superseded; `failures.csv` has 0 row(s) (header-only when zero).

## Non-claims and limits

- No configuration is selected, ranked or re-scored; SELECTED_CONFIG remains seasonal_reg_on and the frozen confirmation MAP numbers are unchanged.
- These cells are a separate posterior_predictive panel, never pooled with, substituted for or compared as the frozen confirmation, seed_robustness or retrospective panels; no new confirmation claim is made.
- Categories 1 and 2 are partial (4/96 frozen stocks finalist cells at one fixed origin; 6/18 smart-home frozen-grid cells at seed 42 only, where primary and origin_apr are the identical frozen split so the six smart-home cells are four distinct data/config prediction sets, not independent replicates; 23/24 stocks origins and 2/3 smart-home finalist seeds remain MAP-only); no full-panel posterior-predictive claim is made.
- Category 3 is absent (frozen baselines are point forecasts only; no probabilistic baseline exists and none was added). Category 6 is absent: attempted; no source posterior meets the usability gate, so no covariance evidence exists (covariance_comparison/DESIGN.md sections 6-7: 0/24 usable; no covariance-preservation claim; P1-3 out of scope).
- Categories 4 and 5 are partial illustrative fixed-index cases (stocks A/AAL/AAP and ZBRA/ZION/ZTS; smart-home Furnace 1/Furnace 2 and Fridge/Wine cellar); confirmation outcomes were already observed at T-012, so these are not outcome-selected successful/negative transfer cases and carry no success-transfer, negative-transfer or transfer-strength claim.
- Target inference is mean-field ADVI (method=advi, n=2000, samples=200, 200 predictive draws, diagonal variational posterior): a coarse fixed-budget approximation, not a NUTS posterior; fit() retains no ELBO history, no MCMC/R-hat/ESS/BFMI diagnostics exist and no convergence or optimality claim is made.
- No calibration, coverage, CRPS, PIT, sharpness, interval-validity or posterior-predictive goodness-of-fit claim is made (P2-1 later); usable_for_interval_scores=true is the writer's observation-noise inclusion flag, not a calibration claim; posterior_predictive here means a diagonal variational approximation.
- No covariance-preservation, covariance-comparison, seed-distribution, seed-variability or uncertainty-validity claim is made; the 24 cached ^GSPC NUTS sources are under-mixed (max R-hat 1.07-1.46, min ESS-bulk 4.35-37.7, 974-992/1000 tree-depth hits, 0/24 usable) and are reused read-only as the prior inputs, not refit; smart-home traces have no fit_info sidecar.
- MANIFEST.json payloads.*.aggregate median Relative MAE values are point-forecast errors of the coarse ADVI posterior mean, not posterior-predictive scores, calibration evidence or accuracy/ranking evidence; any magnitude contrast with the frozen confirmation MAP scores is descriptive only, and no cross-cell accuracy or ranking comparison or re-scoring is made.
- Smart home is retrospective/illustrative (PROTOCOL section 3); primary and origin_apr are the identical frozen split (same 2016-04-01 train cutoff, same 2016-04-01..2016-12-16 test window and 260-day horizon), so their payloads are byte-identical per config and the six smart-home grid cells are four distinct data/config prediction sets, not six independent replicates. No intentional data fetch or network (the frozen loader attempts yfinance for the 31 missing tickers as in T-021/T-030; no bytes are written and the read-only data digest is unchanged), no GPU or HPC, no source refit, no smart-home refit, no paper/CLAIMS.json edit, no edit to frozen runner/common/config/run_pipeline/protocol or any sealed section11 bundle.

## Fixed point

MANIFEST.json + SHA256SUMS. MANIFEST.json hashes every committed file except README.md (which cites this MANIFEST sha256), MANIFEST.json itself and SHA256SUMS. SHA256SUMS hashes every file in this directory except itself. --check verifies the flat checksums, fixed point, DESIGN sidecar, six categories, counts, labels/settings/seeds/tags and, when the results tree is present, re-hashes every referenced payload and recomputes every table from the results tree, naming the row/cell on mismatch.
