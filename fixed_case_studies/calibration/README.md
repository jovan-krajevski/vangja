# Calibration and uncertainty analysis — diagnostic bundle (T-037 / PLAN P2-1)

- **Task:** T-037, PLAN P2-1 (`Vangja-project/REVIEW/PLAN.md:320-327`) and PROTOCOL §12 (`PROTOCOL.md:299-308`).
- **Pre-registered design:** `fixed_case_studies/calibration/DESIGN.md` (sha256 `875c1dfbd3f39b3fa9b2a422e43fece627cabc4d0475e6b171eac06ff83dead8`, sidecar `89ccff147f9cec2510a8cf4c68fcd29d4478780a250309908d63788e6c52dca6`), methodologist-confirmed before any statistic with no protocol amendment.
- **Bundle MANIFEST sha256:** `e0833bc4fe11add5d965ca765814fff05608ff297c31a28f34ffaa198d7b4e0a` (`MANIFEST.json`).
- **Stage:** `fixed_case_studies/stocks/16_calibration.py` (stage label `calibration`, analysis id `calibration_analysis`; tests `tests/test_calibration.py`).
- **Base sha:** `32bdaadc1a474ee92df0a2462778abf8a98a07ff`; branch `work/T-037-p21-calibration`; code head sha `dda611d80161e77a923a33709dd82234677fd6de`.
- **Diagnostic only:** no new fit, sampler (ADVI/MAP/NUTS), source/target refit, alternative approximation, data fetch, network, GPU/HPC, results-tree write, model/src/config/frozen/protocol/paper edit.

## What was analyzed (retained stored artifacts, read-only)

- Main predictive census: **124 cells / 248 files** = 96 stocks section11 (24 origins x 4 configs) + 18 smart-home section11_smart_home (2 configs x 3 splits x 3 seeds) + 10 posterior_predictive cells (4 stocks at 2023-01-01 + 6 smart-home seed 42). All files verified by sha256 against the sealed index/MANIFEST records (`cells.csv`, `accounting.csv`).
- Dedupe: 8 duplicate `origin_apr` cells (identical frozen split, byte-identical files) marked `is_canonical=false`; aggregates use **116 canonical distinct sets**.
- **Artifact-class separation:** the 10 `posterior_predictive`/`vi_meanfield`/`usable_for_interval_scores=true`/`includes_observation_noise=true` cells (8 canonical distinct sets) are the **only** properly scored draws (coverage, sharpness, CRPS, log score, PIT). The 114 `map_residual_heuristic`/`map_point`/`usable_for_interval_scores=false` MAP cells (96+18) are verified/accounted but **never scored** (no CRPS/PIT/coverage/sharpness), per the sealed section11/section11_smart_home non-claims and `protocol_gaps.csv` (`map_heuristic_non_scoring_resolution`, `map_heuristic_interval_calibration`).
- Scored evaluation points (all 10 Class A cells computed; aggregates canonical only): 477512 rows, 477512 scored, 0 excluded, CRPS undefined 0, log-score undefined 0; **0 silent drops**.
- Optional stored tables: `covariance_evaluation/` (48 MAP cells, T-034 `no_empirical_claim`, 0/24 usable sources) and `repeated_seeds/` (288 MAP cells, T-030 zero ranges) used only for the pre-declared source-approximation and seed-sensitivity operationalizations; never interval-scored.

## Pre-registered formulas and guards (see DESIGN.md)

- Coverage: equal-tailed `quantile(x, (1-level)/2)` / `quantile(x, 1-(1-level)/2)` (`method='linear'`), inclusive; **overconfidence delta = nominal - empirical** (positive = overconfident). Levels 0.50/0.80/0.90/0.95 (primary 0.95).
- Sharpness: interval width mean/median/q25/q75. CRPS: exact empirical/quantile formula `(1/M) sum|x_i-y| - (1/M^2) sum (2i-M-1) x_(i)` on sorted draws. Log score: Gaussian KDE with Silverman bandwidth, stability guards `f(y)>=1e-12`, `bw>=1e-9`, non-zero variance.
- PIT: mid-rank `u=(#{x_i<y}+0.5*#{x_i==y})/M`, 10 equal-width buckets, descriptive histogram/deviation only (no p-value/uniformity/validity claim).
- Horizon bins: `1-30`, `31-90`, `91-180`, `181-365`, plus `all`; `horizon_calibration.csv` gives the daily `h` axis at 0.95. `target_calibration.csv` gives per-target rows. Minimum-n guard `MIN_N_POINTS=10`, paired-unit guard `MIN_PAIRED_UNITS=2`; undefined/guarded cells are blank+flagged+counted, never imputed.
- Against the earlier `pending P2-1` wording: the delivered MAP residual-heuristic intervals are **not scored** as probabilistic intervals; that calibration gap is named in `protocol_gaps.csv` (`map_heuristic_interval_calibration`) and would need new posterior-predictive/NUTS target fits.

## PROTOCOL §12 item-by-item reporting

| §12 item | bundle file | how reported / gap |
|---|---|---|
| predictive-interval coverage | `coverage_summary.csv` | Class A proper coverage per study/origin_or_split/config/prior_regime/level/horizon bin incl. overconfidence delta and flags |
| interval width and sharpness | `sharpness_summary.csv` | Class A width mean/median/q25/q75 by the same strata |
| CRPS | `crps_summary.csv` | Class A proper CRPS mean/median/q25/q75/n with undefined guard counts |
| log predictive score where stable | `log_score_summary.csv` | Class A Gaussian KDE log score with density/bandwidth/variance guards (values conditional on f(y)>=1e-12; all rows carry undefined counts) |
| calibration by horizon | `horizon_calibration.csv`, `coverage_summary.csv` | daily h axis at 0.95 plus pre-declared horizon bins incl. all levels |
| calibration by target | `target_calibration.csv` | per-target series coverage/width/CRPS/log-score/PIT at 0.95 with small-n guards |
| transfer-vs-no-transfer uncertainty | `transfer_contrast.csv` | paired frozen FINALIST_PAIRS (stocks) + main/no_transfer (smart home); per-series paired differences; descriptive only; differing seeds/regularisation/sources disclosed; no significance/CI claim |
| overconfidence from transferred priors | `coverage_summary.csv`, `transfer_contrast.csv` | `overconfidence_delta = nominal - empirical` positive=overconfident; paired overconfidence contrast transfer minus comparator |
| negative-transfer uncertainty | `negative_transfer_uncertainty.csv` | pair stratum summaries from committed paired_confirmation*.csv; pooled point-level stratified deltas at stored 2023-01-01 origin (MAP labels vs ADVI draws disclosed); other 23 origins gap |
| seed sensitivity | `seed_source_sensitivity.csv` | T-030 committed repeated-seed summaries; observed zero ranges are MAP determinism/plumbing, not seed-distribution/uncertainty; no interval seed replicates gap |
| source-approximation sensitivity | `seed_source_sensitivity.csv`, `protocol_gaps.csv` | interval-level joint-vs-marginal gap (no marginal posterior-predictive draws); related T-034 MAP point-accuracy evidence only, `no_empirical_claim`; no covariance claim |

Every unavailable/unscored §12 component is a row in `protocol_gaps.csv` (13 pinned `gap_id`s) and `failures.csv` is header-only (0 rows). Table row counts: `cells.csv` 124, `coverage_summary.csv` 152, `sharpness_summary.csv` 152, `crps_summary.csv` 38, `log_score_summary.csv` 38, `pit_summary.csv` 8, `horizon_calibration.csv` 1858, `target_calibration.csv` 1904, `transfer_contrast.csv` 16, `negative_transfer_uncertainty.csv` 14, `seed_source_sensitivity.csv` 127, `accounting.csv` 140, `protocol_gaps.csv` 13.

## Limits and non-claims

- Mean-field diagonal ADVI is an approximation, not a NUTS posterior; `fit()` retains no ELBO/convergence trace; no convergence or calibrated-interval validity claim.
- The scored panel is the partial 10-cell ADVI panel (8 canonical sets); 23/24 stocks origins and 2/3 smart-home seeds remain MAP-only; 0/24 stock NUTS sources usable; category 3 and category 6 absent.
- MAP residual-heuristic draws are not posterior predictives and are not scored as probabilistic intervals or as any heuristic-only calibration.
- `primary==origin_apr` is the identical smart-home split; duplicates are deduped and not independent replicates. Seed variability zero is MAP determinism/plumbing.
- Points within a cell share one fitted model, overlapping horizons/dates and dependent series; every contrast is descriptive only — no independence assumption, CI, significance or multiplicity claim.
- No covariance/joint-vs-marginal claim (T-034 `no_empirical_claim`), no accuracy/selection/ranking/re-scoring/causal/new-confirmation/seed-distribution/paper/CLAIMS.json claim. Smart-home results are retrospective/illustrative.
- Stored scaled units: stocks are on the rescaled S&P training-range scale, smart home in kW; log-score/CRPS/width magnitudes are not comparable across studies.

## Reproduce / verify

```bash
uv run python fixed_case_studies/stocks/16_calibration.py --preflight
uv run python fixed_case_studies/stocks/16_calibration.py --plan
uv run python fixed_case_studies/stocks/16_calibration.py --build
uv run python fixed_case_studies/stocks/16_calibration.py --check
```

`--check` verifies the DESIGN sha/sidecar, frozen input hashes, sealed bundles, accounting/counts, deterministic byte-identical table recomputation when the read-only retained inputs are present, and the MANIFEST/SHA256SUMS fixed point; a clean clone cannot read the gitignored retained draws, so clone verification is limited to committed index hashes, tables and the fixed point. Bundle file digests: `MANIFEST.json:files`; `SHA256SUMS` covers every bundle file except itself (including `README.md` and `MANIFEST.json`).
