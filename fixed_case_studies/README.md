# Fixed case studies — the revised experimental design

This folder contains the corrected, audit-compliant experiment suite for the
Vangja paper. It is the answer to three problems the audit found in the
original study (see `../audit/` and `../REVIEW/` for the audit and its
correction plan):

1. **Technical defects** — wrong regularisation sign/form, inconsistent
   seasonal regularisation scale, wrong changepoint-transfer dispatch,
   inconsistent slope-transfer definition, interpolation leakage, missing
   seeds / `target_accept`, broken NUTS dispatch. These were fixed in
   `src/` (commit 6c8a5a7, which squashes the original a562629 branch) and
   are covered by `tests/test_regularization.py`, `tests/test_stocks.py`,
   `tests/test_time_series.py` and `tests/test_utils.py`.
2. **Foundational design problems** — a ~2,500-configuration grid whose best
   entry was selected *on the test horizon*, MAPE as the selection metric,
   retrospective data presented as evidence, context series scored as
   targets, "Prophet"/"TimeSeers" arms that were actually Vangja
   configurations, and an unvalidated covariance-transfer claim. These
   cannot be fixed in a single code change; they require a different
   experimental approach, which is what this folder implements.
3. **Non-technical / manuscript issues** — honest labels, disclosures
   (S&P 500 overlap, survivorship, calibration), and terminology. These are
   implemented here in the form of labels, provenance records and frozen
   analysis plans; the manuscripts (`../paper/main/paper.tex`, `../paper/jss/paper.tex`) must be rewritten against
   the new results once they exist (see "Manuscript corrections" below).

---

## 1. The core idea in one paragraph

**No grid. No test-horizon selection.** Each case study has exactly **one
frozen configuration**, chosen *a priori* from modelling considerations and
from the retrospective study (disclosed as such), plus a **small, frozen
list of single-perturbation ablations** whose only purpose is to see how each
hyperparameter behaves. Everything runs on identical, provenance-recorded
data; the primary metric is **Relative MAE against persistence**; the
headline aggregate is the **median across target × origin units**; and the
stocks study is scored on **new confirmation origins that were never
evaluated before** (frozen and hash-committed *before* their results are
seen). The old 24 stock origins and the 2016 smart-home period are used only
as **retrospective development data**, and are labelled as such everywhere.

This directly addresses the audit's central criticism (F-1, F-2): the
selection bias of "choose the best of 2,592 configurations on the test set"
disappears because there is nothing to select. The remaining hyperparameter
choices are defended explicitly below, value by value.

---

## 2. What was fixed in `src/` (technical findings)

| Finding | Fix | Where |
|---|---|---|
| F-4 / P0-2 trend regularisation sign+form | negative quadratic `−φ·(w−w_transferred)²` in **all three** pooling modes | `src/vangja/components/linear_trend.py`, `tests/test_regularization.py` |
| F-5 / P0-3 seasonal regularisation scale | one per-grid-point normalization `(1/n_t)·min(0, ‖f_old‖²−‖f_new‖²)`, identical across pooling modes, gated on the shortest series in complete pooling and per series in the hierarchical modes (`period > 2·n_obs`) | `src/vangja/components/fourier_seasonality.py`, `tests/test_regularization.py` |
| F-6 / P0-4 changepoint-transfer dispatch | reads `delta_tune_method` (not `tune_method`) in all pooling modes | `linear_trend.py`, `tests/test_regularization.py` |
| F-7 / P0-5 slope-transfer definition | the transferred slope is the **end-of-history slope** (`slope + Σδ` under `delta_side="left"`; raw slope under `"right"`), implemented and documented | `linear_trend.py`, `tests/test_regularization.py` |
| F-9 / P0-7 interpolation leak | `load_stock_data` now splits **first** and interpolates (only if requested) within each split using only that split's observations; default is trading-day data, no synthetic weekend rows at window edges | `src/vangja/datasets/loaders.py`, `tests/test_stocks.py` |
| F-11 / P0-8 seeds & NUTS dispatch | `fit()` accepts `random_seed` and `target_accept`; seeds are threaded to MAP/VI/MCMC/predictive sampling; `nuts_sampler` no longer collides with an explicit `step`; `fit_info` records optimizer diagnostics and versions | `src/vangja/time_series.py`, `tests/test_time_series.py` |
| P0-10 metric | `relative_mae()` (with denominator threshold) and `persistence_forecast()` added | `src/vangja/utils.py`, `tests/test_utils.py` |
| P0-13 four-arm design support | `fit(..., include_source_in_target=True, source_data=...)` appends the context as a hierarchical group (co-learning arm) | `src/vangja/time_series.py`, `tests/test_time_series.py` |
| P0-16 universe provenance | public `get_sp500_tickers_at_date()` reconstructs membership **at** a historical date | `src/vangja/datasets/stocks.py` |

PyMC is pinned (`pymc[nutpie]~=6.4`, PyTensor 3.3.8, `uv.lock` committed) — F-11's
dependency-pinning item is also closed. The device choice (CPU default) is
recorded in `DEVICE_BENCHMARK.md`.

---

## 3. Protocol summary (what the new runs do differently)

### 3.1 Status of the data (F-2, PROTOCOL.md §1–§3)

- **Stocks, origins 2013-01-01 … 2014-12-01 (24 origins):** retrospective
  development data. They were evaluated in the original study, so no number
  computed on them is presented as confirmation. They are used to check code
  behaviour and for retrospective comparability.
- **Stocks, origins 2023-01-01 … 2024-12-01 (24 origins):** the **new
  confirmation origins**. They were never evaluated before; their results
  have not been inspected. They are frozen in
  `protocol/CONFIRMATION_ORIGINS.csv` (SHA-256
  `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0`),
  which is committed **before** any confirmation results are produced.
  `03_run_confirmation.py` verifies the hash and refuses to score if the
  file was modified. Horizon overlap between monthly origins is handled by
  block-resampling whole origin blocks in the paired comparison (§3.8).
  (Script name corrected by T-012 from `04_run_confirmation.py`.)
- **Smart home (2016):** retrospective. There is no independent confirmation
  data (no second household/period). Every output of the smart-home runs is
  labelled `retrospective`; the paper may only use it as an illustrative
  development study with narrowed generalisation claims (PROTOCOL.md §3.3).

### 3.2 Primary metric (F-13, P0-10, PROTOCOL.md §4)

```
Relative MAE(model) = MAE(model) / MAE(persistence)      per target × origin
```

- Persistence = last training value carried forward (the random walk).
  `< 1` beats persistence; `> 1` is worse.
- **Primary aggregate = median** across target × origin units. Mean, IQR and
  the proportion of units below 1 are also reported, together with the full
  distribution (saved in the unit CSVs).
- **Denominator rule:** the Relative MAE is computed in the *scaled* space
  used for fitting; units whose persistence MAE is `< ε = 1e-3` on the
  scaled target are excluded from the relative-MAE aggregate (count
  recorded) and their absolute MAE is reported separately. Never divide by
  a clipped near-zero denominator.
- **Seed aggregation:** per-unit MAEs are averaged over the seeds actually
  run *before* forming Relative MAE.
- **Failed fits:** recorded in `failures.csv`, reported as failure counts;
  never silently dropped, never imputed.
- **Secondary metrics** (continuity only): MAE, RMSE, safeguarded MAPE
  (denominator floored at 1e-6), and the negative-transfer rate.
- **Context exclusion (F-3, P0-12):** `^GSPC` / `source` / the temperature
  series never appear in any target aggregate; the report scripts assert
  this and abort if violated.

### 3.3 Configuration selection (F-1, P0-11 — the big one)

**There is no selection.** One configuration per case study is frozen in
`stocks/config.py` and `smart_home/config.py` *before* any new results are
produced, with a written justification per hyperparameter (§4). The
development origins are scored with the same frozen configuration; they are
diagnostics, not a selection stage. No configuration is ever chosen — or
re-chosen — based on confirmation results. This is strictly stronger than
"select on development data only" and removes the selection bias the audit
identified, at the cost of making the study an honest demonstration rather
than an optimisation contest.

This is exactly the trade-off the audit asked for: instead of reporting the
best of ~2,500 configurations, we report *one sensible configuration* and
use a handful of ablations to *understand* the contribution of each
hyperparameter.

### 3.4 The frozen ablation list (the "couple of ablations")

Per case study, the frozen configuration plus **7 further runs per origin**
(**8 arms** in total for stocks, `stocks/config.py:MAIN_MATRIX`; smart home
runs 7). T-012 (D-012) corrects the earlier "7 runs" count and the "proposed
model" label: for stocks, `seasonal_reg_on` is the frozen, selected/primary
configuration (`stocks/config.py:253`), and `main` (`fs_loss_factor = 0`) is
the ablation the seasonal cap was enabled from. The confirmation stage scores
the four configs of the two pre-registered `FINALIST_PAIRS`
(`seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only`), as fixed by
decision D-012 option 2c; they are pre-registered comparisons, never a
confirmation-stage selection input.

| Arm | Stocks | Smart home | What it isolates |
|---|---|---|---|
| `main` | transfer (prior_from_idata) + partial pooling, trend reg φ=1, seasonal cap off (`fs_loss_factor = 0`) | transfer + partial pooling + uniform constant | the seasonal-cap ablation (the configuration the cap was enabled from), not the proposed model |
| `transfer_only` | transfer (prior_from_idata) + individual pooling, no hierarchy | — (no smart-home arm) | the pure informed-prior effect without pooling (protocol arm 2; the eighth stocks arm the table previously omitted) |
| `no_transfer` | hierarchical pooling only | hierarchical pooling only | the transfer contribution (honest relabel of the former "TimeSeers" arm — it is a Vangja config, not the TimeSeers package, F-14) |
| `target_only` | individual pooling, no transfer | individual pooling, no transfer | isolated per-series Prophet-*like* Vangja (honest relabel of the former "Prophet" arm, F-14) |
| `context_group` | S&P 500 as an extra hierarchical group, no transfer | temperature as an extra group, no transfer | the hierarchy contribution of the context (F-16: this separates transfer from context-as-group, so the two are no longer confounded) |
| `trend_reg_off` / `regularised` | φ_trend = 0 | φ_seasonal = 1 | the regularisation potentials |
| `seasonal_reg_on` / `uniform_constant_off` | φ_seasonal = 1 | uniform constant off | seasonal cap / sign-flipping factor |
| `tight_fs_shrinkage` / `shrinkage_10` | seasonal shrinkage 10000 | shrinkage 10 | shrinkage strength |

Two further targeted analyses run separately, never on the full matrix:
`combined` (transfer + context-as-group, 24 retrospective development origins
only; fitted in T-033 and reported as the post-hoc descriptive four-arm
ablation of §3.13 — it reproduces the former headline design but the frozen
arms are not a clean factorial, so, per F-16, its contrasts are descriptive
attribution only, never a pure causal claim, never selection, ranking or
re-scoring, and never a confirmation arm), and
`transfer_gold`/`transfer_gold_smp` (the negative-control sensitivity of
§3.6, confirmation origins, high-weight subset only; run by
`stocks/05_run_ablations.py` in T-029 — see §3.6 and §5.1).

### 3.5 Baselines (P0-14)

- **Persistence** is the primary-metric denominator and the first baseline.
- **Drift**, **seasonal-naïve**, **ARIMA** and **Holt-Winters** are computed
  by the classical-baseline scripts (`smart_home/04_run_baselines.py`,
  `stocks/05_run_baselines.py`, shared model code in
  `fixed_case_studies/baselines.py`) on the identical processed data — the
  same frozen splits, trading days only for stocks (no calendar
  interpolation, review F-9), and the same Relative-MAE evaluation
  (``common.baseline_unit_metrics``). The temperature-/S&P-informed
  regressions of the legacy scripts are dropped: their test-period features
  would require context values beyond the training cutoff, i.e. the future
  leak the protocol forbids.
- Baseline failures fall back to persistence; the helper now records every
  fallback reason/count per (baseline, series) in the unit/forecast rows and
  manifest (audit I-003/E-003). The frozen baseline manifests predate this
  accounting, so their fallback counts are unknown and the frozen
  best-baseline comparison is qualified.
- The former "Prophet" and "TimeSeers" arms are **relabelled** as
  Prophet-like / TimeSeers-like *Vangja configurations* (F-14). The official
  Prophet package is **not** claimed as beaten; if such a claim is ever
  wanted, the official package must be run on identical data — it is not
  part of this suite.

### 3.6 Stock universe, S&P overlap, survivorship (F-10, P0-16, P1-9)

- **Universe rule:** S&P 500 membership **at the origin date**,
  reconstructed from the Wikipedia historical changes table
  (`get_sp500_tickers_at_date`, accurate from ~1997). Membership is **not**
  conditioned on survival through the horizon; stocks that delist or lack
  data are recorded as availability outcomes in
  `stocks/data/availability.csv` instead of being silently dropped
  (survivorship bias disclosed, not "corrected").
- Each origin's universe, with membership dates where known, is frozen in
  `stocks/data/universe/universe_<origin>.csv`; every cached price file gets
  a SHA-256 sidecar.
- **S&P 500 mechanically contains the targets** (overlap, not future-data
  leakage — only historical index values at the cutoff are used). This was
  probed by the **negative-control sensitivity** implemented in
  `fixed_case_studies/stocks/05_run_ablations.py` (T-029): transfer from gold
  futures (`GC=F`, weakly related and non-constituent) vs S&P 500 (`^GSPC`)
  transfer on the frozen 12-ticker high-weight mega-cap subset at the 24 frozen
  confirmation origins, 365-day horizon, both arms MAP targets
  (`fs_loss_factor=0.0`, main-style, not `seasonal_reg_on`) with NUTS sources
  (24 cached `^GSPC` sources reused read-only; 24 new `GC=F` sources fitted
  in a separate cache). Committed thin bundle:
  `fixed_case_studies/negative_control/` (`MANIFEST.json` sha256
  `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d`),
  tests in `tests/test_run_ablations.py`. Observed (48/48 cells, 288/288 units
  per arm, 0 exclusions, 0 failures, 288 paired units, 12/12 high-weight
  tickers in every origin universe; all numbers from the committed bundle at
  that `MANIFEST.json` sha256): median Relative MAE `1.394210` (`GC=F`) vs
  `1.355077` (`^GSPC`) (`summary_by_arm.csv`); median paired difference
  `0.082479` (gold minus S&P, descriptive 2000-iteration two-way block
  bootstrap over 12 series and 4 half-year origin blocks, seed 0:
  `[-0.054014, 0.147611]`, `paired_gold_vs_smp.json`); negative-transfer rate
  `0.635417` (`GC=F` arm worse) and `prop_units_transfer_better` `0.364583`
  (`paired_gold_vs_smp.json`); per-stock paired medians range from `+0.016701`
  (`NVDA`) to `+0.451024` (`XOM`) (`per_stock_summary.csv`); per-block paired
  medians 3 positive and 1 negative: `+0.121922` (2023-H1), `-0.123540`
  (2023-H2), `+0.113227` (2024-H1), `+0.063020` (2024-H2)
  (`per_origin_block_summary.csv`). Applying the pre-registered reading: the
  observed contrast meets neither pre-registered branch (the median shift is
  moderate, about 6.1% of the smaller arm median; `negative_transfer_rate`
  `0.635417` is not near 1; `prop_units_transfer_better` `0.364583` is not near
  0.5; one of four blocks is negative; and the descriptive interval spans
  zero). The sensitivity is therefore **descriptive and inconclusive** and
  makes no S&P-overlap claim; the pre-registered thresholds are qualitative and
  were not retro-fitted after results. Monthly origins within a half-year block
  and across adjacent blocks share overlapping 365-day forecast windows, so the
  288 units are strongly dependent and the collapsed-resampling bootstrap
  interval is a descriptive summary only (no coverage or significance
  interpretation). This is a descriptive point-forecast sensitivity only: a
  single weakly-related context, an approximate (not point-in-time) 12-stock
  high-weight list, no selection or ranking, no §11
  uncertainty/calibration/covariance claim, and not a new confirmation claim.
  See the bundle `README.md` for the full tables, reproduce commands, source
  diagnostics and non-claims.
- **Trading days only:** `load_stock_data(..., interpolate=False)`; no
  calendar-day invention, no cross-split interpolation (F-9).

### 3.7 Smart-home specifics (PROTOCOL.md §3)

- Primary split: train = 2016-01-01 … 2016-03-31 (91 days), horizon =
  2016-04-01 … 2016-12-16 (260 days). Two extra rolling origins
  (2016-04-01 and 2016-07-01, declared 91-day windows, shorter horizons) as
  sensitivities. The frozen `origin_jul` artifacts predate the split fix:
  `train_test_for_split` ignored `train_start` and trained on 2016-01-01 …
  2016-06-30 (182 days) instead of 2016-04-01 … 2016-06-30; the code now
  honors both endpoints, but frozen results were not refitted. Frozen
  hyperparameter/context-prior selection also used the 2016-07-01 cutoff,
  whose training block overlaps the primary test horizon; selection now
  restricts cutoffs to windows ending before 2016-04-01 and the frozen
  selected values were not re-selected (audit M-001/M-002/D-002/E-001/E-002).
- **Context cutoff correction:** the original runner loaded Boston
  temperature through the *end of the test period* (a future leak into the
  transferred seasonality). Here the temperature context always ends at the
  end of each origin's training window.
- Four appliance series → per-series effects and descriptive uncertainty
  only; no population-level claims (PROTOCOL.md §9).

### 3.8 Dependence-aware paired comparison (P0-18, PROTOCOL.md §9)

No pooled Diebold–Mariano and no stock-only bootstrap (overlapping horizons,
repeated stocks, shared market dates violate their assumptions). The
transfer vs no-transfer comparison on the confirmation stage is made with
**two-way block resampling**: stocks are resampled with replacement and
whole **half-year origin blocks** are resampled with replacement (keeping
overlapping horizons grouped), recomputing the median paired difference each
iteration; percentile CIs and the negative-transfer rate are reported. If
too few independent blocks exist, the output is descriptive only — no
formal significance claim. The smart-home comparison is purely descriptive
(4 series). The frozen confirmation paired intervals were produced before
the audit fix to `two_way_block_bootstrap`: the old `isin` subset collapsed
duplicate resample multiplicities and understated spread. The helper now
weights duplicate draws with multiplicity; the frozen intervals/bundles were
not recomputed and remain descriptive only (audit I-001).

### 3.9 Covariance transfer (F-8, P0-17, P1-3)

The original study fitted the S&P 500 source with mean-field ADVI, so it
could not demonstrate that posterior *covariance* was preserved. Here:

- All **confirmation** runs fit the source with **NUTS** (nutpie,
  `target_accept=0.9`, seeded), so the transferred `prior_from_idata`
  prior carries genuine covariance. ADVI is allowed for development
  screening only and is never used as covariance evidence.
- The planned `stocks/06_covariance_transfer.py` was never implemented.
  Instead, P0-17 froze the §8 comparison design in
  `covariance_comparison/DESIGN.md` (sha256 in `DESIGN.sha256` and in the
  dry-run plan) and defined two marginal twins of the frozen finalists —
  `seasonal_reg_on_marginal` and `transfer_only_marginal` — in the new
  `fixed_case_studies/covariance_comparison/` module. Each twin copies every
  `StockConfig` field of its joint comparator except name/description/
  `tune_method` (`'parametric'`), and reuses the comparator's target seed
  (`seed_for(oi, ci)`) and the same cached NUTS source per origin. The design
  discloses that the component-level construction differs by pooling mode (the
  individual-pooling joint arm places a Normal layer on the MVN location, so
  its prior is wider than the marginal twin's), so the contrast is the full
  transfer construction, not correlation alone; covariance-attributable
  wording is scoped to `seasonal_reg_on` and `transfer_only` is descriptive. The twins live outside
  `stocks/config.py`, every selection matrix and `CONFIRMATION_CONFIGS`;
  `stocks/config.py`'s sha256 is unchanged and `SELECTED_CONFIG` stays
  `seasonal_reg_on` whatever the comparison shows. `run.py --plan` enumerates
  the 24 origins × 2 twins = 48 marginal cells with deterministic tags and
  writes `plan.json` plus a gate-shaped manifest (DESIGN sha256, code head,
  frozen input and source-cache digests). It fits nothing, reads no
  dataset/market data (only the committed frozen metadata it hashes) and
  cannot select or score. **P0-17 was pipeline plus design only**; the 48
  marginal fits were the P1-3 experiment and **T-034 has now executed them**
  (`E-0020`, fit-run commit `c1267b0`; thin bundle
  `fixed_case_studies/covariance_evaluation/`, `MANIFEST.json` sha256
  `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f`): the 48
  marginal MAP target cells = 24 frozen confirmation origins × 2 marginal
  twins, `tune_method='parametric'`, target seeds `seed_for(oi,0)` /
  `seed_for(oi,2)`, `save_uncertainty=True`, reusing the 24 cached NUTS `^GSPC`
  source triples read-only (no source refit, no network) and writing only the
  separate gitignored `stocks/results/covariance_evaluation/` tree; 48/48
  manifests/units/forecasts/uncertainty payloads present, 0 exclusions, 0
  failures (`cells.csv`, `failures.csv`). All 48 joint comparator unit panels
  match committed `confirmation/cells.csv` digests and all 48 joint priors
  match `section11/index.csv` (24 unique priors, one per origin);
  `joint_verification.csv` records the match. The committed §11 source
  diagnostics fail the design's strict usability gate on all 24 sources (0/24
  usable; max R-hat 1.074–1.459, min ESS-bulk 4.35–37.7, 974–992/1000
  max-tree-depth hits), so `covariance_usable=false`,
  `covariance_meaningful=false`, and the pre-declared selected outcome is
  `no_empirical_claim` with the exact wording "attempted; no source posterior
  meets the usability gate, so no covariance evidence exists" (`classification.csv`
  reports all four PROTOCOL §8 options with numbers; `covariance_per_origin.csv`
  and `covariance_summary.json` summarize the 24 unique joint priors with the
  frozen 24-origin denominator). Because every target is MAP and the
  individual-pooling twin carries a prior-width confound, "main" is not
  reachable from this run; the calibration/uncertainty PROTOCOL §8 save item is
  unmet because targets are MAP (`protocol_gaps.csv`). The 48 fits buy only the
  descriptive point-forecast contrast (file-drawer condition: reported, never
  suppressed): pooled paired median difference rel-MAE (marginal − joint)
  `-0.061600697155400286` over 22,842 paired units (`paired_summary.csv` /
  `paired_summary.json`; per-twin `seasonal_reg_on_marginal`
  `-0.018005090517550393`, `transfer_only_marginal` `-0.44347625515568867`;
  `practical_gain=false`; `sign_disagreement_across_twins=false`; pre-declared
  sign-aware wording "the paired median and the difference of per-arm medians
  disagree in sign for ['seasonal_reg_on_marginal']; no practical-gain
  wording"). The 2000-iteration seed-0 half-year block bootstrap interval is
  descriptive only. No covariance-preservation, calibration, coverage, CRPS,
  PIT, sharpness, interval-validity, accuracy, significance, selection, causal,
  seed-distribution, §11, new confirmation or paper/CLAIMS.json claim is made.
- What a stocks finalist cell **now writes** (code: `common.save_uncertainty_artifacts`,
  wired into `stocks/runner.py::run_cell(save_uncertainty=True)` and on by
  default for `03_run_confirmation.py`): `source_posterior_<tag>.nc` (the
  cached source posterior + `sample_stats` as a self-describing DataTree
  NetCDF file) and `transferred_prior_<tag>.json` (the source-var → prior-name
  mapping plus per-variable and joint mean, sd, covariance and correlation
  matrices) for joint (complete/partial-pooling) transfer cells. The moments
  are derived through the same `TimeSeriesModel.transfer_prior()` path the fit
  uses, and the writer records a sha256 digest of the flattened source draws
  that `fit()` recorded and refuses a source whose digest differs, so the
  saved prior cannot diverge from the fitted one. An individual-pooling
  `prior_from_idata` cell (which under the audit S-002 fix uses independent
  marginal priors, not the joint MVN) fails closed with
  `UncertaintyArtifactError` before any §11 file is written, rather than
  recording the joint covariance as the prior the fit used; a mixed
  joint/marginal fit likewise raises. The prior file also records the source
  inference class and whether the source is covariance-capable (MCMC) or
  mean-field (ADVI), so a later joint-vs-marginal comparison cannot silently
  treat a diagonal variational covariance as evidence.
- A parametric (`tune_method='parametric'`) cell, by contrast, writes a
  **truthful marginal artifact**: `transferred_prior_<tag>.json` with
  `label='parametric_mean_sd'`, `transfer_mode='marginal'`,
  `joint_covariance_used=false`, per-variable mean/sd/shape/transform, the
  source-draw sha256 and a structural gap `joint_covariance_not_used`; it
  never carries a joint covariance/correlation claim and never uses the
  `prior_from_idata_mvn` label. The moments are recorded at fit time through
  the same component helpers the parametric branch calls
  (`linear_trend._get_slope_params_from_idata`, including the left-sided
  end-of-history sum; `fourier_seasonality._get_beta_params_from_idata`), and
  the writer re-derives them and refuses a different source digest. A
  mixed-mode fit (joint and marginal components in one model) raises
  `UncertaintyArtifactError` instead of mislabelling one artifact.
- That authorized run **has now happened**: the `G-009`/`D-012` reproduction
  of the frozen confirmation stage (`E-0012`, T-021) wrote the §11 set for all
  96 frozen cells and froze `fixed_case_studies/section11/` (index bundle;
  `section11/README.md`). Its `transferred_prior_<tag>.json` files exist for the
  48 `seasonal_reg_on`/`transfer_only` cells (`source_covariance_capable=true`,
  `mean_field=false`, 1000 source draws, per-variable and joint moments over
  the transferred prior dimensions — 2 variables / 13 coefficients in every
  transfer cell); the 48 `no_transfer`/`target_only` cells have
  no transferred prior by frozen design and record the structural gap. It
  remained emission only until T-034 ran the frozen 48-cell comparison (see
  the bullet above): the thin `covariance_evaluation/` bundle now reports the
  pre-declared `no_empirical_claim` classification and the descriptive
  point-forecast contrast, and no covariance-preservation, calibration or
  accuracy claim is made or supported. The 24 source fits are badly
  under-mixed (min ESS-bulk 4.35; 41–44 of 46 parameters below ESS 400), so
  the saved joint covariance is the prior the target fit received, not a
  stable estimate of the source posterior. Smart-home covariance evidence is
  not part of this stock design.
- The **smart-home** run T-022 (`E-0013`) likewise wrote `transferred_prior_<tag>.json`
  for the 9 `main` cells of the frozen retrospective matrix (the 9
  `no_transfer` cells have the structural gap), reusing the three cached
  Boston-temperature NUTS traces from T-009. Those three traces *are* well
  mixed (max R-hat 1.0054, min ESS-bulk 3801, 0/12 parameters below ESS 400;
  `section11_smart_home/diagnostics.csv`), and the 9 prior files carry
  `source_covariance_capable=true`, `mean_field=false` and a 10-coefficient
  joint covariance. This is still emission only: every smart-home target is
  MAP, so the moments document the prior each target fit was given;
  smart-home covariance evidence is not part of the frozen stock covariance
  comparison (T-034 attempted that comparison on 0/24 usable stock sources
  and selected `no_empirical_claim`), and §11 category 6 usable-source
  covariance evidence remains absent (see §3.11 and
  `fixed_case_studies/section11_smart_home/README.md`).

### 3.10 Uncertainty & calibration (F-15, P1-2, P1-4)

- **Posterior-predictive finalist runs (P1-4, T-031).** The thin bundle
  `posterior_predictive/` (`MANIFEST.json` sha256
  `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476`, design
  sha256 `4581f3c71bf9067f307789d7396b77510edece2d03d8af6894eb8275f1549632`
  committed before the stage and the run, fit-run commit
  `71bfc5a63d27c70094a66200a4a4cd74b932d3e1`, bundle/check code head
  `4fc3f4ae8617dd7db7f89afefe1ae1072e2b9eea`, stage label
  `posterior_predictive`) adds approximate **mean-field ADVI**
  posterior-predictive draws for the pre-registered 10-cell panel: the four
  frozen stocks finalists (`seasonal_reg_on`, `no_transfer`, `transfer_only`,
  `target_only`) at the fixed frozen origin `2023-01-01` with target seeds
  42/43/44/45 and the cached `^GSPC` NUTS source seed 120042, plus the frozen
  smart-home finalist pair (`main`, `no_transfer`) x frozen splits
  `primary`/`origin_apr`/`origin_jul` with target/source seed 42 (seed policy
  and cell list: `posterior_predictive/MANIFEST.json:seeds`, `index.csv`).
  All 10/10 cells completed, 0 failures (`failures.csv` header-only), 1912
  scored units, 0 excluded (`MANIFEST.json:counts`); stocks availability at
  that origin is 503 requested / 472 available / 31 missing tickers recorded
  (`MANIFEST.json:availability`), never dropped or replaced. Target inference
  is `method=advi`, n=2000, samples=200, 200 predictive draws per cell
  (`index.csv`), labelled `posterior_predictive` /
  `inference_class=vi_meanfield`,
  `distribution=posterior_draws_with_observation_noise`,
  `includes_observation_noise=true`, `usable_for_interval_scores=true` (the
  writer's noise-inclusion flag, not a calibration claim). The 24 cached
  `^GSPC` source triples and 3 temperature traces were copied read-only and
  gated before the first fit (pre/post snapshots identical, no source or
  smart-home refit, no new source file); no intentional data fetch or network
  (the frozen loader attempts yfinance for the 31 missing tickers as in
  T-021/T-030; no bytes are written and the read-only data digest is
  unchanged), no GPU or HPC; the results tree is machine-local and gitignored.
  `primary` and `origin_apr` are the identical frozen split (same 2016-04-01
  train cutoff, same 2016-04-01..2016-12-16 test window and 260-day horizon),
  so their paired payloads are byte-identical per config (`index.csv`: `main`
  sha256 `3ff12ea8b663...`, `no_transfer` sha256 `4267faa67171...`) and the
  six smart-home grid cells are four distinct data/config prediction sets,
  not six independent replicates; `6/18` counts frozen-grid cells and no
  independence or replication claim is made. `categories.csv` keeps the
  seven DESIGN §5 fields and adds two reporting count columns (`n_cells`: 5
  each for categories 1/2 = 2 stocks config cells + 3 smart-home config
  cells, 2 each for 4/5 = the pinned-case cells `seasonal_reg_on` and
  `main/primary`, 0 for absent 3/6; `n_cases`: 5 each for 4/5 = 3 stock
  tickers + 2 smart-home appliances, blank for categories 1-2, 0 for absent
  categories 3/6); it maps all six
  PROTOCOL §11 categories honestly: status counts `satisfied 0, partial 4,
  absent 2` — categories 1 and 2 are **partial** (4/96 frozen stocks
  finalist cells at one origin and 6/18 smart-home frozen-grid cells at seed
  42; 23/24 origins and 2/3 smart-home seeds remain MAP-only), categories 4
  and 5 are **partial** illustrative
  fixed-index cases (`A`/`AAL`/`AAP` and `Furnace 1`/`Furnace 2`;
  `ZBRA`/`ZION`/`ZTS` and `Fridge`/`Wine cellar`) because confirmation
  outcomes were already observed at T-012 so they are not outcome-selected
  successful/negative-transfer cases, category 3 is **absent** (frozen
  baselines are point forecasts only; no probabilistic baseline was added),
  and category 6 is **absent** as usable-source covariance evidence (the
  frozen comparison was attempted by T-034 on 48 marginal MAP target cells
  with 0/24 usable sources, pre-declared `no_empirical_claim`: "attempted; no
  source posterior meets the usability gate, so no covariance evidence
  exists", and the descriptive point-forecast contrast is reported in
  `covariance_evaluation/` with no covariance-preservation claim).
  `diagnostics.csv` records that mean-field ADVI has no MCMC
  diagnostics (`mcmc_diagnostics_applicable=false`, R-hat/ESS/BFMI blank,
  `fit()` retains no ELBO history) and that the cached `^GSPC` source is
  under-mixed at the frozen 2x500 settings (for this source max R-hat
  1.282326, min ESS-bulk 5.873460, 985/1000 tree-depth hits, 0 divergences;
  `section11/diagnostics.csv` 0/24 usable), never hidden. `MANIFEST.json:payloads.*.aggregate`
  records the cell point-forecast median Relative MAE of the coarse ADVI
  posterior mean: stocks `seasonal_reg_on` 13.548954, `no_transfer` 11.996351,
  `transfer_only` 3.051408, `target_only` 1.552144; smart-home `primary`/
  `origin_apr` `main` 16.899991 and `no_transfer` 16.510499, `origin_jul`
  `main` 10.994598 and `no_transfer` 10.713984 (`posterior_predictive/MANIFEST.json`
  sha256 `3238524c...`). These are point-forecast errors of the coarse ADVI
  mean, with a descriptive-only magnitude contrast against the frozen
  confirmation MAP cell medians at `2023-01-01` (`confirmation/cells.csv`:
  1.316641 / 3.340770 / 2.197953 / 1.523088; `confirmation/MANIFEST.json`
  sha256 `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5`) —
  not posterior-predictive scores, calibration evidence or accuracy/ranking
  evidence, and excluded from any cross-cell accuracy/ranking comparison or
  re-scoring. These cells are a separate descriptive panel, never pooled
  with or substituted for the frozen confirmation/seed_robustness/
  retrospective panels; no selection, ranking or re-scoring, no new
  confirmation claim; calibration/coverage/CRPS/PIT/sharpness are reported
  descriptively for the 10-cell mean-field ADVI panel in §3.16
  (`calibration/`, MANIFEST sha256 `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e`), with no full-panel,
  calibrated-interval validity, covariance, seed-distribution or
  uncertainty-validity claim; smart home is retrospective/illustrative.
- **Repeated-seed robustness (P1-10, T-030).** The thin bundle
  `repeated_seeds/` (`MANIFEST.json` sha256
  `f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3`, design
  sha256
  `10f0996772771fbc880e85c86c3ddf8512af53431ab65987275403fc62638c3b`, fit
  run head `02acc76bf65b0ca65bd1e604f39c539482b13c30` recorded in all 288
  cell manifests, bundle/check code head
  `77cc3583769f5c370eb5162aba9185e263c80671`, stage label
  `seed_robustness`) covers all frozen finalists. Smart home: the 18 existing
  T-022 finalist cells (`main`/`no_transfer` x `primary`/`origin_apr`/
  `origin_jul` x `FINALIST_SEEDS=(42, 20240816, 7)`) were read-only inputs (no
  refit; 33/33 units sha256 match
  `section11_smart_home/reproduction.csv`). Stocks: 288 new target MAP cells =
  the four frozen finalists (`seasonal_reg_on`, `no_transfer`, `transfer_only`,
  `target_only`) x 24 frozen confirmation origins x the same three
  `FINALIST_SEEDS`, with the 24 cached `^GSPC` NUTS sources copied read-only
  (pre/post snapshots identical, no source fit) and `save_uncertainty=False`.
  All 288 cells completed, 0 failed (`failures.csv` header-only), 137052 scored
  units, 0 excluded by `REL_MAE_EPSILON=1e-3`; availability matches the frozen
  panel (37 distinct missing tickers; 24-32 per origin; `n_requested` 503/504,
  `n_available_train_and_test` 471-479). **Observed seed variability is zero:**
  across the three seeds the 288 forecasts are byte-identical, every config's
  pooled per-seed median is identical (`seasonal_reg_on` 1.553483,
  `no_transfer` 2.872770, `transfer_only` 2.207114, `target_only` 1.334001;
  `summary_by_config.csv`), and every per-unit and per-cell across-seed range
  is 0.0 (`per_origin_summary.csv`); the smart-home across-seed ranges are
  also 0.0 (`smart_home_seed_variability.csv`; blank-padded integer columns
  serialize as floats such as `42.0`, values unchanged). The observed zero
  ranges are a determinism/plumbing result by construction: single-start MAP
  passes the analytic initvals keyed by PyMC RV objects, but
  `pmx.find_MAP(freeze_model=True)` drops those keys when it clones the model,
  so the effective start is the deterministic `model.initial_point()` and
  `random_seed` enters only the recorded `fit_info`/labels
  (`src/vangja/time_series.py:113-140`;
  `map_multistart/MULTISTART.md:26-29`). The pre-registered `DESIGN.md` phrase
  "seed-dependent default initial point" is recorded as an erratum/limitation
  and the frozen design is not edited; these counts are not evidence on
  seed-dependent initialization, optimizer-path variability, seed stability or
  seed distribution, and not a seed-distribution, stability or model-uncertainty
  estimate, and no configuration is selected, ranked or re-scored. The stocks `seed_robustness`
  cells use the `FINALIST_SEEDS` value verbatim (not `seed_for`) and are a
  separate descriptive panel, never pooled with or substituted for the frozen
  confirmation panel; no new confirmation, §11, calibration or covariance
  claim is made.
- MAP is a point estimate. Multi-start optimizer diagnostics now exist for the
  four frozen stocks finalists: `stocks/08_map_multistart.py` fits the frozen
  4 configs x 24 frozen confirmation origins x 5 seeded starts (480 target MAP
  fits) from the cached NUTS sources and writes the thin bundle
  `map_multistart/` (design sha256 `90b46aa9...`; MANIFEST sha256
  `64b4f23f...`, fit head `a352f51` / collector head `58b20c8`). It records
  per start the seed, initval/parameter digests,
  status, objective, `jac_l2`, `nit`/`nfev`, message, warnings and
  boundary/non-finite flags, and per cell the distinct-solution count
  (`d <= 1e-4`), the start-0 vs best objective gap and the across-start
  per-unit Relative MAE range. **Diagnostics only:** it runs on origins that
  were already scored, it cannot select, rank or re-score a configuration,
  `SELECTED_CONFIG` is still `seasonal_reg_on`, the scored numbers remain
  those in `confirmation/` (MANIFEST sha256 `84894411...`), and no optimality
  certificate, accuracy, covariance, calibration or significance claim is
  made. Every start 0 matches the frozen cell within the pre-declared
  tolerance (768/768 comparisons match; `rel_diff` is 0 in 654 rows and
  <= 2.5647e-07 in the other 114: the 96 `median_rel_mae` rows carry the
  sealed `cells.csv` 6-dp rounding, and 16 `jac_l2` plus 2 `x_l2` rows differ
  at machine precision, <= 2.1e-16 relative), against the T-021 §11
  retention rewrite of the results-tree manifests: their current digests
  differ from the sealed `confirmation/cells.csv` `manifest_sha256`, while
  the unit tables equal the sealed `units_sha256` (96/96 cells) and the 288
  `median_rel_mae`/`n_units`/`n_units_excluded` comparisons read the sealed
  `cells.csv` directly (bundle README, 'Provenance of the compared
  artifacts'). In 78 of the 96 cells a perturbed start reaches a lower
  final training objective than start 0, so the frozen delivered point is one
  of several numerically distinct final parameter vectors, not a unique or
  certified optimum (5 distinct of 5 starts in 21 of the 22 `seasonal_reg_on`
  cells with at least two converged starts; `n_distinct` is a lower bound and
  no KKT or optimality check is made). Because selection is by lowest final
  objective regardless of termination status, the delivered point is not
  optimizer-converged in 27 of the 96 cells (the 24 `no_transfer` cells and 3
  `seasonal_reg_on` cells; e.g. `seasonal_reg_on`/2023-01-01 delivers a
  status-1 start whose cell-median Relative MAE is 12.26 vs 1.32 for start 0).
  The `no_transfer` MAP reaches the
  10,000-evaluation cap in 119 of its 120 starts (one start converged at 9,957
  evaluations), so each of its 24 cells has fewer than two usable starts and
  no distinct-solution evidence. Numbers and the
  full failure accounting: `map_multistart/summary_by_config.csv`,
  `distinct_solutions.csv`, `forecast_variability.csv`,
  `representative_failures.csv`, `reproduction_check.csv`.
- The P2-1 calibration/UQ analysis is now implemented in §3.16
  (`stocks/16_calibration.py` + `calibration/`, MANIFEST sha256 `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e`).
  It scores **only** the pre-registered 10-cell mean-field ADVI panel
  (`posterior_predictive/`, MANIFEST sha256 `3238524c...`; 4/96 stocks
  finalist cells at origin 2023-01-01 and 6/18 smart-home finalist cells at
  seed 42 = 8 distinct prediction sets; 23/24 stocks origins and 2/3
  smart-home seeds remain MAP-only). The 96+18 MAP `map_residual_heuristic`
  §11 payloads are verified and accounted but are **not** scored as
  probabilistic intervals (sealed non-claims; recorded as protocol gaps in
  `calibration/protocol_gaps.csv`). No full-panel posterior-predictive,
  NUTS-posterior or calibrated-interval validity claim is made.
- What a finalist cell **does** now write (same `save_uncertainty_artifacts`
  helper): `predictive_draws_<tag>.npz` with an explicit label —
  `map_residual_heuristic` for the current all-MAP target path (the file's own
  metadata and manifest block both say "residual-calibrated heuristic, NOT a
  posterior predictive, not usable for interval scores"), `posterior_predictive`
  only when the fitted model really carries a posterior. Posterior-predictive
  draws include the observation noise (`mu + sigma * epsilon`); the MAP draws
  do not and are marked `usable_for_interval_scores: false`. The block records
  the target and source `inference_class` (`map_point` / `vi_meanfield` /
  `mcmc`) so ADVI and NUTS can never be pooled anonymously. The per-horizon
  file carries aligned test rows, `h`/`draw_index` on the daily draw axis,
  `days_ahead` and the error columns. `TimeSeriesModel.predict_uncertainty`'s
  own MCMC/VI path now adds per-draw observation noise `sigma * eps` before
  taking quantiles (audit P-002), so its documented prediction intervals
  include observation noise; the frozen MAP-heuristic draws are unchanged and
  remain non-posterior-predictive. Descriptive
  coverage, sharpness, CRPS, log score and PIT are reported in §3.16
  (`calibration/`, MANIFEST sha256
  `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e`) for
  the 10-cell mean-field ADVI `posterior_predictive` panel only; the 96+18
  MAP `map_residual_heuristic` §11 payloads are verified and accounted but
  not scored as probabilistic intervals. Delivered MAP-heuristic interval
  calibration remains a protocol gap
  (`calibration/protocol_gaps.csv`, `map_heuristic_interval_calibration`)
  needing new posterior-predictive/NUTS target fits (no refit performed).
- The paper must disclose that the MAP interval path is a residual
  heuristic unless the calibration results say otherwise.

### 3.11 Seeds, provenance, artifacts (P0-8, P0-12, P0-15, §10–§13)

- Seeds: `BASE_SEED=42`; per-cell seeds `seed_for(origin_idx, config_idx)`;
  one context seed per origin, so all configs of an origin transfer the
  identical source posterior. The frozen `FINALIST_SEEDS = (42, 20240816, 7)`
  is applied to the smart-home finalists (`smart_home/03_run_main.py:74-79`)
  and, in the separate descriptive `seed_robustness` panel of T-030
  (`stocks/09_repeated_seeds.py`), verbatim to the four frozen stocks
  finalists; the frozen confirmation cells keep the one-seed `seed_for` rule
  (`stocks/runner.py:487-489`) and are never pooled with the repeated-seed
  panel (the rules coincide only at `seasonal_reg_on` / 2023-01-01, seed 42;
  §3.10, §5.1, §5.4).
- Every artifact bundle (`manifest_*.json` + `units_*.csv` +
  `forecasts_*.csv`) records: commit SHA, package versions, seeds,
  `fit_info` (incl. MAP optimizer diagnostics), the aggregate, availability
  info, and the data hash sidecars.
- Bundles written with the §11 uncertainty set are `artifact_schema`
  `vangja-fixed-case-studies-1.1` and add an `uncertainty` manifest block
  naming each file (`source_posterior`, `transferred_prior`,
  `predictive_draws`, `per_horizon_errors`) with path, sha256, byte size,
  shape, draw count, role label and the `posterior_predictive_label`. The
  source-posterior/knowledge files themselves are never committed: they land
  in the gitignored result directory and only their hashes enter the
  manifest. A 1.0 manifest (no `uncertainty` block) still loads in every
  consumer.
- A cached cell whose manifest predates the block is reused **without a
  refit** and recorded in `uncertainty_gaps.json` (tag + reason), so a
  missing §11 artifact is visible rather than silent. Emission failures are
  recorded there and then fail the cell.
- **The frozen confirmation §11 set exists.** T-021 (`E-0012`, under `G-009` /
  `D-012`) re-ran the frozen 96-cell confirmation stage with the writer on and
  verified it as a *reproduction*: all 96 run `units_<tag>.csv` sha256 equal
  the frozen `confirmation/cells.csv` digests (and `n_units`/`n_excluded`/
  `n_failures` match; max cell-median delta `4.98e-07`, a rounding
  consistency check bounded by `5e-7` once the digests are equal). The veto
  certifies the scored panel, not the §11 payloads (no frozen digest exists
  for those). The 24 NUTS source fits were reused byte-identically (no source
  refit). The committed index
  `fixed_case_studies/section11/` records 336 §11 artifacts: 96
  `source_posterior_*.nc` (1000 draws, DataTree with `posterior` +
  `sample_stats`), 48 `transferred_prior_*.json` (the other 48 are the
  structural no-transfer gap), 96 `predictive_draws_*.npz` and 96
  `per_horizon_errors_*.csv`, plus `reproduction.csv`, `diagnostics.csv` (24
  source fits whose diagnostics fail conventional thresholds: min ESS-bulk
  4.35, 41–44/46 parameters below ESS 400, 974–992/1000 max-tree-depth hits,
  so the chains are not sampling the posterior and the transferred prior
  documents the prior the target fit was given, not a stable posterior
  estimate), `requirements.csv` (17 PROTOCOL §11 rows:
  9 met, 3 partial, 5 absent) and the gate-shaped manifests. Two of the 96
  cells record the resume-smoke commit `5fe1638` and 94 the run head
  `0060320` (`MANIFEST.json` `provenance.cell_commits`; the diff between the
  commits touches only `build_index.py`). The failure census is read from the
  pipeline exit code + 96/96 completion + the per-cell warning lists, not
  asserted. No §11 data file is committed; only path + sha256 + shape enter
  the index, so re-hashing it needs the machine-local results tree.
- **Every target predictive draw is the labelled MAP heuristic.** All 96
  `predictive_draws_*.npz` are `map_residual_heuristic`
  (`student_t_residual_calibrated`, no observation noise,
  `usable_for_interval_scores=false`) because the frozen targets are MAP
  (`method='mapx'`). They are not posterior predictives and must not be scored
  as intervals.
- **The frozen smart-home §11 set exists.** T-022 (`E-0013`) re-ran the frozen
  smart-home retrospective matrix ((2 finalists × 3 repeated seeds + 5
  non-finalists) × 3 split labels = 33 cells; the two finalists
  `main`/`no_transfer` on the repeated `FINALIST_SEEDS=(42, 20240816, 7)`, the
  other five on `seed_for`) at
  `0e516c4` on base `045f47c` and verified it as a *reproduction*: all 33 run
  `units_<tag>.csv` sha256 equal the frozen T-009 baseline digests (`n_units`
  4/cell, 0 excluded, 0 failures; max cell-median delta `0.0`), and the seven
  per-config medians equal the baseline 6-dp values and round to PROGRESS.md
  (0.851 / 0.854 / 0.974 / 1.263 / 1.263 / 1.341 / 1.976). The three cached
  Boston-temperature NUTS traces were reused byte-identically (no temperature
  refit, no new `.pkl`). The committed index
  `fixed_case_studies/section11_smart_home/` records 63 §11 artifacts: 18
  `source_posterior_*.nc` (2000 draws; 3 cached `.pkl` traces but **2 distinct
  source fits**, because `primary` and `origin_apr` are the same training
  window), 9 `transferred_prior_*.json` (the 9 `no_transfer` cells are the
  structural gap; 2 distinct source draw sets), 18 `predictive_draws_*.npz`
  (only **12 distinct files** across the 18 cells, for the same reason) and 18
  `per_horizon_errors_*.csv` (4 distinct files); the 18 finalist cells carry
  the uncertainty block and the 15 non-finalist cells carry none by frozen
  design. It also records `reproduction.csv` (33/33), `diagnostics.csv` (3
  rows over 2 distinct source fits: max R-hat 1.0054, min ESS-bulk 3801, 0/12
  parameters below ESS 400, 0 divergences, `fit_info_sha256`/`target_accept`
  null because the T-009 traces predate the sidecar), `map_diagnostics.csv`
  (all 33 target MAP fits: single L-BFGS-B start, no multi-start;
  `jac_l2` 0.020–41.80, above the `1e-2` skill-script reference in every cell,
  disclosed as an optimizer limit, not a diagnosis) and `requirements.csv` (17 PROTOCOL §11
  rows: 9 met, 3 partial, 5 absent). `primary` and `origin_apr` share
  train_start/train_end 2016-01-01 → 2016-04-01 **and the same 260-day
  horizon** (`smart_home/config.py:36-45`, `03_run_main.py:46-61`), so the
  matrix has three split labels but two distinct training windows. No §11
  data file is committed; only path + sha256 + shape enter the index. The
  loader metadata egress is disclosed (`section11_smart_home/README.md`): the
  frozen loaders resolve the Kaggle dataset version over `api.kaggle.com`
  even when cached; no bytes are fetched and the data tree digest is
  identical before and after.
- The smart-home §11 payloads are **all MAP heuristics too**: all 18
  `predictive_draws_*.npz` are `map_residual_heuristic`
  (`student_t_residual_calibrated`, `includes_observation_noise=false`,
  `usable_for_interval_scores=false`), because the frozen targets are MAP
  (`smart_home/runner.py:169-190`). The repeated seeds are a frozen
  reproducibility device (they are part of the baseline): every numeric result
  is seed-invariant (identical forecasts and byte-identical
  `per_horizon_errors` files, identical objective/gradient and medians, and
  element-identical `.npz` `draws` arrays). Only seed labels and file-identity
  metadata differ: the `seed` column in `units_*.csv`, the `.npz` `fit_seed`
  field, and per-cell tag/filename, timestamps and pointer hashes (e.g.
  `source_posterior_sha256`); hence the file sha256. So the 18 finalist cells
  are a plumbing check, not replication. The emitted
  `repeated_seeds/smart_home_seed_variability.csv` table (`MANIFEST.json`
  sha256 `f0192e45...`) reports the 18 cells, 72 series-seed rows, 24
  series-range rows and the config/split summaries verbatim, with observed
  across-seed ranges of 0.0; it is descriptive only.
- **P0-15 stays PARTIAL.** Posterior-predictive draws now exist only for the
  pre-registered 10-cell mean-field ADVI panel (`posterior_predictive/`,
  MANIFEST sha256
  `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476`,
  §3.10): 4/96 frozen stocks finalist cells at one fixed origin and 6/18
  smart-home frozen-grid cells at seed 42 (four distinct data/config
  prediction sets because `primary` and `origin_apr` are the identical frozen
  split; no independence/replication claim). §11 categories 1/2 are partial,
  4/5 are only partial illustrative fixed-index cases (not outcome-selected
  successful/negative-transfer cases because the confirmation outcomes were
  already observed at T-012), category 3 stays absent (frozen baselines are
  point forecasts only; no probabilistic baseline was added), and category
  6 stays absent (covariance_comparison DESIGN §6-§7: 0/24 usable sources,
  pre-declared `no_empirical_claim`; no covariance-preservation claim).
  Still absent: full-panel NUTS posterior predictives, usable-source
  category-6 covariance evidence beyond the attempted T-034 comparison, and
  full-panel MAP-heuristic interval calibration. The P2-1 stored-artifact
  calibration analysis is reported in `calibration/` (§3.16, MANIFEST sha256
  `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e`) for the 10-cell ADVI panel only, with the 114 MAP-heuristic §11
  payloads accounted but not scored. The repeated-seed stocks
  finalists (P1-10) are present as the descriptive `repeated_seeds/` bundle
  (§3.10); B-15c (the smart-home §11 set) is present; the stocks bundle
  `section11/README.md` still lists it as absent because that frozen file
  predates this run. No full-panel calibration/coverage/CRPS/PIT/sharpness
  claim (the 10-cell ADVI descriptive evidence is §3.16), no
  covariance-preservation, calibrated-interval-validity,
  posterior-predictive-validity or inferential seed-variability claim is
  made; smart home is retrospective/illustrative.
- Reproduce/verify the index:
  `uv run python fixed_case_studies/section11/build_index.py --check`
  (re-hashes every referenced artifact when the gitignored results tree is
  present); `--write` rebuilds it, requires the preparer's preflight.json, and
  refuses unless the stage exited 0 with 96/96 progress and all 96 cells
  reproduce. The frozen `confirmation/SHA256SUMS` verifies 11/11 before and
  after. The smart-home bundle is the same contract:
  `uv run python fixed_case_studies/section11_smart_home/build_index.py --check`
  (with `--results-root fixed_case_studies/smart_home/results/main` to re-hash
  the 63 artifacts and the 33 units against `reproduction.csv` + the committed
  baseline digests); `--write` refuses unless the stage exited 0 with 33/33
  progress and all 33 cells reproduce. `section11/**` was deliberately not
  resealed by T-022 and stays byte-identical.
- Everything is checkpointed: completed cells are skipped on restart, so
  HPC jobs can be resubmitted.

### 3.12 Negative-transfer regimes (P1-6, T-032)

- **What this is.** A **post-hoc descriptive** analysis of the two frozen
  confirmation finalist pairs from the committed paired CSVs (confirmation
  outcomes were already observed at T-012; the pre-declared outcome-blind
  regime rules in `negative_transfer/DESIGN.md` + `DESIGN.sha256`, sha256
  `40e01a9bc904b0c5802d7d09675157f17cc980e867e2867225fb8b2a36964ed0`, were
  fixed and committed before this task's computation and never changed after).
  No new fit/refit, sampler, data fetch, network, GPU/HPC, experiment queue,
  results tree, re-scoring, selection or ranking; frozen files are unchanged
  and no new confirmation/calibration/coverage/CRPS/PIT/sharpness/covariance/
  seed/§11/paper claim is made.
- **Pairs / definition.** Exactly `config.py:254-257` `FINALIST_PAIRS`:
  `pair_0` = `seasonal_reg_on` (transfer) vs `no_transfer` (comparator), and
  `pair_1` = `transfer_only` (transfer) vs `target_only` (comparator).
  `diff_rel_mae = transfer_rel_mae - comparator_rel_mae`; negative transfer is
  `diff > 0`, transfer better is `diff < 0`, ties `diff == 0` are neither
  (`common.paired_transfer_comparison:696`). Sources: `negative_transfer/`
  `summary_by_pair.csv`, `accounting.csv`, `regime_summary.csv`,
  `per_origin_summary.csv`, `subgroup_summary.csv`,
  `high_weight_availability.csv`, `MANIFEST.json` sha256
  `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3`
  (reproduce commands in the bundle `README.md`).
- **Observed pair rates** (`summary_by_pair.csv`, 11,421 paired units each;
  498 series, 24 origins, 4 half-year origin blocks, 0 exclusions/drops/ties/
  duplicate keys/missing values/context rows; joined rates reproduce both
  sealed JSONs to `<= 1e-12` in `accounting.csv`):
  - `pair_0`: negative-transfer rate **0.089572** (1,023/11,421), transfer
    better 0.910428, diff median -1.1957 (Q25-Q75 -2.3310 to -0.5378, IQR
    1.7932, tail-sensitive mean -1.9767), transfer median Rel-MAE 1.5535 vs
    comparator median 2.8728.
  - `pair_1`: negative-transfer rate **0.793976** (9,068/11,421), transfer
    better 0.206024, diff median +0.7168 (Q25-Q75 +0.0918 to +1.6864, IQR
    1.5946, tail-sensitive mean +1.1020), transfer median Rel-MAE 2.2071 vs
    comparator median 1.3340.
- **Observed regimes** (`regime_summary.csv`; three pre-declared post-hoc
  outcome-blind dimensions fixed in DESIGN before computation — no
  outcome-derived strata or post-hoc thresholds):
  - `origin_block` (four frozen half-year blocks; `pair_0` rates
    2023-H1 0.027484, 2023-H2 0.017882, 2024-H1 0.174187, 2024-H2 0.137883;
    `pair_1` rates 0.866103, 0.707223, 0.835957, 0.767061).
  - `coverage_stratum` (from committed `cells.csv` per-origin n_units 471-479;
    even-n median 476 gives 11 `below_median` vs 13 `at_or_above_median`
    origins): `pair_0` 0.024362 vs 0.144330; `pair_1` 0.789181 vs 0.798003.
  - `high_weight_subgroup` (frozen 12-ticker `HIGH_WEIGHT_STOCKS` vs
    complement; 12/12 tickers present at every origin, 0 missing slots across
    48 pair x origin rows recorded in `high_weight_availability.csv`, never
    dropped/imputed): `pair_0` high-weight 0.059028 (n=288, 12 series) vs
    other 0.090362 (n=11,133, 486 series); `pair_1` high-weight 0.711806 vs
    other 0.796102 (`subgroup_summary.csv`).
- **Limits / exact residual.** The analysis is descriptive after outcomes were
  observed: the 11,421 units per pair are dependent (498 repeated series, 24
  monthly origins with overlapping 365-day horizons, 4 half-year blocks), so
  no significance test, nominal-coverage CI, multiplicity claim, causal regime
  claim, between-regime contrast, difference-in-rates or heterogeneity test is
  made (dependence-aware inference remains P1-7); `diff_mean` is tail-sensitive
  and median/IQR are primary. The high-weight list is an approximate,
  non-point-in-time proxy and not a population overlap/causal effect; the
  coverage stratum is a coarse availability split, not a coverage gradient;
  `pair_0` vs `pair_1` confounds pooling with the seasonal cap (inherited
  disclosure). The 37 frozen unavailable tickers remain excluded from the
  scored panel and the unresolved B-07 cause is not adjudicated here; no
  categories/claims, other regimes, or paper/CLAIMS.json entries were
  changed. This replaces the former "real-data negative-transfer regimes
  absent" residual with exactly these three pre-declared dimensions; the
  synthetic mechanism regimes remain separate and are never pooled with this
  panel.

### 3.13 Four-arm transfer × hierarchy attribution (P1-5, T-033)

- **What this is.** A **post-hoc descriptive** analysis on the 24 frozen
  retrospective development origins (`stocks/config.py:24-28`, 2013-01-01 ..
  2014-12-01; outcomes were already observed at T-008/T-009) that fits the
  missing fourth PROTOCOL §7 arm `combined` (24 MAP target cells,
  `source_method=advi` reusing the 24 frozen `^GSPC` ADVI source triples
  read-only) and reuses the 72 frozen T-009 development cells of arms 1-3
  read-only (never refitted). Frozen design pre-registered before any fit or
  table: `four_arm/DESIGN.md` + `DESIGN.sha256`, sha256
  `23a3ce7ffb3cbe19ada55659f8c5b049918a1a4edea44069512ace2b72964aa9` (committed
  at `5791f81`, before the stage commit `d0276f6` and the single local
  experiment E-0019). Stage `fixed_case_studies/stocks/12_four_arm.py`; tests
  `tests/test_four_arm.py`; committed thin bundle `four_arm/` at `MANIFEST.json`
  sha256 `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1`
  (reproduce commands in the bundle `README.md`). No confirmation-origin fit,
  no NUTS source fit, no data fetch/network, no GPU/HPC, no selection, ranking
  or re-scoring, no refit of arms 1-3, and no `paper/**` or `CLAIMS.json` edit.
- **Frozen arms (PROTOCOL §7, verbatim configs):** arm 1 `target_only`
  (individual pooling, no transfer, no context group), arm 2 `transfer_only`
  (individual pooling, transfer prior, no context group), arm 3
  `context_group` (partial pooling, no transfer, context group included), arm
  4 `combined` (partial pooling, transfer prior, context group included). The
  frozen `config.py` descriptions label both `no_transfer` and
  `context_group` as "Arm 3"; here arm 3 is `context_group` per PROTOCOL §7
  and `no_transfer` is not one of the four arms. The four frozen arms are
  **not a clean factorial**: `target_only` has `lt_loss_factor=0.0` while arms
  2-4 have `1.0` (inert in arms 1/3 because `tune_method=None` suppresses
  `idata` and the trend potential; active in arms 2/4); arms 1-2 use individual
  pooling and arms 3-4 partial pooling; `include_context_group` is true only
  for arms 3-4; `tune_method=prior_from_idata` only for arms 2 and 4. Thus
  `combined_minus_context_group` is the only single frozen-field contrast, but
  it toggles `tune_method` (both the transferred prior and the active trend
  potential), so it is not prior-only; all contrasts are descriptive.
- **Accounted census:** 96/96 cells = 24 origins × 4 arms; 8,925 units per arm,
  386 distinct stock series, 8,925 common joined units, 0 exclusions, 0
  failures (`accounting.csv`, header-only `failures.csv`); arms 1-3 reproduce
  the committed `confirmation/aggregate_by_config.csv` development rows at
  full precision. Combined target seeds `runner.seed_for(i, 8) =
  42 + 100*i + 8` = 50..2350, distinct from arms 1-3; source seeds
  `runner.source_seed_for(origin)`.
- **Observed arms** (`four_arm/arm_summary.csv`; Relative MAE vs persistence,
  descriptive): `target_only` median **1.304893** (n=8,925; prop<1 0.198431),
  `transfer_only` median **1.225978** (prop<1 0.332661), `context_group`
  median **4.424018** (prop<1 0.025098), `combined` median **1.251452**
  (mean 1.578340, Q1-Q3 0.990192-1.831992, prop<1 0.260280).
- **Pre-declared contrasts** (`four_arm/contrast_summary.csv`; sign = first
  formula arm minus comparator, positive means worse; n=8,925 paired units, 24
  origins, 386 series each):
  - `transfer_only_minus_target_only` median diff **-0.057673**
    (Q1-Q3 -0.363086 to 0.315263; prop diff<0 0.540952) — confounded by the
    transfer prior + active trend potential.
  - `context_group_minus_target_only` median diff **+2.952572**
    (prop diff<0 0.028459) — confounded by context group + individual→partial
    pooling.
  - `combined_minus_context_group` median diff **-2.956960**
    (Q1-Q3 -6.319674 to -1.219197; prop diff<0 0.950812) — the single
    frozen-field contrast (`tune_method`), not prior-only.
  - `combined_minus_transfer_only` median diff **-0.028839**
    (prop diff<0 0.521569) — confounded by context group + pooling.
  - `interaction_difference_in_differences` median **-2.882563**
    (prop<0 0.936695); `main_effect_transfer` median **-1.509898**
    (prop<0 0.936359); `main_effect_hierarchy` median **+1.508629**
    (prop<0 0.047731). The 2×2 rows are descriptive arithmetic and inherit the
    disclosed confounds; no pure interaction/causal claim.
- **Limits / exact residual.** Post-hoc after development outcomes were
  observed; the 8,925 units per arm are dependent (386 repeated series, 24
  overlapping 365-day origins, shared market shocks), so there is no
  significance test, p-value, nominal-confidence interval, standard error,
  multiplicity adjustment, population or causal claim; no calibration/
  coverage/CRPS/PIT/sharpness/covariance/joint-transfer (P2-1/P1-3),
  seed-distribution (P1-10), §11 posterior-predictive (P1-4), negative-transfer
  regime (P1-6), seasonal-potential validation/smoothing (§3.14;
  diagnostic-only record with the pre-registered repair rule not triggered on
  the fixed panel, no smoothing applied), negative-control
  (P1-9) claim, and no parametric-sensitivity sensitivity run or
  moment-matching validation claim (§3.15 diagnostic-only; pre-registered rule
  `sensitivity_not_required` on the 2 usable smart-home draw sets; 24/24 stock
  sources under-mixed and descriptive-only), and no paper/CLAIMS.json entry. Raw
  units/forecasts and both results trees are gitignored/machine-local; clone
  verification is limited to the committed tables, hashes, inputs and fixed
  point (disclosed fixed-point ceiling). MAP targets use the frozen optimizer
  settings; per-cell `fit_info`/`map_diagnostics` are recorded in the
  gitignored cell manifests and some cells do not report optimizer success
  (evaluation-limit or callback termination), so no optimizer-convergence or
  posterior-validity claim is made. This replaces the former "combined not
  run / no attribution report" wording with exactly this descriptive four-arm
  table and its disclosed non-factorial confounds.

### 3.14 Seasonal-potential diagnostics (P1-8, T-035)

- **What this is.** A pre-registered diagnostic-only stage
  `fixed_case_studies/stocks/14_seasonal_diagnostics.py` (tests
  `tests/test_seasonal_diagnostics.py`) that inspects the piecewise one-sided
  seasonal amplitude cap (`src/vangja/components/fourier_seasonality.py:73-84`)
  through existing NUTS and MAP diagnostics plus one fixed 10-cell mean-field
  ADVI panel. Repair design `seasonal_diagnostics/DESIGN.md` sha256
  `bdb6a687ad09deec85ed1296723a2ad1b5a4332d64eeddc6a05aa64f46996ca4` (sidecar
  `6ab3662c7308de4e2bb7f3522b865e1deec93b6048a683f94fb726349f9b8c6f`),
  committed before any new fit and confirmed by the methodologist with no
  protocol amendment (human decision D-051 Option 1). The superseded v1 bundle
  is preserved byte-for-byte in `seasonal_diagnostics/failure_evidence_v1/`
  (v1 `DESIGN.md` sha256 `d47f6b8ba7d09b33b3f8dbdf2c37832c955295719a55f6d73b92d6f30c4228dd`,
  v1 `MANIFEST.json` sha256 `0db74ef6b9208d438ce123d0ae01d6e4e46070228aad3158d6199b9c81134d45`,
  14 files, `SHA256SUMS` 13/13, v1 result still `failure_requires_amendment`
  on `elbo_tail_not_settled`). No config/seed/origin/split/metric/frozen/
  sealed-bundle/`src` edit, no source/temp/NUTS target refit, no data
  fetch/network/GPU/HPC, and no `paper/**` or `CLAIMS.json` edit.
- **Panel and run.** Single local repair experiment `E-0022` collected 10/10
  cells (0 hidden failures, `failures.csv` header-only) mirroring T-031's
  frozen panel: 4 stocks frozen CONFIRMATION_CONFIGS at origin `2023-01-01`
  (seeds 42/43/44/45, cached `^GSPC` NUTS source seed 120042) + 6 smart-home
  finalist cells (`main`/`no_transfer` x `primary`/`origin_apr`/`origin_jul`,
  seed 42, cached temperature traces seed 42); `method=advi`, `samples=200`,
  `cores=1`, `save_uncertainty=False`, no predict/forecast/units/predictive or
  scoring emission; separate gitignored results tree
  `stocks/results/seasonal_diagnostics_v2/`. The repair keeps the v1 tail
  criterion/window/tolerance unchanged (`tail_window=200`, `tail_rel_tol=0.05`)
  and changes only the ADVI iteration schedule/completion rule: exact initial
  `pm.fit(n=2000)` block, then same-state `ADVI.refine(2000)` blocks up to 30
  blocks (60000 iterations), stopping at the first block endpoint `k>=2` where
  the unchanged criterion passes at both `k-1` and `k` (two consecutive block
  endpoints). Full per-iteration ELBO was captured from the actual optimization
  through tested local wrappers on `pymc.fit`/`ADVI.fit` without editing `src`;
  `elbo_trace.csv` holds the deterministic per-cell grid
  `sorted(set(range(0, n, 100)) | {n-1})` (690 rows). Only stocks
  `seasonal_reg_on` yearly `fs_0` is cap-active (472 groups, `lam=1/366`); the
  other 19 cell x component rows are explicit structurally cap-inactive rows
  (10 `tune_method_none;loss_factor_zero;period_gate_lam_zero`, 5
  `tune_method_none;loss_factor_zero`, 4 `loss_factor_zero`; frozen
  `smart_home/config.py:82` sets `main.loss_factor=0.0`; the brief's 1.0 refers
  to the absent `regularised` config).
- **Diagnostic tables** (`seasonal_diagnostics/` at `MANIFEST.json` sha256
  `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238`;
  reproduce commands in the bundle README):
  - `elbo_summary.csv` / `elbo_trace.csv`: all 10 traces finite and settled
    under the unchanged criterion at two consecutive block endpoints,
    `n_iterations` 4000-8000 (2 cells 4000, 2 cells 6000, 6 cells 8000; blocks
    2-4), max final `tail_rel_change` `0.03667414661577293` (smart-home `main`
    `origin_jul`) <= 0.05; 10/10 `settled_flag=true`, `converged_flag=true`,
    `elbo_flag=ok`; `elbo_trace.csv` 690 deterministic grid rows.
  - `boundary_summary.csv` (20 rows): the one cap-active row
    (`seasonal_reg_on` yearly `fs_0`, 472 groups x 200 draws = 94,400
    draw x group pairs) has `margin_status=ok`, `frac_active=0.0`,
    `frac_near_boundary=0.0` at the pre-registered `|m|<=0.01` tolerance
    (secondary tolerances 0.005/0.02 also 0.0; `frac_inactive=1.0`,
    `margin_mean=-0.6976818786851742`, `margin_min=-0.8639922226406342`,
    `margin_max=-0.22169617093417796`, `potential_total_mean=0.0`,
    `n_groups_any_active=0`, `n_groups_any_near_boundary=0`); no
    undefined/zero-`E_old` row.
  - `map_gradient_summary.csv` (4 rows, recomputed from sealed T-024
    `map_multistart/start_diagnostics.csv`, no new MAP fits): cap-active
    `seasonal_reg_on` has `n_at_transform_boundary=0`,
    `n_nonfinite_jac_l2=0`, 24 cells / 120 starts / 108 success starts
    (selected/converged/all `jac_l2` quantiles reported).
  - `nuts_diagnostics_summary.csv` (34 rows = 24 `^GSPC` sources + 2 distinct
    temperature sources + 8 synthetic target cells): all `cap_active=false`
    with explicit reasons; 0/24 `^GSPC` sources usable (under-mixed), 2
    temperature sources well mixed, 0/8 synthetic target cells usable; explicit
    gap column: no cap-active real-target NUTS fit exists (full NUTS target
    refit out of budget).
- **Pre-registered smoothing decision — NOT REQUIRED.** The mechanical rule
  (`smoothing_decision.json`) returns `decision="smoothing_not_required"`,
  `smoothing_applied=false`, `model_change_applied=false`, no triggers fired
  (`trigger_names=[]`, `trigger_class=[]`): all 10 ELBO traces finite/valid
  block lengths/settled under the unchanged tail criterion at two consecutive
  block endpoints; the 1 cap-active boundary row has `margin_status=ok`
  (`frac_active=0.0`, `frac_near_boundary=0.0`, not both >= 0.5); cap-active
  MAP summary has `n_at_transform_boundary=0` and `n_nonfinite_jac_l2=0`; all
  34 sealed NUTS rows are cap-inactive. Baseline remains unsmoothed; no
  smoothing or seasonal-potential model change was applied and no compared
  smoothed-model run was performed (smoothing would be a separate
  amendment/task). `smoothing_not_required` means only that the unchanged
  pre-registered rule did not trigger under the repair protocol on this fixed
  panel: it does not validate the piecewise potential, does not show smoothing
  is never needed, and makes no calibration/coverage/CRPS/PIT/sharpness/
  interval-validity/covariance/accuracy/significance/selection/causal/
  seed-distribution/§11/new-confirmation/paper claim. Mean-field diagonal ADVI
  is not a NUTS posterior; the reported final `tail_rel_change` is conditioned
  on the sequential stopping rule (two consecutive passing checkpoints over up
  to 29 block endpoints), which reduces but does not eliminate
  optional-stopping/selection bias; one fixed panel only; cells/draw x group
  pairs are dependent.

### 3.15 Parametric-transfer sensitivity inspection (P1-11, T-036)

- **What this is.** A pre-registered diagnostic-only stage
  `fixed_case_studies/stocks/15_parametric_sensitivity.py` (tests
  `tests/test_parametric_sensitivity.py`) that inspects the retained source
  posterior draws for the frozen model-declared transferred variables and asks
  PLAN P1-11: compare the posterior mean with alternative approximations only
  if important transferred parameters show strong skewness or multimodality.
  Design `parametric_sensitivity/DESIGN.md` sha256
  `cb82813864ea77e95e03ee1aebdf89aa6f4aa170bde1142fd9cda77afbc62d99` (sidecar
  `9751716d7ad66c0f99f7ac8b40613812abe5dfea2ccf1c84a6e062a6f281d32d`),
  committed before any shape statistic and confirmed by the methodologist with
  no protocol amendment. No new fit/refit, sampler (ADVI/MAP/NUTS), alternative
  approximation, compared model, data fetch, network, GPU/HPC, results-tree
  write, or model/src/config/frozen/protocol edit.
- **Census and accounting.** Retained read-only draws from the T-021 stock
  confirmation tree and T-022 smart-home main tree, cross-checked against the
  sealed `section11/` and `section11_smart_home/` indices and diagnostics:
  26 distinct source draw sets = 24 stocks origins (96 `source_posterior` rows
  = 24 origins x 4 config copies collapsed by recomputed declared-variable
  `source_draws_sha256`; 48 `transferred_prior` rows = 2 transfer configs per
  origin with 24 distinct digests) + 2 smart-home temperature draw sets (18
  `source_posterior` rows over 3 split labels x 3 target seeds x 2 finalist
  configs collapsed to 2 distinct draw sets: `primary` and `origin_apr` share
  one [12 source files, 6 transferred_prior rows], `origin_jul` distinct [6, 3];
  9 transferred_prior rows with exactly 2 distinct digests). Declared
  transferred variables only: stocks `lt_0 - slope` (size 1) + `fs_0 - beta`
  (size 12) = 13 scalars x 24 origins = 312 scalar rows; smart home
  `fs_0 - beta` (size 10) x 2 draw sets = 20 scalar rows; total 332 scalar rows,
  0 dropped (`accounting.csv`; `parameter_shape_summary.csv`;
  `source_inventory.csv`). No raw `.nc`/`.npz`/`.pkl`/draws, units or forecasts
  are committed.
- **Source usability gate** (reused strict thresholds from
  `covariance_comparison/compare.py:52-60`: max R-hat < 1.01, min ESS-bulk/
  ESS-tail > 400, min BFMI > 0.3, 0 divergences, 0 max-tree-depth hits):
  **24/24 stocks sources are under-mixed / 0 usable**, so their shape
  statistics are descriptive-only on retained draws, not posterior
  skewness/multimodality evidence, and do not enter the mechanical trigger
  (`stocks::...` rows in `parameter_shape_summary.csv`/`summary_by_source.csv`;
  `protocol_gaps.csv` G-01: max `|g1|` 0.7753171139848603, max BC
  0.4539101374166998, 0 flagged descriptive rows out of 312). **2/2 distinct
  smart-home temperature sources are well mixed** on these thresholds
  (`primary` = `origin_apr`, `origin_jul` distinct; diagnostics recomputed from
  retained draws with `fit_info_sha256=null`; `protocol_gaps.csv` G-05) and are
  the 2 evidence-eligible sources (20 scalar cells).
- **Pre-registered statistics and rule.** Unitless adjusted Fisher-Pearson
  skewness `g1 = sqrt(n(n-1))/(n-2) * m3 / m2^(3/2)` (strong skewness
  `|g1| >= 1.0`), bias-corrected Fisher excess kurtosis
  `g2 = ((n-1)/((n-2)(n-3))) * ((n+1)(m4/m2^2 - 3) + 6)`, and Sarle bimodality
  coefficient `BC = (g1^2 + 1)/(g2 + 3)` (`BC >= 5/9`; a moment-based heuristic,
  not a multimodality test and not calibrated for these posteriors). Guards:
  n<3/n<4 -> `insufficient_n`, zero variance -> `zero_variance`, non-finite ->
  `nonfinite`, `g2+3<=0` -> `nonpositive_denominator`. Every declared scalar
  coordinate enters its per-source rule with no selection/re-weighting and no
  cross-source pooling; `source_flagged` iff any declared scalar flagged.
  Mechanical mapping: no eligible sources or any undefined eligible scalar ->
  `inconclusive`; any eligible source flagged -> `sensitivity_required`;
  otherwise `sensitivity_not_required`. Under-mixed stocks sources never enter
  the trigger.
- **Mechanical outcome.** `sensitivity_decision.json` returns
  `decision="sensitivity_not_required"` (`no_fit=true`,
  `no_alternative_approximation_run=true`, `model_change_applied=false`,
  `protocol_amendment=false`, `smallest_decision=null`): 0/20 declared scalar
  cells flagged in the 2 evidence-eligible smart-home sources (max `|g1|`
  `0.11867723101905048`, max BC `0.3614820891903374`, 0 undefined; 0/24
  descriptive-only stocks sources flagged). No alternative approximation or
  compared model was run; moment matching is not validated and future
  sensitivity need is not ruled out.
- **Limits / exact residual.** The decision is scoped to the 2 usable
  smart-home temperature draw sets (same temperature model, seed 42,
  overlapping context windows; not independent studies or populations); 24/24
  stocks sources are under-mixed, so stock shape statistics are
  descriptive-only with no posterior-validity or absence-of-skewness claim;
  inspection is marginal-only (joint dependence/joint multimodality/covariance
  not tested); shape point estimates use autocorrelated MCMC draws with no
  uncertainty intervals; Sarle BC is a heuristic; one frozen source panel
  only; no cross-source pooling; no covariance/joint-vs-marginal
  (T-034 `no_empirical_claim`), calibration/coverage/CRPS/PIT/sharpness/
  interval-validity, seasonal-potential (§3.14), accuracy, significance,
  causal, selection, ranking, re-scoring, seed-distribution, section-11,
  new-confirmation or paper/CLAIMS.json claim (`protocol_gaps.csv`;
  `sensitivity_decision.json` non_claims/residual_risk). Retained source draws
  are machine-local/gitignored; clean-clone verification is limited to
  committed index hashes, tables, frozen inputs and the fixed point, and a
  coordinated rewrite of all tables + MANIFEST + README + SHA256SUMS has the
  documented fixed-point ceiling. Bundle `parametric_sensitivity/` at
  `MANIFEST.json` sha256
  `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb`
  (`source_inventory.csv` 26 rows, `parameter_shape_summary.csv` 332 rows,
  `summary_by_source.csv` 26 rows, `accounting.csv` 4 rows, `failures.csv`
  header-only, `SHA256SUMS` 11 entries; reproduce commands in the bundle
  README).

### 3.16 Calibration and uncertainty analysis (P2-1, T-037)

- **What it is.** The pre-registered stored-artifact calibration/UQ analysis
  (`fixed_case_studies/calibration/DESIGN.md` sha256
  `875c1dfbd3f39b3fa9b2a422e43fece627cabc4d0475e6b171eac06ff83dead8`, sidecar
  `89ccff147f9cec2510a8cf4c68fcd29d4478780a250309908d63788e6c52dca6`;
  methodologist-confirmed before any statistic with no protocol amendment) is
  implemented by `fixed_case_studies/stocks/16_calibration.py` (tests
  `tests/test_calibration.py`, stage label `calibration`, analysis id
  `calibration_analysis`). Committed thin bundle:
  `fixed_case_studies/calibration/`, **MANIFEST.json sha256
  `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e`** (`SHA256SUMS` 18 entries covering all 19 bundle files except itself). No new fit/sampler/refit, no
  alternative approximation, no data fetch/network/GPU/HPC, no results-tree
  write, no model/src/config/frozen/protocol/paper edit.
- **Census and accounting.** 124 predictive payload cells / 248
  predictive+per-horizon files = 96 stocks section11 (24 frozen origins × 4
  configs, MAP) + 18 smart-home section11_smart_home (2 configs × 3 splits ×
  3 seeds, MAP) + 10 posterior_predictive cells (4 stocks at origin
  `2023-01-01` seeds 42/43/44/45 + 6 smart-home seed 42) = 116 canonical
  distinct sets after 8 `origin_apr` duplicates (`primary == origin_apr`
  byte-identical, deduped out of aggregates); every input sha256 verified
  against its sealed index/MANIFEST record; 0 silent drops
  (`calibration/cells.csv` 124 rows, `calibration/accounting.csv` 140 rows,
  `calibration/failures.csv` header-only).
- **Artifact-class separation (sealed non-claim resolution).** Only the 10
  `posterior_predictive` / `vi_meanfield` / `usable_for_interval_scores=true`
  / `includes_observation_noise=true` cells (8 canonical sets; mean-field
  diagonal ADVI, 200 draws, n=2000 iterations, 10-cell partial panel) are
  scored with proper probabilistic scores. The 114 MAP
  `map_residual_heuristic` / `map_point` / `usable_for_interval_scores=false`
  cells (96+18) are **not** scored — neither probabilistically nor as a
  heuristic-only diagnostic — per the sealed section11/section11_smart_home
  non-claims; they are accounted with status
  `accounted_not_scored_artifact_class`, and the gap that delivered
  MAP-heuristic interval calibration cannot be validated without new
  posterior-predictive/NUTS target fits is recorded in
  `calibration/protocol_gaps.csv` (`map_heuristic_non_scoring_resolution`,
  `map_heuristic_interval_calibration`).
- **Convergence caveat (audit P-001).** The 10 Class A cells are a
  fixed-budget 2000-iteration mean-field ADVI approximation whose convergence
  is not established (the ELBO has not settled and the posterior-mean
  Relative MAE is far above the MAP medians). Their near-one coverage is an
  artifact of extremely wide pre-convergence intervals, so the calibration
  summary is a descriptive stored-artifact diagnostic, not model-calibration
  evidence; no calibrated-interval validity claim is made.
- **Pre-registered results (descriptive, dependent points, no pass/fail
  trigger).** All 10 Class A cells computed (477,512 evaluation rows; 0
  excluded; 0 CRPS undefined; 0 log-score undefined). Coverage at nominal
  0.95 over all horizons (`calibration/coverage_summary.csv`): stocks
  `seasonal_reg_on` 0.8450338983050848 (`overconfidence_delta` 0.10496610169491516),
  `no_transfer` 0.9999830508474576, `transfer_only` 1.0, `target_only` 1.0;
  smart-home `primary` `main` 0.9230769230769231 / `no_transfer`
  0.9605769230769231, `origin_jul` both 1.0. Across all `horizon_bin` rows,
  proper CRPS means (`calibration/crps_summary.csv`) range from
  0.3199697817206159 to 44496.535826306266 (stored scaled units, not
  comparable across studies; the `horizon_bin=all` rows span
  0.3296414488586426 to 15721.553894488055); log scores
  (`calibration/log_score_summary.csv`, conditional on the `f(y)>=1e-12`
  density guard) range across all `horizon_bin` rows from -13.70058393215029
  to -0.3151708130815404 (all-horizon rows -11.5155832578004 to
  -0.3647564283137664); PIT histograms are in `calibration/pit_summary.csv`
  (descriptive only: no p-value, uniformity or calibrated-validity claim).
  `calibration/sharpness_summary.csv` (152 rows) and
  `calibration/horizon_calibration.csv` (1,858 daily/level rows) carry the
  width and horizon breakdowns; `calibration/target_calibration.csv` (1,904
  per-target rows) carries the per-series breakdown with the `MIN_N_POINTS=10`
  small-n guard.
- **Transfer / overconfidence.** `calibration/transfer_contrast.csv` pairs the
  frozen `FINALIST_PAIRS` (`seasonal_reg_on` vs `no_transfer`,
  `transfer_only` vs `target_only`) at the stored stocks origin and
  `main` vs `no_transfer` on the two canonical smart-home splits; paired
  per-series differences with `MIN_PAIRED_UNITS=2`, explicitly between frozen
  config pairs (differing target seeds, active `fs_loss_factor`/`lt_loss_factor`
  and 0/24-usable cached sources), not a pure prior-only/seed-controlled
  contrast. Coverage difference means: stocks `seasonal_reg_on` −
  `no_transfer` -0.15494915254237288 (paired overconfidence difference
  +0.15494915254237288, 472 paired series), `transfer_only` − `target_only`
  0.0, smart-home `primary` `main` − `no_transfer` -0.0375 (4 paired series),
  `origin_jul` 0.0. Description only — no significance/CI/multiplicity claim.
- **Negative-transfer uncertainty.** `calibration/negative_transfer_uncertainty.csv`
  reports the committed paired-confirmation strata (`diff_rel_mae > 0`
  negative vs `<=0` non-negative) for both pairs and, at the single stored
  origin `2023-01-01`, pools ADVI class-A points by the frozen MAP outcome
  stratum (mixed provenance, post-hoc): `seasonal_reg_on` negative vs
  non-negative coverage delta +0.0751659324522761 (18 vs 454 series);
  `transfer_only` delta 0.0 (322 vs 150 series); 0 unmatched series. The
  other 23 origins have no posterior-predictive draws -> protocol gap
  (`negative_transfer_other_origins`).
- **Seed and source-approximation sensitivity.**
  `calibration/seed_source_sensitivity.csv` (127 rows): T-030 committed
  repeated-seed summaries show max across-seed ranges 0.0 (stocks and
  smart-home MAP panels; determinism/plumbing, not a seed distribution or
  uncertainty estimate; no interval seed replicates); the interval-level
  source-approximation sensitivity (joint vs marginal transferred prior) is
  an explicit gap because no marginal posterior-predictive draws exist, with
  the T-034 `covariance_evaluation` MAP point-accuracy evidence
  (`no_empirical_claim`, 0/24 usable sources) reported separately and never
  as interval/coverage/CRPS evidence (`source_approximation_interval`).
- **Protocol gaps and non-claims.** `calibration/protocol_gaps.csv` contains
  all 13 pinned `gap_id`s (MAP-heuristic non-scoring resolution and
  unvalidated calibration, category 3 absent, category 6 absent / 0-of-24
  usable NUTS sources, 10-cell partial ADVI panel / 23-of-24 origins and
  2-of-3 seeds MAP-only, mean-field diagonal ADVI with no ELBO convergence
  trace, no NUTS target posterior, `primary==origin_apr` duplicate, interval
  seed replicates, other-origin negative-transfer analysis,
  source-approximation interval, calibration scope, no paper/CLAIMS edit).
  Descriptive only; no calibrated-interval validity claim beyond — or even
  for — the computed panel, no full-panel/NUTS-posterior/covariance/
  joint-vs-marginal/accuracy/significance/causal/selection/ranking/
  re-scoring/new-confirmation/paper claim; smart home is
  retrospective/illustrative. Reproduce/verify commands are in
  `calibration/README.md` (`--preflight`, `--plan`, `--build`/`--collect`,
  `--check`); `--check` recomputes every table byte-identically from the
  read-only retained inputs and verifies the fixed point (a clean clone is
  limited to committed index hashes, tables and the fixed point).

### 3.17 P2-3 manuscript-evidence refresh (T-038, WORK half)

- **What it is.** `fixed_case_studies/p2_3_evidence/` is the WORK-executable
  P2-3 evidence refresh over the nine post-T-026 sealed bundles
  (`posterior_predictive`, `calibration`, `four_arm`, `negative_transfer`,
  `negative_control`, `repeated_seeds`, `covariance_evaluation`,
  `seasonal_diagnostics`, `parametric_sensitivity`) plus `PROVENANCE.md`,
  `historical_provenance` and the T-028 anchors. It is pure offline,
  deterministic and fit-free (zero fits/experiments, no results-tree read or
  write, no `paper/**` write). Package `MANIFEST.json` sha256
  `1d26df3e4443002e1ce3997523dce99c374fb8da16b2f866e695f031615aad33`
  (`fixed_case_studies/p2_3_evidence/MANIFEST.json`); `SHA256SUMS` records
  repo-root-relative paths and covers every package file except itself
  (`sha256sum -c fixed_case_studies/p2_3_evidence/SHA256SUMS`).
- **Outputs.** Nine generated main tables (`generated/main/`):
  `table_posterior_predictive.tex` (PROTOCOL §11 categories, partial 10-cell
  mean-field ADVI panel), `table_calibration.tex` (T-037 descriptive
  calibration; 124 cells / 248 files, 10 ADVI cells / 8 canonical sets scored,
  114 MAP cells not scored, 13 protocol gaps), `table_four_arm.tex` (T-033
  post-hoc development-only four-arm with non-factorial confounds),
  `table_negative_transfer.tex` (T-032 pairs and outcome-blind regimes),
  `table_negative_control.tex` (T-029 S&P-overlap negative control, 48 cells /
  288 units per arm), `table_repeated_seeds.tex` (T-030; zero range = MAP
  determinism/plumbing), `table_covariance_evaluation.tex` (T-034 selected
  `no_empirical_claim`, 0/24 usable sources), `table_seasonal_diagnostics.tex`
  (T-035 `smoothing_not_required`, cap-active boundary row, 34 cap-inactive
  NUTS rows, no cap-active real-target NUTS fit), and
  `table_parametric_sensitivity.tex` (T-036 `sensitivity_not_required` on 2
  eligible sources, 0/24 stock sources usable descriptive-only). Also
  `generated/claims_draft_p2_3.json` (`vangja-claims/1`, 371 claims / 371
  printed table decimals, ids prefixed `p2_3/`) and `generated/gaps.csv`
  (2 visible blank case-count gaps). Every table names its committed ceiling
  and cannot-support limits; see the package README mapping table.
- **Commands.** `uv run python fixed_case_studies/p2_3_evidence/build.py`
  (default `generated/`), `--check` (re-derives every decimal from full
  precision, verifies every bundle `MANIFEST.json` sha, the recorded per-file
  shas, the table-decimal/claim set equality and the `MANIFEST.json` +
  `SHA256SUMS` fixed point), `--json`, `--freeze-manifest`, and
  `tests/test_p2_3_evidence.py`. `--check` is green at the committed head; the
  script is import-safe and reuses the T-026 `paper_tables.build` helpers
  without editing that package.
- **Disclosures and handoff.** `fixed_case_studies/p2_3_evidence/DISCLOSURES.md`
  refreshes the six B-05 disclosures with artifact paths + recomputed manifest
  shas and a P2-3 action-item evidence checklist; it supersedes the T-026
  `paper_tables/DISCLOSURES.md` prose for P2-3 while T-026/T-027 remain
  historical bundles. **P2-3, B-05 and B-06 are NOT complete**: `paper/**` is
  guard-denied in WORK, so the PAPER session must still edit and build both
  manuscripts and merge `claims_draft_p2_3.json` into `paper/CLAIMS.json`.

### 3.18 P2-4 scaling-transform sensitivity and scope decisions (T-039)

- **What it is.** `fixed_case_studies/scaling_sensitivity/` is a post-hoc
  descriptive sensitivity of the frozen stocks confirmation panel to one
  pre-registered alternative scaling arm, `moment_maxabs_aligned` (transform
  version 1), on the frozen 24 confirmation origins x 4 frozen
  `CONFIRMATION_CONFIGS` = 96 MAP target cells. Pre-registered design
  `fixed_case_studies/scaling_sensitivity/DESIGN.md` sha256
  `1c491d513b635f52eaed8d00b915b834dcb1a37cfd098609a46e7c9a0fbc100a`
  (`DESIGN.sha256`), committed before any fit and confirmed by the
  methodologist with **no protocol amendment**; bundle `MANIFEST.json`
  sha256
  `e97cceb29991c1b8bdceaeaabd7360a91483b87cdb8bf39776c26eba94831512`,
  fit-run commit `124ca993dc3292532794d26406e5183d5537c5a0`, base
  `a50a358ff25a886e2e7d96f4ec90de1365b620df`. Stage
  `fixed_case_studies/stocks/17_scaling_sensitivity.py`
  (`--preflight|--plan|--run --resume|--collect|--check`; no selection,
  ranking, re-scoring, confirmation stage or data fetch).
- **What ran.** The 96 alternative cells reuse the frozen loader, configs,
  origins, horizon 365, window 91, `min_train_obs` 50, target seeds
  `seed_for(oi,ci)`, `scaler="maxabs"`, `scale_mode="complete"`, model
  construction, metric/exclusions and the 24 cached `^GSPC` NUTS source
  triples read-only (72 files byte-identical pre/post, fit_info matches
  `confirmation/MANIFEST.json` 24/24, no source or confirmation-cell refit).
  Only stage 1 of the scaling chain changes: training-only moment alignment
  `u_i = M_S + D_S*(y_i - mu_i)/sigma_i` replaces the frozen
  `runner.rescale_dataset` min/max range map. The target's complete-maxabs
  normalization is `K = max|u|` (normalized target `u_i/K`) while the source
  is normalized by `B_S = max|S|` (`S/B_S`); the expected per-origin
  prior-scale factor `B_S/K` is 0.669047-0.908810 (recorded, not corrected).
  The frozen comparator is the 96 frozen confirmation `units_*.csv` read-only
  from the T-021 tree, cell-by-cell sha256 verified
  against `confirmation/cells.csv` (96/96). Alternative artifacts live only
  under the separate gitignored results tree
  `fixed_case_studies/stocks/results/scaling_sensitivity/`.
- **Observed descriptive results (no inferential claim; recomputable from the
  committed tables at bundle MANIFEST sha256 `e97cceb2...`).** All 96/96
  planned cells completed with 0 failures and 0 exclusions
  (`accounting.csv`, header-only `failures.csv`), 45,684 paired units per arm
  (every unit present in both arms; the frozen 37 missing tickers are
  recorded availability outcomes, never dropped). Pooled paired Relative MAE
  difference (alternative minus frozen; positive = alternative worse;
  `paired_summary.csv` `scope=pooled`, `paired_summary.json`): median
  +0.213378, mean +0.436939, Q1-Q3 -0.020675 to 0.721159, prop(diff<0)
  0.270686, sign_agreement True; arm pooled medians frozen 1.860132 vs
  alternative 2.231416 (`arm_summary.csv`). Per-config paired medians
  (`paired_summary.csv`, secondary, no row selection): `seasonal_reg_on`
  +0.183337, `no_transfer` +0.365500, `transfer_only` +0.000934 (sign
  agreement False), `target_only` +0.414329. `cells.csv` has 96 rows,
  `arm_summary.csv` 10 arm x scope rows, `per_origin_summary.csv` 24 rows
  (secondary).
- **P2-4 scope decisions (`scope_decisions.csv`, all three sub-items).**
  `scaling_transform`: **run** - this alternative arm. `returns_based_subset`:
  **deferred** - PLAN P2-4 (`Vangja-project/REVIEW/PLAN.md:350-355`) calls it
  optional and PROTOCOL §2.3 (`Vangja-project/REVIEW/PROTOCOL.md:55-66`,
  quote `:56-57`) says switching fully to returns is a different study and
  not required; no returns cell was run. `leave_one_stock_out_indices`:
  **infeasible** - PROTOCOL §2.4 (`Vangja-project/REVIEW/PROTOCOL.md:68-75`)
  requires reliable historical weights/constituents; the repository has only
  frozen membership/availability
  (`fixed_case_studies/stocks/provenance/availability_48.csv`, per-origin
  universe files) and the explicitly approximate, not-point-in-time 12-stock
  `HIGH_WEIGHT_STOCKS` proxy (`fixed_case_studies/stocks/config.py:41-45`,
  README §3.6), with no point-in-time weights dataset; no weights or indices
  were fabricated. P2-4 closure is reported only as these pre-registered
  scope decisions and is never overstated.
- **Limits and non-claims.** Post-hoc descriptive only; the 96 cells / 45,684
  units are dependent (repeated target series over 24 overlapping 365-day
  origins and four configs sharing cached sources), so there is no
  significance test, CI, bootstrap, multiplicity adjustment, standard error or
  causal claim. No confirmation/new-confirmation, re-scoring, accuracy,
  selection, ranking, calibration, coverage, CRPS, PIT, sharpness,
  covariance/joint-transfer, seed-distribution/uncertainty, §11
  posterior-predictive, seasonal-potential, negative-transfer,
  negative-control, parametric-sensitivity, returns-subset,
  leave-one-stock-out or `paper/**`/`CLAIMS.json` claim; frozen confirmation
  numbers are unchanged. The cached `^GSPC` sources are under-mixed per the
  sealed confirmation manifest (`source_fits`) and are reused identically in
  both arms (no source-posterior, posterior-validity, transfer-strength or
  covariance claim), and the alternative arm carries the disclosed `B_S/K`
  prior-scale factor. P2-3/B-05/B-06 remain incomplete until PAPER. Thin
  bundle only (no raw units, forecasts, manifests, source pickles or other
  raw payloads committed); fixed point is `MANIFEST.json` + `SHA256SUMS`
  (a coordinated rewrite of tables+MANIFEST+README+SHA256SUMS has the
  disclosed fixed-point ceiling). `--check` is green at the committed head,
  verifies DESIGN sha, input hashes, accounting/counts, deterministic
  byte-identical table recomputation from the machine-local results tree when
  present (a clean clone cannot re-hash gitignored payloads) and exits
  non-zero naming the row/cell on tamper/mismatch; two `--collect` runs are
  byte-identical; tests are `tests/test_scaling_sensitivity.py`.

---


### 3.19 Audit triage: post-freeze code fixes and residual limits (T-039)

The human-ordered audit triage (D-065) triaged all 33 S0/S1 finder records in
`AUDIT_TRIAGE.md` at the repository root and fixed the confirmed code/docs
issues with regression tests. The committed frozen result payloads were not
refitted; only the hash/pin refreshes disclosed under **Disclosed bundle
refreshes** below were re-sealed, so the following frozen numbers remain as
originally produced and are qualified in the paper and here:

- **Package fixes:** partial pooling without transfer now samples a free
  shared slope and changepoint location (S-001); individual pooling with
  `prior_from_idata` now uses independent marginal priors with the source
  posterior scale instead of adding extra noise to the shared MVN draw (S-002);
  the left-side trend-transfer potential now uses the end-of-history slope
  including changepoint deltas (S-003); `predict_uncertainty` adds observation
  noise to MCMC/VI intervals (P-002); `ts_cv` posterior-predictive CRPS now
  aligns series/truth in the same scaled units and adds observation noise
  (P-004); the two-way block bootstrap preserves resample multiplicities
  (I-001); baseline failures/fallbacks are recorded per series and counted
  (I-003/E-003); the stocks forecast grid covers the full split window for
  non-trading-day origins and `unit_metrics` rejects missing test dates
  (D-001/M-003); the smart-home split honors `train_start` and selection is
  restricted to pre-test windows (M-001/M-002/D-002/E-001/E-002). The
  PROTOCOL §11 transferred-prior writer fails closed for individual-pooling
  `prior_from_idata` cells instead of labelling the joint covariance as the
  prior used. **Residual:** the left-side (`delta_side="left"`) parametric and
  individual-marginal transfer branches still centre the base slope prior on
  end-of-history moments while also using the raw delta prior mean
  (double-counting `sum(delta)`); frozen/study models all use
  `delta_side="right"` and are unaffected, and only the left-side
  regularisation potential is claimed as corrected.
- **Frozen-result residuals:** the frozen `no_transfer` and `transfer_only`
  confirmation arms (and contrasts involving them, plus the four-arm
  context-group cell) were produced by the pre-fix S-001/S-002 code and were
  not refitted; the frozen smart-home `origin_jul` split used 182 days and the
  frozen smart-home selection read test-horizon observations; the frozen
  stocks forecast grid dropped trailing days at a few origins; the frozen
  paired intervals used the collapsing bootstrap; the frozen baseline rows
  have no fallback counts; and the 10-cell mean-field ADVI calibration panel
  is unconverged and descriptive only.
- **Docs/literature fixes:** the JSS example registry and stale manifest hashes
  were refreshed; the Bayesian-workflow notebook checklist now reports the
  stored convergence failures honestly; the smart-home notebook and historical
  scripts/README relabel Vangja configurations as Prophet-like / TimeSeers-like
  (not the official packages); literature and TimeSeers-pooling statements in
  both manuscripts were corrected; the Fourier partial-pooling scale prior is
  documented as HalfNormal in code/manuscripts rather than HalfCauchy; the
  `artifacts-complete` harness gate resolves cited-bundle `SHA256SUMS` targets
  repo-root-first then bundle-dir (fail closed) with a node regression test,
  and regression tests cover all five S-002 components plus the JSS
  local-manuscript hash guard.
- **Disclosed bundle refreshes:** `historical_provenance` stable outputs and
  manifest were re-derived after the `common.py`/smart-home code fixes
  (discrepancy category counts and comparison verdicts unchanged), the
  root `PROVENANCE.md` hashes were refreshed, and `p2_3_evidence` was
  re-pinned/re-frozen to track those input hashes (its generated tables and
  claims are unchanged). `examples/jss/**` and
  `fixed_case_studies/jss_paper/{MANIFEST.json,SHA256SUMS}` were re-frozen for
  the refreshed example-registry/manuscript hash pins (generated tables and
  50 JSS claims unchanged), and the sealed-bundle pins in
  `fixed_case_studies/stocks/17_scaling_sensitivity.py` were updated for the
  refreshed `historical_provenance`/`p2_3_evidence` manifests (the scaling
  bundle itself is unchanged). The re-audit bundle was resealed at the code
  commit because `fixed_case_studies/README.md` is in its citation set; status
  counts and dispositions are unchanged.
- **Environment/guard residuals:** the main checkout's gitignored stocks data
  tree is partial (388 files) versus the frozen 614-file tree and the
  388-vs-614 data-dependent bundle tests fail in this checkout only; the
  frozen protocol sidecar `CONFIRMATION_ORIGINS.sha256` is a bare digest (the
  gate resolves it to the CSV, standard `sha256sum -c` does not); the
  parametric-sensitivity manifest retains host-absolute roots (its check now
  normalizes them); and the sealed confirmation manifest has no
  `repro_command`/numeric block, so the reproduce-headline audit gate cannot
  re-execute headline claims from the bundle alone.

## 4. Frozen configurations and why (the a priori choices)

### 4.1 Stocks (`stocks/config.py`)

Data: context window 1460 calendar days (`^GSPC`); target window 91 calendar
days (≈63 trading days); horizon 365 calendar days (≈252 trading days).

| Parameter | Value | Why |
|---|---|---|
| `n_changepoints` | 25 | the Prophet default; unchanged |
| `delta_side` | `"right"` | slope parameter = end-of-history slope, the quantity that extrapolation continues from (P0-5) |
| `slope_sd`/`intercept_sd` | 5 | the Prophet defaults (the retrospective grid had a single value 5 for slopes) |
| `beta_sd` (seasonality) | 5 | middle of the retrospective grid {1,5,10}; the default-5 keeps the weakly informative scale |
| `lt pool` | partial, shrinkage 100 | hierarchical strength across stocks; 100 is the paper's stated setting |
| `fs pool` | partial, shrinkage 100 | same hierarchical structure as the trend (the retrospective "best" of 10000 was test-selected and is *not* frozen; it is run as the `tight_fs_shrinkage` ablation instead) |
| yearly order | 6, weekly order 3 | the original runner's structure |
| transfer | `prior_from_idata` (joint MVN) | the method whose covariance properties this paper is about; NUTS-fitted source on confirmation |
| `lt_loss_factor` | 1 | trend regularisation on, as in the paper's described configuration |
| `fs_loss_factor` | 0 for the `main` ablation; **1** for the frozen `seasonal_reg_on` configuration | the `main` row describes the ablation the cap was enabled from; the transferred prior itself constrains amplitude, and the frozen selected/primary configuration (`seasonal_reg_on`, T-012/D-012) additionally applies the seasonal amplitude cap at 1.0 |
| uniform constant | off | stocks do not share a sign-flippable seasonal shape |
| scaler | maxabs; scale_mode complete; σ individual | inherited from the original study (each stock keeps its own noise) |
| no calendar interpolation | — | F-9 |

### 4.2 Smart home (`smart_home/config.py`)

Data: appliances Furnace 1/2, Fridge, Wine cellar (daily kW); Boston
temperature context from 2013-01-01 up to each origin's training end.

| Parameter | Value | Why |
|---|---|---|
| trend | `FlatTrend(0.5, 0.1)` individual | energy use hovers around a stable mean; the level is well identified from 91 days, and the Bayesian selection chose the smallest grid value 0.1 (PSIS-LOO on ADVI + NUTS verification; the historical leave-future-out CRPS cross-check used a pre-fix units/alignment/noise implementation and is not relied on — audit P-004; see `smart_home/best_hyperparams.md` §3) |
| yearly | FS(365.25, 5), `beta_sd=0.25`, partial, shrinkage 1 | order 5 is **required by the transfer design** (the temperature context model's order; the `prior_from_idata` dimension is tied to the source order) and the NUTS verification shows no cost vs order 3; `beta_sd=0.25` is the PSIS-LOO winner (>1 dse) with the PPC caveat disclosed (§4.1) |
| weekly | FS(7, 2), partial, shrinkage 1 | household-specific and **not transferred**, so a free choice: NUTS verification prefers 2 over the frozen 3 and it is the parsimonious option; the historical leave-future-out CRPS cross-check used a pre-fix implementation and is not relied on (audit P-004) (§4.2) |
| uniform constant | on, `[-1,1]`, shrinkage 1 | sign-flipping seasonal factor (heating vs cooling appliances); its effect is probed by the `uniform_constant_off` ablation |
| transfer | `prior_from_idata` on the yearly seasonality only | temperature informs the yearly shape; weekly patterns are household-specific |
| `loss_factor` | 0 | the amplitude cap is probed in the `regularised` ablation |
| scaler | minmax, individual scaling, σ individual | inherited from the original runner |

These choices are defensible a priori and match the modelling narrative of
the paper. The prior scales (`intercept_sd`, `beta_sd`) and the weekly order
were then **re-selected by the Bayesian workflow on training windows only**
(`02_select_hyperparams.py`; evidence and defence in
`smart_home/best_hyperparams.md`) and frozen deliberately into
`smart_home/config.py`; the yearly order is fixed at 5 by the transfer
dimension. If any of them is wrong, the ablations will show it — and that is
exactly the point of running a few targeted ablations instead of a grid.

---

## 5. How to run

Setup (same environment as the rest of the repo):

```bash
uv sync --extra test --extra datasets
# the classical baselines additionally need statsmodels:
uv sync --extra reproducibility
```

### 5.1 Stocks

```bash
# 1. Fetch universe + data (network; writes data/ with SHA-256 sidecars)
python fixed_case_studies/stocks/01_fetch_data.py

# 2. Retrospective development runs (24 origins x 8 configs; ADVI source)
python fixed_case_studies/stocks/02_run_development.py

# 3. Confirmation runs (24 frozen origins; NUTS source; hash-verified
#    origins). The script default is one configuration (SELECTED_CONFIG);
#    the G-009/D-012 approved run (T-012) scores the four configs of the two
#    pre-registered pairs = 24 x 4 = 96 cells:
python fixed_case_studies/stocks/03_run_confirmation.py --confirmation-approved \
  --configs seasonal_reg_on no_transfer transfer_only target_only

# 4. Classical baselines (persistence, drift, seasonal naive, ARIMA,
#    Holt-Winters) on the same dev + confirmation origins; trading days
#    only, no interpolation. --max-stocks N for a screening subset.
python fixed_case_studies/stocks/04_run_baselines.py --stage development

# 5. Aggregates (vangja arms + baselines), tables, block-bootstrap paired
#    comparison
python fixed_case_studies/stocks/05_report.py
python fixed_case_studies/leaderboard.py

# 6. Negative-control sensitivity (T-029): 48 cells = 24 frozen confirmation
#    origins x 2 arms (GC=F vs ^GSPC context) on the frozen high-weight subset;
#    resumable with per-arm isolated source caches; run `uv run python
#    fixed_case_studies/stocks/05_run_ablations.py --run --resume`, then
#    `--collect` and `--check` (see the bundle README for the commands).
```

Script names corrected by **T-011 (B-04a)**: this list previously named
`02_select_hyperparams.py` ... `09_report.py`, none of which exist. The
stock hyperparameter selection is `fixed_case_studies/prior_selection/run.py
--study stocks` (NUTS verification is on by default; `--no-verify` skips it
— see §5.3); the remaining targeted analyses are separate stages
`fixed_case_studies/stocks/13_covariance_comparison.py` (§3.9) and
`fixed_case_studies/stocks/16_calibration.py` (§3.16); `combined` is the
four-arm descriptive ablation of §3.13 implemented by `12_four_arm.py`. The
negative-control
sensitivity of §3.6 is implemented by
`fixed_case_studies/stocks/05_run_ablations.py` (T-029; tests in
`tests/test_run_ablations.py`; committed bundle
`fixed_case_studies/negative_control/` at `MANIFEST.json` sha256
`5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d`; the
bundle README carries the reproduce commands). The repeated-seed robustness
stage (T-030, P1-10) is implemented by
`fixed_case_studies/stocks/09_repeated_seeds.py` (tests in
`tests/test_repeated_seeds.py`; committed bundle
`fixed_case_studies/repeated_seeds/` at `MANIFEST.json` sha256
`f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3`; the
bundle README carries the reproduce commands). It is a separate targeted
analysis like `05_run_ablations.py` and `08_map_multistart.py`: 288 new MAP
target cells = 4 frozen stocks finalists x 24 frozen confirmation origins x 3
`FINALIST_SEEDS`, with the 24 cached `^GSPC` NUTS sources read-only (no source
fit) and the 18 existing smart-home finalist cells reused read-only (no
refit); stage label `seed_robustness`; no selection, ranking or re-scoring and
no `paper/**` or `CLAIMS.json` edit. The posterior-predictive finalist stage
(T-031, P1-4) is implemented by
`fixed_case_studies/stocks/10_posterior_predictive.py` (tests in
`tests/test_posterior_predictive.py`; committed bundle
`fixed_case_studies/posterior_predictive/` at `MANIFEST.json` sha256
`3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476`; the
bundle README carries the reproduce commands). It is a separate targeted
analysis like `05_run_ablations.py`, `08_map_multistart.py` and
`09_repeated_seeds.py`: 10 pre-registered cells = the four frozen stocks
finalists at fixed origin `2023-01-01` (target seeds 42/43/44/45, cached
`^GSPC` NUTS source seed 120042) + the six smart-home finalist grid cells
(`main`/`no_transfer` x `primary`/`origin_apr`/`origin_jul`, seed 42, cached
temperature traces; `primary`/`origin_apr` are the identical frozen split so
six grid cells = four distinct data/config prediction sets), with mean-field
ADVI target inference (n=2000,
samples=200, 200 predictive draws, labelled `posterior_predictive` /
`vi_meanfield`), all 24 cached `^GSPC` source triples and 3 temperature
traces read-only (no source or smart-home refit). It is a separate
`posterior_predictive` panel, never pooled with or substituted for the
confirmation panel; no selection, ranking or re-scoring; no calibration,
covariance or new confirmation claim; §11 categories 1/2/4/5 partial,
3/6 absent (§3.10); no `paper/**` or `CLAIMS.json` edit. The negative-transfer
regime analysis (T-032, P1-6) is implemented by
`fixed_case_studies/stocks/11_negative_transfer.py` (tests in
`tests/test_negative_transfer.py`; committed bundle
`fixed_case_studies/negative_transfer/` at `MANIFEST.json` sha256
`0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3`; the
bundle README carries the reproduce commands). It is a pure offline
deterministic post-hoc descriptive analysis of the committed frozen paired
CSVs/JSONs (the two frozen finalist pairs `seasonal_reg_on` vs `no_transfer`
and `transfer_only` vs `target_only`), `cells.csv`, origins and registry: no
new fit/refit, sampler, data fetch, network, GPU/HPC, results tree, selection,
ranking or re-scoring; three pre-declared outcome-blind regime dimensions
(origin block, coverage stratum, frozen high-weight subgroup) with no
outcome-derived strata or post-hoc thresholds; no significance/CI/multiplicity/
heterogeneity/calibration/covariance/seed/§11/new confirmation claim
(§3.12). The four-arm transfer × hierarchy attribution stage (T-033, P1-5) is
implemented by `fixed_case_studies/stocks/12_four_arm.py` (tests in
`tests/test_four_arm.py`; committed bundle `fixed_case_studies/four_arm/` at
`MANIFEST.json` sha256
`a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1`; the bundle
README carries the reproduce commands). It fits the 24 missing `combined` cells
on the frozen retrospective development origins (MAP targets,
`source_method=advi` reusing the 24 frozen ADVI source triples read-only) and
reuses the 72 frozen arms 1-3 development cells read-only; post-hoc
descriptive analysis only, no confirmation origin, no selection/ranking/
re-scoring, no network/GPU/HPC, no `paper/**` or `CLAIMS.json` edit (§3.13).
The covariance-transfer comparison stage (T-034, P1-3) is implemented by
`fixed_case_studies/stocks/13_covariance_comparison.py` (tests in
`tests/test_covariance_evaluation.py`; committed bundle
`fixed_case_studies/covariance_evaluation/` at `MANIFEST.json` sha256
`3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f`; the bundle
README carries the reproduce commands). It fits the 48 frozen marginal MAP
target cells = 24 frozen confirmation origins × 2 marginal twins
(`seasonal_reg_on_marginal`, `transfer_only_marginal`; `tune_method='parametric'`)
with `save_uncertainty=True`, reusing the 24 cached `^GSPC` NUTS source triples
read-only (no source refit) and the frozen joint comparator payloads read-only
(no joint refit or re-scoring), writing only a separate gitignored results
tree. It reports the pre-declared classification `no_empirical_claim`
("attempted; no source posterior meets the usability gate, so no covariance
evidence exists"; 0/24 usable sources; all four PROTOCOL §8 rows reported with
numbers) and the descriptive point-forecast contrast only (pooled paired median
difference rel-MAE `-0.061600697155400286`, 22,842 paired units; `practical_gain=false`);
no covariance-preservation, calibration, coverage, CRPS, PIT, sharpness,
interval-validity, accuracy, significance, selection, ranking, re-scoring,
causal, seed-distribution, §11 or new confirmation claim; smart-home covariance
is not part of this stock design; no `paper/**` or `CLAIMS.json` edit.
The seasonal-potential diagnostic stage (T-035, P1-8) is implemented by
`fixed_case_studies/stocks/14_seasonal_diagnostics.py` (tests in
`tests/test_seasonal_diagnostics.py`; committed bundle
`fixed_case_studies/seasonal_diagnostics/` at `MANIFEST.json` sha256
`14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238`; the bundle
README carries the reproduce commands). Its single local repair experiment
E-0022 ran the fixed 10-cell mean-field ADVI panel (4 stocks at `2023-01-01`
seeds 42-45 with the cached `^GSPC` NUTS source + 6 smart-home finalist cells
seed 42 with cached temperature traces) under the D-051-repaired pre-registered
sequential settling schedule (initial `pm.fit(n=2000)` + `ADVI.refine(2000)`
blocks up to 30 blocks, stopping at the first block >=2 where the unchanged
`tail_window=200` / `tail_rel_tol=0.05` criterion passes at two consecutive
block endpoints), capturing the full per-iteration ELBO and cap-boundary
statistics on the one cap-active row (`seasonal_reg_on` yearly `fs_0`), plus
sealed NUTS/MAP summaries; all 10 traces settled (4000-8000 iterations, max
final `tail_rel_change` 0.03667414661577293), the cap-active boundary row has
`frac_active=0.0` / `frac_near_boundary=0.0` / `margin_status=ok`, and the
pre-registered repair rule triggered nothing, so the stage records
`smoothing_not_required` with no smoothing applied (`smoothing_applied=false`,
`model_change_applied=false`), preserving the superseded v1
`failure_requires_amendment` bundle in `failure_evidence_v1/`; no
smoothing/model change was applied and no selection, ranking or re-scoring was
performed (§3.14). The parametric-transfer sensitivity inspection (T-036,
  P1-11) is implemented by `fixed_case_studies/stocks/15_parametric_sensitivity.py`
  (tests in `tests/test_parametric_sensitivity.py`; committed bundle
  `fixed_case_studies/parametric_sensitivity/` at `MANIFEST.json` sha256
  `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb`; the
  bundle README carries the reproduce commands). It is a diagnostic-only
  offline inspection of retained source posterior draws (no fit/sampler/
  alternative approximation): 26 distinct source draw sets (24 stock origins x
  4 config copies collapsed + 2 distinct smart-home temperature draw sets over
  3 split labels), 332 declared scalar rows (24 x 13 + 2 x 10, 0 drops), strict
  source usability gate (24/24 stocks under-mixed / 0 usable, their shape
  statistics descriptive-only; 2/2 smart-home draw sets well mixed), and the
  pre-registered skewness `|g1|>=1.0` / Sarle BC `>=5/9` mechanical rule
  returns `sensitivity_not_required` (0/20 evidence-eligible scalar cells
  flagged, max `|g1|` 0.11867723101905048, max BC 0.3614820891903374; no
  alternative approximation/model change; no covariance/calibration/accuracy/
  significance/selection/ranking/re-scoring/section-11/new-confirmation/paper
  claim; §3.15).
The §5.1 code block above stays at the **six pinned commands (G1)**; the
P2-1 calibration/UQ stage `fixed_case_studies/stocks/16_calibration.py`
(`--preflight|--plan|--build|--check`, bundle `calibration/` at MANIFEST
sha256 `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e`) is documented in §3.16 and the bundle README and is not a
new §5.1 command. The P2-3 evidence refresh package
`fixed_case_studies/p2_3_evidence/build.py` (T-038, MANIFEST sha256
`1d26df3e4443002e1ce3997523dce99c374fb8da16b2f866e695f031615aad33`) is
documented in §3.17 and is not a new §5.1 command either. The P2-4
scaling-transform sensitivity stage
`fixed_case_studies/stocks/17_scaling_sensitivity.py` (T-039, bundle MANIFEST
sha256 `e97cceb29991c1b8bdceaeaabd7360a91483b87cdb8bf39776c26eba94831512`) is
documented in §3.18 and the bundle README and is not a new §5.1 command
either. The legacy placeholder names `07_calibration.py` and
`06_covariance_transfer.py` were never created (their stage is now
`16_calibration.py`; §3.9/§3.16); the tail of the old list named
`06_run_ablations.py`, `07_covariance_transfer.py` and `08_calibration.py`.
§6 is the list of manuscript corrections and says nothing about these
scripts.

`01_fetch_data.py` and `04_run_baselines.py` take `--origins`, the two model
scripts take `--origins` / `--configs`, and every model/baseline run
checkpoints (resubmit to continue). `05_report.py` takes no flags;
`leaderboard.py` takes only `--out` (default `PROGRESS.md`). Outputs go to
`fixed_case_studies/stocks/results/` (gitignored).

### 5.2 Smart home

```bash
python fixed_case_studies/smart_home/01_fetch_data.py
python fixed_case_studies/smart_home/02_select_hyperparams.py
python fixed_case_studies/smart_home/03_run_main.py
python fixed_case_studies/smart_home/04_run_baselines.py
python fixed_case_studies/smart_home/05_report.py
```

All outputs are labelled `retrospective`. The hyperparameter selection
(`02_select_hyperparams.py`) runs on training windows only; its chosen
values are then frozen deliberately into `smart_home/config.py` (see
`smart_home/best_hyperparams.md` for the evidence and defence). The
classical baselines (`04_run_baselines.py`) run on the identical frozen
splits and are aggregated by the report together with the vangja arms.

### 5.3 Bayesian hyperparameter selection (both studies)

The Prophet-inherited hyperparameters (`intercept_sd`, `beta_sd`,
`series_order`, `n_changepoints`, `slope_sd`) are set by a **Bayesian
workflow on development training windows only** — no test horizon is ever
used (the old grid selected on test MAPE, REVIEW/FINDINGS.md F-1).  See
`HYPERPARAMETER_SELECTION.md` for the full protocol and the alternative
strategies (leave-future-out CRPS, model averaging, robustness sweeps,
full-Bayes hyperpriors); all of them are implemented in
`fixed_case_studies/hyperparams/`.

```bash
# smart home (4 appliances x 91-day training windows; ~10-20 min screening)
python fixed_case_studies/smart_home/02_select_hyperparams.py
# stocks (3 dev origins x 10 stocks; ~30-60 min screening; NUTS on by default)
python fixed_case_studies/prior_selection/run.py --study stocks [--no-verify]
```

Outputs: the smart-home selection writes the gitignored
`results_hyperparams/*_selection.md` (per-hyperparameter evidence) and
`smart_home_recommendations.json` (chosen value + justification); the stocks
selection writes the gitignored `results_prior_selection/`, and
`prior_selection/finalize.py` commits the appendix-ready
`fixed_case_studies/prior_selection/REPORT.md`.  The
scripts **never modify `config.py`**; freezing a recommendation is a
deliberate step that must update the per-value justification in §4.

### 5.4 HPC

The original SLURM/Singularity scripts in `../case_studies/` can be reused
verbatim — the entry points are the `python fixed_case_studies/...` commands
above. Expected scale: the confirmation stage is the heavy part (per origin:
one NUTS context fit, reused across configs of that origin via the source
cache, plus one MAP target fit per configuration). T-011 (B-04a) corrected
"finalists x 3 seeds" here: `03_run_confirmation.py` draws exactly one
deterministic seed per (origin, config) cell; the smart-home finalists run the
three frozen `FINALIST_SEEDS`, and the stocks finalists' repeated-seed
robustness is the separate local MAP-target `seed_robustness` panel of T-030
(`stocks/09_repeated_seeds.py`, 288 cells; never part of the frozen
confirmation scoring run; §3.10, §5.1). The measured cost of both candidate config sets
is in `fixed_case_studies/confirmation_readiness/READINESS.md`. The approved
set is fixed by D-012 (option 2c): `seasonal_reg_on`, `no_transfer`,
`transfer_only`, `target_only` on the 24 frozen origins = 96 target cells,
plus the 24-origin classical baselines and one NUTS source fit per origin,
shared by that origin's four configs (T-012). The measured cost of this run,
recorded per stage in `fixed_case_studies/confirmation/MANIFEST.json`
(`elapsed_seconds`) and in the bundle's `RESULTS.md`, is: fetch (D-3
prerequisite, 157 new tickers) 910 s + 2 606 s; confirmation 96 cells 5 297 s
(mean 55 s/cell, longest inter-cell gap 123 s); baselines 24 origins 6 972 s;
report 35 s; dashboard 3 s; the whole invocation 12 307 s = 3 h 25 min on the
reference CPU, exit 0, zero failed cells (T-012). The estimates remain in
`confirmation_readiness/READINESS.md`.

### 5.5 What "satisfying the audit" means, concretely

| Audit requirement | Where satisfied |
|---|---|
| no test-horizon selection (F-1) | §3.3 — frozen configuration, no selection anywhere |
| retrospective vs confirmatory split (F-2) | §3.1 — frozen, hash-committed confirmation origins; smart home labelled retrospective |
| context excluded from targets (F-3) | §3.2 — enforced and asserted in report scripts |
| fixed transfer machinery (F-4…F-7) | `src/` fixes + `tests/test_regularization.py` |
| trading-day modelling (F-9) | §3.6 + `load_stock_data` fix + tests |
| seeds/target_accept/NUTS dispatch (F-11) | §3.11 + `fit()` fix + tests |
| Relative MAE primary metric (F-13) | §3.2 + `utils.relative_mae` + tests |
| honest baselines (F-14) | §3.4, §3.5 — relabelled arms; no Prophet claim |
| calibrated uncertainty (F-15) | §3.10 + §3.16 + `posterior_predictive/` (mean-field ADVI 10-cell partial §11 bundle, MANIFEST sha256 `3238524c...`) + `calibration/` (MANIFEST sha256 `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e`; T-037 P2-1 stored-artifact analysis: 124 cells / 248 files accounted, 10 ADVI cells / 8 canonical sets scored descriptively for coverage/sharpness/CRPS/log score/PIT/horizon/target/transfer/overconfidence/negative-transfer/seed/source-gap, 114 MAP-heuristic cells accounted but not scored, 13 protocol gaps, 0 silent drops; descriptive only, no full-panel/NUTS/calibrated-interval validity/covariance claim; stage `stocks/16_calibration.py` + `tests/test_calibration.py`; legacy `07_calibration.py` placeholder replaced) |
| posterior-predictive finalists (P1-4) | §3.10 + `posterior_predictive/` (MANIFEST sha256 `3238524c...`; 10/10 grid cells = 4 stocks at `2023-01-01` + 6 smart-home seed 42, the latter four distinct data/config prediction sets; categories 1/2/4/5 partial, 3/6 absent; mean-field ADVI, no convergence/covariance claim) + §3.16 calibration analysis of this partial panel (no full-panel or calibrated-interval validity claim) |
| negative-transfer regimes (P1-6) | §3.12 + `negative_transfer/` (MANIFEST sha256 `0b24a4cc...`; post-hoc descriptive analysis of the two frozen finalist pairs from committed paired CSVs, 11,421 units/pair, 0 exclusions/drops, rates 0.089572 / 0.793976, three pre-declared outcome-blind regime dimensions; no significance/CI/heterogeneity/calibration/covariance/seed/§11/new confirmation claim; dependence-aware inference remains P1-7) |
| transfer vs hierarchy attribution (F-16) | §3.4 + §3.13 + `four_arm/` (MANIFEST sha256 `a08e3946...`; post-hoc descriptive four-arm ablation on 24 retrospective development origins: 24 new `combined` MAP cells + 72 frozen arms 1-3 reused read-only, 8,925 units/arm, 0 exclusions/failures, medians target_only 1.304893 / transfer_only 1.225978 / context_group 4.424018 / combined 1.251452; non-factorial frozen config disclosed, descriptive contrasts only, no significance/CI/causal/confirmation/selection/ranking/re-scoring/seed/§11/paper claim) |
| four-arm attribution stage (P1-5) | §3.13 + `stocks/12_four_arm.py` + tests/test_four_arm.py |
| covariance evidence (F-8) | §3.9 + `covariance_evaluation/` (MANIFEST sha256 `3b3f2c03...`; T-034 fitted 48 marginal MAP target cells = 24 frozen confirmation origins × 2 twins, cached NUTS sources reused read-only, 0/24 usable -> pre-declared `no_empirical_claim`: `attempted; no source posterior meets the usability gate, so no covariance evidence exists`, all four PROTOCOL §8 rows reported with descriptive point-forecast contrast only; MAP-only targets so calibration/uncertainty save item unmet; no covariance-preservation/calibration/accuracy/significance/selection/§11/paper claim) + `stocks/13_covariance_comparison.py` + `tests/test_covariance_evaluation.py` |
| seasonal-potential diagnostics (P1-8) | §3.14 + `seasonal_diagnostics/` (MANIFEST sha256 `14c54fd8...`; T-035 repair E-0022 fixed 10-cell mean-field ADVI panel mirroring T-031, cached `^GSPC` NUTS source + temperature traces read-only, D-051 sequential ADVI settling with unchanged `tail_window=200`/`tail_rel_tol=0.05`, 10/10 cells finite/settled at 4000-8000 iterations, max final `tail_rel_change` 0.036674, 690 deterministic `elbo_trace.csv` rows, 20 boundary rows with 1 cap-active stocks `seasonal_reg_on` `fs_0` frac_active 0.0 / frac_near_boundary 0.0 / margin_status ok, 4 MAP rows from sealed T-024 with cap-active `n_at_transform_boundary=0` / `n_nonfinite_jac_l2=0`, 34 sealed NUTS rows all cap-inactive with explicit no-cap-active-NUTS gap; pre-registered rule not triggered -> `smoothing_not_required`, no smoothing/model change applied, preserved v1 `failure_requires_amendment` evidence in `failure_evidence_v1/`; no calibration/covariance/accuracy/significance/selection/§11/new-confirmation/paper claim) + `stocks/14_seasonal_diagnostics.py` + `tests/test_seasonal_diagnostics.py` |
| parametric-transfer sensitivity inspection (P1-11) | §3.15 + `parametric_sensitivity/` (MANIFEST sha256 `0c80ae8d...`; diagnostic-only retained source-draw inspection, no fit/sampler/alternative approximation: 26 distinct source draw sets = 24 stock origins x 4 config copies collapsed by recomputed `source_draws_sha256` + 2 smart-home temperature draw sets over 3 split labels, 332 declared scalar rows = 24x13 + 2x10, 0 drops; strict gate 0/24 stocks usable/under-mixed descriptive-only, 2/2 smart-home well mixed; pre-registered adjusted Fisher-Pearson `|g1|>=1.0` / Sarle BC `>=5/9` heuristic rule returns `sensitivity_not_required` with 0/20 eligible cells flagged, max `|g1|` 0.11867723101905048, max BC 0.3614820891903374; no covariance/calibration/accuracy/significance/selection/ranking/re-scoring/section-11/new-confirmation/paper claim) + `stocks/15_parametric_sensitivity.py` + `tests/test_parametric_sensitivity.py` |
| scaling-transform sensitivity and P2-4 scope (P2-4) | §3.18 + `scaling_sensitivity/` (MANIFEST sha256 `e97cceb29991c1b8bdceaeaabd7360a91483b87cdb8bf39776c26eba94831512`; T-039 pre-registered post-hoc descriptive one-alternative-arm `moment_maxabs_aligned` sensitivity on the frozen 24-origin x 4-config confirmation panel = 96 MAP target cells, cached ^GSPC NUTS sources reused read-only, frozen comparator units hash-verified 96/96, 0 failures/exclusions, 45,684 paired units; pooled paired Relative MAE difference median +0.213378 / mean +0.436939 / Q1-Q3 -0.020675 to 0.721159 / prop(diff<0) 0.270686 / sign_agreement True, arm pooled medians frozen 1.860132 vs alternative 2.231416; scope: scaling transform run, returns-based subset deferred, leave-one-stock-out infeasible per `scope_decisions.csv`; descriptive only on dependent units, no significance/CI/multiplicity/calibration/coverage/CRPS/PIT/sharpness/covariance/accuracy/selection/ranking/re-scoring/new-confirmation/§11/paper claim; P2-3/B-05/B-06 remain incomplete until PAPER) + `stocks/17_scaling_sensitivity.py` + `tests/test_scaling_sensitivity.py` |
| universe & survivorship provenance (P0-16) | §3.6 + `01_fetch_data.py` |
| dependence-aware inference (P0-18) | §3.8 + `common.two_way_block_bootstrap` |

---

## 6. Manuscript corrections still needed (after the new results exist)

`../paper/main/paper.tex` and `../paper/jss/paper.tex` must be revised against these runs (PLAN P2-3); nothing in
the paper should be written until the confirmation results are in. The WORK
half of P2-3 is now `fixed_case_studies/p2_3_evidence/` (§3.17, MANIFEST
sha256 `1d26df3e4443002e1ce3997523dce99c374fb8da16b2f866e695f031615aad33`),
which supplies nine committed tables, the `claims_draft_p2_3.json` merge
source and refreshed `DISCLOSURES.md`; the manuscript edits and build below
remain PAPER-only, so P2-3/B-05/B-06 are NOT complete.

1. Abstract/results recomputed; no "60% better than Prophet / 20% better
   than TimeSeers" unless the official packages are actually run.
2. "Parametric transfer" described as **posterior-moment matching**, not MAP.
3. Document the seasonal regularisation formula and the slope-transfer
   definition (now implemented and tested).
4. Honest horizon framing (the 4× horizon is the stocks study only; smart
   home is ≈2.9×).
5. Calibration disclosure for the MAP interval heuristic.
6. Disclose S&P 500 mechanical overlap and the survivorship limitation.
7. Relabel or remove Prophet/TimeSeers baseline claims.
8. All smart-home numbers labelled retrospective/illustrative; generalisation
   claims narrowed.
9. AI-use disclosure.

## 7. Known limitations of the revised design (stated honestly)

- The frozen configuration may not be the best possible one — that is the
  point: the study now measures *a defensible method*, not an optimised
  configuration, so the numbers are honest but possibly conservative.
- Monthly confirmation origins have overlapping horizons; the block
  bootstrap models this overlap but there are few truly independent origin
  blocks (two years of origins), so paired results should be read as
  descriptive-with-uncertainty, not as a formal significance test.
- The confirmation universe is reconstructed from Wikipedia's changes table
  (accurate from ~1997); historical index weights are not available, so the
  high-weight sensitivity uses a frozen mega-cap list as an approximation.
- Smart-home has no independent confirmation data at all; its role is
  illustrative.
- Data revisions by the provider mean bit-for-bit reproduction of any
  specific downloaded dataset is not guaranteed; the SHA-256 sidecars freeze
  the *used* data so every reported number is traceable to the exact inputs.
