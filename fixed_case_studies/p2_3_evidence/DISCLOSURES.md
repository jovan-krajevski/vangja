# P2-3 manuscript disclosures and evidence checklist (T-038)

Task **T-038** (origin `PLAN:P2-3`, WORK half). These six refreshed disclosures
**supersede the T-026 `paper_tables/DISCLOSURES.md` prose for P2-3**. The
T-026 and T-027 packages remain historical evidence at their own heads and are
not edited here. **P2-3, B-05 and B-06 are NOT complete**: `paper/**` is
guard-denied in WORK, so the PAPER session must still edit and build the
manuscripts; no `paper/**` or `paper/CLAIMS.json` file is edited or written by
this package.

Every number below is quoted from a committed artifact named in the same bullet
and its bundle `MANIFEST.json` sha256 is the value recomputed by
`fixed_case_studies/p2_3_evidence/build.py`. The package emits nine generated
tables, `generated/claims_draft_p2_3.json` and `generated/gaps.csv`; the build
reads only tracked, non-gitignored inputs and runs no fit, sampler, data fetch,
network, GPU or HPC job.

Current pinned bundle `MANIFEST.json` shas (recomputed at build time):

| bundle | MANIFEST.json sha256 |
|---|---|
| `fixed_case_studies/confirmation/MANIFEST.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` |
| `fixed_case_studies/map_multistart/MANIFEST.json` | `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3` |
| `fixed_case_studies/historical_provenance/MANIFEST.json` | `98e072ad937f306cb604a0ca2d1755ed91ffb54349408b139d06a5ca1454b796` |
| `fixed_case_studies/stocks/provenance/MANIFEST.json` | `1ad01963a0d0dd5bb13f98b1d186c034924766437091bda8b422baec5c2d5dd3` |
| `fixed_case_studies/negative_control/MANIFEST.json` | `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d` |
| `fixed_case_studies/repeated_seeds/MANIFEST.json` | `f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3` |
| `fixed_case_studies/posterior_predictive/MANIFEST.json` | `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476` |
| `fixed_case_studies/negative_transfer/MANIFEST.json` | `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3` |
| `fixed_case_studies/four_arm/MANIFEST.json` | `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1` |
| `fixed_case_studies/covariance_evaluation/MANIFEST.json` | `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` |
| `fixed_case_studies/seasonal_diagnostics/MANIFEST.json` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` |
| `fixed_case_studies/parametric_sensitivity/MANIFEST.json` | `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` |
| `fixed_case_studies/calibration/MANIFEST.json` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` |

Explicit root-file pins: `PROVENANCE.md` sha256
`3129e3b248436970270abcfb5894942346935fa7b59329d79eb84299d8b5e06b`;
`fixed_case_studies/stocks/config.py` sha256
`c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52`.

## (i) S&P 500 overlap and the negative control

The context series is `^GSPC`, which overlaps every S&P 500 target. The stale
T-026 wording that the high-weight negative control is "not implemented" is
**superseded**: T-029 is implemented and committed in
`fixed_case_studies/negative_control/` (`negative_control/MANIFEST.json` sha256
`5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d`).
`transfer_gold` (context `GC=F`) and `transfer_gold_smp` (context `^GSPC`) were
scored on the frozen high-weight subset across the 24 frozen confirmation
origins: 48 cells, 288 units per arm, 4 half-year origin blocks; arm medians
1.3942 and 1.3551, paired median difference 0.0825 with descriptive percentile
interval [-0.0540, 0.1476], negative-transfer rate 0.6354, share gold better
0.3646 (`negative_control/summary_by_arm.csv`,
`negative_control/paired_gold_vs_smp.json`,
`negative_control/per_origin_block_summary.csv`, bundle sha `5cbfe7243e35...`).
This is a main-style `fs_loss_factor=0` sensitivity, not the selected
`seasonal_reg_on` configuration; the interval is descriptive, not a nominal
confidence interval, and neither pre-registered reading is cleanly met. T-032
adds the descriptive high-weight/other and origin-block/coverage regimes in
`fixed_case_studies/negative_transfer/` (`negative_transfer/MANIFEST.json`
sha256 `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3`).

**Must be said:** the transfer prior comes from a context series that overlaps
the scored universe; the T-029 negative-control sensitivity is descriptive and
inconclusive and proves/disproves neither S&P-overlap contribution nor general
context dependence. The frozen 12-ticker high-weight list is an **approximate,
not point-in-time** mega-cap proxy; the set does not establish a point-in-time
weight interpretation. Generated evidence: `table_negative_control.tex`,
`table_negative_transfer.tex`. `NEGC`; `NEGT`.

## (ii) Survivorship, delisting and the missing tickers

The frozen confirmation universe has **37 missing tickers**, of which **22 are
missing at all 24 origins** (`fixed_case_studies/confirmation/MANIFEST.json`
sha256 `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5`,
`availability.missing_tickers`). The B-07 provenance accounting is committed in
`fixed_case_studies/stocks/provenance/` (`MANIFEST.json` sha256
`1ad01963a0d0dd5bb13f98b1d186c034924766437091bda8b422baec5c2d5dd3`):
`availability_48.csv` has 48 origin rows (24 development + 24 confirmation) and
`outcomes.csv` records the 37 distinct tickers.

**Must be said:** the missing-ticker pattern is **not established to be a pure
delisting effect**. The confirmation manifest note records provider rate-limit
failures and `fixed_case_studies/stocks/01_fetch_data.py` treats a first
observed failure as permanently unavailable for later origins; B-07 owns the
archival decision. The scored panel is the frozen available one; no
survivor-only or full-universe claim may be made. `CONF`; `SPROV`.

## (iii) MAP optimizer, single start and the four-arm context

Stocks confirmation target fits remain **single-start MAP** by default. The
T-024 multi-start diagnostic (`fixed_case_studies/map_multistart/MANIFEST.json`
sha256 `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3`,
`map_multistart/start_diagnostics.csv`) re-fitted all 96 cells with five starts
and selects the delivered point by the lowest finite final objective independent
of status: **27/96** delivered points terminate with `status != 0` (all 24
`no_transfer` cells and 3 `seasonal_reg_on` cells). The diagnostic is a
local-ruggedness probe, not a global optima count; there is **no KKT or
optimality certificate**. T-033 adds the post-hoc retrospective
development-only four-arm context (`fixed_case_studies/four_arm/MANIFEST.json`
sha256 `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1`):
4 arms, 96 cells, 8925 units per arm across 24 development origins and 386
series, all four arms and seven pre-declared contrasts committed.

**Must be said:** the reported forecasts are single-start MAP points and 27 of
96 confirmation cells are delivered-not-converged in the multi-start
diagnostic; the four frozen arms are not a clean factorial (pooling,
`lt_loss_factor`, context group and `tune_method` differ; `lt_loss_factor` is
inert where `tune_method` is none), and the 8925 units per arm are dependent
across overlapping 365-day origins. The four-arm contrasts are post-hoc
descriptive development arithmetic only — no confirmation, causal, interaction,
significance or selection claim. Generated evidence:
`table_repeated_seeds.tex` (zero seed range is MAP determinism/plumbing, not
uncertainty), `table_four_arm.tex`. `MULTI`; `FOUR`.

## (iv) Calibration limitation: partial mean-field ADVI panel, no NUTS target posterior

No full-panel posterior-predictive record exists. T-031 commits a **10-cell
mean-field diagonal ADVI** panel (`fixed_case_studies/posterior_predictive/`,
`MANIFEST.json` sha256
`3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476`): 4 stocks
at origin `2023-01-01` (target seeds 42/43/44/45) + 6 smart-home seed-42 grid
cells = 4 distinct data/config prediction sets because `primary==origin_apr`;
23/24 stocks origins and 2/3 smart-home seeds remain MAP-only; PROTOCOL §11
categories 1/2/4/5 are partial and 3 and 6 are absent. T-037 scores that panel
descriptively (`fixed_case_studies/calibration/`, `MANIFEST.json` sha256
`8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e`): 124
cells / 248 files accounted (96 stocks section11 MAP + 18
section11_smart_home MAP + 10 posterior_predictive), 10 ADVI cells / 8
canonical sets scored for coverage, overconfidence delta, sharpness, CRPS,
conditional log score and PIT, **114 MAP `map_residual_heuristic` cells
accounted_not_scored_artifact_class**, and **13 protocol gaps**.

**Must be said:** the calibration results are descriptive on the partial
10-cell mean-field ADVI panel with dependent points; mean-field ADVI is an
approximation, not a NUTS posterior; the delivered MAP residual-heuristic
intervals are not scored as probabilistic intervals; there is no
full-panel/NUTS-target-posterior/calibrated-interval-validity/significance
claim (T-034 covariance outcome is `no_empirical_claim`: `0/24` usable sources).
Generated evidence: `table_posterior_predictive.tex`, `table_calibration.tex`.
`PP`; `CAL`.

## (v) Negative transfer: both frozen pairs, regimes and the pair-1 confound

On the frozen confirmation panel (`confirmation/MANIFEST.json` sha256
`8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5`), the
pre-registered pairs are:

- pair 0, `seasonal_reg_on - no_transfer`: median paired difference **-1.196**,
  descriptive interval [-1.270, -1.124], negative-transfer rate **0.0896**
  (`confirmation/paired_confirmation.json`);
- pair 1, `transfer_only - target_only`: median paired difference **+0.717**,
  descriptive interval [0.530, 0.918], negative-transfer rate **0.7940**
  (`confirmation/paired_confirmation__transfer_only__target_only.json`).

T-032 (`negative_transfer/MANIFEST.json` sha `0b24a4cc15af...`) adds the
pre-declared outcome-blind regimes in `regime_summary.csv`: origin block,
coverage stratum and high-weight vs other, 16 strata over 11,421 paired units
per pair, 4 half-year blocks. T-033 (`four_arm/MANIFEST.json` sha
`a08e39461aed...`) provides the development-only four-arm attribution context.

**Must be said:** pair 0 vs pair 1 is **not an identified transfer × pooling
interaction**: pair 0 confounds pooling with the seasonal amplitude cap
(`seasonal_reg_on` sets `fs_loss_factor=1.0`, `transfer_only` sets `0.0`;
`fixed_case_studies/stocks/config.py` sha256
`c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52`). The
pairs and regime strata are descriptive on dependent points with descriptive
bootstrap intervals, not nominal confidence intervals; no significance,
CI-coverage, heterogeneity, causal, selection or new-confirmation claim is
made. Generated evidence: `table_negative_transfer.tex`,
`table_four_arm.tex`. `CONF`; `NEGT`; `FOUR`.

## (vi) AI use, provenance and reproducibility

The loop's code, tests, bundles and this package are **AI-agent-authored**
under human merge gates: the phd_candidate implements on a work branch, an
independent supervisor reviews the PR, and only the conductor merges; the
author never approves or merges its own diff. The manuscript remains
local-only (`paper/**` is gitignored); no paper file is written here.

`PROVENANCE.md` (sha256
`3129e3b248436970270abcfb5894942346935fa7b59329d79eb84299d8b5e06b`) and the
T-028 historical provenance bundle (`fixed_case_studies/historical_provenance/`,
`MANIFEST.json` sha256
`98e072ad937f306cb604a0ca2d1755ed91ffb54349408b139d06a5ca1454b796`) freeze
four historical anchors (H1-H4) and record that exact bit-for-bit historical
reproduction is not claimed (missing historical seeds, unpinned PyMC, revised
data, drifted branches). Current-number provenance is pinned by the committed
bundle manifests in the table above; per-run commit SHAs and seeds live in each
bundle's `MANIFEST.json` and tables.

Per-unit payloads and results trees are **gitignored/machine-local**
(`.gitignore:179-182`), so a clean clone cannot re-hash the upstream payload
bytes; it can verify the committed tables, manifests, input hashes and the
fixed point. This package's fixed point is `MANIFEST.json` + `SHA256SUMS`:
`SHA256SUMS` records repo-root-relative paths and covers every package file
except itself (including `MANIFEST.json`, `README.md` and `DISCLOSURES.md`);
`MANIFEST.json` records every input and output sha256, the code head, the exact
commands, zero fits and the fixed-point semantics. `--check` re-derives every
printed decimal from full precision, verifies every bundle manifest sha and
exits non-zero naming the affected row/claim on mismatch. A coordinated rewrite
of generated files + manifest + sums has the documented fixed-point ceiling.
No fit, experiment, data fetch, network, GPU or HPC job ran for T-038.

## P2-3 action-item evidence checklist

`Vangja-project/REVIEW/PLAN.md:338-348` lists the P2-3 manuscript corrections.
This checklist separates the generated WORK evidence from the prose/build work
that remains PAPER-only:

| P2-3 action item | WORK evidence now committed | still PAPER-only |
|---|---|---|
| Describe parametric transfer as posterior-moment matching (not MAP) | `table_parametric_sensitivity.tex` (T-036 diagnostic; `sensitivity_not_required` on eligible sources, 0/24 stock sources usable descriptive-only, moment matching not validated; no alternative approximation); `parametric_sensitivity/MANIFEST.json` sha **`0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb`** | manuscript wording claiming moment matching is the method and its validation limits |
| Document seasonal regularisation formula and slope-transfer definition | `table_seasonal_diagnostics.tex` (T-035 `smoothing_not_required`, cap-active boundary row, no cap-active real-target NUTS fit; one fixed mean-field ADVI panel); `table_covariance_evaluation.tex` (`no_empirical_claim`, 0/24 usable sources); seasonal_diagnostics MANIFEST sha **`14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238`** | the formulas/definitions in manuscript prose |
| Honest horizon framing (4x is stocks only) | frozen horizon/config artifacts cited by `fixed_case_studies/stocks/config.py` sha **`c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52`**; no generated table | horizon wording and numbers in manuscript prose |
| Calibration disclosure for the MAP interval section | `table_posterior_predictive.tex`, `table_calibration.tex`, `generated/gaps.csv` (2 blank case-count gaps), claims draft; `posterior_predictive/MANIFEST.json` sha **`3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476`**, `calibration/MANIFEST.json` sha **`8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e`** | inserting the disclosure in `paper/main/paper.tex`; 114 MAP cells not scored and 13 protocol gaps remain explicit |
| Disclose S&P mechanical overlap and survivorship limitations | `table_negative_control.tex`, `table_negative_transfer.tex`, disclosure (i)-(ii); `negative_control/MANIFEST.json` sha **`5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d`**, `negative_transfer/MANIFEST.json` sha **`0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3`**, `stocks/provenance/MANIFEST.json` sha **`1ad01963a0d0dd5bb13f98b1d186c034924766437091bda8b422baec5c2d5dd3`** | manuscript overlap/survivorship prose; no claim that 37 missing tickers are pure delisting |
| Remove or relabel baseline claims | `table_posterior_predictive.tex` records PROTOCOL §11 category 3 (probabilistic baseline) as absent; T-026 historical `paper_tables` bundle remains read-only; `POSTERIOR_PREDICTIVE` manifest sha **`3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476`** | removing/relabelling Prophet/TimeSeers baseline claims in prose |
| Recompute the abstract | `generated/claims_draft_p2_3.json` (one claim per printed table decimal) + T-026 historical `paper_tables/generated/claims_draft.json`; both bundle shas listed above | merging `claims_draft_p2_3.json` into `paper/CLAIMS.json`, applying the signed-decimal caveat, and rewriting the abstract in PAPER |
| Add AI-use disclosure | disclosure (vi), `PROVENANCE.md` sha **`3129e3b248436970270abcfb5894942346935fa7b59329d79eb84299d8b5e06b`**, `historical_provenance/MANIFEST.json` sha **`98e072ad937f306cb604a0ca2d1755ed91ffb54349408b139d06a5ca1454b796`** | adding the AI-use statement to the manuscript |
| All nine main tables committed and re-buildable | `generated/main/table_posterior_predictive.tex`, `table_calibration.tex`, `table_four_arm.tex`, `table_negative_transfer.tex`, `table_negative_control.tex`, `table_repeated_seeds.tex`, `table_covariance_evaluation.tex`, `table_seasonal_diagnostics.tex`, `table_parametric_sensitivity.tex`; `generated/claims_draft_p2_3.json`, `generated/gaps.csv`; package `MANIFEST.json` + `SHA256SUMS`; `build.py --check` green | PAPER replaces `paper/generate_tables.py` use and builds the manuscript |

**P2-3/B-05/B-06 remain NOT complete until the PAPER session edits and builds
the manuscripts.** This WORK package supplies generated evidence, claims and
disclosure text only; it does not claim P2-3, B-05 or B-06 complete.
