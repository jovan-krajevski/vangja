# `fixed_case_studies/p2_3_evidence` — P2-3 manuscript-evidence refresh (WORK half, T-038)

Task **T-038** (origin `PLAN:P2-3`, attempt 1), the WORK-executable evidence
half of P2-3. `paper/**` is guard-denied outside the PAPER state, so this
package does not edit, compile or claim the manuscript. **P2-3, B-05 and B-06
are NOT complete until the PAPER session edits and builds the manuscripts.**
The T-026/T-027 packages remain historical bundles at their own heads and are
not modified.

This package refreshes the main-manuscript evidence for the nine analysis
bundles that landed after T-026 (`negative_control`, `repeated_seeds`,
`posterior_predictive`, `negative_transfer`, `four_arm`,
`covariance_evaluation`, `seasonal_diagnostics`, `parametric_sensitivity`,
`calibration`) plus `PROVENANCE.md`, `historical_provenance`, and the T-028
provenance anchors. It emits nine LaTeX tables, a `vangja-claims/1` draft, a
gaps table, refreshed disclosures and a manifest/fixed point from tracked,
non-gitignored structured fields only. No fit, refit, sampler, alternative
approximation, data fetch, network, GPU, HPC, results-tree read/write,
selection, ranking or re-scoring is performed.

## Commands

```bash
uv run python fixed_case_studies/p2_3_evidence/build.py                  # write generated/
uv run python fixed_case_studies/p2_3_evidence/build.py --check          # re-derive + fixed point
uv run python fixed_case_studies/p2_3_evidence/build.py --json           # machine summary
uv run python fixed_case_studies/p2_3_evidence/build.py --freeze-manifest
uv run pytest tests/test_p2_3_evidence.py -q
sha256sum -c fixed_case_studies/p2_3_evidence/SHA256SUMS
```

`--out-dir` selects another output directory (default
`fixed_case_studies/p2_3_evidence/generated`). The default build writes only
the nine tables, `claims_draft_p2_3.json` and `gaps.csv`; a build into a tmp
`--out-dir` never writes under `paper/**` or the committed `generated/` tree.
`--check` re-reads every source artifact, recomputes every printed value from
full precision, verifies every bundle `MANIFEST.json` sha256 and every recorded
per-file sha, proves the table-decimal/claim set equality, and verifies the
`MANIFEST.json` + `SHA256SUMS` fixed point; it exits non-zero naming the
affected row/claim on any mismatch, missing artifact or changed manifest sha.
The package is import-safe (`from fixed_case_studies.p2_3_evidence import build`)
and reuses the T-026 `paper_tables.build` helpers without editing that package.

## Claims, tables and gaps

`The committed build emits **9 tables**, **371 claims / 371 printed table
decimals** and **2 explicit gaps** (header-only when zero). Per table:
`table_posterior_predictive` 0 decimals, `table_calibration` 96,
`table_four_arm` 55, `table_negative_transfer` 94, `table_negative_control` 35,
`table_repeated_seeds` 44, `table_covariance_evaluation` 12,
`table_seasonal_diagnostics` 27, `table_parametric_sensitivity` 8.
Table 1 prints integer coverage counts plus two visible
`not derivable` cells for the blank `categories.csv` `n_cases`; every other
table's decimal tokens are in one-to-one multiset equality with its claims.`

`generated/claims_draft_p2_3.json` has schema `vangja-claims/1`, paper `main`,
unique ids prefixed `p2_3/` (no collision with T-026 ids) and exactly one entry
per decimal printed in the nine tables. Each entry has
`{id, paper, value, text, artifact, manifest_sha, config, seed}`; `value` is
the exact printed decimal token, `artifact` is a tracked repo-relative source
file, `manifest_sha` is the recomputed bundle `MANIFEST.json` sha256, and a
`seed=null` aggregate cites its documented bundled seed rule in `text` (single
cell rows carry the source cell's `target_seed`).

`generated/gaps.csv` records every non-derived cell honestly: the two
`categories.csv` blank `n_cases` cells for the cell-counted PROTOCOL §11
categories 1 and 2 are printed as visible `not derivable: categories.csv
(blank)` cells with a gap row and the reason; no number is invented, silently
dropped or copied from prose/legacy tables. When there are zero gaps the file
is header-only.

## Table -> input -> bundle MANIFEST sha -> committed ceiling -> PAPER handoff

The manifest shas below are recomputed at run time; `Lane D` means
`fixed_case_studies/READINESS_AUDIT.md` §"Lane D — paper-evidence source map".

| # | generated table | input artifact(s) | bundle `MANIFEST.json` sha256 | committed ceiling / what the table cannot support | PAPER handoff |
|---|---|---|---|---|---|
| 1 | `main/table_posterior_predictive.tex` | `posterior_predictive/categories.csv`, `index.csv`, `failures.csv`; `calibration/cells.csv` for MAP-only counts | `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476` | PROTOCOL §11 six categories: 1/2/4/5 partial, 3/6 absent (0 cases); 10-cell mean-field ADVI panel only (4 stocks at 2023-01-01 seeds 42-45; 6 smart-home seed-42 grid cells = 4 distinct data/config sets because `primary==origin_apr`); 23/24 stocks origins and 2 smart-home seeds MAP-only; no full-panel, convergence, covariance or calibrated-interval validity claim; blank case counts are gaps | cite in §11/P1-4 disclosure; keep partial/absent wording; do not claim a full §11 panel |
| 2 | `main/table_calibration.tex` | `calibration/coverage_summary.csv`, `sharpness_summary.csv`, `crps_summary.csv`, `log_score_summary.csv`, `pit_summary.csv`, `protocol_gaps.csv`, `accounting.csv`, `cells.csv`, `failures.csv` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` | 124 cells / 248 files accounted = 96 stocks section11 MAP + 18 section11_smart_home MAP + 10 posterior_predictive; 10 ADVI cells / 8 canonical sets scored descriptively at primary nominal level; 114 MAP `map_residual_heuristic` cells accounted_not_scored_artifact_class; 13 protocol gaps; dependent points; mean-field ADVI not NUTS; no full-panel/NUTS/calibrated-interval validity/significance claim | use the all-horizon canonical-set rows as the MAP-interval calibration disclosure; disclose 114 unscored MAP cells and 13 gaps; never call these calibrated intervals |
| 3 | `main/table_four_arm.tex` | `four_arm/arm_summary.csv`, `contrast_summary.csv`, `accounting.csv`, `failures.csv`, `MANIFEST.json:arms` | `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1` | post-hoc retrospective development-only four-arm ablation; 4 arms, 7 contrasts, 8925 units/arm dependent across 24 overlapping origins (386 repeated series); non-factorial frozen config confounds (pooling, `lt_loss_factor`, context group, `tune_method`; trend potential active only in arms 2/4); descriptive only, no confirmation/causal/interaction/significance/selection claim | use for the transfer × hierarchy attribution disclosure; state non-factorial confounds and dependence explicitly; never call the difference-in-differences causal |
| 4 | `main/table_negative_transfer.tex` | `negative_transfer/summary_by_pair.csv`, `regime_summary.csv`, `accounting.csv`, `failures.csv` | `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3` | two frozen finalist pairs (11,421 paired units each) and 16 pre-declared outcome-blind strata (origin block, coverage stratum, high-weight vs other); 4 half-year blocks; high-weight list approximate/not point-in-time; dependent descriptive points; no significance/CI/heterogeneity/calibration/covariance/seed/§11/new-confirmation claim | report both pairs and the regimes as descriptive; preserve the pair-1 seasonal-cap confounding caveat |
| 5 | `main/table_negative_control.tex` | `negative_control/summary_by_arm.csv`, `paired_gold_vs_smp.json`, `per_origin_block_summary.csv`, `availability.csv`, `failures.csv` | `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d` | T-029 S&P-overlap sensitivity on the frozen 12-stock high-weight subset at 24 frozen confirmation origins: 48 cells, 288 units/arm, 4 origin blocks; main-style `fs_loss_factor=0`, not selected `seasonal_reg_on`; descriptive percentile interval, not nominal CI; approximate non-point-in-time high-weight list; no significance/selection/new-confirmation/calibration/coverage/CRPS/covariance claim | replace the stale T-026 "not implemented" sentence; report the sensitivity as descriptive and inconclusive; no S&P-overlap proof/disproof claim |
| 6 | `main/table_repeated_seeds.tex` | `repeated_seeds/summary_by_config.csv`, `smart_home_seed_variability.csv`, `failures.csv` | `f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3` | stocks: 4 finalists × 3 `FINALIST_SEEDS` = 12 config-seed rows / 288 cells / 137,052 units, 0 failures; smart home: 18 retrospective finalist cells (2 configs × 3 splits × 3 seeds, 72 units); observed zero across-seed range is MAP determinism/plumbing, not a seed distribution or uncertainty estimate; no seed-distribution/interval-validity/calibration/§11 claim | disclose why seed replicates show zero range and label smart home retrospective/illustrative |
| 7 | `main/table_covariance_evaluation.tex` | `covariance_evaluation/classification.csv`, `paired_summary.csv`, `failures.csv` | `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` | selected pre-declared `no_empirical_claim`: "attempted; no source posterior meets the usability gate, so no covariance evidence exists"; 0/24 usable sources, 0/24 meaningful origins; all four PROTOCOL §8 rows; descriptive point-forecast contrast on 22,842 paired units (pooled/twin medians, sign-disagreement/practical-gain booleans); no covariance-preservation/calibration/accuracy/significance/selection claim | state the covariance leg is not empirically supported; report the MAP point contrast only as descriptive; do not call it covariance evidence |
| 8 | `main/table_seasonal_diagnostics.tex` | `seasonal_diagnostics/smoothing_decision.json`, `elbo_summary.csv`, `boundary_summary.csv`, `map_gradient_summary.csv`, `nuts_diagnostics_summary.csv`, `protocol_gaps.csv`, `failures.csv` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` | decision `smoothing_not_required` (no smoothing/model change applied, no compared smoothed-model run); 10/10 ADVI cells finite/settled at 4000-8000 iterations; 1 cap-active boundary row with frac_active/frac_near_boundary zero and margin_status ok; cap-active MAP row has 0 transform-boundary and 0 non-finite Jacobian; 34 sealed NUTS rows all cap-inactive with explicit no-cap-active-real-target-NUTS gap; mean-field ADVI is not NUTS; one fixed panel | report the pre-registered decision and its scope; do not claim the potential is validated or that smoothing is never needed; disclose no cap-active real-target NUTS fit |
| 9 | `main/table_parametric_sensitivity.tex` | `parametric_sensitivity/sensitivity_decision.json`, `summary_by_source.csv`, `accounting.csv`, `failures.csv` | `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` | pre-registered rule returns `sensitivity_not_required` on 2 evidence-eligible smart-home draw sets (0/20 scalar cells flagged; max |g1| 0.118677, max Sarle BC 0.361482); 26 distinct source draw sets = 24 stock origins with config copies collapsed + 2 distinct smart-home temperature draw sets; 332 declared scalar rows; 0/24 stock sources usable (all 24 under-mixed, descriptive-only, max |g1| 0.775317, max BC 0.453910); marginal-only heuristic inspection; no moment-matching validation, alternative-approximation, covariance, calibration or accuracy claim | disclose the diagnostic-only scope and that stock transfer sensitivity remains unresolved; do not claim moment matching is validated |

`paper/main/legacy_tables/` and `paper/**` are never read. `generated/` is
regenerated byte-for-byte: two independent builds into separate directories are
byte-identical, and no wall-clock, hostname or out-of-repo path enters an
output.

## Input registry

Every path below is tracked (`git ls-files --error-unmatch` succeeds), not
gitignored (`git check-ignore -v` prints nothing) and its bundle manifest sha256
is recomputed at run time (aborting with the path named on mismatch). In a
committed-only `git archive` extract (no `.git`) the tracked/ignored probes
record `null` and are skipped while every sha assertion still runs. Recorded
per-file shas are checked whenever the pinning manifest records one.

| input path | pinning bundle `MANIFEST.json` sha256 |
|---|---|
| `PROVENANCE.md` | `f363c032370e0dea57b1e0b858aea2502f72c07c0187b00d792516b2bf8d46cc` (`PROVENANCE.md`) |
| `fixed_case_studies/calibration/MANIFEST.json` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` (`fixed_case_studies/calibration/MANIFEST.json`) |
| `fixed_case_studies/calibration/accounting.csv` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` (`fixed_case_studies/calibration/MANIFEST.json`) |
| `fixed_case_studies/calibration/cells.csv` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` (`fixed_case_studies/calibration/MANIFEST.json`) |
| `fixed_case_studies/calibration/coverage_summary.csv` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` (`fixed_case_studies/calibration/MANIFEST.json`) |
| `fixed_case_studies/calibration/crps_summary.csv` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` (`fixed_case_studies/calibration/MANIFEST.json`) |
| `fixed_case_studies/calibration/failures.csv` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` (`fixed_case_studies/calibration/MANIFEST.json`) |
| `fixed_case_studies/calibration/log_score_summary.csv` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` (`fixed_case_studies/calibration/MANIFEST.json`) |
| `fixed_case_studies/calibration/pit_summary.csv` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` (`fixed_case_studies/calibration/MANIFEST.json`) |
| `fixed_case_studies/calibration/protocol_gaps.csv` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` (`fixed_case_studies/calibration/MANIFEST.json`) |
| `fixed_case_studies/calibration/sharpness_summary.csv` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` (`fixed_case_studies/calibration/MANIFEST.json`) |
| `fixed_case_studies/confirmation/MANIFEST.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` (`fixed_case_studies/confirmation/MANIFEST.json`) |
| `fixed_case_studies/confirmation/paired_confirmation.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` (`fixed_case_studies/confirmation/MANIFEST.json`) |
| `fixed_case_studies/confirmation/paired_confirmation__transfer_only__target_only.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` (`fixed_case_studies/confirmation/MANIFEST.json`) |
| `fixed_case_studies/covariance_evaluation/MANIFEST.json` | `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` (`fixed_case_studies/covariance_evaluation/MANIFEST.json`) |
| `fixed_case_studies/covariance_evaluation/classification.csv` | `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` (`fixed_case_studies/covariance_evaluation/MANIFEST.json`) |
| `fixed_case_studies/covariance_evaluation/failures.csv` | `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` (`fixed_case_studies/covariance_evaluation/MANIFEST.json`) |
| `fixed_case_studies/covariance_evaluation/paired_summary.csv` | `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` (`fixed_case_studies/covariance_evaluation/MANIFEST.json`) |
| `fixed_case_studies/four_arm/MANIFEST.json` | `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1` (`fixed_case_studies/four_arm/MANIFEST.json`) |
| `fixed_case_studies/four_arm/accounting.csv` | `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1` (`fixed_case_studies/four_arm/MANIFEST.json`) |
| `fixed_case_studies/four_arm/arm_summary.csv` | `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1` (`fixed_case_studies/four_arm/MANIFEST.json`) |
| `fixed_case_studies/four_arm/contrast_summary.csv` | `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1` (`fixed_case_studies/four_arm/MANIFEST.json`) |
| `fixed_case_studies/four_arm/failures.csv` | `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1` (`fixed_case_studies/four_arm/MANIFEST.json`) |
| `fixed_case_studies/historical_provenance/MANIFEST.json` | `9a4bdb55a7edfb2eecc147fed1f07e832387656b9b67716491a7f266aa2dd618` (`fixed_case_studies/historical_provenance/MANIFEST.json`) |
| `fixed_case_studies/historical_provenance/anchors.json` | `9a4bdb55a7edfb2eecc147fed1f07e832387656b9b67716491a7f266aa2dd618` (`fixed_case_studies/historical_provenance/MANIFEST.json`) |
| `fixed_case_studies/map_multistart/MANIFEST.json` | `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3` (`fixed_case_studies/map_multistart/MANIFEST.json`) |
| `fixed_case_studies/map_multistart/start_diagnostics.csv` | `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3` (`fixed_case_studies/map_multistart/MANIFEST.json`) |
| `fixed_case_studies/negative_control/MANIFEST.json` | `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d` (`fixed_case_studies/negative_control/MANIFEST.json`) |
| `fixed_case_studies/negative_control/availability.csv` | `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d` (`fixed_case_studies/negative_control/MANIFEST.json`) |
| `fixed_case_studies/negative_control/failures.csv` | `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d` (`fixed_case_studies/negative_control/MANIFEST.json`) |
| `fixed_case_studies/negative_control/paired_gold_vs_smp.json` | `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d` (`fixed_case_studies/negative_control/MANIFEST.json`) |
| `fixed_case_studies/negative_control/per_origin_block_summary.csv` | `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d` (`fixed_case_studies/negative_control/MANIFEST.json`) |
| `fixed_case_studies/negative_control/summary_by_arm.csv` | `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d` (`fixed_case_studies/negative_control/MANIFEST.json`) |
| `fixed_case_studies/negative_transfer/MANIFEST.json` | `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3` (`fixed_case_studies/negative_transfer/MANIFEST.json`) |
| `fixed_case_studies/negative_transfer/accounting.csv` | `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3` (`fixed_case_studies/negative_transfer/MANIFEST.json`) |
| `fixed_case_studies/negative_transfer/failures.csv` | `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3` (`fixed_case_studies/negative_transfer/MANIFEST.json`) |
| `fixed_case_studies/negative_transfer/regime_summary.csv` | `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3` (`fixed_case_studies/negative_transfer/MANIFEST.json`) |
| `fixed_case_studies/negative_transfer/summary_by_pair.csv` | `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3` (`fixed_case_studies/negative_transfer/MANIFEST.json`) |
| `fixed_case_studies/parametric_sensitivity/MANIFEST.json` | `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` (`fixed_case_studies/parametric_sensitivity/MANIFEST.json`) |
| `fixed_case_studies/parametric_sensitivity/accounting.csv` | `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` (`fixed_case_studies/parametric_sensitivity/MANIFEST.json`) |
| `fixed_case_studies/parametric_sensitivity/failures.csv` | `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` (`fixed_case_studies/parametric_sensitivity/MANIFEST.json`) |
| `fixed_case_studies/parametric_sensitivity/sensitivity_decision.json` | `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` (`fixed_case_studies/parametric_sensitivity/MANIFEST.json`) |
| `fixed_case_studies/parametric_sensitivity/summary_by_source.csv` | `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` (`fixed_case_studies/parametric_sensitivity/MANIFEST.json`) |
| `fixed_case_studies/posterior_predictive/MANIFEST.json` | `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476` (`fixed_case_studies/posterior_predictive/MANIFEST.json`) |
| `fixed_case_studies/posterior_predictive/categories.csv` | `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476` (`fixed_case_studies/posterior_predictive/MANIFEST.json`) |
| `fixed_case_studies/posterior_predictive/failures.csv` | `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476` (`fixed_case_studies/posterior_predictive/MANIFEST.json`) |
| `fixed_case_studies/posterior_predictive/index.csv` | `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476` (`fixed_case_studies/posterior_predictive/MANIFEST.json`) |
| `fixed_case_studies/repeated_seeds/MANIFEST.json` | `f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3` (`fixed_case_studies/repeated_seeds/MANIFEST.json`) |
| `fixed_case_studies/repeated_seeds/failures.csv` | `f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3` (`fixed_case_studies/repeated_seeds/MANIFEST.json`) |
| `fixed_case_studies/repeated_seeds/smart_home_seed_variability.csv` | `f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3` (`fixed_case_studies/repeated_seeds/MANIFEST.json`) |
| `fixed_case_studies/repeated_seeds/summary_by_config.csv` | `f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3` (`fixed_case_studies/repeated_seeds/MANIFEST.json`) |
| `fixed_case_studies/seasonal_diagnostics/MANIFEST.json` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` (`fixed_case_studies/seasonal_diagnostics/MANIFEST.json`) |
| `fixed_case_studies/seasonal_diagnostics/boundary_summary.csv` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` (`fixed_case_studies/seasonal_diagnostics/MANIFEST.json`) |
| `fixed_case_studies/seasonal_diagnostics/elbo_summary.csv` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` (`fixed_case_studies/seasonal_diagnostics/MANIFEST.json`) |
| `fixed_case_studies/seasonal_diagnostics/failures.csv` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` (`fixed_case_studies/seasonal_diagnostics/MANIFEST.json`) |
| `fixed_case_studies/seasonal_diagnostics/map_gradient_summary.csv` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` (`fixed_case_studies/seasonal_diagnostics/MANIFEST.json`) |
| `fixed_case_studies/seasonal_diagnostics/nuts_diagnostics_summary.csv` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` (`fixed_case_studies/seasonal_diagnostics/MANIFEST.json`) |
| `fixed_case_studies/seasonal_diagnostics/protocol_gaps.csv` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` (`fixed_case_studies/seasonal_diagnostics/MANIFEST.json`) |
| `fixed_case_studies/seasonal_diagnostics/smoothing_decision.json` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` (`fixed_case_studies/seasonal_diagnostics/MANIFEST.json`) |
| `fixed_case_studies/stocks/config.py` | `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52` (`fixed_case_studies/stocks/config.py`) |
| `fixed_case_studies/stocks/provenance/MANIFEST.json` | `1ad01963a0d0dd5bb13f98b1d186c034924766437091bda8b422baec5c2d5dd3` (`fixed_case_studies/stocks/provenance/MANIFEST.json`) |
| `fixed_case_studies/stocks/provenance/availability_48.csv` | `1ad01963a0d0dd5bb13f98b1d186c034924766437091bda8b422baec5c2d5dd3` (`fixed_case_studies/stocks/provenance/MANIFEST.json`) |

Pinned bundle manifests (recomputed):

| bundle | `MANIFEST.json` sha256 |
|---|---|
| `fixed_case_studies/calibration/MANIFEST.json` | `8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e` |
| `fixed_case_studies/confirmation/MANIFEST.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` |
| `fixed_case_studies/covariance_evaluation/MANIFEST.json` | `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` |
| `fixed_case_studies/four_arm/MANIFEST.json` | `a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1` |
| `fixed_case_studies/historical_provenance/MANIFEST.json` | `9a4bdb55a7edfb2eecc147fed1f07e832387656b9b67716491a7f266aa2dd618` |
| `fixed_case_studies/map_multistart/MANIFEST.json` | `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3` |
| `fixed_case_studies/negative_control/MANIFEST.json` | `5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d` |
| `fixed_case_studies/negative_transfer/MANIFEST.json` | `0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3` |
| `fixed_case_studies/parametric_sensitivity/MANIFEST.json` | `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` |
| `fixed_case_studies/posterior_predictive/MANIFEST.json` | `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476` |
| `fixed_case_studies/repeated_seeds/MANIFEST.json` | `f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3` |
| `fixed_case_studies/seasonal_diagnostics/MANIFEST.json` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` |
| `fixed_case_studies/stocks/provenance/MANIFEST.json` | `1ad01963a0d0dd5bb13f98b1d186c034924766437091bda8b422baec5c2d5dd3` |

Explicit root-file pins: `PROVENANCE.md` sha256
`f363c032370e0dea57b1e0b858aea2502f72c07c0187b00d792516b2bf8d46cc`;
`fixed_case_studies/stocks/config.py` sha256
`c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52`.

## Fixed point and provenance

`MANIFEST.json` + `SHA256SUMS` are committed with the package. `MANIFEST.json`
records `task_id` (T-038), `base_sha`
`5c4ceeaa33e312a1ff11626fefab000f3b0dbf30`, `code_head_sha`, the design /
zero-fit statement, every input path and sha256, every recomputed bundle
manifest sha256, every output/table sha256, the claims/table-decimal/gaps
counts, the non-claims and the fixed-point semantics.
`SHA256SUMS` records repo-root-relative paths and covers every package file
except itself, including `MANIFEST.json`, `README.md` and `DISCLOSURES.md`:
`sha256sum -c fixed_case_studies/p2_3_evidence/SHA256SUMS` from the repo root
is green. `MANIFEST.json` itself is inside `SHA256SUMS`; `SHA256SUMS` is the
only self-excluded file in the package. `code_head_sha` is the commit whose
tree contains `build.py`, `README.md`, `DISCLOSURES.md` and `generated/`; the
commit that adds `MANIFEST.json` and `SHA256SUMS` is its child and changes no
generated byte (`code_head_semantics` in the manifest).

Fixed-point ceiling: a coordinated rewrite of generated outputs +
`MANIFEST.json` + `SHA256SUMS` is not cryptographically detectable against a
determined editor; `--check` detects any single-file tamper, re-derives every
decimal from full precision, verifies every bundle manifest sha and exits
non-zero naming the affected row/claim. A clean clone verifies the committed
tables, manifests, input hashes and fixed point, but cannot re-hash the
gitignored upstream payloads (disclosed in each source bundle).

## P2-3 action-item checklist and PAPER handoff

- **P2-3/B-05/B-06 are NOT complete.** This package is the WORK evidence half
  only; PAPER must edit and build `paper/main/paper.tex` and `paper/jss/`.
- `DISCLOSURES.md` carries the six refreshed B-05 disclosures and the
  action-item checklist (which items now have generated evidence vs which
  remain PAPER prose/build only). It supersedes the T-026 `DISCLOSURES.md`
  prose for P2-3; T-026/T-027 remain historical evidence.
- PAPER should consume the nine `generated/main/*.tex` tables (or call
  `build.build(paper/main/generated)`), merge
  `generated/claims_draft_p2_3.json` into `paper/CLAIMS.json` (in addition to
  the T-026 historical draft) and apply the signed-decimal `strip_tex` +
  `DECIMAL` fix documented in `fixed_case_studies/paper_tables/README.md`.
- No `paper/**`, `paper/CLAIMS.json`, sealed bundle, T-026/T-027 package,
  `src/**`, frozen config, protocol or existing test is edited by this task.
