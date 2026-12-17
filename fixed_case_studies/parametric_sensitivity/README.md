# Parametric-transfer sensitivity inspection (T-036 / PLAN P1-11) — diagnostic bundle

- **Task:** T-036 (PLAN P1-11; `Vangja-project/REVIEW/PLAN.md:308-314`): compare the posterior mean with alternative approximations only if important transferred parameters show strong skewness or multimodality; done when either the sensitivity is run or inspection shows it is not needed (with rationale).
- **Pre-registered design:** `fixed_case_studies/parametric_sensitivity/DESIGN.md` (sha256 `cb82813864ea77e95e03ee1aebdf89aa6f4aa170bde1142fd9cda77afbc62d99`, `DESIGN.sha256` sidecar sha256 `9751716d7ad66c0f99f7ac8b40613812abe5dfea2ccf1c84a6e062a6f281d32d`), committed before any shape statistic; methodologist confirmed the design with no protocol amendment.
- **Bundle MANIFEST sha256:** `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` (`MANIFEST.json`).
- **Stage:** `fixed_case_studies/stocks/15_parametric_sensitivity.py` (stage label `parametric_sensitivity`, tests `tests/test_parametric_sensitivity.py`).
- **Base sha:** `f86934c4d54b6fe5117619a2644f229162c8df3c`; branch `work/T-036-p111-parametric-sensitivity`; code head sha `7685425163608fba5f02371549898ff4ff12469f`.
- **Diagnostic only:** no new fit, sampler (ADVI/MAP/NUTS), source/temp refit, alternative approximation, compared model, data fetch, network, GPU/HPC, results-tree write, or model/src/config/frozen/protocol edit.

## What was inspected

Retained source-posterior draws read-only from the T-021 stock confirmation tree and T-022 smart-home main tree, cross-checked against the sealed committed `section11/` and `section11_smart_home/` indices and diagnostics: 26 distinct source draw sets = 24 stocks origins (96 `source_posterior` rows = 24 origins × 4 config copies collapsed by recomputed declared-variable `source_draws_sha256`; 48 `transferred_prior` rows = 2 transfer configs per origin, 24 distinct digests) + 2 smart-home temperature draw sets (18 `source_posterior` rows over 3 split labels × 3 target seeds × 2 finalist configs collapsed to 2 distinct draw sets: `primary` and `origin_apr` share one, `origin_jul` distinct; 9 `transferred_prior` rows, 6 shared + 3 `origin_jul`). Declared transferred variables only: stocks `lt_0 - slope` (size 1) + `fs_0 - beta` (size 12) = 13 scalars × 24 origins = 312 scalar rows; smart home `fs_0 - beta` (size 10) × 2 draw sets = 20 scalar rows; total **332 scalar rows with 0 drops** (`accounting.csv`). No raw payloads, `.nc`, `.npz`, `.pkl`, posterior draws, units or forecasts are committed.

## Source usability gate (reused from covariance_comparison/compare.py:52-60)

- Strict thresholds: max R-hat < 1.01, min ESS-bulk > 400, min ESS-tail > 400, min BFMI > 0.3, 0 divergences, 0 max-tree-depth hits.
- **Stocks:** 24/24 sources are under-mixed / 0 usable; their shape statistics are **descriptive-only** on retained draws, not posterior skewness/multimodality evidence, and do not enter the mechanical trigger (`parameter_shape_summary.csv`, `protocol_gaps.csv` G-01).
- **Smart home:** 2/2 distinct temperature source draw sets are well mixed on these thresholds (`primary` = `origin_apr`; `origin_jul` distinct); diagnostics were recomputed from retained draws with `fit_info_sha256=null` (`protocol_gaps.csv` G-05).

## Pre-registered formulas, thresholds and mechanical rule

- Unitless adjusted Fisher-Pearson skewness `g1 = sqrt(n(n-1))/(n-2) * m3 / m2^(3/2)`; bias-corrected Fisher excess kurtosis `g2 = ((n-1)/((n-2)(n-3))) * ((n+1)(m4/m2^2 - 3) + 6)`; Sarle bimodality coefficient `BC = (g1^2 + 1)/(g2 + 3)`.
- Thresholds: `|g1| >= 1.0` strong skewness; `BC >= 5/9` bimodality heuristic; `flagged = strong_skew or bimodal`. Guards: n<3/n<4 -> insufficient_n; zero variance -> zero_variance; non-finite -> nonfinite; g2+3<=0 -> nonpositive_denominator (never divide).
- Rule: Every declared transferred scalar coordinate enters the per-source rule with no selection or re-weighting and no cross-source pooling. Evidence-eligible sources are those passing the strict source usability gate (max R-hat < 1.01, min ESS-bulk > 400, min ESS-tail > 400, min BFMI > 0.3, 0 divergences, 0 max-tree-depth hits). If n_evidence_eligible_sources == 0 or any evidence-eligible scalar has undefined g1 or BC -> inconclusive; else if any evidence-eligible source has a flagged scalar (|g1| >= 1.0 or BC >= 5/9) -> sensitivity_required; else -> sensitivity_not_required. Under-mixed stocks sources are descriptive-only and never enter the trigger.

## Mechanical decision

- **Decision:** `sensitivity_not_required` — parametric-transfer sensitivity not required by the pre-registered rule on evidence-eligible sources.
- **Evidence-eligible sources:** 2 source(s), 20 scalar cells; strong-skew flags 0, BC flags 0, either-flagged 0; max |g1| `0.11867723101905048`, max BC `0.3614820891903374`; undefined g1/BC 0/0.
- **Descriptive-only (under-mixed stocks) sources:** 24 source(s), 312 scalar cells; descriptive flags 0 (strong-skew 0, BC 0); max |g1| `0.7753171139848603`, max BC `0.4539101374166998`; not evidence of posterior skewness/multimodality and not in the trigger.
- **Rationale:** Pre-registered rule not triggered: 0/20 declared scalar cells flagged in 2 evidence-eligible source(s) (no |g1| >= 1.0 and no BC >= 5/9; max |g1|=0.11867723101905048, max BC=0.3614820891903374); 24 under-mixed source(s) (312 scalar cells, 0 descriptive-only flagged) are descriptive only and do not enter the trigger. Outcome is scoped to the 2 usable smart-home temperature draw sets; stock shape statistics are descriptive-only and no alternative approximation was run.
- **Smallest decision (when required/inconclusive):** ``.
- **Explicit no-change statement:** `no_fit=true`, `no_alternative_approximation_run=true`, `model_change_applied=false`, `protocol_amendment=false`; no alternative approximation or compared model was run.

## Residual risk and limits

- 24/24 stocks sources are under-mixed (0 usable under the strict gate); stock shape statistics are descriptive draws only with no posterior-validity claim and do not establish absence of skewness/multimodality for stock transfer.
- Only 2 distinct smart-home temperature source draw sets exist over 3 split labels (primary and origin_apr share one set, origin_jul is distinct); both are from the same temperature model and seed 42 with overlapping context windows, not independent studies or populations.
- Inspection is marginal-only; joint dependence and joint multimodal structure were not tested; shape point estimates use autocorrelated MCMC draws with no uncertainty intervals.
- Smart-home diagnostics are recomputed from retained draws with fit_info_sha256=null (no fit-info sidecar).
- Sarle BC is a moment-based heuristic not calibrated for these posteriors and can be driven by skewness or heavy tails.
- No alternative approximation or compared model was run; no fit/model/src/config change occurred; one frozen source panel only.
- No covariance, calibration, coverage, CRPS, PIT, sharpness, interval-validity, accuracy, significance, causal, selection, ranking, re-scoring, seed-distribution, section-11, new-confirmation or paper claim.
- Retained source draws are machine-local and gitignored; clean-clone verification is limited to committed index hashes, tables, frozen inputs and the fixed point; coordinated bundle rewrites have the documented fixed-point ceiling.

## Explicit non-claims

- No new fit, refit, sampler (ADVI/MAP/NUTS) or target/source fit was performed.
- No data fetch, network, GPU or HPC was used; no protocol/frozen/config/src/model change was made.
- No alternative approximation or compared model was run; moment matching is not validated and future sensitivity need is not ruled out.
- No posterior-validity or absence-of-skewness/multimodality claim is made for the 24 under-mixed stocks sources; their shape statistics are descriptive-only.
- Sarle BC is a moment-based heuristic, not a multimodality test, not calibrated for these posteriors, and can be driven by skewness or heavy tails.
- Inspection is marginal-only; joint dependence, joint multimodality and covariance structure are not tested; shape point estimates use autocorrelated MCMC draws with no uncertainty intervals.
- Decision scope is the 2 usable smart-home temperature draw sets (same model/seed, overlapping context windows; not independent studies/populations).
- No covariance or joint-vs-marginal transfer claim (T-034 no_empirical_claim).
- No calibration, coverage, CRPS, PIT, sharpness or interval-validity claim (P2-1).
- No seasonal-potential claim (P1-8); no forecast accuracy, significance, multiplicity, causal or seed-distribution claim.
- No configuration selection, ranking or re-scoring; no section-11 or new-confirmation claim; no paper/** or CLAIMS.json edit.
- One frozen source panel only (24 stock origins / 2 smart-home draw sets); no cross-source pooling.

## Files and reproduction

| file | sha256 |
|---|---|
| `DESIGN.md` | `cb82813864ea77e95e03ee1aebdf89aa6f4aa170bde1142fd9cda77afbc62d99` |
| `DESIGN.sha256` | `9751716d7ad66c0f99f7ac8b40613812abe5dfea2ccf1c84a6e062a6f281d32d` |
| `accounting.csv` | `8a73b81fb76fa94d65b92d9a476b8ef61e1bf2ba887576244a199e3d81792148` |
| `failures.csv` | `351d126df604ae52ed6d44ccdb2c6e594e1ae390e910796259fd4bf1b67b73a4` |
| `parameter_shape_summary.csv` | `0abe27e8b565f320a726591942c50e36bba6bf4e701dd155c674edb82f5614da` |
| `protocol_gaps.csv` | `9069d4e058ca4e85df499eb748f4c7fc6c7a2b514b8de73bc5b2de90b8891ff3` |
| `sensitivity_decision.json` | `f1b630d68c24f8796f4daf86616f2734649ca4bb82a6dd9f5fc012a48c09323a` |
| `source_inventory.csv` | `260d776d2417e14e3fa473358d317279e3abd73ff3145016b4f23b091eaee272` |
| `summary_by_source.csv` | `729ce2c08cdc54240ae56d9797b9d344378d50d933a4ac6feb6c7a327b2d40ce` |
| `MANIFEST.json` | `0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb` |

```bash
uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --preflight
uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --plan
uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --build
uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --collect
uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --check
```

`--check` verifies DESIGN sha/sidecar, frozen input hashes, sealed-bundle `SHA256SUMS`, input digests, accounting/counts, thresholds/decision wiring, deterministic byte-identical table recomputation when the machine-local retained source trees are present, and the MANIFEST/SHA256SUMS fixed point; it exits non-zero naming the row/cell/source/field on mismatch and never writes the bundle or results tree. A clean clone cannot read the gitignored retained draws, so clone verification is limited to committed index hashes, tables, frozen inputs and the fixed point; a coordinated rewrite of all tables + MANIFEST + README + SHA256SUMS has the documented fixed-point ceiling.
