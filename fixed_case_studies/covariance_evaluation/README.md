# Joint-vs-marginal covariance-transfer evaluation (T-034 / P1-3)

- **Task:** T-034 (PLAN P1-3, PROTOCOL §8).
- **Frozen design:** `fixed_case_studies/covariance_comparison/DESIGN.md` (sha256 `3d6d30d0f129a2dc360538287e8944fbb4df408d4df79ec3f95327ab9450ba11`, committed at T-023 before any marginal fit; no amendment).
- **Bundle MANIFEST sha256:** `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` (`MANIFEST.json`).
- **Stage:** `fixed_case_studies/stocks/13_covariance_comparison.py` (stage label `covariance_evaluation`, tests `tests/test_covariance_evaluation.py`).
- **Base sha:** `85e07d0ff1a5f4604dbeb4c5629ace7d75a2ec72`; branch `work/T-034-p13-covariance-eval`; fit-run commit `c1267b05f930d46f649e1ad3cf10b55b6854dc69`.

## What was run

Exactly the 48 frozen marginal MAP target cells = 24 frozen confirmation origins x 2 marginal twins (`seasonal_reg_on_marginal`, `transfer_only_marginal`; `tune_method='parametric'`), with the frozen joint-comparator target seeds (`seed_for(oi,0)=42+100*oi`, `seed_for(oi,2)=44+100*oi`), the 24 cached NUTS `^GSPC` source triples reused read-only (no source refit), `save_uncertainty=True` emitting the §11 set per cell, and a separate gitignored results tree (`fixed_case_studies/stocks/results/covariance_evaluation/`). No joint comparator was refitted or re-derived (48/48 joint units match `confirmation/cells.csv` and 48/48 joint priors match `section11/index.csv`; 24 unique priors verified identical at each origin); no confirmation re-scoring, no selection/ranking/re-scoring, no data fetch, no network, no GPU/HPC, no paper edit.

## Pre-declared classification

**Selected outcome: `no_empirical_claim` — no empirical covariance claim.** `classification.csv` reports all four PROTOCOL §8 options with numbers, including the descriptive forecast contrast (file-drawer condition). The fourth-row qualifier is:

> attempted; no source posterior meets the usability gate, so no covariance evidence exists

- Pre-declared gate evidence: 0 of 24 reused sources pass the strict usability gate (max R-hat < 1.01, min ESS-bulk/tail > 400, min BFMI > 0.3, 0 divergences, 0 tree-depth hits), so `covariance_usable=false` and `covariance_meaningful=false`; 24 of 24 origins pass the per-origin correlation thresholds (max |rho| >= 0.30 and median |rho| >= 0.10), but 0 of 24 count toward the covariance leg / satisfy the combined per-origin rule (requires a usable source). `main` is unreachable in this MAP-only design (calibration and robustness untested; `transfer_only` carries a prior-width confound).

## Descriptive point-forecast contrast (not a covariance or significance claim)

Difference definition: `rel_mae(marginal) - rel_mae(joint)`; positive favours the joint arm. Paired units: 22842 (exclusions: joint 0, marginal 0; non-finite: joint 0, marginal 0; joint-only 0, marginal-only 0; unexplained unpaired 0). Drop-down table `paired_summary.csv` / `paired_summary.json`:

| scope | n_units | median joint Rel-MAE | median marginal Rel-MAE | median diff | IQR (q1, q3) | prop diff>0 | prop |diff|>1e-3 | bootstrap 95% (descriptive) | sign agreement |
|---|---|---|---|---|---|---|---|---|---|
| pooled | 22842 | 1.8015031618438049 | 1.5482720649544948 | -0.061600697155400286 | (-0.7876288854759614, 0.1538295012891424) | 0.38849487785658 | 0.9757902110147973 | [-0.1805190585559643, -0.016669038510577692] (n_iter 2000, seed 0, block_by half_year) | True |
| twin:seasonal_reg_on_marginal | 11421 | 1.5534832143512014 | 1.5805579526762243 | -0.018005090517550393 | (-0.16951388882478968, 0.14326816649450835) | 0.4292093511951668 | 0.9941336135189563 | [-0.12405918532254334, 0.04348163807410529] (n_iter 2000, seed 0, block_by half_year) | False |
| twin:transfer_only_marginal | 11421 | 2.2071140005189123 | 1.5171666920048417 | -0.44347625515568867 | (-1.5386320008999164, 0.17171449406315964) | 0.3477804045179932 | 0.9574468085106383 | [-0.8672388011586021, -0.1403903179665224] (n_iter 2000, seed 0, block_by half_year) | True |

- `practical_gain` (both per-twin paired medians > 0) = **False** — descriptive Boolean only; it does not change the classification and is never attributed to covariance.
- `sign_disagreement_across_twins` = **False**.
- Pre-declared sign-aware wording: *the paired median and the difference of per-arm medians disagree in sign for ['seasonal_reg_on_marginal']; no practical-gain wording*.
- The two-way block bootstrap resamples series and half-year origin blocks as sets (15 distinct non-empty block subsets); the interval is descriptive, not a nominal confidence interval or p-value. Per-origin medians are in `paired_summary.csv` (`kind=origin`) so a single origin cannot drive the pooled number unnoticed. The twin-pooled median double-counts each series x origin across the two twins and is descriptive only. No seed averaging is formed.

## Covariance summary (24 unique joint priors)

Pooled joint off-diagonal |rho| quantiles: {"max_abs_offdiag": 0.9448975085500221, "median_abs_offdiag": 0.16951879370750744, "n_pairs": 1872, "prop_abs_offdiag_ge_0p30": 0.297008547008547, "quantiles_abs_offdiag": {"q0": 6.210276088572958e-05, "q100": 0.9448975085500221, "q25": 0.0768842507418198, "q50": 0.16951879370750744, "q75": 0.33885072293868207}} (`covariance_summary.json`). Per-variable blocks are in `covariance_summary.json` (`pooled_prior_quantiles.per_variable`); the trend slope block is 1x1 and has no off-diagonal pairs by construction. `covariance_per_origin.csv` lists all 24 origins: 24/24 pass the correlation thresholds and 0/24 count toward the covariance leg (`correlation_rule_holds` = correlation thresholds only; `counts_toward_covariance` = `source_usable` AND `correlation_rule_holds`, the DESIGN.md §6 combined rule; plus the source diagnostics). This describes the joint *prior* each target fit received, not covariance preservation in the target posterior.

## Protocol §8 save items and gaps

| item | status | evidence / reason |
|---|---|---|
| source_posterior_draws | met | 24 unique cached NUTS source posteriors verified against section11/MANIFEST.json digests; all 48 marginal cells emit and record source_posterior_<tag>.nc (source_posterior_sha256 in cells.csv). reused read-only from T-021; no source refit; sources are under-mixed (0/24 pass the strict usability gate) |
| inference_diagnostics | met | section11/diagnostics.csv (24 source rows) verified 0/24 passing the strict gate; each marginal manifest records fit_info.method=mapx and map_diagnostics. source diagnostics are the frozen committed diagnostics; target diagnostics are MAP optimizer diagnostics, not MCMC diagnostics |
| covariance_and_correlation_matrices | met | 24 unique joint prior payloads (label prior_from_idata_mvn) carry joint and per-variable covariance/correlation matrices; covariance_summary.json and covariance_per_origin.csv summarize them; per-origin joint matrices identical across twins. these are properties of the transferred joint prior the target fit received, not covariance-preservation evidence |
| transferred_prior_covariance | met | joint transferred-prior covariance present for the 24 unique joint priors; the marginal arm is independent mean/sd by construction and records structural_gaps=joint_covariance_not_used in every transferred_prior_<marginal_tag>.json. the marginal twin carries no joint covariance by definition; the structural gap is explicit, not omitted |
| forecasting_results | met | 48 marginal MAP cells (units + forecasts + manifests) paired with the 48 frozen joint comparator unit panels; paired_summary.json/csv report per-twin, per-origin and pooled medians with the descriptive block-bootstrap interval. descriptive point-forecast contrast only; no significance, selection or re-scoring claim |
| calibration_and_uncertainty_results | unmet | every target fit is MAP (fit_info.method=mapx); predictive_draws are labelled map_residual_heuristic, not posterior predictives; no coverage, CRPS, PIT, sharpness or interval-validity result. PROTOCOL §8 calibration and uncertainty save item is unmet because targets are MAP (DESIGN.md §8 non-claim 8); the §11 uncertainty files were emitted but are not posterior-predictive evidence |
| classification | met | classification.csv reports all four PROTOCOL §8 options; selected no_empirical_claim: attempted; no source posterior meets the usability gate, so no covariance evidence exists. pre-declared outcome before any marginal fit; all four rows reported with numbers including the descriptive forecast contrast (file-drawer condition) |

## MAP optimizer diagnostics

`map_optimizer_diagnostics.csv` reports termination status, objective and gradient norm for all 48 marginal and all 48 joint comparator cells (96 rows; marginal success 47/48, joint success 45/48). The arms start from different initvals (the joint slope is a `Deterministic`), so any systematic arm difference in termination is a limitation and caps covariance-attributable wording.

## Limitations and non-claims

- 0/24 reused NUTS sources pass the strict usability gate (max R-hat 1.074-1.459, min ESS-bulk 4.35-37.7, 974-992/1000 max-tree-depth hits), so covariance_usable=false and the pre-declared outcome is no_empirical_claim before any marginal fit.
- The 48 marginal cells buy only the descriptive point-forecast contrast; a null or negative forecast result is not evidence about covariance-preserving transfer in general.
- Every target fit is MAP (mapx), so PROTOCOL §8's calibration and uncertainty save item is unmet; the emitted predictive_draws are labelled map_residual_heuristic and are not posterior predictives.
- The individual-pooling joint arm (transfer_only) places a Normal layer on the MVN location, so its prior is about sqrt(2) wider than the marginal twin's; transfer_only is descriptive only and covariance-attributable wording is scoped to seasonal_reg_on.
- The paired units are dependent (repeated series, overlapping 365-day origins, shared market shocks); the two-way block bootstrap resamples series and half-year blocks as sets and is descriptive only. The twin-pooled median double-counts each series x origin across the two twins and is descriptive only.
- Smart-home covariance evidence is not part of this stock design; no paper/** or CLAIMS.json claim is made.
- MAP optimizer diagnostics (termination status, objective, gradient norm) for all 48 marginal and 48 joint comparator cells are reported in map_optimizer_diagnostics.csv; the arms start from different initvals (the joint slope is a Deterministic), so any systematic arm difference in termination is a limitation and caps covariance-attributable wording.
- No nominal significance claim: the two-way block bootstrap interval is descriptive; no p-value, no 'significant'/'confirmed' wording (DESIGN.md §8.1).
- No calibration claim: every target fit is MAP (mapx), no posterior predictives; no coverage, CRPS, PIT, sharpness or calibration-by-horizon evidence (DESIGN.md §8.2).
- No covariance-preservation claim from point forecasts: the covariance evidence is only the joint prior's correlation summary, a property of the prior the target fit received (DESIGN.md §8.3, §8.7).
- No well-mixed-source claim: all 24 reused NUTS sources fail the strict usability gate (0/24 usable); the covariance is the prior each fit received, not a stable source posterior (DESIGN.md §8.4, §8.9).
- No selection claim: the selected configuration stays seasonal_reg_on; no twin enters stocks.CONFIGS, MAIN_MATRIX, TARGETED, CONFIRMATION_CONFIGS or SELECTED_CONFIG (DESIGN.md §8.5).
- No claim from the parametric arm alone: the marginal twin exists only to contrast the joint prior and is not a new candidate model (DESIGN.md §8.6).
- No 'preserved' wording: a meaningful joint-prior correlation summary would be a property of the transferred prior, not target-posterior covariance preservation (DESIGN.md §8.7).
- Unmet PROTOCOL §8 save item: calibration and uncertainty results cannot be supported because targets are MAP; map_residual_heuristic draws are not posterior predictives and are never cited as uncertainty evidence (DESIGN.md §8.8).
- No transfer-strength claim from under-mixed sources; covariance-attributable wording is scoped to seasonal_reg_on, while transfer_only carries a prior-width confound (DESIGN.md §3, §7, §8.9).
- No accuracy, calibration, coverage, CRPS, PIT, sharpness, interval-validity, covariance-preservation, significance, selection, causal, seed-distribution, §11-uncertainty-validity, new-confirmation or paper/CLAIMS.json claim is made; the bundle reports only the pre-declared classification and the descriptive point-forecast contrast.

## Files and reproduction

| file | sha256 |
|---|---|
| `cells.csv` | `ecdaddf2a56234f42d1739de4c08eaf293d66b7985ac9477db7f6ccd188ba044` |
| `classification.csv` | `38e6d36c9b81b5956bf64dd35fe85f549e8a7a555b55b83b06bb34dae12491bd` |
| `covariance_per_origin.csv` | `f0da7bf1173c9cdd0860c03c7f89e2e1fc1dbad1b5ee36e0739dace83306e295` |
| `covariance_summary.json` | `919acfa6e4a5a5fae82e590338b9fb15045ab75a4c16a65c441c7bb3c6742411` |
| `failures.csv` | `ae0bb8752bd2a04ac63226db3ddd2460033d60a158a50db4d7eae047ea127164` |
| `joint_verification.csv` | `9ee5a95fe451a163b535cb0ebd3e90b00cb47106204e7e4ac1000e4db3b1c35a` |
| `map_optimizer_diagnostics.csv` | `80387dba996a690c5792f3181f673e92be8d2ef9225ecac681ced3ffad91cc49` |
| `paired_summary.csv` | `a72418bbeda04ca86f638ec382d54d21c65fd9c064fbe1e6757262e990d3fbdd` |
| `paired_summary.json` | `7b932fc4d20f8719e445d8c7b51dca949b64725711415cf5489884e2cdf06a29` |
| `pairing_accounting.csv` | `e9e7da09951690db6f4500c7a38839f0a042f8b89f93e45712b59670e8da74af` |
| `protocol_gaps.csv` | `5e5589d268d6d633e8a504a763db03a42cd6db2e9c78f30f31c02e983dd3bb30` |
| `MANIFEST.json` | `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f` |

Raw units/forecasts/uncertainty payloads are gitignored and machine-local under `fixed_case_studies/stocks/results/covariance_evaluation/`; this bundle commits only the thin tables, MANIFEST and SHA256SUMS. Reproduce:

```bash
uv run python fixed_case_studies/stocks/13_covariance_comparison.py --preflight
uv run python fixed_case_studies/stocks/13_covariance_comparison.py --plan
uv run python fixed_case_studies/stocks/13_covariance_comparison.py --run --resume --progress-file fixed_case_studies/stocks/results/covariance_evaluation/progress.json
uv run python fixed_case_studies/stocks/13_covariance_comparison.py --collect
uv run python fixed_case_studies/stocks/13_covariance_comparison.py --check
```

`--check` verifies the frozen DESIGN sha, frozen input hashes, accounting, deterministic byte-identical table recomputation when the machine-local results tree is present, and the MANIFEST/SHA256SUMS fixed point (`MANIFEST.json` + `SHA256SUMS` are the only self-excluded files; a coordinated rewrite of all tables+MANIFEST+README+SHA256SUMS has the same disclosed fixed-point ceiling as other frozen bundles).
