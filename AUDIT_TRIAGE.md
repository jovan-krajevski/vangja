# AUDIT_TRIAGE — human-ordered audit triage and repair (D-065, T-039)

Base: `0c79e181088c1ce4f1ece450f4f7edbef8140b7d` (PR-071 merge, `vangja_loop_20261018`).
Branch: `paper/T-039-audit-repair`. Formal AUDIT cycle 1 was aborted by D-065; the
cycle-1 finder records were treated as leads only. No formal `verify`/`synthesise`/
`adjudicate`/`DECIDE`/calibration/audit gate was run for this triage.

Input register: `.pi/audit/cycle-1/findings.json` — 112 records, of which
**33 are S0/S1 (1 S0 + 32 S1)**. The 33 records deduplicate to **25 unique
finding groups** (8 records are cross-workstream repeats). Every original S0/S1
ID appears in the table below. Triage classification counts:
**9 confirmed-code, 5 confirmed-experiment, 10 confirmed-paper, 1
environment-only, 0 false-positive/obsolete**. S2/S3 findings were out of
scope; no finding was silently dropped.

## 1. S0/S1 triage table

| ID(s) | Sev | Classification | Evidence (base reproduction / verification) | Fix applied or residual |
|---|---|---|---|---|
| S-001 | S0 | confirmed-code | `linear_trend.py` partial no-transfer branch set `slope_shared = 0` and `delta_shared = 0` (lines 539/581); probe showed `slope_shared` absent from `free_RVs`. | **Fixed code** (`src/vangja/components/linear_trend.py`): free `Normal(slope_mean, slope_sd)` `slope_shared` and `Laplace(delta_mean, delta_sd)` `delta_shared`; regression test `tests/test_audit_triage.py::test_s001_partial_pooling_shared_slope_and_delta_are_free_rvs`. **Residual:** frozen `no_transfer`/`context_group` arms and contrasts involving them were produced by pre-fix code and were not refitted; qualified in `paper/main/paper.tex` and `fixed_case_studies/README.md` §3.19. |
| S-002 | S1 | confirmed-code | Individual-pooling `prior_from_idata` branches wrapped the shared MVN draw as location plus `Normal(sigma=posterior_sd)` / `Laplace(scale=posterior_scale)`, doubling variance and diluting covariance; probe showed `sd=sqrt(2)*source_sd`. | **Fixed code** in `linear_trend.py`, `fourier_seasonality.py`, `flat_trend.py`, `normal_constant.py`, `uniform_constant.py` (individual pooling uses independent marginal priors at the source posterior mean/scale); tests `test_s002_individual_prior_from_idata_uses_marginal_mean_and_sd`, `test_s002_fourier_individual_prior_from_idata_matches_source_moments`, and parametrized `test_s002_other_components_individual_prior_from_idata_use_marginal_moments` covering FlatTrend/NormalConstant/UniformConstant (RV-074 F8), plus moment assertions for Fourier `mu`/`sd` and individual-delta Laplace `loc`/`scale` (`test_s002_individual_delta_prior_from_idata_uses_marginal_laplace_moments`). The PROTOCOL §11 transferred-prior writer (`common.save_uncertainty_artifacts` + `TimeSeriesModel.individual_prior_from_idata_vars`) now fails closed for individual-pooling `prior_from_idata` cells instead of labelling the unused joint MVN as the prior used, with regression test `test_individual_prior_from_idata_section11_writer_fails_closed`; existing joint-artifact tests use a partial-pooling fixture so they exercise the joint path. **Residual:** frozen `transfer_only` arm, four-arm arm 2 and contrasts involving them were not refitted; paper/README qualified. Joint covariance claim now explicitly restricted to shared-vector (complete/partial) paths. |
| S-003 | S1 | confirmed-code | `pm.Potential` used `slope - slope_mean/slope_mu` under `delta_side="left"` where source transfer target is end-of-history `slope + sum(delta)`; probe gave non-zero penalty at matching end slope. | **Fixed code** in `_complete_definition`/`_partial_definition`/`_individual_definition`; test `test_s003_left_side_potential_zero_at_matching_end_of_history_slope`. **Residual:** the left-side parametric and individual-marginal branches still centre the base slope prior on end-of-history moments while also using the raw delta prior mean (double-counting `sum(delta)`); disclosed in `paper/main/paper.tex` limitations and README §3.19. Frozen stocks/mechanism/device models use `delta_side="right"` (unaffected); only the left-side potential is claimed corrected. |
| M-001 / D-002 / E-002 | S1 | confirmed-experiment | `smart_home/config.py:train_test_for_split` sliced only `ds < train_end`; `origin_jul` trained 2016-01-01..2016-06-30 (182 days) instead of declared 2016-04-01..2016-06-30 (91 days); same pattern in `02_select_hyperparams.py`, `04_run_baselines.py`, `10_posterior_predictive.py`, `14_seasonal_diagnostics.py`. | **Fixed code**: `train_test_for_split(train_end, train_start=...)` and all callers honor both split endpoints; `02_select_hyperparams.py` passes declared train starts; regression test `test_m001_train_test_for_split_honors_train_start`. **Residual:** frozen smart-home `origin_jul` cells were not refitted; `paper/main/paper.tex` and README §3.7/§3.19 disclose the 182-day frozen window. |
| M-002 / E-001 | S1 | confirmed-experiment | Selection default origins were `["2016-04-01","2016-07-01"]`; the 2016-07-01 frame trained on 2016-01-01..2016-06-30, overlapping the primary 260-day test horizon on 91 days, and `prior_selection/run.py` pooled both temperature frames. | **Fixed code**: added `SMART_HOME_SELECTION_CUTOFFS = ["2016-04-01"]`; `prior_selection/run.py` selects only those; `02_select_hyperparams.py` defaults to `2016-04-01` and rejects cutoffs after the primary test start; test `test_m002_selection_cutoffs_end_before_primary_test_start`; `tests/test_prior_selection.py` deliberately updated to assert selection never reaches test-horizon cutoffs. **Residual:** frozen selected hyperparameters/context priors were not re-selected; disclosed in paper, `HYPERPARAMETER_SELECTION.md`, `smart_home/best_hyperparams.md`, README §3.7/§3.19. |
| M-003 / D-001 | S1 | confirmed-code | Model `_make_future_df` ended at `ds_max + horizon`; at non-trading-day origins `ds_max < split_date`, dropping 1–2 trailing test days while baselines scored full window; `common.unit_metrics` inner-merged silently. | **Fixed code**: `stocks/runner.py:forecast_horizon` adds `split_date - ds_max` gap; used by `runner.run_cell`, `08_map_multistart.py`, `10_posterior_predictive.py`, `17_scaling_sensitivity.py`; `common.unit_metrics` raises a named `ValueError` if a target test date is missing; test `test_d001_forecast_horizon_extends_to_split_date_and_rejects_missing_dates`. **Residual:** frozen affected units (12/96 confirmation cells across 3/24 origins; development similarly) were not refitted; paper and README §3.19 qualify the "identical windows" wording. |
| P-001 | S1 | confirmed-experiment | Calibration bundle Class A panel is 10 mean-field ADVI cells at fixed n=2000 iterations; committed ELBO trace had not settled and posterior-mean forecasts are far from MAP medians; near-one coverage reflects very wide pre-convergence intervals. | **No refit performed; sealed calibration bundle left read-only.** Added explicit convergence caveat and retraction of "calibration evidence" reading in `paper/main/paper.tex` calibration discussion and `paper/jss/paper.tex` limitations; fixed_case_studies/README §3.16/§3.19 qualify the 10-cell panel as a descriptive stored-artifact diagnostic with no calibrated-interval validity claim. Residual limitation recorded. |
| P-002 | S1 | confirmed-code | `TimeSeriesModel.predict_uncertainty` MCMC/VI branch quantiled conditional-mean draws without reading `sigma`; probe showed width 0.021 vs 0.399 with observation noise. | **Fixed code** (`src/vangja/time_series.py`): each posterior draw adds `sigma_draw * eps` in model scaled units before quantiles; docstring, `docs/source/uncertainty.md`, and JSS API prose updated; regression test `test_p002_predict_uncertainty_adds_observation_noise`. Frozen MAP-heuristic draws were already labeled non-posterior-predictive and unaffected. |
| P-003 | S1 | confirmed-paper | Notebook checklist cell 53 claimed "All models converged" / "Fitted models reproduce observed data" while its own stored baseline output reports R-hat/ESS False and max tree depth; fits lacked `random_seed`/`target_accept`. | **Fixed docs** (`docs/source/notebooks/10_bayesian_workflow.ipynb`): checklist now reports stored convergence failures honestly and labels PPC as visual only; code cells pass `random_seed=42`, `target_accept=0.9`, longer sampling; note in §3. No notebook re-execution was performed (stored outputs remain illustrative and are disclosed as such). |
| P-004 | S1 | confirmed-code | `fixed_case_studies/hyperparams/ts_cv.py` compared scaled predictions with raw held-out `y`, misaligned multi-series held rows by row index, and omitted observation noise; probe gave CRPS 99.194 on synthetic minmax data. | **Fixed code**: `predictive_draws` adds per-draw observation noise; `score_fold` aligns per-series dates, scales truth with `common.per_series_scale_params`/`scale_y`, and scores in one space; tests `test_p004_score_fold_aligns_scaled_truth_for_multi_series`, `test_p004_predictive_draws_include_observation_noise` (1000 draws / 3000 noise samples, tolerance 0.03 — RV-074 F5). Historical CRPS cross-checks in `smart_home/best_hyperparams.md` and README are withdrawn as evidence; not rerun. |
| D-003 / R-005 | S1 | environment-only | Main checkout `fixed_case_studies/stocks/data` has 388 files / 383 ticker entries / 1 universe file vs frozen 614 files / 562 ticker CSVs / 24 universes (digest `177107be...`); four bundle checks fail in this checkout. | **No fetch, no fabrication.** Classified environment-only; data tree left untouched; paper reproducibility and README §3.19 disclose the partial local data tree; clean-clone bundle checks remain the documented verification path. |
| D-004 / R-003 | S1 | confirmed-experiment | `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.sha256` is a bare 64-hex digest (no filename), so `sha256sum -c` and the protocol-hashes gate failed though `common.load_confirmation_origins` accepts it. | **Sidecar not modified** (frozen protocol path). **Fixed harness** (`.pi/extensions/verify/gates.ts`): protocol-hashes resolves a bare-digest sidecar to the sibling `.csv`/`.json` target; node test `artifacts-complete accepts object-shaped files and bare-digest sidecars without crashing`. **Residual:** standard `sha256sum -c` still fails on the frozen bare sidecar (disclosed in PR/README §3.19). |
| I-001 | S1 | confirmed-code | `common.two_way_block_bootstrap` used `.isin(s) & .isin(b)`, collapsing duplicate resample multiplicities (probe median 0.3616 vs multiplicity-preserving 0.2437). | **Fixed code** (`fixed_case_studies/common.py`): multiplicity-weighted resampling preserves duplicate draws; test `test_i001_bootstrap_preserves_duplicate_resamples`. **Residual:** frozen confirmation/negative-control paired intervals were not recomputed and are qualified in paper/README as understating spread. |
| I-003 / E-003 | S1 | confirmed-code | `baselines.evaluate_baselines` caught exceptions / non-finite or wrong-shape forecasts and substituted persistence with no column, count or manifest field; ARIMA/HW helpers did the same internally. | **Fixed code** (`fixed_case_studies/baselines.py`): `fallback`/`fallback_reason` columns on forecasts/unit rows, contextvar collector for helper-internal fallbacks, per-baseline counts and `baseline_fallbacks` in the manifest; test `test_i003_failing_baseline_records_fallback_columns_and_manifest`. **Residual:** frozen baseline manifests predate accounting and cannot be audited for fallback counts; best-baseline comparison qualified in paper/README. |
| R-001 / C-001 | S1 | confirmed-paper | All 14 cited artifact manifests carry no `repro_command`/numeric expected-value block; audit reproduce-headline gate fails 3/3; confirmation manifest generators were gitignored T-012 task-local scripts. | **Cannot edit sealed manifests or invent generators.** Residual disclosed in `paper/main/paper.tex` reproducibility paragraph, `paper/jss/paper.tex` limitations and README §3.19; committed bundles remain verifiable via SHA256SUMS/`--check` and claims registry, but the automated reproduce-headline check cannot re-execute headline claims from the bundle alone. |
| R-002 | S1 | confirmed-paper | `examples/jss/BLOCKS.json` and `fixed_case_studies/jss_paper/MANIFEST.json` pinned old manuscript hash `4a9c...`/line ranges; audited manuscript hash was different; `jss_paper/build.py --check` trusted BLOCKS instead of hashing local manuscript. | **Fixed**: updated `examples/jss/API_CONFORMANCE.md` line pin; regenerated `examples/jss/BLOCKS.json`/README/MANIFEST/SHA256SUMS at final manuscript hash `59a6e721...`; `fixed_case_studies/jss_paper/build.py` now verifies the local `paper/jss/paper.tex` hash when present; re-froze `fixed_case_studies/jss_paper/MANIFEST.json` + `SHA256SUMS`; updated the literal hash test in `tests/test_jss_examples.py` deliberately; added `test_jss_local_manuscript_hash_mismatch_is_rejected` covering mismatch rejection and the clean-clone/matching branches (RV-074 F8). |
| R-004 | S1 | confirmed-code | `.pi/extensions/verify/gates.ts` crashed on object-valued `manifest.files` in `.pi/artifacts/f7-review-bounce/manifest.json` and only globbed lowercase `manifest.json`, never validating cited `fixed_case_studies/**/MANIFEST.json` bundles. | **Fixed harness** (`.pi/extensions/verify/lib.ts`, `gates.ts`): normalize array/object declared files and missing fields; safely enumerate; validate cited bundle manifests via sibling `SHA256SUMS` or declared output hashes; `SHA256SUMS` targets now resolve repo-root-first then bundle-dir and fail closed if neither matches (RV-074 F2, fixing the repo-root-relative `mechanism/summary` case); added node regression tests including a cited bundle with repo-root-relative `SHA256SUMS` plus tamper failure. No formal audit gate run (D-065). |
| R-006 | S1 | confirmed-experiment | `fixed_case_studies/parametric_sensitivity/MANIFEST.json` records host-absolute retained-source roots from the T-036 worktree; its committed `--check` failed on `smart_home_results_root`. | **Fixed checker** (`fixed_case_studies/stocks/15_parametric_sensitivity.py`): `_normalise_retained_roots` canonicalizes host-absolute recorded roots to repo-relative for comparison; test `test_r006_normalise_retained_roots_maps_host_absolute_paths`; `15_parametric_sensitivity.py --check` now returns `ok: true`. Sealed manifest left byte-identical (residual portability of its raw strings disclosed). |
| H-001 | S1 | confirmed-paper | Smart-home notebook cells 43–44 called an in-package Vangja `FlatTrend+FourierSeasonality` fit "Prophet" and compared "Vangja vs Prophet". | **Fixed docs** (`docs/source/notebooks/01_case_study_smart_home.ipynb`): prose and code variables relabeled "Prophet-like Vangja baseline", explicitly not the official Prophet package; no fabricated official-Prophet result. |
| H-002 | S1 | confirmed-paper | `case_studies/{stocks,smart_home}/run_{prophet,timeseers}.py` fit Vangja components only, while `case_studies/README.md` documented them as official Prophet/TimeSeers baselines. | **Fixed docs/scripts labels**: README and script print/doc labels now say "Prophet-like/TimeSeers-like Vangja configuration (not the official package)"; legacy result-folder names retained with explanatory comments. |
| C-004 | S1 | confirmed-paper | `FourierSeasonality` partial pooling uses `HalfNormal(sigma=beta_sd/shrinkage)` for `beta_sigma` while both manuscripts stated HalfCauchy; `LinearTrend.slope_sigma`/delta use HalfCauchy. | **Fixed manuscripts and documented code reality**: `paper/main/paper.tex` equations/prose and `paper/jss/paper.tex` pooling section now state Fourier scale factor is HalfNormal while trend slope/changepoint remain HalfCauchy; regression test pins the prior families `test_c004_fourier_partial_scale_is_halfnormal_and_trend_is_halfcauchy`. Frozen results unchanged (they used the HalfNormal code). |
| L-001 | S1 | confirmed-paper | Main/JSS novelty claims said per-component pooling controls were absent from the ecosystem, but pinned TimeSeers exposes per-component `pool_type`/`pool_cols` (only individual pooling is absent). | **Fixed paper text** in `paper/main/paper.tex` contributions/Extending TimeSeers and `paper/jss/paper.tex` abstract/contributions/design: credits TimeSeers per-component pooling and narrows contribution to individual (ungrouped) pooling and independent per-parameter pooling/noise choices. |
| L-002 | S1 | confirmed-paper | JSS design principles said both Prophet and TimeSeers use an implicit fixed-list component decomposition, while TimeSeers already exposes composable component classes with operator overloading. | **Fixed paper text** (`paper/jss/paper.tex` design principles): only Prophet uses the implicit fixed list; TimeSeers already exposes composable components and Vangja kept that API design. |
| L-003 | S1 | confirmed-paper | Main related-work claimed Otovic et al. found 76% success only "when domains were compatible" and consistently higher intra-domain success, reversing the source's overall 76%/240, cross-domain findings and conclusion. | **Fixed paper text** (`paper/main/paper.tex`): reports 76% of 240 comparisons overall, intra-domain 43/48 vs 52/72 (performance) and 28/48 vs 125/192 (convergence), and the source's conclusion that seemingly unrelated domains can transfer. RV-074 F6: these external literature figures are quoted from Otovic et al., and the abstract/§2 wording now scopes "all numbers" to empirical decimal values generated from committed bundles while stating literature figures are quoted from cited sources. |
| L-004 | S1 | confirmed-paper | Main related-work attributed "catastrophic forgetting during domain adaptation" to Fawaz et al. and Ye & Dai, neither of which reports that mechanism. | **Fixed paper text** (`paper/main/paper.tex`): attributes source/dataset selection findings to those works and removes the unsupported catastrophic-forgetting attribution; phrase now explicitly says those works do not establish it. |

## 2. Confirmed fixes not visible in frozen evidence

Frozen confirmation/development/calibration/negative-control bundles were not
edited or refitted for the code fixes above. The affected manuscript claims are
qualified in `paper/main/paper.tex` (Post-audit code fixes; Frozen split,
selection and bootstrap audit residuals; baselines fallback limitation;
calibration convergence caveat) and `paper/jss/paper.tex` limitations, and in
`fixed_case_studies/README.md` §3.19. No paper or CLAIMS.json entry was added on
the basis of a new fit; all printed empirical decimal values still trace to
committed bundles (via `paper/CLAIMS.json` and `paper_build/build.py`), while
external literature figures (e.g. the Otovic et al. percentages/fractions
quoted in the related-work paragraph) are quoted from the cited source
publication rather than generated from a committed bundle. Empirical integer
counts printed in the manuscripts (for example 96 cells, 124 calibration
cells, 37 missing tickers) are not claims-registry decimals; they are
accounted for in their source bundles and the `AUDIT_TRIAGE.md` disclosures.

## 3. Verification evidence (final branch state)

- **Tracked changes**: code/tests/docs listed by `git diff --stat 0c79e18..HEAD`;
  paper/** remains gitignored/local-only; `.pi/artifacts/` never committed.
- **Frozen input checks**: `fixed_case_studies/stocks/config.py` sha256
  `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52`;
  `CONFIRMATION_ORIGINS.csv` sha256
  `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0`;
  sealed `SHA256SUMS` checks green for the frozen bundles before/after
  (including reaudit 46/46); protocol CSV and all sealed data/bundles other
  than the disclosed reseals below untouched.
- **Paper build**: `uv run python paper_build/build.py --check` → `OK — 22
  generated files, 666 claims, 44 structural values; all manuscript decimals
  covered`; `uv run python paper/claims_check.py` → `scanned 749 decimal
  number(s) across 2 paper(s); 666 claim(s); every decimal is backed by a
  claim with an existing artifact`; `make verify` → exit 0; no DRAFT banners in
  either manuscript; 0 undefined refs/cites; PDFs recompiled: main 28 pages,
  JSS 13 pages (exact PDF sha256 values recorded in the PR summary at the
  final head). Final local manuscript hashes: `paper/main/paper.tex`
  `58d10fbf77fd8a828b10e3bfbddde98866e3f2a70f792cd6db592a9acf7ec18a`,
  `paper/jss/paper.tex`
  `59a6e7219639b0304693fc63700a8aa0618ba7315ea7c3fbcdb094121a5384ff`;
  `paper/CLAIMS.json` and `paper/generated/MANIFEST.json` embed the final HEAD
  commit SHA (`commit`/`head_sha` fields for structural claims and the
  paper-build manifest), so their exact hashes are recorded in the PR summary
  at the final head; both were regenerated and checked at that head with the
  counts above (666 claims / 749 decimals / 22 generated files / 44 structural
  values).
- **Bundle checks**: `paper_tables --check` `7 tables, 154 claims (147 table +
  7 prose), 2 gaps, 0 unbacked`; `p2_3_evidence --check` `9 tables, 371 claims,
  2 gaps`; `jss_paper --check` `2 tables, 50 jss claims, 1 gap, environment
  matches`; `15_parametric_sensitivity.py --check` `ok: true`; `scaling_sensitivity`
  and covariance/four-arm data-tree checks fail only on the known partial
  main-checkout stocks data tree (`388 != 614` files), unchanged from base.
- **Tests**: new `tests/test_audit_triage.py` 20 passed; delivered node gate
  test `.pi/tests/audit/test_verify.test.ts` 15 passed; targeted suite
  (`test_historical_provenance`, `test_p2_3_evidence`, `test_jss_examples`,
  `test_jss_paper`, `test_reaudit_findings`, `test_audit_triage`,
  `test_parametric_sensitivity`, `test_paper_build`) 171 passed; prior targeted
  suites (`test_components`, `test_regularization`, `test_transfer_learning`,
  `test_hyperparams`, `test_time_series`) 184 passed. Full suite at head:
  **4 failed, 1115 passed, 18 warnings in 712.76 s**
  (`.pi/artifacts/tasks/T-039/audit_repair/pytest_full_head_rv074.log`); the four
  failures are exactly the pre-existing main-checkout partial-data bundle
  checks (`test_covariance_evaluation::test_committed_bundle_check_when_present`,
  `test_four_arm::test_committed_bundle_check_green_readme_citations_and_arm_recomputation`,
  `test_four_arm::test_plan_deterministic_computes_nothing_and_enumerates_cells`,
  `test_scaling_sensitivity::test_committed_bundle_check_if_present`), all
  passing in the clean machine-local data tree as at base; no test was
  weakened/deleted and no new failure remains.
- **Disclosed reseals** (all frozen inputs otherwise read-only):
  - `fixed_case_studies/reaudit/**`: regenerated with
    `T010_LOGS_DIR=/home/jovan/repos/vangja/.pi/artifacts/tasks/T-010/logs uv
    run python fixed_case_studies/reaudit/run_audit.py --write` at code commits
    `6dd79d0`, `fb605e2` (after README/p2_3 updates), `5d82f0b` (after the
    scaling-sensitivity sealed-bundle pin refresh), `1fd3e77` (RV-074 README
    wording fix), `e095bbd` (RV-074 test-suite fix, committed at `36bcc3f`),
    `2933475` (RV-074 follow-up §11/README/doc edits, committed at `14b3946`),
    `2ceb970` (after the historical/p2_3/examples hash cascade, committed at
    `145c8d1`) and `6de6b2e` (S-002 moment assertions, committed at
    `e1f4f93`); latest `MANIFEST.json` sha256
    `6d0da7351f87982fe19a783ccee03e31890d2c5f6f9656801481b77f1f187ba3`,
    `audited_sha` `6de6b2e9f211d77156f25c76a8c77f2b07882c99`, 27 rows /
    status_counts **15 fixed / 12 still-open / 0 refuted / 0 retired**,
    routed 13, `MANIFEST.logs` 44 — identical to base; `--check` reports
    0 difference(s) at the final branch head and `SHA256SUMS` is 46/46.
  - `examples/jss/**` and `fixed_case_studies/jss_paper/{MANIFEST.json,SHA256SUMS}`:
    re-frozen at code_head `6dd79d0` for R-002 and at code_head `6d6feab`
    after the `API_CONFORMANCE.md` row-14 line-pin refresh (manifest sha256
    `4b1abd2a46d60c2898c75433b773b1aa344b57e1dc562ed5ce4e4a06a87f532c`);
    `examples/jss/BLOCKS.json` now pins final manuscript hash `59a6e721...`;
    `jss_paper/build.py` checks the local manuscript when present.
  - `fixed_case_studies/historical_provenance/**`: stable outputs
    (`anchors.json`, `comparison.csv`, `discrepancies.csv`) re-derived with the
    bundle harness after `common.py`/smart-home fixes and again after the
    §11 metadata edit (only `common.py` hash and dependent discrepancy rows
    move; category counts and comparison verdicts unchanged: 10
    discrepancies, 7 definitional_mismatch / 2 not_comparable / 0
    exact_match); manifest re-frozen at code_head `56be94f` and then
    `644316e` (manifest sha256
    `98e072ad937f306cb604a0ca2d1755ed91ffb54349408b139d06a5ca1454b796`).
    `PROVENANCE.md` hashes refreshed accordingly (sha256
    `3129e3b248436970270abcfb5894942346935fa7b59329d79eb84299d8b5e06b`).
  - `fixed_case_studies/p2_3_evidence/{build.py,DISCLOSURES.md,README.md,MANIFEST.json,SHA256SUMS}`:
    explicit PROVENANCE/historical_provenance pins updated and manifest
    re-frozen at code_head `d6026e0` and again at code_head `d08de3f`
    (manifest sha256
    `1d26df3e4443002e1ce3997523dce99c374fb8da16b2f866e695f031615aad33`);
    generated tables/claims unchanged (371 claims).
  - `fixed_case_studies/stocks/17_scaling_sensitivity.py` source pins for the
    refreshed `historical_provenance` and `p2_3_evidence` manifests updated
    (the scaling bundle itself is unchanged; its `--check` passes when the
    complete machine-local data tree is present).
- **Environment/blocked residuals**: partial main-checkout stocks data tree
  (`388` files vs frozen `614`; tests `test_covariance_evaluation::test_committed_bundle_check_when_present`,
  `test_four_arm::*` two tests, `test_scaling_sensitivity::test_committed_bundle_check_if_present`
  fail only here); frozen protocol sidecar bare-digest format (`sha256sum -c`
  incompatible; gate patched to resolve); frozen cited manifests lack
  `repro_command`/numeric blocks (reproduce-headline gate cannot re-execute);
  frozen pre-fix arms/smart-home split/selection/bootstrap/baseline-fallback
  numbers unchanged and qualified. No network, fetch, GPU, HPC, refit, or
  protocol amendment was performed.

## 4. Reproduce checks

```bash
uv run python paper_build/build.py --check
uv run python paper/claims_check.py
make verify
uv run pytest tests/test_audit_triage.py -q
node --test .pi/tests/audit/test_verify.test.ts
T010_LOGS_DIR=/home/jovan/repos/vangja/.pi/artifacts/tasks/T-010/logs uv run python fixed_case_studies/reaudit/run_audit.py --check
uv run python fixed_case_studies/historical_provenance/attempt_reproduction.py --check
uv run python fixed_case_studies/p2_3_evidence/build.py --check
uv run python fixed_case_studies/jss_paper/build.py --check
uv run python fixed_case_studies/stocks/15_parametric_sensitivity.py --check
```

## 5. Post-review revision (RV-074)

PR-072 was reviewed by the supervisor (RV-074, changes_requested). This
revision addresses every required change:

- **F1 (main abstract):** removed the duplicated limitation sentence in
  `paper/main/paper.tex:18`; one complete sentence now retains both the
  "whose convergence is not established" and "frozen bootstrap intervals
  understate resampling spread" caveats, and the registry sentence says "All
  empirical decimal values generated from committed bundles" (the claims
  checker is decimal-only; empirical integer counts are not claims-registry
  entries). The manuscript was rebuilt and both PDFs recompiled.
- **F2 (R-004 gate):** `.pi/extensions/verify/gates.ts` resolves cited-bundle
  `SHA256SUMS` targets repo-root-first then bundle-dir and fails closed if
  neither matches, fixing the `fixed_case_studies/mechanism/summary`
  repo-root-relative case; `.pi/tests/audit/test_verify.test.ts` adds a node
  regression test for that fixture plus its tamper failure.
- **F3 (PR footer):** the PR record at the final head declares only committed
  bundle directories with valid manifests (`fixed_case_studies/reaudit/`,
  `fixed_case_studies/historical_provenance/`,
  `fixed_case_studies/p2_3_evidence/`, `fixed_case_studies/jss_paper/`,
  `examples/jss/`) and no `/**` globs or manifestless individual files;
  `checkProvenance` was verified on a clean detached head checkout.
- **F4/F5 (hygiene/integrity):** the P-004 test tolerance was tightened to
  `abs=0.03` with 1000 draws (3000 noise samples); S-002 regression coverage
  now spans all five changed components (FlatTrend/NormalConstant/
  UniformConstant added) and the JSS local-manuscript hash guard has a direct
  test; the two modified notebooks remain >5MB at base (pre-existing embedded
  outputs, 9.9/8.0 MB; only text/code cells changed), so a head-scoped
  `pre-merge:hygiene` waiver is requested from the supervisor. The integrity
  scan remains red only on triaged lexical/pre-existing false positives plus
  the already-disclosed deliberate assertion refreshes (no genuine test
  weakening), so a head-scoped `pre-merge:integrity` waiver limited to those
  classes is requested; the author cannot approve or waive.
- **F6/F7 (traceability/docs):** `paper/main/paper.tex:18` and section 2 above
  scope "all numbers" to empirical decimal values generated from committed
  bundles and state external literature figures (Otovic et al. 76%, 240,
  43/48, 52/72, 28/48, 125/192) are quoted from the cited source;
  `fixed_case_studies/README.md` §3.19 no longer says "not resealed" and
  lists every disclosed refresh (historical_provenance/PROVENANCE.md,
  p2_3_evidence, examples/jss + jss_paper manifests, 17_scaling_sensitivity
  source pins, re-audit reseal).
- **F8 (tests):** added direct S-002 tests for the remaining components and a
  JSS local-manuscript mismatch/clean-clone/matching test
  (`tests/test_audit_triage.py`).
- **Process:** methodologist and critic verdicts were re-run at the revised
  head (their 130b74a review requested the decimal wording, §11 metadata
  alignment, left-side limitation statement, warning count and PR-record
  fixes recorded in section 6 below) and are recorded in the PR record at the
  final head; the disclosed re-audit reseal was rerun after the README/test
  edits (46/46 SHA256SUMS, 0 differences, 27-row status and status_counts
  unchanged, `MANIFEST.logs` 44). Full targeted/full test evidence and paper
  build/claims/verify were rerun at the final head.

## 6. Follow-up to methodologist/critic review at 130b74a

- **Decimal registry scope:** abstract sentence now reads "All empirical
  decimal values generated from committed bundles are recorded in the claims
  registry"; section 2 above states empirical integer counts are not claims-
  registry entries. This matches the decimal-only `claims_check` and the
  749-decimals / 666-claims counts.
- **§11 prior metadata (S-002):** `TimeSeriesModel.individual_prior_from_idata_vars`
  and `common.save_uncertainty_artifacts` now fail closed with
  `UncertaintyArtifactError` before writing any §11 file for individual-pooling
  `prior_from_idata` cells (they use independent marginal priors, not the joint
  MVN). Docstrings and README §3.19 state the guarantee; regression test
  `test_individual_prior_from_idata_section11_writer_fails_closed` covers it.
  The joint-artifact tests in `tests/test_uncertainty_artifacts.py` now use a
  partial-pooling fixture (`_transfer_target`) so they exercise the joint MVN
  path that matches their asserted `prior_from_idata_mvn` payload; frozen §11
  bundles are untouched.
- **Left-side prior centering (S-003 residual):** `paper/main/paper.tex`
  limitations and README §3.19 now state that the left-side parametric and
  individual-marginal branches still centre the base slope prior on
  end-of-history moments while also using the raw delta prior mean
  (double-counting Σδ); all frozen/study models use `delta_side="right"` and
  only the left-side regularisation potential is claimed corrected.
- **Full-suite count:** the completed run at head `130b74a` was 4 failed,
  1113 passed, 17 warnings in 752.03 s; the earlier 18-warning figure was a
  typo. The log was still being written when `130b74a` was committed; it is
  complete at `.pi/artifacts/tasks/T-039/audit_repair/pytest_full_head_rv074.log`.
- **PR record provenance (F3):** the PR record at the final head declares only
  the committed bundle directories with valid manifests
  (`fixed_case_studies/reaudit/`, `fixed_case_studies/historical_provenance/`,
  `fixed_case_studies/p2_3_evidence/`, `fixed_case_studies/jss_paper/`,
  `examples/jss/`); `checkProvenance` was run on a clean detached checkout of
  the final head and its log is archived at
  `.pi/artifacts/tasks/T-039/audit_repair/provenance_probe_rv074.log`.
- **Re-audit reseal after these edits:** rerun after the README/source/test
  changes (`2933475`, committed `14b3946`) and again after the historical/
  p2_3/examples hash cascade (`2ceb970`, committed `145c8d1`), with
  `SHA256SUMS` 46/46, `--check` 0 differences at the final head, 27-row
  status/status_counts unchanged and `MANIFEST.logs` 44.
- **Cascade refresh (historical/p2_3/examples):** the fail-closed §11 code
  edit changed `fixed_case_studies/common.py`, so the disclosed historical-
  provenance stable outputs and `PROVENANCE.md` hashes were re-derived
  (category counts/verdicts unchanged), the historical manifest re-frozen at
  `644316e` (`98e072ad...`), `p2_3_evidence` pins/docs/manifest re-frozen at
  `d08de3f` (`1d26df3e...`, generated tables/claims unchanged), the
  `17_scaling_sensitivity.py` sealed-bundle pins updated, and
  `examples/jss/API_CONFORMANCE.md` row 14 moved from
  `src/vangja/time_series.py:1952-1959` to `:1962-1969` with the examples
  manifest re-frozen at `6d6feab` (`4b1abd2a...`). Frozen confirmation/
  calibration/data/protocol inputs were not touched.
- **Critic follow-up at b53323f:** `gateArtifactsComplete` no longer returns
  `skip` when `.pi/artifacts` has no lowercase manifest; cited bundles are
  validated first and the skip applies only when both manifest sets are
  empty, with a node regression test that removes the seeded lowercase
  manifest and asserts validated pass/malformed-`SHA256SUMS` failure
  (`.pi/tests/audit/test_verify.test.ts` 15 passed); Fourier and individual
  delta S-002 moment assertions added (`test_audit_triage.py` 20 passed); the
  stale `paper/main/paper.tex` hash in section 3 corrected to `58d10fbf...`;
  full suite at the new head is 4 failed / 1115 passed / 18 warnings in
  712.76 s (the prior run at 130b74a emitted 17 warnings; the count varies with
  random LOO warnings). The re-audit bundle was resealed after the test edit
  (`MANIFEST.json` sha256 `6d0da735...`, audited `6de6b2e`, committed
  `e1f4f93`).

