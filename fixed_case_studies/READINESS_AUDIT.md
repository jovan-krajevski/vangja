# Readiness-closure audit — B-09 / T-019

- **Base SHA:** `78439e4efd5315a2236203ec8020dbb64940d182` on
  `vangja_loop_20261018` (re-verified with `git rev-parse HEAD` in
  `/home/jovan/repos/vangja`; the PR-034 merge tree is identical to
  `8c66e6316eb3a564a35135c9c991f0515c8b70f8`, `git diff --stat` empty).
- **Branch:** `work/T-019-b09-readiness-audit`.
- **Scope:** the eighteen P0 and eleven P1 items of the frozen
  `Vangja-project/REVIEW/PLAN.md`; the eight `plan/02_ARCHITECTURE.md` §5.3
  readiness branches; the S0/S1 finding set in `.pi/state/FINDINGS.jsonl`; and
  a source map of the committed evidence bundles for B-05.
- **Read-only:** this audit fixes nothing, computes no new number, runs no fit,
  study stage, data fetch, GPU job or network call, and edits no file under
  `Vangja-project/`, `paper/`, any `fixed_case_studies` bundle, `src/`,
  `AGENTS.md` or `.pi/**`. It opens a PR only for this report and its test.
- **Vangja-project is local-only:** at the base, `Vangja-project` is a tracked
  symlink (mode `120000`, target `../Vangja-project/`); the directory is
  gitignored (`.gitignore:211`) and its target is absent in a clone or a task
  worktree. The Done-when lines below are quoted from the local archive at the
  base, so a clone can read the quotes in this report but cannot re-read the
  plan itself.
- **Status vocabulary:** `closed` = the item's own Done-when is satisfied by
  committed code/tests/artifacts or ledger records; `partial` = some named part
  is satisfied and a residual remains; `open` = the required work/evidence does
  not exist. A row is never closed on prose alone.
- **Done-when text is verbatim.** Each Lane A/B Done-when cell is the exact
  plan line (including its parentheticals and its own Evidence clause); the
  evidence clauses inside a quote are the plan's historical citations, not this
  audit's evidence. The test pins all 29 quotes, so a paraphrase or a stale
  quote reds the suite.
- **Row counts (machine-checked by `tests/test_readiness_audit.py`):**
  P0 18 = 14 closed / 4 partial / 0 open; P1 11 = 1 / 8 / 2;
  rubric 8 = 0 / 4 / 4; S0/S1 6 = 4 / 2 / 0; Lane D 5 bundles. The test also
  pins the 29 verbatim Done-when quotes and requires every evidence cell to
  carry a resolvable citation (a backticked path, `:line`, sha, PR id or
  decision id), so a truncated table or a one-character evidence stub reds.
- **Dispatch evidence:** one `dispatch_parallel` call with four read-only
  `scout` workers (the maximum). Tool result, session paths and per-worker
  usage are archived at `.pi/artifacts/tasks/T-019/dispatch.json`; the four
  briefs are at `.pi/artifacts/tasks/T-019/briefs/lane_{a,b,c,d}.md` and the
  returned reports at `.pi/artifacts/tasks/T-019/lane_{a,b,c,d}.md`. This
  report is the parent's merge; no worker edited a tracked file.

| Lane | Session (under `.pi/state/sessions/run-20261205005223-19d8fc9f/scout/T-019/a1/`) | input / output tokens | turns |
|---|---|---:|---:|
| A (P0) | `2026-12-10T17-46-44-746Z_01a26110-8e89-767b-aa9c-9305390da0fa.jsonl` | 215432 / 39027 | 92 |
| B (P1) | `2026-12-10T17-46-44-773Z_01a26110-8ea4-7391-96eb-ad21cf53858f.jsonl` | 126229 / 38881 | 56 |
| C (rubric/S1) | `2026-12-10T17-46-44-759Z_01a26110-8e97-76b8-8c68-f18de14638fd.jsonl` | 166095 / 42173 | 88 |
| D (paper map) | `2026-12-10T17-46-44-745Z_01a26110-8e88-735c-8829-c43836f9c36e.jsonl` | 91347 / 28407 | 38 |

## Lane A — P0 items (P0-1..P0-18)

| ID | Done when (plan) | Status | Evidence | Next action |
|---|---|---|---|---|
| P0-1 | Per-dataset commit/branch recorded; a documented best-effort reproduction attempt exists with discrepancies listed. | partial | Commits recorded at `fixed_case_studies/reaudit/README.md:102-106` (main@8028c51, stocks_use_case@74962f7) and PyPI 0.2.4 at `fixed_case_studies/smart_home/best_hyperparams.md:12`; no `PROVENANCE.md` exists and no committed reproduction attempt with a discrepancy list was found. | human: author `PROVENANCE.md` with the three frozen commits, the attempted environment and every observed discrepancy |
| P0-2 | Tests pass for all three pooling modes: zero penalty at equality; increasingly negative with distance; symmetric; correct scaling; correct gradient direction. Evidence `linear_trend.py:358-360, 533-536, 616-619`. | closed | Negative quadratic in all modes: `src/vangja/components/linear_trend.py:395-398`, `:570-574`, `:655-659`; `tests/test_regularization.py::TestTrendRegularization` asserts zero, monotonicity, symmetry, scaling and gradient direction in all three modes. | — |
| P0-3 | The regularisation objective is formally specified, implemented consistently across pooling modes, and covered by numerical tests. (Manuscript documentation is a separate P2-3 task.) | closed | Objective at `src/vangja/components/fourier_seasonality.py:73-84` and `TRANSFER_REGULARISATION.md:52-71`; one-sided per-grid-point energy cap at `src/vangja/components/fourier_seasonality.py:265-291`, `:363-396`, `:455-488`; `tests/test_regularization.py::TestSeasonalRegularizationScale` pins the exact scale, cross-mode equality and sample-size independence. | — |
| P0-4 | Tests cover `delta_tune_method ∈ {None, parametric, prior_from_idata}`, cases where `tune_method ≠ delta_tune_method`, and all three pooling modes — confirming whether changepoint transfer is active or inactive in each. | closed | Dispatch reads `delta_tune_method` only: `src/vangja/components/linear_trend.py:351,357`, `:490,500`, `:526,535,547,553`; `tests/test_regularization.py::TestChangepointTransferDispatch` covers the 3x3 matrix and the differs-from-`tune_method` case. | — |
| P0-5 | One documented definition is implemented on both branches; the numerical test passes. Evidence `git diff main stocks_use_case -- linear_trend.py`. | closed | End-of-history slope documented at `src/vangja/components/linear_trend.py:205-222` and `TRANSFER_REGULARISATION.md:32-50`; one implementation at `src/vangja/components/linear_trend.py:334-339`, `:448-461`, `:629-636`; `tests/test_regularization.py::TestSlopeTransferDefinition`; re-audit WS-S-012 fixed at `fixed_case_studies/reaudit/MANIFEST.json` audited_sha f51dee6. The plan's `git diff main stocks_use_case` was not executed here. | — |
| P0-6 | One canonical experiment commit is identified, both case studies run from it, and result artifacts record its SHA. (The PyPI release and version bump may occur after validation or under P3.) | partial | Per-run SHAs are recorded: `fixed_case_studies/run_pipeline.py:464`, `fixed_case_studies/common.py:742`, `fixed_case_studies/confirmation/MANIFEST.json` git.run_commit_sha a08c5136, `confirmation/README.md:2-5`. No committed doc names one canonical commit for both studies: `PROGRESS.md:9` is the leaderboard commit, `PROGRESS.md:12` names only the stocks run, the smart-home table has no run SHA, and `AGENTS.md:6` still says `update_pymc` while `AGENTS.md:59` says merge into `vangja_loop_20261018`. | code+docs: print each study's producing run commit in `fixed_case_studies/leaderboard.py` and name the smart-home run commit in `fixed_case_studies/README.md`; correct `AGENTS.md:6` |
| P0-7 | A synthetic-gap-straddling-split test shows train values are independent of test truth, and no synthetic non-trading-day observations are created. Evidence `loaders.py` `load_stock_data`. | closed | Split-before-interpolate at `src/vangja/datasets/loaders.py:353-369`; `interpolate=False` default at `:266` with the trading-day contract at `:296-305`; `tests/test_stocks.py::TestLoadStockData::test_no_cross_split_leak_with_gap_straddling_split` and `::test_no_synthetic_non_trading_days_at_window_edges`. | — |
| P0-8 | Same seed produces identical idata to tolerance; advertised backends either work or are removed from the API. | closed | `random_seed`/`target_accept` at `src/vangja/time_series.py:404-405`, threaded at `:622`, `:664-668`, `:676-687`, `:702`; no `step` beside `nuts_sampler` at `:672-687`; blackjax rejected at `:501-510`; pins at `pyproject.toml:17-27`; `tests/test_time_series.py::TestFitSeedsAndSamplerDispatch`; both nutpie and numpyro ran in `fixed_case_studies/DEVICE_BENCHMARK.md:34-55,68-73`. | — |
| P0-9 | Protocol-correct train/confirmation boundaries are implemented; `CONFIRMATION_ORIGINS.csv` is hashed and committed before confirmation results are viewed; retrospective labelling is enforced in outputs. | closed | `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` + `.sha256` (ab70ebfb…); re-hashed at `stocks/03_run_confirmation.py:11-12,72-77`; G-009 approved 2026-12-07T23:25:13Z with no confirmation result yet (`.pi/state/GATES.jsonl:20`) and the run finished 2026-12-08 (`confirmation/MANIFEST.json` generated_at); labels at `smart_home/runner.py:237,243,263` and `stocks/runner.py:362-381`, tested by `tests/test_confirmation_readiness.py::test_smart_home_has_no_confirmation_stage_and_is_retrospective`. | — |
| P0-10 | The metric is computed identically for selection and reporting; the threshold `ε` is set and stored; unit tests cover near-zero exclusion and failed-fit handling. | closed | `src/vangja/utils.py:325-380` (`relative_mae` with epsilon) and `:383` (`persistence_forecast`); `REL_MAE_EPSILON = 1e-3` at `fixed_case_studies/common.py:45`, applied at `:429`, `:522`; reporting reuses `common.aggregate_rel_mae` (`fixed_case_studies/leaderboard.py:70,315`); tests in `tests/test_utils.py::TestRelativeMAE`, `tests/test_fixed_case_studies.py::TestDenominatorRule`, `tests/test_mechanism.py::test_excluded_and_failed_cells_are_accounted_and_pairs_dropped`. | — |
| P0-11 | No per-target or test-set selection path exists; a test confirms global selection and refit-before-confirmation. | closed | `stocks/03_run_confirmation.py:55-61` returns `[SELECTED_CONFIG]`; one frozen registry `stocks/config.py:82-257` with `SELECTED_CONFIG` at `:253`; the development summary is required before scoring at `stocks/03_run_confirmation.py:76-80`; `tests/test_confirmation_readiness.py::test_confirmation_defaults_to_one_configuration`, `::test_refuses_a_missing_development_summary`, `tests/test_reaudit_findings.py::test_m001_no_test_horizon_selection`. The legacy grid remains only as history under `case_studies/` and is not reachable from `fixed_case_studies/run_pipeline.py`. | — |
| P0-12 | No context series appears in any target-performance output. | closed | `fixed_case_studies/common.py:398-403` and `:480-484` union `CONTEXT_SERIES` (`fixed_case_studies/common.py:52-53`) into the exclusion set; `tests/test_fixed_case_studies.py::TestContextExclusion::test_context_series_not_scored` and `::TestBaselineUnitMetrics::test_excludes_context_series`; the confirmation aggregate has the same 11421 unit count for four configs and nine baselines (`fixed_case_studies/confirmation/aggregate_by_config.csv`, MANIFEST sha 8489441…). | — |
| P0-13 | The four arms are the configuration matrix for the transfer ablation; the design is not crossed with the historical grid. | closed | Arms frozen as configs: `target_only` `stocks/config.py:128-142`, `transfer_only` `:98-112`, `context_group` `:143-157`, `combined` `:158-173`; `TARGETED = [combined, transfer_gold, transfer_gold_smp]` at `:272`; the 8-arm `MAIN_MATRIX` at `:260-267` does not include `combined` (executing it is P1-5); no historical grid (`stocks/config.py:5-9`); matrix size pinned by `tests/test_reaudit_findings.py:754`. | — |
| P0-14 | All baselines run on identical processed data, selected identically; persistence is present as the denominator. | closed | Model-free baselines at `fixed_case_studies/baselines.py:59-108` plus ARIMA/Holt-Winters at `:128-246`; all scored through `common.baseline_unit_metrics` (`fixed_case_studies/baselines.py:290-365`) on the same 11421-unit panel (`confirmation/aggregate_by_config.csv`, MANIFEST sha 8489441…); persistence is the metric denominator (`src/vangja/utils.py:325-380`); honest relabels at `stocks/config.py:116-118,131-133`; `tests/test_fixed_case_studies.py::TestBaselineModels`. | — |
| P0-15 | A single run emits all §11 artifacts; finalists also emit repeated-seed outputs. | partial | A cell emits only forecasts, units and a provenance manifest (`fixed_case_studies/common.py:704-756`, called at `stocks/runner.py:362-381`). No code under `fixed_case_studies/` samples posterior predictive or saves covariance, and the covariance/calibration steps are declared planned (`fixed_case_studies/README.md:242-245,461`; `confirmation_readiness/GATE_REQUEST.md:195-198`). Repeated seeds exist only for smart-home finalists (`fixed_case_studies/common.py:50`, `smart_home/03_run_main.py:69-75`); stocks cells get one seed (`fixed_case_studies/README.md:265`). | code+fit: extend the runner to save source draws, transferred-prior covariance and posterior-predictive draws for the six §11 categories, plus repeated seeds for the stocks finalists |
| P0-16 | A reproducible fetch script, sha256 sidecars, and a universe provenance record exist. | closed | `fixed_case_studies/stocks/01_fetch_data.py:1-20` (members-at-origin; delisted recorded as availability outcomes); frozen Wikipedia revision `src/vangja/datasets/stocks.py:25`; sidecars `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.sha256` and `fixed_case_studies/stocks/provenance/SHA256SUMS`; record `stocks/provenance/MANIFEST.json` (sha 1ad0196…, code_head c1c95176) with origins hash ab70ebfb verified. Residual: the price payload is gitignored, so byte-level re-download is not evidenced here. | — |
| P0-17 | The pipeline and frozen comparison design support joint transfer versus marginal moment matching. (Mean-field ADVI may remain for development screening but must not be used as evidence of covariance preservation.) | partial | NUTS source fits exist (`stocks/runner.py:200-208`; diagnostics in `confirmation/MANIFEST.json` source_fits, sha 8489441…) and ADVI is confined to development screening (`fixed_case_studies/README.md:236-241`). But no frozen joint-vs-marginal comparison exists: no `parametric` arm in `stocks/config.py`, no covariance/source-draw output, and `stocks/06_covariance_transfer.py` is planned-not-implemented (`fixed_case_studies/README.md:242-245,461`; `confirmation_readiness/GATE_REQUEST.md:195-198`). | code+fit: add the parametric (marginal) arm beside `prior_from_idata` with a frozen comparison rule and save joint/marginal covariances |
| P0-18 | The method is documented and fixed before confirmation results are inspected; if too few independent origins exist, the protocol falls back to descriptive paired effect distributions with no formal significance claim (`PROTOCOL.md` §9). (The exact method may be finalised after the number and spacing of confirmation origins are known.) | closed | Documented at `fixed_case_studies/README.md:220-227`; implemented at `fixed_case_studies/common.py:597-629` (`two_way_block_bootstrap`), used by `common.paired_transfer_comparison`; frozen by G-009 (2026-12-07T23:25:13Z, `.pi/state/GATES.jsonl:20`) before the 2026-12-08 run; the descriptive fallback is stated at `confirmation/RESULTS.md:26-27,66-73`; `tests/test_fixed_case_studies.py::TestPairedComparison::test_paired_differences_and_bootstrap`. | — |

**A notes.** Distribution: 14 closed, 4 partial, 0 open. The four partials are
the process/retention items (P0-1 provenance, P0-6 canonical run commit,
P0-15 §11 artifact retention, P0-17 covariance comparison), not the code fixes.
The lane could not execute `git diff main stocks_use_case` (P0-5's evidence
clause), `git cat-file`, the gitignored result trees, or a fresh fetch; those
checks are listed under "Unverified in this task".

## Lane B — P1 items (P1-1..P1-11)

| ID | Done when (plan) | Status | Evidence (bundle path + manifest sha) | Needs a new fit? | Next action |
|---|---|---|---|---|---|
| P1-1 | Development selection and confirmation scoring are complete and fully artifacted. | partial | Selection frozen at `stocks/config.py:253` and `fixed_case_studies/RUN_NOTES.md:222`; confirmation in `fixed_case_studies/confirmation/` (MANIFEST sha 8489441…, 96/96 cells, 0 failures, `confirmation/RESULTS.md:118-127`); the post-D-009 development re-run is recorded in `fixed_case_studies/prior_selection/RECOMMENDATION.json` (MANIFEST sha 45c5beea…) and the T-008 summary is superseded (`confirmation/MANIFEST.json` staged_evidence). Not fully artifacted: per-cell development units and manifests are gitignored, and source draws, transferred covariance and posterior predictive are not saved. | partly | fit: stage the missing PROTOCOL §11 items for the four finalists, or record a §11 scope decision |
| P1-2 | Diagnostics exist for all finalists and the representative failures; distinct-local-solution rates are reported. | partial | Single-start `mapx` at `src/vangja/time_series.py:617`, with `fit_info["map_diagnostics"]` at `:649`; `tests/test_fixed_case_studies.py:286` asserts it is recorded; `fixed_case_studies/mechanism/summary/REPORT.md:198` states target fits are single-start MAP. Multi-start is planned at `fixed_case_studies/README.md:249-258`; no start count, distinct-solution rate or failure-case diagnostics exist. | yes | fit: at least five MAP starts for the four finalists; report status, objective, gradient norm, initval and distinct-solution rate |
| P1-3 | The paper contribution is classified as a main contribution, a secondary uncertainty contribution, or a package-only feature. | partial | Covariance-capable source exists: 24 NUTS sources with diagnostics only (`confirmation/MANIFEST.json` source_fits, sha 8489441…). No joint-vs-marginal comparison, no saved covariance matrix and no classification: `stocks/06_covariance_transfer.py` is absent (`fixed_case_studies/README.md:233-248,463`); mechanism sources are ADVI mean-field (`mechanism/summary/REPORT.md:197`). | yes | fit then paper: implement the joint-vs-marginal comparison on the same origins, save covariances, classify the contribution |
| P1-4 | Posterior-predictive draws are saved for all required categories. | open | No posterior-predictive draw set exists for any of the six PROTOCOL §11 categories; confirmation target fits are MAP (`stocks/runner.py:278`), `predict_uncertainty` for mapx is residual-calibrated (`src/vangja/time_series.py:793-830,894`), and `stocks/07_calibration.py` is absent (`fixed_case_studies/README.md:249-258`); neither committed bundle lists draws (`confirmation/README.md:61-75`; `mechanism/summary/MANIFEST.json` sha 28723da2…). | yes | fit: run posterior predictive for the six §11 categories and commit draws plus metadata |
| P1-5 | The four arms are compared and the attribution is reported. | partial | Only three §7 arms have data, and only on development: `target_only`, `transfer_only`, `context_group` (median 4.424, `PROGRESS.md:69`; `confirmation/aggregate_by_config.csv` development rows). Arm 4 `combined` exists as a config (`stocks/config.py:158`) but is in no `MAIN_MATRIX` (`:260-269`), no aggregate and no dashboard row; confirmation scored four configs that are not the §7 2x2 (D-012 2c, `confirmation/README.md:19-25`, sha 8489441…); mechanism covers arm 1/2/3 analogues with no combined arm (`mechanism/README.md:31`, sha 28723da2…); no attribution report exists. | yes | fit then paper: run the missing combined arm and report the 2x2 attribution |
| P1-6 | The negative-transfer rate and its regimes are reported. | partial | Rates for both frozen pairs: `confirmation/paired_confirmation.json` negative_transfer_rate 0.0896 and `confirmation/paired_confirmation__transfer_only__target_only.json` 0.7940 (bundle sha 8489441…), with block/origin sign stability at `confirmation/RESULTS.md:85-93`. Regimes are characterised only for the synthetic study (`mechanism/summary/negative_transfer.csv`, sha 28723da2…); the confirmation has no regime analysis. | no | code then paper: characterise the confirmation negative-transfer units by origin block, coverage and subgroup from the committed paired CSVs, then state it in RESULTS.md |
| P1-7 | Paired comparison results with appropriate uncertainty are reported (or descriptive effect distributions if too few independent origins). | closed | `fixed_case_studies/common.py:597` (`two_way_block_bootstrap`) used at `:691`; documented at `fixed_case_studies/README.md:220-232`; both pre-registered pairs report 2000-iteration two-way block intervals with the descriptive-not-nominal caveat at `confirmation/RESULTS.md:65-72`; sources `confirmation/paired_confirmation*.json` (bundle sha 8489441…). | no | — |
| P1-8 | Diagnostics are recorded; smoothing is applied or explicitly not required, with rationale. | partial | NUTS diagnostics exist for 8 synthetic target cells with 0/8 passing the project gate (`mechanism/summary/diagnostics.csv`, sha 28723da2…; `mechanism/summary/REPORT.md:179`), but the seasonal cap is inactive there (`mechanism/summary/REPORT.md:194`). Real-data MAP diagnostics live only in gitignored cell JSONs (`stocks/runner.py:375`; `fixed_case_studies/README.md:261-269`); 24 NUTS sources are under-mixed (`confirmation/RESULTS.md:182-186`). No ADVI ELBO, boundary mass or smoothing decision is recorded. | yes | fit then paper: add the cap-boundary mass diagnostic on NUTS target draws and record the smoothing decision |
| P1-9 | Sensitivity and negative-control results are reported. | open | Configs exist (`stocks/config.py:222-250`, `TARGETED` at `:272`) but no script selects them; `high_weight_subset` is never read (`confirmation_readiness/GATE_REQUEST.md:195-196`); no result in `PROGRESS.md` or `confirmation/aggregate_by_config.csv`; documented as not implemented (`fixed_case_studies/README.md:186-205`). | yes | fit: implement and run `transfer_gold` vs `transfer_gold_smp` on the high-weight subset |
| P1-10 | Seed-variability summaries exist for all finalists. | partial | Smart-home finalists have 3 seeds (`fixed_case_studies/common.py:50`; `smart_home/03_run_main.py:69-75`) but the report mean-collapses them and emits no variability (`smart_home/05_report.py:49-54`); the stocks confirmation is one seed per cell (`confirmation/RESULTS.md:155-158`; MANIFEST seed_rule, sha 8489441…); the prior-selection bundle (sha 45c5beea…) has no seed summary. | partly | code then fit: emit the smart-home variability table from existing units; run the four stocks finalists on the frozen seeds |
| P1-11 | Either the sensitivity is run, or inspection shows it is not needed (with rationale). | partial | No skewness/multimodality inspection of the transferred parameters is recorded. The nearest hit is generic notebook prose (`docs/source/notebooks/08_prior_from_idata.ipynb:358`), not an inspection of these posteriors; the source draws needed for one are not committed (`confirmation/MANIFEST.json` source_fits, sha 8489441…). | partly | fit then paper: inspect the 24 NUTS source posteriors for skewness/multimodality and either run the parametric sensitivity or record the rationale |

**B notes.** Distribution: 1 closed, 8 partial, 2 open. P1-11 stays `partial`,
as the brief requires, because the skewness/multimodality inspection it
conditions on is not recorded anywhere citable. The four bundles map as follows:
T-008 (no committed manifest; staged summary sha 621c0ed3… in
`confirmation/MANIFEST.json`) evidences that a 192-cell 8-config development
matrix existed and what its summary said, but is superseded by D-009 and has no
per-cell artifact in a clone. T-009 `prior_selection/` (MANIFEST sha 45c5beea…)
evidences the prior decision and the post-D-009 re-run. T-012 `confirmation/`
(MANIFEST sha 8489441…) evidences the 96/96 confirmation cells, 24 NUTS
sources, both paired comparisons and the availability census. T-016
`mechanism/` (summary MANIFEST sha 28723da2…, protocol sha 27f71baf…)
evidences the synthetic transfer/hierarchy decomposition and negative-transfer
regimes. None of them evidences covariance preservation, posterior-predictive
calibration, repeated seeds or per-cell clone reproduction.

## Lane C — readiness rubric (plan/02 §5.3)

### C1 — the eight rubric branches

| ID | §5.3 branch (verbatim bullet) | Status | Evidence | Next action |
|---|---|---|---|---|
| findings_closed | All S0/S1 findings closed or explicitly waived with evidence. | open | All six S0/S1 ids remain `verified` in `.pi/state/FINDINGS.jsonl`; no `finding:F-00x` waiver exists in `.pi/state/WAIVERS.jsonl` (only `finding:WS-*` and `pre-merge:*`); `readinessCriteria` blocks unless one does (`.pi/extensions/orchestrator/state-machine.ts:588-614`). Substantively 4 of 6 are closed (F-001, F-003, F-005, F-013) and 2 are partial (F-006, F-007) per C2. | human/supervisor: record six scoped `finding:<id>` adjudications citing C2, after deciding whether F-006/F-007 are fixed first |
| plan_items_closed | All P0/P1 `REVIEW/PLAN.md` items closed. | open | P0: 14 closed, 4 partial (P0-1, P0-6, P0-15, P0-17). P1: 1 closed, 8 partial, 2 open (P1-4, P1-9). `LOOP_BACKLOG.md:12-72` still lists B-01 and B-03 (`## Done` at `:128-142` holds only B-00 and T-004), and the open task ledger has T-001/T-002 `blocked` (`.pi/state/CONTEXT.md`). | human+code: close or re-scope B-01/B-03 and the P0 partials, then run the P1 study items |
| confirmation_complete | Confirmation runs complete with all `PROTOCOL.md` §11 artifacts; hash of frozen origins verified. | partial | Origins hash ab70ebfb equals the sidecar and `confirmation/MANIFEST.json` origins (sha 8489441…); 96/96 cells, 0 failures, 24 NUTS sources. All three autofilled gates are unrun because `.pi/config/audit.json` is absent; §11 source draws, covariance and posterior-predictive draws are not saved. | human/code: wire `.pi/config/audit.json` to the bundle and run one audit cycle; add the missing §11 draws |
| baselines_identical | Baselines run on identical data; context excluded from target aggregates. | partial | Four configs and nine baselines each have 11421 units and 0 failures (`confirmation/aggregate_by_config.csv`, sha 8489441…); `tests/test_fixed_case_studies.py::TestContextExclusion::test_context_series_not_scored` asserts `^GSPC` is never scored. The autofilled `context_excluded` gate did not run and its glob would not match the committed path. | human/code: record the leaf on the 11421-unit table and point audit.json at the confirmation aggregate |
| uncertainty | Uncertainty: calibration analysis done; MAP-heuristic disclosure ready. | open | The disclosure exists at `fixed_case_studies/README.md:251-258`, but no forecast coverage/CRPS/PIT artifact exists and `stocks/07_calibration.py` is absent; the auditor calibration is negative (`.pi/audit/calibration/historical-8028c51/recall.json` `calibrated:false`, recall 0.857). | fit+paper: run the calibration analysis and map the MAP-heuristic disclosure into the paper in PAPER |
| reproducibility | Reproducibility: `make verify` (paper build) passes on the artifacts present. | open | No root Makefile or `verify` target exists (`.pi/Makefile` has 18 harness targets, including `verify-env`, but no `verify`); `paper/` is gitignored (`.gitignore:184-187`) and guard-denied outside PAPER (`.pi/extensions/guards/protected.ts:69-77`), so the branch cannot be run in WORK. | paper: run the paper build in PAPER and record the result, or re-scope the leaf to a committed-artifact check by decision |
| environment | Environment pinned (`uv.lock` + `pyproject.toml`), CI-equivalent test run green. | partial | Pins at `pyproject.toml:15-27` and `uv.lock`; CI at `.github/workflows/tests.yml:83-92` runs `uv sync --frozen --extra test --extra reproducibility`, `uv run pytest` and `make -C .pi verify-env`. The base suite is green per the gate record `.pi/state/gate-runs/PR-034-2026-12-10T17-22-12-713Z.json` tests check (626 passed at 8c66e63, whose tree equals the base); no CI run artifact and no gate result at 78439e4 exist. | human: run one audit cycle to autofill `tests_pass` and `env_pinned`; keep the CI run artifact with the release record |
| limitations | Paper-relevant negative/limitation findings documented. | partial | Committed study limitations exist (`confirmation/RESULTS.md:20-38,153-199`; `mechanism/summary/MANIFEST.json` known_limitations, sha 28723da2…; `fixed_case_studies/README.md:249-258,477-481`), and the confirmation negative result is explicit (selected 1.553 vs target_only 1.334 and arima_111 0.9994, `confirmation/RESULTS.md:16-58`). The leaf names the paper's limitations section, and paper/ is absent from WORK. | paper: map each audit negative/limitation finding into the PAPER-state manuscript and record the mapping |

### C2 — S0/S1 finding closure

The set is derived mechanically from `.pi/state/FINDINGS.jsonl` (30 records,
deduped by id): `F-001`, `F-003`, `F-005`, `F-006`, `F-007`, `F-013`. There is
no S0 record. The ledger status vocabulary is
`verified|to-verify|refuted|unresolved` (`.pi/lib/records.ts:98`); `fixed`
never appears, so substantive closure below is re-derived from the base tree
and does not change any finding.

| ID | Severity | Finding (<=20 words) | Closure status | Closing evidence (merged PR / commit / decision) | Scoped waiver |
|---|---|---|---|---|---|
| F-001 | S1 | prForTask returns the first open PR, so a re-attempt's new PR is masked and WORK loops. | closed | `.pi/extensions/orchestrator/state-machine.ts:472-483` scans last-to-first; `:1240` requires `!fixAttemptDone`; regression at `.pi/tests/orchestrator/test_state_machine.test.ts:299-317`; merge 6ede978 / D-003. | yes, scoped: name the function, the regression test and the merge; no residual |
| F-003 | S1 | recommend() compared elpd_diff with 1.0 raw elpd units, not the pre-registered 1 dse rule. | closed | `fixed_case_studies/hyperparams/bayesian.py:441-452` divides by dse and compares z to the threshold; D-009 applied the rule and superseded T-008; frozen values at `stocks/runner.py:149` and `smart_home/runner.py:33,39-41`; `tests/test_prior_selection.py:226,781`; PR-012 merged f95310f (`.pi/state/EVENTS.jsonl:2236`). | yes, scoped: name D-009, the code and the frozen values; no residual |
| F-005 | S1 | SELECTED_CONFIG is seasonal_reg_on while README §3.4/§4.1 documented main with fs_loss_factor 0. | closed | D-012 option 1a (`.pi/state/DECISIONS.jsonl`; `confirmation/MANIFEST.json` authorization) and G-009 (`.pi/state/GATES.jsonl:20`); `fixed_case_studies/README.md:143,152,293` now names seasonal_reg_on and distinguishes main. Do not cite the stale `confirmation_readiness/evidence/B2.txt`. | yes, scoped: name D-012 1a, G-009 and the corrected README lines; no residual |
| F-006 | S1 | MAIN_MATRIX comment says development plus confirmation, but the confirmation default scores one config. | partial | The run is fixed by D-012 option 2c: 96 cells and both paired CSVs exist (`confirmation/`, sha 8489441…). Residual at base: `stocks/config.py:259` still says "development + confirmation" and `stocks/03_run_confirmation.py:61` still defaults to `[SELECTED_CONFIG]`. | yes, scoped only if it names the stale comment/default and the risk that a future default run writes a paired comparison with zero units; otherwise fix first |
| F-007 | S1 | 24 frozen confirmation universes were absent, so a confirmation run would score zero cells. | partial | E-0010/PR-025 ran it at run commit a08c5136: `confirmation/MANIFEST.json` 24 origins and 96 cells, `confirmation/cells.csv` 96 rows, 0 failures; census at `fixed_case_studies/stocks/provenance/availability_48.csv`. Residual: `fixed_case_studies/stocks/data/` is gitignored and absent here (only the 2013 universe file exists), so a clone must re-run the D-3 fetch. | yes, scoped: name the bundle, 24-origin manifest and the uncommitted-data residual; it must not claim the stage re-runs from a clone |
| F-013 | S1 | The global diff pin made the suite red for any later PR editing anything outside reaudit/. | closed | D-019 retires the global pin; `tests/test_reaudit_findings.py:271-311` keeps the test name and asserts CITATIONS completeness plus sealing, `:314-338` pins every cited path by sha256; `fixed_case_studies/reaudit/CITATIONS.json` audited_sha f51dee6 equals `reaudit/MANIFEST.json` head_sha; PR-034 merged as the base 78439e4. W-035 waives only the integrity red on the two retired assertions, not finding closure. | yes, scoped: name D-019, the per-row citation test and PR-034; no residual |

**C notes.** C1 distribution: 4 open, 4 partial, 0 closed. C2 distribution:
4 closed, 2 partial, 0 open. The two distributions differ on purpose: a
substantively closed finding is still not *ledger-closed*, because the finding
record cannot be set to `fixed` and only a supervisor/human `finding:<id>`
waiver can unblock `readinessCriteria`. C2's "closed" therefore means
"substance fixed and evidenced", not "no waiver needed". The observed S0/S1 set
equals the expected set exactly; F-006 appears in four ledger records because
`readinessCriteria` does not dedupe by id. F-026 (S2) is reported, not
adjudicated: it names `findings_closed` and `plan_items_closed` as the red
branches, and its own proof is that T-019 is selectable, so the predicate it
reports cannot be green during this task.

## Lane D — paper-evidence source map for B-05

| Bundle | Manifest path + recorded sha256 | Claims it can support | What it cannot support |
|---|---|---|---|
| `fixed_case_studies/confirmation/` | `confirmation/MANIFEST.json` = `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5`, recorded at `confirmation/SHA256SUMS:11`; run commit a08c5136, content commit 71141b6, base efdf5e1. | Per-config median Relative MAE vs persistence on 24 frozen 2023-2024 origins, 11421 units, 96/96 cells, 0 failures (`confirmation/RESULTS.md:16-58`, `confirmation/summary_by_config.csv`, `confirmation/aggregate_by_config.csv`, `confirmation/cells.csv`); the negative headline that seasonal_reg_on 1.553 loses to target_only 1.334 and arima_111 0.9994; baseline comparison on the same units; paired within-unit contrasts with descriptive intervals (pair 0 -1.196 [-1.270,-1.124], pair 1 +0.717 [0.530,0.918], `confirmation/paired_confirmation*.json`); availability census and frozen development references. | Covariance preservation (the transfer prior is a moment summary and all 24 NUTS sources are under-mixed, `confirmation/RESULTS.md:181-188`); seed stability (one seed per cell, `confirmation/RESULTS.md:155-158`); clone re-fit (raw forecasts, units and per-cell manifests are gitignored, `confirmation/README.md:95-113`); posterior-predictive calibration/CRPS/PIT/coverage (none scored; target fits are single MAP); nominal-coverage intervals; like-for-like development vs confirmation (ADVI vs NUTS confound, `confirmation/RESULTS.md:164-172`); generalisation beyond the 2023-2024 panel; that the 37 missing tickers are genuinely unavailable; any use of the mean column. |
| `fixed_case_studies/mechanism/` | `mechanism/summary/MANIFEST.json` = `28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77`, recorded at `mechanism/summary/SHA256SUMS:2`; protocol `27f71baf7c0cd6f2e38cdcf2cab0d5c96b7d4059e60b2135804e6ae12e20e6f4` at `mechanism/PROTOCOL.sha256:1`; run head 9177788. | Controlled synthetic paired contrasts: primary both_transfer/target_only plus four secondary ratios per match x history regime, 800 cells, 780 scored units, 5 draws (`summary/REPORT.md:22-52`, `mechanism/summary/aggregate.csv`); direction map (aligned-short 0.779, seasonal-mismatch-short 0.813, opposite-trend 7.244 short / 20.427 long, no-signal 5.408 / 11.040, `mechanism/summary/REPORT.md:54-63`); negative-transfer rates by regime; pre-registered verdicts H1 inconclusive, H2 supported, H3 supported only under the short-history headline, H4 supported; complete accounting 800 = 780 + 20 exclusions + 0 failures; 0/8 diagnostic cells pass the convergence gate. | Any real-data effect size or external validity (additive known DGP with no changepoints, yearly seasonality, gaps or regime shifts, `mechanism/summary/REPORT.md:190`); covariance preservation (ADVI mean-field, `mechanism/summary/REPORT.md:191`); magnitudes as typical transfer (match levels exact by construction, `mechanism/summary/REPORT.md:188-202`); seasonal-cap behaviour (inactive, `mechanism/summary/REPORT.md:194`); source-posterior adequacy (no convergence record on 10 ADVI sources); target-fit convergence (single-start MAP); nominal-coverage intervals (five draws); byte-regeneration of REPORT/table/figure without the gitignored run manifest. |
| `fixed_case_studies/prior_selection/` | `prior_selection/MANIFEST.json` = `45c5beea494bd42f7454b9404997c1062fdfa7c6a3be8d0213bfdabe8c9d4a58`, recorded at `prior_selection/REPORT.md:12` and `prior_selection/RECOMMENDATION.json:20-21`; grid commit ebcd4d6, run commit 8fe0a6d, manifest commit 9e9d26e. | Pre-registered candidate grids unchanged since the grid commit; two of seven prior decisions changed under the documented dse rule (`stocks:intercept_sd` 5.0 to 2.5, `smart_home:beta_sd` 1.5 to 1.0) with full elpd/dse margins (`mechanism/summary/REPORT.md:425-441`, `prior_selection/RECOMMENDATION.json`); the rule-unit correction history and which decisions flipped; the prior-predictive coverage veto; the T-008 supersession and re-run ids. | Re-derivation of any z, dse or coverage value in a clone (all 32 source tables are gitignored, `.gitignore:181`); convergence direction (no R-hat/ESS/divergence); independence of the pooled dse (overlapping monthly windows, pseudo-replicated); that PSIS-LOO is PSIS-LOO (silent raw-lppd fallback); calibration (the transferred prior is not a calibrated predictive); robustness of `stocks:intercept_sd=2.5` (within about 0.25 MC SE of the coverage floor); any forecast-accuracy claim (training windows only); reproduction at the base head (only at 8fe0a6d). |
| `PROGRESS.md` | No manifest and no self sha; identity is `generated 2026-12-08T06:43:02`, `commit a08c5136`, data digests smart_home da2055fe2393… and stocks 9db3efec5584… (`PROGRESS.md:8-10`), bound by `confirmation/MANIFEST.json` progress_md sha `fec5cdca8f2f600e4164d5bc338701575aa6d129cd97ae138e0f1fe729e29f3b` (the parent re-computed this and it matches). | One median Relative MAE vs persistence per model per study and stage, with unit count, share below 1 and failed cells (`PROGRESS.md:13-60`); the last real pipeline invocation with per-stage exit and elapsed (`PROGRESS.md:21-25`); that the confirmation dashboard is regenerated from the run commit rather than hand-typed. | Regression of any row into a new claim (one rounded median per model, no IQR/per-unit rows/multiplicity/seeds); independent regeneration in a clone (the generator globs gitignored units and manifests); the stocks data digest is not recomputable from the repository; any smart-home generalisation (retrospective 2016, 12 units); any claim that the selected model wins (it loses to nine baselines); integrity detection (an edit is undetectable except by re-running the generator). |
| `fixed_case_studies/DEVICE_BENCHMARK.md` | No manifest and no recorded sha256 anywhere in the repository; the file is itself the measurement record ("measured on the run machine, 2026-12-04", `fixed_case_studies/DEVICE_BENCHMARK.md:3`), produced by committed but unhashed `fixed_case_studies/device_benchmark.py`. | Wall-clock device comparisons on one machine, best of 2: MAP source 0.87 s CPU vs 1.67 s GPU, MAP target 7.93 vs 19.52, ADVI source 1.22 CPU only, NUTS nutpie source 10.98 CPU only, NUTS numpyro source 47.92 CPU vs 280.33 GPU (`fixed_case_studies/DEVICE_BENCHMARK.md:33-40`); the four stated decisions (CPU default, GPU opt-in, preallocate off for GPU, no blackjax); host and library inventory. | Any statistical or accuracy claim (no fit quality, convergence or forecast); portability of the ratios beyond one host and two model shapes; that CPU remains faster for larger models or other drivers (the file says re-run before changing a default); tamper evidence (no manifest and no sha, so an edit to a table row is undetectable without re-running the benchmark). |

**D notes.** `paper/` is gitignored (`.gitignore:184-187`), absent from the
base worktree and guard-denied for writes outside the PAPER state
(`.pi/extensions/guards/protected.ts:69-77`); the current state is WORK. This
is a source map, not a claims registry: no paper file was read or edited and no
`paper/CLAIMS.json` entry was added. The paper-relevant claims with **no committed
bundle support** at the base are covariance-transfer value; posterior-predictive
calibration/CRPS/coverage; repeated-seed stability; identified real-data
transfer effect sizes; and the MAP-heuristic disclosure (which needs a PAPER
entry, not a new run). The confirmation bundle's own negative headline and the
mechanism bundle's synthetic bounds must be cited together; omitting either is
selective.

## Ranked blockers

| Rank | Blocker | Smallest next action | Owner | Proposed next task |
|---:|---|---|---|---|
| 1 | F-026: READINESS cannot be entered while B-05/B-06 are unclaimed WORK blockers and while six S1 findings have no ledger closure. | Decide whether B-05/B-06 are PAPER-phase (excluded from the WORK readiness predicate) or authorize the scoped harness change; dedupe finding ids. | human | B-12: fix the F-026 readiness-entry predicate |
| 2 | Six S1 findings have no `finding:<id>` waiver, so `findings_closed` is open even though four are substantively fixed. | Record six scoped adjudications from C2; name the F-006/F-007 residuals or fix them first. | human | B-13: record the S0/S1 closure adjudications |
| 3 | `plan_items_closed` is open: P0-1, P0-6, P0-15, P0-17 partial; P1-4 and P1-9 open; six more P1 items partial. | Start with the cheapest P0 gaps: write `PROVENANCE.md` (P0-1) and print each study's canonical run commit (P0-6). | human+code | B-14: close the P0 provenance and retention gaps |
| 4 | PROTOCOL §11 is incomplete: no source draws, transferred covariance or posterior-predictive draws. | Extend `record_artifact` and run the six-category finalist set in one authorized run. | code+fit | B-15: emit and freeze the PROTOCOL §11 uncertainty artifacts |
| 5 | Calibration is absent and the MAP-heuristic disclosure is not in the paper. | Run coverage/CRPS on held-out forecasts; carry the disclosure into PAPER. | fit+paper | B-05/P1: calibration and MAP-heuristic disclosure |
| 6 | P1-9 negative control is not implemented; `high_weight_subset` is never read. | Implement and run `transfer_gold` vs `transfer_gold_smp` on the high-weight subset. | fit | B-16: S&P-overlap negative-control sensitivity |
| 7 | P1-5 attribution is missing: the `combined` arm is configured but never run or reported. | Run the combined arm and report the 2x2 transfer x hierarchy table. | fit+paper | B-17: four-arm transfer x hierarchy attribution |
| 8 | P1-2/P1-10 diagnostics and seed stability are single-start and single-seed. | Multi-start MAP for the four finalists; emit the smart-home seed table from existing units and run stocks seeds. | fit | B-18: finalist MAP multi-start and seed robustness |
| 9 | P1-3/P1-11 covariance-transfer value and parametric sensitivity are unmeasured. | Compare joint and marginal transfer on the same origins; inspect the 24 NUTS sources for skewness/multimodality. | fit+paper | B-19: covariance-transfer evaluation and parametric sensitivity |
| 10 | `reproducibility` cannot be evaluated in WORK: no `make verify` target and `paper/` is absent. | Run the paper build in PAPER and record the result, or re-scope the leaf by decision. | paper | B-05: PAPER build, claims registry and limitations mapping |
| 11 | The autofilled readiness gates are unrun: no `.pi/config/audit.json` and no audit cycle at the base. | Wire audit.json to the committed bundles and run one cycle; a skipped gate is not a pass. | human | B-20: wire and run one readiness audit cycle |

## Unverified in this task

- No model fit, study stage, pipeline run, data fetch, GPU, network or HPC job
  ran. No number in this report is newly computed; every quoted number names the
  committed artifact and manifest sha above.
- The four scouts had no shell, so they did not recompute a sha256 or run git.
  The parent verified the five bundle manifest shas
  (`confirmation` 8489441…, `mechanism/summary` 28723da2…, `prior_selection`
  45c5beea…, `confirmation_readiness` 7c85935…, `stocks/provenance` 1ad0196…)
  with `sha256sum`, and verified `PROGRESS.md` against the manifest-recorded
  `fec5cdc…`. The `reaudit` manifest sha f49817e was also checked but is not
  used as a closure claim.
- The gitignored result trees (`fixed_case_studies/**/results/`, `**/data/`)
  are absent or incomplete in this checkout, so no per-cell value was
  re-derived; the committed aggregates and manifests are the evidence.
- `paper/` is absent in WORK, so the paper build, `paper/CLAIMS.json` and the
  manuscript limitations section were not audited. `make verify` has no target
  in the tracked tree.
- The live autofilled gates (`confirmation_frozen`, `artifacts_complete`,
  `no_failures_hidden`, `context_excluded`, `calibration_ok`,
  `reproduce_headline`, `env_pinned`, `tests_pass`) were not run; no
  `.pi/config/audit.json` and no audit cycle exist at the base.
- The plan's own evidence clauses that require `git diff` against `main` /
  `stocks_use_case`, and the historical commit dates of the frozen origins,
  were not re-executed. `Vangja-project/` is a local-only symlink target; only
  the quoted Done-when lines in this report are available to a clone.
- The base suite result is taken from the conductor's gate record at 8c66e63
  (626 passed; `.pi/state/gate-runs/PR-034-2026-12-10T17-22-12-713Z.json`),
  whose tree is identical to the base; the parent also ran `uv run pytest -q`
  at the base and observed 626 passed. The post-change suite and the
  assertion-count comparison are in the PR body's evidence section.

## Human decisions required

1. **F-026 (a) — PAPER-phase backlog.** B-05 and B-06 are unclaimed
   `LOOP_BACKLOG.md` items that WORK cannot execute (`paper/**` is guard-denied
   outside PAPER and `paper_build` refuses outside PAPER). Decide whether they
   are PAPER-phase work excluded from the WORK readiness predicate, or
   authorize a small harness change that excludes PAPER-phase items and passes
   S0/S1 findings to the readiness supervisor as must-adjudicate notices; also
   dedupe finding ids. Without this, the only unclaimed backlog left after this
   task is B-05/B-06 and SELECT_TASK livelocks (F-026).
2. **F-026 (b) — scoped S0/S1 waivers.** Record six `finding:<id>` waivers
   naming the C2 evidence: F-001, F-003, F-005, F-013 are substantively closed;
   F-006 and F-007 are partial and their waivers must name the stale
   comment/default and the uncommitted confirmation-data residual. The audit
   records no waiver and changes no finding.
3. **READINESS timing.** The rubric is 4 open and 4 partial of 8; it is not
   ready for the supervisor. The smallest path is blockers 3-5 (P0-1/P0-6,
   §11 artifacts, calibration), which is more than one work unit. Decide
   whether to start that path now or park READINESS until the P1 study items
   are scheduled.
4. **B-05 source map.** Accept the five-row Lane D map as the only
   bundle-to-claim input to the PAPER state, with these gaps carried forward as
   "no committed support": covariance-transfer value, predictive calibration,
   seed stability, identified real-data effect sizes, and the MAP-heuristic
   disclosure. This report adds no `paper/CLAIMS.json` entry.
5. **P0-1 and P0-6 authorship.** Assign the `PROVENANCE.md` write-up (human)
   and the canonical-run-commit dashboard/README change (code) if those rows
   are to close before READINESS.
