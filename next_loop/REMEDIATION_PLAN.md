# Remediation plan after OPSD review (2026-12-20)

This file records the honest state after the human reviewed the first OPSD run
and the paper update. It is the checklist for the next implementation pass.

## 1. What was actually run on OPSD (and what was not)

Artifacts: `next_loop/work/A2_opsd/` (state timestamps in `state.json`).

- **`/train_eval`**: training-only diagnostics for DE/FR at origin 2018-01-01.
- **`/bayesian_workflow`**: context-only prior predictive, prior-scale
  sensitivity, held-out context PPC and transfer-prior sanity for DE/FR.
- **`/run`**: 4 origins (2018-01-01, 2018-04-02, 2018-07-02, 2018-10-01),
  36–38 OPSD countries per origin, 4,142 metric rows, 7 recorded exclusions.
  Context models were NUTS; target models were single-start **MAP point fits**
  with the three core Vangja arms (`vangja_transfer`, `vangja_notransfer`,
  `vangja_target_only`), `vangja_oracle`, `vangja_context_group`, mandatory
  baselines, and `vangja_transfer_trend` unavailable per design.
  Runtime: about 26 minutes (03:05–03:31 UTC).
- **`/methodology`**: only saved-artifact aggregation: comparison tables,
  paired descriptive contrasts, negative-transfer rates, arm inventory,
  Section-11 inventory and an explicit `gaps.csv`. Runtime: seconds.

**Not run on OPSD** (explicitly listed as gaps in
`next_loop/work/A2_opsd/methodology/tables/gaps.csv`):

- target posterior predictive / calibration / CRPS / coverage / PIT (no target
  NUTS/predictive draws exist; run is point-only);
- covariance comparison/evaluation (parametric vs `prior_from_idata` target
  comparison);
- parametric-transfer sensitivity;
- scaling-transform sensitivity;
- repeated seeds;
- MAP multi-start diagnostics;
- seasonal-cap ablation;
- synthetic mechanism probe;
- context arms X/P/A/N/S (`not_defined`) and four-arm combined ablation;
- prior-selection/PSIS-LOO-style context analysis was not part of this new
  design; context-only workflow evidence exists instead.

So the core grid was genuinely run, but the audit-requested analysis suite was
**not** run for OPSD. The speed was because target fits were MAP point fits and
the additional audit suite was not implemented/precomputed.

## 2. Why the paper command did not tell the new story

`next_loop/paper_update.py` currently:

1. backs up local `paper/`;
2. copies representative workflow plots;
3. writes `paper/main/dataset_appendix_<slug>.tex`;
4. writes a claims sidecar and updates the AI-use statements;
5. refreshes JSS registries/manifests;
6. runs `paper_build/build.py` (which regenerates the **old** stocks/smart-home
   tables and results prose from the old frozen bundles and merges new claims);
7. runs `--check`, layout pass, and LaTeX compile.

It does **not** rewrite the main abstract, introduction, contributions,
methodology, results, discussion, limitations or conclusion around the new
datasets. That is why OPSD appears only in Appendix C and the main paper stays
stocks/smart-home-heavy. This violates the requested `/paper` scope and story
policy (new datasets = main evidence; smart home = development showcase; stocks
= for-fun negative/boundary case).

## 3. Folder structure problem

Current split:

- `fixed_case_studies/smart_home`, `fixed_case_studies/stocks` — legacy case
  studies;
- ~25 sibling folders under `fixed_case_studies/` mixing audit analysis
  code/evidence (`calibration`, `covariance_*`, `four_arm`, `map_multistart`,
  `mechanism`, `negative_control`, `negative_transfer`, `parametric_sensitivity`,
  `posterior_predictive`, `repeated_seeds`, `scaling_sensitivity`,
  `seasonal_diagnostics`, `section11*`, `confirmation*`, `hyperparams`,
  `prior_selection`, `reaudit`, `protocol`, ...) with paper-evidence packages
  (`paper_tables`, `p2_3_evidence`, `jss_paper`) and shared code;
- `next_loop/work/A2_opsd` — new dataset artifacts, while the spec called for
  per-dataset artifacts/loaders under the accepted dataset tree
  (`fixed_case_studies/<slug>/`, `src/vangja/datasets/<slug>.py`).

Moving old frozen evidence folders is path-sensitive: `paper_build/build.py`,
`paper/CLAIMS.json`, MANIFEST files and many tests embed
`fixed_case_studies/...` paths. A clean split needs either a compatibility
layer/symlinks or a deliberate path migration with regenerated manifests and
claims.

Recommended target layout (requires human choice):

```
studies/
  legacy/          # old smart_home and stocks studies (frozen/read-only)
  audit/           # old audit analysis code/evidence packages
  paper/           # old paper evidence builders (paper_tables, p2_3_evidence, jss_paper)
  datasets/        # new loop datasets, e.g. opsd_load/ or A2_opsd/
    opsd_load/
      design/
      train_eval/
      bayesian_workflow/
      run/
      methodology/
      paper/
```

with dataset loaders in `src/vangja/datasets/<slug>.py` and tests under
`tests/`.

## 4. Required implementation work before the next paper update

1. **Restructure paths** (chosen layout) and migrate new-loop code/state/claims
   paths cleanly; keep old frozen artifacts verifiable or compatibility-linked.
2. **Extend `/run` artifact production** to pre-register and save everything
   needed for the audit suite (target NUTS/predictive draws for representative
   subsample/finalists, covariance/parametric/scaling/repeated-seed/multistart/
   cap-ablation/mechanism/context-arm artifacts), or run a dedicated
   pre-registered supplemental stage. Extend `/methodology` to compute all
   those analyses without refitting and emit real results rather than gaps.
3. **Rerun OPSD** with the extended suite after explicit human approval/design
   amendment (compute will be substantially longer than the 26-minute core MAP
   run).
4. **Rewrite `/paper`** so it updates the whole main manuscript narrative and
   generated main tables/figures for the new datasets, demotes stocks to the
   for-fun negative/boundary role, keeps smart home as development showcase
   only, updates abstract/intro/methodology/results/discussion/limitations/
   conclusion/claims, then verifies layout, claims and compilation.
5. Only after those steps should `/paper` be considered complete; a compile or
   check failure must fail the command loudly.

## 5. Other LOOP_SPEC_NOTES requirements missed in the first implementation

These were present in `next_loop/LOOP_SPEC_NOTES.md`; they were not
unmentioned extras.

- §3.3 generic `/train_eval`: only the OPSD adapter exists; other seven
  datasets raise "adapter not implemented yet" (disclosed in README, but the
  spec asks for generic per-dataset implementation/loaders).
- §3.4 `/bayesian_workflow`: only OPSD local-context is wired; shared-context
  datasets are explicitly refused; target/training posterior-predictive or
  uncertainty diagnostics were not included; approval workflow artifacts are
  not hashed by `/approve_design` (design files only).
- §3.6 `/run`: target fits are MAP-only; no target NUTS/predictive draws were
  saved; context arms X/P/A/N/S, four-arm/combined, matched trend contrast,
  negative-control context, and trend-transfer arms are absent or marked
  unavailable; covariance/parametric/scaling/repeated-seed/multistart/cap/
  mechanism artifacts were not precomputed; `run` therefore could not support
  a no-refit audit `/methodology`.
- §3.7 checklist items missed: full arm/context ablation and four-arm/trend
  contrasts (2), negative/control context arms (4), full Bayesian-workflow
  tables/plots compilation and prior rationale (5), posterior predictive/
  calibration/uncertainty (6), covariance comparison/evaluation (7),
  parametric sensitivity (8), scaling sensitivity (9), repeated seeds (10),
  seasonal diagnostics/cap ablation (11), MAP multistart (12), mechanism
  probe (13), complete Section-11 retained-artifact inventory (14),
  comparison with old smart_home/stocks methodology (15), and several
  audit-flagged items (16) were reduced to `gaps.csv` entries rather than
  implemented analyses.
- §3.8 `/paper`: did not rewrite main abstract/introduction/contributions/
  methodology/results/discussion/limitations/conclusion, did not make new
  datasets the main evidence, did not demote stocks to the for-fun negative
  case, did not keep smart home strictly a development showcase in the main
  narrative, did not replace old generated main tables/results, did not
  visually inspect rendered PDF pages, and did not preserve/update previous
  claims with explicit qualifications/retractions.
- §6 artifact/loader layout: new dataset artifacts live under
  `next_loop/work/<ID>/` and loader under `next_loop/adapters/opsd.py`
  instead of the documented per-dataset study tree and
  `src/vangja/datasets/<slug>.py`.
- §6/§7 local-context pooling: the OPSD per-country target fit is still a
  single-series `n_groups=1` partial-pooling fit; the genuine local
  long-series/short-series hierarchical implementation was left unresolved
  for post-`/explain` discussion rather than implemented and confirmed.
