# LOOP_BACKLOG — the human's seeded priorities

The loop's SELECT_TASK planner reads this file first. Each item is a task
candidate: turn it into a proper `task` record with acceptance criteria and
deliverables, then work it. When an item is done, move it to "Done" with the PR
and artifact paths — do not delete it.

Rules that apply to every item: work on `work/T-###-*` branched from
`vangja_loop_20261018`; never merge into `main`; every number names its
artifact manifest; no silent exclusions; tests strengthen-only.

## Now (P0)

### B-01 — Full pipeline run and the progress dashboard
Run `uv run python fixed_case_studies/run_pipeline.py --study all --profile full`
(the single entry point; resumable). It fetches data, runs the frozen matrices,
classical baselines, reports and `leaderboard.py` → `PROGRESS.md`.
Acceptance: both studies finish (or a recorded subset with availability
accounting), every stage has a manifest hash, `PROGRESS.md` has one median
Relative MAE per model with the artifact path behind it, failures/availability
are reported. Do not run confirmation here.
Evidence: `fixed_case_studies/results/pipeline/<run>/manifest.json`,
`PROGRESS.md`, `fixed_case_studies/*/results/report/`.
Note: the stocks fetch downloads hundreds of tickers per origin and is I/O-bound;
give that experiment record `resources.noProgressMinutes = 120` so the watchdog
does not mistake a slow provider for a stuck sampler. The study jobs keep 30.

### B-02 — Prior selection for the long-context model (appendix)
Run `fixed_case_studies/prior_selection/run.py` for stocks and smart home after
the fetch. Freeze the selected context priors in `build_source_model` /
temperature model with a comment naming the evidence. Write the appendix
evidence (`paper/main/generated/prior_selection.tex` is generated). The procedure
is `fixed_case_studies/prior_selection/README.md`; it must never touch a test
horizon.
Acceptance: coverage + LOO + NUTS tables exist with seeds and timings; a written
recommendation uses the conservative 1-dse rule; the selected values are frozen
and the appendix compiles.

### B-03 — Re-audit the historical findings against the current code
Go through `Vangja-project/audit/FINDINGS.md` and `Vangja-project/REVIEW/PLAN.md`
P0/P1. For each finding: reproduce the claimed defect on the current HEAD, mark
fixed / still-open / refuted, with a command and observed output. Fix every
still-open S0/S1 with a test that would have caught it. Do not trust the
"fixed" claims in `fixed_case_studies/README.md`; verify them.
Acceptance: a table of finding → status → evidence command; all S0/S1 closed or
waived; new tests for every fix; the audit's `verify_traceability` still passes.

### B-04 — Confirmation protocol verification (human gate)
Verify `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` against its
`.sha256`, confirm the development run selected one frozen configuration, and
prepare the confirmation command. **Do not run confirmation** until the human
approves the `confirmation` gate. Once approved, run
`run_pipeline.py --study stocks --stages confirmation --allow-confirmation` and
label every output `confirmation`. If the data cannot be reconstructed, record
the fallback (retrospective evaluation) and narrow the claims.
Acceptance: hash verified before any fit; development summary + frozen config
recorded; the gate approval is in the ledger; confirmation artifacts carry the
frozen-origin hash.

### B-05 — Revise the main manuscript from artifacts
The scaffold is `paper/main/paper.tex`; the historical tables are in
`paper/main/legacy_tables/` and must not be reused. Remove the DRAFT banner only
when every empirical decimal has a `paper/CLAIMS.json` entry and
`paper/claims_check.py` passes. Rewrite the results section from
`paper/main/generated/`, disclose the S&P 500 overlap, survivorship, MAP
optimizer, calibration limitation, negative transfer, and AI use. The venue is
Journal of Forecasting (`.pi/config/project.json`).
Acceptance: `paper_build` compiles and claims-check passes; every table is
generated; limitations/AI-use/reproducibility statements present; the review
rubric passes.

## Next (P1)

### B-06 — Software paper (JSS)
`paper/jss/paper.tex` is the scaffold. Align the API description with the
actual `fit()`/`predict()`/transfer API, make every code example runnable from
a clean `uv sync`, add the computational-details block (versions, seeds, timing),
and generate the benchmark section from artifacts. Target: Journal of
Statistical Software.
Acceptance: PDF compiles, examples run, benchmark numbers have claims, the
package's public README claims are qualified consistently.

### B-07 — Data provenance for every origin
Complete `fixed_case_studies/stocks/01_fetch_data.py` for all development (and
confirmation after the gate) origins; write per-origin universe files and
availability, SHA-256 sidecars, and a manifest that records the frozen Wikipedia
revision. Record delisted/missing tickers; never interpolate across the split.
Acceptance: `data_sha256.json` covers every cached file; availability.csv has a
row per origin; the universe reconstruction is reproducible from the frozen
revision.

### B-08 — Mechanism study (synthetic/semi-synthetic)
Build the controlled study in `REVIEW/PLAN.md` P2-2: matching/mismatching trend
and seasonality, short-history length, horizon, context certainty, negative
transfer. It is the evidence for "when transfer helps".
Acceptance: seeded, checkpointed cells; a table/figure generated from artifacts;
claims recorded; it distinguishes transfer from pooling.

### B-09 — Parallel workers where the work is independent
Use `dispatch_parallel` (max 4) for independent audit workstreams, literature
verification, and paper sections. Require disjoint file ownership per worker and
a merge step; never let two workers edit the same file. Document one observed
parallel run (usage + session paths) as evidence.
Acceptance: a real `dispatch_parallel` invocation with 2–4 workers, disjoint
deliverables, and a merged result; the sessions are persisted under
`.pi/state/sessions/`.

### B-10 — Package and docs claims
Qualify the public README/PyPI description (performance, uncertainty,
covariance claims) and keep `docs/` notebooks runnable. Add a CI-equivalent
check that installs from the sdist and runs the suite.
Acceptance: `make -C .pi verify-env` green, notebooks execute, README claims are
backed or qualified.

### B-11 — Pre-merge provenance for evidence directories
PR-001 declared eight evidence *files* and the pre-merge provenance check
(`.pi/extensions/orchestrator/gates.ts:352-390`) demanded a manifest beside each,
which no tool produces; the merge message offers only "fix the branch or record a
supervisor waiver", and the PR footer is append-only (`pr_open`), so the loop
cannot correct itself. The human operator had to hand-write eight truthful
sidecars (decision D-002). Fix: a PR may declare an evidence *directory* with one
`manifest.json` (the parent-artifact exemption already exists but is unreachable
for file declarations), and the red-gate message must name the remedy the loop
can act on. Acceptance: a test that a directory-declared evidence artifact passes
provenance; no hand-written sidecars are needed to merge an evidence PR; no gate
is skipped or loosened.

## Done

### B-00 — Make the loop self-hosting (harness fix)
Done: T-005 → PR-002 → RV-002 accept → merged `40b64f5` (tag
`run/run-20261205005223/merge/2`). F1-F4 fixed and tested; `make -C .pi verify-env`
green in a human shell and with `PI_LOOP_ROOT` set; smoke 20/20. Evidence
`.pi/artifacts/t005-b00/README.md` + `manifest.json` (commit_sha ccc5974).

### T-004 (B-01 dry-run gap) — done earlier the same run
PR-001 → merged `eb436dd`: a `--dry-run` manifest records `dry_run:true`,
`ok:false`, `status:dry_run`; leaderboard picks the newest real invocation. 18
tests. (Backlog item: GAP:dryrun-ok-true.)
