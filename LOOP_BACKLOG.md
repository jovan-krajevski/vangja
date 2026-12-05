# LOOP_BACKLOG — the human's seeded priorities

The loop's SELECT_TASK planner reads this file first. Each item is a task
candidate: turn it into a proper `task` record with acceptance criteria and
deliverables, then work it. When an item is done, move it to "Done" with the PR
and artifact paths — do not delete it.

Rules that apply to every item: work on `work/T-###-*` branched from
`vangja_loop_20261018`; never merge into `main`; every number names its
artifact manifest; no silent exclusions; tests strengthen-only.

## Now (P0)

### B-00 — Make the loop self-hosting (harness fix; must precede B-01/B-03)
Human instruction, 2026-12-05 (monitor pass, ledger event EV-000007): the loop's
harness defects must be fixed by the loop itself, before B-01 spends hours of
compute and before B-03 re-audits anything. Reordering note for the readiness
supervisor / SELECT_TASK planner: enqueue this item as a P0 task and make it the
next work item by closing T-001 (B-01) and T-002 (B-03) as `blocked` (never
`rejected`) with evidence `"deferred behind B-00 (harness); both remain P0 here
and are re-created from this file after B-00 merges"`. Do not close T-003/T-004;
they are harness items too.

Defects, each with the command that shows it:
1. **F1 vacuous SELECT_TASK→READINESS shortcut.** `.pi/extensions/orchestrator/state-machine.ts:1077-1081`
   fires on `selectableTasks==0 && readinessCriteria.green`, and the criteria are
   vacuously green with an empty ledger, so the planner never reads this file.
   Reproduce: `EVENTS.jsonl` 2026-12-05T00:52:31 (boot → READINESS in 8 s with
   0 tasks). Acceptance: with 0 tasks and unclaimed items here, the conductor
   spawns the planner (regression test fails before, passes after).
2. **F2 readiness verdict cannot be recorded.** The brief requires
   `.pi/state/READINESS.json` (`state-machine.ts:863-876,1479`) but
   `.pi/extensions/guards/protected.ts:87-95` denies `.pi/state/**` to every
   role, so `readiness-pass`/`readiness-fail` (`state-machine.ts:1446-1468`)
   can never fire and READINESS re-spawns forever. Evidence:
   `.pi/artifacts/readiness/READINESS-20261205T0205.json` (`intended_path`,
   `B-state-write-denied`). Acceptance: the verdict is recordable (either allow
   the supervisor to write exactly that one path, or have the conductor consume
   `.pi/artifacts/readiness/READINESS-*.json`) with a test; no manual file copy.
3. **F3 `step.sh --forever` is inert.** `cli.ts:82-90` performs exactly one
   action for `step` and ignores `--forever`/`--max-steps`; continuous running
   needs `start`. Acceptance: the documented `--forever` keeps stepping (test
   asserts it), and README/`.pi/loop/README.md` match the code.
4. **F4 `make -C .pi verify-env` is false-red inside any loop child.**
   `test_understand_loop.test.ts:283-316` resolves its repo root from ambient
   `PI_LOOP_ROOT` (`extensions/understand/index.ts:46`), which `sandbox.ts:171`
   sets to the real repo, so the test writes real `.pi/state` and the guard
   denies it (`actual 0, expected 2`). Reproduce inside a child:
   `PI_LOOP_ROOT=$PWD node --test .pi/tests/test_understand_loop.test.ts`
   (see the readiness evidence `B-harness-red`: 4 failing tests). Acceptance:
   that command is green; the test is hermetic; `env -u PI_LOOP_ROOT make -C .pi
   verify-env` and the child-env run both pass. Note the bootstrapping trap: run
   your own checks with `env -u PI_LOOP_ROOT` until your fix lands.

Also write the task brief where the guard permits it (the enqueue message asks
for `.pi/state/tasks/<id>.md`, which no role may write) — put it in
`.pi/artifacts/tasks/<id>.md` and cite that path from the PR; note the
contradiction in the PR so F2's fix covers briefs too.

Out of scope: changing the audit rubrics, the protocol, or any test's assertions
to make this pass. Tests strengthen-only; `make -C .pi smoke` stays 20/20.
Compute: none (CPU-only test work).

### B-01 — Full pipeline run and the progress dashboard (deferred behind B-00)
> Held until B-00 merges: F4 makes `make -C .pi verify-env` red in every child,
> which would fail B-01's review and waste the multi-hour run. Re-created from
> this file once the harness is green.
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

### B-03 — Re-audit the historical findings against the current code (deferred behind B-00)
> Held with B-01: the re-audit's "fix every still-open S0/S1 with a test" runs the
> same suites F4 breaks inside a child session. Re-created from this file once
> B-00 merges.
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

## Done

(move finished items here with PR id, merge SHA, artifact path)
