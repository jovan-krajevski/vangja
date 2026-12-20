# next_loop decisions

Frozen decision log for the autonomous multi-dataset benchmark. Append dated entries with ID, choice, reason, and evidence path; never erase prior entries.

## D0 — Clean-slate reset after discarded T01/T02/T03 runs (2026-12-19)
- **Discarded:** all results, artifacts, loaders, study folders, paper edits, and generated state from the first loop run (T01 OPSD, T02 Melbourne, partial T03 EPA ozone). The previous configuration omitted smart-home's sign-flipping `UniformConstant` on a known anti-phase relationship (OPSD weather vs heating load) and used an inherited `FlatTrend` without justification; the human rejected those results. No outcomes from those runs are retained or used.
- **Clean slate:** workspace restored to pre-run commit `03115ca`; raw caches, results, logs, sessions, backups, and generated files from that run removed; paper restored from its pre-T01 snapshot. Task status reset to `done=0/8`, `left=8`.
- **New gate:** before any dataset experiment, `D01_design_proposals` must think through every dataset from domain common sense and write per-dataset model/prior design MDs plus a summary; **no fits/baselines/forecasts**; then the driver pauses until the human explicitly approves the exact design hashes (`uv run python -m next_loop.design approve --note "..."`). Evaluation tasks require this approval and are rejected by the driver otherwise.
- **Status counts:** `done` = accepted+evaluated datasets, `rejected` = permanently not accepted/evaluated, `left = total - done - rejected`, `vangja_wins` = done datasets where the pre-registered headline `vangja_transfer` arm has lower dataset-level median Relative MAE than the strongest baseline on identical eligible units/origins.

## D1 — Protocol frozen without model configs (T00)
- Experimental rules frozen in `next_loop/protocol/PROTOCOL.md`: suitability gate (access/licence, ≥30 units, ≥2 origins/unit, ≥5 context years, ≥80% coverage, no outcome peeking), scaling `maxabs`/`individual`, multiple origins, no development origin, baseline union, metrics/win rule, failure/provenance rules, paper/AI-use policy, and the Stage 0 human design-approval gate.
- No model components/priors are frozen at T00; these must be justified per dataset in `next_loop/design/<slug>_DESIGN.md` and approved before evaluation.

## D2 — Design proposals submitted for human approval (D01; no experiments)
- One domain-reasoned design MD per dataset plus `DESIGN_COMMON.md` and `DESIGN_SUMMARY.md` written under `next_loop/design/`. No Vangja fit, baseline forecast, or target-horizon evaluation was performed.
- Key design corrections vs discarded run: explicit domain sign/phase reasoning; `UniformConstant(-1,1)` on OPSD annual Fourier (and `[-1.5,1.5]` for BuildingsBench heating/cooling sign variation; positive `[0.5,1.5]` identity-centered for known in-phase datasets); no inherited `FlatTrend` default (single-slope `LinearTrend(n_changepoints=0)` where local drift is plausible; `FlatTrend` only where physically justified); Fourier orders reduced to 3 daily/2 weekly-mortality; priors explicitly weak a priori scaled choices with context-only validation, not claimed tuned.
- **No experiments permitted until human approves the exact design-file hashes** via `uv run python -m next_loop.design approve --note "..."`; the driver refuses `requires_design_approval` tasks until then.

## D3 — Human-triggered command-driven loop implementation (2026-12-20)
- **New contract:** replaced the autonomous task-queue workflow as the active entry point with the human-triggered pi command family `/loop/dataset/list` and `/loop/dataset/{ID}/{explain,train_eval,bayesian_workflow,approve_design,run,methodology,paper}` defined in `next_loop/LOOP_SPEC_NOTES.md`.
- **No automatic progression:** no dataset is advanced automatically; `/methodology` is the only non-pause stage once explicitly invoked. No CV, no auto model/config selection, no test truth before `/run`, no model refits in `/methodology`.
- **Pooling regimes:** shared long-context datasets use partial pooling across all short series as well; OPSD-like local-context datasets use no cross-country/cross-series pooling and partial pooling only between local long and local short series. Exact per-dataset local-pair semantics remain subject to post-`/explain` discussion.
- **Design approval:** human-only per-dataset approval records hashes of the dataset design MD + `DESIGN_COMMON.md` + `DESIGN_SUMMARY.md`; editing any design file invalidates approval and blocks `/run`.
- **Data scaling and transfer regularization** are explicit in design files and `/explain`: `maxabs`/individual on training/context windows only, shared `t_scale_params`, inverse scaling for plots/metrics; annual seasonal transfer cap active where proposed, trend-slope potential inactive under current FlatTrend-context designs and flagged for human decisions.
- **Footer cleanup:** legacy `understand_loop`/`UNDERSTAND` footer/widget and `DATASETS`/queued-dataset status widget are disabled; old loop status footer disabled; new commands render output in the transcript only when invoked.
- **Implementation scope:** OPSD adapter and full command surface implemented initially; other seven datasets have list/explain/approval support and explicit `adapter not implemented yet` errors for fitting commands until their data/study adapters are added. Old autonomous driver/status files retained only as historical reference; no old loop state/ledger touched.


## D4 — Manuscript layout and workflow-figure policy for subsequent `/paper` calls (2026-12-20)
- **Appendix order:** dataset appendices are placed before the bibliography, after existing appendices, inside `\appendix`; all appendices (A, B, C, ...) precede references. Existing misplaced inputs are moved deterministically.
- **Float drift:** `placeins` with section barriers plus explicit `\FloatBarrier` before `\appendix` and before the bibliography keep result/appendix tables and figures from drifting past appendices or references.
- **Table readability:** generated tables are no longer wrapped in `\resizebox{\textwidth}{!}`; `/paper` selects readable fonts and `\tabcolsep`, keeps narrow tables portrait, and rotates wide tables (8+ columns) to landscape `sidewaystable` (smaller font for 12+ columns). Content/claims are unchanged.
- **Bayesian workflow figures in appendix:** researchers commonly place representative diagnostic figures (prior predictive, held-out context PPC, prior-scale sensitivity, transfer-prior moments) in a supplementary/appendix section while keeping full per-unit artifacts in the repository. `/paper` copies up to two representative units' persisted workflow plots into the dataset appendix with captions containing no new empirical decimals; full plots remain under `next_loop/work/<ID>/bayesian_workflow/plots/`.


## D5 — Full audit suite, whole-paper story rewrite and folder cleanup (2026-12-20)
- `/run` now runs a resumable supplemental audit suite under `run/audit/` reusing saved context traces/core cells; `/methodology` consumes it and emits all 16 checklist analyses/tables/plots/report, with gaps only for missing precomputed artifacts.
- `/paper` now rewrites the main story (abstract, intro note, new-benchmark methodology/results/limitations/conclusion), moves old stocks/smart-home Results to an appendix, and keeps the layout/claims/figures fixes.
- Canonical new-loop dataset workspace is top-level `datasets/<ID>/` (symlinked from `next_loop/work/` for compatibility); OPSD loader implementation moved to `src/vangja/datasets/opsd_load.py` with `next_loop/adapters/opsd.py` kept as a shim; `fixed_case_studies/ARCHIVE.md` documents the frozen old archive.
- Re-running `/loop/dataset/A2_opsd/run` resumes the core checkpoints and generates missing OPSD audit artifacts; then `/methodology` and `/paper` can be rerun.


## D6 — Uniform 10-appendices structure, generic dataset adapters and visual table QA (2026-12-20)
- `/paper` maintains one appendix per dataset in fixed order (OPSD, 7 pending placeholders, smart home, stocks), all with identical top-level section headings. The old legacy appendix is split into separate smart-home and stocks appendices.
- All seven non-OPSD adapters are implemented through a normalized cache adapter; generic local/shared/weekly analysis paths and shared-panel audit fits are wired; source hints and cache format are documented in `next_loop/cache/README.md` and `src/vangja/datasets/<slug>.py`.
- Missing audit analyses present in legacy studies were added to the loop and appendix: posterior-predictive protocol categories, arm/negative-control ablation summary, prior-selection workflow table, failure/availability accounting, descriptor summary, QA/retention/audit-flag tables.
- `/paper` now performs mandatory visual table QA: one rendered PDF table page PNG per fresh pi subagent; failure blocks paper acceptance.
- Global story claims live in `next_loop/work/paper_story/paper/claims.json`; per-dataset appendix claims stay in `next_loop/work/<ID>/paper/claims.json`.
