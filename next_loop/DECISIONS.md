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
- Key design corrections vs discarded run: explicit domain sign/phase reasoning; `UniformConstant(-1,1)` on OPSD annual Fourier (and `[-1.5,1.5]` for BuildingsBench heating/cooling sign variation; positive `[0,2]` for known in-phase datasets); no inherited `FlatTrend` default (single-slope `LinearTrend(n_changepoints=0)` where local drift is plausible; `FlatTrend` only where physically justified); Fourier orders reduced to 3 daily/2 weekly-mortality; priors explicitly weak a priori scaled choices with context-only validation, not claimed tuned.
- **No experiments permitted until human approves the exact design-file hashes** via `uv run python -m next_loop.design approve --note "..."`; the driver refuses `requires_design_approval` tasks until then.
