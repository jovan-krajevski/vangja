# next_loop decisions

Frozen decision log for the autonomous multi-dataset benchmark. Append new dated entries with ID, choice, reason, and evidence path; never erase prior entries.

## D0 — Loop scaffold initialised (2026-12-19T01:53:26Z)
- Initial dataset queue is the 8 Tier A datasets from `paired_time_series.md` in feasibility order (A2 OPSD, A7 Melbourne pedestrian, A5 EPA ozone, A4 Eurostat mortality, A3 solar, A1 BuildingsBench, A8 bike-share, A6 CAMELS).
- Fit-free suitability gate thresholds: public access + verified licence, >=30 eligible units, >=2 non-overlapping origins per retained unit, >=5 calendar years context, >=80% coverage; reject/defer with reason, no Vangja outcome peeking.
- **No development origin:** do not reserve a confirmation origin for hyperparameter tuning; global configs are frozen by T00 before target fits; all origins are confirmation/held-out.
- Status-bar counts: `done` = accepted+evaluated datasets, `rejected` = permanently not accepted/evaluated, `left = total - done - rejected`, `vangja_wins` = done datasets where the pre-registered headline Vangja transfer arm has lower dataset-level median Relative MAE than the strongest baseline on identical eligible units/origins.
- T00 will freeze the detailed protocol and model configs; dataset tasks cannot run before T00 is done.
- Paper AI-use statement policy: state that AI/LLM tools were used only to run the experiments (the methodology / experimental execution pipeline), while the key ideas behind Vangja and transfer learning in the Bayesian setting are human-made contributions of the authors. Keep this consistent in `paper/main` and `paper/jss`.
