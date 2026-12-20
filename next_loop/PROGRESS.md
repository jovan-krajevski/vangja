# next_loop progress (human-driven loop)

Status is now tracked per dataset in `next_loop/work/<ID>/state.json`; the old
autonomous queue/status bar is retired.  No dataset has been advanced
automatically and no new experiment has been run in this implementation pass.

| dataset ID | slug | design | train_eval | bayesian_workflow | approval | run | methodology | paper |
|---|---|---|---|---|---|---|---|---|
| A2_opsd | opsd_load | pending human review | not_run | not_run | PENDING | not_run | not_run | not_run |
| A7_pedestrian | melbourne_pedestrian | pending human review | not_run | not_run | PENDING | not_run | not_run | not_run |
| A5_ozone | epa_ozone | pending human review | not_run | not_run | PENDING | not_run | not_run | not_run |
| A4_mortality | eurostat_mortality | pending human review | not_run | not_run | PENDING | not_run | not_run | not_run |
| A3_solar | monash_solar | pending human review | not_run | not_run | PENDING | not_run | not_run | not_run |
| A1_buildingsbench | buildingsbench | pending human review | not_run | not_run | PENDING | not_run | not_run | not_run |
| A8_bikeshare | bike_share | pending human review | not_run | not_run | PENDING | not_run | not_run | not_run |
| A6_camels | camels_streamflow | pending human review | not_run | not_run | PENDING | not_run | not_run | not_run |

Use the pi commands `/loop/dataset/list` and `/loop/dataset/{ID}/...` (or
`uv run python -m next_loop.cli ...`) to run steps explicitly.  The human
controls when to move to the next dataset.
