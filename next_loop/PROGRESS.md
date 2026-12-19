# next_loop progress

Status is derived from `next_loop/tasks.json` into `next_loop/STATUS.json`; the pi status bar reads it via `.pi/extensions/dataset-status/index.ts`.

Run `uv run python -m next_loop.status show` for the current counts and `uv run python -m next_loop.tasks list` for the task queue. Update this file after each dataset/task outcome with dated notes pointing to `next_loop/results/<slug>/summary.json` and `fixed_case_studies/<slug>/README.md`.

## Dataset progress

| order | dataset | task id | status | win | evidence |
|---:|---|---|---|---|---|
| 1 | A2 OPSD country load | T01_opsd_load | queued | — | — |
| 2 | A7 Melbourne pedestrian | T02_melbourne_pedestrian | queued | — | — |
| 3 | A5 EPA daily ozone | T03_epa_ozone | queued | — | — |
| 4 | A4 Eurostat weekly mortality | T04_eurostat_mortality | queued | — | — |
| 5 | A3 Monash solar | T05_monash_solar | queued | — | — |
| 6 | A1 BuildingsBench | T06_buildingsbench | queued | — | — |
| 7 | A8 Bike-share | T07_bike_share | queued | — | — |
| 8 | A6 CAMELS streamflow | T08_camels_streamflow | queued | — | — |

## Log

- Loop scaffold created; awaiting T00 protocol/config freeze.
