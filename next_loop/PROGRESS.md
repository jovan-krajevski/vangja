# next_loop progress

Status is derived from `next_loop/tasks.json` into `next_loop/STATUS.json`; the pi status bar reads it via `.pi/extensions/dataset-status/index.ts`.

**Current state: clean slate after discarding the first T01/T02/partial-T03 runs; T00 protocol and D01 design proposals are written. The loop is PAUSED awaiting human approval of `next_loop/design/*` — NO EXPERIMENTS before approval.**

## Design phase

| task | status | output |
|---|---|---|
| T00_protocol_freeze | done | `next_loop/protocol/PROTOCOL.md`, dataset queue |
| D01_design_proposals | done | `next_loop/design/DESIGN_COMMON.md`, `DESIGN_SUMMARY.md`, one `next_loop/design/<slug>_DESIGN.md` per dataset; NO fits; **awaiting human approval** |

## Dataset progress (evaluation tasks gated by design approval)

| order | dataset | task id | status | win | evidence |
|---:|---|---|---|---|---|
| 1 | A2 OPSD country load | T01_opsd_load | queued (awaiting design approval) | — | — |
| 2 | A7 Melbourne pedestrian | T02_melbourne_pedestrian | queued (awaiting design approval) | — | — |
| 3 | A5 EPA daily ozone | T03_epa_ozone | queued (awaiting design approval) | — | — |
| 4 | A4 Eurostat weekly mortality | T04_eurostat_mortality | queued (awaiting design approval) | — | — |
| 5 | A3 Monash solar | T05_monash_solar | queued (awaiting design approval) | — | — |
| 6 | A1 BuildingsBench | T06_buildingsbench | queued (awaiting design approval) | — | — |
| 7 | A8 Bike-share | T07_bike_share | queued (awaiting design approval) | — | — |
| 8 | A6 CAMELS streamflow | T08_camels_streamflow | queued (awaiting design approval) | — | — |

## Log

- 2026-12-19: T00 protocol and D01 design proposals written from common-sense domain reasoning (no experiments). **Awaiting human approval via `uv run python -m next_loop.design approve --note "..."` before T01–T08 can run.**

- 2026-12-19: First-run results discarded; workspace cleaned to pre-run commit; no experiment outcomes retained.
- Loop has a mandatory Stage 0 model-design human approval gate before any evaluation task.
