# Frozen benchmark protocol (T00 output)

`T00_protocol_freeze` writes `PROTOCOL.md` here and validates `datasets.csv` before any dataset evaluation. **Model components, configs, and priors are deliberately not frozen here**: Stage 0 (`D01_design_proposals`) proposes them per dataset in `next_loop/design/<slug>_DESIGN.md`, and the human must approve the exact files via `next_loop/design/APPROVAL.json` before any experiment/fit. This directory is new-loop documentation, separate from the old frozen `fixed_case_studies/protocol/` which must not be modified.
