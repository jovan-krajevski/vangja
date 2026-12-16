# Seasonal-potential diagnostics (T-035 / PLAN P1-8) — D-051 repair bundle

- **Task:** T-035 (PLAN P1-8, seasonal-potential diagnostic verification).
- **Pre-registered repair design:** `fixed_case_studies/seasonal_diagnostics/DESIGN.md` (sha256 `bdb6a687ad09deec85ed1296723a2ad1b5a4332d64eeddc6a05aa64f46996ca4`, `DESIGN.sha256` sidecar `6ab3662c7308de4e2bb7f3522b865e1deec93b6048a683f94fb726349f9b8c6f`), committed before any new fit and confirmed by the methodologist with no protocol amendment (D-051 Option 1).
- **Preserved v1 failure evidence:** `failure_evidence_v1/` (complete, never-edited v1 bundle; v1 DESIGN.md sha256 `d47f6b8ba7d09b33b3f8dbdf2c37832c955295719a55f6d73b92d6f30c4228dd`, v1 DESIGN.sha256 sha256 `70e05039603188b44ffb4f9f22da7b1ce9513302389dd25d7e3411cb5059a47f`, v1 MANIFEST.json sha256 `0db74ef6b9208d438ce123d0ae01d6e4e46070228aad3158d6199b9c81134d45`, 14 files, `SHA256SUMS` 13/13; v1 result remains `failure_requires_amendment` on `elbo_tail_not_settled`).
- **Bundle MANIFEST sha256:** `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` (`MANIFEST.json`).
- **Stage:** `fixed_case_studies/stocks/14_seasonal_diagnostics.py` (stage label `seasonal_diagnostics`, tests `tests/test_seasonal_diagnostics.py`).
- **Base sha:** `12f70d08f011482e0b7ba78bb865402d412d1951`; branch `work/T-035-p18-seasonal-diagnostics`; fit-run commit(s) `5ae6c55d58f7b59b4f6fd5a1ec19df99769a4c86`.

## What was run

Exactly 10/10 fixed mean-field ADVI diagnostic cells mirroring T-031's frozen panel: 4 stocks frozen CONFIRMATION_CONFIGS at origin `2023-01-01` (target seeds 42/43/44/45, cached ^GSPC NUTS source seed 120042) and 6 smart-home finalist cells (`main`/`no_transfer` x `primary`/`origin_apr`/`origin_jul`, seed 42, cached temperature traces seed 42). Frozen model/preprocessing/transfer/data were reused read-only; stage label `seasonal_diagnostics`; separate gitignored results tree `stocks/results/seasonal_diagnostics_v2/`; no source/temp refit; save_uncertainty=False; no predict/forecast/units/predictive-draw emission; no scoring/selection/ranking/re-scoring; method=advi, samples=200, cores=1.

**D-051 repair protocol (thresholds unchanged from v1):** the initial block is the exact frozen `pm.fit(n=2000, method="advi", ...)` path (same seed/initvals/model/data/transfer/kwargs), then the same ADVI optimizer state is continued with `ADVI.refine(2000)` blocks up to 30 blocks (60000 iterations). At each block endpoint `n=2000*k` the unchanged tail criterion (`tail_window=200`, `tail_rel_tol=0.05`) is evaluated on the prefix; the fit stops at the first `k>=2` where the criterion passed at both `k-1` and `k` (two consecutive block endpoints). If no such stop is reached by block 30, the cell records `settled_flag=false`/`converged_flag=false` and trigger 2 fires (diagnostic validity). The full per-iteration ELBO trace and per-block checkpoint history were captured from the actual optimization via tested local wrappers on `pymc.fit` and `ADVI.fit` with no src edit; only the first 2000-iteration optimization prefix is identical to v1/T-031, and posterior draws at the stopped approximation are new.
Observed stopping iterations: 4000-8000 per cell; settled cells 10/10; `elbo_trace.csv` contains the deterministic per-cell grid `sorted(set(range(0, n, 100)) | {n-1})` for each recorded stopping `n`.

## Pre-registered smoothing decision

- **Decision:** `smoothing_not_required`; `smoothing_applied=false`; `model_change_applied=false`.
- **Triggers:** `none`; trigger_class `none`.
- **Rule thresholds:** boundary primary tolerance `0.01` (`|m|<=tol` near boundary), concentration `0.5`, ELBO tail window `200` / relative tolerance `0.05` / block size `2000` / max blocks `30` / two consecutive checkpoints `2` (n range `4000-60000`).
- **Evidence:** 10 ELBO cells, max final tail_rel_change `0.03667414661577293`, nonfinite/length failures `[]`, unsettled cells `[]`; 20 boundary rows, 1 cap-active row(s), max frac_active `0.0`, max frac_near_boundary `0.0`; MAP cap-active configs `['seasonal_reg_on']` with n_at_transform_boundary `0` and n_nonfinite_jac_l2 `0`; 34 sealed NUTS rows, 0 cap-active.
- **Rationale:** Pre-registered repair rule not triggered on the fixed 10-cell panel: all 10 ELBO traces finite, valid block lengths and settled under the unchanged tail criterion (window 200, tol 0.05) at two consecutive block endpoints within 30 blocks (n_iterations range 4000-8000; max final tail_rel_change 0.03667414661577293 <= 0.05); 1 cap-active boundary row(s) have margin_status=ok with max frac_active 0.0 and max frac_near_boundary 0.0 (not both >= 0.5); cap-active MAP summary has n_at_transform_boundary=0 and n_nonfinite_jac_l2=0; all 34 sealed NUTS rows are cap-inactive. Baseline remains unsmoothed; no src/config/model smoothing was applied and no smoothing comparison was run.
- **Explicit statement:** no src/config/model smoothing was applied; smoothing is a compared model change requiring a separate amendment/task.

## Cap-active vs structurally cap-inactive components

- Cap-active boundary rows: 1 (stocks `seasonal_reg_on` yearly `fs_0`, 472 groups, `lam=1/366`); cap-inactive structural rows: 19 with explicit reasons (`cap_inactive_reason`).
- Frozen-config note: `smart_home/config.py:82` sets `main.loss_factor=0.0`, so smart-home `main` is structurally cap-inactive (the brief's 1.0 refers to `regularised`, which is not in the fixed panel); no config edit.

## Boundary summary (20 rows)

| tag | component | cap_active | margin_status | frac_active | frac_near_boundary | n_groups | n_draws |
|---|---|---|---|---|---|---|---|
| `seasonal_reg_on__2023-01-01__seed42__seasonal_diagnostics` | `fs_0` | `True` | `ok` | `0.0` | `0.0` | `472` | `200` |
| `seasonal_reg_on__2023-01-01__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `no_transfer__2023-01-01__seed43__seasonal_diagnostics` | `fs_0` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `no_transfer__2023-01-01__seed43__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `transfer_only__2023-01-01__seed44__seasonal_diagnostics` | `fs_0` | `False` | `ok` | `0.38602754237288134` | `0.019724576271186442` | `472` | `200` |
| `transfer_only__2023-01-01__seed44__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `target_only__2023-01-01__seed45__seasonal_diagnostics` | `fs_0` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `target_only__2023-01-01__seed45__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `main__primary__seed42__seasonal_diagnostics` | `fs_0` | `False` | `ok` | `0.705` | `0.18375` | `4` | `200` |
| `main__primary__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `main__origin_apr__seed42__seasonal_diagnostics` | `fs_0` | `False` | `ok` | `0.705` | `0.18375` | `4` | `200` |
| `main__origin_apr__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `main__origin_jul__seed42__seasonal_diagnostics` | `fs_0` | `False` | `ok` | `0.59375` | `0.24` | `4` | `200` |
| `main__origin_jul__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__primary__seed42__seasonal_diagnostics` | `fs_0` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__primary__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__origin_apr__seed42__seasonal_diagnostics` | `fs_0` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__origin_apr__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__origin_jul__seed42__seasonal_diagnostics` | `fs_0` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__origin_jul__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |

## ELBO summary (10 rows)

| tag | n_iterations | n_blocks | first_settled_block | final_elbo | monotonicity_fraction | tail_rel_change | finite | settled_flag | converged_flag | elbo_flag |
|---|---|---|---|---|---|---|---|---|---|---|
| `seasonal_reg_on__2023-01-01__seed42__seasonal_diagnostics` | `8000` | `4` | `4` | `78007.17624319615` | `0.49706213276659583` | `0.031202967844131735` | `True` | `True` | `True` | `ok` |
| `no_transfer__2023-01-01__seed43__seasonal_diagnostics` | `8000` | `4` | `4` | `72818.75713353463` | `0.5030628828603575` | `0.012766449454348955` | `True` | `True` | `True` | `ok` |
| `transfer_only__2023-01-01__seed44__seasonal_diagnostics` | `4000` | `2` | `2` | `79885852.465176` | `0.4973743435858965` | `0.02649952444482255` | `True` | `True` | `True` | `ok` |
| `target_only__2023-01-01__seed45__seasonal_diagnostics` | `6000` | `3` | `3` | `84339.6566799024` | `0.5007501250208368` | `0.02181186164913021` | `True` | `True` | `True` | `ok` |
| `main__primary__seed42__seasonal_diagnostics` | `8000` | `4` | `4` | `1345.4218496870903` | `0.4980622577822228` | `0.02996441709377811` | `True` | `True` | `True` | `ok` |
| `main__origin_apr__seed42__seasonal_diagnostics` | `8000` | `4` | `4` | `1345.4218496870903` | `0.4980622577822228` | `0.02996441709377811` | `True` | `True` | `True` | `ok` |
| `main__origin_jul__seed42__seasonal_diagnostics` | `4000` | `2` | `2` | `1593.815189289431` | `0.5023755938984746` | `0.03667414661577293` | `True` | `True` | `True` | `ok` |
| `no_transfer__primary__seed42__seasonal_diagnostics` | `8000` | `4` | `4` | `1079.6187355126165` | `0.5025628203525441` | `0.026956156270177153` | `True` | `True` | `True` | `ok` |
| `no_transfer__origin_apr__seed42__seasonal_diagnostics` | `8000` | `4` | `4` | `1079.6187355126165` | `0.5025628203525441` | `0.026956156270177153` | `True` | `True` | `True` | `ok` |
| `no_transfer__origin_jul__seed42__seasonal_diagnostics` | `6000` | `3` | `3` | `1145.8023513114515` | `0.5014169028171361` | `0.03512960816163631` | `True` | `True` | `True` | `ok` |

## NUTS diagnostics summary (34 rows: 24 ^GSPC sources + 2 distinct temperature sources + 8 synthetic target cells)

All sealed NUTS rows are **cap-inactive** (`cap_active=false`) with explicit reasons; 24/24 ^GSPC sources are under-mixed (0 usable under the strict gate), the 2 distinct temperature sources are well mixed on the thresholds, and 8/8 synthetic target cells are cap-inactive and not usable under the strict gate. No cap-active real-target NUTS fit exists; a full NUTS target refit (9,962-21,725 parameters per cell) is out of budget. `cap_active_nuts_gap` is recorded on every row.

## MAP-gradient summary (4 config rows, sealed T-024 map_multistart; no new MAP fits)

| config | cells | starts | selected jac_l2 q50 | converged jac_l2 q50 | all jac_l2 q50 | n_at_transform_boundary | n_nonfinite_jac_l2 | cap_active_config |
|---|---|---|---|---|---|---|---|---|
| `seasonal_reg_on` | `24` | `120` | `80.13464231762322` | `95.65506142352145` | `98.86623862742462` | `0` | `0` | `True` |
| `no_transfer` | `24` | `120` | `1256.9090089201077` | `3458.976905647088` | `2006.0288888831242` | `0` | `0` | `False` |
| `transfer_only` | `24` | `120` | `2183.5656216947946` | `2184.0145395331733` | `2184.0886997151815` | `0` | `0` | `False` |
| `target_only` | `24` | `120` | `2183.805592613625` | `2184.4558046927978` | `2184.4558046927978` | `0` | `0` | `False` |

## Gaps and limitations

- Existing NUTS diagnostics are cap-inactive (no cap-active real-target NUTS fit; no cap-attributable NUTS mixing claim).
- Mean-field diagonal ADVI is an approximation, not a NUTS posterior; `converged_flag` is a mechanical ELBO block-settling flag only. The reported final `tail_rel_change` is conditioned on the sequential stopping rule (two consecutive passing checkpoints over up to 29 block endpoints); stopping reduces but does not eliminate optional-stopping/selection bias and is not an unbiased convergence estimate.
- One fixed origin/split panel; cells and pooled draw x group pairs are dependent and descriptive only; no full-panel, seed-distribution or significance claim.
- The v1 bundle in `failure_evidence_v1/` remains `failure_requires_amendment` on `elbo_tail_not_settled`; this repair changes only the pre-registered ADVI iteration schedule/completion rule and keeps the v1 thresholds/window/formula unchanged. No smoothing or seasonal-potential model change was applied or compared.
- No smoothing comparison was run; `smoothing_not_required` means the unchanged pre-registered rule did not trigger under the repair protocol on this fixed panel, not that the piecewise potential is validated or that smoothing is never needed.
- No calibration/coverage/CRPS/PIT/sharpness/interval-validity/covariance/accuracy/significance/selection/causal/section-11/new-confirmation/paper claim is made; raw payloads/results trees are gitignored/machine-local.

## Files and reproduction

| file | sha256 |
|---|---|
| `DESIGN.md` | `bdb6a687ad09deec85ed1296723a2ad1b5a4332d64eeddc6a05aa64f46996ca4` |
| `DESIGN.sha256` | `6ab3662c7308de4e2bb7f3522b865e1deec93b6048a683f94fb726349f9b8c6f` |
| `boundary_summary.csv` | `16ebd660d85a227c6d92a204283360bb1237808b51dad37f11e0b5e570d0ea38` |
| `cells.csv` | `7e42655dbf69c3be78da1719e5835c0438056cbd4daddf86a3bd6d0d38c4b41c` |
| `elbo_summary.csv` | `37bc2f329949a3aeceec9c1f80acab372bbb8dcb75acd4bf452d4b9de365a08d` |
| `elbo_trace.csv` | `a43d64485a3643a114be3b3024626cea668304c6e1d6894fae1d2f1aa20333fd` |
| `failures.csv` | `3643377d3d1063a9c0d3be0838d20f7b5f0d6a2556bf530e1a1b6b84bb26ddf9` |
| `map_gradient_summary.csv` | `54255f1ba60cc99aab694021c2ffb9c9de2ce07852955a9dcc5c3374b38cb82a` |
| `nuts_diagnostics_summary.csv` | `35621526290ef2cc709c02a0fcd530dfb73cf72b466cae3bf9c13e4d738fe807` |
| `protocol_gaps.csv` | `aece8d69071fd448629848949ac87e8880193dbda4be7898127b728840a33621` |
| `smoothing_decision.json` | `d105b046f369a3e0da1b3d2d35aad96cf42a331ed32bd20cb46c4dd0b4ef8798` |
| `MANIFEST.json` | `14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238` |
| `failure_evidence_v1/` | preserved v1 bundle (pinned: v1 DESIGN `d47f6b8b…`, v1 MANIFEST `0db74ef6…`, 14 files, v1 `SHA256SUMS` 13/13) |

```bash
uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --preflight
uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --plan
uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --run --resume
uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --collect
uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --check
```

`--check` verifies the DESIGN sidecar, preserved v1 failure-evidence pins, frozen input hashes, counts/accounting, deterministic table recomputation when the results tree is present, decision rule/threshold/stopping wiring, and the MANIFEST/SHA256SUMS fixed point; it exits non-zero naming the row/cell on mismatch and never writes the results tree.
