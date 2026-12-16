# Seasonal-potential diagnostics (T-035 / PLAN P1-8)

- **Task:** T-035 (PLAN P1-8, seasonal-potential diagnostic verification).
- **Pre-registered design:** `fixed_case_studies/seasonal_diagnostics/DESIGN.md` (sha256 `d47f6b8ba7d09b33b3f8dbdf2c37832c955295719a55f6d73b92d6f30c4228dd`, `DESIGN.sha256` sidecar `70e05039603188b44ffb4f9f22da7b1ce9513302389dd25d7e3411cb5059a47f`).
- **Bundle MANIFEST sha256:** `0db74ef6b9208d438ce123d0ae01d6e4e46070228aad3158d6199b9c81134d45` (`MANIFEST.json`).
- **Stage:** `fixed_case_studies/stocks/14_seasonal_diagnostics.py` (stage label `seasonal_diagnostics`, tests `tests/test_seasonal_diagnostics.py`).
- **Base sha:** `12f70d08f011482e0b7ba78bb865402d412d1951`; branch `work/T-035-p18-seasonal-diagnostics`; fit-run commit(s) `50daaafa3e2fd139df232d9041c3bb26eff4805e`.

## What was run

Exactly 10/10 fixed mean-field ADVI diagnostic cells mirroring T-031's frozen panel: 4 stocks frozen CONFIRMATION_CONFIGS at origin `2023-01-01` (target seeds 42/43/44/45, cached ^GSPC NUTS source seed 120042) and 6 smart-home finalist cells (`main`/`no_transfer` x `primary`/`origin_apr`/`origin_jul`, seed 42, cached temperature traces seed 42). Frozen model/preprocessing/transfer/data were reused read-only; stage label `seasonal_diagnostics`; separate gitignored results tree; no source/temp refit; save_uncertainty=False; no predict/forecast/units/predictive-draw emission; no scoring/selection/ranking/re-scoring; method=advi, n=2000, samples=200, cores=1. ELBO was captured from the actual `pm.fit` call (`approx.hist`) via a tested local wrapper with no src edit.

## Pre-registered smoothing decision

- **Decision:** `failure_requires_amendment`; `smoothing_applied=false`; `model_change_applied=false`.
- **Triggers:** `elbo_tail_not_settled`; trigger_class `diagnostic_validity`.
- **Rule thresholds:** boundary primary tolerance `0.01` (`|m|<=tol` near boundary), concentration `0.5`, ELBO tail window `200` / relative tolerance `0.05`.
- **Evidence:** 10 ELBO cells, max tail_rel_change `0.23294204001980257`, nonfinite/length failures `[]`; 20 boundary rows, 1 cap-active row(s), max frac_active `0.061165254237288136`, max frac_near_boundary `0.014300847457627119`; MAP cap-active configs `['seasonal_reg_on']` with n_at_transform_boundary `0` and n_nonfinite_jac_l2 `0`; 34 sealed NUTS rows, 0 cap-active.
- **Rationale:** Pre-registered failure trigger(s) fired: elbo_tail_not_settled. Smoothing is NOT applied; the task STOPs BLOCKED with the trigger-specific smallest decision recorded below.
- **Explicit statement:** no src/config/model smoothing was applied; smoothing is a compared model change requiring a separate amendment/task.

## Cap-active vs structurally cap-inactive components

- Cap-active boundary rows: 1 (stocks `seasonal_reg_on` yearly `fs_0`, 472 groups, `lam=1/366`); cap-inactive structural rows: 19 with explicit reasons (`cap_inactive_reason`).
- Frozen-config note: `smart_home/config.py:82` sets `main.loss_factor=0.0`, so smart-home `main` is structurally cap-inactive (the brief's 1.0 refers to `regularised`, which is not in the fixed panel); no config edit.

## Boundary summary (20 rows)

| tag | component | cap_active | margin_status | frac_active | frac_near_boundary | n_groups | n_draws |
|---|---|---|---|---|---|---|---|
| `seasonal_reg_on__2023-01-01__seed42__seasonal_diagnostics` | `fs_0` | `True` | `ok` | `0.061165254237288136` | `0.014300847457627119` | `472` | `200` |
| `seasonal_reg_on__2023-01-01__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `no_transfer__2023-01-01__seed43__seasonal_diagnostics` | `fs_0` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `no_transfer__2023-01-01__seed43__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `transfer_only__2023-01-01__seed44__seasonal_diagnostics` | `fs_0` | `False` | `ok` | `0.7687182203389831` | `0.014385593220338984` | `472` | `200` |
| `transfer_only__2023-01-01__seed44__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `target_only__2023-01-01__seed45__seasonal_diagnostics` | `fs_0` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `target_only__2023-01-01__seed45__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `472` | `0` |
| `main__primary__seed42__seasonal_diagnostics` | `fs_0` | `False` | `ok` | `0.63625` | `0.24625` | `4` | `200` |
| `main__primary__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `main__origin_apr__seed42__seasonal_diagnostics` | `fs_0` | `False` | `ok` | `0.63625` | `0.24625` | `4` | `200` |
| `main__origin_apr__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `main__origin_jul__seed42__seasonal_diagnostics` | `fs_0` | `False` | `ok` | `0.5725` | `0.2575` | `4` | `200` |
| `main__origin_jul__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__primary__seed42__seasonal_diagnostics` | `fs_0` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__primary__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__origin_apr__seed42__seasonal_diagnostics` | `fs_0` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__origin_apr__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__origin_jul__seed42__seasonal_diagnostics` | `fs_0` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |
| `no_transfer__origin_jul__seed42__seasonal_diagnostics` | `fs_1` | `False` | `not_applicable_no_transfer` | `` | `` | `4` | `0` |

## ELBO summary (10 rows)

| tag | n_iterations | final_elbo | monotonicity_fraction | tail_rel_change | finite | converged_flag |
|---|---|---|---|---|---|---|
| `seasonal_reg_on__2023-01-01__seed42__seasonal_diagnostics` | `2000` | `1412084.0245357407` | `0.496248124062031` | `0.13782147382982143` | `True` | `False` |
| `no_transfer__2023-01-01__seed43__seasonal_diagnostics` | `2000` | `866183.1925588674` | `0.5047523761880941` | `0.23294204001980257` | `True` | `False` |
| `transfer_only__2023-01-01__seed44__seasonal_diagnostics` | `2000` | `103647748.33680283` | `0.48874437218609307` | `0.0251923610160184` | `True` | `True` |
| `target_only__2023-01-01__seed45__seasonal_diagnostics` | `2000` | `169671.48139464326` | `0.5032516258129065` | `0.056850823659549826` | `True` | `False` |
| `main__primary__seed42__seasonal_diagnostics` | `2000` | `4512.366251876221` | `0.5082541270635318` | `0.05140631464636787` | `True` | `False` |
| `main__origin_apr__seed42__seasonal_diagnostics` | `2000` | `4512.366251876221` | `0.5082541270635318` | `0.05140631464636787` | `True` | `False` |
| `main__origin_jul__seed42__seasonal_diagnostics` | `2000` | `2448.2997009336545` | `0.5007503751875938` | `0.03915486596222977` | `True` | `True` |
| `no_transfer__primary__seed42__seasonal_diagnostics` | `2000` | `4650.6546988333375` | `0.5002501250625313` | `0.07324903571181117` | `True` | `False` |
| `no_transfer__origin_apr__seed42__seasonal_diagnostics` | `2000` | `4650.6546988333375` | `0.5002501250625313` | `0.07324903571181117` | `True` | `False` |
| `no_transfer__origin_jul__seed42__seasonal_diagnostics` | `2000` | `2242.1950326077663` | `0.503751875937969` | `0.053308795851522345` | `True` | `False` |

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
- Mean-field diagonal ADVI is an approximation, not a NUTS posterior; `converged_flag` is a mechanical ELBO-tail flag only.
- One fixed origin/split panel; cells and pooled draw x group pairs are dependent and descriptive only; no full-panel, seed-distribution or significance claim.
- No smoothing comparison was run; the pre-registered rule triggered (`failure_requires_amendment`), so no smoothing conclusion is drawn, no smoothing was applied, and this does not validate the piecewise potential.
- No calibration/coverage/CRPS/PIT/sharpness/interval-validity/covariance/accuracy/significance/selection/causal/section-11/new-confirmation/paper claim is made; raw payloads/results trees are gitignored/machine-local.

## Files and reproduction

| file | sha256 |
|---|---|
| `DESIGN.md` | `d47f6b8ba7d09b33b3f8dbdf2c37832c955295719a55f6d73b92d6f30c4228dd` |
| `DESIGN.sha256` | `70e05039603188b44ffb4f9f22da7b1ce9513302389dd25d7e3411cb5059a47f` |
| `boundary_summary.csv` | `217d72e07de7e9f08894b63ef95724e4806f36a4ac2add2bf5dc2ffe4d6229b2` |
| `cells.csv` | `6b94f4ecc4b34cb0eb1ba3efdafe8839f5d5c75b67141a3ca8a4868fbc43c168` |
| `elbo_summary.csv` | `d2f10cbb6452d670973a582898f4c8fb79537cee27a0a1bcd6f06fd1557d8836` |
| `elbo_trace.csv` | `6f8eba73208536adfa29645c55fa8a263481ea33dc219a43272212b7f5423f6e` |
| `failures.csv` | `3643377d3d1063a9c0d3be0838d20f7b5f0d6a2556bf530e1a1b6b84bb26ddf9` |
| `map_gradient_summary.csv` | `54255f1ba60cc99aab694021c2ffb9c9de2ce07852955a9dcc5c3374b38cb82a` |
| `nuts_diagnostics_summary.csv` | `35621526290ef2cc709c02a0fcd530dfb73cf72b466cae3bf9c13e4d738fe807` |
| `protocol_gaps.csv` | `822c6ad46d3899a695f0f90e367b81502379329e6d1d7e4ba867cc14f375cbf6` |
| `smoothing_decision.json` | `002c242594f8216ccd6cdbd499ec3a5850bfea413de87b0dbec036ce8099eb87` |
| `MANIFEST.json` | `0db74ef6b9208d438ce123d0ae01d6e4e46070228aad3158d6199b9c81134d45` |

```bash
uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --preflight
uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --plan
uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --run --resume
uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --collect
uv run python fixed_case_studies/stocks/14_seasonal_diagnostics.py --check
```

`--check` verifies the DESIGN sidecar, frozen input hashes, counts/accounting, deterministic table recomputation when the results tree is present, decision rule/threshold wiring, and the MANIFEST/SHA256SUMS fixed point; it exits non-zero naming the row/cell on mismatch and never writes the results tree.
