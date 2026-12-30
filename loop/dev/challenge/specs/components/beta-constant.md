---
spec_id: components/beta-constant
title: BetaConstant component contract
status: verified
revision: 6
last_updated: "2026-12-30T14:00:47+00:00"
current_code_refs:
  - "src/vangja/components/beta_constant.py:BetaConstant"
related_specs:
  - matrices/transfer-matrix
  - components/constants-operator-conventions
related_tests:
  - tests/test_components_audit_fixes.py
  - tests/test_transfer_learning.py
ledger_ids:
  - A10
  - A12
  - A17
manual: false
probes:
  - probes/components/beta-constant/probe_beta_constant.py
---

## 1. Purpose and scope

Specify BetaConstant bounds, Beta-space hierarchy, transfer moment mapping, support clipping and prediction squeeze behavior.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

b~Beta(alpha,beta); c=lower+(upper-lower)b. Validation finite lower<upper, alpha>0,beta>0. Complete b scalar; partial mu_beta/beta_sigma/beta_offset in Beta space with scale normalized by shrinkage; c clipped to support. Individual independent Beta. A17 raw-product start: when a native (untransferred) BetaConstant is an operand of raw `*`, `_get_raw_product_initval` seeds the free Beta RV at `beta_seed = clip((c_seed-lower)/(upper-lower), 1e-3, 1-1e-3)` with `c_seed = 0.1*max(upper, -lower)` for `lower < 0 < upper` else `0.5*(lower+upper)` (so `[-1,1]` starts at `beta=0.55`), scalar for complete/partial `beta`/`mu_beta`, length-`n_groups` for individual `beta`. `_get_initval` itself returns `{}`, so centered `**` and additive compositions keep PyMC defaults; transferred branches emit no override.

## 3. Mathematical specification

Transfer parametric matches mean/variance to Beta alpha/beta method of moments and maps to [lower,upper]; prior_from_idata maps source c samples back to Beta space and clips support (0.001,0.999). Positive interval [0,1] avoids sign flip; interval spanning zero can flip sign. Prediction squeeze-safe. A17 initialization: `SimpleMultiplicativeTimeSeries._get_initval` merges the raw-product hook only for raw `*`; centered `**` with symmetric support is not seeded because seeding Beta under `**` shifted M4-SMARTHOME constants into a worse basin and `c*(1+f)` has nonzero `d/dc` at `c=0`.

## 4. Assumptions, identifiability, and justification

Beta shape controls mass near bounds; clipping at support boundaries can create saturation. Bounded support provides structure but no explicit anchor; evaluate anchor analogue in investigation spec, do not add silently. The A17 raw-product start breaks the exact `(c=0, f=0)` MAP saddle without adding a `shared_anchor` API.

## 5. Code-to-spec mapping

`BetaConstant.__init__`, complete/partial/individual definitions, `_get_params_from_idata`, prediction methods, `_get_initval`, `_get_raw_product_initval`, `TimeSeriesModel._get_raw_product_initval`, `SimpleMultiplicativeTimeSeries._get_initval`; ledger A10/A12/A17.

## 6. Contracts and invariants

lower<upper finite; alpha/beta positive; support clipping finite; singleton squeeze-safe; transfer moments finite/positive; initvals valid; A17 raw-product Beta start rule as in section 2, emitted only inside raw `*` for native free Beta variables, transferred/default centered branches empty.

## 7. Challenge hypotheses and probes

P-COMP-BC-001: probe checks constructor errors, Beta moment transfer mapping, support clipping and squeeze-safe prediction; manual Model 2 investigation compares positive/zero-spanning support. Expected structural pass.

Probe script: `probes/components/beta-constant/probe_beta_constant.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

A17 candidate applied: D-TIMESEERS M2-BETA fast `mapx` seed 42 improved 22 metrics >1% with 0 regressions or missing (all in `raw_product_star`): all_year MAE 90.1173→80.5297 (-10.64%), MSE 12654.45→10224.56 (-19.20%), `summer_1` MSE 56791.02→21106.80 (-62.83%); centered and `positive_interval_probe` unchanged. M4-SMARTHOME `constants_variants.beta` (centered `**`) unchanged (0.0% deltas); seeding centered Beta was tested and produced a severe M4 regression (Fridge MAE 0.0360→0.0997, +177%), hence raw-only scoping. Details in `experiments/E-0004-h-002-constant-operator-vs-anchor/worker_artifacts/signed_constant_m2_comparison.json` and `signed_constant_smarthome_comparison.json`, ledger A17. DGP support/sign behavior remains documented; no Beta `shared_anchor` API added. E-0008 re-checked BetaConstant moments, support clipping, Beta-space partial hierarchy and anchor-analogue need: bounded support already limits multiplier scale, and alternative Beta partial group-scale initialization/offset centering did not improve M2-BETA `positive_interval_probe` by >1% (swept `beta_sigma` starts 0.0002–0.5 gave 79.74–79.91 all_year MAE vs 79.69 baseline), so BetaConstant code is unchanged. M3-SMARTHOME `constants_variants.beta` (individual `**`) is unchanged. No Beta `shared_anchor` API added; see `experiments/E-0008-h-006-normal-beta-constants/worker_artifacts/beta_hierarchy_diagnostics.json` and `diag_smarthome_constants.json`.

## 9. Update and reversal instructions

Revert A10/A12 with ledger snippets/tests; any anchor addition requires new API spec/tests/ledger. Revert A17 by removing `_native_initval_vars` tracking and `_get_raw_product_initval` from `src/vangja/components/beta_constant.py`, deleting the time_series `_get_raw_product_initval`/`SimpleMultiplicativeTimeSeries._get_initval` hook, deleting `TestSignedConstantInteriorInitval` from `tests/test_components_audit_fixes.py`, and restoring sections 2/3/4/5/6/8 plus ledger A17.

Every reversal must leave the package importable and the test suite runnable,
must update this spec's normative sections and challenge log in the same human
change, and must link the corresponding `loop/BEHAVIOR_CHANGE_LEDGER.md` entry when
one exists. Never create a git commit or push from the loop.

## 10. Challenge log

### 2026-12-29T18:30:00+00:00 — bootstrap

- **actor/tool:** challenge-loop bootstrap from `loop/02-challenge-loop-guide.md`
- **working-tree hash:** `bootstrap-unrecorded`
- **environment:** `bootstrap-unrecorded`
- **hypothesis/probe:** initial normative specification and probe registration
- **observed:** spec created; no empirical run yet
- **decision:** defer (awaiting `/loop/dev/challenge/run` or manual model steps)
- **files/tests changed:** spec and probe registration only
- **open risks / follow-up:** see Section 8 and the related manual commands
### 2026-12-29T17:47:04+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-BETA_CONSTANT
- **observed:** P-BETA_CONSTANT: components/beta-constant contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:34+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-BETA_CONSTANT
- **observed:** P-BETA_CONSTANT: components/beta-constant contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none

### 2026-12-30T02:24:00+00:00 — E-0004-h-002-constant-operator-vs-anchor

- **actor/tool:** worker candidate for H-002-constant-operator-vs-anchor
- **working-tree hash:** `uncommitted candidate (A17)`
- **environment:** PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5
- **hypothesis/probe:** beta-constant operator behavior; native raw-`*` interior start
- **observed:** M2-BETA `raw_product_star` fixed (MAE 90.1173→80.5297); 22 metrics improved >1%, 0 regressions; centered `**`, positive probe and M4-SMARTHOME beta constants unchanged
- **decision:** candidate pending targeted/guardrail evaluation
- **files/tests changed:** `src/vangja/components/beta_constant.py`, `src/vangja/time_series.py`, `tests/test_components_audit_fixes.py`, this spec, `components/constants-operator-conventions.md`, `components/normal-constant.md`, `models/constant-operator-shared-anchor-investigation.md`, `core/composition-operators.md`, `loop/BEHAVIOR_CHANGE_LEDGER.md` (A17)
- **open risks / follow-up:** no Beta shared_anchor API added; centered `**` beta starts stay at default because seeding them destabilized M4-SMARTHOME.

### 2026-12-30T03:43:08+00:00 — E-0008-h-006-normal-beta-constants

- **actor/tool:** worker diagnostics for H-006-normal-beta-constants
- **working-tree hash:** `uncommitted candidate (A18, NormalConstant only)`
- **environment:** PyMC 6.5.1, ArviZ 1.4.0, NumPy 2.5.5
- **hypothesis/probe:** BetaConstant moments, support clipping, Beta-space hierarchy and anchor need
- **observed:** no BetaConstant code change; M2-BETA `positive_interval_probe` and M3/M4-SMARTHOME individual Beta paths unchanged; no >1% target gain from Beta scale-init/centering alternatives
- **decision:** defer (Beta unchanged; NormalConstant A18 candidate pending campaign evaluation)
- **files/tests changed:** this spec sections 8/10 only
- **open risks / follow-up:** Beta transfer moments/support clipping remain as A10/A12/A17; no `shared_anchor` API added.
### 2026-12-30T09:10:18+00:00 — challenge-20261230T004647Z-97667

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `d59c3e007fb61df6e68c344bb8ec25004bf732c078a91f3619dc78e9c04b126b`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-FOLLOW-024: Add a partial BetaConstant variant analogous to M2-NORMAL partial_constant_star_star
- **observed:** {"improvements": 0, "regressions": 0}
- **decision:** reject candidate
- **files/tests changed:** modified `loop/BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/beta-constant.md`, modified `loop/dev/challenge/specs/models/model-2-timeseers-like.md`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
