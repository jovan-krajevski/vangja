---
spec_id: components/normal-constant
title: NormalConstant component contract
status: verified
revision: 4
last_updated: "2026-12-29T22:05:22+00:00"
current_code_refs:
  - "src/vangja/components/normal_constant.py:NormalConstant"
related_specs:
  - matrices/transfer-matrix
  - components/constants-operator-conventions
related_tests:
  - tests/test_components_audit_fixes.py
  - tests/test_transfer_learning.py
ledger_ids:
  - A9
  - A10
  - A12
manual: false
probes:
  - probes/components/normal-constant/probe_normal_constant.py
---

## 1. Purpose and scope

Specify NormalConstant prior, hierarchical branches, parametric prior_from_idata transfer, prediction squeeze handling and initval policy.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

c~Normal(mu,sd). Complete scalar; partial c=c_shared+c_sigma*offset with c_shared~Normal(mu,sd), c_sigma scale source/prior sd / shrinkage, offset~Normal(0,1); individual independent Normal(mu,sd). Overrides override_mu_for_tune/override_sd_for_tune replace posterior moments for parametric path.

## 3. Mathematical specification

Transfer parametric: location/sd from posterior mean/std (or override fields); prior_from_idata deterministic joint MVN for complete/partial or marginal branch; idata=None fallback to native prior. No bounds clipping. Prediction squeeze-safe for n_groups==1.

## 4. Assumptions, identifiability, and justification

Unbounded parameter can trade off with free Fourier amplitudes in raw products, causing weak identifiability/scale symmetry. A shared_anchor-like parameter is not implemented; evaluate in investigation spec before adding API.

## 5. Code-to-spec mapping

`NormalConstant.__init__`, `_definition`, complete/partial/individual, `_get_params_from_idata`, prediction methods, initval; ledger A9/A10/A12.

## 6. Contracts and invariants

Finite mu/sd validation; exact per-group shapes; override fields recorded; squeeze-safe predictions; fallback explicit; initvals arrays for non-complete.

## 7. Challenge hypotheses and probes

P-COMP-NC-001: probe checks constructor validation, shape/prediction squeeze and parametric override/source branch; manual constants investigation checks `**` vs `*` and anchor need. Expected structural pass.

Probe script: `probes/components/normal-constant/probe_normal_constant.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; scale/sign identifiability of RHS constant is empirical and documented as a caveat.

## 9. Update and reversal instructions

Revert A9/A10/A12 snippets/tests from ledger; add shared_anchor only via a new approved spec/revision with ledger path.

Every reversal must leave the package importable and the test suite runnable,
must update this spec's normative sections and challenge log in the same human
change, and must link the corresponding `BEHAVIOR_CHANGE_LEDGER.md` entry when
one exists. Never create a git commit or push from the loop.

## 10. Challenge log

### 2026-12-29T18:30:00+00:00 — bootstrap

- **actor/tool:** challenge-loop bootstrap from `02-challenge-loop-guide.md`
- **working-tree hash:** `bootstrap-unrecorded`
- **environment:** `bootstrap-unrecorded`
- **hypothesis/probe:** initial normative specification and probe registration
- **observed:** spec created; no empirical run yet
- **decision:** defer (awaiting `/loop/dev/challenge/run` or manual model steps)
- **files/tests changed:** spec and probe registration only
- **open risks / follow-up:** see Section 8 and the related manual commands
### 2026-12-29T17:47:24+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-NORMAL_CONSTANT
- **observed:** P-NORMAL_CONSTANT: components/normal-constant contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:54+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-NORMAL_CONSTANT
- **observed:** P-NORMAL_CONSTANT: components/normal-constant contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T22:05:22+00:00 — challenge-20261229T201918Z-78003

- **actor/tool:** challenge-loop/campaign
- **working-tree hash:** `4dd5f9762b591f8dca659320da18f6732b6fc67062201962efb1c29dcb5b95cd`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-006-normal-beta-constants: Challenge NormalConstant and BetaConstant transfer/anchors and operator behavior
- **observed:** [{"case_id": "M2-INDIVIDUAL", "metric": "all_year.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "all_year.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mape", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.mse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_1.rmse", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mae", "reason": "candidate metric missing"}, {"case_id": "M2-INDIVIDUAL", "metric": "summer_2.mape", "reason": "candidate metric missing"}]
- **decision:** reject candidate
- **files/tests changed:** modified `BEHAVIOR_CHANGE_LEDGER.md`, modified `loop/dev/challenge/specs/components/beta-constant.md`, modified `loop/dev/challenge/specs/components/constants-operator-conventions.md`, modified `loop/dev/challenge/specs/components/normal-constant.md`, modified `loop/dev/challenge/specs/models/constant-operator-shared-anchor-investigation.md`, modified `src/vangja/components/beta_constant.py`, modified `src/vangja/components/normal_constant.py`, modified `tests/test_components_audit_fixes.py`
- **open risks / follow-up:** see campaign report and experiment artifacts
