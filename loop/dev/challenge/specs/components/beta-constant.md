---
spec_id: components/beta-constant
title: BetaConstant component contract
status: verified
revision: 3
last_updated: "2026-12-29T18:10:34+00:00"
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
manual: false
probes:
  - probes/components/beta-constant/probe_beta_constant.py
---

## 1. Purpose and scope

Specify BetaConstant bounds, Beta-space hierarchy, transfer moment mapping, support clipping and prediction squeeze behavior.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

b~Beta(alpha,beta); c=lower+(upper-lower)b. Validation finite lower<upper, alpha>0,beta>0. Complete b scalar; partial mu_beta/beta_sigma/beta_offset in Beta space with scale normalized by shrinkage; c clipped to support. Individual independent Beta.

## 3. Mathematical specification

Transfer parametric matches mean/variance to Beta alpha/beta method of moments and maps to [lower,upper]; prior_from_idata maps source c samples back to Beta space and clips support (0.001,0.999). Positive interval [0,1] avoids sign flip; interval spanning zero can flip sign. Prediction squeeze-safe.

## 4. Assumptions, identifiability, and justification

Beta shape controls mass near bounds; clipping at support boundaries can create saturation. Bounded support provides structure but no explicit anchor; evaluate anchor analogue in investigation spec, do not add silently.

## 5. Code-to-spec mapping

`BetaConstant.__init__`, complete/partial/individual definitions, `_get_params_from_idata`, prediction methods; ledger A10/A12.

## 6. Contracts and invariants

lower<upper finite; alpha/beta positive; support clipping finite; singleton squeeze-safe; transfer moments finite/positive; initvals valid.

## 7. Challenge hypotheses and probes

P-COMP-BC-001: probe checks constructor errors, Beta moment transfer mapping, support clipping and squeeze-safe prediction; manual Model 2 investigation compares positive/zero-spanning support. Expected structural pass.

Probe script: `probes/components/beta-constant/probe_beta_constant.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; DGP support/sign behavior empirical in manual cases.

## 9. Update and reversal instructions

Revert A10/A12 with ledger snippets/tests; any anchor addition requires new API spec/tests/ledger.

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
