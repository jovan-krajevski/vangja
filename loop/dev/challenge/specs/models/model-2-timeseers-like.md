---
spec_id: models/model-2-timeseers-like
title: Model 2 — TimeSeers-like hierarchical model
status: active
revision: 1
last_updated: 2026-12-29T18:30:00+00:00
current_code_refs:
  - loop/dev/challenge/looplib/models.py
related_specs:
  - core/pooling-hierarchy
  - components/uniform-constant
  - components/uniform-constant-shared-anchor
  - components/normal-constant
  - components/beta-constant
  - components/constants-operator-conventions
related_tests:
  - A7
  - A9
  - A10
  - A12
  - CORE-8
ledger_ids:
  - M2-INDIVIDUAL
  - M2-PARTIAL
  - M2-UNIFORM
  - M2-NORMAL
  - M2-BETA
  - M2-TREND
  - M2-RADTKE-HIER
manual: false
probes:
  - probes/models/model-2-timeseers-like/probe_model_2_timeseers_like.py
---
## 1. Purpose and scope

Define TimeSeers-like hierarchical family: LinearTrend/FlatTrend, FourierSeasonality, Uniform/Normal/Beta constants; synthetic D-TIMESEERS and Radtke hierarchy-only baseline; constant rationale and operator/anchor investigation.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

D-TIMESEERS uses legacy gapped fixture (counts all_year730 etc.), fit mapx scale_mode individual sigma_pool_type individual, predict horizon=0, in-sample observed-data metrics. M2-INDIVIDUAL/ PARTIAL references mean metrics; M2-UNIFORM tests ** canonical notebook convention plus raw * and anchored/unanchored partial variants; Normal/Beta test both operators, individual/partial, positive interval probe; M2-TREND compares FlatTrend vs LinearTrend; M2-RADTKE-HIER uses temp822+sales_train106 combined, fit mapx minmax individual sigma individual, evaluate sales_test and compare single-series baseline.

## 3. Mathematical specification

Constant rationale: Uniform bounded signed multiplier for opposite-sign groups/sign flipping with clipping/anchor caveats; Normal unbounded Gaussian multiplier risks weak identifiability/scale symmetry in raw products; Beta bounded [l,u] with shape alpha/beta suits asymmetric/bounded scale; zero-spanning supports sign flip. Operator convention: centered ** = c*(1+f) adds level term; raw * = c*f with saddle/gauge. Anchor ** moves gauge partly to intercept, * can break scale symmetry; evaluate empirically.

## 4. Assumptions, identifiability, and justification

Manual only; no configuration selection on test horizon, fast defaults; no commits/pushes; record every variant metrics and identifiability notes in spec challenge log. Do not silently drop failing variants.

## 5. Code-to-spec mapping

`looplib.models._run_model2`, `_run_radtke_hier`, case registry; related component probes and manual /model command.

## 6. Contracts and invariants

All listed cases executed serially by run_all baseline/guardrail and experiments; one split/origin seed42; metrics per series + summary; convergence/finite checks; failed variants recorded as failures/availability; isolated model command available for reruns; results development-only.

## 7. Challenge hypotheses and probes

P-MODEL2-001: probe verifies case registry entries and constant rationale/operator variant coverage; manual commands execute model fits and record per-series metrics. Expected manual metrics/gates and constant investigation.

Probe script: `probes/models/model-2-timeseers-like/probe_model_2_timeseers_like.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Manual benchmarks required; report both notebook-operator parity and alternative operators; anchor/anchor-analogue conclusions must be documented empirically/spec.

## 9. Update and reversal instructions

Constant/operator decision changes update component/model specs, notebooks/docs and ledger reversal; candidate reverts follow component entries A7/A9/A10/A12/CORE-8; never silently drop anchor/operator variants.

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
