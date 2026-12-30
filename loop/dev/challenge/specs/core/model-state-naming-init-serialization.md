---
spec_id: core/model-state-naming-init-serialization
title: Component/API state, naming, initialization and serialization invariants
status: verified
revision: 3
last_updated: "2026-12-29T18:10:04+00:00"
current_code_refs:
  - "src/vangja/time_series.py:TimeSeriesModel.get_initval"
  - "src/vangja/time_series.py:TimeSeriesModel.fit"
  - "src/vangja/components/linear_trend.py:LinearTrend"
  - "src/vangja/components/flat_trend.py:FlatTrend"
related_specs:
  - core/pooling-hierarchy
  - matrices/shape-pooling-matrix
related_tests:
  - tests/test_time_series.py
  - tests/test_map_multistart.py
  - tests/test_components_audit_fixes.py
ledger_ids:
  - CORE-2
  - CORE-8
  - CORE-12
  - CORE-17
manual: false
probes:
  - probes/core/model-state-naming-init-serialization/probe_model_state_naming_init_serialization.py
---

## 1. Purpose and scope

Define constructor validation, PyMC naming, leaf/model state fields, initval routing, fit_info schema and restoration requirements.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

PyMC names must match {type}_{i} - {param}, no commas/brackets/dots, no encoded priors/config, unique under repeated components. State fields include data, y_scale_params, t_scale_params, group(s), n_groups, groups_, model, model_idxs, map_approx/starts, trace, transfer summaries, fit_info, random_seed, target_accept. Initval generation uses data-derived analytic values; name-keyed dicts accepted for explanation; shapes match pooled/singleton RVs; skip deterministic/transferred branches.

## 3. Mathematical specification

Constructor validation: finite numeric parameters; lower<upper for bounded constants; alpha/beta>0; integer changepoints/orders (integral floats coerced, fractional rejected); valid enums; initial_value within bounds; anchor validations. fit_info JSON-serialisable schema with version/method/config/seed/backend/diagnostics/timestamps. Restoration rebuilds changepoint grids from stored data/t_scale_params.

## 4. Assumptions, identifiability, and justification

State/invariants must be consistent across components and compositions; hidden transformed variables must not leak into MAP summaries/initvals; serialization should not depend on global RNG.

## 5. Code-to-spec mapping

Constructors in all components, `get_initval`, `_get_initval` routing, fit_info construction, component/model state attributes, tests.

## 6. Contracts and invariants

No forbidden names/characters; unique model_idx; initvals RDKit? no — numpy/pytensor shapes exact; fit_info schema keys; n_groups==1 array shape; state fields present after fit/predict.

## 7. Challenge hypotheses and probes

P-STATE-001: probe scans published PyMC names, checks constructor validation and initval routing shapes; related tests cover map multistart/state. Expected clean names and exact shapes.

Probe script: `probes/core/model-state-naming-init-serialization/probe_model_state_naming_init_serialization.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only.

## 9. Update and reversal instructions

Revert CORE-2/CORE-8/CORE-12 initval/name/state snippets and tests together; keep name linter clean; update spec revision/log.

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
### 2026-12-29T17:46:33+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-MODEL_STATE_NAMING_INIT_SERIALIZATION
- **observed:** P-MODEL_STATE_NAMING_INIT_SERIALIZATION: core/model-state-naming-init-serialization contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:04+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-MODEL_STATE_NAMING_INIT_SERIALIZATION
- **observed:** P-MODEL_STATE_NAMING_INIT_SERIALIZATION: core/model-state-naming-init-serialization contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
