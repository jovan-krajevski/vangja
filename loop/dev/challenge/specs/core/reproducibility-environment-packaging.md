---
spec_id: core/reproducibility-environment-packaging
title: Reproducibility, environment and packaging contract
status: verified
revision: 3
last_updated: "2026-12-29T18:10:27+00:00"
current_code_refs:
  - pyproject.toml
  - uv.lock
  - src/vangja/__init__.py
  - loop/dev/challenge/looplib/artifacts.py
related_specs:
  - matrices/reproducibility-matrix
  - core/docs-public-api-contract
related_tests:
  - tests/test_types.py
  - tests/test_integration.py
ledger_ids:
  - DEP-1
  - CORE-3
  - CORE-13
  - CORE-16
manual: false
probes:
  - probes/core/reproducibility-environment-packaging/probe_reproducibility_environment_packaging.py
---

## 1. Purpose and scope

Specify dependency pins, lockfile authority, extras, import checks, seed policy, environment fingerprint and no-network runtime.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Frozen toolchain: pymc[nutpie]~=6.5.1, pytensor~=3.4.1, numpy>=2.0,<2.6, numba>=0.68.1, pymc-extras~=0.20, JAX/NumPyro, pandas/ArviZ; uv.lock authoritative; sync --frozen; extras test/datasets/docs/dev/reproducibility. Environment fingerprint includes Python/platform/package versions/uv.lock+pyproject SHA. Seeds fixed base 42; no runtime downloads during model fits; offline fixtures.

## 3. Mathematical specification

Preflight checks: uv lock --check, import pytensor.link.numba.dispatch, imports vangja/pymc/arviz/numpy/pandas, syntax compile; record fingerprints in manifest. CPU JAX default; backend smoke tests pymc/nutpie/numpyro in integration; docs build smoke optional.

## 4. Assumptions, identifiability, and justification

Do not relax pins without checking pytensor.link.numba.dispatch/numpy/numba triangle. New deps must update pyproject+uv.lock together. Environment differences recorded, never hidden.

## 5. Code-to-spec mapping

pyproject.toml, uv.lock, looplib/artifacts.py preflight/environment fingerprint, tests deps/types/integration; docs conf.

## 6. Contracts and invariants

uv lock --check passes; imports work; manifest contains environment hash and fixture sha256; model/dataset commands read frozen fixtures; no network in model run; no commits/pushes by loop.

## 7. Challenge hypotheses and probes

P-REPRO-001 checks seed/fit_info determinism; P-ENV-001 checks lock/import/preflight and manifest environment fields. Expected preflight all_ok and stable fingerprint.

Probe script: `probes/core/reproducibility-environment-packaging/probe_reproducibility_environment_packaging.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/environment only; full notebook runs not part of routine fast checks.

## 9. Update and reversal instructions

Reverting DEP-1 requires restoring pyproject/uv.lock and time_series find_MAP implementation together (CORE-1). Do not revert just one side. Update spec/manifest tests and lock check.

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
### 2026-12-29T17:46:56+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-REPRODUCIBILITY_ENVIRONMENT_PACKAGING
- **observed:** P-REPRODUCIBILITY_ENVIRONMENT_PACKAGING: core/reproducibility-environment-packaging contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:10:27+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-REPRODUCIBILITY_ENVIRONMENT_PACKAGING
- **observed:** P-REPRODUCIBILITY_ENVIRONMENT_PACKAGING: core/reproducibility-environment-packaging contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
