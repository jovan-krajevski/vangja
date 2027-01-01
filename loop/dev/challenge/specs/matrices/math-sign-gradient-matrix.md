---
spec_id: matrices/math-sign-gradient-matrix
title: Math sign and gradient matrix
status: verified
revision: 6
last_updated: "2026-12-30T21:21:04+00:00"
current_code_refs:
  - "src/vangja/components/linear_trend.py:LinearTrend._definition"
  - "src/vangja/components/fourier_seasonality.py:FourierSeasonality._definition"
related_specs:
  - core/transfer-regularization-potentials
  - core/transfer-learning-provenance
related_tests:
  - tests/test_regularization.py
  - tests/test_components_audit_fixes.py
ledger_ids:
  - A4
  - A19
  - A21
  - CORE-9
  - DOC-1
manual: false
probes:
  - probes/matrices/math-sign-gradient-matrix/probe_math_sign_gradient_matrix.py
---

## 1. Purpose and scope

Challenge every regularization potential (trend slope quadratic, Fourier one-sided energy cap), clipping/support boundaries and transfer slopes on left/right delta_side using finite differences against symbolic gradients.

Out of scope: implementing the `loop/dev/dataset/...` and `loop/test/dataset/...`
families (reserved for a future guide). This spec is normative for the
challenge phase and is exercised under the fast, manual/autonomous rules in
`loop/02-challenge-loop-guide.md`.

## 2. Notation, units, coordinate spaces, and shapes

Potential values are added to log-posterior: trend potential = -loss * Σ_g (end_slope_g - transferred_slope_mean)^2 in all pooling modes; Fourier seasonal potential = loss * Σ_g λ_g * min(0, ||f_old||_g^2 - ||f_new,g||^2) in complete/partial pooling, and loss * Σ_g λ_g * Σ_k E_k * min(0, β_old,k^2 - β_new,g,k^2) / (2 σ_old,k^2) in individual pooling (E_k = Σ_t φ_k(t)^2 grid column energy, σ_old,k the source posterior standard deviation, with the unstandardized form used when every source coefficient has numerically zero sd), λ_g=1/n_t if period > 2 n_obs,g else 0. Loss factor scales magnitude; gate suppresses zero/positive loss.

## 3. Mathematical specification

Finite-difference derivative of each compiled potential expression must equal pytensor symbolic gradient within tolerance (rtol ~1e-4 for smooth points). At equality the trend potential is 0 and gradient 0; Fourier potential is <=0 and derivative is zero when new energy <= old energy, penalizes growth above old energy with correct sign; the individual variance-standardized excess keeps the same sign and a finite-difference gradient matching the symbolic one. Shift_for_tune should preserve energy of full-period grid.

## 4. Assumptions, identifiability, and justification

These are potentials subtracting from log-posterior, not normalized priors. Sign errors are silent and severe; boundary/clipping gradients may be subgradients. Use compiled deterministic test expressions rather than prose assumptions.

## 5. Code-to-spec mapping

`LinearTrend._definition` potential creation, `FourierSeasonality._definition` potential creation, `tests/test_regularization.py` helper `_compile_potential`; doc formula in `architecture.md` and component docstrings.

## 6. Contracts and invariants

Trend zero at match, negative quadratic away; Fourier cap one-sided and non-positive (aggregate curve energy in complete/partial, per-coefficient energy standardized by 2 σ_old,k^2 in individual, with degenerate all-zero-sd fallback); λ gate uses strict period > 2*n_obs; delta_side changes transferred slope transform; finite-difference gradients match.

## 7. Challenge hypotheses and probes

P-MATH-001: probe compiles trend and Fourier potentials with synthetic source idata, evaluates signs, symmetry, group sums and finite-difference gradients; checks period gate. Expected: values follow equations within tolerance.

Probe script: `probes/matrices/math-sign-gradient-matrix/probe_math_sign_gradient_matrix.py`. Regression tests cited in front matter are run by
`/loop/dev/challenge/check` and by the `run_all` baseline/final checks. No
probe edits source code or spec files.

## 8. Empirical status

Structural/contractual only; A4 shift_for_tune empirical value remains unverified until development dataset. E-0007-h-007 (campaign challenge-20261230T180824Z-206775) added a finite-difference gradient test for the variance-standardized individual seasonal cap; probe remains green.

## 9. Update and reversal instructions

If sign/gradient fails, do not rationalize by changing prose: fix implementation or revert to ledger old/new snippets; update tests and spec. Reversal for Fourier docs-only DOC-1 is no code revert; for A4 shift see component spec; for A21 individual variance standardization restore the unstandardized per-coefficient excess and remove its tests.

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
### 2026-12-29T17:45:59+00:00 — challenge-20261229T174439Z-55182

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `d2be73421e37f010a258e462170a29a99cde16be0fafbe12e43dae8dcc65693c`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-MATH_SIGN_GRADIENT_MATRIX
- **observed:** P-MATH_SIGN_GRADIENT_MATRIX: matrices/math-sign-gradient-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-29T18:09:31+00:00 — challenge-20261229T180808Z-62934

- **actor/tool:** challenge-loop/run_all
- **working-tree hash:** `28c47d40fe30abc782d66c09c25d18455ede2ae3adbd4573a2211c5628113f56`
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** P-MATH_SIGN_GRADIENT_MATRIX
- **observed:** P-MATH_SIGN_GRADIENT_MATRIX: matrices/math-sign-gradient-matrix contract probe passed
- **decision:** accept current
- **files/tests changed:** none (spec/challenge-log verification only)
- **open risks / follow-up:** none
### 2026-12-30T04:04:26+00:00 — E-0009-h-007-transfer-regularization

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-007-transfer-regularization: individual-pooling per-coefficient seasonal cap; P-MATH_SIGN_GRADIENT_MATRIX plus tests/test_regularization.py
- **observed:** per-coefficient cap is one-sided and non-positive; proportional updates match the aggregate curve-energy form on orthogonal full-period grids; probe and regularization tests pass.
- **decision:** candidate pending campaign evaluation
- **files/tests changed:** `src/vangja/components/fourier_seasonality.py`, `tests/test_regularization.py`, this spec, `core/transfer-regularization-potentials.md`, `loop/BEHAVIOR_CHANGE_LEDGER.md` (A19)
- **open risks / follow-up:** individual cap is not phase-invariant under arbitrary sin/cos rotation; full guardrail matrix left to campaign engine
### 2026-12-30T21:21:04+00:00 — E-0007-h-007-transfer-regularization

- **actor/tool:** challenge-loop/worker
- **working-tree hash:** candidate workspace (see campaign experiment backup)
- **environment:** `9c85f27ccddc63393173fd1184e83775c7f6cc1ace34fb1250c6f75a1a844236`
- **hypothesis/probe:** H-007-transfer-regularization: source-posterior-variance standardized individual-pooling per-coefficient seasonal cap; P-MATH_SIGN_GRADIENT_MATRIX plus tests/test_regularization.py
- **observed:** variance-standardized individual cap is one-sided and non-positive; symbolic gradient matches finite differences; half-period gate and degenerate all-zero-sd fallback hold; probe and regularization tests pass.
- **decision:** candidate pending campaign evaluation
- **files/tests changed:** `src/vangja/components/fourier_seasonality.py`, `tests/test_regularization.py`, this spec, `core/transfer-regularization-potentials.md`, `loop/BEHAVIOR_CHANGE_LEDGER.md` (A21)
- **open risks / follow-up:** standardized individual cap is not phase-invariant; full guardrail matrix left to campaign engine
