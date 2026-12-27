# Anchored hierarchical `UniformConstant` with raw multiplicative composition: methods and smart-home development evidence

**Status: development-only retrospective guide (`dev/smart_home`, phase 11 sweep
+ phase 12 full-loop confirmation).**
All smart-home numbers below are retrospective/illustrative development
evidence from the development showcase and are never confirmation evidence.
Phase 11 work was restricted to standalone scripts/results under
`next_loop/work/dev/smart_home/experiments/phase11_anchored_uniform/` and this
documentation file, with the then-current design SHA-256
`8bb27f838bc1b07969409b647978ae54cd72d878a62d49dccb619fa264dd86ff`; phase 12
updated the selected design (`next_loop/design/smart_home_DESIGN.md`, SHA-256
`7d75bf9f332d4b09fd02da9f35ddd587bc35b866cc55fc5ae18664ddbc8111f9`) and reran
the complete loop (`train_eval`, `bayesian_workflow`, `run`, `methodology`,
`paper`) plus shared paper metadata/tests (see §8). Nothing was committed or
pushed. Every command used `TMPDIR=/home/jovan/tmp/vangja-run-tmp`. No test
declaration is made.

**Artifact root:** `next_loop/work/dev/smart_home/experiments/phase11_anchored_uniform/`

- `anchored_sweep.py`, `phase11_common.py` — sweep runner and helpers
- `anchored_results.json` — full payload (provenance, baseline reference,
  configs, all 192 fits, diagnostics, ordering checks, best candidate,
  multistart, pitfalls)
- `anchored_summary.csv` — one exact summary row per fit (192 rows)
- `anchored_metrics.csv` — per-fit × per-unit exact metric rows (768 rows)
- `anchored_baseline_comparison.csv` — every fit vs every final-summary baseline
- `anchored_ordering_checks.csv`, `anchored_multistart_checks.csv`
- `anchored_artifacts_manifest.json`, `anchored_sweep.log`, `README.md`

---

## 1. Anchored parameterization semantics

### 1.1 Composition and the problems it addresses

Vangja overloads arithmetic composition in `src/vangja/time_series.py`:

- `a + b` is additive (`AdditiveTimeSeries`);
- `a * b` is the **raw product** `a · b` (`SimpleMultiplicativeTimeSeries`);
- `a ** b` is the Prophet-style **identity product** `a · (1 + b)`
  (`MultiplicativeTimeSeries`).

The phase-11 starting smart-home target template (the selected anchored
configuration is given in §3.1 and the phase-12 selected design in §8) is

```python
FlatTrend(intercept_mean=0.5, intercept_sd=0.1, pool_type="individual")
+ UniformConstant(lower=-1, upper=1, pool_type="partial", shrinkage_strength=1)
  * FourierSeasonality(period=365.25, series_order=5, beta_mean=0.0, beta_sd=0.25,
                       pool_type="partial", tune_method="prior_from_idata",
                       loss_factor_for_tune=0.0, shrinkage_strength=1, shift_for_tune=False)
+ FourierSeasonality(period=7, series_order=2, beta_mean=0.0, beta_sd=0.25,
                    pool_type="partial", tune_method=None, loss_factor_for_tune=0.0,
                    shrinkage_strength=1)
```

Under raw `*` this evaluates per group `g` as

```text
y_g(t) = intercept_g + c_g · f_g(t) + w_g(t),
```

where `f_g(t)` is the annual Fourier curve and `w_g(t)` the additive weekly
Fourier curve. Phase 9 (`docs/MULTIPLICATIVE_MODEL_COLLAPSE.md`) showed four
failure modes of the unanchored raw product:

1. **Zero-gradient saddle.** At `c=0, β=0` both `∂L/∂c ∝ Σ r_t (x_t·β)` and
   `∂L/∂β ∝ Σ r_t c x_t` vanish, so MAP terminates immediately with an
   all-zero multiplicative block (historical default-init no-transfer:
   `c_shared=0`, `beta=0`, amplitude `0`, T1 median Relative MAE
   `1.5351764851`, T2 `0.9418372245`).
2. **Scale/sign gauge.** `c·(x·β) = (λc)·(x·β/λ)` for any `λ ≠ 0`, and
   `(-c)·(-β)`. Without an anchor, priors and bounds choose a point on this
   ridge; nonzero starts moved off zero but pushed `|c|` to bounds and gave
   worse forecasts (phase 8/9).
3. **Intercept `+c` contamination with `**`.** `FlatTrend + c ** Fourier`
   becomes `(intercept + c) + c·f(t)`, creating level redundancy and restoring
   an exact gauge between `c`, `β` and the flat intercept. Phase 9 showed this
   is not a remedy for this template.
4. **Initialization dependence.** Historical free-Uniform defaults started at
   `0`; nonzero starts help escape the saddle but do not remove the gauge.

### 1.2 What `shared_anchor` does (current package implementation)

`UniformConstant` (`src/vangja/components/uniform_constant.py`) now provides
an opt-in `shared_anchor` for `pool_type="partial"` only:

- validation requires `lower < upper` finite, `shared_anchor` finite nonzero
  and within `[lower, upper]`, and rejects combining `shared_anchor` with
  `tune_method` (a fixed shared reference is not transferred);
- the shared parameter becomes deterministic:
  ```text
  c_shared = Deterministic(shared_anchor)
  c_sigma  ~ HalfNormal(sigma=(upper-lower)/4 / shrinkage_strength)
  c_offset ~ Normal(0, 1, shape=n_groups)          # raw offsets
  c_centered_offset = c_offset - mean(c_offset)    # gauge fix
  c_raw    = c_shared + c_centered_offset * c_sigma
  c        = Deterministic(clip(c_raw, lower, upper))
  return c[group]
  ```
- for anchored partial pooling `_get_initval` returns `{}` because
  `c_shared` is deterministic and raw `c_offset` starts at zero, so every
  group starts at `c = shared_anchor` (nonzero);
- for free Uniform parameters (unanchored partial/complete/individual),
  `_get_initval` returns a deterministic nonzero interior start: half the
  farther-from-zero bound when the interval contains zero (e.g. `[-1,1] ->
  0.5`, `[-2,1] -> -1.0`) or the interval midpoint otherwise (e.g.
  `[0.5,1.5] -> 1.0`), with an optional `initial_value` override validated
  against the bounds.

### 1.3 How anchoring resolves the issues — and what remains

- **Saddle broken.** `c_shared` is deterministic and nonzero, and group
  multipliers start at that anchor, so `∂L/∂β` is non-zero at the start even
  when `β` starts near zero. In the transfer arm the transferred annual shape
  is also non-zero (`β` L2 at the selected setting `0.4210` T1, `0.4200` T2),
  supplying a non-zero gradient with respect to `c`.
- **Gauge fixed at the shared level.** Fixing `c_shared` removes the common
  scale/sign freedom of the multiplier; group deviations remain signed and
  are centered across groups before scaling/clipping, so `mean(c_raw)` equals
  the anchor while individual groups can cross zero and learn opposite
  seasonal orientations. On the selected candidate the two furnaces take
  negative `c` while Fridge, Wine cellar and the context `source` group are
  positive: T1 transfer `c` in group order (Fridge, Furnace 1, Furnace 2, Wine
  cellar, source) = `[0.07129757, -0.37207509, -0.57069992, 0.77252316,
  0.99895427]`; T2 transfer = `[0.49713204, -0.59587648, -0.49788854,
  0.48791230, 1.00872068]`. This sign flexibility matches the physical contrast
  between heating appliances and temperature.
- **No intercept contamination.** Because raw `*` is used, the fitted level is
  the `FlatTrend` intercept only; structural traversal of every fitted model
  found `SimpleMultiplicativeTimeSeries` and no `MultiplicativeTimeSeries`
  (`has_identity_product=false`, `intercept_plus_c_contamination=false` for
  all 192 fits).
- **Shrinkage has a clear role.** Annual Fourier shrinkage controls
  `beta_sigma ~ HalfNormal(sigma=beta_sd / shrinkage_strength)` around
  `beta_shared`; UniformConstant shrinkage controls `c_sigma` around `c_shared`;
  weekly shrinkage controls group weekly deviations. With strong annual
  shrinkage the groups share a common annual shape and the signed group `c_g`
  carries group scale/orientation, which is what makes anchored hierarchical
  no-transfer competitive.
- **What anchoring does not resolve.** The likelihood for a single group
  identifies only the product `c_g · f_g(t)`; `c_g` and `β_g` remain only
  weakly separated by their priors/shrinkage. The anchor is a prior/hierarchical
  reference, not a data-identified physical multiplier. In the transfer arm
  the scale of `β_shared` is pinned by the context posterior, so the anchor
  must be compatible with the target/context seasonal scale ratio; a poorly
  chosen anchor cannot be absorbed by `β_shared` and degrades forecasts (see
  §3.1–3.2). Clipping at bounds is active in many sweep fits and changes the
  effective group mean away from the anchor after clipping (the centering
  identity holds only before clipping). These are flagged explicitly below.

### 1.4 Pitfall verification summary (all 188 single-start sweep fits)

| diagnostic | result |
|---|---|
| MAP failure / nonzero status | `0` failures; all `188` single-start fits `success=1.0`, `status=0.0`, message `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` |
| zero-gradient collapse (`c≈0` and `beta≈0`) | `0` fits |
| annual `beta` collapsed / seasonal amplitude collapsed | `0` fits (`all_fits_have_nonzero_annual_beta=true`) |
| anchored `c_shared` exactly equals anchor | `0` mismatches among anchored fits (all `|c_shared - anchor| <= 1e-10`) |
| anchored `c_shared` deterministic (not a free RV) | all anchored fits |
| centered raw offsets sum to zero before clipping | max `|sum|=8.88e-16` across anchored single-start fits (floating precision) |
| clipped reconstruction matches reported `c` | max abs diff `4.44e-16` |
| sign flips (mixed positive/negative group `c`) | `113` anchored fits and `132` total single-start fits |
| identity `**` / intercept `+c` contamination | `0` fits |
| clipping at bounds flagged | `93` of `188` single-start fits (including both `hier_no_transfer` fits of the best candidate; best transfer fits have none) |

---

## 2. Smart-home development setup and baseline reference

- Targets: four daily-average appliance series (`Fridge [kW]`,
  `Furnace 1 [kW]`, `Furnace 2 [kW]`, `Wine cellar [kW]`); shared Boston daily
  mean temperature context (truncated at `origin-1`).
- Origins/horizons: `2016-04-01` + `T1` 260 days; `2016-07-01` + `T2` 169
  days; `91`-day target history.
- Scaling/evaluation: target `maxabs`/individual on each training window only;
  no target transform; shared context-window `t_scale_params`; forecasts
  inverse-scaled to kW; exact final-loop Relative MAE vs persistence per
  unit×origin (median/mean across four appliances; exclusion rule persistence
  MAE `<1e-3`). No units excluded.
- Context trace/t_scale read from persisted final-loop artifacts:
  `run/checkpoints/<origin>/_shared/context.json` and
  `run/cells/<origin>/Fridge [kW]/context_trace_posterior.npz`; trace SHA-256
  matched the checkpoint record for both origins.
- MAP (`mapx`, L-BFGS-B, maxiter 10000, seed 42), raw `*` only, no `**`.
- Reference baselines and design hashes loaded from
  `run/summary.json` (SHA-256 recorded in `anchored_results.json`,
  `baseline_reference`). All baseline medians below are exact values from that
  file. On `T1`, best baseline is `seasonal_index_baseline =
  0.8265653474` and best non-seasonal-index baseline is `persistence =
  1.0000000000`; on `T2`, best baseline is `global_mean = 0.9370635154`
  (`seasonal_index_baseline = 9.1703770803`).
- **Package version note.** The persisted final-loop `run/summary.json`
  contains `vangja_transfer 0.8335687077 / 0.8375210959`,
  `vangja_notransfer 1.5351764851 / 0.9418372245`, `vangja_target_only
  1.5352053247 / 0.9418604682` (zero-init historical path). With the current
  package (nonzero free-Uniform starts), the unanchored template baseline
  reproduces phase 8 Part B exactly:
  `hier_transfer 0.8341327794 / 0.8373651321`,
  `hier_no_transfer 1.8135222216 / 1.7075102400`,
  `target_only 1.9094935834 / 1.2501308997` (T1/T2 medians). The new anchored
  configuration is compared against both current unanchored arms and the
  persisted final-summary baselines.

---

## 3. Smart-home sweep results

Run: `94` unique config×arm entries × 2 origins = `188` single-start fits plus
`4` multistart (`map_starts=5`) fits = `192` fits, `768` metric rows, `0`
failures, `298.81` s. All required coverage cells present
(`sweep_coverage.all_required_cells_present=true`). Full exact rows for all 192
fits are in `anchored_summary.csv`, `anchored_metrics.csv` and
`anchored_results.json`; the tables below reproduce every sweep family.

### 3.1 Best candidate: exact metrics and required ordering

Selection rule (`anchored_results.json: best_candidate.selection_rule`): among
configurations satisfying the required ordering and beating every baseline on
both origins, minimize worst-origin transfer median Relative MAE (tie: mean
transfer median, no-transfer median, config id). Category:
`all_baselines_beaten_both_origins` (`3` qualifying configurations; `6`
additional configurations qualify if the only exception is
`seasonal_index_baseline`).

**Selected configuration:** `shared_anchor=0.18`, `UniformConstant` bounds
`[-2, 2]`, leaf shrinkage `(uniform, annual, weekly) = (1, 10, 1)`,
`loss_factor_for_tune=0.0`, raw `*`, context group included, seed `42`.

| origin / horizon | hierarchical + transfer | hierarchical no transfer | target-only current | target-only legacy no `UniformConstant` | ordering |
|---|---:|---:|---:|---:|---|
| 2016-04-01 T1 (260 d) | `0.8208682458` | `0.8654532439` | `1.9094935834` | `1.9098590197` | satisfied |
| 2016-07-01 T2 (169 d) | `0.7529082569` | `0.8428232495` | `1.2501308997` | `1.2487682752` | satisfied |

Ordering checks on both origins:

1. transfer `<` hierarchical no-transfer: T1 `-0.0445849981`, T2 `-0.0899149926`;
2. both hierarchical arms `<` target-only current and legacy no-U.C.;
3. transfer beats **every** baseline in `run/summary.json`, including
   `seasonal_index_baseline`: T1 `-0.0056971016` vs `0.8265653474`; T2
   `-0.1841552585` vs `global_mean 0.9370635154`. It also beats every baseline
   except `seasonal_index_baseline` on T1 by at least `-0.1791317542`
   (`persistence`). `seasonal_index_baseline` is the only near competitor on T1;
   on T2 it is `9.1703770803` and not a blocker.

Full per-unit metrics for the best candidate (`anchored_metrics.csv`):

| arm | origin | series | rel_mae | mae | rmse | c_group | annual beta L2 |
|---|---|---|---:|---:|---:|---:|---:|
| hierarchical + transfer | 2016-04-01 T1 | Fridge [kW] | 1.0452571767 | 0.012820 | 0.017233 | 0.0712975693 | 0.421009 |
| hierarchical + transfer | 2016-04-01 T1 | Furnace 1 [kW] | 0.7992493423 | 0.056168 | 0.063440 | -0.3720750856 | 0.421009 |
| hierarchical + transfer | 2016-04-01 T1 | Furnace 2 [kW] | 0.8424871493 | 0.042818 | 0.064541 | -0.5706999207 | 0.421009 |
| hierarchical + transfer | 2016-04-01 T1 | Wine cellar [kW] | 0.7605850259 | 0.016317 | 0.024681 | 0.7725231648 | 0.421009 |
| hierarchical + transfer | 2016-07-01 T2 | Fridge [kW] | 0.5780843660 | 0.009813 | 0.013301 | 0.4971320370 | 0.420008 |
| hierarchical + transfer | 2016-07-01 T2 | Furnace 1 [kW] | 0.7974195714 | 0.041341 | 0.059648 | -0.5958764812 | 0.420008 |
| hierarchical + transfer | 2016-07-01 T2 | Furnace 2 [kW] | 0.8312012204 | 0.045635 | 0.071717 | -0.4978885354 | 0.420008 |
| hierarchical + transfer | 2016-07-01 T2 | Wine cellar [kW] | 0.7083969424 | 0.018223 | 0.028385 | 0.4879122992 | 0.420008 |
| hierarchical no transfer | 2016-04-01 T1 | Fridge [kW] | 1.2898030294 | 0.015820 | 0.020813 | -0.0225833196 | 0.205608 |
| hierarchical no transfer | 2016-04-01 T1 | Furnace 1 [kW] | 0.7299098804 | 0.051295 | 0.060061 | -0.9259383061 | 0.205431 |
| hierarchical no transfer | 2016-04-01 T1 | Furnace 2 [kW] | 0.8482373706 | 0.043110 | 0.058931 | -0.9869929088 | 0.205395 |
| hierarchical no transfer | 2016-04-01 T1 | Wine cellar [kW] | 0.8826691172 | 0.018936 | 0.030433 | 0.8355145353 | 0.209092 |
| hierarchical no transfer | 2016-07-01 T2 | Fridge [kW] | 0.6269466089 | 0.010642 | 0.014208 | 1.0335087777 | 0.219995 |
| hierarchical no transfer | 2016-07-01 T2 | Furnace 1 [kW] | 0.9187808852 | 0.047633 | 0.061112 | -1.9999757931 | 0.241110 |
| hierarchical no transfer | 2016-07-01 T2 | Furnace 2 [kW] | 0.9446415641 | 0.051863 | 0.073276 | -1.7921943888 | 0.231094 |
| hierarchical no transfer | 2016-07-01 T2 | Wine cellar [kW] | 0.7668656137 | 0.019728 | 0.030768 | 0.6596420339 | 0.219995 |

Group multiplier generator values (group order: Fridge, Furnace 1, Furnace 2,
Wine cellar, source; `c_shared` fixed `0.18`):

- T1 transfer: `[0.0712975693, -0.3720750856, -0.5706999207, 0.7725231648,
  0.9989542721]`; no clipping; centered raw-offset sum `1.11e-16`;
  reconstruction max abs diff `1.11e-16`.
- T2 transfer: `[0.4971320370, -0.5958764812, -0.4978885354, 0.4879122992,
  1.0087206804]`; no clipping; centered raw-offset sum `1.11e-16`.
- T1 no-transfer: `[-0.0225833196, -0.9259383061, -0.9869929088,
  0.8355145353, 2.0]`; source at upper bound `2.0` (`n_c_at_bounds=1`);
  centered raw-offset sum `0.0`.
- T2 no-transfer: `[1.0335087777, -1.9999757931, -1.7921943888,
  0.6596420339, 2.0]`; source raw `2.9990193703` clipped to `2.0`
  (`n_c_outside_raw_bounds=1`, `n_c_at_bounds=1`), Furnace 1 near lower bound;
  centered raw-offset sum `2.22e-16`.
- Sign flips: Furnace 1/2 negative relative to positive anchor/source on both
  origins in both arms. Annual beta L2 T1 `0.421009` / T2 `0.420008` transfer;
  T1 `0.205608` / T2 `0.219995` no-transfer; all amplitudes nonzero.

### 3.2 Best transfer versus every baseline in `run/summary.json`

Baselines are exact `run/summary.json` median Relative MAE; delta = candidate
median minus baseline median (negative means candidate better). Full
fit×baseline rows are in `anchored_baseline_comparison.csv`.

| baseline | T1 median | T1 delta (transfer − baseline) | T2 median | T2 delta (transfer − baseline) | beaten both origins |
|---|---:|---:|---:|---:|---|
| `arima_111` (old-style) | 1.3105437481 | -0.4896755023 | 0.9981780113 | -0.2452697544 | yes |
| `arima_211` (old-style) | 1.2261259753 | -0.4052577295 | 0.9973283230 | -0.2444200661 | yes |
| `arima_best` | 1.9135953105 | -1.0927270647 | 1.0088113034 | -0.2559030465 | yes |
| `drift` (old-style) | 2.0140973753 | -1.1932291295 | 1.7212361146 | -0.9683278577 | yes |
| `global_mean` (old-style) | 1.5289743144 | -0.7081060686 | 0.9370635154 | -0.1841552585 | yes |
| `hw_aa` (old-style) | 1.5124235845 | -0.6915553387 | 1.5158217110 | -0.7629134541 | yes |
| `hw_am` (old-style) | 1.4491935125 | -0.6283252667 | 1.9284402629 | -1.1755320060 | yes |
| `hw_da` (old-style) | 1.2839445795 | -0.4630763337 | 1.2506313331 | -0.4977230762 | yes |
| `persistence` (old-style) | 1.0000000000 | -0.1791317542 | 1.0000000000 | -0.2470917431 | yes |
| `rolling_mean_30` (old-style) | 1.1885488773 | -0.3676806315 | 0.9930073755 | -0.2400991186 | yes |
| `rolling_mean_7` (old-style) | 1.2806752091 | -0.4598069633 | 0.9947899347 | -0.2418816778 | yes |
| `seasonal_index_baseline` (context-informed plug-in) | 0.8265653474 | -0.0056971016 | 9.1703770803 | -8.4174688234 | yes |
| `seasonal_naive` (old-style) | 1.2996641220 | -0.4787958762 | 0.9942619688 | -0.2413537119 | yes |
| `seasonal_naive_mean` (old-style) | 1.5299373022 | -0.7090690564 | 0.9387277434 | -0.1858194864 | yes |

All `14` baselines in `run/summary.json` are beaten on both origins. If one
reports the context-informed `seasonal_index_baseline` separately, the T1
margin is small (`-0.0056971016`); every other baseline is beaten by at least
`-0.1791317542` on T1 and by at least `-0.1841552585` on T2. Per-unit T1
Fridge Relative MAE is `1.045257` (>1) even though the unit-median criterion is
`0.820868`; no exclusion rule applies (persistence MAE > `1e-3`), so the
dataset-level median comparison is the protocol metric.

### 3.3 Bounds sweep at required `shared_anchor=1.0`

All values are median Relative MAE; `clip tr/nt` are counts of groups at a bound
(`n_c_at_bounds`). Target-only reference is `1.909494` T1 / `1.250131` T2.

| bounds | shrinkage (uc,ann,wk) | T1 transfer | T1 no-transfer | T1 clip tr/nt | T2 transfer | T2 no-transfer | T2 clip tr/nt |
|---|---|---:|---:|---:|---:|---:|---:|
| [-2.0, 2.0] | (1, 1, 1) | 3.5902859084 | 1.8064279719 | 0/0 | 0.8226607336 | 1.7947758405 | 1/0 |
| [-2.0, 2.0] | (1, 10, 1) | 3.1793918566 | 0.9455704446 | 0/1 | 0.8348365448 | 0.8376605783 | 1/2 |
| [-1.5, 1.5] | (1, 1, 1) | 0.9731427548 | 1.8145399389 | 1/0 | 0.8182022073 | 1.7580372729 | 1/0 |
| [-1.5, 1.5] | (1, 10, 1) | 0.9827154434 | 2.2655171156 | 1/1 | 0.8329182649 | 0.8242243879 | 1/2 |
| [-1.0, 1.0] | (1, 1, 1) | 0.8855285419 | 1.8136362997 | 2/4 | 0.8361266838 | 1.6956022041 | 3/5 |
| [-1.0, 1.0] | (1, 10, 1) | 0.8866708591 | 2.1361930850 | 2/4 | 0.8381204816 | 0.9173099053 | 2/5 |
| [-2.5, 2.5] | (1, 1, 1) | 3.5826103741 | 1.8090018019 | 0/0 | 0.8156375027 | 1.8165296016 | 1/0 |
| [-2.5, 2.5] | (1, 10, 1) | 3.1615495924 | 0.9368145068 | 0/0 | 0.8358718947 | 0.8208798553 | 1/2 |

At anchor `1.0` the transfer arm fails at T1 whenever `beta_shared` is pinned
by the context scale; tighter bounds clip heavily (`[-1,1]`). No anchor-1
configuration satisfies the required ordering.

### 3.4 Required anchor values `0.5`, `1.0`, `2.0` at bounds `[-2, 2]`

| anchor | shrinkage (uc,ann,wk) | T1 transfer | T1 no-transfer | T1 clip tr/nt | T2 transfer | T2 no-transfer | T2 clip tr/nt |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.5 | (1, 1, 1) | 1.3172407743 | 1.7114390291 | 0/0 | 1.0028528151 | 1.1612678135 | 1/0 |
| 0.5 | (1, 10, 1) | 1.3170559012 | 1.0379196884 | 0/1 | 0.7483278960 | 0.8337532312 | 0/2 |
| 0.5 | (1, 100, 1) | 1.3164625474 | 0.8495767578 | 0/1 | 0.7481967119 | 0.8574479595 | 0/2 |
| 1.0 | (1, 1, 1) | 3.5902859084 | 1.8064279719 | 0/0 | 0.8226607336 | 1.7947758405 | 1/0 |
| 1.0 | (1, 10, 1) | 3.1793918566 | 0.9455704446 | 0/1 | 0.8348365448 | 0.8376605783 | 1/2 |
| 1.0 | (1, 100, 1) | 3.1806882441 | 0.8672455009 | 0/2 | 0.8348106190 | 0.8549728639 | 1/2 |
| 2.0 | (1, 1, 1) | 5.7478022285 | 2.0789561795 | 4/2 | 2.2471566003 | 2.5572708944 | 4/3 |
| 2.0 | (1, 10, 1) | 7.5768382935 | 1.8169569668 | 4/4 | 2.1488073272 | 1.2217031935 | 4/4 |
| 2.0 | (1, 100, 1) | 7.5764784122 | 0.8672254078 | 4/2 | 2.1484686327 | 0.8793641024 | 4/3 |

Anchors `0.5/1/2` are diagnostic-required but not suitable for this transfer
template: the transferred annual shape scale is fixed by the source posterior,
and large anchors force opposite-sign/scale groups into clipping or
oversized amplitudes.

### 3.5 Required shrinkage grid

At `anchor=1.0`, bounds `[-2,2]`:

| shrinkage (uc,ann,wk) | T1 transfer | T1 no-transfer | T1 clip tr/nt | T2 transfer | T2 no-transfer | T2 clip tr/nt |
|---|---:|---:|---:|---:|---:|---:|
| (1, 1, 1) | 3.5902859084 | 1.8064279719 | 0/0 | 0.8226607336 | 1.7947758405 | 1/0 |
| (1, 10, 1) | 3.1793918566 | 0.9455704446 | 0/1 | 0.8348365448 | 0.8376605783 | 1/2 |
| (1, 100, 1) | 3.1806882441 | 0.8672455009 | 0/2 | 0.8348106190 | 0.8549728639 | 1/2 |
| (10, 10, 10) | 3.5488498154 | 2.1937884218 | 0/0 | 0.7993943362 | 1.0698599395 | 1/0 |
| (10, 100, 1) | 3.5531914189 | 1.6930739381 | 0/1 | 0.8055169275 | 0.7761198091 | 1/1 |
| (100, 100, 1) | 4.1854708879 | 4.0678625347 | 0/0 | 1.1846299719 | 1.2555441603 | 0/0 |
| (1, 100, 100) | 3.2127096924 | 0.8684855401 | 0/2 | 0.8251916523 | 0.8429969600 | 1/2 |

At refined `anchor=0.18`, bounds `[-2,2]`:

| shrinkage (uc,ann,wk) | T1 transfer | T1 no-transfer | T1 clip tr/nt | T2 transfer | T2 no-transfer | T2 clip tr/nt |
|---|---:|---:|---:|---:|---:|---:|
| (1, 1, 1) | 0.8220581206 | 2.1240203106 | 0/1 | 0.7528151630 | 2.8538693442 | 0/2 |
| (1, 10, 1) | **0.8208682458** | **0.8654532439** | 0/1 | **0.7529082569** | **0.8428232495** | 0/1 |
| (1, 100, 1) | 0.8212731753 | 0.8108326574 | 0/0 | 0.7530179957 | 0.8554137068 | 0/2 |
| (10, 10, 10) | 0.8410968710 | 0.9529966519 | 0/0 | 0.7471959296 | 0.7046566961 | 0/0 |
| (10, 100, 1) | 0.8491468951 | 0.9392287049 | 0/0 | 0.7518290190 | 0.7684378582 | 0/0 |
| (100, 100, 1) | 1.3443611274 | 1.7285398243 | 0/0 | 0.8056848312 | 0.7655997671 | 0/0 |
| (1, 100, 100) | 0.8023230524 | 0.7929239869 | 0/0 | 0.7421307490 | 0.8477723162 | 0/1 |

Arm-specific diagnostics (not shared-configuration selected settings):
`(1,100,1)` gives no-transfer T1 `0.810833` (better than transfer
`0.821273`), `(10,10,10)` gives no-transfer T2 `0.704657` (better than
transfer `0.747196`), and `(1,100,100)` gives transfer T1 `0.802323` / T2
`0.742131` while no-transfer T1 `0.792924` beats transfer — so none of these
satisfies transfer-better-than-no-transfer on both origins. The shared grid
setting `(1,10,1)` is the only one in the required grid that satisfies the
ordering; uniform shrinkage `>=10` degrades transfer (at anchor `0.18`,
`(10,10,10)` T1 `0.841097`, `(100,100,1)` T1 `1.344361`).

### 3.6 Unanchored shrinkage grid at bounds `[-1, 1]` (anchor-effect control)

| shrinkage (uc,ann,wk) | T1 transfer | T1 no-transfer | T1 clip tr/nt | T2 transfer | T2 no-transfer | T2 clip tr/nt |
|---|---:|---:|---:|---:|---:|---:|
| (1, 1, 1) | 0.8341327794 | 1.8135222216 | 0/1 | 0.8373651321 | 1.7075102400 | 0/3 |
| (1, 10, 1) | 0.8339714681 | 0.8140577000 | 0/1 | 0.8358857268 | 0.8509640928 | 0/1 |
| (1, 100, 1) | 0.8350611801 | 0.8091452000 | 0/1 | 0.8359164759 | 0.8378562636 | 0/0 |
| (10, 10, 10) | 1.0873197407 | 2.1324085113 | 0/1 | 0.8300235104 | 1.1023327796 | 0/2 |
| (10, 100, 1) | 1.0864278962 | 3.2815194931 | 0/1 | 0.8349182387 | 0.8372855921 | 0/0 |
| (100, 100, 1) | 4.1596010227 | 4.0697796637 | 0/0 | 0.9539701932 | 1.2555799899 | 0/5 |
| (1, 100, 100) | 0.8132395507 | 0.7934949324 | 0/1 | 0.8277455503 | 0.8310440300 | 0/1 |

Unanchored transfer is already decent (`~0.834` T1) from the transferred
non-zero Fourier shape; unanchored no-transfer only becomes competitive at
strong annual shrinkage (`~0.809` T1), where it beats anchored/no-transfer and
breaks ordering. The anchor `0.18` + `(1,10,1)` configuration improves T2
transfer from `0.837` to `0.753` and gives a clean ordering at T1 with
transfer `0.821` < no-transfer `0.865` (the unanchored `(1,10,1)` grid has
no-transfer `0.814` beating transfer `0.834` at T1).

### 3.7 Refined anchors at bounds `[-2, 2]`, shrinkage `(1, 10, 1)`

| anchor | T1 transfer | T1 no-transfer | T1 clip tr/nt | T2 transfer | T2 no-transfer | T2 clip tr/nt |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.9333026402 | 1.2393923487 | 0/1 | 0.7979477851 | 0.8380197839 | 0/2 |
| 0.12 | 0.8920587219 | 0.9218295738 | 0/1 | 0.7841322226 | 0.8453031830 | 0/2 |
| 0.15 | 0.8384137845 | 1.1215311654 | 0/0 | 0.7669672313 | 0.8383605269 | 0/2 |
| **0.18** | **0.8208682458** | **0.8654532439** | 0/1 | **0.7529082569** | **0.8428232495** | 0/1 |
| 0.20 | 0.8438399203 | 0.8645681075 | 0/1 | 0.7450429926 | 0.8408865852 | 0/2 |
| 0.22 | 0.8784610723 | 0.8606051966 | 0/1 | 0.7383332875 | 0.8359436932 | 0/2 |
| 0.25 | 0.8793728665 | 0.9158434937 | 0/1 | 0.7339832406 | 0.8448046179 | 0/2 |
| 0.30 | 0.9102485646 | 0.8767345089 | 0/1 | 0.7384815437 | 0.8362977531 | 0/2 |

Refined anchor `0.18` is the smallest worst-origin transfer median among
all-baseline-winner configs; anchors `0.20`–`0.30` improve T2 but hurt T1
against `seasonal_index_baseline`; anchors `0.10`–`0.15` degrade T1.

### 3.8 Refined anchor `0.18` bounds at shrinkage `(1, 10, 1)`

| bounds | T1 transfer | T1 no-transfer | T1 clip tr/nt | T2 transfer | T2 no-transfer | T2 clip tr/nt |
|---|---:|---:|---:|---:|---:|---:|
| **[-2.0, 2.0]** | **0.8208682458** | **0.8654532439** | **0/1** | **0.7529082569** | **0.8428232495** | **0/1** |
| [-1.5, 1.5] | 0.8213280785 | 0.8489639117 | 0/1 | 0.7528865816 | 0.8143902505 | 0/2 |
| [-1.0, 1.0] | 0.8195269500 | 0.8399418096 | 0/1 | 0.8308895914 | 0.8272472236 | 1/2 |
| [-2.5, 2.5] | 0.8209132717 | 1.4111919680 | 0/1 | 0.7530364815 | 0.8374054596 | 0/2 |

Tighter bounds `[-1,1]` clip transfer at T2 and worsen T2 transfer
(`0.83089` > no-transfer `0.82725`); wider `[-2.5,2.5]` allow no-transfer
drift (T1 `1.41119`). `[-2,2]` is the selected bound interval.

### 3.9 Context group included versus omitted (hierarchical no-transfer)

| anchor / bounds / shrinkage | origin | context included | context omitted | omitted clip |
|---|---|---:|---:|---:|
| unanchored `[-1,1]` `(1,1,1)` | 2016-04-01 T1 | 1.8135222216 | 1.9935633868 | 1 |
| unanchored `[-1,1]` `(1,1,1)` | 2016-07-01 T2 | 1.7075102400 | 1.6238028307 | 4 |
| anchor 0.18 `[-2,2]` `(1,10,1)` | 2016-04-01 T1 | 0.8654532439 | 1.5047317664 | 0 |
| anchor 0.18 `[-2,2]` `(1,10,1)` | 2016-07-01 T2 | 0.8428232495 | 3.4755992095 | 1 |
| anchor 1.0 `[-2,2]` `(1,100,1)` | 2016-04-01 T1 | 0.8672455009 | 2.4333954571 | 2 |
| anchor 1.0 `[-2,2]` `(1,100,1)` | 2016-07-01 T2 | 0.8549728639 | 2.5328790353 | 2 |
| anchor 1.0 `[-2,2]` `(1,1,1)` | 2016-04-01 T1 | 1.8064279719 | 2.0350153176 | 0 |
| anchor 1.0 `[-2,2]` `(1,1,1)` | 2016-07-01 T2 | 1.7947758405 | 1.6441248062 | 0 |

Including the context `source` group is essential at the selected anchored
setting (T1 `0.865` vs `1.505`; T2 `0.843` vs `3.476`); unanchored context
effects are mixed.

### 3.10 Transfer seasonal amplitude cap on the best anchored setting

`loss_factor_for_tune` on the `anchor=0.18`, bounds `[-2,2]`,
shrinkage `(1,10,1)` transfer arm:

| origin | cap off (`0.0`) | cap on (`1.0`) | delta (on − off) |
|---|---:|---:|---:|
| 2016-04-01 T1 | 0.8208682458 | 0.8214618489 | +0.0005936031 |
| 2016-07-01 T2 | 0.7529082569 | 0.7529097805 | +0.0000015236 |

Cap off is slightly better on both origins (the difference is tiny because the
transferred shape is close to the target optimum); the selected design's
cap-off setting is retained by this development check.

### 3.11 Multistart check on the best candidate (`map_starts=5`)

| arm | origin | single-start median | multistart median | delta | selected start | single start `fun` | multistart `fun` | all starts converged |
|---|---|---:|---:|---:|---:|---:|---:|---|
| transfer | 2016-04-01 T1 | 0.8208682458 | 0.8209451816 | +0.0000769358 | 1 | -894.893206 | -894.961750 | yes (5/5) |
| transfer | 2016-07-01 T2 | 0.7529082569 | 0.7529360744 | +0.0000278175 | 3 | -975.164513 | -975.196312 | yes (5/5) |
| no-transfer | 2016-04-01 T1 | 0.8654532439 | 1.9751497469 | +1.1096965030 | 1 | -877.653940 | -880.949552 | yes (5/5) |
| no-transfer | 2016-07-01 T2 | 0.8428232495 | 0.9902977066 | +0.1474744571 | 1 | -982.139555 | -983.999153 | yes (5/5) |

Best-candidate transfer is stable across 5 starts (all converged; metric change
`<= 7.7e-5`). No-transfer finds a lower MAP objective at another start but a
much worse out-of-sample median, so its single-start metric is not
multistart-robust; this is a remaining MAP/local-optimum limitation, not hidden.
The full per-start records are in `anchored_multistart_checks.csv`.

### 3.12 Target-only and current unanchored baseline details

| arm | origin | median | mean | q1 | q3 | c note |
|---|---|---:|---:|---:|---:|---|
| target-only current | 2016-04-01 T1 | 1.9094935834 | 1.8271842930 | 1.4145080166 | 2.3221698597 | `c` near `1.0`, 3 at upper bound |
| target-only current | 2016-07-01 T2 | 1.2501308997 | 1.2446494651 | 1.1830205601 | 1.3117598047 | `c` near `1.0`, 2 at upper bound |
| target-only legacy no U.C. | 2016-04-01 T1 | 1.9098590197 | 1.8273122336 | 1.4161160881 | 2.3210551652 | additive seasonal model, no `c` |
| target-only legacy no U.C. | 2016-07-01 T2 | 1.2487682752 | 1.2437525055 | 1.1809195024 | 1.3116012783 | additive seasonal model, no `c` |
| unanchored hierarchical no-transfer | 2016-04-01 T1 | 1.8135222216 | 1.7898700871 | 1.3148864201 | 2.2885058886 | `c_abs_max=1.0` |
| unanchored hierarchical no-transfer | 2016-07-01 T2 | 1.7075102400 | 1.7527665232 | 1.4455817753 | 2.0146949880 | `c_abs_max=1.0` |
| unanchored hierarchical + transfer | 2016-04-01 T1 | 0.8341327794 | 0.8651329757 | 0.8001464900 | 0.8991192651 | `c_abs_max=0.9988` |
| unanchored hierarchical + transfer | 2016-07-01 T2 | 0.8373651321 | 0.7968130609 | 0.7497494929 | 0.8844287002 | `c_abs_max=0.9993` |

The legacy additive target-only model without `UniformConstant` is essentially
identical in median (`1.9099` T1 / `1.2488` T2 vs `1.9095` / `1.2501`), so the
"Prophet-like target-only is worse than both hierarchical arms" conclusion
does not depend on including `UniformConstant` in the target-only comparator.

---

## 4. Shrinkage / anchor / bounds guidance for next datasets

The following guidance is for future development/confirmation datasets and is
based only on the smart-home development sweep; no other dataset was run and
no test-horizon data was inspected.

1. **Preserve raw `*` semantics and check the operator structurally.** For the
   `FlatTrend + UniformConstant * Fourier(annual) + Fourier(weekly)` template,
   use raw `*` (`SimpleMultiplicativeTimeSeries`), never `**`. Assert that no
   `MultiplicativeTimeSeries` node appears and that the fitted level is the
   `FlatTrend` intercept only; this prevents `+c` intercept contamination.
   Switch formulation only if the data-generating process genuinely has a
   multiplicative identity anchor; do not use `**` as an initialization hack.
2. **Turn on `shared_anchor` for hierarchical partial pooling.** It fixes
   `c_shared` as a deterministic nonzero reference, centers group offsets
   before scaling/clipping and starts groups at the anchor, resolving the
   zero-gradient saddle and shared scale/sign gauge. Keep free Uniform starts
   nonzero for any unanchored/complete branches (package default) and keep the
   validation checks (bounds order, anchor in bounds/nonzero, no
   `shared_anchor` + `tune_method`).
3. **Choose anchor scale from the transfer source, on development origins
   only.** When annual Fourier `beta_shared` is transferred from a context
   posterior, its scale is pinned by the source series; an anchor far from the
   target/context seasonal scale ratio degrades the transfer arm (smart-home:
   anchors `0.5/1/2` gave T1 transfer `1.317/3.179/7.577` at shrinkage
   `(1,10,1)`, vs `0.821` at anchor `0.18`). Estimate a starting anchor from an
   unanchored transfer development fit's shared multiplier or from the
   context/target scale ratio, then test a small grid around it (smart-home
   `0.10`–`0.30`). Use only training/development windows; never select the
   anchor on the test horizon. If no transfer is used (`beta_shared` free),
   anchor scale is partly absorbed by `beta_shared`, but it still interacts
   with the beta prior; do not assume `1.0` is neutral.
4. **Keep bounds wide enough to avoid silent clipping, but not unlimited.**
   Check `n_c_outside_raw_bounds` and `n_c_at_bounds` for every fit. In
   smart-home, tighter `[-1,1]` clipped transfer (`T2 0.831` vs `0.753`),
   while wider `[-2.5,2.5]` let no-transfer drift (`T1 1.411` vs `0.865`);
   `[-2,2]` balanced both, yet the no-transfer source group still clipped at
   `+2.0` (flagged). If clipping occurs, widen bounds, adjust anchor, or
   revisit shrinkage before accepting the configuration; remember clipping
   breaks the exact `mean(c) = anchor` identity even though raw centered
   offsets sum to zero pre-clipping.
5. **Shared shrinkage defaults for a fair comparator design.** Start with
   `(uniform, annual, weekly) = (1, 10, 1)` for short-history hierarchical
   panels with `beta_sd=0.25`; sweep at least
   `(1,1,1)`, `(1,10,1)`, `(1,100,1)`, `(10,10,10)`, `(10,100,1)`,
   `(100,100,1)`, `(1,100,100)` on development origins. Annual shrinkage `1`
   leaves anchored no-transfer on the gauge ridge (smart-home T1 `2.124`) and
   annual `~30–100` can make no-transfer beat transfer (breaking required
   ordering); uniform shrinkage `>=10` harms the transfer arm (T1 `0.841` at
   `(10,10,10)`, `1.344` at `(100,100,1)`). Keep the same shrinkage across
   hierarchical comparators; report arm-specific exploratory values separately
   (e.g. weekly `100` helped transfer T1/T2 `0.802/0.742` but left no-transfer
   T1 `0.793` better than transfer and is therefore not a shared ordering
   winner).
6. **Keep the context group in hierarchical arms for this template.** Omitted
   context group at the best anchored setting degraded no-transfer to
   `1.505` T1 / `3.476` T2 (vs `0.865` / `0.843` included). Verify on each new
   dataset rather than assuming.
7. **Test the transfer amplitude cap on the chosen anchored setting.**
   `loss_factor_for_tune=0.0` slightly beat `1.0` on smart-home's best
   anchored setting (T1 `+0.00059`, T2 `+0.000002` worse with cap on). Keep
   cap-off only if the same development test supports it on the next dataset.
8. **Run the full pitfall suite.** Verify per fit: nonzero annual beta and
   amplitude; `c_shared == anchor` and deterministic; centered raw offsets sum
   to zero before clipping; clipped reconstruction matches reported `c`; sign
   flips present where groups have opposite seasonal orientation; no
   zero-gradient collapse; no identity `**`/`+c` contamination; MAP
   `success/status/message`; and a multistart check. On smart-home transfer
   multistart was stable but no-transfer multistart moved to a worse metric
   (`0.865 -> 1.975` T1, `0.843 -> 0.990` T2) at lower objective; do not
   report single-start sensitivity as robust without this check.
9. **Compare against every mandatory baseline and report per-unit metrics.**
   Use exact `run/summary.json` medians and include `seasonal_index_baseline`
   explicitly; state separately if it is the only non-beaten baseline. On
   smart-home T1 it was only narrowly beaten (`-0.00570`) and per-unit Fridge
   remained above persistence (`1.045`), so report margins and per-unit
   behavior, not just a win flag.

---

## 5. Upstream TimeSeers comparison and research gap

Summary of `docs/TIMESEERS_UNIFORM_CONSTANT_REVIEW.md` (upstream repository
`MBrouns/timeseers`, default branch `master` at commit
`6ca325a56e8f671d58965c6255f818ef133dc498`, 2021-11-12, MIT, PyMC3 era):

- Upstream has **no `UniformConstant` class** in the reviewed tree, history,
  branches or PR refs; Vangja documentation's informal attribution of
  `UniformConstant` to TimeSeers is not literal upstream API.
- Upstream's only multiplication operator is `__mul__` implementing
  `left * (1 + right)` (Vangja's `**` identity product); there is no raw
  product operator and no `__pow__`. A literal `UniformConstant * Fourier`
  raw-product composition therefore cannot be written in upstream TimeSeers.
- Upstream's nearest class is `Constant(lower=0, upper=1, pool_cols,
  pool_type='complete')`: complete pooling uses a `Uniform` with group shape;
  partial pooling defines scalar `mu_c ~ Uniform` and scalar `offset_c ~
  Normal(0,1)` without group shape and returns deterministic `mu_c + offset_c`
  unclipped (a structural bug; no tests cover `Constant`).
- Upstream `FourierSeasonality` uses symmetric `Normal(0, 1)` coefficients
  with `shrinkage_strength=100` default and has no sign/scale anchor, centering
  constraint, norm/amplitude bound, explicit identification device, or
  nonzero MAP initialization; it relies on PyMC3 MCMC defaults
  (`jitter+adapt_diag`). Upstream issue #10's sketch
  `LinearTrend + Constant * FourierSeasonality` creates the same additive
  intercept-plus-extra-level issue as Vangja's `**`, and issue #15's
  `Constant(range=[-1,1], shared='none')` sketch was never implemented.
- Upstream avoids Vangja's raw-product zero-gradient saddle and raw scale/sign
  gauge structurally (no raw product exists) but does not solve general
  hierarchical multiplicative identification; when identity product is added
  to an intercept-bearing trend, the level/scale gauge reappears exactly.

**Research-gap statement.** There is a gap between (a) Prophet-style identity
multiplication (`left * (1 + right)`), which avoids the raw-product saddle but
cannot represent signed/group-specific seasonal multipliers cleanly when
composed with an additive flat intercept, and (b) unanchored raw-product
multiplication, which is gauge- and saddle-degenerate under MAP. Vangja's
opt-in `shared_anchor` plus centered signed group offsets and nonzero free
Uniform starts is a concrete repair for the hierarchical raw-product
parameterisation: it fixes the shared scale/orientation, allows signed group
deviations, and avoids `+c` level contamination. Remaining gaps for future
work and paper positioning are explicit anchor selection/adaptivity rather
than post-hoc development scanning, principled handling of bound clipping and
hierarchical scale uncertainty, full MCMC calibration (not just MAP point
forecasts), multistart/global optimization of the no-transfer arm, and
evaluation on additional datasets under pre-registered confirmation protocols.
No equivalence or superiority over upstream TimeSeers is claimed: upstream
lacks the raw-product feature, and its partial `Constant` path is incomplete.

---

## 6. Limitations

- **Development-only, retrospective.** Four smart-home appliances, two
  retrospective origins (`2016-04-01` 260 d, `2016-07-01` 169 d), 91-day target
  history; no new confirmation origins, no other dataset run, no test
  declaration, no confirmation claim.
- **Post-hoc development selection.** Anchor `0.18`, bounds `[-2,2]` and
  shrinkage `(1,10,1)` were selected after viewing these retrospective
  development results (by the declared ranking rule over the sweep). This is
  not a pre-registered configuration; reuse on a confirmation dataset must be
  fixed from development evidence before viewing test horizons.
- **MAP point forecasts only.** `mapx` (L-BFGS-B, seed 42) predicts posterior
  modes/point values; no NUTS calibration, interval coverage, CRPS/PIT or
  posterior uncertainty claim is made. The no-transfer arm is not multistart
  robust (see §3.11).
- **Small sample and narrow margins.** Four units and two origins; T1 transfer
  beats `seasonal_index_baseline` by only `0.005697` (and by `0.005620` under
  multistart), and T1 Fridge per-unit Relative MAE is `1.045257 > 1`.
- **Clipping and remaining gauge.** The best transfer fit is unclipped, but the
  best no-transfer fit clips the `source` group at `+2.0` on both origins
  (T2 raw `2.999` clipped to `2.0`), and `93/188` single-start fits show some
  clipping. The per-group `c_g × beta_g` product remains only prior-regularized,
  not fully identified; the anchor is a hierarchical reference, not a
  data-identified physical constant.
- **Transfer-cap and shrinkage conclusions are dataset-specific.** Anchor
  scale must be matched to the transferred shape scale; shared shrinkage
  `(1,10,1)` is the only required-grid setting satisfying the ordering on both
  smart-home origins; these findings should be re-tested, not assumed, on next
  datasets.

---

## 7. Reproducibility / validation commands

```bash
TMPDIR=/home/jovan/tmp/vangja-run-tmp uv run python \
  next_loop/work/dev/smart_home/experiments/phase11_anchored_uniform/anchored_sweep.py
TMPDIR=/home/jovan/tmp/vangja-run-tmp uv run pytest tests/test_uniform_constant_anchor.py -q
```

Sweep run exited `0` with `192` fits, `768` metric rows, `0` failures;
package anchor tests passed (`10 passed`). At phase 11 the design SHA-256 remained
`8bb27f838bc1b07969409b647978ae54cd72d878a62d49dccb619fa264dd86ff`; phase 12
updated it to the anchored selected design `7d75bf9f…` (§8).

---

## 8. Final full-loop confirmation (phase 12)

**Status: development-only; retrospective/illustrative, never confirmation
evidence.** The selected design was updated to the anchored configuration
(`next_loop/design/smart_home_DESIGN.md`, SHA-256
`7d75bf9f332d4b09fd02da9f35ddd587bc35b866cc55fc5ae18664ddbc8111f9`;
`DESIGN_COMMON.md` `0b58af2b…`, `DESIGN_SUMMARY.md` `8ff4ea16…`), and the
complete loop was run serially with `TMPDIR=/home/jovan/tmp/vangja-run-tmp`:
`train_eval` exit 0 (12 s), `bayesian_workflow` exit 0 (24 s), `run` exit 0
(248 s), `methodology` exit 0 (81 s), and `paper` final rerun exit 0 (237 s;
build/check/compile 0/0/0, visual QA 43/43). A first paper attempt exited 2
(250 s) on a visual-QA page-53 long-path overflow; the shared appendix
infrastructure was fixed to emit breakable long paths and the smart-home
model-spec text was updated to the anchored model (regression tests added).
All five `state.json` stages are `done` with design hash `7d75bf9f…`;
`approval.json` is absent; the previous active audit tree (design `8bb27f83…`)
was archived under `next_loop/work/dev/smart_home/run/audit_archive/audit_20261227T232833Z/`
and the new audit fingerprint is
`f4648a9452c35d50a8a13db443a668e5e8a8fae3387b4338816bab07a82ecd0a`.

Full-loop core medians (4 units; Relative MAE vs persistence):

| comparator | T1 (2016-04-01, 260 d) | T2 (2016-07-01, 169 d) |
|---|---:|---:|
| `vangja_transfer` (headline) | `0.8208682458` | `0.7529082569` |
| `vangja_transfer_only` | `0.8264507531` | `0.8349534185` |
| `vangja_notransfer` | `0.8654532439` | `0.8428232495` |
| `vangja_target_only` | `2.2098711317` | `2.2619343361` |
| `vangja_oracle` | `1.5047317664` | `2.0446764519` |

Ordering checks: headline transfer < hierarchical no-transfer on both origins
(T1 `-0.0445849981`, T2 `-0.0899149926`); both hierarchical arms < target-only
on both origins; transfer beats all 14 baselines on both origins, including
`seasonal_index_baseline` `0.8265653474` on T1 (delta `-0.0056971016`) and
`global_mean` `0.9370635154` on T2 (delta `-0.1841552585`); `win=true` on the
primary T1 horizon.

**Agreement and honest differences versus phase 11.** Headline transfer and
hierarchical no-transfer medians match the phase-11 sweep exactly on both
origins. Full-loop `vangja_target_only` (`2.2098711317` / `2.2619343361`)
differs from the phase-11 `target_only_current` comparator
(`1.9094935834` / `1.2501308997`) because the full loop forces individual
pooling on the selected anchored target template (bounds `[-2,2]`), whereas
the phase-11 comparator used the unanchored `[-1,1]` template; the required
ordering still holds under either comparator. Phase 11 did not report the exact
`vangja_transfer_only` arm or the full-loop full-history oracle
(`1.5047317664` / `2.0446764519`).

Diagnostics and caveats: core and audit runs have 0 failures and 0 excluded
units (152 core rows, 60 audit rows); all seasonal Fourier coefficients and
group multipliers are nonzero (no collapse); anchored partial-pooling payloads
have deterministic `c_shared=0.18`; raw `*` only (no `**`/intercept
contamination); headline transfer fits are unclipped, while
`vangja_notransfer` clips the source group at `+2.0` on both origins,
`vangja_oracle` hits bounds on T2 and `vangja_target_only` pins near `+2.0`.
The phase-11 no-transfer multistart instability caveat remains. Target NUTS
calibration on the representative panel still fails all four convergence rows
(T1 max R-hat `1.0665`, ESS bulk `35.18`, 17 divergences; T2 max R-hat
`1.0105`, ESS bulk `118.24`, 79 divergences); predictive summaries are
exploratory only and no calibrated-interval claim is made. The final archive is
`next_loop/work/dev/smart_home/experiments/final_selected_anchored_flat_maxabs_cap_off/`;
the earlier `final_selected_flat_maxabs_cap_off/` archive is preserved untouched.
Focused tests: 57 passed; `paper_build/build.py --check` and
`paper/claims_check.py` each exited 0 (1654 claims, no duplicate claim IDs).
