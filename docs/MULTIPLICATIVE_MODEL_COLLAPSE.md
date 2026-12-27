# Multiplicative composition and the raw-product collapse in Vangja

**Status: development-only investigation (`dev/smart_home`, phase 9).** This
note is suitable for adaptation into a methods note or paper appendix. All
smart-home results are retrospective/illustrative development evidence from the
development showcase and are never confirmation evidence. Work was restricted
to synthetic data and `dev/smart_home`; the selected design
(`next_loop/design/smart_home_DESIGN.md`, SHA-256
`8bb27f838bc1b07969409b647978ae54cd72d878a62d49dccb619fa264dd86ff`), active
`run/`/`train_eval/`/`methodology/` loop artifacts, paper, package
source/tests and other datasets were not modified; nothing was committed or
pushed. Every command used `TMPDIR=/home/jovan/tmp/vangja-run-tmp`.

Artifacts for this investigation live under
`next_loop/work/dev/smart_home/experiments/phase9_multiplication_collapse/`:

- `synthetic_multiplication_collapse.py`, `synthetic_results.json`,
  `synthetic_metrics.csv`, `synthetic_forecasts.csv.gz`
- `smart_home_multiplication_comparison.py`, `smart_home_results.json`,
  `smart_home_summary.csv`, `smart_home_metrics.csv`,
  `smart_home_forecasts.csv.gz`
- `phase9_common.py`, `README.md` (rerun instructions and artifact inventory)

---

## 1. Exact Vangja operator semantics

Vangja overloads Python arithmetic for component composition in
`src/vangja/time_series.py`. The two relevant operators are **not**
equivalent:

| expression | Vangja class | prediction definition |
|---|---|---|
| `a + b` | `AdditiveTimeSeries` | `a + b` |
| `a * b` | `SimpleMultiplicativeTimeSeries` | `a * b` (raw product) |
| `a ** b` | `MultiplicativeTimeSeries` | `a * (1 + b)` (Prophet-style multiplicative modulation) |

`TimeSeriesModel.__mul__` returns `SimpleMultiplicativeTimeSeries(self, other)`;
`TimeSeriesModel.__pow__` returns `MultiplicativeTimeSeries(self, other)`.
`MultiplicativeTimeSeries.definition` returns `left * (1 + right)` and its
`__str__` renders `left * (1 + right)`. `__pow__` is Python's power operator
repurposed as the multiplicative-identity composition; it is **not**
exponentiation. Both combined classes forward `_get_initval`, `definition`,
`_predict`, pooling/leaf traversal and plotting to their children.

Because `*` and `**` bind tighter than `+`, the selected smart-home target
template

```python
FlatTrend(...)
+ UniformConstant(lower=-1, upper=1, ...) * FourierSeasonality(annual)
+ FourierSeasonality(weekly)
```

parses structurally as

```text
(FlatTrend + (UniformConstant * FourierSeasonality(annual)))
+ FourierSeasonality(weekly)
```

Replacing `*` with `**` gives

```text
FlatTrend + (UniformConstant * (1 + FourierSeasonality(annual)))
+ FourierSeasonality(weekly)
```

or, writing the components as `intercept`, `c`, annual Fourier `f(t)=x(t)·β`,
and weekly Fourier `w(t)`:

- raw product: `y(t) = intercept + c · f(t) + w(t)`
- identity product: `y(t) = intercept + c · (1 + f(t)) + w(t)`
  `= (intercept + c) + c · f(t) + w(t)`.

The phase-9 scripts call Vangja's actual `*` and `**` operators
(`rebuild_target_template` in `phase9_common.py`), not a hand-written
approximation.

---

## 2. Mathematical explanation

### 2.1 Raw product `*`: zero-gradient saddle and scale/sign gauge

For a raw product of a free factor `a(t)` (a trend or a constant scale `c`) and
a Fourier modifier `b(t) = x(t)·β`:

```text
g(t) = a(t) · b(t)          or          g(t) = c · (x(t)·β).
```

At the point where both factors are zero, the product is zero and both
likelihood gradients vanish:

```text
∂L/∂c    ∝ Σ_t r_t · (x_t·β)  = 0   when β = 0
∂L/∂β    ∝ Σ_t r_t · c · x_t  = 0   when c = 0
```

where `r_t` is the residual. This is a zero-gradient saddle, not a maximum:
moving off `(c, β) = (0, 0)` is possible only by simultaneously escaping both
zeros, and gradient-based MAP optimisation terminates immediately. In the
current package:

- `UniformConstant._get_initval` returns `{}`;
- `FourierSeasonality._get_initval` returns `{}`;
- PyMC's default untransformed initial point is `0` for a symmetric
  `Uniform[-1, 1]` and `0` for a `Normal` Fourier coefficient with `beta_mean=0`;
- for `LinearTrend`, the data-derived `_get_initval` entries are keyed by
  unfrozen RV objects and are dropped by the frozen `pmx.find_MAP` clone in the
  current package (phase 8 mechanism check), so the effective start for the
  default `slope_mean=0`, `intercept_mean=0` trend is also `0`.

Phase 8 showed that on smart-home without transfer this produces the exact
saddle `c=0`, `β=0`, annual amplitude `0`, with only the intercept and additive
weekly Fourier fitting (the prior-only `c_sigma`/`beta_sigma` shrink because
the likelihood gives no gradient on the multiplicative block). Phase 9
reproduces those exact fits (`raw_default` below).

The raw product also has an exact scale and sign gauge:

```text
c · f(t) = (λ c) · (f(t)/λ)   for any λ ≠ 0,
c · f(t) = (-c) · (-f(t)).
```

The likelihood depends only on the product `c · β`; it cannot identify the
scale or sign of `c` separately from `β`. With a flat `Uniform` prior on `c`
and a zero-centred Normal prior on `β` plus hierarchical scale hyperpriors, MAP
is pushed toward large `|c|` (phase 8 found `|c|` at or near the boundary `1`
under nonzero initialization, and opposite initialization signs converge to
mirrored solutions). On a full period the Fourier basis contains no constant
term, so `f(t)` cannot absorb the baseline `1` of a `trend · (1 + seasonal)`
data-generating process: raw `LinearTrend * FourierSeasonality` cannot represent
the baseline even if initialisation escapes the saddle (phase 9 synthetic).
On 91-day windows the Fourier basis is ill-conditioned and can only partly
mimic offsets, so the gauge remains severe and extrapolation is poor.

### 2.2 Identity product `**`: what it changes, and what it does not

`MultiplicativeTimeSeries` uses `a · (1 + b)`. At `b=0` the output is the base
`a`; the derivative with respect to `a` is `1+b = 1` (not zero even at the
default start `a=0`), and the derivative with respect to `b` is `a`. Thus
`**` removes the zero-gradient saddle at `b=0`: the base factor receives a
non-zero gradient even when the modifier is zero. Standalone,
`LinearTrend ** FourierSeasonality` anchors the modifier at identity `1`, uses
the trend as the baseline at zero seasonality, and over a full period the
zero-constant Fourier basis cannot absorb a constant scale/sign into `1+b`
without violating the parameterisation. The synthetic experiments confirm this
cleanly (section 3).

However, the smart-home target is **not** `trend ** Fourier`; it is
`FlatTrend + c ** Fourier`. Expanding the operator gives

```text
intercept + c · (1 + f(t)) = (intercept + c) + c · f(t).
```

This introduces two identifiability problems even though the saddle is gone:

1. **Level redundancy.** `intercept` (from `FlatTrend`) and the extra `+c` term
   both contribute an additive constant level. Data can identify only
   `intercept + c`, not either term separately.
2. **Exact gauge restored by the additive intercept.** For any `λ ≠ 0`, the
   transformation

   ```text
   (c, β, intercept) -> (c/λ, λβ, intercept + c(1 - 1/λ))
   ```

   leaves every fitted value unchanged:

   ```text
   (intercept + c - c/λ) + (c/λ) · (1 + λ f(t))
   = intercept + c + c f(t).
   ```

   In particular `λ = -1` gives the sign mirror
   `(c, β, intercept) -> (-c, -β, intercept + 2c)`.
   Because `FlatTrend` supplies an independent intercept, it absorbs the
   constant shift that would otherwise be needed to rescale `c` inside
   `1 + f(t)`; the identity anchor is therefore nullified in this composition.
   The flat `Uniform` prior on `c`, the `Normal(0.5, 0.1)` prior on `FlatTrend`
   intercept, the `beta` priors, the bounds and the initial point choose a point
   on this ridge; they do not identify `c` from the data. On short (91-day)
   windows the Fourier basis can additionally have a substantial non-zero mean
   over the window, weakening the zero-mean argument further.

This is why `UniformConstant ** annual Fourier` adds a level term `c` that
competes with the `FlatTrend` intercept, and why constraining `c` to a positive
`[0.5, 1.5]` interval is not a harmless reparameterisation: it forces at least
`0.5` of `c` into the scaled level on top of an intercept prior centred at
`0.5`, whereas `maxabs`/individual scaling puts typical appliance levels well
below `1`. The `c` value cannot be interpreted as a pure multiplier in the
selected template; only `intercept + c` and `c · f(t)` are identified by the
likelihood.

### 2.3 Why the smart-home transfer arm behaves differently for raw `*`

In the headline transfer arm, `tune_method="prior_from_idata"` replaces the
annual Fourier `beta` with a `Deterministic` source-posterior prior from the
stage-1 temperature context model. The transferred `beta` is non-zero
(`||β||₂ ≈ 0.421` in every group), so the raw-product gradient with respect to
`c`, `∂L/∂c ∝ Σ r_t (x_t·β)`, is not zero at `c=0`. Transfer therefore breaks
the zero-gradient saddle by supplying a non-zero seasonal shape, which is why
`raw_default` transfer still fits (`0.8335687077` T1 / `0.8375210959` T2) while
`raw_default` hierarchical-no-transfer and target-only collapse to `c=β=0`.
Initialization, formulation and transfer interact; a change to `**` alone does
not automatically improve the transfer fit.

---

## 3. Synthetic no-transfer reproduction

Script: `synthetic_multiplication_collapse.py`; full results:
`synthetic_results.json`; per-fit table: `synthetic_metrics.csv`; per-date
reconstruction and 90-day forecasts: `synthetic_forecasts.csv.gz`.

### 3.1 Generation and scenarios

For `t = 0, 1, ..., n-1` days starting `2015-01-01`:

```text
trend(t)   = 2.0 + 0.004·t
seasonal(t)= 0.35·sin(2πt/365.25) + 0.12·cos(4πt/365.25)
y(t)       = scale_mult · (trend(t)·(1 + seasonal(t)) + ε_t),
ε_t ~ Normal(0, 0.05·scale_mult)
```

so the true relative Fourier coefficients in the order-2 basis
`[sin1, cos1, sin2, cos2]` are `[0.35, 0, 0, 0.12]`. Scenarios:
`full_year_n366` (`n=366`, true trend `2.0→3.46`, scale 1),
`half_year_n183` (`n=183`, true trend `2.0→2.728`),
`short_91d` (`n=91`, true trend `2.0→2.36`), and `large_scale_x100` (the full
year multiplied by 100, true trend `200→346`). All use MAP (`method="mapx"`,
`optimization_method="L-BFGS-B"`, `maxiter=10000`, seed 42, `maxabs`/individual
scaling, no transfer). Models use `LinearTrend(n_changepoints=0)` and
`FourierSeasonality(period=365.25, series_order=2, beta_sd=1.0)` unless stated
otherwise. The default-`LinearTrend()` (`n_changepoints=25`) pair is also run
on `full_year_n366` as an API-default check.

### 3.2 Primary full-year reconstruction (exact numbers)

True trend start/end raw `2.000→3.460`; true seasonal modifier
peak-to-trough `0.717603`.

| model / variant | RMSE | MAE | R² | forecast 90d RMSE | fitted trend start→end raw | fitted beta | `beta` L² | Fourier curve ptp | sigma | objective |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `linear_raw_mul_default` | 2.70317 | 2.64772 | -23.628 | 4.46173 | 0.000→0.000 | `[0, 0, 0, 0]` | 0.0000 | 0.0000 | 0.69759 | 397.738 |
| `linear_raw_mul_nonzero_beta_init` (beta init `[0.5,0,0,0]`) | 1.12964 | 0.85909 | -3.30096 | 6.57692 | 11.155→-4.889 | `[0.72434, -0.52229, 0.23498, 0.41207]` | 1.0112 | 2.2766 | 0.29216 | 78.612 |
| `linear_raw_mul_multistart5` (`map_starts=5`) | 1.12964 | 0.85910 | -3.30096 | 6.57692 | -11.156→4.889 | `[-0.72429, 0.52225, -0.23497, -0.41205]` | 1.0111 | 2.2765 | 0.29216 | 78.612 |
| `linear_pow_default` (`**`) | 0.0502243 | 0.0400852 | 0.991498 | 0.0295413 | 1.993→3.467 | `[0.35378, 0.00308, 0.00122, 0.11989]` | 0.3736 | 0.7274 | 0.01300 | -1061.92 |
| `linear_add_default` (`+`) | 0.0536527 | 0.0423063 | 0.990298 | 0.0700372 | 1.793→3.501 | `[0.27420, -0.00857, 0.00852, 0.09914]` | 0.2918 | 0.5702 | 0.01388 | -1037.78 |
| `flat_add_default` (no trend, additive seasonal) | 0.250539 | 0.169259 | 0.788439 | 1.68841 | 2.647→2.647 | `[0.13336, -0.00948, -0.06189, 0.09823]` | 0.1771 | 0.4210 | 0.06483 | -476.287 |
| `flat_only_default` (constant mean) | 0.544702 | 0.450075 | -9.55e-11 | 1.82172 | 2.648→2.648 | — | — | — | 0.14093 | -195.703 |

Key points:

- **Raw product default collapses exactly** to all-zero trend, `beta` and
  seasonal amplitude (`sigma` inflated to `0.69759`). With default
  `LinearTrend(n_changepoints=25)` the raw product also has essentially zero
  trend (`intercept 3.4e-5`, `slope -2.7e-4`), tiny `beta` (`L² 0.02096`) and
  identical RMSE `2.70317`; the `**` default-`n_changepoints` fit gives
  RMSE `0.0501772` / `beta L² 0.37255`.
- **Non-zero initialization separates initialization from formulation.** A
  non-zero `beta` start escapes the saddle, but lands on a degenerate
  sign-mirrored raw-product solution: `linear_raw_mul_nonzero_beta_init` and
  `linear_raw_mul_multistart5` have opposite-sign intercept, slope and `beta`
  (`+2.88630/-4.15129` vs `-2.88649/+4.15158`) with effectively identical
  predictions and objective (`78.61246`), RMSE `1.12964`, and a wrong negative
  end-of-trend. This is direct empirical evidence of the raw-product
  scale/sign gauge.
- **`**` recovers the data-generating process.** It recovers trend
  `1.993→3.467` (true `2.000→3.460`), relative seasonal coefficients
  `[0.3538, 0.0031, 0.0012, 0.1199]` (true `[0.35, 0, 0, 0.12]`), modifier
  peak-to-trough `0.7274` (true `0.7176`), and residual noise `sigma 0.013` on
  the `maxabs` scale (true scaled noise ~`0.05/3.865 = 0.0129`). The additive
  trend reference is close (`RMSE 0.05365`) but slightly worse than the true
  multiplicative structure.
- **Sample size and partial-cycle behaviour.** On 183-day half-year data,
  raw default still collapses (RMSE `2.90419`), raw nonzero-init reaches only
  RMSE `0.25388` / `R² 0.107` vs `**` RMSE `0.04777` / `R² 0.968`. On 91-day
  data, raw default still collapses (RMSE `2.679`, `beta=0`), but raw
  nonzero-init can fit the short partial cycle in-sample (`RMSE 0.05060`,
  `R² 0.931`) while extrapolating poorly (`forecast90 RMSE 2.789` vs `**`
  `1.209`); a lucky in-sample fit on a short partial cycle does not validate the
  raw product as a multiplicative model.
- **Scale invariance.** Multiplying the target by 100 leaves all scaled MAP
  parameters invariant (`max abs scaled-parameter difference ≤ 1.13e-12` across
  raw default, raw nonzero-init, `**` and additive fits); reconstruction RMSE
  scales by exactly `100.0` (`full_year`: `**` `5.02243` vs `0.0502243`,
  `R² 0.991498` identical). `maxabs` scaling is behaving as intended; the
  collapse is not a scaling bug.

### 3.3 UniformConstant smart-home-shaped synthetic mirror

`FlatTrend(intercept_mean=0.5, intercept_sd=0.1) + UniformConstant(-1,1) * or ** FourierSeasonality(period=365.25, order=2, beta_sd=1.0)`:

| scenario | variant | RMSE | R² | forecast90 RMSE | flat intercept | c | total level scaled | beta L² | Fourier curve mean | Fourier ptp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_year_n366` | `uc_raw_default` | 0.544715 | -5.02e-5 | 1.82555 | 0.684097 | 0 | 0.684097 | 0.000000 | 0.000000 | 0.000000 |
| `full_year_n366` | `uc_raw_nonzero_c_init` | 0.250541 | 0.788437 | 1.68919 | 0.684708 | 0.998506 | 0.684708 | 0.177329 | 0.000182 | 0.421602 |
| `full_year_n366` | `uc_pow_default` | 0.250540 | 0.788439 | 1.68833 | 0.468924 | 0.216026 | 0.684950 | 0.819293 | 0.000841 | 1.947889 |
| `short_91d` | `uc_raw_default` | 0.193209 | -7.87e-4 | 0.456573 | 0.894040 | 0 | 0.894040 | 0.000000 | 0.000000 | 0.000000 |
| `short_91d` | `uc_raw_nonzero_c_init` | 0.0481044 | 0.937962 | 0.634364 | 0.578742 | 0.999966 | 0.578742 | 0.495462 | 0.317103 | 0.225204 |
| `short_91d` | `uc_pow_default` | 0.0465732 | 0.941849 | 1.42577 | 0.490279 | 0.826626 | 1.316905 | 0.895098 | -0.509355 | 0.272371 |

The full-year mirror is a particularly clean demonstration of the gauge in
`FlatTrend + c*(1+f)`: `uc_raw_nonzero_c_init` (c=0.998506, beta=`[0.133555,
-0.009489, -0.061981, 0.098371]`) and `uc_pow_default` (c=0.216026,
beta=`[0.617049, -0.043848, -0.286371, 0.454488]`) have essentially the same
predictions (RMSE `0.250541` vs `0.250540`, total level `0.684708` vs
`0.684950`); the seasonal products `c·beta` match component-wise to within
`5.7e-5` (`[0.133355, -0.009475, -0.061889, 0.098224]` vs `[0.133299,
-0.009472, -0.061864, 0.098181]`). On 91-day data the Fourier curve has
non-zero mean (`-0.509` for `pow`), further illustrating why short-window
Fourier bases do not cleanly anchor the identity.

---

## 4. Smart-home comparison

Script: `smart_home_multiplication_comparison.py`; full artifact:
`smart_home_results.json`; summary: `smart_home_summary.csv`; per-unit metrics:
`smart_home_metrics.csv`; per-date forecasts: `smart_home_forecasts.csv.gz`.

### 4.1 Setup and variants

Data, scaling, origins/horizons, cached context trace/t_scale provenance,
evaluation metric (Relative MAE vs persistence per target×origin unit; median
and mean over four appliances) and failure accounting match the final-loop run
and phase 8 exactly. Both origins: `2016-04-01` (T1, 260 days) and
`2016-07-01` (T2, 169 days); four appliances (Fridge, Furnace 1, Furnace 2,
Wine cellar); 91-day target history; `maxabs`/individual scaling; seed 42;
`mapx`/`L-BFGS-B`/`maxiter=10000`/`map_starts=1`. The context model
trace/t_scale were read from the persisted final-loop artifacts
(`run/checkpoints/<origin>/_shared/context.json` and
`run/cells/<origin>/Fridge [kW]/context_trace_posterior.npz`) and not refitted.

Three arms:

- `hier_no_transfer`: hierarchical without transfer; context group included,
  partial pooling, no transferred prior (`strip_transfer`).
- `target_only`: target-only without transfer; individual pooling, no context
  group, no transferred prior.
- `transfer_hier`: headline transfer-plus-hierarchical; context group included,
  transferred annual Fourier prior (`prior_from_idata`).

Five variants:

| variant | annual component | bounds | default start / patch |
|---|---|---|---|
| `raw_default` | `UniformConstant * Fourier` (`*`) | `[-1, 1]` | package default `c=0` |
| `raw_nonzero_init` | `UniformConstant * Fourier` (`*`) | `[-1, 1]` | controlled monkeypatch `c=+0.5` (name-keyed; phase 8 rule) |
| `pow_default` | `UniformConstant ** Fourier` (`c*(1+Fourier)`) | `[-1, 1]` | package default `c=0` (derivative w.r.t. `c` is non-zero because of `+1`) |
| `pow_positive_bounds` | `UniformConstant ** Fourier` | `[0.5, 1.5]` | default is interval midpoint `c=1.0` |
| `pow_nonzero_init` | `UniformConstant ** Fourier` | `[-1, 1]` | controlled monkeypatch `c=+0.5` |

All 30 fits (5 variants × 3 arms × 2 origins) completed with **0 failures**
and 120 metric rows; elapsed `41.77` s. `raw_default` reproduces the persisted
final-loop per-unit Relative MAE to at most `2.220446049250313e-16`
(maximum absolute difference across both origins and three arms). Observed
default starts confirm the mechanism: `raw_default`/`pow_default` partial start
at `uc_0 - c_shared = 0.0`; `pow_positive_bounds` starts at `1.0`;
`raw_nonzero_init`/`pow_nonzero_init` captured `+0.5` name-keyed init values.

### 4.2 Results tables (exact numbers)

`delta_med` is relative to the final-run reference arm for that row
(`vangja_notransfer`, `vangja_target_only`, `vangja_transfer` respectively).
`beta L2 med/max` is the median/maximum across groups of the annual Fourier
coefficient L2 norm. `amp kW min/med/max` is the appliance annual seasonal
amplitude peak-minus-trough in native kW; `source amp` is the `source` context
group amplitude (degrees C) when present. `#b` counts groups with `c` at a
bound (`1e-6` tolerance). Full precision is in `smart_home_results.json`.

**Origin `2016-04-01` (T1, 260 days):**

| variant | arm | median | mean | delta_med | c_shared | c range | #b | beta L2 med/max | amp kW min/med/max | source amp | fun |
|---|---|---:|---:|---:|---:|---|---:|---|---|---:|---:|
| raw_default | hier_no_transfer | 1.5351764851 | 1.6174474238 | +0.0000000000 | 0.000000 | [0.0000, 0.0000] | 0 | 0.0000/0.0000 | 0.0000/0.0000/0.0000 | 0.00 | 217.10 |
| raw_default | target_only | 1.5352053247 | 1.6176216158 | +0.0000000000 | — | [0.0000, 0.0000] | 0 | 0.0000/0.0000 | 0.0000/0.0000/0.0000 | — | -234.05 |
| raw_default | transfer_hier | 0.8335687077 | 0.8647251361 | +0.0000000000 | 0.189016 | [-0.5464, 0.9988] | 0 | 0.4210/0.4210 | 0.0073/0.0889/0.2001 | 25.42 | -870.57 |
| raw_nonzero_init | hier_no_transfer | 1.8135222216 | 1.7898700871 | +0.2783457365 | 0.994981 | [0.9953, 1.0000] | 1 | 0.2435/0.4206 | 0.0287/0.1576/0.3263 | 25.34 | -874.45 |
| raw_nonzero_init | target_only | 1.9094935834 | 1.8271842930 | +0.3742882587 | — | [0.9978, 1.0000] | 3 | 0.1949/0.2595 | 0.0211/0.1644/0.3255 | — | -283.73 |
| raw_nonzero_init | transfer_hier | 0.8341327794 | 0.8651329757 | +0.0005640717 | 0.180192 | [-0.5462, 0.9988] | 0 | 0.4211/0.4211 | 0.0072/0.0887/0.2000 | 25.42 | -870.57 |
| pow_default | hier_no_transfer | 4.1908610711 | 4.6761143439 | +2.6556845860 | 0.123962 | [-0.3024, 0.7692] | 0 | 0.9718/1.3898 | 0.0130/0.2311/0.8255 | 25.33 | -858.15 |
| pow_default | target_only | 1.5011748613 | 1.7196306405 | -0.0340304634 | — | [-0.2257, 0.2175] | 0 | 0.3913/0.4304 | 0.0129/0.0605/0.1213 | — | -272.89 |
| pow_default | transfer_hier | 0.9638881117 | 0.9523920319 | +0.1303194040 | 0.144474 | [-0.3396, 0.9319] | 0 | 0.4314/0.4434 | 0.0067/0.0679/0.1385 | 25.02 | -798.88 |
| pow_positive_bounds | hier_no_transfer | 6.0351477087 | 5.3252107225 | +4.4999712236 | 0.572722 | [0.5000, 0.6243] | 1 | 0.9306/1.1809 | 0.0795/0.3026/0.6589 | 25.34 | -848.28 |
| pow_positive_bounds | target_only | 3.8477897504 | 3.5426561528 | +2.3125844256 | — | [0.5000, 0.5000] | 4 | 0.6450/0.7267 | 0.0439/0.1821/0.3962 | — | -265.05 |
| pow_positive_bounds | transfer_hier | 2.4812496911 | 2.5245673193 | +1.6476809834 | 0.571305 | [0.5000, 0.9552] | 4 | 0.4280/0.4326 | 0.0264/0.1156/0.1991 | 24.78 | -757.23 |
| pow_nonzero_init | hier_no_transfer | 5.4574063174 | 5.2463451035 | +3.9222298323 | 0.487876 | [0.2298, 0.7567] | 0 | 1.1356/1.8283 | 0.0730/0.3053/0.8478 | 25.30 | -857.55 |
| pow_nonzero_init | target_only | 1.9388847477 | 2.1157063873 | +0.4036794229 | — | [0.1422, 0.3259] | 0 | 0.4773/0.6318 | 0.0129/0.0686/0.2674 | — | -268.84 |
| pow_nonzero_init | transfer_hier | 0.9643400362 | 0.9521337477 | +0.1307713285 | 0.144220 | [-0.3392, 0.9267] | 0 | 0.4315/0.4460 | 0.0067/0.0681/0.1383 | 25.02 | -798.88 |

**Origin `2016-07-01` (T2, 169 days):**

| variant | arm | median | mean | delta_med | c_shared | c range | #b | beta L2 med/max | amp kW min/med/max | source amp | fun |
|---|---|---:|---:|---:|---:|---|---:|---|---|---:|---:|
| raw_default | hier_no_transfer | 0.9418372245 | 0.9328847053 | +0.0000000000 | 0.000000 | [0.0000, 0.0000] | 0 | 0.0000/0.0000 | 0.0000/0.0000/0.0000 | 0.00 | 259.55 |
| raw_default | target_only | 0.9418604682 | 0.9330467445 | +0.0000000000 | — | [0.0000, 0.0000] | 0 | 0.0000/0.0000 | 0.0000/0.0000/0.0000 | — | -203.05 |
| raw_default | transfer_hier | 0.8375210959 | 0.7969759912 | +0.0000000000 | 0.023307 | [-0.8694, 0.9994] | 0 | 0.4218/0.4218 | 0.0290/0.0912/0.1955 | 25.30 | -961.85 |
| raw_nonzero_init | hier_no_transfer | 1.7075102400 | 1.7527665232 | +0.7656730155 | 0.994847 | [1.0000, 1.0000] | 3 | 0.4892/0.7271 | 0.0967/0.2549/0.4184 | 25.33 | -972.28 |
| raw_nonzero_init | target_only | 1.2501308997 | 1.2446494651 | +0.3082704315 | — | [0.9971, 1.0000] | 2 | 0.3783/0.4829 | 0.0659/0.1929/0.3331 | — | -322.24 |
| raw_nonzero_init | transfer_hier | 0.8373651321 | 0.7968130609 | -0.0001559638 | 0.023530 | [-0.8693, 0.9993] | 0 | 0.4218/0.4218 | 0.0290/0.0913/0.1955 | 25.30 | -961.85 |
| pow_default | hier_no_transfer | 5.1190959455 | 5.3927772087 | +4.1772587209 | 0.001608 | [-0.9430, 1.0000] | 1 | 1.4831/1.6153 | 0.1775/0.4872/0.8652 | 25.32 | -960.76 |
| pow_default | target_only | 1.0761967372 | 1.1380828180 | +0.1343362690 | — | [-0.5558, 0.2421] | 0 | 0.4601/0.7422 | 0.0227/0.1025/0.3178 | — | -308.31 |
| pow_default | transfer_hier | 0.8155087914 | 0.8022867911 | -0.0220123045 | 0.066639 | [-0.5133, 0.9424] | 0 | 0.4315/0.4398 | 0.0086/0.0669/0.1182 | 24.82 | -879.42 |
| pow_positive_bounds | hier_no_transfer | 8.2721647012 | 8.7590178802 | +7.3303274767 | 0.870228 | [0.5000, 1.3500] | 1 | 1.3568/1.4502 | 0.2317/0.6736/0.9921 | 25.29 | -944.94 |
| pow_positive_bounds | target_only | 6.1492478468 | 5.9827961021 | +5.2073873786 | — | [0.5000, 1.4996] | 0 | 0.9730/1.2004 | 0.0526/0.3403/0.8370 | — | -295.42 |
| pow_positive_bounds | transfer_hier | 0.9515329196 | 0.9513207713 | +0.1140118237 | 0.637889 | [0.5000, 0.9717] | 4 | 0.4231/0.4266 | 0.0431/0.0843/0.1241 | 25.10 | -688.19 |
| pow_nonzero_init | hier_no_transfer | 8.0220855211 | 8.0874321296 | +7.0802482965 | 0.055059 | [-1.0000, 1.0000] | 4 | 1.4241/1.9357 | 0.2485/0.6670/0.9777 | 25.28 | -956.18 |
| pow_nonzero_init | target_only | 1.2623466159 | 2.4595048598 | +0.3204861477 | — | [0.0966, 0.9992] | 0 | 0.5775/1.0797 | 0.0142/0.1114/0.5608 | — | -296.94 |
| pow_nonzero_init | transfer_hier | 0.8154316878 | 0.8022259538 | -0.0220894081 | 0.073881 | [-0.5134, 0.9433] | 0 | 0.4314/0.4393 | 0.0086/0.0669/0.1182 | 24.81 | -879.44 |

### 4.3 Per-unit forecast detail for `pow_default`

Relative MAE per unit for the proposed `UniformConstant ** annual Fourier`
(`pow_default`) against the collapsed/raw reference (`raw_default`); the full
per-unit table for every variant is in `smart_home_metrics.csv`.

**T1 (`2016-04-01`):**

| arm | series | pow_default | raw_default ref | diff |
|---|---|---:|---:|---:|
| hier_no_transfer | Fridge [kW] | 1.507157 | 1.256795 | +0.250361 |
| hier_no_transfer | Furnace 1 [kW] | 8.860904 | 1.798752 | +7.062152 |
| hier_no_transfer | Furnace 2 [kW] | 6.874566 | 2.142641 | +4.731924 |
| hier_no_transfer | Wine cellar [kW] | 1.461832 | 1.271601 | +0.190230 |
| target_only | Fridge [kW] | 1.110772 | 1.256927 | -0.146155 |
| target_only | Furnace 1 [kW] | 1.687383 | 1.798753 | -0.111370 |
| target_only | Furnace 2 [kW] | 2.765401 | 2.143148 | +0.622252 |
| target_only | Wine cellar [kW] | 1.314966 | 1.271657 | +0.043309 |
| transfer_hier | Fridge [kW] | 1.044529 | 1.031138 | +0.013391 |
| transfer_hier | Furnace 1 [kW] | 0.803459 | 0.853696 | -0.050237 |
| transfer_hier | Furnace 2 [kW] | 1.078332 | 0.813441 | +0.264891 |
| transfer_hier | Wine cellar [kW] | 0.883247 | 0.760626 | +0.122622 |

**T2 (`2016-07-01`):**

| arm | series | pow_default | raw_default ref | diff |
|---|---|---:|---:|---:|
| hier_no_transfer | Fridge [kW] | 4.860869 | 0.829561 | +4.031308 |
| hier_no_transfer | Furnace 1 [kW] | 6.854729 | 0.953940 | +5.900789 |
| hier_no_transfer | Furnace 2 [kW] | 5.377323 | 0.929734 | +4.447588 |
| hier_no_transfer | Wine cellar [kW] | 4.478188 | 1.018303 | +3.459884 |
| target_only | Fridge [kW] | 0.751662 | 0.830076 | -0.078414 |
| target_only | Furnace 1 [kW] | 1.648275 | 0.953838 | +0.694437 |
| target_only | Furnace 2 [kW] | 1.137344 | 0.929883 | +0.207462 |
| target_only | Wine cellar [kW] | 1.015049 | 1.018390 | -0.003341 |
| transfer_hier | Fridge [kW] | 0.632623 | 0.602607 | +0.030016 |
| transfer_hier | Furnace 1 [kW] | 0.799326 | 0.910254 | -0.110928 |
| transfer_hier | Furnace 2 [kW] | 0.831692 | 0.876118 | -0.044426 |
| transfer_hier | Wine cellar [kW] | 0.945506 | 0.798925 | +0.146582 |

### 4.4 Fitted `c`, intercept and level identifiability

Per-group decomposition of the transfer fits (`pow_default` vs `raw_default`).
`level_scaled = intercept + c` for `**` and `intercept` for `*`;
`level_native` is the same scaled level converted with the group's maxabs
scale (`level_scaled * y_scale + y_min`); native amplitudes are kW for
appliances and degrees C for `source`. For `*`, `c` is the seasonal multiplier;
for `**`, `c` is both a multiplier on `1+f` and an additive level contribution.

**T1 transfer per-group decomposition:**

| group | pow c | pow intercept | pow level_scaled | pow level_native | raw c | raw intercept | pow amp native | raw amp native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fridge [kW] | 0.069259 | 0.464767 | 0.534026 | 0.056915 | 0.076711 | 0.535629 | 0.006722 | 0.007269 |
| Furnace 1 [kW] | -0.339604 | 0.624710 | 0.285106 | 0.127257 | -0.346079 | 0.298082 | 0.138450 | 0.137337 |
| Furnace 2 [kW] | -0.307792 | 0.700942 | 0.393150 | 0.161926 | -0.546366 | 0.316209 | 0.115838 | 0.200067 |
| Wine cellar [kW] | 0.369878 | 0.162292 | 0.532170 | 0.031322 | 0.771674 | 0.671605 | 0.019957 | 0.040380 |
| source | 0.931939 | -0.563490 | 0.368448 | 10.548139 | 0.998821 | 0.367425 | 25.017315 | 25.421963 |

**T2 transfer per-group decomposition:**

| group | pow c | pow intercept | pow level_scaled | pow level_native | raw c | raw intercept | pow amp native | raw amp native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fridge [kW] | 0.270483 | 0.344919 | 0.615402 | 0.059106 | 0.364267 | 0.600740 | 0.023404 | 0.030917 |
| Furnace 1 [kW] | -0.513332 | 0.788509 | 0.275177 | 0.070183 | -0.869436 | 0.329829 | 0.118193 | 0.195519 |
| Furnace 2 [kW] | -0.442260 | 0.822219 | 0.379958 | 0.105095 | -0.621566 | 0.406399 | 0.110438 | 0.151540 |
| Wine cellar [kW] | 0.079105 | 0.239896 | 0.319001 | 0.038531 | 0.271873 | 0.294310 | 0.008606 | 0.029011 |
| source | 0.942427 | -0.573699 | 0.368728 | 10.556134 | 0.999386 | 0.367793 | 24.819635 | 25.295391 |

These numbers show the non-identifiability directly:

- In `pow_default` transfer, `c` is mixed-sign across groups
  (`[-0.3396, 0.9319]` T1; `[-0.5133, 0.9424]` T2) and intercepts shift in
  the opposite direction so that `intercept + c` stays in a plausible level
  range. The extreme case is the `source` group: `c=0.931939` with
  `intercept=-0.563490` gives level `0.368448`, whereas raw transfer has
  `c=0.998821`, `intercept=0.367425`. The intercept is not estimating a
  meaningful independent baseline; it is absorbing `c`.
- `pow_default` transfer does differ from raw transfer in seasonal amplitude for
  several appliances (T1 Furnace 2 `0.115838` vs `0.200067` kW; Wine cellar
  `0.019957` vs `0.040380` kW; T2 Furnace 1 `0.118193` vs `0.195519` kW), which
  drives the T1 forecast degradation and the T2 per-unit mix (Furnace 1/2
  improve, Wine cellar/Fridge worsen).
- In `pow_default` hierarchical no-transfer, the partial-pooling coupling across
  the temperature context and the appliance groups produces mixed-sign `c`
  (T1 `[-0.3024, 0.7692]`; T2 `[-0.9430, 1.0000]`) and even negative total
  levels for T2 Fridge (`-0.0272` scaled) and Wine cellar (`-0.4205` scaled);
  this produces the catastrophic no-transfer medians `4.19` T1 / `5.12` T2 and
  large inflated seasonal amplitudes (`0.8255`/`0.8652` kW max).
- `raw_default` transfer is not collapsed because the transferred annual
  `beta` is a nonzero `Deterministic` from the context posterior; the raw
  product gradient with respect to `c` is non-zero there. Its own sign/scale
  gauge still appears in mixed-sign `c` across groups (`-0.546` to `0.999` T1;
  `-0.869` to `0.999` T2), and in phase 8 nonzero-init no-transfer fits where
  `|c|` sits at the `±1` boundary.

### 4.5 Bounds `[-1,1]` versus `[0.5,1.5]` for `**`

`pow_positive_bounds` is substantially worse in every arm and origin:
T1 medians `6.0351477087` (hier), `3.8477897504` (target-only),
`2.4812496911` (transfer); T2 medians `8.2721647012`, `6.1492478468`,
`0.9515329196`. In T1 target-only all four appliance `c` values are pinned at
the lower bound `0.5`; in T1 and T2 transfer all four appliance groups sit at
`c≈0.5` (e.g. T2 Furnace 1, previously `-0.5133`, is forced to `+0.5`, while
the T2 target-only solution that was mixed-sign `[-0.5558, 0.2421]` is pushed
against the bounds).
The reason follows from the algebra: with `maxabs` scaling, typical scaled
levels are well below `1`, while `c≥0.5` plus the `FlatTrend` intercept prior
centred at `0.5` forces `intercept+c` too high unless the intercept is driven
far negative (T2 transfer intercepts `-0.275` to `+0.093` for appliances; T1
source intercept `-0.5867`). The `+c` level term is redundant with the flat
intercept, and imposing a positive bound on the redundant term does not remove
the gauge ridge; it merely clips `c` and distorts the level. A positive
identity-centred bound is therefore **not** a viable fix for the selected
target template under `maxabs`/individual scaling.

### 4.6 Does either formulation give a defensible pure hierarchical model?

**No.**

- `pow_default` hierarchical no-transfer is far worse than target-only on both
  origins: T1 `4.1908610711` vs `1.5011748613` (`+2.6896862098` median
  difference); T2 `5.1190959455` vs `1.0761967372` (`+4.0428992083`). It also
  worse than the collapsed raw-product hierarchical reference
  (`+2.6556845860` T1 / `+4.1772587209` T2).
- `raw_nonzero_init` (initialization fix for `*`) gives T1 hierarchical
  `1.8135222216` vs target-only `1.9094935834` (hierarchical slightly better by
  `0.0959713618`), but T2 hierarchical `1.7075102400` vs target-only
  `1.2501308997` (hierarchical worse by `0.4573793403`). There is no consistent
  horizon win, and both are far worse than transfer (`0.8341`/`0.8374`).
- The apparent small T1 gain of `pow_default` target-only over collapsed raw
  target-only (`1.5011748613` vs `1.5352053247`, `-0.0340304634`) is the only
  improvement in the no-transfer table; T2 is worse (`1.0761967372` vs
  `0.9418604682`, `+0.1343362690`), and the aggregate means are worse
  (`+0.1020090247` T1, `+0.2050360735` T2). It is not a defensible hierarchical
  model.

### 4.7 Does transfer remain sensible?

Yes. The transfer arm remains dramatically better than no-transfer and
target-only for every variant and both origins (e.g. `pow_default` transfer
`0.9638881117` T1 / `0.8155087914` T2 vs `pow_default` hier-no-transfer
`4.1908610711` / `5.1190959455` and target-only `1.5011748613` /
`1.0761967372`; `raw_nonzero_init` transfer `0.8341327794` /
`0.8373651321`). Transfer is still the mechanism that makes the smart-home
target fits useful. However, `**` is not an improvement over the selected raw
transfer: `pow_default` transfer worsens T1 median by `+0.1303194040` and T1
mean by `+0.0876668958`, improves T2 median by `-0.0220123045` but slightly
worsens T2 mean by `+0.0053107999`; `pow_nonzero_init` transfer is essentially
the same (`0.9643400362` / `0.8154316878`). Switching operator for the transfer
arm is therefore not supported by these development results.

---

## 5. Initialization fix versus formulation change

The experiments separate three distinct effects:

1. **Default initialization of raw `*`** causes the exact zero-gradient saddle
   in no-transfer and target-only fits (`raw_default`: `c=beta=0`, amplitude
   `0`; reproduced to `2.22e-16`). This was the phase 8 finding; phase 9
   reconfirms it in a single artifact.
2. **Non-zero initialization of raw `*`** escapes the saddle but cannot fix the
   formulation: it converges to boundary `|c|≈1` and sign/scale-degenerate
   solutions, with no consistent hierarchical win over target-only
   (`raw_nonzero_init`: `1.8135`/`1.7075` hier, `1.9095`/`1.2501` target-only,
   `0.8341`/`0.8374` transfer). Synthetic raw nonzero-init and multistart show
   exact sign-mirrored solutions and poor reconstruction (`RMSE 1.12964`,
   wrong-sign trend) despite escaping the saddle.
3. **`**` identity composition** removes the zero-gradient saddle (because
   `∂/∂c` of `c*(1+f)` is `1` at `f=0`, not `0`), and works cleanly when
   composed directly with a trend (`LinearTrend ** Fourier`: recovers trend and
   beta; synthetic RMSE `0.05022` vs additive `0.05365`). But in the selected
   smart-home template `FlatTrend + c*(1+f)`, the additive intercept restores
   the exact scale/sign gauge and introduces level redundancy. Consequently
   `**` does not improve the transfer arm consistently, destroys the
   hierarchical no-transfer arm, and positive bounds cannot repair it.

For the current template, an initialization fix for `*` (the phase 8
deterministic interior start, or an equivalent name-keyed initializer) is a
separate, narrower change than replacing `*` with `**`; it should not be
conflated with a claim that `**` is the better compositional model.

---

## 6. Limitations

- Development-only, retrospective smart-home showcase (four appliances, two
  origins, one seed, MAP point estimates only). No posterior, Hessian,
  profile-likelihood or NUTS identifiability study was run; the level/gauge
  diagnosis is structural, supported by fitted parameter patterns and exact
  synthetic gauge equivalence, not by a formal rank/eigenvalue calculation.
- The synthetic scenarios are one linear trend plus one annual order-2 Fourier
  pattern with Gaussian noise and no transfer; the synthetic Uniform mirror
  uses a single series and no weekly component. They establish the algebra and
  mechanism, not benchmark performance.
- The smart-home context trace/t_scale were read from the existing final-loop
  artifacts rather than refitted; contract compatibility with the selected
  design was preserved. The comparison is diagnostic and not a new selected
  design.
- `pow_positive_bounds` tests one positive interval (`[0.5,1.5]`); other
  positive intervals might behave differently, though the level-redundancy
  argument applies generally to `FlatTrend + c*(1+f)` under `maxabs` scaling.
- The phase 8 name-keyed initialization helper is a controlled diagnostic
  monkeypatch in these scripts; no package code or tests were changed. The
  package's `_get_initval` RV-object-keying behaviour observed here is
  version-specific and should be revalidated if the package initialisation
  plumbing changes.
- No result here is confirmation evidence; smart-home remains a development
  showcase.

---

## 7. Recommendation

1. **Do not replace `*` with `**` in the selected smart-home target template.**
   It does not produce a defensible pure hierarchical or target-only model, it
   worsens the primary T1 transfer median by `+0.1303` (and T1 mean by
   `+0.0877`), and its T2 median gain (`-0.0220`) comes with a slightly worse
   T2 mean (`+0.0053`). Keep the design and active loop artifacts unchanged.
2. **Treat initialization and operator semantics as separate issues.** For
   papers/comparators that use the current raw-product template, report the
   zero-gradient collapse and either (a) use a deterministic nonzero interior
   `UniformConstant` initialization (phase 8/phase 9 `raw_nonzero_init`, which
   breaks the saddle but not the gauge) or (b) clearly label collapsed
   no-transfer/target-only fits as optimization artifacts rather than model
   evidence. Do not claim that `**` resolves the modelling problem.
3. **If multiplicative identity is wanted in a future design, avoid the
   `FlatTrend + UniformConstant ** Fourier` composition.** Use the identity
   operator directly with a base trend (`trend ** Fourier`, as in the synthetic
   recovery) or remove/fix the redundant intercept and the `+c` level (e.g. a
   multiplicative base without a separate additive flat intercept, and a scale
   constraint compatible with scaled target levels). A positive `[0.5,1.5]`
   bound on `c` is incompatible with the current `maxabs` scaling plus
   `FlatTrend(intercept_mean=0.5, intercept_sd=0.1)` prior; any future
   identity-product design needs an explicit scale/identifiability check before
   being proposed.
4. **Retain transfer as the meaningful mechanism** and continue to report it
   separately from no-transfer/target-only comparators; these phase 9 results
   do not justify changing the selected design, paper, or active artifacts.

---

## 8. Option 1 implementation in Vangja

The anchored/shared-scale option is implemented in `UniformConstant` as an
explicit opt-in API (selected smart-home design and active paper artifacts
remain unchanged):

```python
UniformConstant(
    lower=-2,
    upper=2,
    pool_type="partial",
    shrinkage_strength=1,
    shared_anchor=1.0,
)
```

When `shared_anchor` is supplied:

- `uc_{idx} - c_shared` is a deterministic reference fixed to the nonzero
  anchor (default `1.0` in examples), breaking the global scale/sign gauge with
  a free `FourierSeasonality` shape;
- group deviations are centered around that anchor
  (`c_offset - mean(c_offset)`) and scaled hierarchically, so groups can learn
  different signed amplitudes around the shared reference while the shared
  reference cannot drift with all groups;
- group multipliers remain clipped to `[lower, upper]`; choose bounds that
  include the anchor and the desired per-group amplitude/sign range;
- free `Uniform` variables receive deterministic nonzero interior starts
  (`[-1, 1] -> 0.5`; `[0.5, 1.5] -> 1.0`; `initial_value` overrides), so raw
  `*` compositions no longer sit at the zero-product saddle;
- the operator remains raw `*`, so `FlatTrend + UniformConstant * Fourier`
  never adds the `**` identity term `+c` to the intercept.

Validation: `shared_anchor` requires `pool_type="partial"`, cannot be combined
with `tune_method`, must be finite/nonzero and within `[lower, upper]`. Tests:
`tests/test_uniform_constant_anchor.py`. This is an opt-in code change; revert
by removing the option/initializer patch and leaving the existing component
behaviour unchanged.
