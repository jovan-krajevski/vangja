# Upstream TimeSeers review: `UniformConstant × Fourier` saddle, scale, and sign

**Status: documentation-only review for smart-home development phase 10.**
No package code, smart-home design, active run artifacts, paper, or other
datasets were modified; this note is the only new file and nothing was
committed or pushed. Network access was used only to clone the public upstream
repository into `/home/jovan/tmp/timeseers-review-20261227T225938Z` and to read
GitHub metadata/issues; commands used `TMPDIR=/home/jovan/tmp/vangja-run-tmp`.

## 0. Repository identity and scope

| item | value |
|---|---|
| Repository | <https://github.com/MBrouns/timeseers> |
| Reviewed commit (default branch `master`) | `6ca325a56e8f671d58965c6255f818ef133dc498` |
| Commit timestamp | `2021-11-12T09:05:41+01:00` (`fix trailing whitespace`) |
| Licence | MIT (`LICENSE:1-3`, copyright 2021 Matthijs Brouns; GitHub API `license.spdx_id = "mit"`) |
| Access date (UTC) | 2026-12-27 |
| Runtime era | PyMC3 (`src/timeseers/timeseries_model.py:2`, `setup.py:5,23`) |

All `path:line` citations refer to commit
`6ca325a56e8f671d58965c6255f818ef133dc498`; the corresponding permalink is
`https://github.com/MBrouns/timeseers/blob/6ca325a56e8f671d58965c6255f818ef133dc498/<path>#L<line>`.
For completeness I also fetched the full master history (60 commits on
`master`; 96 commits across all fetched refs), both non-default branches
(`hierarchical-linear-trend`, `predictions`), and all 16 available PR heads
(`refs/pull/*/head`) and searched them for `UniformConstant`. No occurrence exists in any of those trees or in the commit
history. GitHub issue search at access date returned 0 results for
`repo:MBrouns/timeseers UniformConstant`.

**Scope:** default branch `master` at the commit above is treated as upstream
TimeSeers. Unmerged branches/PRs were only symbol-searched, not semantically
reviewed. This is a static review: TimeSeers tests were not run and no
empirical reproduction was attempted (see [Limitations](#8-limitations-of-this-review)).

## 1. Bottom line

**Verdict: partially right.** TimeSeers structurally avoids the *raw-product*
zero-gradient saddle and raw scale/sign gauge because it contains no
`UniformConstant` class and no raw-product operator: its only multiplication
operator is the Prophet-style identity product `left * (1 + right)`. Its
closest component is `Constant`, with `Uniform` priors defaulting to
`[0, 1]`. A literal Vangja-style `UniformConstant * FourierSeasonality`
(`c · f(t)`) therefore cannot be written in upstream TimeSeers.

However, TimeSeers does **not** explicitly solve the general identification
problem. It has no anchor, centring, scale/sign constraint, generator-dependent
reparameterisation, MAP path, or nonzero initialisation for `Constant` or
`FourierSeasonality`; it relies on PyMC3 MCMC defaults (`jitter+adapt_diag`).
Its closest composition is `c · (1 + f(t)) = c + c·f(t)`, which shifts the
baseline by `c` and scales the seasonal deviation by `c`; with default
`c ∈ [0, 1]` it cannot reverse seasonal direction at all. When that identity
product is combined additively with an intercept-bearing trend (as in upstream
issue #10), the level/scale gauge reappears exactly. The partial-pooling
`Constant` branch makes `c` an unbounded deterministic `mu_c + offset_c` (and
does not allocate a group shape), with no tests covering `Constant` or any
multiplicative composition.

## 2. How TimeSeers composes components

### 2.1 Operator semantics

`TimeSeriesModel` defines only two composition operators
(`src/timeseers/timeseries_model.py:71-75`):

```python
def __add__(self, other):
    return AdditiveTimeSeries(self, other)

def __mul__(self, other):
    return MultiplicativeTimeSeries(self, other)
```

There is no `__pow__` (repository grep for `__pow__` in `src/`, `tests/`, and
`readme.md` returns no matches). The two combined
classes evaluate as follows:

- Additive: `left.definition(...) + right.definition(...)`
  (`src/timeseers/timeseries_model.py:87-90`).
- Multiplicative: `left.definition(...) * (1 + right.definition(...))`
  (`src/timeseers/timeseries_model.py:112-115`); its plotting counterpart is
  `left + (left * right)` (`src/timeseers/timeseries_model.py:117-120`).

So TimeSeers `a * b` is the analogue of Vangja's `a ** b` identity product,
**not** Vangja's raw `a * b` product (compare `src/vangja/time_series.py:2203-2219,2376-2434,2437-2483`
and `docs/MULTIPLICATIVE_MODEL_COLLAPSE.md:31-41`). There is no raw-product
operator in upstream TimeSeers.

The README documents additive composition using two `FourierSeasonality`
terms (`readme.md:22-28`) and a multiplicative-seasonality example using
`LinearTrend(n_changepoints=10) * FourierSeasonality(...)`
(`readme.md:30-43`). Its sampled NUTS output lists `beta, m, delta, k`
(`readme.md:46-50`).

### 2.2 `Constant`: TimeSeers' nearest analogue to `UniformConstant`

There is no `UniformConstant` class; `src/timeseers/__init__.py:7,10-11`
exports `Constant`. Its constructor and definition are
(`src/timeseers/constant.py:7-29`):

```python
class Constant(TimeSeriesModel):
    def __init__(self, name: str = None, lower=0, upper=1,
                 pool_cols=None, pool_type='complete'):
        ...
        self.lower = lower
        self.upper = upper
        ...
    def definition(self, model, X, scale_factor):
        ...
        with model:
            if self.pool_type == "partial":
                mu_c = pm.Uniform(self._param_name('mu_c'),
                                  lower=self.lower, upper=self.upper)
                offset_c = pm.Normal(self._param_name('offset_c'),
                                     mu=0, sigma=1)
                c = pm.Deterministic(self._param_name('c'),
                                     mu_c + offset_c)
            else:
                c = pm.Uniform(self._param_name('c'), lower=self.lower,
                               upper=self.upper, shape=n_groups)
        return c[group]
```

Key points, each cited to that block:

- Default bounds are positive `[0, 1]`
  (`src/timeseers/constant.py:8,11-12`). Users may supply any `lower < upper`
  interval, including one containing zero; there is no validation of the
  interval beyond attribute assignment (`src/timeseers/constant.py:11-15`).
- Complete/default pooling uses a single `pm.Uniform` with `shape=n_groups`
  and a strict interior under PyMC3's transformed interval
  (`src/timeseers/constant.py:27,29`). This gives a positive default scale and
  orientation, but no explicit zero-avoiding `testval`.
- Partial pooling defines scalar `mu_c` and scalar `offset_c` without a
  `shape=n_groups`, then computes `c = mu_c + offset_c` deterministically
  (`src/timeseers/constant.py:23-25`) and returns `c[group]`
  (`src/timeseers/constant.py:29`). Unlike the seasonality/trend partial
  branches, no group dimension is allocated, and the deterministic `c` is not
  clipped to `[lower, upper]`. It can therefore cross zero or leave the
  declared interval. No test references `Constant` anywhere in `tests/`
  (repository grep; see also §3.4).

### 2.3 `FourierSeasonality`: basis, pooling, sign, and scale

The basis contains only cosine/sine harmonics, with no constant column
(`src/timeseers/fourier_seasonality.py:26-29`):

```python
@staticmethod
def _X_t(t, p=365.25, n=10):
    x = 2 * np.pi * (np.arange(n) + 1) * t[:, None] / p
    return np.concatenate((np.cos(x), np.sin(x)), axis=1)
```

Its parameters (`src/timeseers/fourier_seasonality.py:9-24,31-55`) are:

- Defaults: `n=10` harmonics, `period=365.25 days`,
  `shrinkage_strength=100`, `pool_type='complete'`
  (`src/timeseers/fourier_seasonality.py:9-17`).
- Partial pooling: `mu_beta ~ Normal(0, 1)` per coefficient,
  `sigma_beta ~ HalfNormal(0.1)` per coefficient,
  `offset_beta ~ Normal(0, 1 / shrinkage_strength)` with shape
  `(n_groups, 2n)`, and
  `beta = Deterministic(mu_beta + offset_beta * sigma_beta)`
  (`src/timeseers/fourier_seasonality.py:38-49`).
- Non-partial pooling: `beta ~ Normal(0, 1)` with shape
  `(n_groups, 2n)` (`src/timeseers/fourier_seasonality.py:50-51`).
- Seasonality is `sum(_X_t(t, p_, n) * beta[group], axis=1)`
  (`src/timeseers/fourier_seasonality.py:53-55`), evaluated in `_predict`
  with the same matrix product (`src/timeseers/fourier_seasonality.py:57-58`).

There is no positivity constraint, sign anchor, norm/amplitude bound, or
shared-reference anchor on `beta` or `mu_beta`; `beta` is symmetric around
zero in both branches. There is no centring constraint that fixes one
coefficient/group as a reference; the only "anchor" is the implicit identity
`1` in the multiplicative operator itself. `RBFSeasonality` uses the same
partial/non-partial `beta` pooling pattern (`src/timeseers/rbf_seasonality.py:52-63`)
with no anchor either.

### 2.4 Trend and hierarchical trend

`LinearTrend` (`src/timeseers/linear_trend.py:20-51`) has no multiplier or
scale anchor:

- Partial pooling: `sigma_k ~ HalfCauchy(growth_prior_scale)`,
  `offset_k ~ Normal(0, 1)`, `k = Deterministic(offset_k * sigma_k)`;
  `sigma_delta ~ HalfCauchy(changepoints_prior_scale)`,
  `offset_delta ~ Laplace(0, 1)`,
  `delta = Deterministic(offset_delta * sigma_delta)`
  (`src/timeseers/linear_trend.py:28-35`).
- Non-partial: `delta ~ Laplace(0, changepoints_prior_scale)`,
  `k ~ Normal(0, growth_prior_scale)` (`src/timeseers/linear_trend.py:37-41`).
- `m ~ Normal(0, 5)` is shared across the branch (`src/timeseers/linear_trend.py:43`)
  and gives the trend a free additive level/intercept. The formula is
  `g = (k + sum(A * delta)) * t + (m + sum(A * gamma))` with
  `gamma = -s * delta` (`src/timeseers/linear_trend.py:45-51`).

Thus `LinearTrend * FourierSeasonality` from the README
(`readme.md:40-41`) is `g(t) · (1 + f(t))`: the trend carries the baseline and
the seasonal modifier is anchored at identity `1`. Conversely, upstream issue
#10's sketch `LinearTrend() + Constant * FourierSeasonality()`
([issue #10](https://github.com/MBrouns/timeseers/issues/10), opened
2020-01-24, still open, 0 comments) is
`g(t) + c + c·f(t)`, which creates an additive intercept `m` plus an extra
level `c` (the same structural problem analysed for Vangja's
`FlatTrend + UniformConstant ** Fourier` in
`docs/MULTIPLICATIVE_MODEL_COLLAPSE.md:140-190`).

### 2.5 Historical/issue notes on multiplicative constants

- No `UniformConstant` appears anywhere in the reviewed tree, history, branches,
  or PR refs, and GitHub issue search has 0 hits.
- [Issue #15](https://github.com/MBrouns/timeseers/issues/15) ("Settle on the
  API for hierarchical models", closed 2020) contains an early API sketch by a
  commenter using `Constant(range=[-1, 1], group='subject', shared='none')`
  alongside `FourierSeasonality`, and annotates a longer additive-plus-
  multiplicative alternative with `# Cannibalism in this option`. The final
  API uses `lower`/`upper`/`pool_cols`/`pool_type`
  (`src/timeseers/constant.py:8-15,17-29`), not `range`/`group`/`shared`, and
  no code or test followed that sketch.
- [Issue #10](https://github.com/MBrouns/timeseers/issues/10) is the only other
  relevant issue found by searching titles/bodies for constant/multiplicative/
  zero/sign/identifiability terms. Neither issue mentions `UniformConstant` or
  discusses identifiability, zero initialisation, or a scale/sign gauge.

Vangja's existing docs attribute `UniformConstant(-1, 1)` to timeseers
(`docs/source/notebooks/06_hierarchical_caveats.ipynb:11,487,608,651,1259`).
On the reviewed upstream commit that attribution is not literal upstream API:
the corresponding upstream class is `Constant`, its default interval is
`[0, 1]`, and its multiplication semantics are identity multiplication rather
than raw multiplication. Treat the attribution as informal provenance for the
modelling idea, not as an upstream implementation.

## 3. Inference, initialisation, hierarchy, and tests

### 3.1 Fit path: scaling, priors, sampler

`TimeSeriesModel.fit` (`src/timeseers/timeseries_model.py:10-30`) does the
following:

1. Validates a monotonically increasing index
   (`src/timeseers/timeseries_model.py:11-12`).
2. Fits `MinMaxScaler` to non-category `X` columns and `StdScaler` to `y`, then
   transforms both (`src/timeseers/timeseries_model.py:14-19`; scalers at
   `src/timeseers/utils.py:22-47,71-87`).
3. Builds one `pm.Model`, calls the composed `definition`
   (`src/timeseers/timeseries_model.py:20-25`), uses Gaussian likelihood with
   `sigma ~ HalfCauchy(0.5)` by default (`src/timeseers/timeseries_model.py:26-29`;
   `src/timeseers/likelihood.py:12-19`).
4. Calls `pm.sample(**sample_kwargs)` directly
   (`src/timeseers/timeseries_model.py:30`).

There is **no MAP, ADVI, or VI path** in the repository (`find_MAP`, `advi`,
`svgd` do not appear in `src/`, `tests/`, or `readme.md`). Sampling kwargs are
forwarded to PyMC3; the README output shows default NUTS with
`jitter+adapt_diag` (`readme.md:19,46-50`). There is no transfer-learning
logic (`idata`, posterior-moment priors, `prior_from_idata`, `tune_method` do
not appear); all priors are hardcoded per component. Thus the MAP-specific
zero-initialisation saddle in Vangja (`docs/MULTIPLICATIVE_MODEL_COLLAPSE.md:84-110`;
`src/vangja/components/uniform_constant.py:475-508`) has no direct analogue in
TimeSeers' default MCMC path, but TimeSeers also has no explicit
initialisation or zero-avoidance machinery of its own.

### 3.2 Initialisation/identifiability handling

- No explicit `testval` is set for `Constant` (`src/timeseers/constant.py:23-27`)
  or `FourierSeasonality` (`src/timeseers/fourier_seasonality.py:38-51`).
- The only explicit nonzero `testval` in the repository is in
  `LogisticGrowth` for growth rate `k`:
  `k = pm.Normal(..., shape=n_groups, testval=np.ones(n_groups))`
  (`src/timeseers/logistic_growth.py:68-69`). It is not applied to any
  multiplicative factor or seasonality coefficient.
- No custom init helper, no `find_MAP` init injection (unlike Vangja
  `_get_initval` at `src/vangja/components/uniform_constant.py:475-508`), no
  anchor/fixed reference, no mean-centring of hierarchical offsets, and no
  prior reparameterisation for scale or sign.
- The only scale convention is the default positive `Constant` bounds
  `[0, 1]` (`src/timeseers/constant.py:8`) and the default `StdScaler` on
  `y` (`src/timeseers/timeseries_model.py:10`; `src/timeseers/utils.py:71-87`).

### 3.3 What hierarchy? What does it do to the UniformConstant issue?

- Hierarchical seasonality is implemented only through hierarchical priors on
  `beta` (`src/timeseers/fourier_seasonality.py:38-49`; analogous
  `src/timeseers/rbf_seasonality.py:52-63`). The shared mean `mu_beta` is free
  `Normal(0, 1)`, and group offsets are free `Normal(0, 1/shrinkage_strength)`
  scaled by `sigma_beta`; there is no constraint fixing a reference group or
  the shared mean at a nonzero value.
- Hierarchical trend uses free zero-centred offsets times scale priors
  (`src/timeseers/linear_trend.py:28-35`), plus a free per-group/intercept
  `m` (`src/timeseers/linear_trend.py:43`).
- `Constant` partial pooling has a shared `mu_c` plus scalar `offset_c`
  (`src/timeseers/constant.py:23-25`) and no `shape=n_groups`, no bounds
  clipping, and no `testval`; it does not implement an anchored hierarchical
  multiplier.

### 3.4 Test coverage

- `tests/test_ast.py` and `tests/test_timeseries_model.py` are empty (0 lines
  each): there are no tests for operator/composition semantics or the fit path.
- There are no tests for `Constant` anywhere (grep across `tests/`).
- There are no tests for multiplicative composition, `jitter+adapt_diag`
  initialisation, MAP/initialisation behaviour, or hierarchical partial
  pooling of `Constant`/`FourierSeasonality`.
- The four component tests are single-series MCMC recovery checks with
  `draws=10000` (seasonality) or defaults (trend/logistic): additive
  `FourierSeasonality` with `IdentityScaler`
  (`tests/test_fourier_seasonality.py:6-14`), `LinearTrend`
  (`tests/test_linear_trend.py:5-13`), `LogisticGrowth`
  (`tests/test_logistic_growth.py:6-11`), and `RBFSeasonality`
  (`tests/test_rbf_seasonality.py:8-14`), plus scaler property tests
  (`tests/test_utils.py:10-72`).

## 4. What exactly happens to scale and sign?

Write `c` for `Constant` and `f(t) = x(t)·β` for `FourierSeasonality`
(`src/timeseers/fourier_seasonality.py:26-29,53-55`).

### 4.1 TimeSeers identity composition

TimeSeers always evaluates multiplication as (`src/timeseers/timeseries_model.py:112-115`):

```text
a * b  =  a(t) · (1 + b(t))
```

Therefore the two possible orders involving `Constant` and `Fourier` are:

```text
Constant * Fourier  =  c · (1 + f(t))  =  c + c·f(t)
Fourier * Constant  =  f(t) · (1 + c)  =  (1 + c)·f(t)
```

Neither is the raw Vangja product `c·f(t)`.

**Zero-product saddle.** For the raw product `c·f(t) = c·(x·β)`, at
`c=0, β=0` the likelihood gradients are

```text
∂L/∂c ∝ Σ r_t (x_t·β) = 0,    ∂L/∂β ∝ Σ r_t c x_t = 0,
```

the exact saddle documented in `docs/MULTIPLICATIVE_MODEL_COLLAPSE.md:84-110`.
TimeSeers cannot express that raw product; in `c·(1+f)` the derivative with
respect to `c` at `f=0` is `1` (non-zero), and the derivative with respect to
`β` is `c·x_t` (non-zero whenever `c ≠ 0`). So TimeSeers structurally avoids
that particular saddle. It does so through the identity composition, not
through an initialisation or anchor argument.

**Scale/sign gauge.** For `c·(1+f)` alone over a full-period zero-constant
Fourier basis, a raw multiplicative gauge `(c, β) → (λc, β/λ)` does not leave
the model invariant because the constant term changes from `c` to `λc`; for
`f` with zero mean the constant part fixes `λ=1`, and sign reversal requires
`c → -c` (which changes the constant baseline). The default `Constant` bounds
`[0, 1]` (`src/timeseers/constant.py:8`) additionally exclude negative `c` in
the complete case, so default TimeSeers cannot flip seasonal direction at all;
a signed multiplier requires the user to pass a zero-containing interval such
as `[-1, 1]`, which receives no special handling.

Two caveats restore the issue:

1. **Additive intercept.** If `c·(1+f)` is added to any component with a free
   intercept (e.g. `LinearTrend`'s `m`, `src/timeseers/linear_trend.py:43`),
   the model is `g(t) + c + c f(t)`. For any `λ ≠ 0`,
   `(g_m, c, β) → (g_m + c(1−λ), λc, β/λ)` leaves the fit unchanged, with
   `g_m` the trend intercept. This is exactly the level-redundancy/gauge
   problem of Vangja's `FlatTrend + UniformConstant ** Fourier`
   (`docs/MULTIPLICATIVE_MODEL_COLLAPSE.md:140-190`). Upstream issue #10
   proposes this composition; TimeSeers neither tests nor addresses it.
2. **Bounds and partial pooling.** The positive default is only a default.
   Complete/individual `Constant` accepts arbitrary `lower`/`upper`
   (`src/timeseers/constant.py:8,11-12,27`), and partial pooling makes `c`
   deterministic `mu_c + offset_c` without clipping or a group shape
   (`src/timeseers/constant.py:23-25,29`), so `c` can be zero or of either
   sign even when `mu_c` is bounded. There is no anchor or nonzero start for
   these cases. On finite/non-period windows the empirical Fourier columns also
   need not have exactly zero sample mean, weakening the separation between the
   constant term and the seasonal basis; no diagnostic or test checks this.

## 5. Comparison with Vangja's anchored implementation and takeaways

Vangja currently has both raw and identity operators
(`src/vangja/time_series.py:2203-2219,2376-2483`), and its `UniformConstant`
adds an explicit `shared_anchor` for partial pooling plus deterministic nonzero
interior starts for free `Uniform` variables
(`src/vangja/components/uniform_constant.py:48-64,92-160,271-333,460-508`; tests in
`tests/test_uniform_constant_anchor.py`). TimeSeers offers these things:

1. **Operator-level avoidance as the default.** TimeSeers exposes only
   `left * (1 + right)`; there is no raw-product API to accidentally saddle.
   For Vangja, this is an argument for treating identity composition as the
   default/safe multiplicative form and requiring an explicit anchor/start for
   raw `UniformConstant * FourierSeasonality`, rather than assuming raw `*`
   is harmless.
2. **Positive orientation as a prior default.** TimeSeers' `Constant` defaults
   to `[0, 1]` (`src/timeseers/constant.py:8`), which fixes a positive scale
   convention for complete pooling. In Vangja's anchored alternative, a
   positive default/fixed shared anchor plus signed group deviations
   (`src/vangja/components/uniform_constant.py:271-333`) provides the same
   orientation while still allowing opposite group directions; TimeSeers does
   not allow signed deviations around a fixed anchor.
3. **Shared mean + group offsets is the right hierarchical skeleton, but must
   be anchored and centred.** TimeSeers' partial `Constant` idea
   (`mu_c + offset_c`, `src/timeseers/constant.py:23-25`) and partial Fourier
   `mu_beta + offset_beta * sigma_beta`
   (`src/timeseers/fourier_seasonality.py:38-49`) resemble a shared reference
   plus deviations, but the shared reference is free and offsets are not
   centred; the `Constant` branch is scalar/unbounded. Vangja's deterministic
   `c_shared` and mean-centred `c_offset` (`src/vangja/components/uniform_constant.py:271-331`)
   are the explicit fixes TimeSeers lacks.
4. **MCMC-only reliance is not a substitute for deterministic initialisation.**
   TimeSeers has no MAP/ADVI and relies on PyMC3's `jitter+adapt_diag`
   (`readme.md:19,46-50`), with no explicit zero-avoiding `testval` for
   `Constant`/`Fourier`; its only explicit nonzero `testval` is
   `LogisticGrowth.k` (`src/timeseers/logistic_growth.py:69`). This supports
   keeping Vangja's deterministic interior starts for MAPx
   (`src/vangja/components/uniform_constant.py:460-508`) rather than relying
   on sampler jitter.
5. **Do not copy the partial Constant implementation details.** Its missing
   group dimension, unbounded deterministic `c`, and complete absence of tests
   (`src/timeseers/constant.py:23-29`; §3.4) are defects, not model-design
   lessons; Vangja's bound validation, clipping, centring, and anchor tests are
   stronger.

## 6. Draft research-gap statement (for later paper discussion)

> **Upstream TimeSeers does not provide an anchored raw multiplicative
> constant-times-seasonality component.** At commit
> `6ca325a56e8f671d58965c6255f818ef133dc498` (MIT; default branch `master`,
> accessed 2026-12-27), TimeSeers exposes `Constant` (a `Uniform` component
> defaulting to `[0, 1]`) and `FourierSeasonality`, but no `UniformConstant`
> component; a repository-wide search of the reviewed tree, full 60-commit
> `master` history (96 commits across all fetched refs), branches, and PR heads
> finds no `UniformConstant`. Its multiplication
> operator is always the identity composition
> `left · (1 + right)` (`src/timeseers/timeseries_model.py:106-115`), so the
> raw zero-gradient saddle of `c·f(t)` is avoided structurally rather than by
> initialisation or identifiability machinery. TimeSeers contains no scale/
> sign anchor, centring constraint, nonzero initialisation convention for
> `Constant`/`FourierSeasonality`, MAP/ADVI path, or transfer-learning logic;
> its partial `Constant` is an unbounded, group-unsized deterministic sum
> (`src/timeseers/constant.py:23-29`), and none of its tests cover `Constant`
> or multiplicative composition. Where the identity product is added to an
> intercept-bearing trend (as in the upstream issue #10 sketch
> `LinearTrend + Constant * FourierSeasonality`), the same level-redundancy and
> exact scale/sign gauge as Vangja's `FlatTrend + UniformConstant ** Fourier`
> reappears. The anchored raw-product implementation and its
> initialisation/identification tests therefore remain a gap relative to
> upstream TimeSeers, not a reimplementation of an upstream solution.

**Caveats for that statement.** The claim is bounded to upstream
`MBrouns/timeseers` default branch at the cited commit and access date;
unmerged PR heads and non-default branches were symbol-searched only, so a
fork/external derivative could differ. The existing Vangja notebook wording
attributing `UniformConstant(-1, 1)` to timeseers
(`docs/source/notebooks/06_hierarchical_caveats.ipynb:11,487,1259`) is not
supported literally by that upstream commit; early GitHub issue sketches
(#10, #15) show related ideas but no implementation. TimeSeers is a PyMC3-era
project (latest reviewed commit 2021), and this review did not run its tests or
reproduce any fit.

## 7. What this review does and does not establish

Established by static inspection (all citations above):

- Upstream TimeSeers has no `UniformConstant`, no raw multiplication operator,
  and no `**` operator; `*` is identity `left * (1 + right)`.
- `Constant` defaults to positive `[0, 1]`, has unbounded deterministically
  summed partial pooling with no group `shape`, and has no tests.
- `FourierSeasonality` has symmetric `Normal(0, 1)` priors and free
  hierarchical means/offsets, with no anchor, sign constraint, or nonzero start.
- `fit` uses PyMC3 MCMC (`pm.sample`) only, no MAP/ADVI/transfer, with default
  `jitter+adapt_diag`; the only explicit `testval` is `LogisticGrowth.k`.
- Literal `UniformConstant * FourierSeasonality` cannot be expressed in
  upstream TimeSeers; identity semantics avoid the raw-product saddle, but the
  additive-intercept scale/sign gauge and zero-crossing exposures remain.

Not established (not claimed):

- No claim about any fork, private derivative, or external project that may
  implement a `UniformConstant` wrapper.
- No claim that TimeSeers MCMC fits fail empirically, that `Constant` partial
  pooling was ever executed, or that TimeSeers' additive examples are
  empirically ill-posed; no fits were run.
- No claim about newer PyMC versions of TimeSeers; the reviewed project pins
  `pymc3>=3.8` (`setup.py:5`) and uses PyMC3 APIs (`import pymc3 as pm`,
  `src/timeseers/timeseries_model.py:2`).

## 8. Limitations of this review

- **Static review only.** Only the public upstream repository at the recorded
  commit and GitHub metadata/issues were inspected. No upstream tests were
  run (the project requires PyMC3 `>=3.8`, `setup.py:5`, while this environment
  is the PyMC 6 Vangja environment), no MCMC/ADVI/MAP fits were attempted, and
  no empirical reproduction or performance comparison was performed.
- **Upstream quickstart check.** The README has only the additive and
  multiplicative Airliners examples (`readme.md:15-54`); there is no upstream
  documentation page or worked example for hierarchical `Constant × Fourier`
  composition to execute.
- **Single authoritative snapshot.** Findings apply to `master` at commit
  `6ca325a56e8f671d58965c6255f818ef133dc498` on 2026-12-27. Full `master`
  history (60 commits), the 96 commits across all fetched refs, non-default
  branches, and PR heads were fetched only to search for `UniformConstant`;
  they were not reviewed as candidate implementations.
  GitHub issue #10/#15 content was read at the same date and may change.
- **No code execution means no numerical claims.** Derivations in §4 are
  algebraic consequences of the cited definitions; no claim is made about
  observed convergence, divergences, posterior geometry, or forecast quality.
- **Vangja references are to the local working tree.** Line citations for
  Vangja (`src/vangja/...`, `docs/...`, `tests/...`) refer to the local working
  tree at access date, which already contains development changes such as
  `shared_anchor`/`initial_value` and `tests/test_uniform_constant_anchor.py`;
  this review did not modify or commit them.
