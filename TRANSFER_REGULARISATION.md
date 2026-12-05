# Transfer regularisation — what the potentials do and why

This note is the plain-language companion to `src/vangja/components/linear_trend.py`,
`src/vangja/components/fourier_seasonality.py` and `tests/test_regularization.py`.
It exists because the idea is easy to misread as "just use the posterior as a
prior"; the potentials are a second, separate mechanism.

## The problem the potentials solve

Transfer learning gives the short target series a posterior from a long context
series. On a 91-day target window:

- a yearly Fourier term has only a fraction of one cycle observed, so the
  likelihood barely constrains the seasonal shape. The posterior mass moves to
  large amplitudes that fit the observed window and extrapolate wildly;
- a piecewise-linear trend with 25 changepoints has enough freedom to bend to
  the last few observations. The extra flexibility is spent on noise, not on
  the trend that will continue into the horizon.

Handing over the context posterior narrows the prior, but a prior is only one
factor in the posterior. If the short data pull hard enough, the posterior moves
away from the context. The potentials add an explicit penalty to the log
posterior for doing that.

## The two potentials

Both are added to the model log-probability as `pm.Potential` terms. They are
not priors: a prior contributes `log p(θ)` from the start; a potential is any
extra term in the log posterior, and these terms are zero at the transferred
solution and negative when the target moves away from it.

### Trend: quadratic penalty on the end-of-history slope

For each group `i`:

```
potential_trend_i = -φ_w · (w_i - w_transferred)²
```

- `w_i` is the slope that governs extrapolation. With the right-sided
  changepoint matrix `A = (t ≤ s)`, the base slope is the end-of-history slope;
  with `left`, the package adds `Σδ` to form the same quantity.
- The penalty is **symmetric** and **quadratic**: small deviations cost little,
  large deviations cost a lot, and the minimum is exactly at the transferred
  slope. A positive `+φ·|w - w_MAP|` would reward deviation; a positive
  quadratic would push away. Both were historical bugs (review F-4).
- The same form is used in complete, individual and partial pooling. In partial
  pooling the transferred slope is the group-level mean the hierarchy shrinks
  toward; in individual pooling each group is pulled to its own transferred
  slope; in complete pooling there is one slope.

### Seasonality: one-sided cap on the amplitude

For each series and each Fourier grid point `t`:

```
potential_season_i = -φ_θ · (1/n_t) · Σ_t min(0, ||f_old(t)||² - ||f_new(t)||²)
```

- `f_old` is the context seasonal curve (the transferred shape scaled by the
  context amplitude), `f_new` is the target curve.
- `min(0, ...)` makes the penalty **one-sided**: it is zero when the target
  amplitude is at most the context amplitude, and negative when the target
  inflates beyond it. Shrinking the amplitude is always allowed; growing it is
  paid for. That is exactly the behaviour we want on a short window, where the
  data cannot distinguish a genuine larger amplitude from an artefact.
- The `1/n_t` normalisation makes the potential comparable across windows and
  pooling modes; the historical code mixed `2·period/n_total` and `2·n_group`
  (review F-5). There is one definition now.
- The potential is gated on `period > 2 · n_obs`: a yearly term is regularised
  on a 91-day window, a weekly term on the same window is not (the data identify
  it), and the context model itself is not regularised.
- `||·||²` is the squared L2 norm over the grid. The difference of norms is not
  a metric (not symmetric); that is deliberate — the asymmetry is the point.

### Why the penalty is "negative"

The model's log posterior is `log prior + log likelihood + Σ potential`. A
negative potential lowers the density of solutions that move away from the
transferred value; the MAP/posterior therefore prefers to stay close unless the
likelihood gain is larger than the penalty. The factor `φ` (the
`loss_factor_for_tune` argument) sets the price; `φ = 0` disables the mechanism
and leaves only the transferred prior.

## What the mechanism is not

- It is **not** MAP matching. `tune_method="parametric"` matches the posterior
  mean and standard deviation of the transferred parameters and builds a Normal
  prior; `prior_from_idata` uses the full posterior (a multivariate Gaussian
  approximation in PyMC). The potentials apply on top of either.
- It is **not** a covariance-preservation claim. Whether the transferred
  posterior keeps its covariance is a property of `prior_from_idata` and the
  source sampler; mean-field ADVI gives a diagonal prior and is not evidence of
  covariance preservation.
- It is **not** a hyperparameter to tune on the test horizon. The frozen study
  uses `φ_w = 1`, `φ_θ ∈ {0, 1}` and documents the choice; changing it after
  seeing confirmation results is a protocol amendment.

## Where to check it

- `tests/test_regularization.py`: zero penalty at equality, monotone decrease
  with distance, symmetry, correct scaling, one-sidedness of the seasonal cap,
  the `period > 2·n_obs` gate, and dispatch via `delta_tune_method`.
- `fixed_case_studies/README.md` §2: the historical defects and their fixes.
- `paper/main/paper.tex` §"Priors derived from posteriors": the formal
  presentation.
