# Challenge and Dataset Loop Guide

This document explains every step of the dataset evaluation loop in enough detail that a person or a language-model agent can build it from this document.

The loop is **human-triggered at the entry point and command-driven**. Individual commands are inspectable steps; when `/loop/dev/challenge/run_all` is triggered, it runs one **long-running, autonomous development campaign** until its configured time/experiment budget is reached or no productive hypotheses remain. It does not pause for user confirmation between datasets, model families, probes, or experiments. The active entry point is the Pi menu command family `/loop/dev/challenge/...`.

The purpose of the development campaign is to **research and challenge Vangja itself**: inspect every component, formula, operator, prior, transfer mechanism and API; form hypotheses; implement candidate modifications; test them empirically on the development datasets; keep changes only when they improve results without regressions; and revert candidates that do not. All datasets currently in this guide are development datasets, allowed for inspection and debugging. Final benchmark/test datasets are added later under a separate frozen protocol; their evaluation windows must never be described as the development results here.

The other guide in this directory, `loop/01-vangja-dataset-testing-guide.md`, explains the Vangja package and how to test a model on data.

---

## 0. Loop structure

The loop contains three high-level families of commands:

1. `loop/dev/challenge/...` — a family of commands used for debugging and challenging various steps and aspects of the vangja package itself.
2. `loop/dev/dataset/...` — a family of commands used for running and testing the vangja package on development datasets, where we are allowed to look at the test data in order to debug and improve the package. These results are not part of the benchmark and are only reported in the paper as development-only showcase results.
3. `loop/test/dataset/...` — a family of commands used for running and testing the vangja package on benchmark datasets, where we are not allowed to look at the test data. These results are part of the benchmark and are reported in the paper as benchmark results.

So far, this guide only covers the first family, `loop/dev/challenge/...`. The other two command families will be covered in the future and should not be implemented right now. The development datasets in §0.1.6 are used directly by the `/loop/dev/challenge/run_all` campaign; the separate `loop/dev/dataset/...` and `loop/test/dataset/...` command families remain future work.

### 0.1 `loop/dev/challenge/...`

#### 0.1.0 Lineage and required upstream references

Vangja is an extension of the **TimeSeers** ideas and **Tim Radtke's short time
series transfer** approach, both of which extend **Facebook Prophet**. The
challenge loop, workers and spec files must treat these as the conceptual
ancestors when interpreting conventions, priors, model families and expected
behaviour; they must not invent an alternative lineage or silently diverge from
the upstream terminology. Relevant repositories, blogs and documentation:

- **Prophet (Taylor & Letham, 2018)** — piecewise-linear trend, Fourier
  seasonality, additive/multiplicative decomposition, changepoint prior:
  - Repository: <https://github.com/facebook/prophet>
  - Documentation / quick start: <https://facebook.github.io/prophet/docs/quick_start.html>
  - Paper: <https://doi.org/10.1080/00031305.2017.1380080> (preprint: <https://peerj.com/preprints/3190/>)
  - PyMC3 Prophet implementation blog: <https://www.ritchievink.com/blog/2018/10/09/build-facebooks-prophet-in-pymc3-bayesian-time-series-analyis-with-generalized-additive-models/>
- **TimeSeers (Matthijs Brouns)** — hierarchical Bayesian extension of Prophet
  with pooling/shrinkage and opposite-seasonality handling:
  - Repository: <https://github.com/MBrouns/timeseers>
  - PyMCon 2020 talk: <https://www.youtube.com/watch?v=appLxcMLT9Y>
    - Local transcript: `loop/dev/challenge/transcripts/pymcon_2020_hierarchical_time_series_with_prophet_and_pymc.md`
  - PyData Jeddah talk: <https://www.youtube.com/watch?v=jo12CWZ00Lo>
    - Local transcript: `loop/dev/challenge/transcripts/pydata_jeddah_bayesian_hierarchical_time_series_with_prophet_and_pymc3.md`
- **Tim Radtke — Modeling Short Time Series with Prior Knowledge** — transfer of
  learned seasonality from a long related series to a short series:
  - Blog: <https://minimizeregret.com/short-time-series-prior-knowledge>
  - Data/example repository: <https://github.com/timradtke/short-time-series>
- **Juan Orduz — Modeling Short Time Series with Prior Knowledge in PyMC** —
  PyMC implementation/inspiration for Vangja transfer learning:
  - Blog: <https://juanitorduz.github.io/short_time_series_pymc/>
- **PyMC / PyMC-Extras** — Bayesian model fitting, `prior_from_idata` and
  Updating Priors workflow:
  - PyMC repository: <https://github.com/pymc-devs/pymc>
  - `prior_from_idata` documentation: <https://www.pymc.io/projects/extras/en/stable/generated/pymc_extras.utils.prior.prior_from_idata.html>
  - Updating Priors example: <https://www.pymc.io/projects/examples/en/latest/howto/updating_priors.html>
- **Vangja** — this implementation and its package documentation:
  - Repository: <https://github.com/jovan-krajevski/vangja>
  - Documentation: <https://vangja.readthedocs.io>
  - Internal guides: `loop/01-vangja-dataset-testing-guide.md` and this guide;
    behavioural change/reversal ledger: `loop/BEHAVIOR_CHANGE_LEDGER.md`.

**How this lineage maps to the challenge families:**

- **Model 1 — Prophet-like:** the Prophet additive/multiplicative core
  (trend + Fourier seasonality, no hierarchy/transfer). It is the package-basis
  gate because TimeSeers and Vangja both inherit Prophet's structure.
- **Model 2 — TimeSeers-like:** hierarchical/partial pooling over trend,
  seasonality and constant components, including the timeseers
  `UniformConstant` sign/amplitude trick and its Vangja extensions
  (`NormalConstant`, `BetaConstant`, `shared_anchor`).
- **Model 3 — Transfer-only:** the Tim Radtke/Juan Orduz long-context →
  short-target posterior transfer idea, implemented through Vangja's
  `parametric` and `prior_from_idata` methods without putting the context
  series in the target likelihood.
- **Model 4 — Transfer + hierarchy:** Vangja's extension combining
  TimeSeers-style hierarchical co-learning with Radtke-style posterior transfer
  (context series included in target likelihood plus posterior prior).

Every challenge spec must cite the relevant upstream reference(s) for the
concept it challenges and record where Vangja intentionally extends or changes
upstream semantics (for example operator `**`, `shared_anchor`, `prior_from_idata`,
or regularization potentials).


The vangja package implements the following things that can be challenged and debugged:

1. Data preprocessing and scaling
2. Long context time series modeling 
   - fitting and forecasting on a single long context time series using MAP, MCMC and VI methods.
3. Transfer learning to short target time series
4. Model composition and operator semantics
   - Tree construction for left + right, left * right, and left ** right.
   - Exact evaluation semantics: additive f + g, raw multiplicative f * g, centered multiplicative f * (1 + g).
   - Recursive definition, _predict, _predict_map, _predict_mcmc, _get_initval, _get_leaf_components, _assign_model_idx, _get_prior_var_names, _prior_source_overrides, and _plot.
   - Component-index assignment per type (ft, lt, fs, uc, nc, bc), collision avoidance, and deterministic string representations.
   - Behavior of mixed-pooling models inside one composition.
   - Numerical/identifiability issues of raw products: zero-gradient saddle, scale/sign symmetry, sample-window mean trade-off with an intercept.
   - Unit/scale contract for folded prediction columns versus leaf component columns.
   - Reversal support: each operator semantics change or composition-level fix must record old/new tree-folding behavior and the corresponding prediction-column contract.
5. Component specifications
   - FlatTrend
     - Intercept prior intercept ~ Normal(intercept_mean, intercept_sd).
     - Complete, partial, individual pooling; shared level plus group offset and shrinkage scale.
     - tune_method="parametric" and "prior_from_idata" branches.
     - Data-derived intercept initval and singleton-group shape behavior.
     - Exact role of intercept_sd and shrinkage_strength in partial pooling.
   - LinearTrend
     - Piecewise-linear formula:
       slope_eff(t) = k + Σ_j A_j(t) δ_j
       intercept_eff(t) = m + Σ_j A_j(t)(-s_j δ_j)
       trend(t) = slope_eff(t) t + intercept_eff(t).
     - delta_side="left" (A_j(t) = 1[t > s_j]) versus "right" (A_j(t) = 1[t ≤ s_j]), including which quantity is the base slope and which is the end-of-history slope.
     - Changepoint placement grid: first representative series versus concatenated data; monotonicity, duplicates, n_changepoints=0, changepoint_range, integral/fractional validation.
     - Slope, intercept, and delta pooling grids: complete/partial/individual, delta_pool_type, non-centered hierarchy, delta_sd=None / tau, shrinkage scales.
     - Transfer: parametric and prior_from_idata, independent slope versus delta dispatch (tune_method vs delta_tune_method), end-of-history slope transform (slope + Σδ on left side), override arguments, source missing-variable fallback.
     - Trend regularization potential: -loss_factor_for_tune · Σ_g (end_slope_g - transferred_slope_mean)² in every pooling mode; gate on source availability and loss factor.
     - Predictive formulas for MAP and MCMC, shape recovery for singleton groups, delta selection for partial versus individual delta pooling.
     - MAP initvals for slope/intercept and shape contract for n_groups == 1.
     - Current open empirical question: partial-pooling parametric delta_shared prior family (Normal versus Laplace) and scale convention std / sqrt(2) versus std; must remain explicitly versioned in the spec.
   - FourierSeasonality
     - Calendar-day basis:
       t_days = days(ds), θ_h(t) = 2πh(t_days + shift)/period, for h=1..series_order.
     - Basis column order and coefficient pairing; series_order integral coercion/fractional rejection; period in calendar days independent of normalized t.
     - Complete, partial, individual pooling; shared coefficient vector, group scale, group offset; shrinkage strength.
     - Transfer: parametric normal matching, prior_from_idata joint versus individual-marginal branches, missing-source fallback, override fields.
     - shift_for_tune: when active, shift RV prior Normal(0, period/4), complete scalar versus per-group vector, training basis, MAP/MCMC prediction, and phase invariance of full-period energy.
     - Seasonal regularization potential:
       V = loss_factor_for_tune · Σ_g λ_g · min(0, ||f_old||² - ||f_new,g||²),
       where λ_g = 1/n_t when period > 2·n_obs,g and zero otherwise, f_old uses transferred coefficient mean, and potential is negative when new amplitude grows. Verify sign, grid construction, normalization, exact n_obs gate, group summation, and shift_for_tune invariance/behavior.
     - MAP/MCMC prediction and scalar/vector shift selection.
     - _get_initval policy (currently empty; consequences for raw-product saddles).
   - UniformConstant
     - c ~ Uniform(lower, upper), finite/increasing bound validation.
     - Complete, partial, individual pooling; partial unanchored hierarchy:
       c_shared ~ Uniform(l,u), c_sigma ~ HalfNormal((u-l)/4 / shrinkage),
       c_offset ~ Normal(0,1), c_raw = c_shared + c_offset·c_sigma,
       c = clip(c_raw, l, u).
     - Anchored partial pooling: deterministic shared_anchor, centered deviations for n_groups > 1, uncentered singleton deviations for n_groups == 1, clipping, unidentifiability caveats.
     - Transfer branches: truncated normal from posterior moments, deterministic prior from joint MVN, independent marginal truncated normal for individual pooling, source scale use in c_sigma, support clipping, fallback when source moments absent.
     - Interior nonzero initialization rule (initial_value, farther bound rule, midpoint rule), name-keyed initvals, skipping deterministic/transferred branches.
     - Interaction with free Fourier amplitude and raw-product scale/sign gauge.
   - NormalConstant
     - c ~ Normal(mu, sd); complete/partial/individual hierarchy; c_sigma scale from prior/source sd / shrinkage.
     - Parametric moments and override fields; prior_from_idata deterministic/marginal branches; missing-source and idata=None fallback.
     - MAP/MCMC prediction, squeeze handling, initval policy.
   - BetaConstant
     - b ~ Beta(alpha, beta), c = lower + (upper-lower) b, bound validation.
     - Complete/partial/individual pooling; partial mu_beta, beta_sigma, beta_offset, clipping support, prior/source Beta-space scale convention.
     - Parametric method-of-moments transfer (alpha, beta from mean/variance), prior_from_idata mapping/clipping, individual marginal moments.
     - Initvals, prediction squeeze handling, and bounds/support invariants.
   - Observation noise sigma
     - Likelihood y_i ~ Normal(mu_i, sigma_{g(i)}).
     - Prior sigma ~ HalfNormal(sigma_sd); complete, individual sigma_g, partial sigma_sigma/sigma_offset hierarchy and shrinkage.
     - Group indexing, shape contract, residual/uncertainty coupling, diagnostics and identifiability with residual variation.
   - Any additional component added later: must get its own spec file before implementation; specifying formula, support, pooling, transfer, initialization, naming, prediction, and tests.
6. Pooling and hierarchical parameterization
   - Definitions of complete, partial, individual pooling for every parameter family.
   - Group mapping from sorted unique series names; behavior for single series and multi-series complete pooling.
   - Non-complete pooling always has a per-group dimension even when n_groups == 1; scalar versus vector RV/initval/prediction invariants.
   - Partial pooling formulas: shared parameter, scale prior/source scale divided by shrinkage_strength, standardized group offset; meaning and direction of shrinkage (higher shrinkage_strength = stronger pooling).
   - Delta pooling independent from slope pooling.
   - Identifiability constraints, centering/anchor rules, clipping, and boundary behavior.
   - Transfer + hierarchy combinations and which parameter each combination actually shares.
7. Transfer learning and transfer provenance
   - parametric transfer:
     - Exact per-component moment formulas: Normal mean/sd, Laplace mean/sd√2, truncated Normal bounds, Beta moment matching.
     - Independent priors; no covariance preservation claim.
     - Overrides override_*_for_tune and their recorded fields.
     - Behavior when source variables are missing or only partially available.
   - prior_from_idata transfer:
     - Required source posterior group and chain/draw dimensions; MCMC/VI requirement; mean-field ADVI diagonal caveat and MAP non-applicability.
     - Variable declaration order, flattening order chain × draw, concatenation order, covariance estimator np.cov(rowvar=False, ddof=1), correlation summary, finite checks.
     - Transform overrides such as left-side slope + Σδ.
     - Per-component use of joint MVN versus individual marginal path; single-group shape behavior.
     - Bounds enforcement after MVN draw for bounded components.
     - transfer_prior and marginal_transfer_prior reports: declared/dropped variables, per-variable/joint moments, source_draws_sha256, digest_variables, joint_covariance_used, fallback behavior.
     - Reproducibility/no-silent-drop guarantees for missing source variables.
   - Transfer regularization potentials:
     - Trend and seasonality signs, gates, scaling by loss_factor_for_tune, group sums, period > 2 n_obs, shared versus per-group n_obs, phase behavior.
     - Explicitly distinguish a potential subtractive from log-posterior from a prior; verify sign and gradient numerically.
   - Interaction between transfer and include_source_in_target co-learning; source group scaling and group-code mapping.
8. Inference methods, optimization, and samplers
   - Dispatch and exact arguments for mapx, map, nuts, metropolis, demetropolisz, advi, fullrank_advi, svgd, asvgd.
   - mapx: pymc.find_MAP with JAX backend, return_inferencedata=True, jitter=False, compile/optimizer options, map_approx key set, optimizer diagnostics, hess-inverse memory behavior.
   - map: pymc.find_MAP non-JAX path, diagnostics, return format, no transformed sigma_log__ leakage.
   - MAP multistart: start-0 analytic initvals, perturbed starts N(0, 0.1) in the same coordinate space, seed recurrence s_i = (base + 1000003·i) mod (2³¹−1), finite-objective selection and tie breaking, warnings capture, boundary/non-finite flags, no sampler calls.
   - NUTS backend validation (pymc, nutpie, numpyro; explicit rejection of unsupported blackjax), target_accept forwarding via nuts=..., never passing explicit step with nuts_sampler.
   - VI method limitations and exact pm.fit / posterior sample behavior; asvgd start handling.
   - Metropolis/DEMetropolisZ step handling.
   - random_seed handling: integer versus Generator normalization to a concrete integer seed; consistent use in MAP/VI/MCMC/priors and fit_info.
   - Convergence diagnostics: R-hat (defined only multi-chain), bulk/tail ESS, BFMI, divergences, tree depth/max-depth hits, gate thresholds, failed diagnostics recording,fit_info["mcmc_diagnostics"].
   - Determinism/reproducibility tests and device/backend behavior (CPU JAX default).
9. Prediction, inverse scaling, and uncertainty
   - _make_future_df: historical date grid policy (observed training dates), future grid generated by pandas offset for freq, horizon validation, invalid frequency error, normalization of t using stored t_scale_params.
   - _predict: method dispatch (MAP/MCMC), recursive composition folding, component prediction columns, group indexing, shape rules.
   - yhat_* inverse scaling: complete versus individual scalers; maxabs and minmax; t_scale_params flow from context to target; unit and offset formulas.
   - Contract for component columns versus total prediction columns; additive/multiplicative composition implications; avoid double-counting y_min.
   - predict_uncertainty:
     - MCMC/VI posterior draw sub-sampling, per-draw forward pass, observation-noise augmentation μ_s + σ_s ε, quantile intervals, seed policy.
     - MAP residual-calibrated interval formula ŷ ± t_{ν,1−α/2} · max(σ_fit,g, σ_resid,g) · scale_g · sqrt(1 + h_g/n_g), per-group h_g, n_g, ν = max(n_g−2,1), failure warning/fallback.
     - Explain why MAP intervals are heuristic, not posterior predictive; interval monotonicity, coverage claims, and edge cases (n_g=1, zero residual, missing sigma).
   - predict/predict_uncertainty DataFrame schemas, group columns, historical versus future rows, missing/empty cases.
10. Post-fit diagnostics, comparison, and summaries
    - compute_log_likelihood, waic, loo, compare_models: pointwise log-likelihood extraction, logsumexp numerical stability, multiple log-likelihood variables, draw-count requirement, ArviZ 1.x DataTree/no az.waic/no az.compare(ic=...) behavior.
    - prior_predictive_coverage: observation-dimension identification by name, series grouping/filter rules, bounds and error behavior.
    - summary, convergence_summary, plot_trace, plot_energy, plot_posterior, plot wrappers; MAP key formatting and transformed-variable filtering.
    - Prior/posterior predictive sampling: shape, seeds, groups, group filtering, sample_prior_predictive/sample_posterior_predictive.
    - prior_sensitivity_analysis frequency/pooling forwarding and failure behavior.
11. Data preprocessing, scaling, and validation contract
    - Required columns (ds, y, optional series), datetime parsing, sorting, missing-row drop subset and accounting.
    - Time normalization t = (ds - ds_min)/(ds_max - ds_min); override via t_scale_params, invariant across series in a multi-series fit.
    - Value scaling formulas:
      - maxabs: y_scaled = y / max(abs(y)), stored y_min = 0.
      - minmax: y_scaled = (y - y_min)/(y_max - y_min).
      - complete versus individual per-series parameters.
      - scaling computed only from fitting rows; no future rows.
    - Validation and degenerate-input behavior: empty/all-NaN, zero maxabs denominator, constant minmax, single timestamp, invalid enums, non-numeric y, non-finite scaling, source group collisions.
    - Group code assignment and groups_ mapping; n_groups versus pooling mode; single-series shape behavior.
    - include_source_in_target append semantics: columns, reserved name, scaling, time index, group mapping, source cutoff/leakage responsibility split between loop and package.
12. Component/API state, naming, initialization, and serialization invariants
    - Constructor validation tables for every component (bounds, anchors, initial values, integer orders/changepoints, finite values).
    - PyMC variable naming contract {type}_{i} - {param}; forbidden characters , [ ] .; no encoded priors/config; uniqueness under repeated components.
    - Leaf/model state fields (data, y_scale_params, t_scale_params, group, n_groups, groups_, model, model_idxs, map_approx, trace, trace/map_starts_approx, transfer summaries, fit_info, random_seed, target_accept).
    - Initval generation and routing: data-derived values, name-keyed versus RV-keyed keys, shapes for pooled/singleton RVs, skip deterministics/transferred variables.
    - fit() return value and fit_info schema/versioning; reproducibility metadata.
    - Reconstruction/restoration requirements for changepoint grids and stateful components.
13. Reproducibility, environment, and packaging
    - Dependency pins and reason (PyMC/PyTensor/numba/numpy/JAX/numpyro/pandas/ArviZ/pymc-extras) plus lockfile authority.
    - uv.lock consistency (uv lock --check), uv sync --frozen behavior, extras (test, datasets, docs, dev, reproducibility), and no runtime dependency downloads in loop runs.
    - Import checks (pytensor.link.numba.dispatch, PyMC/ArviZ/pytensor APIs), ArviZ DataTree fixtures, pandas 3 frequency aliases.
    - Seed policy, deterministic parameterization, fit_info environment fingerprint, data hashes in loop manifests (not package fit_info alone).
    - Backend/device smoke checks (CPU JAX, nutpie, numpyro), docs/notebook smoke checks where relevant.
14. Dataset loaders, caches, and synthetic data
    - Every src/vangja/datasets loader: input schema, output schema (ds, y, optional series), units, date/time handling, missing/dropped-row logging, caching, API failures.
    - Stock data: trading-day default (interpolate=False), split-first within-split interpolation, no cross-boundary leakage, dropped ticker reporting, cache filename collisions, S&P point-in-time universe reconstruction/frozen Wikipedia revision, handling delisted/missing tickers, negative controls.
    - Kaggle loaders: date-bound normalization, empty-resample behavior, Celsius/Kelvin unit contract, smart-home timestamp parsing, malformed-row handling.
    - Static loaders/caches: OPSD standalone loading/training cutoff/provenance SHA refresh/peer-context helper, generic cache empty/malformed/cutoff/shared-context rules, Melbourne transform application and start bound, NYC temperature Kelvin documentation.
    - Synthetic generators: local RNG/no global state mutation, determinism with seed, calendar-day versus row-index seasonality periods, date range/group/shape contracts.
15. Numerical stability, scalability, and performance
    - Large individual-pooling models: MAP hess_inv memory behavior, optimizer result serialization, maxiter/evaluation diagnostics.
    - WAIC/LOO overflow/NaN, covariance estimation/singular cases, bounded/truncated parameter gradients, zero-product saddles, clipping boundary saturation.
    - Prediction-frame memory bounds for fine frequencies, n_t seasonal grid behavior, scalar/singleton shape broadcasting.
    - Performance expectations that are contract-relevant (CPU JAX default, no dense n×n Hessian, sampler backend dispatch).
16. Docs, public API, and contract drift
    - README signatures/defaults and runnable examples; API reference completeness; docstring math versus implementation (including Fourier regularization sign, Kelvin temperature units, transfer t_scale_params, promoter/parametric wording).
    - Public exports and type aliases (FreqStr valid pandas values, NutsSampler, Method, PoolType, TuneMethod), __version__.
    - Docs build health (Sphinx warnings that are true defects vs benign duplicates), notebook paths/typos/stale MISC cells, and no stale removed-loop paths in package docs.
    - Every behavioural code change must link to its spec and to loop/BEHAVIOR_CHANGE_LEDGER.md entry/reversal instructions.

### 0.1.1 Challenge-phase directory and artifact layout

The challenge phase must leave a durable, reviewable record for each challenged item rather than keeping the reasoning in chat. Proposed layout:

```text
  loop/
    dev/
      challenge/
        INDEX.md
        state.json
        specs/
          <area>/
            <spec-id>.md
        fixtures/
          <dataset-id>/
            <fixture-name>.csv | .json | .npz
            fixture_manifest.json
        probes/
          <area>/<spec-id>/
            probe_<name>.py
        campaigns/
          <campaign-id>/
            campaign.json
            hypotheses.jsonl
            baselines.json
            best_metrics.json
            decisions.jsonl
            experiments/
              <experiment-id>/
                experiment.json
                patch.diff
                backups/...
                metrics.json
                diagnostics.json
                analysis.md
                decision.json
            checkpoints/
        runs/
          <run-id>/
            manifest.json
            environment.json
            probe_results.json
            fit_info.json
            summary.md
        reports/
          challenge_report_<campaign-id>.md
          summary_<campaign-id>.json
```

Conventions:

- specs/ files are tracked in the repo and are the normative record of the mathematical model/contract, why it is current, and what empirical development evidence supports it.
- Fixtures are small and deterministic; the human may commit them if tiny/non-sensitive, but the challenge loop itself must never commit or push anything. Generated fixtures have a manifest with seed and generator script. Large data/caches remain in ignored local storage and are referenced by path + SHA-256.
- Every run and campaign gets a unique id tied to a working-tree/commit identifier, environment fingerprint, and seed list. Raw heavy artifacts follow repo ignore rules; manifests/hashes are retained.
- Campaign state is durable and resumable: hypotheses, baseline/best metrics, experiment patches/backups, decisions and checkpoints live in files, not only in agent context.
- All metrics computed on the datasets in this guide are **development-only** results. The campaign may inspect the development evaluation windows for debugging and model improvement, but they are never reported as final benchmark/test-set results.
- Probe scripts, experiment records and spec challenge-log entries use stable IDs (P-001, F-001, E-001, etc.) so future runs can be compared.

### 0.1.2 Spec-file contract

Every idea, component, step, operator, formula, or validation rule under the challenge phase has exactly one authoritative spec file. A spec file must remain verbose enough that an implementer can reproduce the code from the prose and equations and a reviewer can see why each choice was made.

Required sections:

```markdown
  ---
  spec_id: <area>/<kebab-case-id>
  title: <human title>
  status: draft | active | verified | change-proposed | known-deviation | reverted | blocked
  revision: <integer>
  last_updated: <ISO date/time>
  current_code_refs:
    - <file>:<symbol>
  related_specs:
    - <spec-id>
  related_tests:
    - <test-file>:<test>
  ledger_ids:
    - <BEHAVIOR_CHANGE_LEDGER id or none>
  ---

  ## 1. Purpose and scope
  What is being challenged, what is explicitly out of scope, and which downstream
  loop stage depends on this contract.

  ## 2. Notation, units, coordinate spaces, and shapes
  Symbols, raw vs scaled values, normalized `t` vs calendar days, group codes,
  parameter shapes, chain/draw/sample dimensions, and supported dtypes.

  ## 3. Mathematical specification
  Exact equations for distributions, transformations, likelihood, penalties,
  operations, predictions, interval formulas, diagnostics, and estimators.
  State edge cases (n_groups=1, zero changepoints, missing source variables,
  bounded supports, non-daily frequency).

  ## 4. Assumptions, identifiability, and justification
  Why this parameterization/prior/gate/operation is used; alternatives considered;
  known symmetries, contractions, or non-identifiabilities; conditions under
  which the formula is valid or intentionally heuristic.

  ## 5. Code-to-spec mapping
  Where each equation is implemented (file/symbol/relevant branch), the
  corresponding tests, and any known deviation between prose and code.

  ## 6. Contracts and invariants
  Input validation errors, output columns, PyMC names, shape invariants,
  reproducibility requirements, backward-compatibility guarantees, and
  failure/fallback behavior.

  ## 7. Challenge hypotheses, probes, and development experiments
  Table/list of hypotheses, fixtures, probe scripts, development dataset/model
  cases, seeds, expected outcomes, numerical tolerances, and pass/fail criteria.
  Distinguish structural probes from regression gates and empirical development
  experiments. Each model-impacting hypothesis names the target metric(s) and
  the full guardrail battery it must not regress.

  ## 8. Empirical status
  What has been tested structurally, what has been tested empirically on each
  relevant development dataset/model case, the observed metrics/diagnostics and
  artifact paths, the current accepted best metrics, and what remains open.
  Explicitly state when a change is justified by contract only rather than
  measured development improvement; model-impacting claims require development
  experiment evidence. All such evidence is development-only, never a final
  benchmark/test-set claim.

  ## 9. Update and reversal instructions
  What must change in code, docs, tests, and this spec together if the decision
  changes; old-versus-new implementation snippets or patch references; whether
  reverting requires a dependency/lockfile change; tests to run for both branches.

  ## 10. Challenge log
  Chronological entries with:
  - run-id/date, actor/tool, working-tree hash, environment fingerprint
  - hypothesis/probe ID
  - observed output/statistics (artifact path + seed)
  - decision: accept current, modify, revert, defer, mark known deviation,
    need human review, or accept candidate improvement / reject candidate
  - files/tests changed, baseline-vs-candidate metrics, best-metric update, and
    spec revision bump
  - open risks / follow-up
```

Rules for spec updates:

1. The math is normative. Prose explains; equations define. Code is expected to match the spec or the deviation is explicitly listed.
2. Challenge before accepting changes. Record the hypothesis, expected result, target metric(s), and guardrail cases; isolate a candidate patch from the accepted baseline; run the relevant probe/development experiment; record observed artifacts; accept only if the hypothesis is supported and no guardrail regresses, otherwise revert the candidate. Structural code fixes may precede the empirical experiment only when a failing probe/test requires it, and still require the development comparison before being claimed as a model improvement.
3. Code and spec move together. Any accepted code change affecting behaviour updates the normative sections and appends a challenge-log entry in the same campaign or human-triggered change. Never edit a spec solely to rationalize a bug without recording that the code was wrong.
4. Preserve history. Do not erase failed probes, rejected experiments, or rejected alternatives; mark them rejected/superseded and link to the succeeding revision/decision.
5. Separate structural evidence from empirical evidence. Unit/graph tests prove implementation shape and formula; they do not prove predictive superiority or convergence improvement. A model-impacting change is accepted only with development dataset/model experiment evidence showing improvement and no regression; record “contract/structural only” for everything not yet empirically settled.
6. Every numerical claim is traceable. A numerical result in a spec must name its fixture, code reference/working-tree hash, config, seed(s), campaign/experiment or run artifact path, and metric definition. A speculative example must be labelled illustrative. Development results must be labelled development-only.
7. Reversibility is part of the spec. Every behaviour-affecting decision records old implementation, new implementation, exact switch/revert instructions, and any paired dependency/test changes. It must link to loop/BEHAVIOR_CHANGE_LEDGER.md when present.
8. Status transitions are explicit. A spec moves draft → active → verified after its structural probes pass and its required development matrix is recorded; change-proposed marks a candidate under empirical challenge; known-deviation records a confirmed mismatch that is deliberately deferred; reverted records a decision returned to old behaviour; blocked records an unresolved failure that continues in the campaign backlog.
9. No silent package-wide drift. Shared invariants (naming rules, shapes, scaling formula, seed policy) live in their own specs and are referenced rather than duplicated inconsistently.
10. **Never commit or push.** No challenge command (`run_all`, individual dataset/model steps, experiment workers, reverts or reporting) may create a git commit, run `git push`, tag, or amend; leave all working-tree changes for human review and store checkpoints/patches/backups as artifacts, not commits or remote pushes.

### 0.1.3 Challenge command family

The challenge phase is human-triggered at entry. `/loop/dev/challenge/run_all`
is the single autonomous development-campaign entry point; the other commands
remain available for isolated inspection, debugging, re-running one case, or
reporting while a campaign is not using the same lock.

| Command | Responsibility |
|---|---|
| `/loop/dev/challenge/list [area]` | List spec files, statuses, revisions, open probes, known deviations, and open hypothesis/backlog items. |
| `/loop/dev/challenge/show <spec-id>` | Print the current normative spec, latest challenge-log entries, latest development evidence, and open questions. |
| `/loop/dev/challenge/run <spec-id> [probe-id]` | Execute selected probe(s) against the current working tree; write manifest/results under `runs/`; never silently edits source or spec. |
| `/loop/dev/challenge/run_all [--hours N \| --until ISO \| --max-experiments N] [--fresh]` | **Fully autonomous, unattended, long-running development campaign.** Runs preflight, fixtures, all automated probes, the full four-model-family development baseline, and iterative hypothesis→candidate→experiment→analysis→accept/revert cycles until the configured budget/deadline (default 48h) or no productive hypotheses remain. Serial Pi subagent orchestration under one bounded-context orchestrator. Zero human prompts or stops. Never commits or pushes. |
| `/loop/dev/challenge/dataset <dataset-id> [probe-id]` | Isolated manually started development fixture/dataset check for one dataset and its probe(s). Also callable by `run_all`; no final benchmark-test results, never commits or pushes. |
| `/loop/dev/challenge/model <case-id> [--full]` | Isolated manually started development model case or variant run for one case (fast configuration by default; single split/origin; frozen stocks subset). Uses the same runner/acceptance logic as `run_all`, but does not commit or push. |
| `/loop/dev/challenge/record <spec-id>` | Campaign- or human-approved update: append challenge-log entry with experiment evidence, update status/revision, and link code/test/doc changes and ledger reversal. |
| `/loop/dev/challenge/check <spec-id>` | Re-run a spec's regression gates, relevant tests, and affected development model cases and report pass/fail without changing specs. |
| `/loop/dev/challenge/report [area]` | Generate a human-readable report of the current campaign: coverage matrix, baseline/best metrics, accepted/rejected experiments, verified/known-deviation/proposed/reverted items, open questions and unresolved human-review items. |

#### 0.1.3.1 Exact contract of `/loop/dev/challenge/run_all`

When triggered, `run_all` must behave as one complete autonomous development
campaign that challenges all aspects of Vangja, including the empirical
development evaluation matrix. The development datasets and four model families
in §0.1.6–§0.1.7 are part of the campaign, not a separate manually gated step.
All outputs are **development-only**; final benchmark/test datasets are added
later and are out of scope for this command.

1. **No interruptions, no pauses, no questions.** It must never ask the user
   for confirmation, clarification, approval, or next-step input. Ambiguities
   are resolved by: (a) the normative spec file, (b) this guide, (c) the
   reversal/behaviour ledger, and (d) if still unresolved, recording
   `needs_human_review`/`known-deviation` with evidence and continuing with
   other hypotheses. There are no human approval gates inside `run_all`.
2. **Full campaign lifecycle.** It must perform environment/dependency
   preflight, build/verify all frozen development fixtures, execute all
   automated structural/spec probes, run the full development baseline across
   all four model families and their designated datasets, seed/refresh the
   hypothesis backlog, iterate through candidate experiments, maintain the
   baseline/best-metrics matrix, update specs/ledger where justified, and
   produce a final campaign report. It must not stop after one pass, after one
   spec, or after fixing one bug.
3. **Long-running hypothesis-driven experimentation.** The campaign continues
   until its configured time/experiment budget expires (default 48-hour
   wall-clock budget unless `--hours`/`--until`/config overrides; `--hours 0`
   means no wall-clock cap, bounded by backlog and optional
   `--max-experiments`) or no productive hypotheses remain. For each selected hypothesis it must:
   - record the question, expected effect, target metric(s), and affected
     development cases;
   - snapshot the accepted baseline and affected files without git commits;
   - dispatch a fresh serial worker to inspect the relevant code/spec and
     implement the candidate change with tests/spec notes in a reversible way;
   - run structural tests/probes and targeted development model case(s) with
     the fast policy in §0.1.6.1;
   - run the applicable guardrail battery across all four model families and
     compare against the stored accepted baseline/best metrics;
   - inspect metrics, convergence/failure diagnostics, parameter summaries,
     and seasonality/component behavior via a serial analyst step;
   - accept only if the target improves beyond noise/tolerance and no guardrail
     case regresses beyond tolerance; otherwise restore the affected files from
     backup and record the negative result;
   - update the relevant spec, challenge log, `loop/BEHAVIOR_CHANGE_LEDGER.md`, and
     accepted `best_metrics` on acceptance; queue follow-up hypotheses when the
     result suggests them; then continue immediately.
4. **All four model families and development datasets are mandatory.** Every
   campaign establishes a fresh full baseline for Model 1–4 on their designated
   development datasets (§0.1.7) and reruns the full four-family matrix after
   any accepted change and at campaign checkpoints/finalisation. No family may
   be omitted because a probe passed or because a candidate seemed unrelated.
   Targeted experiments may run a relevant subset first, but the full guardrail
   battery is required before accepting a model-affecting change. Context
   series and development evaluation windows are handled exactly as specified
   in §0.1.6–§0.1.7, and all metrics are labelled development-only.
5. **Automatic fixing, re-challenging, and continuation.** For a failed
   structural probe, dispatch a diagnosis/remediation worker, apply the
   approved fix or revert using spec/ledger reversal instructions, add/update
   tests, update the spec/challenge log, and re-run affected probes. Repeat
   until the spec passes or the bounded remediation budget is exhausted
   (default: 3 distinct attempts per finding); exhaustion marks the item
   `blocked`, writes full evidence, and continues other work. Model/candidate
   failures follow the same bounded protocol: try justified candidate
   refinements, otherwise revert, record, and continue. Never stop the whole
   campaign because one finding is blocked.
6. **Acceptance and no-regression policy.** Current accepted behaviour is the
   baseline. A model-impacting candidate is accepted only when (a) it improves
   the target development metric(s) on the relevant dataset/model case(s), (b)
   the supported model family and full four-family guardrail battery show no
   regression beyond the recorded tolerance (deterministic MAP/MAPX ±5%, ADVI
   ±10%, MCMC ±15% unless a spec explicitly tightens it, with convergence and
   failure gates), and (c) its mathematical/identifiability rationale and
   expected failure modes are recorded. Apparent improvements within noise are
   retested with configured confirmation seed(s)/checks; if still ambiguous,
   the candidate is rejected or marked `needs_human_review` and does not
   replace the accepted baseline. Rejected candidate files are restored
   exactly from their pre-experiment backup/snapshot; accepted cumulative
   changes are the new baseline for subsequent experiments.
7. **Checkpointing, resumability, and long-run continuity.** At least after
   every experiment, and when a worker finishes, the orchestrator writes
   durable campaign state (hypothesis status, baseline/best metrics, patch
   artifacts, backups, decisions, remaining budget, pending hypotheses) and a
   checkpoint. If the Pi subagent context or process approaches its limit or
   configured chunk boundary, it checkpoints, finishes the current atomic
   experiment, and continues with a fresh successor orchestrator under the
   same campaign id; never run more than one active orchestrator. At a
   `--hours`/`--until` deadline or experiment limit, it finishes the current
   atomic experiment, writes the report/state, and exits gracefully; the next
   `run_all` resumes from the checkpoint without duplicating completed work.
   `--fresh` starts a new campaign id. The campaign never depends on the
   conversation remaining open or on user input.
8. **Invocation boundary, terminal condition and final report.** When a
   time/deadline budget or experiment cap ends an invocation while productive
   hypotheses or pending checkpoints remain, `run_all` finishes the current
   atomic experiment, writes the resumable report/checkpoint snapshot, sets
   `state.json` status to `paused_budget` (or `paused_checkpoint` if interrupted
   cleanly), exits gracefully with code `0`, and the next `run_all` resumes the
   same campaign id. The **campaign** reaches a terminal status only when the
   productive backlog is exhausted and the final full four-family guardrail
   matrix is run (`completed`), when blocked work remains
   (`completed_with_blocked`), or when preflight cannot run
   (`failed_preflight`). In all cases it must write
   `loop/dev/challenge/reports/challenge_report_<campaign-id>.md` plus a
   machine-readable `summary_<campaign-id>.json`, and update `state.json`. The
   report must contain the four-family development
   coverage matrix, baseline vs accepted-best metrics, accepted/rejected
   experiments with evidence paths, changed files/tests, reversions linked to
   `loop/BEHAVIOR_CHANGE_LEDGER.md`, `needs_human_review` items, open hypotheses,
   and an explicit development-only/no-final-test-results notice. Exit code is
   `0` for `completed` and for clean budget/checkpoint pauses
   (`paused_budget`/`paused_checkpoint`), non-zero for blocked/failure outcomes
   while still completing the report. Never commit or push.
9. **Never commit or push.** Neither `run_all` nor any challenge command may
   run `git commit`, `git push`, `git tag`, `git amend`, or otherwise create a
   git commit or remote push. All edits stay in the working tree for human
   review. Experiment snapshots, patches, backups, and checkpoints are file
   artifacts under `campaigns/`/`runs/`, never git objects or remote pushes.

### 0.1.4 Challenge matrix priorities

Every campaign baseline and every accepted candidate must cover these high-risk cross-cutting matrices. They are structural/contract gates that frame and support the empirical development experiments, not a replacement for them:

1. Shape matrix: every component × {complete, partial, individual} × n_groups ∈ {1, >1} × MAP/MCMC/VI predict and initvals.
2. Transfer matrix: every component × {None, parametric, prior_from_idata} × pooling × source-variable-present/absent × idata=None direct-definition fallback.
3. Composition matrix: {+, *, **} × {complete, partial, individual} × multi-group × MAP/MCMC × component-column/yhat units.
4. Data-validity matrix: valid/degenerate data (empty, all-NaN, zero maxabs, constant minmax, single timestamp, extra NaN columns, unsorted dates, duplicate dates, non-daily frequencies) × scalers × scale modes.
5. Reproducibility matrix: fixed int seed, Generator seed, multistart, NUTS/nutpie/numpyro, VI, prior/posterior predictive, predict_uncertainty — compare fit_info, map/trace artifacts, and repeated-run equality.
6. Math-sign/gradient matrix: every potential (trend slope quadratic, Fourier one-sided cap), clipping support boundaries, and transfer slopes on left/right delta_side using numeric finite differences against symbolic gradients.
7. Provenance/metadata matrix: fit_info, transfer summaries/digests, training-only cutoff behavior, data hash/cache behavior, and missing-variable reporting.
8. Docs/implementation matrix: every documented formula/signature/unit/default test that docs match code (e.g., Fourier regularization sign, Kelvin units, transfer t_scale_params, component constructor signatures).

### 0.1.5 Serially executed, context-bounded subagent orchestration for `run_all`

`run_all` must obey all of the following execution rules:

- **Exactly one active orchestrator.** Triggering `run_all` launches one
  orchestrator subagent through the Pi subagents extension. The parent/main
  session does not run probes, edit source files, read worker transcripts, or
  execute challenge work itself; it triggers the orchestrator and receives the
  final compact campaign report receipt. No second orchestrator may run
  concurrently. A fresh successor orchestrator may continue the same campaign
  only after the previous one has checkpointed and exited.
- **Everything runs serially.** The orchestrator dispatches at most **one**
  worker/analyst subagent at a time via the Pi subagents extension and waits
  for its completion before dispatching the next. Never launch a parallel batch
  of challenge workers, never run two probes/fixes/tests/models simultaneously
  in different workers, and never use background subagents for challenge work.
  The campaign's deterministic outer order is: preflight → fixture
  build/verification → full automated probe baseline → full four-family
  development model baseline → hypothesis-seeded iterative experiment cycles
  (targeted run → full guardrail run → analysis → accept/revert → spec/ledger
  update) → final full verification/coverage matrix → report. Within each
  stage specs/cases are sorted by stable id. All model runs, including all four
  families and all development datasets, are part of this serial queue.
- **One writer at a time.** Only the currently active worker may edit files in
  the repository or run mutating commands. Read-only probe/analyst/report
  workers are also serial. The orchestrator itself does not edit vangja source;
  it only manages campaign state, dispatches, verifies receipts, controls
  backups/rollback, and writes campaign metadata/reports.
- **Orchestrator context discipline.** The orchestrator must stay lean:
  - It reads only `specs/` front matter/normative summaries, campaign/state
    files (`campaign.json`, `hypotheses.jsonl`, `baselines.json`,
    `best_metrics.json`, `decisions.jsonl`), compact worker receipts, and
    `INDEX.md` — never full pytest logs, full probe stdout/stderr, notebook
    outputs, or full transcripts.
  - Every worker writes detailed logs, probe outputs, metrics, diagnostics and
    plots under the campaign/run directories and returns a compact structured
    receipt (`status`, `spec_id`/`experiment_id`, `summary` ≤ ~25 lines,
    `changed_files`, `tests`, `metrics_delta`, `guardrail_result`,
    `evidence_paths`, `recommended_action`, `blocked_reason`,
    `needs_human_review`). The orchestrator stores that receipt and references
    artifact paths instead of inlining them.
  - Experiment worker prompts receive only the relevant questionnaire/spec
    path, campaign/experiment directory, baseline snapshot/backup paths,
    fixture/manifest paths, target datasets/model cases and targeted source
    file list — not the whole conversation or all specs. Analyst prompts
    receive compact metric/diagnostic JSON and artifact paths.
  - The orchestrator maintains durable campaign state and reads it from disk
    instead of conversation memory. If its context exceeds the configured soft
    budget (e.g. 60% of its window) or its execution chunk ends, it checkpoints,
    finishes the current worker, and launches one fresh successor orchestrator
    under the same campaign id; never more than one active at a time.
- **Worker roles.** A read-only probe worker executes fixture/probe checks and
  writes artifacts. If probes fail, a fix worker (fresh context) may inspect
  the failing artifacts and modify code/tests/spec/ledger only within the
  authorised hypothesis/spec scope, then run targeted tests. An experiment
  worker implements a reversible candidate patch and runs its targeted
  development model cases. A read-only analyst/evaluator worker compares
  baseline vs candidate metrics, diagnostics, convergence/failure records,
  parameter summaries and seasonality/component behavior, checks guardrail
  constraints, and returns a structured accept/reject/refine recommendation.
  A read-only verify worker re-runs affected probes, tests and required model
  cases. All are separate serial invocations; no worker receives another
  worker's transcript.
- **Hypothesis backlog and replenishment.** The orchestrator seeds the backlog
  from the mandatory investigations in §0.1.7.1, open questions in
  `loop/BEHAVIOR_CHANGE_LEDGER.md` and specs, and code/spec review. After every
  experiment the analyst may add justified follow-up hypotheses. The backlog
  prevents repeating completed/rejected experiments, records dependencies and
  priorities, and lets the campaign run for hours/days without running out
  after the first pass. An exhausted backlog triggers one final analysis pass
  to look for new high-value questions; if none remain, the campaign ends
  cleanly with an empty-backlog report.
- **Checkpoints, candidate rollback, and ledger reversions.** Before each
  experiment/fix/revert, the orchestrator records the working-tree patch/hash,
  affected file backups and file hashes in the campaign experiment/checkpoint
  directory. A rejected or failed candidate is rolled back only from its
  pre-experiment backup, preserving unrelated pre-existing edits; an accepted
  candidate becomes part of the new accepted baseline. Reverts of previously
  accepted behaviour follow the exact old/new snippets and test updates
  documented in the spec and `loop/BEHAVIOR_CHANGE_LEDGER.md`; a revert is never a
  blind whole-file restore that drops unrelated fixed tests. No checkpoint
  mechanism may create a git commit or push to any remote.
- **No self-approval loopholes.** A worker may propose and apply a structural
  fix only if the failing check is recorded, tests/probes pass after the fix,
  and spec/challenge log/ledger are updated. A model-impacting change is not
  considered accepted merely because probes/tests pass: it requires the
  development experiment evidence and full guardrail result defined in
  §0.1.3.1/§0.1.8. If empirical status is only structural, the worker must not
  claim predictive improvement; it records “contract/structural only” and
  leaves the empirical question in the campaign backlog.
- **Long-run continuity and reporting.** The orchestrator periodically writes
  checkpoints and a resumable report snapshot after each experiment/decision.
  It does not require the parent session to remain active; if the campaign is
  restarted with the same campaign/run id, it resumes from the last checkpoint.
  Ambiguous hypotheses are marked `needs_human_review` without stopping other
  work; the final report lists them with exact evidence.

### 0.1.6 Canonical challenge datasets and frozen fixtures

The challenge loop must not guess or search for data. It uses the following
explicit development dataset definitions. Every real/synthetic dataset is
materialised once into a frozen snapshot/fixture with a SHA-256 manifest;
`run_all` verifies or builds all fixtures before running the baseline and
experimental model cases. Real network loaders are used only during fixture
preparation/cache validation; development model runs read the frozen local
snapshot/hash.

**Development-only rule.** Every dataset in this section is a development
dataset: its evaluation window may be inspected and used for debugging,
feature/model development and hypothesis comparison. In the tables below and
in model specs/runners, the column labelled “test” names the **development
evaluation window** (the held-out development evaluation part of the
development fixture), not a final benchmark/test dataset. No result computed
here may be reported as a final test-set result. Final benchmark datasets (roughly eight
additional datasets planned later) will be frozen and evaluated through the
separate `loop/test/dataset/...` family, which is out of scope for this guide.

| ID | Loader / fixture recipe | Exact shape and dates | Development split and roles (dev-only; “test” = development evaluation window) | Used by |
|---|---|---|---|---|
| `D-AIR` | `vangja.datasets.load_air_passengers()` snapshot | 144 monthly rows, `1949-01-01`..`1960-12-01` | Train first 132 rows (`[:-12]`), test last 12 rows (`[-12:]`, 1960) | Model 1 Prophet-like; inference methods |
| `D-PEYTON` | `vangja.datasets.load_peyton_manning()` snapshot | 2905 daily rows, `2007-12-10`..`2016-01-20` | Train `[:-365]` (2540), test last 365 days | Model 1 Prophet-like single/multi-series caveat |
| `D-MULTISTORE` | **Golden fixture** frozen from notebook-era `generate_multi_store_data(seed=42)` (old generator; see ledger `DATA-1`); current-generator contract tested separately | 5 series × 1826 daily rows, `2015-01-01`..`2019-12-31`; stores `store_north/south/east/west/central` | Per-series train `[:-365]` (1461), test last 365 | Model 1 Prophet-like multi-series sequential/simultaneous |
| `D-TIMESEERS` | **Golden fixture** frozen from notebook-era `generate_hierarchical_products(seed=42, include_all_year=True)` + notebook-era `remove_random_gaps` recipe (`np.random.seed(42)`, `n_gaps=4`, `gap_fraction=0.2`, except `all_year`) | 6 series; `2018-01-01`..`2019-12-31`; notebook counts: `summer_1=292`, `summer_2=146`, `summer_3=146`, `winter_1=146`, `winter_2=292`, `all_year=730` | Model 2 in-sample/gap evaluation uses full fixture; transfer split: origin `2019-01-01`, target train rows `ds < 2019-01-01` from gapped fixture, test rows `ds >= 2019-01-01` from clean generated snapshot; context `all_year` training rows `ds < 2019-01-01` | Model 2 TimeSeers; Models 3/4 transfer setup |
| `D-RADTKE` | `load_nyc_temperature()` clipped to sales range + `load_citi_bike_sales()` | Both 822 daily rows, `2013-07-01`..`2015-09-30`; source values are Kelvin (loader documents this; model scaling makes unit shape-invariant) | Sales train `ds < 2013-10-15` (106 days), test `ds >= 2013-10-15` (716 days); temperature notebook-parity context full 822 days (note: strict-cutoff variant uses only rows before train cutoff and is recorded separately) | Model 2/3/4 Tim Radtke |
| `D-SMARTHOME` | `load_kaggle_temperature(city="Boston", start_date="2014-01-01", end_date="2016-03-31", freq="D")`; test temperature `2016-04-01`..`2016-12-16`; `load_smart_home_readings(column=["Furnace 1 [kW]","Furnace 2 [kW]","Fridge [kW]","Wine cellar [kW]"], freq="D")` | Boston temp train 821 daily rows; appliance data 1404 rows = 4 series × 351 days (`2016-01-01`..`2016-12-16`) | Appliance train `ds < 2016-04-01` (91 days/series), test `ds >= 2016-04-01` (260 days/series); temperature train ends at cutoff `2016-03-31`, test temperature kept only for Model 4 test-frame parity | Models 2/3/4 smart home |
| `D-STOCKS` | `get_sp500_tickers_for_range("2012-09-01","2015-01-01", cache_path=...)`; `load_stock_data` with `split_date="2013-01-01"`: context `^GSPC` `window_size=1460`, `horizon_size=365`; targets `window_size=91`, `horizon_size=365`; canonical trading-day `interpolate=False` (also probe `interpolate=True` split-first separately) | Context train up to 2013-01-01 (trading days), test next 365 calendar days; targets train 91 calendar days/trading days, test 365 calendar days/trading days; notebook historical reference used `interpolate=True` and full universe; challenge canonical uses trading days and a frozen deterministic model subset | Universe availability recorded (missing/delisted tickers explicitly listed); development model subset `STOCKS_CHALLENGE_TICKERS = ["AAPL","MSFT","AMZN","GOOGL","META","BRK-B","JPM","XOM"]` filtered by availability/min 50 train observations; optional negative control context `GC=F` | Models 2/3/4 stocks |

Fixture rules:

- Frozen fixtures live under `loop/dev/challenge/fixtures/<dataset-id>/` with
  `fixture_manifest.json` recording exact recipe, source commit/hash, row
  counts, date range, columns, seed, and SHA-256. `run_all` verifies/builds all
  development fixtures at campaign start; every development model run must
  verify the manifest and never silently regenerate a drifted fixture.
- **Important synthetic-data drift:** the current working tree changed
  `generate_multi_store_data`, `generate_hierarchical_products`, and
  `remove_random_gaps` (ledger `DATA-1`, `UTIL-3`). For notebook-parity model
  references, freeze fixtures using the notebook-era/`HEAD` implementation;
  test the current generators in separate generator-contract specs. If a
  fixture hash differs from the approved manifest, `run_all` records a fixture
  finding and does not compare metrics across different data.
- Real dataset loaders may download during fixture preparation, but development
  model runs must be deterministic and offline-capable from the frozen
  snapshot. Loader/caching/provenance probes remain separate specs.
- All metrics, tables, plots and reports produced from these fixtures are
  labelled **development-only**. They may be used to accept/reject candidates
  and update accepted development best metrics, but never as final benchmark
  test-set evidence.

#### 0.1.6.1 Fast execution policy for dataset and model testing

Dataset/model testing is executed as individual serial cases either inside the
`run_all` development campaign or through an isolated manual command; it is not
batched in parallel and it is kept fast so the campaign can run for days:

- **One split/origin per case.** Every dataset/model case uses exactly the
  single development split/origin specified in this guide. No rolling origins,
  no multi-origin sweeps, and no walk-forward matrices. The canonical seed is
  `42`. If a candidate improvement is close to the noise/tolerance boundary, a
  bounded confirmation seed check (e.g. one or two additional fixed seeds such
  as `43`/`44`) may be recorded inside the same experiment; never run broad
  multi-seed/multi-origin sweeps in routine campaign work.
- **Stocks subset only.** Never fit models on the full S&P 500 universe (466
  tickers). Model cases use only the frozen `STOCKS_CHALLENGE_TICKERS` list in
  §0.1.6 (filtered by availability/minimum observations). Full-universe or
  `get_sp500_tickers_for_range` checks are loader/provenance probes only and
  load no models.
- **Fast inference defaults.** Routine model cases use MAP/MAPX. When a case
  needs a posterior source for `prior_from_idata` or a sampler check, use the
  fast NUTS configuration `method="nuts", nuts_sampler="nutpie",
  samples=500, tune=500, chains=2, cores=2, target_accept=0.9,
  random_seed=42` (or the smaller backend smoke when specifically testing the
  PyMC/NumPyro backends). Do not run the expensive notebook-scale
  `1000 samples × 4 chains` PyMC loops in routine challenge steps; the full
  notebook configurations and reference numbers remain historical sanity
  anchors and may only be run via an explicit human-triggered `--full` flag on
  the individual model command (or a campaign flag if explicitly budgeted).
  Per-case soft budget target is under a few minutes, never a
  multi-origin/universe sweep.
- **Automatic inclusion in `run_all`.** `run_all` must execute all development
  dataset checks and all 22 model cases as the campaign baseline, rerun targeted
  cases for each hypothesis, run the full four-family guardrail battery before
  accepting model-impacting changes and at campaign checkpoints/finalisation,
  and record all outcomes as development-only. The isolated manual commands
  `/loop/dev/challenge/dataset` and `/loop/dev/challenge/model` rerun one
  dataset/case on demand using the same runner and ledger/acceptance rules, but
  they are optional conveniences, not a prerequisite for `run_all`.
- **No silent failures or regressions.** Every failed fit, excluded
  target/series/origin, unavailable fixture, timeout, non-finite result or
  convergence-gate failure is recorded in the experiment/campaign result files
  and report; the campaign continues with other hypotheses rather than
  stopping. Model-affecting candidates that fail or regress are reverted from
  their pre-experiment backup.

### 0.1.7 Canonical four model families and reference challenges

The challenge system must always cover all four model families below. Each
family has its own model spec(s) under `specs/models/` with the full
mathematical definition and rationale. The tables below are the implementation
source of truth for development datasets, model construction, fit calls,
metrics and initial gates.

All model cases below are executed by `run_all` as part of the autonomous
development campaign: all 22 cases form the baseline coverage matrix, targeted
cases are rerun for each hypothesis, and the full four-family guardrail battery
is required before accepting a model-impacting change and at campaign
checkpoints/finalisation. The isolated `/loop/dev/challenge/model <case-id>`
command reruns one case on demand using the same runner/rules; it is not a
manual prerequisite for `run_all`. All cases use one development split/origin
only, follow the fast configuration policy in §0.1.6.1 (stocks use only
`STOCKS_CHALLENGE_TICKERS`; no multi-origin sweeps), and never commit or push.
For all model runs:

- Pass explicit `random_seed=42` unless a spec/experiment explicitly records a
  bounded confirmation seed; for NUTS pass `target_accept=0.9` (or the recorded
  value); never pass `step` with `nuts_sampler`.
- Record `fit_info`, seed/sampler settings, data/fixture hash, package
  environment fingerprint, and all metrics/diagnostics in the campaign
  experiment/run manifest.
- Standard metrics are MSE/RMSE/MAE/MAPE via `vangja.utils.metrics`; development
  comparison also records `relative_mae` (median across target×origin units,
  persistence-MAE `< 1e-3` excluded) and persistence baseline. All reported
  metrics from these datasets are **development-only**, not final benchmark
  test-set results.
- **Initial reference gates and acceptance tolerances:** the notebook reference
  numbers in the tables are initial sanity/calibration anchors. These are
  **one-sided sanity gates for lower-is-better errors (MSE/RMSE/MAE/MAPE)**:
  deterministic MAP/MAPX must not be worse than the stored accepted
  reference/best by more than 5% relative; ADVI by more than 10%; MCMC by more
  than 15% and must satisfy convergence gates. A model that is *better* than
  the reference is never rejected for over-improvement. Qualitative/ranking
  invariants (e.g. multiplicative better than additive on Air Passengers,
  transfer better than no-transfer) are hard gates. These gates prevent
  accidental breakage; they do not by themselves constitute an improvement.
- **Improvement and monotonic best metrics:** accepted per-model `best_metrics`
  and the baseline matrix are monotonic and updated only by an accepted
  experiment. A new code version must not regress the stored best beyond
  tolerance on any dataset/model in any of the four families. A candidate
  hypothesis is accepted only when it improves its declared target
  development metric(s) beyond noise/tolerance **and** the guardrail battery
  (all four families on their designated datasets) shows no regression.
  Improvements are recorded in the model/component spec with experiment
  artifact paths, seed/config, and code working-tree hash, and then update the
  stored best metrics. A regression or unproven improvement is a challenge
  rejection that restores the candidate backup and continues the campaign.

#### Model 1 — Prophet-like model (basis gate)

**Definition:** only `LinearTrend` (or `FlatTrend` if explicitly specified) and
`FourierSeasonality`; no constants, no hierarchical/partial pooling, no
transfer learning, no `idata`, no context group. Multiple series may use
`pool_type="individual"` but not partial pooling. This is the package's
foundation: if this family fails its reference checks, the loop must revert the
offending behaviour change before anything else.

| Case | Dataset | Exact model and fit | Reference / gate |
|---|---|---|---|
| `M1-AIR-ADD` | `D-AIR` | `LinearTrend() + FourierSeasonality(365.25,10) + FourierSeasonality(7,3)`; `fit(train, method="mapx")`, `predict(horizon=365, freq="D")`, `metrics(test,future,"complete")` | Notebook reference: MSE 1988.497, RMSE 44.593, MAE 34.349, MAPE 0.067574 (tolerance ±5%) |
| `M1-AIR-MULT` | `D-AIR` | `LinearTrend() ** (FourierSeasonality(365.25,10) + FourierSeasonality(7,3))`; same split/predict/metrics | Notebook reference: MSE 629.011, RMSE 25.080, MAE 21.254, MAPE 0.042670; must beat additive by large margin (±5%) |
| `M1-AIR-INFER` (also records 95% interval diagnostics) | `D-AIR` | `create_model()` multiplicative; compare `mapx`, `map`, `advi` (`n=50000,samples=1000`), `nuts` (`samples=1000,tune=1000,chains=4,cores=4`, `target_accept=0.9`, `random_seed=42`) | Reference mapx 629.011/25.080/21.254/0.042670; map 648.634/25.468/21.180/0.042348; advi 490.517/22.148/19.328/0.040094; nuts 698.054/26.421/22.330/0.044714 (tolerances above; NUTS diagnostics gates) |
| `M1-PEYTON` | `D-PEYTON` | `LinearTrend() + FourierSeasonality(365.25,10) + FourierSeasonality(12,5) + FourierSeasonality(7,3)`; train `[:-365]`, predict `horizon=365,freq="D"` | Notebook sequential reference: MSE 0.302963, RMSE 0.550421, MAE 0.431980, MAPE 0.055724 (±5%) |
| `M1-MULTI-SEQ/SIM` | `D-MULTISTORE` | Sequential per store: `LinearTrend(15)+FS(365.25,10)+FS(7,3)`, `method="mapx"`; simultaneous: same components with `pool_type="individual"` on LT/FS and `delta_pool_type="individual"`, `fit(train_combined, method="mapx", scale_mode="individual")`; per-series test metrics | Notebook reference per-series metrics for sequential and simultaneous (see notebook 03 table; e.g. store_north sequential 65.589/8.099/6.451/0.0342, simultaneous 65.489/8.093/6.445/0.0342; tolerance ±5%; simultaneous must be within ~5% of sequential and not wildly slower than sequential) |
| `M1-CAVEAT` | `D-AIR` + `D-PEYTON` combined | `LinearTrend(pool_type="individual", delta_pool_type="individual") + FS(365.25,10,p_individual)+FS(12,5,p_individual)+FS(7,3,p_individual)`, fit combined train `method="mapx", scale_mode="individual"`, predict horizon 730 D, filter with `filter_predictions_by_series`, rename group column to `yhat_0`, evaluate sequentially vs simultaneously | Notebook reference sequential Air: 2026.911/45.021/34.405/0.071895; Peyton: 0.302963/0.550421/0.431980/0.055724; simultaneous Air: 2625.194/51.237/36.073/0.071156; Peyton: 0.893486/0.945244/0.875799/0.114976. Check expected dilution direction (simultaneous is worse for long-gap series), not that it matches sequential |

#### Model 2 — TimeSeers-like hierarchical model

**Definition:** hierarchical/partial pooling models using `LinearTrend`,
`FlatTrend`, `FourierSeasonality`, and constant components (`UniformConstant`,
`NormalConstant`, `BetaConstant`). No context-transfer prior is required for
this family. Must run both synthetic Timeseers fixture and Tim Radtke
hierarchy-only scenario; all constants must be challenged, with a written
rationale in each spec about when each constant should be used.

Required synthetic (`D-TIMESEERS`) configurations, fit with
`method="mapx", scale_mode="individual", sigma_pool_type="individual"` and
`predict(horizon=0, freq="D")`/in-sample observed-data metrics as in notebooks
05/06:

| Variant | Exact model | Reference / gate |
|---|---|---|
| `M2-INDIVIDUAL` | `LinearTrend(n_changepoints=10,pool_type="individual",delta_pool_type="individual") + FS(365.25,5,pool_type="individual") + FS(7,2,pool_type="individual")` | Notebook 05 individual metrics: summer_1 20102.98/141.78/114.20/0.02086, summer_2 8165.11/90.36/73.27/0.03173, summer_3 34680.25/186.23/144.63/0.02154, winter_1 12182.27/110.37/90.46/0.04843, winter_2 27768.03/166.64/131.74/0.02631, all_year 10138.69/100.69/79.73/0.01781 (±5%) |
| `M2-PARTIAL` | `LinearTrend(n_changepoints=10,pool_type="partial",delta_pool_type="partial",shrinkage_strength=10) + FS(365.25,5,pool_type="partial",shrinkage_strength=1000) + FS(7,2,pool_type="partial",shrinkage_strength=1000)` | Notebook 05 partial metrics (±5% vs the listed partial table; summary mean RMSE 133.49/MAE106.82/MAPE~0.03); gap smoothness/ranking checked |
| `M2-UNIFORM` | Same partial model but with notebook convention `LinearTrend(...)+UniformConstant(-1,1,pool_type="individual") ** FS(365.25,5,pool_type="partial",shrinkage_strength=1000)+FS(7,2,pool_type="partial",shrinkage_strength=1000)`; **also test the raw `*` variant**; test `UniformConstant(pool_type="partial",shrinkage_strength=1000)` both unanchored and with `shared_anchor` (e.g. inside bounds), including `n_groups=1` and `n_groups>1` | Notebook 06 With-UC metrics (computed with stored notebook `**` code): summer_1 140.464/113.067/0.020632, summer_2 89.862/73.439/0.031606, summer_3 186.548/145.915/0.021720, winter_1 110.110/90.502/0.048353, winter_2 164.964/129.343/0.025819, all_year 99.800/79.536/0.017768 (±5%); mean RMSE must be ≤ without-UC reference within tolerance. Raw `*` and anchored variants have separate recorded metrics/semantics (see §0.1.7.1). |
| `M2-NORMAL` | Replace `UniformConstant` in `M2-UNIFORM` with `NormalConstant(mu=0,sd=1,pool_type="individual")` (and partial/`shrinkage_strength=1000` variant); test both `NormalConstant ** FS` and `NormalConstant * FS`; also investigate whether a `shared_anchor` analogue is meaningful/needed (see §0.1.7.1) | Must converge/finite, record per-series metrics, scale/sign/identifiability behavior and compare to `M2-UNIFORM`/`M2-PARTIAL`; spec must record rationale: unbounded signed scale vs bounded Uniform and whether anchor is unnecessary/ineffective/needed. |
| `M2-BETA` | Replace with `BetaConstant(lower=-1,upper=1,alpha=1,beta=1,pool_type="individual")` (and partial/`shrinkage_strength=1000`, plus positive-interval `lower=0,upper=1,alpha=beta=2` probe); test both `**` and `*`; investigate whether a `shared_anchor` analogue is needed or expressible in Beta-space | Must converge/finite, record metrics/sign/clipping/DGP support; spec rationale: bounded shape-scaled constant, sign flip only when interval spans zero, and whether anchor equivalent is useful. |
| `M2-TREND` | Replace `LinearTrend` in `M2-PARTIAL` with `FlatTrend(pool_type="partial",shrinkage_strength=10)` and compare against `LinearTrend`; test both on synthetic data | No reference number; must run/converge and record whether flat trend is adequate; spec records use criterion |
| `M2-RADTKE-HIER` | `D-RADTKE`: combined `temperature` (822 rows, series=`temperature`) + `bike_sales` train (106 rows); `FlatTrend(pool_type="individual") + FS(365.25,6,partial,shrinkage_strength=10) + FS(91.31,4,partial,shrinkage_strength=10) + FS(30.44,3,partial,shrinkage_strength=10) + FS(7,3,partial,shrinkage_strength=10)`, no `tune_method`/no `idata`, fit `mapx, scaler="minmax", scale_mode="individual", sigma_pool_type="individual"`, `predict(horizon=0,freq="D")`; evaluate bike_sales test | Must converge and beat single-series baseline on bike-sales test relative MAE/metrics; establish and store the hierarchy-only baseline; also test Uniform/Normal/Beta constant and LinearTrend-vs-FlatTrend variants here with same data/metrics |

**Constant rationale requirement:** the `M2-*` spec must be verbose and
mathematically justify:
- `UniformConstant`: bounded signed seasonal multiplier; hard support
  `[lower,upper]`, useful for opposite-sign groups/timeseers sign flipping;
  clipping and anchor identifiability caveats.
- `NormalConstant`: unbounded signed multiplier/offset; useful when no hard
  bounds are justified and a Gaussian prior is desired; risks weak
  identifiability/scale symmetry with free Fourier coefficients in raw
  products.
- `BetaConstant`: bounded `[lower,upper]` with shape `alpha,beta`; useful for
  asymmetric/bounded scale factors (positive interval) or flexible
  U-shaped/bell-shaped shrinkage; when interval spans zero it can flip sign,
  but shape is in Beta-space and clipping differs from Uniform.
The loop should compare their empirical metrics, convergence/identifiability,
and record when each should be selected.

#### 0.1.7.1 Mandatory constant-operator and `shared_anchor` investigation

The notebooks are inconsistent about how a constant multiplies Fourier
seasonality: notebook 06 code uses the centered product
`UniformConstant ** FourierSeasonality` (mathematically `c * (1 + f(t))`),
while its prose and some notebook cells (e.g. smart-home model cell) use raw
`UniformConstant * FourierSeasonality` (`c * f(t)`). The challenge loop must
not assume either silently:

1. **Investigate the operator convention first.** For `UniformConstant`,
   `NormalConstant`, and `BetaConstant`, run matched models with both `**` and
   `*` on the same dataset/split/config. Record the exact notebook cell/version
   that uses each form, the extra additive level term introduced by `**`
   (`c` added to the trend), the resulting intercept/scale/sign identifiability,
   fitted constants and seasonal amplitudes, and metric differences. The model
   spec must state which convention is canonical for vangja and document any
   resulting notebook/doc correction. Reference notebook metrics must be
   compared using the same operator that produced that notebook run; `**`
   parity remains a required challenge variant even where the stored notebook
   likely used `*`.
2. **Debug and challenge `UniformConstant` `shared_anchor`.** Test anchored
   partial pooling (`shared_anchor` inside `[lower,upper]`, nonzero) versus
   unanchored partial/complete/individual pooling with both `**` and `*`.
   Verify:
   - mathematical meaning of `c_shared = anchor`, centered offsets for
     `n_groups > 1`, singleton behavior, clipping, and initvals;
   - whether the anchor actually breaks the scale/sign gauge or merely moves
     it into the intercept/level term under `**`;
   - whether it changes fit quality, convergence, identifiability, or
     no-groups/one-group behavior;
   - whether current implementation has bugs or needs modification. If a bug
     or improvement is found, the worker may modify the component only with a
     dedicated spec update, regression tests, mathematical justification, and
     `loop/BEHAVIOR_CHANGE_LEDGER.md` reversal instructions.
3. **Challenge NormalConstant/BetaConstant equivalently.** Run both `**` and
   `*`, complete/partial/individual, and local/transfer variants where
   applicable. Investigate mathematically and empirically whether adding a
   `shared_anchor`-like parameter makes sense:
   - `NormalConstant` is unbounded; determine whether anchoring a hierarchical
     normal mean is meaningful or unnecessary and how it interacts with the
     scale/sign symmetry of a raw product;
   - `BetaConstant` lives on a scaled Beta support; determine whether an
     anchor in `[lower,upper]`/Beta-space would improve identifiability or if
     the bounded support/Beta shape already provides enough structure;
   - test and report both conclusions and metric/identifiability evidence.
   Do **not** add a new `shared_anchor` API to Normal/Beta without a spec
   justifying it, tests, and a ledger reversal path; “not needed” is a valid
   documented outcome if supported by probes.
4. Record the findings and decisions in the relevant component/model specs
   and update accepted best metrics when an improvement is accepted. These
   investigations are mandatory first-class `run_all` campaign hypotheses:
   they must execute actual development dataset/model experiments comparing
   the variants (not merely structural probes), with both `**` and `*`,
   anchored/unanchored and Normal/Uniform/Beta variants as applicable. The
   isolated `/loop/dev/challenge/model` command may rerun one variant, but
   `run_all` owns the full investigation, analysis and accept/revert cycle.

#### Model 3 — Transfer learning within targets (no context group in target likelihood)

**Definition:** fit a source model on the long context series; transfer its
posterior to the target model using `parametric` and `prior_from_idata`
(`idata=source.trace`, `t_scale_params=source.t_scale_params`), while the long
context series is **not** included in the target model likelihood/data
(no concatenated context group and no `include_source_in_target=True`). All
components/constants/regularization are allowed; use NUTS/VI source posteriors
(never MAP) for `prior_from_idata`; never use mean-field ADVI as covariance
evidence.

Required dataset cases:

| Case | Dataset and frames | Source/target model | Reference / gate |
|---|---|---|---|
| `M3-RADTKE` | `D-RADTKE`: source `temp_df` 822 days; target `sales_train` 106 days, test 716 days | Source `FlatTrend() + FS(365.25,6)` fit `nuts` scaler minmax; baseline target `LinearTrend(5)+FS365.25(6)+FS91.31(4)+FS30.44(3)+FS7(2)` no transfer; transfer target `FlatTrend() + FS(365.25,6,tune_method=method)+FS91.31(4)+FS30.44(3)+FS7(3)` fit `mapx, scaler=minmax, idata=temp.trace, t_scale_params=temp.t_scale_params`; filter predictions to sales train+test dates; evaluate test | Notebook 07/08 references: baseline MSE3563.91/RMSE59.70/MAE52.58/MAPE2.86; parametric transfer MSE472.83/21.74/17.34/0.90; `prior_from_idata` MSE473.96/21.77/17.36/0.90 (±5–10%; transfer must beat baseline strongly) |
| `M3-SMARTHOME` | `D-SMARTHOME`: source Boston temp train 821 days (2014-01-01..2016-03-31); target 4 appliance series train 91d (<2016-04-01), test 260d; no context in target likelihood | Source `FlatTrend(intercept_mean=0.5,intercept_sd=0.1)+FS(365.25,5,beta_sd=1.5)` fit nuts scaler minmax; target `FlatTrend(0.5,0.1,pool=individual) + UniformConstant(-1,1,pool=partial,shrinkage=1) ** FS(365.25,5,beta_sd=1.5,pool=partial,tune_method=method,loss_factor_for_tune=1,shrinkage=1) + FS(7,3,beta_sd=1.5,pool=partial,shrinkage=1)`; also run the raw `*` variant and note notebook 01 cell currently uses `*` while the investigated notebook convention is `**`; fit `mapx, scaler=minmax, scale_mode=individual, sigma_pool_type=individual, idata=temp.trace, t_scale_params=temp.t_scale_params`; evaluate appliance test rows | Establish baseline vs target-only no-transfer; require transfer to improve (or not regress beyond tolerance) on median relative MAE/standard metrics; record both parametric/pfi; also run Uniform/Normal/Beta constants as target components |
| `M3-STOCKS` | `D-STOCKS`: source `^GSPC` maxabs complete model; target frozen `STOCKS_CHALLENGE_TICKERS` trading-day data; no context group | Source `build_source_model` from fixed runner: `LinearTrend(n_changepoints=25,slope_sd=5,intercept_sd=5,delta_side="right",pool_type="complete",delta_pool_type="complete") ** (FS(365.25,6,beta_sd=5,pool_type="complete")+FS(7,3,beta_sd=5,pool_type="complete"))`, fit NUTS nutpie 2 chains 500/500 target_accept=0.9 seed42 (or MAPX for fast smoke only with explicit record); target canonical arms `main` and `transfer_only` from fixed config: LT partial/individual, `n_changepoints=25`, `delta_side="right"`, `tune_method="prior_from_idata"`, `loss_factor_for_tune=1`, shrinkage100; yearly `FS(365.25,6,beta_sd=5,partial/individual,tune_method="prior_from_idata",shrinkage=10000/100)`; weekly `FS(7,3,beta_sd=5,pool_type="individual",tune_method=None)`; `fit(target_train, scaler="maxabs", scale_mode="complete", sigma_pool_type="individual", t_scale_params=source.t_scale_params, idata=source.trace, method="mapx")` | Matched baselines `target_only` (no transfer/individual) and `no_transfer` (partial/no transfer) must be compared; transfer must improve median relative MAE vs matched control or be recorded as regression; convergence/finite checks; record availability/dropped tickers |
| `M3-SYNTHETIC` | `D-TIMESEERS` transfer split (§0.1.6): context `all_year` rows `ds < 2019-01-01`; target training rows `ds < 2019-01-01` from gapped fixture for 5 non-all_year products; test clean rows `ds >= 2019-01-01` | Source `FlatTrend(pool_type="complete") + FS(365.25,3,pool_type="complete")` fit NUTS/nutpie 500/500 2 chains target_accept=0.9 scaler minmax seed42; target `FlatTrend(pool_type="partial",shrinkage_strength=10) + FS(365.25,3,pool_type="partial",shrinkage_strength=10,tune_method=method)+FS(7,2,pool_type="partial",shrinkage_strength=10)` fit `mapx, scaler=minmax, scale_mode=individual, sigma_pool_type=individual, t_scale_params=source.t_scale_params, idata=source.trace`; test metrics on 5 products | Must beat target-only no-transfer baseline on median relative MAE for each transfer method; constants/options variants recorded; no context rows in target likelihood |

Required transfer/component probes across Model 3: run both `parametric` and
`prior_from_idata` for the main target cases; test `loss_factor_for_tune=0` vs
`1` (trend and seasonality separately), `shift_for_tune=False` vs `True` with
transfer, `delta_side="left"` vs `"right"` for trend contexts, `override_*`
parameters (e.g. posterior mean/sd override), missing-source-variable
reporting/no-silent-drop, and source models with Uniform/Normal/Beta constants
if those components are transferred. Record results and rationale in specs.

#### Model 4 — Transfer learning + hierarchical co-learning (context included)

**Definition:** same datasets as Model 3, but the long context series is now
included as an additional group in the target model likelihood together with
the short target series, alongside posterior transfer. Test both package
`include_source_in_target=True, source_data=context_train_df` and explicit
manual concatenation; they must produce equivalent group predictions after
mapping group codes/series names. Context series is excluded from target
aggregate metrics. Use partial pooling where specified and validate scale
modes/time scaling.

| Case | Dataset and frames | Model and fit | Reference / gate |
|---|---|---|---|
| `M4-RADTKE` | `D-RADTKE` combined `hier_df`: `temperature` 822 rows (`series="temperature"`) + `bike_sales` train106 (`series="bike_sales"`); test bike_sales716 | Notebook 08 `hier_model`: `FlatTrend(pool_type="individual") + FS(365.25,6,pool_type="partial",tune_method="prior_from_idata",shrinkage_strength=10) + FS(91.31,4,partial,shrinkage=10) + FS(30.44,3,partial,shrinkage=10) + FS(7,3,partial,shrinkage=10)`; fit `mapx, scaler="minmax", scale_mode="individual", sigma_pool_type="individual", idata=temp_model.trace, t_scale_params=temp_model.t_scale_params`; `predict(horizon=0,freq="D")`; evaluate bike_sales test | Notebook 08 reference: MSE459.83, RMSE21.44, MAE17.05, MAPE0.88 (±5%; must beat M3 transfer-only/baseline in that notebook-like hierarchy); verify `include_source_in_target` equivalence |
| `M4-SMARTHOME` | `D-SMARTHOME` train frame = `smh_train_df` (4 appliances, 91d) + `temp_train_df` (Boston 821d, `series="Temperature"`) and test frame = `smh_test_df` + `test_temp_df` (`series="Temperature"`); toy equivalent package path source_data=temp_train_df | Notebook 01 `create_smh_model` (investigate `UniformConstant ** FS` convention and also test the stored notebook `*` variant): `FlatTrend(intercept_mean=0.5,intercept_sd=0.1,pool_type="individual") + UniformConstant(lower=-1,upper=1,pool_type="partial",shrinkage_strength=1) ** FS(365.25,5,beta_sd=1.5,tune_method="prior_from_idata",pool_type="partial",loss_factor_for_tune=1,shrinkage_strength=1) + FS(7,3,beta_sd=1.5,pool_type="partial",shrinkage_strength=1)`; fit `mapx, scaler="minmax", scale_mode="individual", sigma_pool_type="individual", idata=temp_model.trace, t_scale_params=temp_model.t_scale_params`; evaluate test_df with metrics pool_type partial; also fixed-study config `main` variant | Notebook/fixed smart-home best reference per-series metrics: Boston 10.758/3.280/2.563/0.3255; Fridge 0.000159/0.012626/0.009965/0.1498; Furnace1 0.003007/0.054832/0.042064/0.8571; Furnace2 0.003327/0.057678/0.039975/0.3552; Wine cellar 0.000508/0.022540/0.013687/0.2473 (±10% because sampling/version; also require no explosion and sane diagnostics); test all constants variants as in Model 2 for target appliances with context group |
| `M4-STOCKS` | `D-STOCKS`: target stocks + context `^GSPC` included as extra series group; evaluate only target stocks (never include context in aggregate) | Fixed study `context_group` and `combined` configs: `LinearTrend(n_changepoints=25,slope_sd=5,intercept_sd=5,delta_side="right",pool_type="partial",delta_pool_type="complete",tune_method=None/prior_from_idata,shrinkage_strength=100,loss_factor_for_tune=1) ** (FS(365.25,6,beta_sd=5,pool_type="partial",tune_method=None/prior_from_idata,shrinkage_strength=10000)+FS(7,3,beta_sd=5,pool_type="individual",tune_method=None))`; fit same settings as M3 plus `include_source_in_target=True, source_data=smp_train` (and manual concat parity) | Compare `context_group` vs `no_transfer` and `combined` vs `transfer_only/main`; context group included in likelihood but excluded from target metric aggregation; record relative MAE/metrics, availability, no silent drops; no regression beyond tolerance on stored best |
| `M4-SYNTHETIC` | `D-TIMESEERS` strict transfer split same as M3; add `all_year` context training rows (`ds < 2019-01-01`) as an extra group in target likelihood (`include_source_in_target=True, source_data=context_train`) | Same target model architecture as `M3-SYNTHETIC` but `include_source_in_target=True`, partial pooling across target products + context; optionally also fit `no_transfer + context group` to separate hierarchy/co-learning effect; fit `mapx` minmax scale_mode individual sigma individual t_scale_params=source.t_scale_params | Must run both with and without posterior transfer; context group excluded from target aggregates; compare target product metrics to M2/M3 baselines; context group can improve shared yearly seasonality; record group mapping and equivalence manual concat vs package path |

#### Cross-cutting model/behaviour probes for all four families

The challenge system (automated `run_all` probes plus `run_all` development
dataset/model baseline, targeted experiments, guardrail batteries and isolated
manual reruns using the same runners) must also cover:
- shape/pooling/transfer/composition/data-validity/sign-gradient/reproducibility
  probes from §0.1.4;
- every item in `loop/BEHAVIOR_CHANGE_LEDGER.md` with a model-impacting status,
  comparing old vs new when empirically flagged (especially LinearTrend
  partial param delta prior, Fourier `shift_for_tune`, component-column units,
  synthetic generator/gap removal, prediction grid, uncertainty seeds);
- docs/implementation consistency probes for all formulas, signs, component
  signatures, units, and reference tables in this guide.

### 0.1.8 `run_all` autonomous campaign execution order and decision algorithm

`run_all` is a single serial, resumable, development-only research campaign.
It covers both the structural/spec challenge items and the empirical
dataset/model challenge items. All model runs, experiments and analyses are
development-only; final benchmark/test datasets are out of scope.

**Campaign order (serial):**

1. **Preflight and campaign setup:** create/load `campaign-id`, initialise or
   resume `state.json` and `campaigns/<campaign-id>/`, record working-tree
   patch/hash, environment fingerprint, `uv lock --check`, dependency imports
   (`pytensor.link.numba.dispatch`), syntax/import check, and read all spec
   files and open hypotheses. No source edits. Never run git commit or git
   push.
2. **Fixture preparation/verification:** build or verify every frozen
   development fixture manifest/hash in §0.1.6. Any fixture drift is a recorded
   finding; metrics are never compared across different fixture hashes.
3. **Structural/contract baseline:** run the package test suite, new
   challenge-loop tests, and all automated spec probes (shapes, operators,
   validation, loaders unit contracts, provenance, reproducibility,
   sign/gradient, diagnostics, docs/API). Each probe goes through
   run→diagnose→fix/revert→verify→record. Fixes that affect model behaviour are
   queued for empirical validation in the experiment phase.
4. **Full development baseline matrix:** run **all 22 model cases across all
   four model families** on their designated development datasets (§0.1.7)
   using the fast policy (§0.1.6.1), recording metrics, diagnostics, fit_info,
   fixture/environment hashes and failure/availability files. Establish or
   load `baselines.json` and `best_metrics.json`. Every family and dataset case
   must be attempted; failures are recorded and become hypotheses, not silent
   omissions.
5. **Seed/refresh hypothesis backlog:** combine:
   - mandatory investigations in §0.1.7.1 (including `shared_anchor`,
     constant `**` vs `*`, Normal/Beta anchors/transfer, Uniform anchors);
   - every empirical/open item in `loop/BEHAVIOR_CHANGE_LEDGER.md` and spec §8
     (e.g. LinearTrend partial-parametric delta prior Normal vs Laplace,
     Fourier `shift_for_tune`, regularization potentials, initvals, predictor
     grid, noise pooling, transfer/context-group semantics, scaling, seeds);
   - questions generated by inspecting code/specs/diagnostics/failures;
   - follow-up hypotheses proposed by the analyst after each experiment.
   Deduplicate against completed/rejected experiments; prioritise by expected
   impact on the four model families and open-risk severity. Record each
   hypothesis with id, area, target case(s)/metric(s), guardrail battery,
   expected direction, priority and status.
6. **Iterative autonomous experiment loop:** while within the configured
   campaign budget/deadline/experiment cap and a productive hypothesis exists:
   a. Select the next hypothesis and create `experiments/<experiment-id>/`;
      record the accepted baseline working-tree snapshot/hashes and affected
      file backups (never git commits). Record allowed files and rollback plan.
   b. Dispatch one fresh serial worker to inspect the relevant code/spec and
      implement a minimal reversible candidate patch plus required
      tests/spec/ledger notes. Structural tests/probes run first; if they fail
      and the hypothesis is a bug/contract challenge, use bounded remediation
      (default 3 attempts). Do not stack this candidate on another
      unvalidated candidate.
   c. Run targeted development dataset/model case(s) for the hypothesis in
      fast mode (single split/origin, frozen stocks subset, canonical seed 42;
      optional bounded confirmation seed only for close calls) and store
      metrics/diagnostics/artifacts. If targeted metrics fail to improve or
      show failure/explosion, reject/revert immediately and log the negative
      result (unless the hypothesis only predicts equivalence/no-regression and
      that is its explicit criterion).
   d. If the targeted result is promising (or the hypothesis is a mandatory
      constant/operator/anchor investigation), run the guardrail
      battery: all four model families on their designated development
      datasets, plus all other cases that share affected components/operators.
      Compare against the stored baseline/best metrics with the tolerance and
      convergence/failure gates in §0.1.7. No family may be skipped.
   e. Dispatch one serial read-only analyst/evaluator worker. It inspects
      baseline-vs-candidate metrics, per-series/per-origin results, fit
      failures, convergence diagnostics, parameter/prior summaries, component
      contributions and seasonality shapes/predictions (including plots/tables
      saved as artifacts) and returns a structured verdict:
      `accept`, `reject`, `refine`, or `needs_human_review`, with evidence.
   f. Decide using the policy in §0.1.3.1(6):
      - `accept`: keep the candidate working-tree edits; update
        `best_metrics.json`, baseline matrix, relevant spec §3/§8/§10,
        `loop/BEHAVIOR_CHANGE_LEDGER.md` with exact old/new reversal instructions
        and development evidence, and queue any follow-ups. The accepted state
        becomes the new baseline for subsequent experiments. For a cumulative
        accepted change, rerun/confirm the full four-family guardrail matrix
        as required by the acceptance policy.
      - `reject`: restore only the frozen pre-experiment file backups (not a
        blind git checkout), mark the hypothesis rejected with metrics/reason,
        preserve the patch/evidence for history, and continue to the next
        hypothesis. If acceptance criteria are still ambiguous, `refine` may
        queue a bounded follow-up hypothesis; do not merge it into the current
        candidate.
      - `needs_human_review`: do not change accepted behaviour; record evidence
        and exact question, and continue other hypotheses.
   g. Checkpoint campaign state after every experiment (metrics, patches,
      backups, decisions, remaining budget, updated backlog) and continue
      immediately. A blocked/failed experiment never stops the campaign;
      bounded attempts and rollback are recorded.
7. **Budget/deadline handling:** when a `--hours`/`--until` deadline, max
   experiment count, or context-chunk boundary is reached, finish the current
   atomic experiment, checkpoint, write the resumable report snapshot and stop
   cleanly; never leave a candidate half-accepted or unbacked. A later `run_all`
   with the same campaign id resumes from the checkpoint. If the productive
   backlog is exhausted, run one analyst scan for high-value follow-up
   questions; if none, the campaign ends normally.
8. **Final verification and report:** run full pytest, affected integration
   checks, docs smoke where configured, all changed structural spec gates, and
   a final full four-family development coverage matrix if any accepted change
   occurred since the last full run. Write the run/campaign manifest, summary,
   `challenge_report_<campaign-id>.md`, `summary_<campaign-id>.json`,
   `INDEX.md`/state terminal statuses, and update `state.json`. The report must
   clearly label all metrics as **development-only**, list baseline vs
   accepted-best metrics by model family/dataset, accepted and rejected
   experiments with artifact paths, changed files/tests, reversions linked to
   `loop/BEHAVIOR_CHANGE_LEDGER.md`, open/blocked/`needs_human_review` hypotheses,
   every failure/exclusion/availability record, and the coverage matrix. No
   source change may remain untested or outside a spec/ledger link. Never
   commit or push anything.

**Remediation and model-regression pseudocode (all calls serial):**

```text
run_campaign(campaign_id):
    preflight_and_fixtures()
    run_all_structural_probes_with_bounded_remediation(MAX_ATTEMPTS=3)
    baseline = run_full_four_family_development_matrix()
    update_baselines_and_best_metrics(baseline)
    backlog = seed_and_refresh_hypotheses(from_specs_ledger_code_and_analyst)
    while within_budget_or_deadline() and backlog.has_productive_hypothesis():
        hyp = backlog.next()
        exp = begin_experiment(hyp)                 # snapshot + backups, no git commit
        patch = dispatch_serial_worker(implement_candidate_and_tests, exp)
        if structural_checks_failed(patch):
            patch = bounded_fix_or_revert(patch, MAX_ATTEMPTS=3)
            if still_failed: record_and_reject(exp); continue
        targeted = run_targeted_development_cases(hyp, patch)
        if targeted_clearly_worse_or_failed(targeted):
            restore_backups(exp); record_rejected(exp, targeted); continue
        guardrail = run_four_family_guardrail_matrix(patch)
        analysis = dispatch_serial_worker(analyst_evaluate, baseline=baseline,
                                          candidate=targeted+guardrail, exp=exp)
        if analysis.verdict == "accept" and improves_and_no_regression(analysis):
            keep_candidate(exp)
            update_specs_and_ledger_with_development_evidence(exp, analysis)
            update_baselines_and_best_metrics(guardrail)
            baseline = accepted_state()
            backlog.extend(analysis.follow_up_hypotheses)
        elif analysis.verdict == "refine":
            restore_backups(exp); record_rejected(exp, analysis)
            backlog.enqueue_refined_hypothesis(analysis)
        elif analysis.verdict == "needs_human_review":
            restore_backups(exp); record_needs_review(exp, analysis)
        else:
            restore_backups(exp); record_rejected(exp, analysis)
        checkpoint_campaign_state(exp)
    final_verification_and_full_matrix_if_needed()
    write_development_only_report_and_terminal_state()
```

All worker dispatches above are one-at-a-time, blocking, serial calls through
the Pi subagents extension. The orchestrator writes its compact receipt and
moves to the next serial step; it never waits for user input and never exits
before writing the checkpoint/report required at the campaign boundary.

**Illustrative self-directed investigation.** When the campaign reaches the
`UniformConstant.shared_anchor` hypothesis, it does not stop to ask what the
flag does. It records the question, reads the component spec/code and current
ledger/experiment history, snapshots the accepted baseline, and dispatches a
worker to implement a bounded candidate (for example enabling/holding the
anchor in selected partial-pooling and transfer variants, with tests). It runs
targeted `M2-*` / `M4-SMARTHOME` development cases with both `**` and `*`,
inspects metrics, seasonality amplitudes/component contributions, parameter
identifiability and convergence diagnostics, then runs the four-family
guardrail battery. If the anchor improves results without regressions and the
analysis supports the mechanism, it keeps the change, updates the component/
model specs and `loop/BEHAVIOR_CHANGE_LEDGER.md` with reversal instructions and new
accepted best metrics; otherwise it restores the pre-experiment backups,
records the negative result, and moves immediately to the next hypothesis.
Follow-up questions (e.g. whether NormalConstant or BetaConstant needs an
analogous anchor) are queued automatically from the analysis.

### 0.1.9 Example challenge spec entry (illustrative, not replacing the file)

For example, `specs/components/linear-trend-partial-parametric-delta-prior.md` would include:

- **Current specification:** In partial delta pooling with
  `delta_tune_method="parametric"`,
  `delta_shared ~ Laplace(loc=mean(δ_source), scale=std(δ_source)/√2)`,
  `delta_sigma ~ HalfCauchy(scale/(shrinkage))`,
  `delta_z_offset ~ Laplace(0,1)`,
  `delta_g = delta_shared + delta_z_offset_g · delta_sigma`.
- **Justification:** `_get_delta_params_from_idata` returns a Laplace moment
  scale (`std/√2`), so using Normal with that scale halves the matched variance;
  all sibling branches use Laplace.
- **Known nuance:** the final group delta is not itself Laplace; the spec must
  state this and not overclaim.
- **Empirical status:** structural regression only; no predictive comparison yet.
  `run_all` development experiments must run both old/new parameterizations on
  the relevant Model 2/3/4 development datasets and the four-family guardrail
  battery before accepting/retaining it. Record development-only metrics and
  the experiment artifact path.
- **Alternative under challenge:** Normal shared prior with matched variance
  `σ = std` (not old `std/√2`), recorded as `change-proposed` until compared on
  the development dataset.
- **Reversal/switch:** exact old snippet (`pm.Normal(..., delta_loc,
  delta_scale)`), matched-variance Normal variant, test file to update, and
  ledger reference `A1`.


### Model uncertainty diagnostics

The M1-AIR-ADD/MULT cases and each M1-AIR-INFER arm record central 95% interval diagnostics from `predict_uncertainty(horizon=365, uncertainty_samples=200, random_seed=42)`: `interval_midpoint_mae`, `interval_coverage_error_95`, and `interval_score_95` (all lower-is-better; raw `coverage_95`/`interval_mean_width_95` informational). This makes VI interval-centering defects and MAP interval-calibration/coverage fixes observable to campaign targeted/guardrail gates without weakening point-forecast gates.
