# Seasonal-potential diagnostic verification — repair design (T-035 / PLAN P1-8)

- **Task:** T-035 (P1-8), `Vangja-project/REVIEW/PLAN.md:287-294`
  ("Inspect NUTS divergences/ESS/tree-depth/energy, ADVI ELBO, MAP gradient,
  and posterior mass near the `min(0,…)` boundary. Smooth only on demonstrated
  failure, as a compared model change."). Origin `REVIEW:P1-8`.
- **Base:** `12f70d08f011482e0b7ba78bb865402d412d1951` (T-034/PR-063 merge),
  branch `work/T-035-p18-seasonal-diagnostics`, worktree
  `.pi/state/worktrees/T-035`.
- **Status of this file:** new pre-registered **repair** design authorized by
  human decision **D-051** (Option 1) after the v1 diagnostic returned
  `failure_requires_amendment` on the diagnostic-validity trigger
  `elbo_tail_not_settled`. This file is committed with `DESIGN.sha256` **before
  any new real ADVI fit (including the pilot)**; the methodologist confirms it
  before any new fit. `--preflight`, `--plan`, `--run`, `--collect` and
  `--check` verify the sidecar and refuse a mismatch. After the first new fit
  no panel cell, seed, window, threshold, decision rule, stopping rule or
  non-claim changes.
- **Preserved v1 failure evidence (never edited):** the complete superseded v1
  bundle is preserved byte-for-byte in
  `fixed_case_studies/seasonal_diagnostics/failure_evidence_v1/`:
  - `failure_evidence_v1/DESIGN.md` sha256
    `d47f6b8ba7d09b33b3f8dbdf2c37832c955295719a55f6d73b92d6f30c4228dd`;
  - `failure_evidence_v1/DESIGN.sha256` sha256
    `70e05039603188b44ffb4f9f22da7b1ce9513302389dd25d7e3411cb5059a47f`;
  - `failure_evidence_v1/MANIFEST.json` sha256
    `0db74ef6b9208d438ce123d0ae01d6e4e46070228aad3158d6199b9c81134d45`;
  - all 14 v1 files (13 checksummed in its `SHA256SUMS` plus `SHA256SUMS`).
  The v1 design is **not** edited and the v1 result remains
  `failure_requires_amendment` (`smoothing_applied=false`). This new design is
  the only design that governs the repair rerun and the concluded bundle.
- **No protocol amendment.** This stage changes no frozen registry, origin,
  split, seed rule, metric, exclusion, config, data, model formula or sealed
  bundle. It is diagnostic-only: no scoring, selection, ranking, re-scoring,
  forecast/units/predictive-draw emission, confirmation stage, covariance
  comparison, calibration/coverage/CRPS/PIT/sharpness/interval-validity
  analysis, source refit, smart-home refit, data fetch, network, GPU or HPC,
  and no `paper/**` or `CLAIMS.json` edit. Smoothing is never applied.

## 1. What the v1 failure was, and the exact repair

The v1 pre-registered design (preserved above) fitted each of the fixed 10
cells with one mean-field ADVI run of `n=2000` iterations and required the
final-400-iteration tail relative change
`|mean(last 200) - mean(previous 200)| / max(|mean(last 200)|, 1e-12) <= 0.05`
as a mechanical diagnostic-validity check (`converged_flag`). The single local
experiment `E-0021` completed 10/10 cells in 2.01 min with all traces finite;
every potential-specific check was negative (cap-active boundary row
`seasonal_reg_on` `fs_0`: `frac_active=0.061165…`,
`frac_near_boundary=0.014301…` at `|m|<=0.01`, `margin_status=ok`; sealed MAP
cap-active row `n_at_transform_boundary=0`, `n_nonfinite_jac_l2=0`; all 34
sealed NUTS rows cap-inactive), but **8/10 cells exceeded 0.05** (max
`0.232942…`, stocks `no_transfer`) while the ELBO traces were still visibly
descending at iteration 2000. The v1 rule therefore fired the diagnostic-
validity trigger `elbo_tail_not_settled` and the task correctly stopped
BLOCKED without interpreting the smoothing rule.

**Repair (D-051 Option 1).** The defect is diagnostic validity: a fixed
2000-iteration budget is too short for the ELBO to settle on this panel. The
repair **keeps the v1 criterion, window and threshold unchanged** (no
post-hoc threshold change) and changes only the pre-registered iteration
schedule and completion rule:

- **Initial block:** fit `ADVI_INITIAL_N = 2000` iterations through the exact
  frozen `TimeSeriesModel.fit` -> `pm.fit(n=2000, method="advi", …)` path,
  identical to v1/T-031 (same seed, initvals, model, data, transfer and fit
  kwargs).
- **Extension blocks:** continue the **same** ADVI optimization state with
  `ADVI_BLOCK_SIZE = 2000` iterations per block (`Inference.refine(2000)` on
  the same fitted approximation/optimizer state; no restart, no new seed, no
  initval change), up to `ADVI_MAX_BLOCKS = 30` blocks including the initial
  block, i.e. `ADVI_MAX_N = 60000` total iterations.
- **Unchanged checkpoint criterion:** at each block endpoint `k`
  (`n = 2000*k`, k = 1…30), compute on the trace prefix `hist[:n]`:
  `tail_prev = mean(hist[n-400:n-200])`, `tail_last = mean(hist[n-200:n])`,
  `tail_rel_change = |tail_last - tail_prev| / max(|tail_last|, 1e-12)`.
  The checkpoint **passes** iff the trace prefix is finite and
  `tail_rel_change <= 0.05` (`ELBO_TAIL_WINDOW = 200`,
  `ELBO_TAIL_REL_TOL = 0.05`, both unchanged from v1).
- **Sequential stopping rule:** stop at the **first** block endpoint `k >= 2`
  for which the checkpoint passes at **both `k-1` and `k`** (two consecutive
  block endpoints, using disjoint adjacent 200-iteration windows). The cell's
  recorded `n_iterations` is that stopping total (earliest `k=2`, i.e. 4000
  iterations; latest `k=30`, 60000 iterations). The two-consecutive-checkpoint
  requirement is a pre-registered guard against optional stopping / Monte
  Carlo noise: a single lucky low-drift window cannot end the fit early. If
  the criterion has not been met at two consecutive checkpoints by block 30
  (`n = 60000`), the cell records `settled_flag=false`,
  `converged_flag=false`, and trigger 2 fires (diagnostic validity) → task
  STOPs BLOCKED, no smoothing, no post-hoc extension or threshold change.
- **Why this is scientifically defensible pre-registration, not threshold
  shopping:** the tolerance (0.05), tail window (200) and tail formula are
  *identical* to the previously confirmed v1 design and are not changed after
  seeing results. Running ADVI longer (with a pre-registered stopping rule and
  hard cap) is the standard repair for an optimization that had not plateaued
  at the fixed budget; requiring the unchanged criterion at two consecutive
  block endpoints is stricter (not looser) against noise than a single check.
  The repair does not alter the model, data, panel, seeds, boundary-mass
  formula, MAP/NUTS summaries or smoothing baseline. If the methodologist
  requires any design change, protocol amendment, frozen edit or model change,
  implementation stops BLOCKED before any new fit.

**Budget check.** E-0021 took 2.01 min for all 10 cells at one block (2000
iterations; observed per-cell timings: stocks 16.4-19.4 s, smart-home 1.8-2.0 s;
the one-cell pilot invocation took 25 s including preflight). Scaling
conservatively by 30 blocks gives worst-case single-cell < 10 min and
worst-case all-10 panel < 45 min, comfortably inside `wallClockHours=2` and
`noProgressMinutes=30` (a single stock cell cannot exceed ~10 min). The pilot
measures actual elapsed before queueing and is not evidence; the queued single
local job runs all 10 planned cells with no subset.

## 2. Question and scope

PLAN P1-8 asks whether the piecewise one-sided seasonal amplitude cap
`-loss * sum_g min(0, (1/n_t)(||f_old||^2 - ||f_new,g||^2))`
(`src/vangja/components/fourier_seasonality.py:73-84`, complete `:297-331`,
partial `:374-434`, individual `:479-527`, gated on `tune_method is not None`
and `period > 2*n_obs` with per-group `lam`) shows empirical sampler/optimizer/
variational failure. The diagnostic evidence is assembled from four sources:

1. **Existing NUTS diagnostics** (read-only sealed bundles): `section11/diagnostics.csv`
   (24 `^GSPC` source NUTS fits, 2 chains x 500 draws, 46 params, all
   under-mixed, 0/24 usable under the strict gate),
   `section11_smart_home/diagnostics.csv` (3 split rows = 2 distinct temperature
   source fits because `primary` ≡ `origin_apr`; well mixed on the thresholds,
   no `fit_info` sidecar), and `mechanism/summary/diagnostics.csv`
   (`kind=target_nuts`, 8 synthetic target NUTS cells, cap inactive by period
   gate, 0/8 usable under the strict gate). **No cap-active real-target NUTS
   fit exists**, and a full NUTS target refit of a 9,962-21,725-parameter
   stocks target is out of budget (`posterior_predictive/DESIGN.md` §3).
2. **Existing MAP gradient diagnostics** (sealed T-024
   `map_multistart/start_diagnostics.csv`, 480 starts = 4 frozen stocks
   finalists x 24 origins x 5 starts, with `jac_l2`, `status`, `success`,
   `selected`, `n_at_transform_boundary`): summarised only; no new MAP fit.
3. **The fixed 10-cell mean-field ADVI repair panel** mirroring T-031's frozen
   `posterior_predictive` panel exactly (§3), using the §4 sequential settling
   protocol, capturing the full per-iteration ELBO trajectory from the actual
   optimization (`approx.hist` / `ADVI.refine` history) and computing the
   pre-registered cap-boundary statistics from the 200 posterior draws of every
   cap-active Fourier component/group (§5).
4. **The unchanged mechanical pre-registered smoothing decision rule** (§6):
   the baseline is unsmoothed; smoothing is a compared model change requiring a
   separate amendment/task and is **never silently applied**. If the rule
   triggers, the stage records the failure evidence and STOPs BLOCKED naming
   the smallest decision; otherwise it records `smoothing_not_required` with
   rationale and residual risk.

### 2.1 Frozen inputs (read-only; re-verified by preflight and `--check`)

- `fixed_case_studies/stocks/config.py` sha256
  `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52`.
- `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` sha256
  `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0` matching
  its `.sha256` sidecar; 24 origins.
- `confirmation/MANIFEST.json` sha256
  `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5`,
  `SHA256SUMS` green, `cells.csv` 96 rows.
- `section11/MANIFEST.json` sha256
  `c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc`,
  `SHA256SUMS` green, `diagnostics.csv` sha256
  `40beb725b93426d662283d4042ec46444f6a206953cea8c2026cbf3a9e75d34b` (24 rows).
- `section11_smart_home/MANIFEST.json` sha256
  `a4134ece9292c981933cde21ac5848ada4e02891a2d25d669d66f2ba45b480df`,
  `SHA256SUMS` green, `diagnostics.csv` sha256
  `d1e9e1455f0f22dbf99d3d4547b84e83a5be0d316ace340ec1107de20c90b08c` (3 rows,
  2 distinct source fits).
- `mechanism/summary/MANIFEST.json` sha256
  `28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77`,
  `SHA256SUMS` green, `diagnostics.csv` sha256
  `afcfdea2a7bfb6311413800ef5fa6e318016333b2322eeb34108f588c36c080a`,
  `REPORT.md` sha256
  `56398c17d823d1b7a4aa09474fb2dede01b6b5988e53eefddf880c2f00415dd7`.
- `map_multistart/MANIFEST.json` sha256
  `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3`,
  `SHA256SUMS` green, `start_diagnostics.csv` sha256
  `cd8ed5f8d753af92a2918b58ba66217ab449b7d15a11d1f36e554d6431047840`
  (480 rows), `anomalies.csv` sha256
  `e4114f58beed3be5cab5706046a7fd87820e27489a9325a5ebd10593e4abf8a9`.
- `posterior_predictive/DESIGN.md` sha256
  `4581f3c71bf9067f307789d7396b77510edece2d03d8af6894eb8275f1549632`
  matching `DESIGN.sha256`
  `17b01aad4820b09be9ee5721874eb4d2d8e1372583e0af8b3dca713ff51b3339`;
  `posterior_predictive/MANIFEST.json` sha256
  `3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476`.
- `covariance_comparison/DESIGN.md` sha256
  `3d6d30d0f129a2dc360538287e8944fbb4df408d4df79ec3f95327ab9450ba11`
  matching its sidecar; `covariance_evaluation/MANIFEST.json` sha256
  `3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f`.
- Sealed bundles `confirmation`, `section11`, `section11_smart_home`,
  `map_multistart`, `historical_provenance`, `negative_control`,
  `repeated_seeds`, `posterior_predictive`, `negative_transfer`, `four_arm`,
  `covariance_evaluation` and `reaudit/` all read-only with `sha256sum -c
  SHA256SUMS` green (`reaudit` 46/46 from repo root; 27-row
  `FINDING_STATUS.json` with status_counts 15 fixed / 12 still-open / 0
  refuted / 0 retired, `MANIFEST.logs` 44).
- **Stocks data tree** copied read-only into
  `fixed_case_studies/stocks/data/`: 614 files, 565,242,193 bytes, digest
  `177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5` over
  sorted `'<relpath> <sha256>'` lines relative to the data root with no
  trailing newline; includes `universe/universe_2023-01-01.csv`.
- **Cached `^GSPC` NUTS source triple** copied read-only into
  `fixed_case_studies/stocks/results/seasonal_diagnostics_v2/source_cache/`
  (`source__2023-01-01__nuts__seed120042.{pkl,json,fit_info.json}` = exactly
  3 files, no stray), frozen digests: `.pkl`
  `ed5d36b1d11b8c1aa10a45c480e81c6828962bd065e2ba5097e43f622cf701a3`,
  `.json` `854d421df565a94dfd68e9dd6f45758363ee7e0270e5b8a67719cdab9c1c17f1`,
  `.fit_info.json`
  `3b420c0ab181e0a2fdd440c0b6d2c30568c866e2839f1f53c4709888f6dbf5e3`,
  the last equal to `confirmation/MANIFEST.json:source_fits.origins[*]` for
  `2023-01-01` and seed `120042`. No source refit.
- **T-022 smart-home data** read directly read-only from
  `.pi/state/worktrees/T-022/fixed_case_studies/smart_home/data/`
  (`smart_home_daily.csv`, `boston_temp_until_20160401.csv`,
  `boston_temp_until_20160701.csv` = 3 files, 154,364 bytes, digest
  `dfafc804259f369e65478fc698400e9e6e1c6038828ebb2b57934c662245db3e`,
  individual sha256 `8cfd2a61…`, `e89f9dbb…`, `0ae7bdbc…`); no smart-home
  loader call.
- **3 cached temperature traces** copied read-only into
  `fixed_case_studies/stocks/results/seasonal_diagnostics_v2/temp_cache/`
  (`temp__{primary,origin_apr,origin_jul}__seed42.{pkl,json}` = 6 files, no
  stray) with the frozen sha256 values: primary pkl `1ab17b3b…` / json
  `bfc8623f…`; origin_apr pkl `460c291e…` / json `bfc8623f…`; origin_jul pkl
  `d1cfd9e1…` / json `b0eeef2a…`. No temperature refit.
- **Disk** free >= 3 GB; **active experiments** count must be 0 at work start
  (single-active-job rule).

Any absence, mismatch, stray file or changed pre/post snapshot fails with a
named error and STOPs; no fetch, no source/temp refit, no NUTS target refit.

## 3. Frozen 10-cell diagnostic panel (mirrors T-031 `posterior_predictive` §2)

Exactly 10 cells = 4 stocks cells + 6 smart-home cells. Tags use
`common.uncertainty_tag(config, origin_or_split, seed, tag_suffix=
"__seasonal_diagnostics")`; all 10 tags are unique and disjoint from the
frozen `confirmation`, `posterior_predictive` and `seed_robustness` tags. The
panel, origins, splits and seeds are **identical to v1** and unchanged by the
repair.

### 3.1 Stocks (4 cells)

- Fixed origin `2023-01-01` (index 0 of frozen `CONFIRMATION_ORIGINS.csv`).
- All four frozen `run_pipeline.CONFIRMATION_CONFIGS` in frozen order:
  `seasonal_reg_on`, `no_transfer`, `transfer_only`, `target_only`.
- Target seed `runner.seed_for(0, ci) = 42 + ci`:
  `seasonal_reg_on=42`, `no_transfer=43`, `transfer_only=44`,
  `target_only=45`.
- Source seed `runner.source_seed_for("2023-01-01") = 120042`; cached triple
  stem `source__2023-01-01__nuts__seed120042` reused read-only for all four
  cells.
- Frozen preprocessing/model/transfer, no override: `HORIZON_DAYS=365`,
  `TARGET_WINDOW_DAYS=91`, `CONTEXT_WINDOW_DAYS=1460`, `MIN_TRAIN_OBS=50`,
  trading days only, `load_stock_data(..., interpolate=False)`, frozen
  `universe_2023-01-01.csv`, context `^GSPC`,
  `runner.load_origin_data` -> `runner.rescale_dataset` ->
  `runner.load_or_fit_source(..., method="nuts", seed=120042)` (cache-only due
  to the gate) -> `runner.build_target_model` -> frozen fit kwargs (below).
  No `--max-stocks`/`--horizon-days` option exists. Data loading runs under a
  tested offline guard (yfinance stub returning an empty frame) so zero
  network bytes are requested.

### 3.2 Smart home (6 cells)

- Frozen finalist pair `main`, `no_transfer` (`smart_home/config.py:196`) x
  three frozen split labels in `smart_home/03_run_main.py` order: `primary`,
  `origin_apr`, `origin_jul` (`primary` and `origin_apr` share the same
  2016-01-01..2016-04-01 training window; recorded, not changed).
- Target seed `42` (`common.FINALIST_SEEDS[0]`) for every smart-home cell;
  source seed `42` (`common.BASE_SEED`) for the copied trace
  `temp__<split>__seed42`.
- Frozen T-022 CSVs read directly read-only; train/test by the exact frozen
  `train_test_for_split` rule (`train = ds < train_end`,
  `test = train_end <= ds <= DATA_END`; matching
  `boston_temp_until_<cutoff>.csv`); target model
  `smart_home.runner.build_target_model(cfg)`; cached temperature trace
  loaded by `smart_home.runner.load_or_fit_temp_model` from the read-only
  `temp_cache` (never refits because pkl+json are present).

### 3.3 Stage label, results tree and outputs

- Stage label `seasonal_diagnostics` in every manifest/diagnostic JSON,
  distinct from `confirmation`, `posterior_predictive`, `seed_robustness`,
  `retrospective`, `covariance_evaluation`, `dissemination`.
- One **new** results root:
  `fixed_case_studies/stocks/results/seasonal_diagnostics_v2/` (gitignored),
  separate from the preserved v1 tree
  `fixed_case_studies/stocks/results/seasonal_diagnostics/` (never written),
  containing the 10 cell manifests + diagnostic JSONs, `source_cache/`
  (3 read-only files), `temp_cache/` (6 read-only files),
  `input_snapshots_pre.json`, `input_snapshots_post.json`,
  `run_context.json`, `progress.json` (when `--progress-file` is set) and
  `failures.csv` if any.
- Per cell: `manifest_<tag>.json` and `diagnostics_<tag>.json`. **No**
  `forecasts_*`, `units_*`, `predictive_draws_*`, `source_posterior_*` or
  `transferred_prior_*` files are emitted (`save_uncertainty=False`, no
  `predict()` call, no forecast/unit/scoring calculation).
  - `diagnostics_<tag>.json` is the per-cell checkpoint payload (schema
    `vangja-seasonal-diagnostics-cell-2.0`): task/stage/design sha, fit-run
    commit, environment, cell identity/seed/tag, source/temp stem+digests,
    frozen settings, `elbo` (full per-iteration list of actual `n_iterations`
    floats from the ADVI optimization), `elbo_summary`, `elbo_fit_call`
    (initial pm.fit call/args and refine blocks/checkpoints), `boundary`
    (list of component records with per-group margin arrays summarized and
    per-group stats; all raw numbers finite or explicit structural status). No
    raw posterior draws, forecasts or units.
  - `manifest_<tag>.json`: schema
    `vangja-seasonal-diagnostics-manifest-2.0`, cell identity, stage label,
    seeds, design sha, fit-run commit, `fit_info`, settings, source/temp
    digests, digests of `diagnostics_<tag>.json`, status, cap-active
    designation, counts, `n_iterations`/`n_blocks` and explicit non-claims.

## 4. Frozen inference settings, ADVI settling protocol and ELBO capture

**Method: mean-field ADVI through the existing `TimeSeriesModel.fit` path**
(`src/vangja/time_series.py:1025-1033`), identical to v1/T-031 except the
pre-registered sequential iteration schedule below:

| setting | value |
|---|---|
| `method` | `"advi"` (mean-field) |
| initial block `n` passed to `model.fit`/`pm.fit` | `2000` (`ADVI_INITIAL_N`) |
| extension block size | `2000` (`ADVI_BLOCK_SIZE`) |
| maximum blocks / iterations | `30` blocks / `60000` iterations (`ADVI_MAX_BLOCKS` / `ADVI_MAX_N`) |
| settling consecutive checkpoints | `2` (`ADVI_SETTLE_CONSECUTIVE`; earliest stop `k=2`, `n=4000`) |
| `samples` (posterior draws kept) | `200` |
| `cores` | `1` (single local process) |
| `random_seed` | cell target seed: stocks `42/43/44/45`, smart_home `42` |
| `save_uncertainty` / `predict` | `False` / not called |
| label / inference class in metadata | `vi_meanfield` / `advi` (diagnostic only; never a posterior-predictive, calibration, coverage, CRPS, PIT, sharpness or interval-validity claim) |
| ELBO tail criterion | unchanged: `tail_window=200`, `tail_rel_tol=0.05`, two consecutive block endpoints |

Frozen fit kwargs (mirroring T-031's local mirror of the frozen runner; no
config/scaling/transfer change):
- Stocks: `scaler="maxabs"`, `method="advi"`, `scale_mode="complete"`,
  `sigma_pool_type="individual"`, `t_scale_params=source_model.t_scale_params`,
  `random_seed=seed`, `progressbar=False`, `n=2000`, `samples=200`, plus
  `idata=source_model.trace` when `cfg.tune_method is not None` (and
  `include_source_in_target`/`source_data` if a config had
  `include_context_group`; the four frozen configs do not).
- Smart home: `scaler="minmax"`, `method="advi"`,
  `scale_mode="individual"`, `sigma_pool_type="individual"`,
  `t_scale_params=temp_model.t_scale_params`, `random_seed=42`,
  `progressbar=False`, `n=2000`, `samples=200`, plus `idata=temp_model.trace`
  when `cfg.tune_method is not None`.

**ELBO capture and sequential extension (two tested local wrappers, no src
edit).** `TimeSeriesModel.fit` discards `approx.hist`. During only the
`model.fit(...)` call, the stage applies two thin context-managed wrappers
restored in `finally` even on exception:
1. a wrapper on `pymc.fit` that forwards exactly the same positional/keyword
   arguments to the original `pymc.fit` (verifying `n=2000`, `method="advi"`,
   `random_seed=seed`, `progressbar=False`), returns its exact `approx`
   object unchanged, and records the received call kwargs;
2. a wrapper on `pymc.variational.inference.ADVI.fit` that calls the original
   `fit` with exactly the received arguments for the initial block, then, on
   the same `ADVI` instance's `self.hist`/optimizer state, repeatedly calls
   `self.refine(2000, progressbar=False)` while the sequential stopping rule
   has not been met and `blocks < 30`, evaluates the checkpoint criterion at
   each block endpoint, sets `self.approx.hist = np.asarray(self.hist,
   dtype=float).ravel().copy()` to the full concatenated trace, and returns
   the exact `approx` object from the original `fit`. `TimeSeriesModel.fit`
   then samples its 200 draws (`approx.sample(draws=200, random_seed=seed)`)
   from the stopped approximation. No seed, initval, model, data, optimizer
   or posterior-draw setting is altered; the first block is identical to the
   v1/T-031 `pm.fit(n=2000)` prefix. The wrapper records the initial-block
   call info, refine block count and per-checkpoint tail statistics; if the
   `pm.fit`/`ADVI.fit` call is missing, the received `n` is not 2000, a refine
   block has unexpected length, or the final trace is non-finite, the cell
   fails loudly (no silent drop). The full trace is stored in the gitignored
   per-cell diagnostic JSON; the committed `elbo_trace.csv` contains the
   fixed checkpoint grid `iteration in sorted(set(range(0, n, 100)) | {n-1})`
   (stride 100 plus final iteration `n-1`, where `n` is the cell's recorded
   stopping `n_iterations`; e.g. `n=4000` → 41 rows `0,100,…,3900,3999`;
   `n=60000` → 601 rows; bounded total across 10 cells ≤ 6010 rows).

**Checkpoint evaluation (exact).** For each `k = 1…blocks` on the prefix
`hist[:2000*k]` (which must have finite length `2000*k`):
`tail_prev_mean = mean(hist[2000*k-400:2000*k-200])`,
`tail_last_mean = mean(hist[2000*k-200:2000*k])`,
`tail_rel_change = abs(tail_last_mean - tail_prev_mean) /
max(abs(tail_last_mean), 1e-12)`, `passed = finite and tail_rel_change <=
0.05`. Stop at the first `k >= 2` with `passed(k-1) and passed(k)`;
`settled_flag` is true iff that first consecutive-pass block `k` equals the
recorded `n_iterations/2000` (a trace that would have stopped earlier is
rejected as a late/premature stop); if no such `k` exists by `k=30`,
`settled_flag=false` and `converged_flag=false`.

**ELBO summary fields** (per cell, committed `elbo_summary.csv`):
`n_iterations`, `n_blocks`, `block_size`, `max_blocks`,
`settle_consecutive`, `initial_elbo`, `final_elbo`, `min_elbo`, `max_elbo`,
`monotonicity_fraction` (fraction of consecutive steps with
`hist[i+1] >= hist[i]`), `finite`, `tail_window` (200), `tail_prev_mean`,
`tail_last_mean`, `tail_rel_change`, `tail_rel_tol` (0.05),
`converged_flag`, `settled_flag`, `first_settled_block`,
`first_settled_iteration`, `settle_checkpoint_history` (deterministic JSON
list of the per-block checkpoint objects), `elbo_flag ∈ {ok, nonfinite,
length_mismatch}`. `elbo_flag="ok"` requires finite trace and `n_iterations`
a multiple of 2000 with `2 <= blocks <= 30`; `converged_flag = finite AND
elbo_flag=="ok" AND settled_flag`. These are mechanical ELBO-settling flags
only, not posterior convergence/validity claims.

## 5. Cap-active designation and boundary-mass statistics

### 5.1 Cap-active vs structurally cap-inactive (from the frozen config/code)

The cap is active for a Fourier component iff **all** hold: `tune_method is
not None` (and `idata` is supplied), `loss_factor_for_tune > 0`, and at least
one group passes the period gate `period > 2 * n_obs_g` (so `lam_g > 0`).
Reasons record **all** failing gates in fixed order: `tune_method_none`,
`loss_factor_zero`, `period_gate_lam_zero`; `cap_active = (reasons == [])`.
Component metadata is read per component from the built frozen model (not per
cell): both target builders construct the weekly Fourier component with
`tune_method=None` and default `loss_factor_for_tune=0`
(`stocks/runner.py:264-267`, `smart_home/runner.py:139-145`), so weekly
components never carry a transfer prior and get
`margin_status="not_applicable_no_transfer"` with blank margins and
`potential_total_*=0.0`, even though the stocks source trace has its own
`fs_1`; weekly caps are never computed from source `fs_1`.

| cell | component | period | tune_method | loss_factor | lam gate | cap_active | reasons |
|---|---|---|---|---|---|---|---|
| stocks `seasonal_reg_on` | `fs_0` yearly | 365.25 | prior_from_idata | 1.0 | 472/472 groups active (`1/366`) | **true** | — |
| stocks `seasonal_reg_on` | `fs_1` weekly | 7 | None | 0.0 | 0/472 groups (7 <= 2*~63) | false | `tune_method_none;loss_factor_zero;period_gate_lam_zero` |
| stocks `no_transfer` | `fs_0` yearly | 365.25 | None | 0.0 | 472/472 groups lam>0 | false | `tune_method_none;loss_factor_zero` |
| stocks `no_transfer` | `fs_1` weekly | 7 | None | 0.0 | 0/472 | false | `tune_method_none;loss_factor_zero;period_gate_lam_zero` |
| stocks `transfer_only` | `fs_0` yearly | 365.25 | prior_from_idata | 0.0 | 472/472 groups lam>0 | false | `loss_factor_zero` |
| stocks `transfer_only` | `fs_1` weekly | 7 | None | 0.0 | 0/472 | false | `tune_method_none;loss_factor_zero;period_gate_lam_zero` |
| stocks `target_only` | `fs_0` yearly | 365.25 | None | 0.0 | 472/472 groups lam>0 | false | `tune_method_none;loss_factor_zero` |
| stocks `target_only` | `fs_1` weekly | 7 | None | 0.0 | 0/472 | false | `tune_method_none;loss_factor_zero;period_gate_lam_zero` |
| smart_home `main` | `fs_0` yearly | 365.25 | prior_from_idata | **0.0** | 4/4 groups lam>0 | false | `loss_factor_zero` |
| smart_home `main` | `fs_1` weekly | 7 | None | 0.0 | 0/4 | false | `tune_method_none;loss_factor_zero;period_gate_lam_zero` |
| smart_home `no_transfer` | `fs_0` yearly | 365.25 | None | 0.0 | 4/4 groups lam>0 | false | `tune_method_none;loss_factor_zero` |
| smart_home `no_transfer` | `fs_1` weekly | 7 | None | 0.0 | 0/4 | false | `tune_method_none;loss_factor_zero;period_gate_lam_zero` |

**Frozen-config factual note (disclosed to the methodologist):** the task
brief's "WHAT EXISTS" says smart-home `main` has `loss_factor=1.0`; the frozen
`fixed_case_studies/smart_home/config.py:82` sets `main.loss_factor = 0.0`
(the cap-on ablation is `regularised`, `:147-155`, `loss_factor=1.0`, not in
the fixed T-031 panel). The frozen registry is authoritative and is never
edited; therefore smart-home `main` is structurally cap-inactive with reason
`loss_factor_zero`. The only cap-active cell in the fixed panel is the stocks
`seasonal_reg_on` cell, yearly `fs_0` component (472 groups). All 10 cells x 2
Fourier components (20 rows) appear in `boundary_summary.csv`; cap-inactive
rows are explicit with reasons, never blank/dropped.

### 5.2 Exact margin and potential formulas (unchanged from v1)

For a Fourier component with index `i`, period `P`, series order `K` and
`n_t = ceil(P)` grid points `ds = pd.date_range("2000-01-01", periods=n_t,
freq="D")`, use the component's exact `_fourier_series` basis
(`x[t, 2k] = sin(2π·days_t·(k+1)/P)`, `x[t, 2k+1] = cos(...)`,
`src/vangja/components/fourier_seasonality.py:172-196`):

- `beta_mean_k = mean over source posterior chain x draw of
  idata.posterior["fs_{i} - beta"]` (the exact source moment the target
  transfer prior uses, `:198-218`).
- `old_t = sum_k x[t,k] * beta_mean_k`, `E_old = sum_t old_t^2`.
- From the target posterior trace (`draws=200`, chain=1) variable
  `"fs_{i} - beta"` (partial/individual shape `[draw, n_groups, 2K]`; complete
  pooling shape `[draw, 2K]`, treated as one group):
  `new_{g,t} = sum_k x[t,k] * beta_{g,k}`, `E_new,g = sum_t new_{g,t}^2`,
  `m_g = (E_new,g - E_old) / E_old`.
- `potential_g = loss_factor * lam_g * min(0, E_old - E_new,g)` (the exact
  PyMC Potential log-density contribution, `<= 0`); total per draw =
  `sum_g potential_g`.
- `lam_g = 1/n_t` if `P > 2 * n_obs_g` else `0.0` (per-group, matching
  partial/individual code); complete pooling uses the single minimum group
  size as in `:323-325`.
- **Zero-E_old guard (exact test):** if `not isfinite(E_old)` or
  `E_old <= 0.0`, set `margin_status="undefined_zero_E_old"` and leave margin
  statistics blank/NA (never divide). `potential_total` remains computed
  (`loss * lam * min(0, E_old - E_new)` is defined when `E_old = 0`; only the
  division for `m` is undefined). `margin_status != "ok"` triggers the failure
  rule only for cap-active rows (§6).

**Pre-registered primary tolerance:** `|m| <= 0.01` is near-boundary.
Secondary sensitivities `|m| <= 0.005` and `|m| <= 0.02` are reported (columns
`frac_near_boundary_tol0p005`, `frac_near_boundary_tol0p02`) but never change
the decision. No other tolerance or margin definition is used.

**Aggregation (pooled over all `n_draws * n_groups` pairs):**
`frac_active = mean(m > 0)`, `frac_near_boundary = mean(|m| <= 0.01)`,
`frac_active_strict = mean(m > 0.01)`, `frac_inactive = mean(m < 0)`,
`frac_inactive_strict = mean(m < -0.01)`, `margin_mean/min/max/q01/q05/q50/
q95/q99`, `n_group_draw_pairs`, `n_groups_any_active` (groups with any draw
`m > 0`), `n_groups_any_near_boundary`, and total-potential summary
`potential_total_mean/min/max`. For a component with mixed `lam_g` the margin
summary is over all groups and `n_groups_lam_active` records the `lam_g>0`
count (on this panel the sole cap-active component has 472/472 groups active);
pooled draw x group pairs are dependent and descriptive only (no CI, SE or
significance claim). A component/group is cap-active iff `cap_active=true`;
cap-inactive rows report reason(s) and get margin statistics only when the
component itself carries a transfer prior (`component.tune_method is not
None`), otherwise `margin_status="not_applicable_no_transfer"` with blank
margin fields and `potential_total_*=0.0`.

## 6. Mechanical pre-registered smoothing decision rule (unchanged thresholds)

Baseline is the unsmoothed model. **Smoothing is a compared model change
requiring a separate amendment/task and is never applied by this stage; no
`src/**`, config, model or frozen file is edited.** The rule is evaluated
mechanically by `--collect` from the committed tables/JSONs with the same fixed
numeric thresholds as v1:

- `BOUNDARY_PRIMARY_TOL = 0.01` (near-boundary).
- `BOUNDARY_CONCENTRATION_FRAC = 0.50`.
- `ELBO_TAIL_WINDOW = 200`, `ELBO_TAIL_REL_TOL = 0.05` (and the §4
  two-consecutive-checkpoint completion rule; `ADVI_MAX_BLOCKS = 30`,
  `ADVI_BLOCK_SIZE = 2000`, `ADVI_SETTLE_CONSECUTIVE = 2`).
- Critical MAP threshold: `n_at_transform_boundary > 0` or
  `n_nonfinite_jac_l2 > 0` on the cap-active stocks config summary.
  `map_gradient_summary.csv` derives these per config from the sealed table:
  `n_at_transform_boundary = sum over the 120 starts` of the
  `n_at_transform_boundary` column; `n_nonfinite_jac_l2 = count of starts whose
  `jac_l2` is missing or non-finite`; quantiles are `numpy.quantile` linear
  interpolation over the finite values in each subset (`selected`,
  `success == 1`, all). This MAP summary covers all 24 sealed origins, not
  only the ADVI panel's single origin; trigger 5 is therefore a sealed
  MAP-evidence check, not a panel-origin statistic.

Failure triggers (ANY true ⇒ `decision = "failure_requires_amendment"`), with
trigger class recorded in `smoothing_decision.json`:
1. `elbo_nonfinite_or_length` (diagnostic validity): any cell ELBO trace not
   finite, or recorded `n_iterations` not a valid multiple of 2000 in
   `[4000, 60000]`, or trace length != `n_iterations`, or block count
   inconsistent with the sequential protocol.
2. `elbo_tail_not_settled` (diagnostic validity): any cell fails the §4
   sequential settling rule at its recorded stop (i.e. `converged_flag` /
   `settled_flag` false; a trace that reaches the 30-block/60000-iteration
   cap without two consecutive passing checkpoints, or whose recorded
   `n_iterations` is not the first two-consecutive-checkpoint stop, fires this
   trigger).
3. `boundary_margin_undefined` (potential-specific): any cap-active boundary
   row has `margin_status != "ok"`.
4. `boundary_near_kink_concentration` (potential-specific): any cap-active
   boundary row has `frac_active >= 0.50` **and** `frac_near_boundary >=
   0.50` (majority of posterior group-draw pairs both penalised and within
   ±1% of the kink).
5. `map_gradient_failure` (potential-specific): on the cap-active stocks
   config (`seasonal_reg_on`) MAP summary row, `n_nonfinite_jac_l2 > 0` or
   `n_at_transform_boundary > 0`.
6. `nuts_cap_active_row_present` (diagnostic validity): any NUTS summary row
   has `cap_active=true` (out of scope; all sealed NUTS rows must remain
   cap-inactive).
7. `decision_table_mismatch` (diagnostic validity): evidence used to evaluate
   the rule is missing or inconsistent with the 10 cell/20 component/4 MAP/34
   NUTS accounting (including inconsistent trace grid/counts).

If any trigger is true: `smoothing_decision.json` records
`decision="failure_requires_amendment"`, `trigger_class`
(`potential_specific` for triggers 3-5, otherwise `diagnostic_validity`), the
`triggers` names and evidence, the trigger-specific `smallest_decision`
("authorise a separate compared smoothed-model amendment/task" for 3-5;
"repair/rerun the diagnostic before interpreting the smoothing rule" for
1,2,6,7; both are recorded if triggers from both classes fire),
`smoothing_applied=false`, and `--collect` exits non-zero after writing the
bundle; the task STOPs BLOCKED naming that smallest decision. Smoothing is
never applied.

Otherwise: `decision="smoothing_not_required"`, `smoothing_applied=false`,
with rationale citing the observed values (including the actual per-cell
stopping iterations/blocks and final tail relative changes, all settled under
the two-consecutive checkpoints within 30 blocks) and residual risks
(mean-field diagonal ADVI approximation; no cap-active real-target NUTS fit;
one fixed panel; no smoothing comparison run; no general claim that the
piecewise potential is validated or that smoothing is never needed).

## 7. Summary inputs from sealed bundles (unchanged)

- **MAP gradient (`map_gradient_summary.csv`, 4 rows).** Recomputed only from
  sealed `fixed_case_studies/map_multistart/start_diagnostics.csv` (480 rows;
  sha pinned §2.1; no new MAP fits). Per config in frozen
  `CONFIRMATION_CONFIGS` order: cells, starts, selected starts, success starts
  (`success == 1`), `status_counts` (JSON), `selected_jac_l2` quantiles n/min/
  q25/q50/q75/max, `converged_jac_l2` quantiles (success starts),
  `all_jac_l2` quantiles, `n_at_transform_boundary`, `n_nonfinite_jac_l2`,
  `cap_active_config` (`true` only for `seasonal_reg_on` in this panel),
  source table path/sha256 and `map_multistart/MANIFEST.json` sha256.
- **NUTS diagnostics (`nuts_diagnostics_summary.csv`, 34 rows = 24 + 2 + 8).**
  One row per sealed NUTS group: 24 `^GSPC` source rows from
  `section11/diagnostics.csv`; 2 distinct temperature source rows from
  `section11_smart_home/diagnostics.csv` (3 split labels deduplicated because
  `primary` ≡ `origin_apr` share the training window; `labels` joins both,
  origin_jul separate); 8 `kind=target_nuts` synthetic mechanism rows from
  `mechanism/summary/diagnostics.csv`. All rows carry `cap_active=false` and
  an explicit `cap_inactive_reason` (source/context fits use no target
  seasonal cap; mechanism target cells use period 7 ≤ 2*min group size), plus
  `strict_gate_usable` computed from R-hat < 1.01, min ESS-bulk/tail > 400,
  min BFMI > 0.3, 0 divergences, 0 tree-depth hits (missing BFMI ⇒ false with
  note), both merged `primary`/`origin_apr` source_posterior filenames and
  digests preserved in the merged temperature row, bundle path + MANIFEST
  sha256 + diagnostics sha256, and a `cap_active_nuts_gap` column on every
  row: "no cap-active real-target NUTS fit exists; full NUTS target refit
  (9,962-21,725 parameters per cell) is out of budget
  (posterior_predictive/DESIGN.md §3)".

## 8. Thin committed bundle, preserved v1 evidence and fixed point

`fixed_case_studies/seasonal_diagnostics/` contains the v2 concluded bundle
(top level) plus the byte-preserved v1 failure evidence in
`failure_evidence_v1/`:

| path | contents |
|---|---|
| `DESIGN.md`, `DESIGN.sha256` | this pre-registered repair design + sha256 sidecar |
| `README.md` | truthful v2 narrative, observed numbers, v1-failure/repair disclosure, limitations, reproduce commands |
| `cells.csv` | 10 rows (one per cell) with study, origin/split, config, target/source seeds, source/temp stems+digests, tag, inference/settings, n_draws, actual `n_iterations`/`n_blocks`, cap-active/inactive components+reasons+group counts, ELBO summary fields, boundary summary maxima/status, manifest/diagnostics digests and fit-run commit |
| `elbo_summary.csv` | 10 rows with the §4 fields (including `n_iterations`, `n_blocks`, `block_size`, `max_blocks`, `settle_consecutive`, `converged_flag`, `settled_flag`, `first_settled_block`, `first_settled_iteration`, `settle_checkpoint_history`, `elbo_flag`) |
| `elbo_trace.csv` | deterministic per-cell grid `iteration in sorted(set(range(0, n, 100)) | {n-1})` using each cell's recorded stopping `n_iterations`; bounded ≤6010 rows; no raw payloads |
| `boundary_summary.csv` | 20 rows (10 cells x 2 Fourier components): §5 schema incl. cap-inactive structural rows with reasons |
| `map_gradient_summary.csv` | 4 config rows recomputed from sealed map_multistart |
| `nuts_diagnostics_summary.csv` | 34 sealed-NUTS rows + explicit gap column |
| `smoothing_decision.json` | pre-registered rule/thresholds/stopping rule/evidence/decision; `smoothing_applied=false`; schema `vangja-seasonal-diagnostics-decision-2.0` |
| `protocol_gaps.csv` | explicit gaps: ELBO previously unrecorded; v1 diagnostic-validity failure preserved in failure_evidence_v1; no cap-active real-target NUTS fit; no smoothing comparison run; no predictive payload emitted; smart-home main loss_factor=0.0 frozen-config note; smart-home `regularised` (loss_factor=1.0) absent; mean-field ADVI only |
| `failures.csv` | `record_failure` columns + `superseded`; header-only if zero |
| `MANIFEST.json` | schema `vangja-seasonal-diagnostics-manifest-2.0`: task/base/branch/code/fit-run commits, exact command/env, seeds, design sha, v1 failure-evidence path/pinned shas, input digests (data/source/temp/map_multistart/section11/section11_smart_home/mechanism/sealed bundles/posterior_predictive/covariance_evaluation), payload digests, counts, decision, non-claims, fixed point |
| `SHA256SUMS` | sha256 of every top-level bundle file except itself (flat) |
| `failure_evidence_v1/` | complete, never-edited v1 bundle (14 files): v1 DESIGN/sidecar, README, cells, ELBO tables, boundary, MAP/NUTS, v1 `smoothing_decision.json` (`failure_requires_amendment`), gaps, failures, v1 MANIFEST (`0db74ef6…`) and its flat `SHA256SUMS` (13/13) |

No raw payloads/units/forecasts/.nc/.npz/.pkl/posterior draws are committed.
`--collect` is deterministic: two runs produce byte-identical top-level tables,
decision, README, MANIFEST and SHA256SUMS. Fixed point: `MANIFEST.json` +
`SHA256SUMS` are the self-excluded top-level files; `MANIFEST.json` hashes
every top-level bundle file except `README.md` (which cites the MANIFEST
sha256), itself and `SHA256SUMS`; `SHA256SUMS` hashes every top-level file
except itself. The preserved `failure_evidence_v1/` is outside the top-level
flat fixed point, pinned by its own `MANIFEST.json` sha (`0db74ef6…`),
`DESIGN.md` sha (`d47f6b8b…`), `DESIGN.sha256` sha (`70e05039…`) and its
`SHA256SUMS` (13/13), all verified by `--check`. `--check` verifies DESIGN
sidecar, v1 evidence pins, frozen input hashes, counts/accounting,
deterministic byte-identical table recomputation when the results tree is
present, decision rule/threshold/stopping-rule wiring, MANIFEST/SHA256SUMS
fixed point, forbidden selection/ranking/re-scoring labels/flags, and exits
non-zero naming the row/cell on mismatch; it never writes the results tree. A
coordinated rewrite of all tables+MANIFEST+README+SHA256SUMS has the same
disclosed fixed-point ceiling as other bundles.

## 9. Storage, cache gate, checkpoint/resume and cost

- Before the first fit, `--preflight`/`--run` verify design sidecar, frozen
  registry/origins/data/source triple/temp traces/T-022 data/sealed bundles/
  disk/active-experiment count, and copy the exact 3 source files and 6 temp
  files read-only into the task results root (`results/seasonal_diagnostics_v2/`).
  Missing, mismatched or stray files abort with a named error before any fit.
  Pre/post snapshots of all copied source/temp files and T-022 data are
  compared; any change or new source/temp file fails run/check.
- Per-cell checkpoint: both `manifest_<tag>.json` and
  `diagnostics_<tag>.json` exist and validate (design sha, cell identity,
  schema, trace length/finite, boundary rows, v2 fields). `--resume` (default)
  skips complete cells (`common.progress_tick(tag, cached=True)`), refuses
  partial checkpoints, and never duplicates rows. `--run` writes only under
  the separate results tree, exports progress via `--progress-file`, exposes a
  SIGUSR1 flush/exit-99 path, and has no `--max-stocks`/`--horizon-days`/
  selection/ranking/re-scoring/confirmation flags. `--run --resume` supports
  `--tags` only to select planned cells for the measured one-cell pilot and
  SIGTERM+resume smoke test in separate artifact-side results roots; it cannot
  change targets, horizon, configs, seeds, method or settings. The queued job
  runs all 10 planned cells with no subset and writes the fresh
  `results/seasonal_diagnostics_v2/` tree.
- Cost/resources: one local detached CPU job, 1 core, `wallClockHours=2`,
  `noProgressMinutes=30`, thread env `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`,
  `JAX_PLATFORMS=cpu`, `PYTHONUNBUFFERED=1`,
  `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"`.
  Sizing from E-0021
  (§1) predicts worst-case < 45 min even if every cell reached 30 blocks;
  expected much less because the two-consecutive criterion stops earlier. The
  one-cell pilot measures actual elapsed before queueing and is not evidence.
  One job at a time; this attempt queues exactly one experiment and stops.

## 10. Non-claims

- This repair is authorized by D-051 after the preserved v1 bundle returned
  `failure_requires_amendment` on the diagnostic-validity trigger
  `elbo_tail_not_settled`. The v1 bundle (`failure_evidence_v1/`) is never
  edited; the v2 design changes only the pre-registered ADVI iteration
  schedule/completion rule (keeping the v1 tail window, tolerance, panel,
  model, data, seeds, thresholds, boundary formulas, MAP/NUTS inputs and
  smoothing baseline unchanged). No smoothing, no seasonal-potential model
  change, no protocol amendment and no frozen/sealed-bundle edit.
- No configuration is selected, ranked or re-scored; `SELECTED_CONFIG`
  remains `seasonal_reg_on`; frozen confirmation numbers unchanged; these 10
  cells are a separate `seasonal_diagnostics` panel, never pooled with,
  substituted for or compared as confirmation or posterior-predictive panels.
- No new confirmation claim of any kind; no paper/`CLAIMS.json` edit.
- Existing NUTS diagnostics are all cap-inactive (24 `^GSPC` sources
  under-mixed 0/24 usable; 2 distinct temperature source fits well mixed; 8
  synthetic target cells cap-inactive 0/8 usable); no cap-active real-target
  NUTS fit exists, so no cap-attributable NUTS mixing claim.
- Mean-field diagonal ADVI is an approximation, not a NUTS posterior; no
  convergence, posterior-validity, covariance-preservation or
  interval-validity claim; `converged_flag` is a mechanical ELBO-block flag
  only, and a settled trace is not evidence that the variational posterior is
  accurate or that the potential is safe.
- `smoothing_not_required` means only that the unchanged pre-registered rule
  did not trigger under the repair protocol on this fixed panel; it makes no
  general claim that the piecewise potential is validated or that smoothing
  is never needed, and no compared smoothed-model run was performed.
- No calibration/coverage/CRPS/PIT/sharpness/interval-validity/covariance/
  accuracy/significance/selection/causal/seed-distribution/§11/new-
  confirmation/paper claim; one fixed origin/split panel, no full-panel claim.
- No source refit, no temperature/smart-home refit, no NUTS target refit, no
  data fetch/network/GPU/HPC, no second experiment while one is active, no
  test deletion or weakening, no history rewrite/force push/self-review/merge.

## 11. Verification, tests and red-before probes

`tests/test_seasonal_diagnostics.py` is offline (tmp_path only, no ADVI
sampling, no results-tree write from tests/`--check`, <60 s) and covers:
preflight rejection classes (wrong config/design/v1-evidence/confirmation/
section11/section11_smart_home/mechanism/map_multistart/data/temp-trace/
universe digests, low disk); source/temp cache gate refusing missing/
mismatched/stray files before the first fit; deterministic `--plan`; the
`capture_elbo` wrappers (exact forwarding, sequential refine stops at the
first two consecutive passing block endpoints, stops at the 30-block cap when
unsettled, records checkpoint history, returns the exact approx object,
restores both methods even on exception); `elbo_summary_from_hist` fields/
flags on variable-length synthetic traces including nonfinite and invalid
lengths; exact boundary formulas/categories/zero-E_old guard/cap-off structural
rows; the smoothing decision rule mapping synthetic settled/failure diagnostic
inputs mechanically to `smoothing_not_required` and
`failure_requires_amendment` (both trigger classes, no smoothing ever applied);
MAP-gradient and NUTS summaries recomputed from synthetic sealed tables;
v1-evidence pin verification; deterministic byte-identical `--collect`; `--check`
green on the committed bundle and tamper rejection naming the row/cell for a
missing/extra/tampered table row, tampered input digest, tampered MANIFEST/
DESIGN/v1 pin, changed threshold/decision/stopping wiring, or forbidden label/
selection/ranking/seed-tag mismatch. Three red-before probes are archived under
`.pi/artifacts/tasks/T-035/` (missing cell/input names it; tampered committed
table/digest/archive makes `--check` non-zero naming the row/cell; stale/
forbidden label/threshold/decision/seed-tag mismatch names the cell).
