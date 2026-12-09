# Synthetic mechanism study (B-08 / T-016)

A controlled, fully synthetic experiment that asks **when does transfer help,
do nothing, or hurt** in Vangja's trend/seasonal transfer mechanism.  It is the
mechanism evidence behind the "when transfer helps" framing that the observed
stocks/smart-home runs cannot supply: the observed studies are correlational,
their two transfer arms are not the same treatment, and development vs
confirmation is not like-for-like.

This study is not a real-data study.  It reads no dataset, makes no network
call, fits no real series, scores no observed panel and edits no paper file.
The entities are additive synthetic series generated from frozen seeds.

## Frozen design (see `protocol.json`; sha256 in `PROTOCOL.sha256`)

- **DGP**: `y(t) = level0 + slope*t + amp1*sin(2*pi*(t+phase)/7)
  + amp2*sin(4*pi*(t+phase)/7) + Normal(0, sigma)`, with `level0 = 10`,
  `slope ~ U(0.06, 0.14)` per day, `amp1 ~ U(0.8, 1.2)`, `amp2 = 0.3`,
  `phase ~ U(0, 7)` days and `sigma ~ U(0.2, 0.4)` per (context, draw).
  The context is 365 or 1460 days; the target's training window is the last
  14 or 56 days up to the origin and its test horizon is the 7 or 28 days after
  the origin (the real study's geometry: context ends at the origin).
- **Match levels**: `aligned` (same trend and weekly waveform),
  `opposite_trend` (target slope is the negative of the source's),
  `seasonal_phase_mismatch` (the weekly waveform is sign-flipped, trend
  aligned) and `target_has_no_signal` (a constant plus noise).
- **Grid**: 32 scenarios (4 match x 2 target-history x 2 horizon x 2
  context-certainty) x 5 draws x 5 arms = 800 target cells, 10 unique ADVI
  source fits.  The 5 draws were selected by the pre-registered timing rule
  (projected 0.135 h at D=5, see `protocol.json:cost_rule`).  The probe
  transcript records protocol sha256 `061f0ede...`, an unarchived pre-freeze
  draft with the same grid; only its measured seconds entered the frozen
  `cost_rule.measured`, and the D=5 decision has a 44x margin.
- **Arms**: `target_only`, `pooled_context` (source as an extra complete-pooling
  group, no posterior), `trend_transfer`, `seasonal_transfer`, `both_transfer`
  (parametric priors from the source's ADVI posterior).  Every component,
  pooling, loss and changepoint kwarg is identical across arms; only the
  arm's `tune_method`, `idata` and `include_source_in_target` differ.
- **Sources/targets**: ADVI (`n=20000`, `samples=2000`) for the source; MAP
  (`mapx`) for the target; every fit has a recorded seed.  Source fits are
  deduplicated by (source frame hash, model spec, seed) and cached.
- **Metric**: Relative MAE vs persistence on the target group only, in the
  model's scaled space, computed with `vangja.utils.relative_mae` and
  `vangja.utils.persistence_forecast`.  The only exclusion is persistence
  MAE (scaled) `< 1e-3`; the boundary `1e-3` is included.  Every excluded or
  failed cell is listed with its reason and attempt count.
- **Endpoints**: the primary contrast is `both_transfer / target_only` paired
  within (scenario, draw), per match x target history; the secondary contrasts
  are `trend_transfer / target_only`, `seasonal_transfer / target_only`,
  `both_transfer / pooled_context` and `pooled_context / target_only`.
  Intervals are 10,000-resample draw-cluster bootstrap percentiles (seed
  20261208); with five draws they are descriptive, not nominal-coverage CIs.
- **Negative transfer**: share of paired units with ratio `> 1.0` (any) and
  `> 1.10` (material) per regime and per match x history.  The 10 % tolerance
  is fixed before any formal result.
- **Hypotheses H1-H4** and their fixed verdict rules are in
  `protocol.json:hypotheses`; the report evaluates them once.  The H2-H4
  rules name "four cell medians" while their regimes span both target
  histories (eight history x horizon x context cells).  The headline keeps
  the pre-result run-commit reading (short-history primary); the
  both-histories reading (any disagreement yields `inconclusive`, added after
  the run at `fec4371`) is printed as a disclosed sensitivity and cannot
  change the headline, so no grouping was selected on the result.
- **Diagnostics**: a pre-registered 8-cell NUTS subset (aligned and seasonal
  mismatch x 2 contexts x `both_transfer`/`target_only`, long history,
  4-cycle horizon, draw 1).  It is reported as measured and is never used to
  drop a cell or an arm.  All 8 cells fail the project's convergence gate
  (R-hat < 1.01, ESS_bulk/ESS_tail > 400) and the 10 ADVI source fits carry no
  convergence diagnostic, so the subset is a diagnostic, not a validation of
  the reported numbers.

## Run it

The study has one entry point:

```bash
# full synthetic run (resumable; writes fixed_case_studies/mechanism/results/)
uv run python fixed_case_studies/run_pipeline.py --study mechanism --profile full \
    --run-id mechanism-full-2b2b013

# fast check: 1 scenario x 5 arms x 1 draw into fixed_case_studies/results_smoke/
uv run python fixed_case_studies/run_pipeline.py --study mechanism --profile smoke

# plan only: no fit, dry_run:true / ok:false
uv run python fixed_case_studies/run_pipeline.py --study mechanism --dry-run
```

`--study all` deliberately does **not** include mechanism.  A smoke run writes
only under `fixed_case_studies/results_smoke/`; it can never touch
`fixed_case_studies/mechanism/results/`.

The runner writes one JSON checkpoint per cell under
`fixed_case_studies/mechanism/results/cells/`.  A completed cell is skipped on
resume and its file is not rewritten.  `results/progress.json` is the
watchdog marker; the resume command is the same command with the same
`--run-id`.

The report stage writes the committed bundle:

```
fixed_case_studies/mechanism/summary/
  per_unit.csv  exclusions.csv  failures.csv
  aggregate.csv  negative_transfer.csv  diagnostics.csv  series_hashes.csv
  table_mechanism.tex  figure_mechanism.pdf  REPORT.md
  MANIFEST.json  SHA256SUMS
```

Verify it without the gitignored results tree:

```bash
uv run python fixed_case_studies/mechanism/report.py --check
sha256sum -c fixed_case_studies/mechanism/summary/SHA256SUMS  # entries are repo-root relative
uv run pytest tests/test_mechanism.py -q
```

`--check` re-derives the accounting, every aggregate and negative-transfer row,
every series hash from the protocol and seeds, the counts and the hypothesis
verdicts, and verifies `MANIFEST.files` and `SHA256SUMS`; it does not
regenerate `REPORT.md`, the table or the figure (those need the gitignored run
manifest).  `MANIFEST.report_code_commit` names the commit whose `report.py`
reproduces the bundle byte for byte; the bundle is committed as its child.

## How to read the numbers

- A ratio **below 1** means the arm has a lower MAE than the comparator on the
  same target and draw; **above 1** means it is worse.  For the four
  non-pooling arms the persistence denominator is identical within a pair, so
  the ratio is exactly MAE(arm)/MAE(comparator); `pooled_context`'s maxabs
  scale is 0.19 % larger in the example cell (0.000-14.618 %, median
  0.358 %, across the 156 scenario-draw groups; scaled persistence MAE
  0.011955 vs 0.011978), so its ratio is rel_mae-based.
- `both_transfer / target_only` is the primary endpoint.  `pooled_context /
  target_only` separates pooling from the transfer potential; `both_transfer /
  pooled_context` asks whether the posterior prior adds beyond co-learning.
- The `seasonal_transfer` arm tests the **parametric seasonal prior only**: the
  seasonal amplitude cap is inactive here because the weekly period (7) is not
  longer than twice the smallest group (14 or 56 observations), so `lam = 0`.
  The trend potential is active with `loss_factor_for_tune = 1.0`.
- The source posterior is ADVI mean-field, so the transferred prior is a
  diagonal moment-matched prior.  The study measures accuracy under this
  frozen mechanism, not sampler adequacy or covariance preservation.
- "Supported" in the H1-H4 verdicts means the fixed directional rule at the
  0.10 material margin is met in every named cell; it is not a significance
  test.  "Inconclusive" is a real outcome and is reported as such.  Where the
  frozen rule's "four cells" is ambiguous between the two target histories,
  the headline is the pre-result run-commit reading (short-history primary);
  for H3 that is `supported`.  The both-histories reading (any disagreement
  yields `inconclusive`) is printed as a disclosed sensitivity and gives
  `inconclusive` for H3, but it is not the headline and it cannot revise a
  verdict.  Both verdicts and both readings are printed in `REPORT.md`; the
  frozen rule text, grid, seeds, metric, epsilon and tolerance are unchanged.
- The epsilon exclusion is applied on each fitted model's own maxabs scale.
  Measured in `per_unit.csv`, `pooled_context` differs from the other four
  arms (it includes the source group in the fit): its scale is 0.19 % larger
  in the example cell and 0.000-14.618 % larger across the 156 (scenario,
  draw) groups (median 0.358 %).  The protocol's `scaling_note` sentence that
  the transfer arms include the source range does not match the measured
  values.  Exclusions were arm-symmetric in this run
  and the excluded no-signal cells have material both/target MAE ratios
  (4.62-30.56), so the exclusion does not create the no-signal harm.

## What this does not establish

- External validity to real stocks or smart-home series (the DGP is additive,
  homoscedastic and known; no changepoints, yearly seasonality, gaps or
  regime shifts).
- Real-data transfer strength (ADVI mean-field sources).
- Sensitivity to a different trend, seasonal or noise family.
- The seasonal amplitude cap's behaviour (inactive here).
- The stocks study's exact configurations (complete pooling and 0 changepoints
  here; partial pooling and 25 changepoints there).
- A nominal-coverage confidence interval (five draws; the bootstrap interval is
  descriptive).
- Typical effect sizes: the aligned target is the source's signal family,
  `opposite_trend` negates the trend while keeping the weekly wave and
  `seasonal_phase_mismatch` negates the wave while keeping the trend, and the
  target model is correctly specified, so the large ratios are bounds for this
  DGP family.
- Source-posterior adequacy: the ADVI source fits carry no convergence
  diagnostic and the 8-cell NUTS subset is under-mixed by the project gate.
- Strict isolation of `target_only`: every arm uses the source's time
  normalisation (`t_scale_params`); the four non-pooling arms share no y value
  with the source, but `pooled_context` deliberately adds the source series as
  an extra group (that is the pooling arm).
- Any paper claim: this bundle is claim-ready evidence, but putting a number
  in the manuscript requires a PAPER-state `CLAIMS.json` entry.

## Integrity

- `protocol.json` is frozen by `PROTOCOL.sha256`; the runner and the report
  recompute the hash at startup and exit non-zero with
  `MECHANISM_PROTOCOL_HASH_MISMATCH` if one byte changed.
- No module under `fixed_case_studies/mechanism/` imports the stocks,
  smart-home, confirmation or `vangja.datasets` packages.
- No scenario, arm, seed, metric, epsilon, exclusion, horizon, endpoint,
  tolerance or hypothesis changed after the first formal cell.  The H2-H4
  evaluator gained a both-histories sensitivity after the run (commit
  `fec4371`, the ambiguous "four cells").  It is printed in `REPORT.md` with
  both verdicts, and the headline deliberately stays the pre-result
  short-history reading, so the sensitivity does not revise a hypothesis
  verdict.  It can be more conservative (H3: `inconclusive` vs the headline's
  `supported`) or, where it softens a refuted reading, less so; that price is
  disclosed rather than presented as a pure improvement.
- Provenance notes: the design pilot's transcript is dated 23 minutes after
  the freeze commit and 4 minutes before the formal run, and it ran the
  short-history, 4-cycle cell (L=14, H=28); the frozen protocol text calls it
  "pre-freeze", which is inaccurate, and it cannot have selected the frozen
  design.  The timing probe ran on an unarchived pre-freeze draft protocol and
  only its measured seconds entered the frozen cost rule.  The transcripts are
  gitignored; their sha256 are recorded in `MANIFEST.local_evidence`.
- The per-cell results tree and the source cache are gitignored (the B-11
  class); the committed bundle records their hashes and the run manifest
  sha256, and `report.py --check` re-derives the aggregates and every series
  hash from the committed CSVs and the frozen protocol.
