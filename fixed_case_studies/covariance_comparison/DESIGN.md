# Joint transfer vs marginal moment matching — frozen comparison design

- **Task:** T-023 (P0-17), plan item `Vangja-project/REVIEW/PLAN.md:205-216`.
- **Protocol:** `Vangja-project/REVIEW/PROTOCOL.md` §8
  (`:206-238`), §9 (`:240-270`), §11 (`:278-299`).
- **Status:** **design frozen; no marginal cell has been fitted, scored or
  inspected.** The joint comparator cells *were* scored before this design
  (they are the frozen confirmation run and its §11 reproduction), which is
  why this design is labelled post-hoc in §9.
- **This file's sha256** is committed as `DESIGN.sha256` and is recorded in
  the dry-run plan and its manifest. Any change to this design requires a new
  digest and a recorded decision; it must happen before the P1-3 fits.

## 1. What P0-17 is, and what it is not

P0-17's done-when is: *"The pipeline and frozen comparison design support
joint transfer versus marginal moment matching. (Mean-field ADVI may remain
for development screening but must not be used as evidence of covariance
preservation.)"*

This task delivers **the pipeline record plus this frozen design**, not a
result:

- the marginal (`tune_method="parametric"`) transfer now records and writes a
  truthful §11 artifact (`label="parametric_mean_sd"`,
  `transfer_mode="marginal"`, `joint_covariance_used=false`, structural gap
  `joint_covariance_not_used`);
- this document freezes the 48-cell comparison and its analysis rules;
- `run.py --plan` enumerates the cells and writes a plan with the frozen
  input digests. It fits nothing.

**Not in P0-17:** the 48 marginal fits (P1-3), posterior predictives or
calibration (P1-4), paper changes (B-05/B-06, PAPER state), repeated-seed
stocks analysis (P1-10). No covariance-preservation, calibration,
robustness or accuracy claim is made by this task.

## 2. Protocol reading (stated explicitly, as the brief requires)

PROTOCOL §8 mandates fitting the finalist source with a covariance-capable
method (performed; the 24 confirmation sources are NUTS but they fail the
usability gate in §6) and comparing the **joint**
transfer prior directly with **marginal moment matching**, saving source
draws, diagnostics, covariance/correlation matrices, transferred-prior
covariance, forecasting results and calibration/uncertainty results. The
result classifies the paper contribution as one of the four options in §7.

This design **does not**:

- change `fixed_case_studies/stocks/config.py` (its sha256 stays
  `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52`),
  `CONFIRMATION_CONFIGS`, `SELECTED_CONFIG`, `MAIN_MATRIX`, `TARGETED`,
  `FINALIST_PAIRS`, any origin, split, seed, metric or exclusion;
- add the twins to any selection matrix or to the frozen confirmation run;
- re-select a configuration. `seasonal_reg_on` remains the selected
  configuration whatever this comparison shows;
- treat the comparison as a second confirmation. It is the §8-mandated
  evaluation of an already-frozen pair, labelled post-hoc in §9.

The comparison arm lives in `fixed_case_studies/covariance_comparison/`, a
new module outside the frozen registry. The author's reading is that this is
**not a protocol amendment**: §8 asks for exactly this comparison, and the
frozen protocol explicitly contemplates the parametric arm ("marginal moment
matching"). The methodologist is asked to confirm or reject this reading; if
it says an amendment is required, T-023 stops BLOCKED and no run is made.

## 3. Arms

The two joint-transfer finalists named by §8 are `seasonal_reg_on` (the
selected configuration) and `transfer_only`. Their marginal twins are
`seasonal_reg_on_marginal` and `transfer_only_marginal` in
`covariance_comparison/config.py`.

Each twin is `dataclasses.replace(stocks.CONFIGS[joint], ...)` with exactly
three fields changed:

| field | joint comparator | marginal twin |
|---|---|---|
| `name` | `seasonal_reg_on` / `transfer_only` | `<joint>_marginal` |
| `description` | frozen registry text | comparison-arm text |
| `tune_method` | `prior_from_idata` | `parametric` |

Every other `StockConfig` field (`lt_loss_factor`, `fs_loss_factor`,
`lt_pool`, `fs_pool`, `lt_shrinkage`, `fs_shrinkage`,
`include_context_group`, `negative_control`, `high_weight_subset`,
`n_changepoints`) is identical by construction; the test asserts
field-by-field equality with `dataclasses.asdict` minus those three fields.

`build_target_model` (`fixed_case_studies/stocks/runner.py:242-268`) turns
`tune_method` into both transferred components (trend slope and yearly
Fourier coefficients); `delta_tune_method` is `None` in every frozen config,
so the twin transfers the **same two source variables** as its comparator —
the prior construction differs (`prior_from_idata` joint MVN vs independent
per-variable mean/sd). The weekly Fourier component has `tune_method=None` in
both arms and is never transferred.

**The contrast is the full transfer construction, not "correlation alone".**
The component definition differs by pooling mode.

- With `individual` pooling the joint arm draws a location from the MVN and
  places a Normal of the source scale on it (`linear_trend.py:726-731`,
  `fourier_seasonality.py:481-486`), while the marginal arm uses the mean/sd
  directly (`linear_trend.py:721-723`, `fourier_seasonality.py:473-478`). The
  joint prior's marginal sd is therefore about `sqrt(2)` times the marginal
  arm's (analytic: `sqrt(sd² + sd²)`), not merely correlated.
- With `partial` pooling both arms use the same shared-parameter plus
  hierarchical-offset structure. The joint arm's shared parameter is a
  `Deterministic` of the MVN draw and the marginal arm's is a `Normal` with
  the same moments; the offset and its scale prior are identical in both arms
  (`linear_trend.py:539-566`, `fourier_seasonality.py:366-393`). So
  `seasonal_reg_on` has **no prior-width inflation**; its contrast is the MVN
  dependence (conditional shrinkage) plus the `Deterministic`-vs-free
  parameter and the different initvals.

An MVN prior shrinks toward the conditional mean whenever off-diagonal mass is
present, so correlation and conditional-shrinkage strength are inseparable in
this construction. `transfer_only` (individual) is consequently a two-factor
twin. Interpretation limit, frozen here: **covariance-attributable wording is
scoped to `seasonal_reg_on`; `transfer_only` is descriptive only** and any
difference it shows cannot be attributed to covariance alone.

## 4. Cells, origins, seeds and sources

- **24 frozen confirmation origins** from
  `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` (hash-verified
  against its `.sha256` sidecar):
  2023-01-01 … 2023-12-01 and 2024-01-01 … 2024-12-01 (monthly).
- **24 × 2 = 48 marginal cells**: one twin per origin per config.
- **Paired target seeds.** The joint confirmation cells used
  `seed_for(origin_index, ci)` with `ci` the index in
  `run_pipeline.CONFIRMATION_CONFIGS` (`seasonal_reg_on` = 0,
  `transfer_only` = 2; `fixed_case_studies/stocks/runner.py:487`). Each twin
  reuses its comparator's seed exactly, for all 24 origins:
  `seed_for(oi, 0) = 42 + 100·oi` and `seed_for(oi, 2) = 44 + 100·oi`.
  The test asserts equality for all 24 origins and against
  `run_pipeline.CONFIRMATION_CONFIGS`.
- **Same cached NUTS source per origin.** The source-fit seed is
  `source_seed_for(origin)` (constant across configurations of an origin,
  `runner.py:479`), so the twin reads the identical cached
  `source__<origin>__nuts__seed<source_seed>` posterior set (`.pkl`,
  `.json` t-scale, `.fit_info.json`) that its joint comparator used. The 24
  sets and their digests are listed in §11; they are the ones the frozen
  confirmation run created and the §11 reproduction reused. **No source is
  refit by the marginal arm**, and a missing cache entry blocks the cell
  rather than silently refitting.
- **Cells are enumerated deterministically**, origin-major then twin order
  `("seasonal_reg_on", "transfer_only")`, by
  `covariance_comparison.config.expected_cells()`. The tags are
  `<config>__<origin>__seed<seed>` via `common.uncertainty_tag`; the test
  asserts all 48 are unique and disjoint from every tag in
  `section11/index.csv`.

The full cell table (origin, twin, seed, source stem/digest, joint tag/digest)
is written by `run.py --plan` to `plan.json`; the plan is the machine-readable
form of this section.

## 5. Pairing and endpoint

- **Pairing unit:** `series × origin`. A series present in only one arm is
  not paired; the count is reported, never silently dropped.
- **Exclusions:** a unit is excluded when the persistence denominator is below
  `REL_MAE_EPSILON` (`common.py:46`), exactly the frozen metric rule. The
  denominator is the same scaled persistence for both arms of an origin, so
  the exclusions should coincide; the P1-3 report prints both counts and the
  number of units dropped before pairing. Failed fits are reported as
  failures, never as missing units.
- **Endpoint:** per-unit `Relative MAE` difference
  `diff_rel_mae = rel_mae(marginal) − rel_mae(joint)`.
  Positive = the joint transfer was more accurate on that unit.
- **Aggregation:** median of the paired differences, per twin, per origin and
  pooled; **each arm's median Relative MAE on the paired subset** (the full
  per-arm aggregate, PROTOCOL §4, is in the units artifacts), the mean, IQR,
  share of positive differences and share of `|difference| > 1e-3` are
  reported beside it. The paired median is the primary **descriptive**
  quantity, not a decision threshold. Median-of-differences is not
  difference-of-medians: when the paired median and the difference of the two
  arm medians disagree in sign, the report says so and makes no practical-gain
  wording.
- **Uncertainty:** the existing two-way block bootstrap
  `common.two_way_block_bootstrap` (`common.py:598`), **2000 iterations**,
  seed 0, resampling **series** and **half-year origin blocks**
  (`block_by="half_year"`, the frozen §9 convention). The function keeps rows
  whose series and block are in the resampled **sets** (`isin`); it does not
  resample with multiplicity. With four half-year blocks only 15 distinct
  non-empty block subsets exist, and 365-day horizons still overlap across
  adjacent blocks. The percentile interval is therefore **descriptive**: no
  nominal significance claim, no p-value, no "significant" wording, and
  `prop_diff_lt_0` is a share, never a p-value. The design also reports the
  per-origin medians so a single origin cannot drive the pooled number
  unnoticed.
- **No seed averaging:** each arm has exactly one seed per cell (the frozen
  confirmation seed); no seed-average is formed. A variance claim would need
  P1-10's repeated-seed design and is out of scope.

## 6. Covariance summary (pre-declared)

Source: **one** joint `transferred_prior_<joint_tag>.json` payload per origin
(`label="prior_from_idata_mvn`), indexed by `section11/index.csv` and restored
from the producing worktree's gitignored `stocks/results/confirmation/` tree
per §9.7 (the sealed `section11/` bundle holds the index and digests, not the
payload bytes). The two finalists transfer the same
two source variables from the same cached source, so their joint matrices are
identical at an origin (checked for all 24: identical mapping, mean and
correlation; only tag/config attrs and the source `.nc` digest differ). Using
one payload per origin avoids double-counting the same posterior: **24 unique
priors, not 48.**

For each origin, for the **joint** vector and separately per **variable**
(trend slope; Fourier coefficients): the off-diagonal absolute correlations
`|ρ|`; report count of pairs, max, median, q0/q25/q50/q75/q100 and the share
with `|ρ| ≥ 0.30`.

**Source usability gate.** A source posterior is a usable covariance estimate
only if it passes the project's NUTS gate **strictly**: max R-hat < 1.01, min
ESS-bulk > 400, min ESS-tail > 400, min BFMI > 0.3, 0 divergences and 0
max-tree-depth hits (`section11/diagnostics.csv`, one row per origin). An
origin contributes to the covariance leg only if its source passes this gate.

**Per-origin rule.** An origin counts as meaningful when its source is usable
**and** its joint prior has max off-diagonal `|ρ| ≥ 0.30` **and** median
off-diagonal `|ρ| ≥ 0.10`. The covariance leg is **usable** when at least
**18 of the 24** origins have a usable source (75%): claiming *absence* of
covariance is a stronger statement than claiming presence, so it needs most
origins usable. Meaningful covariance is only evaluated on a usable leg and
is **established** when at least **12 of the 24** origins qualify (50%). The
full 24-row table (usable? max, median, rule holds, counts toward the leg)
and the pooled quantiles are always reported, so no reader depends on the
thresholds. The frozen denominator is the 24 confirmation origins; a caller
cannot shrink it by passing fewer payloads.

**Exposure, stated honestly.** The thresholds were fixed before any marginal
fit and before any correlation statistic was computed for this design, but
the 24 joint priors already existed and were computable. This is a post-hoc
design; the rule is descriptive, not a hypothesis test, and it must not be
described as blind pre-registration.

The trend slope's per-variable correlation block is 1x1 and therefore empty
by construction (one coefficient); the report says so instead of printing a
blank block.

**What it can and cannot say.** The summary describes the correlation
structure of the *prior the target fit received*, not covariance preservation
in the target posterior. The committed diagnostics already settle the gate:
`section11/diagnostics.csv` has max R-hat 1.074–1.459, min ESS-bulk 4.35–37.7
and 974–992 of 1000 draws at max tree depth in **every** one of the 24 rows,
so **0 of 24 sources is usable**. `covariance_usable` is therefore false and
the §8 outcome is `no_empirical_claim` **before any marginal fit** — reported
as "attempted; no source meets the gate", never as "not performed". The 48
marginal fits buy only the descriptive point-forecast contrast. The
forecasting leg's prior means also come from those fits, so a null or
negative forecast result is not evidence about covariance-preserving transfer
in general.

## 7. Classification (pre-declared)

The four options are quoted verbatim from
`Vangja-project/REVIEW/PROTOCOL.md:228-238`:

> - **Main contribution:** meaningful covariance is present and joint transfer
>   improves forecasting, calibration, or robustness.
> - **Secondary contribution:** meaningful covariance is present, but practical
>   gains over marginal transfer are limited.
> - **Package capability only:** joint transfer adds no measurable scientific
>   value in the evaluated settings.
> - **No empirical covariance claim:** the covariance-capable comparison is not
>   performed.

Pre-declared mapping (canonical key → wording):

| evidence (frozen) | outcome |
|---|---|
| comparison not performed, or the covariance leg is not usable (< 18/24 sources pass the gate) | `no_empirical_claim` — "No empirical covariance claim" |
| covariance leg usable, but meaningful covariance not established (< 12/24 origins) | `package_capability_only` — "Package capability only" |
| meaningful covariance established (≥ 12/24) | `secondary` — "Secondary contribution" |
| meaningful covariance **and** calibration/robustness evidence **and** a covariance-isolating design | `main` — "Main contribution" |

**`main` is not reachable in P1-3.** Every target fit is MAP, so calibration
and robustness are untested; the individual-pooling twin additionally carries
the prior-width confound (§3), so a point-forecast gain cannot be attributed
to covariance. The design therefore pre-commits to at most "Secondary
contribution" even when the point-forecast difference favours the joint arm.
Reaching "Main contribution" requires P1-4's calibration/posterior-predictive
evidence and/or a design that isolates covariance from conditional shrinkage.
`compare.classify(..., main_supported=True)` exists only for such a future
design; the P1-3 runner must not pass it.

**Fourth-row qualifier.** When the 48 cells ran but no source meets the gate,
the report must write "attempted; no source posterior meets the usability
gate, so no covariance evidence exists", not "the comparison was not
performed". The protocol's fourth row is the closest truthful option; it must
not be used to imply that the forecast contrast was skipped.

**All four rows are reported with numbers**, including the forecast contrast;
dropping or suppressing the comparison after seeing it is a protocol
violation (the file-drawer condition).

**Reporting rule.** `practical_gain` (both per-twin paired medians > 0) is
reported as a descriptive Boolean beside each arm's median Relative MAE on
the paired subset, the paired IQR, the bootstrap interval, the
sign-disagreement flags and the effect size. It does not change the outcome
above. The "pooled" median over both twins double-counts each series × origin
and is descriptive only. Wording is sign-aware:

- positive in both twins: "the point-forecast median difference favours the
  joint arm on these frozen origins; not attributed to covariance" — for
  `transfer_only` because its individual-pooling joint prior is about
  `sqrt(2)` wider, for `seasonal_reg_on` because an MVN dependence effect is
  inseparable from conditional shrinkage plus the `Deterministic`-vs-free
  parameter and different initvals (§3); both remain conditional on the
  under-mixed sources;
- negative: "no practical gain over marginal transfer (median difference
  negative)" — never "limited gains";
- twins disagree in sign: "the two twins disagree in sign; no coherent
  point-forecast direction".

If the paired median and the difference of per-arm medians disagree in sign,
the text says so and makes no gain claim. If the two twins disagree in sign,
the report states that there is no coherent point-forecast direction; that
prohibits any gain wording and the outcome stays at most `secondary` (never
`main`).

## 8. Post-hoc label and non-claims

**Post-hoc, §8-mandated.** The joint comparator cells were scored before this
document was written. This is therefore *not* a new confirmation, *not* a
pre-registered hypothesis test and *not* a re-selection: it is the §8
comparison of two already-frozen transfer modes on the frozen confirmation
origins. The selected configuration stays `seasonal_reg_on` regardless of the
result, and no twin ever enters `CONFIGS`, `MAIN_MATRIX`, `TARGETED`,
`CONFIRMATION_CONFIGS` or `SELECTED_CONFIG`.

Non-claims, frozen before the run:

1. **No nominal significance claim.** The two-way block bootstrap interval is
   descriptive; no p-value, no "significant"/"confirmed" wording.
2. **No calibration claim.** MAP targets, no posterior predictives; the run
   cannot support coverage, CRPS, PIT, sharpness or calibration by horizon.
3. **No covariance-preservation claim from point forecasts.** A forecast gain
   does not show that the source posterior covariance transferred correctly;
   the covariance evidence is only the joint prior's correlation summary.
4. **No well-mixed-source claim.** The 24 reused NUTS sources are under-mixed
   (P0-15 disclosure); the covariance is the prior the fit received.
5. **No selection claim.** The comparison cannot change the selected
   configuration or the frozen study's headline.
6. **No claim from the parametric arm alone.** The marginal arm exists only to
   contrast the joint prior; it is not a new candidate model.
7. **No "preserved" wording.** Even a meaningful joint-prior correlation
   summary is a property of the transferred prior, not evidence that the
   target posterior preserved the source covariance.
8. **No uncertainty/calibration evidence.** PROTOCOL §8's "calibration and
   uncertainty results" save item is **unmet** by P1-3: targets are MAP and
   the `map_residual_heuristic` draws are not posterior predictives. The P1-3
   report must list this as a protocol-requirement gap and never cite those
   draws as uncertainty evidence.
9. **No transfer-strength claim from under-mixed sources.** The object of
   study is the prior each target fit received, not a stable source posterior.

## 9. What the P1-3 run must produce (exact evidence)

A separate queued experiment record (not this task) must run exactly the 48
cells enumerated in §4/`plan.json`, using the frozen source cache and target
seeds. It must produce, and the report must cite:

1. 48 marginal cells: `units_<marginal_tag>.csv`, `manifest_<marginal_tag>.json`
   with a §11 uncertainty block, `transferred_prior_<marginal_tag>.json`
   (`label=parametric_mean_sd`, `joint_covariance_used=false`, digest of the
   source draws), `source_posterior_<marginal_tag>.nc`,
   `predictive_draws_<marginal_tag>.npz` (labelled MAP heuristic) and
   `per_horizon_errors_<marginal_tag>.csv`.
2. A per-cell digest table for the marginal artifacts and the 48 joint
   comparator files, verifying the joint `units_<joint_tag>.csv` sha256
   against `confirmation/cells.csv` and the joint
   `transferred_prior_<joint_tag>.json` sha256 against `section11/index.csv`.
   A mismatch or missing file blocks the comparison; the joint arm is never
   re-fitted or silently re-derived.
3. The paired-unit table and the `summarize_pairs` JSON: per-twin, per-origin
   and pooled paired medians, **each arm's median Relative MAE**, IQR, share
   positive, share `|diff| > 1e-3`, the bootstrap settings/interval, the
   sign-agreement and sign-disagreement flags, and the exclusion/pairing
   counts (`n_paired`, `n_joint_only`, `n_marginal_only`, non-finite counts,
   zero `n_unexplained_unpaired`).
4. The per-origin covariance table (`compare.per_origin_covariance`): 24 rows
   with source usability, max/median `|ρ|`, per-origin rule, counts toward
   the leg; the pooled quantiles; the two Booleans (`covariance_usable`,
   `covariance_meaningful`); `practical_gain`; and the one classification key
   + verbatim PROTOCOL wording.
5. The experiment record with commit SHA, exact command, seeds, source-cache
   digests, expected outputs, checkpoint dir, `--resume` command, idempotency
   key and a local resume smoke test (per the loop's compute rules).
6. A limitations paragraph repeating §8's non-claims, the under-mixed source
   disclosure, the MAP-only gap in §8's calibration/uncertainty save item,
   and the prior-width confound.
7. **Preconditions, checked rather than assumed:**
   - seeds come from `plan.json`/`expected_cells()` and are passed explicitly
     to `runner.run_cell`. Do **not** invoke `03_run_confirmation.py
     --configs` with the twins: that script derives the seed from the
     position in `--configs`, so a twin would get `seed_for(oi, 1)` instead
     of its comparator's `seed_for(oi, ci)`.
   - the 24 source-cache triples (`.pkl`, `.json`, `.fit_info.json`) are
     restored from the same producing-worktree tree into
     `<out_dir>/source_cache/` (the path `runner.py:370` reads) and
     digest-verified against `section11/MANIFEST.json` **before the first
     fit**. `load_or_fit_source` silently refits when a `.pkl` is missing
     (`stocks/runner.py:545-566`); that is forbidden here, so a missing or
     mismatched entry stops the run. Every marginal cell's recorded
     `transferred_prior.source_draws_sha256` must equal its joint
     comparator's, so a silent refit cannot pass as the frozen source.
   - `out_dir` is a dedicated comparison results directory, never
     `stocks/results/confirmation`.
   - each origin's `universe_sha256` equals `confirmation/cells.csv`, and the
     joint per-unit panel is verified against `confirmation/cells.csv`
     `units_sha256`; the joint prior payloads are verified against
     `section11/index.csv`.
   - the joint per-unit files and the 24 joint prior payloads are restored
     from the **producing worktree's gitignored
     `fixed_case_studies/stocks/results/confirmation/` tree** (the T-021
     §11 run) and verified against `confirmation/cells.csv`
     (`units_sha256`) and `section11/index.csv` (prior sha256). Read one real
     prior payload and assert its schema (`label=prior_from_idata_mvn`,
     `joint.correlation` and `variables.*.correlation` present) before the
     first marginal fit.
   - if those files are missing, do **not** refit the joint arm: skip the
     paired table (or the covariance leg) and report `no_empirical_claim` for
     the missing question.
   - every marginal cell's
     `manifest.uncertainty.files.transferred_prior.label` is
     `parametric_mean_sd` with `joint_covariance_used=false`, verified by
     `common.verify_uncertainty_block`.
8. **MAP optimizer diagnostics** for all 48 cells and the 48 comparators
   (`manifest.fit_info.map_diagnostics`: termination status, objective,
   gradient norm). The arms start from different initvals (the joint arm's
   slope is a `Deterministic`), so a systematic arm difference in
   termination is a limitation; report it and cap the wording.
9. **One entry point.** The 48 fits must run as a
   `fixed_case_studies/run_pipeline.py` stage (preferred) or under a recorded,
   human-approved exception to the one-entry-point rule.
   `covariance_comparison/run.py` stays plan-only in P0-17.
10. **Frozen computation.** The P1-3 report must call
    `compare.per_origin_covariance` and `compare.classify`; no post-hoc
    threshold, sign rule or wording change is allowed (that would be a
    protocol amendment).

`compare.py` is the frozen implementation of the pairing/aggregation/
covariance/classification rules above; the P1-3 runner must call it rather
than re-implement the endpoint.

## 10. Dry-run planner

```
uv run python fixed_case_studies/covariance_comparison/run.py --plan --out <dir>
```

writes `plan.json` (48 cells, tags, origins, twins, seeds, source ids and
digests, endpoint, covariance rule and gate, classification table,
non-claims) and `plan_manifest.json` (schema, task, `DESIGN.md` sha256, code
head, base, frozen input digests, counts, "does not" list, expected output
counts). It performs no fit and no dataset/market-data read or fetch, touches
no network, and cannot select or score a configuration; it does read and hash
the committed frozen metadata (protocol origins, stocks config, confirmation
cells, section11 manifest/index, `uv.lock`). Only `--plan` exists; `--out` defaults to the
gitignored `fixed_case_studies/results/covariance_comparison/plan-0`.

## 11. Frozen inputs and the 24 reused source-cache digests

| input | sha256 |
|---|---|
| `fixed_case_studies/covariance_comparison/DESIGN.md` | see `DESIGN.sha256` |
| `fixed_case_studies/stocks/config.py` | `c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52` |
| `fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv` | `ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0` |
| `fixed_case_studies/section11/MANIFEST.json` | `c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc` |
| `fixed_case_studies/section11/index.csv` | `132ef476a855ca4cff511693b6a179fac73101f80b9d974e6f7f827d39398752` |

Source-cache sets (`.pkl` posterior, `.json` t-scale, `.fit_info.json`),
digests from the sealed `section11/MANIFEST.json`
`inputs.source_cache.files`:

| origin | stem | pkl sha256 | t-scale sha256 | fit_info sha256 | bytes |
|---|---|---|---|---|---|
| 2023-01-01 | `source__2023-01-01__nuts__seed120042` | `ed5d36b1d11b8c1aa10a45c480e81c6828962bd065e2ba5097e43f622cf701a3` | `854d421df565a94dfd68e9dd6f45758363ee7e0270e5b8a67719cdab9c1c17f1` | `3b420c0ab181e0a2fdd440c0b6d2c30568c866e2839f1f53c4709888f6dbf5e3` | 530559 |
| 2023-02-01 | `source__2023-02-01__nuts__seed120043` | `3effe747799b66deba30f807cf755243613d6aeaa32d043ea1bf330c02c44521` | `5e594776fa2fad6521a9561d5d747ce4e02411acb87de5a18b274a116351b98b` | `8ad59a400d78dbebdf0fb619fc774fae5c583ea7ab72029873c75fa05e07b1c8` | 530559 |
| 2023-03-01 | `source__2023-03-01__nuts__seed120044` | `b89e6d2d1797cae3a5732821a3e1e9d0a43fd2c760d13fb014c99dbe7c7a439b` | `6dce38af51f08c95695618966d4d5a8fcdf59b08ac9ca97638ac2622bb1e4e6b` | `531ba2b66eb57e258a71531e54845941e93aa483b26d70004d52adf7ea01c2dd` | 530558 |
| 2023-04-01 | `source__2023-04-01__nuts__seed120045` | `475db7b586c500c54f24b3f8d0cb444767e7b1ac6626871737586590f4342c46` | `f653d517cfabda71d618eacc9e58df9568ef2cf03b32d3da200a602b4d50f979` | `5786951b148671724cb831b303906751eb9081106ab1d0a14674a711310b449a` | 530559 |
| 2023-05-01 | `source__2023-05-01__nuts__seed120046` | `bcb5e9a0827dab8900ddee78f413640c4ff9268053a73d6bce5289e6f15aa067` | `eb46773a7a10f87f3f132daa7527890c2673280bcac8ce1b122bf75bdf6347d1` | `0867818585c1a0fe0f388ff49f4acdfcda6a7e88d237c9b969c4a9a3b104b0d5` | 530543 |
| 2023-06-01 | `source__2023-06-01__nuts__seed120047` | `c037e3fb22349f6919c2d415f87aae6641098f62be14b93136616637df2f7f96` | `08673edb936ee58aa35110a0888b930cd97cd3d7dd110cf4a050a4c26685041b` | `e37be1ab7d3324a1e49c63c28c3cd561be0aa119308ed15422c5b694d2131ac2` | 530575 |
| 2023-07-01 | `source__2023-07-01__nuts__seed120048` | `484396f03abbcaa93db19cb4732b11e13c24e76cd1fb44a4ebbec77cd2bc2e81` | `95cb19c0aacbbb795247bee842ed48a0a241d8cb78040ec12969595b37dbbb0a` | `d304ef6eafd67ce27d85cf4e87893a8f120458e037c2c9b29989968395f29e64` | 530543 |
| 2023-08-01 | `source__2023-08-01__nuts__seed120049` | `779211d6c85669de60e7ab4eaf257d988fd72f339fa5e19a51535b6eb9a2dedd` | `0edbe2e7929c20508f7b8333e0c8a5cc38658da47ba6050e343afdeee8e355c6` | `4a741ae4055d202be99a2c1b153040dd732cedf6a6df1bdb1eb68661e79170eb` | 530527 |
| 2023-09-01 | `source__2023-09-01__nuts__seed120050` | `82171ac2a79d61da7bdfbcbbab2d742bcfbd36ce3498dda75cc5ed672db80550` | `161c5ea55ca1ee29abf366a09f4e388a3775bdd8ab04927777c63a6ace13f2d7` | `7e0eccbb8b2623eece3886b6c7cfaf69d037d6d8329dfd5781a23b1d202e7580` | 530575 |
| 2023-10-01 | `source__2023-10-01__nuts__seed120051` | `37179e5bea00cbac8d9773d0ec421c3b0db3847c8f5593ef078fad1511a8e211` | `4ff6d8cdd144c79a89e8181a0f5fe73461701ca428e9759f5e412791cd1508e5` | `320f8fe2839f25309dee7c49d30f56a403673305c093d2fdc43ad38a56318994` | 530527 |
| 2023-11-01 | `source__2023-11-01__nuts__seed120052` | `3c39a8e6f8fbbdd61b2a2d8f29dd2b577bfc70f68eec3d5f36b788d05b4e1f08` | `ce7d871db3d9dbcf58ac6f286c283b019231a10b0b898879cee16af1d50a6117` | `2ebee5fe7903054595eca62265ead32a6531df5566e2b1c57d43bbfd99bd48a1` | 530542 |
| 2023-12-01 | `source__2023-12-01__nuts__seed120053` | `b5e933392840f0f6ff978d5554907cc71209d9bc4947a553d05586f497400572` | `9971c94f1f312d4dbca2172cb72c54fbae58dca8096563665b3bd621c3a324e8` | `11de9f8218937e81c40e6c6f164962bf815f67b897319b21712b3fdd0170aa2f` | 530559 |
| 2024-01-01 | `source__2024-01-01__nuts__seed132042` | `3d5a3e0ea3984657fca59332e3c496f07e091869287d5850f14833d5dbe8d86f` | `addb23eb2792a73ff6b2a1e4a23f3b35cc47d2caa7008c3ba995419355f23222` | `a66350020310a039f3cefb7afc950bbfd2eec3e519aafb1e3aaeacf0ed638d30` | 530527 |
| 2024-02-01 | `source__2024-02-01__nuts__seed132043` | `27ad82038e7a1ec6983d1ce84b383e7effe5ddaf6226078147bb80857717f183` | `f7c99c5a8a81c5dc39d115730ad14023f6a2db69e679f1671cf15af5ece95b25` | `6d1e6b301d898cd91618989fc3b982dd88b89a2690a5f799e9f434155ac3e42c` | 530558 |
| 2024-03-01 | `source__2024-03-01__nuts__seed132044` | `a79abfce705952ebf8e53adeb5a3aa5797538dfabcdc30b959e42c1e1e89f41c` | `a0742e6fc2adee8b8747978f1f3b942c5b727c91a6b74a861a3ad35879077271` | `197cfb81f5db6100c07fbd35f17d9c1ac276f5777d9cdbd5bb9c32a62e36e908` | 530559 |
| 2024-04-01 | `source__2024-04-01__nuts__seed132045` | `9401be4694f6600c905d7f9ecebb702746a38006f9665d6fb8793d1a98f4a390` | `4613277413351cafcf25de8b41df96a6fcbf8dbb8ec095ce094158b839822007` | `1f855ba6deb3adac3bc8bda198ffe31a424efb13e55f2d0ad551414c03003bef` | 530511 |
| 2024-05-01 | `source__2024-05-01__nuts__seed132046` | `86f18d7afa57e431408e200433612473769b3278618a94dde315945836c05d95` | `e20879df2639eac37792825a875456d96f0931b855c7b410437d91fef933c3ed` | `5d4d107919cfccd65bc0ab78fb2b96aa4aad3144b234eeb55e255a985bec4bd9` | 530543 |
| 2024-06-01 | `source__2024-06-01__nuts__seed132047` | `80e49cf014a1626aa1e78ee4b37be386a99371fdaee6cee6a7ca94af77f4dc0e` | `e7b99a3105c1fb2d18b7a185b2a587b3bf7f548e23d9ab1fc444956b56fead45` | `0ca13258921a033f3a32c5ebb4edbe849fff55cb703ea1375d237a5dec16f8de` | 530543 |
| 2024-07-01 | `source__2024-07-01__nuts__seed132048` | `e1dec1f1eb588bb40221574122436d827f3c2b60f1728f0d57ad965b3a5f395a` | `d4e0937c54e2697b97118301f2d4c1d131301fcd7829832c3251c08e9b1ea3e6` | `7f82ddc7d3943020465c83bd5bca60f2807a17c1a2be53d7122d1541fa5bd0de` | 530511 |
| 2024-08-01 | `source__2024-08-01__nuts__seed132049` | `76e9dfab6dedb464a543daf243ffcfa265849059b0549af27cb65c7d59550af8` | `bc7baf876f4d2aaabb397a99d3fb38ec4db2eead8f13ee24ee36df6cabf8b52f` | `185658ff77ce53edbb231ca1506e74d381e6d729b2d2b8a053bf7ec33e96c7df` | 530543 |
| 2024-09-01 | `source__2024-09-01__nuts__seed132050` | `29158e616f4c06c70cc0fca123dd873c7676300c2bf9986251f63dbee59a6584` | `b2d81030c8d5d32833ad95a37b00a306aaf6799b1b56dff7bc912a737b87aff4` | `764ab0ed307ebdfc73b9b648ea281bdbe06475820b71689b6b5d0f357a160c6a` | 530511 |
| 2024-10-01 | `source__2024-10-01__nuts__seed132051` | `cd99379f8358a37daad92d07f264ec5a011b99914f57358b2fffbe98bebd816f` | `bc6db7137c46d8aa6160bfd73a65d5efec1146b9ba020e244bd11dedac0fdcb8` | `5baaa3cc695e63745c19e03f197825cc3546cb0f2e427d195dadfaf2d02ca0ab` | 530511 |
| 2024-11-01 | `source__2024-11-01__nuts__seed132052` | `29121be796c97fb4d5090b73cf61953bc4e3f0c26fbb15497f94086fd9d36f24` | `f91dcd755f178bf8f1acc5e518964cc5f5822f8e2e3cd6fa349f058d6debd6ab` | `ac38bc578f994eb3b0e9bf2a4d3ea79897db19a00fec7c41872ad15c7b7532da` | 530543 |
| 2024-12-01 | `source__2024-12-01__nuts__seed132053` | `dfb9fa448dcaed59eb51e5f3c11c19201b7c18ff76e89bffda628418521bdbae` | `532593ebc169b70b7f421cd8cfc8544e43be21b2700464fe53204fd2901b71ea` | `af9f9b874b8956d117223cec2ce5b7307a8c5c470b03296273d21163360a7ad8` | 530511 |

## 12. Change control

The design is frozen when `DESIGN.sha256` is committed. Before the P1-3
fits, any change to this document (or to the twins, endpoint, bootstrap
settings, source-usability gate, the 75% usable rule, per-origin covariance
rule, the `main` cap or the classification rule) requires a recorded decision
and a new digest; after
a marginal fit has been inspected it is a protocol amendment and needs the
human gate. The planner refuses to run if
`DESIGN.md` does not match `DESIGN.sha256`, if the frozen registry sha256
changed, if the sealed §11 manifest does not record the 24 source-cache
digests (the planner records the sealed digests; it does not hash the
gitignored cache bytes), or if a marginal tag collides with the sealed §11
index.
