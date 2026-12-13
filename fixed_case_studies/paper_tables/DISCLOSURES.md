# Disclosures for the main manuscript (B-05 WORK half)

Task **T-026**. These are the six disclosures the B-05 brief requires, written
for the PAPER session to carry into `paper/main/paper.tex`. Every number below
is quoted from a committed artifact named in the same bullet; the bundle
manifest shas are the ones recomputed by
`fixed_case_studies/paper_tables/build.py`. No new measurement was made.

Shorthand: **CONF** = `fixed_case_studies/confirmation/MANIFEST.json` sha256
`8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5`;
**MECH** = `fixed_case_studies/mechanism/summary/MANIFEST.json` sha256
`28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77`;
**MULTI** = `fixed_case_studies/map_multistart/MANIFEST.json` sha256
`64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3`;
**PRIOR** = `fixed_case_studies/prior_selection/MANIFEST.json` sha256
`45c5beea494bd42f7454b9404997c1062fdfa7c6a3be8d0213bfdabe8c9d4a58`;
**S11** = `fixed_case_studies/section11/MANIFEST.json` sha256
`c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc`.

## (i) S&P 500 overlap and the missing high-weight negative control

The context series is `^GSPC` (`fixed_case_studies/common.py:52-53`, unioned
into the target-exclusion set at `:398-403` and `:480-484`; asserted by
`tests/test_fixed_case_studies.py::TestContextExclusion::test_context_series_not_scored`).
Every stock target is a member of the S&P 500 universe, so the context overlaps
the target panel. The S&P-overlap **negative control is not implemented**: the
`transfer_gold` / `transfer_gold_smp` configurations set `high_weight_subset`
(`fixed_case_studies/stocks/config.py:74`, `:216-245`), but `high_weight_subset`
is never read by any runner, and `TARGETED = ["combined", "transfer_gold",
"transfer_gold_smp"]` (`fixed_case_studies/stocks/config.py:272`) selects
nothing because no script reads `TARGETED` (`fixed_case_studies/READINESS_AUDIT.md`,
Lane B P1-9; Lane D confirmation "What it cannot support"). No sensitivity
result exists, and no number here may be presented as if it did.

**Must be said:** the transfer prior is derived from a context series that
overlaps the scored universe; the pre-registered high-weight-subset negative
control was not run, so the reported transfer effect cannot be separated from
S&P-overlap information by this study. `CONF`.

## (ii) Survivorship, delisting and the missing tickers

The frozen panel scores 11 421 units per configuration on **24** 2023–2024
confirmation origins; `CONF` records per-origin availability of 471–479 of
503 requested members (504 at one origin) and **0** unavailable origins. The
availability census records **37 distinct tickers** with no cached history
(`CONF:availability.missing_tickers.distinct`, verified at build time), of
which **22** are missing at all 24 origins (`CONF:availability.missing_tickers.always_missing`).
`fixed_case_studies/confirmation/RESULTS.md:128-152` records the same census and
states that 28 of the 37 are members of the 2024-12-01 universe. The
per-origin accounting is committed at
`fixed_case_studies/stocks/provenance/availability_48.csv` (tracked, not
gitignored; its bundle is `fixed_case_studies/stocks/provenance/MANIFEST.json`).

The pattern is **not** evidence of a pure delisting effect:
`RESULTS.md:128-152` records that the fetch transcripts show yfinance
rate-limit errors and that `fixed_case_studies/stocks/01_fetch_data.py:204`
treats a first observed failure as permanently unavailable for later origins.
Whether the 37 symbols are genuinely absent or the fetch was defectively
incomplete is unresolved and routed to B-07; the scored panel is the frozen
one and no cell was re-run.

**Must be said:** the scored universe is the frozen available one; 37 tickers
are absent, 22 at every origin, and the absence is not established to be a
provider or delisting effect. No survivor-only or full-universe claim may be
made. `CONF`; `availability_48.csv`.

## (iii) MAP optimizer, single start, and the 27 delivered-but-not-converged cells

The stocks confirmation target fits are **single-start MAP** by default:
`fit(..., method="mapx")` runs one start unless `map_starts > 1`
(`src/vangja/time_series.py:690-708`). The confirmation cells are one MAP fit
per cell (`CONF:seed_rule.design`: "frozen single-seed design (one MAP target
fit per cell)"). The T-024 multi-start diagnostic re-fitted all 96 cells with
five starts and selected the delivered point by the lowest finite final
objective **independent of status**; the committed
`fixed_case_studies/map_multistart/README.md:76-83` states that the delivered
start terminates with `status != 0` in **27/96** cells (all 24 `no_transfer`
cells and 3 `seasonal_reg_on` cells, recomputed from
`fixed_case_studies/map_multistart/start_diagnostics.csv` at build time and
shown in `paper_tables/generated/main/table_map_multistart.tex`). The five
starts are one effective initial point plus iid `Normal(0, 0.1)` in the
transformed space, so the counts are a local-ruggedness probe and a lower
bound, not a global multi-start count. There is **no KKT or optimality
certificate**.

**Must be said:** the reported forecasts are single-start MAP points; in the
multi-start diagnostic the delivered point is not optimizer-converged in 27 of
96 cells, so the point estimate is not certified as a local optimum. The
diagnostic makes no accuracy or selection claim. `MULTI`;
`map_multistart/README.md:76-83`.

## (iv) Calibration: no posterior-predictive draws, MAP intervals are a heuristic

No posterior-predictive draw set exists for any of the six PROTOCOL §11
categories. The section-11 bundle labels **every** target predictive draw
`map_residual_heuristic` (96 of 96 sets) and states that "none is a posterior
predictive" and that the draws are "not usable for interval scores
(CRPS, PIT, coverage, sharpness)"
(`fixed_case_studies/section11/MANIFEST.json:271-282`; the same 96 labels are
in `fixed_case_studies/section11/index.csv`, validated at build time).
`fixed_case_studies/README.md:370-375` records that
`fixed_case_studies/stocks/07_calibration.py` remains unimplemented and that
coverage, CRPS, PIT and posterior-predictive draws are absent (P1-4); see also
`fixed_case_studies/READINESS_AUDIT.md` Lane C1 `uncertainty` (open).

**Must be said:** the manuscript's intervals, if any are shown, are the
residual-calibrated MAP heuristic, not posterior predictive intervals; no
coverage, CRPS, PIT or sharpness number exists and none may be claimed. `S11`;
`S11:labels`, `S11:non_claims`.

## (v) Negative transfer: both pairs, and why pair 1 is not an identified interaction

On the frozen confirmation panel (`CONF`), the pre-registered pairs
(`fixed_case_studies/stocks/config.py:254-257`) are:

- pair 0, `seasonal_reg_on` − `no_transfer`: median paired difference
  **−1.196**, descriptive interval **[−1.270, −1.124]**, negative-transfer rate
  **0.0896** (`fixed_case_studies/confirmation/paired_confirmation.json`,
  fields `median_paired_diff`, `ci_2p5`, `ci_97p5`, `negative_transfer_rate`);
- pair 1, `transfer_only` − `target_only`: median paired difference **+0.717**,
  descriptive interval **[0.530, 0.918]**, negative-transfer rate **0.7940**
  (`fixed_case_studies/confirmation/paired_confirmation__transfer_only__target_only.json`,
  same fields).

The intervals are descriptive, not nominal 95 % CIs: the frozen two-way block
bootstrap resamples units/blocks and then *subsets* with `isin`, so duplicate
draws collapse (an ≈63 % unique subsample), and only four half-year blocks exist
whose 365-day horizons overlap
(`fixed_case_studies/confirmation/RESULTS.md:65-72`; `fixed_case_studies/common.py:597-629`).
The 11 421 paired units are dependent.

The negative confirmation headline is `seasonal_reg_on` **1.553**,
`target_only` **1.334**, best classical baseline `arima_111` **0.9994**
(`fixed_case_studies/confirmation/aggregate_by_config.csv`, `stage=confirmation`;
`RESULTS.md:16-58`). The selected configuration loses to both `target_only` and
`arima_111`.

**Pair 1 is NOT an identified transfer × pooling interaction.** Pair 0 confounds
pooling with the seasonal amplitude cap: `seasonal_reg_on` sets
`fs_loss_factor=1.0` (`fixed_case_studies/stocks/config.py:187-195`) while
`transfer_only` sets `fs_loss_factor=0.0` (`:99-107`), and the two pairs differ
in pooling as well. `RESULTS.md:90-98` says so explicitly, including that
`stocks/config.py`'s description of `transfer_only` as the "pure effect of the
informed prior" (line 103) is not literally true and is frozen, unedited.

**Must be said:** transfer beats hierarchical-only pooling on this horizon
(pair 0) while the transfer arm loses to the no-transfer, no-pooling arm
(pair 1); the two arms are not the same treatment, so pair 0 vs pair 1 is not
an identified interaction between transfer and pooling. The descriptive
intervals carry no nominal coverage. `CONF`.

## (vi) AI use and reproducibility

The loop's code, tests, bundles and this package are **AI-agent-authored** under
human merge gates: the phd_candidate implements on a work branch, an
independent supervisor reviews the PR, and only the conductor merges; the author
never reviews or merges its own diff (`.pi/state/CONTEXT.md`; the loop's
`AGENTS.md` working rules). The manuscript is **local-only**: `paper/` is
gitignored (`.gitignore:184-187`) so no paper file is committed from WORK, and
this task wrote none. Per-unit payloads are **gitignored**
(`.gitignore:179-182`): the committed bundles carry aggregates, manifests and
hashes, while raw forecasts, units and per-cell manifests stay machine-local,
so a clone can verify the committed tables and hashes but cannot re-hash the
payload bytes.

Every table decimal in `paper_tables/generated/main/` is backed by a claim whose
`manifest_sha` is a recomputed bundle-manifest sha256 (`CONF`, `MECH`, `MULTI`,
`PRIOR`, `S11`); `uv run python fixed_case_studies/paper_tables/build.py
--check` re-derives all of them and exits non-zero naming the row on any
mismatch. PROGRESS.md is bound to `CONF` by `CONF:progress_md.sha256`
`fec5cdca8f2f600e4164d5bc338701575aa6d129cd97ae138e0f1fe729e29f3b`.

Three of the 147 table decimals — the prior-selection note's 1.2, 1.5 and 1.19 —
are **transcription-verified, not recomputed**: their only committed source is
the `REPORT.md` sentence. The prior bundle has no per-file hash table (its
`artifacts` list names the 32 gitignored source tables), so the prose file's own
sha256 is recorded in this package's `MANIFEST.inputs` instead, and `--check`
requires the exact committed sentence (and the pinned bytes) before printing the
three values.

**Must be said:** the study artifacts were produced by AI-agent-authored code
under human-gated merges; the manuscript claims are reproducible from the
committed bundles and hashes, not from the gitignored per-unit payloads. No fit,
experiment, network, GPU or HPC job ran for T-026.
