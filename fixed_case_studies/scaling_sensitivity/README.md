# Scaling-transform sensitivity — thin committed bundle (T-039 / PLAN P2-4)

- **Task:** T-039 (P2-4 broader sensitivities), base `a50a358ff25a886e2e7d96f4ec90de1365b620df`, branch `work/T-039-p24-scaling-sensitivity`.
- **Bundle MANIFEST.json sha256:** `e97cceb29991c1b8bdceaeaabd7360a91483b87cdb8bf39776c26eba94831512`
- **Fit-run commit:** `124ca993dc3292532794d26406e5183d5537c5a0` (bundle collect-time code head `124ca993dc3292532794d26406e5183d5537c5a0`).
- **Design:** `fixed_case_studies/scaling_sensitivity/DESIGN.md` sha256 `1c491d513b635f52eaed8d00b915b834dcb1a37cfd098609a46e7c9a0fbc100a` (sidecar `DESIGN.sha256`).
- **Transform:** one pre-registered alternative arm `moment_maxabs_aligned` (version 1) on the frozen 24-origin x 4-config confirmation panel (96 MAP target cells); frozen loader/configs/seeds/origins/horizon/window/min-obs/metric/exclusions and cached ^GSPC NUTS sources reused read-only; no source or confirmation-cell refit.
- **Comparator:** the 96 frozen confirmation `units_*.csv` read-only from the T-021 tree, cell-by-cell sha256 verified against `confirmation/cells.csv` (96/96).
- **Transform normalization:** training-only `u_i = M_S + D_S*(y_i - mu_i)/sigma_i`; `scaler=maxabs, scale_mode=complete`; target normalized `u_i/K` vs source `S/B_S`; per-origin prior-scale factor `B_S/K` range 0.669047-0.908810 (recorded, not corrected).

## Descriptive results (no inferential claim)

All numbers below are from this bundle's committed tables at the MANIFEST sha above.

| arm | scope | n_cells | n_units | n_excluded | n_failures | median | mean | Q1 | Q3 | prop_below_1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen_confirmation | pooled | 96 | 45684 | 0 | 0 | 1.860132 | 2.648053 | 1.236182 | 3.042457 | 0.136941 |
| frozen_confirmation | seasonal_reg_on | 24 | 11421 | 0 | 0 | 1.553483 | 2.080591 | 1.150734 | 2.221664 | 0.161632 |
| frozen_confirmation | no_transfer | 24 | 11421 | 0 | 0 | 2.872770 | 4.057318 | 1.978428 | 4.556664 | 0.040627 |
| frozen_confirmation | transfer_only | 24 | 11421 | 0 | 0 | 2.207114 | 2.778157 | 1.373763 | 3.520966 | 0.124858 |
| frozen_confirmation | target_only | 24 | 11421 | 0 | 0 | 1.334001 | 1.676144 | 1.032700 | 1.882412 | 0.220646 |
| moment_maxabs_aligned | pooled | 96 | 45684 | 0 | 0 | 2.231416 | 3.084992 | 1.425600 | 3.661984 | 0.105223 |
| moment_maxabs_aligned | seasonal_reg_on | 24 | 11421 | 0 | 0 | 1.847906 | 2.895487 | 1.284522 | 2.866519 | 0.121443 |
| moment_maxabs_aligned | no_transfer | 24 | 11421 | 0 | 0 | 3.279211 | 4.199959 | 2.232150 | 5.177465 | 0.030996 |
| moment_maxabs_aligned | transfer_only | 24 | 11421 | 0 | 0 | 2.197687 | 2.874209 | 1.366445 | 3.607290 | 0.109185 |
| moment_maxabs_aligned | target_only | 24 | 11421 | 0 | 0 | 1.833899 | 2.370313 | 1.195774 | 2.917683 | 0.159268 |

**Primary descriptive summary (`paired_summary.csv`, `scope=pooled`, `paired_summary.json`):**
- n_paired_units: 45684; excluded frozen/alternative: 0/0; unpaired frozen/alternative: 0/0; unexplained unpaired: 0.
- paired Relative MAE difference (alternative minus frozen; positive = alternative worse): median 0.213378, mean 0.436939, Q1-Q3 -0.020675 to 0.721159, prop(diff<0) 0.270686, sign_agreement True.
- paired-set naive arm medians: frozen 1.860132 vs alternative 2.231416; own-retained-set pooled medians: frozen 1.860132 vs alternative 2.231416.

**Per-config paired rows (`paired_summary.csv`; secondary, no row selection):**

| config | n_paired_units | median_paired_diff | prop_diff_lt_0 | sign_agreement |
|---|---:|---:|---:|---|
| seasonal_reg_on | 11421 | 0.183337 | 0.145084 | True |
| no_transfer | 11421 | 0.365500 | 0.200946 | True |
| transfer_only | 11421 | 0.000934 | 0.497767 | False |
| target_only | 11421 | 0.414329 | 0.238946 | True |

Per-origin paired medians are in `per_origin_summary.csv` (24 rows, secondary).

## P2-4 scope decisions (`scope_decisions.csv`)

- `scaling_transform`: **run** — this alternative-arm sensitivity.
- `returns_based_subset`: **deferred** — PLAN P2-4 says optional; PROTOCOL §2.3 (`:55-66`, quote `:56-57`) says switching fully to returns is a different study and is not required; no returns cell was run.
- `leave_one_stock_out_indices`: **infeasible** — PROTOCOL §2.4 (`:68-75`) requires reliable historical weights/constituents; repository has only frozen membership/availability and the approximate, not-point-in-time 12-stock `HIGH_WEIGHT_STOCKS` proxy (`stocks/config.py:41-45`, README §3.6); no weights or indices fabricated.

## Accounting (`accounting.csv`) and failures (`failures.csv`)

- Planned/observed alternative cells: 96/96; failures: 0 (header-only if zero); hidden failures: 0; frozen units verified: 96/96; availability missing tickers recorded: 37, never dropped.
- Source cache: 72 files / 24 triples, byte-identical pre/post, fit_info matched confirmation/MANIFEST 24/24; no new source file.

## Limits and non-claims

- No confirmation, new confirmation result, or re-scoring of frozen confirmation cells.
- No accuracy improvement/degradation, best-configuration selection, ranking or re-scoring claim.
- No significance test, confidence interval, bootstrap, p-value, multiplicity, standard error or causal claim; dependent repeated series/overlapping origins, descriptive only.
- No calibration, coverage, interval validity, CRPS, PIT, sharpness, covariance/joint-transfer, seed-distribution/uncertainty, section-11 posterior-predictive, seasonal-potential, negative-transfer, negative-control, parametric-sensitivity or returns-subset claim.
- No leave-one-stock-out index result; no fabricated weights/indices; high-weight list is an approximate non-point-in-time proxy.
- No paper/** or CLAIMS.json edit; P2-3/B-05/B-06 remain incomplete until PAPER.

- Post-hoc descriptive sensitivity after frozen confirmation outcomes were observed; the frozen confirmation panel is read-only and unchanged.
- 96 cells and ~45,684 units are dependent: repeated target series, 24 overlapping 365-day origins, four configs sharing one cached ^GSPC NUTS source per origin; no inferential claim.
- Target normalized space u/K vs source S/B_S carries a per-origin prior-scale factor B_S/K (recorded, not corrected); estimand is the full alternative scaling pipeline, not a pure prior-free transform effect.
- 24 cached ^GSPC NUTS sources are under-mixed per confirmation/MANIFEST.json source_fits and are reused identically in both arms; no source-posterior/transfer-strength/covariance claim.
- Inherited S&P mechanical overlap/survivorship; 37 missing tickers recorded as availability outcomes, never dropped; B-07 cause unresolved.
- Thin bundle only: raw units/forecasts/manifests/source pickles stay in gitignored machine-local trees; clean-clone check verifies committed inputs/tables/fixed point but cannot re-hash machine-local payloads; coordinated rewrite fixed-point ceiling.

P2-3/B-05/B-06 remain incomplete until PAPER; P2-4 closure is reported only as these pre-registered scope decisions. No paper/** or CLAIMS.json edit.

## Commands and fixed point

- Preflight: `uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py --preflight`
- Plan: `uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py --plan`
- Run/resume: see `MANIFEST.json` `commands.run` / `commands.run_argv`.
- Collect: `uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py --collect`
- Check: `uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py --check`

Fixed point: `MANIFEST.json` and `SHA256SUMS` are the only self-excluded files; `--check` verifies DESIGN sha, committed/machine-local inputs when present, accounting/counts, deterministic byte-identical table recomputation from the machine-local results tree when present, README regeneration and the SHA256SUMS/MANIFEST fixed point; exits non-zero naming the row/cell on tamper/mismatch. Thin bundle only: raw units/forecasts/manifests/source pickles stay in the gitignored machine-local results tree; a clean clone without those trees verifies committed inputs/tables/fixed point but cannot re-hash machine-local payloads.
