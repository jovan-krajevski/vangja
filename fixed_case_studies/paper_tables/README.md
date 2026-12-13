# `fixed_case_studies/paper_tables` — main-manuscript tables from committed artifacts

Task **T-026** (origin `PLAN:B-05`), the WORK half of B-05.

**B-05 is not complete.** `paper/**` is guard-denied outside the PAPER state
(`.pi/extensions/guards/protected.ts:69-78`) and `paper_build` refuses outside
PAPER (`.pi/extensions/paper/index.ts:53-60`), so this package stops at the
point PAPER takes over: it emits the seven `paper/main` tables, the
`vangja-claims/1` draft, the seven prose numbers and the six disclosure texts.
It does **not** edit `paper/**`, run `paper_build`, or claim that the manuscript
is finished.

The defect this replaces: `paper/generate_tables.py:25-38` reads only the
gitignored per-unit trees (`fixed_case_studies/{stocks,smart_home}/results/**/units_*.csv`,
`fixed_case_studies/prior_selection/results_prior_selection/loo_*.csv`), which
are absent at HEAD (`.gitignore:179-182`), so all nine `paper/main/generated/*.tex`
files were "pending" placeholders. This builder reads only tracked,
non-gitignored bundle files through the explicit `INPUTS` registry in `build.py`.

## Commands

```bash
uv run python fixed_case_studies/paper_tables/build.py                 # write generated/
uv run python fixed_case_studies/paper_tables/build.py --check         # re-derive every value
uv run python fixed_case_studies/paper_tables/build.py --json          # inputs + counts
uv run python fixed_case_studies/paper_tables/build.py --freeze-manifest
uv run pytest tests/test_paper_tables.py -q
```

`--check` re-reads every artifact, recomputes every printed decimal from the
full-precision source, verifies each bundle `MANIFEST.json` sha256 against the
pinned value, and exits non-zero naming the claim row when anything differs.
The outputs regenerate byte-for-byte: no wall-clock, hostname or host path
enters any generated file, and two builds into separate directories are
byte-identical.

## Table -> input -> bundle manifest -> ceiling -> PAPER handoff

The manifest shas below are recomputed at run time, not copied. `Lane D` below
means `fixed_case_studies/READINESS_AUDIT.md` §"Lane D — paper-evidence source
map", whose "What it cannot support" column is the ceiling carried here.

| # | generated table | input artifact(s) | bundle `MANIFEST.json` sha256 | what the table cannot support (Lane D) |
|---|---|---|---|---|
| a | `main/table_stocks_confirmation.tex` | `confirmation/aggregate_by_config.csv` (values), `summary_by_config.csv`, `cells.csv`, `failures_by_cell.csv` (cross-checks) | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` | covariance preservation; seed stability (one seed per cell); clone re-fit of per-unit payloads; posterior-predictive calibration/CRPS/PIT/coverage; nominal-coverage intervals; like-for-like development vs confirmation; generalisation beyond the 2023–2024 panel; that the 37 missing tickers are genuinely unavailable; any use of the mean column; any claim that the selected model wins |
| b | `main/table_stocks_development.tex` | `PROGRESS.md` (row set, 3 dp), `confirmation/aggregate_by_config.csv` stage=development (full precision, cross-check) | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` | a re-score or a second look at development; any seed or IQR information; pooling development with confirmation; independent regeneration in a clone (the dashboard generator globs gitignored units) |
| c | `main/table_smart_home_development.tex` | `PROGRESS.md` (the only committed smart-home aggregate) | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` (`progress_md` binding) | precision beyond the printed 3 dp (no full-precision smart-home aggregate is committed); any generalisation (retrospective 2016, 12 units); seed variability (the report mean-collapses seeds); independent regeneration |
| d | `main/table_paired_confirmation.tex` | `confirmation/paired_confirmation.json`, `paired_confirmation__transfer_only__target_only.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` | nominal-coverage intervals (the frozen bootstrap collapses duplicate draws and has four overlapping half-year blocks); independence of the 11 421 paired units; an identified transfer × pooling interaction (the seasonal cap confounds pair 0 vs pair 1); seed stability |
| e | `main/table_map_multistart.tex` | `map_multistart/summary_by_config.csv`, `distinct_solutions.csv`, `start_diagnostics.csv`, `forecast_variability.csv` | `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3` | certified optima (no KKT check); a global multi-start count (five points within 0.1 of one initialisation); accuracy, ranking or selection; covariance or calibration; seed stability; the `no_transfer` distinct rate (not estimable, not zero); forecast variability as an accuracy benefit (optimistically biased) |
| f | `main/table_mechanism.tex` | `mechanism/summary/aggregate.csv` (scope=primary), `negative_transfer.csv`, `REPORT.md` (H1–H4 headline verdicts) | `28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77` | any real-data effect size or external validity; covariance preservation (ADVI mean-field); magnitudes as typical transfer; seasonal-cap behaviour (inactive there); source-posterior adequacy; target-fit convergence (single-start MAP); nominal-coverage intervals (five draws); byte-regeneration of REPORT without the gitignored run manifest |
| g | `main/table_prior_selection.tex` | `prior_selection/RECOMMENDATION.json`, `REPORT.md` | `45c5beea494bd42f7454b9404997c1062fdfa7c6a3be8d0213bfdabe8c9d4a58` | re-derivation of any z/dse/coverage value in a clone (all 32 source tables are gitignored; the note's 1.2–1.5 dse band and the 1.19 dse replicated-anchor reading — which runs in the direction that favours the superseded value — are **transcription-verified** against the committed `REPORT.md` sentence, not recomputed); convergence direction; independence of the pooled dse; that PSIS-LOO is PSIS-LOO; calibration; robustness of `stocks:intercept_sd=2.5`; any forecast-accuracy claim; reproduction at HEAD (the bundle reproduces at run commit `8fe0a6d`) |

`paper/main/legacy_tables/` is never read.

## Input registry

Every row is checked at run time: `git ls-files --error-unmatch <path>` must
succeed, `git check-ignore -v <path>` must print nothing and exit 1, the bundle
manifest's sha256 must equal the pin, and (where the bundle records one) the
file's sha256 must match the sha recorded inside the manifest. In a
`git archive` extract there is no `.git`; the tracked/ignored assertions record
`null` and are skipped, while every sha assertion still runs. The per-path
`git ls-files` / `git check-ignore` transcript and shas are in `MANIFEST.json`
under `inputs`.

| input path | sealed by |
|---|---|
| `fixed_case_studies/confirmation/MANIFEST.json` | itself |
| `fixed_case_studies/confirmation/aggregate_by_config.csv` | `confirmation/MANIFEST.json` |
| `fixed_case_studies/confirmation/summary_by_config.csv` | `confirmation/MANIFEST.json` |
| `fixed_case_studies/confirmation/cells.csv` | `confirmation/MANIFEST.json` |
| `fixed_case_studies/confirmation/failures_by_cell.csv` | `confirmation/MANIFEST.json` |
| `fixed_case_studies/confirmation/paired_confirmation.json` | `confirmation/MANIFEST.json` |
| `fixed_case_studies/confirmation/paired_confirmation__transfer_only__target_only.json` | `confirmation/MANIFEST.json` |
| `fixed_case_studies/confirmation/RESULTS.md` | `confirmation/MANIFEST.json` |
| `PROGRESS.md` | `confirmation/MANIFEST.json` (`progress_md.sha256`) |
| `fixed_case_studies/mechanism/summary/MANIFEST.json` | itself |
| `fixed_case_studies/mechanism/summary/aggregate.csv` | `mechanism/summary/MANIFEST.json` |
| `fixed_case_studies/mechanism/summary/negative_transfer.csv` | `mechanism/summary/MANIFEST.json` |
| `fixed_case_studies/mechanism/summary/REPORT.md` | `mechanism/summary/MANIFEST.json` |
| `fixed_case_studies/map_multistart/MANIFEST.json` | itself |
| `fixed_case_studies/map_multistart/summary_by_config.csv` | `map_multistart/MANIFEST.json` |
| `fixed_case_studies/map_multistart/distinct_solutions.csv` | `map_multistart/MANIFEST.json` |
| `fixed_case_studies/map_multistart/forecast_variability.csv` | `map_multistart/MANIFEST.json` |
| `fixed_case_studies/map_multistart/start_diagnostics.csv` | `map_multistart/MANIFEST.json` |
| `fixed_case_studies/prior_selection/MANIFEST.json` | itself |
| `fixed_case_studies/prior_selection/RECOMMENDATION.json` | `prior_selection/MANIFEST.json` (self-recorded `manifest_sha256`) |
| `fixed_case_studies/prior_selection/REPORT.md` | `prior_selection/MANIFEST.json` (bundle identity; that manifest has no per-file hash table, so this package's `MANIFEST.inputs` records the prose file's own sha256) |
| `fixed_case_studies/section11/MANIFEST.json` | itself |
| `fixed_case_studies/section11/index.csv` | `section11/MANIFEST.json` |

Bundle manifest shas (recomputed):

| bundle | sha256 |
|---|---|
| `confirmation` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` |
| `mechanism/summary` | `28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77` |
| `map_multistart` | `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3` |
| `prior_selection` | `45c5beea494bd42f7454b9404997c1062fdfa7c6a3be8d0213bfdabe8c9d4a58` |
| `section11` | `c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc` |

`section11/index.csv` is read only to validate the calibration disclosure: the
96 `predictive_draws` rows carry the label `map_residual_heuristic`, never
`posterior_predictive` (`section11/MANIFEST.json:labels`).

## Claims draft

`generated/claims_draft.json` is `vangja-claims/1` with exactly the fields
`{id, paper, value, text, artifact, manifest_sha, config, seed}` per entry.

- One entry per **printed decimal cell** (147 at this head), plus one entry per
  row of `prose_numbers.csv` (7). `value` is the exact printed token, including
  a leading `-` or `+`; the table typesets the minus as `$-$` but the claim
  keeps the sign. Of the 147, three (`main/table_prior_selection.tex:
  stocks:intercept_sd:{margin_low,margin_high,anchor_z}` = 1.2, 1.5, 1.19) are
  **transcription-verified**: the only committed source is the `REPORT.md`
  sentence, so the builder parses it with a fixed pattern and `--check`
  verifies the exact committed text rather than recomputing a number. The 1.19
  dse replicated-anchor reading runs in the direction that **favours the
  superseded value**, so the note does not present it as part of the 2.5 margin;
  the claim text and README row (g) say so.
- `seed` is `null` when the source is an aggregate with a documented seed rule;
  the rule is cited in the claim text (`confirmation/MANIFEST.json:seed_rule`
  for the stocks tables, `map_multistart/MANIFEST.json:seed_policy` for the
  distinct counts). The prior-selection rows carry the bundle seed (`42`).
- The multiset of decimal tokens across the seven `.tex` files equals the
  multiset of table-claim values (`tests/test_paper_tables.py`).
- `prose_numbers.csv` covers the seven Lane D prose numbers: `seasonal_reg_on`
  1.553, `target_only` 1.334, `arima_111` 0.9994, paired differences −1.196 and
  +0.717, negative-transfer rates 0.0896 and 0.7940. Pair 0/1 use the
  `median_paired_diff` field (not `median_diff`), which is the field that
  rounds to the printed `RESULTS.md` values.
- `unbacked.csv` is empty: all seven re-derive at the printed precision.
- `prose_numbers.csv:full_precision` is the artifact's own committed decimal
  text for a CSV cell (read with `csv`, not through pandas' float parser) and
  the shortest round-trip `repr` for a JSON field. This matters for `C-P03`:
  the committed cell text is `0.9994390788890457` while
  `repr(float(...))` is one ULP lower (`0.9994390788890456`); the printed
  `0.9994` and `--check` are unaffected either way.

### PAPER merge caveat: signed decimals

`paper/claims_check.py` scans with `DECIMAL = r"(?<![A-Za-z0-9_.])(\d+\.\d+)"`,
which does not capture a sign, and the table spellings use `$-$1.196`. A
literal merge of this draft therefore reds the check on **five** table decimals
(`1.196`, `1.270`, `1.124`, `0.4684`, `0.7888`) and on the prose `-1.196` if
the manuscript prints it; the prose `+0.717` is fine because the claim map is
keyed by float. Verified against the real `paper/claims_check.py` on a scratch
copy:

- normalising `$-$` to `-` in `strip_tex` alone does **not** fix it (the token
  is still captured as `1.196` with a `-` in the lookbehind);
- an optional-sign regex alone does **not** fix it either, because the code
  uses `match.group(1)` and the sign must be *inside* the captured group;
- the fix is both changes together: add
  `text = text.replace("$-$", "-")` to `strip_tex` **and** change `DECIMAL` to
  `r"(?<![A-Za-z0-9_.])(-?\d+\.\d+)(?![\d.])"`. That combination is green on
  all 147 table decimals with the 154 merged claims.
Do **not** add the five values to `CLAIMS.json:ignore`; the manuscript's
headline includes the negative-transfer contrast, and the `ignore` list already
contains unrelated rounding constants. This package cannot edit `paper/**`.

## Gaps and deviations (recorded, not silently resolved)

- **`no_transfer` distinct counts** — `map_multistart/summary_by_config.csv`
  leaves `median_n_distinct` and `max_n_distinct` blank because only 1 of 120
  starts converged. The table prints a visible `not derivable: summary_by_config.csv
  (blank)` cell and `gaps.csv` records both rows with the reason. The rate is
  not estimable; it is not zero.
- **Eleven baselines, not nine.** `confirmation/aggregate_by_config.csv` has 4
  pre-registered configurations + 11 classical baselines on the confirmation
  stage (15 rows), and `confirmation/RESULTS.md:52-56` also says "eleven
  classical baselines". T-026's brief says "4 configs + 9 classical baselines"
  and `READINESS_AUDIT.md:66` (P0-12) and `:121` (`baselines_identical`) each
  say "nine baselines"; those counts are stale.
  Dropping rows would violate the no-silent-drop rule, so all 15 are emitted
  and labelled.
- **Smart-home precision.** `PROGRESS.md` is the only committed smart-home
  aggregate and is printed at 3 dp; the table claims exactly that precision and
  the claim text says so. The `share < 1` column for smart home is therefore an
  integer percentage, not a decimal token.
- **Pooled-units aggregate.** Every median is taken over target x origin units
  pooled across origins, not as a median of per-origin medians. The table notes
  say "median over units"; do not recompute the other functional.
- **3 dp cannot support a tie.** `arima_111` 0.9994, `arima_best` 0.9996 and
  `persistence` 1.000 print as 0.999/1.000/1.000 in the confirmation table; the
  table does not support a "ties persistence" reading, only the full-precision
  claims behind it.
- **Two share columns, not one.** `share < 1` is 4 dp in tables (a)/(b) because
  the committed aggregate carries full precision, and an integer percent in (c)
  because only the percent is committed. Do not merge or compare those columns
  across the two tables.
- **Mechanism H3.** The table carries the headline verdict (`supported`) and a
  second note that the both-histories sensitivity is `inconclusive`, because
  `mechanism/summary/REPORT.md` discloses the disagreement and the sensitivity
  cannot change the headline. The verdict strings are parsed from `REPORT.md`
  at build time; the eight regime rows come from `aggregate.csv` and are
  cross-checked against `negative_transfer.csv`.
- **Pair-1 confounding.** Pair 0/vs pair 1 is not an identified transfer ×
  pooling interaction: `seasonal_reg_on` enables the seasonal amplitude cap
  (`stocks/config.py:195`, `fs_loss_factor=1.0`) while `transfer_only` does not
  (`stocks/config.py:107`, `fs_loss_factor=0.0`). The caption/caveat for the
  paired table must say so (see `DISCLOSURES.md` (v)).
- **Reaudit citation reseal (scope deviation, forced by an existing test).**
  `tests/test_reaudit_findings.py::test_i011_citations_cover_the_negative_search_space`
  requires the WS-I-011 citation set to equal the complete `*.py` search space
  under `fixed_case_studies/` and `case_studies/`, so the two new
  `paper_tables/*.py` files red it by design. The minimal reseal adds those two
  paths to `fixed_case_studies/reaudit/CITATIONS.json` and to the WS-I-011
  tuple in `run_audit.py`, then runs `run_audit.py --manifest-only`. The
  `audited_sha` stays `fd66d72` (no audit command was re-run), the other 61
  cited hashes were recomputed and are unchanged, no evidence output or finding
  status changed, and `run_audit.py --check`'s WS-I-011 replay is unchanged.
  The `branch` and `generated_at` fields in the resealed reaudit `MANIFEST.json`
  (and the `branch` in its lowercase `manifest.json`) name the **resealing**
  commit, not the T-010 run; the audit's `audited_sha` remains `fd66d72`, which
  is the field that identifies the run. The reseal note is now recorded
  **inside the bundle**, in the reaudit `MANIFEST.json` `notes`
  ("Reseal provenance: …"), not only here.
  This is the only reason the diff is not "new files under `paper_tables/` and
  `tests/test_paper_tables.py`" alone; it needs an explicit signed deviation
  from the supervisor/conductor (`decision_record` or `waiver_record`), which
  the author of this package cannot record.

## PAPER handoff (exact; not performed here)

1. In PAPER, make `paper/generate_tables.py` a thin wrapper that calls
   `fixed_case_studies.paper_tables.build.build(paper/main/generated)` (or
   `--out-dir paper/main/generated`), replacing the gitignored-`results/` globs.
   The seven table names are `table_stocks_confirmation`, `table_stocks_development`,
   `table_smart_home_development`, `table_paired_confirmation`,
   `table_map_multistart`, `table_mechanism`, `table_prior_selection`.
   `paper/main/legacy_tables/` stays unread.
2. Merge `generated/claims_draft.json` into `paper/CLAIMS.json` before
   `paper_build`. The claim schema matches the existing scaffold; the five
   negative table decimals need the two-part `strip_tex` + `DECIMAL` fix above
   (one part alone is verified not to work).
3. `paper/` is tracked nowhere (`.gitignore:184-187`); this package writes only
   under `fixed_case_studies/paper_tables/generated/`. No `paper/**` file is
   created or modified here (proved by `tests/test_paper_tables.py`).

## Provenance of this package

`MANIFEST.json` + `SHA256SUMS` record every input path and sha256, every bundle
manifest sha, every output sha256, the claim/table counts, the validation
summary and the code head. `code_head` and `code_head_sha` are the same 40-hex
commit id: the commit whose tree contains `build.py`, `README.md` and
`generated/`; the commit that adds `MANIFEST.json`/`SHA256SUMS` is its child and
changes no generated byte (`code_head_semantics`). `code_head_sha` exists
because the pre-merge provenance gate reads only `commit_sha`/`code_head_sha`
(`.pi/extensions/orchestrator/gates.ts` `inspectManifest`), and `seeds` exists
because the same gate requires it; `seeds` records the frozen seed rule of each
source bundle and states that this package runs zero fits. The manifest also
pins `code.build.py` and `code.__init__.py` by sha256. `--check` is the
idempotent regeneration command. No fit, experiment, network, GPU or HPC job
was run by T-026.

## Pre-merge integrity disclosure

The pre-merge integrity scan (`checkIntegrity` -> `scan_gaming.py --diff base`)
reports two pre-existing static findings on files this PR does not touch
(`fixed_case_studies/stocks/08_map_multistart.py:2210` S0
metric-reassignment; `fixed_case_studies/map_multistart/MULTISTART.sha256:1` S1
hashed-file-mismatch) and one new lexical finding in this package:
`build.py`'s CLI `except BuildError` handler (a reporting path that prints
`ERROR: <message>` and returns non-zero; no result is recorded or dropped).
Two earlier lexical findings were removed by refactor rather than waived:
`is_git_worktree` uses `os.path.realpath` (no handler at all) and
`validate_inputs` parses a bundle manifest only when its sha256 equals the pin
(a tampered manifest is already reported, so no decode handler is needed).
The two pre-existing findings and the reporting handler need a PR-scoped
`pre-merge:integrity` waiver; W-042/W-043/W-045 are not scoped to this PR.
