# Gate request — `confirmation` (pending, not approved, not run)

**Requested by:** `T-011` (backlog `B-04a`), phd_candidate.
**Requested from:** the supervisor — record a **pending** human `confirmation`
gate with the decision table below.

This document does **not** approve the gate and does **not** run the
confirmation stage. Nothing in this task executed a model fit, fetched data,
touched a frozen file, or read a confirmation result. The confirmation run is
`B-04` phase 2 and becomes a separate work unit only after a human approves
this gate.

State of the readiness evidence: **22 pass, 5 decision_required, 0 fail**
(`READINESS.json`). All five decision rows are about *what* the confirmation
would compute or what it needs on disk, not about whether the code is ready:
the guards, the frozen origins, the plan and the development evidence all
verify at this PR's head. The base is
`f6371bcf3476b1fc0ff3f4a19eb2d7df5ba6f458`; the plan probes need this PR's
`--out-root` fallback in `run_pipeline.py`, so they cannot run at the base.

**Scope:** this gate is the **stocks** confirmation only. The smart-home study
has **no confirmation stage** and every number it produces is **retrospective**:
`fixed_case_studies/smart_home/config.py:6-7` says "no independent confirmation
data" / "every number it produces is labelled **retrospective development**",
`fixed_case_studies/README.md` §5.2 says "All outputs are labelled
`retrospective`", and its full-profile plan is exactly `fetch -> main ->
baselines -> report -> leaderboard` (`evidence/G2.txt`). None of the decisions
below concerns smart_home.

---

## D-1 — Which configuration does the confirmation score?

`fixed_case_studies/stocks/config.py:253` sets
`SELECTED_CONFIG = "seasonal_reg_on"` (seasonal amplitude cap **on**,
`fs_loss_factor = 1.0`). `fixed_case_studies/README.md:142` calls `main` "the
proposed model" and `README.md:282` documents the frozen configuration with
`fs_loss_factor = 0` — i.e. `main`, with the cap "probed in the
`seasonal_reg_on` ablation". Every other documented field agrees with
`SELECTED_CONFIG`; `fs_loss_factor` is the single disagreement
(`evidence/B2.txt`).

| option | what it means | compute | consequence |
|---|---|---|---|
| **1a — keep the code (recommended by the evidence, no amendment)** | confirmation scores `seasonal_reg_on`; README §3.4/§4.1 are corrected to say so (the §4.1 `fs_loss_factor = 0` row stays as the description of `main`, the ablation the cap was enabled from) | unchanged: 24 cells | the frozen selection stands as pre-registered; the docs stop contradicting it. Development median 1.2511 (rank 3 of 8). |
| **1b — keep the README, amend the selection** | `SELECTED_CONFIG := "main"` | unchanged: 24 cells | this **is** a protocol amendment (the selection is the pre-registered object) and must be recorded as one; development median 1.2548 (rank 4 of 8). |
| **1c — score both** | add `main` to the confirmation config set | +24 cells (~26 min) | post-hoc: the development ranking between the two is within noise and neither is a confirmation-stage selection input. Disclose as exploratory if taken. |

What this task did: nothing. No edit to `stocks/config.py`, no edit to
README §3.4/§4.1. The README §5.1 *command list* was corrected because it names
scripts that do not exist; that is a different, docs-only section.

**Smallest decision:** 1a or 1b (1c optional).

---

## D-2 — What configuration set does the confirmation stage run?

`fixed_case_studies/stocks/config.py:259` says
`MAIN_MATRIX` runs "on every origin of the main matrix (development +
confirmation)" and lists 8 configs. `fixed_case_studies/stocks/03_run_confirmation.py:61`
defaults to `[cfg.SELECTED_CONFIG]`, i.e. 1 config (`evidence/B3.txt`).

This matters beyond bookkeeping: `fixed_case_studies/stocks/05_report.py:120`
computes the paired dependence-aware comparison as
`(cfg.SELECTED_CONFIG, "no_transfer")`. With one configuration the
**protocol's own transfer-vs-no-transfer comparison cannot be produced on
confirmation data at all**: `common.paired_transfer_comparison` returns an
empty frame and `05_report.py:123-124` still writes `paired_confirmation.csv`
/`.json`, with `n_paired_units: 0` and the note "one of the configs is
missing; run both first" (`common.py:648-667`). The record exists; the
comparison does not.

| option | configs | cells | scoring stage | `baselines_confirmation` | `paired_confirmation` |
|---|---|---|---|---|---|
| 2a | `[SELECTED_CONFIG]` (code today) | 24 | ~26 min | ~93.5 min | **not computable** (empty record, 0 units) |
| 2b | `SELECTED_CONFIG` + `no_transfer` | 48 | ~46 min | ~93.5 min | `FINALIST_PAIRS[0]` only |
| 2c | + `transfer_only` + `target_only` | 96 | ~84 min | ~93.5 min | both pre-registered pairs |
| 2d | `MAIN_MATRIX` (8, what config.py:259 says) | 192 | ~160 min | ~93.5 min | both pairs, plus the full development matrix per origin |

Estimates come from `evidence/F3.txt`: 47.8 s per MAP target cell (T-009's
9178.4 s / 192), ~18.3 s per NUTS source fit (DEVICE_BENCHMARK.md:39 scaled
from 300+300 to the confirmation's 500+500 draws; one source fit per origin,
shared by every config of that origin), and 233.7 s per origin for the
classical baselines (T-009's 5608.0 s / 24, the same-era run F3 uses). The
2023–2024 universes are larger than the 2013–2014 ones, so treat these as
lower bounds: totals are ~120 min for 1 config and ~254 min for 8 configs
(F3), i.e. plan 2–2.5 h (1 config) and 4–5 h (8 configs) including the
prerequisite fetch; the intermediate options interpolate (~2.5 h for 2b,
~3 h for 2c).

What this task did: nothing. `03_run_confirmation.py` still defaults to one
config; `config.py` is untouched.

**Smallest decision:** 2a, 2b, 2c or 2d — with the consequence stated: 2a
cannot produce the confirmation-stage paired comparison the manuscript's §3.8
claim rests on.

---

## D-3 — When does the prerequisite universe fetch run?

The confirmation stage needs 24 frozen universe files
(`fixed_case_studies/stocks/data/universe/universe_<origin>.csv`,
2023-01-01 … 2024-12-01). **0 of them exist** in this checkout, in the main
checkout, or in any task worktree; the 24 files present elsewhere cover
2013–2014 only (`evidence/D1.txt`, `evidence/D2.txt`). If the confirmation were
started now it would not crash: `03_run_confirmation.py` records 24 entries in
`results/confirmation/availability_gaps.json` and **scores zero cells**.

```
python fixed_case_studies/stocks/01_fetch_data.py \
  --origins 2023-01-01 2023-02-01 … 2024-12-01          # NOT RUN by T-011
```

| option | when | cost |
|---|---|---|
| 3a | after this gate is approved, before the confirmation stage, in the same work unit | ~10 min of network (the T-008 stocks-only fetch stage, `t008-fetch-final`: 411.7 s for 24 origins) |
| 3b | now, as a separate pre-gate task (route to `B-07`) so the gate is not blocked on network | same |

3b does **not** read a confirmation result: `01_fetch_data.py` records
membership-at-origin and data *presence* (`availability.csv`), never a
forecast or a metric. It does mean confirmation-origin data land on disk
before the gate; if the protocol should freeze that first, choose 3a.

**Smallest decision:** 3a or 3b.

---

## What is already decided and is not re-opened here

* The **selection used development data only** and was frozen before any
  confirmation analysis (`config.py:252-253`; the T-008 matrix it was chosen
  from is re-hashed in `evidence/B4.txt`, and the T-009 supersession in
  `evidence/B5.txt` reproduces `prior_selection/REPORT.md:461` exactly).
* The T-009 prior change was settled by decision `D-009`.
* `CONFIRMATION_ORIGINS.csv` is frozen: `sha256 =
  ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0`, unchanged
  since commit `6c8a5a7` (`evidence/A1.txt`, `evidence/A4.txt`), and identical
  at the start and end of the T-011 session (`MANIFEST.json:origins`).

## Residual gaps the gate should carry

* **A cross-task test is red at this head.**
  `tests/test_reaudit_findings.py::test_audited_code_is_unchanged_since_generation`
  asserts that nothing outside `fixed_case_studies/reaudit/` changed since the
  re-audit's `head_sha` (245b220). This task edits
  `fixed_case_studies/README.md`, `fixed_case_studies/run_pipeline.py` and
  `fixed_case_studies/stocks/03_run_confirmation.py`, so it is red:
  1 failed, 1 skipped, and every other test passing at this PR's head (the
  full-suite pass count grows as tests are added; it is not pinned here; the
  failure is this same freshness test). The re-audit's `--check` reports 34
  `DIFF` rows at the head; **four** of them are the rows this PR flips versus
  the base, and all four cite files it touches (`WS-S-010` README grep,
  `WS-I-011` `elapsed` grep over `fixed_case_studies/**/*.py`,
  `WS-R-009`/`WS-R-014` `git ls-tree HEAD fixed_case_studies/run_pipeline.py`
  blob hash). At the canonical base checkout (`main`, `f6371bc`) the same
  command reports **30** `DIFF` rows and all four of those rows are **OK**. A
  base transcript with 31 `DIFF` rows and 5 `OK` rows is not reproducible
  from that checkout (its DIFF set differs only by `WS-I-011`), so it is not
  used. `WS-I-011`'s
  command pipes a `grep -rn "perf_counter|timeit|elapsed|import prophet" ...
  | head`, and at the head this PR's new
  `fixed_case_studies/confirmation_readiness/check.py` puts four
  `elapsed_seconds` lines inside the first ten hits, which pushes the
  `baselines.py` lines the recorded output captured out of the window. So the
  four rows change because a new read-only script mentions `elapsed` and
  edits the README and `run_pipeline.py`, not because any timed code or the
  27 adjudicated statuses changed (15 fixed / 12 still-open / 13 routed;
  `fixed_case_studies/reaudit/**` is untouched). The count is checkout-state
  dependent elsewhere too (several rows resolve `paper/`, which exists only in
  the main checkout, or depend on `grep -r` ordering), so the waiver must name
  rows, not trust the count. Regenerating the re-audit bundle is explicitly
  out of T-011's scope; regenerating would also bake in the current outputs
  rather than prove freshness. **Decision
  needed:** waive the freshness test for T-011 (recording
  `WS-S-010`, `WS-I-011`, `WS-R-009` and `WS-R-014`, with the `WS-I-011`
  cause — a new script's `elapsed` lines entering a `grep | head` window, not
  a change to any timed code — noted), or route a follow-up task that narrows
  the test to the paths the 27 rows actually cite. Ledger finding `F-013`.
* **README §3.4's arm table omits `transfer_only`.** It lists 7 arms and says
  "the frozen configuration plus 7 runs per origin"; `MAIN_MATRIX` has 8 and
  `FINALIST_PAIRS[1]` is `(transfer_only, target_only)`. Not corrected here
  because §3.4 is the frozen ablation list and the omission is exactly what
  decision D-2 (option 2c) prices. Ledger finding `F-014`.


* **B-11.** `fixed_case_studies/**/results/` and `**/data/` are gitignored. A
  fresh clone can verify the recorded SHA-256s but cannot recompute the
  development cells or the archived timing figures without re-running the
  study. Rows `B4`, `B5`, `D1`, `D2` therefore depend on archived run data;
  `E2`, `E3` are state-dependent census rows for the same reason (a checkout
  without the data reports the same verdict with a different count).
* **Targeted analyses are not implemented.** `combined`,
  `transfer_gold` and `transfer_gold_smp` exist in `config.py` but no script
  selects them (`high_weight_subset` is never read); `06_run_ablations.py`,
  `07_covariance_transfer.py`, `08_calibration.py` do not exist. README §5.1
  now says so. Ledger finding `F-11-7`.
* The **baselines confirmation** stage has no `--configs` notion and
  `report_confirmation` / `leaderboard_confirmation` take no flags: they
  re-read whatever stage labels exist on disk. Choosing 2a still writes
  `paired_confirmation.csv`/`.json`, but empty with `n_paired_units: 0` and the
  note "one of the configs is missing; run both first" (`common.py:648-667`);
  a downstream consumer sees a zero-unit comparison record, not a missing
  file (`05_report.py:123-124`).
