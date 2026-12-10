# Re-audit of the 27 historical S1 findings (B-03 / T-010)

This directory is the committed evidence bundle for B-03: one row per master
S1 finding of `Vangja-project/audit/FINDINGS.md` §A.1, re-derived on the
current branch (base `f95310f609e9431e6ba17487bedd250be6f5e5e1`).

The harness-calibration register under
`.pi/audit/calibration/historical-8028c51/` is **not** the findings list: it
has its own ID space (its `S-006` maps to master `WS-S-001`). The scope here
is the 27 confirmed S1 rows of the authoritative register.

## Contents

| File | What it is |
|---|---|
| `FINDING_STATUS.json` | the 27-row table (machine-readable) |
| `FINDING_STATUS.md` | the same table + one note per row |
| `FIX_CLAIMS.json` / `.md` | the secondary audit of the nine `fixed_case_studies/README.md` §2 claims |
| `evidence/<id>.txt` | the decisive command + raw output for each row |
| `evidence/FIX_CLAIMS__<id>.txt` | the same for the nine fix claims |
| `run_audit.py` | the generator; re-runs every command and rewrites the bundle |
| `manifest.json` | lowercase provenance manifest read by the pre-merge gate (`commit_sha`, `seeds`) |
| `MANIFEST.json` | audited SHA, environment, and SHA-256 of every bundle file except itself and `SHA256SUMS` (the fixed point; see Provenance notes) |
| `SHA256SUMS` | flat checksum list for `sha256sum -c` |
| `evidence/SHARED__code_diff_vs_base.txt` | the shared probes (protected paths, archive hashes, frozen files, gitignored price data) |

## Status vocabulary

- **fixed** — the defect cannot recur **on the current reproduction path**
  (`fixed_case_studies/run_pipeline.py` and the `fixed_case_studies/<study>/`
  stages) and a test at HEAD discriminates it. Legacy `case_studies/**` is a
  read-only historical archive: its old grid runners still contain the
  historical defects by design and are not the reproduction path (running them
  is out of scope; a row whose only residue is legacy archive code says so in
  its note). Each fixed row names `path::test`, the `git log -S<symbol>`
  command and raw output that resolve the fix commit, and the historical state
  the test discriminates against (a pre-fix `git show`/`git ls-tree` probe, a
  revert, or a mutation of the fixed line; mutation transcripts are under
  `.pi/artifacts/tasks/T-010/logs/mutation-<id>.txt`).
- **still-open** — the defect is reproduced at HEAD. Out-of-scope rows carry a
  routing disposition and need a supervisor waiver (`finding:<master-id>`).
- **refuted** — the claimed defect is not true at HEAD, shown by the command.
- **retired** — the cited entry point is no longer the reproduction path and
  the replacement is named.

Dispositions: `closed:T-010` (closed here), `routed:B-05` (only a manuscript
claim remains; `paper/**` is protected until PAPER state), `routed:B-07` (data
provenance), `routed:B-10` (public README/PyPI), `human-gate` (a correct fix
would change a frozen protocol artefact, config/prior or reported number).

## Reproduce

```bash
cd $(git rev-parse --show-toplevel)
uv sync --frozen --extra test --extra datasets --extra reproducibility
uv run python fixed_case_studies/reaudit/run_audit.py --write
```

That re-runs all 27 row commands, the nine fix-claim commands and every
`git log -S<symbol> --oneline -- <path>` derivation. A single row can be re-run
with the `command` string in `FINDING_STATUS.json`; every row is already
written as:

```bash
cd $(git rev-parse --show-toplevel) && <command>
```

At the PR head, verify that the committed output still reproduces without
rewriting anything:

```bash
uv run python fixed_case_studies/reaudit/run_audit.py --check
```

`--check` re-runs every row, every fix claim and every fix derivation, compares
the raw output with the committed evidence, prints `OK`/`DIFF` per ID and exits
non-zero on a difference. It writes nothing. The replay imports the dataset
loaders, so install the same extras as the `--write` block above; a test-only
environment reds WS-S-006 on a missing `yfinance` import (an environment
difference, not a repository difference).

### Which SHA did the commands run at?

`evidence/<id>.txt` header records `audited_sha` (the code commit the commands
ran at) and `base_sha` (`f95310f6...`). The commit that adds this bundle is a
child of `audited_sha`; everything committed between the base and
`audited_sha` is listed by `evidence/SHARED__code_diff_vs_base.txt` (the
WS-S-007 diagnostics mechanism and its tests, this test module, the F-5 README
correction and this bundle). Freshness is pinned per row and per fix claim,
not by a global file-touch diff: `fixed_case_studies/reaudit/CITATIONS.json`
records the sha256 of every repository path the evidence depends on, and
`tests/test_reaudit_findings.py::test_cited_paths_are_unchanged_since_generation`
reds when any cited byte changes without running a command. Paths that no row
cites are deliberately not pinned: an edit to such a path is caught only when
it changes a replayed command's output and someone runs the opt-in `--check`.
`--check` still replays every row command at the PR head itself, under the
`command_environment` recorded in `MANIFEST.json`/`manifest.json`.

The historical snapshots are local git objects, never a network fetch:

```bash
git cat-file -e 8028c51^{commit}   # main, the pre-audit-fix snapshot
git cat-file -e 74962f7^{commit}   # stocks_use_case tip, the old case-study code
```

`8028c51` is the `main` snapshot used for the src/ and main-branch probes;
`74962f7` is used only where the old case-study runner existed on
`stocks_use_case` and not on `main` (M-001/M-002/M-005/S-006/S-008). The
`evidence/<id>.txt` header records the audited code SHA for every row.

## Read-only archive checks

The audit does not touch `Vangja-project/**` (read-only archive) or
`fixed_case_studies/protocol/**`:

```bash
git status --porcelain Vangja-project                 # empty
sha256sum Vangja-project/audit/FINDINGS.md            # 61ccd3f9...b8c2
cd fixed_case_studies/protocol && sha256sum -c CONFIRMATION_ORIGINS.sha256
```

The protocol sidecar is a bare digest, so the last check is run through a
temporary one-line checksum file. The frozen study reasons (configs, metric,
splits, exclusions, origins, seeds) are untouched; `PAPER` state was not
active, so `paper/**` has no edits.

## Provenance notes

- One directory is declared as the evidence artifact: `fixed_case_studies/reaudit/`.
  `manifest.json` (lowercase) is the gate-shaped provenance manifest
  (`commit_sha`, `seeds`, environment, reproduction command); `MANIFEST.json`
  hashes every bundle file except itself and `SHA256SUMS`, and `SHA256SUMS`
  is the flat list including `MANIFEST.json`. That exclusion is the bundle's
  **fixed point** (also machine-read from `MANIFEST.json:fixed_point`): no file
  can contain its own hash, and the commit that adds those two files is the
  tip at which, on the same branch, a regeneration moves only them (a detached
  HEAD or a differently named branch also rewrites `branch` and must
  re-derive the seal). The
  pre-merge provenance check resolves an artifact path against a *base*
  checkout (`gates.ts` `checkProvenance`), where a directory first added by
  this PR cannot exist; that is the known B-11 gap, not a reason to fabricate
  per-file sidecars. The bundle is verified at the head with
  `sha256sum -c SHA256SUMS` and `run_audit.py --check`.
- `head_sha`/`audited_sha` in `MANIFEST.json` is the code commit the commands
  ran at; the bundle is committed as its child. The file hashes describe the
  **PR-head tree**, not that commit (`head_sha_semantics` and
  `verify_hashes_at` say so in the manifest). Verify at the PR head — the
  commit that adds `fixed_case_studies/reaudit/**` — with `sha256sum -c` and
  `--check`; the freshness assertion is described under "Which SHA". A
  verifier who checks out `head_sha` and runs `sha256sum -c` will see the
  pre-bundle tree; that is expected, not a hash mismatch.
- Raw long logs (full pytest runs, mutation/revert transcripts, the claims
  before/after outputs) stay under
  `<main-worktree>/.pi/artifacts/tasks/T-010/logs/` (gitignored) and are named
  in the PR body. The generator locates the main worktree with
  `git rev-parse --git-common-dir` (no absolute `/home/...` path and no
  checkout-depth assumption); `T010_LOGS_DIR` overrides the location. The
  paper-facing probes resolve `paper/` the same way, so the bundle generates
  identically from the main checkout and from a linked worktree.

## Integrity-scanner note

The bundle quotes the frozen metric/exclusion/search strings it audits (for
example the historical `mean_absolute_percentage_error` call and the
`CONFIRMATION_ORIGINS` sidecar). The lexical pre-merge integrity scanner flags
those documentation strings as S0/S1 `metric-reassignment`, `exclusion-change`
or `frozen-split-edit`. They are quotes in evidence, not edits: the frozen
metric, split, exclusion and config source diff is empty (recorded in
`evidence/SHARED__code_diff_vs_base.txt`). The PR body requests the
`pre-merge:integrity` waiver with the per-location triage; deleting the quoted
evidence to make the scanner green would destroy the audit.
