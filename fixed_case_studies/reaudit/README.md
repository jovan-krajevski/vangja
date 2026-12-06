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
| `MANIFEST.json` | audited SHA, environment, and SHA-256 of every bundle file |
| `SHA256SUMS` | flat checksum list for `sha256sum -c` |

## Status vocabulary

- **fixed** — the defect cannot recur at HEAD and a test at HEAD discriminates
  it. Each fixed row names `path::test` and shows the historical state the test
  discriminates against (a pre-fix `git show`/`git ls-tree` probe, a revert, or
  a mutation of the fixed line; mutation transcripts are under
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
uv run python fixed_case_studies/reaudit/run_audit.py --write
```

That re-runs all 27 row commands and the nine fix-claim commands. A single row
can be re-run with the `command` string in `FINDING_STATUS.json`; every row is
already written as:

```bash
cd $(git rev-parse --show-toplevel) && <command>
```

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
  `MANIFEST.json` hashes every file in it and
  `SHA256SUMS` is the flat list. This is a directory-declared artifact; if the
  pre-merge provenance gate rejects it, that is the known B-11 gap, not a
  reason to fabricate per-file sidecars.
- The evidence was generated at the code commit recorded as `head_sha` in
  `MANIFEST.json`. Verify the bundle at the PR head (the commit that adds
  `fixed_case_studies/reaudit/**`), not at `head_sha` alone: `head_sha` is
  the audited code state, and the PR head differs only in this bundle, the
  F-5 README correction (commit 8da0850) and test-only changes. The PR body
  states the audited SHA, the PR head and both diffs.
- Raw long logs (full pytest runs, mutation/revert transcripts, the claims
  before/after outputs) stay under `.pi/artifacts/tasks/T-010/logs/` (gitignored)
  and are named in the PR body.
