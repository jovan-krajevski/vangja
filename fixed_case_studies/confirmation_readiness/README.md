# Confirmation readiness — method, statuses, reproduction

`T-011` (backlog `B-04a`) is **phase 1** of `B-04`: verify that the frozen
stocks confirmation design is complete, that the study is ready to run it, and
hand the human the smallest decision that remains. **No confirmation stage has
run and no confirmation data have been fetched.**

This directory is the evidence bundle. It is offline, read-only and
deterministic; it fits no model, downloads nothing and edits no frozen file.

| file | what it is |
|---|---|
| `check.py` | the harness: one function per check, `--write` regenerates everything here |
| `READINESS.json` | machine rows: `{id, group, description, command, expected, observed, status, evidence}` |
| `READINESS.md` | the same rows as a human table (generated — never hand-edited) |
| `GATE_REQUEST.md` | the decision table for the pending `confirmation` gate |
| `evidence/<id>.txt` | the raw transcript of one check: the exact command plus its decisive output |
| `MANIFEST.json` | base/head SHA, environment, origins hashes, sha256 of every bundle file |
| `SHA256SUMS` | `sha256sum` of every bundle file except itself |

## Status vocabulary

| status | meaning | effect on exit code |
|---|---|---|
| `pass` | the frozen fact was re-derived from code/artifacts at this commit and matches | 0 |
| `decision_required` | the fact was re-derived and does **not** match what the protocol documents, or it cannot be established without an action this task may not take (a network fetch, a human gate). `GATE_REQUEST.md` names the decision. | 0 |
| `fail` | the readiness path is broken in a way no decision settles | 1 |

`check.py` exits **0** only when every row is `pass` or `decision_required`.

## Reproduce one row

Every row carries its own reproduction command, and `evidence/<id>.txt` starts
with that command: its bytes are exactly what running the command prints.
Citations inside a transcript are command output, not prose: a
`$ nl -ba -w1 -s: <file> | sed -n '<addresses>'` block is the literal stdout
of that command, and `tests/test_confirmation_readiness.py::
test_evidence_line_citations_match_the_cited_files` re-reads every recorded
`NNN:<text>` excerpt and asserts it is line N of the cited file at the head;
it also replays the printed command and compares its stdout with the block.
A `$ python -c` line is a labelled probe only when its `-c` argument carries
a `<...>` placeholder **and** does not parse as Python; `shlex` parses the
shell quoting, so a trailing comment (even one ending in a quote) can never
extend the argument. Every other `$ python -c` line is replayed: B1 prints
the two commands it runs and records their literal stdout, and
`tests/test_confirmation_readiness.py::
test_concrete_python_c_commands_replay_to_the_recorded_block` runs each one
again and compares stdout with the recorded block, reporting the first
differing line. A line whose tokens name `python`, `python3` or `python3.N` and
carry a separate `-c` token (flags such as `-u` and wrappers such as `env`
included) is never silently dropped: if it cannot be parsed as a quoted
argument it is rejected as malformed, and without a `<...>` label it is
replayed. The bundle's generator emits only this separate-token form; a fused
spelling such as `-c"..."` is outside the convention and is not classified
(RV-019 R1, critic a21 risks 1). The citation check exists because the
per-row loop alone cannot catch a citation that `check.py` itself repeats
(RV-018 R1).

```bash
cd $(git rev-parse --show-toplevel)
uv run python fixed_case_studies/confirmation_readiness/check.py --list        # the 27 check ids
uv run python fixed_case_studies/confirmation_readiness/check.py --only A3     # one check + its evidence
diff <(uv run python fixed_case_studies/confirmation_readiness/check.py --only A3) \
     fixed_case_studies/confirmation_readiness/evidence/A3.txt                 # must be empty
```

Reproduce the whole bundle (~33 seconds measured, no fits):

```bash
cd $(git rev-parse --show-toplevel)
uv run python fixed_case_studies/confirmation_readiness/check.py --write
# At the commit named in MANIFEST.json:head_sha and at the PR tip, the content
# rows reproduce exactly; these three paths stay byte-identical:
git status --porcelain fixed_case_studies/confirmation_readiness/READINESS.json \
    fixed_case_studies/confirmation_readiness/READINESS.md \
    fixed_case_studies/confirmation_readiness/evidence/   # empty
# The only expected movement is MANIFEST.json's head_sha (plus the MANIFEST.json
# line of SHA256SUMS): head_sha names the content commit, and a manifest cannot
# contain its own commit SHA. A commit that edited the harness or this text
# without regenerating the bundle is not a fixed point -- regenerate there and
# commit every bundle file, as the content commit does:
git status --porcelain fixed_case_studies/confirmation_readiness/MANIFEST.json \
    fixed_case_studies/confirmation_readiness/SHA256SUMS
```

At the PR tip `--write` therefore leaves at most two modified files, and both
differ only in `head_sha`/its hash. The substantive bundle — `READINESS.json`,
`READINESS.md` and every `evidence/*.txt` — is byte-identical.

Measured: a full pass takes ~33 s on the reference machine (32.8 s for the
full `--write` and 32.8 s for `--only A1`), because `main()` builds every row
before filtering; the rows that shell out to `03_run_confirmation.py` pay its
vangja/PyMC import.

## Determinism and the state-dependent inputs

`READINESS.json`, `READINESS.md` and `evidence/*` are byte-identical across
runs **in the same state**: the same commit plus the same on-disk data.
`check.py` emits no timestamps and normalises every machine path to
`<repo>`, `<worktree>` or `<tmp>`.

Six rows read state that git does not carry, because
`fixed_case_studies/**/results/` and `fixed_case_studies/**/data/` are
gitignored (the known **B-11** gap):

* `B4`, `B5` read the archived T-008 / T-009 development matrices under
  `.pi/state/worktrees/`. They locate them through `git rev-parse
  --git-common-dir`, so the harness works from a task worktree; on a fresh
  clone with no archived run data they report `decision_required` **with the
  recorded hashes**, never a silent pass.
* `D1`, `D2` read the per-origin universe files under
  `fixed_case_studies/stocks/data/universe/`.
* `E2`, `E3` are state-dependent beyond hash verification: `E2` counts every
  `manifest_*.json` on this machine and `E3` digests every `results*` root, so
  a checkout without the archived run data reports the same verdict with a
  different census.

A changed hash is a finding to report, not something to accept: `B4` prints
the expected and observed `sha256` side by side.

`MANIFEST.json` is **not** reproducible pre-commit — it records `head_sha`.
`MANIFEST.json`'s `files` map covers every bundle file except `MANIFEST.json`
and `SHA256SUMS`; `SHA256SUMS` covers every bundle file except itself —
`MANIFEST.json` included — so the chain is: verify `MANIFEST.json` from
`SHA256SUMS`, then every file from the manifest's map.

`MANIFEST.json:head_sha` is the commit the bundle was generated from. It lags
the commit that carries the bundle by construction (a manifest cannot contain
its own commit SHA). The commit that only moves `head_sha` forward adds just
`MANIFEST.json` and the `MANIFEST.json` line of `SHA256SUMS`; the content
commit it names may also add the bundle's regression test
(`tests/test_confirmation_readiness.py`). The lag is not always one commit: an
evidence file regenerated after the content commit makes `head_sha` name a
tree whose evidence differs by exactly that file (RV-019 F3). The guarantee is
the measured fixed point — `--write` at the tip reproduces every content file
byte-identically and moves only `MANIFEST.json` and its `SHA256SUMS` line —
not the `head_sha` label.

## What the checks are grouped around

* **A — frozen origins.** `CONFIRMATION_ORIGINS.csv` is the pre-registered
  split. Hash vs sidecar, the 24-row/6-column census, the loader's accept and
  tamper-reject behaviour, and the single freeze commit.
* **B — configuration and development evidence.** `SELECTED_CONFIG` and its
  full field vector, the field-by-field comparison with README §4.1 / §3.4,
  the config set `03_run_confirmation.py` defaults to vs the set
  `config.py:259` describes, the archived T-008 matrix (192 manifests), and
  the pre/post-T-009 medians disclosed in `prior_selection/REPORT.md:461`.
  The selection used **development data only**; the T-009 prior change was
  settled by decision `D-009` and is not re-opened here.
* **C — entry-point guards and plan.** The four refusals, the default config
  set, the deterministic per-cell seed, `--profile smoke` refusal, the
  `--dry-run` plan (stage list, plan-time origins hash verification,
  `dry_run`/`status: "dry_run"`/`ok: false` manifest), and the docstring's
  guard order against the implemented order.
* **D — confirmation data availability.** How many of the 24 frozen
  confirmation-origin universe files exist, that `require_frozen=True` raises
  for all 24, that `01_fetch_data.py`'s default origin set covers them, and
  the exact prerequisite command plus its cost.
* **E — no confirmation results.** No `results/confirmation` directory, no
  artifact manifest with `stage=confirmation`, and the probes leave every
  `results*` root byte-identical.
* **F — runbook.** The commands, the `--stages` filter semantics, the expected
  cell count, the checkpoint files that make a re-run resume, and a
  wall-clock estimate derived from archived timings.
* **G — documentation and scope.** Every `README.md` §5.1 command names a
  script that exists, and the smart-home study plans five stages with no
  confirmation stage (`config.py:6-7`: "no independent confirmation data",
  "retrospective development"; `README.md` §5.2: "All outputs are labelled
  `retrospective`"). The pending gate therefore covers the stocks
  confirmation only.

## One cross-task gate this bundle cannot satisfy

`tests/test_reaudit_findings.py::test_audited_code_is_unchanged_since_generation`
asserts that `git diff --name-only <reaudit MANIFEST head_sha>..HEAD` touches
only `fixed_case_studies/reaudit/`. T-011 must edit
`fixed_case_studies/README.md`, `fixed_case_studies/run_pipeline.py` and
`fixed_case_studies/stocks/03_run_confirmation.py`, so that test is red at this
head. It was green at the base SHA only because the base *is* the re-audit's
merge. At the head `run_audit.py --check` reports 34 `DIFF` rows; **four** of
them are the rows this PR flips versus the base, and they cite files it
touches (`WS-S-010` greps the README, `WS-I-011` greps `elapsed` over
`fixed_case_studies/**/*.py`, `WS-R-009` and `WS-R-014` record
`git ls-tree HEAD fixed_case_studies/run_pipeline.py`). At the canonical base
checkout (`main`, `f6371bc`) it reports **30** `DIFF` rows and all four of
those rows are **OK**. An archived base transcript with 31 `DIFF` rows and 5
`OK` rows is not reproducible from that checkout (its DIFF set differs only
by `WS-I-011`), so it is not relied on.
`WS-I-011`'s command pipes a `grep -rn "perf_counter|timeit|elapsed|import
prophet" ... | head`; at the head this bundle's own `check.py` contributes
four `elapsed_seconds` lines inside the first ten hits, pushing the
`baselines.py` lines the recorded output captured out of the window. So
`WS-I-011` changes because a new read-only script mentions `elapsed`, not
because any timed code changed. The count is checkout-state dependent
everywhere else too (`paper/` exists only in the main checkout; several rows
depend on `grep -r` order), so the waiver names rows. None of the 27
adjudicated statuses move. Regenerating the re-audit bundle is out of T-011's
scope ("no re-litigation of the 27-row re-audit"), so the supervisor decides
whether to waive. See `GATE_REQUEST.md`, residual gaps.

## Scope boundary

Changing `SELECTED_CONFIG`, the confirmation config set,
`CONFIRMATION_ORIGINS.*`, the metric, the splits, the exclusions, the origins
or the seeds is a protocol amendment and is out of scope. Two rows
(`B2`, `B3`) find exactly such contradictions; they are reported as
`decision_required` and nothing is changed. The two rows that were docs-only
staleness (`C7`, `G1`) were corrected in place, with the red-before transcript
in `.pi/artifacts/tasks/T-011/` and a ledger finding.

`run_pipeline.py` gained one small fix: `--out-root` outside the checkout used
to crash on `Path.relative_to` in **two** places — recording a stage's
`progress_file` and hashing a run's produced files (`hash_outputs`), so a
dry-run wrote no manifest and an executed run could not be redirected either
(red-before: `.pi/artifacts/tasks/T-011/red-before-run-pipeline-outroot.txt`).
Both now fall back to the absolute path. The readiness harness needs a
write-free dry-run, which is why it points `--out-root` at a temporary
directory. Covered by
`tests/test_confirmation_readiness.py::test_run_pipeline_accepts_an_out_root_outside_the_checkout`.

Two further harness fixes, both red-before in
`.pi/artifacts/tasks/T-011/red-before-critic-attempt7.txt`:

* `main_checkout()` routed `git rev-parse --git-common-dir` through the
  path-normalising runner, so when the harness ran from the git root (main
  checkout or a fresh clone) it returned the relative literal `<repo>` and
  the archive lookups scanned a nonexistent path. It now calls git directly
  and returns an absolute path; `E1` additionally requires its `find` to exit
  0, so a failed scan can no longer pass as "no confirmation result".
* The bundle-reproduction test assumed the gitignored archive is always
  present, so it was red in a fresh clone where `B4`/`B5` correctly degrade
  `pass -> decision_required` (B-11). It now permits exactly that one
  direction and nothing else: no move toward `pass`, no move to `fail`, and
  the degrade is accepted only after an **independent** probe — a direct glob
  over the main checkout and every worktree — confirms that neither the T-008
  nor the T-009 summary hash is visible on disk. The `absent` wording a
  degraded row prints is not treated as evidence of absence, because a broken
  archive lookup prints the same string (attempt-7 critic pass 2; injection
  probe in `.pi/artifacts/tasks/T-011/red-before-critic-attempt7-pass2.txt`).
