# `fixed_case_studies/historical_provenance` — a recorded, offline reproduction attempt

Task **T-028** (origin `REVIEW:P0-1`; `Vangja-project/REVIEW/PLAN.md:32-42`).

This bundle is the evidence behind the repository-root `PROVENANCE.md`: it
freezes the historical anchors, records a real best-effort attempt to reproduce
the historical smart-home numbers, and lists every observed discrepancy with its
evidence hash. It is **not** part of the study pipeline. No module under
`src/` or `fixed_case_studies/` imports it, and it runs no fit, no sweep, no
data fetch and no completed network call (the timeboxed entry-point probes
attempt one and die at data access).

The plan's own rationale (`PLAN.md:34-35`) says exact bit-for-bit reproduction
is not a gate: the historical seeds are missing, PyMC was unpinned, the market
data is revised and the branches drifted. The deliverable is therefore an
honest, machine-checkable record — anchors that resolve, an attempt that
actually ran, and a discrepancy table — not a reproduced number.

## What is frozen

| anchor | ref | resolved commit | committed output at that commit |
|---|---|---|---|
| smart-home historical sweep | `main@8028c51` | `8028c5108d926c58ec4e9b29f72842f2b9d8d095` | `case_studies/smart_home/metrics.csv` (12,960 rows) and `results_classical/classical_summary.csv` (17 models) at that commit |
| stocks case study | `stocks_use_case@74962f7` | `74962f7dde52e403770cb25a6d4f7101c539b288` | the stock runners; **no result payload is committed** at that commit |
| released version | tag `0.2.4` | `ae258329ace5a4d5fb8295961587ca6bfc56a5e5` | the source tree; the PyPI artifact was **not** fetched and is unverifiable offline |
| smart-home evidence | `d7937e1` | `d7937e1c393808ecc219bab8eddbf593c4747c8b` | the code/environment anchor of `best_hyperparams.md:12`; the selection payload (`results_hyperparams/*`) is not committed |

`anchors.json` is the machine-readable version; `attempt/01_anchor_resolution.log`
is the transcript. Each row records the exact `git rev-parse '<ref>^{commit}'`
command, the resolved commit, the `git cat-file -t` type, the commit metadata,
and the containment **classification** observed in the authoring checkout
(`local_branch` or `remote_tracking_only`) together with the canonical ref(s)
that reproduce it. The live per-ref enumeration is environment-dependent — a
clone has no `refs/heads/main` and need not carry
`refs/remotes/origin/stocks_use_case` — so it is recorded in the log only and
is never a stable output (see *Prerequisites and what is environment-dependent*
below).

## What was attempted (and what happened)

| probe | command (abridged) | observed | log |
|---|---|---|---|
| anchor resolution | `git rev-parse`, `git cat-file`, `git log -1`, `git for-each-ref --contains`, `git archive \| tar -x` | 4/4 anchors resolve; the authoring checkout classified 74962f7 and d7937e1 as remote-tracking only; every tree materialises | `attempt/01_anchor_resolution.log` |
| frozen environment | `python -VV`, `uv --version`, `importlib.metadata.version` | CPython 3.14.7, uv 0.12.12, pymc 6.4.0, pymc-extras 0.17.0, blackjax absent; `uv.lock` sha256 5b314d92… | `attempt/00_frozen_environment.log` |
| historical environment | parse each tree's `pyproject.toml` and compare with the frozen one | 8028c51: `requires-python >=3.12,<3.14` and `pymc-extras==0.7.0`, `blackjax==1.3`; d7937e1: `requires-python >=3.12`, `pymc[nutpie]~=6.2`, `pymc-extras~=0.14.0`, `blackjax~=1.6.2` | `attempt/02_env_*.log`, `attempt/06_env_*.log`, `attempt/10_env_*.log` |
| offline install | `uv venv --offline` + `uv pip install --offline --no-index [--no-deps] <tree>` | **fails** both ways: runtime pins are not in any offline location; `--no-deps` fails on `setuptools>=80.10`. These logs are cited by D01-D03, so uv's load-dependent resolution duration is normalised to `<DURATION>` | `attempt/03_install_*.log`, `attempt/07_install_*.log`, `attempt/11_install_*.log` |
| import | `PYTHONPATH=<tree>/src python -c '<public API>'` | **succeeds** for every tree: the historical package imports under the frozen interpreter; no model is constructed | `attempt/04_import_*.log`, `attempt/08_import_*.log`, `attempt/12_import_*.log` |
| entry point | `PYTHONPATH=<tree>/src python case_studies/smart_home/run.py` (timeout 120 s) | **fails at data access**: `requests.exceptions.ProxyError` on `api.kaggle.com` inside `kagglehub.dataset_download` in the authoring environment; the warm kagglehub cache is not sufficient because the resolver still calls the version API. 74962f7's renamed `run_vangja.py` fails the same way. The exact failure depends on the interpreter's installed extras, so the stable evidence for "the loaders make an unconditional network call" is the committed loader source (`network_loaders` in `anchors.json`), not this transcript | `attempt/05_entrypoint_*.log`, `attempt/09_entrypoint_*.log` |
| comparison | parse the committed CSVs from `git cat-file blob` | 12,960 × 15 metrics rows (5 series incl. the Boston context, 3 context starts), 17 classical rows; 15 rows match the frozen main configuration on the seven compared fields, and differ in target `beta_sd` (0.5 vs 0.25), weekly order (3 vs 2) and context `beta_sd` (1.5 vs 1.0); 7 `definitional_mismatch`, 2 `not_comparable`, 0 `exact_match` | `attempt/14_comparison_parse.log` + `comparison.csv` |
| local data | compare the tracked `data_sha256.json` at HEAD and at d7937e1 with the machine-local payloads | the two manifests record identical sha256 values for the three derived data files (object-based, also in `anchors.json` `data_manifest`); the worktree has no payload, a machine-local copy in the main worktree matches the recorded hashes. Machine-local by design: log only | `attempt/13_local_data_availability.log` |

**Deviation from the brief's expectation, recorded not forced.** The import
probe was expected to fail with an API-drift exception; it succeeds. The frozen
environment installs an API-compatible `pymc-extras` 0.17.0 for the historical
import surface, so the block is not at import time but at install time and at
data access. The discrepancy table records the observed facts; it does not
assert an import failure that did not happen. The import probe deliberately
constructs no model and calls no fit.

No historical metric was recomputed from data. The historical metric values
remain only in the committed files at `8028c51`; the only derived historical
statistics are the min/median/max of the committed `mape` column (quoted as a
property of that column, compared to nothing), and `comparison.csv` records the
definitions, their commit and their blob sha256, with **no delta**.

## Discrepancies

`discrepancies.csv` has ten rows covering all seven categories
(`environment`, `dependency` ×2, `data` ×3, `api`, `metric`, `branch`,
`release-artifact`). Every row names an evidence path inside this bundle and the
sha256 of that file; the sha256 is also recorded in `MANIFEST.json` and
`SHA256SUMS`. The rows state expected vs observed and the consequence; none
asserts a scientific result. `PROVENANCE.md` renders the same table.

## Commands

```bash
# regenerate into a temporary directory (refused inside the repository)
uv run python fixed_case_studies/historical_provenance/attempt_reproduction.py \
    --out "$(mktemp -d)"

# re-derive into a temporary directory and compare the three stable outputs
uv run python fixed_case_studies/historical_provenance/attempt_reproduction.py --check

# hash the committed bundle and rewrite MANIFEST.json + SHA256SUMS
uv run python fixed_case_studies/historical_provenance/attempt_reproduction.py \
    --freeze-manifest

uv run pytest tests/test_historical_provenance.py -q
```

`--out` refuses any path inside the repository (including a linked worktree),
so the committed bundle cannot be regenerated in place by accident: generate,
then copy `anchors.json`, `comparison.csv`, `discrepancies.csv` and `attempt/`
into this directory. `--check` exits non-zero naming the file when one committed
byte of the three stable outputs is tampered with.

Every uv, pip and probe subprocess runs with `UV_OFFLINE=1`,
`PIP_NO_INDEX=1` and the unroutable proxy
`http://127.0.0.1:9` in `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` (both cases).
The local-only git subprocesses (`rev-parse`, `cat-file`, `ls-tree`,
`for-each-ref`, `archive`) are given `GIT_OPTIONAL_LOCKS=0` and no proxy,
because they cannot reach the network. The logs state the same environment in
their header.

## File inventory and fixed point

| file | role |
|---|---|
| `attempt_reproduction.py` | the offline harness (anchor resolution, tree materialisation, probes, comparison, discrepancies, `--check`, `--freeze-manifest`) |
| `anchors.json` | 4 historical anchors + the current-number anchors, all shas recomputed at run time |
| `comparison.csv` | the historical metric/stratum/hyperparameter mapping to the current definition; verdicts only, no delta |
| `discrepancies.csv` | 10 evidenced discrepancies with evidence sha256 |
| `attempt/*.log` | 15 per-probe logs: exact command, exit code, normalised output tail, no clock |
| `README.md` | this file |
| `MANIFEST.json` + `SHA256SUMS` | the fixed point |

`MANIFEST.json` cannot contain its own hash; `SHA256SUMS` covers every bundle
file including `MANIFEST.json` and excluding `SHA256SUMS` itself (the same
convention as the sibling bundles).

## Determinism and what is environment-dependent

Two runs into separate temporary directories of equal path length are
byte-identical for
`anchors.json`, `comparison.csv` and `discrepancies.csv`, and equal to the
committed bytes. The three stable outputs are derived from git objects (the
anchor commits and the committed files at HEAD), so `--check` is green in any
checkout that has the four anchor objects *and* runs the frozen CPython 3.14.7. Nothing in a stable file records a
wall-clock, a host path or the live ref graph; uv's own resolution duration is
replaced with `<DURATION>` in every log.

Note on the prefix: a stable file transitively pins the sha256 of the logs a
row cites (D01-D03 cite the environment/install logs). Those logs carry no
clock, host path or ref graph, and two runs into equally long `--out` paths on
the frozen CPython 3.14.7 produced byte-identical logs (`uv.lock` is
authoritative; the install probe's `uv venv` records the interpreter in the
log). That is not a portability guarantee: the committed bytes describe the
machine the attempt ran on and are pinned by sha256 in
`MANIFEST.json`/`SHA256SUMS`, but `--check` does not compare them. One observed
non-portability is uv's own line wrapping, which happens before the harness
normalises the `<OUT>` prefix, so a different `--out` path length can re-wrap a
line in `attempt/03` or `attempt/07`. Because D01/D02 cite `attempt/03`'s
sha256, a short `--out` can change `discrepancies.csv`; `--check` itself uses a
fixed-prefix temporary directory, so it is stable at this head. The observations below are the
ones that are **not** reproducible off-machine; no stable row cites them.

Three observations are environment-dependent and are cited by no stable row,
so `--check` never compares them:

| observation | why it is not portable | where it is recorded |
|---|---|---|
| `git for-each-ref --contains` per anchor | a clone has no `refs/heads/main` and re-creates `origin/*` from the source's local branches, so the same commit shows different refs | `attempt/01_anchor_resolution.log` |
| the data payloads of a sibling worktree | the payloads are gitignored; a clone has none | `attempt/13_local_data_availability.log` |
| the entry-point probes' exact failure | it depends on which extras the interpreter has installed (the authoring environment reached the HTTP call, a leaner one dies at import) | `attempt/05`, `attempt/09` |
The interpreter version is different in kind: it is **not** normalised,
because the pinned install logs record `Using CPython 3.14.7` and those logs are
D01/D02's evidence. `--check` is therefore
green for the frozen interpreter only; under another interpreter `attempt/03`
and `attempt/07` change and `--check` fails with a `discrepancies.csv` sha
mismatch.

The committed sha256 of those logs describes the machine they were produced
on; re-running the harness elsewhere may change them, and `--check` does not
compare them. The stable record of the same facts is object-based: the
containment classification plus `reproduce_requires` in `anchors.json`; the
`data_manifest`/`tree_inventory` blocks (built with `git cat-file blob` and
`git ls-tree` at HEAD and at the evidence commit); and `network_loaders`
(the blob sha256 of `src/vangja/datasets/loaders.py` at each snapshot plus its
`kagglehub.dataset_download` call sites).

### Prerequisites

To reproduce the attempt you need: this repository with the four anchor
objects present (`git cat-file -e` for each commit in `anchors.json`), `uv`, a
Python interpreter and no network. A `git clone --local` of a repository that
has the objects satisfies this, as does a clone that also fetches the two
branches containing `74962f7` and `d7937e1`; a **network clone of this branch
alone does not**, because those two commits are reachable only from
remote-tracking refs that upload-pack does not advertise. The live containment
lines of `attempt/01_anchor_resolution.log` additionally require
`refs/heads/main` containing `8028c51`/`ae25832`,
`refs/remotes/origin/update_pymc` containing `d7937e1` and
`refs/remotes/origin/stocks_use_case` containing `74962f7`; where a recorded
ref is absent (or re-created with a different value, as a clone does), the
harness says so in that log line instead of changing the stable record. If an
anchor object itself is missing the harness stops with a message naming the
ref rather than writing a partial bundle
(`test_missing_anchor_object_stops_with_a_named_prerequisite`).
`--freeze-manifest` is the one in-repo write and takes its `base_sha` from the
first resolvable of `vangja_loop_20261018`, `origin/vangja_loop_20261018`,
`main`, `origin/main`, `HEAD`.

## Re-audit reseal (test-forced, one citation path)

`attempt_reproduction.py` is a `*.py` file under `fixed_case_studies/`, so it
belongs to the WS-I-011 negative search space pinned by
`tests/test_reaudit_findings.py:383-423`. Adding it reds that pre-existing test
until the re-audit bundle cites it, exactly as T-026 and T-027 did for their new
study modules (D-038, D-039). T-028 resealed the five re-audit files with
`run_audit.py --manifest-only`: the `CITATIONS` tuple and `CITATIONS.json` gain
the one path, the reseal note names T-028, and `MANIFEST.json`, `manifest.json`
and `SHA256SUMS` are recomputed. Nothing else moved: `audited_sha` stays
`fd66d72a655124433441bc83dc31662ce3a2307b`, `FINDING_STATUS.json` is
byte-identical, and `run_audit.py --check` replays the row commands and reports
0 differences at the citation-refresh commit whose tree contains these final
harness bytes (the exact observed output is quoted in `PROVENANCE.md` section 7
once that commit is frozen; an earlier attempted citation refresh printed
`0 difference(s) at be578ce69775b3dda50de4ffc7152ead5239c1d7`). The bundle's own text deliberately contains none of the
three grep alternatives WS-H-001 searches for (the row's exact command is in
`fixed_case_studies/reaudit/run_audit.py:575-590`);
`tests/test_historical_provenance.py::test_reaudit_reseal_is_evidence_preserving`
scans `fixed_case_studies/` outside `fixed_case_studies/reaudit/` and reds if
any of them reappears, so a future edit cannot silently stale the row again.
The citation is the only textual reference to this bundle outside the tests; it
is not an import. This bundle's own manifest is frozen at the content commit,
so the reseal commit changes no file recorded here. The reseal is authorized by
**D-040** (recorded 2026-12-13T23:29:58Z), which names exactly this one-path
change; at the PR head it adds 1 citation path and changes 0 of the 211
pre-existing cited digests (212 after the addition).

## Non-claims

- no bit-for-bit reproduction: no historical seed or installable environment was recovered and the historical scoring frame is left open, and no historical metric was recomputed from data (the only derived historical statistics are the min/median/max of the committed mape column and the row/model counts, quoted as descriptive properties of that committed column and compared to nothing)
- the anchor commit is where a historical number is committed, not a commit evidenced to have generated each row: the committed smart-home CSVs have no commit, seed, timestamp or environment column (the column list is in attempt/14_comparison_parse.log), so no historical row can be tied to a run, and 'produced' in this record means 'the tree at this commit contains the committed output'
- no accuracy, calibration or covariance claim: the historical values are quotable only as frozen quotes from their commit
- no cross-definition delta: the historical metrics are per-series MSE/RMSE/MAE/MAPE over the historical test window on the frame the historical runner scores (its own case-study metric call; the metric function, its commit and its blob sha256 are in comparison.csv's definition columns), the current primary metric is Relative MAE vs persistence, and no subtraction, ratio or ranking across the two can be computed from these artifacts; a cross-definition delta would need ONE metric applied to both models on the same unit set, which this task does not do; the historical classical table does contain persistence-type baselines (seasonal naive and rolling/global means), so a model-to-naive ratio is constructible within that one table, but none is computed here and it would be 4 appliance series (no Boston context as a target), one split from 2016-04-01 to the 2016-12-16 data end (it forecasts the whole test window, horizon = len(test_y); the 365-day request and its truncation belong to the sweep runner, `case_studies/smart_home/run.py` at `8028c5108d926c58ec4e9b29f72842f2b9d8d095` (blob sha256 `1ffbccb5c8a27d7b2e87f24d30490d192ed0d52b18522432d127dc578632259d`, predict(horizon=365) at line 191), not to this table), no epsilon-based unit exclusion (the current rule excludes persistence-MAE values below 1e-3), and the committed classical_summary.csv is a per-model mean rather than a per-unit median, so it must not be paired with PROGRESS.md or the frozen study
- no historical row is a selection-free estimate: every row is a fit-then-forecast evaluation, and the best configuration for each series is chosen on the same window that scores it (fixed_case_studies/reaudit/FINDING_STATUS.md:22 WS-M-004, evidence in fixed_case_studies/reaudit/evidence/WS-M-004.txt), which is why no historical value is quoted as a performance result
- the historical smart-home sweep is not a selection input for the frozen study: no study or selection path reads its CSVs into a computation (the re-audit's recorded pre-fix probe runs 'git show <commit>:<path> | head' on them and quotes the output in its evidence/, nothing imports this harness, and the only other reader is a documentation notebook, docs/source/notebooks/01_case_study_smart_home.ipynb:1999-2001, which reads the committed CSV to print a per-series minimum table under a 'best Vangja model vs Prophet' heading; no frozen config, runner or selection path consumes it), the frozen smart-home configuration has no reference to the historical tree, the sweep's rows are 5 series labelled by the 2013/2014/2015 context start and score one 2016-04-01 split on the dates up to the data end (the requested 365-day horizon is truncated), whereas the frozen study has 4 appliance targets, never the Boston context as a target, one 260-day primary horizon plus two 2016 rolling origins; the sweep is pre-audit historical evidence only, not the frozen study's selection evidence, and the evidence D-009 supersedes is the T-008 development artifacts rather than this sweep
- the historical trees' import probes succeed (the public API imports under the frozen interpreter) but that is not fit viability: the historical requires-python excludes this interpreter, the dependency pins conflict, and no historical fit was attempted
- P0-6 (both studies from one commit), P0-15 and P0-17 remain partial and this record does not re-score readiness; READINESS_AUDIT's committed P0-1 row still reads 'no PROVENANCE.md exists' and is stale until a human updates it, so no readiness verdict follows from closing P0-1
- no transcription check: this record does not verify how any draft or published table transcribed the historical values; it records where the committed files are and what columns they contain
- the release 0.2.4 PyPI artifact was not fetched or verified; only the local tag object was resolved
