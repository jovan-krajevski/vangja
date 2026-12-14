# Provenance — which exact code produced these numbers

This file is the P0-1 deliverable (`Vangja-project/REVIEW/PLAN.md`, the
read-only audit archive; it is gitignored and absent from a clone):
one frozen commit per dataset, the closest recoverable environment and data,
a documented best-effort reproduction attempt, and every discrepancy listed
with an evidence pointer. It was produced by task **T-028** on branch
`work/T-028-p01-provenance` from base `846997b5c6ba4c9d37f4347a89b2f5a71c9e3a1d`.
In this record "produced" means "the tree at the named commit contains the
committed output"; it is not a claim that the commit generated each row (see
non-claim 2 in section 6).

The machine-readable sources are
`fixed_case_studies/historical_provenance/anchors.json`,
`comparison.csv`, `discrepancies.csv`, `attempt/*.log`, `MANIFEST.json` and
`SHA256SUMS`; `fixed_case_studies/historical_provenance/README.md` explains
how to re-run the attempt. Exact bit-for-bit reproduction is **not** claimed
and is **not** a gate: the historical seeds are missing, PyMC was unpinned,
market data is revised and the branches drifted (the plan's own
rationale).

## 1. Historical anchors — the commits that contain the historical code and its committed outputs

Each anchor is resolved with `git rev-parse '<ref>^{commit}'`, checked with
`git cat-file -e`, and dated with `git log -1`; `tests/test_historical_provenance.py`
repeats the resolution so a moved tag or a missing object reds. The full
`git for-each-ref --contains` lists are in `attempt/01_anchor_resolution.log`;
this table records the classification observed in the authoring checkout and
one canonical ref per kind. That classification is a **frozen record**, not a
value re-derived on every run: a clone has no `refs/heads/main` and need not
carry `refs/remotes/origin/stocks_use_case`, so the live enumeration is
environment-dependent and lives only in the log. The refs that would reproduce
it are named per anchor in `anchors.json` (`reproduce_requires`), and the test
pins the log line that recorded the live observation.

| anchor | dataset | ref used | resolved commit | resolve command | containment | what it produced |
|---|---|---|---|---|---|---|
| H1 smart-home sweep | smart_home | `main@8028c51` | `8028c5108d926c58ec4e9b29f72842f2b9d8d095` | `git rev-parse '8028c51^{commit}'` | local `refs/heads/main` | the historical smart-home hyperparameter sweep (metrics.csv) and the classical baselines (results_classical/) |
| H2 stocks case study | stocks | `stocks_use_case@74962f7` | `74962f7dde52e403770cb25a6d4f7101c539b288` | `git rev-parse '74962f7^{commit}'` | remote-tracking `refs/remotes/origin/stocks_use_case` only | the stocks_use_case tip: the stocks case-study runners and the renamed smart-home runner |
| H3 released version | release | `release 0.2.4` | `ae258329ace5a4d5fb8295961587ca6bfc56a5e5` | `git rev-parse '0.2.4^{commit}'` | local `refs/heads/main` | the source tree of the released version (lightweight tag) |
| H4 smart-home evidence | smart_home | `smart-home evidence@d7937e1` | `d7937e1c393808ecc219bab8eddbf593c4747c8b` | `git rev-parse 'd7937e1^{commit}'` | remote-tracking `refs/remotes/origin/update_pymc` only | the commit named at fixed_case_studies/smart_home/best_hyperparams.md:12 as the provenance of the hyperparameter selection evidence |

Where each anchor's output lives today. Every row carries the resolved
commit and the sha256 of the blob at that commit (`git cat-file blob`); no
value is copied from a working tree.

| anchor | commit | committed path at that commit | blob sha256 | bytes | data rows |
|---|---|---|---|---|---|
| H1 smart-home sweep | `8028c5108d926c58ec4e9b29f72842f2b9d8d095` | `case_studies/smart_home/metrics.csv` | `f473f23080ec73005c7d18eaa8b5382e7d117c3f9a41d4707571fd6989d790ae` | 2145701 | 12960 |
| H1 smart-home sweep | `8028c5108d926c58ec4e9b29f72842f2b9d8d095` | `case_studies/smart_home/results_classical/classical_summary.csv` | `64b3c0897cbfbf82be51ef5f064db80889e0221963a68adde7ca10e38f8319cb` | 1606 | 17 |
| H1 smart-home sweep | `8028c5108d926c58ec4e9b29f72842f2b9d8d095` | `case_studies/smart_home/run.py` | `1ffbccb5c8a27d7b2e87f24d30490d192ed0d52b18522432d127dc578632259d` | 7320 | - |
| H2 stocks case study | `74962f7dde52e403770cb25a6d4f7101c539b288` | `case_studies/stocks/run_vangja.py` | `109911a559681b66bba4d41b1cfa63d39005020332b4865fdbae502934960a85` | 16442 | - |
| H2 stocks case study | `74962f7dde52e403770cb25a6d4f7101c539b288` | `case_studies/smart_home/run_vangja.py` | `eacf97c4d530677347804de0a03fd0d4cc10430ab06965442907c55a9e7eab77` | 7390 | - |
| H2 stocks case study | `74962f7dde52e403770cb25a6d4f7101c539b288` | `case_studies/smart_home/metrics.csv` | `f473f23080ec73005c7d18eaa8b5382e7d117c3f9a41d4707571fd6989d790ae` | 2145701 | 12960 |
| H3 released version | `ae258329ace5a4d5fb8295961587ca6bfc56a5e5` | `pyproject.toml` | `d49f3d007f7f4d41c2c8b92b89f4d91a83de81a01dcf26901558e7b07371b734` | 1557 | - |
| H4 smart-home evidence | `d7937e1c393808ecc219bab8eddbf593c4747c8b` | `fixed_case_studies/smart_home/config.py` | `e1ba46b75e3300e2fa310f89be1b51ba5a5cae098ead9b406a77a828f2ccfa61` | 6964 | - |
| H4 smart-home evidence | `d7937e1c393808ecc219bab8eddbf593c4747c8b` | `fixed_case_studies/smart_home/data_sha256.json` | `11862aff3898a2908ed188fd22a2075b09918cf8118997581b77cf9e079493c4` | 373 | - |

Notes on the four anchors:

- **H1 smart-home sweep** — the pre-audit-fix main snapshot used as the historical baseline in fixed_case_studies/reaudit/README.md:99-110; reachable from local main as well as update_pymc and vangja_loop_20261018.
- **H2 stocks case study** — reachable only from refs/remotes/origin/stocks_use_case; no result payload for the stocks study is committed at this commit (git ls-tree finds only scripts), so the stocks numbers are not recoverable from git.
- **H3 released version** — the tag resolves to a commit; the sdist/wheel published on PyPI is a separate build that is not in git and was NOT fetched. Offline verification is impossible; the human command that would verify it is: python -m pip download --no-deps --no-binary :all: vangja==0.2.4 -d <DIR> and compare the sha256 of the downloaded file with urls[].digests.sha256 from https://pypi.org/pypi/vangja/0.2.4/json (network required).
- **H4 smart-home evidence** — the selection evidence itself (results_hyperparams/*) is not committed at this commit; d7937e1 is the code/environment anchor, not the commit that froze the selected values (results_hyperparams/* is absent here; the selection is frozen separately in fixed_case_studies/smart_home/best_hyperparams.md).

H2's committed smart-home CSV is byte-identical to H1's (same blob sha256);
H2's stocks result payload was never committed, so no stocks number is
recoverable from git. H3's tag is lightweight and resolves to a source tree;
the published PyPI artifact is a separate build and is recorded as
**unverifiable offline**, with the human command quoted in the note above.
H4 is the code/environment anchor of the selection evidence, not the commit
that froze the selected values: `results_hyperparams/*` is absent there, and
the selection is frozen separately
(`fixed_case_studies/smart_home/best_hyperparams.md:12`).

## 2. Current-number anchors — the code that produced the current numbers

Every sha256 below is recomputed from the file at this head by
`attempt_reproduction.py` and re-checked by the test.

| anchor | path | sha256 | recorded head / facts | binding |
|---|---|---|---|---|
| confirmation bundle | `fixed_case_studies/confirmation/MANIFEST.json` | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` | run commit `a08c513604a58c5d59ed8465bc7338d0c3593bf0`; 96/96 cells; 11421 units per config | `progress_md` binding at `fixed_case_studies/confirmation/MANIFEST.json` |
| dashboard | `PROGRESS.md` | `fec5cdca8f2f600e4164d5bc338701575aa6d129cd97ae138e0f1fe729e29f3b` | generated `2026-12-08T06:43:02` by `fixed_case_studies/leaderboard.py`, run commit `a08c513604a58c5d59ed8465bc7338d0c3593bf0` | regenerating it is a reseal: the confirmation MANIFEST binds this exact sha256 as `progress_md` |
| section11 bundle | `fixed_case_studies/section11/MANIFEST.json` | `c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc` | code head `00603204664bbc5be7cb43b9f93593cfac8a559d` | bundle manifest; own `SHA256SUMS` |
| section11 smart-home bundle | `fixed_case_studies/section11_smart_home/MANIFEST.json` | `a4134ece9292c981933cde21ac5848ada4e02891a2d25d669d66f2ba45b480df` | code head `0e516c4ae041a5bc66eb7217816e866b732cc8d5` | bundle manifest; own `SHA256SUMS` |
| map-multistart bundle | `fixed_case_studies/map_multistart/MANIFEST.json` | `64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3` | code head `58b20c8504718ff52a47ac02840fd7b57356846f` | bundle manifest; own `SHA256SUMS` |
| prior-selection bundle | `fixed_case_studies/prior_selection/MANIFEST.json` | `45c5beea494bd42f7454b9404997c1062fdfa7c6a3be8d0213bfdabe8c9d4a58` | run commit `8fe0a6d301faf5c85ab66666db0b6b44f7bdd83a`, generated `2026-12-06T18:39:18.456175` | bundle manifest; own `SHA256SUMS` |
| dependency lock | `uv.lock` | `5b314d926a7173c5ee7fd7c36f472595e55590088fe883997fe3beb95ae179b4` | the authoritative environment pins (`uv.lock`) | every frozen-env rehearsal uses `--frozen` |
| frozen environment | `fixed_case_studies/jss_paper/environment.json` | `e89da1f05c30025258f334d0e11fe4897ca57779ce9496c3a200a8b702d92df8` | CPython 3.14.7; pymc 6.4.0; pymc-extras 0.17.0; blackjax absent | generated by `build.py --snapshot-env` |
| current primary metric | `src/vangja/utils.py` | `716c10b092162faff8c67afb096493c05ab0f840da369dd2ebcf670dfbc3948e` | `relative_mae` at `src/vangja/utils.py:325`; `persistence_forecast` at `src/vangja/utils.py:383` | the metric definition used by every current aggregate |
| denominator rule | `fixed_case_studies/common.py` | `282379cce2ec6e5fa0285ee8af08675c869acb0f369935d41a8243ade3d8c72f` | `REL_MAE_EPSILON = 1e-3` at `fixed_case_studies/common.py:46` | protocol constant |
| frozen smart-home config | `fixed_case_studies/smart_home/config.py` | `6a51e7b1740bd760dc8102809ff7b73c66adee236376770828d8412b2f26f11e` | `CONFIGS['main']` at `fixed_case_studies/smart_home/config.py:74-91` | read by the comparison, never hand-typed |
| smart-home runner | `fixed_case_studies/smart_home/runner.py` | `2b69fcef777413480ad48173d64002d116fcf373be594cdb1a12e32006bbb1ad` | `build_target_model` at `fixed_case_studies/smart_home/runner.py:126`; scaler literal at `fixed_case_studies/smart_home/runner.py:168` | the scaler is read from this source by the harness |

The smart-home split constants are `TEMP_START` at
`fixed_case_studies/smart_home/config.py:35`, `PRIMARY_TRAIN_CUTOFF` at
`fixed_case_studies/smart_home/config.py:39` and `HORIZON_DAYS` at
`fixed_case_studies/smart_home/config.py:45`.

## 3. The reproduction attempt

The attempt is `fixed_case_studies/historical_provenance/attempt_reproduction.py`.
It ran offline (no network: `UV_OFFLINE=1`, `PIP_NO_INDEX=1` and the
unroutable proxy `http://127.0.0.1:9` in every probe's subprocess environment;
the local-only git commands are given `GIT_OPTIONAL_LOCKS=0` and no proxy),
materialised each tree with `git archive <sha> | tar -x` (never
`git worktree add`, which writes under `.git/`), and wrote `anchors.json`,
`comparison.csv`, `discrepancies.csv` and 15 per-probe logs into a temporary
directory outside the repository. No fit, no sweep, no data fetch, no GPU and
no HPC job was run; the harness refuses `--out` inside the repository.

| probe | command (abridged) | exit | observed | log | log sha256 |
|---|---|---|---|---|---|
| frozen environment | `python -VV`, `importlib.metadata.version` | 0 | CPython 3.14.7; uv 0.12.12; pymc 6.4.0; pymc-extras 0.17.0; blackjax absent | `attempt/00_frozen_environment.log` | `50cd4e14e13c915a8f31a8e939162914d0fba25f51815c6988046392487528bf` |
| anchor resolution | `git rev-parse`, `git cat-file`, `git for-each-ref --contains`, `git archive \| tar -x` | 0 | 4/4 anchors resolve; in the authoring checkout 74962f7 and d7937e1 are remote-tracking only (the recorded classification); all trees materialise | `attempt/01_anchor_resolution.log` | `820a149cf3e08ef07725fb22f2e8f13a3b3924bc76031ac2b6075d3998b9b9c7` |
| smart-home environment | parse `pyproject.toml`, compare with the frozen environment | 0 | `requires-python >=3.12,<3.14` excludes CPython 3.14.7; pins `pymc-extras==0.7.0`, `blackjax==1.3` | `attempt/02_env_smart-home-main-8028c51.log` | `f0ebc02ec696b975de17c6b34250f734fd00cec983e85da71e493c2ec7361365` |
| smart-home install | `uv venv --offline`; `uv pip install --offline --no-index [--no-deps]` | 0/1/1 | venv created; both installs fail (no offline package; `setuptools>=80.10` unavailable) | `attempt/03_install_smart-home-main-8028c51.log` | `34f075258c136bfc2e8a9d7136789b20b090514411c5d35b79e9367e31fb3b47` |
| smart-home import | `PYTHONPATH=<tree>/src python -c '<public API>'` | 0 | succeeds: the historical public API imports under the frozen interpreter; no model is constructed | `attempt/04_import_smart-home-main-8028c51.log` | `26c8cf59d40145fe23d968eb3649087a8fbd136f7a5e1464a2f2c0f21c8d8cf2` |
| smart-home entry point | the H1 runner, timeout 120 s | 1 | dies at data access: `requests.exceptions.ProxyError` on `api.kaggle.com` in the authoring environment; no fit starts. The failure mode depends on the interpreter's installed extras (a leaner environment dies at import), so the stable evidence for the unconditionally networked loaders is the committed loader source in section 1, not this transcript | `attempt/05_entrypoint_smart-home-main-8028c51.log` | `6f84483c9bdf58a32ff1bfbbe90715eb24b9bb3d0ddb827d1b63e4be0b01e613` |
| stocks environment | parse `pyproject.toml`, compare with the frozen environment | 0 | same historical pins as H1 | `attempt/06_env_stocks-74962f7.log` | `4d46e7139a4e7fb6fcd2583ee07f6f279094cfce34a77b9ca7bde76cbb59cefe` |
| stocks install | `uv venv --offline`; `uv pip install --offline --no-index [--no-deps]` | 0/1/1 | venv created; both installs fail | `attempt/07_install_stocks-74962f7.log` | `771fb5722fa915fdd9b437b17157bbd1555e4c83f6a405455a392c98fce2c4c9` |
| stocks import | `PYTHONPATH=<tree>/src python -c '<public API>'` | 0 | succeeds; no model is constructed | `attempt/08_import_stocks-74962f7.log` | `524c9b4348a0e5020e08a3e266ef22336f02f3ecda0062dc1afed0156906021e` |
| stocks entry point | the renamed H2 runner, timeout 120 s | 1 | dies at data access in the authoring environment; the entry-point path changed between H1 and H2 (stable evidence: `tree_inventory` in `anchors.json`) | `attempt/09_entrypoint_stocks-74962f7.log` | `5842c6b9538aa9a91c10eb7b25613512a080892a8a91d9df897d5ea5e4c9ceb9` |
| evidence environment | parse `pyproject.toml`, compare with the frozen environment | 0 | `requires-python >=3.12`; `pymc[nutpie]~=6.2`, `pymc-extras~=0.14.0`, `blackjax~=1.6.2` | `attempt/10_env_smart-home-evidence-d7937e1.log` | `7ec3e549f2f13150827725b441d318605a3adc508d5aafb3c897cb22ebec6bfa` |
| evidence install | `uv venv --offline`; `uv pip install --offline --no-index [--no-deps]` | 0/1/1 | venv created; both installs fail | `attempt/11_install_smart-home-evidence-d7937e1.log` | `e2bba8439821830c23c749f05d1c21e5b54987f9cda3599c74011af0d482ff6d` |
| evidence import | `PYTHONPATH=<tree>/src python -c '<public API>'` | 0 | succeeds; no model is constructed | `attempt/12_import_smart-home-evidence-d7937e1.log` | `1fbc68cb956e2a712911774a8390b9fa683ecedf7d11883bbd3d676385e8eb53` |
| local data | compare the tracked data manifests with the machine-local payloads | 0 | HEAD and H4 record identical sha256 for the three derived data files; the payloads are not in git; a machine-local copy matches. Machine-local by design: this log is not part of the re-derived stable set, and the object-based facts are in `anchors.json` (`data_manifest`, `tree_inventory`) | `attempt/13_local_data_availability.log` | `35f63cc156f98d6ce086d1f7cbfe5944c7a55d64e46f9a2fd5f9fc4054af6c9b` |
| comparison | parse the H1 committed CSVs from `git cat-file blob` | 0 | columns, strata, the match set and the nearest row are recorded; no historical metric value is copied as a result (the mape row quotes only the committed column's min/median/max, compared to nothing) | `attempt/14_comparison_parse.log` | `775a4972d5badb9e6e96d00eb2d38ed72630ee3f76f295c2ab6a2b90568a6953` |

**Observed deviation from the brief's expectation, recorded not forced.** The
import probe was expected to fail with an API-drift exception; it succeeds for
all three trees. The block is install-time and data-access, not import-time.
No model is constructed and no fit is attempted, so an import success is not
evidence that a historical fit would run under the frozen environment.

Two runs into separate temporary directories of equal path length produced
byte-identical `anchors.json`, `comparison.csv` and `discrepancies.csv`; the
logs contain no clock and are normalised (`<OUT>`, `<REPO>`, `<HOME>`, and uv's
resolution time as `<DURATION>`). `--check` is green at this head and exits
non-zero naming the file when one committed byte of a stable output is
tampered with.

The `--out` path is an input, not a normalised token: uv wraps its build-error
line before the harness replaces the `<OUT>` prefix, so a short `--out` can
re-wrap `attempt/03` (and `attempt/07`). D01/D02 cite `attempt/03`'s sha256, so
such a run yields a different `discrepancies.csv` and `--check` names it. The
committed bytes are pinned by `MANIFEST.json`/`SHA256SUMS`; `--check` itself
derives into a fixed-prefix `tempfile.mkdtemp` directory, so it is stable at
this head.

**Stability, stated precisely.** The three stable outputs are derived from git
objects (the anchor commits and the committed files at HEAD), not from the
live ref graph or from machine-local data, so `--check` is green in any
checkout that has the four anchor objects and the frozen interpreter (a
`git clone --local` of a repository that has them satisfies both). What is *not* portable, and is therefore not in a stable file:

- the live `git for-each-ref --contains` enumeration (a clone has no
  `refs/heads/main` and re-creates `origin/*` from the source's local
  branches), recorded in `attempt/01_anchor_resolution.log` only;
- the machine-local data payload observation (`other_worktree=...`), recorded
  in `attempt/13_local_data_availability.log` only;
- the exact failure of the historical entry-point probes
  (`attempt/05`, `attempt/09`): it depends on which extras the interpreter has
  installed (the authoring environment reached the HTTP call; a leaner one
  dies at import). The stable evidence for the same claims is the committed
  loader source (`network_loaders` in `anchors.json`: the blob sha256 of
  `src/vangja/datasets/loaders.py` and its two `kagglehub.dataset_download`
  call sites, i.e. an unconditional network call with no offline path found)
  and `tree_inventory`;
- the interpreter version in the pinned install logs: `uv venv --offline`
  records `Using CPython 3.14.7`. It is not
  normalised, so `--check` is green for the frozen interpreter only; another
  interpreter changes `attempt/03`/`attempt/07` and therefore D01/D02.

The entry-point and local-data logs (`attempt/05`, `attempt/09`,
`attempt/13`) are the attempt's transcript, not re-derived outputs: their
committed sha256 describes the machine they were produced on, re-deriving them
elsewhere is expected to change them, and no stable row cites them, so
`--check` never compares them. The install/environment logs that `--check`
does pin indirectly (D01-D03 cite `attempt/03`, `attempt/02`) carry neither a
clock nor the ref graph, and uv's resolution duration is normalised to
`<DURATION>` in every log. But the interpreter version and the `<OUT>` path
length are **not** normalised: `uv venv` records `Using CPython 3.14.7`, and uv
wraps its build-error line before the
harness replaces the `<OUT>` prefix. A different interpreter or a short `--out`
therefore changes `attempt/03`/`attempt/07`, and hence D01/D02 and
`discrepancies.csv`. `--check` uses a fixed-prefix temporary directory and is
green for the frozen interpreter (uv.lock); it does not promise that an
arbitrary `--out` re-derives the committed bytes, which is why the committed
logs are pinned by sha256 in `MANIFEST.json`/`SHA256SUMS`.

## 4. Discrepancies

Every row below is a row of `discrepancies.csv`; the evidence sha256 is the
sha256 of the named file and is also recorded in `MANIFEST.json` and
`SHA256SUMS`. No row asserts a scientific result.

| id | category | expected | observed | evidence | consequence |
|---|---|---|---|---|---|
| D01 | environment | the historical package installs into the frozen environment | pyproject.toml at 8028c51 declares requires-python '>=3.12,<3.14'; fixed_case_studies/jss_paper/environment.json records CPython 3.14.7, which the requirement excludes. uv venv --offline succeeds; both offline install attempts fail (runtime pins unresolvable, then build-system setuptools unavailable) | `attempt/03_install_smart-home-main-8028c51.log` sha256 `34f075258c136bfc2e8a9d7136789b20b090514411c5d35b79e9367e31fb3b47` | no historical model can be fitted inside the frozen environment; a separate interpreter below 3.14 would be required |
| D02 | dependency | pymc-extras 0.7.0 (historical pin) is available | historical pin pymc-extras==0.7.0; the frozen environment installs pymc-extras 0.17.0 (environment.json sha256 recorded in anchors.json) and the offline index serves no package at all: 'Because pymc-extras was not found in the provided package locations and vangja==0.2.4 depends on pymc-extras==0.7.0 ... your requirements are unsatisfiable' | `attempt/03_install_smart-home-main-8028c51.log` sha256 `34f075258c136bfc2e8a9d7136789b20b090514411c5d35b79e9367e31fb3b47` | the historical dependency set cannot be reconstructed offline; the old and current pymc-extras APIs are not interchangeable |
| D03 | dependency | blackjax 1.3 (historical pin) is available | historical pin blackjax==1.3; the frozen environment records blackjax installed=false and in_lock=false, and the current package rejects nuts_sampler='blackjax' (AGENTS.md 'Vangja/PyMC gotchas') | `attempt/02_env_smart-home-main-8028c51.log` sha256 `f0ebc02ec696b975de17c6b34250f734fd00cec983e85da71e493c2ec7361365` | the historical NUTS backend cannot be reconstructed; the frozen study uses nutpie on CPU |
| D04 | data | the historical entry point can load data offline | the H1 loaders make an unconditional network call: src/vangja/datasets/loaders.py at 8028c51 calls kagglehub.dataset_download in load_kaggle_temperature and load_smart_home_readings (anchors.json network_loaders, with the blob sha256), and no offline path was found (the warm kagglehub cache still hit the version API). The timeboxed entry-point probe dies before any model is built; the transcript attempt/05 records the authoring environment's requests.exceptions.ProxyError on api.kaggle.com, and its exact failure depends on which extras the interpreter has installed | `anchors.json` sha256 `40eddb63bf84c14c92a8bb5e72224e6ed414f9b36ab35167d02704f9456916be` | no historical cell can be recomputed offline through the historical loaders; no data was fetched |
| D05 | api | the smart-home entry point path is stable across the snapshots | the H1 smart-home entry point is run.py; H2 renames it (git diff R098) to run_vangja.py and adds the stocks runners. anchors.json tree_inventory records run.py 1 entry at H1 and 0 at H2, and run_vangja.py 0 at H1 and 1 at H2; the H2 entry-point transcript (attempt/09) again dies before any model is built | `anchors.json` sha256 `40eddb63bf84c14c92a8bb5e72224e6ed414f9b36ab35167d02704f9456916be` | a reproduction command must name the entry point per snapshot; the scripts are not drop-in interchangeable |
| D06 | metric | the historical numbers share the current primary metric | historical columns mse, rmse, mae, mape are per-series sklearn errors (src/vangja/utils.py at 8028c51); the current primary metric is Relative MAE vs persistence, a ratio aggregated by median across target x origin units with REL_MAE_EPSILON=1e-3 | `comparison.csv` sha256 `3fb4d406708a07eb92b00433276235caf1ae9ed8a943f30ac3c8b8d45a43b352` | no delta, ratio, ranking or 'improvement' between the two definitions can be computed from these artifacts (a cross-definition delta would need ONE metric applied to both models on the same unit set, which this task does not do); historical values are frozen quotes only |
| D07 | data | the historical units match the frozen smart-home units | historical rows cover 5 series including the Boston temperature context as a target, labelled by the 2013/2014/2015 context start, with one split scored on the 2016-04-01..2016-12-16 test dates (the requested 365-day horizon is truncated at the data end); the frozen study has 4 appliance targets, never the Boston context as a target, one primary split at 2016-04-01 plus two 2016 rolling origins | `comparison.csv` sha256 `3fb4d406708a07eb92b00433276235caf1ae9ed8a943f30ac3c8b8d45a43b352` | even under a common metric the units differ; no historical row is a frozen-study unit |
| D08 | branch | every anchor is reachable from a local branch | in the authoring checkout 74962f7 is contained only by refs/remotes/origin/stocks_use_case and d7937e1 only by refs/remotes/origin/update_pymc; 8028c51 is contained by local refs/heads/main. The live enumeration is attempt/01_anchor_resolution.log; anchors.json records the frozen classification and the refs that reproduce it | `anchors.json` sha256 `40eddb63bf84c14c92a8bb5e72224e6ed414f9b36ab35167d02704f9456916be` | a clone has no refs/heads/main and need not carry origin/stocks_use_case, so the live containment is not re-derivable in every checkout; the anchor objects and commit ids are, and the recorded classification is the authoring-checkout fact |
| D09 | release-artifact | the released 0.2.4 artifact is identifiable offline | tag 0.2.4 resolves to ae25832 (a source tree); the sdist/wheel published on PyPI is a separate build that is not in git and was not fetched. Human verification command: python -m pip download --no-deps --no-binary :all: vangja==0.2.4 -d <DIR>, then compare its sha256 with urls[].digests.sha256 from https://pypi.org/pypi/vangja/0.2.4/json (network required) | `anchors.json` sha256 `40eddb63bf84c14c92a8bb5e72224e6ed414f9b36ab35167d02704f9456916be` | PyPI provenance is recorded as unverifiable offline; do not claim the published artifact matches the tag |
| D10 | data | the historical selection evidence and stocks results are in git | the d7937e1 tree contains no results_hyperparams entry and the 74962f7 tree contains no stocks results entry (anchors.json tree_inventory records 0 entries for both); only scripts and the tracked data_sha256.json are committed. The tracked data manifest at HEAD and at d7937e1 record identical sha256 values for the three derived data files (anchors.json data_manifest), whose payloads are not in git | `anchors.json` sha256 `40eddb63bf84c14c92a8bb5e72224e6ed414f9b36ab35167d02704f9456916be` | the historical numbers cannot be recomputed from committed payloads; only the committed smart-home CSVs are quotable |

Category counts: environment=1, dependency=2, data=3, api=1, metric=1, branch=1, release-artifact=1.

## 5. Comparison with the current definition

`comparison.csv` maps the historical committed metric columns and the
nearest historical hyperparameter row to the current definition. The
verdicts are `definitional_mismatch` for the seven metric columns,
`not_comparable` for the evaluation stratum and the nearest row, and zero
`exact_match`; there is **no** delta, improvement or rank column. The
historical definition is "per-series sklearn errors over the historical test
window on the frame the historical runner scores"; the bundle does **not**
re-decide whether that frame was scaled — `attempt/14_comparison_parse.log`
records the parsed columns, the exact match filters and the nearest row, not a
scoring-frame check — so the question is left open, which is one more reason no
value is compared. MAPE is scale-free, but the
historical `mape` column itself runs from 0.150 to 11.695 (median 0.501) over
the 12,960 rows — a descriptive statistic of the committed column, not a
recomputed metric, and compared to nothing — i.e. per-observation ratios are
degenerate near zero and the aggregation and unit sets differ. The classical
rows additionally expose persistence-type baselines (seasonal naive, rolling
and global means), so a model-to-naive ratio is constructible inside that
historical table; none is computed here, and it would be 4 appliance series
(no Boston context as a target), one split from 2016-04-01 to the 2016-12-16
data end (it forecasts the whole test window, horizon = len(test_y); the
365-day request and its truncation belong to the sweep runner, recorded in
the non-claims below, not to this table), no epsilon-based unit
exclusion, and the committed `classical_summary.csv` is a per-model mean
rather than a per-unit median, so it must not be paired with PROGRESS.md or
the frozen study.

The frozen `CONFIGS['main']` fields the match compares — `tune_method`,
`tune_loss_factor`, `shrinkage_strength`, `uniform_constant`, `hierarchical`,
`intercept_sd`, `beta_sd` and the runner's scaler literal — are read from
`fixed_case_studies/smart_home/config.py:74-91` and `runner.py` at run time
(never typed); the two order/context facts below are quoted from
`config.py:90` and `runner.py:33`, because the historical CSV has no column
for them.
The historical facts below come from the H1 metrics file at commit
`8028c5108d926c58ec4e9b29f72842f2b9d8d095` (blob sha256
`f473f23080ec73005c7d18eaa8b5382e7d117c3f9a41d4707571fd6989d790ae`). The
nearest historical row is selected by matching `tune_method`, the
`tune_loss_factor`/`loss_factor` column, `shrinkage_strength`,
`uniform_constant`, `hierarchical`, `intercept_sd` and the runner's scaler
literal, then taking the nearest `beta_sd` grid value and the earliest
temperature-context start with the first appliance series. The compared
field is **`beta_sd` 0.5 (historical grid nearest) vs 0.25 (frozen main
configuration)**, read as the **target seasonality prior** — an assumption,
since the historical runner's source is read from the git object. That field
is not the only configuration difference: the historical runner's target
weekly Fourier order is 3 vs the frozen 2, and its separate *context* prior is
`beta_sd` 1.5 vs the frozen 1.0
(`fixed_case_studies/smart_home/runner.py:33`,
`fixed_case_studies/smart_home/config.py:90`); the row is nearest on the
compared field, not a full-configuration match. The match is retrospective
and cannot be a
selection input: 0.25 is not a grid point of the historical sweep
(`beta_sd` in {0.5, 1, 1.5}), no study or selection module under `src/` or
`fixed_case_studies/` reads the historical CSVs into a computation (this
provenance harness parses the committed blobs with `git cat-file blob` only to
record the columns and the nearest row, and nothing imports it; the only other
readers are the re-audit's recorded `git show ... | head` probe and a
pre-existing documentation notebook,
`docs/source/notebooks/01_case_study_smart_home.ipynb:1999-2001`, which loads
the committed CSV and prints a per-series minimum table under a "best Vangja
model vs Prophet" heading — a documentation illustration that no frozen
config, runner or selection path consumes), the frozen
smart-home config carries no reference to the historical tree, and the frozen
config is read from the file, never chosen here. Code-level non-use is what is
proven; whether a human consulted the sweep is not observable, and the sweep
is not a full factorial: `use_temp_df` and `hierarchical` are tied to
`shrinkage_strength` (the H1 `run.py` at `8028c5108d926c58ec4e9b29f72842f2b9d8d095`, `case_studies/smart_home/run.py` blob sha256 `1ffbccb5c8a27d7b2e87f24d30490d192ed0d52b18522432d127dc578632259d`, lines 92-112: `shs==0` runs only `without_temp_df`/`individual`, `shs!=0` only `with_temp_df`/`partial`),
so the committed sweep executes 2,592 of the 10,368 cells of the marginal
product and 288 of the 576 seven-field combinations; a retrospective field
match on that partial grid is no evidence of selection either way. The
historical numbers are still per-series `rmse`/`mae`/`mape` on the historical
runner's own scoring frame, not Relative MAE vs persistence, so no value
comparison is made. The evaluation stratum differs as well: the historical rows include
the Boston temperature context as a target and label the row by the
2013/2014/2015 context start, and they score one 2016-04-01 split over the
test dates up to the 2016-12-16 data end (the requested 365-day horizon is
truncated), while the frozen study has four appliance targets, never the
Boston context as a target, one primary 260-day split plus two 2016 rolling
origins (`fixed_case_studies/smart_home/config.py:39`,
`fixed_case_studies/smart_home/config.py:41-45`).

## 6. Non-claims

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

## 7. The test-forced re-audit reseal (one citation path)

Adding this bundle's harness under `fixed_case_studies/` grows the WS-I-011
negative search space: `tests/test_reaudit_findings.py:383-423` requires the
`WS-I-011` citation set to equal every `*.py` file under the two study roots
declared at `fixed_case_studies/reaudit/run_audit.py:75-77`, so the pre-existing
pin reds until the re-audit bundle cites the new file. T-028 therefore
performs the
established, test-forced reseal (D-038 for T-026, D-039 for T-027): the path
is added to the `CITATIONS` tuple in `fixed_case_studies/reaudit/run_audit.py`
and to `fixed_case_studies/reaudit/CITATIONS.json`, the reseal note names
T-028, and `uv run python fixed_case_studies/reaudit/run_audit.py
--manifest-only` rewrites `MANIFEST.json`, `manifest.json` and
`SHA256SUMS`. Five files change and the audit substance does not:
`audited_sha` stays `fd66d72a655124433441bc83dc31662ce3a2307b`,
`FINDING_STATUS.json` stays byte-identical (sha256
`0f4694ad77a16cb523817170ab9a44448a72e53fbbc31c08399496223875c006`),
`run_audit.py --check` reports `0 difference(s) at
8c3a5fe4f02c088271e52653f47527dc991cd507` (the observed output at the
citation-refresh commit whose tree carries these final harness bytes; every
later commit on this branch edits only this record, the bundle README,
MANIFEST.json or SHA256SUMS, none of which is in any citation set), and the
harness
contains none of the row's grep tokens (`perf_counter`, `timeit`, `elapsed`,
`import prophet`) nor any of WS-H-001's three grep alternatives, so the
recorded grep windows cannot move; the token scan is enforced by
`tests/test_historical_provenance.py`. The reseal is the one already-authorized deviation: **D-040** (recorded
2026-12-13T23:29:58Z, `agent:human`) authorises exactly this one-path change —
adding the harness to the WS-I-011 citation set, running
`run_audit.py --write`/`--manifest-only`, refreshing
`CITATIONS.json`/`MANIFEST.json`/`SHA256SUMS`, and documenting the reseal. The
scope verified at the PR head is 1 added citation path and 0 changed digests
among the 211 pre-existing cited paths (212 after the addition); because the
attempt-9 and attempt-11 review corrections changed the harness bytes, the
citation digest for that one added path was refreshed at
`8c3a5fe4f02c088271e52653f47527dc991cd507` (the other 64 `WS-I-011` digests
and every other citation group already matched the tree), and
`FINDING_STATUS.json` is byte-identical
and `run_audit.py --check` reports `0 difference(s) at
8c3a5fe4f02c088271e52653f47527dc991cd507` (the citation-refresh commit; later
commits edit only uncited files). No further decision is requested for this
reseal.

## 8. Re-run

Prerequisites: the four anchor objects must be present in the repository
(`git cat-file -e` for each resolved commit). A `git clone --local` of a
repository that has them, or a clone that also fetches the two branches which
contain `74962f7` and `d7937e1`, satisfies this; a *network* clone of this
branch alone does not, because those commits are reachable only from
remote-tracking refs that upload-pack does not advertise. Without them the
harness stops with a message naming the missing ref instead of writing a
partial record (`test_missing_anchor_object_stops_with_a_named_prerequisite`
reproduces the stop with an empty object directory). No network, no data
payload and no fit are needed for the rest of the attempt.

```bash
uv run python fixed_case_studies/historical_provenance/attempt_reproduction.py --out "$(mktemp -d)"
uv run python fixed_case_studies/historical_provenance/attempt_reproduction.py --check
uv run pytest tests/test_historical_provenance.py -q
```

`--check` re-derives the three stable outputs into a temporary directory and
compares them byte-for-byte with the committed ones; it is green in a fresh
clone at this head. The two environment-dependent log lines (live ref
enumeration, machine-local payload observation) are recorded, not compared —
see section 3.

## 9. Fixed point

The bundle's fixed point is
`fixed_case_studies/historical_provenance/MANIFEST.json` +
`fixed_case_studies/historical_provenance/SHA256SUMS`: the manifest covers
every bundle file except the fixed point itself, and `SHA256SUMS` covers
every file including the manifest and excluding itself. `sha256sum -c` is
green at this head.
