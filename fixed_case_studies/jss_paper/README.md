# `fixed_case_studies/jss_paper` — JSS benchmark tables and computational facts from committed artifacts

Task **T-027** (origin `PLAN:B-06`), the WORK half of B-06.

**B-06 is not complete.** `paper/**` is guard-denied outside the PAPER state
(`.pi/extensions/guards/protected.ts:69-78`), and the manuscript is local-only
and gitignored (`.gitignore:187`). This package writes nothing under `paper/`;
it emits the two JSS benchmark tables, a `vangja-claims/1` draft for every
printed table decimal, the computational-details block generated from the
frozen environment, and the named gap that remains.

The T-026 package (`fixed_case_studies/paper_tables/`) already re-derives the
main-manuscript tables from the sealed bundles. This package **imports** it
(`build.py` is the only import) and reuses its `INPUTS` registry,
`validate_inputs`, `parse_progress`, the two table builders, `render_table`,
`normalise_tokens`, the claim constructor and the writer helpers. It edits
nothing in that package.

## Commands

```bash
uv run python fixed_case_studies/jss_paper/build.py                 # write generated/
uv run python fixed_case_studies/jss_paper/build.py --check         # re-derive every value
uv run python fixed_case_studies/jss_paper/build.py --json          # inputs + counts
uv run python fixed_case_studies/jss_paper/build.py --snapshot-env  # refresh environment.json
uv run python fixed_case_studies/jss_paper/build.py --freeze-manifest
uv run pytest tests/test_jss_paper.py -q
```

`--check` rebuilds the T-026 cells from the committed artifacts in memory,
re-derives both JSS tables byte for byte, re-derives every claim field
(`value`, `artifact`, `manifest_sha`, `config`, `seed`, `text`, `paper`, `id`),
re-reads the installed distributions and the `uv.lock` sha256, and exits non-zero
naming the row on any mismatch. The outputs are byte-identical across two
builds into separate directories; no wall-clock, hostname or host path enters a
generated file.

## Table -> input -> bundle manifest -> Lane D ceiling -> PAPER handoff

`Lane D` is `fixed_case_studies/READINESS_AUDIT.md` §"Lane D — paper-evidence
source map". The ceilings are copied from the T-026 README (the same cells);
they are carried here, not invented.

| generated table | input artifact(s) | bundle `MANIFEST.json` sha256 | what the table cannot support (Lane D) | PAPER handoff |
|---|---|---|---|---|
| `generated/jss/table_jss_stocks_confirmation.tex` | `fixed_case_studies/confirmation/aggregate_by_config.csv` (values), `summary_by_config.csv`, `cells.csv`, `failures_by_cell.csv` (cross-checks) | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` | covariance preservation; seed stability (one seed per cell); clone re-fit of per-unit payloads; posterior-predictive calibration/CRPS/PIT/coverage; nominal-coverage intervals; like-for-like development vs confirmation; generalisation beyond the 2023–2024 panel; that the 37 missing tickers are genuinely unavailable; any use of the mean column; any claim that the selected model wins | use as the benchmark table; cite the artifact and bundle sha; do not re-type a decimal |
| `generated/jss/table_jss_smart_home_development.tex` | `PROGRESS.md` (the only committed smart-home aggregate) | `8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5` (`progress_md` binding) | precision beyond the printed 3 dp (no full-precision smart-home aggregate is committed); any generalisation (retrospective 2016, 12 units); seed variability (the report mean-collapses seeds); independent regeneration | use as development evidence only; keep the 3 dp ceiling and the integer percent share |

Both bundle shas are recomputed from the committed `MANIFEST.json` at run time,
not copied. The JSS tables are the T-026 table bodies (the same `Cell` objects
and field choices) with an explicit JSS provenance header; there is no second
field selection to drift. `render_table` is therefore not re-called: the body
already is its output, and re-rendering it from parsed LaTeX would add a second
chance to diverge.

## `generated/` contents

| output | role |
|---|---|
| `jss/table_jss_stocks_confirmation.tex` | 15-row confirmation benchmark (4 pre-registered configurations + 11 classical baselines), 30 printed decimals |
| `jss/table_jss_smart_home_development.tex` | 20-row retrospective smart-home benchmark, 20 printed decimals |
| `claims_draft_jss.json` | `vangja-claims/1`, 50 claims, every entry `paper:"jss"`, id prefixed `jss:`, artifact + recomputed bundle manifest sha256; `seed` is `null` for aggregates with the frozen seed rule cited in `text` |
| `jss/computational_details.tex` | the LaTeX paragraph, generated from `environment.json`; nine versions, the `uv.lock` sha256, seed 42, the confirmation seed rule, BlackJAX absent, no timing number |
| `computational_details.json` | the same facts in machine-readable form, including the `pyproject.toml` pins and the installed-vs-lock split |
| `gaps.csv` | the `jss/timing` row and its two PAPER resolutions |

The 50 claims are one per printed table decimal (30 + 20). The computational
details' version strings are three-component versions (`6.4.0`, …), which
`paper/claims_check.py`'s decimal scanner deliberately does not match; they are
environment facts sealed by `environment.json`'s sha256, not result decimals.
The confirmation seed rule contains no decimal. If PAPER prints a two-part pin
such as `~=6.4`, it must add that decimal to `CLAIMS.json:ignore` or extend the
scanner; this package does not print pins in the `.tex` for that reason.

## `environment.json` — generated, never typed

`--snapshot-env` reads, at run time:

- `platform.python_version()` and the implementation;
- `importlib.metadata.version` for PyMC, PyTensor, ArviZ, NumPy, pandas,
  pymc-extras, JAX, nutpie and NumPyro;
- the frozen `uv.lock` (TOML) for each package's lock version, and its sha256;
- `pyproject.toml` (`requires-python`, the dependency list, the parsed pins)
  and its sha256;
- BlackJAX presence via `importlib.util.find_spec` and its absence from the
  lock;
- the confirmation bundle's `seed_rule` (cell seed, design, configs).

Each distribution records **both** `installed` and `lock`. The paper's CPU
environment installs eight of the nine; NumPyro 0.22.0 is the optional `gpu`
extra and is recorded from the lock (`installed: null`). `--check` compares
both fields, so installing the `gpu` extra into the same environment is
reported as drift rather than silently changing what the paper claims. The
comparison environment is the one created by
`uv sync --frozen --extra test --extra datasets --extra reproducibility`
(no `gpu` extra). BlackJAX is not installed and is not in the lock. The
interpreter version is recorded but **not** gated: `pyproject.toml` allows any
Python >= 3.12, so a clone on a newer interpreter with the same frozen
distributions and lock sha256 must not fail the drift check. `--check` gates
the distributions, the lock sha256, the pyproject sha256, the pins, the seeds
and the BlackJAX fact.

## Gaps and residuals (recorded, not silently resolved)

1. **Timing (the named gap).** No timing number is emitted.
   `fixed_case_studies/DEVICE_BENCHMARK.md` is hand-written prose with no sha256
   sidecar, seed or experiment manifest, so a timing number would not be
   manifest-backed. `generated/gaps.csv` row `jss/timing` names the missing
   artifact and the two allowed PAPER resolutions: freeze a device/timing
   benchmark with an experiment record and a MANIFEST (seed, machine, command),
   or omit timing from the paper. This task does not queue an experiment.
2. **Clean-machine `uv sync` rehearsal.** The acceptance checks
   `uv lock --check` and the offline `--frozen --dry-run` plan, not a real
   install into a wiped cache on a second machine. That rehearsal is a residual
   for the PAPER/merge environment.
3. **PDF compile.** This package cannot build the PDF (paper/ is out of scope in
   WORK). The scaffold's build is a PAPER step.
4. **`README`/PyPI qualification** is B-10, not this task. The software paper's
   public-README claims are not qualified here.

## Provenance and scope deviation

`MANIFEST.json` + `SHA256SUMS` record the code head, the paper sha256 from
`examples/jss/BLOCKS.json`, every registered input path and sha256, every bundle
manifest sha, the environment sha256, every output sha256, the claim counts and
the validation summary. `code_head` and `code_head_sha` are the same 40-hex
commit id: the commit whose tree contains `build.py`, `README.md`,
`environment.json` and `generated/`; the commit that adds `MANIFEST.json` and
`SHA256SUMS` is its child and changes no generated byte. `--check` is the
idempotent regeneration command.

**Scope deviation (forced by an existing test).** Adding
`fixed_case_studies/jss_paper/build.py` reds
`tests/test_reaudit_findings.py::test_i011_citations_cover_the_negative_search_space`,
which requires the WS-I-011 citation set to equal the complete `*.py` search
space under `fixed_case_studies/` and `case_studies/`. The minimal reseal adds
that one path to `fixed_case_studies/reaudit/CITATIONS.json` and to the WS-I-011
tuple in `run_audit.py`, then runs `run_audit.py --manifest-only`. T-026 used
the same mechanism for `paper_tables/*.py`, but **D-038 is scoped to PR-048 and
does not authorize this reseal**; a new signed decision is required at this PR
head. The reseal changes no finding status, `audited_sha` (`fd66d72`) or
evidence output (verified by `run_audit.py --check`, 0 differences), and the
in-bundle note names the resealing branch. The author cannot record the signed
deviation; the PR record requests it.

**`SHA256SUMS` paths** are relative to the repository root, so
`sha256sum -c fixed_case_studies/jss_paper/SHA256SUMS` runs from the root (the
`examples/jss` and `reaudit` sums use the same convention).

## PAPER handoff (exact; not performed here)

1. Replace the manuscript's six code blocks and API prose using
   `examples/jss/` + `examples/jss/API_CONFORMANCE.md` (21 rows).
2. Replace the benchmark placeholder with
   `\input{generated/jss/table_jss_stocks_confirmation.tex}` and
   `\input{generated/jss/table_jss_smart_home_development.tex}` (copied to
   `paper/jss/generated/` by PAPER), and use
   `generated/jss/computational_details.tex` for the computational-details
   section.
3. Merge `generated/claims_draft_jss.json` into `paper/CLAIMS.json` (every
   entry is `paper:"jss"`). Apply the T-026 README's two-part `strip_tex` +
   `DECIMAL` fix together for the negative table decimals; do not add them to
   `CLAIMS.json:ignore`.
4. Keep the Lane D ceilings in the captions/notes; do not re-type any decimal.
5. Resolve the `jss/timing` gap or leave timing out.
6. `README`/PyPI qualification is B-10.

No fit, experiment, network, GPU or HPC job is run by this package. The only
subprocesses are the git probes used by `validate_inputs` and `code_head`.
