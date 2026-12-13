# `examples/jss` — the JSS software paper's code examples, verified

Task **T-027** (origin `PLAN:B-06`), the WORK half of B-06.

**B-06 is not complete.** The manuscript is `paper/jss/paper.tex`; it is
gitignored and local-only (`.gitignore:187`), and `paper/**` is guard-denied
outside the PAPER state (`.pi/extensions/guards/protected.ts:69-78`). This
directory therefore contains no manuscript LaTeX and no manuscript prose: it
contains the code examples the paper prints, the committed registry of the
printed blocks, a verifier that re-extracts them from the local scaffold, an
API fact sheet, and the manifest that ties all of it to one manuscript sha256.

Recorded scaffold: `paper/jss/paper.tex`, sha256
`4a9c67536f15e126e4ba444dd54b0b266240f49266dadc84710b5f15c6b125eb`
(`BLOCKS.json:paper_sha256`, `MANIFEST.json:paper_sha256`). If the manuscript
changes, `verify_examples.py --paper ...` fails until the registry is re-derived
with `--write-registry`; the recorded statuses are facts about this sha.

## Commands

```bash
# structural checks only (a clone; no manuscript needed)
uv run python examples/jss/verify_examples.py

# opt-in: re-extract the six blocks from the local scaffold and check sha/ranges
uv run python examples/jss/verify_examples.py --paper /path/to/paper/jss/paper.tex

# opt-in: run every self-contained block exactly as printed (subprocess, 600 s each)
uv run python examples/jss/verify_examples.py --paper /path/to/paper/jss/paper.tex --exec

# the four corrected scripts, --fast (about 20 s total)
uv run python examples/jss/verify_examples.py --run-fast

# one corrected script on its own
uv run python examples/jss/01_canonical_session.py --fast
uv run python examples/jss/04_transfer_bike_sales.py          # full NUTS transfer

# freeze MANIFEST.json + SHA256SUMS after any change to this directory
uv run python examples/jss/verify_examples.py --freeze-manifest
```

The verifier never writes under `paper/`; `--exec` writes each block to a
temporary directory and runs it there. The examples write figures to a
temporary directory and print one JSON summary as their last stdout line.

## Block registry

Six `CodeInput` blocks exist at the recorded sha. `BLOCKS.json` has exactly one
entry per block; ranges are derived from the manuscript, not typed here.

| ordinal | section | lines | as printed | corrected script |
|---:|---|---|---|---|
| 1 | API overview (`sec:api`) | 185–204 | runs | `01_canonical_session.py` |
| 2 | Pooling strategies | 332–341 | fragment (undefined series variable) | — (`03_multi_store.py` is the runnable fixture) |
| 3 | Transfer learning workflow (`sec:transfer`) | 361–380 | fails (multiprocessing guard) | `04_transfer_bike_sales.py` |
| 4 | Example 1 (`sec:example1`) | 444–455 | runs, wrong Fourier period | `02_air_passengers.py` |
| 5 | Example 2 (`sec:example2`) | 470–484 | fails (loader returns a tuple) | `03_multi_store.py` |
| 6 | Example 3 (`sec:example3`) | 494–514 | fails (multiprocessing guard) | `04_transfer_bike_sales.py` |

`as_printed_status` is observed, not assumed: `--exec` runs blocks 1, 3, 4, 5
and 6 in a fresh subprocess and matches the recorded error signature. Block 2
is a fragment and is not executed; its recorded `NameError` is the observed
error when the fragment is run on its own.

## What the corrected scripts change

- **Seed every fit.** `random_seed=42` in all four scripts; the default path of
  `04` also sets `target_accept=0.9`, and the NUTS backend is `nutpie`
  (`blackjax` is rejected by `fit`).
- **`predict` is not a date-offset forecast.** `predict(horizon, freq)` passes
  `freq` to `pd.Timedelta`, so `freq="MS"` means twelve *milliseconds*. The
  scripts request a daily grid and slice the out-of-sample rows; the monthly
  examples take the first-of-month rows.
- **`plot` clips by default.** The corrected calls pass
  `clip_to_data=False` and a temporary `file_path`.
- **The loaders return what they document.** `generate_multi_store_data()`
  returns `(DataFrame, list[dict])`; `03` unpacks it.
- **`FourierSeasonality.period` is in days.** `02` uses `365.25` for the yearly
  cycle on monthly observations instead of `12`.
- **The snippets need a `__main__` guard** to be runnable as scripts: PyMC's
  multiprocessing start method re-imports the main module. `04` wraps the work
  and is the only script that starts multiple chains; it keeps the manuscript's
  NUTS budget (`samples=1000`, `tune=1000`, `chains=4`) and only adds the
  seed, `target_accept=0.9` and the supported `nutpie` backend.
- **The datasets are read offline.** The public loaders in `vangja.datasets`
  fetch their upstream CSV on every call. The corrected scripts read the exact
  `(ds, y)` frames the loaders return from `examples/jss/fixtures/`, sha256-pinned
  in `DATA.json` (`_data.py` verifies each sha before reading). This keeps the
  examples and the test suite offline and byte-deterministic. The manuscript's
  printed call remains the public loader; the substitution is one import line.

`--fast` is a smoke path, not a scientific run: `01`/`02` skip the optional
figure, `03` fits two stores over 2018–2019, and `04` replaces the NUTS source
fit with mean-field ADVI (which gives a diagonal prior; it is not evidence about
covariance preservation). No example is a benchmark and none is used as one.
The opt-in `--exec` mode is different: it runs the manuscript's blocks exactly
as printed, including their public dataset loader calls, so that mode does fetch
the upstream CSVs when they are not already cached. It is never part of the test
suite or of a build.

## Files

| file | role |
|---|---|
| `BLOCKS.json` | one registry entry per printed block: ordinal, section, range, code sha256, paper sha256, mapped script, as-printed status, error signature, correction |
| `verify_examples.py` | extractor, registry checker, as-printed runner, `--run-fast` runner, manifest freezer |
| `01_canonical_session.py` | corrected API-overview session |
| `02_air_passengers.py` | corrected Example 1 (monthly, yearly Fourier period in days) |
| `03_multi_store.py` | corrected Example 2 (tuple unpacking, partial pooling) |
| `04_transfer_bike_sales.py` | corrected transfer workflow (seeded, `target_accept`, `nutpie`) |
| `API_CONFORMANCE.md` | 21-row fact sheet: paper locator, `src` citation + symbol, verdict, corrected wording, reproduced evidence |
| `DATA.json` + `fixtures/` | offline copies of the three loader outputs, with source URL, loader, row count and sha256 |
| `_data.py` | sha256-verifying readers for the offline fixtures |
| `MANIFEST.json` | code head, paper sha256, file sha256s, commands, block map |
| `SHA256SUMS` | sha256 of every file in this directory plus `MANIFEST.json` |

## PAPER handoff (not performed here)

1. Replace the six printed blocks with the corresponding `examples/jss/*.py`
   content (or an excerpt ending in the script's `main()`), and change the
   prose named in `API_CONFORMANCE.md` rows 1–21.
2. Use `fixed_case_studies/jss_paper/generated/jss/computational_details.tex`
   for the computational-details section and delete the hand-typed versions.
3. Use `fixed_case_studies/jss_paper/generated/jss/table_jss_*.tex` for the
   benchmark section and merge
   `fixed_case_studies/jss_paper/generated/claims_draft_jss.json` into
   `paper/CLAIMS.json` (every entry is `paper:"jss"`). The T-026 README's
   two-part `strip_tex` + `DECIMAL` fix must be applied at the same time for the
   negative table decimals.
4. Cite the artifact and the manifest sha from
   `fixed_case_studies/jss_paper/MANIFEST.json`; do not re-type any number.
5. Timing stays out of the paper until a manifest-backed timing artifact
   exists (`fixed_case_studies/jss_paper/generated/gaps.csv`, row `jss/timing`).
6. `README`/PyPI qualification is B-10, not this task.

No fit, experiment, GPU or HPC job is performed by this package, and the
corrected scripts and the test suite make no network request (the offline
fixtures above). The opt-in as-printed `--exec` check is the only mode that
calls the manuscript's network-backed loaders. The example runs are test
evidence only.
