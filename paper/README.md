# paper/ — the two manuscripts

Generated from the historical `Long_Horizons_from_Short_Histories.zip` as a
scaffold. **No empirical number in this directory is verified yet.** The
historical study selected configurations on the test horizon and ran a broken
transfer implementation; its tables are kept under `main/legacy_tables/` as
evidence of what not to reuse, not as results.

## Papers

| Directory | Paper | Target venue |
|---|---|---|
| `main/` | *Long Horizons from Short Histories: A Bayesian Transfer Learning Framework for Forecasting Time Series* — method + empirics | Journal of Forecasting |
| `jss/` | *Vangja: Bayesian Time Series Forecasting with Hierarchical Transfer Learning* — software paper (API, workflow, reproducibility) | Journal of Statistical Software |
| `reference/` | the historical `ai_paper.tex`, poster, and medallion; not built, kept for reference | — |

The loop may propose additional papers; add them as `paper/<name>/` and list
them here and in `.pi/config/project.json` → `paperPlan`.

## Build

```bash
uv run python paper/generate_tables.py   # writes generated/*.tex from artifacts
make -C paper main                       # latexmk main/paper.tex
make -C paper jss                        # latexmk jss/paper.tex
make -C paper all                        # both
uv run python paper/claims_check.py       # every decimal needs a CLAIMS.json entry
```

`paper/generate_tables.py` is the only writer of `main/generated/` and
`jss/generated/`. Do not edit those files by hand; if a table is wrong, fix the
generator or the artifact.

## Claims

`CLAIMS.json` maps a claim id to the artifact that produced it:

```json
{
  "schema": "vangja-claims/1",
  "claims": [
    {
      "id": "C-0001",
      "paper": "main",
      "value": "0.884",
      "text": "median Relative MAE of the main smart-home configuration",
      "artifact": "artifacts/E-0007/manifest.json",
      "manifest_sha": "<sha256 from the manifest>",
      "config": "main",
      "seed": 42
    }
  ]
}
```

Rules:

- A number may appear in prose/tables only if a claim cites the artifact whose
  manifest SHA is an ancestor of the audited commit.
- A claim is added by `claims_add` (loop) or by hand during the paper phase,
  never by editing a generated table.
- `claims_check` fails the build on an unbacked decimal. Exempt structural
  numbers (section numbers, years, package versions) via `ignore` in
  `CLAIMS.json`.

## Status labels

`main/` and `jss/` carry a visible DRAFT banner until the PAPER phase replaces
it. The loop's READINESS gate requires the confirmation artifacts and all
P0/P1 review items before the banner may be removed.
