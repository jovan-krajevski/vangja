"""Build the main-manuscript tables and the claims draft from committed artifacts.

This module is the WORK half of B-05 (T-026). It reads **only** tracked,
non-gitignored evidence bundles -- never the gitignored per-unit result trees
that ``paper/generate_tables.py`` globs -- and emits LaTeX plus a
``vangja-claims/1`` draft that the PAPER session can merge into
``paper/CLAIMS.json``. It does not import or write anything under ``paper/``.

Run::

    uv run python fixed_case_studies/paper_tables/build.py            # write generated/
    uv run python fixed_case_studies/paper_tables/build.py --check    # re-derive and compare
    uv run python fixed_case_studies/paper_tables/build.py --json     # machine summary

Design contract:

* ``INPUTS`` is the complete registry of files this builder reads, each bound
  to the bundle ``MANIFEST.json`` that seals it. At run time every input must be
  tracked (``git ls-files --error-unmatch``), not ignored
  (``git check-ignore -v`` prints nothing), and the bundle manifest's sha256
  must equal the pin in ``EXPECTED_MANIFEST_SHA``. In a ``git archive`` extract
  (no ``.git``) the tracked/ignored assertions are skipped and the fact is
  recorded in the summary; the sha assertions always run.
* Every decimal printed in a table is a :class:`Cell` that carries the artifact
  path, the bundle manifest sha, the config and the seed. ``claims_draft.json``
  is generated from those cells, so a table decimal with no claim cannot
  happen; ``--check`` re-derives each value from the artifact and fails naming
  the row when the committed value differs.
* No wall-clock, hostname or path outside the repository enters an output, so
  two builds are byte-identical.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]
DEFAULT_OUT = PKG / "generated"

SCHEMA = "vangja-claims/1"
TASK_ID = "T-026"

# ---------------------------------------------------------------------------
# Inputs: repo-relative path -> the bundle MANIFEST.json that seals it.
# Only these files are read. The pins are the shas cited in T-026 and in
# fixed_case_studies/READINESS_AUDIT.md Lane D; they are re-derived at run time.
# ---------------------------------------------------------------------------

CONFIRMATION = "fixed_case_studies/confirmation"
MECHANISM = "fixed_case_studies/mechanism/summary"
MULTISTART = "fixed_case_studies/map_multistart"
PRIOR = "fixed_case_studies/prior_selection"
SECTION11 = "fixed_case_studies/section11"

EXPECTED_MANIFEST_SHA = {
    f"{CONFIRMATION}/MANIFEST.json": "8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5",
    f"{MECHANISM}/MANIFEST.json": "28723da2079e9c5ebac3eae8042191a7fee2db6fa38d92d64d25c610c9a52d77",
    f"{MULTISTART}/MANIFEST.json": "64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3",
    f"{PRIOR}/MANIFEST.json": "45c5beea494bd42f7454b9404997c1062fdfa7c6a3be8d0213bfdabe8c9d4a58",
    f"{SECTION11}/MANIFEST.json": "c54a507977d48c5f67753e25faf7f783f746655acf821b7e85d0144553fc5cfc",
}

INPUTS: dict[str, str] = {
    # confirmation bundle (stocks 2023-2024 confirmation + frozen development rows)
    f"{CONFIRMATION}/MANIFEST.json": f"{CONFIRMATION}/MANIFEST.json",
    f"{CONFIRMATION}/aggregate_by_config.csv": f"{CONFIRMATION}/MANIFEST.json",
    f"{CONFIRMATION}/summary_by_config.csv": f"{CONFIRMATION}/MANIFEST.json",
    f"{CONFIRMATION}/cells.csv": f"{CONFIRMATION}/MANIFEST.json",
    f"{CONFIRMATION}/failures_by_cell.csv": f"{CONFIRMATION}/MANIFEST.json",
    f"{CONFIRMATION}/paired_confirmation.json": f"{CONFIRMATION}/MANIFEST.json",
    f"{CONFIRMATION}/paired_confirmation__transfer_only__target_only.json": f"{CONFIRMATION}/MANIFEST.json",
    f"{CONFIRMATION}/RESULTS.md": f"{CONFIRMATION}/MANIFEST.json",
    "PROGRESS.md": f"{CONFIRMATION}/MANIFEST.json",
    # synthetic mechanism regimes
    f"{MECHANISM}/MANIFEST.json": f"{MECHANISM}/MANIFEST.json",
    f"{MECHANISM}/aggregate.csv": f"{MECHANISM}/MANIFEST.json",
    f"{MECHANISM}/negative_transfer.csv": f"{MECHANISM}/MANIFEST.json",
    f"{MECHANISM}/REPORT.md": f"{MECHANISM}/MANIFEST.json",
    # MAP multi-start diagnostics
    f"{MULTISTART}/MANIFEST.json": f"{MULTISTART}/MANIFEST.json",
    f"{MULTISTART}/summary_by_config.csv": f"{MULTISTART}/MANIFEST.json",
    f"{MULTISTART}/distinct_solutions.csv": f"{MULTISTART}/MANIFEST.json",
    f"{MULTISTART}/forecast_variability.csv": f"{MULTISTART}/MANIFEST.json",
    f"{MULTISTART}/start_diagnostics.csv": f"{MULTISTART}/MANIFEST.json",
    # prior selection (appendix)
    f"{PRIOR}/MANIFEST.json": f"{PRIOR}/MANIFEST.json",
    f"{PRIOR}/RECOMMENDATION.json": f"{PRIOR}/MANIFEST.json",
    f"{PRIOR}/REPORT.md": f"{PRIOR}/MANIFEST.json",
    # section-11 predictive labels (the calibration disclosure)
    f"{SECTION11}/MANIFEST.json": f"{SECTION11}/MANIFEST.json",
    f"{SECTION11}/index.csv": f"{SECTION11}/MANIFEST.json",
}

BUNDLE_MANIFESTS = sorted(set(INPUTS.values()))

# Every claim with seed=null must cite the documented seed rule in its `text`
# (the brief's schema requirement). These suffixes are claims-only text; they
# never enter a .tex table.
SEED_RULE_SUFFIX = {
    f"{CONFIRMATION}/aggregate_by_config.csv": (
        "; seed=null: aggregate over cells; the frozen cell seed rule is "
        "seed_for(oi,ci)=42+100*oi+ci for confirmation cells "
        "(confirmation/MANIFEST.json:seed_rule); development rows are the frozen "
        "reference reproduced from the staged units"
    ),
    "PROGRESS.md": (
        "; seed=null: PROGRESS.md dashboard aggregate bound by "
        "confirmation/MANIFEST.json:progress_md; smart-home finalists main/no_transfer "
        "average FINALIST_SEEDS=(42,20240816,7) and 05_report.py:49-53 mean-collapses "
        "them, while the other smart-home configurations use seed_for(oi,ci)"
    ),
    f"{CONFIRMATION}/paired_confirmation.json": (
        "; seed=null: aggregate over paired units; the frozen two-way block "
        "bootstrap seed is 0 (confirmation/RESULTS.md:65-72)"
    ),
    f"{CONFIRMATION}/paired_confirmation__transfer_only__target_only.json": (
        "; seed=null: aggregate over paired units; the frozen two-way block "
        "bootstrap seed is 0 (confirmation/RESULTS.md:65-72)"
    ),
    f"{MULTISTART}/summary_by_config.csv": (
        "; seed=null: aggregate over cells; the cell seed is "
        "seed_for(origin_index,config_index) and start k uses "
        "map_start_seed(cell_seed,k) (map_multistart/MANIFEST.json:seed_policy)"
    ),
    f"{MECHANISM}/aggregate.csv": (
        "; seed=null: aggregate over draws; the draw-cluster bootstrap seed is "
        "20261208 and the draw seeds derive from base 20261208 "
        "(mechanism/summary/MANIFEST.json:seeds)"
    ),
    f"{PRIOR}/RECOMMENDATION.json": (
        "; seed=42 from the bundle (prior_selection/RECOMMENDATION.json:seed)"
    ),
    f"{PRIOR}/REPORT.md": (
        "; seed=42 from the same bundle run (prior_selection/RECOMMENDATION.json:seed)"
    ),
}

# The four pre-registered confirmation configurations (run_pipeline.py:97-102);
# every other row of aggregate_by_config.csv is a classical baseline.
CONFIRMATION_CONFIGS = ("seasonal_reg_on", "no_transfer", "transfer_only", "target_only")

TABLE_FILES = (
    "main/table_stocks_confirmation.tex",
    "main/table_stocks_development.tex",
    "main/table_smart_home_development.tex",
    "main/table_paired_confirmation.tex",
    "main/table_map_multistart.tex",
    "main/table_mechanism.tex",
    "main/table_prior_selection.tex",
)

MECHANISM_MATCH_LABELS = {
    "aligned": "aligned",
    "opposite_trend": "opposite trend",
    "seasonal_phase_mismatch": "seasonal mismatch",
    "target_has_no_signal": "no signal",
}

TOKEN_RE = re.compile(r"(?<![\d.])-?\d+\.\d+(?![\d.])")


class BuildError(RuntimeError):
    """A precondition or re-derivation failed; the message names the object."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def fmt(value: float, decimals: int) -> str:
    """Round half-even like Python's formatter, never print a negative zero."""
    text = f"{float(value):.{decimals}f}"
    if text.startswith("-") and float(text) == 0.0:
        text = text[1:]
    return text


def tex_number(text: str) -> str:
    """Typeset the minus sign, keeping the decimal token intact for scanners."""
    return "$-$" + text[1:] if text.startswith("-") else text


def tex_ident(name: str) -> str:
    return "\\texttt{" + name.replace("_", "\\_") + "}"


def normalise_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.replace("$-$", "-"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path: Path, payload) -> None:
    write_text(path, json.dumps(payload, indent=2, ensure_ascii=True) + "\n")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_git(args: list[str], root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def is_git_worktree(root: Path) -> bool:
    """True only when ``root`` is itself a git worktree root.

    A committed-only ``git archive`` extract is often placed inside some other
    repository (for example ``.pi/artifacts/...`` in this one). ``git
    rev-parse`` would then resolve that enclosing repository and the
    tracked/ignored assertions would fail on paths that are tracked in the
    enclosing repo, not in the extract. Requiring the toplevel to equal
    ``root`` keeps an extract on the "no .git" path.
    """
    probe = run_git(["rev-parse", "--show-toplevel"], root)
    if probe.returncode != 0:
        return False
    # realpath never raises on a missing or looping component, so an unusual
    # resolve() failure cannot silently downgrade a worktree to the no-git path.
    return os.path.realpath(probe.stdout.strip()) == os.path.realpath(str(root))


def code_head(root: Path) -> str | None:
    if not is_git_worktree(root):
        return None
    head = run_git(["rev-parse", "HEAD"], root)
    return head.stdout.strip() if head.returncode == 0 else None


# ---------------------------------------------------------------------------
# Input registry validation
# ---------------------------------------------------------------------------


@dataclass
class InputFact:
    path: str
    sha256: str
    bundle_manifest: str
    bundle_manifest_sha256: str
    recorded_sha256: str | None = None
    tracked: bool | None = None
    ignored: bool | None = None
    ls_files: str = ""
    check_ignore: str = ""


def recorded_sha(manifest: dict, relpath: str) -> str | None:
    name = Path(relpath).name
    files = manifest.get("files")
    if isinstance(files, dict) and name in files:
        return files[name]
    progress = manifest.get("progress_md")
    if relpath == "PROGRESS.md" and isinstance(progress, dict):
        return progress.get("sha256")
    return None


def validate_inputs(root: Path, strict: bool = True) -> tuple[list[InputFact], list[str]]:
    """Check every registered input; return the facts and any problems.

    ``strict`` (used by a normal build) raises on the first problem. ``--check``
    passes ``strict=False`` so a tampered aggregate is still re-derived and the
    affected table row can be named instead of aborting at the sha gate.
    """
    facts: list[InputFact] = []
    problems: list[str] = []
    git = is_git_worktree(root)
    manifests: dict[str, dict] = {}

    def fail(message: str) -> None:
        if strict:
            raise BuildError(message)
        problems.append(message)

    for relpath in sorted(INPUTS):
        bundle = INPUTS[relpath]
        path = root / relpath
        manifest_path = root / bundle
        if not path.is_file():
            fail(f"missing input {relpath}")
            continue
        if not manifest_path.is_file():
            fail(f"missing bundle manifest {bundle} for {relpath}")
            continue
        sha = sha256_file(path)
        manifest_sha = sha256_file(manifest_path)
        expected = EXPECTED_MANIFEST_SHA.get(bundle)
        if expected is None:
            fail(f"{bundle}: no pinned sha256 in EXPECTED_MANIFEST_SHA")
        elif manifest_sha != expected:
            fail(
                f"{bundle}: recomputed sha256 {manifest_sha} != pinned {expected} "
                f"(the bundle manifest changed)"
            )
        if bundle not in manifests:
            # Parse only the pinned bytes: a manifest whose sha256 matches the
            # committed pin is known-valid JSON, and a tampered one is already
            # reported above, so a decode error cannot arise here.
            if manifest_sha == expected:
                manifests[bundle] = load_json(manifest_path)
            else:
                manifests[bundle] = {}
        recorded = recorded_sha(manifests[bundle], relpath)
        if recorded is not None and recorded != sha:
            fail(
                f"{relpath}: sha256 {sha} != sha256 {recorded} recorded in {bundle} "
                f"(the artifact changed under its manifest)"
            )

        fact = InputFact(
            path=relpath,
            sha256=sha,
            bundle_manifest=bundle,
            bundle_manifest_sha256=manifest_sha,
            recorded_sha256=recorded,
        )
        if git:
            tracked = run_git(["ls-files", "--error-unmatch", "--", relpath], root)
            fact.tracked = tracked.returncode == 0
            fact.ls_files = (tracked.stdout + tracked.stderr).strip()
            if not fact.tracked:
                fail(f"{relpath}: not tracked by git ({fact.ls_files or 'ls-files failed'})")
            ignored = run_git(["check-ignore", "-v", "--", relpath], root)
            fact.check_ignore = (ignored.stdout + ignored.stderr).strip()
            fact.ignored = ignored.returncode == 0
            if fact.ignored:
                fail(f"{relpath}: gitignored ({fact.check_ignore})")
        facts.append(fact)

    return facts, problems


# ---------------------------------------------------------------------------
# Table cells
# ---------------------------------------------------------------------------


@dataclass
class Cell:
    table: str
    row: str
    col: str
    printed: str
    artifact: str
    manifest: str
    text: str
    config: str | None = None
    seed: int | None = None

    @property
    def is_decimal(self) -> bool:
        return bool(TOKEN_RE.fullmatch(self.printed.replace("$-$", "-")))

    @property
    def claim_value(self) -> str:
        return self.printed.replace("$-$", "-")

    def latex(self) -> str:
        if "." in self.printed:
            return tex_number(self.printed)
        return self.printed


@dataclass
class MissingCell:
    table: str
    row: str
    col: str
    reason: str
    missing_artifact: str
    detail: str = ""

    def latex(self) -> str:
        return "\\emph{not derivable: " + self.reason + "}"


@dataclass
class Table:
    path: str
    cells: list[Cell] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)
    text: str = ""
    decimal_tokens: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def render_table(
    table: Table,
    header: list[str],
    rows: list[list[Cell | MissingCell | str]],
    spec: str,
    label: str,
    title: str,
    inputs_comment: str,
    extra_blocks: list[str] | None = None,
) -> str:
    lines = [
        "% Generated by fixed_case_studies/paper_tables/build.py -- do not edit by hand.",
        f"% title: {title}",
        f"% inputs: {inputs_comment}",
        f"% label: {label}",
        "\\begin{tabular}{%s}" % spec,
        "\\hline",
        " & ".join(header) + " \\\\",
        "\\hline",
    ]
    for row in rows:
        rendered = []
        for item in row:
            if isinstance(item, (Cell, MissingCell)):
                rendered.append(item.latex())
            else:
                rendered.append(item)
        lines.append(" & ".join(rendered) + " \\\\")
    for block in extra_blocks or []:
        lines.append("\\hline")
        lines.append(block)
    lines += ["\\hline", "\\end{tabular}", ""]
    return "\n".join(lines)


def add_gap(table: Table, cell: MissingCell) -> None:
    table.gaps.append(
        {
            "table": table.path,
            "row": cell.row,
            "column": cell.col,
            "reason": cell.detail or cell.reason,
            "missing_artifact": cell.missing_artifact,
        }
    )


# ---------------------------------------------------------------------------
# Input loading helpers (one per table, so a failure names its source)
# ---------------------------------------------------------------------------


def _csv(root: Path, relpath: str) -> pd.DataFrame:
    return pd.read_csv(root / relpath)


def _json(root: Path, relpath: str) -> dict:
    return load_json(root / relpath)


def _cell(
    table: Table,
    artifact: str,
    manifest: str,
    row: str,
    col: str,
    value: float,
    decimals: int,
    text: str,
    config: str | None = None,
    seed: int | None = None,
) -> Cell:
    if not math.isfinite(float(value)):
        raise BuildError(f"{table.path}:{row}:{col}: non-finite value {value!r}")
    cell = Cell(
        table=table.path,
        row=row,
        col=col,
        printed=fmt(value, decimals),
        artifact=artifact,
        manifest=manifest,
        text=text,
        config=config,
        seed=seed,
    )
    table.cells.append(cell)
    return cell


def _int_cell(value: int) -> str:
    return str(int(value))


def parse_progress(root: Path) -> dict:
    """Parse the two dashboard tables of PROGRESS.md.

    The smart-home table is the only committed source for those medians, so it
    is read at its printed 3-dp precision; the stocks development table is
    cross-checked against the full-precision aggregate.
    """
    text = (root / "PROGRESS.md").read_text(encoding="utf-8")
    smart_start = text.index("## Smart home")
    stocks_start = text.index("## Stocks")
    smart_block = text[smart_start:stocks_start]
    stocks_block = text[stocks_start:]

    smart: list[dict] = []
    for model, median, units, share, failures in re.findall(
        r"\|\s*`([^`]+)`\s*\|\s*([\d.]+)\s*\|\s*(\d+)\s*\|\s*(\d+)%\s*\|\s*(\d+)\s*\|",
        smart_block,
    ):
        smart.append(
            {
                "config": model,
                "median": median,
                "units": int(units),
                "share_pct": int(share),
                "failures": int(failures),
            }
        )
    stocks: list[dict] = []
    for stage, model, median, units, share, failures in re.findall(
        r"\|\s*(development|confirmation)\s*\|\s*`([^`]+)`\s*\|\s*([\d.]+)\s*\|\s*(\d+)\s*\|\s*(\d+)%\s*\|\s*(\d+)\s*\|",
        stocks_block,
    ):
        stocks.append(
            {
                "stage": stage,
                "config": model,
                "median": median,
                "units": int(units),
                "share_pct": int(share),
                "failures": int(failures),
            }
        )
    if not smart:
        raise BuildError("PROGRESS.md: no smart-home rows parsed")
    if not stocks:
        raise BuildError("PROGRESS.md: no stocks rows parsed")
    # A row whose median is not a plain decimal would otherwise vanish silently.
    declared_smart = re.findall(r"^\|\s*`([^`]+)`\s*\|", smart_block, flags=re.MULTILINE)
    if len(declared_smart) != len(set(declared_smart)):
        raise BuildError("PROGRESS.md: duplicate smart-home model names")
    parsed_smart = {row["config"] for row in smart}
    missing = sorted(set(declared_smart) - parsed_smart)
    extra = sorted(parsed_smart - set(declared_smart))
    if missing or extra:
        raise BuildError(
            f"PROGRESS.md smart-home rows: parsed set differs from the declared set "
            f"(missing={missing}, extra={extra})"
        )
    return {"smart_home": smart, "stocks": stocks}


# ---------------------------------------------------------------------------
# (a) stocks confirmation
# ---------------------------------------------------------------------------


def build_stocks_confirmation(root: Path) -> Table:
    table = Table(path=TABLE_FILES[0])
    rel = f"{CONFIRMATION}/aggregate_by_config.csv"
    manifest = f"{CONFIRMATION}/MANIFEST.json"
    agg = _csv(root, rel)
    summary = _csv(root, f"{CONFIRMATION}/summary_by_config.csv").set_index("config")
    cells = _csv(root, f"{CONFIRMATION}/cells.csv")
    failures = _csv(root, f"{CONFIRMATION}/failures_by_cell.csv")

    conf = agg[agg["stage"] == "confirmation"].copy()
    if conf.empty:
        raise BuildError(f"{rel}: no stage=confirmation rows")
    if len(failures) != 0:
        raise BuildError(f"{CONFIRMATION}/failures_by_cell.csv: expected header-only, got {len(failures)} rows")
    if int(conf["n_failures"].sum()) != 0:
        raise BuildError(f"{rel}: confirmation n_failures sum is not 0")
    per_config_units = cells.groupby("config")["n_units"].sum().to_dict()
    for config in CONFIRMATION_CONFIGS:
        if config not in summary.index:
            raise BuildError(f"{CONFIRMATION}/summary_by_config.csv: missing config {config}")
        row = conf[conf["config"] == config]
        if len(row) != 1:
            raise BuildError(f"{rel}: expected one confirmation row for {config}, got {len(row)}")
        if float(row["median"].iloc[0]) != float(summary.loc[config, "median"]):
            raise BuildError(f"{rel}: median for {config} disagrees with summary_by_config.csv")
        if int(per_config_units.get(config, -1)) != int(row["n_units"].iloc[0]):
            raise BuildError(f"{CONFIRMATION}/cells.csv: n_units sum for {config} disagrees with aggregate")

    kind = {c: "vangja" for c in CONFIRMATION_CONFIGS}
    rows: list[list] = []
    for _, r in conf.iterrows():
        config = str(r["config"])
        rel_row = f"stage=confirmation,config={config}"
        row_name = config
        rows.append(
            [
                tex_ident(config) + (" (pre-registered)" if kind.get(config) else ""),
                _cell(
                    table, rel, manifest, row_name, "median",
                    float(r["median"]), 3,
                    f"stocks confirmation median Relative MAE vs persistence ({rel_row}, column median)",
                    config=config,
                ),
                _int_cell(r["n_units"]),
                _cell(
                    table, rel, manifest, row_name, "prop_below_1",
                    float(r["prop_below_1"]), 4,
                    f"stocks confirmation share of units with Relative MAE < 1 ({rel_row}, column prop_below_1)",
                    config=config,
                ),
                _int_cell(r["n_failures"]),
            ]
        )
    header = [
        "configuration",
        "median Rel.\\ MAE",
        "n units",
        "share $<1$",
        "failures",
    ]
    n_origins = int(cells["origin"].nunique())
    n_baselines = int(len(conf)) - len(CONFIRMATION_CONFIGS)
    table.text = render_table(
        table,
        header,
        rows,
        "lrrrr",
        "tab:stocks_confirmation",
        f"Stocks confirmation: median Relative MAE vs persistence on {n_origins} frozen 2023--2024 origins",
        f"{rel} (bundle MANIFEST {EXPECTED_MANIFEST_SHA[manifest]}); "
        f"{len(CONFIRMATION_CONFIGS)} pre-registered configurations + {n_baselines} classical baselines",
        extra_blocks=[
            "\\multicolumn{5}{l}{\\emph{Metric: relative MAE vs persistence per target $\\times$ origin unit "
            "on the scaled target; median over units; units below the frozen epsilon on the scaled denominator "
            "are excluded; n\\_excluded is 0 in every row.}} \\\\",
        ],
    )
    return table


# ---------------------------------------------------------------------------
# (b) stocks development (PROGRESS row set, full-precision aggregate values)
# ---------------------------------------------------------------------------


def build_stocks_development(root: Path, progress: dict) -> Table:
    table = Table(path=TABLE_FILES[1])
    rel = f"{CONFIRMATION}/aggregate_by_config.csv"
    manifest = f"{CONFIRMATION}/MANIFEST.json"
    agg = _csv(root, rel)
    dev = agg[agg["stage"] == "development"].set_index("config")
    prog_rows = [r for r in progress["stocks"] if r["stage"] == "development"]
    if set(r["config"] for r in prog_rows) != set(dev.index):
        missing = sorted(set(r["config"] for r in prog_rows) ^ set(dev.index))
        raise BuildError(f"PROGRESS.md vs {rel}: development row sets differ ({missing})")

    rows: list[list] = []
    for prow in prog_rows:
        config = prow["config"]
        r = dev.loc[config]
        if fmt(float(r["median"]), 3) != prow["median"]:
            raise BuildError(f"PROGRESS.md: development median {prow['median']} for {config} != {fmt(float(r['median']), 3)}")
        if int(r["n_units"]) != prow["units"]:
            raise BuildError(f"PROGRESS.md: development units for {config} disagree with {rel}")
        if round(float(r["prop_below_1"]) * 100) != prow["share_pct"]:
            raise BuildError(f"PROGRESS.md: development share for {config} disagrees with {rel}")
        if int(r["n_failures"]) != prow["failures"]:
            raise BuildError(f"PROGRESS.md: development failures for {config} disagree with {rel}")
        rel_row = f"stage=development,config={config}"
        rows.append(
            [
                tex_ident(config),
                _cell(
                    table, rel, manifest, config, "median",
                    float(r["median"]), 3,
                    f"stocks development median Relative MAE vs persistence ({rel_row}, column median); "
                    f"PROGRESS.md row reproduced at 3 dp",
                    config=config,
                ),
                _int_cell(r["n_units"]),
                _cell(
                    table, rel, manifest, config, "prop_below_1",
                    float(r["prop_below_1"]), 4,
                    f"stocks development share of units with Relative MAE < 1 ({rel_row}, column prop_below_1); "
                    f"PROGRESS.md percentage reproduced",
                    config=config,
                ),
                _int_cell(r["n_failures"]),
            ]
        )
    header = [
        "configuration",
        "median Rel.\\ MAE",
        "n units",
        "share $<1$",
        "failures",
    ]
    table.text = render_table(
        table,
        header,
        rows,
        "lrrrr",
        "tab:stocks_development",
        "Stocks development: frozen reference rows from PROGRESS.md, values re-derived at full precision",
        f"PROGRESS.md (bundle MANIFEST {EXPECTED_MANIFEST_SHA[manifest]}) row set; "
        f"{rel} is the full-precision source and the cross-check",
        extra_blocks=[
            "\\multicolumn{5}{l}{\\emph{Development rows are the frozen reference reproduced from "
            "PROGRESS.md and aggregate\\_by\\_config.csv; development and confirmation differ in regime, "
            "panel coverage and inference method (ADVI vs NUTS), are never pooled or differenced "
            "(confirmation/MANIFEST.json:827-829; READINESS\\_AUDIT.md Lane D).}} \\\\",
        ],
    )
    return table


# ---------------------------------------------------------------------------
# (c) smart-home development (PROGRESS.md is the only committed source)
# ---------------------------------------------------------------------------


def build_smart_home(root: Path, progress: dict) -> Table:
    table = Table(path=TABLE_FILES[2])
    rel = "PROGRESS.md"
    manifest = f"{CONFIRMATION}/MANIFEST.json"
    rows: list[list] = []
    for prow in progress["smart_home"]:
        config = prow["config"]
        row_name = config
        rows.append(
            [
                tex_ident(config),
                _cell(
                    table, rel, manifest, row_name, "median",
                    float(prow["median"]), 3,
                    f"smart-home retrospective development median Relative MAE vs persistence "
                    f"(PROGRESS.md smart-home row {config}, column median); PROGRESS.md is committed "
                    f"at 3 dp only, so no wider precision is claimed",
                    config=config,
                ),
                _int_cell(prow["units"]),
                f"{prow['share_pct']}%",
                _int_cell(prow["failures"]),
            ]
        )
    header = [
        "configuration",
        "median Rel.\\ MAE",
        "units",
        "share $<1$",
        "failed cells",
    ]
    units = {row["units"] for row in progress["smart_home"]}
    if len(units) != 1:
        raise BuildError(f"PROGRESS.md: smart-home rows disagree on the unit count: {sorted(units)}")
    table.text = render_table(
        table,
        header,
        rows,
        "lrrrr",
        "tab:smart_home_development",
        f"Smart home (retrospective 2016): development evidence only, {units.pop()} units",
        f"{rel} (sha256 {EXPECTED_MANIFEST_SHA[manifest]} binding); no full-precision smart-home aggregate is committed",
        extra_blocks=[
            "\\multicolumn{5}{l}{\\emph{PROGRESS.md is the only committed smart-home aggregate: the median is "
            "committed at 3 dp and share $<1$ is the integer percentage printed there; no finer value is claimed.}} \\\\",
        ],
    )
    return table


# ---------------------------------------------------------------------------
# (d) paired confirmation
# ---------------------------------------------------------------------------


def build_paired(root: Path) -> Table:
    table = Table(path=TABLE_FILES[3])
    manifest = f"{CONFIRMATION}/MANIFEST.json"
    pairs = [
        {
            "label": f"{tex_ident('seasonal_reg_on')} $-$ {tex_ident('no_transfer')}",
            "row": "0:seasonal_reg_on-no_transfer",
            "primary": "seasonal_reg_on",
            "artifact": f"{CONFIRMATION}/paired_confirmation.json",
        },
        {
            "label": f"{tex_ident('transfer_only')} $-$ {tex_ident('target_only')}",
            "row": "1:transfer_only-target_only",
            "primary": "transfer_only",
            "artifact": f"{CONFIRMATION}/paired_confirmation__transfer_only__target_only.json",
        },
    ]
    rows: list[list] = []
    for pair in pairs:
        payload = _json(root, pair["artifact"])
        for key in ("median_paired_diff", "ci_2p5", "ci_97p5", "n_paired_units", "negative_transfer_rate", "prop_units_transfer_better"):
            if key not in payload:
                raise BuildError(f"{pair['artifact']}: missing {key}")
        rows.append(
            [
                pair["label"],
                _cell(
                    table, pair["artifact"], manifest, pair["row"], "median_paired_diff",
                    float(payload["median_paired_diff"]), 3,
                    f"paired confirmation pair {pair['row']}: median paired difference "
                    f"({pair['artifact']} field median_paired_diff)",
                    config=pair["primary"],
                ),
                "["
                + tex_number(fmt(float(payload["ci_2p5"]), 3))
                + ", "
                + tex_number(fmt(float(payload["ci_97p5"]), 3))
                + "]",
                _cell(
                    table, pair["artifact"], manifest, pair["row"], "prop_units_transfer_better",
                    float(payload["prop_units_transfer_better"]), 4,
                    f"paired confirmation pair {pair['row']}: share of paired units where transfer is better "
                    f"({pair['artifact']} field prop_units_transfer_better)",
                    config=pair["primary"],
                ),
                _int_cell(payload["n_paired_units"]),
                _cell(
                    table, pair["artifact"], manifest, pair["row"], "negative_transfer_rate",
                    float(payload["negative_transfer_rate"]), 4,
                    f"paired confirmation pair {pair['row']}: negative-transfer rate "
                    f"({pair['artifact']} field negative_transfer_rate)",
                    config=pair["primary"],
                ),
            ]
        )
        # The interval endpoints are printed decimals and therefore claims too.
        table.cells.append(
            Cell(
                table=table.path,
                row=pair["row"],
                col="ci_2p5",
                printed=fmt(float(payload["ci_2p5"]), 3),
                artifact=pair["artifact"],
                manifest=manifest,
                text=f"paired confirmation pair {pair['row']}: descriptive 2.5 percentile "
                f"({pair['artifact']} field ci_2p5)",
                config=pair["primary"],
            )
        )
        table.cells.append(
            Cell(
                table=table.path,
                row=pair["row"],
                col="ci_97p5",
                printed=fmt(float(payload["ci_97p5"]), 3),
                artifact=pair["artifact"],
                manifest=manifest,
                text=f"paired confirmation pair {pair['row']}: descriptive 97.5 percentile "
                f"({pair['artifact']} field ci_97p5)",
                config=pair["primary"],
            )
        )
    header = [
        "pair",
        "median paired diff",
        "descriptive interval",
        "share units transfer better",
        "n paired",
        "negative-transfer rate",
    ]
    table.text = render_table(
        table,
        header,
        rows,
        "lrrrrr",
        "tab:paired_confirmation",
        "Paired confirmation contrasts: descriptive intervals, not nominal 95\\% CIs",
        f"paired_confirmation.json + paired_confirmation__transfer_only__target_only.json "
        f"(bundle MANIFEST {EXPECTED_MANIFEST_SHA[manifest]})",
        extra_blocks=[
            "\\multicolumn{6}{l}{\\emph{The printed point is median\\_paired\\_diff (the median of the paired "
            "unit differences); the interval endpoints are percentiles of the bootstrap distribution of the "
            "sample median (median\\_diff). Different functionals; descriptive, not nominal. Pair 0 vs pair 1 "
            "is not an identified transfer $\\times$ pooling interaction (the seasonal cap confounds it).}} \\\\",
        ],
    )
    return table


# ---------------------------------------------------------------------------
# (e) MAP multi-start diagnostics
# ---------------------------------------------------------------------------


def build_map_multistart(root: Path) -> Table:
    table = Table(path=TABLE_FILES[4])
    rel = f"{MULTISTART}/summary_by_config.csv"
    manifest = f"{MULTISTART}/MANIFEST.json"
    summary = _csv(root, rel).set_index("config")
    distinct = _csv(root, f"{MULTISTART}/distinct_solutions.csv")
    starts = _csv(root, f"{MULTISTART}/start_diagnostics.csv")
    variability = _csv(root, f"{MULTISTART}/forecast_variability.csv")

    # Deliverable start per cell = the row marked selected; it is chosen by the
    # lowest finite objective, independent of status (MULTISTART.md).
    selected = starts[starts["selected"].astype(bool)]
    per_cell = selected.groupby(["config", "origin"]).size()
    if len(per_cell) != len(starts.groupby(["config", "origin"])) or not (per_cell == 1).all():
        raise BuildError(f"{MULTISTART}/start_diagnostics.csv: expected exactly one selected start per cell")
    delivered_not_converged = (
        selected[selected["status"].astype(float) != 0.0].groupby("config").size().to_dict()
    )
    if len(variability) != int(summary["n_cells"].sum()):
        raise BuildError(f"{MULTISTART}/forecast_variability.csv: expected one row per cell")
    if not variability["delta_median_note"].astype(str).str.contains("optimistically biased").all():
        raise BuildError(f"{MULTISTART}/forecast_variability.csv: missing the optimistic-bias note")

    for config in CONFIRMATION_CONFIGS:
        if config not in summary.index:
            raise BuildError(f"{rel}: missing config {config}")
        d = distinct[distinct["config"] == config]
        n_estimable = int(d["n_distinct"].notna().sum())
        if n_estimable:
            if float(d["n_distinct"].median()) != float(summary.loc[config, "median_n_distinct"]):
                raise BuildError(f"{rel}: median_n_distinct for {config} disagrees with distinct_solutions.csv")
            if float(d["n_distinct"].max()) != float(summary.loc[config, "max_n_distinct"]):
                raise BuildError(f"{rel}: max_n_distinct for {config} disagrees with distinct_solutions.csv")
        elif not pd.isna(summary.loc[config, "median_n_distinct"]):
            raise BuildError(f"{rel}: {config} has no estimable distinct counts but a summary value")
        n_not_enough = int(d["n_distinct"].isna().sum()) + int((d["n_distinct"] < 2).fillna(False).sum())
        if n_not_enough != int(summary.loc[config, "n_cells_not_enough_converged_starts"]):
            raise BuildError(
                f"{rel}: n_cells_not_enough_converged_starts for {config} disagrees with "
                f"distinct_solutions.csv"
            )

    rows: list[list] = []
    for config in CONFIRMATION_CONFIGS:
        r = summary.loc[config]
        row_name = config
        median_cell = _cell(
            table, rel, manifest, row_name, "median_n_distinct",
            float(r["median_n_distinct"]), 1,
            f"multi-start MAP median number of distinct final parameter vectors, config {row_name} "
            f"({rel} column median_n_distinct); distinct vectors, not certified optima",
            config=config,
        ) if not pd.isna(r["median_n_distinct"]) else MissingCell(
            table=table.path, row=row_name, col="median_n_distinct",
            reason="summary\\_by\\_config.csv (blank)",
            missing_artifact=f"{rel} (blank cell)",
            detail=(
                f"{Path(rel).name} leaves median_n_distinct blank: n_distinct is not estimable "
                f"because only 1 of 120 starts converged (start_diagnostics.csv); it is not zero"
            ),
        )
        max_cell = _cell(
            table, rel, manifest, row_name, "max_n_distinct",
            float(r["max_n_distinct"]), 1,
            f"multi-start MAP maximum number of distinct final parameter vectors, config {row_name} "
            f"({rel} column max_n_distinct); distinct vectors, not certified optima",
            config=config,
        ) if not pd.isna(r["max_n_distinct"]) else MissingCell(
            table=table.path, row=row_name, col="max_n_distinct",
            reason="summary\\_by\\_config.csv (blank)",
            missing_artifact=f"{rel} (blank cell)",
            detail=(
                f"{Path(rel).name} leaves max_n_distinct blank: n_distinct is not estimable "
                f"because only 1 of 120 starts converged (start_diagnostics.csv); it is not zero"
            ),
        )
        if isinstance(median_cell, MissingCell):
            add_gap(table, median_cell)
        if isinstance(max_cell, MissingCell):
            add_gap(table, max_cell)
        rows.append(
            [
                tex_ident(config),
                _int_cell(int(r["n_cells"])),
                median_cell,
                max_cell,
                _int_cell(int(r["n_cells_not_enough_converged_starts"])),
                _int_cell(int(delivered_not_converged.get(config, 0))),
            ]
        )
    header = [
        "config",
        "cells",
        "median distinct vectors",
        "max distinct vectors",
        "cells with $<$2 converged starts",
        "delivered not converged",
    ]
    caveats = [
        "\\multicolumn{6}{l}{\\emph{Counts are distinct final parameter vectors, not certified optima: no KKT check is recorded.}} \\\\",
        "\\multicolumn{6}{l}{\\emph{The no\\_transfer distinct rate is not estimable, not zero (1/120 usable starts).}} \\\\",
    ]
    n_cells_total = int(summary["n_cells"].sum())
    per_cell_starts = starts.groupby(["config", "origin"]).size()
    if per_cell_starts.nunique() != 1:
        raise BuildError(f"{MULTISTART}/start_diagnostics.csv: cells disagree on the number of starts")
    starts_per_cell = int(per_cell_starts.iloc[0])
    table.text = render_table(
        table,
        header,
        rows,
        "lrrrrr",
        "tab:map_multistart",
        f"MAP multi-start diagnostics per configuration ({n_cells_total} cells, {starts_per_cell} starts each)",
        f"{rel}, distinct_solutions.csv, start_diagnostics.csv, forecast_variability.csv "
        f"(bundle MANIFEST {EXPECTED_MANIFEST_SHA[manifest]})",
        extra_blocks=[
            "\\multicolumn{6}{l}{\\emph{Median/max distinct are over cells with at least 2 converged starts "
            "(seasonal\\_reg\\_on: 22 of 24); delivered not converged counts cells whose lowest-objective "
            "start has status $\\neq$ 0.}} \\\\",
            *caveats,
        ],
    )
    table.meta = {
        "delivered_not_converged": {k: int(v) for k, v in sorted(delivered_not_converged.items())},
        "n_cells": int(summary["n_cells"].sum()),
    }
    return table


# ---------------------------------------------------------------------------
# (f) mechanism regimes + hypotheses
# ---------------------------------------------------------------------------


def parse_verdicts(report: str) -> dict:
    verdicts: dict[str, str] = {}
    parts = re.split(r"^### (H[1-4]):", report, flags=re.MULTILINE)
    # parts = [preamble, 'H1', body1, 'H2', body2, ...]
    for i in range(1, len(parts), 2):
        name, body = parts[i], parts[i + 1]
        matches = re.findall(r"which gives \*\*([a-z]+)\*\*", body)
        if not matches:
            raise BuildError(f"{MECHANISM}/REPORT.md: no headline verdict for {name}")
        verdicts[name] = matches[0]
    if sorted(verdicts) != ["H1", "H2", "H3", "H4"]:
        raise BuildError(f"{MECHANISM}/REPORT.md: expected H1-H4 verdicts, got {sorted(verdicts)}")
    for name, verdict in verdicts.items():
        if verdict not in {"supported", "inconclusive", "refuted"}:
            raise BuildError(f"{MECHANISM}/REPORT.md: unexpected verdict {verdict!r} for {name}")
    return verdicts


def build_mechanism(root: Path) -> Table:
    table = Table(path=TABLE_FILES[5])
    rel = f"{MECHANISM}/aggregate.csv"
    manifest = f"{MECHANISM}/MANIFEST.json"
    agg = _csv(root, rel)
    negatives = _csv(root, f"{MECHANISM}/negative_transfer.csv")
    report = (root / f"{MECHANISM}/REPORT.md").read_text(encoding="utf-8")
    verdicts = parse_verdicts(report)

    primary = agg[
        (agg["scope"] == "primary")
        & (agg["arm"] == "both_transfer")
        & (agg["comparator"] == "target_only")
    ]
    if len(primary) != 8:
        raise BuildError(f"{rel}: expected 8 primary both_transfer/target_only rows, got {len(primary)}")
    match_hist = negatives[
        (negatives["scope"] == "match_x_history")
        & (negatives["arm"] == "both_transfer")
        & (negatives["comparator"] == "target_only")
    ]
    if len(match_hist) != 8:
        raise BuildError(f"{MECHANISM}/negative_transfer.csv: expected 8 match_x_history rows, got {len(match_hist)}")
    joined = primary.merge(
        match_hist[["match", "target_history", "median_ratio"]],
        on=["match", "target_history"],
        suffixes=("", "_nt"),
        how="left",
    )
    if joined["median_ratio_nt"].isna().any():
        raise BuildError(f"{MECHANISM}/negative_transfer.csv: a match x history cell is missing")
    for _, r in joined.iterrows():
        if float(r["median_ratio"]) != float(r["median_ratio_nt"]):
            raise BuildError(
                f"{MECHANISM}: median_ratio for {r['match']}/{r['target_history']} disagrees between "
                f"aggregate.csv and negative_transfer.csv"
            )

    rows: list[list] = []
    for _, r in primary.iterrows():
        match = str(r["match"])
        history = str(r["target_history"])
        row_name = f"{match}/{history}"
        rows.append(
            [
                MECHANISM_MATCH_LABELS.get(match, match),
                history,
                _cell(table, rel, manifest, row_name, "median_ratio",
                      float(r["median_ratio"]), 3,
                      f"synthetic mechanism both_transfer/target_only median paired ratio, match={match}, "
                      f"target_history={history} ({rel} column median_ratio)",
                      config="both_transfer_vs_target_only"),
                "["
                + tex_number(fmt(float(r["ci_median_low"]), 3))
                + ", "
                + tex_number(fmt(float(r["ci_median_high"]), 3))
                + "]",
                _int_cell(r["n_pairs"]),
                _cell(table, rel, manifest, row_name, "neg_rate_any",
                      float(r["neg_rate_any"]), 4,
                      f"synthetic mechanism both_transfer/target_only any-worsening rate, match={match}, "
                      f"target_history={history} ({rel} column neg_rate_any)",
                      config="both_transfer_vs_target_only"),
            ]
        )
        for col in ("ci_median_low", "ci_median_high"):
            table.cells.append(
                Cell(
                    table=table.path,
                    row=row_name,
                    col=col,
                    printed=fmt(float(r[col]), 3),
                    artifact=rel,
                    manifest=manifest,
                    text=f"synthetic mechanism both_transfer/target_only descriptive interval, "
                    f"match={match}, target_history={history} ({rel} column {col})",
                    config="both_transfer_vs_target_only",
                )
            )
    header = [
        "match",
        "history",
        "median ratio (both/target)",
        "descriptive interval",
        "n pairs",
        "negative-transfer rate (any)",
    ]
    verdict_block = [
        "\\multicolumn{6}{l}{\\emph{Pre-registered verdicts (headline reading; REPORT.md): "
        + "; ".join(f"{h} {verdicts[h]}" for h in ("H1", "H2", "H3", "H4"))
        + ".}} \\\\",
        "\\multicolumn{6}{l}{\\emph{H3's both-histories sensitivity is inconclusive; it is disclosed and cannot change the headline.}} \\\\",
    ]
    table.text = render_table(
        table,
        header,
        rows,
        "llrrrr",
        "tab:mechanism",
        "Synthetic mechanism regimes: median paired ratio both\\_transfer/target\\_only by match "
        "$\\times$ target history (ratio $>$1 means both\\_transfer is worse)",
        f"{rel} scope=primary + negative_transfer.csv + REPORT.md (bundle MANIFEST {EXPECTED_MANIFEST_SHA[manifest]})",
        extra_blocks=[
            "\\multicolumn{6}{l}{\\emph{Intervals are 10\\,000 draw-cluster resamples over five draws "
            "(few distinct compositions); descriptive, not nominal.}} \\\\",
            "\\multicolumn{6}{l}{\\emph{no signal has 18 pairs (2 dropped by the epsilon rule); the other "
            "cells have 20. H2/H3 use the secondary trend/seasonal arms (REPORT.md).}} \\\\",
            *verdict_block,
        ],
    )
    table.meta = {
        "verdicts": verdicts,
        "n_primary_rows": int(len(primary)),
    }
    return table


# ---------------------------------------------------------------------------
# (g) prior selection appendix
# ---------------------------------------------------------------------------


def build_prior_selection(root: Path) -> Table:
    table = Table(path=TABLE_FILES[6])
    rel = f"{PRIOR}/RECOMMENDATION.json"
    manifest = f"{PRIOR}/MANIFEST.json"
    payload = _json(root, rel)
    report = (root / f"{PRIOR}/REPORT.md").read_text(encoding="utf-8")

    if payload.get("manifest_sha256") != EXPECTED_MANIFEST_SHA[manifest]:
        raise BuildError(f"{rel}: manifest_sha256 does not match the pinned bundle manifest")
    changed = list(payload.get("changed_params") or [])
    expected_changed = ["smart_home:beta_sd", "stocks:intercept_sd"]
    if changed != expected_changed:
        raise BuildError(f"{rel}: changed_params {changed} != {expected_changed}")

    rows: list[list] = []
    z_cells: dict[str, Cell] = {}
    for full in changed:
        study, param = full.split(":", 1)
        block = payload["studies"][study]["params"][param]
        reading = block["rule_reading"]
        if not block["changed"]:
            raise BuildError(f"{rel}: {full} is listed as changed but block.changed is false")
        if param not in report:
            raise BuildError(f"{PRIOR}/REPORT.md: parameter {param} is not discussed")
        row_name = full
        z_cell = _cell(
            table, rel, manifest, row_name, "current_z",
            float(reading["current_z"]), 3,
            f"prior selection distance of the frozen value from the best candidate in dse units, "
            f"{full} ({rel} field rule_reading.current_z)",
            seed=payload.get("seed"),
        )
        z_cells[full] = z_cell
        rows.append(
            [
                tex_ident(full),
                _cell(table, rel, manifest, row_name, "current",
                      float(block["current"]), 1,
                      f"prior selection frozen value for {full} ({rel} studies.{study}.params.{param}.current)",
                      seed=payload.get("seed")),
                _cell(table, rel, manifest, row_name, "recommended",
                      float(block["recommended"]), 1,
                      f"prior selection 1-dse recommended value for {full} "
                      f"({rel} studies.{study}.params.{param}.recommended)",
                      seed=payload.get("seed")),
                z_cell,
                _cell(table, rel, manifest, row_name, "current_elpd_gap",
                      float(reading["current_elpd_gap"]), 4,
                      f"prior selection frozen-minus-best elpd gap, {full} "
                      f"({rel} field rule_reading.current_elpd_gap)",
                      seed=payload.get("seed")),
            ]
        )
    header = [
        "parameter",
        "T-008 value (superseded)",
        "1-dse value (in force)",
        "$z$ vs best (dse)",
        "elpd gap",
    ]
    # REPORT.md is the only committed source for the recorded margin: the
    # per-parameter elpd tables it derives from are gitignored. Parse the two
    # sentences with fixed patterns so the note's decimals come from the
    # committed prose (a changed report reds --check) and mark the claims as
    # transcription-verified rather than numerically re-derived.
    margin_matches = list(re.finditer(r"\*\*(\d+\.\d+)-(\d+\.\d+) dse\*\*", report))
    anchor_matches = list(re.finditer(r"(\d+\.\d+) nat \((\d+\.\d+) dse\)", report))
    if len(margin_matches) != 1 or len(anchor_matches) != 1:
        raise BuildError(
            f"{PRIOR}/REPORT.md: expected one '**<low>-<high> dse**' band sentence and one "
            f"'<gap> nat (<z> dse)' replicated-anchor sentence, got "
            f"{len(margin_matches)} and {len(anchor_matches)}"
        )
    margin_match, anchor_match = margin_matches[0], anchor_matches[0]
    margin_window = report[max(0, margin_match.start() - 200):margin_match.end() + 200]
    anchor_window = report[max(0, anchor_match.start() - 200):anchor_match.end() + 200]
    if "stocks:intercept_sd" not in margin_window:
        raise BuildError(
            f"{PRIOR}/REPORT.md: the dse band sentence does not name stocks:intercept_sd"
        )
    if "replicated anchor" not in anchor_window:
        raise BuildError(
            f"{PRIOR}/REPORT.md: the (… dse) figure is not the replicated-anchor reading"
        )
    if "stocks:intercept_sd" not in z_cells:
        raise BuildError(f"{rel}: the recorded dse band belongs to stocks:intercept_sd, which is not a changed parameter")
    margin_low, margin_high = margin_match.group(1), margin_match.group(2)
    anchor_z = anchor_match.group(2)
    transcription = (
        f"transcribed from {PRIOR}/REPORT.md committed prose (the elpd tables behind it are "
        "gitignored); --check verifies the pinned bytes and the exact committed sentence, "
        "not a numeric recomputation"
    )
    margin_low_cell = _cell(
        table, f"{PRIOR}/REPORT.md", manifest, "stocks:intercept_sd", "margin_low",
        float(margin_low), 1,
        f"lower bound of the 1.2-1.5 dse band REPORT.md reports for stocks:intercept_sd; {transcription}",
        seed=payload.get("seed"),
    )
    margin_high_cell = _cell(
        table, f"{PRIOR}/REPORT.md", manifest, "stocks:intercept_sd", "margin_high",
        float(margin_high), 1,
        f"upper bound of the 1.2-1.5 dse band REPORT.md reports for stocks:intercept_sd; {transcription}",
        seed=payload.get("seed"),
    )
    anchor_z_cell = _cell(
        table, f"{PRIOR}/REPORT.md", manifest, "stocks:intercept_sd", "anchor_z",
        float(anchor_z), 2,
        f"replicated-anchor gap rescaled to dse (REPORT.md reports it as 1.19 dse, in the "
        f"direction that favours the superseded value); {transcription}",
        seed=payload.get("seed"),
    )
    for cell, text in (
        (margin_low_cell, margin_low),
        (margin_high_cell, margin_high),
        (anchor_z_cell, anchor_z),
    ):
        if cell.printed != text:
            raise BuildError(
                f"{PRIOR}/REPORT.md: parsed {text!r} but the note would print {cell.printed!r}"
            )
    note = [
        "\\multicolumn{5}{l}{\\emph{Rule: keep the value unless the best candidate beats it by more than 1 dse; "
        "among values within 1 dse prefer the smaller scale. The T-008 values shown were superseded by the "
        "1-dse recommendation, which is the in-force factory default (stocks/runner.py:149; "
        "smart\\_home/runner.py:33). The cut is a convention; the stocks:intercept\\_sd margin is reported "
        f"as a ${margin_low_cell.printed}$--${margin_high_cell.printed}$ dse band rather than a single "
        f"reproducible z, and at the replicated anchor the gap runs the other way "
        f"(${anchor_z_cell.printed}$ dse on REPORT.md's own rescaling, favouring the superseded value), so "
        "which candidate is best is not resolved by the committed material; the recommendation is a "
        "protocol decision, conditional on the prior-predictive coverage veto that removed the larger "
        "candidate as too wide (prior\\_selection/REPORT.md).}} \\\\",
    ]
    table.text = render_table(
        table,
        header,
        rows,
        "lrrrr",
        "tab:prior_selection",
        "Prior-selection appendix: the two decisions that changed under the 1-dse rule",
        f"{rel} + REPORT.md (bundle MANIFEST {EXPECTED_MANIFEST_SHA[manifest]})",
        extra_blocks=note,
    )
    return table


# ---------------------------------------------------------------------------
# Prose numbers (B-05)
# ---------------------------------------------------------------------------


PROSE_NUMBERS = [
    {
        "id": "C-P01",
        "printed": "1.553",
        "decimals": 3,
        "artifact": f"{CONFIRMATION}/aggregate_by_config.csv",
        "kind": "aggregate",
        "stage": "confirmation",
        "config": "seasonal_reg_on",
        "column": "median",
        "text": "confirmation median Relative MAE of seasonal_reg_on (the selected configuration)",
    },
    {
        "id": "C-P02",
        "printed": "1.334",
        "decimals": 3,
        "artifact": f"{CONFIRMATION}/aggregate_by_config.csv",
        "kind": "aggregate",
        "stage": "confirmation",
        "config": "target_only",
        "column": "median",
        "text": "confirmation median Relative MAE of target_only",
    },
    {
        "id": "C-P03",
        "printed": "0.9994",
        "decimals": 4,
        "artifact": f"{CONFIRMATION}/aggregate_by_config.csv",
        "kind": "aggregate",
        "stage": "confirmation",
        "config": "arima_111",
        "column": "median",
        "text": "confirmation median Relative MAE of the best classical baseline arima_111",
    },
    {
        "id": "C-P04",
        "printed": "-1.196",
        "decimals": 3,
        "artifact": f"{CONFIRMATION}/paired_confirmation.json",
        "kind": "paired",
        "field": "median_paired_diff",
        "text": "pair 0 (seasonal_reg_on - no_transfer) median paired difference",
    },
    {
        "id": "C-P05",
        "printed": "+0.717",
        "decimals": 3,
        "artifact": f"{CONFIRMATION}/paired_confirmation__transfer_only__target_only.json",
        "kind": "paired",
        "field": "median_paired_diff",
        "text": "pair 1 (transfer_only - target_only) median paired difference",
    },
    {
        "id": "C-P06",
        "printed": "0.0896",
        "decimals": 4,
        "artifact": f"{CONFIRMATION}/paired_confirmation.json",
        "kind": "paired",
        "field": "negative_transfer_rate",
        "text": "pair 0 negative-transfer rate",
    },
    {
        "id": "C-P07",
        "printed": "0.7940",
        "decimals": 4,
        "artifact": f"{CONFIRMATION}/paired_confirmation__transfer_only__target_only.json",
        "kind": "paired",
        "field": "negative_transfer_rate",
        "text": "pair 1 negative-transfer rate",
    },
]


def recompute_prose(root: Path, row: dict) -> float:
    if row["kind"] == "aggregate":
        agg = _csv(root, row["artifact"])
        hit = agg[(agg["stage"] == row["stage"]) & (agg["config"] == row["config"])]
        if len(hit) != 1:
            raise BuildError(f"{row['artifact']}: expected one row for {row['stage']}/{row['config']}")
        return float(hit.iloc[0][row["column"]])
    if row["kind"] == "paired":
        payload = _json(root, row["artifact"])
        if row["field"] not in payload:
            raise BuildError(f"{row['artifact']}: missing field {row['field']}")
        return float(payload[row["field"]])
    raise BuildError(f"unknown prose source kind {row['kind']!r}")


def cell_text(root: Path, relpath: str, match: dict[str, str], column: str) -> str:
    """The artifact's own committed decimal text for one uniquely matching row.

    Reading the cell as text avoids a float round-trip: pandas parses the
    committed arima_111 median ``0.9994390788890457`` to a double whose
    ``repr`` is ``0.9994390788890456`` (one ULP lower), while the printed value
    ``0.9994`` and the re-derivation are unaffected. ``full_precision`` must
    report the artifact's text, not a parser's normalisation of it.
    """
    hits: list[str] = []
    with open(root / relpath, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if all(str(row.get(key, "")) == str(value) for key, value in match.items()):
                hits.append(row[column])
    if len(hits) != 1:
        raise BuildError(f"{relpath}: expected one row for {match}, got {len(hits)}")
    return hits[0]


def prose_full_precision(root: Path, row: dict) -> str:
    """The exact decimal the artifact commits (CSV cell text; JSON round-trip repr)."""
    if row["kind"] == "aggregate":
        return cell_text(
            root,
            row["artifact"],
            {"stage": row["stage"], "config": row["config"]},
            row["column"],
        )
    return repr(recompute_prose(root, row))


def prose_value_formatted(row: dict, value: float) -> str:
    text = fmt(value, row["decimals"])
    if row["printed"].startswith("+"):
        return "+" + text
    return text


# ---------------------------------------------------------------------------
# Disclosure validation (facts cited by DISCLOSURES.md)
# ---------------------------------------------------------------------------


def validate_disclosures(root: Path) -> dict:
    confirmation = _json(root, f"{CONFIRMATION}/MANIFEST.json")
    availability = confirmation.get("availability", {})
    missing = availability.get("missing_tickers", {})
    if missing.get("distinct") != len(missing.get("list", [])):
        raise BuildError(f"{CONFIRMATION}/MANIFEST.json: availability.missing_tickers.distinct disagrees with its list")
    if missing.get("distinct") != 37:
        raise BuildError(f"{CONFIRMATION}/MANIFEST.json: expected 37 missing tickers, got {missing.get('distinct')}")

    section11 = _json(root, f"{SECTION11}/MANIFEST.json")
    labels = section11.get("labels", {})
    expected_label = labels.get("expected_label")
    if expected_label != "map_residual_heuristic":
        raise BuildError(f"{SECTION11}/MANIFEST.json: expected labels.expected_label == map_residual_heuristic")
    pp = labels.get("posterior_predictive_label", {})
    if set(pp) != {"map_residual_heuristic"} or int(pp["map_residual_heuristic"]) != 96:
        raise BuildError(f"{SECTION11}/MANIFEST.json: expected 96 map_residual_heuristic predictive sets")
    index = _csv(root, f"{SECTION11}/index.csv")
    pred = index[index["role"] == "predictive_draws"]
    if len(pred) != 96 or set(pred["label"].astype(str)) != {"map_residual_heuristic"}:
        raise BuildError(f"{SECTION11}/index.csv: predictive_draws rows are not 96 x map_residual_heuristic")

    multistart = _csv(root, f"{MULTISTART}/start_diagnostics.csv")
    selected = multistart[multistart["selected"].astype(bool)]
    delivered_not_converged = selected[selected["status"].astype(float) != 0.0]
    counts = delivered_not_converged.groupby("config").size().to_dict()
    if int(len(delivered_not_converged)) != 27:
        raise BuildError(f"{MULTISTART}/start_diagnostics.csv: expected 27 delivered-not-converged points, got {len(delivered_not_converged)}")
    if counts != {"no_transfer": 24, "seasonal_reg_on": 3}:
        raise BuildError(f"{MULTISTART}/start_diagnostics.csv: unexpected delivered-not-converged split {counts}")

    return {
        "confirmation_missing_tickers": int(missing.get("distinct")),
        "confirmation_always_missing": len(missing.get("always_missing", [])),
        "section11_predictive_label": expected_label,
        "section11_predictive_sets": int(pp["map_residual_heuristic"]),
        "map_delivered_not_converged_total": int(len(delivered_not_converged)),
        "map_delivered_not_converged_by_config": {k: int(v) for k, v in sorted(counts.items())},
    }


def cross_check_results_md(root: Path) -> list[str]:
    """The seven prose numbers must appear where RESULTS.md prints them."""
    text = (root / f"{CONFIRMATION}/RESULTS.md").read_text(encoding="utf-8")
    needles = ["1.553", "1.334", "0.9994", "1.196", "0.717"]
    missing = [n for n in needles if n not in text]
    if missing:
        raise BuildError(f"{CONFIRMATION}/RESULTS.md: missing printed values {missing}")
    return needles


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


@dataclass
class BuildResult:
    root: Path
    tables: dict[str, str]
    claims: list[dict]
    prose: list[dict]
    gaps: list[dict]
    unbacked: list[dict]
    checks: dict
    inputs: list[InputFact]
    problems: list[str] = field(default_factory=list)


def _claim_from_cell(cell: Cell, manifest_shas: dict[str, str]) -> dict:
    return {
        "id": f"{cell.table}:{cell.row}:{cell.col}",
        "paper": "main",
        "value": cell.claim_value,
        "text": cell.text + SEED_RULE_SUFFIX.get(cell.artifact, ""),
        "artifact": cell.artifact,
        "manifest_sha": manifest_shas[cell.manifest],
        "config": cell.config,
        "seed": cell.seed,
    }


def build_in_memory(root: Path, strict_inputs: bool = True) -> BuildResult:
    facts, problems = validate_inputs(root, strict=strict_inputs)
    manifest_shas = {fact.bundle_manifest: fact.bundle_manifest_sha256 for fact in facts}
    progress = parse_progress(root)

    tables: list[Table] = [
        build_stocks_confirmation(root),
        build_stocks_development(root, progress),
        build_smart_home(root, progress),
        build_paired(root),
        build_map_multistart(root),
        build_mechanism(root),
        build_prior_selection(root),
    ]

    claims: list[dict] = []
    gaps: list[dict] = []
    for table in tables:
        for cell in table.cells:
            if cell.is_decimal:
                claims.append(_claim_from_cell(cell, manifest_shas))
        gaps.extend(table.gaps)

    prose_rows: list[dict] = []
    unbacked: list[dict] = []
    for spec in PROSE_NUMBERS:
        value = recompute_prose(root, spec)
        printed = prose_value_formatted(spec, value)
        if printed != spec["printed"]:
            unbacked.append(
                {
                    "id": spec["id"],
                    "item": spec["text"],
                    "printed": spec["printed"],
                    "reason": f"re-derived {printed} from {spec['artifact']} does not match the requested printed value",
                }
            )
            continue
        prose_rows.append(
            {
                "id": spec["id"],
                "printed": spec["printed"],
                "full_precision": prose_full_precision(root, spec),
                "artifact": spec["artifact"],
                "manifest_sha": manifest_shas[INPUTS[spec["artifact"]]],
                "source": _prose_source(spec),
                "text": spec["text"] + SEED_RULE_SUFFIX.get(spec["artifact"], ""),
            }
        )
        claims.append(
            {
                "id": spec["id"],
                "paper": "main",
                "value": spec["printed"],
                "text": spec["text"] + SEED_RULE_SUFFIX.get(spec["artifact"], ""),
                "artifact": spec["artifact"],
                "manifest_sha": manifest_shas[INPUTS[spec["artifact"]]],
                "config": spec.get("config"),
                "seed": None,
            }
        )

    disclosures = validate_disclosures(root)
    results_needles = cross_check_results_md(root)

    tables_payload = {name: table.text for name, table in zip(TABLE_FILES, tables)}
    checks = {
        "prose_numbers": len(PROSE_NUMBERS),
        "prose_re_derived": len(prose_rows),
        "tables": len(tables),
        "table_decimals": sum(1 for c in claims if not c["id"].startswith("C-P")),
        "claims": len(claims),
        "gaps": len(gaps),
        "unbacked": len(unbacked),
        "confirmation_cells": int(len(_csv(root, f"{CONFIRMATION}/cells.csv"))),
        "confirmation_origins": int(_csv(root, f"{CONFIRMATION}/cells.csv")["origin"].nunique()),
        "confirmation_configs": int(_csv(root, f"{CONFIRMATION}/cells.csv")["config"].nunique()),
        "confirmation_units_per_config": sorted(
            int(v) for v in _csv(root, f"{CONFIRMATION}/cells.csv").groupby("config")["n_units"].sum().tolist()
        ),
        "confirmation_failures": int(_csv(root, f"{CONFIRMATION}/failures_by_cell.csv").shape[0]),
        "progress_stocks_rows": len(progress["stocks"]),
        "progress_smart_home_rows": len(progress["smart_home"]),
        "results_md_needles": results_needles,
        "disclosures": disclosures,
        "mechanism_verdicts": tables[5].meta["verdicts"],
        "map_delivered_not_converged": tables[4].meta["delivered_not_converged"],
    }
    return BuildResult(
        root=root,
        tables=tables_payload,
        claims=claims,
        prose=prose_rows,
        gaps=gaps,
        unbacked=unbacked,
        checks=checks,
        inputs=facts,
        problems=problems,
    )


def _prose_source(spec: dict) -> str:
    if spec["kind"] == "aggregate":
        return (
            f"{spec['artifact']}: stage={spec['stage']}, config={spec['config']}, "
            f"column={spec['column']}"
        )
    return f"{spec['artifact']}: field={spec['field']}"


def write_outputs(result: BuildResult, out_dir: Path) -> None:
    for rel, text in result.tables.items():
        write_text(out_dir / rel, text)
    write_json(
        out_dir / "claims_draft.json",
        {
            "schema": SCHEMA,
            "paper": "main",
            "note": (
                "Generated by fixed_case_studies/paper_tables/build.py from committed artifact "
                "bundles. Merge into paper/CLAIMS.json in PAPER; do not hand-edit."
            ),
            "claims": result.claims,
        },
    )
    write_csv(
        out_dir / "prose_numbers.csv",
        ["id", "printed", "full_precision", "artifact", "manifest_sha", "source", "text"],
        result.prose,
    )
    write_csv(
        out_dir / "gaps.csv",
        ["table", "row", "column", "reason", "missing_artifact"],
        result.gaps,
    )
    write_csv(
        out_dir / "unbacked.csv",
        ["id", "item", "printed", "reason"],
        result.unbacked,
    )


def build(out_dir: str | Path | None = None) -> BuildResult:
    """Build every table and the claims draft; the public import-safe entry point."""
    root = ROOT
    target = Path(out_dir) if out_dir is not None else DEFAULT_OUT
    result = build_in_memory(root)
    write_outputs(result, target)
    return result


# ---------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------


def _read_csv_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _diff_line(committed: str, rebuilt: str) -> str:
    c = committed.splitlines()
    r = rebuilt.splitlines()
    for i, (a, b) in enumerate(zip(c, r), start=1):
        if a != b:
            return f"line {i}: committed {a!r} != rebuilt {b!r}"
    if len(c) != len(r):
        return f"line count {len(c)} != {len(r)}"
    return "no line differs"


def check(out_dir: str | Path | None = None) -> tuple[bool, list[str], dict]:
    """Re-derive everything and compare it to the committed outputs."""
    root = ROOT
    target = Path(out_dir) if out_dir is not None else DEFAULT_OUT
    errors: list[str] = []

    # A missing registered input must name the artifact, not crash in pandas or
    # Markdown parsing. The full validation below still reports every problem.
    _facts, pre_problems = validate_inputs(root, strict=False)
    missing = [
        problem
        for problem in pre_problems
        if problem.startswith(("missing input ", "missing bundle manifest "))
    ]
    if missing:
        return False, missing, {}

    result = build_in_memory(root, strict_inputs=False)
    errors.extend(result.problems)
    # A tampered bundle manifest makes every claim bound to that bundle disagree
    # on manifest_sha; report the root cause once instead of once per claim.
    recomputed_manifests = {f.bundle_manifest: f.bundle_manifest_sha256 for f in result.inputs}
    bad_bundles = {
        bundle
        for bundle, sha in recomputed_manifests.items()
        if sha != EXPECTED_MANIFEST_SHA.get(bundle)
    }

    committed_claims_path = target / "claims_draft.json"
    if not committed_claims_path.is_file():
        return False, [f"missing committed output {committed_claims_path}"], {}
    committed_payload = load_json(committed_claims_path)
    committed_claims = committed_payload.get("claims", [])
    by_id = {c.get("id"): c for c in committed_claims}
    rebuilt_by_id = {c["id"]: c for c in result.claims}

    missing_ids = sorted(set(rebuilt_by_id) - set(by_id))
    for cid in missing_ids:
        errors.append(f"decimal with no claim entry: {cid} ({rebuilt_by_id[cid]['text']})")
    extra_ids = sorted(set(by_id) - set(rebuilt_by_id))
    for cid in extra_ids:
        errors.append(f"claim entry has no re-derivable decimal: {cid}")

    for cid in sorted(set(by_id) & set(rebuilt_by_id)):
        committed = by_id[cid]
        rebuilt = rebuilt_by_id[cid]
        keys = ["value", "artifact", "config", "seed", "text", "paper"]
        if INPUTS.get(rebuilt["artifact"]) not in bad_bundles:
            keys.append("manifest_sha")
        for key in keys:
            if committed.get(key) != rebuilt.get(key):
                errors.append(
                    f"claim {cid} ({rebuilt['text']}): committed {key}={committed.get(key)!r} "
                    f"!= re-derived {rebuilt.get(key)!r}"
                )

    # A hand-edited table with a decimal that has no claim must fail.
    claim_values = {round(float(c["value"].replace("$-$", "").replace("+", "")), 10) for c in committed_claims}
    for rel in TABLE_FILES:
        path = target / rel
        if not path.is_file():
            errors.append(f"missing committed table {rel}")
            continue
        tokens = normalise_tokens(path.read_text(encoding="utf-8"))
        for token in tokens:
            value = round(float(token), 10)
            if value not in claim_values:
                errors.append(f"{rel}: decimal {token} has no claims_draft entry")
        rebuilt = result.tables[rel]
        committed_text = path.read_text(encoding="utf-8")
        if committed_text != rebuilt:
            errors.append(f"{rel}: committed table differs from the rebuilt table ({_diff_line(committed_text, rebuilt)})")

    committed_prose = _read_csv_rows(target / "prose_numbers.csv")

    def _prose_view(row: dict) -> dict:
        if INPUTS.get(row.get("artifact")) in bad_bundles:
            return {k: v for k, v in row.items() if k != "manifest_sha"}
        return row

    if [_prose_view(r) for r in committed_prose] != [_prose_view(r) for r in result.prose]:
        for c, r in zip(committed_prose, result.prose):
            if _prose_view(c) != _prose_view(r):
                errors.append(f"prose_numbers.csv row {c.get('id')}: committed {c} != re-derived {r}")
        if len(committed_prose) != len(result.prose):
            errors.append(f"prose_numbers.csv: {len(committed_prose)} committed rows != {len(result.prose)} re-derived")
    committed_gaps = _read_csv_rows(target / "gaps.csv")
    if committed_gaps != result.gaps:
        errors.append(f"gaps.csv: committed {len(committed_gaps)} rows != re-derived {len(result.gaps)} rows")
    committed_unbacked = _read_csv_rows(target / "unbacked.csv")
    if committed_unbacked != result.unbacked:
        errors.append(f"unbacked.csv: committed {len(committed_unbacked)} rows != re-derived {len(result.unbacked)} rows")

    errors = list(dict.fromkeys(errors))
    summary = {
        "tables": len(result.tables),
        "claims": len(result.claims),
        "table_decimals": sum(1 for c in result.claims if not c["id"].startswith("C-P")),
        "prose": len(result.prose),
        "gaps": len(result.gaps),
        "unbacked": len(result.unbacked),
        "checks": result.checks,
        "inputs": [f.path for f in result.inputs],
    }
    return not errors, errors, summary


# ---------------------------------------------------------------------------
# Package manifest (regenerable; no wall-clock so the outputs stay reproducible)
# ---------------------------------------------------------------------------


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def write_package_manifest() -> dict:
    result = build_in_memory(ROOT)
    write_outputs(result, DEFAULT_OUT)
    head = code_head(ROOT)
    if head is None:
        raise BuildError("--freeze-manifest requires a git worktree so code_head_sha names a commit")
    manifest = {
        "schema": "vangja-paper-tables-manifest/1",
        "task_id": TASK_ID,
        "origin": "PLAN:B-05 (WORK half; B-05 is NOT complete until PAPER merges the claims and builds the paper)",
        "code_head": head,
        "code_head_sha": head,
        "code_head_semantics": (
            "the commit whose tree contains build.py, README.md and generated/; the commit that "
            "adds MANIFEST.json and SHA256SUMS is its child and changes no generated byte. "
            "code_head_sha repeats code_head under the key the pre-merge provenance gate reads "
            "(gates.ts inspectManifest: commit_sha|code_head_sha)."
        ),
        "seeds": {
            "fits_run_by_this_package": 0,
            "note": (
                "No fit runs here: every printed decimal is re-derived from a committed aggregate "
                "produced by an earlier frozen run. A claim's seed is null when its source is an "
                "aggregate (the seed rule is cited in the claim text) and 42 when the source is a "
                "single prior-selection artifact (RECOMMENDATION.json:seed)."
            ),
            "confirmation": (
                "seed_for(oi, ci) = 42 + 100*oi + ci (oi = frozen-origin index 0..23, "
                "ci = CONFIRMATION_CONFIGS index 0..3), one MAP fit per cell; "
                "source_seed_for(origin) = 42 + 1000*(year-2013)*12 + (month-1) "
                "(fixed_case_studies/confirmation/MANIFEST.json seed_rule)"
            ),
            "map_multistart": "42 (fixed_case_studies/map_multistart/MANIFEST.json seeds)",
            "mechanism": (
                "base 20261208 with per-arm draw seeds "
                "(fixed_case_studies/mechanism/summary/MANIFEST.json seeds)"
            ),
            "prior_selection": "42 (fixed_case_studies/prior_selection/RECOMMENDATION.json seed)",
            "section11": (
                "seed_for(oi, ci) = 42 + 100*oi + ci "
                "(fixed_case_studies/section11/MANIFEST.json seeds)"
            ),
        },
        "code": {
            "build.py": sha256_file(PKG / "build.py"),
            "__init__.py": sha256_file(PKG / "__init__.py"),
        },
        "command": "uv run python fixed_case_studies/paper_tables/build.py",
        "check_command": "uv run python fixed_case_studies/paper_tables/build.py --check",
        "freeze_command": "uv run python fixed_case_studies/paper_tables/build.py --freeze-manifest",
        "regeneration": (
            "Outputs regenerate byte-for-byte on the committed inputs via the check command; "
            "no fit, data fetch, network or GPU is used."
        ),
        "git_checks": {
            "tracked": sum(1 for f in result.inputs if f.tracked),
            "not_ignored": sum(1 for f in result.inputs if f.ignored is False),
            "skipped": not is_git_worktree(ROOT),
        },
        "inputs": {
            fact.path: {
                "sha256": fact.sha256,
                "bundle_manifest": fact.bundle_manifest,
                "bundle_manifest_sha256": fact.bundle_manifest_sha256,
                "recorded_sha256": fact.recorded_sha256,
                "tracked": fact.tracked,
                "ignored": fact.ignored,
                "git_ls_files": fact.ls_files,
                "git_check_ignore": fact.check_ignore,
            }
            for fact in result.inputs
        },
        "bundle_manifests": {
            fact.bundle_manifest: fact.bundle_manifest_sha256 for fact in result.inputs
        },
        "outputs": {},
        "tables": {},
        "claims": {
            "count": len(result.claims),
            "table_decimals": sum(1 for c in result.claims if not c["id"].startswith("C-P")),
            "prose": len(result.prose),
        },
        "gaps": result.gaps,
        "unbacked": result.unbacked,
        "validation": result.checks,
    }
    for relpath in TABLE_FILES:
        text = result.tables[relpath]
        manifest["tables"][rel(PKG / "generated" / relpath)] = {
            "decimals": len(normalise_tokens(text)),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    output_paths = list(TABLE_FILES) + [
        "claims_draft.json",
        "prose_numbers.csv",
        "gaps.csv",
        "unbacked.csv",
    ]
    for relpath in output_paths:
        manifest["outputs"][rel(PKG / "generated" / relpath)] = sha256_file(PKG / "generated" / relpath)

    write_json(PKG / "MANIFEST.json", manifest)

    package_files = [
        "build.py",
        "__init__.py",
        "README.md",
        "DISCLOSURES.md",
        "MANIFEST.json",
        *[f"generated/{p}" for p in output_paths],
    ]
    lines = []
    for relpath in package_files:
        path = PKG / relpath
        if path.exists():
            lines.append(f"{sha256_file(path)}  {relpath}")
    (PKG / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=None, help="output directory (default: <package>/generated)")
    ap.add_argument("--check", action="store_true", help="re-derive and compare with the committed outputs")
    ap.add_argument("--json", action="store_true", help="print a machine-readable summary to stdout")
    ap.add_argument("--freeze-manifest", action="store_true", help="rebuild generated/ and write MANIFEST.json + SHA256SUMS")
    args = ap.parse_args(argv)

    try:
        if args.freeze_manifest:
            manifest = write_package_manifest()
            print(
                f"wrote MANIFEST.json + SHA256SUMS: {len(manifest['inputs'])} inputs, "
                f"{len(manifest['outputs'])} outputs, {manifest['claims']['count']} claims "
                f"(head {manifest['code_head']})"
            )
            return 0
        if args.check:
            ok, errors, summary = check(args.out_dir)
            if errors:
                for message in errors:
                    print(f"FAIL: {message}", file=sys.stderr)
            if args.json:
                print(json.dumps({"ok": ok, "errors": errors, **summary}, indent=2))
            if errors:
                print(f"check failed with {len(errors)} problem(s)", file=sys.stderr)
                return 1
            if not args.json:
                print(
                    f"CHECK OK: {summary['tables']} tables, {summary['claims']} claims "
                    f"({summary['table_decimals']} table decimals + {summary['prose']} prose), "
                    f"{summary['gaps']} gaps, {summary['unbacked']} unbacked"
                )
            return 0

        result = build(args.out_dir)
        if args.json:
            print(
                json.dumps(
                    {
                        "tables": list(result.tables),
                        "claims": len(result.claims),
                        "table_decimals": sum(1 for c in result.claims if not c["id"].startswith("C-P")),
                        "prose": len(result.prose),
                        "gaps": result.gaps,
                        "unbacked": result.unbacked,
                        "checks": result.checks,
                        "inputs": [
                            {
                                "path": f.path,
                                "sha256": f.sha256,
                                "bundle_manifest": f.bundle_manifest,
                                "bundle_manifest_sha256": f.bundle_manifest_sha256,
                                "tracked": f.tracked,
                                "ignored": f.ignored,
                            }
                            for f in result.inputs
                        ],
                    },
                    indent=2,
                )
            )
        if not args.json:
            print(
                f"built {len(result.tables)} tables, {len(result.claims)} claims "
                f"({sum(1 for c in result.claims if not c['id'].startswith('C-P'))} table decimals + "
                f"{len(result.prose)} prose), {len(result.gaps)} gaps, {len(result.unbacked)} unbacked "
                f"-> {Path(args.out_dir) if args.out_dir else DEFAULT_OUT}"
            )
        return 0
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
