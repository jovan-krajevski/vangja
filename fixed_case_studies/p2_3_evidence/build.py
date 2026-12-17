"""Build the P2-3 manuscript-evidence tables and claims draft from sealed bundles.

This is the WORK half of P2-3 (task T-038).  It reads only committed, tracked,
non-gitignored files named in the explicit ``INPUTS`` registry below and emits
nine LaTeX tables, a ``vangja-claims/1`` draft, a gaps table, MANIFEST.json and
SHA256SUMS under this package.  It never reads ``paper/**``, legacy tables,
results trees, ``units_*.csv``, ``loo_*.csv`` or ``.pi/artifacts/**`` and never
writes outside ``--out-dir`` (default ``<package>/generated``) plus the package
manifest on ``--freeze-manifest``.

Run::

    uv run python fixed_case_studies/p2_3_evidence/build.py
    uv run python fixed_case_studies/p2_3_evidence/build.py --check
    uv run python fixed_case_studies/p2_3_evidence/build.py --json
    uv run python fixed_case_studies/p2_3_evidence/build.py --freeze-manifest

The existing :mod:`fixed_case_studies.paper_tables.build` helpers are imported
and reused; that package is not modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fixed_case_studies.paper_tables import build as pt

DEFAULT_OUT = PKG / "generated"

SCHEMA = "vangja-claims/1"
MANIFEST_SCHEMA = "vangja-p2-3-evidence-manifest/1"
TASK_ID = "T-038"
BASE_SHA = "5c4ceeaa33e312a1ff11626fefab000f3b0dbf30"

# ---------------------------------------------------------------------------
# Inputs: repo-relative path -> pinning bundle MANIFEST.json (or itself for a
# pinned root file).  Every bundle manifest sha256 is recomputed at run time.
# ---------------------------------------------------------------------------

PP = "fixed_case_studies/posterior_predictive"
CAL = "fixed_case_studies/calibration"
FOUR = "fixed_case_studies/four_arm"
NEGT = "fixed_case_studies/negative_transfer"
NEGC = "fixed_case_studies/negative_control"
RS = "fixed_case_studies/repeated_seeds"
COV = "fixed_case_studies/covariance_evaluation"
SEAS = "fixed_case_studies/seasonal_diagnostics"
PARA = "fixed_case_studies/parametric_sensitivity"
CONF = "fixed_case_studies/confirmation"
MULTI = "fixed_case_studies/map_multistart"
SPROV = "fixed_case_studies/stocks/provenance"
HPROV = "fixed_case_studies/" + "historical" + "_provenance"

EXPECTED_MANIFEST_SHA = {
    f"{CONF}/MANIFEST.json": "8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5",
    f"{MULTI}/MANIFEST.json": "64b4f23fea112dc4df549dff00f9d4aa55afa165281ed0600b67bd5769508ef3",
    f"{HPROV}/MANIFEST.json": "6b32c9f5d42028d9b25f3293a7c62f8acf9f5900d2568bcf32c75d353572877c",
    f"{SPROV}/MANIFEST.json": "1ad01963a0d0dd5bb13f98b1d186c034924766437091bda8b422baec5c2d5dd3",
    f"{NEGC}/MANIFEST.json": "5cbfe7243e3585a76b9979459fd626bd2c60f1bcb498cc34b72dcfe31ed8f59d",
    f"{RS}/MANIFEST.json": "f0192e459f4885ebfbf0294be4e27a7a20366256d4ab42a38c40ca09669690a3",
    f"{PP}/MANIFEST.json": "3238524cb89f4acb06aaed003b6fe61483d1a60e1ed1e90522a29c556cf7a476",
    f"{NEGT}/MANIFEST.json": "0b24a4cc15afbdff15548e8f20f42dd8fda6ffeb035678c8020b3df4fc870fc3",
    f"{FOUR}/MANIFEST.json": "a08e39461aed812b176965a7b23bef169881feaee50d4ba2cbb81c17c35fe5c1",
    f"{COV}/MANIFEST.json": "3b3f2c03218ee7966abf74dce2f054d2ec958a754a31c4b036d7d844fec8941f",
    f"{SEAS}/MANIFEST.json": "14c54fd8eeb68d2b2afe77baf542096b5ed4802ae04712ea658c3b8937d21238",
    f"{PARA}/MANIFEST.json": "0c80ae8d8b3bcdf5ac9ad498825ab355666ca8d3839eb2e866d105593cafe9cb",
    f"{CAL}/MANIFEST.json": "8d9d7c751f253c2a007d7a7cbdd12a0c66b987e4312adcc5921654c4363d801e",
}

EXPLICIT_FILE_PIN = {
    "PROVENANCE.md": "2b3e01318514d456ebdffa382dfa7a532dcd091159ca052b84bc0c4a6e797bf6",
    "fixed_case_studies/stocks/config.py": "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52",
}


def _bundle_inputs(bundle: str, names: tuple[str, ...], manifest: bool = True) -> dict[str, str]:
    out = {}
    if manifest:
        out[f"{bundle}/MANIFEST.json"] = f"{bundle}/MANIFEST.json"
    for name in names:
        out[f"{bundle}/{name}"] = f"{bundle}/MANIFEST.json"
    return out


INPUTS: dict[str, str] = {}
for _bundle, _names in (
    (PP, ("categories.csv", "index.csv", "failures.csv")),
    (
        CAL,
        (
            "coverage_summary.csv",
            "sharpness_summary.csv",
            "crps_summary.csv",
            "log_score_summary.csv",
            "pit_summary.csv",
            "protocol_gaps.csv",
            "accounting.csv",
            "cells.csv",
            "failures.csv",
        ),
    ),
    (FOUR, ("arm_summary.csv", "contrast_summary.csv", "accounting.csv", "failures.csv")),
    (NEGT, ("summary_by_pair.csv", "regime_summary.csv", "accounting.csv", "failures.csv")),
    (
        NEGC,
        (
            "summary_by_arm.csv",
            "paired_gold_vs_smp.json",
            "per_origin_block_summary.csv",
            "availability.csv",
            "failures.csv",
        ),
    ),
    (RS, ("summary_by_config.csv", "smart_home_seed_variability.csv", "failures.csv")),
    (COV, ("classification.csv", "paired_summary.csv", "failures.csv")),
    (
        SEAS,
        (
            "smoothing_decision.json",
            "elbo_summary.csv",
            "boundary_summary.csv",
            "map_gradient_summary.csv",
            "nuts_diagnostics_summary.csv",
            "protocol_gaps.csv",
            "failures.csv",
        ),
    ),
    (PARA, ("sensitivity_decision.json", "summary_by_source.csv", "accounting.csv", "failures.csv")),
):
    INPUTS.update(_bundle_inputs(_bundle, _names))

# Cross-bundle disclosure inputs (pre-T-026 sealed bundles and root pins).
INPUTS.update(
    {
        "PROVENANCE.md": "PROVENANCE.md",
        "fixed_case_studies/stocks/config.py": "fixed_case_studies/stocks/config.py",
        f"{CONF}/MANIFEST.json": f"{CONF}/MANIFEST.json",
        f"{CONF}/paired_confirmation.json": f"{CONF}/MANIFEST.json",
        f"{CONF}/paired_confirmation__transfer_only__target_only.json": f"{CONF}/MANIFEST.json",
        f"{MULTI}/MANIFEST.json": f"{MULTI}/MANIFEST.json",
        f"{MULTI}/start_diagnostics.csv": f"{MULTI}/MANIFEST.json",
        f"{SPROV}/MANIFEST.json": f"{SPROV}/MANIFEST.json",
        f"{SPROV}/availability_48.csv": f"{SPROV}/MANIFEST.json",
        f"{HPROV}/MANIFEST.json": f"{HPROV}/MANIFEST.json",
        f"{HPROV}/anchors.json": f"{HPROV}/MANIFEST.json",
    }
)

BUNDLE_MANIFESTS = sorted(set(INPUTS.values()) - set(EXPLICIT_FILE_PIN))

TABLE_FILES = (
    "main/table_posterior_predictive.tex",
    "main/table_calibration.tex",
    "main/table_four_arm.tex",
    "main/table_negative_transfer.tex",
    "main/table_negative_control.tex",
    "main/table_repeated_seeds.tex",
    "main/table_covariance_evaluation.tex",
    "main/table_seasonal_diagnostics.tex",
    "main/table_parametric_sensitivity.tex",
)

SEED_RULE_SUFFIX = {
    f"{FOUR}/arm_summary.csv": (
        "; seed=null: aggregate over cells/objects; the frozen seeds are "
        "dev_arm_seeds plus combined_target_seed_rule=42+100*origin_index+8 and "
        "source_seed_rule (four_arm/MANIFEST.json:seeds)"
    ),
    f"{FOUR}/contrast_summary.csv": (
        "; seed=null: aggregate over cells; the frozen seeds are "
        "dev_arm_seeds plus combined_target_seed_rule=42+100*origin_index+8 and "
        "source_seed_rule (four_arm/MANIFEST.json:seeds)"
    ),
    f"{NEGT}/summary_by_pair.csv": (
        "; seed=null: deterministic offline aggregation; no random number drawn and "
        "frozen seeds are not consumed (negative_transfer/MANIFEST.json:seeds.used=false, base_seed=null)"
    ),
    f"{NEGT}/regime_summary.csv": (
        "; seed=null: deterministic offline aggregation; no random number drawn and "
        "frozen seeds are not consumed (negative_transfer/MANIFEST.json:seeds.used=false, base_seed=null)"
    ),
    f"{NEGC}/summary_by_arm.csv": (
        "; seed=null: aggregate over cells; cell_seed=seed_for(origin_index, arm_index)="
        "42+100*origin_index+arm_index (negative_control/MANIFEST.json:seed_policy)"
    ),
    f"{NEGC}/per_origin_block_summary.csv": (
        "; seed=null: per-block aggregate; bootstrap seed is 0 "
        "(negative_control/paired_gold_vs_smp.json:bootstrap.seed) and cell seeds follow "
        "seed_for(origin_index, arm_index) (negative_control/MANIFEST.json:seed_policy)"
    ),
    f"{RS}/summary_by_config.csv": (
        "; seed=null: aggregate over cells; cell_seed=FINALIST_SEEDS=(42,20240816,7) and "
        "source_seed_for rule (repeated_seeds/MANIFEST.json:seed_policy)"
    ),
    f"{RS}/smart_home_seed_variability.csv": (
        "; seed=null: aggregate over FINALIST_SEEDS=(42,20240816,7); cell_seed policy "
        "(repeated_seeds/MANIFEST.json:seed_policy)"
    ),
    f"{COV}/paired_summary.csv": (
        "; seed=null: aggregate over fixed target/origin cells; target_seed_rule="
        "seed_for(origin_index, config_index) and source_seed_rule "
        "(covariance_evaluation/MANIFEST.json:seeds)"
    ),
    f"{SEAS}/smoothing_decision.json": (
        "; seed=null: aggregate over the fixed 10-cell panel; seeds per "
        "seasonal_diagnostics/MANIFEST.json:seed_cells and seeds.policy"
    ),
    f"{SEAS}/map_gradient_summary.csv": (
        "; seed=null: aggregate over 24 origins; target seeds follow runner.seed_for "
        "and source_seed_rule (seasonal_diagnostics/MANIFEST.json:seeds)"
    ),
    f"{PARA}/sensitivity_decision.json": (
        "; seed=null: no model is fitted and no random number drawn; frozen base seed 42 "
        "is unchanged and unused (parametric_sensitivity/MANIFEST.json:seeds.used=false)"
    ),
    f"{PARA}/summary_by_source.csv": (
        "; seed=null: no model is fitted and no random number drawn; frozen base seed 42 "
        "is unchanged and unused (parametric_sensitivity/MANIFEST.json:seeds.used=false)"
    ),
}


class BuildError(RuntimeError):
    """A precondition or re-derivation failed; the message names the object."""


def sha256_file(path: Path) -> str:
    return pt.sha256_file(path)


def load_json(path: Path):
    return pt.load_json(path)


def _csv(root: Path, relpath: str) -> pd.DataFrame:
    return pd.read_csv(root / relpath)


def _json(root: Path, relpath: str) -> dict:
    return load_json(root / relpath)


def _bool(value, context: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0", ""}:
        return False
    raise BuildError(f"{context}: not a boolean ({value!r})")


def _as_int(value, context: str) -> int:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise BuildError(f"{context}: missing integer")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise BuildError(f"{context}: not an integer ({value!r})") from exc
    if not math.isfinite(f) or abs(f - round(f)) > 1e-9:
        raise BuildError(f"{context}: not an integer ({value!r})")
    return round(f)


def _as_num(value, context: str) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise BuildError(f"{context}: missing numeric value")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise BuildError(f"{context}: not a number ({value!r})") from exc
    if not math.isfinite(f):
        raise BuildError(f"{context}: non-finite value ({value!r})")
    return f


def tex(s) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("#", "\\#")
    )


def ident(name: str) -> str:
    return pt.tex_ident(str(name))


def render(table: pt.Table, *args, **kwargs) -> str:
    text = pt.render_table(table, *args, **kwargs)
    return text.replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )


def cell(
    table: pt.Table,
    root_or_artifact: str,
    row: str,
    col: str,
    value,
    decimals: int,
    text: str,
    config: str | None = None,
    seed: int | None = None,
) -> pt.Cell:
    artifact = root_or_artifact
    return pt._cell(
        table,
        artifact,
        INPUTS[artifact],
        row,
        col,
        value,
        decimals,
        text,
        config=config,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def recorded_sha(manifest: dict, bundle: str, relpath: str) -> str | None:
    name = Path(relpath).name
    files = manifest.get("files")
    if isinstance(files, dict):
        for key in (name, relpath):
            if key in files:
                value = files[key]
                if isinstance(value, str):
                    return value
                if isinstance(value, dict) and isinstance(value.get("sha256"), str):
                    return value["sha256"]
    if isinstance(files, list):
        for item in files:
            if not isinstance(item, dict):
                continue
            if item.get("path") in {relpath, name} and isinstance(item.get("sha256"), str):
                return item["sha256"]
    return None


def validate_inputs(root: Path, strict: bool = True) -> tuple[list[pt.InputFact], list[str]]:
    facts: list[pt.InputFact] = []
    problems: list[str] = []
    git = pt.is_git_worktree(root)
    manifests: dict[str, dict] = {}

    def fail(message: str) -> None:
        if strict:
            raise BuildError(message)
        problems.append(message)

    for relpath in sorted(INPUTS):
        bundle = INPUTS[relpath]
        path = root / relpath
        if not path.is_file():
            fail(f"missing input {relpath}")
            continue
        sha = sha256_file(path)
        recorded = None
        if bundle in EXPECTED_MANIFEST_SHA:
            manifest_path = root / bundle
            if not manifest_path.is_file():
                fail(f"missing bundle manifest {bundle} for {relpath}")
                continue
            manifest_sha = sha256_file(manifest_path)
            expected = EXPECTED_MANIFEST_SHA[bundle]
            if manifest_sha != expected:
                fail(
                    f"{bundle}: recomputed sha256 {manifest_sha} != pinned {expected} "
                    f"(the bundle manifest changed)"
                )
            if bundle not in manifests:
                manifests[bundle] = load_json(manifest_path) if manifest_sha == expected else {}
            recorded = recorded_sha(manifests[bundle], bundle, relpath)
            if recorded is not None and recorded != sha:
                fail(
                    f"{relpath}: sha256 {sha} != sha256 {recorded} recorded in {bundle} "
                    f"(the artifact changed under its manifest)"
                )
            bundle_manifest_sha = manifest_sha
        elif bundle in EXPLICIT_FILE_PIN:
            manifest_sha = sha
            expected = EXPLICIT_FILE_PIN[bundle]
            if sha != expected:
                fail(f"{relpath}: sha256 {sha} != explicit pin {expected}")
            recorded = expected
            bundle_manifest_sha = sha
        else:
            fail(f"{bundle}: no pinned sha256 rule for {relpath}")
            continue

        fact = pt.InputFact(
            path=relpath,
            sha256=sha,
            bundle_manifest=bundle,
            bundle_manifest_sha256=bundle_manifest_sha,
            recorded_sha256=recorded,
        )
        if git:
            tracked = pt.run_git(["ls-files", "--error-unmatch", "--", relpath], root)
            fact.tracked = tracked.returncode == 0
            fact.ls_files = (tracked.stdout + tracked.stderr).strip()
            if not fact.tracked:
                fail(f"{relpath}: not tracked by git ({fact.ls_files or 'ls-files failed'})")
            ignored = pt.run_git(["check-ignore", "-v", "--", relpath], root)
            fact.check_ignore = (ignored.stdout + ignored.stderr).strip()
            fact.ignored = ignored.returncode == 0
            if fact.ignored:
                fail(f"{relpath}: gitignored ({fact.check_ignore})")
        facts.append(fact)
    return facts, problems


def _manifest_shas(facts: list[pt.InputFact]) -> dict[str, str]:
    shas: dict[str, str] = {}
    for fact in facts:
        shas[fact.bundle_manifest] = fact.bundle_manifest_sha256
    return shas


# ---------------------------------------------------------------------------
# 1. PROTOCOL section 11 posterior-predictive coverage
# ---------------------------------------------------------------------------


def build_posterior_predictive(root: Path, shas: dict[str, str]) -> pt.Table:
    table = pt.Table(path=TABLE_FILES[0])
    rel = f"{PP}/categories.csv"
    manifest = f"{PP}/MANIFEST.json"
    cats = _csv(root, rel)
    index = _csv(root, f"{PP}/index.csv")
    failures = _csv(root, f"{PP}/failures.csv")
    pp_manifest = _json(root, f"{PP}/MANIFEST.json")
    cal_cells = _csv(root, f"{CAL}/cells.csv")

    if len(cats) != 6 or sorted(int(v) for v in cats["category"]) != [1, 2, 3, 4, 5, 6]:
        raise BuildError(f"{rel}: expected categories 1..6")
    if len(failures) != 0:
        raise BuildError(f"{PP}/failures.csv: expected header-only, got {len(failures)} rows")
    if len(index) != int(pp_manifest["counts"]["payload_rows"]):
        raise BuildError(f"{PP}/index.csv: row count disagrees with MANIFEST counts.payload_rows")
    status_counts = cats["status"].value_counts().to_dict()
    expected_status = pp_manifest["counts"]["category_status_counts"]
    if {k: int(v) for k, v in status_counts.items()} != {k: int(v) for k, v in expected_status.items() if int(v)}:
        raise BuildError(f"{rel}: status counts disagree with MANIFEST counts.category_status_counts")
    for cat_id in (3, 6):
        row = cats[cats["category"] == cat_id]
        if len(row) != 1 or str(row.iloc[0]["status"]) != "absent":
            raise BuildError(f"{rel}: category {cat_id} is not committed as absent")

    rows: list[list] = []
    for _, r in cats.sort_values("category").iterrows():
        cat_id = _as_int(r["category"], f"{rel}:category")
        row_name = f"category_{cat_id}"
        requirement = str(r["requirement"]).rstrip(";").strip()
        requirement = requirement.split(". ", 1)[-1] if requirement[:1].isdigit() else requirement
        status = str(r["status"])
        n_cells = _as_int(r["n_cells"], f"{rel}:category {cat_id}:n_cells")
        cases_value = r["n_cases"]
        if pd.isna(cases_value):
            n_cases_item = pt.MissingCell(
                table=table.path,
                row=row_name,
                col="n_cases",
                reason="categories.csv (blank)",
                missing_artifact=f"{rel} (n_cases blank)",
                detail=(
                    f"{Path(rel).name} leaves n_cases blank for category {cat_id}, "
                    "which is counted in cells not cases; no number is invented"
                ),
            )
            pt.add_gap(table, n_cases_item)
            cases_rendered = n_cases_item.latex()
        else:
            cases_rendered = str(_as_int(cases_value, f"{rel}:category {cat_id}:n_cases"))
        rows.append(
            [
                str(cat_id),
                tex(requirement),
                tex(status),
                str(n_cells),
                cases_rendered,
            ]
        )

    stocks_panel = index[index["study"] == "stocks"]
    smart_panel = index[index["study"] == "smart_home"]
    n_stocks = len(stocks_panel)
    n_smart = len(smart_panel)
    n_total = len(index)
    if n_total != int(pp_manifest["counts"]["cells_complete"]):
        raise BuildError(f"{PP}/index.csv: cell count disagrees with MANIFEST counts.cells_complete")
    stock_origins = sorted(set(stocks_panel["origin_or_split"].astype(str)))
    if stock_origins != ["2023-01-01"]:
        raise BuildError(f"{PP}/index.csv: stocks origins are not the single fixed 2023-01-01")
    stocks_seeds = sorted(int(v) for v in stocks_panel["target_seed"])
    if stocks_seeds != [42, 43, 44, 45]:
        raise BuildError(f"{PP}/index.csv: stocks seeds {stocks_seeds} != [42, 43, 44, 45]")
    smart_seeds = sorted({int(v) for v in smart_panel["target_seed"]})
    if smart_seeds != [42]:
        raise BuildError(f"{PP}/index.csv: smart-home seeds {smart_seeds} != [42]")
    distinct_smart_sets = len(
        {(str(r["config"]), str(r["sha256"])) for _, r in smart_panel.iterrows()}
    )
    if distinct_smart_sets != 4 or n_smart != 6:
        raise BuildError(
            f"{PP}/index.csv: expected 6 smart-home cells = 4 distinct data/config sets, "
            f"got {n_smart} cells / {distinct_smart_sets} sets"
        )
    # primary and origin_apr must be byte-identical per config
    for config, group in smart_panel.groupby("config"):
        by_split = group.set_index("origin_or_split")["sha256"].to_dict()
        if by_split.get("primary") != by_split.get("origin_apr"):
            raise BuildError(f"{PP}/index.csv: {config} primary/origin_apr payloads differ")

    # MAP-only coverage: counts from the committed calibration cells census.
    sec11_stocks = cal_cells[
        (cal_cells["study"] == "stocks") & (cal_cells["panel"] == "section11_stocks")
    ]
    sec11_smart = cal_cells[
        (cal_cells["study"] == "smart_home")
        & (cal_cells["panel"] == "section11_smart_home")
    ]
    n_origins_stocks = sec11_stocks["origin_or_split"].nunique()
    n_seeds_smart = sec11_smart["target_seed"].nunique()
    map_only_origins = n_origins_stocks - len(stock_origins)
    map_only_seeds = n_seeds_smart - len(smart_seeds)
    if map_only_origins < 0 or map_only_seeds < 0:
        raise BuildError(f"{PP}/index.csv: panel coverage exceeds frozen grid")

    table.text = render(
        table,
        ["category", "PROTOCOL requirement", "status", "cells", "cases"],
        rows,
        "llrrr",
        "tab:posterior_predictive",
        "PROTOCOL section 11 six-category coverage: partial mean-field ADVI panel only",
        f"{PP}/categories.csv + index.csv (bundle MANIFEST {shas[manifest]}); "
        "counts are integers; blank case counts are visible gaps",
        extra_blocks=[
            (
                "\\multicolumn{5}{l}{\\emph{Panel: "
                f"{n_total} cells = {n_stocks} stocks at {tex(stock_origins[0])} "
                f"(target seeds {', '.join(str(s) for s in stocks_seeds)}) + "
                f"{n_smart} smart-home seed-42 grid cells = {distinct_smart_sets} distinct "
                "data/config prediction sets because primary==origin_apr; "
                f"{map_only_origins}/{n_origins_stocks} stocks origins and "
                f"{map_only_seeds}/{n_seeds_smart} smart-home seeds remain MAP-only.}} \\\\"
            ),
            (
                "\\multicolumn{5}{l}{\\emph{Mean-field diagonal ADVI approximation, not a NUTS posterior; "
                "categories 3 (probabilistic baseline) and 6 (covariance-capable source) are absent; "
                "no full-panel, convergence or calibrated-interval validity claim.}} \\\\"
            ),
        ],
    )
    table.meta = {
        "n_cells": n_total,
        "distinct_smart_sets": distinct_smart_sets,
        "map_only_origins": map_only_origins,
    }
    return table


# ---------------------------------------------------------------------------
# 2. Calibration stored-artifact summary
# ---------------------------------------------------------------------------


def _calibration_seed_map(cells: pd.DataFrame, rel: str) -> dict[tuple, int]:
    canon = cells[
        (cells["role"] == "canonical") & (cells["artifact_class"] == "posterior_predictive")
    ]
    mapping: dict[tuple, int] = {}
    for _, r in canon.iterrows():
        key = (str(r["study"]), str(r["origin_or_split"]), str(r["config"]))
        seed = _as_int(r["target_seed"], f"{rel}:target_seed for {key}")
        if key in mapping and mapping[key] != seed:
            raise BuildError(f"{rel}: two canonical target_seed values for {key}")
        mapping[key] = seed
    if len(mapping) != 8:
        raise BuildError(f"{rel}: expected 8 canonical scored sets, got {len(mapping)}")
    return mapping


def _one(df: pd.DataFrame, mask, label: str, rel: str) -> pd.Series:
    hit = df[mask]
    if len(hit) != 1:
        raise BuildError(f"{rel}: expected exactly one row for {label}, got {len(hit)}")
    return hit.iloc[0]


def build_calibration(root: Path, shas: dict[str, str]) -> pt.Table:
    table = pt.Table(path=TABLE_FILES[1])
    manifest = f"{CAL}/MANIFEST.json"
    cal_manifest = _json(root, f"{CAL}/MANIFEST.json")
    cov_rel = f"{CAL}/coverage_summary.csv"
    sh_rel = f"{CAL}/sharpness_summary.csv"
    cr_rel = f"{CAL}/crps_summary.csv"
    lg_rel = f"{CAL}/log_score_summary.csv"
    pit_rel = f"{CAL}/pit_summary.csv"
    acc_rel = f"{CAL}/accounting.csv"
    gaps_rel = f"{CAL}/protocol_gaps.csv"
    cov = _csv(root, cov_rel)
    sharp = _csv(root, sh_rel)
    crps = _csv(root, cr_rel)
    logsc = _csv(root, lg_rel)
    pit = _csv(root, pit_rel)
    accounting = _csv(root, acc_rel)
    gaps = _csv(root, gaps_rel)
    cells = _csv(root, f"{CAL}/cells.csv")
    failures = _csv(root, f"{CAL}/failures.csv")

    if len(failures) != 0:
        raise BuildError(f"{CAL}/failures.csv: expected header-only, got {len(failures)} rows")
    if len(gaps) != 13:
        raise BuildError(f"{gaps_rel}: expected 13 protocol gaps, got {len(gaps)}")
    primary_level = float(cal_manifest["thresholds"]["primary_level"])
    if primary_level != 0.95:
        raise BuildError(f"{manifest}: primary_level {primary_level} != 0.95")
    keys = ["study", "origin_or_split", "artifact_class", "config", "prior_regime"]
    target = cov[
        (cov["horizon_bin"] == "all")
        & (cov["nominal_level"].astype(float) == primary_level)
    ].copy()
    if len(target) != 8:
        raise BuildError(f"{cov_rel}: expected 8 canonical all-horizon primary-level rows, got {len(target)}")
    expected_sets = {
        (str(r["study"]), str(r["origin_or_split"]), str(r["config"]))
        for _, r in target.iterrows()
    }
    seed_map = _calibration_seed_map(cells, f"{CAL}/cells.csv")
    if expected_sets != set(seed_map):
        raise BuildError(f"{cov_rel}: canonical summary sets disagree with cells.csv canonical sets")
    target = target.sort_values(["study", "origin_or_split", "config"]).reset_index(drop=True)

    rows: list[list] = []
    for _, r in target.iterrows():
        study, split, _artifact_class, config, _prior = (str(r[k]) for k in keys)
        row_name = f"calibration/{study}/{split}/{config}"
        config_idx = config or "all"
        base_mask = (
            (cov["study"] == study) & (cov["origin_or_split"] == split)
            & (cov["config"] == config) & (cov["horizon_bin"] == "all")
        )
        base = _one(cov, base_mask & (cov["nominal_level"].astype(float) == primary_level), row_name, cov_rel)
        sharp_row = _one(
            sharp,
            (sharp["study"] == study) & (sharp["origin_or_split"] == split)
            & (sharp["config"] == config) & (sharp["horizon_bin"] == "all")
            & (sharp["nominal_level"].astype(float) == primary_level),
            row_name, sh_rel,
        )
        crps_row = _one(
            crps,
            (crps["study"] == study) & (crps["origin_or_split"] == split)
            & (crps["config"] == config) & (crps["horizon_bin"] == "all"),
            row_name, cr_rel,
        )
        log_row = _one(
            logsc,
            (logsc["study"] == study) & (logsc["origin_or_split"] == split)
            & (logsc["config"] == config) & (logsc["horizon_bin"] == "all"),
            row_name, lg_rel,
        )
        pit_row = _one(
            pit,
            (pit["study"] == study) & (pit["origin_or_split"] == split)
            & (pit["config"] == config) & (pit["horizon_bin"] == "all"),
            row_name, pit_rel,
        )
        seed = seed_map[(study, split, config or "")]
        n_points = _as_int(base["n_points"], f"{cov_rel}:{row_name}:n_points")
        rows.append(
            [
                tex(study),
                tex(split),
                ident(config_idx),
                str(n_points),
                cell(table, cov_rel, row_name, "nominal_level",
                     _as_num(base["nominal_level"], f"{cov_rel}:{row_name}:nominal_level"), 2,
                     f"calibration primary nominal level for {row_name} ({cov_rel} column nominal_level)",
                     config=config, seed=seed),
                cell(table, cov_rel, row_name, "empirical_coverage",
                     _as_num(base["empirical_coverage"], f"{cov_rel}:{row_name}:empirical_coverage"), 4,
                     f"calibration empirical coverage for {row_name} ({cov_rel} column empirical_coverage)",
                     config=config, seed=seed),
                cell(table, cov_rel, row_name, "overconfidence_delta",
                     _as_num(base["overconfidence_delta"], f"{cov_rel}:{row_name}:overconfidence_delta"), 4,
                     f"calibration overconfidence delta = nominal - empirical for {row_name} "
                     f"({cov_rel} column overconfidence_delta)",
                     config=config, seed=seed),
                cell(table, sh_rel, row_name, "width_mean",
                     _as_num(sharp_row["width_mean"], f"{sh_rel}:{row_name}:width_mean"), 3,
                     f"calibration mean interval width at primary level for {row_name} "
                     f"({sh_rel} column width_mean)",
                     config=config, seed=seed),
                cell(table, cr_rel, row_name, "crps_mean",
                     _as_num(crps_row["crps_mean"], f"{cr_rel}:{row_name}:crps_mean"), 3,
                     f"calibration CRPS mean for {row_name} ({cr_rel} column crps_mean)",
                     config=config, seed=seed),
                cell(table, cr_rel, row_name, "crps_q25",
                     _as_num(crps_row["crps_q25"], f"{cr_rel}:{row_name}:crps_q25"), 3,
                     f"calibration CRPS q25 for {row_name} ({cr_rel} column crps_q25)",
                     config=config, seed=seed),
                cell(table, cr_rel, row_name, "crps_q75",
                     _as_num(crps_row["crps_q75"], f"{cr_rel}:{row_name}:crps_q75"), 3,
                     f"calibration CRPS q75 for {row_name} ({cr_rel} column crps_q75)",
                     config=config, seed=seed),
                cell(table, lg_rel, row_name, "log_score_mean",
                     _as_num(log_row["log_score_mean"], f"{lg_rel}:{row_name}:log_score_mean"), 3,
                     f"calibration conditional log-score mean for {row_name} "
                     f"({lg_rel} column log_score_mean)",
                     config=config, seed=seed),
                cell(table, lg_rel, row_name, "log_score_q25",
                     _as_num(log_row["log_score_q25"], f"{lg_rel}:{row_name}:log_score_q25"), 3,
                     f"calibration conditional log-score q25 for {row_name} "
                     f"({lg_rel} column log_score_q25)",
                     config=config, seed=seed),
                cell(table, lg_rel, row_name, "log_score_q75",
                     _as_num(log_row["log_score_q75"], f"{lg_rel}:{row_name}:log_score_q75"), 3,
                     f"calibration conditional log-score q75 for {row_name} "
                     f"({lg_rel} column log_score_q75)",
                     config=config, seed=seed),
                cell(table, pit_rel, row_name, "pit_mean",
                     _as_num(pit_row["pit_mean"], f"{pit_rel}:{row_name}:pit_mean"), 4,
                     f"calibration PIT mean descriptor for {row_name} ({pit_rel} column pit_mean)",
                     config=config, seed=seed),
                cell(table, pit_rel, row_name, "max_bin_deviation",
                     _as_num(pit_row["max_bin_deviation"], f"{pit_rel}:{row_name}:max_bin_deviation"), 4,
                     f"calibration PIT maximum bucket deviation descriptor for {row_name} "
                     f"({pit_rel} column max_bin_deviation)",
                     config=config, seed=seed),
            ]
        )

    def accounting_value(scope: str, item: str) -> int:
        hit = accounting[(accounting["scope"] == scope) & (accounting["item"] == item)]
        if len(hit) != 1:
            raise BuildError(f"{acc_rel}: expected one row for {scope}/{item}")
        expected = _as_int(hit.iloc[0]["expected"], f"{acc_rel}:{item}:expected")
        observed = _as_int(hit.iloc[0]["observed"], f"{acc_rel}:{item}:observed")
        if expected != observed:
            raise BuildError(f"{acc_rel}: {item} expected {expected} != observed {observed}")
        return observed

    n_cells = accounting_value("main_census", "predictive_cells")
    n_files = accounting_value("main_census", "predictive_and_per_horizon_files")
    n_sets = accounting_value("main_census", "canonical_distinct_sets")
    n_dups = accounting_value("main_census", "duplicate_cells")
    n_scored = accounting_value("artifact_class", "class_a_scored_cells")
    n_scored_sets = _as_int(
        cal_manifest["counts"]["scored_canonical_sets"], f"{manifest}:counts.scored_canonical_sets"
    )
    if n_scored_sets != 8:
        raise BuildError(f"{manifest}: scored_canonical_sets is not 8")
    n_unscored = accounting_value("artifact_class", "class_b_accounted_not_scored")
    n_stocks_11 = accounting_value("panel:section11", "cells")
    n_smart_11 = accounting_value("panel:section11_smart_home", "cells")
    n_pp = accounting_value("panel:posterior_predictive", "cells")
    if n_cells != n_stocks_11 + n_smart_11 + n_pp:
        raise BuildError(f"{acc_rel}: panel census does not sum to predictive_cells")
    if n_scored + n_unscored != n_cells:
        raise BuildError(f"{acc_rel}: artifact classes do not sum to predictive_cells")
    if len(cells) != n_cells:
        raise BuildError(f"{CAL}/cells.csv: row count disagrees with accounting predictive_cells")

    table.text = render(
        table,
        [
            "study",
            "split",
            "config",
            "points",
            "nominal",
            "empirical",
            "overconf.",
            "width mean",
            "CRPS mean",
            "CRPS q25",
            "CRPS q75",
            "log mean",
            "log q25",
            "log q75",
            "PIT mean",
            "PIT max dev",
        ],
        rows,
        "lllrrrrrrrrrrrr",
        "tab:calibration",
        "Stored-artifact calibration on the partial 10-cell mean-field ADVI posterior-predictive panel",
        f"{cov_rel}, sharpness_summary.csv, crps_summary.csv, log_score_summary.csv, "
        f"pit_summary.csv, protocol_gaps.csv, accounting.csv, cells.csv "
        f"(bundle MANIFEST {shas[manifest]})",
        extra_blocks=[
            (
                "\\multicolumn{16}{l}{\\emph{Panel: "
                f"{n_cells} cells / {n_files} files accounted = {n_stocks_11} stocks section11 MAP + "
                f"{n_smart_11} section11\\_smart\\_home MAP + {n_pp} posterior\\_predictive; "
                f"{n_scored} ADVI cells / {n_scored_sets} canonical sets scored descriptively "
                f"({n_sets} canonical distinct sets overall; {n_dups} duplicated origin_apr cells deduped); {n_unscored} MAP "
                "map\\_residual\\_heuristic cells accounted\\_not\\_scored\\_artifact\\_class; "
                f"{len(gaps)} protocol gaps; 0 silent drops.}} \\\\"
            ),
            (
                "\\multicolumn{16}{l}{\\emph{All-horizon canonical sets at the primary nominal level; "
                "points within a cell are dependent (shared fitted model, overlapping horizons/dates); "
                "mean-field ADVI is not a NUTS posterior; descriptive only, no full-panel/NUTS/"
                "calibrated-interval validity or significance claim.}} \\\\"
            ),
        ],
    )
    table.meta = {
        "cells": n_cells,
        "files": n_files,
        "scored": n_scored,
        "canonical_sets": n_sets,
        "unscored": n_unscored,
        "protocol_gaps": len(gaps),
    }
    return table


# ---------------------------------------------------------------------------
# 3. Four-arm retrospective development ablation
# ---------------------------------------------------------------------------


def build_four_arm(root: Path, shas: dict[str, str]) -> pt.Table:
    table = pt.Table(path=TABLE_FILES[2])
    manifest = f"{FOUR}/MANIFEST.json"
    arm_rel = f"{FOUR}/arm_summary.csv"
    con_rel = f"{FOUR}/contrast_summary.csv"
    arms = _csv(root, arm_rel).sort_values("arm_id").reset_index(drop=True)
    contrasts = _csv(root, con_rel)
    accounting = _csv(root, f"{FOUR}/accounting.csv")
    failures = _csv(root, f"{FOUR}/failures.csv")
    payload = _json(root, manifest)

    if len(failures) != 0:
        raise BuildError(f"{FOUR}/failures.csv: expected header-only, got {len(failures)} rows")
    if len(arms) != int(payload["counts"]["arms"]) or len(arms) != 4:
        raise BuildError(f"{arm_rel}: expected 4 arm rows")
    if len(contrasts) != int(payload["counts"]["contrast_summary_rows"]) or len(contrasts) != 7:
        raise BuildError(f"{con_rel}: expected 7 contrast rows")
    if len(accounting) != int(payload["counts"]["cells_complete"]) or len(accounting) != 96:
        raise BuildError(f"{FOUR}/accounting.csv: expected 96 complete cell rows")
    units = {_as_int(v, f"{arm_rel}:n_units") for v in arms["n_units"]}
    if units != {int(payload["counts"]["units_per_arm"])}:
        raise BuildError(f"{arm_rel}: arm unit counts disagree with MANIFEST counts.units_per_arm")
    n_origins = len(set(accounting["origin"].astype(str)))
    if n_origins != int(payload["counts"]["origins"]):
        raise BuildError(f"{FOUR}/accounting.csv: origin count disagrees with MANIFEST")
    n_units = units.pop()

    arm_rows: list[list] = []
    for _, r in arms.iterrows():
        arm_id = _as_int(r["arm_id"], f"{arm_rel}:arm_id")
        config = str(r["config"])
        row_name = f"arm/{arm_id}_{config}"
        arm_rows.append(
            [
                str(arm_id),
                ident(config),
                str(_as_int(r["n_units"], f"{arm_rel}:{row_name}:n_units")),
                cell(table, arm_rel, row_name, "median", _as_num(r["median"], f"{arm_rel}:{row_name}:median"), 3,
                     f"four-arm post-hoc development median Relative MAE, arm {arm_id} {config} "
                     f"({arm_rel} column median)", config=config),
                cell(table, arm_rel, row_name, "mean", _as_num(r["mean"], f"{arm_rel}:{row_name}:mean"), 3,
                     f"four-arm post-hoc development mean Relative MAE, arm {arm_id} {config} "
                     f"({arm_rel} column mean)", config=config),
                cell(table, arm_rel, row_name, "q1", _as_num(r["q1"], f"{arm_rel}:{row_name}:q1"), 3,
                     f"four-arm post-hoc development lower quartile, arm {arm_id} {config} "
                     f"({arm_rel} column q1)", config=config),
                cell(table, arm_rel, row_name, "q3", _as_num(r["q3"], f"{arm_rel}:{row_name}:q3"), 3,
                     f"four-arm post-hoc development upper quartile, arm {arm_id} {config} "
                     f"({arm_rel} column q3)", config=config),
                cell(table, arm_rel, row_name, "prop_below_1", _as_num(r["prop_below_1"], f"{arm_rel}:{row_name}:prop_below_1"), 4,
                     f"four-arm post-hoc development share of units with Relative MAE < 1, "
                     f"arm {arm_id} {config} ({arm_rel} column prop_below_1)", config=config),
            ]
        )

    contrast_rows: list[list] = []
    for _, r in contrasts.iterrows():
        cid = str(r["contrast_id"])
        row_name = f"contrast/{cid}"
        contrast_rows.append(
            [
                ident(cid),
                "$" + tex(str(r["formula"])) + "$",
                str(_as_int(r["n_paired_units"], f"{con_rel}:{row_name}:n_paired_units")),
                str(_as_int(r["n_origins"], f"{con_rel}:{row_name}:n_origins")),
                cell(table, con_rel, row_name, "median_diff", _as_num(r["median_diff"], f"{con_rel}:{row_name}:median_diff"), 3,
                     f"four-arm descriptive contrast median difference, {cid} "
                     f"({con_rel} column median_diff)", config=cid),
                cell(table, con_rel, row_name, "mean_diff", _as_num(r["mean_diff"], f"{con_rel}:{row_name}:mean_diff"), 3,
                     f"four-arm descriptive contrast mean difference, {cid} "
                     f"({con_rel} column mean_diff)", config=cid),
                cell(table, con_rel, row_name, "q1_diff", _as_num(r["q1_diff"], f"{con_rel}:{row_name}:q1_diff"), 3,
                     f"four-arm descriptive contrast lower quartile difference, {cid} "
                     f"({con_rel} column q1_diff)", config=cid),
                cell(table, con_rel, row_name, "q3_diff", _as_num(r["q3_diff"], f"{con_rel}:{row_name}:q3_diff"), 3,
                     f"four-arm descriptive contrast upper quartile difference, {cid} "
                     f"({con_rel} column q3_diff)", config=cid),
                cell(table, con_rel, row_name, "prop_diff_lt_0", _as_num(r["prop_diff_lt_0"], f"{con_rel}:{row_name}:prop_diff_lt_0"), 4,
                     f"four-arm descriptive contrast share of paired units with diff < 0, {cid} "
                     f"({con_rel} column prop_diff_lt_0)", config=cid),
            ]
        )

    # Frozen-config non-factorial disclosure from the committed MANIFEST arms block.
    arm_defs = {int(a["arm_id"]): a for a in payload["arms"]}
    confound_lines: list[str] = []
    for arm_id in sorted(arm_defs):
        fields = arm_defs[arm_id]["fields"]
        pooling = str(fields.get("lt_pool"))
        lt_loss = "on" if float(fields.get("lt_loss_factor", 0.0)) != 0.0 else "off"
        context_group = "yes" if bool(fields.get("include_context_group")) else "no"
        tune = str(fields.get("tune_method") if fields.get("tune_method") is not None else "none")
        active = str(arm_defs[arm_id].get("effective_trend_potential", ""))
        confound_lines.append(
            f"arm {arm_id} {tex(fields.get('name'))}: pooling={tex(pooling)}, "
            f"lt\\_loss\\_factor={lt_loss}, context\\_group={context_group}, "
            f"tune\\_method={tex(tune)}, trend potential={tex(active)}"
        )
    first = render(
        table,
        ["arm", "config", "n units", "median", "mean", "Q1", "Q3", "share $<1$"],
        arm_rows,
        "llrrrrrr",
        "tab:four_arm_arms",
        f"Four-arm post-hoc retrospective development ablation ({n_units} units per arm)",
        f"{arm_rel} + contrast_summary.csv + accounting.csv (bundle MANIFEST {shas[manifest]})",
    )
    second = pt.render_table(
        table,
        ["contrast", "formula", "n paired", "origins", "median diff", "mean diff", "Q1 diff", "Q3 diff", "share diff $<0$"],
        contrast_rows,
        "llrrrrrrr",
        "tab:four_arm_contrasts",
        "Pre-declared post-hoc descriptive contrasts (formula minus comparator)",
        f"{con_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    notes = (
        "\n".join(
            [
                "% non-factorial frozen-arm fields (four_arm/MANIFEST.json:arms):",
                *[f"%   {line}" for line in confound_lines],
            ]
        )
        + "\n"
        + "\\begin{tabular}{l}\n\\hline\n"
        + "\\multicolumn{1}{l}{\\emph{Frozen-config non-factorial confounds: pooling (individual vs partial), "
        + "lt\\_loss\\_factor (inert in arms 1 and 3 because tune\\_method is none), context group only in arms 3--4, "
        + "tune\\_method only in arms 2 and 4; combined\\_minus\\_context\\_group toggles tune\\_method "
        + "(transferred prior + active trend potential), not prior-only.}} \\\\\n"
        + "\\multicolumn{1}{l}{\\emph{"
        + f"{n_units} units per arm are dependent across {n_origins} overlapping development origins "
        + f"({_as_int(payload['counts']['series'], 'four_arm:series')} repeated series, 365-day horizons); "
        + "post-hoc descriptive retrospective development analysis only; no confirmation, causal, "
        + "interaction or significance claim.}} \\\\\n"
        + "\\hline\n\\end{tabular}\n"
    )
    table.text = first + "\n" + second + "\n" + notes
    table.meta = {"units_per_arm": n_units, "origins": n_origins}
    return table


# ---------------------------------------------------------------------------
# 4. Negative-transfer regimes
# ---------------------------------------------------------------------------


def build_negative_transfer(root: Path, shas: dict[str, str]) -> pt.Table:
    table = pt.Table(path=TABLE_FILES[3])
    manifest = f"{NEGT}/MANIFEST.json"
    pair_rel = f"{NEGT}/summary_by_pair.csv"
    regime_rel = f"{NEGT}/regime_summary.csv"
    pairs = _csv(root, pair_rel)
    regimes = _csv(root, regime_rel)
    accounting = _csv(root, f"{NEGT}/accounting.csv")
    failures = _csv(root, f"{NEGT}/failures.csv")
    payload = _json(root, manifest)

    if len(failures) != 0:
        raise BuildError(f"{NEGT}/failures.csv: expected header-only, got {len(failures)} rows")
    if len(pairs) != int(payload["counts"]["pairs"]) or len(pairs) != 2:
        raise BuildError(f"{pair_rel}: expected 2 pair rows")
    if len(regimes) != int(payload["counts"]["regime_rows"]) or len(regimes) != 16:
        raise BuildError(f"{regime_rel}: expected 16 regime rows")
    if not all(_bool(v, f"{NEGT}/accounting.csv:accounting_pass") for v in accounting["accounting_pass"]):
        raise BuildError(f"{NEGT}/accounting.csv: accounting_pass is not true for every pair")

    pair_rows: list[list] = []
    pair_units: dict[str, int] = {}
    for _, r in pairs.iterrows():
        pid = str(r["pair_id"])
        row_name = f"pair/{pid}"
        n_units = _as_int(r["n_units"], f"{pair_rel}:{row_name}:n_units")
        pair_units[pid] = n_units
        pair_rows.append(
            [
                ident(pid),
                ident(str(r["transfer_config"])) + "$-$" + ident(str(r["comparator_config"])),
                str(n_units),
                str(_as_int(r["n_origins"], f"{pair_rel}:{row_name}:n_origins")),
                str(_as_int(r["n_series"], f"{pair_rel}:{row_name}:n_series")),
                cell(table, pair_rel, row_name, "negative_transfer_rate",
                     _as_num(r["negative_transfer_rate"], f"{pair_rel}:{row_name}:negative_transfer_rate"), 4,
                     f"negative-transfer rate for frozen pair {pid} ({pair_rel} column negative_transfer_rate)",
                     config=str(r["transfer_config"])),
                cell(table, pair_rel, row_name, "prop_transfer_better",
                     _as_num(r["prop_transfer_better"], f"{pair_rel}:{row_name}:prop_transfer_better"), 4,
                     f"share of paired units where transfer is better for frozen pair {pid} "
                     f"({pair_rel} column prop_transfer_better)", config=str(r["transfer_config"])),
                cell(table, pair_rel, row_name, "transfer_median_rel_mae",
                     _as_num(r["transfer_median_rel_mae"], f"{pair_rel}:{row_name}:transfer_median_rel_mae"), 4,
                     f"transfer-arm median Relative MAE for frozen pair {pid} "
                     f"({pair_rel} column transfer_median_rel_mae)", config=str(r["transfer_config"])),
                cell(table, pair_rel, row_name, "comparator_median_rel_mae",
                     _as_num(r["comparator_median_rel_mae"], f"{pair_rel}:{row_name}:comparator_median_rel_mae"), 4,
                     f"comparator-arm median Relative MAE for frozen pair {pid} "
                     f"({pair_rel} column comparator_median_rel_mae)", config=str(r["transfer_config"])),
                cell(table, pair_rel, row_name, "diff_median",
                     _as_num(r["diff_median"], f"{pair_rel}:{row_name}:diff_median"), 4,
                     f"median paired difference for frozen pair {pid} ({pair_rel} column diff_median)",
                     config=str(r["transfer_config"])),
                cell(table, pair_rel, row_name, "diff_q25",
                     _as_num(r["diff_q25"], f"{pair_rel}:{row_name}:diff_q25"), 4,
                     f"paired difference lower quartile for frozen pair {pid} ({pair_rel} column diff_q25)",
                     config=str(r["transfer_config"])),
                cell(table, pair_rel, row_name, "diff_q75",
                     _as_num(r["diff_q75"], f"{pair_rel}:{row_name}:diff_q75"), 4,
                     f"paired difference upper quartile for frozen pair {pid} ({pair_rel} column diff_q75)",
                     config=str(r["transfer_config"])),
            ]
        )

    regime_rows: list[list] = []
    for _, r in regimes.iterrows():
        pid = str(r["pair_id"])
        dim = str(r["dimension"])
        level = str(r["level"])
        row_name = f"regime/{pid}/{dim}/{level}"
        n_units = _as_int(r["n_units"], f"{regime_rel}:{row_name}:n_units")
        regime_rows.append(
            [
                ident(pid),
                tex(dim),
                tex(level),
                str(n_units),
                str(_as_int(r["n_origins"], f"{regime_rel}:{row_name}:n_origins")),
                cell(table, regime_rel, row_name, "negative_transfer_rate",
                     _as_num(r["negative_transfer_rate"], f"{regime_rel}:{row_name}:negative_transfer_rate"), 4,
                     f"negative-transfer rate for {pid} regime {dim}={level} "
                     f"({regime_rel} column negative_transfer_rate)", config=str(r["transfer_config"])),
                cell(table, regime_rel, row_name, "prop_transfer_better",
                     _as_num(r["prop_transfer_better"], f"{regime_rel}:{row_name}:prop_transfer_better"), 4,
                     f"share transfer better for {pid} regime {dim}={level} "
                     f"({regime_rel} column prop_transfer_better)", config=str(r["transfer_config"])),
                cell(table, regime_rel, row_name, "diff_median",
                     _as_num(r["diff_median"], f"{regime_rel}:{row_name}:diff_median"), 4,
                     f"median paired difference for {pid} regime {dim}={level} "
                     f"({regime_rel} column diff_median)", config=str(r["transfer_config"])),
                cell(table, regime_rel, row_name, "diff_q25",
                     _as_num(r["diff_q25"], f"{regime_rel}:{row_name}:diff_q25"), 4,
                     f"paired difference lower quartile for {pid} regime {dim}={level} "
                     f"({regime_rel} column diff_q25)", config=str(r["transfer_config"])),
                cell(table, regime_rel, row_name, "diff_q75",
                     _as_num(r["diff_q75"], f"{regime_rel}:{row_name}:diff_q75"), 4,
                     f"paired difference upper quartile for {pid} regime {dim}={level} "
                     f"({regime_rel} column diff_q75)", config=str(r["transfer_config"])),
            ]
        )
    # Partition gate: each dimension's levels sum to the pair n_units and the
    # pair row equals the level sums.
    for pid, pair_unit_count in pair_units.items():
        sub = regimes[regimes["pair_id"] == pid]
        for dim, group in sub.groupby("dimension"):
            if int(group["n_units"].sum()) != pair_unit_count:
                raise BuildError(f"{regime_rel}: {pid}/{dim} level n_units do not sum to pair n_units")
            pr = pairs[pairs["pair_id"] == pid].iloc[0]
            for col in ("negative_transfer_rate", "prop_transfer_better"):
                weighted = float((group["n_units"] * group[col].astype(float)).sum() / group["n_units"].sum())
                if abs(weighted - float(pr[col])) > 1e-9:
                    raise BuildError(f"{regime_rel}: {pid}/{dim} weighted {col} disagrees with pair row")
    labels = payload.get("labels", {})
    for key in (
        "formal_significance_claim",
        "heterogeneity_or_between_regime_contrast_claim",
        "new_confirmation_claim",
        "selection_or_ranking",
        "uncertainty_or_calibration_claim",
        "seed_claim",
    ):
        if labels.get(key) is not False:
            raise BuildError(f"{manifest}: labels.{key} is not false")
    if labels.get("high_weight_list_not_point_in_time") is not True:
        raise BuildError(f"{manifest}: labels.high_weight_list_not_point_in_time is not true")
    if labels.get("outcome_blind_regime_rules") is not True:
        raise BuildError(f"{manifest}: labels.outcome_blind_regime_rules is not true")

    first = render(
        table,
        ["pair", "transfer$-$comparator", "units", "origins", "series", "neg-transfer rate",
         "prop transfer better", "transfer median", "comparator median", "median diff",
         "diff Q25", "diff Q75"],
        pair_rows,
        "llrrrrrrrrrr",
        "tab:negative_transfer_pairs",
        "Frozen confirmation finalist pairs: post-hoc descriptive negative-transfer rates",
        f"{pair_rel} + regime_summary.csv + accounting.csv (bundle MANIFEST {shas[manifest]})",
    )
    second = pt.render_table(
        table,
        ["pair", "dimension", "level", "units", "origins", "neg-transfer rate",
         "prop transfer better", "median diff", "diff Q25", "diff Q75"],
        regime_rows,
        "lllrrrrrrr",
        "tab:negative_transfer_regimes",
        "Pre-declared outcome-blind regime strata (origin block, coverage stratum, high-weight vs other)",
        f"{regime_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    n_origins = _as_int(payload["counts"]["origins"], f"{manifest}:origins")
    n_blocks = _as_int(payload["counts"]["origin_blocks"], f"{manifest}:origin_blocks")
    n_series = _as_int(payload["counts"]["series_per_pair"], f"{manifest}:series_per_pair")
    table.text = first + "\n" + second + "\n" + (
        "\\begin{tabular}{l}\n\\hline\n"
        + "\\multicolumn{1}{l}{\\emph{Post-hoc descriptive analysis of already-observed frozen confirmation outcomes; "
        + f"{pair_units['pair_0']} paired units per pair are dependent ({n_series} repeated series, "
        + f"{n_origins} monthly origins with overlapping 365-day horizons, {n_blocks} half-year origin blocks); "
        + "the frozen high-weight list is an approximate, non-point-in-time mega-cap proxy; ties are neither "
        + "negative nor better.}} \\\\\n"
        + "\\multicolumn{1}{l}{\\emph{No significance test, confidence interval, between-regime contrast/heterogeneity, "
        + "selection, ranking, re-scoring, calibration, coverage, CRPS, PIT, sharpness, covariance, seed-distribution, "
        + "section-11 or new-confirmation claim.}} \\\\\n"
        + "\\hline\n\\end{tabular}\n"
    )
    table.meta = {"units_per_pair": pair_units.get("pair_0", 0)}
    return table


# ---------------------------------------------------------------------------
# 5. Negative-control sensitivity (S&P overlap)
# ---------------------------------------------------------------------------


def build_negative_control(root: Path, shas: dict[str, str]) -> pt.Table:
    table = pt.Table(path=TABLE_FILES[4])
    manifest = f"{NEGC}/MANIFEST.json"
    arm_rel = f"{NEGC}/summary_by_arm.csv"
    pair_rel = f"{NEGC}/paired_gold_vs_smp.json"
    block_rel = f"{NEGC}/per_origin_block_summary.csv"
    avail_rel = f"{NEGC}/availability.csv"
    arms = _csv(root, f"{NEGC}/summary_by_arm.csv").sort_values("config").reset_index(drop=True)
    paired = _json(root, f"{NEGC}/paired_gold_vs_smp.json")
    blocks = _csv(root, f"{NEGC}/per_origin_block_summary.csv")
    availability = _csv(root, f"{NEGC}/availability.csv")
    failures = _csv(root, f"{NEGC}/failures.csv")
    payload = _json(root, manifest)

    if len(failures) != 0:
        raise BuildError(f"{NEGC}/failures.csv: expected header-only, got {len(failures)} rows")
    if len(arms) != 2:
        raise BuildError(f"{arm_rel}: expected 2 arm rows")
    if len(availability) != int(payload["counts"]["origins"]):
        raise BuildError(f"{avail_rel}: availability row count disagrees with MANIFEST origins")
    if {int(v) for v in availability["n_high_weight_frozen"]} != {12}:
        raise BuildError(f"{avail_rel}: high-weight frozen count is not 12 at every origin")
    if len(blocks) != int(payload["counts"]["origin_blocks"]) or len(blocks) != 4:
        raise BuildError(f"{block_rel}: expected 4 origin-block rows")
    if int(payload["counts"]["cells_complete"]) != 2 * int(payload["counts"]["origins"]):
        raise BuildError(f"{manifest}: cells_complete is not 2 arms x origins")
    if _bool(paired.get("formal_significance_claim"), f"{pair_rel}:formal_significance_claim"):
        raise BuildError(f"{pair_rel}: formal_significance_claim must be false")
    if str(paired.get("label")) != "descriptive_only":
        raise BuildError(f"{pair_rel}: label is not descriptive_only")
    labels = payload.get("labels", {})
    if labels.get("high_weight_list_not_point_in_time") is not True:
        raise BuildError(f"{manifest}: labels.high_weight_list_not_point_in_time is not true")

    arm_rows: list[list] = []
    for _, r in arms.iterrows():
        config = str(r["config"])
        row_name = f"arm/{config}"
        arm_rows.append(
            [
                ident(config),
                str(_as_int(r["n_cells"], f"{arm_rel}:{row_name}:n_cells")),
                str(_as_int(r["n_units"], f"{arm_rel}:{row_name}:n_units")),
                str(_as_int(r["n_excluded"], f"{arm_rel}:{row_name}:n_excluded")),
                str(_as_int(r["n_failures"], f"{arm_rel}:{row_name}:n_failures")),
                cell(table, arm_rel, row_name, "median", _as_num(r["median"], f"{arm_rel}:{row_name}:median"), 4,
                     f"negative-control arm median Relative MAE, {config} ({arm_rel} column median)",
                     config=config),
                cell(table, arm_rel, row_name, "mean", _as_num(r["mean"], f"{arm_rel}:{row_name}:mean"), 4,
                     f"negative-control arm mean Relative MAE, {config} ({arm_rel} column mean)",
                     config=config),
                cell(table, arm_rel, row_name, "q1", _as_num(r["q1"], f"{arm_rel}:{row_name}:q1"), 4,
                     f"negative-control arm lower quartile, {config} ({arm_rel} column q1)",
                     config=config),
                cell(table, arm_rel, row_name, "q3", _as_num(r["q3"], f"{arm_rel}:{row_name}:q3"), 4,
                     f"negative-control arm upper quartile, {config} ({arm_rel} column q3)",
                     config=config),
                cell(table, arm_rel, row_name, "prop_below_1",
                     _as_num(r["prop_below_1"], f"{arm_rel}:{row_name}:prop_below_1"), 4,
                     f"negative-control arm share of units with Relative MAE < 1, {config} "
                     f"({arm_rel} column prop_below_1)", config=config),
            ]
        )

    seed = _as_int(paired["bootstrap"]["seed"], f"{pair_rel}:bootstrap.seed")
    row_name = "paired/gold_vs_smp"
    paired_row = [
        ident("transfer_gold$-$transfer_gold_smp"),
        str(_as_int(paired["n_paired_units"], f"{pair_rel}:n_paired_units")),
        str(_as_int(paired["arm_accounting"]["n_dropped_unpaired"], f"{pair_rel}:n_dropped_unpaired")),
        cell(table, pair_rel, row_name, "median_paired_diff",
             _as_num(paired["median_paired_diff"], f"{pair_rel}:median_paired_diff"), 4,
             f"negative-control paired median difference gold minus S&P ({pair_rel} field median_paired_diff)",
             config="paired", seed=seed),
        cell(table, pair_rel, row_name, "ci_2p5",
             _as_num(paired["ci_2p5"], f"{pair_rel}:ci_2p5"), 4,
             f"negative-control descriptive bootstrap lower percentile ({pair_rel} field ci_2p5)",
             config="paired", seed=seed),
        cell(table, pair_rel, row_name, "ci_97p5",
             _as_num(paired["ci_97p5"], f"{pair_rel}:ci_97p5"), 4,
             f"negative-control descriptive bootstrap upper percentile ({pair_rel} field ci_97p5)",
             config="paired", seed=seed),
        cell(table, pair_rel, row_name, "negative_transfer_rate",
             _as_num(paired["negative_transfer_rate"], f"{pair_rel}:negative_transfer_rate"), 4,
             f"negative-control share of paired units where gold-context is worse "
             f"({pair_rel} field negative_transfer_rate)", config="paired", seed=seed),
        cell(table, pair_rel, row_name, "prop_units_transfer_better",
             _as_num(paired["prop_units_transfer_better"], f"{pair_rel}:prop_units_transfer_better"), 4,
             f"negative-control share of paired units where gold-context is better "
             f"({pair_rel} field prop_units_transfer_better)", config="paired", seed=seed),
    ]

    block_rows: list[list] = []
    for _, r in blocks.iterrows():
        bname = str(r["origin_block"])
        rn = f"block/{bname}"
        block_rows.append(
            [
                ident(bname),
                str(_as_int(r["n_origins"], f"{block_rel}:{rn}:n_origins")),
                str(_as_int(r["n_paired_units"], f"{block_rel}:{rn}:n_paired_units")),
                cell(table, block_rel, rn, "median_rel_mae_gold",
                     _as_num(r["median_rel_mae_gold"], f"{block_rel}:{rn}:median_rel_mae_gold"), 4,
                     f"negative-control block median gold arm, {bname} ({block_rel} column median_rel_mae_gold)",
                     config="transfer_gold"),
                cell(table, block_rel, rn, "median_rel_mae_smp",
                     _as_num(r["median_rel_mae_smp"], f"{block_rel}:{rn}:median_rel_mae_smp"), 4,
                     f"negative-control block median S&P arm, {bname} ({block_rel} column median_rel_mae_smp)",
                     config="transfer_gold_smp"),
                cell(table, block_rel, rn, "median_paired_diff",
                     _as_num(r["median_paired_diff"], f"{block_rel}:{rn}:median_paired_diff"), 4,
                     f"negative-control block median paired difference, {bname} "
                     f"({block_rel} column median_paired_diff)", config="paired"),
                cell(table, block_rel, rn, "prop_gold_better",
                     _as_num(r["prop_gold_better"], f"{block_rel}:{rn}:prop_gold_better"), 4,
                     f"negative-control block share gold better, {bname} ({block_rel} column prop_gold_better)",
                     config="paired"),
                cell(table, block_rel, rn, "negative_transfer_rate",
                     _as_num(r["negative_transfer_rate"], f"{block_rel}:{rn}:negative_transfer_rate"), 4,
                     f"negative-control block negative-transfer rate, {bname} "
                     f"({block_rel} column negative_transfer_rate)", config="paired"),
            ]
        )

    n_origins = _as_int(payload["counts"]["origins"], f"{manifest}:origins")
    n_blocks = _as_int(payload["counts"]["origin_blocks"], f"{manifest}:origin_blocks")
    n_cells = _as_int(payload["counts"]["cells_complete"], f"{manifest}:cells_complete")
    n_units = _as_int(paired["n_paired_units"], f"{pair_rel}:n_paired_units")
    n_stocks = _as_int(paired["bootstrap"]["n_series"], f"{pair_rel}:bootstrap.n_series")
    first = render(
        table,
        ["arm", "cells", "units", "excluded", "failures", "median", "mean", "Q1", "Q3", "share $<1$"],
        arm_rows,
        "lrrrrrrrrr",
        "tab:negative_control_arms",
        "S&P-overlap negative-control sensitivity: two frozen arms on the 12-stock high-weight subset",
        f"{arm_rel} + paired_gold_vs_smp.json + per_origin_block_summary.csv + availability.csv "
        f"(bundle MANIFEST {shas[manifest]})",
    )
    second = pt.render_table(
        table,
        ["contrast", "n paired", "dropped", "median paired diff", "ci low", "ci high",
         "negative-transfer rate", "prop gold better"],
        [paired_row],
        "lrrrrrrr",
        "tab:negative_control_paired",
        "Paired transfer_gold minus transfer_gold_smp contrast (descriptive interval, not a nominal CI)",
        f"{pair_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    third = pt.render_table(
        table,
        ["origin block", "origins", "paired", "median gold", "median S&P", "median diff",
         "prop gold better", "negative-transfer rate"],
        block_rows,
        "lrrrrrrr",
        "tab:negative_control_blocks",
        "Per-origin-block descriptive cuts",
        f"{block_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    table.text = first + "\n" + second + "\n" + third + "\n" + (
        "\\begin{tabular}{l}\n\\hline\n"
        + "\\multicolumn{1}{l}{\\emph{"
        + f"{n_cells} cells = 2 frozen arms x {n_origins} frozen confirmation origins; "
        + f"{n_units} paired units per arm over {n_stocks} frozen high-weight tickers; "
        + f"{n_blocks} half-year origin blocks; main-style configurations (fs\\_loss\\_factor=0), not the "
        + "selected seasonal\\_reg\\_on configuration; context swap also changes target rescaling and time scaling.}} \\\\\n"
        + "\\multicolumn{1}{l}{\\emph{The frozen 12-ticker high-weight list is an approximate, non-point-in-time "
        + "mega-cap proxy; intervals are descriptive (duplicate multiplicities collapse and 365-day horizons overlap); "
        + "no significance, selection, ranking, new-confirmation, calibration, coverage, CRPS, PIT, sharpness or "
        + "covariance claim.}} \\\\\n"
        + "\\hline\n\\end{tabular}\n"
    )
    table.meta = {"cells": n_cells, "origins": n_origins, "blocks": n_blocks}
    return table


# ---------------------------------------------------------------------------
# 6. Repeated-seed robustness
# ---------------------------------------------------------------------------


def build_repeated_seeds(root: Path, shas: dict[str, str]) -> pt.Table:
    table = pt.Table(path=TABLE_FILES[5])
    manifest = f"{RS}/MANIFEST.json"
    rel = f"{RS}/summary_by_config.csv"
    sh_rel = f"{RS}/smart_home_seed_variability.csv"
    summary = _csv(root, rel)
    smart = _csv(root, sh_rel)
    failures = _csv(root, f"{RS}/failures.csv")
    payload = _json(root, manifest)

    if len(failures) != 0:
        raise BuildError(f"{RS}/failures.csv: expected header-only, got {len(failures)} rows")
    if len(summary) != 12:
        raise BuildError(f"{rel}: expected 12 config x seed rows, got {len(summary)}")

    rows: list[list] = []
    for config in sorted(summary["config"].astype(str).unique()):
        g = summary[summary["config"].astype(str) == config]
        seeds = sorted(int(v) for v in g["seed"])
        if len(seeds) != 3 or len(set(seeds)) != 3:
            raise BuildError(f"{rel}: config {config} does not have 3 distinct seeds")
        row_name = f"stocks/{config}"
        for col in (
            "config_median_rel_mae_min",
            "config_median_rel_mae_max",
            "config_median_rel_mae_range",
            "config_unit_range_median",
            "config_unit_range_max",
        ):
            if g[col].nunique(dropna=False) != 1:
                raise BuildError(f"{rel}: {config} disagrees across seeds on {col}")
        n_cells = sum(_as_int(v, f"{rel}:{config}:n_cells_complete") for v in g["n_cells_complete"])
        n_units = sorted({_as_int(v, f"{rel}:{config}:n_units") for v in g["n_units"]})
        if len(n_units) != 1:
            raise BuildError(f"{rel}: {config} seeds disagree on n_units")
        r0 = g.iloc[0]
        rows.append(
            [
                ident(config),
                str(len(seeds)),
                str(n_cells),
                str(n_units[0]),
                cell(table, rel, row_name, "median_min",
                     _as_num(r0["config_median_rel_mae_min"], f"{rel}:{row_name}:median_min"), 6,
                     f"stocks repeated-seed across-seed minimum per-seed median Relative MAE, {config} "
                     f"({rel} column config_median_rel_mae_min)", config=config),
                cell(table, rel, row_name, "median_max",
                     _as_num(r0["config_median_rel_mae_max"], f"{rel}:{row_name}:median_max"), 6,
                     f"stocks repeated-seed across-seed maximum per-seed median Relative MAE, {config} "
                     f"({rel} column config_median_rel_mae_max)", config=config),
                cell(table, rel, row_name, "median_range",
                     _as_num(r0["config_median_rel_mae_range"], f"{rel}:{row_name}:median_range"), 6,
                     f"stocks repeated-seed across-seed median range, {config} "
                     f"({rel} column config_median_rel_mae_range)", config=config),
                cell(table, rel, row_name, "unit_range_median",
                     _as_num(r0["config_unit_range_median"], f"{rel}:{row_name}:unit_range_median"), 6,
                     f"stocks repeated-seed across-seed per-unit range median, {config} "
                     f"({rel} column config_unit_range_median)", config=config),
                cell(table, rel, row_name, "unit_range_max",
                     _as_num(r0["config_unit_range_max"], f"{rel}:{row_name}:unit_range_max"), 6,
                     f"stocks repeated-seed across-seed per-unit range maximum, {config} "
                     f"({rel} column config_unit_range_max)", config=config),
            ]
        )

    row_types = smart["row_type"].astype(str).value_counts().to_dict()
    expected_rows = int(payload["counts"]["smart_home_rows"])
    if len(smart) != expected_rows:
        raise BuildError(f"{sh_rel}: row count disagrees with MANIFEST counts.smart_home_rows")
    if int(row_types.get("cell", 0)) != int(payload["counts"]["smart_home_cells"]):
        raise BuildError(f"{sh_rel}: cell row count disagrees with MANIFEST counts.smart_home_cells")
    n_seeds = int(payload["counts"]["seeds"])
    sm_rows: list[list] = []
    cs = smart[smart["row_type"].astype(str) == "config_split"].sort_values(["config", "split"])
    if len(cs) != 6:
        raise BuildError(f"{sh_rel}: expected 6 config_split rows, got {len(cs)}")
    for _, r in cs.iterrows():
        config = str(r["config"])
        split = str(r["split"])
        row_name = f"smart_home/{config}/{split}"
        cells_n = _as_int(r["cells_n"], f"{sh_rel}:{row_name}:cells_n")
        if cells_n != n_seeds:
            raise BuildError(f"{sh_rel}: {row_name} cells_n {cells_n} != seeds {n_seeds}")
        sm_rows.append(
            [
                ident(config),
                tex(split),
                str(n_seeds),
                str(cells_n),
                cell(table, sh_rel, row_name, "cell_median_min",
                     _as_num(r["cell_median_min"], f"{sh_rel}:{row_name}:cell_median_min"), 6,
                     f"smart-home repeated-seed cell-median minimum, {config}/{split} "
                     f"({sh_rel} column cell_median_min)", config=config),
                cell(table, sh_rel, row_name, "cell_median_max",
                     _as_num(r["cell_median_max"], f"{sh_rel}:{row_name}:cell_median_max"), 6,
                     f"smart-home repeated-seed cell-median maximum, {config}/{split} "
                     f"({sh_rel} column cell_median_max)", config=config),
                cell(table, sh_rel, row_name, "cell_median_range",
                     _as_num(r["cell_median_range"], f"{sh_rel}:{row_name}:cell_median_range"), 6,
                     f"smart-home repeated-seed cell-median range, {config}/{split} "
                     f"({sh_rel} column cell_median_range)", config=config),
            ]
        )
    cfg = smart[smart["row_type"].astype(str) == "config"].sort_values("config")
    if len(cfg) != 2:
        raise BuildError(f"{sh_rel}: expected 2 config rows, got {len(cfg)}")
    for _, r in cfg.iterrows():
        config = str(r["config"])
        row_name = f"smart_home_config/{config}"
        sm_rows.append(
            [
                ident(config),
                "all splits",
                str(n_seeds),
                str(_as_int(r["cells_n"], f"{sh_rel}:{row_name}:cells_n")),
                cell(table, sh_rel, row_name, "cell_median_min",
                     _as_num(r["cell_median_min"], f"{sh_rel}:{row_name}:cell_median_min"), 6,
                     f"smart-home repeated-seed config cell-median minimum, {config} "
                     f"({sh_rel} column cell_median_min)", config=config),
                cell(table, sh_rel, row_name, "cell_median_max",
                     _as_num(r["cell_median_max"], f"{sh_rel}:{row_name}:cell_median_max"), 6,
                     f"smart-home repeated-seed config cell-median maximum, {config} "
                     f"({sh_rel} column cell_median_max)", config=config),
                cell(table, sh_rel, row_name, "cell_median_range",
                     _as_num(r["cell_median_range"], f"{sh_rel}:{row_name}:cell_median_range"), 6,
                     f"smart-home repeated-seed config cell-median range, {config} "
                     f"({sh_rel} column cell_median_range)", config=config),
            ]
        )
    cell_rows = smart[smart["row_type"].astype(str) == "cell"]
    smart_units_total = int(sum(_as_int(v, f"{sh_rel}:cell:n_units") for v in cell_rows["n_units"]))
    if smart_units_total != int(payload["counts"]["smart_home_units_total"]):
        raise BuildError(f"{sh_rel}: smart-home unit total disagrees with MANIFEST")
    n_units_per_cell = sorted({_as_int(v, f"{sh_rel}:cell:n_units") for v in cell_rows["n_units"]})
    if len(n_units_per_cell) != 1:
        raise BuildError(f"{sh_rel}: smart-home cells disagree on n_units")

    first = render(
        table,
        ["config", "seeds", "cells", "units/seed", "median min", "median max", "median range",
         "unit-range median", "unit-range max"],
        rows,
        "lrrrrrrrr",
        "tab:repeated_seeds_stocks",
        "Repeated-seed robustness: stocks finalists across the three frozen FINALIST_SEEDS",
        f"{rel} (bundle MANIFEST {shas[manifest]})",
    )
    second = pt.render_table(
        table,
        ["config", "split", "seeds", "cells", "median min", "median max", "median range"],
        sm_rows,
        "llrrrrr",
        "tab:repeated_seeds_smart_home",
        "Repeated-seed variability: retrospective smart-home finalists",
        f"{sh_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    table.text = first + "\n" + second + "\n" + (
        "\\begin{tabular}{l}\n\\hline\n"
        + "\\multicolumn{1}{l}{\\emph{"
        + f"Stocks panel: {len(summary)} config-seed rows = 4 configs x 3 frozen FINALIST\\_SEEDS "
        + f"({', '.join(str(v) for v in payload['seeds'] if v in {7, 42, 20240816})}), "
        + f"{_as_int(payload['counts']['cells_complete'], f'{manifest}:cells_complete')} MAP cells, "
        + f"{_as_int(payload['counts']['units_total'], f'{manifest}:units_total')} scored units, 0 failures. "
        + f"Smart-home panel: {int(payload['counts']['smart_home_cells'])} cells x "
        + f"{n_units_per_cell[0]} units = {smart_units_total} units over 2 configs x 3 splits x {n_seeds} seeds, "
        + "retrospective/illustrative.}} \\\\\n"
        + "\\multicolumn{1}{l}{\\emph{The observed zero across-seed range is MAP determinism/plumbing "
        + "(deterministic seed-independent effective initial point), not a seed distribution, seed stability, "
        + "model uncertainty or an interval-validity/calibration/section-11 claim.}} \\\\\n"
        + "\\hline\n\\end{tabular}\n"
    )
    table.meta = {"seeds": n_seeds, "smart_home_units": smart_units_total}
    return table


# ---------------------------------------------------------------------------
# 7. Covariance evaluation (pre-declared selected no_empirical_claim)
# ---------------------------------------------------------------------------


def build_covariance(root: Path, shas: dict[str, str]) -> pt.Table:
    table = pt.Table(path=TABLE_FILES[6])
    manifest = f"{COV}/MANIFEST.json"
    cls_rel = f"{COV}/classification.csv"
    pair_rel = f"{COV}/paired_summary.csv"
    cls = _csv(root, cls_rel)
    paired = _csv(root, pair_rel)
    failures = _csv(root, f"{COV}/failures.csv")
    payload = _json(root, manifest)

    if len(failures) != 0:
        raise BuildError(f"{COV}/failures.csv: expected header-only, got {len(failures)} rows")
    if len(cls) != 4:
        raise BuildError(f"{cls_rel}: expected all four PROTOCOL section 8 rows, got {len(cls)}")
    selected = cls[cls["selected"].map(lambda v: _bool(v, f"{cls_rel}:selected"))]
    if len(selected) != 1:
        raise BuildError(f"{cls_rel}: expected exactly one selected classification row")
    sel = selected.iloc[0]
    expected_wording = "attempted; no source posterior meets the usability gate, so no covariance evidence exists"
    if str(sel["key"]) != "no_empirical_claim" or str(sel["outcome_wording"]) != expected_wording:
        raise BuildError(f"{cls_rel}: selected row is not the committed no_empirical_claim wording")
    if _as_int(sel["n_sources_usable"], f"{cls_rel}:n_sources_usable") != 0:
        raise BuildError(f"{cls_rel}: n_sources_usable is not 0")
    if _as_int(sel["n_origins_meaningful"], f"{cls_rel}:n_origins_meaningful") != 0:
        raise BuildError(f"{cls_rel}: n_origins_meaningful is not 0")

    cls_rows: list[list] = []
    for _, r in cls.iterrows():
        cls_rows.append(
            [
                ident(str(r["key"])),
                tex(str(r["label"])),
                "yes" if _bool(r["selected"], f"{cls_rel}:selected") else "no",
                "yes" if _bool(r["reachable"], f"{cls_rel}:reachable") else "no",
                str(_as_int(r["n_origins"], f"{cls_rel}:n_origins")),
                str(_as_int(r["n_sources_usable"], f"{cls_rel}:n_sources_usable")),
                str(_as_int(r["n_origins_meaningful"], f"{cls_rel}:n_origins_meaningful")),
                "yes" if _bool(r["covariance_usable"], f"{cls_rel}:covariance_usable") else "no",
                "yes" if _bool(r["covariance_meaningful"], f"{cls_rel}:covariance_meaningful") else "no",
                "yes" if _bool(r["practical_gain"], f"{cls_rel}:practical_gain") else "no",
            ]
        )

    pair_rows: list[list] = []
    contrast = paired[paired["kind"].isin(["pooled", "twin"])].copy()
    if len(contrast) != 3:
        raise BuildError(f"{pair_rel}: expected one pooled and two twin rows, got {len(contrast)}")
    for _, r in contrast.sort_values("scope").iterrows():
        scope = str(r["scope"])
        row_name = "paired/" + scope.replace(":", "_")
        n_units = _as_int(r["n_units"], f"{pair_rel}:{row_name}:n_units")
        pair_rows.append(
            [
                tex(scope),
                str(n_units),
                cell(table, pair_rel, row_name, "median_joint_rel_mae_paired",
                     _as_num(r["median_joint_rel_mae_paired"], f"{pair_rel}:{row_name}:median_joint"), 4,
                     f"covariance evaluation joint-prior paired median Relative MAE, {scope} "
                     f"({pair_rel} column median_joint_rel_mae_paired)", config="joint"),
                cell(table, pair_rel, row_name, "median_marginal_rel_mae_paired",
                     _as_num(r["median_marginal_rel_mae_paired"], f"{pair_rel}:{row_name}:median_marginal"), 4,
                     f"covariance evaluation marginal-prior paired median Relative MAE, {scope} "
                     f"({pair_rel} column median_marginal_rel_mae_paired)", config="marginal"),
                cell(table, pair_rel, row_name, "median_diff_rel_mae",
                     _as_num(r["median_diff_rel_mae"], f"{pair_rel}:{row_name}:median_diff"), 4,
                     f"covariance evaluation paired median difference, {scope} "
                     f"({pair_rel} column median_diff_rel_mae)", config="joint_minus_marginal"),
                cell(table, pair_rel, row_name, "prop_diff_gt_0",
                     _as_num(r["prop_diff_gt_0"], f"{pair_rel}:{row_name}:prop_diff_gt_0"), 4,
                     f"covariance evaluation share of paired units with diff > 0, {scope} "
                     f"({pair_rel} column prop_diff_gt_0)", config="joint_minus_marginal"),
                "yes" if _bool(r["sign_agreement_paired_vs_aggregate"], f"{pair_rel}:{row_name}:sign_agreement") else "no",
                "yes" if _bool(r["sign_disagreement_across_twins"], f"{pair_rel}:{row_name}:sign_disagreement") else "no",
                "yes" if _bool(r["practical_gain"], f"{pair_rel}:{row_name}:practical_gain") else "no",
            ]
        )
    n_paired = _as_int(payload["counts"]["n_paired"], f"{manifest}:n_paired")
    if n_paired != 22842:
        raise BuildError(f"{manifest}: n_paired {n_paired} != 22842")
    if _as_int(cls[cls["key"] == "no_empirical_claim"].iloc[0]["n_origins"], f"{cls_rel}:n_origins") != 24:
        raise BuildError(f"{cls_rel}: n_origins is not 24")
    pooled = contrast[contrast["kind"] == "pooled"]
    if len(pooled) != 1 or _as_int(pooled.iloc[0]["n_units"], f"{pair_rel}:pooled:n_units") != n_paired:
        raise BuildError(f"{pair_rel}: pooled row n_units disagrees with MANIFEST n_paired")

    first = render(
        table,
        ["row", "label", "selected", "reachable", "origins", "sources usable",
         "origins meaningful", "cov usable", "cov meaningful", "practical gain"],
        cls_rows,
        "llrrrrrrrr",
        "tab:covariance_classification",
        "Covariance evaluation: all four PROTOCOL section 8 classification rows",
        f"{cls_rel} + paired_summary.csv (bundle MANIFEST {shas[manifest]})",
        extra_blocks=[
            "\\multicolumn{10}{l}{\\emph{Selected outcome: "
            + tex(expected_wording)
            + f"; {_as_int(cls.iloc[0]['n_origins'], f'{cls_rel}:n_origins')} origins, 0/24 usable sources, "
            + "0/24 origins meaningful.}} \\\\",
        ],
    )
    second = pt.render_table(
        table,
        ["scope", "paired units", "joint median", "marginal median", "median diff",
         "prop diff $>0$", "sign agree", "twin sign disagree", "practical gain"],
        pair_rows,
        "lrrrrrrrr",
        "tab:covariance_point_contrast",
        "Descriptive point-forecast contrast only (not covariance evidence)",
        f"{pair_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    table.text = first + "\n" + second + "\n" + (
        "\\begin{tabular}{l}\n\\hline\n"
        + "\\multicolumn{1}{l}{\\emph{Selected pre-declared outcome no\\_empirical\\_claim: attempted; no source "
        + "posterior meets the usability gate, so no covariance evidence exists.}} \\\\\n"
        + "\\multicolumn{1}{l}{\\emph{Targets are MAP (map\\_residual\\_heuristic, not posterior predictives); "
        + f"the {n_paired} paired units are dependent (repeated series, overlapping origins, shared market shocks); "
        + "the descriptive point-forecast contrast is not covariance-preservation, calibration, accuracy, significance, "
        + "selection or ranking evidence.}} \\\\\n"
        + "\\hline\n\\end{tabular}\n"
    )
    table.meta = {"n_paired": n_paired}
    return table


# ---------------------------------------------------------------------------
# 8. Seasonal-potential diagnostics
# ---------------------------------------------------------------------------


def build_seasonal(root: Path, shas: dict[str, str]) -> pt.Table:
    table = pt.Table(path=TABLE_FILES[7])
    manifest = f"{SEAS}/MANIFEST.json"
    dec_rel = f"{SEAS}/smoothing_decision.json"
    elbo_rel = f"{SEAS}/elbo_summary.csv"
    bnd_rel = f"{SEAS}/boundary_summary.csv"
    map_rel = f"{SEAS}/map_gradient_summary.csv"
    nuts_rel = f"{SEAS}/nuts_diagnostics_summary.csv"
    gaps_rel = f"{SEAS}/protocol_gaps.csv"
    decision = _json(root, dec_rel)
    elbo = _csv(root, elbo_rel)
    bnd = _csv(root, bnd_rel)
    mapg = _csv(root, map_rel)
    nuts = _csv(root, nuts_rel)
    gaps = _csv(root, gaps_rel)
    failures = _csv(root, f"{SEAS}/failures.csv")
    payload = _json(root, manifest)

    if len(failures) != 0:
        raise BuildError(f"{SEAS}/failures.csv: expected header-only, got {len(failures)} rows")
    if decision.get("decision") != "smoothing_not_required":
        raise BuildError(f"{dec_rel}: decision is not smoothing_not_required")
    if decision.get("model_change_applied") is not False:
        raise BuildError(f"{dec_rel}: model_change_applied is not false")
    evidence = decision["evidence"]
    if len(elbo) != int(evidence["elbo_cells"]) or len(elbo) != 10:
        raise BuildError(f"{elbo_rel}: expected 10 ELBO summary rows")
    if not all(_bool(v, f"{elbo_rel}:finite") for v in elbo["finite"]):
        raise BuildError(f"{elbo_rel}: an ELBO trace is not finite")
    if not all(_bool(v, f"{elbo_rel}:settled_flag") for v in elbo["settled_flag"]):
        raise BuildError(f"{elbo_rel}: an ELBO trace is not settled")
    if int(elbo["n_iterations"].min()) != 4000 or int(elbo["n_iterations"].max()) != 8000:
        raise BuildError(f"{elbo_rel}: unexpected iteration range")
    if pt.fmt(_as_num(evidence["elbo_max_tail_rel_change"], f"{dec_rel}:max_tail_rel_change"), 6) != pt.fmt(
        _as_num(elbo["tail_rel_change"].max(), f"{elbo_rel}:max_tail_rel_change"), 6
    ):
        raise BuildError(f"{dec_rel}: elbo_max_tail_rel_change disagrees with elbo_summary.csv")
    if len(gaps) != int(payload["counts"]["protocol_gaps_rows"]) or len(gaps) != 8:
        raise BuildError(f"{gaps_rel}: protocol gap count disagrees with MANIFEST")

    elbo_rows: list[list] = []
    elbo_sorted = elbo.sort_values(["study", "origin_or_split", "config"]).reset_index(drop=True)
    for _, r in elbo_sorted.iterrows():
        study, split, config = str(r["study"]), str(r["origin_or_split"]), str(r["config"])
        row_name = f"elbo/{study}/{split}/{config}"
        seed = _as_int(r["target_seed"], f"{elbo_rel}:{row_name}:target_seed")
        elbo_rows.append(
            [
                tex(study),
                tex(split),
                ident(config),
                str(seed),
                str(_as_int(r["n_iterations"], f"{elbo_rel}:{row_name}:n_iterations")),
                str(_as_int(r["n_blocks"], f"{elbo_rel}:{row_name}:n_blocks")),
                cell(table, elbo_rel, row_name, "tail_rel_change",
                     _as_num(r["tail_rel_change"], f"{elbo_rel}:{row_name}:tail_rel_change"), 6,
                     f"ADVI ELBO final tail relative change, {study}/{split}/{config} "
                     f"({elbo_rel} column tail_rel_change)", config=config, seed=seed),
                cell(table, elbo_rel, row_name, "tail_rel_tol",
                     _as_num(r["tail_rel_tol"], f"{elbo_rel}:{row_name}:tail_rel_tol"), 2,
                     f"pre-registered ADVI ELBO tail relative tolerance, {study}/{split}/{config} "
                     f"({elbo_rel} column tail_rel_tol)", config=config, seed=seed),
                "yes" if _bool(r["finite"], f"{elbo_rel}:{row_name}:finite") else "no",
                "yes" if _bool(r["settled_flag"], f"{elbo_rel}:{row_name}:settled_flag") else "no",
            ]
        )
    max_tail = cell(
        table, dec_rel, "decision", "max_tail_rel_change",
        _as_num(evidence["elbo_max_tail_rel_change"], f"{dec_rel}:max_tail_rel_change"), 6,
        f"maximum final ELBO tail relative change over the 10-cell panel "
        f"({dec_rel} field evidence.elbo_max_tail_rel_change)",
    )
    dec_rows = [
        ["decision", ident("smoothing_not_required")],
        ["model_change_applied", "no"],
        ["elbo_cells", str(len(elbo))],
        ["settled_cells", str(int(sum(_bool(v, f"{elbo_rel}:settled_flag") for v in elbo["settled_flag"])))],
        ["max_tail_rel_change", max_tail],
        ["min_iterations", str(int(elbo["n_iterations"].min()))],
        ["max_iterations", str(int(elbo["n_iterations"].max()))],
    ]
    cap_bnd = bnd[bnd["cap_active"].map(lambda v: _bool(v, f"{bnd_rel}:cap_active"))]
    if len(cap_bnd) != int(evidence["cap_active_boundary_rows"]) or len(cap_bnd) != 1:
        raise BuildError(f"{bnd_rel}: cap-active boundary row count disagrees with decision evidence")
    br = cap_bnd.iloc[0]
    b_row_name = f"boundary/{br['study']}/{br['config']}/{br['component']}"
    b_seed = _as_int(br["target_seed"], f"{bnd_rel}:{b_row_name}:target_seed")
    bnd_rows = [
        [
            ident(str(br["config"])),
            ident(str(br["component"])),
            str(_as_int(br["n_group_draw_pairs"], f"{bnd_rel}:{b_row_name}:n_group_draw_pairs")),
            cell(table, bnd_rel, b_row_name, "frac_active",
                 _as_num(br["frac_active"], f"{bnd_rel}:{b_row_name}:frac_active"), 6,
                 f"cap-active boundary fraction active, {br['config']}/{br['component']} "
                 f"({bnd_rel} column frac_active)", config=str(br["config"]), seed=b_seed),
            cell(table, bnd_rel, b_row_name, "frac_near_boundary",
                 _as_num(br["frac_near_boundary"], f"{bnd_rel}:{b_row_name}:frac_near_boundary"), 6,
                 f"cap-active boundary fraction near boundary, {br['config']}/{br['component']} "
                 f"({bnd_rel} column frac_near_boundary)", config=str(br["config"]), seed=b_seed),
            cell(table, bnd_rel, b_row_name, "margin_min",
                 _as_num(br["margin_min"], f"{bnd_rel}:{b_row_name}:margin_min"), 6,
                 f"cap-active boundary margin minimum, {br['config']}/{br['component']} "
                 f"({bnd_rel} column margin_min)", config=str(br["config"]), seed=b_seed),
            cell(table, bnd_rel, b_row_name, "margin_max",
                 _as_num(br["margin_max"], f"{bnd_rel}:{b_row_name}:margin_max"), 6,
                 f"cap-active boundary margin maximum, {br['config']}/{br['component']} "
                 f"({bnd_rel} column margin_max)", config=str(br["config"]), seed=b_seed),
            tex(str(br["margin_status"])),
        ]
    ]
    cap_map = mapg[mapg["cap_active_config"].map(lambda v: _bool(v, f"{map_rel}:cap_active_config"))]
    if len(cap_map) != 1 or str(cap_map.iloc[0]["config"]) != "seasonal_reg_on":
        raise BuildError(f"{map_rel}: expected one cap-active MAP config row (seasonal_reg_on)")
    mr = cap_map.iloc[0]
    m_row_name = f"map_gradient/{mr['config']}"
    map_rows = [
        [
            ident(str(mr["config"])),
            str(_as_int(mr["cells"], f"{map_rel}:{m_row_name}:cells")),
            str(_as_int(mr["starts"], f"{map_rel}:{m_row_name}:starts")),
            str(_as_int(mr["success_starts"], f"{map_rel}:{m_row_name}:success_starts")),
            cell(table, map_rel, m_row_name, "success_fraction",
                 _as_num(mr["success_fraction"], f"{map_rel}:{m_row_name}:success_fraction"), 6,
                 f"cap-active MAP multi-start success fraction, {mr['config']} "
                 f"({map_rel} column success_fraction)", config=str(mr["config"])),
            cell(table, map_rel, m_row_name, "selected_jac_l2_q50",
                 _as_num(mr["selected_jac_l2_q50"], f"{map_rel}:{m_row_name}:selected_jac_l2_q50"), 6,
                 f"cap-active MAP selected-start Jacobian L2 median, {mr['config']} "
                 f"({map_rel} column selected_jac_l2_q50)", config=str(mr["config"])),
            str(_as_int(mr["n_at_transform_boundary"], f"{map_rel}:{m_row_name}:n_at_transform_boundary")),
            str(_as_int(mr["n_nonfinite_jac_l2"], f"{map_rel}:{m_row_name}:n_nonfinite_jac_l2")),
        ]
    ]
    groups = sorted(set(nuts["group"].astype(str)))
    nuts_rows: list[list] = []
    for grp in groups:
        g = nuts[nuts["group"].astype(str) == grp]
        ca = int(sum(_bool(v, f"{nuts_rel}:{grp}:cap_active") for v in g["cap_active"]))
        su = int(sum(_bool(v, f"{nuts_rel}:{grp}:strict_gate_usable") for v in g["strict_gate_usable"]))
        nuts_rows.append([tex(grp), str(len(g)), str(ca), str(su)])
    nuts_total = sum(_as_int(r[1], f"{nuts_rel}:n_rows") for r in nuts_rows)
    nuts_ca = sum(_as_int(r[2], f"{nuts_rel}:cap_active") for r in nuts_rows)
    if nuts_total != int(evidence["nuts_rows"]) or nuts_total != 34:
        raise BuildError(f"{nuts_rel}: NUTS row count disagrees with decision evidence")
    if nuts_ca != int(evidence["nuts_cap_active_rows"]) or nuts_ca != 0:
        raise BuildError(f"{nuts_rel}: NUTS cap-active count is not 0")
    gaps_text = sorted(set(nuts["cap_active_nuts_gap"].dropna().astype(str)))
    if len(gaps_text) != 1 or "no cap-active real-target NUTS fit exists" not in gaps_text[0]:
        raise BuildError(f"{nuts_rel}: explicit no-cap-active-real-target-NUTS gap text is missing")

    first = render(
        table,
        ["study", "split", "config", "seed", "iterations", "blocks", "tail rel change",
         "tail tol", "finite", "settled"],
        elbo_rows,
        "lllrrrrrrr",
        "tab:seasonal_elbo",
        "Seasonal diagnostics: 10-cell mean-field ADVI ELBO panel",
        f"{elbo_rel} + smoothing_decision.json + boundary_summary.csv + map_gradient_summary.csv + "
        f"nuts_diagnostics_summary.csv (bundle MANIFEST {shas[manifest]})",
    )
    second = pt.render_table(
        table,
        ["decision item", "value"],
        dec_rows,
        "ll",
        "tab:seasonal_decision",
        "Pre-registered smoothing decision summary",
        f"{dec_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    third = pt.render_table(
        table,
        ["config", "component", "group-draw pairs", "frac active", "frac near boundary",
         "margin min", "margin max", "margin status"],
        bnd_rows,
        "llrrrrrl",
        "tab:seasonal_boundary",
        "Cap-active seasonal-cap boundary row",
        f"{bnd_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    fourth = pt.render_table(
        table,
        ["config", "cells", "starts", "success starts", "success fraction",
         "selected Jac L2 q50", "at transform boundary", "nonfinite Jac L2"],
        map_rows,
        "lrrrrrrr",
        "tab:seasonal_map_gradient",
        "Cap-active MAP multi-start boundary counts",
        f"{map_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    fifth = pt.render_table(
        table,
        ["NUTS group", "rows", "cap-active rows", "strict-gate usable rows"],
        nuts_rows,
        "lrrr",
        "tab:seasonal_nuts",
        "Sealed NUTS diagnostics summary: every row is cap-inactive",
        f"{nuts_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    table.text = first + "\n" + second + "\n" + third + "\n" + fourth + "\n" + fifth + "\n" + (
        "\\begin{tabular}{l}\n\\hline\n"
        + "\\multicolumn{1}{l}{\\emph{decision smoothing\\_not\\_required: the unchanged pre-registered rule did not "
        + "trigger on the fixed 10-cell mean-field ADVI panel; no smoothing or model change was applied and no "
        + "compared smoothed-model run was performed.}} \\\\\n"
        + "\\multicolumn{1}{l}{\\emph{Mean-field diagonal ADVI is an approximation, not a NUTS posterior; the "
        + f"{nuts_total} sealed NUTS rows are all cap-inactive and {tex(gaps_text[0])}; one fixed origin/split "
        + f"panel only; {len(gaps)} protocol gaps.}} \\\\\n"
        + "\\hline\n\\end{tabular}\n"
    )
    table.meta = {"nuts_rows": nuts_total, "elbo_cells": len(elbo)}
    return table


# ---------------------------------------------------------------------------
# 9. Parametric-transfer sensitivity inspection
# ---------------------------------------------------------------------------


def build_parametric(root: Path, shas: dict[str, str]) -> pt.Table:
    table = pt.Table(path=TABLE_FILES[8])
    manifest = f"{PARA}/MANIFEST.json"
    dec_rel = f"{PARA}/sensitivity_decision.json"
    src_rel = f"{PARA}/summary_by_source.csv"
    acc_rel = f"{PARA}/accounting.csv"
    decision = _json(root, dec_rel)
    sources = _csv(root, src_rel)
    accounting = _csv(root, acc_rel)
    failures = _csv(root, f"{PARA}/failures.csv")

    if len(failures) != 0:
        raise BuildError(f"{PARA}/failures.csv: expected header-only, got {len(failures)} rows")
    if decision.get("decision") != "sensitivity_not_required":
        raise BuildError(f"{dec_rel}: decision is not sensitivity_not_required")
    if decision.get("model_change_applied") is not False:
        raise BuildError(f"{dec_rel}: model_change_applied is not false")
    if decision.get("no_alternative_approximation_run") is not True:
        raise BuildError(f"{dec_rel}: no_alternative_approximation_run is not true")
    ev = decision["evidence"]
    all_ev, elig_ev, desc_ev = ev["all_sources"], ev["eligible_sources"], ev["descriptive_only_sources"]
    if _as_int(all_ev["n_sources"], f"{dec_rel}:n_sources") != 26:
        raise BuildError(f"{dec_rel}: all_sources.n_sources is not 26")
    if _as_int(all_ev["n_scalars"], f"{dec_rel}:n_scalars") != 332:
        raise BuildError(f"{dec_rel}: all_sources.n_scalars is not 332")
    if _as_int(elig_ev["n_sources"], f"{dec_rel}:eligible_sources") != 2:
        raise BuildError(f"{dec_rel}: eligible_sources.n_sources is not 2")
    if _as_int(elig_ev["n_scalars"], f"{dec_rel}:eligible_scalars") != 20:
        raise BuildError(f"{dec_rel}: eligible_sources.n_scalars is not 20")
    if _as_int(elig_ev["flagged_count"], f"{dec_rel}:eligible_flagged") != 0:
        raise BuildError(f"{dec_rel}: eligible flagged count is not 0")
    if len(sources) != 26:
        raise BuildError(f"{src_rel}: expected 26 source rows, got {len(sources)}")
    stocks = sources[sources["study"] == "stocks"]
    smart = sources[sources["study"] == "smart_home"]
    if len(stocks) != 24 or len(smart) != 2:
        raise BuildError(f"{src_rel}: expected 24 stocks and 2 smart-home sources")
    stocks_usable = int(sum(_bool(v, f"{src_rel}:source_usable") for v in stocks["source_usable"]))
    stock_desc = int(sum(_bool(v, f"{src_rel}:descriptive_only") for v in stocks["descriptive_only"]))
    smart_elig = int(sum(_bool(v, f"{src_rel}:evidence_eligible") for v in smart["evidence_eligible"]))
    if stocks_usable != 0 or stock_desc != 24 or smart_elig != 2:
        raise BuildError(f"{src_rel}: source usability/eligibility counts disagree")
    total = accounting[accounting["scope"] == "total::all"]
    if len(total) != 1:
        raise BuildError(f"{acc_rel}: expected one total row")
    tr = total.iloc[0]
    for col, expected in (
        ("expected_sources", 26),
        ("accounted_sources", 26),
        ("expected_scalars", 332),
        ("accounted_scalars", 332),
        ("dropped_scalars", 0),
        ("eligible_sources", 2),
        ("eligible_scalars", 20),
        ("eligible_flagged_scalars", 0),
        ("descriptive_only_sources", 24),
        ("descriptive_only_scalars", 312),
        ("descriptive_only_flagged_scalars", 0),
    ):
        if _as_int(tr[col], f"{acc_rel}:{col}") != expected:
            raise BuildError(f"{acc_rel}: total row {col} != {expected}")

    dec_rows: list[list] = [
        ["decision", ident("sensitivity_not_required")],
        ["n_sources_all", str(_as_int(all_ev["n_sources"], f"{dec_rel}:n_sources"))],
        ["n_scalars_all", str(_as_int(all_ev["n_scalars"], f"{dec_rel}:n_scalars"))],
        ["n_eligible_sources", str(_as_int(elig_ev["n_sources"], f"{dec_rel}:eligible_sources"))],
        ["n_eligible_scalars", str(_as_int(elig_ev["n_scalars"], f"{dec_rel}:eligible_scalars"))],
        ["n_eligible_flagged", str(_as_int(elig_ev["flagged_count"], f"{dec_rel}:eligible_flagged"))],
        ["n_descriptive_only_sources", str(_as_int(desc_ev["n_sources"], f"{dec_rel}:desc_sources"))],
        ["n_descriptive_only_scalars", str(_as_int(desc_ev["n_scalars"], f"{dec_rel}:desc_scalars"))],
        ["n_descriptive_only_flagged", str(_as_int(desc_ev["flagged_count"], f"{dec_rel}:desc_flagged"))],
        ["n_stocks_usable", str(stocks_usable)],
        ["n_stocks_under_mixed_descriptive_only", str(stock_desc)],
        ["max_abs_skewness_all",
         cell(table, dec_rel, "decision/max_abs_skewness_all", "value",
              _as_num(all_ev["max_abs_skewness"], f"{dec_rel}:all_max_abs_skewness"), 6,
              f"maximum |g1| over all sources ({dec_rel} field evidence.all_sources.max_abs_skewness)")],
        ["max_bimodality_coefficient_all",
         cell(table, dec_rel, "decision/max_bimodality_all", "value",
              _as_num(all_ev["max_bimodality_coefficient"], f"{dec_rel}:all_max_bimodality"), 6,
              f"maximum Sarle BC over all sources ({dec_rel} field evidence.all_sources.max_bimodality_coefficient)")],
        ["max_abs_skewness_eligible",
         cell(table, dec_rel, "decision/max_abs_skewness_eligible", "value",
              _as_num(elig_ev["max_abs_skewness"], f"{dec_rel}:eligible_max_abs_skewness"), 6,
              f"maximum |g1| over evidence-eligible sources ({dec_rel} field evidence.eligible_sources.max_abs_skewness)")],
        ["max_bimodality_coefficient_eligible",
         cell(table, dec_rel, "decision/max_bimodality_eligible", "value",
              _as_num(elig_ev["max_bimodality_coefficient"], f"{dec_rel}:eligible_max_bimodality"), 6,
              f"maximum Sarle BC over evidence-eligible sources ({dec_rel} field "
              f"evidence.eligible_sources.max_bimodality_coefficient)")],
        ["n_dropped_scalars", str(_as_int(tr["dropped_scalars"], f"{acc_rel}:dropped_scalars"))],
    ]
    src_rows: list[list] = []
    for _, r in smart.sort_values("source_id").iterrows():
        source_id = str(r["source_id"])
        row_name = "source/" + source_id.replace(":", "/")
        src_rows.append(
            [
                ident(source_id),
                tex(str(r["study"])),
                str(_as_int(r["n_declared_scalars"], f"{src_rel}:{row_name}:n_declared_scalars")),
                str(_as_int(r["flagged_count"], f"{src_rel}:{row_name}:flagged_count")),
                cell(table, src_rel, row_name, "max_abs_skewness",
                     _as_num(r["max_abs_skewness"], f"{src_rel}:{row_name}:max_abs_skewness"), 6,
                     f"eligible source maximum |g1|, {source_id} ({src_rel} column max_abs_skewness)",
                     config=str(r["labels"])),
                cell(table, src_rel, row_name, "max_bimodality_coefficient",
                     _as_num(r["max_bimodality_coefficient"], f"{src_rel}:{row_name}:max_bimodality_coefficient"), 6,
                     f"eligible source maximum Sarle BC, {source_id} "
                     f"({src_rel} column max_bimodality_coefficient)", config=str(r["labels"])),
                "yes" if _bool(r["source_usable"], f"{src_rel}:source_usable") else "no",
                "yes" if _bool(r["evidence_eligible"], f"{src_rel}:evidence_eligible") else "no",
            ]
        )
    first = render(
        table,
        ["decision item", "value"],
        dec_rows,
        "ll",
        "tab:parametric_decision",
        "Parametric-transfer sensitivity inspection: pre-registered rule decision summary",
        f"{dec_rel} + summary_by_source.csv + accounting.csv (bundle MANIFEST {shas[manifest]})",
    )
    second = pt.render_table(
        table,
        ["eligible source", "study", "scalars", "flagged", "max |g1|", "max Sarle BC",
         "source usable", "evidence eligible"],
        src_rows,
        "llrrrrrr",
        "tab:parametric_sources",
        "Evidence-eligible source draw sets",
        f"{src_rel} (bundle MANIFEST {shas[manifest]})",
    ).replace(
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        1,
    )
    table.text = first + "\n" + second + "\n" + (
        "\\begin{tabular}{l}\n\\hline\n"
        + "\\multicolumn{1}{l}{\\emph{Pre-registered rule returned sensitivity\\_not\\_required: "
        + f"{int(elig_ev['flagged_count'])}/{int(elig_ev['n_scalars'])} declared scalar cells flagged in "
        + f"{int(elig_ev['n_sources'])} evidence-eligible smart-home temperature draw sets; "
        + f"{int(all_ev['n_sources'])} distinct source draw sets = "
        + f"{len(stocks)} stock origins with config copies collapsed by source\\_draws\\_sha256 + "
        + f"{len(smart)} distinct smart-home temperature draw sets; {int(all_ev['n_scalars'])} declared scalar rows; "
        + f"{stocks_usable}/{len(stocks)} stock sources usable (all {stock_desc} under-mixed and descriptive-only).}} \\\\\n"
        + "\\multicolumn{1}{l}{\\emph{Sarle BC is a moment-based heuristic, not a multimodality test; inspection is "
        + "marginal-only on one frozen panel; no moment-matching validation, alternative-approximation, covariance, "
        + "calibration, coverage, CRPS, PIT, sharpness, accuracy, significance, selection or ranking claim.}} \\\\\n"
        + "\\hline\n\\end{tabular}\n"
    )
    table.meta = {"distinct_source_sets": int(all_ev["n_sources"])}
    return table


# ---------------------------------------------------------------------------
# Disclosure validation (facts cited by DISCLOSURES.md)
# ---------------------------------------------------------------------------


def validate_facts(root: Path, shas: dict[str, str]) -> dict:
    facts: dict = {}

    conf = _json(root, f"{CONF}/MANIFEST.json")
    missing = conf["availability"]["missing_tickers"]
    if int(missing["distinct"]) != 37 or len(missing["list"]) != 37:
        raise BuildError(f"{CONF}/MANIFEST.json: missing_tickers is not 37 distinct")
    if len(missing["always_missing"]) != 22 or int(missing["missing_at_all_24_origins"]) != 22:
        raise BuildError(f"{CONF}/MANIFEST.json: always-missing count is not 22")
    if "NOT established" not in str(conf["availability"].get("missing_tickers_note", "")):
        raise BuildError(f"{CONF}/MANIFEST.json: missing-tickers note does not disclaim pure delisting")
    if int(conf["availability"]["origins_confirmation"]) != 24:
        raise BuildError(f"{CONF}/MANIFEST.json: confirmation origins is not 24")
    pair0 = _json(root, f"{CONF}/paired_confirmation.json")
    pair1 = _json(root, f"{CONF}/paired_confirmation__transfer_only__target_only.json")
    for name, payload in (("pair0", pair0), ("pair1", pair1)):
        for key in ("median_paired_diff", "ci_2p5", "ci_97p5", "n_paired_units", "negative_transfer_rate"):
            if key not in payload:
                raise BuildError(f"{CONF}/{name}: missing {key}")
    facts["missing_tickers"] = 37
    facts["always_missing"] = 22

    prov = _json(root, f"{SPROV}/MANIFEST.json")
    avail_sha = sha256_file(root / f"{SPROV}/availability_48.csv")
    if avail_sha != str(prov["availability"]["sha256"]):
        raise BuildError(f"{SPROV}/MANIFEST.json: availability sha disagrees with availability_48.csv")
    if int(prov["availability"]["rows"]) != 48:
        raise BuildError(f"{SPROV}/MANIFEST.json: availability rows is not 48")
    if int(prov["outcomes"]["distinct_tickers"]) != 37:
        raise BuildError(f"{SPROV}/MANIFEST.json: outcomes distinct_tickers is not 37")
    prov_files = {item["path"]: item["sha256"] for item in prov["files"]}
    if prov_files.get(f"{SPROV}/availability_48.csv") != avail_sha:
        raise BuildError(f"{SPROV}/MANIFEST.json: files list does not record availability_48.csv sha")

    multistart = _csv(root, f"{MULTI}/start_diagnostics.csv")
    sel = multistart[multistart["selected"].map(lambda v: _bool(v, f"{MULTI}/start_diagnostics.csv:selected"))]
    delivered_nc = sel[sel["status"].astype(float) != 0.0]
    split = delivered_nc.groupby("config").size().to_dict()
    if len(multistart.groupby(["config", "origin"])) != 96:
        raise BuildError(f"{MULTI}/start_diagnostics.csv: expected 96 cells")
    if len(sel) != 96:
        raise BuildError(f"{MULTI}/start_diagnostics.csv: expected 96 selected starts")
    if len(delivered_nc) != 27 or split != {"no_transfer": 24, "seasonal_reg_on": 3}:
        raise BuildError(f"{MULTI}/start_diagnostics.csv: delivered-not-converged split changed")
    facts["map_delivered_not_converged"] = 27
    facts["map_cells"] = 96

    pp_cats = _csv(root, f"{PP}/categories.csv")
    status_counts = pp_cats["status"].value_counts().to_dict()
    if {k: int(v) for k, v in status_counts.items()} != {"partial": 4, "absent": 2}:
        raise BuildError(f"{PP}/categories.csv: category status counts changed")
    if set(pp_cats[pp_cats["status"] == "absent"]["category"].astype(int)) != {3, 6}:
        raise BuildError(f"{PP}/categories.csv: absent categories are not 3 and 6")
    pp_index = _csv(root, f"{PP}/index.csv")
    if len(pp_index) != 10:
        raise BuildError(f"{PP}/index.csv: expected 10 cells")
    if set(pp_index["inference_class"].astype(str)) != {"vi_meanfield"}:
        raise BuildError(f"{PP}/index.csv: inference_class is not vi_meanfield")
    if set(pp_index["label"].astype(str)) != {"posterior_predictive"}:
        raise BuildError(f"{PP}/index.csv: label is not posterior_predictive")
    facts["pp_cells"] = len(pp_index)

    acc = _csv(root, f"{CAL}/accounting.csv")

    def acc_obs(scope: str, item: str) -> int:
        hit = acc[(acc["scope"] == scope) & (acc["item"] == item)]
        if len(hit) != 1:
            raise BuildError(f"{CAL}/accounting.csv: expected one {scope}/{item} row")
        return _as_int(hit.iloc[0]["observed"], f"{CAL}/accounting.csv:{item}:observed")

    if acc_obs("main_census", "predictive_cells") != 124:
        raise BuildError(f"{CAL}/accounting.csv: predictive_cells is not 124")
    if acc_obs("main_census", "predictive_and_per_horizon_files") != 248:
        raise BuildError(f"{CAL}/accounting.csv: predictive_and_per_horizon_files is not 248")
    if acc_obs("artifact_class", "class_a_scored_cells") != 10 or acc_obs("main_census", "canonical_distinct_sets") != 116:
        raise BuildError(f"{CAL}/accounting.csv: scored/canonical counts changed")
    cal_manifest = _json(root, f"{CAL}/MANIFEST.json")
    if (
        _as_int(cal_manifest["counts"]["scored_cells"], f"{CAL}/MANIFEST.json:scored_cells") != 10
        or _as_int(cal_manifest["counts"]["scored_canonical_sets"], f"{CAL}/MANIFEST.json:scored_canonical_sets") != 8
        or _as_int(cal_manifest["counts"]["canonical_distinct_sets"], f"{CAL}/MANIFEST.json:canonical_distinct_sets") != 116
    ):
        raise BuildError(f"{CAL}/MANIFEST.json: scored/canonical counts changed")
    if acc_obs("artifact_class", "class_b_accounted_not_scored") != 114:
        raise BuildError(f"{CAL}/accounting.csv: class B count is not 114")
    if len(_csv(root, f"{CAL}/protocol_gaps.csv")) != 13:
        raise BuildError(f"{CAL}/protocol_gaps.csv: expected 13 protocol gaps")
    facts["cal_cells"] = 124
    facts["cal_files"] = 248
    facts["cal_scored"] = 10
    facts["cal_canonical"] = 8
    facts["cal_unscored"] = 114
    facts["cal_protocol_gaps"] = 13

    four = _json(root, f"{FOUR}/MANIFEST.json")
    fc = four["counts"]
    if (
        int(fc["arms"]) != 4
        or int(fc["cells_complete"]) != 96
        or int(fc["units_per_arm"]) != 8925
        or int(fc["origins"]) != 24
        or int(fc["series"]) != 386
        or int(fc["failures"]) != 0
    ):
        raise BuildError(f"{FOUR}/MANIFEST.json: counts changed")
    if not any("not a clean factorial" in note for note in four["non_claims"]):
        raise BuildError(f"{FOUR}/MANIFEST.json: non-factorial confound disclosure missing")
    facts["four_arm_units"] = 8925
    facts["four_arm_origins"] = 24

    negt = _json(root, f"{NEGT}/MANIFEST.json")
    nc = negt["counts"]
    if (
        int(nc["pairs"]) != 2
        or int(nc["units_per_pair"]) != 11421
        or int(nc["regime_rows"]) != 16
        or int(nc["origin_blocks"]) != 4
        or int(nc["origins"]) != 24
    ):
        raise BuildError(f"{NEGT}/MANIFEST.json: counts changed")
    nlabels = negt["labels"]
    if (
        nlabels.get("formal_significance_claim") is not False
        or nlabels.get("heterogeneity_or_between_regime_contrast_claim") is not False
        or nlabels.get("high_weight_list_not_point_in_time") is not True
        or nlabels.get("outcome_blind_regime_rules") is not True
    ):
        raise BuildError(f"{NEGT}/MANIFEST.json: labels changed")

    negc = _json(root, f"{NEGC}/MANIFEST.json")
    ncc = negc["counts"]
    if (
        int(ncc["cells_complete"]) != 48
        or int(ncc["origins"]) != 24
        or int(ncc["origin_blocks"]) != 4
        or int(ncc["paired_units"]) != 288
    ):
        raise BuildError(f"{NEGC}/MANIFEST.json: counts changed")
    nc_pair = _json(root, f"{NEGC}/paired_gold_vs_smp.json")
    if int(nc_pair["n_paired_units"]) != 288 or int(nc_pair["bootstrap"]["seed"]) != 0:
        raise BuildError(f"{NEGC}/paired_gold_vs_smp.json: paired units/bootstrap seed changed")
    if int(nc_pair["bootstrap"]["n_origin_blocks"]) != 4 or int(nc_pair["bootstrap"]["n_series"]) != 12:
        raise BuildError(f"{NEGC}/paired_gold_vs_smp.json: bootstrap block/series count changed")
    if negc["labels"].get("high_weight_list_not_point_in_time") is not True:
        raise BuildError(f"{NEGC}/MANIFEST.json: high-weight non-point-in-time label missing")
    facts["neg_control_paired_diff"] = float(nc_pair["median_paired_diff"])
    facts["neg_control_rate"] = float(nc_pair["negative_transfer_rate"])

    rs = _json(root, f"{RS}/MANIFEST.json")
    rsc = rs["counts"]
    if (
        int(rsc["cells_complete"]) != 288
        or int(rsc["configs"]) != 4
        or int(rsc["origins"]) != 24
        or int(rsc["seeds"]) != 3
        or int(rsc["smart_home_cells"]) != 18
        or int(rsc["smart_home_units_total"]) != 72
    ):
        raise BuildError(f"{RS}/MANIFEST.json: counts changed")
    if rs["labels"].get("seed_distribution_or_inference_claim") is not False:
        raise BuildError(f"{RS}/MANIFEST.json: seed-distribution label changed")
    if rs["labels"].get("uncertainty_or_calibration_claim") is not False:
        raise BuildError(f"{RS}/MANIFEST.json: uncertainty label changed")

    cov = _json(root, f"{COV}/MANIFEST.json")
    cc = cov["counts"]
    if int(cc["classification_rows"]) != 4 or int(cc["n_paired"]) != 22842 or int(cc["origins"]) != 24:
        raise BuildError(f"{COV}/MANIFEST.json: counts changed")
    cov_cls = _csv(root, f"{COV}/classification.csv")
    sel_cov = cov_cls[cov_cls["selected"].map(lambda v: _bool(v, f"{COV}/classification.csv:selected"))]
    if len(sel_cov) != 1 or str(sel_cov.iloc[0]["outcome_wording"]) != (
        "attempted; no source posterior meets the usability gate, so no covariance evidence exists"
    ):
        raise BuildError(f"{COV}/classification.csv: selected wording changed")
    if _as_int(sel_cov.iloc[0]["n_sources_usable"], f"{COV}:n_sources_usable") != 0:
        raise BuildError(f"{COV}/classification.csv: n_sources_usable is not 0")
    if _as_int(sel_cov.iloc[0]["n_origins_meaningful"], f"{COV}:n_origins_meaningful") != 0:
        raise BuildError(f"{COV}/classification.csv: n_origins_meaningful is not 0")

    seas = _json(root, f"{SEAS}/MANIFEST.json")
    if seas["decision"].get("decision") != "smoothing_not_required":
        raise BuildError(f"{SEAS}/MANIFEST.json: decision changed")
    if seas["decision"].get("model_change_applied") is not False:
        raise BuildError(f"{SEAS}/MANIFEST.json: model_change_applied changed")
    sev = seas["decision"]["evidence"]
    if int(sev["elbo_cells"]) != 10 or int(sev["nuts_rows"]) != 34 or int(sev["nuts_cap_active_rows"]) != 0:
        raise BuildError(f"{SEAS}/MANIFEST.json: decision evidence counts changed")
    if int(sev["cap_active_boundary_rows"]) != 1:
        raise BuildError(f"{SEAS}/MANIFEST.json: cap-active boundary row count changed")
    if not any("not a NUTS posterior" in note for note in seas["non_claims"]):
        raise BuildError(f"{SEAS}/MANIFEST.json: mean-field-not-NUTS non-claim missing")
    seas_gaps = _csv(root, f"{SEAS}/protocol_gaps.csv")
    if not (
        (seas_gaps["gap_id"] == "g2_no_cap_active_real_target_nuts_fit").any()
        and (seas_gaps["status"] == "unmet_out_of_budget").any()
    ):
        raise BuildError(f"{SEAS}/protocol_gaps.csv: cap-active-NUTS gap row missing")
    seas_bnd = _csv(root, f"{SEAS}/boundary_summary.csv")
    cap_b = seas_bnd[seas_bnd["cap_active"].map(lambda v: _bool(v, f"{SEAS}/boundary_summary.csv:cap_active"))]
    if len(cap_b) != 1 or _as_num(cap_b.iloc[0]["frac_active"], "seas:frac_active") != 0.0:
        raise BuildError(f"{SEAS}/boundary_summary.csv: cap-active boundary row changed")
    if _as_num(cap_b.iloc[0]["frac_near_boundary"], "seas:frac_near_boundary") != 0.0:
        raise BuildError(f"{SEAS}/boundary_summary.csv: frac_near_boundary changed")
    if str(cap_b.iloc[0]["margin_status"]) != "ok":
        raise BuildError(f"{SEAS}/boundary_summary.csv: margin_status changed")
    seas_map = _csv(root, f"{SEAS}/map_gradient_summary.csv")
    cap_m = seas_map[seas_map["cap_active_config"].map(lambda v: _bool(v, f"{SEAS}/map_gradient_summary.csv:cap_active_config"))]
    if len(cap_m) != 1 or _as_int(cap_m.iloc[0]["n_at_transform_boundary"], "seas:n_at_transform_boundary") != 0:
        raise BuildError(f"{SEAS}/map_gradient_summary.csv: cap-active MAP row changed")
    if _as_int(cap_m.iloc[0]["n_nonfinite_jac_l2"], "seas:n_nonfinite_jac_l2") != 0:
        raise BuildError(f"{SEAS}/map_gradient_summary.csv: n_nonfinite_jac_l2 changed")
    seas_nuts = _csv(root, f"{SEAS}/nuts_diagnostics_summary.csv")
    if len(seas_nuts) != 34 or any(_bool(v, f"{SEAS}/nuts_diagnostics_summary.csv:cap_active") for v in seas_nuts["cap_active"]):
        raise BuildError(f"{SEAS}/nuts_diagnostics_summary.csv: NUTS rows are not 34 cap-inactive")
    facts["seas_nuts_rows"] = 34
    facts["seas_elbo_max_tail"] = float(sev["elbo_max_tail_rel_change"])

    para = _json(root, f"{PARA}/MANIFEST.json")
    pdec = para["decision"]
    pev = pdec["evidence"]
    if pdec.get("decision") != "sensitivity_not_required":
        raise BuildError(f"{PARA}/MANIFEST.json: decision changed")
    if int(pev["all_sources"]["n_sources"]) != 26 or int(pev["all_sources"]["n_scalars"]) != 332:
        raise BuildError(f"{PARA}/MANIFEST.json: source/scalar census changed")
    if int(pev["eligible_sources"]["n_sources"]) != 2 or int(pev["eligible_sources"]["n_scalars"]) != 20:
        raise BuildError(f"{PARA}/MANIFEST.json: eligible census changed")
    if int(pev["eligible_sources"]["flagged_count"]) != 0:
        raise BuildError(f"{PARA}/MANIFEST.json: eligible flagged count changed")
    if int(pev["descriptive_only_sources"]["n_sources"]) != 24:
        raise BuildError(f"{PARA}/MANIFEST.json: descriptive-only source count changed")
    if int(pev["descriptive_only_sources"]["n_scalars"]) != 312:
        raise BuildError(f"{PARA}/MANIFEST.json: descriptive-only scalar count changed")
    if not any("moment matching is not validated" in note for note in para["non_claims"]):
        raise BuildError(f"{PARA}/MANIFEST.json: moment-matching non-claim missing")
    pacc = _csv(root, f"{PARA}/accounting.csv")
    ptot = pacc[pacc["scope"] == "total::all"]
    if len(ptot) != 1 or _as_int(ptot.iloc[0]["dropped_scalars"], "para:dropped_scalars") != 0:
        raise BuildError(f"{PARA}/accounting.csv: total dropped_scalars changed")
    facts["para_source_sets"] = 26
    facts["para_scalars"] = 332
    facts["para_eligible_flagged"] = 0

    anchors = _json(root, f"{HPROV}/anchors.json")
    if anchors.get("task_id") != "T-028" or len(anchors.get("anchors", [])) != 4:
        raise BuildError(f"{HPROV}/anchors.json: expected T-028 with four historical anchors")
    prov_text = (root / "PROVENANCE.md").read_text(encoding="utf-8")
    hist_name = "historical" + "_provenance"
    if "T-028" not in prov_text or hist_name not in prov_text:
        raise BuildError(f"PROVENANCE.md: missing T-028/{hist_name} anchor")
    facts["historical_anchors"] = 4

    # The refreshed disclosure and README must cite every pinned manifest sha.
    docs = (root / PKG.relative_to(root) / "DISCLOSURES.md").read_text(encoding="utf-8")
    readme = (root / PKG.relative_to(root) / "README.md").read_text(encoding="utf-8")
    for bundle, pin in EXPECTED_MANIFEST_SHA.items():
        if pin not in docs:
            raise BuildError(f"DISCLOSURES.md: does not cite {bundle} sha256 {pin}")
        if pin not in readme:
            raise BuildError(f"README.md: does not cite {bundle} sha256 {pin}")
    for path, pin in EXPLICIT_FILE_PIN.items():
        if pin not in docs:
            raise BuildError(f"DISCLOSURES.md: does not cite {path} sha256 {pin}")
    for needle in (
        "supersede",
        "NOT complete",
        "P2-3",
        "B-05",
        "B-06",
        "37",
        "22",
        "B-07",
        "27/96",
        "114",
        "13",
        "0/24",
        "smoothing_not_required",
        "sensitivity_not_required",
        "no_empirical_claim",
        "approximate",
        "not point-in-time",
    ):
        if needle not in docs:
            raise BuildError(f"DISCLOSURES.md: missing required disclosure text {needle!r}")
    for table_file in TABLE_FILES:
        if Path(table_file).name not in readme:
            raise BuildError(f"README.md: missing table {table_file}")
        if Path(table_file).name not in docs:
            raise BuildError(f"DISCLOSURES.md: missing table {table_file}")
    for needle in ("build.py", "--check", "--json", "--freeze-manifest", "fixed point", "NOT complete"):
        if needle not in readme:
            raise BuildError(f"README.md: missing required text {needle!r}")
    return facts


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


@dataclass
class BuildResult:
    root: Path
    tables: dict[str, str]
    claims: list[dict]
    gaps: list[dict]
    checks: dict
    inputs: list[pt.InputFact]
    problems: list[str] = field(default_factory=list)


def _claim_from_cell(cell_obj: pt.Cell, shas: dict[str, str]) -> dict:
    seed = cell_obj.seed
    text = cell_obj.text
    if seed is None:
        suffix = SEED_RULE_SUFFIX.get(cell_obj.artifact)
        if suffix is None:
            raise BuildError(
                f"claim {cell_obj.table}:{cell_obj.row}:{cell_obj.col}: seed=null but no documented "
                f"bundled seed rule is registered for {cell_obj.artifact}"
            )
        text = text + suffix
    if "seed=" not in text and seed is not None:
        text = text + f"; seed={seed} from the source cell"
    return {
        "id": f"p2_3/{cell_obj.table}:{cell_obj.row}:{cell_obj.col}",
        "paper": "main",
        "value": cell_obj.claim_value,
        "text": text,
        "artifact": cell_obj.artifact,
        "manifest_sha": shas[cell_obj.manifest],
        "config": cell_obj.config,
        "seed": seed,
    }


def build_in_memory(root: Path, strict_inputs: bool = True) -> BuildResult:
    facts, problems = validate_inputs(root, strict=strict_inputs)
    shas = _manifest_shas(facts)
    tables: list[pt.Table] = [
        build_posterior_predictive(root, shas),
        build_calibration(root, shas),
        build_four_arm(root, shas),
        build_negative_transfer(root, shas),
        build_negative_control(root, shas),
        build_repeated_seeds(root, shas),
        build_covariance(root, shas),
        build_seasonal(root, shas),
        build_parametric(root, shas),
    ]
    claims: list[dict] = []
    gaps: list[dict] = []
    for table in tables:
        for c in table.cells:
            if c.is_decimal:
                claims.append(_claim_from_cell(c, shas))
        gaps.extend(table.gaps)
    facts_summary = validate_facts(root, shas)
    by_table = {}
    for table in tables:
        by_table[table.path] = sum(1 for c in table.cells if c.is_decimal)
    checks = {
        "tables": len(tables),
        "claims": len(claims),
        "table_decimals": sum(by_table.values()),
        "table_decimals_by_table": by_table,
        "gaps": len(gaps),
        "facts": facts_summary,
    }
    tables_payload = {table.path: table.text for table in tables}
    return BuildResult(
        root=root,
        tables=tables_payload,
        claims=claims,
        gaps=gaps,
        checks=checks,
        inputs=facts,
        problems=problems,
    )


def write_outputs(result: BuildResult, out_dir: Path) -> None:
    for relpath, text in result.tables.items():
        pt.write_text(out_dir / relpath, text)
    pt.write_json(
        out_dir / "claims_draft_p2_3.json",
        {
            "schema": SCHEMA,
            "paper": "main",
            "note": (
                "Generated by fixed_case_studies/p2_3_evidence/build.py from committed post-T-026 "
                "sealed bundles. Merge into paper/CLAIMS.json in PAPER; do not hand-edit. "
                "P2-3/B-05/B-06 are not complete until PAPER edits and builds the manuscripts."
            ),
            "claims": result.claims,
        },
    )
    pt.write_csv(
        out_dir / "gaps.csv",
        ["table", "row", "column", "reason", "missing_artifact"],
        result.gaps,
    )


def build(out_dir: str | Path | None = None) -> BuildResult:
    root = ROOT
    target = Path(out_dir) if out_dir is not None else DEFAULT_OUT
    result = build_in_memory(root)
    write_outputs(result, target)
    return result


# ---------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------


def _diff_line(committed: str, rebuilt: str) -> str:
    c = committed.splitlines()
    r = rebuilt.splitlines()
    for i, (a, b) in enumerate(zip(c, r), start=1):
        if a != b:
            return f"line {i}: committed {a!r} != rebuilt {b!r}"
    if len(c) != len(r):
        return f"line count {len(c)} != {len(r)}"
    return "no line differs"


def _read_csv_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _check_fixed_point(result: BuildResult, root: Path, target: Path) -> list[str]:
    errors: list[str] = []
    pkg_root = root / PKG.relative_to(ROOT)
    manifest_path = pkg_root / "MANIFEST.json"
    sums_path = pkg_root / "SHA256SUMS"
    if not manifest_path.is_file():
        return [f"missing fixed-point manifest {manifest_path.relative_to(root).as_posix()}"]
    if not sums_path.is_file():
        return [f"missing fixed-point SHA256SUMS {sums_path.relative_to(root).as_posix()}"]
    manifest = load_json(manifest_path)
    if manifest.get("task_id") != TASK_ID:
        errors.append(f"MANIFEST.json: task_id {manifest.get('task_id')!r} != {TASK_ID}")
    if manifest.get("base_sha") != BASE_SHA:
        errors.append(f"MANIFEST.json: base_sha {manifest.get('base_sha')!r} != {BASE_SHA}")
    if not isinstance(manifest.get("code_head_sha"), str) or len(manifest.get("code_head_sha", "")) != 40:
        errors.append("MANIFEST.json: code_head_sha is not a 40-hex commit id")
    for rel_repo, recorded in manifest.get("outputs", {}).items():
        path = root / rel_repo
        if not path.is_file():
            errors.append(f"MANIFEST.json output missing: {rel_repo}")
        elif sha256_file(path) != recorded:
            errors.append(f"MANIFEST.json output sha mismatch: {rel_repo}")
    for rel_repo, recorded in manifest.get("tables", {}).items():
        path = root / rel_repo
        if not path.is_file():
            errors.append(f"MANIFEST.json table missing: {rel_repo}")
        elif sha256_file(path) != recorded.get("sha256"):
            errors.append(f"MANIFEST.json table sha mismatch: {rel_repo}")
    for name, recorded in manifest.get("code", {}).items():
        path = pkg_root / name
        if not path.is_file() or sha256_file(path) != recorded:
            errors.append(f"MANIFEST.json code sha mismatch: {name}")
    for name, recorded in manifest.get("docs", {}).items():
        path = pkg_root / name
        if not path.is_file() or sha256_file(path) != recorded:
            errors.append(f"MANIFEST.json doc sha mismatch: {name}")
    manifest_inputs = manifest.get("inputs", {})
    if set(manifest_inputs) != set(INPUTS):
        errors.append("MANIFEST.json: input registry path set differs from build.py INPUTS")
    for fact in result.inputs:
        entry = manifest_inputs.get(fact.path, {})
        if entry.get("sha256") != fact.sha256:
            errors.append(f"MANIFEST.json input sha mismatch: {fact.path}")
        if entry.get("bundle_manifest_sha256") != fact.bundle_manifest_sha256:
            errors.append(f"MANIFEST.json input manifest sha mismatch: {fact.path}")
    if manifest.get("claims", {}).get("count") != len(result.claims):
        errors.append("MANIFEST.json: claims count disagrees with re-derived claims")
    if manifest.get("tables_count") is not None and manifest.get("tables_count") != len(result.tables):
        errors.append("MANIFEST.json: table count disagrees with re-derived tables")
    listed = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if "  " not in line:
            errors.append(f"SHA256SUMS: malformed line {line!r}")
            continue
        digest, rel_repo = line.split("  ", 1)
        listed[rel_repo] = digest
        path = root / rel_repo
        if not path.is_file():
            errors.append(f"SHA256SUMS: missing file {rel_repo}")
        elif sha256_file(path) != digest:
            errors.append(f"SHA256SUMS: sha mismatch {rel_repo}")
    expected_sums = {
        p.relative_to(root).as_posix()
        for p in pkg_root.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }
    if set(listed) != expected_sums:
        missing = sorted(expected_sums - set(listed))
        extra = sorted(set(listed) - expected_sums)
        errors.append(f"SHA256SUMS: file set differs (missing={missing}, extra={extra})")
    return errors


def check(out_dir: str | Path | None = None) -> tuple[bool, list[str], dict]:
    root = ROOT
    target = Path(out_dir) if out_dir is not None else DEFAULT_OUT
    errors: list[str] = []
    _facts, pre_problems = validate_inputs(root, strict=False)
    missing = [
        p
        for p in pre_problems
        if p.startswith(("missing input ", "missing bundle manifest "))
    ]
    if missing:
        return False, missing, {}
    try:
        result = build_in_memory(root, strict_inputs=False)
    except BuildError as exc:
        return False, [str(exc)], {}

    recomputed_manifests = {f.bundle_manifest: f.bundle_manifest_sha256 for f in result.inputs}
    bad_bundles = {
        bundle
        for bundle, sha in recomputed_manifests.items()
        if bundle in EXPECTED_MANIFEST_SHA and sha != EXPECTED_MANIFEST_SHA[bundle]
    }
    # Build a map from artifact path to claim ids for row-naming on tamper.
    rebuilt_by_id = {c["id"]: c for c in result.claims}
    artifact_to_claims: dict[str, list[str]] = {}
    for cid, c in rebuilt_by_id.items():
        artifact_to_claims.setdefault(c["artifact"], []).append(cid)
    enriched: list[str] = []
    for problem in result.problems:
        rows = []
        for artifact, cids in sorted(artifact_to_claims.items()):
            if artifact in problem:
                rows.extend(sorted(cids)[:2])
        if rows:
            enriched.append(f"{problem} [affected row e.g. {rows[0]}]")
        else:
            enriched.append(problem)
    errors = enriched

    for bundle in sorted(bad_bundles):
        affected = sorted(
            cid for cid, c in rebuilt_by_id.items()
            if INPUTS.get(c["artifact"]) == bundle
        )
        sample = affected[0] if affected else "none"
        msg = (
            f"pinned bundle manifest changed: {bundle} recomputed "
            f"{recomputed_manifests[bundle]} != pinned {EXPECTED_MANIFEST_SHA[bundle]}"
        )
        if not any(bundle in e for e in errors):
            errors.append(msg + f" [affected row e.g. {sample}]")
        else:
            errors.append(f"{msg} [affected row e.g. {sample}]")

    committed_claims_path = target / "claims_draft_p2_3.json"
    if not committed_claims_path.is_file():
        return False, errors + [f"missing committed output {committed_claims_path}"], {}
    committed_payload = load_json(committed_claims_path)
    if committed_payload.get("schema") != SCHEMA or committed_payload.get("paper") != "main":
        errors.append("claims_draft_p2_3.json: schema/paper does not match vangja-claims/1 main")
    committed_claims = committed_payload.get("claims", [])
    by_id = {c.get("id"): c for c in committed_claims}
    if len(by_id) != len(committed_claims):
        errors.append("claims_draft_p2_3.json: duplicate claim ids")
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

    committed_by_table: dict[str, list[dict]] = {rel: [] for rel in TABLE_FILES}
    for c in committed_claims:
        cid = str(c.get("id", ""))
        prefix = "p2_3/"
        if cid.startswith(prefix) and ":" in cid[len(prefix):]:
            table = cid[len(prefix):].split(":", 1)[0]
            if table in committed_by_table:
                committed_by_table[table].append(c)
    for rel in TABLE_FILES:
        path = target / rel
        if not path.is_file():
            errors.append(f"missing committed table {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        tokens = pt.normalise_tokens(text)
        claimed_counter = {}
        for c in committed_by_table[rel]:
            val = str(c["value"])
            claimed_counter[val] = claimed_counter.get(val, 0) + 1
        token_counter: dict[str, int] = {}
        for token in tokens:
            token_counter[token] = token_counter.get(token, 0) + 1
        lines = text.splitlines()
        for token, count in sorted(token_counter.items()):
            if claimed_counter.get(token, 0) < count:
                hit_line = next(
                    (i for i, line in enumerate(lines, start=1) if token in line.replace("$-$", "-")),
                    None,
                )
                errors.append(
                    f"{rel}: decimal {token} has no claims_draft entry (line {hit_line})"
                )
        for val, count in sorted(claimed_counter.items()):
            if token_counter.get(val, 0) < count:
                cids = sorted(
                    str(c.get("id")) for c in committed_by_table[rel] if str(c.get("value")) == val
                )
                errors.append(
                    f"{rel}: claim value {val} is not printed in the table (claim {cids[0] if cids else 'unknown'})"
                )
        rebuilt = result.tables[rel]
        if text != rebuilt:
            errors.append(
                f"{rel}: committed table differs from the rebuilt table ({_diff_line(text, rebuilt)})"
            )
    committed_gaps = _read_csv_rows(target / "gaps.csv")
    if committed_gaps != result.gaps:
        errors.append(
            f"gaps.csv: committed {len(committed_gaps)} rows != re-derived {len(result.gaps)} rows"
        )
        for c, r in zip(committed_gaps, result.gaps):
            if c != r:
                errors.append(f"gaps.csv row {c.get('table')}/{c.get('row')}: committed {c} != re-derived {r}")
    if target.resolve() == DEFAULT_OUT.resolve():
        errors.extend(_check_fixed_point(result, root, target))

    errors = list(dict.fromkeys(errors))
    summary = {
        "tables": len(result.tables),
        "claims": len(result.claims),
        "table_decimals": result.checks["table_decimals"],
        "table_decimals_by_table": result.checks["table_decimals_by_table"],
        "gaps": len(result.gaps),
        "checks": result.checks,
        "inputs": [f.path for f in result.inputs],
    }
    return not errors, errors, summary


# ---------------------------------------------------------------------------
# Package manifest and fixed point
# ---------------------------------------------------------------------------


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def write_package_manifest() -> dict:
    result = build_in_memory(ROOT)
    write_outputs(result, DEFAULT_OUT)
    head = pt.code_head(ROOT)
    if head is None:
        raise BuildError("--freeze-manifest requires a git worktree so code_head_sha names a commit")
    output_paths = list(TABLE_FILES) + ["claims_draft_p2_3.json", "gaps.csv"]
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "task_id": TASK_ID,
        "origin": "PLAN:P2-3 (WORK half; P2-3/B-05/B-06 are NOT complete until PAPER edits and builds the manuscripts)",
        "base_sha": BASE_SHA,
        "code_head": head,
        "code_head_sha": head,
        "code_head_semantics": (
            "the commit whose tree contains build.py, README.md, DISCLOSURES.md and generated/; the "
            "commit that adds MANIFEST.json and SHA256SUMS is its child and changes no generated byte. "
            "code_head_sha repeats code_head under the key the pre-merge provenance gate reads "
            "(gates.ts inspectManifest: commit_sha|code_head_sha)."
        ),
        "design": (
            "Pure offline deterministic build and verification over committed tracked files in nine "
            "post-T-026 sealed bundles plus pre-T-026 disclosure inputs. No fit, refit, sampler, "
            "alternative approximation, forecast, data fetch, network, GPU, HPC, results-tree read or "
            "write, selection, ranking or re-scoring. Re-derives committed structured decimals into "
            "tables and claims and refreshes disclosure wording from committed artifacts."
        ),
        "seeds": {
            "fits_run_by_this_package": 0,
            "note": (
                "No fit runs here; zero fits, zero new seeds, no random number drawn. A claim's seed is "
                "the source cell's target_seed when the source row is a single cell and null for "
                "aggregates whose documented bundled seed rule is cited in the claim text."
            ),
            "posterior_predictive": (
                "stocks target seeds 42,43,44,45 at origin 2023-01-01 with source seed 120042; "
                "smart-home target seed 42 with source seed 42 "
                "(posterior_predictive/MANIFEST.json:seeds)"
            ),
            "calibration": (
                "canonical cell target_seed joined from calibration/cells.csv; frozen rules "
                "seed_for(origin_index, config_index) and FINALIST_SEEDS=(42,20240816,7) "
                "(calibration/MANIFEST.json:seeds)"
            ),
            "four_arm": (
                "dev_arm_seeds plus combined_target_seed_rule=42+100*origin_index+8 and "
                "source_seed_rule (four_arm/MANIFEST.json:seeds)"
            ),
            "negative_transfer": "no random number drawn; seeds not consumed (negative_transfer/MANIFEST.json:seeds)",
            "negative_control": (
                "cell_seed=seed_for(origin_index, arm_index)=42+100*origin_index+arm_index; bootstrap "
                "seed 0 (negative_control/MANIFEST.json:seed_policy; paired_gold_vs_smp.json:bootstrap.seed)"
            ),
            "repeated_seeds": (
                "cell_seed=FINALIST_SEEDS=(42,20240816,7) and source_seed_for rule "
                "(repeated_seeds/MANIFEST.json:seed_policy)"
            ),
            "covariance_evaluation": (
                "target_seed_rule=seed_for(origin_index, config_index) and source_seed_rule "
                "(covariance_evaluation/MANIFEST.json:seeds)"
            ),
            "seasonal_diagnostics": (
                "target seeds 42,43,44,45 at stocks origin 2023-01-01 and 42 for smart-home cells "
                "(seasonal_diagnostics/MANIFEST.json:seed_cells)"
            ),
            "parametric_sensitivity": (
                "no model fitted and no random number drawn; frozen base seed 42 unchanged and unused "
                "(parametric_sensitivity/MANIFEST.json:seeds.used=false)"
            ),
        },
        "code": {
            "build.py": sha256_file(PKG / "build.py"),
            "__init__.py": sha256_file(PKG / "__init__.py"),
        },
        "docs": {
            "README.md": sha256_file(PKG / "README.md"),
            "DISCLOSURES.md": sha256_file(PKG / "DISCLOSURES.md"),
        },
        "command": "uv run python fixed_case_studies/p2_3_evidence/build.py",
        "check_command": "uv run python fixed_case_studies/p2_3_evidence/build.py --check",
        "json_command": "uv run python fixed_case_studies/p2_3_evidence/build.py --json",
        "freeze_command": "uv run python fixed_case_studies/p2_3_evidence/build.py --freeze-manifest",
        "regeneration": (
            "Outputs regenerate byte-for-byte on the committed inputs via the default build and --check; "
            "no fit, data fetch, network, GPU or HPC is used."
        ),
        "git_checks": {
            "tracked": sum(1 for f in result.inputs if f.tracked),
            "not_ignored": sum(1 for f in result.inputs if f.ignored is False),
            "skipped": not pt.is_git_worktree(ROOT),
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
            fact.bundle_manifest: fact.bundle_manifest_sha256
            for fact in result.inputs
            if fact.bundle_manifest in EXPECTED_MANIFEST_SHA
        },
        "explicit_file_pins": dict(EXPLICIT_FILE_PIN),
        "outputs": {},
        "tables": {},
        "tables_count": len(result.tables),
        "claims": {
            "count": len(result.claims),
            "table_decimals": result.checks["table_decimals"],
            "table_decimals_by_table": result.checks["table_decimals_by_table"],
        },
        "gaps": {
            "count": len(result.gaps),
            "rows": result.gaps,
        },
        "non_claims": [
            "Not a fit, refit, sampler, alternative approximation, forecast, results-tree write, selection, ranking or re-scoring.",
            "No new statistical derivation: every printed decimal is re-derived from a committed sealed-bundle structured field at the claimed manifest sha.",
            "P2-3/B-05/B-06 are NOT complete until the PAPER session edits and builds the manuscripts; no paper/** or CLAIMS.json edit is made here.",
            "The T-026/T-027 packages remain historical evidence at their own heads and are not edited.",
            "Fixed-point ceiling: a coordinated rewrite of generated outputs + MANIFEST.json + SHA256SUMS is not cryptographically detectable; a clean clone verifies committed hashes, tables and the fixed point but cannot re-hash gitignored upstream payloads.",
            "The package reads no paper/**, results tree, units_*.csv, loo_*.csv or .pi/artifacts/** file.",
        ],
        "fixed_point": (
            "MANIFEST.json cannot contain its own sha256 or SHA256SUMS's; its outputs cover the nine "
            "tables, claims_draft_p2_3.json and gaps.csv, its code/docs blocks cover build.py, "
            "__init__.py, README.md and DISCLOSURES.md. SHA256SUMS records repo-root-relative paths "
            "and covers every package file except SHA256SUMS itself, including MANIFEST.json, "
            "README.md and DISCLOSURES.md. `sha256sum -c fixed_case_studies/p2_3_evidence/SHA256SUMS` "
            "from the repo root verifies the fixed point; --check re-derives the generated outputs and "
            "verifies MANIFEST.json outputs/inputs/code/docs and SHA256SUMS."
        ),
        "sha256sums": {
            "path": "fixed_case_studies/p2_3_evidence/SHA256SUMS",
            "paths": "repo-root-relative",
            "covers": "every package file except SHA256SUMS itself (MANIFEST.json and README.md are inside)",
            "manifest_inside_sums": True,
            "readme_inside_sums": True,
            "manifest_covers": "generated outputs, code, docs and inputs; not MANIFEST.json itself or SHA256SUMS",
        },
        "validation": result.checks,
    }
    for relpath in TABLE_FILES:
        text = result.tables[relpath]
        manifest["tables"][rel(PKG / "generated" / relpath)] = {
            "decimals": len(pt.normalise_tokens(text)),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    for relpath in output_paths:
        manifest["outputs"][rel(PKG / "generated" / relpath)] = sha256_file(PKG / "generated" / relpath)

    pt.write_json(PKG / "MANIFEST.json", manifest)

    package_files: list[str] = []
    for path in sorted(PKG.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.name == "SHA256SUMS":
            continue
        package_files.append(rel(path))
    lines = [f"{sha256_file(ROOT / r)}  {r}" for r in package_files]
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
                    f"({summary['table_decimals']} table decimals), {summary['gaps']} gaps"
                )
            return 0
        result = build(args.out_dir)
        if args.json:
            print(
                json.dumps(
                    {
                        "tables": list(result.tables),
                        "tables_count": len(result.tables),
                        "claims": len(result.claims),
                        "table_decimals": result.checks["table_decimals"],
                        "table_decimals_by_table": result.checks["table_decimals_by_table"],
                        "gaps": result.gaps,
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
                f"({result.checks['table_decimals']} table decimals), {len(result.gaps)} gaps "
                f"-> {Path(args.out_dir) if args.out_dir else DEFAULT_OUT}"
            )
        return 0
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
