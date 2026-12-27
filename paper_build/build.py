#!/usr/bin/env python3
"""Regenerate the paper tables, results prose and claims registry from committed artifacts.

This is the PAPER-phase build step behind ``paper_build`` / ``make verify``.
Every empirical decimal printed in ``paper/main/generated/**``,
``paper/jss/generated/**`` and ``paper/CLAIMS.json`` is regenerated from the
sealed, committed bundles under ``fixed_case_studies/`` by the package builders
(``paper_tables``, ``p2_3_evidence``, ``jss_paper``) plus the committed
``scaling_sensitivity`` bundle. No fit, network request or results-tree read
happens here.

Usage:
    uv run python paper_build/build.py            # regenerate paper generated/** + CLAIMS.json
    uv run python paper_build/build.py --check    # verify byte-identical regeneration + token coverage
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper_build.legacy_tables import simplify_legacy_table

from fixed_case_studies.jss_paper import build as jssb
from fixed_case_studies.p2_3_evidence import build as p23
from fixed_case_studies.paper_tables import build as pt

MAIN_GEN = ROOT / "paper" / "main" / "generated"
JSS_GEN = ROOT / "paper" / "jss" / "generated"
PAPER_GEN = ROOT / "paper" / "generated"
CLAIMS_PATH = ROOT / "paper" / "CLAIMS.json"
PAPER_MANIFEST = PAPER_GEN / "MANIFEST.json"

SCALING_DIR = ROOT / "fixed_case_studies" / "scaling_sensitivity"
SCALING_MANIFEST = "fixed_case_studies/scaling_sensitivity/MANIFEST.json"
EXPECTED_SCALING_SHA = "e97cceb29991c1b8bdceaeaabd7360a91483b87cdb8bf39776c26eba94831512"
CONFIRMATION_MANIFEST = "fixed_case_studies/confirmation/MANIFEST.json"

DECIMAL_RE = re.compile(r"(?<![\w.])[-+]?\d+\.\d+(?![\w.])")
TEX_NEGATIVE = "$-$"

# Non-empirical decimals that are typesetting coordinates (TikZ), frozen
# configuration literals quoted in the methods, or API example constants.
# They are emitted as explicit structural claims so both the paper claims
# checker and the generic traceability scanner see them as accounted for; no
# empirical value is allowed in this list.
STRUCTURAL_DECIMALS: dict[str, str] = {
    "-0.3": "TikZ figure coordinate in the manuscript",
    "-0.6": "TikZ figure coordinate in the manuscript",
    "-1.4": "TikZ figure coordinate in the manuscript",
    "-1.8": "TikZ figure coordinate in the manuscript",
    "-2.2": "TikZ figure coordinate in the manuscript",
    "-2.3": "TikZ figure coordinate in the manuscript",
    "-2.4": "TikZ figure coordinate in the manuscript",
    "-3.6": "TikZ figure coordinate in the manuscript",
    "-4.4": "TikZ figure coordinate in the manuscript",
    "0.6": "TikZ figure coordinate in the manuscript",
    "1.3": "TikZ figure coordinate in the manuscript",
    "1.8": "TikZ figure coordinate in the manuscript",
    "2.1": "TikZ figure coordinate in the manuscript",
    "2.2": "TikZ figure coordinate in the manuscript",
    "2.3": "protocol section number 2.3 cited in the scope-decision table",
    "2.4": "TikZ figure coordinate in the manuscript",
    "2.9": "TikZ figure coordinate in the manuscript",
    "3.1": "TikZ figure coordinate in the manuscript",
    "3.5": "TikZ figure coordinate in the manuscript",
    "3.9": "TikZ figure coordinate in the manuscript",
    "365.25": "yearly Fourier period in days (component configuration literal)",
    "4.4": "TikZ figure coordinate in the manuscript",
    "4.5": "TikZ figure coordinate in the manuscript",
    "5.5": "TikZ figure coordinate in the manuscript",
    "6.1": "TikZ figure coordinate in the manuscript",
    "6.4": "PyMC 6.4 release series quoted in the NUTS-backend discussion",
    "6.5": "TikZ figure coordinate in the manuscript",
    "6.9": "TikZ figure coordinate in the manuscript",
    "7.1": "TikZ figure coordinate in the manuscript",
    "7.3": "TikZ figure coordinate in the manuscript",
    "8.9": "TikZ figure coordinate in the manuscript",
    "0.9": "example target_accept setting in a code listing",
    "0.05": "component default Laplace delta scale in the components table",
    "2.5": "TikZ/figure coordinate literal in the manuscript",
    "22.5": "amsart textheight literal in the preamble",
    "14.5": "amsart textwidth literal in the preamble",
    "0.35": "amsart oddsidemargin/evensidemargin literal in the preamble",
    "-1.2": "TikZ figure coordinate in the manuscript",
    "0.4": "TikZ node-distance literal in the manuscript",
    "2.8": "TikZ/figure dimension literal in the manuscript",
    "0.8": "TikZ/figure dimension literal in the manuscript",
    "1.4": "TikZ/figure coordinate literal in the manuscript",
    "8.5": "table column width literal in the generated scope table",
    "3.2": "table column width literal in the generated benchmark results table",
    "2.6": "TikZ node minimum width literal in the manuscript",
}

# Papers in which each structural token actually occurs. Tokens not listed
# occur only in the main manuscript; these entries are the cross-paper cases
# verified against the manuscript sources (JSS-only 0.9, 2.6 and 6.4; both
# papers 0.05, 2.4 and 365.25). Every structural claim is emitted per paper so
# per-paper traceability never borrows a value from the other manuscript.
STRUCTURAL_PAPERS: dict[str, tuple[str, ...]] = {
    "0.9": ("jss",),
    "2.6": ("jss",),
    "6.4": ("jss",),
    "0.05": ("main", "jss"),
    "2.4": ("main", "jss"),
    "365.25": ("main", "jss"),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


def head_sha() -> str:
    sha = git("rev-parse", "HEAD")
    if not sha:
        raise SystemExit("paper_build: cannot resolve HEAD")
    return sha


def last_commit_for(relpath: str, fallback: str) -> str:
    sha = git("log", "-1", "--format=%H", "--", relpath)
    return sha or fallback


def manifest_for_artifact(relpath: str) -> str:
    if relpath == "PROGRESS.md":
        return CONFIRMATION_MANIFEST
    if relpath in (
        "fixed_case_studies/prior_selection/RECOMMENDATION.json",
        "fixed_case_studies/prior_selection/REPORT.md",
    ):
        # The prior_selection manifest's `artifacts` list contains only the 32
        # gitignored results tables; paper_tables/MANIFEST.json records the
        # sha256 of these two committed source files (and pins the prior
        # selection manifest itself).
        return "fixed_case_studies/paper_tables/MANIFEST.json"
    path = ROOT / relpath
    cur = path if path.is_dir() else path.parent
    while True:
        for name in ("MANIFEST.json", "manifest.json"):
            candidate = cur / name
            if candidate.is_file():
                return candidate.relative_to(ROOT).as_posix()
        if cur == ROOT or cur.parent == cur:
            break
        cur = cur.parent
    raise SystemExit(f"paper_build: no manifest bundle contains artifact {relpath}")


NUMERIC_LITERAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def numeric(value: object) -> float:
    raw = str(value).replace(TEX_NEGATIVE, "-").replace("%", "").replace(",", "").strip()
    return float(raw)


def parse_numeric_literal(value: object) -> float | None:
    """Return a float for numeric claim strings, or None for non-numeric text."""
    raw = str(value).replace(TEX_NEGATIVE, "-").replace("%", "").replace(",", "").strip()
    if not NUMERIC_LITERAL_RE.match(raw):
        return None
    return float(raw)


def normalise_claim(claim: dict, head: str) -> dict:
    original = claim["artifact"]
    manifest = manifest_for_artifact(original)
    manifest_path = ROOT / manifest
    manifest_sha = sha256_file(manifest_path)
    expected = claim.get("manifest_sha")
    special_prior = original in (
        "fixed_case_studies/prior_selection/RECOMMENDATION.json",
        "fixed_case_studies/prior_selection/REPORT.md",
    )
    if expected and expected != manifest_sha and not special_prior:
        raise SystemExit(
            f"paper_build: claim {claim.get('id')} manifest sha mismatch for {manifest}: "
            f"claim {expected} != file {manifest_sha}"
        )
    value = str(claim["value"])
    number = numeric(value)
    commit = last_commit_for(manifest, head)
    out = {
        "id": claim["id"],
        "paper": claim["paper"],
        "value": value,
        "number": number,
        "text": claim["text"],
        "artifact": manifest,
        "source_artifact": original,
        "manifest_sha": manifest_sha,
        "artifact_sha256": manifest_sha,
        "commit": commit,
        "sha": commit,
        "status": "verified",
        "config": claim.get("config"),
        "seed": claim.get("seed"),
    }
    if special_prior:
        source_sha = sha256_file(ROOT / original)
        paper_tables_manifest = json.loads(
            (ROOT / "fixed_case_studies/paper_tables/MANIFEST.json").read_text(encoding="utf-8")
        )
        recorded = (paper_tables_manifest.get("inputs", {}).get(original) or {}).get("sha256")
        if recorded != source_sha:
            raise SystemExit(
                f"paper_build: {original} sha {source_sha} does not match the "
                f"paper_tables/MANIFEST.json input pin {recorded}"
            )
        out["source_file_sha256"] = source_sha
        out["source_bundle_manifest_sha"] = str(expected)
    # Many generated tables render negative tokens as "$-$1.196"; the generic
    # traceability regex sees the positive magnitude, while paper/claims_check
    # (after the signed-decimal fix) sees -1.196. Cover both spellings.
    if number < 0:
        out["numbers"] = [number, abs(number)]
    return out


def latex_number(value: float, digits: int) -> tuple[str, str]:
    """Return (signed printed token, LaTeX token)."""
    raw = f"{value:.{digits}f}"
    if raw.startswith("-"):
        return raw, TEX_NEGATIVE + raw[1:]
    return raw, raw


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def escape_latex_prose(line: str) -> str:
    out: list[str] = []
    in_math = False
    i = 0
    while i < len(line):
        ch = line[i]
        prev = line[i - 1] if i > 0 else ""
        if ch == "$" and prev != "\\":
            in_math = not in_math
            out.append(ch)
        elif not in_math and ch == "_" and prev != "\\":
            out.append("\\_")
        elif not in_math and ch == "^" and prev != "\\":
            out.append("\\^{}")
        elif not in_math and ch == "#" and prev != "\\":
            out.append("\\#")
        elif not in_math and ch == "%" and prev != "\\":
            out.append("\\%")
        elif not in_math and ch == "&" and prev != "\\" and (i + 1 >= len(line) or line[i + 1] != " "):
            out.append("\\&")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def repair_tabular_specs(text: str) -> str:
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if "\\begin{tabular}" in line]
    for start in reversed(starts):
        end = next((j for j in range(start, len(lines)) if "\\end{tabular}" in lines[j]), None)
        if end is None:
            continue
        m = re.search(r"\\begin\{tabular\}\{([^}]*)\}", lines[start])
        if not m:
            continue
        spec = m.group(1)
        ncols = len(re.findall(r"[lcr]|p\{[^}]*\}", spec))
        maxcells = 0
        for line in lines[start + 1 : end]:
            if line.lstrip().startswith("%"):
                continue
            if line.rstrip().endswith("\\\\") and " & " in line and "\\multicolumn" not in line:
                maxcells = max(maxcells, line.rstrip()[:-2].count(" & ") + 1)
        if maxcells > ncols:
            new_spec = spec + "r" * (maxcells - ncols)
            lines[start] = lines[start].replace("\\begin{tabular}" + "{" + spec + "}", "\\begin{tabular}{" + new_spec + "}")
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def fit_tables(text: str) -> str:
    """Escape LaTeX specials in generated tables and balance braces.

    The sealed package tables are generated for byte-identity and contain raw
    ``%``, ``_`` and single ``&`` signs in prose cells, plus a few table
    \\multicolumn notes with a missing closing brace. The paper build escapes
    those specials and balances braces without changing any printed value or
    claim.  Tables are intentionally **not** wrapped in
    ``\\resizebox{\\textwidth}{!}``: that made wide tables unreadable; the
    ``/paper`` layout pass instead selects readable fonts and landscape
    ``sidewaystable`` placement based on column count.
    """
    text = repair_tabular_specs(text)
    out: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("%"):
            out.append(line.replace("claims_draft_jss.json", "paper/CLAIMS.json"))
            continue
        fixed = escape_latex_prose(line)
        # Long table-note rows were single-line multicolumn text; convert them
        # to a wrapping p-column so they do not force extreme page overflow.
        if r"\multicolumn" in fixed and len(fixed) > 160:
            fixed = re.sub(
                r"(\\multicolumn\{[0-9]+\})\{l\}",
                lambda m: m.group(1) + r"{p{\dimexpr\linewidth-6\tabcolsep\relax}}",
                fixed,
                count=1,
            )
        diff = fixed.count("{") - fixed.count("}")
        while diff > 0:
            stripped = fixed.rstrip()
            if stripped.endswith("\\\\"):
                fixed = stripped[:-2].rstrip() + "} \\\\"
            else:
                fixed = stripped + "}"
            diff -= 1
        out.append(fixed)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def build_scaling_tables(head: str) -> tuple[dict[str, str], list[dict]]:
    manifest_path = ROOT / SCALING_MANIFEST
    if not manifest_path.is_file():
        raise SystemExit(f"paper_build: missing {SCALING_MANIFEST}")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != EXPECTED_SCALING_SHA:
        raise SystemExit(
            f"paper_build: scaling_sensitivity MANIFEST sha {manifest_sha} != frozen {EXPECTED_SCALING_SHA}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    claims: list[dict] = []
    claims_by_value: dict[float, dict] = {}

    def add_claim(value: str, text: str, config: str | None = None) -> None:
        claim = normalise_claim(
            {
                "id": f"scaling_sensitivity/paper:{len(claims)}",
                "paper": "main",
                "value": value,
                "text": text,
                "artifact": SCALING_MANIFEST,
                "manifest_sha": manifest_sha,
                "config": config,
                "seed": None,
            },
            head,
        )
        claims.append(claim)
        claims_by_value[numeric(value)] = claim

    rows = read_csv(SCALING_DIR / "paired_summary.csv")
    lines = [
        "% Generated by paper_build/build.py from fixed_case_studies/scaling_sensitivity/paired_summary.csv -- do not edit.",
        f"% bundle MANIFEST sha256 {manifest_sha}; transform moment_maxabs_aligned (version 1)",
        "% title: P2-4 post-hoc descriptive scaling-transform sensitivity on the frozen 24-origin x 4-config confirmation panel",
        "% label: tab:scaling_sensitivity",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\hline",
        r"scope & units & frozen median & alternative median & median paired diff & Q1 paired diff & Q3 paired diff & share diff $<$ 0 & sign agree \\",
        r"\hline",
    ]
    for row in rows:
        scope = row["scope"]
        config = row["config"]
        cells: list[str] = []
        specs = [
            ("frozen_median", 3, "frozen confirmation median Relative MAE"),
            ("alt_median", 3, "moment_maxabs_aligned alternative median Relative MAE"),
            ("median_paired_diff", 3, "median paired difference (alternative minus frozen)"),
            ("q1_paired_diff", 3, "Q1 of the paired difference (alternative minus frozen)"),
            ("q3_paired_diff", 3, "Q3 of the paired difference (alternative minus frozen)"),
            ("prop_paired_diff_lt_0", 4, "share of paired units with alternative minus frozen < 0"),
        ]
        for field, digits, label in specs:
            printed, latex = latex_number(float(row[field]), digits)
            cells.append(latex)
            add_claim(
                printed,
                f"scaling_sensitivity paired_summary.csv scope={row['scope']} config={config} field={field} ({label}); descriptive only; bundle MANIFEST {manifest_sha}",
                config=config,
            )
        sign = "yes" if row["sign_agreement"].lower() == "true" else "no"
        lines.append(
            f"\\texttt{{{scope.replace('_', chr(92) + '_')}}} & {int(float(row['n_paired_units']))} & "
            + " & ".join(cells)
            + f" & {sign} \\\\"
        )
    lines += [
        r"\hline",
        r"\multicolumn{9}{l}{\emph{Descriptive only: the 96 cells / 45,684 paired units are dependent (repeated series, 24 overlapping 365-day origins, four configs sharing cached sources).}} \\",
        r"\multicolumn{9}{l}{\emph{Difference = alternative minus frozen Relative MAE; positive means the alternative transform has higher (worse) Relative MAE on that unit. No significance test, CI, bootstrap, multiplicity, selection, ranking or re-scoring claim.}} \\",
    ]
    # transform prior-scale factor range from the sealed manifest counts
    ratio_min = float(manifest["counts"]["scale_ratio_min"])
    ratio_max = float(manifest["counts"]["scale_ratio_max"])
    pmin, lmin = latex_number(ratio_min, 3)
    pmax, lmax = latex_number(ratio_max, 3)
    add_claim(
        pmin,
        f"scaling_sensitivity MANIFEST counts.scale_ratio_min ({manifest_sha}); per-origin prior-scale factor B_S/K recorded, not corrected",
    )
    add_claim(
        pmax,
        f"scaling_sensitivity MANIFEST counts.scale_ratio_max ({manifest_sha}); per-origin prior-scale factor B_S/K recorded, not corrected",
    )
    lines += [
        rf"\multicolumn{{9}}{{l}}{{\emph{{Training-only moment alignment $u_i = M_S + D_S (y_i - \mu_i)/\sigma_i$ replaces the frozen min/max range map; target maxabs $K = \max|u_i|$ vs source $B_S = \max|S|$, per-origin prior-scale factor $B_S/K$ in [${lmin}$, ${lmax}$] recorded, not corrected.}}}} \\",
        r"\multicolumn{9}{l}{\emph{Estimand is the full alternative scaling pipeline, not a pure transform-only effect; cached \^{}GSPC NUTS sources are under-mixed and reused identically in both arms.}} \\",
        r"\hline",
        r"\end{tabular}",
        "",
    ]
    table_text = "\n".join(lines)

    scope_rows = read_csv(SCALING_DIR / "scope_decisions.csv")
    scope_lines = [
        "% Generated by paper_build/build.py from fixed_case_studies/scaling_sensitivity/scope_decisions.csv -- do not edit.",
        f"% bundle MANIFEST sha256 {manifest_sha}",
        "% title: P2-4 broader-sensitivity scope decisions (all three sub-items)",
        "% label: tab:scaling_scope",
        r"\begin{tabular}{lp{8.5cm}}",
        r"\hline",
        r"sub-item & status and reason \\",
        r"\hline",
    ]
    for row in scope_rows:
        item = row["item"].replace("_", r"\_")
        status = row["status"]
        reason = row["reason"].replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
        scope_lines.append(f"\\texttt{{{item}}} & \\textbf{{{status}}}: {reason} \\\\")
    scope_lines += [r"\hline", r"\end{tabular}", ""]
    scope_text = "\n".join(scope_lines)
    return {
        "main/table_scaling_sensitivity.tex": table_text,
        "main/table_scaling_scope.tex": scope_text,
    }, claims


def build_results_section(head: str, existing_values: set[float]) -> tuple[str, list[dict]]:
    """Generate the results summary paragraph with explicit claims for each decimal."""
    claims: list[dict] = []

    def add_claim(printed: str, manifest: str, text: str, config: str | None = None) -> None:
        manifest_sha = sha256_file(ROOT / manifest)
        claims.append(
            normalise_claim(
                {
                    "id": f"results_section/{len(claims)}",
                    "paper": "main",
                    "value": printed,
                    "text": text,
                    "artifact": manifest,
                    "manifest_sha": manifest_sha,
                    "config": config,
                    "seed": None,
                },
                head,
            )
        )

    conf_rows = {
        r["config"]: r
        for r in read_csv(ROOT / "fixed_case_studies/confirmation/aggregate_by_config.csv")
        if r["stage"] == "confirmation"
    }
    pair0 = json.loads(
        (ROOT / "fixed_case_studies/confirmation/paired_confirmation.json").read_text(encoding="utf-8")
    )
    pair1 = json.loads(
        (
            ROOT
            / "fixed_case_studies/confirmation/paired_confirmation__transfer_only__target_only.json"
        ).read_text(encoding="utf-8")
    )
    scaling_rows = {
        r["scope"]: r
        for r in read_csv(SCALING_DIR / "paired_summary.csv")
    }

    parts: list[str] = []
    parts.append(
        r"\paragraph{Headline results.} On the frozen 24-origin stocks confirmation panel, the "
        r"selected configuration attains a median Relative MAE vs persistence of "
    )
    v, lv = latex_number(float(conf_rows["seasonal_reg_on"]["median"]), 3)
    add_claim(v, CONFIRMATION_MANIFEST, "confirmation aggregate_by_config.csv stage=confirmation config=seasonal_reg_on column=median")
    parts.append(lv)
    parts.append(" against ")
    v, lv = latex_number(float(conf_rows["target_only"]["median"]), 3)
    add_claim(v, CONFIRMATION_MANIFEST, "confirmation aggregate_by_config.csv stage=confirmation config=target_only column=median")
    parts.append(lv)
    parts.append(" for the target-only arm and ")
    v, lv = latex_number(float(conf_rows["arima_111"]["median"]), 4)
    add_claim(v, CONFIRMATION_MANIFEST, "confirmation aggregate_by_config.csv stage=confirmation config=arima_111 column=median")
    parts.append(lv)
    parts.append(
        r" for the best classical baseline, while the hierarchical-only arm attains "
    )
    v, lv = latex_number(float(conf_rows["no_transfer"]["median"]), 3)
    add_claim(v, CONFIRMATION_MANIFEST, "confirmation aggregate_by_config.csv stage=confirmation config=no_transfer column=median")
    parts.append(lv)
    parts.append(" and the transfer-only arm ")
    v, lv = latex_number(float(conf_rows["transfer_only"]["median"]), 3)
    add_claim(v, CONFIRMATION_MANIFEST, "confirmation aggregate_by_config.csv stage=confirmation config=transfer_only column=median")
    parts.append(lv)
    parts.append(r" (Table~\ref{tab:stocks_confirmation}). Paired confirmation contrasts are ")
    v, lv = latex_number(float(pair0["median_paired_diff"]), 3)
    add_claim(v, CONFIRMATION_MANIFEST, "confirmation paired_confirmation.json field=median_paired_diff pair 0")
    parts.append(lv)
    parts.append(" for the transfer-plus-pooling arm minus hierarchical-only pooling (negative-transfer rate ")
    v, lv = latex_number(float(pair0["negative_transfer_rate"]), 4)
    add_claim(v, CONFIRMATION_MANIFEST, "confirmation paired_confirmation.json field=negative_transfer_rate pair 0")
    parts.append(lv)
    parts.append(") and ")
    v, lv = latex_number(float(pair1["median_paired_diff"]), 3)
    add_claim(v, CONFIRMATION_MANIFEST, "confirmation paired_confirmation.json (transfer_only - target_only) field=median_paired_diff pair 1")
    parts.append(lv)
    parts.append(" for transfer-only minus target-only (negative-transfer rate ")
    v, lv = latex_number(float(pair1["negative_transfer_rate"]), 4)
    add_claim(v, CONFIRMATION_MANIFEST, "confirmation paired_confirmation__transfer_only__target_only.json field=negative_transfer_rate pair 1")
    parts.append(lv)
    parts.append(
        r") (Table~\ref{tab:paired_confirmation}); these are descriptive intervals on dependent units, not nominal confidence intervals. "
    )
    parts.append(
        r"The pre-registered post-hoc scaling sensitivity compares the frozen confirmation panel with the alternative moment-aligned scaling arm: "
        r"the pooled paired Relative MAE difference is "
    )
    v, lv = latex_number(float(scaling_rows["pooled"]["median_paired_diff"]), 3)
    add_claim(v, SCALING_MANIFEST, "scaling_sensitivity paired_summary.csv scope=pooled field=median_paired_diff")
    parts.append(lv)
    parts.append(" (pooled medians ")
    v, lv = latex_number(float(scaling_rows["pooled"]["frozen_median"]), 3)
    add_claim(v, SCALING_MANIFEST, "scaling_sensitivity paired_summary.csv scope=pooled field=frozen_median")
    parts.append(lv)
    parts.append(" frozen vs ")
    v, lv = latex_number(float(scaling_rows["pooled"]["alt_median"]), 3)
    add_claim(v, SCALING_MANIFEST, "scaling_sensitivity paired_summary.csv scope=pooled field=alt_median")
    parts.append(lv)
    parts.append(
        r" alternative; Table~\ref{tab:scaling_sensitivity}), descriptive only on dependent units and including the disclosed prior-scale factor. "
    )
    parts.append(
        r"Smart-home results are retrospective development evidence only (Table~\ref{tab:smart_home_development}); "
        r"uncertainty and calibration evidence is descriptive on the partial mean-field ADVI panel and is not a calibrated-interval claim "
        r"(Tables~\ref{tab:posterior_predictive} and~\ref{tab:calibration})."
    )
    return "".join(parts) + "\n", claims


def build_next_loop_claims(head: str) -> tuple[list[dict], list[str]]:
    """Merge claims naturally recorded by human-approved new-loop datasets.

    Each completed ``/loop/dataset/<ID>/paper`` command writes a sidecar
    ``next_loop/work/<ID>/paper/claims.json`` whose entries point at the
    persisted methodology/workflow summary artifact (whose parent directory
    contains the loop manifest pinning its SHA-256).  Dataset IDs may be nested
    (e.g. ``dev/smart_home``), so sidecars are discovered recursively; backup
    copies under ``backups/`` are ignored.  Paths and manifest SHAs are
    normalised through the same checks as the old bundles.  When no sidecar
    exists (the default clean checkout) this returns an empty list, leaving the
    frozen old-paper build unchanged.
    """
    work = ROOT / "next_loop" / "work"
    if not work.is_dir():
        return [], []
    claims: list[dict] = []
    sources: list[str] = []
    archive_dir_names = {"backups", "experiments", "archive", "audit_archive"}
    for sidecar in sorted(work.rglob("paper/claims.json")):
        # Archived snapshots under experiments/ or backups/ preserve old
        # evidence; they must never be merged into the live claims registry.
        if archive_dir_names & set(sidecar.relative_to(work).parts):
            continue
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list):
            raise SystemExit(f"paper_build: invalid next_loop claims sidecar {sidecar}")
        sources.append(sidecar.relative_to(ROOT).as_posix())
        for raw_claim in payload["claims"]:
            claim = dict(raw_claim)
            # The claim's artifact must exist; normalise_claim additionally
            # locates its nearest MANIFEST/manifest and verifies manifest_sha.
            artifact_rel = claim.get("artifact")
            if not artifact_rel or not (ROOT / str(artifact_rel)).exists():
                raise SystemExit(
                    f"paper_build: next_loop claim {claim.get('id')} artifact missing: {artifact_rel!r}"
                )
            claims.append(normalise_claim(claim, head))
    return claims, sources


def build_payload(head: str) -> tuple[dict[str, str], dict, list[dict]]:
    outputs: dict[str, str] = {}
    pt_result = pt.build_in_memory(ROOT)
    p23_result = p23.build_in_memory(ROOT)
    jss_result = jssb.build_in_memory(ROOT)

    claims: list[dict] = []
    for claim in pt_result.claims + p23_result.claims + jss_result.claims:
        claims.append(normalise_claim(claim, head))

    scaling_outputs, scaling_claims = build_scaling_tables(head)
    claims.extend(scaling_claims)

    results_text, results_claims = build_results_section(head, set())
    claims.extend(results_claims)

    next_loop_claims, next_loop_claim_sources = build_next_loop_claims(head)
    claims.extend(next_loop_claims)

    outputs["main/results_section.tex"] = results_text
    for rel, text in pt_result.tables.items():
        outputs[rel] = fit_tables(text)
    for rel, text in p23_result.tables.items():
        outputs[rel] = fit_tables(text)
    for rel, text in scaling_outputs.items():
        outputs[rel] = fit_tables(text)
    for rel, text in jss_result.tables.items():
        outputs[rel] = fit_tables(text)
    outputs["jss/computational_details.tex"] = jss_result.details_tex
    for rel in list(outputs):
        outputs[rel] = simplify_legacy_table(rel, outputs[rel])

    # Structural decimal claims (typesetting/config constants only).
    structural_claims: list[dict] = []
    manifest_path = PAPER_MANIFEST.relative_to(ROOT).as_posix()
    # write a provisional manifest body later; use current file if it exists;
    # the claims record the commit SHA from the manifest/claim.sha directly.
    for token, description in sorted(STRUCTURAL_DECIMALS.items()):
        number = numeric(token)
        for paper in STRUCTURAL_PAPERS.get(token, ("main",)):
            structural_claims.append(
                {
                    "id": f"structural/{paper}/{token}",
                    "paper": paper,
                    "value": token,
                    "number": number,
                    "numbers": [number, abs(number)] if number < 0 else [number],
                    "text": f"Non-empirical structural value (typesetting/configuration constant, not a result): {description}",
                    "artifact": manifest_path,
                    "source_artifact": manifest_path,
                    "manifest_sha": "",
                    "artifact_sha256": "",
                    "commit": head,
                    "sha": head,
                    "status": "verified",
                    "config": None,
                    "seed": None,
                }
            )

    paths: dict[str, Path] = {}
    for rel in sorted(outputs):
        paths[rel] = (MAIN_GEN if rel.startswith("main/") else JSS_GEN) / Path(rel).name

    table_hashes = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(text.encode("utf-8")).hexdigest()
        for p, text in (
            (paths[rel], outputs[rel]) for rel in sorted(outputs)
        )
    }
    bundle_manifests = {
        key: sha256_file(ROOT / rel)
        for key, rel in {
            "confirmation": CONFIRMATION_MANIFEST,
            "scaling_sensitivity": SCALING_MANIFEST,
            "paper_tables": "fixed_case_studies/paper_tables/MANIFEST.json",
            "p2_3_evidence": "fixed_case_studies/p2_3_evidence/MANIFEST.json",
            "jss_paper": "fixed_case_studies/jss_paper/MANIFEST.json",
            "map_multistart": "fixed_case_studies/map_multistart/MANIFEST.json",
            "mechanism": "fixed_case_studies/mechanism/summary/MANIFEST.json",
            "prior_selection": "fixed_case_studies/prior_selection/MANIFEST.json",
            "calibration": "fixed_case_studies/calibration/MANIFEST.json",
            "four_arm": "fixed_case_studies/four_arm/MANIFEST.json",
            "negative_control": "fixed_case_studies/negative_control/MANIFEST.json",
            "negative_transfer": "fixed_case_studies/negative_transfer/MANIFEST.json",
            "parametric_sensitivity": "fixed_case_studies/parametric_sensitivity/MANIFEST.json",
            "posterior_predictive": "fixed_case_studies/posterior_predictive/MANIFEST.json",
            "repeated_seeds": "fixed_case_studies/repeated_seeds/MANIFEST.json",
            "covariance_evaluation": "fixed_case_studies/covariance_evaluation/MANIFEST.json",
            "seasonal_diagnostics": "fixed_case_studies/seasonal_diagnostics/MANIFEST.json",
            "stocks_provenance": "fixed_case_studies/stocks/provenance/MANIFEST.json",
        }.items()
    }
    manifest = {
        "schema": "vangja-paper-build/1",
        "task_id": "T-039-PAPER",
        "commit_sha": head,
        "head_sha": head,
        "seeds": {
            "fits_run_by_paper_build": 0,
            "note": "No fit, sampler, fetch or results-tree access; tables and claims are re-derived from committed bundle fields. Cell seeds live in the source bundle manifests.",
        },
        "commands": {
            "build": "uv run python paper_build/build.py",
            "check": "uv run python paper_build/build.py --check",
            "claims_check": "uv run python paper/claims_check.py",
            "compile": "make -C paper all",
            "verify": "make verify",
        },
        "bundle_manifests": bundle_manifests,
        "outputs": table_hashes,
        "claims": 0,
        "tables": sorted(rel for rel in outputs if rel.endswith(".tex")),
        "structural_values": sorted(STRUCTURAL_DECIMALS),
    }
    if next_loop_claim_sources:
        manifest["next_loop_claim_sources"] = next_loop_claim_sources
    # The paper manifest is deterministic and its digest pins the structural
    # claims. Compute it in memory (never during --check) so no run rewrites
    # paper/generated outside the build path.
    claims.extend(structural_claims)
    manifest["claims"] = len(claims)
    manifest_body = json.dumps(manifest, indent=2, ensure_ascii=True) + "\n"
    manifest_sha = hashlib.sha256(manifest_body.encode("utf-8")).hexdigest()
    for claim in structural_claims:
        claim["manifest_sha"] = manifest_sha
        claim["artifact_sha256"] = manifest_sha
    claims_payload = {
        "schema": "vangja-claims/1",
        "note": (
            "Generated by paper_build/build.py from committed artifact bundles. Every "
            "empirical decimal in paper/** has a claim whose artifact is a committed "
            "bundle MANIFEST.json (artifact_sha256/manifest_sha) with a producing commit "
            "ancestor of HEAD; structural non-empirical constants are labelled."
        ),
        "ignore": [],
        "claims": claims,
    }
    return outputs, {"manifest": manifest, "manifest_body": manifest_body, "claims": claims_payload}, structural_claims


def write_outputs(outputs: dict[str, str]) -> None:
    # Keep only the regenerated tables: remove stale placeholder files so no
    # "pending" text survives in paper/**/generated.
    for directory, prefix in ((MAIN_GEN, "main/"), (JSS_GEN, "jss/")):
        directory.mkdir(parents=True, exist_ok=True)
        expected = {Path(rel).name for rel in outputs if rel.startswith(prefix)}
        for path in directory.glob("*.tex"):
            if path.name not in expected:
                path.unlink()
    for rel, text in outputs.items():
        target = (MAIN_GEN if rel.startswith("main/") else JSS_GEN) / Path(rel).name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")


def token_coverage_errors(claims: list[dict]) -> list[str]:
    """Mirror paper/claims_check.py, per-paper attribution and traceability."""
    claims_check_values: set[float] = set()
    traceability_values: set[float] = set()
    per_paper_values: dict[str, set[float]] = {"main": set(), "jss": set()}
    for claim in claims:
        raw = claim.get("value")
        if isinstance(raw, (int, float)):
            claims_check_values.add(round(float(raw), 10))
            traceability_values.add(round(float(raw), 10))
        elif isinstance(raw, str):
            parsed = parse_numeric_literal(raw)
            if parsed is not None:
                claims_check_values.add(round(parsed, 10))
                traceability_values.add(round(parsed, 10))
        for value in claim_numbers(claim):
            traceability_values.add(round(value, 10))
        paper = claim.get("paper")
        if paper in per_paper_values:
            for value in claim_numbers(claim):
                per_paper_values[paper].add(round(value, 10))
    errors: list[str] = []
    files: list[Path] = []
    for base, pattern in (
        (ROOT / "paper" / "main", "*.tex"),
        (ROOT / "paper" / "main" / "generated", "*.tex"),
        (ROOT / "paper" / "jss", "*.tex"),
        (ROOT / "paper" / "jss" / "generated", "*.tex"),
    ):
        if not base.is_dir():
            continue
        files.extend(sorted(base.glob(pattern)))
    for path in sorted(set(files)):
        paper = path.relative_to(ROOT / "paper").parts[0]
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if line.lstrip().startswith("%"):
                continue
            for match in DECIMAL_RE.finditer(line):
                token = match.group(0)
                value = round(float(token), 10)
                if value not in traceability_values:
                    errors.append(f"{path.relative_to(ROOT)}:{lineno}: unbacked decimal {token} (traceability)")
                if value not in per_paper_values[paper]:
                    errors.append(f"{path.relative_to(ROOT)}:{lineno}: unbacked decimal {token} (paper attribution)")
            replaced = line.replace(TEX_NEGATIVE, "-")
            for match in DECIMAL_RE.finditer(replaced):
                token = match.group(0)
                value = round(float(token), 10)
                if value not in claims_check_values:
                    errors.append(f"{path.relative_to(ROOT)}:{lineno}: unbacked decimal {token} (claims_check)")
                if value not in per_paper_values[paper]:
                    errors.append(f"{path.relative_to(ROOT)}:{lineno}: unbacked decimal {token} (paper attribution)")
    return errors


def claim_numbers(claim: dict) -> list[float]:
    values: list[float] = []
    for key in ("number", "value"):
        raw = claim.get(key)
        if isinstance(raw, (int, float)):
            values.append(float(raw))
        elif isinstance(raw, str):
            parsed = parse_numeric_literal(raw)
            if parsed is not None:
                values.append(parsed)
    for entry in claim.get("numbers") or []:
        if isinstance(entry, (int, float)):
            values.append(float(entry))
        elif isinstance(entry, dict) and "value" in entry:
            values.append(float(entry["value"]))
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify regeneration matches committed local paper outputs")
    args = parser.parse_args(argv)
    head = head_sha()
    outputs, extra, _ = build_payload(head)
    claims_payload = extra["claims"]
    manifest = extra["manifest"]
    manifest_body = extra["manifest_body"]

    if args.check:
        errors: list[str] = []
        for rel, text in outputs.items():
            target = (MAIN_GEN if rel.startswith("main/") else JSS_GEN) / Path(rel).name
            if not target.is_file():
                errors.append(f"missing generated table {target.relative_to(ROOT)}")
            elif target.read_text(encoding="utf-8") != text:
                errors.append(f"generated table differs from rebuild: {target.relative_to(ROOT)}")
        if not CLAIMS_PATH.is_file():
            errors.append("missing paper/CLAIMS.json")
        else:
            existing = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
            if existing != claims_payload:
                errors.append("paper/CLAIMS.json differs from rebuild")
        if not PAPER_MANIFEST.is_file():
            errors.append("missing paper/generated/MANIFEST.json")
        else:
            existing_manifest = json.loads(PAPER_MANIFEST.read_text(encoding="utf-8"))
            if existing_manifest != manifest:
                errors.append("paper/generated/MANIFEST.json differs from rebuild")
        errors.extend(token_coverage_errors(claims_payload["claims"]))
        if errors:
            for err in errors:
                print(err, file=sys.stderr)
            return 1
        print(
            f"paper_build: OK — {len(outputs)} generated files, {len(claims_payload['claims'])} claims, "
            f"{len(STRUCTURAL_DECIMALS)} structural values; all manuscript decimals covered"
        )
        return 0

    write_outputs(outputs)
    PAPER_GEN.mkdir(parents=True, exist_ok=True)
    PAPER_MANIFEST.write_text(manifest_body, encoding="utf-8", newline="\n")
    CLAIMS_PATH.write_text(
        json.dumps(claims_payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"paper_build: wrote {len(outputs)} generated files, {len(claims_payload['claims'])} claims "
        f"to paper/main/generated, paper/jss/generated and paper/CLAIMS.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
