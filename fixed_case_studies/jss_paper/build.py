"""Committed-artifact JSS benchmark tables and computational details (B-06 WORK half).

Task **T-027** (origin ``PLAN:B-06``).  This package writes only under
``fixed_case_studies/jss_paper/``; ``paper/**`` is guard-denied outside PAPER and
is never created or modified here.  ``B-06 is not complete`` until the PAPER
session rewrites the manuscript blocks and prose and compiles the PDF.

What it emits (all under ``generated/`` unless noted):

* ``jss/table_jss_stocks_confirmation.tex`` and
  ``jss/table_jss_smart_home_development.tex`` -- the same sealed cells the
  T-026 main tables print, re-derived in memory from the committed artifact
  bundles through :mod:`fixed_case_studies.paper_tables.build`;
* ``claims_draft_jss.json`` -- ``vangja-claims/1``, one entry per printed table
  decimal, every entry ``paper: "jss"`` with a ``jss:`` id prefix, the artifact
  path and the recomputed bundle manifest sha256;
* ``jss/computational_details.tex`` + ``computational_details.json`` -- generated
  from ``environment.json`` (Python, the nine frozen distributions, BlackJAX
  recorded absent, the ``uv.lock`` sha256, the ``pyproject.toml`` pins, the
  example seed and the confirmation seed rule).  No timing number is emitted.
* ``gaps.csv`` -- the named ``jss/timing`` gap and its two PAPER resolutions.

Commands
--------
    uv run python fixed_case_studies/jss_paper/build.py                  # write generated/
    uv run python fixed_case_studies/jss_paper/build.py --check          # re-derive every value
    uv run python fixed_case_studies/jss_paper/build.py --json           # machine-readable summary
    uv run python fixed_case_studies/jss_paper/build.py --snapshot-env   # refresh environment.json
    uv run python fixed_case_studies/jss_paper/build.py --freeze-manifest

``--check`` rebuilds the T-026 cells from the committed artifacts in memory,
re-derives every JSS table byte and every claim field, compares the committed
``environment.json`` with the live installed distributions and lock sha256, and
exits non-zero naming the row on any mismatch.  No fit, data fetch, network or
GPU is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]
if str(ROOT) not in sys.path:  # ``python fixed_case_studies/jss_paper/build.py``
    sys.path.insert(0, str(ROOT))

from fixed_case_studies.paper_tables import build as pt

SCHEMA = "vangja-claims/1"
ENV_SCHEMA = "vangja-jss-environment/1"
DETAILS_SCHEMA = "vangja-jss-computational-details/1"
TASK_ID = "T-027"
DEFAULT_OUT = PKG / "generated"
ENVIRONMENT_PATH = PKG / "environment.json"
BLOCKS_PATH = ROOT / "examples" / "jss" / "BLOCKS.json"

JSS_TABLES = (
    "jss/table_jss_stocks_confirmation.tex",
    "jss/table_jss_smart_home_development.tex",
)
SOURCE_TABLES = (pt.TABLE_FILES[0], pt.TABLE_FILES[2])

DISTRIBUTIONS = (
    "pymc",
    "pytensor",
    "arviz",
    "numpy",
    "pandas",
    "pymc-extras",
    "jax",
    "nutpie",
    "numpyro",
)
EXAMPLE_SEED = 42

TIMING_GAP = {
    "table": "jss/benchmark",
    "row": "jss/timing",
    "column": "wall_time",
    "reason": (
        "no timing value is emitted: fixed_case_studies/DEVICE_BENCHMARK.md is hand-written "
        "prose with no sha256 sidecar, seed or experiment manifest, so a timing number would "
        "not be manifest-backed. PAPER may either (a) freeze a device/timing benchmark with an "
        "experiment record and a MANIFEST (seed, machine, command) and cite that artifact, or "
        "(b) omit timing from the software paper"
    ),
    "missing_artifact": (
        "a manifest-backed device/timing benchmark produced by an experiment record "
        "(fixed_case_studies/DEVICE_BENCHMARK.md has no manifest, seed or sha sidecar)"
    ),
}


class BuildError(RuntimeError):
    """A precondition or a re-derivation failed; the message names the object."""


# ---------------------------------------------------------------------------
# Small utilities (the writer helpers are reused from the T-026 package)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    return pt.sha256_file(path)


def load_json(path: Path):
    return pt.load_json(path)


def write_text(path: Path, text: str) -> None:
    pt.write_text(path, text)


def write_json(path: Path, payload) -> None:
    pt.write_json(path, payload)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    pt.write_csv(path, fieldnames, rows)


def _read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _diff(path: str, committed, live) -> list[str]:
    """Recursively name every field that differs, deepest path first."""
    problems: list[str] = []
    if isinstance(committed, dict) and isinstance(live, dict):
        for key in sorted(set(committed) | set(live)):
            if key not in committed:
                problems.append(f"{path}.{key}: missing from the committed value, live={live[key]!r}")
            elif key not in live:
                problems.append(f"{path}.{key}: missing from the live value, committed={committed[key]!r}")
            else:
                problems.extend(_diff(f"{path}.{key}", committed[key], live[key]))
        return problems
    if isinstance(committed, list) and isinstance(live, list):
        if len(committed) != len(live):
            problems.append(f"{path}: committed {len(committed)} items != live {len(live)}")
            return problems
        for index, (left, right) in enumerate(zip(committed, live)):
            problems.extend(_diff(f"{path}[{index}]", left, right))
        return problems
    if committed != live:
        problems.append(f"{path}: committed {committed!r} != live {live!r}")
    return problems


# ---------------------------------------------------------------------------
# The two JSS benchmark tables: the same sealed cells as the T-026 tables
# ---------------------------------------------------------------------------


def jss_table_text(source: pt.Table, jss_path: str, bundle: str, manifest_sha: str) -> str:
    header = [
        "% Generated by fixed_case_studies/jss_paper/build.py -- do not edit by hand.",
        f"% jss table: {jss_path}",
        f"% source table: {source.path} (re-derived in memory through paper_tables.build)",
        f"% bundle manifest: {bundle} sha256 {manifest_sha}",
        "% no number in the body is typed here; every decimal is a claim in claims_draft_jss.json",
        "",
    ]
    return "\n".join(header) + source.text


def _check_table_cells(table: pt.Table) -> None:
    """Every decimal token in the rendered table must be a claimable cell."""
    tokens = pt.normalise_tokens(table.text)
    cells = [cell.claim_value for cell in table.cells if cell.is_decimal]
    if sorted(tokens) != sorted(cells):
        raise BuildError(
            f"{table.path}: rendered decimal tokens do not match the claimable cells "
            f"({len(tokens)} tokens vs {len(cells)} cells)"
        )


def build_jss_tables(root: Path, manifest_shas: dict[str, str]) -> tuple[dict[str, str], list[dict], list[pt.Cell]]:
    progress = pt.parse_progress(root)
    sources = [
        pt.build_stocks_confirmation(root),
        pt.build_smart_home(root, progress),
    ]
    if tuple(source.path for source in sources) != SOURCE_TABLES:
        raise BuildError(
            f"paper_tables builders returned {[s.path for s in sources]}, expected {list(SOURCE_TABLES)}"
        )
    tables: dict[str, str] = {}
    claims: list[dict] = []
    for jss_path, source in zip(JSS_TABLES, sources):
        _check_table_cells(source)
        bundle = f"{pt.CONFIRMATION}/MANIFEST.json"
        if source.cells:
            bundle = source.cells[0].manifest
        if bundle not in manifest_shas:
            raise BuildError(f"{jss_path}: bundle manifest {bundle} has no recomputed sha256")
        tables[jss_path] = jss_table_text(source, jss_path, bundle, manifest_shas[bundle])
        for cell in source.cells:
            if not cell.is_decimal:
                continue
            claim = pt._claim_from_cell(cell, manifest_shas)
            claim["id"] = "jss:" + claim["id"]
            claim["paper"] = "jss"
            claims.append(claim)
    # A claim per printed decimal, no more and no fewer.
    printed = sum(len(pt.normalise_tokens(text)) for text in tables.values())
    if printed != len(claims):
        raise BuildError(f"{printed} printed table decimals but {len(claims)} claim entries")
    return tables, claims, [cell for source in sources for cell in source.cells]


# ---------------------------------------------------------------------------
# environment.json: every value read from the frozen environment at run time
# ---------------------------------------------------------------------------


def _parse_pins(dependencies: list[str]) -> dict[str, str]:
    pins: dict[str, str] = {}
    for dependency in dependencies:
        match = re.match(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?\s*([<>=!~].*)?$", dependency)
        if not match:
            raise BuildError(f"pyproject.toml: cannot parse dependency {dependency!r}")
        pins[match.group(1).lower()] = (match.group(2) or "").strip()
    return pins


def snapshot_environment(root: Path) -> dict:
    """Read the installed distributions, uv.lock and pyproject.toml at run time."""
    pyproject_path = root / "pyproject.toml"
    lock_path = root / "uv.lock"
    if not pyproject_path.is_file():
        raise BuildError("missing pyproject.toml")
    if not lock_path.is_file():
        raise BuildError("missing uv.lock")
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = pyproject.get("project", {})
    dependencies = list(project.get("dependencies", []))
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    lock_versions = {
        str(package["name"]): str(package["version"]) for package in lock.get("package", [])
    }
    distributions: dict[str, dict] = {}
    for name in DISTRIBUTIONS:
        if name not in lock_versions:
            raise BuildError(f"uv.lock: distribution {name!r} is not in the frozen lock")
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        distributions[name] = {"installed": installed, "lock": lock_versions[name]}
    confirmation_manifest = load_json(root / pt.INPUTS[f"{pt.CONFIRMATION}/MANIFEST.json"])
    seed_rule = confirmation_manifest.get("seed_rule", {})
    return {
        "schema": ENV_SCHEMA,
        "note": (
            "Generated by build.py --snapshot-env from the installed distributions, uv.lock "
            "and pyproject.toml at run time. No version string in this file is hand-typed."
        ),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "distributions": distributions,
        "blackjax": {
            "installed": importlib.util.find_spec("blackjax") is not None,
            "in_lock": "blackjax" in lock_versions,
            "lock_version": lock_versions.get("blackjax"),
            "supported_backend": False,
        },
        "uv_lock": {
            "path": "uv.lock",
            "sha256": sha256_file(lock_path),
        },
        "pyproject": {
            "path": "pyproject.toml",
            "sha256": sha256_file(pyproject_path),
            "requires_python": project.get("requires-python"),
            "dependencies": dependencies,
            "pins": _parse_pins(dependencies),
        },
        "seeds": {
            "examples": EXAMPLE_SEED,
            "confirmation_seed_rule": {
                "cell_seed": seed_rule.get("cell_seed"),
                "design": seed_rule.get("design"),
                "configs": seed_rule.get("configs"),
            },
        },
        "timing": {
            "claimed": False,
            "reason": TIMING_GAP["reason"],
        },
    }


def load_environment() -> dict:
    if not ENVIRONMENT_PATH.is_file():
        raise BuildError(
            f"missing {ENVIRONMENT_PATH.relative_to(ROOT).as_posix()}; run --snapshot-env first"
        )
    return load_json(ENVIRONMENT_PATH)


def computational_details(environment: dict) -> tuple[dict, str]:
    """Render the computational-details JSON and LaTeX from environment.json."""
    distributions = environment["distributions"]
    missing = sorted(name for name, facts in distributions.items() if not facts.get("lock"))
    if missing:
        raise BuildError(f"environment.json: missing lock versions {missing}; re-run --snapshot-env")
    pins = environment["pyproject"]["pins"]
    payload = {
        "schema": DETAILS_SCHEMA,
        "source": "environment.json",
        "python_version": environment["python"]["version"],
        "distributions": distributions,
        "blackjax_installed": environment["blackjax"]["installed"],
        "blackjax_supported_backend": environment["blackjax"]["supported_backend"],
        "uv_lock_sha256": environment["uv_lock"]["sha256"],
        "pyproject_sha256": environment["pyproject"]["sha256"],
        "pyproject_pins": pins,
        "example_seed": environment["seeds"]["examples"],
        "confirmation_seed_rule": environment["seeds"]["confirmation_seed_rule"],
        "timing_claimed": environment["timing"]["claimed"],
    }
    ordered = [
        ("pymc", "PyMC"),
        ("pytensor", "PyTensor"),
        ("arviz", "ArviZ"),
        ("numpy", "NumPy"),
        ("pandas", "pandas"),
        ("pymc-extras", "pymc-extras"),
        ("jax", "JAX"),
        ("nutpie", "nutpie"),
        ("numpyro", "NumPyro"),
    ]
    seed_rule = environment["seeds"]["confirmation_seed_rule"]["cell_seed"]
    if not seed_rule:
        raise BuildError("environment.json: the confirmation seed rule is missing")
    seed_formula = seed_rule.split(" (")[0].strip().replace("_", r"\_")
    parts = [
        "% Generated by fixed_case_studies/jss_paper/build.py from environment.json -- do not edit.",
        "% Every version and the seed rule below are read from the frozen environment at build time.",
    ]
    versions = ", ".join(
        f"{label}~\\texttt{{{distributions[name]['lock']}}}" for name, label in ordered
    )
    parts.append(
        "The computational environment is frozen by \\texttt{uv.lock}: Python~"
        f"\\texttt{{{environment['python']['version']}}}, {versions}. "
        f"BlackJAX is {'installed' if environment['blackjax']['installed'] else 'not installed'} "
        "and is not a supported NUTS backend; the lock pins NumPyro~\\texttt{"
        f"{distributions['numpyro']['lock']}}} for the optional GPU backend "
        "(not installed in the CPU environment). The dependency set is frozen in "
        f"\\texttt{{uv.lock}} (sha256 \\texttt{{{environment['uv_lock']['sha256']}}}); the "
        "package pins are recorded in \\texttt{pyproject.toml} and in "
        "\\texttt{computational\\_details.json}. The examples use random seed "
        f"{environment['seeds']['examples']}; confirmation cells use the frozen rule "
        f"\\texttt{{{seed_formula}}}. No timing measurement is claimed."
    )
    return payload, "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Build result and outputs
# ---------------------------------------------------------------------------

# The interpreter is recorded but not gated: ``pyproject.toml`` allows any
# Python >= 3.12, so a clone on 3.12/3.13 with the same frozen packages must
# not fail the drift check.  The distributions and the lock sha are the gate.
INFORMATIONAL_ENVIRONMENT_PATHS = ("python.version",)


def drift_view(environment: dict) -> dict:
    """Drop the recorded-but-ungated fields before comparing environments."""
    import copy

    view = copy.deepcopy(environment)
    view.get("python", {}).pop("version", None)
    return view


@dataclass
class BuildResult:
    root: Path
    tables: dict[str, str]
    claims: list[dict]
    gaps: list[dict]
    environment: dict
    details: dict
    details_tex: str
    facts: list
    checks: dict
    problems: list[str] = field(default_factory=list)


def build_in_memory(root: Path, strict_inputs: bool = True) -> BuildResult:
    facts, problems = pt.validate_inputs(root, strict=strict_inputs)
    manifest_shas = {fact.bundle_manifest: fact.bundle_manifest_sha256 for fact in facts}
    tables, claims, cells = build_jss_tables(root, manifest_shas)
    environment = load_environment()
    details, details_tex = computational_details(environment)
    gaps = [dict(TIMING_GAP)]
    checks = {
        "tables": len(tables),
        "table_decimals": sum(len(pt.normalise_tokens(text)) for text in tables.values()),
        "claims": len(claims),
        "source_cells": len(cells),
        "gaps": len(gaps),
        "distributions": len(environment["distributions"]),
        "blackjax_installed": environment["blackjax"]["installed"],
        "example_seed": environment["seeds"]["examples"],
        "paper_sha256": _paper_sha256(),
    }
    return BuildResult(
        root=root,
        tables=tables,
        claims=claims,
        gaps=gaps,
        environment=environment,
        details=details,
        details_tex=details_tex,
        facts=facts,
        checks=checks,
        problems=problems,
    )


def _paper_sha256() -> str:
    if not BLOCKS_PATH.is_file():
        raise BuildError(f"missing {BLOCKS_PATH.relative_to(ROOT).as_posix()}")
    registry = load_json(BLOCKS_PATH)
    sha = registry.get("paper_sha256")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise BuildError("examples/jss/BLOCKS.json: paper_sha256 is not a 64-hex sha256")
    # When the local, gitignored manuscript is present, verify it against the
    # registry instead of trusting BLOCKS.json alone (audit R-002). A clean
    # clone has no paper/ and can only verify the committed registry.
    local_paper = ROOT / "paper" / "jss" / "paper.tex"
    if local_paper.is_file():
        actual = sha256_file(local_paper)
        if actual != sha:
            raise BuildError(
                "paper/jss/paper.tex sha256 "
                f"{actual} != registered {sha}; re-derive examples/jss/BLOCKS.json "
                "with examples/jss/verify_examples.py --paper paper/jss/paper.tex --write-registry"
            )
    return sha


def write_outputs(result: BuildResult, out_dir: Path) -> None:
    for relpath, text in result.tables.items():
        write_text(out_dir / relpath, text)
    write_json(
        out_dir / "claims_draft_jss.json",
        {
            "schema": SCHEMA,
            "paper": "jss",
            "note": (
                "Generated by fixed_case_studies/jss_paper/build.py from committed artifact "
                "bundles; every entry is paper='jss'. Merge into paper/CLAIMS.json in PAPER; "
                "do not hand-edit."
            ),
            "claims": result.claims,
        },
    )
    write_json(out_dir / "computational_details.json", result.details)
    write_text(out_dir / "jss" / "computational_details.tex", result.details_tex)
    write_csv(
        out_dir / "gaps.csv",
        ["table", "row", "column", "reason", "missing_artifact"],
        result.gaps,
    )


def build(out_dir: str | Path | None = None) -> BuildResult:
    """Public import-safe entry point: rebuild and write the generated tree."""
    target = Path(out_dir) if out_dir is not None else DEFAULT_OUT
    result = build_in_memory(ROOT)
    write_outputs(result, target)
    return result


# ---------------------------------------------------------------------------
# Check: re-derive everything, name the row on any mismatch
# ---------------------------------------------------------------------------


def check(out_dir: str | Path | None = None) -> tuple[bool, list[str], dict]:
    root = ROOT
    target = Path(out_dir) if out_dir is not None else DEFAULT_OUT
    errors: list[str] = []

    _facts, pre_problems = pt.validate_inputs(root, strict=False)
    missing = [
        problem
        for problem in pre_problems
        if problem.startswith(("missing input ", "missing bundle manifest "))
    ]
    if missing:
        return False, missing, {}

    result = build_in_memory(root, strict_inputs=False)
    errors.extend(result.problems)
    live_environment = snapshot_environment(root)
    errors.extend(
        _diff(
            "environment.json",
            drift_view(load_environment()),
            drift_view(live_environment),
        )
    )

    committed_claims_path = target / "claims_draft_jss.json"
    if not committed_claims_path.is_file():
        return False, [f"missing committed output {committed_claims_path}"], {}
    committed_payload = load_json(committed_claims_path)
    if committed_payload.get("paper") != "jss":
        errors.append("claims_draft_jss.json: paper is not 'jss'")
    committed_claims = committed_payload.get("claims", [])
    by_id = {claim.get("id"): claim for claim in committed_claims}
    rebuilt_by_id = {claim["id"]: claim for claim in result.claims}
    for cid in sorted(set(rebuilt_by_id) - set(by_id)):
        errors.append(f"decimal with no jss claim entry: {cid} ({rebuilt_by_id[cid]['text']})")
    for cid in sorted(set(by_id) - set(rebuilt_by_id)):
        errors.append(f"jss claim entry has no re-derivable decimal: {cid}")
    if len(committed_claims) != len(result.claims):
        errors.append(
            f"claims_draft_jss.json: {len(committed_claims)} committed claims != "
            f"{len(result.claims)} re-derived"
        )

    recomputed_manifests = {f.bundle_manifest: f.bundle_manifest_sha256 for f in result.facts}
    bad_bundles = {
        bundle
        for bundle, sha in recomputed_manifests.items()
        if sha != pt.EXPECTED_MANIFEST_SHA.get(bundle)
    }
    for cid in sorted(set(by_id) & set(rebuilt_by_id)):
        committed = by_id[cid]
        rebuilt = rebuilt_by_id[cid]
        keys = ["value", "artifact", "config", "seed", "text", "paper", "id"]
        if pt.INPUTS.get(rebuilt["artifact"]) not in bad_bundles:
            keys.append("manifest_sha")
        for key in keys:
            if committed.get(key) != rebuilt.get(key):
                errors.append(
                    f"claim {cid} ({rebuilt['text']}): committed {key}={committed.get(key)!r} "
                    f"!= re-derived {rebuilt.get(key)!r}"
                )

    claim_values = {
        round(float(claim["value"].replace("$-$", "").replace("+", "")), 10)
        for claim in committed_claims
    }
    for relpath, rebuilt_text in result.tables.items():
        path = target / relpath
        if not path.is_file():
            errors.append(f"missing committed table {relpath}")
            continue
        committed_text = path.read_text(encoding="utf-8")
        for token in pt.normalise_tokens(committed_text):
            if round(float(token), 10) not in claim_values:
                errors.append(f"{relpath}: decimal {token} has no jss claim entry")
        if committed_text != rebuilt_text:
            errors.append(f"{relpath}: committed table differs from the rebuilt table")

    details_json_path = target / "computational_details.json"
    if not details_json_path.is_file():
        errors.append("missing committed output computational_details.json")
    elif load_json(details_json_path) != result.details:
        errors.append("computational_details.json: committed content differs from the rebuilt content")
    details_tex_path = target / "jss" / "computational_details.tex"
    if not details_tex_path.is_file():
        errors.append("missing committed output jss/computational_details.tex")
    elif details_tex_path.read_text(encoding="utf-8") != result.details_tex:
        errors.append("jss/computational_details.tex: committed content differs from the rebuilt content")

    committed_gaps = _read_csv_rows(target / "gaps.csv") if (target / "gaps.csv").is_file() else None
    if committed_gaps is None:
        errors.append("missing committed output gaps.csv")
    elif committed_gaps != result.gaps:
        errors.append(f"gaps.csv: committed {len(committed_gaps)} rows != re-derived {len(result.gaps)} rows")

    errors = list(dict.fromkeys(errors))
    summary = {**result.checks, "inputs": [fact.path for fact in result.facts]}
    return not errors, errors, summary


# ---------------------------------------------------------------------------
# Package manifest
# ---------------------------------------------------------------------------


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def write_package_manifest() -> dict:
    result = build_in_memory(ROOT)
    write_outputs(result, DEFAULT_OUT)
    head = pt.code_head(ROOT)
    if head is None:
        raise BuildError("--freeze-manifest requires a git worktree so code_head_sha names a commit")
    output_paths = list(JSS_TABLES) + [
        "claims_draft_jss.json",
        "computational_details.json",
        "jss/computational_details.tex",
        "gaps.csv",
    ]
    manifest = {
        "schema": "vangja-jss-paper-manifest/1",
        "task_id": TASK_ID,
        "origin": "PLAN:B-06 (WORK half; B-06 is NOT complete until PAPER rewrites the blocks and compiles)",
        "code_head": head,
        "code_head_sha": head,
        "code_head_semantics": (
            "the commit whose tree contains build.py, README.md, environment.json and generated/; "
            "the commit that adds MANIFEST.json and SHA256SUMS is its child and changes no "
            "generated byte"
        ),
        "paper": {
            "path": "paper/jss/paper.tex",
            "sha256": _paper_sha256(),
            "note": (
                "local-only and gitignored (.gitignore:187); absent from a clone. The sha256 is "
                "the value committed in examples/jss/BLOCKS.json and verified there against the "
                "local manuscript; no paper/ byte is written or copied by this package"
            ),
        },
        "seeds": {
            "fits_run_by_this_package": 0,
            "examples": EXAMPLE_SEED,
            "confirmation": result.environment["seeds"]["confirmation_seed_rule"],
            "note": (
                "No fit runs in this package. Every printed decimal is re-derived from a "
                "committed aggregate; claim seeds are null for aggregates (the frozen cell seed "
                "rule is cited in the claim text) and 42 for the prior-selection rows."
            ),
        },
        "code": {"build.py": sha256_file(PKG / "build.py")},
        "commands": {
            "build": "uv run python fixed_case_studies/jss_paper/build.py",
            "check": "uv run python fixed_case_studies/jss_paper/build.py --check",
            "json": "uv run python fixed_case_studies/jss_paper/build.py --json",
            "snapshot_env": "uv run python fixed_case_studies/jss_paper/build.py --snapshot-env",
            "freeze_manifest": "uv run python fixed_case_studies/jss_paper/build.py --freeze-manifest",
        },
        "environment": {
            "path": rel(ENVIRONMENT_PATH),
            "sha256": sha256_file(ENVIRONMENT_PATH),
            "uv_lock_sha256": result.environment["uv_lock"]["sha256"],
            "python_version": result.environment["python"]["version"],
            "generated_by": "build.py --snapshot-env (installed distributions + uv.lock + pyproject.toml)",
        },
        "git_checks": {
            "tracked": sum(1 for fact in result.facts if fact.tracked),
            "not_ignored": sum(1 for fact in result.facts if fact.ignored is False),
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
            for fact in result.facts
        },
        "bundle_manifests": {
            fact.bundle_manifest: fact.bundle_manifest_sha256 for fact in result.facts
        },
        "outputs": {},
        "tables": {},
        "claims": {
            "count": len(result.claims),
            "table_decimals": sum(len(pt.normalise_tokens(text)) for text in result.tables.values()),
            "paper": "jss",
            "id_prefix": "jss:",
        },
        "gaps": result.gaps,
        "validation": result.checks,
    }
    for relpath in JSS_TABLES:
        text = result.tables[relpath]
        manifest["tables"][rel(DEFAULT_OUT / relpath)] = {
            "decimals": len(pt.normalise_tokens(text)),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    for relpath in output_paths:
        manifest["outputs"][rel(DEFAULT_OUT / relpath)] = sha256_file(DEFAULT_OUT / relpath)

    write_json(PKG / "MANIFEST.json", manifest)

    package_files = [
        "build.py",
        "environment.json",
        "README.md",
        "MANIFEST.json",
        *[f"generated/{path}" for path in output_paths],
    ]
    lines = []
    for relpath in package_files:
        path = PKG / relpath
        if path.exists():
            lines.append(f"{sha256_file(path)}  {rel(path)}")
    (PKG / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=None, help="output directory (default: <package>/generated)")
    parser.add_argument("--check", action="store_true", help="re-derive and compare with the committed outputs")
    parser.add_argument("--json", action="store_true", help="print a machine-readable summary")
    parser.add_argument("--snapshot-env", action="store_true", help="refresh environment.json from the frozen environment")
    parser.add_argument("--freeze-manifest", action="store_true", help="rebuild generated/ and write MANIFEST.json + SHA256SUMS")
    args = parser.parse_args(argv)

    try:
        if args.snapshot_env:
            environment = snapshot_environment(ROOT)
            write_json(ENVIRONMENT_PATH, environment)
            print(
                f"wrote {rel(ENVIRONMENT_PATH)}: python {environment['python']['version']}, "
                f"{len(environment['distributions'])} distributions "
                f"({sum(1 for f in environment['distributions'].values() if f['installed'])} installed, "
                f"all locked), blackjax installed={environment['blackjax']['installed']} "
                f"in_lock={environment['blackjax']['in_lock']}, "
                f"uv.lock sha256 {environment['uv_lock']['sha256']}"
            )
            if args.json:
                print(json.dumps(environment, indent=2))
            return 0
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
            for message in errors:
                print(f"FAIL: {message}", file=sys.stderr)
            if args.json:
                print(json.dumps({"ok": ok, "errors": errors, **summary}, indent=2))
            if errors:
                print(f"check failed with {len(errors)} problem(s)", file=sys.stderr)
                return 1
            if not args.json:
                print(
                    f"CHECK OK: {summary['tables']} tables, {summary['claims']} jss claims "
                    f"({summary['table_decimals']} table decimals), {summary['gaps']} gap, "
                    f"environment matches the frozen install"
                )
            return 0

        result = build(args.out_dir)
        if args.json:
            print(
                json.dumps(
                    {
                        "tables": list(result.tables),
                        "claims": len(result.claims),
                        "table_decimals": sum(len(pt.normalise_tokens(text)) for text in result.tables.values()),
                        "gaps": result.gaps,
                        "checks": result.checks,
                        "environment": result.environment,
                        "inputs": [
                            {
                                "path": fact.path,
                                "sha256": fact.sha256,
                                "bundle_manifest": fact.bundle_manifest,
                                "bundle_manifest_sha256": fact.bundle_manifest_sha256,
                                "tracked": fact.tracked,
                                "ignored": fact.ignored,
                            }
                            for fact in result.facts
                        ],
                    },
                    indent=2,
                )
            )
        if not args.json:
            print(
                f"built {len(result.tables)} JSS tables, {len(result.claims)} claims "
                f"({sum(len(pt.normalise_tokens(text)) for text in result.tables.values())} table decimals), "
                f"{len(result.gaps)} gap -> {Path(args.out_dir) if args.out_dir else DEFAULT_OUT}"
            )
        return 0
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
