"""Prepare and verify the frozen inputs for the PROTOCOL §11 retention run.

T-021 (P0-15b) re-executes the frozen stocks confirmation stage (24 origins x
4 pre-registered configurations = 96 cells, human gate G-009 / decision
D-012) in a fresh worktree, with the 24 cached NUTS source fits reused, so the
§11 retention set (source posterior, transferred prior, labelled predictive
draws, per-horizon errors, diagnostics) exists for exactly the frozen cells.

This module is the *preparer*: it copies the gitignored frozen inputs out of
the T-012 worktree into the run worktree (never the other way), then verifies
every digest the frozen confirmation bundle published.  It performs no fit and
no network access.

    uv run python fixed_case_studies/section11/prepare_run.py \
        --source-root .pi/state/worktrees/T-012 \
        --dest-root . \
        --out .pi/artifacts/tasks/T-021/preflight.json

A mismatch never warns: every check raises :class:`PreflightError` with a
``<check_name>: ...`` message, the JSON record is still written with
``"status": "failed"``, and the process exits non-zero.  The run must not start
on a failed preflight.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TASK_ID = "T-021"
SCHEMA = "vangja-section11-preflight-1.0"

# Frozen values, published by the T-012 confirmation bundle
# (fixed_case_studies/confirmation/MANIFEST.json) and quoted in the T-021
# brief.  They are pinned here as constants *and* cross-checked against the
# bundle at run time, so a stale constant or a rewritten bundle both fail.
FROZEN_CONFIRMATION_MANIFEST_SHA256 = (
    "8489441181244751b8f96f6745f82f96446fb77cb0e171292ba494bc1fa46ed5"
)
FROZEN_CELLS_SHA256 = "ef13c1ce94310831dafe4da39e040798509fbb35021706fba59cff7729158562"
FROZEN_DATA_SHA256 = "177107bef67f18d401a0d941c98b5c815a2720e9701c7fd867631182094b76a5"
FROZEN_DATA_FILES = 614
FROZEN_DATA_BYTES = 565242193
FROZEN_DEV_SUMMARY_SHA256 = (
    "621c0ed3d7335df387a85b5e013b0bcbb1cbac40b086053088f033245c59b787"
)
FROZEN_ORIGINS_SHA256 = (
    "ab70ebfbf3cefed315785095d4c5c754791621a3b67cf88763689d784fcc29a0"
)
FROZEN_UV_LOCK_SHA256 = "9e4c97d00012b7344d6cbdc040dcf70c28e0cce2d06b83d44faf51f556fd8bfc"
FROZEN_RUN_COMMIT = "a08c513604a58c5d59ed8465bc7338d0c3593bf0"
FROZEN_BUNDLE_FILES = 11
FROZEN_SOURCE_FITS = 24
FROZEN_UNIVERSES = 48
FROZEN_CELLS = 96
MIN_FREE_BYTES = 15 * 1024**3
# The only packages PR-036 (the §11 writer) added to uv.lock.  The retention
# run needs them (xarray's DataTree.to_netcdf); they cannot change a MAP/NUTS
# numeric result, which is why an additive-only lock relation is accepted while
# any version change of an existing package fails.
STUDY_ONLY_ADDED_PACKAGES = frozenset({"h5netcdf", "h5py"})

DATA_SUBDIR = Path("fixed_case_studies/stocks/data")
SOURCE_CACHE_SUBDIR = Path("fixed_case_studies/stocks/results/confirmation/source_cache")
DEV_SUMMARY_SUBDIR = Path("fixed_case_studies/stocks/results/development/summary_by_config.csv")
CONFIRMATION_SUBDIR = Path("fixed_case_studies/confirmation")
PROTOCOL_SUBDIR = Path("fixed_case_studies/protocol")
PROVENANCE_SUBDIR = Path("fixed_case_studies/stocks/provenance")
RESULTS_CONFIRMATION_SUBDIR = Path("fixed_case_studies/stocks/results/confirmation")


class PreflightError(RuntimeError):
    """A named preflight failure (``<check>: ...``)."""

    def __init__(self, check: str, message: str) -> None:
        self.check = check
        super().__init__(f"{check}: {message}")


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def tree_digest(root: Path, *, relative_to: Path | None = None) -> dict:
    """``sha256`` over sorted ``<relpath> <sha256>`` lines (no trailing newline).

    This is the recipe published by the frozen confirmation bundle
    (``raw_artifacts.data.digest_recipe``): the paths are relative to the data
    root for the data tree, and every line is ``"<relpath> <sha256>"``.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    base = Path(relative_to) if relative_to is not None else root
    lines = [f"{p.relative_to(base).as_posix()} {sha256_file(p)}" for p in files]
    payload = "\n".join(lines)
    return {
        "root": str(root),
        "relative_to": str(base),
        "files": len(files),
        "bytes": int(sum(p.stat().st_size for p in files)),
        "digest": sha256_bytes(payload.encode()),
        "digest_recipe": "sha256 over sorted '<relpath> <sha256>' lines, no trailing newline",
    }


# ---------------------------------------------------------------------------
# Frozen bundle readers
# ---------------------------------------------------------------------------


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_frozen_manifest(confirmation_dir: Path) -> dict:
    path = Path(confirmation_dir) / "MANIFEST.json"
    if not path.exists():
        raise PreflightError(
            "frozen_bundle", f"confirmation MANIFEST.json is missing: {path}"
        )
    digest = sha256_file(path)
    if digest != FROZEN_CONFIRMATION_MANIFEST_SHA256:
        raise PreflightError(
            "frozen_bundle",
            "confirmation MANIFEST.json sha256 is "
            f"{digest}, expected {FROZEN_CONFIRMATION_MANIFEST_SHA256}",
        )
    return load_json(path)


def check_frozen_bundle(confirmation_dir: Path) -> dict:
    """Verify ``SHA256SUMS`` (11/11) and the cells.csv digest."""
    confirmation_dir = Path(confirmation_dir)
    sums = confirmation_dir / "SHA256SUMS"
    if not sums.exists():
        raise PreflightError("frozen_bundle", f"SHA256SUMS is missing: {sums}")
    entries = []
    for line in sums.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, name = line.split(maxsplit=1)
        entries.append((expected, name.lstrip("*")))
    if len(entries) != FROZEN_BUNDLE_FILES:
        raise PreflightError(
            "frozen_bundle",
            f"SHA256SUMS lists {len(entries)} entries, expected {FROZEN_BUNDLE_FILES}",
        )
    for expected, name in entries:
        path = confirmation_dir / name
        if not path.exists():
            raise PreflightError("frozen_bundle", f"listed file is missing: {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise PreflightError(
                "frozen_bundle", f"{name}: sha256 {actual} != SHA256SUMS {expected}"
            )
    cells = confirmation_dir / "cells.csv"
    if sha256_file(cells) != FROZEN_CELLS_SHA256:
        raise PreflightError(
            "frozen_bundle",
            f"cells.csv sha256 {sha256_file(cells)} != {FROZEN_CELLS_SHA256}",
        )
    return {"entries": len(entries), "verified": len(entries), "cells_sha256": FROZEN_CELLS_SHA256}


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_data_tree(data_dir: Path) -> dict:
    """Recompute the data-tree digest with the published recipe."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise PreflightError("data_tree", f"data tree is missing: {data_dir}")
    record = tree_digest(data_dir)
    if record["files"] != FROZEN_DATA_FILES:
        raise PreflightError(
            "data_tree",
            f"file count {record['files']} != frozen {FROZEN_DATA_FILES}",
        )
    if record["bytes"] != FROZEN_DATA_BYTES:
        raise PreflightError(
            "data_tree", f"byte count {record['bytes']} != frozen {FROZEN_DATA_BYTES}"
        )
    if record["digest"] != FROZEN_DATA_SHA256:
        raise PreflightError(
            "data_tree",
            f"digest {record['digest']} != frozen {FROZEN_DATA_SHA256}",
        )
    return record


def check_manifest_data_digest(frozen_manifest: dict) -> dict:
    """The frozen bundle must agree with the pinned constants."""
    block = (frozen_manifest.get("raw_artifacts") or {}).get("data") or {}
    if block.get("digest") != FROZEN_DATA_SHA256:
        raise PreflightError(
            "frozen_bundle",
            "MANIFEST raw_artifacts.data.digest "
            f"{block.get('digest')} != {FROZEN_DATA_SHA256}",
        )
    if int(block.get("files", -1)) != FROZEN_DATA_FILES:
        raise PreflightError(
            "frozen_bundle",
            f"MANIFEST raw_artifacts.data.files {block.get('files')} != {FROZEN_DATA_FILES}",
        )
    return {"digest": block["digest"], "files": int(block["files"])}


def check_source_cache(cache_dir: Path, frozen_manifest: dict) -> dict:
    """24 fit_info digests must equal the frozen source_fits; record all hashes."""
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        raise PreflightError("source_cache", f"source cache is missing: {cache_dir}")
    origins = (frozen_manifest.get("source_fits") or {}).get("origins") or []
    if len(origins) != FROZEN_SOURCE_FITS:
        raise PreflightError(
            "source_cache",
            f"frozen MANIFEST lists {len(origins)} source fits, expected {FROZEN_SOURCE_FITS}",
        )
    rows = []
    seen = set()
    for entry in origins:
        origin = entry["origin"]
        seed = entry["seed"]
        stem = f"source__{origin}__nuts__seed{seed}"
        fit_info = cache_dir / f"{stem}.fit_info.json"
        pkl = cache_dir / f"{stem}.pkl"
        tscale = cache_dir / f"{stem}.json"
        for path in (fit_info, pkl, tscale):
            if not path.exists():
                raise PreflightError(
                    "source_cache", f"missing cached source file: {path.name}"
                )
        digest = sha256_file(fit_info)
        if digest != entry["fit_info_sha256"]:
            raise PreflightError(
                "source_cache",
                f"{origin} fit_info sha256 {digest} != frozen {entry['fit_info_sha256']}",
            )
        seen.add(stem)
        rows.append(
            {
                "origin": origin,
                "seed": seed,
                "stem": stem,
                "fit_info_sha256": digest,
                "fit_info_bytes": fit_info.stat().st_size,
                "pkl_sha256": sha256_file(pkl),
                "pkl_bytes": pkl.stat().st_size,
                "t_scale_sha256": sha256_file(tscale),
                "t_scale_bytes": tscale.stat().st_size,
            }
        )
    unexpected = sorted(
        p.name for p in cache_dir.iterdir() if p.is_file() and p.name.split(".")[0] not in seen
    )
    if unexpected:
        raise PreflightError(
            "source_cache",
            f"unexpected cached source files (no frozen fit_info): {unexpected[:5]}",
        )
    return {
        "count": len(rows),
        "fit_info_verified": len(rows),
        "files": rows,
    }


def check_universes(data_dir: Path, provenance_path: Path, frozen_manifest: dict) -> dict:
    """48/48 universe hashes; the 24 confirmation rows also against the MANIFEST."""
    data_dir = Path(data_dir)
    provenance = load_json(Path(provenance_path))
    universe_dir = data_dir / "universe"
    if not universe_dir.exists():
        raise PreflightError("universes", f"universe directory is missing: {universe_dir}")
    manifest_universes = frozen_manifest.get("universe_sha256") or {}
    checked = 0
    confirmation_checked = 0
    rows = []
    for origin, expected in sorted(provenance.items()):
        path = universe_dir / f"universe_{origin}.csv"
        if not path.exists():
            raise PreflightError("universes", f"missing universe file for {origin}")
        digest = sha256_file(path)
        if digest != expected:
            raise PreflightError(
                "universes",
                f"universe {origin} sha256 {digest} != provenance {expected}",
            )
        if origin in manifest_universes:
            if manifest_universes[origin] != digest:
                raise PreflightError(
                    "universes",
                    f"confirmation universe {origin} sha256 {digest} != "
                    f"frozen MANIFEST {manifest_universes[origin]}",
                )
            confirmation_checked += 1
        checked += 1
        rows.append({"origin": origin, "sha256": digest, "confirmation": origin in manifest_universes})
    if checked != FROZEN_UNIVERSES:
        raise PreflightError(
            "universes",
            f"verified {checked} universes, expected {FROZEN_UNIVERSES}",
        )
    if confirmation_checked != FROZEN_SOURCE_FITS:
        raise PreflightError(
            "universes",
            f"verified {confirmation_checked} confirmation universes, "
            f"expected {FROZEN_SOURCE_FITS}",
        )
    return {"verified": checked, "confirmation": confirmation_checked, "rows": rows}


def check_confirmation_origins(protocol_dir: Path) -> dict:
    path = Path(protocol_dir) / "CONFIRMATION_ORIGINS.csv"
    sidecar = Path(protocol_dir) / "CONFIRMATION_ORIGINS.sha256"
    if not path.exists() or not sidecar.exists():
        raise PreflightError(
            "confirmation_origins", f"frozen origins file or sidecar missing under {protocol_dir}"
        )
    digest = sha256_file(path)
    expected = sidecar.read_text().split()[0]
    if digest != expected:
        raise PreflightError(
            "confirmation_origins",
            f"CONFIRMATION_ORIGINS.csv sha256 {digest} != sidecar {expected}",
        )
    if digest != FROZEN_ORIGINS_SHA256:
        raise PreflightError(
            "confirmation_origins",
            f"CONFIRMATION_ORIGINS.csv sha256 {digest} != brief {FROZEN_ORIGINS_SHA256}",
        )
    return {"sha256": digest, "sidecar": expected}


def _package_map(text: str) -> dict[str, set[str]]:
    parsed = tomllib.loads(text)
    packages: dict[str, set[str]] = {}
    for entry in parsed.get("package", []):
        packages.setdefault(entry["name"], set()).add(entry["version"])
    return packages


def uv_lock_relation(
    lock_path: Path,
    *,
    frozen_sha256: str,
    frozen_text: str | None = None,
) -> dict:
    """``exact`` or ``additive_only``; anything else is a named failure.

    ``additive_only`` means: the frozen package -> version map is unchanged and
    the only added package names are the study-only §11 NetCDF engine
    (``h5netcdf``, ``h5py``).  That is the PR-036 change; it cannot move a MAP
    or NUTS numeric result, while a version change of any existing package can.
    """
    lock_path = Path(lock_path)
    if not lock_path.exists():
        raise PreflightError("uv_lock", f"uv.lock is missing: {lock_path}")
    digest = sha256_file(lock_path)
    if digest == frozen_sha256:
        return {"relation": "exact", "sha256": digest, "frozen_sha256": frozen_sha256}
    if frozen_text is None:
        raise PreflightError(
            "uv_lock",
            f"uv.lock sha256 {digest} != frozen {frozen_sha256} and the frozen "
            "lock text was not supplied, so the difference cannot be classified",
        )
    frozen_packages = _package_map(frozen_text)
    current_packages = _package_map(lock_path.read_text())
    added_names = set(current_packages) - set(frozen_packages)
    removed_names = set(frozen_packages) - set(current_packages)
    changed_names = {
        name
        for name in set(frozen_packages) & set(current_packages)
        if frozen_packages[name] != current_packages[name]
    }
    detail = {
        "relation": "additive_only",
        "sha256": digest,
        "frozen_sha256": frozen_sha256,
        "added": sorted(added_names),
        "removed": sorted(removed_names),
        "changed": sorted(changed_names),
    }
    if removed_names or changed_names:
        raise PreflightError(
            "uv_lock",
            "existing package versions changed or disappeared: "
            f"removed={sorted(removed_names)} changed={sorted(changed_names)}",
        )
    if not added_names or not added_names <= STUDY_ONLY_ADDED_PACKAGES:
        raise PreflightError(
            "uv_lock",
            "added packages are not only the study-only §11 engine "
            f"{sorted(STUDY_ONLY_ADDED_PACKAGES)}: {sorted(added_names)}",
        )
    return detail


def check_development_summary(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise PreflightError(
            "development_summary",
            f"development summary is missing: {path} (confirmation must not run first)",
        )
    digest = sha256_file(path)
    if digest != FROZEN_DEV_SUMMARY_SHA256:
        raise PreflightError(
            "development_summary",
            f"sha256 {digest} != frozen {FROZEN_DEV_SUMMARY_SHA256}",
        )
    return {"sha256": digest, "bytes": path.stat().st_size}


def check_netcdf_engine() -> dict:
    try:
        from fixed_case_studies import common
    except Exception as err:  # pragma: no cover - import failure is environmental
        raise PreflightError("netcdf_engine", f"cannot import fixed_case_studies: {err}") from err
    try:
        engine = common.require_netcdf_engine()
    except Exception as err:
        raise PreflightError(
            "netcdf_engine",
            "no NetCDF4 write engine (netCDF4 or h5netcdf+h5py): "
            "run `uv sync --extra reproducibility`; " + str(err),
        ) from err
    return {"engine": engine}


def check_disk_free(path: Path, minimum_bytes: int = MIN_FREE_BYTES) -> dict:
    target = Path(path)
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    if usage.free < minimum_bytes:
        raise PreflightError(
            "disk_free",
            f"{usage.free} bytes free under {target} < required {minimum_bytes}",
        )
    return {"path": str(target), "free_bytes": int(usage.free), "required_bytes": int(minimum_bytes)}


def expected_cells(origins: list[str], configs: list[str], base_seed: int | None = None) -> list[dict]:
    """The 96 (config, origin) cells in pipeline order with their seeds."""
    from fixed_case_studies import common
    from fixed_case_studies.stocks.runner import seed_for

    base = common.BASE_SEED if base_seed is None else int(base_seed)
    cells = []
    for oi, origin in enumerate(origins):
        for ci, config in enumerate(configs):
            seed = seed_for(oi, ci, base=base)
            cells.append(
                {
                    "origin_index": oi,
                    "config_index": ci,
                    "origin": origin,
                    "config": config,
                    "seed": seed,
                    "tag": common.uncertainty_tag(config=config, origin=origin, seed=seed),
                }
            )
    return cells


def check_cell_tags_absent(results_dir: Path, cells: list[dict]) -> dict:
    results_dir = Path(results_dir)
    suffixes = {
        "manifest": "json",
        "units": "csv",
        "source_posterior": "nc",
        "predictive_draws": "npz",
        "per_horizon_errors": "csv",
        "transferred_prior": "json",
    }
    present = []
    if results_dir.exists():
        for cell in cells:
            for prefix, suffix in suffixes.items():
                name = f"{prefix}_{cell['tag']}.{suffix}"
                if (results_dir / name).exists():
                    present.append(name)
    if present:
        raise PreflightError(
            "cell_tags_absent",
            f"{len(present)} §11 cell artifact(s) already exist under {results_dir}: "
            f"{present[:5]}",
        )
    return {"cells": len(cells), "present": 0, "results_dir": str(results_dir)}


def check_source_tree(source_root: Path) -> dict:
    """Digest of the read-only source tree that is copied from."""
    source_root = Path(source_root)
    if not source_root.exists():
        raise PreflightError("source_tree", f"source worktree is missing: {source_root}")
    record = tree_digest(source_root / "fixed_case_studies/stocks/data")
    record["stocks_results_confirmation_bytes"] = (
        int(sum(p.stat().st_size for p in (source_root / SOURCE_CACHE_SUBDIR).glob("*")))
        if (source_root / SOURCE_CACHE_SUBDIR).exists()
        else 0
    )
    return record


# ---------------------------------------------------------------------------
# Copy
# ---------------------------------------------------------------------------


def copy_frozen_inputs(source_root: Path, dest_root: Path) -> dict:
    """Copy data/, the source cache and the development summary into the run tree.

    The source tree is only ever read.  Directories are copied without
    following the symlinks that git worktrees use for ``.pi``.
    """
    source_root = Path(source_root)
    dest_root = Path(dest_root)
    if source_root.resolve() == dest_root.resolve():
        raise PreflightError("copy", "source and destination are the same tree")
    plan = [
        (SOURCE_CACHE_SUBDIR, True),
        (Path("fixed_case_studies/stocks/data"), True),
        (DEV_SUMMARY_SUBDIR, False),
    ]
    copied = []
    for rel, is_dir in plan:
        src = source_root / rel
        dst = dest_root / rel
        if not src.exists():
            raise PreflightError("copy", f"frozen input is missing at the source: {src}")
        if is_dir:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)
            count = sum(1 for p in dst.rglob("*") if p.is_file())
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            count = 1
        copied.append({"path": str(rel), "files": count, "source": str(src)})
    return {"copied": copied}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass
class Preflight:
    repo_root: Path
    source_root: Path
    out_path: Path | None = None
    min_free_gb: float = 15.0
    checks: list[dict] = field(default_factory=list)
    cells: list[dict] = field(default_factory=list)

    def run_check(self, name: str, fn, *args, **kwargs) -> dict:
        try:
            detail = fn(*args, **kwargs)
        except PreflightError as err:
            self.checks.append({"name": name, "status": "failed", "error": str(err), "detail": None})
            raise
        except Exception as err:
            message = f"{name}: {type(err).__name__}: {err}"
            self.checks.append({"name": name, "status": "failed", "error": message, "detail": None})
            raise PreflightError(name, f"{type(err).__name__}: {err}") from err
        self.checks.append({"name": name, "status": "ok", "error": None, "detail": detail})
        return detail

    def payload(self, *, status: str, error: str | None = None, extra: dict | None = None) -> dict:
        return {
            "schema": SCHEMA,
            "task_id": TASK_ID,
            "status": status,
            "error": error,
            "generated_at": datetime.now().isoformat(),
            "repo_root": str(self.repo_root),
            "source_root": str(self.source_root),
            "checks": self.checks,
            "cells": self.cells,
            "expectations": {
                "data_sha256": FROZEN_DATA_SHA256,
                "data_files": FROZEN_DATA_FILES,
                "data_bytes": FROZEN_DATA_BYTES,
                "dev_summary_sha256": FROZEN_DEV_SUMMARY_SHA256,
                "confirmation_manifest_sha256": FROZEN_CONFIRMATION_MANIFEST_SHA256,
                "cells_sha256": FROZEN_CELLS_SHA256,
                "origins_sha256": FROZEN_ORIGINS_SHA256,
                "uv_lock_sha256": FROZEN_UV_LOCK_SHA256,
                "source_fits": FROZEN_SOURCE_FITS,
                "universes": FROZEN_UNIVERSES,
                "cells": FROZEN_CELLS,
            },
            **(extra or {}),
        }


def run_preflight(
    repo_root: Path,
    *,
    source_root: Path,
    min_free_gb: float = 15.0,
    out_path: Path | None = None,
) -> dict:
    """Run every check in order; raise :class:`PreflightError` on the first failure."""
    from fixed_case_studies.run_pipeline import CONFIRMATION_CONFIGS

    pre = Preflight(repo_root=Path(repo_root), source_root=Path(source_root), out_path=out_path)
    confirmation_dir = pre.repo_root / CONFIRMATION_SUBDIR
    data_dir = pre.repo_root / DATA_SUBDIR
    holder: dict[str, dict] = {}

    def _manifest_check() -> dict:
        manifest = load_frozen_manifest(confirmation_dir)
        holder["manifest"] = manifest
        return {
            "sha256": FROZEN_CONFIRMATION_MANIFEST_SHA256,
            "source_fits": len((manifest.get("source_fits") or {}).get("origins") or []),
            "universe_rows": len(manifest.get("universe_sha256") or {}),
            "run_commit_sha": (manifest.get("git") or {}).get("run_commit_sha"),
            "files": len(manifest.get("files") or {}),
        }

    try:
        pre.run_check("frozen_bundle_manifest", _manifest_check)
        frozen_manifest = holder["manifest"]
        pre.run_check("frozen_bundle_sums", check_frozen_bundle, confirmation_dir)
        pre.run_check("frozen_data_digest", check_manifest_data_digest, frozen_manifest)
        pre.run_check("data_tree", check_data_tree, data_dir)
        pre.run_check("source_cache", check_source_cache, pre.repo_root / SOURCE_CACHE_SUBDIR, frozen_manifest)
        pre.run_check(
            "universes",
            check_universes,
            data_dir,
            pre.repo_root / PROVENANCE_SUBDIR / "universe_sha256.json",
            frozen_manifest,
        )
        pre.run_check("confirmation_origins", check_confirmation_origins, pre.repo_root / PROTOCOL_SUBDIR)
        pre.run_check(
            "uv_lock",
            lambda: uv_lock_relation(
                pre.repo_root / "uv.lock",
                frozen_sha256=FROZEN_UV_LOCK_SHA256,
                frozen_text=_git_show(pre.repo_root, FROZEN_RUN_COMMIT, "uv.lock"),
            ),
        )
        pre.run_check("development_summary", check_development_summary, pre.repo_root / DEV_SUMMARY_SUBDIR)
        pre.run_check("netcdf_engine", check_netcdf_engine)
        pre.run_check("disk_free", check_disk_free, pre.repo_root, int(min_free_gb * 1024**3))
        origins = _frozen_origins(pre.repo_root)
        pre.cells = expected_cells(origins, list(CONFIRMATION_CONFIGS))
        if len(pre.cells) != FROZEN_CELLS:
            raise PreflightError(
                "cell_tags_absent",
                f"enumerated {len(pre.cells)} cells, expected {FROZEN_CELLS}",
            )
        pre.run_check(
            "cell_tags_absent",
            check_cell_tags_absent,
            pre.repo_root / RESULTS_CONFIRMATION_SUBDIR,
            pre.cells,
        )
        pre.run_check("source_tree", check_source_tree, pre.source_root)
    except PreflightError as err:
        payload = pre.payload(status="failed", error=str(err))
        if out_path is not None:
            _write_json(out_path, payload)
        raise
    payload = pre.payload(status="ok")
    if out_path is not None:
        _write_json(out_path, payload)
    return payload


def _frozen_origins(repo_root: Path) -> list[str]:
    from fixed_case_studies import common

    frame = common.load_confirmation_origins(repo_root / PROTOCOL_SUBDIR)
    return frame["origin"].dt.strftime("%Y-%m-%d").tolist()


def _git_show(repo_root: Path, commit: str, path: str) -> str | None:
    import subprocess

    try:
        return subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{commit}:{path}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except Exception:
        return None


def _write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=ROOT / ".pi/state/worktrees/T-012",
        help="the T-012 worktree holding the gitignored frozen inputs (read-only)",
    )
    parser.add_argument("--repo-root", type=Path, default=ROOT, help="the run worktree")
    parser.add_argument("--out", type=Path, default=None, help="preflight.json path")
    parser.add_argument("--min-free-gb", type=float, default=15.0)
    parser.add_argument("--copy", action="store_true", help="copy the frozen inputs first")
    args = parser.parse_args(argv)

    if args.copy:
        before = check_source_tree(args.source_root)
        copied = copy_frozen_inputs(args.source_root, args.repo_root)
        after = check_source_tree(args.source_root)
        if before["digest"] != after["digest"]:
            raise SystemExit(
                "source_tree: the T-012 data tree changed during the copy "
                f"({before['digest']} -> {after['digest']})"
            )
    else:
        before = after = None
        copied = None

    try:
        payload = run_preflight(
            args.repo_root,
            source_root=args.source_root,
            min_free_gb=args.min_free_gb,
            out_path=args.out,
        )
    except PreflightError as err:
        print(f"PREFLIGHT FAILED: {err}", file=sys.stderr)
        return 1
    if copied is not None:
        payload["copy"] = copied
        payload["source_tree_before"] = before
        payload["source_tree_after"] = after
        if args.out is not None:
            _write_json(args.out, payload)
    print(f"preflight ok: {len(payload['checks'])} checks, {len(payload['cells'])} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
