"""Frozen marginal arms for the PROTOCOL §8 joint-vs-marginal comparison.

The two joint-transfer finalists (``seasonal_reg_on`` and ``transfer_only``)
are frozen in :mod:`fixed_case_studies.stocks.config`.  Their marginal twins
are defined here, in a separate comparison module, so that:

* the frozen registry, ``CONFIRMATION_CONFIGS``, ``MAIN_MATRIX``,
  ``TARGETED`` and ``SELECTED_CONFIG`` are byte-identical to the base;
* no twin can enter a selection matrix (it is not in any registry list);
* each twin is a ``dataclasses.replace`` of its comparator with only
  ``name`` / ``description`` / ``tune_method`` changed, so every other
  ``StockConfig`` field is identical by construction;
* each twin reuses its comparator's target seed
  (``seed_for(origin_index, index in CONFIRMATION_CONFIGS)``) and the same
  cached NUTS source per origin, so the transfer mode is the only difference.

Nothing in this module fits, fetches, scores or selects.  See ``DESIGN.md``
for the frozen comparison design and ``run.py --plan`` for the dry-run
planner.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from fixed_case_studies import common
from fixed_case_studies.stocks import config as stocks

FIXED_CASE_STUDIES = Path(__file__).resolve().parents[1]
PROTOCOL_DIR = FIXED_CASE_STUDIES / "protocol"
SECTION11_DIR = FIXED_CASE_STUDIES / "section11"
DESIGN_PATH = Path(__file__).resolve().parent / "DESIGN.md"
DESIGN_SHA_PATH = Path(__file__).resolve().parent / "DESIGN.sha256"

#: The two joint-transfer finalists named by PROTOCOL §8.  Order is part of
#: the plan contract (origin-major, then this order).
JOINT_CONFIGS = ("seasonal_reg_on", "transfer_only")

#: Index of each joint finalist in ``run_pipeline.CONFIRMATION_CONFIGS``.
#: Pinned here so the seed rule is explicit; the tests assert it still equals
#: ``run_pipeline.CONFIRMATION_CONFIGS.index(name)``.  ``ci`` fixes
#: ``seed_for(origin_index, ci)`` in the frozen confirmation run, and the twin
#: must reuse exactly that seed.
JOINT_CONFIG_INDEX = {"seasonal_reg_on": 0, "transfer_only": 2}

MARGINAL_SUFFIX = "_marginal"

#: The sha256 of the frozen registry at the task base.  The tests and the
#: plan manifest refuse a tree whose registry drifted (§8 is a comparison of
#: transfer modes, not a configuration change).
FROZEN_STOCKS_CONFIG_SHA256 = (
    "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52"
)

MARGINAL_CONFIGS: dict[str, stocks.StockConfig] = {
    joint: replace(
        stocks.CONFIGS[joint],
        name=f"{joint}{MARGINAL_SUFFIX}",
        description=(
            f"PROTOCOL §8 marginal twin of {joint}: every StockConfig field "
            "except name/description/tune_method is identical to the frozen "
            "comparator; tune_method='parametric' matches each source "
            "variable's posterior mean/sd independently (no joint MVN). "
            "Comparison arm only - never a selection input."
        ),
        tune_method="parametric",
    )
    for joint in JOINT_CONFIGS
}


def marginal_name(joint: str) -> str:
    """The twin's configuration name for a frozen joint finalist."""
    if joint not in JOINT_CONFIGS:
        raise KeyError(f"{joint!r} is not one of the §8 finalists {JOINT_CONFIGS}")
    return f"{joint}{MARGINAL_SUFFIX}"


def origins() -> list[str]:
    """The 24 frozen confirmation origins, hash-verified, in file order."""
    frozen = common.load_confirmation_origins(PROTOCOL_DIR)
    return frozen["origin"].dt.strftime("%Y-%m-%d").tolist()


def target_seed(origin_index: int, joint: str) -> int:
    """The joint comparator's target seed, reused by its marginal twin.

    ``seed_for`` is imported lazily so importing this module does not pull in
    the fitting stack; the frozen function itself is the single seed rule.
    """
    from fixed_case_studies.stocks.runner import seed_for

    return seed_for(origin_index, JOINT_CONFIG_INDEX[joint])


def source_stem(origin: str) -> str:
    """The cached NUTS source-cache stem for one origin.

    ``source_seed_for(origin)`` is the frozen source-fit seed (constant across
    configurations of an origin), so the twin reuses the identical cached
    source posterior the joint comparator used.
    """
    from fixed_case_studies.stocks.runner import source_seed_for

    return f"source__{origin}__nuts__seed{source_seed_for(origin)}"


def expected_cells() -> list[dict]:
    """Enumerate the 48 marginal cells deterministically (origin-major).

    Each cell carries the frozen origin, its file index, the joint comparator,
    the marginal twin, the reused target seed, the reused source stem and both
    uncertainty tags.  This is the single enumeration used by the planner and
    the tests; it performs no fit.
    """
    cells: list[dict] = []
    for origin_index, origin in enumerate(origins()):
        for joint in JOINT_CONFIGS:
            twin = marginal_name(joint)
            seed = target_seed(origin_index, joint)
            cells.append(
                {
                    "origin": origin,
                    "origin_index": origin_index,
                    "joint_config": joint,
                    "marginal_config": twin,
                    "seed": seed,
                    "source_stem": source_stem(origin),
                    "joint_tag": common.uncertainty_tag(
                        config=joint, origin=origin, seed=seed
                    ),
                    "marginal_tag": common.uncertainty_tag(
                        config=twin, origin=origin, seed=seed
                    ),
                    "tune_method": "parametric",
                    "joint_tune_method": stocks.CONFIGS[joint].tune_method,
                }
            )
    return cells


def source_cache_digests() -> dict[str, dict]:
    """The 24 reused NUTS source-cache digests, from the sealed §11 manifest.

    Returns ``stem -> {pkl_sha256, t_scale_sha256, fit_info_sha256, bytes}``.
    The planner refuses a manifest whose count is not 24 or that lacks a stem
    for a frozen origin.
    """
    payload = json.loads((SECTION11_DIR / "MANIFEST.json").read_text())
    files = payload["inputs"]["source_cache"]["files"]
    digests = {
        entry["stem"]: {
            "pkl_sha256": entry["pkl_sha256"],
            "t_scale_sha256": entry["t_scale_sha256"],
            "fit_info_sha256": entry["fit_info_sha256"],
            "bytes": int(entry["bytes"]),
        }
        for entry in files
    }
    if int(payload["inputs"]["source_cache"]["count"]) != 24 or len(digests) != 24:
        raise ValueError(
            "the sealed §11 source-cache digest table is not the expected 24 "
            f"entries (count={payload['inputs']['source_cache']['count']}, "
            f"parsed={len(digests)})"
        )
    missing = [stem for stem in map(source_stem, origins()) if stem not in digests]
    if missing:
        raise ValueError(f"sealed §11 manifest has no digest for {missing}")
    return digests


def section11_index() -> list[dict]:
    """Rows of the sealed §11 index (the joint comparators' prior digests)."""
    import csv

    with (SECTION11_DIR / "index.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def confirmation_cells() -> list[dict]:
    """Rows of the frozen confirmation cell table (the joint panels)."""
    import csv

    path = FIXED_CASE_STUDIES / "confirmation" / "cells.csv"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def joint_artifact_digests() -> dict[str, dict[str, dict]]:
    """Per joint tag, the frozen digests of its units CSV and §11 prior.

    The joint per-unit panel is frozen twice over: ``confirmation/cells.csv``
    records ``units_sha256`` for every cell, and the §11 index records the
    transferred-prior sha256.  The P1-3 run must verify both before pairing,
    so its comparator panel is provably the frozen one.
    """
    units: dict[tuple[str, str, int], dict] = {}
    for row in confirmation_cells():
        key = (row["config"], row["origin"], int(row["seed"]))
        units[key] = {
            "path": f"units_{common.uncertainty_tag(config=key[0], origin=key[1], seed=key[2])}.csv",
            "sha256": row["units_sha256"],
            "bytes": None,
            "n_units": int(row["n_units"]),
            "n_excluded": int(row["n_excluded"]),
            "n_failures": int(row["n_failures"]),
        }
    out: dict[str, dict[str, dict]] = {}
    for row in section11_index():
        if row["role"] != "transferred_prior":
            continue
        out.setdefault(row["tag"], {})["transferred_prior"] = {
            "path": row["path"],
            "sha256": row["sha256"],
            "bytes": int(row["bytes"]),
        }
    for cell in expected_cells():
        tag = cell["joint_tag"]
        key = (cell["joint_config"], cell["origin"], cell["seed"])
        if key not in units:
            raise ValueError(f"frozen confirmation/cells.csv lacks {key}")
        if tag not in out:
            raise ValueError(f"sealed §11 index lacks the prior for {tag}")
        out[tag]["units"] = units[key]
    return out


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_registry() -> str:
    """Return the registry sha256 after asserting it is the frozen one."""
    digest = file_sha256(FIXED_CASE_STUDIES / "stocks" / "config.py")
    if digest != FROZEN_STOCKS_CONFIG_SHA256:
        raise RuntimeError(
            "fixed_case_studies/stocks/config.py is not the frozen registry: "
            f"sha256 {digest} != {FROZEN_STOCKS_CONFIG_SHA256}.  The §8 "
            "comparison arm must not change the frozen configuration registry."
        )
    return digest


def design_sha256() -> str:
    """The DESIGN.md sha256, checked against the committed DESIGN.sha256."""
    digest = file_sha256(DESIGN_PATH)
    stored = DESIGN_SHA_PATH.read_text().split()[0].strip()
    if digest != stored:
        raise RuntimeError(
            f"DESIGN.md sha256 {digest} != DESIGN.sha256 {stored}; the design "
            "changed without re-freezing its digest"
        )
    return digest
