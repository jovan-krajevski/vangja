"""Tests for the T-034 covariance-evaluation stage (13_covariance_comparison.py).

Offline, deterministic, tmp_path-only for writes; no sampler/model fit, no
network/data fetch, no results-tree write from tests or --check.  Synthetic
48-cell trees exercise the frozen pairing/covariance/classification logic and
the thin-bundle collect/check fixed point; the committed-bundle check runs
when the attempt-2 bundle exists.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies.covariance_comparison import compare
from fixed_case_studies.covariance_comparison import config as cov_config
from fixed_case_studies.stocks import runner

STAGE = importlib.import_module("fixed_case_studies.stocks.13_covariance_comparison")
BUNDLE = REPO_ROOT / "fixed_case_studies" / "covariance_evaluation"
CONFIRMATION = REPO_ROOT / "fixed_case_studies" / "confirmation"
SECTION11 = REPO_ROOT / "fixed_case_studies" / "section11"
COV_DIR = REPO_ROOT / "fixed_case_studies" / "covariance_comparison"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _system_exit_message(fn) -> str:
    with pytest.raises(SystemExit) as exc:
        fn()
    return str(exc.value)


@pytest.fixture
def fast_bootstrap(monkeypatch):
    """Deterministic fast stand-in for the 2000-iteration pandas bootstrap.

    The frozen bootstrap settings are verified against the real helper in
    ``test_summarize_pairs_uses_frozen_bootstrap_settings``; the full 48-cell
    fixture tests only need deterministic, correctly-shaped bootstrap fields.
    """
    from fixed_case_studies import common

    def _boot(paired, diff_col="diff_rel_mae", n_iter=2000, seed=0, **kwargs):
        vals = paired[diff_col].astype(float)
        med = float(vals.median())
        return {
            "n_iter": int(n_iter),
            "median_diff": med,
            "ci_2p5": med,
            "ci_97p5": med,
            "prop_diff_lt_0": float((vals < 0).mean()),
        }

    monkeypatch.setattr(common, "two_way_block_bootstrap", _boot)
    yield


def _snapshot_tree(root: Path) -> dict:
    return {
        p.relative_to(root).as_posix(): (_sha(p), p.stat().st_size)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _rehash_bundle_file(bundle: Path, name: str) -> None:
    manifest_path = bundle / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tables"][name] = _sha(bundle / name)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    lines = []
    for path in sorted(bundle.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha(path)}  {path.name}")
    (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _csv_text(rows: list[dict], columns: list[str]) -> str:
    return STAGE._csv_text(rows, columns)


def _make_fixture(
    base: Path,
    *,
    marginal_offsets: dict[str, float] | None = None,
    exclude_one_marginal: bool = False,
) -> dict:
    """Tiny synthetic 48-cell results + 48 joint comparator tree (~0.3 s)."""
    offsets = marginal_offsets or {
        "seasonal_reg_on": 0.05,
        "transfer_only": 0.05,
    }
    root = base / "results"
    joint = base / "joint"
    conf = base / "conf"
    sec = base / "sec"
    for d in (root, joint, conf, sec):
        d.mkdir(parents=True, exist_ok=True)
    cells = cov_config.expected_cells()
    conf_rows = []
    sec_rows = []
    series = ["A", "B", "C"]
    for c in cells:
        origin = c["origin"]
        jt, jc, mt, mc = (
            c["joint_tag"],
            c["joint_config"],
            c["marginal_tag"],
            c["marginal_config"],
        )
        seed = int(c["seed"])
        joint_rows = []
        marginal_rows = []
        for i, name in enumerate(series):
            baseline = 0.80 + 0.01 * i + (0.02 if jc == "transfer_only" else 0.0)
            joint_rows.append(
                {
                    "series": name,
                    "origin": origin,
                    "config": jc,
                    "stage": "confirmation",
                    "n": 250,
                    "mae": 1.0,
                    "rmse": 1.2,
                    "mape": 0.1,
                    "mae_scaled": 1.0,
                    "persistence_mae_scaled": 1.0,
                    "rel_mae": baseline,
                    "excluded": False,
                    "seed": seed,
                }
            )
            marginal_rows.append(
                {
                    "series": name,
                    "origin": origin,
                    "config": mc,
                    "stage": "covariance_evaluation",
                    "n": 250,
                    "mae": 1.0,
                    "rmse": 1.2,
                    "mape": 0.1,
                    "mae_scaled": 1.0,
                    "persistence_mae_scaled": 1.0,
                    "rel_mae": baseline + offsets[jc],
                    "excluded": False,
                    "seed": seed,
                }
            )
        if (
            exclude_one_marginal
            and mc == "seasonal_reg_on_marginal"
            and origin == "2023-01-01"
        ):
            marginal_rows[0]["excluded"] = True
            marginal_rows[0]["rel_mae"] = float("nan")
        jpath = joint / f"units_{jt}.csv"
        pd.DataFrame(joint_rows).to_csv(jpath, index=False)
        conf_rows.append(
            {
                "config": jc,
                "origin": origin,
                "seed": seed,
                "n_units": len(series),
                "n_excluded": 0,
                "n_failures": 0,
                "manifest_sha256": "0" * 64,
                "units_sha256": _sha(jpath),
                "universe_sha256": "1" * 64,
                "elapsed_seconds": 1.0,
                "fit_seconds": 1.0,
                "created_at": "synthetic",
                "median_rel_mae": 0.8,
            }
        )
        prior = {
            "artifact_schema": "vangja-transferred-prior-1.0",
            "label": "prior_from_idata_mvn",
            "mapping": {
                "lt_0 - slope": "prior_lt_0 - slope",
                "fs_0 - beta": "prior_fs_0 - beta",
            },
            "joint": {
                "correlation": [[1.0, 0.5], [0.5, 1.0]],
                "covariance": [[1.0, 0.5], [0.5, 1.0]],
                "mean": [0.0, 0.0],
                "sd": [1.0, 1.0],
                "size": 2,
                "n_draws": 1000,
            },
            "variables": {
                "lt_0 - slope": {
                    "correlation": [[1.0]],
                    "covariance": [[1.0]],
                    "mean": [0.0],
                    "sd": [1.0],
                    "shape": [1],
                    "size": 1,
                    "prior_name": "p",
                },
                "fs_0 - beta": {
                    "correlation": [[1.0, 0.2], [0.2, 1.0]],
                    "covariance": [[1.0, 0.2], [0.2, 1.0]],
                    "mean": [0.0, 0.0],
                    "sd": [1.0, 1.0],
                    "shape": [2],
                    "size": 2,
                    "prior_name": "p",
                },
            },
            "source_draws_sha256": "deadbeef",
            "config": jc,
            "origin": origin,
            "tag": jt,
            "source_method": "nuts",
        }
        ppath = joint / f"transferred_prior_{jt}.json"
        ppath.write_text(json.dumps(prior, sort_keys=True, indent=2) + "\n")
        sec_rows.append(
            {
                "tag": jt,
                "origin": origin,
                "config": jc,
                "target_seed": seed,
                "source_seed": int(c["source_stem"].rsplit("seed", 1)[1]),
                "role": "transferred_prior",
                "label": "prior_from_idata_mvn",
                "inference_class": "mcmc",
                "path": ppath.name,
                "sha256": _sha(ppath),
                "bytes": ppath.stat().st_size,
                "shape": "[2]",
                "draws": 1000,
                "source_draws_sha256": "deadbeef",
            }
        )
        pd.DataFrame(marginal_rows).to_csv(root / f"units_{mt}.csv", index=False)
        pd.DataFrame(marginal_rows[:2]).to_csv(
            root / f"forecasts_{mt}.csv", index=False
        )
        mprior = {
            "artifact_schema": "vangja-transferred-prior-1.0",
            "label": "parametric_mean_sd",
            "transfer_mode": "marginal",
            "joint_covariance_used": False,
            "source_covariance_used": False,
            "source_covariance_capable": True,
            "source_mean_field": False,
            "structural_gaps": ["joint_covariance_not_used"],
            "source_draws_sha256": "deadbeef",
            "parameter_size": 2,
            "config": mc,
            "origin": origin,
            "tag": mt,
        }
        tp = root / f"transferred_prior_{mt}.json"
        tp.write_text(json.dumps(mprior, sort_keys=True, indent=2) + "\n")
        sp = root / f"source_posterior_{mt}.nc"
        sp.write_bytes(b"fake-nc-bytes")
        np.savez(
            root / f"predictive_draws_{mt}.npz",
            label="map_residual_heuristic",
            draws=np.zeros((2, 3, 2)),
        )
        pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]}).to_csv(
            root / f"per_horizon_errors_{mt}.csv", index=False
        )
        files = {}
        for role, fname in (
            ("source_posterior", sp.name),
            ("transferred_prior", tp.name),
            ("predictive_draws", f"predictive_draws_{mt}.npz"),
            ("per_horizon_errors", f"per_horizon_errors_{mt}.csv"),
        ):
            p = root / fname
            entry = {
                "role": role,
                "path": fname,
                "sha256": _sha(p),
                "bytes": p.stat().st_size,
                "label": "x",
                "shape": [2, 3],
                "draws": None,
            }
            if role == "source_posterior":
                entry.update(label="source_posterior_draws", shape=[1000], draws=1000)
            elif role == "transferred_prior":
                entry.update(
                    label="parametric_mean_sd",
                    shape=[2],
                    draws=1000,
                    parameter_size=2,
                    transfer_mode="marginal",
                    joint_covariance_used=False,
                    variables=["lt_0 - slope", "fs_0 - beta"],
                )
            elif role == "predictive_draws":
                entry.update(label="map_residual_heuristic", shape=[2, 3, 2], draws=2)
            elif role == "per_horizon_errors":
                entry.update(label="point_forecast", shape=[2, 3], draws=None)
            files[role] = entry
        manifest = {
            "artifact_schema": "vangja-fixed-case-studies-1.1",
            "study": "stocks",
            "stage": "covariance_evaluation",
            "origin": origin,
            "config": mc,
            "seed": seed,
            "commit": "syntheticfitcommit",
            "created_at": "2026-01-01T00:00:00",
            "environment": {},
            "fit_info": {
                "method": "mapx",
                "map_diagnostics": {
                    "fun": 1.25,
                    "jac_l2": 0.01,
                    "message": "ok",
                    "status": 0,
                    "success": True,
                    "nit": 3,
                    "nfev": 4,
                    "njev": 1,
                    "x_l2": 2.0,
                },
            },
            "aggregate": {"median": 0.85},
            "n_units": len(series),
            "files": {
                "forecasts": f"forecasts_{mt}.csv",
                "units": f"units_{mt}.csv",
            },
            "extra": {"source_method": "nuts"},
            "uncertainty": {
                "artifact_schema": "vangja-uncertainty-1.0",
                "posterior_predictive_label": "map_residual_heuristic",
                "files": files,
                "gaps": [],
                "target_inference_class": "map_point",
                "source_inference_class": "mcmc",
            },
        }
        (root / f"manifest_{mt}.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n"
        )
        joint_manifest = {
            "artifact_schema": "vangja-fixed-case-studies-1.1",
            "study": "stocks",
            "stage": "confirmation",
            "origin": origin,
            "config": jc,
            "seed": seed,
            "commit": "syntheticjointcommit",
            "fit_info": manifest["fit_info"],
        }
        (joint / f"manifest_{jt}.json").write_text(
            json.dumps(joint_manifest, sort_keys=True, indent=2) + "\n"
        )
    pd.DataFrame(conf_rows).to_csv(conf / "cells.csv", index=False)
    pd.DataFrame(sec_rows).to_csv(sec / "index.csv", index=False)
    diag = []
    for origin in cov_config.origins():
        diag.append(
            {
                "origin": origin,
                "source_seed": runner.source_seed_for(origin),
                "source_method": "nuts",
                "n_chains": 2,
                "n_draws_per_chain": 500,
                "n_draws": 1000,
                "n_params": 46,
                "max_r_hat": 1.28,
                "min_ess_bulk": 5.8,
                "min_ess_tail": 10.7,
                "min_bfmi": 1.0,
                "n_divergences": 0,
                "n_max_tree_depth_hits": 985,
                "n_params_r_hat_above_1_01": 41,
                "n_params_ess_bulk_below_400": 42,
                "target_accept": 0.9,
                "fit_info_sha256": "x",
                "frozen_fit_info_sha256": "x",
                "matches_frozen": True,
                "mixing_note": "under-mixed",
            }
        )
    pd.DataFrame(diag).to_csv(sec / "diagnostics.csv", index=False)
    return {
        "base": base,
        "root": root,
        "joint": joint,
        "conf": conf,
        "sec": sec,
        "cells": cells,
    }


def _collect_fixture(fx: dict, bundle: Path) -> dict:
    return STAGE.collect(
        results_root=fx["root"],
        bundle_dir=bundle,
        joint_results_dir=fx["joint"],
        confirmation_dir=fx["conf"],
        section11_dir=fx["sec"],
        verify_inputs=False,
    )


# ---------------------------------------------------------------------------
# Plan enumeration and determinism
# ---------------------------------------------------------------------------


def test_plan_enumerates_48_paired_cells_and_is_deterministic(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        runner, "run_cell", lambda *a, **k: calls.append((a, k)) or pd.DataFrame()
    )
    p1 = STAGE.write_plan(out_dir=tmp_path / "plan1")
    p2 = STAGE.write_plan(out_dir=tmp_path / "plan2")
    assert calls == []
    assert (p1["plan_path"]).read_bytes() == (p2["plan_path"]).read_bytes()
    assert (p1["manifest_path"]).read_bytes() == (p2["manifest_path"]).read_bytes()
    plan = p1["plan"]
    assert plan["counts"]["marginal_cells"] == 48
    assert plan["counts"]["origins"] == 24
    assert plan["counts"]["twins"] == 2
    assert len(plan["cells"]) == 48
    cells = cov_config.expected_cells()
    assert [c["marginal_tag"] for c in plan["cells"]] == [
        c["marginal_tag"] for c in cells
    ]
    assert len({c["marginal_tag"] for c in plan["cells"]}) == 48
    section11_tags = {r["tag"] for r in cov_config.section11_index()}
    assert not ({c["marginal_tag"] for c in plan["cells"]} & section11_tags)
    for oi, origin in enumerate(cov_config.origins()):
        by_joint = {
            c["joint_config"]: c for c in plan["cells"] if c["origin"] == origin
        }
        assert by_joint["seasonal_reg_on"]["seed"] == runner.seed_for(oi, 0)
        assert by_joint["transfer_only"]["seed"] == runner.seed_for(oi, 2)
        assert by_joint["seasonal_reg_on"]["marginal_config"] == "seasonal_reg_on_marginal"
        assert by_joint["transfer_only"]["marginal_config"] == "transfer_only_marginal"
        assert by_joint["seasonal_reg_on"]["tune_method"] == "parametric"
        assert by_joint["seasonal_reg_on"]["source_stem"] == cov_config.source_stem(origin)
    assert set(STAGE_BUNDLE_TABLES).issubset(set(plan["expected_tables"]))
    assert plan["classification"]["main_reachable"] is False
    assert p1["plan_manifest"]["design_sha256"] == cov_config.design_sha256()


STAGE_BUNDLE_TABLES = {
    "cells.csv",
    "joint_verification.csv",
    "pairing_accounting.csv",
    "paired_summary.csv",
    "paired_summary.json",
    "covariance_per_origin.csv",
    "covariance_summary.json",
    "classification.csv",
    "protocol_gaps.csv",
    "failures.csv",
    "map_optimizer_diagnostics.csv",
}


def test_stage_has_no_selection_ranking_rescoring_or_confirmation_flags():
    import ast

    for forbidden in STAGE.FORBIDDEN_FLAGS:
        with pytest.raises(SystemExit):
            STAGE.parse_args(["--plan", forbidden])
    tree = ast.parse(STAGE.STAGE_PATH.read_text(encoding="utf-8"))
    option_strings = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("-")
                ):
                    option_strings.add(arg.value)
    assert not (option_strings & set(STAGE.FORBIDDEN_FLAGS))
    assert "--max-stocks" not in option_strings
    assert "--horizon-days" not in option_strings
    assert "--configs" not in option_strings


# ---------------------------------------------------------------------------
# Preflight rejection classes
# ---------------------------------------------------------------------------


def test_preflight_rejects_wrong_config_design_confirmation_section11(tmp_path):
    bad_config = tmp_path / "config.py"
    bad_config.write_text("X = 1\n")
    assert "config sha256 mismatch" in _system_exit_message(
        lambda: STAGE._verify_frozen_config(bad_config)
    )

    design = tmp_path / "DESIGN.md"
    sidecar = tmp_path / "DESIGN.sha256"
    design.write_text("tampered design\n")
    sidecar.write_text(_sha(design) + "  DESIGN.md\n")
    assert "!= frozen T-023 design" in _system_exit_message(
        lambda: STAGE.design_digest(design, sidecar)
    )
    sidecar.write_text("0" * 64 + "  DESIGN.md\n")
    assert "DESIGN.sha256 mismatch" in _system_exit_message(
        lambda: STAGE.design_digest(design, sidecar)
    )

    conf = tmp_path / "conf"
    conf.mkdir()
    (conf / "MANIFEST.json").write_text("{}\n")
    assert "confirmation MANIFEST.json sha256 mismatch" in _system_exit_message(
        lambda: STAGE._verify_confirmation(conf)
    )
    sec = tmp_path / "sec"
    sec.mkdir()
    (sec / "MANIFEST.json").write_text("{}\n")
    assert "section11 MANIFEST.json sha256 mismatch" in _system_exit_message(
        lambda: STAGE._verify_section11(sec)
    )


def test_preflight_rejects_data_digest_and_missing_universe(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "universe").mkdir(parents=True)
    (data / "ticker.csv").write_text("a,b\n1,2\n")
    msg = _system_exit_message(lambda: STAGE._verify_data_tree(data, ["2023-01-01"]))
    assert "data tree files" in msg
    tree = STAGE._data_tree_digest(data)
    monkeypatch.setattr(STAGE, "FROZEN_DATA_FILES", tree["files"])
    monkeypatch.setattr(STAGE, "FROZEN_DATA_BYTES", tree["bytes"])
    monkeypatch.setattr(STAGE, "FROZEN_DATA_DIGEST", tree["digest"])
    msg = _system_exit_message(lambda: STAGE._verify_data_tree(data, ["2023-01-01"]))
    assert "frozen universe missing for 2023-01-01" in msg
    monkeypatch.setattr(STAGE, "FROZEN_DATA_DIGEST", "0" * 64)
    msg = _system_exit_message(lambda: STAGE._verify_data_tree(data, ["2023-01-01"]))
    assert "data tree digest" in msg


def test_universe_sha256_crosscheck_matches_confirmation_cells(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "universe").mkdir(parents=True)
    conf = tmp_path / "conf"
    conf.mkdir()
    origins = cov_config.origins()
    rows = []
    for origin in origins:
        upath = data / "universe" / f"universe_{origin}.csv"
        upath.write_text(f"ticker\n{origin}\n")
        rows.append(
            {
                "config": "seasonal_reg_on",
                "origin": origin,
                "seed": 42,
                "universe_sha256": _sha(upath),
            }
        )
    pd.DataFrame(rows).to_csv(conf / "cells.csv", index=False)
    tree = STAGE._data_tree_digest(data)
    monkeypatch.setattr(STAGE, "FROZEN_DATA_FILES", tree["files"])
    monkeypatch.setattr(STAGE, "FROZEN_DATA_BYTES", tree["bytes"])
    monkeypatch.setattr(STAGE, "FROZEN_DATA_DIGEST", tree["digest"])
    result = STAGE._verify_data_tree(data, origins, confirmation_dir=conf)
    assert result["universe_sha256_matched"] == 24
    # Tamper one universe file -> named mismatch
    upath = data / "universe" / f"universe_{origins[0]}.csv"
    upath.write_text("tampered\n")
    tree2 = STAGE._data_tree_digest(data)
    monkeypatch.setattr(STAGE, "FROZEN_DATA_DIGEST", tree2["digest"])
    monkeypatch.setattr(STAGE, "FROZEN_DATA_BYTES", tree2["bytes"])
    msg = _system_exit_message(
        lambda: STAGE._verify_data_tree(data, origins, confirmation_dir=conf)
    )
    assert "universe cross-check" in msg and origins[0] in msg


def test_source_cache_gate_refuses_missing_mismatched_and_stray(tmp_path):
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    names = ["s.pkl", "s.json", "s.fit_info.json"]
    for name in names:
        (frozen / name).write_bytes(name.encode())
    entries = {name: _sha(frozen / name) for name in names}
    root = tmp_path / "root"
    pre = STAGE._prepare_source_cache(frozen, root, entries)
    assert pre["files"] == 3
    STAGE._verify_source_cache_ready(root / "source_cache", entries)

    # stray file in target cache
    (root / "source_cache" / "stray.txt").write_text("x")
    assert "stray" in _system_exit_message(
        lambda: STAGE._verify_source_cache_ready(root / "source_cache", entries)
    )
    (root / "source_cache" / "stray.txt").unlink()

    # missing file in target cache
    (root / "source_cache" / "s.json").unlink()
    assert "missing cached source" in _system_exit_message(
        lambda: STAGE._verify_source_cache_ready(root / "source_cache", entries)
    )

    # mismatched frozen cache refused before copy
    frozen_bad = tmp_path / "frozen_bad"
    shutil.copytree(frozen, frozen_bad)
    (frozen_bad / "s.pkl").write_bytes(b"wrong")
    msg = _system_exit_message(
        lambda: STAGE._prepare_source_cache(frozen_bad, tmp_path / "root2", entries)
    )
    assert "frozen source cache differs" in msg

    # mismatched expected digest against the target cache
    root3 = tmp_path / "root3"
    STAGE._prepare_source_cache(frozen, root3, entries)
    wrong_entries = dict(entries)
    wrong_entries["s.pkl"] = "0" * 64
    assert "Refusing to run" in _system_exit_message(
        lambda: STAGE._verify_source_cache_ready(root3 / "source_cache", wrong_entries)
    )


def test_preflight_rejects_low_disk(monkeypatch):
    class _Usage:
        total = 10
        used = 10
        free = 1024

    monkeypatch.setattr(STAGE.shutil, "disk_usage", lambda _p: _Usage())
    assert "disk free" in _system_exit_message(lambda: STAGE._check_disk_free())


def test_active_experiment_detection(tmp_path, monkeypatch):
    ledger = tmp_path / "EXPERIMENTS.jsonl"
    monkeypatch.setattr(STAGE, "LEDGER_EXPERIMENTS_PATH", ledger)
    ledger.write_text(
        json.dumps({"id": "E-0001", "status": "queued"}) + "\n",
        encoding="utf-8",
    )
    assert STAGE._active_experiments() == [{"id": "E-0001", "status": "queued"}]
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": "E-0001", "status": "collected"}) + "\n")
    assert STAGE._active_experiments() == []


# ---------------------------------------------------------------------------
# Joint comparator / marginal label verification
# ---------------------------------------------------------------------------


def test_missing_and_mismatched_joint_comparator_files_are_named(tmp_path):
    for mode in ("missing_units", "missing_prior", "bad_units", "bad_prior"):
        fx = _make_fixture(tmp_path / mode)
        cell = fx["cells"][0]
        if mode == "missing_units":
            (fx["joint"] / f"units_{cell['joint_tag']}.csv").unlink()
        elif mode == "missing_prior":
            (fx["joint"] / f"transferred_prior_{cell['joint_tag']}.json").unlink()
        elif mode == "bad_units":
            with (fx["joint"] / f"units_{cell['joint_tag']}.csv").open("a") as fh:
                fh.write("X,2023-01-01,seasonal_reg_on,1,2,3,4,5,6,7,False,42\n")
        else:
            with (
                fx["joint"] / f"transferred_prior_{cell['joint_tag']}.json"
            ).open("a") as fh:
                fh.write("\n")
        msg = _system_exit_message(
            lambda fx=fx: STAGE.build_bundle_tables(
                fx["root"],
                fx["cells"],
                joint_results_dir=fx["joint"],
                confirmation_dir=fx["conf"],
                section11_dir=fx["sec"],
            )
        )
        assert cell["joint_tag"] in msg, (mode, msg)


def test_marginal_artifact_label_and_schema_checks(tmp_path):
    fx = _make_fixture(tmp_path / "fx")
    cell = fx["cells"][0]
    tag = cell["marginal_tag"]
    loaded = STAGE._validate_marginal_cell(
        fx["root"],
        cell,
        joint_prior=json.loads(
            (
                fx["joint"] / f"transferred_prior_{cell['joint_tag']}.json"
            ).read_text()
        ),
    )
    assert loaded["label"] == "parametric_mean_sd"
    assert loaded["transfer_mode"] == "marginal"
    assert loaded["joint_covariance_used"] is False
    assert "joint_covariance_not_used" in loaded["structural_gaps"]
    assert loaded["manifest"]["uncertainty"]["posterior_predictive_label"] == (
        "map_residual_heuristic"
    )
    prior_path = fx["root"] / f"transferred_prior_{tag}.json"
    base = json.loads(prior_path.read_text())
    for field, value, needle in (
        ("label", "prior_from_idata_mvn", "parametric_mean_sd"),
        ("transfer_mode", "joint", "'marginal'"),
        ("joint_covariance_used", True, "joint_covariance_used"),
    ):
        bad = dict(base)
        bad[field] = value
        prior_path.write_text(json.dumps(bad))
        msg = _system_exit_message(
            lambda p=prior_path, t=tag: STAGE._load_transferred_prior(p, t)
        )
        assert needle in msg, (field, msg)
    bad = dict(base)
    bad["structural_gaps"] = []
    prior_path.write_text(json.dumps(bad))
    msg = _system_exit_message(
        lambda: STAGE._load_transferred_prior(prior_path, tag)
    )
    assert "joint_covariance_not_used" in msg
    # Restore and tamper the manifest stage/label; validation names the cell.
    prior_path.write_text(json.dumps(base))
    manifest_path = fx["root"] / f"manifest_{tag}.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["stage"] = "confirmation"
    manifest_path.write_text(json.dumps(manifest))
    msg = _system_exit_message(
        lambda: STAGE._validate_marginal_cell(
            fx["root"],
            cell,
            joint_prior={"source_draws_sha256": "deadbeef"},
        )
    )
    assert tag in msg and "stage" in msg


# ---------------------------------------------------------------------------
# Pairing / summary / covariance / classification
# ---------------------------------------------------------------------------


def test_pairing_counts_exclusions_and_zero_unexplained():
    joint = pd.DataFrame(
        [
            {"series": "A", "origin": "2023-01-01", "config": "seasonal_reg_on", "rel_mae": 0.8, "excluded": False, "seed": 42},
            {"series": "B", "origin": "2023-01-01", "config": "seasonal_reg_on", "rel_mae": 1.0, "excluded": False, "seed": 42},
            {"series": "C", "origin": "2023-01-01", "config": "seasonal_reg_on", "rel_mae": float("nan"), "excluded": True, "seed": 42},
        ]
    )
    marginal = pd.DataFrame(
        [
            {"series": "A", "origin": "2023-01-01", "config": "seasonal_reg_on_marginal", "rel_mae": 0.9, "excluded": False, "seed": 42},
            {"series": "B", "origin": "2023-01-01", "config": "seasonal_reg_on_marginal", "rel_mae": 0.95, "excluded": False, "seed": 42},
            {"series": "C", "origin": "2023-01-01", "config": "seasonal_reg_on_marginal", "rel_mae": float("nan"), "excluded": True, "seed": 42},
        ]
    )
    paired, counts = compare.pair_arms(joint, marginal)
    assert counts["n_paired"] == 2
    assert counts["n_joint_excluded"] == 1
    assert counts["n_marginal_excluded"] == 1
    assert counts["n_joint_non_finite"] == 1
    assert counts["n_marginal_non_finite"] == 1
    assert counts["n_unexplained_unpaired"] == 0
    assert float(paired["diff_rel_mae"].median()) == pytest.approx(0.025)


def test_synthetic_bundle_recomputation_and_positive_contrast_stays_no_claim(tmp_path, fast_bootstrap):
    fx = _make_fixture(tmp_path / "fx", exclude_one_marginal=True)
    before = _snapshot_tree(fx["root"])
    bundle = tmp_path / "bundle"
    manifest = _collect_fixture(fx, bundle)
    assert _snapshot_tree(fx["root"]) == before  # collect never writes results
    cells = STAGE._read_csv_rows(bundle / "cells.csv")
    assert len(cells) == 48
    assert all(r["label"] == "parametric_mean_sd" for r in cells)
    assert all(r["transfer_mode"] == "marginal" for r in cells)
    assert all(r["joint_covariance_used"] == "False" for r in cells)
    assert all("joint_covariance_not_used" in r["structural_gaps"] for r in cells)
    jv = STAGE._read_csv_rows(bundle / "joint_verification.csv")
    assert sum(1 for r in jv if r["role"] == "joint_units") == 48
    assert sum(1 for r in jv if r["role"] == "joint_prior") == 24
    assert all(r["match"] == "True" for r in jv)
    accounting = STAGE._read_csv_rows(bundle / "pairing_accounting.csv")
    assert {r["scope"] for r in accounting} == {
        "pooled",
        "seasonal_reg_on_marginal",
        "transfer_only_marginal",
    }
    pooled = next(r for r in accounting if r["scope"] == "pooled")
    assert pooled["n_unexplained_unpaired"] == "0"
    assert pooled["n_paired"] == "143"
    assert pooled["n_marginal_excluded"] == "1"
    assert pooled["n_marginal_non_finite"] == "1"
    summary = json.loads((bundle / "paired_summary.json").read_text())
    assert summary["practical_gain"] is True
    assert summary["sign_disagreement_across_twins"] is False
    assert "not attributed to covariance" in summary["sign_aware_wording"]
    assert summary["n_iter"] == 2000
    assert summary["seed"] == 0
    assert summary["block_by"] == "half_year"
    cov = json.loads((bundle / "covariance_summary.json").read_text())
    assert cov["n_origins"] == 24
    assert cov["n_sources_usable"] == 0
    assert cov["covariance_usable"] is False
    assert cov["covariance_meaningful"] is False
    first_block = cov["per_origin"][cov_config.origins()[0]]
    assert first_block["correlation_rule_holds"] is True
    assert first_block["counts_toward_covariance"] is False
    assert "per_origin_rule_holds" not in first_block
    assert "source_usable" in cov["column_semantics"]["counts_toward_covariance"]
    cov_rows = STAGE._read_csv_rows(bundle / "covariance_per_origin.csv")
    assert len(cov_rows) == 24
    assert all(r["correlation_rule_holds"] == "True" for r in cov_rows)
    assert all(r["counts_toward_covariance"] == "False" for r in cov_rows)
    assert "per_origin_rule_holds" not in cov_rows[0]
    cls_rows = STAGE._read_csv_rows(bundle / "classification.csv")
    assert [r["key"] for r in cls_rows] == [
        "main",
        "secondary",
        "package_capability_only",
        "no_empirical_claim",
    ]
    selected = [r for r in cls_rows if r["selected"] == "True"]
    assert len(selected) == 1
    sel = selected[0]
    assert sel["key"] == "no_empirical_claim"
    assert sel["outcome_wording"] == STAGE.ATTEMPTED_NO_SOURCE_WORDING
    assert sel["practical_gain"] == "True"
    assert sel["paired_median_diff_seasonal_reg_on_marginal"] != ""
    assert sel["paired_median_diff_transfer_only_marginal"] != ""
    main_row = next(r for r in cls_rows if r["key"] == "main")
    assert main_row["reachable"] == "False"
    gaps = {r["item"]: r for r in STAGE._read_csv_rows(bundle / "protocol_gaps.csv")}
    assert gaps["calibration_and_uncertainty_results"]["status"] == "unmet"
    assert "MAP" in gaps["calibration_and_uncertainty_results"]["reason"]
    assert len(STAGE._read_csv_rows(bundle / "failures.csv")) == 0
    opt_rows = STAGE._read_csv_rows(bundle / "map_optimizer_diagnostics.csv")
    assert len(opt_rows) == 96
    assert sum(1 for r in opt_rows if r["cell_type"] == "marginal") == 48
    assert sum(1 for r in opt_rows if r["cell_type"] == "joint") == 48
    assert manifest["classification"]["outcome_key"] == "no_empirical_claim"
    # --check is green and writes nothing to the results tree or bundle.
    bundle_before = _snapshot_tree(bundle)
    result = STAGE.check(
        bundle_dir=bundle,
        results_root=fx["root"],
        verify_frozen=False,
        joint_results_dir=fx["joint"],
        confirmation_dir=fx["conf"],
        section11_dir=fx["sec"],
    )
    assert result["ok"] and result["tables_recomputed_from_results"]
    assert result["cells_checked"] == 48
    assert _snapshot_tree(fx["root"]) == before
    assert _snapshot_tree(bundle) == bundle_before


def test_sign_disagreement_wording_and_practical_gain_descriptive(tmp_path, fast_bootstrap):
    fx = _make_fixture(
        tmp_path / "fx",
        marginal_offsets={"seasonal_reg_on": 0.05, "transfer_only": -0.05},
    )
    bundle = tmp_path / "bundle"
    _collect_fixture(fx, bundle)
    summary = json.loads((bundle / "paired_summary.json").read_text())
    assert summary["sign_disagreement_across_twins"] is True
    assert summary["practical_gain"] is False
    assert summary["sign_aware_wording"] == (
        "the two twins disagree in sign; no coherent point-forecast direction"
    )
    cls = STAGE._read_csv_rows(bundle / "classification.csv")
    sel = next(r for r in cls if r["selected"] == "True")
    assert sel["key"] == "no_empirical_claim"
    assert sel["sign_disagreement_across_twins"] == "True"


def test_summarize_pairs_uses_frozen_bootstrap_settings():
    paired = pd.DataFrame(
        [
            {
                "series": s,
                "origin": f"2023-0{m}-01",
                "origin_block": "2023-H" + ("1" if m <= 6 else "2"),
                "config_marginal": twin,
                "rel_mae_joint": 0.8,
                "rel_mae_marginal": 0.9,
                "diff_rel_mae": 0.1,
            }
            for twin in ("seasonal_reg_on_marginal", "transfer_only_marginal")
            for s in ("A", "B")
            for m in (1, 7)
        ]
    )
    summary = compare.summarize_pairs(paired)
    assert summary["n_iter"] == 2000
    assert summary["seed"] == 0
    assert summary["block_by"] == "half_year"
    assert summary["pooled"]["bootstrap"]["n_iter"] == 2000
    assert summary["sign_disagreement_across_twins"] is False
    assert compare.practical_forecasting_gain(summary) is True


def test_classification_mapping_and_main_unreachable():
    assert (
        compare.classify(
            comparison_performed=True,
            covariance_usable=False,
            covariance_meaningful=False,
            main_supported=True,
        )
        == "no_empirical_claim"
    )
    assert (
        compare.classify(
            comparison_performed=True,
            covariance_usable=True,
            covariance_meaningful=False,
        )
        == "package_capability_only"
    )
    assert (
        compare.classify(
            comparison_performed=True,
            covariance_usable=True,
            covariance_meaningful=True,
        )
        == "secondary"
    )
    assert (
        compare.classify(
            comparison_performed=True,
            covariance_usable=True,
            covariance_meaningful=True,
            main_supported=True,
        )
        == "main"
    )
    assert STAGE.NON_CLAIMS and any("calibration" in x for x in STAGE.LIMITATIONS)


def test_covariance_denominator_is_the_frozen_24_origins():
    payload = {
        "label": "prior_from_idata_mvn",
        "joint": {"correlation": [[1.0, 0.5], [0.5, 1.0]], "size": 2},
        "variables": {
            "lt_0 - slope": {"correlation": [[1.0]]},
            "fs_0 - beta": {"correlation": [[1.0, 0.2], [0.2, 1.0]]},
        },
    }
    diagnostics = {
        origin: {
            "max_r_hat": 1.28,
            "min_ess_bulk": 5.8,
            "min_ess_tail": 10.7,
            "min_bfmi": 1.0,
            "n_divergences": 0,
            "n_max_tree_depth_hits": 985,
        }
        for origin in cov_config.origins()
    }
    full = {o: payload for o in cov_config.origins()}
    result = compare.per_origin_covariance(full, diagnostics)
    assert result["n_origins"] == 24
    assert result["covariance_usable"] is False
    assert result["n_sources_usable"] == 0
    shrunk = dict(full)
    shrunk.pop(cov_config.origins()[0])
    with pytest.raises(ValueError, match="frozen origin set"):
        compare.per_origin_covariance(shrunk, diagnostics)


def test_collect_is_deterministic_byte_identical(tmp_path, fast_bootstrap):
    fx = _make_fixture(tmp_path / "fx")
    bundle1 = tmp_path / "bundle1"
    bundle2 = tmp_path / "bundle2"
    _collect_fixture(fx, bundle1)
    _collect_fixture(fx, bundle2)
    names = sorted(p.name for p in bundle1.iterdir())
    assert names == sorted(p.name for p in bundle2.iterdir())
    for name in names:
        assert (bundle1 / name).read_bytes() == (bundle2 / name).read_bytes(), name


# ---------------------------------------------------------------------------
# Tamper rejection
# ---------------------------------------------------------------------------


def test_check_rejects_tampered_and_missing_rows_naming_row(tmp_path, fast_bootstrap):
    fx = _make_fixture(tmp_path / "fx")
    bundle = tmp_path / "bundle"
    _collect_fixture(fx, bundle)
    check_kwargs = {
        "results_root": fx["root"],
        "verify_frozen": False,
        "joint_results_dir": fx["joint"],
        "confirmation_dir": fx["conf"],
        "section11_dir": fx["sec"],
    }
    # uncoordinated tamper -> flat SHA256SUMS naming the file
    rows = STAGE._read_csv_rows(bundle / "cells.csv")
    rows[0]["median_rel_mae"] = "9.99"
    (bundle / "cells.csv").write_text(_csv_text(rows, STAGE.CELL_COLUMNS))
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=bundle, **check_kwargs))
    assert "SHA256SUMS mismatch for cells.csv" in msg

    # coordinated tamper of a cell row -> row-level recomputation names row
    _rehash_bundle_file(bundle, "cells.csv")
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=bundle, **check_kwargs))
    assert "cells.csv" in msg and "seasonal_reg_on_marginal" in msg

    # missing and extra paired_summary rows (no count guard -> row-level names)
    for mode in ("missing", "extra"):
        fx2 = _make_fixture(tmp_path / f"fx_{mode}")
        bundle2 = tmp_path / f"bundle_{mode}"
        _collect_fixture(fx2, bundle2)
        prow = STAGE._read_csv_rows(bundle2 / "paired_summary.csv")
        if mode == "missing":
            prow = [r for r in prow if r["scope"] != "origin:2023-01-01"]
        else:
            extra = dict(prow[0])
            extra["scope"] = "origin:1999-01-01"
            prow.append(extra)
        (bundle2 / "paired_summary.csv").write_text(
            _csv_text(prow, STAGE.PAIRED_SUMMARY_COLUMNS)
        )
        _rehash_bundle_file(bundle2, "paired_summary.csv")
        msg2 = _system_exit_message(
            lambda b=bundle2, f=fx2: STAGE.check(
                bundle_dir=b,
                results_root=f["root"],
                verify_frozen=False,
                joint_results_dir=f["joint"],
                confirmation_dir=f["conf"],
                section11_dir=f["sec"],
            )
        )
        assert "paired_summary.csv" in msg2 and "2023-01-01" in msg2 or (
            mode == "extra" and "1999-01-01" in msg2
        )


def test_check_rejects_tampered_classification_and_input_and_manifest(tmp_path, fast_bootstrap):
    fx = _make_fixture(tmp_path / "fx")
    bundle = tmp_path / "bundle"
    _collect_fixture(fx, bundle)
    kwargs = {
        "results_root": fx["root"],
        "verify_frozen": False,
        "joint_results_dir": fx["joint"],
        "confirmation_dir": fx["conf"],
        "section11_dir": fx["sec"],
    }
    # stale/forbidden classification label
    cls = STAGE._read_csv_rows(bundle / "classification.csv")
    for row in cls:
        if row["key"] == "no_empirical_claim":
            row["outcome_wording"] = "not performed"
    (bundle / "classification.csv").write_text(
        _csv_text(cls, STAGE.CLASSIFICATION_COLUMNS)
    )
    _rehash_bundle_file(bundle, "classification.csv")
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=bundle, **kwargs))
    assert "classification.csv" in msg or "attempted; no source posterior" in msg

    # tampered input digest (synthetic confirmation cells changed after collect)
    fx2 = _make_fixture(tmp_path / "fx2")
    bundle2 = tmp_path / "bundle2"
    _collect_fixture(fx2, bundle2)
    with (fx2["conf"] / "cells.csv").open("a") as fh:
        fh.write("\n")
    msg = _system_exit_message(
        lambda: STAGE.check(
            bundle_dir=bundle2,
            results_root=fx2["root"],
            verify_frozen=False,
            joint_results_dir=fx2["joint"],
            confirmation_dir=fx2["conf"],
            section11_dir=fx2["sec"],
        )
    )
    assert "input digest mismatch for confirmation_cells_csv" in msg

    # tampered MANIFEST design sha (coordinated rehash)
    fx3 = _make_fixture(tmp_path / "fx3")
    bundle3 = tmp_path / "bundle3"
    _collect_fixture(fx3, bundle3)
    manifest = json.loads((bundle3 / "MANIFEST.json").read_text())
    manifest["design"]["sha256"] = "0" * 64
    (bundle3 / "MANIFEST.json").write_text(json.dumps(manifest, sort_keys=True))
    lines = []
    for path in sorted(bundle3.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha(path)}  {path.name}")
    (bundle3 / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    msg = _system_exit_message(
        lambda: STAGE.check(
            bundle_dir=bundle3,
            results_root=fx3["root"],
            verify_frozen=False,
            joint_results_dir=fx3["joint"],
            confirmation_dir=fx3["conf"],
            section11_dir=fx3["sec"],
        )
    )
    assert "design.sha256" in msg


def test_check_rejects_extra_bundle_file_and_missing_sha_entry(tmp_path, fast_bootstrap):
    fx = _make_fixture(tmp_path / "fx")
    bundle = tmp_path / "bundle"
    _collect_fixture(fx, bundle)
    (bundle / "extra.txt").write_text("x")
    msg = _system_exit_message(
        lambda: STAGE.check(
            bundle_dir=bundle,
            results_root=fx["root"],
            verify_frozen=False,
            joint_results_dir=fx["joint"],
            confirmation_dir=fx["conf"],
            section11_dir=fx["sec"],
        )
    )
    assert "SHA256SUMS file list mismatch" in msg and "extra.txt" in msg


def test_run_and_collect_refuse_frozen_results_tree_writes(tmp_path):
    for root in (
        CONFIRMATION,
        SECTION11,
        COV_DIR,
        tmp_path / "confirmation",
        tmp_path / "results_smoke",
    ):
        assert "Refusing" in _system_exit_message(
            lambda r=root: STAGE._refuse_frozen_results_root(r)
        )
    # run() refuses before any fit/verification.
    msg = _system_exit_message(lambda: STAGE.run(results_root=CONFIRMATION))
    assert "Refusing" in msg
    # bundle path guard covers sealed bundles and the data/protocol trees
    for bundle in (
        REPO_ROOT / "fixed_case_studies" / "four_arm",
        REPO_ROOT / "fixed_case_studies" / "protocol",
        REPO_ROOT / "fixed_case_studies" / "stocks" / "data",
    ):
        assert "Refusing bundle" in _system_exit_message(
            lambda b=bundle: STAGE._refuse_frozen_bundle_dir(b)
        )


def test_committed_bundle_check_when_present(tmp_path):
    if not (BUNDLE / "MANIFEST.json").exists():
        return
    if not STAGE.DATA_DIR.is_dir() or not STAGE.T021_CONFIRMATION_DIR.is_dir():
        return
    result = STAGE.check(
        bundle_dir=BUNDLE,
        results_root=tmp_path / "no-results-tree",
    )
    assert result["ok"]
    assert result["cells_checked"] == 48
    assert result["classification_rows"] == 4
    assert result["covariance_rows"] == 24
