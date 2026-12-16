"""Tests for the T-035 seasonal-potential diagnostic stage (14_seasonal_diagnostics.py).

Offline, deterministic, tmp_path-only for writes; no ADVI sampling, no network,
no results-tree write from tests or --check.  Synthetic 10-cell diagnostic
trees exercise plan/preflight/cache gates, ELBO capture, boundary-mass formula
and smoothing decision wiring, MAP/NUTS summaries and the thin-bundle
collect/check fixed point.
"""

from __future__ import annotations

import ast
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

STAGE = importlib.import_module("fixed_case_studies.stocks.14_seasonal_diagnostics")
BUNDLE = REPO_ROOT / "fixed_case_studies" / "seasonal_diagnostics"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _system_exit_message(fn) -> str:
    with pytest.raises(SystemExit) as exc:
        fn()
    return str(exc.value)


def _snapshot_tree(root: Path) -> dict:
    return {
        p.relative_to(root).as_posix(): (_sha(p), p.stat().st_size)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _boundary_row(cell: dict, comp: dict) -> dict:
    base = {
        "study": cell["study"],
        "origin_or_split": cell["origin_or_split"],
        "config": cell["config"],
        "target_seed": int(cell["target_seed"]),
        "tag": cell["tag"],
        "component": comp["component"],
        "model_idx": comp["model_idx"],
        "period": comp["period"],
        "series_order": comp["series_order"],
        "pool_type": comp["pool_type"],
        "tune_method": comp["tune_method"],
        "loss_factor": comp["loss_factor"],
        "n_t": comp["n_t"],
        "lam_min": comp["lam_min"],
        "lam_max": comp["lam_max"],
        "n_groups": comp["n_groups"],
        "n_groups_lam_active": comp["n_groups_lam_active"],
        "cap_active": bool(comp["cap_active"]),
        "cap_status": "active" if comp["cap_active"] else "structurally_inactive",
        "cap_inactive_reason": ";".join(comp["cap_inactive_reasons"]),
        "n_groups_any_active": 0,
        "n_groups_any_near_boundary": 0,
        "potential_total_mean": 0.0,
        "potential_total_min": 0.0,
        "potential_total_max": 0.0,
    }
    if comp["tune_method"] is None:
        base.update(
            {
                "n_draws": 0,
                "margin_status": "not_applicable_no_transfer",
                "n_group_draw_pairs": 0,
                "frac_active": None,
                "frac_near_boundary": None,
                "frac_near_boundary_tol0p005": None,
                "frac_near_boundary_tol0p02": None,
                "frac_active_strict": None,
                "frac_inactive": None,
                "frac_inactive_strict": None,
                "margin_mean": None,
                "margin_min": None,
                "margin_q01": None,
                "margin_q05": None,
                "margin_q50": None,
                "margin_q95": None,
                "margin_q99": None,
                "margin_max": None,
            }
        )
    else:
        base.update(
            {
                "n_draws": STAGE.ADVI_SAMPLES,
                "margin_status": "ok",
                "n_group_draw_pairs": comp["n_groups"] * STAGE.ADVI_SAMPLES,
                "frac_active": 0.10,
                "frac_near_boundary": 0.01,
                "frac_near_boundary_tol0p005": 0.004,
                "frac_near_boundary_tol0p02": 0.02,
                "frac_active_strict": 0.09,
                "frac_inactive": 0.90,
                "frac_inactive_strict": 0.89,
                "margin_mean": -0.2,
                "margin_min": -0.8,
                "margin_q01": -0.7,
                "margin_q05": -0.6,
                "margin_q50": -0.2,
                "margin_q95": 0.5,
                "margin_q99": 0.7,
                "margin_max": 0.9,
                "n_groups_any_active": max(1, comp["n_groups"] // 4),
                "n_groups_any_near_boundary": max(1, comp["n_groups"] // 10),
                "potential_total_mean": -1.0,
                "potential_total_min": -2.0,
                "potential_total_max": -0.1,
            }
        )
    return base


def _synthetic_hist(cell_index: int) -> np.ndarray:
    """Deterministic settled synthetic trace: cell 0 stops at block 3 (6000
    iterations), the other cells stop at block 2 (4000 iterations)."""
    offset = float(50 - cell_index)
    if cell_index == 0:
        hist = np.full(6000, offset, dtype=float)
        hist[:1800] = offset + 50.0
        hist[1800:2000] = offset
        # block 1 tail [1600:1800] vs [1800:2000]: fails (rel > 0.05);
        # blocks 2 and 3 tail windows are constant -> pass -> first stop k=3.
        return hist
    return np.full(4000, offset, dtype=float)


def _make_results_tree(base: Path, plan: dict) -> dict:
    root = base / "results"
    root.mkdir(parents=True, exist_ok=True)
    for cell in plan["cells"]:
        hist = _synthetic_hist(int(cell["cell_index"]))
        elbo_summary = STAGE.elbo_summary_from_hist(hist)
        boundary = [_boundary_row(cell, comp) for comp in cell["components"]]
        n_iterations = len(hist)
        n_blocks = n_iterations // STAGE.ADVI_BLOCK_SIZE
        diagnostics = {
            "schema": "vangja-seasonal-diagnostics-cell-2.0",
            "task_id": STAGE.TASK_ID,
            "stage": STAGE.STAGE,
            "design_sha256": STAGE.FROZEN_DESIGN_SHA,
            "fit_run_commit": "a" * 40,
            "study": cell["study"],
            "origin_or_split": cell["origin_or_split"],
            "config": cell["config"],
            "target_seed": int(cell["target_seed"]),
            "source_seed": int(cell["source_seed"]),
            "tag": cell["tag"],
            "source_stem": cell["source_stem"],
            "temp_stem": cell["temp_stem"],
            "source_pkl_sha256": cell["source_pkl_sha256"] or None,
            "source_json_sha256": cell["source_json_sha256"] or None,
            "source_fit_info_sha256": cell["source_fit_info_sha256"] or None,
            "temp_pkl_sha256": cell["temp_pkl_sha256"] or None,
            "temp_json_sha256": cell["temp_json_sha256"] or None,
            "inference_method": STAGE.EXPECTED_INFERENCE_METHOD,
            "inference_class": STAGE.EXPECTED_INFERENCE_CLASS,
            "settings": {
                "method": STAGE.EXPECTED_INFERENCE_METHOD,
                "n_initial": STAGE.ADVI_INITIAL_N,
                "block_size": STAGE.ADVI_BLOCK_SIZE,
                "max_blocks": STAGE.ADVI_MAX_BLOCKS,
                "n_max": STAGE.ADVI_MAX_N,
                "settle_consecutive": STAGE.ADVI_SETTLE_CONSECUTIVE,
                "samples": STAGE.ADVI_SAMPLES,
                "cores": STAGE.CORES,
                "save_uncertainty": False,
                "predict": False,
            },
            "elbo": [float(v) for v in hist],
            "elbo_summary": elbo_summary,
            "n_iterations": n_iterations,
            "n_blocks": n_blocks,
            "boundary": boundary,
            "environment": {},
            "fit_info": {},
            "non_claims": list(STAGE.NON_CLAIMS),
        }
        diag_path = root / f"diagnostics_{cell['tag']}.json"
        _write_json(diag_path, diagnostics)
        manifest = {
            "schema": "vangja-seasonal-diagnostics-manifest-2.0",
            "task_id": STAGE.TASK_ID,
            "stage": STAGE.STAGE,
            "design_sha256": STAGE.FROZEN_DESIGN_SHA,
            "commit": "a" * 40,
            "study": cell["study"],
            "origin": cell["origin_or_split"],
            "config": cell["config"],
            "seed": int(cell["target_seed"]),
            "tag": cell["tag"],
            "source_seed": int(cell["source_seed"]),
            "inference_method": STAGE.EXPECTED_INFERENCE_METHOD,
            "inference_class": STAGE.EXPECTED_INFERENCE_CLASS,
            "n_draws": STAGE.ADVI_SAMPLES,
            "n_iterations": n_iterations,
            "n_blocks": n_blocks,
            "elbo_summary": elbo_summary,
            "diagnostics_sha256": _sha(diag_path),
            "cap_active_components": [
                row["component"] for row in boundary if row["cap_active"]
            ],
            "cap_inactive_components": [
                row["component"] for row in boundary if not row["cap_active"]
            ],
            "non_claims": list(STAGE.NON_CLAIMS),
        }
        _write_json(root / f"manifest_{cell['tag']}.json", manifest)
    return {"root": root}


def _make_sealed_tables(base: Path) -> dict:
    map_dir = base / "map"
    sec_dir = base / "sec"
    smart_dir = base / "smart"
    mech_dir = base / "mech"
    for d in (map_dir, sec_dir, smart_dir, mech_dir):
        d.mkdir(parents=True, exist_ok=True)
    map_rows = []
    for ci, config in enumerate(STAGE.STOCKS_CONFIGS):
        for si in range(2):
            map_rows.append(
                {
                    "config": config,
                    "origin": f"2023-0{si + 1}-01",
                    "start_index": si,
                    "selected": si == 0,
                    "success": 1.0 if si == 0 else 0.0,
                    "jac_l2": 10.0 + ci + si,
                    "status": "converged" if si == 0 else "limit",
                    "n_at_transform_boundary": 0,
                }
            )
    pd.DataFrame(map_rows).to_csv(map_dir / "start_diagnostics.csv", index=False)
    sec_rows = []
    for i in range(24):
        sec_rows.append(
            {
                "origin": f"2023-{i + 1:02d}-01",
                "source_seed": 120042 + i,
                "source_method": "nuts",
                "n_chains": 2,
                "n_draws": 1000,
                "n_params": 46,
                "max_r_hat": 1.2,
                "min_ess_bulk": 10.0,
                "min_ess_tail": 20.0,
                "min_bfmi": 1.0,
                "n_divergences": 0,
                "n_max_tree_depth_hits": 985,
                "target_accept": 0.9,
                "fit_info_sha256": "a" * 64,
                "mixing_note": "under-mixed",
            }
        )
    pd.DataFrame(sec_rows).to_csv(sec_dir / "diagnostics.csv", index=False)
    smart_rows = []
    for origin, sha in (
        ("origin_apr", "b" * 64),
        ("origin_jul", "c" * 64),
        ("primary", "d" * 64),
    ):
        smart_rows.append(
            {
                "origin": origin,
                "source_seed": 42,
                "source_method": "nuts",
                "source_posterior": f"source_posterior_main__{origin}__seed42.nc",
                "source_posterior_sha256": sha,
                "n_chains": 2,
                "n_draws": 2000,
                "n_params": 12,
                "max_r_hat": 1.004 if origin != "origin_jul" else 1.005,
                "min_ess_bulk": 3855.0 if origin != "origin_jul" else 3801.0,
                "min_ess_tail": 1410.0 if origin != "origin_jul" else 1464.0,
                "min_bfmi": 1.1,
                "n_divergences": 0,
                "max_tree_depth": 3,
                "n_max_tree_depth_hits": 0,
                "target_accept": float("nan"),
                "fit_info_sha256": float("nan"),
                "mixing_verdict": "well mixed on these thresholds",
                "note": "no fit_info sidecar",
            }
        )
    pd.DataFrame(smart_rows).to_csv(smart_dir / "diagnostics.csv", index=False)
    mech_rows = []
    for i in range(8):
        mech_rows.append(
            {
                "kind": "target_nuts",
                "cell_id": f"cell_{i}",
                "arm": "both_transfer" if i % 2 == 0 else "target_only",
                "status": "finished",
                "max_r_hat": 1.02 + 0.001 * i,
                "min_ess_bulk": 100.0 + i,
                "min_ess_tail": 110.0 + i,
                "n_divergences": 0,
                "max_tree_depth": 6,
                "n_max_tree_depth_hits": 0,
                "seed": float("nan"),
            }
        )
    pd.DataFrame(mech_rows).to_csv(mech_dir / "diagnostics.csv", index=False)
    return {
        "map": map_dir,
        "sec": sec_dir,
        "smart": smart_dir,
        "mech": mech_dir,
    }


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.setattr(STAGE, "_plan_inputs", lambda: {"synthetic_fixture": True})
    plan = STAGE.build_plan()
    dirs = _make_sealed_tables(tmp_path / "sealed")
    monkeypatch.setattr(STAGE, "MAP_MULTISTART_DIR", dirs["map"])
    monkeypatch.setattr(STAGE, "SECTION11_DIR", dirs["sec"])
    monkeypatch.setattr(STAGE, "SECTION11_SMART_HOME_DIR", dirs["smart"])
    monkeypatch.setattr(STAGE, "MECHANISM_DIR", dirs["mech"])
    tree = _make_results_tree(tmp_path, plan)
    bundle = tmp_path / "bundle"
    STAGE.collect(
        results_root=tree["root"],
        bundle_dir=bundle,
        verify_frozen=False,
    )
    return {"plan": plan, **tree, "bundle": bundle, "base": tmp_path}


def _reseal_bundle(bundle: Path, *, update_readme: bool = True) -> None:
    manifest_path = bundle / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = {
        name: _sha(bundle / name)
        for name in list(STAGE.BUNDLE_TABLES) + ["DESIGN.md", "DESIGN.sha256"]
        if (bundle / name).exists()
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_sha = _sha(manifest_path)
    if update_readme:
        tables = {
            "cells": STAGE._read_csv_rows(bundle / "cells.csv"),
            "elbo_summary": STAGE._read_csv_rows(bundle / "elbo_summary.csv"),
            "elbo_trace": STAGE._read_csv_rows(bundle / "elbo_trace.csv"),
            "boundary": STAGE._read_csv_rows(bundle / "boundary_summary.csv"),
            "map_gradient": STAGE._read_csv_rows(bundle / "map_gradient_summary.csv"),
            "nuts": STAGE._read_csv_rows(bundle / "nuts_diagnostics_summary.csv"),
            "decision": json.loads(
                (bundle / "smoothing_decision.json").read_text(encoding="utf-8")
            ),
            "gaps": STAGE._read_csv_rows(bundle / "protocol_gaps.csv"),
            "failures": STAGE._read_csv_rows(bundle / "failures.csv"),
        }
        (bundle / "README.md").write_text(
            STAGE._readme_text(manifest, tables, manifest_sha), encoding="utf-8"
        )
    lines = []
    for path in sorted(bundle.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha(path)}  {path.name}")
    (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Plan and CLI flags
# ---------------------------------------------------------------------------


def test_plan_enumerates_10_cells_and_is_deterministic(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        STAGE.runner,
        "load_origin_data",
        lambda *a, **k: calls.append("load") or (_ for _ in ()).throw(AssertionError("fit/load must not run")),
    )
    p1 = STAGE.write_plan(out_dir=tmp_path / "plan1")
    p2 = STAGE.write_plan(out_dir=tmp_path / "plan2")
    assert calls == []
    assert p1["plan_path"].read_bytes() == p2["plan_path"].read_bytes()
    assert p1["manifest_path"].read_bytes() == p2["manifest_path"].read_bytes()
    plan = p1["plan"]
    assert plan["counts"]["cells"] == 10
    assert plan["counts"]["stocks_cells"] == 4
    assert plan["counts"]["smart_home_cells"] == 6
    assert plan["counts"]["boundary_rows"] == 20
    assert plan["counts"]["cap_active_rows"] == 1
    assert plan["counts"]["elbo_trace_rows_min"] == 410
    assert plan["counts"]["elbo_trace_rows_max"] == 6010
    settings = plan["settings"]
    assert settings["n_initial"] == STAGE.ADVI_INITIAL_N == 2000
    assert settings["block_size"] == STAGE.ADVI_BLOCK_SIZE == 2000
    assert settings["max_blocks"] == STAGE.ADVI_MAX_BLOCKS == 30
    assert settings["n_max"] == STAGE.ADVI_MAX_N == 60000
    assert settings["min_stop_n"] == STAGE.ADVI_MIN_N == 4000
    assert settings["settle_consecutive"] == STAGE.ADVI_SETTLE_CONSECUTIVE == 2
    assert settings["elbo_tail_window"] == STAGE.ELBO_TAIL_WINDOW == 200
    assert settings["elbo_tail_rel_tol"] == STAGE.ELBO_TAIL_REL_TOL == 0.05
    assert settings["elbo_checkpoint_stride"] == 100
    for cell in plan["cells"]:
        assert cell["expected_n_iterations"]["initial_n"] == 2000
        assert cell["expected_n_iterations"]["block_size"] == 2000
        assert cell["expected_n_iterations"]["max_blocks"] == 30
        assert cell["expected_n_iterations"]["n_max"] == 60000
    cells = plan["cells"]
    assert len(cells) == 10
    assert len({c["tag"] for c in cells}) == 10
    # Disjoint from confirmation, posterior_predictive and repeated_seeds tags.
    conf_tags = {
        f"{r['config']}__{r['origin']}__seed{int(float(r['seed']))}"
        for r in STAGE._read_csv_rows(STAGE.CONFIRMATION_DIR / "cells.csv")
    }
    pp_tags = {
        r["tag"]
        for r in STAGE._read_csv_rows(STAGE.POSTERIOR_PREDICTIVE_DIR / "index.csv")
    }
    planned_tags = {c["tag"] for c in cells}
    assert not (planned_tags & conf_tags)
    assert not (planned_tags & pp_tags)
    for cell in cells[:4]:
        assert cell["study"] == "stocks"
        assert cell["origin_or_split"] == "2023-01-01"
        assert cell["source_seed"] == 120042
        assert cell["source_stem"] == STAGE.FROZEN_SOURCE_STEM
        assert cell["source_fit_info_sha256"] == STAGE.FROZEN_SOURCE_DIGESTS[
            f"{STAGE.FROZEN_SOURCE_STEM}.fit_info.json"
        ]
    assert [c["config"] for c in cells[:4]] == list(STAGE.STOCKS_CONFIGS)
    assert [c["target_seed"] for c in cells[:4]] == [42, 43, 44, 45]
    for cell in cells[4:]:
        assert cell["study"] == "smart_home"
        assert cell["target_seed"] == 42
        assert cell["source_seed"] == 42
        assert cell["temp_stem"].startswith("temp__")
        assert cell["temp_pkl_sha256"] == STAGE.FROZEN_TEMP_DIGESTS[
            f"{cell['temp_stem']}.pkl"
        ]
    # Cap-active designation and lam/group counts.
    by_tag = {c["tag"]: c for c in cells}
    active = by_tag["seasonal_reg_on__2023-01-01__seed42__seasonal_diagnostics"]
    assert active["cap_active_components"] == ["fs_0"]
    assert active["cap_active_groups"] == 472
    fs0 = active["components"][0]
    assert fs0["cap_active"] is True
    assert fs0["n_groups"] == 472
    assert fs0["n_groups_lam_active"] == 472
    assert fs0["lam_max"] == pytest.approx(1.0 / 366.0)
    fs1 = active["components"][1]
    assert fs1["cap_active"] is False
    assert fs1["tune_method"] is None
    assert fs1["cap_inactive_reasons"] == [
        "tune_method_none", "loss_factor_zero", "period_gate_lam_zero",
    ]
    main = by_tag["main__primary__seed42__seasonal_diagnostics"]
    assert main["cap_active_components"] == []
    assert main["components"][0]["loss_factor"] == 0.0
    assert main["components"][0]["cap_inactive_reasons"] == ["loss_factor_zero"]
    assert main["components"][0]["n_groups_lam_active"] == 4
    assert p1["plan_manifest"]["design_sha256"] == STAGE.FROZEN_DESIGN_SHA
    assert p1["plan_manifest"]["plan_sha256"] == STAGE._sha256(p1["plan_path"])


def test_stage_has_no_selection_ranking_rescoring_or_override_flags():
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
    assert "--select" not in option_strings
    assert "--rescore" not in option_strings


# ---------------------------------------------------------------------------
# Preflight rejection classes and cache gate
# ---------------------------------------------------------------------------


def test_preflight_rejects_wrong_config_design_and_bundles(tmp_path):
    bad_config = tmp_path / "config.py"
    bad_config.write_text("X = 1\n")
    assert "config.py sha256" in _system_exit_message(
        lambda: STAGE._verify_frozen_config(bad_config)
    )
    design = tmp_path / "DESIGN.md"
    sidecar = tmp_path / "DESIGN.sha256"
    design.write_text("tampered design\n")
    sidecar.write_text(_sha(design) + "  DESIGN.md\n")
    assert "!= frozen T-035 repair design" in _system_exit_message(
        lambda: STAGE.design_digest(design, sidecar)
    )
    sidecar.write_text("0" * 64 + "  DESIGN.md\n")
    assert "DESIGN.sha256" in _system_exit_message(
        lambda: STAGE.design_digest(design, sidecar)
    )
    for fn, label in (
        (STAGE._verify_confirmation, "confirmation"),
        (STAGE._verify_section11, "section11"),
        (STAGE._verify_section11_smart_home, "section11_smart_home"),
        (STAGE._verify_map_multistart, "map_multistart"),
        (STAGE._verify_mechanism, "mechanism"),
    ):
        d = tmp_path / label
        d.mkdir()
        (d / "MANIFEST.json").write_text("{}\n")
        msg = _system_exit_message(lambda fn=fn, d=d: fn(d))
        assert label in msg, (label, msg)
    pp = tmp_path / "pp"
    pp.mkdir()
    assert "posterior_predictive" in _system_exit_message(
        lambda: STAGE._verify_posterior_predictive(pp)
    )
    cov = tmp_path / "cov"
    cov.mkdir()
    assert "covariance_evaluation" in _system_exit_message(
        lambda: STAGE._verify_covariance_inputs(cov, tmp_path / "covdesign")
    )


def test_preflight_rejects_data_digest_universe_and_temp_digest(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "universe").mkdir(parents=True)
    (data / "ticker.csv").write_text("a,b\n1,2\n")
    msg = _system_exit_message(lambda: STAGE._verify_data_tree(data))
    assert "stocks data tree files" in msg
    tree = STAGE._data_tree_digest(data)
    monkeypatch.setattr(STAGE, "FROZEN_DATA_FILES", tree["files"])
    monkeypatch.setattr(STAGE, "FROZEN_DATA_BYTES", tree["bytes"])
    monkeypatch.setattr(STAGE, "FROZEN_DATA_DIGEST", tree["digest"])
    msg = _system_exit_message(lambda: STAGE._verify_data_tree(data))
    assert "frozen universe missing" in msg
    (data / "universe" / "universe_2023-01-01.csv").write_text("ticker\nA\n")
    tree2 = STAGE._data_tree_digest(data)
    monkeypatch.setattr(STAGE, "FROZEN_DATA_FILES", tree2["files"])
    monkeypatch.setattr(STAGE, "FROZEN_DATA_BYTES", tree2["bytes"])
    monkeypatch.setattr(STAGE, "FROZEN_DATA_DIGEST", "0" * 64)
    msg = _system_exit_message(lambda: STAGE._verify_data_tree(data))
    assert "stocks data tree digest" in msg

    temp = tmp_path / "temp"
    temp.mkdir()
    for name in STAGE.FROZEN_TEMP_DIGESTS:
        (temp / name).write_bytes(name.encode())
    monkeypatch.setattr(
        STAGE,
        "FROZEN_TEMP_DIGESTS",
        {name: _sha(temp / name) for name in STAGE.FROZEN_TEMP_DIGESTS},
    )
    (temp / "temp__primary__seed42.pkl").write_bytes(b"wrong")
    msg = _system_exit_message(lambda: STAGE._verify_temp_frozen_dir(temp))
    assert "temperature trace" in msg and "digest" in msg
    (temp / "temp__primary__seed42.pkl").unlink()
    msg = _system_exit_message(lambda: STAGE._verify_temp_frozen_dir(temp))
    assert "missing T-022 temperature trace" in msg


def test_preflight_rejects_low_disk(monkeypatch):
    class _Usage:
        total = 10
        used = 10
        free = 1024

    monkeypatch.setattr(STAGE.shutil, "disk_usage", lambda _p: _Usage())
    assert "disk free" in _system_exit_message(lambda: STAGE._check_disk_free())


def test_source_cache_gate_refuses_missing_mismatched_and_stray(tmp_path, monkeypatch):
    frozen_src = tmp_path / "frozen_src"
    frozen_temp = tmp_path / "frozen_temp"
    frozen_src.mkdir()
    frozen_temp.mkdir()
    source = {"s.pkl": b"pkl", "s.json": b"{}", "s.fit_info.json": b"info"}
    temp = {"t.pkl": b"tpkl", "t.json": b"tjson"}
    for name, content in source.items():
        (frozen_src / name).write_bytes(content)
    for name, content in temp.items():
        (frozen_temp / name).write_bytes(content)
    monkeypatch.setattr(
        STAGE, "FROZEN_SOURCE_DIGESTS", {k: _sha(frozen_src / k) for k in source}
    )
    monkeypatch.setattr(
        STAGE, "FROZEN_TEMP_DIGESTS", {k: _sha(frozen_temp / k) for k in temp}
    )
    root = tmp_path / "root"
    STAGE._prepare_caches(root, source_src=frozen_src, temp_src=frozen_temp)
    # copied read-only and exact
    assert all(not (p.stat().st_mode & 0o222) for p in (root / "source_cache").iterdir())
    STAGE._verify_caches_ready(root)

    # stray target file refused before the first fit
    (root / "source_cache" / "stray.txt").write_text("x")
    assert "stray" in _system_exit_message(lambda: STAGE._verify_source_cache_dir(root / "source_cache"))
    (root / "source_cache" / "stray.txt").unlink()
    # missing target file refused
    (root / "source_cache" / "s.json").unlink()
    assert "missing file" in _system_exit_message(
        lambda: STAGE._verify_source_cache_dir(root / "source_cache")
    )
    # mismatched frozen original refused before copy
    (frozen_src / "s.pkl").write_bytes(b"bad")
    msg = _system_exit_message(
        lambda: STAGE._prepare_caches(tmp_path / "root2", source_src=frozen_src, temp_src=frozen_temp)
    )
    assert "frozen source cache differs" in msg


def test_prepare_caches_snapshot_unchanged(tmp_path, monkeypatch):
    frozen_src = tmp_path / "frozen_src"
    frozen_temp = tmp_path / "frozen_temp"
    frozen_src.mkdir()
    frozen_temp.mkdir()
    source = {"s.pkl": b"pkl", "s.json": b"{}", "s.fit_info.json": b"info"}
    temp = {"t.pkl": b"tpkl", "t.json": b"tjson"}
    for name, content in source.items():
        (frozen_src / name).write_bytes(content)
    for name, content in temp.items():
        (frozen_temp / name).write_bytes(content)
    monkeypatch.setattr(STAGE, "FROZEN_SOURCE_DIGESTS", {k: _sha(frozen_src / k) for k in source})
    monkeypatch.setattr(STAGE, "FROZEN_TEMP_DIGESTS", {k: _sha(frozen_temp / k) for k in temp})
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(STAGE, "T021_SOURCE_CACHE_DIR", empty)
    monkeypatch.setattr(STAGE, "T022_TEMP_CACHE_DIR", empty)
    monkeypatch.setattr(STAGE, "_smart_home_data_tree", lambda *a, **k: {"file_digests": {}})
    root = tmp_path / "root"
    STAGE._prepare_caches(root, source_src=frozen_src, temp_src=frozen_temp)
    pre = STAGE._input_snapshots(root)
    root.joinpath("input_snapshots_pre.json").write_text(json.dumps(pre))
    post = STAGE._verify_inputs_unchanged(root, pre)
    assert post == pre
    # A new stray file is detected by the pre/post snapshot gate.
    (root / "source_cache" / "new.txt").write_text("x")
    assert "stray" in _system_exit_message(lambda: STAGE._verify_inputs_unchanged(root, pre))


# ---------------------------------------------------------------------------
# ELBO capture wrapper
# ---------------------------------------------------------------------------


def test_elbo_capture_wrapper_sequential_refine_and_restores_state():
    pm_calls = []

    class FakeApprox:
        def __init__(self):
            self.hist = None
            self.marker = object()

    def make_advi_class(pattern):
        class FakeADVI:
            block_pattern = list(pattern)

            def __init__(self):
                self.hist = np.array([], dtype=float)
                self.approx = FakeApprox()
                self.refine_calls = 0

            def _block(self, idx, n):
                rel = self.block_pattern[min(idx, len(self.block_pattern) - 1)]
                block = np.full(n, 100.0, dtype=float)
                if rel > 0.0:
                    block[n - 400 : n - 200] = 100.0 * (1.0 + rel)
                    block[n - 200 :] = 100.0
                return block

            def fit(self, n=2000, progressbar=True, **kwargs):
                assert n == 2000
                self.hist = self._block(0, STAGE.ADVI_BLOCK_SIZE)
                self.approx.hist = self.hist
                return self.approx

            def refine(self, n, progressbar=True, **kwargs):
                assert n == STAGE.ADVI_BLOCK_SIZE
                assert progressbar is False
                self.refine_calls += 1
                self.hist = np.concatenate(
                    [self.hist, self._block(self.refine_calls, STAGE.ADVI_BLOCK_SIZE)]
                )
                return None

        return FakeADVI

    class FakePM:
        def __init__(self, advi_cls):
            self.advi_cls = advi_cls
            self.calls = []

        def fit(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            advi = self.advi_cls()
            return advi.fit(args[0], progressbar=kwargs.get("progressbar", True))

    # stop at k=2: blocks 1 and 2 both pass -> one refine block
    AdvI2 = make_advi_class([0.0, 0.0])
    pm = FakePM(AdvI2)
    original_pm = pm.fit
    original_advi = AdvI2.fit
    with STAGE.capture_elbo(pm, AdvI2) as cap:
        out = pm.fit(2000, method="advi", random_seed=42, progressbar=False)
        assert pm.fit is not original_pm
        assert AdvI2.fit is not original_advi
        assert cap["advi_calls"] == 1
        assert cap["refine_calls"] == 1
        assert cap["blocks"] == 2
        assert cap["settled"] is True
        assert cap["first_settled_block"] == 2
        assert len(cap["hist"]) == 4000
        assert len(cap["checkpoint_history"]) == 2
        assert all(rec["passed"] for rec in cap["checkpoint_history"])
        assert pm.calls[0] == (
            (2000,),
            {"method": "advi", "random_seed": 42, "progressbar": False},
        )
        assert out.hist is not None and len(out.hist) == 4000
        assert out.marker is not None
    assert pm.fit.__func__ is original_pm.__func__
    assert AdvI2.fit is original_advi
    # restore via instance attribute vs class: use class to check function identity
    # (capture restored the class attribute exactly)

    # stop at k=3: block 1 fails, blocks 2 and 3 pass -> two refine blocks
    AdvI3 = make_advi_class([0.2, 0.0, 0.0])
    pm3 = FakePM(AdvI3)
    with STAGE.capture_elbo(pm3, AdvI3) as cap:
        pm3.fit(2000, method="advi", random_seed=7, progressbar=False)
        assert cap["blocks"] == 3
        assert cap["refine_calls"] == 2
        assert cap["first_settled_block"] == 3
        assert cap["checkpoint_history"][0]["passed"] is False
        assert cap["checkpoint_history"][1]["passed"] is True
        assert cap["checkpoint_history"][2]["passed"] is True

    # never two consecutive passes: runs to 30 blocks / 60000 iterations cap
    AdvICap = make_advi_class([0.2, 0.0] * 15)
    pm_cap = FakePM(AdvICap)
    with STAGE.capture_elbo(pm_cap, AdvICap) as cap:
        pm_cap.fit(2000, method="advi", random_seed=3, progressbar=False)
        assert cap["blocks"] == STAGE.ADVI_MAX_BLOCKS == 30
        assert cap["refine_calls"] == 29
        assert cap["settled"] is False
        assert cap["first_settled_block"] is None
        assert len(cap["hist"]) == STAGE.ADVI_MAX_N == 60000
        assert len(cap["checkpoint_history"]) == 30

    # receives wrong n -> wrapper refuses before running original fit
    AdvIBadN = make_advi_class([0.0, 0.0])
    with pytest.raises(RuntimeError, match="ADVI.fit initial n"):
        with STAGE.capture_elbo(FakePM(AdvIBadN), AdvIBadN) as _cap:
            advi = AdvIBadN()
            advi.fit(1000, progressbar=False)

    # Restores both methods even when the underlying fit raises.
    class BoomPM:
        def fit(self, *args, **kwargs):
            raise RuntimeError("boom")

    AdvIBoom = make_advi_class([0.0, 0.0])
    boom_pm = BoomPM()
    boom_advi_orig = AdvIBoom.fit
    with pytest.raises(RuntimeError), STAGE.capture_elbo(boom_pm, AdvIBoom):
        boom_pm.fit(2000, method="advi", random_seed=1, progressbar=False)
    assert AdvIBoom.fit is boom_advi_orig
    assert "fit" in vars(boom_pm)


def test_elbo_summary_fields_and_flags_variable_lengths():
    hist = np.full(4000, 100.0)
    summary = STAGE.elbo_summary_from_hist(hist)
    assert summary["n_iterations"] == 4000
    assert summary["n_blocks"] == 2
    assert summary["block_size"] == 2000
    assert summary["max_blocks"] == 30
    assert summary["settle_consecutive"] == 2
    assert summary["finite"] is True
    assert summary["elbo_flag"] == "ok"
    assert summary["monotonicity_fraction"] == 1.0
    assert summary["tail_rel_change"] == pytest.approx(0.0)
    assert summary["settled_flag"] is True
    assert summary["converged_flag"] is True
    assert summary["first_settled_block"] == 2
    assert summary["first_settled_iteration"] == 4000
    assert len(summary["settle_checkpoint_history"]) == 2

    # A failed first block followed by one passing block (n=4000) is NOT
    # settled: there are not two consecutive passing checkpoints yet.
    failed_first = np.full(4000, 100.0)
    failed_first[1600:1800] = 120.0
    failed_first[1800:2000] = 100.0
    s2 = STAGE.elbo_summary_from_hist(failed_first)
    assert s2["elbo_flag"] == "ok"
    assert s2["settled_flag"] is False
    assert s2["converged_flag"] is False
    assert s2["first_settled_block"] is None
    assert s2["first_settled_iteration"] is None
    assert s2["settle_checkpoint_history"][0]["passed"] is False
    assert s2["settle_checkpoint_history"][1]["passed"] is True

    # Late stop: would have stopped at block 2 but trace length is 3 blocks.
    late = np.full(6000, 100.0)
    s3 = STAGE.elbo_summary_from_hist(late)
    assert s3["n_blocks"] == 3
    assert s3["elbo_flag"] == "ok"
    assert s3["settled_flag"] is False
    assert s3["converged_flag"] is False
    assert s3["first_settled_block"] is None

    # Block 30 cap with alternating pass/fail never settles.
    alternating = []
    for idx in range(30):
        block = np.full(STAGE.ADVI_BLOCK_SIZE, 100.0)
        if idx % 2 == 0:
            block[1600:1800] = 120.0
        alternating.append(block)
    cap_hist = np.concatenate(alternating)
    s4 = STAGE.elbo_summary_from_hist(cap_hist)
    assert s4["n_iterations"] == 60000
    assert s4["n_blocks"] == 30
    assert s4["elbo_flag"] == "ok"
    assert s4["settled_flag"] is False
    assert s4["converged_flag"] is False
    assert s4["first_settled_block"] is None
    assert len(s4["settle_checkpoint_history"]) == 30

    # Invalid length / nonfinite precedence.
    assert STAGE.elbo_summary_from_hist(np.full(2000, 1.0))["elbo_flag"] == "length_mismatch"
    bad = hist.copy()
    bad[10] = np.nan
    bad_summary = STAGE.elbo_summary_from_hist(bad)
    assert bad_summary["finite"] is False
    assert bad_summary["elbo_flag"] == "nonfinite"
    assert bad_summary["converged_flag"] is False
    assert STAGE.elbo_summary_from_hist(np.array([]))["elbo_flag"] == "length_mismatch"


def test_elbo_checkpoint_grid_and_trace_is_deterministic():
    assert STAGE.elbo_checkpoint_indices(4000) == tuple(
        list(range(0, 4000, 100)) + [3999]
    )
    assert len(STAGE.elbo_checkpoint_indices(4000)) == 41
    assert len(STAGE.elbo_checkpoint_indices(6000)) == 61
    assert len(STAGE.elbo_checkpoint_indices(60000)) == 601
    assert STAGE.elbo_checkpoint_indices(60000)[-1] == 59999
    assert STAGE.elbo_checkpoint_indices(0) == ()


# ---------------------------------------------------------------------------
# Boundary-mass formula and classification
# ---------------------------------------------------------------------------


def test_boundary_margin_formula_exact_and_categories():
    reg_x = np.array([[1.0, 0.0], [0.0, 1.0]])
    beta_mean = np.array([1.0, 0.0])
    draws = np.array(
        [
            [[1.004, 0.0], [1.1, 0.0], [0.9, 0.0]],
            [[1.0, 0.0], [1.2, 0.0], [0.8, 0.0]],
        ]
    )
    stats = STAGE.boundary_margin_stats(draws, beta_mean, reg_x)
    assert stats["margin_status"] == "ok"
    E_old = float(np.sum((reg_x @ beta_mean) ** 2))
    assert E_old == pytest.approx(1.0)
    for d in range(draws.shape[0]):
        for g in range(draws.shape[1]):
            new = reg_x @ draws[d, g]
            expected = (float(np.sum(new**2)) - E_old) / E_old
            assert stats["margins"][d, g] == pytest.approx(expected, abs=1e-12)
    # known near-boundary positive (0.008016), active strict (0.21), inactive (-0.19)
    cats = STAGE.classify_margins(stats["margins"])
    assert cats["frac_active"] == pytest.approx(3 / 6)
    assert cats["frac_near_boundary"] == pytest.approx(2 / 6)
    assert cats["frac_active_strict"] == pytest.approx(2 / 6)
    assert cats["frac_inactive"] == pytest.approx(2 / 6)
    assert cats["frac_inactive_strict"] == pytest.approx(2 / 6)
    lam = np.array([1.0, 1.0, 1.0])
    summary = STAGE._summarize_margins(
        stats["margins"],
        n_groups=3,
        n_draws=2,
        e_old=stats["E_old"],
        e_new=stats["E_new"],
        lam=lam,
        loss_factor=1.0,
    )
    assert summary["margin_status"] == "ok"
    expected_potential = np.minimum(0.0, 1.0 - stats["E_new"]).sum(axis=1)
    assert summary["potential_total_mean"] == pytest.approx(expected_potential.mean())
    assert summary["potential_total_min"] == pytest.approx(expected_potential.min())
    assert summary["potential_total_max"] == pytest.approx(expected_potential.max())
    assert summary["n_groups_any_active"] >= 1
    assert summary["n_groups_any_near_boundary"] == 1


def test_boundary_zero_E_old_guard_keeps_potential_defined():
    reg_x = np.array([[1.0, 0.0], [0.0, 1.0]])
    beta_mean = np.array([0.0, 0.0])
    draws = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
    stats = STAGE.boundary_margin_stats(draws, beta_mean, reg_x)
    assert stats["margin_status"] == "undefined_zero_E_old"
    assert stats["margins"] is None
    summary = STAGE._summarize_margins(
        stats["margins"],
        n_groups=1,
        n_draws=2,
        e_old=0.0,
        e_new=stats["E_new"],
        lam=np.array([1.0]),
        loss_factor=1.0,
    )
    # potential = min(0, 0 - E_new) = -E_new = -1 per draw
    assert summary["potential_total_mean"] == pytest.approx(-1.0)
    assert summary["frac_active"] is None


def test_cap_inactive_structural_row_has_reason_and_no_margin():
    class Leaf:
        model_idx = 0
        period = 365.25
        series_order = 1
        pool_type = "partial"
        tune_method = None
        loss_factor_for_tune = 0.0
        n_groups = 2
        group = np.array([0, 0, 1, 1])

        def _fourier_series(self, data):
            n = len(data)
            return np.column_stack([np.sin(np.arange(n)), np.cos(np.arange(n))])

    class FakeModel:
        trace = None

        def _get_leaf_components(self):
            return [Leaf()]

    cell = {
        "study": "stocks",
        "origin_or_split": "2023-01-01",
        "config": "no_transfer",
        "target_seed": 43,
        "tag": "no_transfer__2023-01-01__seed43__seasonal_diagnostics",
    }
    train = pd.DataFrame(
        {
            "ds": pd.date_range("2023-01-01", periods=4),
            "y": [1.0, 2.0, 3.0, 4.0],
            "series": ["A", "A", "B", "B"],
        }
    )
    rows = STAGE._component_boundary_rows(cell, FakeModel(), train, None)
    assert len(rows) == 1
    row = rows[0]
    assert row["cap_active"] is False
    assert row["cap_inactive_reason"] == "tune_method_none;loss_factor_zero"
    assert row["margin_status"] == "not_applicable_no_transfer"
    assert row["frac_active"] is None
    assert row["potential_total_mean"] == 0.0
    assert row["n_draws"] == 0


# ---------------------------------------------------------------------------
# Smoothing decision rule
# ---------------------------------------------------------------------------


def _decision_inputs():
    cells = [{"tag": f"c{i}"} for i in range(STAGE.PLANNED_CELLS)]
    elbo = [
        {
            "tag": f"c{i}",
            "n_iterations": 4000,
            "n_blocks": 2,
            "finite": True,
            "tail_rel_change": 0.01,
            "elbo_flag": "ok",
            "settled_flag": True,
            "converged_flag": True,
        }
        for i in range(STAGE.PLANNED_CELLS)
    ]
    boundary = []
    for i in range(STAGE.PLANNED_CELLS):
        for comp in ("fs_0", "fs_1"):
            active = i == 0 and comp == "fs_0"
            boundary.append(
                {
                    "tag": f"c{i}",
                    "component": comp,
                    "cap_active": active,
                    "margin_status": "ok" if active else "not_applicable_no_transfer",
                    "frac_active": 0.1 if active else None,
                    "frac_near_boundary": 0.01 if active else None,
                }
            )
    map_rows = [
        {
            "config": config,
            "cap_active_config": config == "seasonal_reg_on",
            "n_at_transform_boundary": 0,
            "n_nonfinite_jac_l2": 0,
        }
        for config in STAGE.STOCKS_CONFIGS
    ]
    nuts = [
        {"group": "g", "labels": f"x{i}", "cap_active": False}
        for i in range(34)
    ]
    return cells, elbo, boundary, map_rows, nuts


def test_smoothing_decision_rule_non_failure_and_failure_variants():
    cells, elbo, boundary, map_rows, nuts = _decision_inputs()
    ok = STAGE.evaluate_smoothing_decision(cells, elbo, boundary, map_rows, nuts)
    assert ok["decision"] == "smoothing_not_required"
    assert ok["smoothing_applied"] is False
    assert ok["model_change_applied"] is False
    assert ok["triggers"] == []
    assert ok["rationale"] and ok["residual_risk"]
    assert "no src/config/model smoothing" in ok["statement"].lower()

    assert ok["rule"]["elbo_tail_window"] == 200
    assert ok["rule"]["elbo_tail_rel_tol"] == 0.05
    assert ok["rule"]["elbo_block_size"] == 2000
    assert ok["rule"]["elbo_max_blocks"] == 30
    assert ok["rule"]["elbo_settle_consecutive"] == 2
    assert ok["rule"]["elbo_min_n"] == 4000
    assert ok["rule"]["elbo_max_n"] == 60000
    assert ok["evidence"]["elbo_cells_n_iterations"] == {f"c{i}": 4000 for i in range(10)}
    assert any("optional-stopping" in risk for risk in ok["residual_risk"])
    assert ok["smoothing_applied"] is False

    # Diagnostic-validity trigger: unsettled ELBO tail / converged_flag false
    elbo_bad = [dict(r) for r in elbo]
    elbo_bad[0]["tail_rel_change"] = 0.2
    elbo_bad[0]["converged_flag"] = False
    elbo_bad[0]["settled_flag"] = False
    dec = STAGE.evaluate_smoothing_decision(cells, elbo_bad, boundary, map_rows, nuts)
    assert dec["decision"] == "failure_requires_amendment"
    assert dec["trigger_names"] == ["elbo_tail_not_settled"]
    assert dec["trigger_class"] == ["diagnostic_validity"]
    assert any("repair/rerun" in s for s in dec["smallest_decision"])
    assert dec["smoothing_applied"] is False

    # Invalid length / elbo_flag non-ok also fires trigger 1 (and trigger 2
    # deterministically because converged_flag is false).
    elbo_bad_len = [dict(r) for r in elbo]
    elbo_bad_len[0]["n_iterations"] = 2000
    elbo_bad_len[0]["n_blocks"] = 1
    elbo_bad_len[0]["elbo_flag"] = "length_mismatch"
    elbo_bad_len[0]["settled_flag"] = False
    elbo_bad_len[0]["converged_flag"] = False
    dec_len = STAGE.evaluate_smoothing_decision(
        cells, elbo_bad_len, boundary, map_rows, nuts
    )
    assert "elbo_nonfinite_or_length" in dec_len["trigger_names"]
    assert "elbo_tail_not_settled" in dec_len["trigger_names"]
    assert dec_len["smoothing_applied"] is False

    # Potential-specific trigger: near-kink concentration
    boundary_kink = [dict(r) for r in boundary]
    boundary_kink[0]["frac_active"] = 0.6
    boundary_kink[0]["frac_near_boundary"] = 0.6
    dec = STAGE.evaluate_smoothing_decision(cells, elbo, boundary_kink, map_rows, nuts)
    assert dec["decision"] == "failure_requires_amendment"
    assert "boundary_near_kink_concentration" in dec["trigger_names"]
    assert dec["trigger_class"] == ["potential_specific"]
    assert any("smoothed-model amendment" in s for s in dec["smallest_decision"])

    # Potential-specific trigger: map gradient failure
    map_bad = [dict(r) for r in map_rows]
    map_bad[0]["n_at_transform_boundary"] = 1
    dec = STAGE.evaluate_smoothing_decision(cells, elbo, boundary, map_bad, nuts)
    assert "map_gradient_failure" in dec["trigger_names"]
    # Both classes when a diagnostic-validity trigger also fires
    map_bad[0]["n_at_transform_boundary"] = 0
    nuts_bad = [dict(r) for r in nuts]
    nuts_bad[0]["cap_active"] = True
    dec = STAGE.evaluate_smoothing_decision(cells, elbo_bad, boundary, map_rows, nuts_bad)
    assert "nuts_cap_active_row_present" in dec["trigger_names"]
    assert "potential_specific" not in dec["trigger_class"]
    assert dec["smoothing_applied"] is False


def test_smoothing_decision_undefined_margin_and_accounting_mismatch():
    cells, elbo, boundary, map_rows, nuts = _decision_inputs()
    boundary_bad = [dict(r) for r in boundary]
    boundary_bad[0]["margin_status"] = "undefined_zero_E_old"
    dec = STAGE.evaluate_smoothing_decision(cells, elbo, boundary_bad, map_rows, nuts)
    assert "boundary_margin_undefined" in dec["trigger_names"]
    # missing row -> decision_table_mismatch
    dec2 = STAGE.evaluate_smoothing_decision(cells[:-1], elbo, boundary, map_rows, nuts)
    assert "decision_table_mismatch" in dec2["trigger_names"]
    assert dec2["smoothing_applied"] is False


# ---------------------------------------------------------------------------
# MAP-gradient and NUTS summaries
# ---------------------------------------------------------------------------


def test_map_gradient_summary_recomputed_from_synthetic_table():
    rows = []
    for ci, config in enumerate(STAGE.STOCKS_CONFIGS):
        for si, (origin, selected, success, jac, status) in enumerate(
            [
                ("2023-01-01", "True", "1.0", 10.0 + ci, "converged"),
                ("2023-02-01", "False", "0.0", 20.0 + ci, "limit"),
            ]
        ):
            rows.append(
                {
                    "config": config,
                    "origin": origin,
                    "selected": selected,
                    "success": success,
                    "jac_l2": jac,
                    "status": status,
                    "n_at_transform_boundary": 0,
                }
            )
    # one non-finite jac -> counted, not used in quantiles
    rows[1]["jac_l2"] = float("nan")
    out = STAGE.build_map_gradient_summary_rows(rows)
    assert [r["config"] for r in out] == list(STAGE.STOCKS_CONFIGS)
    seasonal = out[0]
    assert seasonal["cells"] == 2
    assert seasonal["starts"] == 2
    assert seasonal["selected_starts"] == 1
    assert seasonal["success_starts"] == 1
    assert seasonal["success_fraction"] == pytest.approx(0.5)
    assert seasonal["n_nonfinite_jac_l2"] == 1
    assert seasonal["selected_jac_l2_min"] == pytest.approx(10.0)
    assert seasonal["converged_jac_l2_n"] == 1
    assert seasonal["all_jac_l2_n"] == 1
    assert seasonal["cap_active_config"] is True
    assert all(r["cap_active_config"] is False for r in out[1:])
    assert seasonal["source_table_sha256"] == STAGE.FROZEN_MAP_DIAG_SHA


def test_nuts_summary_recomputed_from_synthetic_tables():
    sec = []
    for i in range(24):
        sec.append(
            {
                "origin": f"2023-{i + 1:02d}-01",
                "source_seed": 120042 + i,
                "source_method": "nuts",
                "n_chains": 2,
                "n_draws": 1000,
                "n_params": 46,
                "max_r_hat": 1.2,
                "min_ess_bulk": 10.0,
                "min_ess_tail": 20.0,
                "min_bfmi": 1.0,
                "n_divergences": 0,
                "n_max_tree_depth_hits": 985,
                "target_accept": 0.9,
                "fit_info_sha256": "a" * 64,
                "mixing_note": "under-mixed",
            }
        )
    smart = []
    for origin, sha in (
        ("origin_apr", "b" * 64),
        ("origin_jul", "c" * 64),
        ("primary", "d" * 64),
    ):
        smart.append(
            {
                "origin": origin,
                "source_seed": 42,
                "source_method": "nuts",
                "source_posterior": f"source_posterior_{origin}.nc",
                "source_posterior_sha256": sha,
                "n_chains": 2,
                "n_draws": 2000,
                "n_params": 12,
                "max_r_hat": 1.004 if origin != "origin_jul" else 1.005,
                "min_ess_bulk": 3855.0 if origin != "origin_jul" else 3801.0,
                "min_ess_tail": 1410.0 if origin != "origin_jul" else 1464.0,
                "min_bfmi": 1.1,
                "n_divergences": 0,
                "n_max_tree_depth_hits": 0,
                "target_accept": None,
                "fit_info_sha256": None,
                "mixing_verdict": "well mixed on these thresholds",
            }
        )
    mech = []
    for i in range(10):
        mech.append({"kind": "source_advi", "cell_id": f"s{i}"})
    for i in range(8):
        mech.append(
            {
                "kind": "target_nuts",
                "cell_id": f"m{i}",
                "arm": "both_transfer" if i % 2 == 0 else "target_only",
                "status": "finished",
                "max_r_hat": 1.03,
                "min_ess_bulk": 100.0,
                "min_ess_tail": 110.0,
                "n_divergences": 0,
                "n_max_tree_depth_hits": 0,
                "seed": None,
            }
        )
    out = STAGE.build_nuts_diagnostics_summary_rows(sec, smart, mech)
    assert len(out) == 34
    groups = {}
    for row in out:
        groups[row["group"]] = groups.get(row["group"], 0) + 1
        assert row["cap_active"] is False
        assert row["cap_active_nuts_gap"] == STAGE.CAP_ACTIVE_NUTS_GAP
        assert row["cap_inactive_reason"]
    assert groups == {
        "gsps_source_nuts": 24,
        "temperature_source_nuts": 2,
        "mechanism_target_nuts": 8,
    }
    temp = [r for r in out if r["group"] == "temperature_source_nuts"]
    merged = next(r for r in temp if "primary" in r["labels"])
    assert merged["origin_or_split"] == "origin_apr;primary"
    assert "source_posterior_primary.nc" in merged["source_posterior_files"]
    assert "source_posterior_origin_apr.nc" in merged["source_posterior_files"]
    assert merged["strict_gate_usable"] is True
    assert all(not r["strict_gate_usable"] for r in out if r["group"] == "gsps_source_nuts")
    assert all(
        not r["strict_gate_usable"]
        for r in out
        if r["group"] == "mechanism_target_nuts"
    )


# ---------------------------------------------------------------------------
# Collect/check fixed point and tamper rejection
# ---------------------------------------------------------------------------


def test_collect_is_deterministic_byte_identical_and_check_green(synthetic, tmp_path):
    bundle = synthetic["bundle"]
    root = synthetic["root"]
    b1 = tmp_path / "b1"
    b2 = tmp_path / "b2"
    STAGE.collect(results_root=root, bundle_dir=b1, verify_frozen=False)
    STAGE.collect(results_root=root, bundle_dir=b2, verify_frozen=False)
    names = sorted(p.name for p in b1.iterdir() if p.is_file())
    assert names == sorted(p.name for p in b2.iterdir() if p.is_file())
    for name in names:
        assert (b1 / name).read_bytes() == (b2 / name).read_bytes(), name
    assert STAGE._read_csv_rows(b1 / "cells.csv")[0]["cap_active_components"] == "fs_0"
    assert STAGE._read_csv_rows(b1 / "boundary_summary.csv")[1]["margin_status"] == (
        "not_applicable_no_transfer"
    )
    results_before = _snapshot_tree(root)
    bundle_before = _snapshot_tree(bundle)
    result = STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    assert result["ok"] is True
    assert result["results_tree_present"] is True
    assert result["tables_recomputed_from_results"] is True
    assert result["cells_checked"] == 10
    assert result["boundary_rows"] == 20
    # cell 0 stops at 6000 (61 grid rows) and the other 9 at 4000 (41 each)
    assert result["elbo_trace_rows"] == 61 + 9 * 41 == 430
    assert result["nuts_rows"] == 34
    assert result["decision"] == "smoothing_not_required"
    assert _snapshot_tree(root) == results_before
    assert _snapshot_tree(bundle) == bundle_before


def test_check_rejects_missing_and_tampered_table_rows_naming_cell(synthetic):
    bundle = synthetic["bundle"]
    root = synthetic["root"]
    tag = synthetic["plan"]["cells"][0]["tag"]
    # tamper cells.csv row then reseal flat sums + manifest + README
    cells_path = bundle / "cells.csv"
    rows = STAGE._read_csv_rows(cells_path)
    rows[0]["elbo_final"] = "999.0"
    STAGE._atomic_write_csv(cells_path, rows, STAGE.CELLS_COLUMNS)
    _reseal_bundle(bundle)
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert tag in msg and "cells.csv" in msg
    # restore
    STAGE.collect(results_root=root, bundle_dir=bundle, verify_frozen=False)
    # missing boundary row
    boundary_path = bundle / "boundary_summary.csv"
    rows = STAGE._read_csv_rows(boundary_path)
    rows = [r for r in rows if r["tag"] != tag]
    STAGE._atomic_write_csv(boundary_path, rows, STAGE.BOUNDARY_COLUMNS)
    _reseal_bundle(bundle)
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert tag in msg and "boundary_summary.csv" in msg
    # restore, extra elbo_trace row
    STAGE.collect(results_root=root, bundle_dir=bundle, verify_frozen=False)
    trace_path = bundle / "elbo_trace.csv"
    rows = STAGE._read_csv_rows(trace_path)
    rows.append({**rows[0], "iteration": "12345"})
    STAGE._atomic_write_csv(trace_path, rows, STAGE.ELBO_TRACE_COLUMNS)
    _reseal_bundle(bundle)
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert "elbo_trace.csv" in msg and tag in msg


def test_check_rejects_tampered_inputs_manifest_design_and_decision(synthetic):
    bundle = synthetic["bundle"]
    root = synthetic["root"]
    # restore clean
    STAGE.collect(results_root=root, bundle_dir=bundle, verify_frozen=False)
    manifest_path = bundle / "MANIFEST.json"
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # tampered input digest
    manifest = json.loads(json.dumps(base_manifest))
    manifest["inputs"]["stocks_config"]["sha256"] = "0" * 64
    _write_json(manifest_path, manifest)
    _reseal_bundle(bundle)
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert "inputs.stocks_config.sha256" in msg
    # tampered MANIFEST design sha
    manifest = json.loads(json.dumps(base_manifest))
    manifest["design"]["sha256"] = "0" * 64
    _write_json(manifest_path, manifest)
    _reseal_bundle(bundle)
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert "design.sha256" in msg
    # tampered DESIGN sha sidecar
    _write_json(manifest_path, base_manifest)
    design_path = bundle / "DESIGN.md"
    original_design = design_path.read_bytes()
    design_path.write_text("tampered design\n")
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert "DESIGN.md" in msg or "SHA256SUMS" in msg
    design_path.write_bytes(original_design)
    # tampered threshold wiring
    STAGE.collect(results_root=root, bundle_dir=bundle, verify_frozen=False)
    decision_path = bundle / "smoothing_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["rule"]["boundary_primary_tol"] = 0.02
    _write_json(decision_path, decision)
    _reseal_bundle(bundle)
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert "boundary_primary_tol" in msg or "threshold/decision wiring" in msg
    # tampered stopping-rule wiring (max blocks / consecutive checkpoints)
    STAGE.collect(results_root=root, bundle_dir=bundle, verify_frozen=False)
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["rule"]["elbo_settle_consecutive"] = 1
    _write_json(decision_path, decision)
    _reseal_bundle(bundle)
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert "elbo_settle_consecutive" in msg
    # tampered decision outcome
    STAGE.collect(results_root=root, bundle_dir=bundle, verify_frozen=False)
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["decision"] = "failure_requires_amendment"
    _write_json(decision_path, decision)
    _reseal_bundle(bundle)
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert "decision" in msg


def test_check_rejects_forbidden_label_and_seed_tag_mismatch(synthetic):
    bundle = synthetic["bundle"]
    root = synthetic["root"]
    tag = synthetic["plan"]["cells"][0]["tag"]
    STAGE.collect(results_root=root, bundle_dir=bundle, verify_frozen=False)
    cells_path = bundle / "cells.csv"
    rows = STAGE._read_csv_rows(cells_path)
    rows[0]["inference_method"] = "selection"
    STAGE._atomic_write_csv(cells_path, rows, STAGE.CELLS_COLUMNS)
    _reseal_bundle(bundle)
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert tag in msg and "forbidden label" in msg
    # seed/tag mismatch
    STAGE.collect(results_root=root, bundle_dir=bundle, verify_frozen=False)
    rows = STAGE._read_csv_rows(cells_path)
    rows[0]["tag"] = rows[0]["tag"].replace("seed42", "seed99")
    STAGE._atomic_write_csv(cells_path, rows, STAGE.CELLS_COLUMNS)
    _reseal_bundle(bundle)
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert "cells.csv" in msg and ("tag order" in msg or "row" in msg)


def test_check_rejects_extra_bundle_file_and_missing_sha_entry(synthetic):
    bundle = synthetic["bundle"]
    root = synthetic["root"]
    (bundle / "stray.txt").write_text("x")
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert "SHA256SUMS file list mismatch" in msg
    (bundle / "stray.txt").unlink()
    sums = (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    (bundle / "SHA256SUMS").write_text("\n".join(sums[:-1]) + "\n", encoding="utf-8")
    msg = _system_exit_message(
        lambda: STAGE.check(bundle_dir=bundle, results_root=root, verify_frozen=False)
    )
    assert "SHA256SUMS" in msg


def test_run_and_collect_refuse_frozen_results_tree(tmp_path):
    for path in (
        STAGE.CONFIRMATION_DIR,
        STAGE.POSTERIOR_PREDICTIVE_DIR,
        STAGE.FIXED_DIR / "map_multistart",
    ):
        assert "Refusing to write frozen" in _system_exit_message(
            lambda p=path: STAGE._refuse_frozen_results_root(p)
        )


def test_missing_cell_collect_fails_naming_cell(synthetic, tmp_path):
    root = synthetic["root"]
    tag = synthetic["plan"]["cells"][3]["tag"]
    (root / f"manifest_{tag}.json").unlink()
    msg = _system_exit_message(
        lambda: STAGE.build_tables(root, synthetic["plan"])
    )
    assert tag in msg


def test_v1_evidence_pins_preserved_and_tamper_rejected(tmp_path):
    src = STAGE.BUNDLE_DIR / STAGE.V1_EVIDENCE_DIR_NAME
    assert src.is_dir()
    bundle_a = tmp_path / "a"
    shutil.copytree(src, bundle_a / STAGE.V1_EVIDENCE_DIR_NAME)
    info = STAGE._verify_v1_evidence(bundle_a)
    assert info["design_sha256"] == STAGE.V1_DESIGN_SHA
    assert info["sidecar_sha256"] == STAGE.V1_DESIGN_SIDECAR_SHA
    assert info["manifest_sha256"] == STAGE.V1_MANIFEST_SHA
    assert info["files"] == STAGE.V1_ARCHIVE_FILES == 14
    assert info["sums_entries"] == STAGE.V1_SUMS_ENTRIES == 13
    assert info["v1_decision"] == "failure_requires_amendment"

    # tampered archive file (even with untouched pins) fails SHA256SUMS check
    (bundle_a / STAGE.V1_EVIDENCE_DIR_NAME / "README.md").write_text("tampered\n")
    msg = _system_exit_message(lambda: STAGE._verify_v1_evidence(bundle_a))
    assert "v1 failure evidence" in msg

    # tampered v1 DESIGN content fails pinned design sha
    bundle_b = tmp_path / "b"
    shutil.copytree(src, bundle_b / STAGE.V1_EVIDENCE_DIR_NAME)
    (bundle_b / STAGE.V1_EVIDENCE_DIR_NAME / "DESIGN.md").write_text("tampered\n")
    msg = _system_exit_message(lambda: STAGE._verify_v1_evidence(bundle_b))
    assert "DESIGN.md sha256" in msg

    # missing archive directory fails preflight class
    msg = _system_exit_message(lambda: STAGE._verify_v1_evidence(tmp_path / "missing"))
    assert "v1 failure evidence directory missing" in msg


def test_committed_bundle_check_when_present():
    if not (BUNDLE / "MANIFEST.json").exists():
        return
    results = STAGE._default_results_root()
    if not results.is_dir() or not (results / "source_cache").exists():
        return
    result = STAGE.check(bundle_dir=BUNDLE, results_root=results)
    assert result["ok"] is True


def test_verify_frozen_dirs_expose_files_digest_map(tmp_path, monkeypatch):
    import hashlib

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_files = {}
    for name in STAGE.FROZEN_SOURCE_DIGESTS:
        payload = f"source:{name}".encode()
        (source_dir / name).write_bytes(payload)
        source_files[name] = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(STAGE, "FROZEN_SOURCE_DIGESTS", source_files)
    info = STAGE._verify_source_frozen_dir(source_dir)
    assert info["files"] == source_files
    assert {name: entry["sha256"] for name, entry in info["entries"].items()} == source_files

    temp_dir = tmp_path / "temp"
    temp_dir.mkdir()
    temp_files = {}
    for name in STAGE.FROZEN_TEMP_DIGESTS:
        payload = f"temp:{name}".encode()
        (temp_dir / name).write_bytes(payload)
        temp_files[name] = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(STAGE, "FROZEN_TEMP_DIGESTS", temp_files)
    info = STAGE._verify_temp_frozen_dir(temp_dir)
    assert info["files"] == temp_files
    assert {name: entry["sha256"] for name, entry in info["entries"].items()} == temp_files
