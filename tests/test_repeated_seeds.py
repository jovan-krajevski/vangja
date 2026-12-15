"""Tests for the T-030 repeated-seed robustness stage (09_repeated_seeds.py).

All tests are offline, use tiny synthetic frames/files under ``tmp_path`` and
never fit a model or invoke a sampler.  The frozen protocol file and the
committed DESIGN sidecar are read-only inputs; the machine-local frozen data
tree and T-022 smart-home tree are replaced by synthetic fixtures.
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

from fixed_case_studies import common
from fixed_case_studies.stocks import runner

STAGE = importlib.import_module("fixed_case_studies.stocks.09_repeated_seeds")
ORIGINS = STAGE.frozen_origins()
MISSING_ORIGIN = ORIGINS[1]
EXCLUDED_ORIGIN = ORIGINS[0]
SMART_CONFIGS = [
    "main",
    "no_transfer",
    "target_only",
    "context_group",
    "regularised",
    "uniform_constant_off",
    "shrinkage_10",
]
SMART_SERIES = [
    "Fridge [kW]",
    "Furnace 1 [kW]",
    "Furnace 2 [kW]",
    "Wine cellar [kW]",
]


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------


def _source_cache_files(cache_dir: Path, origin: str) -> dict:
    seed = int(runner.source_seed_for(origin))
    stem = f"source__{origin}__nuts__seed{seed}".replace("/", "_")
    cache_dir.mkdir(parents=True, exist_ok=True)
    pkl = cache_dir / f"{stem}.pkl"
    js = cache_dir / f"{stem}.json"
    info = cache_dir / f"{stem}.fit_info.json"
    pkl.write_bytes(f"synthetic-pkl-{origin}".encode())
    js.write_text(json.dumps({"origin": origin, "seed": seed}, sort_keys=True))
    info.write_text(json.dumps({"origin": origin, "seed": seed}, sort_keys=True))
    return {
        "stem": stem,
        "pkl": pkl,
        "json": js,
        "fit_info": info,
        "fit_info_sha256": STAGE._sha256(info),
    }


def _make_smart_home(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "smart_home_results"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    ci_by_config = {name: i for i, name in enumerate(SMART_CONFIGS)}
    for split_index, split in enumerate(STAGE.SMART_HOME_SPLITS):
        for config in SMART_CONFIGS:
            seeds = (
                list(STAGE.SEEDS)
                if config in STAGE.SMART_HOME_CONFIGS
                else [42 + 100 * split_index + ci_by_config[config]]
            )
            for seed_index, seed in enumerate(seeds):
                tag = common.uncertainty_tag(config=config, origin=split, seed=seed)
                unit_rows = []
                for j, series in enumerate(SMART_SERIES):
                    rel = (
                        0.50
                        + 0.01 * j
                        + 0.02 * split_index
                        + 0.001 * seed_index
                        + (0.05 if config == "no_transfer" else 0.0)
                    )
                    unit_rows.append(
                        {
                            "series": series,
                            "origin": split,
                            "config": config,
                            "stage": "retrospective",
                            "n": 10,
                            "mae": rel,
                            "rmse": rel,
                            "mape": rel,
                            "mae_scaled": rel,
                            "persistence_mae_scaled": 1.0,
                            "rel_mae": rel,
                            "excluded": False,
                            "seed": int(seed),
                        }
                    )
                units = pd.DataFrame(unit_rows)
                units_path = root / f"units_{tag}.csv"
                units.to_csv(units_path, index=False)
                manifest_path = root / f"manifest_{tag}.json"
                manifest = {
                    "artifact_schema": "vangja-fixed-case-studies-1.1",
                    "study": "smart_home",
                    "stage": "retrospective",
                    "origin": split,
                    "config": config,
                    "seed": int(seed),
                    "n_units": len(units),
                    "aggregate": common.aggregate_rel_mae(units),
                    "files": {
                        "units": units_path.name,
                        "forecasts": f"forecasts_{tag}.csv",
                    },
                }
                manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2))
                # non-finalist rows include arbitrary seeds; reproduction covers
                # finalsers with SEEDS and the other configs with their seed.
                sha = STAGE._sha256(units_path)
                med = common.aggregate_rel_mae(units)["median"]
                rows.append(
                    {
                        "config": config,
                        "origin": split,
                        "seed": int(seed),
                        "baseline_units_sha256": sha,
                        "run_units_sha256": sha,
                        "units_match": True,
                        "baseline_n_units": len(units),
                        "run_n_units": len(units),
                        "baseline_n_excluded": 0,
                        "run_n_excluded": 0,
                        "baseline_n_failures": 0,
                        "run_n_failures": 0,
                        "baseline_median_rel_mae": med,
                        "run_median_rel_mae": med,
                        "median_delta": 0.0,
                        "cells_matched": "",
                        "max_abs_median_delta": "",
                    }
                )
    # Non-finalist rows must be 15 total (5 configs x 3 splits); finalists 18.
    assert len(rows) == 33
    repro = tmp_path / "smart_home_reproduction.csv"
    pd.DataFrame(rows).to_csv(repro, index=False)
    return root, repro


def _make_fixture(tmp_path: Path, monkeypatch) -> dict:
    data_dir = tmp_path / "data"
    (data_dir / "universe").mkdir(parents=True, exist_ok=True)
    for origin in ORIGINS:
        pd.DataFrame(
            {"ticker": ["AAA", "BBB", "CCC"], "origin": origin}
        ).to_csv(data_dir / "universe" / f"universe_{origin}.csv", index=False)
    results_root = tmp_path / "results" / "repeated_seeds"
    cache_dir = results_root / "source_cache"
    fit_map = []
    for origin in ORIGINS:
        info = _source_cache_files(cache_dir, origin)
        fit_map.append(
            {
                "origin": origin,
                "seed": int(runner.source_seed_for(origin)),
                "fit_info_sha256": info["fit_info_sha256"],
            }
        )
    conf_dir = tmp_path / "confirmation"
    conf_dir.mkdir(parents=True, exist_ok=True)
    per_origin = {}
    for origin in ORIGINS:
        if origin == MISSING_ORIGIN:
            per_origin[origin] = {
                "n_requested": 3,
                "n_available_train_and_test": 2,
                "n_missing": 1,
            }
        else:
            per_origin[origin] = {
                "n_requested": 3,
                "n_available_train_and_test": 3,
                "n_missing": 0,
            }
    conf_manifest = {
        "source_fits": {"origins": fit_map},
        "availability": {
            "per_origin": per_origin,
            "missing_tickers": {"list": ["CCC"], "distinct": 1},
        },
    }
    (conf_dir / "MANIFEST.json").write_text(json.dumps(conf_manifest, indent=2))
    smart_root, repro_path = _make_smart_home(tmp_path)
    fake_tree = {
        "files": STAGE.FROZEN_DATA_FILES,
        "bytes": STAGE.FROZEN_DATA_BYTES,
        "digest": STAGE.FROZEN_DATA_DIGEST,
        "digest_recipe": STAGE.FROZEN_DATA_DIGEST_RECIPE,
        "sidecar_sha256": "0" * 64,
        "sidecar_present": True,
        "sidecar_matches": True,
        "sidecar_mismatches": [],
    }
    monkeypatch.setattr(STAGE, "DATA_DIR", data_dir)
    monkeypatch.setattr(STAGE, "CONFIRMATION_DIR", conf_dir)
    monkeypatch.setattr(STAGE, "SMART_HOME_RESULTS_DIR", smart_root)
    monkeypatch.setattr(STAGE, "SMART_HOME_REPRO_PATH", repro_path)
    monkeypatch.setattr(STAGE, "_default_artifact_dir", lambda: tmp_path / "artifacts")
    monkeypatch.setattr(STAGE, "_data_tree", lambda data_dir=None: dict(fake_tree))
    monkeypatch.setattr(
        STAGE,
        "_sealed_bundle_check",
        lambda: {"confirmation": {"ok": True, "checks": 1, "returncode": 0, "stderr_tail": ""}},
    )
    return {
        "data_dir": data_dir,
        "results_root": results_root,
        "conf_dir": conf_dir,
        "smart_root": smart_root,
        "repro_path": repro_path,
    }


def _availability(origin: str) -> dict:
    if origin == MISSING_ORIGIN:
        return {
            "universe_rule": "members_at_origin",
            "n_requested": 3,
            "n_available_train_and_test": 2,
            "missing_from_train_or_test": ["CCC"],
            "min_train_obs": 50,
            "n_used": 2,
        }
    return {
        "universe_rule": "members_at_origin",
        "n_requested": 3,
        "n_available_train_and_test": 3,
        "missing_from_train_or_test": [],
        "min_train_obs": 50,
        "n_used": 3,
    }


def _write_synthetic_cells(root: Path, plan: dict) -> None:
    seed_index = {int(seed): idx for idx, seed in enumerate(STAGE.SEEDS)}
    config_index = {name: idx for idx, name in enumerate(STAGE.CONFIGS)}
    for cell in plan["cells"]:
        tag = cell["tag"]
        origin = cell["origin"]
        config = cell["config"]
        seed = int(cell["seed"])
        series_list = ["AAA", "BBB"] if origin == MISSING_ORIGIN else ["AAA", "BBB", "CCC"]
        rows = []
        for j, series in enumerate(series_list):
            excluded = origin == EXCLUDED_ORIGIN and series == "CCC"
            rel = (
                np.nan
                if excluded
                else 1.0
                + 0.1 * config_index[config]
                + 0.01 * ORIGINS.index(origin)
                + 0.02 * seed_index[seed]
                + 0.05 * j
            )
            rows.append(
                {
                    "series": series,
                    "origin": origin,
                    "config": config,
                    "stage": STAGE.STAGE,
                    "n": 5,
                    "mae": rel,
                    "rmse": rel,
                    "mape": rel,
                    "mae_scaled": rel,
                    "persistence_mae_scaled": 1.0,
                    "rel_mae": rel,
                    "excluded": bool(excluded),
                    "seed": seed,
                }
            )
        units = pd.DataFrame(rows)
        units_path = root / f"units_{tag}.csv"
        units.to_csv(units_path, index=False)
        forecasts_path = root / f"forecasts_{tag}.csv"
        pd.DataFrame({"ds": [origin], "yhat_0": [1.0]}).to_csv(
            forecasts_path, index=False
        )
        manifest = {
            "artifact_schema": "vangja-fixed-case-studies-1.1",
            "study": "stocks",
            "stage": STAGE.STAGE,
            "origin": origin,
            "config": config,
            "seed": seed,
            "commit": "synthetic",
            "environment": {},
            "fit_info": {},
            "aggregate": common.aggregate_rel_mae(units),
            "n_units": len(units),
            "files": {
                "forecasts": forecasts_path.name,
                "units": units_path.name,
            },
            "extra": {
                "context": STAGE.CONTEXT,
                "source_method": "nuts",
                "availability": _availability(origin),
            },
        }
        (root / f"manifest_{tag}.json").write_text(json.dumps(manifest, indent=2))


def _collect_fixture(tmp_path: Path, fixture: dict, *, collect_dirname: str = "bundle"):
    root = fixture["results_root"]
    plan = STAGE.build_plan(root)
    _write_synthetic_cells(root, plan)
    bundle = tmp_path / collect_dirname
    manifest = STAGE.collect(
        root,
        bundle,
        run_command="test-command",
        preflight_path=tmp_path / "no_preflight.json",
    )
    return root, bundle, manifest


# ---------------------------------------------------------------------------
# Plan / tag / seed enumeration
# ---------------------------------------------------------------------------


def test_plan_enumerates_288_stocks_cells_and_18_smart_home_inputs(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    root = fixture["results_root"]
    plan = STAGE.build_plan(root)
    assert plan["n_cells"] == 288
    assert plan["n_configs"] == 4
    assert plan["n_origins"] == 24
    assert plan["n_seeds"] == 3
    assert plan["configs"] == list(STAGE.CONFIGS)
    assert plan["origins"] == ORIGINS
    assert plan["seeds"] == list(STAGE.SEEDS)
    assert len(plan["cells"]) == 288
    tags = [cell["tag"] for cell in plan["cells"]]
    assert len(set(tags)) == 288
    triples = {(c["config"], c["origin"], int(c["seed"])) for c in plan["cells"]}
    assert len(triples) == 288
    assert {int(c["seed"]) for c in plan["cells"]} == set(STAGE.SEEDS)
    # target seed is FINALIST_SEEDS verbatim, source seed is source_seed_for
    for cell in plan["cells"]:
        assert int(cell["seed"]) in STAGE.SEEDS
        assert int(cell["source_seed"]) == int(runner.source_seed_for(cell["origin"]))
        assert cell["context"] == "^GSPC"
        assert cell["tag"] == f"{cell['config']}__{cell['origin']}__seed{cell['seed']}"
        assert cell["n_targets"] == 3
    # 24 expected source-cache stems with digests present
    entries = plan["source_cache"]["entries"]
    assert len(entries) == 24
    for origin, entry in entries.items():
        assert entry["stem"] == f"source__{origin}__nuts__seed{runner.source_seed_for(origin)}"
        for key in ("pkl_sha256", "json_sha256", "fit_info_sha256"):
            assert entry[key] and len(entry[key]) == 64
    # smart-home inputs: 18 finalist cells with digests
    assert plan["n_smart_home_cells"] == 18
    assert len(plan["smart_home_cells"]) == 18
    sm_keys = {
        (c["config"], c["split"], int(c["seed"])) for c in plan["smart_home_cells"]
    }
    assert len(sm_keys) == 18
    assert all(c["units_sha256"] and c["manifest_sha256"] for c in plan["smart_home_cells"])
    # deterministic --plan; writes only the plan dir, never cell artifacts
    from_plan_dir = tmp_path / "plan_out"
    first = STAGE.write_plan(from_plan_dir, results_root=root)
    second = STAGE.write_plan(from_plan_dir, results_root=root)
    assert first["plan_sha256"] == second["plan_sha256"]
    assert first["manifest_sha256"] == second["manifest_sha256"]
    assert not list(root.glob("manifest_*.json"))
    assert not list(root.glob("units_*.csv"))
    assert not list(root.glob("forecasts_*.csv"))


# ---------------------------------------------------------------------------
# Source-cache gate
# ---------------------------------------------------------------------------


def test_source_cache_gate_refuses_missing_mismatched_stray(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    cache_dir = fixture["results_root"] / "source_cache"
    expected = STAGE._confirmation_source_fit_map()
    good = STAGE._validate_source_cache(cache_dir, ORIGINS, expected)
    assert good["n_files"] == 72
    origin = ORIGINS[0]
    stem = f"source__{origin}__nuts__seed{runner.source_seed_for(origin)}"
    pkl = cache_dir / f"{stem}.pkl"
    original = pkl.read_bytes()
    pkl.unlink()
    with pytest.raises(SystemExit) as exc:
        STAGE._validate_source_cache(cache_dir, ORIGINS, expected)
    assert "incomplete" in str(exc.value) and origin in str(exc.value)
    pkl.write_bytes(original)
    info = cache_dir / f"{stem}.fit_info.json"
    info_original = info.read_bytes()
    info.write_text('{"tampered": true}')
    with pytest.raises(SystemExit) as exc:
        STAGE._validate_source_cache(cache_dir, ORIGINS, expected)
    assert "does not match" in str(exc.value) and origin in str(exc.value)
    info.write_bytes(info_original)
    stray = cache_dir / "stray.txt"
    stray.write_text("x")
    with pytest.raises(SystemExit) as exc:
        STAGE._validate_source_cache(cache_dir, ORIGINS, expected)
    assert "stray file" in str(exc.value) and "stray.txt" in str(exc.value)
    stray.unlink()
    STAGE._validate_source_cache(cache_dir, ORIGINS, expected)


def test_run_preflight_green_and_names_missing_cache(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    root = fixture["results_root"]
    out = tmp_path / "preflight.json"
    payload = STAGE.run_preflight(
        out_path=out, results_root=root, check_sealed=False
    )
    assert payload["status"] == "ok"
    assert out.exists()
    checks = payload["checks"]
    for key in (
        "design_sidecar",
        "config_sha256",
        "confirmation_origins",
        "data_tree",
        "universes",
        "source_cache_gspc",
        "smart_home_inputs",
        "disk_free",
    ):
        assert checks[key]["ok"] is True, key
    assert len(payload["source_cache_snapshot"]) == 24
    assert len(payload["smart_home_snapshot"]["finalist_cells"]) == 18
    assert payload["smart_home_snapshot"]["n_all_unit_files_verified"] == 33
    # Removing one cached triple makes preflight refuse with a named error.
    pkl = root / "source_cache" / f"source__{ORIGINS[0]}__nuts__seed{runner.source_seed_for(ORIGINS[0])}.pkl"
    original = pkl.read_bytes()
    pkl.unlink()
    with pytest.raises(SystemExit) as exc:
        STAGE.run_preflight(
            out_path=tmp_path / "bad_preflight.json",
            results_root=root,
            check_sealed=False,
        )
    assert "source_cache_gspc" in str(exc.value)
    assert ORIGINS[0] in str(exc.value)
    bad = json.loads((tmp_path / "bad_preflight.json").read_text())
    assert bad["status"] == "failed"
    pkl.write_bytes(original)


# ---------------------------------------------------------------------------
# Availability, table recomputation and bundle check
# ---------------------------------------------------------------------------


def placed_close(a, b, *, tol=1e-9):
    assert float(a) == pytest.approx(float(b), abs=tol)
    return True


def test_availability_recompute_tables_and_check_green(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    root, bundle, manifest = _collect_fixture(tmp_path, fixture)
    cells = pd.read_csv(bundle / "cells.csv")
    summary = pd.read_csv(bundle / "summary_by_config.csv")
    per_origin = pd.read_csv(bundle / "per_origin_summary.csv")
    smart = pd.read_csv(bundle / "smart_home_seed_variability.csv")
    failures = pd.read_csv(bundle / "failures.csv")
    assert list(cells.columns) == STAGE.CELLS_COLUMNS
    assert len(cells) == 288
    assert len(summary) == 12
    assert len(per_origin) == 96
    assert len(smart) == 125
    assert len(failures) == 0
    assert manifest["counts"]["cells_complete"] == 288
    assert manifest["counts"]["units_scored"] == 840
    assert manifest["counts"]["units_excluded"] == 12
    assert manifest["counts"]["units_total"] == 852
    # availability: missing ticker CCC at one origin is recorded, not an exclusion
    missing_cell = cells[
        (cells["origin"] == MISSING_ORIGIN)
        & (cells["config"] == STAGE.CONFIGS[0])
        & (cells["seed"] == STAGE.SEEDS[0])
    ].iloc[0]
    assert int(missing_cell["n_units"]) == 2
    assert int(missing_cell["n_excluded"]) == 0
    avail = manifest["availability"]
    rec = avail["per_origin"][MISSING_ORIGIN]
    assert rec["n_requested"] == 3
    assert rec["n_available_train_and_test"] == 2
    assert rec["n_missing"] == 1
    assert rec["missing_from_train_or_test"] == ["CCC"]
    assert avail["missing_distinct"] == ["CCC"]
    assert avail["confirmation_comparison"]["matched_per_origin"] is True
    excluded_cell = cells[
        (cells["origin"] == EXCLUDED_ORIGIN)
        & (cells["config"] == STAGE.CONFIGS[0])
        & (cells["seed"] == STAGE.SEEDS[0])
    ].iloc[0]
    assert int(excluded_cell["n_units"]) == 2
    assert int(excluded_cell["n_excluded"]) == 1
    # recompute one stocks cell median and one smart-home cell median directly
    plan = STAGE.build_plan(root)
    cell = plan["cells"][0]
    units = pd.read_csv(root / f"units_{cell['tag']}.csv")
    agg = common.aggregate_rel_mae(units)
    committed = cells.iloc[0]
    placed_close(committed["median_rel_mae"], agg["median"])
    assert int(committed["n_units"]) == int(agg["n_units"])
    assert int(committed["n_excluded"]) == int(agg["n_excluded"])
    # per-(config, seed) aggregate is pooled over origins, not median of cells
    cfg0 = STAGE.CONFIGS[0]
    seed0 = int(STAGE.SEEDS[0])
    cells_cfg = [c for c in plan["cells"] if c["config"] == cfg0 and int(c["seed"]) == seed0]
    pooled = pd.concat(
        [pd.read_csv(root / f"units_{c['tag']}.csv") for c in cells_cfg],
        ignore_index=True,
    )
    pooled_agg = common.aggregate_rel_mae(pooled)
    row = summary[(summary["config"] == cfg0) & (summary["seed"] == seed0)].iloc[0]
    placed_close(row["median_rel_mae"], pooled_agg["median"])
    assert int(row["n_units"]) == int(pooled_agg["n_units"])
    origin_row = per_origin[
        (per_origin["config"] == cfg0) & (per_origin["origin"] == EXCLUDED_ORIGIN)
    ].iloc[0]
    assert int(origin_row["n_units_multi_seed"]) == 2
    assert int(origin_row["n_units_excluded_any_seed"]) == 1
    placed_close(
        origin_row["median_rel_mae_range"], 0.02 * (len(STAGE.SEEDS) - 1)
    )
    assert origin_row["unit_range_max"] >= 0
    missing_row = per_origin[
        (per_origin["config"] == cfg0) & (per_origin["origin"] == MISSING_ORIGIN)
    ].iloc[0]
    assert int(missing_row["n_units_multi_seed"]) == 2
    assert int(missing_row["n_units_missing_any_seed"]) == 0
    # smart-home table shapes and recomputation from synthetic units
    assert smart["row_type"].value_counts().to_dict() == {
        "cell": 18,
        "series_seed": 72,
        "series_range": 24,
        "config_split": 6,
        "config": 2,
        "split": 3,
    }
    sm_cell = smart[
        (smart["row_type"] == "cell")
        & (smart["config"] == "main")
        & (smart["split"] == "primary")
        & (smart["seed"] == STAGE.SEEDS[0])
    ].iloc[0]
    sm_units = pd.read_csv(
        fixture["smart_root"]
        / f"units_main__primary__seed{STAGE.SEEDS[0]}.csv"
    )
    sm_agg = common.aggregate_rel_mae(sm_units)
    placed_close(sm_cell["median_rel_mae"], sm_agg["median"])
    assert int(sm_cell["n_units"]) == int(sm_agg["n_units"])
    sm_range = smart[
        (smart["row_type"] == "series_range")
        & (smart["config"] == "main")
        & (smart["split"] == "primary")
        & (smart["series"] == SMART_SERIES[0])
    ].iloc[0]
    placed_close(sm_range["range_rel_mae"], 0.001 * (len(STAGE.SEEDS) - 1))
    cfg_split = smart[
        (smart["row_type"] == "config_split")
        & (smart["config"] == "main")
        & (smart["split"] == "primary")
    ].iloc[0]
    assert int(cfg_split["cells_n"]) == 3
    # check green with results tree + smart-home tree present
    result = STAGE.check(bundle, root)
    assert result["results_tree_present"] is True
    assert result["smart_home_present"] is True
    assert result["manifest_sha256"] == STAGE._sha256(bundle / "MANIFEST.json")
    # clone-like: no results trees -> hashes/counts/fixed point still pass
    clone_bundle = tmp_path / "clone_bundle"
    shutil.copytree(bundle, clone_bundle)
    clone_result = STAGE.check(
        clone_bundle,
        tmp_path / "absent_results",
        smart_home_root=tmp_path / "absent_smart_home",
    )
    assert clone_result["results_tree_present"] is False
    assert clone_result["smart_home_present"] is False
    # a units file that silently omits a ticker without recording availability fails
    cell2 = next(
        c
        for c in plan["cells"]
        if c["origin"] == MISSING_ORIGIN
        and c["config"] == cfg0
        and int(c["seed"]) == int(STAGE.SEEDS[0])
    )
    units2 = pd.read_csv(root / f"units_{cell2['tag']}.csv")
    manifest_cell = json.loads((root / f"manifest_{cell2['tag']}.json").read_text())
    manifest_cell["extra"]["availability"]["missing_from_train_or_test"] = []
    with pytest.raises(SystemExit) as exc:
        STAGE.validate_manifest(
            manifest_cell, cell2, units2, plan["origin_targets"][cell2["origin"]]
        )
    assert cell2["tag"] in str(exc.value)
    assert "missing" in str(exc.value)


# ---------------------------------------------------------------------------
# Red-before probes and failure/retry accounting (shared fixture)
# ---------------------------------------------------------------------------


def test_red_before_probes_and_failure_retry_accounting(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    root, bundle, _ = _collect_fixture(tmp_path, fixture)
    plan = STAGE.build_plan(root)
    # 1) tampered committed summary -> check fails naming the row
    summary_path = bundle / "summary_by_config.csv"
    original_summary = summary_path.read_text()
    summary = pd.read_csv(summary_path)
    summary.loc[3, "median_rel_mae"] = float(summary.loc[3, "median_rel_mae"]) + 1.0
    summary.to_csv(summary_path, index=False)
    with pytest.raises(SystemExit) as exc:
        STAGE.check(bundle, root)
    msg = str(exc.value)
    assert "summary_by_config.csv" in msg
    assert str(summary.loc[3, "config"]) in msg and str(int(summary.loc[3, "seed"])) in msg
    summary_path.write_text(original_summary)
    # 1b) tampered README text with a re-signed SHA256SUMS -> check fails naming README line
    readme_path = bundle / "README.md"
    sums_path = bundle / "SHA256SUMS"
    original_readme = readme_path.read_text()
    original_sums = sums_path.read_text()
    tampered_readme = original_readme.replace("288 planned cells", "999 planned cells", 1)
    assert tampered_readme != original_readme
    readme_path.write_text(tampered_readme)
    tampered_sha = hashlib.sha256(readme_path.read_bytes()).hexdigest()
    new_sums = []
    for line in original_sums.splitlines():
        if line.endswith("  README.md"):
            new_sums.append(f"{tampered_sha}  README.md")
        else:
            new_sums.append(line)
    sums_path.write_text("\n".join(new_sums) + "\n")
    with pytest.raises(SystemExit) as exc:
        STAGE.check(bundle, root)
    msg = str(exc.value)
    assert "README.md line" in msg
    readme_path.write_text(original_readme)
    sums_path.write_text(original_sums)
    # 2) tampered results-tree unit file -> cells row/unit digest mismatch names row
    target = plan["cells"][5]
    units_path = root / f"units_{target['tag']}.csv"
    units_original = units_path.read_text()
    units = pd.read_csv(units_path)
    units.loc[units.index[0], "rel_mae"] = float(units.loc[units.index[0], "rel_mae"]) + 0.5
    units.to_csv(units_path, index=False)
    with pytest.raises(SystemExit) as exc:
        STAGE.check(bundle, root)
    msg = str(exc.value)
    assert "cells.csv" in msg
    assert target["origin"] in msg and target["config"] in msg
    units_path.write_text(units_original)
    # 3) seed/tag mismatch in a results-tree manifest -> check fails naming cell
    target2 = plan["cells"][9]
    manifest_path = root / f"manifest_{target2['tag']}.json"
    manifest_original = manifest_path.read_text()
    manifest_cell = json.loads(manifest_original)
    manifest_cell["seed"] = int(target2["seed"]) + 1
    manifest_path.write_text(json.dumps(manifest_cell, indent=2))
    with pytest.raises(SystemExit) as exc:
        STAGE.check(bundle, root)
    assert target2["tag"] in str(exc.value) or target2["origin"] in str(exc.value)
    manifest_path.write_text(manifest_original)
    # 4) tampered committed MANIFEST seed_cells entry -> check fails naming cell
    manifest_bundle_path = bundle / "MANIFEST.json"
    original_bundle = manifest_bundle_path.read_text()
    payload = json.loads(original_bundle)
    payload["seed_cells"][3]["seed"] = 999
    manifest_bundle_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    with pytest.raises(SystemExit) as exc:
        STAGE.check(bundle, root)
    msg = str(exc.value)
    assert "seed_cells" in msg
    assert payload["seed_cells"][3]["tag"] in msg
    manifest_bundle_path.write_text(original_bundle)
    STAGE.check(bundle, root)
    # 5) missing cell -> check and build_tables fail naming the cell
    target3 = plan["cells"][17]
    saved = {}
    for key, path in STAGE.cell_paths(root, target3["tag"]).items():
        saved[key] = path.read_text()
        path.unlink()
    with pytest.raises(SystemExit) as exc:
        STAGE.check(bundle, root)
    assert target3["tag"] in str(exc.value)
    with pytest.raises(SystemExit) as exc:
        STAGE.build_tables(root, STAGE.build_plan(root))
    assert target3["tag"] in str(exc.value)
    for key, path in STAGE.cell_paths(root, target3["tag"]).items():
        path.write_text(saved[key])
    # 6) failed cell accounting; retry completes while raw failure row is superseded
    target4 = plan["cells"][20]
    saved4 = {}
    for key, path in STAGE.cell_paths(root, target4["tag"]).items():
        saved4[key] = path.read_text()
        path.unlink()
    pd.DataFrame(
        [
            {
                "study": "stocks",
                "stage": STAGE.STAGE,
                "origin": target4["origin"],
                "config": target4["config"],
                "seed": int(target4["seed"]),
                "error": "RuntimeError",
                "message": "synthetic failure",
                "traceback": "trace",
                "at": "2026-01-01T00:00:00",
            }
        ]
    ).to_csv(root / "failures.csv", index=False)
    bundle_failed = tmp_path / "bundle_failed"
    manifest_failed = STAGE.collect(
        root,
        bundle_failed,
        run_command="test",
        preflight_path=tmp_path / "no_preflight.json",
    )
    cells_failed = pd.read_csv(bundle_failed / "cells.csv")
    row = cells_failed[
        (cells_failed["config"] == target4["config"])
        & (cells_failed["origin"] == target4["origin"])
        & (cells_failed["seed"] == int(target4["seed"]))
    ].iloc[0]
    assert row["status"] == "failed"
    assert int(row["n_failures"]) == 1
    assert int(row["n_units"]) == 0 and int(row["n_excluded"]) == 0
    assert pd.isna(row["median_rel_mae"])
    failures = pd.read_csv(bundle_failed / "failures.csv")
    assert len(failures) == 1
    assert bool(failures.iloc[0]["superseded"]) is False
    assert manifest_failed["counts"]["cells_failed"] == 1
    assert manifest_failed["counts"]["failures_rows_raw"] == 1
    per_origin = pd.read_csv(bundle_failed / "per_origin_summary.csv")
    prow = per_origin[
        (per_origin["config"] == target4["config"])
        & (per_origin["origin"] == target4["origin"])
    ].iloc[0]
    assert int(prow["n_seeds_complete"]) == 2
    assert pd.isna(prow["median_rel_mae_range"])
    assert pd.isna(prow["unit_range_median"])
    assert int(prow["n_units_failed_any_seed"]) >= 2
    for key, path in STAGE.cell_paths(root, target4["tag"]).items():
        path.write_text(saved4[key])
    bundle_retry = tmp_path / "bundle_retry"
    manifest_retry = STAGE.collect(
        root,
        bundle_retry,
        run_command="test",
        preflight_path=tmp_path / "no_preflight.json",
    )
    cells_retry = pd.read_csv(bundle_retry / "cells.csv")
    row2 = cells_retry[
        (cells_retry["config"] == target4["config"])
        & (cells_retry["origin"] == target4["origin"])
        & (cells_retry["seed"] == int(target4["seed"]))
    ].iloc[0]
    assert row2["status"] == "complete"
    assert int(row2["n_failures"]) == 0
    failures2 = pd.read_csv(bundle_retry / "failures.csv")
    assert len(failures2) == 1
    assert bool(failures2.iloc[0]["superseded"]) is True
    assert manifest_retry["counts"]["cells_failed"] == 0
    assert manifest_retry["counts"]["superseded_failure_rows"] == 1
    STAGE.check(bundle_retry, root)
