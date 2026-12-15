"""Tests for the T-031 posterior-predictive stage (10_posterior_predictive.py).

Offline, tiny synthetic fixtures under tmp_path only; no sampler or model fit.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies import common
from fixed_case_studies.stocks import runner

STAGE = importlib.import_module("fixed_case_studies.stocks.10_posterior_predictive")
ORIGINS = STAGE.frozen_origins()
STOCK_TICKERS = ["A", "AAL", "AAP", "AAA", "BBB", "CCC"]
SMART_SERIES = list(STAGE.SMART_HOME_SERIES)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    for path in (pkl, js, info):
        path.chmod(0o444)
    return {
        "stem": stem,
        "pkl": pkl,
        "json": js,
        "fit_info": info,
        "fit_info_sha256": _sha(info),
    }


def _make_smart_home(tmp_path: Path) -> dict:
    root = tmp_path / "t022_results"
    root.mkdir(parents=True, exist_ok=True)
    temp_cache = root / "temp_cache"
    temp_cache.mkdir()
    temp_names = STAGE._temp_cache_names()
    temp_files = {}
    for name in temp_names:
        path = temp_cache / name
        path.write_bytes(f"synthetic-temp-{name}".encode())
        temp_files[name] = _sha(path)
    data_dir = tmp_path / "t022_data"
    data_dir.mkdir()
    data_digests = {}
    for name in STAGE.FROZEN_T022_DATA_HASHES:
        path = data_dir / name
        path.write_text(f"synthetic-data-{name}\n")
        data_digests[name] = _sha(path)
    # 33 synthetic smart-home units + manifests matching a reproduction.csv.
    repro_rows = []
    configs = ["main", "no_transfer", "target_only", "context_group", "regularised",
               "uniform_constant_off", "shrinkage_10"]
    splits = list(STAGE.SMART_HOME_SPLITS)
    seeds_for = lambda config: list(common.FINALIST_SEEDS) if config in ("main", "no_transfer") else [42]
    for split in splits:
        for config in configs:
            for seed in seeds_for(config):
                tag = common.uncertainty_tag(config=config, origin=split, seed=int(seed))
                units = pd.DataFrame(
                    [
                        {
                            "series": s,
                            "origin": split,
                            "config": config,
                            "stage": "retrospective",
                            "n": 5,
                            "mae": 1.0,
                            "rmse": 1.0,
                            "mape": 1.0,
                            "mae_scaled": 1.0,
                            "persistence_mae_scaled": 1.0,
                            "rel_mae": 1.0,
                            "excluded": False,
                            "seed": int(seed),
                        }
                        for s in SMART_SERIES
                    ]
                )
                units_path = root / f"units_{tag}.csv"
                units.to_csv(units_path, index=False)
                manifest_path = root / f"manifest_{tag}.json"
                manifest_path.write_text(json.dumps({"tag": tag}, sort_keys=True))
                digest = _sha(units_path)
                repro_rows.append(
                    {
                        "config": config,
                        "origin": split,
                        "seed": int(seed),
                        "baseline_units_sha256": digest,
                        "run_units_sha256": digest,
                        "units_match": True,
                        "baseline_n_units": len(units),
                        "run_n_units": len(units),
                        "baseline_n_excluded": 0,
                        "run_n_excluded": 0,
                        "baseline_n_failures": 0,
                        "run_n_failures": 0,
                        "baseline_median_rel_mae": 1.0,
                        "run_median_rel_mae": 1.0,
                        "median_delta": 0.0,
                        "cells_matched": "",
                        "max_abs_median_delta": "",
                    }
                )
    assert len(repro_rows) == 33
    repro = tmp_path / "smart_home_reproduction.csv"
    pd.DataFrame(repro_rows).to_csv(repro, index=False)
    data_tree_digest = hashlib.sha256(
        "\n".join(sorted(f"{n} {d}" for n, d in data_digests.items())).encode()
    ).hexdigest()
    return {
        "root": root,
        "data_dir": data_dir,
        "repro": repro,
        "temp_digests": temp_files,
        "data_digests": data_digests,
        "data_digest": data_tree_digest,
    }


def _make_fixture(tmp_path: Path, monkeypatch) -> dict:
    origins = STAGE.frozen_origins()
    data_dir = tmp_path / "stocks_data"
    (data_dir / "universe").mkdir(parents=True)
    for origin in origins:
        pd.DataFrame({"ticker": STOCK_TICKERS}).to_csv(
            data_dir / "universe" / f"universe_{origin}.csv", index=False
        )
    results_root = tmp_path / "results" / "posterior_predictive"
    cache_dir = results_root / "source_cache"
    fit_map = []
    for origin in origins:
        info = _source_cache_files(cache_dir, origin)
        fit_map.append(
            {
                "origin": origin,
                "seed": int(runner.source_seed_for(origin)),
                "fit_info_sha256": info["fit_info_sha256"],
                "max_r_hat": 1.2,
                "min_ess_bulk": 10.0,
                "n_divergences": 0,
                "n_max_tree_depth_hits": 980,
            }
        )
    conf_dir = tmp_path / "confirmation"
    conf_dir.mkdir()
    (conf_dir / "MANIFEST.json").write_text(
        json.dumps({"source_fits": {"origins": fit_map}}, indent=2)
    )
    smart = _make_smart_home(tmp_path)
    # temp cache copy in stage results root matching synthetic T-022 originals
    temp_dir = results_root / "temp_cache"
    temp_dir.mkdir(parents=True)
    for name in STAGE._temp_cache_names():
        src = smart["root"] / "temp_cache" / name
        dst = temp_dir / name
        shutil.copyfile(src, dst)
        dst.chmod(0o444)
    monkeypatch.setattr(STAGE, "DATA_DIR", data_dir)
    monkeypatch.setattr(STAGE, "CONFIRMATION_DIR", conf_dir)
    monkeypatch.setattr(STAGE, "T022_RESULTS_DIR", smart["root"])
    monkeypatch.setattr(STAGE, "T022_DATA_DIR", smart["data_dir"])
    monkeypatch.setattr(STAGE, "SMART_HOME_REPRO_PATH", smart["repro"])
    monkeypatch.setattr(STAGE, "FROZEN_TEMP_DIGESTS", smart["temp_digests"])
    monkeypatch.setattr(STAGE, "FROZEN_T022_DATA_HASHES", smart["data_digests"])
    monkeypatch.setattr(STAGE, "FROZEN_T022_DATA_DIGEST", smart["data_digest"])
    monkeypatch.setattr(
        STAGE, "FROZEN_T022_DATA_BYTES", sum(p.stat().st_size for p in smart["data_dir"].iterdir())
    )
    fake_tree = {
        "files": STAGE.FROZEN_DATA_FILES,
        "bytes": STAGE.FROZEN_DATA_BYTES,
        "digest": STAGE.FROZEN_DATA_DIGEST,
        "digest_recipe": STAGE.FROZEN_DATA_DIGEST_RECIPE,
        "sidecar_sha256": "0" * 64,
        "sidecar_present": True,
        "sidecar_matches": True,
        "sidecar_mismatches": [],
        "writable_files": [],
        "n_writable_files": 0,
    }
    monkeypatch.setattr(STAGE, "_data_tree", lambda data_dir=None: dict(fake_tree))
    monkeypatch.setattr(STAGE, "_sealed_bundle_check", lambda: {"confirmation": {"ok": True, "checks": 1, "returncode": 0, "stderr_tail": ""}})
    monkeypatch.setattr(STAGE, "_default_artifact_dir", lambda: tmp_path / "artifacts")
    return {
        "data_dir": data_dir,
        "results_root": results_root,
        "conf_dir": conf_dir,
        "smart": smart,
        "fake_tree": fake_tree,
    }


def _write_uncertainty_and_manifest(root: Path, cell: dict, *, seed_override=None) -> None:
    tag = cell["tag"]
    seed = int(cell["target_seed"]) if seed_override is None else int(seed_override)
    paths = STAGE.cell_paths(root, tag)
    origin = cell["origin_or_split"]
    if cell["study"] == "stocks":
        series_list = ["A", "AAL", "AAP"] if seed != 43 else ["A", "AAL", "AAP", "BBB"]
    else:
        series_list = SMART_SERIES
    excluded = False
    rows = [
        {
            "series": s,
            "origin": origin,
            "config": cell["config"],
            "stage": STAGE.STAGE,
            "n": 5,
            "mae": 1.0 + j * 0.1,
            "rmse": 1.0 + j * 0.1,
            "mape": 1.0 + j * 0.1,
            "mae_scaled": 1.0 + j * 0.1,
            "persistence_mae_scaled": 1.0,
            "rel_mae": 1.0 + j * 0.1,
            "excluded": excluded,
            "seed": seed,
        }
        for j, s in enumerate(series_list)
    ]
    units = pd.DataFrame(rows)
    units.to_csv(paths["units"], index=False)
    forecasts = pd.DataFrame({"ds": ["2023-01-01"], "yhat_0": [1.0]})
    forecasts.to_csv(paths["forecasts"], index=False)
    # predictive draws payload (200, 1, 2)
    draws = np.arange(400, dtype=np.float32).reshape(200, 1, 2) / 400.0
    draw_path = paths["predictive_draws"]
    np.savez_compressed(
        draw_path,
        draws=draws,
        label=np.asarray("posterior_predictive"),
        label_description=np.asarray("Posterior predictive draws"),
        inference_method=np.asarray("advi"),
        inference_class=np.asarray("vi_meanfield"),
        distribution=np.asarray("posterior_draws_with_observation_noise"),
        draw_subsample_seed=np.asarray(seed),
        fit_seed=np.asarray(seed),
        interval_width=np.asarray(0.95),
        dof=np.asarray(-1),
        dof_basis=np.asarray(""),
        noise_source=np.asarray(""),
        includes_observation_noise=np.asarray(True),
        usable_for_interval_scores=np.asarray(True),
        n_available_draws=np.asarray(200),
        draws_subsampled=np.asarray(False),
        aligned_with_forecasts=np.asarray(True),
    )
    source_path = paths["source_posterior"]
    source_path.write_bytes(b"synthetic-source-posterior")
    errors = pd.DataFrame({"series": ["A"], "h": [1], "y": [1.0], "yhat": [1.0]})
    errors.to_csv(paths["per_horizon_errors"], index=False)
    files = {
        "source_posterior": {
            "role": "source_posterior",
            "path": source_path.name,
            "sha256": _sha(source_path),
            "bytes": source_path.stat().st_size,
            "shape": [1000],
            "draws": 1000,
            "label": "source_posterior_draws",
        },
        "predictive_draws": {
            "role": "predictive_draws",
            "path": draw_path.name,
            "sha256": _sha(draw_path),
            "bytes": draw_path.stat().st_size,
            "shape": [200, 1, 2],
            "draws": 200,
            "label": "posterior_predictive",
            "distribution": "posterior_draws_with_observation_noise",
            "inference_class": "vi_meanfield",
            "includes_observation_noise": True,
            "usable_for_interval_scores": True,
            "n_available_draws": 200,
            "draws_subsampled": False,
            "aligned_with_forecasts": True,
        },
        "per_horizon_errors": {
            "role": "per_horizon_errors",
            "path": paths["per_horizon_errors"].name,
            "sha256": _sha(paths["per_horizon_errors"]),
            "bytes": paths["per_horizon_errors"].stat().st_size,
            "shape": [1, 4],
            "draws": None,
            "label": "point_forecast",
        },
    }
    if cell["config"] in ("seasonal_reg_on", "transfer_only", "main"):
        prior_path = paths["transferred_prior"]
        prior_path.write_text(json.dumps({"label": "prior_from_idata_mvn", "joint": {"size": 1}}))
        files["transferred_prior"] = {
            "role": "transferred_prior",
            "path": prior_path.name,
            "sha256": _sha(prior_path),
            "bytes": prior_path.stat().st_size,
            "shape": [1],
            "draws": None,
            "label": "prior_from_idata_mvn",
            "joint_size": 1,
        }
    uncertainty = {
        "artifact_schema": "vangja-uncertainty-1.0",
        "protocol": "PROTOCOL.md §11",
        "study": cell["study"],
        "stage": STAGE.STAGE,
        "origin": origin,
        "config": cell["config"],
        "tag": tag,
        "inference_method": "advi",
        "inference_class": "vi_meanfield",
        "source_method": "nuts",
        "source_inference_class": "mcmc",
        "posterior_predictive_label": "posterior_predictive",
        "includes_observation_noise": True,
        "usable_for_interval_scores": True,
        "n_predictive_draws": 200,
        "warnings": [],
        "files": files,
        "gaps": (
            [{"component": "transferred_prior", "reason": "no transfer"}]
            if cell["config"] in ("no_transfer", "target_only")
            else [{"component": "inference_diagnostics", "reason": "VI"}]
        ),
    }
    availability = {
        "universe_rule": "members_at_origin",
        "n_requested": 3,
        "n_available_train_and_test": 2,
        "missing_from_train_or_test": ["CCC"],
        "min_train_obs": 50,
        "n_used": 2,
    }
    manifest = {
        "artifact_schema": "vangja-fixed-case-studies-1.1",
        "study": cell["study"],
        "stage": STAGE.STAGE,
        "origin": origin,
        "config": cell["config"],
        "seed": seed,
        "commit": "synthetic",
        "environment": {},
        "fit_info": {"method": "advi"},
        "aggregate": common.aggregate_rel_mae(units),
        "n_units": len(units),
        "files": {
            "forecasts": paths["forecasts"].name,
            "units": paths["units"].name,
        },
        "extra": {
            "context": cell["context"],
            "source_method": "nuts",
            "availability": availability,
            "contract": {"n_draws": 200, "posterior_n_chains": 1, "posterior_n_draws": 200},
        },
        "uncertainty": uncertainty,
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2))


def _write_cells(root: Path, plan: dict) -> None:
    for cell in plan["cells"]:
        _write_uncertainty_and_manifest(root, cell)


def _collect_fixture(tmp_path: Path, fixture: dict) -> tuple[Path, Path, dict]:
    root = fixture["results_root"]
    plan = STAGE.build_plan(root)
    _write_cells(root, plan)
    bundle = tmp_path / "bundle"
    manifest = STAGE.collect(root, bundle, run_command="test-command")
    return root, bundle, manifest


# ---------------------------------------------------------------------------
# Plan, categories, gates
# ---------------------------------------------------------------------------


def test_plan_enumerates_10_cells_and_is_deterministic(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    root = fixture["results_root"]
    plan = STAGE.build_plan(root)
    assert plan["n_cells"] == 10
    assert plan["n_stocks_cells"] == 4
    assert plan["n_smart_home_cells"] == 6
    assert plan["stocks_configs"] == list(STAGE.STOCKS_CONFIGS)
    assert plan["stocks_origin"] == "2023-01-01"
    assert plan["stocks_seeds"] == [42, 43, 44, 45]
    assert plan["smart_home_seed"] == 42
    tags = [c["tag"] for c in plan["cells"]]
    assert len(set(tags)) == 10
    assert all(tag.endswith("__posterior_predictive") for tag in tags)
    for cell in plan["cells"]:
        assert cell["expected_n_predictive_draws"] == 200
        assert cell["expected_label"] == "posterior_predictive"
        assert cell["expected_inference_class"] == "vi_meanfield"
        assert cell["sampling_settings"] == json.dumps(
            {**STAGE.SAMPLING_SETTINGS, "draw_subsample_seed": cell["target_seed"]},
            sort_keys=True,
            separators=(",", ":"),
        )
    stocks = [c for c in plan["cells"] if c["study"] == "stocks"]
    assert {(c["config"], c["target_seed"]) for c in stocks} == {
        ("seasonal_reg_on", 42),
        ("no_transfer", 43),
        ("transfer_only", 44),
        ("target_only", 45),
    }
    assert all(c["source_seed"] == 120042 for c in stocks)
    assert len(plan["source_cache"]["entries"]) == 24
    assert len(plan["temp_cache"]["files"]) == 6
    assert {key: len(value) for key, value in plan["categories"].items()} == {
        "1": 5,
        "2": 5,
        "3": 0,
        "4": 2,
        "5": 2,
        "6": 0,
    }
    assert plan["categories"]["4"] == [
        "seasonal_reg_on__2023-01-01__seed42__posterior_predictive",
        "main__primary__seed42__posterior_predictive",
    ]
    assert plan["categories"]["5"] == plan["categories"]["4"]
    # plan is deterministic and only writes under the plan dir
    out = tmp_path / "plan_out"
    first = STAGE.write_plan(out, results_root=root)
    second = STAGE.write_plan(out, results_root=root)
    assert first["plan_sha256"] == second["plan_sha256"]
    assert first["manifest_sha256"] == second["manifest_sha256"]
    assert not list(root.glob("manifest_*.json"))
    assert not list(root.glob("predictive_draws_*.npz"))


def test_six_category_mapping_and_verdicts(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    _root, bundle, _ = _collect_fixture(tmp_path, fixture)
    categories = pd.read_csv(bundle / "categories.csv")
    assert list(categories.columns) == STAGE.CATEGORIES_COLUMNS
    assert len(categories) == 6
    assert categories["status"].tolist() == [
        "partial", "partial", "absent", "partial", "partial", "absent"
    ]
    row1 = categories.iloc[0]
    assert "4/96" in row1["reason"] and "6/18" in row1["reason"]
    assert "identical frozen split" in row1["reason"]
    assert int(row1["n_cells"]) == 5 and pd.isna(row1["n_cases"])
    row2 = categories.iloc[1]
    assert "4/96" in row2["reason"] and "6/18" in row2["reason"]
    assert "identical frozen split" in row2["reason"]
    assert int(row2["n_cells"]) == 5 and pd.isna(row2["n_cases"])
    row3 = categories.iloc[2]
    assert "protocol amendment" in row3["reason"]
    assert int(row3["n_cells"]) == 0
    row4 = categories.iloc[3]
    for token in ("A", "AAL", "AAP", "Furnace 1 [kW]", "Furnace 2 [kW]", "illustrative"):
        assert token in row4["cells_or_cases"] + row4["reason"]
    assert int(row4["n_cells"]) == 2 and int(row4["n_cases"]) == 5
    row5 = categories.iloc[4]
    for token in ("ZBRA", "ZION", "ZTS", "Fridge [kW]", "Wine cellar [kW]", "illustrative"):
        assert token in row5["cells_or_cases"] + row5["reason"]
    assert int(row5["n_cells"]) == 2 and int(row5["n_cases"]) == 5
    row6 = categories.iloc[5]
    assert "attempted; no source posterior meets the usability gate" in row6["reason"]
    assert "covariance-preservation" in row6["reason"]
    assert int(row6["n_cells"]) == 0
    readme = (bundle / "README.md").read_text()
    for token in (
        "two reporting count columns",
        "blank for categories 1-2; 0 for absent categories 3/6",
        "identical frozen split",
        "four distinct data/config prediction sets",
        "point-forecast errors of the coarse ADVI mean",
        "not posterior-predictive scores",
        "recomputable from the machine-local results tree",
        "descriptive contrast only",
        "attempts yfinance for the 31 missing tickers",
    ):
        assert token in readme


def test_source_and_temp_cache_gates_refuse_bad_inputs(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    cache_dir = fixture["results_root"] / "source_cache"
    expected = STAGE._confirmation_source_fit_map()
    good = STAGE._validate_source_cache(cache_dir, ORIGINS, expected)
    assert good["n_files"] == 72 and good["read_only"] is True
    origin = ORIGINS[0]
    stem = f"source__{origin}__nuts__seed{runner.source_seed_for(origin)}"
    pkl = cache_dir / f"{stem}.pkl"
    original = pkl.read_bytes()
    pkl.chmod(0o644)
    pkl.unlink()
    with pytest.raises(SystemExit) as exc:
        STAGE._validate_source_cache(cache_dir, ORIGINS, expected)
    assert "incomplete" in str(exc.value) and origin in str(exc.value)
    pkl.write_bytes(original)
    pkl.chmod(0o444)
    info = cache_dir / f"{stem}.fit_info.json"
    info_original = info.read_bytes()
    info.chmod(0o644)
    info.write_text('{"tampered": true}')
    info.chmod(0o444)
    with pytest.raises(SystemExit) as exc:
        STAGE._validate_source_cache(cache_dir, ORIGINS, expected)
    assert "does not match" in str(exc.value) and origin in str(exc.value)
    info.chmod(0o644)
    info.write_bytes(info_original)
    info.chmod(0o444)
    stray = cache_dir / "stray.txt"
    stray.write_text("x")
    with pytest.raises(SystemExit) as exc:
        STAGE._validate_source_cache(cache_dir, ORIGINS, expected)
    assert "stray file" in str(exc.value) and "stray.txt" in str(exc.value)
    stray.unlink()
    pkl.chmod(0o644)
    with pytest.raises(SystemExit) as exc:
        STAGE._validate_source_cache(cache_dir, ORIGINS, expected)
    assert "writable" in str(exc.value)
    pkl.chmod(0o444)
    STAGE._validate_source_cache(cache_dir, ORIGINS, expected)
    # temp cache gate
    temp_dir = fixture["results_root"] / "temp_cache"
    good_temp = STAGE._validate_temp_cache(temp_dir)
    assert good_temp["read_only"] is True and len(good_temp["files"]) == 6
    victim = temp_dir / STAGE._temp_cache_names()[0]
    victim_original = victim.read_bytes()
    victim.chmod(0o644)
    victim.unlink()
    with pytest.raises(SystemExit) as exc:
        STAGE._validate_temp_cache(temp_dir)
    assert "incomplete" in str(exc.value)
    victim.write_bytes(victim_original)
    victim.chmod(0o444)
    temp_stray = temp_dir / "stray.json"
    temp_stray.write_text("x")
    with pytest.raises(SystemExit) as exc:
        STAGE._validate_temp_cache(temp_dir)
    assert "stray file" in str(exc.value)
    temp_stray.unlink()
    STAGE._validate_temp_cache(temp_dir)


def test_preflight_green_and_names_missing_inputs(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    root = fixture["results_root"]
    out = tmp_path / "preflight.json"
    payload = STAGE.run_preflight(out_path=out, results_root=root, check_sealed=False)
    assert payload["status"] == "ok"
    checks = payload["checks"]
    for key in (
        "design_sidecar", "config_sha256", "confirmation_origins", "data_tree",
        "universes", "source_cache_gspc", "temp_cache_boston",
        "smart_home_inputs", "disk_free",
    ):
        assert checks[key]["ok"] is True, key
    assert len(payload["source_cache_snapshot"]) == 24
    assert len(payload["temp_cache_snapshot"]) == 6
    # missing source-cache triple refused with named error
    pkl = root / "source_cache" / (
        f"source__{ORIGINS[0]}__nuts__seed{runner.source_seed_for(ORIGINS[0])}.pkl"
    )
    original = pkl.read_bytes()
    pkl.chmod(0o644)
    pkl.unlink()
    with pytest.raises(SystemExit) as exc:
        STAGE.run_preflight(out_path=tmp_path / "bad.json", results_root=root, check_sealed=False)
    assert "source_cache_gspc" in str(exc.value) and ORIGINS[0] in str(exc.value)
    pkl.write_bytes(original)
    pkl.chmod(0o444)
    bad = json.loads((tmp_path / "bad.json").read_text())
    assert bad["status"] == "failed"


# ---------------------------------------------------------------------------
# Labelling, contract and model stubs
# ---------------------------------------------------------------------------


def test_posterior_predictive_vs_map_labelling_and_inference_class(tmp_path):
    assert common.inference_class("advi") == "vi_meanfield"
    assert common.inference_class("mapx") == "map_point"
    posterior = SimpleNamespace(method="advi", trace=object())
    map_model = SimpleNamespace(method="mapx", trace=None)
    assert common.posterior_predictive_label(posterior) == "posterior_predictive"
    assert common.posterior_predictive_label(map_model) == "map_residual_heuristic"
    assert common.inference_class("svgd") == "vi_meanfield"
    assert common.inference_class("fullrank_advi") == "vi_fullrank"
    # Contract validation on a synthetic ADVI stub + payload.
    root = tmp_path / "contract"
    root.mkdir()
    tag = "seasonal_reg_on__2023-01-01__seed42__posterior_predictive"
    draw_path = root / f"predictive_draws_{tag}.npz"
    draws = np.zeros((200, 1, 2), dtype=np.float32)
    np.savez_compressed(
        draw_path,
        draws=draws,
        label=np.asarray("posterior_predictive"),
        inference_method=np.asarray("advi"),
        inference_class=np.asarray("vi_meanfield"),
        distribution=np.asarray("posterior_draws_with_observation_noise"),
        includes_observation_noise=np.asarray(True),
        usable_for_interval_scores=np.asarray(True),
        n_available_draws=np.asarray(200),
        draws_subsampled=np.asarray(False),
    )
    uncertainty = {
        "inference_method": "advi",
        "inference_class": "vi_meanfield",
        "posterior_predictive_label": "posterior_predictive",
        "includes_observation_noise": True,
        "usable_for_interval_scores": True,
        "files": {"predictive_draws": {"path": draw_path.name, "sha256": _sha(draw_path), "bytes": draw_path.stat().st_size, "shape": [200, 1, 2]}},
    }
    posterior_obj = SimpleNamespace(data_vars={"sigma": object()}, sizes={"chain": 1, "draw": 200})
    model = SimpleNamespace(method="advi", trace=SimpleNamespace(posterior=posterior_obj))
    result = STAGE._validate_uncertainty_contract(model, uncertainty, root, tag=tag, target_seed=42)
    assert result["label"] == "posterior_predictive"
    assert result["n_draws"] == 200 and result["sigma_present"] is True
    map_model = SimpleNamespace(method="mapx", trace=SimpleNamespace(posterior=posterior_obj))
    with pytest.raises(RuntimeError, match="method"):
        STAGE._validate_uncertainty_contract(map_model, uncertainty, root, tag=tag, target_seed=42)
    bad_model = SimpleNamespace(
        method="advi",
        trace=SimpleNamespace(posterior=SimpleNamespace(data_vars={}, sizes={"chain": 1, "draw": 200})),
    )
    with pytest.raises(RuntimeError, match="sigma missing"):
        STAGE._validate_uncertainty_contract(bad_model, uncertainty, root, tag=tag, target_seed=42)


# ---------------------------------------------------------------------------
# Collect / check / tamper probes / failure accounting
# ---------------------------------------------------------------------------


def test_collect_check_tables_and_clone_like(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    root, bundle, manifest = _collect_fixture(tmp_path, fixture)
    index = pd.read_csv(bundle / "index.csv")
    diag = pd.read_csv(bundle / "diagnostics.csv")
    failures = pd.read_csv(bundle / "failures.csv")
    assert list(index.columns) == STAGE.INDEX_COLUMNS
    assert len(index) == 10
    assert list(diag.columns) == STAGE.DIAGNOSTICS_COLUMNS
    assert len(diag) == 10
    assert len(failures) == 0
    assert manifest["counts"]["cells_complete"] == 10
    assert manifest["counts"]["payload_rows"] == 10
    assert manifest["counts"]["category_status_counts"] == {
        "satisfied": 0, "partial": 4, "absent": 2
    }
    assert set(index["label"]) == {"posterior_predictive"}
    assert set(index["inference_class"]) == {"vi_meanfield"}
    assert set(index["inference_method"]) == {"advi"}
    assert set(index["distribution"]) == {"posterior_draws_with_observation_noise"}
    assert (index["n_draws"] == 200).all()
    assert (index["includes_observation_noise"].astype(str) == "True").all()
    assert (index["usable_for_interval_scores"].astype(str) == "True").all()
    avail = manifest["availability"]
    assert avail["stocks_missing_distinct"] == ["CCC"]
    assert avail["stocks_per_origin"]["2023-01-01"]["n_available_train_and_test"] == 2
    # check green with results tree
    result = STAGE.check(bundle, root, check_sealed=False)
    assert result["results_tree_present"] is True
    assert result["cells_checked"] == 10
    assert result["manifest_sha256"] == _sha(bundle / "MANIFEST.json")
    # clone-like: no results tree (use a separate fixture-free bundle copy)
    clone_bundle = tmp_path / "clone_bundle"
    shutil.copytree(bundle, clone_bundle)
    clone_result = STAGE.check(clone_bundle, tmp_path / "absent_results", check_sealed=False)
    assert clone_result["results_tree_present"] is False


def test_red_before_probes_and_failure_accounting(tmp_path, monkeypatch):
    fixture = _make_fixture(tmp_path, monkeypatch)
    root, bundle, _ = _collect_fixture(tmp_path, fixture)
    plan = STAGE.build_plan(root)
    # 1) tampered committed index row with re-signed hashes -> check names row
    index_path = bundle / "index.csv"
    original_index = index_path.read_text()
    index = pd.read_csv(index_path)
    target_tag = index.iloc[0]["tag"]
    index.loc[0, "n_draws"] = 999
    index.to_csv(index_path, index=False)
    # re-sign SHA256SUMS and MANIFEST.files for index.csv so validation reaches the row
    sums_path = bundle / "SHA256SUMS"
    original_sums = sums_path.read_text()
    new_sha = _sha(index_path)
    sums = []
    for line in original_sums.splitlines():
        if line.endswith("  index.csv"):
            sums.append(f"{new_sha}  index.csv")
        else:
            sums.append(line)
    sums_path.write_text("\n".join(sums) + "\n")
    manifest_path = bundle / "MANIFEST.json"
    original_manifest_text = manifest_path.read_text()
    payload = json.loads(original_manifest_text)
    payload["files"]["index.csv"] = new_sha
    manifest_path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    # re-sign manifest in SHA256SUMS too
    manifest_sha = _sha(manifest_path)
    sums = []
    for line in sums_path.read_text().splitlines():
        if line.endswith("  MANIFEST.json"):
            sums.append(f"{manifest_sha}  MANIFEST.json")
        else:
            sums.append(line)
    sums_path.write_text("\n".join(sums) + "\n")
    with pytest.raises(SystemExit) as exc:
        STAGE.check(bundle, root, check_sealed=False)
    msg = str(exc.value)
    assert "index.csv row" in msg and target_tag in msg
    # restore
    index_path.write_text(original_index)
    manifest_path.write_text(original_manifest_text)
    sums_path.write_text(original_sums)
    STAGE.check(bundle, root, check_sealed=False)
    # 2) tampered results-tree payload -> check fails naming the cell
    target = plan["cells"][2]
    payload_path = STAGE.cell_paths(root, target["tag"])["predictive_draws"]
    original_payload = payload_path.read_bytes()
    payload_path.write_bytes(original_payload + b"tamper")
    with pytest.raises(SystemExit) as exc:
        STAGE.check(bundle, root, check_sealed=False)
    assert target["tag"] in str(exc.value)
    payload_path.write_bytes(original_payload)
    # 3) tampered results-tree manifest seed -> check fails naming cell
    manifest_cell_path = STAGE.cell_paths(root, target["tag"])["manifest"]
    original_cell_manifest = manifest_cell_path.read_text()
    cell_payload = json.loads(original_cell_manifest)
    cell_payload["seed"] = int(target["target_seed"]) + 1
    manifest_cell_path.write_text(json.dumps(cell_payload, indent=2))
    with pytest.raises(SystemExit) as exc:
        STAGE.check(bundle, root, check_sealed=False)
    assert target["tag"] in str(exc.value)
    manifest_cell_path.write_text(original_cell_manifest)
    # 4) missing cell -> collect and check fail naming it
    missing = plan["cells"][5]
    saved = {}
    for key, path in STAGE.cell_paths(root, missing["tag"]).items():
        if path.exists():
            saved[key] = path.read_bytes()
            path.unlink()
    with pytest.raises(SystemExit) as exc:
        STAGE.check(bundle, root, check_sealed=False)
    assert missing["tag"] in str(exc.value)
    with pytest.raises(SystemExit) as exc:
        STAGE.collect(root, tmp_path / "bad_bundle")
    assert missing["tag"] in str(exc.value)
    # 5) failed cell with a failure row: collect refuses naming it; after retry row is superseded
    failures_path = root / "failures.csv"
    row = {
        "study": missing["study"],
        "stage": STAGE.STAGE,
        "origin": missing["origin_or_split"],
        "config": missing["config"],
        "seed": missing["target_seed"],
        "error": "RuntimeError",
        "message": "synthetic failure",
        "traceback": "trace",
        "at": "2026-01-01T00:00:00",
    }
    pd.DataFrame([row]).to_csv(failures_path, index=False)
    with pytest.raises(SystemExit) as exc:
        STAGE.collect(root, tmp_path / "failed_bundle")
    assert missing["tag"] in str(exc.value)
    for key, path in STAGE.cell_paths(root, missing["tag"]).items():
        if key in saved:
            path.write_bytes(saved[key])
    retry_bundle = tmp_path / "retry_bundle"
    manifest_retry = STAGE.collect(root, retry_bundle)
    failures = pd.read_csv(retry_bundle / "failures.csv")
    assert len(failures) == 1
    assert str(failures.iloc[0]["superseded"]).lower() == "true"
    assert manifest_retry["counts"]["superseded_failure_rows"] == 1
    STAGE.check(retry_bundle, root, check_sealed=False)
