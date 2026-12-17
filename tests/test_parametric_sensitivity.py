"""Tests for the T-036 parametric-transfer sensitivity stage (15_parametric_sensitivity.py).

Offline, deterministic, tmp_path-only for writes; no model/ADVI/MAP/NUTS fit,
no network, no results-tree write.  A tiny synthetic retained-source panel
mirrors the frozen census (24 stock origins x 4 config copies, 48 transferred
priors; 3 smart-home split labels x 3 seeds x 2 configs collapsing to 2 draw
sets, 9 transferred priors; 332 declared scalar rows) using small files.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import importlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

STAGE = importlib.import_module("fixed_case_studies.stocks.15_parametric_sensitivity")
BUNDLE = REPO_ROOT / "fixed_case_studies" / "parametric_sensitivity"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sys_exit_message(fn, *args, **kwargs) -> str:
    with pytest.raises(SystemExit) as exc:
        fn(*args, **kwargs)
    return str(exc.value)


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(col, "") for col in columns])


def _digest_joint(joint: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(joint, dtype=np.float64).tobytes()
    ).hexdigest()


def _write_nc(path: Path, arrays: dict[str, np.ndarray]) -> None:
    import xarray as xr

    data_vars = {}
    coords = {}
    n_chains, n_draws = next(iter(arrays.values())).shape[:2]
    coords["chain"] = list(range(n_chains))
    coords["draw"] = list(range(n_draws))
    for name, arr in arrays.items():
        extra_shape = arr.shape[2:]
        dims = ["chain", "draw"]
        for i, size in enumerate(extra_shape):
            dim_name = f"{name}_dim_{i}"
            dims.append(dim_name)
            coords[dim_name] = list(range(size))
        data_vars[name] = (dims, arr)
    ds = xr.Dataset(data_vars, coords=coords)
    dt = xr.DataTree.from_dict({"posterior": ds})
    dt.to_netcdf(path)
    dt.close()


def _to_joint(arrays: dict[str, np.ndarray], declared: list[str]) -> np.ndarray:
    blocks = []
    for var in declared:
        arr = arrays[var]
        blocks.append(arr.reshape(-1, arr.shape[2] if arr.ndim == 3 else 1))
    return np.concatenate(blocks, axis=1)


def _make_transferred_prior(
    path: Path, declared: list[tuple[str, int]], n_draws: int, digest: str
) -> None:
    variables = {}
    for name, size in declared:
        variables[name] = {
            "shape": [] if size == 1 else [size],
            "size": size,
            "mean": [0.0] * size,
            "sd": [1.0] * size,
        }
    payload = {
        "artifact_schema": "vangja-transferred-prior-1.0",
        "declared": [name for name, _ in declared],
        "dropped": [],
        "n_draws": n_draws,
        "n_source_draws": n_draws,
        "variables": variables,
        "source_draws_sha256": digest,
        "finite": True,
        "fit_mapping_matches": True,
    }
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _index_row(role: str, path: str, sha: str, size: int, *, draws="", shape="", origin="", config="", target_seed="", source_seed="", source_draws_sha=""):
    return {
        "tag": f"{config}__{origin}__seed{target_seed}",
        "origin": origin,
        "config": config,
        "target_seed": target_seed,
        "source_seed": source_seed,
        "role": role,
        "label": "mcmc" if role in ("source_posterior", "transferred_prior") else "map_point",
        "inference_class": "source_posterior_draws" if role == "source_posterior" else "prior_from_idata_mvn" if role == "transferred_prior" else "map_point",
        "path": path,
        "sha256": sha,
        "bytes": str(size),
        "shape": shape,
        "draws": str(draws),
        "source_draws_sha256": source_draws_sha,
    }


@pytest.fixture(scope="module")
def synthetic_panel(tmp_path_factory):
    root = tmp_path_factory.mktemp("t036_synthetic")
    import pandas as pd

    origins = pd.date_range("2023-01-01", periods=24, freq="MS").strftime("%Y-%m-%d").tolist()

    protocol_dir = root / "protocol"
    protocol_dir.mkdir()
    origins_csv = protocol_dir / "CONFIRMATION_ORIGINS.csv"
    _write_csv(
        origins_csv,
        ["origin", "horizon_days", "window_days", "universe_rule", "min_train_obs", "context"],
        [
            {
                "origin": o,
                "horizon_days": 365,
                "window_days": 91,
                "universe_rule": "members_at_origin",
                "min_train_obs": 50,
                "context": "^GSPC",
            }
            for o in origins
        ],
    )
    (protocol_dir / "CONFIRMATION_ORIGINS.sha256").write_text(
        f"{_sha(origins_csv)}  CONFIRMATION_ORIGINS.csv\n", encoding="utf-8"
    )

    stocks_root = root / "stocks_results"
    stocks_root.mkdir()
    s11_dir = root / "section11"
    s11_dir.mkdir()
    stock_configs = ["seasonal_reg_on", "no_transfer", "transfer_only", "target_only"]
    stock_tp_configs = ["seasonal_reg_on", "transfer_only"]
    stock_index_rows = []
    rng = np.random.default_rng(2026036)
    for oi, origin in enumerate(origins):
        slope = rng.normal(size=(2, 500))
        beta = rng.normal(size=(2, 500, 12))
        arrays = {"lt_0 - slope": slope, "fs_0 - beta": beta}
        joint = _to_joint(arrays, ["lt_0 - slope", "fs_0 - beta"])
        digest = _digest_joint(joint)
        unique_name = f"source_posterior_seasonal_reg_on__{origin}__seed{42 + oi * 100}.nc"
        unique_path = stocks_root / unique_name
        _write_nc(unique_path, arrays)
        source_sha = _sha(unique_path)
        source_bytes = unique_path.stat().st_size
        for ci, config in enumerate(stock_configs):
            tag_seed = 42 + oi * 100 + ci
            fname = f"source_posterior_{config}__{origin}__seed{tag_seed}.nc"
            target = stocks_root / fname
            if target != unique_path:
                shutil.copyfile(unique_path, target)
            stock_index_rows.append(
                _index_row(
                    "source_posterior",
                    fname,
                    source_sha,
                    source_bytes,
                    draws=1000,
                    shape="[1000]",
                    origin=origin,
                    config=config,
                    target_seed=tag_seed,
                    source_seed=120042 + oi,
                )
            )
        for ci, config in enumerate(stock_tp_configs):
            tag_seed = 42 + oi * 100 + ci
            fname = f"transferred_prior_{config}__{origin}__seed{tag_seed}.json"
            path = stocks_root / fname
            _make_transferred_prior(
                path,
                [("lt_0 - slope", 1), ("fs_0 - beta", 12)],
                1000,
                digest,
            )
            stock_index_rows.append(
                _index_row(
                    "transferred_prior",
                    fname,
                    _sha(path),
                    path.stat().st_size,
                    draws=1000,
                    shape="[13]",
                    origin=origin,
                    config=config,
                    target_seed=tag_seed,
                    source_seed=120042 + oi,
                    source_draws_sha=digest,
                )
            )
        for ci, config in enumerate(stock_configs):
            tag_seed = 42 + oi * 100 + ci
            stock_index_rows.append(
                _index_row(
                    "per_horizon_errors",
                    f"per_horizon_errors_{config}__{origin}__seed{tag_seed}.csv",
                    "",
                    0,
                    shape="[118000,11]",
                    origin=origin,
                    config=config,
                    target_seed=tag_seed,
                    source_seed=120042 + oi,
                )
            )
            stock_index_rows.append(
                _index_row(
                    "predictive_draws",
                    f"predictive_draws_{config}__{origin}__seed{tag_seed}.npz",
                    "",
                    0,
                    draws=200,
                    shape="[200,472,365]",
                    origin=origin,
                    config=config,
                    target_seed=tag_seed,
                    source_seed=120042 + oi,
                )
            )
    index_cols = [
        "tag", "origin", "config", "target_seed", "source_seed", "role", "label",
        "inference_class", "path", "sha256", "bytes", "shape", "draws",
        "source_draws_sha256",
    ]
    _write_csv(s11_dir / "index.csv", index_cols, stock_index_rows)
    diag_rows = []
    for oi, origin in enumerate(origins):
        diag_rows.append(
            {
                "origin": origin,
                "source_seed": 120042 + oi,
                "source_method": "nuts",
                "n_chains": 2,
                "n_draws_per_chain": 500,
                "n_draws": 1000,
                "n_params": 46,
                "max_r_hat": 1.25,
                "min_ess_bulk": 10.0,
                "min_ess_tail": 20.0,
                "min_bfmi": 1.0,
                "n_divergences": 0,
                "n_max_tree_depth_hits": 900,
                "target_accept": 0.9,
                "fit_info_sha256": "",
                "mixing_note": "under-mixed synthetic fixture",
            }
        )
    _write_csv(
        s11_dir / "diagnostics.csv",
        [
            "origin", "source_seed", "source_method", "n_chains", "n_draws_per_chain",
            "n_draws", "n_params", "max_r_hat", "min_ess_bulk", "min_ess_tail",
            "min_bfmi", "n_divergences", "n_max_tree_depth_hits", "target_accept",
            "fit_info_sha256", "mixing_note",
        ],
        diag_rows,
    )

    smart_root = root / "smart_home_results"
    smart_root.mkdir()
    sh_dir = root / "section11_smart_home"
    sh_dir.mkdir()
    smart_labels = ["primary", "origin_apr", "origin_jul"]
    seeds = [42, 20240816, 7]
    configs = ["main", "no_transfer"]
    rng_smart = np.random.default_rng(2026037)
    shared_arrays = {"fs_0 - beta": rng_smart.normal(size=(2, 1000, 10))}
    jul_arrays = {"fs_0 - beta": rng_smart.normal(size=(2, 1000, 10))}
    shared_joint = _to_joint(shared_arrays, ["fs_0 - beta"])
    jul_joint = _to_joint(jul_arrays, ["fs_0 - beta"])
    digests = {
        "primary": _digest_joint(shared_joint),
        "origin_apr": _digest_joint(shared_joint),
        "origin_jul": _digest_joint(jul_joint),
    }
    smart_index_rows = []
    for label in smart_labels:
        arrays = jul_arrays if label == "origin_jul" else shared_arrays
        digest = digests[label]
        unique_name = f"source_posterior_main__{label}__seed42.nc"
        unique_path = smart_root / unique_name
        _write_nc(unique_path, arrays)
        source_sha = _sha(unique_path)
        source_bytes = unique_path.stat().st_size
        for ti, seed in enumerate(seeds):
            for ci, config in enumerate(configs):
                fname = f"source_posterior_{config}__{label}__seed{seed}.nc"
                target = smart_root / fname
                if target != unique_path:
                    shutil.copyfile(unique_path, target)
                smart_index_rows.append(
                    _index_row(
                        "source_posterior",
                        fname,
                        source_sha,
                        source_bytes,
                        draws=2000,
                        shape="[2000]",
                        origin=label,
                        config=config,
                        target_seed=seed,
                        source_seed=42,
                    )
                )
        for ti, seed in enumerate(seeds):
            fname = f"transferred_prior_main__{label}__seed{seed}.json"
            path = smart_root / fname
            _make_transferred_prior(path, [("fs_0 - beta", 10)], 2000, digest)
            smart_index_rows.append(
                _index_row(
                    "transferred_prior",
                    fname,
                    _sha(path),
                    path.stat().st_size,
                    draws=2000,
                    shape="[10]",
                    origin=label,
                    config="main",
                    target_seed=seed,
                    source_seed=42,
                    source_draws_sha=digest,
                )
            )
        for ti, seed in enumerate(seeds):
            for config in configs:
                smart_index_rows.append(
                    _index_row(
                        "per_horizon_errors",
                        f"per_horizon_errors_{config}__{label}__seed{seed}.csv",
                        "",
                        0,
                        shape="[1040,11]",
                        origin=label,
                        config=config,
                        target_seed=seed,
                        source_seed=42,
                    )
                )
                smart_index_rows.append(
                    _index_row(
                        "predictive_draws",
                        f"predictive_draws_{config}__{label}__seed{seed}.npz",
                        "",
                        0,
                        draws=200,
                        shape="[200,4,260]",
                        origin=label,
                        config=config,
                        target_seed=seed,
                        source_seed=42,
                    )
                )
    _write_csv(sh_dir / "index.csv", index_cols, smart_index_rows)
    shared_diag = {
        "origin": "origin_apr",
        "source_seed": 42,
        "source_method": "nuts",
        "n_chains": 2,
        "n_draws_per_chain": 1000,
        "n_draws": 2000,
        "n_params": 12,
        "max_r_hat": 1.0044,
        "min_ess_bulk": 3855.17,
        "min_ess_tail": 1410.70,
        "min_bfmi": 1.1047,
        "n_divergences": 0,
        "n_max_tree_depth_hits": 0,
        "target_accept": "",
        "fit_info_sha256": "",
        "mixing_note": "well mixed synthetic fixture",
    }
    jul_diag = {
        **shared_diag,
        "origin": "origin_jul",
        "max_r_hat": 1.0054,
        "min_ess_bulk": 3801.25,
        "min_ess_tail": 1464.17,
    }
    primary_diag = {**shared_diag, "origin": "primary"}
    _write_csv(
        sh_dir / "diagnostics.csv",
        [
            "origin", "source_seed", "source_method", "n_chains", "n_draws_per_chain",
            "n_draws", "n_params", "max_r_hat", "min_ess_bulk", "min_ess_tail",
            "min_bfmi", "n_divergences", "n_max_tree_depth_hits", "target_accept",
            "fit_info_sha256", "mixing_note",
        ],
        [shared_diag, jul_diag, primary_diag],
    )
    return {
        "root": root,
        "origins": origins,
        "protocol_dir": protocol_dir,
        "section11_dir": s11_dir,
        "section11_smart_home_dir": sh_dir,
        "stocks_results_root": stocks_root,
        "smart_home_results_root": smart_root,
    }


@pytest.fixture(scope="module")
def loaded_panel(synthetic_panel):
    return STAGE._load_panel(**_panel_kwargs(synthetic_panel))


def _panel_kwargs(panel: dict) -> dict:
    return {
        "verify_frozen": False,
        "protocol_dir": panel["protocol_dir"],
        "section11_dir": panel["section11_dir"],
        "section11_smart_home_dir": panel["section11_smart_home_dir"],
        "stocks_results_root": panel["stocks_results_root"],
        "smart_home_results_root": panel["smart_home_results_root"],
    }


def _collect_kwargs(panel: dict, artifact_dir: Path) -> dict:
    return {
        **_panel_kwargs(panel),
        "artifact_dir": artifact_dir,
    }


def _snapshot_tree(root: Path) -> dict:
    return {
        p.relative_to(root).as_posix(): (_sha(p), p.stat().st_size)
        for p in sorted(Path(root).rglob("*"))
        if p.is_file()
    }


@pytest.fixture(scope="module")
def built_bundle(synthetic_panel, loaded_panel, tmp_path_factory):
    base = tmp_path_factory.mktemp("t036_built")
    bundle = base / "bundle"
    art = base / "artifacts"
    result = STAGE.collect(
        bundle_dir=bundle,
        panel=loaded_panel,
        **_collect_kwargs(synthetic_panel, art),
    )
    return {"bundle": bundle, "artifacts": art, "result": result, "base": base}


def _copy_bundle(built, tmp_path: Path) -> Path:
    dest = tmp_path / "bundle"
    shutil.copytree(built["bundle"], dest)
    return dest


def _rehash_manifest_and_sums(bundle: Path) -> None:
    manifest_path = bundle / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in manifest["files"]:
        manifest["files"][name] = _sha(bundle / name)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sums = []
    for path in sorted(bundle.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            sums.append(f"{_sha(path)}  {path.name}")
    (bundle / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def test_plan_enumerates_26_sources_332_scalars_and_computes_no_statistic(
    synthetic_panel, loaded_panel, tmp_path, monkeypatch
):
    calls = []

    def _boom(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("--plan must not compute a shape statistic")

    monkeypatch.setattr(STAGE, "shape_statistics", _boom)
    dir1 = tmp_path / "plan1"
    dir2 = tmp_path / "plan2"
    r1 = STAGE.write_plan(dir1, panel=loaded_panel, **_panel_kwargs(synthetic_panel))
    r2 = STAGE.write_plan(dir2, panel=loaded_panel, **_panel_kwargs(synthetic_panel))
    assert calls == []
    assert dir1.joinpath("plan.json").read_bytes() == dir2.joinpath("plan.json").read_bytes()
    assert (dir1 / "plan_manifest.json").read_bytes() == (
        dir2 / "plan_manifest.json"
    ).read_bytes()
    plan = json.loads((dir1 / "plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((dir1 / "plan_manifest.json").read_text(encoding="utf-8"))
    assert plan["no_statistic_computed"] is True
    assert manifest["no_statistic_computed"] is True
    assert len(plan["sources"]) == 26
    assert len(plan["scalar_ids"]) == 332
    assert len(set(plan["scalar_ids"])) == 332
    assert plan["expected"]["source_draw_sets"] == 26
    assert plan["expected"]["stock_sources"] == 24
    assert plan["expected"]["smart_home_sources"] == 2
    assert plan["expected"]["scalar_rows"] == 332
    ids = {s["source_id"] for s in plan["sources"]}
    assert "smart_home::origin_apr+primary" in ids
    assert "smart_home::origin_jul" in ids
    assert sum(1 for s in plan["sources"] if s["study"] == "stocks") == 24
    assert plan["thresholds"]["skewness_abs"] == 1.0
    assert plan["thresholds"]["bimodality_coefficient"] == 5.0 / 9.0
    assert plan["thresholds"]["bimodality_fraction"] == "5/9"
    assert "source_draws_sha256" in plan["inputs"]["retained_sources"]
    assert len(plan["inputs"]["retained_sources"]["source_draws_sha256"]) == 26
    assert len(plan["inputs"]["retained_sources"]["source_posterior"]) == 114
    assert len(plan["inputs"]["retained_sources"]["transferred_prior"]) == 57
    assert manifest["plan_sha256"] == _sha(dir1 / "plan.json")
    assert r1["plan_sha256"] == r2["plan_sha256"]
    # No shape statistic keys planned in source/scalar enumeration.
    def _keys(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k
                yield from _keys(v)
        elif isinstance(node, list):
            for v in node:
                yield from _keys(v)

    prohibited = {
        "mean", "sd", "skewness", "abs_skewness", "excess_kurtosis",
        "bimodality_coefficient", "strong_skew", "bimodal", "flagged",
    }
    assert prohibited.isdisjoint(set(_keys(plan["sources"])))


def test_preflight_rejects_wrong_frozen_inputs_and_design(synthetic_panel, tmp_path):
    # Wrong stocks config.
    bad_cfg = tmp_path / "bad_config.py"
    bad_cfg.write_text("# tampered\n", encoding="utf-8")
    msg = _sys_exit_message(
        STAGE.run_preflight,
        artifact_dir=tmp_path / "art1",
        write=True,
        verify_frozen=True,
        config_path=bad_cfg,
    )
    assert "stocks/config.py" in msg

    # Wrong DESIGN.md digest.
    bad_design = tmp_path / "DESIGN.md"
    bad_design.write_text("tampered design\n", encoding="utf-8")
    bad_sidecar = tmp_path / "DESIGN.sha256"
    bad_sidecar.write_text(f"{_sha(bad_design)}  DESIGN.md\n", encoding="utf-8")
    msg = _sys_exit_message(
        STAGE.run_preflight,
        artifact_dir=tmp_path / "art2",
        write=True,
        verify_frozen=True,
        design_path=bad_design,
        design_sidecar=bad_sidecar,
    )
    assert "DESIGN.md" in msg

    # Wrong confirmation manifest.
    bad_conf = tmp_path / "bad_conf"
    bad_conf.mkdir()
    (bad_conf / "MANIFEST.json").write_text("{}", encoding="utf-8")
    msg = _sys_exit_message(
        STAGE.run_preflight,
        artifact_dir=tmp_path / "art3",
        write=True,
        verify_frozen=True,
        confirmation_dir=bad_conf,
    )
    assert "confirmation/MANIFEST.json" in msg

    # Wrong section11 / section11_smart_home manifest, index, diagnostics.
    for name, key, target in (
        ("section11", "manifest", "MANIFEST.json"),
        ("section11", "index", "index.csv"),
        ("section11", "diag", "diagnostics.csv"),
        ("section11_smart_home", "manifest", "MANIFEST.json"),
        ("section11_smart_home", "index", "index.csv"),
        ("section11_smart_home", "diag", "diagnostics.csv"),
    ):
        tmp_dir = tmp_path / f"bad_{name}_{key}"
        shutil.copytree(
            STAGE.SECTION11_DIR if name == "section11" else STAGE.SECTION11_SMART_HOME_DIR,
            tmp_dir,
        )
        (tmp_dir / target).write_text("tampered\n", encoding="utf-8")
        kwargs = {
            "artifact_dir": tmp_path / f"art_{name}_{key}",
            "write": True,
            "verify_frozen": True,
        }
        if name == "section11":
            kwargs["section11_dir"] = tmp_dir
        else:
            kwargs["section11_smart_home_dir"] = tmp_dir
        msg = _sys_exit_message(STAGE.run_preflight, **kwargs)
        assert name in msg or target in msg


def test_preflight_rejects_bad_sealed_bundle_sha(tmp_path, monkeypatch):
    bad_bundle = tmp_path / "bad_negative_control"
    bad_bundle.mkdir()
    (bad_bundle / "file.txt").write_text("data\n", encoding="utf-8")
    (bad_bundle / "SHA256SUMS").write_text(
        f"{'0' * 64}  file.txt\n", encoding="utf-8"
    )
    monkeypatch.setattr(STAGE, "SEALED_BUNDLE_NAMES", ("negative_control",))
    msg = _sys_exit_message(
        STAGE.run_preflight,
        artifact_dir=tmp_path / "art",
        write=True,
        verify_frozen=True,
        sealed_bundle_dirs={"negative_control": bad_bundle},
    )
    assert "negative_control" in msg

    missing_sums = tmp_path / "missing_sums"
    missing_sums.mkdir()
    msg = _sys_exit_message(
        STAGE.run_preflight,
        artifact_dir=tmp_path / "art2",
        write=True,
        verify_frozen=True,
        sealed_bundle_dirs={"negative_control": missing_sums},
    )
    assert "missing SHA256SUMS" in msg


@pytest.mark.parametrize("kind", ["missing_stock", "missing_temp", "stray_source"])
def test_source_file_gate_refuses_bad_files_before_compute(
    synthetic_panel, tmp_path, monkeypatch, kind
):
    stocks_root = tmp_path / "stocks"
    smart_root = tmp_path / "smart"
    shutil.copytree(synthetic_panel["stocks_results_root"], stocks_root)
    shutil.copytree(synthetic_panel["smart_home_results_root"], smart_root)
    if kind == "missing_stock":
        victim = min(stocks_root.glob("source_posterior_*.nc"))
        victim.unlink()
        expected_name = victim.name
    elif kind == "missing_temp":
        victim = min(smart_root.glob("source_posterior_*.nc"))
        victim.unlink()
        expected_name = victim.name
    else:
        stray = stocks_root / "source_posterior_stray__2023-01-01__seed0.nc"
        stray.write_text("stray", encoding="utf-8")
        expected_name = stray.name
    calls = []

    def _boom(*args, **kwargs):
        calls.append(1)
        raise AssertionError("shape statistic must not be computed on bad input")

    monkeypatch.setattr(STAGE, "shape_statistics", _boom)
    kwargs = {
        **_collect_kwargs(synthetic_panel, tmp_path / "art"),
        "stocks_results_root": stocks_root,
        "smart_home_results_root": smart_root,
    }
    bundle = tmp_path / "bundle"
    msg = _sys_exit_message(STAGE.collect, bundle_dir=bundle, **kwargs)
    assert calls == []
    assert expected_name in msg or "stray source_posterior" in msg
    assert not bundle.exists()


def test_preflight_rejects_low_disk(
    synthetic_panel, loaded_panel, tmp_path, monkeypatch
):
    monkeypatch.setattr(STAGE, "_load_panel", lambda **kwargs: loaded_panel)

    class _Usage:
        total = 10**12
        used = 10**12 - 100
        free = 100

    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage())
    msg = _sys_exit_message(
        STAGE.run_preflight,
        artifact_dir=tmp_path / "art",
        write=True,
        **_panel_kwargs(synthetic_panel),
    )
    assert "disk free" in msg


def test_shape_statistics_exact_formulas_and_guards():
    # Symmetric unimodal spike.
    sym = STAGE.shape_statistics([-1.0, 0.0, 0.0, 0.0, 1.0])
    assert sym["n"] == 5
    assert sym["mean"] == 0.0
    assert sym["sd"] == pytest.approx(0.7071067811865476)
    assert sym["skewness"] == pytest.approx(0.0, abs=1e-12)
    assert sym["excess_kurtosis"] == pytest.approx(2.0)
    assert sym["bimodality_coefficient"] == pytest.approx(0.2)
    assert STAGE._shape_flags(sym) == {
        "abs_skewness": 0.0,
        "strong_skew": False,
        "bimodal": False,
        "flagged": False,
    }

    # Strongly right-skewed deterministic sample; check formula independently.
    skewed = np.array([0.0] * 49 + [10.0])
    n = skewed.size
    mean = skewed.mean()
    centered = skewed - mean
    m2 = np.mean(centered**2)
    m3 = np.mean(centered**3)
    m4 = np.mean(centered**4)
    g1_expected = np.sqrt(n * (n - 1)) / (n - 2) * m3 / (m2**1.5)
    g2_expected = ((n - 1) / ((n - 2) * (n - 3))) * (
        (n + 1) * (m4 / (m2**2) - 3.0) + 6.0
    )
    bc_expected = (g1_expected**2 + 1.0) / (g2_expected + 3.0)
    res = STAGE.shape_statistics(skewed)
    assert res["mean"] == pytest.approx(float(mean))
    assert res["sd"] == pytest.approx(float(np.std(skewed, ddof=1)))
    assert res["skewness"] == pytest.approx(float(g1_expected), rel=1e-12)
    assert res["excess_kurtosis"] == pytest.approx(float(g2_expected), rel=1e-12)
    assert res["bimodality_coefficient"] == pytest.approx(float(bc_expected), rel=1e-12)
    flags = STAGE._shape_flags(res)
    assert flags["strong_skew"] is True
    assert flags["flagged"] is True

    # Two-point bimodal sample: BC >= 5/9; g1 = 0.
    bimodal = np.concatenate([np.full(50, -5.0), np.full(50, 5.0)])
    b = STAGE.shape_statistics(bimodal)
    assert b["skewness"] == pytest.approx(0.0, abs=1e-12)
    assert b["excess_kurtosis"] == pytest.approx(-2.041237113402062, rel=1e-10)
    assert b["bimodality_coefficient"] == pytest.approx(1.0430107526881724, rel=1e-10)
    bf = STAGE._shape_flags(b)
    assert bf["bimodal"] is True and bf["flagged"] is True

    # Unimodal normal-like sample unflagged.
    normal = np.random.default_rng(7).normal(size=500)
    nres = STAGE.shape_statistics(normal)
    nf = STAGE._shape_flags(nres)
    assert nf["flagged"] is False

    # Zero-variance guard.
    zero = STAGE.shape_statistics(np.ones(10))
    assert zero["skewness"] is None and zero["excess_kurtosis"] is None
    assert zero["bimodality_coefficient"] is None
    assert zero["skew_reason"] == "zero_variance"
    assert zero["bc_reason"] == "zero_variance"
    assert STAGE._shape_flags(zero)["flagged"] is False

    # Small-n guards.
    n2 = STAGE.shape_statistics([0.0, 1.0])
    assert n2["skewness"] is None and n2["skew_reason"] == "insufficient_n"
    assert n2["bimodality_coefficient"] is None and n2["bc_reason"] == "insufficient_n"
    n3 = STAGE.shape_statistics([-1.0, 0.0, 1.0])
    assert n3["skewness"] == pytest.approx(0.0)
    assert n3["excess_kurtosis"] is None
    assert n3["bimodality_coefficient"] is None
    assert n3["bc_reason"] == "insufficient_n"

    # Non-positive kurtosis denominator guard.
    two_point = STAGE.shape_statistics([0.0, 0.0, 1.0, 1.0])
    assert two_point["excess_kurtosis"] == pytest.approx(-6.0)
    assert two_point["bimodality_coefficient"] is None
    assert two_point["bc_reason"] == "nonpositive_denominator"

    # Non-finite guard.
    nonfinite = STAGE.shape_statistics([1.0, np.nan, 2.0, 3.0])
    assert nonfinite["skewness"] is None
    assert nonfinite["skew_reason"] == "nonfinite"
    assert STAGE._shape_flags(nonfinite)["flagged"] is False


def _scalar_row(
    source_id: str,
    *,
    study: str = "smart_home",
    variable: str = "fs_0 - beta",
    scalar_index: int = 0,
    skewness=0.0,
    bc=0.33,
    eligible=True,
    descriptive=False,
    flagged=False,
):
    abs_skew = abs(skewness) if skewness is not None else None
    return {
        "source_id": source_id,
        "study": study,
        "labels": source_id.split("::")[-1],
        "variable": variable,
        "scalar_index": scalar_index,
        "n": 2000,
        "mean": 0.0,
        "sd": 1.0,
        "skewness": skewness,
        "abs_skewness": abs_skew,
        "excess_kurtosis": 0.0,
        "bimodality_coefficient": bc,
        "skewness_threshold": STAGE.SKEWNESS_THRESHOLD,
        "bimodality_threshold": STAGE.BIMODALITY_THRESHOLD,
        "strong_skew": bool(abs_skew is not None and abs_skew >= STAGE.SKEWNESS_THRESHOLD),
        "bimodal": bool(bc is not None and bc >= STAGE.BIMODALITY_THRESHOLD),
        "flagged": flagged,
        "skew_reason": "",
        "kurtosis_reason": "",
        "bc_reason": "",
        "source_usable": eligible,
        "evidence_eligible": eligible,
        "descriptive_only": descriptive,
    }


def _source_meta(source_id, *, study="smart_home", eligible=True, descriptive=False):
    return {
        "source_id": source_id,
        "study": study,
        "labels": source_id.split("::")[-1],
        "source_usable": eligible,
        "evidence_eligible": eligible,
        "descriptive_only": descriptive,
    }


def test_decision_rule_maps_synthetic_evidence_mechanically():
    # Not required: usable source unflagged; a descriptive-only source flag is
    # reported but must NOT trigger.
    src_not = [
        _source_meta("smart_home::origin_apr+primary", eligible=True),
        _source_meta("smart_home::origin_jul", eligible=True),
        _source_meta("stocks::2023-01-01", study="stocks", eligible=False, descriptive=True),
    ]
    rows_not = [
        _scalar_row("smart_home::origin_apr+primary", scalar_index=0, skewness=0.2, bc=0.33),
        _scalar_row("smart_home::origin_jul", scalar_index=0, skewness=-0.1, bc=0.30),
        _scalar_row(
            "stocks::2023-01-01",
            study="stocks",
            variable="lt_0 - slope",
            scalar_index=0,
            skewness=2.0,
            bc=0.8,
            eligible=False,
            descriptive=True,
            flagged=True,
        ),
    ]
    d_not = STAGE.apply_decision_rule(src_not, rows_not)
    assert d_not["decision"] == "sensitivity_not_required"
    assert d_not["smallest_decision"] is None
    assert d_not["evidence"]["eligible_sources"]["flagged_count"] == 0
    assert d_not["evidence"]["descriptive_only_sources"]["flagged_count"] == 1
    assert d_not["no_fit"] is True
    assert d_not["no_alternative_approximation_run"] is True
    assert d_not["model_change_applied"] is False
    assert d_not["protocol_amendment"] is False

    # Required: an evidence-eligible skewness >= 1.0 triggers.
    src_req = [
        _source_meta("smart_home::origin_apr+primary", eligible=True),
        _source_meta("smart_home::origin_jul", eligible=True),
    ]
    rows_req = [
        _scalar_row("smart_home::origin_apr+primary", scalar_index=0, skewness=-1.5, bc=0.3, flagged=True),
        _scalar_row("smart_home::origin_jul", scalar_index=0, skewness=0.1, bc=0.3),
    ]
    d_req = STAGE.apply_decision_rule(src_req, rows_req)
    assert d_req["decision"] == "sensitivity_required"
    assert "smart_home::origin_apr+primary::fs_0 - beta::0" in (
        d_req["evidence"]["eligible_sources"]["flagged_scalar_ids"]
    )
    assert "alternative-approximation" in d_req["smallest_decision"]
    assert d_req["model_change_applied"] is False

    # Inconclusive: no eligible sources.
    d_none = STAGE.apply_decision_rule(
        [_source_meta("stocks::2023-01-01", study="stocks", eligible=False, descriptive=True)],
        [
            _scalar_row(
                "stocks::2023-01-01",
                study="stocks",
                variable="lt_0 - slope",
                scalar_index=0,
                eligible=False,
                descriptive=True,
            )
        ],
    )
    assert d_none["decision"] == "inconclusive"
    assert "source refit" in d_none["smallest_decision"]

    # Inconclusive: eligible source with undefined skewness/BC guard.
    d_undef = STAGE.apply_decision_rule(
        src_req,
        [
            _scalar_row("smart_home::origin_apr+primary", scalar_index=0, skewness=None, bc=None),
            _scalar_row("smart_home::origin_jul", scalar_index=0, skewness=0.1, bc=0.3),
        ],
    )
    assert d_undef["decision"] == "inconclusive"
    assert d_undef["evidence"]["eligible_sources"]["n_undefined_skewness"] == 1

    # Threshold wiring is inclusive at exactly 1.0 and 5/9.
    flag_edge = STAGE._shape_flags(
        {"skewness": 1.0, "bimodality_coefficient": 0.5}
    )
    assert flag_edge["strong_skew"] is True
    flag_bc_edge = STAGE._shape_flags(
        {"skewness": 0.0, "bimodality_coefficient": 5.0 / 9.0}
    )
    assert flag_bc_edge["bimodal"] is True


def test_synthetic_dedupe_accounting_and_build_determinism(
    synthetic_panel, loaded_panel, tmp_path
):
    root_snap_before = {
        "stocks": _snapshot_tree(synthetic_panel["stocks_results_root"]),
        "smart_home": _snapshot_tree(synthetic_panel["smart_home_results_root"]),
    }
    b1 = tmp_path / "bundle1"
    a1 = tmp_path / "art1"
    b2 = tmp_path / "bundle2"
    a2 = tmp_path / "art2"
    r1 = STAGE.collect(
        bundle_dir=b1, panel=loaded_panel, **_collect_kwargs(synthetic_panel, a1)
    )
    r2 = STAGE.collect(
        bundle_dir=b2, panel=loaded_panel, **_collect_kwargs(synthetic_panel, a2)
    )
    assert r1["decision"] == "sensitivity_not_required"
    assert r1["manifest_sha256"] == r2["manifest_sha256"]
    files1 = sorted(p.name for p in b1.iterdir())
    files2 = sorted(p.name for p in b2.iterdir())
    assert files1 == files2
    for name in files1:
        assert (b1 / name).read_bytes() == (b2 / name).read_bytes(), name
    assert (a1 / "input_snapshots_pre.json").read_bytes() == (
        a2 / "input_snapshots_pre.json"
    ).read_bytes()
    assert _sha(a1 / "input_snapshots_pre.json") == _sha(
        a1 / "input_snapshots_post.json"
    )
    assert root_snap_before == {
        "stocks": _snapshot_tree(synthetic_panel["stocks_results_root"]),
        "smart_home": _snapshot_tree(synthetic_panel["smart_home_results_root"]),
    }

    inv = STAGE._read_csv_rows(b1 / "source_inventory.csv")
    shapes = STAGE._read_csv_rows(b1 / "parameter_shape_summary.csv")
    summary = STAGE._read_csv_rows(b1 / "summary_by_source.csv")
    accounting = STAGE._read_csv_rows(b1 / "accounting.csv")
    failures = STAGE._read_csv_rows(b1 / "failures.csv")
    decision = json.loads((b1 / "sensitivity_decision.json").read_text(encoding="utf-8"))
    assert len(inv) == 26
    assert len(shapes) == 332
    assert len(summary) == 26
    assert len(accounting) == 4
    assert failures == []
    stock_rows = [r for r in inv if r["study"] == "stocks"]
    sh_rows = [r for r in inv if r["study"] == "smart_home"]
    assert len(stock_rows) == 24 and len(sh_rows) == 2
    assert all(r["n_source_posterior_files"] == "4" for r in stock_rows)
    assert all(r["n_transferred_prior_rows"] == "2" for r in stock_rows)
    shared = next(r for r in sh_rows if r["source_id"] == "smart_home::origin_apr+primary")
    jul = next(r for r in sh_rows if r["source_id"] == "smart_home::origin_jul")
    assert shared["n_source_posterior_files"] == "12"
    assert shared["n_transferred_prior_rows"] == "6"
    assert shared["source_usable"] == "true" and shared["evidence_eligible"] == "true"
    assert jul["n_source_posterior_files"] == "6"
    assert jul["n_transferred_prior_rows"] == "3"
    assert stock_rows[0]["source_usable"] == "false"
    assert stock_rows[0]["descriptive_only"] == "true"
    assert len({r["source_draws_sha256"] for r in stock_rows}) == 24
    assert len({r["source_draws_sha256"] for r in sh_rows}) == 2
    total_row = next(r for r in accounting if r["scope"] == "total::all")
    assert total_row["expected_scalars"] == "332"
    assert total_row["accounted_scalars"] == "332"
    assert total_row["dropped_scalars"] == "0"
    assert total_row["counts_ok"] == "true"
    assert all(r["dropped_scalars"] == "0" for r in accounting)
    assert all(r["counts_ok"] == "true" for r in accounting)
    assert all(r["thresholds_match"] == "true" for r in accounting)
    assert decision["decision"] == "sensitivity_not_required"
    assert decision["thresholds"]["skewness_abs"] == 1.0
    assert decision["thresholds"]["bimodality_fraction"] == "5/9"
    assert decision["evidence"]["eligible_sources"]["n_sources"] == 2
    assert decision["evidence"]["eligible_sources"]["n_scalars"] == 20
    assert decision["evidence"]["descriptive_only_sources"]["n_sources"] == 24
    assert decision["evidence"]["descriptive_only_sources"]["n_scalars"] == 312

    # --check green on the synthetic committed bundle (roots present).
    check_info = STAGE.check(
        bundle_dir=b1, panel=loaded_panel, **_panel_kwargs(synthetic_panel)
    )
    assert check_info["ok"] is True
    assert check_info["tables_recomputed_from_sources"] is True
    assert check_info["parameter_shape_rows"] == 332
    assert check_info["decision"] == "sensitivity_not_required"


def test_committed_bundle_check_when_present():
    if not (BUNDLE / "MANIFEST.json").exists():
        return
    result = STAGE.check(bundle_dir=BUNDLE, verify_frozen=True)
    assert result["ok"] is True
    assert result["parameter_shape_rows"] == 332
    assert result["decision"] == "sensitivity_not_required"


def test_check_rejects_missing_extra_and_tampered_rows(
    synthetic_panel, loaded_panel, built_bundle, tmp_path
):
    kwargs = {**_panel_kwargs(synthetic_panel), "panel": loaded_panel}
    # Missing parameter row.
    b = _copy_bundle(built_bundle, tmp_path / "missing")
    path = b / "parameter_shape_summary.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines.pop()
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    msg = _sys_exit_message(STAGE.check, bundle_dir=b, **kwargs)
    assert "parameter_shape_summary.csv" in msg
    assert "missing" in msg or "rows" in msg
    assert "parameter_shape" in msg or "missing" in msg

    # Extra parameter row.
    b2 = _copy_bundle(built_bundle, tmp_path / "extra")
    path2 = b2 / "parameter_shape_summary.csv"
    lines2 = path2.read_text(encoding="utf-8").splitlines()
    extra = lines2[1].split(",")
    extra[4] = "99"
    lines2.append(",".join(extra))
    path2.write_text("\n".join(lines2) + "\n", encoding="utf-8")
    msg = _sys_exit_message(STAGE.check, bundle_dir=b2, **kwargs)
    assert "parameter_shape_summary.csv" in msg
    assert "extra" in msg or "duplicate" in msg or "scalar_index" in msg

    # Tampered table cell (mean value).
    b3 = _copy_bundle(built_bundle, tmp_path / "tamper_cell")
    path3 = b3 / "parameter_shape_summary.csv"
    lines3 = path3.read_text(encoding="utf-8").splitlines()
    cells = lines3[1].split(",")
    cells[6] = "999.0"
    lines3[1] = ",".join(cells)
    path3.write_text("\n".join(lines3) + "\n", encoding="utf-8")
    msg = _sys_exit_message(STAGE.check, bundle_dir=b3, **kwargs)
    assert "parameter_shape_summary.csv" in msg
    assert "column mean" in msg
    assert "stocks::" in msg

    # Tampered inventory row (seed/label) must name the row.
    b4 = _copy_bundle(built_bundle, tmp_path / "tamper_inv")
    path4 = b4 / "source_inventory.csv"
    text = path4.read_text(encoding="utf-8").splitlines()
    cols = text[0].split(",")
    vals = text[1].split(",")
    vals[cols.index("source_seed")] = "999999"
    text[1] = ",".join(vals)
    path4.write_text("\n".join(text) + "\n", encoding="utf-8")
    msg = _sys_exit_message(STAGE.check, bundle_dir=b4, **kwargs)
    assert "source_inventory.csv" in msg
    assert "source_seed" in msg or "stocks::" in msg


def test_check_rejects_tampered_inputs_manifest_design_and_decision(
    synthetic_panel, loaded_panel, built_bundle, tmp_path, monkeypatch
):
    kwargs = {**_panel_kwargs(synthetic_panel), "panel": loaded_panel}

    # Tampered input digest in MANIFEST (rehashed fixed point so it is not just
    # a SHA256SUMS failure).
    b = _copy_bundle(built_bundle, tmp_path / "tamper_input")
    manifest_path = b / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    any_key = next(iter(manifest["inputs"]["retained_sources"]["source_posterior"]))
    manifest["inputs"]["retained_sources"]["source_posterior"][any_key]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _rehash_manifest_and_sums(b)
    msg = _sys_exit_message(STAGE.check, bundle_dir=b, **kwargs)
    assert "retained-source digest mismatch" in msg or "retained_sources" in msg

    # Tampered DESIGN.md.
    b2 = _copy_bundle(built_bundle, tmp_path / "tamper_design")
    design_path = b2 / "DESIGN.md"
    design_path.write_text(design_path.read_text(encoding="utf-8") + "\nextra\n", encoding="utf-8")
    msg = _sys_exit_message(STAGE.check, bundle_dir=b2, **kwargs)
    assert "DESIGN" in msg

    # Tampered decision wiring (decision field and rehashed fixed point).
    b3 = _copy_bundle(built_bundle, tmp_path / "tamper_decision")
    dpath = b3 / "sensitivity_decision.json"
    decision = json.loads(dpath.read_text(encoding="utf-8"))
    decision["decision"] = "sensitivity_required"
    dpath.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _rehash_manifest_and_sums(b3)
    msg = _sys_exit_message(STAGE.check, bundle_dir=b3, **kwargs)
    assert "decision differs" in msg or "decision.decision" in msg

    # Tampered thresholds in a parameter row names the cell.
    b4 = _copy_bundle(built_bundle, tmp_path / "tamper_threshold")
    path4 = b4 / "parameter_shape_summary.csv"
    rows = path4.read_text(encoding="utf-8").splitlines()
    cols = rows[0].split(",")
    vals = rows[1].split(",")
    vals[cols.index("skewness_threshold")] = "2.0"
    rows[1] = ",".join(vals)
    path4.write_text("\n".join(rows) + "\n", encoding="utf-8")
    msg = _sys_exit_message(STAGE.check, bundle_dir=b4, **kwargs)
    assert "skewness_threshold" in msg
    assert "stocks::" in msg

    # Monkeypatched threshold constant also breaks manifest threshold wiring.
    b5 = _copy_bundle(built_bundle, tmp_path / "tamper_const")
    monkeypatch.setattr(STAGE, "SKEWNESS_THRESHOLD", 2.0)
    msg = _sys_exit_message(STAGE.check, bundle_dir=b5, **kwargs)
    assert "thresholds" in msg


def test_forbidden_flags_and_no_results_tree_write_or_self_write(
    synthetic_panel, loaded_panel, built_bundle, tmp_path
):
    for argv in (
        ["--check", "--max-stocks", "2"],
        ["--build", "--horizon-days", "10"],
        ["--check", "--rank"],
        ["--check", "--select", "best"],
        ["--check", "--rescore"],
        ["--fit"],
    ):
        with pytest.raises(SystemExit):
            STAGE.parse_args(argv)

    # AST: no model fit/sampler/selection functions in the stage.
    tree = ast.parse(STAGE.STAGE_PATH.read_text(encoding="utf-8"))
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                called.add(fn.id)
            elif isinstance(fn, ast.Attribute):
                called.add(fn.attr)
    for forbidden in (
        "fit",
        "predict",
        "sample",
        "idxmin",
        "idxmax",
        "argmin",
        "argmax",
        "experiment_queue",
    ):
        assert forbidden not in called, f"forbidden call {forbidden} in stage"

    # --check never writes the bundle or the retained roots.
    bundle = built_bundle["bundle"]
    before_bundle = _snapshot_tree(bundle)
    before_stocks = _snapshot_tree(synthetic_panel["stocks_results_root"])
    before_smart = _snapshot_tree(synthetic_panel["smart_home_results_root"])
    STAGE.check(
        bundle_dir=bundle, panel=loaded_panel, **_panel_kwargs(synthetic_panel)
    )
    assert _snapshot_tree(bundle) == before_bundle
    assert _snapshot_tree(synthetic_panel["stocks_results_root"]) == before_stocks
    assert _snapshot_tree(synthetic_panel["smart_home_results_root"]) == before_smart
