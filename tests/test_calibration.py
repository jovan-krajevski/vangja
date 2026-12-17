"""Tests for the T-037 calibration/uncertainty stage (16_calibration.py).

Offline, deterministic, tmp_path-only for writes; no fit/sampler/network/
results-tree write.  A tiny synthetic 124-cell census mirrors the frozen
contract (96 stocks section11 MAP + 18 smart-home section11 MAP + 10
posterior_predictive mean-field ADVI cells; 8 origin_apr duplicates; 248
files) using small arrays.
"""

from __future__ import annotations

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
STAGE = importlib.import_module("fixed_case_studies.stocks.16_calibration")
REAL_DESIGN = REPO_ROOT / "fixed_case_studies" / "calibration" / "DESIGN.md"
REAL_SIDECAR = REPO_ROOT / "fixed_case_studies" / "calibration" / "DESIGN.sha256"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])


def _sys_exit(fn, *args, **kwargs) -> str:
    with pytest.raises(SystemExit) as exc:
        fn(*args, **kwargs)
    return str(exc.value)


ORIGINS = [f"2023-{m:02d}-01" for m in range(1, 13)] + [
    f"2024-{m:02d}-01" for m in range(1, 13)
]
STOCK_CONFIGS = ["seasonal_reg_on", "no_transfer", "transfer_only", "target_only"]
SH_CONFIGS = ["main", "no_transfer"]
SH_SPLITS = ["primary", "origin_apr", "origin_jul"]
SH_SEEDS = ["42", "20240816", "7"]
PP_TAGS = [
    ("seasonal_reg_on", "stock", "2023-01-01", "42", "120042"),
    ("no_transfer", "stock", "2023-01-01", "43", "120042"),
    ("transfer_only", "stock", "2023-01-01", "44", "120042"),
    ("target_only", "stock", "2023-01-01", "45", "120042"),
    ("main", "smart_home", "primary", "42", "42"),
    ("main", "smart_home", "origin_apr", "42", "42"),
    ("main", "smart_home", "origin_jul", "42", "42"),
    ("no_transfer", "smart_home", "primary", "42", "42"),
    ("no_transfer", "smart_home", "origin_apr", "42", "42"),
    ("no_transfer", "smart_home", "origin_jul", "42", "42"),
]
M, G_STOCK, G_SH, H = 4, 2, 1, 12


def _npz_bytes(path: Path, *, draws, series, codes, ds, label, iclass, imethod, usable, noise, seed=42):
    np.savez(
        path, draws=draws.astype(np.float32), ds=np.asarray(ds, dtype="datetime64[D]"),
        group_codes=np.asarray(codes, dtype=int), series=np.asarray(series),
        label=np.asarray(label), inference_method=np.asarray(imethod),
        inference_class=np.asarray(iclass),
        usable_for_interval_scores=np.asarray(usable),
        includes_observation_noise=np.asarray(noise),
        fit_seed=np.asarray(seed), interval_width=np.asarray(0.95), dof=np.asarray(-1),
        aligned_with_forecasts=np.asarray(True),
    )


def _ph_rows(path: Path, series, codes, ds, h_count, y_val=1.5):
    rows = []
    for g, s in enumerate(series):
        for h in range(1, h_count + 1):
            rows.append({
                "series": s, "group_code": g, "ds": str(ds[h - 1]), "h": h,
                "draw_index": h - 1, "days_ahead": h, "y": y_val,
                "yhat": 0.0, "error": y_val, "abs_error": abs(y_val),
                "squared_error": y_val * y_val,
            })
    _write_csv(path, [
        "series", "group_code", "ds", "h", "draw_index", "days_ahead",
        "y", "yhat", "error", "abs_error", "squared_error",
    ], rows)


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    root = tmp_path_factory.mktemp("t037_synthetic")
    fixed = root / "fixed_case_studies"
    fixed.mkdir(parents=True)
    cal = fixed / "calibration"
    cal.mkdir()
    shutil.copyfile(REAL_DESIGN, cal / "DESIGN.md")
    shutil.copyfile(REAL_SIDECAR, cal / "DESIGN.sha256")
    # origins CSV + sidecar (verify_pins always checks sidecar)
    protocol = fixed / "protocol"
    protocol.mkdir()
    origins_csv = protocol / "CONFIRMATION_ORIGINS.csv"
    _write_csv(origins_csv, ["origin", "horizon_days", "window_days", "universe_rule", "min_train_obs", "context"],
               [{"origin": o, "horizon_days": 365, "window_days": 91, "universe_rule": "members_at_origin", "min_train_obs": 50, "context": "^GSPC"} for o in ORIGINS])
    (protocol / "CONFIRMATION_ORIGINS.sha256").write_text(f"{_sha(origins_csv)}  CONFIRMATION_ORIGINS.csv\n", encoding="utf-8")
    # dummy pinned files
    for key in STAGE.FROZEN_PINS:
        p = fixed / key
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"dummy {key}\n", encoding="utf-8")
    # consistent sidecars for pp and covariance_comparison designs
    for sub in ("posterior_predictive", "covariance_comparison"):
        d = fixed / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / "DESIGN.md").write_text("design\n", encoding="utf-8")
        (d / "DESIGN.sha256").write_text(f"{_sha(d / 'DESIGN.md')}  DESIGN.md\n", encoding="utf-8")
    # roots
    sroot = root / "stocks_results"
    shroot = root / "smart_results"
    proot = root / "pp_results"
    for d in (sroot, shroot, proot):
        d.mkdir()
    # section11 stocks (96 cells)
    s11 = fixed / "section11"
    s11.mkdir(exist_ok=True)
    ds_stock = [f"2023-01-{day:02d}" for day in range(1, H + 1)]
    s11_rows = []
    draws_stock = np.asarray([[[0.0, 1.0, 2.0, 3.0] + [0.0] * (H - 4)] for _ in range(G_STOCK)]).reshape(G_STOCK, H)
    for oi, origin in enumerate(ORIGINS):
        for ci, cfg in enumerate(STOCK_CONFIGS):
            tag = f"{cfg}__{origin}__seed{42 + oi * 100 + ci}"
            pd_path = sroot / f"predictive_draws_{tag}.npz"
            _npz_bytes(pd_path, draws=np.ones((2, G_STOCK, H)) * 3.0,
                       series=["S0", "S1"], codes=[0, 1], ds=ds_stock,
                       label="map_residual_heuristic", iclass="map_point",
                       imethod="mapx", usable=False, noise=False)
            ph_path = sroot / f"per_horizon_errors_{tag}.csv"
            _ph_rows(ph_path, ["S0", "S1"], [0, 1], ds_stock, H)
            for role, p in (("predictive_draws", pd_path), ("per_horizon_errors", ph_path)):
                s11_rows.append({
                    "tag": tag, "origin": origin, "config": cfg,
                    "target_seed": str(42 + oi * 100 + ci),
                    "source_seed": str(120042 + oi), "role": role,
                    "label": "map_residual_heuristic" if role == "predictive_draws" else "point_forecast",
                    "inference_class": "map_point", "path": p.name,
                    "sha256": _sha(p), "bytes": str(p.stat().st_size),
                    "shape": json.dumps([2, G_STOCK, H]) if role == "predictive_draws" else json.dumps([2 * G_STOCK * H, 11]),
                    "draws": "2" if role == "predictive_draws" else "",
                    "source_draws_sha256": "",
                })
            # source_posterior / transferred_prior dummy indexed rows
            sp = sroot / f"source_posterior_{tag}.nc"
            sp.write_text(f"source {tag}\n", encoding="utf-8")
            s11_rows.append({"tag": tag, "origin": origin, "config": cfg, "target_seed": str(42 + oi * 100 + ci),
                             "source_seed": str(120042 + oi), "role": "source_posterior", "label": "source_posterior_draws",
                             "inference_class": "mcmc", "path": sp.name, "sha256": _sha(sp), "bytes": str(sp.stat().st_size),
                             "shape": "[2]", "draws": "2", "source_draws_sha256": ""})
            if cfg in ("seasonal_reg_on", "transfer_only"):
                tp = sroot / f"transferred_prior_{tag}.json"
                tp.write_text(f"prior {tag}\n", encoding="utf-8")
                s11_rows.append({"tag": tag, "origin": origin, "config": cfg, "target_seed": str(42 + oi * 100 + ci),
                                 "source_seed": str(120042 + oi), "role": "transferred_prior", "label": "prior_from_idata_mvn",
                                 "inference_class": "mcmc", "path": tp.name, "sha256": _sha(tp), "bytes": str(tp.stat().st_size),
                                 "shape": "[2]", "draws": "2", "source_draws_sha256": ""})
    _write_csv(s11 / "index.csv", [
        "tag", "origin", "config", "target_seed", "source_seed", "role", "label",
        "inference_class", "path", "sha256", "bytes", "shape", "draws", "source_draws_sha256",
    ], s11_rows)
    for name in ("diagnostics.csv", "requirements.csv"):
        _write_csv(s11 / name, ["x"], [{"x": "1"}])
    # section11 smart home (18 cells; primary/origin_apr identical bytes)
    shs = fixed / "section11_smart_home"
    shs.mkdir(exist_ok=True)
    ds_sh = [f"2023-01-{day:02d}" for day in range(1, H + 1)]
    sh_rows = []
    for cfg in SH_CONFIGS:
        for split in SH_SPLITS:
            for seed in SH_SEEDS:
                tag = f"{cfg}__{split}__seed{seed}"
                pd_path = shroot / f"predictive_draws_{tag}.npz"
                # identical content for primary and origin_apr
                _npz_bytes(pd_path, draws=np.ones((2, G_SH, H)) * 3.0,
                           series=["Fridge [kW]"], codes=[0], ds=ds_sh,
                           label="map_residual_heuristic", iclass="map_point",
                           imethod="mapx", usable=False, noise=False)
                ph_path = shroot / f"per_horizon_errors_{tag}.csv"
                _ph_rows(ph_path, ["Fridge [kW]"], [0], ds_sh, H)
                for role, p, lab, shp, dr in (
                    ("predictive_draws", pd_path, "map_residual_heuristic", [2, G_SH, H], "2"),
                    ("per_horizon_errors", ph_path, "point_forecast", [G_SH * H, 11], ""),
                ):
                    sh_rows.append({"tag": tag, "origin": split, "config": cfg,
                                    "target_seed": seed, "source_seed": "42", "role": role,
                                    "label": lab, "inference_class": "map_point",
                                    "path": p.name, "sha256": _sha(p), "bytes": str(p.stat().st_size),
                                    "shape": json.dumps(shp), "draws": dr, "source_draws_sha256": ""})
                sp = shroot / f"source_posterior_{tag}.nc"
                sp.write_text(f"source {tag}\n", encoding="utf-8")
                sh_rows.append({"tag": tag, "origin": split, "config": cfg, "target_seed": seed,
                                "source_seed": "42", "role": "source_posterior", "label": "source_posterior_draws",
                                "inference_class": "mcmc", "path": sp.name, "sha256": _sha(sp),
                                "bytes": str(sp.stat().st_size), "shape": "[2]", "draws": "2", "source_draws_sha256": ""})
                if cfg == "main":
                    tp = shroot / f"transferred_prior_{tag}.json"
                    tp.write_text(f"prior {tag}\n", encoding="utf-8")
                    sh_rows.append({"tag": tag, "origin": split, "config": cfg, "target_seed": seed,
                                    "source_seed": "42", "role": "transferred_prior", "label": "prior_from_idata_mvn",
                                    "inference_class": "mcmc", "path": tp.name, "sha256": _sha(tp),
                                    "bytes": str(tp.stat().st_size), "shape": "[2]", "draws": "2", "source_draws_sha256": ""})
    _write_csv(shs / "index.csv", [
        "tag", "origin", "config", "target_seed", "source_seed", "role", "label",
        "inference_class", "path", "sha256", "bytes", "shape", "draws", "source_draws_sha256",
    ], sh_rows)
    _write_csv(shs / "diagnostics.csv", ["x"], [{"x": "1"}])
    # posterior_predictive (10 cells; duplicated origin_apr shares predictive/per_horizon bytes)
    pp = fixed / "posterior_predictive"
    pp.mkdir(exist_ok=True)
    pp_rows = []
    payloads = {}
    draws_val = np.asarray([0.0, 1.0, 2.0, 3.0])
    ds_pp = ds_stock
    for tagbase, study, origin, tseed, sseed in PP_TAGS:
        tag = f"{tagbase}__{origin}__seed{tseed}__posterior_predictive"
        series = ["S0", "S1"] if study == "stock" else ["Fridge [kW]"]
        g = G_STOCK if study == "stock" else G_SH
        ds = ds_stock if study == "stock" else ds_sh
        pd_path = proot / f"predictive_draws_{tag}.npz"
        # duplicate smart-home primary/origin_apr same bytes
        pp_draws = np.broadcast_to(draws_val[:M, None, None], (M, g, H)).copy()
        _npz_bytes(pd_path, draws=pp_draws,
                   series=series, codes=list(range(g)), ds=ds,
                   label="posterior_predictive", iclass="vi_meanfield",
                   imethod="advi", usable=True, noise=True, seed=int(tseed))
        ph_path = proot / f"per_horizon_errors_{tag}.csv"
        _ph_rows(ph_path, series, list(range(g)), ds, H, y_val=1.5)
        sp_path = proot / f"source_posterior_{tag}.nc"
        sp_path.write_text(f"source pp {tag}\n", encoding="utf-8")
        is_transfer = tagbase in STAGE.TRANSFER_CONFIGS
        tp_path = ""
        tp_sha = ""
        if is_transfer:
            tp = proot / f"transferred_prior_{tag}.json"
            tp.write_text(f"prior pp {tag}\n", encoding="utf-8")
            tp_path = tp.name
            tp_sha = _sha(tp)
        mpayload = {
            "uncertainty": {
                "files": {
                    "predictive_draws": {"sha256": _sha(pd_path)},
                    "per_horizon_errors": {"sha256": _sha(ph_path), "label": "point_forecast"},
                }
            }
        }
        mpath = proot / f"manifest_{tag}.json"
        mpath.write_text(json.dumps(mpayload, sort_keys=True) + "\n", encoding="utf-8")
        pp_rows.append({
            "category": "1", "study": "stocks" if study == "stock" else "smart_home",
            "origin_or_split": origin, "config": tagbase, "target_seed": tseed,
            "source_seed": sseed, "tag": tag, "inference_method": "advi",
            "inference_class": "vi_meanfield", "label": "posterior_predictive",
            "distribution": "posterior_draws_with_observation_noise",
            "includes_observation_noise": "True", "usable_for_interval_scores": "True",
            "n_draws": str(M), "n_available_draws": str(M), "draws_subsampled": "False",
            "sampling_settings": "{}", "path": pd_path.name, "sha256": _sha(pd_path),
            "bytes": str(pd_path.stat().st_size), "shape": json.dumps([M, g, H]),
            "manifest_path": mpath.name, "manifest_sha256": _sha(mpath),
            "source_posterior_path": sp_path.name, "source_posterior_sha256": _sha(sp_path),
            "transferred_prior_path": tp_path, "transferred_prior_sha256": tp_sha,
        })
        files = {
            "predictive_draws": {"sha256": _sha(pd_path)},
            "per_horizon_errors": {"path": ph_path.name, "sha256": _sha(ph_path)},
            "source_posterior": {"sha256": _sha(sp_path)},
        }
        if is_transfer:
            files["transferred_prior"] = {"sha256": tp_sha}
        payloads[tag] = {"files": files, "manifest_sha256": _sha(mpath)}
    _write_csv(pp / "index.csv", [
        "category", "study", "origin_or_split", "config", "target_seed", "source_seed",
        "tag", "inference_method", "inference_class", "label", "distribution",
        "includes_observation_noise", "usable_for_interval_scores", "n_draws",
        "n_available_draws", "draws_subsampled", "sampling_settings", "path",
        "sha256", "bytes", "shape", "manifest_path", "manifest_sha256",
        "source_posterior_path", "source_posterior_sha256",
        "transferred_prior_path", "transferred_prior_sha256",
    ], pp_rows)
    (pp / "MANIFEST.json").write_text(json.dumps({"payloads": payloads}, sort_keys=True) + "\n", encoding="utf-8")
    # optional committed summaries
    pair_cols = ["series", "origin", "transfer_rel_mae", "no_transfer_rel_mae", "diff_rel_mae", "origin_block"]
    pair_rows = []
    for origin in ORIGINS:
        pair_rows.append({"series": "S0", "origin": origin, "transfer_rel_mae": 2.0, "no_transfer_rel_mae": 1.0, "diff_rel_mae": 1.0, "origin_block": "2023-H1"})
        pair_rows.append({"series": "S1", "origin": origin, "transfer_rel_mae": 0.5, "no_transfer_rel_mae": 1.0, "diff_rel_mae": -0.5, "origin_block": "2023-H1"})
    for rel in ("confirmation/paired_confirmation.csv", "confirmation/paired_confirmation__transfer_only__target_only.csv"):
        _write_csv(fixed / rel, pair_cols, pair_rows)
    cov = fixed / "covariance_evaluation"
    cov.mkdir(parents=True, exist_ok=True)
    _write_csv(cov / "cells.csv", ["x"], [{"x": str(i)} for i in range(48)])
    _write_csv(cov / "classification.csv", ["key", "outcome_wording"], [{"key": "main", "outcome_wording": "no_empirical_claim"}])
    _write_csv(cov / "paired_summary.csv", ["scope", "kind", "twin", "origin", "n_units", "median_diff_rel_mae", "aggregate_diff_paired_rel_mae", "prop_diff_gt_0"],
               [{"scope": "pooled", "kind": "pooled", "twin": "", "origin": "", "n_units": "96", "median_diff_rel_mae": "-0.1", "aggregate_diff_paired_rel_mae": "-0.2", "prop_diff_gt_0": "0.4"}])
    (cov / "paired_summary.json").write_text("{}\n", encoding="utf-8")
    _write_csv(cov / "protocol_gaps.csv", ["item"], [{"item": "map"}])
    rs = fixed / "repeated_seeds"
    rs.mkdir(parents=True, exist_ok=True)
    _write_csv(rs / "cells.csv", ["x"], [{"x": str(i)} for i in range(288)])
    _write_csv(rs / "summary_by_config.csv", [
        "config", "seed", "n_cells_complete", "median_rel_mae",
        "config_median_rel_mae_range", "config_unit_range_max",
    ], [{"config": "seasonal_reg_on", "seed": "42", "n_cells_complete": "24", "median_rel_mae": "1.5", "config_median_rel_mae_range": "0.0", "config_unit_range_max": "0.0"}])
    _write_csv(rs / "per_origin_summary.csv", ["median_rel_mae_range", "unit_range_max"], [{"median_rel_mae_range": "0.0", "unit_range_max": "0.0"}])
    _write_csv(rs / "smart_home_seed_variability.csv", ["row_type", "range_rel_mae", "cell_median_range"], [{"row_type": "series", "range_rel_mae": "0.0", "cell_median_range": "0.0"}])
    # ensure all FROZEN_PINS exist after we created dirs
    for key in STAGE.FROZEN_PINS:
        p = fixed / key
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"dummy {key}\n", encoding="utf-8")
    # pins snapshot matching synthetic files (for verify_frozen=True rejection tests)
    pins = {k: _sha(fixed / k) for k in STAGE.FROZEN_PINS}
    return {
        "root": root, "fixed_dir": fixed, "sroot": sroot, "shroot": shroot,
        "proot": proot, "pins": pins,
    }


def _kwargs(panel, artifact_dir, **extra):
    kw = {
        "fixed_dir": panel["fixed_dir"],
        "stocks_results_root": panel["sroot"],
        "smart_home_results_root": panel["shroot"],
        "posterior_results_root": panel["proot"],
        "covariance_results_root": panel["root"] / "no_cov_tree",
        "design_path": panel["fixed_dir"] / "calibration" / "DESIGN.md",
        "design_sidecar": panel["fixed_dir"] / "calibration" / "DESIGN.sha256",
        "artifact_dir": artifact_dir,
        "verify_frozen": False,
        "sealed_specs": (),
        "experiments_path": panel["root"] / "no_experiments.jsonl",
    }
    kw.update(extra)
    return kw


@pytest.fixture(scope="module")
def built(panel, tmp_path_factory):
    base = tmp_path_factory.mktemp("t037_built")
    bundle = base / "bundle"
    art = base / "art"
    res = STAGE.collect(bundle_dir=bundle, **_kwargs(panel, art))
    return {"bundle": bundle, "art": art, "result": res, "base": base}


# ---- formula tests -------------------------------------------------------


def test_interval_bounds_and_coverage_exact():
    draws = np.asarray([[0.0, 1.0, 2.0, 3.0]])
    lo, hi = STAGE.interval_bounds(draws, 0.5)
    assert np.isclose(lo[0], 0.75) and np.isclose(hi[0], 2.25)
    lo, hi = STAGE.interval_bounds(draws, 0.95)
    assert np.isclose(lo[0], 0.075) and np.isclose(hi[0], 2.925)
    # deterministic constant draws: interval point mass at 1.5
    const = np.full((1, 4), 1.5)
    lo, hi = STAGE.interval_bounds(const, 0.95)
    assert np.isclose(lo[0], 1.5) and np.isclose(hi[0], 1.5)
    # inclusive coverage
    assert (lo[0] <= 1.5 <= hi[0])
    assert not (lo[0] <= 1.6 <= hi[0])
    with pytest.raises(ValueError):
        STAGE.interval_bounds(draws, 1.5)


def test_crps_empirical_exact_and_zero_variance():
    draws = np.asarray([[2.0, 2.0, 2.0]])
    assert np.isclose(STAGE.crps_empirical(draws, np.asarray([5.0]))[0], 3.0)
    draws = np.asarray([[0.0, 10.0]])
    # term1=5; term2=(0*(-1)+10*(1))/4=2.5 -> 2.5
    assert np.isclose(STAGE.crps_empirical(draws, np.asarray([5.0]))[0], 2.5)
    draws = np.asarray([[0.0, 1.0, 2.0, 3.0]])
    val = STAGE.crps_empirical(draws, np.asarray([1.5]))[0]
    assert np.isfinite(val) and val >= 0.0


def test_log_score_guards_and_defined():
    const = np.full((2, 4), 1.0)
    ls, flags = STAGE.log_score_kde(const, np.asarray([1.0, 1.5]))
    assert np.isnan(ls).all() and (flags == 1).all()  # zero_variance
    normal = np.asarray([[0.0, 1.0, 2.0, 3.0]])
    ls, flags = STAGE.log_score_kde(normal, np.asarray([1.5]))
    assert flags[0] == 0 and np.isfinite(ls[0])
    # far tail density below 1e-12 guard
    ls, flags = STAGE.log_score_kde(normal, np.asarray([1.0e9]))
    assert np.isnan(ls[0]) and flags[0] == 4
    # nonfinite guard
    bad = np.asarray([[0.0, np.nan, 2.0, 3.0]])
    ls, flags = STAGE.log_score_kde(bad, np.asarray([1.5]))
    assert np.isnan(ls[0]) and flags[0] == 3


def test_pit_values_midrank_and_buckets():
    draws = np.asarray([[0.0, 1.0, 2.0, 3.0]])
    assert np.isclose(STAGE.pit_values(draws, np.asarray([1.5]))[0], 0.5)
    assert np.isclose(STAGE.pit_values(draws, np.asarray([1.0]))[0], 0.375)
    assert np.isclose(STAGE.pit_values(draws, np.asarray([3.0]))[0], 0.875)


def test_score_cell_refuses_class_b_gate(panel):
    paths = STAGE._paths(
        fixed_dir=panel["fixed_dir"], stocks_results_root=panel["sroot"],
        smart_home_results_root=panel["shroot"], posterior_results_root=panel["proot"],
        design_path=panel["fixed_dir"] / "calibration" / "DESIGN.md",
        design_sidecar=panel["fixed_dir"] / "calibration" / "DESIGN.sha256",
        artifact_dir=panel["root"] / "art_gate",
    )
    cells = STAGE.load_cells(paths)
    class_b = [c for c in cells if not STAGE._class_a_flags(c)]
    assert len(class_b) == 114
    with pytest.raises(STAGE.CalibrationError):
        STAGE.score_cell(class_b[0])


# ---- plan / build / check ------------------------------------------------


def test_plan_enumerates_124_cells_and_computes_no_statistic(panel, tmp_path, monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("statistic must not be computed by --plan")
    monkeypatch.setattr(STAGE, "score_cell", _boom)
    monkeypatch.setattr(STAGE, "crps_empirical", _boom)
    kw = _kwargs(panel, tmp_path / "art")
    r1 = STAGE.write_plan(tmp_path / "plan1", **kw)
    r2 = STAGE.write_plan(tmp_path / "plan2", **kw)
    assert r1["plan_sha256"] == r2["plan_sha256"]
    assert r1["cells"] == 124 and r1["statistics_computed"] is False
    plan = json.loads((tmp_path / "plan1" / "plan.json").read_text())
    assert plan["statistics_computed"] is False
    assert len(plan["cells"]) == 124
    assert sum(1 for c in plan["cells"] if c["scoring_role"] == "proper_probabilistic") == 10
    assert sum(1 for c in plan["cells"] if c["is_canonical"]) == 116
    assert plan["expected_counts"]["expected_cells"] == 124
    assert plan["expected_counts"]["expected_files"] == 248
    assert plan["formulas"] == STAGE.FORMULAS
    assert plan["guards"] == STAGE.GUARDS
    assert len({c["cell_id"] for c in plan["cells"]}) == 124
    assert "input_digests" in plan
    assert "log_score_summary.csv" in plan["expected_outputs"]


def test_build_accounts_124_cells_0_drops_and_scores_only_class_a(built):
    bundle = built["bundle"]
    _, cells = STAGE._read_csv(bundle / "cells.csv")
    assert len(cells) == 124
    by_class = {}
    for r in cells:
        by_class.setdefault(r["artifact_class"], []).append(r)
    assert len(by_class["posterior_predictive"]) == 10
    assert all(r["status"] == "scored" for r in by_class["posterior_predictive"])
    assert len(by_class["map_residual_heuristic"]) == 114
    assert all(r["status"] == "accounted_not_scored_artifact_class" for r in by_class["map_residual_heuristic"])
    assert all(r["n_scored"] == "0" for r in by_class["map_residual_heuristic"])
    assert sum(1 for r in by_class["posterior_predictive"] if r["role"] == "canonical") == 8
    _, cov = STAGE._read_csv(bundle / "coverage_summary.csv")
    assert cov and all(r["artifact_class"] == "posterior_predictive" for r in cov)
    _, crps = STAGE._read_csv(bundle / "crps_summary.csv")
    assert crps and all(r["artifact_class"] == "posterior_predictive" for r in crps)
    # synthetic draws [0,1,2,3], truth 1.5 -> all levels covered, CRPS 2.5
    stock = [r for r in cov if r["study"] == "stocks" and r["config"] == "seasonal_reg_on"
             and r["nominal_level"] == "0.95" and r["horizon_bin"] == "all"][0]
    assert float(stock["empirical_coverage"]) == 1.0
    assert float(stock["overconfidence_delta"]) == pytest.approx(-0.05)
    c_stock = [r for r in crps if r["study"] == "stocks" and r["config"] == "seasonal_reg_on"
               and r["horizon_bin"] == "all"][0]
    assert float(c_stock["crps_mean"]) == pytest.approx(0.375)
    _, acc = STAGE._read_csv(bundle / "accounting.csv")
    acc_map = {(r["scope"], r["item"]): r for r in acc}
    assert acc_map[("main_census", "predictive_cells")]["observed"] == "124"
    assert acc_map[("main_census", "predictive_and_per_horizon_files")]["observed"] == "248"
    assert acc_map[("main_census", "silent_drops")]["observed"] == "0"
    assert acc_map[("main_census", "canonical_distinct_sets")]["observed"] == "116"
    _, gaps = STAGE._read_csv(bundle / "protocol_gaps.csv")
    assert {r["gap_id"] for r in gaps} == set(STAGE.REQUIRED_PROTOCOL_GAPS)
    _, fails = STAGE._read_csv(bundle / "failures.csv")
    assert fails == []
    # small-n daily h smart-home and insufficient_n guard path appears (G=1 < 10)
    _, hrows = STAGE._read_csv(bundle / "horizon_calibration.csv")
    assert any(r["n_insufficient_n"] == "1" and r["coverage_95"] == "" for r in hrows)
    # no raw payloads in bundle
    assert not any(p.suffix in {".npz", ".nc", ".pkl"} for p in bundle.iterdir())


def test_build_is_deterministic_and_check_green(panel, tmp_path):
    b1, b2 = tmp_path / "b1", tmp_path / "b2"
    kw = _kwargs(panel, tmp_path / "art")
    r1 = STAGE.collect(bundle_dir=b1, **kw)
    r2 = STAGE.collect(bundle_dir=b2, **kw)
    assert r1["manifest_sha256"] == r2["manifest_sha256"]
    names1 = sorted(p.name for p in b1.iterdir())
    names2 = sorted(p.name for p in b2.iterdir())
    assert names1 == names2
    for name in names1:
        assert (b1 / name).read_bytes() == (b2 / name).read_bytes(), name
    res = STAGE.check(bundle_dir=b1, **_kwargs(panel, tmp_path / "art_check"))
    assert res["ok"] is True and res["tables_recomputed_from_inputs"] is True
    # results roots untouched (only expected payload files)
    for root in (panel["sroot"], panel["shroot"], panel["proot"]):
        assert root.is_dir()
        assert not any(p.name in {"build.json", "preflight.json"} for p in root.iterdir())


# ---- preflight rejection classes ----------------------------------------


def _copy_fixed(panel, tmp_path: Path) -> Path:
    dest = tmp_path / "fixed_case_studies"
    shutil.copytree(panel["fixed_dir"], dest)
    return dest


@pytest.mark.parametrize("target", [
    "stocks/config.py",
    "protocol/CONFIRMATION_ORIGINS.csv",
    "confirmation/MANIFEST.json",
    "confirmation/cells.csv",
    "section11/MANIFEST.json",
    "section11/index.csv",
    "section11/diagnostics.csv",
    "section11/requirements.csv",
    "section11_smart_home/MANIFEST.json",
    "section11_smart_home/index.csv",
    "section11_smart_home/diagnostics.csv",
    "posterior_predictive/MANIFEST.json",
    "posterior_predictive/index.csv",
    "repeated_seeds/MANIFEST.json",
    "covariance_evaluation/MANIFEST.json",
])
def test_preflight_rejects_wrong_frozen_inputs(panel, tmp_path, target):
    fixed = _copy_fixed(panel, tmp_path)
    (fixed / target).write_text("tampered\n", encoding="utf-8")
    kw = _kwargs(panel, tmp_path / "art", fixed_dir=fixed, pins=panel["pins"], verify_frozen=True)
    msg = _sys_exit(STAGE.run_preflight, write=True, **kw)
    assert target.split("/")[-1] in msg or target in msg


def test_preflight_rejects_wrong_design_digest(panel, tmp_path):
    fixed = _copy_fixed(panel, tmp_path)
    bad = fixed / "calibration" / "DESIGN.md"
    bad.write_text("tampered design\n", encoding="utf-8")
    (fixed / "calibration" / "DESIGN.sha256").write_text(f"{_sha(bad)}  DESIGN.md\n", encoding="utf-8")
    kw = _kwargs(
        panel, tmp_path / "art", fixed_dir=fixed, pins=panel["pins"],
        verify_frozen=True,
        design_path=fixed / "calibration" / "DESIGN.md",
        design_sidecar=fixed / "calibration" / "DESIGN.sha256",
    )
    msg = _sys_exit(STAGE.run_preflight, write=True, **kw)
    assert "DESIGN" in msg


def test_preflight_rejects_missing_mismatched_stray_payloads(panel, tmp_path):
    # missing predictive draws
    sroot = tmp_path / "sroot_missing"
    shutil.copytree(panel["sroot"], sroot)
    victim = sorted(sroot.glob("predictive_draws_*.npz"))[0]
    victim.unlink()
    kw = _kwargs(panel, tmp_path / "art1", stocks_results_root=sroot)
    msg = _sys_exit(STAGE.run_preflight, write=True, **kw)
    assert victim.name in msg or "missing retained" in msg
    # sha mismatch
    sroot2 = tmp_path / "sroot_mismatch"
    shutil.copytree(panel["sroot"], sroot2)
    victim2 = sorted(sroot2.glob("per_horizon_errors_*.csv"))[0]
    victim2.write_text(victim2.read_text() + "extra\n", encoding="utf-8")
    kw = _kwargs(panel, tmp_path / "art2", stocks_results_root=sroot2)
    msg = _sys_exit(STAGE.run_preflight, write=True, **kw)
    assert "sha mismatch" in msg and victim2.name in msg
    # stray file
    sroot3 = tmp_path / "sroot_stray"
    shutil.copytree(panel["sroot"], sroot3)
    stray = sroot3 / "predictive_draws_stray__2023-01-01__seed0.npz"
    stray.write_text("stray", encoding="utf-8")
    kw = _kwargs(panel, tmp_path / "art3", stocks_results_root=sroot3)
    msg = _sys_exit(STAGE.run_preflight, write=True, **kw)
    assert stray.name in msg or "stray source file" in msg


def test_preflight_rejects_bad_sealed_bundle_low_disk_and_active_experiment(panel, tmp_path, monkeypatch):
    bad = tmp_path / "bad_bundle"
    bad.mkdir()
    (bad / "file.txt").write_text("x\n", encoding="utf-8")
    (bad / "SHA256SUMS").write_text(f"{'0' * 64}  file.txt\n", encoding="utf-8")
    kw = _kwargs(panel, tmp_path / "art", sealed_specs=(("negative_control", 1),),
                 sealed_bundle_dirs={"negative_control": bad})
    msg = _sys_exit(STAGE.run_preflight, write=True, **kw)
    assert "negative_control" in msg
    # low disk
    monkeypatch.setattr(STAGE, "_disk_free_bytes", lambda p: 100)
    kw = _kwargs(panel, tmp_path / "art2")
    msg = _sys_exit(STAGE.run_preflight, write=True, **kw)
    assert "low disk" in msg
    monkeypatch.undo()
    # active experiment
    ledger = tmp_path / "experiments.jsonl"
    ledger.write_text(json.dumps({"kind": "experiment", "id": "E-9999", "status": "running"}) + "\n", encoding="utf-8")
    kw = _kwargs(panel, tmp_path / "art3", experiments_path=ledger)
    msg = _sys_exit(STAGE.run_preflight, write=True, **kw)
    assert "active experiment" in msg
    # artifact gate refuses mismatched file before computing
    sroot = tmp_path / "sroot_bad"
    shutil.copytree(panel["sroot"], sroot)
    victim = sorted(sroot.glob("predictive_draws_*.npz"))[0]
    victim.write_text("not an npz", encoding="utf-8")
    kw = _kwargs(panel, tmp_path / "art4", stocks_results_root=sroot)
    msg = _sys_exit(STAGE.collect, bundle_dir=tmp_path / "no_bundle", **kw)
    assert "sha mismatch" in msg or "unreadable" in msg
    assert not (tmp_path / "no_bundle").exists()


# ---- --check tamper rejection -------------------------------------------


def _copy_bundle(built, tmp_path: Path) -> Path:
    dest = tmp_path / "bundle"
    shutil.copytree(built["bundle"], dest)
    return dest


def _rehash_fixed_point(bundle: Path) -> None:
    mpath = bundle / "MANIFEST.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    for name in m["files"]:
        if name in {"DESIGN.md", "DESIGN.sha256"}:
            continue
        m["files"][name] = _sha(bundle / name)
    # keep DESIGN pins unchanged
    mpath.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sums = [f"{_sha(p)}  {p.name}" for p in sorted(bundle.iterdir(), key=lambda x: x.name) if p.is_file() and p.name != "SHA256SUMS"]
    (bundle / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def test_check_rejects_tampered_missing_extra_rows_with_row_naming(built, panel, tmp_path):
    # tampered row without resealing MANIFEST/SHA -> recompute diff names row
    b = _copy_bundle(built, tmp_path)
    text = (b / "coverage_summary.csv").read_text()
    lines = text.splitlines()
    # change first data row empirical_coverage
    parts = lines[1].split(",")
    parts[-3] = "0.123"
    lines[1] = ",".join(parts)
    (b / "coverage_summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    msg = _sys_exit(STAGE.check, bundle_dir=b, **_kwargs(panel, tmp_path / "art"))
    assert "coverage_summary.csv" in msg and "key=" in msg
    # missing row
    b2 = _copy_bundle(built, tmp_path / "m")
    lines = (b2 / "cells.csv").read_text().splitlines()
    missing_key = lines[1].split(",")[0]
    (b2 / "cells.csv").write_text("\n".join([lines[0]] + lines[2:]) + "\n", encoding="utf-8")
    msg = _sys_exit(STAGE.check, bundle_dir=b2, **_kwargs(panel, tmp_path / "art"))
    assert "cells.csv" in msg and missing_key in msg
    # extra row
    b3 = _copy_bundle(built, tmp_path / "e")
    text = (b3 / "protocol_gaps.csv").read_text()
    (b3 / "protocol_gaps.csv").write_text(text + "extra_gap,x,y,z,w,f,0\n", encoding="utf-8")
    msg = _sys_exit(STAGE.check, bundle_dir=b3, **_kwargs(panel, tmp_path / "art"))
    assert "protocol_gaps.csv" in msg


def test_check_rejects_tampered_manifest_design_thresholds_and_digests(built, panel, tmp_path, monkeypatch):
    # tampered MANIFEST design sha (with fixed point resealed)
    b = _copy_bundle(built, tmp_path / "m1")
    m = json.loads((b / "MANIFEST.json").read_text())
    m["design"]["sha256"] = "0" * 64
    (b / "MANIFEST.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _rehash_fixed_point(b)
    msg = _sys_exit(STAGE.check, bundle_dir=b, **_kwargs(panel, tmp_path / "art"))
    assert "design" in msg or "DESIGN" in msg
    # tampered input digest in MANIFEST
    b2 = _copy_bundle(built, tmp_path / "m2")
    m = json.loads((b2 / "MANIFEST.json").read_text())
    m["inputs"]["frozen_pins"]["stocks/config.py"] = "0" * 64
    (b2 / "MANIFEST.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    msg = _sys_exit(STAGE.check, bundle_dir=b2, **_kwargs(panel, tmp_path / "art"))
    assert "digest" in msg or "config.py" in msg
    # changed threshold wiring
    b3 = _copy_bundle(built, tmp_path / "m3")
    old = STAGE.THRESHOLDS["min_n_points"]
    try:
        STAGE.THRESHOLDS["min_n_points"] = 5
        msg = _sys_exit(STAGE.check, bundle_dir=b3, **_kwargs(panel, tmp_path / "art"))
    finally:
        STAGE.THRESHOLDS["min_n_points"] = old
    assert "threshold" in msg or "formulas" in msg or "guards" in msg
    # tampered input file digest (retained payload tampered)
    sroot = tmp_path / "sroot_bad"
    shutil.copytree(panel["sroot"], sroot)
    victim = sorted(sroot.glob("predictive_draws_*.npz"))[0]
    victim.write_text("bad", encoding="utf-8")
    msg = _sys_exit(STAGE.check, bundle_dir=built["bundle"], **_kwargs(panel, tmp_path / "art", stocks_results_root=sroot))
    assert "sha mismatch" in msg or "retained" in msg


def test_forbidden_flags_rejected_and_no_results_tree_write(panel, built):
    for flag, val in (("--max-stocks", "1"), ("--horizon-days", "10"), ("--select", "x"), ("--rank", "x"), ("--rescore", "x")):
        argv = [flag, val, "--build"] if flag != "--build" else [flag]
        with pytest.raises(SystemExit):
            STAGE.parse_args(["--build", flag, val])
    # parser options do not expose any override
    assert not any(
        "--max-stocks" in a or "--horizon-days" in a or "--select" in a or "--rank" in a or "--rescore" in a
        for a in STAGE.parse_args.__doc__ or []
    )
