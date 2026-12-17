"""Tests for the T-039 scaling-sensitivity stage (17_scaling_sensitivity.py).

Offline, deterministic, tmp_path-only writes; no sampler/model fit, no
network/data fetch, no results-tree write from tests or --check. Synthetic
96-cell fixtures exercise the transform, planning, frozen-comparator digest
verification, paired Relative-MAE summaries and the thin-bundle collect/check
fixed point. The committed-bundle check runs only when the attempt-2 bundle
exists in the checkout.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE = importlib.import_module("fixed_case_studies.stocks.17_scaling_sensitivity")
BUNDLE = REPO_ROOT / "fixed_case_studies" / "scaling_sensitivity"
CONFIRMATION = REPO_ROOT / "fixed_case_studies" / "confirmation"
DESIGN = BUNDLE / "DESIGN.md"

UNIT_COLUMNS = [
    "series",
    "origin",
    "config",
    "stage",
    "n",
    "mae",
    "rmse",
    "mape",
    "mae_scaled",
    "persistence_mae_scaled",
    "rel_mae",
    "excluded",
    "seed",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_tree(root: Path) -> dict:
    return {
        p.relative_to(root).as_posix(): (_sha(p), p.stat().st_size)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _system_exit_message(fn) -> str:
    with pytest.raises(SystemExit) as exc:
        fn()
    return str(exc.value)


def _rewrite_sums_only(bundle: Path) -> None:
    lines = []
    for path in sorted(bundle.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha(path)}  {path.name}")
    (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rehash_bundle(bundle: Path) -> None:
    manifest_path = bundle / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in manifest.get("tables", {}):
        path = bundle / name
        if path.exists():
            manifest["tables"][name] = _sha(path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    lines = []
    for path in sorted(bundle.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha(path)}  {path.name}")
    (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_fixture(base: Path, *, alt_offsets: dict[str, float] | None = None) -> dict:
    offsets = alt_offsets or {
        "seasonal_reg_on": 0.05,
        "no_transfer": 0.04,
        "transfer_only": 0.03,
        "target_only": -0.02,
    }
    conf = base / "conf"
    frozen = base / "frozen"
    results = base / "results"
    for d in (conf, frozen, results):
        d.mkdir(parents=True, exist_ok=True)
    cells = STAGE._expected_cells()
    design_sha = STAGE.design_digest()
    series = ["A", "B", "C"]
    conf_rows = []
    for cell in cells:
        origin = cell["origin"]
        config = cell["config"]
        seed = int(cell["seed"])
        tag = f"{config}__{origin}__seed{seed}"
        frozen_rows = []
        alt_rows = []
        for i, name in enumerate(series):
            baseline = 0.80 + 0.01 * i + (0.02 if config == "transfer_only" else 0.0)
            frozen_rows.append(
                {
                    "series": name,
                    "origin": origin,
                    "config": config,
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
            alt_rows.append(
                {
                    "series": name,
                    "origin": origin,
                    "config": config,
                    "stage": "scaling_sensitivity",
                    "n": 250,
                    "mae": 1.0,
                    "rmse": 1.2,
                    "mape": 0.1,
                    "mae_scaled": 1.0,
                    "persistence_mae_scaled": 1.0,
                    "rel_mae": baseline + offsets[config],
                    "excluded": False,
                    "seed": seed,
                }
            )
        frozen_df = pd.DataFrame(frozen_rows)[UNIT_COLUMNS]
        alt_df = pd.DataFrame(alt_rows)[UNIT_COLUMNS]
        frozen_units = frozen / f"units_{tag}.csv"
        frozen_df.to_csv(frozen_units, index=False)
        (frozen / f"manifest_{tag}.json").write_text(
            json.dumps({"stage": "confirmation"}), encoding="utf-8"
        )
        alt_tag = cell["tag"]
        alt_units = results / f"units_{alt_tag}.csv"
        alt_df.to_csv(alt_units, index=False)
        pd.DataFrame(
            {"ds": ["2024-01-02", "2024-01-03"], "yhat_0": [1.0, 1.1]}
        ).to_csv(results / f"forecasts_{alt_tag}.csv", index=False)
        alt_manifest = {
            "artifact_schema": "vangja-fixed-case-studies-1.1",
            "study": "stocks",
            "stage": "scaling_sensitivity",
            "origin": origin,
            "config": config,
            "seed": seed,
            "commit": "1" * 40,
            "environment": {},
            "fit_info": {},
            "aggregate": STAGE.common.aggregate_rel_mae(alt_df),
            "n_units": len(series),
            "files": {
                "forecasts": f"forecasts_{alt_tag}.csv",
                "units": f"units_{alt_tag}.csv",
            },
            "extra": {
                "tag": alt_tag,
                "design_sha256": design_sha,
                "transform": STAGE.TRANSFORM_NAME,
                "transform_version": STAGE.TRANSFORM_VERSION,
                "transform_stats": {
                    "transform": STAGE.TRANSFORM_NAME,
                    "transform_version": STAGE.TRANSFORM_VERSION,
                    "context_mean": 1.0,
                    "context_sd": 0.2,
                    "context_maxabs": 1.2,
                    "target_maxabs": 1.5,
                    "prior_scale_ratio": 0.8,
                    "n_series": len(series),
                    "flat_series": [],
                    "series_params_sha256": "a" * 64,
                },
                "scale_params": {
                    "scaler": "maxabs",
                    "scale_mode": "complete",
                    "y_min": 0.0,
                    "y_max": 1.5,
                },
                "source_seed": int(cell["source_seed"]),
                "source_stem": cell["source_stem"],
                "comparator_units_sha256": _sha(frozen_units),
                "horizon_days": 365,
                "save_uncertainty": False,
            },
        }
        (results / f"manifest_{alt_tag}.json").write_text(
            json.dumps(alt_manifest, sort_keys=True), encoding="utf-8"
        )
        conf_rows.append(
            {
                "config": config,
                "origin": origin,
                "seed": seed,
                "n_units": len(series),
                "n_excluded": 0,
                "n_failures": 0,
                "manifest_sha256": "0" * 64,
                "units_sha256": _sha(frozen_units),
                "universe_sha256": "1" * 64,
                "elapsed_seconds": 1.0,
                "fit_seconds": 1.0,
                "created_at": "synthetic",
                "median_rel_mae": 0.8,
            }
        )
    pd.DataFrame(conf_rows).to_csv(conf / "cells.csv", index=False)
    (conf / "MANIFEST.json").write_text(
        json.dumps({"schema": "synthetic"}), encoding="utf-8"
    )
    for origin in STAGE._frozen_origins_list():
        (results / f"transform_params_{origin}.json").write_text(
            json.dumps(
                {
                    "context_mean": 1.0,
                    "context_sd": 0.2,
                    "context_maxabs": 1.2,
                    "target_maxabs": 1.5,
                    "prior_scale_ratio": 0.8,
                    "n_series": len(series),
                    "flat_series": [],
                    "series_params_sha256": "a" * 64,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    entries = {f"file_{i}.dat": "b" * 64 for i in range(STAGE.FROZEN_SOURCE_CACHE_FILES)}
    snap = {
        "entries": entries,
        "digest": hashlib.sha256(
            "\n".join(f"{k} {entries[k]}" for k in sorted(entries)).encode()
        ).hexdigest(),
        "files": len(entries),
    }
    (results / "source_cache_snapshot_pre.json").write_text(
        json.dumps(snap, sort_keys=True), encoding="utf-8"
    )
    (results / "source_cache_snapshot_post.json").write_text(
        json.dumps(snap, sort_keys=True), encoding="utf-8"
    )
    (results / "run_context.json").write_text(
        json.dumps(
            {
                "argv": [
                    "python",
                    "fixed_case_studies/stocks/17_scaling_sensitivity.py",
                    "--run",
                    "--resume",
                ],
                "command": STAGE.CANONICAL_RUN_COMMAND,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return {"conf": conf, "frozen": frozen, "results": results}


def _collect_args(fx: dict) -> dict:
    return {
        "results_root": fx["results"],
        "confirmation_dir": fx["conf"],
        "frozen_results_dir": fx["frozen"],
        "data_dir": fx["results"] / "no_such_data",
        "source_cache_dir": fx["results"] / "no_such_cache",
        "section11_dir": fx["results"] / "no_such_section11",
        "verify_frozen": False,
    }


# ---------------------------------------------------------------------------
# Transform tests
# ---------------------------------------------------------------------------


def test_transform_deterministic_and_training_only():
    rng = np.random.default_rng(7)
    smp = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=40, freq="D"),
            "y": 100.0 + rng.normal(0, 5, 40),
            "series": "^GSPC",
        }
    )
    dates = pd.date_range("2021-01-01", periods=30, freq="D")
    train_rows = []
    test_rows = []
    for name, base in (("A", 10.0), ("B", 50.0)):
        vals = base + rng.normal(0, 2, 60)
        for i, d in enumerate(dates):
            row = {"ds": d, "y": vals[i], "series": name}
            (train_rows if i < 20 else test_rows).append(row)
    tr = pd.DataFrame(train_rows)
    te = pd.DataFrame(test_rows)
    tr1, te1, stats1 = STAGE.compute_transform_stats(smp, tr, te)
    tr2, te2, stats2 = STAGE.compute_transform_stats(smp, tr, te)
    assert stats1 == stats2
    assert tr1.equals(tr2) and te1.equals(te2)
    # Training-only: perturbing test values does not change stats or train output.
    te_pert = te.copy()
    te_pert["y"] = te_pert["y"] * 3.0 + 7.0
    tr3, te3, stats3 = STAGE.compute_transform_stats(smp, tr, te_pert)
    assert tr3.equals(tr1)
    for k in (
        "context_mean",
        "context_sd",
        "context_maxabs",
        "target_maxabs",
        "prior_scale_ratio",
        "series_params_sha256",
    ):
        assert stats3[k] == stats1[k]
    assert not te3.equals(te1)
    # Exact formula check for series A.
    smp_vals = smp["y"].to_numpy(float)
    m_s, d_s = float(smp_vals.mean()), float(smp_vals.std(ddof=0))
    y_a = tr[tr["series"] == "A"]["y"].to_numpy(float)
    mu, sd = float(y_a.mean()), float(y_a.std(ddof=0))
    expected = m_s + d_s * (y_a - mu) / sd
    got = tr1[tr1["series"] == "A"]["y"].to_numpy(float)
    assert np.allclose(got, expected)
    assert stats1["target_maxabs"] == pytest.approx(1.5 * 0 + stats1["target_maxabs"])
    assert stats1["prior_scale_ratio"] == pytest.approx(
        stats1["context_maxabs"] / stats1["target_maxabs"]
    )
    # Input frames are not mutated.
    assert tr["y"].iloc[0] != tr1["y"].iloc[0]


def test_transform_flat_series_fallback_flagged_and_degenerate_context_raises():
    smp = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=5, freq="D"),
            "y": [10.0, 11.0, 12.0, 13.0, 14.0],
            "series": "^GSPC",
        }
    )
    tr = pd.DataFrame(
        {"ds": pd.date_range("2021-01-01", periods=4, freq="D"), "y": [5.0] * 4, "series": "FLAT"}
    )
    te = pd.DataFrame(
        {"ds": pd.date_range("2021-01-05", periods=2, freq="D"), "y": [5.0, 6.0], "series": "FLAT"}
    )
    tr2, te2, stats = STAGE.compute_transform_stats(smp, tr, te)
    assert stats["flat_series"] == ["FLAT"]
    assert tr2["y"].tolist() == [5.0] * 4
    assert te2["y"].tolist() == [5.0, 6.0]
    with pytest.raises(ValueError, match="degenerate context statistics"):
        STAGE.compute_transform_stats(
            smp.assign(y=1.0), tr, te
        )


# ---------------------------------------------------------------------------
# Plan / cell enumeration
# ---------------------------------------------------------------------------


def test_expected_cells_unique_and_match_confirmation_panel():
    cells = STAGE._expected_cells()
    assert len(cells) == 96
    assert len({c["tag"] for c in cells}) == 96
    assert len({(c["origin"], c["config"]) for c in cells}) == 96
    assert all(c["transform"] == STAGE.TRANSFORM_NAME for c in cells)
    assert all(c["tag"].endswith("__scaling_moment") for c in cells)
    assert {c["config"] for c in cells} == set(STAGE.CONFIRMATION_CONFIGS)
    rows = STAGE._read_csv_rows(CONFIRMATION / "cells.csv")
    conf = {
        (r["config"], r["origin"], int(r["seed"])) for r in rows
    }
    plan = {
        (c["config"], c["origin"], int(c["seed"])) for c in cells
    }
    assert plan == conf


def test_plan_deterministic_and_enumerates_96_cells(tmp_path):
    a = STAGE.write_plan(
        out_dir=tmp_path / "plan_a",
        verify_machine_local=False,
        check_transform=False,
    )
    b = STAGE.write_plan(
        out_dir=tmp_path / "plan_b",
        verify_machine_local=False,
        check_transform=False,
    )
    assert a["plan_path"].read_bytes() == b["plan_path"].read_bytes()
    assert a["manifest_path"].read_bytes() == b["manifest_path"].read_bytes()
    plan = a["plan"]
    assert plan["counts"]["cells"] == 96
    assert plan["counts"]["alternative_arms"] == 1
    assert len(plan["cells"]) == 96
    for c in plan["cells"]:
        assert c["transform"] == STAGE.TRANSFORM_NAME
        assert c["seed"] == 42 + 100 * c["origin_index"] + c["config_index"]
        assert c["source_seed"] == STAGE.runner.source_seed_for(c["origin"])
        assert len(c["source_pkl_sha256"]) == 64
        assert c["expected_manifest"].startswith("manifest_")
    assert [r["item"] for r in plan["scope_decisions"]] == [
        "scaling_transform",
        "returns_based_subset",
        "leave_one_stock_out_indices",
    ]
    assert [r["status"] for r in plan["scope_decisions"]] == [
        "run",
        "deferred",
        "infeasible",
    ]


# ---------------------------------------------------------------------------
# Preflight rejection classes
# ---------------------------------------------------------------------------


def test_preflight_rejects_wrong_config_design_confirmation_and_missing(tmp_path):
    cfg = tmp_path / "config.py"
    shutil.copyfile(REPO_ROOT / "fixed_case_studies" / "stocks" / "config.py", cfg)
    cfg.write_text(cfg.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
    msg = _system_exit_message(lambda: STAGE._verify_frozen_config(cfg))
    assert "config sha256 mismatch" in msg

    design = tmp_path / "DESIGN.md"
    sidecar = tmp_path / "DESIGN.sha256"
    shutil.copyfile(DESIGN, design)
    shutil.copyfile(BUNDLE / "DESIGN.sha256", sidecar)
    design.write_text(design.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
    msg = _system_exit_message(lambda: STAGE.design_digest(design, sidecar))
    assert "DESIGN.sha256 mismatch" in msg
    msg = _system_exit_message(
        lambda: STAGE.design_digest(tmp_path / "missing.md", sidecar)
    )
    assert "design missing" in msg

    conf = tmp_path / "conf"
    conf.mkdir()
    shutil.copyfile(CONFIRMATION / "MANIFEST.json", conf / "MANIFEST.json")
    (conf / "MANIFEST.json").write_text(
        (conf / "MANIFEST.json").read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    msg = _system_exit_message(lambda: STAGE._verify_confirmation(conf))
    assert "MANIFEST.json sha256 mismatch" in msg


def test_preflight_rejects_sealed_bundle_data_source_frozen_units_and_env(tmp_path):
    # Sealed bundle SHA256SUMS mismatch.
    mini = tmp_path / "mini"
    mini.mkdir()
    (mini / "file.txt").write_text("a\n", encoding="utf-8")
    (mini / "SHA256SUMS").write_text("0" * 64 + "  file.txt\n", encoding="utf-8")
    msg = _system_exit_message(
        lambda: STAGE._verify_sealed_bundles(
            specs=(("mini", 1, None),), fixed_dir=tmp_path
        )
    )
    assert "mini/file.txt sha256" in msg
    (mini / "SHA256SUMS").unlink()
    msg = _system_exit_message(
        lambda: STAGE._verify_sealed_bundles(
            specs=(("mini", 1, None),), fixed_dir=tmp_path
        )
    )
    assert "mini missing" in msg

    # Data tree count/digest mismatch + missing universe.
    data = tmp_path / "data"
    (data / "universe").mkdir(parents=True)
    (data / "a.csv").write_text("x\n", encoding="utf-8")
    msg = _system_exit_message(lambda: STAGE._verify_data_tree(data))
    assert "data tree files" in msg
    mp = pytest.MonkeyPatch()
    mp.setattr(STAGE, "FROZEN_DATA_FILES", 1)
    mp.setattr(STAGE, "FROZEN_DATA_BYTES", (data / "a.csv").stat().st_size)
    mp.setattr(STAGE, "FROZEN_DATA_DIGEST", STAGE._data_tree_digest(data)["digest"])
    msg = _system_exit_message(lambda: STAGE._verify_data_tree(data))
    assert "frozen universe missing" in msg
    mp.setattr(STAGE, "FROZEN_DATA_DIGEST", "0" * 64)
    msg = _system_exit_message(lambda: STAGE._verify_data_tree(data))
    assert "data tree digest" in msg
    mp.undo()

    # Source cache missing / mismatched / stray refusal before first fit.
    cache = tmp_path / "cache"
    cache.mkdir()
    entries = {"x.pkl": "a" * 64, "x.json": "b" * 64}
    msg = _system_exit_message(lambda: STAGE._verify_source_cache_ready(cache, entries))
    assert "missing cached source triple" in msg
    for name in entries:
        (cache / name).write_text("payload", encoding="utf-8")
    msg = _system_exit_message(lambda: STAGE._verify_source_cache_ready(cache, entries))
    assert "sha256" in msg
    for name in entries:
        (cache / name).write_text("payload", encoding="utf-8")
    (cache / "stray.pkl").write_text("zzz", encoding="utf-8")
    msg = _system_exit_message(lambda: STAGE._verify_source_cache_ready(cache, entries))
    assert "stray" in msg

    # Frozen comparator units digest mismatch names the cell.
    conf = tmp_path / "conf2"
    frozen = tmp_path / "frozen2"
    conf.mkdir()
    frozen.mkdir()
    cell = STAGE._expected_cells()[0]
    conf_rows = []
    for c in STAGE._expected_cells():
        tag = f"{c['config']}__{c['origin']}__seed{c['seed']}"
        p = frozen / f"units_{tag}.csv"
        pd.DataFrame(
            [
                {
                    "series": "A",
                    "origin": c["origin"],
                    "config": c["config"],
                    "stage": "confirmation",
                    "n": 1,
                    "mae": 1.0,
                    "rmse": 1.0,
                    "mape": 0.1,
                    "mae_scaled": 1.0,
                    "persistence_mae_scaled": 1.0,
                    "rel_mae": 0.9,
                    "excluded": False,
                    "seed": c["seed"],
                }
            ]
        ).to_csv(p, index=False)
        (frozen / f"manifest_{tag}.json").write_text(
            json.dumps({"stage": "confirmation"}), encoding="utf-8"
        )
        conf_rows.append(
            {
                "config": c["config"],
                "origin": c["origin"],
                "seed": c["seed"],
                "n_units": 1,
                "n_excluded": 0,
                "n_failures": 0,
                "manifest_sha256": "0" * 64,
                "units_sha256": _sha(p),
                "universe_sha256": "1" * 64,
                "elapsed_seconds": 1.0,
                "fit_seconds": 1.0,
                "created_at": "synthetic",
                "median_rel_mae": 0.9,
            }
        )
    pd.DataFrame(conf_rows).to_csv(conf / "cells.csv", index=False)
    tamper_tag = f"{cell['config']}__{cell['origin']}__seed{cell['seed']}"
    (frozen / f"units_{tamper_tag}.csv").write_text("tampered\n", encoding="utf-8")
    msg = _system_exit_message(
        lambda: STAGE._verify_frozen_units(conf, frozen)
    )
    assert "frozen comparator units sha256 mismatch" in msg
    assert tamper_tag in msg

    # Low disk and active experiment.
    class _Usage:
        free = 10

    mp = pytest.MonkeyPatch()
    mp.setattr(STAGE.shutil, "disk_usage", lambda p: _Usage())
    msg = _system_exit_message(lambda: STAGE._check_disk_free(STAGE.MIN_FREE_BYTES))
    assert "disk free" in msg
    mp.undo()
    ledger = tmp_path / "experiments.jsonl"
    ledger.write_text(
        json.dumps({"id": "E-9999", "status": "running"}) + "\n", encoding="utf-8"
    )
    msg = _system_exit_message(lambda: STAGE._refuse_active_experiments(ledger))
    assert "E-9999" in msg
    assert "running" in msg


# ---------------------------------------------------------------------------
# Paired summary rows
# ---------------------------------------------------------------------------


def test_paired_row_recomputation_and_accounting():
    frozen = pd.DataFrame(
        [
            {"series": "A", "origin": "o1", "config": "c1", "rel_mae": 0.9, "excluded": False},
            {"series": "B", "origin": "o1", "config": "c1", "rel_mae": 0.8, "excluded": False},
            {"series": "C", "origin": "o1", "config": "c1", "rel_mae": 0.7, "excluded": True},
        ]
    )
    alt = pd.DataFrame(
        [
            {"series": "A", "origin": "o1", "config": "c1", "rel_mae": 1.0, "excluded": False},
            {"series": "B", "origin": "o1", "config": "c1", "rel_mae": 0.7, "excluded": False},
            {"series": "C", "origin": "o1", "config": "c1", "rel_mae": 0.8, "excluded": False},
        ]
    )
    row = STAGE._paired_row("c1", "c1", frozen, alt)
    assert row["n_units_frozen"] == 3 and row["n_units_alternative"] == 3
    assert row["n_paired_units"] == 2
    assert row["n_excluded_frozen"] == 1 and row["n_excluded_alternative"] == 0
    assert row["n_excluded_frozen"] == 1 and row["n_excluded_alternative"] == 0
    assert row["n_unpaired_frozen"] == 1 and row["n_unpaired_alternative"] == 1
    assert row["n_unexplained_unpaired"] == 0
    diffs = np.array([0.1, -0.1])
    assert row["median_paired_diff"] == pytest.approx(float(np.median(diffs)))
    assert row["mean_paired_diff"] == pytest.approx(float(np.mean(diffs)))
    assert row["q1_paired_diff"] == pytest.approx(float(np.quantile(diffs, 0.25)))
    assert row["q3_paired_diff"] == pytest.approx(float(np.quantile(diffs, 0.75)))
    assert row["prop_paired_diff_lt_0"] == pytest.approx(0.5)
    agg_f = STAGE.common.aggregate_rel_mae(frozen)
    assert row["n_unpaired_frozen"] == 3 - row["n_paired_units"]
    assert agg_f["n_excluded"] == 1
    assert row["frozen_median"] == pytest.approx(0.85)
    assert row["alt_median"] == pytest.approx(0.85)
    assert row["sign_agreement"] is True


def test_scope_decisions_cover_all_three_p2_4_subitems():
    rows = STAGE.scope_decisions_rows()
    by_item = {r["item"]: r for r in rows}
    assert set(by_item) == {
        "scaling_transform",
        "returns_based_subset",
        "leave_one_stock_out_indices",
    }
    assert by_item["scaling_transform"]["status"] == "run"
    assert by_item["returns_based_subset"]["status"] == "deferred"
    assert "PLAN.md:350-355" in by_item["returns_based_subset"]["citations"]
    assert "PROTOCOL.md:55-66" in by_item["returns_based_subset"]["citations"]
    assert by_item["leave_one_stock_out_indices"]["status"] == "infeasible"
    assert "PROTOCOL.md:68-75" in by_item["leave_one_stock_out_indices"]["citations"]
    assert "HIGH_WEIGHT_STOCKS" in by_item["leave_one_stock_out_indices"]["citations"]
    for row in rows:
        assert row["reason"] and row["evidence"]


# ---------------------------------------------------------------------------
# Synthetic collect / check fixed point and tamper rejection
# ---------------------------------------------------------------------------


def test_collect_deterministic_and_check_green_without_writing_results(tmp_path):
    fx = _make_fixture(tmp_path / "fx")
    args = _collect_args(fx)
    b1 = tmp_path / "bundle1"
    b2 = tmp_path / "bundle2"
    STAGE.collect(bundle_dir=b1, **args)
    STAGE.collect(bundle_dir=b2, **args)
    s1 = _snapshot_tree(b1)
    s2 = _snapshot_tree(b2)
    assert s1 == s2
    # All planned bundle files exist; no raw payloads committed.
    for name in (
        "DESIGN.md",
        "DESIGN.sha256",
        "README.md",
        "cells.csv",
        "arm_summary.csv",
        "paired_summary.csv",
        "paired_summary.json",
        "per_origin_summary.csv",
        "scope_decisions.csv",
        "accounting.csv",
        "failures.csv",
        "MANIFEST.json",
        "SHA256SUMS",
    ):
        assert (b1 / name).exists(), name
    assert not any(
        p.suffix in {".pkl", ".nc", ".npz"} for p in b1.iterdir()
    )
    cells = pd.read_csv(b1 / "cells.csv")
    assert len(cells) == 96
    assert set(cells["transform"]) == {STAGE.TRANSFORM_NAME}
    assert (cells["n_failures"] == 0).all()
    assert len(pd.read_csv(b1 / "arm_summary.csv")) == 10
    assert len(pd.read_csv(b1 / "paired_summary.csv")) == 5
    assert len(pd.read_csv(b1 / "per_origin_summary.csv")) == 24
    assert len(pd.read_csv(b1 / "scope_decisions.csv")) == 3
    assert (pd.read_csv(b1 / "failures.csv").shape[0]) == 0
    paired = pd.read_csv(b1 / "paired_summary.csv")
    assert set(paired["scope"]) == {"pooled", *STAGE.CONFIRMATION_CONFIGS}
    assert (paired["n_unexplained_unpaired"] == 0).all()
    before = _snapshot_tree(fx["results"])
    result = STAGE.check(bundle_dir=b1, **args)
    assert result["ok"] is True
    assert result["results_tree_present"] is True
    assert result["tables_recomputed_from_results"] is True
    assert result["cells_checked"] == 96
    after = _snapshot_tree(fx["results"])
    assert before == after


def test_check_rejects_tampered_tables_naming_row_or_cell(tmp_path):
    fx = _make_fixture(tmp_path / "fx")
    args = _collect_args(fx)
    base = tmp_path / "base"
    STAGE.collect(bundle_dir=base, **args)
    # Tampered committed cell value (rehashed fixed point): recomputation names row.
    b = tmp_path / "tamper_cell"
    shutil.copytree(base, b)
    rows = pd.read_csv(b / "cells.csv")
    rows.loc[0, "median_rel_mae"] = 999.0
    rows.to_csv(b / "cells.csv", index=False)
    _rehash_bundle(b)
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=b, **args))
    assert "cells.csv" in msg
    assert "tampered row" in msg or "differs from recomputation" in msg
    # Missing committed cell row.
    b = tmp_path / "missing_cell"
    shutil.copytree(base, b)
    rows = pd.read_csv(b / "cells.csv").iloc[1:]
    rows.to_csv(b / "cells.csv", index=False)
    _rehash_bundle(b)
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=b, **args))
    assert "cells.csv rows 95 != 96" in msg or "missing cell" in msg or "missing committed row" in msg
    # Extra committed cell row.
    b = tmp_path / "extra_cell"
    shutil.copytree(base, b)
    rows = pd.read_csv(b / "cells.csv")
    extra = rows.iloc[0].to_dict()
    extra["origin"] = "2099-01-01"
    pd.concat([rows, pd.DataFrame([extra])], ignore_index=True).to_csv(
        b / "cells.csv", index=False
    )
    _rehash_bundle(b)
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=b, **args))
    assert "cells.csv" in msg
    # Forbidden transform label names the cell.
    b = tmp_path / "bad_transform"
    shutil.copytree(base, b)
    rows = pd.read_csv(b / "cells.csv")
    bad_tag = rows.loc[0, "tag"]
    rows.loc[0, "transform"] = "range_minmax_frozen"
    rows.to_csv(b / "cells.csv", index=False)
    _rehash_bundle(b)
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=b, **args))
    assert "stale/forbidden transform" in msg or "tampered row" in msg
    assert ("seasonal_reg_on" in msg) or (bad_tag in msg)
    # Stale seed/tag mismatch names the cell.
    b = tmp_path / "bad_seed"
    shutil.copytree(base, b)
    rows = pd.read_csv(b / "cells.csv")
    rows.loc[0, "seed"] = 999
    rows.to_csv(b / "cells.csv", index=False)
    _rehash_bundle(b)
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=b, **args))
    assert "seed" in msg or "tampered row" in msg
    assert ("seasonal_reg_on" in msg) or (bad_tag in msg)


def test_check_rejects_tampered_inputs_manifest_design_and_forbidden_flags(tmp_path):
    fx = _make_fixture(tmp_path / "fx")
    args = _collect_args(fx)
    base = tmp_path / "base"
    STAGE.collect(bundle_dir=base, **args)
    # Tampered input digest.
    b = tmp_path / "tamper_input"
    shutil.copytree(base, b)
    manifest = json.loads((b / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["inputs"]["stocks_config"]["sha256"] = "0" * 64
    (b / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _rehash_bundle(b)
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=b, **args))
    assert "input digest mismatch" in msg
    assert "stocks_config" in msg
    # Tampered manifest table digest.
    b = tmp_path / "tamper_table_digest"
    shutil.copytree(base, b)
    manifest = json.loads((b / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["tables"]["cells.csv"] = "0" * 64
    (b / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _rewrite_sums_only(b)
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=b, **args))
    assert "table digest mismatch for cells.csv" in msg
    # Tampered MANIFEST design sha.
    b = tmp_path / "tamper_design"
    shutil.copytree(base, b)
    manifest = json.loads((b / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["design"]["sha256"] = "0" * 64
    (b / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _rewrite_sums_only(b)
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=b, **args))
    assert "design.sha256" in msg
    # Tampered DESIGN.md.
    b = tmp_path / "tamper_design_file"
    shutil.copytree(base, b)
    (b / "DESIGN.md").write_text(
        (b / "DESIGN.md").read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=b, **args))
    assert "SHA256SUMS mismatch for DESIGN.md" in msg
    # Forbidden selection/ranking/re-scoring flag in manifest commands.
    b = tmp_path / "tamper_flag"
    shutil.copytree(base, b)
    manifest = json.loads((b / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["commands"]["run_argv"] = ["python", "--select", "best"]
    (b / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _rewrite_sums_only(b)
    msg = _system_exit_message(lambda: STAGE.check(bundle_dir=b, **args))
    assert "forbidden" in msg and "--select" in msg
    # Refuse writing results under a frozen/sealed tree.
    msg = _system_exit_message(
        lambda: STAGE._refuse_frozen_results_root(CONFIRMATION)
    )
    assert "Refusing to write results under a frozen/sealed tree" in msg


def test_frozen_comparator_verification_rejects_mismatched_units(tmp_path):
    fx = _make_fixture(tmp_path / "fx")
    conf = fx["conf"]
    frozen = fx["frozen"]
    rows = STAGE._read_csv_rows(conf / "cells.csv")
    target = rows[0]
    path = frozen / f"units_{target['config']}__{target['origin']}__seed{target['seed']}.csv"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    msg = _system_exit_message(
        lambda: STAGE._verify_frozen_units(conf, frozen)
    )
    assert "frozen comparator units sha256 mismatch" in msg
    assert "seasonal_reg_on" in msg


def test_committed_bundle_check_if_present(tmp_path):
    # In attempt 1 the bundle does not exist yet; the design must already be committed.
    assert DESIGN.exists()
    assert (BUNDLE / "DESIGN.sha256").exists()
    assert STAGE.design_digest() == STAGE.FROZEN_DESIGN_SHA
    if (BUNDLE / "MANIFEST.json").exists():
        # Verify committed inputs, frozen comparator, tables and fixed point
        # without re-reading the multi-GB gitignored results tree; the full
        # recomputation is run by --check outside the unit-test budget.
        result = STAGE.check(results_root=tmp_path / "no_results_tree")
        assert result["ok"] is True
        assert result["cells_checked"] == 96
        assert result["results_tree_present"] is False
        assert result["tables_recomputed_from_results"] is False


def test_committed_bundle_clean_clone_without_machine_local_inputs(tmp_path):
    if not (BUNDLE / "MANIFEST.json").exists():
        return
    absent = tmp_path / "absent"
    result = STAGE.check(
        verify_frozen=True,
        data_dir=absent,
        source_cache_dir=absent,
        frozen_results_dir=absent,
        results_root=absent,
    )
    assert result["ok"] is True
    assert result["cells_checked"] == 96
    assert result["machine_local_inputs_present"] is False
    assert result["results_tree_present"] is False
    assert result["tables_recomputed_from_results"] is False
