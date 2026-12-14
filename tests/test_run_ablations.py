"""Tests for the T-029 negative-control sensitivity stage (05_run_ablations.py).

All tests are offline, use tiny synthetic frames under ``tmp_path`` and never
fit a model or invoke a sampler.  The frozen protocol file and the committed
DESIGN sidecar are read-only inputs; the machine-local frozen data tree is not
required (universe files and context ranges are synthesised per test).
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies import common
from fixed_case_studies.stocks import config as stock_config
from fixed_case_studies.stocks import runner

STAGE = importlib.import_module("fixed_case_studies.stocks.05_run_ablations")
ORIGINS = STAGE.frozen_origins()


# ---------------------------------------------------------------------------
# Synthetic fixtures (no sampler, no real data tree)
# ---------------------------------------------------------------------------


def _make_data_dir(tmp_path: Path, missing_universe: dict | None = None) -> Path:
    data_dir = tmp_path / "data"
    universe_dir = data_dir / "universe"
    universe_dir.mkdir(parents=True, exist_ok=True)
    missing_universe = missing_universe or {}
    for origin in ORIGINS:
        missing = set(missing_universe.get(origin, set()))
        tickers = [t for t in stock_config.HIGH_WEIGHT_STOCKS if t not in missing]
        pd.DataFrame(
            {
                "ticker": tickers,
                "origin": origin,
                "universe_rule": "members_at_origin",
                "date_added": "2000-01-01",
            }
        ).to_csv(universe_dir / f"universe_{origin}.csv", index=False)
    return data_dir


def _patch_env(monkeypatch, tmp_path: Path, data_dir: Path) -> None:
    monkeypatch.setattr(STAGE, "DATA_DIR", data_dir)
    monkeypatch.setattr(
        STAGE,
        "_context_train_range",
        lambda origin, ticker, data_dir=None: (10.0, 20.0),
    )
    monkeypatch.setattr(
        STAGE,
        "data_digest",
        lambda: {
            "digest": STAGE.FROZEN_DATA_DIGEST,
            "files": STAGE.FROZEN_DATA_FILES,
            "bytes": STAGE.FROZEN_DATA_BYTES,
            "digest_recipe": STAGE.FROZEN_DATA_DIGEST_RECIPE,
            "sha256_sidecar": "0" * 64,
        },
    )
    monkeypatch.setattr(STAGE, "_default_artifact_dir", lambda: tmp_path / "artifacts")


def _make_run(
    tmp_path: Path,
    monkeypatch,
    *,
    missing_universe: dict | None = None,
    missing_data: dict | None = None,
) -> dict:
    data_dir = _make_data_dir(tmp_path, missing_universe)
    _patch_env(monkeypatch, tmp_path, data_dir)
    missing_data = missing_data or {}
    run_root = tmp_path / "results" / "negative_control"
    plan = STAGE.build_plan(run_root)
    for cell in plan["cells"]:
        out_dir = STAGE.arm_dir(run_root, cell["config"])
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = cell["tag"]
        missing_series = set(missing_data.get(cell["origin"], []))
        rows = []
        for j, series in enumerate(cell["targets"]):
            if series in missing_series:
                continue
            base = 1.0 + 0.001 * j + 0.0001 * cell["origin_index"]
            rel = base if cell["config"] == "transfer_gold" else base + 0.1
            rows.append(
                {
                    "series": series,
                    "origin": cell["origin"],
                    "config": cell["config"],
                    "stage": STAGE.STAGE,
                    "n": 5,
                    "mae": rel,
                    "rmse": rel,
                    "mape": rel,
                    "mae_scaled": rel,
                    "persistence_mae_scaled": 1.0,
                    "rel_mae": rel,
                    "excluded": False,
                    "seed": int(cell["seed"]),
                }
            )
        units = pd.DataFrame(rows)
        units_path = out_dir / f"units_{tag}.csv"
        units.to_csv(units_path, index=False)
        forecasts_path = out_dir / f"forecasts_{tag}.csv"
        pd.DataFrame({"ds": ["2023-01-01"], "yhat_0": [1.0]}).to_csv(
            forecasts_path, index=False
        )
        manifest = {
            "artifact_schema": "vangja-fixed-case-studies-1.1",
            "study": "stocks",
            "stage": STAGE.STAGE,
            "origin": cell["origin"],
            "config": cell["config"],
            "seed": int(cell["seed"]),
            "commit": "test",
            "fit_info": {},
            "aggregate": common.aggregate_rel_mae(units),
            "n_units": len(units),
            "files": {
                "forecasts": forecasts_path.name,
                "units": units_path.name,
            },
            "extra": {
                "context": cell["context"],
                "source_method": "nuts",
                "availability": {
                    "universe_rule": "members_at_origin",
                    "n_requested": len(cell["targets"]),
                    "n_available_train_and_test": len(rows),
                    "n_missing_train_or_test": len(missing_series),
                    "n_used": len(rows),
                    "missing_from_train_or_test": sorted(missing_series),
                    "min_train_obs": stock_config.MIN_TRAIN_OBS,
                },
            },
        }
        common.save_json(out_dir / f"manifest_{tag}.json", manifest)
    # Source-cache triples for both arms.
    for arm in STAGE.ARMS:
        cache_dir = STAGE.arm_dir(run_root, arm) / "source_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for origin in plan["origins"]:
            seed = int(runner.source_seed_for(origin))
            paths = STAGE._source_cache_paths(cache_dir, origin, seed)
            paths["pkl"].write_bytes(f"pkl-{arm}-{origin}".encode())
            paths["json"].write_text('{"ds_min": "2019-01-01T00:00:00", "ds_max": "2022-12-31T00:00:00"}')
            common.save_json(
                paths["fit_info"],
                {
                    "method": "nuts",
                    "random_seed": seed,
                    "target_accept": 0.9,
                    "mcmc_diagnostics": {
                        "n_chains": 2,
                        "n_draws": 500,
                        "n_params": 46,
                        "max_r_hat": 1.2,
                        "min_ess_bulk": 10.0,
                        "min_ess_tail": 20.0,
                        "min_bfmi": 0.6,
                        "n_divergences": 0,
                        "n_max_tree_depth_hits": 980,
                        "n_params_r_hat_above_1.01": 30,
                        "n_params_ess_bulk_below_400": 40,
                    },
                },
            )
    return {"run_root": run_root, "plan": plan, "data_dir": data_dir}


def _resync_bundle_seal(bundle_dir: Path) -> str:
    """Recompute MANIFEST.files/README manifest-sha/SHA256SUMS after a tamper.

    Simulates a coordinated rewrite of the fixed-point files so a test can
    reach the recomputation check rather than stopping at the flat checksum.
    """
    manifest_path = bundle_dir / "MANIFEST.json"
    manifest = common.load_json(manifest_path)
    skip = {"README.md", "MANIFEST.json", "SHA256SUMS"}
    manifest["files"] = {
        p.name: STAGE._sha256(p)
        for p in sorted(bundle_dir.iterdir())
        if p.is_file() and p.name not in skip
    }
    STAGE._atomic_write_json(manifest_path, manifest)
    new_sha = STAGE._sha256(manifest_path)
    readme = (bundle_dir / "README.md").read_text()
    old_sha = re.search(r"MANIFEST\.json sha256: `([0-9a-f]{64})`", readme).group(1)
    (bundle_dir / "README.md").write_text(readme.replace(old_sha, new_sha))
    files = sorted(
        p for p in bundle_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"
    )
    (bundle_dir / "SHA256SUMS").write_text(
        "\n".join(f"{STAGE._sha256(p)}  {p.name}" for p in files) + "\n"
    )
    return new_sha


def _minimal_plan(origins: list[str], targets_by_origin: dict) -> dict:
    cells = []
    index = 0
    for arm_index, arm in enumerate(STAGE.ARMS):
        for origin_index, origin in enumerate(origins):
            seed = int(runner.seed_for(origin_index, arm_index))
            cells.append(
                {
                    "cell_index": index,
                    "config": arm,
                    "arm_index": arm_index,
                    "origin": origin,
                    "origin_index": origin_index,
                    "seed": seed,
                    "source_seed": int(runner.source_seed_for(origin)),
                    "context": STAGE.CONTEXTS[arm],
                    "tag": STAGE.cell_tag(arm, origin, seed),
                    "targets": sorted(
                        set(targets_by_origin[origin])
                        & set(stock_config.HIGH_WEIGHT_STOCKS)
                    ),
                    "n_targets": len(
                        set(targets_by_origin[origin])
                        & set(stock_config.HIGH_WEIGHT_STOCKS)
                    ),
                    "missing_from_universe": sorted(
                        set(stock_config.HIGH_WEIGHT_STOCKS)
                        - set(targets_by_origin[origin])
                    ),
                }
            )
            index += 1
    return {
        "origins": origins,
        "arms": list(STAGE.ARMS),
        "cells": cells,
        "n_cells": len(cells),
        "n_arms": 2,
        "n_origins": len(origins),
    }


def _minimal_units() -> pd.DataFrame:
    rows = []
    origins = ["2023-01-01", "2023-07-01"]
    series = ["AAPL", "MSFT"]
    for origin_index, origin in enumerate(origins):
        for j, ticker in enumerate(series):
            base = 1.0 + 0.01 * j + 0.1 * origin_index
            rows.append(
                {
                    "series": ticker,
                    "origin": origin,
                    "config": "transfer_gold",
                    "stage": STAGE.STAGE,
                    "n": 5,
                    "mae": base,
                    "rmse": base,
                    "mape": base,
                    "mae_scaled": base,
                    "persistence_mae_scaled": 1.0,
                    "rel_mae": base,
                    "excluded": False,
                    "seed": 42 + origin_index * 100,
                }
            )
            rows.append(
                {
                    "series": ticker,
                    "origin": origin,
                    "config": "transfer_gold_smp",
                    "stage": STAGE.STAGE,
                    "n": 5,
                    "mae": base + 0.2,
                    "rmse": base + 0.2,
                    "mape": base + 0.2,
                    "mae_scaled": base + 0.2,
                    "persistence_mae_scaled": 1.0,
                    "rel_mae": base + 0.2,
                    "excluded": False,
                    "seed": 43 + origin_index * 100,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plan / design pre-registration
# ---------------------------------------------------------------------------


class TestPlan:
    def test_plan_is_frozen_2x24_panel_with_seeds_and_dirs(self, tmp_path, monkeypatch):
        data_dir = _make_data_dir(tmp_path)
        _patch_env(monkeypatch, tmp_path, data_dir)
        plan = STAGE.build_plan(tmp_path / "results" / "negative_control")
        assert plan["n_cells"] == 48
        assert plan["n_arms"] == 2
        assert plan["n_origins"] == 24
        assert plan["arms"] == ["transfer_gold", "transfer_gold_smp"]
        assert plan["origins"] == ORIGINS
        assert plan["stage"] == "negative_control"
        assert plan["horizon_days"] == 365
        assert plan["high_weight_stocks"] == list(stock_config.HIGH_WEIGHT_STOCKS)
        assert "SELECTED_CONFIG" not in json.dumps(plan)
        assert plan["save_uncertainty"] is False
        for cell in plan["cells"]:
            assert cell["targets"] == sorted(stock_config.HIGH_WEIGHT_STOCKS)
            assert cell["seed"] == int(runner.seed_for(cell["origin_index"], cell["arm_index"]))
            assert cell["source_seed"] == int(runner.source_seed_for(cell["origin"]))
            assert cell["context"] == STAGE.CONTEXTS[cell["config"]]
            assert cell["tag"] == f"{cell['config']}__{cell['origin']}__seed{cell['seed']}"
            assert cell["n_targets"] == 12
        gold = [c for c in plan["cells"] if c["config"] == "transfer_gold"]
        smp = [c for c in plan["cells"] if c["config"] == "transfer_gold_smp"]
        assert [c["seed"] for c in gold[:3]] == [42, 142, 242]
        assert [c["seed"] for c in smp[:3]] == [43, 143, 243]
        assert plan["arm_dirs"]["transfer_gold"]["source_cache"] != plan["arm_dirs"][
            "transfer_gold_smp"
        ]["source_cache"]
        assert plan["arm_dirs"]["transfer_gold"]["out_dir"] != plan["arm_dirs"][
            "transfer_gold_smp"
        ]["out_dir"]

    def test_plan_missing_high_weight_ticker_is_recorded_not_dropped(self, tmp_path, monkeypatch):
        missing = {ORIGINS[0]: {"AAPL"}}
        data_dir = _make_data_dir(tmp_path, missing_universe=missing)
        _patch_env(monkeypatch, tmp_path, data_dir)
        plan = STAGE.build_plan(tmp_path / "results" / "negative_control")
        first = [c for c in plan["cells"] if c["origin"] == ORIGINS[0]]
        assert len(first) == 2
        for cell in first:
            assert cell["n_targets"] == 11
            assert "AAPL" not in cell["targets"]
            assert cell["missing_from_universe"] == ["AAPL"]
        others = [c for c in plan["cells"] if c["origin"] == ORIGINS[1]]
        assert all(c["n_targets"] == 12 for c in others)

    def test_write_plan_is_deterministic_and_fits_nothing(self, tmp_path, monkeypatch):
        data_dir = _make_data_dir(tmp_path)
        _patch_env(monkeypatch, tmp_path, data_dir)
        results_root = tmp_path / "results" / "negative_control"

        def fail_if_called(*args, **kwargs):
            raise AssertionError("plan/write_plan must not fit or call run_cell")

        monkeypatch.setattr(runner, "run_cell", fail_if_called)
        plan_dir = tmp_path / "plan"
        first = STAGE.write_plan(plan_dir, results_root=results_root)
        bytes_one = {
            name: (plan_dir / name).read_bytes()
            for name in ("plan.json", "plan_manifest.json")
        }
        second = STAGE.write_plan(plan_dir, results_root=results_root)
        assert first["plan_sha256"] == second["plan_sha256"]
        assert first["manifest_sha256"] == second["manifest_sha256"]
        assert bytes_one == {
            name: (plan_dir / name).read_bytes()
            for name in ("plan.json", "plan_manifest.json")
        }
        manifest = common.load_json(plan_dir / "plan_manifest.json")
        assert manifest["counts"]["cells"] == 48
        assert manifest["counts"]["arms"] == 2
        assert manifest["counts"]["origins"] == 24
        assert manifest["counts"]["units_expected"] == 576
        assert manifest["design"]["sha256"] == STAGE.design_digest()
        assert manifest["code"]["config_sha256"] == STAGE.FROZEN_CONFIG_SHA
        assert manifest["seeds"]["cell_seeds"][0] == 42
        assert len(set(manifest["seeds"]["source_seeds"])) == 24
        # Writes only plan.json + plan_manifest.json under plan_dir; nothing
        # created under the results root.
        assert sorted(p.name for p in plan_dir.iterdir()) == [
            "plan.json",
            "plan_manifest.json",
        ]
        assert not results_root.exists()

    def test_no_horizon_or_max_stocks_overrides(self):
        for flag in ("--horizon-days", "--max-stocks"):
            with pytest.raises(SystemExit):
                STAGE.parse_args(["--run", flag, "30"])
        assert STAGE.BOOTSTRAP_ITER == 2000
        assert STAGE.BOOTSTRAP_SEED == 0


# ---------------------------------------------------------------------------
# Availability accounting
# ---------------------------------------------------------------------------


class TestAvailability:
    def test_missing_ticker_recorded_not_dropped(self, tmp_path, monkeypatch):
        data_dir = _make_data_dir(tmp_path, missing_universe={ORIGINS[0]: {"AAPL"}})
        _patch_env(monkeypatch, tmp_path, data_dir)
        run_root = tmp_path / "run"
        plan = STAGE.build_plan(run_root)
        origin = ORIGINS[0]
        manifest = {
            "extra": {
                "context": "GC=F",
                "availability": {
                    "n_requested": 11,
                    "n_available_train_and_test": 10,
                    "n_used": 10,
                    "missing_from_train_or_test": ["MSFT"],
                },
            }
        }
        rows = STAGE._availability_rows(
            plan,
            {f"transfer_gold|{origin}": manifest, f"transfer_gold_smp|{origin}": manifest},
        )
        row = next(r for r in rows if r["origin"] == origin)
        assert row["n_high_weight_frozen"] == 12
        assert row["n_in_universe"] == 11
        assert row["n_requested"] == 11
        assert row["n_used"] == 10
        assert row["n_missing"] == 2
        assert row["missing_from_universe"] == "AAPL"
        assert row["missing_from_train_or_test"] == "MSFT"
        assert row["context_train_min_transfer_gold"] == 10.0
        assert row["context_train_max_transfer_gold_smp"] == 20.0
        assert len(rows) == 24

    def test_arm_availability_mismatch_refused(self, tmp_path, monkeypatch):
        data_dir = _make_data_dir(tmp_path)
        _patch_env(monkeypatch, tmp_path, data_dir)
        plan = STAGE.build_plan(tmp_path / "run")
        origin = ORIGINS[0]
        good = {"extra": {"availability": {"n_used": 12, "missing_from_train_or_test": []}}}
        bad = {"extra": {"availability": {"n_used": 11, "missing_from_train_or_test": ["MSFT"]}}}
        with pytest.raises(SystemExit, match=origin):
            STAGE._availability_rows(
                plan,
                {f"transfer_gold|{origin}": good, f"transfer_gold_smp|{origin}": bad},
            )


# ---------------------------------------------------------------------------
# Report recomputation / context exclusion
# ---------------------------------------------------------------------------


class TestReports:
    def test_reports_recompute_from_units_via_common(self):
        origins = ["2023-01-01", "2023-07-01"]
        plan = _minimal_plan(
            origins,
            {origin: list(stock_config.HIGH_WEIGHT_STOCKS[:2]) for origin in origins},
        )
        units = _minimal_units()
        failures = pd.DataFrame(columns=STAGE.FAILURE_COLUMNS)
        reports = STAGE.build_reports(units, failures, plan)
        summary = reports["summary_by_arm"]
        for _, row in summary.iterrows():
            expected = common.aggregate_rel_mae(units[units["config"] == row["config"]])
            assert row["median"] == pytest.approx(expected["median"])
            assert row["mean"] == pytest.approx(expected["mean"])
            assert row["q1"] == pytest.approx(expected["q1"])
            assert row["q3"] == pytest.approx(expected["q3"])
            assert row["prop_below_1"] == pytest.approx(expected["prop_below_1"])
            assert int(row["n_units"]) == expected["n_units"]
            assert int(row["n_excluded"]) == expected["n_excluded"]
            assert int(row["n_failures"]) == 0
        paired_expected, summary_expected = common.paired_transfer_comparison(
            units,
            "transfer_gold",
            "transfer_gold_smp",
            stage_filter=STAGE.STAGE,
            n_iter=STAGE.BOOTSTRAP_ITER,
            seed=STAGE.BOOTSTRAP_SEED,
        )
        paired = reports["paired"]
        assert len(paired) == 4
        assert paired["diff_rel_mae"].tolist() == pytest.approx(
            paired_expected["diff_rel_mae"].tolist()
        )
        js = reports["paired_summary"]
        assert js["n_paired_units"] == 4
        assert js["median_paired_diff"] == pytest.approx(summary_expected["median_paired_diff"])
        assert js["median_paired_diff"] == pytest.approx(-0.2)
        assert js["negative_transfer_rate"] == pytest.approx(0.0)
        assert js["prop_units_transfer_better"] == pytest.approx(1.0)
        assert js["ci_2p5"] == pytest.approx(-0.2)
        assert js["ci_97p5"] == pytest.approx(-0.2)
        assert js["label"] == "descriptive_only"
        assert js["formal_significance_claim"] is False
        assert js["bootstrap"]["iterations"] == 2000
        assert js["bootstrap"]["seed"] == 0
        assert js["bootstrap"]["n_origin_blocks"] == 2
        assert js["arms"]["transfer"] == "transfer_gold"
        assert js["arms"]["comparator"] == "transfer_gold_smp"
        assert "transfer_gold rel_mae - transfer_gold_smp rel_mae" in js["diff_definition"]
        assert js["arm_accounting"]["n_paired_units"] == 4
        assert js["arm_accounting"]["n_dropped_unpaired"] == 0
        assert len(reports["per_origin_summary"]) == 2
        assert len(reports["per_origin_block_summary"]) == 2
        per_stock = reports["per_stock_summary"]
        assert set(per_stock["series"]) == set(stock_config.HIGH_WEIGHT_STOCKS)
        present = per_stock[per_stock["n_paired_units"] > 0]
        assert set(present["series"]) == {"AAPL", "MSFT"}
        assert set(reports["per_origin_block_summary"]["origin_block"]) == {
            "2023-H1",
            "2023-H2",
        }

    def test_dropped_unpaired_units_are_counted(self):
        origins = ["2023-01-01"]
        plan = _minimal_plan(
            origins,
            {origins[0]: list(stock_config.HIGH_WEIGHT_STOCKS[:2])},
        )
        units = _minimal_units()
        units = units[units["origin"] == origins[0]]
        # Drop MSFT from the S&P arm: present/non-excluded in only one arm.
        units = units[~((units["config"] == "transfer_gold_smp") & (units["series"] == "MSFT"))]
        reports = STAGE.build_reports(
            units, pd.DataFrame(columns=STAGE.FAILURE_COLUMNS), plan
        )
        js = reports["paired_summary"]
        assert js["n_paired_units"] == 1
        assert js["arm_accounting"]["n_dropped_unpaired"] == 1
        assert js["arm_accounting"]["dropped_unpaired_units"] == ["MSFT|2023-01-01"]

    def test_context_series_never_enters_aggregates(self):
        units = _minimal_units()
        bad = pd.concat(
            [
                units,
                pd.DataFrame(
                    [
                        {
                            **units.iloc[0].to_dict(),
                            "series": "GC=F",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        with pytest.raises(SystemExit, match="context series"):
            STAGE.validate_no_context_units(bad)
        plan = _minimal_plan(
            ["2023-01-01"],
            {"2023-01-01": list(stock_config.HIGH_WEIGHT_STOCKS[:2])},
        )
        with pytest.raises(SystemExit, match="context series"):
            STAGE.build_reports(
                bad, pd.DataFrame(columns=STAGE.FAILURE_COLUMNS), plan
            )
        # Plan targets can never include either context ticker.
        for ctx in ("GC=F", "^GSPC"):
            assert all(ctx not in c["targets"] for c in plan["cells"])


# ---------------------------------------------------------------------------
# Context/cache isolation and checkpoints
# ---------------------------------------------------------------------------


class TestIsolationAndCheckpoints:
    def test_manifest_context_mismatch_fails_naming_cell(self, tmp_path, monkeypatch):
        env = _make_run(tmp_path, monkeypatch)
        run_root = env["run_root"]
        cell = env["plan"]["cells"][0]
        path = STAGE.cell_paths(
            STAGE.arm_dir(run_root, cell["config"]), cell["tag"]
        )["manifest"]
        manifest = common.load_json(path)
        manifest["extra"]["context"] = "^GSPC"
        common.save_json(path, manifest)
        with pytest.raises(SystemExit) as excinfo:
            STAGE.build_tables(run_root, env["plan"])
        text = str(excinfo.value)
        assert "context mismatch" in text
        assert cell["config"] in text
        assert cell["origin"] in text

    def test_cache_isolation_requires_disjoint_digests(self, tmp_path, monkeypatch):
        env = _make_run(tmp_path, monkeypatch)
        run_root = env["run_root"]
        plan = env["plan"]
        maps = STAGE._cached_source_maps(run_root, plan)
        assert set(maps) == {"transfer_gold", "transfer_gold_smp"}
        gspc_pkl = {
            e["pkl_sha256"] for e in maps["transfer_gold_smp"].values()
        }
        gcf_pkl = {e["pkl_sha256"] for e in maps["transfer_gold"].values()}
        assert not (gspc_pkl & gcf_pkl)
        origin = plan["origins"][0]
        seed = int(runner.source_seed_for(origin))
        gspc_path = STAGE._source_cache_paths(
            STAGE.arm_dir(run_root, "transfer_gold_smp") / "source_cache", origin, seed
        )["pkl"]
        gcf_path = STAGE._source_cache_paths(
            STAGE.arm_dir(run_root, "transfer_gold") / "source_cache", origin, seed
        )["pkl"]
        gcf_path.write_bytes(gspc_path.read_bytes())
        with pytest.raises(SystemExit, match="not isolated"):
            STAGE._cached_source_maps(run_root, plan)

    def test_source_cache_gate_checks_presence_empty_and_disjoint(self, tmp_path, monkeypatch):
        env = _make_run(tmp_path, monkeypatch)
        run_root = env["run_root"]
        plan = env["plan"]
        gspc_cache = STAGE.arm_dir(run_root, "transfer_gold_smp") / "source_cache"
        gcf_cache = tmp_path / "empty_gcf"
        gcf_cache.mkdir()
        frozen = {
            origin: {
                "fit_info_sha256": STAGE._sha256(
                    STAGE._source_cache_paths(
                        gspc_cache, origin, runner.source_seed_for(origin)
                    )["fit_info"]
                ),
                "seed": int(runner.source_seed_for(origin)),
            }
            for origin in plan["origins"]
        }
        monkeypatch.setattr(STAGE, "_confirmation_source_fit_map", lambda: frozen)
        STAGE._validate_source_cache(
            gspc_cache, gcf_cache, plan["origins"], require_gcf_empty=True
        )
        # Missing ^GSPC triple -> named error.
        missing_origin = plan["origins"][1]
        missing_path = STAGE._source_cache_paths(
            gspc_cache, missing_origin, runner.source_seed_for(missing_origin)
        )["pkl"]
        backup = missing_path.read_bytes()
        missing_path.unlink()
        with pytest.raises(SystemExit, match="incomplete"):
            STAGE._validate_source_cache(gspc_cache, gcf_cache, plan["origins"])
        missing_path.write_bytes(backup)
        # Nonempty GC=F cache refused before first fit.
        (gcf_cache / "junk.pkl").write_bytes(b"x")
        with pytest.raises(SystemExit, match="must be empty"):
            STAGE._validate_source_cache(
                gspc_cache, gcf_cache, plan["origins"], require_gcf_empty=True
            )
        (gcf_cache / "junk.pkl").unlink()
        # Same pkl digest in both caches refused.
        origin = plan["origins"][0]
        seed = int(runner.source_seed_for(origin))
        gold_pkl = STAGE._source_cache_paths(gcf_cache, origin, seed)["pkl"]
        gold_pkl.write_bytes(
            STAGE._source_cache_paths(gspc_cache, origin, seed)["pkl"].read_bytes()
        )
        with pytest.raises(SystemExit, match="not isolated"):
            STAGE._validate_source_cache(
                gspc_cache, gcf_cache, plan["origins"], require_gcf_empty=False
            )

    def test_run_skips_completed_cells_and_resumes(self, tmp_path, monkeypatch):
        data_dir = _make_data_dir(tmp_path)
        _patch_env(monkeypatch, tmp_path, data_dir)
        run_root = tmp_path / "results" / "negative_control"
        plan = STAGE.build_plan(run_root)
        tiny_cells = [
            next(c for c in plan["cells"] if c["config"] == "transfer_gold" and c["origin"] == ORIGINS[0]),
            next(c for c in plan["cells"] if c["config"] == "transfer_gold_smp" and c["origin"] == ORIGINS[0]),
        ]
        tiny_plan = {
            "origins": [tiny_cells[0]["origin"]],
            "arms": list(STAGE.ARMS),
            "cells": tiny_cells,
            "n_cells": 2,
            "n_arms": 2,
            "n_origins": 1,
            "seed_policy": plan["seed_policy"],
            "target_rule": plan["target_rule"],
        }
        monkeypatch.setattr(STAGE, "run_preflight", lambda *a, **k: {})
        monkeypatch.setattr(STAGE, "build_plan", lambda root=None: tiny_plan)
        calls: list[tuple] = []

        def fake_run_cell(
            cfg,
            origin,
            stage,
            tickers,
            *,
            seed,
            source_method,
            out_dir,
            progressbar=False,
            horizon_days=None,
            save_uncertainty=False,
        ):
            assert horizon_days is None
            assert save_uncertainty is False
            assert source_method == "nuts"
            calls.append((cfg.name, origin, seed))
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            tag = STAGE.cell_tag(cfg.name, origin, seed)
            units = pd.DataFrame(
                {
                    "series": ["AAPL"],
                    "origin": [origin],
                    "config": [cfg.name],
                    "stage": [stage],
                    "rel_mae": [1.0],
                    "excluded": [False],
                    "seed": [seed],
                }
            )
            units.to_csv(out_dir / f"units_{tag}.csv", index=False)
            pd.DataFrame({"ds": ["2023-01-01"], "yhat_0": [1.0]}).to_csv(
                out_dir / f"forecasts_{tag}.csv", index=False
            )
            common.save_json(
                out_dir / f"manifest_{tag}.json",
                {
                    "stage": stage,
                    "origin": origin,
                    "config": cfg.name,
                    "seed": seed,
                    "extra": {"context": STAGE.CONTEXTS[cfg.name]},
                },
            )
            common.progress_tick(tag)
            return units

        monkeypatch.setattr(runner, "run_cell", fake_run_cell)
        progress = tmp_path / "progress.json"
        assert STAGE.run(run_root, max_new_cells=1, progress_file=progress) == 0
        assert len(calls) == 1
        assert common.load_json(progress)["status"] == "finished"
        # Resume: first cell is skipped, second fitted, no duplicate rows.
        assert STAGE.run(run_root, max_new_cells=1, progress_file=progress) == 0
        assert len(calls) == 2
        assert STAGE.run(run_root, progress_file=progress) == 0
        assert len(calls) == 2
        payload = common.load_json(progress)
        assert payload["completed"] == 2
        assert payload["status"] == "finished"
        for cell in tiny_cells:
            out_dir = STAGE.arm_dir(run_root, cell["config"])
            units_files = list(out_dir.glob("units_*.csv"))
            assert len(units_files) == 1
            assert STAGE.cell_complete(out_dir, cell["tag"])

    def test_partial_checkpoint_is_refused(self, tmp_path, monkeypatch):
        data_dir = _make_data_dir(tmp_path)
        _patch_env(monkeypatch, tmp_path, data_dir)
        run_root = tmp_path / "results" / "negative_control"
        plan = STAGE.build_plan(run_root)
        cell = plan["cells"][0]
        out_dir = STAGE.arm_dir(run_root, cell["config"])
        out_dir.mkdir(parents=True, exist_ok=True)
        STAGE.cell_paths(out_dir, cell["tag"])["manifest"].write_text("{}")
        monkeypatch.setattr(STAGE, "run_preflight", lambda *a, **k: {})
        monkeypatch.setattr(STAGE, "build_plan", lambda root=None: {
            "origins": plan["origins"],
            "arms": list(STAGE.ARMS),
            "cells": [cell],
            "n_cells": 1,
            "n_arms": 1,
            "n_origins": 1,
        })
        with pytest.raises(SystemExit, match="partial checkpoint"):
            STAGE.run(run_root, origins=[cell["origin"]], configs=[cell["config"]])

    def test_run_enforces_gcf_gate_without_patching_preflight(self, tmp_path, monkeypatch):
        """run() passes the GC=F isolation gate through the real run_preflight."""
        data_dir = _make_data_dir(tmp_path)
        tickers_dir = data_dir / "tickers"
        tickers_dir.mkdir(parents=True, exist_ok=True)
        for ticker in (
            [stock_config.NEGATIVE_CONTROL_TICKER, stock_config.CONTEXT_TICKER]
            + list(stock_config.HIGH_WEIGHT_STOCKS)
        ):
            (tickers_dir / STAGE._safe_filename(ticker)).write_text("ds,typical_price\n")
        (data_dir / "data_sha256.json").write_text(json.dumps({"files": {}}))
        _patch_env(monkeypatch, tmp_path, data_dir)
        tree = STAGE._data_tree(data_dir)
        monkeypatch.setattr(STAGE, "FROZEN_DATA_FILES", tree["files"])
        monkeypatch.setattr(STAGE, "FROZEN_DATA_BYTES", tree["bytes"])
        monkeypatch.setattr(STAGE, "FROZEN_DATA_DIGEST", tree["digest"])
        run_root = tmp_path / "results" / "negative_control"
        plan = STAGE.build_plan(run_root)
        gspc_cache = STAGE.arm_dir(run_root, "transfer_gold_smp") / "source_cache"
        gcf_cache = STAGE.arm_dir(run_root, "transfer_gold") / "source_cache"
        gspc_cache.mkdir(parents=True)
        frozen = {}
        for origin in plan["origins"]:
            seed = int(runner.source_seed_for(origin))
            paths = STAGE._source_cache_paths(gspc_cache, origin, seed)
            paths["pkl"].write_bytes(f"gspc-pkl-{origin}".encode())
            paths["json"].write_text(json.dumps({"origin": origin}))
            paths["fit_info"].write_text(json.dumps({"method": "nuts", "origin": origin}))
            frozen[origin] = {
                "fit_info_sha256": STAGE._sha256(paths["fit_info"]),
                "seed": seed,
            }
        monkeypatch.setattr(STAGE, "_confirmation_source_fit_map", lambda: frozen)
        gold_cells = [c for c in plan["cells"] if c["config"] == "transfer_gold"]
        first, second = gold_cells[0], gold_cells[1]
        first_paths = STAGE._source_cache_paths(
            gcf_cache, first["origin"], int(first["source_seed"])
        )
        # (a) A stale GC=F triple with no completed gold cell is refused by the
        # real preflight gate (fresh run must start from an empty GC=F cache).
        gcf_cache.mkdir(parents=True, exist_ok=True)
        first_paths["pkl"].write_bytes(b"stale-gold-pkl")
        first_paths["json"].write_text(json.dumps({"origin": first["origin"]}))
        first_paths["fit_info"].write_text(
            json.dumps({"method": "nuts", "origin": first["origin"]})
        )
        with pytest.raises(SystemExit, match="GC=F source cache must be empty"):
            STAGE.run(run_root, max_new_cells=0)
        # (b) With one completed gold cell, a triple for a different origin with
        # no completed cell is still refused by run()'s stray-triple gate.
        out_dir = STAGE.arm_dir(run_root, first["config"])
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = STAGE.cell_paths(out_dir, first["tag"])
        common.save_json(
            paths["manifest"],
            {
                "stage": STAGE.STAGE,
                "config": first["config"],
                "origin": first["origin"],
                "seed": int(first["seed"]),
                "extra": {"context": STAGE.CONTEXTS[first["config"]]},
            },
        )
        paths["units"].write_text("series,origin,config\n")
        paths["forecasts"].write_text("ds,yhat_0\n")
        second_paths = STAGE._source_cache_paths(
            gcf_cache, second["origin"], int(second["source_seed"])
        )
        second_paths["pkl"].write_bytes(b"stray-gold-pkl")
        with pytest.raises(SystemExit, match="incomplete GC=F source cache without a completed cell"):
            STAGE.run(run_root, max_new_cells=0)
        # (c) Resume accepts only with the completed cell's own triple present.
        second_paths["pkl"].unlink()
        assert STAGE.run(run_root, max_new_cells=0) == 0


# ---------------------------------------------------------------------------
# Collect / check fixed point and tamper rejection
# ---------------------------------------------------------------------------


class TestCollectCheck:
    @pytest.fixture
    def bundle_env(self, tmp_path, monkeypatch):
        monkeypatch.setattr(STAGE, "BOOTSTRAP_ITER", 100)
        env = _make_run(tmp_path, monkeypatch)
        bundle_dir = tmp_path / "bundle"
        manifest = STAGE.collect(
            env["run_root"], bundle_dir, run_command="uv run python 05_run_ablations.py --run --resume"
        )
        env.update({"bundle_dir": bundle_dir, "manifest": manifest})
        return env

    def test_collect_builds_thin_bundle_and_check_passes(self, bundle_env):
        env = bundle_env
        bundle_dir = env["bundle_dir"]
        expected = {
            "DESIGN.md",
            "DESIGN.sha256",
            "README.md",
            "MANIFEST.json",
            "SHA256SUMS",
        } | set(STAGE.BUNDLE_TABLES)
        assert {p.name for p in bundle_dir.iterdir()} == expected
        # No raw payload/units/forecasts/source pickle committed.
        for path in bundle_dir.iterdir():
            assert not path.name.startswith(("manifest_", "units_", "forecasts_", "source__"))
            assert path.suffix != ".pkl"
        cells = pd.read_csv(bundle_dir / "cells.csv")
        assert len(cells) == 48
        assert list(cells.columns) == [
            "origin",
            "config",
            "seed",
            "source_seed",
            "context",
            "n_units",
            "n_excluded",
            "n_failures",
            "median_rel_mae",
            "units_sha256",
            "manifest_sha256",
        ]
        assert set(cells["config"]) == {"transfer_gold", "transfer_gold_smp"}
        assert (cells["context"] == cells["config"].map(STAGE.CONTEXTS)).all()
        summary = pd.read_csv(bundle_dir / "summary_by_arm.csv")
        assert summary["config"].tolist() == ["transfer_gold", "transfer_gold_smp"]
        paired = pd.read_csv(bundle_dir / "paired_gold_vs_smp.csv")
        assert len(paired) == 288
        js = common.load_json(bundle_dir / "paired_gold_vs_smp.json")
        assert js["label"] == "descriptive_only"
        assert js["formal_significance_claim"] is False
        assert js["n_paired_units"] == 288
        assert js["median_paired_diff"] == pytest.approx(-0.1)
        assert js["negative_transfer_rate"] == pytest.approx(0.0)
        assert js["bootstrap"]["iterations"] == 100
        assert js["bootstrap"]["n_origin_blocks"] == 4
        assert len(pd.read_csv(bundle_dir / "availability.csv")) == 24
        assert len(pd.read_csv(bundle_dir / "per_origin_summary.csv")) == 24
        assert len(pd.read_csv(bundle_dir / "per_stock_summary.csv")) == 12
        assert len(pd.read_csv(bundle_dir / "per_origin_block_summary.csv")) == 4
        assert len(pd.read_csv(bundle_dir / "source_diagnostics.csv")) == 48
        assert len(pd.read_csv(bundle_dir / "failures.csv")) == 0
        manifest = env["manifest"]
        assert manifest["counts"]["cells_expected"] == 48
        assert manifest["counts"]["cells_complete"] == 48
        assert manifest["counts"]["failures"] == 0
        assert manifest["labels"]["descriptive_only"] is True
        assert manifest["labels"]["new_confirmation_claim"] is False
        assert manifest["labels"]["save_uncertainty"] is False
        assert manifest["fixed_point"].startswith("MANIFEST.json + SHA256SUMS")
        assert "README.md" not in manifest["files"]
        assert "MANIFEST.json" not in manifest["files"]
        manifest_sha = STAGE._sha256(bundle_dir / "MANIFEST.json")
        readme = (bundle_dir / "README.md").read_text()
        assert f"MANIFEST.json sha256: `{manifest_sha}`" in readme
        assert "## Reproduce" in readme
        assert "Neither pre-registered branch is cleanly met" in readme
        assert "the 288 units are strongly dependent" in readme
        result = STAGE.check(bundle_dir, env["run_root"])
        assert result["manifest_sha256"] == manifest_sha
        assert result["results_tree_present"] is True

    def test_check_works_hashes_only_when_results_tree_absent(self, bundle_env, tmp_path):
        result = STAGE.check(bundle_env["bundle_dir"], tmp_path / "absent_results")
        assert result["results_tree_present"] is False

    def test_check_rejects_tampered_summary_row_after_reseal(self, bundle_env):
        bundle_dir = bundle_env["bundle_dir"]
        summary = pd.read_csv(bundle_dir / "summary_by_arm.csv")
        summary.loc[summary["config"] == "transfer_gold", "median"] += 0.25
        summary.to_csv(bundle_dir / "summary_by_arm.csv", index=False)
        _resync_bundle_seal(bundle_dir)
        with pytest.raises(SystemExit) as excinfo:
            STAGE.check(bundle_dir, bundle_env["run_root"])
        message = str(excinfo.value)
        assert "summary_by_arm.csv" in message
        assert "transfer_gold" in message
        assert "median" in message

    def test_check_rejects_tampered_cells_units_digest_after_reseal(self, bundle_env):
        bundle_dir = bundle_env["bundle_dir"]
        cells = pd.read_csv(bundle_dir / "cells.csv")
        cells.loc[0, "units_sha256"] = "0" * 64
        cells.to_csv(bundle_dir / "cells.csv", index=False)
        _resync_bundle_seal(bundle_dir)
        with pytest.raises(SystemExit) as excinfo:
            STAGE.check(bundle_dir, bundle_env["run_root"])
        message = str(excinfo.value)
        assert "cells.csv" in message
        assert "transfer_gold/2023-01-01" in message
        assert "units_sha256" in message

    def test_check_rejects_tampered_paired_summary_after_reseal(self, bundle_env):
        bundle_dir = bundle_env["bundle_dir"]
        js = common.load_json(bundle_dir / "paired_gold_vs_smp.json")
        js["ci_2p5"] = float(js["ci_2p5"]) + 0.5
        common.save_json(bundle_dir / "paired_gold_vs_smp.json", js)
        _resync_bundle_seal(bundle_dir)
        with pytest.raises(SystemExit) as excinfo:
            STAGE.check(bundle_dir, bundle_env["run_root"])
        assert "paired_gold_vs_smp.json" in str(excinfo.value)
        assert "ci_2p5" in str(excinfo.value)

    def test_check_rejects_tampered_manifest_non_claims_after_reseal(self, bundle_env):
        bundle_dir = bundle_env["bundle_dir"]
        manifest_path = bundle_dir / "MANIFEST.json"
        manifest = common.load_json(manifest_path)
        manifest["non_claims"] = ["TAMPERED NON-CLAIM"] + manifest["non_claims"][1:]
        STAGE._atomic_write_json(manifest_path, manifest)
        _resync_bundle_seal(bundle_dir)
        with pytest.raises(SystemExit, match="non_claims changed"):
            STAGE.check(bundle_dir, bundle_env["run_root"])

    def test_check_rejects_tampered_manifest_labels_after_reseal(self, bundle_env):
        bundle_dir = bundle_env["bundle_dir"]
        manifest_path = bundle_dir / "MANIFEST.json"
        manifest = common.load_json(manifest_path)
        manifest["labels"]["new_confirmation_claim"] = True
        STAGE._atomic_write_json(manifest_path, manifest)
        _resync_bundle_seal(bundle_dir)
        with pytest.raises(SystemExit, match="MANIFEST label new_confirmation_claim"):
            STAGE.check(bundle_dir, bundle_env["run_root"])

    def test_check_rejects_uncoordinated_fixed_point_tamper(self, bundle_env):
        bundle_dir = bundle_env["bundle_dir"]
        readme = bundle_dir / "README.md"
        readme.write_text(readme.read_text() + "\nchanged\n")
        with pytest.raises(SystemExit, match="SHA256SUMS digest mismatch for README.md"):
            STAGE.check(bundle_dir, bundle_env["run_root"])

    def test_check_rejects_manifest_context_flip_naming_cell(self, bundle_env, monkeypatch):
        # bundle_env already built with BOOTSTRAP_ITER=100; restore for check.
        monkeypatch.setattr(STAGE, "BOOTSTRAP_ITER", 100)
        run_root = bundle_env["run_root"]
        cell = bundle_env["plan"]["cells"][0]
        path = STAGE.cell_paths(
            STAGE.arm_dir(run_root, cell["config"]), cell["tag"]
        )["manifest"]
        manifest = common.load_json(path)
        manifest["extra"]["context"] = "^GSPC"
        common.save_json(path, manifest)
        with pytest.raises(SystemExit) as excinfo:
            STAGE.check(bundle_env["bundle_dir"], run_root)
        text = str(excinfo.value)
        assert "context mismatch" in text
        assert cell["config"] in text
        assert cell["origin"] in text

    def test_check_rejects_missing_cell_naming_cell(self, bundle_env, monkeypatch):
        monkeypatch.setattr(STAGE, "BOOTSTRAP_ITER", 100)
        run_root = bundle_env["run_root"]
        cell = bundle_env["plan"]["cells"][1]
        out_dir = STAGE.arm_dir(run_root, cell["config"])
        for path in STAGE.cell_paths(out_dir, cell["tag"]).values():
            path.unlink()
        with pytest.raises(SystemExit) as excinfo:
            STAGE.check(bundle_env["bundle_dir"], run_root)
        text = str(excinfo.value)
        assert cell["config"] in text
        assert cell["origin"] in text
        assert "missing cell artifacts" in text

    def test_collect_refuses_missing_cell_without_failure(self, tmp_path, monkeypatch):
        env = _make_run(tmp_path, monkeypatch)
        plan = env["plan"]
        cell = plan["cells"][0]
        out_dir = STAGE.arm_dir(env["run_root"], cell["config"])
        for path in STAGE.cell_paths(out_dir, cell["tag"]).values():
            path.unlink()
        with pytest.raises(SystemExit, match="missing cell artifacts"):
            STAGE.collect(env["run_root"], tmp_path / "bundle")


# ---------------------------------------------------------------------------
# Data digest recipe (preflight input)
# ---------------------------------------------------------------------------


class TestDataDigest:
    def test_data_tree_digest_recipe(self, tmp_path):
        data_dir = tmp_path / "data"
        (data_dir / "tickers").mkdir(parents=True)
        (data_dir / "a.txt").write_text("alpha")
        (data_dir / "tickers" / "b.csv").write_text("beta")
        files_sidecar = {
            "a.txt": STAGE._sha256(data_dir / "a.txt"),
            "b.csv": STAGE._sha256(data_dir / "tickers" / "b.csv"),
        }
        (data_dir / "data_sha256.json").write_text(
            json.dumps({"files": files_sidecar})
        )
        tree = STAGE._data_tree(data_dir)
        lines = [
            f"{rel} {STAGE._sha256(data_dir / rel)}"
            for rel in sorted(
                [
                    p.relative_to(data_dir).as_posix()
                    for p in data_dir.rglob("*")
                    if p.is_file()
                ]
            )
        ]
        expected = __import__("hashlib").sha256(
            "\n".join(sorted(lines)).encode("utf-8")
        ).hexdigest()
        assert tree["files"] == 3
        assert tree["digest"] == expected
        assert tree["sidecar_matches"] is True
