"""Tests for the T-022 smart-home PROTOCOL §11 retention bundle.

No model is fitted and no sampler runs: every fixture is a tiny synthetic
artifact tree under ``tmp_path``.  Nothing here writes into
``fixed_case_studies/*/results/`` or the gitignored study trees.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fixed_case_studies.section11_smart_home import build_index as bi
from fixed_case_studies.section11_smart_home import prepare_run as pr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_digest(root: Path) -> tuple[str, int, int]:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    lines = [f"{p.relative_to(root).as_posix()} {sha256(p)}" for p in files]
    return (
        hashlib.sha256("\n".join(lines).encode()).hexdigest(),
        len(files),
        sum(p.stat().st_size for p in files),
    )


def _units(
    path: Path,
    values: list[float],
    excluded: list[bool] | None = None,
    *,
    config: str = "cfg",
    origin: str = "primary",
) -> None:
    excluded = excluded or [False] * len(values)
    frame = pd.DataFrame(
        {
            "series": [f"S{i}" for i in range(len(values))],
            "origin": [origin] * len(values),
            "config": [config] * len(values),
            "rel_mae": values,
            "excluded": excluded,
        }
    )
    frame.to_csv(path, index=False)


def _entry(path: Path, role: str, label: str, shape, draws, **extra) -> dict:
    return {
        "role": role,
        "path": path.name,
        "sha256": sha256(path),
        "bytes": int(path.stat().st_size),
        "shape": list(shape) if shape is not None else None,
        "draws": draws,
        "label": label,
        **extra,
    }


def _source_posterior(path: Path, cell: dict, draws: int = 10, chains: int = 2) -> None:
    import xarray as xr

    rng = np.random.default_rng(0)
    shape = (chains, draws)
    tree = xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                {
                    "intercept": (("chain", "draw"), rng.normal(size=shape)),
                    "beta_0": (("chain", "draw"), rng.normal(size=shape)),
                }
            ),
            "sample_stats": xr.Dataset(
                {
                    "energy": (("chain", "draw"), rng.normal(size=shape)),
                    "diverging": (("chain", "draw"), np.zeros(shape, dtype=bool)),
                    "tree_depth": (("chain", "draw"), np.full(shape, 2, dtype=int)),
                    "maxdepth_reached": (("chain", "draw"), np.zeros(shape, dtype=bool)),
                }
            ),
        }
    )
    tree.attrs.update(
        {
            "tag": cell["tag"],
            "study": "smart_home",
            "stage": "retrospective",
            "origin": cell["origin"],
            "config": cell["config"],
            "commit": "c0ffee",
        }
    )
    tree.to_netcdf(path)


def _make_cell(results_dir: Path, cell: dict, *, rel_mae: list[float]) -> dict:
    tag = cell["tag"]
    results_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    gaps: list[dict] = []
    if cell["finalist"]:
        nc = results_dir / f"source_posterior_{tag}.nc"
        _source_posterior(nc, cell)
        files["source_posterior"] = _entry(
            nc, "source_posterior", "source_posterior_draws", [20], 20
        )
        if cell["transfer"]:
            tp = results_dir / f"transferred_prior_{tag}.json"
            tp.write_text(
                json.dumps(
                    {
                        "mapping": {"temp_beta_0": "yearly_beta_0"},
                        "variables": {"temp_beta_0": {"prior_name": "yearly_beta_0"}},
                        "joint": {
                            "size": 2,
                            "mean": [0.0, 0.0],
                            "sd": [1.0, 1.0],
                            "covariance": [[1.0, 0.0], [0.0, 1.0]],
                            "correlation": [[1.0, 0.0], [0.0, 1.0]],
                        },
                        "source_draws_sha256": "a" * 64,
                        "source_covariance_capable": True,
                        "mean_field": False,
                        "fit_mapping_matches": True,
                        "finite": True,
                        "dropped": [],
                        "source_posterior_file": nc.name,
                        "source_posterior_sha256": files["source_posterior"]["sha256"],
                    }
                )
            )
            files["transferred_prior"] = _entry(
                tp, "transferred_prior", "prior_from_idata_mvn", [2], 20, joint_size=2
            )
        else:
            gaps.append(
                {
                    "component": "transferred_prior",
                    "reason": "model declares no prior_from_idata transfer variables",
                }
            )
        npz = results_dir / f"predictive_draws_{tag}.npz"
        np.savez_compressed(
            npz,
            draws=np.zeros((3, 4, 2), dtype=np.float32),
            label=np.asarray(bi.EXPECTED_LABEL),
            distribution=np.asarray(bi.EXPECTED_DISTRIBUTION),
            includes_observation_noise=np.asarray(False),
            usable_for_interval_scores=np.asarray(False),
            aligned_with_forecasts=np.asarray(True),
        )
        files["predictive_draws"] = _entry(
            npz, "predictive_draws", bi.EXPECTED_LABEL, [3, 4, 2], 3
        )
        errors = results_dir / f"per_horizon_errors_{tag}.csv"
        frame = pd.DataFrame(
            {
                "series": ["A", "A", "B"],
                "group_code": [0, 0, 1],
                "ds": pd.to_datetime(["2016-04-01", "2016-04-02", "2016-04-01"]),
                "h": [1, 2, 1],
                "draw_index": [0, 1, 0],
                "days_ahead": [1, 2, 1],
                "y": [1.0, 2.0, 3.0],
                "yhat": [0.5, 2.5, 2.0],
                "error": [0.5, -0.5, 1.0],
                "abs_error": [0.5, 0.5, 1.0],
                "squared_error": [0.25, 0.25, 1.0],
            }
        )
        frame.to_csv(errors, index=False)
        files["per_horizon_errors"] = _entry(
            errors,
            "per_horizon_errors",
            "point_forecast",
            list(frame.shape),
            None,
            columns=list(frame.columns),
        )
        forecasts = results_dir / f"forecasts_{tag}.csv"
        pd.DataFrame(
            {
                "ds": pd.to_datetime(["2016-04-01", "2016-04-02", "2016-04-03"]),
                "t": [1, 2, 3],
                "yhat_0": [0.5, 2.5, 0.0],
                "yhat_1": [2.0, 0.0, 0.0],
            }
        ).to_csv(forecasts, index=False)
    units = results_dir / f"units_{tag}.csv"
    _units(units, rel_mae, config=cell["config"], origin=cell["origin"])
    manifest = {
        "artifact_schema": "vangja-fixed-case-studies-1.1",
        "study": "smart_home",
        "stage": "retrospective",
        "origin": cell["origin"],
        "config": cell["config"],
        "seed": cell["seed"],
        "commit": "c0ffee",
        "n_units": len(rel_mae),
        "fit_info": {
            "method": "mapx",
            "map_diagnostics": {
                "method": "L-BFGS-B",
                "fun": -1.0,
                "jac_l2": 0.5,
                "jac_shape": [3],
                "x_l2": 1.0,
                "nit": 5,
                "nfev": 6,
                "njev": 6,
                "status": 0,
                "success": 1,
                "message": "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
            },
        },
    }
    if cell["finalist"]:
        manifest["uncertainty"] = {
            "artifact_schema": "vangja-uncertainty-1.0",
            "origin": cell["origin"],
            "config": cell["config"],
            "tag": tag,
            "inference_method": "mapx",
            "inference_class": "map_point",
            "source_inference_class": "mcmc",
            "posterior_predictive_label": bi.EXPECTED_LABEL,
            "files": files,
            "gaps": gaps,
        }
    (results_dir / f"manifest_{tag}.json").write_text(json.dumps(manifest))
    return {
        "tag": tag,
        "sha256": sha256(units),
        "bytes": int(units.stat().st_size),
        "n_units": len(rel_mae),
        "n_excluded": 0,
        "median_rel_mae": float(pd.Series(rel_mae).median()),
        "pinned": False,
    }


# ---------------------------------------------------------------------------
# Synthetic run fixture
# ---------------------------------------------------------------------------

CELL_VALUES = [0.5, 0.6, 0.7, 0.8]


@pytest.fixture()
def mini(tmp_path: Path, monkeypatch):
    """A complete synthetic run, baseline, preflight and bundle directory."""
    monkeypatch.setattr(bi, "SOURCE_POSTERIOR_MIN_DRAWS", 1)
    monkeypatch.setattr(bi, "PROGRESS_MEDIANS_3DP", {
        "main": 0.65, "regularised": 0.65, "shrinkage_10": 0.65,
        "context_group": 0.65, "no_transfer": 0.65,
        "uniform_constant_off": 0.65, "target_only": 0.65,
    })
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_text("version = 1\n")
    results = repo / bi.RESULTS_REL
    data = repo / bi.DATA_REL
    data.mkdir(parents=True)
    (data / "smart_home_daily.csv").write_text("ds,y\n2016-01-01,1\n")
    digest, files, size = tree_digest(data)
    monkeypatch.setattr(bi, "DATA_TREE_SHA256", digest)
    monkeypatch.setattr(bi, "DATA_FILES", files)
    monkeypatch.setattr(bi, "DATA_BYTES", size)

    cache = results / "temp_cache"
    cache.mkdir(parents=True)
    traces = {}
    for split in ("primary", "origin_apr", "origin_jul"):
        pkl = cache / f"temp__{split}__seed42.pkl"
        pkl.write_bytes(b"trace-" + split.encode())
        (cache / f"temp__{split}__seed42.json").write_text("{}")
        traces[split] = sha256(pkl)
    monkeypatch.setattr(bi, "TEMP_TRACES", traces)

    cells = bi.expected_cell_table()
    baseline_rows = []
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    for cell in cells:
        row = _make_cell(results, cell, rel_mae=CELL_VALUES)
        _units(
            baseline_dir / f"units_{cell['tag']}.csv",
            CELL_VALUES,
            config=cell["config"],
            origin=cell["origin"],
        )
        baseline_rows.append(
            {
                "tag": cell["tag"],
                "sha256": sha256(baseline_dir / f"units_{cell['tag']}.csv"),
                "bytes": int((baseline_dir / f"units_{cell['tag']}.csv").stat().st_size),
                "n_units": 4,
                "n_excluded": 0,
                "median_rel_mae": float(pd.Series(CELL_VALUES).median()),
                "pinned": False,
            }
        )
    preflight = {
        "schema": "test",
        "task_id": "T-022",
        "status": "ok",
        "source_root": str(tmp_path / "T-009"),
        "baseline_dir": str(baseline_dir),
        "loader_egress": {"network_call": "metadata only"},
        "checks": [
            {
                "name": "baseline_units",
                "status": "ok",
                "error": None,
                "detail": {
                    "files": baseline_rows,
                    "count": 33,
                    "medians_6dp": {name: 0.65 for name in bi.PROGRESS_MEDIANS_3DP},
                    "n_failures": 0,
                },
            },
            {
                "name": "temp_cache",
                "status": "ok",
                "error": None,
                "detail": {
                    "files": [
                        {
                            "stem": f"temp__{split}__seed42",
                            "split": split,
                            "pkl_sha256": digest,
                            "pkl_bytes": (
                                cache / f"temp__{split}__seed42.pkl"
                            ).stat().st_size,
                        }
                        for split, digest in traces.items()
                    ]
                },
            },
            {
                "name": "data_tree",
                "status": "ok",
                "error": None,
                "detail": {"digest": digest, "files": files, "bytes": size},
            },
            {
                "name": "writer_code",
                "status": "ok",
                "error": None,
                "detail": {"code_sha256": "b" * 64},
            },
            {
                "name": "progress_medians",
                "status": "ok",
                "error": None,
                "detail": {"path": "PROGRESS.md", "sha256": "c" * 64},
            },
        ],
    }
    preflight_path = tmp_path / "preflight.json"
    preflight_path.write_text(json.dumps(preflight))
    run_id = "t022-test"
    pipeline = repo / "fixed_case_studies/results/pipeline" / run_id
    (pipeline / "smart_home/main").mkdir(parents=True)
    (pipeline / "manifest.json").write_text(
        json.dumps(
            {
                "commit": "c0ffee",
                "environment": {"python": "test"},
                "stages": [
                    {
                        "study": "smart_home",
                        "stage": "main",
                        "command": "uv run python fixed_case_studies/smart_home/03_run_main.py",
                        "status": "finished",
                        "exit_code": 0,
                        "total_units": 33,
                        "started_at": "2026-12-11T00:00:00",
                        "finished_at": "2026-12-11T00:05:00",
                    }
                ],
            }
        )
    )
    (pipeline / "smart_home/main/progress.json").write_text(
        json.dumps({"completed": 33, "total": 33})
    )
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "README.md").write_text("# synthetic bundle\n")
    monkeypatch.setattr(
        bi,
        "BUNDLE_FILES",
        [
            "README.md",
            "index.csv",
            "reproduction.csv",
            "diagnostics.csv",
            "map_diagnostics.csv",
            "requirements.csv",
            "manifest.json",
        ],
    )
    return {
        "repo": repo,
        "results": results,
        "baseline": baseline_dir,
        "preflight": preflight_path,
        "preflight_payload": preflight,
        "bundle": bundle,
        "run_id": run_id,
        "cells": cells,
    }


# ---------------------------------------------------------------------------
# 1. The data-tree digest recipe
# ---------------------------------------------------------------------------


class TestDigestRecipe:
    def test_tree_digest_matches_pinned_fixture(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        root.mkdir()
        (root / "a.csv").write_text("x\n")
        (root / "b.csv").write_text("y\n")
        record = pr.tree_digest(root)
        assert record["files"] == 2
        assert record["digest"] == (
            "008ba2656878fab0c32cb0db774cacc96c5432dce20a8f5b4cbf68520e381b79"
        )
        assert record["digest_recipe"].endswith("no trailing newline")

    def test_recipe_is_order_independent_but_newline_sensitive(self, tmp_path: Path) -> None:
        root = tmp_path / "data"
        root.mkdir()
        (root / "b.csv").write_text("y\n")
        (root / "a.csv").write_text("x\n")
        assert pr.tree_digest(root)["digest"] == (
            "008ba2656878fab0c32cb0db774cacc96c5432dce20a8f5b4cbf68520e381b79"
        )
        (root / "a.csv").write_text("x\n\n")
        assert pr.tree_digest(root)["digest"] != (
            "008ba2656878fab0c32cb0db774cacc96c5432dce20a8f5b4cbf68520e381b79"
        )


# ---------------------------------------------------------------------------
# 2. Preflight rejections, each with a named message
# ---------------------------------------------------------------------------


class TestPreflightRejections:
    def test_data_file_digest_mismatch_is_named(self, tmp_path: Path) -> None:
        data = tmp_path / "fixed_case_studies/smart_home/data"
        data.mkdir(parents=True)
        (data.parent / "data_sha256.json").write_text(
            json.dumps({"files": pr.DATA_FILE_SHA256})
        )
        for name in pr.DATA_FILE_SHA256:
            (data / name).write_text("wrong\n")
        with pytest.raises(pr.PreflightError, match=r"^data_sha256: "):
            pr.check_data_sidecar(data)

    def test_data_tree_digest_mismatch_is_named(self, tmp_path: Path) -> None:
        data = tmp_path / "data"
        data.mkdir()
        (data / "a.csv").write_text("x\n")
        with pytest.raises(pr.PreflightError, match=r"^data_tree: "):
            pr.check_data_tree(data)

    def test_missing_temp_trace_is_named(self, tmp_path: Path) -> None:
        cache = tmp_path / "temp_cache"
        cache.mkdir()
        with pytest.raises(pr.PreflightError, match=r"^temp_cache: "):
            pr.check_temp_cache(cache)

    def test_mismatched_temp_trace_is_named(self, tmp_path: Path) -> None:
        cache = tmp_path / "temp_cache"
        cache.mkdir()
        for split in pr.TEMP_TRACES:
            (cache / f"temp__{split}__seed42.pkl").write_bytes(b"not the trace")
            (cache / f"temp__{split}__seed42.json").write_text("{}")
        with pytest.raises(pr.PreflightError, match=r"^temp_cache: .*sha256"):
            pr.check_temp_cache(cache)

    def test_extra_temp_trace_pkl_is_named(self, tmp_path: Path, monkeypatch) -> None:
        cache = tmp_path / "temp_cache"
        cache.mkdir()
        monkeypatch.setattr(pr, "TEMP_TRACES", {})
        (cache / "temp__extra__seed42.pkl").write_bytes(b"x")
        with pytest.raises(pr.PreflightError, match=r"^temp_cache: found 1 cached"):
            pr.check_temp_cache(cache)

    def test_missing_baseline_units_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(pr.PreflightError, match=r"^baseline_units: "):
            pr.read_baseline_units(tmp_path / "missing")

    def test_baseline_units_count_is_named(self, tmp_path: Path) -> None:
        baseline = tmp_path / "baseline"
        baseline.mkdir()
        _units(baseline / "units_main__primary__seed42.csv", CELL_VALUES)
        with pytest.raises(pr.PreflightError, match=r"^baseline_units: found 1 "):
            pr.read_baseline_units(baseline)

    def test_baseline_pinned_digest_mismatch_is_named(self, tmp_path: Path) -> None:
        baseline = tmp_path / "baseline"
        baseline.mkdir()
        for cell in bi.expected_cell_table():
            _units(baseline / f"units_{cell['tag']}.csv", CELL_VALUES)
        with pytest.raises(pr.PreflightError, match=r"^baseline_units: .*!= pinned"):
            pr.read_baseline_units(baseline)

    def test_missing_progress_md_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(pr.PreflightError, match=r"^progress_medians: PROGRESS.md"):
            pr.check_progress_medians(tmp_path / "PROGRESS.md")

    def test_progress_table_without_the_smart_home_section_is_named(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "PROGRESS.md"
        path.write_text("# nothing here\n")
        with pytest.raises(pr.PreflightError, match=r"^progress_medians: "):
            pr.check_progress_medians(path)

    def test_progress_median_mismatch_is_named(self, tmp_path: Path) -> None:
        path = tmp_path / "PROGRESS.md"
        rows = ["| model | median | units | share | failed |", "|---|---:|---:|---:|---:|"]
        for name in pr.PROGRESS_MEDIANS:
            rows.append(f"| `{name}` | 9.999 | 12 | 0% | 0 |")
        path.write_text("## Smart home\n" + "\n".join(rows) + "\n")
        with pytest.raises(pr.PreflightError, match=r"^progress_medians: .*median"):
            pr.check_progress_medians(path)

    def test_low_disk_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(pr.PreflightError, match=r"^disk_free: "):
            pr.check_disk_free(tmp_path, minimum_bytes=10**18)

    def test_missing_netcdf_engine_is_named(self, monkeypatch) -> None:
        from fixed_case_studies import common

        def _boom() -> str:
            raise RuntimeError("no engine")

        monkeypatch.setattr(common, "require_netcdf_engine", _boom)
        with pytest.raises(pr.PreflightError, match=r"^netcdf_engine: "):
            pr.check_netcdf_engine()

    def test_pre_existing_target_cell_is_named(self, tmp_path: Path) -> None:
        results = tmp_path / "results"
        results.mkdir()
        cells = bi.expected_cell_table()
        (results / f"manifest_{cells[0]['tag']}.json").write_text("{}")
        with pytest.raises(pr.PreflightError, match=r"^cell_tags_absent: "):
            pr.check_cell_tags_absent(results, cells)

    def test_uv_lock_mismatch_is_named(self, tmp_path: Path) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text("version = 1\n")
        with pytest.raises(pr.PreflightError, match=r"^uv_lock: sha256"):
            pr.uv_lock_relation(lock)

    def test_source_tree_missing_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(pr.PreflightError, match=r"^source_tree: "):
            pr.check_source_tree(tmp_path / "nope")


# ---------------------------------------------------------------------------
# 3. The frozen 33-cell matrix
# ---------------------------------------------------------------------------


class TestCellEnumeration:
    def test_33_cells_with_the_frozen_seeds(self) -> None:
        cells = bi.expected_cell_table()
        assert len(cells) == 33
        assert sum(1 for cell in cells if cell["finalist"]) == 18
        assert {cell["origin"] for cell in cells} == {"primary", "origin_apr", "origin_jul"}
        assert {cell["config"] for cell in cells} == {
            "main",
            "no_transfer",
            "target_only",
            "context_group",
            "regularised",
            "uniform_constant_off",
            "shrinkage_10",
        }
        for cell in cells:
            if cell["finalist"]:
                assert cell["seed"] in (42, 20240816, 7)
            else:
                assert cell["seed"] == (42 + 100 * cell["split_index"] + cell["config_index"])

    def test_pinned_sample_tags_exist(self) -> None:
        tags = {cell["tag"] for cell in bi.expected_cell_table()}
        for tag in (
            "main__primary__seed42",
            "no_transfer__primary__seed42",
            "target_only__primary__seed44",
            "main__origin_jul__seed7",
        ):
            assert tag in tags

    def test_two_training_windows_not_three(self) -> None:
        cells = bi.expected_cell_table()
        by_origin = {}
        for cell in cells:
            by_origin.setdefault(cell["origin"], set()).add((cell["train_end"], cell["horizon"]))
        assert by_origin["primary"] == by_origin["origin_apr"]
        assert by_origin["origin_jul"] != by_origin["primary"]


# ---------------------------------------------------------------------------
# 4. verify_run mismatch classes
# ---------------------------------------------------------------------------


def _verify(mini, **kwargs):
    return bi.verify_run(
        mini["results"],
        mini["repo"] / bi.DATA_REL,
        bi.expected_cell_table(),
        preflight=mini["preflight_payload"],
        **kwargs,
    )


class TestVerifyRun:
    def test_clean_run_verifies(self, mini) -> None:
        run = _verify(mini)
        assert run["reproduction"]["matched"] == 33
        assert len(run["index_rows"]) == 63
        roles = {row["role"] for row in run["index_rows"]}
        assert roles == {
            "source_posterior",
            "transferred_prior",
            "predictive_draws",
            "per_horizon_errors",
        }
        assert run["temp_cache"]["verified"] is True

    def test_units_digest_mismatch_is_named(self, mini) -> None:
        path = mini["results"] / "units_main__primary__seed42.csv"
        _units(path, [9.0, 9.0, 9.0, 9.0])
        with pytest.raises(bi.Section11Error, match=r"^units_digest_mismatch: "):
            _verify(mini)

    def test_missing_section11_artifact_is_named(self, mini) -> None:
        (mini["results"] / "predictive_draws_main__primary__seed42.npz").unlink()
        with pytest.raises(bi.Section11Error, match=r"^missing_artifact: "):
            _verify(mini)

    def test_wrong_label_is_named(self, mini) -> None:
        path = mini["results"] / "manifest_no_transfer__primary__seed42.json"
        payload = json.loads(path.read_text())
        payload["uncertainty"]["posterior_predictive_label"] = "posterior_predictive"
        path.write_text(json.dumps(payload))
        with pytest.raises(bi.Section11Error, match=r"^wrong_label: "):
            _verify(mini)

    def test_unexpected_gap_is_named(self, mini) -> None:
        path = mini["results"] / "manifest_main__primary__seed42.json"
        payload = json.loads(path.read_text())
        payload["uncertainty"]["gaps"] = [
            {"component": "per_horizon_errors", "reason": "dropped"}
        ]
        path.write_text(json.dumps(payload))
        with pytest.raises(bi.Section11Error, match=r"^unexpected_gap: "):
            _verify(mini)

    def test_missing_structural_gap_is_named(self, mini) -> None:
        path = mini["results"] / "manifest_no_transfer__primary__seed42.json"
        payload = json.loads(path.read_text())
        payload["uncertainty"]["gaps"] = []
        path.write_text(json.dumps(payload))
        with pytest.raises(bi.Section11Error, match=r"^missing_structural_gap: "):
            _verify(mini)

    def test_wrong_role_count_is_named(self, mini) -> None:
        path = mini["results"] / "manifest_no_transfer__primary__seed42.json"
        payload = json.loads(path.read_text())
        other = mini["results"] / "predictive_draws_no_transfer__primary__seed42.npz"
        payload["uncertainty"]["files"]["transferred_prior"] = _entry(
            other, "transferred_prior", "prior_from_idata_mvn", [2], 3
        )
        path.write_text(json.dumps(payload))
        with pytest.raises(bi.Section11Error, match=r"^unexpected_uncertainty: .*role"):
            _verify(mini)

    def test_non_finalist_with_uncertainty_block_is_named(self, mini) -> None:
        path = mini["results"] / "manifest_target_only__primary__seed44.json"
        payload = json.loads(path.read_text())
        payload["uncertainty"] = {"files": {}, "gaps": []}
        path.write_text(json.dumps(payload))
        with pytest.raises(bi.Section11Error, match=r"^unexpected_uncertainty: "):
            _verify(mini)

    def test_missing_cell_is_named(self, mini) -> None:
        (mini["results"] / "manifest_shrinkage_10__origin_jul__seed248.json").unlink()
        with pytest.raises(bi.Section11Error, match=r"^missing_cell: "):
            _verify(mini)

    def test_per_horizon_error_must_be_y_minus_yhat(self, mini) -> None:
        path = mini["results"] / "per_horizon_errors_main__primary__seed42.csv"
        frame = pd.read_csv(path)
        frame.loc[0, "error"] = 99.0
        frame.to_csv(path, index=False)
        payload = json.loads(
            (mini["results"] / "manifest_main__primary__seed42.json").read_text()
        )
        entry = payload["uncertainty"]["files"]["per_horizon_errors"]
        entry["sha256"] = sha256(path)
        entry["bytes"] = int(path.stat().st_size)
        (mini["results"] / "manifest_main__primary__seed42.json").write_text(
            json.dumps(payload)
        )
        with pytest.raises(bi.Section11Error, match=r"^artifact_integrity_mismatch: .*y - yhat"):
            _verify(mini)

    def test_transferred_prior_must_link_to_its_source(self, mini) -> None:
        path = mini["results"] / "transferred_prior_main__primary__seed42.json"
        payload = json.loads(path.read_text())
        payload["source_posterior_sha256"] = "d" * 64
        path.write_text(json.dumps(payload))
        manifest = json.loads(
            (mini["results"] / "manifest_main__primary__seed42.json").read_text()
        )
        entry = manifest["uncertainty"]["files"]["transferred_prior"]
        entry["sha256"] = sha256(path)
        entry["bytes"] = int(path.stat().st_size)
        (mini["results"] / "manifest_main__primary__seed42.json").write_text(
            json.dumps(manifest)
        )
        with pytest.raises(bi.Section11Error, match=r"^artifact_integrity_mismatch: .*source_posterior_sha256"):
            _verify(mini)


# ---------------------------------------------------------------------------
# 5. Bundle build / check / fixed point / mutations
# ---------------------------------------------------------------------------


def _write(mini, **kwargs):
    return bi.build_bundle(
        mini["results"],
        mini["bundle"],
        repo_root=mini["repo"],
        run_id=mini["run_id"],
        preflight_path=mini["preflight"],
        write=True,
        **kwargs,
    )


class TestBundle:
    def test_write_then_check_is_green(self, mini, monkeypatch) -> None:
        payload = _write(mini)
        assert len(payload["files"]) == len(bi.BUNDLE_FILES)
        clean = bi.check_bundle(mini["bundle"])
        assert clean["index_rows"] == 63
        assert clean["rehashed_artifacts"] == 0
        assert clean["rehashed_units"] == 0
        assert clean["units_verified"] is False
        with_tree = bi.check_bundle(mini["bundle"], mini["results"])
        assert with_tree["rehashed_artifacts"] == 63
        assert with_tree["rehashed_units"] == 33
        assert with_tree["units_verified"] is True
        assert with_tree["cells_matched"] == "33/33"

    def test_check_rehashes_all_33_units_against_the_veto(self, mini) -> None:
        _write(mini)
        path = mini["results"] / "units_main__primary__seed42.csv"
        _units(path, [9.0, 9.0, 9.0, 9.0])
        with pytest.raises(
            bi.Section11Error, match=r"^artifact_integrity_mismatch: units_main__primary__seed42"
        ):
            bi.check_bundle(mini["bundle"], mini["results"])

    def test_check_cross_checks_reproduction_against_committed_baseline(
        self, mini
    ) -> None:
        _write(mini)
        manifest = json.loads((mini["bundle"] / "MANIFEST.json").read_text())
        manifest["inputs"]["baseline"]["files"][0]["sha256"] = "0" * 64
        (mini["bundle"] / "MANIFEST.json").write_text(json.dumps(manifest))
        # Re-seal only the hash chain; the revoked baseline digest is inside the
        # manifest, so the table-to-table veto must red even with no results tree.
        bi._write_sha256sums(mini["bundle"], bi.BUNDLE_FILES)
        with pytest.raises(bi.Section11Error, match=r"^units_digest_mismatch: ") as excinfo:
            bi.check_bundle(mini["bundle"])
        assert "reproduction.csv run digest" in str(excinfo.value)

    def test_map_diagnostics_covers_all_33_cells(self, mini) -> None:
        _write(mini)
        rows = bi.read_csv(mini["bundle"] / "map_diagnostics.csv")
        assert len(rows) == 33
        assert {row["config"] for row in rows} == {
            cell["config"] for cell in mini["cells"]
        }
        assert all(row["method"] == "L-BFGS-B" for row in rows)
        assert all(float(row["jac_l2"]) == 0.5 for row in rows)
        assert all(row["message"].startswith("CONVERGENCE") for row in rows)
        manifest = json.loads((mini["bundle"] / "MANIFEST.json").read_text())
        assert manifest["counts"]["map_diagnostics_rows"] == 33
        summary = manifest["map_diagnostics"]
        assert summary["single_start"] is True
        assert summary["multi_start"] is False
        assert summary["n_cells_above_1e_2"] == 33

    def test_fixed_point_matches_sha256sums(self, mini) -> None:
        _write(mini)
        sums = bi._parse_sums(mini["bundle"] / "SHA256SUMS")
        manifest = json.loads((mini["bundle"] / "MANIFEST.json").read_text())
        assert manifest["files"] == {name: digest for digest, name in sums}
        assert "fixed_point" in manifest
        assert set(manifest["files"]) | {"MANIFEST.json", "SHA256SUMS"} == set(
            bi.BUNDLE_FILES
        ) | {"MANIFEST.json", "SHA256SUMS"}

    def test_gate_manifest_is_gate_shaped(self, mini) -> None:
        _write(mini)
        gate = json.loads((mini["bundle"] / "manifest.json").read_text())
        for key in ("commit_sha", "seeds", "environment", "reproduction_command"):
            assert key in gate
        assert gate["task_id"] == "T-022"
        assert gate["base_sha"] == bi.BASE_SHA

    def test_environment_merges_the_recorded_thread_vars(self, mini) -> None:
        _write(
            mini,
            command="cd /tmp && OMP_NUM_THREADS=1 uv run fake",
            code_head_sha="0" * 40,
            env={"OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"},
        )
        gate = json.loads((mini["bundle"] / "manifest.json").read_text())
        assert gate["environment"]["OMP_NUM_THREADS"] == "1"
        assert gate["environment"]["PYTHONUNBUFFERED"] == "1"
        # The package versions the pipeline manifest recorded are kept.
        assert gate["environment"]["packages"]["pymc"]
        assert gate["reproduction_command"].startswith("cd /tmp")
        assert gate["commit_sha"] == "0" * 40

    def test_diagnostics_records_absent_fit_info_as_null(self, mini) -> None:
        _write(mini)
        rows = bi.read_csv(mini["bundle"] / "diagnostics.csv")
        assert len(rows) == 3
        assert all(row["fit_info_sha256"] == "null" for row in rows)
        assert all(row["target_accept"] == "null" for row in rows)
        assert all("no .fit_info.json sidecar" in row["note"] for row in rows)
        manifest = json.loads((mini["bundle"] / "MANIFEST.json").read_text())
        assert "fit_info_sha256=null" in manifest["diagnostics"]["fit_info"]

    def test_deletion_mutation_on_an_index_row_reds(self, mini) -> None:
        _write(mini)
        rows = bi.read_csv(mini["bundle"] / "index.csv")
        bi.write_csv(mini["bundle"] / "index.csv", rows[1:], list(rows[0]))
        # First line of defence: the hash chain.
        with pytest.raises(bi.Section11Error, match=r"^bundle_integrity: index.csv: sha256"):
            bi.check_bundle(mini["bundle"])

    def test_deletion_mutation_with_a_resealed_hash_chain_still_reds(
        self, mini
    ) -> None:
        _write(mini)
        rows = bi.read_csv(mini["bundle"] / "index.csv")
        bi.write_csv(mini["bundle"] / "index.csv", rows[1:], list(rows[0]))
        # Recompute SHA256SUMS *and* its entry in MANIFEST.files as a careful
        # editor would; MANIFEST.json still records 63 index rows, so the count
        # check must catch the deletion.
        bi._write_sha256sums(mini["bundle"], bi.BUNDLE_FILES)
        manifest = json.loads((mini["bundle"] / "MANIFEST.json").read_text())
        manifest["files"]["index.csv"] = sha256(mini["bundle"] / "index.csv")
        (mini["bundle"] / "MANIFEST.json").write_text(json.dumps(manifest))
        with pytest.raises(bi.Section11Error, match=r"^bundle_integrity: index_rows"):
            bi.check_bundle(mini["bundle"])

    def test_deletion_mutation_on_a_manifest_files_entry_reds(self, mini) -> None:
        _write(mini)
        manifest = json.loads((mini["bundle"] / "MANIFEST.json").read_text())
        manifest["files"].pop("README.md")
        (mini["bundle"] / "MANIFEST.json").write_text(json.dumps(manifest))
        with pytest.raises(bi.Section11Error, match=r"^bundle_integrity: MANIFEST.json files"):
            bi.check_bundle(mini["bundle"])

    def test_check_rehashes_artifacts_and_reds_on_change(self, mini) -> None:
        _write(mini)
        path = mini["results"] / "predictive_draws_main__primary__seed42.npz"
        with open(path, "ab") as handle:
            handle.write(b"tamper")
        with pytest.raises(bi.Section11Error, match=r"^artifact_integrity_mismatch: "):
            bi.check_bundle(mini["bundle"], mini["results"])

    def test_missing_referenced_artifact_reds_with_the_tree(self, mini) -> None:
        _write(mini)
        (mini["results"] / "source_posterior_main__primary__seed42.nc").unlink()
        with pytest.raises(bi.Section11Error, match=r"^missing_artifact: "):
            bi.check_bundle(mini["bundle"], mini["results"])

    def test_write_refuses_without_preflight(self, mini) -> None:
        with pytest.raises(bi.Section11Error, match=r"^preflight: "):
            bi.build_bundle(
                mini["results"],
                mini["bundle"],
                repo_root=mini["repo"],
                run_id=mini["run_id"],
                preflight_path=None,
                write=True,
            )

    def test_write_refuses_a_failed_stage(self, mini) -> None:
        progress = (
            mini["repo"]
            / "fixed_case_studies/results/pipeline"
            / mini["run_id"]
            / "smart_home/main/progress.json"
        )
        progress.write_text(json.dumps({"completed": 32, "total": 33}))
        with pytest.raises(bi.Section11Error, match=r"^failures: pipeline progress"):
            _write(mini)

    def test_write_refuses_when_reproduction_fails(self, mini) -> None:
        path = mini["results"] / "units_target_only__origin_jul__seed244.csv"
        _units(path, [9.0, 9.0, 9.0, 9.0])
        with pytest.raises(bi.Section11Error, match=r"^units_digest_mismatch: "):
            _write(mini)

    def test_bundle_build_touches_no_study_results(self, mini) -> None:
        before = {
            path.name: sha256(path)
            for path in mini["results"].glob("*")
            if path.is_file()
        }
        _write(mini)
        after = {
            path.name: sha256(path)
            for path in mini["results"].glob("*")
            if path.is_file()
        }
        assert before == after
        # The unit metrics the run scored are the only inputs from the run tree;
        # nothing is written back into it.
        assert not (mini["results"] / "index.csv").exists()

    def test_manifest_records_the_labels_and_counts(self, mini) -> None:
        _write(mini)
        manifest = json.loads((mini["bundle"] / "MANIFEST.json").read_text())
        assert manifest["labels"]["posterior_predictive_label"] == {
            bi.EXPECTED_LABEL: 18
        }
        assert manifest["gaps"]["transferred_prior"] == 9
        assert manifest["counts"]["artifacts"] == 63
        assert manifest["counts"]["finalist_cells"] == 18
        assert manifest["p0_15_status"] == "PARTIAL"
        assert manifest["requirements"]["verdicts"]["absent"] >= 4

    def test_requirements_table_quotes_protocol_lines(self, mini) -> None:
        _write(mini)
        rows = bi.read_csv(mini["bundle"] / "requirements.csv")
        assert {row["verdict"] for row in rows} <= {"met", "partial", "absent"}
        refs = [row["ref"] for row in rows]
        assert refs[0].startswith("PROTOCOL.md:28")
        assert any(ref.endswith(":292") for ref in refs)
        assert all(row["reason"].strip() for row in rows)
