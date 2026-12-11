"""Tests for the PROTOCOL §11 retention index and its preflight (T-021).

No model sampling, no study results tree touched: every fixture is written
under ``tmp_path`` and the only production artifacts read are the frozen
confirmation bundle, the frozen protocol file and the frozen config/origin
tables (read-only).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fixed_case_studies.section11 import build_index as bi
from fixed_case_studies.section11 import prepare_run as pr

REPO = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Digest recipe
# ---------------------------------------------------------------------------


class TestDigestRecipe:
    def test_tree_digest_matches_pinned_fixture(self, tmp_path: Path) -> None:
        """Two known files pin the published recipe: sorted '<relpath> <sha256>',
        lines joined by '\\n' with no trailing newline, paths relative to root."""
        (tmp_path / "a.csv").write_bytes(b"alpha\n")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub/b.csv").write_bytes(b"beta\n")
        record = pr.tree_digest(tmp_path)
        assert record["files"] == 2
        assert record["digest"] == (
            "c51bdee5dfdd33e83253661d8abc329db8f89847108cce073f8fd87bb5de3887"
        )

    def test_recipe_is_order_sensitive_but_trailing_newline_free(self, tmp_path: Path) -> None:
        (tmp_path / "a.csv").write_bytes(b"alpha\n")
        record = pr.tree_digest(tmp_path)
        expected = hashlib.sha256(
            f"a.csv {hashlib.sha256(b'alpha\n').hexdigest()}".encode()
        ).hexdigest()
        assert record["digest"] == expected


# ---------------------------------------------------------------------------
# Preflight rejection classes
# ---------------------------------------------------------------------------


def _fake_data_tree(root: Path, files: dict[str, bytes]) -> Path:
    for name, payload in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return root


class TestPreflightRejections:
    def test_wrong_data_digest_is_named(self, tmp_path: Path, monkeypatch) -> None:
        data = _fake_data_tree(tmp_path / "data", {"universe/u.csv": b"ticker\nA\n"})
        monkeypatch.setattr(pr, "FROZEN_DATA_SHA256", "0" * 64)
        monkeypatch.setattr(pr, "FROZEN_DATA_FILES", 1)
        monkeypatch.setattr(
            pr,
            "FROZEN_DATA_BYTES",
            int((data / "universe/u.csv").stat().st_size),
        )
        with pytest.raises(pr.PreflightError, match="data_tree: .*digest"):
            pr.check_data_tree(data)

    def test_wrong_data_file_count_is_named(self, tmp_path: Path, monkeypatch) -> None:
        data = _fake_data_tree(tmp_path / "data", {"universe/u.csv": b"ticker\nA\n"})
        monkeypatch.setattr(pr, "FROZEN_DATA_FILES", 2)
        with pytest.raises(pr.PreflightError, match="data_tree: file count"):
            pr.check_data_tree(data)

    def test_missing_data_tree_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(pr.PreflightError, match="data_tree: data tree is missing"):
            pr.check_data_tree(tmp_path / "absent")

    def test_missing_universe_is_named(self, tmp_path: Path) -> None:
        data = _fake_data_tree(tmp_path / "data", {"universe/universe_2023-01-01.csv": b"ticker\nA\n"})
        provenance = tmp_path / "universe_sha256.json"
        provenance.write_text(
            json.dumps(
                {
                    "2023-01-01": sha256(data / "universe/universe_2023-01-01.csv"),
                    "2023-02-01": "0" * 64,
                }
            )
        )
        with pytest.raises(pr.PreflightError, match="universes: missing universe file for 2023-02-01"):
            pr.check_universes(data, provenance, {"universe_sha256": {}})

    def test_universe_digest_mismatch_is_named(self, tmp_path: Path) -> None:
        data = _fake_data_tree(tmp_path / "data", {"universe/universe_2023-01-01.csv": b"ticker\nA\n"})
        provenance = tmp_path / "universe_sha256.json"
        provenance.write_text(json.dumps({"2023-01-01": "f" * 64}))
        with pytest.raises(pr.PreflightError, match="universes: universe 2023-01-01 sha256"):
            pr.check_universes(data, provenance, {"universe_sha256": {}})

    def test_wrong_fit_info_digest_is_named(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(pr, "FROZEN_SOURCE_FITS", 1)
        cache = tmp_path / "cache"
        cache.mkdir()
        for suffix in (".fit_info.json", ".pkl", ".json"):
            (cache / f"source__2023-01-01__nuts__seed120042{suffix}").write_text("{}")
        manifest = {
            "source_fits": {
                "origins": [
                    {
                        "origin": "2023-01-01",
                        "seed": 120042,
                        "fit_info_sha256": "0" * 64,
                    }
                ]
            }
        }
        with pytest.raises(pr.PreflightError, match="source_cache: 2023-01-01 fit_info sha256"):
            pr.check_source_cache(cache, manifest)

    def test_missing_cached_source_file_is_named(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(pr, "FROZEN_SOURCE_FITS", 1)
        cache = tmp_path / "cache"
        cache.mkdir()
        (cache / "source__2023-01-01__nuts__seed120042.fit_info.json").write_text("{}")
        manifest = {
            "source_fits": {
                "origins": [
                    {"origin": "2023-01-01", "seed": 120042, "fit_info_sha256": "0" * 64}
                ]
            }
        }
        with pytest.raises(pr.PreflightError, match="source_cache: missing cached source file"):
            pr.check_source_cache(cache, manifest)

    def test_missing_development_summary_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(pr.PreflightError, match="development_summary: .*is missing"):
            pr.check_development_summary(tmp_path / "absent.csv")

    def test_wrong_development_summary_is_named(self, tmp_path: Path) -> None:
        path = tmp_path / "summary_by_config.csv"
        path.write_text("config,median\nx,1\n")
        with pytest.raises(pr.PreflightError, match="development_summary: sha256"):
            pr.check_development_summary(path)

    def test_missing_netcdf_engine_is_named(self, monkeypatch) -> None:
        from fixed_case_studies import common

        def _boom():
            raise ImportError("no netCDF4, no h5netcdf")

        monkeypatch.setattr(common, "require_netcdf_engine", _boom)
        with pytest.raises(pr.PreflightError, match="netcdf_engine: no NetCDF4 write engine"):
            pr.check_netcdf_engine()

    def test_low_disk_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(pr.PreflightError, match="disk_free: .*< required"):
            pr.check_disk_free(tmp_path, minimum_bytes=10**18)

    def test_touched_frozen_bundle_is_named(self, tmp_path: Path) -> None:
        bundle = tmp_path / "confirmation"
        bundle.mkdir()
        (bundle / "cells.csv").write_text("config,origin\n")
        names = [f"f{i}.csv" for i in range(pr.FROZEN_BUNDLE_FILES)]
        lines = []
        for name in names:
            (bundle / name).write_text(f"{name}\n")
            lines.append(f"{sha256(bundle / name)}  {name}")
        (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        # A tampered listed file must fail before the cells.csv constant is reached.
        (bundle / "f0.csv").write_text("tampered\n")
        with pytest.raises(pr.PreflightError, match="frozen_bundle: f0.csv: sha256"):
            pr.check_frozen_bundle(bundle)

    def test_frozen_manifest_digest_mismatch_is_named(self, tmp_path: Path) -> None:
        (tmp_path / "MANIFEST.json").write_text("{}")
        with pytest.raises(pr.PreflightError, match="frozen_bundle: confirmation MANIFEST.json sha256"):
            pr.load_frozen_manifest(tmp_path)

    def test_confirmation_origins_sidecar_mismatch_is_named(self, tmp_path: Path) -> None:
        (tmp_path / "CONFIRMATION_ORIGINS.csv").write_text("origin\n2023-01-01\n")
        (tmp_path / "CONFIRMATION_ORIGINS.sha256").write_text("0" * 64 + "\n")
        with pytest.raises(pr.PreflightError, match="confirmation_origins: CONFIRMATION_ORIGINS.csv sha256"):
            pr.check_confirmation_origins(tmp_path)

    def test_existing_cell_artifact_is_named(self, tmp_path: Path) -> None:
        cells = [{"tag": "seasonal_reg_on__2023-01-01__seed42"}]
        (tmp_path / "source_posterior_seasonal_reg_on__2023-01-01__seed42.nc").write_text("x")
        with pytest.raises(pr.PreflightError, match="cell_tags_absent"):
            pr.check_cell_tags_absent(tmp_path, cells)

    def test_uv_lock_exact_relation(self, tmp_path: Path) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text('[[package]]\nname = "numpy"\nversion = "2.5.5"\n')
        record = pr.uv_lock_relation(lock, frozen_sha256=sha256(lock))
        assert record["relation"] == "exact"

    def test_uv_lock_additive_only_relation(self, tmp_path: Path) -> None:
        frozen = '[[package]]\nname = "numpy"\nversion = "2.5.5"\n'
        lock = tmp_path / "uv.lock"
        lock.write_text(
            frozen
            + '[[package]]\nname = "h5netcdf"\nversion = "1.8.3"\n'
            + '[[package]]\nname = "h5py"\nversion = "3.16.0"\n'
        )
        record = pr.uv_lock_relation(
            lock, frozen_sha256=pr.FROZEN_UV_LOCK_SHA256, frozen_text=frozen
        )
        assert record["relation"] == "additive_only"
        assert record["added"] == ["h5netcdf", "h5py"]
        assert record["changed"] == []

    def test_uv_lock_version_change_fails(self, tmp_path: Path) -> None:
        frozen = '[[package]]\nname = "numpy"\nversion = "2.5.5"\n'
        lock = tmp_path / "uv.lock"
        lock.write_text('[[package]]\nname = "numpy"\nversion = "2.6.0"\n')
        with pytest.raises(pr.PreflightError, match="uv_lock: existing package versions changed"):
            pr.uv_lock_relation(lock, frozen_sha256=pr.FROZEN_UV_LOCK_SHA256, frozen_text=frozen)

    def test_uv_lock_unclassified_change_fails(self, tmp_path: Path) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text('[[package]]\nname = "numpy"\nversion = "2.5.5"\n')
        with pytest.raises(pr.PreflightError, match="uv_lock: .*cannot be classified"):
            pr.uv_lock_relation(lock, frozen_sha256=pr.FROZEN_UV_LOCK_SHA256)


# ---------------------------------------------------------------------------
# The 96 frozen cells
# ---------------------------------------------------------------------------


class TestCellEnumeration:
    def test_96_cells_match_the_frozen_protocol_and_cells_csv(self) -> None:
        cells = bi.expected_cell_table(REPO / bi.PROTOCOL_REL)
        assert len(cells) == 96
        assert len({cell["tag"] for cell in cells}) == 96
        assert len({cell["seed"] for cell in cells}) == 96
        assert [cell["config"] for cell in cells[:4]] == [
            "seasonal_reg_on",
            "no_transfer",
            "transfer_only",
            "target_only",
        ]
        first = cells[0]
        assert (first["origin"], first["config"], first["seed"]) == (
            "2023-01-01",
            "seasonal_reg_on",
            42,
        )
        assert first["tag"] == "seasonal_reg_on__2023-01-01__seed42"
        assert first["source_seed"] == 120042
        assert cells[-1]["seed"] == 2345
        frozen = bi.frozen_cells(REPO / bi.CONFIRMATION_REL)
        assert set(frozen) == {
            (cell["config"], cell["origin"], cell["seed"]) for cell in cells
        }

    def test_seed_rule_is_pipeline_order(self) -> None:
        cells = bi.expected_cell_table(REPO / bi.PROTOCOL_REL)
        for cell in cells:
            assert cell["seed"] == 42 + 100 * cell["origin_index"] + cell["config_index"]


# ---------------------------------------------------------------------------
# Synthetic run fixture (writes only under tmp_path)
# ---------------------------------------------------------------------------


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


def _write_units(path: Path, rel_mae: list[float]) -> None:
    frame = pd.DataFrame(
        {
            "series": [f"S{i}" for i in range(len(rel_mae))],
            "rel_mae": rel_mae,
            "excluded": [False] * len(rel_mae),
        }
    )
    frame.to_csv(path, index=False)


def _make_cell(results_dir: Path, cell: dict, *, transfer: bool, corrupt=None) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = cell["tag"]
    files = {}
    nc = results_dir / f"source_posterior_{tag}.nc"
    tree = xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset({"x": ("draw", np.arange(4.0))}),
            "sample_stats": xr.Dataset({"y": ("draw", np.arange(4.0))}),
        }
    )
    tree.attrs.update(
        {
            "tag": tag,
            "study": "stocks",
            "stage": "confirmation",
            "origin": cell["origin"],
            "config": cell["config"],
            "commit": "c0ffee",
        }
    )
    tree.to_netcdf(nc)
    files["source_posterior"] = _entry(
        nc, "source_posterior", "source_posterior_draws", [4], 4
    )
    gaps = []
    if transfer:
        tp = results_dir / f"transferred_prior_{tag}.json"
        tp.write_text(
            json.dumps(
                {
                    "mapping": {"v": "prior_v"},
                    "variables": {"v": {"prior_name": "prior_v"}},
                    "joint": {
                        "size": 3,
                        "mean": [0.0, 0.0, 0.0],
                        "sd": [1.0, 1.0, 1.0],
                        "covariance": [[1.0, 0.0, 0.0]],
                        "correlation": [[1.0, 0.0, 0.0]],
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
            tp, "transferred_prior", "prior_from_idata_mvn", [3], 5, joint_size=3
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
        draws=np.zeros((2, 2, 3), dtype=np.float32),
        label=np.asarray(bi.EXPECTED_LABEL),
        distribution=np.asarray(bi.EXPECTED_DISTRIBUTION),
        includes_observation_noise=np.asarray(False),
        usable_for_interval_scores=np.asarray(False),
        aligned_with_forecasts=np.asarray(True),
    )
    files["predictive_draws"] = _entry(
        npz, "predictive_draws", bi.EXPECTED_LABEL, [2, 2, 3], 2
    )
    errors = results_dir / f"per_horizon_errors_{tag}.csv"
    frame = pd.DataFrame(
        {
            "series": ["A", "A"],
            "h": [1, 2],
            "draw_index": [0, 1],
            "days_ahead": [1, 2],
            "y": [1.0, 2.0],
            "yhat": [0.5, 2.5],
            "error": [0.5, -0.5],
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
    units = results_dir / f"units_{tag}.csv"
    _write_units(units, [0.5, 1.5, 2.5])
    manifest = {
        "artifact_schema": "vangja-fixed-case-studies-1.1",
        "study": "stocks",
        "stage": "confirmation",
        "origin": cell["origin"],
        "config": cell["config"],
        "seed": cell["seed"],
        "commit": "c0ffee",
        "n_units": 3,
        "uncertainty": {
            "artifact_schema": "vangja-uncertainty-1.0",
            "origin": cell["origin"],
            "config": cell["config"],
            "tag": tag,
            "inference_method": "mapx",
            "inference_class": "map",
            "source_inference_class": "mcmc",
            "posterior_predictive_label": bi.EXPECTED_LABEL,
            "files": files,
            "gaps": gaps,
        },
    }
    if corrupt:
        corrupt(manifest, results_dir)
    (results_dir / f"manifest_{tag}.json").write_text(json.dumps(manifest))
    return {
        "config": cell["config"],
        "origin": cell["origin"],
        "seed": cell["seed"],
        "n_units": 3,
        "n_excluded": 0,
        "n_failures": 0,
        "units_sha256": sha256(units),
        "median_rel_mae": float(pd.read_csv(units)["rel_mae"].median()),
    }


def _cell(origin: str, config: str, seed: int, oi: int, ci: int) -> dict:
    return {
        "origin_index": oi,
        "config_index": ci,
        "origin": origin,
        "config": config,
        "seed": seed,
        "source_seed": 120042,
        "tag": f"{config}__{origin}__seed{seed}",
    }


@pytest.fixture()
def mini(tmp_path: Path, monkeypatch):
    """A miniature repo: two cells, a frozen bundle, a source cache, a bundle."""
    repo = tmp_path / "repo"
    results = repo / bi.RESULTS_REL
    confirmation = repo / bi.CONFIRMATION_REL
    confirmation.mkdir(parents=True)
    cells = [
        _cell("2023-01-01", "seasonal_reg_on", 42, 0, 0),
        _cell("2023-01-01", "no_transfer", 43, 0, 1),
    ]
    frozen_rows = [
        _make_cell(results, cells[0], transfer=True),
        _make_cell(results, cells[1], transfer=False),
    ]
    pd.DataFrame(frozen_rows).to_csv(confirmation / "cells.csv", index=False)
    (confirmation / "failures_by_cell.csv").write_text("config,origin,failures\n")
    # Source cache (one NUTS source shared by both cells of the origin).
    cache = results / "source_cache"
    cache.mkdir(parents=True)
    stem = "source__2023-01-01__nuts__seed120042"
    fit_info = {
        "method": "nuts",
        "target_accept": 0.9,
        "mcmc_diagnostics": {
            "n_chains": 2,
            "n_draws": 500,
            "n_params": 46,
            "max_r_hat": 1.28,
            "min_ess_bulk": 5.87,
            "min_ess_tail": 10.7,
            "min_bfmi": 1.04,
            "n_divergences": 0,
            "n_max_tree_depth_hits": 985,
            "n_params_r_hat_above_1.01": 41,
            "n_params_ess_bulk_below_400": 42,
        },
    }
    (cache / f"{stem}.fit_info.json").write_text(json.dumps(fit_info))
    (cache / f"{stem}.pkl").write_bytes(b"pickled-trace")
    (cache / f"{stem}.json").write_text("{}")
    (confirmation / "MANIFEST.json").write_text(
        json.dumps(
            {
                "source_fits": {
                    "origins": [
                        {
                            "origin": "2023-01-01",
                            "seed": 120042,
                            "fit_info_sha256": sha256(cache / f"{stem}.fit_info.json"),
                            "max_r_hat": 1.28,
                            "min_ess_bulk": 5.87,
                            "n_divergences": 0,
                            "n_max_tree_depth_hits": 985,
                        }
                    ]
                },
                "universe_sha256": {"2023-01-01": "b" * 64},
            }
        )
    )
    (repo / "uv.lock").write_text('[[package]]\nname = "numpy"\nversion = "2.5.5"\n')
    data = repo / "fixed_case_studies/stocks/data"
    _fake_data_tree(data, {"tickers/A.csv": b"ds,y\n2020-01-01,1\n"})
    (repo / bi.PROVENANCE_REL).parent.mkdir(parents=True, exist_ok=True)
    (repo / bi.PROVENANCE_REL).write_text(json.dumps({"2023-01-01": "b" * 64}))
    dev = repo / "fixed_case_studies/stocks/results/development"
    dev.mkdir(parents=True)
    (dev / "summary_by_config.csv").write_text("config,median\nseasonal_reg_on,1.3\n")
    monkeypatch.setattr(bi, "expected_cell_table", lambda *_a, **_k: cells)
    monkeypatch.setattr(bi, "EXPECTED_SOURCE_FITS", 1)
    pipeline = repo / "fixed_case_studies/results/pipeline/t021-test"
    (pipeline / "stocks/confirmation").mkdir(parents=True)
    (pipeline / "manifest.json").write_text(
        json.dumps(
            {
                "commit": "a" * 40,
                "stages": [
                    {
                        "study": "stocks",
                        "stage": "confirmation",
                        "exit_code": 0,
                        "status": "finished",
                        "total_units": len(cells),
                        "started_at": "t0",
                        "finished_at": "t1",
                        "command": "03_run_confirmation.py",
                    }
                ],
            }
        )
    )
    (pipeline / "stocks/confirmation/progress.json").write_text(
        json.dumps({"completed": len(cells), "total": len(cells), "status": "finished"})
    )
    return {"repo": repo, "results": results, "confirmation": confirmation, "cells": cells}


def _mini_preflight(mini) -> dict:
    cache = mini["results"] / "source_cache"
    files = []
    for pkl in sorted(cache.glob("*.pkl")):
        stem = pkl.name[: -len(".pkl")]
        files.append(
            {
                "stem": stem,
                "pkl_sha256": sha256(pkl),
                "fit_info_sha256": sha256(cache / f"{stem}.fit_info.json"),
            }
        )
    return {
        "status": "ok",
        "checks": [{"name": "source_cache", "status": "ok", "detail": {"files": files}}],
    }


def _build(mini, bundle: Path, *, write: bool = True, preflight=None):
    if preflight is None:
        preflight = mini["repo"] / "preflight.json"
        preflight.write_text(json.dumps(_mini_preflight(mini)))
    if write:
        # build_index.py and prepare_run.py are part of the sealed bundle.
        for name in ("build_index.py", "prepare_run.py"):
            target = bundle / name
            if not target.exists():
                target.write_bytes((REPO / "fixed_case_studies/section11" / name).read_bytes())
    return bi.build_bundle(
        mini["results"],
        mini["confirmation"],
        REPO / bi.PROTOCOL_REL,
        bundle,
        repo_root=mini["repo"],
        run_id="t021-test",
        preflight_path=preflight,
        command="uv run python fixed_case_studies/run_pipeline.py --study stocks",
        code_head_sha="a" * 40,
        env={"pymc": "6.4.0"},
        write=write,
    )


# ---------------------------------------------------------------------------
# verify_run failure classes
# ---------------------------------------------------------------------------


class TestVerifyRun:
    def _verify(self, mini, *, check_contents=True):
        return bi.verify_run(
            mini["results"],
            mini["confirmation"],
            mini["cells"],
            check_contents=check_contents,
        )

    def test_clean_run_verifies(self, mini) -> None:
        run = self._verify(mini)
        assert run["reproduction"]["cells"] == 2
        assert run["reproduction"]["matched"] == 2
        assert len(run["index_rows"]) == 7  # 4 roles + 3 roles
        assert {(row["tag"], row["role"]) for row in run["index_rows"]}

    def test_units_digest_mismatch(self, mini) -> None:
        cells = mini["cells"]
        tag = cells[0]["tag"]
        units = mini["results"] / f"units_{tag}.csv"
        units.write_text(units.read_text().replace("0.5", "0.6"))
        with pytest.raises(bi.Section11Error, match="units_digest_mismatch"):
            self._verify(mini)

    def test_missing_artifact(self, mini) -> None:
        tag = mini["cells"][0]["tag"]
        (mini["results"] / f"predictive_draws_{tag}.npz").unlink()
        with pytest.raises(bi.Section11Error, match="missing_artifact"):
            self._verify(mini)

    def test_missing_units_file(self, mini) -> None:
        tag = mini["cells"][0]["tag"]
        (mini["results"] / f"units_{tag}.csv").unlink()
        with pytest.raises(bi.Section11Error, match="missing_artifact"):
            self._verify(mini)

    def test_wrong_label(self, mini) -> None:
        tag = mini["cells"][0]["tag"]
        path = mini["results"] / f"manifest_{tag}.json"
        manifest = json.loads(path.read_text())
        manifest["uncertainty"]["posterior_predictive_label"] = "posterior_predictive"
        path.write_text(json.dumps(manifest))
        with pytest.raises(bi.Section11Error, match="wrong_label"):
            self._verify(mini)

    def test_unexpected_gap(self, mini) -> None:
        tag = mini["cells"][0]["tag"]
        path = mini["results"] / f"manifest_{tag}.json"
        manifest = json.loads(path.read_text())
        manifest["uncertainty"]["gaps"].append({"component": "inference_diagnostics"})
        path.write_text(json.dumps(manifest))
        with pytest.raises(bi.Section11Error, match="unexpected_gap"):
            self._verify(mini)

    def test_missing_structural_gap(self, mini) -> None:
        tag = mini["cells"][1]["tag"]
        path = mini["results"] / f"manifest_{tag}.json"
        manifest = json.loads(path.read_text())
        manifest["uncertainty"]["gaps"] = []
        path.write_text(json.dumps(manifest))
        with pytest.raises(bi.Section11Error, match="missing_structural_gap"):
            self._verify(mini)

    def test_artifact_integrity_mismatch(self, mini) -> None:
        tag = mini["cells"][0]["tag"]
        nc = mini["results"] / f"source_posterior_{tag}.nc"
        nc.write_bytes(nc.read_bytes() + b"tampered")
        with pytest.raises(bi.Section11Error, match="artifact_integrity_mismatch"):
            self._verify(mini)

    def test_content_contradiction_is_caught(self, mini) -> None:
        tag = mini["cells"][0]["tag"]
        npz = mini["results"] / f"predictive_draws_{tag}.npz"
        np.savez_compressed(
            npz,
            draws=np.zeros((2, 2, 3), dtype=np.float32),
            label=np.asarray("posterior_predictive"),
            distribution=np.asarray(bi.EXPECTED_DISTRIBUTION),
            includes_observation_noise=np.asarray(False),
            usable_for_interval_scores=np.asarray(False),
            aligned_with_forecasts=np.asarray(True),
        )
        path = mini["results"] / f"manifest_{tag}.json"
        manifest = json.loads(path.read_text())
        manifest["uncertainty"]["files"]["predictive_draws"]["sha256"] = sha256(npz)
        manifest["uncertainty"]["files"]["predictive_draws"]["bytes"] = npz.stat().st_size
        path.write_text(json.dumps(manifest))
        with pytest.raises(bi.Section11Error, match="artifact_integrity_mismatch"):
            self._verify(mini)

    def test_missing_cell(self, mini) -> None:
        tag = mini["cells"][1]["tag"]
        for name in ("manifest", "units", "source_posterior", "predictive_draws", "per_horizon_errors"):
            suffix = "json" if name == "manifest" else "csv" if name in ("units", "per_horizon_errors") else "nc" if name == "source_posterior" else "npz"
            (mini["results"] / f"{name}_{tag}.{suffix}").unlink()
        with pytest.raises(bi.Section11Error, match="missing_cell"):
            self._verify(mini)

    def test_transferred_prior_must_match_its_source_posterior(self, mini) -> None:
        tag = next(
            cell["tag"] for cell in mini["cells"] if cell["config"] == "seasonal_reg_on"
        )
        path = mini["results"] / f"transferred_prior_{tag}.json"
        payload = json.loads(path.read_text())
        payload["source_posterior_sha256"] = "0" * 64
        path.write_text(json.dumps(payload))
        manifest_path = mini["results"] / f"manifest_{tag}.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["uncertainty"]["files"]["transferred_prior"]["sha256"] = sha256(path)
        manifest["uncertainty"]["files"]["transferred_prior"]["bytes"] = path.stat().st_size
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(bi.Section11Error, match="artifact_integrity_mismatch"):
            self._verify(mini)

    def test_source_cache_refit_detected(self, mini) -> None:
        cells = mini["cells"]
        preflight = {
            "checks": [
                {
                    "name": "source_cache",
                    "detail": {
                        "files": [
                            {
                                "stem": "source__2023-01-01__nuts__seed120042",
                                "pkl_sha256": "0" * 64,
                                "fit_info_sha256": sha256(
                                    mini["results"] / "source_cache/source__2023-01-01__nuts__seed120042.fit_info.json"
                                ),
                            }
                        ]
                    },
                }
            ]
        }
        with pytest.raises(bi.Section11Error, match="source_cache_mismatch"):
            bi.verify_run(
                mini["results"],
                mini["confirmation"],
                cells,
                source_cache_dir=mini["results"] / "source_cache",
                preflight=preflight,
            )


# ---------------------------------------------------------------------------
# Bundle write / check / fixed point / deletion mutations
# ---------------------------------------------------------------------------


class TestBundle:
    def test_write_refuses_without_preflight(self, mini, tmp_path: Path) -> None:
        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        with pytest.raises(bi.Section11Error, match="preflight: --write requires"):
            bi.build_bundle(
                mini["results"],
                mini["confirmation"],
                REPO / bi.PROTOCOL_REL,
                bundle,
                repo_root=mini["repo"],
                run_id="t021-test",
                preflight_path=None,
                command="uv run python fixed_case_studies/run_pipeline.py --study stocks",
                code_head_sha="a" * 40,
                env={"pymc": "6.4.0"},
                write=True,
            )

    def test_index_carries_the_source_draws_digest(self, mini, tmp_path: Path) -> None:
        import pandas as pd

        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        _build(mini, bundle)
        index = pd.read_csv(bundle / "index.csv")
        prior = index[index["role"] == "transferred_prior"]
        assert len(prior) == 1
        assert prior.iloc[0]["source_draws_sha256"] == "a" * 64
        other = index[index["role"] != "transferred_prior"]
        assert other["source_draws_sha256"].isna().all()

    def test_failure_census_is_read_not_asserted(self, mini, tmp_path: Path) -> None:
        census = bi.run_failure_census(
            mini["results"], mini["repo"], "t021-test", mini["cells"]
        )
        assert census["cells_with_manifest"] == 2
        assert census["failed_cells"] == 0
        assert census["exit_code"] == 0
        assert census["completed"] == 2

    def test_write_refuses_a_failed_stage(self, mini, tmp_path: Path) -> None:
        pipeline = mini["repo"] / "fixed_case_studies/results/pipeline/t021-test"
        payload = json.loads((pipeline / "manifest.json").read_text())
        payload["stages"][0]["exit_code"] = 1
        (pipeline / "manifest.json").write_text(json.dumps(payload))
        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        with pytest.raises(bi.Section11Error, match="failures: pipeline stage exit code"):
            _build(mini, bundle)

    def test_write_then_check_is_green(self, mini, tmp_path: Path) -> None:
        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        payload = _build(mini, bundle)
        assert payload["counts"]["cells"] == 2
        assert payload["reproduction"]["matched"] == 2
        checked = bi.check_bundle(bundle, mini["results"])
        assert checked["verified"] == 8
        assert checked["index_rows"] == 7
        assert checked["rehashed_artifacts"] == 7
        assert checked["cells_matched"] == "2/2"

    def test_fixed_point_matches_sha256sums(self, mini, tmp_path: Path) -> None:
        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        _build(mini, bundle)
        manifest = json.loads((bundle / "MANIFEST.json").read_text())
        sums = dict(
            (name, digest)
            for digest, name in pr_lines(bundle / "SHA256SUMS")
        )
        assert manifest["files"] == sums
        assert "MANIFEST.json" not in sums
        assert "SHA256SUMS" not in sums
        assert manifest["fixed_point"]

    def test_deletion_mutation_index_row_reds(self, mini, tmp_path: Path) -> None:
        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        _build(mini, bundle)
        rows = (bundle / "index.csv").read_text().splitlines()
        (bundle / "index.csv").write_text("\n".join(rows[:-1]) + "\n")
        with pytest.raises(bi.Section11Error, match="bundle_integrity"):
            bi.check_bundle(bundle)

    def test_deletion_mutation_manifest_files_entry_reds(self, mini, tmp_path: Path) -> None:
        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        _build(mini, bundle)
        manifest = json.loads((bundle / "MANIFEST.json").read_text())
        manifest["files"].pop("index.csv")
        (bundle / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
        with pytest.raises(bi.Section11Error, match="bundle_integrity"):
            bi.check_bundle(bundle)

    def test_check_rehashes_artifacts_and_reds_on_change(self, mini, tmp_path: Path) -> None:
        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        _build(mini, bundle)
        tag = mini["cells"][0]["tag"]
        path = mini["results"] / f"per_horizon_errors_{tag}.csv"
        path.write_text(path.read_text() + "A,3,2,3,1.0,1.0,0.0\n")
        with pytest.raises(bi.Section11Error, match="artifact_integrity_mismatch"):
            bi.check_bundle(bundle, mini["results"])

    def test_write_refuses_when_reproduction_fails(self, mini, tmp_path: Path) -> None:
        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        tag = mini["cells"][0]["tag"]
        units = mini["results"] / f"units_{tag}.csv"
        units.write_text(units.read_text().replace("0.5", "0.6"))
        with pytest.raises(bi.Section11Error, match="units_digest_mismatch"):
            _build(mini, bundle)
        assert not (bundle / "index.csv").exists()

    def test_missing_readme_is_named(self, mini, tmp_path: Path) -> None:
        bundle = tmp_path / "section11"
        bundle.mkdir()
        with pytest.raises(bi.Section11Error, match="missing_artifact: bundle file README.md"):
            _build(mini, bundle)

    def test_gate_manifest_is_gate_shaped(self, mini, tmp_path: Path) -> None:
        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        _build(mini, bundle)
        gate = json.loads((bundle / "manifest.json").read_text())
        assert gate["commit_sha"] == "a" * 40
        assert gate["reproduction_command"].startswith("uv run python")
        assert gate["seeds"]["n_cells"] == 2
        assert "environment" in gate
        assert gate["counts"]["cells"] == 2


def pr_lines(path: Path) -> list[tuple[str, str]]:
    return bi._parse_sums(path)


# ---------------------------------------------------------------------------
# Tests never write into the study results trees
# ---------------------------------------------------------------------------


def _study_result_files() -> set[str]:
    found = set()
    for study in ("stocks", "smart_home"):
        root = REPO / "fixed_case_studies" / study / "results"
        if root.exists():
            found |= {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    return found


class TestNoStudyResultsWrites:
    def test_bundle_build_touches_no_study_results(self, mini, tmp_path: Path) -> None:
        before = _study_result_files()
        bundle = tmp_path / "section11"
        bundle.mkdir()
        (bundle / "README.md").write_text("retention index\n")
        _build(mini, bundle)
        bi.check_bundle(bundle, mini["results"])
        assert _study_result_files() == before
