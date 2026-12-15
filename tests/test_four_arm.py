"""Tests for the T-033 four-arm attribution stage (12_four_arm.py).

Offline, deterministic, tmp_path-only for writes; no sampler/model fit, no
network/data fetch and no results-tree write.  The collect/determinism test
reads the machine-local frozen T-009 development tree and the four-arm results
tree read-only when present (as ``--collect`` does); all tamper probes operate
on tmp copies of the committed bundle.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies.stocks import config as stock_config

STAGE = importlib.import_module("fixed_case_studies.stocks.12_four_arm")
BUNDLE = REPO_ROOT / "fixed_case_studies" / "four_arm"
CONFIRMATION = REPO_ROOT / "fixed_case_studies" / "confirmation"
CONFIG = REPO_ROOT / "fixed_case_studies" / "stocks" / "config.py"
DEFAULT_COMMAND = "test-command"
EXPECTED_BUNDLE_FILES = sorted(
    [
        "DESIGN.md",
        "DESIGN.sha256",
        "README.md",
        "MANIFEST.json",
        "SHA256SUMS",
        "arm_summary.csv",
        "contrast_summary.csv",
        "per_origin_summary.csv",
        "accounting.csv",
        "failures.csv",
    ]
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_bundle(tmp_path: Path) -> Path:
    dst = tmp_path / "bundle"
    shutil.copytree(BUNDLE, dst)
    return dst


def _system_exit_message(fn) -> str:
    with pytest.raises(SystemExit) as exc:
        fn()
    return str(exc.value)


def _read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _rehash_sums(bundle: Path) -> None:
    lines = []
    for path in sorted(bundle.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            lines.append(f"{_sha(path)}  {path.name}")
    (bundle / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fast_check_kwargs(tmp_path: Path) -> dict:
    # Skip the heavy machine-local data/tree recomputation for semantic probes;
    # the committed-bundle check and a dedicated recomputation probe cover it.
    return {
        "results_root": tmp_path / "no_results",
        "dev_results_root": tmp_path / "no_dev_results",
        "data_dir": tmp_path / "no_data",
        "confirmation_dir": CONFIRMATION,
        "protocol_dir": REPO_ROOT / "fixed_case_studies" / "protocol",
        "config_path": CONFIG,
    }


def test_design_sidecar_and_frozen_arm_definitions():
    design_sha = STAGE.design_digest()
    assert design_sha == _sha(BUNDLE / "DESIGN.md")
    assert design_sha == (
        "23a3ce7ffb3cbe19ada55659f8c5b049918a1a4edea44069512ace2b72964aa9"
    )
    sidecar = (BUNDLE / "DESIGN.sha256").read_text(encoding="utf-8").strip()
    assert sidecar.startswith(design_sha)

    arms = STAGE.arm_definitions()
    assert [a["arm_id"] for a in arms] == [1, 2, 3, 4]
    assert [a["config"] for a in arms] == [
        "target_only",
        "transfer_only",
        "context_group",
        "combined",
    ]
    for arm in arms:
        config_name = arm["config"]
        cfg = stock_config.CONFIGS[config_name]
        assert arm["fields"] == STAGE.EXPECTED_ARM_FIELDS[config_name]
        assert arm["fields"]["name"] == config_name
        assert arm["fields"]["lt_loss_factor"] == cfg.lt_loss_factor
        assert arm["fields"]["lt_pool"] == cfg.lt_pool
        assert arm["fields"]["fs_pool"] == cfg.fs_pool
        assert arm["fields"]["include_context_group"] == cfg.include_context_group
        assert arm["fields"]["tune_method"] == cfg.tune_method
    by_config = {a["config"]: a["fields"] for a in arms}
    assert by_config["target_only"]["lt_loss_factor"] == 0.0
    assert by_config["transfer_only"]["lt_loss_factor"] == 1.0
    assert by_config["context_group"]["lt_loss_factor"] == 1.0
    assert by_config["combined"]["lt_loss_factor"] == 1.0
    assert by_config["target_only"]["lt_pool"] == "individual"
    assert by_config["transfer_only"]["lt_pool"] == "individual"
    assert by_config["context_group"]["lt_pool"] == "partial"
    assert by_config["combined"]["lt_pool"] == "partial"
    assert by_config["target_only"]["include_context_group"] is False
    assert by_config["transfer_only"]["include_context_group"] is False
    assert by_config["context_group"]["include_context_group"] is True
    assert by_config["combined"]["include_context_group"] is True
    assert by_config["target_only"]["tune_method"] is None
    assert by_config["transfer_only"]["tune_method"] == "prior_from_idata"
    assert by_config["context_group"]["tune_method"] is None
    assert by_config["combined"]["tune_method"] == "prior_from_idata"
    assert [a["effective_trend_potential"] for a in arms] == [
        "inactive",
        "active",
        "inactive",
        "active",
    ]


def test_combined_seed_rule_deterministic_and_distinct_from_arms_1_3():
    origins = list(stock_config.DEV_ORIGINS)
    assert len(origins) == 24
    combined = [STAGE.combined_seed_for(i) for i in range(24)]
    assert combined == list(range(50, 2351, 100))
    assert combined == [STAGE.combined_seed_for(i) for i in range(24)]
    assert combined == [
        int(STAGE.runner.seed_for(i, len(stock_config.MAIN_MATRIX))) for i in range(24)
    ]
    assert len(stock_config.MAIN_MATRIX) == 8
    dev_seeds = {}
    for config_name in STAGE.DEV_ARM_CONFIGS:
        seeds = [STAGE.dev_seed_for(i, config_name) for i in range(24)]
        dev_seeds[config_name] = seeds
        assert set(seeds).isdisjoint(combined)
        assert seeds == [
            int(STAGE.runner.seed_for(i, stock_config.MAIN_MATRIX.index(config_name)))
            for i in range(24)
        ]
    all_dev = set()
    for seeds in dev_seeds.values():
        all_dev.update(seeds)
    assert len(all_dev) == 72
    assert all_dev.isdisjoint(combined)
    assert STAGE.source_seed_for("2013-01-01") == 42
    assert STAGE.source_seed_for("2014-12-01") == 12053


def test_frozen_input_hashes_and_committed_dev_rows_full_precision():
    origins = STAGE._verify_origins(STAGE.PROTOCOL_DIR)
    assert origins["sha256"] == STAGE.FROZEN_ORIGINS_SHA
    assert origins["rows"] == 24
    assert _sha(CONFIG) == STAGE.FROZEN_CONFIG_SHA
    conf = STAGE._verify_confirmation(CONFIRMATION)
    assert conf["manifest_sha256"] == STAGE.FROZEN_CONFIRMATION_MANIFEST_SHA
    assert conf["aggregate_sha256"] == STAGE.FROZEN_CONFIRMATION_AGGREGATE_SHA
    assert conf["cells_sha256"] == STAGE.FROZEN_CONFIRMATION_CELLS_SHA
    expected = {
        "target_only": "1.3048930413522781",
        "transfer_only": "1.225977662423527",
        "context_group": "4.424018191761616",
    }
    for config_name, median in expected.items():
        row = conf["development_rows"][config_name]
        assert row["stage"] == "development"
        assert row["median"] == median
        assert row["n_units"] == "8925"
        assert row["n_excluded"] == "0"
        assert row["n_failures"] == "0"


def test_committed_bundle_check_green_readme_citations_and_arm_recomputation():
    result = STAGE.check(BUNDLE)
    manifest_sha = _sha(BUNDLE / "MANIFEST.json")
    assert result["manifest_sha256"] == manifest_sha
    assert result["arm_summary_rows"] == 4
    assert result["contrast_summary_rows"] == 7
    assert result["per_origin_summary_rows"] == 96
    assert result["accounting_rows"] == 96
    assert result["failures_rows"] == 0
    if (STAGE.RESULTS_ROOT).is_dir() and STAGE.DEV_RESULTS_DIR.is_dir():
        assert result["results_tree_present"] is True
        assert result["cells_checked"] == 96

    readme = (BUNDLE / "README.md").read_text(encoding="utf-8")
    assert f"MANIFEST.json sha256: `{manifest_sha}`" in readme
    assert "Post-hoc descriptive analysis" in readme
    assert "not a confirmation run" in readme
    assert "no selection, ranking or re-scoring" in readme
    assert "not a clean factorial" in readme
    assert "8,925 units" in readme

    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "vangja-four-arm-manifest-1.0"
    assert manifest["task_id"] == "T-033"
    assert manifest["stage"] == "four_arm"
    assert manifest["task_base_sha"] == STAGE.BASE_SHA
    assert manifest["branch"] == STAGE.BRANCH
    assert len(manifest["code_head_sha"]) == 40
    assert manifest["design"]["sha256"] == STAGE.design_digest()
    assert manifest["arms"] == STAGE.arm_definitions()
    assert manifest["non_claims"] == STAGE.NON_CLAIMS
    assert all(p["source_method"] == "advi" for p in manifest["payloads"])
    assert manifest["seeds"]["combined_config_index"] == 8
    assert manifest["seeds"]["combined_target_seeds"] == list(range(50, 2351, 100))
    assert len(manifest["payloads"]) == 96
    assert manifest["counts"] == {
        "arms": 4,
        "origins": 24,
        "cells_total": 96,
        "cells_complete": 96,
        "dev_cells": 72,
        "combined_cells": 24,
        "units_per_arm": 8925,
        "joined_units": 8925,
        "series": 386,
        "exclusions": 0,
        "failures": 0,
        "arm_summary_rows": 4,
        "contrast_summary_rows": 7,
        "per_origin_summary_rows": 96,
        "accounting_rows": 96,
        "failures_rows": 0,
    }
    assert set(manifest["files"]) == {
        "DESIGN.md",
        "DESIGN.sha256",
        "arm_summary.csv",
        "contrast_summary.csv",
        "per_origin_summary.csv",
        "accounting.csv",
        "failures.csv",
    }
    inputs = manifest["inputs"]
    assert inputs["config_sha256"] == STAGE.FROZEN_CONFIG_SHA
    assert inputs["origins_sha256"] == STAGE.FROZEN_ORIGINS_SHA
    assert inputs["confirmation_manifest_sha256"] == (
        STAGE.FROZEN_CONFIRMATION_MANIFEST_SHA
    )
    assert inputs["data_tree"]["digest"] == STAGE.FROZEN_DATA_DIGEST
    assert inputs["data_tree"]["files"] == 614
    assert inputs["data_tree"]["bytes"] == 565242193
    assert inputs["frozen_dev_tree"]["manifest_files"] == 192
    assert inputs["frozen_dev_tree"]["units_files"] == 192
    assert inputs["source_cache"]["files"] == 48
    assert inputs["source_cache"]["digest"] == STAGE.FROZEN_SOURCE_CACHE_DIGEST
    assert inputs["sealed_bundles"]["reaudit"] == {"files": 46, "ok": True}
    assert inputs["sealed_bundles"]["covariance_comparison"]["files"] == 2
    assert "sums_sha256" not in inputs["sealed_bundles"]["reaudit"]
    assert "reseal" in inputs["sealed_bundles_policy"]

    # Arms 1-3 reproduce the committed development rows at full precision.
    header, arm_rows = _read_rows(BUNDLE / "arm_summary.csv")
    assert header == STAGE.ARM_SUMMARY_COLUMNS
    assert len(arm_rows) == 4
    committed = STAGE._committed_dev_rows(CONFIRMATION)
    by_config = {row["config"]: row for row in arm_rows}
    for config_name in STAGE.DEV_ARM_CONFIGS:
        row = by_config[config_name]
        crow = committed[config_name]
        for column in (
            "median",
            "mean",
            "q1",
            "q3",
            "prop_below_1",
            "n_units",
            "n_excluded",
            "n_failures",
        ):
            assert row[column] == crow[column], (config_name, column)
    combined_row = by_config["combined"]
    assert combined_row["n_units"] == "8925"
    assert combined_row["n_excluded"] == "0"
    assert combined_row["n_failures"] == "0"
    assert float(combined_row["median"]) > 0

    # Accounting: 96 rows, 24 origins x 4 arms, 8925 units/arm, 0 drops.
    aheader, accounting = _read_rows(BUNDLE / "accounting.csv")
    assert aheader == STAGE.ACCOUNTING_COLUMNS
    assert len(accounting) == 96
    units_by_arm = {cfg: 0 for cfg in STAGE.ARM_CONFIGS}
    joins_by_arm = {cfg: 0 for cfg in STAGE.ARM_CONFIGS}
    for row in accounting:
        cfg = row["config"]
        n_units = int(row["n_units"])
        assert int(row["n_excluded"]) == 0
        assert int(row["n_failures"]) == 0
        assert int(row["n_units_not_joined"]) == 0
        assert int(row["n_join_units"]) == n_units
        assert row["source_method"] == "advi"
        assert row["cell_complete"] == "True"
        assert row["source_kind"] == (
            "frozen_development_tree"
            if cfg in STAGE.DEV_ARM_CONFIGS
            else "four_arm_results_tree"
        )
        if cfg == "combined":
            assert int(row["seed"]) == STAGE.combined_seed_for(
                list(stock_config.DEV_ORIGINS).index(row["origin"])
            )
        units_by_arm[cfg] += n_units
        joins_by_arm[cfg] += int(row["n_join_units"])
    assert units_by_arm == {cfg: 8925 for cfg in STAGE.ARM_CONFIGS}
    assert joins_by_arm == {cfg: 8925 for cfg in STAGE.ARM_CONFIGS}

    # Per-origin summary is consistent with arm rows (weighted mean/prop, counts).
    pheader, per_origin = _read_rows(BUNDLE / "per_origin_summary.csv")
    assert pheader == STAGE.PER_ORIGIN_COLUMNS
    assert len(per_origin) == 96
    for cfg in STAGE.ARM_CONFIGS:
        rows = [r for r in per_origin if r["config"] == cfg]
        assert len(rows) == 24
        total = sum(int(r["n_units"]) for r in rows)
        assert total == 8925
        weighted_mean = sum(float(r["mean"]) * int(r["n_units"]) for r in rows) / total
        weighted_prop = (
            sum(float(r["prop_below_1"]) * int(r["n_units"]) for r in rows) / total
        )
        assert weighted_mean == pytest.approx(
            float(by_config[cfg]["mean"]), rel=1e-12, abs=1e-12
        )
        assert weighted_prop == pytest.approx(
            float(by_config[cfg]["prop_below_1"]), abs=1e-12
        )

    fheader, failures = _read_rows(BUNDLE / "failures.csv")
    assert fheader == STAGE.FAILURE_COLUMNS
    assert failures == []


def test_plan_deterministic_computes_nothing_and_enumerates_cells(tmp_path):
    if not (STAGE.DATA_DIR.is_dir() and STAGE.DEV_RESULTS_DIR.is_dir()):
        # Both inputs are gitignored/machine-local; a fresh clone still runs
        # the committed-bundle checks above. No skip marker is added.
        return
    before = sorted(p.as_posix() for p in tmp_path.rglob("*"))
    STAGE.write_plan(tmp_path / "plan1")
    STAGE.write_plan(tmp_path / "plan2")
    assert sorted(
        p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()
    ) == [
        "plan1/plan.json",
        "plan1/plan_manifest.json",
        "plan2/plan.json",
        "plan2/plan_manifest.json",
    ]
    assert (tmp_path / "plan1" / "plan.json").read_bytes() == (
        tmp_path / "plan2" / "plan.json"
    ).read_bytes()
    assert (tmp_path / "plan1" / "plan_manifest.json").read_bytes() == (
        tmp_path / "plan2" / "plan_manifest.json"
    ).read_bytes()
    plan_sha = _sha(tmp_path / "plan1" / "plan.json")
    assert plan_sha == _sha(tmp_path / "plan2" / "plan.json")
    assert before == []
    plan = json.loads((tmp_path / "plan1" / "plan.json").read_text(encoding="utf-8"))
    assert plan["task_id"] == "T-033"
    assert plan["stage"] == "four_arm"
    assert plan["base_sha"] == STAGE.BASE_SHA
    assert plan["design"]["sha256"] == STAGE.design_digest()
    assert plan["code"]["stage_sha256"] == _sha(STAGE.STAGE_PATH)
    assert plan["code"]["config_sha256"] == STAGE.FROZEN_CONFIG_SHA
    assert plan["arm_order"] == [
        "target_only",
        "transfer_only",
        "context_group",
        "combined",
    ]
    assert plan["arms"] == STAGE.arm_definitions()
    assert len(plan["cells"]) == 24
    assert [c["origin"] for c in plan["cells"]] == list(stock_config.DEV_ORIGINS)
    assert all(c["config"] == "combined" for c in plan["cells"])
    assert [c["target_seed"] for c in plan["cells"]] == list(range(50, 2351, 100))
    assert [c["source_seed"] for c in plan["cells"]] == [
        STAGE.source_seed_for(o) for o in stock_config.DEV_ORIGINS
    ]
    assert all(c["source_method"] == "advi" for c in plan["cells"])
    assert all(c["stage"] == "four_arm" for c in plan["cells"])
    assert plan["seed_policy"]["combined_target_seeds"] == list(range(50, 2351, 100))
    assert len(plan["contrasts"]) == 7
    assert [c["contrast_id"] for c in plan["contrasts"]] == [
        c["contrast_id"] for c in STAGE.CONTRASTS
    ]
    assert plan["inputs"]["config_sha256"] == STAGE.FROZEN_CONFIG_SHA
    assert plan["inputs"]["origins"]["sha256"] == STAGE.FROZEN_ORIGINS_SHA
    assert plan["inputs"]["data_tree"]["digest"] == STAGE.FROZEN_DATA_DIGEST
    assert plan["inputs"]["dev_tree"]["manifest_files"] == 192
    assert plan["inputs"]["source_cache"]["files"] == 48
    assert plan["expected_tables"]["arm_summary.csv"]["rows"] == 4
    assert plan["expected_tables"]["contrast_summary.csv"]["rows"] == 7
    assert plan["expected_tables"]["per_origin_summary.csv"]["rows"] == 96
    assert plan["expected_tables"]["accounting.csv"]["rows"] == 96
    assert plan["expected_tables"]["failures.csv"]["rows"] == 0
    assert plan["expected_counts"]["units_per_arm"] == 8925
    assert plan["expected_counts"]["cells_total"] == 96
    assert plan["expected_counts"]["combined_cells"] == 24
    assert plan["note"].lower().startswith("plan computes nothing")
    manifest = json.loads(
        (tmp_path / "plan1" / "plan_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["plan_sha256"] == plan_sha
    assert manifest["expected_counts"] == plan["expected_counts"]
    assert manifest["inputs"] == plan["inputs"]


def test_collect_deterministic_byte_identical_and_no_results_tree_write(tmp_path):
    if not (STAGE.RESULTS_ROOT.is_dir() and STAGE.DEV_RESULTS_DIR.is_dir()):
        # Both result trees are gitignored/machine-local; a fresh clone still
        # runs the committed-bundle checks above. No skip marker is added.
        return
    protected = {}
    for root in (STAGE.RESULTS_ROOT, STAGE.DEV_RESULTS_DIR, CONFIRMATION):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                stat = path.stat()
                protected[path.as_posix()] = (stat.st_size, stat.st_mtime_ns)
    out1 = tmp_path / "b1"
    out2 = tmp_path / "b2"
    STAGE.collect(bundle_dir=out1, run_command=DEFAULT_COMMAND)
    STAGE.collect(bundle_dir=out2, run_command=DEFAULT_COMMAND)
    assert sorted(p.name for p in out1.iterdir()) == EXPECTED_BUNDLE_FILES
    assert sorted(p.name for p in out2.iterdir()) == EXPECTED_BUNDLE_FILES
    for name in EXPECTED_BUNDLE_FILES:
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes(), name
    # Tables recomputed from frozen inputs reproduce the committed bundle tables.
    for name in STAGE.BUNDLE_TABLES:
        assert (out1 / name).read_bytes() == (BUNDLE / name).read_bytes(), name
    result = STAGE.check(out1)
    assert result["manifest_sha256"] == _sha(out1 / "MANIFEST.json")
    assert result["results_tree_present"] is True
    assert result["cells_checked"] == 96
    assert result["failures_rows"] == 0
    manifest = json.loads((out1 / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["command"] == DEFAULT_COMMAND
    assert "no selection, ranking or re-scoring" in (out1 / "README.md").read_text(
        encoding="utf-8"
    )
    # No raw payloads and no writes to the machine-local trees/confirmation.
    assert not (out1 / "units_combined__2013-01-01__seed50.csv").exists()
    assert not (out1 / "forecasts_combined__2013-01-01__seed50.csv").exists()
    for path in (out1, out2):
        assert not any(
            name.startswith(("units_", "forecasts_", "manifest_comb"))
            for name in (p.name for p in path.iterdir())
        )
    after = {}
    for root in (STAGE.RESULTS_ROOT, STAGE.DEV_RESULTS_DIR, CONFIRMATION):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                stat = path.stat()
                after[path.as_posix()] = (stat.st_size, stat.st_mtime_ns)
    assert after == protected


def test_check_rejects_tampered_table_row_missing_and_extra_rows(tmp_path):
    kwargs = _fast_check_kwargs(tmp_path)
    # Tampered cell in arm_summary names the row/config and column.
    bundle = _copy_bundle(tmp_path / "tampered_cell")
    path = bundle / "arm_summary.csv"
    header, rows = _read_rows(path)
    for row in rows:
        if row["config"] == "target_only":
            row["median"] = repr(float(row["median"]) + 0.001)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _rehash_sums(bundle)
    message = _system_exit_message(lambda: STAGE.check(bundle, **kwargs))
    assert "arm_summary.csv row target_only" in message
    assert "median" in message

    # Missing per-origin row names the missing key.
    bundle2 = _copy_bundle(tmp_path / "missing_row")
    path2 = bundle2 / "per_origin_summary.csv"
    header2, rows2 = _read_rows(path2)
    rows2 = rows2[:-1]
    with open(path2, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header2, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows2)
    _rehash_sums(bundle2)
    message2 = _system_exit_message(lambda: STAGE.check(bundle2, **kwargs))
    assert "per_origin_summary.csv missing row" in message2
    assert "2014-12-01" in message2

    # Extra per-origin row names the extra key.
    bundle3 = _copy_bundle(tmp_path / "extra_row")
    path3 = bundle3 / "per_origin_summary.csv"
    header3, rows3 = _read_rows(path3)
    extra = dict(rows3[0])
    extra["origin"] = "2099-01-01"
    rows3.append(extra)
    with open(path3, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header3, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows3)
    _rehash_sums(bundle3)
    message3 = _system_exit_message(lambda: STAGE.check(bundle3, **kwargs))
    assert "per_origin_summary.csv unexpected row" in message3
    assert "2099-01-01" in message3


def test_check_recompute_names_tampered_combined_per_origin_row(tmp_path):
    if not (STAGE.RESULTS_ROOT.is_dir() and STAGE.DEV_RESULTS_DIR.is_dir()):
        return
    bundle = _copy_bundle(tmp_path / "tampered_combined_cell")
    path = bundle / "per_origin_summary.csv"
    header, rows = _read_rows(path)
    target = next(
        r for r in rows if r["origin"] == "2013-01-01" and r["config"] == "combined"
    )
    original = target["median"]
    target["median"] = repr(float(original) + 0.001)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _rehash_sums(bundle)
    message = _system_exit_message(lambda: STAGE.check(bundle))
    assert "per_origin_summary.csv row ('2013-01-01', '4')" in message or (
        "per_origin_summary.csv row ('2013-01-01', 4)" in message
    )
    assert "median" in message


def test_check_rejects_tampered_input_digest_manifest_design_seals(tmp_path):
    kwargs = _fast_check_kwargs(tmp_path)
    # Tampered config input digest names the config input.
    bad_config = tmp_path / "config.py"
    bad_config.write_text(CONFIG.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    kwargs_cfg = dict(kwargs)
    kwargs_cfg["config_path"] = bad_config
    message = _system_exit_message(lambda: STAGE.check(BUNDLE, **kwargs_cfg))
    assert "config input sha256" in message

    # Tampered origins input names CONFIRMATION_ORIGINS.csv.
    bad_proto = tmp_path / "protocol"
    bad_proto.mkdir()
    shutil.copy2(STAGE.ORIGINS_PATH, bad_proto / "CONFIRMATION_ORIGINS.csv")
    shutil.copy2(STAGE.ORIGINS_SIDECAR, bad_proto / "CONFIRMATION_ORIGINS.sha256")
    with open(bad_proto / "CONFIRMATION_ORIGINS.csv", "a", encoding="utf-8") as fh:
        fh.write("\n")
    kwargs_orig = dict(kwargs)
    kwargs_orig["protocol_dir"] = bad_proto
    message2 = _system_exit_message(lambda: STAGE.check(BUNDLE, **kwargs_orig))
    assert "CONFIRMATION_ORIGINS.csv sha256 mismatch" in message2

    # Tampered confirmation aggregate names the file.
    bad_conf = tmp_path / "confirmation"
    shutil.copytree(CONFIRMATION, bad_conf)
    with open(bad_conf / "aggregate_by_config.csv", "a", encoding="utf-8") as fh:
        fh.write("\n")
    kwargs_conf = dict(kwargs)
    kwargs_conf["confirmation_dir"] = bad_conf
    message3 = _system_exit_message(lambda: STAGE.check(BUNDLE, **kwargs_conf))
    assert "confirmation aggregate_by_config.csv sha256 mismatch" in message3

    # Tampered MANIFEST design.sha256 names the design cell.
    bundle = _copy_bundle(tmp_path / "bad_manifest_design")
    manifest_path = bundle / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["design"]["sha256"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _rehash_sums(bundle)
    message4 = _system_exit_message(lambda: STAGE.check(bundle, **kwargs))
    assert "MANIFEST.json design.sha256" in message4
    assert "DESIGN.md" in message4

    # Tampered MANIFEST table digest names the table.
    bundle2 = _copy_bundle(tmp_path / "bad_manifest_table")
    manifest_path2 = bundle2 / "MANIFEST.json"
    manifest2 = json.loads(manifest_path2.read_text(encoding="utf-8"))
    manifest2["files"]["arm_summary.csv"] = "0" * 64
    manifest_path2.write_text(
        json.dumps(manifest2, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _rehash_sums(bundle2)
    message5 = _system_exit_message(lambda: STAGE.check(bundle2, **kwargs))
    assert "MANIFEST.json file digest mismatch for arm_summary.csv" in message5

    # Tampered DESIGN.md against its sidecar names DESIGN.
    bundle3 = _copy_bundle(tmp_path / "bad_design")
    with open(bundle3 / "DESIGN.md", "a", encoding="utf-8") as fh:
        fh.write("\n")
    _rehash_sums(bundle3)
    message6 = _system_exit_message(lambda: STAGE.check(bundle3, **kwargs))
    assert "DESIGN.md" in message6
    assert "sha256 mismatch" in message6

    # Tampered MANIFEST sealed-bundle metadata names the bundle cell.
    bundle4 = _copy_bundle(tmp_path / "bad_sealed_meta")
    manifest_path4 = bundle4 / "MANIFEST.json"
    manifest4 = json.loads(manifest_path4.read_text(encoding="utf-8"))
    manifest4["inputs"]["sealed_bundles"]["reaudit"]["files"] = 45
    manifest_path4.write_text(
        json.dumps(manifest4, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _rehash_sums(bundle4)
    message7 = _system_exit_message(lambda: STAGE.check(bundle4, **kwargs))
    assert "inputs.sealed_bundles.reaudit" in message7

    # Tampered MANIFEST origins digest names the origins input cell.
    bundle5 = _copy_bundle(tmp_path / "bad_manifest_origins")
    manifest_path5 = bundle5 / "MANIFEST.json"
    manifest5 = json.loads(manifest_path5.read_text(encoding="utf-8"))
    manifest5["inputs"]["origins_sha256"] = "0" * 64
    manifest_path5.write_text(
        json.dumps(manifest5, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _rehash_sums(bundle5)
    message8 = _system_exit_message(lambda: STAGE.check(bundle5, **kwargs))
    assert "MANIFEST.json inputs.origins_sha256 mismatch" in message8


@pytest.mark.parametrize(
    "argv",
    [
        ["--plan", "--max-stocks", "5"],
        ["--plan", "--horizon-days", "30"],
        ["--plan", "--select", "seasonal_reg_on"],
        ["--plan", "--rank"],
        ["--plan", "--rescore"],
        ["--plan", "--configs", "combined"],
        ["--plan", "--source-method", "nuts"],
        ["--plan", "--seed", "1"],
        ["--collect", "--confirmation"],
        ["--run", "--stage", "confirmation"],
    ],
)
def test_no_selection_override_or_confirmation_flags(argv):
    with pytest.raises(SystemExit):
        STAGE.parse_args(argv)


@pytest.mark.parametrize(
    "argv",
    [
        ["--preflight"],
        ["--plan"],
        ["--collect"],
        ["--check"],
        ["--run", "--resume"],
        ["--run", "--origins", "2013-01-01", "2013-02-01"],
        ["--collect", "--run-command", "cmd"],
        ["--check", "--bundle-dir", "x"],
    ],
)
def test_supported_stage_modes_parse(argv):
    args = STAGE.parse_args(argv)
    assert (
        sum(
            bool(getattr(args, mode))
            for mode in ("preflight", "plan", "run", "collect", "check")
        )
        == 1
    )
