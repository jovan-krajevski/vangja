"""Tests for the T-032 negative-transfer regime stage (11_negative_transfer.py).

Offline, deterministic analysis of the committed frozen confirmation CSVs;
tmp_path is used for build/tamper copies, no sampler/model fit/fetch and no
results-tree write.  Runs in a few seconds.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies import common

STAGE = importlib.import_module("fixed_case_studies.stocks.11_negative_transfer")
BUNDLE = REPO_ROOT / "fixed_case_studies" / "negative_transfer"
CONFIRMATION = REPO_ROOT / "fixed_case_studies" / "confirmation"
DEFAULT_COMMAND = "test-command"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_bundle(tmp_path: Path) -> Path:
    dst = tmp_path / "bundle"
    shutil.copytree(BUNDLE, dst)
    return dst


def _copy_confirmation(tmp_path: Path) -> Path:
    dst = tmp_path / "confirmation"
    shutil.copytree(CONFIRMATION, dst)
    return dst


def _system_exit_message(fn) -> str:
    with pytest.raises(SystemExit) as exc:
        fn()
    return str(exc.value)


def test_design_sidecar_and_frozen_input_hashes():
    design = STAGE.design_digest()
    assert design["sha256"] == _sha(STAGE.DESIGN_PATH)
    assert design["sidecar_sha256"] == _sha(STAGE.DESIGN_SIDECAR)
    assert design["sha256"] != ""
    verified = STAGE.verify_frozen_inputs()
    assert verified["config"]["sha256"] == STAGE.FROZEN_CONFIG_SHA
    assert verified["origins"]["sha256"] == STAGE.FROZEN_ORIGINS_SHA
    assert verified["origins"]["rows"] == 24
    assert verified["origins"]["origins"][0] == "2023-01-01"
    assert verified["origins"]["origins"][-1] == "2024-12-01"
    assert len(verified["high_weight_stocks"]) == 12
    assert verified["inputs"]["pair_0_csv"]["sha256"] == (
        "ed0dea5dc1e8e026701c9968c781f5c9ad4b815fd4c990b99547e42d0ea7faa9"
    )
    assert verified["inputs"]["pair_1_csv"]["sha256"] == (
        "dccaf14548b29806871937848400b662fd589c483bf6fc543ee635f0871e4fcf"
    )
    assert verified["inputs"]["cells_csv"]["sha256"] == STAGE.FROZEN_CELLS_SHA
    assert verified["inputs"]["confirmation_manifest_json"]["sha256"] == (
        STAGE.FROZEN_CONFIRMATION_MANIFEST_SHA
    )


def test_committed_pair_rates_and_accounting_match_sealed_json():
    context = STAGE._load_all_inputs()
    tables = STAGE._compute_tables(context)
    summary = tables["summary_by_pair"]
    expected = {
        "pair_0": (
            "seasonal_reg_on",
            "no_transfer",
            "paired_confirmation.json",
            0.08957184134489099,
        ),
        "pair_1": (
            "transfer_only",
            "target_only",
            "paired_confirmation__transfer_only__target_only.json",
            0.7939760091060327,
        ),
    }
    assert len(summary) == 2
    for pair_id, (tc, cc, json_name, expected_rate) in expected.items():
        row = summary[summary["pair_id"] == pair_id].iloc[0]
        assert row["transfer_config"] == tc
        assert row["comparator_config"] == cc
        assert int(row["n_units"]) == 11421
        assert int(row["n_series"]) == 498
        assert int(row["n_origins"]) == 24
        assert int(row["n_origin_blocks"]) == 4
        assert int(row["n_ties"]) == 0
        assert int(row["n_negative_transfer"]) + int(row["n_transfer_better"]) == 11421
        assert (
            int(row["n_negative_transfer"])
            + int(row["n_transfer_better"])
            + int(row["n_ties"])
            == int(row["n_units"])
        )
        assert abs(float(row["negative_transfer_rate"]) - expected_rate) <= 1e-12
        assert bool(row["accounting_pass"]) is True
        payload = json.loads((CONFIRMATION / json_name).read_text(encoding="utf-8"))
        assert int(payload["n_paired_units"]) == 11421
        assert abs(
            float(row["negative_transfer_rate"])
            - float(payload["negative_transfer_rate"])
        ) <= 1e-12
        assert abs(
            float(row["prop_transfer_better"])
            - float(payload["prop_units_transfer_better"])
        ) <= 1e-12
        assert abs(
            float(row["diff_median"]) - float(payload["median_paired_diff"])
        ) <= 1e-12
        # Only the four join cross-checks are compared; bootstrap fields are not.
        assert int(row["n_paired_units_abs_diff"]) == 0
        assert float(row["negative_transfer_rate_abs_diff"]) <= 1e-12
    accounting = tables["accounting"]
    assert len(accounting) == 2
    assert (accounting["rows_input"] == 11421).all()
    assert (accounting["units_kept"] == 11421).all()
    assert (accounting["units_excluded"] == 0).all()
    assert (accounting["units_dropped"] == 0).all()
    assert (accounting["cells_join_mismatches"] == 0).all()
    assert (accounting["context_rows_present"] == 0).all()
    assert (accounting["duplicate_key_rows"] == 0).all()
    assert (accounting["missing_value_rows"] == 0).all()
    assert (accounting["keys_identical_across_pairs"]).all()
    assert bool(accounting["accounting_pass"].all()) is True
    assert (accounting["max_abs_diff_identity"] <= 1e-12).all()
    failures = tables["failures"]
    assert failures.empty
    assert list(failures.columns) == STAGE.FAILURES_COLUMNS


def test_negative_transfer_and_tie_sign_matches_common_helper():
    # Synthetic 2-config unit table with one positive, one negative and one
    # exact-zero diff; common.paired_transfer_comparison:696 is the reference.
    rows = []
    specs = [
        ("A", "2023-01-01", 2.0, 1.0),  # diff +1 -> negative transfer
        ("B", "2023-01-01", 1.0, 2.0),  # diff -1 -> transfer better
        ("C", "2023-01-02", 1.5, 1.5),  # diff 0  -> tie, neither
        ("D", "2023-07-01", 3.0, 2.0),  # diff +1 -> negative transfer
    ]
    for series, origin, transfer, comparator in specs:
        for config, rel_mae in (("t", transfer), ("c", comparator)):
            rows.append(
                {
                    "series": series,
                    "origin": origin,
                    "config": config,
                    "rel_mae": rel_mae,
                    "stage": "confirmation",
                }
            )
    unit_df = pd.DataFrame(rows)
    _joined, summary = common.paired_transfer_comparison(
        unit_df, "t", "c", stage_filter="confirmation", n_iter=1, seed=0
    )
    mine = pd.DataFrame(
        [
            {
                "series": s,
                "origin": o,
                "transfer_rel_mae": t,
                "comparator_rel_mae": c,
                "diff_rel_mae": t - c,
                "origin_block": "2023-H1" if o < "2023-07-01" else "2023-H2",
            }
            for s, o, t, c in specs
        ]
    )
    stats = STAGE._stats(mine)
    assert summary["negative_transfer_rate"] == pytest.approx(
        stats["negative_transfer_rate"], abs=1e-12
    )
    assert summary["prop_units_transfer_better"] == pytest.approx(
        stats["prop_transfer_better"], abs=1e-12
    )
    assert stats["n_negative_transfer"] == 2
    assert stats["n_transfer_better"] == 1
    assert stats["n_ties"] == 1
    assert stats["negative_transfer_rate"] == pytest.approx(0.5)
    assert stats["prop_transfer_better"] == pytest.approx(0.25)
    assert stats["prop_tie"] == pytest.approx(0.25)
    assert (
        stats["negative_transfer_rate"]
        + stats["prop_transfer_better"]
        + stats["prop_tie"]
        == pytest.approx(1.0)
    )


def test_high_weight_membership_and_missing_ticker_accounting():
    tables = STAGE.build_tables()
    subgroup = tables["subgroup_summary"]
    assert set(subgroup["subgroup"]) == {"high_weight", "other"}
    hw = subgroup[subgroup["subgroup"] == "high_weight"]
    other = subgroup[subgroup["subgroup"] == "other"]
    assert len(hw) == 2 and len(other) == 2
    assert (hw["n_units"] == 288).all()
    assert (hw["n_series"] == 12).all()
    assert (other["n_units"] == 11133).all()
    assert (other["n_series"] == 486).all()
    for _, row in subgroup.iterrows():
        assert int(row["pair_n_high_weight_frozen"]) == 12
        assert (
            int(row["pair_n_high_weight_present_distinct"])
            + int(row["pair_n_high_weight_absent_distinct"])
            == 12
        )
    availability = tables["high_weight_availability"]
    assert len(availability) == 48
    assert (availability["n_high_weight_frozen"] == 12).all()
    for _, row in availability.iterrows():
        present = [x for x in str(row["present_tickers"]).split(";") if x]
        missing = [x for x in str(row["missing_tickers"]).split(";") if x]
        assert sorted(present + missing) == sorted(STAGE.HIGH_WEIGHT_TICKERS)
        assert sorted(present) == present
        assert sorted(missing) == missing
        assert int(row["n_high_weight_present"]) == len(present)
        assert int(row["n_high_weight_missing"]) == len(missing)
    # Missing ticker is recorded, not silently dropped.
    presence = STAGE.high_weight_presence(
        ["AAPL", "MSFT"], STAGE.HIGH_WEIGHT_TICKERS
    )
    assert presence["n_high_weight_frozen"] == 12
    assert presence["n_high_weight_present"] == 2
    assert presence["n_high_weight_missing"] == 10
    assert "AAPL" in presence["present_tickers"].split(";")
    assert "XOM" in presence["missing_tickers"].split(";")
    assert "AAPL" not in presence["missing_tickers"].split(";")
    for pair_id in ("pair_0", "pair_1"):
        row = subgroup[
            (subgroup["pair_id"] == pair_id)
            & (subgroup["subgroup"] == "high_weight")
        ].iloc[0]
        expected_slots = int(
            availability[availability["pair_id"] == pair_id][
                "n_high_weight_missing"
            ].sum()
        )
        assert int(row["pair_n_high_weight_missing_slots"]) == expected_slots


def test_regime_partition_sums_and_coverage_stratum():
    context = STAGE._load_all_inputs()
    tables = STAGE._compute_tables(context)
    cells = context["cells"]
    assert cells["coverage_median"] == 476.0
    assert cells["coverage_stratum_origin_counts"] == {
        "below_median": 11,
        "at_or_above_median": 13,
    }
    assert set(cells["coverage_stratum_by_origin"].values()) == {
        "below_median",
        "at_or_above_median",
    }
    summary = tables["summary_by_pair"]
    regime = tables["regime_summary"]
    per_origin = tables["per_origin_summary"]
    pair_origins = summary[["pair_id"]].copy()
    for pair_id in pair_origins["pair_id"]:
        srow = summary[summary["pair_id"] == pair_id].iloc[0]
        assert int(srow["n_units"]) == 11421
        for dimension, levels in (
            ("origin_block", STAGE.ORIGIN_BLOCK_LEVELS),
            ("coverage_stratum", STAGE.COVERAGE_LEVELS),
            ("high_weight_subgroup", STAGE.HIGH_WEIGHT_LEVELS),
        ):
            sub = regime[
                (regime["pair_id"] == pair_id)
                & (regime["dimension"] == dimension)
            ]
            assert list(sub["level"]) == levels
            assert int(sub["n_units"].sum()) == 11421
            assert int(sub["n_negative_transfer"].sum()) == int(
                srow["n_negative_transfer"]
            )
            assert int(sub["n_transfer_better"].sum()) == int(
                srow["n_transfer_better"]
            )
            assert int(sub["n_ties"].sum()) == int(srow["n_ties"])
        por = per_origin[per_origin["pair_id"] == pair_id]
        assert len(por) == 24
        assert int(por["n_units"].sum()) == 11421
    for table_name, frame in (
        ("summary", summary),
        ("regime", regime),
        ("per_origin", per_origin),
        ("subgroup", tables["subgroup_summary"]),
    ):
        assert (
            frame["n_negative_transfer"]
            + frame["n_transfer_better"]
            + frame["n_ties"]
            == frame["n_units"]
        ).all(), table_name
        assert (frame["n_units"] > 0).all(), table_name


def test_plan_deterministic_and_computes_no_regime_results(tmp_path):
    r1 = STAGE.write_plan(tmp_path / "plan1")
    r2 = STAGE.write_plan(tmp_path / "plan2")
    p1 = tmp_path / "plan1"
    p2 = tmp_path / "plan2"
    assert sorted(p.name for p in p1.iterdir()) == [
        "plan.json",
        "plan_manifest.json",
    ]
    assert (p1 / "plan.json").read_bytes() == (p2 / "plan.json").read_bytes()
    assert (p1 / "plan_manifest.json").read_bytes() == (
        p2 / "plan_manifest.json"
    ).read_bytes()
    assert r1["plan_sha256"] == r2["plan_sha256"] == _sha(p1 / "plan.json")
    plan = json.loads((p1 / "plan.json").read_text(encoding="utf-8"))
    assert plan["task_id"] == "T-032"
    assert plan["stage"] == "negative_transfer"
    assert len(plan["pairs"]) == 2
    assert [p["pair_id"] for p in plan["pairs"]] == ["pair_0", "pair_1"]
    assert [p["transfer_config"] for p in plan["pairs"]] == [
        "seasonal_reg_on",
        "transfer_only",
    ]
    assert [p["comparator_config"] for p in plan["pairs"]] == [
        "no_transfer",
        "target_only",
    ]
    assert [d["dimension"] for d in plan["regime_dimensions"]] == STAGE.DIMENSION_ORDER
    assert plan["regime_dimensions"][0]["levels"] == STAGE.ORIGIN_BLOCK_LEVELS
    assert plan["regime_dimensions"][1]["levels"] == STAGE.COVERAGE_LEVELS
    assert plan["regime_dimensions"][2]["levels"] == STAGE.HIGH_WEIGHT_LEVELS
    assert plan["no_regime_results_computed"] is True
    assert plan["expected_tables"]["summary_by_pair.csv"]["rows"] == 2
    assert plan["expected_tables"]["regime_summary.csv"]["rows"] == 16
    assert plan["expected_tables"]["per_origin_summary.csv"]["rows"] == 48
    assert plan["expected_tables"]["subgroup_summary.csv"]["rows"] == 4
    assert plan["expected_tables"]["high_weight_availability.csv"]["rows"] == 48
    assert plan["expected_tables"]["accounting.csv"]["rows"] == 2
    assert plan["expected_tables"]["failures.csv"]["rows"] == 0
    assert plan["expected_counts"]["rows_per_pair"] == 11421
    assert plan["expected_counts"]["series"] == 498
    assert plan["expected_counts"]["origins"] == 24
    assert plan["expected_counts"]["origin_blocks"] == 4
    assert plan["inputs"]["pair_0_csv"]["sha256"] == STAGE.FROZEN_PAIRS[0]["csv_sha256"]
    manifest = json.loads(
        (p1 / "plan_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["plan_sha256"] == _sha(p1 / "plan.json")
    assert manifest["plan_digest"] == STAGE._digest_json(plan)
    assert manifest["code"]["config_sha256_expected"] == STAGE.FROZEN_CONFIG_SHA


def test_build_deterministic_byte_identical_check_green_and_no_results_tree(tmp_path):
    results_tree = REPO_ROOT / "fixed_case_studies" / "stocks" / "results"
    before = (
        sorted(p.as_posix() for p in results_tree.rglob("*"))
        if results_tree.exists()
        else None
    )
    out1 = tmp_path / "b1"
    out2 = tmp_path / "b2"
    STAGE.collect(out1, command=DEFAULT_COMMAND)
    STAGE.collect(out2, command=DEFAULT_COMMAND)
    files1 = sorted(p.name for p in out1.iterdir())
    files2 = sorted(p.name for p in out2.iterdir())
    expected_files = sorted(
        [
            "DESIGN.md",
            "DESIGN.sha256",
            "README.md",
            "MANIFEST.json",
            "SHA256SUMS",
            "summary_by_pair.csv",
            "regime_summary.csv",
            "per_origin_summary.csv",
            "subgroup_summary.csv",
            "high_weight_availability.csv",
            "accounting.csv",
            "failures.csv",
        ]
    )
    assert files1 == expected_files
    assert files2 == expected_files
    for name in files1:
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes(), name
    result = STAGE.check(out1)
    assert result["ok"] is True
    assert result["tables"] == {
        "summary_by_pair": 2,
        "regime_summary": 16,
        "per_origin_summary": 48,
        "subgroup_summary": 4,
        "high_weight_availability": 48,
        "accounting": 2,
        "failures": 0,
    }
    failures = pd.read_csv(out1 / "failures.csv")
    assert failures.empty
    assert list(failures.columns) == STAGE.FAILURES_COLUMNS
    # No raw paired CSV/payload and no results-tree write.
    assert not (out1 / "paired_confirmation.csv").exists()
    after = (
        sorted(p.as_posix() for p in results_tree.rglob("*"))
        if results_tree.exists()
        else None
    )
    assert before == after


def test_committed_bundle_check_green_and_readme_manifest_citations():
    assert BUNDLE.is_dir()
    result = STAGE.check(BUNDLE)
    assert result["ok"] is True
    assert result["tables"]["summary_by_pair"] == 2
    manifest_sha = _sha(BUNDLE / "MANIFEST.json")
    readme = (BUNDLE / "README.md").read_text(encoding="utf-8")
    assert f"MANIFEST.json sha256: `{manifest_sha}`" in readme
    assert "Post-hoc descriptive analysis" in readme
    assert "No new fit" in readme
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["regime_definitions"] == STAGE.REGIME_DEFINITIONS
    assert manifest["non_claims"] == STAGE.NON_CLAIMS
    assert manifest["labels"] == STAGE.LABELS
    assert manifest["seeds"] == STAGE.SEEDS_METADATA
    assert manifest["seeds"]["used"] is False
    assert manifest["seeds"]["base_seed"] is None
    assert manifest["seeds"]["note"]
    assert manifest["failures"]["rows"] == 0
    assert set(manifest["files"]) == {
        "DESIGN.md",
        "DESIGN.sha256",
        "summary_by_pair.csv",
        "regime_summary.csv",
        "per_origin_summary.csv",
        "subgroup_summary.csv",
        "high_weight_availability.csv",
        "accounting.csv",
        "failures.csv",
    }


def test_check_rejects_tampered_table_row_and_missing_extra_rows(tmp_path):
    # Tampered cell: names the row key and column.
    bundle = _copy_bundle(tmp_path / "tampered_cell")
    path = bundle / "regime_summary.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    row_index = int(frame.index[0])
    original = frame.loc[row_index, "n_units"]
    frame.loc[row_index, "n_units"] = str(int(original) + 1)
    frame.to_csv(path, index=False, lineterminator="\n")
    message = _system_exit_message(lambda: STAGE.check(bundle))
    assert "regime_summary.csv" in message
    assert "pair_0/origin_block/2023-H1" in message
    assert "n_units" in message

    # Missing row: names the missing row key.
    bundle2 = _copy_bundle(tmp_path / "missing_row")
    path2 = bundle2 / "per_origin_summary.csv"
    frame2 = pd.read_csv(path2, dtype=str, keep_default_na=False)
    frame2.iloc[1:].to_csv(path2, index=False, lineterminator="\n")
    message2 = _system_exit_message(lambda: STAGE.check(bundle2))
    assert "per_origin_summary.csv" in message2
    assert "pair_0/2023-01-01" in message2

    # Extra row: names the extra row key.
    bundle3 = _copy_bundle(tmp_path / "extra_row")
    path3 = bundle3 / "per_origin_summary.csv"
    frame3 = pd.read_csv(path3, dtype=str, keep_default_na=False)
    extra = frame3.iloc[[0]].copy()
    extra["origin"] = "2099-01-01"
    frame3 = pd.concat([frame3, extra], ignore_index=True)
    frame3.to_csv(path3, index=False, lineterminator="\n")
    message3 = _system_exit_message(lambda: STAGE.check(bundle3))
    assert "per_origin_summary.csv" in message3
    assert "pair_0/2099-01-01" in message3


def test_check_rejects_input_digest_missing_input_and_missing_cells_row(
    tmp_path, monkeypatch
):
    # Tampered input digest names the input file.
    conf = _copy_confirmation(tmp_path / "conf_bad_hash")
    csv_path = conf / "paired_confirmation.csv"
    text = csv_path.read_text(encoding="utf-8")
    csv_path.write_text(text.replace("A,2023-01-01", "Z,2023-01-01", 1), encoding="utf-8")
    message = _system_exit_message(
        lambda: STAGE.verify_frozen_inputs(confirmation_dir=conf)
    )
    assert "paired_confirmation.csv" in message
    assert "digest mismatch" in message

    # Missing input names the missing file.
    conf2 = _copy_confirmation(tmp_path / "conf_missing")
    (conf2 / "cells.csv").unlink()
    message2 = _system_exit_message(
        lambda: STAGE.verify_frozen_inputs(confirmation_dir=conf2)
    )
    assert "cells.csv" in message2
    assert "missing frozen input" in message2

    # Missing origin cell in cells.csv names the missing origin/structure.
    conf3 = _copy_confirmation(tmp_path / "conf_missing_cell")
    cells_path = conf3 / "cells.csv"
    cells = pd.read_csv(cells_path, dtype=str)
    cells[cells["origin"] != "2024-12-01"].to_csv(cells_path, index=False, lineterminator="\n")
    monkeypatch.setattr(STAGE, "FROZEN_CELLS_SHA", _sha(cells_path))
    message3 = _system_exit_message(
        lambda: STAGE._load_all_inputs(confirmation_dir=conf3)
    )
    assert "cells.csv" in message3
    assert "2024-12-01" in message3


def test_check_rejects_manifest_definition_pair_and_design_tamper(tmp_path):
    # Forbidden/renamed regime dimension in MANIFEST names the cell.
    bundle = _copy_bundle(tmp_path / "bad_definition")
    manifest_path = bundle / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["regime_definitions"][0]["dimension"] = "best_outcome_regime"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    message = _system_exit_message(lambda: STAGE.check(bundle))
    assert "best_outcome_regime" in message
    assert "dimension" in message

    # Pair/config rename in MANIFEST names the pair cell.
    bundle2 = _copy_bundle(tmp_path / "bad_pair")
    manifest_path2 = bundle2 / "MANIFEST.json"
    manifest2 = json.loads(manifest_path2.read_text(encoding="utf-8"))
    manifest2["pairs"][0]["transfer_config"] = "renamed_transfer"
    manifest_path2.write_text(json.dumps(manifest2, indent=2, sort_keys=True) + "\n")
    message2 = _system_exit_message(lambda: STAGE.check(bundle2))
    assert "pair_0" in message2
    assert "transfer_config" in message2

    # Stale DESIGN.md without sidecar update names DESIGN.md.
    bundle3 = _copy_bundle(tmp_path / "bad_design")
    with open(bundle3 / "DESIGN.md", "a", encoding="utf-8") as fh:
        fh.write("\n")
    message3 = _system_exit_message(lambda: STAGE.check(bundle3))
    assert "DESIGN.md" in message3
    assert "sha256 mismatch" in message3

    # Tampered DESIGN.sha256 names the sidecar.
    bundle4 = _copy_bundle(tmp_path / "bad_design_sidecar")
    sidecar = bundle4 / "DESIGN.sha256"
    sidecar.write_text("0" * 64 + "  DESIGN.md\n", encoding="utf-8")
    message4 = _system_exit_message(lambda: STAGE.check(bundle4))
    assert "DESIGN" in message4
    assert "sha256 mismatch" in message4

    # MANIFEST design.sha256 tamper names the manifest design cell.
    bundle5 = _copy_bundle(tmp_path / "bad_manifest_design_sha")
    manifest_path5 = bundle5 / "MANIFEST.json"
    manifest5 = json.loads(manifest_path5.read_text(encoding="utf-8"))
    manifest5["design"]["sha256"] = "0" * 64
    manifest_path5.write_text(json.dumps(manifest5, indent=2, sort_keys=True) + "\n")
    message5 = _system_exit_message(lambda: STAGE.check(bundle5))
    assert "MANIFEST design.sha256 mismatch" in message5

    # MANIFEST table digest tamper names the table digest cell.
    bundle6 = _copy_bundle(tmp_path / "bad_manifest_table_sha")
    manifest_path6 = bundle6 / "MANIFEST.json"
    manifest6 = json.loads(manifest_path6.read_text(encoding="utf-8"))
    manifest6["tables"]["summary_by_pair.csv"]["sha256"] = "0" * 64
    manifest_path6.write_text(json.dumps(manifest6, indent=2, sort_keys=True) + "\n")
    message6 = _system_exit_message(lambda: STAGE.check(bundle6))
    assert "MANIFEST.tables.summary_by_pair.csv.sha256 mismatch" in message6

    # MANIFEST high_weight_accounting / inputs.cells metadata tamper names cells.
    bundle7 = _copy_bundle(tmp_path / "bad_manifest_metadata")
    manifest_path7 = bundle7 / "MANIFEST.json"
    manifest7 = json.loads(manifest_path7.read_text(encoding="utf-8"))
    manifest7["high_weight_accounting"]["pair_0"]["missing_slots"] = 12345
    manifest_path7.write_text(json.dumps(manifest7, indent=2, sort_keys=True) + "\n")
    message7 = _system_exit_message(lambda: STAGE.check(bundle7))
    assert "MANIFEST high_weight_accounting mismatch" in message7

    bundle8 = _copy_bundle(tmp_path / "bad_manifest_cells_meta")
    manifest_path8 = bundle8 / "MANIFEST.json"
    manifest8 = json.loads(manifest_path8.read_text(encoding="utf-8"))
    manifest8["inputs"]["cells"]["n_units_by_origin"]["2023-01-01"] = 999
    manifest_path8.write_text(json.dumps(manifest8, indent=2, sort_keys=True) + "\n")
    message8 = _system_exit_message(lambda: STAGE.check(bundle8))
    assert "MANIFEST inputs.cells.n_units_by_origin mismatch" in message8


def test_manifest_seeds_metadata_truthful():
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text(encoding="utf-8"))
    seeds = manifest["seeds"]
    assert seeds == STAGE.SEEDS_METADATA
    assert seeds["used"] is False
    assert seeds["base_seed"] is None
    note = seeds["note"].lower()
    assert "no model fit" in note
    assert "sampler" in note
    assert "random number" in note
    assert "not consumed" in note


def test_manifest_seeds_tamper_rejected_and_named(tmp_path):
    # Claiming seeds were used when none were must fail naming the seeds cell.
    bundle = _copy_bundle(tmp_path / "bad_seeds_used")
    manifest_path = bundle / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["seeds"]["used"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    message = _system_exit_message(lambda: STAGE.check(bundle))
    assert "MANIFEST seeds cell mismatch" in message
    assert "used" in message

    # A missing seeds key must fail naming the seeds cell, not silently pass.
    bundle2 = _copy_bundle(tmp_path / "missing_seeds")
    manifest_path2 = bundle2 / "MANIFEST.json"
    manifest2 = json.loads(manifest_path2.read_text(encoding="utf-8"))
    del manifest2["seeds"]
    manifest_path2.write_text(json.dumps(manifest2, indent=2, sort_keys=True) + "\n")
    message2 = _system_exit_message(lambda: STAGE.check(bundle2))
    assert "MANIFEST seeds cell mismatch" in message2


@pytest.mark.parametrize(
    "argv",
    [
        ["--plan", "--max-stocks", "5"],
        ["--plan", "--horizon-days", "30"],
        ["--plan", "--select", "seasonal_reg_on"],
        ["--plan", "--rank"],
        ["--plan", "--rescore"],
    ],
)
def test_no_selection_or_override_flags(argv):
    with pytest.raises(SystemExit):
        STAGE.parse_args(argv)
