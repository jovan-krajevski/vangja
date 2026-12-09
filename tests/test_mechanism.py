"""Tests for the synthetic mechanism study (T-016 / B-08).

These pin the anti-gaming core: the protocol freeze, the deterministic DGP and
its committed series hashes, the metric identities and epsilon boundary, the
resume contract, the paired invariance, the report's recomputation, and the
one-entry-point/profile fences.  No real dataset is read.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies import run_pipeline  # noqa: E402
from fixed_case_studies.mechanism import generate, report, runner  # noqa: E402
from fixed_case_studies.mechanism.generate import ProtocolHashError  # noqa: E402

PROTOCOL = generate.verify_protocol()


# ---------------------------------------------------------------------------
# Helpers: synthetic cells and a synthetic run
# ---------------------------------------------------------------------------


def _cell_payload(cell: dict, rel_mae: float, status: str = "finished") -> dict:
    scenario = generate.scenario_by_id(PROTOCOL, cell["scenario_id"])
    train, test, full, _ = generate.target_frames(PROTOCOL, scenario, int(cell["draw"]))
    source, _ = generate.source_frame(PROTOCOL, scenario.source_days, int(cell["draw"]))
    mae = 0.5 * float(rel_mae) if status == "finished" else None
    return {
        "schema": runner.CELL_SCHEMA,
        "cell_id": cell["cell_id"],
        "profile": cell["profile"],
        "scenario_id": scenario.scenario_id,
        "match": scenario.match,
        "target_history": scenario.target_history,
        "target_history_days": scenario.target_history_days,
        "horizon": scenario.horizon,
        "horizon_days": scenario.horizon_days,
        "context_certainty": scenario.context_certainty,
        "source_days": scenario.source_days,
        "draw": int(cell["draw"]),
        "arm": cell["arm"],
        "status": status,
        "attempts": 1,
        "created_at": "2026-12-08T00:00:00",
        "seeds": {
            "source_dgp": generate.source_dgp_seed(PROTOCOL, scenario.source_days, int(cell["draw"])),
            "source_fit": generate.source_fit_seed(PROTOCOL, scenario.source_days, int(cell["draw"])),
            "target_dgp": generate.target_dgp_seed(PROTOCOL, scenario, int(cell["draw"])),
            "target_fit": generate.target_fit_seed(PROTOCOL, scenario, int(cell["draw"])),
        },
        "series": {
            "source_sha256": generate.frame_sha256(source),
            "target_full_sha256": generate.frame_sha256(full),
            "target_train_sha256": generate.frame_sha256(train),
            "target_test_sha256": generate.frame_sha256(test),
        },
        "metrics": {
            "rel_mae": (None if status != "finished" else float(rel_mae)),
            "mae": mae,
            "mae_persistence": 0.5,
            "mae_original": None if mae is None else mae,
            "mae_persistence_original": None if mae is None else 0.5,
            "n_train": scenario.target_history_days,
            "n_test": scenario.horizon_days,
            "excluded": status == "excluded",
            "exclusion_reason": (
                "persistence_mae_scaled < 1e-3" if status == "excluded" else None
            ),
        },
        "source": {"mode": "frame", "key": None, "fitted_this_call": False},
        "fit_info": {},
        "map": {},
        "durations": {},
        "error": "SyntheticFailure" if status == "failed" else None,
        "message": "synthetic failure" if status == "failed" else None,
        "traceback": None,
    }


def _write_synthetic_run(
    tmp_path: Path,
    profile: str = "smoke",
    *,
    statuses: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    """Write a complete synthetic results tree and return (results, summary)."""
    proto = PROTOCOL
    results = tmp_path / "results"
    cells_dir = results / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    grid = generate.grid_cells(proto, profile)
    statuses = statuses or {}
    rel = {
        "target_only": 0.5,
        "pooled_context": 0.4,
        "trend_transfer": 0.3,
        "seasonal_transfer": 0.5,
        "both_transfer": 0.2,
    }
    for cell in grid:
        status = statuses.get(cell["arm"], "finished")
        payload = _cell_payload(cell, rel[cell["arm"]], status=status)
        (cells_dir / f"{cell['cell_id']}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True)
        )
    manifest = {
        "schema": runner.RUN_SCHEMA,
        "task_id": "T-016",
        "study": "mechanism",
        "run_id": "synthetic-run",
        "profile": profile,
        "command": "uv run python fixed_case_studies/run_pipeline.py --study mechanism --profile smoke --run-id synthetic-run",
        "resume_command": "uv run python fixed_case_studies/run_pipeline.py --study mechanism --profile smoke --run-id synthetic-run",
        "started_at": "2026-12-08T00:00:00",
        "finished_at": "2026-12-08T00:01:00",
        "commit": "synthetic-commit",
        "environment": {"pymc": "test", "numpy": "test"},
        "protocol_sha256": generate.protocol_sha256(),
        "grid_sha256": generate.grid_sha256(proto, profile),
        "series_hashes_sha256": None,
        "seeds": {"base": int(proto["seeds"]["base"]), "draw_seeds": [], "rule": "test"},
        "grid": {"cells_total": len(grid)},
        "counts": {
            "cells_total": len(grid),
            "cells_finished": len(grid),
            "cells_excluded": 0,
            "cells_failed": 0,
            "target_fits_run": len(grid),
            "source_fits_run": 0,
            "failures": 0,
        },
        "timings": {},
        "outputs": {},
        "data_hash_note": proto["dgp"]["canonical_hash"]["data_hash_note"],
    }
    (results / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    return results, tmp_path / "summary"


# ---------------------------------------------------------------------------
# (a) DGP determinism and the committed series hashes
# ---------------------------------------------------------------------------


def test_protocol_hash_verifies():
    loaded = generate.verify_protocol()
    assert loaded["task_id"] == "T-016"
    assert generate.protocol_sha256() == generate.PROTOCOL_HASH_PATH.read_text().split()[0]


def test_dgp_is_deterministic_and_geometry_is_paired():
    scenario = generate.scenario_list(PROTOCOL)[0]
    src_a, _ = generate.source_frame(PROTOCOL, scenario.source_days, 1)
    src_b, _ = generate.source_frame(PROTOCOL, scenario.source_days, 1)
    assert generate.frame_sha256(src_a) == generate.frame_sha256(src_b)

    train, test, full, _ = generate.target_frames(PROTOCOL, scenario, 1)
    train2, test2, full2, _ = generate.target_frames(PROTOCOL, scenario, 1)
    assert generate.frame_sha256(full) == generate.frame_sha256(full2)
    assert generate.frame_sha256(train) == generate.frame_sha256(train2)
    assert generate.frame_sha256(test) == generate.frame_sha256(test2)

    # The target history is the tail of the context window; the test starts
    # the day after the origin, which is what predict(horizon=H) covers.
    assert train["ds"].max() == src_a["ds"].max()
    assert test["ds"].min() == train["ds"].max() + pd.Timedelta(days=1)
    assert len(test) == scenario.horizon_days

    # The target frame is generated from (scenario, draw) only, so every arm
    # of a cell group sees the identical target series.
    hashes = {
        generate.target_series_hash(PROTOCOL, scenario, 1)[0]
        for _ in generate.arms(PROTOCOL)
    }
    assert len(hashes) == 1
    # Different draws are different realisations.
    assert generate.target_series_hash(PROTOCOL, scenario, 1)[0] != generate.target_series_hash(
        PROTOCOL, scenario, 2
    )[0]


def test_committed_series_hashes_reproduce_from_protocol_with_zero_mismatches():
    frozen = pd.read_csv(generate.SERIES_HASHES_PATH)
    recomputed = pd.DataFrame(generate.series_hash_rows(PROTOCOL, "full"))
    assert len(frozen) == 170
    assert len(recomputed) == 170
    assert list(frozen["series_sha256"]) == list(recomputed["series_sha256"])
    mismatches = int((frozen["series_sha256"] != recomputed["series_sha256"]).sum())
    assert mismatches == 0


def test_grid_size_and_smoke_grid():
    full = generate.grid_cells(PROTOCOL, "full")
    smoke = generate.grid_cells(PROTOCOL, "smoke")
    assert len(full) == PROTOCOL["grid"]["grid_size"] == 800
    assert len(smoke) == 5
    assert len({c["cell_id"] for c in full}) == 800
    assert {c["arm"] for c in smoke} == set(generate.arms(PROTOCOL))
    assert {c["draw"] for c in smoke} == {1}


# ---------------------------------------------------------------------------
# (b) protocol-hash hard-fail on a one-byte edit
# ---------------------------------------------------------------------------


def test_protocol_hash_one_byte_edit_hard_fails(tmp_path):
    protocol = tmp_path / "protocol.json"
    hash_file = tmp_path / "PROTOCOL.sha256"
    protocol.write_bytes(generate.PROTOCOL_PATH.read_bytes())
    hash_file.write_text(generate.PROTOCOL_HASH_PATH.read_text())
    assert generate.verify_protocol(protocol, hash_file)["task_id"] == "T-016"

    data = protocol.read_bytes()
    original = b'"aligned"'
    assert original in data
    protocol.write_bytes(data.replace(original, b'"alignee"', 1))
    with pytest.raises(ProtocolHashError) as excinfo:
        generate.verify_protocol(protocol, hash_file)
    assert "MECHANISM_PROTOCOL_HASH_MISMATCH" in str(excinfo.value)


def test_runner_main_exits_nonzero_on_hash_error(monkeypatch, capsys):
    def boom():
        raise ProtocolHashError("MECHANISM_PROTOCOL_HASH_MISMATCH: test")

    monkeypatch.setattr(runner, "verify_protocol", boom)
    code = runner.main(["--profile", "smoke", "--stage", "run"])
    assert code == 2
    assert "MECHANISM_PROTOCOL_HASH_MISMATCH" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# (c) resume skips a completed cell and does not duplicate rows
# ---------------------------------------------------------------------------


def test_resume_skips_completed_cells_and_does_not_duplicate_rows(monkeypatch, tmp_path):
    proto = PROTOCOL
    results, _ = _write_synthetic_run(tmp_path, "smoke")
    cells = {c["cell_id"]: results / "cells" / f"{c['cell_id']}.json" for c in generate.grid_cells(proto, "smoke")}
    first_id = sorted(cells)[0]
    before = (cells[first_id].read_bytes(), cells[first_id].stat().st_mtime_ns)

    monkeypatch.setattr(runner, "results_dir", lambda profile: results)

    def must_not_fit(*args, **kwargs):
        raise AssertionError("a completed cell was refitted on resume")

    monkeypatch.setattr(runner, "run_cell", must_not_fit)
    assert runner.run_stage(proto, "smoke", "resume-test") == 0

    after = (cells[first_id].read_bytes(), cells[first_id].stat().st_mtime_ns)
    assert before == after, "a completed cell artifact was rewritten on resume"

    tables = report.tidy_tables(proto, "smoke", results)
    assert len(tables["per_unit"]) == 5
    assert not tables["per_unit"].duplicated(subset=["cell_id"]).any()
    assert tables["census"]["accounted"] == 5
    manifest = json.loads((results / "run_manifest.json").read_text())
    assert manifest["counts"]["cells_skipped_this_call"] == 5
    assert manifest["counts"]["target_fits_run"] == 0


# ---------------------------------------------------------------------------
# (e) metric identities and the exact epsilon boundary
# ---------------------------------------------------------------------------


class _FakeModel:
    groups_ = {0: "series"}
    y_scale_params = {"scaler": "maxabs", "y_min": 0.0, "y_max": 1.0}

    def __init__(self, train: pd.DataFrame):
        self.data = train.copy()

    def __getattr__(self, name):  # pragma: no cover - defensive
        raise AttributeError(name)


def _metric_case(train_y, test_y, yhat, epsilon=1e-3):
    dates = pd.date_range("2020-01-01", periods=len(train_y) + len(test_y), freq="D")
    train = pd.DataFrame({"ds": dates[: len(train_y)], "y": train_y})
    test = pd.DataFrame({"ds": dates[len(train_y):], "y": test_y})
    future = pd.DataFrame({"ds": test["ds"], "yhat_0": yhat})
    model = _FakeModel(train)
    return runner.target_unit_metrics(model, train, test, future, epsilon)


def test_metric_identities_and_epsilon_boundary():
    train_y = [0.1, 0.2, 0.3, 0.4]
    test_y = [0.5, 0.6]
    truth = _metric_case(train_y, test_y, test_y)
    assert truth["rel_mae"] == pytest.approx(0.0, abs=1e-15)
    assert truth["excluded"] is False

    persistence = _metric_case(train_y, test_y, [0.4, 0.4])
    assert persistence["rel_mae"] == pytest.approx(1.0)
    assert persistence["mae_persistence"] == pytest.approx(0.15)

    # Persistence MAE exactly at the boundary is included (strictly below is not).
    boundary = _metric_case([0.0] * 4, [0.001, 0.001], [0.0, 0.0])
    assert boundary["mae_persistence"] == pytest.approx(1e-3)
    assert boundary["excluded"] is False
    assert boundary["rel_mae"] == pytest.approx(1.0)

    below = _metric_case([0.0] * 4, [0.0005, 0.0005], [0.0, 0.0])
    assert below["mae_persistence"] < 1e-3
    assert below["excluded"] is True
    assert below["rel_mae"] is None


# ---------------------------------------------------------------------------
# (f) --dry-run writes dry_run:true / ok:false and executes no fit
# ---------------------------------------------------------------------------


def _run_cli(monkeypatch, tmp_path, study: str, profile: str, run_id: str):
    out_root = tmp_path / "pipeline"
    monkeypatch.setattr(run_pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(run_pipeline, "STATE_FILE", tmp_path / "pipeline_state.json")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_pipeline.py",
            "--study", study,
            "--profile", profile,
            "--dry-run",
            "--run-id", run_id,
            "--out-root", str(out_root),
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        run_pipeline.main()
    assert excinfo.value.code == 0
    return json.loads((out_root / run_id / "manifest.json").read_text())


def test_mechanism_dry_run_writes_a_plan_and_executes_no_fit(monkeypatch, tmp_path):
    manifest = _run_cli(monkeypatch, tmp_path, "mechanism", "smoke", "dry-mech")
    assert manifest["dry_run"] is True
    assert manifest["ok"] is False
    assert manifest["status"] == "dry_run"
    assert manifest["executed_stages"] == 0
    assert manifest["outputs"] == {}
    assert [s["stage"] for s in manifest["stages"]] == ["run", "report"]
    assert all(s["status"] == "dry-run" for s in manifest["stages"])
    # No cell artifact was produced anywhere under the scratch root.
    assert not list(tmp_path.rglob("cells/*.json"))


def test_study_all_does_not_include_mechanism(monkeypatch, tmp_path):
    manifest = _run_cli(monkeypatch, tmp_path, "all", "smoke", "dry-all")
    studies = {s["study"] for s in manifest["stages"]}
    assert "mechanism" not in studies
    assert studies == {"smart_home", "stocks"}


# ---------------------------------------------------------------------------
# (h) the report --check recomputes the aggregates with 0 differences
# ---------------------------------------------------------------------------


def test_report_check_recomputes_with_zero_differences_and_detects_tamper(tmp_path):
    results, summary = _write_synthetic_run(tmp_path, "smoke")
    report.write_bundle(PROTOCOL, "smoke", results, summary)
    assert report.check_bundle(PROTOCOL, summary, verbose=False) == []

    # The frozen material margin is 1.10, not the 0.10 tolerance it is derived from.
    report_text = (summary / "REPORT.md").read_text(encoding="utf-8")
    assert "ratio > 1.10" in report_text
    assert "Reading note:" in report_text
    # Every hypothesis names the short-history headline and prints its reading
    # (H1 now carries the same short/long symmetry as H2-H4).
    assert "(short-history headline)" in report_text
    assert "History note:" in report_text
    manifest = json.loads((summary / "MANIFEST.json").read_text(encoding="utf-8"))
    assert all(
        "sensitivity_verdict" in h["evidence"] for h in manifest["hypotheses"]
    ), manifest["hypotheses"]

    aggregate_path = summary / "aggregate.csv"
    agg = pd.read_csv(aggregate_path)
    mask = (agg["scope"] == "primary") & (agg["arm"] == "both_transfer")
    assert mask.any()
    agg.loc[mask, "median_ratio"] = agg.loc[mask, "median_ratio"] + 0.01
    agg.to_csv(aggregate_path, index=False)
    diffs = report.check_bundle(PROTOCOL, summary, verbose=False)
    assert any("median_ratio" in d for d in diffs)


def test_excluded_and_failed_cells_are_accounted_and_pairs_dropped(tmp_path):
    results, summary = _write_synthetic_run(
        tmp_path, "smoke", statuses={"seasonal_transfer": "excluded", "trend_transfer": "failed"}
    )
    report.write_bundle(PROTOCOL, "smoke", results, summary)
    per_unit = pd.read_csv(summary / "per_unit.csv")
    excluded = pd.read_csv(summary / "exclusions.csv")
    failures = pd.read_csv(summary / "failures.csv")
    assert len(per_unit) == 3
    assert len(excluded) == 1
    assert len(failures) == 1
    assert len(per_unit) + len(excluded) + len(failures) == 5
    aggregate = pd.read_csv(summary / "aggregate.csv")
    primary = aggregate[
        (aggregate["scope"] == "primary")
        & (aggregate["arm"] == "both_transfer")
        & (aggregate["match"] == "aligned")
        & (aggregate["target_history"] == "short")
    ]
    assert len(primary) == 1
    # The target_only and both_transfer cells are valid, so the primary pair
    # survives; the excluded/failed arms only drop their own contrasts.
    assert report.check_bundle(PROTOCOL, summary, verbose=False) == []


# ---------------------------------------------------------------------------
# Profile and import fences
# ---------------------------------------------------------------------------


def _hypothesis_frames(both_long: float):
    """Minimal aggregate/negative frames for the H3 reading logic."""
    rows = []
    for hist, both in (("short", 0.80), ("long", both_long)):
        rows.append(
            {
                "scope": "secondary",
                "arm": "seasonal_transfer",
                "comparator": "target_only",
                "match": "seasonal_phase_mismatch",
                "target_history": hist,
                "median_ratio": 1.0,
            }
        )
        rows.append(
            {
                "scope": "primary",
                "arm": "both_transfer",
                "comparator": "target_only",
                "match": "seasonal_phase_mismatch",
                "target_history": hist,
                "median_ratio": both,
            }
        )
    negative_rows = []
    for hist in ("short", "long"):
        for horizon in ("1_cycle", "4_cycles"):
            for context in ("short_context", "long_context"):
                negative_rows.append(
                    {
                        "scope": "regime",
                        "arm": "seasonal_transfer",
                        "comparator": "target_only",
                        "match": "seasonal_phase_mismatch",
                        "target_history": hist,
                        "horizon": horizon,
                        "context_certainty": context,
                        "median_ratio": 1.0,
                        "mean_ratio": 1.0,
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(negative_rows)


def test_run_commit_short_history_reading_is_the_headline_and_disagreement_is_disclosed():
    """The H2-H4 headline is the pre-result short-history reading.

    The frozen rule names four cells but the regime spans both histories.  The
    post-run both-histories reading may be printed, but it is a sensitivity
    only: a disagreement must stay visible and must not silently replace (or
    soften) the headline.
    """
    aggregate, negative = _hypothesis_frames(both_long=1.0)
    verdicts = {v["id"]: v for v in report.hypothesis_verdicts(PROTOCOL, aggregate, negative)}
    h3 = verdicts["H3"]
    assert h3["evidence"]["readings"]["short"]["verdict"] == "supported"
    assert h3["evidence"]["readings"]["long"]["verdict"] == "inconclusive"
    # Headline = the run-commit reading; the both-histories reading is a
    # disclosed sensitivity and does not revise it.
    assert h3["verdict"] == "supported"
    assert h3["evidence"]["sensitivity_verdict"] == "inconclusive"
    assert "sensitivity" in h3["evidence"]["headline"]

    # A supported/refuted pair keeps the headline and prints the disagreement.
    aggregate, negative = _hypothesis_frames(both_long=1.30)
    h3 = {v["id"]: v for v in report.hypothesis_verdicts(PROTOCOL, aggregate, negative)}["H3"]
    assert h3["evidence"]["readings"]["short"]["verdict"] == "supported"
    assert h3["evidence"]["readings"]["long"]["verdict"] == "not_supported"
    assert h3["verdict"] == "supported"
    assert h3["evidence"]["sensitivity_verdict"] == "inconclusive"

    # When both history readings agree, the sensitivity equals the headline.
    aggregate, negative = _hypothesis_frames(both_long=0.80)
    h3 = {v["id"]: v for v in report.hypothesis_verdicts(PROTOCOL, aggregate, negative)}["H3"]
    assert h3["evidence"]["readings"]["short"]["verdict"] == "supported"
    assert h3["evidence"]["readings"]["long"]["verdict"] == "supported"
    assert h3["verdict"] == "supported"
    assert h3["evidence"]["sensitivity_verdict"] == "supported"


def test_committed_summary_sha256sums_verify_from_the_repo_root():
    """The committed bundle's SHA256SUMS lists repo-root-relative paths."""
    bundle = generate.SUMMARY_DIR
    sums = bundle / "SHA256SUMS"
    assert sums.exists(), "the committed summary bundle is missing SHA256SUMS"
    lines = [
        line for line in sums.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert lines
    recorded = {}
    for line in lines:
        digest, rel = line.split(None, 1)
        recorded[rel.strip()] = digest
    assert recorded
    assert all(e.startswith("fixed_case_studies/mechanism/summary/") for e in recorded)
    # Verify with Python's hashlib: the test must not depend on the sha256sum
    # binary, and the committed bundle is always present at the PR head.
    assert "fixed_case_studies/mechanism/summary/MANIFEST.json" in recorded
    for rel, digest in recorded.items():
        path = REPO_ROOT / rel
        assert path.exists(), rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, rel


def test_committed_summary_bundle_recomputes_with_zero_differences():
    bundle = generate.SUMMARY_DIR
    assert (bundle / "MANIFEST.json").exists(), "the committed summary bundle is missing"
    assert report.check_bundle(PROTOCOL, bundle, verbose=False) == []


def test_frame_diff_detects_a_missing_column():
    """--check must not silently ignore a dropped aggregate column."""
    a = pd.DataFrame({"k": [1, 2], "x": [1.0, 2.0], "mean_ratio": [0.5, 0.6]})
    b = pd.DataFrame({"k": [1, 2], "x": [1.0, 2.0]})
    diffs = report._frame_diff(a, b, ["k"])
    assert any("column set" in d for d in diffs), diffs


def test_committed_manifest_names_an_unchanged_report_code_commit():
    """The recorded generator commit must still carry the report code."""
    bundle = generate.SUMMARY_DIR
    manifest_path = bundle / "MANIFEST.json"
    assert manifest_path.exists(), "the committed summary bundle is missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    commit = manifest["report_code_commit"]
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{commit}..HEAD", "--",
         "fixed_case_studies/mechanism/report.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "", (
        "report.py changed after the bundle's recorded generation commit; "
        "regenerate the bundle and commit it last"
    )
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert ancestor.returncode == 0, ancestor.stderr


def test_smoke_paths_never_touch_mechanism_results():
    assert "results_smoke" in str(runner.results_dir("smoke"))
    assert runner.results_dir("smoke") != generate.RESULTS_DIR
    assert generate.RESULTS_DIR not in runner.results_dir("smoke").parents
    assert "results_smoke" in str(report.summary_dir("smoke"))
    assert generate.SUMMARY_DIR not in report.summary_dir("smoke").parents


def test_mechanism_modules_do_not_import_real_data_studies_or_datasets():
    forbidden_prefixes = (
        "fixed_case_studies.stocks",
        "fixed_case_studies.smart_home",
        "fixed_case_studies.confirmation",
        "vangja.datasets",
    )
    sources = [
        generate.PACKAGE_DIR / "generate.py",
        generate.PACKAGE_DIR / "runner.py",
        generate.PACKAGE_DIR / "report.py",
        generate.PACKAGE_DIR / "probe_timing.py",
    ]
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        for module in imported:
            assert not module.startswith(forbidden_prefixes), (path, module)
        text = path.read_text(encoding="utf-8")
        for needle in ("load_stock_data", "load_temperature", "^GSPC", "GC=F"):
            assert needle not in text, (path, needle)
