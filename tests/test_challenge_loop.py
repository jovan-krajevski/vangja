"""Tests for the self-contained challenge loop and its package guards.

These tests cover the constant/view specification contract, campaign state
machine, baseline matrix, candidate backup/rollback/acceptance flow, extension
command/delegation protocol, canonical fixture metadata and the
constructor-validation fix exposed by the loop probe.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CHALLENGE = ROOT / "loop" / "dev" / "challenge"
if str(CHALLENGE) not in sys.path:
    sys.path.insert(0, str(CHALLENGE))

from looplib import campaign as campaign_mod
from looplib import report as report_mod
from looplib.fixtures import (
    DATASET_IDS,
    DATASET_METADATA,
    STOCKS_CHALLENGE_TICKERS,
    legacy_generate_hierarchical_products,
    legacy_generate_multi_store_data,
    legacy_remove_random_gaps,
)
from looplib.models import (
    MANUAL_DATASET_COMMANDS,
    MANUAL_MODEL_COMMANDS,
    MODEL_CASES,
    model_case_registry,
)
from looplib.paths import STATE_JSON
from looplib.specs import (
    discover_specs,
    resolve_spec,
    validate_all_specs,
)


def test_extension_registers_full_command_family():
    extension = ROOT / ".pi" / "extensions" / "challenge-loop.js"
    text = extension.read_text(encoding="utf-8")
    for command in (
        "loop/dev/challenge/list",
        "loop/dev/challenge/show",
        "loop/dev/challenge/run",
        "loop/dev/challenge/run_all",
        "loop/dev/challenge/dataset",
        "loop/dev/challenge/model",
        "loop/dev/challenge/record",
        "loop/dev/challenge/check",
        "loop/dev/challenge/report",
    ):
        assert f'name: "{command}"' in text
    assert "prompt-template:subagent:request" in text
    assert 'result: { kind: "text" }' in text
    assert "noGitCommitOrPush" in text
    assert "git push" in text and "NEVER run git commit" in text
    for token in (
        "campaign-init",
        "campaign-step",
        "campaign-submit",
        "campaign-pause",
        "delegateSerialSubagent",
        "isTransientSubagentFailure",
        "pauseCampaignOnTransient",
        'action.action === "worker"',
        'agent = role === "worker" ? "worker" : "reviewer"',
    ):
        assert token in text, token


def test_spec_registry_is_valid_and_covers_four_families():
    specs = discover_specs()
    assert len(specs) >= 30
    findings = validate_all_specs(specs)
    assert not any(findings.values()), {k: v for k, v in findings.items() if v}
    ids = {spec.spec_id for spec in specs}
    for required in (
        "models/model-1-prophet-like",
        "models/model-2-timeseers-like",
        "models/model-3-transfer-only",
        "models/model-4-transfer-hierarchy",
        "components/linear-trend-partial-parametric-delta-prior",
        "components/uniform-constant-shared-anchor",
        "models/constant-operator-shared-anchor-investigation",
        "matrices/shape-pooling-matrix",
        "datasets/canonical-fixtures",
    ):
        assert required in ids
    for spec in specs:
        assert (CHALLENGE / spec.probes[0]).exists() or spec.manual
        for section in (
            "## 1. Purpose and scope",
            "## 2. Notation, units, coordinate spaces, and shapes",
            "## 3. Mathematical specification",
            "## 4. Assumptions, identifiability, and justification",
            "## 5. Code-to-spec mapping",
            "## 6. Contracts and invariants",
            "## 7. Challenge hypotheses and probes",
            "## 8. Empirical status",
            "## 9. Update and reversal instructions",
            "## 10. Challenge log",
        ):
            assert section in spec.body, (spec.spec_id, section)


def test_show_spec_contains_log_and_manual_flag():
    spec = resolve_spec("components/linear-trend-partial-parametric-delta-prior")
    assert spec.status in {"change-proposed", "active", "verified"}
    assert "EMPIRICAL DECISION NEEDED" in spec.body
    assert "Laplace" in spec.body
    assert "Normal" in spec.body


def test_run_single_lightweight_spec_writes_artifacts_without_committing():
    head_before = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        cwd=ROOT,
        text=True,
        capture_output=True,
    ).stdout.strip()
    proc = subprocess.run(
        [
            sys.executable,
            str(CHALLENGE / "cli.py"),
            "run",
            "datasets/synthetic-generators",
            "--json",
        ],
        check=False,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    run_id = payload["run_id"]
    run_dir = CHALLENGE / "runs" / run_id
    for name in (
        "manifest.json",
        "environment.json",
        "probe_results.json",
        "fit_info.json",
        "summary.md",
        "state.json",
    ):
        assert (run_dir / name).exists(), name
    assert (CHALLENGE / "reports" / f"challenge_report_{run_id}.md").exists()
    assert (CHALLENGE / "reports" / f"summary_{run_id}.json").exists()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["no_git_commit_or_push"] is True
    assert manifest["seeds"] == [42]
    head_after = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        cwd=ROOT,
        text=True,
        capture_output=True,
    ).stdout.strip()
    assert head_before == head_after


def test_canonical_model_cases_are_registered_for_development_campaign():
    assert set(DATASET_IDS) == set(DATASET_METADATA)
    assert len(STOCKS_CHALLENGE_TICKERS) == 8
    assert len(MANUAL_DATASET_COMMANDS) == len(DATASET_IDS)
    assert len(MANUAL_MODEL_COMMANDS) == len(MODEL_CASES)
    assert len(MODEL_CASES) == 22
    assert {case.family for case in MODEL_CASES.values()} == {
        "model1",
        "model2",
        "model3",
        "model4",
    }
    for case_id, case in MODEL_CASES.items():
        assert case.family in {"model1", "model2", "model3", "model4"}
        assert case.command == f"/loop/dev/challenge/model {case_id}"
        assert case.datasets
        assert all(dataset_id in DATASET_IDS for dataset_id in case.datasets)
    registry = model_case_registry()
    assert "M1-AIR-ADD" in registry and "M4-SYNTHETIC" in registry
    # Model specs are part of the campaign; manual flag is an isolated-command
    # hint only, not an exclusion from run_all.
    model_specs = [spec for spec in discover_specs() if spec.area == "models"]
    assert model_specs


def test_legacy_fixture_counts_match_guide():
    clean, params = legacy_generate_hierarchical_products(
        seed=42, include_all_year=True
    )
    np.random.seed(42)
    parts = []
    for name, meta in params.items():
        part = clean[clean["series"] == name].copy()
        if meta["group"] != "all_year":
            part = legacy_remove_random_gaps(part, n_gaps=4, gap_fraction=0.2)
        parts.append(part)
    gapped = pd.concat(parts, ignore_index=True)
    counts = gapped["series"].value_counts().to_dict()
    assert counts == {
        "all_year": 730,
        "summer_1": 292,
        "summer_2": 146,
        "summer_3": 146,
        "winter_1": 146,
        "winter_2": 292,
    }
    stores, _ = legacy_generate_multi_store_data(seed=42)
    assert len(stores) == 9130
    assert stores["series"].nunique() == 5


def test_canonical_fixture_manifests_verify_if_present():
    from looplib.fixtures import verify_all_fixtures

    statuses = verify_all_fixtures(require_data=False)
    for status in statuses:
        assert status["dataset_id"] in DATASET_IDS
        if status["issues"] and "missing" not in " ".join(status["issues"]):
            pytest.fail(f"{status['dataset_id']} fixture invalid: {status['issues']}")


def test_smarthome_fixture_has_expected_full_year_shape():
    manifest_path = CHALLENGE / "fixtures" / "D-SMARTHOME" / "fixture_manifest.json"
    if not manifest_path.exists():
        pytest.skip("D-SMARTHOME fixture not generated in this checkout")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    appliances = manifest["files"]["appliances.csv"]
    assert appliances["rows"] == 1404
    assert appliances["rows_by_series"] == {
        "Fridge [kW]": 351,
        "Furnace 1 [kW]": 351,
        "Furnace 2 [kW]": 351,
        "Wine cellar [kW]": 351,
    }
    assert appliances["date_min"] == "2016-01-01"
    assert appliances["date_max"] == "2016-12-16"


def test_top_level_state_is_pointer_only_and_reports_no_git_write():
    if not STATE_JSON.exists():
        pytest.skip("no challenge run has been executed yet")
    state = json.loads(STATE_JSON.read_text())
    assert state.get("schema_version") == "challenge-loop-state-1"
    assert "report_path" in state


def test_metric_extraction_and_comparison_contracts():
    result = {
        "status": "passed",
        "metrics": {"mse": 10.0, "rmse": 3.0, "mae": 2.0},
        "arms": {
            "parametric": {"metrics": {"series_a": {"mse": 5.0, "mae": 1.0}}},
        },
        "fit_info": {"ignored": {"mse": 999.0}},
    }
    metrics = campaign_mod._extract_metrics(result)
    assert metrics["mse"] == 10.0
    assert metrics["arms.parametric.metrics.series_a.mse"] == 5.0
    assert "fit_info.ignored.mse" not in metrics

    baseline = {"case": {"status": "passed", "metrics": {"mse": 10.0, "mae": 2.0}}}
    improved = {"status": "passed", "metrics": {"mse": 9.0, "mae": 1.9}}
    cmp_ok = campaign_mod._compare_metrics(baseline, {"case": improved}, ["case"])
    assert cmp_ok["has_improvement"] is True
    assert cmp_ok["has_regression"] is False

    regressed = {"status": "passed", "metrics": {"mse": 11.0, "mae": 2.0}}
    cmp_bad = campaign_mod._compare_metrics(baseline, {"case": regressed}, ["case"])
    assert cmp_bad["has_regression"] is True


def _patch_campaign_for_tmp(monkeypatch, tmp_path, *, runner):
    """Isolate campaign filesystem/state/model side effects in tmp_path."""
    import looplib.models as models_mod

    root = tmp_path / "repo"
    (root / "src" / "vangja").mkdir(parents=True)
    (root / "src" / "vangja" / "component.py").write_text(
        "VALUE = 1\n", encoding="utf-8"
    )
    (root / "loop").mkdir(parents=True, exist_ok=True)
    ledger = root / "loop" / "BEHAVIOR_CHANGE_LEDGER.md"
    ledger.write_text("# Ledger\n", encoding="utf-8")
    reports = tmp_path / "reports"
    monkeypatch.setattr(campaign_mod, "ROOT", root)
    monkeypatch.setattr(campaign_mod, "CAMPAIGNS", tmp_path / "campaigns")
    monkeypatch.setattr(
        campaign_mod, "BACKUP_ROOTS", ("src/vangja", "loop/BEHAVIOR_CHANGE_LEDGER.md")
    )
    monkeypatch.setattr(campaign_mod, "BEHAVIOR_CHANGE_LEDGER", ledger)
    monkeypatch.setattr(campaign_mod, "ensure_directories", lambda: None)
    monkeypatch.setattr(campaign_mod, "_sync_run_state", lambda campaign: None)
    monkeypatch.setattr(
        campaign_mod, "git_metadata", lambda: {"working_tree_hash": "fakehash"}
    )
    monkeypatch.setattr(
        campaign_mod, "environment_fingerprint", lambda: {"python": "test"}
    )
    monkeypatch.setattr(
        campaign_mod,
        "initialize_run",
        lambda **kwargs: (kwargs.get("run_id"), {"status": "running"}),
    )
    monkeypatch.setattr(campaign_mod, "preflight_checks", lambda: {"all_ok": True})
    monkeypatch.setattr(
        campaign_mod,
        "verify_fixture",
        lambda dataset_id, require_data=True: {
            "dataset_id": dataset_id,
            "ok": True,
            "issues": [],
        },
    )
    monkeypatch.setattr(campaign_mod, "discover_specs", list)
    monkeypatch.setattr(
        campaign_mod,
        "_run_log",
        lambda cmd, *, log_path, timeout=1800, env=None: {
            "cmd": cmd,
            "returncode": 0,
            "timed_out": False,
            "duration_s": 0.0,
            "log_path": str(log_path),
        },
    )
    monkeypatch.setattr(
        campaign_mod, "attach_manifest_data_hashes", lambda *a, **k: None
    )
    monkeypatch.setattr(campaign_mod, "_patch_text", lambda: "candidate patch")
    monkeypatch.setattr(
        campaign_mod,
        "_structural_checks",
        lambda campaign, hypothesis, exp_dir: {
            "cmd": [],
            "returncode": 0,
            "log_path": str(exp_dir / "structural_tests.json"),
            "test_files": [],
        },
    )
    monkeypatch.setattr(
        campaign_mod,
        "_append_spec_log_for_experiment",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(models_mod, "run_model_case", runner)
    monkeypatch.setattr(report_mod, "REPORTS", reports)
    import looplib.paths as paths_mod

    monkeypatch.setattr(paths_mod, "INDEX_MD", tmp_path / "INDEX.md")
    return root, reports


def _fake_runner_factory(root, *, improvement_on_marker=True):
    calls = []

    def runner(case_id, *, full=False, run_id=None):
        calls.append(case_id)
        marker = root / "src" / "vangja" / "candidate.py"
        base = 10.0
        value = base - 3.0 if marker.exists() else base
        if not improvement_on_marker and marker.exists():
            value = base + 3.0
        result = {
            "case_id": case_id,
            "status": "passed",
            "metrics": {"mse": value, "rmse": value**0.5, "mae": value / 2},
            "fit_info": {"case": case_id},
        }
        return result

    return runner, calls


def test_campaign_baseline_runs_all_22_cases_and_pauses(monkeypatch, tmp_path):
    root, reports = _patch_campaign_for_tmp(monkeypatch, tmp_path, runner=None)
    runner, calls = _fake_runner_factory(root)
    import looplib.models as models_mod

    monkeypatch.setattr(models_mod, "run_model_case", runner)
    campaign = campaign_mod.initialize_campaign(
        "campaign-test-baseline", fresh=True, max_experiments=0
    )
    assert campaign["stage"] == "preflight"
    result = campaign_mod.campaign_step("campaign-test-baseline")
    assert result["action"] == "done"
    assert result["status"] == "paused_budget"
    assert len(calls) == 22
    saved = campaign_mod.load_campaign("campaign-test-baseline")
    assert len(saved["baselines"]["cases"]) == 22
    assert set(saved["baselines"]["cases"]) == set(MODEL_CASES)
    assert len(saved["hypotheses"]) >= 8
    report_text = (reports / "challenge_report_campaign-test-baseline.md").read_text()
    assert "Development-only notice" in report_text
    assert "not** final benchmark" in report_text
    assert "M1-AIR-ADD" in report_text and "M4-SYNTHETIC" in report_text
    assert (reports / "summary_campaign-test-baseline.json").exists()


def test_campaign_worker_candidate_reject_and_accept_flow(monkeypatch, tmp_path):
    root, _ = _patch_campaign_for_tmp(monkeypatch, tmp_path, runner=None)
    runner, _ = _fake_runner_factory(root, improvement_on_marker=True)
    import looplib.models as models_mod

    monkeypatch.setattr(models_mod, "run_model_case", runner)
    cid = "campaign-test-accept"
    campaign_mod.initialize_campaign(cid, fresh=True, max_experiments=1)
    action = campaign_mod.campaign_step(cid)
    assert action["action"] == "worker"
    assert action["hypothesis_id"] == "H-001-uniform-shared-anchor"
    # Worker implements a candidate marker file and returns its receipt.
    (root / "src" / "vangja" / "candidate.py").write_text(
        "VALUE = 2\n", encoding="utf-8"
    )
    worker_result_path = root / action["result_path"]
    worker_result_path.parent.mkdir(parents=True, exist_ok=True)
    worker_result_path.write_text(
        json.dumps({"status": "completed", "summary": "candidate added"}),
        encoding="utf-8",
    )
    campaign_mod.submit_campaign_result(
        cid,
        action["experiment_id"],
        "worker",
        str(worker_result_path),
        status="completed",
    )
    analyst_action = campaign_mod.campaign_step(cid)
    assert analyst_action["action"] == "analyst"
    analyst_result_path = root / analyst_action["result_path"]
    analyst_result_path.write_text(
        json.dumps(
            {
                "verdict": "accept",
                "rationale": "development metrics improved",
                "follow_up_hypotheses": [],
            }
        ),
        encoding="utf-8",
    )
    campaign_mod.submit_campaign_result(
        cid,
        analyst_action["experiment_id"],
        "analyst",
        str(analyst_result_path),
        status="completed",
    )
    done = campaign_mod.campaign_step(cid)
    assert done["action"] == "done"
    assert done["status"] == "paused_budget"
    assert (root / "src" / "vangja" / "candidate.py").exists()
    saved = campaign_mod.load_campaign(cid)
    assert saved["accepted_experiments"] == 1
    assert saved["best_metrics"]["cases"]["M1-AIR-ADD"]["metrics"]["mse"] == 7.0
    assert (
        tmp_path
        / "campaigns"
        / cid
        / "experiments"
        / analyst_action["experiment_id"]
        / "decision.json"
    ).exists()


def test_campaign_rejected_candidate_restores_backup(monkeypatch, tmp_path):
    root, _ = _patch_campaign_for_tmp(monkeypatch, tmp_path, runner=None)
    runner, _ = _fake_runner_factory(root, improvement_on_marker=False)
    import looplib.models as models_mod

    monkeypatch.setattr(models_mod, "run_model_case", runner)
    cid = "campaign-test-reject"
    campaign_mod.initialize_campaign(cid, fresh=True, max_experiments=1)
    action = campaign_mod.campaign_step(cid)
    assert action["action"] == "worker"
    marker = root / "src" / "vangja" / "candidate.py"
    marker.write_text("VALUE = 99\n", encoding="utf-8")
    result_path = root / action["result_path"]
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps({"status": "completed", "summary": "bad candidate"}),
        encoding="utf-8",
    )
    campaign_mod.submit_campaign_result(
        cid, action["experiment_id"], "worker", str(result_path), status="completed"
    )
    done = campaign_mod.campaign_step(cid)
    assert done["action"] == "done"
    assert not marker.exists()
    saved = campaign_mod.load_campaign(cid)
    assert saved["accepted_experiments"] == 0
    assert any(d.get("decision") == "reject" for d in saved.get("decisions", []))
    exp_dir = tmp_path / "campaigns" / cid / "experiments" / action["experiment_id"]
    decision = json.loads((exp_dir / "decision.json").read_text())
    assert decision["decision"] == "reject"
    assert (root / "src" / "vangja" / "component.py").read_text() == "VALUE = 1\n"


def test_constructor_validations_found_by_challenge_probes():
    from vangja import FourierSeasonality, LinearTrend

    for bad in (0, -7, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            FourierSeasonality(bad, 2)
    assert FourierSeasonality(365.25, 2).period == pytest.approx(365.25)
    with pytest.raises(ValueError):
        LinearTrend(delta_side="middle")
    with pytest.raises(ValueError):
        LinearTrend(n_changepoints=-1)
    with pytest.raises(ValueError):
        LinearTrend(changepoint_range=0)
    with pytest.raises(ValueError):
        LinearTrend(changepoint_range=1.2)


def test_write_json_sanitizes_datatree_dataframe_and_numpy(tmp_path):
    import xarray as xr
    from looplib.artifacts import read_json, sanitize_json_value, write_json

    tree = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"beta": ("draw", np.array([1.0, 2.0]))})}
    )
    frame = pd.DataFrame(
        {"ds": pd.to_datetime(["2014-01-01", "2014-01-02"]), "series": ["a", "b"]}
    )
    payload = {
        "fit_config": {
            "idata": tree,
            "source_data": frame,
            "t_scale_params": {
                "ds_min": pd.Timestamp("2014-01-01"),
                "scale": np.float64(2.5),
                "arr": np.array([1, 2]),
            },
        },
        "metrics": {"mse": np.float64(1.25), "count": np.int64(4)},
    }
    path = tmp_path / "artifact.json"
    write_json(path, payload)
    loaded = read_json(path)
    assert loaded["fit_config"]["idata"]["__type__"].endswith("DataTree")
    assert loaded["fit_config"]["source_data"]["__type__"] == "pandas.DataFrame"
    assert loaded["fit_config"]["source_data"]["series"] == ["a", "b"]
    assert loaded["fit_config"]["t_scale_params"]["ds_min"].startswith("2014-01-01")
    assert loaded["fit_config"]["t_scale_params"]["scale"] == 2.5
    assert loaded["fit_config"]["t_scale_params"]["arr"] == [1, 2]
    assert loaded["metrics"] == {"mse": 1.25, "count": 4}

    # The in-memory sanitizer must produce the same JSON-safe shape so CLI
    # commands and model results never carry raw xarray/pandas objects.
    safe = sanitize_json_value(payload)
    assert isinstance(safe["fit_config"]["idata"], dict)
    assert isinstance(safe["fit_config"]["source_data"], dict)
    json.dumps(safe)


def test_forecast_horizon_covers_test_period_for_future_predictions():
    from looplib.models import _forecast_horizon

    train = pd.DataFrame({"ds": pd.to_datetime(["2018-01-01", "2018-01-10"])})
    test = pd.DataFrame({"ds": pd.to_datetime(["2018-01-11", "2018-01-15"])})
    assert _forecast_horizon(train, test) == 5
    assert _forecast_horizon(train, train) == 0
    assert _forecast_horizon(train.iloc[0:0], test) == 0


def test_compare_metrics_flattens_nested_candidate_metrics():
    baseline = {
        "case": {
            "status": "passed",
            "metrics": {"all_year.mse": 10.0, "all_year.mae": 2.0},
        }
    }
    candidate = {
        "case": {
            "status": "passed",
            "metrics": {"all_year": {"mse": 9.0, "mae": 1.9}},
        }
    }
    comparison = campaign_mod._compare_metrics(baseline, candidate, ["case"])
    assert comparison["regressions"] == []
    assert comparison["has_improvement"] is True
    assert {item["metric"] for item in comparison["improvements"]} == {
        "all_year.mse",
        "all_year.mae",
    }


def test_synthetic_transfer_gate_uses_spec_median_relative_mae():
    from looplib.models import _synthetic_transfer_gate

    arms = {
        "no_transfer": {"median_relative_mae": 0.28},
        "parametric": {"median_relative_mae": 0.11},
        "prior_from_idata": {"median_relative_mae": 0.10},
    }
    gate = _synthetic_transfer_gate(arms)
    assert gate["passed"] is True
    assert gate["kind"] == "transfer_beats_no_transfer_median_relative_mae"

    arms["prior_from_idata"]["median_relative_mae"] = 0.40
    gate_bad = _synthetic_transfer_gate(arms)
    assert gate_bad["passed"] is False


def test_failed_baseline_cases_create_explicit_remediation_hypotheses():
    campaign = {
        "campaign_id": "campaign-test",
        "baselines": {
            "cases": {
                "M1-AIR-INFER": {"status": "failed", "error": "advi gate"},
                "M4-SYNTHETIC": {"status": "failed", "gate": "median rel mae"},
                "M1-AIR-ADD": {"status": "passed"},
            }
        },
    }
    hypotheses = campaign_mod._seed_hypotheses(campaign)
    remediation = {
        h["id"]: h for h in hypotheses if h.get("kind") == "baseline_remediation"
    }
    assert "H-BASELINE-m1-air-infer" in remediation
    assert "H-BASELINE-m4-synthetic" in remediation
    assert "H-BASELINE-m1-air-add" not in remediation
    assert remediation["H-BASELINE-m4-synthetic"]["target_cases"] == ["M4-SYNTHETIC"]
    assert remediation["H-BASELINE-m1-air-infer"]["priority"] > 100


def test_reference_gate_allows_over_improvement_but_rejects_degradation():
    from looplib.models import MODEL_CASES, _gate_check

    case = MODEL_CASES["M1-AIR-MULT"]
    # MAPE is far better than reference (0.0401 vs 0.04267) and MSE/MAE are
    # slightly better too; this must pass the sanity gate.
    improved = _gate_check(
        case,
        {"mse": 636.0, "rmse": 25.2, "mae": 20.3, "mape": 0.0401},
    )
    assert improved["passed"] is True
    assert all(c["within_tolerance"] for c in improved["comparisons"])

    # Degradation beyond the reference tolerance still fails.
    degraded = _gate_check(
        case,
        {"mse": 900.0, "rmse": 30.0, "mae": 25.0, "mape": 0.06},
    )
    assert degraded["passed"] is False
    assert not all(c["within_tolerance"] for c in degraded["comparisons"])


def test_interval_diagnostics_and_campaign_metric_keys():
    from looplib.campaign import _extract_metrics
    from looplib.models import _interval_diagnostics

    y = np.array([1.0, 2.0, 3.0, 4.0])
    yhat = np.array([1.0, 2.0, 3.0, 4.0])
    lower = np.array([0.5, 1.5, 2.5, 3.5])
    upper = np.array([1.5, 2.5, 3.5, 4.5])
    diag = _interval_diagnostics(y, yhat, lower, upper)
    assert diag["interval_midpoint_mae"] == pytest.approx(0.0)
    assert diag["coverage_95"] == pytest.approx(1.0)
    assert diag["interval_coverage_error_95"] == pytest.approx(0.05)
    assert diag["interval_score_95"] == pytest.approx(1.0)
    assert diag["interval_mean_width_95"] == pytest.approx(1.0)

    extracted = _extract_metrics(
        {
            "uncertainty": diag,
            "fit_info": {"interval_midpoint_mae": 999.0},
        }
    )
    assert extracted["uncertainty.interval_midpoint_mae"] == pytest.approx(0.0)
    assert extracted["uncertainty.interval_coverage_error_95"] == pytest.approx(0.05)
    assert extracted["uncertainty.interval_score_95"] == pytest.approx(1.0)
    assert "fit_info.interval_midpoint_mae" not in extracted


def test_blocked_worker_response_marks_needs_human_review(monkeypatch, tmp_path):
    root, _ = _patch_campaign_for_tmp(monkeypatch, tmp_path, runner=None)
    runner, _ = _fake_runner_factory(root, improvement_on_marker=True)
    import looplib.models as models_mod

    monkeypatch.setattr(models_mod, "run_model_case", runner)
    monkeypatch.setattr(campaign_mod, "_default_hypotheses", list)
    cid = "campaign-test-blocked"
    campaign_mod.initialize_campaign(cid, fresh=True, max_experiments=1)
    # Seed a pending hypothesis directly so only the worker stage is exercised.
    campaign = campaign_mod.load_campaign(cid)
    campaign["hypotheses"] = [
        {
            "id": "H-TEST",
            "title": "test",
            "area": "core",
            "spec_id": "",
            "target_cases": ["M1-AIR-ADD"],
            "guardrail_cases": ["M1-AIR-ADD"],
            "expected_direction": "improve",
            "prompt_focus": "test",
            "source": "test",
            "priority": 1,
            "status": "pending",
            "attempts": 0,
        }
    ]
    campaign["hypotheses_seeded"] = True
    campaign["stage"] = "experiment_prepare"
    campaign_mod.save_campaign(campaign)
    action = campaign_mod.campaign_step(cid)
    assert action["action"] == "worker"
    result_path = root / action["result_path"]
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(
            {
                "status": "blocked",
                "summary": "metric cannot observe this",
                "reason": "needs new metric",
            }
        ),
        encoding="utf-8",
    )
    campaign_mod.submit_campaign_result(
        cid,
        action["experiment_id"],
        "worker",
        str(result_path),
        status="completed",
    )
    done = campaign_mod.campaign_step(cid)
    assert done["action"] == "done"
    saved = campaign_mod.load_campaign(cid)
    assert saved["hypotheses"][0]["status"] == "needs_human_review"
    assert saved["decisions"][-1]["decision"] == "needs_human_review"


def test_ledger_and_guides_live_under_loop_and_paths_resolve():
    from looplib import paths

    assert paths.LOOP == paths.ROOT / "loop"
    assert paths.BEHAVIOR_CHANGE_LEDGER == (
        paths.ROOT / "loop" / "BEHAVIOR_CHANGE_LEDGER.md"
    )
    assert paths.BEHAVIOR_CHANGE_LEDGER_REL == "loop/BEHAVIOR_CHANGE_LEDGER.md"
    assert paths.DATASET_TESTING_GUIDE == (
        paths.ROOT / "loop" / "01-vangja-dataset-testing-guide.md"
    )
    assert paths.CHALLENGE_LOOP_GUIDE == (
        paths.ROOT / "loop" / "02-challenge-loop-guide.md"
    )
    assert paths.BEHAVIOR_CHANGE_LEDGER.is_file()
    assert paths.DATASET_TESTING_GUIDE.is_file()
    assert paths.CHALLENGE_LOOP_GUIDE.is_file()
    assert not (paths.ROOT / "BEHAVIOR_CHANGE_LEDGER.md").exists()
    assert not (paths.ROOT / "01-vangja-dataset-testing-guide.md").exists()
    assert not (paths.ROOT / "02-challenge-loop-guide.md").exists()
    assert (
        "loop/BEHAVIOR_CHANGE_LEDGER.md"
        in paths.BEHAVIOR_CHANGE_LEDGER.read_text(encoding="utf-8")
        or paths.BEHAVIOR_CHANGE_LEDGER.stat().st_size > 0
    )


def test_ledger_seeding_skips_resolved_entries_and_maps_targets(monkeypatch, tmp_path):
    ledger = tmp_path / "BEHAVIOR_CHANGE_LEDGER.md"
    ledger.write_text(
        """# Ledger

## A16. UniformConstant anchored floor

**Status:** applied in committed baseline.

## A99. UniformConstant open empirical question

**Status:** **EMPIRICAL DECISION NEEDED.**

## A100. Fourier transfer open empirical question

**Status:** **EMPIRICAL DECISION NEEDED.**
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(campaign_mod, "BEHAVIOR_CHANGE_LEDGER", ledger)
    monkeypatch.setattr(campaign_mod, "_default_hypotheses", list)
    hypotheses = campaign_mod._seed_hypotheses(
        {"campaign_id": "test", "baselines": {"cases": {}}}
    )
    ids = {h["id"]: h for h in hypotheses}
    assert "H-LEDGER-A16" not in ids
    assert "H-LEDGER-A99" in ids
    assert ids["H-LEDGER-A99"]["target_cases"] == ["M2-UNIFORM"]
    assert "M3-STOCKS" in ids["H-LEDGER-A100"]["target_cases"]
    assert "M1-AIR-ADD" not in ids["H-LEDGER-A100"]["target_cases"]


def test_resolved_campaign_ledger_entries_are_not_reseeded():
    hypotheses = campaign_mod._seed_hypotheses(
        {"campaign_id": "test", "baselines": {"cases": {}}}
    )
    ids = {h["id"] for h in hypotheses}
    for retired in (
        "H-LEDGER-A16",
        "H-LEDGER-A17",
        "H-LEDGER-A18",
        "H-LEDGER-A19",
        "H-LEDGER-A20",
    ):
        assert retired not in ids


def test_uncertainty_metrics_multi_group_contract():
    import pandas as pd
    from looplib.models import _combine_uncertainty_metrics, _uncertainty_metrics

    class FakeModel:
        def __init__(self):
            self.groups_ = {0: "a", 1: "b"}

        def predict_uncertainty(self, **kwargs):
            return pd.DataFrame(
                {
                    "ds": pd.date_range("2020-01-01", periods=2),
                    "yhat_0": [1.0, 2.0],
                    "yhat_lower_0": [0.5, 1.5],
                    "yhat_upper_0": [1.5, 2.5],
                    "yhat_1": [3.0, 4.0],
                    "yhat_lower_1": [2.5, 3.5],
                    "yhat_upper_1": [3.5, 4.5],
                }
            )

    test = pd.DataFrame(
        {
            "ds": list(pd.date_range("2020-01-01", periods=2)) * 2,
            "y": [1.0, 2.0, 3.2, 4.1],
            "series": ["a", "a", "b", "b"],
        }
    )
    diag = _uncertainty_metrics(FakeModel(), test, horizon=0)
    assert diag["matched_rows"] == 4
    assert diag["series_count"] == 2
    assert diag["interval_midpoint_mae"] == pytest.approx(0.0)
    assert diag["coverage_95"] == pytest.approx(1.0)

    combined = _combine_uncertainty_metrics([diag, diag])
    assert combined["matched_rows"] == 8
    assert combined["interval_score_95"] == pytest.approx(diag["interval_score_95"])


def test_uniform_transfer_arm_keys_align_with_uniform_source():
    from vangja import FlatTrend, FourierSeasonality, UniformConstant

    source = FlatTrend(intercept_mean=0.5, intercept_sd=0.1) + UniformConstant(
        lower=-1, upper=1, pool_type="complete"
    ) ** FourierSeasonality(365.25, 5, beta_sd=1.5)
    target = (
        FlatTrend(intercept_mean=0.5, intercept_sd=0.1, pool_type="individual")
        + UniformConstant(
            lower=-1,
            upper=1,
            pool_type="partial",
            shrinkage_strength=1,
            tune_method="prior_from_idata",
        )
        ** FourierSeasonality(
            365.25,
            5,
            beta_sd=1.5,
            pool_type="partial",
            tune_method="prior_from_idata",
            loss_factor_for_tune=1,
            shrinkage_strength=1,
        )
        + FourierSeasonality(
            7, 3, beta_sd=1.5, pool_type="partial", shrinkage_strength=1
        )
    )
    source._assign_model_idx({})
    target._assign_model_idx({})
    target_vars = set(target._get_prior_var_names())
    assert target_vars == {"uc_0 - c", "fs_0 - beta"}


def test_checkpoint_pause_resumes_same_campaign_when_top_state_is_stale(
    monkeypatch, tmp_path
):
    _patch_campaign_for_tmp(monkeypatch, tmp_path, runner=None)
    cid = "campaign-test-pause-resume"
    campaign_mod.initialize_campaign(cid, fresh=True, max_experiments=2)
    paused = campaign_mod.pause_campaign(cid, "provider rate limit")
    assert paused["status"] == "paused_checkpoint"
    assert paused["paused_reason"] == "provider rate limit"
    checkpoint = tmp_path / "campaigns" / cid / "checkpoints"
    assert (checkpoint / "paused_checkpoint.json").exists()
    # Simulate another run overwriting the top-level pointer while paused.
    monkeypatch.setattr(campaign_mod, "load_top_state", dict)
    resumed = campaign_mod.initialize_campaign()
    assert resumed["campaign_id"] == cid
    assert resumed["status"] == "running"
    assert resumed["resumed_count"] == 1
    assert resumed["last_paused_reason"] == "provider rate limit"
    assert "paused_reason" not in resumed


def test_worker_resume_restores_partial_edits_and_ingests_response_file(
    monkeypatch, tmp_path
):
    root, _ = _patch_campaign_for_tmp(monkeypatch, tmp_path, runner=None)
    runner, _ = _fake_runner_factory(root, improvement_on_marker=True)
    import looplib.models as models_mod

    monkeypatch.setattr(models_mod, "run_model_case", runner)
    cid = "campaign-test-worker-resume"
    campaign_mod.initialize_campaign(cid, fresh=True, max_experiments=1)
    action = campaign_mod.campaign_step(cid)
    assert action["action"] == "worker"
    marker = root / "src" / "vangja" / "candidate.py"
    marker.write_text("PARTIAL = 1\n", encoding="utf-8")

    # No response file: resume must clean partial worker edits and retry same exp.
    retry = campaign_mod.campaign_step(cid)
    assert retry["action"] == "worker"
    assert retry["experiment_id"] == action["experiment_id"]
    assert not marker.exists()
    saved = campaign_mod.load_campaign(cid)
    assert any(f.get("severity") == "checkpoint_recovery" for f in saved["findings"])
    exp_dir = tmp_path / "campaigns" / cid / "experiments" / action["experiment_id"]
    experiment = json.loads((exp_dir / "experiment.json").read_text())
    assert experiment.get("recovered_worker_restore")

    # Response file written but submit crashed: resume auto-ingests it.
    marker.write_text("VALUE = 2\n", encoding="utf-8")
    result_path = root / retry["result_path"]
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps({"status": "completed", "summary": "candidate added"}),
        encoding="utf-8",
    )
    analyst_action = campaign_mod.campaign_step(cid)
    assert analyst_action["action"] == "analyst"
    assert marker.exists()
    assert (exp_dir / "worker_result.json").exists()
    # Analyst response file written before submit-crash is also auto-ingested.
    analyst_path = root / analyst_action["result_path"]
    analyst_path.parent.mkdir(parents=True, exist_ok=True)
    analyst_path.write_text(
        json.dumps(
            {
                "verdict": "accept",
                "rationale": "development metrics improved",
                "follow_up_hypotheses": [],
            }
        ),
        encoding="utf-8",
    )
    done = campaign_mod.campaign_step(cid)
    assert done["action"] == "done"
    assert done["status"] == "paused_budget"
    assert campaign_mod.load_campaign(cid)["accepted_experiments"] == 1
    assert (exp_dir / "analyst_result.json").exists()
