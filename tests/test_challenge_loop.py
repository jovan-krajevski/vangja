"""Tests for the self-contained challenge loop and its package guards.

These tests cover the loop specification/registry contract, CLI/run artifacts,
canonical fixture metadata, manual-vs-automatic separation, extension command
registration and the constructor-validation fix exposed by the loop probe.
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


def test_manual_model_and_dataset_queue_is_excluded_from_run_all_plan():
    assert set(DATASET_IDS) == set(DATASET_METADATA)
    assert len(STOCKS_CHALLENGE_TICKERS) == 8
    assert len(MANUAL_DATASET_COMMANDS) == len(DATASET_IDS)
    assert len(MANUAL_MODEL_COMMANDS) == len(MODEL_CASES)
    for case_id, case in MODEL_CASES.items():
        assert case.family in {"model1", "model2", "model3", "model4"}
        assert case.command == f"/loop/dev/challenge/model {case_id}"
        assert case.datasets
    registry = model_case_registry()
    assert "M1-AIR-ADD" in registry and "M4-SYNTHETIC" in registry
    # Model specs are manual and thus never queued by run_all's non-manual filter.
    specs = discover_specs()
    model_specs = [spec for spec in specs if spec.area == "models"]
    assert model_specs and all(spec.manual for spec in model_specs)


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


def test_top_level_state_is_pointer_only_and_reports_no_git_write():
    if not STATE_JSON.exists():
        pytest.skip("no challenge run has been executed yet")
    state = json.loads(STATE_JSON.read_text())
    assert state.get("schema_version") == "challenge-loop-state-1"
    assert "report_path" in state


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
