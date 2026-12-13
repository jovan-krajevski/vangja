"""PROTOCOL §8 joint-vs-marginal comparison design and planner (P0-17).

These tests are design/pipeline tests only: they fit nothing, read no market
data, and touch no network.  The 48 marginal-cell fits are the P1-3
experiment and are explicitly out of scope.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fixed_case_studies import common
from fixed_case_studies.covariance_comparison import compare, config, run
from fixed_case_studies.run_pipeline import CONFIRMATION_CONFIGS
from fixed_case_studies.stocks import config as stocks
from fixed_case_studies.stocks import runner

REPO_ROOT = Path(__file__).resolve().parents[1]
INTEGRATION_BRANCH = "vangja_loop_20261018"
CHANGED_TWIN_FIELDS = {"name", "description", "tune_method"}


def _resolved_base_sha() -> str:
    """``git merge-base HEAD vangja_loop_20261018``, as run.py:347 resolves it.

    Deliberately an independent call rather than ``run._git``: the test must
    red if the planner records any base other than the live merge-base, so the
    expectation follows the repository state instead of a frozen sha (T-025).
    """
    import subprocess

    completed = subprocess.run(
        ["git", "merge-base", "HEAD", INTEGRATION_BRANCH],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def _assert_planner_base(manifest: dict) -> None:
    resolved = _resolved_base_sha()
    assert manifest["base_sha"] == resolved, (
        f"planner base_sha {manifest['base_sha']!r} != merge-base {resolved!r}"
    )


@pytest.fixture(scope="module")
def cells():
    return config.expected_cells()


def test_two_twins_are_field_identical_apart_from_three_fields():
    assert tuple(config.MARGINAL_CONFIGS) == config.JOINT_CONFIGS
    for joint, twin in config.MARGINAL_CONFIGS.items():
        comparator = stocks.CONFIGS[joint]
        assert twin.name == f"{joint}_marginal"
        assert twin.tune_method == "parametric"
        assert comparator.tune_method == "prior_from_idata"
        joint_fields = {
            key: value
            for key, value in __import__("dataclasses").asdict(comparator).items()
            if key not in CHANGED_TWIN_FIELDS
        }
        twin_fields = {
            key: value
            for key, value in __import__("dataclasses").asdict(twin).items()
            if key not in CHANGED_TWIN_FIELDS
        }
        assert twin_fields == joint_fields
        assert set(twin_fields) == set(joint_fields)


def test_twins_are_outside_every_selection_matrix():
    twin_names = {twin.name for twin in config.MARGINAL_CONFIGS.values()}
    assert twin_names == {"seasonal_reg_on_marginal", "transfer_only_marginal"}
    assert not (twin_names & set(stocks.CONFIGS))
    assert not (twin_names & set(stocks.MAIN_MATRIX))
    assert not (twin_names & set(stocks.TARGETED))
    assert not (twin_names & set(CONFIRMATION_CONFIGS))
    assert stocks.SELECTED_CONFIG not in twin_names
    assert stocks.SELECTED_CONFIG == "seasonal_reg_on"
    # The frozen finalist pairs are untouched.
    assert stocks.FINALIST_PAIRS == [
        ("seasonal_reg_on", "no_transfer"),
        ("transfer_only", "target_only"),
    ]


def test_frozen_registry_sha256_is_unchanged():
    assert config.verify_frozen_registry() == config.FROZEN_STOCKS_CONFIG_SHA256
    assert (
        config.FROZEN_STOCKS_CONFIG_SHA256
        == "c7b13167a94ea50128c119158e4a013f4f17575e21ce2d3eaa93c17e9a270c52"
    )


def test_joint_config_indices_still_match_the_confirmation_order():
    for joint, index in config.JOINT_CONFIG_INDEX.items():
        assert CONFIRMATION_CONFIGS.index(joint) == index


def test_cells_are_48_unique_deterministic_and_seed_paired(cells):
    assert len(cells) == 48
    assert len(config.origins()) == 24
    assert len({cell["marginal_tag"] for cell in cells}) == 48
    assert len({cell["joint_tag"] for cell in cells}) == 48
    assert cells == config.expected_cells()  # deterministic enumeration

    # Every twin reuses its comparator's frozen seed, for all 24 origins.
    for origin_index, origin in enumerate(config.origins()):
        by_joint = {
            cell["joint_config"]: cell
            for cell in cells
            if cell["origin"] == origin
        }
        assert set(by_joint) == set(config.JOINT_CONFIGS)
        for joint, cell in by_joint.items():
            assert cell["origin_index"] == origin_index
            assert cell["seed"] == config.target_seed(origin_index, joint)
            assert cell["seed"] == runner.seed_for(
                origin_index, CONFIRMATION_CONFIGS.index(joint)
            )
            assert cell["marginal_config"] == config.marginal_name(joint)
            assert cell["joint_tag"] == common.uncertainty_tag(
                config=joint, origin=origin, seed=cell["seed"]
            )
            assert cell["marginal_tag"] == common.uncertainty_tag(
                config=config.marginal_name(joint),
                origin=origin,
                seed=cell["seed"],
            )
    # Spot-check the two documented seeds of the first origin.
    first = {(c["joint_config"]): c for c in cells if c["origin"] == "2023-01-01"}
    assert first["seasonal_reg_on"]["seed"] == 42
    assert first["transfer_only"]["seed"] == 44


def test_marginal_tags_do_not_collide_with_the_sealed_section11_tags(cells):
    import csv

    path = config.SECTION11_DIR / "index.csv"
    with path.open(newline="") as handle:
        sealed = {row["tag"] for row in csv.DictReader(handle)}
    marginal = {cell["marginal_tag"] for cell in cells}
    assert marginal & sealed == set()
    # The joint tags *are* in the sealed index, so the comparison reads real
    # recorded cells rather than invented names.
    joint = {cell["joint_tag"] for cell in cells}
    assert joint and joint <= sealed


def test_source_cache_digests_are_the_sealed_24(cells):
    digests = config.source_cache_digests()
    assert len(digests) == 24
    for origin in config.origins():
        stem = config.source_stem(origin)
        assert stem in digests
        entry = digests[stem]
        assert len(entry["pkl_sha256"]) == 64
        assert len(entry["t_scale_sha256"]) == 64
        assert len(entry["fit_info_sha256"]) == 64
        assert entry["bytes"] > 0
    for cell in cells:
        assert cell["source_stem"] in digests


def test_joint_artifact_digests_cover_all_joint_cells(cells):
    digests = config.joint_artifact_digests()
    for cell in cells:
        entry = digests[cell["joint_tag"]]
        assert len(entry["units"]["sha256"]) == 64
        assert len(entry["transferred_prior"]["sha256"]) == 64
        assert entry["units"]["n_units"] > 0


def test_design_digest_is_frozen():
    digest = config.design_sha256()
    stored = (config.DESIGN_SHA_PATH).read_text().split()[0]
    assert digest == stored
    assert (config.DESIGN_PATH).read_text().count("PROTOCOL") > 0


def test_planner_writes_only_under_out_dir_and_never_fits(tmp_path):
    created = run.main(["--plan", "--out", str(tmp_path)])
    assert created == 0
    written = sorted(
        str(path.relative_to(tmp_path))
        for path in tmp_path.rglob("*")
        if path.is_file()
    )
    assert written == ["plan.json", "plan_manifest.json"]

    plan = json.loads((tmp_path / "plan.json").read_text())
    manifest = json.loads((tmp_path / "plan_manifest.json").read_text())

    assert plan["schema"] == run.SCHEMA
    assert plan["status"] == "planned_not_run"
    assert plan["design_sha256"] == config.design_sha256()
    assert plan["counts"] == {"origins": 24, "joint_configs": 2, "marginal_cells": 48}
    assert len(plan["cells"]) == 48
    assert plan["endpoint"]["bootstrap"]["n_iter"] == 2000
    assert plan["endpoint"]["bootstrap"]["seed"] == 0
    assert plan["covariance_summary"]["meaningful_covariance_rule"][
        "max_abs_offdiag_at_least"
    ] == compare.MEANINGFUL_MAX_ABS_OFFDIAG
    assert plan["covariance_summary"]["meaningful_covariance_rule"][
        "expected_origins"
    ] == 24
    assert plan["covariance_summary"]["source_usability_gate"]["thresholds"] == (
        compare.SOURCE_USABILITY_THRESHOLDS
    )
    assert "75%" in plan["covariance_summary"]["source_usability_gate"]["rule"]
    computed = run.diagnostics_summary()
    gate = plan["covariance_summary"]["source_usability_gate"]["committed_diagnostics"]
    for key, value in computed.items():
        assert gate[key] == pytest.approx(value), key
    assert gate["n_sources"] == 24
    assert gate["n_sources_passing_gate"] == 0
    assert set(plan["classification"]["keys"]) == set(
        compare.CLASSIFICATION_LABELS
    )
    assert plan["classification"]["main_reachable"] is False
    assert "seasonal_reg_on" in plan["non_selection"]

    # Gate-shaped manifest: design digest, code head, frozen input digests.
    assert manifest["design_sha256"] == config.design_sha256()
    assert manifest["task_id"] == "T-023"
    assert manifest["status"] == "planned_not_run"
    assert len(manifest["code_head_sha"]) == 40
    _assert_planner_base(manifest)
    assert manifest["inputs"]["design"]["sha256"] == config.design_sha256()
    assert (
        manifest["inputs"]["stocks_config"]["sha256"]
        == config.FROZEN_STOCKS_CONFIG_SHA256
    )
    assert manifest["counts"]["marginal_cells"] == 48
    assert "fit any model" in manifest["does_not"]
    # Nothing in the manifest claims a result.
    assert "classification" not in manifest
    assert "results" not in manifest


def test_base_sha_assertion_reds_on_a_stale_planner_value(tmp_path, monkeypatch):
    """The derived expectation still bites: a stale recorded base is rejected.

    The stale sha is the pre-PR-041 pin T-025 removed; here it is a mutation
    input, never an expectation.
    """
    stale = "0a47824c8ccffa3367248c1151e3ed22e2f649bc"
    real_git = run._git

    def stale_base(*args: str) -> str:
        if args[:2] == ("merge-base", "HEAD"):
            return stale
        return real_git(*args)

    monkeypatch.setattr(run, "_git", stale_base)
    assert run.main(["--plan", "--out", str(tmp_path)]) == 0
    manifest = json.loads((tmp_path / "plan_manifest.json").read_text())
    assert manifest["base_sha"] == stale
    with pytest.raises(AssertionError, match="planner base_sha"):
        _assert_planner_base(manifest)


def test_planner_has_no_fitting_mode():
    with pytest.raises(SystemExit):
        run.main([])
    with pytest.raises(SystemExit):
        run.main(["--run"])


def test_documented_planner_cli_runs_from_the_repo_root(tmp_path):
    """The exact command in DESIGN.md/README/plan_manifest must work.

    ``uv run python fixed_case_studies/covariance_comparison/run.py`` is a
    script invocation: without the repo-root bootstrap it cannot import
    ``fixed_case_studies`` (the critic's R1).  Run it exactly as documented.
    """
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            "fixed_case_studies/covariance_comparison/run.py",
            "--plan",
            "--out",
            str(tmp_path),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "planned 48 marginal cells" in completed.stdout
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["counts"]["marginal_cells"] == 48
    assert sorted(
        str(path.relative_to(tmp_path))
        for path in tmp_path.rglob("*")
        if path.is_file()
    ) == ["plan.json", "plan_manifest.json"]


# ---------------------------------------------------------------------------
# compare.py: pre-declared pairing/aggregation/covariance/classification rules
# ---------------------------------------------------------------------------


def _units(config_name: str, rel_mae: list, excluded: list, seed: int = 42):
    return pd.DataFrame(
        {
            "series": [f"S{index}" for index in range(len(rel_mae))],
            "origin": ["2023-01-01"] * len(rel_mae),
            "config": [config_name] * len(rel_mae),
            "rel_mae": rel_mae,
            "excluded": excluded,
            "seed": [seed] * len(rel_mae),
        }
    )


def test_pairing_uses_marginal_minus_joint_and_counts_exclusions():
    joint = _units("seasonal_reg_on", [1.0, 2.0, 0.5, 0.7], [False, False, True, False])
    marginal = _units(
        "seasonal_reg_on_marginal", [0.8, 2.2, 0.4, np.nan], [False, False, False, False]
    )
    paired, counts = compare.pair_arms(joint, marginal)

    assert counts["n_joint_rows"] == 4
    assert counts["n_marginal_rows"] == 4
    assert counts["n_joint_excluded"] == 1
    assert counts["n_marginal_excluded"] == 0
    assert counts["n_paired"] == 2
    assert counts["n_joint_only"] == 1  # S3 excluded in joint, S4 non-finite
    assert counts["n_marginal_only"] == 1  # S2 excluded only in joint
    assert list(paired["series"]) == ["S0", "S1"]
    assert list(paired[compare.DIFF_COLUMN]) == pytest.approx([-0.2, 0.2])
    assert set(paired["origin_block"]) == {"2023-H1"}


def test_pairing_refuses_different_origins_or_seeds():
    joint = _units("seasonal_reg_on", [1.0], [False])
    marginal = _units("seasonal_reg_on_marginal", [0.9], [False])
    other_origin = marginal.copy()
    other_origin["origin"] = "2023-02-01"
    with pytest.raises(ValueError, match="different origins"):
        compare.pair_arms(joint, other_origin)
    other_seed = marginal.copy()
    other_seed["seed"] = 142
    with pytest.raises(ValueError, match="reuse the joint comparator"):
        compare.pair_arms(joint, other_seed)


def test_summary_reports_median_and_descriptive_bootstrap():
    joint = _units(
        "seasonal_reg_on", [1.0, 2.0, 0.5, 0.7, 0.9, 1.1], [False] * 6
    )
    marginal = _units(
        "seasonal_reg_on_marginal",
        [0.8, 2.2, 0.4, 0.7, 1.2, 1.2],
        [False] * 6,
    )
    paired, _ = compare.pair_arms(joint, marginal)
    summary = compare.summarize_pairs(paired, n_iter=40, seed=0)

    assert summary["n_iter"] == 40
    assert summary["block_by"] == "half_year"
    assert summary["diff_definition"].startswith("rel_mae(marginal)")
    assert summary["pooled"]["n_units"] == 6
    assert summary["pooled"]["median_diff_rel_mae"] == pytest.approx(
        float(np.median([-0.2, 0.2, -0.1, 0.0, 0.3, 0.1]))
    )
    assert set(summary["pooled"]["bootstrap"]) == {
        "n_iter",
        "median_diff",
        "ci_2p5",
        "ci_97p5",
        "prop_diff_lt_0",
    }
    assert set(summary["by_twin"]) == {"seasonal_reg_on_marginal"}
    assert summary["by_twin"]["seasonal_reg_on_marginal"]["n_units"] == 6
    assert set(summary["by_origin"]) == {"2023-01-01"}
    assert summary["pooled"]["median_joint_rel_mae_paired"] == pytest.approx(
        float(np.median([1.0, 2.0, 0.5, 0.7, 0.9, 1.1]))
    )
    assert summary["pooled"]["median_marginal_rel_mae_paired"] == pytest.approx(
        float(np.median([0.8, 2.2, 0.4, 0.7, 1.2, 1.2]))
    )
    assert summary["sign_disagreement_across_twins"] is False
    # practical_gain requires both twins; a one-twin frame is not a gain
    # (the dedicated test covers the two-twin rule).
    assert compare.practical_forecasting_gain(summary) is False


def test_practical_gain_requires_both_twins_positive():
    summary = {
        "pooled": {"median_diff_rel_mae": 0.1},
        "by_twin": {
            "seasonal_reg_on_marginal": {"median_diff_rel_mae": 0.2},
            "transfer_only_marginal": {"median_diff_rel_mae": -0.01},
        },
    }
    assert compare.practical_forecasting_gain(summary) is False
    summary["by_twin"]["transfer_only_marginal"]["median_diff_rel_mae"] = 0.0
    assert compare.practical_forecasting_gain(summary) is False
    summary["by_twin"]["transfer_only_marginal"]["median_diff_rel_mae"] = 0.05
    assert compare.practical_forecasting_gain(summary) is True
    summary["by_twin"].pop("transfer_only_marginal")
    assert compare.practical_forecasting_gain(summary) is False


def _prior_payload(correlation, label="prior_from_idata_mvn"):
    alpha = 0.1
    covariance = np.asarray(correlation, dtype=float) * alpha**2
    return {
        "label": label,
        "joint": {
            "correlation": np.asarray(correlation, dtype=float).tolist(),
            "covariance": covariance.tolist(),
            "mean": [0.0] * len(correlation),
            "sd": [alpha] * len(correlation),
            "size": len(correlation),
        },
        "variables": {
            "lt_0 - slope": {
                "correlation": [[1.0]],
                "covariance": [[alpha**2]],
                "mean": [0.0],
                "sd": [alpha],
            }
        },
    }


def test_covariance_quantiles_and_meaningful_rule():
    meaningful = _prior_payload([[1.0, 0.4, 0.2], [0.4, 1.0, 0.1], [0.2, 0.1, 1.0]])
    weak = _prior_payload([[1.0, 0.05, 0.02], [0.05, 1.0, 0.01], [0.02, 0.01, 1.0]])
    summary = compare.prior_correlation_quantiles([meaningful, weak])
    assert summary["n_priors"] == 2
    joint = summary["joint"]
    assert joint["n_pairs"] == 6  # 3 off-diagonal pairs x 2 priors
    assert joint["max_abs_offdiag"] == pytest.approx(0.4)
    assert joint["median_abs_offdiag"] == pytest.approx(
        float(np.median([0.4, 0.2, 0.1, 0.05, 0.02, 0.01]))
    )
    assert joint["quantiles_abs_offdiag"]["q0"] == pytest.approx(0.01)
    assert joint["prop_abs_offdiag_ge_0p30"] == pytest.approx(1 / 6)
    assert "lt_0 - slope" in summary["per_variable"]
    # Mixed pool: max 0.4 but median < 0.10 -> not meaningful.
    assert compare.meaningful_covariance(summary) is False
    strong = compare.prior_correlation_quantiles(
        [_prior_payload([[1.0, 0.4], [0.4, 1.0]])]
    )
    assert compare.meaningful_covariance(strong) is True
    empty = compare.prior_correlation_quantiles(
        [_prior_payload([[1.0]])]
    )
    assert compare.meaningful_covariance(empty) is False


def _diagnostics(usable: bool) -> dict:
    if usable:
        return {
            "max_r_hat": 1.001,
            "min_ess_bulk": 1200.0,
            "min_ess_tail": 900.0,
            "min_bfmi": 0.8,
            "n_divergences": 0,
            "n_max_tree_depth_hits": 0,
        }
    return {
        "max_r_hat": 1.28,
        "min_ess_bulk": 5.87,
        "min_ess_tail": 10.7,
        "min_bfmi": 1.04,
        "n_divergences": 0,
        "n_max_tree_depth_hits": 985,
    }


def test_source_usability_gate_uses_the_project_thresholds():
    assert compare.source_is_usable(_diagnostics(True)) is True
    assert compare.source_is_usable(_diagnostics(False)) is False
    assert compare.source_is_usable(None) is False
    assert compare.source_is_usable({}) is False
    broken = _diagnostics(True)
    del broken["min_ess_bulk"]
    assert compare.source_is_usable(broken) is False
    # The frozen gate is strict: the boundary values are NOT usable.
    for key, value in (
        ("max_r_hat", 1.01),
        ("min_ess_bulk", 400.0),
        ("min_ess_tail", 400.0),
        ("min_bfmi", 0.3),
    ):
        boundary = _diagnostics(True)
        boundary[key] = value
        assert compare.source_is_usable(boundary) is False, key
    assert compare.SOURCE_USABILITY_THRESHOLDS == {
        "max_r_hat": 1.01,
        "min_ess_bulk": 400.0,
        "min_ess_tail": 400.0,
        "min_bfmi": 0.3,
        "max_divergences": 0,
        "max_tree_depth_hits": 0,
    }


def test_per_origin_covariance_gates_on_source_usability(monkeypatch):
    strong = _prior_payload([[1.0, 0.4, 0.2], [0.4, 1.0, 0.1], [0.2, 0.1, 1.0]])
    weak = _prior_payload([[1.0, 0.05], [0.05, 1.0]])
    origins = ["2023-01-01", "2023-02-01", "2023-03-01", "2023-04-01"]
    monkeypatch.setattr(config, "origins", lambda: origins)
    summary = compare.per_origin_covariance(
        {
            "2023-01-01": strong,
            "2023-02-01": weak,
            "2023-03-01": strong,
            "2023-04-01": strong,
        },
        {
            "2023-01-01": _diagnostics(True),
            "2023-02-01": _diagnostics(True),
            "2023-03-01": _diagnostics(True),
            "2023-04-01": _diagnostics(False),
        },
    )
    assert summary["n_origins"] == 4
    assert summary["n_sources_usable"] == 3
    assert summary["n_origins_meaningful"] == 2
    assert summary["covariance_usable"] is True  # 3/4 = 75% >= 75%
    assert summary["covariance_meaningful"] is True  # 2/4 = 50%
    assert summary["per_origin"]["2023-01-01"]["counts_toward_covariance"] is True
    assert summary["per_origin"]["2023-03-01"]["counts_toward_covariance"] is True
    assert summary["per_origin"]["2023-04-01"]["source_usable"] is False
    assert summary["per_origin"]["2023-02-01"]["per_origin_rule_holds"] is False
    assert summary["pooled_joint_quantiles"]["n_pairs"] > 0
    assert summary["expected_origins"] == origins
    assert summary["min_sources_usable_fraction"] == 0.75
    assert summary["min_meaningful_origin_fraction"] == 0.5

    # 2 of 4 usable (50%) is not enough to claim *absence* of covariance.
    half_usable = compare.per_origin_covariance(
        {
            "2023-01-01": strong,
            "2023-02-01": strong,
            "2023-03-01": strong,
            "2023-04-01": strong,
        },
        {
            "2023-01-01": _diagnostics(True),
            "2023-02-01": _diagnostics(True),
            "2023-03-01": _diagnostics(False),
            "2023-04-01": _diagnostics(False),
        },
    )
    assert half_usable["covariance_usable"] is False
    assert half_usable["covariance_meaningful"] is False

    all_unusable = compare.per_origin_covariance(
        {
            "2023-01-01": strong,
            "2023-02-01": strong,
            "2023-03-01": strong,
            "2023-04-01": strong,
        },
        {
            "2023-01-01": _diagnostics(False),
            "2023-02-01": _diagnostics(False),
            "2023-03-01": _diagnostics(False),
            "2023-04-01": _diagnostics(False),
        },
    )
    assert all_unusable["covariance_usable"] is False
    assert all_unusable["covariance_meaningful"] is False


def test_per_origin_covariance_refuses_a_shrunk_denominator():
    """The frozen rule is 12 of the 24 confirmation origins, not half of
    whatever payload set a caller happens to pass (critic N1)."""
    strong = _prior_payload([[1.0, 0.4], [0.4, 1.0]])
    with pytest.raises(ValueError, match="frozen origin set"):
        compare.per_origin_covariance(
            {"2023-01-01": strong},
            {"2023-01-01": _diagnostics(True)},
        )
    # Passing five strong origins must not be accepted as "half".
    with pytest.raises(ValueError, match="frozen origin set"):
        compare.per_origin_covariance(
            {origin: strong for origin in config.origins()[:5]},
            {origin: _diagnostics(True) for origin in config.origins()[:5]},
        )


def test_covariance_summary_refuses_marginal_artifacts():
    with pytest.raises(ValueError, match="prior_from_idata_mvn"):
        compare.prior_correlation_quantiles(
            [_prior_payload([[1.0, 0.4], [0.4, 1.0]], label="parametric_mean_sd")]
        )


def test_classification_mapping_covers_the_four_options():
    # The covariance leg is mandatory; a MAP-only design cannot reach "main".
    assert (
        compare.classify(
            covariance_usable=True,
            covariance_meaningful=True,
            main_supported=True,
        )
        == "main"
    )
    assert (
        compare.classify(covariance_usable=True, covariance_meaningful=True)
        == "secondary"
    )
    assert (
        compare.classify(covariance_usable=True, covariance_meaningful=False)
        == "package_capability_only"
    )
    # Performed but no usable covariance estimate -> no covariance claim,
    # never "package capability only".
    assert (
        compare.classify(covariance_usable=False, covariance_meaningful=False)
        == "no_empirical_claim"
    )
    assert compare.classify(comparison_performed=False) == "no_empirical_claim"
    assert compare.classify() == "no_empirical_claim"
    assert compare.classify(covariance_usable=True) == "no_empirical_claim"
    assert compare.CLASSIFICATION_LABELS == {
        "main": "main contribution",
        "secondary": "secondary contribution",
        "package_capability_only": "package capability only",
        "no_empirical_claim": "no empirical covariance claim",
    }


def test_summary_is_json_serialisable():
    joint = _units("seasonal_reg_on", [1.0, 2.0, 0.5], [False] * 3)
    marginal = _units("seasonal_reg_on_marginal", [0.9, 2.1, 0.4], [False] * 3)
    paired, counts = compare.pair_arms(joint, marginal)
    summary = compare.summarize_pairs(paired, n_iter=20)
    payload = {
        "counts": counts,
        "summary": summary,
        "covariance": compare.prior_correlation_quantiles(
            [_prior_payload([[1.0, 0.4], [0.4, 1.0]])]
        ),
    }
    json.dumps(payload)  # must not raise
