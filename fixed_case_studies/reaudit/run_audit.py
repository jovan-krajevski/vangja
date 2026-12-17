#!/usr/bin/env python
"""Generate the B-03 / T-010 re-audit evidence bundle.

Usage::

    cd $(git rev-parse --show-toplevel)
    uv run python fixed_case_studies/reaudit/run_audit.py --write

The script runs one decisive command per master S1 finding of
``Vangja-project/audit/FINDINGS.md`` §A.1 and writes the raw output to
``fixed_case_studies/reaudit/evidence/<id>.txt``.  It then writes the
status table (JSON + Markdown), the secondary README §2 fix-claims table,
``SHA256SUMS`` and ``MANIFEST.json``.

The judgments (status / disposition / notes) are part of this file, so a
reviewer can see exactly what was asserted and re-run the same commands.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = Path(__file__).resolve().parent
EVIDENCE = BUNDLE / "evidence"


def _main_worktree() -> Path:
    """Locate the main checkout from a linked worktree, without a depth guess."""
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return Path(common).parent if common else ROOT


# Raw long logs are gitignored and live in the main checkout even when the audit
# is generated from a linked worktree.  ``T010_LOGS_DIR`` overrides the default.
LOGS_DIR = Path(
    os.environ.get(
        "T010_LOGS_DIR", str(_main_worktree() / ".pi" / "artifacts" / "tasks" / "T-010" / "logs")
    )
)
DISCRIMINATION = {
    "WS-S-002": "mutation-WS-S-002.txt",
    "WS-S-003": "mutation-WS-S-003.txt",
    "WS-S-005": "mutation-WS-S-005.txt",
    "WS-S-007": "mutation-WS-S-007.txt",
    "WS-S-012": "mutation-WS-S-012.txt",
    "WS-S-001": "s001-paper-vs-code.txt",
    "WS-D-001": "mutation-WS-D-001.txt",
    "WS-I-002": "mutation-WS-I-002.txt",
    "WS-R-001": "mutation-WS-R-001.txt",
    "WS-R-004": "prefix-random_seed-8028c51.txt",
    "WS-R-005": "mutation-WS-R-005.txt",
    "WS-R-015": "mutation-WS-R-015.txt",
}
BASE_SHA = "f95310f609e9431e6ba17487bedd250be6f5e5e1"

# WS-I-011's negative search: the row asserts that no committed study script
# measures a Prophet benchmark.  The command, the checked-in citation set and
# the coverage test all read these constants, so the search space has one
# source of truth.
I011_SEARCH_ROOTS = ("fixed_case_studies", "case_studies")
I011_SEARCH_INCLUDE = "*.py"
I011_SEARCH_EXCLUDE = "reaudit"

# ---------------------------------------------------------------------------
# The 27 master S1 rows (Vangja-project/audit/FINDINGS.md §A.1)
# ---------------------------------------------------------------------------

ROWS = [
    {
        "id": "WS-M-001",
        "title": "Test-set config selection, no validation split; Vangja pool ~1,296x the baseline's",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "grep -n \"no hyperparameter grid\\|no test-horizon\\|SELECTED_CONFIG\\|MAIN_MATRIX\" "
            "fixed_case_studies/stocks/config.py | head -20; echo '---'; "
            "grep -n \"No selection happens\\|SELECTED_CONFIG\\|confirmation-approved\" "
            "fixed_case_studies/stocks/02_run_development.py "
            "fixed_case_studies/stocks/03_run_confirmation.py; echo '---'; "
            "uv run pytest tests/test_reaudit_findings.py::test_m001_no_test_horizon_selection -q"
        ),
        "test": "tests/test_reaudit_findings.py::test_m001_no_test_horizon_selection",
        "notes": (
            "The fixed_case_studies registry is frozen (MAIN_MATRIX has 8 configs, no grid), "
            "development has no selection step, and confirmation may run only SELECTED_CONFIG "
            "after --confirmation-approved. The legacy case_studies grid runners remain as "
            "history and are not the study entry point. The manuscript must state this -> B-05."
        ),
    },
    {
        "id": "WS-M-002",
        "title": "'Prophet'/'TimeSeers' baselines are Vangja components, not the packages",
        "status": "fixed",
        "disposition": "routed:B-05",
        "command": (
            "grep -n \"from vangja\\|import vangja\\|statsmodels\\|prophet\\|timeseers\" "
            "fixed_case_studies/baselines.py; echo '---'; "
            "grep -n \"BASELINE_DESCRIPTIONS\" -A 12 fixed_case_studies/baselines.py; echo '---'; "
            "uv run pytest tests/test_reaudit_findings.py::test_m002_baselines_are_not_vangja_arms -q"
        ),
        "test": "tests/test_reaudit_findings.py::test_m002_baselines_are_not_vangja_arms",
        "notes": (
            "The replacement study uses model-free/classical baselines (persistence, drift, "
            "seasonal naive, rolling mean, ARIMA/Holt-Winters via statsmodels) and drops the "
            "legacy 'Prophet'/'TimeSeers' Vangja regressions. The local manuscript still needs "
            "the corrected labels -> B-05."
        ),
    },
    {
        "id": "WS-M-003",
        "title": "Abstract omits classical baseline beats Vangja on stocks; 'persistence' framing inaccurate",
        "status": "fixed",
        "disposition": "routed:B-05",
        "command": (
            "uv run pytest "
            "tests/test_fixed_case_studies.py::TestBaselineUnitMetrics::test_schema_matches_unit_metrics -q; "
            "echo '---'; grep -n \"baseline\\|baselines\" fixed_case_studies/stocks/05_report.py | head -12; "
            "echo '---'; grep -n \"baselines\" fixed_case_studies/README.md | head -6"
        ),
        "test": "tests/test_fixed_case_studies.py::TestBaselineUnitMetrics::test_schema_matches_unit_metrics",
        "notes": (
            "All baselines are scored on the identical unit schema and aggregated with the "
            "Vangja arms; the new study cannot report a Vangja headline without the baseline "
            "table beside it. The abstract/body text is local-only -> B-05."
        ),
    },
    {
        "id": "WS-M-004",
        "title": "Smart-home headlines from per-series test-set selection; best configs differ",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run python -c \"from fixed_case_studies.stocks import config as s; "
            "from fixed_case_studies.smart_home import config as h; "
            "print('stocks MAIN_MATRIX', len(s.MAIN_MATRIX), s.MAIN_MATRIX); "
            "print('smart_home MAIN_MATRIX', len(h.MAIN_MATRIX), h.MAIN_MATRIX)\"; "
            "echo '---'; grep -rn \"best per-series\\|per-series best\\|argmin\\|argmax\" "
            "fixed_case_studies/stocks/*.py fixed_case_studies/smart_home/*.py | head; echo '---'; "
            "uv run pytest tests/test_reaudit_findings.py::test_m004_one_frozen_config_per_study -q"
        ),
        "test": "tests/test_reaudit_findings.py::test_m004_one_frozen_config_per_study",
        "notes": (
            "Each study has one frozen configuration registry and one SELECTED_CONFIG; there is "
            "no per-appliance / per-series best table in the new suite. The legacy per-series "
            "tables remain in the archive and the local manuscript -> B-05."
        ),
    },
    {
        "id": "WS-M-005",
        "title": "No CIs, SDs, paired tests, or multiplicity correction anywhere",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest "
            "tests/test_fixed_case_studies.py::TestPairedComparison::test_paired_differences_and_bootstrap -q; "
            "echo '---'; grep -n \"def paired_transfer_comparison\" -A 25 fixed_case_studies/common.py | head -30"
        ),
        "test": "tests/test_fixed_case_studies.py::TestPairedComparison::test_paired_differences_and_bootstrap",
        "notes": (
            "The new suite reports paired per-unit differences, a paired block bootstrap CI, "
            "the share of units improved and the negative-transfer rate. The frozen design has "
            "no grid, so the multiplicity problem of the original 2,592-config selection is gone."
        ),
    },
    {
        "id": "WS-M-006",
        "title": "Furnace MAPEs 85%-391% degenerate; drive the '78% reduction' headline + selection",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest "
            "tests/test_fixed_case_studies.py::TestDenominatorRule::test_near_zero_persistence_excluded -q; "
            "echo '---'; grep -n \"epsilon\\|relative_mae\\|median\" fixed_case_studies/common.py | head -15"
        ),
        "test": "tests/test_fixed_case_studies.py::TestDenominatorRule::test_near_zero_persistence_excluded",
        "notes": (
            "The study metric is Relative MAE vs persistence with the frozen epsilon=1e-3 "
            "denominator exclusion and a median aggregate; near-zero-denominator units are "
            "excluded and counted, not turned into inflated MAPEs."
        ),
    },
    {
        "id": "WS-M-007",
        "title": "'All experiments reproducible' claim not supported as stated (paper angle)",
        "status": "fixed",
        "disposition": "routed:B-05",
        "command": (
            "uv run pytest tests/test_run_pipeline.py::test_executed_stage_is_evidence -q; "
            "echo '---'; grep -n \"commit\\|data_hash\\|environment\\|manifest\" "
            "fixed_case_studies/run_pipeline.py | head -20; echo '---'; "
            "grep -n \"commit\\|data_hash\" fixed_case_studies/common.py | head -10"
        ),
        "test": "tests/test_run_pipeline.py::test_executed_stage_is_evidence",
        "notes": (
            "The pipeline writes a manifest with commit, data hash, environment and per-stage "
            "records; dry runs and no-op resumes are refused as evidence. The manuscript claim "
            "itself is local-only -> B-05."
        ),
    },
    {
        "id": "WS-S-001",
        "title": "'Parametric' transfer uses the posterior MEAN, not the MAP/mode the paper argues for",
        "status": "still-open",
        "disposition": "routed:B-05",
        "command": (
            "grep -n \"slope_mean = slope_samples.mean()\\|beta_mean =\\|mu = float\" "
            "src/vangja/components/linear_trend.py src/vangja/components/fourier_seasonality.py "
            "src/vangja/components/flat_trend.py | head -12; echo '---'; "
            "grep -n \"posterior mean\\|posterior-moment matching\\|MAP\" "
            "src/vangja/components/linear_trend.py fixed_case_studies/README.md | head -10"
        ),
        "test": "",
        "notes": (
            "The code documents and uses posterior mean/std (moment matching); the local "
            "manuscript still says posterior mode. The project's chosen resolution is to "
            "describe parametric transfer as posterior-moment matching (fixed_case_studies/"
            "README.md manuscript-corrections item 2), which is a paper change -> B-05. No src "
            "change was made; changing the code to a sample mode would change the transfer prior "
            "without a statistical justification."
        ),
    },
    {
        "id": "WS-S-002",
        "title": "LinearTrend transfer-loss sign/form wrong in 2/3 pooling modes (anti-regularizer)",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest tests/test_regularization.py::TestTrendRegularization -q; echo '---'; "
            "grep -n \"slope_key} - loss\" -A 4 src/vangja/components/linear_trend.py"
        ),
        "test": "tests/test_regularization.py::TestTrendRegularization::test_complete_negative_quadratic_sign_and_form",
        "notes": (
            "All three pooling modes now add -loss_factor * sqr(slope - transferred_slope). "
            "Discrimination: a mutation that restores the historical +abs / +sqr form makes the "
            "cited test fail (transcript in .pi/artifacts/tasks/T-010/logs/)."
        ),
    },
    {
        "id": "WS-S-003",
        "title": "FourierSeasonality lam inconsistent across pooling modes (~22x) & undocumented",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest tests/test_regularization.py::TestSeasonalRegularizationScale -q; "
            "echo '---'; grep -n \"lam = \" -A 4 src/vangja/components/fourier_seasonality.py"
        ),
        "test": "tests/test_regularization.py::TestSeasonalRegularizationScale::test_consistency_across_pooling_modes",
        "notes": (
            "The seasonal potential is the per-grid-point energy difference 1/n_t * "
            "min(0, ||old||^2 - ||new||^2), identical in complete/partial/individual pooling. "
            "Discrimination: restoring the historical lam is caught by the cited test."
        ),
    },
    {
        "id": "WS-S-005",
        "title": "fit() exposes no target_accept; NUTS stuck at the default 0.8",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest "
            "tests/test_time_series.py::TestFitSeedsAndSamplerDispatch::test_target_accept_default_none_means_no_kwarg -q; "
            "echo '---'; grep -n \"target_accept\" src/vangja/time_series.py | head -12"
        ),
        "test": "tests/test_time_series.py::TestFitSeedsAndSamplerDispatch::test_target_accept_default_none_means_no_kwarg",
        "notes": (
            "fit(target_accept=...) exists and is threaded to the nuts backend; None keeps the "
            "backend default. A pre-fix probe at 8028c51 raises TypeError (archived)."
        ),
    },
    {
        "id": "WS-S-006",
        "title": "Headline numbers are MAP point estimates, not Bayesian posteriors",
        "status": "fixed",
        "disposition": "routed:B-05",
        "command": (
            "uv run pytest tests/test_reaudit_findings.py::test_s006_map_estimates_are_labelled -q; "
            "uv run pytest tests/test_fixed_case_studies.py::test_stocks_run_cell_does_not_materialize_dense_inverse_hessian -q; "
            "echo '---'; grep -n \"MAP is a point estimate\" fixed_case_studies/README.md; "
            "grep -n \"method: str = .mapx.\" fixed_case_studies/stocks/runner.py; "
            "grep -n \"fit_info\" fixed_case_studies/common.py | head"
        ),
        "test": "tests/test_reaudit_findings.py::test_s006_map_estimates_are_labelled",
        "notes": (
            "The study still uses MAP for the target point forecasts, but it says so explicitly "
            "and records the MAP optimizer diagnostics in every cell manifest; the behavioural "
            "test test_stocks_run_cell_does_not_materialize_dense_inverse_hessian exercises that "
            "path. The manuscript must keep the disclosure -> B-05. Calibration numbers are a "
            "separate gap (WS-S-010)."
        ),
    },
    {
        "id": "WS-S-007",
        "title": "No MCMC diagnostics for case-study models; the only NUTS run failed its thresholds",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest "
            "tests/test_time_series.py::TestMcmcDiagnosticsInFitInfo::test_nuts_fit_records_diagnostics_in_fit_info -q; "
            "echo '---'; grep -n \"mcmc_diagnostics\\|max_r_hat\\|n_divergences\" "
            "src/vangja/time_series.py | head -12"
        ),
        "test": "tests/test_time_series.py::TestMcmcDiagnosticsInFitInfo::test_nuts_fit_records_diagnostics_in_fit_info",
        "notes": (
            "This PR adds an mcmc_diagnostics block (R-hat max, ESS bulk/tail min, divergences, "
            "tree depth, E-BFMI, chains/draws) to fit_info for every MCMC fit; the cell manifest "
            "already copies fit_info. Pre-existing T-008/T-009 runs predate the field and must "
            "report diagnostics from the confirmation re-run (T-001/B-05)."
        ),
    },
    {
        "id": "WS-S-008",
        "title": "Stocks context ADVI (case study) vs NUTS (workflow); mean-field loses correlations",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest tests/test_reaudit_findings.py::test_s008_confirmation_uses_nuts_source -q; "
            "echo '---'; grep -n \"source-method\\|default=.nuts.\\|default=.advi.\" "
            "fixed_case_studies/stocks/02_run_development.py fixed_case_studies/stocks/03_run_confirmation.py; "
            "echo '---'; grep -n \"method=.nuts.\\|method=.advi.\\|development screening only\" "
            "fixed_case_studies/stocks/runner.py | head"
        ),
        "test": "tests/test_reaudit_findings.py::test_s008_confirmation_uses_nuts_source",
        "notes": (
            "Confirmation fits the context with NUTS (nutpie) so the transferred posterior has "
            "real covariance; ADVI is confined to development screening and is labelled as such. "
            "The confirmation run itself is B-01 / the human confirmation gate."
        ),
    },
    {
        "id": "WS-S-010",
        "title": "MAP 'uncertainty' is a Prophet-style heuristic; no calibration reported",
        "status": "still-open",
        "disposition": "routed:B-05",
        "command": (
            "grep -n \"n_train = len(self.data)\\|MAP / MAPX: residual-calibrated\" "
            "src/vangja/time_series.py docs/source/uncertainty.md; echo '---'; "
            "ls fixed_case_studies/stocks/06_covariance_transfer.py "
            "fixed_case_studies/stocks/07_calibration.py 2>&1; echo '---'; "
            "grep -n \"07_calibration\\|06_covariance\" fixed_case_studies/README.md"
        ),
        "test": "",
        "notes": (
            "The MAP interval branch is still the documented residual-calibrated heuristic, and "
            "the calibration/covariance scripts promised by fixed_case_studies/README.md §3.9-3.10 "
            "are not implemented (the README now marks them planned). Reporting empirical "
            "coverage/CRPS needs a fitted probe and is B-05/B-01 work. The related S2 mismatches "
            "are named but not re-adjudicated here: docs/source/uncertainty.md:117 says n is "
            "per-group while src/vangja/time_series.py uses pooled len(self.data), and :128 "
            "asserts 'Residual-calibrated' without a measurement."
        ),
    },
    {
        "id": "WS-S-012",
        "title": "main (PyPI) vs stocks_use_case slope transfer formula differ",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest tests/test_regularization.py::TestSlopeTransferDefinition -q; echo '---'; "
            "grep -n \"delta_side == .left.\\|sum(axis=-1)\\|end-of-history\" -B 2 -A 3 "
            "src/vangja/components/linear_trend.py | head -30"
        ),
        "test": "tests/test_regularization.py::TestSlopeTransferDefinition::test_right_side_transfers_base_slope",
        "notes": (
            "The transferred quantity is now defined once as the end-of-history slope: raw slope "
            "under delta_side='right' (the paper branch's behaviour) and slope + sum(delta) under "
            "'left'. The historical main-only +delta-under-right hack is gone. Discrimination: "
            "restoring it makes test_right_side_transfers_base_slope fail."
        ),
    },
    {
        "id": "WS-D-001",
        "title": "MAPE has no zero/near-zero safeguard; Furnace MAPEs drive headline + selection",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest tests/test_utils.py::TestRelativeMAE::test_epsilon_excludes_near_zero_denominator -q; "
            "echo '---'; grep -n \"mean_absolute_percentage_error\" src/vangja/utils.py; "
            "grep -n \"def relative_mae\" -A 10 src/vangja/utils.py | head -14"
        ),
        "test": "tests/test_utils.py::TestRelativeMAE::test_epsilon_excludes_near_zero_denominator",
        "notes": (
            "The study metric is the epsilon-guarded Relative MAE, not sklearn MAPE; the near-zero "
            "denominator is excluded and counted. The legacy metrics() helper still exposes an "
            "unguarded MAPE for backward compatibility but is not used for selection or headline "
            "numbers in the new suite."
        ),
    },
    {
        "id": "WS-I-002",
        "title": "NUTS dispatch passes both step=pm.NUTS() and nuts_sampler; 3/4 backends unusable",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest tests/test_time_series.py::TestFitSeedsAndSamplerDispatch -q; echo '---'; "
            "grep -n \"nuts_sampler=nuts_sampler\\|step=step\\|nuts_sampler_kwargs\\|blackjax\" "
            "src/vangja/time_series.py | head -12"
        ),
        "test": "tests/test_time_series.py::TestFitSeedsAndSamplerDispatch::test_nuts_uses_backend_sampler_without_explicit_step",
        "notes": (
            "The NUTS branch passes nuts_sampler and never an explicit step; metropolis/"
            "demetropolisz keep their explicit PyMC step; blackjax is rejected with a clear "
            "error because PyMC 6.4's wrapper is incompatible with blackjax>=1.5."
        ),
    },
    {
        "id": "WS-I-011",
        "title": "'Faster than Prophet' README claim not benchmarked against Prophet",
        "status": "still-open",
        "disposition": "routed:B-10",
        "command": (
            "grep -n \"significantly faster than fitting sequentially with Facebook Prophet\" README.md; "
            "echo '---'; grep -rn \"perf_counter\\|timeit\\|elapsed\\|import prophet\" "
            f"--include='{I011_SEARCH_INCLUDE}' --exclude-dir={I011_SEARCH_EXCLUDE} "
            f"{' '.join(f'{root}/' for root in I011_SEARCH_ROOTS)} | LC_ALL=C sort; "
            "echo '---'; "
            "grep -n \"Vangja vs Facebook Prophet\" -A 8 README.md | head -12"
        ),
        "test": "",
        "notes": (
            "README.md:17/63 still makes the claim and no committed benchmark runs Prophet; the "
            "only timing evidence is Vangja-vs-Vangja and CPU-vs-GPU. This is a public README/"
            "packaging claim -> B-10."
        ),
    },
    {
        "id": "WS-R-001",
        "title": "PyMC not a declared dependency; the sampler stack floats on every install",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest tests/test_reaudit_findings.py::test_r001_pymc_is_a_declared_dependency -q; "
            "echo '---'; grep -n \"pymc\\|numpy\\|numba\\|jax\" pyproject.toml | head -12; echo '---'; "
            "git ls-tree HEAD uv.lock"
        ),
        "test": "tests/test_reaudit_findings.py::test_r001_pymc_is_a_declared_dependency",
        "notes": (
            "pyproject declares pymc[nutpie]~=6.4 plus bounded numpy/numba/jax, and uv.lock is "
            "committed as the resolver closure. The historical transitive PyMC with no bound is "
            "gone."
        ),
    },
    {
        "id": "WS-R-003",
        "title": "Singularity container pins Docker+Python but NOT PyMC or JAX",
        "status": "retired",
        "disposition": "closed:T-010",
        "command": (
            "git ls-tree 8028c51 case_studies/singularity.def case_studies/singularity_gpu.def; "
            "echo '---'; git ls-tree HEAD case_studies/singularity.def case_studies/singularity_gpu.def; "
            "echo '---'; grep -n \"pymc\\|jax\" case_studies/singularity.def case_studies/singularity_gpu.def | head; "
            "echo '---'; grep -n \"HPC/Singularity is retired\" AGENTS.md; echo '---'; "
            "git ls-tree HEAD uv.lock"
        ),
        "test": "",
        "notes": (
            "The Singularity/SLURM HPC entry point is retired for this run (AGENTS.md); the "
            "reproduction path is the local run_pipeline.py with the committed uv.lock. The "
            "historical .def files remain as archive and still carry the old floating pins, but "
            "they are not the current entry point; rebuilding them is not part of this study."
        ),
    },
    {
        "id": "WS-R-004",
        "title": "No random seed anywhere - fit(), runners, SLURM, container all unseeded",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest tests/test_time_series.py::TestFitSeedsAndSamplerDispatch -q; echo '---'; "
            "grep -n \"random_seed\" src/vangja/time_series.py | head -18; echo '---'; "
            "grep -rn \"BASE_SEED\\|seed_for\" fixed_case_studies/common.py fixed_case_studies/stocks/runner.py | head"
        ),
        "test": "tests/test_time_series.py::TestFitSeedsAndSamplerDispatch::test_mapx_receives_random_seed",
        "notes": (
            "fit(random_seed=...) is threaded to MAP/VI/MCMC/predictive paths; the study uses "
            "BASE_SEED=42 plus a deterministic per-(origin,config) seed. A pre-fix probe at "
            "8028c51 shows fit() has no random_seed argument (archived)."
        ),
    },
    {
        "id": "WS-R-005",
        "title": "main's submit_ablation.slurm references 3 non-existent scripts; every mode aborts",
        "status": "fixed",
        "disposition": "closed:T-010",
        "command": (
            "uv run pytest tests/test_reaudit_findings.py::test_r005_slurm_pipeline_scripts_exist -q; "
            "echo '---'; grep -n \"PIPELINE=\\|SCRIPT=\\\"\" case_studies/submit_ablation.slurm; "
            "echo '---'; ls case_studies/smart_home/*.py case_studies/stocks/*.py"
        ),
        "test": "tests/test_reaudit_findings.py::test_r005_slurm_pipeline_scripts_exist",
        "notes": (
            "The SLURM runner now maps vangja/baselines/workflow/prophet/timeseers to scripts "
            "that exist on the branch; the historical ablation_fast/full/classical names are "
            "gone. (HPC is retired for this run; this is a static consistency check.)"
        ),
    },
    {
        "id": "WS-R-009",
        "title": "Paper case-study code only on un-named stocks_use_case; main/src differ",
        "status": "still-open",
        "disposition": "routed:B-10",
        "command": (
            "git ls-tree 8028c51 fixed_case_studies/run_pipeline.py; echo '---'; "
            "git ls-tree HEAD fixed_case_studies/run_pipeline.py src/vangja/time_series.py; "
            "echo '---'; git ls-tree main fixed_case_studies/run_pipeline.py; echo '---'; "
            "git branch -a --list '*stocks_use_case*' '*main' | head"
        ),
        "test": "",
        "notes": (
            "The study entry point and the library now live together on the loop branch, so the "
            "stocks_use_case branch is no longer the source of truth. The public default branch "
            "main still does not contain the study, and the paper does not yet name the branch/"
            "commit; the public-repo half is B-10 (the paper citation is covered by B-05/WS-R-014)."
        ),
    },
    {
        "id": "WS-R-014",
        "title": "Reproducibility claim not supported as stated",
        "status": "still-open",
        "disposition": "routed:B-05",
        "command": (
            "git ls-tree 8028c51 paper/; echo '---'; git ls-tree HEAD paper/; echo '---'; "
            "grep -n \"^paper/\" .gitignore; echo '---'; "
            "M=$(git rev-parse --path-format=absolute --git-common-dir)/..; "
            "P=\"$M/paper/main/paper.tex\"; "
            "if [ -f \"$P\" ]; then grep -c \"All experiments\" \"$P\"; else echo 'manuscript not present in this checkout'; fi; "
            "echo '---'; git ls-tree HEAD fixed_case_studies/run_pipeline.py"
        ),
        "test": "",
        "notes": (
            "The manuscript is local-only (gitignored; git ls-tree is empty at both SHAs), so the "
            "reproducibility statement cannot be audited or corrected here. The study itself now "
            "writes commit/data-hash/environment manifests (WS-M-007). The paper statement is B-05."
        ),
    },
    {
        "id": "WS-R-015",
        "title": "Stocks reproduction structurally non-bit-for-bit: live Wikipedia + revisable yfinance",
        "status": "fixed",
        "disposition": "routed:B-07",
        "command": (
            "uv run pytest tests/test_reaudit_findings.py::test_r015_wikipedia_revision_is_frozen -q; "
            "echo '---'; grep -n \"oldid=\\|Frozen revision\" src/vangja/datasets/stocks.py | head; "
            "echo '---'; git ls-tree HEAD fixed_case_studies/stocks/data/ 2>&1; echo '---'; "
            "git cat-file -e HEAD:fixed_case_studies/stocks/data/data_sha256.json 2>/dev/null "
            "&& echo 'data_sha256.json IS committed at HEAD' "
            "|| echo 'data_sha256.json is not committed at HEAD'; echo '---'; "
            "git check-ignore -v fixed_case_studies/stocks/data/ 2>&1; echo '---'; "
            "grep -n \"^data/\" .gitignore"
        ),
        "test": "tests/test_reaudit_findings.py::test_r015_wikipedia_revision_is_frozen",
        "notes": (
            "The constituent universe is reconstructed from a frozen Wikipedia revision "
            "(oldid=1306326561) and every fetched ticker is covered by a SHA-256 sidecar; the "
            "T-008 evidence records the 2026-12-05 snapshot. The price snapshot itself is still "
            "live yfinance data under a gitignored data/ directory, so an exact archival copy "
            "remains -> B-07."
        ),
    },
    {
        "id": "WS-H-001",
        "title": "Smart-home 'best per-series' MAPE != ablation 'reference' MAPE; paper silent",
        "status": "fixed",
        "disposition": "routed:B-05",
        "command": (
            "uv run pytest tests/test_reaudit_findings.py::test_m004_one_frozen_config_per_study -q; "
            "echo '---'; grep -rn \"best per-series\\|per-series best\\|ablation reference\" "
            "--exclude-dir=reaudit fixed_case_studies/ | head; echo '---'; "
            "M=$(git rev-parse --path-format=absolute --git-common-dir)/..; "
            "P=\"$M/paper/case_studies/tables\"; "
            "if [ -d \"$P\" ]; then ls \"$P\" | head; else echo 'manuscript tables not present in this checkout'; fi"
        ),
        "test": "tests/test_reaudit_findings.py::test_m004_one_frozen_config_per_study",
        "notes": (
            "The new study reports one frozen configuration per study, so the two-table per-series/"
            "ablation discrepancy cannot recur; the old tables are local-only manuscript material "
            "and are B-05's to remove/replace."
        ),
    },
]

# Pre-fix probes at the historical snapshot, appended to the fixed rows so the
# evidence file shows both the HEAD state and the state the test discriminates
# against.  ``|| true`` keeps the fixed-row command's exit code zero when the
# historical file simply lacks the symbol (that empty result is the evidence).
PRE_FIX = {
    "WS-M-001": (
        "git ls-tree 8028c51 fixed_case_studies/stocks/config.py; "
        "echo '(empty above: fixed_case_studies did not exist at 8028c51)'; "
        "git show 74962f7:case_studies/stocks/run_vangja.py | "
        "grep -n \"from itertools import product\\|^params = product\" | head -5 || true"
    ),
    "WS-M-002": (
        "git show 74962f7:case_studies/smart_home/run_prophet.py | "
        "grep -n \"from vangja\" | head -3 || true"
    ),
    "WS-M-003": (
        "git ls-tree 8028c51 fixed_case_studies/; "
        "git show 8028c51:case_studies/smart_home/metrics.csv | head -2 || true"
    ),
    "WS-M-004": (
        "git show 8028c51:case_studies/smart_home/metrics.csv | head -1 || true"
    ),
    "WS-M-005": (
        "git show 74962f7:case_studies/smart_home/run_vangja.py | "
        "grep -c \"bootstrap\\|ci_\\|std(\" || true"
    ),
    "WS-M-006": (
        "git show 8028c51:src/vangja/utils.py | "
        "grep -n \"mean_absolute_percentage_error\" | head -3 || true"
    ),
    "WS-M-007": (
        "git ls-tree 8028c51 fixed_case_studies/run_pipeline.py; "
        "echo '(empty above: run_pipeline.py did not exist at 8028c51)'"
    ),
    "WS-S-006": (
        "git show 74962f7:case_studies/stocks/run_vangja.py | "
        "grep -n \"method=\\\"mapx\\\"\" | head -3 || true"
    ),
    "WS-S-007": (
        "git show 8028c51:src/vangja/time_series.py | "
        "grep -c \"mcmc_diagnostics\" || true"
    ),
    "WS-S-008": (
        "git show 74962f7:case_studies/stocks/run_vangja.py | "
        "grep -n \"method=\\\"advi\\\"\\|method=\\\"nuts\\\"\" | head -3 || true"
    ),
    "WS-R-001": (
        "git show 8028c51:pyproject.toml | grep -n \"pymc\" | head -3 || true"
    ),
    "WS-R-004": (
        "git show 8028c51:src/vangja/time_series.py | "
        "grep -c \"random_seed\" || true"
    ),
    "WS-R-005": (
        "git show 8028c51:case_studies/submit_ablation.slurm | "
        "grep -n \"ablation_fast\\|ablation_full\\|classical_baselines\" | head -5 || true"
    ),
    "WS-R-015": (
        "git show 8028c51:src/vangja/datasets/stocks.py | "
        "grep -n \"_SP500_WIKI_URL\" | head -3 || true"
    ),
    "WS-H-001": (
        "git ls-tree 8028c51 fixed_case_studies/; "
        "echo '(empty above: fixed_case_studies did not exist at 8028c51)'; "
        "git show 8028c51:case_studies/smart_home/metrics.csv | head -1 || true"
    ),
}
for _row in ROWS:
    if _row["id"] in PRE_FIX:
        _row["command"] = (
            _row["command"]
            + "; echo '--- pre-fix historical snapshot ---'; "
            + PRE_FIX[_row["id"]]
        )

# ---------------------------------------------------------------------------
# Secondary table: the nine README §2 'what was fixed in src/' claims
# ---------------------------------------------------------------------------

FIX_CLAIMS = [
    {
        "id": "F-4",
        "claim": "negative quadratic -phi*(w-w_transferred)^2 in all three pooling modes",
        "verdict": "supported",
        "command": (
            "grep -n \"slope_key} - loss\" -A 4 src/vangja/components/linear_trend.py; echo '---'; "
            "uv run pytest tests/test_regularization.py::TestTrendRegularization -q"
        ),
        "test": "tests/test_regularization.py::TestTrendRegularization::test_complete_negative_quadratic_sign_and_form",
        "observed": "three pm.Potential calls with -loss_factor * sqr(...); 13/13 trend tests pass",
        "correction": "",
    },
    {
        "id": "F-5",
        "claim": "one per-grid-point normalization (1/n_t)*min(0,||f_old||^2-||f_new||^2), identical across pooling modes, gated per series on period>2*n_obs",
        "verdict": "corrected",
        "command": (
            "grep -n \"lam = \\|n_t = len(reg_ds)\\|n_obs_min\" -A 3 "
            "src/vangja/components/fourier_seasonality.py; echo '---'; "
            "uv run pytest tests/test_regularization.py::TestSeasonalRegularizationScale -q"
        ),
        "test": "tests/test_regularization.py::TestSeasonalRegularizationScale::test_consistency_across_pooling_modes",
        "observed": "1/n_t in all modes; complete pooling gates on the shortest series (n_obs_min), not per series, because complete pooling shares one curve",
        "correction": "README cell narrowed to 'gated on the shortest series in complete pooling and per series in the hierarchical modes'",
    },
    {
        "id": "F-6",
        "claim": "reads delta_tune_method (not tune_method) in all pooling modes",
        "verdict": "supported",
        "command": (
            "grep -n \"delta_tune_method\" src/vangja/components/linear_trend.py | head; echo '---'; "
            "uv run pytest tests/test_regularization.py::TestChangepointTransferDispatch -q"
        ),
        "test": "tests/test_regularization.py::TestChangepointTransferDispatch::test_tune_method_differs_from_delta_tune_method",
        "observed": "delta branches and _get_prior_var_names read delta_tune_method; 11/11 dispatch tests pass",
        "correction": "",
    },
    {
        "id": "F-7",
        "claim": "transferred slope is the end-of-history slope (slope + sum(delta) under delta_side=left; raw slope under right)",
        "verdict": "supported",
        "command": (
            "grep -n \"sum(axis=-1)\\|delta_side == .left.\" -B 3 -A 3 "
            "src/vangja/components/linear_trend.py; echo '---'; "
            "uv run pytest tests/test_regularization.py::TestSlopeTransferDefinition -q"
        ),
        "test": "tests/test_regularization.py::TestSlopeTransferDefinition::test_left_side_transfers_end_of_history_slope",
        "observed": "end-of-history adjustment implemented and documented; 4/4 slope-definition tests pass",
        "correction": "",
    },
    {
        "id": "F-9",
        "claim": "load_stock_data splits first and interpolates within each split only; default is trading-day data, no synthetic weekend rows at window edges",
        "verdict": "supported",
        "command": (
            "grep -n \"def load_stock_data\" -A 45 src/vangja/datasets/stocks.py | head -55; echo '---'; "
            "uv run pytest tests/test_stocks.py::TestLoadStockData -q"
        ),
        "test": "tests/test_stocks.py::TestLoadStockData::test_no_cross_split_leak_with_gap_straddling_split",
        "observed": "train/test split before interpolation; gap-straddling and window-edge tests pass; interpolate default False",
        "correction": "",
    },
    {
        "id": "F-11",
        "claim": "fit() accepts random_seed and target_accept; seeds threaded to MAP/VI/MCMC/predictive; nuts_sampler no longer collides with an explicit step; fit_info records optimizer diagnostics and versions",
        "verdict": "supported",
        "command": (
            "grep -n \"random_seed\\|target_accept\\|nuts_sampler\\|fit_info\" src/vangja/time_series.py | head -25; "
            "echo '---'; uv run pytest tests/test_time_series.py::TestFitSeedsAndSamplerDispatch -q"
        ),
        "test": "tests/test_time_series.py::TestFitSeedsAndSamplerDispatch::test_nuts_uses_backend_sampler_without_explicit_step",
        "observed": "random_seed/target_accept in the signature and sampling calls; NUTS branch has no explicit step; fit_info carries map_diagnostics and package versions; 6/6 tests pass",
        "correction": "",
    },
    {
        "id": "P0-10",
        "claim": "relative_mae() (with denominator threshold) and persistence_forecast() added",
        "verdict": "supported",
        "command": (
            "grep -n \"def relative_mae\\|def persistence_forecast\" -A 6 src/vangja/utils.py; echo '---'; "
            "uv run pytest tests/test_utils.py::TestRelativeMAE tests/test_utils.py::TestPersistenceForecast -q"
        ),
        "test": "tests/test_utils.py::TestRelativeMAE::test_epsilon_excludes_near_zero_denominator",
        "observed": "both functions exist with the epsilon rule; 10/10 tests pass",
        "correction": "",
    },
    {
        "id": "P0-13",
        "claim": "fit(include_source_in_target=True, source_data=...) appends the context as a hierarchical group",
        "verdict": "supported",
        "command": (
            "grep -n \"include_source_in_target\\|source_data\" src/vangja/time_series.py | head -15; echo '---'; "
            "uv run pytest tests/test_time_series.py::TestIncludeSourceInTarget -q"
        ),
        "test": "tests/test_time_series.py::TestIncludeSourceInTarget::test_source_appended_as_group",
        "observed": "source_data is appended as a group and the guard test passes",
        "correction": "",
    },
    {
        "id": "P0-16",
        "claim": "public get_sp500_tickers_at_date() reconstructs membership at a historical date",
        "verdict": "supported",
        "command": (
            "grep -n \"def get_sp500_tickers_at_date\\|def get_sp500_tickers_for_range\" -A 4 src/vangja/datasets/stocks.py; "
            "echo '---'; uv run pytest tests/test_stocks.py::TestGetSP500ConstituentsAtDate -q"
        ),
        "test": "tests/test_stocks.py::TestGetSP500ConstituentsAtDate::test_before_addition",
        "observed": "public function exported; membership reconstruction tests pass",
        "correction": "",
    },
]

# Every fix claim carries the same `git log -S<symbol>` derivation as a fixed
# row (RV-012 R2); the raw output is appended to its evidence file.
FIX_CLAIM_META = {
    "F-4": (
        "6c8a5a7",
        "sqr(slope - slope_mean)",
        "src/vangja/components/linear_trend.py",
    ),
    "F-5": ("6c8a5a7", "n_obs_min", "src/vangja/components/fourier_seasonality.py"),
    "F-6": ("6c8a5a7", "delta_tune_method", "src/vangja/components/linear_trend.py"),
    "F-7": ("6c8a5a7", "end-of-history", "src/vangja/components/linear_trend.py"),
    "F-9": (
        "6c8a5a7",
        "_interpolate_gaps_within_split",
        "src/vangja/datasets/loaders.py",
    ),
    "F-11": (
        "6c8a5a7",
        "self.target_accept = target_accept",
        "src/vangja/time_series.py",
    ),
    "P0-10": ("6c8a5a7", "relative_mae", "src/vangja/utils.py"),
    "P0-13": ("6c8a5a7", "include_source_in_target", "src/vangja/time_series.py"),
    "P0-16": (
        "6c8a5a7",
        "get_sp500_tickers_at_date",
        "src/vangja/datasets/stocks.py",
    ),
}
for _claim in FIX_CLAIMS:
    (
        _claim["fix_commit"],
        _claim["fix_symbol"],
        _claim["fix_path"],
    ) = FIX_CLAIM_META[_claim["id"]]
    _claim["fix_command"] = (
        f"git log -S'{_claim['fix_symbol']}' --oneline -- {_claim['fix_path']}"
    )

# ---------------------------------------------------------------------------
# Per-row / per-claim content citations (F-013 / T-018)
# ---------------------------------------------------------------------------
# Every id names the repository paths whose bytes the recorded evidence
# depends on: the files the row command reads, the test node it runs, the
# module the test exercises, and ``tests/conftest.py`` for every id whose
# command runs pytest (an autouse fixture or warning filter there changes the
# captured window without touching the named test file --- RV-032 critic
# round 3).  The list is explicit (declared here, never inferred by a regex
# at test time); ``_write_citations`` hashes exactly these paths into
# ``CITATIONS.json``.  A search glob is represented by the files that exist at
# generation time; a new match in an uncited path is caught by the
# ``--check`` replay, not by the content pin.  See ADR D-019/D-020/D-026 for
# the honest trade-off.
CITATIONS: dict[str, tuple[str, ...]] = {
    "WS-M-001": (
        "tests/conftest.py",
        "fixed_case_studies/stocks/config.py",
        "fixed_case_studies/stocks/02_run_development.py",
        "fixed_case_studies/stocks/03_run_confirmation.py",
        "tests/test_reaudit_findings.py",
    ),
    "WS-M-002": (
        "tests/conftest.py",
        "fixed_case_studies/baselines.py",
        "tests/test_reaudit_findings.py",
    ),
    "WS-M-003": (
        "tests/conftest.py",
        "fixed_case_studies/README.md",
        "fixed_case_studies/baselines.py",
        "fixed_case_studies/common.py",
        "fixed_case_studies/stocks/05_report.py",
        "tests/test_fixed_case_studies.py",
    ),
    "WS-M-004": (
        "tests/conftest.py",
        "fixed_case_studies/smart_home/01_fetch_data.py",
        "fixed_case_studies/smart_home/02_select_hyperparams.py",
        "fixed_case_studies/smart_home/03_run_main.py",
        "fixed_case_studies/smart_home/04_run_baselines.py",
        "fixed_case_studies/smart_home/05_report.py",
        "fixed_case_studies/smart_home/__init__.py",
        "fixed_case_studies/smart_home/config.py",
        "fixed_case_studies/smart_home/runner.py",
        "fixed_case_studies/stocks/01_fetch_data.py",
        "fixed_case_studies/stocks/02_run_development.py",
        "fixed_case_studies/stocks/03_run_confirmation.py",
        "fixed_case_studies/stocks/04_run_baselines.py",
        "fixed_case_studies/stocks/05_report.py",
        "fixed_case_studies/stocks/__init__.py",
        "fixed_case_studies/stocks/config.py",
        "fixed_case_studies/stocks/runner.py",
        "tests/test_reaudit_findings.py",
    ),
    "WS-M-005": (
        "tests/conftest.py",
        "fixed_case_studies/common.py",
        "tests/test_fixed_case_studies.py",
    ),
    "WS-M-006": (
        "tests/conftest.py",
        "fixed_case_studies/common.py",
        "tests/test_fixed_case_studies.py",
    ),
    "WS-M-007": (
        "tests/conftest.py",
        "fixed_case_studies/common.py",
        "fixed_case_studies/leaderboard.py",
        "fixed_case_studies/run_pipeline.py",
        "tests/test_run_pipeline.py",
    ),
    "WS-S-001": (
        "fixed_case_studies/README.md",
        "src/vangja/components/flat_trend.py",
        "src/vangja/components/fourier_seasonality.py",
        "src/vangja/components/linear_trend.py",
    ),
    "WS-S-002": (
        "tests/conftest.py",
        "src/vangja/components/linear_trend.py",
        "tests/test_regularization.py",
    ),
    "WS-S-003": (
        "tests/conftest.py",
        "src/vangja/components/fourier_seasonality.py",
        "tests/test_regularization.py",
    ),
    "WS-S-005": (
        "tests/conftest.py",
        "src/vangja/time_series.py",
        "tests/test_time_series.py",
    ),
    "WS-S-006": (
        "tests/conftest.py",
        "fixed_case_studies/README.md",
        "fixed_case_studies/common.py",
        "fixed_case_studies/stocks/runner.py",
        "tests/test_fixed_case_studies.py",
        "tests/test_reaudit_findings.py",
    ),
    "WS-S-007": (
        "tests/conftest.py",
        "src/vangja/time_series.py",
        "tests/test_time_series.py",
    ),
    "WS-S-008": (
        "tests/conftest.py",
        "fixed_case_studies/stocks/02_run_development.py",
        "fixed_case_studies/stocks/03_run_confirmation.py",
        "fixed_case_studies/stocks/runner.py",
        "tests/test_reaudit_findings.py",
    ),
    "WS-S-010": (
        "docs/source/uncertainty.md",
        "fixed_case_studies/README.md",
        "src/vangja/time_series.py",
    ),
    "WS-S-012": (
        "tests/conftest.py",
        "src/vangja/components/linear_trend.py",
        "tests/test_regularization.py",
    ),
    "WS-D-001": (
        "tests/conftest.py",
        "src/vangja/utils.py",
        "tests/test_utils.py",
    ),
    "WS-I-002": (
        "tests/conftest.py",
        "src/vangja/time_series.py",
        "tests/test_time_series.py",
    ),
    # WS-I-011 is a negative search: the row's grep over every study .py file
    # (perf_counter/timeit/elapsed/import prophet) is the evidence, so its
    # citation set is the full search space, not only the files that currently
    # match.  The test test_i011_citations_cover_the_negative_search_space
    # keeps the set in sync when a file is added.  The command sorts its output
    # (``LC_ALL=C``) and keeps every match, so the replayed window is the whole
    # match set in a checkout-independent order; a truncated ``| head`` window
    # would depend on the filesystem's readdir order (RV-032-F2).
    "WS-I-011": (
        "README.md",
        "case_studies/smart_home/run_baselines.py",
        "case_studies/smart_home/run_prophet.py",
        "case_studies/smart_home/run_timeseers.py",
        "case_studies/smart_home/run_vangja.py",
        "case_studies/stocks/run_baselines.py",
        "case_studies/stocks/run_bayesian_workflow.py",
        "case_studies/stocks/run_prophet.py",
        "case_studies/stocks/run_timeseers.py",
        "case_studies/stocks/run_vangja.py",
        "fixed_case_studies/__init__.py",
        "fixed_case_studies/baselines.py",
        "fixed_case_studies/common.py",
        "fixed_case_studies/confirmation_readiness/check.py",
        "fixed_case_studies/covariance_comparison/__init__.py",
        "fixed_case_studies/covariance_comparison/compare.py",
        "fixed_case_studies/covariance_comparison/config.py",
        "fixed_case_studies/covariance_comparison/run.py",
        "fixed_case_studies/device_benchmark.py",
        "fixed_case_studies/historical_provenance/attempt_reproduction.py",
        "fixed_case_studies/hyperparams/__init__.py",
        "fixed_case_studies/hyperparams/bayesian.py",
        "fixed_case_studies/hyperparams/candidates.py",
        "fixed_case_studies/hyperparams/full_bayes.py",
        "fixed_case_studies/hyperparams/robustness.py",
        "fixed_case_studies/hyperparams/scoring.py",
        "fixed_case_studies/hyperparams/stacking.py",
        "fixed_case_studies/hyperparams/ts_cv.py",
        "fixed_case_studies/jss_paper/build.py",
        "fixed_case_studies/leaderboard.py",
        "fixed_case_studies/mechanism/__init__.py",
        "fixed_case_studies/mechanism/generate.py",
        "fixed_case_studies/mechanism/probe_timing.py",
        "fixed_case_studies/mechanism/report.py",
        "fixed_case_studies/mechanism/runner.py",
        "fixed_case_studies/p2_3_evidence/__init__.py",
        "fixed_case_studies/p2_3_evidence/build.py",
        "fixed_case_studies/paper_tables/__init__.py",
        "fixed_case_studies/paper_tables/build.py",
        "fixed_case_studies/prior_selection/__init__.py",
        "fixed_case_studies/prior_selection/finalize.py",
        "fixed_case_studies/prior_selection/grids.py",
        "fixed_case_studies/prior_selection/run.py",
        "fixed_case_studies/prior_selection/selection.py",
        "fixed_case_studies/protocol/__init__.py",
        "fixed_case_studies/run_pipeline.py",
        "fixed_case_studies/section11/build_index.py",
        "fixed_case_studies/section11/prepare_run.py",
        "fixed_case_studies/section11_smart_home/build_index.py",
        "fixed_case_studies/section11_smart_home/prepare_run.py",
        "fixed_case_studies/smart_home/01_fetch_data.py",
        "fixed_case_studies/smart_home/02_select_hyperparams.py",
        "fixed_case_studies/smart_home/03_run_main.py",
        "fixed_case_studies/smart_home/04_run_baselines.py",
        "fixed_case_studies/smart_home/05_report.py",
        "fixed_case_studies/smart_home/__init__.py",
        "fixed_case_studies/smart_home/config.py",
        "fixed_case_studies/smart_home/runner.py",
        "fixed_case_studies/stocks/01_fetch_data.py",
        "fixed_case_studies/stocks/02_run_development.py",
        "fixed_case_studies/stocks/03_run_confirmation.py",
        "fixed_case_studies/stocks/04_run_baselines.py",
        "fixed_case_studies/stocks/05_report.py",
        "fixed_case_studies/stocks/05_run_ablations.py",
        "fixed_case_studies/stocks/08_map_multistart.py",
        "fixed_case_studies/stocks/09_repeated_seeds.py",
        "fixed_case_studies/stocks/10_posterior_predictive.py",
        "fixed_case_studies/stocks/11_negative_transfer.py",
        "fixed_case_studies/stocks/12_four_arm.py",
        "fixed_case_studies/stocks/13_covariance_comparison.py",
        "fixed_case_studies/stocks/14_seasonal_diagnostics.py",
        "fixed_case_studies/stocks/15_parametric_sensitivity.py",
        "fixed_case_studies/stocks/16_calibration.py",
        "fixed_case_studies/stocks/17_scaling_sensitivity.py",
        "fixed_case_studies/stocks/__init__.py",
        "fixed_case_studies/stocks/config.py",
        "fixed_case_studies/stocks/runner.py",
    ),
    "WS-R-001": (
        "tests/conftest.py",
        "pyproject.toml",
        "tests/test_reaudit_findings.py",
        "uv.lock",
    ),
    "WS-R-003": (
        "AGENTS.md",
        "case_studies/singularity.def",
        "case_studies/singularity_gpu.def",
        "uv.lock",
    ),
    "WS-R-004": (
        "tests/conftest.py",
        "fixed_case_studies/common.py",
        "fixed_case_studies/stocks/runner.py",
        "src/vangja/time_series.py",
        "tests/test_time_series.py",
    ),
    "WS-R-005": (
        "tests/conftest.py",
        "case_studies/smart_home/run_baselines.py",
        "case_studies/smart_home/run_prophet.py",
        "case_studies/smart_home/run_timeseers.py",
        "case_studies/smart_home/run_vangja.py",
        "case_studies/stocks/run_baselines.py",
        "case_studies/stocks/run_bayesian_workflow.py",
        "case_studies/stocks/run_prophet.py",
        "case_studies/stocks/run_timeseers.py",
        "case_studies/stocks/run_vangja.py",
        "case_studies/submit_ablation.slurm",
        "tests/test_reaudit_findings.py",
    ),
    "WS-R-009": (
        "fixed_case_studies/run_pipeline.py",
        "src/vangja/time_series.py",
    ),
    "WS-R-014": (
        ".gitignore",
        "fixed_case_studies/run_pipeline.py",
    ),
    "WS-R-015": (
        "tests/conftest.py",
        ".gitignore",
        "src/vangja/datasets/stocks.py",
        "tests/test_reaudit_findings.py",
    ),
    "WS-H-001": (
        "tests/conftest.py",
        "fixed_case_studies/smart_home/config.py",
        "fixed_case_studies/stocks/config.py",
        "tests/test_reaudit_findings.py",
    ),
    "F-4": (
        "tests/conftest.py",
        "src/vangja/components/linear_trend.py",
        "tests/test_regularization.py",
    ),
    "F-5": (
        "tests/conftest.py",
        "src/vangja/components/fourier_seasonality.py",
        "tests/test_regularization.py",
    ),
    "F-6": (
        "tests/conftest.py",
        "src/vangja/components/linear_trend.py",
        "tests/test_regularization.py",
    ),
    "F-7": (
        "tests/conftest.py",
        "src/vangja/components/linear_trend.py",
        "tests/test_regularization.py",
    ),
    "F-9": (
        "tests/conftest.py",
        "src/vangja/datasets/loaders.py",
        "src/vangja/datasets/stocks.py",
        "tests/test_stocks.py",
    ),
    "F-11": (
        "tests/conftest.py",
        "src/vangja/time_series.py",
        "tests/test_time_series.py",
    ),
    "P0-10": (
        "tests/conftest.py",
        "src/vangja/utils.py",
        "tests/test_utils.py",
    ),
    "P0-13": (
        "tests/conftest.py",
        "src/vangja/time_series.py",
        "tests/test_time_series.py",
    ),
    "P0-16": (
        "tests/conftest.py",
        "src/vangja/datasets/stocks.py",
        "tests/test_stocks.py",
    ),
}


# Environment every row command runs under.  ``--write`` and ``--check`` use
# the same values, and the manifests record them, so the recorded and the live
# side cannot differ because of the caller's shell.
COMMAND_ENVIRONMENT = {
    "COLUMNS": "80",
    "LINES": "24",
    "TERM": "dumb",
    "NO_COLOR": "1",
    # pytest's terminalwriter checks PY_COLORS before NO_COLOR, so both are
    # pinned; otherwise PY_COLORS=1 wraps the header in ANSI escapes.
    "PY_COLORS": "0",
    "PYTEST_ADDOPTS": "",
    "PYTHONIOENCODING": "utf-8",
    "GIT_PAGER": "cat",
    "PAGER": "cat",
    # git config from the environment has the highest precedence: pin the
    # abbreviation ``git log --oneline`` prints and disable colour/decoration
    # so a reviewer's colour.ui/log.decorate cannot change the fix bodies.
    "GIT_CONFIG_COUNT": "3",
    "GIT_CONFIG_KEY_0": "core.abbrev",
    "GIT_CONFIG_VALUE_0": "7",
    "GIT_CONFIG_KEY_1": "color.ui",
    "GIT_CONFIG_VALUE_1": "never",
    "GIT_CONFIG_KEY_2": "log.decorate",
    "GIT_CONFIG_VALUE_2": "no",
}

# Inherited variables that would otherwise leak into a row command.
_SCRUBBED_ENV = {
    "PYTEST_ADDOPTS",
    "PYTEST_PLUGINS",
    "PY_COLORS",
    "BASH_ENV",
    "ENV",
    "COLUMNS",
    "LINES",
    "VIRTUAL_ENV",
    "GIT_CONFIG_COUNT",
}


def _command_env() -> dict[str, str]:
    """Return the fixed environment every row command runs under.

    ``_run`` must not inherit whatever the invoking agent's shell exported:
    pytest's layout follows ``COLUMNS``/``PY_COLORS``/``PYTEST_ADDOPTS``, a
    login shell reads the user's profile, and git's ``core.abbrev`` /
    ``color.ui`` / ``log.decorate`` settings change ``--oneline`` output.  Each
    reds a replay without changing any adjudicated fact (RV-032-F1 reviewer
    probe: ``COLUMNS=40`` -> 30 DIFF; PY_COLORS=1 -> 30 DIFF).  Both ``--write``
    and ``--check`` use this function, and ``COMMAND_ENVIRONMENT`` is recorded
    in ``MANIFEST.json`` and ``manifest.json``, so the record names the exact
    environment the evidence was produced in.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _SCRUBBED_ENV
    }
    env.update(COMMAND_ENVIRONMENT)
    return env


def _run(command: str) -> tuple[int, str]:
    # ``bash -c``, never ``bash -lc``: a login shell sources the user's profile,
    # which can override COLUMNS/PYTEST_ADDOPTS and make the evidence depend on
    # who runs it.  PATH is inherited from the invoking process, so ``uv``,
    # ``git`` and ``grep`` still resolve.
    completed = subprocess.run(
        ["bash", "-c", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=_command_env(),
    )
    return completed.returncode, completed.stdout + completed.stderr


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _environment() -> dict:
    out = {}
    for package in ("vangja", "pymc", "arviz", "numpy", "pandas", "pytensor", "scikit-learn"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = None
    return out


def _write_citations() -> None:
    """Hash every explicitly cited path into ``CITATIONS.json``.

    The mapping is the per-row/per-claim content pin: every id in the bundle
    must have at least one cited path, every path must exist at the generating
    commit, and the recorded digest describes that file's bytes.  A path that
    disappears is a hard error, not an empty citation.
    """
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    ids = [row["id"] for row in ROWS] + [claim["id"] for claim in FIX_CLAIMS]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate id in ROWS/FIX_CLAIMS")
    if set(CITATIONS) != set(ids):
        raise SystemExit(
            "CITATIONS must cover exactly the 27 rows + 9 fix claims; "
            f"missing={sorted(set(ids) - set(CITATIONS))} "
            f"extra={sorted(set(CITATIONS) - set(ids))}"
        )
    mapping: dict[str, dict[str, str]] = {}
    for finding_id in ids:
        paths = CITATIONS[finding_id]
        if not paths:
            raise SystemExit(f"{finding_id}: no cited paths")
        hashes: dict[str, str] = {}
        for rel in paths:
            path = ROOT / rel
            if not path.is_file():
                raise SystemExit(f"{finding_id}: cited path does not exist: {rel}")
            hashes[rel] = _sha256(path)
        mapping[finding_id] = dict(sorted(hashes.items()))
    payload = {
        "schema": "vangja-reaudit-citations/1",
        "audited_sha": head,
        "description": (
            "sha256 of every repository path each row and fix claim cites; "
            "tests/test_reaudit_findings.py::"
            "test_cited_paths_are_unchanged_since_generation compares these "
            "digests with the current tree without running an audit command. "
            "Uncited paths are deliberately not pinned; run_audit.py --check "
            "replays every row command at the head and compares its recorded "
            "output window (some commands truncate with `| head`; those rows "
            "pin their full search space)."
        ),
        "citations": mapping,
    }
    (BUNDLE / "CITATIONS.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )


def _write_evidence(rows) -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    for row in rows:
        code, output = _run(row["command"])
        path = EVIDENCE / f"{row['id']}.txt"
        discrimination = ""
        log_name = DISCRIMINATION.get(row["id"])
        if log_name and (LOGS_DIR / log_name).exists():
            discrimination = (
                "\n# --- discrimination transcript ---\n"
                + (LOGS_DIR / log_name).read_text().rstrip("\n")
                + "\n"
            )
        fix_derivation = ""
        if row.get("fix_command"):
            fix_code, fix_output = _run(row["fix_command"])
            if fix_code != 0:
                raise SystemExit(
                    f"{row['id']}: git log -S derivation failed with exit {fix_code}"
                )
            if row["fix_commit"] and row["fix_commit"] not in fix_output:
                raise SystemExit(
                    f"{row['id']}: {row['fix_command']} does not return the recorded "
                    f"fix commit {row['fix_commit']}; output:\n{fix_output}"
                )
            fix_derivation = (
                "\n# --- fix derivation (git log -S) ---\n"
                f"# fix_command: {row['fix_command']}\n"
                f"# fix_commit: {row['fix_commit']}\n"
                + fix_output.rstrip("\n")
                + "\n"
            )
        path.write_text(
            "\n".join(
                [
                    f"# finding: {row['id']}",
                    f"# title: {row['title']}",
                    f"# status: {row['status']}",
                    f"# disposition: {row['disposition']}",
                    f"# audited_sha: {head}",
                    f"# base_sha: {BASE_SHA}",
                    f"# branch: {branch}",
                    f"# cwd: {ROOT}",
                    "# audited_code_note: the diff from base to the next commits is "
                    "listed in evidence/SHARED__code_diff_vs_base.txt; the per-row "
                    "content pin (tests/test_reaudit_findings.py::"
                    "test_cited_paths_are_unchanged_since_generation) proves every "
                    "cited path is unchanged, and run_audit.py --check replays "
                    "every row command at the head",
                    f"# command: cd $(git rev-parse --show-toplevel) && {row['command']}",
                    f"# exit_code: {code}",
                    "# --- output ---",
                    output.rstrip("\n"),
                    discrimination,
                    fix_derivation,
                ]
            )
        )
        if row["status"] == "fixed" and code != 0:
            raise SystemExit(
                f"{row['id']}: fixed-row command failed with exit {code}; see {path}"
            )
    # Secondary fix-claims evidence
    for claim in FIX_CLAIMS:
        code, output = _run(claim["command"])
        path = EVIDENCE / f"FIX_CLAIMS__{claim['id']}.txt"
        fix_code, fix_output = _run(claim["fix_command"])
        if fix_code != 0:
            raise SystemExit(
                f"{claim['id']}: git log -S derivation failed with exit {fix_code}"
            )
        if claim["fix_commit"] not in fix_output:
            raise SystemExit(
                f"{claim['id']}: {claim['fix_command']} does not return the recorded "
                f"fix commit {claim['fix_commit']}; output:\n{fix_output}"
            )
        path.write_text(
            "\n".join(
                [
                    f"# fix_claim: {claim['id']}",
                    f"# claim: {claim['claim']}",
                    f"# verdict: {claim['verdict']}",
                    f"# audited_sha: {head}",
                    f"# base_sha: {BASE_SHA}",
                    f"# command: cd $(git rev-parse --show-toplevel) && {claim['command']}",
                    f"# exit_code: {code}",
                    "# --- output ---",
                    output.rstrip("\n"),
                    "\n# --- fix derivation (git log -S) ---",
                    f"# fix_command: {claim['fix_command']}",
                    f"# fix_commit: {claim['fix_commit']}",
                    fix_output.rstrip("\n"),
                    "",
                ]
            )
        )
        claim["output_file"] = f"evidence/FIX_CLAIMS__{claim['id']}.txt"


def _write_shared_evidence() -> None:
    """Record the probes that are shared by every row (frozen/archive checks)."""
    import shlex

    main = _main_worktree()
    probes = [
        (
            "protected path diff base..HEAD (must be empty)",
            f"git diff --stat {BASE_SHA}..HEAD -- Vangja-project "
            "fixed_case_studies/protocol paper AGENTS.md",
        ),
        (
            "archive status in the main checkout (must be empty)",
            f"git -C {shlex.quote(str(main))} status --porcelain Vangja-project",
        ),
        (
            "archive FINDINGS.md digest",
            f"sha256sum {shlex.quote(str(main))}/Vangja-project/audit/FINDINGS.md",
        ),
        (
            "calibration-register digests",
            "sha256sum "
            f"{shlex.quote(str(main))}/.pi/audit/calibration/historical-8028c51/REPORT.md "
            f"{shlex.quote(str(main))}/.pi/audit/calibration/historical-8028c51/recall.json",
        ),
        (
            "frozen confirmation origins digest vs sidecar",
            "cd fixed_case_studies/protocol && sha256sum CONFIRMATION_ORIGINS.csv "
            "&& cat CONFIRMATION_ORIGINS.sha256",
        ),
        (
            "committed stock price snapshot (empty = not archived)",
            "git ls-tree HEAD fixed_case_studies/stocks/data/",
        ),
        (
            "the data directory is gitignored",
            "git check-ignore -v fixed_case_studies/stocks/data/ tmp-data-probe",
        ),
        (
            "frozen metric / config / protocol source diff base..HEAD (must be empty)",
            f"git diff --name-only {BASE_SHA}..HEAD -- src/vangja/utils.py "
            "fixed_case_studies/common.py fixed_case_studies/protocol "
            "fixed_case_studies/stocks/config.py fixed_case_studies/smart_home/config.py",
        ),
        (
            "audited code diff base..HEAD (bundle and its test excluded)",
            f"git diff --stat {BASE_SHA}..HEAD -- src fixed_case_studies pyproject.toml "
            "tests ':!fixed_case_studies/reaudit'",
        ),
        (
            "historical snapshots are local git objects",
            "git cat-file -e 8028c51^{commit} && echo 8028c51 present; "
            "git cat-file -e 74962f7^{commit} && echo 74962f7 present",
        ),
        (
            "generation state",
            "git rev-parse HEAD; git rev-parse --abbrev-ref HEAD",
        ),
    ]
    blocks = [
        "# shared probes — B-03 re-audit",
        f"# base_sha: {BASE_SHA}",
        "# Each block is the exact command and its raw output; a row cites this file",
        "# when the probe is shared (protected paths, archive hashes, frozen files).",
        "",
    ]
    for label, command in probes:
        code, output = _run(command)
        blocks += [
            f"## {label}",
            f"# command: cd $(git rev-parse --show-toplevel) && {command}",
            f"# exit_code: {code}",
            "# --- output ---",
            output.rstrip("\n"),
            "",
        ]
    (EVIDENCE / "SHARED__code_diff_vs_base.txt").write_text("\n".join(blocks) + "\n")


# ---------------------------------------------------------------------------
# Replay comparison: volatile tokens are normalized on BOTH sides
# ---------------------------------------------------------------------------

# Only these token shapes change between two checkouts of the same commit:
#   * pytest's ``rootdir: <absolute path>`` header;
#   * pytest's ``platform <os> -- Python <x.y.z>, pytest-<v>, pluggy-<v>``
#     header: the interpreter patch level and OS name follow the reviewer's
#     environment, while the tool versions stay literal (a pytest/pluggy
#     upgrade is  still a difference);
#   * the order of pytest's ``plugins:`` list, which follows entry-point
#     registration (venv install/readdir) order, not the commit;
#   * the whole pytest summary line, because its ``=`` padding depends on the
#     wall-clock duration's digit width (``9.32s`` vs ``10.02s``);
#   * absolute virtualenv paths in warnings and tracebacks;
#   * absolute repository/worktree paths;
#   * the evidence header's generated_at/branch/cwd/audited_sha values.
# Every pattern is deliberately narrow: it matches its own line or token shape,
# not a number or a path embedded in prose.  Normalization is applied only when
# the recorded and live outputs are compared; the stored bytes are never
# rewritten.
_PYTEST_ROOTDIR = re.compile(r"(?m)^rootdir: .*$")
_PYTEST_PLATFORM = re.compile(
    r"(?m)^platform (?P<os>[^\n,]*?) -- Python (?P<py>\d+\.\d+\.\d+), "
    r"(?P<tools>pytest-[\d.]+, pluggy-[\d.]+)$"
)
_PYTEST_PLUGINS = re.compile(
    r"(?m)^plugins: (?P<tokens>[A-Za-z0-9_.+-]+(?:, [A-Za-z0-9_.+-]+)+)$"
)
_PYTEST_DURATION = re.compile(
    r"(?m)^=+ (.*?) in \d+\.\d+s(?: \(\d+:\d+:\d+\))? =+$"
)
_VENV_SITE_PACKAGES = re.compile(
    r"(?P<venv>/[^\s'\"`]*?/\.venv)/lib/(?P<py>python\d+\.\d+)/"
    r"(?P<rest>site-packages/[^\s:'\"`]*)"
)
_WORKTREE_ROOT = re.compile(
    r"(?P<root>/[^\s'\"`]*?/\.pi/state/worktrees/[A-Za-z0-9._-]+)"
)
_GENERATED_AT_LINE = re.compile(r'(?m)^(\s*"?generated_at"?\s*:\s*).*$')
_BRANCH_LINE = re.compile(r'(?m)^(\s*"?branch"?\s*:\s*).*$')
_CWD_HEADER = re.compile(r"(?m)^# cwd: .*$")
_AUDITED_SHA_HEADER = re.compile(r"(?m)^# audited_sha: .*$")


def _plugins_of(line: str) -> list[str]:
    """Return the plugin tokens of a pytest ``plugins:`` header line."""
    return [
        token.strip()
        for token in line[len("plugins: ") :].split(",")
        if token.strip()
    ]


def _sorted_plugin_tokens(match: re.Match[str]) -> str:
    """Return the ``plugins:`` line with its comma-separated tokens sorted.

    The pattern only matches a column-0 ``plugins:`` line whose tokens are
    comma-space separated and contain no spaces --- pytest's header shape.
    A prose sentence that happens to start with ``plugins:`` is not matched.
    Sorting is injective on the token multiset, so an added, removed, renamed
    or upgraded plugin still differences; only registration order is dropped.
    """
    tokens = _plugins_of(f"plugins: {match.group('tokens')}")
    return "plugins: " + ", ".join(sorted(tokens))


def _normalize(text: str, roots: tuple[str, ...] = ()) -> str:
    """Normalize the documented volatile tokens for a replay comparison.

    ``roots`` are the absolute checkout paths of the recorded and the live
    side.  Both sets are passed on both sides, so the transformation is
    symmetric.  The function never reorders, truncates or drops lines; the
    only order it changes is the token order inside pytest's own ``plugins:``
    header line, which is an environment property rather than evidence.
    """
    text = _PYTEST_ROOTDIR.sub("rootdir: <ROOT>", text)
    text = _PYTEST_PLATFORM.sub(
        lambda m: f"platform <PLATFORM> -- Python <PY>, {m.group('tools')}", text
    )
    # Sort the plugin tokens on both sides.  Each token keeps its name and
    # version, so an added, removed or upgraded plugin still differences; only
    # the registration order, which is a property of the environment and not of
    # the commit, is normalized away.
    text = _PYTEST_PLUGINS.sub(_sorted_plugin_tokens, text)
    # The summary line's ``=`` padding follows the duration string's width, so
    # normalize the whole line instead of only the duration token.
    text = _PYTEST_DURATION.sub(lambda m: f"= {m.group(1)} in <DUR>s =", text)
    text = _VENV_SITE_PACKAGES.sub(
        lambda m: f"<VENV>/lib/<PY>/{m.group('rest')}", text
    )
    text = _WORKTREE_ROOT.sub("<REPO>", text)
    for root in sorted({root for root in roots if root}, key=len, reverse=True):
        text = re.sub(re.escape(root) + r"(?![A-Za-z0-9_.-])", "<REPO>", text)
    text = _GENERATED_AT_LINE.sub(r"\1<GENERATED_AT>", text)
    text = _BRANCH_LINE.sub(r"\1<BRANCH>", text)
    text = _CWD_HEADER.sub("# cwd: <REPO>", text)
    text = _AUDITED_SHA_HEADER.sub("# audited_sha: <SHA>", text)
    return text


def _recorded_cwd(text: str) -> str:
    """Return the ``# cwd:`` checkout root recorded in an evidence file."""
    for line in text.splitlines():
        if line.startswith("# cwd: "):
            return line[len("# cwd: ") :].strip()
    return ""


def _evidence_body(text: str) -> str:
    """Extract the command output from a row evidence file."""
    body = text.split("# --- output ---\n", 1)[1]
    for marker in (
        "\n# --- discrimination transcript ---",
        "\n# --- fix derivation (git log -S) ---",
    ):
        body = body.split(marker, 1)[0]
    return body.rstrip("\n")


def _fix_body(text: str) -> str | None:
    """Extract the git log -S output from an evidence file, if present."""
    marker = "# --- fix derivation (git log -S) ---\n"
    if marker not in text:
        return None
    block = text.split(marker, 1)[1].splitlines()
    return "\n".join(block[2:]).rstrip("\n")


def _check(rows) -> int:
    """Re-run every command at the current head and compare with the evidence.

    The recorded and the live output are normalized with the same function and
    the same roots; only the documented volatile tokens differ.  The comparison
    is line-ordered: no sorting, set comparison, truncation or row dropping.
    """
    failures = 0
    for row in rows:
        path = EVIDENCE / f"{row['id']}.txt"
        if not path.exists():
            print(f"DIFF {row['id']}: missing {path}")
            failures += 1
            continue
        text = path.read_text()
        roots = (str(ROOT), _recorded_cwd(text))
        code, output = _run(row["command"])
        same = _normalize(_evidence_body(text), roots) == _normalize(
            output.rstrip("\n"), roots
        )
        fix_same = True
        if row.get("fix_command"):
            _fix_code, fix_output = _run(row["fix_command"])
            fix_same = _normalize(_fix_body(text), roots) == _normalize(
                fix_output.rstrip("\n"), roots
            )
        if same and fix_same:
            print(f"OK   {row['id']}")
        else:
            failures += 1
            print(
                f"DIFF {row['id']}: command_output_matches={same} "
                f"fix_derivation_matches={fix_same} (exit {code})"
            )
    for claim in FIX_CLAIMS:
        path = EVIDENCE / f"FIX_CLAIMS__{claim['id']}.txt"
        if not path.exists():
            print(f"DIFF {claim['id']}: missing {path}")
            failures += 1
            continue
        text = path.read_text()
        roots = (str(ROOT), _recorded_cwd(text))
        code, output = _run(claim["command"])
        _fix_code, fix_output = _run(claim["fix_command"])
        same = _normalize(_evidence_body(text), roots) == _normalize(
            output.rstrip("\n"), roots
        )
        fix_same = _normalize(_fix_body(text), roots) == _normalize(
            fix_output.rstrip("\n"), roots
        )
        if same and fix_same:
            print(f"OK   {claim['id']}")
        else:
            failures += 1
            print(
                f"DIFF {claim['id']}: command_output_matches={same} "
                f"fix_derivation_matches={fix_same} (exit {code})"
            )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    print(f"{failures} difference(s) at {head}")
    return 1 if failures else 0


def _write_status(rows) -> None:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    counts = {status: 0 for status in ("fixed", "still-open", "refuted", "retired")}
    routed = {}
    for row in rows:
        row["output_file"] = f"evidence/{row['id']}.txt"
        counts[row["status"]] += 1
        if row["disposition"].startswith("routed:"):
            routed[row["id"]] = row["disposition"]
    table = {
        "schema": "vangja-reaudit-status/1",
        "activity": "B-03 re-audit of the 27 historical S1 findings",
        "task_id": "T-010",
        "base_sha": BASE_SHA,
        "audited_sha": head,
        "branch": branch,
        "source_registers": [
            "Vangja-project/audit/FINDINGS.md §A.1 (27 confirmed S1 findings)",
            ".pi/audit/calibration/historical-8028c51/ is a harness-calibration register with a different ID space and is not the findings list",
        ],
        "status_counts": counts,
        "n_findings": len(rows),
        "routed_rows": routed,
        "routed_count": len(routed),
        "unaccounted": len(rows) - sum(counts.values()),
        "findings": rows,
    }
    (BUNDLE / "FINDING_STATUS.json").write_text(json.dumps(table, indent=2) + "\n")

    lines = [
        "# Finding status — B-03 re-audit of the 27 historical S1 findings",
        "",
        "> Generated by `fixed_case_studies/reaudit/run_audit.py`; do not hand-edit.",
        f"> Base: `{BASE_SHA}` · Audited: `{head}` · Branch: `{branch}`",
        "",
        "Statuses: `fixed` (the defect cannot recur on the current reproduction path and a",
        "test at HEAD discriminates it; legacy `case_studies/**` is a read-only history and",
        "not the reproduction path), `still-open` (reproduced at HEAD; routed/human-gate",
        "if out of scope), `refuted` (the claim is not true at HEAD), `retired` (the cited",
        "entry point is no longer the reproduction path and the replacement is shown).",
        "Dispositions: `closed:T-010`,",
        "`routed:B-05` (manuscript), `routed:B-07` (data provenance), `routed:B-10` (public",
        "README/PyPI), `human-gate`.",
        "",
        f"**Census: 27 = {counts['fixed']} fixed + {counts['refuted']} refuted + "
        f"{counts['retired']} retired + {counts['still-open']} still-open; "
        f"{len(routed)} routed (waiver required); 0 unaccounted.**",
        "",
        "| ID | Status | Disposition | Fix commit | Historical line | Evidence | Test | Title |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        test = row["test"] or "—"
        fix = row.get("fix_commit") or "—"
        hist = row.get("historical_line") or "—"
        lines.append(
            f"| {row['id']} | {row['status']} | {row['disposition']} | "
            f"`{fix}` | {hist} | `{row['output_file']}` | `{test}` | {row['title']} |"
        )
    lines += ["", "## Row notes", ""]
    for row in rows:
        note = row["notes"]
        if row["status"] == "fixed" and row.get("fix_command"):
            note += (
                f" Fix derivation: `{row['fix_command']}` -> `{row['fix_commit']}` "
                f"(raw output at the end of `{row['output_file']}`)."
            )
        if row["status"] == "fixed" and row.get("discrimination"):
            note += f" Discrimination: {row['discrimination']}."
        lines += [
            f"### {row['id']} — {row['status']} · {row['disposition']}",
            "",
            note,
            "",
        ]
    (BUNDLE / "FINDING_STATUS.md").write_text("\n".join(lines) + "\n")

    claims = {
        "schema": "vangja-reaudit-fix-claims/1",
        "activity": "B-03 secondary audit of fixed_case_studies/README.md §2",
        "audited_sha": head,
        "claims": FIX_CLAIMS,
        "n_claims": len(FIX_CLAIMS),
        "corrected": [claim["id"] for claim in FIX_CLAIMS if claim["verdict"] == "corrected"],
    }
    (BUNDLE / "FIX_CLAIMS.json").write_text(json.dumps(claims, indent=2) + "\n")
    claim_lines = [
        "# Fix claims — `fixed_case_studies/README.md` §2",
        "",
        "> Generated by `fixed_case_studies/reaudit/run_audit.py`; do not hand-edit.",
        "",
        "| Finding | Verdict | Fix derivation | Observed at HEAD | Evidence |",
        "|---|---|---|---|---|",
    ]
    for claim in FIX_CLAIMS:
        claim_lines.append(
            f"| {claim['id']} | {claim['verdict']} | "
            f"`{claim['fix_command']}` -> `{claim['fix_commit']}` | "
            f"{claim['observed']} | `{claim['output_file']}` |"
        )
    claim_lines += [
        "",
        "A `corrected` row is a README §2 claim that was not supportable as written; the",
        "README cell was narrowed in this PR and the correction is recorded as a ledger",
        "finding.",
        "",
    ]
    (BUNDLE / "FIX_CLAIMS.md").write_text("\n".join(claim_lines) + "\n")


def _write_manifest(rows, head_override: str | None = None) -> None:
    head = head_override or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    environment = _environment()
    citations_path = BUNDLE / "CITATIONS.json"
    if not citations_path.exists():
        raise SystemExit("CITATIONS.json is missing; run --write before --manifest-only")
    citations = json.loads(citations_path.read_text())
    if citations.get("audited_sha") != head:
        raise SystemExit(
            "CITATIONS.json audited_sha does not match the manifest head: "
            f"{citations.get('audited_sha')} != {head}"
        )
    if set(citations.get("citations", {})) != {
        row["id"] for row in ROWS
    } | {claim["id"] for claim in FIX_CLAIMS}:
        raise SystemExit("CITATIONS.json does not cover all 27 rows + 9 fix claims")
    # Lowercase manifest.json is the provenance shape the pre-merge gate reads
    # (commit_sha + seeds); MANIFEST.json below is the full audit manifest.  It
    # deliberately carries no self-referential file list so that it can be
    # hashed by MANIFEST.json without a cycle.
    provenance = {
        "schema": "vangja-reaudit-provenance/1",
        "artifact": "fixed_case_studies/reaudit/",
        "activity": "B-03 re-audit of the 27 historical S1 findings",
        "task_id": "T-010",
        "commit_sha": head,
        "base_sha": BASE_SHA,
        "branch": branch,
        "seeds": {
            "base_seed": None,
            "used": False,
            "note": (
                "Static audit: no model is fitted and no random number is drawn. "
                "The frozen study seed is unchanged (BASE_SEED=42); it is not "
                "consumed by this bundle."
            ),
        },
        "environment": environment,
        "command_environment": dict(COMMAND_ENVIRONMENT),
        "hashes_verify_at": (
            "the PR head commit that contains fixed_case_studies/reaudit/; "
            "the file hashes describe that tree, not commit_sha"
        ),
        "reproduction": (
            "cd $(git rev-parse --show-toplevel) && "
            "uv run python fixed_case_studies/reaudit/run_audit.py --write; "
            "sha256sum -c fixed_case_studies/reaudit/SHA256SUMS"
        ),
    }
    (BUNDLE / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    files = []
    for path in sorted(BUNDLE.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        rel = path.relative_to(ROOT).as_posix()
        if path.name in {"MANIFEST.json", "SHA256SUMS"}:
            continue
        files.append(
            {"path": rel, "sha256": _sha256(path), "bytes": path.stat().st_size}
        )
    status = json.loads((BUNDLE / "FINDING_STATUS.json").read_text())
    manifest = {
        "schema": "vangja-reaudit-manifest/1",
        "activity": "B-03 re-audit of the 27 historical S1 findings",
        "task_id": "T-010",
        "base_sha": BASE_SHA,
        "audited_sha": head,
        "head_sha": head,
        "head_sha_semantics": (
            "the code commit the row commands ran at; the bundle is committed "
            "as its child, so the file hashes describe the PR-head tree, not "
            "this commit"
        ),
        "verify_hashes_at": (
            "the PR head commit that adds fixed_case_studies/reaudit/"
        ),
        "fixed_point": (
            "MANIFEST.json cannot contain its own sha256, so `files` covers "
            "every bundle file except MANIFEST.json and SHA256SUMS; "
            "SHA256SUMS covers every file including MANIFEST.json. The commit "
            "that adds MANIFEST.json and SHA256SUMS is the fixed point: at "
            "that tip and on the same branch a regeneration moves only this "
            "manifest and its SHA256SUMS line. A detached HEAD or a "
            "differently named branch also changes `branch` and "
            "`generated_at`, so re-derive the seal there instead of editing "
            "it. This follows the mechanism summary bundle's `fixed_point` "
            "and the confirmation bundle's `git.note`."
        ),
        "branch": branch,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
        "command_environment": dict(COMMAND_ENVIRONMENT),
        "n_findings": status["n_findings"],
        "status_counts": status["status_counts"],
        "routed_rows": status["routed_rows"],
        "routed_count": status["routed_count"],
        "unaccounted": status["unaccounted"],
        "n_fix_claims": len(FIX_CLAIMS),
        "fix_claims_corrected": [
            claim["id"] for claim in FIX_CLAIMS if claim["verdict"] == "corrected"
        ],
        "files": files,
        "n_files": len(files),
        "logs": [
            {
                "path": str(path),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(LOGS_DIR.glob("*"))
            if path.is_file()
            and path.suffix in {".txt", ".json", ".err", ".log"}
            and ".bak" not in path.name
        ],
        "n_logs": len(
            [
                path
                for path in LOGS_DIR.glob("*")
                if path.is_file()
                and path.suffix in {".txt", ".json", ".err", ".log"}
                and ".bak" not in path.name
            ]
        ),
        "bundle_sha256": hashlib.sha256(
            "".join(f"{item['sha256']}  {item['path']}\n" for item in files).encode()
        ).hexdigest(),
        "notes": [
            "One directory is declared as the evidence artifact: fixed_case_studies/reaudit/.",
            "Raw long logs (pytest tails, mutation/revert transcripts) stay under "
            ".pi/artifacts/tasks/T-010/logs/ (gitignored) and are named in the PR body.",
            "The historical snapshots 8028c51 and 74962f7 are local git objects; no network "
            "fetch was used.",
            "head_sha is the code commit the commands ran at; the bundle is "
            "committed as its child. CITATIONS.json records the sha256 of every "
            "repository path each row and fix claim cites; "
            "tests/test_reaudit_findings.py::"
            "test_cited_paths_are_unchanged_since_generation compares those "
            "digests with the current tree without running a command, and "
            "test_audited_code_is_unchanged_since_generation is the named "
            "F-013 pin retirement (per-row content, not a global file touch). "
            "run_audit.py --check re-runs every command at the PR head and "
            "compares it with the committed evidence after normalizing only "
            "the documented volatile tokens.",
            "Every cited path is pinned by content in CITATIONS.json (all 36 "
            "ids). Paths no row cites are deliberately not pinned; every row "
            "command is still replayed by run_audit.py --check, which compares "
            "the recorded output window (truncated commands pin their full "
            "search space). See ADR D-019/D-020/D-026.",
            "manifest.json (lowercase) is the provenance manifest the pre-merge "
            "gate reads (commit_sha + seeds); MANIFEST.json is this audit manifest.",
            "Reseal provenance: `branch` and `generated_at` name the commit that "
            "resealed this manifest (work/T-030-p110-repeated-seeds), not the "
            "T-010 run. Reseals so far: T-026 added the two "
            "fixed_case_studies/paper_tables/*.py paths to CITATIONS.json and to "
            "WS-I-011's search-space tuple in run_audit.py; T-027 added "
            "fixed_case_studies/jss_paper/build.py to the same two places; T-028 "
            "added fixed_case_studies/historical_provenance/attempt_reproduction.py "
            "to the same two places; T-029 added "
            "fixed_case_studies/stocks/05_run_ablations.py to the WS-I-011 "
            "citation set and refreshed this bundle with run_audit.py --write "
            "after the cited fixed_case_studies/README.md was updated; T-030 "
            "added fixed_case_studies/stocks/09_repeated_seeds.py to the same "
            "WS-I-011 citation set and refreshed this bundle with run_audit.py "
            "--write after the cited fixed_case_studies/README.md was updated; "
            "T-031 added fixed_case_studies/stocks/10_posterior_predictive.py to "
            "the same WS-I-011 citation set and refreshed this bundle with "
            "run_audit.py --write after the cited fixed_case_studies/README.md "
            "was updated; a second T-031 reseal refreshed the pins after the "
            "methodologist-required reporting clarifications and a third after "
            "the critic-required schema-note/recomputability wording fixes (no "
            "design, status or rule change); T-032 added "
            "fixed_case_studies/stocks/11_negative_transfer.py to the same "
            "WS-I-011 citation set and refreshed this bundle with run_audit.py "
            "--write after the cited fixed_case_studies/README.md was updated; "
            "a second T-032 reseal refreshed the pins after the truthful "
            "no-seed MANIFEST metadata and README citation update (no design, "
            "status or rule change); T-033 added "
            "fixed_case_studies/stocks/12_four_arm.py to the same WS-I-011 "
            "citation set and refreshed this bundle with run_audit.py --write "
            "after the cited fixed_case_studies/README.md was updated (no "
            "design, status or rule change); T-034 added "
            "fixed_case_studies/stocks/13_covariance_comparison.py to the same "
            "WS-I-011 citation set and refreshed this bundle with run_audit.py "
            "--write (no design, status or rule change); T-035 added "
            "fixed_case_studies/stocks/14_seasonal_diagnostics.py to the same "
            "WS-I-011 citation set and refreshed this bundle with run_audit.py "
            "--write (attempt 1; README update and final reseal in a later "
            "attempt; no design, status or rule change); T-036 added "
            "fixed_case_studies/stocks/15_parametric_sensitivity.py to the "
            "same WS-I-011 citation set and refreshed this bundle with "
            "run_audit.py --write after the cited fixed_case_studies/README.md "
            "was updated (no design, status or rule change); T-037 added "
            "fixed_case_studies/stocks/16_calibration.py to the same WS-I-011 "
            "citation set and refreshed this bundle with run_audit.py --write "
            "after the cited fixed_case_studies/README.md was updated (no "
            "design, status or rule change); T-038 added "
            "fixed_case_studies/p2_3_evidence/__init__.py and "
            "fixed_case_studies/p2_3_evidence/build.py to the same WS-I-011 "
            "citation set and refreshed this bundle with run_audit.py --write "
            "after the cited fixed_case_studies/README.md was updated (no "
            "design, status or rule change); T-039 added "
            "fixed_case_studies/stocks/17_scaling_sensitivity.py to the same "
            "WS-I-011 citation set and refreshed this bundle with "
            "run_audit.py --write (attempt 1; README update and final reseal "
            "in a later attempt; no design, status or rule change). All were "
            "forced by "
            "tests/test_reaudit_findings.py::test_i011_citations_cover_the_negative_search_space "
            "or the cited-path pin; no finding status or MANIFEST.logs count "
            "changed.",
        ],
    }
    (BUNDLE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    sums = []
    for path in sorted(BUNDLE.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        rel = path.relative_to(ROOT).as_posix()
        sums.append(f"{_sha256(path)}  {rel}")
    (BUNDLE / "SHA256SUMS").write_text("\n".join(sums) + "\n")


# ---------------------------------------------------------------------------
# Review response: status corrections and fix provenance (critic/methodologist)
# ---------------------------------------------------------------------------

# The reviewers asked for one rule: status describes the defect's object at
# HEAD; disposition names the owner of the remainder.  A manuscript-only
# residual is therefore still-open + routed:B-05, not fixed.  The public
# container/default-branch residuals are still-open + routed:B-10.
STATUS_OVERRIDES = {
    "WS-M-003": (
        "still-open",
        "routed:B-05",
        "The study reports the baselines, but the finding's object is the abstract/body text, which is local-only and still omits them; the paper is B-05.",
    ),
    "WS-M-007": (
        "still-open",
        "routed:B-05",
        "The study now writes commit/data-hash/manifest provenance, but the finding's object is the paper's reproducibility sentence, which is local-only and unchanged; the paper is B-05 (same claim as WS-R-014).",
    ),
    "WS-S-006": (
        "still-open",
        "routed:B-05",
        "The study still fits the target with MAP (runner.py:278) and the manuscript must disclose that; the object is the paper's presentation, so the row is still-open + B-05, consistently with WS-S-001.",
    ),
    "WS-S-007": (
        "still-open",
        "routed:B-05",
        "The mechanism is now in place (mcmc_diagnostics in fit_info, persisted source fit_info, real-nutpie unit trace) but the finding's object — diagnostics for the case-study models — needs the study-shape confirmation run; that is T-001/B-05. The code tests do not substitute for the 2x500 source trace.",
    ),
    "WS-R-003": (
        "still-open",
        "routed:B-10",
        "The Singularity/SLURM entry point is retired for this run and the current path is the committed uv.lock, but the historical .def files still exist and still float PyMC/JAX; the public packaging check is B-10, not a closed row here.",
    ),
    "WS-H-001": (
        "still-open",
        "routed:B-05",
        "The new study has one frozen config, but the finding's object is the two local manuscript tables; removing/replacing them is B-05.",
    ),
}
for _row in ROWS:
    if _row["id"] in STATUS_OVERRIDES:
        _row["status"], _row["disposition"], _extra = STATUS_OVERRIDES[_row["id"]]
        _row["notes"] = _row["notes"].rstrip() + " REVIEW: " + _extra
        _row["test"] = ""

# WS-R-015: the Wikipedia half is fixed, the price half is not.  A status of
# "fixed" would claim the whole finding cannot recur, but a fresh clone still
# refetches live yfinance prices because no price snapshot is committed.
# RV-012 R1.  The disposition stays routed:B-07 (the archive is B-07's job).
STATUS_REWRITES = {
    "WS-R-015": (
        "still-open",
        "routed:B-07",
        "Half fixed: the constituent universe is reconstructed from a frozen Wikipedia "
        "revision (oldid=1306326561) and the guard test passes. The price half is NOT "
        "fixed: no price snapshot is committed (git ls-tree HEAD "
        "fixed_case_studies/stocks/data/ is empty; .gitignore:182 "
        "`fixed_case_studies/**/data/` ignores the directory, and the generic `data/` "
        "rule is line 176), so a fresh clone refetches live yfinance data and the "
        "revisable-snapshot defect recurs at HEAD. The exact archival copy is B-07 "
        "(routed, waiver required).",
    ),
}
for _row in ROWS:
    if _row["id"] in STATUS_REWRITES:
        _row["status"], _row["disposition"], _row["notes"] = STATUS_REWRITES[_row["id"]]
        _row["test"] = ""

# How each fixed row's test discriminates the defect.  A mutation transcript is
# the strongest evidence; for study-design rows the historical file at the
# cited snapshot is the pre-fix probe and the cited test imports a module or
# function that did not exist there (it fails, not passes, on the old tree).
DISCRIMINATION_NOTE = {
    "WS-M-001": (
        "pre-fix probe 74962f7:case_studies/stocks/run_vangja.py:86 selects a grid "
        "(`params = product(`) and fixed_case_studies/ did not exist at 8028c51; "
        "the test calls the new confirmation guard (SystemExit without the flag) "
        "and resolve_configs(None) == [SELECTED_CONFIG]"
    ),
    "WS-M-002": (
        "pre-fix probe 74962f7:case_studies/smart_home/run_prophet.py imports "
        "vangja; the test asserts fixed_case_studies/baselines.py has no vangja "
        "import and uses statsmodels"
    ),
    "WS-M-004": (
        "pre-fix probe 8028c51:case_studies/smart_home/metrics.csv:1 is a "
        "per-series table; the test imports both registries and asserts one "
        "frozen matrix per study"
    ),
    "WS-M-005": (
        "pre-fix probe 74962f7:case_studies/smart_home/run_vangja.py:218 appends "
        "rows with no CI; the test exercises the paired block bootstrap"
    ),
    "WS-M-006": (
        "pre-fix probe 8028c51:src/vangja/utils.py:315 calls sklearn MAPE; the "
        "test exercises the epsilon exclusion and the median aggregate"
    ),
    "WS-S-002": "mutation of the fixed line (mutation-WS-S-002.txt)",
    "WS-S-003": "mutation of the fixed line (mutation-WS-S-003.txt)",
    "WS-S-005": (
        "mutation of the fixed line (mutation-WS-S-005.txt) plus the 8028c51 "
        "pre-fix TypeError probe (prefix-target_accept-8028c51.txt)"
    ),
    "WS-S-008": (
        "pre-fix probe 74962f7:case_studies/stocks/run_vangja.py:312 fits the "
        "source with ADVI; the test asserts the confirmation default is nuts and "
        "the runner fits nuts/nutpie"
    ),
    "WS-S-012": "mutation of the fixed line (mutation-WS-S-012.txt)",
    "WS-D-001": "mutation of the fixed line (mutation-WS-D-001.txt)",
    "WS-I-002": "mutation of the fixed line (mutation-WS-I-002.txt)",
    "WS-R-001": "mutation of the fixed line (mutation-WS-R-001.txt)",
    "WS-R-004": (
        "8028c51 pre-fix TypeError probe (prefix-random_seed-8028c51.txt)"
    ),
    "WS-R-005": "mutation of the fixed line (mutation-WS-R-005.txt)",
    "WS-H-001": (
        "pre-fix probe 8028c51:case_studies/smart_home/metrics.csv:1 is the "
        "per-series/ablation two-table layout; the test asserts one frozen "
        "config and no per-series registry"
    ),
}
for _row in ROWS:
    _row["discrimination"] = DISCRIMINATION_NOTE.get(_row["id"], "")

# Fixed-row provenance: the fix commit is the `git log -S<symbol>` result at
# HEAD (the a562629 branch was squashed into 6c8a5a7); the historical line is
# the pre-fix location in the 8028c51 or 74962f7 snapshot.  Each row also
# carries the literal command and its raw output in evidence/<id>.txt.
FIX_META = {
    "WS-M-001": (
        "6c8a5a7",
        "74962f7:case_studies/stocks/run_vangja.py:86 (`params = product(`)",
        "SELECTED_CONFIG",
        "fixed_case_studies/stocks/config.py",
    ),
    "WS-M-002": (
        "6c8a5a7",
        "74962f7:case_studies/smart_home/run_prophet.py:5 (`from vangja import ...`)",
        "statsmodels",
        "fixed_case_studies/baselines.py",
    ),
    "WS-M-004": (
        "6c8a5a7",
        "8028c51:case_studies/smart_home/metrics.csv:1 (per-series grid table)",
        "MAIN_MATRIX",
        "fixed_case_studies/smart_home/config.py",
    ),
    "WS-M-005": (
        "6c8a5a7",
        "74962f7:case_studies/smart_home/run_vangja.py:218 (`to_csv` append, no CI)",
        "paired_transfer_comparison",
        "fixed_case_studies/common.py",
    ),
    "WS-M-006": (
        "6c8a5a7",
        "8028c51:src/vangja/utils.py:315 (`mean_absolute_percentage_error` call)",
        "REL_MAE_EPSILON",
        "fixed_case_studies/common.py",
    ),
    "WS-S-002": (
        "6c8a5a7",
        "8028c51:src/vangja/components/linear_trend.py:370 (+abs), :622 (+sqr)",
        "sqr(slope - slope_mean)",
        "src/vangja/components/linear_trend.py",
    ),
    "WS-S-003": (
        "6c8a5a7",
        "8028c51:src/vangja/components/fourier_seasonality.py:261-263 vs :356-363, :446-453",
        "n_obs_min",
        "src/vangja/components/fourier_seasonality.py",
    ),
    "WS-S-005": (
        "6c8a5a7",
        "8028c51:src/vangja/time_series.py:295-302 (no target_accept), :441-454",
        "self.target_accept = target_accept",
        "src/vangja/time_series.py",
    ),
    "WS-S-008": (
        "6c8a5a7",
        "74962f7:case_studies/stocks/run_vangja.py:312 (`method=\"advi\"`)",
        "source_method",
        "fixed_case_studies/stocks/runner.py",
    ),
    "WS-S-012": (
        "6c8a5a7",
        "8028c51:src/vangja/components/linear_trend.py:204 (main-only +delta hack)",
        "end-of-history",
        "src/vangja/components/linear_trend.py",
    ),
    "WS-D-001": (
        "6c8a5a7",
        "8028c51:src/vangja/utils.py:315 (`mean_absolute_percentage_error` call)",
        "relative_mae",
        "src/vangja/utils.py",
    ),
    "WS-I-002": (
        "6c8a5a7",
        "8028c51:src/vangja/time_series.py:441-457 (step + nuts_sampler)",
        "nuts_sampler",
        "src/vangja/time_series.py",
    ),
    "WS-R-001": (
        "6c8a5a7",
        "8028c51:pyproject.toml:16-20 (no PyMC)",
        "pymc[nutpie]",
        "pyproject.toml",
    ),
    "WS-R-004": (
        "6c8a5a7",
        "8028c51:src/vangja/time_series.py:280 (no random_seed), :440-448",
        "random_seed",
        "src/vangja/time_series.py",
    ),
    "WS-R-005": (
        "7274b2d",
        "8028c51:case_studies/submit_ablation.slurm:58-60 (ablation_fast/full/classical)",
        "run_vangja.py",
        "case_studies/submit_ablation.slurm",
    ),
}
for _row in ROWS:
    if _row["id"] in FIX_META:
        (
            _row["fix_commit"],
            _row["historical_line"],
            _row["fix_symbol"],
            _row["fix_path"],
        ) = FIX_META[_row["id"]]
        _row["fix_command"] = (
            f"git log -S'{_row['fix_symbol']}' --oneline -- {_row['fix_path']}"
        )
    else:
        _row["fix_commit"] = ""
        _row["historical_line"] = ""
        _row["fix_symbol"] = ""
        _row["fix_path"] = ""
        _row["fix_command"] = ""

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="run the audit and write the bundle")
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="rewrite MANIFEST.json/SHA256SUMS from the existing table (after final logs)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="re-run every command at the current head and compare with the committed evidence",
    )
    args = parser.parse_args()
    if args.manifest_only:
        status = json.loads((BUNDLE / "FINDING_STATUS.json").read_text())
        _write_manifest(ROWS, head_override=status["audited_sha"])
        print(f"rewrote the manifest at audited code sha {status['audited_sha']}")
        return 0
    if args.check:
        return _check(ROWS)
    if not args.write:
        parser.print_help()
        return 0
    print(f"auditing at {subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()}")
    _write_evidence(ROWS)
    _write_shared_evidence()
    _write_status(ROWS)
    _write_citations()
    _write_manifest(ROWS)
    print(f"wrote {len(ROWS)} evidence files and the bundle under {BUNDLE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

