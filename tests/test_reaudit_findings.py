"""Re-audit (B-03 / T-010) regression tests for the historical S1 findings.

The re-audit bundle lives in ``fixed_case_studies/reaudit/``.  Every fixed row
of ``FINDING_STATUS.json`` cites a test node that is executed at the PR head;
this module contains the targeted tests added for rows that had no
discriminating test before, plus the structural check that keeps the table and
the evidence cover exact.

The structural test intentionally fails if a row is dropped: the 27 master S1
IDs of ``Vangja-project/audit/FINDINGS.md`` §A.1 are listed here literally.
"""

from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "fixed_case_studies" / "reaudit"

MASTER_S1_IDS = [
    "WS-M-001",
    "WS-M-002",
    "WS-M-003",
    "WS-M-004",
    "WS-M-005",
    "WS-M-006",
    "WS-M-007",
    "WS-S-001",
    "WS-S-002",
    "WS-S-003",
    "WS-S-005",
    "WS-S-006",
    "WS-S-007",
    "WS-S-008",
    "WS-S-010",
    "WS-S-012",
    "WS-D-001",
    "WS-I-002",
    "WS-I-011",
    "WS-R-001",
    "WS-R-003",
    "WS-R-004",
    "WS-R-005",
    "WS-R-009",
    "WS-R-014",
    "WS-R-015",
    "WS-H-001",
]
FIX_CLAIM_IDS = [
    "F-4",
    "F-5",
    "F-6",
    "F-7",
    "F-9",
    "F-11",
    "P0-10",
    "P0-13",
    "P0-16",
]
STATUSES = {"fixed", "still-open", "refuted", "retired"}
# Routed rows are explicit out-of-scope residues; every one needs a waiver.
DISPOSITIONS = {
    "closed:T-010",
    "routed:B-05",
    "routed:B-07",
    "routed:B-10",
    "human-gate",
}


def _status_table() -> dict:
    path = BUNDLE / "FINDING_STATUS.json"
    assert path.exists(), f"missing re-audit bundle table: {path}"
    return json.loads(path.read_text())


def _fix_claims() -> dict:
    path = BUNDLE / "FIX_CLAIMS.json"
    assert path.exists(), f"missing re-audit fix-claims table: {path}"
    return json.loads(path.read_text())


def _test_node_exists(node: str) -> bool:
    """Return True when ``path::Class::name`` exists in the test file."""
    node = re.sub(r"\[.*\]$", "", node.strip())
    parts = node.split("::")
    path, names = ROOT / parts[0], parts[1:]
    if not path.exists():
        return False
    tree = ast.parse(path.read_text())
    body = tree.body
    if len(names) == 1:
        return any(
            (
                isinstance(item, ast.FunctionDef)
                or isinstance(item, ast.ClassDef)
            )
            and item.name == names[0]
            for item in body
        )
    if len(names) == 2:
        for item in body:
            if isinstance(item, ast.ClassDef) and item.name == names[0]:
                return any(
                    isinstance(sub, ast.FunctionDef) and sub.name == names[1]
                    for sub in item.body
                )
    return False


def test_status_table_covers_every_master_s1():
    """Exactly the 27 master S1 IDs, one row each, with complete evidence."""
    table = _status_table()
    rows = table["findings"]
    ids = [row["id"] for row in rows]

    assert len(ids) == 27, f"expected 27 rows, got {len(ids)}"
    assert len(set(ids)) == 27, "duplicate finding id in the status table"
    assert set(ids) == set(MASTER_S1_IDS), (
        f"missing={sorted(set(MASTER_S1_IDS) - set(ids))} "
        f"extra={sorted(set(ids) - set(MASTER_S1_IDS))}"
    )

    for row in rows:
        for field in (
            "id",
            "title",
            "status",
            "command",
            "output_file",
            "test",
            "disposition",
            "notes",
        ):
            assert field in row, f"{row.get('id')}: missing field {field}"
        assert row["status"] in STATUSES, row["id"]
        assert row["disposition"] in DISPOSITIONS, row["id"]
        assert str(row["command"]).strip(), row["id"]
        assert str(row["disposition"]).strip(), row["id"]
        assert str(row["title"]).strip(), row["id"]
        assert str(row["notes"]).strip(), row["id"]

        evidence = BUNDLE / row["output_file"]
        assert evidence.exists(), f"{row['id']}: missing {evidence}"
        assert evidence.stat().st_size > 0, f"{row['id']}: empty {evidence}"
        text = evidence.read_text()
        assert text.startswith("# finding:"), row["id"]
        assert "# command:" in text, f"{row['id']}: evidence has no command header"
        assert "# exit_code:" in text, f"{row['id']}: evidence has no exit code"

        if row["status"] == "fixed":
            assert row["test"].strip(), f"{row['id']}: fixed row has no test"
            assert _test_node_exists(row["test"]), (
                f"{row['id']}: cited test does not exist: {row['test']}"
            )
            assert row.get("fix_commit", "").strip(), (
                f"{row['id']}: fixed row has no fix commit"
            )
            assert row.get("historical_line", "").strip(), (
                f"{row['id']}: fixed row has no historical line"
            )
            assert row.get("fix_command", "").strip(), (
                f"{row['id']}: fixed row has no git log -S derivation"
            )
            assert row.get("discrimination", "").strip(), (
                f"{row['id']}: fixed row does not say how the test discriminates"
            )
            assert "git log -S" in row["fix_command"], row["id"]
            assert "# exit_code: 0" in text, (
                f"{row['id']}: fixed-row command did not exit 0"
            )
            # RV-012 R2: the raw git log -S output is in the evidence and the
            # recorded fix commit is one of the commits it returns.
            assert "# --- fix derivation (git log -S) ---" in text, (
                f"{row['id']}: evidence has no fix derivation block"
            )
            derivation = text.split("# --- fix derivation (git log -S) ---", 1)[1]
            assert row["fix_commit"] in derivation, (
                f"{row['id']}: fix commit {row['fix_commit']} is not in the "
                f"git log -S output"
            )


def test_fix_claims_table_covers_all_nine_rows():
    """The secondary README §2 table covers all nine claims with evidence."""
    table = _fix_claims()
    rows = table["claims"]
    ids = [row["id"] for row in rows]
    assert len(ids) == 9, f"expected 9 rows, got {len(ids)}"
    assert set(ids) == set(FIX_CLAIM_IDS)
    for row in rows:
        assert row["verdict"] in {"supported", "corrected"}
        assert str(row["command"]).strip(), row["id"]
        assert str(row["observed"]).strip(), row["id"]
        assert row.get("fix_command", "").strip(), (
            f"{row['id']}: fix claim has no git log -S derivation"
        )
        assert row.get("fix_commit", "").strip(), row["id"]
        evidence = BUNDLE / row["output_file"]
        assert evidence.exists(), f"{row['id']}: missing {evidence}"
        assert evidence.stat().st_size > 0, f"{row['id']}: empty {evidence}"
        text = evidence.read_text()
        assert "# --- fix derivation (git log -S) ---" in text, row["id"]
        assert row["fix_commit"] in text.split(
            "# --- fix derivation (git log -S) ---", 1
        )[1], row["id"]
        if row["verdict"] == "supported" and row.get("test"):
            assert _test_node_exists(row["test"]), row["id"]


def test_census_matches_the_rows_and_has_no_unaccounted_entry():
    """The census is derived from the rows and leaves nothing unaccounted."""
    table = _status_table()
    rows = table["findings"]
    counts = {status: 0 for status in STATUSES}
    for row in rows:
        counts[row["status"]] += 1
    assert table["status_counts"] == counts
    assert table["unaccounted"] == 0
    # RV-012 R1: WS-R-015's price half is not fixed; the reviewed census is
    # 15 fixed + 0 refuted + 0 retired + 12 still-open, 13 routed.
    assert counts == {
        "fixed": 15,
        "refuted": 0,
        "retired": 0,
        "still-open": 12,
    }, counts
    assert table["routed_count"] == 13


def test_r015_is_still_open_because_prices_are_not_archived():
    """WS-R-015: the Wikipedia half is fixed, the yfinance half is still open.

    RV-012 R1: no price snapshot is committed, so a fresh clone refetches live
    data and the revisable-snapshot defect recurs at HEAD.  This test fails if
    the row is re-labelled fixed without an archival price snapshot.
    """
    import subprocess

    table = _status_table()
    row = next(item for item in table["findings"] if item["id"] == "WS-R-015")
    assert row["status"] == "still-open", row["status"]
    assert row["disposition"] == "routed:B-07"
    assert "price" in row["notes"].lower()
    tree = subprocess.run(
        ["git", "ls-tree", "HEAD", "fixed_case_studies/stocks/data/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert tree.returncode == 0
    assert tree.stdout.strip() == "", (
        "a committed stock price snapshot now exists; WS-R-015 no longer has "
        "an open price half and the row must be re-audited"
    )
    ignored = subprocess.run(
        ["git", "check-ignore", "fixed_case_studies/stocks/data/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert ignored.returncode == 0, "stocks/data/ is no longer gitignored"


def test_audited_code_is_unchanged_since_generation():
    """No audited code changed after the evidence was generated.

    The bundle is committed as a child of the audited SHA.  If a later commit
    touches anything outside ``fixed_case_studies/reaudit/`` the evidence is
    stale and must be regenerated; this test is the freshness gate for the
    rows' ``audited_sha`` header.
    """
    import subprocess

    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    audited = manifest["head_sha"]
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{audited}..HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    stale = [
        line
        for line in proc.stdout.splitlines()
        if line and not line.startswith("fixed_case_studies/reaudit/")
    ]
    assert stale == [], (
        "audited code changed after evidence generation; regenerate the bundle "
        f"and commit it last: {stale}"
    )


def test_fix_derivations_resolve_at_head():
    """Every fixed row's git log -S command returns its recorded fix commit."""
    import subprocess

    table = _status_table()
    for row in table["findings"]:
        if row["status"] != "fixed":
            continue
        proc = subprocess.run(
            row["fix_command"], shell=True, cwd=ROOT, capture_output=True, text=True
        )
        assert proc.returncode == 0, (row["id"], proc.stderr)
        assert row["fix_commit"] in proc.stdout, (
            f"{row['id']}: {row['fix_command']} returned no {row['fix_commit']}"
        )


# ---------------------------------------------------------------------------
# Targeted regression tests for rows that had no discriminating test before.
# ---------------------------------------------------------------------------


def _confirmation_module():
    """Import the numbered stocks confirmation script as a module."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "stocks_confirmation_script",
        ROOT / "fixed_case_studies/stocks/03_run_confirmation.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_m001_no_test_horizon_selection(monkeypatch):
    """WS-M-001: the study registry is frozen; confirmation may not re-select.

    Behavioural, not prose: the confirmation entry point refuses to score
    without the approval flag, and its default config set is exactly
    ``[SELECTED_CONFIG]`` (never a grid, never a per-series best).
    """
    import argparse
    import sys

    from fixed_case_studies.stocks import config as cfg

    module = _confirmation_module()
    monkeypatch.setattr(sys, "argv", ["03_run_confirmation.py"])
    with pytest.raises(SystemExit) as excinfo:
        module.main()
    assert "refusing to score confirmation" in str(excinfo.value).lower()
    assert module.resolve_configs(argparse.Namespace(configs=None)) == [
        cfg.SELECTED_CONFIG
    ]
    assert module.resolve_configs(argparse.Namespace(configs=["explicit"])) == [
        "explicit"
    ]
    assert cfg.SELECTED_CONFIG in cfg.CONFIGS


def test_m002_baselines_are_not_vangja_arms():
    """WS-M-002: the new baselines are classical packages, not Vangja arms."""
    text = (ROOT / "fixed_case_studies/baselines.py").read_text()
    assert "from vangja" not in text
    assert "import vangja" not in text
    assert "from statsmodels.tsa.arima.model import ARIMA" in text
    assert "from statsmodels.tsa.holtwinters import ExponentialSmoothing" in text
    descriptions = (ROOT / "fixed_case_studies/baselines.py").read_text()
    assert "Random-walk persistence" in descriptions
    assert "'prophet'" not in descriptions.lower()
    assert "'timeseers'" not in descriptions.lower()


def test_m004_one_frozen_config_per_study():
    """WS-M-004/WS-H-001: one frozen config per study, never a per-series best."""
    from fixed_case_studies.smart_home import config as home_config
    from fixed_case_studies.stocks import config as stock_config

    assert len(stock_config.MAIN_MATRIX) <= 8
    assert stock_config.SELECTED_CONFIG in stock_config.MAIN_MATRIX
    assert stock_config.SELECTED_CONFIG in stock_config.CONFIGS
    assert len(home_config.MAIN_MATRIX) <= 8
    # The registry and the run matrix are the same object: every config spans
    # all four appliances and no per-appliance name can be selected.
    assert list(home_config.CONFIGS.keys()) == home_config.MAIN_MATRIX
    assert all("Furnace" not in name for name in home_config.MAIN_MATRIX)
    assert all("Fridge" not in name for name in home_config.MAIN_MATRIX)


def test_s006_map_estimates_are_labelled():
    """WS-S-006: the study says MAP is a point estimate and records it."""
    readme = (ROOT / "fixed_case_studies/README.md").read_text()
    assert "MAP is a point estimate" in readme
    runner = (ROOT / "fixed_case_studies/stocks/runner.py").read_text()
    assert 'method: str = "mapx"' in runner
    common = (ROOT / "fixed_case_studies/common.py").read_text()
    assert '"fit_info": getattr(model, "fit_info", {})' in common


def test_s008_confirmation_uses_nuts_source():
    """WS-S-008: confirmation fits the context with NUTS, not mean-field ADVI."""
    confirmation = (
        ROOT / "fixed_case_studies/stocks/03_run_confirmation.py"
    ).read_text()
    assert 'choices=["advi", "nuts"], default="nuts"' in confirmation
    runner = (ROOT / "fixed_case_studies/stocks/runner.py").read_text()
    assert 'method="nuts"' in runner
    assert 'nuts_sampler="nutpie"' in runner
    assert 'method="advi"' in runner  # development screening only
    assert "development screening only" in runner


def test_r001_pymc_is_a_declared_dependency():
    """WS-R-001: PyMC is a declared, bounded runtime dependency."""
    with open(ROOT / "pyproject.toml", "rb") as handle:
        pyproject = tomllib.load(handle)
    deps = pyproject["project"]["dependencies"]
    assert any("pymc" in dep for dep in deps), deps
    assert any("pymc[nutpie]~=6.4" == dep for dep in deps), deps
    assert (ROOT / "uv.lock").exists()


def test_r005_slurm_pipeline_scripts_exist():
    """WS-R-005: every SLURM pipeline points at a script that exists."""
    text = (ROOT / "case_studies/submit_ablation.slurm").read_text()
    scripts = set(re.findall(r'SCRIPT="([^"]+)"', text))
    assert scripts, "no SCRIPT mapping found in submit_ablation.slurm"
    # The historical broken names must be gone.
    assert "ablation_fast.py" not in scripts
    assert "ablation_full.py" not in scripts
    assert "classical_baselines.py" not in scripts
    for script in scripts:
        locations = list((ROOT / "case_studies").glob(f"*/{script}"))
        assert locations, f"{script} is referenced but does not exist"
    assert 'PIPELINE="' in text


def test_r009_study_code_lives_in_the_repository():
    """WS-R-009: the study entry point and the library ship together."""
    assert (ROOT / "fixed_case_studies/run_pipeline.py").exists()
    assert (ROOT / "src/vangja/time_series.py").exists()
    assert (ROOT / "fixed_case_studies/stocks/config.py").exists()
    # The old un-named branch is no longer the source of truth for the study.
    slurm = (ROOT / "case_studies/submit_ablation.slurm").read_text()
    assert "stocks_use_case" not in slurm


def test_r015_wikipedia_revision_is_frozen():
    """WS-R-015: the S&P 500 universe is reconstructed from a frozen revision."""
    from vangja.datasets.stocks import _SP500_WIKI_URL

    assert "oldid=" in _SP500_WIKI_URL
    assert "2025-08-25" in (ROOT / "src/vangja/datasets/stocks.py").read_text()


def test_s007_source_fit_info_survives_the_cache(tmp_path, monkeypatch):
    """WS-S-007: the cached context fit must carry its own diagnostics.

    The stocks runner caches the context trace separately from the target MAP
    fit; ``fit_info`` (including ``mcmc_diagnostics``) must be persisted with
    it, otherwise the cell manifest still has no context diagnostics.
    """
    from fixed_case_studies.stocks import runner as stock_runner

    class _Source:
        trace = {"posterior": {}}
        t_scale_params = {
            "ds_min": __import__("pandas").Timestamp("2012-01-01"),
            "ds_max": __import__("pandas").Timestamp("2013-12-31"),
        }
        fit_info = {
            "method": "nuts",
            "mcmc_diagnostics": {"max_r_hat": 1.004, "min_bfmi": 0.62},
        }

    monkeypatch.setattr(stock_runner, "fit_source", lambda *a, **k: _Source())
    first = stock_runner.load_or_fit_source(
        __import__("pandas").DataFrame(),
        origin="2013-01-01",
        method="nuts",
        seed=42,
        cache_dir=tmp_path / "cache",
    )
    second = stock_runner.load_or_fit_source(
        __import__("pandas").DataFrame(),
        origin="2013-01-01",
        method="nuts",
        seed=42,
        cache_dir=tmp_path / "cache",
    )
    assert first.fit_info["mcmc_diagnostics"]["max_r_hat"] == 1.004
    assert second.fit_info == first.fit_info


def test_s007_smart_home_temp_fit_info_survives_the_cache(tmp_path, monkeypatch):
    """The smart-home temperature cache must persist fit_info too (WS-S-007)."""
    import pandas as pd

    from fixed_case_studies.smart_home import runner as home_runner

    class _Temp:
        trace = {"posterior": {}}
        t_scale_params = {
            "ds_min": pd.Timestamp("2015-01-01"),
            "ds_max": pd.Timestamp("2016-03-31"),
        }
        fit_info = {
            "method": "nuts",
            "mcmc_diagnostics": {"max_r_hat": 1.002, "min_bfmi": 0.71},
        }

    monkeypatch.setattr(home_runner, "fit_temp_model", lambda *a, **k: _Temp())
    first = home_runner.load_or_fit_temp_model(
        pd.DataFrame(),
        split_label="primary",
        scaler="minmax",
        seed=42,
        cache_dir=tmp_path / "temp_cache",
    )
    second = home_runner.load_or_fit_temp_model(
        pd.DataFrame(),
        split_label="primary",
        scaler="minmax",
        seed=42,
        cache_dir=tmp_path / "temp_cache",
    )
    assert first.fit_info["mcmc_diagnostics"]["max_r_hat"] == 1.002
    assert second.fit_info == first.fit_info


def test_fixed_rows_name_a_resolvable_historical_line():
    """Every fixed row's `sha:path:line` must resolve in the local snapshot."""
    import subprocess

    table = _status_table()
    for row in table["findings"]:
        if row["status"] != "fixed":
            continue
        match = re.match(
            r"^(8028c51|74962f7):([^:]+):(\d+)", row["historical_line"]
        )
        assert match, f"{row['id']}: unparseable historical_line {row['historical_line']!r}"
        sha, path, line = match.group(1), match.group(2), int(match.group(3))
        proc = subprocess.run(
            ["git", "show", f"{sha}:{path}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{row['id']}: {sha}:{path} does not exist"
        lines = proc.stdout.splitlines()
        assert 1 <= line <= len(lines), (
            f"{row['id']}: {sha}:{path}:{line} is outside the file "
            f"({len(lines)} lines)"
        )
        # If the row quotes a single token, it must be on that line: this is
        # what catches an off-by-N citation (the first version of this test
        # only checked the line was in range).
        quoted = re.search(r"`([^`]+)`", row["historical_line"])
        if quoted and path.endswith(".py"):
            token = quoted.group(1).replace(" ...", "").strip()
            if token and "+" not in token:
                assert token in lines[line - 1], (
                    f"{row['id']}: {sha}:{path}:{line} does not contain "
                    f"{token!r}: {lines[line - 1]!r}"
                )
