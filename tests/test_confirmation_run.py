"""The stocks confirmation run contract fixed by G-009 / D-012.

Two things are pinned here, offline, without fitting a model:

* the configuration set the confirmation stage scores is exactly the D-012
  option-2c literal, every name is a real ``stocks/config.py`` arm, and
  ``seasonal_reg_on`` (the only selected/primary model) comes first — the
  order fixes ``seed_for(oi, ci)`` for every confirmation cell;
* ``05_report.py`` writes a paired dependence-aware comparison for *every*
  pre-registered ``FINALIST_PAIRS`` entry, while pair 0 keeps the historical
  ``paired_<stage>.csv/.json`` names and schema that earlier evidence cites.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies import common, run_pipeline  # noqa: E402
from fixed_case_studies.stocks import config as cfg  # noqa: E402


def _load(path: Path, name: str):
    """Import a numbered stage script by path (``05_report.py`` is not a module)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


report = _load(
    REPO_ROOT / "fixed_case_studies" / "stocks" / "05_report.py", "_test_05_report"
)

D012_CONFIGS = (
    "seasonal_reg_on",
    "no_transfer",
    "transfer_only",
    "target_only",
)

PAIR0_COLUMNS = [
    "series",
    "origin",
    "transfer_rel_mae",
    "no_transfer_rel_mae",
    "diff_rel_mae",
    "origin_block",
]


def _synthetic_units(stages=("confirmation",)) -> pd.DataFrame:
    """4 configs x 3 origins x 5 series, deterministic and well separated."""
    rows = []
    for stage in stages:
        for oi, origin in enumerate(["2023-01-01", "2023-07-01", "2024-01-01"]):
            for ci, config in enumerate(D012_CONFIGS):
                for si in range(5):
                    rows.append(
                        {
                            "series": f"S{si}",
                            "origin": origin,
                            "config": config,
                            "stage": stage,
                            "excluded": False,
                            "rel_mae": 0.80 + 0.01 * ci + 0.10 * oi + 0.001 * si,
                        }
                    )
    return pd.DataFrame(rows)


def test_confirmation_configs_are_the_d012_literal():
    assert run_pipeline.CONFIRMATION_CONFIGS == D012_CONFIGS
    assert run_pipeline.CONFIRMATION_CONFIGS[0] == cfg.SELECTED_CONFIG
    assert cfg.SELECTED_CONFIG == "seasonal_reg_on"
    for name in run_pipeline.CONFIRMATION_CONFIGS:
        assert name in cfg.CONFIGS, f"{name} is not a frozen stocks configuration"
        assert cfg.CONFIGS[name].name == name
    # The two pairs the report must be able to produce are exactly the four
    # configs scored, with the selected config in pair 0 and no extras.
    scored = {name for pair in cfg.FINALIST_PAIRS for name in pair}
    assert scored == set(run_pipeline.CONFIRMATION_CONFIGS)
    assert cfg.FINALIST_PAIRS[0][0] == cfg.SELECTED_CONFIG


def test_report_pair_zero_matches_the_direct_comparison(tmp_path):
    units = _synthetic_units()
    written = report.write_paired_reports(units, tmp_path)

    assert [w["pair"] for w in written] == [list(pair) for pair in cfg.FINALIST_PAIRS]

    direct, summary = common.paired_transfer_comparison(
        units, cfg.SELECTED_CONFIG, "no_transfer"
    )
    csv_text = (tmp_path / "paired_confirmation.csv").read_text()
    assert csv_text == direct.to_csv(index=False)
    assert list(direct.columns) == PAIR0_COLUMNS
    assert common.load_json(tmp_path / "paired_confirmation.json") == summary
    assert summary["n_paired_units"] == 3 * 5


def test_report_writes_the_second_finalist_pair_with_the_same_schema(tmp_path):
    units = _synthetic_units()
    report.write_paired_reports(units, tmp_path)

    direct, summary = common.paired_transfer_comparison(
        units, "transfer_only", "target_only"
    )
    csv_path = tmp_path / "paired_confirmation__transfer_only__target_only.csv"
    json_path = tmp_path / "paired_confirmation__transfer_only__target_only.json"
    assert csv_path.read_text() == direct.to_csv(index=False)
    assert list(pd.read_csv(csv_path).columns) == PAIR0_COLUMNS
    assert common.load_json(json_path) == summary
    # 4 configs -> the second pair still joins all 15 target x origin units.
    assert summary["n_paired_units"] == len(direct) == 15


def test_report_reports_both_pairs_for_each_stage(tmp_path):
    units = _synthetic_units(stages=("development", "confirmation"))
    written = report.write_paired_reports(units, tmp_path)

    assert len(written) == 2 * len(cfg.FINALIST_PAIRS)
    assert [w["stage"] for w in written] == [
        "development",
        "development",
        "confirmation",
        "confirmation",
    ]
    expected = {
        "paired_development.csv",
        "paired_development.json",
        "paired_development__transfer_only__target_only.csv",
        "paired_development__transfer_only__target_only.json",
        "paired_confirmation.csv",
        "paired_confirmation.json",
        "paired_confirmation__transfer_only__target_only.csv",
        "paired_confirmation__transfer_only__target_only.json",
    }
    assert {p.name for p in tmp_path.iterdir()} == expected


def test_one_config_frame_still_writes_the_n_paired_units_zero_record(tmp_path):
    units = _synthetic_units()
    units = units[units["config"] == cfg.SELECTED_CONFIG]
    written = report.write_paired_reports(units, tmp_path)

    for row in written:
        assert row["n_paired_units"] == 0
        payload = common.load_json(tmp_path / row["json"])
        assert payload["n_paired_units"] == 0
        assert payload["note"] == "one of the configs is missing; run both first"
        empty = pd.read_csv(tmp_path / row["csv"])
        assert list(empty.columns) == PAIR0_COLUMNS
        assert empty.empty
    assert json.loads(
        (tmp_path / "paired_confirmation.json").read_text()
    )["n_paired_units"] == 0


def test_collect_units_ignores_the_reports_own_units_dump(tmp_path):
    """A rerun must read the cell artifacts, not the previous run's dump.

    ``05_report.py`` writes ``report/units_all.csv`` and then reads every
    ``units_*.csv`` under the results root; the dump matches that glob, so a
    second run averaged each unit with itself (a 1-ULP drift in the paired
    CSVs) and would double-count whenever every unit shares one seed.
    """
    cell = pd.DataFrame(
        {
            "series": ["A", "B"],
            "origin": ["2023-01-01", "2023-01-01"],
            "config": [cfg.SELECTED_CONFIG, cfg.SELECTED_CONFIG],
            "stage": ["confirmation", "confirmation"],
            "n": [1, 1],
            "mae": [1.0, 2.0],
            "rmse": [1.0, 2.0],
            "mape": [0.1, 0.2],
            "mae_scaled": [1.0, 2.0],
            "persistence_mae_scaled": [2.0, 2.0],
            "rel_mae": [0.5, 1.0],
            "excluded": [False, False],
            "seed": [42, 42],
        }
    )
    (tmp_path / "confirmation").mkdir()
    cell.to_csv(
        tmp_path / "confirmation" / f"units_{cfg.SELECTED_CONFIG}__2023-01-01__seed42.csv",
        index=False,
    )
    (tmp_path / "report").mkdir()
    pd.concat([cell, cell, cell]).to_csv(tmp_path / "report" / "units_all.csv", index=False)

    units = report.collect_units(tmp_path)

    assert len(units) == len(cell), "the report's own dump is not an input"
    assert units["rel_mae"].tolist() == cell["rel_mae"].tolist()


# ---------------------------------------------------------------------------
# The committed dashboard is an artifact, not prose (RV-022-F1)
# ---------------------------------------------------------------------------

DASHBOARD = REPO_ROOT / "PROGRESS.md"
BUNDLE = REPO_ROOT / "fixed_case_studies" / "confirmation"
SMART_HOME_ROW = re.compile(
    r"\| `([^`]+)` \| (\d+\.\d{3}) \| (\d+) \| (\d+)% \| (\d+) \|"
)
LAST_RUN_ROW = re.compile(
    r"\| (stocks|smart_home) \| `([^`]+)` \| (finished|failed|timed_out|skipped) "
    r"\| (\d+|—) \| ([0-9.]+|—) \|"
)
STOCKS_ROW = re.compile(
    r"\| (development|confirmation) \| `([^`]+)` \| (\d+\.\d{3}) "
    r"\| (\d+) \| (\d+)% \| (\d+) \|"
)


def _dashboard_last_run_rows() -> tuple[str, list[str]]:
    """The run header and the stage rows of the dashboard's last-run table."""
    lines = DASHBOARD.read_text().splitlines()
    header = "| study | stage | status | exit | elapsed s |"
    if header not in lines:
        raise AssertionError("PROGRESS.md has no last-pipeline-run table")
    start = lines.index(header) + 2
    rows: list[str] = []
    for line in lines[start:]:
        if not line.startswith("| "):
            break
        rows.append(line)
    caption = lines[lines.index(header) - 2]
    return caption, rows


def _check_last_run(caption: str, rows: list[str], manifest: dict) -> None:
    """Bind the dashboard's last-run table to the recorded confirmation run.

    Strict while the dashboard names the ``t012-confirmation`` run; when a
    later legitimate run replaces the section, only its generated shape can be
    checked (the raw manifest is gitignored), so the fallback is a shape check
    and never a skip.
    """
    pipeline = manifest["pipeline"]
    if f"`{manifest['run_id']}`" not in caption:
        assert re.fullmatch(
            r"\*\*Last pipeline run\*\* `[^`]+` \(profile `[^`]+`, "
            r"commit `[0-9a-f]{7,40}`, ok=(True|False)\)",
            caption,
        ), caption
        assert rows, "a real pipeline run has at least one stage row"
        for row in rows:
            assert LAST_RUN_ROW.fullmatch(row), f"unrecognised stage row: {row!r}"
        return
    assert f"commit `{manifest['git']['run_commit_sha'][:12]}`" in caption
    assert f"ok={pipeline['ok']}" in caption
    expected = [
        f"| {manifest['study']} | `{stage['stage']}` | {stage['status']} | "
        f"{stage['exit_code']} | {stage['elapsed_seconds']} |"
        for stage in pipeline["stages"]
    ]
    assert rows == expected
    confirmation = [s for s in pipeline["stages"] if "confirmation" in s["stage"]]
    assert len(confirmation) == 4
    assert all(s["status"] == "finished" and s["exit_code"] == 0 for s in confirmation)
    # The four confirmation stages are exactly the ones the plan names.
    assert [s["stage"] for s in confirmation] == [
        "confirmation",
        "baselines_confirmation",
        "report_confirmation",
        "leaderboard_confirmation",
    ]


def test_progress_dashboard_last_run_matches_the_bundle_pipeline():
    """The dashboard's stage table must equal the recorded confirmation run.

    RV-022-F1: the generated dashboard lost its content guard, so a hand edit
    could hide a stage, flip a status or change an elapsed time.  The bundle
    MANIFEST records the run manifest's stage rows (a projection of the raw
    manifest, whose SHA-256 it also records), so while the dashboard names the
    ``t012-confirmation`` run every row — and the run-id/commit/ok caption — is
    bound to it.

    A *later* legitimate real run replaces this section, and its raw manifest
    is gitignored (B-11), so no committed file can re-derive it.  In that case
    the test falls back to pinning the generated shape only; the scores stay
    bound by the stocks-row guard, and the fallback is named here instead of
    leaving a sentinel that is structurally unable to stay green (the F-013
    failure mode).
    """
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    caption, rows = _dashboard_last_run_rows()
    _check_last_run(caption, rows, manifest)


def test_last_run_fallback_accepts_only_a_well_formed_later_run():
    """A later legitimate run is tolerated; a malformed or edited table is not.

    The fallback exists so a future real run does not leave a sentinel that is
    structurally red (the F-013 failure mode); this test proves it is a shape
    check with teeth, and that the recorded ``t012-confirmation`` run is still
    bound exactly when the dashboard names it.
    """
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    later = "**Last pipeline run** `t001-full` (profile `full`, commit `abcdef123456`, ok=True)"
    _check_last_run(later, ["| stocks | `development` | finished | 0 | 511.2 |"], manifest)
    with pytest.raises(AssertionError):
        _check_last_run(later, ["| stocks | `development` | finished | 0 | nope |"], manifest)
    with pytest.raises(AssertionError):
        _check_last_run("**Last pipeline run** (edited)", ["| stocks | `development` | finished | 0 | 1.0 |"], manifest)
    recorded = (
        f"**Last pipeline run** `{manifest['run_id']}` (profile `full`, "
        f"commit `{manifest['git']['run_commit_sha'][:12]}`, ok={manifest['pipeline']['ok']})"
    )
    with pytest.raises(AssertionError):
        _check_last_run(
            recorded,
            ["| stocks | `confirmation` | finished | 0 | 1.0 |"] * 4,
            manifest,
        )


REGION_HEADERS = {
    "last_run": (
        "| study | stage | status | exit | elapsed s |",
        "|---|---|---|---:|---:|",
    ),
    "smart_home": (
        "| model | median Rel. MAE vs persistence | units | share < 1 | failed cells |",
        "|---|---:|---:|---:|---:|",
    ),
    "stocks": (
        "| stage | model | median Rel. MAE | units | share < 1 | failed cells |",
        "|---|---|---:|---:|---:|---:|",
    ),
}


SMART_HOME_LABEL = "**all configurations and baselines**"


def _dashboard_regions(lines: list[str]) -> dict[str, list[tuple[int, str]]]:
    """The line ranges of the three generated tables, as (index, text) pairs.

    Position matters: a row appended outside its table (after ``## Where the
    detailed tables live``, say) is a hand edit even when its formatting is
    valid.  The regions are delimited by their surroundings, and every line
    inside them is validated — including prose, and including rows that omit
    the outer pipes (GFM renders those as rows; critic pass-3 S1').
    """
    def section(heading: str) -> list[tuple[int, str]]:
        start = lines.index(heading) + 1
        out: list[tuple[int, str]] = []
        for index in range(start, len(lines)):
            if lines[index].startswith("## "):
                break
            out.append((index, lines[index]))
        return out

    start = lines.index(REGION_HEADERS["last_run"][0])
    last_run: list[tuple[int, str]] = []
    for index in range(start, len(lines)):
        if not lines[index].strip():
            break
        last_run.append((index, lines[index]))
    smart_heading = "## Smart home (retrospective 2016; development evidence only)"
    return {
        "last_run": last_run,
        "smart_home": section(smart_heading),
        "stocks": section("## Stocks"),
    }


def test_progress_dashboard_has_no_unrecognised_table_rows():
    """Every line of PROGRESS.md inside a table region is a generated table line.

    Row comparison alone cannot see a fabricated row that breaks the generated
    format (a 4-decimal median, an extra column), a row appended outside the
    tables, an indented row or a row that omits the outer pipes — GFM renders
    all of them as table rows (critic passes 1-3, R1/S1/S1').  So the three
    regions are delimited by their surroundings, every line of each region is
    checked, and no pipe-bearing line may exist outside a region.
    """
    lines = DASHBOARD.read_text().splitlines()
    regions = _dashboard_regions(lines)
    assert regions["last_run"], "PROGRESS.md has no last-pipeline-run table"
    assert regions["stocks"], "PROGRESS.md has no stocks table"

    covered = {index for region in regions.values() for index, _ in region}
    stray = [
        line
        for index, line in enumerate(lines)
        if "|" in line and index not in covered
    ]
    assert stray == [], f"pipe-bearing line(s) outside the generated tables: {stray}"

    # Last run: header, divider, then stage rows only, until the blank line.
    last_run = [line for _, line in regions["last_run"]]
    assert tuple(last_run[:2]) == REGION_HEADERS["last_run"], last_run[:2]
    for line in last_run[2:]:
        assert LAST_RUN_ROW.fullmatch(line), f"unrecognised stage row: {line!r}"

    def assert_contiguous(content: list[str], header: str) -> None:
        """The table must render as one table: no blank line may split it.

        A blank line ends a GFM table, so a row after one renders as text; the
        raw lines would still pass a per-line format check (critic pass-4 R1).
        """
        header_at = content.index(header)
        last = max(index for index, line in enumerate(content) if line.strip())
        assert last > header_at, "the table has no rows"
        for line in content[header_at : last + 1]:
            assert line.strip(), "a blank line splits the generated table"

    # Stocks: header, divider, then canonical rows only, contiguous.
    stocks_content = [line for _, line in regions["stocks"]]
    stocks = [line for line in stocks_content if line.strip()]
    assert stocks, "PROGRESS.md has no stocks table rows"
    assert tuple(stocks[:2]) == REGION_HEADERS["stocks"], stocks[:2]
    for line in stocks[2:]:
        assert STOCKS_ROW.fullmatch(line), f"unrecognised stocks row: {line!r}"
    assert not any(line.strip() for line in stocks_content[: stocks_content.index(stocks[0])])
    assert_contiguous(stocks_content, REGION_HEADERS["stocks"][0])

    # Smart home: the generated label first, then the header/divider, then
    # canonical rows, with no blank line inside the table (critic pass-4 R2:
    # the label may not sit between the header and the divider).
    smart_content = [line for _, line in regions["smart_home"]]
    nonblank_at = [index for index, line in enumerate(smart_content) if line.strip()]
    assert nonblank_at, "the smart-home table is empty"
    assert smart_content[nonblank_at[0]] == SMART_HOME_LABEL, (
        "the generated smart-home label is not the first line of the section"
    )
    assert sum(line == SMART_HOME_LABEL for line in smart_content) == 1, (
        "the smart-home label is duplicated"
    )
    smart = [
        line for line in smart_content if line.strip() and line != SMART_HOME_LABEL
    ]
    assert tuple(smart[:2]) == REGION_HEADERS["smart_home"], smart[:2]
    for line in smart[2:]:
        assert SMART_HOME_ROW.fullmatch(line), f"unrecognised smart-home row: {line!r}"
    assert_contiguous(smart_content, REGION_HEADERS["smart_home"][0])


def test_progress_dashboard_smart_home_rows_are_frozen_models():
    """Every smart-home dashboard row names a configured model or baseline.

    The smart-home numbers come from the retrospective results tree, which is
    gitignored (B-11), so this test cannot rebind their values to a committed
    artifact.  It does bind the row set to the code registries: a fabricated
    model name — the RV-022-F1 probe class — cannot appear, and a model or
    baseline that exists in code but silently produced no row makes the row
    set mismatch, so a silent drop is caught too.  The stocks rows carry the
    value-level guard in ``tests/test_prior_selection.py``.
    """
    from fixed_case_studies.smart_home import config as smart_cfg

    smart_baselines = _load(
        REPO_ROOT / "fixed_case_studies" / "smart_home" / "04_run_baselines.py",
        "_test_04_run_baselines",
    )
    known = set(smart_cfg.CONFIGS) | {
        code for code, _, _ in smart_baselines.baseline_specs()
    }
    lines = DASHBOARD.read_text().splitlines()
    heading = [
        line
        for line in lines
        if line.startswith("## Smart home (retrospective 2016; development evidence only)")
    ]
    assert len(heading) == 1
    rows = []
    for line in lines[lines.index(heading[0]) + 1 :]:
        if line.startswith("## "):
            break
        match = SMART_HOME_ROW.fullmatch(line)
        if match:
            rows.append(match.groups())
    assert rows, "the smart-home table has no rows"
    names = [name for name, *_ in rows]
    assert len(names) == len(set(names)), "a model is listed twice"
    assert set(names) == known
    # Format check: leaderboard.py renders 3-decimal medians, integer units and
    # a whole-percent share; the parse above already enforces it.
    assert all(0 <= int(share) <= 100 for _, _, _, share, _ in rows)
