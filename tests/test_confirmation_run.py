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

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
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


def _dashboard_provenance_lines() -> tuple[str, str, str]:
    """The dashboard's three header lines, present exactly once and in order.

    The bindings below read these lines, so a deleted, duplicated or reordered
    line must be a red rather than a vacuous check (RV-023-F2: the header was
    unguarded, so a fabricated commit SHA or data digest passed the suite).
    """
    lines = DASHBOARD.read_text().splitlines()
    for key in ("- generated: ", "- commit: ", "- data: "):
        count = sum(line.startswith(key) for line in lines)
        assert count == 1, f"{count} {key!r} lines in PROGRESS.md"
    starts = [index for index, line in enumerate(lines) if line.startswith("- generated: ")]
    block = lines[starts[0] : starts[0] + 3]
    assert block[1].startswith("- commit: "), block[1]
    assert block[2].startswith("- data: "), block[2]
    return block[0], block[1], block[2]


# ``leaderboard.py:data_hash_line`` renders each study as one of these two
# shapes, in this order (smart_home first, then stocks).
DATA_SEGMENT = re.compile(
    r"(?P<manifest_name>smart_home|stocks) data manifest `[0-9a-f]{12}…`"
    r"|(?P<missing_name>smart_home|stocks) data: \*\*not fetched\*\*"
)


def _assert_dashboard_data_shape(line: str) -> None:
    """Pin the generated shape of the ``- data:`` line.

    The digests themselves are computed from the per-study ``data_sha256.json``
    manifests, and a clone can re-derive only the smart_home half: that
    manifest is committed, while the stocks one is gitignored (B-11; see
    ``test_the_data_manifest_provenance_is_true``).  So only shape can be
    checked when a later legitimate run replaces the header; while the
    dashboard names the recorded run the value-level check in
    ``_check_provenance`` applies.
    """
    assert line.startswith("- data: "), line
    segments = line[len("- data: ") :].split("; ")
    assert len(segments) == 2, line
    for name, segment in zip(("smart_home", "stocks"), segments):
        match = DATA_SEGMENT.fullmatch(segment)
        assert match is not None, f"unrecognised data segment: {segment!r}"
        named = match.group("manifest_name") or match.group("missing_name")
        assert named == name, f"expected {name!r} first, got {segment!r}"


def _manifest_data_line(manifest: dict) -> str:
    """The ``- data:`` line the committed bundle MANIFEST records.

    ``leaderboard.py:data_hash_line`` hashes the files mapping of each
    ``<study>/data_sha256.json``.  The stocks manifest is gitignored (B-11);
    the smart_home manifest is committed, so its digest *is* recomputable from
    the repository.  A clone can therefore recompute one half and verify both,
    which is why the manifest records the pair at build time
    (``data.dashboard_manifest_digest``) and the dashboard is bound to it.
    """
    digests = manifest["data"]["dashboard_manifest_digest"]
    parts = []
    for name in ("smart_home", "stocks"):
        value = digests[name]
        if value == "not fetched":
            parts.append(f"{name} data: **not fetched**")
        else:
            assert re.fullmatch(r"[0-9a-f]{64}", value), value
            parts.append(f"{name} data manifest `{value[:12]}…`")
    return "- data: " + "; ".join(parts)


def _check_provenance(
    commit_line: str, data_line: str, manifest: dict, caption: str
) -> None:
    """Bind the dashboard's provenance header to the committed bundle.

    ``- commit:`` names the commit whose results the dashboard reads.  While
    the dashboard names the recorded ``t012-confirmation`` run it must equal
    ``MANIFEST.json:git.run_commit_sha``, and ``- data:`` must equal the two
    digests the manifest records (``data.dashboard_manifest_digest``; the
    smart_home digest is recomputable from its committed manifest, the stocks
    one only verifiable because that manifest is gitignored — B-11).  A later
    legitimate
    run replaces the header with values no committed file can re-derive, so —
    mirroring ``_check_last_run`` — the fallback pins the generated shape only
    instead of leaving a sentinel that is structurally red (the F-013 failure
    mode).

    In both modes the header's commit must be prefix-compatible with the
    commit the same file's last-run caption names, so editing the caption's
    run id alone (to switch a recorded run into the fallback) leaves the
    header red.  A *coordinated* rewrite of the caption and the header is only
    shape-checked: a later legitimate run's values come from its own
    gitignored results manifest, which no committed file can re-derive
    (B-11), and pinning them would recreate the F-013 structural red.  The
    substantive numbers stay bound by the committed-table guards above.
    """
    header = re.fullmatch(r"- commit: `([0-9a-f]{7,40})`", commit_line)
    assert header is not None, commit_line
    caption_commit = re.search(r"commit `([0-9a-f]{7,40})`", caption)
    assert caption_commit is not None, caption
    header_sha, caption_sha = header.group(1), caption_commit.group(1)
    assert header_sha.startswith(caption_sha) or caption_sha.startswith(header_sha), (
        f"header commit {header_sha!r} and last-run caption commit {caption_sha!r} disagree"
    )
    if f"`{manifest['run_id']}`" in caption:
        expected_commit = f"- commit: `{manifest['git']['run_commit_sha']}`"
        assert commit_line == expected_commit, commit_line
        expected_data = _manifest_data_line(manifest)
        assert data_line == expected_data, (data_line, expected_data)
        return
    _assert_dashboard_data_shape(data_line)


def test_progress_dashboard_provenance_header_is_bound():
    """The header's commit and data values must match the committed bundle.

    RV-023-F2: before this test, replacing ``- commit: a08c5136...`` with a
    deadbeef SHA and ``stocks data manifest 9db3efec5584…`` with a deadbeef
    digest left every dashboard test green.  The manifest now records the run
    commit and both dashboard digests (``data.dashboard_manifest_digest``).
    The stocks digest derives from a gitignored manifest (B-11) and can only
    be verified; the smart_home digest derives from a committed manifest and
    is recomputable, which ``test_the_data_manifest_provenance_is_true`` pins.
    """
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    _, commit_line, data_line = _dashboard_provenance_lines()
    caption, _ = _dashboard_last_run_rows()
    _check_provenance(commit_line, data_line, manifest, caption)


STOCKS_DATA_MANIFEST = (
    REPO_ROOT / "fixed_case_studies" / "stocks" / "data" / "data_sha256.json"
)
SMART_HOME_DATA_MANIFEST = REPO_ROOT / "fixed_case_studies" / "smart_home" / "data_sha256.json"


def _git_ok(*args: str) -> bool | None:
    """``git <args>`` exit status (0/1); ``None`` when git cannot answer."""
    if shutil.which("git") is None:
        return None
    done = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True)
    if done.returncode not in (0, 1):
        return None
    return done.returncode == 0


def _git_yes(path: Path, *args: str) -> bool | None:
    """``git <args> <path>`` exit status; ``None`` when git cannot answer."""
    return _git_ok(*args, str(path.relative_to(REPO_ROOT)))


def _git_blob_sha256(commit: str, relative: str) -> str | None:
    """SHA-256 of ``commit:relative``; ``None`` when git or the blob is absent."""
    if shutil.which("git") is None:
        return None
    done = subprocess.run(
        ["git", "show", f"{commit}:{relative}"], cwd=REPO_ROOT, capture_output=True
    )
    if done.returncode != 0:
        return None
    return hashlib.sha256(done.stdout).hexdigest()


def _manifest_clauses(text: str, sources: dict[str, str]) -> tuple[str, str]:
    """Split ``text`` into the clause around the stocks and smart_home paths."""
    stocks_at = text.index(sources["stocks"])
    smart_home_at = text.index(sources["smart_home"])
    if stocks_at < smart_home_at:
        return text[stocks_at:smart_home_at], text[smart_home_at:]
    return text[stocks_at:], text[smart_home_at:stocks_at]


# "both/neither ... manifest(s)|data_sha256|digest" is how the RV-024-F1 defect
# would be re-introduced without naming a path; it is banned in the claim
# paragraph and in the manifest recipe (the two places that make the claim).
LUMPING = re.compile(
    r"\b(both|neither)\b[^.]{0,80}\b(manifests?|data_sha256|digests?)\b", re.I
)
# A negation of verifiability inside the smart_home clause would deny the very
# claim that clause must make (the pass-3 critic's "cannot be verified" probe).
NOT_VERIFIABLE = re.compile(
    r"\b(not|cannot|can't|isn't|are not)\b[^.]{0,24}\b(verified|verifiable)\b", re.I
)


def _assert_manifest_attribution(text: str, sources: dict[str, str]) -> None:
    """Each manifest path must be described the way the repository is."""
    stocks_clause, smart_home_clause = _manifest_clauses(text, sources)
    assert "gitignored" in stocks_clause or "excludes" in stocks_clause, stocks_clause
    assert "committed" not in stocks_clause, stocks_clause
    assert "recomputable" not in stocks_clause, stocks_clause
    assert "gitignored" not in smart_home_clause, smart_home_clause
    assert "excluded" not in smart_home_clause, smart_home_clause
    assert "not recompute" not in smart_home_clause, smart_home_clause
    assert not NOT_VERIFIABLE.search(smart_home_clause), smart_home_clause
    assert "committed" in smart_home_clause, smart_home_clause
    assert "recomputable" in smart_home_clause, smart_home_clause
    _assert_no_lumping(text)


def _reject_lumping_phrases(text: str) -> None:
    """Reject the literal phrasings that lump the two data manifests together."""
    assert "data manifests are gitignored" not in text, text
    for phrase in (
        "both data manifests",
        "either data manifest",
        "neither data manifest",
        "neither digest",
        "neither can be recomputed",
    ):
        assert phrase not in text.lower(), (phrase, text)


def _assert_no_lumping(text: str) -> None:
    """Reject a "both/neither … manifest|digest" claim about the data digests."""
    assert not LUMPING.search(text), text
    _reject_lumping_phrases(text)


def test_the_data_manifest_provenance_is_true():
    """RV-024-F1: say which dashboard digest a clone can actually recompute.

    ``fixed_case_studies/stocks/data/data_sha256.json`` is gitignored
    (``.gitignore:182``, B-11), so the stocks digest the dashboard prints can
    only be verified against the bundle's record.
    ``fixed_case_studies/smart_home/data_sha256.json`` is **committed**: hashing
    its ``files`` mapping with ``leaderboard.py:data_hash_line``'s recipe
    reproduces ``data.dashboard_manifest_digest.smart_home``, so that digest
    *is* recomputable from the repository.  Before this test the bundle README,
    the manifest recipe and the docstrings called both manifests gitignored, so
    the recorded verification surface was understated in a citable artifact.

    The check is structural, not a natural-language proof: the manifest's
    ``dashboard_manifest_recomputable`` flags must match ``git check-ignore``
    and ``git ls-files`` for the exact source paths it records; its
    ``dashboard_manifest_source_sha256`` must be the manifest blob at
    ``git.content_commit_sha``; and the README paragraph and manifest recipe
    that make the statement must attribute *the stocks* manifest as excluded
    and not-recomputable and *the smart_home* manifest as committed and
    recomputable, quoting the digest the committed file yields.  Lumping both
    manifests into one claim is rejected in the claim paragraph and in the
    manifest recipe.  The digest is bound through the recorded source hash
    (itself anchored by ``test_content_commit_holds_every_bundle_file``) and
    not through the dashboard caption, so a caption edit does not disable it;
    once a later legitimate refetch moves the committed manifest the bundle's
    digest is its historical record and only the layout claims are checked
    (the F-013 failure mode).

    Residual: this reads the README and the manifest recipe, not every bundle
    file (a false sentence in RESULTS.md would not be seen here), and a false
    sentence that avoids both recorded paths, ``data_sha256.json``, the words
    "both"/"neither" near a manifest or digest, and a negation of verifiability
    is not detected.  A coordinated rewrite of PROGRESS.md + MANIFEST.json +
    SHA256SUMS + README is undetectable from the repository alone (RV-024
    residual 8, B-11).
    """
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    data = manifest["data"]
    recorded = data["dashboard_manifest_digest"]
    sources = data["dashboard_manifest_source"]
    assert sources == {
        "smart_home": "fixed_case_studies/smart_home/data_sha256.json",
        "stocks": "fixed_case_studies/stocks/data/data_sha256.json",
    }, sources
    recomputable = data["dashboard_manifest_recomputable"]
    assert recomputable == {"smart_home": True, "stocks": False}, recomputable
    paths = {name: REPO_ROOT / relative for name, relative in sources.items()}
    for name, path in paths.items():
        ignored = _git_yes(path, "check-ignore", "--quiet")
        if ignored is not None:
            assert ignored is (not recomputable[name]), (
                f"{name}: the manifest says recomputable={recomputable[name]} "
                f"but git check-ignore says ignored={ignored}"
            )
        tracked = _git_yes(path, "ls-files", "--error-unmatch")
        if tracked is not None:
            assert tracked is recomputable[name], (
                f"{name}: the manifest says recomputable={recomputable[name]} "
                f"but git ls-files says tracked={tracked}"
            )

    readme = (BUNDLE / "README.md").read_text()
    paragraphs = [
        paragraph for paragraph in readme.split("\n\n") if "`- data:`" in paragraph
    ]
    assert len(paragraphs) == 1, f"{len(paragraphs)} README paragraphs name '- data:'"
    claim = " ".join(paragraphs[0].split())
    _assert_manifest_attribution(claim, sources)
    assert "not recompute" in _manifest_clauses(claim, sources)[0], claim
    # Outside the two recorded paths the README must not talk about a data
    # manifest at all: that is the shape of the RV-024-F1 lumping sentence.
    residual = " ".join(readme.split())
    for relative in sources.values():
        residual = residual.replace(relative, "")
    assert "data_sha256.json" not in residual, (
        "the README names a data manifest outside the two recorded paths"
    )
    # The whole README may legitimately say "both stages"; outside the claim
    # paragraph only the literal lumping phrasings are rejected.
    _reject_lumping_phrases(residual)
    smart_home_claim = _manifest_clauses(claim, sources)[1]

    derived = hashlib.sha256(
        json.dumps(
            json.loads(SMART_HOME_DATA_MANIFEST.read_text())["files"], sort_keys=True
        ).encode()
    ).hexdigest()
    recorded_source = data["dashboard_manifest_source_sha256"]
    content_commit = manifest["git"]["content_commit_sha"]
    for name, relative in sources.items():
        at_content = _git_blob_sha256(content_commit, relative)
        if at_content is not None:
            assert recorded_source[name] == at_content, (
                f"{name}: the recorded source SHA-256 is not the manifest blob "
                f"at content commit {content_commit}"
            )
    if recorded_source["smart_home"] == _sha256(SMART_HOME_DATA_MANIFEST):
        # The committed manifest is still the one the bundle read: the recorded
        # digest must be exactly what it yields, and the README must quote it.
        assert derived == recorded["smart_home"], (
            "the committed smart_home manifest yields a different digest than the "
            "bundle records"
        )
        assert derived in smart_home_claim, (
            "the README does not quote the digest the committed smart_home "
            f"manifest yields: {derived}"
        )
    # Even after a later legitimate refetch replaced the committed manifest the
    # README must still quote the digest the bundle records: it says "reproduced
    # … at build time", and the point of the record is that a clone can read the
    # value the dashboard printed.  Only the live comparison is skipped above
    # (the F-013 failure mode).
    assert recorded["smart_home"] in smart_home_claim, (
        "the README does not quote the digest the bundle records"
    )

    recipe = data["dashboard_manifest_digest_recipe"]
    for name, relative in sources.items():
        assert relative in recipe, (name, recipe)
    _assert_manifest_attribution(recipe, sources)
    _assert_no_lumping(str(data.get("note", "")))
    _assert_no_lumping(str(data.get("hash_recipe", "")))


def test_content_commit_holds_every_bundle_file():
    """The recorded content commit must actually hold the bundle it names.

    ``dashboard_manifest_source_sha256`` is bound to
    ``MANIFEST.git.content_commit_sha``; if that anchor were repointed (a bogus
    SHA, or an older commit holding a different README) the binding would
    silently skip.  The manifest's own note says the commit holds every other
    bundle file, so assert it: the commit exists and is an ancestor of HEAD,
    and every ``MANIFEST.files`` entry has the recorded blob hash there.
    """
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    commit = manifest["git"]["content_commit_sha"]
    exists = _git_ok("rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}")
    if exists is None:
        pytest.skip("git is not installed")
    assert exists, f"{commit} is not a commit in this repository"
    ancestor = _git_ok("merge-base", "--is-ancestor", commit, "HEAD")
    assert ancestor, f"{commit} is not an ancestor of HEAD"
    assert manifest["files"], "MANIFEST.files is empty"
    for name, digest in manifest["files"].items():
        blob = _git_blob_sha256(commit, f"fixed_case_studies/confirmation/{name}")
        assert blob == digest, (
            f"{name}: the recorded content commit {commit} does not hold the "
            f"committed file ({blob} != {digest})"
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_confirmation_bundle_is_a_hash_chain():
    """MANIFEST.files, SHA256SUMS and the files on disk must agree.

    The dashboard header is bound to MANIFEST.json, so an edit *to the
    manifest* (the natural way to make a fabricated '- data:' digest pass the
    strict binding) must not go unnoticed: every MANIFEST.files entry is
    re-hashed against its file, and SHA256SUMS must carry the actual
    MANIFEST.json digest plus exactly the other bundle files.  A coordinated
    PROGRESS.md + MANIFEST.json edit is red here unless the whole SHA-256 chain
    is rewritten; MANIFEST.json cannot contain its own hash (the fixed-point
    caveat), which is why SHA256SUMS carries it.
    """
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    for name, digest in manifest["files"].items():
        assert _sha256(BUNDLE / name) == digest, name
    sums: dict[str, str] = {}
    for line in (BUNDLE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        sums[name] = digest
    assert sums.pop("MANIFEST.json") == _sha256(BUNDLE / "MANIFEST.json")
    assert sums == manifest["files"]


def test_provenance_fallback_accepts_only_a_well_formed_later_run():
    """A later run's header is shape-checked; the recorded one is bound exactly.

    The fallback exists so a future real run does not leave a sentinel that is
    structurally red (the F-013 failure mode), exactly like the last-run
    caption.  The recorded ``t012-confirmation`` header stays value-bound, so
    the two RV-023-F2 probes (fabricated commit SHA, fabricated data digest)
    are red here.
    """
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    recorded_data = _manifest_data_line(manifest)
    later = "**Last pipeline run** `t001-full` (profile `full`, commit `abcdef123456`, ok=True)"
    _check_provenance("- commit: `abcdef123456`", recorded_data, manifest, later)
    with pytest.raises(AssertionError):
        _check_provenance("- commit: `unknown`", recorded_data, manifest, later)
    with pytest.raises(AssertionError):
        _check_provenance(
            "- commit: `abcdef123456`",
            "- data: stocks data manifest `deadbeefdead…`",
            manifest,
            later,
        )

    recorded = (
        f"**Last pipeline run** `{manifest['run_id']}` (profile `full`, "
        f"commit `{manifest['git']['run_commit_sha'][:12]}`, "
        f"ok={manifest['pipeline']['ok']})"
    )
    fabricated_commit = "- commit: `deadbeefdeadbeefdeadbeefdeadbeefdeadbeef`"
    with pytest.raises(AssertionError):
        _check_provenance(fabricated_commit, recorded_data, manifest, recorded)
    digests = manifest["data"]["dashboard_manifest_digest"]
    fabricated_data = [
        recorded_data.replace(value[:12], "deadbeefdead")
        for value in digests.values()
        if value != "not fetched"
    ]
    assert fabricated_data, "the manifest records no dashboard data digest"
    assert all(line != recorded_data for line in fabricated_data)
    for data_line in fabricated_data:
        with pytest.raises(AssertionError):
            _check_provenance(
                f"- commit: `{manifest['git']['run_commit_sha']}`",
                data_line,
                manifest,
                recorded,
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
