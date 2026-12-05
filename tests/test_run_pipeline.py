"""Pipeline manifest semantics: a ``--dry-run`` plan is never evidence.

The runner used to record a dry run as ``ok: true`` with an empty ``outputs``
map, and the dashboard used to print the newest manifest regardless, so a plan
could be read as a green full run. These tests pin both sides of the contract:

* ``run_pipeline.py`` writes ``dry_run: true`` / ``ok: false`` for a dry run;
* ``leaderboard.py`` refuses dry-run manifests, including the historical ones
  that claimed ``ok: true`` with every stage status ``dry-run``;
* re-running a dry run does not change PROGRESS.md or its pipeline section.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies import leaderboard, run_pipeline  # noqa: E402

PIPELINE_DIR = Path("fixed_case_studies") / "results" / "pipeline"


def _patch_runner(monkeypatch, tmp_path):
    """Point the runner at a scratch tree so nothing in the checkout is touched."""
    monkeypatch.setattr(run_pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(
        run_pipeline,
        "STATE_FILE",
        tmp_path / "fixed_case_studies" / "results" / "pipeline_state.json",
    )


def _run_dry(monkeypatch, tmp_path, run_id: str) -> Path:
    """Run the real CLI entry point in dry-run mode and return its manifest path."""
    monkeypatch.setattr(run_pipeline, "run_id", lambda: run_id)
    out_root = tmp_path / PIPELINE_DIR
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_pipeline.py",
            "--study",
            "smart_home",
            "--profile",
            "full",
            "--dry-run",
            "--out-root",
            str(out_root),
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        run_pipeline.main()
    assert excinfo.value.code == 0
    return out_root / run_id / "manifest.json"


def _write_manifest(
    root: Path,
    run_id: str,
    *,
    ok: bool = True,
    statuses: tuple[str, ...] = ("finished",),
    dry_run: bool = False,
    legacy_dry_run: bool = False,
) -> Path:
    """Write a pipeline manifest shaped like the runner's output."""
    directory = root / PIPELINE_DIR / run_id
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "ok": ok,
        "profile": "full",
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "stages": [
            {
                "study": "smart_home",
                "stage": "fetch",
                "status": status,
                "exit_code": 0 if status == "finished" else None,
                "elapsed_seconds": 1.0,
            }
            for status in statuses
        ],
        "outputs": {} if (dry_run or legacy_dry_run) else {"manifest.json": "0" * 64},
    }
    if dry_run:
        payload["dry_run"] = True
        payload["status"] = "dry_run"
        payload["not_evidence_reason"] = "dry-run: no stage was executed"
    if legacy_dry_run:
        # The shape the buggy runner wrote: ok true, outputs empty, every stage
        # status "dry-run", and no dry_run marker.
        assert payload["ok"] is True
    (directory / "manifest.json").write_text(json.dumps(payload))
    return directory / "manifest.json"


# ---------------------------------------------------------------------------
# Writer: run_pipeline.py
# ---------------------------------------------------------------------------


def test_dry_run_manifest_is_not_evidence(monkeypatch, tmp_path):
    """Red before the fix: a dry run wrote ok=true with outputs={}."""
    _patch_runner(monkeypatch, tmp_path)
    manifest_path = _run_dry(monkeypatch, tmp_path, "20260101T000001-aaaaaaa")
    payload = json.loads(manifest_path.read_text())

    assert payload["dry_run"] is True
    assert payload["status"] == "dry_run"
    assert payload["ok"] is False, "a plan must never claim the study ran"
    assert payload["outputs"] == {}, "a dry run produces no outputs"
    assert payload["stages"], "the plan should record the stages it would run"
    assert all(stage["status"] == "dry-run" for stage in payload["stages"])
    assert payload["not_evidence_reason"]
    assert leaderboard.is_evidence_manifest(payload) is False


# ---------------------------------------------------------------------------
# Consumer: leaderboard.py
# ---------------------------------------------------------------------------


class TestEvidencePredicate:
    def test_new_dry_run_is_refused(self):
        payload = {
            "dry_run": True,
            "status": "dry_run",
            "ok": False,
            "outputs": {},
            "stages": [{"status": "dry-run"}],
        }
        assert leaderboard.is_evidence_manifest(payload) is False

    def test_legacy_ok_true_dry_run_is_refused(self):
        payload = {
            "ok": True,
            "outputs": {},
            "stages": [{"status": "dry-run"}, {"status": "dry-run"}],
        }
        assert leaderboard.is_evidence_manifest(payload) is False

    def test_failed_run_is_refused(self):
        payload = {"ok": False, "stages": [{"status": "failed"}]}
        assert leaderboard.is_evidence_manifest(payload) is False

    def test_stageless_run_is_refused(self):
        assert leaderboard.is_evidence_manifest({"ok": True, "stages": []}) is False

    def test_finished_run_is_accepted(self):
        payload = {"ok": True, "stages": [{"status": "finished"}], "outputs": {"a": "b"}}
        assert leaderboard.is_evidence_manifest(payload) is True


class TestLastPipelineLines:
    def test_skips_newer_dry_run_manifests(self, monkeypatch, tmp_path):
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(tmp_path, "20260101T000001-aaaaaaa")
        _write_manifest(
            tmp_path,
            "20260101T000002-bbbbbbb",
            statuses=("dry-run", "dry-run"),
            legacy_dry_run=True,
        )
        _write_manifest(
            tmp_path,
            "20260101T000003-ccccccc",
            ok=False,
            statuses=("dry-run",),
            dry_run=True,
        )

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "20260101T000001-aaaaaaa" in text
        assert "20260101T000002-bbbbbbb" not in text
        assert "20260101T000003-ccccccc" not in text
        assert "ok=True" in text, "the real run is still reported"
        assert "not evidence" in text, "the ignored plans are disclosed"

    def test_only_dry_runs_reports_no_evidence(self, monkeypatch, tmp_path):
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(
            tmp_path,
            "20260101T000001-aaaaaaa",
            statuses=("dry-run",),
            legacy_dry_run=True,
        )
        _write_manifest(
            tmp_path,
            "20260101T000002-bbbbbbb",
            ok=False,
            statuses=("dry-run",),
            dry_run=True,
        )

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "No real pipeline run yet" in text
        assert "ok=True" not in text
        assert "20260101T000002-bbbbbbb" not in text


# ---------------------------------------------------------------------------
# Acceptance: re-running --dry-run leaves PROGRESS.md unchanged
# ---------------------------------------------------------------------------


def test_repeated_dry_run_leaves_progress_unchanged(monkeypatch, tmp_path):
    _patch_runner(monkeypatch, tmp_path)
    monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
    monkeypatch.setattr(leaderboard, "SMART_HOME_RESULTS", tmp_path / "smart_home_results")
    monkeypatch.setattr(leaderboard, "STOCKS_RESULTS", tmp_path / "stocks_results")

    # One real run, then a dry-run plan: PROGRESS.md is generated in this state.
    _write_manifest(tmp_path, "20260101T000001-aaaaaaa")
    _run_dry(monkeypatch, tmp_path, "20260101T000002-bbbbbbb")
    progress = tmp_path / "PROGRESS.md"
    monkeypatch.setattr(
        sys, "argv", ["leaderboard.py", "--out", str(progress)]
    )
    leaderboard.main()

    before_file = progress.read_text()
    before_lines = leaderboard.last_pipeline_lines()

    # Re-running the plan changes neither the file nor its pipeline section.
    _run_dry(monkeypatch, tmp_path, "20260101T000003-ccccccc")
    assert progress.read_text() == before_file
    assert leaderboard.last_pipeline_lines() == before_lines
