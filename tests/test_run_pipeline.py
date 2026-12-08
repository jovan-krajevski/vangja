"""Pipeline manifest semantics: a ``--dry-run`` plan is never evidence.

The runner used to record a dry run as ``ok: true`` with an empty ``outputs``
map, and the dashboard used to print the newest manifest regardless, so a plan
could be read as a green full run. These tests pin both sides of the contract:

* ``run_pipeline.py`` writes ``dry_run: true`` / ``ok: false`` for a dry run;
* ``leaderboard.py`` never presents a dry-run plan or a no-op resume as the
  last run, while a newer *failed* real run stays visible;
* re-running a dry run does not change PROGRESS.md or its pipeline section.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fixed_case_studies import leaderboard, run_pipeline  # noqa: E402

PIPELINE_DIR = Path("fixed_case_studies") / "results" / "pipeline"
INITIAL_PROFILE = os.environ.get("VANGJA_PROFILE")

FINISHED = [{"status": "finished"}]
FAILED = [{"status": "failed", "exit_code": 1}]
DRY_RUN_STAGE = [{"status": "dry-run", "exit_code": None}]
SKIPPED = [{"status": "finished", "skipped": True}]


@pytest.fixture(autouse=True)
def _restore_profile(monkeypatch):
    """``run_pipeline.main`` sets VANGJA_PROFILE directly; do not leak it."""
    if INITIAL_PROFILE is None:
        monkeypatch.delenv("VANGJA_PROFILE", raising=False)
    else:
        monkeypatch.setenv("VANGJA_PROFILE", INITIAL_PROFILE)


def _patch_runner(monkeypatch, tmp_path):
    """Point the runner at a scratch tree so nothing in the checkout is touched."""
    monkeypatch.setattr(run_pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(
        run_pipeline,
        "STATE_FILE",
        tmp_path / "fixed_case_studies" / "results" / "pipeline_state.json",
    )


def _dry_argv(tmp_path: Path) -> list[str]:
    return [
        "run_pipeline.py",
        "--study",
        "smart_home",
        "--profile",
        "full",
        "--dry-run",
        "--out-root",
        str(tmp_path / PIPELINE_DIR),
    ]


def _run_dry(monkeypatch, tmp_path, run_id: str) -> Path:
    """Run the real CLI entry point in dry-run mode and return its manifest path."""
    monkeypatch.setattr(run_pipeline, "run_id", lambda: run_id)
    out_root = tmp_path / PIPELINE_DIR
    monkeypatch.setattr(sys, "argv", _dry_argv(tmp_path))
    with pytest.raises(SystemExit) as excinfo:
        run_pipeline.main()
    assert excinfo.value.code == 0
    return out_root / run_id / "manifest.json"


def _seed_finished_state(
    tmp_path: Path, study: str = "smart_home", profile: str = "full"
) -> dict:
    """Warm ``pipeline_state.json`` so every stage of ``study`` is already finished."""
    stages = (
        run_pipeline.smart_home_stages(profile)
        if study == "smart_home"
        else run_pipeline.stocks_stages(profile, False)
    )
    state = {
        run_pipeline.stage_key(study, stage, profile): {
            "study": study,
            "stage": stage.name,
            "status": "finished",
            "exit_code": 0,
        }
        for stage in stages
    }
    state_file = tmp_path / "fixed_case_studies" / "results" / "pipeline_state.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state))
    return state


def _run_real(monkeypatch, tmp_path, run_id: str, *extra_args: str) -> tuple[int, Path]:
    """Run the real (non-dry) CLI entry point; return ``(exit_code, manifest_path)``."""
    monkeypatch.setattr(run_pipeline, "run_id", lambda: run_id)
    out_root = tmp_path / PIPELINE_DIR
    argv = [
        "run_pipeline.py",
        "--study",
        "smart_home",
        "--profile",
        "full",
        "--out-root",
        str(out_root),
        *extra_args,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as excinfo:
        run_pipeline.main()
    return int(excinfo.value.code), out_root / run_id / "manifest.json"


def _write_manifest(
    root: Path,
    run_id: str,
    *,
    ok: bool = True,
    stages: list[dict] | None = None,
    dry_run: bool = False,
    outputs: dict | None = None,
    raw: str | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
) -> Path:
    """Write a pipeline manifest shaped like the runner's output.

    ``started_at``/``finished_at`` are optional so the fixtures stay readable:
    a manifest without them exercises the name-order fallback, exactly like a
    manifest written by an older runner.
    """
    directory = root / PIPELINE_DIR / run_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if raw is not None:
        path.write_text(raw)
        return path
    if stages is None:
        stages = FINISHED
    payload = {
        "run_id": run_id,
        "ok": ok,
        "profile": "full",
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "stages": [
            {
                "study": "smart_home",
                "stage": f"stage_{index}",
                "elapsed_seconds": 1.0,
                **stage,
            }
            for index, stage in enumerate(stages)
        ],
        "outputs": outputs if outputs is not None else ({} if dry_run else {"manifest.json": "0" * 64}),
    }
    if started_at is not None:
        payload["started_at"] = started_at
    if finished_at is not None:
        payload["finished_at"] = finished_at
    if dry_run:
        payload["dry_run"] = True
        payload["status"] = "dry_run"
        payload["not_evidence_reason"] = "dry-run: no stage was executed"
    path.write_text(json.dumps(payload))
    return path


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
    assert leaderboard.is_dry_run_manifest(payload) is True
    assert leaderboard.is_evidence_manifest(payload) is False


def test_dry_run_manifest_is_written_atomically(monkeypatch, tmp_path):
    """A crash before publish must not leave a partial manifest.json."""
    _patch_runner(monkeypatch, tmp_path)
    run_id = "20260101T000001-aaaaaaa"
    monkeypatch.setattr(run_pipeline, "run_id", lambda: run_id)
    monkeypatch.setattr(sys, "argv", _dry_argv(tmp_path))

    def fail_replace(self, target):
        raise OSError("simulated crash before publish")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated crash"):
        run_pipeline.main()

    run_dir = tmp_path / PIPELINE_DIR / run_id
    assert not (run_dir / "manifest.json").exists(), "a partial manifest must never be visible"
    assert (run_dir / "manifest.tmp").exists()


def test_explicit_run_id_controls_the_run_directory(monkeypatch, tmp_path):
    """A caller-chosen run id makes checkpoint paths knowable before the job starts.

    The local experiment watchdog declares ``checkpoints.progressFile`` in the
    record before submission; the timestamped default cannot be predicted.
    """
    _patch_runner(monkeypatch, tmp_path)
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
            "--run-id",
            "t008-fetch",
            "--out-root",
            str(out_root),
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        run_pipeline.main()
    assert excinfo.value.code == 0

    manifest_path = out_root / "t008-fetch" / "manifest.json"
    assert manifest_path.exists(), "--run-id must be the run directory name"
    payload = json.loads(manifest_path.read_text())
    assert payload["run_id"] == "t008-fetch"
    assert payload["dry_run"] is True


def test_explicit_run_id_refuses_path_traversal(monkeypatch, tmp_path):
    """The run id is a directory name, never a path."""
    _patch_runner(monkeypatch, tmp_path)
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
            "--run-id",
            "../escape",
            "--out-root",
            str(out_root),
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        run_pipeline.main()
    assert excinfo.value.code != 0
    assert not (tmp_path / "escape").exists()
    assert not out_root.exists(), "nothing may be created for an invalid run id"


def test_dry_run_with_warm_state_is_still_a_plan(monkeypatch, tmp_path):
    """The T-004 contract is unchanged when a resume would skip every stage."""
    _patch_runner(monkeypatch, tmp_path)
    _seed_finished_state(tmp_path)
    manifest_path = _run_dry(monkeypatch, tmp_path, "20260101T000002-bbbbbbb")
    payload = json.loads(manifest_path.read_text())

    assert payload["dry_run"] is True, "the dry-run flag wins over a warm resume"
    assert payload["status"] == "dry_run"
    assert payload["ok"] is False, "a plan is never evidence"
    assert payload["outputs"] == {}
    assert payload["executed_stages"] == 0
    assert payload["not_evidence_reason"].startswith("dry-run")
    assert all(stage.get("skipped") is True for stage in payload["stages"])
    assert leaderboard.is_dry_run_manifest(payload) is True
    assert leaderboard.is_evidence_manifest(payload) is False


def test_all_skipped_resume_is_not_evidence(monkeypatch, tmp_path):
    """A resume that executes no stage must not publish a green manifest.

    Red before the fix: a warm ``pipeline_state.json`` wrote ``ok: true``,
    ``status: "finished"``, ``outputs: {}`` with every stage ``skipped``.
    """
    _patch_runner(monkeypatch, tmp_path)
    state = _seed_finished_state(tmp_path)
    code, manifest_path = _run_real(monkeypatch, tmp_path, "20260101T000003-ccccccc")
    payload = json.loads(manifest_path.read_text())

    assert code == 0
    assert payload["status"] == "no_op", "a zero-executed run is not 'finished'"
    assert payload["ok"] is False, "an invocation that ran nothing must not be green"
    assert payload["outputs"] == {}
    assert payload["executed_stages"] == 0
    assert payload["stages"], "the skipped stages are still recorded, not dropped"
    assert len(payload["stages"]) == len(state)
    assert all(stage.get("skipped") is True for stage in payload["stages"])
    assert "no-op resume" in payload["not_evidence_reason"]
    assert leaderboard.is_dry_run_manifest(payload) is False
    assert leaderboard.executed_any_stage(payload) is False
    assert leaderboard.is_evidence_manifest(payload) is False


def test_empty_stage_filter_is_not_evidence(monkeypatch, tmp_path):
    """``--stages`` with a typo executes nothing and must not publish a green manifest.

    Red before the fix: an unmatched filter wrote ``ok: true``,
    ``status: "finished"``, ``outputs: {}`` with ``stages: []``.
    """
    _patch_runner(monkeypatch, tmp_path)
    code, manifest_path = _run_real(
        monkeypatch, tmp_path, "20260101T000004-ddddddd", "--stages", "no-such-stage"
    )
    payload = json.loads(manifest_path.read_text())

    assert code == 0
    assert payload["stages"] == [], "an unmatched filter matches no stage"
    assert payload["status"] == "no_op"
    assert payload["ok"] is False
    assert payload["outputs"] == {}
    assert payload["executed_stages"] == 0
    assert "matched no stage" in payload["not_evidence_reason"]
    assert leaderboard.is_dry_run_manifest(payload) is False
    assert leaderboard.executed_any_stage(payload) is False
    assert leaderboard.is_evidence_manifest(payload) is False


def test_failed_stage_is_a_real_run_not_a_noop(monkeypatch, tmp_path):
    """A failed stage executed: it is a real (failed) run, never a benign no-op.

    Pins the ``failed``/``timed_out`` half of the writer's executed predicate:
    dropping it would classify a genuine failure as ``no_op`` and hide it.
    """
    _patch_runner(monkeypatch, tmp_path)
    monkeypatch.setattr(run_pipeline, "stream_command", lambda *args, **kwargs: 1)
    monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
    code, manifest_path = _run_real(monkeypatch, tmp_path, "20260101T000005-eeeeeee")
    payload = json.loads(manifest_path.read_text())

    assert code == 1
    assert payload["status"] == "failed"
    assert payload["ok"] is False
    assert payload["executed_stages"] == 1
    assert "not_evidence_reason" not in payload, "a failure is not a no-op reason"
    assert payload["stages"][0]["status"] == "failed"
    assert payload["stages"][0]["exit_code"] == 1
    assert leaderboard.executed_any_stage(payload) is True
    assert leaderboard.is_evidence_manifest(payload) is False

    text = "\n".join(leaderboard.last_pipeline_lines())
    assert "20260101T000005-eeeeeee" in text, "a newer failed real run stays visible"
    assert "ok=False" in text


def test_executed_stage_is_evidence(monkeypatch, tmp_path):
    """The positive path still publishes a green, evidence-bearing manifest."""

    def fake_success(cmd, *, stage, progress_file, total, timeout_min):
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress_file.write_text(json.dumps({"status": "finished", "stage": stage}))
        return 0

    _patch_runner(monkeypatch, tmp_path)
    monkeypatch.setattr(run_pipeline, "stream_command", fake_success)
    code, manifest_path = _run_real(monkeypatch, tmp_path, "20260101T000006-fffffff")
    payload = json.loads(manifest_path.read_text())

    assert code == 0
    assert payload["status"] == "finished"
    assert payload["ok"] is True
    assert payload["executed_stages"] > 0
    assert payload["outputs"], "a run that executed stages hashes what it produced"
    assert len(payload["outputs"]) == payload["executed_stages"]
    assert "not_evidence_reason" not in payload
    assert leaderboard.executed_any_stage(payload) is True
    assert leaderboard.is_evidence_manifest(payload) is True


# ---------------------------------------------------------------------------
# Consumer: leaderboard.py classification
# ---------------------------------------------------------------------------


class TestManifestClassification:
    def test_new_dry_run_is_a_plan(self):
        payload = {"dry_run": True, "status": "dry_run", "ok": False, "stages": DRY_RUN_STAGE}
        assert leaderboard.is_dry_run_manifest(payload) is True
        assert leaderboard.is_evidence_manifest(payload) is False

    def test_legacy_ok_true_dry_run_is_a_plan(self):
        payload = {"ok": True, "outputs": {}, "stages": DRY_RUN_STAGE + DRY_RUN_STAGE}
        assert leaderboard.is_dry_run_manifest(payload) is True
        assert leaderboard.is_evidence_manifest(payload) is False

    def test_legacy_mixed_plan_is_a_plan(self):
        # The base writer with a warm pipeline_state.json: some stages planned,
        # the rest skipped. It executed nothing and still said ok=true.
        payload = {"ok": True, "outputs": {}, "stages": DRY_RUN_STAGE + SKIPPED}
        assert leaderboard.is_dry_run_manifest(payload) is True
        assert leaderboard.is_evidence_manifest(payload) is False

    def test_failed_run_is_a_real_run_but_not_evidence(self):
        payload = {"ok": False, "stages": FAILED}
        assert leaderboard.is_dry_run_manifest(payload) is False
        assert leaderboard.executed_any_stage(payload) is True
        assert leaderboard.is_evidence_manifest(payload) is False

    def test_noop_resume_is_a_real_manifest_but_not_a_run(self):
        payload = {"ok": True, "outputs": {}, "stages": SKIPPED}
        assert leaderboard.is_dry_run_manifest(payload) is False
        assert leaderboard.executed_any_stage(payload) is False
        assert leaderboard.is_evidence_manifest(payload) is False

    def test_finished_run_is_evidence(self):
        payload = {"ok": True, "stages": FINISHED, "outputs": {"a": "b"}}
        assert leaderboard.is_dry_run_manifest(payload) is False
        assert leaderboard.is_evidence_manifest(payload) is True

    def test_stageless_run_is_not_evidence(self):
        assert leaderboard.is_evidence_manifest({"ok": True, "stages": []}) is False

    def test_junk_stages_are_not_evidence(self):
        payload = {"ok": True, "stages": ["junk"]}
        assert leaderboard.executed_any_stage(payload) is False
        assert leaderboard.is_evidence_manifest(payload) is False


# ---------------------------------------------------------------------------
# Consumer: leaderboard.py last-run selection
# ---------------------------------------------------------------------------


class TestLastPipelineLines:
    def test_skips_newer_dry_run_plans(self, monkeypatch, tmp_path):
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(tmp_path, "20260101T000001-aaaaaaa")
        _write_manifest(
            tmp_path,
            "20260101T000002-bbbbbbb",
            stages=DRY_RUN_STAGE + DRY_RUN_STAGE,
            outputs={},
        )
        _write_manifest(
            tmp_path,
            "20260101T000003-ccccccc",
            ok=False,
            stages=DRY_RUN_STAGE,
            dry_run=True,
        )

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "20260101T000001-aaaaaaa" in text
        assert "20260101T000002-bbbbbbb" not in text
        assert "20260101T000003-ccccccc" not in text
        assert "ok=True" in text, "the real run is still reported"
        assert "executed no stage" in text, "the ignored plans are disclosed"

    def test_newer_failed_run_is_reported_not_hidden(self, monkeypatch, tmp_path):
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(tmp_path, "20260101T000001-aaaaaaa")
        _write_manifest(tmp_path, "20260101T000002-bbbbbbb", ok=False, stages=FAILED)

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "20260101T000002-bbbbbbb" in text, "the newest real run is the failed one"
        assert "ok=False" in text
        assert "20260101T000001-aaaaaaa" not in text
        assert "ok=True" not in text, "an older green must not mask the failure"

    def test_all_skipped_resume_is_not_advertised_as_a_run(self, monkeypatch, tmp_path):
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(tmp_path, "20260101T000001-aaaaaaa")
        _write_manifest(tmp_path, "20260101T000002-bbbbbbb", stages=SKIPPED, outputs={})

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "20260101T000001-aaaaaaa" in text
        assert "20260101T000002-bbbbbbb" not in text
        assert "executed no stage" in text

    def test_newer_plan_by_time_is_ignored_under_chronological_order(self, monkeypatch, tmp_path):
        """Chronological selection still never promotes a plan to "last run"."""
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(
            tmp_path,
            "t012-confirmation",
            started_at="2026-12-08T03:11:02",
            finished_at="2026-12-08T06:36:09",
        )
        _write_manifest(
            tmp_path,
            "aaa-later-plan",
            dry_run=True,
            outputs={},
            started_at="2026-12-08T07:00:00",
            finished_at="2026-12-08T07:00:01",
        )

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "`t012-confirmation`" in text
        assert "aaa-later-plan" not in text
        assert "executed no stage" in text, "the ignored plan is disclosed"

    def test_last_run_is_chronological_not_name_ordered(self, monkeypatch, tmp_path):
        """The "last pipeline run" is the latest by manifest time, not by run id.

        B-04b ran the prerequisite fetch (``t012-fetch``, 00:44) before the
        96-cell confirmation (``t012-confirmation``, 03:11). Name order sorts
        ``t012-fetch`` after ``t012-confirmation``, so the dashboard reported
        the fetch as the last run and hid the confirmation stage table.
        """
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(
            tmp_path,
            "t012-confirmation",
            started_at="2026-12-08T03:11:02",
            finished_at="2026-12-08T06:36:09",
        )
        _write_manifest(
            tmp_path,
            "t012-fetch",
            started_at="2026-12-08T00:44:10",
            finished_at="2026-12-08T00:59:20",
        )

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "`t012-confirmation`" in text, "the later run is the last run"
        assert "`t012-fetch`" not in text, "the older run is not advertised as last"

    def test_manifest_without_timestamps_keeps_name_order(self, monkeypatch, tmp_path):
        """Manifests written by an older runner keep the historical name order."""
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(tmp_path, "20260101T000001-aaaaaaa")
        _write_manifest(tmp_path, "20260101T000002-bbbbbbb", ok=False, stages=FAILED)

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "20260101T000002-bbbbbbb" in text
        assert "20260101T000001-aaaaaaa" not in text

    def test_corrupt_newer_manifest_is_disclosed(self, monkeypatch, tmp_path):
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(tmp_path, "20260101T000001-aaaaaaa")
        _write_manifest(tmp_path, "20260101T000002-bbbbbbb", raw="{not json")

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "20260101T000001-aaaaaaa" in text
        assert "Unreadable newer manifest(s) ignored: `20260101T000002-bbbbbbb`" in text

    def test_malformed_stage_record_is_disclosed_not_rendered(self, monkeypatch, tmp_path):
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(tmp_path, "20260101T000001-aaaaaaa")
        _write_manifest(
            tmp_path,
            "20260101T000002-bbbbbbb",
            stages=[{"status": "finished"}, {"status": "failed"}],
        )
        # Corrupt the second stage in place: one valid record plus one string.
        corrupt = tmp_path / PIPELINE_DIR / "20260101T000002-bbbbbbb" / "manifest.json"
        payload = json.loads(corrupt.read_text())
        payload["stages"][1] = "not-a-stage"
        corrupt.write_text(json.dumps(payload))

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "20260101T000001-aaaaaaa" in text
        assert "Unreadable newer manifest(s) ignored: `20260101T000002-bbbbbbb`" in text

    def test_skipped_stages_render_as_skipped_not_stale_finished(self, monkeypatch, tmp_path):
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(
            tmp_path,
            "20260101T000001-aaaaaaa",
            stages=[{"status": "finished", "exit_code": 0, "elapsed_seconds": 5.0}, {"status": "finished", "exit_code": 0, "skipped": True}],
        )

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "| smart_home | `stage_0` | finished | 0 | 5.0 |" in text
        assert "| smart_home | `stage_1` | skipped | — | — |" in text

    def test_only_plans_reports_no_real_run(self, monkeypatch, tmp_path):
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(tmp_path, "20260101T000001-aaaaaaa", stages=DRY_RUN_STAGE, outputs={})
        _write_manifest(
            tmp_path,
            "20260101T000002-bbbbbbb",
            ok=False,
            stages=DRY_RUN_STAGE,
            dry_run=True,
        )

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "No real pipeline run yet" in text
        assert "ok=" not in text
        assert "20260101T000002-bbbbbbb" not in text

    def test_writer_noop_shapes_are_ignored_and_disclosed(self, monkeypatch, tmp_path):
        """The writer's own no-op manifests never replace the last real run."""
        _patch_runner(monkeypatch, tmp_path)
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _write_manifest(tmp_path, "20260101T000001-aaaaaaa")
        _seed_finished_state(tmp_path)
        _, resume_path = _run_real(monkeypatch, tmp_path, "20260101T000002-bbbbbbb")
        _, empty_path = _run_real(
            monkeypatch,
            tmp_path,
            "20260101T000003-ccccccc",
            "--stages",
            "no-such-stage",
        )

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert json.loads(resume_path.read_text())["status"] == "no_op"
        assert json.loads(empty_path.read_text())["status"] == "no_op"
        assert "20260101T000001-aaaaaaa" in text
        assert "20260101T000002-bbbbbbb" not in text
        assert "20260101T000003-ccccccc" not in text
        assert "ok=True" in text, "the real run is still reported"
        assert "executed no stage" in text, "the ignored no-ops are disclosed"
        assert "--stages" in text, "the empty-filter shape is disclosed too"

    def test_only_noop_invocations_report_no_real_run(self, monkeypatch, tmp_path):
        _patch_runner(monkeypatch, tmp_path)
        monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
        _seed_finished_state(tmp_path)
        _run_real(monkeypatch, tmp_path, "20260101T000001-aaaaaaa")
        _run_real(
            monkeypatch,
            tmp_path,
            "20260101T000002-bbbbbbb",
            "--stages",
            "no-such-stage",
        )

        text = "\n".join(leaderboard.last_pipeline_lines())

        assert "No real pipeline run yet" in text
        assert "ok=" not in text
        assert "20260101T000002-bbbbbbb" not in text


# ---------------------------------------------------------------------------
# Acceptance: re-running --dry-run leaves PROGRESS.md unchanged
# ---------------------------------------------------------------------------


def _without_generated(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.startswith("- generated:"))


def test_repeated_dry_run_leaves_progress_unchanged(monkeypatch, tmp_path):
    _patch_runner(monkeypatch, tmp_path)
    monkeypatch.setattr(leaderboard, "ROOT", tmp_path)
    monkeypatch.setattr(leaderboard, "SMART_HOME_RESULTS", tmp_path / "smart_home_results")
    monkeypatch.setattr(leaderboard, "STOCKS_RESULTS", tmp_path / "stocks_results")

    # One real run, then a dry-run plan: PROGRESS.md is generated in this state.
    _write_manifest(tmp_path, "20260101T000001-aaaaaaa")
    _run_dry(monkeypatch, tmp_path, "20260101T000002-bbbbbbb")
    progress = tmp_path / "PROGRESS.md"
    monkeypatch.setattr(sys, "argv", ["leaderboard.py", "--out", str(progress)])
    leaderboard.main()

    before_file = progress.read_text()
    before_lines = leaderboard.last_pipeline_lines()

    # Re-running the plan changes neither the file nor its pipeline section.
    _run_dry(monkeypatch, tmp_path, "20260101T000003-ccccccc")
    assert progress.read_text() == before_file
    assert leaderboard.last_pipeline_lines() == before_lines

    # Even a dashboard regeneration after the new plan changes only the
    # generated timestamp, never the selected run or the stage table.
    monkeypatch.setattr(sys, "argv", ["leaderboard.py", "--out", str(progress)])
    leaderboard.main()
    assert _without_generated(progress.read_text()) == _without_generated(before_file)


# ---------------------------------------------------------------------------
# Consumer: the data provenance line
# ---------------------------------------------------------------------------


def test_data_hash_line_finds_the_stocks_tickers_sidecar(monkeypatch, tmp_path):
    """The stocks sidecar lives at ``data/data_sha256.json``, not one level up.

    ``common.record_sidecars(TICKERS_PATH)`` writes the manifest next to the
    tickers directory (``fixed_case_studies/stocks/data/data_sha256.json``).
    The dashboard looked at ``fixed_case_studies/stocks/data_sha256.json`` and
    printed "stocks data: **not fetched**" for a study with 405 hashed ticker
    files, so the availability line contradicted the fitted evidence.
    """
    import hashlib

    stocks_files = {"AAPL.csv": "a" * 64, "MSFT.csv": "b" * 64}
    stocks_sidecar = (
        tmp_path / "fixed_case_studies" / "stocks" / "data" / "data_sha256.json"
    )
    stocks_sidecar.parent.mkdir(parents=True)
    stocks_sidecar.write_text(json.dumps({"files": stocks_files}))
    smart_files = {"boston_temp_until_20160401.csv": "c" * 64}
    smart_sidecar = tmp_path / "fixed_case_studies" / "smart_home" / "data_sha256.json"
    smart_sidecar.parent.mkdir(parents=True)
    smart_sidecar.write_text(json.dumps({"files": smart_files}))
    monkeypatch.setattr(leaderboard, "ROOT", tmp_path)

    line = leaderboard.data_hash_line()
    stocks_digest = hashlib.sha256(
        json.dumps(stocks_files, sort_keys=True).encode()
    ).hexdigest()
    smart_digest = hashlib.sha256(
        json.dumps(smart_files, sort_keys=True).encode()
    ).hexdigest()

    assert "stocks data: **not fetched**" not in line
    assert f"stocks data manifest `{stocks_digest[:12]}…`" in line
    assert f"smart_home data manifest `{smart_digest[:12]}…`" in line


# ---------------------------------------------------------------------------
# Stocks confirmation plan (G-009 / D-012): the approved 96-cell config set
# and the 24 frozen 2023-2024 fetch origins are planned only when
# ``--allow-confirmation`` is passed.
# ---------------------------------------------------------------------------


def _copy_frozen_protocol(tmp_path: Path) -> None:
    """Stage the frozen confirmation origins where a patched ROOT looks for them."""
    src = REPO_ROOT / "fixed_case_studies" / "protocol"
    dst = tmp_path / "fixed_case_studies" / "protocol"
    dst.mkdir(parents=True)
    for name in ("CONFIRMATION_ORIGINS.csv", "CONFIRMATION_ORIGINS.sha256"):
        (dst / name).write_text((src / name).read_text())


def _frozen_confirmation_origins() -> list[str]:
    import pandas as pd

    csv = REPO_ROOT / "fixed_case_studies" / "protocol" / "CONFIRMATION_ORIGINS.csv"
    return pd.read_csv(csv)["origin"].tolist()


def _stocks_dry_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "run_pipeline.py",
        "--study",
        "stocks",
        "--profile",
        "full",
        "--dry-run",
        "--out-root",
        str(tmp_path / PIPELINE_DIR),
        *extra,
    ]


def test_stocks_confirmation_plan_uses_the_approved_config_set():
    """G-009 / D-012 option 2c: 4 configs x 24 frozen origins = 96 cells."""
    stages = run_pipeline.stocks_stages("full", True)
    assert [s.name for s in stages] == [
        "fetch",
        "development",
        "baselines",
        "report",
        "leaderboard",
        "confirmation",
        "baselines_confirmation",
        "report_confirmation",
        "leaderboard_confirmation",
    ]

    from fixed_case_studies.stocks import config as cfg

    confirmation = next(s for s in stages if s.name == "confirmation")
    assert confirmation.total == 96
    assert confirmation.args == [
        "--confirmation-approved",
        "--configs",
        *run_pipeline.CONFIRMATION_CONFIGS,
    ]
    assert confirmation.needs_approval is True
    assert run_pipeline.CONFIRMATION_CONFIGS == (
        "seasonal_reg_on",
        "no_transfer",
        "transfer_only",
        "target_only",
    )
    assert cfg.SELECTED_CONFIG == "seasonal_reg_on"
    assert run_pipeline.CONFIRMATION_CONFIGS[0] == cfg.SELECTED_CONFIG

    fetch = next(s for s in stages if s.name == "fetch")
    expected_origins = [*cfg.DEV_ORIGINS, *_frozen_confirmation_origins()]
    assert fetch.args == ["--origins", *expected_origins]
    assert fetch.total == 48
    assert len(fetch.args) - 1 == 48
    assert fetch.args.count("2023-01-01") == 1
    assert fetch.args.count("2024-12-01") == 1


def test_stocks_development_plan_is_unchanged_without_the_flag():
    """No --allow-confirmation -> the archived development plan, byte for byte."""
    from fixed_case_studies.stocks import config as cfg

    stages = run_pipeline.stocks_stages("full", False)
    assert [s.name for s in stages] == [
        "fetch",
        "development",
        "baselines",
        "report",
        "leaderboard",
    ]
    assert stages[0].args == ["--origins", *cfg.DEV_ORIGINS]
    assert stages[0].total == 24
    assert all("--confirmation-approved" not in s.args for s in stages)
    assert not any("confirmation" in s.name for s in stages)


def test_confirmation_dry_run_plans_48_origins_and_writes_no_results(
    monkeypatch, tmp_path
):
    _patch_runner(monkeypatch, tmp_path)
    _copy_frozen_protocol(tmp_path)
    out_root = tmp_path / PIPELINE_DIR
    manifest_path = out_root / "t012-plan" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", _stocks_dry_argv(tmp_path, "--allow-confirmation", "--run-id", "t012-plan"))
    with pytest.raises(SystemExit) as excinfo:
        run_pipeline.main()
    assert excinfo.value.code == 0

    payload = json.loads(manifest_path.read_text())
    assert payload["dry_run"] is True
    assert payload["status"] == "dry_run"
    assert payload["ok"] is False
    assert [s["stage"] for s in payload["stages"]] == [
        "fetch",
        "development",
        "baselines",
        "report",
        "leaderboard",
        "confirmation",
        "baselines_confirmation",
        "report_confirmation",
        "leaderboard_confirmation",
    ]
    confirmation = next(s for s in payload["stages"] if s["stage"] == "confirmation")
    assert confirmation["total_units"] == 96
    assert (
        "--confirmation-approved --configs seasonal_reg_on no_transfer "
        "transfer_only target_only" in confirmation["command"]
    )
    fetch = next(s for s in payload["stages"] if s["stage"] == "fetch")
    assert fetch["total_units"] == 48
    assert len(fetch["command"].split("--origins", 1)[1].split()) == 48

    # A plan is not a run: no study result tree was created or touched.
    results = tmp_path / "fixed_case_studies" / "results"
    assert sorted(p.name for p in results.iterdir()) == ["pipeline"]
    assert not (results / "pipeline_state.json").exists()
    for forbidden in (
        "development",
        "baselines_development",
        "confirmation",
        "baselines_confirmation",
        "report",
    ):
        assert not (results / forbidden).exists()


def test_development_dry_run_keeps_the_24_origin_fetch(monkeypatch, tmp_path):
    _patch_runner(monkeypatch, tmp_path)
    _copy_frozen_protocol(tmp_path)
    out_root = tmp_path / PIPELINE_DIR
    monkeypatch.setattr(
        sys,
        "argv",
        _stocks_dry_argv(tmp_path, "--run-id", "t012-dev-plan"),
    )
    with pytest.raises(SystemExit) as excinfo:
        run_pipeline.main()
    assert excinfo.value.code == 0

    payload = json.loads((out_root / "t012-dev-plan" / "manifest.json").read_text())
    assert [s["stage"] for s in payload["stages"]] == [
        "fetch",
        "development",
        "baselines",
        "report",
        "leaderboard",
    ]
    fetch = next(s for s in payload["stages"] if s["stage"] == "fetch")
    assert fetch["total_units"] == 24
    assert "2023-01-01" not in fetch["command"]
