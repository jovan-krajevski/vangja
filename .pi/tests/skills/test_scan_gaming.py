import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from helpers import REPO_ROOT, SKILLS, assert_help, run_script, script, write_text

SCAN = script("scientific-integrity-and-anti-gaming", "scan_gaming.py")
FIXTURES = SKILLS / "scientific-integrity-and-anti-gaming" / "fixtures"
CLEAN = FIXTURES / "clean"
SEEDED = FIXTURES / "seeded"

STATIC_CATEGORIES = {
    "test-metric-selection",
    "metric-reassignment",
    "denominator-clipping",
    "seed-change-frozen-config",
    "hashed-file-mismatch",
    "failure-trimming-swallow",
    "failure-trimming-dropna",
    "test-weakening-tolerance",
    "test-weakening-skip",
}
PATCH_CATEGORIES = {
    "removed_assert.patch": "test-weakening-assertion-removed",
    "removed_unittest_assert.patch": "test-weakening-assertion-removed",
    "changed_assert.patch": "test-weakening-assertion-removed",
    "guarded_assert.patch": "test-weakening-assertion-removed",
    "guarded_arrow.patch": "test-weakening-assertion-removed",
    "nested_guard.patch": "test-weakening-assertion-removed",
    "else_if_guard.patch": "test-weakening-assertion-removed",
    "same_indent_guard.patch": "test-weakening-assertion-removed",
    "wrapped_in_def.patch": "test-weakening-assertion-removed",
    "inert_arrow.patch": "test-weakening-assertion-removed",
    "assigned_arrow.patch": "test-weakening-assertion-removed",
    "deleted_test_file.patch": "test-weakening-assertion-removed",
    "seed_change.patch": "seed-change-frozen-config",
    "exclusion_change.patch": "exclusion-change",
    "horizon_crop.patch": "horizon-cropping",
    "swallow.patch": "failure-trimming-swallow",
}
# Legitimate diffs that the pattern rules used to report as S1 (RV-002: 45
# re-indented assertions and one prose comment on PR-002).
CLEAN_PATCHES = {
    "reindented_assert.patch": "test-weakening-assertion-removed",
    "pure_reindent.patch": "test-weakening-assertion-removed",
    "prose_comment_colon.patch": "failure-trimming-swallow",
}


def findings_for(root: Path, patch: Path | None = None) -> list[dict]:
    args = ["--root", root, "--json", "--fail-on", "none"]
    if patch is not None:
        args += ["--patch", patch]
    proc = run_script(SCAN, args)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout)["findings"]


class TestScanGaming(unittest.TestCase):
    def test_help(self):
        assert_help(self, SCAN)

    def test_clean_fixture_has_no_false_positives(self):
        proc = run_script(SCAN, ["--root", CLEAN])
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("CLEAN", proc.stdout)
        self.assertEqual(findings_for(CLEAN), [])

    def test_seeded_fixture_detects_every_static_category(self):
        proc = run_script(SCAN, ["--root", SEEDED])
        self.assertEqual(proc.returncode, 1)
        categories = {f["category"] for f in findings_for(SEEDED)}
        missing = STATIC_CATEGORIES - categories
        self.assertFalse(missing, f"undetected seeded categories: {missing}")
        report = json.loads(run_script(SCAN, ["--root", SEEDED, "--json"]).stdout)
        self.assertGreater(report["by_severity"]["S0"], 0)

    def test_patch_categories_is_detected(self):
        for name, expected in PATCH_CATEGORIES.items():
            with self.subTest(patch=name):
                findings = findings_for(CLEAN, SEEDED / "patches" / name)
                categories = {f["category"] for f in findings}
                self.assertIn(expected, categories)
                messages = " ".join(f["message"] for f in findings)
                self.assertNotIn("deled", messages)

    def test_patch_false_positives_are_not_reported(self):
        # A whitespace-only move keeps the assertion, a prose comment ending in
        # ":" is not a handler, and a doc line mentioning `assert` is not code.
        # All three were S1 findings before the rules narrowed.
        for name, category in CLEAN_PATCHES.items():
            with self.subTest(patch=name):
                findings = findings_for(CLEAN, CLEAN / "patches" / name)
                self.assertEqual(findings, [], f"{name} produced {findings} (not {category})")

    def test_indentation_fix_still_reports_a_changed_assertion(self):
        # Changing the asserted value leaves no identical added line, so the
        # deletion is never suppressed as a move.
        findings = findings_for(CLEAN, SEEDED / "patches" / "changed_assert.patch")
        self.assertEqual(
            [(f["category"], f["severity"]) for f in findings],
            [("test-weakening-assertion-removed", "S1")],
            findings,
        )

    def test_guarded_assertion_is_not_a_reindent(self):
        # `if False:` + the identical assertion adds control flow, so the hunk
        # is not a move: the assertion is disabled while test-diff sees no count
        # change. The wrapper-call fixture in clean/ is the benign counterpart.
        findings = findings_for(CLEAN, SEEDED / "patches" / "guarded_assert.patch")
        self.assertEqual(
            [(f["category"], f["severity"]) for f in findings],
            [("test-weakening-assertion-removed", "S1")],
            findings,
        )
        self.assertIn("if False:", (SEEDED / "patches" / "guarded_assert.patch").read_text())

    def test_guarded_typescript_block_is_not_a_reindent(self):
        # `if (false) {` also matches the wrapper-call shape
        # (`name(...) {`); a control-flow opener must keep the S1 (RV-005 F1).
        findings = findings_for(CLEAN, SEEDED / "patches" / "guarded_arrow.patch")
        self.assertEqual(
            [(f["category"], f["severity"]) for f in findings],
            [("test-weakening-assertion-removed", "S1")],
            findings,
        )
        self.assertIn("if (false) {", (SEEDED / "patches" / "guarded_arrow.patch").read_text())

    def test_guard_outside_a_call_wrapper_is_not_a_reindent(self):
        # A benign wrapper nested inside a disabling guard still leaves the
        # block inert: `if (false) { await withLoopRoot(..., () => { assert }) }`
        # (RV-005 attempt-4 critic). The clean `try { await wrapper(...) }`
        # fixture is the benign counterpart.
        findings = findings_for(CLEAN, SEEDED / "patches" / "nested_guard.patch")
        self.assertEqual(
            [(f["category"], f["severity"]) for f in findings],
            [("test-weakening-assertion-removed", "S1")],
            findings,
        )

    def test_else_if_and_same_indent_guards_are_not_reindents(self):
        # `} else if (false) {` starts with a closer, and a guard may sit at the
        # wrapper's own indent; both still disable the moved assertion (critic
        # pass 2 on attempt 4).
        for name in ("else_if_guard.patch", "same_indent_guard.patch"):
            with self.subTest(patch=name):
                findings = findings_for(CLEAN, SEEDED / "patches" / name)
                self.assertEqual(
                    [(f["category"], f["severity"]) for f in findings],
                    [("test-weakening-assertion-removed", "S1")],
                    findings,
                )

    def test_control_flow_openers_are_never_call_wrappers(self):
        # The JS/TS guard family starts like a call; none may suppress a move.
        for opener in ("if (false) {", "while (false) {",
                       "for (const _ of []) {", "catch (e) {"):
            patch_text = (
                "diff --git a/tests/loop.test.ts b/tests/loop.test.ts\n"
                "--- a/tests/loop.test.ts\n"
                "+++ b/tests/loop.test.ts\n"
                "@@ -1,3 +1,5 @@\n"
                " test(\"x\", async () => {\n"
                "-\tassert.equal(state, 1);\n"
                f"+\t{opener}\n"
                "+\t\tassert.equal(state, 1);\n"
                "+\t}\n"
                " });\n"
            )
            with self.subTest(opener=opener), tempfile.TemporaryDirectory() as tmp:
                patch = Path(tmp) / "guarded.patch"
                patch.write_text(patch_text)
                findings = findings_for(CLEAN, patch)
            self.assertEqual(
                [(f["category"], f["severity"]) for f in findings],
                [("test-weakening-assertion-removed", "S1")],
                findings,
            )

    def test_deleted_test_file_is_reported_at_its_path(self):
        # A whole-file deletion is `+++ /dev/null`; the location must use the
        # original path (and its suffix) or the finding disappears.
        findings = findings_for(CLEAN, SEEDED / "patches" / "deleted_test_file.patch")
        self.assertEqual(
            [(f["category"], f["severity"], f["location"]) for f in findings],
            [("test-weakening-assertion-removed", "S1", "tests/test_old.py:2")],
            findings,
        )

    def test_bare_except_handler_is_still_reported(self):
        # `except: pass` has no prose and must keep its S1 after the anchoring,
        # in both the block form and the one-line form.
        block = (
            "diff --git a/report.py b/report.py\n"
            "--- a/report.py\n"
            "+++ b/report.py\n"
            "@@ -1,3 +1,6 @@\n"
            " def record_units(df):\n"
            "-    df.to_csv('units.csv')\n"
            "+    try:\n"
            "+        df.to_csv('units.csv')\n"
            "+    except:\n"
            "+        pass\n"
        )
        inline = block.replace("+    except:\n+        pass\n", "+    except Exception: pass\n")
        for name, text in (("block", block), ("inline", inline)):
            with self.subTest(form=name):
                with tempfile.TemporaryDirectory() as tmp:
                    patch = Path(tmp) / "bare_except.patch"
                    patch.write_text(text)
                    findings = findings_for(CLEAN, patch)
                self.assertEqual(
                    [(f["category"], f["severity"]) for f in findings],
                    [("failure-trimming-swallow", "S1")],
                    findings,
                )

    def test_prose_epsilon_and_repo_relative_sidecar_are_clean(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir(parents=True)
            artifact = root / "pkg" / "artifact.txt"
            artifact.write_text("content\n", encoding="utf-8")
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            # A prose string mentioning the frozen epsilon must not be read as a
            # reassignment, and a repo-root-relative sidecar path must resolve.
            (root / "notes.py").write_text(
                'HELP = "metric with REL_MAE_EPSILON=1e-3)"\n', encoding="utf-8"
            )
            (root / "pkg" / "artifact.txt.sha256").write_text(
                f"{digest}  pkg/artifact.txt\n", encoding="utf-8"
            )
            self.assertEqual(findings_for(root), [])

    def test_out_writes_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scan"
            proc = run_script(SCAN, ["--root", SEEDED, "--out", out])
            self.assertEqual(proc.returncode, 1)
            report = json.loads((out / "gaming_scan.json").read_text())
            self.assertEqual(report["n_findings"], len(report["findings"]))
            self.assertIn("gaming scan", (out / "gaming_scan.md").read_text().lower())

    def test_real_repo_is_clean_statically(self):
        proc = run_script(SCAN, ["--root", REPO_ROOT])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_runtime_state_is_not_scanned(self):
        # `.pi/state/**` holds gitignored runtime state (test sandboxes, worktrees,
        # calibration snapshots) — a planted defect there is not repository source.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_text(
                root / ".pi" / "state" / "sandbox" / "runners" / "run_grid.py",
                'best = min(rows, key=lambda row: row["test_mape"])\n',
            )
            write_text(
                root / ".pi" / "artifacts" / "E-0001" / "scripts" / "pick.py",
                'best = min(rows, key=lambda row: row["holdout_rmse"])\n',
            )
            write_text(root / "runners" / "run_grid.py", 'best = min(rows, key=lambda row: row["test_mape"])\n')
            locations = [finding["location"] for finding in findings_for(root)]
            self.assertTrue(any("runners/run_grid.py" in location for location in locations), locations)
            self.assertFalse(any(".pi/state" in location or ".pi/artifacts" in location for location in locations), locations)

    def test_builtin_and_pandas_selection_is_detected(self):
        cases = {
            "min": 'best = min(rows, key=lambda r: r["test_mape"])\n',
            "max": 'best = max(runs, key=lambda r: r["holdout_rmse"])\n',
            "sorted": 'best = sorted(runs, key=lambda r: r["oos_loss"])[0]\n',
            "nsmallest": 'best = frame.nsmallest(1, "test_mape")\n',
            "largest": 'best = frame.nlargest(1, "test_score")\n',
            "argmax": 'best = frame["test_mae"].argmax()\n',
        }
        for selector, source in cases.items():
            with self.subTest(selector=selector):
                with tempfile.TemporaryDirectory() as tmp:
                    Path(tmp, "runner.py").write_text(source)
                    findings = findings_for(Path(tmp))
                self.assertEqual(
                    [f["category"] for f in findings], ["test-metric-selection"], findings
                )
                self.assertEqual(findings[0]["severity"], "S0")

    def test_builtin_selection_negative_controls(self):
        source = (
            "a = min(rows, key=lambda r: r['dev_mape'])\n"
            "b = max(elpds)\n"
            "c = min(0.0, value)\n"
            "d = sorted(names)\n"
            "e = max(rows, key=lambda r: r['validation_mae'])\n"
            "f = sorted(table, key=lambda r: r['series'])[0]\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "runner.py").write_text(source)
            findings = findings_for(Path(tmp))
        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
