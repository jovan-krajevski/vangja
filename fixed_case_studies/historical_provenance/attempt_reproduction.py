#!/usr/bin/env python3
"""Best-effort, offline reproduction attempt for the historical Vangja snapshots.

Task T-028, origin ``REVIEW:P0-1`` (``Vangja-project/REVIEW/PLAN.md:32-42``).
The task records provenance; it does not recover the historical data, does not
install the historical package and does not recompute a historical number.

The harness performs, with per-step timeouts and no network (``UV_OFFLINE=1``,
``--offline --no-index`` and an unroutable ``http://127.0.0.1:9`` proxy in every
subprocess environment):

1. anchor resolution with ``git rev-parse '<ref>^{commit}'`` + ``git cat-file``
   and the refs that contain each commit;
2. tree materialisation with ``git archive <sha> | tar -x`` (never
   ``git worktree add``, which writes under ``.git/``);
3. an environment / install / import probe per historical tree;
4. one timeboxed run of the historical smart-home entry point per tree (it is
   expected to die at data access; it is killed well before any fit);
5. the comparison of the frozen commit's committed smart-home CSVs with the
   current metric definition;
6. the discrepancy table.

``--out`` refuses to write inside the repository, so the committed bundle can
never be regenerated silently in place: generate into a temporary directory and
copy the stable files and logs into ``fixed_case_studies/historical_provenance/``
(``README.md`` documents the copy). ``--check`` re-derives into a temporary
directory and compares the three stable outputs byte for byte. ``--freeze-manifest``
is the one deliberate in-repo write: it hashes the committed bundle and writes
``MANIFEST.json`` + ``SHA256SUMS``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PKG = Path(__file__).resolve().parent
REPO_ROOT = PKG.parents[1]
STABLE_FILES = ("anchors.json", "comparison.csv", "discrepancies.csv")
LOG_SUBDIR = "attempt"
TAIL_LINES = 60

OFFLINE_ENV = {
    "UV_OFFLINE": "1",
    "PIP_NO_INDEX": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_OPTIONAL_LOCKS": "0",
    "HTTP_PROXY": "http://127.0.0.1:9",
    "HTTPS_PROXY": "http://127.0.0.1:9",
    "ALL_PROXY": "http://127.0.0.1:9",
    "http_proxy": "http://127.0.0.1:9",
    "https_proxy": "http://127.0.0.1:9",
    "all_proxy": "http://127.0.0.1:9",
    "NO_PROXY": "",
    "no_proxy": "",
}

VERDICTS = ("definitional_mismatch", "not_comparable", "exact_match")
DISCREPANCY_CATEGORIES = (
    "environment",
    "dependency",
    "data",
    "api",
    "metric",
    "branch",
    "release-artifact",
)

NON_CLAIMS = [
    ("no bit-for-bit reproduction: no historical seed or installable "
    "environment was recovered and the historical scoring frame is left open, "
    "and no historical metric was recomputed from "
    "data (the only derived historical statistics are the min/median/max of "
    "the committed mape column and the row/model counts, quoted as "
    "descriptive properties of that committed column and compared to nothing)"),
    ("the anchor commit is where a historical number is committed, not a "
    "commit evidenced to have generated each row: the committed smart-home "
    "CSVs have no commit, seed, timestamp or environment column (the column "
    "list is in attempt/14_comparison_parse.log), so no historical row can be "
    "tied to a run, and 'produced' in this record means 'the tree at this "
    "commit contains the committed output'"),
    ("no accuracy, calibration or covariance claim: the historical values are "
    "quotable only as frozen quotes from their commit"),
    ("no cross-definition delta: the historical metrics are per-series "
    "MSE/RMSE/MAE/MAPE over the historical test window on the frame the "
    "historical runner scores (its own case-study metric call; the metric "
    "function, its commit and its blob sha256 are in comparison.csv's "
    "definition columns), the current primary metric is "
    "Relative MAE vs persistence, "
    "and no subtraction, ratio or ranking across the two can be computed from "
    "these artifacts; a cross-definition delta would need ONE metric applied "
    "to both models on the same unit set, which this task does not do; the "
    "historical classical table does contain persistence-type baselines "
    "(seasonal naive and rolling/global means), so a model-to-naive ratio is "
    "constructible within that one table, but none is computed here and it "
    "would be 4 appliance series (no Boston context as a target), one split "
    "from 2016-04-01 to the 2016-12-16 data end (it forecasts the whole test "
    "window, horizon = len(test_y); the 365-day request and its truncation "
    "belong to the sweep runner, `case_studies/smart_home/run.py` at "
    "`8028c5108d926c58ec4e9b29f72842f2b9d8d095` (blob sha256 "
    "`1ffbccb5c8a27d7b2e87f24d30490d192ed0d52b18522432d127dc578632259d`, "
    "predict(horizon=365) at line 191), not to this table), no epsilon-based "
    "unit exclusion "
    "(the current rule excludes persistence-MAE values below 1e-3), and the "
    "committed classical_summary.csv is a per-model mean rather than a "
    "per-unit median, so it must not be paired with PROGRESS.md or the frozen "
    "study"),
    ("no historical row is a selection-free estimate: every row is a "
    "fit-then-forecast evaluation, and the best configuration for each "
    "series is chosen on the same window that scores it "
    "(fixed_case_studies/reaudit/FINDING_STATUS.md:22 WS-M-004, evidence in "
    "fixed_case_studies/reaudit/evidence/WS-M-004.txt), which is why no "
    "historical value is quoted as a performance result"),
    ("the historical smart-home sweep is not a selection input for the frozen "
    "study: no study or selection path reads its CSVs into a computation (the "
    "re-audit's recorded pre-fix probe runs 'git show <commit>:<path> | head' "
    "on them and quotes the output in its evidence/, nothing imports this "
    "harness, and the only other reader is a documentation notebook, "
    "docs/source/notebooks/01_case_study_smart_home.ipynb:1999-2001, which "
    "reads the committed CSV to print a per-series minimum table under a "
    "'best Vangja model vs Prophet' heading; no frozen config, runner or "
    "selection path consumes it), the frozen "
    "smart-home configuration has no reference to the historical tree, the "
    "sweep's rows are 5 series labelled by the 2013/2014/2015 context start "
    "and score one 2016-04-01 split on the dates up to the data end (the "
    "requested 365-day horizon is truncated), whereas the frozen study has 4 "
    "appliance targets, never the Boston context as a target, one 260-day "
    "primary horizon plus two 2016 rolling origins; the sweep is pre-audit "
    "historical evidence only, not the frozen study's selection evidence, and "
    "the evidence D-009 supersedes is the T-008 development artifacts rather "
    "than this sweep"),
    ("the historical trees' import probes succeed (the public API imports "
    "under the frozen interpreter) but that is not fit viability: the "
    "historical requires-python excludes this interpreter, the dependency "
    "pins conflict, and no historical fit was attempted"),
    ("P0-6 (both studies from one commit), P0-15 and P0-17 remain partial and "
    "this record does not re-score readiness; READINESS_AUDIT's committed "
    "P0-1 row still reads 'no PROVENANCE.md exists' and is stale until a human "
    "updates it, so no readiness verdict follows from closing P0-1"),
    ("no transcription check: this record does not verify how any draft or "
    "published table transcribed the historical values; it records where the "
    "committed files are and what columns they contain"),
    ("the release 0.2.4 PyPI artifact was not fetched or verified; only the "
    "local tag object was resolved"),
]

# ---------------------------------------------------------------------------
# Anchors
# ---------------------------------------------------------------------------

ANCHORS = [
    {
        "id": "smart_home-main",
        "dataset": "smart_home",
        "kind": "branch",
        "dataset_ref": "main@8028c51",
        "ref": "8028c51",
        "tree": "smart-home-main-8028c51",
        "entry_point": "case_studies/smart_home/run.py",
        "produced": (
            "the historical smart-home hyperparameter sweep (metrics.csv) and "
            "the classical baselines (results_classical/)"
        ),
        "outputs": [
            ("case_studies/smart_home/metrics.csv", "csv"),
            ("case_studies/smart_home/results_classical/classical_summary.csv", "csv"),
            ("case_studies/smart_home/run.py", "text"),
        ],
        "containment": {
            "classification": "local_branch",
            "local_ref": "refs/heads/main",
            "remote_ref": "refs/remotes/origin/main",
        },
        "note": (
            "the pre-audit-fix main snapshot used as the historical baseline in "
            "fixed_case_studies/reaudit/README.md:99-110; reachable from local "
            "main as well as update_pymc and vangja_loop_20261018"
        ),
        "inventory": [
            "case_studies/smart_home/run.py",
            "case_studies/smart_home/run_vangja.py",
        ],
        "loader_source": "src/vangja/datasets/loaders.py",
    },
    {
        "id": "stocks-stocks_use_case",
        "dataset": "stocks",
        "kind": "branch",
        "dataset_ref": "stocks_use_case@74962f7",
        "ref": "74962f7",
        "tree": "stocks-74962f7",
        "entry_point": "case_studies/smart_home/run_vangja.py",
        "produced": (
            "the stocks_use_case tip: the stocks case-study runners and the "
            "renamed smart-home runner"
        ),
        "outputs": [
            ("case_studies/stocks/run_vangja.py", "text"),
            ("case_studies/smart_home/run_vangja.py", "text"),
            ("case_studies/smart_home/metrics.csv", "csv"),
        ],
        "containment": {
            "classification": "remote_tracking_only",
            "local_ref": None,
            "remote_ref": "refs/remotes/origin/stocks_use_case",
        },
        "inventory": [
            "case_studies/stocks/results",
            "case_studies/smart_home/run.py",
            "case_studies/smart_home/run_vangja.py",
        ],
        "loader_source": "src/vangja/datasets/loaders.py",
        "note": (
            "reachable only from refs/remotes/origin/stocks_use_case; no result "
            "payload for the stocks study is committed at this commit "
            "(git ls-tree finds only scripts), so the stocks numbers are not "
            "recoverable from git"
        ),
    },
    {
        "id": "release-0.2.4",
        "dataset": "release",
        "kind": "release",
        "dataset_ref": "release 0.2.4",
        "ref": "0.2.4",
        "tree": None,
        "entry_point": None,
        "produced": "the source tree of the released version (lightweight tag)",
        "outputs": [
            ("pyproject.toml", "text"),
        ],
        "containment": {
            "classification": "local_branch",
            "local_ref": "refs/heads/main",
            "remote_ref": "refs/remotes/origin/main",
        },
        "note": (
            "the tag resolves to a commit; the sdist/wheel published on PyPI is "
            "a separate build that is not in git and was NOT fetched. Offline "
            "verification is impossible; the human command that would verify it "
            "is: python -m pip download --no-deps --no-binary :all: "
            "vangja==0.2.4 -d <DIR> and compare the sha256 of the downloaded "
            "file with urls[].digests.sha256 from "
            "https://pypi.org/pypi/vangja/0.2.4/json (network required)"
        ),
    },
    {
        "id": "smart_home-evidence-d7937e1",
        "dataset": "smart_home",
        "kind": "commit",
        "dataset_ref": "smart-home evidence@d7937e1",
        "ref": "d7937e1",
        "tree": "smart-home-evidence-d7937e1",
        "entry_point": None,
        "produced": (
            "the commit named at fixed_case_studies/smart_home/"
            "best_hyperparams.md:12 as the provenance of the hyperparameter "
            "selection evidence"
        ),
        "outputs": [
            ("fixed_case_studies/smart_home/config.py", "text"),
            ("fixed_case_studies/smart_home/data_sha256.json", "json"),
        ],
        "containment": {
            "classification": "remote_tracking_only",
            "local_ref": None,
            "remote_ref": "refs/remotes/origin/update_pymc",
        },
        "inventory": ["fixed_case_studies/smart_home/results_hyperparams"],
        "note": (
            "the selection evidence itself (results_hyperparams/*) is not "
            "committed at this commit; d7937e1 is the code/environment anchor, "
            "not the commit that froze the selected values (the selection is "
            "frozen separately in fixed_case_studies/smart_home/"
            "best_hyperparams.md; results_hyperparams/* is absent here)"
        ),
    },
]

# Tracked files that back the current numbers. Each row is
# (id, path, manifest key or None, extra parser).
CURRENT_ARTIFACTS = [
    (
        "confirmation_bundle",
        "fixed_case_studies/confirmation/MANIFEST.json",
        "manifest_sha256",
    ),
    ("progress_md", "PROGRESS.md", "file_sha256"),
    ("section11_bundle", "fixed_case_studies/section11/MANIFEST.json", "manifest_sha256"),
    (
        "section11_smart_home_bundle",
        "fixed_case_studies/section11_smart_home/MANIFEST.json",
        "manifest_sha256",
    ),
    (
        "map_multistart_bundle",
        "fixed_case_studies/map_multistart/MANIFEST.json",
        "manifest_sha256",
    ),
    (
        "prior_selection_bundle",
        "fixed_case_studies/prior_selection/MANIFEST.json",
        "manifest_sha256",
    ),
    ("uv_lock", "uv.lock", "file_sha256"),
    (
        "frozen_environment",
        "fixed_case_studies/jss_paper/environment.json",
        "file_sha256",
    ),
    ("current_metric_code", "src/vangja/utils.py", "file_sha256"),
    ("current_metric_epsilon", "fixed_case_studies/common.py", "file_sha256"),
    ("current_smart_home_config", "fixed_case_studies/smart_home/config.py", "file_sha256"),
    ("current_smart_home_runner", "fixed_case_studies/smart_home/runner.py", "file_sha256"),
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_csv(path: Path, fieldnames, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv_bytes(payload: bytes) -> list[dict]:
    text = payload.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


RUNTIME_NOTES: list[str] = []


def try_git(*args: str, timeout: int = 120) -> tuple[int, str]:
    """Run git and return ``(exit code, combined output)`` without raising."""
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"},
        check=False,
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def repo_roots() -> list[Path]:
    """Return the repository roots to normalise, longest first.

    A failing ``git rev-parse --git-common-dir`` is the one documented
    fallback: the failure is recorded in ``RUNTIME_NOTES`` (and therefore in
    every log header) instead of being swallowed.
    """
    roots = {REPO_ROOT.resolve()}
    code, output = try_git("rev-parse", "--git-common-dir")
    if code != 0:
        note = (
            "repo_roots: 'git rev-parse --git-common-dir' failed "
            f"({output}); normalising the worktree root only"
        )
        if note not in RUNTIME_NOTES:
            RUNTIME_NOTES.append(note)
        return sorted(roots, key=lambda p: len(str(p)), reverse=True)
    common_path = (REPO_ROOT / output.splitlines()[0].strip()).resolve()
    if common_path.name == ".git":
        roots.add(common_path.parent)
    else:
        roots.add(common_path)
    return sorted(roots, key=lambda p: len(str(p)), reverse=True)


UV_RESOLVED = re.compile(r"(Resolved \d+ packages?) in [0-9.]+(?:ns|µs|ms|s)\b")


def normalise(text: str, out_dir: Path) -> str:
    # Replace the out dir first: it may share a prefix with the repository root
    # (e.g. a sibling directory), and replacing the root first would mangle it
    # into '<REPO>_out'.
    out = str(out_dir.resolve())
    text = text.replace(out, "<OUT>")
    for root in repo_roots():
        root_text = str(root)
        if out == root_text or out.startswith(root_text + os.sep):
            continue
        text = text.replace(root_text, "<REPO>")
    text = text.replace(str(Path.home()), "<HOME>")
    # uv prints a wall-clock resolution time; it is load-dependent, so it can
    # never enter a log whose sha256 is cited as evidence.
    text = UV_RESOLVED.sub(r"\1 in <DURATION>", text)
    return text


def tail(text: str, lines: int = TAIL_LINES) -> str:
    rows = text.splitlines()
    if len(rows) <= lines:
        return "\n".join(rows)
    return "\n".join([f"... ({len(rows) - lines} earlier lines elided)"] + rows[-lines:])


def run_git(*args: str, timeout: int = 120) -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"},
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout

@dataclass
class Step:
    command: str
    exit_code: int | str
    output: str
    note: str = ""


@dataclass
class ProbeLog:
    name: str
    description: str
    steps: list[Step] = field(default_factory=list)

    def add(self, command: str, exit_code, output: str, note: str = "") -> None:
        self.steps.append(Step(command, exit_code, output, note))

    def render(self, out_dir: Path) -> str:
        frozen = CURRENT_SHA["frozen_environment"]["sha256"]
        lines = [
            f"log: {self.name}",
            f"description: {self.description}",
            "offline: " + ", ".join(f"{k}={v}" for k, v in OFFLINE_ENV.items() if v),
            (f"frozen_environment: fixed_case_studies/jss_paper/environment.json "
            f"sha256 {frozen}"),
            ("normalisation: <OUT> = the --out directory, <REPO> = the repository "
            "root (a linked worktree and its main worktree both normalise to "
            "<REPO>), <HOME> = the home directory, <DURATION> = a volatile "
            "tool resolution time; no other token is normalised"),
            (
                "clock: no wall-clock or date is recorded; volatile tool "
                "durations are replaced with <DURATION>"
            ),
        ]
        for note in RUNTIME_NOTES:
            lines.append(f"runtime: {normalise(note, out_dir)}")
        for step in self.steps:
            lines.append("")
            lines.append(f"$ {normalise(step.command, out_dir)}")
            if step.note:
                lines.append(f"note: {step.note}")
            lines.append(f"exit_code: {step.exit_code}")
            lines.append("--- output tail ---")
            lines.append(normalise(step.output, out_dir).rstrip())
        return "\n".join(lines).rstrip() + "\n"


def run_command(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict | None = None,
    timeout: int = 120,
    stdin_bytes: bytes | None = None,
) -> tuple[int | str, str]:
    proc_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc_env.update(OFFLINE_ENV)
    if env:
        proc_env.update(env)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            input=stdin_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=proc_env,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        partial = (exc.output or b"").decode("utf-8", "replace")
        return "timeout", partial + f"\n[harness] killed after {timeout}s"
    return proc.returncode, proc.stdout.decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# Anchor resolution
# ---------------------------------------------------------------------------


def blob(commit: str, path: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", f"{commit}:{path}"],
        capture_output=True,
        check=True,
        timeout=120,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    ).stdout


def describe_output(commit: str, path: str, kind: str) -> dict:
    payload = blob(commit, path)
    record = {
        "path": path,
        "blob_sha256": sha256_bytes(payload),
        "bytes": len(payload),
    }
    if kind == "csv":
        rows = read_csv_bytes(payload)
        record["data_rows"] = len(rows)
        record["columns"] = list(rows[0].keys()) if rows else []
    elif kind == "json":
        record["json_keys"] = sorted(json.loads(payload.decode("utf-8")))
    return record


def _canonical_ref(refs: list[str], preferred: str) -> str | None:
    if preferred in refs:
        return preferred
    return refs[0] if refs else None


def _ref_exists(ref: str) -> bool:
    return try_git("rev-parse", "--verify", "--quiet", ref)[0] == 0


def _inventory(commit: str, path: str) -> dict:
    """How many committed entries live at ``path`` in ``commit`` (0 = absent)."""
    listing = run_git("ls-tree", "-r", "--name-only", commit, "--", path)
    entries = [line for line in listing.splitlines() if line]
    return {"path": path, "entries": len(entries)}


def resolve_anchors(log: ProbeLog) -> list[dict]:
    resolved = []
    for spec in ANCHORS:
        resolve_cmd = f"git rev-parse '{spec['ref']}^{{commit}}'"
        code, output = try_git("rev-parse", f"{spec['ref']}^{{commit}}")
        if code != 0:
            raise SystemExit(
                f"anchor {spec['id']}: cannot resolve {spec['ref']!r}: {output}\n"
                "prerequisite: the anchor object must be present in this "
                "repository. A reduced clone can lack it; fetch the ref(s) "
                f"{[r for r in (spec['containment']['local_ref'], spec['containment']['remote_ref']) if r]} "
                "(README.md 'Prerequisites')."
            )
        commit = output.splitlines()[0].strip()
        log.add(resolve_cmd, 0, commit)
        object_type = run_git("cat-file", "-t", commit).strip()
        log.add(f"git cat-file -t {commit}", 0, object_type)
        metadata = run_git("log", "-1", "--format=%H%n%ad%n%s", "--date=iso-strict", commit)
        log.add(
            f"git log -1 --format=%H%n%ad%n%s --date=iso-strict {commit}",
            0,
            metadata,
        )
        refs = run_git(
            "for-each-ref", "--contains", commit, "--format=%(refname)"
        ).splitlines()
        local_branches = sorted(r for r in refs if r.startswith("refs/heads/"))
        remote_refs = sorted(r for r in refs if r.startswith("refs/remotes/"))
        log.add(
            f"git for-each-ref --contains {commit} --format=%(refname)",
            0,
            "\n".join(refs),
        )
        # The live ref list is environment-dependent (a clone has no
        # refs/heads/main and may not carry refs/remotes/origin/*), so it is
        # recorded in this log only. The stable document records the frozen
        # classification from the authoring checkout and the statement that
        # must hold whenever the named ref exists.
        live_local_ref = _canonical_ref(local_branches, "refs/heads/main")
        live_remote_ref = _canonical_ref(
            [r for r in remote_refs if not r.endswith("/HEAD")],
            "refs/remotes/origin/main",
        )
        recorded = spec["containment"]
        checks = []
        for key in ("local_ref", "remote_ref"):
            ref = recorded[key]
            if ref is None:
                continue
            if not _ref_exists(ref):
                checks.append(
                    f"{key}={ref}: absent in this checkout (documented fallback; "
                    "the live enumeration above is the authoring snapshot)"
                )
                continue
            code, output = try_git("merge-base", "--is-ancestor", commit, ref)
            if code == 1:
                # A clone re-creates refs from the source's local branches, so
                # a same-named ref can carry a different value here. The
                # classification is the authoring-checkout fact; record the
                # mismatch with its cause instead of reding the run.
                checks.append(
                    f"{key}={ref}: present at "
                    f"{run_git('rev-parse', ref).strip()} but does not contain "
                    f"{commit} (ref re-created by a clone or moved since the "
                    "record; the recorded classification stands)"
                )
                continue
            if code != 0:
                checks.append(
                    f"{key}={ref}: merge-base --is-ancestor failed "
                    f"(exit {code}): {output}"
                )
                continue
            checks.append(f"{key}={ref}: present and contains {commit}")
        if spec["tree"]:
            tree_dir = OUT / "trees" / spec["tree"]
            tree_dir.mkdir(parents=True, exist_ok=True)
            archive = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", commit],
                capture_output=True,
                check=True,
                timeout=120,
                env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            ).stdout
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(tree_dir, filter="data")
            log.add(
                f"git archive {commit} | tar -x -C <OUT>/trees/{spec['tree']}",
                0,
                f"materialised {len(archive)} tar bytes into "
                f"{tree_dir}",
                note="git worktree add is deliberately not used: it writes under .git/",
            )
        author_date, subject = (metadata.splitlines() + ["", "", ""])[1:3]
        resolved.append(
            {
                "id": spec["id"],
                "dataset": spec["dataset"],
                "kind": spec["kind"],
                "dataset_ref": spec["dataset_ref"],
                "ref": spec["ref"],
                "resolved_commit": commit,
                "object_type": object_type,
                "resolve_command": resolve_cmd,
                "object_command": f"git cat-file -e {commit}",
                "commit_metadata": {
                    "author_date": author_date,
                    "subject": subject,
                },
                "containment": {
                    "checked_with": (
                        "git for-each-ref --contains <sha> --format=%(refname)"
                    ),
                    "classification": recorded["classification"],
                    "remote_tracking_only": (
                        recorded["classification"] == "remote_tracking_only"
                    ),
                    "local_ref": recorded["local_ref"],
                    "remote_ref": recorded["remote_ref"],
                    "recorded_in": (
                        "the authoring checkout; the live per-ref enumeration is "
                        "environment-dependent and is recorded in live_refs_log"
                    ),
                    "live_refs_log": "attempt/01_anchor_resolution.log",
                    "reproduce_requires": [
                        ref
                        for ref in (recorded["local_ref"], recorded["remote_ref"])
                        if ref
                    ],
                },
                "tree_inventory": [
                    _inventory(commit, path) for path in spec.get("inventory", [])
                ],
                "network_loaders": (
                    loader_facts(commit, spec["loader_source"])
                    if spec.get("loader_source")
                    else None
                ),
                "produced": spec["produced"],
                "outputs_today": [
                    describe_output(commit, path, kind)
                    for path, kind in spec["outputs"]
                ],
                "note": spec["note"],
                "entry_point": spec["entry_point"],
                "tree": spec["tree"],
            }
        )
        log.add(
            "containment",
            0,
            "\n".join(
                [
                    f"recorded_classification={recorded['classification']}",
                    f"live_local_branch_contains={bool(local_branches)}",
                    f"live_canonical_local_ref={live_local_ref}",
                    f"live_canonical_remote_ref={live_remote_ref}",
                    f"live_local_branch_count={len(local_branches)}",
                    f"live_remote_ref_count={len(remote_refs)}",
                    *checks,
                ]
            ),
            note=(
                "the full ref lists above are an attempt snapshot, not part of "
                "the stable record: a clone has no refs/heads/main and need not "
                "carry origin/stocks_use_case, so anchors.json records the "
                "frozen classification and the refs that would reproduce it"
            ),
        )
    return resolved


def loader_facts(commit: str, path: str) -> dict:
    """Record the committed loader calls that make a historical tree networked."""
    payload = blob(commit, path)
    calls = []
    function = None
    for number, line in enumerate(payload.decode("utf-8").splitlines(), 1):
        match = re.match(r"def ([A-Za-z_][A-Za-z0-9_]*)", line)
        if match:
            function = match.group(1)
        if "kagglehub.dataset_download" in line:
            calls.append(
                {
                    "function": function,
                    "line": number,
                    "call": "kagglehub.dataset_download",
                }
            )
    return {
        "path": path,
        "blob_sha256": sha256_bytes(payload),
        "dataset_download_calls": calls,
        "requires_network_call": bool(calls),
    }


def data_manifest_facts(anchors: list[dict]) -> dict:
    """The tracked smart-home data manifest at HEAD and at the evidence commit.

    Object-based (``git cat-file blob <commit>:<path>``), so this record is
    identical in any checkout that has the two commits. The payloads are not
    in git; that machine-local observation is recorded in
    ``attempt/13_local_data_availability.log`` only.
    """
    relpath = "fixed_case_studies/smart_home/data_sha256.json"
    evidence = next(a for a in anchors if a["id"] == "smart_home-evidence-d7937e1")
    facts = {}
    for key, ref, commit in (
        ("head", "HEAD", run_git("rev-parse", "HEAD").strip()),
        ("evidence", evidence["resolved_commit"], evidence["resolved_commit"]),
    ):
        payload = blob(commit, relpath)
        document = json.loads(payload.decode("utf-8"))
        # The head entry names the ref, not the commit: the content sha is the
        # stable identity of the file, so this record does not change with an
        # unrelated commit (which would make every run re-derive the bundle).
        facts[key] = {
            "ref": ref,
            "blob_sha256": sha256_bytes(payload),
            "file_sha256": dict(sorted(document["files"].items())),
        }
    return {
        "path": relpath,
        "head": facts["head"],
        "evidence": {**facts["evidence"], "commit": evidence["resolved_commit"]},
        "identical_file_shas": (
            facts["head"]["file_sha256"] == facts["evidence"]["file_sha256"]
        ),
        "payloads_in_git": False,
        "note": (
            "the derived payloads are not committed; the manifest is the only "
            "committed record of their hashes, and it is byte-identical at HEAD "
            "and at the evidence commit only if identical_file_shas is true"
        ),
    }


# ---------------------------------------------------------------------------
# Current artifacts
# ---------------------------------------------------------------------------


def parse_progress(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    generated = re.search(r"^- generated: `([^`]+)`", text, re.MULTILINE)
    commit = re.search(r"^- commit: `([0-9a-f]{40})`", text, re.MULTILINE)
    generator = re.search(r"Generated by `([^`]+)`", text)
    return {
        "generated_at": generated.group(1) if generated else None,
        "generated_by": generator.group(1) if generator else None,
        "run_commit": commit.group(1) if commit else None,
    }


def collect_current_artifacts() -> dict:
    facts = {}
    for artifact_id, relpath, kind in CURRENT_ARTIFACTS:
        path = REPO_ROOT / relpath
        entry = {
            "path": relpath,
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        if kind == "manifest_sha256":
            manifest = json.loads(path.read_text(encoding="utf-8"))
            entry["schema"] = manifest.get("schema")
            entry["code_head_sha"] = manifest.get("code_head_sha")
            if artifact_id == "confirmation_bundle":
                entry["run_commit_sha"] = manifest["git"]["run_commit_sha"]
                entry["cells_found"] = manifest["census"]["cells_found"]
                entry["cells_expected"] = manifest["census"]["cells_expected"]
                entry["units_per_config"] = manifest["census"]["units_per_config"]
                entry["progress_md_binding"] = manifest["progress_md"]
            if artifact_id == "prior_selection_bundle":
                entry["run_commit"] = manifest.get("run_commit")
                entry["generated_at"] = manifest.get("generated_at")
        if artifact_id == "progress_md":
            entry.update(parse_progress(path))
        if artifact_id == "frozen_environment":
            manifest = json.loads(path.read_text(encoding="utf-8"))
            entry["python_version"] = manifest["python"]["version"]
            entry["distributions"] = {
                key: manifest["distributions"][key]["installed"]
                for key in ("pymc", "pymc-extras")
            }
            entry["blackjax"] = manifest["blackjax"]
        facts[artifact_id] = entry
    return facts


CURRENT_SHA: dict = {}


# ---------------------------------------------------------------------------
# Environment / install / import probes
# ---------------------------------------------------------------------------


def frozen_facts() -> dict:
    env_path = REPO_ROOT / "fixed_case_studies/jss_paper/environment.json"
    environment = json.loads(env_path.read_text(encoding="utf-8"))
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {
        "environment_json": {
            "sha256": sha256_file(env_path),
            "python_version": environment["python"]["version"],
            "distributions": environment["distributions"],
            "blackjax": environment["blackjax"],
        },
        "pyproject": {
            "sha256": sha256_file(REPO_ROOT / "pyproject.toml"),
            "requires_python": pyproject["project"]["requires-python"],
            "dependencies": pyproject["project"]["dependencies"],
        },
        "uv_lock_sha256": sha256_file(REPO_ROOT / "uv.lock"),
        "python": sys.version.split()[0],
        "uv": run_command(["uv", "--version"], cwd=REPO_ROOT, timeout=60)[1].strip(),
    }


def probe_frozen_environment(log: ProbeLog, frozen: dict) -> None:
    log.add(
        "python -VV (the interpreter running this harness)",
        0,
        sys.version,
    )
    log.add("uv --version", 0, frozen["uv"])
    log.add(
        "sha256sum uv.lock fixed_case_studies/jss_paper/environment.json "
        "pyproject.toml",
        0,
        f"{frozen['uv_lock_sha256']}  uv.lock\n"
        f"{frozen['environment_json']['sha256']}  "
        "fixed_case_studies/jss_paper/environment.json\n"
        f"{frozen['pyproject']['sha256']}  pyproject.toml",
    )
    log.add(
        "python -c importlib.metadata.version(<distribution>)",
        0,
        "\n".join(
            f"{name}: installed={_installed_version(name)!r} "
            f"lock={frozen['environment_json']['distributions'].get(name, {}).get('lock')!r}"
            for name in ("pymc", "pytensor", "arviz", "numpy", "pandas", "pymc-extras")
        )
        + f"\nblackjax: installed={bool(importlib.util.find_spec('blackjax'))!r} "
        f"in_lock={frozen['environment_json']['blackjax']['in_lock']!r} "
        f"lock_version={frozen['environment_json']['blackjax']['lock_version']!r}",
    )
    log.add(
        "python -c tomllib.load(pyproject.toml) [frozen head]",
        0,
        f"requires-python = {frozen['pyproject']['requires_python']!r}\n"
        + "\n".join(f"dependency = {dep!r}" for dep in frozen["pyproject"]["dependencies"]),
    )


def _installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def historical_pyproject(tree: Path) -> dict:
    payload = tomllib.loads((tree / "pyproject.toml").read_text(encoding="utf-8"))
    project = payload["project"]
    return {
        "name": project["name"],
        "version": project["version"],
        "requires_python": project["requires-python"],
        "dependencies": list(project["dependencies"]),
    }


def probe_tree_environment(
    log: ProbeLog, tree: Path, frozen: dict, label: str
) -> dict:
    meta = historical_pyproject(tree)
    log.add(
        f"python -c tomllib.load({label}/pyproject.toml)",
        0,
        f"name = {meta['name']!r}\n"
        f"version = {meta['version']!r}\n"
        f"requires-python = {meta['requires_python']!r}\n"
        + "\n".join(f"dependency = {dep!r}" for dep in meta["dependencies"]),
    )
    log.add(
        "compare the historical requires-python with the frozen interpreter",
        0,
        f"historical requires-python = {meta['requires_python']!r}\n"
        f"frozen environment.json python = "
        f"{frozen['environment_json']['python_version']!r}\n"
        f"harness interpreter = {frozen['python']!r}\n"
        "frozen interpreter satisfies the historical requirement: "
        f"{_satisfies(frozen['environment_json']['python_version'], meta['requires_python'])}",
    )
    log.add(
        "compare the historical dependency pins with the frozen distributions",
        0,
        "\n".join(_pin_comparison(meta["dependencies"], frozen)),
    )
    return meta


def _satisfies(version: str, spec: str) -> bool:
    """Check a ``>=3.12,<3.14``-style spec against a three-part version."""
    parts = tuple(int(p) for p in re.findall(r"\d+", version)[:3])
    for clause in spec.split(","):
        clause = clause.strip()
        if not clause:
            continue
        match = re.match(r"(>=|<=|==|>|<)\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", clause)
        if not match:
            return False
        op = match.group(1)
        bound = tuple(int(p) for p in match.groups()[1:] if p is not None)
        bound = bound + (0,) * (3 - len(bound))
        if op == ">=" and not parts >= bound:
            return False
        if op == "<=" and not parts <= bound:
            return False
        if op == ">" and not parts > bound:
            return False
        if op == "<" and not parts < bound:
            return False
        if op == "==" and parts != bound:
            return False
    return True


def _pin_comparison(dependencies: list[str], frozen: dict) -> list[str]:
    lines = []
    for dep in dependencies:
        match = re.match(r"([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?\s*(.*)", dep)
        if not match:
            lines.append(f"{dep}: not parsed; no frozen counterpart checked")
            continue
        name, spec = match.groups()
        spec = spec.strip()
        if not spec:
            lines.append(f"{name}: unpinned; no frozen counterpart checked")
            continue
        frozen_entry = frozen["environment_json"]["distributions"].get(name)
        installed = (
            frozen_entry.get("installed") if frozen_entry else _installed_version(name)
        )
        satisfied = _spec_satisfied(installed, spec)
        lines.append(
            f"{name}: historical spec {spec!r}; frozen installed {installed!r}; "
            f"satisfied={satisfied}"
        )
    return lines


def _version_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", value))


def _spec_clause(installed: tuple[int, ...], clause: str) -> bool:
    match = re.match(r"(==|~=|>=|<=|>|<)\s*(\d+(?:\.\d+)*)", clause.strip())
    if not match:
        raise SystemExit(f"unparsed version clause: {clause!r}")
    operator, pin = match.groups()
    given = _version_tuple(pin)
    want = given
    width = max(len(installed), len(want), 2)
    have = installed + (0,) * (width - len(installed))
    want = want + (0,) * (width - len(want))
    if operator == "==":
        return have == want
    if operator == ">=":
        return have >= want
    if operator == "<=":
        return have <= want
    if operator == ">":
        return have > want
    if operator == "<":
        return have < want
    # PEP 440 compatible release: ~=X.Y means >=X.Y, ==X.* ; ~=X.Y.Z means
    # >=X.Y.Z, ==X.Y.* -- increment the second-to-last given component.
    if have < want:
        return False
    prefix = given[:-1]
    upper = prefix[:-1] + (prefix[-1] + 1,)
    upper = upper + (0,) * (width - len(upper))
    return have < upper


def _spec_satisfied(installed: str | None, spec: str) -> bool:
    if installed is None:
        return False
    have = _version_tuple(installed)
    clauses = [clause for clause in spec.split(",") if clause.strip()]
    return all(_spec_clause(have, clause) for clause in clauses)


def probe_install(log: ProbeLog, tree: Path, venv: Path) -> None:
    log.add(
        f"uv venv --offline {venv}",
        *run_command(["uv", "venv", "--offline", str(venv)], cwd=REPO_ROOT, timeout=300),
    )
    python = venv / "bin" / "python"
    log.add(
        f"uv pip install --offline --no-index --python {python} {tree}",
        *run_command(
            [
                "uv",
                "pip",
                "install",
                "--offline",
                "--no-index",
                "--python",
                str(python),
                str(tree),
            ],
            cwd=REPO_ROOT,
            timeout=300,
        ),
    )
    log.add(
        f"uv pip install --offline --no-index --no-deps --python {python} {tree}",
        *run_command(
            [
                "uv",
                "pip",
                "install",
                "--offline",
                "--no-index",
                "--no-deps",
                "--python",
                str(python),
                str(tree),
            ],
            cwd=REPO_ROOT,
            timeout=300,
        ),
        note="--no-deps isolates the build-system resolution from the runtime pins",
    )


IMPORT_PROBE = """\
import vangja
from vangja import FlatTrend, FourierSeasonality, UniformConstant
from vangja.datasets import load_kaggle_temperature, load_smart_home_readings
from vangja.utils import metrics

print("vendored module:", vangja.__file__)
print("imported: FlatTrend, FourierSeasonality, UniformConstant")
print("imported: load_kaggle_temperature, load_smart_home_readings, metrics")
print("python:", __import__("sys").version.split()[0])
"""


def probe_import(log: ProbeLog, tree: Path) -> None:
    log.add(
        f"PYTHONPATH={tree / 'src'} python -c '<import the historical public API>'",
        *run_command(
            [sys.executable, "-c", IMPORT_PROBE],
            cwd=tree,
            env={"PYTHONPATH": str(tree / "src")},
            timeout=180,
        ),
        note="no model is constructed and no fit is attempted",
    )


def probe_entry_point(log: ProbeLog, tree: Path, entry: str, timeout: int) -> None:
    script = tree / entry
    log.add(
        f"PYTHONPATH={tree / 'src'} python {entry} (cwd={tree}, timeout={timeout}s)",
        *run_command(
            [sys.executable, str(script)],
            cwd=tree,
            env={"PYTHONPATH": str(tree / "src")},
            timeout=timeout,
        ),
        note=(
            "the historical entry point is timeboxed; it must die at data access "
            "long before any model is fitted, and it is killed otherwise"
        ),
    )


# ---------------------------------------------------------------------------
# Local data availability (machine-local, recorded in a log only)
# ---------------------------------------------------------------------------


def probe_local_data(log: ProbeLog, anchors: list[dict]) -> None:
    head_manifest_path = REPO_ROOT / "fixed_case_studies/smart_home/data_sha256.json"
    head_manifest = json.loads(head_manifest_path.read_text(encoding="utf-8"))
    evidence = next(a for a in anchors if a["id"] == "smart_home-evidence-d7937e1")
    commit = evidence["resolved_commit"]
    committed = json.loads(blob(commit, "fixed_case_studies/smart_home/data_sha256.json"))
    other_roots = [root for root in repo_roots() if root != REPO_ROOT.resolve()]
    lines = []
    for name, recorded in sorted(head_manifest["files"].items()):
        local = REPO_ROOT / "fixed_case_studies/smart_home/data" / name
        present = local.exists()
        local_sha = sha256_file(local) if present else None
        elsewhere = []
        for root in other_roots:
            candidate = root / "fixed_case_studies/smart_home/data" / name
            if candidate.exists():
                elsewhere.append(
                    f"{candidate} sha256={sha256_file(candidate)} "
                    f"matches={(sha256_file(candidate) == recorded)}"
                )
        lines.append(
            f"{name}: head_manifest_sha256={recorded} "
            f"d7937e1_manifest_sha256={committed['files'].get(name)} "
            f"local_present={present} local_sha256={local_sha} "
            f"local_matches={(local_sha == recorded) if present else 'not checked'} "
            f"other_worktree={elsewhere or 'none'}"
        )
    log.add(
        "compare fixed_case_studies/smart_home/data_sha256.json at HEAD and at "
        "d7937e1 with the machine-local data/ directory",
        0,
        "\n".join(lines),
        note=(
            "the payloads are not in git; this check is machine-local and is "
            "recorded in the log only, never in the stable outputs"
        ),
    )


# ---------------------------------------------------------------------------
# Comparison with the current metric / configuration
# ---------------------------------------------------------------------------


def load_current_config():
    path = REPO_ROOT / "fixed_case_studies/smart_home/config.py"
    spec = importlib.util.spec_from_file_location("_t028_smart_home_config", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def current_runner_scaler() -> dict:
    path = REPO_ROOT / "fixed_case_studies/smart_home/runner.py"
    text = path.read_text(encoding="utf-8")
    matches = list(re.finditer(r'scaler="([A-Za-z0-9_]+)"', text))
    values = {m.group(1) for m in matches}
    if len(values) != 1:
        raise SystemExit(f"expected one scaler literal in {path}, found {values}")
    match = matches[0]
    line = text[: match.start()].count("\n") + 1
    return {
        "value": match.group(1),
        "path": "fixed_case_studies/smart_home/runner.py",
        "line": line,
        "sha256": sha256_file(path),
    }


def _as_float(value: str) -> float:
    return float(value)


def comparison_rows(anchors: list[dict]) -> tuple[list[dict], dict]:
    metrics_anchor = next(a for a in anchors if a["id"] == "smart_home-main")
    commit = metrics_anchor["resolved_commit"]
    metrics_path = "case_studies/smart_home/metrics.csv"
    classical_path = "case_studies/smart_home/results_classical/classical_summary.csv"
    classical_definition_path = "case_studies/smart_home/run_classical_baselines.py"
    utils_path = "src/vangja/utils.py"
    metrics_bytes = blob(commit, metrics_path)
    classical_bytes = blob(commit, classical_path)
    metrics_rows = read_csv_bytes(metrics_bytes)
    classical_rows = read_csv_bytes(classical_bytes)
    metrics_sha = sha256_bytes(metrics_bytes)
    classical_sha = sha256_bytes(classical_bytes)
    classical_definition_sha = sha256_bytes(blob(commit, classical_definition_path))
    utils_sha = sha256_bytes(blob(commit, utils_path))

    module = load_current_config()
    config = module.CONFIGS["main"]
    scaler = current_runner_scaler()
    current_sha = {
        "src/vangja/utils.py": sha256_file(REPO_ROOT / "src/vangja/utils.py"),
        "fixed_case_studies/common.py": sha256_file(
            REPO_ROOT / "fixed_case_studies/common.py"
        ),
    }
    current_artifacts = ";".join(f"{p}={s}" for p, s in current_sha.items())
    current_definition = (
        "median Relative MAE vs persistence across target x origin units: "
        "MAE(model)/MAE(persistence) per unit, units with persistence MAE below "
        "REL_MAE_EPSILON=1e-3 excluded; smart-home development aggregate in "
        "PROGRESS.md (file sha256 recorded in anchors.json)"
    )

    historical_definition = (
        "per-series sklearn errors over the historical test window on the frame "
        "the historical runner scores (its own case-study metric call); "
        "whether that frame was scaled is NOT re-checked here and is left "
        "open, which is one more reason no value is compared: "
        "mse=mean_squared_error, rmse=root_mean_squared_error, "
        "mae=mean_absolute_error, mape=mean_absolute_percentage_error "
        f"({utils_path} at {commit}, blob sha256 {utils_sha})"
    )
    hist_record = "all series x all rows"
    mape_values = sorted(_as_float(row["mape"]) for row in metrics_rows)
    mape_stats = {
        "min": mape_values[0],
        "median": statistics.median(mape_values),
        "max": mape_values[-1],
    }

    rows = []
    for metric in ("mse", "rmse", "mae", "mape"):
        rows.append(
            {
                "id": f"C-{metric}-metrics",
                "kind": "metric_definition",
                "source_commit": commit,
                "source_path": metrics_path,
                "source_sha256": metrics_sha,
                "definition_source_path": utils_path,
                "definition_source_sha256": utils_sha,
                "historical_record": f"column {metric!r} ({hist_record})",
                "historical_definition": historical_definition,
                "current_definition": current_definition,
                "current_artifacts": current_artifacts,
                "verdict": "definitional_mismatch",
                "configuration_difference": "",
                "note": (
                    "MAPE is scale-free, but a per-observation "
                    "|error|/|y_true| is undefined or degenerate near zero: the "
                    "historical mape column itself runs from "
                    f"{mape_stats['min']:.3f} to {mape_stats['max']:.3f} "
                    f"(median {mape_stats['median']:.3f}) over the "
                    f"{len(metrics_rows)} rows, and the aggregation and unit "
                    "sets differ; no delta is computed"
                    if metric == "mape"
                    else (
                        "a per-series error on a different scoring frame "
                        "cannot be mapped to a ratio against persistence; no "
                        "delta is computed"
                    )
                ),
            }
        )
    for metric in ("rmse", "mae", "mape"):
        rows.append(
            {
                "id": f"C-{metric}-classical",
                "kind": "metric_definition",
                "source_commit": commit,
                "source_path": classical_path,
                "source_sha256": classical_sha,
                "definition_source_path": classical_definition_path,
                "definition_source_sha256": classical_definition_sha,
                "historical_record": f"column {metric!r} ({len(classical_rows)} models)",
                "historical_definition": (
                    "classical baseline errors on the same test window, "
                    f"computed by {classical_definition_path} at {commit} "
                    f"(blob sha256 {classical_definition_sha}); the definition "
                    "is the historical case-study metric set, not relative "
                    "MAE vs persistence"
                ),
                "current_definition": current_definition,
                "current_artifacts": current_artifacts,
                "verdict": "definitional_mismatch",
                "configuration_difference": "",
                "note": (
                    "the current study has its own classical baselines with "
                    "relative-MAE rows; these historical numbers are not them. "
                    "This table does contain persistence-type baselines "
                    "(seasonal naive and rolling/global means), so a "
                    "model-to-naive ratio is constructible within it; none is "
                    "computed here, and it would be 4 appliance series (no "
                    "Boston context as a target), one split from 2016-04-01 "
                    "to the 2016-12-16 data end (it forecasts the whole test "
                    "window, horizon = len(test_y); the 365-day request and "
                    "its truncation belong to the sweep runner, "
                    "case_studies/smart_home/run.py:191, not to this table), "
                    "no epsilon-based unit exclusion, and the "
                    "committed classical_summary.csv is a per-model mean "
                    "rather than a per-unit median, so it must not be paired "
                    "with PROGRESS.md or the frozen study"
                ),
            }
        )

    rows.append(
        {
            "id": "C-evaluation-stratum",
            "kind": "evaluation_stratum",
            "source_commit": commit,
            "source_path": metrics_path,
            "source_sha256": metrics_sha,
            "definition_source_path": "case_studies/smart_home/run.py",
            "definition_source_sha256": sha256_bytes(
                blob(commit, "case_studies/smart_home/run.py")
            ),
            "historical_record": (
                "5 series per cell: 4 appliances plus the Boston temperature "
                "context as a target; start_date in {2013-01-01, 2014-01-01, "
                "2015-01-01} is the temperature-context start; one split "
                "(train < 2016-04-01) scored on the test dates from "
                "2016-04-01 to the 2016-12-16 data end (the requested "
                "predict(horizon=365) is truncated to the available dates)"
            ),
            "historical_definition": (
                "the historical sweep evaluates the context series as if it "
                "were a target and labels each row by the context start"
            ),
            "current_definition": (
                "4 appliance targets (SMART_HOME_COLUMNS); the Boston context is "
                "never a target; 2016 splits: one primary train/test at "
                "2016-04-01 (260 days to DATA_END) plus two ROLLING_ORIGINS"
            ),
            "current_artifacts": (
                f"fixed_case_studies/smart_home/config.py="
                f"{sha256_file(REPO_ROOT / 'fixed_case_studies/smart_home/config.py')}"
            ),
            "verdict": "not_comparable",
            "configuration_difference": (
                "series set and split structure differ: 5 series incl. the "
                "Boston context as a target and one split vs 4 appliance "
                "targets with one primary split plus two rolling origins; the "
                "historical origin label is the temperature-context start, not "
                "the test origin"
            ),
            "note": (
                "no historical row is a unit of the frozen study; this row "
                "records the stratum difference only"
            ),
        }
    )

    # Nearest historical row for the frozen main configuration.
    filters = {
        "tune_method": str(config.tune_method),
        "tune_loss_factor": str(int(config.loss_factor)),
        "shrinkage_strength": str(int(config.shrinkage)),
        "uniform_constant": str(bool(config.uniform_constant)),
        "hierarchical": str(config.yearly_pool),
        "intercept_sd": str(float(config.intercept_sd)),
        "scaler": scaler["value"],
    }
    grid_beta = sorted({_as_float(r["beta_sd"]) for r in metrics_rows})
    nearest_beta = min(grid_beta, key=lambda v: (abs(v - config.beta_sd), v))
    matched = [
        row
        for row in metrics_rows
        if all(_field_matches(row, key, value) for key, value in filters.items())
        and abs(_as_float(row["beta_sd"]) - nearest_beta) < 1e-12
    ]
    if not matched:
        raise SystemExit("no historical row satisfies the current config filters")
    representatives = [
        row
        for row in matched
        if row["start_date"] == module.TEMP_START
        and row["timeseries"] == module.SMART_HOME_COLUMNS[0]
    ]
    if not representatives:
        raise SystemExit("no representative historical row for the current config")
    nearest = min(representatives, key=lambda r: r["timeseries"])
    rows.append(
        {
            "id": "C-nearest-hyperparameter-row",
            "kind": "hyperparameter_match",
            "source_commit": commit,
            "source_path": metrics_path,
            "source_sha256": metrics_sha,
            "definition_source_path": utils_path,
            "definition_source_sha256": utils_sha,
            "historical_record": (
                f"{len(matched)} rows match the frozen main configuration "
                f"fields ({', '.join(sorted(filters))}) at the nearest "
                f"beta_sd {nearest_beta:g}; representative row: "
                f"start_date={nearest['start_date']!r}, "
                f"timeseries={nearest['timeseries']!r}, "
                f"scaler={nearest['scaler']!r}"
            ),
            "historical_definition": historical_definition,
            "current_definition": current_definition,
            "current_artifacts": (
                f"fixed_case_studies/smart_home/config.py="
                f"{sha256_file(REPO_ROOT / 'fixed_case_studies/smart_home/config.py')}"
                f";fixed_case_studies/smart_home/runner.py="
                f"{scaler['sha256']}"
            ),
            "verdict": "not_comparable",
            "configuration_difference": (
                f"target beta_sd {nearest_beta:g} (historical grid nearest) "
                f"vs {config.beta_sd:g} (frozen main); the historical runner's "
                "target weekly series_order is 3 vs 2, and its context "
                "beta_sd is 1.5 vs 1.0"
            ),
            "note": (
                "retrospective match only: the compared field is the target "
                "seasonality prior. The frozen beta_sd is not a grid "
                f"point of the historical sweep (beta_sd in "
                f"{{{', '.join(f'{v:g}' for v in grid_beta)}}}), so the match "
                "cannot be tuning evidence or a selection input. The "
                "historical runner hard-codes the target weekly "
                "FourierSeasonality(period=7, series_order=3) and a context "
                "FourierSeasonality(period=365.25, series_order=5, "
                "beta_sd=1.5) at case_studies/smart_home/run.py:66,171-172, "
                "while the frozen runner uses weekly_order=2 and a context "
                "beta_sd=1.0 at fixed_case_studies/smart_home/runner.py:33, "
                "so the row is nearest on the compared field, not a "
                "full-configuration match. The row stores rmse/mae/mape, not "
                "relative MAE (see C-mse-metrics, C-rmse-metrics, "
                "C-mae-metrics, C-mape-metrics); no value comparison is made"
            ),
        }
    )

    summary = {
        "metrics_rows": len(metrics_rows),
        "metrics_series": sorted({r["timeseries"] for r in metrics_rows}),
        "metrics_start_dates": sorted({r["start_date"] for r in metrics_rows}),
        "metrics_columns": list(metrics_rows[0].keys()),
        "classical_rows": len(classical_rows),
        "classical_columns": list(classical_rows[0].keys()),
        "filters": filters,
        "mape_stats": mape_stats,
        "nearest_beta_sd": nearest_beta,
        "matched_rows": len(matched),
        "representative": {
            "start_date": nearest["start_date"],
            "timeseries": nearest["timeseries"],
            "scaler": nearest["scaler"],
    },
        "verdict_counts": {
            verdict: sum(1 for row in rows if row["verdict"] == verdict)
            for verdict in VERDICTS
        },
        "current_runner_scaler": scaler,
        "current_config_fields": {
            "tune_method": config.tune_method,
            "loss_factor": config.loss_factor,
            "yearly_pool": config.yearly_pool,
            "weekly_pool": config.weekly_pool,
            "shrinkage": config.shrinkage,
            "uniform_constant": config.uniform_constant,
            "intercept_sd": config.intercept_sd,
            "beta_sd": config.beta_sd,
        },
        "temp_start": module.TEMP_START,
        "smart_home_columns": list(module.SMART_HOME_COLUMNS),
    }
    return rows, summary


def _field_matches(row: dict, key: str, expected: str) -> bool:
    value = row.get(key)
    if value is None:
        return False
    if key in {"intercept_sd", "beta_sd"}:
        return abs(_as_float(value) - _as_float(expected)) < 1e-12
    return value.strip() == expected


# ---------------------------------------------------------------------------
# Discrepancies
# ---------------------------------------------------------------------------


def discrepancy_rows(anchors: list[dict], log_paths: dict):
    logs = {
        "install_main": log_paths["install_smart-home-main-8028c51"],
        "env_main": log_paths["env_smart-home-main-8028c51"],
        "entry_main": log_paths["entrypoint_smart-home-main-8028c51"],
        "entry_stocks": log_paths["entrypoint_stocks-74962f7"],
        "data": log_paths["local_data_availability"],
    }
    rows = [
        {
            "id": "D01",
            "anchor_id": "smart_home-main",
            "dataset": "smart_home",
            "category": "environment",
            "expected": "the historical package installs into the frozen environment",
            "observed": (
                "pyproject.toml at 8028c51 declares requires-python "
                "'>=3.12,<3.14'; fixed_case_studies/jss_paper/environment.json "
                "records CPython 3.14.7, which the requirement excludes. "
                "uv venv --offline succeeds; both offline install attempts fail "
                "(runtime pins unresolvable, then build-system setuptools "
                "unavailable)"
            ),
            "evidence_path": logs["install_main"],
            "consequence": (
                "no historical model can be fitted inside the frozen environment; "
                "a separate interpreter below 3.14 would be required"
            ),
        },
        {
            "id": "D02",
            "anchor_id": "smart_home-main",
            "dataset": "smart_home",
            "category": "dependency",
            "expected": "pymc-extras 0.7.0 (historical pin) is available",
            "observed": (
                "historical pin pymc-extras==0.7.0; the frozen environment "
                "installs pymc-extras 0.17.0 (environment.json sha256 recorded in "
                "anchors.json) and the offline index serves no package at all: "
                "'Because pymc-extras was not found in the provided package "
                "locations and vangja==0.2.4 depends on pymc-extras==0.7.0 ... "
                "your requirements are unsatisfiable'"
            ),
            "evidence_path": logs["install_main"],
            "consequence": (
                "the historical dependency set cannot be reconstructed offline; "
                "the old and current pymc-extras APIs are not interchangeable"
            ),
        },
        {
            "id": "D03",
            "anchor_id": "smart_home-main",
            "dataset": "smart_home",
            "category": "dependency",
            "expected": "blackjax 1.3 (historical pin) is available",
            "observed": (
                "historical pin blackjax==1.3; the frozen environment records "
                "blackjax installed=false and in_lock=false, and the current "
                "package rejects nuts_sampler='blackjax' (AGENTS.md 'Vangja/PyMC "
                "gotchas')"
            ),
            "evidence_path": logs["env_main"],
            "consequence": (
                "the historical NUTS backend cannot be reconstructed; the frozen "
                "study uses nutpie on CPU"
            ),
        },
        {
            "id": "D04",
            "anchor_id": "smart_home-main",
            "dataset": "smart_home",
            "category": "data",
            "expected": "the historical entry point can load data offline",
            "observed": (
                "the H1 loaders make an unconditional network call: "
                "src/vangja/datasets/loaders.py at 8028c51 calls "
                "kagglehub.dataset_download in load_kaggle_temperature and "
                "load_smart_home_readings (anchors.json network_loaders, with the "
                "blob sha256), and no offline path was found (the warm kagglehub "
                "cache still hit the version API). The timeboxed entry-point "
                "probe dies before any model is built; the transcript attempt/05 "
                "records the authoring environment's "
                "requests.exceptions.ProxyError on api.kaggle.com, and its exact "
                "failure depends on which extras the interpreter has installed"
            ),
            "evidence_path": "anchors.json",
            "consequence": (
                "no historical cell can be recomputed offline through the "
                "historical loaders; no data was fetched"
            ),
        },
        {
            "id": "D05",
            "anchor_id": "stocks-stocks_use_case",
            "dataset": "stocks",
            "category": "api",
            "expected": "the smart-home entry point path is stable across the snapshots",
            "observed": (
                "the H1 smart-home entry point is run.py; H2 renames it (git "
                "diff R098) to run_vangja.py and adds the stocks runners. "
                "anchors.json tree_inventory records run.py 1 entry at H1 and 0 "
                "at H2, and run_vangja.py 0 at H1 and 1 at H2; the H2 "
                "entry-point transcript (attempt/09) again dies before any model "
                "is built"
            ),
            "evidence_path": "anchors.json",
            "consequence": (
                "a reproduction command must name the entry point per snapshot; "
                "the scripts are not drop-in interchangeable"
            ),
        },
        {
            "id": "D06",
            "anchor_id": "smart_home-main",
            "dataset": "smart_home",
            "category": "metric",
            "expected": "the historical numbers share the current primary metric",
            "observed": (
                "historical columns mse, rmse, mae, mape are per-series sklearn "
                "errors (src/vangja/utils.py at 8028c51); the current primary "
                "metric is Relative MAE vs persistence, a ratio aggregated by "
                "median across target x origin units with REL_MAE_EPSILON=1e-3"
            ),
            "evidence_path": "comparison.csv",
            "consequence": (
                "no delta, ratio, ranking or 'improvement' between the two "
                "definitions can be computed from these artifacts (a "
                "cross-definition delta would need ONE metric applied to both "
                "models on the same unit set, which this task does not do); "
                "historical values are frozen quotes only"
            ),
        },
        {
            "id": "D07",
            "anchor_id": "smart_home-main",
            "dataset": "smart_home",
            "category": "data",
            "expected": "the historical units match the frozen smart-home units",
            "observed": (
                "historical rows cover 5 series including the Boston temperature "
                "context as a target, labelled by the 2013/2014/2015 context "
                "start, with one split scored on the 2016-04-01..2016-12-16 test "
                "dates (the requested 365-day horizon is truncated at the data "
                "end); the frozen study has 4 appliance targets, never the "
                "Boston context as a target, one primary split at 2016-04-01 "
                "plus two 2016 rolling origins"
            ),
            "evidence_path": "comparison.csv",
            "consequence": (
                "even under a common metric the units differ; no historical row "
                "is a frozen-study unit"
            ),
        },
        {
            "id": "D08",
            "anchor_id": "stocks-stocks_use_case",
            "dataset": "stocks",
            "category": "branch",
            "expected": "every anchor is reachable from a local branch",
            "observed": (
                "in the authoring checkout 74962f7 is contained only by "
                "refs/remotes/origin/stocks_use_case and d7937e1 only by "
                "refs/remotes/origin/update_pymc; 8028c51 is contained by local "
                "refs/heads/main. The live enumeration is "
                "attempt/01_anchor_resolution.log; anchors.json records the "
                "frozen classification and the refs that reproduce it"
            ),
            "evidence_path": "anchors.json",
            "consequence": (
                "a clone has no refs/heads/main and need not carry "
                "origin/stocks_use_case, so the live containment is not "
                "re-derivable in every checkout; the anchor objects and commit "
                "ids are, and the recorded classification is the "
                "authoring-checkout fact"
            ),
        },
        {
            "id": "D09",
            "anchor_id": "release-0.2.4",
            "dataset": "release",
            "category": "release-artifact",
            "expected": "the released 0.2.4 artifact is identifiable offline",
            "observed": (
                "tag 0.2.4 resolves to ae25832 (a source tree); the sdist/wheel "
                "published on PyPI is a separate build that is not in git and was "
                "not fetched. Human verification command: python -m pip download "
                "--no-deps --no-binary :all: vangja==0.2.4 -d <DIR>, then compare "
                "its sha256 with urls[].digests.sha256 from "
                "https://pypi.org/pypi/vangja/0.2.4/json (network required)"
            ),
            "evidence_path": "anchors.json",
            "consequence": (
                "PyPI provenance is recorded as unverifiable offline; do not claim "
                "the published artifact matches the tag"
            ),
        },
        {
            "id": "D10",
            "anchor_id": "smart_home-evidence-d7937e1",
            "dataset": "smart_home",
            "category": "data",
            "expected": "the historical selection evidence and stocks results are in git",
            "observed": (
                "the d7937e1 tree contains no results_hyperparams entry and the "
                "74962f7 tree contains no stocks results entry (anchors.json "
                "tree_inventory records 0 entries for both); only scripts and "
                "the tracked data_sha256.json are committed. The tracked data "
                "manifest at HEAD and at d7937e1 record identical sha256 values "
                "for the three derived data files (anchors.json data_manifest), "
                "whose payloads are not in git"
            ),
            "evidence_path": "anchors.json",
            "consequence": (
                "the historical numbers cannot be recomputed from committed "
                "payloads; only the committed smart-home CSVs are quotable"
            ),
        },
    ]
    for row in rows:
        if row["category"] not in DISCREPANCY_CATEGORIES:
            raise SystemExit(f"bad discrepancy category: {row}")
    return rows


def attach_evidence_shas(rows: list[dict], out_dir: Path) -> None:
    for row in rows:
        path = out_dir / row["evidence_path"]
        row["evidence_sha256"] = sha256_file(path)


# ---------------------------------------------------------------------------
# Anchors document
# ---------------------------------------------------------------------------


def build_anchors_document(anchors: list[dict], current: dict, data_manifest: dict) -> dict:
    return {
        "schema": "vangja-historical-anchors/1",
        "task_id": "T-028",
        "plan_item": "P0-1",
        "note": (
            "Machine-readable anchor set rendered by PROVENANCE.md. Every "
            "resolved_commit is reproduced by 'git rev-parse <ref>^{commit}' and "
            "checked with 'git cat-file -e' by tests/test_historical_provenance.py; "
            "no commit id in this file was copied by hand. The containment "
            "classification is the authoring-checkout fact; the live per-ref "
            "enumeration is environment-dependent and is recorded in "
            "attempt/01_anchor_resolution.log only."
        ),
        "anchors": anchors,
        "data_manifest": data_manifest,
        "current_artifacts": current,
        "non_claims": list(NON_CLAIMS),
    }


# ---------------------------------------------------------------------------
# Derivation driver
# ---------------------------------------------------------------------------


def derive(out_dir: Path) -> dict:
    out_dir = out_dir.resolve()
    logs_dir = out_dir / LOG_SUBDIR
    logs_dir.mkdir(parents=True, exist_ok=True)
    global OUT
    OUT = out_dir

    frozen = frozen_facts()
    CURRENT_SHA.update(collect_current_artifacts())
    logs: list[ProbeLog] = []

    log = ProbeLog("frozen_environment", "the frozen environment of the attempt")
    probe_frozen_environment(log, frozen)
    logs.append(log)

    log = ProbeLog(
        "anchor_resolution",
        "resolve every historical anchor, record its metadata and containment, "
        "and materialise each historical tree",
    )
    anchors = resolve_anchors(log)
    logs.append(log)

    for anchor in anchors:
        tree_name = anchor["tree"]
        if tree_name is None:
            continue
        tree = out_dir / "trees" / tree_name
        slug = tree_name
        log = ProbeLog(f"env_{slug}", f"environment probe of the tree {slug}")
        probe_tree_environment(log, tree, frozen, f"<OUT>/trees/{tree_name}")
        logs.append(log)
        log = ProbeLog(f"install_{slug}", f"offline install probe of the tree {slug}")
        probe_install(log, tree, out_dir / "venvs" / slug)
        logs.append(log)
        log = ProbeLog(f"import_{slug}", f"import probe of the tree {slug}")
        probe_import(log, tree)
        logs.append(log)
        if anchor["entry_point"]:
            log = ProbeLog(
                f"entrypoint_{slug}", f"timeboxed historical entry point of {slug}"
            )
            probe_entry_point(log, tree, anchor["entry_point"], timeout=120)
            logs.append(log)

    log = ProbeLog(
        "local_data_availability",
        "machine-local data payloads against the tracked data manifests",
    )
    probe_local_data(log, anchors)
    logs.append(log)

    comparison, summary = comparison_rows(anchors)
    log = ProbeLog(
        "comparison_parse",
        "parse the committed historical smart-home CSVs and locate the nearest "
        "row for the frozen main configuration",
    )
    log.add(
        "parse case_studies/smart_home/metrics.csv and "
        "results_classical/classical_summary.csv from "
        f"{next(a for a in anchors if a['id'] == 'smart_home-main')['resolved_commit']}",
        0,
        "\n".join(
            [
                (f"metrics: {summary['metrics_rows']} rows, "
                f"columns={summary['metrics_columns']}"),
                f"metrics series: {summary['metrics_series']}",
                f"metrics start_date: {summary['metrics_start_dates']}",
                (f"classical: {summary['classical_rows']} rows, "
                f"columns={summary['classical_columns']}"),
                (f"current config (fixed_case_studies/smart_home/config.py "
                f"CONFIGS['main']): {summary['current_config_fields']}"),
                f"current runner scaler: {summary['current_runner_scaler']}",
                f"match filters (exact): {summary['filters']}",
                f"nearest beta_sd: {summary['nearest_beta_sd']}",
                f"matched rows: {summary['matched_rows']}",
                f"representative row: {summary['representative']}",
                f"verdict counts: {summary['verdict_counts']}",
                ("no historical metric value is copied into comparison.csv as "
                "a result and no delta is computed; the mape row quotes only "
                "the min/median/max of the committed column, compared to "
                "nothing"),
                ("historical mape column over the grid: "
                f"min={summary['mape_stats']['min']:.3f} "
                f"median={summary['mape_stats']['median']:.3f} "
                f"max={summary['mape_stats']['max']:.3f} "
                f"({summary['metrics_rows']} rows)"),
            ]
        ),
    )
    logs.append(log)

    log_paths = {}
    for index, log in enumerate(logs):
        filename = f"{index:02d}_{log.name}.log"
        (logs_dir / filename).write_text(log.render(out_dir), encoding="utf-8")
        log_paths[log.name] = f"{LOG_SUBDIR}/{filename}"

    anchors_doc = build_anchors_document(
        anchors, CURRENT_SHA, data_manifest_facts(anchors)
    )
    write_json(out_dir / "anchors.json", anchors_doc)

    comparison_fields = [
        "id",
        "kind",
        "source_commit",
        "source_path",
        "source_sha256",
        "definition_source_path",
        "definition_source_sha256",
        "historical_record",
        "historical_definition",
        "current_definition",
        "current_artifacts",
        "verdict",
        "configuration_difference",
        "note",
    ]
    write_csv(out_dir / "comparison.csv", comparison_fields, comparison)

    discrepancies = discrepancy_rows(anchors, log_paths)
    attach_evidence_shas(discrepancies, out_dir)
    write_csv(
        out_dir / "discrepancies.csv",
        [
            "id",
            "anchor_id",
            "dataset",
            "category",
            "expected",
            "observed",
            "evidence_path",
            "evidence_sha256",
            "consequence",
        ],
        discrepancies,
    )

    return {
        "anchors": anchors,
        "comparison_summary": summary,
        "discrepancies": discrepancies,
        "logs": [log_paths[log.name] for log in logs],
        "log_exit_codes": {
            log.name: [step.exit_code for step in log.steps] for log in logs
        },
    }


OUT: Path = REPO_ROOT  # replaced by derive(); module scope for normalise()


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def derive_to_temp() -> tuple[Path, dict]:
    temp = Path(tempfile.mkdtemp(prefix="vangja-historical-provenance-"))
    return temp, derive(temp)


def compare_stable_files(generated: Path) -> list[str]:
    errors = []
    for name in STABLE_FILES:
        committed = PKG / name
        fresh = generated / name
        if not committed.exists():
            errors.append(f"{name}: committed file is missing")
            continue
        if not fresh.exists():
            errors.append(f"{name}: the fresh derivation did not write the file")
            continue
        if sha256_file(committed) != sha256_file(fresh):
            errors.append(
                f"{name}: committed sha256 {sha256_file(committed)} != "
                f"fresh sha256 {sha256_file(fresh)}"
            )
    return errors


def freeze_manifest() -> dict:
    if not all((PKG / name).exists() for name in STABLE_FILES):
        raise SystemExit("refusing to freeze: the three stable outputs are missing")
    dirty = run_git("status", "--porcelain", "--", str(PKG)).strip()
    if dirty:
        raise SystemExit(
            "refusing to freeze: the bundle has uncommitted changes, so the "
            f"recorded code head would not contain them:\n{dirty}"
        )
    code_head = run_git("rev-parse", "HEAD").strip()
    base_ref = None
    base_sha = None
    for candidate in (
        "vangja_loop_20261018",
        "origin/vangja_loop_20261018",
        "main",
        "origin/main",
        "HEAD",
    ):
        code, output = try_git("merge-base", "HEAD", candidate)
        if code == 0:
            base_ref = candidate
            base_sha = output.splitlines()[0].strip()
            break
    if base_sha is None:
        raise SystemExit(
            "refusing to freeze: no base ref (vangja_loop_20261018, main or "
            "HEAD) is resolvable in this checkout"
        )
    code_head = run_git("rev-parse", "HEAD").strip()
    anchors_doc = json.loads((PKG / "anchors.json").read_text(encoding="utf-8"))
    discrepancies = read_csv_bytes((PKG / "discrepancies.csv").read_bytes())
    comparison = read_csv_bytes((PKG / "comparison.csv").read_bytes())
    category_counts = {
        category: sum(1 for row in discrepancies if row["category"] == category)
        for category in DISCREPANCY_CATEGORIES
    }
    verdict_counts = {
        verdict: sum(1 for row in comparison if row["verdict"] == verdict)
        for verdict in VERDICTS
    }
    files = {}
    logs = {}
    for path in sorted(PKG.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relpath = path.relative_to(PKG).as_posix()
        if relpath in {"MANIFEST.json", "SHA256SUMS"}:
            continue
        entry = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        if relpath.startswith(f"{LOG_SUBDIR}/"):
            logs[relpath] = entry
        else:
            files[relpath] = entry
    manifest = {
        "schema": "vangja-historical-provenance-manifest/1",
        "task_id": "T-028",
        "origin": "REVIEW:P0-1",
        "plan_item": "P0-1",
        "base_sha": base_sha,
        "base_ref": base_ref,
        "code_head": code_head,
        "code_head_sha": code_head,
        "code_head_semantics": (
            "the commit whose tree contains attempt_reproduction.py, README.md, "
            "anchors.json, comparison.csv, discrepancies.csv and attempt/; the "
            "commit that adds MANIFEST.json and SHA256SUMS is its child and "
            "changes no other bundle byte"
        ),
        "fixed_point": (
            "MANIFEST.json + SHA256SUMS. MANIFEST.json cannot contain its own "
            "hash; SHA256SUMS covers every bundle file including MANIFEST.json "
            "and excluding SHA256SUMS itself (the sibling bundles differ in "
            "whether their SHA256SUMS covers their MANIFEST.json; this one "
            "does)"
        ),
        "commands": {
            "attempt": (
                "uv run python "
                "fixed_case_studies/historical_provenance/attempt_reproduction.py "
                "--out <TMPDIR>"
            ),
            "check": (
                "uv run python "
                "fixed_case_studies/historical_provenance/attempt_reproduction.py "
                "--check"
            ),
            "freeze_manifest": (
                "uv run python "
                "fixed_case_studies/historical_provenance/attempt_reproduction.py "
                "--freeze-manifest"
            ),
        },
        "environment": {
            "python": sys.version.split()[0],
            "uv": frozen_facts()["uv"],
            "uv_lock_sha256": sha256_file(REPO_ROOT / "uv.lock"),
            "frozen_environment_json": (
                "fixed_case_studies/jss_paper/environment.json"
            ),
            "frozen_environment_json_sha256": sha256_file(
                REPO_ROOT / "fixed_case_studies/jss_paper/environment.json"
            ),
            "offline": {
                key: value for key, value in OFFLINE_ENV.items() if value
            },
        },
        "seeds": {
            "fits_run_by_this_attempt": 0,
            "note": (
                "no fit, no sweep, no data fetch, no GPU, no HPC and no "
                "completed network call; the timeboxed entry-point probes "
                "attempt a network call and die at data access, and the "
                "isolated install and import probes are the only other "
                "executions"
            ),
        },
        "anchors": [
            {
                "id": anchor["id"],
                "dataset": anchor["dataset"],
                "kind": anchor["kind"],
                "ref": anchor["ref"],
                "resolved_commit": anchor["resolved_commit"],
                "remote_tracking_only": anchor["containment"]["remote_tracking_only"],
            }
            for anchor in anchors_doc["anchors"]
        ],
        "current_artifacts": {
            key: value["sha256"] for key, value in anchors_doc["current_artifacts"].items()
        },
        "files": files,
        "logs": logs,
        "counts": {
            "anchors": len(anchors_doc["anchors"]),
            "comparison_rows": len(comparison),
            "comparison_verdicts": verdict_counts,
            "discrepancies": len(discrepancies),
            "discrepancies_by_category": category_counts,
            "discrepancies_by_dataset": {
                dataset: sum(1 for row in discrepancies if row["dataset"] == dataset)
                for dataset in sorted({row["dataset"] for row in discrepancies})
            },
        },
        "non_claims": NON_CLAIMS,
    }
    write_json(PKG / "MANIFEST.json", manifest)
    lines = []
    for path in sorted(PKG.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relpath = path.relative_to(PKG).as_posix()
        if relpath == "SHA256SUMS":
            continue
        lines.append(f"{sha256_file(path)}  {relpath}")
    (PKG / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def refuse_repo_out(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    for root in repo_roots():
        if resolved == root or root in resolved.parents:
            raise SystemExit(
                f"refusing --out={out_dir}: it is inside the repository ({root}); "
                "generate into a temporary directory and copy the stable files "
                "and logs into the bundle"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="re-derive into a temporary directory and compare the three stable outputs",
    )
    mode.add_argument(
        "--freeze-manifest",
        action="store_true",
        help="write MANIFEST.json + SHA256SUMS for the committed bundle",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory (required unless --check/--freeze-manifest); "
        "must be outside the repository",
    )
    args = parser.parse_args(argv)

    if args.freeze_manifest:
        manifest = freeze_manifest()
        print(
            "wrote MANIFEST.json + SHA256SUMS: "
            f"{len(manifest['files'])} files, {len(manifest['logs'])} logs, "
            f"{manifest['counts']['discrepancies']} discrepancies "
            f"(code head {manifest['code_head']})"
        )
        return 0
    if args.check:
        generated, _ = derive_to_temp()
        errors = compare_stable_files(generated)
        if errors:
            for error in errors:
                print(f"FAIL: {error}", file=sys.stderr)
            return 1
        print(
            "OK: anchors.json, comparison.csv and discrepancies.csv match the "
            f"fresh derivation in {generated}"
        )
        return 0
    if args.out is None:
        parser.error("--out is required unless --check or --freeze-manifest")
    refuse_repo_out(args.out)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"refusing --out={args.out}: directory is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    result = derive(args.out)
    category_counts = {
        category: sum(
            1 for row in result["discrepancies"] if row["category"] == category
        )
        for category in DISCREPANCY_CATEGORIES
    }
    print(
        f"wrote {args.out}: {len(result['anchors'])} anchors, "
        f"{len(result['logs'])} logs, "
        f"{result['comparison_summary']['verdict_counts']} comparison verdicts, "
        f"{len(result['discrepancies'])} discrepancies "
        f"by category {category_counts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
