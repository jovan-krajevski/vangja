"""Tests for the T-011 confirmation-readiness harness (B-04a).

Five groups, deliberately cheap (no model fits, no network):

* the frozen-origins fixture — accept, census, and tamper rejection;
* the selected-configuration comparison — the one field where
  ``README.md`` §4.1 and ``stocks/config.py:253`` disagree is pinned so a
  silent edit on either side fails loudly;
* the confirmation entry point's refusal conditions and its
  availability-gap behaviour (records the gap, scores nothing, never
  crashes);
* the smart-home scope fact — no confirmation stage, retrospective only;
* the harness itself — the committed ``READINESS.json`` must be what
  ``check.py`` produces, byte for byte, every evidence file must carry
  the row's own command, and every recorded ``NNN:<text>`` excerpt must
  still equal the cited file's line N at the head.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import shlex
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "fixed_case_studies" / "protocol"
CONFIRMATION_SCRIPT = ROOT / "fixed_case_studies" / "stocks" / "03_run_confirmation.py"
BUNDLE = ROOT / "fixed_case_studies" / "confirmation_readiness"

from fixed_case_studies import common  # noqa: E402
from fixed_case_studies.stocks import config as cfg  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _load(path: Path, name: str):
    """Import a script by path (the confirmation entry point is not a module)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def confirmation():
    return _load(CONFIRMATION_SCRIPT, "_test_03_run_confirmation")


@pytest.fixture(scope="module")
def readiness():
    return _load(BUNDLE / "check.py", "_test_readiness_check")


@pytest.fixture
def tampered_protocol(tmp_path: Path) -> Path:
    dst = tmp_path / "protocol"
    shutil.copytree(PROTOCOL, dst, ignore=shutil.ignore_patterns("__pycache__"))
    with open(dst / "CONFIRMATION_ORIGINS.csv", "a", encoding="utf-8") as fh:
        fh.write("2025-01-01,365,91,members_at_origin,50,^GSPC\n")
    return dst


# ---------------------------------------------------------------------------
# A. frozen origins
# ---------------------------------------------------------------------------


def test_origins_file_matches_its_sidecar():
    sidecar = (PROTOCOL / "CONFIRMATION_ORIGINS.sha256").read_text().strip()
    assert _sha256(PROTOCOL / "CONFIRMATION_ORIGINS.csv") == sidecar.split()[0]


def test_load_confirmation_origins_accepts_the_frozen_file():
    df = common.load_confirmation_origins(PROTOCOL)
    assert len(df) == 24
    assert list(df.columns) == [
        "origin",
        "horizon_days",
        "window_days",
        "universe_rule",
        "min_train_obs",
        "context",
    ]
    assert list(df["origin"].dt.strftime("%Y-%m-%d")) == [
        d.strftime("%Y-%m-%d") for d in pd.date_range("2023-01-01", "2024-12-01", freq="MS")
    ]
    assert set(df["horizon_days"]) == {365}
    assert set(df["window_days"]) == {91}
    assert set(df["universe_rule"]) == {"members_at_origin"}
    assert set(df["min_train_obs"]) == {50}
    assert set(df["context"]) == {"^GSPC"}


def test_load_confirmation_origins_rejects_a_tampered_copy(tampered_protocol):
    frozen_before = _sha256(PROTOCOL / "CONFIRMATION_ORIGINS.csv")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        common.load_confirmation_origins(tampered_protocol)
    # the real file is never touched by the check
    assert _sha256(PROTOCOL / "CONFIRMATION_ORIGINS.csv") == frozen_before


# ---------------------------------------------------------------------------
# B. selected configuration vs the documented frozen vector
# ---------------------------------------------------------------------------


def test_selected_config_is_one_key_of_the_registry():
    assert cfg.SELECTED_CONFIG in cfg.CONFIGS
    assert cfg.CONFIGS[cfg.SELECTED_CONFIG].name == cfg.SELECTED_CONFIG


def test_documented_frozen_vector_differs_only_on_the_seasonal_cap(readiness):
    """Pin the single README §4.1 / ``SELECTED_CONFIG`` disagreement.

    If someone fixes the documentation or amends the selection, this test
    fails and the gate decision D-1 in
    ``fixed_case_studies/confirmation_readiness/GATE_REQUEST.md`` has to be
    settled deliberately rather than by drift.
    """
    def same(actual: object, documented: object) -> bool:
        if isinstance(actual, str) or isinstance(documented, str):
            return str(actual) == str(documented)
        return float(actual) == float(documented)

    vector = readiness.code_vector()
    mismatched = {
        name: vector.get(name)
        for name, documented, _line in readiness.README_FROZEN_VECTOR
        if not same(vector.get(name), documented)
    }
    assert mismatched == {"fs_loss_factor": 1.0}
    assert readiness.check_b2()[0] == "decision_required"


def test_confirmation_defaults_to_one_configuration(confirmation):
    assert confirmation.resolve_configs(type("A", (), {"configs": None})()) == [
        cfg.SELECTED_CONFIG
    ]
    assert confirmation.resolve_configs(type("A", (), {"configs": ["main"]})()) == ["main"]


def test_per_cell_seed_is_deterministic_and_unique():
    from fixed_case_studies.stocks.runner import seed_for

    seeds = [seed_for(i, 0) for i in range(24)]
    assert seeds == [common.BASE_SEED + 100 * i for i in range(24)]
    assert len(set(seeds)) == 24
    assert seed_for(3, 2) == common.BASE_SEED + 302


# ---------------------------------------------------------------------------
# C. refusals and the availability-gap path
# ---------------------------------------------------------------------------


def test_refuses_without_the_approval_flag(confirmation, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["03_run_confirmation.py"])
    with pytest.raises(SystemExit, match="--confirmation-approved"):
        confirmation.main()


def test_refuses_tampered_origins_even_with_the_flag(confirmation, monkeypatch, tampered_protocol):
    monkeypatch.setattr(confirmation, "PROTOCOL_DIR", tampered_protocol)
    monkeypatch.setattr(sys, "argv", ["03_run_confirmation.py", "--confirmation-approved"])
    with pytest.raises(RuntimeError, match="hash mismatch"):
        confirmation.main()


def test_refuses_a_missing_development_summary(confirmation, monkeypatch, tmp_path):
    monkeypatch.setattr(confirmation, "RESULTS_ROOT", tmp_path / "results")
    monkeypatch.setattr(sys, "argv", ["03_run_confirmation.py", "--confirmation-approved"])
    with pytest.raises(SystemExit, match="Missing development summary"):
        confirmation.main()


def test_records_availability_gaps_and_scores_nothing(confirmation, monkeypatch, tmp_path):
    """A missing frozen universe is an outcome, never a crash and never a fit."""
    results = tmp_path / "results"
    (results / "development").mkdir(parents=True)
    (results / "development" / "summary_by_config.csv").write_text(
        "config,median,mean,count\nseasonal_reg_on,1.25,1.99,8925\n"
    )

    def missing(origin, require_frozen=False):  # noqa: ARG001
        raise FileNotFoundError(
            f"Frozen universe missing for {origin}; run 01_fetch_data.py first "
            f"(expected data/universe/universe_{origin}.csv)."
        )

    calls: list[str] = []

    def spy(*args, **kwargs):  # noqa: ARG001
        calls.append(str(args[1]) if len(args) > 1 else "?")
        raise AssertionError("run_cell must not be reached when every universe is missing")

    monkeypatch.setattr(confirmation, "RESULTS_ROOT", results)
    monkeypatch.setattr(confirmation, "get_universe_for_origin", missing)
    monkeypatch.setattr(confirmation, "run_cell", spy)
    monkeypatch.setattr(sys, "argv", ["03_run_confirmation.py", "--confirmation-approved"])

    confirmation.main()

    gaps = json.loads((results / "confirmation" / "availability_gaps.json").read_text())
    assert len(gaps) == 24
    assert "2023-01-01" in gaps and "2024-12-01" in gaps
    assert "universe_2023-01-01.csv" in gaps["2023-01-01"]
    assert calls == []
    assert not (results / "confirmation" / "summary_by_config.csv").exists()


def test_universe_lookup_require_frozen_names_the_expected_path():
    from fixed_case_studies.stocks.runner import get_universe_for_origin

    with pytest.raises(FileNotFoundError) as err:
        get_universe_for_origin("2099-01-01", require_frozen=True)
    assert "universe_2099-01-01.csv" in str(err.value)


def test_every_absent_frozen_origin_raises_naming_its_path(tmp_path, monkeypatch):
    """Unconditional: point the loader at an empty temporary universe dir.

    Constructing the empty directory makes the refusal path run in every
    checkout (a fetched 2023-2024 universe cannot turn this test off), and
    the one planted file proves the loader distinguishes present from absent.
    """
    from fixed_case_studies.stocks import runner

    fake_package = tmp_path / "stocks"
    universe_dir = fake_package / "data" / "universe"
    universe_dir.mkdir(parents=True)
    monkeypatch.setattr(runner, "__file__", str(fake_package / "runner.py"))

    frozen = pd.read_csv(PROTOCOL / "CONFIRMATION_ORIGINS.csv")["origin"].astype(str)
    present_origin = frozen.iloc[0]
    (universe_dir / f"universe_{present_origin}.csv").write_text("ticker\nAAA\n")
    assert runner.get_universe_for_origin(present_origin, require_frozen=True) == ["AAA"]

    for origin in frozen:
        if origin == present_origin:
            continue
        with pytest.raises(FileNotFoundError) as err:
            runner.get_universe_for_origin(origin, require_frozen=True)
        assert f"universe_{origin}.csv" in str(err.value)


# ---------------------------------------------------------------------------
# D. the harness and its committed bundle
# ---------------------------------------------------------------------------


def test_committed_bundle_is_self_consistent(confirmation, readiness):
    payload = json.loads((BUNDLE / "READINESS.json").read_text())
    assert payload["schema"] == "vangja-confirmation-readiness/1.0"
    assert payload["task"] == "T-011"
    assert payload["base_sha"] == readiness.BASE_SHA
    assert [r["id"] for r in payload["rows"]] == [cid for cid, *_ in readiness.CHECKS]
    required = {"id", "group", "description", "command", "expected", "observed", "status", "evidence"}
    for row in payload["rows"]:
        assert required <= set(row), row["id"]
        assert row["status"] in {"pass", "decision_required", "fail"}, row["id"]
        assert row["command"].endswith(f"--only {row['id']}")
        assert row["observed"].strip(), row["id"]
        evidence = BUNDLE / row["evidence"]
        assert evidence.is_file() and evidence.stat().st_size > 0, row["id"]
        text = evidence.read_text()
        assert row["command"] in text, row["id"]
        assert f"--> status: {row['status']}" in text, row["id"]
    counts = payload["counts"]
    assert counts["pass"] + counts["decision_required"] + counts["fail"] == counts["total"] == len(
        readiness.CHECKS
    )
    assert counts["fail"] == 0


def test_manifest_and_sha256sums_agree_with_the_files():
    manifest = json.loads((BUNDLE / "MANIFEST.json").read_text())
    lines = [ln.split() for ln in (BUNDLE / "SHA256SUMS").read_text().splitlines() if ln.strip()]
    sums = {rel: digest for digest, rel in lines}
    # SHA256SUMS covers every bundle file except itself; MANIFEST.json's own
    # map cannot contain its own hash, so the manifest is covered here only.
    assert set(sums) == set(manifest["files"]) | {"MANIFEST.json"}
    assert sums["MANIFEST.json"] == _sha256(BUNDLE / "MANIFEST.json")
    for rel, digest in manifest["files"].items():
        assert _sha256(BUNDLE / rel) == digest, rel
        assert sums[rel] == digest, rel
    assert manifest["origins"]["csv_sha256_start_of_session"] == manifest["origins"][
        "csv_sha256_end_of_session"
    ]
    assert manifest["origins"]["unchanged_during_session"] is True


def _archived_pipeline_manifests(run_id: str) -> list[Path]:
    """Every archived pipeline manifest with this run id visible from here.

    The runner writes ``fixed_case_studies/results/pipeline/<run-id>/``, which
    is gitignored (B-11), so a fresh clone sees none. Like the development
    cache, look at this checkout plus the main checkout and its worktrees:
    the reviewer needs the semantic assertion where the archive exists.
    """
    import subprocess

    roots = {ROOT}
    proc = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        common = Path(proc.stdout.strip())
        main = common.parent if common.name == ".git" else common
        roots.add(main)
        worktrees = main / ".pi" / "state" / "worktrees"
        if worktrees.is_dir():
            roots.update(p for p in worktrees.iterdir() if p.is_dir())
    return [
        root / "fixed_case_studies" / "results" / "pipeline" / run_id / "manifest.json"
        for root in roots
        if (root / "fixed_case_studies" / "results" / "pipeline" / run_id / "manifest.json").is_file()
    ]


def test_d1_cost_reference_names_a_manifest_with_the_stated_study():
    """F-18-3: the D1 cost line must not label a manifest with another study.

    D1 priced the prerequisite fetch from ``t008-fetch/manifest.json`` and
    called it ``study=stocks``; that manifest is a ``study=all`` run whose
    stocks record is 460.0 s, while the stocks-only manifest is
    ``t008-fetch-final`` at 411.7 s. Where the cited archive is absent (a
    fresh clone, B-11) the pinned identity is the run id and the recorded
    fallback seconds; where it is present, the label and the quoted seconds
    must both be true of it.
    """
    import re

    evidence = (BUNDLE / "evidence" / "D1.txt").read_text()
    cited = re.search(
        r"\((\S+)/manifest\.json, study=(\w+), stage=(\w+)\)", evidence
    )
    assert cited, "D1 cost_reference must name <run-id>/manifest.json, study=<s>, stage=<st>"
    run_id, study, stage = cited.group(1).split("/")[-1], cited.group(2), cited.group(3)
    # Both the archived form ('ran 411.7 s') and the B-11 fallback form
    # ('ran 411.7 (archived manifest absent; ...) s') must parse.
    quoted = re.search(r"fetch stage ran ([0-9.]+)(?: \([^)]*\))? s", evidence)
    assert quoted, "D1 cost_reference must quote the elapsed seconds"
    manifests = _archived_pipeline_manifests(run_id)
    if not manifests:
        assert run_id == "t008-fetch-final", (
            f"B-11 fallback must cite the stocks-only fetch manifest; evidence cites {run_id}"
        )
        assert "411.7" in evidence, "B-11 fallback must carry the archived stocks-only value"
        return
    for path in manifests:
        manifest = json.loads(path.read_text())
        assert manifest.get("study") == study, (
            f"{path} is a study={manifest.get('study')} run, evidence says study={study}"
        )
        elapsed = [
            entry.get("elapsed_seconds")
            for entry in manifest.get("stages", [])
            if entry.get("study") == study and entry.get("stage") == stage
        ]
        assert elapsed, f"{path} has no {study}/{stage} stage record"
        assert float(quoted.group(1)) in [float(value) for value in elapsed], (
            f"{path} records {elapsed} s for {study}/{stage}, evidence says {quoted.group(1)} s"
        )


def test_d1_pass_requires_universes_in_this_checkout(readiness, monkeypatch, tmp_path):
    """F-19-1: D1 must not pass because *another* checkout has the 24 files.

    The confirmation run executes in this checkout; when only another
    worktree holds the universes, the run here still records 24 availability
    gaps and scores zero cells. The pre-fix check took ``max()`` over every
    checkout and reported ``pass`` on that state, contradicting its own
    "the prerequisite fetch has not been run" sentence.
    """
    origins = (
        pd.read_csv(PROTOCOL / "CONFIRMATION_ORIGINS.csv")["origin"].astype(str).tolist()
    )
    other = tmp_path / "other-checkout"
    universe = other / "fixed_case_studies" / "stocks" / "data" / "universe"
    universe.mkdir(parents=True)
    for origin in origins:
        (universe / f"universe_{origin}.csv").write_text(
            "series,date,close\n", encoding="utf-8"
        )
    # T-012/D-012: the authorized prerequisite fetch now puts the 24 files in
    # this real checkout, so the pre-fetch state the row keys on has to be
    # synthetic to keep testing the direction of the check (this checkout =
    # no files, a sibling worktree = 24 files -> decision_required).
    empty_checkout = tmp_path / "this-checkout"
    empty_checkout.mkdir()
    monkeypatch.setattr(readiness, "ROOT", empty_checkout)
    monkeypatch.setattr(readiness, "checkouts", lambda: [other, empty_checkout])
    monkeypatch.setattr(readiness, "main_checkout", lambda: other)
    monkeypatch.setattr(readiness, "_pipeline_stage_seconds", lambda *a, **k: 411.7)

    status, observed, raw = readiness.check_d1()

    assert status == "decision_required", (
        "D1 must key the verdict on this checkout, not on another worktree: " + observed
    )
    assert observed.startswith("0/24 confirmation-origin universe files in this checkout")
    assert "24/24 anywhere on this machine" in observed
    assert "confirmation_origin_universe_files_anywhere_on_this_machine=24" in raw


STATE_DEPENDENT_ROWS = {"B4", "B5", "D1", "D2", "E1", "E2", "E3"}


def test_evidence_is_reproduced_by_a_fresh_process():
    """One fast, state-independent row must reproduce its evidence byte for
    byte from a separate interpreter with a different hash seed (the harness
    normalises paths and never iterates a set of paths)."""
    import os
    import subprocess

    env = dict(os.environ, PYTHONHASHSEED="991")
    proc = subprocess.run(
        [sys.executable, str(BUNDLE / "check.py"), "--only", "A1"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == (BUNDLE / "evidence" / "A1.txt").read_text()


_EXCERPT_CMD = re.compile(
    r"^\$ nl -ba -w1 -s: (?P<path>\S+) \| sed -n '(?P<addresses>[0-9,p;]+)'$"
)
_GREP_CMD = re.compile(r"^\$ grep -n '(?P<pattern>.*)' (?P<path>\S+)$")
#: A line that mentions a ``python``/``python3``/``python3.N`` program must be
#: classified (command, probe or malformed), never skipped.  The token scan
#: below decides whether it is a ``-c`` invocation; flags such as ``-u`` and a
#: leading ``env``/``nice`` are allowed (critic a21 pass 4).
_PYTHON_C_HINT = re.compile(r"(?<![\w.-])python3?(?:\.\d+)*(?![\w.-])")
#: Command output starts at column 0; ``nl``/``grep -n`` never indent the
#: ``NNN:`` prefix.  An indented numbered line is a hand-shaped excerpt and
#: is rejected like any other stray block (critic a18 risk 1).
_NUMBERED = re.compile(r"^(?P<n>\d+):(?P<text>.*)$")
_INDENTED_NUMBERED = re.compile(r"^\s+\d+:")
_PLACEHOLDER = re.compile(r"<[^<>]+>")


def _parse_python_c(line: str) -> tuple[bool, str | None]:
    """``(looks_like_python_c, code_or_None)`` for one evidence line.

    ``shlex`` parses the shell quoting exactly, so the ``-c`` argument stops
    at its real closing quote: a trailing comment (which may itself contain
    quotes or ``<...>``) can never extend the code, and an unquoted or
    unbalanced command is returned with ``code=None`` (malformed) rather than
    being skipped.  The program token is recognised anywhere before ``-c``
    (``python -u -c``, ``env python -c``, ``python3.11 -c``), so an option or
    a wrapper cannot hide a command line (critic a21 pass 3/4).
    """
    stripped = line.strip()
    if not stripped.startswith("$") or not _PYTHON_C_HINT.search(stripped):
        return False, None
    try:
        tokens = shlex.split(stripped[1:], comments=True)
    except ValueError:
        return True, None
    if "-c" not in tokens:
        return False, None
    index = tokens.index("-c")
    programs = [token.rsplit("/", 1)[-1] for token in tokens[:index]]
    if not any(
        program == "python"
        or program == "python3"
        or re.fullmatch(r"python3(?:\.\d+)+", program)
        for program in programs
    ):
        return False, None
    if index + 1 >= len(tokens):
        return True, None
    return True, tokens[index + 1]


def _python_c_is_probe(code: str) -> bool:
    """True only for the bundle's ``<...>`` pseudo-code probes.

    Both conditions are required: the ``-c`` argument carries a ``<...>``
    placeholder *and* it does not parse as Python.  A concrete command stays
    replayable when a ``<...>`` comment is appended (it still parses), and a
    line whose quoting makes the captured argument garbage is not silently
    accepted as a probe (it has no placeholder), so it is replayed and fails
    (critic a21 risks 1).
    """
    if not _PLACEHOLDER.search(code):
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return True
    return False


def _address_numbers(program: str) -> set[int]:
    """Line numbers covered by a sed program of ``Np`` / ``A,Bp`` clauses."""
    covered: set[int] = set()
    for clause in program.split(";"):
        if not clause.endswith("p"):
            raise ValueError(f"unsupported sed address clause {clause!r}")
        first, comma, second = clause[:-1].partition(",")
        lo = int(first)
        hi = int(second) if comma else lo
        covered.update(range(lo, hi + 1))
    return covered


def _replay(command: str, cwd: Path | None = None) -> tuple[int, list[str]]:
    """Re-run a recorded command in the checkout; return (rc, stdout lines)."""
    import subprocess

    proc = subprocess.run(
        ["bash", "-c", command],
        cwd=str(cwd or ROOT),
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout.splitlines()


def _bundle_head() -> str:
    """The commit the readiness bundle records as its content head."""
    return json.loads((BUNDLE / "MANIFEST.json").read_text())["head_sha"]


def _changed_since_bundle(cited_path: str) -> bool:
    """True when ``cited_path`` differs between the bundle head and HEAD."""
    import subprocess

    proc = subprocess.run(
        ["git", "diff", "--quiet", f"{_bundle_head()}..HEAD", "--", cited_path],
        cwd=str(ROOT),
    )
    return proc.returncode == 1


def _citation_blocks() -> tuple[list[tuple], list[tuple[str, str]]]:
    """Every line-numbered excerpt in ``evidence/*.txt`` and the file it cites.

    A block is a recognised command line (``nl -ba -w1 -s: <path> | sed -n
    '<addresses>'`` or ``grep -n '<pattern>' <path>``) followed by the
    consecutive ``NNN:<text>`` lines it prints.  A numbered line outside such
    a block -- including an indented one -- is returned as stray: the bundle
    advertises each block as that command's output, so a hand-typed excerpt
    must not be able to hide behind a command that never printed it
    (RV-018 R1).
    """
    blocks: list[tuple] = []
    stray: list[tuple[str, str]] = []
    for path in sorted((BUNDLE / "evidence").glob("*.txt")):
        lines = path.read_text().splitlines()
        i = 0
        while i < len(lines):
            excerpt_cmd = _EXCERPT_CMD.match(lines[i])
            grep_cmd = _GREP_CMD.match(lines[i])
            if excerpt_cmd:
                kind, spec = "sed", excerpt_cmd.group("addresses")
                cited_path = excerpt_cmd.group("path")
            elif grep_cmd:
                kind, spec = "grep", grep_cmd.group("pattern")
                cited_path = grep_cmd.group("path")
            elif _NUMBERED.match(lines[i]) or _INDENTED_NUMBERED.match(lines[i]):
                stray.append((path.name, lines[i]))
                i += 1
                continue
            else:
                i += 1
                continue
            cited: list[tuple[int, str]] = []
            command = lines[i][2:]
            i += 1
            while i < len(lines) and (numbered := _NUMBERED.match(lines[i])):
                cited.append((int(numbered.group("n")), numbered.group("text")))
                i += 1
            blocks.append((path.name, kind, command, cited_path, spec, cited))
    return blocks, stray


def test_evidence_line_citations_match_the_cited_files(tmp_path):
    """Every recorded ``NNN:<text>`` excerpt is that file's line N at this head.

    The per-row loop compares ``check.py --only <id>`` with the committed
    evidence, so it cannot catch a citation that was wrong in both (RV-018
    F1).  This test replays each recorded command and re-reads the cited file
    independently, so a stale or hand-typed line number fails even though the
    harness reproduces it.  The block floor is the count at the RV-018 fix
    commit: deliberately removing a citation means updating it here, not
    silently shrinking the check.

    T-012 (D-012) edits four files the bundle cites (README, runner.py,
    01_fetch_data.py, 05_report.py), so for those paths the excerpt is checked
    against the tree the bundle recorded (``MANIFEST.json:head_sha``) instead
    of the working tree.  The bundle's evidence is a frozen transcript of that
    commit; re-reading it there still fails a hand-typed or stale line, and
    every unmodified cited path is still checked against HEAD.
    """
    import subprocess

    blocks, stray = _citation_blocks()

    assert not stray, (
        "line-numbered excerpts are only allowed under the command that prints "
        f"them; found {stray[:3]}"
    )
    assert len(blocks) >= 12, f"expected the cited excerpts, found {len(blocks)} blocks"

    problems: list[str] = []
    for evidence_file, kind, command, cited_path, spec, cited in blocks:
        source = ROOT / cited_path
        if not source.is_file():
            problems.append(f"{evidence_file}: cited file {cited_path} does not exist")
            continue
        assert cited, f"{evidence_file}: {command!r} prints no NNN: line"
        recorded = [f"{n}:{text}" for n, text in cited]
        if _changed_since_bundle(cited_path):
            old = subprocess.run(
                ["git", "show", f"{_bundle_head()}:{cited_path}"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            if old.returncode != 0:
                problems.append(
                    f"{evidence_file}: {cited_path} is not in the bundle head "
                    f"{_bundle_head()}"
                )
                continue
            tree = tmp_path / "bundle-tree"
            target = tree / cited_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(old.stdout)
            replay_rc, replayed = _replay(command, cwd=tree)
            file_lines = old.stdout.splitlines()
            where = f"the bundle head {_bundle_head()[:7]}"
        else:
            replay_rc, replayed = _replay(command)
            file_lines = source.read_text().splitlines()
            where = "this head"
        if replay_rc != 0:
            problems.append(f"{evidence_file}: replaying {command!r} exited {replay_rc}")
        elif replayed != recorded:
            problems.append(
                f"{evidence_file}: {command!r} prints {len(replayed)} line(s) at {where}, "
                f"the evidence records {len(recorded)}"
            )
        covered = _address_numbers(spec) if kind == "sed" else None
        pattern = spec.replace("\\|", "|") if kind == "grep" else None
        for n, text in cited:
            if not 1 <= n <= len(file_lines):
                problems.append(
                    f"{evidence_file}: {cited_path}:{n} is out of range at {where}"
                )
                continue
            if file_lines[n - 1] != text:
                problems.append(
                    f"{evidence_file}: {cited_path}:{n} records {text!r}, "
                    f"{where} has {file_lines[n - 1]!r}"
                )
                continue
            if covered is not None and n not in covered:
                problems.append(
                    f"{evidence_file}: {cited_path}:{n} is outside the printed sed range {spec!r}"
                )
            if pattern is not None and not re.search(pattern, text):
                problems.append(
                    f"{evidence_file}: {cited_path}:{n} does not match the printed grep pattern {spec!r}"
                )

    assert not problems, "\n".join(problems)


def _python_c_transcripts(
    bundle: Path = BUNDLE,
) -> tuple[list[tuple], list[tuple[str, str]], list[tuple[str, str]]]:
    """Concrete ``$ python -c`` lines, labelled probes, and malformed lines.

    A line is a labelled probe only when its ``-c`` argument carries a
    ``<...>`` placeholder *and* does not parse as Python.  Every other
    ``python -c`` line is concrete: it must be runnable and its stdout must be
    the block recorded under it.  RV-019 F1 was a printed command that raised
    ``NameError`` while the block below it was hand-shaped, and the citation
    test could not see it because that block was not numbered (RV-019 R1).
    ``shlex`` parses the shell quoting, so a trailing comment cannot extend
    the code, and a line that looks like the command but does not parse as one
    is returned as malformed instead of being skipped (critic a21 risks 1).
    """
    blocks: list[tuple[str, str, list[str]]] = []
    probes: list[tuple[str, str]] = []
    malformed: list[tuple[str, str]] = []
    for path in sorted((bundle / "evidence").glob("*.txt")):
        lines = path.read_text().splitlines()
        i = 0
        while i < len(lines):
            looks_like, code = _parse_python_c(lines[i])
            if not looks_like:
                i += 1
                continue
            if code is None:
                malformed.append((path.name, lines[i]))
                i += 1
                continue
            i += 1
            body: list[str] = []
            while (
                i < len(lines)
                and lines[i]
                and not lines[i].startswith("$ ")
                and not lines[i].startswith("--> ")
            ):
                body.append(lines[i])
                i += 1
            if _python_c_is_probe(code):
                probes.append((path.name, code))
            else:
                blocks.append((path.name, code, body))
    return blocks, probes, malformed


def test_python_c_command_classifier_cannot_be_dodged():
    """A concrete command stays replayable however it is quoted or commented.

    The replay guard must not be bypassable by quoting, extra whitespace, a
    ``python3``/path program name or a trailing comment -- even one that ends
    in a quote or contains ``<...>`` (critic a21 risks 1).  A genuine probe is
    both ``<...>``-labelled and not valid Python.
    """
    concrete = (
        "from fixed_case_studies.stocks import config as cfg; "
        "print(cfg.SELECTED_CONFIG)"
    )
    variants = [
        f'$ python -c "{concrete}"',
        f"$ python -c '{concrete}'",
        f'$  python  -c  "{concrete}"',
        f'$ python3 -c "{concrete}"',
        f'$ python3.11 -c "{concrete}"',
        f'$ /usr/bin/python -c "{concrete}"',
        f'$ python -u -c "{concrete}"',
        f'$ python -I -B -c "{concrete}"',
        f'$ env python -c "{concrete}"',
        f'$ nice -n 5 python3 -c "{concrete}"',
        f' $ python -c "{concrete}"',
        f'$ python -c "{concrete}"  # <builder probe>',
        f'$ python -c "{concrete}"  # cross-check README.md:273 "n_changepoints 25"',
        f'$ python -c "{concrete}"  # <note> "quoted"',
    ]
    for line in variants:
        looks_like, code = _parse_python_c(line)
        assert looks_like, f"the parser must see {line!r} as a python -c command"
        assert code == concrete, f"{line!r} must yield the concrete code, got {code!r}"
        assert not _python_c_is_probe(code)

    for line in (
        '$ python -c "unbalanced',  # unbalanced quote
        "$ python -c",  # no argument
    ):
        looks_like, code = _parse_python_c(line)
        assert looks_like, f"the parser must flag {line!r} as a python -c line"
        assert code is None, f"{line!r} must be malformed, not skipped"

    unquoted = f"$ python -c {concrete}"
    looks_like, code = _parse_python_c(unquoted)
    assert looks_like and code != concrete, (
        f"an unquoted command must never be mistaken for the concrete command: {code!r}"
    )

    assert _parse_python_c("$ echo hello") == (False, None)
    assert _parse_python_c("$ grep -n 'python' file") == (False, None)
    assert not _python_c_is_probe(concrete + "  # <builder probe>")
    assert not _python_c_is_probe("print('<tmp>')")  # labelled but valid Python -> replayed
    assert _python_c_is_probe("<load fixed_case_studies/protocol>")
    assert _python_c_is_probe(
        "import 03_run_confirmation as m; m.PROTOCOL_DIR=<tmp>/protocol; m.main()"
    )
    assert not _python_c_is_probe("import 03_run_confirmation as m")  # no <...> label
    assert _python_c_is_probe("rp.ROOT=<tmp>/protocol-parent; rp.stocks_stages('full', True)")


def test_python_c_transcripts_flag_a_malformed_line(tmp_path: Path):
    """The malformed branch is exercised, not vacuous.

    A hand-shaped ``$ python -c`` line that is not a parseable quoted command
    must be returned as malformed so the replay test fails; it must never be
    skipped (critic a21 risk 3).
    """
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "X1.txt").write_text(
        '$ python -c "unbalanced\n1\n--> status: pass\n',
        encoding="utf-8",
    )
    blocks, probes, malformed = _python_c_transcripts(tmp_path)
    assert blocks == [] and probes == []
    assert malformed == [("X1.txt", '$ python -c "unbalanced')]


def test_concrete_python_c_commands_replay_to_the_recorded_block():
    """Every concrete ``$ python -c "..."`` transcript is that command's stdout.

    The printed command is replayed with this interpreter (``sys.executable``,
    so the venv is the one running the suite) in the repository root, and its
    stdout must equal the recorded block line for line.  A command that raises
    fails here even though ``check.py`` reproduced the same hand-shaped block
    byte for byte -- the RV-019 F1 class.
    """
    import subprocess

    blocks, probes, malformed = _python_c_transcripts()
    assert not malformed, (
        "a `$ python -c` line that does not parse as a quoted command is "
        f"hand-shaped, not a probe; found {malformed[:3]}"
    )
    assert probes, "expected the labelled `<...>` probes to still be recognised"
    assert len(probes) >= 10, (
        f"the probe census dropped to {len(probes)}; a disappearing probe is a finding"
    )
    assert all("<" in code and ">" in code for _name, code in probes), (
        "a labelled probe must carry a <...> placeholder"
    )
    assert blocks, "expected at least the two concrete B1 configuration commands"
    assert {name for name, _code, _body in blocks} >= {"B1.txt"}, (
        "B1 must record its configuration command as a concrete, replayable command"
    )

    problems: list[str] = []
    for evidence_file, code, recorded in blocks:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            problems.append(
                f"{evidence_file}: python -c {code!r} exited {proc.returncode}: "
                f"{proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else '<no stderr>'}"
            )
            continue
        replayed = proc.stdout.splitlines()
        if replayed != recorded:
            at = next(
                (k for k, (live, rec) in enumerate(zip(replayed, recorded)) if live != rec),
                min(len(replayed), len(recorded)),
            )
            live = replayed[at] if at < len(replayed) else "<missing>"
            rec = recorded[at] if at < len(recorded) else "<missing>"
            problems.append(
                f"{evidence_file}: python -c {code!r} prints {len(replayed)} line(s) "
                f"at this head, the evidence records {len(recorded)}; first difference "
                f"at line {at + 1}: live={live!r} recorded={rec!r}"
            )

    assert not problems, "\n".join(problems)


def test_payload_serialisation_is_stable(readiness):
    rows = [
        readiness.Row(
            id="X1",
            group="X",
            description="d",
            expected="e",
            status="pass",
            observed="o",
            raw="r",
            evidence="evidence/X1.txt",
        )
    ]
    assert readiness.render_json(rows) == readiness.render_json(rows)
    assert readiness.render_markdown(rows) == readiness.render_markdown(rows)


def _visible_development_summary_shas() -> set[str]:
    """sha256 of every archived development summary a plain glob can see.

    Deliberately independent of ``check.py``'s lookup helpers: the point is to
    catch a broken archive lookup, not to share it (attempt-7 critic pass 2
    finding 1).  The two hashes are the frozen identities the rows record.
    """
    import subprocess

    roots = {ROOT}
    proc = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        common = Path(proc.stdout.strip())
        main = common.parent if common.name == ".git" else common
        roots.add(main)
        worktrees = main / ".pi" / "state" / "worktrees"
        if worktrees.is_dir():
            roots.update(p for p in worktrees.iterdir() if p.is_dir())
    summaries = {
        p
        for root in roots
        for p in (root / "fixed_case_studies" / "stocks" / "results" / "development").glob(
            "summary_by_config.csv"
        )
    }
    return {_sha256(p) for p in summaries}


def test_readiness_json_is_reproduced_by_the_harness(readiness):
    """``check.py --write`` must be a no-op at this commit.

    Six rows read state that git does not carry (B-11): ``B4``, ``B5`` (the
    archived development matrices), ``D1``, ``D2`` (the frozen universes) and
    ``E1``, ``E2``, ``E3`` (the manifest/results census, which sees this
    machine's results roots). Their *observed* text may legitimately differ
    where the archive is absent, so the test asserts, unconditionally: every
    other row is byte-identical, any differing row belongs to the
    state-dependent set, and a differing row either keeps its committed status
    or degrades exactly ``pass -> decision_required`` while naming the absent
    archive. A run leaves the pre-run rows behind by construction, so T-012
    (B-04b) pins four transitions with their raw evidence: D1 ``pass``, D2
    ``fail`` (the pre-fetch guard cannot hold after the fetch, D-3=3a), E1 and
    E2 ``fail`` (results/confirmation and stage="confirmation" manifests now
    exist because the authorized run produced them), and T-021 (P0-15b) pins a
    fifth: B5 ``fail`` (the retention run worktree must carry the frozen
    development summary as a preflight input but not the 192 T-009 units, so
    ``find_dev_dir`` picks an incomplete candidate and its median re-derivation
    raises). No other row may reach ``pass`` or move in any other direction.
    """
    committed = json.loads((BUNDLE / "READINESS.json").read_text())
    live = readiness.payload(readiness.build_rows())
    differing = [
        fresh["id"]
        for fresh, old in zip(live["rows"], committed["rows"])
        if fresh != old
    ]
    assert set(differing) <= STATE_DEPENDENT_ROWS, f"stale rows: {differing}"
    committed_status = {row["id"]: row["status"] for row in committed["rows"]}
    live_status = {row["id"]: row["status"] for row in live["rows"]}
    live_rows = {row["id"]: row for row in live["rows"]}
    for row_id in differing:
        if live_status[row_id] == committed_status[row_id]:
            continue
        # T-012/D-012: the G-009 approval authorized the D-3=3a prerequisite
        # fetch, which ran in this checkout before the confirmation stage. D1's
        # on-disk premise (0/24 universes here) is therefore gone and its live
        # verdict is legitimately `pass`. The committed READINESS.json remains
        # the frozen pre-fetch record; no other row may move toward `pass`.
        if row_id == "D1" and (
            committed_status[row_id], live_status[row_id]
        ) == ("decision_required", "pass"):
            assert (
                "24/24 confirmation-origin universe files in this checkout"
                in live_rows[row_id]["observed"]
            ), live_rows[row_id]["observed"]
            continue
        if row_id == "D2" and (
            committed_status[row_id], live_status[row_id]
        ) == ("pass", "fail"):
            # T-012/D-012: D2 proved the pre-fetch guard by requiring
            # require_frozen=True to raise FileNotFoundError for all 24
            # origins. The authorized D-3=3a fetch makes those files exist, so
            # the same probe now returns the frozen universe for all 24. The
            # frozen check cannot express the post-fetch direction; the
            # T-012 pre/post-fetch audit does. Accept only that exact reading.
            live_status_d2, _observed_d2, raw_d2 = readiness.check_d2()
            assert live_status_d2 == "fail"
            assert "raised_for 0 of 24" in raw_d2, raw_d2
            assert raw_d2.count("UNEXPECTED-CONTENT") == 24, raw_d2
            continue
        if row_id == "E1" and (
            committed_status[row_id], live_status[row_id]
        ) == ("pass", "fail"):
            # T-012/D-012: the authorized confirmation run wrote
            # results/confirmation, its pipeline stage directory and the
            # committed evidence bundle, all named `confirmation`. E1's premise
            # (none exists anywhere) is therefore false by design; the frozen
            # check cannot express the post-run direction, so pin the reading.
            live_status_e1, _observed_e1, raw_e1 = readiness.check_e1()
            assert live_status_e1 == "fail"
            assert "fixed_case_studies/stocks/results/confirmation" in raw_e1, raw_e1
            assert (
                "fixed_case_studies/results/pipeline/t012-confirmation" in raw_e1
            ), raw_e1
            continue
        if row_id == "E2" and (
            committed_status[row_id], live_status[row_id]
        ) == ("pass", "fail"):
            # T-012/D-012: the run wrote 96 stage="confirmation" cell manifests
            # (24 origins x the four approved configs) plus the 24 baseline
            # manifests and one executed pipeline confirmation stage. The
            # check's `observed` sentence is a constant in the frozen harness
            # (it still says 0), so the pinned evidence is the raw tally.
            live_status_e2, _observed_e2, raw_e2 = readiness.check_e2()
            assert live_status_e2 == "fail"
            counts = json.loads(
                re.search(r"^stage_counts=(\{.*\})$", raw_e2, re.M).group(1)
            )
            assert counts.get("confirmation", 0) >= 96, raw_e2[-2000:]
            assert raw_e2.count("/results/confirmation/manifest_") >= 96
            for config in ("seasonal_reg_on", "no_transfer", "transfer_only", "target_only"):
                assert f"manifest_{config}__" in raw_e2
            assert "t012-confirmation/manifest.json:finished" in raw_e2
            continue
        if row_id == "B5" and (
            committed_status[row_id], live_status[row_id]
        ) == ("pass", "fail"):
            # T-021/P0-15b: the retention run worktree must carry the frozen
            # development summary (its sha256 is a preflight input) but not the
            # 192 per-cell units of the archived T-009 matrix.  check_b5's
            # find_dev_dir returns the first candidate carrying the T-009
            # summary and then re-derives medians from units_*.csv in *that*
            # directory; the T-021 copy has a summary and no units, so the
            # probe raises.  The archive itself is untouched (the T-009
            # worktree still carries summary + units), so the supersession is
            # still verifiable.  Accept only that exact reading.
            assert live_rows["B5"]["observed"] == (
                "probe raised ValueError: No objects to concatenate"
            ), live_rows["B5"]["observed"]
            candidates = readiness._dev_candidate_dirs()
            t009 = readiness.T009_SUMMARY_SHA256
            complete = [
                cand
                for cand in candidates
                if (cand / "summary_by_config.csv").is_file()
                and _sha256(cand / "summary_by_config.csv") == t009
                and list(cand.glob("units_*.csv"))
            ]
            incomplete = [
                cand
                for cand in candidates
                if (cand / "summary_by_config.csv").is_file()
                and _sha256(cand / "summary_by_config.csv") == t009
                and not list(cand.glob("units_*.csv"))
            ]
            assert complete, "no complete T-009 development archive is visible"
            assert incomplete, "the incomplete-candidate reading did not reproduce"
            # ``find_dev_dir`` returns the FIRST candidate whose summary sha
            # matches, then check_b5 re-derives medians from units in that
            # directory.  Pin the discriminating fact: that first match is an
            # incomplete candidate (the one the preflight copy creates).  A
            # future worktree name is irrelevant; a complete candidate earlier
            # in the order would make B5 pass and red this pin.
            first_match = next(
                cand
                for cand in candidates
                if (cand / "summary_by_config.csv").is_file()
                and _sha256(cand / "summary_by_config.csv") == t009
            )
            assert not list(first_match.glob("units_*.csv")), first_match
            assert first_match in incomplete
            continue
        # Exactly one direction is allowed, and only for the rows whose input
        # is the gitignored archive (B-11): where the archive is absent the row
        # degrades pass -> decision_required and says so. An absent archive may
        # never turn a decision into a pass, nor anything into a fail.
        assert (committed_status[row_id], live_status[row_id]) == (
            "pass",
            "decision_required",
        ), f"{row_id} moved {committed_status[row_id]} -> {live_status[row_id]}"
        assert "absent" in live_rows[row_id]["observed"].lower(), (
            f"{row_id} degraded without naming the missing archive: "
            f"{live_rows[row_id]['observed']}"
        )
        expected_sha = {
            "B4": readiness.T008_SUMMARY_SHA256,
            "B5": readiness.T009_SUMMARY_SHA256,
        }.get(row_id)
        if expected_sha is not None:
            # "absent" is not evidence of absence: a broken lookup emits the
            # same string.  The archive must genuinely be invisible to a plain
            # glob before a pass may degrade.
            assert expected_sha not in _visible_development_summary_shas(), (
                f"{row_id}: the archived summary is visible by a plain glob, so the "
                "harness lookup, not the archive, is what is missing"
            )
    stable = lambda payload: [  # noqa: E731
        row for row in payload["rows"] if row["id"] not in STATE_DEPENDENT_ROWS
    ]
    assert stable(live) == stable(committed)


def test_harness_exits_one_when_any_row_fails(readiness, monkeypatch):
    """The documented contract: 0 when every row is pass/decision_required,
    1 if any row is fail. Force a single failing check and assert the code."""
    monkeypatch.setattr(
        readiness,
        "CHECKS",
        [
            (
                "X1",
                "X. forced",
                "a check that cannot pass",
                "pass",
                lambda: ("fail", "forced failure", "$ forced\nforced failure"),
            )
        ],
    )
    monkeypatch.setattr(sys, "argv", ["check.py"])
    with pytest.raises(SystemExit) as exit_info:
        readiness.main()
    assert exit_info.value.code == 1


# ---------------------------------------------------------------------------
# E. regression: --out-root outside the checkout (the fix the harness needs)
# ---------------------------------------------------------------------------


def test_run_pipeline_accepts_an_out_root_outside_the_checkout(tmp_path):
    """Before T-011 this raised ValueError from ``Path.relative_to`` and wrote
    no manifest at all, so a write-free dry-run was impossible."""
    import subprocess

    out_root = tmp_path / "pipeline"  # outside ROOT on purpose
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "fixed_case_studies" / "run_pipeline.py"),
            "--study",
            "stocks",
            "--dry-run",
            "--out-root",
            str(out_root),
            "--run-id",
            "test-out-root",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads((out_root / "test-out-root" / "manifest.json").read_text())
    assert manifest["dry_run"] is True
    assert manifest["status"] == "dry_run"
    assert manifest["ok"] is False
    assert manifest["executed_stages"] == 0
    assert manifest["outputs"] == {}
    assert [s["stage"] for s in manifest["stages"]] == [
        "fetch",
        "development",
        "baselines",
        "report",
        "leaderboard",
    ]
    assert Path(manifest["stages"][0]["progress_file"]).is_absolute()


# ---------------------------------------------------------------------------
# F. the runbook commands must plan the stages they claim (RV-015 F-16-1)
# ---------------------------------------------------------------------------


def _plan_run_pipeline(tmp_path: Path, args: list[str], run_id: str) -> dict:
    """Run one ``run_pipeline.py`` command with ``--dry-run`` and return its plan."""
    import subprocess

    out_root = tmp_path / run_id
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "fixed_case_studies" / "run_pipeline.py"),
            *args,
            "--dry-run",
            "--out-root",
            str(out_root),
            "--run-id",
            run_id,
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads((out_root / run_id / "manifest.json").read_text())
    assert manifest["dry_run"] is True
    assert manifest["executed_stages"] == 0
    return manifest


@pytest.mark.parametrize("name", ["protocol-complete", "narrower"])
def test_f1_runbook_commands_plan_the_stages_they_claim(tmp_path, readiness, name):
    """The RV-015 F-16-1 defect: the printed commands omitted the approval flag,
    so the same ``--stages`` list planned nothing and exited 0.

    The vectors are read from ``check.py`` itself (not re-typed here), so
    dropping the flag from ``F1_PROTOCOL_COMPLETE``/``F1_NARROW`` makes this
    test red as well as F1.
    """
    args, expected = {
        "protocol-complete": (
            readiness.F1_PROTOCOL_COMPLETE,
            readiness.F1_PROTOCOL_COMPLETE_STAGES,
        ),
        "narrower": (readiness.F1_NARROW, ["confirmation"]),
    }[name]
    assert "--allow-confirmation" in args, "the printed command would plan zero stages"
    manifest = _plan_run_pipeline(tmp_path, list(args), "test-f1")
    assert [s["stage"] for s in manifest["stages"]] == list(expected)


def test_f1_printed_commands_carry_the_approval_flag():
    """Guard the defect one level up: any ``run_pipeline.py`` command line in
    the F1 evidence that plans confirmation stages must pass the flag."""
    text = (BUNDLE / "evidence" / "F1.txt").read_text()
    printed = [
        ln.strip()
        for ln in text.splitlines()
        if "run_pipeline.py" in ln and "confirmation" in ln and not ln.startswith("$")
    ]
    assert printed, "F1 evidence prints no run_pipeline command"
    for line in printed:
        assert "--allow-confirmation" in line, f"printed command would plan zero stages: {line}"
    # and the evidence records the plan each printed command produced
    plans = [
        ast.literal_eval(ln.split("planned_stages=", 1)[1])
        for ln in text.splitlines()
        if "planned_stages=" in ln
    ]
    assert plans == [
        ["confirmation", "baselines_confirmation", "report_confirmation", "leaderboard_confirmation"],
        ["confirmation"],
    ]


# ---------------------------------------------------------------------------
# G. the harness itself must work from the git root and must not pass a
#    failed scan (RV-015 critic findings 1 and 3)
# ---------------------------------------------------------------------------


def test_main_checkout_is_the_git_root_when_run_from_the_git_root(readiness, monkeypatch):
    """Before the fix, ``main_checkout()`` routed the git output through
    ``run()``, whose normalisation turns the checkout path into ``<repo>``; from
    the main checkout (or a fresh clone) it returned the relative literal
    ``<repo>`` and every archive lookup scanned a nonexistent path."""
    main = readiness.main_checkout()
    assert main.is_absolute(), main
    assert (main / "fixed_case_studies").is_dir(), main
    monkeypatch.setattr(readiness, "ROOT", main)
    assert readiness.main_checkout() == main


def test_e1_fails_when_the_scan_itself_fails(readiness, monkeypatch):
    """E1 used to pass whenever the find printed no results/confirmation line,
    even if the find exited 1 because a root does not exist."""
    monkeypatch.setattr(
        readiness,
        "run",
        lambda *args, **kwargs: (1, "find: '<repo>': No such file or directory"),
    )
    status, observed, raw = readiness.check_e1()
    assert status == "fail", observed
    assert "exit_code=1" in raw
    assert "scan_ok=False" in raw


# ---------------------------------------------------------------------------
# H. scope: smart_home has no confirmation stage (RV-016 R1)
# ---------------------------------------------------------------------------


def test_smart_home_has_no_confirmation_stage_and_is_retrospective():
    """The pending gate covers the stocks confirmation only.

    The smart-home study has no independent confirmation data and labels every
    output retrospective; its pipeline plan has five stages and none of them
    is a confirmation stage. A future change that adds one, or that deletes
    the retrospective labelling, must revisit the gate scope deliberately.
    """
    rp = _load(ROOT / "fixed_case_studies" / "run_pipeline.py", "_test_run_pipeline_g2")
    stages = rp.smart_home_stages("full")
    assert [s.name for s in stages] == [
        "fetch",
        "main",
        "baselines",
        "report",
        "leaderboard",
    ]
    assert not any(
        "confirmation" in part
        for s in stages
        for part in [s.name, s.script, *s.args]
    )

    config = (ROOT / "fixed_case_studies" / "smart_home" / "config.py").read_text()
    assert "no independent confirmation data" in config
    assert "retrospective development" in config

    section = (
        (ROOT / "fixed_case_studies" / "README.md")
        .read_text()
        .split("### 5.2 Smart home")[1]
        .split("### 5.3")[0]
    )
    assert "All outputs are labelled `retrospective`." in section
    assert "confirmation" not in section.lower()

    evidence = (BUNDLE / "evidence" / "G2.txt").read_text()
    assert "confirmation_stage_planned=False" in evidence
    assert "retrospective development" in evidence
