"""Readiness harness for the frozen stocks confirmation protocol (T-011 / B-04a).

This script answers one question and nothing else:

    given the code and artifacts at this commit, would the frozen
    confirmation stage (``fixed_case_studies/stocks/03_run_confirmation.py``)
    score the frozen 24 origins against exactly the configuration the
    protocol documents -- and if not, what is the smallest thing a human
    has to decide before it can?

It is **read-only, offline and deterministic**: it never fits a model, never
downloads data, never writes under a ``results`` directory, never edits a
frozen file, and it writes nothing at all unless ``--write`` is passed.
``--write`` regenerates ``READINESS.json``, ``READINESS.md``, ``evidence/*``,
``MANIFEST.json`` and ``SHA256SUMS``; ``READINESS.json`` is byte-identical
across runs in the same state (same commit, same on-disk data directory).

Usage
-----
    uv run python fixed_case_studies/confirmation_readiness/check.py            # table to stdout
    uv run python fixed_case_studies/confirmation_readiness/check.py --write     # regenerate the bundle
    uv run python fixed_case_studies/confirmation_readiness/check.py --only A3   # one check + its evidence

Exit code: 0 when every row is ``pass`` or ``decision_required``; 1 if any
row is ``fail``.

Status vocabulary
-----------------
``pass``              the frozen fact was re-derived and matches.
``decision_required``  the fact is re-derived and does **not** match, or it
                      cannot be established without an action this task is
                      forbidden to take (a network fetch, an approval).  A
                      human decision is named in ``GATE_REQUEST.md``.
``fail``              the readiness path is broken in a way no decision
                      settles; ``check.py`` exits 1.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = Path(__file__).resolve().parent
EVIDENCE = BUNDLE / "evidence"
PROTOCOL = ROOT / "fixed_case_studies" / "protocol"
CONFIRMATION_SCRIPT = ROOT / "fixed_case_studies" / "stocks" / "03_run_confirmation.py"
PIPELINE = ROOT / "fixed_case_studies" / "run_pipeline.py"

BASE_SHA = "f6371bcf3476b1fc0ff3f4a19eb2d7df5ba6f458"
BRANCH = "work/T-011-b04-readiness"

#: sha256 of the archived T-008 / T-009 development summaries, recorded in the
#: brief and re-derived here.  A different value is a finding, never a silent
#: acceptance: the archived matrices live outside git (B-11), so the hash is
#: the only identity a fresh clone can check.
T008_SUMMARY_SHA256 = "34d7d07370d9b8d9027313a420619b3e19e15baf7f344a6cd5265f338b72ee6c"
T009_SUMMARY_SHA256 = "621c0ed3d7335df387a85b5e013b0bcbb1cbac40b086053088f033245c59b787"

#: REPORT.md:461 discloses these pre/post-T-009 medians; they are re-derived
#: from the per-cell units CSVs below, not copied from the prose.
SUPERSESSION = (
    ("seasonal_reg_on", 1.2003, 1.2511),
    ("tight_fs_shrinkage", 1.1934, 1.2005),
    ("main", 1.2594, 1.2548),
)

#: README.md §4.1 documents this field vector for the frozen stocks
#: configuration.  ``src`` is the README line that states the value.
README_FROZEN_VECTOR = (
    ("n_changepoints", 25, 273),
    ("delta_side", "right", 274),
    ("slope_sd", 5.0, 275),
    ("intercept_sd", 5.0, 275),
    ("beta_sd", 5.0, 276),
    ("lt_pool", "partial", 277),
    ("lt_shrinkage", 100, 277),
    ("fs_pool", "partial", 278),
    ("fs_shrinkage", 100, 278),
    ("yearly_order", 6, 279),
    ("weekly_order", 3, 279),
    ("tune_method", "prior_from_idata", 280),
    ("lt_loss_factor", 1.0, 281),
    ("fs_loss_factor", 0.0, 282),
)

#: Guard order actually implemented in ``main()``, identified by source
#: markers.  ``C7`` proves the order from the source and compares it with the
#: module docstring; a docstring-only correction follows when they disagree.
GUARD_MARKERS = (
    ("--confirmation-approved", "approval flag"),
    ("load_confirmation_origins", "frozen-origins hash"),
    ("Origins not in the frozen", "origins membership"),
    ("Missing development summary", "development summary"),
    ("resolve_configs(args)", "config set"),
)

#: DEVICE_BENCHMARK.md:39 and §Results (committed at the base SHA).
BENCH_NUTS_SOURCE_300 = 10.98  # s, nutpie, 300 draws + 300 tune, 2 chains
BENCH_NUTS_DRAWS = 600

TMP_ROOTS: list[str] = []


# ---------------------------------------------------------------------------
# plumbing
# ---------------------------------------------------------------------------


def norm(text: str) -> str:
    """Strip machine-specific paths so the evidence is checkout-independent."""
    out = str(text)
    for tmp in TMP_ROOTS:
        out = out.replace(tmp, "<tmp>")
        try:
            out = out.replace(os.path.realpath(tmp), "<tmp>")
        except OSError:
            pass
    return out.replace(str(ROOT), "<repo>")


def rel(path: Path | str) -> str:
    """Checkout-independent label. Ordered replacement, never a set: set
    iteration order depends on the hash seed and would make the evidence --
    and therefore READINESS.json -- differ between runs."""
    out = str(path)
    main = str(main_checkout())
    if main != str(ROOT):
        out = out.replace(str(ROOT), "<worktree>")
    return out.replace(main, "<repo>")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None) -> tuple[int, str]:
    """Run a command and return (exit code, combined output), path-normalised."""
    full_env = os.environ.copy()
    full_env.setdefault("JAX_PLATFORMS", "cpu")
    full_env.setdefault("PYTHONHASHSEED", "0")
    if env:
        full_env.update(env)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd or ROOT),
        capture_output=True,
        text=True,
        env=full_env,
        timeout=600,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, norm(out.strip())


def git(*args: str) -> str:
    rc, out = run(["git", *args])
    if rc != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out}")
    return out


def py(script: str, *, cwd: Path | None = None) -> tuple[int, str]:
    """Run a snippet in this interpreter (the project venv under ``uv run``)."""
    return run([sys.executable, "-c", script], cwd=cwd)


def tmpdir() -> Path:
    d = Path(tempfile.mkdtemp(prefix="t011-"))
    TMP_ROOTS.append(str(d))
    return d


def excerpt(path: str, addresses: str) -> str:
    """A line-numbered excerpt of ``path``, produced by the command it prints.

    ``addresses`` is the whole sed program (``'251,253p'``, ``'142p;147p'``).
    The block is the literal stdout of
    ``nl -ba -w1 -s: <path> | sed -n '<addresses>'``, so replaying the printed
    command reproduces the recorded ``NNN:<text>`` lines exactly.  Earlier
    evidence hand-typed those lines under a bare ``sed -n '<range>p'``
    command (which prints no line numbers) and drifted from the files it
    cited; RV-018 R1 rejected that class.  ``tests/test_confirmation_readiness.py``
    re-checks every recorded ``NNN:`` excerpt against the file at the head.
    """
    command = f"nl -ba -w1 -s: {path} | sed -n '{addresses}'"
    rc, out = run(["bash", "-c", command])
    if rc != 0:
        raise RuntimeError(f"line excerpt failed for {path} {addresses}: {out}")
    if not out:
        raise RuntimeError(f"line excerpt for {path} {addresses} is empty")
    return f"$ {command}\n{out}"


def grep_excerpt(path: str, pattern: str) -> str:
    """The literal stdout of ``grep -n '<pattern>' <path>``."""
    command = f"grep -n '{pattern}' {path}"
    rc, out = run(["bash", "-c", command])
    if rc != 0:
        raise RuntimeError(f"grep excerpt failed for {path} {pattern!r}: {out}")
    return f"$ {command}\n{out}"


def sha256sum_excerpt(path: str) -> str:
    """The literal stdout of ``sha256sum <path>`` (a two-space separator)."""
    return f"$ sha256sum {path}\n{sha256_file(ROOT / path)}  {path}"


def head_sha() -> str:
    try:
        return git("rev-parse", "HEAD")
    except RuntimeError:
        return "unknown"


def main_checkout() -> Path:
    """The checkout that owns ``.git``.

    This harness normally runs from a task worktree, while the archived run
    data (``.pi/state/worktrees/**``) and the canonical data directory live in
    the main checkout. ``--git-common-dir`` is the same for a worktree and its
    main checkout, so its parent is stable from both.

    The git call deliberately bypasses :func:`run`: that helper normalises the
    checkout path to ``<repo>``, so going through it made this function return
    the literal relative ``<repo>`` whenever the harness ran from the git root
    (main checkout or fresh clone), and E1 then scanned a nonexistent path
    (RV-015 critic finding 3).
    """
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return ROOT
    common = proc.stdout.strip()
    if proc.returncode != 0 or not common:
        return ROOT
    common_dir = Path(common)
    return common_dir.parent if common_dir.name == ".git" else common_dir


def worktree_roots() -> list[Path]:
    base = main_checkout() / ".pi" / "state" / "worktrees"
    return sorted(p for p in base.glob("*") if p.is_dir()) if base.is_dir() else []


def checkouts() -> list[Path]:
    """Every checkout on this machine that may carry run data, canonical first."""
    main = main_checkout()
    out = [ROOT] if ROOT != main else []
    return [main, *out, *worktree_roots()]


def state_roots() -> list[Path]:
    """Every directory whose content must be identical before/after a check."""
    roots: list[Path] = []
    for base in checkouts():
        studies = base / "fixed_case_studies"
        if not studies.is_dir():
            continue
        for cand in sorted(studies.glob("**/results*")):
            if cand.is_dir() and "__pycache__" not in cand.parts:
                roots.append(cand)
    return roots


def digest_state(roots: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    main = str(main_checkout())
    for root in roots:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel = str(p).replace(main, "<repo>").replace(str(ROOT), "<repo>")
                st = p.stat()
                out[rel] = f"{st.st_size}:{st.st_mtime_ns}"
    return out


# ---------------------------------------------------------------------------
# check rows
# ---------------------------------------------------------------------------


@dataclass
class Row:
    id: str
    group: str
    description: str
    expected: str
    status: str
    observed: str
    raw: str
    evidence: str = ""

    def command(self) -> str:
        return (
            "cd $(git rev-parse --show-toplevel) && uv run python "
            f"fixed_case_studies/confirmation_readiness/check.py --only {self.id}"
        )

    def render(self) -> str:
        return (
            f"$ {self.command()}\n"
            f"# check {self.id} ({self.group}): {self.description}\n"
            f"{self.raw}\n"
            f"--> status: {self.status}\n"
        )


REGISTRY: list[Row] = []


def register(row: Row) -> Row:
    REGISTRY.append(row)
    return row


# --- A. frozen origins -----------------------------------------------------


def check_a1() -> tuple[str, str, str]:
    path = PROTOCOL / "CONFIRMATION_ORIGINS.csv"
    sidecar = (PROTOCOL / "CONFIRMATION_ORIGINS.sha256").read_text().strip()
    digest = sha256_file(path)
    expected = sidecar.split()[0]
    raw = (
        "$ sha256sum fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv\n"
        f"{digest}  fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv\n"
        "$ cat fixed_case_studies/protocol/CONFIRMATION_ORIGINS.sha256\n"
        f"{sidecar}\n"
        f"computed={digest}\nsidecar={expected}\nequal={digest == expected}"
    )
    status = "pass" if digest == expected else "fail"
    return status, f"sha256(csv) == sidecar ({digest})", raw


def check_a2() -> tuple[str, str, str]:
    path = PROTOCOL / "CONFIRMATION_ORIGINS.csv"
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
        fh.seek(0)
        header = fh.readline().strip()
    origins = [r["origin"] for r in rows]
    from pandas import date_range  # noqa: PLC0415 - only this check needs it

    wanted = [d.strftime("%Y-%m-%d") for d in date_range("2023-01-01", "2024-12-01", freq="MS")]
    cols = {
        "horizon_days": {r["horizon_days"] for r in rows},
        "window_days": {r["window_days"] for r in rows},
        "universe_rule": {r["universe_rule"] for r in rows},
        "min_train_obs": {r["min_train_obs"] for r in rows},
        "context": {r["context"] for r in rows},
    }
    dupes = sorted({o for o in origins if origins.count(o) > 1})
    gaps = [o for o in wanted if o not in origins]
    extra = [o for o in origins if o not in wanted]
    values_ok = (
        cols["horizon_days"] == {"365"}
        and cols["window_days"] == {"91"}
        and cols["universe_rule"] == {"members_at_origin"}
        and cols["min_train_obs"] == {"50"}
        and cols["context"] == {"^GSPC"}
    )
    ok = (
        header == "origin,horizon_days,window_days,universe_rule,min_train_obs,context"
        and len(rows) == 24
        and not dupes
        and not gaps
        and not extra
        and origins == wanted
        and values_ok
    )
    raw_lines = ["$ cat fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv", header]
    raw_lines += [",".join(r[h] for h in header.split(",")) for r in rows]
    raw_lines += [
        f"rows={len(rows)}",
        f"first={origins[0]} last={origins[-1]}",
        f"monthly_consecutive={origins == wanted}",
        f"duplicates={dupes}",
        f"gaps={gaps}",
        f"unexpected={extra}",
        "column_values=" + json.dumps({k: sorted(v) for k, v in cols.items()}, sort_keys=True),
    ]
    status = "pass" if ok else "fail"
    observed = (
        f"{len(rows)} rows {origins[0]}..{origins[-1]} monthly, "
        "horizon=365 window=91 members_at_origin min_train_obs=50 context=^GSPC, "
        f"{len(dupes)} duplicates, {len(gaps)} gaps"
    )
    return status, observed, "\n".join(raw_lines)


def check_a3() -> tuple[str, str, str]:
    tmp = tmpdir()
    src = PROTOCOL
    dst = tmp / "protocol"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    line = (
        f"import sys; sys.path.insert(0, r'{ROOT}');"
        "from pathlib import Path;"
        "from fixed_case_studies import common;"
        f"df = common.load_confirmation_origins(Path(r'{src}'));"
        "print('loaded rows=%d cols=%s' % (len(df), list(df.columns)));"
        "print('origin dtype=%s first=%s last=%s' % (df['origin'].dtype, df['origin'].min().date(), df['origin'].max().date()))"
    )
    rc_ok, out_ok = py(line)
    tampered = dst / "CONFIRMATION_ORIGINS.csv"
    with open(tampered, "a") as fh:
        fh.write("2025-01-01,365,91,members_at_origin,50,^GSPC\n")
    bad_line = "\n".join(
        [
            f"import sys; sys.path.insert(0, r'{ROOT}')",
            "from pathlib import Path",
            "from fixed_case_studies import common",
            "try:",
            f"    common.load_confirmation_origins(Path(r'{dst}'))",
            "except Exception as err:",
            "    print('tampered ->', type(err).__name__ + ':', err)",
        ]
    )
    rc_bad, out_bad = py(bad_line)
    rejected = "hash mismatch" in out_bad
    status = "pass" if (rc_ok == 0 and "loaded rows=24" in out_ok and rejected) else "fail"
    raw = "\n".join(
        [
            "$ python -c \"<load fixed_case_studies/protocol>\"",
            out_ok,
            "$ cp -r fixed_case_studies/protocol <tmp>/protocol && echo '2025-01-01,...' >> <tmp>/protocol/CONFIRMATION_ORIGINS.csv",
            "$ python -c \"<load <tmp>/protocol>\"",
            out_bad,
            f"rejected_with_hash_mismatch={rejected}",
            "frozen_file_untouched_sha256=" + sha256_file(src / "CONFIRMATION_ORIGINS.csv"),
        ]
    )
    return status, f"loads 24 rows; tampered copy raises 'hash mismatch' ({rejected})", raw


def check_a4() -> tuple[str, str, str]:
    lines: list[str] = []
    commits: list[str] = []
    for name in ("CONFIRMATION_ORIGINS.csv", "CONFIRMATION_ORIGINS.sha256"):
        rel = f"fixed_case_studies/protocol/{name}"
        lines.append(f'$ git log --format="%H %ad %s" --date=short -- {rel}')
        out = git("log", "--format=%H %ad %s", "--date=short", "--", rel)
        lines.append(out)
        commits.append(out.strip())
        n = len([ln for ln in out.splitlines() if ln.strip()])
        lines.append(f"commits_touching_{name}={n}")
    same = commits[0] == commits[1] and len(commits[0].splitlines()) == 1
    status = "pass" if same else "fail"
    freeze = commits[0].split(" ")[0]
    return status, f"one freeze commit for both files ({freeze[:7]}): {same}", "\n".join(lines)


# --- B. frozen configuration and development evidence ----------------------


def selected_fields() -> dict:
    sys.path.insert(0, str(ROOT))
    from dataclasses import asdict  # noqa: PLC0415

    from fixed_case_studies.stocks import config as cfg  # noqa: PLC0415

    if cfg.SELECTED_CONFIG not in cfg.CONFIGS:
        raise KeyError(f"SELECTED_CONFIG={cfg.SELECTED_CONFIG!r} not in CONFIGS")
    return asdict(cfg.CONFIGS[cfg.SELECTED_CONFIG])


#: The two commands B1 prints above its transcript.  Both are concrete: they
#: contain no ``<...>`` placeholder, so
#: ``tests/test_confirmation_readiness.py::test_concrete_python_c_commands_replay_to_the_recorded_block``
#: runs them and compares their stdout with the recorded block (RV-019 R1).
B1_CONFIG_CODE = (
    "from dataclasses import asdict; "
    "from fixed_case_studies.stocks import config as cfg; "
    "print('SELECTED_CONFIG=' + cfg.SELECTED_CONFIG); "
    "print('in_CONFIGS=%s  n_configs=%d' % (cfg.SELECTED_CONFIG in cfg.CONFIGS, len(cfg.CONFIGS))); "
    "print('FINALIST_PAIRS=%r' % (cfg.FINALIST_PAIRS,)); "
    "print('field_vector:'); "
    "[print('  %s=%r' % kv) for kv in sorted(asdict(cfg.CONFIGS[cfg.SELECTED_CONFIG]).items())]"
)
B1_BUILDER_CODE = (
    "from fixed_case_studies.stocks import config as cfg; "
    "from fixed_case_studies.stocks.runner import build_target_model; "
    "m = build_target_model(cfg.CONFIGS[cfg.SELECTED_CONFIG]); t, s = m.left, m.right; "
    "print('builder_vector (read from runner.build_target_model):'); "
    "print('  delta_side=%r' % t.delta_side); "
    "print('  slope_sd=%r' % t.slope_sd); "
    "print('  intercept_sd=%r' % t.intercept_sd); "
    "print('  beta_sd=%r' % s.left.beta_sd); "
    "print('  yearly_order=%r' % s.left.series_order); "
    "print('  weekly_order=%r' % s.right.series_order); "
    "print('  weekly_beta_sd=%r' % s.right.beta_sd)"
)


def _run_python_c(code: str) -> list[str]:
    """Run a ``python -c`` transcript command with this interpreter.

    B1's recorded block is the literal stdout of the command printed above it,
    so a hand-shaped block cannot survive: the harness prints whatever the
    command really prints (RV-019 R1).
    """
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"python -c transcript command failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout.splitlines()


BUILDER_KEYS = (
    "delta_side",
    "slope_sd",
    "intercept_sd",
    "beta_sd",
    "yearly_order",
    "weekly_order",
)


def builder_vector() -> dict:
    """The six values ``runner.build_target_model`` hard-codes, read back from
    the model it builds.

    Reading the built components instead of restating the literals means a
    builder edit moves B1/B2 rather than silently diverging from the recorded
    vector (RV-019 R1; residual risk 7 of the prior review).
    """
    sys.path.insert(0, str(ROOT))
    from fixed_case_studies.stocks import config as cfg  # noqa: PLC0415
    from fixed_case_studies.stocks.runner import build_target_model  # noqa: PLC0415

    model = build_target_model(cfg.CONFIGS[cfg.SELECTED_CONFIG])
    trend, seasonal = model.left, model.right
    yearly, weekly = seasonal.left, seasonal.right
    vector = {
        "delta_side": trend.delta_side,
        "slope_sd": trend.slope_sd,
        "intercept_sd": trend.intercept_sd,
        "beta_sd": yearly.beta_sd,
        "yearly_order": yearly.series_order,
        "weekly_order": weekly.series_order,
    }
    if float(vector["beta_sd"]) != float(weekly.beta_sd):
        raise RuntimeError(
            "runner.build_target_model gives yearly beta_sd="
            f"{vector['beta_sd']!r} but weekly beta_sd={weekly.beta_sd!r}"
        )
    return vector


def code_vector() -> dict:
    """The effective frozen vector: StockConfig fields plus the six values the
    target builder hard-codes (README documents both)."""
    v = selected_fields()
    builder = builder_vector()
    v.update({key: builder[key] for key in BUILDER_KEYS})
    return v


def check_b1() -> tuple[str, str, str]:
    sys.path.insert(0, str(ROOT))

    v = code_vector()
    raw = [
        f'$ python -c "{B1_CONFIG_CODE}"',
        *_run_python_c(B1_CONFIG_CODE),
        f'$ python -c "{B1_BUILDER_CODE}"',
        *_run_python_c(B1_BUILDER_CODE),
    ]
    return "pass", f"SELECTED_CONFIG={v['name']} is one key of CONFIGS; full field vector recorded", "\n".join(raw)


def check_b2() -> tuple[str, str, str]:
    v = code_vector()
    config_fields = selected_fields()
    lines = [
        "$ # README.md §4.1 / §3.4 frozen vector vs the effective vector (StockConfig + runner.build_target_model)",
        "field                     documented(README)      effective vector        match  readme_line",
        "note: delta_side, slope_sd, intercept_sd, beta_sd, yearly_order and weekly_order are",
        "note: hard-coded in runner.build_target_model, not in StockConfig; a builder edit moves those rows.",
    ]
    mismatches: list[str] = []
    for name, documented, line_no in README_FROZEN_VECTOR:
        actual = v.get(name, "<absent>")
        source = "StockConfig" if name in config_fields else "runner.build_target_model"
        same = str(actual) == str(documented) or (
            isinstance(documented, float) and isinstance(actual, (int, float)) and float(actual) == documented
        )
        if not same:
            mismatches.append(
                f"{name} (README.md:{line_no} documents {documented!r}, {source} has {actual!r})"
            )
        lines.append(f"{name:<25} {str(documented):<23} {str(actual):<23} {str(same):<6} README.md:{line_no}")
    lines += [
        excerpt("fixed_case_studies/README.md", "142p;147p"),
        excerpt("fixed_case_studies/stocks/config.py", "251,253p"),
        f"mismatch_count={len(mismatches)}",
        *[f"mismatch: {m}" for m in mismatches],
        "resolution_R1_amend_selection=SELECTED_CONFIG := 'main' (fs_loss_factor 0) -> protocol amendment, "
        "confirmation scores main (development median 1.2548) instead of seasonal_reg_on (1.2511)",
        "resolution_R2_correct_readme=state that the frozen/selected configuration is seasonal_reg_on "
        "(fs_loss_factor 1) and that README §4.1's fs_loss_factor=0 row describes main -> docs-only, "
        "confirmation scores seasonal_reg_on",
        "neither_resolution_applied_here=True",
    ]
    status = "pass" if not mismatches else "decision_required"
    observed = (
        "README §4.1 vector == the effective vector on every field"
        if not mismatches
        else "README §4.1/§3.4 describe `main` as the frozen/proposed model; "
        f"{len(mismatches)} field disagrees: {mismatches[0]}"
    )
    return status, observed, "\n".join(lines)


def _resolve_default() -> list[str]:
    sys.path.insert(0, str(ROOT))
    from types import SimpleNamespace  # noqa: PLC0415

    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("_conf_entry", CONFIRMATION_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.resolve_configs(SimpleNamespace(configs=None))


def check_b3() -> tuple[str, str, str]:
    sys.path.insert(0, str(ROOT))
    from fixed_case_studies.stocks import config as cfg  # noqa: PLC0415

    default = _resolve_default()
    n_main = len(cfg.MAIN_MATRIX)
    contradict = list(default) != list(cfg.MAIN_MATRIX)
    conf_lines = CONFIRMATION_SCRIPT.read_text().splitlines()
    default_line = next(i for i, line in enumerate(conf_lines, 1) if "return args.configs" in line)
    raw = [
        excerpt("fixed_case_studies/stocks/config.py", "259,269p"),
        "$ grep -n 'return args.configs' fixed_case_studies/stocks/03_run_confirmation.py",
        f"{default_line}:{conf_lines[default_line - 1]}",
        f"resolve_configs(--configs omitted) = {default}",
        f"MAIN_MATRIX                          = {list(cfg.MAIN_MATRIX)}",
        f"disagree={contradict}",
        f"cells_default={24 * len(default)}  cells_MAIN_MATRIX={24 * n_main}",
        "consequence_default: 05_report.py:120-124 pairs (SELECTED_CONFIG, 'no_transfer') per stage; "
        "with one config paired_transfer_comparison returns an empty frame (no units) and 05_report.py "
        "still writes paired_confirmation.csv/.json with n_paired_units=0 and note 'one of the configs "
        "is missing; run both first' (common.py:648-667), so a zero-unit comparison record exists rather "
        "than a paired comparison.",
        "consequence_MAIN_MATRIX: the paired finalist comparison runs on confirmation too "
        f"({n_main} configs x 24 origins = {24 * n_main} cells).",
        "option_1_one_config=current code, 24 cells, paired confirmation comparison unavailable",
        "option_2_selected_plus_no_transfer=48 cells, FINALIST_PAIRS[0] computable on confirmation",
        "option_8_MAIN_MATRIX=192 cells, both FINALIST_PAIRS computable (transfer_only and target_only included)",
        "neither_option_applied_here=True",
    ]
    return (
        "decision_required" if contradict else "pass",
        f"03_run_confirmation.py defaults to {default} but config.py:259 documents MAIN_MATRIX "
        f"({n_main} configs) on 'development + confirmation'" if contradict else "default == MAIN_MATRIX",
        "\n".join(raw),
    )


def _dev_candidate_dirs() -> list[Path]:
    return [c for c in (base / "fixed_case_studies" / "stocks" / "results" / "development" for base in checkouts()) if c.is_dir()]


def find_dev_dir(want_sha: str) -> tuple[Path | None, list[tuple[str, str]]]:
    census: list[tuple[str, str]] = []
    for cand in _dev_candidate_dirs():
        summary = cand / "summary_by_config.csv"
        sha = sha256_file(summary) if summary.is_file() else "absent"
        census.append((rel(cand), sha))
        if sha == want_sha:
            return cand, census
    return None, census


def check_b4() -> tuple[str, str, str]:
    dev, census = find_dev_dir(T008_SUMMARY_SHA256)
    # A probe, not a replayable command: the archive paths are machine-specific
    # and labelled relative to this checkout, so no literal `sha256sum` line
    # would reproduce them.  The lines use sha256sum's `<hash>  <path>` shape.
    lines = ["$ # probe: sha256 of every visible development summary, labelled per checkout"]
    lines += [f"  {path}  summary_sha256={sha}" for path, sha in census]
    if dev is None:
        lines += [
            f"expected_T008_summary_sha256={T008_SUMMARY_SHA256}",
            "NOT_FOUND: no checkout on this machine carries the archived T-008 development matrix "
            "(fixed_case_studies/**/results/ is gitignored -- B-11). The hash cannot be re-derived here.",
        ]
        return "decision_required", "archived T-008 matrix absent (B-11); recorded hash unverifiable here", "\n".join(lines)
    manifests = sorted(dev.glob("manifest_*.json"))
    lines.append("$ # probe: sha256 of every cell manifest in the T-008 development directory")
    lines += [f"{sha256_file(m)}  manifest_{m.name[len('manifest_'):]}" for m in manifests]
    stages, commits, configs, origins = set(), set(), set(), set()
    for m in manifests:
        d = json.loads(m.read_text())
        stages.add(d.get("stage"))
        commits.add(str(d.get("commit")))
        configs.add(d.get("config"))
        origins.add(d.get("origin"))
    sys.path.insert(0, str(ROOT))
    from fixed_case_studies.stocks import config as cfg  # noqa: PLC0415

    sel_present = cfg.SELECTED_CONFIG in configs
    ok = (
        len(manifests) == 192
        and stages == {"development"}
        and configs == set(cfg.MAIN_MATRIX)
        and len(origins) == 24
        and sel_present
        and sha256_file(dev / "summary_by_config.csv") == T008_SUMMARY_SHA256
    )
    lines += [
        f"manifests={len(manifests)} stages={sorted(stages)} configs={len(configs)} origins={len(origins)}",
        f"manifest_commits={sorted(commits)}",
        f"SELECTED_CONFIG={cfg.SELECTED_CONFIG} present_in_development_matrix={sel_present}",
        f"summary_sha256={sha256_file(dev / 'summary_by_config.csv')} expected={T008_SUMMARY_SHA256} "
        f"match={sha256_file(dev / 'summary_by_config.csv') == T008_SUMMARY_SHA256}",
    ]
    return "pass" if ok else "fail", f"T-008 matrix: 192 manifests, 8 configs x 24 origins, summary sha256 matches", "\n".join(lines)


def _median_from_units(dev: Path) -> dict[str, tuple[float, int]]:
    import pandas as pd  # noqa: PLC0415

    frames = [pd.read_csv(p) for p in sorted(dev.glob("units_*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    g = df.groupby("config")["rel_mae"]
    return {name: (float(s.median()), int(s.count())) for name, s in g}


def check_b5() -> tuple[str, str, str]:
    t008, _ = find_dev_dir(T008_SUMMARY_SHA256)
    t009, _ = find_dev_dir(T009_SUMMARY_SHA256)
    lines = ["$ # re-derive each config median from the per-cell units_*.csv, then compare with summary_by_config.csv"]
    if t008 is None or t009 is None:
        lines.append(f"T008_present={t008 is not None} T009_present={t009 is not None}; supersession cannot be re-derived here (B-11)")
        return "decision_required", "archived T-008/T-009 matrices absent (B-11); supersession unverifiable here", "\n".join(lines)
    med008 = _median_from_units(t008)
    med009 = _median_from_units(t009)
    lines.append(f"T008 units_files={len(list(t008.glob('units_*.csv')))} rows={sum(v[1] for v in med008.values())}")
    lines.append(f"T009 units_files={len(list(t009.glob('units_*.csv')))} rows={sum(v[1] for v in med009.values())}")
    lines.append("config                 pre_T008  post_T009  delta      disclosed(REPORT.md:461)")
    ok = True
    disclosed = {name: (a, b) for name, a, b in SUPERSESSION}
    for name in sorted(med008):
        pre, post = med008[name][0], med009[name][0]
        exp = disclosed.get(name)
        note = f"{exp[0]:.4f} -> {exp[1]:.4f}" if exp else "-"
        lines.append(f"{name:<22} {pre:.6f}  {post:.6f}  {post - pre:+.6f}  {note}")
        if exp:
            ok = ok and round(pre, 4) == round(exp[0], 4) and round(post, 4) == round(exp[1], 4)
    lines += [
        f"T008_summary_sha256={sha256_file(t008 / 'summary_by_config.csv')}",
        f"T009_summary_sha256={sha256_file(t009 / 'summary_by_config.csv')}",
        "disclosed_three_pairs_reproduce=" + str(ok),
        grep_excerpt(
            "fixed_case_studies/prior_selection/REPORT.md",
            "The regenerated leaderboard moves several stocks configs",
        ),
        "NOTE the prose paragraph quotes the leaderboard aggregate (median of per-origin medians): "
        "for `main` it says 1.251 -> 1.255, while the pooled per-unit median re-derived here is "
        "1.259418 -> 1.254808. Two different statistics of the same runs; the 4-decimal values compared "
        "above are the pooled medians recorded with this task and in summary_by_config.csv.",
    ]
    return (
        "pass" if ok else "fail",
        "the three recorded pre/post-T-009 pooled medians reproduce to 4 decimals from the per-cell units files "
        "(seasonal_reg_on 1.2003->1.2511, tight_fs_shrinkage 1.1934->1.2005, main 1.2594->1.2548); "
        "the REPORT.md prose quotes the leaderboard aggregate, disclosed in the transcript",
        "\n".join(lines),
    )


# --- C. entry-point guards and plan ----------------------------------------


def check_c1() -> tuple[str, str, str]:
    rc, out = run([sys.executable, "fixed_case_studies/stocks/03_run_confirmation.py"])
    refused = rc != 0 and "Refusing to score confirmation without --confirmation-approved" in out
    raw = (
        "$ python fixed_case_studies/stocks/03_run_confirmation.py\n"
        f"{out}\n"
        f"exit_code={rc}\nrefused={refused}"
    )
    return "pass" if refused else "fail", f"no --confirmation-approved -> refusal (exit {rc})", raw


def check_c2() -> tuple[str, str, str]:
    tmp = tmpdir()
    dst = tmp / "protocol"
    shutil.copytree(PROTOCOL, dst, ignore=shutil.ignore_patterns("__pycache__"))
    with open(dst / "CONFIRMATION_ORIGINS.csv", "a") as fh:
        fh.write("2025-01-01,365,91,members_at_origin,50,^GSPC\n")
    script = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('conf', r'%s')\n"
        "m = importlib.util.module_from_spec(spec); sys.modules['conf'] = m; spec.loader.exec_module(m)\n"
        "m.PROTOCOL_DIR = __import__('pathlib').Path(r'%s')\n"
        "sys.argv = ['03_run_confirmation.py', '--confirmation-approved']\n"
        "try:\n"
        "    m.main()\n"
        "except BaseException as err:\n"
        "    print('aborted ->', type(err).__name__ + ':', err)\n"
    ) % (str(CONFIRMATION_SCRIPT), str(dst))
    rc, out = py(script)
    refused = "hash mismatch" in out
    raw = (
        "$ cp -r fixed_case_studies/protocol <tmp>/protocol && echo '2025-01-01,...' >> <tmp>/protocol/CONFIRMATION_ORIGINS.csv\n"
        "$ python -c \"import 03_run_confirmation as m; m.PROTOCOL_DIR=<tmp>/protocol; sys.argv=[...,'--confirmation-approved']; m.main()\"\n"
        f"{out}\nprobe_exit_code={rc} (the probe wrapper catches the abort; the module raised)\n"
        f"refused_even_with_flag={refused}"
    )
    return "pass" if refused else "fail", f"tampered origins abort even with --confirmation-approved ({refused})", raw


def check_c3() -> tuple[str, str, str]:
    tmp = tmpdir()
    (tmp / "results").mkdir()
    script = (
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        "spec = importlib.util.spec_from_file_location('conf', r'%s')\n"
        "m = importlib.util.module_from_spec(spec); sys.modules['conf'] = m; spec.loader.exec_module(m)\n"
        "m.RESULTS_ROOT = Path(r'%s')\n"
        "sys.argv = ['03_run_confirmation.py', '--confirmation-approved']\n"
        "try:\n"
        "    m.main()\n"
        "except BaseException as err:\n"
        "    print('aborted ->', type(err).__name__ + ':', err)\n"
    ) % (str(CONFIRMATION_SCRIPT), str(tmp / "results"))
    rc, out = py(script)
    refused = "Missing development summary" in out
    raw = (
        "$ python -c \"import 03_run_confirmation as m; m.RESULTS_ROOT=<tmp>/results; sys.argv=[...,'--confirmation-approved']; m.main()\"\n"
        f"{out}\nexit_code={rc}\nrefused_missing_development_summary={refused}"
    )
    return "pass" if refused else "fail", f"missing development summary -> refusal naming the path ({refused})", raw


def check_c4() -> tuple[str, str, str]:
    default = _resolve_default()
    sys.path.insert(0, str(ROOT))
    from fixed_case_studies.stocks import runner  # noqa: PLC0415

    seeds = [runner.seed_for(i, 0) for i in range(24)]
    sources = [runner.source_seed_for(o) for o in ("2023-01-01", "2024-12-01")]
    ok = default == ["seasonal_reg_on"] and seeds == [42 + 100 * i for i in range(24)] and len(set(seeds)) == 24
    raw = "\n".join(
        [
            excerpt("fixed_case_studies/stocks/03_run_confirmation.py", "55,61p"),
            "$ python -c \"<resolve_configs(Namespace(configs=None))>\"",
            f"resolve_configs(Namespace(configs=None)) = {default}",
            excerpt("fixed_case_studies/stocks/runner.py", "427,437p"),
            "$ python -c \"<seed_for(i, 0) for i=0..23; source_seed_for(both end origins)>\"",
            f"seed_for(origin_index, config_index=0) first3={seeds[:3]} last={seeds[-1]} unique={len(set(seeds))}",
            f"source_seed_for({'2023-01-01'!r})={sources[0]} source_seed_for({'2024-12-01'!r})={sources[1]}",
            f"deterministic_and_unique={ok}",
        ]
    )
    return "pass" if ok else "fail", f"default config set = [SELECTED_CONFIG]; 24 distinct per-cell seeds 42..2342", raw


def check_c5() -> tuple[str, str, str]:
    tmp = tmpdir()
    rc, out = run(
        [
            sys.executable,
            "fixed_case_studies/run_pipeline.py",
            "--study",
            "stocks",
            "--allow-confirmation",
            "--profile",
            "smoke",
            "--dry-run",
            "--out-root",
            str(tmp / "pipeline"),
        ]
    )
    refused = rc != 0 and "refusing confirmation with profile=smoke" in out
    wrote = (tmp / "pipeline").exists()
    raw = (
        "$ python fixed_case_studies/run_pipeline.py --study stocks --allow-confirmation --profile smoke --dry-run --out-root <tmp>/pipeline\n"
        f"{out}\nexit_code={rc}\nrefused={refused}\nout_root_created={wrote}"
    )
    return "pass" if (refused and not wrote) else "fail", f"profile=smoke + --allow-confirmation -> refusal, nothing written ({refused})", raw


def _plan(args: list[str], tmp: Path, run_id: str) -> tuple[int, str, dict]:
    out_root = tmp / "pipeline"
    rc, out = run(
        [sys.executable, "fixed_case_studies/run_pipeline.py", *args, "--out-root", str(out_root), "--run-id", run_id]
    )
    manifest_path = out_root / run_id / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    return rc, out, manifest


def check_c6() -> tuple[str, str, str]:
    tmp = tmpdir()
    base = ["--study", "stocks", "--allow-confirmation", "--dry-run"]
    rc_all, _out_all, man_all = _plan(base, tmp, "probe-all-stages")
    rc_filt, _out_filt, man_filt = _plan(
        base + ["--stages", "confirmation", "baselines_confirmation", "report_confirmation", "leaderboard_confirmation"],
        tmp,
        "probe-confirmation-only",
    )
    names_all = [s["stage"] for s in man_all.get("stages", [])]
    names_filt = [s["stage"] for s in man_filt.get("stages", [])]
    default_conf = [n for n in names_all if "confirmation" in n]

    # plan-time hash verification: the plan loads the frozen origins through
    # common.load_confirmation_origins, so a tampered protocol dir must abort it.
    tam = tmpdir()
    (tam / "fixed_case_studies").mkdir(parents=True)
    shutil.copytree(PROTOCOL, tam / "fixed_case_studies" / "protocol", ignore=shutil.ignore_patterns("__pycache__"))
    with open(tam / "fixed_case_studies" / "protocol" / "CONFIRMATION_ORIGINS.csv", "a") as fh:
        fh.write("2025-01-01,365,91,members_at_origin,50,^GSPC\n")
    script = (
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        "spec = importlib.util.spec_from_file_location('rp', r'%s')\n"
        "rp = importlib.util.module_from_spec(spec); sys.modules['rp'] = rp; spec.loader.exec_module(rp)\n"
        "rp.ROOT = Path(r'%s')\n"
        "try:\n"
        "    rp.stocks_stages('full', True)\n"
        "    print('PLANNED-WITHOUT-VERIFYING')\n"
        "except BaseException as err:\n"
        "    print('plan aborted ->', type(err).__name__ + ':', err)\n"
    ) % (str(PIPELINE), str(tam))
    _rc_tam, out_tam = py(script)
    verifies = "hash mismatch" in out_tam
    ok = (
        rc_all == 0
        and man_all.get("dry_run") is True
        and man_all.get("status") == "dry_run"
        and man_all.get("ok") is False
        and man_all.get("executed_stages") == 0
        and names_all
        == ["fetch", "development", "baselines", "report", "leaderboard", "confirmation",
            "baselines_confirmation", "report_confirmation", "leaderboard_confirmation"]
        and rc_filt == 0
        and names_filt == ["confirmation", "baselines_confirmation", "report_confirmation", "leaderboard_confirmation"]
        and verifies
    )
    raw = "\n".join(
        [
            "$ python fixed_case_studies/run_pipeline.py --study stocks --allow-confirmation --dry-run --out-root <tmp>/pipeline",
            f"planned_stages={names_all}",
            f"confirmation_stages_in_default_plan={default_conf}",
            f"dry_run={man_all.get('dry_run')} status={man_all.get('status')} ok={man_all.get('ok')} executed_stages={man_all.get('executed_stages')}",
            f"not_evidence_reason={man_all.get('not_evidence_reason')!r}",
            f"manifest=<tmp>/pipeline/{man_all.get('run_id')}/manifest.json",            "$ python fixed_case_studies/run_pipeline.py --study stocks --allow-confirmation --dry-run --stages confirmation baselines_confirmation report_confirmation leaderboard_confirmation",
            f"planned_stages={names_filt}",
            "NOTE the unfiltered command plans all nine stocks stages, not only the four confirmation stages; "
            "the four-stage plan needs the --stages filter above (acceptance text corrected by observation).",
            "$ python -c \"import run_pipeline as rp; rp.ROOT=<tmp>/protocol-parent; rp.stocks_stages('full', True)\"",
            out_tam,
            f"plan_time_hash_verification={verifies}",
        ]
    )
    return "pass" if ok else "fail", (
        "unfiltered plan: 9 stocks stages (5 development + 4 confirmation), manifest dry_run/status=dry_run/ok=false; "
        "the --stages filter selects exactly the 4 confirmation stages; a tampered origins file aborts the plan"
    ), raw


def check_c7() -> tuple[str, str, str]:
    source = CONFIRMATION_SCRIPT.read_text()
    doc = CONFIRMATION_SCRIPT.read_text().split('"""')[1]
    positions = []
    for marker, label in GUARD_MARKERS:
        idx = source.find(marker, source.find("def main()"))
        positions.append((idx, label, marker))
    ordered = [label for idx, label, _ in sorted(positions) if idx >= 0]
    numbered = [
        ln.strip()
        for ln in doc.split("Guards, in order")[-1].splitlines()
        if re.match(r"^\s*\d+\.", ln)
    ]
    tokens = ["approved", "hash", "frozen", "development summary", "selected_config"]
    doc_ok = len(numbered) == len(tokens)
    for text, token in zip(numbered, tokens):
        doc_ok = doc_ok and token in text.lower()
    ok = ordered == [label for _, label in GUARD_MARKERS] and doc_ok
    proc = subprocess.run(
        ["sed", "-n", '/Guards, in order/,/^"""/p', str(CONFIRMATION_SCRIPT)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"the docstring sed section failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    raw = "\n".join(
        [
            "$ python -c \"<scan main() of 03_run_confirmation.py for the guard markers>\"",
            f"code_order={ordered}",
            "$ sed -n '/Guards, in order/,/^\"\"\"/p' fixed_case_studies/stocks/03_run_confirmation.py",
            *proc.stdout.splitlines(),
            f"docstring_items={len(numbered)} tokens={tokens}",
            f"docstring_matches_code={doc_ok}",
        ]
    )
    return "pass" if ok else "fail", (
        "docstring guard order == implemented order: flag -> origins hash -> origins membership -> "
        "development summary -> config set"
    ), raw


# --- D. confirmation data availability ------------------------------------


def universe_dir() -> Path:
    return ROOT / "fixed_case_studies" / "stocks" / "data" / "universe"


def check_d1() -> tuple[str, str, str]:
    import pandas as pd  # noqa: PLC0415

    frozen = pd.read_csv(PROTOCOL / "CONFIRMATION_ORIGINS.csv")["origin"].astype(str).tolist()
    raw = ["$ # literal `ls <universe dir> | wc -l` per checkout (0 when the directory is absent)"]
    per_checkout: dict[str, tuple[int, int, int]] = {}
    for base in checkouts():
        ud = base / "fixed_case_studies" / "stocks" / "data" / "universe"
        present = sorted(p.name for p in ud.glob("universe_*.csv")) if ud.is_dir() else []
        have = {name.split("universe_")[-1].replace(".csv", "") for name in present}
        conf_present = [o for o in frozen if o in have]
        dev_present = sorted(h for h in have if h.startswith("2013") or h.startswith("2014"))
        per_checkout[rel(base)] = (len(present), len(conf_present), len(dev_present))
        raw.append(
            f"  ls {rel(ud)} | wc -l -> {len(present)}"
            + ("" if ud.is_dir() else "  (directory absent; counted 0)")
        )
        raw.append(
            f"  {rel(base)}: data_dir_exists={ud.is_dir()} universe_files={len(present)} "
            f"confirmation_origin_files={len(conf_present)} development_origin_files={len(dev_present)}"
        )
    here = per_checkout[rel(ROOT)]
    conf_any = max(v[1] for v in per_checkout.values())
    fetch = _pipeline_stage_seconds("t008-fetch-final", "fetch", "stocks")
    raw += [
        f"frozen_confirmation_origins={len(frozen)}",
        f"confirmation_origin_universe_files_in_this_checkout={here[1]}",
        f"confirmation_origin_universe_files_anywhere_on_this_machine={conf_any}",
        "prerequisite_command=python fixed_case_studies/stocks/01_fetch_data.py "
        "--origins <the 24 frozen confirmation origins>",
        "cost_reference: the T-008 stocks-only fetch stage ran "
        f"{fetch if fetch is not None else '411.7 (archived manifest absent; recorded value = B-11)'} s "
        "for 24 origins (t008-fetch-final/manifest.json, study=stocks, stage=fetch) "
        "=> ~17 s/origin, so ~7 min for 24 origins plus network variance; order of magnitude 10 min.",
        "consequence: a confirmation run here scores only the origins whose universe file is "
        "present in this checkout; missing origins are recorded as availability gaps in "
        "results/confirmation/availability_gaps.json. Today 0/24 are present, so a run now "
        "records 24 gaps and scores zero cells.",
    ]
    # Key the verdict on THIS checkout: the confirmation run executes here, so
    # universes that exist only in a sibling worktree cannot score a cell.
    # 0 present is not a failure of the readiness path; it is the unmet
    # prerequisite that gate decision D-3 settles.
    status = "pass" if here[1] == 24 else "decision_required"
    fetched = (
        "the prerequisite fetch is present in this checkout"
        if here[1] == 24
        else "the prerequisite fetch has not been run in this checkout"
    )
    observed = (
        f"{here[1]}/24 confirmation-origin universe files in this checkout "
        f"({here[0]} universe files total, {here[2]} development-origin); "
        f"{conf_any}/24 anywhere on this machine; {fetched}"
    )
    return status, observed, "\n".join(raw)


def check_d2() -> tuple[str, str, str]:
    script = (
        "import sys; sys.path.insert(0, r'%s')\n"
        "import pandas as pd\n"
        "from fixed_case_studies.stocks.runner import get_universe_for_origin\n"
        "origins = pd.read_csv(r'%s')['origin'].astype(str).tolist()\n"
        "ok = 0\n"
        "for o in origins:\n"
        "    try:\n"
        "        get_universe_for_origin(o, require_frozen=True)\n"
        "        print(o, '-> UNEXPECTED-CONTENT')\n"
        "    except FileNotFoundError as err:\n"
        "        ok += 1\n"
        "        if o == origins[0]:\n"
        "            print('sample_error:', type(err).__name__ + ':', err)\n"
        "        print(o, '-> FileNotFoundError (names the expected path:', ('universe_' + o + '.csv') in str(err), ')')\n"
        "print('raised_for', ok, 'of', len(origins))\n"
    ) % (str(ROOT), str(PROTOCOL / "CONFIRMATION_ORIGINS.csv"))
    rc, out = py(script)
    ok = "raised_for 24 of 24" in out
    raw = "$ python -c \"<require_frozen=True for all 24 frozen origins>\"\n" + out + f"\nexit_code={rc}"
    return "pass" if ok else "fail", "get_universe_for_origin(o, require_frozen=True) raises FileNotFoundError naming the path for all 24 origins", raw


def check_d3() -> tuple[str, str, str]:
    sys.path.insert(0, str(ROOT))
    from fixed_case_studies.stocks import config as cfg  # noqa: PLC0415

    script = (
        "import sys; sys.path.insert(0, r'%s')\n"
        "from pathlib import Path\n"
        "from fixed_case_studies import common\n"
        "from fixed_case_studies.stocks import config as cfg\n"
        "confirmation = common.load_confirmation_origins(Path(r'%s'))\n"
        "all_origins = cfg.DEV_ORIGINS + [o.strftime('%%Y-%%m-%%d') for o in confirmation['origin']]\n"
        "print('DEV_ORIGINS', len(cfg.DEV_ORIGINS), cfg.DEV_ORIGINS[0], cfg.DEV_ORIGINS[-1])\n"
        "print('CONFIRMATION', len(confirmation), list(confirmation['origin'].dt.strftime('%%Y-%%m-%%d')))\n"
        "print('DEFAULT_ORIGINS', len(all_origins))\n"
        "print('confirmation_subset_of_default', set(confirmation['origin'].dt.strftime('%%Y-%%m-%%d')) <= set(all_origins))\n"
    ) % (str(ROOT), str(PROTOCOL))
    rc, out = py(script)
    ok = "DEFAULT_ORIGINS 48" in out and "confirmation_subset_of_default True" in out
    raw = "\n".join(
        [
            excerpt("fixed_case_studies/stocks/01_fetch_data.py", "70,73p"),
            "$ python -c \"<recompute the default origin set from cfg.DEV_ORIGINS + the frozen origins>\"",
            out,
            "$ python fixed_case_studies/stocks/01_fetch_data.py --origins 2023-01-01 ... 2024-12-01   # NOT RUN",
            f"probe_exit_code={rc} (the fetch itself is NOT run; no network in this task)",
        ]
    )
    return "pass" if ok else "fail", "01_fetch_data.py's default origin set is 24 development + 24 confirmation origins", raw


# --- E. no confirmation results -------------------------------------------


def check_e1() -> tuple[str, str, str]:
    rc, out = run(["find", "-L", str(ROOT), str(main_checkout()), "-name", "confirmation", "-type", "d", "-not", "-path", "*/.git/*", "-not", "-path", "*/node_modules/*"])
    roots = [ln for ln in out.splitlines() if "/results" in ln]
    # A failed scan is not evidence of absence: both roots must exist and the
    # find must exit 0 (RV-015 critic finding 3 -- a bogus root used to pass).
    status = "pass" if (rc == 0 and not roots) else "fail"
    raw = "\n".join(
        [
            f"$ find -L {rel(ROOT)} {rel(main_checkout())} -name confirmation -type d -not -path '*/.git/*' -not -path '*/node_modules/*'",
            "(no output)" if not out.strip() else out,
            f"results_confirmation_dirs={roots}",
            f"exit_code={rc}",
            f"scan_ok={rc == 0}",
        ]
    )
    return status, "no results/confirmation directory anywhere in the repo or its worktrees", raw


def check_e2() -> tuple[str, str, str]:
    counts: dict[str, int] = {}
    scanned = 0
    hits: list[str] = []
    for base in checkouts():
        for p in sorted(base.rglob("manifest_*.json")):
            if ".git" in p.parts or "__pycache__" in p.parts:
                continue
            try:
                d = json.loads(p.read_text())
            except Exception:
                continue
            scanned += 1
            stage = str(d.get("stage"))
            counts[stage] = counts.get(stage, 0) + 1
            if stage == "confirmation":
                hits.append(rel(p))
    pipe_hits: list[str] = []
    pipe_scanned = 0
    for base in checkouts():
        for p in sorted((base / "fixed_case_studies" / "results" / "pipeline").glob("*/manifest.json")):
            pipe_scanned += 1
            d = json.loads(p.read_text())
            for s in d.get("stages", []):
                if s.get("stage") == "confirmation" and s.get("status") not in {"dry-run", "skipped"}:
                    pipe_hits.append(f"{rel(p)}:{s.get('status')}")
    status = "pass" if not hits and not pipe_hits else "fail"
    raw = "\n".join(
        [
            "$ python -c \"<parse every manifest_*.json under each checkout; tally 'stage'>\"",
            f"manifests_scanned={scanned}",
            "stage_counts=" + json.dumps(dict(sorted(counts.items()))),
            f"confirmation_manifests={hits}",
            "$ python -c \"<parse every results/pipeline/*/manifest.json for an executed confirmation stage>\"",
            f"pipeline_manifests_scanned={pipe_scanned}",
            f"executed_pipeline_confirmation_stages={pipe_hits}",
        ]
    )
    return status, f"{scanned} cell manifests scanned, 0 with stage=confirmation; 0 executed pipeline confirmation stages", raw


def check_e3() -> tuple[str, str, str]:
    roots = state_roots()
    before = digest_state(roots)
    # Re-run the three checks that shell out; all of them must be write-free.
    check_c1()
    check_c5()
    tmp = tmpdir()
    _plan(["--study", "stocks", "--allow-confirmation", "--dry-run"], tmp, "probe-write-free")
    after = digest_state(roots)
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    status = "pass" if not changed else "fail"
    raw = "\n".join(
        [
            "$ python -c \"<snapshot every file under each results* root, run the guard/plan probes, snapshot again>\"",
            f"results_roots_snapshotted={len(roots)}",
            *[f"  {rel(r)}" for r in roots],
            f"files_before={len(before)} files_after={len(after)}",
            f"changed={changed}",
            "re_run_under_snapshot=03_run_confirmation.py (no flag), run_pipeline.py smoke refusal, run_pipeline.py --dry-run",
        ]
    )
    return status, f"{len(roots)} results roots snapshotted, 0 files changed by the readiness probes", raw


# --- F. runbook -----------------------------------------------------------


#: The two runbook commands F1 verifies, executed verbatim (plus ``--dry-run``,
#: ``--out-root`` and ``--run-id`` for the probe).  Both must carry
#: ``--allow-confirmation``: run_pipeline.py only *adds* the four confirmation
#: stages inside ``if allow_confirmation:`` (run_pipeline.py:174-199), so the
#: same ``--stages`` list without the flag plans nothing and exits 0 -- a
#: silent no-op (RV-015 F-16-1).
F1_PROTOCOL_COMPLETE = [
    "--study",
    "stocks",
    "--allow-confirmation",
    "--stages",
    "confirmation",
    "baselines_confirmation",
    "report_confirmation",
    "leaderboard_confirmation",
]
F1_NARROW = ["--study", "stocks", "--allow-confirmation", "--stages", "confirmation"]
F1_PROTOCOL_COMPLETE_STAGES = [
    "confirmation",
    "baselines_confirmation",
    "report_confirmation",
    "leaderboard_confirmation",
]


def check_f1() -> tuple[str, str, str]:
    """Execute the printed runbook commands and assert the stages they claim.

    Printing a command string and asserting a *different* invocation plans the
    right stages is exactly how RV-015 F-16-1 slipped through: the printed
    commands lacked ``--allow-confirmation`` (so they planned zero stages)
    while the probe appended the flag and passed.
    """
    tmp = tmpdir()
    rc_all, _o_all, man_all = _plan(F1_PROTOCOL_COMPLETE + ["--dry-run"], tmp, "probe-f1-complete")
    rc_one, _o_one, man_one = _plan(F1_NARROW + ["--dry-run"], tmp, "probe-f1-narrow")
    names_all = [s["stage"] for s in man_all.get("stages", [])]
    names_one = [s["stage"] for s in man_one.get("stages", [])]
    plans_complete = rc_all == 0 and names_all == F1_PROTOCOL_COMPLETE_STAGES
    plans_narrow = rc_one == 0 and names_one == ["confirmation"]
    ok = plans_complete and plans_narrow
    cmd_complete = "python fixed_case_studies/run_pipeline.py " + " ".join(F1_PROTOCOL_COMPLETE)
    cmd_narrow = "python fixed_case_studies/run_pipeline.py " + " ".join(F1_NARROW)
    raw = "\n".join(
        [
            "# protocol-complete confirmation (all four confirmation stages)",
            cmd_complete,
            "# the same command as planned (--dry-run forbids execution; the manifest is a plan, not evidence)",
            "$ " + cmd_complete + " --dry-run --out-root <tmp>/pipeline --run-id probe-f1-complete",
            f"exit_code={rc_all} planned_stages={names_all}",
            f"plans_the_four_stages={plans_complete}",
            "# narrower backlog command: score the cells only (skips baselines_confirmation, report_confirmation, leaderboard_confirmation)",
            cmd_narrow,
            "$ " + cmd_narrow + " --dry-run --out-root <tmp>/pipeline --run-id probe-f1-narrow",
            f"exit_code={rc_one} planned_stages={names_one}",
            f"plans_only_the_cell_scorer={plans_narrow}",
            "# direct entry point (bypasses run_pipeline; writes straight to stocks/results/confirmation)",
            "python fixed_case_studies/stocks/03_run_confirmation.py --confirmation-approved",
            "# report/leaderboard confirmation stages take no arguments: 05_report.py and leaderboard.py re-read every stage",
            excerpt("fixed_case_studies/stocks/05_report.py", "116,121p"),
            f"printed_commands_carry_the_approval_flag={all('--allow-confirmation' in c for c in (cmd_complete, cmd_narrow))}",
        ]
    )
    return "pass" if ok else "fail", (
        "the printed 4-stage command plans exactly the four confirmation stages "
        f"({plans_complete}) and the printed narrower command plans exactly 1 "
        f"({plans_narrow})"
    ), raw


def check_f2() -> tuple[str, str, str]:
    sys.path.insert(0, str(ROOT))
    from fixed_case_studies.stocks import config as cfg  # noqa: PLC0415
    from fixed_case_studies.stocks.runner import seed_for  # noqa: PLC0415

    default = _resolve_default()
    n_origins = 24
    seeds = [seed_for(i, c) for i in range(n_origins) for c in range(len(default))]
    raw = "\n".join(
        [
            f"frozen_origins={n_origins} default_configs={default} => cells={n_origins * len(default)}",
            f"MAIN_MATRIX={list(cfg.MAIN_MATRIX)} => cells_if_MAIN_MATRIX={n_origins * len(cfg.MAIN_MATRIX)}",
            "per_cell_seeds=" + ",".join(str(s) for s in seeds),
            excerpt("fixed_case_studies/stocks/runner.py", "326,331p"),
            "checkpoint_files_per_cell=manifest_<config>__<origin>__seed<seed>.json + units_<...>.csv",
            "resume_rule=re-running the identical command skips a cell whose manifest and units CSV both exist",
            "source_cache=results/confirmation/source_cache/<origin>__<method>__seed<seed>.json (one NUTS context fit per origin, shared by every config of that origin)",
            "ticker_bound=each cell covers the frozen universe at the origin with min_train_obs=50; "
            "the 2013-2014 development cells carried 363-379 valid tickers each (T-009 units files), "
            "so the 2023-2024 confirmation cells are expected to be of the same order (~500 members at origin, fewer after the 50-observation rule); "
            "the exact count needs the prerequisite universe fetch (D1).",
        ]
    )
    # The cell count is only settled once B3 is settled: with the current
    # default it is 24, with config.py:259's MAIN_MATRIX it is 192.
    status = "decision_required"
    return status, (
        f"24 origins x {len(default)} config = {24 * len(default)} cells (MAIN_MATRIX would be "
        f"{24 * len(cfg.MAIN_MATRIX)}); checkpoint naming and resume rule recorded"
    ), raw


def _report_prose(pattern: str) -> tuple[str, str] | None:
    """Pull one sentence out of the committed prior_selection/REPORT.md."""
    report = ROOT / "fixed_case_studies" / "prior_selection" / "REPORT.md"
    if not report.is_file():
        return None
    match = re.search(pattern, report.read_text())
    return (match.group(0), sha256_file(report)) if match else None


def _pipeline_stage_seconds(run_id: str, stage: str, study: str) -> float | None:
    """Elapsed seconds of one (study, stage) from an archived pipeline manifest."""
    for base in checkouts():
        manifest = base / "fixed_case_studies" / "results" / "pipeline" / run_id / "manifest.json"
        if not manifest.is_file():
            continue
        for entry in json.loads(manifest.read_text()).get("stages", []):
            if (
                entry.get("study") == study
                and entry.get("stage") == stage
                and entry.get("elapsed_seconds") is not None
            ):
                return float(entry["elapsed_seconds"])
    return None


def check_f3() -> tuple[str, str, str]:
    # Same era throughout: T-009's superseded run supplies the target MAP and
    # the classical-baseline cost; the fetch cost comes from the T-008
    # stocks-only run (t008-fetch-final). The study=all t008-fetch run records
    # a different stocks entry (460.0 s) and must not be cited as study=stocks.
    prose = _report_prose(r"`stocks` \(t009-supersede-stocks\): `development` finished \(exit 0, [0-9.]+ s\), `baselines` finished \(exit 0, [0-9.]+ s\)")
    if prose is None:
        return "fail", "prior_selection/REPORT.md no longer records the T-009 stocks timings", (
            "$ grep -n 't009-supersede-stocks' fixed_case_studies/prior_selection/REPORT.md\n(no match)"
        )
    quote = prose[0]
    dev_total = float(re.search(r"development` finished \(exit 0, ([0-9.]+) s", quote).group(1))
    base_total = float(re.search(r"baselines` finished \(exit 0, ([0-9.]+) s", quote).group(1))
    fetch_total = _pipeline_stage_seconds("t008-fetch-final", "fetch", "stocks")
    t009 = dev_total / 192
    baselines = base_total / 24
    nuts_1000 = BENCH_NUTS_SOURCE_300 * 1000 / BENCH_NUTS_DRAWS
    one = 24 * (t009 + nuts_1000)
    eight = 192 * t009 + 24 * nuts_1000
    total_one = (one + 24 * baselines + 13) / 60
    total_eight = (eight + 24 * baselines + 13) / 60
    raw = "\n".join(
        [
            grep_excerpt("fixed_case_studies/prior_selection/REPORT.md", "t009-supersede-stocks"),
            sha256sum_excerpt("fixed_case_studies/prior_selection/REPORT.md"),
            "$ python -c \"<stage elapsed_seconds from .pi/state/worktrees/T-008/.../pipeline/t008-fetch-final/manifest.json>\"",
            f"  t008-fetch-final fetch elapsed_seconds={fetch_total if fetch_total is not None else 'archived manifest absent (B-11)'}",
            "$ python -c \"<arithmetic>\"",
            "DEVICE_BENCHMARK.md:39 NUTS source 300+300 2 chains nutpie = %.2f s; the confirmation source is "
            "samples=500 tune=500 (runner.fit_source), so x1000/600 = %.1f s per source fit"
            % (BENCH_NUTS_SOURCE_300, nuts_1000),
            "target MAP per cell = %.2f s (T-009 development %.1f s / 192 cells)" % (t009, dev_total),
            "classical baselines per origin = %.1f s (T-009 baselines %.1f s / 24 origins)" % (baselines, base_total),
            "one source fit per origin, shared by every config of that origin (source_cache keyed by origin x method x seed)",
            "scoring, 1 config : 24*(%.2f + %.1f) = %.0f s = %.1f min" % (t009, nuts_1000, one, one / 60),
            "scoring, 8 configs: 192*%.2f + 24*%.1f = %.0f s = %.1f min" % (t009, nuts_1000, eight, eight / 60),
            "baselines_confirmation: 24*%.1f = %.0f s = %.1f min (independent of the config set)" % (baselines, 24 * baselines, 24 * baselines / 60),
            "report + leaderboard: ~13 s",
            "TOTAL 1 config  ~%.0f min" % total_one,
            "TOTAL 8 configs ~%.0f min" % total_eight,
            "caveat: the 2023-2024 universes are larger than the 2013-2014 ones, so both figures are lower bounds; "
            "plan 2-2.5 h (1 config) and 4-5 h (8 configs) including the prerequisite fetch.",
        ]
    )
    return "decision_required", (
        f"~{total_one:.0f} min for 24 cells (1 config), ~{total_eight:.0f} min for 192 cells (MAIN_MATRIX), "
        "before the prerequisite fetch; both depend on B3"
    ), raw


# --- G. documentation -----------------------------------------------------


def check_g1() -> tuple[str, str, str]:
    readme = ROOT / "fixed_case_studies" / "README.md"
    text = readme.read_text()
    section = text.split("### 5.1 Stocks")[1].split("### 5.2")[0]
    commands = re.findall(r"^\s*(?:uv run )?python (\S+\.py)", section, flags=re.M)
    lines: list[str] = []
    missing: list[str] = []
    for rel in commands:
        exists = (ROOT / rel).is_file()
        lines.append(f"README.md §5.1 -> python {rel}  exists={exists}")
        if not exists:
            missing.append(rel)
    docstrings_ok = "05_report.py" in section and "04_run_baselines.py" in section and "03_run_confirmation.py" in section
    status = "pass" if not missing and docstrings_ok else "fail"
    raw = "\n".join(
        [
            "$ python -c \"<extract every 'python <path>.py' command from README.md §5.1 and stat it>\"",
            *lines,
            f"missing={missing}",
            f"section_names_the_real_report/baselines/confirmation_scripts={docstrings_ok}",
        ]
    )
    return status, f"{len(commands)} README §5.1 commands verified against the filesystem, {len(missing)} missing", raw


def check_g2() -> tuple[str, str, str]:
    """The smart-home study has no confirmation stage and is retrospective."""
    tmp = tmpdir()
    rc, _out, manifest = _plan(["--study", "smart_home", "--dry-run"], tmp, "probe-smart-home")
    stages = manifest.get("stages", [])
    names = [s.get("stage") for s in stages]
    commands = [str(s.get("command", "")) for s in stages]
    expected_names = ["fetch", "main", "baselines", "report", "leaderboard"]
    no_confirmation = not any("confirmation" in c for c in commands) and not any(
        "confirmation" in str(n) for n in names
    )

    config_lines = (ROOT / "fixed_case_studies" / "smart_home" / "config.py").read_text().splitlines()
    phrases = ("no independent confirmation data", "retrospective development")
    hits: dict[str, tuple[int, str] | None] = {phrase: None for phrase in phrases}
    for lineno, line in enumerate(config_lines, start=1):
        for phrase in phrases:
            if phrase in line and hits[phrase] is None:
                hits[phrase] = (lineno, line.strip())

    readme = (ROOT / "fixed_case_studies" / "README.md").read_text()
    section = readme.split("### 5.2 Smart home")[1].split("### 5.3")[0]
    retrospective_line = next(
        (ln.strip() for ln in section.splitlines() if "labelled `retrospective`" in ln),
        "",
    )
    section_has_no_confirmation = "confirmation" not in section.lower()

    found = [hits[phrase] for phrase in phrases]
    ok = (
        rc == 0
        and manifest.get("dry_run") is True
        and manifest.get("status") == "dry_run"
        and manifest.get("executed_stages") == 0
        and names == expected_names
        and no_confirmation
        and all(found)
        and bool(retrospective_line)
        and section_has_no_confirmation
    )
    raw_lines = [
        "$ python fixed_case_studies/run_pipeline.py --study smart_home --dry-run --out-root <tmp>/pipeline",
        f"planned_stages={names}",
        f"confirmation_stage_planned={not no_confirmation}",
        f"dry_run={manifest.get('dry_run')} status={manifest.get('status')} "
        f"executed_stages={manifest.get('executed_stages')}",
        "$ grep -n 'no independent confirmation data\\|retrospective development' fixed_case_studies/smart_home/config.py",
    ]
    for phrase in phrases:
        hit = hits[phrase]
        raw_lines.append(f"{hit[0]}:{hit[1]}" if hit else f"MISSING: {phrase}")
    raw_lines += [
        "$ sed -n '/### 5.2 Smart home/,/### 5.3/p' fixed_case_studies/README.md | grep 'retrospective\\|confirmation'",
        retrospective_line or "MISSING: 'All outputs are labelled `retrospective`.'",
        f"readme_5_2_mentions_confirmation={not section_has_no_confirmation}",
    ]
    observed = (
        f"smart_home plans {len(names)} stages {names}, none confirmation; "
        f"config.py:{found[0][0] if found[0] else '?'} says no independent confirmation data and "
        f"config.py:{found[1][0] if found[1] else '?'} labels every number retrospective; "
        f"README §5.2 says all outputs are labelled retrospective"
    )
    return ("pass" if ok else "fail"), observed, "\n".join(raw_lines)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

CHECKS = [
    ("A1", "A. frozen origins", "sha256(CONFIRMATION_ORIGINS.csv) equals its committed sidecar",
     "sha256(csv) == CONFIRMATION_ORIGINS.sha256 contents", check_a1),
    ("A2", "A. frozen origins", "24 monthly rows 2023-01-01..2024-12-01 with the frozen column values",
     "24 rows, monthly consecutive, horizon=365 window=91 members_at_origin min_train_obs=50 context=^GSPC, no duplicates/gaps", check_a2),
    ("A3", "A. frozen origins", "common.load_confirmation_origins accepts the frozen file and rejects a tampered copy",
     "loads 24 rows; a tampered copy raises RuntimeError('... hash mismatch ...')", check_a3),
    ("A4", "A. frozen origins", "the CSV and its sidecar are unchanged since their single freeze commit",
     "git log: exactly one commit touching each, the same commit", check_a4),
    ("B1", "B. configuration", "SELECTED_CONFIG is exactly one key of CONFIGS; its full field vector is recorded",
     "SELECTED_CONFIG in CONFIGS with the complete StockConfig vector", check_b1),
    ("B2", "B. configuration", "README §4.1 / §3.4 documented frozen vector vs the selected configuration",
     "every documented field equals SELECTED_CONFIG (else decision_required with both resolutions)", check_b2),
    ("B3", "B. configuration", "config.py:259 ('development + confirmation' MAIN_MATRIX) vs the confirmation default config set",
     "resolve_configs() default == MAIN_MATRIX (else decision_required with the cell counts)", check_b3),
    ("B4", "B. configuration", "T-008 development evidence: summary hash, 192 cell manifests, SELECTED_CONFIG present",
     "summary sha256 matches the recorded value, 192 manifests, 8 configs x 24 origins, SELECTED_CONFIG present", check_b4),
    ("B5", "B. configuration", "pre/post-T-009 medians re-derived from the per-cell units files",
     "the three REPORT.md:461 pairs reproduce to 4 decimals", check_b5),
    ("C1", "C. guards and plan", "03_run_confirmation.py refuses without --confirmation-approved",
     "exit != 0 naming the missing human gate", check_c1),
    ("C2", "C. guards and plan", "a tampered origins file aborts even with --confirmation-approved",
     "RuntimeError mentioning 'hash mismatch'", check_c2),
    ("C3", "C. guards and plan", "a missing development summary aborts the confirmation run",
     "SystemExit naming the missing development summary path", check_c3),
    ("C4", "C. guards and plan", "resolve_configs default and the deterministic per-cell seed",
     "default == [SELECTED_CONFIG]; 24 distinct seeds 42..2342", check_c4),
    ("C5", "C. guards and plan", "run_pipeline.py refuses confirmation with profile=smoke",
     "SystemExit 'refusing confirmation with profile=smoke'; no directory created", check_c5),
    ("C6", "C. guards and plan", "--dry-run plan: stage list, hash verification at plan time, dry_run manifest",
     "confirmation stages present, manifest dry_run/status=dry_run/ok=false, tampered origins abort the plan", check_c6),
    ("C7", "C. guards and plan", "the 03_run_confirmation.py docstring guard order matches the implemented order",
     "docstring numbered guards == code order", check_c7),
    ("D1", "D. availability", "frozen confirmation-origin universe files present in this checkout",
     "0 of 24 confirmation-origin universe files (the fetch is a prerequisite, not run here)", check_d1),
    ("D2", "D. availability", "get_universe_for_origin(o, require_frozen=True) raises for every frozen origin",
     "FileNotFoundError naming universe_<origin>.csv for 24/24 origins", check_d2),
    ("D3", "D. availability", "01_fetch_data.py's default origin set covers the 24 confirmation origins",
     "48 default origins (24 development + 24 confirmation)", check_d3),
    ("E1", "E. no results", "no results/confirmation directory anywhere",
     "empty find output", check_e1),
    ("E2", "E. no results", "no artifact manifest with stage=confirmation anywhere",
     "0 of all scanned cell manifests carry stage=confirmation", check_e2),
    ("E3", "E. no results", "the readiness probes write nothing under any results directory",
     "0 files changed under every results* root", check_e3),
    ("F1", "F. runbook", "the confirmation commands and the --stages filter semantics",
     "--stages confirmation plans exactly the cell scorer; the 4-stage command is protocol-complete", check_f1),
    ("F2", "F. runbook", "expected cell count and checkpoint/resume naming",
     "24 cells at 1 config (192 at MAIN_MATRIX) with manifest_<config>__<origin>__seed<seed>.json resume", check_f2),
    ("F3", "F. runbook", "wall-clock estimate from archived timings, including source_method=nuts",
     "1-config and 8-config totals derived from T-008/T-009 and DEVICE_BENCHMARK", check_f3),
    ("G1", "G. documentation", "every README §5.1 command names an existing script",
     "0 missing scripts", check_g1),
    ("G2", "G. documentation", "the smart-home study has no confirmation stage and every output is retrospective",
     "5 planned stages, none confirmation; config.py 'no independent confirmation data'/'retrospective development'; README §5.2 'All outputs are labelled retrospective'", check_g2),
]


def build_rows() -> list[Row]:
    REGISTRY.clear()
    for cid, group, description, expected, fn in CHECKS:
        try:
            status, observed, raw = fn()
        except Exception as err:  # a broken probe is a failed row, never a crash
            status, observed, raw = "fail", f"probe raised {type(err).__name__}: {err}", f"probe raised:\n{type(err).__name__}: {err}"
        register(
            Row(
                id=cid,
                group=group,
                description=description,
                expected=expected,
                status=status,
                observed=str(observed),
                raw=raw,
                evidence=f"evidence/{cid}.txt",
            )
        )
    return list(REGISTRY)


def payload(rows: list[Row]) -> dict:
    return {
        "schema": "vangja-confirmation-readiness/1.0",
        "task": "T-011",
        "origin": "PLAN:B-04 (B-04a)",
        "base_sha": BASE_SHA,
        "branch": BRANCH,
        "stage": "confirmation (readiness only; no confirmation stage has run)",
        "status_vocabulary": {
            "pass": "the frozen fact was re-derived and matches",
            "decision_required": "re-derived and does not match, or needs an action this task may not take",
            "fail": "the readiness path is broken; check.py exits 1",
        },
        "counts": {
            "pass": sum(r.status == "pass" for r in rows),
            "decision_required": sum(r.status == "decision_required" for r in rows),
            "fail": sum(r.status == "fail" for r in rows),
            "total": len(rows),
        },
        "rows": [
            {
                "id": r.id,
                "group": r.group,
                "description": r.description,
                "command": r.command(),
                "expected": r.expected,
                "observed": r.observed,
                "status": r.status,
                "evidence": r.evidence,
            }
            for r in rows
        ],
    }


def render_json(rows: list[Row]) -> str:
    return json.dumps(payload(rows), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def render_markdown(rows: list[Row]) -> str:
    counts = payload(rows)["counts"]
    lines = [
        "# Confirmation readiness — human table (T-011 / B-04a)",
        "",
        f"Base `{BASE_SHA[:7]}`, branch `{BRANCH}`. **No confirmation stage has run.**",
        "",
        f"{counts['total']} checks: **{counts['pass']} pass**, "
        f"**{counts['decision_required']} decision_required**, **{counts['fail']} fail**.",
        "",
        "| id | group | status | what was re-derived |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| `{r.id}` | {r.group} | **{r.status}** | {r.observed} |")
    lines += [
        "",
        "Every row reproduces with `cd $(git rev-parse --show-toplevel) && uv run python "
        "fixed_case_studies/confirmation_readiness/check.py --only <id>`; the raw transcript is "
        "`evidence/<id>.txt`. Decision rows are spelled out in `GATE_REQUEST.md`.",
        "",
        "Generated by `check.py --write`; never hand-edited.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# --write
# ---------------------------------------------------------------------------


def write_bundle(rows: list[Row]) -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    for row in rows:
        (EVIDENCE / f"{row.id}.txt").write_text(row.render())
    (BUNDLE / "READINESS.json").write_text(render_json(rows))
    (BUNDLE / "READINESS.md").write_text(render_markdown(rows))

    import importlib.metadata as md  # noqa: PLC0415

    def ver(name: str) -> str:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return "absent"

    sidecar = (PROTOCOL / "CONFIRMATION_ORIGINS.sha256").read_text().strip()
    files = {}
    for p in sorted(BUNDLE.rglob("*")):
        if not p.is_file() or p.name in {"MANIFEST.json", "SHA256SUMS"}:
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        files[str(p.relative_to(BUNDLE))] = sha256_file(p)
    manifest = {
        "schema": "vangja-confirmation-readiness-manifest/1.0",
        "task": "T-011",
        "bundle": "fixed_case_studies/confirmation_readiness/",
        "base_sha": BASE_SHA,
        "head_sha": head_sha(),
        "branch": BRANCH,
        "generated_by": "uv run python fixed_case_studies/confirmation_readiness/check.py --write",
        "reproducibility": (
            "READINESS.json, READINESS.md and evidence/* are byte-identical across runs in the same state "
            "(same commit and the same on-disk data/ and results* trees). "
            "Rows B4, B5, D1, D2 read archived run data that git does not carry (B-11); on a checkout "
            "without it they report decision_required with the recorded hashes instead of a match. "
            "Rows E2 and E3 are state-dependent census rows: they count manifests and digest results* roots on "
            "this machine, so a checkout without the archived run data reports the same verdict with a "
            "different census."
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "machine": "x86_64" if platform.machine() in {"x86_64", "AMD64"} else platform.machine(),
            "numpy": ver("numpy"),
            "pandas": ver("pandas"),
            "pymc": ver("pymc"),
            "pytensor": ver("pytensor"),
            "vangja": ver("vangja"),
        },
        "origins": {
            "csv": "fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv",
            "csv_sha256_start_of_session": sidecar,
            "csv_sha256_end_of_session": sha256_file(PROTOCOL / "CONFIRMATION_ORIGINS.csv"),
            "sidecar": "fixed_case_studies/protocol/CONFIRMATION_ORIGINS.sha256",
            "sidecar_contents": sidecar,
            "unchanged_during_session": sidecar == sha256_file(PROTOCOL / "CONFIRMATION_ORIGINS.csv"),
            "freeze_commit": git("log", "--format=%H", "--", "fixed_case_studies/protocol/CONFIRMATION_ORIGINS.csv").strip(),
        },
        "counts": payload(rows)["counts"],
        "files": files,
        "excluded_from_files": ["MANIFEST.json", "SHA256SUMS"],
    }
    (BUNDLE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    # SHA256SUMS is the root of the chain: it covers every bundle file except
    # itself, MANIFEST.json included, so a reader can verify the manifest first
    # and each file from the manifest's own map.
    sums = "\n".join(
        f"{sha256_file(BUNDLE / rel)}  {rel}"
        for rel in sorted([*manifest["files"], "MANIFEST.json"])
    )
    (BUNDLE / "SHA256SUMS").write_text(sums + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="regenerate READINESS.json, READINESS.md, evidence/, MANIFEST.json, SHA256SUMS")
    ap.add_argument("--only", default=None, help="run and print one check id (e.g. A3)")
    ap.add_argument("--list", action="store_true", help="list the check ids")
    args = ap.parse_args()

    if args.list:
        for cid, group, description, _expected, _fn in CHECKS:
            print(f"{cid}\t{group}\t{description}")
        return

    rows = build_rows()
    if args.write:
        write_bundle(rows)

    if args.only:
        matches = [r for r in rows if r.id == args.only]
        if not matches:
            raise SystemExit(f"unknown check id {args.only!r}; see --list")
        sys.stdout.write(matches[0].render())
        raise SystemExit(0 if matches[0].status != "fail" else 1)

    payload_ = payload(rows)
    width = max(len(r.id) for r in rows) + 2
    for r in rows:
        print(f"{r.id:<{width}}{r.status:<18}{r.group}")
    print(
        f"\n{payload_['counts']['total']} checks: {payload_['counts']['pass']} pass, "
        f"{payload_['counts']['decision_required']} decision_required, {payload_['counts']['fail']} fail"
    )
    if args.write:
        print("wrote READINESS.json, READINESS.md, evidence/, MANIFEST.json, SHA256SUMS")
    raise SystemExit(0 if payload_["counts"]["fail"] == 0 else 1)


if __name__ == "__main__":
    main()
