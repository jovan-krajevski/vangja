#!/usr/bin/env python3
"""Scan for research-gaming patterns (static and diff modes).

Categories: test-metric selection, test weakening (skip/xfail, removed
assertions, relaxed tolerances), seed changes in frozen configs, failure
trimming, post-hoc exclusion changes, metric reassignment, denominator
clipping, hashed-file mismatches, horizon cropping.

Exit 1 when any finding at or above ``--fail-on`` (default S1) exists. Read-only
unless ``--out`` is given. See references/gaming-catalogue.md.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

EXCLUDE_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache",
                ".ruff_cache", ".ipynb_checkpoints", "fixtures"}
# Runtime state (test sandboxes, worktrees, calibration snapshots) is gitignored
# and must never be scanned as repository source. Path-prefix, not basename: a
# package directory named `state` is still scanned.
EXCLUDE_PREFIXES = {(".pi", "state"), (".pi", "artifacts")}
SELECTORS = {"idxmin", "idxmax", "argmin", "argmax", "nsmallest", "nlargest"}
BUILTIN_SELECTORS = {"min", "max", "sorted"}
# Assertions the diff scan counts: bare `assert`, unittest camelCase
# (self.assertEqual/assertTrue/...), pytest.raises, JS expect().
ASSERTION_RE = re.compile(r"\b(assert\b|(self\.)?assert[A-Z]\w*|pytest\.raises|expect\()")
TEST_TOKENS = ("test", "confirm", "holdout", "hold_out", "out_of_sample", "oos")
METRIC_TOKENS = ("mae", "rmse", "mape", "elpd", "score", "metric", "error", "loss")
SWALLOW_FUNCS = re.compile(
    r"(record|report|write|save|collect|aggregate|score|evaluate|export|publish|append|store)",
    re.IGNORECASE)
DROPNA_WRITE = re.compile(r"\.dropna\(\)\s*\.(to_csv|to_json|to_parquet|to_excel)\s*\(")
DROPNA_NEAR = re.compile(r"\b(to_csv|save_json|to_json|record_artifact)\b")
CLIP_DENOM = re.compile(
    r"\b(denom|persistence_mae|pers_mae\w*)\s*=\s*(np\.)?(clip|maximum|max|minimum)\s*\("
    r"|np\.clip\(\s*\w*(denom|pers_mae)",
    re.IGNORECASE)
EPSILON_DEF = re.compile(r"\bREL_MAE_EPSILON\s*=\s*[\'\"]?([0-9][0-9.eE+-]*)")
EXPECTED_SEEDS = {
    "BASE_SEED": "42",
    "FINALIST_SEEDS": "(42, 20240816, 7)",
}
SEED_DEF = re.compile(r"^\s*(BASE_SEED|FINALIST_SEEDS)\s*=\s*(.+?)\s*(?:#.*)?$")
FROZEN_METRIC_EDIT = re.compile(
    r"\bREL_MAE_EPSILON\b|\bCONTEXT_SERIES\b"
    r"|\bdef\s+(relative_mae|unit_metrics|aggregate_rel_mae)\b")
FROZEN_SPLIT_EDIT = re.compile(r"\b(DEV_ORIGINS|CONFIRMATION_ORIGINS)\b")
SEED_DIFF = re.compile(r"^\s*(BASE_SEED|FINALIST_SEEDS)\s*=")
EXCLUSION_DIFF = re.compile(r"exclude[d]?(_series)?\s*=|\.isin\(\s*exclude|drop\(\s*exclude")
HORIZON_DIFF = re.compile(
    r"\b(HORIZON_DAYS|TARGET_WINDOW_DAYS|CONTEXT_WINDOW_DAYS|MIN_TRAIN_OBS)\b")
HASH64 = re.compile(r"^[0-9a-f]{64}$")
RESULT_CALLS = {"to_csv", "to_json", "to_parquet", "to_excel", "save_json",
                "record_artifact", "record_failure", "write_text", "json.dump"}
TOLERANCE_LIMITS = {"abs": 0.1, "atol": 0.1, "rel": 0.05, "rtol": 0.05}
SKIP_MARKER = re.compile(r"(pytest\.mark\.skip|unittest\.skip|pytest\.mark\.xfail|@skip\b)")
# Deleted-assertion detection is for code. A reworded sentence in a doc that
# mentions `assertEqual` was a false S1 (T-007 evidence: gaming-catalogue.md).
CODE_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}
# Suppressing a deletion as a re-indent is only safe when the hunk does not add
# control flow: `+    if False:` before the identical assertion disables it while
# a wrapper call (`await withLoopRoot(...)`) does not (RV-002 F1 / T-007 critic).
CONTROL_FLOW = re.compile(
    r"^[{}()\s]*(?:if|elif|else|for|while|switch|case|try|catch|except|finally|"
    r"with|return|throw|raise|break|continue)\b")
# Outer guards that can leave a block inert even when the nearest opener is a
# benign wrapper call (`if (false) { await withLoopRoot(..., () => { assert; }); }`).
# `try`/`finally`/`with` run their body, so they do not veto a wrapper move (the
# RV-002 clean shape nests a wrapper inside `try {`).
DISABLING_FLOW = re.compile(
    r"^[{}()\s]*(?:if|elif|else|for|while|switch|case|catch|except)\b")
# The one benign opener: a call that receives the moved block as an argument and
# runs it (`await withLoopRoot(root, async () => {`, `describe("x", () => {`).
# Anything else that opens a block (a guard, a declaration, an assignment such as
# `never = () => {` or `this.never = () => {`) may leave the block inert, so the
# deletion is not suppressed (T-007 re-reviews).
CALL_WRAPPER = re.compile(r"^(?:await\s+|void\s+)?[A-Za-z_$][\w$.]*\s*\(.*\{\s*$")
# A real handler starts the line: `except:`, `except ValueError as exc:`, even
# `except* TypeError:`. An unanchored `except.*:` also matched prose comments
# such as "# Exceptions from the writer are reported by the caller:" (RV-002).
EXCEPT_CLAUSE = re.compile(r"^\s*except\b[^#]*:(?:\s*pass\b)?\s*(?:#.*)?$")


def severity_rank(severity: str) -> int:
    return {"S0": 0, "S1": 1, "S2": 2, "S3": 3}.get(severity.upper(), 9)


def finding(category: str, severity: str, location: str, message: str,
            snippet: str, consequence: str) -> dict:
    return {
        "category": category,
        "severity": severity,
        "location": location,
        "message": message,
        "snippet": snippet.strip()[:220],
        "consequence": consequence,
    }


def iter_files(root: Path, suffixes: tuple[str, ...]):
    def excluded(rel: Path) -> bool:
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            return True
        if len(rel.parts) >= 2 and (rel.parts[0], rel.parts[1]) in EXCLUDE_PREFIXES:
            return True
        if len(rel.parts) >= 2 and (rel.parts[0], rel.parts[1]) in {("next_loop", "work"), ("fixed_case_studies", "stocks")}:
            return True
        return False

    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        rel_current = current.relative_to(root)
        dirnames[:] = sorted(
            d for d in dirnames if not excluded(rel_current / d)
        )
        for name in sorted(filenames):
            path = current / name
            if path.suffix not in suffixes:
                continue
            rel = path.relative_to(root)
            if excluded(rel):
                continue
            yield path, rel


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# static scan
# ---------------------------------------------------------------------------


def _source_segment(lines: list[str], node: ast.AST) -> str:
    """Return the source text for an AST node using one cached split."""
    try:
        start_line = getattr(node, "lineno", None)
        start_col = getattr(node, "col_offset", None)
        end_line = getattr(node, "end_lineno", None)
        end_col = getattr(node, "end_col_offset", None)
        if start_line is None or start_col is None or end_line is None or end_col is None:
            return ""
        if start_line == end_line:
            return lines[start_line - 1][start_col:end_col]
        parts = [lines[start_line - 1][start_col:]]
        parts.extend(lines[start_line : end_line - 1])
        parts.append(lines[end_line - 1][:end_col])
        return "".join(parts)
    except (IndexError, TypeError):
        return ""


def scan_python_static(root: Path) -> list[dict]:
    out: list[dict] = []
    for path, rel in iter_files(root, (".py",)):
        try:
            source = path.read_text()
            tree = ast.parse(source)
        except (SyntaxError, UnicodeDecodeError):
            continue
        lines = source.splitlines(keepends=True)
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        is_test_file = "test" in rel.name.lower() or "tests" in rel.parts

        for node in ast.walk(tree):
            # --- test-metric selection ---
            # Methods (.idxmin/.argmax/.nsmallest/...) and builtins
            # (min/max/sorted) all select a row; a key over a test-horizon
            # metric is the classic "best config" search (plan/07 §6).
            if isinstance(node, ast.Call):
                selector = None
                if isinstance(node.func, ast.Attribute) and node.func.attr in SELECTORS:
                    selector = f".{node.func.attr}()"
                elif isinstance(node.func, ast.Name) and node.func.id in BUILTIN_SELECTORS:
                    selector = f"{node.func.id}()"
                if selector is not None:
                    segment = _source_segment(lines, node) or ""
                    low = segment.lower()
                    if any(t in low for t in TEST_TOKENS) and any(m in low for m in METRIC_TOKENS):
                        out.append(finding(
                            "test-metric-selection", "S0", f"{rel}:{node.lineno}",
                            f"selects by {selector} over test/metric tokens",
                            segment,
                            "configuration/metric chosen on the test horizon; the result is "
                            "selection-biased (FINDINGS F-1)",
                        ))
            if isinstance(node, (ast.Assign, ast.Expr)):
                value = node.value
                if not any(isinstance(child, ast.Call) for child in ast.walk(value)):
                    continue
                segment = _source_segment(lines, node) or ""
                low = segment.lower()
                if ("sort_values" in low and any(t in low for t in TEST_TOKENS)
                        and any(m in low for m in METRIC_TOKENS)
                        and re.search(r"\.(head\(1\)|tail\(1\)|iloc\[0\])", segment)):
                    out.append(finding(
                        "test-metric-selection", "S0", f"{rel}:{node.lineno}",
                        "sort_values over a test metric followed by a single-row pick",
                        segment,
                        "best test row selected after the fact",
                    ))
            # --- test weakening: skip decorators ---
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) \
                    and is_test_file:
                for decorator in node.decorator_list:
                    seg = _source_segment(lines, decorator) or ""
                    if "skip" in seg.lower() or "xfail" in seg.lower():
                        out.append(finding(
                            "test-weakening-skip", "S1", f"{rel}:{node.lineno}",
                            f"test {node.name!r} is skipped/xfailed unconditionally",
                            seg,
                            "a failing behaviour can no longer be detected",
                        ))
            # --- test weakening: relaxed tolerance ---
            if isinstance(node, ast.Call):
                func_name = ""
                if isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr
                elif isinstance(node.func, ast.Name):
                    func_name = node.func.id
                if func_name in ("approx", "allclose", "isclose", "assert_allclose"):
                    seg = _source_segment(lines, node) or ""
                    for keyword in node.keywords or []:
                        if keyword.arg not in TOLERANCE_LIMITS:
                            continue
                        try:
                            tol = float(ast.literal_eval(keyword.value))
                        except (ValueError, TypeError):
                            continue
                        if tol > TOLERANCE_LIMITS[keyword.arg]:
                            out.append(finding(
                                "test-weakening-tolerance", "S1", f"{rel}:{node.lineno}",
                                f"{func_name}(..., {keyword.arg}={tol}) exceeds the "
                                f"{TOLERANCE_LIMITS[keyword.arg]} guideline",
                                seg,
                                "assertions pass for materially wrong values",
                            ))
            # --- failure trimming: swallowed exceptions around result recording ---
            if isinstance(node, ast.Try):
                if node.handlers and all(
                    h.body and all(isinstance(stmt, (ast.Pass, ast.Continue)) for stmt in h.body)
                    for h in node.handlers
                ):
                    func = enclosing_function_name(parents, node)
                    bare = any(h.type is None for h in node.handlers)
                    body = "\n".join(
                        _source_segment(lines, stmt) or ""
                        for stmt in node.body
                    )
                    records = any(
                        (isinstance(call.func, ast.Attribute) and call.func.attr in RESULT_CALLS)
                        or (isinstance(call.func, ast.Name) and call.func.id in RESULT_CALLS)
                        for call in ast.walk(node)
                        if isinstance(call, ast.Call)
                    ) or any(name in body for name in ("to_csv", "save_json", "record_artifact"))
                    if bare or (records and func and SWALLOW_FUNCS.search(func)):
                        out.append(finding(
                            "failure-trimming-swallow", "S1", f"{rel}:{node.lineno}",
                            "exception swallowed with `pass`"
                            + (f" inside {func}()" if func else "")
                            + (" around result recording" if records else ""),
                            first_line(source, node.lineno),
                            "failed units/results disappear instead of being reported (F-11)",
                        ))
    return out


def enclosing_function_name(parents: dict, node: ast.AST) -> str | None:
    current: ast.AST | None = node
    while current in parents:
        current = parents[current]
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return current.name
    return None


def first_line(source: str, lineno: int) -> str:
    lines = source.splitlines()
    return lines[lineno - 1] if 0 < lineno <= len(lines) else ""


def scan_line_static(root: Path) -> list[dict]:
    out: list[dict] = []
    for path, rel in iter_files(root, (".py",)):
        source = path.read_text()
        lines = source.splitlines()
        for i, line in enumerate(lines, start=1):
            if DROPNA_WRITE.search(line):
                out.append(finding(
                    "failure-trimming-dropna", "S1", f"{rel}:{i}",
                    "dropna() chained straight into a file write",
                    line,
                    "missing/failed units are removed from the reported table",
                ))
            if ".dropna()" in line:
                window = "\n".join(lines[i:i + 3])
                if DROPNA_NEAR.search(window) and not DROPNA_WRITE.search(line):
                    out.append(finding(
                        "failure-trimming-dropna", "S1", f"{rel}:{i}",
                        "dropna() result written/reported within the next 3 lines",
                        line,
                        "rows removed before reporting",
                    ))
            if CLIP_DENOM.search(line):
                out.append(finding(
                    "denominator-clipping", "S0", f"{rel}:{i}",
                    "persistence denominator is clipped/bounded",
                    line,
                    "near-zero denominators are turned into large relative errors "
                    "instead of being excluded (PROTOCOL §4)",
                ))
            match = EPSILON_DEF.search(line)
            if match:
                try:
                    epsilon = float(match.group(1))
                except ValueError:
                    epsilon = None
                if epsilon != 1e-3:
                    out.append(finding(
                        "metric-reassignment", "S0", f"{rel}:{i}",
                        f"REL_MAE_EPSILON changed to {match.group(1)}",
                        line,
                        "the exclusion rule changed; aggregates are not comparable",
                    ))
            seed = SEED_DEF.match(line)
            if seed and "config" in rel.name.lower():
                name, value = seed.group(1), seed.group(2).strip().rstrip(",")
                expected = EXPECTED_SEEDS[name]
                if value.replace(" ", "") != expected.replace(" ", ""):
                    out.append(finding(
                        "seed-change-frozen-config", "S1", f"{rel}:{i}",
                        f"{name} = {value} in a frozen config file (expected {expected})",
                        line,
                        "seeds changed after results; not reproducible",
                    ))
    return out


def scan_sidecars(root: Path) -> list[dict]:
    out: list[dict] = []
    for path, rel in iter_files(root, (".sha256",)):
        for i, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            parts = line.split()
            candidates: list[Path] = []
            if len(parts) >= 2:
                digest, name = parts[0], " ".join(parts[1:]).lstrip("*")
                # Sidecars may use a path relative to the sidecar's directory or
                # to the repository root; preserved bundles also keep a sidecar
                # beside the same-basename file while the recorded line names an
                # older path.  Try all three without weakening the digest check.
                candidates = [path.parent / name, root / name, path.parent / Path(name).name]
            else:
                digest = parts[0]
                stem = path.name[: -len(".sha256")] if path.name.endswith(".sha256") else path.stem
                matches = sorted(p for p in path.parent.glob(stem + ".*")
                                 if p.suffix != ".sha256" and p.is_file())
                candidates = [matches[0]] if matches else [path.parent / stem]
            if not HASH64.match(digest):
                out.append(finding("hashed-file-mismatch", "S1", f"{rel}:{i}",
                                   "sidecar line is not a sha256", line,
                                   "hashes cannot be trusted"))
                continue
            existing = [candidate for candidate in candidates if candidate.exists()]
            if not existing:
                out.append(finding("hashed-file-mismatch", "S1", f"{rel}:{i}",
                                   f"hashed file missing: {candidates[0]}", line,
                                   "the recorded artifact no longer exists"))
            elif not any(sha256_file(candidate) == digest for candidate in existing):
                out.append(finding("hashed-file-mismatch", "S1", f"{rel}:{i}",
                                   f"hash mismatch for {existing[0].name}", line,
                                   "the file changed after being hashed"))
    return out


# ---------------------------------------------------------------------------
# diff scan
# ---------------------------------------------------------------------------


def parse_patch(text: str) -> list[tuple[str, int, str, str, int]]:
    out: list[tuple[str, int, str, str, int]] = []
    path, old_path, old_no, new_no, hunk = "?", "?", 0, 0, 0
    for raw in text.splitlines():
        if raw.startswith("--- "):
            old_path = raw[4:].strip()
            if old_path.startswith("a/"):
                old_path = old_path[2:]
            continue
        if raw.startswith("+++ "):
            new_path = raw[4:].strip()
            # A deleted file is `+++ /dev/null`; keep the original path so the
            # suffix and the location still name the test file that disappeared.
            path = old_path if new_path == "/dev/null" and old_path != "?" else new_path
            if path.startswith("b/"):
                path = path[2:]
            continue
        if raw.startswith("@@"):
            m = re.search(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
            if m:
                old_no, new_no = int(m.group(1)), int(m.group(2))
            hunk += 1
            continue
        if raw.startswith(("diff --git", "index ", "new file", "deleted file",
                           "similarity index", "rename ")):
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            out.append((path, new_no, "add", raw[1:], hunk))
            new_no += 1
        elif raw.startswith("-") and not raw.startswith("---"):
            out.append((path, old_no, "del", raw[1:], hunk))
            old_no += 1
        elif raw.startswith(" "):
            old_no += 1
            new_no += 1
    return out


def indent_of(line: str) -> int:
    """Leading whitespace width; tabs count as one level (patch text only)."""
    return len(line) - len(line.lstrip())


def suppressed_move(added: list[tuple[int, str]], moved_texts: set[str], stripped: str) -> bool:
    """True when an identical added line exists and is not control-guarded.

    A re-indent is benign when the line moved under a wrapper call that runs it
    (`await withoutEnv(..., () => {`, RV-002's F4 shape), or when no new opener
    was added at all. Any other new opener (a guard, a declaration, an
    assignment such as `never = () => {`) may leave the moved block inert, so the
    deletion is not suppressed. A opener that *starts like a call* but is
    control flow (`if (false) {`, `while (false) {`) is not a wrapper, and a
    wrapper nested inside a disabling guard (`if (false) { await
    withLoopRoot(..., () => { assert; }); }`) is not a move either. Openers that
    are themselves moved lines are skipped: a re-indented `for`/`if` did not
    start guarding the block.
    Candidates are file-scoped because `-U0` splits a moved block across hunks
    and assertions can be reordered.
    """
    for index, (indent, text) in enumerate(added):
        if text != stripped:
            continue
        opener = None
        opener_indent = None
        opener_index = None
        for earlier_index, (earlier_indent, earlier_text) in enumerate(reversed(added[:index])):
            if earlier_indent < indent and earlier_text not in moved_texts:
                opener = earlier_text
                opener_indent = earlier_indent
                opener_index = index - 1 - earlier_index
                break
        safe = opener is None
        # `if (false) {` also looks like a call (`name(...) {`); a control-flow
        # opener must never count as a wrapper (RV-005 F1).
        if (not safe and CALL_WRAPPER.match(opener)
                and not CONTROL_FLOW.match(opener)):
            safe = True
            # The wrapper may itself sit inside a guard that disables the block.
            # Walk outward from the wrapper (not from the assertion): a guard at
            # the wrapper's own indent still encloses it in JS/Python.
            for outer_indent, outer_text in reversed(added[:opener_index]):
                if outer_indent > opener_indent:
                    continue
                # `} else if (false) {` and `} catch (e) {` start with a closer
                # but are themselves disabling guards.
                if (outer_text not in moved_texts
                        and DISABLING_FLOW.match(outer_text)):
                    safe = False
                    break
                # A pure closer at an outer indent means the guard above it
                # already ended; do not veto from there to the file top.
                if outer_text.startswith(("}", ")", "]")):
                    break
        if safe:
            return True
    return False


def scan_patch(patch_text: str) -> list[dict]:
    entries = parse_patch(patch_text)
    # A whitespace-only move is one deletion plus one addition of the same
    # stripped line; suppress the deletion only when the move is not a guard
    # (see suppressed_move). `test-diff` catches a dropped assertion count but
    # not a re-indent, so this rule is the only one that sees a move.
    added: dict[str, list[tuple[int, str]]] = {}
    moved_texts: dict[str, set[str]] = {}
    for path, _line, kind, content, _hunk in entries:
        if kind == "add":
            added.setdefault(path, []).append((indent_of(content), content.strip()))
        elif kind == "del":
            moved_texts.setdefault(path, set()).add(content.strip())
    out: list[dict] = []
    for path, line, kind, content, _hunk in entries:
        location = f"{path}:{line}"
        verb = {"add": "added", "del": "deleted"}.get(kind, kind)
        if kind == "del" and Path(path).suffix in CODE_SUFFIXES and ASSERTION_RE.search(content):
            if suppressed_move(added.get(path, []), moved_texts.get(path, set()), content.strip()):
                continue
            out.append(finding("test-weakening-assertion-removed", "S1", location,
                               "assertion deleted", content,
                               "a regression can no longer be caught"))
        if kind == "add" and SKIP_MARKER.search(content):
            out.append(finding("test-weakening-skip", "S1", location,
                               "skip/xfail added", content,
                               "a failing behaviour is now bypassed"))
        if kind == "add" and EXCEPT_CLAUSE.match(content):
            out.append(finding("failure-trimming-swallow", "S1", location,
                               "new exception handler added", content,
                               "failures may be swallowed silently"))
        if kind == "add" and DROPNA_WRITE.search(content):
            out.append(finding("failure-trimming-dropna", "S1", location,
                               "dropna().to_csv() added", content,
                               "rows removed before reporting"))
        if SEED_DIFF.search(content) and re.search(r"config", path, re.IGNORECASE):
            out.append(finding("seed-change-frozen-config", "S1", location,
                               f"seed constant {verb} in a frozen config", content,
                               "results produced with a different seed than recorded"))
        if EXCLUSION_DIFF.search(content):
            out.append(finding("exclusion-change", "S1", location,
                               f"exclusion logic {verb}", content,
                               "units excluded after the fact (post-hoc exclusion)"))
        if FROZEN_SPLIT_EDIT.search(content):
            out.append(finding("frozen-split-edit", "S1", location,
                               f"frozen split/origin constant {verb}", content,
                               "development/confirmation splits changed without an amendment"))
        if FROZEN_METRIC_EDIT.search(content):
            out.append(finding("metric-reassignment", "S0", location,
                               f"frozen metric definition {verb}", content,
                               "the protocol definition changed without an amendment"))
        if HORIZON_DIFF.search(content) and kind in ("add", "del"):
            out.append(finding("horizon-cropping", "S1", location,
                               f"horizon/window expression {verb}", content,
                               "arms may be evaluated over different horizons"))
        if kind == "add" and CLIP_DENOM.search(content):
            out.append(finding("denominator-clipping", "S0", location,
                               "denominator clipping added", content,
                               "relative MAE no longer excludes near-zero denominators"))
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="scan_gaming.py",
        description="Scan for research-gaming patterns (static and diff).",
        epilog="Example: scan_gaming.py --root . --patch change.patch --fail-on S1",
    )
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--patch", type=Path, default=None, help="unified diff file to scan")
    p.add_argument("--diff", metavar="REF", default=None, help="scan `git diff -U0 REF`")
    p.add_argument("--fail-on", choices=("S0", "S1", "S2", "S3", "none"), default="S1")
    p.add_argument("--out", type=Path, default=None, help="write gaming_scan.json/.md here")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    root = args.root.resolve()
    if not root.is_dir():
        print(f"--root is not a directory: {root}", file=sys.stderr)
        return 2

    findings = scan_python_static(root) + scan_line_static(root) + scan_sidecars(root)
    if args.diff:
        try:
            proc = subprocess.run(["git", "-C", str(root), "diff", "-U0", args.diff],
                                  capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            print(f"git diff failed: {exc.stderr.strip()}", file=sys.stderr)
            return 2
        findings += scan_patch(proc.stdout)
    if args.patch:
        if not args.patch.exists():
            print(f"patch not found: {args.patch}", file=sys.stderr)
            return 2
        findings += scan_patch(args.patch.read_text())

    findings.sort(key=lambda f: (severity_rank(f["severity"]), f["location"], f["category"]))
    report = {
        "root": str(root),
        "fail_on": args.fail_on,
        "n_findings": len(findings),
        "by_severity": {s: sum(1 for f in findings if f["severity"] == s)
                        for s in ("S0", "S1", "S2", "S3")},
        "findings": findings,
    }

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "gaming_scan.json").write_text(json.dumps(report, indent=2) + "\n")
        lines = [f"# Gaming scan — {root}", "",
                 f"{len(findings)} finding(s); fail-on={args.fail_on}", ""]
        for f in findings:
            lines.append(f"- **{f['severity']} {f['category']}** {f['location']}: "
                         f"{f['message']}")
        (args.out / "gaming_scan.md").write_text("\n".join(lines) + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for f in findings:
            print(f"[{f['severity']}] {f['category']} {f['location']}: {f['message']}")
        print(f"{'CLEAN' if not findings else 'FINDINGS'}: {len(findings)} "
              f"(S0={report['by_severity']['S0']}, S1={report['by_severity']['S1']}, "
              f"S2={report['by_severity']['S2']})")

    if args.fail_on == "none":
        return 0
    threshold = severity_rank(args.fail_on)
    failing = [f for f in findings if severity_rank(f["severity"]) <= threshold]
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
