"""Deterministic manuscript layout fixes applied by ``/loop/dataset/{ID}/paper``.

These are layout-only edits to the local-only ``paper/`` tree:

* place dataset appendices before the bibliography (and keep them inside the
  appendix part of the manuscript);
* add float barriers so result/appendix tables cannot drift past appendices or
  references;
* make generated tables readable by removing the old ``\\resizebox`` shrink and
  switching wide tables to landscape ``sidewaystable`` with an explicit,
  readable font size;
* load the required LaTeX packages idempotently.

No empirical value, claim, caption wording or generated table content is
changed here; the build/claims checks remain authoritative.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_BIB_MARKERS = (
    r"\bibliographystyle",
    r"\bibliography{",
    r"\begin{thebibliography}",
    r"\printbibliography",
)

_PACKAGE_RE = re.compile(r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\}")


def _find_bibliography_pos(text: str) -> int | None:
    positions = []
    for marker in _BIB_MARKERS:
        idx = text.find(marker)
        if idx >= 0:
            positions.append(idx)
    return min(positions) if positions else None


def ensure_layout_packages(text: str) -> str:
    """Ensure rotating, float and placeins packages are loaded once."""
    additions: list[str] = []
    for package, line in (
        ("rotating", r"\usepackage{rotating}"),
        ("float", r"\usepackage{float}"),
        ("placeins", r"\usepackage[section]{placeins}"),
    ):
        if not re.search(r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\b" + package + r"\b", text):
            additions.append(line)
    if not additions:
        return text
    insert_block = "\n".join(additions) + "\n"
    marker = r"\begin{document}"
    idx = text.find(marker)
    if idx < 0:
        return text + "\n" + insert_block
    # Prefer loading layout packages near the other package declarations,
    # before hyperref when possible.
    hyperref = re.search(r"\\usepackage(?:\[[^\]]*\])?\{hyperref\}", text[:idx])
    if hyperref is not None:
        pos = hyperref.start()
        return text[:pos] + insert_block + text[pos:]
    return text[:idx] + insert_block + text[idx:]


def _ensure_float_barrier_before(text: str, marker: str) -> str:
    idx = text.find(marker)
    if idx < 0:
        return text
    prefix = text[:idx].rstrip()
    if prefix.endswith(r"\FloatBarrier") or prefix.endswith(r"\clearpage"):
        return text
    return prefix + "\n\\FloatBarrier\n" + text[idx:]


def ensure_float_barriers(text: str) -> str:
    """Keep floats from drifting across appendix and bibliography boundaries."""
    text = _ensure_float_barrier_before(text, r"\appendix")
    bib_pos = _find_bibliography_pos(text)
    if bib_pos is not None:
        marker = text[bib_pos:]
        # Insert one barrier immediately before the first bibliography command.
        prefix = text[:bib_pos].rstrip()
        if not (prefix.endswith(r"\FloatBarrier") or prefix.endswith(r"\clearpage")):
            text = prefix + "\n\\FloatBarrier\n" + marker
    # Collapse consecutive barriers left by repeated idempotent layout passes.
    text = re.sub(
        r"(?:\\FloatBarrier[ \t]*\n[ \t]*){2,}", r"\\FloatBarrier" + "\n", text
    )
    return text


def place_dataset_appendix(text: str, input_name: str) -> str:
    """Insert/move a dataset appendix input before the bibliography.

    Existing occurrences are removed first so a manuscript that previously had
    the appendix after the references is repaired deterministically.  The
    appendix stays after existing appendices, inside ``\\appendix``, with a
    float barrier before it.
    """
    line = f"\\input{{{input_name}}}"
    existing = re.compile(
        r"(?m)^[ \t]*" + re.escape(line) + r"[ \t]*\n(?:[ \t]*\n)*"
    )
    text = existing.sub("", text)
    bib_pos = _find_bibliography_pos(text)
    if bib_pos is None:
        bib_pos = text.rfind(r"\end{document}")
        if bib_pos < 0:
            raise ValueError("manuscript has no bibliography and no \\end{document} marker")
    # Keep dataset appendices before the moved legacy case-study appendix.
    legacy_match = re.search(r"\\section\{(?:Legacy|Earlier) case studies[,:][^\n]*\n", text[:bib_pos])
    if legacy_match is not None:
        bib_pos = legacy_match.start()
    prefix = text[:bib_pos].rstrip()
    suffix = text[bib_pos:].lstrip("\n")
    if not re.search(r"\\appendix\b", prefix):
        prefix += "\n\\appendix"
    if not prefix.endswith(r"\FloatBarrier"):
        prefix += "\n\\FloatBarrier"
    return prefix + "\n" + line + "\n\n" + suffix


def place_dataset_appendices(text: str, filenames: list[str]) -> str:
    """Ensure all dataset appendix inputs appear once, in order, after \\appendix."""
    bib = _find_bibliography_pos(text)
    if bib is None:
        bib = text.rfind(r"\end{document}")
        if bib < 0:
            raise ValueError("manuscript has no bibliography and no \\end{document} marker")
    suffix = text[bib:]
    app_m = re.search(r"\\appendix\b", text[:bib])
    if app_m is not None:
        prefix = text[: app_m.start()]
        # Remove an old inline legacy appendix placed before \\appendix.
        legacy_before = re.search(r"\\section\{(?:Legacy|Earlier) case studies[,:][^\n]*\n", prefix)
        if legacy_before is not None:
            prefix = prefix[: legacy_before.start()]
    else:
        prefix = text[:bib]
    prefix = re.sub(r"(?m)^[ \t]*\\input\{dataset_appendix_[^}]+\}[ \t]*\n?", "", prefix).rstrip()
    if not re.search(r"\\appendix\b", prefix):
        prefix += "\n\\appendix"
    inputs = "\n\n".join(f"\\FloatBarrier\n\\input{{{name}}}" for name in filenames)
    return prefix + "\n\n" + inputs + "\n\n\\FloatBarrier\n" + suffix.lstrip("\n")

def _count_columns_from_table_text(table_text: str) -> int:
    spec_match = re.search(r"\\begin\{tabular\*?\}\{([^}]*)\}", table_text)
    if spec_match:
        spec = spec_match.group(1)
        ncols = len(re.findall(r"[lcr]|p\{[^{}]*\}|m\{[^{}]*\}|b\{[^{}]*\}|X", spec))
        if ncols > 0:
            return ncols
    max_cells = 0
    for line in table_text.splitlines():
        if line.lstrip().startswith("%"):
            continue
        if "\\multicolumn" in line:
            continue
        if " & " in line:
            max_cells = max(max_cells, line.count(" & ") + 1)
    return max_cells or 1


def _columns_for_block(body: str, paper_dir: Path) -> int:
    match = re.search(r"\\input\{([^}]+\.tex)\}", body)
    if match:
        rel = match.group(1)
        path = paper_dir / rel
        if path.is_file():
            return _count_columns_from_table_text(path.read_text(encoding="utf-8"))
    return _count_columns_from_table_text(body)


_TABLE_ENV_RE = re.compile(
    r"\\begin\{(table|sidewaystable)\}(\[[^\]]*\])?(.*?)\\end\{\1\}",
    re.DOTALL,
)


def normalize_table_layout(text: str, paper_dir: Path) -> tuple[str, dict[str, Any]]:
    """Make table floats readable and keep wide tables on landscape pages."""
    info: dict[str, Any] = {"tables": 0, "landscape": 0, "portrait": 0}
    font_re = re.compile(
        r"(?m)^[ \t]*\\(?:tiny|scriptsize|footnotesize|small|normalsize)[ \t]*\n?"
    )
    tabcolsep_re = re.compile(
        r"(?m)^[ \t]*\\setlength\{\\tabcolsep\}\{[^}]*\}[ \t]*\n?"
    )

    def repl(match: re.Match[str]) -> str:
        body = match.group(3)
        ncols = _columns_for_block(body, paper_dir)
        wide = ncols >= 8
        new_env = "sidewaystable" if wide else "table"
        if ncols >= 12:
            font = r"\scriptsize"
            tabcolsep = "2pt"
        elif wide:
            font = r"\footnotesize"
            tabcolsep = "3pt"
        elif ncols <= 5:
            font = r"\small"
            tabcolsep = "4pt"
        else:
            font = r"\footnotesize"
            tabcolsep = "3pt"
        body = font_re.sub("", body)
        body = tabcolsep_re.sub("", body)
        # Remove legacy adjustbox wrappers left by earlier layout runs.
        body = re.sub(r"(?m)^[ \t]*\\begin\{adjustbox\}\{[^\n]*\}[ \t]*\n?", "", body)
        body = re.sub(r"(?m)^[ \t]*\\end\{adjustbox\}[ \t]*\n?", "", body)
        body = re.sub(r"\n{3,}", "\n\n", body)
        injection = f"\n{font}\n\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n"
        if r"\centering" in body:
            body = body.replace(r"\centering", r"\centering" + injection, 1)
        else:
            body = injection + body
        body = re.sub(r"\n{3,}", "\n\n", body)
        info["tables"] += 1
        info["landscape" if wide else "portrait"] += 1
        return f"\\begin{{{new_env}}}[!htbp]{body}\\end{{{new_env}}}"

    new_text = _TABLE_ENV_RE.sub(repl, text)
    return new_text, info


def apply_paper_layout(
    text: str,
    paper_dir: Path,
    *,
    appendix_input: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Apply all deterministic layout fixes to a main-manuscript source."""
    text = ensure_layout_packages(text)
    if appendix_input:
        text = place_dataset_appendix(text, appendix_input)
    text = ensure_float_barriers(text)
    text, table_info = normalize_table_layout(text, paper_dir)
    info: dict[str, Any] = {
        "packages_ensured": ["rotating", "float", "placeins"],
        "appendix_input": appendix_input,
        "table_layout": table_info,
    }
    return text, info
