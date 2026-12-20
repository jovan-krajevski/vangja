"""Visual inspection of rendered table pages using one subagent per PNG.

The paper pipeline renders every PDF page that contains a ``Table N.`` caption
to a single PNG and asks a fresh, no-tool pi subagent to inspect only that one
image.  One image per subagent keeps the visual context small and deterministic.
The result is saved under the paper stage as ``visual_qa/visual_qa.json``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from .runtime import CommandError

TABLE_CAPTION_RE = re.compile(r"(?m)^\s*Table\s+\d+[.:]")

PROMPT = (
    "You are inspecting ONE rendered PDF page PNG containing one or more tables. "
    "Look only at the attached image. Check that every table is readable: no clipped or "
    "off-page columns, no overlapping text, no unreadably tiny font, no broken alignment, "
    "and captions are not colliding with tables. Reply with exactly one line beginning "
    "PASS: or FAIL: followed by a short reason. Do not inspect any other page or file."
)


def _model_config(root: Path) -> tuple[str, str]:
    provider = "opencode-go"
    model = "deepseek-v4.1-flash"
    path = root / ".pi" / "config" / "model.json"
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        provider = str(cfg.get("provider", provider))
        model = str(cfg.get("model", model))
    except Exception:
        pass
    return provider, model


def find_table_pages(pdf_path: Path, *, run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> list[int]:
    """Return 1-based PDF page numbers that contain a Table caption."""
    pages: list[int] = []
    # Get page count via pdfinfo.
    info = run(["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=True)
    m = re.search(r"Pages:\s+(\d+)", info.stdout)
    if not m:
        raise CommandError(f"could not determine page count of {pdf_path}")
    n_pages = int(m.group(1))
    for page in range(1, n_pages + 1):
        txt = run(
            ["pdftotext", "-f", str(page), "-l", str(page), "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        if TABLE_CAPTION_RE.search(txt):
            pages.append(page)
    return pages


def render_page_png(pdf_path: Path, page: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"table_page_{page:03d}"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "120", "-f", str(page), "-l", str(page), str(pdf_path), str(prefix)],
        capture_output=True,
        text=True,
        check=True,
    )
    matches = sorted(out_dir.glob(f"table_page_{page:03d}-*.png"))
    if not matches:
        raise CommandError(f"pdftoppm produced no PNG for page {page}")
    return matches[0]


def _run_subagent(root: Path, png: Path, prompt: str, *, timeout: int = 240) -> tuple[int, str, str]:
    provider, model = _model_config(root)
    cmd = [
        "pi",
        "-p",
        "--no-session",
        "--no-extensions",
        "--no-context-files",
        "--no-tools",
        "--provider",
        provider,
        "--model",
        model,
        f"@{png}",
        prompt,
    ]
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout)
    return int(proc.returncode), proc.stdout.strip(), proc.stderr.strip()


def parse_verdict(text: str) -> str:
    for line in (text or "").splitlines():
        s = line.strip()
        if s.upper().startswith("PASS"):
            return "PASS"
        if s.upper().startswith("FAIL"):
            return "FAIL"
    return "ERROR"


def run_visual_table_qa(
    root: Path,
    spec,
    pdf_path: Path,
    out_dir: Path,
    *,
    run_subagent: Callable[[Path, Path, str], tuple[int, str, str]] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = find_table_pages(pdf_path)
    if not pages:
        raise CommandError(f"visual QA found no table pages in {pdf_path}")
    runner = run_subagent or (lambda r, png, prompt: _run_subagent(r, png, prompt))
    rows: list[dict[str, Any]] = []
    for page in pages:
        png = render_page_png(pdf_path, page, out_dir / "png")
        try:
            code, stdout, stderr = runner(root, png, PROMPT)
            verdict = parse_verdict(stdout)
            rows.append(
                {
                    "page": page,
                    "png": png.relative_to(root).as_posix() if png.is_relative_to(root) else str(png),
                    "returncode": code,
                    "verdict": verdict,
                    "response": stdout,
                    "stderr": stderr[-1000:],
                    "passed": verdict == "PASS" and code == 0,
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "page": page,
                    "png": png.relative_to(root).as_posix() if png.is_relative_to(root) else str(png),
                    "returncode": -1,
                    "verdict": "ERROR",
                    "response": "",
                    "stderr": f"{type(exc).__name__}: {exc}",
                    "passed": False,
                }
            )
    summary = {
        "schema": "vangja-next-visual-qa/1",
        "dataset_id": spec.dataset_id,
        "slug": spec.slug,
        "pdf": pdf_path.relative_to(root).as_posix() if pdf_path.is_relative_to(root) else str(pdf_path),
        "n_table_pages": len(rows),
        "n_passed": sum(1 for r in rows if r["passed"]),
        "passed": all(r["passed"] for r in rows),
        "one_png_per_subagent": True,
        "rows": rows,
    }
    (out_dir / "visual_qa.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


__all__ = [
    "find_table_pages",
    "render_page_png",
    "parse_verdict",
    "run_visual_table_qa",
    "PROMPT",
]
