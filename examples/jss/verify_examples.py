"""Extract, verify and execute the JSS manuscript's CodeInput blocks.

The manuscript ``paper/jss/paper.tex`` is local-only and gitignored
(``.gitignore:187``); it is never copied into the repository and this script
never writes under ``paper/``.  ``BLOCKS.json`` is the committed registry of
the six code blocks at one recorded manuscript sha256: ordinal, section,
line range, code sha256, mapped corrected script, the status observed *as
printed*, an error signature and a one-line description of the correction.
It records identifiers, ranges and facts only -- no manuscript LaTeX or prose.

Commands
--------
Derive the registry from a manuscript (opt-in; needs the local file)::

    uv run python examples/jss/verify_examples.py --paper /path/to/paper.tex --write-registry

Verify the committed registry against that manuscript (opt-in)::

    uv run python examples/jss/verify_examples.py --paper /path/to/paper.tex

Verify and execute every self-contained block exactly as printed::

    uv run python examples/jss/verify_examples.py --paper /path/to/paper.tex --exec

Run the four corrected scripts with ``--fast``::

    uv run python examples/jss/verify_examples.py --run-fast

``--json`` prints the machine-readable result instead of the transcript.
Exit code 0 means every requested check passed; 1 means a mismatch, a failing
block or a failing corrected script.  Nothing here is used by production code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]
REGISTRY = PKG / "BLOCKS.json"
REGISTRY_SCHEMA = "vangja-jss-blocks/1"

SCRIPTS = (
    "examples/jss/01_canonical_session.py",
    "examples/jss/02_air_passengers.py",
    "examples/jss/03_multi_store.py",
    "examples/jss/04_transfer_bike_sales.py",
)
VALID_STATUSES = ("runs", "fails", "fragment")

BEGIN_RE = re.compile(r"^\\begin\{CodeInput\}\s*$", re.MULTILINE)
END_RE = re.compile(r"^\\end\{CodeInput\}\s*$", re.MULTILINE)
SECTION_RE = re.compile(
    r"\\(section|subsection)\*?\{([^}]*)\}(?:\s*\\label\{([^}]*)\})?", re.MULTILINE
)
NEXT_LABEL_RE = re.compile(r"^\s*\\label\{([^}]*)\}", re.MULTILINE)

# Curated facts keyed by ordinal.  The ranges, sections and code shas are
# derived from the manuscript; only the script map, the observed status and
# the correction description are curated here.
BLOCK_MAP: dict[int, dict] = {
    1: {
        "script": "examples/jss/01_canonical_session.py",
        "as_printed_status": "runs",
        "error_signature": None,
        "corrected_change": (
            "seed the fit; call predict(horizon=<days>, freq='D') and slice the "
            "out-of-sample first-of-month rows instead of freq='MS'; call "
            "plot(..., clip_to_data=False, file_path=<tempdir>) so the forecast "
            "is visible and nothing is written inside the repository; read the "
            "sha256-pinned offline copy of the loader output (DATA.json) so the "
            "run needs no network"
        ),
    },
    2: {
        "script": None,
        "as_printed_status": "fragment",
        "error_signature": "NameError: name 'LinearTrend' is not defined",
        "corrected_change": (
            "a fragment, not a session: the series variable is undefined in the "
            "block.  The runnable multi-series fixture is 03_multi_store.py"
        ),
    },
    3: {
        "script": "examples/jss/04_transfer_bike_sales.py",
        "as_printed_status": "fails",
        "error_signature": (
            "An attempt has been made to start a new process before the"
        ),
        "corrected_change": (
            "add the __main__ guard PyMC's multiprocessing start method needs; "
            "pass random_seed, target_accept and nuts_sampler='nutpie'; fit the "
            "short model on a held-out training slice; read the sha256-pinned "
            "offline copies of the two loader outputs (DATA.json)"
        ),
    },
    4: {
        "script": "examples/jss/02_air_passengers.py",
        "as_printed_status": "runs",
        "error_signature": None,
        "corrected_change": (
            "FourierSeasonality(period=365.25, series_order=5): the period unit is "
            "days, so 12 requests a twelve-day cycle on monthly data; seed the "
            "fit, slice the out-of-sample prediction rows, and read the "
            "sha256-pinned offline copy of the loader output (DATA.json)"
        ),
    },
    5: {
        "script": "examples/jss/03_multi_store.py",
        "as_printed_status": "fails",
        "error_signature": "AttributeError: 'tuple' object has no attribute 'reset_index'",
        "corrected_change": (
            "generate_multi_store_data() returns (DataFrame, list[dict]); unpack "
            "the tuple before fit and seed the fit"
        ),
    },
    6: {
        "script": "examples/jss/04_transfer_bike_sales.py",
        "as_printed_status": "fails",
        "error_signature": (
            "An attempt has been made to start a new process before the"
        ),
        "corrected_change": (
            "same __main__ guard and seeded, supported sampler as ordinal 3; "
            "keep the documented 91-day train/test split; read the sha256-pinned "
            "offline loader outputs (DATA.json)"
        ),
    },
}


@dataclass
class Block:
    ordinal: int
    section: str
    section_title: str
    line_start: int
    line_end: int
    code: str
    code_sha256: str
    paper_sha256: str


@dataclass
class Observed:
    ordinal: int
    status: str
    returncode: int | None = None
    error_tail: list[str] = field(default_factory=list)
    stdout_tail: list[str] = field(default_factory=list)
    error_text: str = ""


class VerificationError(RuntimeError):
    """A registry/manuscript mismatched or a requested check failed."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _slug(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "untitled"


def _sections(lines: list[str]) -> list[tuple[int, str, str]]:
    """Return (line_index, section_id, title) for every section/subsection."""
    text = "\n".join(lines)
    found: list[tuple[int, str, str]] = []
    for match in SECTION_RE.finditer(text):
        line_index = text[: match.start()].count("\n")
        title = " ".join(match.group(2).split())
        label = match.group(3)
        if not label:
            tail = text[match.end() :]
            leading = tail[: len(tail) - len(tail.lstrip("\n"))]
            label_match = NEXT_LABEL_RE.search(tail[len(leading) :]) if leading else None
            if label_match is not None and label_match.start() == 0:
                label = label_match.group(1)
        found.append((line_index, label or _slug(title), title))
    return found


def extract_blocks(paper_path: Path) -> list[Block]:
    """Extract every ``CodeInput`` block, its section and its line range."""
    raw = paper_path.read_bytes()
    paper_sha = sha256_bytes(raw)
    lines = raw.decode("utf-8").splitlines()
    sections = _sections(lines)

    blocks: list[Block] = []
    position = 0
    ordinal = 0
    while True:
        begin = BEGIN_RE.search("\n".join(lines), position)
        if begin is None:
            break
        begin_line = "\n".join(lines)[: begin.start()].count("\n")
        end = END_RE.search("\n".join(lines), begin.end())
        if end is None:
            raise VerificationError(
                f"{paper_path}: CodeInput opened at line {begin_line + 1} is never closed"
            )
        end_line = "\n".join(lines)[: end.start()].count("\n")
        if end_line <= begin_line:
            raise VerificationError(
                f"{paper_path}: empty CodeInput block at lines {begin_line + 1}-{end_line + 1}"
            )
        code = "\n".join(lines[begin_line + 1 : end_line]) + "\n"
        ordinal += 1
        preceding = [item for item in sections if item[0] < begin_line]
        section_id, section_title = (
            (preceding[-1][1], preceding[-1][2]) if preceding else ("none", "none")
        )
        blocks.append(
            Block(
                ordinal=ordinal,
                section=section_id,
                section_title=section_title,
                line_start=begin_line + 1,
                line_end=end_line + 1,
                code=code,
                code_sha256=sha256_bytes(code.encode("utf-8")),
                paper_sha256=paper_sha,
            )
        )
        position = end.end()
    return blocks


def derive_registry(paper_path: Path) -> dict:
    blocks = extract_blocks(paper_path)
    if len(blocks) != len(BLOCK_MAP):
        raise VerificationError(
            f"{paper_path}: found {len(blocks)} CodeInput blocks, the curated map has "
            f"{len(BLOCK_MAP)} entries; update BLOCK_MAP deliberately"
        )
    entries = []
    for block in blocks:
        facts = BLOCK_MAP[block.ordinal]
        script = facts["script"]
        if script is not None and not (ROOT / script).is_file():
            raise VerificationError(f"block {block.ordinal}: mapped script {script} does not exist")
        if facts["as_printed_status"] not in VALID_STATUSES:
            raise VerificationError(
                f"block {block.ordinal}: invalid status {facts['as_printed_status']!r}"
            )
        entries.append(
            {
                "ordinal": block.ordinal,
                "section": block.section,
                "line_start": block.line_start,
                "line_end": block.line_end,
                "code_sha256": block.code_sha256,
                "paper_sha256": block.paper_sha256,
                "script": script,
                "as_printed_status": facts["as_printed_status"],
                "error_signature": facts["error_signature"],
                "corrected_change": facts["corrected_change"],
            }
        )
    return {
        "schema": REGISTRY_SCHEMA,
        "note": (
            "Generated by examples/jss/verify_examples.py --write-registry from the "
            "local, gitignored manuscript; records identifiers, ranges and facts only. "
            "No manuscript LaTeX or prose is reproduced here."
        ),
        "paper": "paper/jss/paper.tex",
        "paper_sha256": blocks[0].paper_sha256 if blocks else None,
        "n_blocks": len(entries),
        "blocks": entries,
    }


def load_registry(path: Path = REGISTRY) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_registry(registry: dict) -> list[str]:
    """Structural checks that a clone can run without the manuscript."""
    errors: list[str] = []
    if registry.get("schema") != REGISTRY_SCHEMA:
        errors.append(f"BLOCKS.json: schema {registry.get('schema')!r} != {REGISTRY_SCHEMA!r}")
    blocks = registry.get("blocks") or []
    if registry.get("n_blocks") != len(blocks):
        errors.append(f"BLOCKS.json: n_blocks={registry.get('n_blocks')!r} != {len(blocks)} entries")
    if not blocks:
        errors.append("BLOCKS.json: no blocks")
        return errors
    previous_end = 0
    for index, block in enumerate(blocks, start=1):
        if block.get("ordinal") != index:
            errors.append(f"BLOCKS.json: block {index} has ordinal {block.get('ordinal')!r}")
        for key in (
            "section",
            "line_start",
            "line_end",
            "code_sha256",
            "paper_sha256",
            "script",
            "as_printed_status",
            "error_signature",
            "corrected_change",
        ):
            if key not in block:
                errors.append(f"BLOCKS.json: block {index} is missing {key}")
        status = block.get("as_printed_status")
        if status not in VALID_STATUSES:
            errors.append(f"BLOCKS.json: block {index} status {status!r} is not one of {VALID_STATUSES}")
        start, end = block.get("line_start"), block.get("line_end")
        if not isinstance(start, int) or not isinstance(end, int) or start >= end:
            errors.append(f"BLOCKS.json: block {index} has invalid range {start!r}-{end!r}")
            continue
        if start <= previous_end:
            errors.append(
                f"BLOCKS.json: block {index} range {start}-{end} overlaps or is not increasing "
                f"(previous end {previous_end})"
            )
        previous_end = end
        script = block.get("script")
        if status == "fragment":
            if script is not None:
                errors.append(f"BLOCKS.json: fragment block {index} must not map to a script")
        elif script is None:
            errors.append(f"BLOCKS.json: executable block {index} has no mapped script")
        elif not (ROOT / script).is_file():
            errors.append(f"BLOCKS.json: block {index} maps to missing script {script}")
        elif script not in SCRIPTS:
            errors.append(f"BLOCKS.json: block {index} maps to an unregistered script {script}")
        if status == "fails" and not block.get("error_signature"):
            errors.append(f"BLOCKS.json: failing block {index} has no error_signature")
        if len(str(block.get("corrected_change", ""))) < 20:
            errors.append(f"BLOCKS.json: block {index} corrected_change is not descriptive")
        if block.get("paper_sha256") != registry.get("paper_sha256"):
            errors.append(f"BLOCKS.json: block {index} paper_sha256 differs from the registry value")
    return errors


def verify_against_paper(registry: dict, paper_path: Path) -> list[str]:
    errors = validate_registry(registry)
    if errors:
        return errors
    if sha256_file(paper_path) != registry.get("paper_sha256"):
        errors.append(
            f"{paper_path}: sha256 {sha256_file(paper_path)} != recorded "
            f"{registry.get('paper_sha256')}; the manuscript changed -- re-derive BLOCKS.json"
        )
        return errors
    blocks = extract_blocks(paper_path)
    if len(blocks) != registry.get("n_blocks"):
        errors.append(
            f"{paper_path}: {len(blocks)} CodeInput blocks != registry n_blocks "
            f"{registry.get('n_blocks')}"
        )
        return errors
    for derived, recorded in zip(blocks, registry["blocks"]):
        for key in ("ordinal", "section", "line_start", "line_end", "code_sha256"):
            if getattr(derived, key) != recorded.get(key):
                errors.append(
                    f"block {derived.ordinal}: {key} {getattr(derived, key)!r} != "
                    f"recorded {recorded.get(key)!r}"
                )
    return errors


def _tail(text: str, limit: int = 25) -> list[str]:
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-limit:]


def execute_blocks(registry: dict, paper_path: Path, timeout: float) -> list[Observed]:
    """Run every self-contained block exactly as printed, in a temp directory."""
    blocks = extract_blocks(paper_path)
    observed: list[Observed] = []
    with tempfile.TemporaryDirectory(prefix="vangja_jss_blocks_") as tmp:
        tmpdir = Path(tmp)
        for derived, recorded in zip(blocks, registry["blocks"]):
            if recorded["as_printed_status"] == "fragment":
                observed.append(Observed(ordinal=derived.ordinal, status="fragment"))
                continue
            script = tmpdir / f"block_{derived.ordinal:02d}.py"
            script.write_text(derived.code, encoding="utf-8")
            env = dict(os.environ)
            env["MPLBACKEND"] = "Agg"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            try:
                completed = subprocess.run(
                    [sys.executable, str(script)],
                    cwd=tmpdir,
                    env=env,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as exc:
                observed.append(
                    Observed(
                        ordinal=derived.ordinal,
                        status="fails",
                        returncode=None,
                        error_tail=[f"TimeoutExpired after {timeout:.0f}s"],
                        stdout_tail=_tail((exc.stdout or "") if isinstance(exc.stdout, str) else ""),
                        error_text=f"TimeoutExpired after {timeout:.0f}s",
                    )
                )
                continue
            status = "runs" if completed.returncode == 0 else "fails"
            observed.append(
                Observed(
                    ordinal=derived.ordinal,
                    status=status,
                    returncode=completed.returncode,
                    error_tail=_tail(completed.stderr),
                    stdout_tail=_tail(completed.stdout),
                    error_text=completed.stderr,
                )
            )
    return observed


def compare_observations(registry: dict, observed: list[Observed]) -> list[str]:
    errors: list[str] = []
    for result in observed:
        recorded = registry["blocks"][result.ordinal - 1]
        expected = recorded["as_printed_status"]
        if expected == "fragment":
            if result.status != "fragment":
                errors.append(f"block {result.ordinal}: expected fragment, executed as {result.status}")
            continue
        if result.status != expected:
            errors.append(
                f"block {result.ordinal}: observed {result.status}, registry records {expected}"
            )
            continue
        if expected == "fails":
            signature = recorded.get("error_signature") or ""
            if signature and signature not in result.error_text:
                errors.append(
                    f"block {result.ordinal}: recorded error signature not found in the observed tail"
                )
    return errors


def run_fast_scripts(timeout: float) -> list[dict]:
    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="vangja_jss_fast_") as tmp:
        env = dict(os.environ)
        env["MPLBACKEND"] = "Agg"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        # The corrected scripts read the sha256-pinned fixtures: an unroutable
        # proxy proves the fast path makes no network request.
        env["HTTP_PROXY"] = env["HTTPS_PROXY"] = env["ALL_PROXY"] = "http://127.0.0.1:9"
        env["NO_PROXY"] = ""
        for relpath in SCRIPTS:
            completed = subprocess.run(
                [sys.executable, str(ROOT / relpath), "--fast"],
                cwd=tmp,
                env=env,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            summary = None
            lines = [line for line in completed.stdout.splitlines() if line.strip()]
            if lines and lines[-1].startswith("{"):
                summary = json.loads(lines[-1])
            results.append(
                {
                    "script": relpath,
                    "returncode": completed.returncode,
                    "summary": summary,
                    "error_tail": _tail(completed.stderr, 10) if completed.returncode else [],
                }
            )
    return results


def _git_head() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def write_package_manifest() -> dict:
    """Freeze MANIFEST.json + SHA256SUMS for the examples package."""
    registry = load_registry()
    errors = validate_registry(registry)
    if errors:
        raise VerificationError("; ".join(errors))
    head = _git_head()
    if head is None:
        raise VerificationError("--freeze-manifest needs a git worktree")
    files: dict[str, str] = {}
    for path in sorted(PKG.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        if path.name in {"SHA256SUMS", "MANIFEST.json"}:
            continue
        files[relative] = sha256_file(path)
    manifest = {
        "schema": "vangja-jss-examples-manifest/1",
        "task_id": "T-027",
        "origin": "PLAN:B-06 (WORK half; B-06 is NOT complete until PAPER rewrites the blocks and compiles)",
        "code_head": head,
        # The pre-merge provenance gate recognises ``code_head_sha``/``commit_sha``
        # only; both keys name the same tree-containing commit.
        "code_head_sha": head,
        "code_head_semantics": (
            "the commit whose tree contains the files hashed below; the commit that "
            "adds MANIFEST.json and SHA256SUMS is its child and changes no example byte"
        ),
        "paper": registry["paper"],
        "paper_sha256": registry["paper_sha256"],
        "seeds": {"examples": 42},
        "commands": {
            "verify_registry": "uv run python examples/jss/verify_examples.py",
            "verify_against_manuscript": (
                "uv run python examples/jss/verify_examples.py --paper /path/to/paper/jss/paper.tex"
            ),
            "execute_as_printed": (
                "uv run python examples/jss/verify_examples.py --paper /path/to/paper/jss/paper.tex --exec"
            ),
            "run_fast": "uv run python examples/jss/verify_examples.py --run-fast",
            "freeze_manifest": "uv run python examples/jss/verify_examples.py --freeze-manifest",
        },
        "blocks": [
            {
                "ordinal": block["ordinal"],
                "section": block["section"],
                "line_start": block["line_start"],
                "line_end": block["line_end"],
                "script": block["script"],
                "as_printed_status": block["as_printed_status"],
            }
            for block in registry["blocks"]
        ],
        "files": files,
    }
    (PKG / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    sums = []
    for relative, digest in sorted(files.items()):
        sums.append(f"{digest}  {relative}")
    sums.append(f"{sha256_file(PKG / 'MANIFEST.json')}  examples/jss/MANIFEST.json")
    (PKG / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper", type=Path, default=None, help="path to the local paper/jss/paper.tex")
    parser.add_argument("--write-registry", action="store_true", help="derive BLOCKS.json from --paper")
    parser.add_argument("--exec", dest="execute", action="store_true", help="execute each block as printed")
    parser.add_argument("--run-fast", action="store_true", help="run the four corrected scripts with --fast")
    parser.add_argument("--timeout", type=float, default=600.0, help="per-block/per-script timeout seconds")
    parser.add_argument("--freeze-manifest", action="store_true", help="write MANIFEST.json + SHA256SUMS")
    parser.add_argument("--json", action="store_true", help="print a machine-readable result")
    args = parser.parse_args(argv)

    payload: dict = {"ok": False, "errors": [], "registry": None, "blocks": [], "fast": []}
    errors: list[str] = []

    if args.write_registry:
        if args.paper is None:
            print("ERROR: --write-registry needs --paper", file=sys.stderr)
            return 1
        try:
            registry = derive_registry(args.paper)
        except VerificationError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        REGISTRY.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
        payload["registry"] = str(REGISTRY)
        payload["blocks"] = registry["blocks"]
        print(f"wrote {REGISTRY} ({registry['n_blocks']} blocks, paper sha256 {registry['paper_sha256']})")

    if args.freeze_manifest:
        try:
            manifest = write_package_manifest()
        except VerificationError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        payload["ok"] = True
        payload["registry"] = str(REGISTRY)
        payload["manifest"] = str(PKG / "MANIFEST.json")
        print(
            f"wrote MANIFEST.json + SHA256SUMS: {len(manifest['files'])} files "
            f"(head {manifest['code_head_sha']}, paper sha256 {manifest['paper_sha256']})"
        )
        if args.json:
            print(json.dumps(payload, indent=2))
        return 0

    registry = load_registry()
    payload["registry"] = str(REGISTRY)
    payload["blocks"] = registry["blocks"]
    errors.extend(validate_registry(registry))

    observed: list[Observed] = []
    if args.paper is not None:
        errors.extend(verify_against_paper(registry, args.paper))
    elif args.execute:
        errors.append("--exec needs --paper")

    if args.execute and args.paper is not None and not errors:
        observed = execute_blocks(registry, args.paper, args.timeout)
        payload["observed"] = [
            {
                "ordinal": item.ordinal,
                "status": item.status,
                "returncode": item.returncode,
                "error_tail": item.error_tail,
                "stdout_tail": item.stdout_tail,
            }
            for item in observed
        ]
        errors.extend(compare_observations(registry, observed))
        if not args.json:
            for item in observed:
                print(f"block {item.ordinal}: {item.status} (returncode {item.returncode})")
                signature = registry["blocks"][item.ordinal - 1].get("error_signature")
                if signature and signature in item.error_text:
                    print(f"    signature matched: {signature}")
                for line in item.error_tail[-6:]:
                    print(f"    | {line}")

    if args.run_fast:
        fast = run_fast_scripts(args.timeout)
        payload["fast"] = fast
        for result in fast:
            if result["returncode"] != 0:
                errors.append(f"{result['script']} --fast exited {result['returncode']}")
            elif not result["summary"] or "seed" not in result["summary"]:
                errors.append(f"{result['script']} --fast printed no JSON summary with a seed")
        if not args.json:
            for result in fast:
                print(f"{result['script']} --fast -> exit {result['returncode']}: {result['summary']}")

    payload["errors"] = errors
    payload["ok"] = not errors
    if args.json:
        print(json.dumps(payload, indent=2))
    elif errors:
        for message in errors:
            print(f"FAIL: {message}", file=sys.stderr)
        print(f"verification failed with {len(errors)} problem(s)", file=sys.stderr)
    elif not (args.execute or args.run_fast or args.write_registry):
        print(f"registry OK: {registry['n_blocks']} blocks, paper sha256 {registry['paper_sha256']}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
