"""Check that every decimal in the manuscripts is backed by a claim.

A claim entry names the artifact and (optionally) the manifest SHA that produced
the number. The check is deliberately numeric: rounding a number without
updating its claim fails, because the printed value is what the reader sees.

Usage:
    uv run python paper/claims_check.py            # scan main + jss
    uv run python paper/claims_check.py --paper main
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "paper" / "CLAIMS.json"

# Commands whose arguments are identifiers, not data.
STRIP_COMMANDS = [
    "cite", "citep", "citet", "ref", "eqref", "label", "input", "include",
    "bibliography", "bibliographystyle", "url", "href", "includegraphics",
    "usepackage", "documentclass", "begin", "end", "newcommand", "renewcommand",
    "setlength", "hspace", "vspace", "cline", "multicolumn", "texttt", "parbox", "fbox",
]

DECIMAL = re.compile(r"(?<![A-Za-z0-9_.])(\d+\.\d+)(?![\d.])")


def strip_tex(text: str) -> str:
    text = re.sub(r"(?<!\\)%.*", "", text)
    for command in STRIP_COMMANDS:
        text = re.sub(r"\\" + command + r"\*?(?:\[[^\]]*\])?\{[^{}]*\}", " ", text)
    # Tables have many \hline/spec tokens; keep the numbers.
    return text


def claimed_values(claims: list[dict]) -> dict[float, dict]:
    values: dict[float, dict] = {}
    for claim in claims:
        raw = str(claim.get("value", "")).replace("%", "").replace(",", "").strip()
        try:
            values[round(float(raw), 10)] = claim
        except (TypeError, ValueError):
            continue
    return values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", choices=["main", "jss", "all"], default="all")
    args = ap.parse_args()
    payload = json.loads(CLAIMS.read_text())
    claims = payload.get("claims", [])
    ignore = {float(v) for v in payload.get("ignore", []) if str(v).replace(".", "", 1).isdigit()}
    known = claimed_values(claims)

    papers = ["main", "jss"] if args.paper == "all" else [args.paper]
    unbacked: list[str] = []
    missing_artifacts: list[str] = []
    checked = 0
    for paper in papers:
        tex_files = sorted((ROOT / "paper" / paper).glob("*.tex")) + sorted(
            (ROOT / "paper" / paper / "generated").glob("*.tex")
        )
        for tex in tex_files:
            text = strip_tex(tex.read_text())
            for match in DECIMAL.finditer(text):
                token = match.group(1)
                value = round(float(token), 10)
                checked += 1
                if value in ignore:
                    continue
                if value not in known:
                    line = text[: match.start()].count("\n") + 1
                    unbacked.append(f"{tex.relative_to(ROOT)}:{line}: {token}")

    for claim in claims:
        artifact = claim.get("artifact")
        if not artifact:
            missing_artifacts.append(f"{claim.get('id', '?')}: no artifact")
            continue
        path = (ROOT / artifact).resolve()
        if not path.exists():
            missing_artifacts.append(f"{claim.get('id', '?')}: {artifact} does not exist")

    print(f"scanned {checked} decimal number(s) across {len(papers)} paper(s); {len(claims)} claim(s)")
    if missing_artifacts:
        print("\nclaims whose artifact is missing:")
        for item in missing_artifacts:
            print(f"  - {item}")
    if unbacked:
        print("\nunbacked decimals (add a claim with the printed value and its artifact):")
        for item in unbacked:
            print(f"  - {item}")
    if unbacked or missing_artifacts:
        raise SystemExit(1)
    print("every decimal is backed by a claim with an existing artifact")


if __name__ == "__main__":
    main()
