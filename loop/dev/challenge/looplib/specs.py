"""Spec-file discovery, validation, listing and challenge-log updates.

A spec is the normative record for one contract.  Front matter is a small
YAML subset; the ten required Markdown sections are validated before a spec is
considered runnable.  All updates are explicit and leave a durable log entry.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .paths import (
    SPEC_AREA_ORDER,
    SPEC_STATUSES,
    SPECS,
    ensure_directories,
    relative_to_root,
)

REQUIRED_FRONT_MATTER_KEYS = (
    "spec_id",
    "title",
    "status",
    "revision",
    "last_updated",
    "current_code_refs",
    "related_specs",
    "related_tests",
    "ledger_ids",
)

REQUIRED_SECTION_TITLES = (
    "Purpose and scope",
    "Notation, units, coordinate spaces, and shapes",
    "Mathematical specification",
    "Assumptions, identifiability, and justification",
    "Code-to-spec mapping",
    "Contracts and invariants",
    "Challenge hypotheses and probes",
    "Empirical status",
    "Update and reversal instructions",
    "Challenge log",
)


class SpecError(ValueError):
    """Raised when a spec is missing, malformed or unknown."""


def _parse_scalar(value: str) -> Any:
    raw = value.strip()
    if raw == "":
        return None
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    if raw.startswith("{") and raw.endswith("}"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    if (raw.startswith('"') and raw.endswith('"')) or (
        raw.startswith("'") and raw.endswith("'")
    ):
        return raw[1:-1]
    low = raw.lower()
    if low in {"true", "false"}:
        return low == "true"
    if low in {"null", "none", "~"}:
        return None
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    if re.fullmatch(r"-?\d+\.\d+", raw):
        return float(raw)
    return raw


def parse_front_matter(text: str) -> tuple[dict[str, Any], str, str]:
    """Parse a small YAML front-matter block and return (data, body, raw)."""
    if not text.startswith("---"):
        raise SpecError("spec is missing YAML front matter")
    parts = text.split("---", 2)
    if len(parts) < 3:
        raise SpecError("spec front matter is not closed with ---")
    raw = parts[1]
    body = parts[2].lstrip("\n")
    data: dict[str, Any] = {}
    current_key: str | None = None
    for raw_line in raw.splitlines():
        line = raw_line.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith((" ", "\t")):
            if current_key is None:
                raise SpecError(f"indented front-matter value without key: {line!r}")
            stripped = line.strip()
            if stripped.startswith("-"):
                item = stripped[1:].strip()
                existing = data.get(current_key)
                if existing is None:
                    existing = []
                    data[current_key] = existing
                if isinstance(existing, list) and item:
                    existing.append(_parse_scalar(item))
            elif ":" in stripped:
                sub_key, sub_val = stripped.split(":", 1)
                existing = data.get(current_key)
                if not isinstance(existing, dict):
                    existing = {}
                    data[current_key] = existing
                existing[sub_key.strip()] = _parse_scalar(sub_val)
            continue
        if ":" not in line:
            raise SpecError(f"invalid front-matter line: {line!r}")
        key, value = line.split(":", 1)
        current_key = key.strip()
        value = value.strip()
        if value == "":
            data[current_key] = []
        else:
            data[current_key] = _parse_scalar(value)
    return data, body, raw


def required_sections_present(body: str) -> tuple[bool, list[str]]:
    missing: list[str] = []
    headings = re.findall(r"^##\s+(\d+)\.\s+(.+?)\s*$", body, flags=re.MULTILINE)
    heading_map = {int(num): title.strip() for num, title in headings}
    for index, expected in enumerate(REQUIRED_SECTION_TITLES, start=1):
        actual = heading_map.get(index)
        if (
            index == 7
            and actual is not None
            and "challenge hypotheses" in actual.lower()
        ):
            # Accept the legacy heading and the campaign-era heading.
            continue
        if actual is None or expected.lower() not in actual.lower():
            missing.append(f"{index}. {expected}")
    return len(missing) == 0, missing


@dataclass
class Spec:
    path: Path
    fields: dict[str, Any]
    body: str
    raw: str

    @property
    def spec_id(self) -> str:
        return str(self.fields["spec_id"])

    @property
    def area(self) -> str:
        return self.spec_id.split("/", 1)[0]

    @property
    def slug(self) -> str:
        return self.spec_id.split("/", 1)[-1]

    @property
    def title(self) -> str:
        return str(self.fields.get("title", self.spec_id))

    @property
    def status(self) -> str:
        return str(self.fields.get("status", "draft"))

    @property
    def revision(self) -> int:
        try:
            return int(self.fields.get("revision", 1))
        except (TypeError, ValueError):
            return 1

    @property
    def manual(self) -> bool:
        return bool(self.fields.get("manual", self.area == "models"))

    @property
    def probes(self) -> list[str]:
        raw = self.fields.get("probes") or []
        if isinstance(raw, str):
            return [raw]
        if not isinstance(raw, list):
            return []
        results: list[str] = []
        for item in raw:
            if isinstance(item, str):
                results.append(item)
            elif isinstance(item, dict) and item.get("script"):
                results.append(str(item["script"]))
        return results

    @property
    def related_tests(self) -> list[str]:
        raw = self.fields.get("related_tests") or []
        if isinstance(raw, str):
            return [raw]
        return [str(x) for x in raw]

    @property
    def ledger_ids(self) -> list[str]:
        raw = self.fields.get("ledger_ids") or []
        if isinstance(raw, str):
            return [raw]
        return [str(x) for x in raw]

    @property
    def current_code_refs(self) -> list[str]:
        raw = self.fields.get("current_code_refs") or []
        if isinstance(raw, str):
            return [raw]
        return [str(x) for x in raw]

    @property
    def related_specs(self) -> list[str]:
        raw = self.fields.get("related_specs") or []
        if isinstance(raw, str):
            return [raw]
        return [str(x) for x in raw]


def discover_specs(specs_dir: Path | None = None) -> list[Spec]:
    specs_dir = specs_dir or SPECS
    ensure_directories()
    specs: list[Spec] = []
    if not specs_dir.exists():
        return specs
    for path in sorted(specs_dir.glob("**/*.md")):
        if any(part.startswith("_") for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8")
        fields, body, raw = parse_front_matter(text)
        if "spec_id" not in fields:
            raise SpecError(f"{relative_to_root(path)} has no spec_id in front matter")
        specs.append(Spec(path=path, fields=fields, body=body, raw=raw))

    def order(spec: Spec) -> tuple[int, str, str]:
        area_rank = (
            SPEC_AREA_ORDER.index(spec.area)
            if spec.area in SPEC_AREA_ORDER
            else len(SPEC_AREA_ORDER)
        )
        return (area_rank, spec.area, spec.spec_id)

    return sorted(specs, key=order)


def validate_spec(spec: Spec, all_specs: Iterable[Spec] | None = None) -> list[str]:
    """Return a list of validation findings (empty means valid)."""
    findings: list[str] = []
    for key in REQUIRED_FRONT_MATTER_KEYS:
        if key not in spec.fields:
            findings.append(f"missing front-matter key {key!r}")
    if spec.status not in SPEC_STATUSES:
        findings.append(f"invalid status {spec.status!r}")
    if not spec.spec_id.startswith(f"{spec.area}/"):
        findings.append(f"spec_id {spec.spec_id!r} is not under its area directory")
    if spec.path.stem != spec.slug:
        findings.append(
            f"filename {spec.path.name!r} does not match spec slug {spec.slug!r}"
        )
    ok, missing = required_sections_present(spec.body)
    if not ok:
        findings.append("missing required sections: " + ", ".join(missing))
    if all_specs is not None:
        known = {s.spec_id for s in all_specs}
        for related in spec.related_specs:
            if related not in known:
                findings.append(f"unknown related spec {related!r}")
    return findings


def validate_all_specs(specs: list[Spec] | None = None) -> dict[str, list[str]]:
    specs = specs if specs is not None else discover_specs()
    return {spec.spec_id: validate_spec(spec, specs) for spec in specs}


def resolve_spec(spec_id: str, specs: list[Spec] | None = None) -> Spec:
    specs = specs if specs is not None else discover_specs()
    normalized = spec_id.strip().strip("/")
    if normalized.startswith("loop/dev/challenge/specs/"):
        normalized = normalized.removeprefix("loop/dev/challenge/specs/")
    for candidate in (normalized, normalized.removesuffix(".md")):
        for spec in specs:
            if spec.spec_id == candidate or str(spec.path) == candidate:
                return spec
    # Allow a bare slug when unambiguous.
    matches = [spec for spec in specs if spec.slug == normalized]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SpecError(f"unknown spec {spec_id!r}")
    raise SpecError(f"ambiguous spec {spec_id!r}: {[s.spec_id for s in matches]}")


def _now_iso() -> str:
    return _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat()


def _format_front_matter(fields: dict[str, Any]) -> str:
    lines: list[str] = ["---"]
    preferred = [
        "spec_id",
        "title",
        "status",
        "revision",
        "last_updated",
        "current_code_refs",
        "related_specs",
        "related_tests",
        "ledger_ids",
        "manual",
        "probes",
    ]
    keys = [key for key in preferred if key in fields]
    keys.extend(key for key in fields if key not in keys)
    for key in keys:
        value = fields[key]
        if isinstance(value, list):
            if not value:
                lines.append(f"{key}: []")
            else:
                lines.append(f"{key}:")
                for item in value:
                    if isinstance(item, str):
                        if any(ch in item for ch in ":#[]{}"):
                            lines.append(f"  - {json.dumps(item)}")
                        else:
                            lines.append(f"  - {item}")
                    else:
                        lines.append(f"  - {json.dumps(item)}")
        elif isinstance(value, bool):
            lines.append(f"{key}: {'true' if value else 'false'}")
        elif isinstance(value, int | float):
            lines.append(f"{key}: {value}")
        elif value is None:
            lines.append(f"{key}: null")
        else:
            text = str(value)
            if any(ch in text for ch in ":#[]{}") or text.strip() != text:
                text = json.dumps(text)
            lines.append(f"{key}: {text}")
    lines.append("---")
    return "\n".join(lines)


def write_spec_fields(spec: Spec, updates: dict[str, Any]) -> None:
    fields = dict(spec.fields)
    fields.update(updates)
    new_text = _format_front_matter(fields) + "\n\n" + spec.body.lstrip("\n")
    spec.path.write_text(new_text, encoding="utf-8")
    spec.fields = fields
    spec.raw = new_text


def append_challenge_log(
    spec: Spec,
    entry: dict[str, Any],
    *,
    bump_revision: bool = True,
    new_status: str | None = None,
) -> None:
    """Append one structured challenge-log entry to section 10."""
    now = _now_iso()
    lines = [
        "",
        f"### {entry.get('date') or now} — {entry.get('run_id', 'manual')}",
        "",
        f"- **actor/tool:** {entry.get('actor', 'challenge-loop')}",
        f"- **working-tree hash:** `{entry.get('working_tree_hash', 'unknown')}`",
        f"- **environment:** `{entry.get('environment_fingerprint', 'unknown')}`",
        f"- **hypothesis/probe:** {entry.get('hypothesis', entry.get('probe_id', 'n/a'))}",
        f"- **observed:** {entry.get('observed', 'n/a')}",
        f"- **decision:** {entry.get('decision', 'defer')}",
        f"- **files/tests changed:** {entry.get('changes', 'none')}",
        f"- **open risks / follow-up:** {entry.get('follow_up', 'none')}",
        "",
    ]
    body = spec.body.rstrip("\n")
    if "## 10. Challenge log" not in body:
        body += "\n\n## 10. Challenge log\n"
    body += "\n".join(lines)
    updates: dict[str, Any] = {"last_updated": now}
    if bump_revision:
        updates["revision"] = spec.revision + 1
    if new_status is not None:
        if new_status not in SPEC_STATUSES:
            raise SpecError(f"invalid status {new_status!r}")
        updates["status"] = new_status
    fields = dict(spec.fields)
    fields.update(updates)
    new_text = _format_front_matter(fields) + "\n\n" + body.lstrip("\n")
    spec.path.write_text(new_text, encoding="utf-8")
    spec.fields = fields
    spec.body = body
    spec.raw = new_text


def latest_log_block(spec: Spec, limit: int = 3) -> str:
    marker = "## 10. Challenge log"
    if marker not in spec.body:
        return ""
    log = spec.body.split(marker, 1)[1].strip()
    chunks = re.split(r"\n(?=### )", log)
    chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
    return "\n\n".join(chunks[-limit:])


def spec_summary(spec: Spec) -> dict[str, Any]:
    validation = validate_spec(spec)
    return {
        "spec_id": spec.spec_id,
        "title": spec.title,
        "area": spec.area,
        "status": spec.status,
        "revision": spec.revision,
        "last_updated": spec.fields.get("last_updated"),
        "manual": spec.manual,
        "probe_count": len(spec.probes),
        "related_test_count": len(spec.related_tests),
        "ledger_ids": spec.ledger_ids,
        "validation_findings": validation,
        "path": relative_to_root(spec.path),
    }


def list_specs_text(area: str | None = None) -> str:
    specs = discover_specs()
    if area:
        specs = [s for s in specs if s.area == area]
    if not specs:
        return f"No specs found{(' for area ' + area) if area else ''}."
    lines = [
        "| spec_id | status | rev | manual | probes | validation |",
        "|---|---|---:|---|---:|---|",
    ]
    for spec in specs:
        summary = spec_summary(spec)
        validation = (
            "ok"
            if not summary["validation_findings"]
            else "; ".join(summary["validation_findings"])
        )
        lines.append(
            f"| `{spec.spec_id}` | {spec.status} | {spec.revision} | "
            f"{'yes' if spec.manual else 'no'} | {len(spec.probes)} | {validation} |"
        )
    return "\n".join(lines)


def show_spec_text(spec: Spec) -> str:
    header = [
        f"# {spec.title}",
        "",
        f"- **spec_id:** `{spec.spec_id}`",
        f"- **status:** {spec.status}",
        f"- **revision:** {spec.revision}",
        f"- **manual:** {'yes' if spec.manual else 'no'}",
        f"- **path:** `{relative_to_root(spec.path)}`",
        "",
        "## Latest challenge-log entries",
        "",
        latest_log_block(spec) or "No challenge-log entries yet.",
        "",
        "---",
        "",
        spec.body.strip(),
        "",
    ]
    return "\n".join(header)
