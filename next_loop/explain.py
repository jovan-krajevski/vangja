"""Plain-language dataset/model explanations for ``/explain``.

Reads the current working design Markdown, the registry facts and the frozen
dataset queue metadata.  It never fits a model, downloads target values or
touches the test horizon.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from .model_spec import (
    DesignModelError,
    describe_model_components,
    extract_fenced_code_blocks,
    parse_design_models,
)
from .registry import (
    REPO_ROOT,
    DatasetSpec,
    format_pooling_statement,
    format_scaling_statement,
    get_dataset,
)
from .workflow_state import approval_status, design_hashes, sha256_file


def _protocol_row(root: Path, spec: DatasetSpec) -> dict[str, str]:
    path = root / "next_loop" / "protocol" / "datasets.csv"
    if not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("dataset_id") == spec.dataset_id or row.get("slug") == spec.slug:
                    return dict(row)
    except OSError:
        return {}
    return {}


def _section(text: str, heading_fragment: str) -> str:
    """Return the body of the first ``##`` section whose heading matches."""
    lines = text.splitlines()
    start: int | None = None
    for i, line in enumerate(lines):
        if line.startswith("## ") and heading_fragment.lower() in line.lower():
            start = i + 1
            break
    if start is None:
        return ""
    out: list[str] = []
    for line in lines[start:]:
        if line.startswith("## ") or line.startswith("# "):
            break
        out.append(line)
    return "\n".join(out).strip()


def _pre_heading_block(text: str, marker: str) -> str:
    """Extract a bold paragraph block beginning with ``marker`` before §1."""
    lines = text.splitlines()
    start: int | None = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith(marker.lower()):
            start = i
            break
    if start is None:
        return ""
    out: list[str] = []
    for line in lines[start:]:
        if out and line.startswith("## "):
            break
        out.append(line)
    return "\n".join(out).strip()


def _short_length_days(spec: DatasetSpec) -> int | None:
    m = re.search(r"(\d+)\s*(?:days|weeks)", spec.short_length)
    if not m:
        return None
    value = int(m.group(1))
    if "week" in spec.short_length.lower():
        return value * 7
    return value


def _transfer_regularization_summary(spec: DatasetSpec, design_text: str) -> str:
    extracted = _pre_heading_block(design_text, "**Transfer regularization")
    if extracted:
        return extracted
    # Fallback generic derivation from the proposal description.
    return (
        "Target annual Fourier terms using `tune_method=\"prior_from_idata\"` and "
        "`loss_factor_for_tune=1.0` activate Vangja's one-sided seasonal "
        "amplitude cap when `period > 2 * n_obs`; target-only terms with "
        "`tune_method=None`/`loss_factor_for_tune=0` are not regularised. The "
        "separate quadratic trend-slope potential is active only when the "
        "target trend has a non-None `tune_method` and a transferred slope "
        "source exists. See `DESIGN_COMMON.md` and `TRANSFER_REGULARISATION.md`."
    )


def render_explain(root: Path | str | None, dataset: DatasetSpec | str) -> str:
    root_path = Path(root) if root is not None else REPO_ROOT
    spec = get_dataset(dataset) if isinstance(dataset, str) else dataset
    design_path = spec.design_path(root_path)
    if not design_path.is_file():
        raise FileNotFoundError(
            f"design proposal missing: {design_path.relative_to(root_path)}"
        )
    text = design_path.read_text(encoding="utf-8")
    try:
        design_hashes_value = design_hashes(root_path, spec)
    except FileNotFoundError:
        design_hashes_value = {spec.design_relpath: sha256_file(design_path)}
    approved, approval_reason, approval_payload = approval_status(root_path, spec)
    protocol = _protocol_row(root_path, spec)

    try:
        context_model, target_model = parse_design_models(design_path)
        model_error = None
    except DesignModelError as exc:
        context_model = target_model = None
        model_error = str(exc)
    blocks = extract_fenced_code_blocks(text)

    lines: list[str] = []
    lines.append(f"# Dataset explanation — {spec.dataset_id} ({spec.slug})")
    lines.append(spec.title)
    lines.append("")
    lines.append(f"**Design file:** `{spec.design_relpath}` (sha256 `{design_hashes_value.get(spec.design_relpath, sha256_file(design_path))}`)")
    lines.append(f"**Design approval:** {'APPROVED' if approved else 'PENDING'} — {approval_reason}")
    if approved and approval_payload:
        lines.append(f"- approved_at: {approval_payload.get('approved_at')}; note: {approval_payload.get('note', '')}")
    lines.append("")
    lines.append("## What the dataset is")
    lines.append(spec.description)
    if protocol:
        lines.append(f"- **Access:** {protocol.get('access', 'see proposal/protocol')}")
        lines.append(f"- **Licence:** {protocol.get('licence', 'verify at fetch')}")
        if protocol.get("notes"):
            lines.append(f"- **Queue/protocol notes:** {protocol['notes']}")
    lines.append(f"- **Target:** {spec.target}")
    lines.append(f"- **Long context:** {spec.context}")
    lines.append("")
    lines.append("## Size, frequency, horizons and origins")
    lines.append(f"- **Frequency:** {spec.frequency} (`freq={spec.freq_alias}` in Vangja date handling).")
    lines.append(f"- **Short target history:** {spec.short_length}.")
    lines.append("- **Horizons:** " + "; ".join(f"{k} = {v}" for k, v in spec.horizons.items()) + ".")
    lines.append(f"- **Origins:** {spec.origins}.")
    lines.append(f"- **Distinct short series / units:** {spec.units}.")
    lines.append("")
    lines.append("## Partial pooling and hierarchy")
    lines.append(format_pooling_statement(spec))
    if spec.pooling_regime == "local":
        lines.append(
            "- **Cross-series pooling:** not applied; each target unit/context pair is local. "
            "Do not interpret single-series internal hierarchy as cross-country/cross-site pooling."
        )
    elif spec.pooling_regime == "shared":
        lines.append(
            "- **Cross-series pooling:** required across all short series in the joint "
            "target panel; the shared context posterior is reused as transfer prior."
        )
    lines.append(
        "- **Stage-2 hierarchical models:** both the transfer+hierarchical headline and the "
        "hierarchical-without-transfer comparator include the long context series as an "
        "additional group in the partial-pooling model alongside the short target series. "
        "The transfer-only and target-only comparators do not include the context group."
    )
    lines.append("")
    lines.append("## Vangja comparators evaluated on the test data")
    lines.append("1. **Transfer + hierarchical** — context series is a group in the partial-pooling model, with Stage-1 posterior transfer and regularisation.")
    lines.append("2. **Transfer only** — transferred prior from Stage 1, but no context group and no hierarchical pooling; short target series have independent parameters.")
    lines.append("3. **Hierarchical (TimeSeers-like)** — context and short target series in one partial-pooling model, with no transferred prior or regularisation.")
    lines.append("4. **Target only (Prophet-like)** — short target series only, independent parameters, no context group and no transfer.")
    lines.append("5. **Full history (reference)** — target-only model fitted to all available pre-origin target history instead of the short window; an upper-bound diagnostic, not a transfer method.")
    lines.append("")
    scaling_section = _section(text, "Data scaling and justification")
    lines.append("## Data scaling and justification")
    lines.append(format_scaling_statement(spec))
    if scaling_section:
        lines.append("")
        lines.append("Current proposal text (`## Data scaling and justification`):")
        lines.append(scaling_section)
    lines.append("")
    lines.append("## Transfer regularization")
    lines.append(_transfer_regularization_summary(spec, text))
    lines.append("")
    lines.append("## Proposed model (current working design file)")
    if model_error:
        lines.append(f"Could not parse the design model expressions automatically: {model_error}")
    if context_model is not None and target_model is not None:
        lines.append("**Context model components:**")
        lines.append(describe_model_components(context_model))
        lines.append("")
        lines.append("**Target model components:**")
        lines.append(describe_model_components(target_model))
        lines.append("")
        lines.append(
            f"Target history length: {spec.short_length}. The transfer-prior annual "
            "Fourier cap is active only where the component period exceeds twice the "
            "number of observations represented by the target history and "
            "`loss_factor_for_tune > 0`; the exact gate comparison follows Vangja's "
            "period-in-days convention recorded in the design notes."
        )
    if blocks:
        lines.append("")
        lines.append("Working model code blocks in the proposal (editable before approval):")
        for idx, block in enumerate(blocks, start=1):
            lines.append(f"```python\n{block.strip()}\n```")
            if idx == 1 and model_error is None:
                lines.append("_(context model block above)_")
            elif idx == 2 and model_error is None:
                lines.append("_(target model block above)_")
    lines.append("")
    decision = _section(text, "Decision justification")
    if decision:
        lines.append("## Design decision justification (from proposal)")
        lines.append(decision)
        lines.append("")
    notes = _section(text, "Dataset-specific notes")
    if notes:
        lines.append("## Dataset-specific notes and open questions (from proposal)")
        lines.append(notes)
        lines.append("")
    lines.append("## Status of the working design")
    lines.append("- This explanation is read-only and used no model fit, baseline forecast or target-horizon outcome.")
    lines.append("- The proposal MD files remain working versions; after `/explain` the human can request changes before `/approve_design`.")
    lines.append("- Pooling details will be discussed separately for each dataset after `/explain` (including OPSD/local-context designs).")
    return "\n".join(lines).rstrip() + "\n"


__all__ = ["render_explain"]
