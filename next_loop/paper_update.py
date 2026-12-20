"""``/loop/dataset/{ID}/paper`` — insert dataset appendix, claims and AI-use policy.

The command backs up the local-only ``paper/`` tree, generates a
dataset-specific appendix from the persisted methodology/Bayesian-workflow
artifacts, records one claims entry per printed decimal, inserts a marker/input
in the main manuscript, updates both AI-use statements, refreshes the JSS
example registry, and rebuilds/checks the manuscripts.  It performs no model
fit and no data fetch; all numbers come from persisted artifacts.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .common import utc_now
from .registry import (
    DatasetSpec,
    REPO_ROOT,
    format_pooling_statement,
    format_scaling_statement,
    get_dataset,
)
from .runtime import CommandError, save_json
from .workflow_state import (
    approval_status,
    design_hashes,
    record_stage,
    sha256_file,
    stage_dir,
)

AI_USE_TEXT = (
    "The key ideas behind Vangja and the Bayesian transfer-learning formulation "
    "are human-made, as is the implementation of the Vangja package. After the "
    "package was completed, AI/LLM tools were used to help run the experiments, "
    "Bayesian workflows, and subsequent analyses and pipeline work. Every empirical "
    "number in the manuscript is generated from committed artifacts and checked "
    "against the claims registry; human authors remain responsible for the final "
    "submission and verification."
)


class ClaimBuilder:
    def __init__(self, dataset_id: str, artifact_path: str, manifest_sha: str):
        self.dataset_id = dataset_id
        self.artifact_path = artifact_path
        self.manifest_sha = manifest_sha
        self.claims: list[dict[str, Any]] = []
        self.counter = 0

    def fmt(self, value: Any, digits: int, text: str, *extra: Any) -> tuple[str, Any]:
        if value is None:
            return "not available", None
        try:
            f = float(value)
        except (TypeError, ValueError):
            return "not available", None
        if not pd.notna(f):
            return "not available", None
        raw = f"{f:.{digits}f}"
        latex = "$-$" + raw[1:] if raw.startswith("-") else raw
        self.counter += 1
        self.claims.append(
            {
                "id": f"NL-{self.dataset_id}-{self.counter:03d}",
                "paper": "main",
                "value": raw,
                "text": text,
                "artifact": self.artifact_path,
                "manifest_sha": self.manifest_sha,
            }
        )
        return latex, f


def _backup_paper(root: Path, spec: DatasetSpec) -> Path | None:
    paper_dir = root / "paper"
    if not paper_dir.is_dir():
        raise CommandError(
            "local paper/ tree is absent (paper/** is local-only); restore it before running /paper"
        )
    stamp = utc_now().replace(":", "").replace("-", "")
    backup_root = stage_dir(root, spec, "paper") / "backups" / stamp
    backup_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(paper_dir, backup_root / "paper", dirs_exist_ok=True)
    return backup_root


def _replace_ai_statement(text: str) -> str:
    pattern = re.compile(
        r"(\\section\{AI-use statement\}[^\n]*\n)(.*?)(?=\n\\section|\n\\bibliography|\n\\end\{document\})",
        re.DOTALL,
    )
    if not pattern.search(text):
        return text
    return pattern.sub(lambda m: m.group(1) + "\n" + AI_USE_TEXT + "\n", text, count=1)


def _append_input_once(text: str, input_name: str) -> str:
    line = f"\\input{{{input_name}}}"
    if line in text:
        return text
    marker = "\\end{document}"
    if marker not in text:
        raise CommandError("main manuscript has no \\end{document} marker")
    return text.replace(marker, f"\n{line}\n{marker}", 1)


def _load_json_if(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _build_appendix(
    *,
    spec: DatasetSpec,
    methodology_summary: dict[str, Any],
    methodology_manifest_sha: str,
    methodology_summary_rel: str,
    workflow_summary: dict[str, Any] | None,
    workflow_manifest_sha: str | None,
    workflow_summary_rel: str | None,
) -> tuple[str, list[dict[str, Any]]]:
    cb = ClaimBuilder(spec.dataset_id, methodology_summary_rel, methodology_manifest_sha)
    wcb = (
        ClaimBuilder(spec.dataset_id, workflow_summary_rel, workflow_manifest_sha)
        if workflow_summary is not None and workflow_summary_rel and workflow_manifest_sha
        else None
    )
    lines: list[str] = []
    lines.append(f"\\section{{Dataset appendix: {spec.title} (\\texttt{{{spec.dataset_id}}})}}")
    lines.append(f"\\label{{app:dataset-{spec.slug}}}")
    lines.append("")
    lines.append("\\subsection*{Dataset and experimental setup}")
    lines.append(spec.description)
    lines.append("")
    lines.append(f"Target: {spec.target}. Long context: {spec.context}.")
    lines.append(f"Frequency: {spec.frequency}. Short target history: {spec.short_length}. "
                 f"Horizons: {spec.horizons.get('T1', 'T1')} and {spec.horizons.get('T2', 'T2')}. "
                 f"Origins: {spec.origins}. Units: {spec.units}.")
    lines.append("")
    lines.append("Pooling design: " + format_pooling_statement(spec).replace("**", ""))
    lines.append("")
    lines.append("\\subsection*{Data scaling and justification}")
    lines.append(format_scaling_statement(spec).replace("**", ""))
    lines.append("")
    lines.append("\\subsection*{Model rationale and transfer regularisation}")
    lines.append(
        "The working design proposal is \\texttt{" + spec.design_relpath.replace("_", "\\_") + "}. "
        "It justifies trend, annual/weekly Fourier terms, sign/scale constants, pooling and priors "
        "from domain mechanism before fitting. The annual Fourier transfer uses the one-sided "
        "seasonal amplitude-cap potential where active; the trend-slope potential is inactive "
        "where the context has no transferred slope and the target trend is local. All choices "
        "were fixed before test outcomes and approved by the human reviewer."
    )
    lines.append("")
    lines.append("\\subsection*{Bayesian workflow}")
    if workflow_summary is not None and wcb is not None:
        lines.append(
            "Context-only workflow evidence was persisted and is replottable from saved data "
            "without refitting. Representative context units: "
            + ", ".join(workflow_summary.get("selected_units", []))
            + "."
        )
        for code, rec in (workflow_summary.get("units") or {}).items():
            pp = rec.get("prior_predictive", {})
            ppc = rec.get("context_ppc", {})
            conv = rec.get("context_convergence", {})
            lines.append(f"\\paragraph{{{code}.}}")
            lines.append(
                "Context NUTS convergence: "
                + ("passed the recorded gates" if conv.get("diagnostics_ok") else "did not pass all gates; recorded as a limitation")
                + ". Prior predictive coverage within the observed context range: "
                + wcb.fmt(
                    pp.get("coverage_within_observed_range"),
                    3,
                    f"prior predictive coverage within observed context range for {code}",
                )[0]
                + ". Held-out context PPC coverage at the 95\\% level: "
                + wcb.fmt(
                    ppc.get("coverage_95"),
                    3,
                    f"context held-out PPC coverage95 for {code}",
                )[0]
                + ", median MAE "
                + wcb.fmt(
                    ppc.get("mae_median"),
                    2,
                    f"context held-out PPC median MAE for {code}",
                )[0]
                + "."
            )
        sens_lines = []
        factor_words = {0.5: "half", 1.0: "baseline", 2.0: "double"}
        for code, rec in (workflow_summary.get("units") or {}).items():
            for row in rec.get("prior_sensitivity", []):
                factor_word = factor_words.get(float(row.get("prior_scale_factor")), "alternative")
                sens_lines.append(
                    f"{code} {factor_word} prior scale: amplitude "
                    + wcb.fmt(
                        row.get("posterior_seasonal_amplitude"),
                        2,
                        f"prior sensitivity posterior seasonal amplitude for {code} {factor_word} prior scale",
                    )[0]
                )
        if sens_lines:
            lines.append("Prior-scale sensitivity (half, baseline and double prior scales): " + "; ".join(sens_lines) + ".")
    else:
        lines.append("No persisted Bayesian-workflow summary is available for this dataset yet.")
    lines.append("")
    lines.append("\\subsection*{Results and model comparison}")
    horizons = methodology_summary.get("horizons") or []
    comparison = methodology_summary.get("comparison_table") or []
    for hkey in horizons:
        rows = [r for r in comparison if r.get("horizon") == hkey]
        if not rows:
            continue
        lines.append(f"\\paragraph{{Horizon {hkey}.}}")
        lines.append("\\begin{tabular}{lrr}")
        lines.append("\\hline")
        lines.append("Model & median Relative MAE & cells \\\\")
        lines.append("\\hline")
        for r in sorted(rows, key=lambda x: (x.get("median_rel_mae") is None, x.get("median_rel_mae") or 1e9)):
            val_tex, _ = cb.fmt(
                r.get("median_rel_mae"),
                4,
                f"median Relative MAE for {r.get('model')} on horizon {hkey}",
            )
            model = str(r.get("model", "")).replace("_", "\\_")
            lines.append(f"\\texttt{{{model}}} & {val_tex} & {int(r.get('n_cells', 0))} \\\\")
        lines.append("\\hline")
        lines.append("\\end{tabular}")
        lines.append("")
    paired = methodology_summary.get("paired_contrasts") or []
    if paired:
        lines.append("\\paragraph{Paired descriptive contrasts.}")
        for r in paired:
            a = str(r.get("a", "")).replace("_", "\\_")
            b = str(r.get("b", "")).replace("_", "\\_")
            med_tex, _ = cb.fmt(
                r.get("median_diff_a_minus_b"),
                4,
                f"median paired Relative-MAE difference for {r.get('contrast')} horizon {r.get('horizon')}",
            )
            lo_tex, _ = cb.fmt(
                r.get("ci_2p5"),
                4,
                f"lower 2.5% descriptive bootstrap bound for {r.get('contrast')} horizon {r.get('horizon')}",
            )
            hi_tex, _ = cb.fmt(
                r.get("ci_97p5"),
                4,
                f"upper 97.5% descriptive bootstrap bound for {r.get('contrast')} horizon {r.get('horizon')}",
            )
            lines.append(
                f"Horizon {r.get('horizon')}, \\texttt{{{a}}} vs \\texttt{{{b}}}: median paired difference "
                f"(a minus b) {med_tex}, descriptive 95\\% block-bootstrap interval [{lo_tex}, {hi_tex}] "
                f"(paired units {int(r.get('n_paired_units', 0))}; dependent origins, no nominal significance claim)."
            )
    nt = methodology_summary.get("negative_transfer_by_origin") or []
    if nt:
        lines.append("\\paragraph{Negative-transfer rates.}")
        for r in nt:
            rate_tex, _ = cb.fmt(
                r.get("negative_transfer_rate"),
                3,
                f"negative transfer rate origin {r.get('origin')} horizon {r.get('horizon')}",
            )
            lines.append(
                f"Origin {r.get('origin')} horizon {r.get('horizon')}: negative-transfer rate {rate_tex} "
                f"over {int(r.get('n', 0))} paired units."
            )
    lines.append("")
    lines.append("\\subsection*{Failures, gaps and limitations}")
    gaps = methodology_summary.get("gaps") or []
    if gaps:
        lines.append("\\begin{itemize}")
        for gap in gaps:
            analysis = str(gap.get("analysis", "")).replace("_", "\\_")
            reason = str(gap.get("reason", "")).replace("_", "\\_").replace("%", "\\%")
            lines.append(f"\\item \\texttt{{{analysis}}}: {reason}")
        lines.append("\\end{itemize}")
    else:
        lines.append("No explicit methodology gaps were recorded.")
    lines.append("")
    lines.append(
        "All empirical numbers in this appendix are generated from persisted loop artifacts and "
        "recorded in the claims registry; see the methodology and Bayesian-workflow summary JSON "
        "artifacts for the full inventory, plots and provenance hashes."
    )
    claims = cb.claims + (wcb.claims if wcb is not None else [])
    # Ensure claim ids are unique across methodology and workflow builders.
    seen: dict[str, int] = {}
    for claim in claims:
        base = claim["id"]
        if base in seen:
            seen[base] += 1
            claim["id"] = f"{base}-W{seen[base]}"
        else:
            seen[base] = 0
    return "\n".join(lines) + "\n", claims


def _run_command(argv: list[str], *, root: Path, timeout: int = 1800) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            argv,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, out
    except Exception as exc:  # noqa: BLE001
        return 1, f"{type(exc).__name__}: {exc}"


def run_paper(
    root: Path | str | None,
    dataset: DatasetSpec | str,
    *,
    rebuild: bool = True,
) -> tuple[str, dict[str, Any]]:
    root_path = Path(root) if root is not None else REPO_ROOT
    spec = get_dataset(dataset) if isinstance(dataset, str) else dataset
    approved, reason, _ = approval_status(root_path, spec)
    if not approved:
        raise CommandError(f"cannot run /paper: design is not validly approved: {reason}")
    current_hashes = design_hashes(root_path, spec)
    meth_dir = stage_dir(root_path, spec, "methodology")
    meth_summary_path = meth_dir / "summary.json"
    meth_manifest_path = meth_dir / "manifest.json"
    if not meth_summary_path.is_file() or not meth_manifest_path.is_file():
        raise CommandError(
            "cannot run /paper: no completed methodology artifacts found; run "
            f"/loop/dataset/{spec.dataset_id}/methodology first."
        )
    methodology_summary = json.loads(meth_summary_path.read_text(encoding="utf-8"))
    if methodology_summary.get("design_hashes") != current_hashes:
        raise CommandError(
            "saved methodology artifacts belong to different design hashes; "
            "re-run the approved workflow before /paper"
        )
    workflow_dir = stage_dir(root_path, spec, "bayesian_workflow")
    workflow_summary = _load_json_if(workflow_dir / "summary.json")
    workflow_manifest = workflow_dir / "manifest.json"
    workflow_manifest_sha = sha256_file(workflow_manifest) if workflow_manifest.is_file() else None
    workflow_summary_rel = (
        (workflow_dir / "summary.json").relative_to(root_path).as_posix()
        if workflow_summary is not None
        else None
    )
    paper_dir = root_path / "paper"
    main_tex = paper_dir / "main" / "paper.tex"
    jss_tex = paper_dir / "jss" / "paper.tex"
    if not main_tex.is_file() or not jss_tex.is_file():
        raise CommandError("paper/main/paper.tex or paper/jss/paper.tex is missing (paper/** is local-only)")
    out_dir = stage_dir(root_path, spec, "paper")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record_stage(
        root_path,
        spec,
        "paper",
        status="running",
        summary="appending dataset appendix, claims and AI-use policy",
        design_hashes=current_hashes,
    )
    try:
        backup = _backup_paper(root_path, spec)
        appendix_name = f"dataset_appendix_{spec.slug}.tex"
        appendix_text, claims = _build_appendix(
            spec=spec,
            methodology_summary=methodology_summary,
            methodology_manifest_sha=sha256_file(meth_manifest_path),
            methodology_summary_rel=meth_summary_path.relative_to(root_path).as_posix(),
            workflow_summary=workflow_summary,
            workflow_manifest_sha=workflow_manifest_sha,
            workflow_summary_rel=workflow_summary_rel,
        )
        appendix_path = paper_dir / "main" / appendix_name
        appendix_path.write_text(appendix_text, encoding="utf-8", newline="\n")
        claims_dir = out_dir
        claims_dir.mkdir(parents=True, exist_ok=True)
        save_json(
            claims_dir / "claims.json",
            {"schema": "vangja-next-paper-claims/1", "dataset_id": spec.dataset_id, "claims": claims},
        )
        # Update main manuscript include and both AI-use statements.
        main_text = main_tex.read_text(encoding="utf-8")
        main_text = _append_input_once(main_text, appendix_name)
        main_text = _replace_ai_statement(main_text)
        main_tex.write_text(main_text, encoding="utf-8", newline="\n")
        jss_text = jss_tex.read_text(encoding="utf-8")
        jss_text = _replace_ai_statement(jss_text)
        jss_tex.write_text(jss_text, encoding="utf-8", newline="\n")

        # Refresh JSS block registry/manifest after editing paper/jss/paper.tex.
        jss_refresh: dict[str, Any] = {"attempted": False}
        verify_examples = root_path / "examples" / "jss" / "verify_examples.py"
        if verify_examples.is_file():
            rc, out = _run_command(
                [
                    "uv",
                    "run",
                    "python",
                    "examples/jss/verify_examples.py",
                    "--paper",
                    "paper/jss/paper.tex",
                    "--write-registry",
                ],
                root=root_path,
                timeout=300,
            )
            jss_refresh["write_registry"] = {"returncode": rc, "output": out[-4000:]}
            if rc == 0:
                rc2, out2 = _run_command(
                    [
                        "uv",
                        "run",
                        "python",
                        "examples/jss/verify_examples.py",
                        "--paper",
                        "paper/jss/paper.tex",
                        "--freeze-manifest",
                    ],
                    root=root_path,
                    timeout=300,
                )
                jss_refresh["freeze_manifest"] = {"returncode": rc2, "output": out2[-4000:]}
            jss_paper_build = root_path / "fixed_case_studies" / "jss_paper" / "build.py"
            if jss_paper_build.is_file():
                rc3, out3 = _run_command(
                    [
                        "uv",
                        "run",
                        "python",
                        "fixed_case_studies/jss_paper/build.py",
                        "--freeze-manifest",
                    ],
                    root=root_path,
                    timeout=300,
                )
                jss_refresh["jss_paper_freeze_manifest"] = {
                    "returncode": rc3,
                    "output": out3[-4000:],
                }
        build_result: dict[str, Any] = {"attempted": False}
        if rebuild:
            rc, out = _run_command(["uv", "run", "python", "paper_build/build.py"], root=root_path, timeout=1200)
            build_result["build"] = {"returncode": rc, "output": out[-4000:]}
            if rc == 0:
                rc2, out2 = _run_command(
                    ["uv", "run", "python", "paper_build/build.py", "--check"],
                    root=root_path,
                    timeout=1200,
                )
                build_result["check"] = {"returncode": rc2, "output": out2[-4000:]}
            rc3, out3 = _run_command(
                ["make", "-C", "paper", "all"],
                root=root_path,
                timeout=1200,
            )
            build_result["compile"] = {"returncode": rc3, "output": out3[-4000:]}
        backup_rel = backup.relative_to(root_path).as_posix() if backup is not None else None
        summary = {
            "schema": "vangja-next-paper-update/1",
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "design_hashes": current_hashes,
            "appendix": appendix_path.relative_to(root_path).as_posix(),
            "claims_count": len(claims),
            "backup": backup_rel,
            "jss_refresh": jss_refresh,
            "build": build_result,
            "ai_use_statement_policy": AI_USE_TEXT,
            "elapsed_s": time.perf_counter() - started,
            "created_at": utc_now(),
        }
        save_json(out_dir / "summary.json", summary)
        files: dict[str, str] = {}
        for path in sorted(out_dir.rglob("*")):
            if path.is_file() and path.name not in {"manifest.json"} and "backups" not in path.parts:
                files[path.relative_to(root_path).as_posix()] = sha256_file(path)
        manifest = {
            "schema": "vangja-next-paper-manifest/1",
            "command": "paper",
            "created_at": utc_now(),
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "design_hashes": current_hashes,
            "files": files,
        }
        save_json(out_dir / "manifest.json", manifest)
        record_stage(
            root_path,
            spec,
            "paper",
            status="done",
            summary=(
                f"updated main manuscript/appendix ({len(claims)} new claim entries), AI-use "
                f"statements and JSS registry; build={build_result.get('build', {}).get('returncode')}"
            ),
            artifacts={
                "summary": (out_dir / "summary.json").relative_to(root_path).as_posix(),
                "manifest": (out_dir / "manifest.json").relative_to(root_path).as_posix(),
                "claims": (out_dir / "claims.json").relative_to(root_path).as_posix(),
                "appendix": appendix_path.relative_to(root_path).as_posix(),
            },
            design_hashes=current_hashes,
        )
        lines = [
            f"paper update complete — {spec.dataset_id} ({spec.slug})",
            f"appendix: {appendix_path.relative_to(root_path)}",
            f"new claims entries: {len(claims)} (merged by paper_build/build.py)",
            f"backup: {backup_rel}",
            f"JSS registry refresh: {jss_refresh.get('write_registry', {}).get('returncode', 'not attempted')}",
            f"paper_build: {build_result.get('build', {}).get('returncode', 'not attempted')} | "
            f"check: {build_result.get('check', {}).get('returncode', 'not attempted')} | "
            f"compile: {build_result.get('compile', {}).get('returncode', 'not attempted')}",
            "",
            "Global honesty review: empirical appendix numbers are generated from persisted loop artifacts and backed by new claims entries; existing claims and limitations are preserved. Review both manuscripts and rebuild before submission.",
        ]
        return "\n".join(lines) + "\n", summary
    except Exception as exc:
        record_stage(
            root_path,
            spec,
            "paper",
            status="failed",
            summary="paper update failed",
            error=f"{type(exc).__name__}: {exc}",
            design_hashes=current_hashes,
        )
        if isinstance(exc, (CommandError, FileNotFoundError, KeyError)):
            raise
        raise CommandError(f"paper update failed: {type(exc).__name__}: {exc}") from exc


__all__ = ["run_paper", "_build_appendix", "_replace_ai_statement", "_append_input_once", "AI_USE_TEXT"]
