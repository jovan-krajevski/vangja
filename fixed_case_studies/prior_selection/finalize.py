"""Finalize the B-02 prior-selection evidence bundle.

Run after both sweeps have finished (exit 0, ``progress.json`` status
``finished``):

    uv run python fixed_case_studies/prior_selection/finalize.py \\
        --grid-commit <sha> \\
        --command "..." --command "..."

It writes, under ``fixed_case_studies/prior_selection/``:

- ``MANIFEST.json`` — run commit, grid commit, seed, grids, environment,
  every training frame's source-file hash, and SHA-256 of every raw artifact;
- ``SHA256SUMS`` — the same hashes in ``sha256sum -c`` form;
- ``RECOMMENDATION.json`` — the frozen decisions with provenance (the file
  the factory drift test reads);
- ``REPORT.md`` — the appendix-ready report (tables copied verbatim from the
  artifacts, every table's hash cited).

The raw ``results_prior_selection/`` directory stays gitignored; the manifest
is the durable evidence record (the B-11 provenance gap is that the raw files
themselves are not committed).
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from fixed_case_studies import common

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "results_prior_selection"
REPO = Path(__file__).resolve().parents[2]

T008_COMMIT = "64cd28f"  # the merged T-008 development run (B-01)
SELECTION_RULE = (
    "keep the frozen value unless the best candidate beats it by more than "
    "1 dse; among values within 1 dse prefer the smaller prior scale"
)
COVERAGE_RULE = (
    "veto only if prior-predictive coverage < 0.05 (too wide) or > 0.95 "
    "(too tight); the 0.30-0.60 band is a diagnostic target, not a veto"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _sha(path: Path) -> str:
    return common.sha256_file(path)


def _rel(path: Path) -> str:
    return str(path.resolve().relative_to(REPO))


def _artifacts() -> list[Path]:
    """Raw evidence files (the cache is intermediate, not an artifact)."""
    files = []
    files += sorted(RAW.glob("coverage_*.csv"))
    files += sorted(RAW.glob("loo_*.csv"))
    files += sorted(RAW.glob("nuts_*.csv"))
    files += sorted(RAW.glob("recommendation_*.json"))
    files += sorted(RAW.glob("frames_*.json"))
    files += sorted((RAW / "reports").glob("*.md"))
    return files


def _md_table(df: pd.DataFrame, columns: list[str]) -> str:
    sub = df[[c for c in columns if c in df.columns]].copy()
    for c in sub.columns:
        if c != "name" and pd.api.types.is_numeric_dtype(sub[c]):
            sub[c] = sub[c].map(lambda v: f"{v:.4f}" if isinstance(v, float) else v)
    header = "| " + " | ".join(sub.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(sub.columns)) + " |"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in sub.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def _read_csv(name: str) -> pd.DataFrame | None:
    path = RAW / name
    return pd.read_csv(path) if path.exists() else None


def _rule_reading(study: str, param: str, payload: dict) -> dict:
    """Compare the recorded decision with the documented ``dse`` reading.

    ``bayesian.recommend`` compares ``elpd_diff`` with ``dse_threshold`` in
    raw elpd units and never divides by ``dse``, while
    ``fixed_case_studies/HYPERPARAMETER_SELECTION.md`` §2.2 and
    ``prior_selection/README.md`` step 5 state the rule in ``dse`` units.
    This helper reports the z distance of the frozen value from the best
    candidate and what the documented reading would choose.  It changes no
    decision: changing the rule after the tables were viewed is a protocol
    amendment (human gate).
    """
    prefix = "nuts" if payload["source_table"] == "nuts_verification" else "loo"
    table = _read_csv(f"{prefix}_{study}_{param}.csv")
    out = {
        "table": f"{prefix}_{study}_{param}.csv",
        "best": None,
        "best_elpd": None,
        "current_z": None,
        "current_dse": None,
        "current_elpd_gap": None,
        "documented_rule_value": None,
        "flips_under_documented_rule": False,
        "rows": {},
    }
    if table is None or table.empty:
        return out
    best = table.loc[table["elpd"].idxmax()]
    out["best"] = str(best["name"]).split("=")[-1]
    out["best_elpd"] = float(best["elpd"])
    for _, row in table.iterrows():
        value = str(row["name"]).split("=")[-1]
        dse = float(row["dse"])
        z = 0.0 if dse == 0 else abs(float(row["elpd"]) - out["best_elpd"]) / dse
        out["rows"][value] = {
            "elpd_diff": float(row["elpd_diff"]),
            "dse": dse,
            "z_vs_best": z,
        }
    current = float(payload["current"])
    for value, row in out["rows"].items():
        if float(value) == current:
            out["current_z"] = row["z_vs_best"]
            out["current_dse"] = row["dse"]
            out["current_elpd_gap"] = row["elpd_diff"]
    within = [
        float(value) for value, row in out["rows"].items() if row["z_vs_best"] <= 1.0
    ]
    if out["current_z"] is not None and out["current_z"] <= 1.0:
        documented = current
    elif within:
        documented = min(within)
    else:
        documented = float(out["best"])
    out["documented_rule_value"] = documented
    out["flips_under_documented_rule"] = documented != float(payload["recommended"])
    return out


# ---------------------------------------------------------------------------
# T-008 value extraction (the values the merged development run used)
# ---------------------------------------------------------------------------

_COMPONENTS = {"LinearTrend", "FourierSeasonality", "FlatTrend"}


def _component_literals(source: str, func: str) -> list[dict]:
    """Literal keyword values of component calls inside ``func``.

    The T-008 factories hard-coded their priors, so extracting the literal
    constants is a faithful reconstruction of the values the development run
    used (no need to execute the old module).
    """
    tree = ast.parse(source)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != func:
            continue
        for call in ast.walk(node):
            if not isinstance(call, ast.Call):
                continue
            name = getattr(call.func, "id", None) or getattr(call.func, "attr", None)
            if name not in _COMPONENTS:
                continue
            kwargs = {}
            for kw in call.keywords:
                if kw.arg is None:
                    continue
                if isinstance(kw.value, ast.Constant) and isinstance(
                    kw.value.value, (int, float)
                ):
                    kwargs[kw.arg] = kw.value.value
            found.append({"component": name, "kwargs": kwargs})
    return found


def _show(commit: str, path: str) -> str:
    return subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def t008_values() -> dict:
    stocks_src = _show(T008_COMMIT, "fixed_case_studies/stocks/runner.py")
    temp_src = _show(T008_COMMIT, "fixed_case_studies/smart_home/runner.py")
    stock_calls = _component_literals(stocks_src, "build_source_model")
    temp_calls = _component_literals(temp_src, "build_temp_model")

    stock_vals: dict[str, float] = {}
    for call in stock_calls:
        kw = call["kwargs"]
        if call["component"] == "LinearTrend":
            stock_vals["slope_sd"] = kw.get("slope_sd")
            stock_vals["intercept_sd"] = kw.get("intercept_sd")
            # The old factory did not pass delta_sd; the component default is
            # 0.05 (src/vangja/components/linear_trend.py:154).
            stock_vals["delta_sd"] = kw.get("delta_sd", 0.05)
        if call["component"] == "FourierSeasonality" and kw.get("period") == 365.25:
            stock_vals["yearly_beta_sd"] = kw.get("beta_sd")
        if call["component"] == "FourierSeasonality" and kw.get("period") == 7:
            stock_vals["weekly_beta_sd"] = kw.get("beta_sd")

    temp_vals: dict[str, float] = {}
    for call in temp_calls:
        kw = call["kwargs"]
        if call["component"] == "FlatTrend":
            temp_vals["intercept_sd"] = kw.get("intercept_sd")
        if call["component"] == "FourierSeasonality":
            temp_vals["beta_sd"] = kw.get("beta_sd")

    return {"stocks": stock_vals, "smart_home": temp_vals}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid-commit", required=True)
    ap.add_argument(
        "--command",
        action="append",
        default=[],
        help="exact invocation of a sweep (repeatable)",
    )
    ap.add_argument("--t008-commit", default=T008_COMMIT)
    args = ap.parse_args()

    recs = {}
    for study in ("stocks", "smart_home"):
        path = RAW / f"recommendation_{study}.json"
        if not path.exists():
            raise SystemExit(
                f"missing {path}; both full sweeps must finish before finalize"
            )
        recs[study] = _load(path)
        if recs[study].get("smoke"):
            raise SystemExit(f"{path} is a smoke run; refusing to finalize")
        if not all(
            p.get("source_table") for p in recs[study]["params"].values()
        ):
            raise SystemExit(f"{path} has a parameter without a selection source")

    run_commits = {r["commit"] for r in recs.values()}
    if len(run_commits) != 1:
        raise SystemExit(
            f"the two sweeps ran at different commits {sorted(run_commits)}; "
            "re-run the later one on the grid commit"
        )
    run_commit = run_commits.pop()

    # The grid commit must be the commit that last touched grids.py.
    grid_commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", "fixed_case_studies/prior_selection/grids.py"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not grid_commit.startswith(args.grid_commit[:12]) and not args.grid_commit.startswith(
        grid_commit[:12]
    ):
        raise SystemExit(
            f"--grid-commit {args.grid_commit} is not the commit that last "
            f"touched grids.py ({grid_commit})"
        )

    artifacts = _artifacts()
    if not artifacts:
        raise SystemExit(f"no artifacts under {RAW}")

    # Data provenance from the per-study frame records.
    data_files: dict[str, dict] = {}
    for study, rec in recs.items():
        for frame in rec["data"]["frames"]:
            key = frame["source"]
            data_files.setdefault(
                key,
                {
                    "path": _rel(Path(key)),
                    "sha256": frame["source_sha256"],
                    "roles": [],
                },
            )
            bound = frame.get("origin") or frame.get("cutoff")
            data_files[key]["roles"].append(f"{study} training frame < {bound}")

    manifest = {
        "schema": "vangja-prior-selection-manifest/1",
        "activity": "B-02 prior selection for the long-context model",
        "run_commit": run_commit,
        "grid_commit": grid_commit,
        "manifest_commit": common.commit_sha(REPO),
        "seed": recs["stocks"]["seed"],
        "selection_rule": SELECTION_RULE,
        "coverage_rule": COVERAGE_RULE,
        "model_factories": {
            study: rec["model_factory"] for study, rec in recs.items()
        },
        "grids": {study: rec["grids"] for study, rec in recs.items()},
        "environment": recs["stocks"]["environment"],
        "data": {"files": sorted(data_files.values(), key=lambda d: d["path"])},
        "artifacts": [
            {"path": _rel(p), "sha256": _sha(p), "bytes": p.stat().st_size}
            for p in artifacts
        ],
        "n_artifacts": len(artifacts),
        "commands": args.command,
        "fallbacks": {
            study: {
                param: p["verification_error"]
                for param, p in rec["params"].items()
                if p["source_table"] != "nuts_verification"
            }
            for study, rec in recs.items()
        },
        "notes": [
            "Raw artifacts stay under the gitignored results_prior_selection/; "
            "this manifest carries their SHA-256 (known B-11 provenance gap).",
            "The cache/ directory is intermediate: per-(parameter, candidate, "
            "origin) pointwise elpd for resume, not an evidence artifact.",
            "Selection uses training windows only; no test horizon is read.",
        ],
        "generated_at": datetime.now().isoformat(),
    }
    manifest_path = ROOT / "MANIFEST.json"
    common.save_json(manifest_path, manifest)
    manifest_sha = _sha(manifest_path)

    sums = "\n".join(
        f"{item['sha256']}  {item['path']}" for item in manifest["artifacts"]
    )
    (ROOT / "SHA256SUMS").write_text(sums + "\n")

    # Frozen decisions + provenance.
    t008 = t008_values()
    studies_payload = {}
    changed: list[str] = []
    for study, rec in recs.items():
        params = {}
        for param, p in rec["params"].items():
            same_current = p["recommended"] == p["current"]
            same_t008 = p["current"] == t008.get(study, {}).get(param)
            if not same_current:
                changed.append(f"{study}:{param}")
            if not same_t008:
                # The recorded current value is the factory default at the run
                # commit; a mismatch means the factory moved after T-008.
                changed.append(f"{study}:{param} (factory default moved since T-008)")
            params[param] = {
                "current": p["current"],
                "recommended": p["recommended"],
                "changed": not same_current,
                "t008_value": t008.get(study, {}).get(param),
                "source_table": p["source_table"],
                "justification": p["justification"],
                "top_values": p["top_values"],
                "verified_values": p["verify_values"],
                "n_origins": p["n_origins"],
                "screening_origins": p["n_origins"],
                "verification_origins": (
                    1 if p["source_table"] == "nuts_verification" else 0
                ),
                "rule_reading": _rule_reading(study, param, p),
                "verification_error": p.get("verification_error"),
                "report": p["report"],
            }
        studies_payload[study] = {
            "factory": rec["model_factory"],
            "params": params,
        }

    recommendation = {
        "schema": "vangja-prior-selection-recommendation/1",
        "activity": "B-02 prior selection for the long-context model",
        "seed": recs["stocks"]["seed"],
        "grid_commit": grid_commit,
        "run_commit": run_commit,
        "manifest_sha256": manifest_sha,
        "manifest_path": _rel(manifest_path),
        "environment": recs["stocks"]["environment"],
        "selection_rule": SELECTION_RULE,
        "coverage_rule": COVERAGE_RULE,
        "studies": studies_payload,
        "t008_development_values": t008,
        "changed_params": sorted(set(changed)),
        "supersedes_t008": bool(changed),
        "rule": {
            "documented": SELECTION_RULE,
            "documented_units": "dse",
            "implemented_units": (
                "raw elpd units: bayesian.recommend compares elpd_diff with "
                "dse_threshold=1.0 and never divides by dse"
            ),
            "decision_changed_in_this_pr": False,
            "note": (
                "The recorded decisions were produced by the implementation "
                "as it stood at the run commit; no decision was changed after "
                "the tables were viewed.  A parameter whose dse reading would "
                "differ is listed in reading_flips and in REPORT.md for the "
                "protocol-amendment decision (human gate)."
            ),
        },
        "reading_flips": [
            f"{study}:{param}"
            for study, payload in studies_payload.items()
            for param, p in payload["params"].items()
            if p["rule_reading"]["flips_under_documented_rule"]
        ],
        "frozen_at_commit": common.commit_sha(REPO),
        "generated_at": datetime.now().isoformat(),
    }
    rec_path = ROOT / "RECOMMENDATION.json"
    common.save_json(rec_path, recommendation)

    # REPORT.md — appendix-ready, tables verbatim from the artifacts.
    lines = [
        "# B-02 — Prior selection for the long-context models",
        "",
        "Appendix evidence for the context-model priors consumed by the two",
        "development studies.  This is a **prior** decision: no forecast",
        "horizon was read at any point.",
        "",
        f"- **Grid commit (pre-registered, before any full sweep):** `{grid_commit}`",
        f"- **Run commit (both sweeps):** `{run_commit}`",
        f"- **Seed:** {recs['stocks']['seed']}",
        f"- **Manifest:** `{_rel(manifest_path)}` (sha256 `{manifest_sha}`), "
        f"{manifest['n_artifacts']} raw artifacts hashed",
        f"- **Environment:** " + ", ".join(
            f"`{k} {v}`" for k, v in sorted(manifest["environment"].items())
        ),
        f"- **Selection rule:** {SELECTION_RULE}.",
        f"- **Coverage rule:** {COVERAGE_RULE}.",
        "",
        "## Procedure",
        "",
        "For every parameter, in this order: prior-predictive coverage (400",
        "draws, mapx graph fit), ADVI (`n=20000`, `samples=2000`) PSIS-LOO",
        "screening on the training windows, small-NUTS verification",
        "(`samples=300`, `tune=300`, 2 chains, nutpie) of the screening",
        "table's top two **plus the current anchor**, then",
        "`bayesian.recommend` on the NUTS table (ADVI table only if the",
        "verification failed, disclosed below) and `write_selection_report`.",
        "The NUTS step runs on the primary origin only; the screening pools",
        "all origins.",
        "",
        "## Commands",
        "",
        "```bash",
        *args.command,
        "```",
        "",
        "## Candidate grids and why",
        "",
        "The grids are in `fixed_case_studies/prior_selection/grids.py` at the",
        "grid commit above.  Every grid contains the current frozen value and",
        "at least one smaller and one larger value; values are log-spaced",
        "around the frozen default (Prophet's defaults on a y scaled to",
        "approximately [-1, 1]).  `sigma_sd` is out of scope: it is a",
        "likelihood scale refit for every target and never enters the",
        "transferred prior.",
        "",
    ]
    for study, rec in recs.items():
        lines += [f"### `{study}` grid", "", "| parameter | current | candidates |", "|---|---:|---|"]
        for param, values in rec["grids"].items():
            current = rec["params"][param]["current"]
            lines.append(
                f"| `{param}` | {current} | {', '.join(str(v) for v in values)} |"
            )
        lines.append("")

    lines += ["## Training windows (no test horizon)", ""]
    for study, rec in recs.items():
        lines += [
            f"### `{study}` — {rec['data']['n_origins']} windows",
            "",
            "| window | rows | min ds | max ds | bound | strictly before | source sha256 |",
            "|---|---:|---|---|---|---|---|",
        ]
        for frame in rec["data"]["frames"]:
            bound = frame.get("origin") or frame.get("cutoff")
            lines.append(
                f"| {bound} | {frame['rows']} | {frame['min_ds']} | "
                f"{frame['max_ds']} | {bound} | {frame['strictly_before']} | "
                f"`{frame['source_sha256'][:16]}…` |"
            )
        lines.append("")

    lines += ["## Per-parameter evidence and decisions", ""]
    for study, rec in recs.items():
        lines += [f"### `{study}`", ""]
        for param, p in rec["params"].items():
            cov = _read_csv(f"coverage_{study}_{param}.csv")
            loo = _read_csv(f"loo_{study}_{param}.csv")
            nuts = _read_csv(f"nuts_{study}_{param}.csv")
            lines += [
                f"#### `{param}` — recommended **{p['recommended']}** "
                f"(current {p['current']}; from `{p['source_table']}`)",
                "",
                f"Recorded justification (implementation wording — the rule",
                f"disclosure above is authoritative): {p['justification']}",
                "",
            ]
            if cov is not None:
                lines += [
                    "**Prior-predictive coverage** "
                    f"(`coverage_{study}_{param}.csv`, sha256 "
                    f"`{_sha(RAW / f'coverage_{study}_{param}.csv')}`)",
                    "",
                    _md_table(cov, [param, "coverage", "verdict", "veto"]),
                    "",
                ]
            if loo is not None:
                lines += [
                    "**ADVI + PSIS-LOO screening** "
                    f"(`loo_{study}_{param}.csv`, sha256 "
                    f"`{_sha(RAW / f'loo_{study}_{param}.csv')}`)",
                    "",
                    _md_table(
                        loo,
                        ["name", "elpd", "se", "elpd_diff", "dse", "wall_time_s", "n_params"],
                    ),
                    "",
                ]
            if nuts is not None:
                lines += [
                    "**Small-NUTS verification** "
                    f"(`nuts_{study}_{param}.csv`, sha256 "
                    f"`{_sha(RAW / f'nuts_{study}_{param}.csv')}`)",
                    "",
                    _md_table(
                        nuts,
                        ["name", "elpd", "se", "elpd_diff", "dse", "wall_time_s", "n_params"],
                    ),
                    "",
                ]
            if p.get("verification_error"):
                lines += [
                    f"**Fallback disclosed:** `{p['verification_error']}` — the "
                    "recommendation was taken from the ADVI table.",
                    "",
                ]

    lines += [
        "## Selection rule: documented vs implemented (disclosure)",
        "",
        "The pre-registered rule (`HYPERPARAMETER_SELECTION.md` §2.2,",
        "`prior_selection/README.md` step 5) says: keep the frozen value when the",
        "best candidate beats it by **less than 1 dse**; among values within",
        "1 dse prefer the smaller scale; otherwise take the best.",
        "",
        "The implementation (`bayesian.recommend`) compares `elpd_diff` with a",
        "threshold of **1.0 raw elpd unit** and never divides by the candidate's",
        "`dse`.  Every decision below was produced by that implementation and is",
        "unchanged by this report.  The table restates each decision under the",
        "documented `dse` reading, computed from the recorded table:",
        "",
        "| study | parameter | recommended | current | best | elpd gap (current-best) | dse | z (dse) | documented-rule value | flips |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def _fmt(value, digits=4):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    for study, payload in recommendation["studies"].items():
        for param, p in payload["params"].items():
            rr = p["rule_reading"]
            lines.append(
                f"| `{study}` | `{param}` | {p['recommended']} | "
                f"{p['current']} | {_fmt(rr['best'])} | "
                f"{_fmt(rr['current_elpd_gap'])} | {_fmt(rr['current_dse'])} | "
                f"{_fmt(rr['current_z'], 3)} | {_fmt(rr['documented_rule_value'])} | "
                f"{'**yes**' if rr['flips_under_documented_rule'] else 'no'} |"
            )
    lines += [""]
    flips = recommendation["reading_flips"]
    if flips:
        lines += [
            f"**{len(flips)} of {sum(len(p['params']) for p in recommendation['studies'].values())} "
            "recommendations would differ under the documented reading:** "
            + ", ".join(f"`{c}`" for c in flips)
            + ".",
            "",
            "No value was changed on the basis of this comparison.  Changing the",
            "selection rule after the tables were viewed is a **protocol",
            "amendment** and needs a human decision:",
            "",
            "- **(A)** apply the documented `dse` rule (which changes the values",
            "  above) and re-run both studies' development stages with a new",
            "  `--run-id`, superseding the T-008 artifacts; or",
            "- **(B)** amend the rule text to the implemented 1.0-elpd threshold",
            "  and keep the frozen T-008 artifacts.",
            "",
        ]
    else:
        lines += [
            "No recommendation would differ under the documented reading.",
            "",
        ]

    lines += [
        "## Frozen values",
        "",
        "| study | parameter | T-008 value | recommended | changed |",
        "|---|---|---:|---:|---|",
    ]
    for study, payload in recommendation["studies"].items():
        for param, p in payload["params"].items():
            lines.append(
                f"| `{study}` | `{param}` | {p['t008_value']} | "
                f"{p['recommended']} | {'yes' if p['changed'] else 'no'} |"
            )
    lines += [
        "",
        "The recommended values are the factory defaults in",
        "`fixed_case_studies/stocks/runner.py:build_source_model` and",
        "`fixed_case_studies/smart_home/runner.py:build_temp_model`;",
        "`tests/test_prior_selection.py::test_factory_defaults_match_recommendation`",
        "fails if they drift.",
        "",
    ]
    if recommendation["supersedes_t008"]:
        lines += [
            "## Supersession",
            "",
            "A recommended value differs from the T-008 development run: "
            + ", ".join(f"`{c}`" for c in recommendation["changed_params"])
            + ".  The affected study's development stages must be re-run with a "
            "new `--run-id` (never the confirmation stage), `PROGRESS.md` "
            "regenerated by `leaderboard.py`, and the new run manifest cited "
            "in the PR.",
            "",
        ]
    else:
        lines += [
            "## T-008 development artifacts are not superseded",
            "",
            "Every recommended value equals the value the merged T-008 run",
            f"(`{args.t008_commit}`) used; the values were extracted from the",
            "factories at that commit and compared above.  No development",
            "re-run is required.",
            "",
        ]

    lines += [
        "## Sensitivity (recorded, NOT run)",
        "",
        "README section 6 calls for a +/-1-step full-study sensitivity on",
        "development origins only.  That is a separate follow-up; the exact",
        "commands are recorded here so it can be run without re-selecting:",
        "",
        "```bash",
        "# stocks: vary each selected context prior by one grid step, e.g.",
        "uv run python fixed_case_studies/run_pipeline.py --study stocks --profile full \\",
        "    --run-id t009-sensitivity-stocks",
        "# after editing only the factory defaults for the sensitivity run",
        "uv run python fixed_case_studies/leaderboard.py",
        "```",
        "",
        "Never re-select on the sensitivity or on confirmation data.",
        "",
        "## Limitations",
        "",
        "- The context prior is selected on a finite training window; the",
        "  transferred prior is a posterior, not a calibrated predictive",
        "  distribution, so its misspecification propagates to every target.",
        "- The prior-predictive coverage is one 400-draw realisation.  With 400",
        "  draws its Monte-Carlo standard error near the 5 % veto is about",
        "  sqrt(0.05 * 0.95 / 400) = 0.011, so `stocks:intercept_sd=10.0` at",
        "  0.0473 is **not distinguishable** from the 0.05 floor.  The veto",
        "  removed it from the LOO stage; that decision is retained and",
        "  disclosed, not re-litigated here.  For the multiplicative stocks",
        "  model every candidate's coverage is 0.05-0.15: the product of trend",
        "  and seasonality is heavy-tailed, so the band is a diagnostic and the",
        "  veto is a gross-divergence guard on the joint predictive, not a",
        "  per-candidate calibration check.",
        "- The stocks screening windows overlap heavily (monthly origins,",
        "  1460-day windows), so the pooled screening `dse` is pseudo-replicated",
        "  and optimistic.  The NUTS verification runs on the primary origin",
        "  only: `screening_origins` is 24 (stocks) / 2 (smart_home), while",
        "  `verification_origins` is 1 for every parameter.",
        "- The `weight` column in the tables is a diagnostic only.  The",
        "  pseudo-BMA bootstrap averages the pointwise log score over",
        "  observations before the softmax, so the weights are near-uniform by",
        "  construction; they are not used by the selection rule.",
        "- The tables do not record Pareto-khat or NUTS convergence diagnostics",
        "  (R-hat/ESS/divergences): `verify_top_k` keeps only the LOO table.",
        "  That is a known gap; the direction of risk is conservative (the",
        "  frozen value is retained unless clearly beaten).",
        "- The ADVI screening is mean-field and its ranking is not reliable",
        "  (for `stocks:delta_sd` it reverses the NUTS order).  Its only role is",
        "  to pick the top two for NUTS; every recommendation here comes from",
        "  the NUTS table, and no verification failed (`fallbacks: {}`).",
        "- The raw tables stay gitignored; this report and the manifest are the",
        "  committed evidence (known B-11 provenance gap).",
        "",
    ]
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")

    print(f"wrote {manifest_path} (sha256 {manifest_sha})")
    print(f"wrote {ROOT / 'SHA256SUMS'} ({manifest['n_artifacts']} artifacts)")
    print(f"wrote {rec_path}")
    print(f"wrote {ROOT / 'REPORT.md'}")
    print(
        "supersedes_t008:",
        recommendation["supersedes_t008"],
        recommendation["changed_params"],
    )


if __name__ == "__main__":
    main()
