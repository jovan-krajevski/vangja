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
import re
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
# The commit at which the first-pass evidence bundle recorded the decisions
# produced by the *pre-fix* implementation (1.0 raw elpd units).  The rule
# history in RECOMMENDATION.json/REPORT.md is read from that committed
# bundle, never transcribed by hand.
PREFIX_BUNDLE_COMMIT = "54b070e"
# The post-decision development re-runs (D-009: apply the dse rule).  Their
# manifests are cited instead of copied, and their SHA-256 is recorded in the
# committed bundle so the re-run evidence is identifiable after the raw
# results directory is gone (gitignored).  Never a confirmation run.
PIPELINE_RESULTS = REPO / "fixed_case_studies" / "results" / "pipeline"
SUPERSESSION_RUNS = {
    "stocks": "t009-supersede-stocks",
    "smart_home": "t009-supersede-smart-home",
}
SELECTION_RULE = (
    "keep the frozen value unless the best candidate beats it by more than "
    "1 dse (the standard error of the elpd difference); among values within "
    "1 dse prefer the smaller prior scale"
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


def _supersession_runs() -> list[dict]:
    """Identify the post-decision development re-runs from their manifests.

    Reads the pipeline run manifests when they are present (the worktree),
    and records their path, SHA-256, commit, stage status and progress.  A
    fresh clone has only the recorded fields, which is why the path and hash
    are committed here rather than inferred later.
    """
    out: list[dict] = []
    for study, run_id in sorted(SUPERSESSION_RUNS.items()):
        path = PIPELINE_RESULTS / run_id / "manifest.json"
        if not path.exists():
            continue
        manifest = _load(path)
        stages = [
            {
                "stage": stage.get("stage"),
                "status": stage.get("status"),
                "exit": stage.get("exit_code"),
                "elapsed_s": round(
                    float(stage.get("elapsed_seconds") or stage.get("elapsed_s") or 0.0), 1
                ),
            }
            for stage in manifest.get("stages", [])
        ]
        progress: dict[str, dict] = {}
        for prog in sorted((PIPELINE_RESULTS / run_id).glob(f"{study}/*/progress.json")):
            rec = _load(prog)
            progress[prog.parent.name] = {
                "status": rec.get("status"),
                "completed": rec.get("completed"),
                "total": rec.get("total"),
            }
        out.append(
            {
                "study": study,
                "run_id": run_id,
                "path": _rel(path),
                "sha256": _sha(path),
                "commit": manifest.get("commit"),
                "status": manifest.get("status"),
                "ok": manifest.get("ok"),
                "stages": stages,
                "progress": progress,
                "confirmation_stage": any(
                    "confirm" in str(stage.get("stage") or "") for stage in stages
                ),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Watchdog grace (measured inter-tick gap)
# ---------------------------------------------------------------------------

# The brief set resources.noProgressMinutes=60 for a sweep, not 30, because
# run.py ticks once per parameter block (coverage + all ADVI fits + the small
# NUTS fits).  The measured gaps that justify it are read from the local run
# logs when they are present (they live outside the repository); the values
# recorded below are the fallback so a fresh clone still carries the record.
WATCHDOG_LIMIT_MINUTES = 60
WATCHDOG_RECORDED_MAX_S = {"stocks": 193.3, "smart_home": 58.1}
WATCHDOG_COLD_RECORDED_S = 838.9


def _state_local_dir() -> Path | None:
    """Locate ``.pi/state/local`` from the worktree (or the repository root)."""
    for candidate in (REPO, *REPO.parents):
        path = candidate / ".pi" / "state" / "local"
        if path.is_dir():
            return path
    return None


def _log_max_inter_tick(log: Path) -> tuple[int, float] | None:
    """Return (line number, seconds) of the run's own max inter-tick report."""
    for number, line in enumerate(log.read_text(errors="replace").splitlines(), 1):
        match = re.search(r"max inter-tick gap ([\d.]+) s", line)
        if match:
            return number, float(match.group(1))
    return None


def _log_first_block(log: Path) -> tuple[int, float] | None:
    """Return (line number, seconds) of the first parameter block's elapsed."""
    for number, line in enumerate(log.read_text(errors="replace").splitlines(), 1):
        match = re.search(r"done in ([\d.]+)s \(started", line)
        if match:
            return number, float(match.group(1))
    return None


def _inter_tick_evidence() -> dict:
    """The measured inter-tick gaps behind the 60-minute watchdog grace.

    For each completed sweep the driver prints its own maximum gap; the
    number is verified from the run log when the log is reachable and is
    otherwise the recorded value.  The failed E-0005 run supplies the
    worst cold-cache block (its first parameter block took 838.9 s and ticked
    once; the process was OOM-killed later at 4.8 GB), which is the bound the
    grace must cover.
    Returns a JSON-able block committed in ``MANIFEST.json`` and quoted in
    ``REPORT.md``.
    """
    local = _state_local_dir()
    runs = {}
    for study, run_id in (("stocks", "E-0006"), ("smart_home", "E-0007")):
        entry = {
            "run_id": run_id,
            "recorded_max_s": WATCHDOG_RECORDED_MAX_S[study],
            "measured_live": False,
        }
        log = local / run_id / "attempt-1.log" if local else None
        if log is not None and log.exists():
            hit = _log_max_inter_tick(log)
            entry["log"] = str(log)
            if hit:
                if abs(hit[1] - entry["recorded_max_s"]) > 0.6:
                    raise SystemExit(
                        f"{run_id}: the run log reports {hit[1]} s but the "
                        f"recorded value is {entry['recorded_max_s']} s; the "
                        "watchdog evidence would be transcribed, not measured"
                    )
                entry.update(
                    {
                        "measured_live": True,
                        "max_s": hit[1],
                        "log_line": hit[0],
                        "source": "run-log",
                    }
                )
        runs[study] = entry

    cold = {"run_id": "E-0005", "recorded_first_block_s": WATCHDOG_COLD_RECORDED_S}
    log = local / "E-0005" / "attempt-1.log" if local else None
    if log is not None and log.exists():
        hit = _log_first_block(log)
        cold["log"] = str(log)
        if hit:
            if abs(hit[1] - cold["recorded_first_block_s"]) > 0.6:
                raise SystemExit(
                    f"E-0005: the run log reports {hit[1]} s but the recorded "
                    f"value is {cold['recorded_first_block_s']} s; the watchdog "
                    "evidence would be transcribed, not measured"
                )
            cold.update(
                {
                    "measured_live": True,
                    "first_block_s": hit[1],
                    "log_line": hit[0],
                    "source": "run-log",
                }
            )

    # What the *regenerated* bundle's recommendation files report.  They were
    # recomputed from the fit cache (no fit ran), so their gaps are smaller
    # than the sweeps' and must not be read as the sweep measurement.
    in_band = {}
    for study in ("stocks", "smart_home"):
        path = RAW / f"recommendation_{study}.json"
        if path.exists():
            rec = _load(path)
            in_band[study] = {
                "max_s": rec.get("progress_ticks", {}).get("max_inter_tick_s"),
                "run_commit": rec.get("commit"),
                "cache_hit_regeneration": True,
            }

    limit_s = WATCHDOG_LIMIT_MINUTES * 60
    observed = [
        value
        for value in (
            runs["stocks"].get("max_s", runs["stocks"]["recorded_max_s"]),
            runs["smart_home"].get("max_s", runs["smart_home"]["recorded_max_s"]),
            cold.get("first_block_s", cold["recorded_first_block_s"]),
        )
    ]
    worst = max(observed)
    return {
        "no_progress_limit_minutes": WATCHDOG_LIMIT_MINUTES,
        "no_progress_limit_s": limit_s,
        "completed_sweeps": runs,
        "aborted_cold_block": cold,
        "in_band_regenerated": in_band,
        "worst_observed_s": worst,
        "limit_over_worst": round(limit_s / worst, 2) if worst else None,
        "why": (
            "run.py ticks once per parameter block; the 60-minute grace is a "
            "factor of about 4 over the worst observed block (the cold-cache "
            "first block of the failed E-0005 run), and covers a full "
            "coverage + ADVI + NUTS block without a false stall cancel."
        ),
    }


# ---------------------------------------------------------------------------
# Review record (durable answers, AC7)
# ---------------------------------------------------------------------------

# RV-009's methodologist asked for six changes; the reviewer's items and the
# disposition at this head are recorded in the committed bundle so the
# appendix carries the answer set, not just the PR commentary.  Items 1-4 are
# answered by disclosure because executing them would re-decide a frozen
# choice or add evidence that cannot enter the decision (see each answer).
REVIEW_RECORD = {
    "methodologist": {
        "review": (
            "RV-009 methodologist pass on PR-009 (session a1), repeated by "
            "RV-010 item 4 on PR-010"
        ),
        "verdict_at_answer": "changes_required",
        "items": [
            {
                "id": 1,
                "requirement": "re-estimate coverage with >= 4000 draws",
                "disposition": "declined with disclosure",
                "answer": (
                    "Re-deciding the 0.05 veto after the tables were viewed "
                    "is forbidden by AC2 (no coverage-threshold or veto edit "
                    "after results).  The Monte-Carlo standard error at 400 "
                    "draws (0.0109 near the floor) and the rounding-level "
                    "leverage are stated in the limitations; the "
                    "stocks:intercept_sd=2.5 recommendation is declared "
                    "conditional on that veto."
                ),
            },
            {
                "id": 2,
                "requirement": "run NUTS on the full eligible grid",
                "disposition": "declined with disclosure",
                "answer": (
                    "The frozen README verifies the screening top two plus "
                    "the current anchor; that step was executed as written.  "
                    "The report states that 'best' means best among the "
                    "verified set and that the ADVI top-1 disagrees with the "
                    "NUTS top-1 for 5 of 7 parameters, so the verified set is "
                    "ADVI-chosen."
                ),
            },
            {
                "id": 3,
                "requirement": "store R-hat/ESS/divergences and replicate on a second window",
                "disposition": "declined with disclosure",
                "answer": (
                    "verify_top_k stores only the LOO table, so no NUTS "
                    "convergence statistic exists to report; the verification "
                    "is one window per parameter (2 chains x 300 draws).  This "
                    "is a limitation, not a selection input, and the direction "
                    "of risk is not established (see the RV-011 record below)."
                ),
            },
            {
                "id": 4,
                "requirement": "add an anchor-vector/code fingerprint to the fit cache",
                "disposition": "declined with disclosure (follow-up)",
                "answer": (
                    "The cache key has no source-model or anchor fingerprint.  "
                    "All cached cells postdate the last code change that "
                    "affects them (e490bd3; earliest entry after it), which is "
                    "an inference from the metadata, not a proof; RV-011 item 5 "
                    "is the sharper consequence and is answered below.  Adding "
                    "the fingerprint would invalidate 876 cache cells and needs "
                    "a ~3 h refit; it is recorded as a follow-up, not applied "
                    "mid-study."
                ),
            },
            {
                "id": 5,
                "requirement": "fix the stale manifest sha in the factory docstrings",
                "disposition": "fixed",
                "answer": (
                    "Both docstrings cite the current MANIFEST sha256 and "
                    "tests/test_prior_selection.py::"
                    "test_factory_docstrings_cite_the_current_manifest_sha "
                    "fails if either drifts."
                ),
            },
            {
                "id": 6,
                "requirement": "state the overlapping-window and calibration limitations",
                "disposition": "fixed",
                "answer": (
                    "The limitations state the overlapping selection windows "
                    "(pseudo-replicated screening dse), the unattainable "
                    "0.30-0.60 band for the multiplicative stocks model, and "
                    "that the 0.05 floor is not a per-candidate calibration "
                    "check."
                ),
            },
        ],
    },
    "critic": {
        "review": "RV-010 critic pass on PR-010 (session a1)",
        "top_risks": [
            {
                "id": "R1",
                "risk": "the 32 raw tables are gitignored, so a fresh clone cannot re-run the z values",
                "disposition": "open; brief-mandated B-11 gap",
                "answer": (
                    "AC4 requires the raw results_prior_selection/ directory to "
                    "stay gitignored and the out-of-scope note says to report "
                    "the B-11 gap rather than fabricate sidecars; the merge "
                    "gate needs explicit human risk acceptance."
                ),
            },
            {
                "id": "R2",
                "risk": "the factory docstrings cited a stale MANIFEST sha",
                "disposition": "fixed",
                "answer": "Both docstrings cite the current sha; a test binds them.",
            },
            {
                "id": "R3",
                "risk": "superseding T-008 moves downstream development results",
                "disposition": "answered by disclosure",
                "answer": (
                    "The REPORT's supersession section records the PROGRESS.md "
                    "movement as direction, not as a selection criterion."
                ),
            },
            {
                "id": "R4",
                "risk": "the stocks:intercept_sd change is marginal",
                "disposition": "answered by disclosure",
                "answer": (
                    "z=1.46 (about 0.07 one-sided) and the conditional-on-veto "
                    "statement are in the rule section and the limitations."
                ),
            },
            {
                "id": "R5",
                "risk": "the fit cache has no code/anchor fingerprint",
                "disposition": "answered by disclosure",
                "answer": (
                    "The limitations disclose the cache-key gap and that the "
                    "earliest cached cell postdates e490bd3."
                ),
            },
        ],
    },
    "methodologist_latest": {
        "review": "RV-011 methodologist pre-PR pass on attempt 18 (session in the PR body)",
        "verdict_at_answer": "changes_required",
        "items": [
            {
                "id": 1,
                "requirement": "explain or remove the non-reproducible anchor row",
                "disposition": "explained and restated; re-fit offered to the human",
                "answer": (
                    "The same T-008 prior vector is 2735.066 in "
                    "nuts_stocks_delta_sd.csv and 2733.633 in "
                    "nuts_stocks_intercept_sd.csv (1.43 nats, ~2.6x the 0.541 "
                    "dse).  The report states the within-table paired estimate "
                    "(0.789 +- 0.541), the replicated-anchor gap (0.644 nat, "
                    "1.19 dse) and that the margin is 1.2-1.5 dse, not a "
                    "reproducible 1.46; it also states that the replicated level "
                    "would make the current candidate best, so the comparison is "
                    "not resolved by the committed material.  No new fit was run, "
                    "so the human merge decision is asked to accept the narrow "
                    "claim or require a re-fit of the two anchor cells."
                ),
            },
            {
                "id": 2,
                "requirement": "fix the 0.317 expected-count arithmetic and label the 0.07 as normal-theory",
                "disposition": "fixed",
                "answer": (
                    "The report now says 0.159 one-sided per decision (~1.1 over "
                    "seven if independent), that the seven share one anchor "
                    "series so the count is illustrative, and that 0.071 is a "
                    "normal-theory restatement, not a measured tail."
                ),
            },
            {
                "id": 3,
                "requirement": "delete or qualify 'the direction of risk is conservative'",
                "disposition": "fixed",
                "answer": (
                    "The limitations now say the direction of risk is not "
                    "established because no R-hat/ESS/divergence record is stored."
                ),
            },
            {
                "id": 4,
                "requirement": "replace the asserted heavy-tail mechanism; state that the veto cannot screen delta_sd/slope_sd",
                "disposition": "fixed",
                "answer": (
                    "The limitations cite the measured coverage movement: "
                    "intercept_sd 10->1 0.0473->0.1442, yearly_beta_sd 10->2.5 "
                    "0.0530->0.1035, delta_sd 0.0809->0.0804 over 25x, "
                    "slope_sd 10->1 0.0680->0.0807; coverage cannot screen the "
                    "latter two."
                ),
            },
            {
                "id": 5,
                "requirement": "state that the bundle is reproducible only at run commit 8fe0a6d",
                "disposition": "fixed",
                "answer": (
                    "The cache limitation now says a head re-run would default "
                    "the factories to the recommended values while the cache key "
                    "omits the anchor vector, so a cached yearly_beta_sd cell "
                    "fitted with intercept_sd=5.0 would be reused for a head "
                    "model with 2.5; the bundle is reproducible only at 8fe0a6d."
                ),
            },
            {
                "id": 6,
                "requirement": "record that PSIS-LOO may be the raw lppd fallback",
                "disposition": "fixed",
                "answer": (
                    "The limitations quote scoring.loo_elpd_i's silent fallback "
                    "to the uncorrected pointwise lppd and state that the "
                    "fallback favours larger scales while both changed values "
                    "go smaller."
                ),
            },
        ],
    },
    "gate": {
        "requested_waivers": [
            {
                "gate": "pre-merge:test-diff",
                "why": (
                    "commits ebcd4d6 (4) and 54b070e (1) added 5 pytest.skip "
                    "markers; 8fe0a6d removed all 5 and 258a391 restructured "
                    "the evidence tests to fail by default.  The endpoint has "
                    "no skip and no removed assertion, but the gate scans each "
                    "commit and history may not be rewritten."
                ),
            },
            {
                "gate": "pre-merge:integrity",
                "why": (
                    "19 S1 findings (integrity-scan-head.json), identical "
                    "locations to RV-009 E10: 8 failure-recording/cache-recovery "
                    "exception handlers, 6 required constant imports and their "
                    "uses, 5 test imports/identity asserts; no S0 and no gaming "
                    "pattern."
                ),
            },

        ]
    },
}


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
    """Restate one recorded decision from its table in ``dse`` units.

    ``bayesian.recommend`` now compares ``elpd_diff / dse`` with the 1.0
    threshold, exactly as ``HYPERPARAMETER_SELECTION.md`` §2.2 and
    ``prior_selection/README.md`` step 5 state it.  This helper recomputes
    the z distance of the frozen value from the best candidate directly from
    the recorded table, so the report can show *why* the decision is what it
    is and can prove that no decision depends on a unit mismatch (RV-009 F1,
    ledger finding F-003).

    The first-pass bundle (``PREFIX_BUNDLE_COMMIT``) recorded two decisions
    that the pre-fix 1.0-raw-elpd comparison produced; ``rule_history`` below
    reads those values from git instead of re-deriving them.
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

def pre_fix_decisions() -> dict[str, float]:
    """Decisions recorded by the first-pass bundle (read from git, not memory).

    The first full sweeps ran at ``1b87a70`` with ``bayesian.recommend``
    comparing raw ``elpd_diff`` with 1.0.  The bundle was committed at
    ``PREFIX_BUNDLE_COMMIT``; its RECOMMENDATION.json is the artifact of
    record for those values, so the rule history is compared against it
    instead of retyping the numbers here.
    """
    rel = "fixed_case_studies/prior_selection/RECOMMENDATION.json"
    result = subprocess.run(
        ["git", "show", f"{PREFIX_BUNDLE_COMMIT}:{rel}"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return {}
    prev = json.loads(result.stdout)
    return {
        f"{study}:{param}": float(payload["recommended"])
        for study, st in prev.get("studies", {}).items()
        for param, payload in st.get("params", {}).items()
    }


_COMPONENTS = {"LinearTrend", "FourierSeasonality", "FlatTrend"}

# The module-level literals that define the pre-registered protocol.  Only
# these may not change after the grid commit; comments and docstrings may.
_GRID_NAMES = {"STOCKS_GRIDS", "SMART_HOME_GRIDS", "GRIDS", "SMART_HOME_CUTOFFS"}


def _grid_values(source: str) -> dict:
    """The pre-registered grid values as the module actually executes them.

    The module is constants only (no imports beyond ``__future__`` and no
    side effects), so executing it is safe and also catches a post-literal
    mutation that an AST walk would miss.  A missing name is a protocol
    failure, not a fallback.
    """
    namespace: dict[str, object] = {"__name__": "prior_selection.grids"}
    exec(compile(source, "grids.py", "exec"), namespace)  # noqa: S102 - constants module
    missing = _GRID_NAMES - set(namespace)
    if missing:
        raise SystemExit(f"grids.py is missing one of {sorted(missing)}")
    return {name: namespace[name] for name in sorted(_GRID_NAMES)}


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

    # The grid commit must be the commit that pre-registered the grid *values*.
    # A later prose/docstring edit is allowed only when every value is
    # byte-identical after the AST round-trip; a value change is a protocol
    # amendment and fails here.
    grid_file_commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", "fixed_case_studies/prior_selection/grids.py"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    grid_commit = subprocess.run(
        ["git", "rev-parse", "--verify", f"{args.grid_commit}^{{commit}}"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    same_commit = grid_file_commit.startswith(
        grid_commit[:12]
    ) or grid_commit.startswith(grid_file_commit[:12])
    if not same_commit:
        if _grid_values(_show(grid_commit, _rel(ROOT / "grids.py"))) != _grid_values(
            (ROOT / "grids.py").read_text()
        ):
            raise SystemExit(
                f"--grid-commit {grid_commit}: the grid values changed after "
                f"pre-registration (last grids.py commit is {grid_file_commit}); "
                "that is a protocol amendment, not a doc edit"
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
        "grids_file_last_commit": grid_file_commit,
        "grid_values_unchanged_since_grid_commit": True,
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
        "supersession_runs": _supersession_runs(),
        "watchdog": _inter_tick_evidence(),
        "review_record": REVIEW_RECORD,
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

    # Rule history: what the first-pass (pre-fix) bundle recorded for each
    # parameter vs what the corrected rule recommends from the same tables.
    pre_fix = pre_fix_decisions()
    corrected_decisions = {
        f"{study}:{param}": float(p["recommended"])
        for study, payload in studies_payload.items()
        for param, p in payload["params"].items()
    }
    changed_after_fix = sorted(
        key
        for key, value in corrected_decisions.items()
        if key in pre_fix and float(pre_fix[key]) != value
    )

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
                "dse: bayesian.recommend compares |elpd_diff|/dse with "
                "dse_threshold=1.0 (corrected at {commit}); the first pass "
                "compared raw elpd units"
            ).format(commit=common.commit_sha(REPO)),
            "decision_changed_in_this_pr": bool(changed_after_fix),
            "note": (
                "The pre-registered rule is the dse rule.  The first full "
                "sweeps (run commit {run}) applied it as a 1.0 raw-elpd "
                "threshold because bayesian.recommend never divided by "
                "dse (ledger finding F-003).  The unit bug was corrected "
                "before this bundle was frozen; the pre-registered grids, "
                "the coverage veto and the rule text were NOT edited after "
                "the tables were viewed, and no fit was re-run to change a "
                "decision (the decision is recomputed from the same "
                "tables).  {n} decision(s) changed: {changed}.  Both were "
                "the frozen T-008 values, so the T-008 development "
                "artifacts are superseded and the affected development "
                "stages are re-run with a new --run-id (no confirmation "
                "stage)."
            ).format(
                run=run_commit[:7],
                n=len(changed_after_fix),
                changed=", ".join(changed_after_fix) or "none",
            ),
        },
        "supersession": {
            "reason": (
                "the recommended context priors differ from the T-008 "
                "development run"
            ),
            "changed_params": sorted(set(changed)),
            "runs": _supersession_runs(),
            "progress_md": {
                "path": "PROGRESS.md",
                "sha256": _sha(REPO / "PROGRESS.md"),
                "generated_by": "fixed_case_studies/leaderboard.py",
            },
            "confirmation_stage_run": any(
                run["confirmation_stage"] for run in _supersession_runs()
            ),
            "equality_with_t008": not bool(changed),
        },
        "rule_history": {
            "pre_fix_bundle_commit": PREFIX_BUNDLE_COMMIT,
            "pre_fix_units": "raw elpd units (|elpd_diff| compared with 1.0)",
            "pre_fix_decisions": {k: pre_fix[k] for k in sorted(pre_fix)},
            "corrected_decisions": corrected_decisions,
            "changed_after_fix": changed_after_fix,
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

    watchdog = manifest["watchdog"]
    in_band_text = ", ".join(
        f"{study} {entry['max_s']} s"
        for study, entry in watchdog["in_band_regenerated"].items()
        if entry.get("max_s") is not None
    )

    # REPORT.md — appendix-ready, tables verbatim from the artifacts.
    lines = [
        "# B-02 — Prior selection for the long-context models",
        "",
        "Appendix evidence for the context-model priors consumed by the two",
        "development studies.  This is a **prior** decision: no forecast",
        "horizon entered a model at any point.  (The cached ticker CSV holds",
        "later rows; `stock_frames` truncates every frame strictly before its",
        "origin, and only the truncated frame is used.)",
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
        "## Watchdog grace (measured inter-tick gap)",
        "",
        f"A sweep is queued with `noProgressMinutes={watchdog['no_progress_limit_minutes']}`,",
        "not 30, because `run.py` ticks progress once per parameter block",
        "(coverage + every ADVI fit + the small-NUTS fits).  The measured gaps are:",
        "",
        "| run | gap | source |",
        "|---|---:|---|",
    ]
    for study, entry in watchdog["completed_sweeps"].items():
        if entry.get("measured_live"):
            value = f"{entry['max_s']:.1f} s"
            source = f"`{entry['log']}:{entry['log_line']}` (driver's own report)"
        else:
            value = f"{entry['recorded_max_s']:.1f} s (recorded)"
            source = f"run log `{entry['run_id']}` (not reachable here)"
        lines.append(f"| `{study}` sweep (`{entry['run_id']}`) | {value} | {source} |")
    cold = watchdog["aborted_cold_block"]
    if cold.get("measured_live"):
        cold_value = f"{cold['first_block_s']:.1f} s"
        cold_source = f"`{cold['log']}:{cold['log_line']}` (first block's elapsed time)"
    else:
        cold_value = f"{cold['recorded_first_block_s']:.1f} s (recorded)"
        cold_source = f"run log `{cold['run_id']}` (not reachable here)"
    lines += [
        f"| `{cold['run_id']}` failed cold-cache first block | {cold_value} | {cold_source} |",
        "",
        f"The worst observed block is {watchdog['worst_observed_s']:.1f} s, so the "
        f"{watchdog['no_progress_limit_s']}-second grace is a factor of "
        f"{watchdog['limit_over_worst']} over it.  `E-0005` completed one block",
        "(the 838.9 s start -> first tick gap) and was OOM-killed later at 4.8 GB",
        "anonymous RSS (E-0005 experiment evidence: OOM killer 04:28:14 UTC,",
        "python3 pid 1370 at 4.8 GB).  The memory guard added",
        "afterwards re-execs at the mark and resumes from the fit cache",
        "(`7e37a75`), which is why the completed sweeps did not repeat that growth",
        "and stayed under the grace; the grace itself was not exercised by a false",
        "stall.",
        "",
        "The `recommendation_*.json` files in this bundle were regenerated at",
        f"`{run_commit[:7]}` from the fit cache, so their own",
        f"`progress_ticks.max_inter_tick_s` ({in_band_text}) measure a cache-hit",
        "replay, not the sweep; they are not the number that justifies the",
        "grace.",
        "",
        "## Candidate grids and why",
        "",
        "The grids are in `fixed_case_studies/prior_selection/grids.py` at the",
        "grid commit above.  Every grid contains the **T-008 frozen value at",
        "pre-registration** (the factory default at `64cd28f`) and at least one",
        "smaller and one larger value; values are log-spaced around that anchor",
        "(Prophet's defaults on a y scaled to approximately [-1, 1]).  The anchor",
        "is the pre-registration value, not the post-freeze factory default: after",
        "the freeze `smart_home:beta_sd` is 1.0, the grid minimum, and a grid may",
        "not be re-touched after results were viewed (AC2).  `sigma_sd` is out of",
        "scope: it is a likelihood scale refit for every target and never enters",
        "the transferred prior.",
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
                f"Decision (`bayesian.recommend`, 1 dse rule): "
                f"{p['justification']}",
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
        "## Selection rule: the pre-registered dse rule (implementation corrected)",
        "",
        "The pre-registered rule (`HYPERPARAMETER_SELECTION.md` §2.2,",
        "`prior_selection/README.md` step 5) says: keep the frozen value when the",
        "best candidate beats it by **less than 1 dse** (one standard error of the",
        "elpd difference); among values within 1 dse prefer the smaller scale;",
        "otherwise take the best.",
        "",
        "The first-pass bundle (`54b070e`) applied that threshold as **1.0 raw",
        "elpd unit**: `bayesian.recommend` compared `elpd_diff` directly and never",
        "divided by the candidate's `dse` (ledger finding **F-003**, review",
        "RV-009 F1).  The unit bug was corrected so the implementation matches the",
        "pre-registered text; the **grids, the coverage veto and the rule text were",
        "not edited**, and no fit was re-run to change a decision — every decision",
        "below is recomputed from the same recorded tables.",
        "",
        "Two decisions changed and both were the frozen T-008 values:",
        "`stocks:intercept_sd` 5.0 -> 2.5 (current is 1.46 dse from the best) and",
        "`smart_home:beta_sd` 1.5 -> 1.0 (4.01 dse).  The T-008 development",
        "artifacts are therefore **superseded**: both studies' development stages",
        "are re-run with a new `--run-id` (never the confirmation stage) and",
        "`PROGRESS.md` is regenerated by `leaderboard.py`.  The supersession is",
        "disclosed in the PR with the new run manifest path and SHA-256.",
        "",
        "**Operating characteristics (a 1 dse cut is a convention, not a",
        "significance test).**  `z=1.46` (`stocks:intercept_sd`) is a",
        "normal-theory restatement: about 0.071 one-sided, and 0.159 one-sided",
        "per decision is the tail the `z>1` cut selects.  Seven decisions give a",
        "nominal ~1.1 changes under a null *if they were independent*; they share",
        "one anchor series and a few hundred draws, so the expected count is",
        "illustrative, not a calibrated rate.  The two changed values are",
        "therefore reported as a protocol decision (D-009: apply the",
        "pre-registered rule) and not as proof that the T-008 value was wrong.",
        "'Best' below means the best among the **verified** candidates (screening",
        "top two plus the current anchor): ADVI's top-1 disagrees with the NUTS",
        "top-1 for 5 of 7 parameters (`advi-vs-nuts-rank-probe.txt` in the PR",
        "evidence), so the verified set is ADVI-chosen even though the decision",
        "is taken from the NUTS table.",
        "",
        "**The anchor row is not reproducible across tables.**  The same T-008",
        "prior vector (intercept/slope/yearly/weekly 5.0, delta 0.05) is the",
        "`delta_sd=0.05` anchor at elpd 2735.066 in `nuts_stocks_delta_sd.csv` and",
        "the `intercept_sd=5.0` anchor at 2733.633 in",
        "`nuts_stocks_intercept_sd.csv` — a 1.43-nat difference, about 2.6x the",
        "0.541 dse that sets the `intercept_sd` margin.  The four other stocks",
        "anchors and both smart_home anchors are byte-identical across their",
        "tables.  The within-table paired difference is 0.789 +- 0.541 (z=1.46);",
        "at the replicated anchor level the gap is 0.644 nat (1.19 dse).  Both",
        "exceed the 1-dse cut, but if the replicated level is the current value's",
        "own elpd then the current becomes the best candidate and the rule keeps",
        "it, so which candidate is best is **not resolved by the committed",
        "material**; a re-fit of the two anchor cells would settle it.  The",
        "recorded table keeps `stocks:intercept_sd=2.5` with a **1.2-1.5 dse**",
        "margin, reported as a protocol decision rather than a reproducible",
        "1.46-dse result.  The 600-draw NUTS verification stores no convergence",
        "record, so the discrepancy cannot be attributed from the bundle; the",
        "human merge decision is asked to accept this narrow claim or require the",
        "re-fit.",
        "",
        "**Rule reading at a collision.**  The frozen text says both 'keep the",
        "frozen value when the best beats it by less than 1 dse' and 'among values",
        "within 1 dse prefer the smaller scale', which can collide when the frozen",
        "value is neither the best nor preferred.  The implementation keeps the",
        "frozen value in that case (`fixed_case_studies/hyperparams/bayesian.py:409-415`);",
        "this is the reading used here and it matters for `yearly_beta_sd` and",
        "`smart_home:intercept_sd`, which the stricter reading would move.",
        "",
        "The distance of each frozen value from its table's best is:",
        "",
        "| study | parameter | recommended | current | best | elpd gap (current-best) | dse | z (dse) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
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
                f"{_fmt(rr['current_z'], 3)} |"
            )
    lines += [""]
    flips = recommendation["reading_flips"]
    history = recommendation["rule_history"]
    if flips:
        lines += [
            f"**Unresolved unit mismatch for {len(flips)} parameter(s):** "
            + ", ".join(f"`{c}`" for c in flips)
            + ". This bundle must not be cited until the rule is resolved.",
            "",
        ]
    lines += [
        "The pre-fix reading recorded in the first-pass bundle",
        f"(`{history['pre_fix_bundle_commit']}`) differs for:",
        "",
    ]
    changed_after_fix = history["changed_after_fix"]
    if changed_after_fix:
        for key in changed_after_fix:
            lines.append(
                f"- `{key}`: {history['pre_fix_decisions'][key]} -> "
                f"{history['corrected_decisions'][key]}"
            )
    else:
        lines.append("- none; every recorded decision is unchanged under the dse rule")
    lines += [
        "",
        "The pseudo-BMA `weight` column of `scoring.loo_table` is **not published**:",
        "its Bayesian bootstrap treats pointwise elpd from the overlapping",
        "monthly-origin windows as independent, so it is pseudo-replicated.  No",
        "decision uses it (the rule uses `elpd`, `elpd_diff` and `dse` only).",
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
        supersession = recommendation["supersession"]
        progress_md = supersession["progress_md"]
        lines += [
            "## Supersession of the T-008 development artifacts",
            "",
            "A recommended value differs from the T-008 development run: "
            + ", ".join(f"`{c}`" for c in recommendation["changed_params"])
            + ".  The affected studies' development stages were re-run with a new "
            "`--run-id` (no confirmation stage ever selected); the run manifests "
            "and their SHA-256 are recorded below and in "
            "`RECOMMENDATION.json:supersession`, and `PROGRESS.md` was regenerated "
            "by `leaderboard.py`.",
            "",
            "| study | run id | manifest | sha256 | status | ok | commit |",
            "|---|---|---|---|---|---|---|",
        ]
        for run in supersession["runs"]:
            lines.append(
                f"| `{run['study']}` | `{run['run_id']}` | `{run['path']}` | "
                f"`{run['sha256']}` | {run['status']} | {run['ok']} | "
                f"`{str(run['commit'])[:12]}` |"
            )
        lines += ["", "Executed stages (each manifest):", ""]
        for run in supersession["runs"]:
            stage_text = ", ".join(
                f"`{s['stage']}` {s['status']} (exit {s['exit']}, {s['elapsed_s']} s)"
                for s in run["stages"]
            )
            progress_text = ", ".join(
                f"`{name}` {p['status']} {p['completed']}/{p['total']}"
                for name, p in run["progress"].items()
            )
            lines.append(
                f"- `{run['study']}` ({run['run_id']}): {stage_text}. "
                f"Progress: {progress_text}."
            )
        lines += [
            "",
            f"`PROGRESS.md` sha256 `{progress_md['sha256']}` (generated by "
            f"`{progress_md['generated_by']}`; never hand-edited).  No "
            f"confirmation stage ran: `{supersession['confirmation_stage_run']}`.",
            "",
            "The superseded T-008 artifacts (`.pi/artifacts/E-0004`) are not "
            "deleted; they remain the record of the prior development run.  The "
            "new run is the evidence the protocol cites.",
            "",
            "**Downstream development effect (not a selection criterion).**  The "
            "regenerated leaderboard moves several stocks configs: `main` "
            "1.251 -> 1.255, `seasonal_reg_on` 1.200 -> 1.251, `trend_reg_off` "
            "1.298 -> 1.370, `tight_fs_shrinkage` 1.193 -> 1.201, "
            "`transfer_only` 1.230 -> 1.226; smart_home `main` 0.852 -> 0.851.  "
            "Those numbers are the committed `PROGRESS.md` (sha256 "
            f"`{progress_md['sha256']}`) and the full diff is in the PR evidence; "
            "they are disclosed for direction, not used to revisit the prior "
            "decision.",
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
        "- The prior-predictive coverage is one 400-draw realisation on the",
        "  primary window.  With 400 draws its Monte-Carlo standard error near",
        "  the 5 % veto is about sqrt(0.05 * 0.95 / 400) = 0.011, so",
        "  `stocks:intercept_sd=10.0` at 0.0473 is **not distinguishable** from",
        "  the 0.05 floor.  The veto removed it from the LOO stage; that decision",
        "  is retained and disclosed, not re-litigated here.",
        "- **Coverage is driven by the level prior, not the product tail.**  The",
        "  tables measure it: `intercept_sd` 10.0 -> 1.0 moves coverage",
        "  0.0473 -> 0.1442, `yearly_beta_sd` 10.0 -> 2.5 moves 0.0530 -> 0.1035,",
        "  while `delta_sd` across its full 25x range moves 0.0809 -> 0.0804 and",
        "  `slope_sd` 10 -> 1 moves 0.0680 -> 0.0807.  Coverage is therefore a",
        "  diagnostic for the level/amplitude priors and **cannot screen",
        "  `delta_sd` or `slope_sd`**; the 0.30-0.60 band is unattainable for",
        "  every multiplicative-stocks candidate, so the veto is a",
        "  gross-divergence guard, not a per-candidate calibration check.  The",
        "  earlier 'heavy-tailed product' explanation was asserted, not measured;",
        "  this is the measured version.",
        "- The stocks screening windows overlap heavily (monthly origins,",
        "  1460-day windows), so the pooled screening `dse` is pseudo-replicated",
        "  and optimistic.  The NUTS verification runs on the primary origin",
        "  only: `screening_origins` is 24 (stocks) / 2 (smart_home), while",
        "  `verification_origins` is 1 for every parameter.",
        "- The `weight` column of `scoring.loo_table` is **not published** in",
        "  these tables.  Its pseudo-BMA bootstrap treats pointwise elpd from",
        "  the overlapping monthly-origin windows as independent, so it is",
        "  pseudo-replicated; no decision uses it (the rule uses `elpd`,",
        "  `elpd_diff` and `dse` only).  It is still computed internally for",
        "  the model-averaging helpers that need it.",
        "- The tables do not record Pareto-khat or NUTS convergence diagnostics",
        "  (R-hat/ESS/divergences): `verify_top_k` keeps only the LOO table.",
        "  That is a known gap, so **the direction of risk is not established**:",
        "  it is not known whether the 600 draws over- or under-state the",
        "  differences; the record is disclosed rather than called conservative.",
        "- **`PSIS-LOO` may be the raw lppd fallback.**  `scoring.loo_elpd_i`",
        "  falls back silently to the uncorrected pointwise lppd when `model.loo()`",
        "  is unavailable (`fixed_case_studies/hyperparams/scoring.py:40-48`),",
        "  and no flag is stored, so a table labelled PSIS-LOO could be the",
        "  fallback.  The fallback favours larger scales and both changed values",
        "  go smaller, but this is disclosed, not corrected.",
        "- The ADVI screening is mean-field and its ranking is not reliable",
        "  (for `stocks:delta_sd` it reverses the NUTS order).  Its only role is",
        "  to pick the top two for NUTS; every recommendation here comes from",
        "  the NUTS table, and no verification failed (`fallbacks: {}`).",
        "- **The veto has rounding-level leverage.**  `stocks:intercept_sd=10.0`",
        "  (coverage 0.0473) and `stocks:yearly_beta_sd=10.0` (0.0530) are both",
        "  within ~0.25 MC SE of the 0.05 floor, but only the former was vetoed.",
        "  Excluding 10.0 is what leaves 2.5 as the best verified candidate, so",
        "  the `stocks:intercept_sd=2.5` recommendation is **conditional on that",
        "  veto**; admitting 10.0 would re-open which candidate is best.  The",
        "  threshold was not edited after the tables were viewed (AC2).",
        "- **The selection windows are not independent.**  The stocks origins are",
        "  monthly and their 1460-day context windows overlap heavily; the two",
        "  smart_home cutoffs overlap too.  The pooled screening `dse` is",
        "  pseudo-replicated and the report makes no independence claim; the NUTS",
        "  verification uses one window per parameter.",
        "- **The 0.30-0.60 coverage band is unattainable for the stocks model.**",
        "  Every candidate in every stocks grid has coverage 0.047-0.144, and the",
        "  level prior is what moves it (see the measured coverage bullet), so",
        "  coverage here is a gross-divergence guard, not per-candidate",
        "  calibration; no selected stocks value is calibrated by it.",
        "- **The fit cache has no code or anchor fingerprint.**  The cache key",
        "  encodes the data fingerprint, settings, seed, parameter, value and",
        "  origin, but not the source-model code or the anchor prior vector.",
        "  All cached cells postdate the last code change that affects them",
        "  (`e490bd3`; the earliest entry is after it), which is an inference from",
        "  the cache metadata, not a proof of no mixed regime.  In particular the",
        "  documented re-run at this head would not reproduce the recorded run: the",
        "  factories now default to the recommended values, and a cache hit on",
        "  `yearly_beta_sd` (for example) would silently reuse a cell fitted with",
        "  the T-008 `intercept_sd=5.0` anchor under the head model's",
        "  `intercept_sd=2.5`.  The bundle is reproducible only at run commit",
        "  `8fe0a6d`; `run_commit` names the bundle regeneration commit, not each",
        "  fit's commit.",
        "- The raw tables stay gitignored; this report and the manifest are the",
        "  committed evidence (known B-11 provenance gap).  The supersession run",
        "  manifests are likewise recorded by path + SHA-256 rather than committed.",
        "",
        "## Review record (answer set, AC7)",
        "",
        "The committed record of every reviewer requirement and its disposition.",
        "The full reviewer sessions and the verdict on this head are in the PR",
        "body; this section is the durable copy the appendix cites.",
        "",
        "### Methodologist",
        "",
    ]
    for key, heading in (
        ("methodologist", "RV-009 / RV-010 items"),
        ("methodologist_latest", "RV-011 pre-PR items"),
    ):
        record = REVIEW_RECORD[key]
        lines += [
            f"**{heading}.**  Review: {record['review']}.  Verdict when the "
            f"answers were written: `{record['verdict_at_answer']}`.",
            "",
            "| # | requirement | disposition | answer |",
            "|---|---|---|---|",
        ]
        for item in record["items"]:
            answer = item["answer"].replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {item['id']} | {item['requirement']} | {item['disposition']} | {answer} |"
            )
        lines.append("")
    lines += [
        "### Critic",
        "",
        f"Review: {REVIEW_RECORD['critic']['review']}.",
        "",
        "| risk | disposition | answer |",
        "|---|---|---|",
    ]
    for item in REVIEW_RECORD["critic"]["top_risks"]:
        answer = item["answer"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {item['id']}: {item['risk']} | {item['disposition']} | {answer} |"
        )
    lines += [
        "",
        "### Pre-merge gate waivers requested",
        "",
    ]
    for item in REVIEW_RECORD["gate"]["requested_waivers"]:
        lines.append(f"- `{item['gate']}` — {item['why']}")
    lines += [""]
    (ROOT / "REPORT.md").write_text("\n".join(lines).rstrip("\n") + "\n")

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
