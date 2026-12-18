"""Prior selection for the long-context models (appendix activity, B-02).

The frozen procedure is ``fixed_case_studies/prior_selection/README.md``:

1. prior-predictive coverage of every pre-registered candidate (``grids.py``);
2. ADVI + PSIS-LOO screening on the context **training windows only**;
3. small-NUTS verification of the top two (plus the current anchor) using
   ``bayesian.top_values_from_table``;
4. the conservative 1-dse rule (``bayesian.recommend``), taken from the NUTS
   table when it is non-empty and from the ADVI table (fallback disclosed)
   otherwise;
5. a per-parameter report (``bayesian.write_selection_report``) and a
   machine-readable ``recommendation_<study>.json``.

The models are the ones the studies actually fit: the factories are imported
from ``stocks/runner.py`` and ``smart_home/runner.py`` (never re-declared).
The test horizon is never read: the stocks frames are cut strictly before the
origin, and the temperature frames come from the frozen per-cutoff CSVs written
by ``smart_home/01_fetch_data.py``.

The script is checkpointed per (parameter, candidate, origin) for both the
ADVI screening and the NUTS verification, and resumes from
``results_prior_selection/cache``.  Each fit releases its Python/JAX memory,
and at ``VANGJA_MEMORY_RESTART_MB`` (default 1500 MiB) the driver re-execs
itself in a fresh interpreter; the cache is written before the check, so the
restart resumes instead of refitting and the tables are identical.  The guard
exists because PyTensor's numba compilation cache is native and grows with the
graph count: E-0005 was OOM-killed at 4.8 GB after ~200 ADVI fits.

    uv run python fixed_case_studies/prior_selection/run.py --study stocks
    uv run python fixed_case_studies/prior_selection/run.py --study smart_home
    uv run python fixed_case_studies/prior_selection/run.py --study stocks --smoke

Full runs are experiment-managed (one job at a time); the conductor submits
and watches ``checkpoints.progressFile``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from fixed_case_studies import common
from fixed_case_studies.hyperparams import bayesian
from fixed_case_studies.prior_selection import grids as grid_registry
from fixed_case_studies.prior_selection import selection
from fixed_case_studies.smart_home.runner import build_temp_model
from fixed_case_studies.stocks.config import (
    CONTEXT_TICKER,
    CONTEXT_WINDOW_DAYS,
    DEV_ORIGINS,
)
from fixed_case_studies.stocks.runner import build_source_model
from vangja.datasets import load_stock_data
from vangja.datasets.stocks import _safe_ticker_filename

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_prior_selection"
STOCKS_DATA = Path(__file__).resolve().parents[1] / "stocks" / "data"
STOCKS_CACHE = STOCKS_DATA / "tickers"
SMART_HOME_DATA = Path(__file__).resolve().parents[1] / "smart_home" / "data"

ADVI_N = 20000
ADVI_SAMPLES = 2000
PPC_SAMPLES = 400
NUTS_SAMPLES = 300
NUTS_TUNE = 300


# ---------------------------------------------------------------------------
# Study specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StudySpec:
    study: str
    factory: object
    params: tuple[str, ...]
    screening_kwargs: dict
    coverage_kwargs: dict
    nuts_kwargs: dict
    primary_label: str

    def current(self, param: str) -> float:
        """The frozen value: the factory default (single source of truth)."""
        return inspect.signature(self.factory).parameters[param].default

    def cache_tag(self, seed: int) -> str:
        """Cache namespace: includes the fit settings, not just the data."""
        return (
            f"{self.study}-advi-n{ADVI_N}-s{ADVI_SAMPLES}-seed{seed}"
        )


STOCK_SCREENING = dict(
    method="advi",
    n=ADVI_N,
    samples=ADVI_SAMPLES,
    scaler="maxabs",
    scale_mode="complete",
    sigma_pool_type="individual",
)
STOCK_COVERAGE = dict(
    method="mapx",
    scaler="maxabs",
    scale_mode="complete",
    sigma_pool_type="individual",
)
STOCK_NUTS = dict(
    method="nuts",
    samples=NUTS_SAMPLES,
    tune=NUTS_TUNE,
    chains=2,
    cores=2,
    nuts_sampler="nutpie",
    target_accept=0.9,
    scaler="maxabs",
    scale_mode="complete",
    sigma_pool_type="individual",
)

TEMP_SCREENING = dict(
    method="advi",
    n=ADVI_N,
    samples=ADVI_SAMPLES,
    scaler="minmax",
)
TEMP_COVERAGE = dict(method="mapx", scaler="minmax")
TEMP_NUTS = dict(
    method="nuts",
    samples=NUTS_SAMPLES,
    tune=NUTS_TUNE,
    chains=2,
    cores=2,
    nuts_sampler="nutpie",
    target_accept=0.9,
    scaler="minmax",
)

SPECS: dict[str, StudySpec] = {
    "stocks": StudySpec(
        study="stocks",
        factory=build_source_model,
        params=tuple(grid_registry.STOCKS_GRIDS),
        screening_kwargs=STOCK_SCREENING,
        coverage_kwargs=STOCK_COVERAGE,
        nuts_kwargs=STOCK_NUTS,
        primary_label=DEV_ORIGINS[0],
    ),
    "smart_home": StudySpec(
        study="smart_home",
        factory=build_temp_model,
        params=tuple(grid_registry.SMART_HOME_GRIDS),
        screening_kwargs=TEMP_SCREENING,
        coverage_kwargs=TEMP_COVERAGE,
        nuts_kwargs=TEMP_NUTS,
        primary_label=grid_registry.SMART_HOME_CUTOFFS[0],
    ),
}


# ---------------------------------------------------------------------------
# Data frames (training windows only)
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return common.sha256_file(path)


def stock_frames(*, limit: int | None = None) -> tuple[list[tuple[str, pd.DataFrame]], list[dict]]:
    """Context training windows, one per development origin.

    ``load_stock_data`` includes ``split_date`` itself in the training frame.
    The origin day is therefore dropped explicitly so that every frame's max
    ``ds`` is strictly before its origin (the model must not see the forecast
    start).  The one-day difference from the study's own context window is
    immaterial to a prior decision and is disclosed in REPORT.md.
    """
    origins = DEV_ORIGINS[:limit] if limit else DEV_ORIGINS
    frames: list[tuple[str, pd.DataFrame]] = []
    meta: list[dict] = []
    source = STOCKS_CACHE / f"{_safe_ticker_filename(CONTEXT_TICKER)}.csv"
    if not source.exists():
        raise RuntimeError(
            f"missing cached context series {source}; run the stocks fetch first"
        )
    for origin in origins:
        split = pd.Timestamp(origin)
        train, _test = load_stock_data(
            [CONTEXT_TICKER],
            split_date=origin,
            window_size=CONTEXT_WINDOW_DAYS,
            # A one-day horizon can contain no trading day (e.g. a Friday
            # split), which makes load_stock_data drop the series entirely;
            # a week guarantees a post-split observation.  The returned test
            # frame is never used or read by this workflow.
            horizon_size=7,
            cache_path=STOCKS_CACHE,
            interpolate=False,
        )
        train = train[train["ds"] < split].reset_index(drop=True)
        if train.empty:
            raise RuntimeError(f"no training rows before origin {origin}")
        if train["ds"].max() >= split:
            raise AssertionError(
                f"training frame for {origin} reaches {train['ds'].max()} "
                "— a test-horizon observation would leak into selection"
            )
        frames.append((origin, train))
        meta.append(
            {
                "origin": origin,
                "rows": int(len(train)),
                "min_ds": train["ds"].min().date().isoformat(),
                "max_ds": train["ds"].max().date().isoformat(),
                "bound": "origin",
                "strictly_before": True,
                "source": str(source),
                "source_sha256": _sha256(source),
            }
        )
    return frames, meta


def temperature_frames() -> tuple[list[tuple[str, pd.DataFrame]], list[dict]]:
    """Frozen per-cutoff temperature CSVs; no Kaggle download at selection."""
    frames: list[tuple[str, pd.DataFrame]] = []
    meta: list[dict] = []
    for cutoff in grid_registry.SMART_HOME_SELECTION_CUTOFFS:
        path = SMART_HOME_DATA / f"boston_temp_until_{cutoff.replace('-', '')}.csv"
        if not path.exists():
            raise RuntimeError(
                f"missing frozen temperature file {path}; run "
                "smart_home/01_fetch_data.py first"
            )
        df = pd.read_csv(path, parse_dates=["ds"])
        if df.empty:
            raise RuntimeError(f"empty frozen temperature file {path}")
        if df["ds"].max() >= pd.Timestamp(cutoff):
            raise AssertionError(
                f"temperature frame {path} reaches {df['ds'].max()}, "
                f"not strictly before cutoff {cutoff}"
            )
        frames.append((cutoff, df))
        meta.append(
            {
                "cutoff": cutoff,
                "rows": int(len(df)),
                "min_ds": df["ds"].min().date().isoformat(),
                "max_ds": df["ds"].max().date().isoformat(),
                "bound": "cutoff",
                "strictly_before": True,
                "source": str(path),
                "source_sha256": _sha256(path),
            }
        )
    return frames, meta


def study_frames(
    study: str, *, smoke: bool
) -> tuple[list[tuple[str, pd.DataFrame]], list[dict]]:
    if study == "stocks":
        return stock_frames(limit=2 if smoke else None)
    return temperature_frames()


# ---------------------------------------------------------------------------
# Smoke settings (never evidence: separate results directory)
# ---------------------------------------------------------------------------

SMOKE_GRIDS: dict[str, dict[str, list[float]]] = {
    "stocks": {"slope_sd": [2.5, 5.0]},
    "smart_home": {"beta_sd": [1.0, 1.5]},
}


def _smoke_candidates(study: str, param: str) -> list[float]:
    return SMOKE_GRIDS[study][param]


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


# Per-process high-water mark (MiB).  PyTensor's numba compilation cache is
# native and cannot be unloaded from a running interpreter, so ``release_fit_memory``
# only slows the growth (measured ~9 MB/fit at the stocks scale).  At this mark
# the driver re-execs itself; the per-(parameter, candidate, origin) cache is
# already written, so the new process resumes and produces identical tables.
MEMORY_RESTART_MB = 1500
# Every restart follows at least one newly cached fit, so the count is bounded
# by the number of cells (~430 for both studies).  The cap only stops a
# pathological mark that forces a restart after every single fit.
MAX_RESTARTS = 200


def memory_limit_mb() -> int | None:
    """The restart mark: ``VANGJA_MEMORY_RESTART_MB`` or the 1500 MiB default.

    A value of ``0`` (or a negative value) disables the guard for a debugging
    run; an unparsable value keeps the default.
    """
    raw = os.environ.get("VANGJA_MEMORY_RESTART_MB", "").strip()
    if not raw:
        return MEMORY_RESTART_MB
    try:
        value = int(raw)
    except ValueError:
        return MEMORY_RESTART_MB
    return value if value > 0 else None


def _restart_process(reason: str) -> None:
    """Re-exec the identical command in a fresh interpreter (cache preserved)."""
    count = int(os.environ.get("VANGJA_RESTART_COUNT", "0")) + 1
    if count > MAX_RESTARTS:
        raise RuntimeError(
            f"{count} memory restarts without finishing; "
            f"VANGJA_MEMORY_RESTART_MB={memory_limit_mb()} is too low for this "
            "model (raise it or disable with 0)"
        )
    os.environ["VANGJA_RESTART_COUNT"] = str(count)
    _log(f"restarting the sweep in a fresh process (restart {count}): {reason}")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, *sys.argv])


def _guarded(call, **kwargs):
    """Run a fit loop; on the memory mark, re-exec and resume from the cache."""
    try:
        return call(**kwargs)
    except common.MemoryRestartRequired as exc:
        _restart_process(str(exc))
        raise  # unreachable in production; keeps a stubbed-execv test honest


def run_study(study: str, *, seed: int, smoke: bool, verify: bool) -> dict:
    spec = SPECS[study]
    frames, frames_meta = study_frames(study, smoke=smoke)
    out = common.results_dir(OUT)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)

    params = list(spec.params)
    candidate_grids = {p: list(grid_registry.GRIDS[study][p]) for p in params}
    if smoke:
        params = list(SMOKE_GRIDS[study])
        candidate_grids = {p: list(SMOKE_GRIDS[study][p]) for p in params}

    frames_payload = {
        "study": study,
        "seed": seed,
        "smoke": smoke,
        "n_origins": len(frames),
        "origins": [label for label, _ in frames],
        "frames": frames_meta,
    }
    common.save_json(out / f"frames_{study}.json", frames_payload)

    common.progress_start(f"prior_selection:{study}", len(params))
    _log(
        f"{study}: {len(params)} parameter(s), {len(frames)} training window(s), "
        f"smoke={smoke}, seed={seed}"
    )

    tick_wall: list[float] = [pd.Timestamp.now().timestamp()]
    run_started = pd.Timestamp.now().isoformat()
    results: dict[str, dict] = {}
    for param in params:
        started = datetime.now()
        t0 = pd.Timestamp.now()
        current = float(spec.current(param))
        candidates = candidate_grids[param]
        if current not in candidates:
            raise RuntimeError(
                f"{study}:{param}: frozen value {current} is not in the "
                f"pre-registered grid {candidates}"
            )
        _log(f"{param}: current={current}, grid={candidates}")

        # Step 1 — prior-predictive calibration/veto.
        coverage = bayesian.prior_predictive_sweep(
            spec.factory,
            frames[0][1],
            param,
            candidates,
            samples=PPC_SAMPLES,
            seed=seed,
            fit_kwargs=dict(spec.coverage_kwargs),
        )
        coverage = selection.annotate_coverage(coverage, param)
        coverage.to_csv(out / f"coverage_{study}_{param}.csv", index=False)
        _log(f"{param}: coverage\n{coverage.to_string(index=False)}")
        eligible = selection.eligible_candidates(coverage, param)
        if not eligible:
            raise RuntimeError(
                f"{study}:{param}: the prior-predictive veto removed every "
                f"candidate (grid={candidates}); refusing to fit"
            )

        # Step 2 — ADVI + PSIS-LOO screening, training windows only.
        screening, evidence = _guarded(
            bayesian.run_loo_selection,
            model_factory=spec.factory,
            frames=frames,
            param=param,
            candidates=eligible,
            fit_kwargs=dict(spec.screening_kwargs),
            seed=seed,
            cache_dir=out / "cache",
            cache_tag=spec.cache_tag(seed),
            memory_limit_mb=memory_limit_mb(),
        )
        # Publishing drops the pseudo-BMA ``weight`` column (pseudo-replicated
        # over overlapping monthly-origin windows; RV-009 F4).  The cited
        # tables keep elpd/elpd_diff/dse only; no decision uses the weight.
        screening = selection.publish_table(screening)
        screening.to_csv(out / f"loo_{study}_{param}.csv", index=False)
        _log(f"{param}: screening\n{screening.to_string(index=False)}")

        # Step 3 — small-NUTS verification of the top two + current anchor.
        verify_values = selection.verification_values(
            screening, evidence, current, eligible
        )
        nuts_table = None
        nuts_error = None
        if verify:
            try:
                nuts_table = _guarded(
                    bayesian.verify_top_k,
                    model_factory=spec.factory,
                    frames=frames[:1],
                    param=param,
                    top_values=verify_values,
                    fit_kwargs=dict(spec.nuts_kwargs),
                    seed=seed,
                    cache_dir=out / "cache",
                    cache_tag=f"{spec.cache_tag(seed)}-nuts",
                    memory_limit_mb=memory_limit_mb(),
                )
                nuts_table = selection.publish_table(nuts_table)
                nuts_table.to_csv(out / f"nuts_{study}_{param}.csv", index=False)
                _log(
                    f"{param}: NUTS verification on "
                    f"{frames[0][0]}\n{nuts_table.to_string(index=False)}"
                )
            except common.MemoryRestartRequired:
                # The guard must never be reported as a NUTS failure: after the
                # re-exec the verification resumes from its cache.
                raise
            except Exception as err:  # disclosed fallback, never silent
                nuts_error = f"{type(err).__name__}: {err}"
                _log(f"{param}: NUTS verification failed: {nuts_error}")
        else:
            nuts_error = "--no-verify"
            _log(f"{param}: NUTS verification skipped (--no-verify)")

        # Step 4/5 — recommendation + per-parameter report.
        result = selection.select_parameter(
            study=study,
            param=param,
            current=current,
            coverage_table=coverage,
            screening_table=screening,
            evidence=evidence,
            verification_table=nuts_table,
            verification_error=nuts_error,
            report_dir=out / "reports",
            n_origins=len(frames),
            extra={
                "grid": candidates,
                "primary_verification_origin": frames[0][0],
                "screening_method": "advi",
                "screening_n": ADVI_N,
                "screening_samples": ADVI_SAMPLES,
                "nuts_samples": NUTS_SAMPLES,
                "nuts_tune": NUTS_TUNE,
                "elapsed_s": (pd.Timestamp.now() - t0).total_seconds(),
            },
        )
        results[param] = result.as_dict()
        # The workflow's parameters are continuous scale parameters; keep the
        # JSON value a float even when recommend() round-trips 5.0 as int 5.
        results[param]["recommended"] = float(results[param]["recommended"])
        common.progress_tick(param)
        tick_wall.append(pd.Timestamp.now().timestamp())
        _log(
            f"{param}: recommended={result.recommended} "
            f"(from {result.source_table}) — {result.justification}"
        )
        _log(f"{param}: done in {results[param]['elapsed_s']:.1f}s (started {started})")

    gaps = [
        tick_wall[i] - tick_wall[i - 1] for i in range(1, len(tick_wall))
    ]
    tick_stats = {
        "ticks": len(tick_wall),
        "max_inter_tick_s": round(max(gaps), 1) if gaps else None,
        "inter_tick_s": [round(g, 1) for g in gaps],
    }

    payload = {
        "schema": "vangja-prior-selection/1",
        "activity": "B-02 prior selection for the long-context model",
        "study": study,
        "seed": seed,
        "smoke": smoke,
        "commit": common.commit_sha(),
        "started_at": run_started,
        "finished_at": pd.Timestamp.now().isoformat(),
        "environment": common.environment_info(),
        "model_factory": f"{spec.factory.__module__}:{spec.factory.__qualname__}",
        "grid_commit": os.environ.get("VANGJA_GRID_COMMIT", "recorded-by-finalize"),
        "grids": candidate_grids,
        "params": results,
        "progress_ticks": tick_stats,
        "memory_guard": {
            "restart_mb": memory_limit_mb(),
            "restarts": int(os.environ.get("VANGJA_RESTART_COUNT", "0")),
            "rss_mb_at_finish": round(common.current_rss_mb() or 0.0, 1),
            "note": "the driver re-execs at restart_mb and resumes from the "
            "fit cache; the process restarts count is cumulative",
        },
        "data": frames_payload,
        "notes": [
            "Selection uses training windows only; no test horizon is read.",
            "recommendation is taken from the NUTS table when present, else "
            "from the ADVI table with the fallback disclosed.",
            "prior-predictive veto: coverage < 0.05 (too wide) or > 0.95 "
            "(too tight); 0.30-0.60 is a diagnostic target, not a veto.",
            "sigma_sd is not a context prior: it is refit for every target "
            "and never enters the transferred prior.",
            "memory guard: each fit releases Python/JAX memory and the process "
            "re-execs at VANGJA_MEMORY_RESTART_MB, resuming from the fit cache "
            "(same tables; only the process boundary differs).",
        ],
    }
    common.save_json(out / f"recommendation_{study}.json", payload)
    common.progress_finish(
        status="finished",
        max_inter_tick_s=tick_stats["max_inter_tick_s"],
        recommendation_file=f"recommendation_{study}.json",
    )
    _log(
        f"{study}: wrote {out / f'recommendation_{study}.json'} "
        f"(max inter-tick gap {tick_stats['max_inter_tick_s']} s)"
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", choices=sorted(SPECS), required=True)
    ap.add_argument("--seed", type=int, default=common.BASE_SEED)
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="reduced grid/origins, writes results_prior_selection_smoke/",
    )
    ap.add_argument(
        "--no-verify",
        action="store_true",
        help="skip the small-NUTS verification (smoke/debug only)",
    )
    args = ap.parse_args()
    if args.smoke:
        os.environ["VANGJA_PROFILE"] = "smoke"
    run_study(
        args.study,
        seed=args.seed,
        smoke=args.smoke,
        verify=not args.no_verify,
    )


if __name__ == "__main__":
    main()
