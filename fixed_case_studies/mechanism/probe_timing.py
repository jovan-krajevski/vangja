"""Pre-freeze timing probe for the mechanism study.

This is not a scoring entry point: it writes no cell artifact and reports no
metric.  It measures the per-cell fit cost on the named probe scenario and
writes a transcript that the frozen protocol's cost rule consumes.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fixed_case_studies.mechanism import generate, runner


def _probe_scenario(protocol: dict) -> generate.Scenario:
    for scenario in generate.scenario_list(protocol):
        if (
            scenario.match == "aligned"
            and scenario.target_history_days == 56
            and scenario.horizon_days == 28
            and scenario.source_days == 1460
        ):
            return scenario
    raise SystemExit("probe scenario not found in the protocol grid")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=".pi/artifacts/tasks/T-016/timing-probe.txt")
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    protocol = generate.load_protocol()
    scenario = _probe_scenario(protocol)
    draw = 1
    scratch = Path(tempfile.mkdtemp(prefix="mechanism-probe-"))
    lines: list[str] = []
    timings: dict = {"scratch": str(scratch), "scenario": scenario.scenario_id, "draw": draw}

    def say(text: str) -> None:
        print(text)
        lines.append(text)

    say(f"probe scenario: {scenario.scenario_id}, draw={draw}")
    say(f"protocol sha256: {generate.protocol_sha256()}")
    say("")

    # One ADVI source fit per context length.
    source_refs = {}
    source_times = {}
    for ctx in protocol["grid"]["factors"]["context_certainty"]["levels"]:
        source_days = int(ctx["source_days"])
        frame, _ = generate.source_frame(protocol, source_days, draw)
        t0 = time.time()
        ref, fitted = runner.load_or_fit_source(
            protocol, frame, source_days, draw, scratch
        )
        elapsed = time.time() - t0
        source_refs[source_days] = ref
        source_times[source_days] = elapsed
        say(
            f"source context={source_days:4d} days n={len(frame):4d} "
            f"fitted_this_call={fitted} elapsed={elapsed:.3f}s"
        )

    source = source_refs[1460]
    source_df, _ = generate.source_frame(protocol, 1460, draw)
    train_df, test_df, _, _ = generate.target_frames(protocol, scenario, draw)

    arm_times = {}
    for arm in generate.arms(protocol):
        model = runner.build_target_model(protocol, arm)
        kwargs = dict(
            scaler=protocol["estimator"]["target_fit"]["scaler"],
            scale_mode=protocol["estimator"]["target_fit"]["scale_mode"],
            sigma_pool_type=protocol["estimator"]["target_fit"]["sigma_pool_type"],
            t_scale_params=source.t_scale_params,
            method="mapx",
            random_seed=generate.target_fit_seed(protocol, scenario, draw),
            progressbar=False,
        )
        spec = runner.arm_spec(protocol, arm)
        if spec["use_source_idata"]:
            kwargs["idata"] = source.trace
        if spec["include_source_in_target"]:
            kwargs["include_source_in_target"] = True
            kwargs["source_data"] = source_df
        t0 = time.time()
        model.fit(train_df, **kwargs)
        model.predict(horizon=scenario.horizon_days)
        elapsed = time.time() - t0
        arm_times[arm] = elapsed
        say(f"target arm={arm:18s} train={len(train_df):3d} elapsed={elapsed:.3f}s")

    # One NUTS fit on the primary arm, for the diagnostic-subset projection.
    est = protocol["diagnostics"]["fit"]
    model = runner.build_target_model(protocol, "both_transfer")
    t0 = time.time()
    model.fit(
        train_df,
        scaler=est["scaler"],
        scale_mode=est["scale_mode"],
        sigma_pool_type=est["sigma_pool_type"],
        t_scale_params=source.t_scale_params,
        method="nuts",
        samples=int(est["samples"]),
        tune=int(est["tune"]),
        chains=int(est["chains"]),
        cores=int(est["cores"]),
        nuts_sampler=est["nuts_sampler"],
        target_accept=float(est["target_accept"]),
        idata=source.trace,
        random_seed=generate.target_fit_seed(protocol, scenario, draw),
        progressbar=False,
    )
    nuts_elapsed = time.time() - t0
    diag = (model.fit_info or {}).get("mcmc_diagnostics", {})
    say(
        "nuts both_transfer elapsed=%.3fs max_r_hat=%s min_ess_bulk=%s "
        "divergences=%s max_tree_depth=%s"
        % (
            nuts_elapsed,
            diag.get("max_r_hat"),
            diag.get("min_ess_bulk"),
            diag.get("n_divergences"),
            diag.get("max_tree_depth"),
        )
    )

    timings.update(
        {
            "source_seconds": {str(k): v for k, v in source_times.items()},
            "arm_seconds": arm_times,
            "nuts_seconds": nuts_elapsed,
        }
    )
    for draws in (5, 3):
        projected = 1.25 * (
            draws * sum(arm_times.values()) * 32
            + draws * sum(source_times.values())
            + 8 * nuts_elapsed
        ) / 3600.0
        timings[f"projected_hours_at_{draws}"] = projected
        say(
            f"projected_hours D={draws}: {projected:.4f} "
            "(1.25 safety; 32 scenarios; 8 NUTS cells)"
        )
    selected = 5 if timings["projected_hours_at_5"] <= 6.0 else (3 if timings["projected_hours_at_3"] <= 6.0 else None)
    timings["selected_draws"] = selected
    say(f"selected draws: {selected}")
    if selected is None:
        say("BLOCKED: even 3 draws exceed 6 h; the grid cannot be run as frozen.")

    payload = json.dumps(timings, indent=2, sort_keys=True)
    out.write_text("\n".join(lines) + "\n\nJSON\n" + payload + "\n")
    out.with_suffix(".json").write_text(payload + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
