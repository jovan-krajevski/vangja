"""Deterministic synthetic data-generating process for the mechanism study.

The module has one job: given the frozen protocol and a (scenario, draw), build
the context (source) and target frames and hash them canonically.  It reads no
dataset and imports nothing from the real-data studies.

Protocol freeze
---------------
``protocol.json`` is byte-frozen by ``PROTOCOL.sha256``.  Every entry point
calls :func:`verify_protocol` before doing any work; a one-byte edit aborts with
``MECHANISM_PROTOCOL_HASH_MISMATCH`` (the caller prints it and exits non-zero).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parent
PROTOCOL_PATH = PACKAGE_DIR / "protocol.json"
PROTOCOL_HASH_PATH = PACKAGE_DIR / "PROTOCOL.sha256"
SERIES_HASHES_PATH = PACKAGE_DIR / "SERIES_HASHES.csv"

RESULTS_DIR = PACKAGE_DIR / "results"
SMOKE_DIR = PACKAGE_DIR.parent / "results_smoke" / "mechanism"
SUMMARY_DIR = PACKAGE_DIR / "summary"


class ProtocolHashError(RuntimeError):
    """The frozen protocol no longer matches ``PROTOCOL.sha256``."""


# ---------------------------------------------------------------------------
# Canonical serialisation and hashing
# ---------------------------------------------------------------------------


def canonical_json(payload) -> str:
    """Stable JSON text used for every hash in the study."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def protocol_sha256(path: Path = PROTOCOL_PATH) -> str:
    return sha256_file(path)


def load_protocol(path: Path = PROTOCOL_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def verify_protocol(
    path: Path = PROTOCOL_PATH,
    hash_path: Path = PROTOCOL_HASH_PATH,
) -> dict:
    """Load the protocol and hard-fail when its sha256 differs from the freeze.

    The expected digest is accepted as either a bare hash or the two-column
    ``sha256sum`` form, so the file can be produced by either tool.
    """
    expected_text = hash_path.read_text(encoding="utf-8").strip()
    expected = expected_text.split()[0] if expected_text else ""
    actual = protocol_sha256(path)
    if actual != expected:
        raise ProtocolHashError(
            "MECHANISM_PROTOCOL_HASH_MISMATCH: "
            f"{path.name} sha256 is {actual}, but {hash_path.name} records "
            f"{expected or '<empty>'}.  The frozen design was modified; "
            "refusing to fit or report.  Re-freeze deliberately or restore the "
            "committed file."
        )
    return load_protocol(path)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    match: str
    target_history: str
    target_history_days: int
    horizon: str
    horizon_days: int
    context_certainty: str
    source_days: int


MATCH_ORDER = (
    "aligned",
    "opposite_trend",
    "seasonal_phase_mismatch",
    "target_has_no_signal",
)


def scenario_list(protocol: dict) -> list[Scenario]:
    """The full frozen Cartesian grid, in protocol order.

    The explicit ``grid.scenarios`` block is authoritative; the factor levels
    are checked against it so a hand-edit that only changes one representation
    is caught rather than silently accepted.
    """
    factors = protocol["grid"]["factors"]
    hist_levels = factors["target_history"]["levels"]
    hor_levels = factors["horizon"]["levels"]
    ctx_levels = factors["context_certainty"]["levels"]
    matches = factors["match"]["levels"]
    order = tuple(m["name"] for m in matches)
    if order != MATCH_ORDER:
        raise ValueError(f"protocol match order {order} != expected {MATCH_ORDER}")

    expected = []
    for match in order:
        for hist in hist_levels:
            for hor in hor_levels:
                for ctx in ctx_levels:
                    sid = (
                        f"m{order.index(match)}_{match}__"
                        f"t{hist['days']}__H{hor['days']}__c{ctx['source_days']}"
                    )
                    expected.append(
                        Scenario(
                            scenario_id=sid,
                            match=match,
                            target_history=hist["name"],
                            target_history_days=int(hist["days"]),
                            horizon=hor["name"],
                            horizon_days=int(hor["days"]),
                            context_certainty=ctx["name"],
                            source_days=int(ctx["source_days"]),
                        )
                    )

    declared = protocol["grid"].get("scenarios")
    if declared is not None:
        declared_ids = [row["scenario_id"] for row in declared]
        expected_ids = [s.scenario_id for s in expected]
        if declared_ids != expected_ids:
            raise ValueError(
                "protocol grid.scenarios does not match the Cartesian product of "
                "grid.factors; refusing to use an ambiguous grid"
            )
    declared_count = protocol["grid"].get("scenario_count")
    if declared_count is not None and len(expected) != int(declared_count):
        raise ValueError(
            f"grid has {len(expected)} scenarios but protocol records "
            f"scenario_count={declared_count}"
        )
    return expected


def draw_ids(protocol: dict, profile: str) -> list[int]:
    ids = [int(x) for x in protocol["grid"]["draws"]["ids"]]
    if profile == "smoke":
        return ids[:1]
    return ids


def arms(protocol: dict) -> list[str]:
    return list(protocol["grid"]["arms_order"])


def profile_scenarios(protocol: dict, profile: str) -> list[Scenario]:
    scenarios = scenario_list(protocol)
    if profile == "smoke":
        # One scenario, all five arms, one draw: enough cells to prove the
        # kill/resume path (>=3) while touching every arm.
        return scenarios[:1]
    return scenarios


def grid_cells(protocol: dict, profile: str) -> list[dict]:
    """Every (scenario, draw, arm) cell of a profile, in a stable order."""
    rows = []
    for scenario in profile_scenarios(protocol, profile):
        for draw in draw_ids(protocol, profile):
            for arm in arms(protocol):
                rows.append(
                    {
                        "profile": profile,
                        "cell_id": cell_id(scenario, draw, arm),
                        "scenario_id": scenario.scenario_id,
                        "match": scenario.match,
                        "target_history": scenario.target_history,
                        "target_history_days": scenario.target_history_days,
                        "horizon": scenario.horizon,
                        "horizon_days": scenario.horizon_days,
                        "context_certainty": scenario.context_certainty,
                        "source_days": scenario.source_days,
                        "draw": draw,
                        "arm": arm,
                    }
                )
    return rows


def grid_sha256(protocol: dict, profile: str = "full") -> str:
    """Hash of the frozen grid identity, used in the idempotency key."""
    payload = {
        "protocol_sha256": protocol_sha256(PROTOCOL_PATH),
        "profile": profile,
        "cells": [
            {
                "cell_id": c["cell_id"],
                "scenario_id": c["scenario_id"],
                "draw": c["draw"],
                "arm": c["arm"],
            }
            for c in grid_cells(protocol, profile)
        ],
    }
    return sha256_text(canonical_json(payload))


def cell_id(scenario: Scenario, draw: int, arm: str) -> str:
    return f"{scenario.scenario_id}__d{int(draw):02d}__{arm}"


def scenario_by_id(protocol: dict, scenario_id: str) -> Scenario:
    for scenario in scenario_list(protocol):
        if scenario.scenario_id == scenario_id:
            return scenario
    raise KeyError(f"unknown scenario {scenario_id!r}")


# ---------------------------------------------------------------------------
# Seeds (all derived from the frozen base; no RNG is ever unseeded)
# ---------------------------------------------------------------------------


def source_dgp_seed(protocol: dict, source_days: int, draw: int) -> int:
    base = int(protocol["seeds"]["base"])
    idx = context_index(protocol, source_days)
    return base + 100_000 + 10_000 * idx + int(draw)


def source_fit_seed(protocol: dict, source_days: int, draw: int) -> int:
    base = int(protocol["seeds"]["base"])
    idx = context_index(protocol, source_days)
    return base + 200_000 + 10_000 * idx + int(draw)


def target_dgp_seed(protocol: dict, scenario: Scenario, draw: int) -> int:
    base = int(protocol["seeds"]["base"])
    return (
        base
        + 300_000
        + 10_000 * context_index(protocol, scenario.source_days)
        + 1_000 * MATCH_ORDER.index(scenario.match)
        + int(draw)
    )


def target_fit_seed(protocol: dict, scenario: Scenario, draw: int) -> int:
    base = int(protocol["seeds"]["base"])
    hist_idx = history_index(protocol, scenario.target_history_days)
    hor_idx = horizon_index(protocol, scenario.horizon_days)
    return (
        base
        + 400_000
        + 10_000 * context_index(protocol, scenario.source_days)
        + 1_000 * MATCH_ORDER.index(scenario.match)
        + 100 * hist_idx
        + 10 * hor_idx
        + int(draw)
    )


def _level_index(protocol: dict, factor: str, field: str, value) -> int:
    levels = protocol["grid"]["factors"][factor]["levels"]
    for i, row in enumerate(levels):
        if row[field] == value:
            return i
    raise KeyError(f"{value!r} is not a level of {factor}.{field}")


def context_index(protocol: dict, source_days: int) -> int:
    return _level_index(protocol, "context_certainty", "source_days", source_days)


def history_index(protocol: dict, history_days: int) -> int:
    return _level_index(protocol, "target_history", "days", history_days)


def horizon_index(protocol: dict, horizon_days: int) -> int:
    return _level_index(protocol, "horizon", "days", horizon_days)


def draw_seeds(protocol: dict) -> list[int]:
    """Every draw-level source seed (the experiment record lists these)."""
    out = []
    for ctx in protocol["grid"]["factors"]["context_certainty"]["levels"]:
        for draw in protocol["grid"]["draws"]["ids"]:
            out.append(source_dgp_seed(protocol, int(ctx["source_days"]), int(draw)))
    return out


# ---------------------------------------------------------------------------
# DGP
# ---------------------------------------------------------------------------


def _draw_params(protocol: dict, source_days: int, draw: int) -> dict:
    dgp = protocol["dgp"]
    rng = np.random.default_rng(source_dgp_seed(protocol, source_days, draw))
    slope_lo, slope_hi = dgp["slope_per_day"]["low"], dgp["slope_per_day"]["high"]
    amp_lo, amp_hi = dgp["weekly_harmonics"][0]["amplitude"]["low"], dgp[
        "weekly_harmonics"
    ][0]["amplitude"]["high"]
    phase_lo, phase_hi = dgp["phase_days"]["low"], dgp["phase_days"]["high"]
    noise_lo, noise_hi = dgp["noise_sd"]["low"], dgp["noise_sd"]["high"]
    return {
        "source_days": int(source_days),
        "draw": int(draw),
        "level0": float(dgp["level_at_day_zero"]),
        "slope": float(rng.uniform(slope_lo, slope_hi)),
        "amp1": float(rng.uniform(amp_lo, amp_hi)),
        "amp2": float(dgp["weekly_harmonics"][1]["amplitude"]),
        "phase": float(rng.uniform(phase_lo, phase_hi)),
        "sigma": float(rng.uniform(noise_lo, noise_hi)),
    }


def _weekly_wave(days: np.ndarray, params: dict) -> np.ndarray:
    t = np.asarray(days, dtype=float)
    phase = params["phase"]
    return params["amp1"] * np.sin(2 * np.pi * (t + phase) / 7.0) + params[
        "amp2"
    ] * np.sin(4 * np.pi * (t + phase) / 7.0)


def _dates(protocol: dict, days: np.ndarray) -> pd.DatetimeIndex:
    start = pd.Timestamp(protocol["dgp"]["start_date"])
    return pd.DatetimeIndex(start + pd.to_timedelta(np.asarray(days), unit="D"))


def source_frame(protocol: dict, source_days: int, draw: int) -> tuple[pd.DataFrame, dict]:
    """The long context series (day 0 .. source_days-1), with its own noise."""
    params = _draw_params(protocol, source_days, draw)
    rng = np.random.default_rng(source_dgp_seed(protocol, source_days, draw))
    days = np.arange(int(source_days))
    y = (
        params["level0"]
        + params["slope"] * days
        + _weekly_wave(days, params)
        + rng.normal(0.0, params["sigma"], size=len(days))
    )
    frame = pd.DataFrame({"ds": _dates(protocol, days), "y": y})
    return frame, params


def target_frames(
    protocol: dict, scenario: Scenario, draw: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Train/test frames for one (scenario, draw).

    The target's training window is the last ``L`` days up to the origin (the
    source's final day); the test window is the ``H`` days after it.  This is
    the real study's geometry (context ends at the origin, target history is
    the tail of the context window), and it makes ``predict(horizon=H)`` start
    at the origin.
    """
    source_days = scenario.source_days
    L = scenario.target_history_days
    H = scenario.horizon_days
    params = _draw_params(protocol, source_days, draw)
    rng = np.random.default_rng(target_dgp_seed(protocol, scenario, draw))
    all_days = np.arange(source_days - L, source_days + H)
    trend_aligned = params["level0"] + params["slope"] * all_days
    wave = _weekly_wave(all_days, params)

    if scenario.match == "aligned":
        signal = trend_aligned + wave
    elif scenario.match == "opposite_trend":
        anchor_day = source_days - L
        anchor_level = params["level0"] + params["slope"] * anchor_day
        signal = anchor_level - params["slope"] * (all_days - anchor_day) + wave
    elif scenario.match == "seasonal_phase_mismatch":
        signal = trend_aligned - wave
    elif scenario.match == "target_has_no_signal":
        signal = np.full(len(all_days), params["level0"] + params["slope"] * (source_days - 1))
    else:  # pragma: no cover - guarded by scenario_list
        raise ValueError(f"unknown match level {scenario.match!r}")

    y = signal + rng.normal(0.0, params["sigma"], size=len(all_days))
    ds = _dates(protocol, all_days)
    train = pd.DataFrame({"ds": ds[:L], "y": y[:L]})
    test = pd.DataFrame({"ds": ds[L:], "y": y[L:]})
    full = pd.DataFrame({"ds": ds, "y": y})
    return train, test, full, params


# ---------------------------------------------------------------------------
# Canonical series hashes
# ---------------------------------------------------------------------------


def frame_sha256(frame: pd.DataFrame) -> str:
    """Exact hash of a (ds, y) frame: float.hex keeps every bit."""
    payload = {
        "ds": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in frame["ds"]],
        "y": [float(v).hex() for v in frame["y"]],
    }
    return sha256_text(canonical_json(payload))


def source_series_hash(protocol: dict, source_days: int, draw: int) -> str:
    frame, _ = source_frame(protocol, source_days, draw)
    return frame_sha256(frame)


def target_series_hash(protocol: dict, scenario: Scenario, draw: int) -> tuple[str, str]:
    """(train+test hash, train-only hash) for one target scenario."""
    train, test, full, _ = target_frames(protocol, scenario, draw)
    return frame_sha256(full), frame_sha256(train)


def series_hash_rows(protocol: dict, profile: str = "full") -> list[dict]:
    """All source and target series identities, deterministically ordered."""
    rows: list[dict] = []
    contexts = [
        int(c["source_days"])
        for c in protocol["grid"]["factors"]["context_certainty"]["levels"]
    ]
    for source_days in contexts:
        for draw in draw_ids(protocol, profile):
            frame, _ = source_frame(protocol, source_days, draw)
            rows.append(
                {
                    "kind": "source",
                    "context_certainty": next(
                        c["name"]
                        for c in protocol["grid"]["factors"]["context_certainty"]["levels"]
                        if int(c["source_days"]) == source_days
                    ),
                    "source_days": source_days,
                    "match": "",
                    "target_history": "",
                    "target_history_days": "",
                    "horizon": "",
                    "horizon_days": "",
                    "draw": draw,
                    "n_obs": int(len(frame)),
                    "seed": source_dgp_seed(protocol, source_days, draw),
                    "series_sha256": frame_sha256(frame),
                }
            )
    for scenario in profile_scenarios(protocol, profile):
        for draw in draw_ids(protocol, profile):
            sha, _ = target_series_hash(protocol, scenario, draw)
            _, _, full, _ = target_frames(protocol, scenario, draw)
            rows.append(
                {
                    "kind": "target",
                    "context_certainty": scenario.context_certainty,
                    "source_days": scenario.source_days,
                    "match": scenario.match,
                    "target_history": scenario.target_history,
                    "target_history_days": scenario.target_history_days,
                    "horizon": scenario.horizon,
                    "horizon_days": scenario.horizon_days,
                    "draw": draw,
                    "n_obs": int(len(full)),
                    "seed": target_dgp_seed(protocol, scenario, draw),
                    "series_sha256": sha,
                }
            )
    return rows


def write_series_hashes(path: Path = SERIES_HASHES_PATH, profile: str = "full") -> str:
    protocol = verify_protocol()
    rows = series_hash_rows(protocol, profile)
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return sha256_file(path)
