"""Loader and raw-to-cache preparation for Melbourne pedestrian counts.

Source: City of Melbourne pedestrian counts (Monash Time Series Forecasting
Archive, Zenodo 4656626, CC BY 4.0) and NASA POWER daily T2M at Melbourne.

The loop reads the compact normalized cache documented in
``vangja.datasets.generic_cache``.  ``build_normalized_cache`` converts the
downloaded Monash TSF archive and NASA POWER JSON into that cache; it is run
once during data preparation and never at model runtime.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .generic_cache import load_context as _load_context
from .generic_cache import (
    load_contexts,
    load_targets,
)
from .generic_cache import load_training_targets as _load_training_targets

SLUG = "melbourne_pedestrian"
TITLE = "Melbourne pedestrian counts"
SOURCE_HINT = "City of Melbourne pedestrian counts (Monash Zenodo 4656626) + NASA POWER Melbourne T2M"
SHARED_CONTEXT = True
ZENODO_DOI = "10.5281/zenodo.4656626"
PRIMARY_START = "2009-05-01"
PRIMARY_END = "2019-12-31"
MIN_VALID_HOURS_PER_DAY = 18
COMFORT_CENTER_C = 20.0
COMFORT_WIDTH_C = 5.0


def comfort_index(
    temperature: pd.Series | np.ndarray | float,
    *,
    center_c: float = COMFORT_CENTER_C,
    width_c: float = COMFORT_WIDTH_C,
) -> pd.Series | np.ndarray | float:
    """Pre-registered Gaussian comfort transform of temperature.

    Higher values indicate mild conditions comfortable for outdoor walking;
    values approach zero for very cold or very hot conditions.
    """
    arr = np.asarray(temperature, dtype=float)
    out = np.exp(-0.5 * ((arr - float(center_c)) / float(width_c)) ** 2)
    if isinstance(temperature, pd.Series):
        return pd.Series(out, index=temperature.index, name="y")
    if np.isscalar(temperature):
        return float(out)
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_tsf_series(zip_path: Path) -> dict[str, tuple[pd.Timestamp, pd.Series]]:
    """Parse Monash TSF hourly series lines ``T<id>:<start>:<values>``."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".tsf")]
        if not names:
            raise ValueError(f"{zip_path}: no .tsf member found")
        raw = zf.read(names[0]).decode("latin-1").splitlines()
    out: dict[str, tuple[pd.Timestamp, pd.Series]] = {}
    for line in raw:
        if not line.startswith("T") or ":" not in line:
            continue
        name, start, values = line.split(":", 2)
        if not name[1:].isdigit():
            continue
        ts = pd.to_datetime(start.strip(), format="%Y-%m-%d %H-%M-%S")
        arr = pd.to_numeric(pd.Series(values.split(",")), errors="coerce")
        out[name] = (ts.floor("h"), arr)
    if not out:
        raise ValueError(f"{zip_path}: no TSF series parsed")
    return out


def aggregate_daily_counts(
    start: pd.Timestamp,
    values: pd.Series,
    *,
    min_valid_hours: int = MIN_VALID_HOURS_PER_DAY,
    end: str | pd.Timestamp = PRIMARY_END,
    start_bound: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate hourly counts to local calendar-day totals (>=18 valid hours).

    ``start_bound`` is the inclusive lower calendar-day bound. ``None`` uses
    :data:`PRIMARY_START` (2009-05-01).
    """
    lower = PRIMARY_START if start_bound is None else start_bound
    dates = pd.date_range(start=start.floor("h"), periods=len(values), freq="h")
    frame = pd.DataFrame({"ds": dates, "y": values.to_numpy(dtype=float)})
    frame["date"] = frame["ds"].dt.normalize()
    daily = frame.groupby("date").agg(y=("y", "sum"), n_valid=("y", "count"))
    daily = daily[daily["n_valid"] >= int(min_valid_hours)]
    daily = daily[
        (daily.index <= pd.Timestamp(end)) & (daily.index >= pd.Timestamp(lower))
    ]
    return pd.DataFrame(
        {"ds": daily.index.strftime("%Y-%m-%d"), "y": daily["y"].astype(float).round(6)}
    )


def _parse_nasa_t2m(path: Path, variable: str = "T2M") -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload.get("properties", {}).get("parameter", {}).get(variable)
    if not isinstance(values, dict) or not values:
        raise ValueError(f"{path}: missing properties.parameter.{variable}")
    rows = []
    for key, value in values.items():
        if value is None:
            continue
        val = float(value)
        if val <= -900:  # NASA missing/fill sentinel
            continue
        rows.append({"ds": pd.Timestamp(key).strftime("%Y-%m-%d"), "y": val})
    df = (
        pd.DataFrame(rows, columns=["ds", "y"]).sort_values("ds").reset_index(drop=True)
    )
    return df


def build_normalized_cache(
    raw_zip: Path,
    raw_nasa_json: Path,
    cache_dir: Path,
    *,
    min_valid_hours: int = MIN_VALID_HOURS_PER_DAY,
    end: str | pd.Timestamp = PRIMARY_END,
    start_bound: str | pd.Timestamp | None = None,
    context_variable: str = "T2M",
    context_label: str | None = None,
    context_transform: str = "none",
    target_transform: str = "none",
) -> dict[str, Any]:
    """Write normalized targets.csv, context.csv and provenance.json.

    The canonical A7 design uses raw daily T2M and raw counts with no transform.
    Requested transforms are applied before writing: ``context_transform``
    supports ``none`` and ``comfort_gaussian``; ``target_transform`` supports
    ``none`` and ``log1p``.
    """
    if target_transform in {"none", ""}:
        target_transform_name = "none"
    elif target_transform == "log1p":
        target_transform_name = "log1p"
    else:
        raise ValueError(f"unsupported target_transform {target_transform!r}")
    if context_transform in {"none", ""}:
        context_transform_cfg: dict[str, Any] = {"name": "none"}
    elif context_transform in {"comfort_gaussian", "gaussian_comfort"}:
        context_transform_cfg = {
            "name": "comfort_gaussian",
            "center_c": COMFORT_CENTER_C,
            "width_c": COMFORT_WIDTH_C,
        }
    else:
        raise ValueError(f"unsupported context_transform {context_transform!r}")

    lower = PRIMARY_START if start_bound is None else start_bound
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parsed = parse_tsf_series(raw_zip)
    target_frames = []
    units_summary: dict[str, Any] = {}
    for name in sorted(parsed, key=lambda s: int(s[1:])):
        start, values = parsed[name]
        daily = aggregate_daily_counts(
            start,
            values,
            min_valid_hours=min_valid_hours,
            end=end,
            start_bound=lower,
        )
        if target_transform_name == "log1p" and len(daily):
            daily = daily.copy()
            daily["y"] = np.log1p(np.maximum(daily["y"].to_numpy(dtype=float), 0.0))
        target_frames.append(daily.assign(series=name))
        units_summary[name] = {
            "start": str(daily["ds"].min()) if len(daily) else None,
            "end": str(daily["ds"].max()) if len(daily) else None,
            "days": len(daily),
        }
    targets = pd.concat(target_frames, ignore_index=True)[["series", "ds", "y"]]
    targets.to_csv(cache_dir / "targets.csv", index=False)
    context = _parse_nasa_t2m(raw_nasa_json, variable=context_variable)
    if context_transform_cfg["name"] == "comfort_gaussian" and len(context):
        context = context.copy()
        context["y"] = comfort_index(
            context["y"],
            center_c=context_transform_cfg["center_c"],
            width_c=context_transform_cfg["width_c"],
        )
    context.to_csv(cache_dir / "context.csv", index=False)
    metadata = {
        "shared_context": True,
        "context_transform": context_transform_cfg,
        "target_transform": target_transform_name,
        "all_units": [f"T{i}" for i in range(1, len(parsed) + 1)],
        "empty_units": [
            name
            for name, info in units_summary.items()
            if int(info.get("days", 0)) == 0
        ],
        "source": {
            "targets": f"Zenodo 4656626 ({ZENODO_DOI}) pedestrian_counts_dataset.zip -> pedestrian_counts_dataset.tsf",
            "context": context_label
            or f"NASA POWER daily {context_variable}, Melbourne (-37.8136, 144.9631), 1981-01-01..2019-12-31",
        },
        "aggregation": {
            "unit": "local calendar-day total of hourly counts",
            "timestamp_interpretation": "TSF start timestamp + consecutive hourly values",
            "min_valid_hours_per_day": int(min_valid_hours),
            "primary_start": str(pd.Timestamp(lower).date()),
            "primary_end": str(pd.Timestamp(end).date()),
        },
    }
    (cache_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    provenance = {
        "schema": "vangja-melbourne-cache-provenance/1",
        "source_urls": {
            "targets": "https://zenodo.org/records/4656626/files/pedestrian_counts_dataset.zip",
            "context_api": f"https://power.larc.nasa.gov/api/temporal/daily/point?parameters={context_variable}&community=RE&longitude=144.9631&latitude=-37.8136&start=19810101&end=20191231&format=JSON",
        },
        "raw_sha256": {
            raw_zip.name: _sha256(raw_zip),
            raw_nasa_json.name: _sha256(raw_nasa_json),
        },
        "normalized_sha256": {
            "targets.csv": _sha256(cache_dir / "targets.csv"),
            "context.csv": _sha256(cache_dir / "context.csv"),
        },
        "context_variable": context_variable,
        "n_series": len(parsed),
        "n_target_rows": len(targets),
        "n_context_rows": len(context),
        "units": units_summary,
        "aggregation": metadata["aggregation"],
        "context_transform": metadata["context_transform"],
        "target_transform": metadata["target_transform"],
    }
    (cache_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return provenance


def load_training_targets(origin, *, train_days: int = 91, units=None, cache_dir=None):
    return _load_training_targets(
        SLUG, origin, train_days=train_days, units=units, cache_dir=cache_dir
    )


def load_context(code, origin, *, cache_dir=None):
    return _load_context(SLUG, code, origin, shared=SHARED_CONTEXT, cache_dir=cache_dir)


__all__ = [
    "COMFORT_CENTER_C",
    "COMFORT_WIDTH_C",
    "PRIMARY_END",
    "PRIMARY_START",
    "SHARED_CONTEXT",
    "SLUG",
    "SOURCE_HINT",
    "TITLE",
    "aggregate_daily_counts",
    "build_normalized_cache",
    "comfort_index",
    "load_context",
    "load_contexts",
    "load_targets",
    "load_training_targets",
    "parse_tsf_series",
]
