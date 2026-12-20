"""Small normalized-cache loader shared by new-loop dataset modules.

Dataset-specific fetch/parse scripts write the compact normalized cache:

    <cache_dir>/targets.csv    columns: series,ds,y  (or targets/<unit>.csv)
    <cache_dir>/contexts.csv   columns: unit,ds,y    (or contexts/<unit>.csv)
    <cache_dir>/context.csv    columns: ds,y         (shared context)

or expose the files through environment variables.  The loader itself never
downloads data and never reads test rows for training-only commands.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd


def resolve_cache_dir(slug: str, cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    override = os.environ.get(f"NEXT_LOOP_{slug.upper()}_CACHE")
    if override:
        return Path(override).expanduser()
    return Path("next_loop") / "cache" / slug


def load_targets(slug: str, cache_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    base = resolve_cache_dir(slug, cache_dir)
    env_path = os.environ.get(f"NEXT_LOOP_{slug.upper()}_TARGETS_CSV")
    candidates = [Path(env_path).expanduser()] if env_path else []
    candidates += [base / "targets.csv", base / "targets.parquet"]
    frames: dict[str, pd.DataFrame] = {}
    for path in candidates:
        if not path.is_file():
            continue
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        if not {"series", "ds", "y"}.issubset(df.columns):
            raise ValueError(f"{path}: expected columns series,ds,y")
        df["series"] = df["series"].astype(str)
        df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
        df["y"] = pd.to_numeric(df["y"], errors="coerce")
        df = df.dropna(subset=["ds", "y"]).sort_values(["series", "ds"])
        for code, grp in df.groupby("series", sort=True):
            frames[str(code)] = grp[["ds", "y"]].reset_index(drop=True)
        return frames
    tdir = base / "targets"
    if tdir.is_dir():
        for path in sorted(tdir.glob("*.csv")):
            df = pd.read_csv(path)
            if not {"ds", "y"}.issubset(df.columns):
                continue
            df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
            df["y"] = pd.to_numeric(df["y"], errors="coerce")
            df = df.dropna(subset=["ds", "y"]).sort_values("ds")
            frames[path.stem] = df[["ds", "y"]].reset_index(drop=True)
    if not frames:
        raise FileNotFoundError(
            f"no normalized target cache for {slug} under {base}; expected targets.csv or targets/<unit>.csv"
        )
    return frames


def load_contexts(slug: str, cache_dir: str | Path | None = None) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None]:
    base = resolve_cache_dir(slug, cache_dir)
    env_path = os.environ.get(f"NEXT_LOOP_{slug.upper()}_CONTEXT_CSV")
    candidates = [Path(env_path).expanduser()] if env_path else []
    candidates += [base / "contexts.csv", base / "context.csv"]
    frames: dict[str, pd.DataFrame] = {}
    shared: pd.DataFrame | None = None
    for path in candidates:
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        if not {"ds", "y"}.issubset(df.columns):
            raise ValueError(f"{path}: expected columns ds,y")
        df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
        df["y"] = pd.to_numeric(df["y"], errors="coerce")
        df = df.dropna(subset=["ds", "y"]).sort_values("ds")
        if "unit" in df.columns or "series" in df.columns:
            key = "unit" if "unit" in df.columns else "series"
            for code, grp in df.groupby(key, sort=True):
                frames[str(code)] = grp[["ds", "y"]].reset_index(drop=True)
        else:
            shared = df[["ds", "y"]].reset_index(drop=True)
        break
    if not frames and shared is None:
        cdir = base / "contexts"
        if cdir.is_dir():
            for path in sorted(cdir.glob("*.csv")):
                df = pd.read_csv(path)
                if not {"ds", "y"}.issubset(df.columns):
                    continue
                df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
                df["y"] = pd.to_numeric(df["y"], errors="coerce")
                df = df.dropna(subset=["ds", "y"]).sort_values("ds")
                frames[path.stem] = df[["ds", "y"]].reset_index(drop=True)
    if not frames and shared is None:
        raise FileNotFoundError(
            f"no normalized context cache for {slug} under {base}; expected contexts.csv, context.csv or contexts/<unit>.csv"
        )
    return frames, shared


def load_training_targets(
    slug: str,
    origin: str | pd.Timestamp,
    *,
    train_days: int = 91,
    units: Iterable[str] | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    origin_ts = pd.Timestamp(origin)
    cutoff = origin_ts - pd.Timedelta(days=1)
    start = origin_ts - pd.Timedelta(days=int(train_days))
    all_targets = load_targets(slug, cache_dir)
    want = sorted(all_targets) if units is None else [u for u in units if u in all_targets]
    return {
        code: all_targets[code][(all_targets[code]["ds"] >= start) & (all_targets[code]["ds"] <= cutoff)]
        .sort_values("ds")
        .reset_index(drop=True)
        for code in want
    }


def load_context(
    slug: str,
    code: str,
    origin: str | pd.Timestamp,
    *,
    shared: bool = False,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    origin_ts = pd.Timestamp(origin)
    end = origin_ts - pd.Timedelta(days=1)
    frames, shared_frame = load_contexts(slug, cache_dir)
    frame = shared_frame if shared and shared_frame is not None else frames.get(str(code), shared_frame)
    if frame is None:
        raise KeyError(f"no context for {code!r} in {slug}")
    return frame[frame["ds"] <= end].sort_values("ds").reset_index(drop=True)


__all__ = [
    "resolve_cache_dir",
    "load_targets",
    "load_contexts",
    "load_training_targets",
    "load_context",
]
