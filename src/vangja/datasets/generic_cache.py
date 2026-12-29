"""Small normalized-cache loader shared by new-loop dataset modules.

Dataset-specific fetch/parse scripts write the compact normalized cache:

    <cache_dir>/targets.csv    columns: series,ds,y  (or targets/<unit>.csv)
    <cache_dir>/contexts.csv   columns: unit,ds,y    (or contexts/<unit>.csv)
    <cache_dir>/context.csv    columns: ds,y         (shared context)

or expose the files through environment variables.  The loader itself never
downloads data and never reads test rows for training-only commands: CSV
files are streamed in chunks and rows after the requested cutoff are
discarded before collection.  Cache files that exist but contain no valid
rows, or per-unit files with malformed columns, raise an error instead of
being silently skipped.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

_CSV_CHUNK_SIZE = 200_000


class EmptyCacheError(FileNotFoundError, ValueError):
    """Raised when an existing cache file yields no valid rows."""


def resolve_cache_dir(slug: str, cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    override = os.environ.get(f"NEXT_LOOP_{slug.upper()}_CACHE")
    if override:
        return Path(override).expanduser()
    return Path("next_loop") / "cache" / slug


def _empty_ds_y() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ds": pd.Series(dtype="datetime64[ns]"),
            "y": pd.Series(dtype="float64"),
        }
    )


def _normalize_table(
    df: pd.DataFrame,
    path: Path,
    *,
    required: set[str],
    group_candidates: tuple[str, ...],
    cutoff: pd.Timestamp | None,
) -> tuple[pd.DataFrame, set[str], int]:
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            f"{path}: expected columns {sorted(required)}; missing {missing}"
        )
    extra_cols = [col for col in group_candidates if col in df.columns]
    for col in ("unit", "series"):
        if col in df.columns and col not in extra_cols:
            extra_cols.append(col)
    out = df[["ds", "y", *extra_cols]].copy()
    for col in extra_cols:
        out[col] = out[col].astype(str)
    out["ds"] = pd.to_datetime(out["ds"], errors="coerce")
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    valid = out["ds"].notna() & out["y"].notna()
    raw_valid_count = int(valid.sum())
    out = out.loc[valid]
    group_col = next((col for col in group_candidates if col in out.columns), None)
    seen = set(out[group_col].astype(str)) if group_col is not None else set()
    if cutoff is not None:
        out = out.loc[out["ds"] <= cutoff]
    return out, seen, raw_valid_count


def _read_cache_table(
    path: Path,
    *,
    required: set[str],
    group_candidates: tuple[str, ...] = (),
    cutoff: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, set[str]]:
    """Read one cache table, discarding rows after ``cutoff`` before collecting."""
    if path.suffix == ".parquet":
        raw = pd.read_parquet(path)
        out, seen, raw_valid_count = _normalize_table(
            raw,
            path,
            required=required,
            group_candidates=group_candidates,
            cutoff=cutoff,
        )
        if raw_valid_count == 0:
            raise EmptyCacheError(f"{path}: cache file contains no valid rows")
        return out, seen

    try:
        header = pd.read_csv(path, nrows=0)
    except pd.errors.EmptyDataError as exc:
        raise EmptyCacheError(f"{path}: cache file is empty") from exc
    missing = sorted(required.difference(header.columns))
    if missing:
        raise ValueError(
            f"{path}: expected columns {sorted(required)}; missing {missing}"
        )

    parts: list[pd.DataFrame] = []
    seen: set[str] = set()
    raw_valid_count = 0
    try:
        chunks = pd.read_csv(path, chunksize=_CSV_CHUNK_SIZE)
        for chunk in chunks:
            out, chunk_seen, chunk_count = _normalize_table(
                chunk,
                path,
                required=required,
                group_candidates=group_candidates,
                cutoff=cutoff,
            )
            seen.update(chunk_seen)
            raw_valid_count += chunk_count
            if not out.empty:
                parts.append(out)
    except pd.errors.EmptyDataError as exc:
        raise EmptyCacheError(f"{path}: cache file is empty") from exc

    if raw_valid_count == 0:
        raise EmptyCacheError(f"{path}: cache file contains no valid rows")
    if parts:
        return pd.concat(parts, ignore_index=True), seen

    extra_cols = [col for col in group_candidates if col in header.columns]
    for col in ("unit", "series"):
        if col in header.columns and col not in extra_cols:
            extra_cols.append(col)
    empty = _empty_ds_y()
    for col in extra_cols:
        empty[col] = pd.Series(dtype="object")
    return empty, seen


def _load_targets(
    slug: str,
    cache_dir: str | Path | None,
    *,
    cutoff: pd.Timestamp | None,
) -> dict[str, pd.DataFrame]:
    base = resolve_cache_dir(slug, cache_dir)
    env_path = os.environ.get(f"NEXT_LOOP_{slug.upper()}_TARGETS_CSV")
    candidates = [Path(env_path).expanduser()] if env_path else []
    candidates += [base / "targets.csv", base / "targets.parquet"]
    for path in candidates:
        if not path.is_file():
            continue
        df, seen = _read_cache_table(
            path,
            required={"series", "ds", "y"},
            group_candidates=("series",),
            cutoff=cutoff,
        )
        frames: dict[str, pd.DataFrame] = {}
        if not df.empty:
            df = df.sort_values(["series", "ds"])
            for code, grp in df.groupby("series", sort=True):
                frames[str(code)] = grp[["ds", "y"]].reset_index(drop=True)
        all_codes = sorted(set(frames) | seen)
        return {code: frames.get(code, _empty_ds_y()) for code in all_codes}

    frames = {}
    tdir = base / "targets"
    if tdir.is_dir():
        for path in sorted(tdir.glob("*.csv")):
            df, _ = _read_cache_table(
                path,
                required={"ds", "y"},
                cutoff=cutoff,
            )
            frame = df[["ds", "y"]] if not df.empty else _empty_ds_y()
            frames[path.stem] = frame.sort_values("ds").reset_index(drop=True)
    if not frames:
        raise FileNotFoundError(
            f"no normalized target cache for {slug} under {base}; expected targets.csv or targets/<unit>.csv"
        )
    return frames


def load_targets(
    slug: str, cache_dir: str | Path | None = None
) -> dict[str, pd.DataFrame]:
    return _load_targets(slug, cache_dir, cutoff=None)


def _load_contexts(
    slug: str,
    cache_dir: str | Path | None,
    *,
    cutoff: pd.Timestamp | None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None]:
    base = resolve_cache_dir(slug, cache_dir)
    env_path = os.environ.get(f"NEXT_LOOP_{slug.upper()}_CONTEXT_CSV")
    candidates = [Path(env_path).expanduser()] if env_path else []
    candidates += [base / "contexts.csv", base / "context.csv"]
    for path in candidates:
        if not path.is_file():
            continue
        df, seen = _read_cache_table(
            path,
            required={"ds", "y"},
            group_candidates=("unit", "series"),
            cutoff=cutoff,
        )
        frames: dict[str, pd.DataFrame] = {}
        shared: pd.DataFrame | None = None
        key = (
            "unit"
            if "unit" in df.columns
            else ("series" if "series" in df.columns else None)
        )
        if key is None:
            if df.empty:
                shared = _empty_ds_y()
            else:
                shared = df[["ds", "y"]].sort_values("ds").reset_index(drop=True)
        else:
            if not df.empty:
                for code, grp in df.groupby(key, sort=True):
                    frames[str(code)] = (
                        grp[["ds", "y"]].sort_values("ds").reset_index(drop=True)
                    )
            all_codes = sorted(set(frames) | seen)
            frames = {code: frames.get(code, _empty_ds_y()) for code in all_codes}
        return frames, shared

    frames = {}
    shared = None
    cdir = base / "contexts"
    if cdir.is_dir():
        for path in sorted(cdir.glob("*.csv")):
            df, _ = _read_cache_table(
                path,
                required={"ds", "y"},
                cutoff=cutoff,
            )
            frame = df[["ds", "y"]] if not df.empty else _empty_ds_y()
            frames[path.stem] = frame.sort_values("ds").reset_index(drop=True)
    if not frames and shared is None:
        raise FileNotFoundError(
            f"no normalized context cache for {slug} under {base}; expected contexts.csv, context.csv or contexts/<unit>.csv"
        )
    return frames, shared


def load_contexts(
    slug: str, cache_dir: str | Path | None = None
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None]:
    return _load_contexts(slug, cache_dir, cutoff=None)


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
    all_targets = _load_targets(slug, cache_dir, cutoff=cutoff)
    want = (
        sorted(all_targets) if units is None else [u for u in units if u in all_targets]
    )
    result: dict[str, pd.DataFrame] = {}
    for code in want:
        frame = all_targets[code]
        sub = (
            frame[(frame["ds"] >= start) & (frame["ds"] <= cutoff)]
            .sort_values("ds")
            .reset_index(drop=True)
        )
        if not sub.empty:
            assert pd.Timestamp(sub["ds"].max()) <= cutoff
        result[code] = sub
    return result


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
    frames, shared_frame = _load_contexts(slug, cache_dir, cutoff=end)
    if shared and shared_frame is not None:
        frame = shared_frame
    elif str(code) in frames:
        frame = frames[str(code)]
    else:
        raise KeyError(
            f"no context for {code!r} in {slug} (shared={shared}); "
            "refusing to fall back to a shared context"
        )
    return frame[frame["ds"] <= end].sort_values("ds").reset_index(drop=True)


__all__ = [
    "load_context",
    "load_contexts",
    "load_targets",
    "load_training_targets",
    "resolve_cache_dir",
]
