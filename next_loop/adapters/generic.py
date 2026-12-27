"""Generic cache-backed adapters for the seven non-OPSD new-loop datasets.

The adapters are fully implemented for the loop's local-pair and shared-context
workflows once the normalized cache files exist under
``next_loop/cache/<slug>/`` (or an environment override).  They never read
target rows at/after an origin in training-only methods.  Raw source download
and parsing are deliberately separated from this loop adapter: the cache
format is small, documented, hashed, and can be populated by a dataset fetch
script or by pointing the env override at an existing export.

Expected cache layout (any of the accepted forms)::

    next_loop/cache/<slug>/
      metadata.json              # optional: shared_context, peer_map, coords, transform, source
      targets.csv                # columns: series, ds, y   (or targets/<unit>.csv: ds,y)
      contexts.csv               # columns: unit, ds, y     (or contexts/<unit>.csv: ds,y)
      context.csv                # one shared context: ds,y (for shared-context datasets)

Environment overrides:
  NEXT_LOOP_CACHE_<DATASET_ID>  or NEXT_LOOP_<SLUG>_CACHE
  NEXT_LOOP_<SLUG>_TARGETS_CSV / NEXT_LOOP_<SLUG>_CONTEXT_CSV
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..common import read_json, utc_now
from ..registry import (
    DatasetSpec,
    context_years,
    min_context_obs,
    min_train_obs,
)
from ..runtime import CommandError
from ..workflow_state import sha256_file

DATASET_CONFIG: dict[str, dict[str, Any]] = {
    "smart_home": {
        "shared_context": True,
        "source_hint": "Legacy fixed_case_studies/smart_home frozen daily appliance and Boston temperature data",
        "licence": "legacy smart-home dataset (see fixed_case_studies/smart_home/data_sha256.json)",
    },
    "melbourne_pedestrian": {
        "shared_context": True,
        "source_hint": "City of Melbourne pedestrian counts (Monash Zenodo 4656626) + NASA POWER Melbourne T2M",
        "licence": "CC BY 4.0",
    },
    "epa_ozone": {
        "shared_context": False,
        "source_hint": "EPA AQS daily 44201 annual ZIPs + NASA POWER site-coordinate T2M",
        "licence": "US Government public domain",
    },
    "eurostat_mortality": {
        "shared_context": False,
        "source_hint": "Eurostat demo_r_mwk3_t weekly NUTS3 deaths + peer-region pairing",
        "licence": "CC BY 4.0",
    },
    "monash_solar": {
        "shared_context": True,
        "source_hint": "Monash solar 10-minute PV station data + NASA POWER Alabama irradiance",
        "licence": "CC BY 4.0",
    },
    "buildingsbench": {
        "shared_context": False,
        "source_hint": "OEDI BuildingsBench transfer subset + NASA POWER true-location T2M",
        "licence": "BSD-3 code; per-dataset data licences",
    },
    "bike_share": {
        "shared_context": False,
        "conditional_shared": True,
        "source_hint": "Citi Bike / Divvy daily rides + NASA POWER city T2M",
        "licence": "Citi Bike custom / Chicago open data",
    },
    "camels_streamflow": {
        "shared_context": False,
        "source_hint": "CAMELS streamflow (Zenodo 15529996) + peer-basin pairing",
        "licence": "CC BY 4.0",
    },
}


class CachedDatasetAdapter:
    implemented = True

    def __init__(self, root: Path, spec: DatasetSpec):
        self.root = Path(root)
        self.spec = spec
        cfg = DATASET_CONFIG.get(spec.slug, {})
        self.config = cfg
        env_dir = (
            os.environ.get(f"NEXT_LOOP_CACHE_{spec.dataset_id}")
            or os.environ.get(f"NEXT_LOOP_{spec.slug.upper()}_CACHE")
        )
        self.cache_dir = Path(env_dir).expanduser() if env_dir else (
            self.root / "next_loop" / "cache" / spec.slug
        )
        self.metadata = read_json(self.cache_dir / "metadata.json") or {}
        if not isinstance(self.metadata, dict):
            self.metadata = {}
        self._targets_cache: dict[str, pd.DataFrame] | None = None
        self._contexts_cache: dict[str, pd.DataFrame] | None = None
        self._shared_context_cache: pd.DataFrame | None = None
        self._provenance: dict[str, Any] = {
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "adapter": "cached_generic",
            "cache_dir": str(self.cache_dir),
            "source_hint": cfg.get("source_hint"),
            "licence": cfg.get("licence"),
            "shared_context": self.shared_context,
            "transform": self.transform,
            "target_transform": self.target_transform,
            "context_transform": self.context_transform,
            "files": {},
        }
        metadata_path = self.cache_dir / "metadata.json"
        if metadata_path.is_file():
            self._record_file(metadata_path)

    # ------------------------------------------------------------------
    # Config and provenance
    # ------------------------------------------------------------------
    @property
    def shared_context(self) -> bool:
        if "shared_context" in self.metadata:
            return bool(self.metadata["shared_context"])
        if self.spec.pooling_regime == "shared":
            return True
        if self.spec.pooling_regime == "conditional":
            return bool(self.config.get("conditional_shared", False))
        return bool(self.config.get("shared_context", False))

    @property
    def transform(self) -> str:
        return str(self.metadata.get("transform", "none"))

    @property
    def target_transform(self) -> str:
        cfg = self.metadata.get("target_transform", self.metadata.get("transform", "none"))
        if isinstance(cfg, dict):
            cfg = cfg.get("name", "none")
        return str(cfg or "none")

    @property
    def context_transform(self) -> dict[str, Any]:
        cfg = self.metadata.get("context_transform")
        return dict(cfg) if isinstance(cfg, dict) else {"name": "none"}

    def _apply_context_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        cfg = self.context_transform
        name = str(cfg.get("name", "none"))
        if name in {"none", ""}:
            return frame
        if name in {"comfort_gaussian", "gaussian_comfort"}:
            center = float(cfg.get("center_c", 20.0))
            width = float(cfg.get("width_c", 5.0))
            out = frame.copy()
            y = pd.to_numeric(out["y"], errors="coerce").astype(float)
            out["y"] = np.exp(-0.5 * ((y - center) / width) ** 2)
            return out
        raise CommandError(f"unknown context_transform {name!r} for {self.spec.slug}")

    def _record_file(self, path: Path) -> None:
        try:
            rel = path.relative_to(self.root).as_posix()
        except ValueError:
            rel = str(path)
        files = self._provenance.setdefault("files", {})
        if rel not in files:
            files[rel] = {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "retrieved_at": utc_now(),
            }

    def _missing(self, what: str, expected: list[Path]) -> None:
        hint = self.config.get("source_hint", "")
        env_slug = self.spec.slug.upper()
        raise FileNotFoundError(
            f"{what} cache for {self.spec.dataset_id} ({self.spec.slug}) was not found. "
            f"Expected one of: {', '.join(str(p) for p in expected)}. "
            f"Source hint: {hint}. Populate the normalized cache or set "
            f"NEXT_LOOP_{env_slug}_TARGETS_CSV / NEXT_LOOP_{env_slug}_CONTEXT_CSV "
            f"(or NEXT_LOOP_CACHE_{self.spec.dataset_id})."
        )

    # ------------------------------------------------------------------
    # Target loading
    # ------------------------------------------------------------------
    def _load_targets(self) -> dict[str, pd.DataFrame]:
        if self._targets_cache is not None:
            return self._targets_cache
        env_path = os.environ.get(f"NEXT_LOOP_{self.spec.slug.upper()}_TARGETS_CSV")
        candidates = [Path(env_path).expanduser()] if env_path else []
        candidates += [self.cache_dir / "targets.csv", self.cache_dir / "targets.parquet"]
        target_dir = self.cache_dir / "targets"
        frames: dict[str, pd.DataFrame] = {}
        path_used: Path | None = None
        for path in candidates:
            if not path.is_file():
                continue
            path_used = path
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path)
            if "series" not in df.columns or "ds" not in df.columns or "y" not in df.columns:
                raise ValueError(
                    f"target cache {path} must have columns series,ds,y; got {list(df.columns)}"
                )
            df["series"] = df["series"].astype(str)
            df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
            df["y"] = pd.to_numeric(df["y"], errors="coerce")
            df = df.dropna(subset=["ds", "y"]).sort_values(["series", "ds"])
            for code, grp in df.groupby("series", sort=True):
                frames[str(code)] = grp[["ds", "y"]].reset_index(drop=True)
            break
        if not frames and target_dir.is_dir():
            for path in sorted(target_dir.glob("*.csv")):
                df = pd.read_csv(path)
                if not {"ds", "y"}.issubset(df.columns):
                    continue
                df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
                df["y"] = pd.to_numeric(df["y"], errors="coerce")
                df = df.dropna(subset=["ds", "y"]).sort_values("ds")
                frames[path.stem] = df[["ds", "y"]].reset_index(drop=True)
                self._record_file(path)
            if frames:
                path_used = None
        if not frames:
            self._missing(
                "target",
                [self.cache_dir / "targets.csv", target_dir / "<unit>.csv"],
            )
        # Preserve units that were screened to zero usable rows (e.g. sensors
        # appearing only after the primary cutoff) so they are reported as
        # exclusions rather than silently absent.
        for unit in self.metadata.get("all_units", []) or []:
            frames.setdefault(str(unit), pd.DataFrame({"ds": pd.Series(dtype="datetime64[ns]"), "y": pd.Series(dtype=float)}))
        if path_used is not None and path_used.suffix != ".parquet":
            self._record_file(path_used)
        self._targets_cache = frames
        return frames

    def load_training_targets(
        self,
        origin: str | pd.Timestamp,
        *,
        train_days: int = 91,
        units: Iterable[str] | None = None,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        origin_ts = pd.Timestamp(origin)
        cutoff = origin_ts - pd.Timedelta(days=1)
        start = origin_ts - pd.Timedelta(days=int(train_days))
        all_targets = self._load_targets()
        want = sorted(all_targets) if units is None else [u for u in units if u in all_targets]
        targets: dict[str, pd.DataFrame] = {}
        sources: dict[str, str] = {}
        for code in want:
            frame = all_targets[code]
            sub = frame[(frame["ds"] >= start) & (frame["ds"] <= cutoff)].copy()
            sub = sub.sort_values("ds").reset_index(drop=True)
            if not sub.empty:
                assert pd.Timestamp(sub["ds"].max()) <= cutoff
            targets[code] = sub
            sources[code] = f"cache:{self.cache_dir.name}"
        return targets, sources

    def load_full_daily_targets(
        self,
        *,
        units: Iterable[str] | None = None,
        max_date: str | pd.Timestamp | None = None,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        all_targets = self._load_targets()
        want = sorted(all_targets) if units is None else [u for u in units if u in all_targets]
        targets: dict[str, pd.DataFrame] = {}
        sources: dict[str, str] = {}
        for code in want:
            frame = all_targets[code].copy()
            if max_date is not None:
                frame = frame[frame["ds"] <= pd.Timestamp(max_date)].copy()
            targets[code] = frame.reset_index(drop=True)
            sources[code] = f"cache:{self.cache_dir.name}"
        return targets, sources

    # Alias for callers that use frequency-neutral naming.
    load_full_targets = load_full_daily_targets

    # ------------------------------------------------------------------
    # Context loading
    # ------------------------------------------------------------------
    def _load_contexts(self) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None]:
        if self._contexts_cache is not None:
            return self._contexts_cache, self._shared_context_cache
        env_path = os.environ.get(f"NEXT_LOOP_{self.spec.slug.upper()}_CONTEXT_CSV")
        candidates = [Path(env_path).expanduser()] if env_path else []
        candidates += [self.cache_dir / "contexts.csv", self.cache_dir / "context.csv"]
        frames: dict[str, pd.DataFrame] = {}
        shared: pd.DataFrame | None = None
        path_used: Path | None = None
        for path in candidates:
            if not path.is_file():
                continue
            path_used = path
            df = pd.read_csv(path)
            if not {"ds", "y"}.issubset(df.columns):
                raise ValueError(f"context cache {path} must have columns ds,y")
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
            ctx_dir = self.cache_dir / "contexts"
            if ctx_dir.is_dir():
                for path in sorted(ctx_dir.glob("*.csv")):
                    df = pd.read_csv(path)
                    if not {"ds", "y"}.issubset(df.columns):
                        continue
                    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
                    df["y"] = pd.to_numeric(df["y"], errors="coerce")
                    df = df.dropna(subset=["ds", "y"]).sort_values("ds")
                    frames[path.stem] = df[["ds", "y"]].reset_index(drop=True)
                    self._record_file(path)
        if not frames and shared is None:
            self._missing(
                "context",
                [self.cache_dir / "contexts.csv", self.cache_dir / "context.csv", self.cache_dir / "contexts" / "<unit>.csv"],
            )
        if path_used is not None:
            self._record_file(path_used)
        self._contexts_cache = frames
        self._shared_context_cache = shared
        return frames, shared

    def load_context(
        self,
        code: str,
        origin: str | pd.Timestamp,
        *,
        context_years: int | None = None,
    ) -> pd.DataFrame:
        origin_ts = pd.Timestamp(origin)
        end = origin_ts - pd.Timedelta(days=1)
        frames, shared = self._load_contexts()
        if self.shared_context:
            frame = (shared if shared is not None else frames.get(str(code)))
            if frame is None and frames:
                frame = next(iter(frames.values()))
        else:
            frame = frames.get(str(code))
            if frame is None and shared is not None:
                frame = shared
        if frame is None:
            raise CommandError(f"no context series found for unit {code!r} in {self.cache_dir}")
        sub = frame[frame["ds"] <= end].copy()
        years = context_years if context_years is not None else context_years_from_spec(self.spec)
        if years is not None:
            start = origin_ts - pd.DateOffset(years=int(years))
            sub = sub[sub["ds"] >= start]
        sub = sub.sort_values("ds").reset_index(drop=True)
        if not sub.empty:
            assert pd.Timestamp(sub["ds"].max()) <= end
        return self._apply_context_transform(sub).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Eligibility / context arms
    # ------------------------------------------------------------------
    def unit_eligibility(
        self,
        targets: dict[str, pd.DataFrame],
        *,
        min_train_days: int | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        threshold = int(min_train_days) if min_train_days is not None else min_train_obs(self.spec)
        eligible: list[str] = []
        excluded: dict[str, str] = {}
        for code in sorted(targets):
            n = int(len(targets[code]))
            if n >= threshold:
                eligible.append(code)
            else:
                excluded[code] = f"n_train={n} (<{threshold})"
        return eligible, excluded

    def peer_unit(self, code: str, eligible_codes: Iterable[str]) -> str | None:
        others = sorted(c for c in eligible_codes if c != code)
        if not others:
            return None
        peer_map = self.metadata.get("peer_map") or {}
        if code in peer_map and str(peer_map[code]) in others:
            return str(peer_map[code])
        coords = self.metadata.get("coords") or {}
        if code in coords:
            try:
                lat, lon = coords[code][:2]
                best, best_d = None, float("inf")
                for other in others:
                    if other not in coords:
                        continue
                    lat2, lon2 = coords[other][:2]
                    d = ((float(lat) - float(lat2)) ** 2 + (float(lon) - float(lon2)) ** 2) ** 0.5
                    if d < best_d:
                        best, best_d = other, d
                if best is not None:
                    return best
            except Exception:
                pass
        return others[0]

    def context_arm_frame(
        self,
        arm: str,
        code: str,
        origin: pd.Timestamp,
        ctx_frame: pd.DataFrame,
        all_targets: dict[str, pd.DataFrame],
        eligible_codes: Iterable[str],
    ) -> pd.DataFrame:
        if arm == "context_X":
            return ctx_frame.copy()
        if arm == "context_N":
            out = ctx_frame.copy()
            shift = 182 if self.spec.freq_alias == "D" else 26
            out["y"] = out["y"].shift(shift).bfill().ffill()
            return out
        start = origin - pd.DateOffset(years=context_years(self.spec) or 5)
        end = origin - pd.Timedelta(days=1)
        arm_min = 60 if self.spec.freq_alias == "D" else 8
        if arm == "context_S":
            own = all_targets.get(code)
            if own is None:
                raise CommandError(f"no target series for temporal-self context {code}")
            own = own.copy()
            own["ds"] = pd.to_datetime(own["ds"])
            sub = own[(own["ds"] >= start) & (own["ds"] <= end)].copy()
            if len(sub) < arm_min:
                sub = own[own["ds"] <= end].copy()
            if len(sub) < arm_min:
                raise CommandError(f"temporal-self context_n={len(sub)} (<{arm_min})")
            return sub[["ds", "y"]].reset_index(drop=True)
        if arm == "context_P":
            peer = self.peer_unit(code, eligible_codes)
            if peer is None:
                raise CommandError("no eligible peer unit")
            frames, shared = self._load_contexts()
            # Prefer the peer's context if contexts are unit-specific; for a
            # shared context use the peer's target history as a peer-series control.
            if not self.shared_context and peer in frames:
                peer_ctx = frames[peer]
                sub = peer_ctx[(peer_ctx["ds"] >= start) & (peer_ctx["ds"] <= end)].copy()
                if len(sub) >= arm_min:
                    return sub.reset_index(drop=True)
            peer_target = all_targets.get(peer)
            if peer_target is None:
                raise CommandError(f"peer {peer} has no target series")
            pt = peer_target.copy()
            pt["ds"] = pd.to_datetime(pt["ds"])
            sub = pt[(pt["ds"] >= start) & (pt["ds"] <= end)].copy()
            if len(sub) < arm_min:
                sub = pt[pt["ds"] <= end].copy()
            if len(sub) < arm_min:
                raise CommandError(f"peer {peer} context_n={len(sub)} (<{arm_min})")
            return sub[["ds", "y"]].reset_index(drop=True)
        if arm == "context_A":
            pieces = []
            for other in sorted(eligible_codes):
                if other == code or other not in all_targets:
                    continue
                df = all_targets[other].copy()
                df["ds"] = pd.to_datetime(df["ds"])
                df = df[(df["ds"] >= start) & (df["ds"] <= end)][["ds", "y"]]
                if not df.empty:
                    pieces.append(df.set_index("ds")["y"])
            if not pieces:
                raise CommandError("no aggregate context series available")
            agg = pd.concat(pieces, axis=1).mean(axis=1).dropna()
            out = pd.DataFrame({"ds": agg.index, "y": agg.to_numpy(dtype=float)}).reset_index(drop=True)
            if len(out) < arm_min:
                # use all available pre-origin history if the context window is shorter
                pieces = []
                for other in sorted(eligible_codes):
                    if other == code or other not in all_targets:
                        continue
                    df = all_targets[other].copy()
                    df["ds"] = pd.to_datetime(df["ds"])
                    df = df[df["ds"] <= end][["ds", "y"]]
                    if not df.empty:
                        pieces.append(df.set_index("ds")["y"])
                agg = pd.concat(pieces, axis=1).mean(axis=1).dropna()
                out = pd.DataFrame({"ds": agg.index, "y": agg.to_numpy(dtype=float)}).reset_index(drop=True)
            if len(out) < arm_min:
                raise CommandError(f"aggregate context_n={len(out)} (<{arm_min})")
            return out
        raise CommandError(f"unknown context arm {arm!r}")

    def provenance_snapshot(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._provenance))


def context_years_from_spec(spec: DatasetSpec) -> int | None:
    return context_years(spec)


__all__ = ["CachedDatasetAdapter", "DATASET_CONFIG"]
