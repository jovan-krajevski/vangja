"""Adapter for the S&P 500 stocks case study.

Reads the frozen legacy ticker cache and the new-loop universe files
(``next_loop/cache/stocks/universe/``) without copying the ~0.5 GB ticker
cache. Trading-day observations are kept as-is; no interpolation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..common import read_json
from ..registry import DatasetSpec, min_context_obs, min_train_obs
from ..runtime import CommandError
from ..workflow_state import sha256_file
from vangja.datasets.stocks import _safe_ticker_filename


class StocksAdapter:
    implemented = True
    shared_context = True
    target_transform = "none"

    def __init__(self, root: Path, spec: DatasetSpec):
        self.root = Path(root)
        self.spec = spec
        env_dir = os.environ.get("NEXT_LOOP_CACHE_STOCKS") or os.environ.get("NEXT_LOOP_STOCKS_CACHE")
        self.cache_dir = Path(env_dir).expanduser() if env_dir else self.root / "next_loop" / "cache" / "stocks"
        self.metadata = read_json(self.cache_dir / "metadata.json") or {}
        if not isinstance(self.metadata, dict):
            self.metadata = {}
        self.universe_dir = self.cache_dir / "universe"
        tickers_rel = self.metadata.get("tickers_cache_rel", "fixed_case_studies/stocks/data/tickers")
        self.tickers_dir = self.root / str(tickers_rel)
        self._targets_cache: dict[str, pd.DataFrame] = {}
        self._context_cache: dict[str, pd.DataFrame] = {}
        self._loaded_tickers: set[str] = set()
        self._provenance = {
            "dataset_id": spec.dataset_id,
            "slug": spec.slug,
            "adapter": "stocks",
            "cache_dir": str(self.cache_dir),
            "tickers_cache": str(self.tickers_dir),
            "files": {},
            "universe_origins": list(self.metadata.get("universe_origins") or []),
        }

    def _require_cache(self) -> None:
        if not self.metadata or not self.universe_dir.is_dir():
            raise FileNotFoundError(
                f"stocks cache not found under {self.cache_dir}; expected normalized "
                "metadata.json and universe/universe_<origin>.csv plus the legacy ticker cache "
                f"at {self.tickers_dir}"
            )
        if not self.tickers_dir.is_dir():
            raise FileNotFoundError(
                f"stocks ticker cache not found at {self.tickers_dir}; restore the frozen "
                "fixed_case_studies/stocks/data/tickers directory"
            )

    def _record(self, path: Path) -> None:
        try:
            rel = path.relative_to(self.root).as_posix()
        except ValueError:
            rel = str(path)
        files = self._provenance.setdefault("files", {})
        if rel not in files and path.is_file():
            files[rel] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}

    def provenance_snapshot(self) -> dict[str, Any]:
        self._require_cache()
        self._record(self.cache_dir / "metadata.json")
        for p in sorted(self.universe_dir.glob("universe_*.csv")):
            self._record(p)
        legacy_hash = self.root / "fixed_case_studies" / "stocks" / "data" / "data_sha256.json"
        if legacy_hash.is_file():
            self._record(legacy_hash)
        return json.loads(json.dumps(self._provenance))

    def _universe_path(self, origin: str) -> Path | None:
        origin_s = pd.Timestamp(origin).strftime("%Y-%m-%d")
        for base in (self.universe_dir, self.root / "fixed_case_studies" / "stocks" / "data" / "universe"):
            p = base / f"universe_{origin_s}.csv"
            if p.is_file():
                return p
        return None

    def _universe_for_origin(self, origin: str) -> list[str]:
        p = self._universe_path(origin)
        if p is None:
            raise FileNotFoundError(f"stocks universe file missing for origin {origin}")
        self._record(p)
        return sorted(pd.read_csv(p)["ticker"].astype(str).tolist())

    def eligible_units_for_origin(self, origin: str | pd.Timestamp) -> list[str]:
        self._require_cache()
        return self._universe_for_origin(str(origin))

    def _empty(self) -> pd.DataFrame:
        return pd.DataFrame({"ds": pd.Series(dtype="datetime64[ns]"), "y": pd.Series(dtype=float)})

    def _load_ticker(self, ticker: str) -> pd.DataFrame:
        if ticker in self._loaded_tickers:
            return self._targets_cache.get(ticker, self._empty())
        self._loaded_tickers.add(ticker)
        p = self.tickers_dir / f"{_safe_ticker_filename(ticker)}.csv"
        if not p.is_file():
            self._targets_cache[ticker] = self._empty()
            return self._targets_cache[ticker]
        self._record(p)
        try:
            df = pd.read_csv(p, usecols=["ds", "typical_price"])
        except Exception:
            self._targets_cache[ticker] = self._empty()
            return self._targets_cache[ticker]
        df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
        df["y"] = pd.to_numeric(df["typical_price"], errors="coerce")
        df = df.dropna(subset=["ds", "y"]).sort_values("ds").reset_index(drop=True)[["ds", "y"]]
        self._targets_cache[ticker] = df
        return df

    def load_training_targets(
        self,
        origin: str | pd.Timestamp,
        *,
        train_days: int = 91,
        units: Iterable[str] | None = None,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        self._require_cache()
        origin_ts = pd.Timestamp(origin)
        cutoff = origin_ts - pd.Timedelta(days=1)
        start = origin_ts - pd.Timedelta(days=int(train_days))
        universe = self._universe_for_origin(origin_ts.strftime("%Y-%m-%d"))
        if units is not None:
            wanted = list(dict.fromkeys(str(u) for u in units))
        else:
            wanted = universe
        targets: dict[str, pd.DataFrame] = {}
        sources: dict[str, str] = {}
        for code in wanted:
            frame = self._load_ticker(code)
            sub = frame[(frame["ds"] >= start) & (frame["ds"] <= cutoff)].copy().reset_index(drop=True)
            targets[code] = sub
            sources[code] = "cache:stocks"
        return targets, sources

    def load_full_daily_targets(
        self,
        *,
        units: Iterable[str] | None = None,
        max_date: str | pd.Timestamp | None = None,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        self._require_cache()
        if units is not None:
            wanted = sorted(dict.fromkeys(str(u) for u in units))
        else:
            wanted_set: set[str] = set()
            for origin in list(self.metadata.get("universe_origins") or []):
                wanted_set.update(self._universe_for_origin(str(origin)))
            wanted = sorted(wanted_set)
        targets: dict[str, pd.DataFrame] = {}
        sources: dict[str, str] = {}
        for code in wanted:
            frame = self._load_ticker(code)
            if max_date is not None:
                frame = frame[frame["ds"] <= pd.Timestamp(max_date)].reset_index(drop=True)
            targets[code] = frame
            sources[code] = "cache:stocks"
        return targets, sources

    load_full_targets = load_full_daily_targets

    def load_context(
        self,
        code: str,
        origin: str | pd.Timestamp,
        *,
        context_years: int | None = None,
    ) -> pd.DataFrame:
        self._require_cache()
        origin_ts = pd.Timestamp(origin)
        end = origin_ts - pd.Timedelta(days=1)
        days = int(self.metadata.get("context_window_days", 1460))
        start = end - pd.Timedelta(days=days - 1)
        key = end.strftime("%Y-%m-%d")
        if key not in self._context_cache:
            ctx = self._load_ticker("^GSPC")
            sub = ctx[(ctx["ds"] >= start) & (ctx["ds"] <= end)].copy().sort_values("ds").reset_index(drop=True)
            self._context_cache[key] = sub
        frame = self._context_cache[key].copy()
        assert frame.empty or pd.Timestamp(frame["ds"].max()) <= end
        if len(frame) < min_context_obs(self.spec):
            raise CommandError(f"context_n={len(frame)} (<{min_context_obs(self.spec)})")
        return frame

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
        others = sorted(str(c) for c in eligible_codes if str(c) != str(code))
        return others[0] if others else None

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
            out["y"] = out["y"].shift(126).bfill().ffill()
            return out
        start = origin - pd.Timedelta(days=int(self.metadata.get("context_window_days", 1460)) - 1)
        end = origin - pd.Timedelta(days=1)
        arm_min = 60
        if arm == "context_S":
            own = all_targets.get(code)
            if own is None:
                raise CommandError(f"no target series for temporal-self context {code}")
            own = own.copy(); own["ds"] = pd.to_datetime(own["ds"])
            sub = own[(own["ds"] >= start) & (own["ds"] <= end)].copy()
            if len(sub) < arm_min:
                raise CommandError(f"temporal-self context_n={len(sub)} (<{arm_min})")
            return sub[["ds", "y"]].reset_index(drop=True)
        if arm == "context_P":
            peer = self.peer_unit(code, eligible_codes)
            if peer is None:
                raise CommandError("no eligible peer unit")
            frame = all_targets.get(peer)
            if frame is None:
                raise CommandError(f"peer {peer} has no target series")
            frame = frame.copy(); frame["ds"] = pd.to_datetime(frame["ds"])
            sub = frame[(frame["ds"] >= start) & (frame["ds"] <= end)].copy()
            if len(sub) < arm_min:
                raise CommandError(f"peer context_n={len(sub)} (<{arm_min})")
            return sub[["ds", "y"]].reset_index(drop=True)
        if arm == "context_A":
            pieces = []
            for other in sorted(eligible_codes):
                frame = all_targets.get(other)
                if frame is None:
                    continue
                frame = frame.copy(); frame["ds"] = pd.to_datetime(frame["ds"])
                sub = frame[(frame["ds"] >= start) & (frame["ds"] <= end)]
                if not sub.empty:
                    # normalise each stock to its window mean so the aggregate is not dominated by price scale
                    vals = sub.set_index("ds")["y"].astype(float)
                    if float(vals.mean()) != 0:
                        vals = vals / float(vals.mean())
                    pieces.append(vals)
            if not pieces:
                raise CommandError("no aggregate context series available")
            agg = pd.concat(pieces, axis=1).mean(axis=1).dropna()
            if len(agg) < arm_min:
                raise CommandError(f"aggregate context_n={len(agg)} (<{arm_min})")
            return pd.DataFrame({"ds": agg.index, "y": agg.to_numpy(dtype=float)}).reset_index(drop=True)
        raise CommandError(f"unknown context arm {arm!r}")


__all__ = ["StocksAdapter"]
