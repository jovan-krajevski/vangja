"""OPSD country-load + NASA POWER capital-temperature adapter.

Training-only methods never read rows dated at/after the origin.  The full
loader used by ``/run`` reads the scored test windows only after design
approval.  Raw downloads go into gitignored ``next_loop/cache/opsd_load/``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetSpec:
    """Minimal dataset metadata required by :class:`OPSDAdapter`."""

    dataset_id: str
    slug: str


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON via a temp file in the same directory and atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _peer_country(code: str, eligible_codes: Iterable[str]) -> str | None:
    """Return the geographically nearest eligible country capital."""
    others = sorted(c for c in eligible_codes if c != code)
    if not others:
        return None
    if code in CAPS:
        _, lat, lon = CAPS[code]
        best = None
        best_d = float("inf")
        for other in others:
            if other not in CAPS:
                continue
            _, lat2, lon2 = CAPS[other]
            d = math.hypot(
                (lat - lat2) * 111.0,
                (lon - lon2) * 111.0 * math.cos(math.radians((lat + lat2) / 2)),
            )
            if d < best_d:
                best, best_d = other, d
        if best is not None:
            return best
    return others[0]


OPSD_URL = (
    "https://data.open-power-system-data.org/time_series/2019-06-05/"
    "time_series_60min_singleindex.csv"
)
OPSD_LICENCE = "CC BY 4.0; DOI 10.25832/time_series/2019-06-05"
NASA_DAILY_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

CAPS: dict[str, tuple[str, float, float]] = {
    "AL": ("Tirana", 41.3275, 19.8187),
    "AT": ("Vienna", 48.2082, 16.3738),
    "BA": ("Sarajevo", 43.8563, 18.4131),
    "BE": ("Brussels", 50.8503, 4.3517),
    "BG": ("Sofia", 42.6977, 23.3219),
    "CH": ("Bern", 46.948, 7.4474),
    "CS": ("Belgrade", 44.7866, 20.4489),
    "CY": ("Nicosia", 35.1856, 33.3823),
    "CZ": ("Prague", 50.0755, 14.4378),
    "DE": ("Berlin", 52.52, 13.405),
    "DK": ("Copenhagen", 55.6761, 12.5683),
    "EE": ("Tallinn", 59.437, 24.7536),
    "ES": ("Madrid", 40.4168, -3.7038),
    "FI": ("Helsinki", 60.1699, 24.9384),
    "FR": ("Paris", 48.8566, 2.3522),
    "GB": ("London", 51.5074, -0.1278),
    "GR": ("Athens", 37.9838, 23.7275),
    "HR": ("Zagreb", 45.815, 15.9819),
    "HU": ("Budapest", 47.4979, 19.0402),
    "IE": ("Dublin", 53.3498, -6.2603),
    "IS": ("Reykjavik", 64.1466, -21.9426),
    "IT": ("Rome", 41.9028, 12.4964),
    "LT": ("Vilnius", 54.6872, 25.2797),
    "LU": ("Luxembourg", 49.6116, 6.1319),
    "LV": ("Riga", 56.9496, 24.1052),
    "ME": ("Podgorica", 42.4304, 19.2594),
    "MK": ("Skopje", 41.9981, 21.4254),
    "NL": ("Amsterdam", 52.3676, 4.9041),
    "NO": ("Oslo", 59.9139, 10.7522),
    "PL": ("Warsaw", 52.2297, 21.0122),
    "PT": ("Lisbon", 38.7227, -9.1393),
    "RO": ("Bucharest", 44.4268, 26.1025),
    "RS": ("Belgrade", 44.7866, 20.4489),
    "SE": ("Stockholm", 59.3293, 18.0686),
    "SI": ("Ljubljana", 46.0569, 14.5058),
    "SK": ("Bratislava", 48.1482, 17.1067),
    "TR": ("Ankara", 39.9334, 32.8597),
    "UA": ("Kyiv", 50.4501, 30.5234),
}
MIN_VALID_HOURS_PER_DAY = 18
TRAIN_DAYS_DEFAULT = 91
MIN_TRAIN_DAYS_DEFAULT = 73


class OPSDAdapter:
    implemented = True
    shared_context = False
    transform = "none"

    def __init__(self, root: Path, spec: DatasetSpec):
        self.root = Path(root)
        self.spec = spec
        self.cache_dir = self.root / "next_loop" / "cache" / "opsd_load"
        self.nasa_dir = self.cache_dir / "nasa"
        self.csv_path = self.cache_dir / "time_series_60min_singleindex.csv"
        self.provenance_path = self.cache_dir / "provenance.json"
        self._column_cache: dict[str, tuple[str, str]] | None = None
        self._nasa_cache: dict[tuple[str, str, str], pd.DataFrame] = {}
        self._provenance: dict[str, Any] = read_json(self.provenance_path) or {
            "dataset_id": self.spec.dataset_id,
            "slug": self.spec.slug,
            "sources": {},
            "files": {},
        }
        if not isinstance(self._provenance, dict):
            self._provenance = {
                "dataset_id": self.spec.dataset_id,
                "slug": self.spec.slug,
                "sources": {},
                "files": {},
            }

    # ------------------------------------------------------------------
    # Cache / provenance helpers
    # ------------------------------------------------------------------
    def _record_file(self, path: Path, source: str, licence: str) -> None:
        try:
            rel = path.relative_to(self.root).as_posix()
        except ValueError:
            rel = str(path)
        files = self._provenance.setdefault("files", {})
        existing = files.get(rel)
        if not isinstance(existing, dict):
            existing = None
        stat = path.stat()
        current_sha = sha256_file(path)
        if (
            existing is None
            or existing.get("bytes") != stat.st_size
            or existing.get("mtime_ns") != stat.st_mtime_ns
            or existing.get("sha256") != current_sha
        ):
            files[rel] = {
                "source": source,
                "licence": licence,
                "retrieved_at": utc_now(),
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": current_sha,
            }
        else:
            files[rel].update(
                {
                    "source": source,
                    "licence": licence,
                    "bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "sha256": current_sha,
                }
            )
        write_json_atomic(self.provenance_path, self._provenance)

    def _download(self, url: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "vangja-next-loop/1.0 (research data fetch)"},
        )
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            with (
                urllib.request.urlopen(request, timeout=180) as response,
                tmp.open("wb") as out,
            ):
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def ensure_opsd_csv(self) -> Path:
        override = os.environ.get("NEXT_LOOP_OPSD_CSV")
        if override:
            path = Path(override).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"NEXT_LOOP_OPSD_CSV does not exist: {path}")
            self.csv_path = path
            self._record_file(path, OPSD_URL, OPSD_LICENCE)
            return path
        if not self.csv_path.is_file():
            self._download(OPSD_URL, self.csv_path)
        self._record_file(self.csv_path, OPSD_URL, OPSD_LICENCE)
        return self.csv_path

    def ensure_nasa_csv(
        self, code: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> Path:
        if code not in CAPS:
            raise KeyError(
                f"unknown OPSD country code {code!r}; no capital coordinates"
            )
        self.nasa_dir.mkdir(parents=True, exist_ok=True)
        target = self.nasa_dir / f"{code}_{start:%Y%m%d}_{end:%Y%m%d}.csv"
        if target.is_file():
            self._record_file(
                target, NASA_DAILY_URL, "NASA POWER public data (attribute)"
            )
            return target
        city, lat, lon = CAPS[code]
        query = urllib.parse.urlencode(
            {
                "parameters": "T2M",
                "community": "RE",
                "longitude": lon,
                "latitude": lat,
                "start": start.strftime("%Y%m%d"),
                "end": end.strftime("%Y%m%d"),
                "format": "CSV",
            }
        )
        self._download(f"{NASA_DAILY_URL}?{query}", target)
        self._record_file(
            target,
            f"{NASA_DAILY_URL} ({city}, lat={lat}, lon={lon})",
            "NASA POWER public data (attribute)",
        )
        return target

    # ------------------------------------------------------------------
    # Target (OPSD) loading
    # ------------------------------------------------------------------
    def select_columns(self) -> dict[str, tuple[str, str]]:
        if self._column_cache is not None:
            return self._column_cache
        csv_path = self.ensure_opsd_csv()
        header = pd.read_csv(csv_path, nrows=1)
        codes: list[str] = []
        for col in header.columns:
            m = re.match(r"^(GB_GBN|[A-Z]{2})_load_actual_", str(col))
            if m:
                code = "GB" if m.group(1) == "GB_GBN" else m.group(1)
                if code in CAPS and code not in codes:
                    codes.append(code)
        selected: dict[str, tuple[str, str]] = {}
        for code in codes:
            prefix = "GB_GBN" if code == "GB" else code
            for suffix in ("transparency", "power_statistics"):
                col = f"{prefix}_load_actual_entsoe_{suffix}"
                if col in header.columns:
                    selected[code] = (col, suffix)
                    break
        self._column_cache = selected
        return selected

    @staticmethod
    def _local_date_series(values: pd.Series) -> pd.Series:
        return pd.to_datetime(values.astype(str).str[:10], errors="coerce")

    @staticmethod
    def _aggregate_day_frame(raw: pd.DataFrame, col: str) -> pd.DataFrame:
        y = pd.to_numeric(raw[col], errors="coerce")
        grouped = (
            pd.DataFrame({"ds": raw["local_date"], "y": y})
            .dropna(subset=["ds"])
            .groupby("ds")["y"]
            .agg(n="count", y="mean")
        )
        grouped = grouped.loc[grouped["n"] >= MIN_VALID_HOURS_PER_DAY, ["y"]]
        return grouped.reset_index().sort_values("ds").reset_index(drop=True)

    def load_training_targets(
        self,
        origin: str | pd.Timestamp,
        *,
        train_days: int = TRAIN_DAYS_DEFAULT,
        units: Iterable[str] | None = None,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        """Load only target rows strictly before ``origin`` (no test truth)."""
        origin_ts = pd.Timestamp(origin)
        cutoff = origin_ts - pd.Timedelta(days=1)
        start = origin_ts - pd.Timedelta(days=int(train_days))
        selected = self.select_columns()
        want = list(selected) if units is None else [u for u in units if u in selected]
        if not want:
            return {}, {}
        usecols = ["cet_cest_timestamp"] + sorted({selected[c][0] for c in want})
        csv_path = self.ensure_opsd_csv()
        # Strict training-only guard: first pass reads ONLY the timestamp
        # column to find the contiguous prefix of rows on/before cutoff, then
        # the second pass reads target y with nrows=prefix_count.  Future test
        # target values are never parsed into memory at all.
        cutoff_str = cutoff.strftime("%Y-%m-%d")
        prefix_rows = 0
        for ts_chunk in pd.read_csv(
            csv_path,
            usecols=["cet_cest_timestamp"],
            low_memory=False,
            chunksize=200_000,
        ):
            date_str = ts_chunk["cet_cest_timestamp"].astype(str).str[:10]
            allowed = (date_str <= cutoff_str).to_numpy()
            if allowed.all():
                prefix_rows += len(ts_chunk)
                continue
            # OPSD is chronological; take the leading allowed rows in this
            # chunk, then stop.  If future rows are interspersed (unexpected),
            # fail loudly rather than silently using a partial prefix.
            first_disallowed = int(np.argmin(allowed))
            if allowed[first_disallowed:].any():
                # There are allowed rows after a disallowed row: rows are not
                # contiguous.  Fall back to fail-closed behaviour for safety.
                raise ValueError(
                    "OPSD timestamps are not sorted in a contiguous prefix up to "
                    f"the training cutoff {cutoff_str}; refusing a leaky partial read"
                )
            prefix_rows += first_disallowed
            break
        if prefix_rows == 0:
            return {}, {c: selected[c][1] for c in want}
        raw = pd.read_csv(
            csv_path,
            usecols=usecols,
            low_memory=False,
            nrows=int(prefix_rows),
        )
        raw["local_date"] = self._local_date_series(raw["cet_cest_timestamp"])
        if len(raw):
            assert pd.Timestamp(raw["local_date"].max()) <= cutoff
        raw = raw.loc[
            (raw["local_date"] >= start) & (raw["local_date"] <= cutoff)
        ].copy()
        targets: dict[str, pd.DataFrame] = {}
        sources: dict[str, str] = {}
        for code in want:
            col, suffix = selected[code]
            frame = self._aggregate_day_frame(raw, col)
            assert frame["ds"].empty or pd.Timestamp(frame["ds"].max()) <= cutoff
            targets[code] = frame
            sources[code] = suffix
        return targets, sources

    def load_full_daily_targets(
        self,
        *,
        units: Iterable[str] | None = None,
        max_date: str | pd.Timestamp | None = None,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        """Load complete chronological daily target panels (``/run`` only)."""
        selected = self.select_columns()
        want = list(selected) if units is None else [u for u in units if u in selected]
        if not want:
            return {}, {}
        usecols = ["cet_cest_timestamp"] + sorted({selected[c][0] for c in want})
        csv_path = self.ensure_opsd_csv()
        raw = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
        raw["local_date"] = self._local_date_series(raw["cet_cest_timestamp"])
        if max_date is not None:
            raw = raw.loc[raw["local_date"] <= pd.Timestamp(max_date)].copy()
        targets: dict[str, pd.DataFrame] = {}
        sources: dict[str, str] = {}
        for code in want:
            col, suffix = selected[code]
            targets[code] = self._aggregate_day_frame(raw, col)
            sources[code] = suffix
        return targets, sources

    # ------------------------------------------------------------------
    # Context (NASA POWER) loading
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_nasa_csv(
        path: Path, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        df = pd.read_csv(path, skiprows=9)
        df.columns = [str(c).strip() for c in df.columns]
        required = {"YEAR", "MO", "DY", "T2M"}
        if not required.issubset(df.columns):
            raise ValueError(
                f"unexpected NASA POWER CSV header in {path}: {list(df.columns)}"
            )
        df["ds"] = pd.to_datetime(
            {"year": df["YEAR"], "month": df["MO"], "day": df["DY"]},
            errors="coerce",
        )
        df["y"] = pd.to_numeric(df["T2M"], errors="coerce")
        df.loc[df["y"] <= -900, "y"] = np.nan
        df = df.loc[(df["ds"] >= start) & (df["ds"] <= end), ["ds", "y"]].dropna()
        return df.sort_values("ds").reset_index(drop=True)

    def load_context(
        self,
        code: str,
        origin: str | pd.Timestamp,
        *,
        context_years: int = 5,
    ) -> pd.DataFrame:
        origin_ts = pd.Timestamp(origin)
        end = origin_ts - pd.Timedelta(days=1)
        start = origin_ts - pd.DateOffset(years=int(context_years))
        key = (code, start.strftime("%Y%m%d"), end.strftime("%Y%m%d"))
        if key not in self._nasa_cache:
            path = self.ensure_nasa_csv(code, start, end)
            self._nasa_cache[key] = self._parse_nasa_csv(path, start, end)
        frame = self._nasa_cache[key].copy()
        assert frame.empty or pd.Timestamp(frame["ds"].max()) <= end
        return frame

    # ------------------------------------------------------------------
    # Screening / origins helpers
    # ------------------------------------------------------------------
    def unit_eligibility(
        self,
        targets: dict[str, pd.DataFrame],
        *,
        min_train_days: int = MIN_TRAIN_DAYS_DEFAULT,
    ) -> tuple[list[str], dict[str, str]]:
        eligible: list[str] = []
        excluded: dict[str, str] = {}
        for code in sorted(targets):
            n = len(targets[code])
            if n >= min_train_days:
                eligible.append(code)
            else:
                excluded[code] = f"n_train={n} (<{min_train_days})"
        return eligible, excluded

    def context_arm_frame(
        self,
        arm: str,
        code: str,
        origin: pd.Timestamp,
        ctx_frame: pd.DataFrame,
        all_targets: dict[str, pd.DataFrame],
        eligible_codes,
    ) -> pd.DataFrame:
        origin = pd.Timestamp(origin)
        if arm == "context_X":
            return ctx_frame.copy()
        if arm == "context_N":
            out = ctx_frame.copy()
            out["y"] = out["y"].shift(182).bfill().ffill()
            return out
        start = origin - pd.DateOffset(years=5)
        end = origin - pd.Timedelta(days=1)
        if arm == "context_S":
            own = all_targets[code].copy()
            own["ds"] = pd.to_datetime(own["ds"])
            own = (
                own[(own["ds"] >= start) & (own["ds"] <= end)]
                .copy()
                .reset_index(drop=True)
            )
            if len(own) < 730:
                raise ValueError(f"temporal-self context_n={len(own)} (<730)")
            return own[["ds", "y"]]
        if arm == "context_P":
            peer = _peer_country(code, sorted(eligible_codes))
            if peer is None:
                raise ValueError("no eligible peer country")
            peer_df = all_targets[peer].copy()
            peer_df["ds"] = pd.to_datetime(peer_df["ds"])
            out = (
                peer_df[(peer_df["ds"] >= start) & (peer_df["ds"] <= end)]
                .dropna()
                .reset_index(drop=True)
            )
            if len(out) < 730:
                raise ValueError(f"peer {peer} context_n={len(out)} (<730)")
            return out[["ds", "y"]]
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
                raise ValueError("no aggregate context series available")
            agg = pd.concat(pieces, axis=1).mean(axis=1).dropna()
            out = pd.DataFrame(
                {"ds": agg.index, "y": agg.to_numpy(dtype=float)}
            ).reset_index(drop=True)
            if len(out) < 730:
                raise ValueError(f"aggregate context_n={len(out)} (<730)")
            return out
        raise ValueError(f"unknown context arm {arm!r}")

    def provenance_snapshot(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._provenance))
