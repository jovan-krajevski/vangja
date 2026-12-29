"""Tests for the OPSD load adapter fixes (offline, no downloads)."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import pandas as pd
import pytest

from vangja.datasets.opsd_load import (
    DatasetSpec,
    OPSDAdapter,
    _peer_country,
)


def _adapter(tmp_path: Path) -> OPSDAdapter:
    return OPSDAdapter(
        tmp_path,
        DatasetSpec(dataset_id="A2_opsd", slug="opsd_load"),
    )


def test_module_imports_cleanly():
    module = importlib.import_module("vangja.datasets.opsd_load")
    assert hasattr(module, "OPSDAdapter")
    assert hasattr(module, "DatasetSpec")


def test_record_file_refreshes_sha_and_size(tmp_path: Path):
    adapter = _adapter(tmp_path)
    path = tmp_path / "data" / "sample.bin"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"a,b\n1,2\n")
    adapter._record_file(path, "source", "licence")

    rel = path.relative_to(tmp_path).as_posix()
    entry = adapter.provenance_snapshot()["files"][rel]
    assert entry["bytes"] == path.stat().st_size
    assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "mtime_ns" in entry
    initial_sha = entry["sha256"]

    # Changed size: bytes and sha must both refresh.
    path.write_bytes(b"a,b\n1,2\n3,4\n")
    adapter._record_file(path, "source", "licence")
    entry = adapter.provenance_snapshot()["files"][rel]
    assert entry["bytes"] == len(b"a,b\n1,2\n3,4\n")
    assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert entry["sha256"] != initial_sha

    # Same size, different content: sha must still match current content.
    before_sha = entry["sha256"]
    path.write_bytes(b"a,b\n1,2\n3,5\n")
    assert path.stat().st_size == len(b"a,b\n1,2\n3,4\n")
    adapter._record_file(path, "source", "licence")
    entry = adapter.provenance_snapshot()["files"][rel]
    assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert entry["sha256"] != before_sha

    # Provenance is persisted and matches the in-memory snapshot.
    persisted = json.loads(adapter.provenance_path.read_text(encoding="utf-8"))
    assert persisted["files"][rel]["sha256"] == entry["sha256"]


def test_peer_country_nearest_and_fallback():
    assert _peer_country("DE", ["DE", "AT"]) == "AT"
    assert _peer_country("DE", ["DE"]) is None
    assert _peer_country("XX", ["YY", "ZZ"]) == "YY"


def test_context_arm_peer_uses_nearest_eligible_country(tmp_path: Path):
    adapter = _adapter(tmp_path)
    dates = pd.date_range("2017-01-01", "2018-12-31", freq="D")
    targets = {
        "DE": pd.DataFrame({"ds": dates, "y": 0.0}),
        "AT": pd.DataFrame({"ds": dates, "y": 1.0}),
    }
    origin = pd.Timestamp("2019-01-01")
    ctx = pd.DataFrame({"ds": dates, "y": 10.0})

    out = adapter.context_arm_frame(
        "context_P", "DE", origin, ctx, targets, ["DE", "AT"]
    )
    assert len(out) >= 730
    assert (out["y"] == 1.0).all()
    assert out["ds"].max() <= origin - pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="no eligible peer"):
        adapter.context_arm_frame("context_P", "DE", origin, ctx, targets, ["DE"])


def _write_opsd_csv(path: Path) -> None:
    rows = []
    for day in pd.date_range("2020-01-01", "2020-01-05", freq="D"):
        for hour in range(24):
            rows.append(
                {
                    "cet_cest_timestamp": f"{day:%Y-%m-%d}T{hour:02d}:00:00Z",
                    "DE_load_actual_entsoe_transparency": float(day.day * 100 + hour),
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_training_targets_never_include_future_rows(tmp_path: Path):
    adapter = _adapter(tmp_path)
    _write_opsd_csv(adapter.csv_path)

    targets, sources = adapter.load_training_targets(
        "2020-01-04", train_days=91, units=["DE"]
    )
    assert sources == {"DE": "transparency"}
    frame = targets["DE"]
    assert frame["ds"].tolist() == [
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2020-01-03"),
    ]
    assert pd.Timestamp(frame["ds"].max()) <= pd.Timestamp("2020-01-03")

    rel = adapter.csv_path.relative_to(tmp_path).as_posix()
    entry = adapter.provenance_snapshot()["files"][rel]
    assert entry["sha256"] == hashlib.sha256(adapter.csv_path.read_bytes()).hexdigest()


def test_load_context_with_mocked_nasa_csv(tmp_path: Path):
    adapter = _adapter(tmp_path)
    nasa_path = adapter.nasa_dir / "DE_20180101_20181231.csv"
    nasa_path.parent.mkdir(parents=True)
    lines = [f"preamble {i}" for i in range(9)] + [
        "YEAR,MO,DY,T2M",
        "2018,1,1,275.0",
        "2018,1,2,-999.0",
        "2018,12,31,280.0",
        "2019,1,1,290.0",
    ]
    nasa_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ctx = adapter.load_context("DE", "2019-01-01", context_years=1)
    assert ctx["ds"].tolist() == [
        pd.Timestamp("2018-01-01"),
        pd.Timestamp("2018-12-31"),
    ]
    assert ctx["y"].tolist() == [275.0, 280.0]

    rel = nasa_path.relative_to(tmp_path).as_posix()
    entry = adapter.provenance_snapshot()["files"][rel]
    assert entry["sha256"] == hashlib.sha256(nasa_path.read_bytes()).hexdigest()

    with pytest.raises(KeyError):
        adapter.ensure_nasa_csv(
            "ZZ", pd.Timestamp("2018-01-01"), pd.Timestamp("2018-12-31")
        )
