"""Offline, sha256-pinned copies of the datasets the JSS examples use.

The public loaders in :mod:`vangja.datasets` fetch their upstream CSV on every
call (``src/vangja/datasets/loaders.py``).  That makes a paper example and its
test depend on the network, which the T-027 brief forbids.  The committed files
under ``examples/jss/fixtures/`` are the exact ``(ds, y)`` frame each public loader
returns; ``DATA.json`` records the source URL, the loader function, the row
count and the sha256.  The functions below verify the sha256 and read the local
CSV, so every example run is offline and byte-deterministic.

The manuscript's printed block still calls the public loader -- that is the API
the paper documents.  ``README.md`` (this directory) and the examples' module
docstrings state the one-line substitution used for the committed script.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

# A paper example must not leave a bytecode cache in the repository.
sys.dont_write_bytecode = True

PKG = Path(__file__).resolve().parent
DATA = PKG / "fixtures"
SPEC = json.loads((PKG / "DATA.json").read_text(encoding="utf-8"))


def _load(name: str) -> pd.DataFrame:
    path = DATA / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing; the offline fixtures are committed under examples/jss/fixtures/"
        )
    expected = SPEC["files"][name]["sha256"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"{path}: sha256 {actual} != DATA.json {expected}")
    frame = pd.read_csv(path, parse_dates=["ds"])
    return frame[["ds", "y"]]


def load_air_passengers() -> pd.DataFrame:
    """Offline copy of ``vangja.datasets.load_air_passengers()`` (144 monthly rows)."""
    return _load("air_passengers.csv")


def load_citi_bike_sales() -> pd.DataFrame:
    """Offline copy of ``vangja.datasets.load_citi_bike_sales()`` (822 daily rows)."""
    return _load("citi_bike_sales.csv")


def load_nyc_temperature() -> pd.DataFrame:
    """Offline copy of ``vangja.datasets.load_nyc_temperature()`` (1887 daily rows)."""
    return _load("nyc_temperature_daily.csv")
