"""Dataset data adapters for the human-driven loop.

Only the OPSD adapter is implemented in this initial new-loop implementation;
other dataset commands that need data raise a clear error until their loader
and study adapter are added.  Explanation/list/approval commands work for all
eight queues because they only read design/protocol metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..registry import DatasetSpec


class AdapterNotImplementedError(RuntimeError):
    """Raised when a dataset command needs an adapter not implemented yet."""


@dataclass
class AdapterResult:
    """Small container for training-only data and provenance."""

    targets: dict[str, Any]
    contexts: dict[str, Any]
    metadata: dict[str, Any]


def get_adapter(root: Path, spec: DatasetSpec):
    if spec.adapter == "opsd":
        from .opsd import OPSDAdapter

        return OPSDAdapter(root, spec)
    if spec.adapter == "stocks":
        from .stocks import StocksAdapter

        return StocksAdapter(root, spec)
    if spec.adapter in {
        "smart_home",
        "melbourne_pedestrian",
        "epa_ozone",
        "eurostat_mortality",
        "monash_solar",
        "buildingsbench",
        "bike_share",
        "camels_streamflow",
    }:
        from .generic import CachedDatasetAdapter

        return CachedDatasetAdapter(root, spec)
    from .unavailable import UnavailableAdapter

    return UnavailableAdapter(root, spec)


__all__ = ["AdapterNotImplementedError", "AdapterResult", "get_adapter"]
