"""Backward-compatible import shim.

The OPSD loader now lives in the package dataset module
``src/vangja/datasets/opsd_load.py``; existing loop imports keep working.
"""

from vangja.datasets.opsd_load import (  # noqa: F401
    CAPS,
    MIN_TRAIN_DAYS_DEFAULT,
    NASA_DAILY_URL,
    OPSD_LICENCE,
    OPSD_URL,
    OPSDAdapter,
    TRAIN_DAYS_DEFAULT,
)

__all__ = [
    "CAPS",
    "MIN_TRAIN_DAYS_DEFAULT",
    "NASA_DAILY_URL",
    "OPSD_LICENCE",
    "OPSD_URL",
    "OPSDAdapter",
    "TRAIN_DAYS_DEFAULT",
]
