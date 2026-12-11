"""PROTOCOL §8 joint-vs-marginal covariance-transfer comparison (P0-17).

This package holds the **frozen design** and the two marginal twins of the
frozen transfer finalists.  It is deliberately outside
``fixed_case_studies/stocks/config.py`` and outside every selection matrix:
the frozen registry, ``CONFIRMATION_CONFIGS``, ``SELECTED_CONFIG`` and
``MAIN_MATRIX`` are unchanged, and adding or running this comparison arm is
not a configuration selection.

P0-17 (this package) is pipeline plus design only.  The 48 marginal-cell fits
are the P1-3 experiment and must be queued with its own experiment record.
"""

from fixed_case_studies.covariance_comparison.config import (
    JOINT_CONFIG_INDEX,
    JOINT_CONFIGS,
    MARGINAL_CONFIGS,
    MARGINAL_SUFFIX,
    expected_cells,
)

__all__ = [
    "JOINT_CONFIG_INDEX",
    "JOINT_CONFIGS",
    "MARGINAL_CONFIGS",
    "MARGINAL_SUFFIX",
    "expected_cells",
]
