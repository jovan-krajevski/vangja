"""Synthetic mechanism study for transfer learning (B-08 / T-016).

The package is deliberately independent of the real-data studies: it imports
no loader, reads no cached dataset and does not touch the stocks, smart-home
or confirmation packages.  The frozen design lives in ``protocol.json`` and
its sha256 in ``PROTOCOL.sha256``; both are verified before any fit.
"""

from __future__ import annotations

__all__ = ["generate", "runner", "report"]
