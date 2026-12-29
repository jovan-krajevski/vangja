#!/usr/bin/env python3
"""Probe wrapper for components/linear-trend-partial-parametric-delta-prior."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve()
CHALLENGE = HERE.parents[3]
if str(CHALLENGE) not in sys.path:
    sys.path.insert(0, str(CHALLENGE))
from looplib.probe_cases import main

if __name__ == "__main__":
    raise SystemExit(main("components/linear-trend-partial-parametric-delta-prior"))
