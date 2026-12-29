#!/usr/bin/env python3
"""Entry point for the Vangja challenge loop CLI."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from looplib.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
