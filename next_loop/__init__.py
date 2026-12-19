"""Lightweight autonomous multi-dataset benchmark loop for Vangja.

The package implements the operating contract in ``NEW_LOOP.MD``: a durable
task queue, suitability gate, derived status for the pi status bar, and a
headless driver that runs one fresh pi worker per task with no human gates.
"""

__all__ = ["common", "tasks", "status", "gate", "run_loop"]
