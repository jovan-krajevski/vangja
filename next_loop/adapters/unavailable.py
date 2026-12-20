"""Explicit placeholder for dataset-specific adapters not implemented yet."""

from __future__ import annotations

from pathlib import Path

from ..registry import DatasetSpec


class UnavailableAdapter:
    implemented = False

    def __init__(self, root: Path, spec: DatasetSpec):
        self.root = Path(root)
        self.spec = spec

    def _unavailable(self):
        raise NotImplementedError(
            f"the data/fitting adapter for {self.spec.dataset_id} "
            f"({self.spec.slug}) is not implemented in this checkout yet. "
            "Explanation, list and design approval commands work for this "
            "dataset; implement its loader/study adapter before running "
            f"/loop/dataset/{self.spec.dataset_id}/train_eval, "
            "/bayesian_workflow, /run, /methodology or /paper."
        )

    def __getattr__(self, name):
        return self._unavailable
