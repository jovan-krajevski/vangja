"""Loader skeleton for Eurostat weekly mortality.

The loop reads the compact normalized cache documented in
``vangja.datasets.generic_cache``; populate that cache from the public source
below before running the loop commands for this dataset.

Source: Eurostat demo_r_mwk3_t + deterministic peer-region pairing
Shared context: False
"""

from __future__ import annotations

from .generic_cache import load_context as _load_context
from .generic_cache import load_contexts, load_targets
from .generic_cache import load_training_targets as _load_training_targets

SLUG = "eurostat_mortality"
TITLE = "Eurostat weekly mortality"
SOURCE_HINT = "Eurostat demo_r_mwk3_t + deterministic peer-region pairing"
SHARED_CONTEXT = False


def load_training_targets(origin, *, train_days: int = 91, units=None, cache_dir=None):
    return _load_training_targets(
        SLUG, origin, train_days=train_days, units=units, cache_dir=cache_dir
    )


def load_context(code, origin, *, cache_dir=None):
    return _load_context(SLUG, code, origin, shared=SHARED_CONTEXT, cache_dir=cache_dir)


__all__ = [
    "SHARED_CONTEXT",
    "SLUG",
    "SOURCE_HINT",
    "TITLE",
    "load_context",
    "load_contexts",
    "load_targets",
    "load_training_targets",
]
