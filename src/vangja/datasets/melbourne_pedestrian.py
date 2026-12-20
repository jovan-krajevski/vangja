"""Loader skeleton for Melbourne pedestrian counts.

The loop reads the compact normalized cache documented in
``vangja.datasets.generic_cache``; populate that cache from the public source
below before running the loop commands for this dataset.

Source: City of Melbourne pedestrian counts (Monash Zenodo 4656626) + NASA POWER Melbourne T2M
Shared context: True
"""
from __future__ import annotations

from .generic_cache import load_context as _load_context
from .generic_cache import load_contexts, load_targets, load_training_targets as _load_training_targets

SLUG = "melbourne_pedestrian"
TITLE = "Melbourne pedestrian counts"
SOURCE_HINT = "City of Melbourne pedestrian counts (Monash Zenodo 4656626) + NASA POWER Melbourne T2M"
SHARED_CONTEXT = True


def load_training_targets(origin, *, train_days: int = 91, units=None, cache_dir=None):
    return _load_training_targets(SLUG, origin, train_days=train_days, units=units, cache_dir=cache_dir)


def load_context(code, origin, *, cache_dir=None):
    return _load_context(SLUG, code, origin, shared=SHARED_CONTEXT, cache_dir=cache_dir)


__all__ = ["SLUG", "TITLE", "SOURCE_HINT", "SHARED_CONTEXT", "load_targets", "load_contexts", "load_training_targets", "load_context"]
