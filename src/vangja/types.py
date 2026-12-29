"""Type definitions for vangja time series models.

This module provides type aliases and TypedDicts used throughout the vangja
package for type hints and documentation.

Type Aliases
------------
Scaler : Literal["maxabs", "minmax"]
    Methods for scaling the target variable y.
ScaleMode : Literal["individual", "complete"]
    Whether to scale each series separately or all together.
Method : Literal[...]
    Bayesian inference methods for model fitting.
NutsSampler : Literal[...]
    Backend samplers for NUTS inference.
FreqStr : Literal[...]
    Frequency strings for date ranges.
TuneMethod : Literal["parametric", "prior_from_idata"]
    Transfer learning methods.
PoolType : Literal["partial", "complete", "individual"]
    Pooling types for multi-series modeling.

TypedDicts
----------
YScaleParams
    Parameters for y (target) scaling.
TScaleParams
    Parameters for t (time) scaling.
"""

from datetime import datetime
from typing import Literal, TypedDict

import pandas as pd

Scaler = Literal["maxabs", "minmax"]
"""Scaling method for the target variable y.

- "maxabs": Scale by absolute maximum. y_scaled = y / max(abs(y))
- "minmax": Scale to [0, 1]. y_scaled = (y - min(y)) / (max(y) - min(y))
"""

ScaleMode = Literal["individual", "complete"]
"""Scale mode for multi-series data.

- "individual": Scale each series independently.
- "complete": Scale all series together using global min/max.
"""


class YScaleParams(TypedDict):
    """Parameters for scaling the target variable y.

    Attributes
    ----------
    scaler : Scaler
        The scaling method used ("maxabs" or "minmax").
    y_min : float
        The minimum value of y before scaling (0 for maxabs).
    y_max : float
        The maximum value of y (or max(abs(y)) for maxabs) before scaling.
    """

    scaler: Scaler
    y_min: float
    y_max: float


class TScaleParams(TypedDict):
    """Parameters for scaling the time variable t.

    The time variable is always scaled to [0, 1] using minmax scaling.

    Attributes
    ----------
    ds_min : datetime | pd.Timestamp
        The minimum datetime value in the dataset.
    ds_max : datetime | pd.Timestamp
        The maximum datetime value in the dataset.
    """

    ds_min: datetime | pd.Timestamp
    ds_max: datetime | pd.Timestamp


Method = Literal[
    "mapx",
    "map",
    "fullrank_advi",
    "advi",
    "svgd",
    "asvgd",
    "nuts",
    "metropolis",
    "demetropolisz",
]
"""Bayesian inference methods.

Point estimates:
- "mapx": Maximum a posteriori using PyMC find_MAP with the JAX backend (recommended).
- "map": Maximum a posteriori using PyMC.

Variational inference:
- "advi": Automatic Differentiation Variational Inference.
- "fullrank_advi": Full-rank ADVI.
- "svgd": Stein Variational Gradient Descent.
- "asvgd": Amortized SVGD.

Markov Chain Monte Carlo:
- "nuts": No-U-Turn Sampler (recommended for full posterior).
- "metropolis": Metropolis-Hastings sampler.
- "demetropolisz": Differential Evolution Metropolis-Z.
"""

OptimizationMethod = Literal[
    "nelder-mead",
    "powell",
    "CG",
    "BFGS",
    "Newton-CG",
    "L-BFGS-B",
    "TNC",
    "COBYLA",
    "SLSQP",
    "trust-constr",
    "dogleg",
    "trust-ncg",
    "trust-exact",
    "trust-krylov",
]
"""Optimization methods for MAP inference.

- "nelder-mead": Simplex algorithm, does not use gradients.
- "powell": Conjugate direction method, does not use gradients.
- "CG": Conjugate Gradient, uses gradients.
- "BFGS": Broyden-Fletcher-Goldfarb-Shanno, uses gradients.
- "Newton-CG": Newton-Conjugate Gradient, uses gradients and Hessian-vector products.
- "L-BFGS-B": Limited-memory BFGS with bounds, uses gradients.
- "TNC": Truncated Newton Conjugate-Gradient, uses gradients and supports bounds.
- "COBYLA": Constrained Optimization BY Linear Approximation, does not use gradients.
- "SLSQP": Sequential Least Squares Programming, uses gradients and supports constraints.
- "trust-constr": Trust-region Constrained Algorithm, uses gradients and supports constraints.
- "dogleg": Trust-region Dogleg method, uses gradients and Hessian.
- "trust-ncg": Trust-region Newton Conjugate Gradient, uses gradients and Hessian-vector products.
- "trust-exact": Trust-region Exact method, uses gradients and Hessian.
- "trust-krylov": Trust-region Krylov method, uses gradients and Hessian-vector products.
"""

NutsSampler = Literal["pymc", "nutpie", "numpyro"]
"""Backend samplers for NUTS inference.

- "pymc": Default PyMC sampler.
- "nutpie": Fast Rust-based sampler.
- "numpyro": JAX-based sampler from NumPyro (the GPU-capable option).

``"blackjax"`` is deliberately not supported by vangja; use ``"nutpie"`` on
CPU or ``"numpyro"`` for a GPU run. See
``fixed_case_studies/DEVICE_BENCHMARK.md``.
"""

FreqStr = Literal[
    "D",
    "h",
    "min",
    "s",
    "ms",
    "us",
    "ns",
    "W",
    "ME",
    "YE",
    "QE",
    "MS",
    "YS",
    "QS",
    "B",
]
"""Pandas offset aliases accepted by Vangja forecast steps (pandas 3.x).

Common values:
- "D": calendar day
- "h": hour
- "min": minute
- "s", "ms", "us", "ns": second/millisecond/microsecond/nanosecond
- "W": week (anchored, default Sunday)
- "ME", "MS": month end / month start
- "YE", "YS": year end / year start
- "QE", "QS": quarter end / quarter start
- "B": business day
"""

TuneMethod = Literal["parametric", "prior_from_idata"]
"""Transfer learning methods.

- "parametric": Use posterior mean and std from idata to set new priors.
- "prior_from_idata": Use the posterior samples directly as priors via
  multivariate normal approximation.
"""

PoolType = Literal["partial", "complete", "individual"]
"""Pooling types for multi-series modeling.

- "complete": All series share the same parameters.
- "partial": Hierarchical pooling with shared hyperpriors.
- "individual": Each series has completely independent parameters.
"""
