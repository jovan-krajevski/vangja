"""Uniform Constant component for vangja time series models.

This module provides a constant term with a Uniform prior distribution
for use in time series forecasting models.
"""

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

from vangja.time_series import TimeSeriesModel
from vangja.types import PoolType, TuneMethod
from vangja.utils import get_group_definition


class UniformConstant(TimeSeriesModel):
    """A constant component with a Uniform prior distribution.

    This component adds a constant term to the model that is sampled from a
    Uniform distribution bounded by lower and upper limits. It's useful for
    modeling parameters that should be constrained to a specific range.

    Parameters
    ----------
    lower : float
        The lower bound of the Uniform prior for the constant parameter.
    upper : float
        The upper bound of the Uniform prior for the constant parameter.
    pool_type : PoolType, default="complete"
        Type of pooling performed when sampling. Options are:

        - "complete": All series share the same constant value.
        - "partial": Series have individual constants with shared hyperpriors.
        - "individual": Each series has a completely independent constant.
    tune_method : TuneMethod | None, default=None
        How the transfer learning is to be performed. Options are:

        - "parametric": Use posterior mean and std from idata to create a
          truncated Normal prior.
        - "prior_from_idata": Use the posterior samples directly as priors.
        - None: This component will not be tuned even if idata is provided.
    shrinkage_strength : float, default=1
        Shrinkage between groups for the hierarchical modeling. Higher values
        result in stronger shrinkage toward the shared mean.
    shared_anchor : float | None, default=None
        Optional fixed shared multiplier for ``pool_type="partial"``. When
        provided, the shared parameter is fixed to this nonzero reference
        (``c_shared`` becomes deterministic) while group deviations remain
        free to move, including across zero so different groups can learn
        different signed amplitudes. This breaks the scale/sign gauge between
        a free multiplier and a free Fourier shape in raw multiplicative
        compositions such as ``UniformConstant * FourierSeasonality``. Group
        offsets are mean-centered when there are multiple groups; with a
        single group centering is skipped so the sole group can still deviate
        from the anchor. The group-deviation scale keeps a floor of one tenth
        of the Uniform range so that large ``shrinkage_strength`` values do not
        collapse the signed group deviations back to the anchor. Cannot be
        combined with ``pool_type != "partial"`` or ``tune_method``.
    initial_value : float | None, default=None
        Optional override for the deterministic nonzero interior initial
        value of a free Uniform parameter. When omitted, the starting value is
        half of the farther-from-zero bound for intervals containing zero
        (e.g. ``0.5`` for ``[-1, 1]``), or the interval midpoint for intervals
        not containing zero. This avoids the zero-product saddle in
        multiplicative compositions. Ignored for transferred/deterministic
        branches where no free Uniform variable exists.

    Attributes
    ----------
    model_idx : int | None
        Index of this component in the model, set during definition.
    group : np.ndarray
        Array of group codes for each data point.
    n_groups : int
        Number of unique groups/series.
    groups_ : dict[int, str]
        Mapping from group codes to group names.

    Examples
    --------
    >>> from vangja import LinearTrend, UniformConstant
    >>> # Add a uniform constant multiplier
    >>> model = LinearTrend() * UniformConstant(lower=0.5, upper=1.5)
    >>> model.fit(data)
    >>> predictions = model.predict(horizon=30)

    >>> # Use partial pooling for multi-series data
    >>> model = LinearTrend() * UniformConstant(lower=0.8, upper=1.2,
    ...                                          pool_type="partial")
    """

    model_idx: int | None = None

    def __init__(
        self,
        lower: float,
        upper: float,
        pool_type: PoolType = "complete",
        tune_method: TuneMethod | None = None,
        shrinkage_strength: float = 1,
        shared_anchor: float | None = None,
        initial_value: float | None = None,
    ):
        """Initialize the UniformConstant component.

        Parameters
        ----------
        lower : float
            The lower bound of the Uniform prior for the constant parameter.
        upper : float
            The upper bound of the Uniform prior for the constant parameter.
        pool_type : PoolType, default="complete"
            Type of pooling performed when sampling.
        tune_method : TuneMethod | None, default=None
            How the transfer learning is to be performed.
        shrinkage_strength : float, default=1
            Shrinkage between groups for hierarchical modeling.
        shared_anchor : float | None, default=None
            Optional fixed shared multiplier for ``pool_type="partial"``.
            Must be a finite nonzero value within ``[lower, upper]``. It fixes
            the shared scale/orientation while leaving group deviations free
            and signed. Group-deviation scale is floored at one tenth of the
            Uniform range so extreme shrinkage cannot collapse the anchored
            deviations to zero. Cannot be combined with ``tune_method``.
        initial_value : float | None, default=None
            Optional deterministic nonzero interior starting value for free
            ``Uniform`` variables. Must lie within ``[lower, upper]``.
        """
        if (
            not np.isfinite(lower)
            or not np.isfinite(upper)
            or float(lower) >= float(upper)
        ):
            raise ValueError(
                f"UniformConstant requires finite lower < upper; got lower={lower!r}, upper={upper!r}"
            )
        if shared_anchor is not None:
            if pool_type != "partial":
                raise ValueError(
                    "shared_anchor is only supported with pool_type='partial'; "
                    "it fixes the shared reference of a hierarchical multiplier"
                )
            if tune_method is not None:
                raise ValueError(
                    "shared_anchor fixes the shared multiplier as a deterministic "
                    "reference and cannot be combined with tune_method; remove "
                    "tune_method or leave shared_anchor=None"
                )
            anchor = float(shared_anchor)
            if not np.isfinite(anchor) or abs(anchor) <= 1e-12:
                raise ValueError(
                    f"shared_anchor must be a finite nonzero reference; got {shared_anchor!r}"
                )
            if anchor < float(lower) or anchor > float(upper):
                raise ValueError(
                    f"shared_anchor={anchor!r} must lie within [lower, upper]="
                    f"[{lower!r}, {upper!r}]"
                )
            self.shared_anchor: float | None = anchor
        else:
            self.shared_anchor = None
        if initial_value is not None:
            init = float(initial_value)
            if not np.isfinite(init) or init < float(lower) or init > float(upper):
                raise ValueError(
                    f"initial_value={initial_value!r} must lie within [lower, upper]="
                    f"[{lower!r}, {upper!r}]"
                )
            self.initial_value: float | None = init
        else:
            self.initial_value = None
        self.lower = lower
        self.upper = upper
        self.pool_type = pool_type
        self.tune_method = tune_method
        self.shrinkage_strength = shrinkage_strength

    def _get_params_from_idata(self, idata: az.InferenceData) -> tuple[float, float]:
        """Extract parameters from posterior samples for transfer learning.

        Parameters
        ----------
        idata : az.InferenceData
            Sample from a posterior.

        Returns
        -------
        tuple[float, float]
            The mean and standard deviation derived from the posterior.
        """
        c_key = f"uc_{self.model_idx} - c"

        mu = float(idata["posterior"][c_key].to_numpy().mean())
        sd = float(idata["posterior"][c_key].to_numpy().std())

        return mu, sd

    def _complete_definition(
        self,
        model: pm.Model,
        data: pd.DataFrame,
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ) -> pt.TensorVariable:
        """Add UniformConstant parameters for complete pooling.

        Parameters
        ----------
        model : pm.Model
            The model to which the parameters are added.
        data : pd.DataFrame
            A pandas dataframe that must at least have columns ds (predictor),
            y (target) and series (name of time series).
        priors : dict[str, pt.TensorVariable] | None
            A dictionary of multivariate normal random variables approximating
            the posterior sample in idata.
        idata : az.InferenceData | None
            Sample from a posterior for transfer learning.

        Returns
        -------
        pt.TensorVariable
            The constant term to add to the model.
        """
        with model:
            c_key = f"uc_{self.model_idx} - c"

            if (
                idata is not None
                and self.tune_method == "parametric"
                and c_key in idata["posterior"]
            ):
                mu, sd = self._get_params_from_idata(idata)
                # Use truncated normal to stay within bounds
                c = pm.TruncatedNormal(
                    c_key, mu=mu, sigma=sd, lower=self.lower, upper=self.upper
                )
            elif (
                priors is not None
                and self.tune_method == "prior_from_idata"
                and f"prior_{c_key}" in priors
            ):
                # The source MVN approximation has unbounded support; clip
                # the mapped deterministic back to the declared bounds.
                c = pm.Deterministic(
                    c_key,
                    pm.math.clip(priors[f"prior_{c_key}"], self.lower, self.upper),
                )
            else:
                c = pm.Uniform(c_key, lower=self.lower, upper=self.upper)

            return c

    def _partial_definition(
        self,
        model: pm.Model,
        data: pd.DataFrame,
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ) -> pt.TensorVariable:
        """Add UniformConstant parameters for partial pooling.

        Parameters
        ----------
        model : pm.Model
            The model to which the parameters are added.
        data : pd.DataFrame
            A pandas dataframe that must at least have columns ds (predictor),
            y (target) and series (name of time series).
        priors : dict[str, pt.TensorVariable] | None
            A dictionary of multivariate normal random variables approximating
            the posterior sample in idata.
        idata : az.InferenceData | None
            Sample from a posterior for transfer learning.

        Returns
        -------
        pt.TensorVariable
            The constant terms indexed by group.
        """
        with model:
            c_key = f"uc_{self.model_idx} - c"
            source_sd = None

            if self.shared_anchor is not None:
                # Anchored hierarchical multiplier: the shared reference is
                # fixed (breaking the scale/sign gauge with a free Fourier
                # shape), while group deviations remain free and signed.
                c_shared = pm.Deterministic(
                    f"uc_{self.model_idx} - c_shared",
                    pt.as_tensor(float(self.shared_anchor)),
                )
            elif (
                idata is not None
                and self.tune_method == "parametric"
                and c_key in idata["posterior"]
            ):
                mu, sd = self._get_params_from_idata(idata)
                source_sd = sd
                c_shared = pm.TruncatedNormal(
                    f"uc_{self.model_idx} - c_shared",
                    mu=mu,
                    sigma=sd,
                    lower=self.lower,
                    upper=self.upper,
                )
            elif (
                priors is not None
                and self.tune_method == "prior_from_idata"
                and f"prior_{c_key}" in priors
            ):
                if idata is not None and c_key in idata["posterior"]:
                    _, source_sd = self._get_params_from_idata(idata)
                c_shared = pm.Deterministic(
                    f"uc_{self.model_idx} - c_shared",
                    pm.math.clip(priors[f"prior_{c_key}"], self.lower, self.upper),
                )
            else:
                c_shared = pm.Uniform(
                    f"uc_{self.model_idx} - c_shared",
                    lower=self.lower,
                    upper=self.upper,
                )

            # For partial pooling, use a hierarchical structure. Under transfer
            # the group scale follows the source posterior sd / shrinkage;
            # untuned fits fall back to the range heuristic. Anchored partial
            # pooling keeps a minimum tenth-of-range spread so very large
            # shrinkage cannot collapse the signed group deviations to the
            # deterministic anchor, preserving the anchor's signed-group role.
            range_size = self.upper - self.lower
            if source_sd is not None:
                c_sigma_scale = max(float(source_sd) / self.shrinkage_strength, 1e-6)
            elif self.shared_anchor is not None:
                c_sigma_scale = max(
                    (range_size / 4) / self.shrinkage_strength,
                    range_size / 10,
                )
            else:
                c_sigma_scale = max((range_size / 4) / self.shrinkage_strength, 1e-6)
            c_sigma = pm.HalfNormal(
                f"uc_{self.model_idx} - c_sigma",
                sigma=c_sigma_scale,
            )
            c_offset = pm.Normal(
                f"uc_{self.model_idx} - c_offset",
                mu=0,
                sigma=1,
                shape=self.n_groups,
            )
            if self.shared_anchor is not None and self.n_groups > 1:
                # Keep the shared reference genuinely fixed by centering group
                # deviations: the mean group multiplier stays at the anchor
                # while group deviations remain signed and can cross zero.
                # Without centering, all offsets can drift together and
                # approximately undo the anchor. With a single group centering
                # would force its deviation to zero, so skip it there and let
                # the sole group deviate from the anchor.
                c_offset = c_offset - pm.math.mean(c_offset)
            # Clip to bounds
            c_raw = c_shared + c_offset * c_sigma
            c = pm.Deterministic(
                c_key,
                pm.math.clip(c_raw, self.lower, self.upper),
            )

            return c[self.group]

    def _individual_definition(
        self,
        model: pm.Model,
        data: pd.DataFrame,
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ) -> pt.TensorVariable:
        """Add UniformConstant parameters for individual pooling.

        Parameters
        ----------
        model : pm.Model
            The model to which the parameters are added.
        data : pd.DataFrame
            A pandas dataframe that must at least have columns ds (predictor),
            y (target) and series (name of time series).
        priors : dict[str, pt.TensorVariable] | None
            A dictionary of multivariate normal random variables approximating
            the posterior sample in idata.
        idata : az.InferenceData | None
            Sample from a posterior for transfer learning.

        Returns
        -------
        pt.TensorVariable
            The constant terms indexed by group.
        """
        with model:
            c_key = f"uc_{self.model_idx} - c"

            if (
                idata is not None
                and self.tune_method == "parametric"
                and c_key in idata["posterior"]
            ):
                mu, sd = self._get_params_from_idata(idata)
                c = pm.TruncatedNormal(
                    c_key,
                    mu=mu,
                    sigma=sd,
                    lower=self.lower,
                    upper=self.upper,
                    shape=self.n_groups,
                )
            elif (
                idata is not None
                and priors is not None
                and self.tune_method == "prior_from_idata"
                and c_key in idata["posterior"]
            ):
                # Independent marginal Gaussian per group (audit S-002).
                mu, sd = self._get_params_from_idata(idata)
                c = pm.TruncatedNormal(
                    c_key,
                    mu=mu,
                    sigma=sd,
                    lower=self.lower,
                    upper=self.upper,
                    shape=self.n_groups,
                )
            else:
                c = pm.Uniform(
                    c_key,
                    lower=self.lower,
                    upper=self.upper,
                    shape=self.n_groups,
                )

            return c[self.group]

    def definition(
        self,
        model: pm.Model,
        data: pd.DataFrame,
        model_idxs: dict[str, int],
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ) -> pt.TensorVariable:
        """Add the UniformConstant parameters to the model.

        Parameters
        ----------
        model : pm.Model
            The model to which the parameters are added.
        data : pd.DataFrame
            A pandas dataframe that must at least have columns ds (predictor),
            y (target) and series (name of time series).
        model_idxs : dict[str, int]
            Count of the number of components from each type.
        priors : dict[str, pt.TensorVariable] | None
            A dictionary of multivariate normal random variables approximating
            the posterior sample in idata.
        idata : az.InferenceData | None
            Sample from a posterior. If it is not None, Vangja will use this to
            set the parameters' priors in the model.

        Returns
        -------
        pt.TensorVariable
            The constant term(s) to add to the model.
        """
        model_idxs["uc"] = model_idxs.get("uc", 0)
        self.model_idx = model_idxs["uc"]
        model_idxs["uc"] += 1

        self.group, self.n_groups, self.groups_ = get_group_definition(
            data, self.pool_type
        )

        with model:
            if self.pool_type == "complete":
                return self._complete_definition(model, data, priors, idata)
            elif self.pool_type == "partial":
                return self._partial_definition(model, data, priors, idata)
            elif self.pool_type == "individual":
                return self._individual_definition(model, data, priors, idata)

    def _interior_initial_value(self) -> float:
        """Deterministic nonzero interior start for a free Uniform parameter.

        Rule:
        - explicit ``initial_value`` if provided;
        - intervals containing zero: half of the boundary farther from zero
          (ties toward positive), e.g. ``[-1, 1] -> 0.5``, ``[-2, 1] -> -1``,
          ``[0.5, 1.5] -> 1.0``;
        - intervals not containing zero: the interval midpoint.
        """
        if self.initial_value is not None:
            return float(self.initial_value)
        lower = float(self.lower)
        upper = float(self.upper)
        if lower == upper:
            return lower
        if lower <= 0.0 <= upper:
            if upper > 0.0 and (lower == 0.0 or upper >= -lower):
                return 0.5 * upper
            if lower < 0.0:
                return 0.5 * lower
        return 0.5 * (lower + upper)

    def _get_initval(self, initvals: dict[str, float], model: pm.Model) -> dict:
        """Return deterministic nonzero starts for free Uniform parameters.

        Name-keyed entries are used so the override is unambiguous for
        ``pymc.find_MAP`` (which accepts variable names directly). The zero
        default for a symmetric Uniform such as ``[-1, 1]`` is a
        zero-gradient saddle when this component multiplies a zero-initialised
        Fourier component.
        """
        if self.pool_type == "partial" and self.shared_anchor is not None:
            # c_shared is deterministic; group offsets start at zero so each
            # group multiplier starts at the nonzero anchor.
            return {}
        var_name = (
            f"uc_{self.model_idx} - c_shared"
            if self.pool_type == "partial"
            else f"uc_{self.model_idx} - c"
        )
        var = model.named_vars.get(var_name)
        if var is None or var not in model.free_RVs:
            return {}
        if not isinstance(var.owner.op, pm.Uniform):
            # Transferred truncated-normal/deterministic branches keep their
            # own prior locations.
            return {}
        value = float(self._interior_initial_value())
        shape = tuple(
            int(dim) if dim is not None else int(self.n_groups)
            for dim in var.type.shape
        )
        if len(shape) == 0:
            payload: float | np.ndarray = value
        else:
            payload = np.full(shape, value, dtype=float)
        return {var_name: payload}

    def _predict_map(
        self, future: pd.DataFrame, map_approx: dict[str, np.ndarray]
    ) -> np.ndarray:
        """Perform MAP prediction for the constant component.

        Parameters
        ----------
        future : pd.DataFrame
            Pandas dataframe containing the timestamps for which inference
            should be performed.
        map_approx : dict[str, np.ndarray]
            The MAP posterior parameter estimate.

        Returns
        -------
        np.ndarray
            Array of shape (n_groups, n_timestamps) with constant values.
        """
        forecasts = []
        self._predict_columns = {}
        c_key = f"uc_{self.model_idx} - c"

        for group_code in self.groups_:
            c_value = np.asarray(map_approx[c_key], dtype=float)
            # find_MAP squeezes singleton dims: handle scalar/1-d arrays from
            # single-group partial or individual fits as well as per-group
            # vectors for multi-series panels.
            if self.pool_type != "complete":
                if c_value.ndim == 0:
                    c_value = float(c_value)
                elif c_value.size == 1:
                    c_value = float(c_value.reshape(-1)[0])
                else:
                    c_value = float(c_value.reshape(-1)[group_code])
            else:
                c_value = float(c_value.reshape(-1)[0])

            forecast = np.ones(len(future)) * c_value
            forecasts.append(forecast)
            self._predict_columns[f"uc_{self.model_idx}_{group_code}"] = forecast

        return np.vstack(forecasts)

    def _predict_mcmc(
        self, future: pd.DataFrame, trace: az.InferenceData
    ) -> np.ndarray:
        """Perform MCMC prediction for the constant component.

        Parameters
        ----------
        future : pd.DataFrame
            Pandas dataframe containing the timestamps for which inference
            should be performed.
        trace : az.InferenceData
            Samples from the posterior.

        Returns
        -------
        np.ndarray
            Array of shape (n_groups, n_timestamps) with constant values.
        """
        forecasts = []
        self._predict_columns = {}
        c_key = f"uc_{self.model_idx} - c"

        for group_code in self.groups_:
            c_samples = trace["posterior"][c_key].to_numpy()

            if self.pool_type != "complete":
                c_value = c_samples[:, :, group_code].mean()
            else:
                c_value = c_samples.mean()

            forecast = np.ones(len(future)) * c_value
            forecasts.append(forecast)
            self._predict_columns[f"uc_{self.model_idx}_{group_code}"] = forecast

        return np.vstack(forecasts)

    def _plot(
        self,
        plot_params: dict,
        future: pd.DataFrame,
        data: pd.DataFrame,
        scale_params: dict,
        y_true: pd.DataFrame | None = None,
        series: int | str = "",
    ) -> None:
        """Plot the constant component.

        Parameters
        ----------
        plot_params : dict
            Dictionary containing plotting parameters, including 'idx' for
            subplot indexing.
        future : pd.DataFrame
            Pandas dataframe containing the predictions.
        data : pd.DataFrame
            The training data.
        scale_params : dict
            Scaling parameters used for the data.
        y_true : pd.DataFrame | None, default=None
            A pandas dataframe containing the true values for comparison.
        series : int | str, default=""
            The series identifier for multi-series plots.
        """
        plot_params["idx"] += 1
        plt.subplot(100, 1, plot_params["idx"])
        plt.title(f"UniformConstant({self.model_idx}, l={self.lower}, u={self.upper})")

        # Handle series parameter - convert group_code int to key format
        series_suffix = f"_{series}" if series != "" else "_0"

        col_name = f"uc_{self.model_idx}{series_suffix}"
        if col_name in future.columns:
            plt.bar([0], [future[col_name].iloc[0]])
        else:
            # Fallback for complete pooling
            col_name = f"uc_{self.model_idx}_0"
            if col_name in future.columns:
                plt.bar([0], [future[col_name].iloc[0]])

        plt.axhline(0, c="k", linewidth=1)
        plt.axhline(self.lower, c="r", linewidth=1, linestyle="--", alpha=0.5)
        plt.axhline(self.upper, c="r", linewidth=1, linestyle="--", alpha=0.5)
        plt.grid(True, alpha=0.3)

    def _assign_model_idx(self, model_idxs: dict[str, int]) -> None:
        model_idxs["uc"] = model_idxs.get("uc", 0)
        self.model_idx = model_idxs["uc"]
        model_idxs["uc"] += 1

    def _get_marginal_prior_vars(self) -> list[str]:
        """Source-posterior variable read by ``tune_method='parametric'``."""
        if self.tune_method != "parametric":
            return []
        return [f"uc_{self.model_idx} - c"]

    def _get_marginal_prior_params(self, idata: az.InferenceData) -> dict[str, dict]:
        """Marginal moments used by the truncated-normal parametric prior."""
        c_key = f"uc_{self.model_idx} - c"
        if self.tune_method != "parametric" or c_key not in idata["posterior"]:
            return {}
        mu, sd = self._get_params_from_idata(idata)
        return {
            c_key: {
                "source_variable": c_key,
                "prior_family": "truncated_normal",
                "mean": mu,
                "sd": sd,
                "lower": float(self.lower),
                "upper": float(self.upper),
                "transform": (
                    "truncated_normal(loc=posterior mean, scale=posterior std, "
                    "lower=lower, upper=upper)"
                ),
                "sd_convention": "posterior standard deviation (numpy std, ddof=0)",
                "broadcast_over_groups": self.pool_type != "complete",
                "override_applied": False,
                "override_fields": [],
            }
        }

    def _get_prior_var_names(self) -> list[str]:
        if self.tune_method != "prior_from_idata":
            return []
        return [f"uc_{self.model_idx} - c"]

    def needs_priors(self, *args, **kwargs) -> bool:
        """Check if this component needs priors from idata.

        Returns
        -------
        bool
            True if tune_method is "prior_from_idata", False otherwise.
        """
        return self.tune_method == "prior_from_idata"

    def __str__(self) -> str:
        """Return string representation of the component.

        Returns
        -------
        str
            String representation.
        """
        anchor = (
            f", shared_anchor={self.shared_anchor}"
            if self.shared_anchor is not None
            else ""
        )
        return (
            f"UniformConstant(lower={self.lower}, upper={self.upper}, "
            f"pool={self.pool_type}, tune={self.tune_method}{anchor})"
        )
