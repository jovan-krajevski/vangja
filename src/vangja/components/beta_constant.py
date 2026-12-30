"""Beta Constant component for vangja time series models.

This module provides a constant term with a Beta prior distribution
for use in time series forecasting models, scaled to a specified range.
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


class BetaConstant(TimeSeriesModel):
    """A constant component with a Beta prior distribution scaled to a range.

    This component adds a constant term to the model that is sampled from a
    Beta distribution and then scaled to lie within [lower, upper]. It's useful
    for modeling parameters that should be bounded and have flexible shapes
    controlled by the alpha and beta parameters.

    Parameters
    ----------
    lower : float
        The lower bound for the constant parameter after scaling.
    upper : float
        The upper bound for the constant parameter after scaling.
    alpha : float, default=0.5
        The alpha parameter of the Beta distribution. Controls the shape.
    beta : float, default=0.5
        The beta parameter of the Beta distribution. Controls the shape.
    pool_type : PoolType, default="complete"
        Type of pooling performed when sampling. Options are:

        - "complete": All series share the same constant value.
        - "partial": Series have individual constants with shared hyperpriors.
        - "individual": Each series has a completely independent constant.
    tune_method : TuneMethod | None, default=None
        How the transfer learning is to be performed. Options are:

        - "parametric": Use posterior samples to derive new Beta parameters.
        - "prior_from_idata": Use the posterior samples directly as priors.
        - None: This component will not be tuned even if idata is provided.
    shrinkage_strength : float, default=1
        Shrinkage between groups for the hierarchical modeling. Higher values
        result in stronger shrinkage toward the shared mean.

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

    Notes
    -----
    The transformation from Beta to the scaled constant is:
        c = beta_value * (upper - lower) + lower

    Common choices for alpha and beta:
        - alpha=beta=0.5: Jeffrey's prior (U-shaped, more mass at extremes)
        - alpha=beta=1: Uniform distribution
        - alpha=beta=2: Symmetric bell-shaped

    Examples
    --------
    >>> from vangja import LinearTrend, BetaConstant
    >>> # Add a beta-distributed scaling factor between 0.8 and 1.2
    >>> model = LinearTrend() * BetaConstant(lower=0.8, upper=1.2, alpha=2, beta=2)
    >>> model.fit(data)
    >>> predictions = model.predict(horizon=30)

    >>> # Use partial pooling for multi-series data
    >>> model = LinearTrend() * BetaConstant(lower=0.5, upper=1.5,
    ...                                       pool_type="partial")
    """

    model_idx: int | None = None

    def __init__(
        self,
        lower: float,
        upper: float,
        alpha: float = 0.5,
        beta: float = 0.5,
        pool_type: PoolType = "complete",
        tune_method: TuneMethod | None = None,
        shrinkage_strength: float = 1,
    ):
        """Initialize the BetaConstant component.

        Parameters
        ----------
        lower : float
            The lower bound for the constant parameter after scaling.
        upper : float
            The upper bound for the constant parameter after scaling.
        alpha : float, default=0.5
            The alpha parameter of the Beta distribution.
        beta : float, default=0.5
            The beta parameter of the Beta distribution.
        pool_type : PoolType, default="complete"
            Type of pooling performed when sampling.
        tune_method : TuneMethod | None, default=None
            How the transfer learning is to be performed.
        shrinkage_strength : float, default=1
            Shrinkage between groups for hierarchical modeling.
        """
        if (
            not np.isfinite(lower)
            or not np.isfinite(upper)
            or float(lower) >= float(upper)
        ):
            raise ValueError(
                f"BetaConstant requires finite lower < upper; got "
                f"lower={lower!r}, upper={upper!r}"
            )
        self.lower = lower
        self.upper = upper
        self.alpha = alpha
        self.beta = beta
        self.pool_type = pool_type
        self.tune_method = tune_method
        self.shrinkage_strength = shrinkage_strength
        self._native_initval_vars: list[str] = []

    def _get_params_from_idata(self, idata: az.InferenceData) -> tuple[float, float]:
        """Extract Beta parameters from posterior samples using method of moments.

        Parameters
        ----------
        idata : az.InferenceData
            Sample from a posterior.

        Returns
        -------
        tuple[float, float]
            The alpha and beta parameters derived from the posterior.
        """
        c_key = f"bc_{self.model_idx} - c"

        # Get scaled values and convert back to [0, 1]
        c_samples = idata["posterior"][c_key].to_numpy()
        beta_samples = (c_samples - self.lower) / (self.upper - self.lower)

        # Method of moments estimation for Beta distribution
        mean = float(np.clip(beta_samples.mean(), 0.01, 0.99))
        var = float(np.clip(beta_samples.var(), 1e-6, mean * (1 - mean) - 1e-6))

        # Solve for alpha and beta
        common = mean * (1 - mean) / var - 1
        alpha = max(0.1, mean * common)
        beta = max(0.1, (1 - mean) * common)

        return alpha, beta

    @staticmethod
    def _beta_sd(alpha: float, beta: float) -> float:
        """Standard deviation of a Beta(alpha, beta) distribution."""
        alpha = max(float(alpha), 1e-6)
        beta = max(float(beta), 1e-6)
        total = alpha + beta
        return float(np.sqrt(alpha * beta / (total**2 * (total + 1.0))))

    def _source_beta_sd(self, idata: az.InferenceData | None) -> float | None:
        """Source posterior sd in Beta-space, or ``None`` when unavailable."""
        c_key = f"bc_{self.model_idx} - c"
        if idata is None or c_key not in idata["posterior"]:
            return None
        samples = idata["posterior"][c_key].to_numpy()
        beta_samples = (samples - self.lower) / (self.upper - self.lower)
        return float(np.std(beta_samples))

    def _complete_definition(
        self,
        model: pm.Model,
        data: pd.DataFrame,
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ) -> pt.TensorVariable:
        """Add BetaConstant parameters for complete pooling.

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
            c_key = f"bc_{self.model_idx} - c"
            beta_key = f"bc_{self.model_idx} - beta"

            if (
                idata is not None
                and self.tune_method == "parametric"
                and c_key in idata["posterior"]
            ):
                alpha, beta = self._get_params_from_idata(idata)
                beta_rv = pm.Beta(beta_key, alpha=alpha, beta=beta)
            elif (
                priors is not None
                and self.tune_method == "prior_from_idata"
                and f"prior_{c_key}" in priors
            ):
                # Convert from scaled back to beta space and keep the mapped
                # deterministic inside the Beta support.
                beta_rv = pm.Deterministic(
                    beta_key,
                    pm.math.clip(
                        (priors[f"prior_{c_key}"] - self.lower)
                        / (self.upper - self.lower),
                        0.001,
                        0.999,
                    ),
                )
            else:
                beta_rv = pm.Beta(beta_key, alpha=self.alpha, beta=self.beta)
                self._native_initval_vars.append(beta_key)

            c = pm.Deterministic(
                c_key, beta_rv * (self.upper - self.lower) + self.lower
            )

            return c

    def _partial_definition(
        self,
        model: pm.Model,
        data: pd.DataFrame,
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ) -> pt.TensorVariable:
        """Add BetaConstant parameters for partial pooling.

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
            c_key = f"bc_{self.model_idx} - c"
            beta_key = f"bc_{self.model_idx} - beta"
            source_beta_sd = None

            if (
                idata is not None
                and self.tune_method == "parametric"
                and c_key in idata["posterior"]
            ):
                alpha, beta = self._get_params_from_idata(idata)
                mu_beta = pm.Beta(
                    f"bc_{self.model_idx} - mu_beta", alpha=alpha, beta=beta
                )
                source_beta_sd = self._source_beta_sd(idata)
            elif (
                priors is not None
                and self.tune_method == "prior_from_idata"
                and f"prior_{c_key}" in priors
            ):
                mu_beta = pm.Deterministic(
                    f"bc_{self.model_idx} - mu_beta",
                    pm.math.clip(
                        (priors[f"prior_{c_key}"] - self.lower)
                        / (self.upper - self.lower),
                        0.001,
                        0.999,
                    ),
                )
                source_beta_sd = self._source_beta_sd(idata)
            else:
                mu_beta = pm.Beta(
                    f"bc_{self.model_idx} - mu_beta", alpha=self.alpha, beta=self.beta
                )
                self._native_initval_vars.append(f"bc_{self.model_idx} - mu_beta")

            if source_beta_sd is None:
                source_beta_sd = self._beta_sd(self.alpha, self.beta)
            beta_sigma_scale = max(
                float(source_beta_sd) / self.shrinkage_strength, 1e-6
            )

            # Hierarchical structure with offset
            beta_sigma = pm.HalfNormal(
                f"bc_{self.model_idx} - beta_sigma",
                sigma=beta_sigma_scale,
            )
            beta_offset = pm.Normal(
                f"bc_{self.model_idx} - beta_offset",
                mu=0,
                sigma=1,
                shape=self.n_groups,
            )
            # Clip to valid beta range [0, 1]
            beta_raw = mu_beta + beta_offset * beta_sigma
            beta_rv = pm.Deterministic(beta_key, pm.math.clip(beta_raw, 0.001, 0.999))

            c = pm.Deterministic(
                c_key, beta_rv * (self.upper - self.lower) + self.lower
            )

            return c[self.group]

    def _individual_definition(
        self,
        model: pm.Model,
        data: pd.DataFrame,
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ) -> pt.TensorVariable:
        """Add BetaConstant parameters for individual pooling.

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
            c_key = f"bc_{self.model_idx} - c"
            beta_key = f"bc_{self.model_idx} - beta"

            if (
                idata is not None
                and self.tune_method == "parametric"
                and c_key in idata["posterior"]
            ) or (
                idata is not None
                and priors is not None
                and self.tune_method == "prior_from_idata"
                and c_key in idata["posterior"]
            ):
                alpha, beta = self._get_params_from_idata(idata)
                beta_rv = pm.Beta(beta_key, alpha=alpha, beta=beta, shape=self.n_groups)
            else:
                beta_rv = pm.Beta(
                    beta_key, alpha=self.alpha, beta=self.beta, shape=self.n_groups
                )
                self._native_initval_vars.append(beta_key)

            c = pm.Deterministic(
                c_key, beta_rv * (self.upper - self.lower) + self.lower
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
        """Add the BetaConstant parameters to the model.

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
        model_idxs["bc"] = model_idxs.get("bc", 0)
        self.model_idx = model_idxs["bc"]
        model_idxs["bc"] += 1
        self._native_initval_vars = []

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

    def _get_initval(self, initvals: dict[str, float], model: pm.Model) -> dict:
        """No unconditional start override for BetaConstant.

        Centered ``**`` compositions (``c * (1 + f)``) have a nonzero
        derivative with respect to ``c`` at ``c = 0``, so the default start is
        not a saddle. Raw ``*`` compositions get a saddle-breaking start from
        ``_get_raw_product_initval``.

        Parameters
        ----------
        initvals : dict[str, float]
            Calculated initvals based on data.
        model : pm.Model
            The model for which the initvals will be set.

        Returns
        -------
        dict
            Empty dictionary.
        """
        return {}

    def _get_raw_product_initval(
        self, initvals: dict[str, float], model: pm.Model
    ) -> dict:
        """Return a deterministic nonzero start for a native Beta constant.

        Symmetric supports such as ``[-1, 1]`` map the default Beta-space
        midpoint (``beta = 0.5``) to ``c = 0``. In a raw multiplicative
        composition ``c * f`` with a zero-initialised partner, that point is a
        zero-gradient product saddle. For strictly zero-spanning supports the
        Beta-space start is nudged so the scaled constant equals one tenth of
        the farthest bound from zero; supports not spanning zero start at the
        interval midpoint translated back to Beta space. This is emitted only
        for raw ``*`` operands; transferred branches keep their source
        alpha/beta priors and emit no override.

        Parameters
        ----------
        initvals : dict[str, float]
            Calculated initvals based on data.
        model : pm.Model
            The model for which the initvals will be set.

        Returns
        -------
        dict
            Name-keyed initvals for the native free Beta constant variable.
        """
        result: dict = {}
        if not self._native_initval_vars:
            return result
        lower = float(self.lower)
        upper = float(self.upper)
        if lower < 0.0 < upper:
            c_seed = 0.1 * max(upper, -lower)
        else:
            c_seed = 0.5 * (lower + upper)
        beta_seed = float(np.clip((c_seed - lower) / (upper - lower), 1e-3, 1.0 - 1e-3))
        for var_name in self._native_initval_vars:
            var = model.named_vars.get(var_name)
            if var is None or var not in model.free_RVs:
                continue
            if not isinstance(var.owner.op, pm.Beta):
                continue
            shape = tuple(
                int(dim) if dim is not None else int(self.n_groups)
                for dim in var.type.shape
            )
            result[var_name] = (
                beta_seed if len(shape) == 0 else np.full(shape, beta_seed, dtype=float)
            )
        return result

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
        c_key = f"bc_{self.model_idx} - c"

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
            self._predict_columns[f"bc_{self.model_idx}_{group_code}"] = forecast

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
        c_key = f"bc_{self.model_idx} - c"

        for group_code in self.groups_:
            c_samples = np.asarray(trace["posterior"][c_key].to_numpy(), dtype=float)

            if (
                self.pool_type != "complete"
                and c_samples.ndim >= 3
                and c_samples.shape[-1] > 1
            ):
                c_value = c_samples[..., group_code].mean()
            else:
                # Complete pooling or a squeezed singleton group.
                c_value = c_samples.mean()

            forecast = np.ones(len(future)) * c_value
            forecasts.append(forecast)
            self._predict_columns[f"bc_{self.model_idx}_{group_code}"] = forecast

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
        plt.title(
            f"BetaConstant({self.model_idx}, l={self.lower}, u={self.upper}, "
            f"a={self.alpha}, b={self.beta})"
        )

        # Handle series parameter
        series_suffix = f"_{series}" if series != "" else "_0"

        col_name = f"bc_{self.model_idx}{series_suffix}"
        if col_name in future.columns:
            plt.bar([0], [future[col_name].iloc[0]])
        else:
            col_name = f"bc_{self.model_idx}_0"
            if col_name in future.columns:
                plt.bar([0], [future[col_name].iloc[0]])

        plt.axhline(0, c="k", linewidth=1)
        plt.axhline(self.lower, c="r", linewidth=1, linestyle="--", alpha=0.5)
        plt.axhline(self.upper, c="r", linewidth=1, linestyle="--", alpha=0.5)
        plt.grid(True, alpha=0.3)

    def _assign_model_idx(self, model_idxs: dict[str, int]) -> None:
        model_idxs["bc"] = model_idxs.get("bc", 0)
        self.model_idx = model_idxs["bc"]
        model_idxs["bc"] += 1

    def _get_marginal_prior_vars(self) -> list[str]:
        """Source-posterior variable read by ``tune_method='parametric'``."""
        if self.tune_method != "parametric":
            return []
        return [f"bc_{self.model_idx} - c"]

    def _get_marginal_prior_params(self, idata: az.InferenceData) -> dict[str, dict]:
        """Beta moments and fitted alpha/beta used by the parametric prior."""
        c_key = f"bc_{self.model_idx} - c"
        if self.tune_method != "parametric" or c_key not in idata["posterior"]:
            return {}
        alpha, beta = self._get_params_from_idata(idata)
        beta_mean = float(alpha / (alpha + beta))
        beta_sd = self._beta_sd(alpha, beta)
        return {
            c_key: {
                "source_variable": c_key,
                "prior_family": "beta",
                "mean": beta_mean,
                "sd": beta_sd,
                "alpha": float(alpha),
                "beta": float(beta),
                "transform": (
                    "beta(alpha, beta) method-of-moments from "
                    "(c - lower) / (upper - lower)"
                ),
                "sd_convention": (
                    "Beta-space standard deviation derived from fitted alpha/beta"
                ),
                "broadcast_over_groups": self.pool_type != "complete",
                "override_applied": False,
                "override_fields": [],
            }
        }

    def _get_prior_var_names(self) -> list[str]:
        if self.tune_method != "prior_from_idata":
            return []
        return [f"bc_{self.model_idx} - c"]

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
        return (
            f"BetaConstant(lower={self.lower}, upper={self.upper}, "
            f"alpha={self.alpha}, beta={self.beta}, "
            f"pool={self.pool_type}, tune={self.tune_method})"
        )
