import math

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

from vangja.time_series import TimeSeriesModel
from vangja.types import PoolType, TuneMethod
from vangja.utils import get_group_definition


class FourierSeasonality(TimeSeriesModel):
    """A seasonal component using Fourier series representation.

    This component models periodic patterns in time series using a Fourier
    series, following the Prophet approach. It allows flexible representation
    of seasonal effects with controllable complexity via the number of terms.

    The seasonality is defined as::

        seasonality(t) = sum_{n=1}^{N} [a_n * cos(2*pi*n*t/P) + b_n * sin(2*pi*n*t/P)]

    where:

    - ``P`` is the period (e.g., 365.25 for yearly, 7 for weekly)
    - ``N`` is the series order (number of Fourier terms)
    - ``a_n``, ``b_n`` are the Fourier coefficients (collectively called beta)

    Parameters
    ----------
    period : float
        The period of the seasonal pattern in days. Common values:

        - 365.25: Yearly seasonality
        - 7: Weekly seasonality
        - 30.4375: Monthly seasonality (average month length)
    series_order : int
        Number of Fourier terms. Higher values capture more complex patterns
        but may overfit. Guidelines:

        - Yearly: 10-20 terms
        - Weekly: 3-5 terms
        - Monthly: 3-5 terms
    beta_mean : float, default=0
        The mean of the Normal prior for the Fourier coefficients.
    beta_sd : float, default=10
        The standard deviation of the Normal prior for the Fourier coefficients.
    pool_type : PoolType, default="complete"
        Type of pooling for multi-series data. One of:

        - "complete": All series share the same seasonal pattern
        - "partial": Hierarchical pooling with shared seasonal shape
        - "individual": Each series has independent seasonal patterns
    tune_method : TuneMethod | None, default=None
        Transfer learning method. One of:

        - "parametric": Use posterior mean/std as new priors
        - "prior_from_idata": Use posterior samples directly
        - None: No transfer learning
    override_beta_mean_for_tune : np.ndarray | None, default=None
        Override the beta mean during transfer learning.
    override_beta_sd_for_tune : np.ndarray | None, default=None
        Override the beta standard deviation during transfer learning.
    shrinkage_strength : float, default=1
        Controls hierarchical shrinkage. Higher values pull individual
        series parameters more strongly toward the shared pattern.
    shift_for_tune : bool | None, default=None
        When a transfer prior is active (parametric or prior_from_idata),
        learn a time shift parameter ``fs_{i} - shift`` to align seasonal
        patterns with the transferred phase. ``True`` enables the shift for
        any pooling; ``False`` disables it; ``None`` (default) enables a
        resolution-scaled shift where the data cannot identify phase on its
        own and a transferred prior is available as phase anchor:

        - Complete pooling enables a scalar shift when the pooled target
          spans at least a quarter period and less than half a period. A
          shorter history (< quarter period) carries too little phase
          information, while a history spanning at least half a period can
          identify its own phase and keeps the shift off.
        - Partial/individual pooling enables per-group shifts whenever every
          group spans at least one eighth of a period (about 46 days for an
          annual cycle). The transferred prior anchors the shared phase, so
          homogeneous long, homogeneous short and mixed coverage are all
          measurable; groups below that resolution disable the shift for the
          component.

        The shift prior is centred on the source-to-target phase offset
        measured from each target group's own training observations (the
        local alignment between the transferred seasonal curve and the group
        series nearest the transferred phase, after a linear-trend and
        intercept nuisance), with a per-group phase-resolution scale
        ``period / (2 * span_g)`` where ``span_g`` is the group's calendar
        span in days (scalar for complete pooling, length ``n_groups`` vector
        for partial/individual pooling). The measured offset lets a short
        target apply the data-supported phase correction without an
        unidentifiable quarter-period prior, while the span scale keeps the
        correction at the group's calendar resolution. No shift parameter is
        created when no transfer prior is active.
    loss_factor_for_tune : float, default=0
        Regularization factor for transfer learning. Adds a one-sided
        amplitude cap for each series whose history is shorter than half
        the period. In complete and partial pooling the cap is on the
        aggregate seasonal energy:

        ``loss_factor * sum_g min(0, (1/n_t) * (||f_old||^2 - ||f_new,g||^2))``

        where ``f`` is the seasonal curve evaluated on a grid of ``n_t``
        points covering one full period and ``f_old`` is the curve implied
        by the transferred coefficients. In individual pooling each series'
        coefficients are independent, so the cap is applied to every Fourier
        coefficient energy and standardized by the source posterior variance:

        ``loss_factor * sum_g sum_k (1/n_t) * E_k
        * min(0, beta_old,k^2 - beta_new,g,k^2) / (2 * sigma_old,k^2)``

        with ``E_k`` the grid energy of Fourier basis column ``k`` and
        ``sigma_old,k`` the source posterior standard deviation of coefficient
        ``k`` (the same scale as the transferred Normal prior). This stops
        energy being redistributed into a different seasonal shape at equal
        or lower total energy and keeps the one-sided penalty comparable to
        the transferred prior instead of being dominated by it. For
        proportionally scaled coefficients the unstandardized forms coincide
        on an orthogonal full-period grid; the individual form additionally
        weights each coefficient by ``1 / (2 * sigma_old,k^2)`` and falls back
        to the unstandardized form when every source coefficient has zero
        posterior variance. Since ``min(0, ...) <= 0``, amplitude growth
        receives a negative potential (a penalty) while smaller amplitude is
        unpenalized. ``0`` disables regularization.

    Attributes
    ----------
    model_idx : int | None
        Index of this component in the model (set during fitting).
    group : np.ndarray
        Array of group codes for each data point.
    n_groups : int
        Number of unique groups/series.
    groups_ : dict[int, str]
        Mapping from group codes to series names.

    Examples
    --------
    >>> from vangja import LinearTrend, FourierSeasonality
    >>> from vangja.datasets import load_air_passengers
    >>>
    >>> # Basic additive seasonality
    >>> model = LinearTrend() + FourierSeasonality(period=365.25, series_order=10)
    >>> model.fit(data)
    >>>
    >>> # Multiplicative seasonality (Prophet-style)
    >>> model = LinearTrend() ** FourierSeasonality(period=365.25, series_order=10)
    >>>
    >>> # Multiple seasonal components
    >>> model = LinearTrend() ** (
    ...     FourierSeasonality(period=365.25, series_order=10) +
    ...     FourierSeasonality(period=7, series_order=3)
    ... )

    See Also
    --------
    LinearTrend : Piecewise linear trend component.

    Notes
    -----
    The Fourier series representation is based on the Prophet paper [2]_.
    Using more Fourier terms allows fitting more complex seasonal patterns
    but increases the risk of overfitting.

    References
    ----------
    .. [2] Taylor, S.J. and Letham, B., 2018. Forecasting at scale.
       The American Statistician, 72(1), pp.37-45.
    """

    model_idx: int | None = None

    def __init__(
        self,
        period: float,
        series_order: int,
        beta_mean: float = 0,
        beta_sd: float = 10,
        pool_type: PoolType = "complete",
        tune_method: TuneMethod | None = None,
        override_beta_mean_for_tune: np.ndarray | None = None,
        override_beta_sd_for_tune: np.ndarray | None = None,
        shrinkage_strength: float = 1,
        shift_for_tune: bool | None = None,
        loss_factor_for_tune: float = 0,
    ):
        """Create a Fourier Seasonality model component.

        See the class docstring for full parameter descriptions.
        """
        if (
            isinstance(period, (bool, np.bool_))
            or not isinstance(period, (int, float, np.integer, np.floating))
            or not np.isfinite(period)
            or float(period) <= 0
        ):
            raise ValueError(
                f"FourierSeasonality requires a finite positive period; got {period!r}"
            )
        self.period = period
        # ``series_order`` is a count (shape/``range()`` argument): integral
        # floats (e.g. 3.0 from a workflow that round-trips values through
        # strings) are coerced, genuinely fractional values are rejected.
        if (
            isinstance(series_order, (float, np.floating))
            and not float(series_order).is_integer()
        ):
            raise ValueError(f"series_order must be an integer, got {series_order!r}")
        self.series_order = int(series_order)
        self.beta_mean = beta_mean
        self.beta_sd = beta_sd
        self.shrinkage_strength = shrinkage_strength
        self.pool_type = pool_type

        self.tune_method = tune_method
        self.override_beta_mean_for_tune = override_beta_mean_for_tune
        self.override_beta_sd_for_tune = override_beta_sd_for_tune
        self.shift_for_tune = shift_for_tune
        self.loss_factor_for_tune = loss_factor_for_tune

    def _group_observation_counts(self) -> np.ndarray:
        return np.array(
            [max(float((self.group == code).sum()), 1.0) for code in self.groups_],
            dtype=float,
        )

    def _group_observation_spans(self, data: pd.DataFrame) -> np.ndarray:
        """Calendar span in days covered by each pooling group."""
        days = pd.to_datetime(data["ds"])
        spans = []
        for code in self.groups_:
            group_days = days[self.group == code]
            if len(group_days):
                spans.append(
                    (group_days.max() - group_days.min()).total_seconds() / 86400.0
                )
            else:
                spans.append(0.0)
        return np.asarray(spans, dtype=float)

    def _shift_enabled(self, data: pd.DataFrame) -> bool:
        """Whether this component should try to learn a transfer time shift."""
        if self.shift_for_tune is not None:
            return bool(self.shift_for_tune)
        spans = self._group_observation_spans(data)
        if self.pool_type == "complete":
            # A single shared seasonal curve has no target group to anchor
            # its phase: the transferred prior supplies that anchor. Enable
            # a scalar shift only when the target covers enough of the cycle
            # to inform it (>= quarter period) but not enough to identify
            # phase on its own (< half period).
            span = float(spans[0]) if len(spans) else 0.0
            return bool(self.period / 4.0 <= span < self.period / 2.0)
        if self.n_groups < 2:
            return False
        # Partial/individual transfer components have per-group shifts. The
        # transferred prior anchors the shared seasonal phase, so the
        # measured-alignment prior can be learned whenever every group spans
        # enough of the cycle to carry usable phase information. This keeps
        # homogeneous long, homogeneous short and mixed coverage measurable
        # instead of silently disabling the phase branch. Groups shorter than
        # one eighth of a period remain too short for a meaningful phase
        # estimate and disable the shift for the whole component.
        return bool(np.all(spans >= self.period / 8.0))

    def _shift_prior_scale(self, data: pd.DataFrame):
        """Per-group phase-resolution prior scale for the transfer time shift.

        A group spanning ``span_g`` calendar days has seasonal phase
        resolution ``period / (2 * span_g)`` days. Using the calendar span
        instead of the row count keeps the resolution tied to the realised
        observation window (gaps and repeated calendar dates do not inflate
        the effective sample size). Returns a float for complete pooling and a
        length-``n_groups`` array for partial/individual pools.
        """
        spans = np.maximum(self._group_observation_spans(data), 1.0)
        scales = self.period / (2.0 * spans)
        if self.pool_type == "complete":
            return float(scales[0])
        return scales

    def _measure_group_phase_shift(
        self, t_days: np.ndarray, y: np.ndarray, beta: np.ndarray, shifts: np.ndarray
    ) -> float:
        """Measure the source-to-target phase offset of one target group.

        Projects the target series onto the transferred seasonal curve after
        removing a linear trend and intercept. Returns the local alignment
        minimum nearest to zero (the transferred phase), or 0 when no shift
        improves the fit over the unshifted alignment. Using the nearest local
        minimum avoids the aliased multi-cycle minima of a short target arc.
        """
        if len(t_days) < 3:
            return 0.0
        span = float(np.max(t_days) - np.min(t_days))
        if not np.isfinite(span) or span <= 0.0:
            return 0.0
        t_norm = (t_days - np.min(t_days)) / span
        nuisance = np.column_stack([np.ones_like(t_days), t_norm])
        nuisance_pinv = np.linalg.pinv(nuisance)
        y_res = y - nuisance @ (nuisance_pinv @ y)
        denom_y = float(y_res @ y_res)
        if denom_y <= 1e-18:
            return 0.0
        sse = np.empty(len(shifts), dtype=float)
        for j, delta in enumerate(shifts):
            t_shift = t_days + delta
            columns = []
            for h in range(1, self.series_order + 1):
                c = t_shift * np.pi * 2.0 * h / self.period
                columns.append(np.sin(c))
                columns.append(np.cos(c))
            curve = np.column_stack(columns) @ beta
            f_res = curve - nuisance @ (nuisance_pinv @ curve)
            denom = float(f_res @ f_res)
            if denom > 1e-18:
                projection = float(f_res @ y_res)
                sse[j] = denom_y - projection * projection / denom
            else:
                sse[j] = denom_y
        local_minima = [
            i
            for i in range(1, len(sse) - 1)
            if sse[i] <= sse[i - 1] and sse[i] <= sse[i + 1]
        ]
        if not local_minima:
            return 0.0
        best = min(local_minima, key=lambda i: abs(float(shifts[i])))
        zero = int(np.argmin(np.abs(shifts)))
        if sse[best] >= sse[zero] - 1e-12 * max(denom_y, 1.0):
            return 0.0
        if 0 < best < len(sse) - 1:
            left, center, right = sse[best - 1], sse[best], sse[best + 1]
            curvature = left - 2.0 * center + right
            if curvature > 1e-18:
                step = float(shifts[1] - shifts[0])
                offset = 0.5 * (left - right) / curvature * step
                return float(shifts[best] + offset)
        return float(shifts[best])

    def _shift_prior_location(self, data: pd.DataFrame, transferred_beta_mean):
        """Data-measured source-to-target phase offset per target group.

        Centers the shift prior on the alignment between the transferred
        seasonal curve and the target series, computed on the target's own
        training observations only (no future horizon). Falls back to zero when
        no transfer prior or insufficient target coverage is available.
        """
        beta = np.asarray(transferred_beta_mean, dtype=float).reshape(-1)
        fallback = 0.0 if self.pool_type == "complete" else np.zeros(self.n_groups)
        if beta.size != 2 * self.series_order:
            return fallback
        days = (
            pd.to_datetime(data["ds"]) - pd.Timestamp("1970-01-01")
        ).dt.days.to_numpy(dtype=float)
        y = np.asarray(data["y"], dtype=float)
        shifts = np.linspace(-self.period / 2.0, self.period / 2.0, 361)
        locations = []
        for code in self.groups_:
            mask = self.group == code
            locations.append(
                self._measure_group_phase_shift(days[mask], y[mask], beta, shifts)
            )
        if self.pool_type == "complete":
            return float(locations[0]) if locations else 0.0
        return np.asarray(locations, dtype=float)

    def _fourier_series(self, data: pd.DataFrame, shift=None):
        # convert to days since epoch
        t = (data["ds"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=float)
        if shift is not None:
            t = t + shift

        x_T = t * np.pi * 2
        if isinstance(x_T, np.ndarray):
            fourier_components = np.empty((data["ds"].shape[0], 2 * self.series_order))
            for i in range(self.series_order):
                c = x_T * (i + 1) / self.period
                # Column order is [sin_1, cos_1, sin_2, cos_2, ...], shared by
                # the numpy path (training/regression grids) and the symbolic
                # path (tensor shift in shifted training definitions).
                fourier_components[:, 2 * i] = np.sin(c)
                fourier_components[:, (2 * i) + 1] = np.cos(c)
            return fourier_components

        columns = []
        for i in range(self.series_order):
            c = x_T * (i + 1) / self.period
            columns.append(pt.sin(c))
            columns.append(pt.cos(c))
        return pt.stack(columns, axis=1)

    def _get_beta_params_from_idata(self, idata: az.InferenceData):
        """
        Calculate the mean and the standard deviation of the Normal prior for the
        Fourier series coefficients parameter from a provided posterior sample.

        Parameters
        ----------
        idata: az.InferenceData
            Sample from a posterior.
        """
        beta_key = f"fs_{self.model_idx} - beta"

        if self.override_beta_mean_for_tune is not None:
            beta_mean = self.override_beta_mean_for_tune
        else:
            beta_mean = idata["posterior"][beta_key].to_numpy().mean(axis=(1, 0))

        if self.override_beta_sd_for_tune is not None:
            beta_sd = self.override_beta_sd_for_tune
        else:
            beta_sd = idata["posterior"][beta_key].to_numpy().std(axis=(1, 0))

        return beta_mean, beta_sd

    def _get_marginal_prior_vars(self) -> list[str]:
        """Source-posterior variable the ``tune_method='parametric'`` path reads."""
        if self.tune_method != "parametric":
            return []
        return [f"fs_{self.model_idx} - beta"]

    def _get_marginal_prior_params(self, idata: az.InferenceData) -> dict[str, dict]:
        """Marginal moments the parametric branch actually uses, per variable.

        Calls the same helper the definition calls
        (:meth:`_get_beta_params_from_idata`, including any
        ``override_beta_*_for_tune`` field), so the recorded summary cannot
        be a different formula from the fitted prior.
        """
        beta_key = f"fs_{self.model_idx} - beta"
        if self.tune_method != "parametric" or beta_key not in idata["posterior"]:
            return {}
        beta_mean, beta_sd = self._get_beta_params_from_idata(idata)
        overrides = [
            name
            for name in (
                "override_beta_mean_for_tune",
                "override_beta_sd_for_tune",
            )
            if getattr(self, name) is not None
        ]
        return {
            beta_key: {
                "source_variable": beta_key,
                "prior_family": "normal",
                "mean": beta_mean,
                "sd": beta_sd,
                "transform": "normal(per-coefficient posterior mean, posterior std)",
                "sd_convention": "posterior standard deviation (numpy std, ddof=0)",
                "broadcast_over_groups": self.pool_type != "complete",
                "override_applied": bool(overrides),
                "override_fields": overrides,
            }
        }

    def _complete_definition(
        self,
        model: pm.Model,
        data: pd.DataFrame,
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ):
        """
        Add the FourierSeasonality parameters to the model when pool_type is complete.

        Parameters
        ----------
        model: pm.Model
            The model to which the parameters are added.
        data : pd.DataFrame
            A pandas dataframe that must at least have columns ds (predictor), y
            (target) and series (name of time series).
        priors: dict[str, pt.TensorVariable] | None
            A dictionary of multivariate normal random variables approximating the
            posterior sample in idata.
        idata: az.InferenceData | None
            Sample from a posterior. If it is not None, Vangja will use this to set the
            parameters' priors in the model. If idata is not None, each component from
            the model should specify how idata should be used to set its parameters'
            priors.
        """
        with model:
            beta_key = f"fs_{self.model_idx} - beta"

            transferred_beta_mean = None
            if (
                idata is not None
                and self.tune_method == "parametric"
                and beta_key in idata["posterior"]
            ):
                beta_mean, beta_sd = self._get_beta_params_from_idata(idata)
                beta = pm.Normal(
                    beta_key, beta_mean, beta_sd, shape=2 * self.series_order
                )
                transferred_beta_mean = beta_mean
            elif (
                priors is not None
                and self.tune_method == "prior_from_idata"
                and f"prior_{beta_key}" in priors
            ):
                beta = pm.Deterministic(beta_key, priors[f"prior_{beta_key}"])
                if idata is not None and beta_key in idata["posterior"]:
                    beta_mean, _ = self._get_beta_params_from_idata(idata)
                    transferred_beta_mean = beta_mean
            else:
                beta = pm.Normal(
                    beta_key, self.beta_mean, self.beta_sd, shape=2 * self.series_order
                )

            if self._shift_enabled(data) and transferred_beta_mean is not None:
                shift = pm.Normal(
                    f"fs_{self.model_idx} - shift",
                    mu=self._shift_prior_location(data, transferred_beta_mean),
                    sigma=self._shift_prior_scale(data),
                )
                x = self._fourier_series(data, shift)
            else:
                x = self._fourier_series(data)

            if transferred_beta_mean is not None:
                reg_ds = pd.DataFrame(
                    {
                        "ds": pd.date_range(
                            "2000-01-01", periods=math.ceil(self.period), freq="D"
                        )
                    }
                )
                # The regression grid stays unshifted: over a full period the
                # Fourier energy ||f||^2 is invariant to a phase/time shift, so
                # the amplitude cap does not need the learned shift.
                reg_x = self._fourier_series(reg_ds)
                old = pm.math.sum(reg_x * transferred_beta_mean, axis=1)
                new = pm.math.sum(reg_x * beta, axis=1)
                # Seasonal regularisation objective: cap the amplitude of the
                # seasonal curve at the transferred amplitude.  The penalty is
                # the per-grid-point energy difference
                #   loss * min(0, (1/n_t) * (||old||^2 - ||new||^2))
                # so that the scale does not depend on the grid density or the
                # training sample size.  It is active only when no single
                # series contains at least half a period of observations.
                n_t = len(reg_ds)
                n_obs_min = int(data.groupby("series").size().min())
                lam = 1.0 / n_t if self.period > 2 * n_obs_min else 0.0
                pm.Potential(
                    f"{beta_key} - loss",
                    self.loss_factor_for_tune
                    * lam
                    * pm.math.minimum(0, pm.math.dot(old, old) - pm.math.dot(new, new)),
                )

            return pm.math.sum(x * beta, axis=1)

    def _partial_definition(
        self,
        model: pm.Model,
        data: pd.DataFrame,
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ):
        """
        Add the FourierSeasonality parameters to the model when pool_type is partial.

        Parameters
        ----------
        model: pm.Model
            The model to which the parameters are added.
        data : pd.DataFrame
            A pandas dataframe that must at least have columns ds (predictor), y
            (target) and series (name of time series).
        priors: dict[str, pt.TensorVariable] | None
            A dictionary of multivariate normal random variables approximating the
            posterior sample in idata.
        idata: az.InferenceData | None
            Sample from a posterior. If it is not None, Vangja will use this to set the
            parameters' priors in the model. If idata is not None, each component from
            the model should specify how idata should be used to set its parameters'
            priors.
        """
        with model:
            beta_key = f"fs_{self.model_idx} - beta"

            beta_sd = self.beta_sd
            transferred_beta_mean = None
            if (
                idata is not None
                and self.tune_method == "parametric"
                and beta_key in idata["posterior"]
            ):
                beta_mean, beta_sd = self._get_beta_params_from_idata(idata)
                beta_shared = pm.Normal(
                    f"fs_{self.model_idx} - beta_shared",
                    beta_mean,
                    beta_sd,
                    shape=2 * self.series_order,
                )
                transferred_beta_mean = beta_mean
            elif (
                priors is not None
                and self.tune_method == "prior_from_idata"
                and f"prior_{beta_key}" in priors
            ):
                beta_shared = pm.Deterministic(
                    f"fs_{self.model_idx} - beta_shared", priors[f"prior_{beta_key}"]
                )
                if idata is not None and beta_key in idata["posterior"]:
                    beta_mean, beta_sd = self._get_beta_params_from_idata(idata)
                    transferred_beta_mean = beta_mean
            else:
                beta_shared = pm.Normal(
                    f"fs_{self.model_idx} - beta_shared",
                    self.beta_mean,
                    beta_sd,
                    shape=2 * self.series_order,
                )

            # Co-learning provenance is explicit: fit() appends source_data as
            # the reserved likelihood group ``source`` only when
            # include_source_in_target=True and records that flag on
            # data.attrs. In unregularized co-learning the source posterior sd
            # is already the hierarchy width around the transferred
            # source-shaped mean; dividing it again by shrinkage_strength
            # collapses beta_sigma to its boundary and turns partial pooling
            # into complete pooling. Amplitude-capped co-learning
            # (loss_factor_for_tune > 0) keeps the documented shrinkage
            # division; shrinkage_strength < 1 still widens scale.
            source_in_likelihood = bool(
                data.attrs.get("include_source_in_target", False)
            ) and ("source" in self.groups_.values())
            if (
                transferred_beta_mean is not None
                and source_in_likelihood
                and float(self.loss_factor_for_tune) == 0.0
            ):
                beta_sigma_scale = beta_sd / min(float(self.shrinkage_strength), 1.0)
            else:
                beta_sigma_scale = beta_sd / self.shrinkage_strength
            beta_sigma = pm.HalfNormal(
                f"fs_{self.model_idx} - beta_sigma",
                sigma=beta_sigma_scale,
                shape=2 * self.series_order,
            )
            beta_z_offset = pm.Normal(
                f"fs_{self.model_idx} - beta_z_offset",
                mu=0,
                sigma=1,
                shape=(self.n_groups, 2 * self.series_order),
            )
            beta = pm.Deterministic(
                beta_key,
                beta_shared + beta_z_offset * beta_sigma,
            )

            if self._shift_enabled(data) and transferred_beta_mean is not None:
                shift = pm.Normal(
                    f"fs_{self.model_idx} - shift",
                    mu=self._shift_prior_location(data, transferred_beta_mean),
                    sigma=self._shift_prior_scale(data),
                    shape=self.n_groups,
                )
                x = self._fourier_series(data, shift[self.group])
            else:
                x = self._fourier_series(data)

            if transferred_beta_mean is not None:
                reg_ds = pd.DataFrame(
                    {
                        "ds": pd.date_range(
                            "2000-01-01", periods=math.ceil(self.period), freq="D"
                        )
                    }
                )
                # Full-period Fourier energy is phase-invariant, so the
                # regression grid stays unshifted even when a shift is learned.
                reg_x = self._fourier_series(reg_ds)
                old = pm.math.sum(reg_x * transferred_beta_mean, axis=1)
                new = pm.math.dot(beta, reg_x.T)
                # Same seasonal regularisation objective as in complete
                # pooling: per-grid-point energy difference, gated per series
                # on whether the series contains at least half a period.
                n_t = len(reg_ds)
                lam = np.array(
                    [
                        (
                            1.0 / n_t
                            if self.period > 2 * data[self.group == group_code].shape[0]
                            else 0.0
                        )
                        for group_code in self.groups_
                    ]
                )
                pm.Potential(
                    f"{beta_key} - loss",
                    self.loss_factor_for_tune
                    * pm.math.sum(
                        lam
                        * pm.math.minimum(
                            0, pm.math.dot(old, old) - pm.math.sum(new * new, axis=1)
                        )
                    ),
                )

            return pm.math.sum(x * beta[self.group], axis=1)

    def _individual_definition(
        self,
        model: pm.Model,
        data: pd.DataFrame,
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ):
        """
        Add the FourierSeasonality parameters to the model when pool_type is individual.

        Parameters
        ----------
        model: pm.Model
            The model to which the parameters are added.
        data : pd.DataFrame
            A pandas dataframe that must at least have columns ds (predictor), y
            (target) and series (name of time series).
        priors: dict[str, pt.TensorVariable] | None
            A dictionary of multivariate normal random variables approximating the
            posterior sample in idata.
        idata: az.InferenceData | None
            Sample from a posterior. If it is not None, Vangja will use this to set the
            parameters' priors in the model. If idata is not None, each component from
            the model should specify how idata should be used to set its parameters'
            priors.
        """
        with model:
            beta_key = f"fs_{self.model_idx} - beta"

            transferred_beta_mean = None
            if (
                idata is not None
                and self.tune_method == "parametric"
                and beta_key in idata["posterior"]
            ):
                beta_mean, beta_sd = self._get_beta_params_from_idata(idata)
                beta = pm.Normal(
                    beta_key,
                    beta_mean,
                    beta_sd,
                    shape=(self.n_groups, 2 * self.series_order),
                )
                transferred_beta_mean = beta_mean
            elif (
                idata is not None
                and priors is not None
                and self.tune_method == "prior_from_idata"
                and beta_key in idata["posterior"]
            ):
                # Independent marginal Gaussian per group/coefficient with the
                # source posterior scale (audit S-002: the shared MVN draw plus
                # an extra Normal(sigma=beta_sd) would double the variance).
                beta_mean, beta_sd = self._get_beta_params_from_idata(idata)
                beta = pm.Normal(
                    beta_key,
                    mu=beta_mean,
                    sigma=beta_sd,
                    shape=(self.n_groups, 2 * self.series_order),
                )
                transferred_beta_mean = beta_mean
            else:
                beta = pm.Normal(
                    beta_key,
                    self.beta_mean,
                    self.beta_sd,
                    shape=(self.n_groups, 2 * self.series_order),
                )

            if self._shift_enabled(data) and transferred_beta_mean is not None:
                shift = pm.Normal(
                    f"fs_{self.model_idx} - shift",
                    mu=self._shift_prior_location(data, transferred_beta_mean),
                    sigma=self._shift_prior_scale(data),
                    shape=self.n_groups,
                )
                x = self._fourier_series(data, shift[self.group])
            else:
                x = self._fourier_series(data)

            if transferred_beta_mean is not None:
                reg_ds = pd.DataFrame(
                    {
                        "ds": pd.date_range(
                            "2000-01-01", periods=math.ceil(self.period), freq="D"
                        )
                    }
                )
                # Full-period Fourier energy is phase-invariant, so the
                # regression grid stays unshifted even when a shift is learned.
                reg_x = self._fourier_series(reg_ds)
                coef_energy = np.sum(reg_x**2, axis=0)
                old_beta = pt.as_tensor(transferred_beta_mean)
                # Individual-pooling per-coefficient one-sided cap: cap every
                # Fourier coefficient energy at its transferred value so that
                # equal/lower total energy cannot be redistributed into a
                # different seasonal shape when each series is independent.
                # E_k is the grid energy of basis column k; on an orthogonal
                # full-period grid sum_k E_k * beta_k^2 equals ||f||^2. The
                # energy excess is standardized by the source posterior
                # variance (2 * sigma_old,k^2) so the one-sided penalty is
                # dimensionless and comparable to the transferred Normal prior
                # N(beta_old,k, sigma_old,k^2) instead of being dominated by
                # it; a degenerate all-zero source posterior sd keeps the
                # unstandardized energy cap.
                n_t = len(reg_ds)
                lam = np.array(
                    [
                        (
                            1.0 / n_t
                            if self.period > 2 * data[self.group == group_code].shape[0]
                            else 0.0
                        )
                        for group_code in self.groups_
                    ]
                )
                source_sd = np.asarray(beta_sd, dtype=float)
                excess = pm.math.minimum(0, pm.math.sqr(old_beta) - pm.math.sqr(beta))
                # Treat numerically zero source spread as a degenerate point
                # source and keep the unstandardized cap.
                if np.any(source_sd > 1e-12):
                    variance_scale = 2.0 * np.maximum(source_sd**2, 1e-12)
                    excess = excess / pt.as_tensor(variance_scale)
                pm.Potential(
                    f"{beta_key} - loss",
                    self.loss_factor_for_tune
                    * pm.math.sum(lam * pm.math.sum(coef_energy * excess, axis=-1)),
                )

            return pm.math.sum(x * beta[self.group], axis=1)

    def definition(
        self,
        model: TimeSeriesModel,
        data: pd.DataFrame,
        model_idxs: dict[str, int],
        priors: dict[str, pt.TensorVariable] | None,
        idata: az.InferenceData | None,
    ):
        """
        Add the FourierSeasonality parameters to the model.

        Parameters
        ----------
        model: TimeSeriesModel
            The model to which the parameters are added.
        data : pd.DataFrame
            A pandas dataframe that must at least have columns ds (predictor), y
            (target) and series (name of time series).
        model_idxs: dict[str, int]
            Count of the number of components from each type.
        priors: dict[str, pt.TensorVariable] | None
            A dictionary of multivariate normal random variables approximating the
            posterior sample in idata.
        idata: az.InferenceData | None
            Sample from a posterior. If it is not None, Vangja will use this to set the
            parameters' priors in the model. If idata is not None, each component from
            the model should specify how idata should be used to set its parameters'
            priors.
        """
        model_idxs["fs"] = model_idxs.get("fs", 0)
        self.model_idx = model_idxs["fs"]
        model_idxs["fs"] += 1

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
        """Get the initval of the Fourier series coefficients parameters.

        Parameters
        ----------
        initvals: dict[str, float]
            Calculated initvals based on data.
        model: pm.Model
            The model for which the initvals will be set.
        """
        return {}

    def _det_seasonality_posterior(self, beta, x):
        return np.dot(x, beta.T)

    def _predict_map(self, future, map_approx):
        forecasts = []
        self._predict_columns = {}
        for group_code in self.groups_:
            beta_key = f"fs_{self.model_idx} - beta"
            if beta_key in map_approx:
                beta = map_approx[beta_key]
            else:
                beta = map_approx[f"prior_{beta_key}"]

            beta = np.asarray(beta, dtype=float)
            if self.pool_type != "complete":
                expected = 2 * self.series_order
                if beta.ndim >= 2:
                    beta = beta[group_code]
                elif beta.ndim == 0:
                    beta = beta.reshape(1)
                elif beta.size == expected:
                    # Single-group partial/individual MAP is squeezed to the
                    # coefficient vector; keep it as the group's beta.
                    beta = beta.reshape(expected)
                else:
                    beta = beta.reshape(-1)[group_code]
            else:
                beta = beta.reshape(2 * self.series_order)
            shift_key = f"fs_{self.model_idx} - shift"
            shift = None
            if shift_key in map_approx:
                shift_value = np.asarray(map_approx[shift_key], dtype=float)
                if self.pool_type != "complete":
                    if shift_value.ndim == 0:
                        shift = float(shift_value)
                    elif shift_value.size == 1:
                        shift = float(shift_value.reshape(-1)[0])
                    else:
                        shift = float(shift_value.reshape(-1)[group_code])
                else:
                    shift = float(shift_value.reshape(-1)[0])
            forecasts.append(
                self._det_seasonality_posterior(
                    beta, self._fourier_series(future, shift)
                )
            )
            self._predict_columns[f"fs_{self.model_idx}_{group_code}"] = forecasts[-1]

        return np.vstack(forecasts)

    def _predict_mcmc(self, future, trace):
        shift_key = f"fs_{self.model_idx} - shift"
        shift_samples = None
        if shift_key in trace["posterior"]:
            shift_arr = np.asarray(
                trace["posterior"][shift_key].to_numpy(), dtype=float
            )
            shift_samples = (
                shift_arr.mean(axis=(0, 1)) if shift_arr.ndim >= 3 else shift_arr.mean()
            )

        beta_key = f"fs_{self.model_idx} - beta"

        forecasts = []
        self._predict_columns = {}
        for group_code in self.groups_:
            # Get beta, averaging over chains and draws
            if beta_key in trace["posterior"]:
                beta = trace["posterior"][beta_key].to_numpy().mean(axis=(0, 1))
            else:
                beta = (
                    trace["posterior"][f"prior_{beta_key}"].to_numpy().mean(axis=(0, 1))
                )

            # Handle per-group parameters
            if self.pool_type != "complete":
                beta = beta[group_code]

            shift = None
            if shift_samples is not None:
                if self.pool_type != "complete":
                    shift_arr = np.asarray(shift_samples, dtype=float)
                    if shift_arr.ndim == 0 or shift_arr.size == 1:
                        shift = float(shift_arr.reshape(-1)[0])
                    else:
                        shift = float(shift_arr.reshape(-1)[group_code])
                else:
                    shift = float(np.asarray(shift_samples, dtype=float).reshape(-1)[0])

            forecast = self._det_seasonality_posterior(
                beta, self._fourier_series(future, shift)
            )
            forecasts.append(forecast)
            self._predict_columns[f"fs_{self.model_idx}_{group_code}"] = forecast

        return np.vstack(forecasts)

    def _plot(self, plot_params, future, data, scale_params, y_true=None, series=""):
        date = future["ds"] if self.period > 7 else future["ds"].dt.day_name()
        plot_params["idx"] += 1
        plt.subplot(100, 1, plot_params["idx"])
        plt.title(
            f"FourierSeasonality({self.model_idx},p={self.period},n={self.series_order})"
        )
        plt.grid()
        # Handle series parameter - use _0 as default for complete pooling
        if series == "":
            series_suffix = "_0"
        else:
            series_suffix = f"_{series}"
        plt.plot(
            date[-int(self.period) :],
            future[f"fs_{self.model_idx}{series_suffix}"][-int(self.period) :],
            lw=1,
        )

    def _assign_model_idx(self, model_idxs: dict[str, int]) -> None:
        model_idxs["fs"] = model_idxs.get("fs", 0)
        self.model_idx = model_idxs["fs"]
        model_idxs["fs"] += 1

    def _get_prior_var_names(self) -> list[str]:
        if self.tune_method != "prior_from_idata":
            return []
        return [f"fs_{self.model_idx} - beta"]

    def needs_priors(self, *args, **kwargs):
        return self.tune_method == "prior_from_idata"

    def is_individual(self, *args, **kwargs):
        return self.pool_type == "individual"

    def __str__(self):
        return (
            f"FourierSeasonality(period={self.period}, series_order={self.series_order}, "
            f"pool={self.pool_type}, tune={self.tune_method})"
        )
