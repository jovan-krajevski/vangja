# JSS API conformance fact sheet

This sheet compares what `paper/jss/paper.tex` says about the public API with
what the package does at the commit recorded in `MANIFEST.json`. The manuscript
is local-only and gitignored; it is **not** copied here. Locators name a
section and a block ordinal (or a table), never a quoted sentence.

Every citation is a `path:line` or `path:start-end` range plus a `symbol` that
must appear inside that range. `tests/test_jss_examples.py` parses this table,
checks that the cited file exists, that the range is valid, and that the symbol
is present in the cited bytes, so a refactor that moves a symbol reds the test
instead of silently ageing this document.

Verdicts: `ok` (the manuscript is accurate), `wrong` (it contradicts the
code), `stale` (it described an older dependency set or builder), `unverifiable`
(needs a runtime this repository cannot provide offline).

| # | paper locator | citation | symbol | verdict | corrected wording |
|---|---|---|---|---|---|
| 1 | API overview, CodeInput #1 | `src/vangja/time_series.py:634-659` | `def fit(` | wrong | `fit` takes 22 keyword arguments after `data` (`scaler`, `scale_mode`, `t_scale_params`, `sigma_sd`, `sigma_pool_type`, `sigma_shrinkage_strength`, `method`, `optimization_method`, `maxiter`, `map_starts`, `n`, `samples`, `tune`, `chains`, `cores`, `nuts_sampler`, `progressbar`, `idata`, `random_seed`, `target_accept`, `include_source_in_target`, `source_data`). `idata` is not the only additional argument. |
| 2 | API overview, methods table | `src/vangja/types.py:83-94` | `"demetropolisz",` | wrong | `Method` has nine values, not six: `mapx`, `map`, `fullrank_advi`, `advi`, `svgd`, `asvgd`, `nuts`, `metropolis`, `demetropolisz`. The paper omits `svgd`, `asvgd` and `demetropolisz`. |
| 3 | API overview, methods table (`nuts` row) | `src/vangja/types.py:146-146` | `NutsSampler = Literal["pymc", "nutpie", "numpyro"]` | wrong | The NUTS backends are `pymc`, `nutpie` and `numpyro`. BlackJAX is not a backend of `fit`. |
| 4 | API overview, methods table (`nuts` row) | `src/vangja/time_series.py:769-780` | `Unsupported nuts_sampler` | wrong | `fit(nuts_sampler="blackjax")` raises `ValueError`: PyMC 6.4's BlackJAX wrapper is incompatible with blackjax>=1.5 and it was slower than `nutpie` on the reference machine. |
| 5 | API overview, prose after CodeInput #1 | `src/vangja/time_series.py:1122-1141` | `def predict(self, horizon: int, freq: FreqStr = "D")` | wrong | `predict` accepts only `horizon` and `freq`; it does not accept an explicit future DataFrame. It returns one wide row per date (not a long table) with `yhat_<group>` and component columns. |
| 6 | API overview, prose after CodeInput #1 | `src/vangja/time_series.py:1085-1120` | `pd.Timedelta(horizon, freq)` | wrong | `freq` is passed to `pd.Timedelta`, so it is a duration unit, not a date offset: `freq="MS"` means twelve **milliseconds**, not twelve months. `predict` always returns the dense daily grid from `ds_min` to `ds_max` plus the horizon. |
| 7 | API overview, CodeInput #1 | `src/vangja/time_series.py:1402-1433` | `clip_to_data: bool = True` | wrong | `plot` clips the forecast to the training date range by default, so the printed call draws no future points. Pass `clip_to_data=False` (and a `file_path` outside the repository). |
| 8 | API overview, prose after CodeInput #1 | `src/vangja/time_series.py:1157-1161` | `def predict_uncertainty(` | ok | `predict_uncertainty(horizon, freq, uncertainty_samples, interval_width)` propagates posterior draws for MCMC/VI fits and a residual-calibrated envelope for MAP/MAPX fits; it does not accept an explicit future frame. |
| 9 | Transfer workflow, prose after CodeInput #3 | `src/vangja/time_series.py:1042-1052` | `self.trace = pm.sample(` | stale | With ArviZ 1.3 `pm.sample` returns an `xarray.DataTree` (ArviZ 1.x replaced `InferenceData` with DataTree), not the old `InferenceData` object. `type(base.trace).__name__ == "DataTree"`. |
| 10 | Components, pooling prose | `src/vangja/types.py:197-197` | `PoolType = Literal["partial", "complete", "individual"]` | ok | The three pooling values match the manuscript. |
| 11 | Components, CodeInput #2 | `src/vangja/time_series.py:666-668` | `must at least have columns ds (predictor), y` | wrong | The block is a fragment: its series variable is never defined, and it does not import the components. A runnable fit needs a frame with `ds`, `y` and `series`; see `examples/jss/03_multi_store.py`. |
| 12 | Transfer workflow, prose after CodeInput #3 | `src/vangja/types.py:189-189` | `TuneMethod = Literal["parametric", "prior_from_idata"]` | ok | The two transfer modes are exactly `parametric` and `prior_from_idata`. |
| 13 | Transfer workflow, prose after CodeInput #3 | `src/vangja/components/fourier_seasonality.py:60-62` | `Use posterior mean/std as new priors` | wrong | `parametric` matches the posterior **mean and standard deviation** of the long-context fit; it does not centre the prior on the MAP mode. |
| 14 | Transfer workflow, prose after CodeInput #3 | `src/vangja/time_series.py:1952-1959` | `posterior = idata["posterior"]` | ok | `prior_from_idata` builds the joint prior from the source posterior group, so the source fit must be MCMC or VI; a MAP/MAPX source has no posterior draws. |
| 15 | Transfer workflow, the three numbered steps | `src/vangja/time_series.py:634-659` | `idata: az.InferenceData` | ok | The three steps match: declare `tune_method` on the components, fit the long context with a posterior backend, then fit the short series with `idata=base.trace`. The claim that `idata` is the only extra argument is row 1. |
| 16 | Worked examples, Example 1 prose | `src/vangja/components/fourier_seasonality.py:33-40` | `The period of the seasonal pattern in days` | wrong | `period` is in **days**, not the data's own time unit. On monthly data `FourierSeasonality(12, 5)` requests a twelve-day cycle; the yearly cycle the example intends is `period=365.25`. |
| 17 | Worked examples, Example 1 CodeInput #4 | `src/vangja/time_series.py:655-656` | `random_seed: int` | wrong | The block passes neither `random_seed` (required for every fit) nor `target_accept` (NUTS only). |
| 18 | Worked examples, Example 2 CodeInput #5 | `src/vangja/datasets/synthetic.py:34-39` | `-> tuple[pd.DataFrame, list[dict[str, Any]]]` | wrong | `generate_multi_store_data()` returns a `(DataFrame, list[dict])` tuple. The printed block passes the tuple to `fit` and fails with `AttributeError: 'tuple' object has no attribute 'reset_index'`; unpack it first. |
| 19 | Worked examples, Example 3 CodeInput #6 | `src/vangja/time_series.py:655-656` | `target_accept: float` | wrong | The block starts a four-chain NUTS fit with no seed, no `target_accept` and no explicit supported backend. As a plain script it also trips PyMC's multiprocessing bootstrapping guard because it has no `__main__` guard. |
| 20 | Performance and benchmarking | `fixed_case_studies/paper_tables/build.py:1556-1556` | `def build_in_memory` | stale | The placeholder is replaced by committed-artifact generation: `fixed_case_studies/jss_paper/build.py` emits the two benchmark tables and the claims draft from the sealed bundles. No number is pending and no per-unit results tree is read. |
| 21 | Computational details | `pyproject.toml:15-28` | `pymc[nutpie]~=6.4` | stale | The frozen environment is not the manuscript's: it is Python 3.14.7, PyMC 6.4.0, PyTensor 3.3.8, ArviZ 1.3.0, NumPy 2.5.5, pandas 3.0.5, pymc-extras 0.17.0, jax 0.12.1, nutpie 0.16.11, numpyro 0.22.0, and BlackJAX is absent. `fixed_case_studies/jss_paper/generated/jss/computational_details.tex` is generated from the frozen environment, not typed. |

## Reproduced evidence

Each command was run in the worktree at the commit named in `MANIFEST.json`.
The output is the observed tail, not a transcription.

**Lead: the method table omits `svgd`, `asvgd`, `demetropolisz` (rows 2-3).**

```
$ uv run python -c "from vangja.types import Method; import typing; print(sorted(typing.get_args(Method)))"
['advi', 'asvgd', 'demetropolisz', 'fullrank_advi', 'map', 'mapx', 'metropolis', 'nuts', 'svgd']
```

**Lead: BlackJAX is named as a `nuts` backend although `fit` rejects it (row 4).**

```
$ uv run python -c "
import pandas as pd
from vangja import LinearTrend
from vangja.datasets import load_air_passengers
m = LinearTrend(); m.fit(load_air_passengers(), method='nuts', nuts_sampler='blackjax')"
ValueError: Unsupported nuts_sampler 'blackjax'; choose one of ('pymc', 'nutpie', 'numpyro'). ...
```

**Lead: `idata` is not the only additional `fit` argument (row 1).**

```
$ uv run python -c "
import inspect
from vangja import LinearTrend
p = list(inspect.signature(LinearTrend().fit).parameters)[1:]
print(len(p), p)"
22 ['scaler', 'scale_mode', 't_scale_params', 'sigma_sd', 'sigma_pool_type', 'sigma_shrinkage_strength', 'method', 'optimization_method', 'maxiter', 'map_starts', 'n', 'samples', 'tune', 'chains', 'cores', 'nuts_sampler', 'progressbar', 'idata', 'random_seed', 'target_accept', 'include_source_in_target', 'source_data']
```

**Lead: `parametric` is posterior mean/sd, not the MAP mode (row 13).**

```
$ uv run python -c "
import inspect
from vangja.components.fourier_seasonality import FourierSeasonality as F
print(inspect.getdoc(F).split('tune_method')[1].splitlines()[2:4])"
['        - \"parametric\": Use posterior mean/std as new priors', '        - \"prior_from_idata\": Use posterior samples directly']
```

**Lead: Example 2 passes the loader tuple to `fit` (row 18).**

```
$ uv run python -c "
from vangja.datasets import generate_multi_store_data
data = generate_multi_store_data()
print(type(data).__name__, len(data))"
tuple 2
```

**Lead: Example 1 uses a Fourier period that is not in days (row 16).**

```
$ uv run python -c "
import inspect
from vangja.components.fourier_seasonality import FourierSeasonality as F
print([l.strip() for l in inspect.getdoc(F).splitlines() if 'days' in l][:1])"
['The period of the seasonal pattern in days. Common values:']
```

**Lead: the NUTS blocks pass no seed or target acceptance (rows 17, 19).**

```
$ uv run python examples/jss/verify_examples.py --paper /path/to/paper/jss/paper.tex --exec
block 3: fails (returncode 1)
    signature matched: An attempt has been made to start a new process before the
block 6: fails (returncode 1)
    signature matched: An attempt has been made to start a new process before the
```

**Lead: the canonical block clips the forecast out of the plot (row 7).**

```
$ uv run python -c "
import inspect
from vangja import LinearTrend
print(inspect.signature(LinearTrend().plot))"
(future: pandas.DataFrame, series: str = 'series', y_true: pandas.DataFrame | None = None, clip_to_data: bool = True, file_path: pathlib.Path | None = None)
```

**Lead: `predict(horizon=12, freq="MS")` produces no future months (row 6).**

```
$ uv run python -c "import pandas as pd; print(pd.Timedelta(12, 'MS'))"
0 days 00:00:00.012000
```

**Lead: the benchmark section is a placeholder (row 20).** Refuted as a
current-state statement: `fixed_case_studies/jss_paper/build.py --check`
re-derives both JSS tables and all table claims from the sealed bundles, and
`generated/gaps.csv` is empty apart from the named timing gap. The manuscript
placeholder is the thing PAPER must remove.

**Lead: the computational-details versions are stale (row 21).** Reproduced by
`fixed_case_studies/jss_paper/build.py --check`: it re-reads the installed
distributions and the `uv.lock` sha256 and fails on drift.
