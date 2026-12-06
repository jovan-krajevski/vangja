# B-02 — Prior selection for the long-context models

Appendix evidence for the context-model priors consumed by the two
development studies.  This is a **prior** decision: no forecast
horizon entered a model at any point.  (The cached ticker CSV holds
later rows; `stock_frames` truncates every frame strictly before its
origin, and only the truncated frame is used.)

- **Grid commit (pre-registered, before any full sweep):** `ebcd4d6e63de4d4cc69422a5a162d11313af5b40`
- **Run commit (both sweeps):** `8fe0a6d301faf5c85ab66666db0b6b44f7bdd83a`
- **Seed:** 42
- **Manifest:** `fixed_case_studies/prior_selection/MANIFEST.json` (sha256 `45c5beea494bd42f7454b9404997c1062fdfa7c6a3be8d0213bfdabe8c9d4a58`), 32 raw artifacts hashed
- **Environment:** `arviz 1.3.0`, `numpy 2.5.5`, `pandas 3.0.5`, `pymc 6.4.0`, `pytensor 3.3.8`, `scikit-learn 1.9.1`, `vangja 0.3.0`
- **Selection rule:** keep the frozen value unless the best candidate beats it by more than 1 dse (the standard error of the elpd difference); among values within 1 dse prefer the smaller prior scale.
- **Coverage rule:** veto only if prior-predictive coverage < 0.05 (too wide) or > 0.95 (too tight); the 0.30-0.60 band is a diagnostic target, not a veto.

## Procedure

For every parameter, in this order: prior-predictive coverage (400
draws, mapx graph fit), ADVI (`n=20000`, `samples=2000`) PSIS-LOO
screening on the training windows, small-NUTS verification
(`samples=300`, `tune=300`, 2 chains, nutpie) of the screening
table's top two **plus the current anchor**, then
`bayesian.recommend` on the NUTS table (ADVI table only if the
verification failed, disclosed below) and `write_selection_report`.
The NUTS step runs on the primary origin only; the screening pools
all origins.

## Commands

```bash
cd /home/jovan/repos/vangja/.pi/state/worktrees/T-009 && VANGJA_PROGRESS_FILE=/home/jovan/repos/vangja/.pi/state/worktrees/T-009/fixed_case_studies/prior_selection/results_prior_selection/progress_stocks.json OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" uv run python fixed_case_studies/prior_selection/run.py --study stocks
cd /home/jovan/repos/vangja/.pi/state/worktrees/T-009 && VANGJA_PROGRESS_FILE=/home/jovan/repos/vangja/.pi/state/worktrees/T-009/fixed_case_studies/prior_selection/results_prior_selection/progress_smart_home.json OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" uv run python fixed_case_studies/prior_selection/run.py --study smart_home
```

## Watchdog grace (measured inter-tick gap)

A sweep is queued with `noProgressMinutes=60`,
not 30, because `run.py` ticks progress once per parameter block
(coverage + every ADVI fit + the small-NUTS fits).  The measured gaps are:

| run | gap | source |
|---|---:|---|
| `stocks` sweep (`E-0006`) | 193.3 s | `/home/jovan/repos/vangja/.pi/state/local/E-0006/attempt-1.log:1616` (driver's own report) |
| `smart_home` sweep (`E-0007`) | 58.1 s | `/home/jovan/repos/vangja/.pi/state/local/E-0007/attempt-1.log:120` (driver's own report) |
| `E-0005` failed cold-cache first block | 838.9 s | `/home/jovan/repos/vangja/.pi/state/local/E-0005/attempt-1.log:412` (first block's elapsed time) |

The worst observed block is 838.9 s, so the 3600-second grace is a factor of 4.29 over it.  `E-0005` completed one block
(the 838.9 s start -> first tick gap) and was OOM-killed later at 4.8 GB
anonymous RSS (E-0005 experiment evidence: OOM killer 04:28:14 UTC,
python3 pid 1370 at 4.8 GB).  The memory guard added
afterwards re-execs at the mark and resumes from the fit cache
(`7e37a75`), which is why the completed sweeps did not repeat that growth
and stayed under the grace; the grace itself was not exercised by a false
stall.

The `recommendation_*.json` files in this bundle were regenerated at
`8fe0a6d` from the fit cache, so their own
`progress_ticks.max_inter_tick_s` (stocks 24.2 s, smart_home 3.9 s) measure a cache-hit
replay, not the sweep; they are not the number that justifies the
grace.

## Candidate grids and why

The grids are in `fixed_case_studies/prior_selection/grids.py` at the
grid commit above.  Every grid contains the **T-008 frozen value at
pre-registration** (the factory default at `64cd28f`) and at least one
smaller and one larger value; values are log-spaced around that anchor
(Prophet's defaults on a y scaled to approximately [-1, 1]).  The anchor
is the pre-registration value, not the post-freeze factory default: after
the freeze `smart_home:beta_sd` is 1.0, the grid minimum, and a grid may
not be re-touched after results were viewed (AC2).  `sigma_sd` is out of
scope: it is a likelihood scale refit for every target and never enters
the transferred prior.

### `stocks` grid

| parameter | current | candidates |
|---|---:|---|
| `delta_sd` | 0.05 | 0.01, 0.05, 0.1, 0.25 |
| `intercept_sd` | 5.0 | 1.0, 2.5, 5.0, 10.0 |
| `slope_sd` | 5.0 | 1.0, 2.5, 5.0, 10.0 |
| `weekly_beta_sd` | 5.0 | 2.5, 5.0, 10.0 |
| `yearly_beta_sd` | 5.0 | 2.5, 5.0, 10.0 |

### `smart_home` grid

| parameter | current | candidates |
|---|---:|---|
| `beta_sd` | 1.5 | 1.0, 1.5, 2.5, 5.0 |
| `intercept_sd` | 0.1 | 0.05, 0.1, 0.25, 0.5 |

## Training windows (no test horizon)

### `stocks` — 24 windows

| window | rows | min ds | max ds | bound | strictly before | source sha256 |
|---|---:|---|---|---|---|---|
| 2013-01-01 | 1005 | 2009-01-05 | 2012-12-31 | 2013-01-01 | True | `7beae2584c75e45b…` |
| 2013-02-01 | 1006 | 2009-02-03 | 2013-01-31 | 2013-02-01 | True | `7beae2584c75e45b…` |
| 2013-03-01 | 1006 | 2009-03-03 | 2013-02-28 | 2013-03-01 | True | `7beae2584c75e45b…` |
| 2013-04-01 | 1003 | 2009-04-03 | 2013-03-28 | 2013-04-01 | True | `7beae2584c75e45b…` |
| 2013-05-01 | 1005 | 2009-05-04 | 2013-04-30 | 2013-05-01 | True | `7beae2584c75e45b…` |
| 2013-06-01 | 1006 | 2009-06-03 | 2013-05-31 | 2013-06-01 | True | `7beae2584c75e45b…` |
| 2013-07-01 | 1004 | 2009-07-06 | 2013-06-28 | 2013-07-01 | True | `7beae2584c75e45b…` |
| 2013-08-01 | 1006 | 2009-08-03 | 2013-07-31 | 2013-08-01 | True | `7beae2584c75e45b…` |
| 2013-09-01 | 1005 | 2009-09-03 | 2013-08-30 | 2013-09-01 | True | `7beae2584c75e45b…` |
| 2013-10-01 | 1004 | 2009-10-05 | 2013-09-30 | 2013-10-01 | True | `7beae2584c75e45b…` |
| 2013-11-01 | 1006 | 2009-11-03 | 2013-10-31 | 2013-11-01 | True | `7beae2584c75e45b…` |
| 2013-12-01 | 1005 | 2009-12-03 | 2013-11-29 | 2013-12-01 | True | `7beae2584c75e45b…` |
| 2014-01-01 | 1006 | 2010-01-04 | 2013-12-31 | 2014-01-01 | True | `7beae2584c75e45b…` |
| 2014-02-01 | 1006 | 2010-02-03 | 2014-01-31 | 2014-02-01 | True | `7beae2584c75e45b…` |
| 2014-03-01 | 1006 | 2010-03-03 | 2014-02-28 | 2014-03-01 | True | `7beae2584c75e45b…` |
| 2014-04-01 | 1005 | 2010-04-05 | 2014-03-31 | 2014-04-01 | True | `7beae2584c75e45b…` |
| 2014-05-01 | 1006 | 2010-05-03 | 2014-04-30 | 2014-05-01 | True | `7beae2584c75e45b…` |
| 2014-06-01 | 1005 | 2010-06-03 | 2014-05-30 | 2014-06-01 | True | `7beae2584c75e45b…` |
| 2014-07-01 | 1004 | 2010-07-06 | 2014-06-30 | 2014-07-01 | True | `7beae2584c75e45b…` |
| 2014-08-01 | 1006 | 2010-08-03 | 2014-07-31 | 2014-08-01 | True | `7beae2584c75e45b…` |
| 2014-09-01 | 1004 | 2010-09-03 | 2014-08-29 | 2014-09-01 | True | `7beae2584c75e45b…` |
| 2014-10-01 | 1005 | 2010-10-04 | 2014-09-30 | 2014-10-01 | True | `7beae2584c75e45b…` |
| 2014-11-01 | 1006 | 2010-11-03 | 2014-10-31 | 2014-11-01 | True | `7beae2584c75e45b…` |
| 2014-12-01 | 1004 | 2010-12-03 | 2014-11-28 | 2014-12-01 | True | `7beae2584c75e45b…` |

### `smart_home` — 2 windows

| window | rows | min ds | max ds | bound | strictly before | source sha256 |
|---|---:|---|---|---|---|---|
| 2016-04-01 | 1186 | 2013-01-01 | 2016-03-31 | 2016-04-01 | True | `e89f9dbbea35f9ab…` |
| 2016-07-01 | 1277 | 2013-01-01 | 2016-06-30 | 2016-07-01 | True | `0ae7bdbc8ea87eec…` |

## Per-parameter evidence and decisions

### `stocks`

#### `delta_sd` — recommended **0.05** (current 0.05; from `nuts_verification`)

Decision (`bayesian.recommend`, 1 dse rule): frozen value 0.05 is z=0.00 dse from the best (0.05, elpd=2735.07), inside the 1.0 dse threshold; no evidence to change.

**Prior-predictive coverage** (`coverage_stocks_delta_sd.csv`, sha256 `18f3fe4437102f22efe54d02b3fb082890f82d7341d0032956ed3b5042cdf9e5`)

| delta_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 0.0100 | 0.0809 | too wide | False |
| 0.0500 | 0.0804 | too wide | False |
| 0.1000 | 0.0797 | too wide | False |
| 0.2500 | 0.0804 | too wide | False |

**ADVI + PSIS-LOO screening** (`loo_stocks_delta_sd.csv`, sha256 `1ab9daed7548e5c7414edbd75e58f37973d846a8dd1880b3f5a514aa652f38ac`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| delta_sd=0.01 | -1929.4687 | 174.4352 | 0.0000 | 0.0000 | 169.5417 | 46 |
| delta_sd=0.05 | -28199.2584 | 439.4177 | -26269.7897 | 274.5460 | 106.4624 | 46 |
| delta_sd=0.1 | -35030.0855 | 514.7036 | -33100.6168 | 350.6365 | 166.0631 | 46 |
| delta_sd=0.25 | -40832.9434 | 586.6327 | -38903.4747 | 422.5727 | 167.3318 | 46 |

**Small-NUTS verification** (`nuts_stocks_delta_sd.csv`, sha256 `b922436501a8c0e6a603ea82eb89d93513db242668d7fb351a1aeb656a32eb0a`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| delta_sd=0.05 | 2735.0660 | 29.8384 | 0.0000 | 0.0000 | 26.1265 | 46 |
| delta_sd=0.01 | 2714.5197 | 29.6495 | -20.5463 | 4.6751 | 28.9531 | 46 |

#### `intercept_sd` — recommended **2.5** (current 5.0; from `nuts_verification`)

Decision (`bayesian.recommend`, 1 dse rule): best candidate by PSIS-LOO: 2.5 (elpd=2734.42); the frozen value 5.0 is z=1.46 dse behind, beyond the 1.0 dse threshold.

**Prior-predictive coverage** (`coverage_stocks_intercept_sd.csv`, sha256 `bfe539e1a2d917918f5a0e5c8590e240d035a8eec0842f24712c6a56dbda849a`)

| intercept_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 1.0000 | 0.1442 | too wide | False |
| 2.5000 | 0.1140 | too wide | False |
| 5.0000 | 0.0804 | too wide | False |
| 10.0000 | 0.0473 | too wide | True |

**ADVI + PSIS-LOO screening** (`loo_stocks_intercept_sd.csv`, sha256 `71a045ee7039bb65111a17eaf13bf7a9ca8f84ab240d14abc7e7f9da2a4ebd96`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| intercept_sd=5.0 | -28199.2584 | 439.4177 | 0.0000 | 0.0000 | 1586.2309 | 46 |
| intercept_sd=2.5 | -28200.9329 | 439.4429 | -1.6745 | 0.0396 | 187.9289 | 46 |
| intercept_sd=1.0 | -28212.4195 | 439.6132 | -13.1612 | 0.2539 | 184.2387 | 46 |

**Small-NUTS verification** (`nuts_stocks_intercept_sd.csv`, sha256 `1ad5d85d41612ba575cc19f00ad58b0f249e40a353721ba5f7e14683b0cc541e`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| intercept_sd=2.5 | 2734.4220 | 29.7562 | 0.0000 | 0.0000 | 27.3242 | 46 |
| intercept_sd=5.0 | 2733.6332 | 29.7355 | -0.7888 | 0.5406 | 28.1994 | 46 |

#### `slope_sd` — recommended **5.0** (current 5.0; from `nuts_verification`)

Decision (`bayesian.recommend`, 1 dse rule): frozen value 5.0 is z=0.30 dse from the best (10, elpd=2735.22), inside the 1.0 dse threshold; no evidence to change.

**Prior-predictive coverage** (`coverage_stocks_slope_sd.csv`, sha256 `690c4321a0a11e5aee50913ac31deb50794b619d1ed2916cc9c22949db442a06`)

| slope_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 1.0000 | 0.0807 | too wide | False |
| 2.5000 | 0.0824 | too wide | False |
| 5.0000 | 0.0804 | too wide | False |
| 10.0000 | 0.0680 | too wide | False |

**ADVI + PSIS-LOO screening** (`loo_stocks_slope_sd.csv`, sha256 `0e719c8b3e87719c483f3d7831ec33e0b6b02b85eae680d28a9b4ec25f5caea6`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| slope_sd=10.0 | -28198.6708 | 439.4117 | 0.0000 | 0.0000 | 181.1622 | 46 |
| slope_sd=5.0 | -28199.2584 | 439.4177 | -0.5876 | 0.0150 | 142.0120 | 46 |
| slope_sd=2.5 | -28201.6243 | 439.4428 | -2.9534 | 0.0584 | 165.5331 | 46 |
| slope_sd=1.0 | -28218.4839 | 439.6208 | -19.8131 | 0.3472 | 166.4539 | 46 |

**Small-NUTS verification** (`nuts_stocks_slope_sd.csv`, sha256 `eb98c8c59804f524d3566b7a63293a4859db64d373d24a57839944ef17fec760`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| slope_sd=10.0 | 2735.2190 | 29.9079 | 0.0000 | 0.0000 | 29.7337 | 46 |
| slope_sd=5.0 | 2735.0660 | 29.8384 | -0.1530 | 0.5146 | 26.0882 | 46 |

#### `weekly_beta_sd` — recommended **5.0** (current 5.0; from `nuts_verification`)

Decision (`bayesian.recommend`, 1 dse rule): frozen value 5.0 is z=0.00 dse from the best (5, elpd=2735.07), inside the 1.0 dse threshold; no evidence to change.

**Prior-predictive coverage** (`coverage_stocks_weekly_beta_sd.csv`, sha256 `cbd24f42916209d92b5177d6a276d2e4a1d23ed8dfc53088976c2e004ab21cce`)

| weekly_beta_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 2.5000 | 0.0903 | too wide | False |
| 5.0000 | 0.0804 | too wide | False |
| 10.0000 | 0.0608 | too wide | False |

**ADVI + PSIS-LOO screening** (`loo_stocks_weekly_beta_sd.csv`, sha256 `8f82c26a98c7e94a35c08ee013158fdc25a4c4db59766787bf9f1a58c95b8d6e`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| weekly_beta_sd=10.0 | -28197.7278 | 439.3916 | 0.0000 | 0.0000 | 161.4631 | 46 |
| weekly_beta_sd=5.0 | -28199.2584 | 439.4177 | -1.5306 | 0.0496 | 103.3315 | 46 |
| weekly_beta_sd=2.5 | -28205.4288 | 439.5230 | -7.7011 | 0.2365 | 161.2622 | 46 |

**Small-NUTS verification** (`nuts_stocks_weekly_beta_sd.csv`, sha256 `8426a24ada3ec5c6b72a57a59ef560b22f62ac3beaf2f352b59bc416f52d637f`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| weekly_beta_sd=5.0 | 2735.0660 | 29.8384 | 0.0000 | 0.0000 | 25.5811 | 46 |
| weekly_beta_sd=10.0 | 2735.0349 | 29.8616 | -0.0311 | 1.0338 | 28.8029 | 46 |

#### `yearly_beta_sd` — recommended **5.0** (current 5.0; from `nuts_verification`)

Decision (`bayesian.recommend`, 1 dse rule): frozen value 5.0 is z=0.00 dse from the best (5, elpd=2735.07), inside the 1.0 dse threshold; no evidence to change.

**Prior-predictive coverage** (`coverage_stocks_yearly_beta_sd.csv`, sha256 `88767bcab314b8e5de197c2f6db576bb743cd682da1f0ebfb21cb07eefbf8677`)

| yearly_beta_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 2.5000 | 0.1035 | too wide | False |
| 5.0000 | 0.0804 | too wide | False |
| 10.0000 | 0.0530 | too wide | False |

**ADVI + PSIS-LOO screening** (`loo_stocks_yearly_beta_sd.csv`, sha256 `fceff09ac579084e7b60ca33ab0d3d2960b890ee1d5270d6a52acb14d8875a4e`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| yearly_beta_sd=2.5 | -28195.2239 | 439.4068 | 0.0000 | 0.0000 | 168.8432 | 46 |
| yearly_beta_sd=5.0 | -28199.2584 | 439.4177 | -4.0345 | 0.0970 | 103.9727 | 46 |
| yearly_beta_sd=10.0 | -28200.2857 | 439.4208 | -5.0618 | 0.1199 | 161.5515 | 46 |

**Small-NUTS verification** (`nuts_stocks_yearly_beta_sd.csv`, sha256 `65fbdc3705b33d2557ea5bec6223f66584f38f30c8edf7f936e947853bb0fd7a`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| yearly_beta_sd=5.0 | 2735.0660 | 29.8384 | 0.0000 | 0.0000 | 25.6251 | 46 |
| yearly_beta_sd=2.5 | 2734.9208 | 29.8425 | -0.1452 | 0.5021 | 28.6474 | 46 |

### `smart_home`

#### `beta_sd` — recommended **1.0** (current 1.5; from `nuts_verification`)

Decision (`bayesian.recommend`, 1 dse rule): best candidate by PSIS-LOO: 1 (elpd=1237.02); the frozen value 1.5 is z=4.01 dse behind, beyond the 1.0 dse threshold.

**Prior-predictive coverage** (`coverage_smart_home_beta_sd.csv`, sha256 `fa2a80ea1ac87b269538a752c833659058067af9dd95ee7c064839998abe9954`)

| beta_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 1.0000 | 0.6061 | too tight | False |
| 1.5000 | 0.4382 | target | False |
| 2.5000 | 0.2775 | too wide | False |
| 5.0000 | 0.1423 | too wide | False |

**ADVI + PSIS-LOO screening** (`loo_smart_home_beta_sd.csv`, sha256 `9dece9d8616bf80b6c4e28888408c82d000703bde7df8bc5612243cc9687d805`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| beta_sd=1.0 | 1894.4371 | 40.3280 | 0.0000 | 0.0000 | 6.0069 | 12 |
| beta_sd=1.5 | 1894.1789 | 40.3268 | -0.2582 | 0.0018 | 6.0221 | 12 |
| beta_sd=2.5 | 1894.0462 | 40.3261 | -0.3909 | 0.0027 | 9.5298 | 12 |
| beta_sd=5.0 | 1893.9901 | 40.3258 | -0.4469 | 0.0031 | 9.3176 | 12 |

**Small-NUTS verification** (`nuts_smart_home_beta_sd.csv`, sha256 `cf054fe2d731f28c2cf03e36763b8905ab4b6ce1684df5f8779016d88c870a39`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| beta_sd=1.0 | 1237.0169 | 29.2427 | 0.0000 | 0.0000 | 1.1941 | 12 |
| beta_sd=1.5 | 1236.5485 | 29.2721 | -0.4684 | 0.1168 | 1.2133 | 12 |

#### `intercept_sd` — recommended **0.1** (current 0.1; from `nuts_verification`)

Decision (`bayesian.recommend`, 1 dse rule): frozen value 0.1 is z=0.00 dse from the best (0.1, elpd=1236.55), inside the 1.0 dse threshold; no evidence to change.

**Prior-predictive coverage** (`coverage_smart_home_intercept_sd.csv`, sha256 `558d0f34cd6b3d155f63861d0001674dd11a6065c60220a057ee51e373e2e6c9`)

| intercept_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 0.0500 | 0.4382 | target | False |
| 0.1000 | 0.4382 | target | False |
| 0.2500 | 0.4380 | target | False |
| 0.5000 | 0.4367 | target | False |

**ADVI + PSIS-LOO screening** (`loo_smart_home_intercept_sd.csv`, sha256 `083bbab58fad2b0670b954a6b2fd0cada4bdfd1f0baa759b9cf63bf743d02961`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| intercept_sd=0.05 | 1901.9415 | 40.3798 | 0.0000 | 0.0000 | 9.6699 | 12 |
| intercept_sd=0.1 | 1894.1789 | 40.3268 | -7.7627 | 0.1580 | 6.0673 | 12 |
| intercept_sd=0.25 | 1890.5575 | 40.3055 | -11.3840 | 0.2095 | 9.6426 | 12 |
| intercept_sd=0.5 | 1889.9596 | 40.3009 | -11.9819 | 0.2167 | 9.6365 | 12 |

**Small-NUTS verification** (`nuts_smart_home_intercept_sd.csv`, sha256 `16b808a3e92f6679e4331d605878d347ace7bc58a3f87d2e241a605abe309a34`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| intercept_sd=0.1 | 1236.5485 | 29.2721 | 0.0000 | 0.0000 | 1.1848 | 12 |
| intercept_sd=0.05 | 1236.4969 | 29.2921 | -0.0516 | 0.1849 | 3.4803 | 12 |

## Selection rule: the pre-registered dse rule (implementation corrected)

The pre-registered rule (`HYPERPARAMETER_SELECTION.md` §2.2,
`prior_selection/README.md` step 5) says: keep the frozen value when the
best candidate beats it by **less than 1 dse** (one standard error of the
elpd difference); among values within 1 dse prefer the smaller scale;
otherwise take the best.

The first-pass bundle (`54b070e`) applied that threshold as **1.0 raw
elpd unit**: `bayesian.recommend` compared `elpd_diff` directly and never
divided by the candidate's `dse` (ledger finding **F-003**, review
RV-009 F1).  The unit bug was corrected so the implementation matches the
pre-registered text; the **grids, the coverage veto and the rule text were
not edited**, and no fit was re-run to change a decision — every decision
below is recomputed from the same recorded tables.

Two decisions changed and both were the frozen T-008 values:
`stocks:intercept_sd` 5.0 -> 2.5 (current is 1.46 dse from the best) and
`smart_home:beta_sd` 1.5 -> 1.0 (4.01 dse).  The T-008 development
artifacts are therefore **superseded**: both studies' development stages
are re-run with a new `--run-id` (never the confirmation stage) and
`PROGRESS.md` is regenerated by `leaderboard.py`.  The supersession is
disclosed in the PR with the new run manifest path and SHA-256.

**Operating characteristics (a 1 dse cut is a convention, not a
significance test).**  `z=1.46` (`stocks:intercept_sd`) is a
normal-theory restatement: about 0.071 one-sided, and 0.159 one-sided
per decision is the tail the `z>1` cut selects.  Seven decisions give a
nominal ~1.1 changes under a null *if they were independent*; they share
one anchor series and a few hundred draws, so the expected count is
illustrative, not a calibrated rate.  The two changed values are
therefore reported as a protocol decision (D-009: apply the
pre-registered rule) and not as proof that the T-008 value was wrong.
'Best' below means the best among the **verified** candidates (screening
top two plus the current anchor): ADVI's top-1 disagrees with the NUTS
top-1 for 5 of 7 parameters (`advi-vs-nuts-rank-probe.txt` in the PR
evidence), so the verified set is ADVI-chosen even though the decision
is taken from the NUTS table.

**The anchor row is not reproducible across tables.**  The same T-008
prior vector (intercept/slope/yearly/weekly 5.0, delta 0.05) is the
`delta_sd=0.05` anchor at elpd 2735.066 in `nuts_stocks_delta_sd.csv` and
the `intercept_sd=5.0` anchor at 2733.633 in
`nuts_stocks_intercept_sd.csv` — a 1.43-nat difference, about 2.6x the
0.541 dse that sets the `intercept_sd` margin.  The four other stocks
anchors and both smart_home anchors are byte-identical across their
tables.  The within-table paired difference is 0.789 +- 0.541 (z=1.46);
at the replicated anchor level the gap is 0.644 nat (1.19 dse).  Both
exceed the 1-dse cut, but if the replicated level is the current value's
own elpd then the current becomes the best candidate and the rule keeps
it, so which candidate is best is **not resolved by the committed
material**; a re-fit of the two anchor cells would settle it.  The
recorded table keeps `stocks:intercept_sd=2.5` with a **1.2-1.5 dse**
margin, reported as a protocol decision rather than a reproducible
1.46-dse result.  The 600-draw NUTS verification stores no convergence
record, so the discrepancy cannot be attributed from the bundle; the
human merge decision is asked to accept this narrow claim or require the
re-fit.

**Rule reading at a collision.**  The frozen text says both 'keep the
frozen value when the best beats it by less than 1 dse' and 'among values
within 1 dse prefer the smaller scale', which can collide when the frozen
value is neither the best nor preferred.  The implementation keeps the
frozen value in that case (`fixed_case_studies/hyperparams/bayesian.py:409-415`);
this is the reading used here and it matters for `yearly_beta_sd` and
`smart_home:intercept_sd`, which the stricter reading would move.

The distance of each frozen value from its table's best is:

| study | parameter | recommended | current | best | elpd gap (current-best) | dse | z (dse) |
|---|---|---:|---:|---:|---:|---:|---:|
| `stocks` | `delta_sd` | 0.05 | 0.05 | 0.05 | 0.0000 | 0.0000 | 0.000 |
| `stocks` | `intercept_sd` | 2.5 | 5.0 | 2.5 | -0.7888 | 0.5406 | 1.459 |
| `stocks` | `slope_sd` | 5.0 | 5.0 | 10.0 | -0.1530 | 0.5146 | 0.297 |
| `stocks` | `weekly_beta_sd` | 5.0 | 5.0 | 5.0 | 0.0000 | 0.0000 | 0.000 |
| `stocks` | `yearly_beta_sd` | 5.0 | 5.0 | 5.0 | 0.0000 | 0.0000 | 0.000 |
| `smart_home` | `beta_sd` | 1.0 | 1.5 | 1.0 | -0.4684 | 0.1168 | 4.009 |
| `smart_home` | `intercept_sd` | 0.1 | 0.1 | 0.1 | 0.0000 | 0.0000 | 0.000 |

The pre-fix reading recorded in the first-pass bundle
(`54b070e`) differs for:

- `smart_home:beta_sd`: 1.5 -> 1.0
- `stocks:intercept_sd`: 5.0 -> 2.5

The pseudo-BMA `weight` column of `scoring.loo_table` is **not published**:
its Bayesian bootstrap treats pointwise elpd from the overlapping
monthly-origin windows as independent, so it is pseudo-replicated.  No
decision uses it (the rule uses `elpd`, `elpd_diff` and `dse` only).

## Frozen values

| study | parameter | T-008 value | recommended | changed |
|---|---|---:|---:|---|
| `stocks` | `delta_sd` | 0.05 | 0.05 | no |
| `stocks` | `intercept_sd` | 5.0 | 2.5 | yes |
| `stocks` | `slope_sd` | 5.0 | 5.0 | no |
| `stocks` | `weekly_beta_sd` | 5.0 | 5.0 | no |
| `stocks` | `yearly_beta_sd` | 5.0 | 5.0 | no |
| `smart_home` | `beta_sd` | 1.5 | 1.0 | yes |
| `smart_home` | `intercept_sd` | 0.1 | 0.1 | no |

The recommended values are the factory defaults in
`fixed_case_studies/stocks/runner.py:build_source_model` and
`fixed_case_studies/smart_home/runner.py:build_temp_model`;
`tests/test_prior_selection.py::test_factory_defaults_match_recommendation`
fails if they drift.

## Supersession of the T-008 development artifacts

A recommended value differs from the T-008 development run: `smart_home:beta_sd`, `stocks:intercept_sd`.  The affected studies' development stages were re-run with a new `--run-id` (no confirmation stage ever selected); the run manifests and their SHA-256 are recorded below and in `RECOMMENDATION.json:supersession`, and `PROGRESS.md` was regenerated by `leaderboard.py`.

| study | run id | manifest | sha256 | status | ok | commit |
|---|---|---|---|---|---|---|
| `smart_home` | `t009-supersede-smart-home` | `fixed_case_studies/results/pipeline/t009-supersede-smart-home/manifest.json` | `2eae8182cbe33a31e8769773987f711812d7fca849efcdd0f836f4af525b9ad6` | finished | True | `258a39155ce5` |
| `stocks` | `t009-supersede-stocks` | `fixed_case_studies/results/pipeline/t009-supersede-stocks/manifest.json` | `54f85c7281810114e0cf1c78b546d9eaab953f4ea53bcd14925f542920ad9a6d` | finished | True | `258a39155ce5` |

Executed stages (each manifest):

- `smart_home` (t009-supersede-smart-home): `main` finished (exit 0, 26.6 s), `baselines` finished (exit 0, 13.9 s), `report` finished (exit 0, 4.4 s), `leaderboard` finished (exit 0, 2.2 s). Progress: `baselines` finished 3/3, `leaderboard` finished None/None, `main` finished 33/33, `report` finished None/None.
- `stocks` (t009-supersede-stocks): `development` finished (exit 0, 9178.4 s), `baselines` finished (exit 0, 5608.0 s), `report` finished (exit 0, 11.2 s), `leaderboard` finished (exit 0, 2.1 s). Progress: `baselines` finished 24/24, `development` finished 192/192, `leaderboard` finished None/None, `report` finished None/None.

`PROGRESS.md` sha256 `f2803f9948d048e84bdbcedd4ab1efab87ca57fa2cbe3c439a11ea234085595e` (generated by `fixed_case_studies/leaderboard.py`; never hand-edited).  No confirmation stage ran: `False`.

The superseded T-008 artifacts (`.pi/artifacts/E-0004`) are not deleted; they remain the record of the prior development run.  The new run is the evidence the protocol cites.

**Downstream development effect (not a selection criterion).**  The regenerated leaderboard moves several stocks configs: `main` 1.251 -> 1.255, `seasonal_reg_on` 1.200 -> 1.251, `trend_reg_off` 1.298 -> 1.370, `tight_fs_shrinkage` 1.193 -> 1.201, `transfer_only` 1.230 -> 1.226; smart_home `main` 0.852 -> 0.851.  Those numbers are the committed `PROGRESS.md` (sha256 `f2803f9948d048e84bdbcedd4ab1efab87ca57fa2cbe3c439a11ea234085595e`) and the full diff is in the PR evidence; they are disclosed for direction, not used to revisit the prior decision.

## Sensitivity (recorded, NOT run)

README section 6 calls for a +/-1-step full-study sensitivity on
development origins only.  That is a separate follow-up; the exact
commands are recorded here so it can be run without re-selecting:

```bash
# stocks: vary each selected context prior by one grid step, e.g.
uv run python fixed_case_studies/run_pipeline.py --study stocks --profile full \
    --run-id t009-sensitivity-stocks
# after editing only the factory defaults for the sensitivity run
uv run python fixed_case_studies/leaderboard.py
```

Never re-select on the sensitivity or on confirmation data.

## Limitations

- The context prior is selected on a finite training window; the
  transferred prior is a posterior, not a calibrated predictive
  distribution, so its misspecification propagates to every target.
- The prior-predictive coverage is one 400-draw realisation on the
  primary window.  With 400 draws its Monte-Carlo standard error near
  the 5 % veto is about sqrt(0.05 * 0.95 / 400) = 0.011, so
  `stocks:intercept_sd=10.0` at 0.0473 is **not distinguishable** from
  the 0.05 floor.  The veto removed it from the LOO stage; that decision
  is retained and disclosed, not re-litigated here.
- **Coverage is driven by the level prior, not the product tail.**  The
  tables measure it: `intercept_sd` 10.0 -> 1.0 moves coverage
  0.0473 -> 0.1442, `yearly_beta_sd` 10.0 -> 2.5 moves 0.0530 -> 0.1035,
  while `delta_sd` across its full 25x range moves 0.0809 -> 0.0804 and
  `slope_sd` 10 -> 1 moves 0.0680 -> 0.0807.  Coverage is therefore a
  diagnostic for the level/amplitude priors and **cannot screen
  `delta_sd` or `slope_sd`**; the 0.30-0.60 band is unattainable for
  every multiplicative-stocks candidate, so the veto is a
  gross-divergence guard, not a per-candidate calibration check.  The
  earlier 'heavy-tailed product' explanation was asserted, not measured;
  this is the measured version.
- The stocks screening windows overlap heavily (monthly origins,
  1460-day windows), so the pooled screening `dse` is pseudo-replicated
  and optimistic.  The NUTS verification runs on the primary origin
  only: `screening_origins` is 24 (stocks) / 2 (smart_home), while
  `verification_origins` is 1 for every parameter.
- The `weight` column of `scoring.loo_table` is **not published** in
  these tables.  Its pseudo-BMA bootstrap treats pointwise elpd from
  the overlapping monthly-origin windows as independent, so it is
  pseudo-replicated; no decision uses it (the rule uses `elpd`,
  `elpd_diff` and `dse` only).  It is still computed internally for
  the model-averaging helpers that need it.
- The tables do not record Pareto-khat or NUTS convergence diagnostics
  (R-hat/ESS/divergences): `verify_top_k` keeps only the LOO table.
  That is a known gap, so **the direction of risk is not established**:
  it is not known whether the 600 draws over- or under-state the
  differences; the record is disclosed rather than called conservative.
- **`PSIS-LOO` may be the raw lppd fallback.**  `scoring.loo_elpd_i`
  falls back silently to the uncorrected pointwise lppd when `model.loo()`
  is unavailable (`fixed_case_studies/hyperparams/scoring.py:40-48`),
  and no flag is stored, so a table labelled PSIS-LOO could be the
  fallback.  The fallback favours larger scales and both changed values
  go smaller, but this is disclosed, not corrected.
- The ADVI screening is mean-field and its ranking is not reliable
  (for `stocks:delta_sd` it reverses the NUTS order).  Its only role is
  to pick the top two for NUTS; every recommendation here comes from
  the NUTS table, and no verification failed (`fallbacks: {}`).
- **The veto has rounding-level leverage.**  `stocks:intercept_sd=10.0`
  (coverage 0.0473) and `stocks:yearly_beta_sd=10.0` (0.0530) are both
  within ~0.25 MC SE of the 0.05 floor, but only the former was vetoed.
  Excluding 10.0 is what leaves 2.5 as the best verified candidate, so
  the `stocks:intercept_sd=2.5` recommendation is **conditional on that
  veto**; admitting 10.0 would re-open which candidate is best.  The
  threshold was not edited after the tables were viewed (AC2).
- **The selection windows are not independent.**  The stocks origins are
  monthly and their 1460-day context windows overlap heavily; the two
  smart_home cutoffs overlap too.  The pooled screening `dse` is
  pseudo-replicated and the report makes no independence claim; the NUTS
  verification uses one window per parameter.
- **The 0.30-0.60 coverage band is unattainable for the stocks model.**
  Every candidate in every stocks grid has coverage 0.047-0.144, and the
  level prior is what moves it (see the measured coverage bullet), so
  coverage here is a gross-divergence guard, not per-candidate
  calibration; no selected stocks value is calibrated by it.
- **The fit cache has no code or anchor fingerprint.**  The cache key
  encodes the data fingerprint, settings, seed, parameter, value and
  origin, but not the source-model code or the anchor prior vector.
  All cached cells postdate the last code change that affects them
  (`e490bd3`; the earliest entry is after it), which is an inference from
  the cache metadata, not a proof of no mixed regime.  In particular the
  documented re-run at this head would not reproduce the recorded run: the
  factories now default to the recommended values, and a cache hit on
  `yearly_beta_sd` (for example) would silently reuse a cell fitted with
  the T-008 `intercept_sd=5.0` anchor under the head model's
  `intercept_sd=2.5`.  The bundle is reproducible only at run commit
  `8fe0a6d`; `run_commit` names the bundle regeneration commit, not each
  fit's commit.
- The raw tables stay gitignored; this report and the manifest are the
  committed evidence (known B-11 provenance gap).  The supersession run
  manifests are likewise recorded by path + SHA-256 rather than committed.

## Review record (answer set, AC7)

The committed record of every reviewer requirement and its disposition.
The full reviewer sessions and the verdict on this head are in the PR
body; this section is the durable copy the appendix cites.

### Methodologist

**RV-009 / RV-010 items.**  Review: RV-009 methodologist pass on PR-009 (session a1), repeated by RV-010 item 4 on PR-010.  Verdict when the answers were written: `changes_required`.

| # | requirement | disposition | answer |
|---|---|---|---|
| 1 | re-estimate coverage with >= 4000 draws | declined with disclosure | Re-deciding the 0.05 veto after the tables were viewed is forbidden by AC2 (no coverage-threshold or veto edit after results).  The Monte-Carlo standard error at 400 draws (0.0109 near the floor) and the rounding-level leverage are stated in the limitations; the stocks:intercept_sd=2.5 recommendation is declared conditional on that veto. |
| 2 | run NUTS on the full eligible grid | declined with disclosure | The frozen README verifies the screening top two plus the current anchor; that step was executed as written.  The report states that 'best' means best among the verified set and that the ADVI top-1 disagrees with the NUTS top-1 for 5 of 7 parameters, so the verified set is ADVI-chosen. |
| 3 | store R-hat/ESS/divergences and replicate on a second window | declined with disclosure | verify_top_k stores only the LOO table, so no NUTS convergence statistic exists to report; the verification is one window per parameter (2 chains x 300 draws).  This is a limitation, not a selection input, and the direction of risk is not established (see the RV-011 record below). |
| 4 | add an anchor-vector/code fingerprint to the fit cache | declined with disclosure (follow-up) | The cache key has no source-model or anchor fingerprint.  All cached cells postdate the last code change that affects them (e490bd3; earliest entry after it), which is an inference from the metadata, not a proof; RV-011 item 5 is the sharper consequence and is answered below.  Adding the fingerprint would invalidate 876 cache cells and needs a ~3 h refit; it is recorded as a follow-up, not applied mid-study. |
| 5 | fix the stale manifest sha in the factory docstrings | fixed | Both docstrings cite the current MANIFEST sha256 and tests/test_prior_selection.py::test_factory_docstrings_cite_the_current_manifest_sha fails if either drifts. |
| 6 | state the overlapping-window and calibration limitations | fixed | The limitations state the overlapping selection windows (pseudo-replicated screening dse), the unattainable 0.30-0.60 band for the multiplicative stocks model, and that the 0.05 floor is not a per-candidate calibration check. |

**RV-011 pre-PR items.**  Review: RV-011 methodologist pre-PR pass on attempt 18 (session in the PR body).  Verdict when the answers were written: `changes_required`.

| # | requirement | disposition | answer |
|---|---|---|---|
| 1 | explain or remove the non-reproducible anchor row | explained and restated; re-fit offered to the human | The same T-008 prior vector is 2735.066 in nuts_stocks_delta_sd.csv and 2733.633 in nuts_stocks_intercept_sd.csv (1.43 nats, ~2.6x the 0.541 dse).  The report states the within-table paired estimate (0.789 +- 0.541), the replicated-anchor gap (0.644 nat, 1.19 dse) and that the margin is 1.2-1.5 dse, not a reproducible 1.46; it also states that the replicated level would make the current candidate best, so the comparison is not resolved by the committed material.  No new fit was run, so the human merge decision is asked to accept the narrow claim or require a re-fit of the two anchor cells. |
| 2 | fix the 0.317 expected-count arithmetic and label the 0.07 as normal-theory | fixed | The report now says 0.159 one-sided per decision (~1.1 over seven if independent), that the seven share one anchor series so the count is illustrative, and that 0.071 is a normal-theory restatement, not a measured tail. |
| 3 | delete or qualify 'the direction of risk is conservative' | fixed | The limitations now say the direction of risk is not established because no R-hat/ESS/divergence record is stored. |
| 4 | replace the asserted heavy-tail mechanism; state that the veto cannot screen delta_sd/slope_sd | fixed | The limitations cite the measured coverage movement: intercept_sd 10->1 0.0473->0.1442, yearly_beta_sd 10->2.5 0.0530->0.1035, delta_sd 0.0809->0.0804 over 25x, slope_sd 10->1 0.0680->0.0807; coverage cannot screen the latter two. |
| 5 | state that the bundle is reproducible only at run commit 8fe0a6d | fixed | The cache limitation now says a head re-run would default the factories to the recommended values while the cache key omits the anchor vector, so a cached yearly_beta_sd cell fitted with intercept_sd=5.0 would be reused for a head model with 2.5; the bundle is reproducible only at 8fe0a6d. |
| 6 | record that PSIS-LOO may be the raw lppd fallback | fixed | The limitations quote scoring.loo_elpd_i's silent fallback to the uncorrected pointwise lppd and state that the fallback favours larger scales while both changed values go smaller. |

### Critic

Review: RV-010 critic pass on PR-010 (session a1).

| risk | disposition | answer |
|---|---|---|
| R1: the 32 raw tables are gitignored, so a fresh clone cannot re-run the z values | open; brief-mandated B-11 gap | AC4 requires the raw results_prior_selection/ directory to stay gitignored and the out-of-scope note says to report the B-11 gap rather than fabricate sidecars; the merge gate needs explicit human risk acceptance. |
| R2: the factory docstrings cited a stale MANIFEST sha | fixed | Both docstrings cite the current sha; a test binds them. |
| R3: superseding T-008 moves downstream development results | answered by disclosure | The REPORT's supersession section records the PROGRESS.md movement as direction, not as a selection criterion. |
| R4: the stocks:intercept_sd change is marginal | answered by disclosure | z=1.46 (about 0.07 one-sided) and the conditional-on-veto statement are in the rule section and the limitations. |
| R5: the fit cache has no code/anchor fingerprint | answered by disclosure | The limitations disclose the cache-key gap and that the earliest cached cell postdates e490bd3. |

### Pre-merge gate waivers requested

- `pre-merge:test-diff` — commits ebcd4d6 (4) and 54b070e (1) added 5 pytest.skip markers; 8fe0a6d removed all 5 and 258a391 restructured the evidence tests to fail by default.  The endpoint has no skip and no removed assertion, but the gate scans each commit and history may not be rewritten.
- `pre-merge:integrity` — 19 S1 findings (integrity-scan-head.json), identical locations to RV-009 E10: 8 failure-recording/cache-recovery exception handlers, 6 required constant imports and their uses, 5 test imports/identity asserts; no S0 and no gaming pattern.
