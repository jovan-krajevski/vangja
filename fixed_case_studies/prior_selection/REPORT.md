# B-02 — Prior selection for the long-context models

Appendix evidence for the context-model priors consumed by the two
development studies.  This is a **prior** decision: no forecast
horizon was read at any point.

- **Grid commit (pre-registered, before any full sweep):** `ebcd4d6e63de4d4cc69422a5a162d11313af5b40`
- **Run commit (both sweeps):** `1b87a705437c18f4077a20fe99d9e9d5157213d4`
- **Seed:** 42
- **Manifest:** `fixed_case_studies/prior_selection/MANIFEST.json` (sha256 `cd0038bee543e62960b5838a2d66a6fd6bd498c038b3647476172d07482f94de`), 32 raw artifacts hashed
- **Environment:** `arviz 1.3.0`, `numpy 2.5.5`, `pandas 3.0.5`, `pymc 6.4.0`, `pytensor 3.3.8`, `scikit-learn 1.9.1`, `vangja 0.3.0`
- **Selection rule:** keep the frozen value unless the best candidate beats it by more than 1 dse; among values within 1 dse prefer the smaller prior scale.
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
cd /home/jovan/repos/vangja/.pi/state/worktrees/T-009 && VANGJA_PROGRESS_FILE=/home/jovan/repos/vangja/.pi/state/worktrees/T-009/fixed_case_studies/prior_selection/results_prior_selection/progress_stocks.json VANGJA_MEMORY_RESTART_MB=1500 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" uv run python fixed_case_studies/prior_selection/run.py --study stocks
cd /home/jovan/repos/vangja/.pi/state/worktrees/T-009 && VANGJA_PROGRESS_FILE=/home/jovan/repos/vangja/.pi/state/worktrees/T-009/fixed_case_studies/prior_selection/results_prior_selection/progress_smart_home.json VANGJA_MEMORY_RESTART_MB=1500 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" uv run python fixed_case_studies/prior_selection/run.py --study smart_home
```

## Candidate grids and why

The grids are in `fixed_case_studies/prior_selection/grids.py` at the
grid commit above.  Every grid contains the current frozen value and
at least one smaller and one larger value; values are log-spaced
around the frozen default (Prophet's defaults on a y scaled to
approximately [-1, 1]).  `sigma_sd` is out of scope: it is a
likelihood scale refit for every target and never enters the
transferred prior.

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

Recorded justification (implementation wording — the rule
disclosure above is authoritative): frozen value 0.05 is within 1.0 dse of the best (0.05, elpd=2735.07); no evidence to change.

**Prior-predictive coverage** (`coverage_stocks_delta_sd.csv`, sha256 `18f3fe4437102f22efe54d02b3fb082890f82d7341d0032956ed3b5042cdf9e5`)

| delta_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 0.0100 | 0.0809 | too wide | False |
| 0.0500 | 0.0804 | too wide | False |
| 0.1000 | 0.0797 | too wide | False |
| 0.2500 | 0.0804 | too wide | False |

**ADVI + PSIS-LOO screening** (`loo_stocks_delta_sd.csv`, sha256 `aad684f3c34e61fa87e09a727c336734146cded003b50d9fbe2f5bde513a10a3`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| delta_sd=0.01 | -1929.4687 | 174.4352 | 0.0000 | 0.0000 | 169.5417 | 46 |
| delta_sd=0.05 | -28199.2584 | 439.4177 | -26269.7897 | 274.5460 | 106.4624 | 46 |
| delta_sd=0.1 | -35030.0855 | 514.7036 | -33100.6168 | 350.6365 | 166.0631 | 46 |
| delta_sd=0.25 | -40832.9434 | 586.6327 | -38903.4747 | 422.5727 | 167.3318 | 46 |

**Small-NUTS verification** (`nuts_stocks_delta_sd.csv`, sha256 `abfa0ecadc79929ab299a44480dbe52565ba194db66bc62f6d0b01116c5a41d2`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| delta_sd=0.05 | 2735.0660 | 29.8384 | 0.0000 | 0.0000 | 26.1265 | 46 |
| delta_sd=0.01 | 2714.5197 | 29.6495 | -20.5463 | 4.6751 | 28.9531 | 46 |

#### `intercept_sd` — recommended **5.0** (current 5.0; from `nuts_verification`)

Recorded justification (implementation wording — the rule
disclosure above is authoritative): frozen value 5.0 is within 1.0 dse of the best (2.5, elpd=2734.42); no evidence to change.

**Prior-predictive coverage** (`coverage_stocks_intercept_sd.csv`, sha256 `bfe539e1a2d917918f5a0e5c8590e240d035a8eec0842f24712c6a56dbda849a`)

| intercept_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 1.0000 | 0.1442 | too wide | False |
| 2.5000 | 0.1140 | too wide | False |
| 5.0000 | 0.0804 | too wide | False |
| 10.0000 | 0.0473 | too wide | True |

**ADVI + PSIS-LOO screening** (`loo_stocks_intercept_sd.csv`, sha256 `aac657c7e60dc76c62eeee66acc2c0c73570f306fc7a8339c503dbd4debcf026`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| intercept_sd=5.0 | -28199.2584 | 439.4177 | 0.0000 | 0.0000 | 1586.2309 | 46 |
| intercept_sd=2.5 | -28200.9329 | 439.4429 | -1.6745 | 0.0396 | 187.9289 | 46 |
| intercept_sd=1.0 | -28212.4195 | 439.6132 | -13.1612 | 0.2539 | 184.2387 | 46 |

**Small-NUTS verification** (`nuts_stocks_intercept_sd.csv`, sha256 `eafe7e11248e6f08f2671360cdb63f1758c3ec8c8f4dc19ad9ea9ba2ba449693`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| intercept_sd=2.5 | 2734.4220 | 29.7562 | 0.0000 | 0.0000 | 27.3242 | 46 |
| intercept_sd=5.0 | 2733.6332 | 29.7355 | -0.7888 | 0.5406 | 28.1994 | 46 |

#### `slope_sd` — recommended **5.0** (current 5.0; from `nuts_verification`)

Recorded justification (implementation wording — the rule
disclosure above is authoritative): frozen value 5.0 is within 1.0 dse of the best (10, elpd=2735.22); no evidence to change.

**Prior-predictive coverage** (`coverage_stocks_slope_sd.csv`, sha256 `690c4321a0a11e5aee50913ac31deb50794b619d1ed2916cc9c22949db442a06`)

| slope_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 1.0000 | 0.0807 | too wide | False |
| 2.5000 | 0.0824 | too wide | False |
| 5.0000 | 0.0804 | too wide | False |
| 10.0000 | 0.0680 | too wide | False |

**ADVI + PSIS-LOO screening** (`loo_stocks_slope_sd.csv`, sha256 `839058343ef5688c816c9f7250bae349cd27851a26b99d073493ccb6460bef9e`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| slope_sd=10.0 | -28198.6708 | 439.4117 | 0.0000 | 0.0000 | 181.1622 | 46 |
| slope_sd=5.0 | -28199.2584 | 439.4177 | -0.5876 | 0.0150 | 142.0120 | 46 |
| slope_sd=2.5 | -28201.6243 | 439.4428 | -2.9534 | 0.0584 | 165.5331 | 46 |
| slope_sd=1.0 | -28218.4839 | 439.6208 | -19.8131 | 0.3472 | 166.4539 | 46 |

**Small-NUTS verification** (`nuts_stocks_slope_sd.csv`, sha256 `6545c9f50651e840eee33704e163a675c945550ffa50fcf5db99cf7a10a22dde`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| slope_sd=10.0 | 2735.2190 | 29.9079 | 0.0000 | 0.0000 | 29.7337 | 46 |
| slope_sd=5.0 | 2735.0660 | 29.8384 | -0.1530 | 0.5146 | 26.0882 | 46 |

#### `weekly_beta_sd` — recommended **5.0** (current 5.0; from `nuts_verification`)

Recorded justification (implementation wording — the rule
disclosure above is authoritative): frozen value 5.0 is within 1.0 dse of the best (5, elpd=2735.07); no evidence to change.

**Prior-predictive coverage** (`coverage_stocks_weekly_beta_sd.csv`, sha256 `cbd24f42916209d92b5177d6a276d2e4a1d23ed8dfc53088976c2e004ab21cce`)

| weekly_beta_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 2.5000 | 0.0903 | too wide | False |
| 5.0000 | 0.0804 | too wide | False |
| 10.0000 | 0.0608 | too wide | False |

**ADVI + PSIS-LOO screening** (`loo_stocks_weekly_beta_sd.csv`, sha256 `365d424c1402bdeceb90f0c4accf07c104509cb23ff26a125cbd856f5a23bfe3`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| weekly_beta_sd=10.0 | -28197.7278 | 439.3916 | 0.0000 | 0.0000 | 161.4631 | 46 |
| weekly_beta_sd=5.0 | -28199.2584 | 439.4177 | -1.5306 | 0.0496 | 103.3315 | 46 |
| weekly_beta_sd=2.5 | -28205.4288 | 439.5230 | -7.7011 | 0.2365 | 161.2622 | 46 |

**Small-NUTS verification** (`nuts_stocks_weekly_beta_sd.csv`, sha256 `ffcf59984d73bf889f0873bf37be81491df227c06cbb5c04748d94b5fd7c9fe8`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| weekly_beta_sd=5.0 | 2735.0660 | 29.8384 | 0.0000 | 0.0000 | 25.5811 | 46 |
| weekly_beta_sd=10.0 | 2735.0349 | 29.8616 | -0.0311 | 1.0338 | 28.8029 | 46 |

#### `yearly_beta_sd` — recommended **5.0** (current 5.0; from `nuts_verification`)

Recorded justification (implementation wording — the rule
disclosure above is authoritative): frozen value 5.0 is within 1.0 dse of the best (5, elpd=2735.07); no evidence to change.

**Prior-predictive coverage** (`coverage_stocks_yearly_beta_sd.csv`, sha256 `88767bcab314b8e5de197c2f6db576bb743cd682da1f0ebfb21cb07eefbf8677`)

| yearly_beta_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 2.5000 | 0.1035 | too wide | False |
| 5.0000 | 0.0804 | too wide | False |
| 10.0000 | 0.0530 | too wide | False |

**ADVI + PSIS-LOO screening** (`loo_stocks_yearly_beta_sd.csv`, sha256 `56f04159794bb66c466f97593bea601705b5d591ebbe960b25cd4bee09d0819e`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| yearly_beta_sd=2.5 | -28195.2239 | 439.4068 | 0.0000 | 0.0000 | 168.8432 | 46 |
| yearly_beta_sd=5.0 | -28199.2584 | 439.4177 | -4.0345 | 0.0970 | 103.9727 | 46 |
| yearly_beta_sd=10.0 | -28200.2857 | 439.4208 | -5.0618 | 0.1199 | 161.5515 | 46 |

**Small-NUTS verification** (`nuts_stocks_yearly_beta_sd.csv`, sha256 `dc421694643489b0a944509180b1f4a7ee06f1449b7c9e1c01ee0c85aa784158`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| yearly_beta_sd=5.0 | 2735.0660 | 29.8384 | 0.0000 | 0.0000 | 25.6251 | 46 |
| yearly_beta_sd=2.5 | 2734.9208 | 29.8425 | -0.1452 | 0.5021 | 28.6474 | 46 |

### `smart_home`

#### `beta_sd` — recommended **1.5** (current 1.5; from `nuts_verification`)

Recorded justification (implementation wording — the rule
disclosure above is authoritative): frozen value 1.5 is within 1.0 dse of the best (1, elpd=1237.02); no evidence to change.

**Prior-predictive coverage** (`coverage_smart_home_beta_sd.csv`, sha256 `fa2a80ea1ac87b269538a752c833659058067af9dd95ee7c064839998abe9954`)

| beta_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 1.0000 | 0.6061 | too tight | False |
| 1.5000 | 0.4382 | target | False |
| 2.5000 | 0.2775 | too wide | False |
| 5.0000 | 0.1423 | too wide | False |

**ADVI + PSIS-LOO screening** (`loo_smart_home_beta_sd.csv`, sha256 `e1995bec5b6aec62c679d0244ebc9f59845548d31e664d72d187a44abdeb1f65`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| beta_sd=1.0 | 1894.4371 | 40.3280 | 0.0000 | 0.0000 | 6.0069 | 12 |
| beta_sd=1.5 | 1894.1789 | 40.3268 | -0.2582 | 0.0018 | 6.0221 | 12 |
| beta_sd=2.5 | 1894.0462 | 40.3261 | -0.3909 | 0.0027 | 9.5298 | 12 |
| beta_sd=5.0 | 1893.9901 | 40.3258 | -0.4469 | 0.0031 | 9.3176 | 12 |

**Small-NUTS verification** (`nuts_smart_home_beta_sd.csv`, sha256 `b1ae05f5fc9c6f0103a7a35c1945f50249b1e2fe532d81d7dfa0076088b5f399`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| beta_sd=1.0 | 1237.0169 | 29.2427 | 0.0000 | 0.0000 | 1.1941 | 12 |
| beta_sd=1.5 | 1236.5485 | 29.2721 | -0.4684 | 0.1168 | 1.2133 | 12 |

#### `intercept_sd` — recommended **0.1** (current 0.1; from `nuts_verification`)

Recorded justification (implementation wording — the rule
disclosure above is authoritative): frozen value 0.1 is within 1.0 dse of the best (0.1, elpd=1236.55); no evidence to change.

**Prior-predictive coverage** (`coverage_smart_home_intercept_sd.csv`, sha256 `558d0f34cd6b3d155f63861d0001674dd11a6065c60220a057ee51e373e2e6c9`)

| intercept_sd | coverage | verdict | veto |
| --- | --- | --- | --- |
| 0.0500 | 0.4382 | target | False |
| 0.1000 | 0.4382 | target | False |
| 0.2500 | 0.4380 | target | False |
| 0.5000 | 0.4367 | target | False |

**ADVI + PSIS-LOO screening** (`loo_smart_home_intercept_sd.csv`, sha256 `eb423645934222167c5846df51f8a241acab8412cc8bfecd7ecb6048406a86c4`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| intercept_sd=0.05 | 1901.9415 | 40.3798 | 0.0000 | 0.0000 | 9.6699 | 12 |
| intercept_sd=0.1 | 1894.1789 | 40.3268 | -7.7627 | 0.1580 | 6.0673 | 12 |
| intercept_sd=0.25 | 1890.5575 | 40.3055 | -11.3840 | 0.2095 | 9.6426 | 12 |
| intercept_sd=0.5 | 1889.9596 | 40.3009 | -11.9819 | 0.2167 | 9.6365 | 12 |

**Small-NUTS verification** (`nuts_smart_home_intercept_sd.csv`, sha256 `a636397e1ba92695e690e822ab25a3cc7ddc5afeb4537c87b852654f3ab108a7`)

| name | elpd | se | elpd_diff | dse | wall_time_s | n_params |
| --- | --- | --- | --- | --- | --- | --- |
| intercept_sd=0.1 | 1236.5485 | 29.2721 | 0.0000 | 0.0000 | 1.1848 | 12 |
| intercept_sd=0.05 | 1236.4969 | 29.2921 | -0.0516 | 0.1849 | 3.4803 | 12 |

## Selection rule: documented vs implemented (disclosure)

The pre-registered rule (`HYPERPARAMETER_SELECTION.md` §2.2,
`prior_selection/README.md` step 5) says: keep the frozen value when the
best candidate beats it by **less than 1 dse**; among values within
1 dse prefer the smaller scale; otherwise take the best.

The implementation (`bayesian.recommend`) compares `elpd_diff` with a
threshold of **1.0 raw elpd unit** and never divides by the candidate's
`dse`.  Every decision below was produced by that implementation and is
unchanged by this report.  The table restates each decision under the
documented `dse` reading, computed from the recorded table:

| study | parameter | recommended | current | best | elpd gap (current-best) | dse | z (dse) | documented-rule value | flips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `stocks` | `delta_sd` | 0.05 | 0.05 | 0.05 | 0.0000 | 0.0000 | 0.000 | 0.0500 | no |
| `stocks` | `intercept_sd` | 5.0 | 5.0 | 2.5 | -0.7888 | 0.5406 | 1.459 | 2.5000 | **yes** |
| `stocks` | `slope_sd` | 5.0 | 5.0 | 10.0 | -0.1530 | 0.5146 | 0.297 | 5.0000 | no |
| `stocks` | `weekly_beta_sd` | 5.0 | 5.0 | 5.0 | 0.0000 | 0.0000 | 0.000 | 5.0000 | no |
| `stocks` | `yearly_beta_sd` | 5.0 | 5.0 | 5.0 | 0.0000 | 0.0000 | 0.000 | 5.0000 | no |
| `smart_home` | `beta_sd` | 1.5 | 1.5 | 1.0 | -0.4684 | 0.1168 | 4.009 | 1.0000 | **yes** |
| `smart_home` | `intercept_sd` | 0.1 | 0.1 | 0.1 | 0.0000 | 0.0000 | 0.000 | 0.1000 | no |

**2 of 7 recommendations would differ under the documented reading:** `stocks:intercept_sd`, `smart_home:beta_sd`.

No value was changed on the basis of this comparison.  Changing the
selection rule after the tables were viewed is a **protocol
amendment** and needs a human decision:

- **(A)** apply the documented `dse` rule (which changes the values
  above) and re-run both studies' development stages with a new
  `--run-id`, superseding the T-008 artifacts; or
- **(B)** amend the rule text to the implemented 1.0-elpd threshold
  and keep the frozen T-008 artifacts.

## Frozen values

| study | parameter | T-008 value | recommended | changed |
|---|---|---:|---:|---|
| `stocks` | `delta_sd` | 0.05 | 0.05 | no |
| `stocks` | `intercept_sd` | 5.0 | 5.0 | no |
| `stocks` | `slope_sd` | 5.0 | 5.0 | no |
| `stocks` | `weekly_beta_sd` | 5.0 | 5.0 | no |
| `stocks` | `yearly_beta_sd` | 5.0 | 5.0 | no |
| `smart_home` | `beta_sd` | 1.5 | 1.5 | no |
| `smart_home` | `intercept_sd` | 0.1 | 0.1 | no |

The recommended values are the factory defaults in
`fixed_case_studies/stocks/runner.py:build_source_model` and
`fixed_case_studies/smart_home/runner.py:build_temp_model`;
`tests/test_prior_selection.py::test_factory_defaults_match_recommendation`
fails if they drift.

## T-008 development artifacts are not superseded

Every recommended value equals the value the merged T-008 run
(`64cd28f`) used; the values were extracted from the
factories at that commit and compared above.  No development
re-run is required.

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
- The prior-predictive coverage is one 400-draw realisation.  With 400
  draws its Monte-Carlo standard error near the 5 % veto is about
  sqrt(0.05 * 0.95 / 400) = 0.011, so `stocks:intercept_sd=10.0` at
  0.0473 is **not distinguishable** from the 0.05 floor.  The veto
  removed it from the LOO stage; that decision is retained and
  disclosed, not re-litigated here.  For the multiplicative stocks
  model every candidate's coverage is 0.05-0.15: the product of trend
  and seasonality is heavy-tailed, so the band is a diagnostic and the
  veto is a gross-divergence guard on the joint predictive, not a
  per-candidate calibration check.
- The stocks screening windows overlap heavily (monthly origins,
  1460-day windows), so the pooled screening `dse` is pseudo-replicated
  and optimistic.  The NUTS verification runs on the primary origin
  only: `screening_origins` is 24 (stocks) / 2 (smart_home), while
  `verification_origins` is 1 for every parameter.
- The `weight` column in the tables is a diagnostic only.  The
  pseudo-BMA bootstrap averages the pointwise log score over
  observations before the softmax, so the weights are near-uniform by
  construction; they are not used by the selection rule.
- The tables do not record Pareto-khat or NUTS convergence diagnostics
  (R-hat/ESS/divergences): `verify_top_k` keeps only the LOO table.
  That is a known gap; the direction of risk is conservative (the
  frozen value is retained unless clearly beaten).
- The ADVI screening is mean-field and its ranking is not reliable
  (for `stocks:delta_sd` it reverses the NUTS order).  Its only role is
  to pick the top two for NUTS; every recommendation here comes from
  the NUTS table, and no verification failed (`fallbacks: {}`).
- The raw tables stay gitignored; this report and the manifest are the
  committed evidence (known B-11 provenance gap).

