# Paired time series for a Vangja transfer benchmark

**Status:** research report \+ proposed study plan (no code changes, no loop run). **Date:** 2026-12-08. **Companion:** `research_datasets.md` (the rewritten brief, with the hard constraints and audit pitfalls). **Scope:** find publicly available long-context / short-target pairs for Vangja; decide whether an existing benchmark can be reused; propose a multi-dataset benchmark protocol.

---

## 0\. TL;DR

1. **There is no drop-in benchmark for Vangja's exact setting.** No public benchmark implements "fit a long *context* series, turn its posterior into priors for a short *target* series, forecast the target". The closest is **BuildingsBench** (NLR/NeurIPS 2023), which has a *pre-registered* transfer-learning subset of 100 commercial \+ 100 residential buildings and local weather, but its task is day-ahead hourly fine-tuning, not annual seasonality transfer. **Monash** and **GIFT-Eval** are dataset *menus*, not transfer benchmarks. So the benchmark has to be built — but it can be built almost entirely from standard, citable collections.  
     
2. **The scarcity was an artefact of looking for single pairs.** The scalable object is a **panel with a long reference**: many target units that share a generating process, plus one long context per group (an exogenous driver, a peer series, or a group aggregate). Under that reframing, the candidates are abundant: buildings, country load, solar, mortality, ozone, streamflow, pedestrian counts, bike share, retail, tourism, hydrology.  
     
3. **Recommended headline benchmark: 8 datasets (7 daily, 1 weekly), \~1,500–2,500 target units, 3–4 origins each, 4 context arms plus a temporal-self-transfer upper bound.** Domains: buildings, power systems, solar, public health, air quality, hydrology, urban mobility (×2). Plus 2 monthly/weekly secondaries, a temperature positive control, a phase-shifted/permuted negative control, an aggregate-context (mechanical overlap) control, and a temporal-self-transfer upper bound. Stocks become an appendix and a *deliberate boundary case*.  
     
4. **The design that answers the audit is "when does transfer work", not "does it win".** Every dataset gets a model-free seasonal/trend descriptor computed from the long history only, and the per-unit transfer gain is regressed on it. This turns a leaderboard into a scientific claim and makes negative results publishable.  
     
5. **Verified facts (2026-12-08):** OPSD has 38 country codes with load (37 countries per its README) from 2005-01-01 to 2019-04-30 (`229,868,536` bytes, CC BY 4.0); a simple long-vs-short Fourier model has a median oracle gap of **2.45×** on six countries. NASA POWER temperature has annual-only R² **0.67–0.88** (median **0.81**) at 15 building/load locations. EPA AQS daily ozone 2023 has **1,228 sites**; Eurostat weekly NUTS3 deaths has **1,506 geo codes** (≈1,200 regions) from 2000-W01. BuildingsBench defines exactly **100 commercial \+ 100 residential** transfer buildings. Monash has **26 primary datasets / 50 variants**, including 66 pedestrian sensors (up to 96,424 hourly points), 137 solar stations, 3,010 weather stations, 115,704 retail SKUs and 1,311 tourism series. CAMELS has **671 basins, 1980–2014 daily** (CC BY 4.0).  
     
6. **Critical code/design findings** (§1.3, §5.2): Vangja is univariate with **no exogenous regressors**; the Fourier basis is **calendar-anchored** (days since 1970), so cross-series phase alignment is well-defined; the **slope** is transferred in scaled units and requires reusing the context's `t_scale_params` (the runners do this); the **seasonal cap gate compares a period in days to an observation count**, so it is conservative for weekly/monthly data; and the two existing case studies use **different scalers** (`smart_home` minmax/individual, `stocks` maxabs/complete). The benchmark must freeze one scaling, and the paper must report the seasonality-only transfer arm separately from seasonality+trend.

---

## 1\. What the method actually needs

### 1.1 Definition of a pair

A **pair** is `(C, T)` where:

- `C` is a long univariate series, observed up to the target's training cutoff, with many full cycles of the seasonal period of interest (annual, for the daily regime);  
- `T` is a short univariate series, observed for `n_short` points ending at the origin, sharing the seasonal shape and (where claimed) the trend direction of `C`, but too short to identify the annual cycle on its own;  
- `C` and `T` are **not the same series** for the headline claim (cross-series transfer). The same series' own earlier history is a separate **temporal-self-transfer** arm (§5.3), not cross-series transfer.

### 1.2 Three questions the benchmark must answer

1. **Does transfer help?** Paired per-unit comparison, transfer vs the identical model without transfer, on identical splits.  
2. **When does it help?** Is the gain predicted by a pre-computed context–target seasonal similarity / trend similarity / signal-to-noise descriptor? Does it hold across domains, or only where the context is an upstream weather driver?  
3. **Is it just shrinkage?** Compare against (a) a **seasonal-index baseline** that plugs the context's annual profile into a classical model, (b) a **phase-shifted context**, (c) a **permuted/unrelated context**, and (d) an **aggregate context** that mechanically contains the target.

Question 3 is the one the current paper cannot answer, and it is the one a reviewer will ask.

### 1.3 Hard constraints from the code

These eliminate whole classes of data and must be in the protocol.

| \# | Constraint | Evidence | Consequence for data selection |
| :---- | :---- | :---- | :---- |
| C1 | **Univariate, no exogenous regressors.** Components are trend \+ Fourier \+ constants only. | `src/vangja/components/` (6 files); a grep for exog / covariate / regressor in `src/vangja/` returns nothing | Multivariate datasets are usable only as **panels of univariate columns**. Weather can be a *context series*, not a regressor. Retail data without price/promotion covariates is admissible but misspecified; compare against baselines that also lack them. |
| C2 | **Fourier phase is calendar-anchored.** `t = (ds − 1970-01-01).days`, so the annual harmonic is a function of the calendar date. | `src/vangja/components/fourier_seasonality.py:174-175` | Transferring a yearly posterior between series with different start dates is well-defined. No phase-alignment hack needed. A southern-hemisphere target needs a local context, not a northern one. |
| C3 | **Slope is transferred in scaled units**; the target must reuse the context's time scaling. | `linear_trend.py:202-244, 332-341`; `time_series.py:389, 499, 753`; runners pass `t_scale_params` (`smart_home/runner.py:172`, `stocks/runner.py:288`) | A target fit without `t_scale_params=context.t_scale_params` has an inconsistent slope prior. **Seasonality-only transfer** is the safe default from a decade-long exogenous context; trend transfer must be a separate arm. |
| C4 | **The seasonal cap gate uses `period > 2·n_obs`**, where `period` is in **days** and `n_obs` is the number of observations. | `fourier_seasonality.py:285` (`lam = 1/n_t if period > 2*n_obs_min`) | For daily data this is the intended "less than half a year observed" gate. For weekly/monthly data it is **conservative**: a 2-year weekly series (104 obs) or a 3-year monthly series (36 obs) already spans more than half a period, but the gate still fires because it compares 365 days to twice the *observation count*. Weekly/monthly results must be reported separately and the gate's unit mismatch flagged. |
| C5 | **`prior_from_idata` needs a posterior with draws**, and the transfer keys are `fs_{model_idx} - beta` / `lt_{model_idx} - slope`. | `fourier_seasonality.py:246-289`; `linear_trend.py:332-341`; `smart_home/runner.py:33-50` (context \= `FlatTrend + yearly`; target \= `FlatTrend + yearly + weekly`) | Context fits must be NUTS or VI. **Keep the context's components as a prefix of the target's component list, in the same order**, or the transfer keys will not match. The smart-home context uses `FlatTrend` (no slope), so its transfer is already seasonality-only; the stocks model uses `LinearTrend` \+ trend transfer, which is where the slope semantics matter. |
| C6 | **`_process_data` drops NaN rows** (`dropna()`). | `time_series.py:295` | Irregular gaps are silently dropped; the Fourier basis is still calendar-correct, but the *evaluation* must be on observed days only and the protocol needs a pre-registered minimum-coverage rule. |
| C7 | **Scale choice changes the meaning of the transferred amplitude.** | `time_series.py:262-271, 331-339`; runners use `scaler="minmax"` \+ `scale_mode="individual"` (smart home) vs `scaler="maxabs"` \+ `scale_mode="complete"` (stocks) | Freeze one scaler before confirmation. `maxabs` preserves the zero point and makes the Fourier amplitude relative to each series' magnitude; `minmax` shifts the baseline and compresses amplitude. The two existing case studies are **not** on the same model definition. |
| C8 | **No cross-series covariates, no missing-data model, no panel fixed effects beyond hierarchical pooling.** | code inspection | Prefer complete panels; exclude units with long gaps; do not expect the model to exploit weather at the target time — only the transferred annual shape. |

### 1.4 Pitfalls from the audit that shape the dataset plan

| Audit finding | Dataset-plan rule |
| :---- | :---- |
| F-1/F-2: test-horizon selection; existing outcomes retrospective | Choose datasets **before** any Vangja run on them. No pilot fits on confirmation data. Report every dataset attempted, including drops. This document is pre-registration material. |
| F-3: context scored as a target | Context series never enter target aggregates; assert in code. Prefer contexts that are not themselves "targets of interest" (weather is good; the S\&P is bad). |
| F-9/F-10: leakage, mechanical overlap | Context ends at the training cutoff. Aggregates that contain the target are an **ablation**, not the primary context. |
| F-13: MAPE near zero | Avoid near-zero/negative targets (retail profit, intermittent demand) or put them in a separately labelled regime. Use relative MAE \+ MASE. |
| F-14: fake "Prophet"/"TimeSeers" baselines | Run real persistence, drift, seasonal-naïve, ETS/Holt–Winters, auto-ARIMA, and (on a subset) official Prophet on identical 91-day histories. Label the Vangja no-transfer arm honestly. |
| F-15: uncalibrated intervals | Every dataset needs a posterior-predictive/CRPS/coverage path or an explicit "point forecasts only" statement. |
| F-16: transfer confounded with context-as-group | Keep the 4-arm design (transfer × context-as-group) on at least one dataset. |
| PROTOCOL §9: dependence | Units share weather/calendar shocks; datasets are the independent replicates. Use hierarchical/block inference, not pooled DM. |

---

## 2\. What already exists (benchmark review)

### 2.1 Monash Time Series Forecasting Archive

- **What:** 26 primary datasets / 50 frequency-missing-data variants in the 2021 paper; the live website now lists 30 datasets and 58 variations; `.tsf` format; Zenodo records per dataset (CC BY 4.0 on the records checked: sunspot `4654722`, hospital `4656014`, weather `4654822`, Melbourne pedestrian `4656626`); HF mirror `Monash-University/monash_tsf` (32 zips). The website says datasets are "intended to use only for research purpose".  
- **Why it matters:** it is the single best source of *related panels*: 3,010 weather stations, 321 electricity clients, 137 solar stations, 5,560 London smart meters, 66 pedestrian sensors, 767 hospital series, 2,674 car parts, 115,704 Dominick SKUs, 1,311 tourism series, 862 traffic sensors, 145,063 web-traffic series, 270 KDD air-quality stations.  
- **Why it is not the benchmark:** the archive is designed for **global models**, not transfer. Series are mostly the same length, there is no long-context/short-target split, and the "related" structure is only implied by the dataset grouping. Using it as-is would be another dataset menu, not a transfer test.  
- **Verdict:** use as raw material, with per-record hashes; do not call it a transfer benchmark.

### 2.2 GIFT-Eval (Salesforce)

- **What:** 23 datasets, \~144,000 series, 177M points, 7 domains, 10 frequencies, short and long horizons; HF dataset `Salesforce/GiftEval` (Apache-2.0 card). Includes `hierarchical_sales`, `hospital`, `solar`, `electricity`, `kdd_cup_2018`, `jena_weather`, `loop_seattle`, `sz_taxi`, `m_dense`, `bitbrains`, `bizitobs`, M4 in six frequencies.  
- **Why it matters:** a curated, licensed, versioned dataset menu with a consistent evaluation harness.  
- **Why it is not the benchmark:** it is a **zero-shot foundation-model benchmark**; "short history" is not a design axis, and there is no context→target pairing.  
- **Verdict:** use as a source of licensed, downloadable panels (especially `hierarchical_sales` if a retail panel is wanted without Kaggle), and as a comparison point for what "many datasets" looks like.

### 2.3 BuildingsBench (NLR / NeurIPS 2023 D\&B)

- **What:** 7 real smart-meter datasets — ElectricityLoadDiagrams20112014, Building Data Genome Project 2, Sceaux, Borealis, SMART, IDEAL, Low Carbon London — plus synthetic Buildings-900K. Evaluation data \< 1 GB; metadata `benchmark.toml` gives **a CONUS `latlon`, a `conus_location` climate analog, and the `actual_location`** for each dataset (Waterloo ON, Orlando FL, Tempe AZ, Berkeley CA, Washington DC, Portugal, Edinburgh UK, Amherst MA, Sceaux FR, London UK); for non-CONUS datasets the `latlon` is a **dummy** (Mt Baker, WA for London/Edinburgh/Sceaux), not the building's true location; `building_years.txt` has **1,804 building-year entries**; `transfer_learning_commercial_buildings.txt` and `transfer_learning_residential_buildings.txt` each define **100 buildings**; `transfer_learning_hyperparameter_tuning.txt` holds 2 held-out buildings. Code BSD-3; data redistributed under per-dataset licences in `LICENSES/`.  
- **Why it matters:** this is the closest existing *transfer* benchmark. The 200-building subset is externally defined, so using it is a strong defence against dataset shopping. The metadata gives exact coordinates for a decadal weather context.  
- **Why it is not the benchmark:** its transfer task is **day-ahead hourly fine-tuning** (first 6 months → next 6 months), not annual-seasonality transfer from a decades-long context. It also has no Vangja-style posterior transfer. The BDG-2 panel is only 2016–2017 (2 years), so a *peer-building* context is barely longer than the target: in my descriptor check on the Bear campus (78 buildings), the long-vs-short Fourier oracle gap was only **1.05** — i.e. 2 years of peer history is not a long context. The context must be **weather** (44 years), not another 2-year building.  
- **Verdict:** **use the pre-registered 200-building transfer list** as dataset A1, with NASA POWER temperature as the context. This is the single most defensible reuse of an existing benchmark.

### 2.4 NeuralProphet's benchmark

- **What:** the NeuralProphet paper (arXiv 2111.15397) evaluates on a diverse collection of univariate datasets (lengths \~10² to \~10⁶; mostly environmental/energy; sources include UCI, Monash, Prophet's repo, DOE, ERCOT, RTE, OpenEI), with an expanding-origin backtest and horizons `[∞, 1, 3, 15, 60]`. It is the breadth target named in the brief.  
- **Why it is not the benchmark:** it fits each dataset from scratch; there is no context→target transfer and no paired long/short structure. It is a *breadth of datasets* benchmark, not a transfer benchmark.  
- **Verdict:** borrow the *reporting philosophy* (many datasets, one protocol, a table of dataset characteristics), not the design.

### 2.5 Transfer-learning literature (what "many datasets" looks like there)

- **Olivares et al., "Transferability of Neural Forecast Models"** (IJF 2024 preprint): 5 source datasets (Wikipedia, M4, M3) and 5 target datasets (M1, M3, Tourism, plus non-public wholesalers), zero-shot / k-shot / fine-tune, with an ARIMA/naive baseline. This is **model pre-training across datasets**, not posterior transfer, but it establishes the "source→target dataset" framing and the practice of reporting per-target results.  
- **Ehrig et al., "The impact of data set similarity and diversity on transfer learning success"** (arXiv 2404.06198): 5 source datasets and 5 targets, with feature-based similarity/diversity measures. Relevant because it tries to explain *when* transfer works — the same question as §1.2(2).  
- **Cold-start literature** (ColdCast, TIME, few-shot forecasting): predicts for entities with *no* or very little history, usually with static covariates or a global model. Vangja's setting is different (91 days of history, no covariates, one long context), but the **evaluation discipline** (held-out entities, no target leakage, report all) is directly reusable.  
- **Verdict:** no reusable dataset pair set, but strong precedent for the source/target framing and for the "similarity predicts success" analysis.

### 2.6 M competitions (M1/M3/M4/M5)

- **What:** thousands of series, multiple frequencies, established baselines.  
- **Why they do not solve the problem:** M1/M3/M4 are heterogeneous collections with no long context per series; M5 has a hierarchy and 1,941 days per item, but it is Kaggle-gated, has no covariates in the public files, and the "context" (store/state aggregate) mechanically contains the target. They are useful as **target panels** or as **baselines**, not as paired contexts.  
- **Verdict:** M4/M3 as optional "no-context" references; M5 as an optional retail panel with a manual download; never as the headline.

### 2.7 Bottom line

| Candidate benchmark | Long context? | Many short targets? | Transfer protocol? | Reusable? |
| :---- | :---- | :---- | :---- | :---- |
| Monash archive | No (panels mostly equal length) | Yes | No | **Raw material** |
| GIFT-Eval | No | Yes | No (zero-shot) | **Raw material** |
| BuildingsBench | Weather yes; peer 2 y | **200 pre-registered** | Fine-tuning, not posterior | **Reuse the 200-building subset** |
| NeuralProphet collection | No | Many datasets | No | **Reporting template** |
| Olivares / Ehrig | Dataset-level | Dataset-level | Pre-training | **Framing / analysis** |
| M1–M5 | No | Yes | No | Baselines only |

**Conclusion:** build the benchmark, but build it from citable, frozen collections and reuse BuildingsBench's frozen 200-building subset. The novelty is the *paired long→short protocol*, not the raw data.

---

## 3\. Candidate data: verified inventory

### 3.1 Tier A — recommended headline datasets

**Summary of the eight headline datasets:**

| ID | Domain | Long context | Targets | Units | Span / freq | Trend test? | Fetch effort |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| A1 | Buildings | NASA POWER T2M at each building (44 y) | BDG-2 \+ BuildingsBench 200-building list, daily kWh | 200 | 1–4 y panels; daily | No (weather-driven) | Medium (\~0.5 GB \+ API) |
| A2 | Power systems | NASA POWER T2M at country centroid (40 y); peer country; own past | OPSD country load, daily MW | 37–38 | 2005–2019; daily | Weak (efficiency/GDP) | **Low** (one 230 MB CSV \+ API) |
| A3 | Solar | NASA POWER irradiance \+ T2M at site (44 y) | Monash solar 137 stations, daily kWh | 137 | 1 y (2006); 10-min→daily | No (capacity fixed) | **Low** (4.6 MB) |
| A4 | Public health | Peer NUTS3 region weekly deaths (25 y); national aggregate as control | Eurostat NUTS3 weekly deaths | \~500–1,000 | 2000–2024; weekly | **Yes** (ageing) | **Low** (API) |
| A5 | Air quality | NASA POWER T2M at site (45 y); peer site | EPA AQS ozone MDA8, daily | 300–800 | 1980–2025; daily | **Yes** (regulation) | Low (ZIPs) |
| A6 | Hydrology | Peer CAMELS basin (35 y); own past | CAMELS daily discharge | 150–300 | 1980–2014; daily | No | **High** (15 GB) |
| A7 | Urban mobility | NASA POWER T2M at Melbourne (39 y); peer sensor | Melbourne pedestrian counts, daily | 66 | 2009–2020; hourly→daily | **Yes** (growth/decline) | **Low** (4.6 MB \+ API) |
| A8 | Bike share | NASA POWER T2M at city (40 y); peer city | Divvy/Citi Bike daily rides per station/system | 200–2,000 | 2013–2025; trips→daily | **Yes** (system growth) | High (large trip files) |

**Which datasets test the trend-transfer claim:** A2 (weak), A4 (ageing), A5 (regulatory decline), A7 (growth/decline), A8 (system growth), plus the Tier B retail (B3/B4) and tourism (B1) datasets. A1, A3 and A6 are **trend-null by design**: if the trend potential helps there, it is fitting noise; if it hurts, that is a useful warning. Report the trend arm separately for the trend-bearing and trend-null groups — that is the honest test of the trend claim, and it mirrors the stock result (where the trend prior is plausible but the seasonal structure is weak).

**Feasibility ranking (easiest → hardest), balancing fetch effort, unit count, and oracle gap:** A2 (OPSD load) → A7 (pedestrian) → A5 (ozone) → A4 (mortality) → A3 (solar) → A1 (buildings) → A8 (bike share) → A6 (CAMELS). The first four are a complete, diverse, low-effort benchmark on their own; A1 is the direct smart-home successor and should be added as soon as the loader pattern is stable; A6/A8 are stretch datasets.

Each entry lists: context, target, units, span, frequency, why the structure is shared, access, licence, and the main risk. "Verified" means I downloaded or queried it on 2026-12-08 (see §10); "metadata" means an official page/API; "paper" means the published dataset description.

#### A1. Building electricity load (BDG-2 \+ BuildingsBench), context \= local weather

- **Target:** daily mean electricity load (kWh) per building, from the BuildingsBench 200-building transfer list (100 commercial \+ 100 residential), aggregated from hourly to **local calendar days** (document the time zone per dataset).  
- **Context:** NASA POWER daily mean 2 m temperature at the building's **true location**, 1981–2024 (44 years). For CONUS datasets that is the `latlon` field; for non-CONUS datasets (LCL London, IDEAL Edinburgh, Sceaux France) the `latlon` is a **dummy CONUS climate analog (Mt Baker, WA)** and the `actual_location` must be geocoded instead. Also test the ERA5/Open-Meteo variant as a provenance sensitivity.  
- **Units:** 200 (externally defined by BuildingsBench).  
- **Span:** BDG-2 2016–2017 (4 campuses: Orlando, Tempe, Berkeley, Washington DC); IDEAL Edinburgh 2016–2018; LCL London 2012–2013; Sceaux France 2007–2010; Electricity Portugal 2011–2014; SMART Amherst MA 2014–2016; Borealis Waterloo ON 2011 (years from `building_years.txt`).  
- **History / horizon:** 91-day target history; 91-day (T1) and 365-day (T2) horizons. BDG-2 supports \~4 T1 origins and \~2 T2 origins; the other datasets vary — pre-register `min(3, available)` and report.  
- **Why shared structure:** heating/cooling annual cycle \+ weekly occupancy. Verified on BDG-2 Bear (78 buildings): annual R² **0.133**, weekly R² **0.226**, trend R² **0.025** (log-daily, 3 harmonics). The annual share is modest but real; the weather context has annual-only R² **0.67–0.88** (median **0.81**), so the context carries the phase/amplitude information the target lacks.  
- **Access:** OEDI S3 `s3://oedi-data-lake/buildings-bench/v1.0.0/BuildingsBench/` (direct CSV per building/year; `BuildingsBench.tar.gz` also available); metadata and the transfer lists are in the same bucket. Code: `github.com/NatLabRockies/BuildingsBench`.  
- **Licence:** code BSD-3; each dataset has a licence in `BuildingsBench/LICENSES/`; verify before redistribution (raw data need not be redistributed — hash only).  
- **Risk:** 2-year panels limit T2 origins; LCL/IDEAL/Sceaux have their own missingness; **the `latlon` field is a dummy for non-CONUS datasets** — use `actual_location` or the weather context will be for the wrong continent. **Do not use a peer building as the long context** (oracle gap 1.05); use weather.  
- **Verdict:** **Tier A, flagship.** It is the direct successor to smart home, with 200 externally frozen buildings instead of 4 appliances.

#### A2. Country electricity load (OPSD), context \= country temperature

- **Target:** daily mean electricity load per country, OPSD 60-min single index, 2005-01-01 … 2019-04-30, aggregated to **local calendar days** using `cet_cest_timestamp` (not UTC), so the daily cycle aligns with temperature.  
- **Context:** NASA POWER daily mean 2 m temperature at the country's population centroid (or capital), 1981–2019, cut at the origin. A **peer country** load series is the second context arm; the country's own earlier load is the temporal-self-transfer arm.  
- **Units:** 38 country codes with load columns (the OPSD README says 37 European countries; the header has 175 load columns and 38 codes, some of them legacy/aggregate). Choose one series per country by a pre-registered rule, e.g. the `*_entsoe_transparency` actual-load column, fall back to `*_entsoe_power_statistics`.  
- **Span:** 14.3 years hourly; \~5,200 daily points per country.  
- **History / horizon:** 91-day history; 91-day and 365-day horizons; 4 quarterly origins per country for T1.  
- **Why shared structure:** heating/cooling annual cycle \+ weekly industrial cycle. Verified on DE/FR/NL/ES/SE/IT (2015–2019): annual R² **0.12–0.83** (median **0.23**), weekly R² **0.41**, trend R² **0.008**; the long-vs-short Fourier **oracle gap is 1.36–2.74 (median 2.45)** — a large gap for transfer to close.  
- **Access:** one CSV, `https://data.open-power-system-data.org/time_series/2019-06-05/time_series_60min_singleindex.csv` (229,868,536 bytes; verified 200), DOI `10.25832/time_series/2019-06-05`, CC BY 4.0.  
- **Risk:** OPSD is frozen at 2019 (good for provenance, bad for "recent" claims — irrelevant here). Some countries have short/partial series; apply the availability rule. The country centroid is an approximation.  
- **Verdict:** **Tier A, best statistical signal and easiest fetch.** 38 national systems (not statistically independent — use country blocks), 14 years, one CSV.

#### A3. Solar PV output (Monash solar), context \= irradiance

- **Target:** daily energy per PV station, from Monash `solar_10_minutes` (137 stations, Alabama, 2006; 52,560 10-min observations \= 1 year).  
- **Context:** NASA POWER daily `ALLSKY_SFC_SW_DWN` (kWh/m²/day) at the Alabama site, 1981–2006, plus `T2M` for panel efficiency; cut at the origin.  
- **Units:** 137\.  
- **History / horizon:** 91-day target history; 91-day horizon; 2 origins per station (the year only supports two non-overlapping 91+91 windows). A 365-day horizon is possible only as a 1-origin sensitivity.  
- **Why shared structure:** solar geometry gives a very strong annual cycle; the context carries the phase/amplitude. This is the **positive control**: if transfer does not help here, the mechanism is broken.  
- **Access:** Monash HF `data/solar_10_minutes_dataset.zip` (4.6 MB); Zenodo record for the solar dataset; CC BY 4.0.  
- **Risk:** only 1 year of target data (2 origins); 10-min → daily aggregation must be within-day (no cross-day leakage). The Alabama site is a single climate; the 137 stations are spatially correlated, so units are not independent — use station-cluster blocks.  
- **Alternative:** DKASC Alice Springs (34 systems, 2009–2024, 5-min, on-site weather) gives a 14-year context and multiple origins, but only 34 units and a registration/download hurdle. Keep as a stretch.  
- **Verdict:** **Tier A positive control.**

#### A4. Weekly mortality (Eurostat NUTS3), context \= peer region

- **Target:** weekly deaths per NUTS3 region, Eurostat `demo_r_mwk3_t`, 2000-W01 onward.  
- **Context:** a **peer region** in the same country (chosen by a deterministic rule: nearest NUTS3 centroid with a complete record, or the same NUTS2 parent), ending at the origin. The **national aggregate** is a separate aggregate-context arm (mechanical overlap), not the primary context.  
- **Units:** 1,506 geo codes in the API, including aggregates; \~1,200 NUTS3 regions. Apply a completeness rule (≥90% weeks in the analysis window); expect 500–1,000 usable.  
- **Span:** 25 years weekly (2000–2024); 1,304 weeks for the 4-region test query.  
- **History / horizon:** 13-week target history (0.25 year); 13-week and 52-week horizons; 4 quarterly origins (13+13 weeks apart).  
- **Why shared structure:** winter mortality peak \+ ageing trend. Verified on 4 NUTS3 regions: annual R² **0.27–0.42**, trend R² **0.12**, oracle gap **0.72–2.59 (median 1.37)** — variable but real.  
- **Access:** Eurostat API, JSON-stat: `https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/demo_r_mwk3_t` (verified; CC BY 4.0). The API is queryable by `geo` and `sinceTimePeriod`.  
- **Risk:** data revisions (hash the JSON snapshot); small regions have noisy counts (apply a minimum mean deaths rule, e.g. ≥20/week); COVID 2020–2022 is a regime break (exclude from primary origins, use as a stress test); weekly dates are ISO weeks (handle week 53).  
- **Verdict:** **Tier A.** Highest unit count and a genuinely different domain.

#### A5. Daily ozone (EPA AQS), context \= local temperature

- **Target:** daily maximum 8-hour ozone (MDA8, ppm) per monitoring site, EPA AQS `daily_44201_YYYY.zip`; or daily PM2.5 24-hour mean (`daily_88101_YYYY.zip`) as a harder variant.  
- **Context:** NASA POWER daily mean/max 2 m temperature at the site, 1981–present; ozone is strongly temperature/season-driven. A peer-site ozone series is the second context arm.  
- **Units:** \~1,228 sites in 2023 alone; files from 1980 to 2026\. Choose sites with ≥10 years of record and ≥90% coverage in the analysis window; expect 300–800.  
- **Span:** 45 years (1980–2025).  
- **History / horizon:** 91-day history; 91-day and 365-day horizons; 4 quarterly origins (summer/winter heterogeneity is the point).  
- **Why shared structure:** summer photochemical annual cycle \+ weekly weekday/weekend cycle. The annual cycle is strong but site-specific (NOx regime, elevation, meteorology) — good heterogeneity for the "when does it work" analysis.  
- **Access:** direct ZIP, `https://aqs.epa.gov/aqsweb/airdata/daily_44201_2023.zip` (verified 200, 9.9 MB; 388,607 rows, 1,228 sites); PM2.5 2023: 847,162 rows, 1,014 sites. No API key. US Government public domain.  
- **Risk:** multiple rows per site-day (8-hour running averages) — aggregate to the standard daily max; missing days; monitoring-network changes over decades (use a fixed site set with complete recent records). PM2.5 has regime/measurement changes; ozone is cleaner.  
- **Verdict:** **Tier A.** Easy, large, and a strong annual cycle.

#### A6. Daily streamflow (CAMELS), context \= peer basin

- **Target:** daily discharge (mm/day) for 671 CAMELS basins, 1980–2014.  
- **Context:** a **peer basin** in the same hydro-climatic region (pre-register the pairing rule: same HUC2 region \+ nearest centroid \+ similar elevation / snow fraction), full 35 years, ending at the origin. A basin's own earlier record is the temporal-self-transfer arm; precipitation is a weak-seasonality alternative.  
- **Units:** 671; use 150–300 after completeness and pairing rules.  
- **Span:** 35 years daily.  
- **History / horizon:** 91-day history; 91-day and 365-day horizons; 4 quarterly origins (snowmelt vs baseflow heterogeneity).  
- **Why shared structure:** snowmelt/rainfall annual cycle; neighbouring basins share timing. This is the canonical "short record" problem in hydrology (regionalisation), so the domain motivation is strong.  
- **Access:** Zenodo record `15529996`, file `basin_timeseries_v1p2_metForcing_obsFlow.zip` (\~14.9 GB; the neuralhydrology docs cite this), DOI `10.5065/D6MW2F4D`, CC BY 4.0. Derive a compact streamflow-only CSV (671 × 12,784 days ≈ 8.6M values) and hash it; do not commit the 15 GB archive.  
- **Risk:** heavy download; flow distributions are skewed (log transform or scaled); some basins are regulated; the annual cycle is weak in rainfall-dominated basins (report heterogeneity).  
- **Verdict:** **Tier A/B.** Strong domain motivation and high N, but the heaviest fetch and the weakest trend. Include if the fetch budget allows; otherwise replace with a second air-quality or mobility dataset.

#### A7. Urban pedestrian counts (Melbourne), context \= local temperature

- **Target:** daily pedestrian counts per sensor, City of Melbourne pedestrian counting system, hourly from 2009-05 to 2020-04 (66 sensors; 576–96,424 hourly points; Monash version ends 2020-04-30).  
- **Context:** NASA POWER daily mean temperature at Melbourne, 1981–2020 (39 years), plus a peer sensor (the longest record) as the peer arm.  
- **Units:** 66 (small but clean; natural long/short panel: some sensors have 11 years, some 24 days).  
- **Span:** 11 years.  
- **History / horizon:** 91-day history; 91-day and 365-day horizons; 4 quarterly origins.  
- **Why shared structure:** weekly commuting \+ annual weather/events; the natural long/short split is exactly the target regime.  
- **Access:** Monash `pedestrian_counts_dataset.zip` (4.6 MB, CC BY 4.0, Zenodo `4656626`); original City of Melbourne open data (CC BY 4.0) via `data.melbourne.vic.gov.au` (API export verified 200).  
- **Risk:** 2020 COVID collapse at the end of the record (truncate at 2019-12-31 for the primary analysis); sensor relocations; 66 units is small for a standalone claim (it is one of eight datasets, not the whole study).  
- **Verdict:** **Tier A, easiest fetch.** Good "natural short" demonstration.

#### A8. Bike-share demand (Divvy / Citi Bike), context \= local temperature

- **Target:** daily rides per station (or per system), from the public monthly trip files.  
- **Context:** NASA POWER daily mean temperature at the city, 1981–2024; a peer city system is the cross-city arm.  
- **Units:** system-level: 6–10 cities; station-level: \~200–2,000 stations per city (sample by a deterministic rule, e.g. top-N by mean rides with complete records). The station-level panel is the high-power version; the system-level version is the easy version.  
- **Span:** Citi Bike 2013–2025 (annual zips: 2013 \= 330 MB, 2023 \= 1.6 GB; verified S3 listing); Divvy 2018–2025 (quarterly 2018, monthly 2019+; verified 2023-01 \= 6.8 MB).  
- **History / horizon:** 91-day history; 91-day and 365-day horizons; 4 quarterly origins.  
- **Why shared structure:** weekly commute \+ annual weather \+ system growth (trend). This is the closest replication of Radtke's original temperature → bike-demand design, with many cities/stations instead of one.  
- **Access:** Citi Bike `s3://tripdata` (no key); Divvy `s3://divvy-tripdata` (no key); both public. Licences: Citi Bike is a custom licence; a third-party summary quotes a permissive "non-exclusive, royalty-free, limited, perpetual licence … for any lawful purpose", but the official page is JavaScript-rendered — **verify at fetch**. Divvy/Chicago open data terms — verify at fetch.  
- **Risk:** large row counts (aggregate with DuckDB); station churn; 2020 ridership collapse; weather context is city-level, so station-level heterogeneity is the interesting signal.  
- **Verdict:** **Tier A/B.** Highest effort but the most compelling "many pairs" story and a direct replication of the motivating case study.

### 3.2 Tier B — secondaries, robustness, and controls

| ID | Dataset | Context | Target | Units | Span / freq | Why include | Access / licence |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| B1 | Monash tourism (monthly) | long national series | 24–36 months per destination | 366 monthly (of 1,311) | 91–333 months | annual+trend, **monthly regime**; classic Prophet domain | Monash HF, CC BY 4.0 |
| B2 | Monash hospital (monthly) | long peer product series | 24 months per product | 767 | 84 months (2000–2006) | annual+trend, monthly, high N | Monash HF, CC BY 4.0 |
| B3 | M5 (daily retail) | long-selling item in same category/store | 91 days per item | 3,049 items | 1,941 days (5.3 y) | strongest retail panel, weekly+annual+events; **Kaggle-gated** | Kaggle competition, manual download |
| B4 | Dominick (weekly retail) | long SKU in same category/store | 13–26 weeks per SKU | 115,704 (use 300–1,000) | 28–393 weeks | natural long/short panel; **profit values** (check sign) | Monash, CC BY 4.0 |
| B5 | GHCN-Daily stations | long station in same climate region | 91 days per short station | 100+ | 100+ years daily | pure-seasonality positive control; huge N | NOAA, public domain |
| B6 | Monash traffic (hourly) | long sensor | 91 days per sensor | 862 | 17,544 h (2 y) | weekly+annual; context only 2 y — weak | Monash, CC BY 4.0 |
| B7 | KDD Cup 2018 air quality | NASA POWER temperature | 91 days per station | 270 | 9,504–10,920 h (2 y) | Beijing air quality; short context | Monash, CC BY 4.0 |
| B8 | MTA subway ridership | system total or peer station | 91 days per station | 400+ | 2017–2025 hourly | weekly+annual+trend; **COVID break**, heavy | data.ny.gov, NY open data |
| B9 | ElectricityLoadDiagrams (Monash) | weather | 91 days per client | 321 | 26,304 h (3 y) | energy panel; short context | Monash, CC BY 4.0 |
| B10 | London Smart Meters | weather | 91 days per household | 5,560 | 288–39,648 h (Monash); BuildingsBench subset 2012–2013 | large energy panel; 2 y | Monash/BuildingsBench |
| B11 | GIFT-Eval `hierarchical_sales` | long-selling item/category | 91 days per item | hierarchical retail panel | daily \+ weekly | retail without Kaggle; **verify upstream M5 licence** | GIFT-Eval HF, Apache-2.0 card |

### 3.3 Rejected, and why

| Candidate | Why rejected as a headline dataset |
| :---- | :---- |
| **M1/M3/M4** | No long context; heterogeneous collection; each series short; no shared generating process. Usable only as no-context baselines. |
| **M5 as primary** | Kaggle login breaks one-command reproduction; no covariates in the public files; store/state aggregate mechanically contains the target. Optional B3. |
| **Web Traffic (145k series)** | 803 days \= 2.2 years of context, too short for annual shape; series are all equal length. |
| **Car parts (2,674)** | 51 weeks \= 1 year, no long context. |
| **COVID deaths (266)** | 212 days, regime, no long context. |
| **Sunspot / Saugeen / US births** | Single series; no panel; unusable for cross-series transfer (useful only as single-series demos). |
| **Wind farms** | Weak annual cycle; weather context (wind speed) is noisier; skip. |
| **PM2.5 as primary** | Measurement/regime changes, missingness; ozone is cleaner. Keep PM2.5 as a harder variant. |
| **Stocks** | Weak seasonal structure \+ non-autoregressive model \+ index contains constituents (F-10). Keep as the **boundary-case appendix**. |
| **Country/EU aggregates as primary context** | Mechanical overlap (the target is inside the context). Use as an **ablation**, never as the headline. |
| **Temperature as a target** | Too easy; not an application. Use as a positive control (B5). |
| **Monash electricity (321 clients)** | 3 years of context; the weather context is better; keep as a robustness panel. |
| **MTA/transport panels with 2 years** | Context too short; COVID break. Keep as a stress test if at all. |

### 3.4 The context-type design (the key ablation)

For every dataset where more than one context is available, run four arms:

| Arm | Context | Interpretation | Expected |
| :---- | :---- | :---- | :---- |
| **X — exogenous** | upstream driver (temperature, irradiance) | true cross-series transfer of a shared cause | positive, and the cleanest claim |
| **P — peer** | another unit from the same panel (nearest/paired by a deterministic rule) | cross-series transfer of a shared generating process | positive, but weaker if the peer's history is short |
| **A — aggregate** | the group total (city, country, portfolio, national) | mechanical containment (the S\&P problem) | largest, partly mechanical — **not** the headline |
| **N — null** | phase-shifted (6 months) or permuted context | negative control: does *any* prior help? | ≈0 or negative; if positive, the gain is shrinkage, not shape |

This single table is the paper's most defensible contribution: it separates "transfer of the right seasonal shape" from "any informative prior" and from "the context contains the target". It directly closes F-10/F-16.

### 3.5 The temporal-self-transfer arm

For each dataset, add `S — self`: context \= the target's own earlier history (the full record before the 91-day window), target \= the same series. This is **not** cross-series transfer; it is an upper bound on "how much a longer history would help". Report it separately. It is also a useful diagnostic: if `S` is much better than `X`, the context is missing information; if `S ≈ X`, the exogenous context is as good as the series' own past — a strong result.

---

## 4\. Verified dataset facts and descriptor evidence

### 4.1 What was actually checked (2026-12-08)

These are **research-stage measurements**, not paper claims: they use ad-hoc snapshots and a simple OLS descriptor, and the paper will re-derive every number from the committed fetch/descriptor pipeline with hashes. Their purpose is to show that the candidate datasets contain the structure the plan assumes.

| Source | Check | Observed |
| :---- | :---- | :---- |
| OPSD time series CSV | HTTP \+ header \+ first/last row \+ byte count | `200`, 393 columns, 175 load columns, 38 country codes, `2004-12-31T23:00:00Z` … `2019-04-30T23:00:00Z`, `229,868,536` bytes; CC BY 4.0 (site) |
| OPSD load descriptor | 6 countries, 2015–2019, daily mean | annual R² 0.12–0.83 (median 0.23); weekly R² 0.41; trend R² 0.008; **oracle gap 1.36–2.74 (median 2.45)** |
| NASA POWER | 15 sites, 1990–2024 daily T2M | annual-only R² 0.667–0.878 (median **0.811**); trend increment negligible |
| BuildingsBench metadata | S3 listing \+ `building_years.txt` \+ transfer lists | **1,804 building-year entries** (incl. 8 synthetic test entries); **100 commercial \+ 100 residential** transfer buildings; `benchmark.toml` has a CONUS `latlon` (dummy for non-CONUS datasets), `conus_location`, and `actual_location` |
| BDG-2 Bear 2016/2017 | CSV parse, daily aggregate | 8,785 hourly rows/year, **78 building columns**; annual R² **0.133**, weekly R² **0.226**, trend R² **0.025**, **oracle gap 1.05** |
| EPA AQS ozone 2023 | ZIP download \+ parse | 9.9 MB, **388,607 rows**, **1,228 sites**, 2023-01-01…2023-12-31; files exist 1980–2026 |
| EPA AQS PM2.5 2023 | ZIP download \+ parse | **847,162 rows**, **1,014 sites** |
| Eurostat NUTS3 weekly deaths | API JSON-stat | **1,506 geo codes**, 1,304 weeks (2000-W01…2024-W52 in the query); 4-region descriptor: annual R² 0.27–0.42, trend R² 0.12, oracle gap 0.72–2.59 (median 1.37); CC BY 4.0 |
| Monash archive | paper table \+ HF/Zenodo records | 26 primary datasets / 50 variants; sizes as in §3.2; records CC BY 4.0 (checked 4\) |
| Monash pedestrian Zenodo | record API | 66 sensors, hourly from 2009-05 to 2020-04, 4.6 MB, CC BY 4.0 |
| CAMELS | Zenodo \+ neuralhydrology docs | 671 basins, 1980-01-01…2014-12-31 daily, `basin_timeseries_v1p2_metForcing_obsFlow.zip` \~14.9 GB, DOI `10.5065/D6MW2F4D`, CC BY 4.0 |
| Caravan | Zenodo API | 22–23 GB csv, CC BY 4.0, global |
| Citi Bike S3 | bucket listing | 2013 annual zip 329,797,836 bytes; 2023 annual zip 1,602,415,356 bytes; monthly files |
| Divvy S3 | bucket listing | 2018 quarterly zips, 2019-Q2+ monthly zips; 2023-01 \= 6,776,711 bytes |
| Melbourne open data | API CSV export | `200`, CSV (5-row probe) |
| GHCN-Daily S3 | station CSV probe | `200`, 16,003,495 bytes for Central Park (all variables) |

### 4.2 The descriptor method (to be used before modelling)

For every unit, using **only the long history** (never the test window):

- `r2_annual`: incremental R² of 3 annual harmonics over a model with intercept \+ 3 weekly harmonics \+ linear trend.  
- `r2_weekly`: incremental R² of the weekly harmonics.  
- `r2_trend`: incremental R² of the linear trend.  
- `oracle_gap`: median over origins of `MAE(91-day fit) / MAE(full-history fit)` on the next 91 days, using a simple OLS with the same basis. `> 1` means a longer history helps a *simple* model — i.e. there is a gap for transfer to close. This is **model-free with respect to Vangja** and is therefore admissible as a pre-registration descriptor, not as a result.  
- `context_similarity`: correlation of the annual harmonic coefficients (or of the detrended seasonal profiles) between context and target, computed on **training data only**. This is the main "when does it work" predictor.  
- `coverage`, `zero_fraction`, `mean`, `sd`, `trend`.

The descriptor table is reported as a dataset-characteristics table (like NeuralProphet's Table 8), and the per-unit gain is regressed on `context_similarity` with dataset random effects. This is the scientific core.

### 4.3 What the descriptors already tell us

- **OPSD load has a large oracle gap (2.45×).** The annual shape is learnable from 14 years and not from 91 days. This is the strongest single argument that the benchmark will have power.  
- **Buildings with a 2-year peer context have almost no gap (1.05×).** A "long" context must be long relative to the annual cycle. Two years is not. Therefore A1 must use **weather** (44 years), and the peer arm is expected to be weak — a useful negative result about context length.  
- **Temperature contexts have very high annual-only R² (0.81 median).** They are excellent seasonal references, even though they are not the target variable.  
- **Mortality has a moderate gap (1.37×), variable across regions.** Good for heterogeneity, not for a single-dataset claim.  
- **The annual share of variance in building load is modest (0.13).** The annual cycle is real but not dominant; the weekly cycle is larger. This is why the paper must report *both* seasonal components and not assume the annual term is everything.

---

## 5\. The recommended benchmark design

### 5.1 Units, origins, horizons

- **Frequency:** daily primary; weekly (mortality, retail) and monthly (tourism, hospital) as separate regimes; never pooled without a frequency effect.  
- **Short history:** 91 days for daily; 13 weeks for weekly; 24–36 months for monthly (pre-register the exact value per frequency).  
- **Horizons:** **T1 \= 91 days** (quarter-ahead; all daily datasets) and **T2 \= 365 days** (annual-ahead; datasets with ≥2 years of target data). For weekly: 13 and 52 weeks. For monthly: 12 and 24 months.  
- **Origins:** 4 quarterly origins per unit for T1 (one per season), spaced exactly one horizon apart so test windows do not overlap; 2 origins for T2 (spaced ≥ 1 year) where data allow, otherwise 1\. Report the number of origins per dataset.  
- **Minimum history after the origin:** none (the target is 91 days).  
- **Training cut:** context ends at the origin (inclusive of the target's 91-day history, which is past data for the context). No context value after the origin ever enters a fit.

**Two target regimes — report them separately:**

- **Natural-short:** units whose real record is short — a new SKU, a newly installed sensor, a region that started reporting late, a 1–2 year building panel. These are the real-world cold-start cases and the strongest external-validity evidence. Examples: A1 (some BuildingsBench panels), A4 (regions with late reporting), A7 (sensors with 24 days), B1/B2/B4 (series with short histories).  
- **Truncated:** units with long records, cut to 91 days at multiple origins. This is a controlled simulation of the cold-start regime; it gives multiple origins and statistical power, and it is the only way to get 4 quarterly origins on most units. It is **artificial** — the target's full record is available in the source — and must be labelled as such.

Pool the two regimes only with a regime fixed effect, and report the natural-short subset separately. If the transfer gain is only present in the truncated regime, that is an important negative result about real cold-start. The benchmark's headline should be the **natural-short** result if it has enough units; the truncated result is the power/precision analysis.

### 5.2 Forecast arms (per unit × origin)

1. `persistence` — last training value (metric denominator).  
2. `drift` — random walk with drift.  
3. `seasonal_naive_7` — same weekday last week (daily); `seasonal_naive_52` for weekly.  
4. `ets` — Holt–Winters with the short cycle (weekly for daily data; none for weekly data), fitted on the 91-day window.  
5. `arima` — auto-ARIMA on the 91-day window (fixed search budget).  
6. `vangja_notransfer` — the **same pooling and components as the transfer arm**, but no idata. This is the primary contrast: it isolates transfer from pooling. Do not use a different pooling mode here.  
7. `vangja_target_only` — individual pooling, no transfer (the Prophet-like Vangja arm; a separate ablation, not the primary contrast).  
8. `vangja_transfer` — the proposed model: **seasonality-only** transfer (`prior_from_idata` on the Fourier components; trend transfer off). A separate arm `vangja_transfer_trend` adds trend transfer.  
9. `seasonal_index_baseline` — a **classical seasonal-index baseline**: take the context's annual profile (order 5\) evaluated on the target's calendar grid, compute one scalar amplitude \+ level \+ trend on the 91-day target, forecast. This is the "plug in the long series' shape" competitor; it uses the same context information without the Bayesian machinery.  
10. `vangja_oracle` — the same model fitted on the **full** target history (not a competing method; an upper bound on what the target's own data could buy).  
11. `prophet` — official Prophet on the same 91 days (subset of datasets, e.g. A1/A2/A7), yearly+weekly seasonality, default priors; only if the paper makes a Prophet claim, otherwise optional.  
12. `vangja_context_group` — the context included as a hierarchical group (complete/partial pooling) without a transfer prior; the F-16 control.

**Trend arms:** the main model transfers seasonality only (`tune_method` on Fourier, trend transfer off). A second arm transfers seasonality \+ trend (`LinearTrend(tune_method="prior_from_idata")`) with `t_scale_params` shared from the context. Report both; never pool them into one headline. The expectation from the code (C3) is that trend transfer from a decades-long weather series is semantically weak, while trend transfer from a peer series of the same variable may help.

**Scaling:** freeze `scaler="maxabs"`, `scale_mode="individual"` for the benchmark. Justification: `maxabs` preserves the zero point; the Fourier amplitude is relative to each series' magnitude, which is the only meaningful cross-series amplitude; `minmax` shifts the baseline and compresses the amplitude, and it is what the smart-home development study used. Document that the smart-home results are therefore **not** on the same model definition, and either re-run smart home under the frozen benchmark config as a development arm or label it "different scaling".

**Concrete model sketch (A2, one country × one origin; pseudocode):**

```py
# Context: 40 years of daily temperature, cut at the origin.
ctx = FlatTrend(intercept_mean=0.5, intercept_sd=0.1) + \
      FourierSeasonality(period=365.25, series_order=5, beta_sd=1.0)
ctx.fit(temp_df, scaler="maxabs", method="nuts", nuts_sampler="nutpie",
        target_accept=0.9, random_seed=SEED)

# Target: 91 days of load, same component prefix, yearly transfer on.
target = FlatTrend(intercept_mean=0.5, intercept_sd=0.1) + \
         FourierSeasonality(period=365.25, series_order=5,
                            tune_method="prior_from_idata",
                            loss_factor_for_tune=1.0) + \
         FourierSeasonality(period=7, series_order=3)
target.fit(load_91d, scaler="maxabs", scale_mode="individual",
           idata=ctx.trace, t_scale_params=ctx.t_scale_params,
           method="mapx", random_seed=SEED)
```

Notes: the context and target share the `FlatTrend + yearly` prefix, so `fs_0 - beta` matches; the weekly term is index 1 and has no prior (estimated from the 91 days). `t_scale_params` is passed for consistency even though the trend is not transferred. `loss_factor_for_tune=1.0` enables the seasonal cap; run `=0` as the cap-off ablation. This is a sketch, not a tested study script.

**Frozen config:** one global configuration, chosen from the development datasets **before** any confirmation fit, e.g.: `LinearTrend(n_changepoints=25, delta_side="right", tune_method=None)` \+ `FourierSeasonality(period=365.25, series_order=5, pool_type="partial", tune_method="prior_from_idata", loss_factor_for_tune=1)` \+ `FourierSeasonality(period=7, series_order=3, pool_type="partial")` \+ `NormalConstant`/`UniformConstant` (per the smart-home config), with the seasonal cap on. The exact values are a decision for the protocol stage; the point is that they are **one** set, not per dataset.

### 5.3 Context arms (per dataset)

`X` exogenous, `P` peer, `A` aggregate, `N` null, `S` self (temporal). Not every dataset has all five; the protocol fixes which are available and reports the missing ones. The headline is `X` and `P`; `A` and `N` are controls; `S` is an upper bound.

**Context clustering (implementation constraint).** `fit(idata=...)` accepts **one** posterior, so a joint hierarchical fit across units needs **one shared context**. The practical design is therefore:

- **Per-unit transfer (primary):** each unit is fitted separately with its own context posterior. This is the direct "pair" design and the cleanest contrast against the per-unit no-transfer arm.  
- **Cluster the contexts:** do not fit a separate context for every unit when units are co-located. One weather series per building-campus / city / country / climate grid cell is shared by all units in that cluster. This is scientifically right (the annual shape is regional, not unit-specific) and cuts the context fits from \~5,000 to \~300–1,500.  
- **Shared-context hierarchical arm (secondary):** one context per dataset (e.g. the national temperature, or the mean of the cluster contexts) is used for a joint partial-pooling fit across units. This tests whether pooling adds value on top of transfer, and it is the F-16 arm. It is **not** the primary contrast.

### 5.4 The estimand and the inference

- **Unit effect:** `d_u = log(MAE_transfer,u / MAE_notransfer,u)` per unit × origin × arm; negative \= transfer better. Aggregate to the unit by the median over origins, then to the dataset by the median over units, then to the benchmark by the median over datasets. Report the full distribution.  
- **Primary (pre-registered):** the **median of the dataset medians** — each dataset gets equal weight, so a 1,000-unit mortality panel cannot outvote a 38-unit load panel. Also report the unit-pooled median, the proportion of units with `d < 0`, the proportion of datasets with median `d < 0`, and a sign test across datasets. The interval comes from a **two-way cluster bootstrap** (resample units within datasets and time blocks within units; datasets are the outer cluster).  
- **Secondary:** a hierarchical model `d_u ~ N(μ_d, σ²)`, `μ_d ~ N(μ, τ²)`, reporting `μ` (benchmark effect) and `τ` (between-dataset heterogeneity). With 8 datasets, `τ` is imprecise; say so.  
- **Effect size:** `100 × (1 − exp(median d))` \= % MAE reduction. Also report the **oracle-gap closure**: `(MAE_short − MAE_transfer) / (MAE_short − MAE_oracle)`, winsorised, with the caveat that the denominator can be small/negative.  
- **Power:** with `D` datasets and between-dataset SD `τ`, the minimum detectable benchmark-level effect is roughly `2.8 τ / √D` (two-sided 5%, 80% power). For `D = 8` and `τ = 4` percentage points, MDE ≈ 4 pp; for `D = 12`, ≈ 3.2 pp. **State this before the run.** If the expected effect is 2 pp, the study will be inconclusive; that is a reason to choose domains with a large oracle gap *on structural grounds* (not after seeing Vangja results). Adding M5/tourism to the headline raises `D` to 10 and lowers the MDE to \~3.5 pp; it is worth it if the fetch/licence cost is acceptable.  
- **Multiplicity:** one primary contrast (transfer vs no-transfer). The context arms are a pre-registered secondary family (Holm across X/P/A; N is a control, not a test). Descriptor regressions are exploratory and labelled.  
- **No pooled Diebold–Mariano.** Overlapping horizons and shared weather violate it (PROTOCOL §9).

### 5.5 Development vs confirmation

This is the audit's central demand. The proposal:

- **Development (already seen):** smart home, stocks, synthetic fixtures. All code, loaders, plotting, and the pipeline are debugged on these. No new dataset is fitted before the protocol is frozen.  
- **Confirmation (untouched):** the 8 Tier A datasets (plus Tier B if included). Their **first Vangja fit happens after** `PROTOCOL.md`, `DATASETS.csv` (URLs \+ SHA-256 \+ row/unit counts), `config.py`, and `analyse.py` are committed and tagged. The dataset list is frozen in the same commit as the hashes, before results.  
- **Descriptor-only pre-check:** the model-free descriptors (§4.2) may be computed before the freeze, because they do not use Vangja. They are reported, not used to select datasets, except for a **pre-registered quality rule** (e.g. drop a unit with \<80% coverage or a dataset with \<30 usable units). Drops are logged with the reason and counted.  
- **No dataset shopping:** every dataset in this report that is attempted is reported, including failures. A dataset dropped for licence/provenance is reported as "not run", not silently omitted.  
- **One shot:** the confirmation run is executed once per dataset (with checkpoint/resume for crashes, not for re-tuning). If a bug is found, the fix is recorded and the affected datasets are re-run **from the same frozen inputs**, with the incident logged. No config changes.

### 5.6 Failure, provenance, and reporting

- **Per unit/origin:** availability, missingness, fit status (MAP/NUTS success, objective, gradient norm, divergences), forecast, MAE, relative MAE, MASE, CRPS/coverage where available.  
- **Per dataset:** unit count attempted/used/failed; context length; origin dates; descriptor table; licence; fetch hash; retrieval date.  
- **Manifests:** reuse the existing `manifest_*.json` schema: commit SHA, environment, seeds, config hash, data hashes, command, runtime, failure state.  
- **No silent drops:** every exclusion (near-zero persistence denominator `< 1e-3` on the scaled target, coverage, licence) is a row in `availability.csv` / `failures.csv` and a count in the paper.  
- **Negative-transfer analysis:** the per-unit failures are a result. Report the fraction and the descriptors that predict them.

### 5.6.1 First three fetches (de-risking)

If you want the shortest path to evidence, fetch these three first — they are small, direct, and cover the three context types:

1. **A2 OPSD load** (one 230 MB CSV) \+ **NASA POWER temperature**: 38 units, 14 years, the largest oracle gap, and an exogenous context.  
2. **A1 BuildingsBench** (200-building subset \+ `benchmark.toml`) \+ **NASA POWER temperature at the listed coordinates**: the direct smart-home successor.  
3. **A7 Melbourne pedestrian** (4.6 MB) \+ **NASA POWER temperature**: a natural long/short panel with 66 units and a peer-context arm.

Build the loaders and the descriptor table on these three; run the pipeline end-to-end on **smart home \+ synthetic** first, then freeze and run these three as the first confirmation tranche. A2 alone is enough to show whether the oracle-gap argument survives contact with Vangja.

### 5.7 Compute budget

- **Target fits:** 8 datasets × \~150–500 units (dataset-dependent) × 4 origins × 6 arms ≈ 30,000–100,000; at 10–20 s per MAP fit ≈ 80–550 CPU-hours.  
- **Context fits:** 8 datasets × \~10–50 context clusters × 4 origins ≈ 320–1,600 NUTS/VI fits; at 2–5 min ≈ 10–130 CPU-hours. Reuse one context posterior per cluster × origin × dataset across all target arms. The unit-specific-context sensitivity adds 1–2 datasets' worth of fits, not all of them.  
- **Baselines:** 8 × 150 × 4 × 4 ≈ 19,200 statistical fits; ETS/ARIMA are seconds; ≈ 10–20 CPU-hours.  
- **Total:** \~120–650 CPU-hours; on 8 cores, 15–80 h; on 16 cores, 8–40 h. Comparable to or smaller than the existing stocks run (366 stocks × 24 origins × 7 arms), which is the relevant benchmark.  
- **NUTS for targets:** only a 5% subsample \+ finalists (for CRPS/coverage); budget \+50–100 CPU-hours.  
- **Storage:** \< 5 GB derived (raw data are fetched and hashed, not committed); CAMELS is the exception (15 GB raw, derive a compact CSV).

### 5.8 What the paper can and cannot claim

**Can claim (if the results support it):**

- "Across 8 datasets in 7 domains and N units, transferring a long related series' seasonal posterior reduced median MAE by X% (95% CI) relative to the same model without transfer, and by Y% relative to the strongest short-history classical baseline."  
- "The effect was positive in k/8 datasets; it was larger where the pre-registered context–target seasonal similarity was higher."  
- "Phase-shifted and unrelated contexts did not help; the aggregate context did, which quantifies the mechanical-overlap component."  
- "The transfer closed Z% of the short-to-long-history oracle gap."  
- "On stocks, where annual seasonality is weak, the method did not beat Holt–Winters; this is the boundary of its applicability."

**Cannot claim:**

- "Vangja beats Prophet/TimeSeers" unless official packages are run on identical data (F-14).  
- "Vangja is better than global/deep models" — out of scope.  
- "The benchmark is a random sample of forecasting problems" — it is a purposive sample of seasonally structured domains.  
- "The 91-day history is realistic for every domain" — it is a controlled short-history regime; state it as such.  
- "Posterior covariance is preserved" unless NUTS context fits and the `prior_from_idata` vs `parametric` comparison are run (F-8).  
- "Significant" from unit-level tests alone; the dataset-level inference is the claim.

### 5.9 Pre-registered interpretation of the possible outcomes

Write this down before the run; it prevents post-hoc spin.

| Outcome | Interpretation | Paper framing |
| :---- | :---- | :---- |
| Transfer beats no-transfer and the seasonal-index baseline in most datasets, with a positive context-type ordering (X/P \> N) | The posterior transfer adds value beyond plugging in the context's shape. | Methods/forecasting paper: the headline is the effect size \+ the context-type ablation. |
| Transfer beats no-transfer but is ≈ the seasonal-index baseline | The gain comes from using the long series' shape, not from the Bayesian machinery. | Honest reframing: the contribution is the principled prior/regularisation and uncertainty path, not accuracy. Target JSS/software or a Bayesian-workflow paper; do not claim accuracy superiority. |
| Transfer ≈ no-transfer overall, but positive where `context_similarity` is high | The method works conditionally; the descriptor is the result. | "When does transfer work" paper; the conditional analysis is the contribution, the average is not. |
| Transfer hurts in a substantial fraction of units | Negative transfer is the phenomenon; the conditions are the contribution. | Applicability-conditions paper; report the negative-transfer rate and its predictors; stocks becomes a central example, not an appendix. |
| The oracle gap is ≈1 in most datasets | The datasets cannot show a transfer benefit; the benchmark is underpowered by construction. | If this is found in the **descriptor stage before the freeze**, apply the pre-registered quality rule and log the drop. If found **after** the freeze, report the null as evidence that short-history seasonality is not the bottleneck; do not re-select datasets. |

The last row is the most important: if the oracle gap is ≈1, no method can win, and the honest response is to say so — not to add datasets until something is significant. The oracle gap is a descriptor, so it is allowed to inform the **pre-freeze** dataset list; it is not allowed to inform the interpretation after the confirmation run.

---

## 6\. Mapping to the audit findings

| Audit finding | Design element that answers it |
| :---- | :---- |
| F-1 test-horizon selection | Frozen global config; no grid; dataset list frozen before any Vangja fit; one shot. |
| F-2 retrospective data | Development \= smart home \+ stocks (explicitly labelled); confirmation \= 8 untouched datasets. |
| F-3 context scored as target | Context excluded from all target aggregates; asserted in code; contexts are never "targets of interest" (weather, peer, aggregate controls). |
| F-4/F-5/F-6/F-7 transfer defects | The benchmark uses the fixed code; the seasonal-index baseline and the seasonal-cap-on/off arms test whether the mechanism (not just the prior) matters. |
| F-8 covariance | NUTS context fits; `prior_from_idata` vs `parametric` on a subset; covariance/correlation artifacts. |
| F-9 leakage | Context ends at the origin; no calendar interpolation; trading-day/within-split rules preserved. |
| F-10 mechanical overlap | Aggregate-context arm is a labelled control; the headline uses exogenous/peer contexts; S\&P is the appendix. |
| F-13 MAPE | Relative MAE \+ MASE; near-zero units excluded with the ε rule; no MAPE selection. |
| F-14 fake baselines | Real persistence, drift, seasonal-naïve, ETS, ARIMA, and official Prophet on identical 91-day histories. |
| F-15 intervals | CRPS/coverage on a NUTS subsample \+ finalists; otherwise explicit "point only". |
| F-16 transfer vs hierarchy | 4-arm transfer × context-as-group design on at least one dataset. |
| §9 dependence | Dataset/unit/time hierarchical inference; two-way block bootstrap; no pooled DM. |
| §10 seeds | Seeded context and target fits; 3 seeds for finalists; `target_accept=0.9`. |
| §13 provenance | URL \+ SHA-256 \+ retrieval date \+ manifest per dataset; revisions hashed. |

---

## 7\. Implementation plan (phased, smallest first)

### Stage 0 — freeze (before any confirmation fit)

1. Decide the final dataset list (recommend A1–A8; decide on A6 and A8 based on fetch effort; decide whether to add B1–B3).  
2. Write `fixed_case_studies/benchmark/PROTOCOL.md` with: units, origins, horizons, arms, frozen config, scaling, descriptor definitions, estimand, inference, drop rules, power statement.  
3. Write `DATASETS.csv` with `id, name, url, licence, version/retrieval, sha256, n_units, n_origins, context_type, notes`.  
4. Freeze `config.py` and `analyse.py` (the analysis script can be written before the data are fitted; it operates on the result CSVs).  
5. Commit and tag. Record the tag in the paper's artifacts.

### Stage 1 — loaders \+ provenance (development data only)

1. One `fetch_<dataset>.py` per dataset: download, verify SHA-256, write `data/<dataset>/raw.sha256`, `metadata.json`, and a compact derived panel (`unit, ds, y` daily/weekly/monthly; `context_unit, ds, y`).  
2. A shared `pair.py` that builds `(context, target, origin)` triples with the frozen rules and asserts the cutoff.  
3. Unit tests: no context value after the origin; no target value before the origin; no cross-split interpolation; context excluded from target aggregates; deterministic pairing; coverage rule.  
4. Build and test the loaders on **smart home \+ stocks \+ synthetic fixtures only**. Loader I/O tests may read the new data later, but no model is fit.

### Stage 2 — fetch, hash, and freeze the confirmation data (no fits)

1. Fetch \+ hash all confirmation datasets; write the final `DATASETS.csv` (URLs, versions, SHA-256, row/unit counts, origin counts, context type).  
2. Compute the model-free descriptor table (§4.2) on the frozen inputs and report it. It is **descriptive**: it cannot change the dataset list except through the pre-registered quality rule (coverage, minimum units). Every drop is logged.  
3. Run the full pipeline end-to-end on **smart home \+ synthetic**; verify that the transfer recovers a known seasonal shape and that the context cutoff, scaling, and paired metrics are correct.  
4. **Tag the freeze commit** (`benchmark-v1-freeze`). No Vangja fit on a confirmation dataset has happened yet.

### Stage 3 — confirmation run (one shot)

1. Fit contexts (NUTS/VI) per dataset × context cluster × origin; save idata \+ diagnostics.  
2. Fit targets per arm; checkpoint per cell; resume on crash only.  
3. Run baselines on identical splits.  
4. Collect manifests, failures, availability.

### Stage 4 — analysis \+ paper

1. Run `analyse.py`: unit effects, dataset effects, two-way bootstrap, hierarchical model, descriptor regression, oracle-gap closure.  
2. Produce the dataset-characteristics table, the main effect table, the context-arm table, the negative-transfer analysis, and the appendix stocks result.  
3. Write the paper claims into `CLAIMS.json` with artifact paths \+ manifest SHAs; run `claims_check.py`.

### Proposed file layout

```
fixed_case_studies/
  benchmark/
    README.md
    PROTOCOL.md
    DATASETS.csv
    config.py
    fetch/
      fetch_buildings.py
      fetch_opsd.py
      fetch_solar.py
      fetch_mortality.py
      fetch_ozone.py
      fetch_camels.py
      fetch_pedestrian.py
      fetch_bikeshare.py
      fetch_weather_context.py
    pairs.py
    descriptors.py
    run_context.py
    run_targets.py
    run_baselines.py
    analyse.py
    report.py
```

The single entry point remains `run_pipeline.py --study benchmark --profile full`; a smoke run writes to `results_smoke/`.

---

## 8\. Risks and mitigations

| Risk | Mitigation |
| :---- | :---- |
| **Dataset shopping** (choosing datasets after seeing results) | Freeze the list \+ hashes \+ config before the first confirmation fit; report every attempt; include a dataset where the method should fail (stocks). |
| **Licence/registration walls** | Prefer direct, citable archives (OPSD, Zenodo, OEDI S3, EPA, Eurostat, NASA). Kaggle/ENTSO-E only as optional; manual download \+ hash with a documented one-liner. |
| **Data revisions** | Hash every snapshot; record retrieval date; for APIs (Eurostat, NASA), store the raw JSON/CSV response. Re-fetch is a new snapshot, not a silent update. |
| **Missing data** | Pre-registered coverage rule (e.g. ≥80% of days); `dropna` semantics documented; no interpolation across the split; report missingness. |
| **Regime breaks (COVID)** | Exclude 2020–2022 origins from the primary for mortality/load/bike/pedestrian; use them as a separate stress-test section. |
| **Hemisphere/phase mismatch** | Context must be **local** (same city/region); the phase-shifted null arm quantifies the damage; never use a northern-hemisphere global mean for a southern target. |
| **Scale/amplitude semantics** | Freeze `maxabs`/`individual`; document that the transfer is shape \+ relative amplitude; run `minmax` as a sensitivity only. |
| **Seasonal cap gate unit mismatch (C4)** | Report daily results as primary; weekly/monthly separately; flag the gate; do not compare the cap's effect across frequencies. |
| **Compute** | MAP for the grid, NUTS for contexts \+ a 5% target subsample; checkpoint; single-slot local runner. |
| **Benchmark overfitting** | The benchmark is confirmation, not development; no per-dataset config; the paper reports the frozen config and the failures. |
| **Weak/negative results** | The "when does it work" analysis makes them publishable; the paper's claim is conditional on the descriptor, not "Vangja wins everywhere". |
| **Context length illusion** | The descriptor `oracle_gap` exposes it (BDG-2 peer \= 1.05); the protocol requires ≥5 years, prefers ≥10. |

---

## 9\. Open decisions for the human

1. **Which 8?** My recommendation: A1 buildings, A2 country load, A3 solar, A4 mortality, A5 ozone, A6 streamflow, A7 pedestrian, A8 bike share. If A6/A8 are too heavy, replace with B1 tourism (monthly) and B3 M5 (retail, Kaggle) or B2 hospital (monthly).  
2. **Is Kaggle acceptable?** If yes, M5 becomes the retail dataset (B3); if not, Dominick (B4) with the profit-sign caveat or no retail dataset.  
3. **Is a monthly secondary required?** It demonstrates frequency generality but the seasonal cap gate is conservative for low-frequency data (C4); include one (B1 or B2) as a clearly separated regime.  
4. **Compute budget:** the full 8-dataset run is \~120–650 CPU-hours (roughly 1–3 days on 16 cores with MAP), plus fetch/engineering time; NUTS for all targets is \~10×. Is a local run acceptable, or is a cluster needed?  
5. **Paper framing:** "when does transfer work" (recommended) vs "Vangja is better on average". The former is more defensible and more interesting.  
6. **Smart home re-run:** re-run it under the frozen benchmark config (maxabs/individual) as a development arm, or keep it as a separate development study with a different scaling and label the difference?

---

## 10\. Sources and verification log

All accesses 2026-12-08. "Verified" \= I downloaded/parsed or queried the resource and observed the stated facts; "metadata" \= official page/API description; "paper" \= published description.

**Benchmarks and archives**

- Monash Time Series Forecasting Archive: `https://forecastingdata.org/`; paper arXiv 2105.06643; Zenodo community `https://zenodo.org/communities/forecasting`; HF `https://huggingface.co/datasets/Monash-University/monash_tsf`. Records checked: `4654722` (sunspot), `4656014` (hospital), `4654822` (weather), `4656626` (Melbourne pedestrian) — all CC BY 4.0.  
- GIFT-Eval: arXiv 2410.10393; HF `https://huggingface.co/datasets/Salesforce/GiftEval` (Apache-2.0 card); dataset properties `https://huggingface.co/spaces/Salesforce/GIFT-Eval/raw/main/results/dataset_properties.csv`.  
- BuildingsBench: `https://natlabrockies.github.io/BuildingsBench/`; `https://github.com/NatLabRockies/BuildingsBench`; data `https://data.openei.org/submissions/5859` and `s3://oedi-data-lake/buildings-bench/v1.0.0/BuildingsBench/`; paper NeurIPS 2023, arXiv 2307.00142.  
- NeuralProphet: arXiv 2111.15397.  
- Transferability of Neural Forecast Models: Olivares et al., PDF at `https://forecasters.org/wp-content/uploads/TransferL_Progress2_2022-SAS_Kin-G.-Olivares.pdf`.  
- Ehrig et al., dataset similarity/diversity: arXiv 2404.06198.

**Data sources**

- OPSD time series: `https://data.open-power-system-data.org/time_series/2019-06-05/` (README, `datapackage.json`, `time_series_60min_singleindex.csv`), DOI `10.25832/time_series/2019-06-05`, CC BY 4.0.  
- NASA POWER: `https://power.larc.nasa.gov/api/temporal/daily/point` (T2M, ALLSKY\_SFC\_SW\_DWN; 1981–present; no key).  
- Open-Meteo archive (ERA5 alternative): `https://archive-api.open-meteo.com/v1/archive`.  
- EPA AQS: `https://aqs.epa.gov/aqsweb/airdata/download_files.html`; `daily_44201_2023.zip`, `daily_88101_2023.zip` (no key).  
- Eurostat: `https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/demo_r_mwk3_t` (weekly deaths by NUTS3); CC BY 4.0.  
- CAMELS: Zenodo `15529996`, DOI `10.5065/D6MW2F4D`; file `basin_timeseries_v1p2_metForcing_obsFlow.zip` (\~14.9 GB) per `https://neuralhydrology.readthedocs.io/en/latest/tutorials/data-prerequisites.html`.  
- Caravan: Zenodo `15530022`, CC BY 4.0.  
- Citi Bike: `https://citibikenyc.com/system-data`; S3 `tripdata`.  
- Divvy: S3 `divvy-tripdata`; Chicago open data.  
- Melbourne pedestrian: City of Melbourne open data; Monash record `4656626`.  
- GHCN-Daily: `https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/` (public domain).  
- M5: Kaggle "M5 Forecasting — Accuracy" (login; 3,049 items × 1,941 days; verify at fetch).

**Project evidence**

- `Vangja-project/REVIEW/FINDINGS.md` (F-1…F-17), `REVIEW/PROTOCOL.md` (§4 metric, §6 baselines, §7 transfer×hierarchy, §9 dependence), `audit/FINAL_REPORT.md` §1, `audit/DEFERRED_STOCKS.md`.  
- Code: `src/vangja/components/fourier_seasonality.py:174-175, 285`; `src/vangja/components/linear_trend.py:202-244, 332-341, 393-397`; `src/vangja/time_series.py:295, 331-339, 389, 499, 753`; `fixed_case_studies/smart_home/runner.py:168-172`; `fixed_case_studies/stocks/runner.py:209-210, 284-288`; `fixed_case_studies/README.md` §3.2.