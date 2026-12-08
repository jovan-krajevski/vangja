# Synthetic mechanism study: when does transfer help, do nothing, or hurt?

This report is generated from the committed CSVs by `fixed_case_studies/mechanism/report.py`; no number is hand-typed. It is the evidence bundle for T-016 (PLAN:B-08) and is not a paper claim: citing any of these numbers in the manuscript needs a PAPER-state `CLAIMS.json` entry.

## What was run

- Run id: `mechanism-full-2b2b013` (profile `full`).
- Code head recorded by the run: `9177788865ac3afc6d0edac05222ce622747ec1f`; environment: arviz 1.3.0, numpy 2.5.5, pandas 3.0.5, pymc 6.4.0, pytensor 3.3.8, scikit-learn 1.9.1, vangja 0.3.0
- Protocol sha256: `27f71baf7c0cd6f2e38cdcf2cab0d5c96b7d4059e60b2135804e6ae12e20e6f4`; grid sha256: `bfec8be4621b1f0eefd098ccb27f6388b7633614f263b5e40a260259f4dd7370`.
- Run manifest sha256: `9a5a968863c4960289d6efe51154d940615b35a3da3903416dc78a72e31c9b6c` (`fixed_case_studies/mechanism/results/run_manifest.json`; gitignored, hash recorded here and in `MANIFEST.json`).
- Frozen design: 32 scenarios x 5 draws x 5 arms = 800 target cells; 10 unique ADVI source fits.

## Data census

- Grid cells: 800; scored units: 780; epsilon exclusions: 20; terminal failures: 0; accounted: 800 (complete: True).
- Source: `per_unit.csv`, `exclusions.csv`, `failures.csv`; the accounting identity is `per_unit + exclusions + failures = grid`.

## Primary endpoint

The endpoint is the paired within-(scenario, draw) ratio `rel_mae(arm) / rel_mae(target_only)`; because the persistence denominator is identical within a pair, this is also `MAE(arm)/MAE(target_only)`. Values below 1 favour the arm. Intervals are 10,000-resample draw-cluster bootstrap percentiles (seed 20261208); with five draws they are descriptive, not nominal-coverage CIs.

| Match | History | both/target | pooled/target | trend/target | seasonal/target | both/pooled |
|---|---|---|---|---|---|---|
| aligned | short | 0.779 [0.455, 0.929] | 0.545 [0.378, 0.664] | 0.783 [0.457, 0.931] | 0.999 [0.997, 1.000] | 1.364 [1.192, 1.650] |
| aligned | long | 0.998 [0.988, 1.000] | 0.900 [0.828, 0.944] | 0.998 [0.988, 1.000] | 1.000 [1.000, 1.000] | 1.109 [1.059, 1.190] |
| opposite trend | short | 7.244 [4.018, 12.388] | 12.200 [5.906, 18.116] | 7.245 [4.019, 12.389] | 1.000 [0.999, 1.000] | 0.695 [0.670, 0.704] |
| opposite trend | long | 20.427 [13.956, 35.471] | 40.120 [27.114, 67.774] | 20.429 [13.957, 35.473] | 1.000 [0.999, 1.000] | 0.525 [0.521, 0.526] |
| seasonal mismatch | short | 0.813 [0.517, 0.914] | 4.046 [2.466, 4.460] | 0.809 [0.517, 0.922] | 1.000 [0.997, 1.003] | 0.216 [0.158, 0.237] |
| seasonal mismatch | long | 0.999 [0.996, 1.000] | 5.323 [4.440, 6.780] | 1.000 [0.998, 1.000] | 1.000 [1.000, 1.000] | 0.188 [0.151, 0.225] |
| no signal | short | 5.408 [4.471, 5.949] | 3.428 [2.599, 3.997] | 5.408 [4.475, 5.952] | 1.000 [0.997, 1.000] | 1.375 [1.351, 1.404] |
| no signal | long | 11.040 [5.887, 14.399] | 4.013 [2.549, 4.643] | 11.044 [5.893, 14.406] | 1.000 [1.000, 1.002] | 2.424 [2.384, 2.700] |

Source: `aggregate.csv` rows `scope != regime` (primary and secondary contrasts). `n_dropped_pairs` records any pair lost to an exclusion or failure.

## When does transfer help, hurt, or do nothing?

Reading rule, fixed here and applied to the committed rows: a contrast is called material when the median paired ratio is outside [0.90, 1.10] and the draw-cluster interval excludes 1.0; otherwise it is reported as no material difference. Ratios below 1 favour the arm; the intervals are descriptive (five draws). Source: `aggregate.csv`, rows `scope == primary` (`both_transfer` vs `target_only`) and `scope == secondary` (`both_transfer` vs `pooled_context`, `pooled_context` vs `target_only`).

- **aligned.** `both_transfer` vs `target_only`: short 0.779 [0.455, 0.929] (materially helps); long 0.998 [0.988, 1.000] (no material difference). `both_transfer` vs `pooled_context`: short 1.364 [1.192, 1.650] (materially hurts); long 1.109 [1.059, 1.190] (materially hurts). pooling alone (`pooled_context` vs `target_only`): short 0.545 [0.378, 0.664] (materially helps); long 0.900 [0.828, 0.944] (materially helps).
- **opposite trend.** `both_transfer` vs `target_only`: short 7.244 [4.018, 12.388] (materially hurts); long 20.427 [13.956, 35.471] (materially hurts). `both_transfer` vs `pooled_context`: short 0.695 [0.670, 0.704] (materially helps); long 0.525 [0.521, 0.526] (materially helps). pooling alone (`pooled_context` vs `target_only`): short 12.200 [5.906, 18.116] (materially hurts); long 40.120 [27.114, 67.774] (materially hurts).
- **seasonal mismatch.** `both_transfer` vs `target_only`: short 0.813 [0.517, 0.914] (materially helps); long 0.999 [0.996, 1.000] (no material difference). `both_transfer` vs `pooled_context`: short 0.216 [0.158, 0.237] (materially helps); long 0.188 [0.151, 0.225] (materially helps). pooling alone (`pooled_context` vs `target_only`): short 4.046 [2.466, 4.460] (materially hurts); long 5.323 [4.440, 6.780] (materially hurts).
- **no signal.** `both_transfer` vs `target_only`: short 5.408 [4.471, 5.949] (materially hurts); long 11.040 [5.887, 14.399] (materially hurts). `both_transfer` vs `pooled_context`: short 1.375 [1.351, 1.404] (materially hurts); long 2.424 [2.384, 2.700] (materially hurts). pooling alone (`pooled_context` vs `target_only`): short 3.428 [2.599, 3.997] (materially hurts); long 4.013 [2.549, 4.643] (materially hurts).

Across the 8 (match x target_history) groups, `both_transfer` materially helps vs `target_only` in 2, materially hurts in 4, and shows no material difference in 2.

## Negative transfer

Material worsening is `ratio > 1.10` (a 10% relative worsening); any worsening is `ratio > 1.0`. The table reports the share of paired units and the draw-cluster bootstrap interval. Source: `negative_transfer.csv` rows `scope == match_x_history`.

| Match | History | arm | any rate | material rate | median ratio |
|---|---|---|---|---|---|
| aligned | short | trend_transfer | 0.200 [0.050, 0.350] | 0.050 [0.000, 0.150] | 0.783 |
| aligned | short | seasonal_transfer | 0.350 [0.250, 0.450] | 0.000 [0.000, 0.000] | 0.999 |
| aligned | short | both_transfer | 0.200 [0.050, 0.350] | 0.050 [0.000, 0.150] | 0.779 |
| aligned | long | trend_transfer | 0.300 [0.250, 0.400] | 0.000 [0.000, 0.000] | 0.998 |
| aligned | long | seasonal_transfer | 0.200 [0.050, 0.350] | 0.000 [0.000, 0.000] | 1.000 |
| aligned | long | both_transfer | 0.250 [0.250, 0.250] | 0.000 [0.000, 0.000] | 0.998 |
| opposite trend | short | trend_transfer | 0.900 [0.700, 1.000] | 0.900 [0.700, 1.000] | 7.245 |
| opposite trend | short | seasonal_transfer | 0.450 [0.300, 0.600] | 0.000 [0.000, 0.000] | 1.000 |
| opposite trend | short | both_transfer | 0.900 [0.700, 1.000] | 0.900 [0.700, 1.000] | 7.244 |
| opposite trend | long | trend_transfer | 0.900 [0.700, 1.000] | 0.900 [0.700, 1.000] | 20.429 |
| opposite trend | long | seasonal_transfer | 0.350 [0.100, 0.700] | 0.000 [0.000, 0.000] | 1.000 |
| opposite trend | long | both_transfer | 0.900 [0.700, 1.000] | 0.900 [0.700, 1.000] | 20.427 |
| seasonal mismatch | short | trend_transfer | 0.100 [0.000, 0.200] | 0.050 [0.000, 0.150] | 0.809 |
| seasonal mismatch | short | seasonal_transfer | 0.500 [0.250, 0.700] | 0.100 [0.000, 0.300] | 1.000 |
| seasonal mismatch | short | both_transfer | 0.100 [0.000, 0.200] | 0.050 [0.000, 0.150] | 0.813 |
| seasonal mismatch | long | trend_transfer | 0.500 [0.350, 0.650] | 0.000 [0.000, 0.000] | 1.000 |
| seasonal mismatch | long | seasonal_transfer | 0.500 [0.300, 0.700] | 0.000 [0.000, 0.000] | 1.000 |
| seasonal mismatch | long | both_transfer | 0.450 [0.300, 0.600] | 0.000 [0.000, 0.000] | 0.999 |
| no signal | short | trend_transfer | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 5.408 |
| no signal | short | seasonal_transfer | 0.556 [0.438, 0.667] | 0.000 [0.000, 0.000] | 1.000 |
| no signal | short | both_transfer | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 5.408 |
| no signal | long | trend_transfer | 0.944 [0.833, 1.000] | 0.889 [0.667, 1.000] | 11.044 |
| no signal | long | seasonal_transfer | 0.500 [0.222, 0.786] | 0.000 [0.000, 0.000] | 1.000 |
| no signal | long | both_transfer | 0.944 [0.833, 1.000] | 0.889 [0.667, 1.000] | 11.040 |

### Dependence on target history

The `match_x_history` rows above give the history dependence of the negative-transfer rate for each arm. Across the 12 (match x arm) comparisons with both histories scored, the any-worsening rate is higher at short history in 5 and the material-worsening rate is higher in 7; for `both_transfer` the counts are 1 of 4 (any) and 3 of 4 (material). With five draws no history ordering is claimed as a test.

### Dependence on horizon and source length

Median paired ratio `arm/target_only` in each of the eight (target history x horizon x context certainty) regimes. Rows are aggregated over draws and over the paired units of the cell. Source: `negative_transfer.csv` rows `scope == regime`.

| Match | History | Arm | 1 cycle, 365 d | 1 cycle, 1460 d | 4 cycles, 365 d | 4 cycles, 1460 d |
|---|---|---|---|---|---|---|
| aligned | short | trend_transfer | 0.927 | 0.706 | 0.788 | 0.558 |
| aligned | short | seasonal_transfer | 0.998 | 1.000 | 0.998 | 1.000 |
| aligned | short | both_transfer | 0.925 | 0.706 | 0.786 | 0.558 |
| aligned | long | trend_transfer | 0.999 | 0.997 | 0.999 | 0.998 |
| aligned | long | seasonal_transfer | 0.999 | 1.000 | 1.000 | 1.000 |
| aligned | long | both_transfer | 0.998 | 0.996 | 0.999 | 0.997 |
| opposite trend | short | trend_transfer | 5.536 | 10.235 | 5.824 | 17.868 |
| opposite trend | short | seasonal_transfer | 1.000 | 1.000 | 1.000 | 1.000 |
| opposite trend | short | both_transfer | 5.535 | 10.235 | 5.823 | 17.868 |
| opposite trend | long | trend_transfer | 18.445 | 27.023 | 21.993 | 45.493 |
| opposite trend | long | seasonal_transfer | 1.000 | 1.000 | 1.000 | 1.000 |
| opposite trend | long | both_transfer | 18.442 | 27.024 | 21.990 | 45.493 |
| seasonal mismatch | short | trend_transfer | 0.823 | 0.999 | 0.796 | 0.704 |
| seasonal mismatch | short | seasonal_transfer | 0.994 | 1.000 | 0.993 | 1.000 |
| seasonal mismatch | short | both_transfer | 0.828 | 0.999 | 0.798 | 0.704 |
| seasonal mismatch | long | trend_transfer | 1.000 | 1.000 | 1.000 | 1.000 |
| seasonal mismatch | long | seasonal_transfer | 0.994 | 1.000 | 1.000 | 1.000 |
| seasonal mismatch | long | both_transfer | 0.996 | 1.000 | 0.996 | 1.000 |
| no signal | short | trend_transfer | 2.828 | 5.383 | 5.023 | 7.464 |
| no signal | short | seasonal_transfer | 0.997 | 1.000 | 1.003 | 1.000 |
| no signal | short | both_transfer | 2.828 | 5.384 | 5.029 | 7.464 |
| no signal | long | trend_transfer | 10.243 | 13.024 | 10.968 | 18.626 |
| no signal | long | seasonal_transfer | 1.003 | 1.000 | 1.002 | 1.000 |
| no signal | long | both_transfer | 10.239 | 13.024 | 10.963 | 18.625 |

Across the 48 (match x history x arm x context) groups with both horizons scored, the 4-cycle median ratio exceeds the 1-cycle median in 28; across the 48 groups with both source lengths scored, the 365-day-source median exceeds the 1460-day-source median in 17. These are descriptive counts over the regime medians: the intervals are wide and no horizon or context ordering is claimed as a test.

## Pre-registered hypotheses

### H1: both_transfer helps vs target_only

**Verdict: inconclusive.** Rule: supported if the overall median ratio < 0.90 AND each of the 4 (horizon x context) cell medians < 0.90; not_supported if the overall median > 1.10; inconclusive otherwise.

Evidence: `{"cell_median_ratios": [0.925249178506231, 0.7060763832413022, 0.7856975736935252, 0.5575765192326435], "margin": 0.10000000000000009, "overall_median_ratio": 0.7794966189246747}` (from `aggregate.csv` and `negative_transfer.csv`; margins in ratio units).

### H2: both_transfer hurts vs target_only, and trend_transfer explains most of the harm

**Verdict: supported.** Rule: supported if the overall both median > 1.10 AND each of the 4 cell medians > 1.10 AND the overall trend_transfer median > 1.10; not_supported if the overall both median < 0.90; inconclusive otherwise.

Evidence: `{"headline": "both history readings give the same verdict", "margin": 0.10000000000000009, "reading_note": "the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells), so the rule was evaluated for each history group and the headline is the weaker verdict when they disagree. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result.", "readings": {"long": {"cell_both_median_ratios": [18.44217039038199, 27.02357836004433, 21.990399245113107, 45.49320046207686], "overall_both_median_ratio": 20.42655843934461, "overall_trend_median_ratio": 20.42894398057296, "verdict": "supported"}, "short": {"cell_both_median_ratios": [5.534592996209221, 10.2345902892487, 5.822965053581406, 17.868146581685263], "overall_both_median_ratio": 7.244165065396379, "overall_trend_median_ratio": 7.244984903288834, "verdict": "supported"}}}` (from `aggregate.csv` and `negative_transfer.csv`; margins in ratio units).

Reading note: the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells), so the rule was evaluated for each history group and the headline is the weaker verdict when they disagree. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result.

### H3: the seasonal prior alone is inert, while both_transfer still helps because the trend matches

**Verdict: inconclusive.** Rule: supported if |seasonal_transfer overall median - 1| <= 0.10 AND all 4 seasonal cell medians are within [0.90, 1.10] AND both_transfer overall median < 0.90; not_supported if |seasonal overall - 1| > 0.10 OR both overall > 1.10; inconclusive otherwise.

Evidence: `{"headline": "the two history readings disagree; the headline takes the weaker verdict (inconclusive) rather than selecting the grouping on results", "margin": 0.10000000000000009, "reading_note": "the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells), so the rule was evaluated for each history group and the headline is the weaker verdict when they disagree. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result.", "readings": {"long": {"cell_seasonal_median_ratios": [0.9938320583593178, 1.000098412509927, 0.9999209265878176, 1.0000156052500422], "overall_both_median_ratio": 0.9994126900557565, "overall_seasonal_median_ratio": 0.999992901665037, "verdict": "inconclusive"}, "short": {"cell_seasonal_median_ratios": [0.9941917338291922, 1.0000037527976768, 0.9932713652572489, 1.000002965459968], "overall_both_median_ratio": 0.8127370438634185, "overall_seasonal_median_ratio": 0.9998224175404884, "verdict": "supported"}}}` (from `aggregate.csv` and `negative_transfer.csv`; margins in ratio units).

Reading note: the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells), so the rule was evaluated for each history group and the headline is the weaker verdict when they disagree. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result.

### H4: both_transfer hurts vs target_only

**Verdict: supported.** Rule: supported if the overall both median > 1.10 AND each of the 4 cell medians > 1.10; not_supported if the overall both median < 0.90; inconclusive otherwise.

Evidence: `{"headline": "both history readings give the same verdict", "margin": 0.10000000000000009, "reading_note": "the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells), so the rule was evaluated for each history group and the headline is the weaker verdict when they disagree. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result.", "readings": {"long": {"cell_both_median_ratios": [10.238749338005466, 13.023517534151212, 10.963287915986465, 18.625185024554916], "overall_both_median_ratio": 11.039512986593813, "verdict": "supported"}, "short": {"cell_both_median_ratios": [2.827636663382495, 5.3836295665254115, 5.0285595275510016, 7.464380384544208], "overall_both_median_ratio": 5.407629014851876, "verdict": "supported"}}}` (from `aggregate.csv` and `negative_transfer.csv`; margins in ratio units).

Reading note: the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells), so the rule was evaluated for each history group and the headline is the weaker verdict when they disagree. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result.

## Diagnostics

8 NUTS target cells (0 failed), max R-hat 1.051, min ESS bulk 62.183, divergences 0, max tree depth 8; 10 ADVI source fits. These are reported as measured and were never used to drop a cell or arm.
Source: `diagnostics.csv`.

## Failures, exclusions and their direction of bias

Terminal failures: 0. Every failed cell is listed in `failures.csv` with its attempt count and error; it is not dropped from the accounting. If failures are non-zero, the contrasts are conditional on the completed cells and their direction of bias is not identified without a refit.

Epsilon exclusions: 20 of 800 cells (frozen rule: persistence MAE on the model's scaled target strictly below 1e-3). They occur in: target_has_no_signal / long / 1_cycle / long_context: 5; target_has_no_signal / long / 4_cycles / long_context: 5; target_has_no_signal / short / 1_cycle / long_context: 10. All five arms of each affected (scenario, draw) were excluded together (0 (scenario, draw) groups with a mixed status), so no paired contrast loses only one side; `aggregate.csv`'s `n_dropped_pairs` records the pairs that became undefined. The rule uses only the target and the model scale, never the forecast, so it does not select on arm accuracy; the direction of bias on the surviving contrasts is not identified.

## What this does NOT establish

- External validity to real stocks or smart-home series: the DGP is additive, homoscedastic and known, with no changepoints, yearly seasonality, missing data or regime shifts.
- Real-data transfer strength: the source posterior is ADVI mean-field; the study measures accuracy under the frozen parametric mechanism, not sampler adequacy or covariance preservation.
- Sensitivity to one DGP family: no alternative trend, seasonal or noise family is run.
- The seasonal amplitude cap is inactive here (period 7 <= 2*min group size), so the seasonal arm tests the parametric prior only; the study does not measure the cap.
- The arms are mechanism analogues, not the stocks study's exact configurations (complete pooling and 0 changepoints here; partial pooling and 25 changepoints there).
- The five-draw bootstrap is descriptive; it is not a nominal-coverage CI.
- No observed stocks, smart-home or confirmation result informed the grid, arms, seeds, metric, epsilon, tolerance, endpoints or hypotheses. A synthetic design pilot on disjoint seeds checked identifiability and timing; it is archived in the task evidence and is not a result.

## Reproduce and check

```bash
uv run python fixed_case_studies/mechanism/report.py --check
sha256sum -c fixed_case_studies/mechanism/summary/SHA256SUMS
uv run pytest tests/test_mechanism.py -q
```

`MANIFEST.json` cannot contain its own hash; `SHA256SUMS` records it (the fixed point is stated in the manifest). The report, table and figure were generated from the committed CSVs.
