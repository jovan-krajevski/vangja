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

## Scaling and the epsilon exclusion

Measured in `per_unit.csv` cell group `m0_aligned__t14__H28__c1460` / draw 1: `mae_persistence` is target_only 0.011978, pooled_context 0.011955, trend_transfer 0.011978, seasonal_transfer 0.011978, both_transfer 0.011978; `mae_persistence_original` is 2.499679-2.499679 across the arms. Across the 156 (scenario, draw) groups the pooled/target scale ratio is 0.000 % to 14.618 % (median 0.358 %). The four non-pooling arms therefore share the target's own maxabs scale while `pooled_context` includes the source group; the frozen protocol's `metrics.scaling_note` sentence that the transfer arms 'include the source range in the scale' does not match the measured values. The epsilon rule is applied on each model's own scale, so the arm-symmetric exclusions measured here (0 (scenario, draw) groups with a mixed status) are an outcome of these data, not a design guarantee.

## Primary endpoint

The endpoint is the paired within-(scenario, draw) ratio `rel_mae(arm) / rel_mae(target_only)`; for the four non-pooling arms the persistence denominator is identical within a pair, so this is exactly `MAE(arm)/MAE(target_only)`. `pooled_context` folds the source into the fit; its maxabs scale is 0.19 % larger in the example cell (scaled persistence MAE 0.011955 vs 0.011978) and 0.000-14.618 % larger across the 156 (scenario, draw) groups (median 0.358 %), so its ratio is rel_mae-based rather than exactly MAE-based. Values below 1 favour the arm. Intervals are 10,000-resample draw-cluster bootstrap percentiles (seed 20261208); with five draws they are descriptive, not nominal-coverage CIs.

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

The protocol asks for the median and the mean; the means (with the same draw-cluster interval) are:

| Match | History | both/target mean [CI] | both/pooled mean [CI] |
|---|---|---|---|
| aligned | short | 0.716 [0.551, 0.880] | 1.395 [1.212, 1.611] |
| aligned | long | 0.989 [0.970, 0.999] | 1.158 [1.095, 1.220] |
| opposite trend | short | 9.912 [5.934, 12.708] | 0.679 [0.673, 0.689] |
| opposite trend | long | 28.067 [14.320, 41.814] | 0.524 [0.520, 0.528] |
| seasonal mismatch | short | 0.755 [0.613, 0.870] | 0.209 [0.179, 0.236] |
| seasonal mismatch | long | 0.996 [0.986, 1.002] | 0.189 [0.158, 0.215] |
| no signal | short | 5.569 [4.901, 6.403] | 1.447 [1.392, 1.497] |
| no signal | long | 11.560 [6.797, 14.539] | 3.120 [2.745, 3.433] |

Source: `aggregate.csv` columns `mean_ratio`, `ci_mean_low`, `ci_mean_high`.

## When does transfer help, hurt, or do nothing?

Reading rule (post-hoc descriptive, not pre-registered; it reads only the committed rows): a contrast is called material when the median paired ratio is outside [0.90, 1.10] and the draw-cluster interval excludes 1.0; otherwise it is reported as no material difference. Ratios below 1 favour the arm; the intervals are descriptive (five draws). Source: `aggregate.csv`, rows `scope == primary` (`both_transfer` vs `target_only`) and `scope == secondary` (`both_transfer` vs `pooled_context`, `pooled_context` vs `target_only`).

- **aligned.** `both_transfer` vs `target_only`: short 0.7795 [0.4550, 0.9289] (materially helps); long 0.9979 [0.9880, 0.9995] (no material difference). `both_transfer` vs `pooled_context`: short 1.3639 [1.1920, 1.6505] (materially hurts); long 1.1094 [1.0588, 1.1900] (materially hurts). pooling alone (`pooled_context` vs `target_only`): short 0.5449 [0.3784, 0.6635] (materially helps); long 0.8996 [0.8277, 0.9440] (materially helps).
- **opposite trend.** `both_transfer` vs `target_only`: short 7.2442 [4.0184, 12.3883] (materially hurts); long 20.4266 [13.9555, 35.4713] (materially hurts). `both_transfer` vs `pooled_context`: short 0.6950 [0.6704, 0.7035] (materially helps); long 0.5246 [0.5206, 0.5262] (materially helps). pooling alone (`pooled_context` vs `target_only`): short 12.1996 [5.9057, 18.1158] (materially hurts); long 40.1202 [27.1140, 67.7742] (materially hurts).
- **seasonal mismatch.** `both_transfer` vs `target_only`: short 0.8127 [0.5173, 0.9140] (materially helps); long 0.9994 [0.9959, 1.0005] (no material difference). `both_transfer` vs `pooled_context`: short 0.2157 [0.1579, 0.2367] (materially helps); long 0.1878 [0.1509, 0.2252] (materially helps). pooling alone (`pooled_context` vs `target_only`): short 4.0457 [2.4658, 4.4598] (materially hurts); long 5.3233 [4.4397, 6.7795] (materially hurts).
- **no signal.** `both_transfer` vs `target_only`: short 5.4076 [4.4714, 5.9494] (materially hurts); long 11.0395 [5.8872, 14.3993] (materially hurts). `both_transfer` vs `pooled_context`: short 1.3750 [1.3514, 1.4036] (materially hurts); long 2.4242 [2.3840, 2.6997] (materially hurts). pooling alone (`pooled_context` vs `target_only`): short 3.4276 [2.5994, 3.9966] (materially hurts); long 4.0126 [2.5495, 4.6427] (materially hurts).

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

| Match | History | Arm | 1 cycle, 365 d | 1 cycle, 1460 d | 4 cycles, 365 d | 4 cycles, 1460 d | min n_pairs |
|---|---|---|---|---|---|---|---|
| aligned | short | trend_transfer | 0.927 | 0.706 | 0.788 | 0.558 | 5 |
| aligned | short | seasonal_transfer | 0.998 | 1.000 | 0.998 | 1.000 | 5 |
| aligned | short | both_transfer | 0.925 | 0.706 | 0.786 | 0.558 | 5 |
| aligned | long | trend_transfer | 0.999 | 0.997 | 0.999 | 0.998 | 5 |
| aligned | long | seasonal_transfer | 0.999 | 1.000 | 1.000 | 1.000 | 5 |
| aligned | long | both_transfer | 0.998 | 0.996 | 0.999 | 0.997 | 5 |
| opposite trend | short | trend_transfer | 5.536 | 10.235 | 5.824 | 17.868 | 5 |
| opposite trend | short | seasonal_transfer | 1.000 | 1.000 | 1.000 | 1.000 | 5 |
| opposite trend | short | both_transfer | 5.535 | 10.235 | 5.823 | 17.868 | 5 |
| opposite trend | long | trend_transfer | 18.445 | 27.023 | 21.993 | 45.493 | 5 |
| opposite trend | long | seasonal_transfer | 1.000 | 1.000 | 1.000 | 1.000 | 5 |
| opposite trend | long | both_transfer | 18.442 | 27.024 | 21.990 | 45.493 | 5 |
| seasonal mismatch | short | trend_transfer | 0.823 | 0.999 | 0.796 | 0.704 | 5 |
| seasonal mismatch | short | seasonal_transfer | 0.994 | 1.000 | 0.993 | 1.000 | 5 |
| seasonal mismatch | short | both_transfer | 0.828 | 0.999 | 0.798 | 0.704 | 5 |
| seasonal mismatch | long | trend_transfer | 1.000 | 1.000 | 1.000 | 1.000 | 5 |
| seasonal mismatch | long | seasonal_transfer | 0.994 | 1.000 | 1.000 | 1.000 | 5 |
| seasonal mismatch | long | both_transfer | 0.996 | 1.000 | 0.996 | 1.000 | 5 |
| no signal | short | trend_transfer | 2.828 | 5.383 | 5.023 | 7.464 | 3 |
| no signal | short | seasonal_transfer | 0.997 | 1.000 | 1.003 | 1.000 | 3 |
| no signal | short | both_transfer | 2.828 | 5.384 | 5.029 | 7.464 | 3 |
| no signal | long | trend_transfer | 10.243 | 13.024 | 10.968 | 18.626 | 4 |
| no signal | long | seasonal_transfer | 1.003 | 1.000 | 1.002 | 1.000 | 4 |
| no signal | long | both_transfer | 10.239 | 13.024 | 10.963 | 18.625 | 4 |

Across the 48 (match x history x arm x context) groups with both horizons scored, the 4-cycle median ratio exceeds the 1-cycle median in 28; across the 48 groups with both source lengths scored, the 365-day-source median exceeds the 1460-day-source median in 17. These are descriptive counts over the regime medians: the intervals are wide and no horizon or context ordering is claimed as a test.

## Pre-registered hypotheses

### H1: both_transfer helps vs target_only

**Verdict: inconclusive (short-history headline).** Rule: supported if the overall median ratio < 0.90 AND each of the 4 (horizon x context) cell medians < 0.90; not_supported if the overall median > 1.10; inconclusive otherwise.

Evidence: `{"cell_median_ratios": [0.925249178506231, 0.7060763832413022, 0.7856975736935252, 0.5575765192326435], "history_note": "the headline evaluates the short-history group exactly as the pre-result run-commit code did; the long-history reading is printed as a sensitivity and cannot change the headline.", "margin": 0.10000000000000009, "overall_median_ratio": 0.7794966189246747, "readings": {"long": {"cell_median_ratios": [0.9983578626795419, 0.9964037446707585, 0.9992986404595543, 0.9974240532220059], "overall_median_ratio": 0.9978909579507739, "verdict": "inconclusive"}, "short": {"cell_median_ratios": [0.925249178506231, 0.7060763832413022, 0.7856975736935252, 0.5575765192326435], "overall_median_ratio": 0.7794966189246747, "verdict": "inconclusive"}}, "sensitivity_verdict": "inconclusive"}` (from `aggregate.csv` and `negative_transfer.csv`; margins in ratio units).

History note: the headline evaluates the short-history group exactly as the pre-result run-commit code did; the long-history reading is printed as a sensitivity and cannot change the headline.

Verdict history: the headline is the run-commit reading (short-history primary, the pre-result code at `9177788`), which gives **inconclusive**. The both-histories reading (commit `fec4371`: any disagreement between the two history readings is inconclusive) gives **inconclusive**; the two readings agree. Both readings and both verdicts are printed above. The both-histories reading is a disclosed sensitivity, not the headline: it cannot revise a hypothesis verdict, because the frozen rule is ambiguous ("four cells" while the regime spans both target histories) and the headline keeps the pre-result reading. The sensitivity can be more conservative (it makes a disagreement inconclusive) or, where it softens a refutation, less so; that price is disclosed rather than presented as a pure improvement. No frozen rule, grid, seed, metric, epsilon, tolerance or endpoint changed.

### H2: both_transfer hurts vs target_only, and trend_transfer explains most of the harm

**Verdict: supported (short-history headline).** Rule: supported if the overall both median > 1.10 AND each of the 4 cell medians > 1.10 AND the overall trend_transfer median > 1.10; not_supported if the overall both median < 0.90; inconclusive otherwise.

Evidence: `{"headline": "the headline is the run-commit short-history reading (the pre-result rule application); the both-histories reading (any disagreement yields inconclusive) is printed as a disclosed sensitivity and cannot change the headline", "margin": 0.10000000000000009, "reading_note": "the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells). The headline uses the short-history reading exactly as the pre-result run-commit code did; the both-histories reading (any disagreement yields inconclusive, added after the run at `fec4371`) is printed as a sensitivity. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result. The sensitivity cannot change the headline.", "readings": {"long": {"cell_both_median_ratios": [18.44217039038199, 27.02357836004433, 21.990399245113107, 45.49320046207686], "overall_both_median_ratio": 20.42655843934461, "overall_trend_median_ratio": 20.42894398057296, "verdict": "supported"}, "short": {"cell_both_median_ratios": [5.534592996209221, 10.2345902892487, 5.822965053581406, 17.868146581685263], "overall_both_median_ratio": 7.244165065396379, "overall_trend_median_ratio": 7.244984903288834, "verdict": "supported"}}, "sensitivity_verdict": "supported"}` (from `aggregate.csv` and `negative_transfer.csv`; margins in ratio units).

Reading note: the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells). The headline uses the short-history reading exactly as the pre-result run-commit code did; the both-histories reading (any disagreement yields inconclusive, added after the run at `fec4371`) is printed as a sensitivity. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result. The sensitivity cannot change the headline.

Verdict history: the headline is the run-commit reading (short-history primary, the pre-result code at `9177788`), which gives **supported**. The both-histories reading (commit `fec4371`: any disagreement between the two history readings is inconclusive) gives **supported**; the two readings agree. Both readings and both verdicts are printed above. The both-histories reading is a disclosed sensitivity, not the headline: it cannot revise a hypothesis verdict, because the frozen rule is ambiguous ("four cells" while the regime spans both target histories) and the headline keeps the pre-result reading. The sensitivity can be more conservative (it makes a disagreement inconclusive) or, where it softens a refutation, less so; that price is disclosed rather than presented as a pure improvement. No frozen rule, grid, seed, metric, epsilon, tolerance or endpoint changed.

### H3: the seasonal prior alone is inert, while both_transfer still helps because the trend matches

**Verdict: supported (short-history headline).** Rule: supported if |seasonal_transfer overall median - 1| <= 0.10 AND all 4 seasonal cell medians are within [0.90, 1.10] AND both_transfer overall median < 0.90; not_supported if |seasonal overall - 1| > 0.10 OR both overall > 1.10; inconclusive otherwise.

Evidence: `{"headline": "the headline is the run-commit short-history reading (the pre-result rule application); the both-histories reading (any disagreement yields inconclusive) is printed as a disclosed sensitivity and cannot change the headline", "margin": 0.10000000000000009, "reading_note": "the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells). The headline uses the short-history reading exactly as the pre-result run-commit code did; the both-histories reading (any disagreement yields inconclusive, added after the run at `fec4371`) is printed as a sensitivity. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result. The sensitivity cannot change the headline.", "readings": {"long": {"cell_seasonal_median_ratios": [0.9938320583593178, 1.000098412509927, 0.9999209265878176, 1.0000156052500422], "max_mean_ratio_short_context": 0.9981701978274483, "overall_both_median_ratio": 0.9994126900557565, "overall_seasonal_median_ratio": 0.999992901665037, "verdict": "inconclusive"}, "short": {"cell_seasonal_median_ratios": [0.9941917338291922, 1.0000037527976768, 0.9932713652572489, 1.000002965459968], "max_mean_ratio_short_context": 1.798299186545529, "overall_both_median_ratio": 0.8127370438634185, "overall_seasonal_median_ratio": 0.9998224175404884, "verdict": "supported"}}, "seasonal_mean_note": "the seasonal arm is median-inert, but not in every cell's mean: in the 365-day-source cells its regime mean ratios reach 1.80 (short history) and 1.00 (long history) (`negative_transfer.csv`); the frozen H3 text and the verdict rule are about medians, and this note is descriptive.", "sensitivity_verdict": "inconclusive"}` (from `aggregate.csv` and `negative_transfer.csv`; margins in ratio units).

Reading note: the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells). The headline uses the short-history reading exactly as the pre-result run-commit code did; the both-histories reading (any disagreement yields inconclusive, added after the run at `fec4371`) is printed as a sensitivity. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result. The sensitivity cannot change the headline.

Verdict history: the headline is the run-commit reading (short-history primary, the pre-result code at `9177788`), which gives **supported**. The both-histories reading (commit `fec4371`: any disagreement between the two history readings is inconclusive) gives **inconclusive**; the two readings disagree. Both readings and both verdicts are printed above. The both-histories reading is a disclosed sensitivity, not the headline: it cannot revise a hypothesis verdict, because the frozen rule is ambiguous ("four cells" while the regime spans both target histories) and the headline keeps the pre-result reading. The sensitivity can be more conservative (it makes a disagreement inconclusive) or, where it softens a refutation, less so; that price is disclosed rather than presented as a pure improvement. No frozen rule, grid, seed, metric, epsilon, tolerance or endpoint changed.

Mean-ratio note: the seasonal arm is median-inert, but not in every cell's mean: in the 365-day-source cells its regime mean ratios reach 1.80 (short history) and 1.00 (long history) (`negative_transfer.csv`); the frozen H3 text and the verdict rule are about medians, and this note is descriptive.

### H4: both_transfer hurts vs target_only

**Verdict: supported (short-history headline).** Rule: supported if the overall both median > 1.10 AND each of the 4 cell medians > 1.10; not_supported if the overall both median < 0.90; inconclusive otherwise.

Evidence: `{"headline": "the headline is the run-commit short-history reading (the pre-result rule application); the both-histories reading (any disagreement yields inconclusive) is printed as a disclosed sensitivity and cannot change the headline", "margin": 0.10000000000000009, "reading_note": "the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells). The headline uses the short-history reading exactly as the pre-result run-commit code did; the both-histories reading (any disagreement yields inconclusive, added after the run at `fec4371`) is printed as a sensitivity. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result. The sensitivity cannot change the headline.", "readings": {"long": {"cell_both_median_ratios": [10.238749338005466, 13.023517534151212, 10.963287915986465, 18.625185024554916], "overall_both_median_ratio": 11.039512986593813, "verdict": "supported"}, "short": {"cell_both_median_ratios": [2.827636663382495, 5.3836295665254115, 5.0285595275510016, 7.464380384544208], "overall_both_median_ratio": 5.407629014851876, "verdict": "supported"}}, "sensitivity_verdict": "supported"}` (from `aggregate.csv` and `negative_transfer.csv`; margins in ratio units).

Reading note: the frozen rule names four cells; the named regime contains both target histories (8 history x horizon x context cells). The headline uses the short-history reading exactly as the pre-result run-commit code did; the both-histories reading (any disagreement yields inconclusive, added after the run at `fec4371`) is printed as a sensitivity. Both readings are reported with their numbers; the frozen rule text is unchanged and no reading is selected on the result. The sensitivity cannot change the headline.

Verdict history: the headline is the run-commit reading (short-history primary, the pre-result code at `9177788`), which gives **supported**. The both-histories reading (commit `fec4371`: any disagreement between the two history readings is inconclusive) gives **supported**; the two readings agree. Both readings and both verdicts are printed above. The both-histories reading is a disclosed sensitivity, not the headline: it cannot revise a hypothesis verdict, because the frozen rule is ambiguous ("four cells" while the regime spans both target histories) and the headline keeps the pre-result reading. The sensitivity can be more conservative (it makes a disagreement inconclusive) or, where it softens a refutation, less so; that price is disclosed rather than presented as a pure improvement. No frozen rule, grid, seed, metric, epsilon, tolerance or endpoint changed.

## Diagnostics

8 NUTS target cells (0 failed), max R-hat 1.051, min ESS bulk 62.183, min ESS tail 42.244, divergences 0, max tree depth 8 (0 depth-limit hits); 10 ADVI source fits. Under the project's convergence gate (R-hat < 1.01, ESS_bulk > 400, ESS_tail > 400) 0 of 8 cells pass: 8 fail R-hat, 8 fail ESS_bulk, 8 fail ESS_tail. The subset is a pre-registered diagnostic, not a validation of the reported numbers, and was never used to drop a cell or arm. The ADVI source fits carry no convergence diagnostic in the committed bundle (the source cache is gitignored); the transfer prior is a mean-field moment match, and target fits are single-start MAP.
Source: `diagnostics.csv`.

## Failures, exclusions and their direction of bias

Terminal failures: 0. Every failed cell is listed in `failures.csv` with its attempt count and error; it is not dropped from the accounting. If failures are non-zero, the contrasts are conditional on the completed cells and their direction of bias is not identified without a refit.

Epsilon exclusions: 20 of 800 cells (frozen rule: persistence MAE on the model's scaled target strictly below 1e-3). They occur in: target_has_no_signal / long / 1_cycle / long_context: 5; target_has_no_signal / long / 4_cycles / long_context: 5; target_has_no_signal / short / 1_cycle / long_context: 10. All five arms of each affected (scenario, draw) were excluded together (0 (scenario, draw) groups with a mixed status), so no paired contrast loses only one side; `aggregate.csv`'s `n_dropped_pairs` records the pairs that became undefined. The excluded cells' own `mae`/`mae_persistence` give the implied `both_transfer/target_only` MAE ratios 4.62, 14.96, 21.48, 30.56: all exceed the 1.10 material threshold, so the exclusion does not create the no-signal harm. Whether the exclusion shifts a reported regime median up or down is not derivable, because the excluded ratios straddle the reported medians (see `negative_transfer.csv`); it is an outcome of the DGP, not a design guarantee. The rule uses only the target and the model scale, never the forecast, so it does not select on arm accuracy. These exclusions are a maxabs-level artefact of the no-signal DGP (the target is a constant at the source trend level, ~10 + slope*(C-1), with noise sd 0.2-0.4, so its scaled persistence MAE is ~1e-3), not a claim that the no-signal regime is degenerate.

## What this does NOT establish

- External validity to real stocks or smart-home series: the DGP is additive, homoscedastic and known, with no changepoints, yearly seasonality, missing data or regime shifts.
- Real-data transfer strength: the source posterior is ADVI mean-field; the study measures accuracy under the frozen parametric mechanism, not sampler adequacy or covariance preservation.
- Sensitivity to one DGP family: no alternative trend, seasonal or noise family is run.
- Magnitudes as typical transfer: the match levels are exact by construction (aligned is the source's signal family, opposite_trend negates the trend while keeping the weekly wave, seasonal_phase_mismatch negates the weekly wave while keeping the trend) and the target model family is correctly specified, so the large ratios are bounds for this DGP, not expected effect sizes for real series.
- The seasonal amplitude cap is inactive here (period 7 <= 2*min group size), so the seasonal arm tests the parametric prior only; the study does not measure the cap.
- The arms are mechanism analogues, not the stocks study's exact configurations (complete pooling and 0 changepoints here; partial pooling and 25 changepoints there).
- Strict isolation of the baseline: every arm, including `target_only`, is fitted with the source's time normalization (`t_scale_params`). The four non-pooling arms share no y value with the source; `pooled_context` deliberately adds the source series as an extra group (that is the pooling arm), so it does see source y values.
- Source-posterior adequacy: the 10 ADVI source fits carry no convergence diagnostic in the committed bundle; the transfer prior is a mean-field moment match and the 8-cell NUTS subset is under-mixed by the project gate (see Diagnostics).
- Target-fit optimisation: the target fits are single-start MAP; the optimiser diagnostics live in the gitignored cell JSONs, not in this bundle.
- The five-draw bootstrap is descriptive; it is not a nominal-coverage CI.
- The H3 mechanism sentence (the ADVI seasonal sd being comparable to the seasonal coefficients) is a pre-registered hypothesis, not evidenced by a committed beta summary.
- No observed stocks, smart-home or confirmation result informed the grid, arms, seeds, metric, epsilon, tolerance, endpoints or hypotheses. The design pilot is archived but its transcript is dated 23 minutes after the freeze commit (so it could not have selected the frozen design), 4 minutes before the formal run, and it ran the short-history, 4-cycle cell (L=14, H=28); the frozen protocol text calls it 'pre-freeze', which is inaccurate. The timing probe ran on a pre-freeze draft protocol (sha256 061f0ede..., not archived); only its measured seconds were carried into the frozen cost rule, and the D=5 decision has a 44x margin. The local transcripts' sha256 are recorded in MANIFEST.local_evidence.

## Reproduce and check

```bash
uv run python fixed_case_studies/mechanism/report.py --check
sha256sum -c fixed_case_studies/mechanism/summary/SHA256SUMS
uv run pytest tests/test_mechanism.py -q
```

`--check` re-derives `per_unit`'s accounting, every aggregate and negative-transfer row, every series hash from the protocol and seeds, the counts and the hypothesis verdicts, and verifies `MANIFEST.files` and `SHA256SUMS`. It does not regenerate `REPORT.md`, the table or the figure, because those need the gitignored run manifest; they were generated from the committed CSVs and are covered by `MANIFEST.files` and `SHA256SUMS`. `MANIFEST.json` cannot contain its own hash; `SHA256SUMS` records it, and `files` covers every other bundle file.
