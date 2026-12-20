# `fixed_case_studies/` layout (frozen archive)

This directory is retained as the frozen archive for the old paper evidence:

- `smart_home/`, `stocks/` — legacy case studies (development showcase and
  for-fun negative/boundary case in the new paper story);
- audit-analysis packages/code requested by the audit (`calibration`,
  `covariance_comparison`, `covariance_evaluation`, `four_arm`, `map_multistart`,
  `mechanism`, `negative_control`, `negative_transfer`,
  `parametric_sensitivity`, `posterior_predictive`, `repeated_seeds`,
  `scaling_sensitivity`, `seasonal_diagnostics`, `section11*`, `confirmation*`,
  `hyperparams`, `prior_selection`, `reaudit`, `protocol`, ...);
- paper-evidence builders (`paper_tables`, `p2_3_evidence`, `jss_paper`);
- shared helpers at the top level (`baselines.py`, `common.py`, ...).

New-loop datasets are stored under the top-level `datasets/<dataset_id>/`
directory (symlinked to `next_loop/work/` for backward compatibility with
existing manifests/claims).  New dataset loaders live in
`src/vangja/datasets/<slug>.py` (OPSD: `opsd_load.py`).
