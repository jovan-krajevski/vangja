"""Pre-registered candidate grids for the context-model priors (B-02).

This module is **committed before the full sweeps**.  Its commit SHA is the
``grid_commit`` recorded in ``MANIFEST.json`` and ``REPORT.md``; changing a
value here after a sweep result has been viewed is a protocol amendment
(``amendment_record`` + human gate), not an edit.

Design rules (checked by ``tests/test_prior_selection.py``):

- every grid contains the **T-008 frozen value at pre-registration** (the
  factory default at commit ``64cd28f``), so "keep the current value" is an
  available decision for the study the grids were registered against.  This
  is a pre-registration anchor, not the post-freeze factory default: after
  the B-02 freeze ``smart_home:beta_sd`` is ``1.0``, the grid minimum, and a
  grid may not be re-touched after results were viewed (AC2);
- every grid has **at least one smaller and one larger** value than the
  current one (a one-sided grid cannot detect over-regularisation);
- grids are small and a-priori plausible (4 values at most); the audit's F-1
  finding was about thousands of configurations selected on a test horizon;
- candidate values are the *scale* parameters of the priors actually used by
  the two context models (see ``README.md``); ``sigma_sd`` is not selected
  because it is a likelihood scale refit for every target and never enters the
  transferred prior.

The pre-registration anchor values live in the factory signatures at the
T-008 commit (``git show 64cd28f:fixed_case_studies/stocks/runner.py`` and
``.../smart_home/runner.py``); ``tests/test_prior_selection.py`` reads them
back from the committed ``RECOMMENDATION.json: t008_development_values``
rather than duplicating them here.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Stocks context model: LinearTrend ** (yearly + weekly Fourier)
# ---------------------------------------------------------------------------

STOCKS_GRIDS: dict[str, list[float]] = {
    # Prophet's default is 5.0 on a y scaled to ~[-1, 1]: very wide.  The
    # grid spans 5x narrower to 2x wider, log-spaced around the default.
    "slope_sd": [1.0, 2.5, 5.0, 10.0],
    "intercept_sd": [1.0, 2.5, 5.0, 10.0],
    # Prophet's default changepoint size on the scaled target.
    "delta_sd": [0.01, 0.05, 0.1, 0.25],
    # The two Fourier blocks carry independent priors in the fitted model.
    "yearly_beta_sd": [2.5, 5.0, 10.0],
    "weekly_beta_sd": [2.5, 5.0, 10.0],
}

# ---------------------------------------------------------------------------
# Smart-home temperature context model: FlatTrend + yearly Fourier
# ---------------------------------------------------------------------------

SMART_HOME_GRIDS: dict[str, list[float]] = {
    # The scaled temperature level sits near 0.5; 0.1 is weakly informative.
    "intercept_sd": [0.05, 0.1, 0.25, 0.5],
    # 1.5 is the frozen amplitude scale for the yearly Fourier block.
    "beta_sd": [1.0, 1.5, 2.5, 5.0],
}

GRIDS: dict[str, dict[str, list[float]]] = {
    "stocks": STOCKS_GRIDS,
    "smart_home": SMART_HOME_GRIDS,
}

# The frozen training cutoffs.  The temperature frames are read from the
# per-cutoff CSVs written by ``smart_home/01_fetch_data.py``; no loader is
# allowed to reach the network at selection time.
SMART_HOME_CUTOFFS: list[str] = ["2016-04-01", "2016-07-01"]
# Selection only reads windows that end strictly before the primary smart-home
# test horizon (which starts 2016-04-01): the 2016-07-01 cutoff is a study
# rolling-origin sensitivity whose training block lies inside the primary
# test horizon (audit M-002/E-001).
SMART_HOME_SELECTION_CUTOFFS: list[str] = ["2016-04-01"]
