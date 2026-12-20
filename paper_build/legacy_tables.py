"""Readable replacements for the old wide legacy-appendix tables.

The original generated files packed many columns and multi-paragraph notes
into a single landscape tabular.  These replacements keep the same numbers
(so the claims registry remains valid) but split them into narrow portrait
tables with the methodological caveats as prose below the tabular.
"""

from __future__ import annotations

TABLES: dict[str, str] = {
    "table_negative_transfer.tex": r"""% Simplified prior-study table: frozen confirmation negative-transfer pairs.
\begin{tabular}{llrrrrr}
\hline
Pair & Comparator & Units & Negative-transfer rate & Transfer median & Comparator median & Median diff \\
\hline
\texttt{pair\_0} & \texttt{seasonal\_reg\_on}$-$\texttt{no\_transfer} & 11421 & 0.0896 & 1.5535 & 2.8728 & $-$1.1957 \\
\texttt{pair\_1} & \texttt{transfer\_only}$-$\texttt{target\_only} & 11421 & 0.7940 & 2.2071 & 1.3340 & 0.7168 \\
\hline
\end{tabular}

\smallskip
\begin{tabular}{lllrrr}
\hline
Pair & Dimension & Level & Units & Negative-transfer rate & Median diff \\
\hline
\texttt{pair\_0} & origin\_block & 2023-H1 & 2838 & 0.0275 & $-$1.2840 \\
\texttt{pair\_0} & origin\_block & 2023-H2 & 2852 & 0.0179 & $-$1.1137 \\
\texttt{pair\_0} & origin\_block & 2024-H1 & 2859 & 0.1742 & $-$1.1668 \\
\texttt{pair\_0} & origin\_block & 2024-H2 & 2872 & 0.1379 & $-$1.2337 \\
\texttt{pair\_0} & coverage\_stratum & below\_median & 5213 & 0.0244 & $-$1.2157 \\
\texttt{pair\_0} & coverage\_stratum & at\_or\_above\_median & 6208 & 0.1443 & $-$1.1756 \\
\texttt{pair\_0} & high\_weight\_subgroup & high\_weight & 288 & 0.0590 & $-$0.8439 \\
\texttt{pair\_0} & high\_weight\_subgroup & other & 11133 & 0.0904 & $-$1.2061 \\
\texttt{pair\_1} & origin\_block & 2023-H1 & 2838 & 0.8661 & 0.8824 \\
\texttt{pair\_1} & origin\_block & 2023-H2 & 2852 & 0.7072 & 0.3124 \\
\texttt{pair\_1} & origin\_block & 2024-H1 & 2859 & 0.8360 & 0.9382 \\
\texttt{pair\_1} & origin\_block & 2024-H2 & 2872 & 0.7671 & 0.8197 \\
\texttt{pair\_1} & coverage\_stratum & below\_median & 5213 & 0.7892 & 0.5755 \\
\texttt{pair\_1} & coverage\_stratum & at\_or\_above\_median & 6208 & 0.7980 & 0.8426 \\
\texttt{pair\_1} & high\_weight\_subgroup & high\_weight & 288 & 0.7118 & 0.3056 \\
\texttt{pair\_1} & high\_weight\_subgroup & other & 11133 & 0.7961 & 0.7266 \\
\hline
\end{tabular}

\smallskip
\noindent{\footnotesize Post-hoc descriptive analysis of already-observed frozen confirmation outcomes. Units are dependent across repeated series and overlapping horizons. No significance, heterogeneity, selection or new-confirmation claim is made.}
""",
    "table_scaling_sensitivity.tex": r"""% Simplified prior-study table: scaling-transform sensitivity.
\begin{tabular}{lrrrrrr}
\hline
Scope & Units & Frozen median & Alternative median & Median paired diff & Q1 diff & Q3 diff \\
\hline
\texttt{pooled} & 45684 & 1.860 & 2.231 & 0.213 & $-$0.021 & 0.721 \\
\texttt{seasonal\_reg\_on} & 11421 & 1.553 & 1.848 & 0.183 & 0.048 & 0.491 \\
\texttt{no\_transfer} & 11421 & 2.873 & 3.279 & 0.365 & 0.066 & 0.877 \\
\texttt{transfer\_only} & 11421 & 2.207 & 2.198 & 0.001 & $-$0.403 & 0.335 \\
\texttt{target\_only} & 11421 & 1.334 & 1.834 & 0.414 & 0.015 & 1.001 \\
\hline
\end{tabular}

\smallskip
\noindent{\footnotesize Descriptive only: dependent repeated series and overlapping origins. Difference is alternative minus frozen Relative MAE; positive means the alternative transform is worse on that unit. The estimand is the full alternative scaling pipeline, not a pure transform-only effect.}
""",
    "table_negative_control.tex": r"""% Simplified prior-study table: S&P-overlap negative-control sensitivity.
\begin{tabular}{lrrrrr}
\hline
Arm & Cells & Units & Median & Q1 & Q3 \\
\hline
\texttt{transfer\_gold} & 24 & 288 & 1.3942 & 1.1094 & 1.9257 \\
\texttt{transfer\_gold\_smp} & 24 & 288 & 1.3551 & 1.1026 & 1.7387 \\
\hline
\end{tabular}

\smallskip
\begin{tabular}{lrrrr}
\hline
Contrast & n paired & Median paired diff & CI low & CI high \\
\hline
\texttt{transfer\_gold$-$transfer\_gold\_smp} & 288 & 0.0825 & $-$0.0540 & 0.1476 \\
\hline
\end{tabular}

\smallskip
\begin{tabular}{lrrrr}
\hline
Origin block & Median gold & Median S\&P & Median diff & Negative-transfer rate \\
\hline
\texttt{2023-H1} & 1.5146 & 1.3492 & 0.1219 & 0.9306 \\
\texttt{2023-H2} & 1.1663 & 1.3139 & $-$0.1235 & 0.3750 \\
\texttt{2024-H1} & 1.4711 & 1.3331 & 0.1132 & 0.6944 \\
\texttt{2024-H2} & 1.4508 & 1.4653 & 0.0630 & 0.5417 \\
\hline
\end{tabular}

\smallskip
\noindent{\footnotesize Descriptive high-weight-subset sensitivity; intervals are descriptive, not nominal confidence intervals. The high-weight list is an approximate non-point-in-time proxy, and the configuration is main-style rather than the selected configuration.}
""",
    "table_four_arm.tex": r"""% Simplified prior-study table: four-arm retrospective development ablation.
\begin{tabular}{llrrrr}
\hline
Arm & Config & n units & Median & Q1 & Q3 \\
\hline
1 & \texttt{target\_only} & 8925 & 1.305 & 1.048 & 1.798 \\
2 & \texttt{transfer\_only} & 8925 & 1.226 & 0.911 & 1.840 \\
3 & \texttt{context\_group} & 8925 & 4.424 & 2.538 & 7.950 \\
4 & \texttt{combined} & 8925 & 1.251 & 0.990 & 1.832 \\
\hline
\end{tabular}

\smallskip
\begin{tabular}{lrrrr}
\hline
Contrast & n paired & Median diff & Q1 diff & Q3 diff \\
\hline
\texttt{transfer\_only\_minus\_target\_only} & 8925 & $-$0.058 & $-$0.363 & 0.315 \\
\texttt{context\_group\_minus\_target\_only} & 8925 & 2.953 & 1.230 & 6.199 \\
\texttt{combined\_minus\_context\_group} & 8925 & $-$2.957 & $-$6.320 & $-$1.219 \\
\texttt{combined\_minus\_transfer\_only} & 8925 & $-$0.029 & $-$0.452 & 0.392 \\
\texttt{interaction\_difference\_in\_differences} & 8925 & $-$2.883 & $-$6.371 & $-$1.122 \\
\texttt{main\_effect\_transfer} & 8925 & $-$1.510 & $-$3.152 & $-$0.613 \\
\texttt{main\_effect\_hierarchy} & 8925 & 1.509 & 0.590 & 3.056 \\
\hline
\end{tabular}

\smallskip
\noindent{\footnotesize Post-hoc retrospective development analysis only; arms are non-factorial and units are dependent across overlapping origins. No confirmation, causal, interaction or significance claim is made.}
""",
    "table_calibration.tex": r"""% Simplified prior-study table: stored-artifact calibration on the partial ADVI panel.
\begin{tabular}{lllrrr}
\hline
Study & Split & Config & Empirical coverage & CRPS mean & PIT mean \\
\hline
\texttt{smart\_home} & \texttt{origin\_jul} & \texttt{main} & 1.0000 & 0.341 & 0.3486 \\
\texttt{smart\_home} & \texttt{origin\_jul} & \texttt{no\_transfer} & 1.0000 & 0.330 & 0.3588 \\
\texttt{smart\_home} & \texttt{primary} & \texttt{main} & 0.9231 & 0.439 & 0.2948 \\
\texttt{smart\_home} & \texttt{primary} & \texttt{no\_transfer} & 0.9606 & 0.422 & 0.3029 \\
\texttt{stocks} & 2023-01-01 & \texttt{no\_transfer} & 1.0000 & 12089.924 & 0.6548 \\
\texttt{stocks} & 2023-01-01 & \texttt{seasonal\_reg\_on} & 0.8450 & 15721.554 & 0.6328 \\
\texttt{stocks} & 2023-01-01 & \texttt{target\_only} & 1.0000 & 3441.800 & 0.5637 \\
\texttt{stocks} & 2023-01-01 & \texttt{transfer\_only} & 1.0000 & 3764.720 & 0.5973 \\
\hline
\end{tabular}

\smallskip
\noindent{\footnotesize Partial 10-cell mean-field ADVI panel; mean-field ADVI is not a NUTS posterior. Points within a cell are dependent. Descriptive only; no full-panel, convergence or calibrated-interval-validity claim.}
""",
    "table_parametric_sensitivity.tex": r"""% Simplified prior-study table: parametric-transfer sensitivity.
\begin{tabular}{ll}
\hline
Decision item & Value \\
\hline
decision & \texttt{sensitivity\_not\_required} \\
n\_sources\_all & 26 \\
n\_scalars\_all & 332 \\
n\_eligible\_sources & 2 \\
n\_eligible\_scalars & 20 \\
n\_eligible\_flagged & 0 \\
n\_descriptive\_only\_sources & 24 \\
n\_descriptive\_only\_scalars & 312 \\
n\_descriptive\_only\_flagged & 0 \\
n\_stocks\_usable & 0 \\
n\_stocks\_under\_mixed\_descriptive\_only & 24 \\
max\_abs\_skewness\_all & 0.775317 \\
max\_bimodality\_coefficient\_all & 0.453910 \\
max\_abs\_skewness\_eligible & 0.118677 \\
max\_bimodality\_coefficient\_eligible & 0.361482 \\
n\_dropped\_scalars & 0 \\
\hline
\end{tabular}

\par\medskip\noindent
\begin{tabular}{p{4cm} l r r l l}
\hline
Eligible source & Study & Scalars & Flagged & Source usable & Evidence eligible \\
\hline
smart-home origin\_apr & smart\_home & 10 & 0 & yes & yes \\
smart-home origin\_jul & smart\_home & 10 & 0 & yes & yes \\
\hline
\end{tabular}

\smallskip
\noindent{\footnotesize Pre-registered rule returned \texttt{sensitivity\_not\_required} for the evidence-eligible smart-home source draw sets; stock sources are descriptive-only and stock transfer sensitivity remains unresolved. Sarle BC is a moment-based heuristic, not a multimodality test; no moment-matching validation or alternative-approximation claim is made.}
""",
    "table_map_multistart.tex": r"""% Simplified prior-study table: MAP multi-start diagnostics.
\begin{tabular}{lrrrrr}
\hline
Config & Cells & Median distinct & Max distinct & $<2$ converged & Delivered not converged \\
\hline
\texttt{seasonal\_reg\_on} & 24 & 5.0 & 5.0 & 2 & 3 \\
\texttt{no\_transfer} & 24 & NA & NA & 24 & 24 \\
\texttt{transfer\_only} & 24 & 5.0 & 5.0 & 0 & 0 \\
\texttt{target\_only} & 24 & 5.0 & 5.0 & 0 & 0 \\
\hline
\end{tabular}

\smallskip
\noindent{\footnotesize Median and maximum distinct counts are over cells with at least two converged starts; delivered not converged counts cells whose lowest-objective start has non-zero status. Counts are distinct final parameter vectors, not certified optima; no KKT check is recorded.}
""",
    "table_posterior_predictive.tex": r"""% Simplified prior-study table: protocol section 11 six-category coverage.
\begin{tabular}{l p{4cm} p{2cm} r r}
\hline
Cat. & PROTOCOL requirement & Status & Cells & Cases \\
\hline
1 & the selected transfer model & partial & 5 & not derivable \\
2 & the selected non-transfer Vangja model & partial & 5 & not derivable \\
3 & the main probabilistic baseline (where available) & absent & 0 & 0 \\
4 & representative successful-transfer cases & partial & 2 & 5 \\
5 & representative negative-transfer cases & partial & 2 & 5 \\
6 & a representative covariance-capable source comparison & absent & 0 & 0 \\
\hline
\end{tabular}

\smallskip
\noindent{\footnotesize Partial 10-cell mean-field ADVI panel; mean-field ADVI is not a NUTS posterior. Categories 3 (probabilistic baseline) and 6 (covariance-capable source comparison) are absent; no full-panel, convergence or calibrated-interval-validity claim is made.}
""",
    "table_covariance_evaluation.tex": r"""% Simplified prior-study table: covariance-transfer evaluation.
\begin{tabular}{l l r r l}
\hline
Row & Label & Origins & Sources usable & Covariance usable \\
\hline
\texttt{main} & main contribution & 24 & 0 & no \\
\texttt{secondary} & secondary contribution & 24 & 0 & no \\
\texttt{package\_capability\_only} & package capability only & 24 & 0 & no \\
\texttt{no\_empirical\_claim} & no empirical covariance claim & 24 & 0 & no \\
\hline
\end{tabular}

\smallskip
\begin{tabular}{l r r r r}
\hline
Scope & Paired units & Joint median & Marginal median & Median diff \\
\hline
pooled & 22842 & 1.8015 & 1.5483 & $-$0.0616 \\
twin:seasonal\_reg\_on\_marginal & 11421 & 1.5535 & 1.5806 & $-$0.0180 \\
twin:transfer\_only\_marginal & 11421 & 2.2071 & 1.5172 & $-$0.4435 \\
\hline
\end{tabular}

\smallskip
\noindent{\footnotesize Selected pre-declared outcome \texttt{no\_empirical\_claim}: no source posterior meets the usability gate, so no covariance evidence exists. Targets are MAP residual heuristics, not posterior predictives; paired units are dependent; the descriptive point-forecast contrast is not covariance-preservation, calibration, accuracy, significance, selection or ranking evidence.}
""",
    "table_repeated_seeds.tex": r"""% Simplified prior-study table: repeated-seed robustness.
\begin{tabular}{lrrrrr}
\hline
Stocks config & Seeds & Cells & Median min & Median max & Median range \\
\hline
\texttt{no\_transfer} & 3 & 72 & 2.872770 & 2.872770 & 0.000000 \\
\texttt{seasonal\_reg\_on} & 3 & 72 & 1.553483 & 1.553483 & 0.000000 \\
\texttt{target\_only} & 3 & 72 & 1.334001 & 1.334001 & 0.000000 \\
\texttt{transfer\_only} & 3 & 72 & 2.207114 & 2.207114 & 0.000000 \\
\hline
\end{tabular}

\par\medskip\noindent
\begin{tabular}{llrrrr}
\hline
Smart-home config & Split & Seeds & Cells & Median min & Median max \\
\hline
\texttt{main} & origin\_apr & 3 & 3 & 0.892182 & 0.892182 \\
\texttt{main} & origin\_jul & 3 & 3 & 0.826495 & 0.826495 \\
\texttt{main} & primary & 3 & 3 & 0.892182 & 0.892182 \\
\texttt{no\_transfer} & origin\_apr & 3 & 3 & 1.533393 & 1.533393 \\
\texttt{no\_transfer} & origin\_jul & 3 & 3 & 1.121605 & 1.121605 \\
\texttt{no\_transfer} & primary & 3 & 3 & 1.533393 & 1.533393 \\
\texttt{main} & all splits & 3 & 9 & 0.826495 & 0.892182 \\
\texttt{no\_transfer} & all splits & 3 & 9 & 1.121605 & 1.533393 \\
\hline
\end{tabular}

\par\medskip\noindent{\footnotesize Across-seed ranges are zero throughout this panel (MAP determinism/plumbing, not a seed distribution or uncertainty estimate). Stocks: 12 config-seed rows, 288 MAP cells, 137052 scored units, zero failures. Smart-home: 18 cells x 4 units = 72 units over 2 configs x 3 splits x 3 seeds, retrospective only.}
""",
    "table_seasonal_diagnostics.tex": r"""% Simplified prior-study table: seasonal-potential diagnostics.
\begin{tabular}{lllrrr}
\hline
Study & Split & Config & Iters & Blocks & Tail rel change \\
\hline
smart\_home & origin\_apr & \texttt{main} & 8000 & 4 & 0.029964 \\
smart\_home & origin\_apr & \texttt{no\_transfer} & 8000 & 4 & 0.026956 \\
smart\_home & origin\_jul & \texttt{main} & 4000 & 2 & 0.036674 \\
smart\_home & origin\_jul & \texttt{no\_transfer} & 6000 & 3 & 0.035130 \\
smart\_home & primary & \texttt{main} & 8000 & 4 & 0.029964 \\
smart\_home & primary & \texttt{no\_transfer} & 8000 & 4 & 0.026956 \\
stocks & 2023-01-01 & \texttt{no\_transfer} & 8000 & 4 & 0.012766 \\
stocks & 2023-01-01 & \texttt{seasonal\_reg\_on} & 8000 & 4 & 0.031203 \\
stocks & 2023-01-01 & \texttt{target\_only} & 6000 & 3 & 0.021812 \\
stocks & 2023-01-01 & \texttt{transfer\_only} & 4000 & 2 & 0.026500 \\
\hline
\end{tabular}

\par\medskip\noindent
\begin{tabular}{lr}
\hline
Decision item & Value \\
\hline
decision & \texttt{smoothing\_not\_required} \\
model\_change\_applied & no \\
elbo\_cells & 10 \\
settled\_cells & 10 \\
max\_tail\_rel\_change & 0.036674 \\
min\_iterations & 4000 \\
max\_iterations & 8000 \\
\hline
\end{tabular}

\par\medskip\noindent
\begin{tabular}{lrrrrr}
\hline
Sub-check & Rows/cells & Active & Near boundary & Margin max & Usable \\
\hline
cap boundary row & 94400 & 0.000000 & 0.000000 & $-$0.221696 & ok \\
MAP multi-start boundary & 24 & 0 & 0 & 0 & -- \\
NUTS source rows & 24 & 0 & -- & -- & 0 \\
NUTS mechanism rows & 8 & 0 & -- & -- & 0 \\
NUTS temperature rows & 2 & 0 & -- & -- & 2 \\
\hline
\end{tabular}

\par\medskip\noindent{\footnotesize The unchanged pre-registered rule returned \texttt{smoothing\_not\_required} on the fixed 10-cell mean-field ADVI panel; no smoothing/model change was applied and no smoothed-model comparison was run. Mean-field ADVI is not a NUTS posterior; all 34 sealed NUTS rows are cap-inactive and no cap-active real-target NUTS fit exists.}
""",
}


def simplify_legacy_table(rel: str, text: str) -> str:
    name = rel.rsplit("/", 1)[-1]
    return TABLES.get(name, text)


__all__ = ["simplify_legacy_table", "TABLES"]
