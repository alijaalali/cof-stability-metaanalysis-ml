# Chemistry-dependence of covalent organic framework (COF) chemical stability: a literature meta-analysis

Data and analysis code for a literature-compiled meta-analysis of covalent organic
framework (COF) chemical stability. 539 stability-test records were extracted from 74
published papers (acid, base, water, organic-solvent, humidity, and redox exposure
tests), covering 14 coarse linkage-chemistry families (imine, keto-enamine, olefin,
hydrazone, boronate ester, thiazole/oxazole, and others). The central question: does
the field's common claim that some linkage chemistries are "more stable" than others
actually hold up once the data are assembled, matched on test condition, and examined
with more than one independent method -- and how reliable is the underlying literature
record itself (reporting completeness, independent replication, publication bias)?

Four largely independent analytical lenses are applied to the chemistry-dependence
question: (1) same-study, identical-condition before/after matched pairs where a paper
itself converts one linkage chemistry into another; (2) a multivariate model
controlling for test severity and medium simultaneously; (3) grouped (by-paper)
cross-validated machine-learning classifiers, spanning fifteen model families
(linear, margin-based, instance-based, probabilistic, tree, ensemble, and
neural-network), testing whether chemistry adds real predictive signal beyond test
condition; and (4) a pooled time-to-reported-failure (survival) analysis. These are
cross-checked against meta-analysis diagnostics (reporting-completeness audit, funnel
plot / Egger's test for publication bias, leave-one-paper-out and
leave-one-group-out robustness checks).

## Pipeline

Scripts are numbered in the order they are meant to be run. All paths are relative to
the repository root (run scripts from this directory, not from inside `scripts/`).

1. `01_clean_and_normalize.py` -- cleans the raw extraction CSV into an
   analysis-ready table (`data/cof_stability_clean.csv`), adding derived columns:
   coarse linkage family, duration in days/cycles, a rule-based severity tier for
   acid/base tests, and a numeric 0/0.5/1 stability code.
2. `02_reporting_completeness.py` -- audits what fraction of records/papers give a
   real quantitative retention number vs. only a qualitative stable/unstable call.
3. `03_same_study_chemistry_dependence.py` -- the project's central result: matches
   same-study "before" (precursor) and "after" (converted linkage) records tested
   under an identical condition, classifies each pair as support/reversal/no-change,
   and group-level cluster-bootstraps the support rate.
4. `04_comparability_check.py` -- checks whether the same COF, tested under the same
   condition, is ever reported by two or more independent papers (an ICC-style
   replication check).
5. `05_crosspaper_family_descriptive.py` -- secondary, explicitly correlational
   cross-paper stability rate by linkage family x severity tier (acid/base only).
6. `06_mixed_effects_variance_partition.py` -- multivariate GEE model of stability
   on linkage family, severity, and medium together, with a paper-level
   cluster-bootstrap CI and a between-paper variance share (ICC analog).
7. `07_ml_classifier_feature_importance.py` -- grouped (by-paper) cross-validated
   classifiers spanning fifteen model families (logistic regression, ridge
   classification, linear/RBF support vector machines, k-nearest neighbors, Gaussian
   naive Bayes, decision tree, Random Forest, Extra Trees, Gradient Boosting,
   histogram-based gradient boosting, AdaBoost, bagging, a multilayer perceptron, and
   linear discriminant analysis) testing how much adding linkage chemistry improves
   prediction of reported stability beyond test condition alone, plus block-level
   permutation importance.
8. `08_survival_time_to_failure.py` -- pooled-literature Kaplan-Meier time-to-
   reported-failure curves by linkage family, with a log-rank test and paper-level
   cluster-bootstrap CIs on median survival.
9. `09_independence_robustness_checks.py` -- leave-one-conversion-group-out
   jackknife on the matched-pair support rate (plus a stricter condition-matching
   variant), and an approximate first-author-surname concentration check.
10. `10_year_trend_reporting.py` -- tests whether quantitative-reporting
    completeness is improving over time (paper-level logistic regression + Spearman
    correlation).
11. `11_build_references.py` -- builds a Crossref-verified bibliography (every
    data-source paper plus background/method references), fetched live from the
    Crossref API.
12. `12_fig_schematic_overview.py` -- study-design overview figure.
13. `13_fig2_matched_pairs_slope.py` -- per-group before/after slope figure for the
    matched-pair analysis.
14. `14_fig3_multivariate_forest.py` -- forest plot of the multivariate model's
    family coefficients.
15. `15_fig4_survival_curves.py` -- Kaplan-Meier survival-curve figure.
16. `16_fig5_ml_ablation_importance.py` -- ML ablation (AUC delta) and permutation-
    importance figure.
17. `17_fig6_si_heatmap.py` -- family x severity-tier stability-rate heatmap (SI).
18. `18_fig7_si_year_trend.py` -- year-trend figure (SI).
19. `19_build_si_data_table.py` -- builds a standalone LaTeX table fragment listing
    every extracted record with its source citation key.
20. `20_reporting_precision_bias.py` -- tests whether qualitative-only claims report
    "stable" at a different rate than quantitative ones (a reporting-bias check).
21. `21_medium_family_breakdown.py` -- extends the family-level view to all test
    media, not just acid/base.
22. `22_dose_response_analysis.py` -- continuous dose-response regression of
    stability on log-concentration, acid and base separately.
23. `23_survivorship_structure.py` -- quantifies the dataset's survivorship-bias
    structure (standalone claims vs. same-study before/after records).
24. `24_funnel_plot_analysis.py` -- funnel-plot/Egger's-test publication-bias
    diagnostic.
25. `25_ml_classifier_loo_robustness.py` -- leave-one-paper-out robustness check,
    across all fifteen model families, on the ML chemistry-added-value result
    (long-running; best submitted as a batch job).
26. `26_fig8_medium_family_heatmap.py` -- all-media family heatmap figure.
27. `27_fig9_dose_response.py` -- dose-response figure.
28. `28_fig10_conversion_flow.py` -- linkage-conversion flow diagram.
29. `29_fig11_convergence_summary.py` -- convergence-of-evidence summary figure
    across the three independent chemistry-dependence analyses.
30. `30_fig12_funnel_plot.py` -- funnel-plot figure.
31. `31_graphical_abstract_version1.py`, `31b_graphical_abstract_version2.py` --
    two alternate graphical-abstract layouts.
32. `32_si_table_ml_full_results.py` -- builds a supplementary table of the full
    grouped-CV results (both feature sets) for all fifteen classifier families.
33. `33_comprehensive_ml_diagnostics.py` -- a second, independently-refit grouped-CV
    pass (20 repeats) that keeps every individual held-out predicted probability,
    not just the aggregate statistics from step 7: design-matrix leverage (hat
    values) for an applicability-domain check, a comprehensive error-metric battery
    on (predicted probability, label) pairs, a per-linkage-family error breakdown,
    Taylor-diagram summary statistics for all fifteen models, and SHAP values for
    the Random Forest model on one representative held-out split.
34. `34_fig_parity_plot.py` -- predicted-probability-vs-true-label figure, in-sample
    vs. held-out, for the model with the lowest held-out MAE.
35. `35_fig_williams_leverage.py` -- Williams-plot applicability-domain diagnostic
    (leverage vs. standardized residual), colored by linkage family.
36. `36_fig_taylor_diagram.py` -- Taylor diagram (correlation and standard
    deviation of held-out predictions vs. the true label) for all fifteen models.
37. `37_fig_family_error_breakdown.py` -- held-out prediction error by linkage
    family, for the model from step 33.
38. `38_fig_shap_summary.py` -- SHAP feature-attribution summary figure for the
    Random Forest model.
39. `39_si_table_error_metrics.py` -- builds supplementary tables of the full
    error-metric battery (scale-dependent, percentage/relative, and
    goodness-of-fit metrics) for all fifteen classifier families.

Each `fig*.py` / figure-building script writes PNGs to a local `figures/` directory
(created on first run); rendered figures are not distributed in this repository.
Each analysis script writes its numeric results to a JSON or CSV file under `data/`.

## Data

- `data/cof_stability_extraction.csv` -- the raw, per-record literature extraction:
  one row per stability-test result as reported in a source paper, with the source
  DOI/author/year, COF/material name, linkage category, test medium/reagent/
  concentration/duration/temperature, and the reported qualitative and (where
  available) quantitative outcome.
- `data/cof_stability_clean.csv` -- the same data after `01_clean_and_normalize.py`
  adds: a coarse `linkage_family` grouping, `duration_days`/`duration_cycles`,
  a rule-based `severity_tier` for acid/base tests, and a numeric `binary_stable`
  (1/0.5/0) outcome code. This is the table every other script reads.

## Requirements

Python 3.10+; pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, requests, shap.
