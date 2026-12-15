"""
Year trend in quantitative-reporting completeness, extending the reporting-
completeness audit.

02_reporting_completeness.py is a static snapshot: 33.8% of papers (25/74) report at
least one quantitative retention number. This asks whether that rate is improving over
time as the field matures. One paper-level
point per paper (not one point per record, to avoid weighting the trend toward papers
that happened to report many records), logistic regression of has_quantitative ~ year,
plus a simple Spearman correlation on the yearly aggregate rate as a non-parametric
cross-check.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

df = pd.read_csv("data/cof_stability_clean.csv")

paper_level = (
    df.assign(has_quant=df.outcome_metric != "qualitative_only")
    .groupby(["doi", "year"])["has_quant"]
    .any()
    .reset_index()
)
print(f"n papers = {len(paper_level)}, year range = "
      f"{paper_level.year.min()}-{paper_level.year.max()}")
print(f"Overall paper-level quantitative rate = {paper_level.has_quant.mean():.3f} "
      f"({int(paper_level.has_quant.sum())}/{len(paper_level)})")

by_year = paper_level.groupby("year").agg(n=("doi", "count"), n_quant=("has_quant", "sum"))
by_year["rate"] = by_year.n_quant / by_year.n
print("\nPer-year paper counts and quantitative rate:")
print(by_year)

rho, p_spear = spearmanr(by_year.index.values, by_year.rate.values)
print(f"\nSpearman correlation (year vs. yearly quantitative rate, one point per year) = "
      f"rho={rho:.3f}, p={p_spear:.4f}")

X = sm.add_constant(paper_level.year.astype(float))
y = paper_level.has_quant.astype(int)
logit = sm.Logit(y, X).fit(disp=0)
print("\nPaper-level logistic regression, has_quantitative ~ year:")
print(logit.summary())

coef = logit.params["year"]
pval = logit.pvalues["year"]
odds_ratio_per_year = float(np.exp(coef))
print(f"\nOdds ratio per year = {odds_ratio_per_year:.3f} (p={pval:.4f})")

# Secondary check: has the SHARE of extracted papers that are same-study conversion
# papers changed over time (does the field's own use of before/after controlled
# comparisons -- the backbone of the matched-pair analysis -- appear to be rising).
conv_by_year = (
    df.assign(is_conv=df.same_study_conversion_group.notna())
    .groupby(["doi", "year"])["is_conv"]
    .any()
    .reset_index()
    .groupby("year")
    .agg(n=("doi", "count"), n_conv=("is_conv", "sum"))
)
conv_by_year["rate"] = conv_by_year.n_conv / conv_by_year.n
print("\nPer-year share of papers that are same-study linkage-conversion papers:")
print(conv_by_year)

out = {
    "n_papers": int(len(paper_level)),
    "overall_quant_rate": round(float(paper_level.has_quant.mean()), 4),
    "by_year_quant_rate": by_year.reset_index().to_dict(orient="records"),
    "spearman_rho": round(float(rho), 4),
    "spearman_pvalue": round(float(p_spear), 4),
    "logit_year_coef": round(float(coef), 4),
    "logit_year_pvalue": round(float(pval), 4),
    "odds_ratio_per_year": round(odds_ratio_per_year, 4),
    "conversion_paper_share_by_year": conv_by_year.reset_index().to_dict(orient="records"),
    "notes": (
        "One point per paper (not per record) for the has_quantitative trend, to avoid "
        "weighting toward papers that happened to contribute many records. Year range "
        "spans 2011-2026, heavily right-skewed toward recent years (the literature-"
        "scoping search itself was not year-stratified, so this is a trend in what was "
        "actually extracted, not a formal bibliometric sample of the whole field over "
        "time) -- state this as a real limitation if the year-trend result is reported."
    ),
}
with open("data/year_trend_reporting.json", "w") as f:
    json.dump(out, f, indent=2, default=str)
print("\nSaved data/year_trend_reporting.json")
