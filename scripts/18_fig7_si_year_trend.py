"""
SI Figure S2: paper-level quantitative-reporting rate by year, with logistic fit.
Unique information: the TEMPORAL dimension, not shown by any family- or
chemistry-sliced figure elsewhere in the paper.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = json.load(open("data/year_trend_reporting.json"))
by_year = pd.DataFrame(d["by_year_quant_rate"])

fig, ax = plt.subplots(figsize=(7.0, 4.8))
ax.scatter(by_year.year, by_year.rate, s=by_year.n * 14, color="#2b6cb0", alpha=0.75,
           edgecolor="black", linewidth=0.6, zorder=3, label="yearly rate (point size = n papers)")

# logistic fit line (from the saved paper-level logit coefficients)
years_line = np.linspace(by_year.year.min(), by_year.year.max(), 100)
coef = d["logit_year_coef"]
intercept_est = np.log(d["overall_quant_rate"] / (1 - d["overall_quant_rate"])) - coef * by_year.year.mean()
logit_line = intercept_est + coef * years_line
prob_line = 1 / (1 + np.exp(-logit_line))
ax.plot(years_line, prob_line, color="#c53030", linewidth=2.2, linestyle="--",
        label=f"logistic trend (OR/year={d['odds_ratio_per_year']:.2f}, p={d['logit_year_pvalue']:.3f})")

ax.set_xlabel("Publication year", fontsize=11)
ax.set_ylabel("Fraction of papers reporting\n≥1 quantitative retention number", fontsize=10.5)
ax.set_ylim(-0.05, 1.08)
ax.set_title(f"Quantitative-reporting rate over time\n"
             f"Spearman $\\rho$={d['spearman_rho']:.2f}, $p$={d['spearman_pvalue']:.4f} "
             f"-- exploratory, see caveats", fontsize=11)
ax.legend(fontsize=8.5, loc="upper right")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

fig.tight_layout()
fig.savefig("figures/figS2_year_trend.png", dpi=220, bbox_inches="tight")
print("wrote figures/figS2_year_trend.png")
