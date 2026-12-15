"""
Figure 3 (main text): multivariate (GEE) chemistry-dependence forest plot.

Unique information: effect size AND uncertainty for each linkage family's
stability difference from imine, AFTER controlling for test severity and medium in
one model -- distinct from Figure 2 (which shows raw before/after values for
same-study pairs only) and distinct from the plain bivariate rates a reader could
compute from the descriptive reporting-completeness tables.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("data/mixed_effects_variance_partition.json"))
rows = d["family_fixed_effects_vs_imine"]
rows = sorted(rows, key=lambda r: r["coef_vs_imine"])

fig, ax = plt.subplots(figsize=(7.8, 4.8))
y = np.arange(len(rows))
for i, r in enumerate(rows):
    lo, hi = r["boot_ci_lo"], r["boot_ci_hi"]
    point = r["coef_vs_imine"]
    color = "#2f855a" if r["boot_ci_excludes_zero"] and point > 0 else (
        "#c53030" if r["boot_ci_excludes_zero"] and point < 0 else "#a0aec0")
    ax.plot([lo, hi], [i, i], color=color, lw=2.4, zorder=2)
    ax.scatter([point], [i], color=color, s=70, zorder=3, edgecolor="black", linewidth=0.6)

ax.axvline(0, color="#1a202c", lw=1.2, linestyle="--", zorder=1)
labels = [f"{r['family']} (n={r['n_records']}, {r['n_papers']} papers)" for r in rows]
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=10)
ax.set_xlabel("GEE coefficient vs. imine (controlling for severity + medium),\n"
              "paper-level cluster-bootstrap 95% CI", fontsize=10.5)
ax.set_title("Multivariate chemistry-dependence test\n"
              "acid/base records, defined severity tier only", fontsize=12)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], marker="o", color="#2f855a", linestyle="None", markersize=8,
           label="more stable than imine (CI excludes 0)"),
    Line2D([0], [0], marker="o", color="#a0aec0", linestyle="None", markersize=8,
           label="not distinguishable from imine"),
]
ax.legend(handles=legend_elems, loc="lower right", fontsize=8.5, frameon=True)

fig.tight_layout()
fig.savefig("figures/fig3_multivariate_forest.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig3_multivariate_forest.png")
