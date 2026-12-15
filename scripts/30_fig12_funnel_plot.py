"""
Figure 12 (SI): funnel plot -- the standard meta-analysis small-study-
effect/publication-bias diagnostic, absent elsewhere in the paper. Arcsine-
transformed per-paper stability effect (standalone claims only) vs. precision
(1/SE), with the pooled mean as a reference line and pseudo-95% confidence funnel.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("data/funnel_plot_analysis.json"))
pts = d["points"]
eff = np.array([p["arcsine_effect"] for p in pts])
se = np.array([p["se"] for p in pts])
n = np.array([p["n_records"] for p in pts])

pooled = np.average(eff, weights=1 / se**2)

fig, ax = plt.subplots(figsize=(6.5, 5.8))
ax.scatter(eff, se, s=28 + 6 * n, color="#2b6cb0", alpha=0.75, edgecolor="black", linewidth=0.4)
ax.axvline(pooled, color="black", lw=1.2, linestyle="--", label="precision-weighted mean")

se_grid = np.linspace(min(se), max(se), 100)
ax.plot(pooled + 1.96 * se_grid, se_grid, color="gray", lw=1.0, linestyle=":")
ax.plot(pooled - 1.96 * se_grid, se_grid, color="gray", lw=1.0, linestyle=":", label="pseudo-95% funnel")

ax.invert_yaxis()
ax.set_xlabel("arcsine-transformed stability effect (per paper)", fontsize=10.5)
ax.set_ylabel("standard error (1/precision)\nlarger papers near top", fontsize=10.5)
ax.set_title(f"Funnel plot, standalone claims only\n"
             f"Egger intercept={d['egger_intercept']:.2f}, p={d['egger_intercept_p']:.2f} "
             f"(no significant asymmetry)", fontsize=11)
ax.legend(fontsize=8.5, loc="lower left")
fig.tight_layout()
fig.savefig("figures/fig12_funnel_plot.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig12_funnel_plot.png")
