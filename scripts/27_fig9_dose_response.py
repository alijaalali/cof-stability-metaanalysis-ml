"""
Figure 9 (SI): dose-response -- binned mean P(stable) vs. log10(concentration, M),
acid and base separately. Unique information: a continuous exposure axis, which
every other figure (severity-tier heatmaps, GEE forest) collapses into 3 discrete
bins.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("data/dose_response_analysis.json"))
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
colors = {"acid": "#c53030", "base": "#2b6cb0"}
for ax, med in zip(axes, ["acid", "base"]):
    pts = d["binned_curve"][med]
    x = [p["mean_log10"] for p in pts]
    y = [p["mean_stable"] for p in pts]
    n = [p["n"] for p in pts]
    sizes = [20 + 8 * nn for nn in n]
    ax.scatter(x, y, s=sizes, color=colors[med], alpha=0.8, edgecolor="black", linewidth=0.5)
    fit = d["gee_fits"].get(med, {})
    if "coef_log10_conc" in fit:
        xx = np.linspace(min(x) - 0.3, max(x) + 0.3, 50)
        yy = np.mean(y) + fit["coef_log10_conc"] * (xx - np.mean(x))
        ax.plot(xx, yy, "--", color=colors[med], lw=1.3,
                label=f"slope={fit['coef_log10_conc']:+.3f}, p={fit['p']:.2f}")
        ax.legend(fontsize=8.5, loc="lower left")
    ax.set_xlabel(f"log$_{{10}}$(concentration, M) -- {med}", fontsize=10.5)
    ax.set_ylim(-0.05, 1.08)
    ax.set_title(med.capitalize(), fontsize=11)
axes[0].set_ylabel("Mean reported stability\n(binned; marker size = n records)", fontsize=10)
fig.suptitle("Dose-response: concentration vs. reported stability\n"
             "point size $\\propto$ records per bin; neither slope differs from zero", fontsize=11.5)
fig.tight_layout()
fig.savefig("figures/fig9_dose_response.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig9_dose_response.png")
