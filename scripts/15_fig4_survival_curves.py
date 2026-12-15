"""
Figure 4 (main text): pooled time-to-reported-failure Kaplan-Meier curves by linkage
family. Unique information: the TIME dimension -- how long a chemistry survives
before a failure is reported -- which no other figure in this project shows (every
other figure/table is outcome-at-a-single-tested-duration, not a function of
duration itself).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("data/survival_time_to_failure.json"))
curves = d["km_curves"]

COLORS = {
    "imine": "#2b6cb0", "hydrazone": "#c53030", "boronate_ester": "#b7791f",
    "keto-enamine": "#2f855a",
}

fig, ax = plt.subplots(figsize=(7.5, 5.5))
for fam, c in curves.items():
    t = c["times"]
    s = c["survival"]
    color = COLORS.get(fam, "#4a5568")
    ax.step(t, s, where="post", label=f"{fam} (n={c['n']}, {c['n_papers']} papers)",
             color=color, linewidth=2.3, zorder=3)
    ax.fill_between(t, s, 0, step="post", color=color, alpha=0.16, zorder=2)

ax.set_xscale("symlog", linthresh=1)
ax.set_xlabel("Exposure duration (days, log scale)", fontsize=11)
ax.set_ylabel("Fraction still reported “stable”\n(pooled-literature Kaplan-Meier estimate)", fontsize=11)
ax.set_ylim(-0.02, 1.05)
ax.axhline(0.5, color="#cbd5e0", lw=0.8, linestyle=":")
ax.set_title(
    f"Pooled time-to-reported-failure, acid/base exposure\n"
    f"k-sample log-rank test across these four families: "
    f"$\\chi^2$={d['logrank_chi2']:.1f}, $p$={d['logrank_pvalue']:.4f}",
    fontsize=11.5,
)
ax.legend(fontsize=9.5, loc="upper right", frameon=True)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

fig.tight_layout()
fig.savefig("figures/fig4_survival_curves.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig4_survival_curves.png")
