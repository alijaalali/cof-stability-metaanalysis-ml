"""
Williams-plot / leverage applicability-domain diagnostic: standardized held-out
residual (Random Forest, the reference model) vs. design-matrix leverage (hat
value), the standard chemometrics/QSAR check for whether a record sits inside the
model's training-data applicability domain. Leverage is a property of the design
matrix alone (one-hot linkage family/medium/severity plus scaled numeric features),
not of any specific model's fit, so this diagnostic transfers directly from a
continuous-regression setting to this classification one.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("data/ml_comprehensive_diagnostics.json"))
lev = np.array(d["leverage"]["values"])
std_resid = np.array(d["leverage"]["standardized_residual"])
h_star = d["leverage"]["warning_threshold"]
fam = np.array(d["linkage_family"])

valid = ~np.isnan(std_resid)
families = sorted(set(fam))
cmap = plt.get_cmap("tab20")
fam_color = {f: cmap(i % 20) for i, f in enumerate(families)}
colors = [fam_color[f] for f in fam[valid]]

fig, ax = plt.subplots(figsize=(11.8, 6.8))
ax.scatter(lev[valid], std_resid[valid], s=26, c=colors, alpha=0.75, edgecolor="black", linewidth=0.3)
ax.axhline(3, color="#c53030", linestyle="--", linewidth=1.3)
ax.axhline(-3, color="#c53030", linestyle="--", linewidth=1.3, label="$\\pm$3 standardized residual")
ax.axvline(h_star, color="#1a202c", linestyle=":", linewidth=1.5, label=f"leverage warning $h^*=3p/n={h_star:.2f}$")

n_outside = int(((np.abs(std_resid[valid]) > 3) | (lev[valid] > h_star)).sum())
n_total = int(valid.sum())

ax.set_xlabel("Leverage (hat value, design-matrix only)", fontsize=13.5)
ax.set_ylabel("Standardized held-out residual\n(Random Forest, reference model)", fontsize=13.5)
ax.set_title(f"Williams plot: applicability-domain diagnostic\n"
             f"{n_outside}/{n_total} records fall outside the domain (high leverage and/or $|$residual$|>3$)",
             fontsize=14)
threshold_legend = ax.legend(fontsize=10.5, loc="upper right")
ax.add_artist(threshold_legend)
family_handles = [
    plt.Line2D([0], [0], marker="o", linestyle="None", markersize=8,
               markerfacecolor=fam_color[f], markeredgecolor="black", markeredgewidth=0.3, label=f)
    for f in families
]
ax.legend(handles=family_handles, title="Linkage family (point color)", fontsize=9,
          title_fontsize=9.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

fig.tight_layout()
fig.savefig("figures/fig14_williams_plot.png", dpi=220, bbox_inches="tight")
print(f"wrote figures/fig14_williams_plot.png ({n_outside}/{n_total} outside domain)")
