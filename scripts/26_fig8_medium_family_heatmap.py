"""
Figure 8 (main or SI): linkage family x FULL test medium stability-rate heatmap.
Unlike Figure S1 (family x severity, acid/base only), this recovers the ~48% of the
dataset -- water, organic solvent, humidity, redox agents -- that no other figure in
the paper breaks down by family. Same small-n honesty styling as Figure S1
(italic/low-contrast annotation for thin cells).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("data/medium_family_breakdown.json"))
families = d["families_shown"]
cells = d["cells"]
MEDIA = ["acid", "base", "water", "organic_solvent", "humidity",
         "reducing_agent", "oxidizing_agent", "water_vapor"]
MEDIA_LABELS = ["Acid", "Base", "Water", "Org.\nsolvent", "Humidity",
                 "Reducing\nagent", "Oxidizing\nagent", "Water\nvapor"]

rate = np.full((len(families), len(MEDIA)), np.nan)
n_rec = np.full((len(families), len(MEDIA)), 0)
n_pap = np.full((len(families), len(MEDIA)), 0)
for i, fam in enumerate(families):
    for j, med in enumerate(MEDIA):
        c = cells.get(fam, {}).get(med)
        if c:
            rate[i, j] = c["stable_rate"]
            n_rec[i, j] = c["n_records"]
            n_pap[i, j] = c["n_papers"]

fig, ax = plt.subplots(figsize=(8.6, 7.6))
im = ax.imshow(rate, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(MEDIA)))
ax.set_xticklabels(MEDIA_LABELS, fontsize=9.5)
ax.set_yticks(range(len(families)))
ax.set_yticklabels(families, fontsize=10)
for i in range(len(families)):
    for j in range(len(MEDIA)):
        if not np.isnan(rate[i, j]):
            txt_color = "black" if 0.3 < rate[i, j] < 0.75 else "white"
            thin = n_pap[i, j] <= 2
            label = f"{rate[i, j]:.2f}\n({n_rec[i,j]},{n_pap[i,j]}p)"
            ax.text(j, i, label, ha="center", va="center", fontsize=7.3,
                     color=txt_color, fontweight="bold" if not thin else "normal",
                     style="italic" if thin else "normal")
        else:
            ax.text(j, i, "--", ha="center", va="center", fontsize=8, color="gray")

cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
cbar.set_label("Mean reported stability\n(0=unstable, 1=stable)", fontsize=9.5)
ax.set_title(f"Stability rate by linkage family × test medium, all media\n"
             f"({d['non_acid_base_records']}/{d['total_records']} records, "
             f"{100*d['non_acid_base_records']/d['total_records']:.0f}%, are non-acid/base)",
             fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig8_medium_family_heatmap.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig8_medium_family_heatmap.png")
