"""
SI Figure S1: linkage family x severity-tier stability-rate heatmap (acid/base only).
Unique information: cross-slicing TWO variables at once (family and severity,
together), which no other figure in the paper shows -- Figure 3 (the multivariate
forest plot) collapses severity into a covariate rather than displaying it as its own
axis. Explicitly correlational, small-n cells annotated rather than hidden.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("data/cof_stability_clean.csv")
sub = df[df.test_medium.isin(["acid", "base"]) & df.severity_tier.isin(["mild", "moderate", "harsh"])]

TIERS = ["mild", "moderate", "harsh"]
families = sub.linkage_family.value_counts()
families = families[families >= 4].index.tolist()  # drop families with <4 total records in this subset

rate = np.full((len(families), len(TIERS)), np.nan)
n_papers = np.full((len(families), len(TIERS)), 0)
n_rec = np.full((len(families), len(TIERS)), 0)
for i, fam in enumerate(families):
    for j, tier in enumerate(TIERS):
        cell = sub[(sub.linkage_family == fam) & (sub.severity_tier == tier)]
        if len(cell) > 0:
            rate[i, j] = cell.binary_stable.mean()
            n_papers[i, j] = cell.doi.nunique()
            n_rec[i, j] = len(cell)

fig, ax = plt.subplots(figsize=(6.2, 7.2))
im = ax.imshow(rate, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(TIERS)))
ax.set_xticklabels([t.capitalize() for t in TIERS], fontsize=11)
ax.set_yticks(range(len(families)))
ax.set_yticklabels(families, fontsize=10)
for i in range(len(families)):
    for j in range(len(TIERS)):
        if not np.isnan(rate[i, j]):
            txt_color = "black" if 0.3 < rate[i, j] < 0.75 else "white"
            thin = n_papers[i, j] <= 2
            label = f"{rate[i, j]:.2f}\n(n={n_rec[i,j]}, {n_papers[i,j]}p)"
            ax.text(j, i, label, ha="center", va="center", fontsize=8.2,
                     color=txt_color, fontweight="bold" if not thin else "normal",
                     style="italic" if thin else "normal")
        else:
            ax.text(j, i, "--", ha="center", va="center", fontsize=9, color="gray")

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Mean reported stability\n(0=unstable, 1=stable)", fontsize=9.5)
ax.set_title("Stability rate by linkage family × test severity\n"
              "acid/base only; italic cells rest on ≤2 papers", fontsize=11.5)
fig.tight_layout()
fig.savefig("figures/figS1_family_severity_heatmap.png", dpi=220, bbox_inches="tight")
print("wrote figures/figS1_family_severity_heatmap.png")
