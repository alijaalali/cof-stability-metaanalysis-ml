"""
Held-out MAE by linkage family, best model (by held-out MAE), the classification
analog of a per-subgroup error-breakdown figure: which chemistries does the model
actually struggle to predict correctly, not just the aggregate error.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("data/ml_comprehensive_diagnostics.json"))
fam_data = d["family_breakdown_best_model"]
best = d["best_model_by_mae"]
label = d["model_labels"][best]

families = sorted(fam_data.keys(), key=lambda f: fam_data[f]["MAE"])
mae_vals = [fam_data[f]["MAE"] for f in families]
n_vals = [fam_data[f]["n"] for f in families]
n_papers_vals = [fam_data[f]["n_papers"] for f in families]

fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(families) + 2))
colors = ["#2f855a" if v < 0.3 else ("#d69e2e" if v < 0.4 else "#c53030") for v in mae_vals]
bars = ax.barh(families, mae_vals, color=colors, edgecolor="black", linewidth=0.6)
for i, (v, nn, npp) in enumerate(zip(mae_vals, n_vals, n_papers_vals)):
    ax.text(v + 0.005, i, f"n={nn}, {npp}p", va="center", fontsize=9.5)

ax.set_xlabel("Held-out MAE (predicted probability vs. true label)", fontsize=13.5)
ax.set_title(f"Held-out prediction error by linkage family -- {label}", fontsize=14.5)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

fig.tight_layout()
fig.savefig("figures/fig16_family_error_breakdown.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig16_family_error_breakdown.png")
