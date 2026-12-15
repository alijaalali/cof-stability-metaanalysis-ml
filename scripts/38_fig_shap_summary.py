"""
SHAP feature-attribution summary, Random Forest, one representative grouped
held-out split: which specific feature values push a record's predicted
probability of being "fully stable" up or down, and by how much, for every
held-out record -- a finer-grained view than the block-level permutation
importance already shown in Figure 4, since SHAP attributes to each individual
one-hot feature (e.g. a specific linkage family) rather than the whole block.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

shap_values = np.load("data/shap_values.npy")
X_test = np.load("data/shap_X_test.npy")
feat_names = json.load(open("data/shap_feature_names.json"))

mean_abs = np.abs(shap_values).mean(axis=0)
order = np.argsort(mean_abs)[::-1][:15]

fig, ax = plt.subplots(figsize=(9.5, 8.0))
rng = np.random.default_rng(26260)
for rank, idx in enumerate(order[::-1]):
    y_pos = rank
    vals = shap_values[:, idx]
    feat_vals = X_test[:, idx]
    fv_min, fv_max = feat_vals.min(), feat_vals.max()
    if fv_max > fv_min:
        norm = (feat_vals - fv_min) / (fv_max - fv_min)
    else:
        norm = np.full_like(feat_vals, 0.5)
    jitter = rng.uniform(-0.3, 0.3, size=len(vals))
    sc = ax.scatter(vals, y_pos + jitter, c=norm, cmap="coolwarm", s=18, alpha=0.75,
                     edgecolor="none")

ax.set_yticks(range(len(order)))
ax.set_yticklabels([feat_names[i] for i in order[::-1]], fontsize=11)
ax.axvline(0, color="#1a202c", linewidth=1.0)
ax.set_xlabel("SHAP value (impact on predicted probability of \"fully stable\")", fontsize=13.5)
ax.set_title("SHAP feature-attribution summary, Random Forest, held-out records", fontsize=14.5)
cbar = fig.colorbar(plt.cm.ScalarMappable(cmap="coolwarm"), ax=ax, fraction=0.04, pad=0.03)
cbar.set_label("Feature value (low to high)", fontsize=11)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(["low", "high"])
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

fig.tight_layout()
fig.savefig("figures/fig17_shap_summary.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig17_shap_summary.png")
