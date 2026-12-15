"""
Figure (main text): predictive view of chemistry-dependence, across the full
fifteen-model benchmark.
(a) Chemistry's added predictive value (AUC, full vs. condition-only model), one row
    per model family, sorted by the full-model AUC -- a genuinely different question
    from the matched-pair and GEE-forest figures (both correlational or controlled-
    coefficient views): does chemistry help a model PREDICT the outcome, not just
    correlate with it after the fact, and is that true for every model family tested,
    not just a hand-picked one.
(b) Block-level permutation importance -- which factor the Random Forest model
    actually leans on.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("data/finding6_ml_classifier.json"))
res = d["grouped_cv_results"]
labels = d["model_labels"]
models = d["model_names"]

order = sorted(models, key=lambda m: res[f"full_{m}"]["auc_mean"])

fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.6), gridspec_kw={"width_ratios": [1.5, 1]})

ax = axes[0]
y = np.arange(len(order))
full_auc = np.array([res[f"full_{m}"]["auc_mean"] for m in order])
full_lo = np.array([res[f"full_{m}"]["auc_ci"][0] for m in order])
full_hi = np.array([res[f"full_{m}"]["auc_ci"][1] for m in order])
blind_auc = np.array([res[f"blind_{m}"]["auc_mean"] for m in order])
blind_lo = np.array([res[f"blind_{m}"]["auc_ci"][0] for m in order])
blind_hi = np.array([res[f"blind_{m}"]["auc_ci"][1] for m in order])

off = 0.17
ax.errorbar(full_auc, y + off, xerr=[full_auc - full_lo, full_hi - full_auc],
            fmt="o", color="#2f855a", ecolor="#2f855a", elinewidth=1.6, capsize=3,
            markersize=6, label="condition + chemistry")
ax.errorbar(blind_auc, y - off, xerr=[blind_auc - blind_lo, blind_hi - blind_auc],
            fmt="o", color="#a0aec0", ecolor="#a0aec0", elinewidth=1.6, capsize=3,
            markersize=6, label="condition only (chemistry-blind)")
ax.axvline(0.5, color="#1a202c", linestyle="--", linewidth=1.0, label="chance")
ax.set_yticks(y)
ax.set_yticklabels([labels[m] for m in order], fontsize=10)
ax.set_xlabel("Grouped-CV ROC-AUC\n(100 repeats, 95% CI)", fontsize=10.5)
ax.set_xlim(0.35, 1.0)
ax.set_title("(a) Chemistry's added predictive value, all 15 model families", fontsize=11.5)
ax.legend(fontsize=8.5, loc="lower right")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

ax = axes[1]
block_imp = d["block_permutation_importance_pct"]
blocks = list(block_imp.keys())
vals = [block_imp[b] for b in blocks]
colors = ["#2b6cb0", "#718096", "#a0aec0", "#cbd5e0", "#e2e8f0", "#edf2f7", "#f7fafc"][: len(blocks)]
ax.barh(blocks[::-1], vals[::-1], color=colors[::-1], edgecolor="black", linewidth=0.6)
ax.set_xlabel("Share of total permutation importance (%)\nRandom Forest, held-out grouped split", fontsize=10)
ax.set_title("(b) Which factor the model relies on", fontsize=11.5)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

fig.tight_layout()
fig.savefig("figures/fig5_ml_ablation_importance.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig5_ml_ablation_importance.png")
