"""
Figure 5 (main text): two-panel ML-predictive view of chemistry-dependence.
(a) Chemistry's added predictive value (AUC, full vs. condition-only model), by model
    family -- a genuinely different question from Figures 2/3 (both correlational or
    controlled-coefficient views): does chemistry help a model PREDICT the outcome, not
    just correlate with it after the fact.
(b) Block-level permutation importance -- which factor the best model actually leans on.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("data/ml_classifier_feature_importance.json"))
res = d["grouped_cv_results"]

models = ["logreg", "rf", "gbm"]
model_labels = {"logreg": "Logistic\nregression", "rf": "Random\nForest", "gbm": "Gradient\nBoosting"}

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

ax = axes[0]
x = np.arange(len(models))
w = 0.35
full_auc = [res[f"full_{m}"]["auc_mean"] for m in models]
full_lo = [res[f"full_{m}"]["auc_ci"][0] for m in models]
full_hi = [res[f"full_{m}"]["auc_ci"][1] for m in models]
blind_auc = [res[f"blind_{m}"]["auc_mean"] for m in models]
blind_lo = [res[f"blind_{m}"]["auc_ci"][0] for m in models]
blind_hi = [res[f"blind_{m}"]["auc_ci"][1] for m in models]

full_err = [np.array(full_auc) - np.array(full_lo), np.array(full_hi) - np.array(full_auc)]
blind_err = [np.array(blind_auc) - np.array(blind_lo), np.array(blind_hi) - np.array(blind_auc)]

ax.bar(x - w / 2, full_auc, width=w, yerr=full_err, capsize=4, color="#2f855a",
       label="condition + chemistry", edgecolor="black", linewidth=0.6)
ax.bar(x + w / 2, blind_auc, width=w, yerr=blind_err, capsize=4, color="#a0aec0",
       label="condition only (chemistry-blind)", edgecolor="black", linewidth=0.6)
ax.axhline(0.5, color="#1a202c", linestyle="--", linewidth=1.0, label="chance")
ax.set_xticks(x)
ax.set_xticklabels([model_labels[m] for m in models], fontsize=10)
ax.set_ylabel("Grouped-CV ROC-AUC\n(200 repeats, 95% CI)", fontsize=10.5)
ax.set_ylim(0.4, 0.95)
ax.set_title("(a) Chemistry's added predictive value", fontsize=11.5)
ax.legend(fontsize=8.5, loc="upper right")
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
