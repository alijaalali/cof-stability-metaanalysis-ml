"""
Predicted-probability-vs-true-label "parity" figure, in-sample (training fit) vs.
repeated-grouped-CV held-out (test) predictions, for the best model by held-out MAE.
The classification analog of a regression parity plot: since the target here is
binary (fully stable or not), the "measured value" axis is the 0/1 label itself and
points are jittered vertically so individual records remain visible, with the
in-sample fit shown alongside the true held-out generalization performance.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("data/ml_comprehensive_diagnostics.json"))
best = d["best_model_by_mae"]
label = d["model_labels"][best]
y = np.array(d["actual"])
train_p = np.array(d["train_pred"][best])
test_p = np.array(d["test_pred"][best])

rng = np.random.default_rng(26260)
jitter = rng.uniform(-0.12, 0.12, size=len(y))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharex=True, sharey=True)

for ax, pred, title, color in [
    (axes[0], train_p, "Training fit (in-sample)", "#718096"),
    (axes[1], test_p, "Held-out (repeated grouped CV)", "#2f855a"),
]:
    ax.scatter(pred, y + jitter, s=22, alpha=0.55, color=color, edgecolor="black", linewidth=0.3)
    ax.plot([0, 1], [0, 1], "--", color="#1a202c", linewidth=1.3, label="perfect calibration")
    ax.set_xlabel("Predicted probability (fully stable)", fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.3, 1.3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["unstable /\npartially stable", "fully stable"], fontsize=11)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

axes[0].legend(fontsize=10.5, loc="center right")
fig.suptitle(f"Predicted probability vs. true label -- {label} (best model by held-out MAE)",
             fontsize=15)
fig.tight_layout()
fig.savefig("figures/fig13_parity_plot.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig13_parity_plot.png")
