"""
Taylor diagram: correlation and standard deviation of each of the 15 models' held-out
predicted probabilities against the true label, all on one polar-style plot, with the
observed-label standard deviation marked as the reference arc. Built directly with
matplotlib's polar projection (angle = arccos(correlation), radius = standard
deviation) rather than an external Taylor-diagram package.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("data/ml_comprehensive_diagnostics.json"))
stats = d["taylor_stats"]
labels = d["model_labels"]
models = d["model_names"]
std_ref = d["y_std_reference"]

fig = plt.figure(figsize=(13.5, 10.6))
ax = fig.add_axes([0.08, 0.08, 0.62, 0.82], polar=True)
ax.set_thetamin(0)
ax.set_thetamax(90)
ax.set_theta_zero_location("E")
ax.set_theta_direction(1)

corr_ticks = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0]
ax.set_thetagrids(np.degrees(np.arccos(corr_ticks)), labels=[str(c) for c in corr_ticks],
                   fontsize=13.5)

max_std = max([stats[m]["std_pred"] for m in models] + [std_ref]) * 1.3
ax.set_rlim(0, max_std)
ax.set_rlabel_position(100)
ax.tick_params(axis="y", labelsize=12.5)

ax.plot([0.0], [std_ref], marker="*", color="black", markersize=24, zorder=5,
        linestyle="None", label="reference (true label)")
ref_arc_theta = np.linspace(0, np.pi / 2, 100)
ax.plot(ref_arc_theta, [std_ref] * 100, linestyle=":", color="gray", linewidth=1.0)

cmap = plt.get_cmap("tab20")
for i, m in enumerate(models):
    corr = stats[m]["corr"]
    std_p = stats[m]["std_pred"]
    theta = np.arccos(np.clip(corr, -1, 1))
    ax.plot([theta], [std_p], marker="o", markersize=13, color=cmap(i % 20),
            markeredgecolor="black", markeredgewidth=0.8, linestyle="None",
            label=labels[m])

ax.text(np.radians(45), max_std * 1.22, "Correlation", ha="center", fontsize=15,
        rotation=-45)
ax.text(np.radians(135), max_std * 0.65, "Standard deviation", ha="center", fontsize=15,
        rotation=90)

fig.text(0.5, 0.96, "Taylor diagram: all 15 classifier families", ha="center", fontsize=19)
fig.text(0.5, 0.925, "(correlation and standard deviation of held-out predicted probability vs. true label)",
          ha="center", fontsize=13.5, style="italic")
ax.legend(loc="center left", bbox_to_anchor=(1.32, 0.5), fontsize=13.5, frameon=True)

fig.savefig("figures/fig15_taylor_diagram.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig15_taylor_diagram.png")
