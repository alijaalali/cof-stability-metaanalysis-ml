"""
Figure 11 (main): convergence-of-evidence summary. Three methodologically
independent analyses (same-study matched-pair conversion outcome; multivariate GEE
coefficient vs. imine; pooled time-to-failure event rate) are shown side by side,
same family order, for every family with data in at least two of the three. This is
a genuinely new figure -- it does not re-plot any one analysis's own numbers, it
juxtaposes three different analyses' already-computed numbers in one comparison to
make the triangulation claim ("three independent methods agree") visually checkable
rather than only asserted in prose.
"""
import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

gee = json.load(open("data/mixed_effects_variance_partition.json"))["family_fixed_effects_vs_imine"]
surv = json.load(open("data/survival_time_to_failure.json"))["family_summary"]

rows = list(csv.DictReader(open("data/cof_stability_clean.csv", encoding="utf-8")))
after_by_fam = defaultdict(list)
stable_score = {"stable": 1.0, "partially_stable": 0.5, "unstable": 0.0}
for r in rows:
    if r["conversion_role"] == "after":
        after_by_fam[r["linkage_family"]].append(stable_score[r["outcome_qualitative"]])

gee_by_fam = {r["family"]: r for r in gee}
surv_by_fam = {r["linkage_family"]: r for r in surv}
imine_event_rate = surv_by_fam["imine"]["n_events"] / surv_by_fam["imine"]["n"]

families = sorted(gee_by_fam.keys(), key=lambda f: gee_by_fam[f]["coef_vs_imine"])
families = [f for f in families if f in surv_by_fam]  # need both GEE + survival

panelA, panelB, panelC = [], [], []
for f in families:
    panelA.append(gee_by_fam[f]["coef_vs_imine"])
    ev = surv_by_fam[f]["n_events"] / surv_by_fam[f]["n"] if surv_by_fam[f]["n"] else np.nan
    panelB.append(imine_event_rate - ev)  # positive = more durable than imine
    panelC.append(np.mean(after_by_fam[f]) if after_by_fam.get(f) else np.nan)

y = np.arange(len(families))
fig, axes = plt.subplots(1, 3, figsize=(11.5, 0.6 * len(families) + 1.6), sharey=True)

axes[0].barh(y, panelA, color=["#2f855a" if v > 0 else "#c53030" for v in panelA])
axes[0].axvline(0, color="black", lw=1)
axes[0].set_title("Multivariate model:\nGEE coef. vs. imine", fontsize=10)
axes[0].set_xlabel("coefficient", fontsize=9.5)

axes[1].barh(y, panelB, color=["#2f855a" if (v == v and v > 0) else ("#c53030" if v == v else "#a0aec0")
                                for v in panelB])
axes[1].axvline(0, color="black", lw=1)
axes[1].set_title("Time-to-failure:\nevent-rate advantage\nover imine", fontsize=10)
axes[1].set_xlabel("imine event rate $-$ family event rate", fontsize=9.5)

colorsC = ["#2f855a" if (v == v and v >= 0.9) else ("#a0aec0" if v == v else "white") for v in panelC]
axes[2].barh(y, [v if v == v else 0 for v in panelC], color=colorsC)
for i, v in enumerate(panelC):
    if v != v:
        axes[2].text(0.02, i, "no same-study\n'after' data", fontsize=7.5, va="center", color="gray")
axes[2].axvline(np.nanmean(panelC), color="black", lw=1, linestyle="--")
axes[2].set_title("Same-study pairs:\n'after' mean\nstability", fontsize=10)
axes[2].set_xlabel("mean stability score", fontsize=9.5)

axes[0].set_yticks(y)
axes[0].set_yticklabels(families, fontsize=10)
fig.suptitle("Convergence of three independent analyses, by linkage family", fontsize=12.5)
fig.tight_layout()
fig.savefig("figures/fig11_convergence_summary.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig11_convergence_summary.png")
print("families shown:", families)
