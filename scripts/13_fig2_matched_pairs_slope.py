"""
Figure 2 (main text): per-group before/after trajectory for every same-study
linkage-conversion group with at least one matched (identical-condition) pair.

Unique information this adds beyond the matched-pair analysis's own summary statistic
(97.1% support rate, pooled across all 34 differing pairs): WHICH specific group drove
that number, by how much, and whether any group's own matched pairs disagree with each
other (mixed signal within one group) -- none of which a single pooled percentage can
show.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

clean = pd.read_csv("data/cof_stability_clean.csv")
conv = clean[clean.same_study_conversion_group.notna()].copy()

MATCH_COLS = ["test_medium", "test_reagent", "concentration_value", "concentration_unit"]


def build_pairs(data):
    pairs = []
    for grp, g in data.groupby("same_study_conversion_group"):
        before = g[g.conversion_role == "before"]
        after = g[g.conversion_role == "after"]
        if len(before) == 0 or len(after) == 0:
            continue
        for _, b in before.iterrows():
            for _, a in after.iterrows():
                if all((pd.isna(b[c]) and pd.isna(a[c])) or (b[c] == a[c]) for c in MATCH_COLS):
                    pairs.append({"group": grp, "before": b.binary_stable, "after": a.binary_stable})
    return pd.DataFrame(pairs)


pairs = build_pairs(conv)

LABELS = {
    "li2018_cof1_mf1a": "imine$\\to$porous arom.\nfmwk (Li 2018)",
    "yang2022_tpbdmtp_qlcof1": "imine$\\to$quinoline\n(Yang 2022a)",
    "yang2022_lzu1_qlcof2": "imine$\\to$quinoline\n(Yang 2022a)",
    "waller2018_ilcof1_azole": "imine$\\to$oxazole/\nthiazole (Waller 2018)",
    "haase2018_tti_ttt": "imine$\\to$thiazole\n(Haase 2018)",
    "yang2022_hydrazone_hydrazide": "hydrazone$\\to$\nhydrazide (Yang 2022b)",
    "li2025_cof303_scsp2c1": "imine$\\to$olefin\n(Li 2025)",
    "han2017_ccof3_ccof4": "non-alkyl$\\to$alkyl\nsalen (Han 2017)",
    "wang2025_pcof_spcof": "imine$\\to$amine\n(Wang 2025a)",
    "grunenberg2021_PI3_rPI3": "imine$\\to$amine\n(Grunenberg 2021)",
    "maschita2022_Py1P_Pyimide": "amine$\\to$imide\n(Maschita 2022)",
    "wang2025_LIFM7_Amide_AmideNO": "amide$\\to$amide-N-oxide\n(Wang 2025b)",
    "hou2024_COFA_COFS": "COF-A$\\to$COF-S\n(Hou 2024)",
    "yan2023_TTTDMTD_THZDMTD": "thiazole variant\n(Yan 2023)",
    "yang2023_NAHCOF_TDACOF": "imine$\\to$thiadiazole\n(Yang 2023)",
    "zhang_amidine_to_urea": "amidine$\\to$urea\n(Zhang 2023)",
    "chen2020_CCOF17_17R": "olefin$\\to$C--C\n(Chen 2020a)",
    "chen2020_CCOF18_18R": "olefin$\\to$C--C\n(Chen 2020b)",
    "yang2022_HCOF_ODACOF": "acylhydrazone$\\to$\noxadiazole (Yang 2022c)",
}

rows = []
for grp, g in pairs.groupby("group"):
    before_mean = g.before.mean()
    after_mean = g.after.mean()
    n = len(g)
    differs = (g.after != g.before).any()
    net = after_mean - before_mean
    if not differs:
        color = "#a0aec0"
    elif net > 0:
        color = "#2f855a"
    elif net < 0:
        color = "#c53030"
    else:
        color = "#a0aec0"
    rows.append({"group": grp, "before": before_mean, "after": after_mean, "n": n, "color": color})

df = pd.DataFrame(rows).sort_values("before", ascending=True).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(9.5, 8.0))
y = np.arange(len(df))
for i, r in df.iterrows():
    ax.plot([r.before, r.after], [i, i], color=r.color, linewidth=2.6, zorder=2, alpha=0.85)
    ax.scatter([r.before], [i], color="#1a202c", marker="o", s=55, zorder=3, label="before" if i == 0 else None)
    ax.scatter([r.after], [i], color=r.color, marker="D", s=65, zorder=3, label="after" if i == 0 else None)

labels = [LABELS.get(g, g) + f"  (n={n})" for g, n in zip(df.group, df.n)]
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9.5)
ax.set_xlim(-0.05, 1.3)
ax.set_xticks([0, 0.5, 1.0])
ax.set_xticklabels(["unstable", "partially\nstable", "stable"], fontsize=10)
ax.set_xlabel("Mean reported outcome, matched identical-condition pairs", fontsize=11)
ax.axvline(0, color="#cbd5e0", lw=0.8, zorder=0)
ax.axvline(0.5, color="#cbd5e0", lw=0.8, zorder=0)
ax.axvline(1.0, color="#cbd5e0", lw=0.8, zorder=0)

for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], marker="o", color="#1a202c", linestyle="None", markersize=8, label="before conversion"),
    Line2D([0], [0], marker="D", color="#2f855a", linestyle="None", markersize=8, label="after (improved)"),
    Line2D([0], [0], marker="D", color="#c53030", linestyle="None", markersize=8, label="after (reversed)"),
    Line2D([0], [0], marker="D", color="#a0aec0", linestyle="None", markersize=8, label="after (no change)"),
]
ax.legend(handles=legend_elems, loc="lower right", fontsize=9, frameon=True)
ax.set_title("Same-study linkage-conversion groups: before $\\to$ after stability,\n"
              "mean of matched identical-condition pairs per group (n = pairs/group)",
              fontsize=12)

fig.tight_layout()
fig.savefig("figures/fig2_matched_pairs_slope.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig2_matched_pairs_slope.png")

with open("data/fig2_matched_pairs_slope_data.json", "w") as f:
    json.dump(df.drop(columns="color").to_dict(orient="records"), f, indent=2, default=str)
