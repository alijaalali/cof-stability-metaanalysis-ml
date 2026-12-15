"""
Figure 10 (main or SI): linkage-conversion flow diagram -- which chemistries this
corpus's 22 same-study conversion groups actually convert FROM and TO, and whether
the matched-pair outcome for that group supports or reverses the claimed
improvement. Unique information: the conversion-group listing is otherwise only
shown as text; nothing else here visualizes the conversion landscape itself. Built
directly from the clean dataset (not a re-plot of Figure 2, which shows per-group
before/after SCORES, not the chemistry-to-chemistry transition structure).
"""
import csv
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = list(csv.DictReader(open("data/cof_stability_clean.csv", encoding="utf-8")))
groups = defaultdict(list)
for r in rows:
    if r["same_study_conversion_group"]:
        groups[r["same_study_conversion_group"]].append(r)

transitions = []
for g, grows in groups.items():
    before_fams = Counter(r["linkage_family"] for r in grows if r["conversion_role"] == "before")
    after_fams = Counter(r["linkage_family"] for r in grows if r["conversion_role"] == "after")
    if not before_fams or not after_fams:
        continue
    bfam = before_fams.most_common(1)[0][0]
    afam = after_fams.most_common(1)[0][0]
    before_recs = [r for r in grows if r["conversion_role"] == "before"]
    after_recs = [r for r in grows if r["conversion_role"] == "after"]
    stable_score = {"stable": 1.0, "partially_stable": 0.5, "unstable": 0.0}
    b_mean = np.mean([stable_score[r["outcome_qualitative"]] for r in before_recs])
    a_mean = np.mean([stable_score[r["outcome_qualitative"]] for r in after_recs])
    transitions.append({"group": g, "from": bfam, "to": afam, "before_mean": float(b_mean),
                         "after_mean": float(a_mean), "improved": bool(a_mean > b_mean)})

pair_counts = Counter((t["from"], t["to"]) for t in transitions)
print(f"{len(transitions)} same-study conversion groups with both before/after family data")
for (f, t), c in pair_counts.most_common():
    n_improved = sum(1 for tr in transitions if tr["from"] == f and tr["to"] == t and tr["improved"])
    print(f"  {f} -> {t}: {c} group(s), {n_improved} improved")

froms = sorted(set(t["from"] for t in transitions))
tos = sorted(set(t["to"] for t in transitions))
fig, ax = plt.subplots(figsize=(8.5, max(5.5, 0.55 * max(len(froms), len(tos)))))
y_from = {f: i for i, f in enumerate(froms)}
y_to = {t: i for i, t in enumerate(tos)}
x_from, x_to = 0.0, 1.0

for f in froms:
    ax.scatter([x_from], [y_from[f]], s=200, color="#c53030", zorder=3, edgecolor="black")
    ax.text(x_from - 0.03, y_from[f], f, ha="right", va="center", fontsize=9.5)
for t in tos:
    ax.scatter([x_to], [y_to[t]], s=200, color="#2f855a", zorder=3, edgecolor="black")
    ax.text(x_to + 0.03, y_to[t], t, ha="left", va="center", fontsize=9.5)

for (f, t), c in pair_counts.items():
    n_improved = sum(1 for tr in transitions if tr["from"] == f and tr["to"] == t and tr["improved"])
    color = "#2f855a" if n_improved == c else ("#c53030" if n_improved == 0 else "#d69e2e")
    ax.plot([x_from, x_to], [y_from[f], y_to[t]], color=color, lw=1.0 + 1.6 * c,
            alpha=0.75, zorder=2,
            solid_capstyle="round")
    ax.text((x_from + x_to) / 2, (y_from[f] + y_to[t]) / 2, f"{c}", fontsize=8,
            ha="center", va="center",
            bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=color, lw=1.0), zorder=4)

ax.set_xlim(-0.65, 1.65)
ax.set_ylim(-1, max(len(froms), len(tos)))
ax.axis("off")
ax.set_title("Same-study linkage-chemistry conversions\n"
              "edge width/label = number of groups; green = all matched pairs improved, "
              "red = none improved, amber = mixed", fontsize=10.8)
ax.text(x_from, -0.8, "Precursor chemistry", ha="center", fontsize=10, fontweight="bold")
ax.text(x_to, -0.8, "Converted chemistry", ha="center", fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig("figures/fig10_conversion_flow.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig10_conversion_flow.png")

import json
with open("data/fig10_conversion_flow_data.json", "w") as f:
    json.dump({"transitions": transitions, "pair_counts": {f"{k[0]}->{k[1]}": v
               for k, v in pair_counts.items()}}, f, indent=2)
