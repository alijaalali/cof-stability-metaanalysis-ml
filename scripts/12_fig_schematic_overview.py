import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(16.5, 15.5))
ax.set_xlim(-0.4, 16.5)
ax.set_ylim(-0.4, 16.0)
ax.axis("off")

BLUE = "#2b6cb0"
DARKBLUE = "#2c5282"
GRAY = "#4a5568"
GRAY2 = "#718096"
GREEN = "#2f855a"
RED = "#c53030"
GOLD = "#b7791f"
ARROW_COLOR = "#1a202c"


def box(xy, w, h, text, fc, ec="black", fontsize=15, fontweight="bold",
        textcolor="white", lw=2.2, boxstyle="round,pad=0.25,rounding_size=0.18"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle, linewidth=lw,
                        edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=textcolor, zorder=4,
            linespacing=1.4)
    return (x, y, w, h, x + w / 2, y + h / 2)


def arrow(p0, p1, color=ARROW_COLOR, lw=3.0, connectionstyle="arc3,rad=0.0"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=24,
                         linewidth=lw, color=color, zorder=5,
                         connectionstyle=connectionstyle, shrinkA=2, shrinkB=2)
    ax.add_patch(a)


# Row 1: literature compilation funnel (three stages)
y1, h1 = 14.3, 1.4
W3, G3 = 4.9, 0.85
_, _, _, _, cx1, cy1 = box((0.3, y1), W3, h1,
    "Literature search\n104 primary + 27 review\ncandidates, 14 categories", BLUE)
_, _, _, _, cx2, cy2 = box((0.3 + W3 + G3, y1), W3, h1,
    "PDF coverage\n125/131 obtained;\n6 genuinely unobtainable", BLUE)
_, _, _, _, cx3, cy3 = box((0.3 + 2 * (W3 + G3), y1), W3, h1,
    "Extraction\npilot (21) + 5 parallel\nbatches (72 papers)", BLUE)

# Row 2: harmonized dataset
y2, h2 = 12.0, 1.55
_, _, w4, h4, cx4, cy4 = box((2.6, y2), 11.3, h2,
    "Harmonized dataset: 539 stability-test records, 74 papers,\n"
    "161 COF/material names, 14 linkage families, 22 same-study linkage-conversion groups\n"
    "(19 papers extracted-then-excluded, 5 documented reasons)", GRAY, fontsize=14.5)

arrow((cx1, cy1 - h1 / 2), (cx4 - 2.2, cy4 + h2 / 2), connectionstyle="arc3,rad=0.12")
arrow((cx2, cy2 - h1 / 2), (cx4, cy4 + h2 / 2))
arrow((cx3, cy3 - h1 / 2), (cx4 + 2.2, cy4 + h2 / 2), connectionstyle="arc3,rad=-0.12")

# Row 3: three analysis arms
y3, h3 = 9.5, 1.5
W3b, G3b = 4.9, 0.85
_, _, _, _, cx5, cy5 = box((0.3, y3), W3b, h3,
    "Reporting-completeness\naudit", GRAY2, fontsize=14)
_, _, _, _, cx6, cy6 = box((0.3 + W3b + G3b, y3), W3b, h3,
    "Chemistry-dependence,\nfour independent lenses", GRAY2, fontsize=14)
_, _, _, _, cx7, cy7 = box((0.3 + 2 * (W3b + G3b), y3), W3b, h3,
    "Comparability & time-\nto-failure", GRAY2, fontsize=14)

arrow((cx4 - 2.6, cy4 - h2 / 2), (cx5, cy5 + h3 / 2), connectionstyle="arc3,rad=0.1")
arrow((cx4, cy4 - h2 / 2), (cx6, cy6 + h3 / 2))
arrow((cx4 + 2.6, cy4 - h2 / 2), (cx7, cy7 + h3 / 2), connectionstyle="arc3,rad=-0.1")

# Row 4: results of each arm
y4, h4b = 7.0, 1.75
_, _, _, _, cx8, cy8 = box((0.3, y4), W3b, h4b,
    "Only 33.8% of papers\n(25/74) report any\nquantitative retention number",
    GOLD, fontsize=13)
_, _, _, _, cx9, cy9 = box((0.3 + W3b + G3b, y4), W3b, h4b,
    "Matched-pair (97.1% support),\nmultivariate, and predictive\ntests all agree: chemistry\npredicts stability beyond protocol severity",
    GREEN, fontsize=12.5)
_, _, _, _, cx10, cy10 = box((0.3 + 2 * (W3b + G3b), y4), W3b, h4b,
    "No independent-lab replication\nexists (same-lab reuse only);\npooled survival analysis shows\nreal family differences (log-rank p=0.002)",
    RED, fontsize=12)

arrow((cx5, cy5 - h3 / 2), (cx8, cy8 + h4b / 2))
arrow((cx6, cy6 - h3 / 2), (cx9, cy9 + h4b / 2))
arrow((cx7, cy7 - h3 / 2), (cx10, cy10 + h4b / 2))

# Row 5: robustness layer
y5, h5 = 4.3, 1.5
_, _, w11, h11, cx11, cy11 = box((2.6, y5), 11.3, h5,
    "Robustness: leave-one-group-out jackknife and a stricter condition-matching variant\n"
    "both confirm the matched-pair result; quantitative reporting is declining over time, not improving --\n"
    "flagged as possibly corpus-composition, not confirmed field-wide",
    DARKBLUE, fontsize=13)

arrow((cx8, cy8 - h4b / 2), (cx11 - 3.0, cy11 + h5 / 2), connectionstyle="arc3,rad=0.1")
arrow((cx9, cy9 - h4b / 2), (cx11, cy11 + h5 / 2))
arrow((cx10, cy10 - h4b / 2), (cx11 + 3.0, cy11 + h5 / 2), connectionstyle="arc3,rad=-0.1")

# Row 6: synthesis
y6, h6 = 0.3, 2.1
_, _, w12, h12, cx12, cy12 = box((1.6, y6), 13.3, h6,
    "The field's “chemistry X is more stable” narrative survives controlled,\n"
    "multivariate, and predictive scrutiny -- but it rests on under-reported,\n"
    "single-coder-extracted, and almost never independently replicated literature data",
    GOLD, fontsize=14.5)

arrow((cx11, cy11 - h5 / 2), (cx12, cy12 + h6 / 2))

fig.tight_layout()
fig.savefig("figures/fig1_schematic_overview.png", dpi=220, bbox_inches="tight")
print("wrote figures/fig1_schematic_overview.png")
