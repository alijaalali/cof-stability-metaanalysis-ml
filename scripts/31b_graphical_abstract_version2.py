"""
Graphical abstract, Version 2: full-width top INPUT band forking down into two
wider cards (METHOD left, DISCOVERY right). An alternate structural rhythm to
Version 1's three-equal-column layout, using the same icon/card/measured-text
conventions as Version 1.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, RegularPolygon, Circle, Rectangle, Wedge, FancyArrowPatch
import numpy as np

DARK = "#1a202c"
INPUT_C = "#2c5282"
METHOD_C = "#6b46c1"
DISC_C = "#276749"
RIBBON_C = "#1a202c"
CARD_BG = "#f7fafc"

fig, ax = plt.subplots(figsize=(14.5, 9.6))
ax.set_xlim(0, 19)
ax.set_ylim(0, 14.6)
ax.axis("off")


def text_width_data(s, fontsize, weight="normal", style="normal"):
    probe = ax.text(0, 0, s, fontsize=fontsize, weight=weight, style=style, alpha=0)
    fig.canvas.draw()
    bbox = probe.get_window_extent(renderer=fig.canvas.get_renderer())
    inv = ax.transData.inverted()
    (x0, _), (x1, _) = inv.transform([(bbox.x0, bbox.y0), (bbox.x1, bbox.y1)])
    probe.remove()
    return x1 - x0


def wrap_lines(text, w, fontsize, weight="normal", style="normal"):
    words = text.split(" ")
    lines, cur = [], ""
    for word in words:
        trial = (cur + " " + word).strip()
        if text_width_data(trial, fontsize, weight=weight, style=style) > w - 0.25 and cur:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def draw_block_top(text, cx, y_top, w, fontsize, color, weight="normal", style="normal", line_h=0.37):
    lines = wrap_lines(text, w, fontsize, weight=weight, style=style)
    y = y_top
    for ln in lines:
        ax.text(cx, y - line_h * 0.72, ln, ha="center", va="center",
                 fontsize=fontsize, color=color, weight=weight, style=style, zorder=10)
        y -= line_h
    return y


def rounded_card(x, y, w, h, color):
    shadow = FancyBboxPatch((x + 0.09, y - 0.09), w, h,
                             boxstyle="round,pad=0,rounding_size=0.22",
                             facecolor="black", alpha=0.12, edgecolor="none", zorder=2)
    ax.add_patch(shadow)
    card = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0,rounding_size=0.22",
                           facecolor=CARD_BG, edgecolor=color, linewidth=2.0, zorder=3)
    ax.add_patch(card)
    header_h = 0.85
    header = FancyBboxPatch((x, y + h - header_h), w, header_h,
                             boxstyle="round,pad=0,rounding_size=0.22",
                             facecolor=color, edgecolor=color, linewidth=0, zorder=4)
    ax.add_patch(header)
    ax.add_patch(Rectangle((x, y + h - header_h), w, header_h * 0.5,
                            facecolor=color, edgecolor="none", zorder=4))
    return header_h


def header_title(x, w, y_top, header_h, title, color, fontsize=16.5):
    fs = fontsize
    while text_width_data(title, fs, weight="bold") > w - 0.3 and fs > 11:
        fs -= 0.5
    ax.text(x + w / 2, y_top - header_h / 2, title, ha="center", va="center",
            fontsize=fs, color="white", weight="bold", zorder=5)


def divider_v(x, y0, y1, color="#cbd5e0"):
    ax.plot([x, x], [y0, y1], color=color, linewidth=1, zorder=5)


def divider_h(x, w, y):
    ax.plot([x + 0.4, x + w - 0.4], [y, y], color="#cbd5e0", linewidth=1, zorder=5)


def lattice_icon(cx, cy, r, color):
    for dx, dy in [(0, 0), (1.55 * r, 0.9 * r), (1.55 * r, -0.9 * r),
                   (-1.55 * r, 0.9 * r), (-1.55 * r, -0.9 * r)]:
        hexagon = RegularPolygon((cx + dx, cy + dy), numVertices=6, radius=r,
                                  orientation=0, facecolor="none",
                                  edgecolor=color, linewidth=1.8, zorder=6)
        ax.add_patch(hexagon)
    ax.scatter([cx], [cy], s=14, color=color, zorder=7)


def magnifier_icon(cx, cy, r, color):
    circ = Circle((cx, cy), r, facecolor="none", edgecolor=color, linewidth=2.1, zorder=6)
    ax.add_patch(circ)
    ax.plot([cx + r * 0.72, cx + r * 1.5], [cy - r * 0.72, cy - r * 1.5],
            color=color, linewidth=2.4, solid_capstyle="round", zorder=6)


def grid_icon(cx, cy, w, h, color, n=4):
    x0, y0_ = cx - w / 2, cy - h / 2
    cell_w, cell_h = w / n, h / 2
    for i in range(n):
        for j in range(2):
            ax.add_patch(Rectangle((x0 + i * cell_w, y0_ + j * cell_h), cell_w * 0.85, cell_h * 0.78,
                                    facecolor="none", edgecolor=color, linewidth=1.3, zorder=6))


def balance_icon(cx, cy, w, color):
    ax.plot([cx, cx], [cy - 0.08, cy + 0.46], color=color, linewidth=1.9, zorder=6)
    ax.plot([cx - w / 2, cx + w / 2], [cy + 0.46, cy + 0.46], color=color, linewidth=2.1, zorder=6)
    for sgn in (-1, 1):
        px = cx + sgn * w / 2
        ax.plot([px, px], [cy + 0.46, cy + 0.12], color=color, linewidth=1.2, zorder=6)
        pan = Wedge((px, cy + 0.12), 0.22, 200, 340, facecolor="none",
                    edgecolor=color, linewidth=1.4, zorder=6)
        ax.add_patch(pan)
    tri = plt.Polygon([(cx - 0.15, cy - 0.08), (cx + 0.15, cy - 0.08), (cx, cy - 0.35)],
                       facecolor=color, edgecolor="none", zorder=6)
    ax.add_patch(tri)


def bars_icon(cx, cy_base, w, h, color, values):
    n = len(values)
    bw = w / n * 0.6
    gap = w / n
    x0 = cx - w / 2
    for i, v in enumerate(values):
        bh = h * v
        ax.add_patch(Rectangle((x0 + i * gap + (gap - bw) / 2, cy_base), bw, bh,
                                facecolor=color, edgecolor="none", zorder=6))
    ax.plot([cx - w / 2 - 0.05, cx + w / 2 + 0.05], [cy_base, cy_base],
            color=color, linewidth=1.2, zorder=7)


def network_icon(cx, cy, w, h, color):
    left_x, right_x = cx - w / 2, cx + w / 2
    left_ys = [cy - h / 2, cy, cy + h / 2]
    right_ys = [cy - h / 3, cy + h / 3]
    for ly in left_ys:
        for ry in right_ys:
            ax.plot([left_x, right_x], [ly, ry], color=color, linewidth=1.0,
                    alpha=0.65, zorder=6)
    for ly in left_ys:
        ax.add_patch(Circle((left_x, ly), 0.08, facecolor=color, edgecolor="none", zorder=7))
    for ry in right_ys:
        ax.add_patch(Circle((right_x, ry), 0.08, facecolor=color, edgecolor="none", zorder=7))


def badge(cx, cy, r, color, symbol):
    circ = Circle((cx, cy), r, facecolor=color, edgecolor="white", linewidth=1.5, zorder=8)
    ax.add_patch(circ)
    if symbol == "check":
        ax.plot([cx - r * 0.5, cx - r * 0.08, cx + r * 0.55],
                 [cy - r * 0.05, cy - r * 0.42, cy + r * 0.45],
                 color="white", linewidth=2.2, solid_capstyle="round", zorder=9)
    else:
        for s1, s2 in [((-1, -1), (1, 1)), ((-1, 1), (1, -1))]:
            ax.plot([cx + s1[0] * r * 0.45, cx + s2[0] * r * 0.45],
                     [cy + s1[1] * r * 0.45, cy + s2[1] * r * 0.45],
                     color="white", linewidth=2.0, solid_capstyle="round", zorder=9)


# ---------------- Top band: INPUT ----------------
band_x, band_y, band_w, band_h = 0.45, 10.1, 18.1, 4.3
hh = rounded_card(band_x, band_y, band_w, band_h, INPUT_C)
header_title(band_x, band_w, band_y + band_h, hh, "LITERATURE INPUT -- 74 PAPERS, 539 STABILITY-TEST RECORDS", INPUT_C, fontsize=16)

sub_w = band_w / 3
sub_centers = [band_x + sub_w * (i + 0.5) for i in range(3)]
for i in (1, 2):
    divider_v(band_x + sub_w * i, band_y + 0.3, band_y + band_h - hh - 0.2)

top_y = band_y + band_h - hh - 0.4
lattice_icon(sub_centers[0], top_y - 0.58, 0.4, INPUT_C)
draw_block_top("14 linkage-chemistry families: imine, keto-enamine, olefin, "
               "thiazole/oxazole, boronate ester, hydrazone and more",
               sub_centers[0], top_y - 1.4, sub_w - 0.7, 11, DARK)

magnifier_icon(sub_centers[1], top_y - 0.58, 0.34, INPUT_C)
draw_block_top("acid, base, water, organic solvent, humidity and redox "
               "exposure tests, taken directly from each paper's own text",
               sub_centers[1], top_y - 1.4, sub_w - 0.7, 11, DARK)

grid_icon(sub_centers[2], top_y - 0.58, 1.3, 0.55, INPUT_C)
draw_block_top("161 named COF/materials, 22 same-study linkage-conversion "
               "groups re-measured before and after", sub_centers[2],
               top_y - 1.4, sub_w - 0.7, 11, DARK)

# ---------------- Fork arrows ----------------
fork_top_y = band_y - 0.05
lower_top_y = 9.0
left_cx, right_cx = 5.05, 13.95
for target_cx in (left_cx, right_cx):
    arr = FancyArrowPatch((9.5, fork_top_y), (target_cx, lower_top_y + 0.08),
                           connectionstyle="arc3,rad=0.0", arrowstyle="-|>",
                           mutation_scale=22, linewidth=2.6, color="#4a5568", zorder=11)
    ax.add_patch(arr)

# ---------------- Lower-left card: METHOD ----------------
lw, lh = 8.6, 7.3
lx, ly = 0.45, lower_top_y - lh
hh = rounded_card(lx, ly, lw, lh, METHOD_C)
header_title(lx, lw, ly + lh, hh, "FOUR INDEPENDENT TESTS", METHOD_C)
cxl = lx + lw / 2
y = ly + lh - hh - 0.5
balance_icon(cxl - 0.7, y - 0.4, 1.0, METHOD_C)
network_icon(cxl + 0.85, y - 0.4, 0.95, 0.55, METHOD_C)
y -= 1.05
y = draw_block_top("same-study matched pairs: measure, convert the linkage, "
                    "re-measure under the identical condition", cxl, y, lw - 1.0,
                    12.5, DARK, weight="bold") - 0.26
divider_h(lx, lw, y)
y -= 0.3
# two-per-row pack
col_w = (lw - 1.2) / 2
left_col_cx = lx + 0.6 + col_w / 2
right_col_cx = lx + 0.6 + col_w + 0.4 + col_w / 2
y1 = draw_block_top("multivariate model controlling for severity and medium together",
                     left_col_cx, y, col_w, 10.5, DARK)
y2 = draw_block_top("fifteen ML classifiers, from logistic regression and random "
                     "forest to SVM and neural networks",
                     right_col_cx, y, col_w, 10.5, DARK)
y = min(y1, y2) - 0.25
divider_h(lx, lw, y)
y -= 0.3
y1 = draw_block_top("time-to-failure (survival) analysis across families", left_col_cx, y, col_w, 10.5, DARK)
y2 = draw_block_top("full-medium, dose-response and publication-bias checks", right_col_cx, y, col_w, 10.5, DARK)

# ---------------- Lower-right card: DISCOVERY ----------------
rw, rh = 8.6, 7.3
rx, ry_ = 19 - 0.45 - rw, lower_top_y - rh
hh = rounded_card(rx, ry_, rw, rh, DISC_C)
header_title(rx, rw, ry_ + rh, hh, "WHAT HOLDS UP", DISC_C)
cxr = rx + rw / 2
y = ry_ + rh - hh - 0.5
badge(rx + 1.0, y - 0.5, 0.36, DISC_C, "check")
y = draw_block_top("olefin, thiazole-family, imide and quinoline linkages confirmed "
                    "more stable than imine by all three independent methods",
                    cxr + 0.35, y, rw - 2.1, 11.5, DARK, weight="bold") - 0.3
divider_h(rx, rw, y)
y -= 0.4
bars_icon(rx + 1.0, y - 0.8, 1.0, 0.75, DISC_C, [0.35, 0.95, 0.55, 0.8])
y = draw_block_top("AUC rises to 0.64-0.79 (from 0.50-0.64 chemistry-blind) "
                    "across all 15 classifiers tested",
                    cxr + 0.35, y, rw - 2.1, 11.5, DARK) - 0.32
divider_h(rx, rw, y)
y -= 0.4
badge(rx + 1.0, y - 0.7, 0.36, "#c53030", "cross")
draw_block_top("only 34% of papers report a number a reader could check; "
               "independent-lab replication essentially does not exist",
               cxr + 0.35, y, rw - 2.1, 11.5, DARK)

# ---------------- bottom headline ribbon ----------------
ribbon_y, ribbon_h = 0.25, 1.15
ribbon_w = 18.1
ax.add_patch(FancyBboxPatch((0.45, ribbon_y), ribbon_w, ribbon_h,
                             boxstyle="round,pad=0,rounding_size=0.18",
                             facecolor=RIBBON_C, edgecolor="none", zorder=12))
ribbon_lines = wrap_lines(
    "COF stability claims mostly hold up under real scrutiny, but the evidence behind "
    "them is far thinner than the literature assumes",
    ribbon_w - 0.8, 14.5, weight="bold")
ry2 = ribbon_y + ribbon_h / 2 + (len(ribbon_lines) - 1) * 0.23
for ln in ribbon_lines:
    ax.text(9.5, ry2, ln, ha="center", va="center", fontsize=14.5, color="white",
            weight="bold", zorder=13)
    ry2 -= 0.46

# outer frame
ax.add_patch(Rectangle((0.08, 0.08), 18.84, 14.44, fill=False,
                        edgecolor="black", linewidth=1.6, zorder=1000))

fig.savefig("figures/graphical_abstract_Version2.png", dpi=280, bbox_inches="tight")
print("wrote figures/graphical_abstract_Version2.png")
