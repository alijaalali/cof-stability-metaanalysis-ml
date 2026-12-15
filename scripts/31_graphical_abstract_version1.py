"""
Graphical abstract, Version 1: three-equal-column INPUT / METHOD / DISCOVERY layout.
Built with real icon primitives (not boxes-and-arrows), rounded cards with a drop
shadow, a coherent per-section palette, measured (not guessed) text widths/heights
via a top-down cascade, dark near-black text, no citations, a bold bottom headline
ribbon, and a black outer frame.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, RegularPolygon, Circle, Rectangle, Wedge
import numpy as np

DARK = "#1a202c"
INPUT_C = "#2c5282"
METHOD_C = "#6b46c1"
DISC_C = "#276749"
RIBBON_C = "#1a202c"
CARD_BG = "#f7fafc"

fig, ax = plt.subplots(figsize=(15.1, 8.6))
ax.set_xlim(0, 19.9)
ax.set_ylim(0, 11.4)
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
    """Draw text centered horizontally, starting at y_top and growing downward. Returns new y (bottom)."""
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
    header_h = 0.95
    header = FancyBboxPatch((x, y + h - header_h), w, header_h,
                             boxstyle="round,pad=0,rounding_size=0.22",
                             facecolor=color, edgecolor=color, linewidth=0, zorder=4)
    ax.add_patch(header)
    ax.add_patch(Rectangle((x, y + h - header_h), w, header_h * 0.5,
                            facecolor=color, edgecolor="none", zorder=4))
    return header_h


def header_title(x, w, y_top, header_h, title, color, fontsize=17):
    fs = fontsize
    while text_width_data(title, fs, weight="bold") > w - 0.3 and fs > 11:
        fs -= 0.5
    ax.text(x + w / 2, y_top - header_h / 2, title, ha="center", va="center",
            fontsize=fs, color="white", weight="bold", zorder=5)


def divider(x, w, y):
    ax.plot([x + 0.4, x + w - 0.4], [y, y], color="#cbd5e0", linewidth=1, zorder=5)


def lattice_icon(cx, cy, r, color):
    for dx, dy in [(0, 0), (1.55 * r, 0.9 * r), (1.55 * r, -0.9 * r),
                   (-1.55 * r, 0.9 * r), (-1.55 * r, -0.9 * r)]:
        hexagon = RegularPolygon((cx + dx, cy + dy), numVertices=6, radius=r,
                                  orientation=0, facecolor="none",
                                  edgecolor=color, linewidth=1.8, zorder=6)
        ax.add_patch(hexagon)
    ax.scatter([cx], [cy], s=16, color=color, zorder=7)


def magnifier_icon(cx, cy, r, color):
    circ = Circle((cx, cy), r, facecolor="none", edgecolor=color, linewidth=2.2, zorder=6)
    ax.add_patch(circ)
    ax.plot([cx + r * 0.72, cx + r * 1.5], [cy - r * 0.72, cy - r * 1.5],
            color=color, linewidth=2.6, solid_capstyle="round", zorder=6)


def balance_icon(cx, cy, w, color):
    ax.plot([cx, cx], [cy - 0.08, cy + 0.5], color=color, linewidth=2.0, zorder=6)
    ax.plot([cx - w / 2, cx + w / 2], [cy + 0.5, cy + 0.5], color=color, linewidth=2.2, zorder=6)
    for sgn in (-1, 1):
        px = cx + sgn * w / 2
        ax.plot([px, px], [cy + 0.5, cy + 0.14], color=color, linewidth=1.3, zorder=6)
        pan = Wedge((px, cy + 0.14), 0.24, 200, 340, facecolor="none",
                    edgecolor=color, linewidth=1.5, zorder=6)
        ax.add_patch(pan)
    tri = plt.Polygon([(cx - 0.16, cy - 0.08), (cx + 0.16, cy - 0.08), (cx, cy - 0.38)],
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
            color=color, linewidth=1.3, zorder=7)


def network_icon(cx, cy, w, h, color):
    left_x, right_x = cx - w / 2, cx + w / 2
    left_ys = [cy - h / 2, cy, cy + h / 2]
    right_ys = [cy - h / 3, cy + h / 3]
    for ly in left_ys:
        for ry in right_ys:
            ax.plot([left_x, right_x], [ly, ry], color=color, linewidth=1.0,
                    alpha=0.65, zorder=6)
    for ly in left_ys:
        ax.add_patch(Circle((left_x, ly), 0.085, facecolor=color, edgecolor="none", zorder=7))
    for ry in right_ys:
        ax.add_patch(Circle((right_x, ry), 0.085, facecolor=color, edgecolor="none", zorder=7))


def badge(cx, cy, r, color, symbol):
    circ = Circle((cx, cy), r, facecolor=color, edgecolor="white", linewidth=1.6, zorder=8)
    ax.add_patch(circ)
    if symbol == "check":
        ax.plot([cx - r * 0.5, cx - r * 0.08, cx + r * 0.55],
                 [cy - r * 0.05, cy - r * 0.42, cy + r * 0.45],
                 color="white", linewidth=2.4, solid_capstyle="round", zorder=9)
    else:
        for s1, s2 in [((-1, -1), (1, 1)), ((-1, 1), (1, -1))]:
            ax.plot([cx + s1[0] * r * 0.45, cx + s2[0] * r * 0.45],
                     [cy + s1[1] * r * 0.45, cy + s2[1] * r * 0.45],
                     color="white", linewidth=2.2, solid_capstyle="round", zorder=9)


# ---- three panels ----
panel_w, panel_h, gap = 5.7, 9.2, 0.95
y0 = 1.75
xs = [0.45, 0.45 + panel_w + gap, 0.45 + 2 * (panel_w + gap)]
inner_w = panel_w - 0.8

# ---------------- Panel 1: LITERATURE INPUT ----------------
hh = rounded_card(xs[0], y0, panel_w, panel_h, INPUT_C)
header_title(xs[0], panel_w, y0 + panel_h, hh, "LITERATURE INPUT", INPUT_C)
cx0 = xs[0] + panel_w / 2
y = y0 + panel_h - hh - 0.55
lattice_icon(cx0, y - 0.55, 0.42, INPUT_C)
y -= 1.35
y = draw_block_top("74 compiled papers, 539 stability-test records", cx0, y, inner_w,
                    13, DARK, weight="bold") - 0.26
divider(xs[0], panel_w, y)
y -= 0.32
y = draw_block_top("14 linkage-chemistry families, including imine, keto-enamine, olefin, "
                    "thiazole/oxazole, boronate ester and hydrazone", cx0, y, inner_w, 11.5, DARK) - 0.26
divider(xs[0], panel_w, y)
y -= 0.45
magnifier_icon(xs[0] + 0.85, y - 0.25, 0.26, INPUT_C)
y = draw_block_top("acid, base, water, solvent, humidity and redox exposure tests, "
                    "extracted directly from each paper's own text", cx0 + 0.3, y, inner_w - 1.4,
                    11, DARK)

# ---------------- Panel 2: FOUR INDEPENDENT TESTS ----------------
hh = rounded_card(xs[1], y0, panel_w, panel_h, METHOD_C)
header_title(xs[1], panel_w, y0 + panel_h, hh, "FOUR INDEPENDENT TESTS", METHOD_C)
cx1 = xs[1] + panel_w / 2
y = y0 + panel_h - hh - 0.5
balance_icon(cx1 - 0.55, y - 0.4, 1.0, METHOD_C)
network_icon(cx1 + 0.75, y - 0.4, 0.95, 0.55, METHOD_C)
y -= 1.05
y = draw_block_top("same-study matched pairs: measure, convert the linkage, "
                    "re-measure under the identical condition", cx1, y, inner_w,
                    12, DARK, weight="bold") - 0.26
divider(xs[1], panel_w, y)
y -= 0.32
y = draw_block_top("a multivariate model controlling for test severity and medium together",
                    cx1, y, inner_w, 10.8, DARK) - 0.2
y = draw_block_top("fifteen machine-learning classifiers, from logistic regression "
                    "and random forest to support vector machines and neural networks",
                    cx1, y, inner_w, 10.8, DARK) - 0.2
y = draw_block_top("a pooled time-to-reported-failure (survival) analysis across families",
                    cx1, y, inner_w, 10.8, DARK) - 0.22
divider(xs[1], panel_w, y)
y -= 0.28
draw_block_top("plus robustness checks: test media, dose-response, publication bias",
               cx1, y, inner_w, 9.5, DARK, style="italic")

# ---------------- Panel 3: WHAT HOLDS UP ----------------
hh = rounded_card(xs[2], y0, panel_w, panel_h, DISC_C)
header_title(xs[2], panel_w, y0 + panel_h, hh, "WHAT HOLDS UP", DISC_C)
cx2 = xs[2] + panel_w / 2
y = y0 + panel_h - hh - 0.55
badge(xs[2] + 0.85, y - 0.55, 0.36, DISC_C, "check")
y = draw_block_top("olefin, thiazole-family, imide and quinoline linkages confirmed "
                    "more stable than imine by all three independent methods",
                    cx2 + 0.25, y, inner_w - 1.3, 11, DARK, weight="bold") - 0.3
divider(xs[2], panel_w, y)
y -= 0.45
bars_icon(xs[2] + 0.85, y - 0.95, 1.0, 0.85, DISC_C, [0.35, 0.95, 0.55, 0.8])
y = draw_block_top("AUC rises to 0.64-0.79 (from 0.50-0.64 chemistry-blind) "
                    "across all 15 classifiers tested",
                    cx2 + 0.25, y, inner_w - 1.3, 11, DARK) - 0.38
divider(xs[2], panel_w, y)
y -= 0.45
badge(xs[2] + 0.85, y - 0.85, 0.36, "#c53030", "cross")
draw_block_top("only 34% of papers ever report a number a reader could check, and "
               "independent-lab replication essentially does not exist",
               cx2 + 0.25, y, inner_w - 1.3, 11, DARK)

# flow arrows between panels
for xa in (xs[0] + panel_w, xs[1] + panel_w):
    ax.annotate("", xy=(xa + gap - 0.12, y0 + panel_h / 2), xytext=(xa + 0.12, y0 + panel_h / 2),
                arrowprops=dict(arrowstyle="-|>", color="#4a5568", lw=2.6,
                                 shrinkA=0, shrinkB=0), zorder=11)

# bottom headline ribbon
ribbon_y, ribbon_h = 0.25, 1.25
ribbon_w = 18.1
ax.add_patch(FancyBboxPatch((0.45, ribbon_y), ribbon_w, ribbon_h,
                             boxstyle="round,pad=0,rounding_size=0.18",
                             facecolor=RIBBON_C, edgecolor="none", zorder=12))
ribbon_lines = wrap_lines(
    "COF stability claims mostly hold up under real scrutiny, but the evidence behind "
    "them is far thinner than the literature assumes",
    ribbon_w - 0.8, 14.5, weight="bold")
ry = ribbon_y + ribbon_h / 2 + (len(ribbon_lines) - 1) * 0.23
for ln in ribbon_lines:
    ax.text(9.5, ry, ln, ha="center", va="center", fontsize=14.5, color="white",
            weight="bold", zorder=13)
    ry -= 0.46

# outer frame
ax.add_patch(Rectangle((0.08, 0.08), 19.74, 11.24, fill=False,
                        edgecolor="black", linewidth=1.6, zorder=1000))

fig.savefig("figures/graphical_abstract_Version1.png", dpi=280, bbox_inches="tight")
print("wrote figures/graphical_abstract_Version1.png")
