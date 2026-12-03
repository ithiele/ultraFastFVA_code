"""Figure 1 of the ultraFastFVA paper: the pipeline, with the reaction counts of Harvey.

1. What is this for? The overview figure of the paper.
2. Why this way? Boxes and arrows drawn with matplotlib. The counts are typed into the boxes, and are checked against
   harvey_pipeline_counts.json, which make_supplementary.py computes from the model with ultraFastFVA's own functions.
3. What does it depend on? matplotlib (tested with 3.9.2) and the Arial font.
4. What are we assuming? make_supplementary.py was run first, into the same output folder.
5. How would we know it's working? The asserts pass, and the figure shows seven boxes with these counts.

Usage: python figure1_overview.py <output folder of make_supplementary.py>
"""
import json, os, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = sys.argv[1]
c = json.load(open(f"{OUT}/harvey_pipeline_counts.json"))
assert c["equal bounds, no LP"] == 1433 and c["no_lp_after_equal_bounds"] == 36793 and c["LP on the full model"] == 277
assert c["LP on the presolved model, kept by the presolve"] + c["LP on the presolved model, by substitution"] == 41436
assert c["structural reduction, tied to a representative reaction, no LP"] + c["structural reduction, forced to zero by S, no LP"] == 35677
assert c["substitution, constant expression, no LP"] == 114 and c["bounds reduction, forced to zero by the bounds, no LP"] == 1002
assert (c["presolved_rows"], c["presolved_columns"], c["full_rows"]) == (15544, 37292, 134891)
assert 79939 - 1433 - 37292 == 41214
L, MW, R, RW = 50, 300, 430, 306; mc, rc = L + MW / 2, R + RW / 2
EDGE, ACC, INK, QUIET = "#6f6f6f", "#0072B2", "#1a1a1a", "#555555"
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
Y0, Y1, W = 52, 562, 760
fig = plt.figure(figsize=(178 / 25.4, 178 / 25.4 * (Y1 - Y0) / W)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(20, W - 4); ax.set_ylim(Y1, Y0); ax.axis("off")
PX = 178 / 25.4 * 72 / (W - 24)   # points per widget pixel
def box(x, y, w, h, title, lines, main=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc=(0, 0.447, 0.698, 0.12) if main else "none",
                                ec=ACC if main else EDGE, lw=(2 if main else 1.25) * PX))
    ax.text(x + 12, y + 24, title, fontsize=13 * PX, fontweight="bold", color=INK, va="baseline")
    for i, t in enumerate(lines):
        ax.text(x + 12, y + 40 + 16 * i, t, fontsize=11.5 * PX, color=INK if main else QUIET, va="baseline")
def arrow(pts):
    xs, ys = zip(*pts); ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1] - 0.01,), color=EDGE, lw=1.25 * PX)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.25 * PX, mutation_scale=7, shrinkA=0, shrinkB=0))
arrow([(L + MW, 88), (R, 88)]); arrow([(mc, 116), (mc, 148)]); arrow([(mc, 220), (mc, 252)]); arrow([(L + MW, 296), (R, 296)])
arrow([(mc, 340), (mc, 388)]); arrow([(L + MW - 30, 340), (L + MW - 30, 364), (rc, 364), (rc, 388)])
arrow([(mc, 444), (mc, 476)]); arrow([(rc, 444), (rc, 476)])
ax.text(mc + 10, 136, "78,506 reactions with a flux range", fontsize=11.5 * PX, color=QUIET, va="baseline")
box(L, 60, MW, 56, "Harvey model", ["79,939 reactions · 78,422 coupling rows"])
box(R, 60, RW, 56, "Equal bounds: 1,433 reactions", ["flux range is the bound, no LP"])
box(L, 148, MW, 72, "Gurobi presolve, once (0.4 s)", ["keeps 37,292 reactions", "removes 41,214 reactions"])
box(L, 252, MW, 88, "Three reductions, no LPs", ["structural reduction, from S", "substitution, from S and the kept reactions", "bounds reduction, from the bounds"])
box(R, 252, RW, 88, "No LP: 36,793 reactions", ["35,677 tied, or forced to zero by S", "114 constant expressions", "1,002 forced to zero by the bounds"])
box(L, 388, MW, 56, "LP on the presolved model: 41,436", ["15,544 × 37,292 · without reductions: 37,292"])
box(R, 388, RW, 56, "LP on the full model: 277", ["134,891 × 79,939 · without reductions: 41,214"], main=True)
box(L, 476, R + RW - L, 76, "Solving: parallel workers share one queue",
    ["warm-started primal simplex, presolve off · next LP: reaction closest to its bound · saved every 10 LPs",
     "skipping: an LP is not solved when a flux vector of this FVA or of a previous FVA (reuse) reaches the bound"])
for ext in ("pdf", "png", "svg"): fig.savefig(f"{OUT}/figure1_overview_pipeline.{ext}", dpi=600)
print(OUT)
