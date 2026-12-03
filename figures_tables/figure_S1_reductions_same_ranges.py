"""Supplementary Figure S1 of the ultraFastFVA paper: the reductions and the reuse of a previous FVA give the same flux
ranges as the reference FVA.

1. What is this for? Shows for Harvey and PKU-Harvey that the flux ranges with the three reductions (and, for
   PKU-Harvey, with the reuse of the Harvey FVA) equal those of the reference FVA, to within solver tolerance.
2. Why this way? (a, b) each minimum and maximum flux value against the same value of the reference FVA, on
   symmetric-logarithmic axes, as the values run from -1e6 to 1e6 and many are 0. (c) the cumulative share of all
   values against their absolute difference, with two reference FVAs of Harvey as a baseline. Values are compared by
   position, never by reaction name (Harvey uses 726 reaction names twice).
3. What does it depend on? matplotlib (tested with 3.9.2), numpy and the Arial font.
4. What are we assuming? Values not determined in either FVA are left out: 2 in the first reference FVA of Harvey and
   40 in the second. Differences of 0 or at most 1e-12 are drawn at the left edge of (c).
5. How would we know it's working? All points lie on the diagonal in (a, b), and every curve in (c) reaches 1 before
   1e-3.

Usage: python figure_S1_reductions_same_ranges.py <results folder> <output folder>
"""
import os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = sys.argv[1] + "/comparison/", sys.argv[2]; os.makedirs(OUT, exist_ok=True)
L = lambda p: np.load(p + "/fva_ranges.npz", allow_pickle=True)

def pairs(a, b):
    A, B = L(a), L(b); assert [str(x) for x in A["rxns"]] == [str(x) for x in B["rxns"]], "different reactions or order"
    x = np.concatenate([A["fmin"], A["fmax"]]).astype(float); y = np.concatenate([B["fmin"], B["fmax"]]).astype(float)
    m = np.isfinite(x) & np.isfinite(y); return x[m], y[m], int((~m).sum())

BLUE, VERM, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#6f6f6f"
C = {"hm": (R + "harvey_reductions", R + "harvey_reference_1"), "pm": (R + "pku_reductions", R + "pku_reference"),
     "pr": (R + "pku_reductions_reuse", R + "pku_reference"), "base": (R + "harvey_reference_1", R + "harvey_reference_2")}
D = {k: pairs(*v) for k, v in C.items()}
for k, (x, y, o) in D.items():
    d = np.abs(x - y); print(k, "ends", len(d), "open", o, "max", d.max(), "<=1e-6", (d <= 1e-6).mean())

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "mathtext.default": "regular"})
fig, ax = plt.subplots(1, 3, figsize=(178 / 25.4, 62 / 25.4), gridspec_kw={"width_ratios": [1, 1, 1.25]})
ticks = [-1e6, -1e4, -100, -1, 0, 1, 100, 1e4, 1e6]; tl = [r"$-10^6$", r"$-10^4$", "−100", "−1", "0", "1", "100", r"$10^4$", r"$10^6$"]
def scatter(a, series, title):
    a.plot([-2e6, 2e6], [-2e6, 2e6], color="#c8c8c6", lw=0.6, zorder=1)
    for x, y, col, mk, lab in series:
        a.scatter(y, x, s=4, c=col, marker=mk, linewidths=0, alpha=0.6, label=lab, rasterized=True, zorder=2)
    for f in (a.set_xscale, a.set_yscale): f("symlog", linthresh=1)
    a.set_xlim(-2e6, 2e6); a.set_ylim(-2e6, 2e6); a.set_xticks(ticks, tl); a.set_yticks(ticks, tl)
    a.tick_params(axis="x", labelsize=6, rotation=0); a.tick_params(axis="y", labelsize=6)
    a.set_xlabel("Flux value, reference FVA\n(symmetric log scale)"); a.set_title(title, fontsize=7, loc="left")
    a.spines[["top", "right"]].set_visible(False)
    for t in a.get_xticklabels()[1::2]: t.set_visible(False)
scatter(ax[0], [(D["hm"][0], D["hm"][1], BLUE, "o", "with reductions")], "a  Harvey")
ax[0].set_ylabel("Flux value, with reductions\n(symmetric log scale)")
scatter(ax[1], [(D["pm"][0], D["pm"][1], BLUE, "o", "with reductions"), (D["pr"][0], D["pr"][1], VERM, "^", "with reductions and reuse")], "b  PKU-Harvey")
ax[1].legend(loc="upper left", frameon=False, markerscale=2.5, handletextpad=0.2, fontsize=6)

c = ax[2]; FLOOR = 1e-12
for k, col, ls, lab in (("hm", BLUE, "-", "Harvey, reductions"), ("pm", GREEN, "-", "PKU-Harvey, reductions"),
                        ("pr", VERM, "-", "PKU-Harvey, reductions and reuse"), ("base", GREY, "--", "Harvey, two reference FVAs")):
    d = np.sort(np.maximum(np.abs(D[k][0] - D[k][1]), FLOOR)); f = np.arange(1, len(d) + 1) / len(d)
    c.step(np.r_[FLOOR, d], np.r_[0, f], where="post", color=col, ls=ls, lw=1.0, label=lab)
c.axvline(1e-3, color="#9a9a98", lw=0.6, ls=":")
c.set_xscale("log"); c.set_xlim(FLOOR * 0.5, 1e-2); c.set_ylim(0.8, 1.005)
c.set_xticks([1e-12, 1e-9, 1e-6, 1e-3], [r"0 or $\leq10^{-12}$", r"$10^{-9}$", r"$10^{-6}$", r"$10^{-3}$"]); c.tick_params(labelsize=6)
c.set_xlabel("Absolute difference between the two FVAs\n(log scale)"); c.set_ylabel("Share of minimum and maximum\nflux values, cumulative (from 0.8)")
c.set_title("c  Differences, all minimum and maximum flux values", fontsize=7, loc="left")
c.legend(loc="lower right", frameon=False, fontsize=6, handlelength=1.6)
c.grid(True, color="#e4e4e2", lw=0.5); c.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.4, w_pad=1.2)
for ext, kw in (("pdf", {"dpi": 600}), ("png", {"dpi": 600}), ("svg", {"dpi": 600})):
    fig.savefig(f"{OUT}/figure_S1_reductions_same_ranges.{ext}", **kw)
print(OUT)
