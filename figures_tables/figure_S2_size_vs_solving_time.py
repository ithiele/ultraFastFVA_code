"""Supplementary Figure S2 of the ultraFastFVA paper: model size against FVA solving time on 28 workers.

1. What is this for? To draw Supplementary Figure S2 from Table 1, so the figure and the table cannot disagree.
2. Why this way? The solving times are read from table1.tsv, written by make_table1.py from the run records. Both axes
   are logarithmic, as the models span 80,000 to 1.2 million reactions and the times 12 min to 16 h.
3. What does it depend on? matplotlib (tested with 3.9.2) and the Arial font.
4. What are we assuming? make_table1.py was run first, into the same output folder. mWBM_S5 is its first pass only,
   which the caption states.
5. How would we know it's working? Nine points, one per row of Table 1, at the times of the table.

Usage: python figure_S2_size_vs_solving_time.py <output folder of make_table1.py>
"""
import csv, os, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

OUT = sys.argv[1]
LABEL = {"Harvey": ((5, 3), "left"), "PKU-Harvey": ((5, -5), "left"), "ERR525696": ((5, -2), "left"),
         "ERR525947": ((5, -2), "left"), "ERR525858": ((5, -2), "left"), "mWBM_S5": ((-6, -2), "right"),
         "FBIP_D0026": ((5, -6), "left"), "FBIP_D0061": ((5, 5), "left"), "FBIP_D0420": ((5, -2), "left")}
T = list(csv.DictReader(open(f"{OUT}/table1.tsv"), delimiter="\t"))
ROWS = [(r["model"] + ("*" if r["model"] == "mWBM_S5" else ""), r["type"], int(r["reactions"]), float(r["solving_s"]) / 60,
         *LABEL[r["model"]]) for r in T]
STYLE = {"Whole-body": ("#009E73", "s"), "Microbiome community": ("#D55E00", "^"), "Host-microbiome": ("#0072B2", "o")}

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, ax = plt.subplots(figsize=(86 / 25.4, 70 / 25.4))
for kind, (col, mk) in STYLE.items():
    r = [x for x in ROWS if x[1] == kind]
    if not r: continue   # no legend entry for a type with no model in the figure
    ax.scatter([x[2] for x in r], [x[3] for x in r], s=22, c=col, marker=mk, edgecolors="white", linewidths=0.5, label=kind, zorder=3)
for name, kind, n, m, off, ha in ROWS:
    ax.annotate(name, (n, m), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=6.5)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(55000, 2e6); ax.set_ylim(2.5, 2000)
ax.xaxis.set_major_locator(FixedLocator([1e5, 2e5, 5e5, 1e6, 2e6])); ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["100,000", "200,000", "500,000", "1 million", "2 million"])
ax.yaxis.set_major_locator(FixedLocator([5, 15, 60, 180, 600, 1440])); ax.yaxis.set_minor_locator(NullLocator())
ax.set_yticklabels(["5 min", "15 min", "1 h", "3 h", "10 h", "24 h"])
ax.grid(True, which="major", color="#e4e4e2", linewidth=0.5, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlabel("Reactions in the model (log scale)")
ax.set_ylabel("Total solving time, 28 workers (log scale)")
ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2)
fig.tight_layout(pad=0.4)
for ext, kw in (("pdf", {}), ("png", {"dpi": 600}), ("svg", {})):
    fig.savefig(f"{OUT}/figure_S2_size_vs_solving_time.{ext}", **kw)
print(OUT)
