"""Table 1 of the ultraFastFVA paper (model size, estimated and measured solving time, unsolved LPs), from the results folder.

1. What is this for? To regenerate Table 1 from the run records, so that no number in it is typed by hand.
2. Why this way? The estimate is recomputed with src/estimate_time.py from the stored map counts and LP sample, which
   is what a user of the tool gets. The solving time is the sum of the elapsed times of the first pass and the retry
   pass in each run's timing.jsonl. mWBM_S5 ran its first pass in several sessions; its time is the longest worker of
   the presolved-model phase plus presolve and maps (from fva.log) plus the full-model phase (timing.jsonl). A cold start
   of the full model that reached its 3,600 s limit and was then repeated is not counted.
3. What does it depend on? numpy and src/estimate_time.py (standard library only).
4. What are we assuming? The results folder has the layout written by make_results_bundle.py. Unsolved LPs are the
   LPs not solved after the retry pass ('failed' in the last timing line).
5. How would we know it's working? The script prints the table and writes table1.tex and table1.tsv. Every value is
   compared with the values in the submitted manuscript (EXPECTED below), and a difference stops the script.

Usage: python make_table1.py <results folder> <output folder>
"""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import estimate_time as et

ROWS = [  # name, type, sample
    ("Harvey", "Whole-body", "sample20b"), ("PKU-Harvey", "Whole-body", "sample20b"),
    ("FBIP_D0026", "Microbiome community", "sample20b"), ("FBIP_D0061", "Microbiome community", "sample20b"),
    ("FBIP_D0420", "Microbiome community", "sample20b"), ("ERR525696", "Host-microbiome", "sample20b"),
    ("ERR525947", "Host-microbiome", "sample20b"), ("ERR525858", "Host-microbiome", "sample20b"),
    ("mWBM_S5", "Host-microbiome", "sample100"),
]
# as printed in the manuscript: reactions, estimate, range, solving time, unsolved LPs
EXPECTED = {
    "Harvey": (79939, "5 min", "3 to 10 min", "13 min 15 s", 0),
    "PKU-Harvey": (79939, "9 min", "5 to 19 min", "11 min 38 s", 0),
    "FBIP_D0026": (164271, "6 min", "6 min to 1.1 h", "15 min 38 s", 9),
    "FBIP_D0061": (172364, "15 min", "8 to 30 min", "17 min 13 s", 6),
    "FBIP_D0420": (257021, "19 min", "10 to 38 min", "29 min 51 s", 7),
    "ERR525696": (128181, "37 min", "19 min to 1.2 h", "47 min 0 s", 29),
    "ERR525947": (195567, "1.3 h", "39 min to 2.6 h", "1 h 57 min", 35),
    "ERR525858": (331893, "3.9 h", "1.9 to 7.7 h", "2 h 58 min", 55),
    "mWBM_S5": (1234798, "14.8 h", "7.4 to 29.6 h", "16 h 19 min", 6790),
}
WORKERS = 28


def lines(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def est(h):
    return f"{h * 60:.0f} min" if h < 1 else f"{h:.1f} h"


def est_range(lo, hi):
    a, b = est(lo), est(hi)
    return f"{a.split()[0]} to {b}" if a.split()[1] == b.split()[1] else f"{a} to {b}"


def solving(s):
    s = round(s)
    return f"{s // 60} min {s % 60} s" if s < 3600 else f"{s // 3600} h {round((s % 3600) / 60)} min"


def s5_seconds(d):
    log = open(f"{d}/fva.log").read()
    pre = max(int(x) for x in re.findall(r"finished \d+ LPs in (\d+)s", log))
    setup = float(re.search(r"presolve ([\d.]+)s", log).group(1)) + float(re.search(r"maps ([\d.]+)s", log).group(1))
    full = sum(r["wall_s"] for r in lines(f"{d}/timing.jsonl"))
    return pre + setup + full


def table(root):
    out = []
    for name, kind, sample in ROWS:
        d = f"{root}/table1/{name}"
        n = len(np.load(f"{d}/fva_ranges.npz", allow_pickle=True)["fmin"])
        _, _, e = et.for_dir(f"{root}/estimates/{name}", sample, WORKERS)
        t = lines(f"{d}/timing.jsonl")
        secs = s5_seconds(d) if name == "mWBM_S5" else sum(r["wall_s"] for r in t)
        out.append(dict(model=name, type=kind, reactions=n, estimate=est(e["wall_h"]),
                        estimate_range=est_range(e["wall_h_low"], e["wall_h_high"]), solving_s=round(secs, 1),
                        solving=solving(secs), unsolved=t[-1]["failed"], first_pass_s=t[0]["wall_s"],
                        within_range=e["wall_h_low"] * 3600 <= t[0]["wall_s"] <= e["wall_h_high"] * 3600))
    return out


if __name__ == "__main__":
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    T = table(root)
    bad = 0
    for r in T:
        got = (r["reactions"], r["estimate"], r["estimate_range"], r["solving"], r["unsolved"])
        ok = got == EXPECTED[r["model"]]
        bad += not ok
        print(("ok  " if ok else "DIFF"), r["model"], got, "" if ok else f"manuscript {EXPECTED[r['model']]}")
    with open(f"{outdir}/table1.tsv", "w") as f:
        f.write("\t".join(T[0]) + "\n")
        for r in T: f.write("\t".join(str(v) for v in r.values()) + "\n")
    tex = "\n".join(f"{r['model'].replace('_', chr(92) + '_'):20s}& {r['type']:20s}& {r['reactions']:>9,} & "
                    f"{r['estimate']} ({r['estimate_range']}) & {r['solving']} & {r['unsolved']:,} \\\\" for r in T)
    tex = tex.replace(" min", "\\,min").replace(" h", "\\,h").replace(" s ", "\\,s ")
    open(f"{outdir}/table1_rows.tex", "w").write(tex + "\n")
    print("\n" + tex)
    sys.exit(1 if bad else 0)
