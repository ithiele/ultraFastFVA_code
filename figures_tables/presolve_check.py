"""Check that the presolved model gives the same optimal values as the full model (Results of the ultraFastFVA paper).

1. What is this for? ultraFastFVA solves the LPs of reactions kept by the presolve on the presolved model. Gurobi does
   not state that a presolve made with a zero objective and DualReductions=0 is valid for every objective, so this
   script compares those values with LPs solved on the full model.
2. Why this way? The full-model LPs come from a separate benchmark of solver settings, which solved 100 to 200 random
   minimisations and maximisations per model on the full model with Gurobi's default settings (one per model for
   mWBM_S5). Of these, the LPs of reactions kept by the presolve (the 'survivors' stored with each FVA) are compared
   with the minimum or maximum flux value of the FVA of Table 1.
3. What does it depend on? numpy.
4. What are we assuming? Only LPs with status OPTIMAL on the full model are compared, and values not determined in the
   FVA are skipped. The relative difference is |full - presolved| / max(1, |presolved|).
5. How would we know it's working? It prints the count and the largest relative difference per model and asserts the
   totals of the paper.

Usage: python presolve_check.py <results folder>
"""
import glob, json, sys
import numpy as np

ROOT = sys.argv[1]
MODELS = ["Harvey", "PKU-Harvey", "FBIP_D0026", "FBIP_D0061", "FBIP_D0420", "ERR525696", "ERR525947", "ERR525858", "mWBM_S5"]
total, worst = 0, 0.0
for m in MODELS:
    z = np.load(f"{ROOT}/table1/{m}/" + ("fva_ranges_firstpass_2026-11-07.npz" if m == "mWBM_S5" else "fva_ranges.npz"), allow_pickle=True)
    kept = set(z["survivors"].tolist())
    recs = [json.loads(l) for f in glob.glob(f"{ROOT}/presolve_check/{m}/lp_w*.jsonl") for l in open(f) if l.strip()]
    d = []
    for r in recs:
        if r.get("status") != 2 or r["j"] not in kept: continue
        ref = (z["fmin"] if r["side"] == "min" else z["fmax"])[r["j"]]
        if np.isfinite(ref): d.append(abs(r["obj"] - ref) / max(1.0, abs(ref)))
    total += len(d); worst = max([worst] + d)
    print(f"{m}: {len(d)} LPs of kept reactions compared, largest relative difference {max(d):.1e}")
print(f"all nine models: {total} LPs, largest relative difference {worst:.1e}")
assert total == 227 and worst < 3.2e-10
