"""Test of the ultraFastFVA wrapper (ultrafastfva.py) against a plain FVA, on a generated model.

1. What is this for? To show that fva(), estimate(), feasibility(), load_result() and the command line give the flux
   ranges of a plain FVA with two independent LPs per reaction.
2. Why this way? The model is generated in code (fva_warm.test_problem: a random network of 406 reactions with
   coupling constraints, a chain of tied reactions, a reaction forced to zero by S and reactions blocked only by the
   bounds), so the repository needs no model file and every step of the pipeline is exercised in seconds.
3. What does it depend on? ultrafastfva.py and fva_warm.py (one folder up), gurobipy, numpy, scipy.
4. What are we assuming? The reference uses Gurobi's default method, cold, per LP. Agreement is checked to 1e-6
   relative. Output goes to tests/test_out, which is deleted at the start.
5. How would we know it's working? It prints PASS for every check and exits 0. Any difference fails it.

Run:  python tests/test_ultrafastfva.py   (from the src folder)
"""
import os, shutil, subprocess, sys
import numpy as np, scipy.io as sio
import gurobipy as gp
from gurobipy import GRB

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)
import ultrafastfva as uf
from fva_warm import test_problem

OUT = os.path.join(HERE, "test_out", "wrapper")
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
ok = True


def check(name, cond, detail=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
    ok &= bool(cond)


S, C, ds, lb, ub, rxns = test_problem(n=400, m=150, seed=11)
m = dict(S=S, C=C, dsense=ds, lb=lb, ub=ub, rxns=rxns)

# refusals
try: uf.read_model(dict(m, b=np.ones(S.shape[0]))); check("b != 0 refused", False)
except ValueError as e: check("b != 0 refused", True, str(e)[:60])

# full FVA
res = uf.fva(m, OUT, run="full", workers=2, verbose=False)
check("reaction order kept", res["rxns"] == rxns)

# reference: two cold LPs per reaction
g = gp.Model(); g.Params.OutputFlag = 0; g.Params.DualReductions = 0
v = g.addMVar(len(lb), lb=lb, ub=ub)
g.addConstr(S @ v == 0)
L = [i for i, c in enumerate(ds) if c == "L"]; G = [i for i, c in enumerate(ds) if c == "G"]
if L: g.addConstr(C[L] @ v <= 0)
if G: g.addConstr(C[G] @ v >= 0)
ref = np.full((len(lb), 2), np.nan)
for j in range(len(lb)):
    for s, sense in enumerate((GRB.MINIMIZE, GRB.MAXIMIZE)):
        g.setObjective(v[j].item() if hasattr(v[j], "item") else v[j], sense); g.reset(); g.optimize()
        if g.Status == GRB.OPTIMAL: ref[j, s] = g.ObjVal
got = np.c_[res["fmin"], res["fmax"]]
diff = np.abs(ref - got) / (1 + np.abs(ref))
check("ranges equal a plain FVA", np.isfinite(got).all() and np.isfinite(ref).all() and diff.max() <= 1e-6,
      f"{ref.size} range ends, largest relative difference {np.nanmax(diff):.2e}")

# a subset of reactions
pick = sorted(np.random.default_rng(1110).choice(len(rxns), 40, replace=False).tolist())
res_s = uf.fva(m, OUT, run="subset40", workers=2, rxns=[rxns[j] for j in pick], verbose=False)
check("subset gives the same ranges", np.allclose(np.c_[res_s["fmin"], res_s["fmax"]][pick], ref[pick], rtol=1e-6, atol=1e-6))

# command line: load, written to .mat, read back
mat = os.path.join(OUT, "full_result.mat")
p = subprocess.run([sys.executable, "-W", "ignore", os.path.join(SRC, "ultrafastfva.py"), "load", res["run_dir"], "--mat-out", mat],
                   capture_output=True, text=True)
r2 = sio.loadmat(mat, squeeze_me=True, struct_as_record=False)["result"]
check("command line load + .mat round trip", p.returncode == 0 and np.array_equal(np.asarray(r2.fmin), res["fmin"], equal_nan=True)
      and [str(x) for x in r2.rxns] == res["rxns"], p.stdout.strip())

# a model without coupling constraints
res2 = uf.fva(dict(S=S, lb=lb, ub=ub, rxns=rxns), OUT, run="nocoupling", workers=2, store_vectors=False, store_duals=False, verbose=False)
check("model without coupling constraints runs", np.isfinite(res2["fmin"]).all() and np.isfinite(res2["fmax"]).all())

# estimate()
e = uf.estimate(m, OUT, name="estimate", sample=20, workers=4, verbose=False)
check("estimate returns a solving time", e["feasible"] and e["estimate"]["wall_h"] > 0,
      f"{e['counts']['lp']} LP reactions of {e['counts']['n']}")
try: uf.estimate(m, OUT, name="estimate", sample=20, workers=4, verbose=False); check("existing estimate name refused", False)
except FileExistsError as x: check("existing estimate name refused", True, str(x)[:60])

# feasibility(): row 2 of S holds r40 alone, so r40 = 0, and forcing it to 1 makes the model infeasible
bad_lb, bad_ub = lb.copy(), ub.copy(); bad_lb[40] = bad_ub[40] = 1.0
f = uf.feasibility(dict(m, lb=bad_lb, ub=bad_ub), time_limit=60)
check("infeasible model reported infeasible by every setting", f["verdict"] == "infeasible", f"{len(f['checks'])} settings")
f = uf.feasibility(m, time_limit=60)
check("feasible model reported feasible", f["verdict"] == "feasible")

print("ALL PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
