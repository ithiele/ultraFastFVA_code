"""Test of ultrafastfva.py with cobra.Model input (COBRApy).

1. What is this for? To show that fva() gives the right flux ranges when it is handed a cobra.Model, with and without
   coupling constraints, and that constraints it cannot represent are refused.
2. Why this way? Part 1 uses e_coli_core (bundled with COBRApy as 'textbook') and compares with COBRApy's own
   flux_variability_analysis at fraction_of_optimum=0, which has the same feasible set. Part 2 needs a COBRA Toolbox
   model file with coupling constraints, named in the environment variable UFVA_TEST_COBRA_MAT (for example one of the
   models of Supplementary Data S4). COBRApy's load_matlab_model drops the coupling constraints of such a file
   (COBRApy 0.32.1, without a warning). The test shows this, loads the file with ultrafastfva.load_cobra instead, and
   requires the flux ranges of 100 random reactions to equal those of an FVA of the .mat file itself.
3. What does it depend on? COBRApy (tested with 0.32.1), gurobipy, numpy, scipy, ultrafastfva.py one folder up.
4. What are we assuming? COBRApy's FVA tolerances differ from those of ultraFastFVA, so agreement is checked to 1e-6
   relative. In part 2, the reactions EX_microbeBiomass[fe] and communityBiomass are fixed to [1, 1] when present, as
   for the microbiome models of the paper.
5. How would we know it's working? Every line prints PASS and the script exits 0. Part 2 is skipped (and says so) when
   UFVA_TEST_COBRA_MAT is not set.
"""
import os, shutil, sys, warnings
import numpy as np
import cobra
from cobra.flux_analysis import flux_variability_analysis

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import ultrafastfva as uf

OUT = os.path.join(HERE, "test_out", "cobrapy")
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
ok = True


def check(name, cond, detail=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
    ok &= bool(cond)


def reldiff(a, b):
    both = np.isfinite(a) & np.isfinite(b)
    return both.sum(), (np.abs(a - b)[both] / (1 + np.abs(b[both]))).max()


def warned(model):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); uf.read_model(model)
    return any(issubclass(x.category, uf.UncoupledModelWarning) for x in w)


# 1. e_coli_core against COBRApy's own FVA
ec = cobra.io.load_model("textbook")
ec.solver = "gurobi"
ref = flux_variability_analysis(ec, fraction_of_optimum=0.0, processes=1)
res = uf.fva(ec, OUT, run="ecoli", workers=2, verbose=False)
got = np.c_[res["fmin"], res["fmax"]]
want = ref.loc[res["rxns"], ["minimum", "maximum"]].to_numpy()
n, d = reldiff(got, want)
check("e_coli_core: ranges equal COBRApy's FVA", n == want.size and d <= 1e-6,
      f"{n} of {want.size} range ends, largest relative difference {d:.2e}")
check("e_coli_core: warning for a model without coupling constraints (a warning, not an error)", warned(ec))

# refusals
rx = ec.reactions
bad = ec.problem.Constraint(rx[0].flux_expression, ub=5, name="rhs_not_zero"); ec.add_cons_vars([bad])
try: uf.read_model(ec); check("constraint with right-hand side 5 refused", False)
except ValueError as e: check("constraint with right-hand side 5 refused", "rhs_not_zero" in str(e), str(e)[:70])
ec.remove_cons_vars([bad])
bad = ec.problem.Constraint(rx[0].forward_variable, ub=0, name="forward_only"); ec.add_cons_vars([bad])
try: uf.read_model(ec); check("constraint on a forward variable alone refused", False)
except ValueError as e: check("constraint on a forward variable alone refused", "net flux" in str(e), str(e)[:70])
ec.remove_cons_vars([bad])

# 2. a coupled COBRA Toolbox model through COBRApy
SRC = os.environ.get("UFVA_TEST_COBRA_MAT")
if not SRC:
    print("SKIP part 2: set UFVA_TEST_COBRA_MAT to a COBRA Toolbox .mat file with coupling constraints")
else:
    mat = uf.read_model(SRC)
    cm = cobra.io.load_matlab_model(SRC)
    nocpl = uf.read_model(cm)
    check("load_matlab_model drops the coupling constraints", nocpl["C"].shape[0] == 0 and mat["C"].shape[0] > 0,
          f"{mat['C'].shape[0]} coupling rows in the .mat, {nocpl['C'].shape[0]} in the cobra.Model")
    check("warning for the model load_matlab_model returned", warned(cm))
    lc = uf.load_cobra(SRC)
    check("load_cobra: no warning", not warned(lc))
    back = uf.read_model(lc)
    check("load_cobra reads back as the .mat's S, C, dsense, lb, ub, rxns",
          (back["S"] != mat["S"]).nnz == 0 and back["dsense"] == mat["dsense"] and (back["C"] != mat["C"]).nnz == 0
          and np.array_equal(back["lb"], mat["lb"]) and np.array_equal(back["ub"], mat["ub"]) and back["rxns"] == mat["rxns"])
    for r in ("EX_microbeBiomass[fe]", "communityBiomass"):
        if r in mat["rxns"]:
            j = mat["rxns"].index(r); mat["lb"][j] = mat["ub"][j] = 1.0
            lc.reactions.get_by_id(r).bounds = (1.0, 1.0)
    pick = sorted(np.random.default_rng(1110).choice(len(mat["rxns"]), 100, replace=False).tolist())
    ids = [mat["rxns"][j] for j in pick]
    a = uf.fva(mat, OUT, run="mat100", workers=4, rxns=ids, store_vectors=False, store_duals=False, verbose=False)
    b = uf.fva(lc, OUT, run="load_cobra100", workers=4, rxns=ids, store_vectors=False, store_duals=False, verbose=False)
    n, d = reldiff(np.c_[b["fmin"][pick], b["fmax"][pick]], np.c_[a["fmin"][pick], a["fmax"][pick]])
    check("load_cobra model: ranges equal those of the .mat file", n == 2 * len(pick) and d <= 1e-6,
          f"{n} of {2 * len(pick)} range ends, largest relative difference {d:.2e}")

print("ALL PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
