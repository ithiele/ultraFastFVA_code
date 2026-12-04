"""Test of the batch mode of ultraFastFVA (ultrafastfva.fva_batch) on generated models.

1. What is this for? To show that fva_batch() gives, for every model of a batch, the flux ranges of fva() on that
   model and of a plain FVA with two independent LPs per reaction, and that the bookkeeping of a batch holds.
2. Why this way? The models are generated in code (fva_warm.test_problem with different sizes and seeds), so the
   repository needs no model file. The batch holds the cases a real batch meets: models of different size, one
   infeasible model, one file that is not a model, a second start of the same batch, and a model added later.
3. What does it depend on? ultrafastfva.py and fva_warm.py (one folder up), gurobipy, numpy, scipy.
4. What are we assuming? Agreement is checked to 1e-6 relative. The comparison with fva() uses one worker there, as
   batch mode always does, but the two need not solve the LPs in the same order, so equal ranges are required, not
   equal files. Output goes to tests/test_out/batch, which is deleted at the start.
5. How would we know it's working? It prints PASS for every check and exits 0. Any difference fails it.

Run:  python tests/test_batch.py   (from the src folder)
"""
import json, os, shutil, subprocess, sys
import numpy as np
import gurobipy as gp
from gurobipy import GRB

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)
import ultrafastfva as uf
from fva_warm import test_problem

ok = True


def check(name, cond, detail=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
    ok &= bool(cond)


def plain_fva(m):
    g = gp.Model(); g.Params.OutputFlag = 0; g.Params.DualReductions = 0
    v = g.addMVar(len(m["lb"]), lb=m["lb"], ub=m["ub"]); g.addConstr(m["S"] @ v == 0)
    L = [i for i, c in enumerate(m["dsense"]) if c == "L"]; G = [i for i, c in enumerate(m["dsense"]) if c == "G"]
    if L: g.addConstr(m["C"][L] @ v <= 0)
    if G: g.addConstr(m["C"][G] @ v >= 0)
    ref = np.full((len(m["lb"]), 2), np.nan)
    for j in range(len(m["lb"])):
        for s, sense in enumerate((GRB.MINIMIZE, GRB.MAXIMIZE)):
            g.setObjective(v[j], sense); g.reset(); g.optimize()
            if g.Status == GRB.OPTIMAL: ref[j, s] = g.ObjVal
    return ref


def main():
    OUT = os.path.join(HERE, "test_out", "batch")
    shutil.rmtree(OUT, ignore_errors=True); MD = os.path.join(OUT, "models"); os.makedirs(MD)
    models = {}
    for name, (n, m_, seed) in dict(a=(120, 45, 3), b=(200, 80, 5), c=(300, 110, 9), d=(90, 30, 21), e=(400, 150, 11)).items():
        S, C, ds, lb, ub, rxns = test_problem(n=n, m=m_, seed=seed)
        models[name] = dict(S=S, C=C, dsense=ds, lb=lb, ub=ub, rxns=rxns)
        uf.write_model(models[name], os.path.join(MD, name + ".mat"))
    bad = dict(models["a"], lb=models["a"]["lb"].copy(), ub=models["a"]["ub"].copy())
    bad["lb"][40] = bad["ub"][40] = 1.0                  # row 2 of S holds r40 alone, so r40 = 0: infeasible
    uf.write_model(bad, os.path.join(MD, "infeasible.mat"))
    open(os.path.join(MD, "notamodel.mat"), "w").write("this is not a .mat file\n")

    R = os.path.join(OUT, "runs")
    r = uf.fva_batch(MD, R, jobs=3, verbose=False)
    st = {x["model"]: x["status"] for x in r["records"]}
    check("every model has a record", sorted(st) == sorted(list(models) + ["infeasible", "notamodel"]), str(r["counts"]))
    check("feasible models are ok", all(st[k] == "ok" for k in models))
    check("infeasible model reported infeasible", st["infeasible"] == "infeasible")
    check("unreadable file is an error, and the batch went on", st["notamodel"] == "error",
          next(x["message"] for x in r["records"] if x["model"] == "notamodel")[:70])
    worst_plain = worst_single = 0.0; fine = True
    for k, m in models.items():
        got = uf.load_result(os.path.join(R, k, "fva")); g2 = np.c_[got["fmin"], got["fmax"]]
        ref = plain_fva(m)
        single = uf.fva(m, os.path.join(OUT, "single_" + k), workers=1, stagger_s=0, verbose=False); s2 = np.c_[single["fmin"], single["fmax"]]
        fine &= got["rxns"] == m["rxns"] and np.isfinite(g2).all() and np.isfinite(ref).all()
        worst_plain = max(worst_plain, float((np.abs(ref - g2) / (1 + np.abs(ref))).max()))
        worst_single = max(worst_single, float((np.abs(s2 - g2) / (1 + np.abs(s2))).max()))
    check("ranges equal a plain FVA", fine and worst_plain <= 1e-6, f"largest relative difference {worst_plain:.2e}")
    check("ranges equal fva() on the same model", worst_single <= 1e-6, f"largest relative difference {worst_single:.2e}")
    one = os.path.join(R, "a", "fva")
    check("the run folder holds what fva() writes",
          all(os.path.exists(os.path.join(one, f)) for f in ("fva_ranges.npz", "timing.jsonl", "run.json", "network.json",
                                                             "gurobi_presolve_once.log", "gurobi_pre_w0.log", "vec_pre_w0.f32", "dual_pre_w0.f32")))
    check("the Gurobi log has a marker per LP", "===== LP column" in open(os.path.join(one, "gurobi_pre_w0.log")).read())
    lines = [json.loads(l) for l in open(r["batch_log"])]
    check("batch.jsonl has one line per solved model", len(lines) == 7)
    check("no environment variable of a run is left behind", not any(k in os.environ for k in ("FVA_MODEL", "FVA_RETRY_FAILED", "FVA_NO_VECTORS")))

    # second start: finished models are skipped, the unreadable one is tried again; a new model is solved
    S, C, ds, lb, ub, rxns = test_problem(n=150, m=60, seed=33)
    models["f"] = dict(S=S, C=C, dsense=ds, lb=lb, ub=ub, rxns=rxns); uf.write_model(models["f"], os.path.join(MD, "f.mat"))
    before = os.path.getmtime(os.path.join(one, "fva_ranges.npz"))
    r2 = uf.fva_batch(MD, R, jobs=2, verbose=False)
    st2 = {x["model"]: x["status"] for x in r2["records"]}
    check("second start skips the finished models", all(st2[k] == "skipped" for k in list("abcde") + ["infeasible"]) and
          os.path.getmtime(os.path.join(one, "fva_ranges.npz")) == before, str(r2["counts"]))
    got = uf.load_result(os.path.join(R, "f", "fva")); ref = plain_fva(models["f"])
    check("second start solves the new model", st2["f"] == "ok" and
          float((np.abs(ref - np.c_[got["fmin"], got["fmax"]]) / (1 + np.abs(ref))).max()) <= 1e-6)

    # without vectors and duals; models given as a list
    R3 = os.path.join(OUT, "runs_novec")
    r3 = uf.fva_batch([os.path.join(MD, k + ".mat") for k in "ab"], R3, jobs=1, store_vectors=False, store_duals=False, verbose=False)
    got = uf.load_result(os.path.join(R3, "b", "fva")); ref = plain_fva(models["b"])
    check("without vectors: same ranges, no vector file", r3["counts"] == {"ok": 2} and not os.path.exists(os.path.join(R3, "b", "fva", "vec_pre_w0.f32"))
          and float((np.abs(ref - np.c_[got["fmin"], got["fmax"]]) / (1 + np.abs(ref))).max()) <= 1e-6)

    # two files of the same name are refused
    D2 = os.path.join(OUT, "other"); os.makedirs(D2); shutil.copy(os.path.join(MD, "a.mat"), D2)
    try: uf.fva_batch([os.path.join(MD, "a.mat"), os.path.join(D2, "a.mat")], os.path.join(OUT, "dup"), verbose=False); check("same file name twice refused", False)
    except ValueError as x: check("same file name twice refused", True, str(x)[:60])

    # a process that dies: the model is recorded as crashed and the others are still solved
    R4 = os.path.join(OUT, "runs_crash"); os.environ["UFVA_TEST_CRASH_ON"] = "c"
    r4 = uf.fva_batch([os.path.join(MD, k + ".mat") for k in "abcd"], R4, jobs=2, verbose=False); del os.environ["UFVA_TEST_CRASH_ON"]
    st4 = {x["model"]: x["status"] for x in r4["records"]}
    check("a dead process loses only its model", st4 == dict(a="ok", b="ok", c="crashed", d="ok"), str(st4))
    r5 = uf.fva_batch([os.path.join(MD, k + ".mat") for k in "abcd"], R4, jobs=2, verbose=False)
    check("the next start solves the crashed model", {x["model"]: x["status"] for x in r5["records"]} == dict(a="skipped", b="skipped", c="ok", d="skipped"))

    # command line
    p = subprocess.run([sys.executable, "-W", "ignore", os.path.join(SRC, "ultrafastfva.py"), "batch", os.path.join(MD, "a.mat"),
                        os.path.join(MD, "d.mat"), os.path.join(OUT, "runs_cli"), "--jobs", "2", "--quiet"], capture_output=True, text=True)
    check("command line", p.returncode == 0 and "2 ok" in p.stdout, p.stdout.strip()[-90:])

    # processes that cannot start (the calling script comes from standard input): an error, not an endless loop
    code = f"import sys; sys.path.insert(0, {SRC!r}); import ultrafastfva as uf\nuf.fva_batch({MD!r}, {os.path.join(OUT, 'runs_stdin')!r}, jobs=2, verbose=False)\n"
    try:
        p = subprocess.run([sys.executable, "-W", "ignore", "-"], input=code, capture_output=True, text=True, timeout=120)
        check("processes that cannot start stop the batch with an explanation", p.returncode != 0 and "before taking a model" in p.stderr)
    except subprocess.TimeoutExpired:
        check("processes that cannot start stop the batch with an explanation", False, "still running after 120 s")

    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":       # the batch processes are spawned: they import this file, so the test must not run on import
    sys.exit(main())
