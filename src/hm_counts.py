"""Presolve size, map counts and random-reaction list for a model; no LP except a feasibility check. See README.md.

1. What is this for? The size of the FVA on a new model before running it, and a random reaction sample for --rxns.
2. Why this way? It calls fva_warm's own presolve and maps, so its counts are those a run would use.
3. Depends on: fva_warm.py and its maps, Gurobi.
4. Assumptions / risks: the zero-objective solve only shows feasibility with the given bounds.
5. How would we know it's working? lp + constant etc. add up to the reactions with open bounds, asserted below.
"""
import json, os, sys, time, numpy as np
from fva_warm import *
if __name__ == "__main__":
    t = time.perf_counter(); S, C, ds, lb, ub, rxns = load_problem(); n = len(lb); d = dict(n=n, load_s=round(time.perf_counter() - t, 1))
    t = time.perf_counter(); g, v, pre, keep = presolved(S, C, ds, lb, ub, rxns); d.update(presolve_s=round(time.perf_counter() - t, 1), full=[g.NumConstrs, g.NumVars], reduced=[pre.NumConstrs, pre.NumVars])
    pre.setParam("Presolve", 0); pre.setParam("Method", 2); pre.setParam("Crossover", 0); pre.setParam("Threads", 2); t = time.perf_counter(); pre.setObjective(0.0); pre.optimize(); d.update(feasible_status=pre.Status, feasible_s=round(time.perf_counter() - t, 1))
    sidx = np.array(sorted(keep)); eff_lb, eff_ub = lb.copy(), ub.copy()
    for i in sidx: eff_lb[i], eff_ub[i] = keep[i].LB, keep[i].UB
    targets = eff_lb < eff_ub; surv = np.zeros(n, bool); surv[sidx] = True
    t = time.perf_counter(); E, c, ok = expr_map(S, surv, np.where(eff_lb == eff_ub, eff_lb, np.nan)); in_pre = surv | ok
    rep, a, passes = lp_map(S, 4 * ~targets + 2 * surv + in_pre); Z = blocked(S, C, ds, eff_lb, eff_ub); Z0 = Z.copy(); Z[rep[Z & (rep >= 0)]] = True
    derived = targets & (rep != np.arange(n)); need = targets & ~derived; r_ = rep[derived]; need[r_[r_ >= 0]] |= targets[r_[r_ >= 0]]
    const = need & ~surv & ok & (np.diff(E.indptr) == 0); lp = need & ~const & ~Z; d["maps_s"] = round(time.perf_counter() - t, 1)
    d.update(equal=int((~targets).sum()), zero_by_bounds=int((Z & targets).sum()), structural=int((targets & ~Z & derived).sum()), constant=int((const & ~Z).sum()),
             lp=int(lp.sum()), lp_kept=int((lp & surv).sum()), lp_substituted=int((lp & ~surv & ok).sum()), lp_full=int((lp & ~in_pre).sum()))
    assert d["equal"] + d["zero_by_bounds"] + d["structural"] + d["constant"] + d["lp"] == n, d
    pick = np.random.default_rng(20261105).choice(np.flatnonzero(lp), int(os.environ.get("SAMPLE_N", 20)), replace=False)
    open(sys.argv[1], "w").write("\n".join(rxns[j] for j in pick) + "\n")
    print(json.dumps(d))
