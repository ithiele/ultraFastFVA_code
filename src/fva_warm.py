"""Warm-started FVA on Harvey: Gurobi presolve once, primal simplex, presolve off, bound-pruning, greedy order.

Run it with the test sample first:   python fva_warm.py --run sample --workers 1 --limit 20
After a crash or a kill, continue:   python fva_warm.py --run <same name> --resume [--workers N]

Step 1 (main): presolve the model once (DualReductions=0, so no reduction depends on an objective) and
  record which original columns survive and their implied bounds.
Step 2: LPs for the surviving columns, and for removed columns expr_map expresses, on the presolved model. Primal simplex, Presolve=0, Threads=1.
Step 3: LPs for the removed columns expr_map cannot express, on the full model.
After every solve the next (column, direction) is the open one whose current flux is closest to its bound,
and an end is closed without an LP when any solution already sits on it. State shared across workers is
monotone (flags only turn True, results are written once), so a race costs a missed skip, not a wrong answer.
An LP the solver wrongly calls infeasible is retried: NumericFocus=3, start basis, dual simplex unscaled, then
barrier (Ines, 2026-11-10: "if simplex fails try to use default"; FBIP_D0420). See README.md.
Duals (Pi, RC) are stored with every vector unless --no-duals. See README.md.
--no-vectors keeps only the ranges and the LP index (huge models: mWBM_S5's vectors alone would be about 1 TB). It reaches
the workers through FVA_NO_VECTORS, and such a run offers only its ranges to a later --reuse. Storing stays the default.

Structural map (structural_map.py, unless --no-map): reactions S ties to another one (x_j = a x_rep) get no LP;
their range is a times the range of x_rep, ends swapped for a < 0. Reactions S forces to 0 get [0, 0]. One
reaction per class is solved: a fixed one if the class has it, else one on the presolved model (cheap LP), else any.

Substitution map (expr_map.py, unless --no-expr): a removed reaction that S writes as an affine function of kept
ones, x_j = e_j . x_kept + c_j, is solved in phase "pre" by optimising that expression on the presolved model.
Only the rest (796 of 41,214 on Harvey) needs the full model.

Bound map (bound_map.py, only with --bound-map): reactions this run's bounds force to zero, found by sign
propagation over S and the coupling rows, get [0, 0] without an LP. Recomputed from the bounds every run.

Reuse (reuse.py, only with --reuse <run>): an earlier run on the SAME network (hash-checked, else the run stops)
gives single-point ranges and tighter pruning ends when the new bounds are nested in the old ones, and closes every
end an old vector sits on when that vector satisfies the new bounds. Every run writes network.json + record.npz.
With --reuse-below <run> (2026-11-11), a run on this network WITHOUT the reactions appended at its end, under the
same or tighter bounds, bounds every range from below: its vectors (appended reactions at 0) stay feasible and close
the ends they reach, and an end where its value equals the pruning end from --reuse is known without an LP. Harvey
with one biomarker demand open: harvey1 below, Harvey_bc (all 169 demands) above. test_resume.py step 14.

Reactions of interest (--rxns file-or-list): only those get ranges, plus whatever representatives they need.

Safety net: every LP, and every end closed by observation, is a line in idx_<phase>_w<k>.jsonl. Every
CHECKPOINT LPs a worker flushes and fsyncs its vector, dual and index files, in that order, so a crash loses
at most the last CHECKPOINT LPs per worker. --resume rebuilds the shared state from those lines, cuts the
vector and dual files back to the last complete record, and continues; ends that were claimed but never
finished are simply open again.
"""
import argparse, gc, glob, hashlib, json, multiprocessing as mp, os, re, time
import numpy as np
from common import *   # load(), build(), OUT, gp, GRB, time, sp
from structural_map import lp_map
from expr_map import expr_map
from bound_map import blocked
import reuse

D = os.environ.get("FVA_WARM_OUT", OUT + "/fva_warm")
TOL = 1e-9     # "on its bound" only within TOL (abs + rel): conservative, fewer skips
LP_TIME_LIMIT = float(os.environ.get("FVA_LP_LIMIT", 120))
CHECKPOINT = 10   # flush + fsync every CHECKPOINT LPs per worker
# An LP "fails" when the solver calls the (feasible) model infeasible or gives up on numerics. A time limit is not a
# failure: those LPs are slow, not wrong, and go to the retry pass.
FAILED = (GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.NUMERIC)

# D46 (2026-12-01): the solver-settings paper recommends reporting the solver, its version, every non-default parameter
# and the fallback step with each result; this is that record, written into every timing.jsonl line. Per LP, the
# fallback taken is the "retried" code in idx_<phase>_w*.jsonl; per worker, the start-solve steps are in its "w" line.
RETRIED_CODES = {"1": "NumericFocus=3, warm", "2": "NumericFocus=3 from the start basis",
                 "3": "dual simplex (Method=1) with ScaleFlag=0", "4": "barrier (Method=2) with crossover"}
def SOLVER_RECORD():
    return dict(solver="Gurobi", version=".".join(map(str, gp.gurobi.version())), gurobipy=gp.__version__,
                presolve_once=dict(DualReductions=0, note="Gurobi presolve of the full model, once, for the survivors and implied bounds"),
                start_solve=dict(Presolve=-1 if os.environ.get("FVA_COLD_PRESOLVE") else 0, Threads=8, TimeLimit=3600, OutputFlag=1,
                                 fallback=["NumericFocus=3 with Presolve=0", "barrier (Method=2)"]),
                lp=dict(Method=0, Presolve=0, Threads=1, TimeLimit=LP_TIME_LIMIT, OutputFlag=1, warm_start=True,
                        log="gurobi_<phase>_w<k>.log per worker, one ===== LP column <j> <max|min> ===== marker per LP"),
                lp_fallback_on=["INFEASIBLE", "INF_OR_UNBD", "NUMERIC", "TIME_LIMIT (barrier step only)"],
                retried_codes=RETRIED_CODES)


def load_problem():
    if os.environ.get("FVA_WARM_TEST"):            # tiny random network, only for testing the bookkeeping
        return test_problem()
    return load()


def test_problem(n=80, m=30, seed=7):
    rng = np.random.default_rng(seed)
    S = sp.random(m, n, density=0.06, random_state=seed, data_rvs=lambda k: rng.choice([-1.0, 1.0], k)).tocsc()
    # rows the maps must use, on six extra columns: a chain with ratios 2 and -1 (r80 = 2 r81, r81 = -r82) that keeps
    # a real range; a forced zero that propagates (r40 alone -> 0, then r40 + r41 -> r41 = 0); and three irreversible
    # reactions in one row (r83 + r84 + r85 = 0), which only the bounds block, so only --bound-map skips them
    S = sp.hstack([S, sp.csc_matrix((m, 6))])
    T = sp.coo_matrix(([1, -2, 1, 1, 1, 1, 1, 1, 1, 1], ([0, 0, 1, 1, 2, 3, 3, 4, 4, 4], [80, 81, 81, 82, 40, 40, 41, 83, 84, 85])),
                      shape=(5, n + 6))
    S = sp.vstack([S, T]).tocsc(); n += 6
    C = sp.random(6, n, density=0.1, random_state=seed + 1, data_rvs=lambda k: rng.choice([-2.0, 1.0], k)).tocsc()
    lb, ub = -10.0 * np.ones(n), 10.0 * np.ones(n)
    lb[:5] = ub[:5] = 0.0; lb[5:15] = 0.0           # some fixed, some irreversible; v = 0 is feasible
    lb[80] = 0.0                                    # r82 = -r80/2 in [-5, 0]: an asymmetric range tests the swap of ends
    lb[83:86] = 0.0
    # test variants for --reuse: reactions switched off (nested, like a knockout), one bound widened (not nested),
    # and a changed network (one extra coefficient)
    for name in filter(None, os.environ.get("FVA_WARM_TEST_ZERO", "").split(",")):
        lb[int(name[1:])] = ub[int(name[1:])] = 0.0
    for name in filter(None, os.environ.get("FVA_WARM_TEST_WIDEN", "").split(",")):
        ub[int(name[1:])] *= 2
    if os.environ.get("FVA_WARM_TEST_NET"):
        S = S.tolil(); S[0, 79] = S[0, 79] + 1.0; S = S.tocsc()
    rx = [f"r{i}" for i in range(n)]
    k = int(os.environ.get("FVA_WARM_TEST_DEMANDS", "0"))    # --reuse-below: up to 3 demands appended, -1 on rows 34, 32, 30
    if k:                                                    # (the rows where a demand changes the most ranges), [0, 10]
        S = sp.hstack([S, sp.csc_matrix((-np.ones(k), ([34, 32, 30][:k], np.arange(k))), shape=(S.shape[0], k))]).tocsc()
        C = sp.hstack([C, sp.csc_matrix((C.shape[0], k))]).tocsc()
        op = os.environ.get("FVA_WARM_TEST_DEMANDS_OPEN")
        dl, du = np.zeros(k), 10.0 * np.ones(k)
        if op is not None: du[[i for i in range(k) if str(i) not in op.split(",")]] = 0.0
        lb, ub = np.r_[lb, dl], np.r_[ub, du]; rx += [f"DM{i}" for i in range(k)]
    return S, C, "LLLGGG", lb, ub, rx


def view(raw, dtype):
    return np.frombuffer(raw, dtype=dtype)         # wrap INSIDE the worker: spawn copies numpy views


def at_bound(x, bound):
    return np.abs(x - bound) <= TOL * np.maximum(1.0, np.abs(bound))


def presolved(S, C, ds, lb, ub, rxns, logfile=None):
    """The full model and its Gurobi-presolved copy, plus survivors: original column index -> presolved Var.
    The Gurobi log is always on (Ines, 2026-12-03: "it should always be on"); it goes to logfile, else to the console."""
    lg = dict(OutputFlag=1, LogToConsole=0, LogFile=logfile) if logfile else dict(OutputFlag=1)
    g, v = build(S, C, ds, lb, ub, rxns, DualReductions=0, **lg)
    g.setObjective(0, GRB.MINIMIZE); g.update()
    pre = g.presolve(); pre.update()
    keep = {}
    for x in pre.getVars():
        m = re.fullmatch(r"v\[(\d+)\]", x.VarName)
        if m: keep[int(m.group(1))] = x
    return g, v, pre, keep


def wanted_mask(spec, rxns):
    """--rxns: a file (one abbreviation per line, # comments) or a comma-separated list. Unknown names stop the run."""
    names = [l.split("#")[0].strip() for l in open(spec)] if os.path.isfile(spec) else spec.split(",")
    names = [x.strip() for x in names if x.strip()]
    pos = {r: i for i, r in enumerate(rxns)}; missing = [x for x in names if x not in pos]
    if missing: raise SystemExit(f"--rxns: {len(missing)} names not in the model, e.g. {missing[:5]}")
    m = np.zeros(len(rxns), bool); m[[pos[x] for x in names]] = True
    return m


def durable(*files):
    for f in files:
        if f is not None:
            f.flush(); os.fsync(f.fileno())


def worker(k, phase, rd, targets, sidx_in, cols, E, c, lb, ub, plb, pub, raw_flags, raw_f, raw_status, lock, store_duals, limit):
    """cols: the original columns this phase works on. Phase "pre": x[cols] = E @ x_kept + c (kept columns are
    identity rows, removed ones their expr_map expression); the stored vector is x_kept. Phase "full": all columns.
    lb, ub: the model's bounds; plb, pub: the ends an LP is pruned against (tighter when --reuse knows old ranges)."""
    closed_max, closed_min, cl0, cl1 = (view(r, np.bool_) for r in raw_flags); claimed = (cl0, cl1)
    fmax, fmin = (view(r, np.float64) for r in raw_f)
    status = [view(r, np.int32) for r in raw_status]
    time.sleep(k * float(os.environ.get("FVA_STAGGER_S", 0)))   # huge models: building the model peaks well above a running worker
    tw = time.perf_counter()
    S, C, ds, lb0, ub0, rxns = load_problem()
    if phase == "pre":
        g, v, pre, keep = presolved(S, C, ds, lb0, ub0, rxns, logfile=f"{rd}/gurobi_{phase}_w{k}.log")
        sidx = np.array(sorted(keep)); assert np.array_equal(sidx, sidx_in), "presolve is not reproducible"
        model, var = pre, [keep[i] for i in sidx]
        del g, v; gc.collect()
        def objective(p):
            row = slice(E.indptr[p], E.indptr[p + 1])
            return gp.LinExpr(E.data[row].tolist(), [var[m] for m in E.indices[row]]) + float(c[p])
    else:
        model, v = build(S, C, ds, lb, ub, rxns)
        var = [v[i] for i in cols]
        objective = lambda p: var[p]
    del S, C, rxns; gc.collect()
    # record lengths, so --resume can cut a half-written record off the end of the vector and dual files
    hdr = dict(vec_len=len(var) if phase == "pre" else model.NumVars, dual_len=model.NumConstrs + model.NumVars)
    hp = f"{rd}/hdr_{phase}_w{k}.json"
    if os.path.exists(hp):
        assert json.load(open(hp)) == hdr, f"{hp} does not match this model"
    else:
        json.dump(hdr, open(hp, "w"))
    # Cold start once with the default concurrent method (barrier + crossover gives the basis in seconds; primal
    # simplex from the slack basis hit the 120 s limit on 2026-11-03). Every later solve is warm primal simplex.
    glog = f"{rd}/gurobi_{phase}_w{k}.log"   # the Gurobi log of this worker, every solve appended (always on, Ines 2026-12-03)
    model.Params.LogToConsole = 0; model.Params.LogFile = glog; model.Params.OutputFlag = 1
    model.Params.Presolve = 0; model.Params.Threads = 8; model.Params.TimeLimit = 3600   # mWBM_S5 full model: over 600 s
    t_build = time.perf_counter() - tw
    # Only worker 0 solves it cold; the others wait and start from its basis. 16 cold starts at once on a full large model
    # missed the old 600 s limit (DRR042488, ERR011169, 2026-11-05) and each costs minutes.
    model.setObjective(0, GRB.MINIMIZE); t = time.perf_counter(); start_steps = []   # D46: which start-solve steps ran
    bas, bad = f"{rd}/start_{phase}.bas", f"{rd}/start_{phase}.failed"
    if k > 0 or os.path.exists(bas):
        while not os.path.exists(bas) and not os.path.exists(bad): time.sleep(2)
        if os.path.exists(bas): model.read(bas); model.update(); model.Params.Method = 0; start_steps.append("primal simplex from worker 0's start basis")
        else: start_steps.append("Gurobi default, no start basis (worker 0 failed)")
        model.optimize(); model.Params.Method = -1
    else:
        # mWBM_S5 full model: with Presolve=0 this hit the 3600 s limit (2026-11-06); the same model presolved solves in about 44 s.
        # Presolve only changes how the basis is found; it is written for the full model and the later LPs stay at Presolve=0.
        if os.environ.get("FVA_COLD_PRESOLVE"): model.Params.Presolve = -1
        start_steps.append(f"Gurobi default method, Presolve={model.Params.Presolve}, Threads=8"); model.optimize()
        if model.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):   # concurrent wrongly reports infeasible on host-microbiome models
            print(f"[w{k}] start LP status {model.Status}, retrying with NumericFocus=3", flush=True)   # (ERR525696, 2026-11-05)
            # The retry goes without presolve: with FVA_COLD_PRESOLVE on, presolve + NumericFocus=3 still reported infeasible on ERR525696 and ERR525947 (2026-11-07).
            start_steps.append("NumericFocus=3, Presolve=0")
            model.Params.Presolve = 0; model.Params.NumericFocus = 3; model.reset(); model.optimize(); model.Params.NumericFocus = 0
        if model.Status in FAILED:   # last resort, as for the warm LPs below: barrier alone (FBIP_D0420, 2026-11-10)
            print(f"[w{k}] start LP status {model.Status}, retrying with barrier", flush=True)
            start_steps.append("barrier (Method=2)")
            model.Params.Method = 2; model.reset(); model.optimize(); model.Params.Method = -1
        if model.Status == 2:
            tmp = f"{rd}/start_{phase}.tmp.bas"; model.write(tmp); os.replace(tmp, bas)
        else:
            open(bad, "w").write(str(model.Status))
        model.Params.Presolve = 0
    t_cold = time.perf_counter() - t
    if model.Status != 2:
        print(f"[w{k}] start LP status {model.Status}", flush=True); return
    model.Params.Method = 0; model.Params.Threads = 1; model.Params.TimeLimit = LP_TIME_LIMIT
    l, u = plb[cols], pub[cols]; span = np.maximum(u - l, 1e-12); tg = targets[cols]
    store_vec = not os.environ.get("FVA_NO_VECTORS")
    vec = open(f"{rd}/vec_{phase}_w{k}.f32", "ab") if store_vec else None; idx = open(f"{rd}/idx_{phase}_w{k}.jsonl", "a")
    idx.write(json.dumps(dict(t="w", build_s=round(t_build, 1), cold_s=round(t_cold, 1), start_steps=start_steps, start_status=int(model.Status))) + "\n")   # worker setup cost
    dual = open(f"{rd}/dual_{phase}_w{k}.f32", "ab") if store_duals else None
    done, t0 = 0, time.perf_counter()
    getx = (lambda: np.array(model.X)) if phase == "full" else (lambda: np.array([a_.X for a_ in var]))
    tox = (lambda xs: xs) if phase == "full" else (lambda xs: E @ xs + c)   # stored vector -> values of cols
    xs = getx(); x = tox(xs)
    while limit is None or done < limit:
        with lock:
            cm0, cn0 = closed_max[cols], closed_min[cols]
            cm = cm0 | (at_bound(x, u) & tg); cn = cn0 | (at_bound(x, l) & tg)
            closed_max[cols], closed_min[cols] = cm, cn
            smax = np.where(tg & ~cm & ~claimed[0][cols], (u - x) / span, np.inf)
            smin = np.where(tg & ~cn & ~claimed[1][cols], (x - l) / span, np.inf)
            a, b = int(np.argmin(smax)), int(np.argmin(smin))
            stop = not np.isfinite(smax[a]) and not np.isfinite(smin[b])
            if not stop:
                if smax[a] <= smin[b]: p, sense, side = a, GRB.MAXIMIZE, 0
                else:                  p, sense, side = b, GRB.MINIMIZE, 1
                j = int(cols[p]); claimed[side][j] = True
        new_max, new_min = cols[cm & ~cm0], cols[cn & ~cn0]
        if len(new_max) or len(new_min):                # closures are facts too: log them so a resume keeps them
            idx.write(json.dumps(dict(t="c", max=new_max.tolist(), min=new_min.tolist())) + "\n")
        if stop:
            break
        model.setObjective(objective(p), sense)
        with open(glog, "a") as lf: lf.write(f"\n===== LP column {int(cols[p])} {'max' if sense == GRB.MAXIMIZE else 'min'} =====\n")
        t = time.perf_counter(); model.optimize(); retried = 0
        # Only the objective changed and the model is feasible, so "infeasible" here is always false: 6% of the LPs on
        # ERR525696 (2026-11-06). Retry warm with NumericFocus=3, then from the start basis.
        if model.Status in FAILED:
            model.Params.NumericFocus = 3; retried = 1; model.optimize()
            if model.Status in FAILED and os.path.exists(bas):
                retried = 2; model.reset(); model.read(bas); model.update(); model.optimize()
            if model.Status in FAILED:   # the rest (44 of 67 on ERR525696): no scaling, dual simplex
                retried = 3; model.reset(); model.Params.ScaleFlag = 0; model.Params.Method = 1; model.optimize()
                model.Params.ScaleFlag = -1; model.Params.Method = 0
            # A retry that runs out of time counts as failed here too: this LP already started as a false "infeasible", so
            # simplex is struggling with it, not merely slow. On D0420 (2026-11-10) 113 LPs went infeasible -> ... -> dual
            # unscaled -> time limit and never reached barrier; 73 stayed unsolved.
            if model.Status in FAILED or model.Status == GRB.TIME_LIMIT:   # Ines, 2026-11-10: "if simplex fails try to use default"
                # On FBIP_D0420 (coefficients 2e-6..2e5) primal and dual simplex both called the fixed-biomass LP infeasible,
                # with or without NumericFocus=3, while Gurobi's default solved it in 10 s with barrier's answer. On one
                # thread the default is not concurrent, so name barrier itself. Crossover stays on: the next LP
                # warm-starts from the basis it leaves.
                retried = 4; model.reset(); model.Params.Method = 2; model.optimize(); model.Params.Method = 0
            model.Params.NumericFocus = 0
        dt = time.perf_counter() - t
        status[side][j] = model.Status
        rec = dict(t="lp", j=j, side=side, st=int(model.Status), s=round(dt, 4), it=int(model.IterCount), v=0)
        if retried: rec["retried"] = retried
        if model.Status == 2:
            (fmax if side == 0 else fmin)[j] = model.ObjVal
            xs = getx(); x = tox(xs)
            if store_vec: vec.write(xs.astype(np.float32).tobytes())
            if dual is not None:
                dual.write(np.array(model.Pi).astype(np.float32).tobytes()); dual.write(np.array(model.RC).astype(np.float32).tobytes())
            rec.update(obj=model.ObjVal, v=1 if store_vec else 0)
        idx.write(json.dumps(rec) + "\n")               # index line last: it is what makes the record count
        done += 1
        if done % CHECKPOINT == 0:
            durable(vec, dual, idx)
        if done % 200 == 0:
            print(f"[w{k}/{phase}] {done} LPs, {(time.perf_counter()-t0)/done:.3f} s/LP", flush=True)
    durable(vec, dual, idx)
    if store_vec: vec.close()
    idx.close()
    if dual is not None: dual.close()
    print(f"[w{k}/{phase}] finished {done} LPs in {time.perf_counter()-t0:.0f}s", flush=True)


def restore(rd, phase, store_duals, f, st, closed, claimed):
    """Rebuild shared state from idx_<phase>_w*.jsonl; cut every file back to its last complete record."""
    n_lp = n_c = 0
    for ip in sorted(glob.glob(f"{rd}/idx_{phase}_w*.jsonl")):
        k = re.search(r"_w(\d+)\.jsonl$", ip).group(1)
        hdr = json.load(open(f"{rd}/hdr_{phase}_w{k}.json"))
        lines = []
        for ln in open(ip):
            try: lines.append(json.loads(ln))
            except json.JSONDecodeError: break          # a half-written last line
        files = [(f"{rd}/vec_{phase}_w{k}.f32", hdr["vec_len"])]
        if store_duals: files.append((f"{rd}/dual_{phase}_w{k}.f32", hdr["dual_len"]))
        on_disk = min(os.path.getsize(p) // (4 * L) if os.path.exists(p) else 0 for p, L in files)
        kept, nv = [], 0
        for r in lines:                                 # keep lines while their vectors are complete on disk
            if r["t"] == "lp" and r["v"]:
                if nv == on_disk: break
                nv += 1
            kept.append(r)
        for p, L in files:
            if os.path.exists(p): os.truncate(p, nv * 4 * L)
        if len(kept) < len(lines) or os.path.getsize(ip) != sum(len(json.dumps(r)) + 1 for r in kept):
            tmp = ip + ".tmp"
            with open(tmp, "w") as o: o.writelines(json.dumps(r) + "\n" for r in kept)
            os.replace(tmp, ip)
        for r in kept:
            if r["t"] == "c":
                closed[0][r["max"]] = True; closed[1][r["min"]] = True; n_c += 1
            elif r["t"] == "lp":
                if r["st"] != 2 and os.environ.get("FVA_RETRY_FAILED"): continue   # false "infeasible" or time limit: solve it again
                claimed[r["side"]][r["j"]] = True; st[r["side"]][r["j"]] = r["st"]
                if r["st"] == 2: f[r["side"]][r["j"]] = r["obj"]
                n_lp += 1
        print(f"resume {phase} w{k}: {len(kept)} of {len(lines)} lines kept, {nv} vectors", flush=True)
    return n_lp, n_c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name; output goes to <D>/<run>")
    ap.add_argument("--resume", action="store_true", help="continue the run of this name from its files")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="max LPs per worker per phase (for a timing sample)")
    ap.add_argument("--no-duals", action="store_true", help="do NOT store Pi and RC per LP (stored by default, 3x the disk)")
    ap.add_argument("--no-vectors", action="store_true", help="do NOT store the flux vectors; needs --no-duals; ranges and the LP index only")
    ap.add_argument("--retry-failed", action="store_true", help="with --resume: solve again the LPs an earlier run did not solve; FVA_LP_LIMIT raises their time limit")
    ap.add_argument("--no-map", action="store_true", help="do NOT derive tied / forced-zero reactions; one LP pair per reaction")
    ap.add_argument("--no-expr", action="store_true", help="do NOT solve removed reactions on the presolved model via expr_map")
    ap.add_argument("--bound-map", action="store_true", help="reactions this run's bounds force to zero get [0, 0] without an LP (bound_map.py)")
    ap.add_argument("--reuse", help="an earlier run (name under the output folder, or a path) to reuse where reuse.py's checks pass")
    ap.add_argument("--reuse-below", help="an earlier run on this network minus appended reactions, under the same or tighter "
                    "bounds (e.g. harvey1 for Harvey + demands): its vectors and ranges bound the new run from below (reuse.py)")
    ap.add_argument("--rxns", help="reactions of interest: a file with one abbreviation per line, or a comma-separated list")
    ap.add_argument("--inline", action="store_true", help="solve inside this process instead of starting worker processes; needs "
                    "--workers 1. For many small models in one long-lived process (ultrafastfva.fva_batch), where starting a "
                    "process costs more than the LPs")
    args = ap.parse_args(argv)
    if args.inline and args.workers != 1: raise SystemExit("--inline needs --workers 1")
    if args.retry_failed: os.environ["FVA_RETRY_FAILED"] = "1"
    if args.no_vectors:
        if not args.no_duals: raise SystemExit("--no-vectors needs --no-duals: a dual record is only kept with its vector")
        os.environ["FVA_NO_VECTORS"] = "1"
    rd = f"{D}/{args.run}"
    if glob.glob(rd + "/idx_*") and not args.resume:
        raise SystemExit(f"{rd} already holds a run: pass --resume to continue it, or choose another --run name")
    os.makedirs(rd, exist_ok=True)
    t_start, t0 = time.strftime("%Y-%m-%d %H:%M:%S"), time.perf_counter()
    S, C, ds, lb, ub, rxns = load_problem(); n = len(lb)
    phase_s = dict(load=round(time.perf_counter() - t0, 1))
    t1 = time.perf_counter()
    g, v, pre, keep = presolved(S, C, ds, lb, ub, rxns, logfile=f"{rd}/gurobi_presolve_once.log")
    phase_s["presolve"] = round(time.perf_counter() - t1, 2)
    sidx = np.array(sorted(keep))
    print(f"presolve {time.perf_counter()-t0:.2f}s: {g.NumConstrs} x {g.NumVars} -> {pre.NumConstrs} x {pre.NumVars}; "
          f"{len(sidx)} of {n} columns survive", flush=True)
    eff_lb, eff_ub = lb.copy(), ub.copy()                   # survivors take the presolved (implied, tighter) bounds
    for i in sidx: eff_lb[i], eff_ub[i] = keep[i].LB, keep[i].UB
    assert (eff_lb[sidx] >= lb[sidx] - 1e-9).all() and (eff_ub[sidx] <= ub[sidx] + 1e-9).all(), \
        "presolved bounds fall outside the original ones: survivors were rescaled, this script cannot be used"
    del g, v, pre, keep; gc.collect()
    targets = eff_lb < eff_ub                               # equal bounds: range is the bound, no LP
    surv = np.zeros(n, bool); surv[sidx] = True
    wanted = np.ones(n, bool) if args.rxns is None else wanted_mask(args.rxns, rxns)
    # removed reactions written as an affine function of kept ones are solved on the presolved model (expr_map.py)
    t1 = time.perf_counter()
    if args.no_expr:
        E, c, ok = sp.identity(n, format="csr"), np.zeros(n), surv.copy()
    else:
        E, c, ok = expr_map(S, surv, np.where(eff_lb == eff_ub, eff_lb, np.nan))
    in_pre = surv | ok
    phase_s["expr_map"] = round(time.perf_counter() - t1, 1)
    if args.no_map:
        rep, a, passes = np.arange(n), np.ones(n), 0
    else:                                                   # solve a fixed member if any (no LP), else a cheap one
        rep, a, passes = lp_map(S, 4 * ~targets + 2 * surv + in_pre)
        bad = (rep < 0) & ((eff_lb > 0) | (eff_ub < 0))
        assert not bad.any(), f"S forces {bad.sum()} reactions to 0 but their bounds exclude 0, e.g. {rxns[np.flatnonzero(bad)[0]]}"
    Z = blocked(S, C, ds, eff_lb, eff_ub) if args.bound_map else np.zeros(n, bool)   # forced to 0 by these bounds
    zr = rep[Z & (rep >= 0)]; Z[zr] = True                  # x_j = a x_rep with a != 0: a blocked member blocks its rep
    derived = targets & wanted & (rep != np.arange(n))      # range follows from rep's range: no LP
    need = targets & wanted & ~derived
    r_ = rep[derived]; need[r_[r_ >= 0]] |= targets[r_[r_ >= 0]]   # a wanted reaction's representative gets the LP
    const = need & ~surv & ok & (np.diff(E.indptr) == 0)   # expression with no kept term: a constant, no LP
    lp_targets = need & ~const & ~Z
    phase_s["map"] = round(time.perf_counter() - t1, 1)
    mapinfo = dict(blocked_by_bounds=int((need & Z).sum()) if args.bound_map else None, passes=passes, wanted=int((targets & wanted).sum()), forced_zero=int((derived & (rep < 0)).sum()),
                   tied=int((derived & (rep >= 0)).sum()), constant=int(const.sum()), lp_reactions=int(lp_targets.sum()),
                   lp_on_presolved=int((lp_targets & in_pre).sum()), lp_on_full=int((lp_targets & ~in_pre).sum()),
                   removed_expressed=int((ok & ~surv & targets).sum()), removed=int((~surv & targets).sum()))
    print(f"maps {phase_s['map']}s: {mapinfo}", flush=True)
    net = reuse.network_hash(S, C, ds, rxns)
    if not os.path.exists(rd + "/network.json"):            # what a later --reuse needs to decide whether this run applies
        reuse.write_record(rd, net, lb, ub, sidx, model=os.environ.get("FVA_MODEL", "default (common.load)"))
    pl, pu = eff_lb.copy(), eff_ub.copy()                   # ends LPs are pruned against
    reuseinfo, old_point = None, np.zeros(n, bool)
    if args.reuse:
        t1 = time.perf_counter()
        old_rd = args.reuse if os.path.isdir(args.reuse) else f"{D}/{args.reuse}"
        info = reuse.check(old_rd, net, S, lb, ub)
        if info["ranges"]:                                  # nested bounds: new range lies inside the old one
            fo, fx = info["fmin"], info["fmax"]; good = np.isfinite(fo) & np.isfinite(fx)
            old_point = lp_targets & good & (fx - fo <= 1e-9 * (1 + np.abs(fo)))
            out = old_point & ((fo < eff_lb - 1e-6 * (1 + np.abs(eff_lb))) | (fx > eff_ub + 1e-6 * (1 + np.abs(eff_ub))))
            assert not out.any(), f"--reuse: {out.sum()} old single-point ranges lie outside the new bounds: new model infeasible"
            pl[good] = np.maximum(pl[good], fo[good]); pu[good] = np.minimum(pu[good], fx[good])
            pl = np.minimum(pl, pu)
            lp_targets = lp_targets & ~old_point
        reuseinfo = {k: v for k, v in info.items() if not k.startswith("_") and k not in ("fmin", "fmax")}
        reuseinfo.update(single_point_ranges=int(old_point.sum()), seconds_checks=round(time.perf_counter() - t1, 1))
        print(f"reuse checks: {reuseinfo}", flush=True)
    info_b = None
    if args.reuse_below:
        t1 = time.perf_counter()
        info_b = reuse.check_below(args.reuse_below if os.path.isdir(args.reuse_below) else f"{D}/{args.reuse_below}",
                                   S, C, ds, rxns, lb, ub)
        if reuseinfo is None: reuseinfo = {}
        reuseinfo["below"] = {k: v for k, v in info_b.items() if not k.startswith("_") and k not in ("fmin", "fmax")}
        reuseinfo["below"]["seconds_checks"] = round(time.perf_counter() - t1, 1)
        print(f"reuse below: {reuseinfo['below']}", flush=True)
    # the run is only resumable on the same model, bounds, presolve, maps and reaction list: check before touching anything
    run = dict(n=n, survivors=hashlib.sha256(sidx.tobytes()).hexdigest(),
               bounds=hashlib.sha256(eff_lb.tobytes() + eff_ub.tobytes()).hexdigest(), duals=not args.no_duals, vectors=not args.no_vectors,
               map=None if args.no_map else hashlib.sha256(rep.tobytes() + a.tobytes()).hexdigest(),
               expr=not args.no_expr, bound_map=args.bound_map, reuse=args.reuse, wanted=hashlib.sha256(wanted.tobytes()).hexdigest(),
               reuse_below=args.reuse_below)
    rp = rd + "/run.json"
    if os.path.exists(rp):
        old = json.load(open(rp))                           # runs before the maps: resume with --no-map --no-expr
        old.setdefault("vectors", True); old.setdefault("map", None); old.setdefault("expr", False); old.setdefault("bound_map", False); old.setdefault("reuse", None); old.setdefault("wanted", run["wanted"] if args.rxns is None else None); old.setdefault("reuse_below", None)
        assert old == run, f"{rp} was written for a different model, bounds, duals, map or reaction list: {old} vs {run}"
    else:
        json.dump(run, open(rp, "w"), indent=1)
    raw_f = [mp.RawArray("d", n) for _ in range(2)]
    fmax_a, fmin_a = (view(r, np.float64) for r in raw_f); fmax_a[:] = np.nan; fmin_a[:] = np.nan
    fixed = eff_lb == eff_ub; fmax_a[fixed] = eff_lb[fixed]; fmin_a[fixed] = eff_lb[fixed]
    fmax_a[const] = c[const]; fmin_a[const] = c[const]
    fmax_a[Z & targets] = 0.0; fmin_a[Z & targets] = 0.0   # also the reps of tied reactions: derivation then gives 0
    if args.reuse and info["ranges"]:
        fmax_a[old_point] = info["fmax"][old_point]; fmin_a[old_point] = info["fmin"][old_point]
    raw_flags = [mp.RawArray("b", n) for _ in range(4)]      # closed_max, closed_min, claimed_max, claimed_min
    cmax, cmin, clmax, clmin = (view(r, np.bool_) for r in raw_flags)
    raw_status = [mp.RawArray("i", n) for _ in range(2)]
    st = [view(r, np.int32) for r in raw_status]
    lock = mp.Lock()
    if args.reuse:                                          # ends an old, still feasible vector already sits on
        t1 = time.perf_counter()
        sm, sn, cnt = reuse.seed(info, lb, ub, pl, pu, lp_targets, lp_targets)
        cmax |= sm; cmin |= sn
        reuseinfo.update(cnt, seconds_vectors=round(time.perf_counter() - t1, 1))
        print(f"reuse vectors: {cnt}", flush=True)
    if info_b is not None:                                  # from below: old range inside the new one, old vectors still feasible
        t1 = time.perf_counter()
        near = lambda x, b: np.isfinite(x) & (np.abs(x - b) <= reuse.TOL * (1 + np.abs(b)))
        bmax, bmin = info_b["fmax"], info_b["fmin"]
        over = lp_targets & ((bmax > pu + reuse.TOL * (1 + np.abs(pu))) | (bmin < pl - reuse.TOL * (1 + np.abs(pl))))
        sx, sn_ = lp_targets & near(bmax, pu), lp_targets & near(bmin, pl)   # inner end = outer end: the value is known
        cmax |= sx; cmin |= sn_
        sm, sn, cnt_b = reuse.seed(info_b, lb, ub, pl, pu, lp_targets, lp_targets)
        cmax |= sm; cmin |= sn
        reuseinfo["below"].update(cnt_b, ends_equal_max=int(sx.sum()), ends_equal_min=int(sn_.sum()),
                                  inner_beyond_outer=int(over.sum()), seconds_vectors=round(time.perf_counter() - t1, 1))
        if over.any():
            print(f"WARNING: {int(over.sum())} ranges from below reach beyond the pruning ends (more than the solver tolerance)", flush=True)
        print(f"reuse below, closed: {reuseinfo['below']}", flush=True)
    cols_pre = np.flatnonzero(in_pre)
    pre_args = (cols_pre, E[cols_pre][:, sidx].tocsr(), c[cols_pre])   # x[cols_pre] = E_pre @ x_kept + c_pre
    for phase, tg in (("pre", lp_targets & in_pre), ("full", lp_targets & ~in_pre)):
        if args.resume:
            n_lp, n_c = restore(rd, phase, not args.no_duals, (fmax_a, fmin_a), st, (cmax, cmin), (clmax, clmin))
            print(f"resume {phase}: {n_lp} LPs and {n_c} closure records restored", flush=True)
        left = int((tg & ~cmax & ~clmax).sum() + (tg & ~cmin & ~clmin).sum())
        print(f"phase {phase}: {int(tg.sum())} columns, {2*int(tg.sum())} directions, {left} open, "
              f"{args.workers} workers", flush=True)
        if left == 0:
            continue
        t1 = time.perf_counter()
        wargs = lambda k: (k, phase, rd, tg, sidx, *(pre_args if phase == "pre" else (np.arange(n), None, None)),
                           eff_lb, eff_ub, pl, pu, raw_flags, raw_f, raw_status, lock, not args.no_duals, args.limit)
        if args.inline:                                     # same worker, same files, in this process (batch mode)
            worker(*wargs(0))
        else:
            ps = [mp.Process(target=worker, args=wargs(k))
                  for k in range(min(args.workers, int(os.environ.get("FVA_FULL_WORKERS", args.workers))) if phase == "full" else args.workers)]
            [p.start() for p in ps]; [p.join() for p in ps]
        phase_s[phase] = round(time.perf_counter() - t1, 1)
        print(f"phase {phase} done in {phase_s[phase]:.0f}s", flush=True)
    # ends closed by observation take their own bound; they were never solved
    m = np.isnan(fmax_a) & cmax; fmax_a[m] = pu[m]
    m = np.isnan(fmin_a) & cmin; fmin_a[m] = pl[m]
    # derived reactions: x_j = a x_rep, so the range is a * [fmin_rep, fmax_rep], ends swapped for a < 0; forced 0 -> [0, 0]
    d = np.flatnonzero(derived); r = np.maximum(rep[d], 0)
    lo, hi = a[d] * fmin_a[r], a[d] * fmax_a[r]
    zero = rep[d] < 0; lo[zero] = hi[zero] = 0.0
    fmin_a[d], fmax_a[d] = np.minimum(lo, hi), np.maximum(lo, hi)   # NaN stays NaN: rep unresolved -> j unresolved
    tol = 1e-6 * (1 + np.maximum(np.abs(eff_lb[d]), np.abs(eff_ub[d])))
    mapinfo["outside_own_bounds"] = int(((fmin_a[d] < eff_lb[d] - tol) | (fmax_a[d] > eff_ub[d] + tol)).sum())
    if mapinfo["outside_own_bounds"]:
        print(f"WARNING: {mapinfo['outside_own_bounds']} derived ranges fall outside their own bounds", flush=True)
    asked = (targets & wanted) | lp_targets
    left = int(np.isnan(fmax_a[asked]).sum() + np.isnan(fmin_a[asked]).sum())
    failed = int(((st[0] != 0) & (st[0] != 2)).sum() + ((st[1] != 0) & (st[1] != 2)).sum())
    np.savez_compressed(rd + "/fva_ranges.npz", blocked_by_bounds=Z, fmin=fmin_a, fmax=fmax_a, rxns=np.array(rxns), survivors=sidx,
                        status_max=st[0], status_min=st[1], derived_from=np.where(derived, rep, np.arange(n)),
                        derived_ratio=np.where(derived, a, 1.0), on_presolved=in_pre, wanted=wanted)
    print(f"done in {time.perf_counter()-t0:.0f}s; unresolved ends: {left} (failed LPs: {failed}; the rest --limit)",
          flush=True)
    timing(rd, args, t_start, time.perf_counter() - t0, phase_s, lp_targets, in_pre, cmax & ~clmax, cmin & ~clmin, left,
           failed, mapinfo, reuseinfo)


def timing(rd, args, t_start, wall, phase_s, targets, in_pre, cmax, cmin, left, failed, mapinfo, reuseinfo):   # cmax/cmin: closed, never solved
    """Append this invocation's timing to timing.jsonl; per-LP statistics cover the whole run, resumes included."""
    rec = dict(start=t_start, end=time.strftime("%Y-%m-%d %H:%M:%S"), wall_s=round(wall, 1), workers=args.workers,
               resume=args.resume, limit=args.limit, duals=not args.no_duals, vectors=not args.no_vectors, phase_wall_s=phase_s,
               unresolved=left, failed=failed, maps=mapinfo, no_map=args.no_map, no_expr=args.no_expr,
               bound_map=args.bound_map, rxns=args.rxns, reuse=reuseinfo, solver=SOLVER_RECORD())
    for phase, tg in (("pre", targets & in_pre), ("full", targets & ~in_pre)):
        s, it, setup = [], [], []
        for ip in glob.glob(f"{rd}/idx_{phase}_w*.jsonl"):
            for ln in open(ip):
                r = json.loads(ln)
                if r["t"] == "lp": s.append(r["s"]); it.append(r["it"])
                elif r["t"] == "w": setup.append([r["build_s"], r["cold_s"]])
        s, it = np.array(s), np.array(it)
        rec[phase] = dict(directions=2 * int(tg.sum()), lps=len(s), worker_build_and_cold_start_s=setup,
                          closed_without_lp=int((tg & cmax).sum() + (tg & cmin).sum()),
                          lp_s_total=round(float(s.sum()), 4),
                          **({} if not len(s) else dict(
                              lp_s_median=float(np.median(s)), lp_s_p95=float(np.percentile(s, 95)),
                              lp_s_max=float(s.max()), it_median=float(np.median(it)), it_max=int(it.max()))))
    with open(rd + "/timing.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1), flush=True)


if __name__ == "__main__":
    main()
