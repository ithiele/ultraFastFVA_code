"""ultraFastFVA: Python wrapper (functions + command line) around fva_warm.py, hm_counts.py and estimate_time.py.

1. What is this for? One entry point for each thing the method does, so a user (or the MATLAB wrapper, ultraFastFVA.m)
   never has to know about environment variables, run folders, retry passes or the model file format:
     fva(model, out_dir, ...)       full FVA (or FVA on a reaction subset): first pass, retry pass, ranges back
     estimate(model, out_dir, ...)  map counts + a 20-reaction timing sample -> estimated wall time, before a full run
     load_cobra(path)               COBRA Toolbox .mat -> cobra.Model with its coupling constraints
     load_result(run_dir)           ranges solver status and provenance of a finished (or partial) run
     write_model(model, path)       any supported model -> the file fva_warm.py reads
     fva_batch(models, out_dir)     FVA of MANY SMALL models (e.g. 250,000 microbe reconstructions): a few long-lived
                                    processes, each solving one model after the other inside itself
   The same functions run from the shell: `python ultrafastfva.py fva|estimate|load ...` (see main()).
2. Why this way? The wrapper calls fva_warm.py as a subprocess instead of importing it. fva_warm.py starts its own worker
   processes and reads its settings from the environment at import time; a subprocess gives each run a clean
   environment and keeps a crash in a worker from taking the caller (Python session or MATLAB) down with it. It also
   leaves the code that produced every timing in the paper untouched. The procedure is the one used for Figure 1 and
   Table 2: presolve once, maps, bound map, first pass at 120 s per LP, then one retry pass at 300 s for the LPs that
   failed or hit the limit, with the barrier fallback inside fva_warm.py; a run that exits non-zero is resumed up to
   twice, as fva_watch.sh does. MATLAB calls the command line (system()) rather than MATLAB's pyenv, because pyenv runs
   Python inside the MATLAB process, where multiprocessing workers are unreliable.
   Batch mode (fva_batch, 2026-12-04) is the exception to "always a subprocess". For a microbe reconstruction of about
   1,000 reactions the LPs take about 0.13 s, while starting the Python processes of one fva() call takes about 1.6 s
   (measured on VMH reconstruction 8565), so the start-up hid the whole gain. fva_batch starts `jobs` processes once;
   each imports fva_warm.py once and calls its main() with --inline for one model after the other, with one worker
   and no worker process. The run folder of a model is the one fva() writes (same files, same Gurobi logs, same
   resume), so load_result() reads it. What batch mode gives up is the isolation: a crash of a process loses the
   model it was solving (recorded as "crashed", the process is replaced, the batch goes on). Use fva() for large
   models; batch mode never uses more than one worker per model.
3. What does it depend on? numpy, scipy, gurobipy (already needed by fva_warm.py). COBRApy only if a cobra.Model is
   passed; it is imported lazily, so it is not a requirement. No new library. COBRApy 0.32.1 was tested in its own
   environment with the same gurobipy, numpy and scipy.
4. What are we assuming, and what could go wrong?
   - The FVA is over the whole feasible set {S v = 0, C v <=/>= 0, lb <= v <= ub}. There is no "fraction of optimum"
     option as in fastFVA: fva_warm.py needs b = 0, d = 0 and csense all 'E'. To fix growth, set the bounds of the
     biomass reaction(s), as was done for the microbiome models (both biomass reactions [1, 1]). A model with a
     non-zero b or d, or an inequality csense, is refused, not silently changed.
   - COBRApy models carry no coupling matrix, and cobra.io.load_matlab_model DROPS C, d and dsense without a warning
     (checked 2026-11-11 with COBRApy 0.32.1 on microbiota_model_diet_CSM5MCY2: 15,329 metabolite rows, no coupling
     rows). The wrapper cannot see what was never loaded. For a coupled COBRA Toolbox model pass the .mat path itself,
     or load it with load_cobra(path), which adds the coupling rows back (2026-11-13). A cobra.Model that reaches the
     wrapper with no coupling at all raises UncoupledModelWarning (a warning, not an error: uncoupled models such as
     e_coli_core are valid input; Ines, 2026-11-13: "the FVA works also for other metabolic models ... but we somehow
     need to warn"). Extra optlang constraints on a cobra.Model ARE read as coupling rows when they are
     linear in net fluxes with right-hand side 0 (<= 0 -> 'L', >= 0 -> 'G', = 0 -> both); any other extra constraint
     is refused rather than dropped.
   - Vectors and duals are stored by default (fva_warm.py's default, and the rule that every solver result is kept).
     They are large: about 4 bytes x reactions per LP each. Pass store_vectors=False for big models (mWBM_S5's vectors
     alone would be about 1 TB). Without vectors a later run cannot reuse vector closures, only ranges.
   - An unresolved range end is NaN in the result, never a bound or 0. The status arrays say why (Gurobi codes).
   - Infeasibility is never taken from one solver status (feasibility(), `ultrafastfva.py check`). One FBA is tried
     with seven settings: default with presolve, then without presolve default, primal, dual, barrier, dual with
     NumericFocus 3 unscaled, barrier with NumericFocus 3. A returned point is checked against the original S, C and
     bounds (tolerance 1e-6); infeasible only if no point passes and every setting failed. On X42220562 (2026-11-11)
     six said infeasible and the last said optimal with violations up to 6.3e-5, so it is reported infeasible with
     that near miss. estimate() returns feasible=False with the checks instead of an estimate; fva() raises
     ModelInfeasible. The check without presolve takes about 1 min per setting on a 56k-reaction model.
   - The estimate times only LPs on the presolved model; full-model LPs, cold starts and retries are not in it.
   - Batch mode: a model is identified by its file name without the extension, so two files of the same name in one
     batch are refused. A finished model (ok, or infeasible) is skipped when the batch is started again; to solve it
     again, delete its folder. Vectors and duals are stored by default, as in fva(): for 250,000 microbes and about
     4 MB per model this is about 1 TB, so pass store_vectors=False (--no-vectors) when the disk cannot hold them.
     The processes are not recycled, so a memory leak in the solver library would grow over a long batch (not seen).
     Each process holds one Gurobi environment; the licence must allow `jobs` of them at once on this machine.
     The batch processes are started with 'spawn' and import the calling script again, so fva_batch must be called
     from a script file under `if __name__ == "__main__":` (or from the command line). When the processes cannot
     start, fva_batch stops with this explanation after jobs + 3 failed starts instead of replacing them for ever.
5. How would we know it's working? test_ultrafastfva.py runs fva() on a small model and compares every range with a
   plain two-LPs-per-reaction FVA; it also checks the .mat round trip, the refusal of b != 0, and the command line.
   `ultrafastfva.py check` was run on X42220562 (infeasible, near miss 6.3e-5) and CSM5MCY2 (feasible, verified);
   estimate() on X42220562 returns feasible=False; output in ultrafastfva_wrapper_test_2026-11-10/check_*.json.
   test_ultrafastfva_cobrapy.py does the same for cobra.Model input: e_coli_core against COBRApy's own FVA, and
   CSM5MCY2 loaded through COBRApy with its coupling added back as optlang constraints.
   test_batch.py runs fva_batch() on generated models (one infeasible, one unreadable file) and checks every range
   against fva() on the same model and against a plain FVA, the skip on a second start, and the command line.
"""
import argparse, contextlib, gc, glob, json, multiprocessing as mp, os, queue, subprocess, sys, time, warnings
import numpy as np, scipy.io as sio, scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
STATUS = {0: "not solved by an LP (derived, closed by an earlier vector, or fixed)", 2: "optimal", 3: "infeasible",
          4: "infeasible or unbounded", 9: "time limit", 12: "numeric trouble"}


# ---------------------------------------------------------------- model input
def _cellstr(x):
    return [str(np.atleast_1d(r).ravel()[0]) if not isinstance(r, str) else r for r in np.atleast_1d(x).ravel()]


def _from_struct(m):
    """A COBRA Toolbox model struct as loaded by scipy (struct_as_record=False, squeeze_me=True)."""
    f = set(m._fieldnames)
    S = sp.csc_matrix(m.S, dtype=float); n = S.shape[1]
    C = sp.csc_matrix(m.C, dtype=float) if "C" in f and np.size(m.C) else sp.csc_matrix((0, n))
    ds = "".join(np.atleast_1d(m.dsense).astype(str)) if "dsense" in f and C.shape[0] else ""
    return dict(S=S, C=C, dsense=ds, lb=np.asarray(m.lb, float).ravel(), ub=np.asarray(m.ub, float).ravel(),
                rxns=_cellstr(m.rxns), b=np.asarray(m.b, float).ravel() if "b" in f else None,
                d=np.asarray(m.d, float).ravel() if "d" in f and C.shape[0] else None,
                csense="".join(np.atleast_1d(m.csense).astype(str)) if "csense" in f and np.size(m.csense) else None)


def _cobrapy_coupling(model, extra):
    """Extra optlang constraints of a cobra.Model -> coupling rows C, dsense. Each must be linear in net fluxes
    (forward and reverse variable with opposite coefficients) with right-hand side 0; an equality becomes an L and a
    G row. Anything else is refused, never dropped."""
    col = {}
    for j, r in enumerate(model.reactions):
        col[r.forward_variable.name] = (j, 1.0); col[r.reverse_variable.name] = (j, -1.0)
    rows, cols, vals, ds = [], [], [], ""
    for c in extra:
        lo, up = c.lb, c.ub
        if (lo is not None and lo != 0) or (up is not None and up != 0) or (lo is None and up is None):
            raise ValueError(f"cobra constraint {c.name}: bounds ({lo}, {up}); only C v <= 0, C v >= 0 or C v = 0 are supported")
        if not c.is_Linear:
            raise ValueError(f"cobra constraint {c.name} is not linear")
        coef = c.get_linear_coefficients(c.variables)
        net = {}
        for var, a in coef.items():
            if var.name not in col:
                raise ValueError(f"cobra constraint {c.name} uses variable {var.name}, which is not a reaction flux")
            j, s = col[var.name]; net.setdefault(j, []).append(float(a) * s)
        for j, a in net.items():
            if len(a) != 2 or abs(a[0] - a[1]) > 1e-12 * max(1, abs(a[0])):
                raise ValueError(f"cobra constraint {c.name}: reaction {model.reactions[j].id} enters with forward and "
                                 "reverse coefficients that are not opposite, so it is not a constraint on the net flux")
        senses = ("L",) if lo is None else ("G",) if up is None else ("L", "G")
        for s in senses:
            i = len(ds); ds += s
            for j, a in net.items():
                if a[0] != 0: rows.append(i); cols.append(j); vals.append(a[0])
    return sp.csc_matrix((vals, (rows, cols)), shape=(len(ds), len(model.reactions))), ds


def _from_cobrapy(model):
    from cobra.util.array import create_stoichiometric_matrix   # optional dependency, only for cobra.Model input
    mets = {m.id for m in model.metabolites}
    C, ds = _cobrapy_coupling(model, [c for c in model.constraints if c.name not in mets])
    b = np.array([m._bound for m in model.metabolites], float)
    return dict(S=sp.csc_matrix(create_stoichiometric_matrix(model, array_type="lil"), dtype=float),
                C=C, dsense=ds,
                lb=np.array([r.lower_bound for r in model.reactions], float),
                ub=np.array([r.upper_bound for r in model.reactions], float),
                rxns=[r.id for r in model.reactions], b=b, d=None, csense=None)


class UncoupledModelWarning(UserWarning):
    """A cobra.Model reached the wrapper with no coupling constraints (see UNCOUPLED_WARNING)."""


UNCOUPLED_WARNING = (
    "This cobra.Model has no coupling constraints. If it was loaded from a COBRA Toolbox .mat file with "
    "cobra.io.load_matlab_model, COBRApy dropped the model's coupling constraints (C, d, dsense) without a warning, "
    "and the flux ranges are those of the UNCOUPLED model. Load it with ultrafastfva.load_cobra(path), or pass the "
    ".mat path itself. If the model genuinely has no coupling constraints, ignore this warning.")


def load_cobra(path):
    """A COBRA Toolbox .mat -> cobra.Model WITH its coupling constraints (Ines, 2026-11-13).

    cobra.io.load_matlab_model reads S, b, c, lb, ub and the id lists, and ignores C, d and dsense (COBRApy 0.32.1).
    Each coupling row is added back as an optlang constraint on net fluxes (forward - reverse variable), with ub 0 for
    a 'L' row and lb 0 for a 'G' row, so the model the user then holds is the coupled one, and read_model() reads it
    back as the same C and dsense. The arrays come from read_model(path), so a non-zero d is refused as for any .mat."""
    import cobra
    mat = read_model(path)
    cm = cobra.io.load_matlab_model(os.fspath(path))
    if [r.id for r in cm.reactions] != mat["rxns"]:
        raise ValueError(f"{path}: COBRApy loaded the reactions in another order than the file holds; coupling rows "
                         "cannot be placed by position")
    C = mat["C"].tocsr(); rx = cm.reactions; cons = []
    for i in range(C.shape[0]):
        kw = dict(ub=0) if mat["dsense"][i] == "L" else dict(lb=0)
        cons.append(cm.problem.Constraint(cobra.util.solver.Zero, name=f"coupling_{i}", **kw))
    cm.add_cons_vars(cons); cm.solver.update()
    for i, c in enumerate(cons):
        lo, hi = C.indptr[i], C.indptr[i + 1]
        coef = {}
        for j, a in zip(C.indices[lo:hi], C.data[lo:hi]):
            coef[rx[j].forward_variable] = a; coef[rx[j].reverse_variable] = -a
        c.set_linear_coefficients(coef)
    return cm


def read_model(model):
    """A .mat path (COBRA Toolbox struct, any variable name), a cobra.Model, or a dict -> arrays, checked."""
    if isinstance(model, (str, os.PathLike)):
        raw = sio.loadmat(os.fspath(model), squeeze_me=True, struct_as_record=False)
        structs = [v for k, v in raw.items() if not k.startswith("__") and hasattr(v, "_fieldnames")]
        if len(structs) != 1:
            raise ValueError(f"{model}: expected one model struct in the file, found {len(structs)}")
        m = _from_struct(structs[0])
    elif isinstance(model, dict):
        m = dict(model); n = len(m["lb"])
        m["S"] = sp.csc_matrix(m["S"], dtype=float)
        m["C"] = sp.csc_matrix(m["C"], dtype=float) if m.get("C") is not None else sp.csc_matrix((0, n))
        m.setdefault("dsense", ""); m.setdefault("b", None); m.setdefault("d", None); m.setdefault("csense", None)
        m["lb"], m["ub"] = np.asarray(m["lb"], float).ravel(), np.asarray(m["ub"], float).ravel(); m["rxns"] = list(m["rxns"])
    elif hasattr(model, "reactions") and hasattr(model, "metabolites"):
        m = _from_cobrapy(model)
        if m["C"].shape[0] == 0:
            warnings.warn(UNCOUPLED_WARNING, UncoupledModelWarning, stacklevel=3)
    else:
        raise TypeError("model must be a .mat path, a cobra.Model, or a dict with S, lb, ub, rxns (and C, dsense)")
    n = m["S"].shape[1]
    if not (len(m["lb"]) == len(m["ub"]) == len(m["rxns"]) == n and m["C"].shape[1] == n):
        raise ValueError("S, C, lb, ub and rxns disagree on the number of reactions")
    if len(m["dsense"]) != m["C"].shape[0] or set(m["dsense"]) - set("LG"):
        raise ValueError("dsense needs one 'L' or 'G' per coupling row ('E' rows are not supported)")
    if m["b"] is not None and np.any(m["b"] != 0):
        raise ValueError("b is not zero: ultraFastFVA solves S v = 0 only")
    if m["d"] is not None and np.any(m["d"] != 0):
        raise ValueError("d is not zero: ultraFastFVA needs coupling constraints of the form C v <= 0 or C v >= 0")
    if m["csense"] and set(m["csense"]) != {"E"}:
        raise ValueError("csense holds inequalities: ultraFastFVA solves S v = 0 only")
    if np.any(m["lb"] > m["ub"]):
        raise ValueError(f"{int(np.sum(m['lb'] > m['ub']))} reactions have lb > ub")
    m["duplicate_ids"] = sorted({r for r in m["rxns"] if m["rxns"].count(r) > 1}) if len(set(m["rxns"])) != n else []
    # Repeated ids are allowed (Harvey reuses 726): every result is by position. Only asking for such a reaction BY NAME
    # is refused (fva(rxns=...), rxnNameList), because the name does not say which of the reactions is meant.
    return m


def write_model(model, path):
    """Write any supported model as the file fva_warm.py reads (a 'male' struct: S, C, dsense, lb, ub, rxns)."""
    m = read_model(model)
    sio.savemat(path, {"male": {"S": m["S"], "C": m["C"], "dsense": m["dsense"], "lb": m["lb"], "ub": m["ub"],
                                "rxns": np.array(m["rxns"], dtype=object).reshape(-1, 1)}}, do_compression=True)
    return path


# ---------------------------------------------------------------- running
def _env(model_file, out_dir, lp_limit, stagger_s, extra=None):
    e = dict(os.environ, FVA_MODEL=model_file, FVA_WARM_OUT=out_dir, FVA_LP_LIMIT=str(lp_limit),
             FVA_COLD_PRESOLVE="1", FVA_STAGGER_S=str(stagger_s))
    e.update(extra or {})
    return e


def _run(args, env, log, verbose):
    with open(log, "a") as f:
        f.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(args)}\n"); f.flush()
        p = subprocess.Popen(args, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            f.write(line); f.flush()
            if verbose: print(line, end="", flush=True)
        return p.wait()


def _last_timing(rd):
    with open(os.path.join(rd, "timing.jsonl")) as f:
        return json.loads(f.read().strip().splitlines()[-1])


def fva(model, out_dir, run="fva", workers=None, rxns=None, lp_time_limit=120, retry_time_limit=300,
        store_vectors=True, store_duals=True, bound_map=True, reuse=None, reuse_below=None, resume=False, python=None,
        stagger_s=None, verbose=True):
    """Flux variability analysis with ultraFastFVA. Returns load_result() of the finished run.

    model        .mat path (COBRA Toolbox struct), cobra.Model, or dict with S, lb, ub, rxns [, C, dsense]
    out_dir      results go to <out_dir>/<run>; the model file to <out_dir>/<run>_model.mat
    workers      parallel worker processes (default: CPU count minus 4, at least 1)
    rxns         only these reactions (list of ids); default all
    lp_time_limit, retry_time_limit
                 seconds per LP in the first pass and in the one retry pass (0 = no retry pass)
    store_vectors, store_duals
                 keep the flux vector, and Pi/RC, of every LP (duals need vectors)
    bound_map    reactions the bounds force to zero get [0, 0] without an LP
    reuse        an earlier run (folder) on the same network, for its single-point ranges and closing vectors
    reuse_below  an earlier run on this network WITHOUT the reactions appended at the end, under the same or tighter
                 bounds (e.g. Harvey without the demands): its ranges lie inside the new ones and its vectors stay
                 feasible. With reuse (a run with all of them open), an end where both agree needs no LP.
    resume       continue an interrupted run of the same name instead of refusing to overwrite it
    python       the Python that has gurobipy (default: this one)
    """
    if store_duals and not store_vectors:
        raise ValueError("store_duals needs store_vectors: a dual record is only kept with its vector")
    workers = workers or max(1, (os.cpu_count() or 2) - 4)
    stagger_s = 3 if stagger_s is None else stagger_s
    py = python or sys.executable
    os.makedirs(out_dir, exist_ok=True); rd = os.path.join(out_dir, run); log = rd + ".log"
    mf = os.path.join(out_dir, run + "_model.mat")
    if not (resume and os.path.exists(mf)):
        write_model(model, mf)
    base = [py, "-W", "ignore", "-u", os.path.join(HERE, "fva_warm.py"), "--run", run, "--workers", str(workers)]
    opt = []
    if bound_map: opt.append("--bound-map")
    if not store_duals: opt.append("--no-duals")
    if not store_vectors: opt.append("--no-vectors")
    if reuse: opt += ["--reuse", os.path.abspath(reuse)]
    if reuse_below: opt += ["--reuse-below", os.path.abspath(reuse_below)]
    if rxns is not None:
        dup = sorted(set(rxns) & set(read_model(model)["duplicate_ids"]))
        if dup:
            raise ValueError(f"{len(dup)} requested reaction ids occur more than once in the model, e.g. {dup[:3]}; "
                             "results are by position, so run all reactions and pick the positions you need")
        rf = rd + "_rxns.txt"; os.makedirs(rd, exist_ok=True)
        open(rf, "w").write("\n".join(rxns) + "\n"); opt += ["--rxns", rf]
    env = _env(os.path.abspath(mf), os.path.abspath(out_dir), lp_time_limit, stagger_s)
    code, tries = _run(base + opt + (["--resume"] if resume else []), env, log, verbose), 0
    while code != 0 and tries < 2:                    # a crashed run is continued from its files, as fva_watch.sh does
        tries += 1; code = _run(base + opt + ["--resume"], env, log, verbose)
    if code != 0:
        raise RuntimeError(f"fva_warm.py failed {tries + 1} times; see {log}")
    t = _last_timing(rd)
    if t["pre"]["lps"] + t["full"]["lps"] == 0 and t["unresolved"] > 0:
        f = feasibility(mf)
        if f["verdict"] == "infeasible":
            raise ModelInfeasible(_infeasible_message(f))
        raise RuntimeError(f"no LP was solved and {t['unresolved']} range ends are open, although the feasibility check "
                           f"says {f['verdict']} ({f['checks'][-1]['setting']}); see {log}")
    if retry_time_limit and t["failed"] > 0:          # one retry pass for LPs that failed or hit the first-pass limit
        env = _env(os.path.abspath(mf), os.path.abspath(out_dir), retry_time_limit, stagger_s)
        code = _run(base + opt + ["--resume", "--retry-failed"], env, log, verbose)
        if code != 0:
            raise RuntimeError(f"the retry pass failed; the first-pass ranges stand; see {log}")
    return load_result(rd)


class ModelInfeasible(RuntimeError):
    """Every solver setting in feasibility() found the model infeasible with its bounds."""


# Only the first setting uses presolve: presolve itself can call a feasible model infeasible (it did on the infant
# host-microbiome models), and with it on every method below would just repeat presolve's verdict.
FEAS_SETTINGS = [("default (presolve on)", {}), ("default, no presolve", {"Presolve": 0}),
                 ("primal simplex, no presolve", {"Presolve": 0, "Method": 0}),
                 ("dual simplex, no presolve", {"Presolve": 0, "Method": 1}),
                 ("barrier, no presolve", {"Presolve": 0, "Method": 2}),
                 ("dual simplex, NumericFocus 3, unscaled, no presolve", {"Presolve": 0, "Method": 1, "NumericFocus": 3, "ScaleFlag": 0}),
                 ("barrier, NumericFocus 3, no presolve", {"Presolve": 0, "Method": 2, "NumericFocus": 3})]


def feasibility(model, time_limit=600, threads=4, tol=1e-6, log_file=None):
    """Is {S v = 0, C v <=/>= 0, lb <= v <= ub} empty? One FBA (zero objective) with each setting in FEAS_SETTINGS.

    feasible   : one setting returned a point that satisfies the original arrays to `tol` (it stops there)
    infeasible : no point within `tol`, and every setting either reported infeasible (status 3) or returned a point
                 that violates the model by more than `tol` (kept as near_miss: its largest violation)
    undetermined: neither (time limit, numeric trouble)
    A status is not trusted either way: on X42220562 (2026-11-11) six settings said infeasible and barrier with
    NumericFocus 3 said optimal, with constraints violated by up to 6.3e-5, above Gurobi's own 1e-6 tolerance.
    One method saying "infeasible" is not trusted: simplex wrongly did so on FBIP_D0420 and, with presolve, on the
    infant host-microbiome models (2026-11-07/10)."""
    import gurobipy as gp
    m = read_model(model)
    # the Gurobi log is always on (Ines, 2026-12-03): to log_file if given, else to the console
    env = gp.Env(params={"OutputFlag": 1, "LogToConsole": 0, "LogFile": log_file} if log_file else {"OutputFlag": 1}); g = gp.Model(env=env)
    v = g.addMVar(len(m["lb"]), lb=m["lb"], ub=m["ub"])
    g.addConstr(m["S"] @ v == 0)
    L = [i for i, c in enumerate(m["dsense"]) if c == "L"]; G = [i for i, c in enumerate(m["dsense"]) if c == "G"]
    if L: g.addConstr(m["C"][L] @ v <= 0)
    if G: g.addConstr(m["C"][G] @ v >= 0)
    g.Params.DualReductions = 0; g.Params.TimeLimit = time_limit; g.Params.Threads = threads
    checks = []
    for name, prm in FEAS_SETTINGS:
        g.reset(1)
        for k in ("Presolve", "Method", "NumericFocus", "ScaleFlag"): g.setParam(k, -1 if k in ("Presolve", "Method", "ScaleFlag") else 0)
        for k, x in prm.items(): g.setParam(k, x)
        t = time.time(); g.optimize()
        c = dict(setting=name, status=int(g.Status), status_name=STATUS.get(g.Status, str(g.Status)), s=round(time.time() - t, 1))
        if g.Status == 2:                     # verify the point against the original arrays, not the solver's word
            x = v.X; Cx = m["C"] @ x
            c["violation"] = float(max(np.abs(m["S"] @ x).max(initial=0),
                                       max((max(0.0, y) if d == "L" else max(0.0, -y) for y, d in zip(Cx, m["dsense"])), default=0.0),
                                       np.maximum(m["lb"] - x, 0).max(initial=0), np.maximum(x - m["ub"], 0).max(initial=0)))
            c["status_name"] = "optimal, verified" if c["violation"] <= tol else f"optimal, but violates by {c['violation']:.1e}"
        checks.append(c)
        if c.get("violation", np.inf) <= tol: break
    ok = [c for c in checks if c.get("violation", np.inf) <= tol]
    miss = [c["violation"] for c in checks if "violation" in c and c["violation"] > tol]
    verdict = "feasible" if ok else \
              "infeasible" if all(c["status"] == 3 or "violation" in c for c in checks) else "undetermined"
    g.dispose(); env.dispose()
    return dict(verdict=verdict, tol=tol, near_miss=min(miss) if miss and not ok else None, checks=checks)


def _infeasible_message(f):
    near = f" (closest point found violates the model by {f['near_miss']:.1e})" if f.get("near_miss") else ""
    return (f"the model is {f['verdict']} with these bounds at tolerance {f['tol']:g}{near}: " +
            "; ".join(f"{c['setting']}: {c['status_name']} ({c['s']} s)" for c in f["checks"]))


def load_result(run_dir):
    """Ranges and status of a run: dict with rxns, fmin, fmax (NaN = unresolved), status_min/max, timing, run_dir."""
    z = np.load(os.path.join(run_dir, "fva_ranges.npz"))
    tim = [json.loads(l) for l in open(os.path.join(run_dir, "timing.jsonl")) if l.strip()]
    return dict(rxns=[str(r) for r in z["rxns"]], fmin=z["fmin"], fmax=z["fmax"], status_min=z["status_min"],
                status_max=z["status_max"], blocked_by_bounds=z["blocked_by_bounds"], derived_from=z["derived_from"],
                derived_ratio=z["derived_ratio"], on_presolved=z["on_presolved"], wanted=z["wanted"],
                unresolved=int(np.isnan(z["fmin"][z["wanted"]]).sum() + np.isnan(z["fmax"][z["wanted"]]).sum()),
                wall_s=round(sum(t["wall_s"] for t in tim), 1), passes=tim, run_dir=os.path.abspath(run_dir))


# ---------------------------------------------------------------- batch mode: many small models
BATCH_DONE = ("ok", "infeasible")     # a model with one of these is not solved again when the batch is restarted


def _batch_models(models):
    """A folder (every .mat in it), a text file with one path per line, or a list of paths -> [(name, path)]."""
    if isinstance(models, (str, os.PathLike)):
        p = os.fspath(models)
        if os.path.isdir(p): paths = sorted(glob.glob(os.path.join(p, "*.mat")))
        elif p.endswith(".mat"): paths = [p]
        else: paths = [l.split("#")[0].strip() for l in open(p)]
    else:
        paths = [os.fspath(x) for x in models]
    paths = [os.path.abspath(x) for x in paths if x]
    names = [os.path.splitext(os.path.basename(x))[0] for x in paths]
    dup = sorted({x for x in names if names.count(x) > 1}) if len(set(names)) != len(names) else []
    if dup:
        raise ValueError(f"{len(dup)} model file names occur more than once in the batch, e.g. {dup[:3]}; "
                         "a model's results folder is named after its file")
    if not paths:
        raise ValueError("no model in the batch")
    return list(zip(names, paths))


def _batch_one(fw, name, path, out_dir, o):
    """One model inside this process: the steps of fva() with one inline worker. Returns the record of the model."""
    t0 = time.time(); md = os.path.join(out_dir, name); rd = os.path.join(md, "fva"); log = rd + ".log"
    rec = dict(model=name, path=path, run_dir=rd, start=time.strftime("%Y-%m-%d %H:%M:%S"))
    keep = {k: os.environ.get(k) for k in ("FVA_MODEL", "FVA_RETRY_FAILED", "FVA_NO_VECTORS", "FVA_COLD_PRESOLVE", "FVA_STAGGER_S")}
    try:
        os.makedirs(md, exist_ok=True); mf = os.path.join(md, "fva_model.mat")
        if not os.path.exists(mf):
            tmp = os.path.join(md, "fva_model.tmp.mat"); write_model(path, tmp); os.replace(tmp, mf)   # never a half-written model
        os.environ.update(FVA_MODEL=mf, FVA_COLD_PRESOLVE="1", FVA_STAGGER_S="0")
        fw.D = md
        argv = ["--run", "fva", "--workers", "1", "--inline"] + o["opt"]

        def run(extra, limit):
            fw.LP_TIME_LIMIT = float(limit)
            for k in ("FVA_RETRY_FAILED", "FVA_NO_VECTORS"): os.environ.pop(k, None)   # main() sets them; they must not leak
            with open(log, "a") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                print(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} batch, in process {os.getpid()}: fva_warm.py {' '.join(argv + extra)}", flush=True)
                fw.main(argv + extra)
            return _last_timing(rd)

        t = run(["--resume"] if glob.glob(os.path.join(rd, "idx_*")) else [], o["lp_time_limit"])
        if t["pre"]["lps"] + t["full"]["lps"] == 0 and t["unresolved"] > 0:
            f = feasibility(mf, log_file=os.path.join(rd, "gurobi_feasibility.log"))
            rec.update(status="infeasible" if f["verdict"] == "infeasible" else "error", message=_infeasible_message(f))
        else:
            if o["retry_time_limit"] and t["failed"] > 0:
                t = run(["--resume", "--retry-failed"], o["retry_time_limit"])
            rec["status"] = "ok" if t["unresolved"] == 0 else "unresolved"
        rec.update(n_rxns=int(json.load(open(os.path.join(rd, "run.json")))["n"]), unresolved=int(t["unresolved"]), failed_lps=int(t["failed"]),
                   lps=int(t["pre"]["lps"] + t["full"]["lps"]), lp_s=round(t["pre"]["lp_s_total"] + t["full"]["lp_s_total"], 4),
                   forced_zero=t["maps"]["forced_zero"], tied=t["maps"]["tied"], blocked_by_bounds=t["maps"]["blocked_by_bounds"])
    except (Exception, SystemExit) as e:          # SystemExit: fva_warm.py refuses (for example an existing run of another model)
        rec.update(status="error", message=f"{type(e).__name__}: {e}"[:500])
        # An infeasible model usually stops earlier than the start LP: Gurobi's presolve raises, or the maps find a
        # reaction forced to 0 whose bounds exclude 0. Say "infeasible" only when every setting of feasibility() agrees.
        try:
            if os.path.exists(os.path.join(md, "fva_model.mat")):
                os.makedirs(rd, exist_ok=True)
                f = feasibility(os.path.join(md, "fva_model.mat"), log_file=os.path.join(rd, "gurobi_feasibility.log"))
                if f["verdict"] == "infeasible":
                    rec.update(status="infeasible", message=_infeasible_message(f) + " | stopped by: " + rec["message"][:200])
        except Exception as e2:
            rec["message"] += f" | feasibility check failed too: {type(e2).__name__}: {e2}"[:200]
    finally:
        for k, v in keep.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    rec["wall_s"] = round(time.time() - t0, 3)
    if rec["status"] in BATCH_DONE:
        tmp = os.path.join(md, "batch_done.tmp.json"); json.dump(rec, open(tmp, "w")); os.replace(tmp, os.path.join(md, "batch_done.json"))
    gc.collect()
    return rec


def _batch_worker(wid, tasks, results, out_dir, o):
    """A long-lived batch process: imports fva_warm.py (and Gurobi) once, then solves model after model."""
    if HERE not in sys.path: sys.path.insert(0, HERE)
    warnings.filterwarnings("ignore")
    import fva_warm as fw
    for name, path in iter(tasks.get, None):
        results.put(("start", wid, name, path))
        if os.environ.get("UFVA_TEST_CRASH_ON") == name:      # test_batch.py only: this process dies without a word
            time.sleep(0.5); os._exit(9)
        results.put(("done", wid, _batch_one(fw, name, path, out_dir, o)))
    results.put(("exit", wid))


def fva_batch(models, out_dir, jobs=None, lp_time_limit=120, retry_time_limit=300, store_vectors=True, store_duals=True,
              bound_map=True, verbose=True):
    """FVA of many small models. Each model gets its own run folder <out_dir>/<file name>/fva, read by load_result().

    models       a folder (every .mat file in it), a text file with one path per line, or a list of paths
    jobs         processes solving at the same time, one model each (default: CPU count minus 4, at least 1)
    lp_time_limit, retry_time_limit, store_vectors, store_duals, bound_map: as in fva(), for every model
    Returns dict(records, counts, wall_s, batch_log). A record has model, status, n_rxns, lps, lp_s, unresolved,
    wall_s and run_dir. status: ok | infeasible (every setting of feasibility() agrees) | unresolved (range ends
    still open) | error (message says why) | crashed (its process died) | skipped (finished by an earlier start).
    Every record is appended to <out_dir>/batch.jsonl as it arrives. Starting the same batch again solves only the
    models that are not finished, and resumes a model that was interrupted from its files.
    """
    if store_duals and not store_vectors:
        raise ValueError("store_duals needs store_vectors: a dual record is only kept with its vector")
    todo = _batch_models(models); out_dir = os.path.abspath(out_dir); os.makedirs(out_dir, exist_ok=True)
    opt = (["--bound-map"] if bound_map else []) + ([] if store_duals else ["--no-duals"]) + ([] if store_vectors else ["--no-vectors"])
    o = dict(opt=opt, lp_time_limit=lp_time_limit, retry_time_limit=retry_time_limit)
    t0 = time.time(); records = []; blog = os.path.join(out_dir, "batch.jsonl")
    left = []
    for name, path in todo:
        dp = os.path.join(out_dir, name, "batch_done.json")
        if os.path.exists(dp): records.append(dict(json.load(open(dp)), status="skipped"))
        else: left.append((name, path))
    jobs = max(1, min(jobs or max(1, (os.cpu_count() or 2) - 4), len(left) or 1))
    if verbose: print(f"batch: {len(todo)} models, {len(todo) - len(left)} finished earlier, {len(left)} to solve in {jobs} processes", flush=True)
    ctx = mp.get_context("spawn"); tasks, results = ctx.Queue(), ctx.Queue()
    for x in left: tasks.put(x)
    for _ in range(jobs): tasks.put(None)
    start = lambda w: ctx.Process(target=_batch_worker, args=(w, tasks, results, out_dir, o))
    procs, current, n_done = {}, {}, 0
    began, no_start = set(), 0                 # processes that took a model; processes in a row that died before taking one
    if left:
        for w in range(jobs): procs[w] = start(w); procs[w].start()
    with open(blog, "a") as bl:
        def add(rec):
            nonlocal n_done
            records.append(rec); bl.write(json.dumps(rec) + "\n"); bl.flush(); n_done += 1
            if verbose and (rec["status"] != "ok" or n_done % 100 == 0 or n_done == len(left)):
                print(f"batch: {n_done} of {len(left)} solved, {time.time() - t0:.0f} s; last {rec['model']}: {rec['status']}"
                      + (f" ({rec['message'][:120]})" if rec.get("message") else ""), flush=True)
        while procs:
            try:
                msg = results.get(timeout=1)
            except queue.Empty:                    # nothing waiting to be read: a process that is gone now died without saying so
                for w, p in list(procs.items()):
                    if p.is_alive(): continue
                    p.join(); del procs[w]
                    if w in began: began.discard(w); no_start = 0
                    else: no_start += 1
                    if no_start > jobs + 2:        # replacing them would go on for ever (found 2026-12-04 with a script read from stdin)
                        for q in procs.values(): q.terminate()
                        raise RuntimeError(f"{no_start} batch processes in a row ended (exit code {p.exitcode}) before taking a model. "
                                           "They are started with 'spawn' and import the calling script again: call fva_batch from a "
                                           "script file, inside `if __name__ == \"__main__\":`, not from standard input or `python -c`; "
                                           "or use the command line (`ultrafastfva.py batch`).")
                    if w in current:
                        name, path = current.pop(w)
                        add(dict(model=name, path=path, run_dir=os.path.join(out_dir, name, "fva"), status="crashed",
                                 message=f"its process ended with exit code {p.exitcode}; start the batch again to resume this model"))
                    if n_done < len(left):         # replace it; it needs its own end marker in the task queue
                        tasks.put(None); procs[w] = start(w); procs[w].start()
                continue
            if msg[0] == "start": current[msg[1]] = (msg[2], msg[3]); began.add(msg[1])
            elif msg[0] == "done": current.pop(msg[1], None); add(msg[2])
            else: procs.pop(msg[1]).join()
    counts = {}
    for r in records: counts[r["status"]] = counts.get(r["status"], 0) + 1
    return dict(records=records, counts=counts, wall_s=round(time.time() - t0, 1), batch_log=blog, out_dir=out_dir)


def estimate(model, out_dir, name="estimate", sample=20, workers=None, python=None, verbose=True):
    """Map counts and a timing sample of `sample` random LP reactions on 1 worker -> estimated wall time on `workers`.

    Returns a dict: counts (presolve size and what the maps leave), sample (LPs timed) and estimate (hours: wall_h with
    wall_h_low / wall_h_high, cpu_h). Only LPs on the presolved model are timed; see estimate_time.py.
    """
    sys.path.insert(0, HERE); import estimate_time as et
    workers = workers or max(1, (os.cpu_count() or 2) - 4)
    py = python or sys.executable
    d = os.path.join(out_dir, name); log = d + ".log"
    if os.path.exists(os.path.join(d, "sample")):  # a timing sample is a result: never overwritten, and checked first
        raise FileExistsError(f"{d} already holds an estimate; choose another name (its result: "
                              f"estimate_time.py {d} --sample sample --workers N)")
    os.makedirs(d, exist_ok=True)
    mf = os.path.join(out_dir, name + "_model.mat"); write_model(model, mf)
    env = _env(os.path.abspath(mf), os.path.abspath(d), 120, 0, {"SAMPLE_N": str(sample)})
    rx = os.path.join(d, "sample_rxns.txt")
    out = subprocess.run([py, "-W", "ignore", os.path.join(HERE, "hm_counts.py"), rx], cwd=HERE, env=env,
                         capture_output=True, text=True)
    open(os.path.join(d, "counts_rel.log"), "w").write(out.stdout)   # estimate_time.py reads its last line as JSON
    if out.stderr: open(os.path.join(d, "counts_rel.err"), "w").write(out.stderr)
    if out.returncode != 0:
        raise RuntimeError(f"hm_counts.py failed: {(out.stderr or out.stdout).strip().splitlines()[-1:]}")
    counts = json.loads(out.stdout.strip().splitlines()[-1])
    if counts["feasible_status"] != 2:          # hm_counts tried one setting (barrier, no presolve); try them all
        f = feasibility(mf)
        if f["verdict"] != "feasible":
            return dict(feasible=False, feasibility=f, counts=counts, message=_infeasible_message(f), dir=os.path.abspath(d))
    code = _run([py, "-W", "ignore", "-u", os.path.join(HERE, "fva_warm.py"), "--run", "sample", "--workers", "1",
                 "--bound-map", "--rxns", rx], env, log, verbose)
    if code != 0:
        raise RuntimeError(f"the timing sample failed; see {log}")
    p = et.last_json(os.path.join(d, "sample", "timing.jsonl"))["pre"]
    if p["lps"] == 0:                           # the sample solved nothing: say why rather than divide by zero
        f = feasibility(mf)
        if f["verdict"] != "feasible":
            return dict(feasible=False, feasibility=f, counts=counts, message=_infeasible_message(f), dir=os.path.abspath(d))
        raise RuntimeError(f"the timing sample solved no LP, although {f['checks'][-1]['setting']} finds the model "
                           f"feasible; see {log}")
    c, p, e = et.for_dir(d, "sample", workers)
    return dict(feasible=True, counts=counts, sample=p, estimate=dict(e, workers=workers), dir=os.path.abspath(d))


# ---------------------------------------------------------------- command line (also what ultraFastFVA.m calls)
def _save_mat(res, path):
    keep = {k: v for k, v in res.items() if k not in ("passes", "rxns")}
    keep["rxns"] = np.array(res["rxns"], dtype=object).reshape(-1, 1)
    keep["passes_json"] = json.dumps(res["passes"])
    sio.savemat(path, {"result": keep}, do_compression=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ultraFastFVA wrapper; see the module docstring.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fva", help="run an FVA")
    f.add_argument("model"); f.add_argument("out_dir"); f.add_argument("--run", default="fva")
    f.add_argument("--workers", type=int); f.add_argument("--rxns", help="file with one id per line, or a comma-separated list")
    f.add_argument("--lp-time-limit", type=float, default=120); f.add_argument("--retry-time-limit", type=float, default=300)
    f.add_argument("--no-vectors", action="store_true"); f.add_argument("--no-duals", action="store_true")
    f.add_argument("--no-bound-map", action="store_true"); f.add_argument("--reuse"); f.add_argument("--reuse-below"); f.add_argument("--resume", action="store_true")
    f.add_argument("--mat-out", help="also write the result to this .mat file (used by ultraFastFVA.m)")
    f.add_argument("--quiet", action="store_true")
    e = sub.add_parser("estimate", help="estimate the run time of a full FVA")
    e.add_argument("model"); e.add_argument("out_dir"); e.add_argument("--name", default="estimate")
    e.add_argument("--sample", type=int, default=20); e.add_argument("--workers", type=int)
    e.add_argument("--json-out"); e.add_argument("--quiet", action="store_true")
    l = sub.add_parser("load", help="read a finished run"); l.add_argument("run_dir"); l.add_argument("--mat-out")
    k = sub.add_parser("check", help="is the model feasible? one FBA with each of several solver settings")
    k.add_argument("model"); k.add_argument("--time-limit", type=float, default=600); k.add_argument("--json-out")
    bt = sub.add_parser("batch", help="FVA of many small models, in a few long-lived processes")
    bt.add_argument("models", nargs="+", help="a folder of .mat files, a text file with one path per line, or several .mat paths")
    bt.add_argument("out_dir"); bt.add_argument("--jobs", type=int, help="processes solving at the same time, one model each")
    bt.add_argument("--lp-time-limit", type=float, default=120); bt.add_argument("--retry-time-limit", type=float, default=300)
    bt.add_argument("--no-vectors", action="store_true"); bt.add_argument("--no-duals", action="store_true")
    bt.add_argument("--no-bound-map", action="store_true"); bt.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "batch":
        r = fva_batch(a.models[0] if len(a.models) == 1 else a.models, a.out_dir, jobs=a.jobs, lp_time_limit=a.lp_time_limit,
                      retry_time_limit=a.retry_time_limit, store_vectors=not a.no_vectors,
                      store_duals=not (a.no_duals or a.no_vectors), bound_map=not a.no_bound_map, verbose=not a.quiet)
        print(f"done: {len(r['records'])} models in {r['wall_s']:.0f} s: " + ", ".join(f"{v} {k}" for k, v in sorted(r["counts"].items()))
              + f"; {r['batch_log']}")
        return 0 if set(r["counts"]) <= {"ok", "skipped", "infeasible"} else 1
    if a.cmd == "fva":
        rx = None
        if a.rxns:
            rx = [x.strip() for x in (open(a.rxns).read().split() if os.path.exists(a.rxns) else a.rxns.split(",")) if x.strip()]
        res = fva(a.model, a.out_dir, run=a.run, workers=a.workers, rxns=rx, lp_time_limit=a.lp_time_limit,
                  retry_time_limit=a.retry_time_limit, store_vectors=not a.no_vectors, store_duals=not (a.no_duals or a.no_vectors),
                  bound_map=not a.no_bound_map, reuse=a.reuse, reuse_below=a.reuse_below, resume=a.resume, verbose=not a.quiet)
    elif a.cmd == "load":
        res = load_result(a.run_dir)
    elif a.cmd == "check":
        f = feasibility(a.model, time_limit=a.time_limit)
        if a.json_out: json.dump(f, open(a.json_out, "w"), indent=1)
        for c in f["checks"]: print(f"  {c['setting']:52s} {c['status_name']} ({c['s']} s)")
        print(f["verdict"] + (f"; closest point violates the model by {f['near_miss']:.1e}" if f.get("near_miss") else ""))
        return 0 if f["verdict"] == "feasible" else 3
    else:
        r = estimate(a.model, a.out_dir, name=a.name, sample=a.sample, workers=a.workers, verbose=not a.quiet)
        if a.json_out: json.dump(r, open(a.json_out, "w"), indent=1, default=float)
        if not r["feasible"]:
            print("no estimate: " + r["message"]); return 3
        x = r["estimate"]
        t = lambda h: f"{h*3600:.0f} s" if h < 1 / 60 else f"{h*60:.0f} min" if h < 1 else f"{h:.1f} h"
        print(f"estimate on {x['workers']} workers: about {t(x['wall_h'])} "
              f"(range {t(x['wall_h_low'])} to {t(x['wall_h_high'])}), presolved-model LPs only")
        return 0
    if a.mat_out: _save_mat(res, a.mat_out)
    print(f"done: {len(res['rxns'])} reactions, {res['unresolved']} range ends unresolved, {res['wall_s']:.0f} s; {res['run_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
