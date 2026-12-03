"""Shared model loading and LP building for fva_warm.py.

The model is the COBRA Toolbox .mat file named in the environment variable FVA_MODEL (one struct with the fields S, C,
dsense, lb, ub and rxns, as written by ultrafastfva.write_model). Runs go below FVA_WARM_OUT, or below
$UFVA_OUT/fva_warm (default ./ufva_runs/fva_warm). ultrafastfva.py sets both, so a user of the wrapper never needs them.
"""
import glob, os, time, numpy as np, scipy.io as sio, scipy.sparse as sp
import gurobipy as gp
from gurobipy import GRB
OUT = os.path.abspath(os.environ.get("UFVA_OUT", "ufva_runs"))

def load():
    """The model in FVA_MODEL. The struct is the one named 'male' (as ultrafastfva.write_model writes it), else the first."""
    f = os.environ.get("FVA_MODEL")
    if not f:
        raise RuntimeError("set FVA_MODEL to a model .mat file, or run the FVA through ultrafastfva.py, which sets it")
    d = sio.loadmat(f, squeeze_me=False, struct_as_record=False)
    M = d["male" if "male" in d else next(k for k in d if not k.startswith("__"))][0, 0]
    S = sp.csc_matrix(M.S); C = sp.csc_matrix(M.C)
    ds = "".join(str(x) for x in np.atleast_1d(M.dsense).ravel())
    lb = M.lb.ravel().astype(float); ub = M.ub.ravel().astype(float)
    rxns = [str(np.atleast_1d(r).ravel()[0]) if not isinstance(r, str) else r for r in M.rxns.ravel()]
    return S, C, ds, lb, ub, rxns

def build(S, C, ds, lb, ub, rxns, **params):
    g = gp.Model(); g.Params.OutputFlag = 0
    for k, v in params.items(): setattr(g.Params, k, v)
    v = g.addMVar(len(lb), lb=lb, ub=ub, name="v")
    L = [i for i, c in enumerate(ds) if c == "L"]; G = [i for i, c in enumerate(ds) if c == "G"]
    g.addConstr(S @ v == 0); g.addConstr(C[L] @ v <= 0); g.addConstr(C[G] @ v >= 0)
    g.update()
    return g, v
