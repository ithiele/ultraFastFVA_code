"""Reuse an earlier FVA run under new bounds, only where checks prove it applies (fva_warm.py --reuse <run>).

1. What is this for? Many conditions (diets, constraints) on the same network: each FVA starts from what earlier runs
   already solved instead of from nothing.
2. Why this way? Three checks, each guarding one kind of reuse:
   - SAME NETWORK: S, the coupling rows, their senses and the reaction names hash to the value the old run recorded
     (network.json). Otherwise nothing is reused and the run stops: Ines wanted a check "whether it applies or the
     network structure changed".
   - NESTED BOUNDS (new lb >= old lb and new ub <= old ub for every reaction): the new feasible set lies inside the
     old one, so each new range lies inside the old range. Then (a) an old range that is a single point is the new
     range, with no LP, and (b) the old ends become pruning bounds: a solution reaching an old end closes that end.
   - VECTOR STILL FEASIBLE: an old solution that satisfies the new bounds is a solution of the new problem (same S
     and coupling), so it closes every end it sits on. Full-model vectors hold every reaction. Presolved-model
     vectors hold only the kept reactions; expr_map recovers most of the rest, and the remainder (no expression)
     is unknown, so those vectors are used only if no unknown reaction's bounds were tightened: then the old values
     of the unknown reactions are still allowed.
   Nothing here is a heuristic: every reuse is an exact consequence of a check that passed.
   REUSE FROM BELOW (--reuse-below <run>, 2026-11-11): an earlier run on a SUBSET of the new network (the new model is
   the old one with reactions appended: S, coupling, senses and names of the first n_old columns hash to the old
   value) under bounds that are the same or looser, with 0 allowed for every appended reaction. Every old solution,
   with the appended reactions at 0, is then a solution of the new problem, so (a) every old vector closes the ends it
   sits on, appended reactions included at 0, and (b) each old range lies INSIDE the new one: an end where the old
   value equals the pruning end from above (--reuse, or the bound) is known without an LP. Example: Harvey with one
   biomarker demand open lies between harvey1 (no demands) and Harvey_bc (all 169 demands).
3. Depends on: numpy, scipy, expr_map.py. No new libraries.
4. Assumptions / risks: vectors are float32 (~7 digits), so "feasible" and "on the end" are judged at TOL = 1e-6
   relative (Ines, 2026-11-04: "everything below we call 0 anyway"). Old ranges carry the old run's LP tolerance.
   Reading old vectors costs I/O: harvey1 holds 25 GB of them. A network or bounds file missing from the old run means
   it predates these records; stamp_run.py back-fills them only after verifying them.
5. How would we know it's working? A run with --reuse gives the same ranges as a fresh run on the new bounds and as
   a cold FVA, with fewer LPs; a changed network stops the run; non-nested bounds reuse vectors only (test_resume.py).
"""
import glob, hashlib, json, os, re
import numpy as np
import scipy.sparse as sp
from expr_map import expr_map

TOL = 1e-6
CHUNK = 250          # vectors per read: 250 x 80k float64 = 160 MB


def network_hash(S, C, ds, rxns):
    h = hashlib.sha256()
    for M in (S, C):
        M = sp.csc_matrix(M, copy=True); M.sum_duplicates(); M.sort_indices()
        h.update(repr(M.shape).encode())
        for a in (M.indptr.astype(np.int64), M.indices.astype(np.int64), M.data.astype(np.float64)): h.update(a.tobytes())
    h.update(ds.encode()); h.update("\n".join(map(str, rxns)).encode())
    return h.hexdigest()


def write_record(rd, net, lb, ub, sidx, **note):
    """What a later run needs to decide whether this one applies: the network hash, the bounds, the kept set."""
    json.dump(dict(network=net, **note), open(rd + "/network.json", "w"), indent=1)
    np.savez_compressed(rd + "/record.npz", lb=lb, ub=ub, survivors=sidx)


def check(old_rd, net, S, lb, ub):
    """Run the checks; returns what may be reused and why. Stops the run if the network changed."""
    if not os.path.exists(old_rd + "/network.json"):
        raise SystemExit(f"--reuse: {old_rd} has no network.json (run before records existed; see stamp_run.py)")
    if json.load(open(old_rd + "/network.json"))["network"] != net:
        raise SystemExit(f"--reuse: the network changed since {old_rd} (S, coupling, senses or reaction names differ); "
                         "nothing can be reused")
    rec = np.load(old_rd + "/record.npz"); olb, oub, osurv = rec["lb"], rec["ub"], rec["survivors"]
    info = dict(run=old_rd, network="same", nested=bool((lb >= olb).all() and (ub <= oub).all()),
                tightened=int(((lb > olb) | (ub < oub)).sum()), loosened=int(((lb < olb) | (ub > oub)).sum()))
    rp = old_rd + "/fva_ranges.npz"
    info["ranges"] = info["nested"] and os.path.exists(rp)
    if info["ranges"]:
        F = np.load(rp); info["fmin"], info["fmax"] = F["fmin"], F["fmax"]
    # presolved-model vectors: which reactions they determine, and whether the rest may still take their old values
    kept = np.zeros(len(lb), bool); kept[osurv] = True
    E, c, ok = expr_map(S, kept, np.where(olb == oub, olb, np.nan))
    unk = ~ok
    info["pre_vectors"] = bool((lb[unk] <= olb[unk]).all() and (ub[unk] >= oub[unk]).all())
    info["pre_unknown"] = int(unk.sum())
    info["_pre"] = (np.flatnonzero(ok), E[ok][:, osurv].tocsr(), c[ok], len(osurv))
    return info


def _chunks(vf, L):
    """Float64 chunks of CHUNK vectors from vec_*.f32, or streamed from vec_*.f32.zst (compress_vectors.sh)."""
    if vf.endswith(".zst"):
        import subprocess
        p = subprocess.Popen(["zstd", "-dc", vf], stdout=subprocess.PIPE)
        try:
            while True:
                b = p.stdout.read(CHUNK * L * 4)
                if not b: break
                k = len(b) // (4 * L)          # a torn last record (crash) is dropped, as --resume would
                if k: yield np.frombuffer(b[:k * L * 4], dtype=np.float32).reshape(k, L).astype(np.float64)
                if len(b) < CHUNK * L * 4: break
        finally:
            p.stdout.close(); p.wait()
        return
    rows = os.path.getsize(vf) // (4 * L)
    if rows == 0: return
    mm = np.memmap(vf, dtype=np.float32, mode="r", shape=(rows, L))
    for s in range(0, rows, CHUNK):
        yield np.asarray(mm[s:s + CHUNK], dtype=np.float64)


def seed(info, lb, ub, pl, pu, want_max, want_min):
    """Ends attained by an old vector that is feasible under the new bounds. Returns (close_max, close_min, counts).
    With info from check_below the old vectors are shorter (n_old); the appended reactions are 0 in them."""
    n = len(lb); cmax, cmin = np.zeros(n, bool), np.zeros(n, bool); cnt = dict(vectors=0, feasible=0)
    n_v = info.get("n_old", n)
    near = lambda X, b: np.abs(X - b) <= TOL * (1 + np.abs(b))
    for phase in ("full", "pre"):
        if phase == "pre" and not info["pre_vectors"]: continue
        for vf in sorted(glob.glob(f"{info['run']}/vec_{phase}_w*.f32") + glob.glob(f"{info['run']}/vec_{phase}_w*.f32.zst")):
            k_ = re.search(r"_w(\d+)\.f32(\.zst)?$", vf).group(1)
            L = json.load(open(f"{info['run']}/hdr_{phase}_w{k_}.json"))["vec_len"]
            if phase == "full":
                cols, conv = np.arange(n_v), None
                assert L == n_v, f"{vf}: record length {L} != {n_v}"
            else:
                cols, Ek, ck, nk = info["_pre"]; conv = (Ek, ck)
                assert L == nk, f"{vf}: record length {L} != {nk} kept reactions"
            l, u, a, b = lb[cols], ub[cols], pl[cols], pu[cols]; wx, wn = want_max[cols], want_min[cols]
            tl, tu = TOL * (1 + np.abs(l)), TOL * (1 + np.abs(u))
            for X in _chunks(vf, L):
                if conv is not None: X = (conv[0] @ X.T).T + conv[1]
                feas = ((X >= l - tl) & (X <= u + tu)).all(axis=1)
                cnt["vectors"] += len(X); cnt["feasible"] += int(feas.sum())
                X = X[feas]
                if len(X):
                    cmax[cols[wx & near(X, b).any(axis=0)]] = True
                    cmin[cols[wn & near(X, a).any(axis=0)]] = True
    if n_v < n and cnt["feasible"]:          # appended reactions sit at 0 in every old vector
        z = np.arange(n_v, n)
        cmax[z[want_max[z] & near(np.zeros(len(z)), pu[z])]] = True
        cmin[z[want_min[z] & near(np.zeros(len(z)), pl[z])]] = True
    cnt.update(closed_max=int(cmax.sum()), closed_min=int(cmin.sum()))
    return cmax, cmin, cnt


def check_below(old_rd, S, C, ds, rxns, lb, ub):
    """An inner source: the old run solved the first n_old reactions of this network under bounds that are the same or
    tighter, with the appended reactions absent (= 0). Stops the run if any of that does not hold."""
    if not os.path.exists(old_rd + "/network.json"):
        raise SystemExit(f"--reuse-below: {old_rd} has no network.json (see stamp_run.py)")
    rec = np.load(old_rd + "/record.npz"); olb, oub, osurv = rec["lb"], rec["ub"], rec["survivors"]
    n, n_old = len(lb), len(olb)
    if n_old > n or json.load(open(old_rd + "/network.json"))["network"] != network_hash(S[:, :n_old], C[:, :n_old], ds, rxns[:n_old]):
        raise SystemExit(f"--reuse-below: this network is not {old_rd}'s network with reactions appended "
                         "(its first columns, coupling, senses or names differ)")
    if not ((lb[:n_old] <= olb).all() and (ub[:n_old] >= oub).all()):
        raise SystemExit(f"--reuse-below: {int(((lb[:n_old] > olb) | (ub[:n_old] < oub)).sum())} bounds are tighter than in "
                         f"{old_rd}; it is then not a run from below")
    if not ((lb[n_old:] <= 0).all() and (ub[n_old:] >= 0).all()):
        raise SystemExit("--reuse-below: an appended reaction does not allow 0, so the old solutions are not solutions here")
    F = np.load(old_rd + "/fva_ranges.npz")
    fmin, fmax = np.zeros(n), np.zeros(n); fmin[:n_old], fmax[:n_old] = F["fmin"], F["fmax"]
    info = dict(run=old_rd, network="same, with reactions appended", n_old=n_old, appended=n - n_old,
                loosened=int(((lb[:n_old] < olb) | (ub[:n_old] > oub)).sum()), fmin=fmin, fmax=fmax)
    kept = np.zeros(n_old, bool); kept[osurv] = True
    E, c, ok = expr_map(S[:, :n_old], kept, np.where(olb == oub, olb, np.nan))
    info["pre_vectors"] = True          # bounds only loosened: the unknown reactions' old values are still allowed
    info["pre_unknown"] = int((~ok).sum())
    info["_pre"] = (np.flatnonzero(ok), E[ok][:, osurv].tocsr(), c[ok], len(osurv))
    return info
