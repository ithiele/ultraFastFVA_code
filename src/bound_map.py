"""Reactions the CURRENT bounds force to zero, found by sign propagation over S and the coupling rows. No LP.

1. What is this for? FVA option --bound-map: reactions that can carry no flux under this run's bounds get [0, 0]
   without an LP. On Harvey these are most of the reactions presolve removed that no S-only map covers.
2. Why this way? Each reaction gets two flags, "can be > 0" and "can be < 0", from its bounds. A row of S x = 0 in
   which no term can be negative forces every term to 0, and likewise for positive; a row with a single term that can
   be non-zero forces it to 0; a coupling row C x <= 0 (>= 0) with no term that can be negative (positive) forces
   all its terms to 0. Clearing a flag can trigger other rows, so it runs from a queue to a fixpoint.
   Only signs are compared, never magnitudes, so there is no float tolerance and no rounding: a reaction it calls
   blocked is blocked. It is recomputed from the bounds at the start of every run, so it always applies to the
   network and bounds in hand; reusing an earlier run's results under new bounds is a different question (needs
   checks, not done here).
3. Depends on: numpy, scipy. No new libraries.
4. Assumptions / risks: it finds a subset of the blocked reactions, never all (blocking through a cycle or through
   magnitudes is invisible to signs). It ignores which direction a reaction is forced into, only "zero" is used.
   If a reaction whose bounds exclude 0 is forced to zero, the model is infeasible; that raises.
5. How would we know it's working? Every reaction it reports has range [0, 0] in a completed FVA (check_bound_map.py
   against harvey1), and FVA with the option gives the same ranges as without it (test_resume.py).
"""
import collections
import numpy as np


def blocked(S, C, ds, lb, ub):
    """bool mask: reactions the bounds force to zero. ds[i] in 'LGE' is the sense of coupling row i (<=, >=, =)."""
    n = S.shape[1]
    canpos, canneg = ub > 0, lb < 0
    sl = lambda M, i: (M.indices[M.indptr[i]:M.indptr[i + 1]], M.data[M.indptr[i]:M.indptr[i + 1]])
    Sr, Cr = S.tocsr(), C.tocsr()
    rows = [(*sl(Sr, i), "E") for i in range(Sr.shape[0])]
    rows += [(*sl(Cr, i), ds[i]) for i in range(Cr.shape[0]) if ds[i] in "LG"]   # common.build adds only L and G rows
    col_rows = collections.defaultdict(list)
    for i, (cols, _, _) in enumerate(rows):
        for c in cols: col_rows[c].append(i)
    queue, queued = collections.deque(range(len(rows))), np.ones(len(rows), bool)

    def clear(j, pos):                               # forbid x_j > 0 (pos) or x_j < 0 (not pos); True if it changed
        flags = canpos if pos else canneg
        if not flags[j]: return False
        if (lb[j] > 0 and pos) or (ub[j] < 0 and not pos):
            raise ValueError(f"column {j} is forced to 0 but its bounds [{lb[j]}, {ub[j]}] exclude 0: model infeasible")
        flags[j] = False
        for r in col_rows[j]:
            if not queued[r]: queued[r] = True; queue.append(r)
        return True

    while queue:
        i = queue.popleft(); queued[i] = False
        cols, vals, sense = rows[i]
        tpos = np.where(vals > 0, canpos[cols], canneg[cols])   # term a_k x_k can be > 0
        tneg = np.where(vals > 0, canneg[cols], canpos[cols])   # term can be < 0
        kill_pos = (sense in "EL" and not tneg.any()) or (sense == "E" and (tpos | tneg).sum() == 1)
        kill_neg = (sense in "EG" and not tpos.any()) or (sense == "E" and (tpos | tneg).sum() == 1)
        for c, v, p, q in zip(cols, vals, tpos, tneg):
            if kill_pos and p: clear(c, v > 0)       # term must not be > 0: a > 0 -> x not > 0; a < 0 -> x not < 0
            if kill_neg and q: clear(c, v < 0)
    return ~canpos & ~canneg
