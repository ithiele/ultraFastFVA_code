"""Structural map of S: which reactions are a fixed multiple of another one, or forced to 0, by the network alone.

1. What is this for? FVA skips the LPs of reactions whose range follows from another reaction's range: one LP pair
   per class of tied reactions, none for reactions the network forces to 0.
2. Why this way? A metabolite row left with two effective entries ties them, x_p = (-v_q/v_p) x_q, whatever the
   bounds; a row left with one entry forces that reaction to 0. Substituting creates new such rows, so it repeats
   until nothing changes (union-find with ratios). This is the bound-independent part of Gurobi's presolve
   aggregator, so it holds for any bounds or diet of the network (Ines rejected the RHMC sampler's map because
   it does not), and it costs seconds to recompute. Bound-dependent reductions are deliberately left out.
3. Depends on: numpy, scipy (S as a sparse matrix). No new libraries.
4. Assumptions / risks: x_j = a x_rep holds on every point satisfying S x = 0, so the range of x_j is a times the
   range of x_rep (ends swapped when a < 0), whatever other constraints (bounds, coupling) the model carries.
   A coefficient counts as cancelled when |sum| <= ZERO * the largest term summed into it. An absolute test failed on
   host-microbiome models, whose S entries reach 2e5: float residue around 1e-11 stayed as a real entry and falsely
   forced 44,230 reactions to 0, including the fixed microbiota biomass (ERR525858, found 2026-11-05 by the assert
   in fva_warm.py). Harvey's map is the same under both tests.
   Ratios are products along a chain, so float error grows with chain length (checked on Harvey: 45,775 of 45,800
   ratios reproduce the stored FVA ranges, the 25 misses are ~3e-6 FVA solver noise; map_from_fva.py).
5. How would we know it's working? FVA with the map gives the same ranges as FVA without it, and as a cold FVA
   (test_resume.py; on Harvey, against run harvey1 within 1e-6).
"""
import collections
import numpy as np

ZERO = 1e-12


def structural(S):
    """Union-find with ratios over the rows S x = 0: x_j = ratio[j] * x_root(j); zero[j] = forced to 0."""
    n = S.shape[1]; parent = np.arange(n); ratio = np.ones(n); zero = np.zeros(n, bool)
    def find(j):
        r = 1.0; path = []
        while parent[j] != j: path.append(j); r *= ratio[j]; j = parent[j]
        acc = r                                              # path compression: point each node at the root
        for p in path:
            pr = ratio[p]; parent[p] = j; ratio[p] = acc; acc /= pr
        return j, r
    R = S.tocsr(); rows = [(R.indices[R.indptr[i]:R.indptr[i + 1]], R.data[R.indptr[i]:R.indptr[i + 1]]) for i in range(R.shape[0])]
    active = set(range(len(rows))); passes = 0
    while True:
        passes += 1; changed = False
        for i in list(active):
            cols, vals = rows[i]; eff = collections.defaultdict(float); mag = collections.defaultdict(float)
            for c, v in zip(cols, vals):
                rt, r = find(c)
                if not zero[rt]: eff[rt] += v * r; mag[rt] = max(mag[rt], abs(v * r))
            eff = {k: v for k, v in eff.items() if abs(v) > ZERO * mag[k]}
            if len(eff) == 0: active.discard(i)
            elif len(eff) == 1:
                zero[next(iter(eff))] = True; active.discard(i); changed = True
            elif len(eff) == 2:
                (p, vp), (q, vq) = eff.items()                 # vp x_p + vq x_q = 0  ->  x_p = (-vq/vp) x_q
                parent[p] = q; ratio[p] = -vq / vp; zero[q] |= zero[p]; active.discard(i); changed = True
        if not changed: break
    root = np.empty(n, int); rr = np.empty(n)
    for j in range(n): root[j], rr[j] = find(j)
    return root, rr, zero[root], passes


def lp_map(S, rank):
    """rep[j]: the reaction whose LP gives x_j's range (j itself if j needs its own LP; -1 if forced to 0);
    a[j]: x_j = a[j] * x_rep[j]. Within a class the member with the highest rank is solved (ties: lowest index)."""
    root, rr, zero, passes = structural(S)
    n = len(root); best = {}
    for j in np.lexsort((np.arange(n), -np.asarray(rank))):
        best.setdefault(root[j], j)
    rep = np.array([best[root[j]] for j in range(n)]); a = rr / rr[rep]
    rep[zero] = -1; a[zero] = 0.0
    return rep, a, passes
