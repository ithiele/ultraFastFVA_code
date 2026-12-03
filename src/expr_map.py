"""Express reactions presolve removed as an affine function of the reactions it kept, from S alone.

1. What is this for? Max/min of a removed reaction x_j is then max/min of  e_j . x_K + c_j  on the PRESOLVED model,
   a cheap LP, instead of an LP on the full model (fva_warm.py, phase "pre").
2. Why this way? Gurobi does not hand out its postsolve map, so we rebuild the part that matters. Peeling: a row of
   S x = 0 in which every column but one is already known (kept, fixed, or expressed) determines that last column:
   x_j = -(1/a_j) * sum_k a_k x_k. Expressing it may leave another row with one unknown, so it repeats from a queue.
   This needs no LP and no bounds beyond which columns are fixed, so it is recomputed at the start of every run.
   Correct for any presolve that keeps the projection: the identity holds on every point with S x = 0, and the
   presolved model's feasible set is the projection of the full one onto the kept columns (DualReductions=0).
3. Depends on: numpy, scipy. No new libraries.
4. Assumptions / risks: only equality rows (S) are used; a column presolve removed through an inequality, or one
   that is only determined jointly with others (a block, not a chain), stays unexpressed and keeps its full-model LP.
   Expressions are sums along chains, so they can fill in (many terms) and accumulate float error: check them
   against stored solutions (check_expr_map.py) before trusting a new network. Coefficients <= DROP * the
   largest one in an expression are dropped.
5. How would we know it's working? On stored FVA vectors, x_j equals its expression up to float tolerance; and
   FVA ranges from the presolved model match the full-model ranges (test_resume.py).
"""
import collections
import numpy as np
import scipy.sparse as sp

DROP = 1e-12


def expr_map(S, kept, fixed_val):
    """kept: bool mask of columns presolve kept; fixed_val: value per column, NaN if not fixed.
    Returns E (csr, n x n, nonzeros only in kept columns), c (n), ok (bool n): for ok[j], x_j = E[j] . x + c[j]."""
    n = S.shape[1]; R = S.tocsr(); Cc = S.tocsc()
    coef = [None] * n; const = np.zeros(n); ok = np.zeros(n, bool)
    for j in range(n):
        if kept[j]: coef[j] = {j: 1.0}; ok[j] = True
        elif not np.isnan(fixed_val[j]): coef[j] = {}; const[j] = fixed_val[j]; ok[j] = True
    unknown = np.array([(~ok[R.indices[R.indptr[i]:R.indptr[i + 1]]]).sum() for i in range(R.shape[0])])
    queue = collections.deque(np.flatnonzero(unknown == 1))
    while queue:
        i = queue.popleft()
        if unknown[i] != 1: continue
        cols, vals = R.indices[R.indptr[i]:R.indptr[i + 1]], R.data[R.indptr[i]:R.indptr[i + 1]]
        jj = [(c_, v) for c_, v in zip(cols, vals) if not ok[c_]]
        if len(jj) != 1: continue
        j, aj = jj[0]
        e = collections.defaultdict(float); c0 = 0.0
        for k, ak in zip(cols, vals):
            if k == j: continue
            f = -ak / aj; c0 += f * const[k]
            for m, w in coef[k].items(): e[m] += f * w
        big = max((abs(w) for w in e.values()), default=0.0)
        coef[j] = {m: w for m, w in e.items() if abs(w) > DROP * big}; const[j] = c0; ok[j] = True
        for r in Cc.indices[Cc.indptr[j]:Cc.indptr[j + 1]]:
            unknown[r] -= 1
            if unknown[r] == 1: queue.append(r)
    rows, cols, vals = [], [], []
    for j in np.flatnonzero(ok):
        for m, w in coef[j].items(): rows.append(j); cols.append(m); vals.append(w)
    E = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return E, const, ok
