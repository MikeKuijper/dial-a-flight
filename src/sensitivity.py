"""
A sensitivity analysis. Takes a model, and amends it just slightly to see how the optimal result evolves.
"""
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

def sensitivity(c, cons, integ, bnds, res, tol=1e-6):
    c = np.asarray(c, dtype=float)
    n = len(c)

    # Step 1: Read the variable bounds into two arrays

    if bnds is None:
        lb, ub = np.zeros(n), np.full(n, np.inf)
    else:
        if not isinstance(bnds, Bounds):
            bnds = Bounds(*bnds)

        lb = np.broadcast_to(bnds.lb, n)
        ub = np.broadcast_to(bnds.ub, n)
        
    # # Step 2: Fix the integer variables
    # integ = np.zeros(n) if integ is None else np.broadcast_to(integ, n)
    # is_int = integ == 1
    # x_int = np.round(res.x[is_int])

    # # set variable at integer number by making ub and lb the same
    # lb[is_int] = x_int
    # ub[is_int] = x_int

    # Step 2: get constraint matrix cl <= A @ x <= cu
    if cons is None:
        cons = []
    if isinstance(cons, LinearConstraint):
        cons = [cons]

    blocks, lows, ups = [], [], []
    for con in cons:
        Ai = sparse.csr_array(con.A)
        if Ai.shape[1] != n:
            raise ValueError(f"constraint has {Ai.shape[1]} columns, expected {n}")
        mi = Ai.shape[0]
        blocks.append(Ai)
        lows.append(np.broadcast_to(np.asarray(con.lb, dtype=float), (mi,)))
        ups.append(np.broadcast_to(np.asarray(con.ub, dtype=float), (mi,)))

    if blocks:
        A = sparse.vstack(blocks, format="csr")
        cl = np.concatenate(lows)
        cu = np.concatenate(ups)
    else:
        A = sparse.csr_array((0, n))
        cl = np.zeros(0)
        cu = np.zeros(0)
    m = A.shape[0]

    # print(A)
    

    # Step 3: Sort the rows into types
    both_finite = np.isfinite(cl) & np.isfinite(cu)
    is_eq = np.zeros(m, dtype=bool)
    is_eq[both_finite] = np.isclose(cl[both_finite], cu[both_finite])
    has_up = np.isfinite(cu) & ~is_eq
    has_lo = np.isfinite(cl) & ~is_eq
     
    # Step 4: linprog inputs (A x >= cl  <=>  -A x <= -cl)
    up_idx = np.flatnonzero(has_up)
    lo_idx = np.flatnonzero(has_lo)
    eq_idx = np.flatnonzero(is_eq)
    A_ub = sparse.csr_array(sparse.vstack([A[up_idx], -A[lo_idx]], format="csr"))
    b_ub = np.concatenate([cu[up_idx], -cl[lo_idx]])
    A_eq = sparse.csr_array(A[eq_idx])
    b_eq = cu[eq_idx]

    # Step 5: solve the LP relaxation
    lp = linprog(
        c,
        A_ub=A_ub if A_ub.shape[0] > 0 else None,
        b_ub=b_ub if A_ub.shape[0] > 0 else None,
        A_eq=A_eq if A_eq.shape[0] > 0 else None,
        b_eq=b_eq if A_eq.shape[0] > 0 else None,
        bounds=np.column_stack([lb, ub]),
        method="highs",
    )
    if lp.status != 0:
        raise RuntimeError(f"LP relaxation failed (status {lp.status}): {lp.message}")

    # Step 6: compare with the MILP. The relaxation is a superset, so for a minimisation
    # lp.fun <= res.fun and gap >= 0. A negative gap means something is off.
    gap = None if res is None else res.fun - lp.fun
    if gap is not None and gap < -tol * max(1.0, abs(lp.fun)):
        warnings.warn(f"Negative gap ({gap:.6g}): the LP objective is worse than the "
                      "MILP objective.")

    # Step 7: map the duals back to the original rows
    shadow = np.zeros(m)
    n_up = up_idx.size
    if A_ub.shape[0] > 0:
        mu = np.asarray(lp.ineqlin.marginals, dtype=float)
        shadow[up_idx] += mu[:n_up]
        shadow[lo_idx] -= mu[n_up:]           # the -1 flips the sign of the dual
    if A_eq.shape[0] > 0:
        shadow[eq_idx] += np.asarray(lp.eqlin.marginals, dtype=float)

    # Step 8: extras
    x = lp.x
    Ax = A @ x
    slack_lo = Ax - cl
    slack_up = cu - Ax
    binding = (np.abs(slack_lo) <= tol) | (np.abs(slack_up) <= tol)
    reduced_cost = np.asarray(lp.lower.marginals) + np.asarray(lp.upper.marginals)

    return {
        "x": x,
        "objective": lp.fun,
        "gap": gap,
        "shadow": shadow,
        "slack_lo": slack_lo,
        "slack_up": slack_up,
        "binding": binding,
        "reduced_cost": reduced_cost,
    }
 
