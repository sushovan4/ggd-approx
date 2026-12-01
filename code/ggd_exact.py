"""
Exact geometric graph distance (GGD, as defined in arXiv:2209.12869) as a 0-1 integer program (HiGHS via scipy).

Variables: x[u,v] = 1 iff vertex u of G is matched to v of H; y[e,f,o] = 1 iff edge e of G is
matched to edge f of H in orientation o. Constraints: each vertex matched at most once; y <= the
two x's of its endpoints; each edge matched at most once. Objective:
    sum C_V|u-v| x[u,v] + sum_e C_E|e| (1 - sum y[e,.]) + sum_f C_E|f| (1 - sum y[.,f])
    + sum C_E ||e|-|f|| y[e,f,o].
Setting y = 1 whenever the endpoints are matched to the endpoints of f never increases the
objective (||e|-|f|| <= |e|+|f|), so the optimum equals GGD. Handles ~20 vertices in milliseconds;
the brute force in ggd.py is the reference for small graphs.
"""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix


def ggd_ilp(VG, EG, VH, EH, CV=1.0, CE=1.0):
    VG, VH = np.asarray(VG, float), np.asarray(VH, float)
    n, m = len(VG), len(VH)
    EG, EH = [tuple(e) for e in EG], [tuple(f) for f in EH]
    lenG = np.array([np.linalg.norm(VG[a] - VG[b]) for a, b in EG])
    lenH = np.array([np.linalg.norm(VH[c] - VH[d]) for c, d in EH])
    if n == 0 or m == 0:
        return CE * (lenG.sum() + lenH.sum()), {}
    nx_, ny = n * m, 2 * len(EG) * len(EH)
    X = lambda u, v: u * m + v
    Y = lambda i, k, o: nx_ + 2 * (i * len(EH) + k) + o
    c = np.zeros(nx_ + ny)
    for u in range(n):
        for v in range(m):
            c[X(u, v)] = CV * np.linalg.norm(VG[u] - VH[v])
    const = CE * (lenG.sum() + lenH.sum())
    for i in range(len(EG)):
        for k in range(len(EH)):
            for o in (0, 1):
                c[Y(i, k, o)] = CE * abs(lenG[i] - lenH[k]) - CE * lenG[i] - CE * lenH[k]
    rows, lo, hi = [], [], []
    A = lil_matrix((n + m + 4 * len(EG) * len(EH) + len(EG) + len(EH), nx_ + ny))
    r = 0
    for u in range(n):                                   # each vertex of G at most once
        for v in range(m): A[r, X(u, v)] = 1
        lo.append(-np.inf); hi.append(1); r += 1
    for v in range(m):                                   # each vertex of H at most once
        for u in range(n): A[r, X(u, v)] = 1
        lo.append(-np.inf); hi.append(1); r += 1
    for i, (a, b) in enumerate(EG):                      # y <= x at both endpoints
        for k, (cc, d) in enumerate(EH):
            for o, (p, q) in enumerate(((cc, d), (d, cc))):
                for (uu, vv) in ((a, p), (b, q)):
                    A[r, Y(i, k, o)] = 1; A[r, X(uu, vv)] = -1
                    lo.append(-np.inf); hi.append(0); r += 1
    for i in range(len(EG)):                             # each edge matched at most once
        for k in range(len(EH)):
            A[r, Y(i, k, 0)] = 1; A[r, Y(i, k, 1)] = 1
        lo.append(-np.inf); hi.append(1); r += 1
    for k in range(len(EH)):
        for i in range(len(EG)):
            A[r, Y(i, k, 0)] = 1; A[r, Y(i, k, 1)] = 1
        lo.append(-np.inf); hi.append(1); r += 1
    res = milp(c, constraints=LinearConstraint(A.tocsr()[:r], lo, hi),
               integrality=np.ones(nx_ + ny), bounds=Bounds(0, 1))
    if res.status != 0:
        raise RuntimeError(res.message)
    pi = {u: v for u in range(n) for v in range(m) if res.x[X(u, v)] > 0.5}
    return float(res.fun + const), pi


if __name__ == "__main__":
    from toy_geometric_graphs import path, cycle, y_graph
    from ggd import ggd
    from ggd_bounds import random_graph, perturb
    P, C, Y = path(5), cycle(6), y_graph()
    for (a, A), (b, B) in [(("P5", P), ("C6", C)), (("P5", P), ("Y", Y)), (("C6", C), ("Y", Y))]:
        print(a, b, round(ggd_ilp(A.V, A.E, B.V, B.E)[0], 6), round(ggd(A, B)[0], 6))
    rng = np.random.default_rng(1); bad = 0
    for t in range(200):
        G = random_graph(rng, rng.integers(2, 7), 1.0, 4.0, 3)
        H = perturb(G, rng, eps=rng.choice([0.1, 0.5]), s=1.0, Delta=3, p_edge=0.3)
        CV, CE = rng.choice([1.0, 4.0]), 1.0
        a, b = ggd_ilp(G.V, G.E, H.V, H.E, CV, CE)[0], ggd(G, H, CV, CE)[0]
        if abs(a - b) > 1e-6: bad += 1; print("MISMATCH", a, b)
    print("random checks: mismatches", bad)
