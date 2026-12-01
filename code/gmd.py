"""
Graph Mover's Distance, as defined in arXiv:2306.02133, Sec. 3.2.

Ordered graphs G (m vertices), H (n vertices). Vertex i of G carries
  - its position u_i, and
  - the row E^G_i in R^m of incident edge lengths INDEXED BY VERTEX ORDER
    (entry k = |u_i u_k| if that edge exists, else 0).
EMD instance: suppliers u_1..u_m (weight 1) + dummy (weight n); consumers
v_1..v_n (weight 1) + dummy (weight m). Ground cost (p = min(m, n)):
  d_ij      = C_V |u_i - v_j| + C_E || E^G_i[:p] - E^H_j[:p] ||_1
  d_{m+1,j} = C_E ||E^H_j||_1,   d_{i,n+1} = C_E ||E^G_i||_1,   d_{m+1,n+1} = 0.
A pseudo-metric on ORDERED geometric graphs; O(n^3). It compares positions in
place (not modulo rigid motion) and depends on the vertex order.
"""
import numpy as np
import ot
from scipy.spatial.distance import cdist


def length_matrix(V, E):
    m = len(V)
    L = np.zeros((m, m))
    for i, j in E:
        L[i, j] = L[j, i] = np.linalg.norm(V[i] - V[j])
    return L


def gmd_cost_matrix(V1, E1, V2, E2, CV=1.0, CE=1.0):
    m, n = len(V1), len(V2)
    p = min(m, n)
    L1, L2 = length_matrix(V1, E1), length_matrix(V2, E2)
    D = np.zeros((m + 1, n + 1))
    D[:m, :n] = (CV * cdist(V1, V2)
                 + CE * cdist(L1[:, :p], L2[:, :p], metric="cityblock"))
    D[m, :n] = CE * L2.sum(axis=1)
    D[:m, n] = CE * L1.sum(axis=1)
    return D


def gmd(V1, E1, V2, E2, CV=1.0, CE=1.0):
    m, n = len(V1), len(V2)
    a = np.r_[np.ones(m), n].astype(float)
    b = np.r_[np.ones(n), m].astype(float)
    return ot.emd2(a, b, gmd_cost_matrix(V1, E1, V2, E2, CV, CE))


if __name__ == "__main__":
    from toy_geometric_graphs import path, cycle, y_graph
    gs = {"P5": path(5), "C6": cycle(6), "Y": y_graph()}
    names = list(gs)
    print("GMD (C_V = C_E = 1), ordered as given:")
    for x in names:
        print(f"  {x:>3}: " + "  ".join(
            f"{gmd(gs[x].V, gs[x].E, gs[y].V, gs[y].E):8.3f}" for y in names))
    G = gs["C6"]
    perm = np.array([1, 2, 3, 4, 5, 0])   # relabel vertices: same graph, new order
    inv = np.argsort(perm)
    V2 = G.V[perm]; E2 = [(int(inv[i]), int(inv[j])) for i, j in G.E]
    print(f"\nC6 vs. relabelled C6 (same graph, different order): "
          f"{gmd(G.V, G.E, V2, E2):.3f}   <- order dependence")
