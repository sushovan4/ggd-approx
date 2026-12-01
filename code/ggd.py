"""
Exact geometric graph distance (GGD, as defined in arXiv:2209.12869, Defs. 11--13) by brute
force over all inexact matchings (partial bijections V_G -> V_H). Exponential; for the chapter's
small worked examples only (GGD is NP-hard).

Cost of a matching pi (C_V, C_E > 0):
  sum over matched vertices u      C_V |u - pi(u)|
  sum over matched edges e         C_E | |e| - |pi(e)| |    (both endpoints matched, images adjacent)
  sum over unmatched edges of G    C_E |e|
  sum over unmatched edges of H    C_E |f|
Unmatched vertices are free. GED is then bracketed by GGD <= GED <= (1 + Delta C_E/C_V) GGD
(arXiv:2209.12869, Prop. 18), Delta the maximum degree of the two graphs.

Run: python experiments/distances/ggd.py
"""
import numpy as np
from toy_geometric_graphs import path, cycle, y_graph, GeometricGraph


def _edges(G):
    return {frozenset(e) for e in G.E}


def matching_cost(G, H, pi, CV=1.0, CE=1.0):
    """pi: dict {i in V_G: j in V_H} (a partial injection)."""
    EG, EH = _edges(G), _edges(H)
    L = lambda X, e: float(np.linalg.norm(X.V[min(e)] - X.V[max(e)])) if len(e) == 2 else 0.0
    c = sum(CV * np.linalg.norm(G.V[i] - H.V[j]) for i, j in pi.items())
    hit = set()
    for e in EG:
        a, b = tuple(e)
        f = frozenset((pi[a], pi[b])) if a in pi and b in pi else None
        if f is not None and f in EH:
            c += CE * abs(L(G, e) - L(H, f)); hit.add(f)
        else:
            c += CE * L(G, e)
    c += sum(CE * L(H, f) for f in EH - hit)
    return float(c)


def partial_injections(n, m):
    def rec(i, used, cur):
        if i == n:
            yield dict(cur); return
        yield from rec(i + 1, used, cur)                       # i unmatched
        for j in range(m):
            if j not in used:
                cur[i] = j; yield from rec(i + 1, used | {j}, cur); del cur[i]
    yield from rec(0, frozenset(), {})


def ggd(G, H, CV=1.0, CE=1.0):
    best, arg = np.inf, None
    for pi in partial_injections(len(G.V), len(H.V)):
        c = matching_cost(G, H, pi, CV, CE)
        if c < best: best, arg = c, pi
    return best, arg


def max_degree(G):
    deg = np.zeros(len(G.V), int)
    for i, j in G.E: deg[i] += 1; deg[j] += 1
    return int(deg.max()) if len(deg) else 0


if __name__ == "__main__":
    P, C, Y = path(5), cycle(6), y_graph()
    S = GeometricGraph(np.array([(0.0, 0.0), (4.0, 0.0)]), [(0, 1)])   # one segment, same image as P5
    print("GGD (C_V = C_E = 1), optimal matching, and the GED bracket [GGD, (1+Delta) GGD]:")
    for (a, A), (b, B) in [(("P5", P), ("C6", C)), (("P5", P), ("Y", Y)), (("C6", C), ("Y", Y)), (("P5", P), ("S", S))]:
        d, pi = ggd(A, B)
        D = max(max_degree(A), max_degree(B))
        print(f"  {a} vs {b}: GGD = {d:.3f}  pi = {pi}  GED in [{d:.3f}, {(1 + D) * d:.3f}] (Delta = {D})")
