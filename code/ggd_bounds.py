"""
Polynomial-time lower bound on the geometric graph distance (GGD), checked against exact GGD.

For an edge e = (u1,u2) of G and f = (v1,v2) of H put
    c(e,f) = C_E | |e| - |f| | + C_V min over orientations ( |u1-v1|/deg(u1) + |u2-v2|/deg(u2) ),
and
    LB_G(G,H) = sum_{e in E_G} min( C_E|e|, min_{f in E_H} c(e,f) ),   d_LB = max(LB_G, LB_H).
Lemma: GGD(G,H) >= d_LB(G,H).  (Each matched vertex u pays C_V|u-pi(u)|, shared among its <= deg(u)
incident edges; each unmatched edge pays C_E|e|; unmatched edges of H are dropped.)
Cost O(|E_G||E_H|).  Run: python experiments/distances/ggd_bounds.py
"""
import numpy as np
from toy_geometric_graphs import path, cycle, y_graph, GeometricGraph
from ggd import ggd


def _deg(G):
    d = np.zeros(len(G.V), int)
    for i, j in G.E:
        d[i] += 1; d[j] += 1
    return d


def lb_directed(G, H, CV=1.0, CE=1.0):
    dG, L = _deg(G), lambda X, i, j: np.linalg.norm(X.V[i] - X.V[j])
    tot = 0.0
    for a, b in G.E:
        best = CE * L(G, a, b)
        for c, d in H.E:
            dl = CE * abs(L(G, a, b) - L(H, c, d))
            s1 = np.linalg.norm(G.V[a] - H.V[c]) / dG[a] + np.linalg.norm(G.V[b] - H.V[d]) / dG[b]
            s2 = np.linalg.norm(G.V[a] - H.V[d]) / dG[a] + np.linalg.norm(G.V[b] - H.V[c]) / dG[b]
            best = min(best, dl + CV * min(s1, s2))
        tot += best
    return tot


def d_lb(G, H, CV=1.0, CE=1.0):
    return max(lb_directed(G, H, CV, CE), lb_directed(H, G, CV, CE))


if __name__ == "__main__":
    P, C, Y = path(5), cycle(6), y_graph()
    print("pair            d_LB      GGD    GGD/d_LB")
    for (a, A), (b, B) in [(("P5", P), ("C6", C)), (("P5", P), ("Y", Y)), (("C6", C), ("Y", Y))]:
        lb, g = d_lb(A, B), ggd(A, B)[0]
        print(f"{a:>3} vs {b:<3}   {lb:8.3f} {g:8.3f} {g/lb:8.2f}")
    # Separation example: G = path a-b-c; H = same a,b,c plus b' at distance eps from b,
    # edges (a,b) and (b',c).  d_LB -> 0 as eps -> 0, GGD stays ~ 2.
    print("\nseparation example (vertex b' at distance eps from b):")
    for eps in (0.5, 0.1, 0.01, 0.001):
        G = GeometricGraph(np.array([(0., 0.), (1., 0.), (2., 0.)]), [(0, 1), (1, 2)])
        H = GeometricGraph(np.array([(0., 0.), (1., 0.), (2., 0.), (1., eps)]), [(0, 1), (3, 2)])
        lb, (g, pi) = d_lb(G, H), ggd(G, H)
        print(f"  eps={eps:<6} d_LB={lb:.4f}  GGD={g:.4f}  ratio={g/lb:8.1f}  matching={pi}")


# ---- constructive upper bound from the good edges (proof of the target theorem) ----
def nearest(G, H, CV=1.0, CE=1.0):
    """For each edge e of G: (t(e), index of nearest f, orientation) where t = min_f c(e,f)."""
    dG, L = _deg(G), lambda X, i, j: np.linalg.norm(X.V[i] - X.V[j])
    out = []
    for a, b in G.E:
        best = (np.inf, None, None)
        for k, (c, d) in enumerate(H.E):
            dl = CE * abs(L(G, a, b) - L(H, c, d))
            s1 = dl + CV * (np.linalg.norm(G.V[a] - H.V[c]) / dG[a] + np.linalg.norm(G.V[b] - H.V[d]) / dG[b])
            s2 = dl + CV * (np.linalg.norm(G.V[a] - H.V[d]) / dG[a] + np.linalg.norm(G.V[b] - H.V[c]) / dG[b])
            if s1 < best[0]: best = (s1, k, 0)
            if s2 < best[0]: best = (s2, k, 1)
        out.append(best)
    return out


def good_matching(G, H, tau, CV=1.0, CE=1.0):
    """Partial bijection induced by edges with t(e) < tau. Returns (pi, consistent)."""
    pi = {}
    for (a, b), (t, k, o) in zip(G.E, nearest(G, H, CV, CE)):
        if t >= tau: continue
        c, d = H.E[k]
        for u, v in ((a, c), (b, d)) if o == 0 else ((a, d), (b, c)):
            if pi.get(u, v) != v: return pi, False
            pi[u] = v
    if len(set(pi.values())) != len(pi): return pi, False
    return pi, True


def separation(G):
    D = np.linalg.norm(G.V[:, None] - G.V[None], axis=2); np.fill_diagonal(D, np.inf)
    return D.min() if len(G.V) > 1 else np.inf


def random_graph(rng, n, s, box, Delta):
    while True:                                           # rejection-sample separated vertices
        V = rng.uniform(0, box, (n, 2))
        D = np.linalg.norm(V[:, None] - V[None], axis=2); np.fill_diagonal(D, np.inf)
        if D.min() >= s: break
    E, deg = [], np.zeros(n, int)
    for i, j in rng.permutation([(i, j) for i in range(n) for j in range(i + 1, n)]):
        if deg[i] < Delta and deg[j] < Delta and rng.random() < 0.5:
            E.append((int(i), int(j))); deg[i] += 1; deg[j] += 1
    return GeometricGraph(V, E)


def perturb(G, rng, eps, s, Delta, p_edge):
    while True:
        V = G.V + rng.uniform(-eps, eps, G.V.shape)
        H = GeometricGraph(V, list(G.E))
        if separation(H) >= s: break
    E = [e for e in H.E if rng.random() > p_edge]       # drop some edges, add a few
    deg = np.zeros(len(V), int)
    for i, j in E: deg[i] += 1; deg[j] += 1
    for _ in range(3):
        i, j = rng.integers(len(V), size=2)
        if i != j and (int(i), int(j)) not in E and (int(j), int(i)) not in E and deg[i] < Delta and deg[j] < Delta and rng.random() < p_edge:
            E.append((int(i), int(j))); deg[i] += 1; deg[j] += 1
    return GeometricGraph(V, E)


if __name__ == "__main__":
    from ggd import matching_cost
    rng = np.random.default_rng(0)
    Delta, s, box = 3, 1.0, 4.0
    print("\nrandom separated instances (C_V = C_E = 1): checks of Lemma 1 and of the constructive matching")
    worst_lb, worst_ub, viol = 0, 0, 0
    for trial in range(300):
        G = random_graph(rng, rng.integers(3, 7), s, box, Delta)
        H = perturb(G, rng, eps=rng.choice([0.02, 0.1, 0.3]), s=s, Delta=Delta, p_edge=rng.choice([0.0, 0.2]))
        if not G.E or not H.E: continue
        L = max(max(np.linalg.norm(X.V[i] - X.V[j]) for i, j in X.E) for X in (G, H))
        tau = min(s / (4 * Delta), s)
        lb, (g, _) = d_lb(G, H), ggd(G, H)
        pi, ok = good_matching(G, H, tau)
        if not ok: viol += 1; continue
        ub = matching_cost(G, H, pi)
        c = Delta + 3 * max(4 * Delta * L / s, L / s)
        if lb > g + 1e-9: print("LEMMA VIOLATED", lb, g)
        if ub < g - 1e-9: print("UB < GGD ??", ub, g)
        worst_lb = max(worst_lb, g / lb if lb > 0 else 1); worst_ub = max(worst_ub, ub / lb if lb > 0 else 1)
        if ub > c * lb + 1e-9: print("THEOREM CONSTANT VIOLATED", ub, c * lb)
    print(f"  inconsistent good-matchings: {viol}   worst GGD/d_LB: {worst_lb:.2f}   worst Cost(pi_good)/d_LB: {worst_ub:.2f}")
