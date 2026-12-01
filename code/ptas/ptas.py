"""
Literal implementation of Algorithm 1 ("PTAS for GGD on G_{Delta,s,L}", Theorem thm:B) of
papers/ggd-approx/main.tex, written from the text of the paper only (Sections 2, 4, 5 and the
appendix "Omitted material of Section 5").  Python 3, numpy only.

    pi, cost = ptas(G, H, C_V, C_E, eps)

G, H are geometric graphs: objects with attributes V (n x d array) and E (list of index pairs), or
pairs (V, E).  The result pi is a dict {u: v} of the matched vertices (u in V^G, v in V^H); vertices
of G that are absent are sent to the dummy vertex.

Notation follows the paper:
    Delta, s, L    class parameters (maximum degree, minimum separation, maximum edge length)
    r   = 2 Delta C_E L / C_V                        (Lemma lem:local)
    Q   = (1 + 2r/s)^d                               (Lemma lem:local)
    nu  = min{C_V s/(4 Delta), C_E s}                (proof of Theorem thm:A)
    rho = max{L, 2r}                                 (Section 5)
    w   = rho/2,  lam = Delta nu + 4 Delta C_E L     (Section 5)
    K   = 2 if d = 1, else the smallest even integer >= 4 (d-1) lam / (nu eps);  A = K w
Everything that is not in the paper (tolerances for floating point, the optional memoization of
identical shifts, the optional overrides used by the tests) is marked "NOT IN THE PAPER".
"""
from dataclasses import dataclass
import math
import numpy as np

EPS = -1            # the dummy vertex epsilon_V inside the tables of the sweep
TOL = 1e-9          # NOT IN THE PAPER: floating-point slack for the closed conditions "<= r", ">= x1 - rho"


class StateBlowup(Exception):
    """The sweep would keep more labellings of a window than `state_cap` (NOT IN THE PAPER)."""


# --------------------------------------------------------------------------------------------
# graphs, class parameters, the paper's constants
# --------------------------------------------------------------------------------------------
def as_graph(G):
    V, E = (G.V, G.E) if hasattr(G, "V") else G
    V = np.asarray(V, float)
    if V.ndim == 1:
        V = V[:, None]
    return V, [(int(a), int(b)) for a, b in E]


def degrees(n, E):
    deg = np.zeros(n, int)
    for a, b in E:
        deg[a] += 1
        deg[b] += 1
    return deg


def min_separation(V):
    if len(V) < 2:
        return math.inf
    D = np.linalg.norm(V[:, None] - V[None], axis=2)
    np.fill_diagonal(D, np.inf)
    return float(D.min())


def class_parameters(G, H):
    """The tightest (Delta, s, L) with G, H in G_{Delta,s,L}: maximum degree, minimum separation
    within either graph, maximum edge length."""
    out_D, out_s, out_L = 0, math.inf, 0.0
    for X in (G, H):
        V, E = as_graph(X)
        if len(V):
            out_D = max(out_D, int(degrees(len(V), E).max()))
        out_s = min(out_s, min_separation(V))
        for a, b in E:
            out_L = max(out_L, float(np.linalg.norm(V[a] - V[b])))
    return out_D, out_s, out_L


@dataclass
class Params:
    d: int
    Delta: int
    s: float
    L: float
    CV: float
    CE: float
    eps: float
    r: float
    Q: float
    nu: float
    rho: float
    w: float
    lam: float
    K: int            # the K that is used (K_paper unless overridden)
    K_paper: int      # the K of the paper
    A: float          # K w (None for d = 1)


def paper_parameters(d, Delta, s, L, CV, CE, eps, K=None):
    r = 2 * Delta * CE * L / CV
    Q = (1 + 2 * r / s) ** d
    nu = min(CV * s / (4 * Delta), CE * s)
    rho = max(L, 2 * r)
    w = rho / 2
    lam = Delta * nu + 4 * Delta * CE * L
    if d == 1:
        K_paper = 2
    else:
        K_paper = 2 * math.ceil(4 * (d - 1) * lam / (nu * eps) / 2)   # smallest even integer >= ...
    K_used = K_paper if K is None else int(K)       # an override is NOT IN THE PAPER
    A = None if d == 1 else K_used * w
    return Params(d, Delta, s, L, CV, CE, eps, r, Q, nu, rho, w, lam, K_used, K_paper, A)


# --------------------------------------------------------------------------------------------
# cost of a matching (Definition def:ggd), local cost, identity (eq:costid)
# --------------------------------------------------------------------------------------------
def matching_cost(G, H, pi, CV, CE):
    """Cost(pi) by Definition def:ggd.  pi: list with pi[u] in {None, v}, or dict {u: v}."""
    VG, EG = as_graph(G)
    VH, EH = as_graph(H)
    pi = as_list(pi, len(VG))
    c = sum(CV * np.linalg.norm(VG[u] - VH[v]) for u, v in enumerate(pi) if v is not None)
    lenH = {frozenset(f): float(np.linalg.norm(VH[f[0]] - VH[f[1]])) for f in EH}
    hit = set()
    for a, b in EG:
        le = float(np.linalg.norm(VG[a] - VG[b]))
        f = frozenset((pi[a], pi[b])) if pi[a] is not None and pi[b] is not None else None
        if f is not None and f in lenH:
            c += CE * abs(le - lenH[f])
            hit.add(f)
        else:
            c += CE * le
    c += sum(CE * l for f, l in lenH.items() if f not in hit)
    return float(c)


def as_list(pi, n):
    if isinstance(pi, dict):
        return [pi.get(u) for u in range(n)]
    return [None if v is None or v == EPS else int(v) for v in pi]


def is_matching(pi, nH):
    """pi (list) is injective on the vertices it matches and maps into V^H."""
    img = [v for v in pi if v is not None]
    return len(img) == len(set(img)) and all(0 <= v < nH for v in img)


def local_cost(G, H, pi, u, CV, CE):
    """ell_pi(u) of the appendix (Localized cost)."""
    VG, EG = as_graph(G)
    VH, EH = as_graph(H)
    pi = as_list(pi, len(VG))
    deg = degrees(len(VG), EG)
    lenH = {frozenset(f): float(np.linalg.norm(VH[f[0]] - VH[f[1]])) for f in EH}
    c = CV * np.linalg.norm(VG[u] - VH[pi[u]]) if pi[u] is not None else 0.0
    for a, b in EG:
        if u not in (a, b):
            continue
        y = b if a == u else a
        le = float(np.linalg.norm(VG[a] - VG[b]))
        f = frozenset((pi[a], pi[b])) if pi[a] is not None and pi[b] is not None else None
        c += CE * abs(le - lenH[f]) if (f is not None and f in lenH) else CE * le
        if pi[y] is not None:
            c += CV * np.linalg.norm(VG[y] - VH[pi[y]]) / deg[y]
    return float(c)


def cost_identity(G, H, pi, CV, CE):
    """Right-hand side of (eq:costid): C_E vol(H) + sum kappa_u(pi(u)) + sum phi_e(pi(u), pi(y))."""
    VG, EG = as_graph(G)
    VH, EH = as_graph(H)
    pi = as_list(pi, len(VG))
    lenH = {frozenset(f): float(np.linalg.norm(VH[f[0]] - VH[f[1]])) for f in EH}
    c = CE * sum(lenH.values())
    c += sum(CV * np.linalg.norm(VG[u] - VH[v]) for u, v in enumerate(pi) if v is not None)
    for a, b in EG:
        le = float(np.linalg.norm(VG[a] - VG[b]))
        f = frozenset((pi[a], pi[b])) if pi[a] is not None and pi[b] is not None else None
        c += (CE * abs(le - lenH[f]) - CE * lenH[f]) if (f is not None and f in lenH) else CE * le
    return float(c)


# --------------------------------------------------------------------------------------------
# Section 4: t(e), good edges, the matching pi_0 = F
# --------------------------------------------------------------------------------------------
def relaxed_edge_costs(G, H, CV, CE):
    """For every e = (a, b) in E^G: t(e) = min_f c(e, f) (eq:c, eq:lbsum), an edge f(e) attaining
    it and the orientation attaining the minimum, as the pair (image of a, image of b)."""
    VG, EG = as_graph(G)
    VH, EH = as_graph(H)
    deg = degrees(len(VG), EG)
    t, img = [], []
    if not EH:
        return [math.inf] * len(EG), [None] * len(EG)
    D = np.linalg.norm(VG[:, None] - VH[None], axis=2)
    c_, d_ = np.array([f[0] for f in EH]), np.array([f[1] for f in EH])
    lenH = np.linalg.norm(VH[c_] - VH[d_], axis=1)
    for a, b in EG:
        le = np.linalg.norm(VG[a] - VG[b])
        dl = CE * np.abs(le - lenH)
        o0 = dl + CV * (D[a, c_] / deg[a] + D[b, d_] / deg[b])
        o1 = dl + CV * (D[a, d_] / deg[a] + D[b, c_] / deg[b])
        k0, k1 = int(np.argmin(o0)), int(np.argmin(o1))
        if o0[k0] <= o1[k1]:
            t.append(float(o0[k0])); img.append((int(c_[k0]), int(d_[k0])))
        else:
            t.append(float(o1[k1])); img.append((int(d_[k1]), int(c_[k1])))
    return t, img


def forced_assignment(G, H, CV, CE, nu):
    """The good edges (t(e) < nu) and the matching pi_0 they induce (Step 1 of the proof of
    Theorem thm:A); F(u) = pi_0(u), None for the dummy vertex.
    Returns (F, good, t, issues); `issues` lists every place where Step 1 would fail (two good
    edges at u disagreeing on v(u, e), or pi_0 not injective).  It is empty if the paper is right."""
    VG, EG = as_graph(G)
    t, img = relaxed_edge_costs(G, H, CV, CE)
    good = [te < nu for te in t]
    F, issues = [None] * len(VG), []
    for (a, b), g, im in zip(EG, good, img):
        if not g:
            continue
        for u, v in ((a, im[0]), (b, im[1])):
            if F[u] is not None and F[u] != v:
                issues.append(("good edges disagree at", u, F[u], v))
            F[u] = v
    img_ = [v for v in F if v is not None]
    if len(img_) != len(set(img_)):
        issues.append(("pi_0 not injective",))
    return F, good, t, issues


# --------------------------------------------------------------------------------------------
# Section 5: boundaries and columns
# --------------------------------------------------------------------------------------------
def boundary_and_columns(VG, j, P, strip="centered"):
    """For the shift j: the mask of the vertices of G in the boundary  partial_j  and, for the other
    vertices, an identifier of their column.

    strip = "centered" (the reading used): x is in partial_j iff, for some i in {2..d}, x_i - 2wj is
        congruent modulo A to a number in [-w, w), i.e. the strips are [2wj - w, 2wj + w) + A Z.
    strip = "literal_mod": the remainder (x_i - 2wj) mod A is taken in [0, A), so that the
        condition "in [-w, w)" reads "in [0, w)".  Implemented only to show what this reading does.
    """
    n, d = VG.shape
    if d == 1:
        return np.zeros(n, bool), [()] * n
    X = VG[:, 1:]
    if strip == "centered":
        c = X - 2 * P.w * j + P.w
        q = np.floor(c / P.A)
        rem = c - q * P.A
        inb = (rem < 2 * P.w).any(axis=1)
    elif strip == "literal_mod":
        c = X - 2 * P.w * j
        q = np.floor(c / P.A)
        rem = c - q * P.A
        inb = (rem < P.w).any(axis=1)
    else:
        raise ValueError(strip)
    col = [None if inb[u] else tuple(int(z) for z in q[u]) for u in range(n)]
    return inb, col


# --------------------------------------------------------------------------------------------
# the sweep of one column
# --------------------------------------------------------------------------------------------
def sweep_column(order, x1, cand, base, back_edges, phi, rho, state_cap):
    """Sweep the vertices `order` (sorted by x1) of one column.

    After the vertex u_i has been swept the table holds, for every injective labelling of the
    window {u_k : k <= i, x1(u_k) >= x1(u_i) - rho} with labels in cand[u_k], the minimum over the
    labellings of the vertices swept so far that extend it of the terms of (eq:costid) among these
    vertices:  base[u][a] (= kappa_u(a) plus the terms phi_e(a, F(y)) of the edges to boundary
    vertices y, which depend on the label of u only) and phi_e for the edges with both ends swept.

    Returns (labels, value, stats).  stats["edge_out_of_window"] counts edges whose earlier endpoint
    has left the window when the later one is swept (the paper says there are none); such a term
    is NOT added, so that the discrepancy shows in the comparison with Cost.
    """
    table = {(): 0.0}
    parents, window = [], []
    stats = {"max_states": 1, "max_window": 0, "edge_out_of_window": 0}
    for u in order:
        keep = [k for k, y in enumerate(window) if x1[y] >= x1[u] - rho - TOL]
        new_window = [window[k] for k in keep]
        pos = {y: k for k, y in enumerate(new_window)}
        if len(keep) == len(window):
            proj = {key: (c, key) for key, c in table.items()}
        else:                                   # minimize over the labels of the vertices that leave
            proj = {}
            for key, c in table.items():
                nk = tuple(key[k] for k in keep)
                if nk not in proj or c < proj[nk][0]:
                    proj[nk] = (c, key)
        terms = []
        for y, e in back_edges[u]:
            if y in pos:
                terms.append((pos[y], e))
            else:
                stats["edge_out_of_window"] += 1
        new, par = {}, {}
        bu = base[u]
        for nk, (c, pk) in proj.items():
            for a in cand[u]:
                if a != EPS and a in nk:        # injectivity within the window
                    continue
                c2 = c + bu[a]
                for k, e in terms:
                    c2 += phi(e, nk[k], a)
                key2 = nk + (a,)
                new[key2] = c2
                par[key2] = pk
            if len(new) > state_cap:
                raise StateBlowup(len(new))
        table = new
        parents.append(par)
        window = new_window + [u]
        stats["max_states"] = max(stats["max_states"], len(table))
        stats["max_window"] = max(stats["max_window"], len(window))
    key = min(table, key=table.get)
    value = table[key]
    labels = {}
    for i in range(len(order) - 1, -1, -1):
        labels[order[i]] = key[-1]
        key = parents[i][key]
    return labels, value, stats


# --------------------------------------------------------------------------------------------
# Algorithm 1
# --------------------------------------------------------------------------------------------
def ptas(G, H, C_V, C_E, eps, *, K=None, class_params=None, strip="centered", memoize=True,
         state_cap=400_000, full_output=False, boundary_edge_terms=True):
    """Algorithm 1 of the paper.  Returns (pi, cost), pi a dict {u: v} of the matched vertices.

    Keyword arguments (all NOT IN THE PAPER; the defaults give the algorithm of the paper):
      K            use this even K (hence K/2 shifts and A = K w) instead of the paper's K
      class_params (Delta, s, L) to use instead of the tightest ones of the input
      strip        reading of the definition of the boundary, see boundary_and_columns
      memoize      shifts with the same boundary set and the same partition into columns give the
                   same subproblem; solve it once (changes nothing in the output)
      state_cap    raise StateBlowup if a table of the sweep exceeds this many labellings
      full_output  also return a dict with the parameters, F, and the result of every shift
      boundary_edge_terms  True (the reading used, from the paragraph "Decomposition" of the
                   appendix): the sweep of a column also counts the terms phi_e(pi(y), F(u)) of the
                   edges joining a vertex y of the column to a boundary vertex u.  False: the reading
                   of line 5 of Algorithm 1 alone ("the terms of (eq:costid) among the vertices
                   swept so far"), which leaves these terms out.  Only to show what it does.
    """
    VG, EG = as_graph(G)
    VH, EH = as_graph(H)
    nG, nH, d = len(VG), len(VH), VG.shape[1]
    Delta, s, L = class_params if class_params is not None else class_parameters(G, H)
    P = paper_parameters(d, Delta, s, L, C_V, C_E, eps, K)

    # line 1: good edges, pi_0, F
    F, good, t, issues = forced_assignment((VG, EG), (VH, EH), C_V, C_E, P.nu)

    # tables for the terms of (eq:costid)
    DGH = np.linalg.norm(VG[:, None] - VH[None], axis=2) if nH else np.zeros((nG, 0))
    lenG = [float(np.linalg.norm(VG[a] - VG[b])) for a, b in EG]
    lenH = {}
    for c, e in EH:
        l = float(np.linalg.norm(VH[c] - VH[e]))
        lenH[(c, e)] = l
        lenH[(e, c)] = l
    volH = sum(lenH.values()) / 2

    def phi(e, a, b):
        lf = lenH.get((a, b))
        if lf is None:
            return C_E * lenG[e]
        return C_E * abs(lenG[e] - lf) - C_E * lf

    ball = [[v for v in range(nH) if DGH[u, v] <= P.r + TOL] for u in range(nG)]   # V^H in B(u)
    adj = [[] for _ in range(nG)]
    for e, (a, b) in enumerate(EG):
        adj[a].append((b, e))
        adj[b].append((a, e))
    x1 = VG[:, 0]

    def solve_shift(inb, col):
        pi = [None] * nG
        for u in range(nG):
            if inb[u]:
                pi[u] = F[u]                                  # line 3
        Phi = {F[u] for u in range(nG) if inb[u] and F[u] is not None}
        const = C_E * volH
        for u in range(nG):
            if inb[u] and F[u] is not None:
                const += C_V * DGH[u, F[u]]
        fa = lambda u: EPS if F[u] is None else F[u]
        for e, (a, b) in enumerate(EG):
            if inb[a] and inb[b]:
                const += phi(e, fa(a), fa(b))
        columns = {}
        for u in range(nG):
            if not inb[u]:
                columns.setdefault(col[u], []).append(u)
        diag = {"max_states": 1, "max_window": 0, "edge_out_of_window": 0, "edge_across_columns": 0,
                "n_columns": len(columns), "n_boundary": int(inb.sum())}
        total, col_values = const, {}
        for cid, verts in columns.items():
            order = sorted(verts, key=lambda u: (x1[u], u))
            rank = {u: i for i, u in enumerate(order)}
            cand, base, back = {}, {}, {}
            for u in order:
                cand[u] = [v for v in ball[u] if v not in Phi] + [EPS]
                b = {}
                for a in cand[u]:
                    c = C_V * DGH[u, a] if a != EPS else 0.0
                    if boundary_edge_terms:
                        for y, e in adj[u]:
                            if inb[y]:
                                c += phi(e, a, fa(y))
                    b[a] = c
                base[u] = b
                back[u] = []
                for y, e in adj[u]:
                    if inb[y]:
                        continue
                    if y not in rank:
                        diag["edge_across_columns"] += 1      # counted from both ends
                    elif rank[y] < rank[u]:
                        back[u].append((y, e))
            labels, value, st = sweep_column(order, x1, cand, base, back, phi, P.rho, state_cap)
            for u, a in labels.items():
                pi[u] = None if a == EPS else a               # line 6
            total += value
            col_values[cid] = value
            diag["max_states"] = max(diag["max_states"], st["max_states"])
            diag["max_window"] = max(diag["max_window"], st["max_window"])
            diag["edge_out_of_window"] += st["edge_out_of_window"]
        diag["edge_across_columns"] //= 2
        return {"pi": pi, "cost": matching_cost((VG, EG), (VH, EH), pi, C_V, C_E),
                "dp_total": float(total), "const": float(const), "col_values": col_values,
                "is_matching": is_matching(pi, nH), "Phi": Phi, "diag": diag}

    cache, shifts, best = {}, [], None
    for j in range(P.K // 2):                                  # line 2
        inb, col = boundary_and_columns(VG, j, P, strip)
        key = (inb.tobytes(), tuple(col))
        if memoize and key in cache:
            res = cache[key]
        else:
            res = solve_shift(inb, col)
            cache[key] = res
        shifts.append({"j": j, "inb": inb, "col": col, "key": key, **res})
        if best is None or res["cost"] < shifts[best]["cost"]:
            best = j                                           # line 7: the pi_j of minimum cost
    out = shifts[best]
    pi = {u: v for u, v in enumerate(out["pi"]) if v is not None}
    if not full_output:
        return pi, out["cost"]
    info = {"params": P, "F": F, "good": good, "t": t, "issues": issues, "shifts": shifts,
            "best_j": best, "ball": ball, "n_distinct_shifts": len(cache)}
    return pi, out["cost"], info


if __name__ == "__main__":
    # the example of Figure fig:relax: path a-b-c against two disjoint edges; GGD = 5.47
    G = (np.array([(0., 0.), (2., 0.), (4., 0.)]), [(0, 1), (1, 2)])
    H = (np.array([(0., 0.), (2., 1.), (2., -1.), (4., 0.)]), [(0, 1), (2, 3)])
    pi, cost, info = ptas(G, H, 1.0, 1.0, 0.5, full_output=True)
    print("Figure fig:relax example:", pi, round(cost, 4), "K =", info["params"].K,
          "distinct shifts:", info["n_distinct_shifts"])
