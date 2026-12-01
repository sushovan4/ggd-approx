"""Shared helpers for the IAM Letter experiments (loader, bounds, GMD adapter, edge-Hausdorff, snapping)."""
import os, sys, json
import numpy as np
from scipy.optimize import linear_sum_assignment


def ggdlib(path):
    sys.path.insert(0, os.path.join(path, "src"))
    from graph import Graph, Point      # noqa
    from GMD import GMD                 # noqa
    return Graph, Point, GMD


def snap(V, E, tol):
    """Merge vertices closer than tol (greedy, in index order); drop loops and duplicate edges."""
    V = np.asarray(V, float); keep, rep = [], {}
    for i in range(len(V)):
        for k in keep:
            if np.linalg.norm(V[i] - V[k]) < tol: rep[i] = k; break
        else:
            keep.append(i); rep[i] = i
    idx = {k: t for t, k in enumerate(keep)}
    E2 = {frozenset((idx[rep[a]], idx[rep[b]])) for a, b in E if rep[a] != rep[b]}
    return V[keep], [tuple(sorted(e)) for e in E2]


def load(path, prefix=""):
    g = json.load(open(path))["gxl"]["graph"][0]
    ids, V = [], []
    for nd in g["node"]:
        ids.append(nd["$"]["id"]); a = {x["$"]["name"]: float(x["float"][0]) for x in nd["attr"]}
        V.append((a["x"], a["y"]))
    E = [(ids.index(e["$"]["from"]), ids.index(e["$"]["to"])) for e in g.get("edge", [])]
    E = [(a, b) for a, b in E if a != b]
    return np.array(V, float).reshape(-1, 2), E, [prefix + i for i in ids]


def split(GGDLIB, LEVEL, name):
    f = json.load(open(f"{GGDLIB}/data/Letter/json/{LEVEL}/{name}.json"))["GraphCollection"]["fingerprints"]["print"]
    return [(x["_file"].split(".")[0], x["_class"]) for x in f]


def to_ggdlib(Graph, Point, V, E, ids):
    pts = [Point(tuple(v), i) for v, i in zip(V, ids)]
    return Graph(pts, [(pts[a], pts[b]) for a, b in E])


def deg(V, E):
    d = np.zeros(len(V), int)
    for a, b in E: d[a] += 1; d[b] += 1
    return d


def lengths(V, E):
    return np.array([np.linalg.norm(V[a] - V[b]) for a, b in E])


def lb_directed(VG, EG, VH, EH, CV, CE):
    if not EG: return 0.0
    if not EH: return CE * lengths(VG, EG).sum()
    dG, LG, LH = deg(VG, EG), lengths(VG, EG), lengths(VH, EH)
    tot = 0.0
    for i, (a, b) in enumerate(EG):
        best = CE * LG[i]
        for k, (c, d) in enumerate(EH):
            dl = CE * abs(LG[i] - LH[k])
            s1 = np.linalg.norm(VG[a] - VH[c]) / dG[a] + np.linalg.norm(VG[b] - VH[d]) / dG[b]
            s2 = np.linalg.norm(VG[a] - VH[d]) / dG[a] + np.linalg.norm(VG[b] - VH[c]) / dG[b]
            best = min(best, dl + CV * min(s1, s2))
        tot += best
    return tot


def d_lb(VG, EG, VH, EH, CV, CE):
    return max(lb_directed(VG, EG, VH, EH, CV, CE), lb_directed(VH, EH, VG, EG, CV, CE))


def rggd_delta(VG, EG, VH, EH, CV, CE, Delta):
    """Injective relaxed distance RGGD_Delta: assignment between the edge sets with deletions.
    Ground cost d(e,f) = min{CE*||e|-|f|| + (CV/Delta)*min-orientation endpoint distance, CE*(|e|+|f|)},
    deletion of e costs CE*|e|. A metric for fixed Delta; a lower bound on GGD if max degree <= Delta."""
    m, k = len(EG), len(EH)
    if m == 0 and k == 0: return 0.0
    LG, LH = lengths(VG, EG) if m else np.zeros(0), lengths(VH, EH) if k else np.zeros(0)
    if m == 0: return float(CE * LH.sum())
    if k == 0: return float(CE * LG.sum())
    A, B = VG[[a for a, _ in EG]], VG[[b for _, b in EG]]
    C, D = VH[[c for c, _ in EH]], VH[[d for _, d in EH]]
    nrm = lambda X, Y: np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=2)
    delta = np.minimum(nrm(A, C) + nrm(B, D), nrm(A, D) + nrm(B, C))
    cost = np.minimum(CE * np.abs(LG[:, None] - LH[None, :]) + CV * delta / Delta, CE * (LG[:, None] + LH[None, :]))
    BIG = 1e12
    M = np.zeros((m + k, k + m))
    M[:m, :k] = cost
    M[:m, k:] = BIG; M[np.arange(m), k + np.arange(m)] = CE * LG
    M[m:, :k] = BIG; M[m + np.arange(k), np.arange(k)] = CE * LH
    r, c = linear_sum_assignment(M)
    return float(M[r, c].sum())


def matching_cost(VG, EG, VH, EH, pi, CV, CE):
    EHs = {frozenset(f) for f in EH}
    c = sum(CV * np.linalg.norm(VG[u] - VH[v]) for u, v in pi.items()); hit = set()
    for a, b in EG:
        f = frozenset((pi[a], pi[b])) if a in pi and b in pi else None
        if f is not None and f in EHs and len(f) == 2:
            c += CE * abs(np.linalg.norm(VG[a] - VG[b]) - np.linalg.norm(VH[min(f)] - VH[max(f)])); hit.add(f)
        else:
            c += CE * np.linalg.norm(VG[a] - VG[b])
    c += sum(CE * np.linalg.norm(VH[min(f)] - VH[max(f)]) for f in EHs - hit)
    return float(c)


def ub_assignment(VG, EG, VH, EH, CV, CE):
    """Assignment on vertex cost + star mismatch (sorted incident lengths, L1 with padding),
    with unmatched option; the resulting partial bijection is evaluated exactly."""
    n, m = len(VG), len(VH)
    if n == 0 or m == 0: return matching_cost(VG, EG, VH, EH, {}, CV, CE)
    def star(V, E):
        S = [[] for _ in V]
        for a, b in E:
            l = np.linalg.norm(V[a] - V[b]); S[a].append(l); S[b].append(l)
        return [np.sort(s)[::-1] for s in S]
    SG, SH = star(VG, EG), star(VH, EH)
    def mism(s, t):
        k = max(len(s), len(t)); s2, t2 = np.zeros(k), np.zeros(k); s2[:len(s)] = s; t2[:len(t)] = t
        return np.abs(s2 - t2).sum()
    big = n + m
    C = np.zeros((big, big))
    for u in range(n):
        for v in range(m):
            C[u, v] = CV * np.linalg.norm(VG[u] - VH[v]) + 0.5 * CE * mism(SG[u], SH[v])
        C[u, m:] = 0.5 * CE * sum(SG[u]); C[u, m + u] = 0.5 * CE * sum(SG[u])   # u unmatched
    for v in range(m):
        C[n:, v] = 0.5 * CE * sum(SH[v]); C[n + v, v] = 0.5 * CE * sum(SH[v])   # v unmatched
    for u in range(n):
        for v in range(m):
            C[u, m:] = np.where(np.arange(n) == u, C[u, m + u], 1e9)
    for v in range(m):
        C[n:, v] = np.where(np.arange(m) == v, C[n + v, v], 1e9)
    r, c = linear_sum_assignment(C)
    pi = {int(u): int(v) for u, v in zip(r, c) if u < n and v < m}
    return matching_cost(VG, EG, VH, EH, pi, CV, CE)


def ub_assignment_matching(VG, EG, VH, EH, CV, CE):
    """Same as ub_assignment, returning (cost, matching)."""
    n, m = len(VG), len(VH)
    if n == 0 or m == 0: return matching_cost(VG, EG, VH, EH, {}, CV, CE), {}
    def star(V, E):
        S = [[] for _ in V]
        for a, b in E:
            l = np.linalg.norm(V[a] - V[b]); S[a].append(l); S[b].append(l)
        return [np.sort(s)[::-1] for s in S]
    SG, SH = star(VG, EG), star(VH, EH)
    def mism(s, t):
        k = max(len(s), len(t)); s2, t2 = np.zeros(k), np.zeros(k); s2[:len(s)] = s; t2[:len(t)] = t
        return np.abs(s2 - t2).sum()
    big = n + m
    C = np.full((big, big), 1e9)
    for u in range(n):
        for v in range(m):
            C[u, v] = CV * np.linalg.norm(VG[u] - VH[v]) + 0.5 * CE * mism(SG[u], SH[v])
        C[u, m + u] = 0.5 * CE * sum(SG[u])
    for v in range(m):
        C[n + v, v] = 0.5 * CE * sum(SH[v])
    C[n:, m:] = 0.0
    r, c = linear_sum_assignment(C)
    pi = {int(u): int(v) for u, v in zip(r, c) if u < n and v < m}
    return matching_cost(VG, EG, VH, EH, pi, CV, CE), pi


def seg_hausdorff(p, q, r, s):
    def pt_seg(x, a, b):
        ab = b - a; t = 0.0 if np.allclose(ab, 0) else np.clip(np.dot(x - a, ab) / np.dot(ab, ab), 0, 1)
        return np.linalg.norm(x - (a + t * ab))
    return max(pt_seg(p, r, s), pt_seg(q, r, s), pt_seg(r, p, q), pt_seg(s, p, q))


def hedge(VG, EG, VH, EH):
    def directed(V1, E1, V2, E2):
        if not E1: return 0.0
        if not E2: return np.inf
        return max(min(seg_hausdorff(V1[a], V1[b], V2[c], V2[d]) for c, d in E2) for a, b in E1)
    def dirv(V1, V2):
        return max(min(np.linalg.norm(x - y) for y in V2) for x in V1) if len(V1) and len(V2) else (0.0 if not len(V1) else np.inf)
    e = max(directed(VG, EG, VH, EH), directed(VH, EH, VG, EG)); v = max(dirv(VG, VH), dirv(VH, VG))
    return max(e, v)


def params(V, E):
    d = deg(V, E); L = lengths(V, E)
    D = np.linalg.norm(V[:, None] - V[None], axis=2); np.fill_diagonal(D, np.inf)
    return dict(n=len(V), m=len(E), maxdeg=int(d.max()) if len(d) else 0,
                sep=float(D.min()) if len(V) > 1 else np.inf, maxlen=float(L.max()) if len(L) else 0.0)


