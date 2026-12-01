"""
Tests of ptas.py (Algorithm 1 / Theorem thm:B of papers/ggd-approx/main.tex) against exact values.

    python3 test_ptas.py                 # all suites (about 4 minutes)
    python3 test_ptas.py d1 d2paper      # selected suites
    python3 test_ptas.py --list

Ground truth: a 0-1 program (same formulation as ../ggd_exact.py, with mip_rel_gap = 0 and optional
restrictions of the allowed images), cross-checked against ../ggd_exact.ggd_ilp and against a brute
force over all matchings on tiny instances.  See README.md for what every check means.
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))

import ptas as P                                              # noqa: E402
from ptas import as_graph, matching_cost, local_cost, cost_identity, is_matching   # noqa: E402
from ggd_exact import ggd_ilp as repo_ilp                     # noqa: E402
from ggd import matching_cost as repo_cost                    # noqa: E402
from toy_geometric_graphs import GeometricGraph               # noqa: E402

ATOL, RTOL = 1e-7, 1e-9
STATE_CAP = int(float(os.environ.get("PTAS_STATE_CAP", 400_000)))   # instances above it are skipped and counted


def close(a, b):
    return abs(a - b) <= ATOL + RTOL * max(abs(a), abs(b))


def leq(a, b):
    return a <= b + ATOL + RTOL * max(abs(a), abs(b))


# ============================================================================================
# exact solvers
# ============================================================================================
def ilp(G, H, CV, CE, allowed=None, forced=None):
    """min Cost(pi) over the matchings with pi(u) in allowed[u] or unmatched, and pi(u) = forced[u]
    where given.  Returns (cost of the matching found, by the definition; pi as a list)."""
    VG, EG = as_graph(G)
    VH, EH = as_graph(H)
    n, m, p, q = len(VG), len(VH), len(EG), len(EH)
    if n == 0 or m == 0:
        pi = [None] * n
        return matching_cost(G, H, pi, CV, CE), pi
    lenG = [np.linalg.norm(VG[a] - VG[b]) for a, b in EG]
    lenH = [np.linalg.norm(VH[c] - VH[d]) for c, d in EH]
    nx, ny = n * m, 2 * p * q
    X = lambda u, v: u * m + v
    Y = lambda i, k, o: nx + 2 * (i * q + k) + o
    c = np.zeros(nx + ny)
    c[:nx] = (CV * np.linalg.norm(VG[:, None] - VH[None], axis=2)).ravel()
    for i in range(p):
        for k in range(q):
            c[Y(i, k, 0)] = c[Y(i, k, 1)] = CE * (abs(lenG[i] - lenH[k]) - lenG[i] - lenH[k])
    lb, ub = np.zeros(nx + ny), np.ones(nx + ny)
    if allowed is not None:
        for u in range(n):
            ok = set(allowed[u])
            for v in range(m):
                if v not in ok:
                    ub[X(u, v)] = 0
    if forced:
        for u, v in forced.items():
            lb[X(u, v)] = 1
            ub[X(u, v)] = 1
    rows, cols, vals, hi = [], [], [], []
    r = 0
    for u in range(n):
        rows += [r] * m; cols += [X(u, v) for v in range(m)]; vals += [1] * m; hi.append(1); r += 1
    for v in range(m):
        rows += [r] * n; cols += [X(u, v) for u in range(n)]; vals += [1] * n; hi.append(1); r += 1
    for i, (a, b) in enumerate(EG):
        for k, (cc, d) in enumerate(EH):
            for o, (p_, q_) in enumerate(((cc, d), (d, cc))):
                for uu, vv in ((a, p_), (b, q_)):
                    rows += [r, r]; cols += [Y(i, k, o), X(uu, vv)]; vals += [1, -1]; hi.append(0); r += 1
    for i in range(p):
        for k in range(q):
            rows += [r, r]; cols += [Y(i, k, 0), Y(i, k, 1)]; vals += [1, 1]
        hi.append(1); r += 1
    for k in range(q):
        for i in range(p):
            rows += [r, r]; cols += [Y(i, k, 0), Y(i, k, 1)]; vals += [1, 1]
        hi.append(1); r += 1
    Amat = coo_matrix((vals, (rows, cols)), shape=(r, nx + ny)).tocsr()
    res = milp(c, constraints=LinearConstraint(Amat, -np.inf, np.array(hi, float)),
               integrality=np.ones(nx + ny), bounds=Bounds(lb, ub), options={"mip_rel_gap": 0.0})
    if res.status != 0:
        raise RuntimeError(res.message)
    pi = [None] * n
    for u in range(n):
        for v in range(m):
            if res.x[X(u, v)] > 0.5:
                pi[u] = v
    return matching_cost(G, H, pi, CV, CE), pi


def brute(G, H, CV, CE, allowed=None, forced=None):
    """Brute force over all matchings (optionally restricted as in ilp)."""
    VG, EG = as_graph(G)
    VH, EH = as_graph(H)
    n, m = len(VG), len(VH)
    lenH = {}
    for a, b in EH:
        lenH[(a, b)] = lenH[(b, a)] = float(np.linalg.norm(VH[a] - VH[b]))
    lenG = [float(np.linalg.norm(VG[a] - VG[b])) for a, b in EG]
    D = CV * np.linalg.norm(VG[:, None] - VH[None], axis=2) if m else np.zeros((n, 0))
    volH = sum(lenH.values()) / 2
    opts = []
    for u in range(n):
        if forced and u in forced:
            opts.append([forced[u]])
        else:
            vs = range(m) if allowed is None else sorted(allowed[u])
            opts.append([None] + list(vs))
    best = [math.inf, None]
    pi, used = [None] * n, [False] * m

    def rec(u, cost):
        if u == n:
            c = cost + CE * volH
            for (a, b), l in zip(EG, lenG):
                lf = lenH.get((pi[a], pi[b]))
                c += CE * l if lf is None else CE * abs(l - lf) - CE * lf
            if c < best[0]:
                best[0], best[1] = c, list(pi)
            return
        for v in opts[u]:
            if v is None:
                pi[u] = None
                rec(u + 1, cost)
            elif not used[v]:
                used[v] = True; pi[u] = v
                rec(u + 1, cost + D[u, v])
                used[v] = False
        pi[u] = None
    rec(0, 0.0)
    return matching_cost(G, H, best[1], CV, CE), best[1]


# ============================================================================================
# instance generators (all return (V, E) with no isolated vertices)
# ============================================================================================
def drop_isolated(V, E):
    V = np.asarray(V, float)
    if V.ndim == 1:
        V = V[:, None]
    used = sorted({a for e in E for a in e})
    idx = {a: i for i, a in enumerate(used)}
    return V[used], [(idx[a], idx[b]) for a, b in E]


def gen_1d(rng, n, Lmax=1.6, p_edge=0.7, lattice=None, offset=0.0):
    """A geometric graph of R^1: edges only between consecutive vertices."""
    xs, E = [offset], []
    for i in range(n - 1):
        if rng.random() < p_edge:
            gap = rng.uniform(1, Lmax); E.append((i, i + 1))
        else:
            gap = rng.uniform(1, 2.5)
        if lattice:
            gap = max(1.0, round(gap / lattice) * lattice)
        xs.append(xs[-1] + gap)
    if not E:
        E = [(0, 1)]
        xs[1] = xs[0] + 1.0
        xs[2:] = [xs[1] + 1.0 + (x - xs[2]) for x in xs[2:]] if n > 2 else []
        xs = xs[:n]
    return drop_isolated(np.array(xs), E)


def perturb_1d(rng, G, noise, Lmax=1.6, p_delv=0.1, p_new=0.3, p_dele=0.2, p_adde=0.3, lattice=None):
    V, E = G
    x = V[:, 0]
    EGs = {frozenset(e) for e in E}
    for _ in range(200):
        if lattice:
            k = int(round(noise / lattice))
            y = x + lattice * rng.integers(-k, k + 1, len(x))
        else:
            y = x + rng.uniform(-noise, noise, len(x))
        if len(y) < 2 or np.diff(np.sort(y)).min() >= 0.6:
            break
    else:
        y = x.copy()
    pts = [(yy, i) for i, yy in enumerate(y) if rng.random() > p_delv]
    pts.sort()
    new = []
    for (a, _), (b, _) in zip(pts, pts[1:]):
        if b - a >= 2.25 and rng.random() < p_new:
            z = rng.uniform(a + 1, b - 1)
            if lattice:
                z = round(z / lattice) * lattice
            new.append((z, None))
    pts = sorted(pts + new, key=lambda t: t[0])
    if len(pts) < 2:
        return None
    E2 = []
    for k in range(len(pts) - 1):
        (a, i), (b, j) = pts[k], pts[k + 1]
        if b - a > Lmax + 0.6 or b - a < 1e-9:
            continue
        if i is not None and j is not None and frozenset((i, j)) in EGs:
            if rng.random() > p_dele:
                E2.append((k, k + 1))
        elif rng.random() < p_adde:
            E2.append((k, k + 1))
    if not E2:
        return None
    return drop_isolated(np.array([p[0] for p in pts]), E2)


def _ccw(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _cross(p1, p2, p3, p4):
    d1, d2, d3, d4 = _ccw(p3, p4, p1), _ccw(p3, p4, p2), _ccw(p1, p2, p3), _ccw(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def _on(p, q, x, tol=1e-12):
    """x lies on the closed segment pq (given that p, q, x are collinear)."""
    return min(p[0], q[0]) - tol <= x[0] <= max(p[0], q[0]) + tol and min(p[1], q[1]) - tol <= x[1] <= max(p[1], q[1]) + tol


def _touch(p1, p2, p3, p4, tol=1e-12):
    """The closed segments p1p2 and p3p4 have a common point (robust to collinear cases)."""
    d1, d2, d3, d4 = _ccw(p3, p4, p1), _ccw(p3, p4, p2), _ccw(p1, p2, p3), _ccw(p1, p2, p4)
    if ((d1 > tol and d2 < -tol) or (d1 < -tol and d2 > tol)) and ((d3 > tol and d4 < -tol) or (d3 < -tol and d4 > tol)):
        return True
    return (abs(d1) <= tol and _on(p3, p4, p1)) or (abs(d2) <= tol and _on(p3, p4, p2)) or \
           (abs(d3) <= tol and _on(p1, p2, p3)) or (abs(d4) <= tol and _on(p1, p2, p4))


def in_class(G):
    """G is a geometric graph without isolated vertices: simple, and (d <= 2) its segments meet only
    at common endpoints.  (For d = 3 the instances are random, hence in general position.)"""
    V, E = as_graph(G)
    n, d = V.shape
    if len({frozenset(e) for e in E}) != len(E) or any(a == b for a, b in E):
        return False
    if {a for e in E for a in e} != set(range(n)) or P.min_separation(V) <= 0:
        return False
    if d == 1:
        iv = sorted((min(V[a, 0], V[b, 0]), max(V[a, 0], V[b, 0])) for a, b in E)
        return all(x[1] <= y[0] for x, y in zip(iv, iv[1:]))
    if d == 2:
        for (a, b), (c, e) in itertools.combinations(E, 2):
            common = {a, b} & {c, e}
            if not common:
                if _touch(V[a], V[b], V[c], V[e]):
                    return False
            else:
                o = common.pop()
                x, y = (b if a == o else a), (e if c == o else c)
                if abs(_ccw(V[o], V[x], V[y])) <= 1e-12 and np.dot(V[x] - V[o], V[y] - V[o]) > 0:
                    return False
    return True


def sample_points(rng, n, sampler, smin, existing=()):
    pts, out, tries = [np.asarray(p) for p in existing], [], 0
    while len(out) < n and tries < 4000:
        p = sampler(); tries += 1
        if all(np.linalg.norm(p - q) >= smin for q in pts):
            pts.append(p); out.append(p)
    return out


def add_edges(rng, V, E, Delta, Lmax, p, pairs=None):
    """Add edges of length <= Lmax, keeping maximum degree <= Delta and (d = 2) the drawing plane."""
    n, d = V.shape
    deg = np.zeros(n, int)
    for a, b in E:
        deg[a] += 1; deg[b] += 1
    have = {frozenset(e) for e in E}
    if pairs is None:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        pairs = [pairs[k] for k in rng.permutation(len(pairs))] if pairs else []
    for i, j in pairs:
        if frozenset((i, j)) in have or deg[i] >= Delta or deg[j] >= Delta:
            continue
        if np.linalg.norm(V[i] - V[j]) > Lmax or rng.random() > p:
            continue
        if d == 2 and any(len({i, j, a, b}) == 4 and _cross(V[i], V[j], V[a], V[b]) for a, b in E):
            continue
        E.append((i, j)); have.add(frozenset((i, j))); deg[i] += 1; deg[j] += 1
    return E


def box_sampler(rng, X, Y, shear=0.0, d=2, Z=None):
    def f():
        y = rng.uniform(0, Y)
        p = [rng.uniform(0, X) + shear * y, y]
        if d == 3:
            p.append(rng.uniform(0, Z))
        return np.array(p)
    return f


def gen_nd(rng, n, Delta, Lmax, sampler, p_edge=0.8):
    V = np.array(sample_points(rng, n, sampler, 1.0))
    if len(V) < 2:
        return None
    E = add_edges(rng, V, [], Delta, Lmax, p_edge)
    if not E:
        return None
    return drop_isolated(V, E)


def perturb_nd(rng, G, noise, Delta, Lmax, sampler, p_delv=0.1, n_new=1, p_dele=0.2, p_adde=0.3,
               smin=0.7):
    V, E = G
    n, d = V.shape
    for _ in range(100):
        dirs = rng.normal(size=(n, d))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        W = V + dirs * rng.uniform(0, noise, (n, 1))
        if P.min_separation(W) >= smin:
            break
    else:
        W = V.copy()
    keep = [i for i in range(n) if rng.random() > p_delv]
    if len(keep) < 2:
        return None
    idx = {a: k for k, a in enumerate(keep)}
    W2 = [W[i] for i in keep]
    W2 += sample_points(rng, n_new, sampler, max(smin, 1.0), existing=W2)
    W2 = np.array(W2)
    old = [(idx[a], idx[b]) for a, b in E if a in idx and b in idx and rng.random() > p_dele]
    E2 = add_edges(rng, W2, [], Delta, Lmax + noise, 1.0, pairs=old)
    E2 = add_edges(rng, W2, E2, Delta, Lmax, p_adde)
    if not E2:
        return None
    return drop_isolated(W2, E2)


def gen_unit_segments(rng, m, sampler, existing=()):
    """m disjoint unit segments (Delta = 1) whose endpoints are pairwise >= 1 apart (so L/s = 1)."""
    pts, segs, tries = [np.asarray(p) for p in existing], [], 0
    while len(segs) < m and tries < 4000:
        tries += 1
        c, th = sampler(), rng.uniform(0, math.pi)
        h = 0.5 * np.array([math.cos(th), math.sin(th)])
        a, b = c - h, c + h
        if all(np.linalg.norm(a - q) >= 1 and np.linalg.norm(b - q) >= 1 for q in pts):
            pts += [a, b]; segs.append((a, b))
    return segs


def segs_graph(segs):
    V = np.array([p for sg in segs for p in sg])
    return V, [(2 * i, 2 * i + 1) for i in range(len(segs))]


def perturb_segments(rng, segs, noise, sampler, p_del=0.15, n_new=1):
    out, pts = [], []
    for a, b in segs:
        if rng.random() < p_del:
            continue
        for _ in range(30):
            c = (a + b) / 2
            th = math.atan2(*(b - a)[::-1]) + rng.uniform(-noise, noise)
            dth = rng.uniform(0, 2 * math.pi)
            c = c + rng.uniform(0, noise) * np.array([math.cos(dth), math.sin(dth)])
            h = 0.5 * np.array([math.cos(th), math.sin(th)])
            a2, b2 = c - h, c + h
            if rng.random() < 0.5:
                a2, b2 = b2, a2
            if all(np.linalg.norm(a2 - q) >= 1 and np.linalg.norm(b2 - q) >= 1 for q in pts):
                out.append((a2, b2)); pts += [a2, b2]
                break
    out += gen_unit_segments(rng, n_new, sampler, existing=pts)
    order = rng.permutation(len(out))
    return [out[k] for k in order]


# ============================================================================================
# bookkeeping
# ============================================================================================
class Tally:
    def __init__(self):
        self.n = {}
        self.fail = {}
        self.examples = {}
        self.stats = {}

    def check(self, name, ok, detail=None, units=1, bad=None):
        """`units` items were tested for the claim `name`; `bad` of them failed (default: all or none)."""
        self.n[name] = self.n.get(name, 0) + units
        nbad = (0 if ok else units) if bad is None else bad
        if nbad:
            self.fail[name] = self.fail.get(name, 0) + nbad
            self.examples.setdefault(name, [])
            if len(self.examples[name]) < 3:
                self.examples[name].append(detail)

    def stat(self, name, value=1):
        self.stats[name] = self.stats.get(name, 0) + value

    def smax(self, name, value):
        self.stats[name] = max(self.stats.get(name, -math.inf), value)

    def smin(self, name, value):
        self.stats[name] = min(self.stats.get(name, math.inf), value)

    def report(self, title):
        print(f"\n=== {title} ===")
        for k in self.n:
            f = self.fail.get(k, 0)
            print(f"  [{'ok' if f == 0 else 'FAIL'}] {k}: {self.n[k]} tested, {f} failed")
        for k, v in self.stats.items():
            print(f"       {k}: {v:.6g}" if isinstance(v, float) else f"       {k}: {v}")
        for k, ex in self.examples.items():
            for e in ex:
                print(f"  FAILURE EXAMPLE [{k}]: {e}")
        return sum(self.fail.values())


def dump(G, H, CV, CE, eps, extra=None):
    VG, EG = as_graph(G)
    VH, EH = as_graph(H)
    d = {"VG": np.round(VG, 6).tolist(), "EG": EG, "VH": np.round(VH, 6).tolist(), "EH": EH,
         "CV": CV, "CE": CE, "eps": eps}
    if extra:
        d.update(extra)
    return json.dumps(d)


def random_matchings(rng, nG, nH, F, ball, count, DGH):
    out = []
    for k in range(count):
        kind = k % 3
        pi, used = [None] * nG, set()
        if kind == 0:                         # arbitrary partial injection
            for u in rng.permutation(nG):
                if rng.random() < 0.7:
                    free = [v for v in range(nH) if v not in used]
                    if free:
                        pi[u] = int(rng.choice(free)); used.add(pi[u])
        elif kind == 1:                       # local: images in the balls B(u)
            for u in rng.permutation(nG):
                free = [v for v in ball[u] if v not in used]
                if free and rng.random() < 0.8:
                    pi[u] = int(rng.choice(free)); used.add(pi[u])
        else:                                 # F with a few changes
            pi = list(F)
            used = {v for v in pi if v is not None}
            for u in rng.choice(nG, size=min(nG, int(rng.integers(1, 4))), replace=False):
                if pi[u] is not None:
                    used.discard(pi[u])
                pi[u] = None
                free = sorted((v for v in range(nH) if v not in used), key=lambda v: DGH[u, v])
                if free and rng.random() < 0.7:               # one of the three nearest free vertices
                    pi[u] = int(rng.choice(free[:3])); used.add(pi[u])
        out.append(pi)
    return out


def proof_modification(pistar, F, inb):
    """The matching pi' of the proof of Theorem thm:B, and the set D of deviating boundary vertices."""
    n = len(pistar)
    pi = list(pistar)
    D = [u for u in range(n) if inb[u] and pistar[u] != F[u]]
    inv = {v: u for u, v in enumerate(pistar) if v is not None}
    for u in range(n):
        if inb[u]:
            pi[u] = F[u]
    for u in range(n):
        if inb[u] and F[u] is not None and F[u] in inv and inv[F[u]] != u and not inb[inv[F[u]]]:
            pi[inv[F[u]]] = None
    return pi, D


# ============================================================================================
# the checks on one instance
# ============================================================================================
def check_instance(T, rng, G, H, CV, CE, eps, K=None, class_params=None, n_shift_ilp=4,
                   n_rand=12, do_brute=False, tag=""):
    VG, EG = as_graph(G)
    VH, EH = as_graph(H)
    nG, nH, d = len(VG), len(VH), VG.shape[1]
    ex = lambda **kw: dump(G, H, CV, CE, eps, {"tag": tag, "K": K, **kw})
    try:
        pi, cost, info = P.ptas(G, H, CV, CE, eps, K=K, class_params=class_params, full_output=True,
                                state_cap=STATE_CAP)
    except P.StateBlowup as e:
        T.stat("instances skipped: sweep table above the cap")
        return None
    T.stat("instances")
    T.check("instance: G and H are geometric graphs without isolated vertices (plane for d = 2)",
            in_class(G) and in_class(H), ex())
    Pm, F, shifts = info["params"], info["F"], info["shifts"]
    paperK = (K is None)
    pil = P.as_list(pi, nG)

    # ---- exact value ----------------------------------------------------------------------
    g, pistar = ilp(G, H, CV, CE)
    g_repo, _ = repo_ilp(VG, EG, VH, EH, CV, CE)
    T.check("ground truth: own ILP (gap 0) agrees with ../ggd_exact.ggd_ilp to 1e-6 rel",
            abs(g - g_repo) <= 1e-6 * max(1, abs(g)), ex(g=g, g_repo=g_repo))
    if do_brute:
        gb, _ = brute(G, H, CV, CE)
        T.check("ground truth: ILP = brute force over all matchings", close(g, gb), ex(g=g, gb=gb))
    T.check("sanity: no matching found cheaper than the exact value", leq(g, cost), ex(g=g, cost=cost))

    # ---- (a) feasibility and cost ---------------------------------------------------------
    T.check("(a) returned pi is a matching (injective, images in V^H)", is_matching(pil, nH), ex())
    c_def = matching_cost(G, H, pil, CV, CE)
    c_repo = repo_cost(GeometricGraph(VG, EG), GeometricGraph(VH, EH), dict(pi), CV, CE)
    T.check("(a) returned cost = Cost(pi) (own and ../ggd.matching_cost)",
            close(cost, c_def) and close(cost, c_repo), ex(cost=cost, c_def=c_def, c_repo=c_repo))

    # ---- (b), (c) the guarantee -----------------------------------------------------------
    lam_nu = Pm.lam / Pm.nu
    eps_eff = 0.0 if d == 1 else 4 * (d - 1) * lam_nu / Pm.K
    T.smax("max Cost(returned)/GGD", cost / g if g > 0 else 1.0)
    if cost > g + ATOL + RTOL * g:
        T.stat("instances where the returned matching is not optimal")
    if paperK:
        T.check("(b) Cost <= (1+eps) GGD, the paper's K", leq(cost, (1 + eps) * g),
                ex(cost=cost, g=g))
    else:
        T.check("(b') Cost <= (1+eps_K) GGD, eps_K = 4(d-1)lam/(nu K), overridden K",
                leq(cost, (1 + eps_eff) * g), ex(cost=cost, g=g, eps_eff=eps_eff))
    if d == 1:
        T.check("(c) d = 1: Cost = GGD exactly", close(cost, g), ex(cost=cost, g=g))

    # ---- Section 4: pi_0 ------------------------------------------------------------------
    T.check("thm:A step 1: good edges at a vertex agree, pi_0 injective", not info["issues"],
            ex(issues=str(info["issues"])))
    T.check("eq:disp: |u - pi_0(u)| < s/4",
            all(F[u] is None or np.linalg.norm(VG[u] - VH[F[u]]) < Pm.s / 4 for u in range(nG)), ex())
    EHs = {frozenset(f) for f in EH}
    T.check("thm:A step 1: every good edge is matched by pi_0",
            all((not gd) or frozenset((F[a], F[b])) in EHs for (a, b), gd in zip(EG, info["good"])), ex())
    # the shortcut of the running-time paragraph: e is good iff the vertices of H within s/4 of its
    # endpoints exist, span an edge f of H, and c(e, f) < nu for this orientation
    deg = P.degrees(nG, EG)
    lenHd0 = {frozenset(f): np.linalg.norm(VH[f[0]] - VH[f[1]]) for f in EH}
    good2 = []
    for a, b in EG:
        na = [v for v in range(nH) if np.linalg.norm(VG[a] - VH[v]) < Pm.s / 4]
        nb = [v for v in range(nH) if np.linalg.norm(VG[b] - VH[v]) < Pm.s / 4]
        gd = False
        if len(na) == 1 and len(nb) == 1 and frozenset((na[0], nb[0])) in lenHd0:
            cef = CE * abs(np.linalg.norm(VG[a] - VG[b]) - lenHd0[frozenset((na[0], nb[0]))]) + CV * (
                np.linalg.norm(VG[a] - VH[na[0]]) / deg[a] + np.linalg.norm(VG[b] - VH[nb[0]]) / deg[b])
            gd = cef < Pm.nu
        good2.append(gd)
    T.check("running time: good edges found through the vertices of H within s/4 = good edges by definition",
            good2 == list(info["good"]), ex())
    c0 = matching_cost(G, H, F, CV, CE)
    if c0 > g + ATOL + RTOL * g:
        T.stat("instances where pi_0 is not optimal")
    T.check("F(u) lies in B(u) (so the forced values are local)",
            all(F[u] is None or F[u] in info["ball"][u] for u in range(nG)), ex())
    # Theorem thm:A (not needed by the algorithm, but free): RGGD <= GGD <= Cost(pi_0) <= c RGGD
    tG, _ = P.relaxed_edge_costs(G, H, CV, CE)
    tH, _ = P.relaxed_edge_costs(H, G, CV, CE)
    lb = max(sum(min(CE * np.linalg.norm(VG[a] - VG[b]), t_) for (a, b), t_ in zip(EG, tG)),
             sum(min(CE * np.linalg.norm(VH[a] - VH[b]), t_) for (a, b), t_ in zip(EH, tH)))
    cA = Pm.Delta + 3 * max(4 * Pm.Delta * CE * Pm.L / (CV * Pm.s), Pm.L / Pm.s)
    T.check("thm:A: RGGD <= GGD <= Cost(pi_0) <= c RGGD", leq(lb, g) and leq(g, c0) and leq(c0, cA * lb),
            ex(lb=lb, g=g, c0=c0, c=cA))
    lenHd = {frozenset(f): np.linalg.norm(VH[f[0]] - VH[f[1]]) for f in EH}
    T.check("eq:costid: |phi_e| <= C_E|e| for all e and all edges of H",
            all(abs(abs(np.linalg.norm(VG[a] - VG[b]) - lf) - lf) <= np.linalg.norm(VG[a] - VG[b]) + 1e-12
                for a, b in EG for lf in lenHd.values()), ex())
    T.stat("sum of |V^G|", nG); T.stat("sum of |V^H|", nH)
    T.smax("max |V^G|", nG); T.smax("max |V^H|", nH)
    if min(nG, nH) >= 10:
        T.stat("instances with at least 10 vertices in both graphs")
    T.stat("vertices of G with F(u) != eps", sum(v is not None for v in F))

    # ---- locality and packing -------------------------------------------------------------
    T.check("lem:local: |u - pi*(u)| <= r for the optimal matching found",
            all(v is None or np.linalg.norm(VG[u] - VH[v]) <= Pm.r + 1e-9 for u, v in enumerate(pistar)),
            ex(pistar=pistar))
    T.smax("max |u - pi*(u)|/r", max([np.linalg.norm(VG[u] - VH[v]) / Pm.r for u, v in enumerate(pistar) if v is not None] + [0.0]))
    T.check("lem:local: |V^H in B(u)| <= Q", all(len(b) <= Pm.Q + 1e-9 for b in info["ball"]), ex())

    # ---- lemma dev, eq:locsum, eq:costid on arbitrary matchings --------------------------
    ells = None
    DGH = np.linalg.norm(VG[:, None] - VH[None], axis=2)
    for pim in [pistar] + random_matchings(rng, nG, nH, F, info["ball"], n_rand, DGH):
        assert is_matching(pim, nH)
        c = matching_cost(G, H, pim, CV, CE)
        ell = [local_cost(G, H, pim, u, CV, CE) for u in range(nG)]
        if pim is pistar:
            ells = ell
        T.check("eq:locsum: sum_u ell_pi(u) <= 2 Cost(pi)", leq(sum(ell), 2 * c), ex(pi=pim))
        T.check("eq:costid: Cost(pi) = C_E vol(H) + sum kappa + sum phi",
                close(c, cost_identity(G, H, pim, CV, CE)), ex(pi=pim))
        dev = [u for u in range(nG) if pim[u] != F[u]]
        bad = [u for u in dev if not leq(Pm.nu, ell[u])]
        for u in dev:
            T.smin("min ell_pi(u)/nu over tested deviations", ell[u] / Pm.nu)
        if dev:
            T.check("lem:dev: pi deviates at u => ell_pi(u) >= nu (per deviating vertex)", not bad,
                    ex(pi=pim, u=bad[:1]), units=len(dev), bad=len(bad))
        # the bound lam on the cost of repairing ONE deviation (boundary = {u})
        badl = 0
        for u in dev:
            m1 = np.zeros(nG, bool); m1[u] = True
            pm1, D1 = proof_modification(pim, F, m1)
            loss = matching_cost(G, H, pm1, CV, CE) - c
            T.smax("max over single deviations of (Cost(pi') - Cost(pi))/lam", loss / Pm.lam)
            badl += not (is_matching(pm1, nH) and leq(loss, Pm.lam))
        if dev:
            T.check("proof of thm:B: repairing one deviation costs at most lam (per deviating vertex)",
                    badl == 0, ex(pi=pim), units=len(dev), bad=badl)
        # the loss bound of the proof of thm:B for an arbitrary matching and an arbitrary "boundary"
        mask = rng.random(nG) < 0.4
        pmod, Dm = proof_modification(pim, F, mask)
        T.check("proof of thm:B, any pi, random boundary: pi' is a matching and Cost(pi')-Cost(pi) <= lam|D|",
                is_matching(pmod, nH) and leq(matching_cost(G, H, pmod, CV, CE) - c, Pm.lam * len(Dm)),
                ex(pi=pim, mask=mask.tolist()))

    # ---- the shifts -----------------------------------------------------------------------
    count_b = np.zeros(nG, int)
    seen, avg_mod, n_ilp_done = {}, 0.0, 0
    free_shift = False
    for sh in shifts:
        inb = sh["inb"]
        count_b += inb
        if not inb.any():
            free_shift = True
        if sh["key"] in seen:
            avg_mod += seen[sh["key"]]
            continue
        T.stat("distinct shifts examined")
        if inb.any():
            T.stat("distinct shifts with a non-empty boundary")
        pj, Phi, col = sh["pi"], sh["Phi"], sh["col"]
        inner = [u for u in range(nG) if not inb[u]]
        T.check("shift: pi_j is a matching", sh["is_matching"], ex(j=sh["j"]))
        T.check("shift: pi_j = F on the boundary, labels in (B(u) minus Phi_j) + eps elsewhere",
                all(pj[u] == F[u] for u in range(nG) if inb[u]) and
                all(pj[u] is None or (pj[u] in info["ball"][u] and pj[u] not in Phi) for u in inner),
                ex(j=sh["j"]))
        T.check("decomposition: Cost(pi_j) = constant + sum of the column minima of the sweep",
                close(sh["cost"], sh["dp_total"]), ex(j=sh["j"], cost=sh["cost"], dp=sh["dp_total"]))
        T.check("decomposition: no edge of G joins two columns", sh["diag"]["edge_across_columns"] == 0,
                ex(j=sh["j"]))
        T.check("sweep: every edge has its earlier endpoint in the window", sh["diag"]["edge_out_of_window"] == 0,
                ex(j=sh["j"]))
        ok_far = ok_cand = ok_win = True
        for a_, b_ in itertools.combinations(inner, 2):
            share = (set(info["ball"][a_]) & set(info["ball"][b_])) - Phi
            if col[a_] != col[b_]:
                ok_far &= np.linalg.norm(VG[a_] - VG[b_]) > Pm.rho
                ok_cand &= not share
            elif share:
                ok_win &= abs(VG[a_, 0] - VG[b_, 0]) <= Pm.rho + 1e-9
        T.check("columns: vertices of distinct columns are more than rho apart", ok_far, ex(j=sh["j"]))
        T.check("columns: vertices of distinct columns have no common candidate", ok_cand, ex(j=sh["j"]))
        T.check("sweep: two vertices of a column with a common candidate share a window", ok_win, ex(j=sh["j"]))
        T.smax("max number of labellings kept in a sweep table", sh["diag"]["max_states"])
        T.smax("max number of vertices in a window", sh["diag"]["max_window"])
        if d > 1:
            Nb = (2 ** d / (math.pi ** (d / 2) / math.gamma(d / 2 + 1))) * (1 + Pm.rho / Pm.s) * (1 + Pm.A / Pm.s) ** (d - 1)
            T.check("running time: a window holds at most N vertices", sh["diag"]["max_window"] <= Nb, ex())
        # additivity over the columns, on random feasible labellings
        cols = sorted({col[u] for u in inner})
        if len(cols) >= 2:
            T.stat("distinct shifts with at least two non-empty columns")
            def rand_lab():
                q = [F[u] if inb[u] else None for u in range(nG)]
                for cid in cols:
                    used = set()
                    for u in inner:
                        if col[u] == cid:
                            free = [v for v in info["ball"][u] if v not in Phi and v not in used]
                            if free and rng.random() < 0.7:
                                q[u] = int(rng.choice(free)); used.add(q[u])
                return q
            okadd = True
            for _ in range(4):
                qa, qb = rand_lab(), rand_lab()
                pick = {cid: rng.random() < 0.5 for cid in cols}
                qm = [qa[u] if (inb[u] or pick[col[u]]) else qb[u] for u in range(nG)]
                qn = [qb[u] if (inb[u] or pick[col[u]]) else qa[u] for u in range(nG)]
                okadd &= all(is_matching(z, nH) for z in (qa, qb, qm, qn))
                okadd &= close(matching_cost(G, H, qa, CV, CE) + matching_cost(G, H, qb, CV, CE),
                               matching_cost(G, H, qm, CV, CE) + matching_cost(G, H, qn, CV, CE))
            T.check("columns: Cost is additive over the columns and the union of column labellings is injective",
                    okadd, ex(j=sh["j"]))
        # the matching pi'_j of the proof
        pmod, D = proof_modification(pistar, F, inb)
        cmod = matching_cost(G, H, pmod, CV, CE)
        seen[sh["key"]] = cmod
        avg_mod += cmod
        T.check("proof of thm:B: pi'_j is a matching", is_matching(pmod, nH), ex(j=sh["j"]))
        T.check("proof of thm:B: Cost(pi'_j) - Cost(pi*) <= lam |D_j|", leq(cmod - g, Pm.lam * len(D)),
                ex(j=sh["j"], loss=cmod - g, D=D))
        T.check("proof of thm:B: Cost(pi'_j) - Cost(pi*) <= (lam/nu) sum_{u in boundary} ell_pi*(u)",
                leq(cmod - g, lam_nu * sum(ells[u] for u in range(nG) if inb[u])), ex(j=sh["j"]))
        T.check("proof of thm:B: pi'_j is a labelling considered by the sweep",
                all(pmod[u] is None or (pmod[u] in info["ball"][u] and pmod[u] not in Phi) for u in inner),
                ex(j=sh["j"]))
        T.check("proof of thm:B: Cost(pi_j) <= Cost(pi'_j)", leq(sh["cost"], cmod),
                ex(j=sh["j"], cost_j=sh["cost"], cmod=cmod))
        if len(D):
            T.stat("distinct shifts where pi* deviates from F on the boundary")
        # exactness of the sweep and independence of the columns: joint restricted optimum
        if n_ilp_done < n_shift_ilp and (inb.any() or n_ilp_done == 0):
            n_ilp_done += 1
            allowed = [[F[u]] if (inb[u] and F[u] is not None) else [] if inb[u]
                       else [v for v in info["ball"][u] if v not in Phi] for u in range(nG)]
            forced = {u: F[u] for u in range(nG) if inb[u] and F[u] is not None}
            gr, _ = ilp(G, H, CV, CE, allowed=allowed, forced=forced)
            T.check("sweep + independence: Cost(pi_j) = optimum over all matchings with the forced boundary (ILP)",
                    close(sh["cost"], gr), ex(j=sh["j"], cost_j=sh["cost"], restricted_opt=gr))
            if do_brute:
                gb, _ = brute(G, H, CV, CE, allowed=allowed, forced=forced)
                T.check("sweep + independence: the same against brute force", close(sh["cost"], gb),
                        ex(j=sh["j"], cost_j=sh["cost"], restricted_opt=gb))
    if d > 1:
        T.check("averaging: every vertex is in the boundary for at most d-1 of the K/2 shifts",
                bool((count_b <= d - 1).all()), ex())
        T.check("averaging: (2/K) sum_j Cost(pi'_j) <= (1 + 4(d-1)lam/(nu K)) GGD",
                leq(avg_mod / len(shifts), (1 + eps_eff) * g), ex(avg=avg_mod / len(shifts), g=g))
        T.check("running time: K <= 4(d-1) Delta (1+4rho/s)/eps + 2",
                Pm.K_paper <= 4 * (d - 1) * Pm.Delta * (1 + 4 * Pm.rho / Pm.s) / eps + 2 + 1e-9, ex())
        if not free_shift:
            T.stat("instances where every shift has a non-empty boundary")
        T.smax("max K/2 (number of shifts)", Pm.K // 2)
    T.check("section 5: C_E L/nu = rho/s and rho = L max{1, 4 Delta C_E/C_V}",
            close(CE * Pm.L / Pm.nu, Pm.rho / Pm.s) and close(Pm.rho, Pm.L * max(1, 4 * Pm.Delta * CE / CV)), ex())
    return info


# ============================================================================================
# suites
# ============================================================================================
def make_1d(rng, n, lattice=None):
    G = gen_1d(rng, n, lattice=lattice)
    for _ in range(50):
        if rng.random() < 0.75:
            H = perturb_1d(rng, G, noise=float(rng.choice([0.05, 0.2, 0.45, 0.8])), lattice=lattice,
                           p_dele=float(rng.choice([0.0, 0.2, 0.5])))
        else:
            H = gen_1d(rng, max(2, n + int(rng.integers(-2, 3))), lattice=lattice,
                       offset=(round(rng.uniform(-1, 1) * 4) / 4 if lattice else rng.uniform(-1, 1)))
        if H is not None and len(H[1]) and len(G[1]):
            return G, H
    return None


def suite_d1(T, seed=1, count=320):
    """d = 1, random paths on the line: exactness.
    The sizes are tied to C_V/C_E because the window (width rho = 8 L C_E/C_V for Delta = 2) and the
    balls B(u) (radius 4 L C_E/C_V) grow as C_V/C_E decreases."""
    combos = [(0.5, (3, 6)), (1.0, (4, 7)), (2.0, (6, 10)), (4.0, (10, 15)), (8.0, (11, 15)), (16.0, (11, 15))]
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        ratio, (lo, hi) = combos[k % len(combos)]
        CE = float(rng.choice([0.5, 1.0, 3.0]))
        inst = make_1d(rng, int(rng.integers(lo, hi + 1)))
        if inst is None:
            continue
        check_instance(T, rng, inst[0], inst[1], ratio * CE, CE, float(rng.choice([0.1, 0.5, 0.9])),
                       tag=f"d1/{seed}/{k}")


def suite_d1lattice(T, seed=2, count=150):
    """d = 1 on the lattice (1/4)Z with dyadic C_V, C_E (exact arithmetic, ties possible).
    Every quantity is exact in floating point (degrees are 1 or 2), so ties such as t(e) = nu or
    |e| = rho are decided exactly."""
    combos = [(1.0, (4, 7)), (2.0, (6, 10)), (4.0, (10, 15)), (8.0, (11, 15)), (16.0, (11, 15))]
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        ratio, (lo, hi) = combos[k % len(combos)]
        CE = float(rng.choice([0.5, 1.0, 2.0]))
        inst = make_1d(rng, int(rng.integers(lo, hi + 1)), lattice=0.25)
        if inst is None:
            continue
        check_instance(T, rng, inst[0], inst[1], ratio * CE, CE, 0.5, tag=f"d1lattice/{seed}/{k}")


def make_2d(rng, n, Delta, X, Y, shear=0.0, Lmax=1.6, d=2, Z=None):
    smp = box_sampler(rng, X, Y, shear, d, Z)
    for _ in range(50):
        G = gen_nd(rng, n, Delta, Lmax, smp)
        if G is None:
            continue
        if rng.random() < 0.8:
            H = perturb_nd(rng, G, float(rng.choice([0.05, 0.2, 0.4, 0.7])), Delta, Lmax, smp,
                           p_dele=float(rng.choice([0.0, 0.2, 0.4])), n_new=int(rng.integers(0, 3)))
        else:
            H = gen_nd(rng, n, Delta, Lmax, smp)
        if H is not None:
            return G, H
    return None


# (C_V/C_E as a multiple of Delta, range of n): r = 2 Delta L C_E/C_V, so r = 2L/mult
D2_COMBOS = [(1 / 3, (4, 6)), (1.0, (6, 9)), (2.0, (10, 13)), (4.0, (12, 16)), (8.0, (12, 16))]


def suite_d2paper(T, seed=3, count=200):
    """d = 2 with the paper's K: all K/2 shifts are run (identical shifts are solved once)."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        mult, (lo, hi) = D2_COMBOS[k % len(D2_COMBOS)]
        Delta = int(rng.choice([2, 3]))
        CE = float(rng.choice([0.5, 1.0, 3.0]))
        n = int(rng.integers(lo, hi + 1))
        inst = make_2d(rng, n, Delta, X=float(rng.choice([3, 5, 8])), Y=float(rng.choice([3, 5])))
        if inst is None:
            continue
        check_instance(T, rng, inst[0], inst[1], mult * Delta * CE, CE, float(rng.choice([0.1, 0.5, 0.9])),
                       tag=f"d2paper/{seed}/{k}")


def suite_d2smallK(T, seed=4, count=300):
    """DEVIATION: d = 2 with K overridden by 4..12, so that strips and several columns meet small instances.
    Boundary strips have width rho and columns width (K-2) rho/2.  The guarantee that the proof then
    gives is 1 + eps_K with eps_K = 4 lam/(nu K)."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        mult, (lo, hi) = D2_COMBOS[1 + k % (len(D2_COMBOS) - 1)]
        Delta = int(rng.choice([2, 3]))
        CE = float(rng.choice([0.5, 1.0, 3.0]))
        n = int(rng.integers(lo, hi + 1))
        Y = float(rng.choice([5, 8, 12]))
        X = float(rng.choice([2, 3, 5]))
        shear = float(rng.choice([0.0, 0.0, 1.0]))
        inst = make_2d(rng, n, Delta, X=X, Y=Y, shear=shear)
        if inst is None:
            continue
        check_instance(T, rng, inst[0], inst[1], mult * Delta * CE, CE, 0.5, K=int(rng.choice([4, 6, 8, 12])),
                       tag=f"d2smallK/{seed}/{k}")


def suite_tall(T, seed=5, count=120):
    """The paper's K, Delta = 1: disjoint unit segments in a diagonal band of height about A.
    L/s = 1, so K is as small as it can be (22 for eps = 0.99) and the strips meet the instance."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        ratio, eps = [(4.0, 0.99), (8.0, 0.99), (3.0, 0.99), (2.0, 0.99), (4.0, 0.6)][k % 5]
        Pm = P.paper_parameters(2, 1, 1.0, 1.0, ratio, 1.0, eps)
        Y = Pm.A * float(rng.choice([1.0, 1.15]))
        m = int(min(14, max(7, round(Y * 0.75))))
        smp = box_sampler(rng, 2.5, Y, shear=1.0)
        segs = gen_unit_segments(rng, m, smp)
        segsH = perturb_segments(rng, segs, float(rng.choice([0.1, 0.3, 0.6])), smp,
                                 n_new=int(rng.integers(0, 3)))
        if len(segs) < 2 or len(segsH) < 2:
            continue
        CE = float(rng.choice([0.5, 1.0, 3.0]))
        check_instance(T, rng, segs_graph(segs), segs_graph(segsH), ratio * CE, CE, eps,
                       n_shift_ilp=6, tag=f"tall/{seed}/{k}")


def suite_tall2(T, seed=15, count=30):
    """The paper's K with Delta = 2 (plane paths and cycles in a diagonal band of height about A)."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        ratio = [8.0, 16.0, 6.0, 8.0][k % 4]
        Y = float(rng.choice([34, 40]))
        smp = box_sampler(rng, 2.0, Y, shear=1.0)
        G = gen_nd(rng, int(1.5 * Y), 2, 1.3, smp, p_edge=1.0)
        if G is None:
            continue
        H = perturb_nd(rng, G, float(rng.choice([0.03, 0.08, 0.12])), 2, 1.3, smp, p_delv=0.03,
                       n_new=int(rng.integers(0, 3)), p_dele=float(rng.choice([0.0, 0.1])), smin=0.95)
        if H is None or P.class_parameters(G, H)[0] != 2:
            continue
        check_instance(T, rng, G, H, ratio, 1.0, 0.99, n_shift_ilp=2, n_rand=4, tag=f"tall2/{seed}/{k}")


def gen_tall_adversarial(rng, ratio, eps, tiny=False):
    """Disjoint unit segments G along a diagonal band of height A (one or two endpoints in every
    strip position), and H = every segment translated by a vector t with nu/(2 C_V) <= |t| < C_E/C_V:
    the edge is then bad (F = eps at both ends) although matching it is cheaper than deleting it,
    so that fixing F on ANY boundary vertex loses something.
    tiny=True: |t| <= 0.02 instead, so that every edge is good and F = pi_0 is (nearly) optimal."""
    Pm = P.paper_parameters(2, 1, 1.0, 1.0, ratio, 1.0, eps)
    m = int(min(14, math.ceil(1.25 * Pm.A / Pm.rho)))
    lo, hi = Pm.nu / (2 * ratio), 1.0 / ratio
    segs, pts = [], []
    for i in range(m):
        for _ in range(300):
            c2 = (i + rng.uniform(0.2, 0.8)) * Pm.A / m
            c = np.array([c2 + rng.uniform(0, 1.5), c2])
            th = math.pi / 2 + rng.uniform(-0.7, 0.7)
            h = 0.5 * np.array([math.cos(th), math.sin(th)])
            a, b = c - h, c + h
            if all(np.linalg.norm(a - q) >= 1.3 and np.linalg.norm(b - q) >= 1.3 for q in pts):
                segs.append((a, b)); pts += [a, b]
                break
    segsH, ptsH = [], []
    for a, b in segs:
        for _ in range(300):
            ph = rng.uniform(0, 2 * math.pi)
            mag = rng.uniform(0.005, 0.02) if tiny else rng.uniform(lo * 1.02, lo + 0.9 * (hi - lo))
            tv = mag * np.array([math.cos(ph), math.sin(ph)])
            a2, b2 = a + tv, b + tv
            if all(np.linalg.norm(a2 - q) >= 1 and np.linalg.norm(b2 - q) >= 1 for q in ptsH):
                segsH.append((a2, b2)); ptsH += [a2, b2]
                break
    return segs, segsH


def suite_talladv(T, seed=12, count=100):
    """The paper's K, Delta = 1, built so that fixing F on any boundary vertex costs something.
    The bound (b) is then not vacuous: most shifts have boundary vertices and lose there."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        ratio, eps = [(4.0, 0.99), (8.0, 0.99), (3.0, 0.99), (4.0, 0.7), (2.0, 0.99)][k % 5]
        segs, segsH = gen_tall_adversarial(rng, ratio, eps)
        if len(segs) < 2 or len(segsH) < 2:
            continue
        CE = float(rng.choice([0.5, 1.0, 3.0]))
        check_instance(T, rng, segs_graph(segs), segs_graph(segsH), ratio * CE, CE, eps,
                       n_shift_ilp=6, tag=f"talladv/{seed}/{k}")


def suite_literalterms(T, seed=13, count=150):
    """OTHER READING: line 5 of Algorithm 1 read alone, without the edges to boundary vertices.
    Not a test of the paper's algorithm (the appendix says how these terms are counted); expected to fail."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        if k % 3 == 0:
            ratio, eps = [(4.0, 0.99), (3.0, 0.99)][(k // 3) % 2]
            segs, segsH = gen_tall_adversarial(rng, ratio, eps, tiny=True)
            G, H, CV, K = segs_graph(segs), segs_graph(segsH), ratio, None
        else:
            Delta = int(rng.choice([2, 3]))
            inst = make_2d(rng, int(rng.integers(9, 14)), Delta, X=3.0, Y=float(rng.choice([8, 12])))
            if inst is None:
                continue
            G, H, CV, K, eps = inst[0], inst[1], float(rng.choice([2.0, 4.0])) * Delta, int(rng.choice([4, 6, 8])), 0.5
        try:
            pi, cost, info = P.ptas(G, H, CV, 1.0, eps, K=K, full_output=True, boundary_edge_terms=False)
            pi2, cost2, info2 = P.ptas(G, H, CV, 1.0, eps, K=K, full_output=True)
        except P.StateBlowup:
            continue
        T.stat("instances")
        g, _ = ilp(G, H, CV, 1.0)
        Pm = info["params"]
        bound = (1 + eps) * g if K is None else (1 + 4 * Pm.lam / (Pm.nu * Pm.K)) * g
        if K is None:
            T.check("literal line 5, the paper's K: Cost <= (1+eps) GGD", leq(cost, bound),
                    f"tag literalterms/{seed}/{k}: cost {cost:.6f}, GGD {g:.6f}, eps {eps}, appendix reading {cost2:.6f}")
            T.check("appendix reading on the same instances: Cost <= (1+eps) GGD", leq(cost2, bound),
                    f"tag literalterms/{seed}/{k}")
        else:
            T.check("literal line 5, small K: Cost <= (1+eps_K) GGD", leq(cost, bound),
                    f"tag literalterms/{seed}/{k}: cost {cost:.6f}, GGD {g:.6f}")
        T.check("literal line 5: returned cost equals that of the appendix reading", close(cost, cost2),
                f"tag literalterms/{seed}/{k}: {cost:.6f} vs {cost2:.6f}, GGD {g:.6f}")
        T.smax("max Cost(literal line 5)/GGD", cost / g if g > 0 else 1.0)
        T.smax("max Cost(appendix reading)/GGD", cost2 / g if g > 0 else 1.0)
        seen = set()
        for sh, sh2 in zip(info["shifts"], info2["shifts"]):
            if sh["key"] in seen:
                continue
            seen.add(sh["key"])
            T.check("literal line 5: Cost(pi_j) equals that of the appendix reading (per distinct shift)",
                    close(sh["cost"], sh2["cost"]), f"tag literalterms/{seed}/{k} j={sh['j']}")


def gen_lattice_2d(rng, n, X, Y, Delta):
    """G on the integer lattice with edges of length 1, sqrt 2 or 2, H on the lattice (1/4)Z^2."""
    cells = [(i, j) for i in range(X + 1) for j in range(Y + 1)]
    V = np.array([cells[k] for k in rng.choice(len(cells), size=min(n, len(cells)), replace=False)], float)
    occupied = {tuple(v) for v in V}
    pairs = [(i, j) for i in range(len(V)) for j in range(i + 1, len(V))
             if np.linalg.norm(V[i] - V[j]) <= 2 + 1e-9 and tuple((V[i] + V[j]) / 2) not in occupied]
    pairs = [pairs[k] for k in rng.permutation(len(pairs))] if pairs else []
    E = add_edges(rng, V, [], Delta, 2.0 + 1e-9, 0.8, pairs=pairs)
    if not E:
        return None
    G = drop_isolated(V, E)
    V, E = G
    steps = [np.array(v) for v in ((0.25, 0), (-0.25, 0), (0, 0.25), (0, -0.25), (0.5, 0), (0, 0.5), (0, -0.5),
                                   (1, 0), (-1, 0), (0, 1), (0, -1))]
    W = V.copy()
    for u in rng.permutation(len(V)):
        if rng.random() < 0.6:
            z = V[u] + steps[int(rng.integers(len(steps)))]
            if all(np.linalg.norm(z - W[x]) >= 0.75 for x in range(len(V)) if x != u):
                W[u] = z
    keep = [e for e in E if rng.random() > 0.2]
    E2 = add_edges(rng, W, [], Delta, 2.3, 1.0, pairs=keep)
    E2 = add_edges(rng, W, E2, Delta, 2.0, 0.15)
    if not E2:
        return None
    H = drop_isolated(W, E2)
    return (G, H) if in_class(G) and in_class(H) else None


def suite_d2lattice(T, seed=14, count=150):
    """DEVIATION (small K on 4/5 of the instances): d = 2 on lattices, vertices exactly on strip borders.
    Edges of length exactly rho, etc.: tests the half-open/closed conventions."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        Delta = 2
        inst = None
        for _ in range(30):
            inst = gen_lattice_2d(rng, int(rng.integers(8, 15)), X=int(rng.choice([2, 3, 4])), Y=int(rng.choice([5, 7, 9])), Delta=Delta)
            if inst is not None:
                break
        if inst is None:
            continue
        mult = float(rng.choice([2.0, 4.0, 8.0]))
        Pm = P.paper_parameters(2, *P.class_parameters(*inst), mult * Delta, 1.0, 0.5)
        if any(abs((x / Pm.w) - round(x / Pm.w)) < 1e-12 for x in inst[0][0][:, 1]):
            T.stat("instances with a vertex of G exactly on the border of a strip")
        check_instance(T, rng, inst[0], inst[1], mult * Delta, 1.0, 0.5,
                       K=None if k % 5 == 0 else int(rng.choice([4, 6])), tag=f"d2lattice/{seed}/{k}")


def suite_example(T=None):
    """A hand-made instance on which reading line 5 of Algorithm 1 without the appendix breaks the bound."""
    ys = [0.2, 2.2, 4.2, 6.2, 8.2, 9.2]
    VG = np.array([p for i, y in enumerate(ys) for p in ((2.0 * i, y), (2.0 * i, y + 1))])
    E = [(2 * i, 2 * i + 1) for i in range(6)]
    G, H = (VG, E), (VG + np.array([0.01, 0.0]), E)
    CV, CE, eps = 4.0, 1.0, 0.99
    g, _ = ilp(G, H, CV, CE)
    gb = repo_ilp(G[0], E, H[0], E, CV, CE)[0]
    print("\n=== example: six vertical unit segments, H = G + (0.01, 0), C_V = 4, C_E = 1, eps = 0.99 ===")
    print(f"  in the class: {in_class(G) and in_class(H)}; (Delta, s, L) = {P.class_parameters(G, H)}")
    print(f"  GGD = {g:.6f} (own ILP), {gb:.6f} (../ggd_exact.py); (1+eps) GGD = {(1 + eps) * g:.6f}")
    for flag, name in ((True, "edges to boundary vertices counted (appendix, 'Decomposition')"),
                       (False, "line 5 of Algorithm 1 read alone (these edges not counted)")):
        pi, cost, info = P.ptas(G, H, CV, CE, eps, full_output=True, boundary_edge_terms=flag)
        Pm = info["params"]
        print(f"  {name}:\n    K = {Pm.K}, A = {Pm.A}, rho = {Pm.rho}; cost returned = {cost:.6f}; "
              f"costs of the {Pm.K // 2} shifts: {[round(sh['cost'], 2) for sh in info['shifts']]}")


def suite_brute(T, seed=6, count=120):
    """Tiny instances (at most 6 vertices per graph), d = 1 and 2: also against brute force over all matchings.
    Includes C_V <= C_E, where the sweep is itself close to a brute force."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        d = 1 + k % 2
        CE = 1.0
        ratio = float(rng.choice([0.5, 1.0, 2.0, 6.0, 12.0]))
        n = int(rng.integers(3, 6 if ratio <= 1 else 7))
        inst = make_1d(rng, n) if d == 1 else make_2d(rng, n, int(rng.choice([2, 3])), X=3.0, Y=3.0)
        if inst is None or len(inst[0][0]) > 6 or len(inst[1][0]) > 6:
            continue
        check_instance(T, rng, inst[0], inst[1], ratio * CE, CE, 0.5,
                       K=None if (d == 1 or k % 4 < 2) else int(rng.choice([4, 6])),
                       do_brute=True, tag=f"brute/{seed}/{k}")


def suite_d3(T, seed=7, count=60):
    """d = 3 (two cut coordinates): the paper's K on half of the instances, a small K on the rest."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        mult, (lo, hi) = [(2.0, (7, 10)), (4.0, (9, 12)), (8.0, (9, 12))][k % 3]
        Delta = int(rng.choice([2, 3]))
        inst = make_2d(rng, int(rng.integers(lo, hi + 1)), Delta, X=3.0, Y=float(rng.choice([3, 6])),
                       d=3, Z=float(rng.choice([2, 5])))
        if inst is None:
            continue
        check_instance(T, rng, inst[0], inst[1], mult * Delta, 1.0, 0.5,
                       K=None if k % 2 == 0 else int(rng.choice([4, 6, 8])), tag=f"d3/{seed}/{k}")


def suite_loose(T, seed=8, count=80):
    """Class parameters that are valid but not tight (Delta + 1, 0.8 s, 1.25 L), d = 1 and 2.
    The theorem is stated for any class containing G and H."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        d = 1 + k % 2
        if d == 1:
            ratio = float(rng.choice([4.0, 8.0, 16.0]))
            inst = make_1d(rng, int(rng.integers(6, 11)))
            K = None
        else:
            Delta = int(rng.choice([2, 3]))
            ratio = float(rng.choice([4.0, 8.0])) * (Delta + 1)
            inst = make_2d(rng, int(rng.integers(8, 12)), Delta, X=3.0, Y=float(rng.choice([4, 8])))
            K = None if k % 4 == 1 else int(rng.choice([4, 6, 8]))
        if inst is None:
            continue
        Dl, s, L = P.class_parameters(*inst)
        check_instance(T, rng, inst[0], inst[1], ratio, 1.0, 0.5, K=K,
                       class_params=(Dl + 1, 0.8 * s, 1.25 * L), tag=f"loose/{seed}/{k}")


def suite_devexh(T, seed=9, count=120):
    """Lemma lem:dev exhaustively on small instances (minimum of ell_pi(u) over all deviating matchings).
    ell_pi(u) depends only on the images of u and its neighbours, so the minimum over ALL matchings
    that deviate at u is a minimum over the injective labellings of u and its neighbours."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        d = 1 + k % 2
        ratio = float(rng.choice([0.5, 1.0, 2.0, 4.0, 8.0, 16.0]))
        inst = make_1d(rng, int(rng.integers(3, 9))) if d == 1 else \
            make_2d(rng, int(rng.integers(4, 9)), int(rng.choice([2, 3])), X=3.0, Y=3.0)
        if inst is None:
            continue
        G, H = inst
        VG, EG = as_graph(G)
        VH, EH = as_graph(H)
        nG, nH = len(VG), len(VH)
        Dl, s, L = P.class_parameters(G, H)
        Pm = P.paper_parameters(d, Dl, s, L, ratio, 1.0, 0.5)
        F, good, t, issues = P.forced_assignment(G, H, ratio, 1.0, Pm.nu)
        T.stat("instances")
        nbr = [[] for _ in range(nG)]
        for a, b in EG:
            nbr[a].append(b); nbr[b].append(a)
        labels = [None] + list(range(nH))
        for u in range(nG):
            best, arg = math.inf, None
            for a in labels:
                if a == F[u]:
                    continue
                for combo in itertools.product(labels, repeat=len(nbr[u])):
                    img = [x for x in (a,) + combo if x is not None]
                    if len(img) != len(set(img)):
                        continue
                    pi = [None] * nG
                    pi[u] = a
                    for y, b in zip(nbr[u], combo):
                        pi[y] = b
                    l = local_cost(G, H, pi, u, ratio, 1.0)
                    if l < best:
                        best, arg = l, pi
            T.smin("min over all deviations of ell_pi(u)/nu", best / Pm.nu)
            T.check("lem:dev (exhaustive over the images of u and its neighbours): min ell_pi(u) >= nu",
                    leq(Pm.nu, best), dump(G, H, ratio, 1.0, 0.5, {"u": u, "pi": arg, "ell": best, "nu": Pm.nu}))


def suite_literalmod(T, seed=10, count=100):
    """OTHER READING: the remainder "(x_i - 2wj) mod A" taken in [0, A), i.e. strips of width w.
    Not a test of the paper's algorithm; expected to fail."""
    for k in range(count):
        rng = np.random.default_rng([seed, k])
        Delta = int(rng.choice([2, 3]))
        mult = float(rng.choice([2.0, 4.0]))
        inst = make_2d(rng, int(rng.integers(8, 13)), Delta, X=3.0, Y=float(rng.choice([8, 12])))
        if inst is None:
            continue
        G, H = inst
        K = int(rng.choice([4, 6]))
        try:
            pi, cost, info = P.ptas(G, H, mult * Delta, 1.0, 0.5, K=K, strip="literal_mod", full_output=True)
        except P.StateBlowup:
            continue
        T.stat("instances")
        seen = set()
        for sh in info["shifts"]:
            if sh["key"] in seen:
                continue
            seen.add(sh["key"])
            T.check("literal mod: no edge of G joins two columns", sh["diag"]["edge_across_columns"] == 0,
                    f"tag literalmod/{seed}/{k} j={sh['j']}")
            T.check("literal mod: pi_j is a matching", sh["is_matching"], f"tag literalmod/{seed}/{k} j={sh['j']}")
            T.check("literal mod: Cost(pi_j) = constant + column minima", close(sh["cost"], sh["dp_total"]),
                    f"tag literalmod/{seed}/{k} j={sh['j']}")


def suite_feasibility(T=None):
    """Numbers on the size of the dynamic program with the paper's parameters."""
    print("\n=== feasibility of the sweep with the paper's parameters ===")
    print("  number of partial injections of n vertices into n vertices (the labellings of a window that")
    print("  contains the whole instance when every vertex of H is a candidate, e.g. C_V = C_E):")
    for n in (6, 8, 10, 12, 14):
        cnt = sum(math.comb(n, k) ** 2 * math.factorial(k) for k in range(n + 1))
        print(f"    n = {n:2d}: {cnt:.3e}")
    print("  paper's constants for Delta = 3, L/s = 1.6, eps = 0.5, d = 2:")
    for ratio in (1, 3, 6, 12, 24):
        Pm = P.paper_parameters(2, 3, 1.0, 1.6, float(ratio), 1.0, 0.5)
        N = (4 / math.pi) * (1 + Pm.rho) * (1 + Pm.A)
        print(f"    C_V/C_E = {ratio:2d}: r/s = {Pm.r:5.2f}  rho/s = {Pm.rho:5.2f}  Q = {Pm.Q:7.1f}  K = {Pm.K:5d}  "
              f"A/s = {Pm.A:8.1f}  N = {N:9.0f}")
    Pm = P.paper_parameters(2, 2, 1.0, 1.0, 1.0, 1.0, 0.1)
    print(f"  remark after thm:B (d=2, Delta=2, C_E=C_V, eps=0.1, L=s): K = {Pm.K}, A/s = {Pm.A:.0f}, "
          f"N = {(4 / math.pi) * (1 + Pm.rho) * (1 + Pm.A):.3g}")
    print("  measured: d = 1, C_V = C_E (window = whole instance, B(u) = all of V^H), cap 3e6 labellings")
    for n in (5, 6, 7, 8, 9):
        rng = np.random.default_rng([11, n])
        for _ in range(20):
            inst = make_1d(rng, n + 1)
            if inst is not None and len(inst[0][0]) == n and len(inst[1][0]) >= n - 1:
                break
        t0 = time.time()
        try:
            pi, cost, info = P.ptas(inst[0], inst[1], 1.0, 1.0, 0.5, full_output=True, state_cap=3_000_000)
            st = info["shifts"][0]["diag"]["max_states"]
            print(f"    |V^G| = {len(inst[0][0])}, |V^H| = {len(inst[1][0])}: {st} labellings in the largest table, "
                  f"{time.time() - t0:.1f} s")
        except P.StateBlowup as e:
            print(f"    |V^G| = {len(inst[0][0])}, |V^H| = {len(inst[1][0])}: more than 3e6 labellings, stopped "
                  f"after {time.time() - t0:.1f} s")


SUITES = {
    "d1": suite_d1, "d1lattice": suite_d1lattice, "d2paper": suite_d2paper, "d2smallK": suite_d2smallK,
    "d2lattice": suite_d2lattice, "tall": suite_tall, "talladv": suite_talladv, "tall2": suite_tall2,
    "brute": suite_brute, "d3": suite_d3, "loose": suite_loose,
    "devexh": suite_devexh, "literalmod": suite_literalmod, "literalterms": suite_literalterms,
    "feasibility": suite_feasibility, "example": suite_example,
}

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--list" in args:
        for k, f in SUITES.items():
            print(f"{k}: {f.__doc__.strip().splitlines()[0]}")
        sys.exit(0)
    names = args or list(SUITES)
    total_fail, t_all = 0, time.time()
    ALL = Tally()
    for name in names:
        t0 = time.time()
        if name in ("feasibility", "example"):
            SUITES[name]()
            continue
        T = Tally()
        SUITES[name](T)
        f = T.report(f"{name}: {SUITES[name].__doc__.strip().splitlines()[0]}")
        print(f"  ({time.time() - t0:.1f} s)")
        if not name.startswith("literal"):
            total_fail += f
            for k_, v_ in T.n.items():
                ALL.n[k_] = ALL.n.get(k_, 0) + v_
            for k_, v_ in T.fail.items():
                ALL.fail[k_] = ALL.fail.get(k_, 0) + v_
            for k_ in ("instances", "instances skipped: sweep table above the cap",
                       "instances where pi_0 is not optimal", "instances where the returned matching is not optimal"):
                if k_ in T.stats:
                    ALL.stat(k_, T.stats[k_])
    if len(names) > 1:
        ALL.report("ALL SUITES TOGETHER (without literalmod, literalterms)")
    print(f"\nTOTAL failed checks (excluding the suites literalmod and literalterms, which test other readings "
          f"of the text): {total_fail}"
          f"   [{time.time() - t_all:.1f} s]")
