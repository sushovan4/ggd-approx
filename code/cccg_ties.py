"""
Comparison table of the applied benchmarks with explicit tie-breaking.  np.argsort is not stable and its order among equal values
differs between machines, and the data sets contain congruent graphs, so k-NN accuracies can depend on the platform.  For every
measure and C_V: accuracy at the best k with ties broken by index (stable sort, reproducible), and the mean and range over 200 random
tie-breakings, where values within 1e-9 count as equal; k and C_V chosen as in the paper, and a vote tie goes to the class of the nearest neighbour among the tied classes.
Usage: cccg_ties.py RESULTS_ROOT      (reads RESULTS_ROOT/cccg_<name>_cv<c>/ and RESULTS_ROOT/cccg_fixed_delta/)
"""
import sys, glob, os, json, collections
import numpy as np

ROOT = sys.argv[1]; NAMES = ("letters", "passiflora", "characters", "artificial"); CVS = ("0.25", "0.5", "1", "2", "4"); KS = (1, 3, 5, 7, 9); LOWER = ("lb", "rggd_delta")


def load(d):
    P = [np.load(f) for f in sorted(glob.glob(f"{d}/*task*.npz"))]
    labels = P[0]["labels"].astype(str); n = len(labels); keys = [k for k in ("ggd", "lb", "rggd_delta", "ub", "haus") if k in P[0].files]; M = {}
    for k in keys:
        A = np.full((n, n), np.nan)
        for p in P:
            for r, i in enumerate(p["rows"]): A[i] = np.where(np.isnan(A[i]), p[k][r], A[i])
        B = A.T; both = ~np.isnan(A) & ~np.isnan(B)
        S = np.where(both, np.fmax(A, B) if k in LOWER else (A + B) / 2 if k == "ggd" else np.fmin(A, B), np.where(np.isnan(A), B, A))
        np.fill_diagonal(S, 0.0)
        if not np.isnan(S).all(): M[k] = S
    if "passiflora" in d: labels = np.array([x[0] for x in P[0]["names"].astype(str)])
    return M, labels


def acc(M, labels, rng=None):
    n = len(labels); M = np.round(M.astype(float), 9); np.fill_diagonal(M, np.inf); out = {}
    if rng is None: order = np.argsort(M, axis=1, kind="stable")
    else:
        p = rng.permutation(n); order = p[np.argsort(M[:, p], axis=1, kind="stable")]
    for k in KS:
        out[k] = 100 * np.mean([collections.Counter(labels[order[i, :k]]).most_common(1)[0][0] == labels[i] for i in range(n)])
    return out


def summary(M, labels, draws=200):
    st = acc(M, labels); k = max(KS, key=lambda x: st[x]); rng = np.random.default_rng(0)
    ds = [acc(M, labels, rng) for _ in range(draws)]; best = [max(d.values()) for d in ds]
    return dict(stable=st[k], k=k, mean=float(np.mean(best)), lo=float(np.min(best)), hi=float(np.max(best)))


rep = {}
for nm in NAMES:
    rows = {}
    for c in CVS:
        d = f"{ROOT}/cccg_{nm}_cv{c}"
        if os.path.isdir(d) and glob.glob(d + "/*task*.npz"):
            M, labels = load(d)
            for k, v in M.items(): rows.setdefault(k, {})[c] = summary(v, labels)
        z = np.load(f"{ROOT}/cccg_fixed_delta/{nm}_cv{float(c):g}.npz")
        lab = z["labels"].astype(str)
        rows.setdefault("rggd_delta_fixed", {})[c] = summary(z["fixed"], lab)
        rows.setdefault("rggd_delta_pair", {})[c] = summary(z["pairwise"], lab)
    rep[nm] = rows
    print(f"== {nm} (Delta = {int(z['Delta'])})")
    for k, v in rows.items():
        b = max(v.items(), key=lambda x: x[1]["stable"]); one = v.get("1")
        print(f"  {k:17s} C_V=1: {one['stable']:.1f} k={one['k']} [random ties {one['mean']:.1f}, {one['lo']:.1f}-{one['hi']:.1f}]   tuned: {b[1]['stable']:.1f} at C_V={b[0]} k={b[1]['k']} [{b[1]['mean']:.1f}, {b[1]['lo']:.1f}-{b[1]['hi']:.1f}]", flush=True)
json.dump(rep, open(f"{ROOT}/cccg_fixed_delta/ties.json", "w"), indent=1)
