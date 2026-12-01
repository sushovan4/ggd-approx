"""Leave-one-out k-NN accuracy (best k in {1,3,5,7,9}, the protocol of Chambers et al.) for every measure of
cccg_study.py, from the upper-triangular task files; upper bounds are symmetrized by the minimum, lower bounds by
the maximum, exact values by the mean.
Usage: cccg_report.py RESULTS_DIR [RESULTS_DIR ...]"""
import sys, glob, collections, numpy as np

LOWER = ("lb", "rggd_delta")
MERGE = {"artificial": {"variation17": "variation16", "variation03": "variation02"}}   # congruent prototypes

def load(d):
    P = [np.load(f) for f in sorted(glob.glob(f"{d}/*task*.npz"))]
    labels = P[0]["labels"]; n = len(labels)
    keys = [k for k in P[0].files if k not in ("rows", "labels", "names", "cv")]
    M = {k: np.full((n, n), np.nan) for k in keys}
    for p in P:
        for r, i in enumerate(p["rows"]):
            for k in keys: M[k][i] = np.where(np.isnan(M[k][i]), p[k][r], M[k][i])
    for k in keys:
        A = M[k]; B = A.T
        both = ~np.isnan(A) & ~np.isnan(B)
        if k in LOWER: S = np.where(both, np.fmax(A, B), np.where(np.isnan(A), B, A))
        elif k == "ggd": S = np.where(both, (A + B) / 2, np.where(np.isnan(A), B, A))
        else: S = np.where(both, np.fmin(A, B), np.where(np.isnan(A), B, A))
        np.fill_diagonal(S, 0.0); M[k] = S
    names = P[0]["names"]
    if "passiflora" in d: labels = np.array([x[0] for x in names])      # the authors' labels: first character (7 groups)
    return M, labels, float(P[0]["cv"])

def loo(M, labels, ks=(1, 3, 5, 7, 9)):
    n = len(labels); M = np.where(np.isnan(M), np.inf, M).copy(); np.fill_diagonal(M, np.inf)
    order = np.argsort(M, 1); best = (0, None)
    for k in ks:
        pred = [collections.Counter(labels[order[i, :k]]).most_common(1)[0][0] for i in range(n)]
        acc = 100 * np.mean(np.array(pred) == labels)
        if acc > best[0]: best = (acc, k)
    return best

for d in sys.argv[1:]:
    M, labels, cv = load(d); n = len(labels)
    miss = {k: int(np.isnan(M[k]).sum()) for k in M}
    print(f"== {d}: {n} graphs, {len(set(labels))} classes, C_V = {cv}; missing entries: { {k: v for k, v in miss.items() if v} }")
    print("   " + "  ".join(f"{k} {loo(M[k], labels)[0]:.1f} ({loo(M[k], labels)[1]})" for k in ("ggd", "lb", "rggd_delta", "ub", "haus") if k in M))
    mg = next((v for key, v in MERGE.items() if key in d), None)
    if mg:
        lm = np.array([mg.get(str(x), str(x)) for x in labels])
        print("   merged congruent classes: " + "  ".join(f"{k} {loo(M[k], lm)[0]:.1f}" for k in ("ggd", "rggd_delta", "haus") if k in M))
