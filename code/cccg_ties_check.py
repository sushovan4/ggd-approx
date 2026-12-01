"""Check of the tie-breaking summary: for every measure, the mean over random tie-breakings of the best-k accuracy (what
cccg_ties.py reports) against the best k of the mean accuracy over the same tie-breakings. Usage: cccg_ties_check.py RESULTS_ROOT"""
import sys, os, glob, importlib.util, io, contextlib
import numpy as np
ROOT = sys.argv[1]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cccg_ties.py")).read().split("\nrep = {}")[0]
ns = {"sys": sys}; exec(compile(src, "cccg_ties_head", "exec"), ns)
load, acc, KS, CVS = ns["load"], ns["acc"], ns["KS"], ns["CVS"]
def both(M, labels, draws=200):
    rng = np.random.default_rng(0); ds = [acc(M, labels, rng) for _ in range(draws)]
    return float(np.mean([max(d.values()) for d in ds])), max(float(np.mean([d[k] for d in ds])) for k in KS)
for nm in ("artificial", "letters", "passiflora", "characters"):
    rows = {}
    for c in CVS:
        d = f"{ROOT}/cccg_{nm}_cv{c}"
        if os.path.isdir(d) and glob.glob(d + "/*task*.npz"):
            M, labels = load(d)
            for k, v in M.items(): rows.setdefault(k, {})[c] = both(v, labels)
        z = np.load(f"{ROOT}/cccg_fixed_delta/{nm}_cv{float(c):g}.npz"); rows.setdefault("rggd_delta_fixed", {})[c] = both(z["fixed"], z["labels"].astype(str))
    print("==", nm)
    for k, v in rows.items():
        one = v.get("1"); bm = max(x[0] for x in v.values()); bk = max(x[1] for x in v.values())
        print(f"  {k:18s} C_V=1: mean of best-k {one[0]:.1f} | best k of mean {one[1]:.1f}    best C_V: {bm:.1f} | {bk:.1f}", flush=True)
