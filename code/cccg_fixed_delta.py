"""
RGGD_Delta on the four data sets of Chambers et al. with one fixed Delta per data set, the maximum degree occurring in it, as in
the definition of the metric; cccg_study.py used the larger maximum degree of each pair, which changes the ground cost from
pair to pair.  The pairwise version is recomputed here to reproduce the numbers of that study.
Leave-one-out k-NN with the best k in {1,3,5,7,9}, at C_V in {1/4,1/2,1,2,4}, C_E = 1; labels as in cccg_study.py / cccg_report.py.
Usage: cccg_fixed_delta.py DATA_ROOT NAME OUT_DIR
"""
import sys, os, glob, re, json, time, collections
import numpy as np
from letter_common import load, rggd_delta, deg

ROOT, NAME, OUT = sys.argv[1:4]
SUB = {'letters': 'letters/filtered_letters', 'passiflora': 'passiflora/json', 'artificial': 'artificial/artificial_data', 'characters': 'strokes_full/gxl_json'}[NAME]
files = sorted(glob.glob(f"{ROOT}/{SUB}/*.json")); base = [os.path.basename(f)[:-5] for f in files]
if NAME == 'letters': labels = [b[0] for b in base]
elif NAME == 'passiflora': labels = [b[0] for b in base]                  # the authors' labels: first character (7 groups)
else: labels = [b.split('_')[0] for b in base]
labels = np.array(labels); G = [load(f)[:2] for f in files]; n = len(G)
md = [int(deg(V, E).max()) if len(E) else 1 for V, E in G]; DELTA = max(md)
KS = (1, 3, 5, 7, 9); CVS = (0.25, 0.5, 1.0, 2.0, 4.0)


def loo(M):
    M = M.copy(); np.fill_diagonal(M, np.inf); order = np.argsort(M, 1); best = (0.0, None, None)
    for k in KS:
        c = np.array([collections.Counter(labels[order[i, :k]]).most_common(1)[0][0] == labels[i] for i in range(n)])
        if 100 * c.mean() > best[0]: best = (100 * float(c.mean()), k, int(c.sum()))
    return best


res = {"name": NAME, "n": n, "classes": len(set(labels)), "Delta": DELTA, "maxdeg_histogram": {str(k): v for k, v in collections.Counter(md).items()}}
for cv in CVS:
    F, P = np.zeros((n, n)), np.zeros((n, n)); t0 = time.time()
    for i in range(n):
        VG, EG = G[i]
        for j in range(i + 1, n):
            VH, EH = G[j]
            F[i, j] = F[j, i] = rggd_delta(VG, EG, VH, EH, cv, 1.0, DELTA)
            P[i, j] = P[j, i] = rggd_delta(VG, EG, VH, EH, cv, 1.0, max(md[i], md[j]))
    res[str(cv)] = dict(fixed=loo(F), pairwise=loo(P), seconds=time.time() - t0)
    print(NAME, cv, res[str(cv)], flush=True)
    np.savez_compressed(f"{OUT}/{NAME}_cv{cv:g}.npz", fixed=F, pairwise=P, labels=labels, names=np.array(base), Delta=DELTA)
json.dump(res, open(f"{OUT}/{NAME}.json", "w"), indent=1)
print("Delta", DELTA, res["maxdeg_histogram"])
