"""
The four datasets of Chambers et al. (CCCG 2026), "Comparing distances for embedded graphs": letters (IAM, filtered
to 450), Passiflora leaves (114), Chinese characters (462, from Cheong et al.), synthetic ("artificial", 399).
For every pair of graphs (j > i, rows i of this task) we record
  ggd (exact ILP), lb = RGGD, rggd_delta, ub = assignment bound, haus (sampled Hausdorff, their method 2).
k-NN with leave-one-out and the best k in {1,3,5,7,9}, their protocol, is done by cccg_report.py.
Usage: cccg_study.py DATA_ROOT NAME TASK NTASKS OUT_DIR [CV=1.0] [KEYS=all|cv]
  KEYS=cv computes only the measures that depend on C_V (ggd, lb, rggd_delta, ub).
"""
import sys, os, glob, re, time
import numpy as np
from scipy.spatial import cKDTree
from letter_common import load, d_lb, rggd_delta, ub_assignment, deg
from ggd_exact import ggd_ilp

ROOT, NAME, TASK, NTASKS, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
CV = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
CE = 1.0
ONLY_CV = len(sys.argv) > 7 and sys.argv[7] == "cv"
SUB = {'letters': 'letters/filtered_letters', 'passiflora': 'passiflora/json', 'artificial': 'artificial/artificial_data', 'characters': 'strokes_full/gxl_json'}[NAME]
files = sorted(glob.glob(f"{ROOT}/{SUB}/*.json")); base = [os.path.basename(f)[:-5] for f in files]
if NAME == 'letters': labels = [b[0] for b in base]
elif NAME == 'passiflora': labels = [re.sub(r'^\d+', '', re.sub(r'\d+$', '', b)) for b in base]
else: labels = [b.split('_')[0] for b in base]
G = [load(f)[:2] for f in files]; n = len(G)


def samples(V, E, ds):
    P = [V]
    for a, b in E:
        m = int(np.ceil(np.linalg.norm(V[b] - V[a]) / ds))
        if m > 1: P.append(V[a] + (V[b] - V[a]) * (np.arange(1, m) / m)[:, None])
    return np.vstack(P)


scale = np.median([np.linalg.norm(V[a] - V[b]) for V, E in G for a, b in E]) if any(len(E) for _, E in G) else 1.0
DS = scale / 10                                            # their method 2 samples each edge; we sample at a tenth of the median edge


def hausdorff(VG, EG, VH, EH):
    A, B = samples(VG, EG, DS), samples(VH, EH, DS)
    return float(max(cKDTree(B).query(A)[0].max(), cKDTree(A).query(B)[0].max()))


keys = ("ggd", "lb", "rggd_delta", "ub") if ONLY_CV else ("ggd", "lb", "rggd_delta", "ub", "haus")
rows = [i for i in range(n) if i % NTASKS == TASK]
res = {k: np.full((len(rows), n), np.nan) for k in keys}
t0 = time.time()
for ri, i in enumerate(rows):
    VG, EG = G[i]
    for j in range(i + 1, n):
        VH, EH = G[j]
        Delta = max(deg(VG, EG).max() if len(EG) else 1, deg(VH, EH).max() if len(EH) else 1)
        res["ggd"][ri, j] = ggd_ilp(VG, EG, VH, EH, CV, CE)[0]
        res["lb"][ri, j] = d_lb(VG, EG, VH, EH, CV, CE)
        res["rggd_delta"][ri, j] = rggd_delta(VG, EG, VH, EH, CV, CE, Delta)
        res["ub"][ri, j] = ub_assignment(VG, EG, VH, EH, CV, CE)
        if "haus" in res: res["haus"][ri, j] = hausdorff(VG, EG, VH, EH)
    print(f"row {i} ({labels[i]}) done, {n - i - 1} pairs, {time.time() - t0:.0f}s", flush=True)
os.makedirs(OUT, exist_ok=True)
np.savez(f"{OUT}/{NAME}_task{TASK}.npz", rows=np.array(rows), labels=np.array(labels), names=np.array(base), cv=CV, **res)
print("done", f"{time.time() - t0:.0f}s")
