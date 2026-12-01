"""
IAM Letter study: exact GGD vs its polynomial-time bounds, GMD and edge-Hausdorff.

For each test graph of a distortion level, computes distances to all 750 training graphs and to the
15 prototypes:
  ggd_<CV>_<CE>   exact GGD (ILP)                          for (CV,CE) in WEIGHTS
  lb_<CV>_<CE>    d_LB (Lemma 1 lower bound)
  ub_<CV>_<CE>    cost of the assignment matching (upper bound): linear assignment on
                  CV|u-v| + CE * (star mismatch), evaluated exactly
  gmd             Graph Mover's Distance (ggdlib implementation, CV=4, CE=1, as in CCCG 2023)
  hedge           in-place edge-Hausdorff distance (max-min over segments, symmetrized), + vertex term
Also records n, m, max degree, min vertex separation and max edge length of every graph.
Usage: letter_study.py GGDLIB_DIR LEVEL TASK NTASKS OUT_DIR
"""
import sys, os, json, glob, time
import numpy as np
from scipy.optimize import linear_sum_assignment
from ggd_exact import ggd_ilp
from letter_common import *

GGDLIB, LEVEL, TASK, NTASKS, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
WEIGHTS = [(float(w), 1.0) for w in os.environ.get("CVS", "1,4").split(",")]
Graph, Point, GMD = ggdlib(GGDLIB)


train, test = split(GGDLIB, LEVEL, "train"), split(GGDLIB, LEVEL, os.environ.get("QSPLIT", "test"))
protos = sorted(glob.glob(f"{GGDLIB}/data/Letter/PROTOTYPE/*.json"))
proto_names = [os.path.basename(p)[0] for p in protos]
graphs = {}
for name, _ in train + test:
    graphs[name] = load(f"{GGDLIB}/data/Letter/json/{LEVEL}/{name}.json")
for p, nm in zip(protos, proto_names):
    graphs["proto_" + nm] = load(p, nm)
cols = [n for n, _ in train] + ["proto_" + nm for nm in proto_names]
mine = [i for i in range(len(test)) if i % NTASKS == TASK]
keys = [f"{k}_{cv:g}_{ce:g}" for cv, ce in WEIGHTS for k in ("ggd", "lb", "ub")] + ["gmd", "hedge"]
res = {k: np.full((len(mine), len(cols)), np.nan) for k in keys}
t0 = time.time()
for qi, ti in enumerate(mine):
    VG, EG, idG = graphs[test[ti][0]]
    gG = to_ggdlib(Graph, Point, VG, EG, ["u" + i for i in idG])
    for cj, cname in enumerate(cols):
        VH, EH, idH = graphs[cname]
        for cv, ce in WEIGHTS:
            tag = f"_{cv:g}_{ce:g}"
            res["ggd" + tag][qi, cj] = ggd_ilp(VG, EG, VH, EH, cv, ce)[0]
            res["lb" + tag][qi, cj] = d_lb(VG, EG, VH, EH, cv, ce)
            res["ub" + tag][qi, cj] = ub_assignment(VG, EG, VH, EH, cv, ce)
        try:
            res["gmd"][qi, cj] = GMD(gG, to_ggdlib(Graph, Point, VH, EH, ["v" + i for i in idH]), 4.0, 1.0, 10000, False)[0]
        except Exception:
            res["gmd"][qi, cj] = np.nan
        res["hedge"][qi, cj] = hedge(VG, EG, VH, EH)
    print(f"test {ti} ({test[ti][1]}): {time.time()-t0:.0f}s", flush=True)
os.makedirs(OUT, exist_ok=True)
np.savez(f"{OUT}/{LEVEL}_{os.environ.get('TAG','')}task{TASK}.npz", test_idx=np.array(mine), **res,
         test_names=np.array([test[i][0] for i in mine]), test_cls=np.array([test[i][1] for i in mine]),
         cols=np.array(cols), train_cls=np.array([c for _, c in train] + proto_names),
         params=json.dumps({k: params(graphs[k][0], graphs[k][1]) for k in graphs}))
print("done", time.time() - t0)
