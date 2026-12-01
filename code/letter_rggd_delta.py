"""
Injective relaxed distance RGGD_Delta on IAM Letter: validation and test drawings against the training
set and the 15 prototypes, for C_V in CVS (C_E = 1). Delta is the class parameter of the level: the
maximum degree over all its drawings and the prototypes.
Usage: letter_rggd_delta.py GGDLIB_DIR LEVEL TASK NTASKS OUT_DIR
"""
import sys, os, glob, json, time
import numpy as np
from letter_common import load, split, deg, rggd_delta

GGDLIB, LEVEL, TASK, NTASKS, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
CVS = [0.5, 1.0, 2.0, 4.0]
J = f"{GGDLIB}/data/Letter/json/{LEVEL}"
train, val, test = (split(GGDLIB, LEVEL, s) for s in ("train", "validation", "test"))
protos = sorted(glob.glob(f"{GGDLIB}/data/Letter/PROTOTYPE/*.json"))
pnames = [os.path.basename(p)[0] for p in protos]
G = {n: load(f"{J}/{n}.json")[:2] for n, _ in train + val + test}
for p, nm in zip(protos, pnames):
    G["proto_" + nm] = load(p, nm)[:2]
Delta = int(max(deg(V, E).max() for V, E in G.values() if len(E)))
cols = [n for n, _ in train] + ["proto_" + nm for nm in pnames]
queries = [(n, c, "validation") for n, c in val] + [(n, c, "test") for n, c in test]
mine = [i for i in range(len(queries)) if i % NTASKS == TASK]
R = np.zeros((len(CVS), len(mine), len(cols)))
t0 = time.time()
for qi, i in enumerate(mine):
    VQ, EQ = G[queries[i][0]]
    for cj, c in enumerate(cols):
        V, E = G[c]
        for a, cv in enumerate(CVS):
            R[a, qi, cj] = rggd_delta(VQ, EQ, V, E, cv, 1.0, Delta)
    if qi % 20 == 0: print(f"{qi}/{len(mine)} {time.time()-t0:.0f}s", flush=True)
os.makedirs(OUT, exist_ok=True)
np.savez(f"{OUT}/{LEVEL}_task{TASK}.npz", R=R, cvs=np.array(CVS), delta=Delta, idx=np.array(mine),
         qnames=np.array([queries[i][0] for i in mine]), qcls=np.array([queries[i][1] for i in mine]),
         qsplit=np.array([queries[i][2] for i in mine]), cols=np.array(cols),
         ccls=np.array([c for _, c in train] + pnames))
print("done", time.time() - t0, "Delta", Delta)
