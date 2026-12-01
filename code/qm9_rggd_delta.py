"""
Companion to qm9_study.py: the injective relaxed distance RGGD_Delta (Delta = 4) for the same
conformer pairs and decoys, for C_V in {0.5, 1, 2, 4}, C_E = 1. Run with the same NMOL, K, NTASKS as
qm9_study.py so that molecules, conformers and decoys coincide; rows are joined on (mol, kind, conf).
Usage: qm9_rggd_delta.py SDF NMOL K TASK NTASKS OUT_DIR
"""
import sys, os, json, time
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from ggd_exact import ggd_ilp
from letter_common import params, rggd_delta

SDF, NMOL, K, TASK, NTASKS, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
CVS, DELTA = (0.5, 1.0, 2.0, 4.0), 4
CV = 1.0
CE = 1.0
rng = np.random.default_rng(0)
sup = Chem.SDMolSupplier(SDF, removeHs=False, sanitize=True)
N = len(sup)
idx = rng.choice(N, 4 * NMOL, replace=False)            # oversample; some molecules fail to embed


def graph(mol, conf_id=-1):
    V = np.array(mol.GetConformer(conf_id).GetPositions())
    E = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    return V, E


def kabsch(P, Q):
    """Rigid motion (with reflection excluded) aligning Q onto P in least squares; returns moved Q."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (Q - qc).T @ (P - pc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return (Q - qc) @ R.T + pc


def pca_align(V):
    Vc = V - V.mean(0)
    w, U = np.linalg.eigh(Vc.T @ Vc)
    return Vc @ U[:, ::-1]


mols = []
for i in idx:
    if len(mols) >= NMOL: break
    mol = sup[int(i)]
    if mol is None or mol.GetNumAtoms() < 4: continue
    m2 = Chem.Mol(mol)
    try:
        cids = AllChem.EmbedMultipleConfs(m2, numConfs=K, randomSeed=int(i) % 100000, clearConfs=True)
        if len(cids) < K: continue
        AllChem.MMFFOptimizeMoleculeConfs(m2, maxIters=500)
    except Exception:
        continue
    mols.append((int(i), mol, m2))
mine = [j for j in range(len(mols)) if j % NTASKS == TASK]
heavy = lambda mol: sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
rows = []
t0 = time.time()
for j in mine:
    i, mol, m2 = mols[j]
    V, E = graph(mol); p = params(V, E); p["heavy"] = heavy(mol)
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False))      # symmetry classes of atoms
    for cid in range(K):
        W, _ = graph(m2, cid); Wa = kabsch(V, W)
        rmsd = float(np.sqrt(((V - Wa) ** 2).sum(1).mean()))
        rows.append(dict(mol=i, kind="conformer", conf=cid,
                         **{f"rgd_{cv:g}": rggd_delta(V, E, Wa, E, cv, CE, DELTA) for cv in CVS}))
    # decoy: another sampled molecule with the same heavy-atom count, PCA-aligned, in place
    cands = [jj for jj in range(len(mols)) if jj != j and heavy(mols[jj][1]) == p["heavy"]]
    if cands:
        jj = cands[rng.integers(len(cands))]; VD, ED = graph(mols[jj][1])
        A, B = pca_align(V), pca_align(VD)
        signs = (np.array([1, 1, 1]), np.array([-1, -1, 1]), np.array([-1, 1, -1]), np.array([1, -1, -1]))
        rows.append(dict(mol=i, kind="decoy", decoy=mols[jj][0],
                         **{f"rgd_{cv:g}": min(rggd_delta(A, E, B * sg, ED, cv, CE, DELTA) for sg in signs) for cv in CVS}))
    print(f"mol {i}: {time.time()-t0:.0f}s", flush=True)
os.makedirs(OUT, exist_ok=True)
json.dump(rows, open(f"{OUT}/task{TASK}.json", "w"))
print("done", len(rows), time.time() - t0)
