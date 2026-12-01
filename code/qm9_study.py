"""
QM9 molecules as geometric graphs (atoms + bonds, 3D): class parameters, and GGD between
conformers of the same molecule after alignment on the known atom correspondence.

For each sampled molecule (reference geometry from the SDF):
  * class parameters n, m, maxdeg, s, L;
  * K conformers generated with RDKit ETKDG + MMFF, each Kabsch-aligned to the reference using
    the known correspondence; then exact GGD (ILP), d_LB, assignment UB, whether the optimal
    matching is the identity, and RMSD;
  * one "decoy": a conformer of a different sampled molecule with the same heavy-atom count,
    centred and PCA-aligned (no correspondence known), with the same distances.
Weights C_V = C_E = 1 (angstrom units). Usage: qm9_study.py SDF NMOL K TASK NTASKS OUT_DIR [CV=1]
"""
import sys, os, json, time
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from ggd_exact import ggd_ilp
from letter_common import d_lb, ub_assignment, params

SDF, NMOL, K, TASK, NTASKS, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
CV = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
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
        g, pi = ggd_ilp(V, E, Wa, E, CV, CE)
        rows.append(dict(mol=i, kind="conformer", conf=cid, rmsd=rmsd, ggd=g, lb=d_lb(V, E, Wa, E, CV, CE),
                         ub=ub_assignment(V, E, Wa, E, CV, CE), identity=all(pi.get(a) == a for a in range(len(V))),
                         identity_mod_sym=all(a in pi and rank[pi[a]] == rank[a] for a in range(len(V))),
                         n_matched=len(pi), **p))
    # decoy: another sampled molecule with the same heavy-atom count, PCA-aligned, in place
    cands = [jj for jj in range(len(mols)) if jj != j and heavy(mols[jj][1]) == p["heavy"]]
    if cands:
        jj = cands[rng.integers(len(cands))]; VD, ED = graph(mols[jj][1])
        A, B = pca_align(V), pca_align(VD)
        best = min(((ggd_ilp(A, E, B * sgn, ED, CV, CE)[0], sgn) for sgn in (np.array([1, 1, 1]), np.array([-1, -1, 1]), np.array([-1, 1, -1]), np.array([1, -1, -1]))), key=lambda t: t[0])
        Bb = B * best[1]
        rows.append(dict(mol=i, kind="decoy", decoy=mols[jj][0], ggd=best[0], lb=d_lb(A, E, Bb, ED, CV, CE),
                         ub=ub_assignment(A, E, Bb, ED, CV, CE), **p))
    print(f"mol {i}: {time.time()-t0:.0f}s", flush=True)
os.makedirs(OUT, exist_ok=True)
json.dump(rows, open(f"{OUT}/task{TASK}.json", "w"))
print("done", len(rows), time.time() - t0)
