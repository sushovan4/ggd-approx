"""Compare RGGD_Delta with RGGD against the exact GGD.
Letter: test drawings x (train + prototypes) at C_V = C_E = 1 (results/letter), bracket ratios and the
number of triangle violations on a sample; kNN accuracy with C_V chosen on validation (1-NN).
QM9: conformer pairs (results/qm9, C_V = 1) and the separation from decoys.
Usage: rggd_delta_report.py LETTER_RGD_DIR LETTER_GGD_DIR QM9_RGD_DIR QM9_GGD_DIR"""
import sys, glob, json, collections, numpy as np
RGD, LG, QR, QG = sys.argv[1:5]
def acc(M, t, cc, k):
    idx = np.argsort(M, 1)[:, :k]
    return 100 * np.mean([collections.Counter(cc[r]).most_common(1)[0][0] == c for r, c in zip(idx, t)])
for L in ("LOW", "MED", "HIGH"):
    P = [np.load(f) for f in sorted(glob.glob(f"{RGD}/{L}_task*.npz"))]
    R = np.concatenate([p["R"] for p in P], 1); qn = np.concatenate([p["qnames"] for p in P]); qc = np.concatenate([p["qcls"] for p in P])
    qs = np.concatenate([p["qsplit"] for p in P]); cols, ccls, cvs = P[0]["cols"], P[0]["ccls"], list(P[0]["cvs"])
    tr = np.array([not c.startswith("proto_") for c in cols])
    # exact GGD and RGGD at C_V = 1 on test x cols
    G = [np.load(f) for f in sorted(glob.glob(f"{LG}/{L}task*.npz") or glob.glob(f"{LG}/{L}_task*.npz"))]
    gn = np.concatenate([g["test_names"] for g in G]); gg = np.concatenate([g["ggd_1_1"] for g in G]); gl = np.concatenate([g["lb_1_1"] for g in G])
    assert list(G[0]["cols"]) == list(cols)
    pos = {n: i for i, n in enumerate(qn)}; rows = [pos[n] for n in gn]
    rd = R[cvs.index(1.0)][rows]
    ok = np.isfinite(gg) & (gg > 1e-9)
    viol = int((rd[ok] > gg[ok] + 1e-6).sum())
    rM, rR = gg[ok] / np.maximum(rd[ok], 1e-12), gg[ok] / np.maximum(gl[ok], 1e-12)
    print(f"== {L}: Delta={int(P[0]['delta'])}, pairs {ok.sum()}, RGGD_D > GGD: {viol}")
    print("   GGD/RGGD_D median %.2f p90 %.2f max %.2f | GGD/RGGD median %.2f p90 %.2f max %.2f"
          % (np.median(rM), np.quantile(rM, .9), rM.max(), np.median(rR), np.quantile(rR, .9), rR.max()))
    print("   RGGD_D >= RGGD on %.0f%% of pairs" % (100 * np.mean(rd[ok] >= gl[ok] - 1e-9)))
    va, te = qs == "validation", qs == "test"
    vacc = {cv: acc(R[a][va][:, tr], qc[va], ccls[tr], 1) for a, cv in enumerate(cvs)}
    best = max(cvs, key=lambda cv: vacc[cv]); a = cvs.index(best)
    print("   kNN: val 1-NN", {cv: round(v, 1) for cv, v in vacc.items()}, "-> C_V", best,
          "test 1/3-NN %.1f / %.1f" % (acc(R[a][te][:, tr], qc[te], ccls[tr], 1), acc(R[a][te][:, tr], qc[te], ccls[tr], 3)))
rows = [r for f in glob.glob(f"{QR}/task*.json") for r in json.load(open(f))]
grow = [r for f in glob.glob(f"{QG}/task*.json") for r in json.load(open(f))]
key = lambda r: (r["mol"], r["kind"], r.get("conf", -1))
gd = {key(r): r for r in grow}
c = [(r, gd[key(r)]) for r in rows if r["kind"] == "conformer" and key(r) in gd]
g = np.array([b["ggd"] for _, b in c]); m = np.array([a["rgd_1"] for a, _ in c]); l = np.array([b["lb"] for _, b in c])
ok = g > 1e-9
print(f"== QM9 conformers: {len(c)} pairs, RGGD_D > GGD: {int((m > g + 1e-6).sum())}")
print("   GGD/RGGD_D median %.3f p90 %.2f | GGD/RGGD median %.3f p90 %.2f" % (np.median(g[ok] / m[ok]), np.quantile(g[ok] / m[ok], .9), np.median(g[ok] / l[ok]), np.quantile(g[ok] / l[ok], .9)))
by = collections.defaultdict(lambda: {"conf": [], "decoy": None})
for r in rows:
    (by[r["mol"]]["conf"].append(r["rgd_1"]) if r["kind"] == "conformer" else by[r["mol"]].__setitem__("decoy", r["rgd_1"]))
sep = [max(v["conf"]) < v["decoy"] for v in by.values() if v["decoy"] is not None]
print("   separation RGGD_D: %d/%d" % (sum(sep), len(sep)))
