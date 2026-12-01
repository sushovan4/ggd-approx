"""
Aggregate the IAM Letter study (letter_study.py outputs) into one table per distortion level:
  bound tightness (GGD/d_LB, UB/GGD), class parameters and the Theorem A constant,
  nearest-prototype and kNN accuracies for each distance, and the certified-search simulation
  (exact GGD 1-NN over the training set using d_LB for pruning and UB for the initial bound).
Usage: letter_report.py RES_DIR OUT_JSON
"""
import sys, glob, json, collections, re
import numpy as np

RES, OUT = sys.argv[1], sys.argv[2]
levels = sorted({re.sub(r"_?task\d+\.npz$","",f.split("/")[-1]) for f in glob.glob(f"{RES}/*task*.npz")})
report = {}
for L in levels:
    parts = [np.load(f, allow_pickle=False) for f in sorted(glob.glob(f"{RES}/{L}_*task*.npz") or glob.glob(f"{RES}/{L}task*.npz"))]
    order = np.argsort(np.concatenate([p["test_idx"] for p in parts]))
    keys = [k for k in parts[0].files if k not in ("test_idx", "test_names", "test_cls", "cols", "train_cls", "params")]
    ws = sorted({k.split("_",1)[1] for k in keys if k.startswith("ggd_")})
    D = {k: np.concatenate([p[k] for p in parts])[order] for k in keys}
    tcls = np.concatenate([p["test_cls"] for p in parts])[order]
    cols, ccls = parts[0]["cols"], parts[0]["train_cls"]
    params = json.loads(str(parts[0]["params"]))
    is_proto = np.array([c.startswith("proto_") for c in cols]); tr, pr = ~is_proto, is_proto
    n = len(tcls)
    rep = dict(n_test=int(n), n_train=int(tr.sum()))
    # class parameters over all graphs of this level
    P = [v for k, v in params.items() if not k.startswith("proto_")]
    sep = np.array([p["sep"] for p in P if np.isfinite(p["sep"])]); mx = np.array([p["maxlen"] for p in P])
    rep["params"] = dict(maxdeg=int(max(p["maxdeg"] for p in P)), sep_min=float(sep.min()), sep_median=float(np.median(sep)),
                         maxlen_max=float(mx.max()), n_median=float(np.median([p["n"] for p in P])), n_max=int(max(p["n"] for p in P)))
    for w in ws:
        g, lb, ub = D["ggd_" + w], D["lb_" + w], D["ub_" + w]
        ok = np.isfinite(g) & (lb > 1e-9)
        rep[f"ratio_ggd_over_lb_{w}"] = {q: float(np.quantile(g[ok] / lb[ok], q / 100)) for q in (50, 90, 99, 100)}
        rep[f"ratio_ub_over_ggd_{w}"] = {q: float(np.quantile(ub[ok] / g[ok], q / 100)) for q in (50, 90, 99, 100)}
        rep[f"violations_{w}"] = dict(lb_gt_ggd=int((lb > g + 1e-6).sum()), ub_lt_ggd=int((ub < g - 1e-6).sum()))
        # Theorem A constant for this level's class parameters (C_V, C_E from w)
        CV, CE = (float(x) for x in w.split("_"))
        CV = CV or 0.5                      # runs tagged 0_1 were C_V = 0.5 (int() in the file tag)
        Dl, s, Lmax = rep["params"]["maxdeg"], max(rep["params"]["sep_min"], 1e-9), rep["params"]["maxlen_max"]
        rep[f"theoremA_constant_{w}"] = float(Dl + 3 * max(4 * Dl * CE * Lmax / (CV * s), Lmax / s))
    # accuracies
    acc = {}
    for k in keys:
        M = D[k]
        acc[k] = dict(proto=float((ccls[pr][np.nanargmin(np.where(np.isnan(M[:, pr]), np.inf, M[:, pr]), 1)] == tcls).mean()))
        for kk in (1, 3, 5):
            Mt = np.where(np.isnan(M[:, tr]), np.inf, M[:, tr]); idx = np.argsort(Mt, 1)[:, :kk]
            pred = [collections.Counter(ccls[tr][row]).most_common(1)[0][0] for row in idx]
            acc[k][f"knn{kk}"] = float((np.array(pred) == tcls).mean())
    rep["accuracy"] = acc
    # certified exact-GGD 1-NN over train: scan by d_LB, prune with the running best, UB seeds it
    for w in ws:
        g, lb, ub = D["ggd_" + w][:, tr], D["lb_" + w][:, tr], D["ub_" + w][:, tr]
        calls, agree = [], 0
        for i in range(n):
            o = np.argsort(lb[i]); best = ub[i][o[0]]; c = 0; arg = o[0]
            for j in o:
                if lb[i, j] >= best: break
                c += 1
                if g[i, j] < best: best, arg = g[i, j], j
            calls.append(c); agree += int(abs(best - g[i].min()) < 1e-9)
        rep[f"cascade_{w}"] = dict(exact_calls_median=float(np.median(calls)), exact_calls_mean=float(np.mean(calls)),
                                   frac_of_train=float(np.mean(calls) / tr.sum()), exact_agree=agree / n)
    report[L] = rep
json.dump(report, open(OUT, "w"), indent=1)
for L, rep in report.items():
    print(f"== {L}: n_test={rep['n_test']} params={rep['params']}")
    for w in ws:
        print(f"  C=({w}): GGD/LB median {rep[f'ratio_ggd_over_lb_{w}'][50]:.2f} p90 {rep[f'ratio_ggd_over_lb_{w}'][90]:.2f} max {rep[f'ratio_ggd_over_lb_{w}'][100]:.2f}"
              f" | UB/GGD median {rep[f'ratio_ub_over_ggd_{w}'][50]:.2f} max {rep[f'ratio_ub_over_ggd_{w}'][100]:.2f}"
              f" | Thm A const {rep[f'theoremA_constant_{w}']:.0f} | violations {rep[f'violations_{w}']}"
              f" | cascade exact calls {rep[f'cascade_{w}']['exact_calls_median']:.0f}/{rep['n_train']} agree {rep[f'cascade_{w}']['exact_agree']:.3f}")
    print("  accuracy (proto / 1nn / 3nn / 5nn):")
    for k, a in rep["accuracy"].items():
        print(f"    {k:9s} {a['proto']:.3f} {a['knn1']:.3f} {a['knn3']:.3f} {a['knn5']:.3f}")
