"""Figure: empirical distribution (ECDF) of GGD/d_LB and UB/GGD on IAM Letter (test split vs prototypes,
C_V = C_E = 1) and QM9 conformer pairs. Usage: fig_bracket.py TUNE_DIR QM9_DIR OUT_PDF"""
import sys, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TUNE, QM9, OUT = sys.argv[1:4]
series = []                                           # (label, ggd, lb, ub)
for L in ("LOW", "MED", "HIGH"):
    parts = [np.load(f) for f in sorted(glob.glob(f"{TUNE}/{L}_tol0_cv1_test_task*.npz"))]
    g, lb, ub = (np.concatenate([p[k] for p in parts]).ravel() for k in ("ggd", "lb", "ub"))
    series.append((f"Letter {L}", g, lb, ub))
rows = sum((json.load(open(f)) for f in glob.glob(f"{QM9}/task*.json")), [])
c = [r for r in rows if r["kind"] == "conformer"]
series.append(("QM9 conformers", np.array([r["ggd"] for r in c]), np.array([r["lb"] for r in c]), np.array([r["ub"] for r in c])))

colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical slots 1-4 (light)
styles = ["-", "--", "-.", ":"]                        # secondary encoding
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), dpi=200)
for ax, (title, xlabel, which) in zip(axes, [("Relaxed distance", r"$\mathrm{GGD}/\mathrm{RGGD}$", 0), ("Assignment bound", r"$\mathrm{GGD}_{\mathrm{A}}/\mathrm{GGD}$", 1)]):
    for (label, g, lb, ub), col, st in zip(series, colors, styles):
        ok = (lb > 1e-9) & (g > 1e-9)
        x = np.sort((g[ok] / lb[ok]) if which == 0 else (ub[ok] / g[ok]))
        y = np.arange(1, len(x) + 1) / len(x)
        ax.plot(x, y, st, color=col, lw=1.6, label=label)
        ax.annotate(label, xy=(x[int(0.985 * len(x)) - 1], 0.985), xytext=(4, -2 - 11 * series.index((label, g, lb, ub))),
                    textcoords="offset points", fontsize=7, color="#333333", ha="left", va="top") if which == 1 else None
    ax.set_xlabel(xlabel, fontsize=8); ax.set_ylabel("fraction of pairs" if which == 0 else "", fontsize=8)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_ylim(0, 1.02); ax.set_xlim(1, 2.6 if which == 0 else 2.0)
    ax.grid(True, color="#e6e6e3", lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#999999")
    ax.tick_params(labelsize=7, colors="#555555")
axes[0].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(w_pad=2.0)
fig.savefig(OUT, bbox_inches="tight")
for label, g, lb, ub in series:
    ok = (lb > 1e-9) & (g > 1e-9)
    print(f"{label:16s} n={ok.sum():6d}  GGD/LB median {np.median(g[ok]/lb[ok]):.2f} p90 {np.quantile(g[ok]/lb[ok],.9):.2f} max {np.max(g[ok]/lb[ok]):.2f} | UB/GGD median {np.median(ub[ok]/g[ok]):.3f} p90 {np.quantile(ub[ok]/g[ok],.9):.2f}")
