"""Fig. S2: median traced mass M and coverage B of the shared tracing scopes as records accumulate (main scenario).
Input: Supplementary Data sheet T2 (s7_workbook.py). Output: results/figS2_MB_trajectory.png"""
import sys, pandas as pd, numpy as np, openpyxl, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path; R = Path(__file__).resolve().parent.parent / "results"; (R / "figs").mkdir(exist_ok=True)
src = sys.argv[1] if len(sys.argv) > 1 else R / "RCR_S_Supplementary_Data.xlsx"
out = sys.argv[2] if len(sys.argv) > 2 else R / "figs" / "figS2_MB_trajectory.png"
rows = list(openpyxl.load_workbook(src, read_only=True)["T2"].iter_rows(values_only=True))
T = pd.DataFrame(rows[1:], columns=rows[0])
col = {4: "#1f4e79", 3: "#2e86c1", 2: "#7fb3d5"}
off = {4: [(8, -4), (8, -4)], 3: [(-8, -14), (8, -4)], 2: [(-10, -14), (8, -4)]}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(5.2, 4.4))
for E in (1, 1.5, 2, 2.5):
    m = np.linspace(0, 1, 50); b = E * m; k = b <= 1.0
    ax.plot(m[k], b[k], color="0.85", lw=.8, zorder=0); xm = {1: .97, 1.5: .97, 2: .97, 2.5: .89}[E] / E
    ax.text(xm, E * xm, f"B/M = {E:g}", fontsize=7, color="0.5", ha="right", va="bottom")
for th in (4, 3, 2):
    t = T[T.threshold == th].sort_values("n")
    g = t.groupby(["M_median", "B_median"], sort=False).n.agg(["min", "max"]).reset_index()   # distinct medians in order of n
    ax.plot(g.M_median, g.B_median, "-", color=col[th], lw=1.4, zorder=2)
    ax.plot(g.M_median[:-1], g.B_median[:-1], "o", ms=5, mfc="white", mec=col[th], mew=1.3, zorder=3)
    ax.plot(g.M_median.iloc[-1:], g.B_median.iloc[-1:], "o", ms=7, color=col[th], zorder=4, label=f"score ≥ {th}")
    f, l = g.iloc[0], g.iloc[-1]
    ax.annotate(f"n = {int(f['min'])}", (f.M_median, f.B_median), xytext=off[th][0], textcoords="offset points",
                fontsize=7, color=col[th], ha="right" if off[th][0][0] < 0 else "left")
    ax.annotate(f"n ≥ {int(l['min'])}", (l.M_median, l.B_median), xytext=off[th][1], textcoords="offset points", fontsize=7, color=col[th])
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.set_xlabel("Traced mass M (median)"); ax.set_ylabel("Coverage B (median)")
pf = matplotlib.ticker.PercentFormatter(1, decimals=0); ax.xaxis.set_major_formatter(pf); ax.yaxis.set_major_formatter(pf)
ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(out, dpi=300)
