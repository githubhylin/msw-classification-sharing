"""Fig. S3 (2x2): truth-based detail and stability of the shared tracing scopes versus records per grouping.
Input: Supplementary Data workbook (sheets T2, T3). Output: results/figS3_truth_eval.png"""
import sys, numpy as np, pandas as pd, openpyxl, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path; R = Path(__file__).resolve().parent.parent / "results"; (R / "figs").mkdir(exist_ok=True)
src = sys.argv[1] if len(sys.argv) > 1 else R / "RCR_S_Supplementary_Data.xlsx"
out = sys.argv[2] if len(sys.argv) > 2 else R / "figs" / "figS3_truth_eval.png"
wb = openpyxl.load_workbook(src, read_only=True)
def sheet(n):
    r = list(wb[n].iter_rows(values_only=True)); return pd.DataFrame(r[1:], columns=r[0])
T2, T3 = sheet("T2"), sheet("T3")
RED, ORG, GRY = "#c0392b", "#e59866", "#999999"
STY = {4: dict(color=RED, lw=1.6), 3: dict(color=ORG, lw=1.3), 2: dict(color=GRY, lw=1.3)}
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 8})
def axis(ax, ticks=(12, 24, 36, 60, 120, 240)):
    ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
    ax.set_xlabel("Records per grouping, n (log scale)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig, ax = plt.subplots(2, 2, figsize=(6.6, 5.2)); ax = ax.ravel()
cols = {"Plastic|HF5": "#7b241c", "Food|HF3": RED, "Plastic|HF4": ORG, "Misc_comb|HF3": "#555", "Food|HF2": "#aaa"}
for c, x in T3[T3.threshold == 4].groupby("cell"):
    ax[0].plot(x.n, x.freq_in_scope, marker="o", ms=2.6, lw=1.2, color=cols[c], label=c.replace("|", " × "))
ax[0].set_ylim(-.03, 1.03); ax[0].set_ylabel("Share of replicates in score ≥ 4 scope")
ax[0].legend(fontsize=7.5, frameon=False, loc="center right")
x = T2[T2.threshold == 4]
ax[1].plot(x.n, x.same_as_ref, marker="o", ms=2.6, color="#555", ls="--", lw=1.6, label="score ≥ 4 set = high-n reference set")
ax[1].plot(x.n, x.ref_relative_B, marker="o", ms=2.6, color=RED, lw=1.6, label="mean B relative to high-n reference set")
ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("Share of replicates / relative coverage")
ax[1].legend(fontsize=7.5, frameon=False, loc="lower right")
for th in (4, 3, 2):
    x = T2[T2.threshold == th]
    ax[2].plot(x.n, x.M_mean, marker="s", ms=2.4, ls=":", **STY[th])
    ax[2].plot(x.n, x.E_median, marker="o", ms=2.6, label=f"score ≥ {th}", **STY[th])
    ax[2].fill_between(x.n, x.E_p05, x.E_p95, color=STY[th]["color"], alpha=.12, lw=0)
ax[2].set_ylabel("E median (solid) / M mean (dotted)")
ax[2].legend(fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.89), handlelength=1.8, borderaxespad=0.2)   # between the score >= 4 and score >= 3 lines
for th in (4, 3, 2):
    x = T2[T2.threshold == th]
    ax[3].plot(x.n, x.B_mean, marker="o", ms=2.6, label=f"score ≥ {th}", **STY[th])
ax[3].set_ylim(0, 1.03); ax[3].set_ylabel("Mean coverage B (no candidate = 0)")
ax[3].legend(fontsize=7.5, frameon=False, loc="lower right")
for a, t in zip(ax, "abcd"):
    axis(a); a.text(-.21, 1.04, f"({t})", transform=a.transAxes, fontweight="bold")
fig.tight_layout(); fig.savefig(out, dpi=300)
