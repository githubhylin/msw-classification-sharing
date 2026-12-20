"""Fig. S4: sensitivity of the score >= 4 tracing scope to alpha0. (a) mean coverage B; (b) share of replicates whose
score >= 4 set equals the high-n reference set. Input: results/truth_eval/T8_alpha_sensitivity.csv (s5_alpha.py)."""
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parent.parent / "results"; (R / "figs").mkdir(exist_ok=True)
T = pd.read_csv(R / "truth_eval" / "T8_alpha_sensitivity.csv")
STY = {55: dict(color="#7b241c", lw=1.4), 100: dict(color="#c0392b", lw=2.2), 300: dict(color="#e59866", lw=1.4),
       1844: dict(color="#999999", lw=1.4)}
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 8})
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
for a, x in T.groupby("alpha0"):
    lab = f"α₀ = {a}" + (" (main)" if a == 100 else "")
    ax[0].plot(x.n, x.B_mean, marker="o", ms=3, label=lab, **STY[a])
    ax[1].plot(x.n, x.same_as_ref, marker="o", ms=3, label=lab, **STY[a])
for k, (a_, yl, top) in enumerate(((ax[0], "Mean coverage B, score ≥ 4", .7), (ax[1], "Score ≥ 4 set = high-n reference set", 1.03))):
    a_.set_xscale("log"); a_.set_xticks([12, 36, 60, 120, 240]); a_.set_xticklabels(["12", "36", "60", "120", "240"])
    a_.minorticks_off(); a_.set_ylim(0, top); a_.set_ylabel(yl); a_.set_xlabel("Records per grouping, n (log scale)")
    for s in ("top", "right"): a_.spines[s].set_visible(False)
    a_.text(-.22, 1.02, "(" + "ab"[k] + ")", transform=a_.transAxes, fontweight="bold")
ax[1].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(R / "figs" / "figS4_alpha_sensitivity.png", dpi=300)
print(R / "figs" / "figS4_alpha_sensitivity.png")
