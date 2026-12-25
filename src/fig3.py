"""Fig. 3 (main text): information retention and prediction bias of PF and HF groupings.
Reads results/T3_retention.csv and results/S4_groups.csv written by rcr32.py.
(a) information retained I_C on the Riber basis; (b) prediction bias dH_C on the Edjabou composition;
(c) group contributions dH_C,g for PF and HF with five groups."""
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent; RES = ROOT / "results" / "sec32"
BLUE, RED = "#26547c", "#b5473a"
NAMES = {"Food": "Food", "Paper": "Paper", "Plastic": "Plastic", "Garden": "Garden", "Misc_comb": "Misc_comb"}


def fig3(kshow=12, out=RES / "fig3_retention_bias.png"):
    t = pd.read_csv(RES / "T3_retention.csv"); g = pd.read_csv(RES / "S4_groups.csv")
    hf = t[t.scheme.str.startswith("HF")].sort_values("K"); hf = hf[hf.K <= kshow]; pf = t[t.scheme == "PF"].iloc[0]
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(6.9, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=.45, wspace=.32)
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    a.plot(hf.K, 100 * hf.I, "o-", color=BLUE, ms=4, lw=1.2, label="HF")
    a.plot(pf.K, 100 * pf.I, "s", color=RED, ms=5, label=f"PF ({int(pf.K)} groups)")
    a.set(ylabel="Information retained (%)", xlabel="Number of groups", title="(a) Riber baseline", ylim=(0, 104))
    b.axhline(0, color="#888", lw=.7)
    b.plot(hf.K, hf.dH, "o-", color=BLUE, ms=4, lw=1.2, label="HF")
    b.plot(pf.K, pf.dH, "s", color=RED, ms=5, label=f"PF ({int(pf.K)} groups)")
    b.set(ylabel="Prediction bias (MJ/kg dry)", xlabel="Number of groups", title="(b) Edjabou composition")
    for ax in (a, b):
        ax.set_xticks(range(2, kshow + 1, 2)); ax.legend(frameon=False, loc="lower right")
    p = g[g.scheme == "PF"].copy(); h = g[g.scheme == "HF5"].copy()
    labels = [NAMES.get(v, v) for v in p.group] + [""] + list(h.group)
    vals = list(p.dH_g) + [0] + list(h.dH_g); cols = [RED] * len(p) + ["none"] + [BLUE] * len(h)
    y = range(len(vals))[::-1]
    c.barh(list(y), vals, color=cols, height=.8); c.set_yticks(list(y)); c.set_yticklabels(labels)
    c.axvline(0, color="#888", lw=.7)
    c.set(xlabel="Group contribution to prediction bias (MJ/kg dry)", title="(c) Group contributions: PF and HF with five groups")
    for ax in (a, b, c):
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    for ext in (".pdf", ".svg"): fig.savefig(Path(out).with_suffix(ext), bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(fig3())
