"""Fig. 4 (main text), ground-truth-green variant: simulated ground truth and derived changes in panels (a) and (b)
are drawn in GROUND_TRUTH_COLOR; diagnostics, data and layout are unchanged from fig4.py.
Fig. 4 (main text): shared PF and HF observations under repeated monitoring.
(a) feasible cell-share bounds, (b) group checks and cell LHV, both at n records per grouping (default 60);
(c) median M and B at equal total composition records (24 and 120) from the T5 table.
Inputs: results/units30.csv, results/mc/cell_bounds_a100.csv.gz, results/mc/groups_a100.csv.gz,
        results/truth_eval/cell_scores_a100.csv.gz, results/truth_eval/T5_equal_records_a100.csv
Outputs: results/fig4/fig4_cells_n{n}.csv, results/fig4/fig4_groups_n{n}.csv, results/fig4/Fig4_n{n}.png
Usage: python fig4.py [n]"""
import sys
import numpy as np
import pandas as pd
import core

R = core.ROOT / "results"
OUT = R / "fig4_groundtruth_green"; OUT.mkdir(exist_ok=True)
NEC, SSC, STC = "#a93226", "#d68910", "#6c3483"
TRI_A, TRI_B = "#333333", "#7b241c"
PAL = ["#ffffff", "#fdebd6", "#fbc99a", "#f39a6b", "#de6b4f"]
LO, HI = 7, 41
BLU, ORA, BLK = "#1f77b4", "#ff7f0e", "#222222"
GROUND_TRUTH_COLOR = "#237A3B"          # simulated ground truth and derived changes
GROUND_TRUTH_LIGHT = "#9CC8A6"          # projection line of the true-share marker
HIST_COLOR = "#333333"                  # historical markers


def tables(n, tag="a100"):
    u = pd.read_csv(R / "units30.csv")
    B = pd.read_csv(R / "mc" / f"cell_bounds_{tag}.csv.gz"); B = B[(B.scenario == "main") & (B.n == n)]
    G = pd.read_csv(R / "mc" / f"groups_{tag}.csv.gz"); G = G[(G.scenario == "main") & (G.n == n)]
    S = pd.read_csv(R / "truth_eval" / f"cell_scores_{tag}.csv.gz"); S = S[(S.scenario == "main") & (S.n == n)]
    g = u.assign(ph=u.p * u.h, qt=u.q * u.h_star).groupby("cell").agg(p=("p", "sum"), q=("q", "sum"), ph=("ph", "sum"),
                                                                       qt=("qt", "sum"), units=("unit", "size"),
                                                                       h_min=("h", "min"), h_max=("h", "max"))
    c = pd.DataFrame(index=g.index)
    c["units"], c["hist_share"], c["true_share"] = g.units, g.p, g.q
    c["share_change"] = g.q - g.p
    c["hist_lhv"], c["true_lhv"] = g.ph / g.p, g.qt / g.q
    c["lhv_change"] = c.true_lhv - c.hist_lhv
    c["h_min"], c["h_max"] = g.h_min, g.h_max
    c["true_heat_share"] = g.qt / g.qt.sum()
    c["dHC"] = (g.qt - g.ph) / g.ph.sum()
    med = B.groupby("cell")[["PF_lo", "PF_hi", "HF_lo", "HF_hi", "shared_lo", "shared_hi"]].median()
    c = c.join(med)
    hs = B.cell.map(c.hist_share)
    c["freq_share_signal"] = ((hs < B.shared_lo) | (hs > B.shared_hi)).groupby(B.cell).mean()
    c["freq_lhv_signal"] = B.groupby("cell").strong_lhv.mean()
    c["mean_score"] = S.groupby("cell").score.mean()
    grp = G.groupby(["scheme", "group"]).agg(replicates=("rep", "size"), NE=("NE", "mean"), SS=("SS", "mean"))
    c.round(6).to_csv(OUT / f"fig4_cells_n{n}.csv"); grp.round(6).to_csv(OUT / f"fig4_groups_n{n}.csv")
    return u, c, grp


def layout(u):
    rows = u.groupby("PF").apply(lambda x: (x.p * x.h).sum() / x.p.sum()).sort_values().index.tolist()
    cols = sorted(u.HF.unique(), key=lambda s: int(s[2:]))
    return rows, cols


def frame(ax, rows, cols, cells, draw, aspect):
    from matplotlib.patches import Rectangle
    nr = len(rows)
    for i, r in enumerate(rows):
        for j, h in enumerate(cols):
            k = f"{r}|{h}"
            if k in cells:
                draw(ax, k, j, nr - 1 - i, i)
            else:
                ax.add_patch(Rectangle((j, nr - 1 - i), 1, 1, facecolor="#f4f4f4", edgecolor="white", hatch="///", lw=0))
    ax.set_xlim(0, len(cols)); ax.set_ylim(0, nr); ax.axis("off")


def hdr(u, h):
    return f"{h}  {u.h[u.HF == h].min():.0f}–{u.h[u.HF == h].max():.0f}"


def panel_a(ax, u, c):
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    rows, cols = layout(u); nr = len(rows)
    SEG = (("PF", "PF", BLU), ("HF", "HF", ORA), ("shared", "P×H", BLK))

    def draw(ax, k, x0, y0, i):
        r = c.loc[k]
        ax.add_patch(Rectangle((x0, y0), 1, 1, facecolor="white", edgecolor="#666", lw=.5))
        if r.freq_share_signal >= .5:
            ax.text(x0 + .07, y0 + .86, "★", color=STC, fontsize=8, va="center", family="DejaVu Sans")
        p0, p1 = r.hist_share, r.true_share
        vals = [p0, p1] + [r[f"{n}_{b}"] for n, _, _ in SEG for b in ("lo", "hi")]
        lo, hi = min(vals), max(vals); pad = .04 * (hi - lo if hi > lo else 1)
        X = lambda v: x0 + .24 + .70 * (v - lo + pad) / (hi - lo + 2 * pad)
        for (n, lab, col), yy in zip(SEG, (.54, .44, .34)):
            ax.plot([X(r[f"{n}_lo"]), X(r[f"{n}_hi"])], [y0 + yy] * 2, color=col, lw=2.0, solid_capstyle="butt")
            ax.text(x0 + .03, y0 + yy, lab, fontsize=5, va="center", color=col)
        for v, mk, mc, lc in ((p0, "^", HIST_COLOR, "#888"), (p1, "v", GROUND_TRUTH_COLOR, GROUND_TRUTH_LIGHT)):
            ax.plot([X(v)] * 2, [y0 + .30, y0 + .62], color=lc, lw=.4, ls=":")
            ax.plot(X(v), y0 + .69, marker=mk, ms=4.6, mfc="none", mec=mc, mew=1)
        ys = y0 + .22
        ax.plot([X(lo), X(hi)], [ys] * 2, color="#888", lw=.5)
        for v, ha in ((lo, "center"), (hi, "center")):
            ax.plot([X(v)] * 2, [ys - .03, ys + .03], color="#888", lw=.5)
            ax.text(X(v), ys - .05, f"{v:.3f}", fontsize=4.8, ha=ha, va="top", color="#666")
        dp = r.share_change
        ax.text(x0 + .96, y0 + .86, f"Δp {dp:+.3f}", ha="right", va="center", fontsize=6.4, color=GROUND_TRUTH_COLOR,
                fontweight="bold" if abs(dp) >= .03 else "normal")

    frame(ax, rows, cols, c.index, draw, None)
    for i, r in enumerate(rows):
        ax.text(-.06, nr - 1 - i + .5, r, ha="right", va="center", fontsize=7.5)
    for j, h in enumerate(cols):
        ax.text(j + .5, nr + .15, hdr(u, h), ha="center", va="bottom", fontsize=7.5)
    hd = [Line2D([], [], ls="", label="Feasible share (median bounds):"),
          Line2D([], [], color=BLU, lw=2, label="PF alone"),
          Line2D([], [], color=ORA, lw=2, label="HF alone"),
          Line2D([], [], color=BLK, lw=2, label="PF × HF (shared)"),
          Line2D([], [], color="#888", lw=.6, label="local scale (min–max)"),
          Line2D([], [], marker="^", mfc="none", mec=HIST_COLOR, ls="", ms=6, label="historical share"),
          Line2D([], [], marker="v", mfc="none", mec=GROUND_TRUTH_COLOR, ls="", ms=6, label="true share"),
          Line2D([], [], color=STC, marker="$★$", ls="", ms=8, label="strong share signal ≥ 50 %"),
          Line2D([], [], ls="", label="Δp  true share change (bold: |Δp| ≥ 0.03)"),
          Line2D([], [], ls="", label="Green: simulated ground truth\nand derived changes")]
    leg = ax.legend(handles=hd, fontsize=5.9, frameon=False, loc="upper left", bbox_to_anchor=(3.04 / 5, 1.0),
              handlelength=1.5, labelspacing=.25, borderaxespad=.2)
    for t in leg.get_texts():
        if t.get_text().startswith(("true share", "Δp", "Green")):
            t.set_color(GROUND_TRUTH_COLOR)


def panel_b(ax, u, c, g):
    from matplotlib.patches import Rectangle, Wedge, Circle
    from matplotlib.lines import Line2D
    rows, cols = layout(u); nr = len(rows)
    sp = lambda v: "0%" if round(100 * v) == 0 else f"{100 * v:+.0f}%"
    pct = lambda v: f"{100 * v:.0f}%"
    bottom = {h: max(i for i, r in enumerate(rows) if f"{r}|{h}" in c.index) for h in cols}

    def draw(ax, k, x0, y0, i):
        r = c.loc[k]
        ax.add_patch(Rectangle((x0, y0), 1, 1, facecolor="white", edgecolor="none"))
        ax.add_patch(Rectangle((x0, y0 + .78), 1, .22, facecolor=PAL[int(round(r.mean_score))], edgecolor="none"))
        ax.add_patch(Rectangle((x0, y0), 1, 1, fill=False, edgecolor="#666", lw=.5))
        left = (min(r.hist_lhv, r.true_lhv, r.h_min) - LO) / (HI - LO) > .25
        ax.text(x0 + (.04 if left else .96), y0 + .69, f"u={int(r.units)}", ha="left" if left else "right",
                va="center", fontsize=5.8, color="#555")
        if r.freq_lhv_signal >= .5:
            ax.text(x0 + .07, y0 + .89, "★", color=STC, fontsize=8, va="center", family="DejaVu Sans")
        X = lambda v: x0 + .08 + .84 * (v - LO) / (HI - LO)
        ya = y0 + .55
        ax.plot([X(LO), X(HI)], [ya, ya], color="#999", lw=.5)
        for v in (10, 20, 30, 40):
            ax.plot([X(v)] * 2, [ya - .025, ya + .025], color="#999", lw=.5)
            if i == bottom[k.split("|")[1]]:
                ax.text(X(v), ya - .045, str(v), fontsize=5, ha="center", va="top", color="#777")
        if int(r.units) == 1:   # single analytical unit: the historical range reduces to one value, shown as a short tick
            ax.plot([X(r.h_min)] * 2, [ya - .045, ya + .045], color="#888", lw=1.6, solid_capstyle="butt", alpha=.85)
        else:
            ax.plot([max(X(r.h_min), X(LO)), X(r.h_max)], [ya, ya], color="#888", lw=4, solid_capstyle="butt", alpha=.85)
        ax.plot(X(r.hist_lhv), ya + .09, marker="^", ms=4.6, mfc="none", mec=HIST_COLOR, mew=1)
        ax.plot(X(r.true_lhv), ya + .09, marker="v", ms=4.6, mfc="none", mec=GROUND_TRUTH_COLOR, mew=1)
        dl = r.lhv_change
        ax.text(x0 + .5, y0 + .30, f"ΔLHV {dl:+.1f} ({sp(dl / r.hist_lhv)})", ha="center", va="center", fontsize=6.1, color=GROUND_TRUTH_COLOR,
                fontweight="bold" if abs(dl) >= 2 else "normal")
        cx, cy, rad = x0 + .22, y0 + .11, .055
        ax.add_patch(Circle((cx, cy), rad, facecolor="white", edgecolor="#555", lw=.5, transform=ax.transData))
        if r.true_heat_share > .005:
            ax.add_patch(Wedge((cx, cy), rad, 90 - 360 * r.true_heat_share, 90, facecolor=GROUND_TRUTH_COLOR, edgecolor="none"))
        ax.text(cx + .08, cy, f"{r.true_heat_share:.0%}", ha="left", va="center", fontsize=5.7, color=GROUND_TRUTH_COLOR)
        ax.text(x0 + .95, cy, f"ΔHC {sp(r.dHC)}", ha="right", va="center", fontsize=5.9, color=GROUND_TRUTH_COLOR,
                fontweight="bold" if abs(r.dHC) > .05 else "normal")

    frame(ax, rows, cols, c.index, draw, None)
    for i, r in enumerate(rows):
        y = nr - 1 - i + .5
        ax.text(-.06, y + .22, r, ha="right", va="center", fontsize=7.5)
        ax.text(-.06, y + .0, f"NE {pct(g.loc[('PF', r), 'NE'])}", ha="right", va="center", fontsize=6.6, color=NEC, fontweight="bold")
        ax.text(-.06, y - .22, f"SS {pct(g.loc[('PF', r), 'SS'])}", ha="right", va="center", fontsize=6.6, color=SSC, fontweight="bold")
    for j, h in enumerate(cols):
        x = j + .5
        ax.text(x, nr + .2, hdr(u, h), ha="center", va="bottom", fontsize=7.5)
        ax.text(x - .06, nr + .05, f"NE {pct(g.loc[('HF', h), 'NE'])}", ha="right", va="bottom", fontsize=6.6, color=NEC, fontweight="bold")
        ax.text(x + .06, nr + .05, f"SS {pct(g.loc[('HF', h), 'SS'])}", ha="left", va="bottom", fontsize=6.6, color=SSC, fontweight="bold")
    # legend in the empty Plastic row (HF1-HF3)
    y0 = .96
    ax.text(.50, y0, "Mean cell score (top strip)\nSide = max(2·NE, 1·SS); cell = PF + HF", fontsize=5.8, va="top", linespacing=1.3)
    for s in range(5):
        ax.add_patch(Rectangle((.06 + .08 * s, y0 - .12), .08, .08, facecolor=PAL[s], edgecolor="#666", lw=.4))
        ax.text(.10 + .08 * s, y0 - .08, str(s), fontsize=5.3, ha="center", va="center")
    L = [(dict(color=NEC, marker="$NE$", ms=10), "NE: historical LHV cannot explain"),
         (dict(color=SSC, marker="$SS$", ms=9), "SS: representative LHV outside CI"),
         (dict(marker="^", mfc="none", mec=HIST_COLOR, ms=6), "historical cell LHV"),
         (dict(marker="v", mfc="none", mec=GROUND_TRUTH_COLOR, ms=6), "true cell LHV"),
         (dict(color="#888", lw=4), "Historical fine-category LHV range")]
    R2 = [(dict(color=STC, marker="$★$", ms=9), "strong LHV signal ≥ 50 %"),
          (dict(marker="o", color=GROUND_TRUTH_COLOR, ms=6), "pie: true cell heat / true total"),
          (None, "ΔHC: Δ cell heat / hist. total (bold > 5%)"),
          (None, "u: analytical units in cell")]
    GT_LABELS = ("true cell LHV", "pie: true cell heat / true total", "ΔHC: Δ cell heat / hist. total (bold > 5%)")
    for (kw, lab), yy in zip(L, np.arange(y0 - .37, 0, -.135)):
        if "lw" in kw:
            ax.plot([.07, .19], [yy, yy], **kw, solid_capstyle="butt")
        else:
            ax.plot(.13, yy, ls="", **kw)
        ax.text(.22, yy, lab, fontsize=5.6, va="center", color=GROUND_TRUTH_COLOR if lab in GT_LABELS else "black")
    for (kw, lab), yy in zip(R2, np.arange(y0 - .37, 0, -.135)):
        if kw:
            ax.plot(1.60, yy, ls="", **kw)
        ax.text(1.66, yy, lab, fontsize=5.6, va="center", color=GROUND_TRUTH_COLOR if lab in GT_LABELS else "black")


def panel_c(ax, T5):
    from matplotlib.lines import Line2D
    RED, LRED = "#c0392b", "#e08f84"
    for e, ha in ((1, "right"), (1.5, "left"), (2, "center"), (2.5, "right")):
        x1 = min(1.0, 1.0 / e)
        ax.plot([0, x1], [0, x1 * e], color="#ddd", lw=.7, zorder=0)
        if e == 1:
            ax.text(.98, .93, "E = 1", fontsize=4.5, color="#aaa", ha="right", va="top")
        else:
            ax.text(x1, x1 * e + .01, f"E = {e:g}", fontsize=4.5, color="#aaa", ha=ha, va="bottom")
    for tot, fill in ((24, False), (120, True)):
        col = RED if fill else LRED
        sh = T5[T5.design.str.startswith(f"shared {tot // 2}+")].copy()
        sh["k"] = sh.design.str[-1].astype(int); sh = sh.sort_values("k", ascending=False)
        ax.plot(sh.M_median, sh.B_median, color=col, lw=1.6 if fill else 1.2, zorder=3)
        ax.scatter(sh.M_median, sh.B_median, s=34, facecolor=col if fill else "white", edgecolor=col, lw=1.3, zorder=4)
        if fill:
            for _, r in sh.iterrows():
                ax.text(r.M_median + .03, r.B_median - .05, f"≥{r.k}", fontsize=5, color=RED, ha="left", va="top")
        for kind, mk, kc in (("PF alone", "s", "#1f5fbf"), ("HF alone", "D", "#e67e22")):
            r = T5[T5.design == f"{kind} ({tot})"].iloc[0]
            ax.scatter(r.M_median, r.B_median, s=40, marker=mk, facecolor=kc if fill else "white", edgecolor=kc, lw=1.4, zorder=5)
    ax.set_xlim(0, 1.04); ax.set_ylim(0, 1.06)
    ax.set_xticks(np.arange(0, 1.01, .2)); ax.set_yticks(np.arange(0, 1.01, .2))
    ax.set_xlabel("Traced mass M", fontsize=7.5, labelpad=1); ax.set_ylabel("Coverage B", fontsize=7.5, labelpad=1)
    ax.tick_params(labelsize=6.5, length=2, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h = [Line2D([], [], color=RED, lw=1.6, marker="o", ms=5, label="shared, score ≥ 4/3/2"),
         Line2D([], [], color="#1f5fbf", marker="s", ls="", ms=5, label="PF alone"),
         Line2D([], [], color="#e67e22", marker="D", ls="", ms=5, label="HF alone"),
         Line2D([], [], color="#333", marker="o", ls="", ms=5, label="120 records in total"),
         Line2D([], [], mec="#333", mfc="white", marker="o", ls="", ms=5, mew=1.3, label="24 records in total")]
    ax.legend(handles=h, fontsize=5.4, frameon=False, loc="lower right", handlelength=1.3, labelspacing=.25, borderaxespad=0)


def figure(n=60):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7.5})
    u, c, g = tables(n)
    T5 = pd.read_csv(R / "truth_eval" / "T5_equal_records_a100.csv")
    W, H = 6.7, 7.5
    fig = plt.figure(figsize=(W, H))
    L, Wd = .186, .806
    axa = fig.add_axes([L, .603, Wd, .360]); axb = fig.add_axes([L, .0415, Wd, .5035])
    panel_a(axa, u, c); panel_b(axb, u, c, g)
    # (c) inset over the empty HF4-HF5 area of rows Garden-Food in (b)
    bx = lambda x: L + Wd * x / 5; by = lambda y: .0415 + .5035 * y / 5
    axc = fig.add_axes([bx(3.40), by(2.45), bx(4.90) - bx(3.40), by(4.80) - by(2.45)])
    panel_c(axc, T5)
    fig.text(.08, .975, "(a)", fontsize=10, fontweight="bold"); fig.text(.08, .56, "(b)", fontsize=10, fontweight="bold")
    fig.text(bx(3.0), by(4.72), "(c)", fontsize=10, fontweight="bold")
    for y in (.783, .293):
        fig.text(.012, y, "PF (physical groups)", rotation=90, ha="left", va="center", fontsize=8.5)
    fig.text(L + Wd / 2, .0, "HF (LHV groups, MJ/kg dry)", ha="center", va="top", fontsize=8.5)
    p = OUT / f"Fig4_n{n}_groundtruth_green.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight"); fig.savefig(p.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    print(figure(int(sys.argv[1]) if len(sys.argv) > 1 else 60))
