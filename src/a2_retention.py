"""Section 3.2 (Methods 2.3): information retention of PF vs HF grouping, tested on Ed.

Inputs  : data/riber48.csv  (Ed Table 7 RHW wet % + Riber 2009 App. A/B columns)
Outputs : results/T3_retention.csv, results/S4_groups.csv, results/summary32.json,
          results/fig3_retention.png, results/fig4_bias.png

Data choices (all in the input table, derived here):
  dry share   p_i  = Riber App. A TS contribution (% of wet waste), normalised in scope
  dry matter  dm_i = Riber App. B TS (% wet of the fraction) / 100
  dry LHV     h_i  = (LHV_wet + L*(1 - dm)) / dm,   L = 2.44 MJ/kg water (25 C)
                     from the App. B wet-basis LHV and dry-matter content
  Ed dry      q_i  = Ed RHW wet % x dm_i, normalised in scope (Riber dm transferred)
Scope: Ed Table 2 combustible groups (Food, Plastic, Garden incl. Wood, Paper, Misc
combustibles incl. Other cotton) = 32 Riber classes. PF = those 5 groups.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

L_EVAP = 2.44
SCOPE = ["Food", "Plastic", "Garden", "Paper", "Misc_comb"]
ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- 1. data
def load(root=ROOT):
    d = pd.read_csv(root / "data" / "riber48.csv").set_index("id")
    # provenance check: App.A TS / App.B TS must reproduce Riber Table 1 wet shares (~100 %)
    wet = (d.riber_ts_contrib / d.riber_ts * 100).dropna()
    assert abs(wet.sum() - 99.7) < 0.5, wet.sum()
    d = d[d.group.isin(SCOPE)].copy()
    assert len(d) == 32 and d[["riber_ts", "riber_lhv_wet", "riber_ts_contrib"]].notna().all().all()
    dm = d.riber_ts / 100
    d["dm"] = dm
    d["h"] = (d.riber_lhv_wet + L_EVAP * (1 - dm)) / dm          # MJ/kg dry
    d["p"] = d.riber_ts_contrib / d.riber_ts_contrib.sum()       # Riber dry share
    q = d.rhw_pct * dm
    d["q"] = q / q.sum()                                          # Ed dry share
    return d


# ---------------------------------------------------------------- 2. grouping
def group_stats(d, labels, w="p"):
    """Eq. 1: P_g and h_bar_g (always on Riber p), plus Q_g for composition w."""
    g = d.assign(g=labels, ph=d.p * d.h).groupby("g", sort=False)
    out = pd.DataFrame({"P": g.p.sum(), "h_bar": g.ph.sum() / g.p.sum(), "Q": g[w].sum(),
                        "n": g.size(), "members": g.apply(lambda x: "; ".join(x.name_short))})
    return out


def hf_partitions(h, p, kmax):
    """Eq. 2: optimal contiguous partition of classes sorted by h (exact dynamic programming).
    Returns {K: list of group index arrays} for K = 1..kmax."""
    n = len(h)
    S0, S1, S2 = (np.r_[0, np.cumsum(x)] for x in (p, p * h, p * h * h))
    def sse(i, j):  # weighted within-SS of sorted items i..j-1
        w = S0[j] - S0[i]
        return 0.0 if w <= 0 else (S2[j] - S2[i]) - (S1[j] - S1[i]) ** 2 / w
    C = np.full((kmax + 1, n + 1), np.inf); C[0, 0] = 0
    cut = np.zeros((kmax + 1, n + 1), int)
    for k in range(1, kmax + 1):
        for j in range(k, n + 1):
            vals = [C[k - 1, i] + sse(i, j) for i in range(k - 1, j)]
            i = int(np.argmin(vals)); C[k, j] = vals[i]; cut[k, j] = i + k - 1
    parts = {}
    for k in range(1, kmax + 1):
        bounds, j = [], n
        for kk in range(k, 0, -1):
            i = cut[kk, j]; bounds.append((i, j)); j = i
        parts[k] = [np.arange(a, b) for a, b in reversed(bounds)]
    return parts


# ---------------------------------------------------------------- 3. evaluation
def evaluate(d, labels, name):
    """Eq. 3-7 for one grouping. Representative values fixed from Riber, tested on Ed q."""
    gs = group_stats(d, labels, w="q")
    hb = pd.Series(labels, index=d.index).map(gs.h_bar)
    mu = (d.p * d.h).sum()
    V = (d.p * (d.h - mu) ** 2).sum()
    J = (d.p * (d.h - hb) ** 2).sum()
    H_fine = (d.q * d.h).sum()                                    # Eq. 6
    H_hat = (gs.Q * gs.h_bar).sum()                               # Eq. 3
    gs["dH_g"] = pd.Series(d.q * (hb - d.h)).groupby(pd.Series(labels, index=d.index), sort=False).sum()
    assert abs(gs.dH_g.sum() - (H_hat - H_fine)) < 1e-9          # Eq. 7a = sum of 7b
    assert abs((gs.P * gs.h_bar).sum() - mu) < 1e-9               # grouping preserves Riber mean
    row = dict(scheme=name, K=len(gs), I=1 - J / V, E=np.sqrt(J), H_hat=H_hat, H_fine=H_fine,
               dH=H_hat - H_fine, dH_abs_sum_groups=gs.dH_g.abs().sum())
    if name != "PF":
        gs = gs.sort_values("h_bar")
    return row, gs.assign(scheme=name)


def run(root=ROOT, kmax=None, make_figs=True):
    out = root / "results" / "sec32"; out.mkdir(parents=True, exist_ok=True)
    d = load(root)
    d["name_short"] = d.name.str.replace(r"\s*etc\.?", "", regex=True).str.strip(" ,")
    n = len(d)
    kmax = kmax or n
    order = np.argsort(d.h.values, kind="stable")
    parts = hf_partitions(d.h.values[order], d.p.values[order], kmax)

    rows, groups = [], []
    r, g = evaluate(d, d.group.values, "PF"); rows.append(r); groups.append(g)
    K_pf = r["K"]
    hf_labels = {}
    for k, pt in parts.items():
        lab = np.empty(n, object)
        for gi, idx in enumerate(pt):
            lab[order[idx]] = f"HF{k}-{gi + 1}"
        hf_labels[k] = lab
        r, g = evaluate(d, lab, f"HF{k}"); rows.append(r)
        if k == K_pf:
            groups.append(g)
    t3 = pd.DataFrame(rows)
    assert abs(t3.loc[t3.scheme == f"HF{n}", "I"].iloc[0] - 1) < 1e-9 if kmax == n else True
    k_match = int(t3[(t3.scheme != "PF") & (t3.I >= t3.I[0])].K.min())  # smallest HF K beating PF
    s4 = pd.concat(groups).reset_index(names="group")[["scheme", "group", "n", "members", "P", "Q", "h_bar", "dH_g"]]

    summary = dict(
        scope_classes=n, L_evap=L_EVAP, riber_mean_h=float((d.p * d.h).sum()),
        ed_H_fine=float(t3.H_fine[0]), V_R=float((d.p * (d.h - (d.p * d.h).sum()) ** 2).sum()),
        PF=t3.iloc[0].drop("scheme").round(4).to_dict(),
        HF_same_K=t3[t3.scheme == f"HF{K_pf}"].iloc[0].drop("scheme").round(4).to_dict(),
        HF_smallest_K_with_I_ge_PF=k_match)
    t3.round(5).to_csv(out / "T3_retention.csv", index=False)
    s4.round(5).to_csv(out / "S4_groups.csv", index=False, encoding="utf-8-sig")
    d[["name", "riber_name", "group", "rhw_pct", "riber_ts_contrib", "riber_ts", "riber_lhv_wet",
       "dm", "h", "p", "q"]].assign(
        hf_sameK=hf_labels[K_pf]).round(5).to_csv(out / "S3b_classes32.csv", encoding="utf-8-sig")
    (out / "summary32.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if make_figs:
        figures(t3, s4, K_pf, out)
    return dict(d=d, t3=t3, s4=s4, summary=summary)


# ---------------------------------------------------------------- 4. figures
def figures(t3, s4, K_pf, out, kshow=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False})
    hf = t3[t3.scheme != "PF"].query("K <= @kshow")
    pf = t3.iloc[0]
    fig, a1 = plt.subplots(figsize=(5.2, 3.2))
    a1.plot(hf.K, hf.I, "o-", color="#1f4e79", ms=3, label="HF: information retained $I_C$")
    a1.plot(pf.K, pf.I, "s", color="#c0392b", ms=6, label="PF (Ed Table 2 groups)")
    a1.set_xlabel("number of groups K"); a1.set_ylabel("$I_C$ (Riber basis)"); a1.set_ylim(0, 1.02)
    a2 = a1.twinx(); a2.spines["top"].set_visible(False)
    a2.plot(hf.K, hf.dH.abs(), "^--", color="#7f8c8d", ms=3, lw=.8, label="HF: |ΔH| on Ed")
    a2.plot(pf.K, abs(pf.dH), "D", color="#e67e22", ms=5, label="PF: |ΔH| on Ed")
    a2.set_ylabel("|ΔH_C| on Ed composition (MJ/kg dry)")
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, fontsize=6.5, frameon=False, loc="center right")
    a1.set_title("Fig. 3  Information retention vs number of groups", loc="left", fontsize=8.5)
    fig.savefig(out / "fig3_retention.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True, gridspec_kw=dict(wspace=0.55))
    for ax, sc in zip(axs, ["PF", f"HF{K_pf}"]):
        g = s4[s4.scheme == sc]
        lab = g.group if sc == "PF" else [f"{x.split('-')[1]}: {h:.1f}" for x, h in zip(g.group, g.h_bar)]
        ax.barh(range(len(g)), g.dH_g, color=np.where(g.dH_g > 0, "#c0392b", "#2e86c1"))
        ax.set_yticks(range(len(g)), lab); ax.axvline(0, color="k", lw=.5); ax.invert_yaxis()
        tot = g.dH_g.sum()
        ax.set_title(f"{sc}: ΔH = {tot:+.2f} MJ/kg dry", fontsize=8)
        ax.set_xlabel("ΔH_C,g (MJ/kg dry)")
    axs[1].set_ylabel("HF group: mean LHV", fontsize=7)
    fig.suptitle("Fig. 4  Group contributions to prediction bias on Ed composition", x=0.01, y=1.06,
                 ha="left", fontsize=8.5)
    fig.savefig(out / "fig4_bias.png", dpi=300, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 200)
    print(json.dumps(res["summary"], indent=1))
    print(res["t3"].head(13).round(4).to_string(index=False))
    print(res["s4"].round(3).to_string(index=False))
