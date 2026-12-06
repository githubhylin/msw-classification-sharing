"""Step 1: 30 computing units for the shared diagnosis (Methods 2.4, SI Text S2.1).
Output results/units30.csv : unit, members, PF, HF, cell, correspondence type, Gotze classes,
  p (Riber dry share), h (Riber dry LHV), q (Edjabou dry share), h_star (Gotze dry LHV), basis
Output results/units30_gotze_weights.csv : weight a_ik of Gotze class k in unit i (used for h_star and for
  propagating Gotze replicate SD to unit LHV observations), with the class mean, SD and n.
Currently built on the legacy rcr31-33 code; to be replaced by a standalone implementation in step 2."""
import sys, pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "legacy"))
import rcr33
u, sens = rcr33.load(ROOT)
u = rcr33.groupings(u) if rcr33.groupings(u) is not None else u
G = pd.read_csv(ROOT / "data" / "gotze52.csv").set_index("id")
rows = []
for unit, x in u.iterrows():
    Gs = x.G.split(";"); w = G.rhw_pct[Gs]
    if x.type in ("1:1", "n:1"):
        a = pd.Series(1.0, index=Gs[:1])
    elif x.type == "1:n":
        a = w / w.sum()
    else:                                    # n:n: Ed wet x common combination dm (dm cancels in normalised weights)
        a = w / w.sum()
    assert abs((a * G.gotze_lhv_dry[a.index]).sum() - x.h_star) < 1e-9, unit
    for k, ak in a.items():
        rows.append(dict(unit=unit, gotze_class=k, gotze_id=G.gotze_id[k], weight=ak,
                         lhv_dry_mean=G.gotze_lhv_dry[k], lhv_dry_sd=G.gotze_lhv_sd[k], n_replicates=G.gotze_n[k]))
W = pd.DataFrame(rows)
cols = ["members", "name", "PF", "HF", "cell", "type", "block", "G", "p", "h", "q", "h_star", "h_star_basis"]
u[cols].to_csv(ROOT / "results" / "units30.csv")
W.to_csv(ROOT / "results" / "units30_gotze_weights.csv", index=False)
# checks against SI Table S9 (truth frame of the 13 cells)
H = (u.p * u.h).sum()
c = u.groupby("cell").apply(lambda x: pd.Series(dict(u=len(x), hist=x.p.sum(), true=x.q.sum(),
        dHC=((x.q * x.h_star).sum() - (x.p * x.h).sum()) / H)), include_groups=False)
print(f"units {len(u)}, cells {c.shape[0]}, H_hist {H:.2f}, sum p {u.p.sum():.6f}, sum q {u.q.sum():.6f}")
print(c.sort_values("dHC", key=abs, ascending=False).round(4).to_string())
