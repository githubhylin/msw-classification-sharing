"""Step 3: cell scores, tracing scopes and truth-based evaluation from the Monte Carlo group diagnoses.
Writes results/truth_eval/{T2_by_n_threshold, T3_A_cell_capture, T4_cell_scores, T6_control, T7_compat}.csv"""
import sys
import numpy as np, pandas as pd
import core

u, A, sG, cells = core.setup()
TR = core.truth(u)
TE = core.ROOT / "results" / "truth_eval"; TE.mkdir(parents=True, exist_ok=True)


def scored(G):
    """Per replicate x scenario x n: side scores for each cell, cell score, single-grouping scope masks."""
    out = []
    for (rep, scen, n), g in G.groupby(["rep", "scenario", "n"], sort=False):
        side = {(r.scheme, r.group): (2 if r.NE else 1 if r.SS else 0) for r in g.itertuples()}
        ss = {(r.scheme, r.group): r.SS for r in g.itertuples()}
        for c in cells:
            pf, hf = c.split("|")
            out.append((rep, scen, n, c, side[("PF", pf)], side[("HF", hf)], ss[("PF", pf)], ss[("HF", hf)]))
    return pd.DataFrame(out, columns=["rep", "scenario", "n", "cell", "pf", "hf", "pf_SS", "hf_SS"]).assign(
        score=lambda d: d.pf + d.hf)


def evaluate(S, scen="main"):
    T = TR[scen]; tot = T.delta_heat.abs().sum(); totA = T.delta_heat[T.A].abs().sum(); nA = int(T.A.sum())
    rows = []
    for (n, rep), x in S[S.scenario == scen].groupby(["n", "rep"]):
        x = x.set_index("cell")
        masks = {f"score>={k}": x.score >= k for k in (4, 3, 2)}
        masks["PF alone"] = x.pf_SS; masks["HF alone"] = x.hf_SS
        for m, mk in masks.items():
            c = mk[mk].index
            M = T.true_share[c].sum(); B = T.delta_heat[c].abs().sum() / tot
            rows.append(dict(n=n, rep=rep, method=m, cells=len(c), hits=int(T.A[c].sum()), M=M, B=B,
                             B_A=T.delta_heat[c][T.A[c]].abs().sum() / totA, E=B / M if M > 0 else np.nan,
                             no_cand=len(c) == 0, set=";".join(sorted(c))))
    return pd.DataFrame(rows), nA


def summarise(R, nA):
    q = lambda s, p: np.nanpercentile(s, p) if np.isfinite(s).any() else np.nan
    out = []
    for (n, m), x in R.groupby(["n", "method"]):
        ref = R[(R.n == R.n.max()) & (R.method == m)].set.value_counts().idxmax()
        Bref = R[(R.n == R.n.max()) & (R.method == m) & (R.set == ref)].B.iloc[0]
        out.append(dict(n=n, method=m, replicates=len(x), empty=x.no_cand.mean(), cells_mean=x.cells.mean(),
                        hits_mean=x.hits.mean(), nonA_mean=(x.cells - x.hits).mean(), A_coverage_mean=(x.hits / nA).mean(),
                        M_median=x.M.median(), M_mean=x.M.mean(), B_median=x.B.median(), B_mean=x.B.mean(),
                        B_A_mean=x.B_A.mean(), E_median=x.E.median(), E_p05=q(x.E, 5), E_p95=q(x.E, 95),
                        same_as_ref=(x.set == ref).mean(), ref_relative_B=x.B.mean() / Bref))
    return pd.DataFrame(out)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "a100"
    G = pd.read_csv(core.ROOT / "results" / "mc" / f"groups_{tag}.csv.gz")
    C = pd.read_csv(core.ROOT / "results" / "mc" / f"compat_{tag}.csv")
    S = scored(G)
    S.to_csv(TE / f"cell_scores_{tag}.csv.gz", index=False)
    R, nA = evaluate(S)
    R.to_csv(TE / f"replicate_scopes_{tag}.csv.gz", index=False)
    # T5: equal total records - single grouping uses all records of one grouping, shared splits them equally
    q = lambda s, p: np.nanpercentile(s, p)
    rows = []
    for tot in sorted({2 * n for n in R.n.unique()} & {24, 72, 120, 240}):
        for lab, m, n in (("PF alone", "PF alone", tot), ("HF alone", "HF alone", tot)) + tuple(
                (f"shared {tot//2}+{tot//2}, score>={k}", f"score>={k}", tot // 2) for k in (4, 3, 2)):
            x = R[(R.n == n) & (R.method == m)]
            if x.empty: continue
            st = lambda v, k: {f"{k}_mean": v.mean(), f"{k}_median": v.median(), f"{k}_p05": q(v, 5), f"{k}_p95": q(v, 95)}
            rows.append(dict(design=lab if lab.startswith("shared") else f"{lab} ({tot})",
                             composition_records=f"{n} {m[:2]}" if not lab.startswith("shared") else f"{n} PF + {n} HF",
                             lhv_records=f"{n//3} {m[:2]}" if not lab.startswith("shared") else f"{n//3} PF + {n//3} HF",
                             replicates=len(x), empty=x.no_cand.mean(), cells_mean=x.cells.mean(), A_hits_mean=x.hits.mean(),
                             A_coverage_mean=(x.hits / nA).mean(), **st(x.M, "M"), **st(x.B, "B"), **st(x.B_A, "B_A"), **st(x.E, "E")))
    pd.DataFrame(rows).round(6).to_csv(TE / f"T5_equal_records_{tag}.csv", index=False)
    T2 = summarise(R, nA); T2.round(4).to_csv(TE / f"T2_by_n_threshold_{tag}.csv", index=False)
    # A-cell capture (score >= k) and cell score distribution
    A = TR["main"].index[TR["main"].A]
    T3 = pd.concat([S[S.scenario == "main"].groupby(["n", "cell"]).score.apply(lambda s: (s >= k).mean()).rename("freq").reset_index().assign(threshold=k)
                    for k in (4, 3, 2)])
    T3[T3.cell.isin(A)].round(4).to_csv(TE / f"T3_A_cell_capture_{tag}.csv", index=False)
    T4 = S[S.scenario == "main"].groupby(["n", "cell"]).agg(score_mean=("score", "mean"),
            **{f"score_{k}": ("score", lambda s, k=k: (s == k).mean()) for k in range(5)},
            PF_side2=("pf", lambda s: (s == 2).mean()), PF_side1=("pf", lambda s: (s == 1).mean()),
            HF_side2=("hf", lambda s: (s == 2).mean()), HF_side1=("hf", lambda s: (s == 1).mean())).reset_index()
    T4.round(4).to_csv(TE / f"T4_cell_scores_{tag}.csv", index=False)
    # control scenario
    Gc = G[G.scenario == "control"]; Sc = S[S.scenario == "control"]
    T6 = pd.DataFrame(dict(any_NE=Gc.groupby(["n", "rep"]).NE.any().groupby("n").mean(),
                           mean_groups_NE=Gc.groupby(["n", "rep"]).NE.sum().groupby("n").mean(),
                           any_SS=Gc.groupby(["n", "rep"]).SS.any().groupby("n").mean(),
                           score4_empty=Sc.groupby(["n", "rep"]).score.max().lt(4).groupby("n").mean(),
                           score3_empty=Sc.groupby(["n", "rep"]).score.max().lt(3).groupby("n").mean()))
    T6.round(4).to_csv(TE / f"T6_control_{tag}.csv")
    T7 = C.groupby(["scenario", "n"]).compat.apply(lambda s: int((s != "ok").sum())).unstack(0)
    T7.to_csv(TE / f"T7_compat_{tag}.csv")
    print(T2[T2.method.str.startswith("score")].pivot(index="n", columns="method", values=["empty", "M_median", "B_median", "B_mean", "E_median"]).round(3).to_string())
    print(T6.round(3).to_string()); print(T7.to_string())
