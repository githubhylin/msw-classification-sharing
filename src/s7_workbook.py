"""Builds the Supplementary Data workbook (RCR_S_Supplementary_Data.xlsx) from the result files only.
Run after s0-s5. Every sheet is written from results/ so that tables, figures and the workbook share one source."""
import numpy as np
import pandas as pd
import core

R = core.ROOT / "results"
TE, MC, CAL = R / "truth_eval", R / "mc", R / "calibration"
OUT = R / "RCR_S_Supplementary_Data.xlsx"
q = lambda s, p: np.nanpercentile(s, p) if np.isfinite(s).any() else np.nan
DESIGNS = {"D1": 12, "D2": 36, "D3": 60, "D4": 120, "D5": 240}


def t1(u, tr):
    g = u.assign(ph=u.p * u.h, qt=u.q * u.h_star, fine=(u.q * (u.h_star - u.h)).abs(),
                 dc=(u.q - u.p) * u.h, dl=u.q * (u.h_star - u.h)).groupby("cell").agg(
        p=("p", "sum"), q=("q", "sum"), ph=("ph", "sum"), qt=("qt", "sum"), fine=("fine", "sum"), dc=("dc", "sum"),
        dl=("dl", "sum"), units=("p", "size"))
    h0, h1 = g.ph / g.p, g.qt / g.q
    T = pd.DataFrame(dict(share_change=g.q - g.p, cell_lhv_change=h1 - h0, fine_lhv_change_heat=g.fine,
                          delta_heat=g.qt - g.ph, delta_composition=g.dc, delta_lhv=g.dl,
                          true_share=g.q, hist_cell_lhv=h0, dHC=(g.qt - g.ph) / g.ph.sum(),
                          true_heat_share=g.qt / g.qt.sum(), dLHV_pct_of_hist=(h1 - h0) / h0, units=g.units,
                          in_A=tr.A))
    return T.sort_values("dHC").rename_axis("cell").reset_index()


def t2(Rs, nA):
    out = []
    for (n, k), x in Rs.groupby(["n", "k"]):
        ref_rows = Rs[(Rs.n == Rs.n.max()) & (Rs.k == k)]
        ref = ref_rows.set.value_counts().idxmax(); Bref = ref_rows[ref_rows.set == ref].B.iloc[0]
        ne = x[~x.no_cand]
        st = lambda v, key: {f"{key}_mean": v.mean(), f"{key}_median": v.median(), f"{key}_p05": q(v, 5), f"{key}_p95": q(v, 95)}
        out.append(dict(n=n, threshold=k, replicates=len(x), empty=x.no_cand.mean(), cells_mean=x.cells.mean(),
                        cells_median=x.cells.median(), hits_mean=x.hits.mean(), hits_mean_nonempty=ne.hits.mean(),
                        nonA_cells_mean=(x.cells - x.hits).mean(), hit_ratio_nonempty=(ne.hits / ne.cells).mean(),
                        A_coverage_mean=(x.hits / nA).mean(), all_A_captured=(x.hits == nA).mean(),
                        same_as_ref=(x.set == ref).mean(), ref_relative_B=x.B.mean() / Bref,
                        **st(x.M, "M"), **st(x.B, "B"), **st(x.B_A, "B_A"), **st(x.E, "E")))
    return pd.DataFrame(out).sort_values(["n", "threshold"], ascending=[True, False])


def t11(u):
    """Cell-level share bounds and strong signals (Fig. 4a,b; Section 3.3), main and control scenarios,
    n = 12, 36, 60, 120, 240 composition records per classification (LHV records n/3)."""
    B = pd.read_csv(MC / "cell_bounds_a100.csv.gz")
    g = u.groupby("cell").agg(PF_group=("PF", "first"), HF_group=("HF", "first"), units=("p", "size"),
                              hist_share=("p", "sum"), hist_lhv_min=("h", "min"), hist_lhv_max=("h", "max"))
    hs = B.cell.map(g.hist_share)
    B = B.assign(strong_share=(hs < B.shared_lo) | (hs > B.shared_hi),
                 lhv_bounded=(B.lhv_status_lo == core.OK) & (B.lhv_status_hi == core.OK))
    cols = ["PF_lo", "PF_hi", "HF_lo", "HF_hi", "shared_lo", "shared_hi"]
    a = B.groupby(["scenario", "n", "cell"]).agg(
        **{f"{c}_median": (c, "median") for c in cols},
        freq_strong_share_signal=("strong_share", "mean"), freq_strong_lhv_signal=("strong_lhv", "mean"),
        compatible_replicates=("rep", "nunique"), replicates_with_bounded_cell_lhv=("lhv_bounded", "sum")).reset_index()
    a = a.join(g, on="cell")
    a.insert(2, "lhv_records", a.n // 3)
    a["scenario"] = pd.Categorical(a.scenario, ["main", "control"])
    first = ["scenario", "n", "lhv_records", "cell", "PF_group", "HF_group", "units", "hist_share", "hist_lhv_min", "hist_lhv_max"]
    return a[first + [c for c in a.columns if c not in first]].sort_values(["scenario", "n", "cell"]).reset_index(drop=True)


if __name__ == "__main__":
    u, A, sG, cells = core.setup()
    tr = core.truth(u)["main"]
    T1 = t1(u, tr)
    Rp = pd.read_csv(TE / "replicate_scopes_a100.csv.gz")
    Rs = Rp[Rp.method.str.startswith("score")].assign(k=lambda d: d.method.str[-1].astype(int))
    Rs["set"] = Rs.set.fillna("")
    T2 = t2(Rs, int(tr.A.sum()))
    order = T1.cell[T1.in_A].tolist()
    T3 = pd.read_csv(TE / "T3_A_cell_capture_a100.csv").rename(columns={"freq": "freq_in_scope"})
    T3["dHC"] = T3.cell.map(tr.dHC); T3["o"] = T3.cell.map({c: i for i, c in enumerate(order)})
    T3 = T3.sort_values(["n", "threshold", "o"], ascending=[True, False, True])[["n", "threshold", "cell", "dHC", "freq_in_scope"]]
    T4 = pd.read_csv(TE / "T4_cell_scores_a100.csv"); T4["dHC"] = T4.cell.map(tr.dHC); T4["in_A"] = T4.cell.map(tr.A)
    T5 = pd.read_csv(TE / "T5_equal_records_a100.csv")
    T6 = pd.read_csv(TE / "T6_control_a100.csv")
    T6 = pd.DataFrame(dict(design=[f"N{n:03d}" for n in T6.n], any_group_NE=T6.any_NE, mean_groups_NE=T6.mean_groups_NE,
                           any_group_SS=T6.any_SS, top_set_empty=T6.score4_empty, score3_empty=T6.score3_empty, n=T6.n))
    G = pd.read_csv(MC / "groups_a100.csv.gz"); G = G[G.scenario == "control"]
    Bd = pd.read_csv(MC / "cell_bounds_a100.csv.gz"); Bd = Bd[Bd.scenario == "control"]
    rows = []
    for d, n in DESIGNS.items():
        g = G[G.n == n].groupby("rep"); b = Bd[Bd.n == n].groupby("rep").strong_lhv
        rows.append(dict(design=d, n_compatible=g.ngroups, freq_any_group_not_explained=g.NE.any().mean(),
                         mean_groups_not_explained=g.NE.sum().mean(), freq_any_cell_lhv_signal=b.any().mean(),
                         mean_cells_lhv_signal=b.sum().mean(), freq_any_follow_up_descriptive=g.SS.any().mean(), alpha0=100))
    T6b = pd.DataFrame(rows)
    T7 = pd.read_csv(TE / "T7_compat_a100.csv").melt(id_vars="n", var_name="scenario", value_name="incompatible")
    T7 = T7.assign(design=[f"N{n:03d}" for n in T7.n], replicates=1000)[["scenario", "design", "replicates", "incompatible", "n"]]
    T7 = T7.sort_values(["scenario", "n"])
    T8 = pd.read_csv(TE / "T8_alpha_sensitivity.csv")
    T9 = pd.read_csv(CAL / "T9_rare_category.csv")
    T10 = pd.read_csv(core.ROOT / "data" / "bali" / "bali_monthly_reports.csv")
    T10b = pd.read_csv(CAL / "T10b_alpha0_calibration.csv", index_col=0)
    T11 = t11(u)
    readme = pd.DataFrame([
        ("T1", "Table S9", "s7_workbook.py (from units30)", "truth frame per cell"),
        ("T2", "Tables S10, S13, Figs. S2, S3", "s3_truth_eval.py, s7_workbook.py", "per n and threshold: empty, cells, hits, coverage, M, B, B_A, E (means, medians, 5-95 %), stability"),
        ("T3", "Table S11a", "s3_truth_eval.py", "capture frequency of main-impact cells"),
        ("T4", "Table S11b", "s3_truth_eval.py", "score distribution per cell"),
        ("T5", "Table S12, Fig. 4c", "s3_truth_eval.py", "equal numbers of records"),
        ("T6", "Table S8", "s3_truth_eval.py", "control scenario"),
        ("T6b", "Table S8 (strong LHV signal)", "s4_bounds.py, s7_workbook.py", "control strong LHV signal (n = 12, 36, 60, 120, 240)"),
        ("T7", "Table S8 (compatibility)", "s2_mc.py", "incompatible compositions"),
        ("T8", "Table S14, Fig. S4", "s5_alpha.py", "alpha0 sensitivity"),
        ("T9", "Table S5", "s0_alpha0.py", "rare-category share, Dirichlet vs discrete items"),
        ("T10", "Table S5b, Text S2.1 (Note 1)", "data/bali/bali_monthly_reports.csv", "Bali incinerator monthly sampling reports, 2022-07 to 2026-08 (50 reports x 3 samples), with report URL"),
        ("T10b", "Table S5b", "s0_alpha0.py", "alpha0 calibration: component means and variances, estimates, month-level bootstrap 5-95 %"),
        ("T11", "Fig. 4a,b, Section 3.3, Text S4.1", "s4_bounds.py, s7_workbook.py", "per scenario, n (12, 36, 60, 120, 240) and cell: median feasible share bounds (PF alone, HF alone, shared), strong share and LHV signal frequencies, compatible replicates; other record counts not computed")],
        columns=["sheet", "SI item", "script", "content"])
    note = ("Units: physical composition, moisture, ash and combustible in % (wet basis) as printed; hhv_kcal, lhv_kcal in kcal/kg. "
            "Samples: pit = 貯坑垃圾, A = 甲方垃圾, B = 乙方垃圾. Source: Bali Refuse Incineration Plant, New Taipei City, "
            "monthly waste-property reports (public).")
    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        readme.to_excel(w, "README", index=False)
        for name, df in (("T1", T1), ("T2", T2), ("T3", T3), ("T4", T4), ("T5", T5), ("T6", T6), ("T7", T7),
                         ("T8", T8), ("T9", T9), ("T6b", T6b)):
            df.to_excel(w, name, index=False)
        pd.concat([T10, pd.DataFrame([{}, {"report_month_ROC": note}])], ignore_index=True).to_excel(w, "T10", index=False)
        k = list(T10b.index).index("days")
        pd.concat([T10b.iloc[:k], pd.DataFrame(index=[None]), T10b.iloc[k:]]).to_excel(w, "T10b")
        T11.to_excel(w, "T11", index=False)
    print(OUT)
