"""Section 3.3 (Methods 2.4): sharing PF and HF observations to trace fine-class data.

Simulated population on the 3.1 common combustible scope (Wood excluded: no G counterpart).
  initial state : Riber dry shares p, Riber dry LHV h     -> PF5 / HF5 and group values (fixed)
  changed state : Ed dry shares q,    Ed-Gotze LHV h*     -> what the operators observe
Analysis units: Riber classes, except that the n:n block (R5 Other hard plastic + R6 Non-recyclable
plastic) is merged into ONE unit before any grouping, because its internal R x G split is unresolved
(3.1: 0 of 32 whole-class assignments consistent).

Two purposes only:
 1. composition sharing  : how PF + HF group shares narrow the feasible share of each PF x HF cell
                           (continuous proportions; the 0/1 rule of 3.1 does not apply here)
 2. adding group LHV     : can historical fine-class LHV still explain the observations, and which
                           cells deserve priority re-measurement
Diagnosis uses observations only; the known truth of the simulation is evaluated separately.
"""
from pathlib import Path
import itertools, json, sys
import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcr31, rcr32  # noqa: E402

# ---- simulation assumptions (single place) --------------------------------------------------------
SETTINGS = dict(
    share_tol=0.005,   # +- tolerance on each observed group dry share (fraction of combustible dry mass)
    lhv_cv=0.03,       # coefficient of variation of a group LHV measurement
    z=2.0,             # flag when the observation is more than z sigma from what can be explained
    k_hf=5,            # number of HF groups (same as PF)
    gap_share=0.03,    # truth evaluation only: "obvious" share change of a cell
    gap_lhv=2.0,       # truth evaluation only: "obvious" LHV change of a cell, MJ/kg dry
)
STATUS = {"not_explained": "historical LHV cannot explain - priority re-measurement",
          "follow_up": "own coefficient fails, composition change could explain - follow up",
          "explainable": "explainable under the set tolerances (not proof that LHV is unchanged)"}
ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------- 1. units and the two states
def load(root=ROOT):
    s = SETTINGS
    r31 = rcr31.run(root, make_figs=False)
    blocks = r31["s1"][r31["s1"].role.isin(["anchor", "selected"]) & r31["s1"].combustible.fillna(False)]
    G = pd.read_csv(root / "data" / "gotze52.csv").set_index("id")
    R = rcr32.load(root)                               # 32 Riber classes with dm, h (dry LHV)
    R = R.drop(index="R9")                             # Wood: no Gotze counterpart in 3.1
    R["p"] = R.riber_ts_contrib / R.riber_ts_contrib.sum()
    R["ed_dry"] = R.rhw_pct * R.dm                     # Ed wet x Riber dm (Methods 2.2)
    units, sens = [], {}
    for b in blocks.itertuples():
        Rs, Gs = b.R.split(";"), b.G.split(";")
        w = G.rhw_pct[Gs]; hg = G.gotze_lhv_dry[Gs]
        assert hg[w > 0].notna().all() and (w[hg.isna()] == 0).all(), b.key
        Gp = [g for g in Gs if w[g] > 0]
        members = [Rs] if b.type == "n:n" else [[r] for r in Rs]
        for m in members:
            x = R.loc[m]
            if b.type in ("1:1", "n:1"):
                h_star = float(hg[Gp[0]])
                basis = ("1:1: Gotze class LHV" if b.type == "1:1" else
                         "n:1: one Gotze class mean assigned to each Riber member (property-assignment assumption)")
            elif b.type == "1:n":
                # G classes inherit the dm of their single Riber parent (Methods 2.2), so dry weights
                # are proportional to Ed wet weights
                h_star = float((w[Gp] * hg[Gp]).sum() / w[Gp].sum())
                basis = "1:n: Gotze classes weighted by Ed wet x Riber-parent dm"
            else:
                # combination-level assumption: one common dm for the whole n:n block, chosen so that
                # the G-side dry mass equals the R-side dry mass (sum of Ed wet x Riber dm)
                dm_c = x.ed_dry.sum() / x.rhw_pct.sum()
                gdry = w[Gp] * dm_c
                gdry *= x.ed_dry.sum() / gdry.sum()
                assert abs(gdry.sum() - x.ed_dry.sum()) < 1e-12
                h_star = float((gdry * hg[Gp]).sum() / gdry.sum())
                basis = "n:n combined unit: Gotze classes weighted by Ed wet x common combination dm"
                # sensitivity: each G class dm anywhere in the range of the members' Riber dm
                lo_dm, hi_dm = x.dm.min(), x.dm.max()
                vals = [float((w[Gp] * np.array(v) * hg[Gp]).sum() / (w[Gp] * np.array(v)).sum())
                        for v in itertools.product([lo_dm, hi_dm], repeat=len(Gp))]
                sens = dict(unit="+".join(m), common_dm=round(dm_c, 4), h_star=round(h_star, 4),
                            dm_range=[round(lo_dm, 4), round(hi_dm, 4)],
                            h_star_range_if_G_dm_vary=[round(min(vals), 4), round(max(vals), 4)])
            assert x.group.nunique() == 1
            units.append(dict(unit="+".join(m), members=";".join(m), name=" + ".join(x.name),
                              PF=x.group.iloc[0], block=b.key, type=b.type, G=";".join(Gp),
                              p=x.p.sum(), h=(x.p * x.h).sum() / x.p.sum(), ed_dry=x.ed_dry.sum(),
                              h_star=h_star, h_star_basis=basis))
    u = pd.DataFrame(units).set_index("unit")
    u["q"] = u.ed_dry / u.ed_dry.sum()
    # integrity: shares sum to 1, every Riber class used once, the n:n block not split
    used = [m for ms in u.members for m in ms.split(";")]
    assert len(used) == len(set(used)) == 31 and abs(u.p.sum() - 1) < 1e-12 and abs(u.q.sum() - 1) < 1e-12
    assert not any(set(ms.split(";")) < {"R5", "R6"} for ms in u.members), "n:n block was split"
    u["name_short"] = u.name.str.replace(r"\s*etc\.?", "", regex=True).str.strip(" ,")
    return u, sens


def groupings(u):
    order = np.argsort(u.h.values, kind="stable")
    parts = rcr32.hf_partitions(u.h.values[order], u.p.values[order], SETTINGS["k_hf"])[SETTINGS["k_hf"]]
    hf = np.empty(len(u), object)
    for k, idx in enumerate(parts):
        hf[order[idx]] = f"HF{k + 1}"
    u["HF"] = hf
    u["cell"] = u.PF + "|" + u.HF
    return u


def observe(u):
    """Operators' observations in the changed state, and their fixed Riber-based coefficients."""
    obs = []
    for sc in ("PF", "HF"):
        for g, x in u.groupby(sc, sort=False):
            Q = x.q.sum(); H = (x.q * x.h_star).sum() / Q
            obs.append(dict(scheme=sc, group=g, n_units=len(x), Q=Q, H_obs=H,
                            hbar=(x.p * x.h).sum() / x.p.sum(), sigma=SETTINGS["lhv_cv"] * H))
    obs = pd.DataFrame(obs)
    for sc in ("PF", "HF"):                                    # mass and heat balance
        assert abs(obs[obs.scheme == sc].Q.sum() - 1) < 1e-12
        assert abs((obs[obs.scheme == sc].Q * obs[obs.scheme == sc].H_obs).sum() - (u.q * u.h_star).sum()) < 1e-9
    return obs


# ---------------------------------------------------------------- 2. linear programs
def _lp_minmax(c, A, b, Aeq, beq):
    kw = dict(A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
    lo, hi = linprog(c, **kw), linprog(-c, **kw)
    return (lo.fun, -hi.fun) if lo.success and hi.success else (np.nan, np.nan)


def share_rows(member, obs, schemes):
    """|sum_{i in g} x_i - Q_g| <= tol for groups of the given schemes; member(o) -> 0/1 vector."""
    A, b = [], []
    for o in obs[obs.scheme.isin(schemes)].itertuples():
        a = member(o).astype(float)
        A += [a, -a]; b += [o.Q + SETTINGS["share_tol"], -(o.Q - SETTINGS["share_tol"])]
    return np.array(A), np.array(b)


def heat_rows(member, coef, obs, keep):
    """|sum_{i in g} coef_i x_i - Q_g H_g| <= z sigma_g Q_g for groups flagged in keep."""
    A, b = [], []
    for o in obs[keep].itertuples():
        a = member(o).astype(float) * coef
        t = SETTINGS["z"] * o.sigma * o.Q
        A += [a, -a]; b += [o.Q * o.H_obs + t, -(o.Q * o.H_obs - t)]
    return np.array(A).reshape(-1, len(coef)), np.array(b)


# ---------------------------------------------------------------- 3. diagnosis (observations only)
def diagnose(u, obs):
    """D0: each operator vs its own coefficient. D2: feasible group LHV range with the shared PF+HF
    shares and historical unit LHV. not_explained = D2 flag; follow_up = D0 flag only."""
    z = SETTINGS["z"]
    mem = lambda o: (u[o.scheme] == o.group).values
    A, b = share_rows(mem, obs, ["PF", "HF"])
    rows = []
    for o in obs.itertuples():
        m = mem(o)
        lo, hi = (v / o.Q for v in _lp_minmax(np.where(m, u.h.values, 0), A, b,
                                                np.vstack([np.ones(len(u)), m]), [1.0, o.Q]))
        z0 = (o.H_obs - o.hbar) / o.sigma
        z2 = max(lo - o.H_obs, o.H_obs - hi, 0) / o.sigma
        rows.append(dict(scheme=o.scheme, group=o.group, n_units=o.n_units, Q_obs=o.Q, H_obs=o.H_obs,
                         hbar_own=o.hbar, z_own=z0, feasible_lo=lo, feasible_hi=hi, z_shared=z2))
    g = pd.DataFrame(rows)
    g["flag_own"], g["flag_shared"] = g.z_own.abs() > z, g.z_shared > z
    g["status"] = np.select([g.flag_shared, g.flag_own], ["not_explained", "follow_up"], "explainable")
    return g


def cells_diagnosis(u, obs, g):
    """Per PF x HF cell, from observations only:
    - feasible share range under PF only, HF only, PF+HF shares (purpose 1);
    - margins-only identification: cell shares x_c and heat y_c that reproduce all group shares and
      group heats (no fine LHV assumed); cell LHV range = [y_lo/x_hi, y_hi/x_lo] (purpose 2);
    - heat-contribution range with historical LHV, before/after adding explainable group LHVs."""
    cells = sorted(u.cell.unique()); C = len(cells)
    key = {c: dict(zip(("PF", "HF"), c.split("|"))) for c in cells}
    cmem = lambda o: np.array([key[c][o.scheme] == o.group for c in cells])
    out = pd.DataFrame(index=pd.Index(cells, name="cell"))
    out["PF"] = [key[c]["PF"] for c in cells]; out["HF"] = [key[c]["HF"] for c in cells]
    out["n_units"] = [int((u.cell == c).sum()) for c in cells]
    out["members"] = ["; ".join(u.name_short[u.cell == c]) for c in cells]
    out["riber_share"] = [u.p[u.cell == c].sum() for c in cells]
    out["riber_lhv"] = [(u.p * u.h)[u.cell == c].sum() / u.p[u.cell == c].sum() for c in cells]
    one = (np.ones((1, C)), [1.0])
    for name, sch in {"PF": ["PF"], "HF": ["HF"], "PF+HF": ["PF", "HF"]}.items():
        A, b = share_rows(cmem, obs, sch)
        r = [_lp_minmax(np.eye(C)[i], A, b, *one) for i in range(C)]
        out[f"share_lo_{name}"] = [x[0] for x in r]; out[f"share_hi_{name}"] = [x[1] for x in r]
        out[f"W_share_{name}"] = out[f"share_hi_{name}"] - out[f"share_lo_{name}"]
    # margins-only identification (x_c, y_c)
    A1, b1 = share_rows(cmem, obs, ["PF", "HF"])
    A2, b2 = heat_rows(cmem, np.ones(C), obs, np.ones(len(obs), bool))
    A = np.vstack([np.hstack([A1, np.zeros_like(A1)]), np.hstack([np.zeros_like(A2), A2])])
    b = np.r_[b1, b2]
    eq = (np.r_[np.ones(C), np.zeros(C)][None], [1.0])
    xr = [_lp_minmax(np.eye(2 * C)[i], A, b, *eq) for i in range(C)]
    yr = [_lp_minmax(np.eye(2 * C)[C + i], A, b, *eq) for i in range(C)]
    out["lhv_lo_margins"] = [y[0] / x[1] if x[1] > 0 else np.nan for x, y in zip(xr, yr)]
    out["lhv_hi_margins"] = [y[1] / x[0] if x[0] > 1e-6 else np.inf for x, y in zip(xr, yr)]
    out["historical_lhv_outside_margin_range"] = (out.riber_lhv < out.lhv_lo_margins) | (out.riber_lhv > out.lhv_hi_margins)
    out["alone_in_row_or_column"] = [(out.PF == out.PF[c]).sum() == 1 or (out.HF == out.HF[c]).sum() == 1 for c in cells]
    # status of row / column; priority cells
    st = g.set_index(["scheme", "group"]).status
    out["row_status"] = [st[("PF", p)] for p in out.PF]; out["col_status"] = [st[("HF", h)] for h in out.HF]
    flagged = lambda s: s != "explainable"
    out["priority"] = np.select(
        [out.historical_lhv_outside_margin_range | (flagged(out.row_status) & flagged(out.col_status)),
         flagged(out.row_status) | flagged(out.col_status)], ["both sides / direct", "one side"], "none")
    # heat-contribution ranges with historical unit LHV (Eq. 8 with theta = heat contribution)
    umem = lambda o: (u[o.scheme] == o.group).values
    M = np.array([(u.cell == c).values for c in cells], float)
    As, bs = share_rows(umem, obs, ["PF", "HF"])
    keep = (g.status == "explainable").values
    Ah, bh = heat_rows(umem, u.h.values, obs, keep)
    oneu = (np.ones((1, len(u))), [1.0])
    for nm, (AA, bb) in {"shares": (As, bs), "shares+LHV": (np.vstack([As, Ah]), np.r_[bs, bh])}.items():
        r = [_lp_minmax(m * u.h.values, AA, bb, *oneu) for m in M]
        out[f"W_heat_{nm}"] = [x[1] - x[0] for x in r]
        r = [_lp_minmax(m, AA, bb, *oneu) for m in M]
        out[f"W_shareU_{nm}"] = [x[1] - x[0] for x in r]
    G = lambda a, b: float(1 - out[b].sum() / out[a].sum())          # Eq. 9
    red = dict(share_PF_to_PFHF=G("W_share_PF", "W_share_PF+HF"),
               share_HF_to_PFHF=G("W_share_HF", "W_share_PF+HF"),
               share_add_LHV=G("W_shareU_shares", "W_shareU_shares+LHV"),
               heat_add_LHV=G("W_heat_shares", "W_heat_shares+LHV"),
               group_LHV_used_as_constraints=int(keep.sum()), group_LHV_used_as_signals=int((~keep).sum()),
               feasible_after_adding_LHV=bool(np.isfinite(out["W_heat_shares+LHV"]).all()))
    return out.reset_index(), red


# ---------------------------------------------------------------- 4. truth evaluation (separate)
def evaluate(u, obs, g, cells):
    s = SETTINGS
    # groups: shift caused by fine LHV change alone, at the true shares
    t = {(sc, gg): (x.q * (x.h_star - x.h)).sum() / x.q.sum() for sc in ("PF", "HF") for gg, x in u.groupby(sc)}
    ge = g[["scheme", "group", "status"]].copy()
    ge["true_lhv_shift"] = [t[(r.scheme, r.group)] for r in ge.itertuples()]
    ge["truly_changed"] = ge.true_lhv_shift.abs() > s["z"] * s["lhv_cv"] * g.H_obs
    # cells: truth vs Riber; heat-weighted change = (q - p) h + q (h* - h)
    ce = cells[["cell", "PF", "HF", "members", "riber_share", "riber_lhv", "share_lo_PF+HF", "share_hi_PF+HF",
                "priority"]].copy().set_index("cell")
    agg = u.assign(ph=u.p * u.h, qh=u.q * u.h, qhs=u.q * u.h_star).groupby("cell")[["q", "ph", "qh", "qhs"]].sum()
    ce["true_share"] = agg.q; ce["true_lhv"] = agg.qhs / agg.q
    ce["delta_heat"] = agg.qhs - agg.ph
    ce["delta_composition"] = agg.qh - agg.ph
    ce["delta_lhv"] = agg.qhs - agg.qh
    assert np.allclose(ce.delta_heat, ce.delta_composition + ce.delta_lhv)
    assert abs(ce.delta_heat.sum() - ((u.q * u.h_star).sum() - (u.p * u.h).sum())) < 1e-9
    ce["obvious_share"] = (ce.true_share - ce.riber_share).abs() >= s["gap_share"]
    ce["obvious_lhv"] = (ce.true_lhv - ce.riber_lhv).abs() >= s["gap_lhv"]
    ce["share_change_caught"] = (ce.riber_share < ce["share_lo_PF+HF"] - 1e-9) | (ce.riber_share > ce["share_hi_PF+HF"] + 1e-9)
    ce["lhv_change_located"] = ce.priority.map({"both sides / direct": "yes", "one side": "partly", "none": "no"})
    # heat-weighted capture by information set (own checks per operator, then shared)
    own = g.set_index(["scheme", "group"]).flag_own
    pf_f = ce.PF.map(lambda x: own[("PF", x)]); hf_f = ce.HF.map(lambda x: own[("HF", x)])
    sets = {"PF only": pf_f, "HF only": hf_f, "PF or HF": pf_f | hf_f,
            "PF x HF (both sides / direct)": ce.priority == "both sides / direct",
            "PF x HF + share change caught": (ce.priority == "both sides / direct") | ce.share_change_caught}
    tot = {k: ce[k].abs().sum() for k in ("delta_heat", "delta_composition", "delta_lhv")}
    capture = pd.DataFrame([dict(information=k, cells=int(m.sum()), true_share_covered=float(ce.true_share[m].sum()),
                                 abs_delta_heat=float(ce.delta_heat[m].abs().sum() / tot["delta_heat"]),
                                 abs_delta_composition=float(ce.delta_composition[m].abs().sum() / tot["delta_composition"]),
                                 abs_delta_lhv=float(ce.delta_lhv[m].abs().sum() / tot["delta_lhv"]))
                            for k, m in sets.items()])
    return ge, ce.reset_index(), capture, {k: float(v) for k, v in tot.items()}


def property_assignment(u):
    """Which unit LHVs in the changed state rest on an assignment of a Gotze class mean."""
    a = u[["members", "name", "PF", "HF", "block", "type", "G", "h", "h_star", "h_star_basis"]].copy()
    hf_span = u.groupby("block").HF.nunique()
    a["block_spans_HF_groups"] = a.block.map(hf_span) > 1
    return a.reset_index()


# ---------------------------------------------------------------- 5. run
def run(root=ROOT, make_figs=True):
    out = root / "results"; out.mkdir(exist_ok=True)
    u, sens = load(root)
    u = groupings(u)
    obs = observe(u)
    g = diagnose(u, obs)
    cells, red = cells_diagnosis(u, obs, g)
    assert abs(cells.riber_share.sum() - 1) < 1e-12
    ge, ce, capture, tot = evaluate(u, obs, g, cells)
    pa = property_assignment(u)
    summary = dict(
        settings=dict(SETTINGS, note="simulation assumptions, not measured values"),
        scope=dict(units=len(u), riber_classes=31, cells=len(cells),
                   combined_unit=sens, n_to_1_blocks_spanning_HF=sorted(pa[pa.type.eq("n:1") & pa.block_spans_HF_groups].block.unique())),
        diagnosis=dict(status_definitions=STATUS,
                       groups={k: g.group[g.status == k].tolist() for k in STATUS},
                       priority_cells=cells.cell[cells.priority == "both sides / direct"].tolist(),
                       cells_identified_from_margins=cells.cell[np.isfinite(cells.lhv_hi_margins)].tolist(),
                       range_reduction={k: (round(v, 4) if isinstance(v, float) else v) for k, v in red.items()}),
        evaluation_against_truth=dict(
            H_initial=round(float((u.p * u.h).sum()), 4), H_changed=round(float((u.q * u.h_star).sum()), 4),
            groups_truly_changed=ge.group[ge.truly_changed].tolist(),
            status_vs_truth={k: dict(groups=int((ge.status == k).sum()), truly_changed=int((ge.truly_changed & (ge.status == k)).sum()))
                             for k in STATUS},
            sum_abs={k: round(v, 3) for k, v in tot.items()}, net_delta_heat=round(float(ce.delta_heat.sum()), 3),
            obvious_share_cells=ce.cell[ce.obvious_share].tolist(),
            obvious_share_caught=ce.cell[ce.obvious_share & ce.share_change_caught].tolist(),
            obvious_lhv_cells={r.cell: r.lhv_change_located for r in ce[ce.obvious_lhv].itertuples()},
            heat_weighted_capture=capture.round(3).to_dict("records")))
    u.drop(columns=["ed_dry"]).round(5).to_csv(out / "S6_units.csv", encoding="utf-8-sig")
    g.round(4).to_csv(out / "S7_group_diagnosis.csv", index=False, encoding="utf-8-sig")
    cells.round(5).to_csv(out / "S8_cell_diagnosis.csv", index=False, encoding="utf-8-sig")
    ge.round(4).to_csv(out / "S9_truth_groups.csv", index=False, encoding="utf-8-sig")
    ce.round(5).to_csv(out / "S10_truth_cells.csv", index=False, encoding="utf-8-sig")
    capture.round(4).to_csv(out / "S11_truth_heat_weighted_capture.csv", index=False, encoding="utf-8-sig")
    pa.round(4).to_csv(out / "S12_property_assignment.csv", index=False, encoding="utf-8-sig")
    (out / "summary33.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if make_figs:
        figures(u, g, cells, ce, out)
    return dict(u=u, obs=obs, g=g, cells=cells, ge=ge, ce=ce, capture=capture, summary=summary)


# ---------------------------------------------------------------- 6. figures
STC = {"not_explained": "#c0392b", "follow_up": "#e67e22", "explainable": "#7f8c8d"}
LAB = {"not_explained": "cannot explain (re-measure)", "follow_up": "follow up", "explainable": "explainable"}


def _grid(ax, u, g, rows, cols, cell_fn):
    from matplotlib.patches import Rectangle
    Q = g.set_index(["scheme", "group"]).Q_obs
    hr = {h: f"{u.h[u.HF == h].min():.0f}–{u.h[u.HF == h].max():.0f}" for h in cols}
    for i, r in enumerate(rows):
        for j, h in enumerate(cols):
            x0, y0 = j, len(rows) - 1 - i
            cell_fn(ax, f"{r}|{h}", x0, y0)
    ax.set_xlim(0, len(cols)); ax.set_ylim(0, len(rows)); ax.set_aspect("equal")
    ax.set_xticks(np.arange(len(cols)) + .5); ax.set_yticks(np.arange(len(rows)) + .5)
    ax.set_xticklabels([f"{h}\n{hr[h]}\nQ {Q[('HF', h)]:.2f}" for h in cols], fontsize=6.5)
    ax.set_yticklabels([f"{r}  Q {Q[('PF', r)]:.2f}" for r in rows][::-1], fontsize=6.8)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_ylabel("PF (physical groups)", fontsize=7.5); ax.set_xlabel("HF (LHV groups, MJ/kg dry)", fontsize=7.5)


def figures(u, g, cells, ce, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 7.5})
    rows = u.groupby("PF").apply(lambda x: (x.p * x.h).sum() / x.p.sum()).sort_values().index.tolist()
    cols = sorted(u.HF.unique(), key=lambda c: int(c[2:]))
    st = g.set_index(["scheme", "group"]).status
    c = cells.set_index("cell"); e = ce.set_index("cell")
    empty = lambda ax, x0, y0: ax.add_patch(Rectangle((x0, y0), 1, 1, facecolor="#f4f4f4", edgecolor="white", hatch="///", lw=0))

    def color_margins(ax):
        for t, r in zip(ax.get_yticklabels(), rows[::-1]):
            t.set_color(STC[st[("PF", r)]]); t.set_fontweight("bold")
        for t, h in zip(ax.get_xticklabels(), cols):
            t.set_color(STC[st[("HF", h)]]); t.set_fontweight("bold")

    # ---- Fig. 7: diagnosis from observations only
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(wspace=0.40))

    def a_cell(ax, k, x0, y0):
        if k not in c.index:
            return empty(ax, x0, y0)
        r = c.loc[k]; red = 1 - r["W_share_PF+HF"] / r["W_share_PF"]
        ax.add_patch(Rectangle((x0, y0), 1, 1, facecolor=plt.cm.Blues(0.06 + 0.55 * red), edgecolor="#666", lw=.5))
        ax.text(x0 + .5, y0 + .5, f"n = {r.n_units}\nW {r.W_share_PF:.3f} → {r['W_share_PF+HF']:.3f}\n"
                f"[{r['share_lo_PF+HF']:.3f}, {r['share_hi_PF+HF']:.3f}]", ha="center", va="center", fontsize=6.2)

    def b_cell(ax, k, x0, y0):
        if k not in c.index:
            return empty(ax, x0, y0)
        r = c.loc[k]
        fc = {"both sides / direct": "#e6b0aa", "one side": "#f8f1e5", "none": "white"}[r.priority]
        ax.add_patch(Rectangle((x0, y0), 1, 1, facecolor=fc, edgecolor="#666", lw=.5))
        rng = (f"\nfrom margins\n[{r.lhv_lo_margins:.1f}, {r.lhv_hi_margins:.1f}]"
               if np.isfinite(r.lhv_hi_margins) and r.lhv_hi_margins < 60 else "")
        ax.text(x0 + .5, y0 + .5, f"historical {r.riber_lhv:.1f}{rng}", ha="center", va="center", fontsize=6.2,
                fontweight="bold" if r.historical_lhv_outside_margin_range else "normal")

    _grid(axs[0], u, g, rows, cols, lambda ax, k, x0, y0: a_cell(ax, k, x0, y0))
    _grid(axs[1], u, g, rows, cols, lambda ax, k, x0, y0: b_cell(ax, k, x0, y0))
    color_margins(axs[1])
    axs[0].set_title("(a) Composition sharing: width W of feasible cell share,\nPF only → PF + HF  [range after sharing]",
                     fontsize=7.8, loc="left", y=1.2)
    axs[1].set_title("(b) Group LHV: margin colour = group status; cell = historical LHV\n(MJ/kg dry) and range implied by the margins where identifiable",
                     fontsize=7.8, loc="left", y=1.2)
    hd = [Line2D([], [], color=v, marker="s", ls="", ms=7, label=LAB[k]) for k, v in STC.items()]
    hd += [Rectangle((0, 0), 1, 1, facecolor="#e6b0aa", edgecolor="#666", lw=.5, label="priority: row and column flagged, or direct"),
           Rectangle((0, 0), 1, 1, facecolor="#f8f1e5", edgecolor="#666", lw=.5, label="one side flagged")]
    axs[1].legend(handles=hd, fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.text(0.01, 1.13, "Fig. 7  Diagnosis from shared PF and HF observations (observations only)", fontsize=9)
    fig.savefig(out / "fig7_matrix_diagnosis.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    # ---- Fig. 8: evaluation against the known truth of the simulation
    mark = {"yes": ("✓", "#1e8449"), "partly": ("△", "#b9770e"), "no": ("✗", "#c0392b")}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(wspace=0.40))

    def t_cell(ax, k, x0, y0, which):
        if k not in e.index:
            return empty(ax, x0, y0)
        r = e.loc[k]
        if which == "share":
            txt = f"Riber {r.riber_share:.3f}\ntrue {r.true_share:.3f}\n[{r['share_lo_PF+HF']:.3f}, {r['share_hi_PF+HF']:.3f}]"
            obvious, caught = r.obvious_share, ("yes" if r.share_change_caught else "no")
        else:
            txt = (f"Riber {r.riber_lhv:.1f}\ntrue {r.true_lhv:.1f}\nΔ {r.delta_heat:+.2f}\n"
                   f"(comp {r.delta_composition:+.2f}\n LHV {r.delta_lhv:+.2f})")
            obvious, caught = r.obvious_lhv, r.lhv_change_located
        ax.add_patch(Rectangle((x0, y0), 1, 1, facecolor="white", edgecolor="#666", lw=.5))
        if obvious:
            ax.add_patch(Rectangle((x0 + .03, y0 + .03), .94, .94, fill=False, edgecolor="#222", lw=2.2))
            sym, col = mark[caught]
            ax.text(x0 + .9, y0 + .86, sym, ha="center", va="center", fontsize=10, color=col,
                    family="DejaVu Sans", fontweight="bold")
        ax.text(x0 + .47, y0 + .45, txt, ha="center", va="center", fontsize=5.6, linespacing=1.05)

    _grid(axs[0], u, g, rows, cols, lambda ax, k, x0, y0: t_cell(ax, k, x0, y0, "share"))
    _grid(axs[1], u, g, rows, cols, lambda ax, k, x0, y0: t_cell(ax, k, x0, y0, "lhv"))
    color_margins(axs[1])
    s = SETTINGS
    axs[0].set_title(f"(a) Cell dry share: Riber / true / range after sharing\nframe = |change| ≥ {s['gap_share']:.2f};"
                     " ✓ = Riber value outside the shared range", fontsize=7.8, loc="left", y=1.2)
    axs[1].set_title(f"(b) Cell LHV and heat-weighted change Δ = qh* − ph = composition + LHV part\n"
                     f"frame = |LHV change| ≥ {s['gap_lhv']:g} MJ/kg dry; ✓ priority cell, △ one side, ✗ none",
                     fontsize=7.8, loc="left", y=1.2)
    fig.text(0.01, 1.13, "Fig. 8  Evaluation against the known truth of the simulation", fontsize=9)
    fig.savefig(out / "fig8_matrix_truth.png", dpi=300, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    res = run()
    print(json.dumps(res["summary"], indent=1, ensure_ascii=False))
