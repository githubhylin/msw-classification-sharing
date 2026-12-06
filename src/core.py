"""Core of the repeated-monitoring simulation (Methods 2.4; SI Texts S2.1-S2.3).

Records are pooled by operational grouping (PF or HF). For each grouping and replicate, one 240-month series of
unit compositions is drawn (Dirichlet(alpha0 q)); group LHV is recorded quarterly on the first month's sample,
with analytical error propagated from the original Gotze classes. Accumulated records give 95% t intervals of
group shares and group LHV; the diagnosis uses observations and historical data only.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
MONTHS = 240
CONF = 0.95
Q_FLOOR = 1e-4
OK, INFEASIBLE, UNBOUNDED, FAILED = "ok", "infeasible", "unbounded", "failed"


# ------------------------------------------------------------------ setting
def setup(root=ROOT):
    u = pd.read_csv(root / "results" / "units30.csv", index_col=0)
    W = pd.read_csv(root / "results" / "units30_gotze_weights.csv")
    gl = sorted(W.gotze_class.unique(), key=lambda x: int(x[1:]))
    A = np.zeros((len(u), len(gl)))
    for r in W.itertuples():
        A[u.index.get_loc(r.unit), gl.index(r.gotze_class)] = r.weight
    sG = W.drop_duplicates("gotze_class").set_index("gotze_class").lhv_dry_sd[gl].values
    assert np.allclose(A @ W.drop_duplicates("gotze_class").set_index("gotze_class").lhv_dry_mean[gl].values, u.h_star.values)
    cells = sorted(u.cell.unique())
    return u, A, sG, cells


def truth(u):
    """Post hoc truth frame per cell for the main (h_star) and control (h) scenarios."""
    out = {}
    H = (u.p * u.h).sum()
    for scen, hc in (("main", "h_star"), ("control", "h")):
        g = u.assign(ph=u.p * u.h, qt=u.q * u[hc]).groupby("cell")[["p", "q", "ph", "qt"]].sum()
        t = pd.DataFrame(index=g.index)
        t["true_share"], t["hist_share"] = g.q, g.p
        t["delta_heat"] = g.qt - g.ph
        t["dHC"] = t.delta_heat / H
        t["A"] = t.dHC.abs() > 0.05
        out[scen] = t
    return out


# ------------------------------------------------------------------ sampling
def draw(rng, u, alpha0, n_err):
    X = rng.dirichlet(alpha0 * u.q.values, size=MONTHS)
    E = rng.normal(0.0, 1.0, size=(MONTHS // 3, n_err))
    return X, E


def observe(u, scheme, X, E, A, sG, h_true, nm, nq):
    t = lambda n: stats.t.ppf(0.5 + CONF / 2, n - 1)
    Xm, Xq = X[:nm], X[0:3 * nq:3]
    eu = (E[:nq] * sG) @ A.T
    rows = []
    for g, idx in u.groupby(scheme, sort=False).indices.items():
        Qm = Xm[:, idx].sum(1)
        w = Xq[:, idx]
        Hq = (w * (h_true[idx] + eu[:, idx])).sum(1) / w.sum(1)
        Q, H = Qm.mean(), Hq.mean()
        tq, th = t(nm) * Qm.std(ddof=1) / np.sqrt(nm), t(nq) * Hq.std(ddof=1) / np.sqrt(nq)
        x = u.iloc[idx]
        rows.append(dict(scheme=scheme, group=g, Q=Q, Q_lo=max(Q - tq, Q_FLOOR), Q_hi=Q + tq,
                         H=H, H_lo=H - th, H_hi=H + th, hbar=(x.p * x.h).sum() / x.p.sum()))
    return rows


# ------------------------------------------------------------------ linear programs
def lp(c, A_ub, b_ub, A_eq, b_eq):
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    st = {0: OK, 2: INFEASIBLE, 3: UNBOUNDED}.get(r.status, FAILED)
    return (r.fun if st == OK else np.nan), st


def share_rows(member, obs):
    A, b = [], []
    for o in obs.itertuples():
        a = member(o).astype(float)
        A += [a, -a]; b += [o.Q_hi, -o.Q_lo]
    return np.array(A), np.array(b)


def diagnose(u, obs):
    """Compatibility, SS (own coefficient outside own interval) and NE (Eq. 8 with historical h infeasible)."""
    n = len(u)
    mem = lambda o: (u[o.scheme] == o.group).values
    A, b = share_rows(mem, obs)
    one = (np.ones((1, n)), [1.0])
    _, comp = lp(np.zeros(n), A, b, *one)
    if comp != OK:
        return comp, None
    rows = []
    for o in obs.itertuples():
        m = mem(o).astype(float)
        hm = m * u.h.values
        Ah = np.vstack([A, o.H_lo * m - hm, hm - o.H_hi * m])
        bh = np.r_[b, 0.0, 0.0]
        _, st = lp(np.zeros(n), Ah, bh, *one)
        rows.append(dict(scheme=o.scheme, group=o.group, SS=bool(o.hbar < o.H_lo or o.hbar > o.H_hi),
                         NE=(st == INFEASIBLE), ne_status=st, H_half=(o.H_hi - o.H_lo) / 2))
    return OK, pd.DataFrame(rows)


def cell_scores(cells, g):
    side = {(r.scheme, r.group): (2 if r.NE else 1 if r.SS else 0) for r in g.itertuples()}
    pf = np.array([side[("PF", c.split("|")[0])] for c in cells])
    hf = np.array([side[("HF", c.split("|")[1])] for c in cells])
    return pf, hf


def share_bounds(cells, obs, schemes):
    """Feasible share of each cell under the share intervals of the given groupings."""
    C = len(cells); key = {c: dict(zip(("PF", "HF"), c.split("|"))) for c in cells}
    o = obs[obs.scheme.isin(schemes)]
    A, b = share_rows(lambda r: np.array([key[c][r.scheme] == r.group for c in cells]), o)
    one = (np.ones((1, C)), [1.0])
    lo, hi = [], []
    for i in range(C):
        e = np.eye(C)[i]
        v1, s1 = lp(e, A, b, *one); v2, s2 = lp(-e, A, b, *one)
        lo.append(v1 if s1 == OK else np.nan); hi.append(-v2 if s2 == OK else np.nan)
    return np.array(lo), np.array(hi)


def cell_lhv_bounds(cells, obs):
    """Charnes-Cooper: for each cell c, min/max y_c/x_c subject to shared share constraints and all group heat
    constraints, with no historical fine LHV. Variables w = (X_1..X_C, Y_1..Y_C, t) >= 0."""
    C = len(cells); key = {c: dict(zip(("PF", "HF"), c.split("|"))) for c in cells}
    rows, rhs = [], []
    for o in obs.itertuples():
        m = np.array([key[c][o.scheme] == o.group for c in cells], float)
        z = np.zeros(C)
        rows += [np.r_[m, z, -o.Q_hi], np.r_[-m, z, o.Q_lo],              # Q_lo t <= sum X <= Q_hi t
                 np.r_[o.H_lo * m, -m, 0.0], np.r_[-o.H_hi * m, m, 0.0]]  # H_lo sum X <= sum Y <= H_hi sum X
        rhs += [0, 0, 0, 0]
    A = np.array(rows); b = np.array(rhs, float)
    lo, hi, st_lo, st_hi = [], [], [], []
    for i in range(C):
        Aeq = np.vstack([np.r_[np.ones(C), np.zeros(C), -1.0],                # sum X = t
                         np.r_[np.eye(C)[i], np.zeros(C), 0.0]])              # X_c = 1
        beq = [0.0, 1.0]
        c = np.r_[np.zeros(C), np.eye(C)[i], 0.0]
        v1, s1 = lp(c, A, b, Aeq, beq); v2, s2 = lp(-c, A, b, Aeq, beq)
        lo.append(v1 if s1 == OK else np.nan); hi.append(-v2 if s2 == OK else np.nan)
        st_lo.append(s1); st_hi.append(s2)
    return np.array(lo), np.array(hi), st_lo, st_hi
