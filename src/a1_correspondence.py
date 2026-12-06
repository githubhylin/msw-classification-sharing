"""Section 3.1: Riber (R, 48 classes) <-> Gotze (G, 52 classes) alignment
using Edjabou et al. (2021) Tables 2, 7, 8 and SI Table 1 (RHW wet weight, Rodovre).

Inputs  (data/):  riber48.csv, gotze52.csv, mapping.csv
Outputs: python rcr31.py         -> results/      S1, S2, summary.json, fig1   (Section 2.2/3.1)
         python rcr31.py --full  -> results_full/ + exploratory supplement: S3 subset search,
                                   stream-column cross-check, fig2 decoy scan (not core results)

Model. Both tables are the same physical sample sorted under two schemes, so for any
correct block (R set S <-> G set T):   sum_R(S) = p * sum_G(T)   with ONE common p.
Each reported value is rounded to 4 dp (+-q, q = 0.00005), so a block of m R-classes and
n G-classes admits ratios in
      [ (a - q m)/(b + q n) ,  (a + q m)/(b - q n) ]          a = sum_R, b = sum_G.
A block is CONSISTENT if that interval overlaps the common interval [p_lo, p_hi].
"""
from pathlib import Path
import itertools, json
import numpy as np
import pandas as pd

Q = 0.00005                     # half of the last reported digit (4 dp)
MIN_SEARCH = 0.01               # classes < 0.01 % (> 0.5 % rounding error) are mapped by name only
COMBUSTIBLE = {"Food", "Plastic", "Garden", "Paper", "Misc_comb"}   # Table 2 groups
ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- 1. data
def load(root=ROOT):
    d = root / "data"
    R = pd.read_csv(d / "riber48.csv", dtype={"no": str}).assign(scheme="R")
    G = pd.read_csv(d / "gotze52.csv", dtype={"no": str}).assign(scheme="G")
    cls = pd.concat([R, G]).set_index("id")
    mp = pd.read_csv(d / "mapping.csv").fillna("")
    assert len(R) == 48 and len(G) == 52 and cls.index.is_unique
    assert abs(R.rhw_pct.sum() - 100) < 1e-9 and abs(G.rhw_pct.sum() - 99.9998) < 1e-9
    for col in ("R", "G"):   # every id in mapping must exist on the right side
        ids = {i for s in mp[col] for i in s.split(";")}
        assert ids <= set(cls.index[cls.scheme == col]), ids - set(cls.index)
    return cls, mp


def informative(lo, hi, a, b, rel=0.02):
    """A ratio test is informative only if 4-dp rounding leaves < 2 % ratio uncertainty."""
    return bool(b > 0 and np.isfinite(hi) and (hi - lo) / (a / b) < rel) if a > 0 else False


def ids(s):
    return s.split(";") if s else []


# ---------------------------------------------------------------- 2. common scale p
def ratio_interval(a, m, b, n, q=Q):
    """Range of R/G ratios compatible with rounding of m R-values and n G-values."""
    lo = (a - q * m) / (b + q * n)
    hi = np.where(b - q * n > 0, (a + q * m) / np.maximum(b - q * n, 1e-300), np.inf)
    return lo, hi


def common_scale(cls, mp, col="rhw_pct", robust=False):
    """p = sum(R)/sum(G) over anchors; [p_lo, p_hi] = intersection of anchor intervals.
    robust=True (stream-column cross-check only): use anchors with >= 0.05 % on both sides and
    drop the anchor farthest from the median ratio until the intervals intersect."""
    an = mp[mp.role == "anchor"]
    a = np.array([cls[col][ids(r)].sum() for r in an.R])
    b = np.array([cls[col][ids(g)].sum() for g in an.G])
    keep = np.ones(len(a), bool) if not robust else (a >= 0.05) & (b >= 0.05)
    dropped = []
    while True:
        lo, hi = ratio_interval(a[keep], 1, b[keep], 1)
        if lo.max() <= hi.min() or not robust:
            break
        r = a / np.where(b > 0, b, np.nan); med = np.median(r[keep])
        k = np.nanargmax(np.where(keep, abs(r - med), -1)); keep[k] = False
        dropped.append(an.key.iloc[k])
    p, p_lo, p_hi = a[keep].sum() / b[keep].sum(), lo.max(), hi.min()
    assert p_lo <= p <= p_hi, f"{col}: anchors are not mutually consistent at 4-dp rounding"
    return p, p_lo, p_hi, dropped


# ---------------------------------------------------------------- 3. audit of candidates
def block_type(m, n):
    return "1:1" if m == n == 1 else "1:n" if m == 1 else "n:1" if n == 1 else "n:n"


def stream_check(cls, S, T, scale):
    """Holdout test in an independent stream column (food or plastic bin of Table 7/8)."""
    col, p, p_lo, p_hi = scale
    a, b = cls[col][S].sum(), cls[col][T].sum()
    lo, hi = ratio_interval(a, len(S), b, len(T))
    if not informative(lo, hi, a, b) and not (a > 0.05) ^ (b > 0.05):
        return "n/a"            # values too small to test (a one-sided zero still counts as fail)
    return "pass" if (lo <= p_hi and hi >= p_lo) else "fail"


def audit(cls, mp, p, p_lo, p_hi, streams=()):
    w, name = cls.rhw_pct, cls.name
    rows = []
    for r in mp.itertuples():
        S, T = ids(r.R), ids(r.G)
        a, b = w[S].sum(), w[T].sum()
        lo, hi = ratio_interval(a, len(S), b, len(T))
        rows.append(dict(
            key=r.key, role=r.role, source=r.source, type=block_type(len(S), len(T)),
            R=r.R, G=r.G,
            R_names="; ".join(name[S]), G_names="; ".join(name[T]),
            R_sum=round(a, 4), G_sum=round(b, 4),
            ratio=a / b if b > 0 else np.nan, ratio_lo=lo, ratio_hi=hi,
            resid_pp=a - p * b, tol_pp=Q * (len(S) + p * len(T)),
            consistent=bool(lo <= p_hi and hi >= p_lo),
            testable=informative(lo, hi, a, b) or (a > 0.05) ^ (b > 0.05),
            combustible=cls.group[S].isin(COMBUSTIBLE).all(),
            **{f"{sc[0].split('_')[0]}_check": stream_check(cls, S, T, sc) for sc in streams},
            note=r.note))
    s1 = pd.DataFrame(rows)
    sel = s1[s1.role != "alt"]
    bad = sel[~sel.consistent].key.tolist()
    assert not bad, f"selected blocks fail common scale: {bad}"
    for side in ("R", "G"):                       # no class used twice
        used = [i for s in sel[side] for i in ids(s)]
        assert len(used) == len(set(used)), f"class reused on {side} side"
    # classes left out of every selected block -> explicit 'unmatched' rows
    used = {i for side in ("R", "G") for s in sel[side] for i in ids(s)}
    left = cls[~cls.index.isin(used)]
    for i, c in left.iterrows():
        s1.loc[len(s1)] = dict(key="unmatched", role="unmatched", source="", type=f"{c.scheme} only",
                               R=i if c.scheme == "R" else "", G=i if c.scheme == "G" else "",
                               R_names=c["name"] if c.scheme == "R" else "",
                               G_names=c["name"] if c.scheme == "G" else "",
                               R_sum=c.rhw_pct if c.scheme == "R" else np.nan,
                               G_sum=c.rhw_pct if c.scheme == "G" else np.nan,
                               combustible=c.group in COMBUSTIBLE, note=c.group)
    for c in ("consistent", "testable", "combustible"):
        s1[c] = s1[c].astype("boolean")
    def status(r):
        if r.role == "anchor":
            return "anchor: 1:1 by identical name"
        if r.role == "unmatched":
            return "pending: no consistent counterpart"
        if r.role == "selected":
            if r.type == "n:n":
                return "adopted as whole block only; internal assignment unresolved"
            return ("adopted correction: text-based, numerically consistent, not verified against records"
                    if r.source == "ALT" else "adopted: documented relation, numerically consistent")
        if r.source == "SRCH":
            return "supplementary numeric candidate; not adopted"
        return "consistent alternative; not adopted" if bool(r.consistent) else "not consistent with common scale"
    s1["status"] = [status(r) for r in s1.itertuples()]
    order = {"anchor": 0, "selected": 1, "alt": 2, "unmatched": 3}
    return s1.sort_values("role", key=lambda x: x.map(order), kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- 4. exhaustive search
def subset_table(values):
    """All non-empty subsets of a pool as (bitmask, sum, size)."""
    k = len(values)
    masks = np.arange(1, 2 ** k, dtype=np.int64)
    bits = (masks[:, None] >> np.arange(k)) & 1
    return masks, bits @ np.asarray(values), bits.sum(1)


def pair_intervals(rv, gv):
    """Ratio interval and size (|S|+|T|) of every (R-subset, G-subset) pair in a window."""
    mr, ar, nr = subset_table(rv)
    mg, ag, ng = subset_table(gv)
    lo, hi = ratio_interval(ar[:, None], nr[:, None], ag[None, :], ng[None, :])
    return mr, mg, lo, hi, nr[:, None] + ng[None, :]


def chance_hits(lo, hi, grid, width):
    """Number of pairs that would match if the true scale were p' (vectorised over p')."""
    lo, hi = np.sort(lo), np.sort(hi)
    return np.searchsorted(lo, grid + width / 2, "right") - np.searchsorted(hi, grid - width / 2, "left")


def search_window(cls, rid, gid, p, p_lo, p_hi, decoys):
    """All (S,T) in the window consistent with the common scale. Keep MINIMAL blocks (no
    smaller consistent block inside). For each, E = mean number of pairs of the same or
    smaller size that match at decoy scales p' -> expected coincidences."""
    rid = [i for i in rid if cls.rhw_pct[i] >= MIN_SEARCH]   # near-zero rows match anything
    gid = [i for i in gid if cls.rhw_pct[i] >= MIN_SEARCH]
    if not rid or not gid:
        return [], None
    mr, mg, lo, hi, size = pair_intervals(cls.rhw_pct[rid].values, cls.rhw_pct[gid].values)
    i, j = np.nonzero((lo <= p_hi) & (hi >= p_lo))
    hits = list(zip(mr[i], mg[j], size[i, j]))
    minimal = [h for h in hits if not any(o[:2] != h[:2] and (o[0] & h[0]) == o[0]
                                          and (o[1] & h[1]) == o[1] for o in hits)]
    width = p_hi - p_lo
    E = {k: chance_hits(lo[size <= k], hi[size <= k], decoys, width).mean() for k in {h[2] for h in minimal}}
    dec = lambda m, pool: ";".join(pool[k] for k in range(len(pool)) if m >> k & 1)
    return [(dec(a, rid), dec(b, gid), E[k]) for a, b, k in minimal], (lo.ravel(), hi.ravel())


def search(cls, s1, p, p_lo, p_hi):
    """Windows = Table 2 groups, plus one cross-group window of the unmatched classes."""
    groups = ["Food", "Plastic", "Garden", "Paper", "Misc_comb", "Glass", "Metal", "Inert"]
    wins = {g: (cls.index[(cls.scheme == "R") & (cls.group == g)].tolist(),
                cls.index[(cls.scheme == "G") & (cls.group == g)].tolist()) for g in groups}
    um = s1[s1.role == "unmatched"]
    wins["Unmatched"] = ([i for i in um.R if i], [i for i in um.G if i])
    pos = lambda s: frozenset(i for i in ids(s) if cls.rhw_pct[i] >= MIN_SEARCH)
    known = {(pos(r.R), pos(r.G)): (r.key, r.role) for r in s1[s1.role != "unmatched"].itertuples()}
    delta = np.arange(0.01, 0.1001, 0.005)
    decoys = p * (1 + np.r_[-delta, delta])            # 38 trial scales 1-10 % away from p
    rows, ivs = [], {}
    for wname, (rid, gid) in wins.items():
        blocks, iv = search_window(cls, rid, gid, p, p_lo, p_hi, decoys)
        if iv is None:
            continue
        ivs[wname] = iv
        for R, G, E in blocks:
            a, b = cls.rhw_pct[ids(R)].sum(), cls.rhw_pct[ids(G)].sum()
            key, role = known.get((pos(R), pos(G)), ("", ""))
            rows.append(dict(window=wname, R=R, G=G, R_names="; ".join(cls.name[ids(R)]),
                             G_names="; ".join(cls.name[ids(G)]), R_sum=round(a, 4), G_sum=round(b, 4),
                             ratio=a / b, resid_pp=a - p * b, mapping_key=key, mapping_role=role,
                             E_chance=round(float(E), 3)))
    s3 = pd.DataFrame(rows)
    s3["evidence"] = np.select([s3.E_chance < 0.05, s3.E_chance < 1], ["strong", "moderate"], "weak")
    # ambiguous = a class shared by >1 non-weak minimal block in the same window
    s3["ambiguous"] = False
    for w_, g in s3[s3.evidence != "weak"].groupby("window"):
        cnt = pd.Series([i for s in pd.concat([g.R, g.G]) for i in ids(s)]).value_counts()
        s3.loc[g.index, "ambiguous"] = [any(cnt[i] > 1 for i in ids(r.R) + ids(r.G)) for r in g.itertuples()]
    s3 = s3.sort_values(["window", "E_chance"], kind="stable").reset_index(drop=True)
    return s3, ivs


# ---------------------------------------------------------------- 5. common units
def common_units(cls, s1, p):
    """Expand combustible blocks along the finer side, using only reported proportions:
    1:n -> G classes (x p), n:1 -> R classes. An n:n block stays ONE combined unit: its
    internal R x G split is not reported and is not estimated."""
    w, nm = cls.rhw_pct, cls.name
    units = []
    blk = s1[s1.role.isin(["anchor", "selected"]) & s1.combustible]
    for b in blk.itertuples():
        S, T = ids(b.R), ids(b.G)
        if b.type == "n:n":
            units.append((b.key, b.type, b.R, b.G, "combined: " + " + ".join(nm[S]), w[S].sum(), False))
        elif b.type == "1:n":
            units += [(b.key, b.type, b.R, g, nm[g], p * w[g], True) for g in T]
        else:   # 1:1 and n:1 -> R side is the finer (or equal) side
            units += [(b.key, b.type, r_, b.G, nm[r_], w[r_], True) for r_ in S]
    s2 = pd.DataFrame(units, columns=["block", "type", "R", "G", "unit", "rhw_pct_Rbasis", "separable"])
    s2.insert(0, "unit_id", [f"U{k + 1:02d}" for k in range(len(s2))])
    return s2


def nn_assignments(cls, s1, p_lo, p_hi):
    """0/1 test of an n:n block: every way of assigning each G class WHOLE to one R class
    (|R|^|G| options; 2^5 = 32 for non-packaging plastic). An assignment is consistent only if
    every resulting R <-> G sub-block meets the common scale."""
    rows = []
    for b in s1[(s1.type == "n:n") & s1.role.isin(["anchor", "selected"])].itertuples():
        S, T = ids(b.R), ids(b.G)
        for k, combo in enumerate(itertools.product(range(len(S)), repeat=len(T))):
            row = dict(block=b.key, assignment=k + 1)
            ok = True
            for i, r_ in enumerate(S):
                Ti = [t for t, c in zip(T, combo) if c == i]
                a, g = cls.rhw_pct[r_], cls.rhw_pct[Ti].sum()
                lo, hi = ratio_interval(a, 1, g, len(Ti)) if Ti else (np.inf, np.inf)
                cons = bool(Ti) and bool(lo <= p_hi and hi >= p_lo)
                ok &= cons
                row.update({f"G_to_{r_}": ";".join(Ti), f"R_{r_}": a, f"G_sum_{r_}": round(g, 4),
                            f"ratio_{r_}": a / g if g > 0 else np.nan, f"consistent_{r_}": cons})
            row["all_consistent"] = ok
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 6. figures
def figures(s1, ivs, p, p_lo, p_hi, out, full=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
    C = dict(anchor="#1f4e79", selected="#2e86c1", alt="#9a9a9a", fail="#c0392b", band="#f5b041")
    t = s1[s1.role.isin(["anchor", "selected", "alt"]) & s1.testable.fillna(False)].copy()
    t = t.sort_values(["consistent", "role", "ratio"], ascending=[False, True, True]).reset_index(drop=True)
    y = np.arange(len(t))[::-1]
    ok = t.consistent.to_numpy(bool)
    col = t.role.map(C).to_numpy()
    fig, axs = plt.subplots(1, 3 if full else 2, figsize=(7.4 if full else 6.8, 0.16 * len(t) + 1.1),
                            sharey=True, gridspec_kw=dict(width_ratios=[1.7, 1, .32][:3 if full else 2], wspace=0.06))
    ax1, ax2 = axs[:2]; ax3 = axs[2] if full else None
    for ax in (ax1, ax2):
        ax.axvspan(p_lo, p_hi, color=C["band"], alpha=.7, lw=0); ax.axvline(p, color="#d35400", lw=.7)
    rr, lo, hi = t.ratio.to_numpy(), t.ratio_lo.to_numpy(), np.minimum(t.ratio_hi.to_numpy(), 1e3)
    for k in np.nonzero(ok)[0]:
        ax1.plot([lo[k], hi[k]], [y[k]] * 2, color=col[k], lw=1.1)
        ax1.plot(rr[k], y[k], "o", ms=2.6, color=col[k])
    ax1.set_xlim(p * 0.9965, p * 1.0035)
    ax1.set_xlabel("P = ΣR/ΣG with 4-dp rounding interval (zoom)")
    ax1.set_yticks(y, [f"{k}  [{ty}]" for k, ty in zip(t.key, t.type)])
    rplot = np.clip(np.nan_to_num(rr, nan=40), 0.05, 40)
    ax2.scatter(rplot, y, c=np.where(ok, col, C["fail"]), s=8, zorder=3)
    ax2.set_xscale("log"); ax2.set_xlim(0.05, 60); ax2.set_xlabel("P, all tested (log)")
    for k in np.nonzero(~ok)[0]:
        ax2.annotate("G=0" if np.isnan(rr[k]) else f"{rr[k]:.3g}", (rplot[k], y[k]), xytext=(3, -2.5),
                     textcoords="offset points", fontsize=5.5, color=C["fail"])
    if full:
        sym = {"pass": ("o", "#27ae60"), "fail": ("x", C["fail"]), "n/a": (".", "#cccccc")}
        for x, c in enumerate(["food_check", "plastic_check"]):
            for v, (m, cc) in sym.items():
                sel = t[c].to_numpy() == v
                ax3.scatter(np.full(sel.sum(), x), y[sel], marker=m, color=cc, s=10, lw=.9)
        ax3.set_xlim(-.6, 1.6); ax3.set_xticks([0, 1], ["food", "plastic"], rotation=90)
        ax3.set_xlabel("stream cols\n(suppl.)"); ax3.spines["left"].set_visible(False); ax3.tick_params(left=False)
    sep = y[ok].min() - .5
    for ax in axs:
        ax.axhline(sep, color="k", lw=.4)
    h = [plt.Line2D([], [], color=C[k], marker="o", ls="", ms=3, label=k) for k in ("anchor", "selected", "alt")]
    h.append(plt.Line2D([], [], color=C["fail"], marker="o", ls="", ms=3, label="inconsistent"))
    ax1.legend(handles=h, loc="lower left", fontsize=6, frameon=False)
    ax1.set_title(f"Fig. S1  Block ratios vs common scale p = {p:.6f}  (band: [{p_lo:.6f}, {p_hi:.6f}])",
                  loc="left", fontsize=8.5, x=-0.55)
    fig.savefig(out / "fig1_ratio.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    if not full:
        return

    # Fig 2: decoy scan. Only near p do the blocks line up; elsewhere = coincidence level.
    grid = np.linspace(0.95, 1.10, 15001)
    width = p_hi - p_lo
    sel = t[t.role != "alt"]
    nsel = [int(((sel.ratio_lo <= g + width / 2) & (sel.ratio_hi >= g - width / 2)).sum()) for g in grid]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 3.8), sharex=True)
    a1.plot(grid, nsel, color=C["anchor"], lw=.7); a1.set_ylim(0, len(sel) + 2)
    a1.set_ylabel(f"selected blocks\nconsistent (of {len(sel)})")
    small = sum(chance_hits(*iv, grid, width) for k, iv in ivs.items() if k not in ("Unmatched", "Paper"))
    paper = chance_hits(*ivs["Paper"], grid, width)
    a2.plot(grid, small, color=C["selected"], lw=.5)
    a2.set_ylabel("subset pairs matching\n(all groups except Paper)"); a2.set_xlabel("trial scale p'")
    a2.text(0.99, 0.95, f"Paper alone: {np.median(paper):.0f} chance matches at any p' (not informative)",
            transform=a2.transAxes, ha="right", va="top", fontsize=6.5, color="#555")
    for a in (a1, a2):
        a.axvline(p, color="#d35400", lw=.6, ls="--")
    fig.suptitle("Fig. 2  Decoy-scale scan: matches concentrate at the common p", x=0.01, ha="left", fontsize=8.5)
    fig.savefig(out / "fig2_scan.png", dpi=300, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- 7. run all
def run(root=ROOT, full=False, make_figs=True):
    """Core (default) = what Section 2.2 needs: p, mapping audit S1, common units S2, Fig. 1.
    full=True adds an exploratory supplement: subset search S3 with decoy counts, stream-column checks
    in the food/plastic stream columns, and the decoy-scale scan (Fig. 2)."""
    out = root / "results" / ("sec31_full" if full else "sec31"); out.mkdir(parents=True, exist_ok=True)
    cls, mp = load(root)
    p, p_lo, p_hi, _ = common_scale(cls, mp)
    streams, dropped = [], {}
    if full:
        for col in ("food_pct", "plastic_pct"):                 # stream-column cross-check (supplement)
            ps, lo_, hi_, dr = common_scale(cls, mp, col, robust=True)
            streams.append((col, ps, lo_, hi_)); dropped[col] = dict(p=round(ps, 6), anchors_dropped=dr)
    s1 = audit(cls, mp, p, p_lo, p_hi, streams)
    if not full:
        s1 = s1[~((s1.role == "alt") & (s1.source == "SRCH"))].reset_index(drop=True)
    s2 = common_units(cls, s1, p)
    s1b = nn_assignments(cls, s1, p_lo, p_hi)
    s3, ivs = search(cls, s1, p, p_lo, p_hi) if full else (None, {})

    sel = s1[s1.role.isin(["anchor", "selected"])]
    comb = sel[sel.combustible]
    cov = {sc: dict(total=round(cls.rhw_pct[cls.scheme == sc].sum(), 4),
                    matched=round(cls.rhw_pct[[i for s in sel[sc] for i in ids(s)]].sum(), 4),
                    combustible=round(cls.rhw_pct[[i for s in comb[sc] for i in ids(s)]].sum(), 4),
                    classes_matched=sum(len(ids(s)) for s in sel[sc]),
                    classes_combustible=sum(len(ids(s)) for s in comb[sc])) for sc in ("R", "G")}
    summary = dict(
        p=round(p, 9), p_interval=[round(p_lo, 9), round(p_hi, 9)],
        anchors=int((s1.role == "anchor").sum()),
        selected_blocks=len(sel), combustible_blocks=len(comb),
        combustible_block_types=comb.type.value_counts().to_dict(),
        common_units=len(s2), common_units_positive=int((s2.rhw_pct_Rbasis > 2 * Q).sum()),
        coverage=cov,
        combustible_gap_pp=round(comb.R_sum.sum() - p * comb.G_sum.sum(), 6),
        alt_rejected=s1[(s1.role == "alt") & s1.consistent.eq(False)].key.tolist(),
        nn_block=dict(assignments_tested=len(s1b), assignments_consistent=int(s1b.all_consistent.sum()),
                      whole_block_consistent=bool(s1.set_index("key").loc["nonpack_plastic", "consistent"]),
                      treatment="kept as one combined unit; no internal split estimated"))
    if full:
        summary.update(stream_column_check_supplement=dropped,
                       alt_consistent_not_used=s1[(s1.role == "alt") & s1.consistent.eq(True)].key.tolist())
        s3.to_csv(out / "S3_subset_search.csv", index=False, encoding="utf-8-sig")
    s1.to_csv(out / "S1_mapping_audit.csv", index=False, encoding="utf-8-sig")
    s2.to_csv(out / "S2_common_units.csv", index=False, encoding="utf-8-sig")
    s1b.to_csv(out / "S1b_nonpack_assignments.csv", index=False, encoding="utf-8-sig")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if make_figs:
        figures(s1, ivs, p, p_lo, p_hi, out, full)
    return dict(cls=cls, s1=s1, s2=s2, s3=s3, summary=summary)


if __name__ == "__main__":
    import sys
    full = "--full" in sys.argv
    res = run(full=full)
    s = res["summary"]
    print(f"p = {s['p']:.6f}  interval {s['p_interval']}  | blocks {s['selected_blocks']} "
          f"(combustible {s['combustible_blocks']})  | units {s['common_units']} ({s['common_units_positive']} > 0)")
    print("coverage:", {k: (v['matched'], v['combustible']) for k, v in s["coverage"].items()})
