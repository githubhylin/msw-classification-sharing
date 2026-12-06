"""Step 4: cell share bounds (PF alone, HF alone, shared) and Charnes-Cooper cell LHV bounds at the main
record numbers, main and control scenarios (Fig. 4a,b; strong share and LHV signals; Table S8 last column)."""
import sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import core
from s2_mc import SEED

DESIGNS = [12, 36, 60, 120, 240]


def init():
    global SET, HR
    SET = core.setup()
    u, _, _, cells = SET
    HR = {c: (u.h[u.cell == c].min(), u.h[u.cell == c].max()) for c in cells}


def replicate(args):
    k, seed, alpha0 = args
    u, A, sG, cells = SET
    rng = np.random.default_rng(seed)
    data = {sc: core.draw(rng, u, alpha0, A.shape[1]) for sc in ("PF", "HF")}
    out = []
    for scen, hc in (("main", "h_star"), ("control", "h")):
        h_true = u[hc].values
        for n in DESIGNS:
            obs = pd.DataFrame(core.observe(u, "PF", *data["PF"], A, sG, h_true, n, n // 3) +
                               core.observe(u, "HF", *data["HF"], A, sG, h_true, n, n // 3))
            st, _ = core.diagnose(u, obs) if False else (None, None)
            b = {s: core.share_bounds(cells, obs, sch) for s, sch in (("PF", ["PF"]), ("HF", ["HF"]), ("shared", ["PF", "HF"]))}
            if np.isnan(b["shared"][0]).all():            # incompatible compositions: no shared bounds
                continue
            lo, hi, sl, sh = core.cell_lhv_bounds(cells, obs)
            for i, c in enumerate(cells):
                hmin, hmax = HR[c]
                strong = bool(np.isfinite(lo[i]) and np.isfinite(hi[i]) and sl[i] == core.OK and sh[i] == core.OK
                              and (lo[i] > hmax or hi[i] < hmin))
                out.append(dict(rep=k, scenario=scen, n=n, cell=c,
                                **{f"{s}_{e}": b[s][j][i] for s in b for j, e in enumerate(("lo", "hi"))},
                                lhv_lo=lo[i], lhv_hi=hi[i], lhv_status_lo=sl[i], lhv_status_hi=sh[i], strong_lhv=strong))
    return out


if __name__ == "__main__":
    n_rep = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    seeds = np.random.SeedSequence(SEED).spawn(n_rep); t0 = time.time()
    with Pool(2, initializer=init) as pool:
        res = pool.map(replicate, [(k, s, 100.0) for k, s in enumerate(seeds)], chunksize=10)
    D = pd.DataFrame([r for x in res for r in x])
    D.to_csv(core.ROOT / "results" / "mc" / "cell_bounds_a100.csv.gz", index=False)
    print(f"{n_rep} replicates, {time.time() - t0:.0f} s")
    print(D.groupby(["scenario", "n", "cell"]).strong_lhv.mean().unstack([0, 1]).round(3).to_string())
