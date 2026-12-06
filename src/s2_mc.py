"""Step 2: Monte Carlo over the 15 record numbers (main and control scenarios), group diagnosis and cell scores.
Output results/mc/groups_<alpha0>.csv.gz (group SS/NE per replicate, scenario, n) and compat_<alpha0>.csv."""
import sys, time, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd
import core

GRID = [12, 18, 24, 30, 36, 48, 60, 72, 84, 96, 108, 120, 150, 180, 240]
SEED = 20261107


def replicate(args):
    k, seed, alpha0, grid, scens = args
    u, A, sG, cells = SET
    rng = np.random.default_rng(seed)
    data = {sc: core.draw(rng, u, alpha0, A.shape[1]) for sc in ("PF", "HF")}
    G, R = [], []
    for scen, hc in (("main", "h_star"), ("control", "h")):
        if scen not in scens: continue
        h_true = u[hc].values
        for n in grid:
            obs = pd.DataFrame(core.observe(u, "PF", *data["PF"], A, sG, h_true, n, n // 3) +
                               core.observe(u, "HF", *data["HF"], A, sG, h_true, n, n // 3))
            st, g = core.diagnose(u, obs)
            R.append(dict(rep=k, scenario=scen, n=n, compat=st))
            if st != core.OK: continue
            for r in g.itertuples():
                G.append(dict(rep=k, scenario=scen, n=n, scheme=r.scheme, group=r.group, SS=r.SS, NE=r.NE,
                              ne_status=r.ne_status, H_half=r.H_half))
    return G, R


def init():
    global SET
    SET = core.setup()


def run(alpha0=100.0, n_rep=1000, grid=GRID, scens=("main", "control"), workers=2, tag=None):
    seeds = np.random.SeedSequence(SEED).spawn(n_rep)
    t0 = time.time()
    with Pool(workers, initializer=init) as pool:
        res = pool.map(replicate, [(k, s, alpha0, grid, scens) for k, s in enumerate(seeds)], chunksize=10)
    G = pd.DataFrame([r for x in res for r in x[0]]); R = pd.DataFrame([r for x in res for r in x[1]])
    out = core.ROOT / "results" / "mc"; out.mkdir(parents=True, exist_ok=True)
    tag = tag or f"a{alpha0:g}"
    G.to_csv(out / f"groups_{tag}.csv.gz", index=False); R.to_csv(out / f"compat_{tag}.csv", index=False)
    print(f"{tag}: {n_rep} replicates, {time.time() - t0:.0f} s")
    return G, R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha0", type=float, default=100.0); ap.add_argument("--n_rep", type=int, default=1000)
    ap.add_argument("--designs_only", action="store_true"); ap.add_argument("--main_only", action="store_true")
    a = ap.parse_args()
    run(a.alpha0, a.n_rep, [12, 36, 60, 120, 240] if a.designs_only else GRID,
        ("main",) if a.main_only else ("main", "control"))
