"""Table S14: sensitivity of the shared design (score>=4) to the composition-variability setting alpha0.
Reference set = modal score>=4 scope at alpha0=100, n=240 (high-record reference)."""
import pandas as pd
import core
from s3_truth_eval import scored, evaluate, TE

TAGS = {55: "a55", 100: "a100", 300: "a300", 1844: "a1844"}
if __name__ == "__main__":
    R = {}
    for a, tag in TAGS.items():
        G = pd.read_csv(core.ROOT / "results" / "mc" / f"groups_{tag}.csv.gz")
        G = G[(G.scenario == "main") & G.n.isin([12, 36, 60, 120, 240])]
        r, _ = evaluate(scored(G)); R[a] = r[r.method == "score>=4"]
    ref = R[100][R[100].n == 240].set.value_counts().idxmax()
    rows = [dict(alpha0=a, n=n, replicates=len(x), empty=x.no_cand.mean(), B_mean=x.B.mean(),
                 same_as_ref=(x.set == ref).mean(), ref_set=ref)
            for a, r in R.items() for n, x in r.groupby("n")]
    T = pd.DataFrame(rows); T.to_csv(TE / "T8_alpha_sensitivity.csv", index=False); print(T.round(4).to_string())
