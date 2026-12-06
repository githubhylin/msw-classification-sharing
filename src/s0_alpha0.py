"""alpha0 calibration from routine incinerator sampling (Table S5b; Text S2.1 Note 1) and the rare-category
comparison of Dirichlet and discrete-item sampling (Table S5).
Input: data/bali/bali_monthly_reports.csv (Bali plant monthly reports, 3 same-day samples A/B/pit per report).
Output: results/calibration/T10b_alpha0_calibration.csv, results/calibration/T9_rare_category.csv
Estimator (Eq. S4): alpha0 = sum_k m_k (1 - m_k) / sum_k var_k - 1 over components food, plastic, paper, other."""
import numpy as np
import pandas as pd
from scipy import stats
import core

OUT = core.ROOT / "results" / "calibration"; OUT.mkdir(parents=True, exist_ok=True)
COMP = ["food", "plastic", "paper", "other"]


def shares(T):
    X = T[["food", "plastic", "paper"]] / 100.0
    X["other"] = 1 - X.sum(axis=1)
    return X


def alpha0(X):
    m, v = X.mean(), X.var(ddof=1)
    return float((m * (1 - m)).sum() / v.sum() - 1), m, v


if __name__ == "__main__":
    T = pd.read_csv(core.ROOT / "data" / "bali" / "bali_monthly_reports.csv")
    X = shares(T); X["month"] = T.report_month_ROC.values
    a_single, m, v1 = alpha0(X[COMP])
    D = X.groupby("month", sort=False)[COMP].mean()            # three same-day samples averaged to one record
    a_day, _, v2 = alpha0(D)
    rng = np.random.default_rng(20261107)
    boot = [alpha0(D.iloc[rng.integers(0, len(D), len(D))])[0] for _ in range(2000)]
    tab = pd.DataFrame({"mean (single samples)": m, "variance, single samples": v1,
                        "mean (day means)": D.mean(), "variance, day means": v2})
    extra = pd.DataFrame({"mean (single samples)": [len(D), len(X), a_single, a_day, D.index[0], D.index[-1],
                                                    np.percentile(boot, 5), np.percentile(boot, 95)]},
                         index=["days", "samples", "alpha0_single", "alpha0_day_mean", "first_month", "last_month",
                                "boot_p05", "boot_p95"])
    pd.concat([tab, extra]).to_csv(OUT / "T10b_alpha0_calibration.csv")
    print(f"alpha0 single {a_single:.2f}, day means {a_day:.2f}, bootstrap 5-95% {np.percentile(boot, 5):.1f}-{np.percentile(boot, 95):.1f}")
    # Table S5: share of a rare fine category (mean 0.33 %) under Dirichlet and under N = 101 discrete equal-mass items
    mu, rows = 0.0033, []
    for a in (100, 1844):
        b = stats.beta(a * mu, a * (1 - mu))
        rows.append(dict(model=f"Dirichlet, alpha0 = {a}", mean=mu, median=b.median(), below_0p05pct=b.cdf(5e-4),
                         above_1pct=b.sf(0.01), exactly_zero=np.nan))
    k = stats.binom(101, mu)
    rows.append(dict(model="Discrete items, N = 101", mean=mu, median=k.median() / 101, below_0p05pct=np.nan,
                     above_1pct=k.sf(1), exactly_zero=k.pmf(0)))
    pd.DataFrame(rows).to_csv(OUT / "T9_rare_category.csv", index=False)
    print(pd.DataFrame(rows).round(6).to_string())
