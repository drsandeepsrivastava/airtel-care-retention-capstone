"""Part C: statistical evidence on the clean tickets and the agents file.

Run:  python part_c_stats.py
Writes outputs/descriptives.csv, outliers.csv, sampling.csv, clt.json, hypothesis_tests.csv,
confidence_intervals.csv, error_rates.csv
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    """Closed tickets = rows of the clean tickets file with a resolution time, in file order."""
    t = pd.read_csv("data/clean/tickets.csv", parse_dates=["created_at"])
    return t[t["resolution_hours"].notna()].reset_index(drop=True)


def r4(x):
    return round(float(x), 4)


# ----------------------------------------------------------------------------- Task 1
def descriptives(hours):
    rows = [("n", len(hours)), ("mean", r4(hours.mean())), ("median", r4(hours.median())),
            ("std_sample", r4(hours.std(ddof=1))), ("std_population", r4(hours.std(ddof=0))),
            ("skew", r4(hours.skew())), ("q1", r4(hours.quantile(0.25))), ("q3", r4(hours.quantile(0.75)))]
    return pd.DataFrame(rows, columns=["metric", "value"])


def outliers(hours):
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((hours > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (hours - hours.mean()) / hours.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


# ----------------------------------------------------------------------------- Task 2
def city_tvd(sample, population):
    p = population["city"].value_counts(normalize=True)
    q = sample["city"].value_counts(normalize=True).reindex(p.index, fill_value=0)
    return 0.5 * float((p - q).abs().sum())


def sampling(df):
    pop_mean = df["resolution_hours"].mean()
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = [(name, len(s), r4(abs(s["resolution_hours"].mean() - pop_mean)), r4(city_tvd(s, df)))
            for name, s in samples.items()]
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def clt(hours):
    values = hours.to_numpy()
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    theoretical = values.std(ddof=0) / np.sqrt(50)
    empirical = means.std(ddof=1)
    return {"empirical_sd_of_means": r4(empirical), "theoretical_se": r4(theoretical),
            "ratio": r4(empirical / theoretical), "skew_of_means": r4(pd.Series(means).skew()),
            "skew_of_population": r4(pd.Series(values).skew())}


# ----------------------------------------------------------------------------- Task 3
def two_sided_p(t_stat, dof):
    return float(2 * stats.t.sf(abs(t_stat), dof))


def decision(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


def one_sample_t(x, mu):
    x = np.asarray(x, dtype=float)
    return (x.mean() - mu) / (x.std(ddof=1) / np.sqrt(len(x)))


def hypothesis_tests(df, agents):
    rows = []
    hours = df["resolution_hours"].to_numpy()

    t1 = one_sample_t(hours, 24)
    p1 = two_sided_p(t1, len(hours) - 1)
    rows.append(("T1", "one-sample t: mean resolution time = 24 h", t1, len(hours) - 1, p1, decision(p1)))

    weekday = df.loc[df["created_at"].dt.day_of_week < 5, "resolution_hours"].to_numpy()
    weekend = df.loc[df["created_at"].dt.day_of_week >= 5, "resolution_hours"].to_numpy()
    n1, n2 = len(weekday), len(weekend)
    se = np.sqrt(weekday.var(ddof=1) / n1 + weekend.var(ddof=1) / n2)
    t2 = (weekday.mean() - weekend.mean()) / se
    p2 = two_sided_p(t2, n1 + n2 - 2)
    rows.append(("T2", "two-sample t: weekday vs weekend mean resolution time", t2, n1 + n2 - 2, p2, decision(p2)))

    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = one_sample_t(diff, 0)
    p3 = two_sided_p(t3, len(diff) - 1)
    rows.append(("T3", "paired t: agent hours before vs after training", t3, len(diff) - 1, p3, decision(p3)))

    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS]
    f4, p4 = stats.f_oneway(*groups)
    rows.append(("T4", "one-way ANOVA: mean resolution time across 4 metro cities", f4, len(METROS) - 1, p4,
                 decision(p4)))

    table = pd.crosstab(metro["city"], metro["channel"])
    chi5, p5, dof5, _ = stats.chi2_contingency(table)
    rows.append(("T5", "chi-square independence: city vs channel (4 metro cities)", chi5, dof5, p5, decision(p5)))

    out = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"])
    out["statistic"] = out["statistic"].astype(float).round(4)
    out["df"] = out["df"].astype(int)
    return out


# ----------------------------------------------------------------------------- Task 4
def confidence_intervals(df):
    rows = []
    for city in METROS:
        x = df.loc[df["city"] == city, "resolution_hours"].to_numpy()
        n, m, s = len(x), x.mean(), x.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append((city, n, r4(m), r4(m - half), r4(m + half)))
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def error_rates(hours):
    base = hours.to_numpy()
    rows = []
    for true_mean, n in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        population = base - base.mean() + true_mean          # same shape, shifted to the chosen true mean
        rng = np.random.default_rng(11)                        # fresh generator for every scenario
        critical = stats.t.ppf(0.975, n - 1)
        rejections = 0
        for _ in range(2000):
            sample = rng.choice(population, size=n, replace=True)
            rejections += abs(one_sample_t(sample, 24)) > critical
        rows.append((true_mean, n, r4(rejections / 2000)))
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    agents = pd.read_csv("data/agents.csv")
    hours = df["resolution_hours"]

    descriptives(hours).to_csv("outputs/descriptives.csv", index=False)
    outliers(hours).to_csv("outputs/outliers.csv", index=False)
    sampling(df).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt(hours), f, indent=2)
    tests = hypothesis_tests(df, agents)
    tests.to_csv("outputs/hypothesis_tests.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(hours).to_csv("outputs/error_rates.csv", index=False)

    for name in ["descriptives", "outliers", "sampling", "hypothesis_tests", "confidence_intervals", "error_rates"]:
        print("==", name)
        print(pd.read_csv("outputs/%s.csv" % name).to_string(index=False))
    print(open("outputs/clt.json").read())


if __name__ == "__main__":
    main()
