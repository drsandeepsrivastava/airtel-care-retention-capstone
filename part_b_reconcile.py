"""Part B, Task 4: prove that SQLite, pandas and DuckDB give the same answers.

Why the tolerance is 0.01 + 1e-9 and not 0.01: SQLite's ROUND rounds a half away from zero, while pandas
rounds a half to the even digit, so the two engines can differ by exactly 0.01 on an exact half (q08, S1861:
SQLite -15.63 against pandas -15.62). In floating point abs(-15.63 - -15.62) is 0.010000000000001563, which a
literal "<= 0.01" would reject, so a tiny extra 1e-9 absorbs the floating-point error.

Run (after build_db.py and run_queries.py):  python part_b_reconcile.py
Writes outputs/subscriber_features.csv, sql_pandas_reconciliation.csv, q01_unpaged_rows.txt, engine_comparison.csv
"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def named_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def connect():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_frames():
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str}, keep_default_na=False)
    subs["signup_date"] = subs["signup_date"].replace("", None)
    return {
        "subs": subs,
        "plans": pd.read_csv("data/plans.csv"),
        "tickets": pd.read_csv("data/clean/tickets.csv"),
        "usage": pd.read_csv("data/clean/monthly_usage.csv"),
    }


# ----------------------------------------------------------------------------- pandas versions
def pd_q02(f):
    m = f["subs"].merge(f["plans"], on="plan_id", how="inner")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                 avg_charges_inr=("monthly_charges_inr", "mean"),
                                 churned=("churned", "sum")).reset_index()
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    g["churn_rate_pct"] = (100.0 * g["churned"] / g["subscribers"]).round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id")


def pd_q03(f):
    m = f["plans"].merge(f["subs"], on="plan_id", how="left")
    g = m.groupby(["plan_id", "plan_name"])["subscriber_id"].count().reset_index(name="subscribers")
    return g.sort_values("plan_id")


def pd_q05(f):
    t = f["tickets"]
    billing = set(t.loc[t["category"] == "billing", "subscriber_id"])
    router = set(t.loc[t["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pd_q07(f):
    s = f["subs"].sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    by_city = s.groupby("city")["monthly_charges_inr"]
    s["row_num"] = s.groupby("city").cumcount() + 1
    s["rnk"] = by_city.rank(method="min", ascending=False).astype(int)
    s["dense_rnk"] = by_city.rank(method="dense", ascending=False).astype(int)
    s["city_avg_charges_inr"] = by_city.transform("mean").round(2)
    cols = ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]
    return s[s["row_num"] <= 3][cols].sort_values(["city", "row_num"])


def pd_q08(f):
    u = f["usage"].sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["usage_sep_gb"] = g.shift(1)
    u["usage_3m_avg_gb"] = g.transform(lambda x: x.rolling(3, min_periods=1).mean()).round(2)
    oct_ = u[u["month"] == "2026-10"].copy()
    oct_["usage_oct_gb"] = oct_["data_gb"]
    oct_["usage_change_pct"] = (100.0 * (oct_["usage_oct_gb"] - oct_["usage_sep_gb"]) / oct_["usage_sep_gb"]).round(2)
    return oct_[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]


def duck_query(sql, frames):
    """Run SQL in DuckDB directly on the pandas DataFrames (registered under the SQLite table names)."""
    con = duckdb.connect()
    con.register("subscribers", frames["subs"])
    con.register("monthly_usage", frames["usage"])
    con.register("plans", frames["plans"])
    con.register("tickets", frames["tickets"])
    out = con.sql(sql).df()
    con.close()
    return out


# ----------------------------------------------------------------------------- comparison
def same_table(a, b):
    """Same shape, same columns; numbers within TOL, everything else exactly equal (row order matters)."""
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xf, yf = x.astype(float).to_numpy(), y.astype(float).to_numpy()
            both_nan = np.isnan(xf) & np.isnan(yf)
            if not (both_nan | np.isclose(xf, yf, atol=TOL, rtol=0)).all():
                return False
        elif not (x.astype(str).to_numpy() == y.astype(str).to_numpy()).all():
            return False
    return True


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    queries = named_queries()
    frames = load_frames()
    con = connect()

    checks = [("q02", "pandas", pd_q02), ("q03", "pandas", pd_q03), ("q05", "pandas", pd_q05),
              ("q07", "pandas", pd_q07), ("q08", "pandas", pd_q08)]
    file_of = {"q02": "q02_plan_summary", "q03": "q03_plan_leftjoin", "q05": "q05_set_operations",
               "q07": "q07_top_per_city", "q08": "q08_usage_trend"}
    rows = []
    for q, engine, fn in checks:
        sql_df = pd.read_csv("outputs/sql_%s.csv" % file_of[q])
        other = fn(frames)
        rows.append((q, engine, len(sql_df), len(other), same_table(sql_df, other)))
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    duck_q07 = duck_query(queries["q07_top_per_city"], frames)
    rows.append(("q07", "duckdb", len(sql_q07), len(duck_q07), same_table(sql_q07, duck_q07)))
    pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)

    unpaged = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"], flags=re.I)
    n_unpaged = len(con.execute(unpaged).fetchall())
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as fh:
        fh.write("%d\n" % n_unpaged)

    timing = []
    for q, name, pd_fn in [("q07", "q07_top_per_city", pd_q07), ("q08", "q08_usage_trend", pd_q08)]:
        _, s_sql = timed(lambda: con.execute(queries[name]).fetchall())
        _, s_pd = timed(lambda: pd_fn(frames))
        _, s_duck = timed(lambda: duck_query(queries[name], frames))
        timing += [("sqlite", q, round(s_sql, 6)), ("pandas", q, round(s_pd, 6)), ("duckdb", q, round(s_duck, 6))]
    pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)
    con.close()

    print(pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_string(index=False))
    print("q01 without LIMIT/OFFSET:", n_unpaged)
    print(pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_string(index=False))


if __name__ == "__main__":
    main()
