"""Part B, Tasks 1 and 2: build data/care.db from the clean files and prove the constraints bite.

Run:  python build_db.py      -> outputs/db_counts.csv, outputs/constraint_tests.csv
"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
SUBSCRIBER_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                   "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
                   "retention_offer_declined", "churned"]


def connect():
    """Every connection turns foreign keys on; SQLite leaves them off by default."""
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def none_if_blank(df):
    return df.astype(object).where(df.notna() & (df.astype(str) != ""), None)


def insert(con, table, df):
    cols = list(df.columns)
    sql = "INSERT INTO %s (%s) VALUES (%s)" % (table, ", ".join(cols), ", ".join("?" * len(cols)))
    con.executemany(sql, none_if_blank(df).itertuples(index=False, name=None))


def load(con):
    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str}, keep_default_na=False)
    subs = subs[SUBSCRIBER_COLS].copy()                 # the *_imputed bookkeeping columns stay out
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    agents = pd.read_csv("data/agents.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    for table, df in [("plans", plans), ("subscribers", subs), ("agents", agents),
                      ("tickets", tickets), ("monthly_usage", usage)]:
        insert(con, table, df)
    con.commit()


def constraint_tests(con):
    """Five inserts that must fail, plus one that shows the defaults. Every insert is rolled back."""
    cur = con.execute("SELECT * FROM subscribers WHERE subscriber_id = 'S0001'")
    good = dict(zip([d[0] for d in cur.description], cur.fetchone()))    # a valid row to copy from
    other_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0002'").fetchone()[0]

    def subscriber(**changes):
        row = {k: v for k, v in good.items() if k != "country"}
        row.update(subscriber_id="S9000", phone="9000000000")
        row.update(changes)
        return row

    cases = [
        ("fk_unknown_plan", "subscribers", subscriber(plan_id="P99")),
        ("pk_duplicate", "subscribers", subscriber(subscriber_id="S0001")),
        ("unique_phone", "subscribers", subscriber(phone=other_phone)),
        ("not_null_name", "subscribers", subscriber(name=None)),
        ("fk_unknown_subscriber", "tickets", {"ticket_id": "T9999", "subscriber_id": "S9999",
                                               "created_at": "2026-10-31T10:00:00", "category": "billing",
                                               "channel": "app", "priority": "Low", "city": "Delhi",
                                               "agent_id": "A01", "resolution_hours": None, "text": "test"}),
    ]
    results = []
    for name, table, row in cases:
        cols = list(row)
        sql = "INSERT INTO %s (%s) VALUES (%s)" % (table, ", ".join(cols), ", ".join("?" * len(cols)))
        try:
            con.execute(sql, [row[c] for c in cols])
            results.append((name, False, "insert was accepted"))
        except sqlite3.IntegrityError as err:
            results.append((name, True, str(err)))
        finally:
            con.rollback()

    # defaults: leave out country and support_calls_30d and read back what SQLite filled in
    row = subscriber()
    row.pop("support_calls_30d")
    cols = list(row)
    con.execute("INSERT INTO subscribers (%s) VALUES (%s)" % (", ".join(cols), ", ".join("?" * len(cols))),
                [row[c] for c in cols])
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers "
                                 "WHERE subscriber_id = 'S9000'").fetchone()
    con.rollback()
    results.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    return pd.DataFrame(results, columns=["test", "raised", "message"])


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")              # executescript can reset state; switch it on again
    load(con)

    counts = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in TABLES]
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)

    tests = constraint_tests(con)
    tests.to_csv("outputs/constraint_tests.csv", index=False)

    after = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in TABLES]
    assert after == counts, "a constraint test changed the table counts"
    con.close()
    print(pd.DataFrame(counts, columns=["table", "rows"]).to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
