"""Part A, Tasks 3, 4, 5 and 6: audit, validate and clean the raw exports.

Run:  python part_a_clean.py
Writes data/clean/{subscribers,tickets,monthly_usage}.csv and, under outputs/:
audit_report.csv, validation_report.csv, rejected_rows.csv, clean_log.json, imputation_experiment.csv
"""
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, is_missing, validate_record

RAW = "data/raw_subscribers.csv"
PLANS = "data/plans.csv"
CLEAN_DIR = "data/clean"
PLACEHOLDERS = {"", "NA", "null", "None"}
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr"]
OUT_COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
               "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
               "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
               "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]


def read_raw():
    """Read every column as text so placeholders such as 'NA' stay visible."""
    return pd.read_csv(RAW, dtype=str, keep_default_na=False)


def valid_plan_ids():
    return set(pd.read_csv(PLANS, dtype=str)["plan_id"])


# ----------------------------------------------------------------------------- Task 3: audit
def missing_mask(series):
    return series.str.strip().isin(PLACEHOLDERS)


def audit(raw):
    plans = valid_plan_ids()
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    after_exact = raw.drop_duplicates()
    in_range = tenure.between(1, 72) & (charges > 0)
    plan = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(after_exact["subscriber_id"].duplicated().sum())),
        ("missing_tenure_months", int(missing_mask(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(missing_mask(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(missing_mask(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(missing_mask(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure.between(1, 72)).sum())),
        ("monthly_charges_not_positive", int((charges <= 0).sum())),
        ("billing_total_mismatch", int((in_range & (total != tenure * charges)).sum())),
        ("unparseable_signup_date", int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int((~missing_mask(raw["plan_id"]) & ~plan.isin(plans)).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# ----------------------------------------------------------------------------- Task 4: validation
def validation_rows(records, stage):
    counts, bad_rows = {}, 0
    for rec in records:
        problems = validate_record(rec, SCHEMA)
        bad_rows += bool(problems)
        for field, rule in problems:
            counts[(field, rule)] = counts.get((field, rule), 0) + 1
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


def as_string_records(df):
    """Cleaned values as the strings they are written as, so the validator sees what the CSV holds."""
    return df.astype(object).where(df.notna(), "").astype(str).to_dict("records")


# ----------------------------------------------------------------------------- Task 5: cleaning rules
def rule_1_trim(df):
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def rule_2_placeholders(df):
    df = df.copy()
    for col in df.columns:
        if col != "cancellation_reason":           # an empty reason is real: the subscriber did not cancel
            df[col] = df[col].where(~df[col].isin(PLACEHOLDERS), np.nan)
    return df


def rule_3_normalise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].map(lambda p: re.sub(r"\D", "", p)[-10:] if isinstance(p, str) else p)
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def rule_4_duplicates(df, log):
    before = len(df)
    df = df.drop_duplicates(keep="first")
    log["exact_duplicates_dropped"] = before - len(df)
    before = len(df)
    # keep the latest last_updated; a stable sort keeps file order on ties, so keep="last" takes the later row
    df = (df.assign(_pos=np.arange(len(df)))
            .sort_values(["last_updated", "_pos"], kind="stable")
            .drop_duplicates("subscriber_id", keep="last")
            .sort_values("_pos").drop(columns="_pos"))
    log["stale_key_duplicates_dropped"] = before - len(df)
    return df


def rule_5_reject_plans(df, log, rejected):
    plans = valid_plan_ids()
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plans)
    for sid in df.loc[missing, "subscriber_id"]:
        rejected.append(("subscriber", sid, "missing_plan_id"))
    for sid in df.loc[unknown, "subscriber_id"]:
        rejected.append(("subscriber", sid, "unknown_plan_id"))
    log["rejected_subscribers"] = int((missing | unknown).sum())
    return df[~(missing | unknown)].copy()


def rule_6_numeric(df):
    df = df.copy()
    for col in NUMERIC + ["retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def rule_7_impute(df, log):
    df = df.copy()
    for col in ["tenure_months", "support_calls_30d", "monthly_charges_inr"]:
        df[col + "_imputed"] = df[col].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        log["imputed_" + col] = int(df[col + "_imputed"].sum())
    return df


def rule_8_dates(df, log):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    log["signup_date_invalid_flagged"] = int(df["signup_date_invalid"].sum())
    return df


def rule_9_billing(df, log):
    df = df.copy()
    measured = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = measured & (df["total_billed_inr"] != expected)
    log["billing_mismatch_flagged"] = int(df["billing_mismatch"].sum())
    return df


def rule_10_write_ready(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].round().astype(int)
    if (df["monthly_charges_inr"] % 1 == 0).all():   # whole rupees are written as 299, not 299.0
        df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(int)
    return df[OUT_COLUMNS]


def clean_subscribers(raw):
    """Apply rules 1-10 in order on a copy of the raw data. Returns (clean_df, log, rejected_rows)."""
    log, rejected = {}, []
    df = rule_1_trim(raw)
    df = rule_2_placeholders(df)
    df = rule_3_normalise(df)
    df = rule_4_duplicates(df, log)
    df = rule_5_reject_plans(df, log, rejected)
    df = rule_6_numeric(df)
    df = rule_7_impute(df, log)
    df = rule_8_dates(df, log)
    df = rule_9_billing(df, log)
    return rule_10_write_ready(df), log, rejected


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ----------------------------------------------------------------------------- tickets and usage
def clean_tickets(valid_ids, rejected):
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    t = pd.DataFrame(rows)
    orphan = ~t["subscriber_id"].isin(valid_ids)
    for tid in t.loc[orphan, "ticket_id"]:
        rejected.append(("ticket", tid, "orphan_subscriber"))
    t = t[~orphan].copy()
    t["created_at"] = pd.to_datetime(t["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return t.sort_values("ticket_id").reset_index(drop=True), int(orphan.sum())


def clean_usage(valid_ids, rejected):
    u = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    orphan = ~u["subscriber_id"].isin(valid_ids)
    for sid, month in u.loc[orphan, ["subscriber_id", "month"]].itertuples(index=False):
        rejected.append(("monthly_usage", "%s|%s" % (sid, month), "orphan_subscriber"))
    return u[~orphan].reset_index(drop=True), int(orphan.sum())


# ----------------------------------------------------------------------------- Task 6: cost of imputation
def imputation_experiment(clean):
    known = clean[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    hidden = rng.sample(range(len(known)), 200)
    mask = np.zeros(len(known), dtype=bool)
    mask[hidden] = True
    train, test = known[~mask], known[mask]
    truth = test["monthly_charges_inr"].astype(float)
    plan_median = train.groupby("plan_id")["monthly_charges_inr"].median()
    guesses = {
        "global_mean": pd.Series(train["monthly_charges_inr"].mean(), index=test.index),
        "global_median": pd.Series(train["monthly_charges_inr"].median(), index=test.index),
        "plan_median": test["plan_id"].map(plan_median),
    }
    return pd.DataFrame([(k, round(float((g - truth).abs().mean()), 2)) for k, g in guesses.items()],
                        columns=["strategy", "mae_inr"])


def main():
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    raw = read_raw()

    audit(raw).to_csv("outputs/audit_report.csv", index=False)

    # two full runs of the cleaner: the output must be byte-identical
    hashes = []
    for _ in range(2):
        clean, log, rejected = clean_subscribers(raw)
        clean.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
        hashes.append(sha256_of(os.path.join(CLEAN_DIR, "subscribers.csv")))

    valid_ids = set(clean["subscriber_id"])
    tickets, rejected_tickets = clean_tickets(valid_ids, rejected)
    tickets.to_csv(os.path.join(CLEAN_DIR, "tickets.csv"), index=False)
    usage, rejected_usage = clean_usage(valid_ids, rejected)
    usage.to_csv(os.path.join(CLEAN_DIR, "monthly_usage.csv"), index=False)

    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv("outputs/rejected_rows.csv", index=False)

    validation = (validation_rows(raw.to_dict("records"), "raw")
                  + validation_rows(as_string_records(clean), "clean"))
    pd.DataFrame(validation, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)

    log.update({"subscribers_out": len(clean), "tickets_out": len(tickets), "usage_rows_out": len(usage),
                "rejected_tickets": rejected_tickets, "rejected_usage_rows": rejected_usage,
                "sha256_run1": hashes[0], "sha256_run2": hashes[1]})
    order = ["exact_duplicates_dropped", "stale_key_duplicates_dropped", "rejected_subscribers",
             "imputed_tenure_months", "imputed_monthly_charges_inr", "imputed_support_calls_30d",
             "billing_mismatch_flagged", "signup_date_invalid_flagged", "subscribers_out", "tickets_out",
             "usage_rows_out", "rejected_tickets", "rejected_usage_rows", "sha256_run1", "sha256_run2"]
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump({k: log[k] for k in order}, f, indent=2)

    imputation_experiment(clean).to_csv("outputs/imputation_experiment.csv", index=False)
    print(json.dumps({k: log[k] for k in order}, indent=2))


if __name__ == "__main__":
    main()
