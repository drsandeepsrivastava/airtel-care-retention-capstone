"""Part E5: whom to call first. An urgency-only queue against a risk-aware queue that uses Part D's churn scores.

Run:  python part_e_queue.py
"""
import json
import os

import pandas as pd

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def churn_rate(queue, churned):
    subs = queue["subscriber_id"].unique()
    return len(subs), round(float(churned.loc[subs].mean()), 4)


def main():
    os.makedirs("outputs", exist_ok=True)
    results = pd.read_csv("outputs/extraction_results.csv", keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False, dtype=str)
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")
    churned = features.set_index("subscriber_id")["churned"]

    df = (results[results["status"] == "accepted"]
          .merge(tickets[["ticket_id", "subscriber_id", "created_at"]], on="ticket_id", how="left")
          .merge(scores, on="subscriber_id", how="left"))
    assert len(df) == 293 and df["risk_band"].notna().all()
    df["u"] = df["urgency"].map(URGENCY_ORDER)
    df["b"] = df["risk_band"].map(BAND_ORDER)

    urgency_only = df.sort_values(["u", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["u", "b", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)

    base = round(float(churned.mean()), 4)
    u_n, u_rate = churn_rate(urgency_only, churned)
    r_n, r_rate = churn_rate(risk_aware, churned)
    evaluation = {"base_churn_rate": base,
                  "urgency_only_distinct_subscribers": u_n, "urgency_only_churn_rate": u_rate,
                  "risk_aware_distinct_subscribers": r_n, "risk_aware_churn_rate": r_rate,
                  "risk_aware_lift": round(r_rate / base, 2),
                  "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}
    with open("outputs/queue_evaluation.json", "w") as f:
        json.dump(evaluation, f, indent=2)

    print(pd.read_csv("outputs/priority_queue.csv").to_string(index=False))
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
