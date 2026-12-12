"""Part E1: validated extraction with retry-and-feedback, measured at max_attempts 1, 2 and 3.

Run:  python part_e_extract.py
"""
import csv
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

SAMPLE_SIZE = 300
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Return a dict with status, attempts, failure_reason, result and the characters of every prompt sent."""
    feedback, reason, chars = "", "", 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            reason, detail = "parse", str(exc)
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                        "prompt_chars": chars}
            reason, detail = "validation", "; ".join(problems)
        feedback = "Your previous response was invalid: %s. Reply with the JSON object only." % detail
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None,
            "prompt_chars": chars}


def load_sample():
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False, dtype=str)
    return tickets.sort_values("ticket_id").head(SAMPLE_SIZE).reset_index(drop=True)


def main():
    os.makedirs("outputs", exist_ok=True)
    sample = load_sample()
    texts = [clean_for_prompt(t) for t in sample["text"]]

    before, after = int(sample["text"].str.len().sum()), sum(len(t) for t in texts)
    with open("outputs/prompt_cleaning.json", "w") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    tradeoff = []
    for max_attempts in (1, 2, 3):
        runs = [extract(tid, text, max_attempts) for tid, text in zip(sample["ticket_id"], texts)]
        accepted = sum(r["status"] == "accepted" for r in runs)
        tradeoff.append({"max_attempts": max_attempts, "accepted": accepted, "rejected": len(runs) - accepted,
                         "mean_attempts": round(sum(r["attempts"] for r in runs) / len(runs), 4),
                         "prompt_chars": sum(r["prompt_chars"] for r in runs)})
        if max_attempts == 2:
            shipped = runs
    pd.DataFrame(tradeoff).to_csv("outputs/extraction_tradeoff.csv", index=False)

    rows, agree = [], 0
    for tid, category, run in zip(sample["ticket_id"], sample["category"], shipped):
        res = run["result"] or {}
        rows.append({"ticket_id": tid, "status": run["status"], "attempts": run["attempts"],
                     "failure_reason": run["failure_reason"], "issue_type": res.get("issue_type", ""),
                     "urgency": res.get("urgency", "")})
        agree += run["status"] == "accepted" and res["issue_type"] == CATEGORY_TO_ISSUE[category]
    pd.DataFrame(rows).to_csv("outputs/extraction_results.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    n_acc = sum(r["status"] == "accepted" for r in shipped)
    with open("outputs/extraction_quality.json", "w") as f:
        json.dump({"accepted": n_acc, "issue_type_agreement": round(agree / n_acc, 4)}, f, indent=2)

    print(pd.DataFrame(tradeoff).to_string(index=False))
    for name in ("prompt_cleaning", "extraction_quality"):
        print(name, open("outputs/%s.json" % name).read())
    res = pd.DataFrame(rows)
    print(res.groupby(["status", "attempts", "failure_reason"]).size())


if __name__ == "__main__":
    main()
