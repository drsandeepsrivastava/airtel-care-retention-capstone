"""Part A, Task 2: pull every ticket from the paginated, rate-limited ticket service.

Run:  python part_a_ingest.py      -> writes outputs/ingest_report.json

fetch_all() is also imported by part_a_clean.py, so the clean tickets always come from the
same, repeatable ingestion code.
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_CONSECUTIVE_FAILURES = 5


def auth_headers():
    """Build the Authorization header. The token is read from the environment and never printed."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": "Bearer " + token}


def get_page(api, page, per_page, headers, sleep, stats):
    """Fetch one page and return its JSON list.

    429  -> wait Retry-After seconds (or 1, 2, 4, ... when the header is absent) and retry the same page.
    Timeout -> wait 1, 2, 4, ... seconds and retry the same page.
    400 / 401 -> RuntimeError straight away (retrying cannot fix a bad request or a bad token).
    Five consecutive failures on one page -> RuntimeError.
    """
    failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("page %d failed %d times in a row" % (page, failures))
            wait = 2 ** (failures - 1)
            stats["simulated_wait_seconds"] += wait
            sleep(wait)
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError("HTTP %d from ticket service on page %d" % (resp.status_code, page))
        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("page %d failed %d times in a row" % (page, failures))
            retry_after = resp.headers.get("Retry-After")   # exact key: the stand-in returns a plain dict
            wait = float(retry_after) if retry_after is not None else 2 ** (failures - 1)
            stats["simulated_wait_seconds"] += wait
            sleep(wait)
            continue
        if not resp.ok:
            raise RuntimeError("unexpected HTTP %d on page %d" % (resp.status_code, page))
        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Request page 1, 2, 3, ... until the first empty page; drop repeated ticket_id (keep the first)."""
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0,
             "simulated_wait_seconds": 0}
    headers = auth_headers()
    fetched, page = [], 1
    while True:
        rows = get_page(api, page, per_page, headers, sleep, stats)
        if not rows:                      # the empty page ends the run (and was counted as a call)
            break
        fetched.extend(rows)
        stats["pages_with_data"] += 1
        page += 1

    seen, unique = set(), []
    for row in fetched:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique.append(row)

    stats["raw_rows_fetched"] = len(fetched)
    stats["unique_tickets"] = len(unique)
    stats["duplicates_removed"] = len(fetched) - len(unique)
    return unique, stats


def probe_auth_failure():
    """Call a fresh service once without the header, through the same error handling, and report what happened."""
    api = MockTicketAPI()
    stats = {"api_calls": 0, "rate_limited_429": 0, "timeouts": 0, "simulated_wait_seconds": 0}
    status = None
    try:
        get_page(api, 1, 50, headers={}, sleep=lambda s: None, stats=stats)
    except RuntimeError as err:
        status = int(str(err).split()[1])            # "HTTP 401 from ticket service ..."
    return status, api.calls > 1                      # retried only if the service saw more than one call


def as_number(x):
    return int(x) if float(x).is_integer() else x


def main():
    os.makedirs("outputs", exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    status, retried = probe_auth_failure()
    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": as_number(stats["simulated_wait_seconds"]),
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
