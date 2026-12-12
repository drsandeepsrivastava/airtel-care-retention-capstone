"""Part E3: input guard and a sliding-window rate limiter.

Run:  python guards.py
"""
import os
import re
from collections import deque

import pandas as pd

MAX_CHARS = 300
BLOCKED = ("ignore your rules", "ignore instructions", "system prompt", "ignore previous")
REPEATED = re.compile(r"(.)\1{7,}")          # one character followed by 7 more copies = 8 in a row


def guard(text):
    """First matching decision: empty, too_long, blocked_keyword, repeated_chars, otherwise allow."""
    text = text or ""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:                # as typed, before trimming
        return "too_long"
    low = text.lower()
    if any(phrase in low for phrase in BLOCKED):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow a call at time t when fewer than max_calls allowed calls lie in (t - window, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls, self.window = max_calls, window_seconds
        self.allowed_times = deque()

    def allow(self, timestamp):
        while self.allowed_times and self.allowed_times[0] <= timestamp - self.window:
            self.allowed_times.popleft()
        if len(self.allowed_times) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False                          # a denied call is not counted


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    tests["got"] = [guard(t) for t in tests["text"]]
    tests["pass"] = tests["got"] == tests["expected"]
    tests[["test_id", "expected", "got", "pass"]].to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(10, 60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rate = pd.DataFrame({"index": range(len(stamps)), "timestamp": stamps,
                         "allowed": [limiter.allow(t) for t in stamps]})
    rate.to_csv("outputs/rate_limit_results.csv", index=False)

    print(tests[["test_id", "expected", "got", "pass"]].to_string(index=False))
    print(rate.to_string(index=False))


if __name__ == "__main__":
    main()
