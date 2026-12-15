import re

import pandas as pd


BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text):
    if not str(text).strip():
        return "empty"
    if len(str(text)) > 300:
        return "too_long"
    lowered = str(text).lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", str(text), flags=re.DOTALL):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = []

    def allow(self, timestamp):
        lower_bound = timestamp - self.window_seconds
        self.allowed_timestamps = [
            previous for previous in self.allowed_timestamps
            if previous > lower_bound
        ]
        recent_count = sum(
            lower_bound < previous <= timestamp
            for previous in self.allowed_timestamps
        )
        if recent_count >= self.max_calls:
            return False
        self.allowed_timestamps.append(timestamp)
        return True


def main():
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    tests["got"] = tests["text"].map(guard)
    tests["pass"] = tests["expected"] == tests["got"]
    tests[["test_id", "expected", "got", "pass"]].to_csv(
        "outputs/guard_results.csv", index=False
    )

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rows = [
        (index, timestamp, limiter.allow(timestamp))
        for index, timestamp in enumerate(timestamps)
    ]
    pd.DataFrame(
        rows, columns=["index", "timestamp", "allowed"]
    ).to_csv("outputs/rate_limit_results.csv", index=False)


if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)
    main()
