import os
import time
from collections import Counter

import requests


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}
    rows = []
    stats = {
        "raw_rows_fetched": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "waits": [],
    }

    page = 1
    while True:
        consecutive_failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                response = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                consecutive_failures += 1
                if consecutive_failures > 5:
                    raise RuntimeError("Timeout retries exhausted on page %d" % page)
                wait = 1 << (consecutive_failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                stats["waits"].append(wait)
                continue

            if response.status_code in (400, 401):
                raise RuntimeError("API returned status %d" % response.status_code)

            if response.status_code == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1
                if consecutive_failures > 5:
                    raise RuntimeError("Rate-limit retries exhausted on page %d" % page)
                retry_after = response.headers.get("Retry-After")
                if retry_after is not None:
                    wait = int(retry_after)
                else:
                    wait = 1 << (consecutive_failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                stats["waits"].append(wait)
                continue

            if response.status_code < 200 or response.status_code >= 300:
                raise RuntimeError("API returned status %d" % response.status_code)
            break

        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError("API page did not return a JSON list")
        if len(payload) == 0:
            break
        stats["raw_rows_fetched"] += len(payload)
        rows.extend(payload)
        stats["pages_with_data"] += 1
        page += 1

    seen = set()
    unique_rows = []
    for row in rows:
        ticket_id = row.get("ticket_id")
        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)
    return unique_rows, stats
