import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


CATEGORY_TO_ISSUE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts):
    feedback = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            failure_reason = "parse"
            feedback = "Your previous response was invalid: %s" % exc
        else:
            problems = check(result)
            if not problems:
                return {
                    "status": "accepted",
                    "attempts": attempt,
                    "failure_reason": "",
                    "issue_type": result["issue_type"],
                    "urgency": result["urgency"],
                    "result": result,
                }
            failure_reason = "validation"
            feedback = "Your previous response was invalid: %s" % "; ".join(problems)

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": failure_reason,
        "issue_type": "",
        "urgency": "",
        "result": None,
    }


def _first_tickets():
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    tickets = tickets.sort_values("ticket_id", kind="stable").head(300).copy()
    tickets["clean_text"] = tickets["text"].map(clean_for_prompt)
    return tickets


def run_tradeoff(tickets):
    rows = []
    for max_attempts in (1, 2, 3):
        accepted = 0
        calls = 0
        prompt_chars = 0
        for row in tickets.itertuples(index=False):
            feedback = ""
            for attempt in range(1, max_attempts + 1):
                prompt = build_prompt(row.clean_text, feedback)
                calls += 1
                prompt_chars += len(prompt)
                raw = mock_extract(prompt, row.ticket_id, attempt)
                try:
                    result = parse(raw)
                except ValueError as exc:
                    feedback = "Your previous response was invalid: %s" % exc
                    continue
                problems = check(result)
                if not problems:
                    accepted += 1
                    break
                feedback = "Your previous response was invalid: %s" % "; ".join(problems)
        rows.append((
            max_attempts,
            accepted,
            len(tickets) - accepted,
            calls / len(tickets),
            prompt_chars,
        ))
    pd.DataFrame(
        rows,
        columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
    ).to_csv("outputs/extraction_tradeoff.csv", index=False)


def write_results(tickets):
    result_rows = []
    for row in tickets.itertuples(index=False):
        result = extract(row.ticket_id, row.clean_text, max_attempts=2)
        result_rows.append((
            row.ticket_id,
            result["status"],
            result["attempts"],
            result["failure_reason"],
            result["issue_type"],
            result["urgency"],
        ))
    results = pd.DataFrame(
        result_rows,
        columns=[
            "ticket_id", "status", "attempts", "failure_reason",
            "issue_type", "urgency",
        ],
    )
    results.to_csv("outputs/extraction_results.csv", index=False)
    return results


def write_cleaning_report(tickets):
    before = int(tickets["text"].map(len).sum())
    after = int(tickets["clean_text"].map(len).sum())
    report = {
        "chars_before": before,
        "chars_after": after,
        "reduction_pct": (before - after) * 100 / before,
    }
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def write_quality_report(results, tickets):
    accepted = results.loc[results["status"] == "accepted"].merge(
        tickets[["ticket_id", "category"]],
        on="ticket_id",
        how="left",
        validate="one_to_one",
    )
    accepted["expected_issue"] = accepted["category"].map(CATEGORY_TO_ISSUE)
    report = {
        "accepted": len(accepted),
        "issue_type_agreement": float(
            (accepted["issue_type"] == accepted["expected_issue"]).mean()
        ),
    }
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = _first_tickets()
    run_tradeoff(tickets)
    results = write_results(tickets)
    write_cleaning_report(tickets)
    write_quality_report(results, tickets)


if __name__ == "__main__":
    main()
