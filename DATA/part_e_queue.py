import json
import os

import pandas as pd


URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def build_queues():
    extractions = pd.read_csv(
        "outputs/extraction_results.csv", keep_default_na=False
    )
    extractions = extractions.loc[
        extractions["status"] == "accepted"
    ].copy()
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    scores = pd.read_csv("outputs/churn_scores.csv", keep_default_na=False)
    features = pd.read_csv(
        "outputs/subscriber_features.csv", keep_default_na=False
    )

    records = extractions.merge(
        tickets[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="inner",
        validate="one_to_one",
    ).merge(
        scores[["subscriber_id", "risk_band", "churn_probability"]],
        on="subscriber_id",
        how="inner",
        validate="many_to_one",
    ).merge(
        features[["subscriber_id", "churned"]],
        on="subscriber_id",
        how="inner",
        validate="many_to_one",
    )
    records["created_at"] = pd.to_datetime(records["created_at"])
    records["urgency_rank"] = records["urgency"].map(URGENCY_ORDER)
    records["risk_rank"] = records["risk_band"].map(RISK_ORDER)
    if records[["urgency_rank", "risk_rank"]].isna().any().any():
        raise ValueError("An extraction has an unknown urgency or risk band")

    urgency_only = records.sort_values(
        ["urgency_rank", "created_at", "ticket_id"],
        kind="stable",
    ).head(25)
    risk_aware = records.sort_values(
        ["urgency_rank", "risk_rank", "created_at", "ticket_id"],
        kind="stable",
    ).head(25)
    risk_aware[[
        "ticket_id", "subscriber_id", "urgency", "issue_type",
        "risk_band", "churn_probability",
    ]].to_csv("outputs/priority_queue.csv", index=False)
    return urgency_only, risk_aware, records


def evaluate_queue(urgency_only, risk_aware, features):
    churn = features.set_index("subscriber_id")["churned"].astype(int)
    base_rate = float(churn.mean())

    def distinct_subscriber_rate(queue):
        ids = queue["subscriber_id"].drop_duplicates()
        return len(ids), float(churn.loc[ids].mean())

    urgency_subscribers, urgency_rate = distinct_subscriber_rate(urgency_only)
    risk_subscribers, risk_rate = distinct_subscriber_rate(risk_aware)
    report = {
        "base_churn_rate": base_rate,
        "urgency_only_distinct_subscribers": urgency_subscribers,
        "urgency_only_churn_rate": urgency_rate,
        "risk_aware_distinct_subscribers": risk_subscribers,
        "risk_aware_churn_rate": risk_rate,
        "risk_aware_lift": risk_rate / base_rate,
        "urgency_only_low_band_tickets": int(
            (urgency_only["risk_band"] == "Low").sum()
        ),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    os.makedirs("outputs", exist_ok=True)
    urgency_only, risk_aware, _ = build_queues()
    features = pd.read_csv(
        "outputs/subscriber_features.csv", keep_default_na=False
    )
    evaluate_queue(urgency_only, risk_aware, features)


if __name__ == "__main__":
    main()
