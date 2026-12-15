import hashlib
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import requests

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record


MISSING_TEXT = {"", "NA", "null", "None"}
SUBSCRIBER_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]
TICKET_COLUMNS = [
    "ticket_id", "subscriber_id", "created_at", "category", "channel",
    "priority", "city", "agent_id", "resolution_hours", "text",
]


def trimmed(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def missing(value, preserve_empty=False):
    if preserve_empty:
        return pd.NA
    text = trimmed(value)
    return text in MISSING_TEXT


def audit_subscribers(df, plans):
    raw = df.copy()
    exact_duplicate_count = int(raw.duplicated(keep="first").sum())
    exact_keys = raw.drop_duplicates(keep="first")
    key_duplicate_count = int(exact_keys["subscriber_id"].duplicated(keep="first").sum())

    def is_missing_col(col):
        return raw[col].map(lambda v: missing(v)).sum()

    contract_distinct = raw["contract"].nunique(dropna=False)
    city_distinct = raw["city"].nunique(dropna=False)

    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    support = pd.to_numeric(raw["support_calls_30d"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")

    tenure_in_range = tenure.between(1, 72)
    charges_positive = charges > 0
    mismatch = (tenure_in_range & charges_positive &
                (total.fillna(np.inf) != tenure * charges))

    unknown_plans = set(plans["plan_id"].astype(str))
    plan_values = raw["plan_id"].map(trimmed)
    plan_missing = plan_values.map(lambda v: v in MISSING_TEXT)
    unknown = (~plan_missing) & (~plan_values.isin(unknown_plans))

    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", exact_duplicate_count),
        ("key_duplicate_rows_after_exact", key_duplicate_count),
        ("missing_tenure_months", int(is_missing_col("tenure_months"))),
        ("missing_monthly_charges_inr", int(is_missing_col("monthly_charges_inr"))),
        ("missing_support_calls_30d", int(is_missing_col("support_calls_30d"))),
        ("missing_plan_id", int(plan_missing.sum())),
        ("contract_distinct_raw", int(contract_distinct)),
        ("city_distinct_raw", int(city_distinct)),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure_in_range).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & (charges <= 0)).sum())),
        ("billing_total_mismatch", int(mismatch.sum())),
        ("unparseable_signup_date", int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int(unknown.sum())),
    ]
    pd.DataFrame(checks, columns=["check", "value"]).to_csv(
        "outputs/audit_report.csv", index=False
    )
    return checks


def clean_subscribers(raw, plans):
    df = raw.copy()
    for column in df.columns:
        df[column] = df[column].map(trimmed)

    for column in df.columns:
        if column == "cancellation_reason":
            continue
        df[column] = df[column].where(~df[column].isin(MISSING_TEXT), pd.NA)

    raw_missing = {}
    for column in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        raw_missing[column] = df[column].isna().copy()

    df["name"] = df["name"].map(lambda v: "" if pd.isna(v) else str(v).title())
    df["phone"] = df["phone"].map(
        lambda v: re.sub(r"\D", "", "" if pd.isna(v) else str(v))[-10:]
    )
    df["contract"] = df["contract"].map(
        lambda v: "" if pd.isna(v) else str(v).lower().replace(" ", "-").replace("mnth-to-month", "month-to-month")
    )
    df["contract"] = df["contract"].map(
        lambda v: "month-to-month" if v == "month-to-month" else v
    )
    df["city"] = df["city"].map(lambda v: "" if pd.isna(v) else str(v).title())

    exact_count = int(df.duplicated(keep="first").sum())
    df = df.drop_duplicates(keep="first").copy()

    df["_position"] = np.arange(len(df))
    df = df.sort_values(["subscriber_id", "_position"], kind="stable")
    df["_last_updated"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df = df.sort_values(["subscriber_id", "_last_updated", "_position"], kind="stable")
    before_key_dedup = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_key_count = before_key_dedup - len(df)

    df = df.drop(columns=["_position", "_last_updated"])

    allowed_plans = set(plans["plan_id"].astype(str))
    rejected_missing = df["plan_id"].isna() | df["plan_id"].eq("")
    rejected_unknown = df["plan_id"].notna() & ~df["plan_id"].isin(allowed_plans)
    rejected_subscribers = []
    for sid in df.loc[rejected_missing, "subscriber_id"].astype(str):
        rejected_subscribers.append(("subscriber", sid, "missing_plan_id"))
    for sid in df.loc[rejected_unknown, "subscriber_id"].astype(str):
        rejected_subscribers.append(("subscriber", sid, "unknown_plan_id"))
    df = df.loc[~(rejected_missing | rejected_unknown)].copy()

    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    support = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    tenure_imputed = raw_missing["tenure_months"].reindex(df.index).fillna(False) | ~tenure.between(1, 72)
    charges_imputed = raw_missing["monthly_charges_inr"].reindex(df.index).fillna(False) | (charges <= 0)
    support_imputed = raw_missing["support_calls_30d"].reindex(df.index).fillna(False)

    tenure_valid = tenure.copy()
    tenure_valid.loc[~tenure_valid.between(1, 72)] = np.nan
    tenure_median = float(tenure_valid.median())
    df["tenure_months"] = tenure_valid.fillna(tenure_median).astype(int)

    charges_valid = charges.copy()
    charges_valid.loc[charges_valid <= 0] = np.nan
    global_charge_median = float(charges_valid.median())
    df["monthly_charges_inr"] = charges_valid.copy()
    for plan_id in allowed_plans:
        plan_mask = df["plan_id"].eq(plan_id)
        median = float(charges_valid.loc[plan_mask].median())
        if pd.isna(median):
            median = global_charge_median
        df.loc[plan_mask, "monthly_charges_inr"] = df.loc[plan_mask, "monthly_charges_inr"].fillna(median)

    support_valid = support.copy()
    support_median = float(support_valid.median())
    df["support_calls_30d"] = support_valid.fillna(support_median).astype(int)

    df["tenure_months_imputed"] = tenure_imputed.fillna(False).astype(bool)
    df["monthly_charges_inr_imputed"] = charges_imputed.fillna(False).astype(bool)
    df["support_calls_30d_imputed"] = support_imputed.fillna(False).astype(bool)

    signup = pd.to_datetime(df["signup_date"], errors="coerce")
    invalid_signup = signup.isna()
    df["signup_date"] = signup.dt.strftime("%Y-%m-%d").fillna("")
    df["signup_date_invalid"] = invalid_signup

    total = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    not_imputed = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    mismatch = not_imputed & (total != df["tenure_months"] * df["monthly_charges_inr"])
    df["billing_mismatch"] = mismatch.fillna(False)

    df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"], errors="coerce").astype(int)
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").astype(int)
    df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(float)
    df = df.sort_values("subscriber_id", kind="stable").reset_index(drop=True)
    df.to_csv("data/clean/subscribers.csv", columns=SUBSCRIBER_COLUMNS, index=False)

    log = {
        "exact_duplicates_dropped": exact_count,
        "stale_key_duplicates_dropped": stale_key_count,
        "rejected_subscribers": len(rejected_subscribers),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_imputed"].sum()) if "monthly_charges_imputed" in df else int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
    }
    return df, log, rejected_subscribers


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_validation_report(raw, clean):
    report_rows = []

    raw_violations = Counter()
    raw_bad_rows = 0
    for record in raw.to_dict("records"):
        found = validate_record(record, SCHEMA)
        if found:
            raw_bad_rows += 1
        raw_violations.update(found)
    for (field, rule), count in sorted(raw_violations.items()):
        report_rows.append(("raw", field, rule, count))
    report_rows.append(("raw", "ALL", "rows_with_any_violation", raw_bad_rows))

    clean_violations = Counter()
    clean_bad_rows = 0
    clean_strings = clean[["subscriber_id", "plan_id", "contract", "tenure_months",
                           "monthly_charges_inr", "support_calls_30d", "autopay"]].astype(str)
    for record in clean_strings.to_dict("records"):
        found = validate_record(record, SCHEMA)
        if found:
            clean_bad_rows += 1
        clean_violations.update(found)
    for (field, rule), count in sorted(clean_violations.items()):
        report_rows.append(("clean", field, rule, count))
    report_rows.append(("clean", "ALL", "rows_with_any_violation", clean_bad_rows))

    pd.DataFrame(report_rows, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False
    )


def write_ingest_report(rows, stats):
    auth_api = MockTicketAPI()
    auth_retried = False
    auth_status = None
    try:
        response = auth_api.get(page=1, per_page=50, headers={})
        auth_status = response.status_code
    except requests.exceptions.Timeout:
        auth_status = None

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": len(rows),
        "duplicates_removed": stats["raw_rows_fetched"] - len(rows),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def imputation_experiment(clean, raw):
    eligible = clean[clean["monthly_charges_inr_imputed"] == False].copy()
    eligible = eligible.sort_values("subscriber_id").reset_index(drop=True)
    n = len(eligible)
    if n < 200:
        raise RuntimeError("Not enough eligible charge values for imputation experiment")

    import random
    rng = random.Random(7)
    indexes = rng.sample(range(n), 200)
    hidden = eligible.iloc[indexes].copy()
    remaining = eligible.drop(eligible.index[indexes])

    overall_mean = remaining["monthly_charges_inr"].mean()
    overall_median = remaining["monthly_charges_inr"].median()

    plan_medians = remaining.groupby("plan_id")["monthly_charges_inr"].median()
    mean_error = np.mean(np.abs(hidden["monthly_charges_inr"].to_numpy() - overall_mean))
    median_error = np.mean(
        np.abs(hidden["monthly_charges_inr"].to_numpy() - overall_median)
    )
    plan_predicted = hidden["plan_id"].map(plan_medians).fillna(overall_median)
    plan_error = np.mean(np.abs(hidden["monthly_charges_inr"].to_numpy() - plan_predicted.to_numpy()))

    pd.DataFrame([
        ("global_mean", mean_error),
        ("global_median", median_error),
        ("plan_median", plan_error),
    ], columns=["strategy", "mae_inr"]).to_csv(
        "outputs/imputation_experiment.csv", index=False
    )


def clean_tickets_and_usage(clean_subscribers, tickets):
    subscriber_ids = set(clean_subscribers["subscriber_id"].astype(str))
    rejected = []
    clean_tickets = []
    for ticket in tickets:
        if str(ticket.get("subscriber_id")) not in subscriber_ids:
            rejected.append(("ticket", ticket.get("ticket_id"), "orphan_subscriber"))
            continue
        row = dict(ticket)
        row["created_at"] = pd.to_datetime(row["created_at"], errors="coerce").strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
        if pd.isna(row["resolution_hours"]) or row["resolution_hours"] == "":
            row["resolution_hours"] = ""
        clean_tickets.append(row)
    ticket_df = pd.DataFrame(clean_tickets)
    if not ticket_df.empty:
        ticket_df = ticket_df[TICKET_COLUMNS].sort_values("ticket_id").reset_index(drop=True)
    ticket_df.to_csv("data/clean/tickets.csv", index=False)

    usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    usage_rejected = []
    usage_clean = []
    for record in usage.to_dict("records"):
        sid = record["subscriber_id"]
        if sid not in subscriber_ids:
            usage_rejected.append((
                "monthly_usage", sid + "|" + record["month"], "orphan_subscriber"
            ))
            continue
        usage_clean.append(record)
    usage_df = pd.DataFrame(usage_clean)
    usage_df.to_csv("data/clean/monthly_usage.csv", index=False)
    return ticket_df, usage_df, rejected, usage_rejected


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    audit_subscribers(raw, plans)

    clean_first, first_log, subscriber_rejected = clean_subscribers(raw, plans)
    hash1 = sha256("data/clean/subscribers.csv")
    clean_second, second_log, subscriber_rejected = clean_subscribers(raw, plans)
    hash2 = sha256("data/clean/subscribers.csv")

    write_validation_report(raw, clean_second)

    from mock_api import MockTicketAPI
    tickets_api = MockTicketAPI()
    tickets, ingest_stats = fetch_all(tickets_api, per_page=50, sleep=lambda seconds: None)
    report = write_ingest_report(tickets, ingest_stats)

    ticket_df, usage_df, ticket_rejected, usage_rejected = clean_tickets_and_usage(
        clean_second, tickets
    )

    imputation_experiment(clean_second, raw)

    rejected_rows = subscriber_rejected + ticket_rejected + usage_rejected
    pd.DataFrame(rejected_rows, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    clean_log = {
        "exact_duplicates_dropped": first_log["exact_duplicates_dropped"],
        "stale_key_duplicates_dropped": first_log["stale_key_duplicates_dropped"],
        "rejected_subscribers": first_log["rejected_subscribers"],
        "imputed_tenure_months": first_log["imputed_tenure_months"],
        "imputed_monthly_charges_inr": first_log["imputed_monthly_charges_inr"],
        "imputed_support_calls_30d": first_log["imputed_support_calls_30d"],
        "billing_mismatch_flagged": first_log["billing_mismatch_flagged"],
        "signup_date_invalid_flagged": first_log["signup_date_invalid_flagged"],
        "subscribers_out": len(clean_second),
        "tickets_out": len(ticket_df),
        "usage_rows_out": len(usage_df),
        "rejected_tickets": len(ticket_rejected),
        "rejected_usage_rows": len(usage_rejected),
        "sha256_run1": hash1,
        "sha256_run2": hash2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

